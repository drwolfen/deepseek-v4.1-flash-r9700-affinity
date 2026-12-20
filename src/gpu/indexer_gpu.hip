// The lightning indexer on device. See indexer_gpu.h for the shape and why the scales are per row.

#include "gpu/indexer_gpu.h"
#include "gpu/device_math.h"
#include "gpu/hip_common.h"
#include "gpu/wmma.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace aff {
namespace {

inline bool idx_cand_multitok_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_cand_multitok, []() {
    const char* s = std::getenv("AFF_IDX_CAND_MULTITOK");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline bool idx_dec_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_dec_v2, []() {
    const char* s = std::getenv("AFF_IDX_DEC_V2");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline uint32_t idx_spread_min_keys() {
  return AFF_CACHED_ENV_U32(idx_spread_min_keys, []() -> uint32_t {
    const char* s = std::getenv("AFF_IDX_SPREAD_MIN_KEYS");
    if (!s || !*s) return 16385u;
    char* end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || v == 0ul || v > 0xFFFFFFFFul) return 16385u;
    return (uint32_t)v;
  }());
}

inline bool idx_topk_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_topk_v2, []() {
    const char* s = std::getenv("AFF_IDX_TOPK_V2");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline bool idx_topk_v3_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_topk_v3, []() {
    const char* s = std::getenv("AFF_IDX_TOPK_V3");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

inline bool idx_score_nt_store_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_score_nt_store, []() {
    const char* s = std::getenv("AFF_IDX_SCORE_NT_STORE");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline bool idx_nt_score_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_nt_score, []() {
    const char* s = std::getenv("AFF_IDX_NT_SCORE");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline uint64_t idx_score_nt_threshold_bytes() {
  return (uint64_t)AFF_CACHED_ENV_SIZE(idx_score_nt_bytes, []() -> size_t {
    const char* s = std::getenv("AFF_IDX_SCORE_NT_BYTES");
    if (!s || !*s) return 64ull << 20;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    return (end != s) ? (size_t)v : (64ull << 20);
  }());
}

constexpr uint32_t kD = kIdxDim;             // 128
constexpr uint32_t kWaves = 4;
constexpr uint32_t kThreads = kWaves * 32;   // 128
constexpr uint32_t kKT = kIdxKeys / kWaves / 16u;   // 2 key tiles a wave
constexpr uint32_t kHG = 8;                  // heads staged in LDS at once
// 136 is 34 dwords, and 34c mod 32 = 2c is a bijection over 16 lanes, so a fragment load hits 32
// distinct banks. A bare 128 would put every lane on bank 0.
constexpr uint32_t kQLd = kD + 8;            // 136
constexpr uint32_t K_VECS_PADDED = kIdxKeys + 8; // 136 floats (+8 floats/row LDS bank padding)

// ONE block: 16 tokens x 128 keys. The key fragments do not depend on the head, so they are loaded
// once into registers and reused across all 64 heads — which is what makes this worth doing as a
// matrix op at all. Q is staged in LDS a head-group at a time so all four waves read it once,
// rather than each wave pulling its own copy from global.
template <bool NT_STORE = false>
__global__ __launch_bounds__(kThreads) void indexer_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ qs, const uint8_t* __restrict__ k8,
    const float* __restrict__ ks, const float* __restrict__ hw, float* __restrict__ out,
    uint32_t nb, uint32_t n_keys, uint32_t n_head, const uint32_t* __restrict__ n_comp = nullptr) {

  // Reuse Q staging LDS for coalesced score writeout after the head loop completes (17,920 B
  // total <= 18,432 B for >=3 WGs/WGP), separated by lds_barrier() before writing scores.
  __shared__ __align__(16) union {
    uint8_t q[kHG * 16u * kQLd];
    float score[kIdxTokTile][K_VECS_PADDED];
  } s_lds;
  // The head weight is per (token, head) -- it is the indexer's own projection of this token -- so
  // unlike the two scales it cannot leave the head loop. Staged [head][token] so the eight values a
  // lane needs, one per accumulator row, are contiguous.
  __shared__ float s_w[kHG * 16u];

  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t c = lane & 15u, hlf = lane >> 4;
  const uint32_t t0 = blockIdx.x * kIdxTokTile;
  const uint32_t blk_k0 = blockIdx.y * kIdxKeys;
  // Block-uniform causal early return BEFORE touching LDS/barriers: all 16 tokens in this block
  // have causal n_comp <= n_comp[min(t0 + kIdxTokTile - 1, nb - 1)].
  if (n_comp != nullptr) {
    const uint32_t t_hi = (t0 + kIdxTokTile - 1u < nb) ? (t0 + kIdxTokTile - 1u) : (nb - 1u);
    if (blk_k0 >= n_comp[t_hi]) return;
  }
  const uint32_t kb = blk_k0 + wave * (kKT * 16u);

  // ---- B: the keys. Loaded once, held for the whole head loop.
  wmma::i2v bf[kKT][kD / 16u];
  const bool k8_aligned16 = (reinterpret_cast<uintptr_t>(k8) & 15u) == 0u;
#pragma unroll
  for (uint32_t n = 0; n < kKT; ++n) {
    const uint32_t key = kb + n * 16u + c;
    const uint8_t* row_kp = k8 + (size_t)(key < n_keys ? key : 0u) * kD;
    if (k8_aligned16) {
      const uint4* ku4 = reinterpret_cast<const uint4*>(row_kp);
#pragma unroll
      for (uint32_t d2 = 0; d2 < kD / 32u; ++d2) {
        const uint4 u = ku4[2u * d2 + hlf];
        const uint32_t ex0 = dpp_xor_lane<16>(hlf == 0u ? u.z : u.x);
        const uint32_t ex1 = dpp_xor_lane<16>(hlf == 0u ? u.w : u.y);
        bf[n][2u * d2 + 0u] = wmma::i2v{
            static_cast<int>(hlf == 0u ? u.x : ex0),
            static_cast<int>(hlf == 0u ? u.y : ex1)};
        bf[n][2u * d2 + 1u] = wmma::i2v{
            static_cast<int>(hlf == 0u ? ex0 : u.z),
            static_cast<int>(hlf == 0u ? ex1 : u.w)};
      }
    } else {
      const uint8_t* kp = row_kp + hlf * 8u;
#pragma unroll
      for (uint32_t d = 0; d < kD / 16u; ++d) bf[n][d] = *(const wmma::i2v*)(kp + d * 16u);
    }
  }

  wmma::f8v acc_out[kKT];
#pragma unroll
  for (uint32_t n = 0; n < kKT; ++n) acc_out[n] = wmma::acc_zero();

  for (uint32_t hg = 0; hg < n_head; hg += kHG) {
    // Stage kHG heads of this token tile. 128 threads, kHG*16 rows of kD bytes: each thread copies
    // one 32-byte run, using 8-byte vectorized stores (uint64_t) eliminating RDNA4 32-bank LDS conflicts.
    if (hg > 0u) lds_barrier();
#pragma unroll
    for (uint32_t i = 0; i < kHG * 16u * (kD / 32u) / kThreads; ++i) {
      const uint32_t idx = tid + i * kThreads;
      const uint32_t row = idx / (kD / 32u), dq = (idx % (kD / 32u)) * 32u;
      const uint32_t hh = row / 16u, tt = row % 16u;
      const uint32_t t = t0 + tt;
      const uint4* src = (const uint4*)(q8 + ((size_t)t * n_head + hg + hh) * kD + dq);
      uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
      if (t < nb) { a = src[0]; b = src[1]; }
      uint8_t* dst = s_lds.q + (size_t)row * kQLd + dq;
      *(uint64_t*)(dst + 0)  = *(const uint64_t*)&a.x;
      *(uint64_t*)(dst + 8)  = *(const uint64_t*)&a.z;
      *(uint64_t*)(dst + 16) = *(const uint64_t*)&b.x;
      *(uint64_t*)(dst + 24) = *(const uint64_t*)&b.z;
    }
    if (tid < kHG * 16u) {
      const uint32_t hh = tid / 16u, tt = tid % 16u, t = t0 + tt;
      s_w[hh * 16u + tt] = (t < nb) ? hw[(size_t)t * n_head + hg + hh] : 0.0f;
    }
    lds_barrier();

#pragma unroll
    for (uint32_t hh = 0; hh < kHG; ++hh) {
      float wv[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) wv[q] = s_w[hh * 16u + hlf * 8u + (uint32_t)q];
      const uint8_t* qp = s_lds.q + (size_t)(hh * 16u + c) * kQLd + hlf * 8u;
      wmma::i2v af[kD / 16u];
#pragma unroll
      for (uint32_t d = 0; d < kD / 16u; ++d) af[d] = *(const wmma::i2v*)(qp + d * 16u);
#pragma unroll
      for (uint32_t n = 0; n < kKT; ++n) {
        wmma::f8v a = wmma::acc_zero();
#pragma unroll
        for (uint32_t d = 0; d < kD / 16u; ++d) a = wmma::mma_fp8(af[d], bf[n][d], a);
        // ReLU then weighted sum. No softmax anywhere — the indexer produces a ranking signal, not
        // a distribution — and this is exactly where the head loop cannot be one accumulator chain.
#pragma unroll
        for (int q = 0; q < 8; ++q) acc_out[n][q] += wv[q] * fmaxf(a[q], 0.0f);
      }
    }
  }

  // ---- both scales ride out here: ReLU commutes with a positive factor, so neither had to be
  // inside the head loop. Results staged through K_VECS_PADDED shared memory and coalesced to VRAM.
  lds_barrier();
#pragma unroll
  for (uint32_t n = 0; n < kKT; ++n) {
    const uint32_t key_in_block = wave * (kKT * 16u) + n * 16u + c;
    const uint32_t key = kb + n * 16u + c;
    const float kscale = (key < n_keys) ? ks[key] : 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint32_t tt = wmma::acc_row(lane, (uint32_t)q);
      const uint32_t t = t0 + tt;
      if (tt < kIdxTokTile && key_in_block < kIdxKeys) {
        s_lds.score[tt][key_in_block] = (t < nb && key < n_keys) ? (acc_out[n][q] * qs[t] * kscale) : 0.0f;
      }
    }
  }
  lds_barrier();
  for (uint32_t i = tid; i < kIdxTokTile * kIdxKeys; i += kThreads) {
    const uint32_t tt = i / kIdxKeys, kk = i % kIdxKeys;
    const uint32_t t = t0 + tt;
    const uint32_t key = blockIdx.y * kIdxKeys + kk;
    if (t < nb && key < n_keys) {
      aff::store_nt<NT_STORE>(&out[(size_t)t * n_keys + key], s_lds.score[tt][kk]);
    }
  }
}


// ---- decode's shape: ONE query token ------------------------------------------------------------
//
// The kernel above tiles M = TOKENS, sixteen to a block, because prefill presents 1536 of them.
// Decode presents one, so fifteen sixteenths of every matrix op multiplies a zero-padded row. The
// kernel then runs at the matrix core's ceiling with almost all of it waste, while moving key bytes
// at a small fraction of the card's bandwidth — so the SHAPE is wrong, not the kernel.
//
// Tile M = HEADS instead. There are 64, exactly four 16-row tiles, and the accumulator then holds
// D[head][key] — eight heads a lane, the key in the lane's own column — which is the layout the sum
// over heads wants. The key fragment is loaded once into sixteen registers and feeds all four head
// tiles, so a key's 128 bytes are read exactly once.
//
// THIS REASSOCIATES THE SUM OVER HEADS, and therefore moves the answer. The host reference and
// the batched kernel both add the 64 heads in order; here a lane adds the eight it holds and the
// two halves of the wave are combined at the end, so a tile contributes (h0..h7) + (h8..h15) rather
// than h0, then h1, then h2. Exact order would need one lane to hold all sixteen, which the
// fragment layout does not offer, and a cross-lane chain that preserved it would cost fifteen
// dependent shuffles a tile — more than the matrix ops it is protecting.
//
// What that is worth: these scores are a RANKING signal, and only the top `index_topk` of them
// matter, so a last-ulp difference changes nothing except where two rows sit within an ulp of the
// admission threshold. Nothing else may move: this path is reached only by a decode stream deep
// enough to accumulate index_topk compressed rows, so every other hash must come back unchanged.
constexpr uint32_t kIdxDecHeads = 64;

template <bool MultiTok, uint32_t MaxHeads = kIdxDecHeads, bool NT_STORE = false>
__global__ __launch_bounds__(kThreads) void indexer_dec_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ qs, const uint8_t* __restrict__ k8,
    const float* __restrict__ ks, const float* __restrict__ hw, float* __restrict__ out,
    uint32_t n_keys, uint32_t n_head, uint32_t nb) {
  // Double-buffer Q and weights in MultiTok (<=17,920 B at MaxHeads=64, 8,960 B at MaxHeads=32
  // for 6 WGs/WGP) so K fragments stay in registers across nb tokens.
  constexpr uint32_t kQBufs = MultiTok ? 2u : 1u;
  __shared__ __align__(16) uint8_t s_q[kQBufs][MaxHeads * kQLd];
  __shared__ float s_w[kQBufs][MaxHeads];

  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t c = lane & 15u, hlf = lane >> 4;
  const uint32_t key = blockIdx.x * (kWaves * 16u) + wave * 16u + c;
  const bool live_key = (key < n_keys);

  // An out-of-range key reads row 0 and is dropped on store rather than branched around: every lane
  // of the wave has to supply a defined operand for the fragment to be well formed.
  const uint8_t* row_kp = k8 + (size_t)(live_key ? key : 0u) * kD;
  wmma::i2v bf[kD / 16u];
  if ((reinterpret_cast<uintptr_t>(k8) & 15u) == 0u) {
    const uint4* ku4 = reinterpret_cast<const uint4*>(row_kp);
#pragma unroll
    for (uint32_t d2 = 0; d2 < kD / 32u; ++d2) {
      const uint4 u = ku4[2u * d2 + hlf];
      const uint32_t ex0 = dpp_xor_lane<16>(hlf == 0u ? u.z : u.x);
      const uint32_t ex1 = dpp_xor_lane<16>(hlf == 0u ? u.w : u.y);
      bf[2u * d2 + 0u] = wmma::i2v{
          static_cast<int>(hlf == 0u ? u.x : ex0),
          static_cast<int>(hlf == 0u ? u.y : ex1)};
      bf[2u * d2 + 1u] = wmma::i2v{
          static_cast<int>(hlf == 0u ? ex0 : u.z),
          static_cast<int>(hlf == 0u ? ex1 : u.w)};
    }
  } else {
    const uint8_t* kp = row_kp + hlf * 8u;
#pragma unroll
    for (uint32_t d = 0; d < kD / 16u; ++d) bf[d] = *(const wmma::i2v*)(kp + d * 16u);
  }
  const float kscale = live_key ? ks[key] : 0.0f;

  // Q is n_head rows of 128 bytes and every block reads all of it, so it is staged once per token:
  // 8 KB at 16 bytes a thread a step, using 8-byte vectorized stores (uint64_t) to avoid LDS bank
  // conflicts.
  auto stage_tok = [&](uint32_t tok_idx, uint32_t buf) __attribute__((always_inline)) {
    const uint8_t* const q8_b = q8 + (size_t)tok_idx * n_head * kD;
    const float* const hw_b = hw + (size_t)tok_idx * n_head;
    for (uint32_t i = tid; i < n_head * (kD / 16u); i += kThreads) {
      const uint32_t row = i / (kD / 16u), dq = (i % (kD / 16u)) * 16u;
      const uint4 qv = *(const uint4*)(q8_b + (size_t)row * kD + dq);
      uint8_t* dst = s_q[buf] + (size_t)row * kQLd + dq;
      *(uint64_t*)(dst + 0) = *(const uint64_t*)&qv.x;
      *(uint64_t*)(dst + 8) = *(const uint64_t*)&qv.z;
    }
    if (tid < n_head) s_w[buf][tid] = hw_b[tid];
  };

  const uint32_t tok_beg = MultiTok ? 0u : blockIdx.z;
  const uint32_t tok_end = MultiTok ? nb : (blockIdx.z + 1u);
  stage_tok(tok_beg, 0u);
  lds_barrier();

  for (uint32_t tok = tok_beg; tok < tok_end; ++tok) {
    const uint32_t buf = MultiTok ? (tok & 1u) : 0u;
    if constexpr (MultiTok) {
      if (tok + 1u < tok_end) stage_tok(tok + 1u, buf ^ 1u);
    }
    const float qs_b = qs[tok];
    float sum = 0.0f;
    for (uint32_t mt = 0; mt < n_head; mt += 16u) {
      wmma::f8v acc = wmma::acc_zero();
      const uint8_t* qp = s_q[buf] + (size_t)(mt + c) * kQLd + hlf * 8u;
#pragma unroll
      for (uint32_t d = 0; d < kD / 16u; ++d)
        acc = wmma::mma_fp8(*(const wmma::i2v*)(qp + d * 16u), bf[d], acc);
      // ReLU then the head weight, exactly as above; the accumulator row IS the head here, where
      // in the batched kernel it is the token.
#pragma unroll
      for (int j = 0; j < 8; ++j)
        sum += s_w[buf][mt + hlf * 8u + (uint32_t)j] * fmaxf(acc[j], 0.0f);
    }
    sum += dpp_xor_lane<16u>(sum);               // the wave's other eight heads a tile
    if (hlf == 0u && live_key) {
      aff::store_nt<NT_STORE>(&out[(size_t)tok * n_keys + key], sum * qs_b * kscale);
    }
    if constexpr (MultiTok) {
      if (tok + 1u < tok_end) lds_barrier();
    }
  }
}

// ---- f32 rows -> E4M3 + one scale a row, on device ----------------------------------------------
//
// One block a row. `dim` is 8192 for a query token (64 heads x 128) and 128 for a key.
__global__ __launch_bounds__(32) void idx_quant128_kernel(const float* __restrict__ src,
                                                          uint8_t* __restrict__ dst,
                                                          float* __restrict__ scale) {
  const uint32_t r = blockIdx.x, tid = threadIdx.x;
  const float4 v = reinterpret_cast<const float4*>(src + (size_t)r * 128u)[tid];
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  m = wave_reduce_max_dpp(m);
  const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
  if (tid == 0u) scale[r] = sc;
  const float inv = 1.0f / sc;
  const float c0 = fminf(448.0f, fmaxf(-448.0f, v.x * inv));
  const float c1 = fminf(448.0f, fmaxf(-448.0f, v.y * inv));
  const float c2 = fminf(448.0f, fmaxf(-448.0f, v.z * inv));
  const float c3 = fminf(448.0f, fmaxf(-448.0f, v.w * inv));
  int pk = 0;
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, pk, false);
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, pk, true);
  reinterpret_cast<uint32_t*>(dst + (size_t)r * 128u)[tid] = static_cast<uint32_t>(pk);
}

__device__ __forceinline__ float yarn_ramp_dev(float low, float high, int i) {
  const float y = ((float)i / 2.0f - low) / fmaxf(0.001f, high - low);
  return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__device__ __forceinline__ uint32_t e2m1_code_d(float x) {
  const float a = fminf(fabsf(x), 6.0f);
  uint32_t m;
  if (a <= 0.25f) m = 0u;
  else if (a < 0.75f) m = 1u;
  else if (a <= 1.25f) m = 2u;
  else if (a < 1.75f) m = 3u;
  else if (a <= 2.5f) m = 4u;
  else if (a < 3.5f) m = 5u;
  else if (a <= 5.0f) m = 6u;
  else m = 7u;
  return (x < 0.0f ? 8u : 0u) | m;
}

__device__ __forceinline__ float e2m1_from_code_d(uint32_t code) {
  static constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float r = kE2M1Mag[code & 7u];
  return (code & 8u) ? -r : r;
}

__device__ __forceinline__ uint32_t pack4_e4m3_clamped(float f0, float f1, float f2, float f3,
                                                       float inv) {
  const float c0 = fminf(448.0f, fmaxf(-448.0f, f0 * inv));
  const float c1 = fminf(448.0f, fmaxf(-448.0f, f1 * inv));
  const float c2 = fminf(448.0f, fmaxf(-448.0f, f2 * inv));
  const float c3 = fminf(448.0f, fmaxf(-448.0f, f3 * inv));
#if __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
  int pk = 0;
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, pk, false);
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, pk, true);
  return static_cast<uint32_t>(pk);
#else
  return (uint32_t)e4m3_enc(c0) | ((uint32_t)e4m3_enc(c1) << 8) |
         ((uint32_t)e4m3_enc(c2) << 16) | ((uint32_t)e4m3_enc(c3) << 24);
#endif
}

// Fused RoPE tail + Hadamard/QAT + E4M3 query quantization: one WG per token keeps 4-bit E2M1
// codes + per-32 scales in 5.6 KiB LDS across heads, eliminating intermediate i_q round-trips.
template <bool HADAMARD>
__global__ __launch_bounds__(128) void idx_rope_qat_quant_kernel(
    const float* __restrict__ q, uint8_t* __restrict__ q8, float* __restrict__ qs, uint32_t n_head,
    uint32_t n_rot, uint32_t pos0, float freq_scale, float theta_scale, float ext_factor, float lo,
    float hi) {
  __shared__ uint8_t s_nib[64u * 64u];
  __shared__ float s_sc32[64u * 4u];
  __shared__ float s_had[kIdxDim];
  __shared__ float s_wmax[4];

  const uint32_t t = blockIdx.x, i = threadIdx.x;
  const uint32_t lane = i & 31u, wave = i >> 5;
  const uint32_t n_nope = kIdxDim - n_rot;
  const bool is_rot = (i >= n_nope);
  float c = 1.0f, sn = 0.0f;
  if (is_rot) {
    const uint32_t j = i - n_nope;
    const float theta_extrap = (float)(pos0 + t) * powf(theta_scale, (float)(j >> 1));
    float theta = freq_scale * theta_extrap;
    if (ext_factor != 0.0f) {
      const float mix = yarn_ramp_dev(lo, hi, (int)(j & ~1u)) * ext_factor;
      theta = theta * (1.0f - mix) + theta_extrap * mix;
    }
    c = __cosf(theta);
    sn = __sinf(theta);
  }

  float tok_amax = 0.0f;
  for (uint32_t h = 0u; h < n_head; ++h) {
    float v = q[((size_t)t * n_head + h) * kIdxDim + i];
    if (is_rot) {
      const float partner = dpp_xor_lane<1u>(v);
      const uint32_t j = i - n_nope;
      v = (j & 1u) ? (partner * sn + v * c) : (v * c - partner * sn);
    }
    if constexpr (HADAMARD) {
      s_had[i] = v;
      lds_barrier();
      for (uint32_t stride = 1u; stride < kIdxDim; stride <<= 1) {
        float a = 0.0f, b = 0.0f;
        uint32_t ia = 0u, ib = 0u;
        if (i < kIdxDim / 2u) {
          const uint32_t base = (i / stride) * 2u * stride, off = i % stride;
          ia = base + off;
          ib = base + stride + off;
          a = s_had[ia];
          b = s_had[ib];
        }
        lds_barrier();
        if (i < kIdxDim / 2u) {
          s_had[ia] = a + b;
          s_had[ib] = a - b;
        }
        lds_barrier();
      }
      v = s_had[i] * 0.08838834764831845f;
    }
    float amax = wave_reduce_max_dpp(fabsf(v));
    amax = fmaxf(amax, 7.052966104933725e-38f);
    const float sc32 = exp2f(ceilf(log2f(amax / 6.0f)));
    const uint32_t code = e2m1_code_d(v / sc32);
    const float qv = e2m1_from_code_d(code) * sc32;
    tok_amax = fmaxf(tok_amax, fabsf(qv));
    const uint32_t pcode = dpp_xor_lane<1u>(code);
    if ((i & 1u) == 0u) s_nib[h * 64u + (i >> 1)] = static_cast<uint8_t>(code | (pcode << 4));
    if (lane == 0u) s_sc32[h * 4u + wave] = sc32;
  }

  tok_amax = wave_reduce_max_dpp(tok_amax);
  if (lane == 0u) s_wmax[wave] = tok_amax;
  lds_barrier();
  const float amax_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  const float sc = amax_all > 0.0f ? amax_all * (1.0f / 448.0f) : 1.0f;
  if (i == 0u) qs[t] = sc;
  const float inv = 1.0f / sc;

  for (uint32_t hb = 0u; hb < n_head; hb += 4u) {
    const uint32_t h = hb + wave;
    if (h < n_head) {
      const float sc32 = s_sc32[h * 4u + (lane >> 3)];
      const uint8_t b0 = s_nib[h * 64u + 2u * lane + 0u];
      const uint8_t b1 = s_nib[h * 64u + 2u * lane + 1u];
      const float f0 = e2m1_from_code_d(b0 & 0x0Fu) * sc32;
      const float f1 = e2m1_from_code_d(b0 >> 4) * sc32;
      const float f2 = e2m1_from_code_d(b1 & 0x0Fu) * sc32;
      const float f3 = e2m1_from_code_d(b1 >> 4) * sc32;
      reinterpret_cast<uint32_t*>(q8 + ((size_t)t * n_head + h) * kIdxDim)[lane] =
          pack4_e4m3_clamped(f0, f1, f2, f3, inv);
    }
  }
}

__global__ __launch_bounds__(256) void idx_quant_kernel(const float* __restrict__ src,
                                                        uint8_t* __restrict__ dst,
                                                        float* __restrict__ scale, uint32_t dim) {
  __shared__ float s_wave[8];
  const uint32_t r = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const float* p = src + (size_t)r * dim;
  uint8_t* d = dst + (size_t)r * dim;
  const bool vec_ok = ((dim & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(d) & 3u) == 0u);
  float m = 0.0f;
  if (vec_ok) {
    const uint32_t n4 = dim >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(p);
    for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
      const float4 fv = p4[i4];
      m = fmaxf(m, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
    }
  } else {
    for (uint32_t i = tid; i < dim; i += 256u) m = fmaxf(m, fabsf(p[i]));
  }
  m = wave_reduce_max_dpp(m);
  if (lane == 0u) s_wave[wave] = m;
  lds_barrier();
  float amax = s_wave[0];
#pragma unroll
  for (uint32_t w = 1u; w < 8u; ++w) amax = fmaxf(amax, s_wave[w]);
  const float sc = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
  if (tid == 0u) scale[r] = sc;
  const float inv = 1.0f / sc;
  if (vec_ok) {
    const uint32_t n4 = dim >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(p);
    uint32_t* d4 = reinterpret_cast<uint32_t*>(d);
    for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
      // Clamp before the convert: v_cvt_pk_fp8_f32 answers an out-of-range input with NaN rather than
      // saturating, and max*(1/(max/448)) can land an ulp above 448.
      const float4 fv = p4[i4];
      const float c0 = fminf(448.0f, fmaxf(-448.0f, fv.x * inv));
      const float c1 = fminf(448.0f, fmaxf(-448.0f, fv.y * inv));
      const float c2 = fminf(448.0f, fmaxf(-448.0f, fv.z * inv));
      const float c3 = fminf(448.0f, fmaxf(-448.0f, fv.w * inv));
      int pk = 0;
      pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, pk, false);
      pk = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, pk, true);
      d4[i4] = static_cast<uint32_t>(pk);
    }
  } else {
    for (uint32_t i = tid * 4u; i + 3u < dim; i += 256u * 4u) {
      // Clamp before the convert: v_cvt_pk_fp8_f32 answers an out-of-range input with NaN rather than
      // saturating, and max*(1/(max/448)) can land an ulp above 448.
      const float v0 = fminf(448.0f, fmaxf(-448.0f, p[i + 0u] * inv));
      const float v1 = fminf(448.0f, fmaxf(-448.0f, p[i + 1u] * inv));
      const float v2 = fminf(448.0f, fmaxf(-448.0f, p[i + 2u] * inv));
      const float v3 = fminf(448.0f, fmaxf(-448.0f, p[i + 3u] * inv));
      int pk = 0;
      pk = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, pk, false);
      pk = __builtin_amdgcn_cvt_pk_fp8_f32(v2, v3, pk, true);
      const uint32_t u = static_cast<uint32_t>(pk);
      d[i + 0u] = static_cast<uint8_t>(u);
      d[i + 1u] = static_cast<uint8_t>(u >> 8);
      d[i + 2u] = static_cast<uint8_t>(u >> 16);
      d[i + 3u] = static_cast<uint8_t>(u >> 24);
    }
    const uint32_t tail0 = dim & ~3u;
    for (uint32_t i = tail0 + tid; i < dim; i += 256u) {
      const float v = fminf(448.0f, fmaxf(-448.0f, p[i] * inv));
      const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0, false);
      d[i] = static_cast<uint8_t>(pk & 0xff);
    }
  }
}

// ---- top-k -> the admission mask, one block a token ---------------------------------------------
//
// Must match `top_k_select` exactly, which orders by score DESCENDING and breaks ties by the LOWER
// index — the golden fixture reproduces a greedy continuation and a different tie rule is a
// different set of admitted rows.
//
// Four 8-bit radix passes over a monotone map of the float bits give the k-th largest key exactly.
// Everything strictly above it is admitted outright; the ties at it are then filled in INDEX order
// by a single wave, which is where the determinism comes from — an atomic would admit whichever
// block got there first.
constexpr uint32_t KEY_NEG_INF = 0x007fffffu; // monotonic key of -inf (0xff800000)

__device__ __forceinline__ uint32_t mono_u(uint32_t u) {
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t mono(float f) {
  return mono_u(__float_as_uint(f));
}

// A THOUSAND AND TWENTY-FOUR THREADS, not 256. At decode the grid is one token, so this kernel is
// one workgroup on the whole card whatever it does; the only parallelism available to it is that
// workgroup's own width, and a narrower block leaves most of the workgroup processor idle. At long
// context a narrow block costs several times the attention it feeds.
constexpr uint32_t kTopkThr = 1024;

// One LDS atomic per DISTINCT bucket in a wave, rather than one per lane.
//
// The first radix pass buckets on `mono(f) >> 24`, which for a positive float is the sign bit and
// the top seven bits of the exponent — indexer scores are all of a similar magnitude, so a whole
// wave routinely lands in ONE bucket and `atomicAdd` costs 32 serialised LDS slots instead of 1.
// Electing a leader per distinct value and adding a popcount collapses that. Native 32-bit Wave32
// instructions on RDNA4 gfx1201 eliminate 64-bit pair instructions.
__device__ __forceinline__ void hist_add(uint32_t* h, uint32_t bin, bool active) {
  const uint32_t lane = threadIdx.x & 31u;
  while (true) {
    const uint32_t act = (uint32_t)__ballot(active);
    if (!act) break;
    const uint32_t first = (uint32_t)__ffs(act) - 1u;
    const uint32_t v = (uint32_t)__builtin_amdgcn_readlane((int)bin, (int)first);
    const uint32_t same = (uint32_t)__ballot(active && bin == v);
    if (active && bin == v) {
      if (lane == first) atomicAdd(&h[v], (uint32_t)__popc(same));
      active = false;
    }
  }
}

// The descending walk over the 256 buckets, by the whole block instead of by thread 0.
//
// `h` becomes its own inclusive SUFFIX sum — h[j] = sum_{i>=j} h[i], which is non-increasing — and
// the bucket the k-th largest lives in is then the largest j with h[j] >= need, one atomicMax away.
// A serial walk by thread 0 is 256 LDS-latency-bound iterations with a carried dependency, four
// times a call; in the multi-block kernel below the same walk would read GLOBAL memory 256 times,
// and would have to read it coherently.
//
// `b` comes back as that bucket and `acc` as the count strictly above it.
constexpr uint32_t kTieCap = 1024;
constexpr uint32_t kTieStride = 1u + 2u * kTieCap;
constexpr uint32_t kV3TopkMax = 512u;
constexpr uint32_t kTopkWaves = kTopkThr / 32u;

// Wave32-coalesced append helpers: one atomicAdd per active wave instead of per lane.
__device__ __forceinline__ void wave_append_u32(bool active, uint32_t val, uint32_t* cnt,
                                                uint32_t* dst, uint32_t cap) {
  const uint32_t bm = (uint32_t)__ballot(active);
  if (!bm) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t first = (uint32_t)__ffs(bm) - 1u;
  const uint32_t mask_lt = (lane == 0u) ? 0u : ((1u << lane) - 1u);
  const uint32_t wr = (uint32_t)__popc(bm & mask_lt);
  uint32_t wb = 0u;
  if (lane == first) wb = atomicAdd(cnt, (uint32_t)__popc(bm));
  wb = (uint32_t)__builtin_amdgcn_readlane((int)wb, (int)first);
  const uint32_t p = wb + wr;
  if (active && p < cap) dst[p] = val;
}

__device__ __forceinline__ void wave_append_kv(bool active, uint32_t key, uint32_t id,
                                               uint32_t* cnt, uint32_t* keys_dst,
                                               uint32_t* ids_dst, uint32_t cap) {
  const uint32_t bm = (uint32_t)__ballot(active);
  if (!bm) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t first = (uint32_t)__ffs(bm) - 1u;
  const uint32_t mask_lt = (lane == 0u) ? 0u : ((1u << lane) - 1u);
  const uint32_t wr = (uint32_t)__popc(bm & mask_lt);
  uint32_t wb = 0u;
  if (lane == first) wb = atomicAdd(cnt, (uint32_t)__popc(bm));
  wb = (uint32_t)__builtin_amdgcn_readlane((int)wb, (int)first);
  const uint32_t p = wb + wr;
  if (active && p < cap) {
    keys_dst[p] = key;
    ids_dst[p] = id;
  }
}

__device__ __forceinline__ void wave_append_kv_interleaved(bool active, uint32_t key, uint32_t id,
                                                           uint32_t* g_t, uint32_t cap) {
  const uint32_t bm = (uint32_t)__ballot(active);
  if (!bm) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t first = (uint32_t)__ffs(bm) - 1u;
  const uint32_t mask_lt = (lane == 0u) ? 0u : ((1u << lane) - 1u);
  const uint32_t wr = (uint32_t)__popc(bm & mask_lt);
  uint32_t wb = 0u;
  if (lane == first) wb = atomicAdd(&g_t[0], (uint32_t)__popc(bm));
  wb = (uint32_t)__builtin_amdgcn_readlane((int)wb, (int)first);
  const uint32_t p = wb + wr;
  if (active && p < cap) {
    g_t[1u + 2u * p + 0u] = key;
    g_t[1u + 2u * p + 1u] = id;
  }
}

// Block-wide Wave32 bitonic sort in LDS for up to kV3TopkMax (512) uint32_t indices ascending.
// Must be entered by all kTopkThr (1024) threads in the workgroup.
__device__ __forceinline__ void lds_bitonic_sort_u32(uint32_t* arr, uint32_t n, uint32_t tid) {
  if (n <= 1u) return;
  uint32_t P = 1u;
  while (P < n) P <<= 1u;
  uint32_t val = (tid < n) ? arr[tid] : UINT32_MAX;
  for (uint32_t size = 2u; size <= P; size <<= 1u) {
    const bool dir_asc = ((tid & size) == 0u);
    for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
      if (stride < 32u) {
        const uint32_t partner = wave32_shuffle_xor(val, stride);
        const bool keep_min = dir_asc ^ ((tid & stride) != 0u);
        val = keep_min ? min(val, partner) : max(val, partner);
      } else {
        if (tid < P) arr[tid] = val;
        lds_barrier();
        if (tid < P) {
          const uint32_t partner = arr[tid ^ stride];
          const bool keep_min = dir_asc ^ ((tid & stride) != 0u);
          val = keep_min ? min(val, partner) : max(val, partner);
        }
        lds_barrier();
      }
    }
  }
  if (tid < n) arr[tid] = val;
  lds_barrier();
}

// `b` comes back as that bucket and `acc` as the count strictly above it.
// Wave32 reverse inclusive scan + 8-wave suffix scan + ballot match (4 barriers vs 19).
__device__ __forceinline__ void hist_scan(uint32_t* h, uint32_t* s_b, uint32_t* s_any,
                                          uint32_t need, uint32_t tid,
                                          uint32_t* b, uint32_t* acc) {
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_bm[8];
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  uint32_t val = (tid < 256u) ? h[tid] : 0u;
  if (tid < 256u) {
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t nbr = (uint32_t)__shfl_down((int)val, (int)off, 32);
      if (lane + off < 32u) val += nbr;
    }
    if (lane == 0u) s_wsum[wave] = val;
  }
  lds_barrier();
  if (wave == 0u) {
    const uint32_t wv = (lane < 8u) ? s_wsum[lane] : 0u;
    uint32_t incl = wv;
#pragma unroll
    for (uint32_t off = 1u; off <= 4u; off <<= 1) {
      const uint32_t nbr = (uint32_t)__shfl_down((int)incl, (int)off, 32);
      if (lane + off < 8u) incl += nbr;
    }
    if (lane < 8u) s_wsum[lane] = incl - wv;
  }
  lds_barrier();
  if (tid < 256u) {
    val += s_wsum[wave];
    h[tid] = val;
    const uint32_t bm = (uint32_t)__ballot(val >= need);
    if (lane == 0u) s_bm[wave] = bm;
  }
  lds_barrier();
  if (tid == 0u) {
    uint32_t any = 0u, bb = 0u;
#pragma unroll
    for (uint32_t w = 8u; w-- > 0u;) {
      if (s_bm[w]) {
        bb = (w << 5) | (31u - (uint32_t)__clz((int)s_bm[w]));
        any = 1u;
        break;
      }
    }
    *s_b = bb;
    *s_any = any;
  }
  lds_barrier();
  const uint32_t bb = *s_b;
  *b = bb;
  // No bucket reaching `need` cannot happen — the total is at least k at the first pass and at
  // least `need` at every later one — but the serial walk fell out with the whole sum, so match it.
  *acc = *s_any ? (bb + 1u < 256u ? h[bb + 1u] : 0u) : h[0];
}

template <uint32_t NBINS>
__device__ __forceinline__ void hist_scan_v2(uint32_t* h, uint32_t* s_b, uint32_t* s_any,
                                             uint32_t need, uint32_t tid,
                                             uint32_t* b, uint32_t* acc) {
  static_assert(NBINS == 1024u || NBINS == 2048u, "NBINS must be 1024 or 2048");
  __shared__ uint32_t s_wsum[32];
  __shared__ uint32_t s_bm[32];
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  uint32_t hi_sum = 0u;
  bool found = false;
  uint32_t bb = 0u;

  if constexpr (NBINS == 2048u) {
    uint32_t v = h[1024u + tid];
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t nbr = (uint32_t)__shfl_down((int)v, (int)off, 32);
      if (lane + off < 32u) v += nbr;
    }
    if (lane == 0u) s_wsum[wave] = v;
    lds_barrier();
    if (wave == 0u) {
      const uint32_t wv = s_wsum[lane];
      uint32_t incl = wv;
#pragma unroll
      for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t nbr = (uint32_t)__shfl_down((int)incl, (int)off, 32);
        if (lane + off < 32u) incl += nbr;
      }
      s_wsum[lane] = incl - wv;
    }
    lds_barrier();
    v += s_wsum[wave];
    h[1024u + tid] = v;
    const uint32_t bm = (uint32_t)__ballot(v >= need);
    if (lane == 0u) s_bm[wave] = bm;
    lds_barrier();
    if (tid == 0u) {
      uint32_t any = 0u, b_hi = 0u;
      for (uint32_t w = 32u; w-- > 0u;) {
        if (s_bm[w]) {
          b_hi = 1024u | (w << 5) | (31u - (uint32_t)__clz((int)s_bm[w]));
          any = 1u;
          break;
        }
      }
      *s_b = b_hi;
      *s_any = any;
    }
    lds_barrier();
    hi_sum = h[1024u];
    found = (*s_any != 0u);
    bb = *s_b;
  }

  {
    uint32_t v = h[tid];
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t nbr = (uint32_t)__shfl_down((int)v, (int)off, 32);
      if (lane + off < 32u) v += nbr;
    }
    if (lane == 0u) s_wsum[wave] = v;
    lds_barrier();
    if (wave == 0u) {
      const uint32_t wv = s_wsum[lane];
      uint32_t incl = wv;
#pragma unroll
      for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t nbr = (uint32_t)__shfl_down((int)incl, (int)off, 32);
        if (lane + off < 32u) incl += nbr;
      }
      s_wsum[lane] = incl - wv;
    }
    lds_barrier();
    v += s_wsum[wave] + hi_sum;
    h[tid] = v;
    if (!found) {
      const uint32_t bm = (uint32_t)__ballot(v >= need);
      if (lane == 0u) s_bm[wave] = bm;
      lds_barrier();
      if (tid == 0u) {
        uint32_t any = 0u, b_lo = 0u;
        for (uint32_t w = 32u; w-- > 0u;) {
          if (s_bm[w]) {
            b_lo = (w << 5) | (31u - (uint32_t)__clz((int)s_bm[w]));
            any = 1u;
            break;
          }
        }
        *s_b = b_lo;
        *s_any = any;
      }
      lds_barrier();
      found = (*s_any != 0u);
      bb = *s_b;
    }
  }
  *b = bb;
  *acc = found ? (bb + 1u < NBINS ? h[bb + 1u] : 0u) : h[0];
}

// ---- the mask, compacted into the ascending LIST of rows it admits ------------------------------
//
// The mask says something about every candidate row; the list says only which ones survived, and
// there are at most `index_topk` of those out of a context's worth. Attention is what cares: it
// walked every candidate row at deep context to give almost all of them a weight of zero, which is
// megabytes of key bytes read to use a few hundred KB. See attn_flash.h.
//
// Ascending, and by construction rather than by sorting: threads take the row in index order, a
// ballot ranks the admissions inside each wave, and the wave counts prefix across the block. That
// makes the list a deterministic function of the mask, which an atomic append would not.
//
// Double-buffered `s_wc[2 * kTopkWaves]` + register `base` cuts 3 barriers per tile to 1.
template <typename OutIdx>
__device__ __forceinline__ void compact_row_t(const uint8_t* __restrict__ row, uint32_t n,
                                              uint32_t tid, OutIdx* __restrict__ adm, uint32_t cap,
                                              uint32_t* s_wc, uint32_t* s_base) {
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  uint32_t base = 0u, parity = 0u;
  for (uint32_t i0 = 0; i0 < n; i0 += kTopkThr) {
    const uint32_t i = i0 + tid;
    const bool a = (i < n) && row[i] != 0;
    const uint32_t bm = (uint32_t)__ballot(a);
    const uint32_t mask_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);
    const uint32_t wr = (uint32_t)__popc(bm & mask_lt);
    uint32_t* const wc = s_wc + parity * kTopkWaves;
    if (lane == 0) wc[wave] = (uint32_t)__popc(bm);
    lds_barrier();
    uint32_t off = 0u, tot = 0u;
    for (uint32_t w = 0u; w < kTopkWaves; ++w) {
      const uint32_t c = wc[w];
      if (w < wave) off += c;
      tot += c;
    }
    const uint32_t p = base + off + wr;
    if (a && p < cap) adm[p] = static_cast<OutIdx>(i);
    base += tot;
    parity ^= 1u;
  }
  if (tid == 0) *s_base = base;
}

template <typename OutIdx>
__device__ __forceinline__ void compact_admitted_t(const float* __restrict__ sc, uint32_t n,
                                                   uint32_t T, uint32_t tie_excl_end,
                                                   uint32_t tid, OutIdx* __restrict__ adm,
                                                   uint32_t cap, uint32_t* s_wc,
                                                   uint32_t* s_base) {
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  uint32_t base = 0u, parity = 0u;
  for (uint32_t i0 = 0; i0 < n; i0 += kTopkThr) {
    const uint32_t i = i0 + tid;
    bool a = false;
    if (i < n) {
      const uint32_t key = mono(sc[i]);
      a = (key > KEY_NEG_INF) && ((key > T) || (key == T && i < tie_excl_end));
    }
    const uint32_t bm = (uint32_t)__ballot(a);
    const uint32_t mask_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);
    const uint32_t wr = (uint32_t)__popc(bm & mask_lt);
    uint32_t* const wc = s_wc + parity * kTopkWaves;
    if (lane == 0) wc[wave] = (uint32_t)__popc(bm);
    lds_barrier();
    uint32_t off = 0u, tot = 0u;
    for (uint32_t w = 0u; w < kTopkWaves; ++w) {
      const uint32_t c = wc[w];
      if (w < wave) off += c;
      tot += c;
    }
    const uint32_t p = base + off + wr;
    if (a && p < cap) adm[p] = static_cast<OutIdx>(i);
    base += tot;
    parity ^= 1u;
  }
  if (tid == 0) *s_base = base;
}

template <uint32_t FixedBlock>
__device__ __forceinline__ uint32_t cand_global_key(const uint16_t* __restrict__ cids,
                                                    uint32_t cand_block, uint32_t u) {
  const uint32_t blk_w = (FixedBlock > 0u) ? FixedBlock : cand_block;
  const uint32_t j = (FixedBlock > 0u) ? (u / FixedBlock) : (u / cand_block);
  const uint32_t r = (FixedBlock > 0u) ? (u & (FixedBlock - 1u)) : (u - j * cand_block);
  return (uint32_t)cids[j] * blk_w + r;
}

template <uint32_t FixedBlock>
__device__ __forceinline__ void compact_admitted_cand(const float* __restrict__ sc,
                                                      const uint16_t* __restrict__ cids,
                                                      uint32_t cand_block, uint32_t n, uint32_t T,
                                                      uint32_t tie_excl_end, uint32_t tid,
                                                      uint32_t* __restrict__ adm, uint32_t cap,
                                                      uint32_t* s_wc, uint32_t* s_base) {
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  uint32_t base = 0u, parity = 0u;
  for (uint32_t i0 = 0; i0 < n; i0 += kTopkThr) {
    const uint32_t i = i0 + tid;
    bool a = false;
    uint32_t g = 0u;
    if (i < n) {
      const uint32_t key = mono(sc[i]);
      a = (key > KEY_NEG_INF) && ((key > T) || (key == T && i < tie_excl_end));
      if (a) g = cand_global_key<FixedBlock>(cids, cand_block, i);
    }
    const uint32_t bm = (uint32_t)__ballot(a);
    const uint32_t mask_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);
    const uint32_t wr = (uint32_t)__popc(bm & mask_lt);
    uint32_t* const wc = s_wc + parity * kTopkWaves;
    if (lane == 0) wc[wave] = (uint32_t)__popc(bm);
    lds_barrier();
    uint32_t off = 0u, tot = 0u;
    for (uint32_t w = 0u; w < kTopkWaves; ++w) {
      const uint32_t c = wc[w];
      if (w < wave) off += c;
      tot += c;
    }
    const uint32_t p = base + off + wr;
    if (a && p < cap) adm[p] = g;
    base += tot;
    parity ^= 1u;
  }
  if (tid == 0) *s_base = base;
}

__device__ __forceinline__ void tie_cutoff_excl(const uint32_t* tie, uint32_t nt, uint32_t need,
                                                uint32_t tid, const float* sc, uint32_t n_keys,
                                                uint32_t T, uint32_t* s_tie_end) {
  if (need == 0u || nt == 0u) {
    if (tid == 0u) *s_tie_end = 0u;
    return;
  }
  if (nt <= kTieCap) {
    if (need >= nt) {
      if (tid == 0u) *s_tie_end = UINT32_MAX;
      return;
    }
    for (uint32_t a = tid; a < nt; a += kTopkThr) {
      const uint32_t v = tie[a];
      uint32_t rank = 0;
      for (uint32_t b = 0; b < nt; ++b) rank += (tie[b] < v) ? 1u : 0u;
      if (rank == need - 1u) *s_tie_end = v + 1u;
    }
    return;
  }
  if (tid < 32u) {
    uint32_t quota = need;
    uint32_t cut = 0u;
    for (uint32_t i0 = 0; i0 < n_keys && quota; i0 += 32u) {
      const uint32_t i = i0 + tid;
      const uint32_t kv = (i < n_keys) ? mono(sc[i]) : KEY_NEG_INF;
      const bool eq = (i < n_keys) && (kv == T) && (kv > KEY_NEG_INF);
      const uint32_t bm = (uint32_t)__ballot(eq);
      const uint32_t cnt = (uint32_t)__popc(bm);
      const uint32_t mask_lt = (tid == 0) ? 0u : ((1u << tid) - 1u);
      const uint32_t before = (uint32_t)__popc(bm & mask_lt);
      if (eq && before + 1u == quota) cut = i + 1u;
      if (cnt < quota) {
        quota -= cnt;
      } else {
        cut |= dpp_xor_lane<16u>(cut);
        cut |= dpp_xor_lane<8u>(cut);
        cut |= dpp_xor_lane<4u>(cut);
        cut |= dpp_xor_lane<2u>(cut);
        cut |= dpp_xor_lane<1u>(cut);
        quota = 0u;
      }
    }
    if (tid == 0u) *s_tie_end = cut ? cut : UINT32_MAX;
  }
}

__device__ __forceinline__ void clear_mask_row(uint8_t* __restrict__ row, uint32_t b,
                                                uint32_t clr, uint32_t tid) {
  if (b >= clr) return;
  const uint32_t head = (uint32_t)((16u - ((uintptr_t)(row + b) & 15u)) & 15u);
  const uint32_t hb = b + (head < clr - b ? head : clr - b);
  for (uint32_t i = b + tid; i < hb; i += kTopkThr) row[i] = 0;
  const uint32_t v4 = (clr - hb) >> 4;
  uint4* p4 = (uint4*)(row + hb);
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t i = tid; i < v4; i += kTopkThr) p4[i] = z;
  for (uint32_t i = hb + (v4 << 4) + tid; i < clr; i += kTopkThr) row[i] = 0;
}

__device__ __forceinline__ void tie_admit(const uint32_t* tie, uint32_t nt, uint32_t need,
                                          uint32_t tid, const float* sc, uint8_t* row,
                                          uint32_t n_keys, uint32_t T) {
  if (need == 0) return;
  if (nt <= kTieCap) {
    // Rank by value, not by position in the list — the list's order is whatever the atomics gave
    // it, and the admission rule is by index.
    for (uint32_t a = tid; a < nt; a += kTopkThr) {
      const uint32_t v = tie[a];
      uint32_t rank = 0;
      for (uint32_t b = 0; b < nt; ++b) rank += (tie[b] < v) ? 1u : 0u;
      if (rank < need) row[v] = 1;
    }
    return;
  }
  if (tid < 32) {
    uint32_t quota = need;
    for (uint32_t i0 = 0; i0 < n_keys && quota; i0 += 32u) {
      const uint32_t i = i0 + tid;
      const bool eq = (i < n_keys) && (mono(sc[i]) == T) && (mono(sc[i]) > KEY_NEG_INF);
      const uint32_t bm = (uint32_t)__ballot(eq);
      const uint32_t mask_lt = (tid == 0) ? 0u : ((1u << tid) - 1u);
      const uint32_t before = (uint32_t)__popc(bm & mask_lt);
      if (eq && before < quota) row[i] = 1;
      quota -= min(quota, (uint32_t)__popc(bm));
    }
  }
}

template <uint32_t FixedBlock>
__device__ __forceinline__ void tie_admit_cand(const uint32_t* tie, uint32_t nt, uint32_t need,
                                               uint32_t tid, const float* sc,
                                               const uint16_t* __restrict__ cids,
                                               uint32_t cand_block, uint8_t* row, uint32_t n_keys,
                                               uint32_t mlen, uint32_t T) {
  if (need == 0) return;
  if (nt <= kTieCap) {
    for (uint32_t a = tid; a < nt; a += kTopkThr) {
      const uint32_t v = tie[a];
      uint32_t rank = 0;
      for (uint32_t b = 0; b < nt; ++b) rank += (tie[b] < v) ? 1u : 0u;
      if (rank < need) {
        const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, v);
        if (g < mlen) row[g] = 1;
      }
    }
    return;
  }
  if (tid < 32) {
    uint32_t quota = need;
    for (uint32_t i0 = 0; i0 < n_keys && quota; i0 += 32u) {
      const uint32_t i = i0 + tid;
      const uint32_t kv = (i < n_keys) ? mono(sc[i]) : KEY_NEG_INF;
      const bool eq = (i < n_keys) && (kv == T) && (kv > KEY_NEG_INF);
      const uint32_t bm = (uint32_t)__ballot(eq);
      const uint32_t mask_lt = (tid == 0) ? 0u : ((1u << tid) - 1u);
      const uint32_t before = (uint32_t)__popc(bm & mask_lt);
      if (eq && before < quota) {
        const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, i);
        if (g < mlen) row[g] = 1;
      }
      quota -= min(quota, (uint32_t)__popc(bm));
    }
  }
}

template <bool V2, bool V3 = false>
__global__ __launch_bounds__(kTopkThr) void idx_topk_mask_kernel(
    const float* __restrict__ scores, uint8_t* __restrict__ mask,
    const uint32_t* __restrict__ nkeys, uint32_t stride, uint32_t max_keys, uint32_t mstride,
    uint32_t mlen, uint32_t k, uint32_t* __restrict__ adm, uint32_t* __restrict__ admn,
    uint32_t adm_stride, uint16_t* __restrict__ cand_ids_out, uint32_t* __restrict__ cand_n_out,
    uint32_t cand_stride) {
  constexpr uint32_t HCAP = V2 ? 2048u : 256u;
  __shared__ union {
    uint32_t hist[HCAP];
    struct {
      uint32_t keys[V3 ? kTieCap : 1u];
      uint32_t ids[V3 ? kTieCap : 1u];
    } eq;
  } s_u;
  __shared__ union {
    uint32_t tie[kTieCap];
    uint32_t gt_idx[V3 ? kV3TopkMax : 1u];
  } s_tie_u;
  __shared__ uint32_t s_wc[2u * kTopkWaves];
  __shared__ uint32_t s_prefix, s_need, s_gt, s_b, s_any, s_nt, s_base, s_tie_end;
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* sc = scores + (size_t)t * stride;
  uint8_t* row = mask ? (mask + (size_t)t * mstride) : nullptr;
  // The compressed cache GROWS inside a chunk — the compressor emits a row every `ratio` positions
  // — so each token sees its own prefix of it. Clamped to `max_keys` (`stride` for scores, or
  // `nb_blocks` when publishing Layer 20 candidate blocks).
  const uint32_t nk0 = nkeys ? nkeys[t] : max_keys;
  const uint32_t n_keys = nk0 < max_keys ? nk0 : max_keys;

  // ---- clear ONLY the tail no later pass writes.
  //
  // The row pitch is sized from the cache's CAPACITY, so clearing all of it costs a full pitch a
  // call at every context however short. [0, n_keys) is written unconditionally by the marking pass
  // below, so all that is left here is the gap between the indexer's key count and the attention's,
  // which is normally empty — and it is cleared 16 bytes a lane rather than one.
  if (row) {
    const uint32_t clr = mlen > n_keys ? mlen : n_keys;
    clear_mask_row(row, n_keys, clr, tid);
  }
  // Fewer keys than the budget: admit all finite ones, skipping the radix passes completely.
  if (n_keys <= k) {
    if (row) {
      for (uint32_t i = tid; i < n_keys; i += kTopkThr) {
        const bool valid = mono(sc[i]) > KEY_NEG_INF;
        row[i] = valid ? 1u : 0u;
      }
      if (adm || cand_ids_out) lds_barrier();
      if (adm) {
        compact_row_t<uint32_t>(row, n_keys, tid, adm + (size_t)t * adm_stride, adm_stride, s_wc,
                                &s_base);
        if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
      }
      if (cand_ids_out) {
        if (adm) lds_barrier();
        compact_row_t<uint16_t>(row, n_keys, tid, cand_ids_out + (size_t)t * cand_stride,
                                cand_stride, s_wc, &s_base);
        if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
      }
    } else {
      if (adm) {
        compact_admitted_t<uint32_t>(sc, n_keys, KEY_NEG_INF, 0u, tid,
                                     adm + (size_t)t * adm_stride, adm_stride, s_wc, &s_base);
        if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
      }
      if (cand_ids_out) {
        if (adm) lds_barrier();
        compact_admitted_t<uint16_t>(sc, n_keys, KEY_NEG_INF, 0u, tid,
                                     cand_ids_out + (size_t)t * cand_stride, cand_stride, s_wc,
                                     &s_base);
        if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
      }
    }
    return;
  }
  if (tid == 0) { s_prefix = 0; s_need = k; s_gt = 0; }
  lds_barrier();

  // Narrow the key eight bits at a time (or 11-11-10 in V2, or 11-bit + in-LDS boundary bin in V3).
  // Vectorized 16-byte uint4 loads when 16B aligned.
  const bool sc_aligned16 = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0u;
  const uint32_t T8 = sc_aligned16 ? (n_keys >> 3) : 0u;
  constexpr int n_passes = V2 ? 3 : 4;
  for (int pass = 0; pass < n_passes; ++pass) {
    const int sh = V2 ? (pass == 0 ? 21 : (pass == 1 ? 10 : 0)) : (24 - pass * 8);
    const uint32_t nbins = V2 ? (pass < 2 ? 2048u : 1024u) : 256u;
    const uint32_t bmsk = nbins - 1u;
    const uint32_t msk =
        V2 ? (pass == 0 ? 0u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u))
           : (pass == 0 ? 0u : (0xFFFFFFFFu << (sh + 8)));
    for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) s_u.hist[bi] = 0u;
    lds_barrier();
    const uint32_t pre = s_prefix;
    for (uint32_t i = tid; i < T8; i += kTopkThr) {
      const uint4 v0 = ((const uint4*)sc)[2 * i + 0];
      const uint4 v1 = ((const uint4*)sc)[2 * i + 1];
      const uint32_t ks[8] = {
        mono_u(v0.x), mono_u(v0.y), mono_u(v0.z), mono_u(v0.w),
        mono_u(v1.x), mono_u(v1.y), mono_u(v1.z), mono_u(v1.w)
      };
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t key = ks[j];
        hist_add(s_u.hist, (key >> sh) & bmsk, (key > KEY_NEG_INF) && ((key & msk) == pre));
      }
    }
    for (uint32_t i = T8 * 8u + tid; i < n_keys; i += kTopkThr) {
      const uint32_t key = mono(sc[i]);
      hist_add(s_u.hist, (key >> sh) & bmsk, (key > KEY_NEG_INF) && ((key & msk) == pre));
    }
    lds_barrier();
    uint32_t b = 0, acc = 0;
    if constexpr (V2) {
      if (pass < 2) hist_scan_v2<2048u>(s_u.hist, &s_b, &s_any, s_need, tid, &b, &acc);
      else          hist_scan_v2<1024u>(s_u.hist, &s_b, &s_any, s_need, tid, &b, &acc);
    } else {
      hist_scan(s_u.hist, &s_b, &s_any, s_need, tid, &b, &acc);
    }
    if (pass == 0 && !s_any) {
      // Fewer than k finite entries: take all finite entries
      if (tid == 0) {
        s_prefix = KEY_NEG_INF;
        s_need = 0;
      }
      break;
    }
    if constexpr (V3) {
      if (pass == 0) {
        const uint32_t eq_cnt = s_u.hist[b] - acc;
        if (eq_cnt <= kTieCap && (k <= kV3TopkMax || row != nullptr)) {
          const uint32_t need_in_bin = k - acc;
          const bool collect_gt = (k <= kV3TopkMax) && (adm != nullptr || cand_ids_out != nullptr);
          lds_barrier();
          if (tid == 0u) { s_nt = 0u; s_base = 0u; }
          lds_barrier();
          for (uint32_t i = tid; i < T8; i += kTopkThr) {
            const uint4 v0 = ((const uint4*)sc)[2 * i + 0];
            const uint4 v1 = ((const uint4*)sc)[2 * i + 1];
            const uint32_t ks[8] = {
              mono_u(v0.x), mono_u(v0.y), mono_u(v0.z), mono_u(v0.w),
              mono_u(v1.x), mono_u(v1.y), mono_u(v1.z), mono_u(v1.w)
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const uint32_t idx = i * 8u + (uint32_t)j;
              const uint32_t key = ks[j];
              const bool finite = (key > KEY_NEG_INF);
              const uint32_t bin = key >> 21;
              const bool is_gt = finite && (bin > b);
              const bool is_eq = finite && (bin == b);
              if (row) row[idx] = is_gt ? 1u : 0u;
              if (collect_gt) {
                wave_append_u32(is_gt, idx, &s_base, s_tie_u.gt_idx, kV3TopkMax);
              }
              wave_append_kv(is_eq, key, idx, &s_nt, s_u.eq.keys, s_u.eq.ids, kTieCap);
            }
          }
          for (uint32_t i = T8 * 8u + tid; i < n_keys; i += kTopkThr) {
            const uint32_t key = mono(sc[i]);
            const bool finite = (key > KEY_NEG_INF);
            const uint32_t bin = key >> 21;
            const bool is_gt = finite && (bin > b);
            const bool is_eq = finite && (bin == b);
            if (row) row[i] = is_gt ? 1u : 0u;
            if (collect_gt) {
              wave_append_u32(is_gt, i, &s_base, s_tie_u.gt_idx, kV3TopkMax);
            }
            wave_append_kv(is_eq, key, i, &s_nt, s_u.eq.keys, s_u.eq.ids, kTieCap);
          }
          lds_barrier();
          if (need_in_bin == eq_cnt) {
            if (tid < eq_cnt) {
              const uint32_t ia = s_u.eq.ids[tid];
              if (row) row[ia] = 1u;
              if (collect_gt && acc + tid < kV3TopkMax) s_tie_u.gt_idx[acc + tid] = ia;
            }
          } else if (tid < eq_cnt) {
            const uint32_t ka = s_u.eq.keys[tid];
            const uint32_t ia = s_u.eq.ids[tid];
            uint32_t rank = 0u;
#pragma unroll 4
            for (uint32_t b_i = 0u; b_i < eq_cnt; ++b_i) {
              const uint32_t kb = s_u.eq.keys[b_i];
              const uint32_t ib = s_u.eq.ids[b_i];
              if ((kb > ka) || (kb == ka && ib < ia)) ++rank;
            }
            if (rank < need_in_bin) {
              if (row) row[ia] = 1u;
              if (collect_gt && acc + rank < kV3TopkMax) s_tie_u.gt_idx[acc + rank] = ia;
            }
          }
          if (k <= kV3TopkMax) {
            if (adm || cand_ids_out) {
              lds_barrier();
              lds_bitonic_sort_u32(s_tie_u.gt_idx, k, tid);
              if (adm) {
                if (tid < k) adm[(size_t)t * adm_stride + tid] = s_tie_u.gt_idx[tid];
                if (tid == 0u) admn[t] = k;
              }
              if (cand_ids_out) {
                if (tid < k) {
                  cand_ids_out[(size_t)t * cand_stride + tid] =
                      static_cast<uint16_t>(s_tie_u.gt_idx[tid]);
                }
                if (tid == 0u) cand_n_out[t] = k;
              }
            }
          } else if (row && (adm || cand_ids_out)) {
            __syncthreads();
            if (adm) {
              compact_row_t<uint32_t>(row, n_keys, tid, adm + (size_t)t * adm_stride, adm_stride,
                                      s_wc, &s_base);
              if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
            }
            if (cand_ids_out) {
              if (adm) lds_barrier();
              compact_row_t<uint16_t>(row, n_keys, tid, cand_ids_out + (size_t)t * cand_stride,
                                      cand_stride, s_wc, &s_base);
              if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
            }
          }
          return;
        }
      }
    }
    if (tid == 0) {
      s_gt += acc;                               // strictly above the bucket we descended into
      s_need -= acc;
      s_prefix = pre | (b << sh);
    }
    lds_barrier();
  }

  const uint32_t T = s_prefix, need = s_need;
  if (tid == 0) s_nt = 0;
  lds_barrier();
  // Vectorized marking pass. Ties are collected only among finite keys (key > KEY_NEG_INF).
  for (uint32_t i = tid; i < T8; i += kTopkThr) {
    const uint4 v0 = ((const uint4*)sc)[2 * i + 0];
    const uint4 v1 = ((const uint4*)sc)[2 * i + 1];
    const uint32_t ks[8] = {
      mono_u(v0.x), mono_u(v0.y), mono_u(v0.z), mono_u(v0.w),
      mono_u(v1.x), mono_u(v1.y), mono_u(v1.z), mono_u(v1.w)
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t idx = i * 8u + (uint32_t)j;
      const uint32_t key = ks[j];
      if (row) {
        const bool gt = (key > T) && (key > KEY_NEG_INF);
        row[idx] = gt ? 1u : 0u;
      }
      if (key == T && key > KEY_NEG_INF) {
        const uint32_t p = atomicAdd(&s_nt, 1u);
        if (p < kTieCap) s_tie_u.tie[p] = idx;
      }
    }
  }
  for (uint32_t i = T8 * 8u + tid; i < n_keys; i += kTopkThr) {
    const uint32_t key = mono(sc[i]);
    if (row) {
      const bool gt = (key > T) && (key > KEY_NEG_INF);
      row[i] = gt ? 1u : 0u;
    }
    if (key == T && key > KEY_NEG_INF) {
      const uint32_t p = atomicAdd(&s_nt, 1u);
      if (p < kTieCap) s_tie_u.tie[p] = i;
    }
  }
  __syncthreads();
  if (row) {
    tie_admit(s_tie_u.tie, s_nt, need, tid, sc, row, n_keys, T);
    if (adm || cand_ids_out) __syncthreads();           // the mask is only final after the ties
    if (adm) {
      compact_row_t<uint32_t>(row, n_keys, tid, adm + (size_t)t * adm_stride, adm_stride, s_wc,
                              &s_base);
      if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
    }
    if (cand_ids_out) {
      if (adm) lds_barrier();
      compact_row_t<uint16_t>(row, n_keys, tid, cand_ids_out + (size_t)t * cand_stride,
                              cand_stride, s_wc, &s_base);
      if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
    }
  } else if (adm || cand_ids_out) {
    tie_cutoff_excl(s_tie_u.tie, s_nt, need, tid, sc, n_keys, T, &s_tie_end);
    lds_barrier();
    if (adm) {
      compact_admitted_t<uint32_t>(sc, n_keys, T, s_tie_end, tid, adm + (size_t)t * adm_stride,
                                   adm_stride, s_wc, &s_base);
      if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
    }
    if (cand_ids_out) {
      if (adm) lds_barrier();
      compact_admitted_t<uint16_t>(sc, n_keys, T, s_tie_end, tid,
                                   cand_ids_out + (size_t)t * cand_stride, cand_stride, s_wc,
                                   &s_base);
      if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
    }
  }
}

// ---- the same select, spread over the card ------------------------------------------------------
//
// Everything above is one workgroup, and at decode the grid is ONE TOKEN, so it is one workgroup on
// the whole card no matter how wide the block is. Widening the block helps and then stops helping:
// the remaining factor is not inside it at all, it is the rest of the card. Prefill does not have
// this problem — it presents a block per token — so the single-block kernel stays, and this path is
// taken only when the token count is too small to fill the machine by itself.
//
// The select is unchanged: the SAME four 8-bit radix passes over the SAME monotone map, giving the
// same threshold and the same tie rule. What changes is who runs them. Each pass is a launch whose
// blocks histogram disjoint slices into one global 256-bin array, and the LAST block to arrive —
// the standard threadfence-and-count, no grid barrier and no cooperative launch, which costs more
// than the launches it would save — does the 256-entry scan and leaves the prefix
// for the next launch. It also zeroes the histogram behind itself, so the buffer needs clearing
// once at allocation and never again.
constexpr uint32_t kTopkHist = 2048;

// Blocks the spread select launches: one a workgroup processor, cached per device.
uint32_t topk_blocks() {
  static uint32_t cached[kMaxGpuDevices] = {};
  const int d = aff_get_device_cached();
  if (d < 0 || d >= kMaxGpuDevices) return 32u;
  if (!cached[d]) cached[d] = device_cus(d) / 2u;
  return cached[d] ? cached[d] : 32u;
}

// state[t]: prefix, need, gt/v3_thr, arrivals.
__global__ __launch_bounds__(kTopkThr) void idx_topk_hist_kernel(
    const float* __restrict__ scores, const uint32_t* __restrict__ nkeys, uint32_t stride,
    uint32_t max_keys, uint32_t k, int sh, uint32_t nbins, uint32_t msk, uint32_t* __restrict__ hist,
    uint32_t* __restrict__ state, bool allow_v3) {
  __shared__ uint32_t s_h[kTopkHist];
  __shared__ uint32_t s_last, s_b, s_any;
  const uint32_t t = blockIdx.y, tid = threadIdx.x;
  const float* sc = scores + (size_t)t * stride;
  const uint32_t nk0 = nkeys ? nkeys[t] : max_keys;
  const uint32_t n_keys = nk0 < max_keys ? nk0 : max_keys;
  uint32_t* g_h = hist + (size_t)t * kTopkHist;
  uint32_t* g_s = state + (size_t)t * 4u;
  const bool is_first = (msk == 0u);
  // Fewer keys than the budget admits all of them and never consults the threshold, so no pass runs
  // and nothing here may touch the counter — it has to come out of this call as it went in.
  if (n_keys <= k) return;
  if (!is_first && ((g_s[0] == KEY_NEG_INF && g_s[1] == 0u) || (g_s[2] & 0x80000000u) != 0u)) {
    return;
  }

  const uint32_t bmsk = nbins - 1u;
  for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) s_h[bi] = 0u;
  lds_barrier();
  const uint32_t pre = is_first ? 0u : g_s[0];
  const uint32_t per = (n_keys + gridDim.x - 1u) / gridDim.x;
  const uint32_t lo = blockIdx.x * per;
  const uint32_t hi = (lo + per < n_keys) ? lo + per : n_keys;
  for (uint32_t i = lo + tid; i < hi; i += kTopkThr) {
    const uint32_t key = mono(sc[i]);
    hist_add(s_h, (key >> sh) & bmsk, (key > KEY_NEG_INF) && ((key & msk) == pre));
  }
  lds_barrier();
  for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) {
    if (s_h[bi]) atomicAdd(&g_h[bi], s_h[bi]);
  }
  // Every thread drains its own global stores/atomics, then the barrier orders all of them before
  // the release arrival count below — making "I am the last" mean "every block's counts landed".
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  __threadfence();
#endif
  lds_barrier();
  if (tid == 0) {
    s_last = (__hip_atomic_fetch_add(&g_s[3], 1u, __ATOMIC_RELEASE,
                                     __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u)
                 ? 1u
                 : 0u;
  }
  lds_barrier();
  if (!s_last) return;

  // The acquire half of the same fence: everyone else's counts are in L2, and this block's own view
  // of those lines has to be thrown away before it reads them back as plain loads.
#ifdef __HIP_DEVICE_COMPILE__
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
  __threadfence();
#endif
  const uint32_t need = is_first ? k : g_s[1];
  for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) {
    s_h[bi] = g_h[bi];
    g_h[bi] = 0u;
  }
  lds_barrier();
  uint32_t b = 0, acc = 0;
  if (nbins == 2048u)      hist_scan_v2<2048u>(s_h, &s_b, &s_any, need, tid, &b, &acc);
  else if (nbins == 1024u) hist_scan_v2<1024u>(s_h, &s_b, &s_any, need, tid, &b, &acc);
  else                     hist_scan(s_h, &s_b, &s_any, need, tid, &b, &acc);
  if (tid == 0) {
    if (is_first && !s_any) {
      g_s[0] = KEY_NEG_INF;
      g_s[1] = 0u;
      g_s[2] = 0u;
    } else {
      const uint32_t eq_cnt = (is_first && allow_v3) ? (s_h[b] - acc) : 0u;
      if (is_first && allow_v3 && k <= kV3TopkMax && eq_cnt <= kTieCap) {
        g_s[0] = acc;
        g_s[1] = need - acc;
        g_s[2] = b | 0x80000000u;
      } else {
        g_s[0] = pre | (b << sh);
        g_s[1] = need - acc;
        g_s[2] = ((is_first ? 0u : g_s[2]) + acc) & 0x7FFFFFFFu;
      }
    }
    g_s[3] = 0;
  }
}

// The marking pass, which also COLLECTS the ties — it is testing every score against T already.
// Admitting them is a separate launch because the rule is by global index and the blocks of one
// launch have no order between them.
__global__ __launch_bounds__(kTopkThr) void idx_topk_mark_kernel(
    const float* __restrict__ scores, uint8_t* __restrict__ mask,
    const uint32_t* __restrict__ nkeys, uint32_t stride, uint32_t max_keys, uint32_t mstride,
    uint32_t mlen, uint32_t k, const uint32_t* __restrict__ state, uint32_t* __restrict__ tie) {
  const uint32_t t = blockIdx.y, tid = threadIdx.x;
  const float* sc = scores + (size_t)t * stride;
  uint8_t* row = mask ? (mask + (size_t)t * mstride) : nullptr;
  const uint32_t nk0 = nkeys ? nkeys[t] : max_keys;
  const uint32_t n_keys = nk0 < max_keys ? nk0 : max_keys;
  const uint32_t clr = mlen > n_keys ? mlen : n_keys;
  const uint32_t str = kTopkThr * gridDim.x;
  const uint32_t g0 = blockIdx.x * kTopkThr + tid;

  if (row) {
    for (uint32_t i = n_keys + g0; i < clr; i += str) row[i] = 0;
  }
  if (n_keys <= k) {
    if (row) {
      for (uint32_t i = g0; i < n_keys; i += str)
        row[i] = (mono(sc[i]) > KEY_NEG_INF) ? 1u : 0u;
    }
    return;
  }
  const uint32_t st2 = state[(size_t)t * 4u + 2u];
  uint32_t* g_t = tie + (size_t)t * kTieStride;
  if (st2 & 0x80000000u) {
    const uint32_t thr_bin = st2 & 0x7FFu;
    for (uint32_t i = g0; i < n_keys; i += str) {
      const uint32_t key = mono(sc[i]);
      const bool finite = (key > KEY_NEG_INF);
      const uint32_t bin = key >> 21;
      if (row) row[i] = (finite && bin > thr_bin) ? 1u : 0u;
      wave_append_kv_interleaved(finite && bin == thr_bin, key, i, g_t, kTieCap);
    }
    return;
  }
  const uint32_t T = state[(size_t)t * 4u];
  for (uint32_t i = g0; i < n_keys; i += str) {
    const uint32_t key = mono(sc[i]);
    if (row) row[i] = (key > T && key > KEY_NEG_INF) ? 1u : 0u;
    if (key == T && key > KEY_NEG_INF) {
      const uint32_t p = atomicAdd(&g_t[0], 1u);
      if (p < kTieCap) g_t[1u + p] = i;
    }
  }
}

struct V2TieStorage {
  uint32_t tie[kTieCap];
};

union V3TieStorage {
  uint32_t tie[kTieCap];
  struct {
    uint32_t keys[kTieCap];
    uint32_t ids[kTieCap];
  } eq;
};

// The ties, ranked by index. One block: the list is normally one entry long, because two indexer
// scores are equal only when their float bits are.
template <bool V3>
__global__ __launch_bounds__(kTopkThr) void idx_topk_tie_kernel(
    const float* __restrict__ scores, uint8_t* __restrict__ mask,
    const uint32_t* __restrict__ nkeys, uint32_t stride, uint32_t max_keys, uint32_t mstride,
    uint32_t k, const uint32_t* __restrict__ state, uint32_t* __restrict__ tie,
    uint32_t* __restrict__ adm, uint32_t* __restrict__ admn, uint32_t adm_stride,
    uint16_t* __restrict__ cand_ids_out, uint32_t* __restrict__ cand_n_out, uint32_t cand_stride) {
  __shared__ std::conditional_t<V3, V3TieStorage, V2TieStorage> s_u;
  __shared__ uint32_t s_wc[2u * kTopkWaves];
  __shared__ uint32_t s_base, s_tie_end;
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* sc = scores + (size_t)t * stride;
  uint8_t* row = mask ? (mask + (size_t)t * mstride) : nullptr;
  const uint32_t nk0 = nkeys ? nkeys[t] : max_keys;
  const uint32_t n_keys = nk0 < max_keys ? nk0 : max_keys;
  if (n_keys <= k) {
    if (adm) {
      if (row) {
        compact_row_t<uint32_t>(row, n_keys, tid, adm + (size_t)t * adm_stride, adm_stride, s_wc,
                                &s_base);
      } else {
        compact_admitted_t<uint32_t>(sc, n_keys, KEY_NEG_INF, 0u, tid,
                                     adm + (size_t)t * adm_stride, adm_stride, s_wc, &s_base);
      }
      if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
    }
    if (cand_ids_out) {
      if (adm) lds_barrier();
      if (row) {
        compact_row_t<uint16_t>(row, n_keys, tid, cand_ids_out + (size_t)t * cand_stride,
                                cand_stride, s_wc, &s_base);
      } else {
        compact_admitted_t<uint16_t>(sc, n_keys, KEY_NEG_INF, 0u, tid,
                                     cand_ids_out + (size_t)t * cand_stride, cand_stride, s_wc,
                                     &s_base);
      }
      if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
    }
    return;
  }
  uint32_t* g_t = tie + (size_t)t * kTieStride;
  const uint32_t nt = g_t[0];
  const uint32_t nc = nt < kTieCap ? nt : kTieCap;
  const uint32_t need = state[(size_t)t * 4u + 1u];
  if constexpr (V3) {
    __shared__ uint32_t s_T;
    const uint32_t st2 = state[(size_t)t * 4u + 2u];
    if (st2 & 0x80000000u) {
      for (uint32_t i = tid; i < nc; i += kTopkThr) {
        s_u.eq.keys[i] = g_t[1u + 2u * i + 0u];
        s_u.eq.ids[i] = g_t[1u + 2u * i + 1u];
      }
      if (tid == 0u) { s_T = 0u; s_tie_end = 0u; }
      lds_barrier();
      if (tid == 0u) g_t[0] = 0u;
      if (tid < nc) {
        const uint32_t ka = s_u.eq.keys[tid];
        const uint32_t ia = s_u.eq.ids[tid];
        uint32_t rank = 0u;
#pragma unroll 4
        for (uint32_t b_i = 0u; b_i < nc; ++b_i) {
          const uint32_t kb = s_u.eq.keys[b_i];
          const uint32_t ib = s_u.eq.ids[b_i];
          if ((kb > ka) || (kb == ka && ib < ia)) ++rank;
        }
        if (row && rank < need) row[ia] = 1u;
        if (rank + 1u == need) {
          s_T = ka;
          s_tie_end = (ia < UINT32_MAX) ? (ia + 1u) : UINT32_MAX;
        }
      }
      if (row) {
        if (adm || cand_ids_out) __syncthreads();
        if (adm) {
          compact_row_t<uint32_t>(row, n_keys, tid, adm + (size_t)t * adm_stride, adm_stride, s_wc,
                                  &s_base);
          if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
        }
        if (cand_ids_out) {
          if (adm) lds_barrier();
          compact_row_t<uint16_t>(row, n_keys, tid, cand_ids_out + (size_t)t * cand_stride,
                                  cand_stride, s_wc, &s_base);
          if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
        }
      } else if (adm || cand_ids_out) {
        lds_barrier();
        if (adm) {
          compact_admitted_t<uint32_t>(sc, n_keys, s_T, s_tie_end, tid, adm + (size_t)t * adm_stride,
                                       adm_stride, s_wc, &s_base);
          if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
        }
        if (cand_ids_out) {
          if (adm) lds_barrier();
          compact_admitted_t<uint16_t>(sc, n_keys, s_T, s_tie_end, tid,
                                       cand_ids_out + (size_t)t * cand_stride, cand_stride, s_wc,
                                       &s_base);
          if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
        }
      }
      return;
    }
  }
  for (uint32_t i = tid; i < nc; i += kTopkThr) s_u.tie[i] = g_t[1u + i];
  lds_barrier();
  const uint32_t T = state[(size_t)t * 4u];
  if (row) {
    tie_admit(s_u.tie, nt, need, tid, sc, row, n_keys, T);
    if (adm || cand_ids_out) __syncthreads();           // the mask is only final after the ties
    if (tid == 0) g_t[0] = 0;                  // back to empty for the next call
    if (adm) {
      compact_row_t<uint32_t>(row, n_keys, tid, adm + (size_t)t * adm_stride, adm_stride, s_wc,
                              &s_base);
      if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
    }
    if (cand_ids_out) {
      if (adm) lds_barrier();
      compact_row_t<uint16_t>(row, n_keys, tid, cand_ids_out + (size_t)t * cand_stride,
                              cand_stride, s_wc, &s_base);
      if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
    }
  } else {
    if (adm || cand_ids_out) tie_cutoff_excl(s_u.tie, nt, need, tid, sc, n_keys, T, &s_tie_end);
    lds_barrier();
    if (tid == 0) g_t[0] = 0;                          // back to empty for the next call
    if (adm) {
      compact_admitted_t<uint32_t>(sc, n_keys, T, s_tie_end, tid, adm + (size_t)t * adm_stride,
                                   adm_stride, s_wc, &s_base);
      if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
    }
    if (cand_ids_out) {
      if (adm) lds_barrier();
      compact_admitted_t<uint16_t>(sc, n_keys, T, s_tie_end, tid,
                                   cand_ids_out + (size_t)t * cand_stride, cand_stride, s_wc,
                                   &s_base);
      if (tid == 0) cand_n_out[t] = s_base < cand_stride ? s_base : cand_stride;
    }
  }
}


// ---- RoPE tail + the indexer's QAT, per (token, head) --------------------------------------------
//
// On the host these two were most of a long-prompt prefill, and it was never the SCORING — that is
// the O(n_comp) part, and the WMMA kernel above replaced it. This is the O(1)-per-token part, and it
// dominated anyway because `rope_tail` recomputes theta INSIDE the head loop while theta depends
// only on (pos, i), so every head paid for the same transcendentals again. On device each thread
// computes its own theta once and the point is moot.
//
// One block a (token, head) row of 128: the Hadamard is a 7-stage butterfly through LDS, and the
// E2M1 groups are 32 wide, which is exactly a wave, so the group amax is a wave reduction.
template <bool HADAMARD>
__global__ __launch_bounds__(128) void idx_rope_qat_kernel(float* __restrict__ q, uint32_t n_head,
                                                           uint32_t n_rot, uint32_t pos0,
                                                           float freq_scale, float theta_scale,
                                                           float ext_factor, float lo, float hi) {
  __shared__ float r[kIdxDim];
  const uint32_t row = blockIdx.x, i = threadIdx.x;
  const uint32_t t = row / n_head;
  float* g = q + (size_t)row * kIdxDim;
  float v = g[i];

  const uint32_t n_nope = kIdxDim - n_rot;
  if (i >= n_nope) {
    const uint32_t j = i - n_nope;
    // theta_extrap after k doublings is pos * theta_scale^k, and k is (j/2) for this lane. The
    // host walks it multiplicatively per head; here it is one powf and no loop.
    const float theta_extrap = (float)(pos0 + t) * powf(theta_scale, (float)(j >> 1));
    float theta = freq_scale * theta_extrap;
    if (ext_factor != 0.0f) {
      const float mix = yarn_ramp_dev(lo, hi, (int)(j & ~1u)) * ext_factor;
      theta = theta * (1.0f - mix) + theta_extrap * mix;
    }
    const float c = __cosf(theta), sn = __sinf(theta);
    // The pair (j, j+1) is two adjacent lanes of the same wave, and n_nope is even, so both
    // partner lanes are always active together under xor-1 DPP16 exchange.
    const float partner = dpp_xor_lane<1u>(v);
    v = (j & 1u) ? (partner * sn + v * c) : (v * c - partner * sn);
  }

  // HADAMARD is V4's. V4.1's `fp4_act_quant` is a plain per-32 round trip with no rotation at all,
  // and the queries have to be quantised in the SAME basis as the keys or the scores are a product
  // of two different approximations. Uniform across the block, as the __syncthreads() below needs.
  if (HADAMARD) {
    r[i] = v;
    lds_barrier();
    // 128-wide Hadamard: 64 butterflies a stage, one per thread below 64.
    for (uint32_t stride = 1; stride < kIdxDim; stride <<= 1) {
      float a = 0.0f, b = 0.0f;
      uint32_t ia = 0, ib = 0;
      if (i < kIdxDim / 2u) {
        const uint32_t base = (i / stride) * 2u * stride, off = i % stride;
        ia = base + off; ib = base + stride + off;
        a = r[ia]; b = r[ib];
      }
      lds_barrier();
      if (i < kIdxDim / 2u) { r[ia] = a + b; r[ib] = a - b; }
      lds_barrier();
    }
    v = r[i] * 0.08838834764831845f;            // 1/sqrt(128)
  }

  float amax = wave_reduce_max_dpp(fabsf(v));
  amax = fmaxf(amax, 7.052966104933725e-38f);
  const float sc = exp2f(ceilf(log2f(amax / 6.0f)));
  g[i] = e2m1_round_d(fminf(6.0f, fmaxf(-6.0f, v / sc))) * sc;
}


// ---- the candidate pre-filter, level one of V4.1's two-level top-k -------------------------------
//
// `select_candidate_blocks` in the reference (model.py:583). Layer 20 scores blocks of 8 compressed
// positions by their BEST position, keeps the 2048 best blocks, and publishes that set; the index
// sources after it (24, 28, 32, 36) score with their own weights but may only SELECT inside it.
//
// ⚠️ It does not cut the scoring — every index source still computes the whole [tokens][keys] score
// plane, exactly as it did. What it cuts is the CHOICE. So this is a correctness feature and not a
// speed one, and it changes nothing at all below `candidate_topk_blocks * candidate_block_size`
// positions (16,384 here), where every block is kept.

// One block a (token, block-row) tile: bsc[t][b] = max of scores[t][s] over the block, with
// unreachable positions left out by the per-token key count.
//
// The block holding the token's NEWEST position is pinned at +inf, as the reference pins it: it is
// partly filled, so it holds the most recent tokens and could otherwise be outscored by an older
// full block.
__global__ void idx_block_max_kernel(const float* __restrict__ sc, float* __restrict__ bsc,
                                     const uint32_t* __restrict__ nkeys, uint32_t sstride,
                                     uint32_t bstride, uint32_t nb_blocks, uint32_t block,
                                     uint32_t keys_all) {
  const uint32_t t = blockIdx.y;
  const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nb_blocks) return;
  const uint32_t nk0 = nkeys ? nkeys[t] : keys_all;
  const uint32_t keys = nk0 < keys_all ? nk0 : keys_all;
  const uint32_t lo = b * block;
  float m = -INFINITY;
  if (lo < keys) {
    const uint32_t hi = min(lo + block, keys);
    const float* row = sc + (size_t)t * sstride;
    for (uint32_t s = lo; s < hi; ++s) m = fmaxf(m, row[s]);
    // The reference's `scores.masked_fill(arange(num_blocks) == last, inf)`.
    if (keys && b == (keys - 1u) / block) m = INFINITY;
  }
  bsc[(size_t)t * bstride + b] = m;
}

// Coalesced 8-key block-max for block == 8: 32 consecutive lanes read consecutive scores and
// reduce in-register over 8-lane sub-blocks with 3 DPP XOR ops.
__global__ __launch_bounds__(256) void idx_block_max_b8_kernel(
    const float* __restrict__ sc, float* __restrict__ bsc, const uint32_t* __restrict__ nkeys,
    uint32_t sstride, uint32_t bstride, uint32_t nb_blocks, uint32_t keys_all) {
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t blk = blockIdx.x * 32u + (tid >> 3);
  const uint32_t lane8 = tid & 7u;
  const uint32_t nk0 = nkeys ? nkeys[t] : keys_all;
  const uint32_t keys = nk0 < keys_all ? nk0 : keys_all;
  const uint32_t lo = blk * 8u;
  const uint32_t s = lo + lane8;
  float v = (blk < nb_blocks && s < keys) ? sc[(size_t)t * sstride + s] : -INFINITY;
  v = fmaxf(v, dpp_xor_lane<1u>(v));
  v = fmaxf(v, dpp_xor_lane<2u>(v));
  v = fmaxf(v, dpp_xor_lane<4u>(v));
  if (lane8 == 0u && blk < nb_blocks) {
    if (lo < keys && keys && blk == (keys - 1u) / 8u) v = INFINITY;
    bsc[(size_t)t * bstride + blk] = v;
  }
}

// Level two's input: everything outside the published set becomes unreachable, so the layer's own
// top-k can only pick inside it. In place, because the score plane is consumed by the top-k
// immediately and read by nothing else.
__global__ void idx_apply_cand_kernel(float* __restrict__ sc, const uint8_t* __restrict__ cand,
                                      const uint32_t* __restrict__ nkeys, uint32_t sstride,
                                      uint32_t cstride, uint32_t block, uint32_t keys_all) {
  const uint32_t t = blockIdx.y;
  const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t nk0 = nkeys ? nkeys[t] : keys_all;
  const uint32_t keys = nk0 < keys_all ? nk0 : keys_all;
  if (s >= keys) return;
  if (!cand[(size_t)t * cstride + s / block]) sc[(size_t)t * sstride + s] = -INFINITY;
}

// ---- W3-2a: Gather-only candidate scorer & top-k ------------------------------------------------
//
// Consumer layers (24, 28, 32, 36) score ONLY the `cand_n[t] * cand_block` keys named in
// `cand_ids[t][0..cand_n[t]-1]` and run top-k directly over those compact scores, emitting
// ascending global key indices into `adm` (or setting dense `mask` bits).
template <bool ExactHeadOrder, uint32_t FixedBlock, uint32_t KPT = 1u,
          uint32_t MaxHeads = kIdxDecHeads, bool NT_SCORE = false>
__global__ __launch_bounds__(kThreads) void indexer_scores_cand_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ qs, const uint8_t* __restrict__ k8,
    const float* __restrict__ ks, const float* __restrict__ hw,
    const uint16_t* __restrict__ cand_ids, const uint32_t* __restrict__ cand_n,
    const uint32_t* __restrict__ nkeys, float* __restrict__ out, uint32_t n_keys, uint32_t n_head,
    uint32_t cand_stride, uint32_t cand_block, uint32_t cand_max_blocks, uint32_t out_stride,
    uint32_t tiles_per_blk = 1u) {
  __shared__ __align__(16) uint8_t s_q[MaxHeads * kQLd];
  __shared__ float s_w[MaxHeads];

  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t c = lane & 15u, hlf = lane >> 4;
  const uint32_t tok = blockIdx.z;

  const uint32_t nc_cap = cand_max_blocks < cand_stride ? cand_max_blocks : cand_stride;
  const uint32_t nc0 = cand_n ? cand_n[tok] : nc_cap;
  const uint32_t nc = nc0 < nc_cap ? nc0 : nc_cap;
  const uint32_t n_cand_keys = nc * cand_block;
  constexpr uint32_t kpb = KPT * kWaves * 16u;
  const uint32_t tile0 = blockIdx.x * tiles_per_blk;
  if (tile0 * kpb >= n_cand_keys) return;

  const uint32_t tok_keys0 = nkeys ? nkeys[tok] : n_keys;
  const uint32_t tok_keys = tok_keys0 < n_keys ? tok_keys0 : n_keys;
  const bool k8_aligned16 = (reinterpret_cast<uintptr_t>(k8) & 15u) == 0u;
  const uint8_t* const q8_b = q8 + (size_t)tok * n_head * kD;
  const float* const hw_b = hw + (size_t)tok * n_head;
  const float qs_b = qs[tok];

  // Track 610C (C4): When all heads fit in s_q (n_head <= MaxHeads), hoist Q/hw LDS staging ONCE
  // across `tiles_per_blk` key tiles, avoiding redundant Q global loads and lds_barrier() calls.
  if (n_head <= MaxHeads) {
    const uint32_t n_stage_pad = (n_head + 15u) & ~15u;
    for (uint32_t i = tid; i < n_stage_pad * (kD / 16u); i += kThreads) {
      const uint32_t row = i / (kD / 16u), dq = (i % (kD / 16u)) * 16u;
      const uint4 qv = (row < n_head)
                           ? *(const uint4*)(q8_b + (size_t)row * kD + dq)
                           : make_uint4(0u, 0u, 0u, 0u);
      uint8_t* dst = s_q + (size_t)row * kQLd + dq;
      *(uint64_t*)(dst + 0) = *(const uint64_t*)&qv.x;
      *(uint64_t*)(dst + 8) = *(const uint64_t*)&qv.z;
    }
    if (tid < MaxHeads) s_w[tid] = (tid < n_head) ? hw_b[tid] : 0.0f;
    lds_barrier();

    for (uint32_t ti = 0u; ti < tiles_per_blk; ++ti) {
      const uint32_t tile_idx = tile0 + ti;
      if (tile_idx * kpb >= n_cand_keys) break;

      uint32_t u[KPT];
      bool in_cand[KPT];
      bool live_key[KPT];
      float kscale[KPT];
      wmma::i2v bf[KPT][kD / 16u];
#pragma unroll
      for (uint32_t kp = 0u; kp < KPT; ++kp) {
        u[kp] = tile_idx * kpb + (kp * kWaves + wave) * 16u + c;
        in_cand[kp] = (u[kp] < n_cand_keys) && (u[kp] < out_stride);
        uint32_t key = 0u;
        live_key[kp] = false;
        if (in_cand[kp]) {
          const uint32_t blk_w = (FixedBlock > 0u) ? FixedBlock : cand_block;
          const uint32_t j = (FixedBlock > 0u) ? (u[kp] / FixedBlock) : (u[kp] / cand_block);
          const uint32_t r =
              (FixedBlock > 0u) ? (u[kp] & (FixedBlock - 1u)) : (u[kp] - j * cand_block);
          const uint32_t b = (uint32_t)cand_ids[(size_t)tok * cand_stride + j];
          key = b * blk_w + r;
          live_key[kp] = (key < tok_keys);
        }
        const uint8_t* row_kp = k8 + (size_t)(live_key[kp] ? key : 0u) * kD;
        if (k8_aligned16) {
          const uint4* ku4 = reinterpret_cast<const uint4*>(row_kp);
#pragma unroll
          for (uint32_t d2 = 0; d2 < kD / 32u; ++d2) {
            const uint4 uv = ku4[2u * d2 + hlf];
            const uint32_t ex0 = dpp_xor_lane<16>(hlf == 0u ? uv.z : uv.x);
            const uint32_t ex1 = dpp_xor_lane<16>(hlf == 0u ? uv.w : uv.y);
            bf[kp][2u * d2 + 0u] = wmma::i2v{
                static_cast<int>(hlf == 0u ? uv.x : ex0),
                static_cast<int>(hlf == 0u ? uv.y : ex1)};
            bf[kp][2u * d2 + 1u] = wmma::i2v{
                static_cast<int>(hlf == 0u ? ex0 : uv.z),
                static_cast<int>(hlf == 0u ? ex1 : uv.w)};
          }
        } else {
          const uint8_t* kp_p = row_kp + hlf * 8u;
#pragma unroll
          for (uint32_t d = 0; d < kD / 16u; ++d) bf[kp][d] = *(const wmma::i2v*)(kp_p + d * 16u);
        }
        kscale[kp] = live_key[kp] ? ks[key] : 0.0f;
      }

      float sum[KPT];
#pragma unroll
      for (uint32_t kp = 0u; kp < KPT; ++kp) sum[kp] = 0.0f;

      for (uint32_t mt = 0; mt < n_head; mt += 16u) {
        wmma::i2v af[kD / 16u];
        const uint8_t* qp = s_q + (size_t)(mt + c) * kQLd + hlf * 8u;
#pragma unroll
        for (uint32_t d = 0; d < kD / 16u; ++d) af[d] = *(const wmma::i2v*)(qp + d * 16u);
#pragma unroll
        for (uint32_t kp = 0u; kp < KPT; ++kp) {
          wmma::f8v acc = wmma::acc_zero();
#pragma unroll
          for (uint32_t d = 0; d < kD / 16u; ++d) acc = wmma::mma_fp8(af[d], bf[kp][d], acc);
          if constexpr (!ExactHeadOrder) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
              sum[kp] += s_w[mt + hlf * 8u + (uint32_t)j] * fmaxf(acc[j], 0.0f);
          } else {
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const uint32_t hr = mt + hlf * 8u + (uint32_t)j;
              v[j] = (hr < n_head) ? (s_w[hr] * fmaxf(acc[j], 0.0f)) : 0.0f;
            }
            float uval[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) uval[j] = dpp_xor_lane<16u>(v[j]);
            if (hlf == 0u) {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                if (mt + (uint32_t)j < n_head) sum[kp] += v[j];
              }
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                if (mt + 8u + (uint32_t)j < n_head) sum[kp] += uval[j];
              }
            }
          }
        }
      }
#pragma unroll
      for (uint32_t kp = 0u; kp < KPT; ++kp) {
        if constexpr (!ExactHeadOrder) sum[kp] += dpp_xor_lane<16u>(sum[kp]);
        if (hlf == 0u && in_cand[kp]) {
          aff::store_nt<NT_SCORE>(
              &out[(size_t)tok * out_stride + u[kp]],
              live_key[kp] ? (sum[kp] * qs_b * kscale[kp]) : -INFINITY);
        }
      }
    }
    return;
  }

  for (uint32_t ti = 0u; ti < tiles_per_blk; ++ti) {
    const uint32_t tile_idx = tile0 + ti;
    if (tile_idx * kpb >= n_cand_keys) break;
    if (ti > 0u) lds_barrier();
    uint32_t u[KPT];
    bool in_cand[KPT];
    bool live_key[KPT];
    float kscale[KPT];
    wmma::i2v bf[KPT][kD / 16u];
#pragma unroll
    for (uint32_t kp = 0u; kp < KPT; ++kp) {
      u[kp] = tile_idx * kpb + (kp * kWaves + wave) * 16u + c;
      in_cand[kp] = (u[kp] < n_cand_keys) && (u[kp] < out_stride);
      uint32_t key = 0u;
      live_key[kp] = false;
      if (in_cand[kp]) {
        const uint32_t blk_w = (FixedBlock > 0u) ? FixedBlock : cand_block;
        const uint32_t j = (FixedBlock > 0u) ? (u[kp] / FixedBlock) : (u[kp] / cand_block);
        const uint32_t r =
            (FixedBlock > 0u) ? (u[kp] & (FixedBlock - 1u)) : (u[kp] - j * cand_block);
        const uint32_t b = (uint32_t)cand_ids[(size_t)tok * cand_stride + j];
        key = b * blk_w + r;
        live_key[kp] = (key < tok_keys);
      }
      const uint8_t* row_kp = k8 + (size_t)(live_key[kp] ? key : 0u) * kD;
      if (k8_aligned16) {
        const uint4* ku4 = reinterpret_cast<const uint4*>(row_kp);
#pragma unroll
        for (uint32_t d2 = 0; d2 < kD / 32u; ++d2) {
          const uint4 uv = ku4[2u * d2 + hlf];
          const uint32_t ex0 = dpp_xor_lane<16>(hlf == 0u ? uv.z : uv.x);
          const uint32_t ex1 = dpp_xor_lane<16>(hlf == 0u ? uv.w : uv.y);
          bf[kp][2u * d2 + 0u] = wmma::i2v{
              static_cast<int>(hlf == 0u ? uv.x : ex0),
              static_cast<int>(hlf == 0u ? uv.y : ex1)};
          bf[kp][2u * d2 + 1u] = wmma::i2v{
              static_cast<int>(hlf == 0u ? ex0 : uv.z),
              static_cast<int>(hlf == 0u ? ex1 : uv.w)};
        }
      } else {
        const uint8_t* kp_p = row_kp + hlf * 8u;
#pragma unroll
        for (uint32_t d = 0; d < kD / 16u; ++d) bf[kp][d] = *(const wmma::i2v*)(kp_p + d * 16u);
      }
      kscale[kp] = live_key[kp] ? ks[key] : 0.0f;
    }

    float sum[KPT];
#pragma unroll
    for (uint32_t kp = 0u; kp < KPT; ++kp) sum[kp] = 0.0f;

    for (uint32_t hg = 0; hg < n_head; hg += MaxHeads) {
      if (hg > 0u) lds_barrier();
      const uint32_t n_stage = (n_head - hg < MaxHeads) ? (n_head - hg) : MaxHeads;
      const uint32_t n_stage_pad = (n_stage + 15u) & ~15u;
      for (uint32_t i = tid; i < n_stage_pad * (kD / 16u); i += kThreads) {
        const uint32_t row = i / (kD / 16u), dq = (i % (kD / 16u)) * 16u;
        const uint4 qv = (row < n_stage)
                             ? *(const uint4*)(q8_b + (size_t)(hg + row) * kD + dq)
                             : make_uint4(0u, 0u, 0u, 0u);
        uint8_t* dst = s_q + (size_t)row * kQLd + dq;
        *(uint64_t*)(dst + 0) = *(const uint64_t*)&qv.x;
        *(uint64_t*)(dst + 8) = *(const uint64_t*)&qv.z;
      }
      if (tid < MaxHeads) s_w[tid] = (tid < n_stage) ? hw_b[hg + tid] : 0.0f;
      lds_barrier();

      for (uint32_t mt = 0; mt < n_stage; mt += 16u) {
        wmma::i2v af[kD / 16u];
        const uint8_t* qp = s_q + (size_t)(mt + c) * kQLd + hlf * 8u;
#pragma unroll
        for (uint32_t d = 0; d < kD / 16u; ++d) af[d] = *(const wmma::i2v*)(qp + d * 16u);
#pragma unroll
        for (uint32_t kp = 0u; kp < KPT; ++kp) {
          wmma::f8v acc = wmma::acc_zero();
#pragma unroll
          for (uint32_t d = 0; d < kD / 16u; ++d) acc = wmma::mma_fp8(af[d], bf[kp][d], acc);
          if constexpr (!ExactHeadOrder) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
              sum[kp] += s_w[mt + hlf * 8u + (uint32_t)j] * fmaxf(acc[j], 0.0f);
          } else {
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const uint32_t hr = mt + hlf * 8u + (uint32_t)j;
              v[j] = (hr < n_stage) ? (s_w[hr] * fmaxf(acc[j], 0.0f)) : 0.0f;
            }
            float uval[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) uval[j] = dpp_xor_lane<16u>(v[j]);
            if (hlf == 0u) {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                if (mt + (uint32_t)j < n_stage) sum[kp] += v[j];
              }
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                if (mt + 8u + (uint32_t)j < n_stage) sum[kp] += uval[j];
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (uint32_t kp = 0u; kp < KPT; ++kp) {
      if constexpr (!ExactHeadOrder) sum[kp] += dpp_xor_lane<16u>(sum[kp]);
      if (hlf == 0u && in_cand[kp]) {
        aff::store_nt<NT_SCORE>(
            &out[(size_t)tok * out_stride + u[kp]],
            live_key[kp] ? (sum[kp] * qs_b * kscale[kp]) : -INFINITY);
      }
    }
  }
}

__device__ __forceinline__ uint32_t cand_row_len(const uint32_t* __restrict__ cand_n, uint32_t t,
                                                 uint32_t sstride, uint32_t cand_stride,
                                                 uint32_t cand_block, uint32_t cand_max_blocks) {
  const uint32_t nc_cap = cand_max_blocks < cand_stride ? cand_max_blocks : cand_stride;
  const uint32_t nc0 = cand_n ? cand_n[t] : nc_cap;
  const uint32_t nc = nc0 < nc_cap ? nc0 : nc_cap;
  const uint32_t n_cand = nc * cand_block;
  return n_cand < sstride ? n_cand : sstride;
}

__global__ __launch_bounds__(kTopkThr) void idx_clear_mask_kernel(
    uint8_t* __restrict__ mask, uint32_t mstride, uint32_t mlen,
    uint32_t* __restrict__ admn, uint32_t* __restrict__ cand_n_out) {
  if (threadIdx.x == 0u) {
    if (admn) admn[blockIdx.x] = 0u;
    if (cand_n_out) cand_n_out[blockIdx.x] = 0u;
  }
  if (!mask) return;
  uint8_t* row = mask + (size_t)blockIdx.x * mstride;
  clear_mask_row(row, 0u, mlen, threadIdx.x);
}

template <uint32_t FixedBlock, bool V2, bool V3 = false>
__global__ __launch_bounds__(kTopkThr) void idx_topk_cand_mask_kernel(
    const float* __restrict__ cand_scores, uint8_t* __restrict__ mask,
    const uint16_t* __restrict__ cand_ids, const uint32_t* __restrict__ cand_n, uint32_t sstride,
    uint32_t cand_stride, uint32_t cand_block, uint32_t cand_max_blocks, uint32_t mstride,
    uint32_t mlen, uint32_t k, uint32_t* __restrict__ adm, uint32_t* __restrict__ admn,
    uint32_t adm_stride) {
  constexpr uint32_t HCAP = V2 ? 2048u : 256u;
  __shared__ union {
    uint32_t hist[HCAP];
    struct {
      uint32_t keys[V3 ? kTieCap : 1u];
      uint32_t ids[V3 ? kTieCap : 1u];
    } eq;
  } s_u;
  __shared__ union {
    uint32_t tie[kTieCap];
    uint32_t gt_idx[V3 ? kV3TopkMax : 1u];
  } s_tie_u;
  __shared__ uint32_t s_wc[2u * kTopkWaves];
  __shared__ uint32_t s_prefix, s_need, s_gt, s_b, s_any, s_nt, s_base, s_tie_end;
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* sc = cand_scores + (size_t)t * sstride;
  const uint16_t* cids = cand_ids + (size_t)t * cand_stride;
  uint8_t* row = mask ? (mask + (size_t)t * mstride) : nullptr;
  const uint32_t n_keys =
      cand_row_len(cand_n, t, sstride, cand_stride, cand_block, cand_max_blocks);

  if (row) {
    clear_mask_row(row, 0u, mlen, tid);
    lds_barrier();
  }
  if (n_keys <= k) {
    if (row) {
      for (uint32_t i = tid; i < n_keys; i += kTopkThr) {
        if (mono(sc[i]) > KEY_NEG_INF) {
          const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, i);
          if (g < mlen) row[g] = 1u;
        }
      }
    }
    if (adm) {
      compact_admitted_cand<FixedBlock>(sc, cids, cand_block, n_keys, KEY_NEG_INF, 0u, tid,
                                        adm + (size_t)t * adm_stride, adm_stride, s_wc, &s_base);
      if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
    }
    return;
  }
  if (tid == 0) { s_prefix = 0; s_need = k; s_gt = 0; }
  lds_barrier();

  const bool sc_aligned16 = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0u;
  const uint32_t T8 = sc_aligned16 ? (n_keys >> 3) : 0u;
  constexpr int n_passes = V2 ? 3 : 4;
  for (int pass = 0; pass < n_passes; ++pass) {
    const int sh = V2 ? (pass == 0 ? 21 : (pass == 1 ? 10 : 0)) : (24 - pass * 8);
    const uint32_t nbins = V2 ? (pass < 2 ? 2048u : 1024u) : 256u;
    const uint32_t bmsk = nbins - 1u;
    const uint32_t msk =
        V2 ? (pass == 0 ? 0u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u))
           : (pass == 0 ? 0u : (0xFFFFFFFFu << (sh + 8)));
    for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) s_u.hist[bi] = 0u;
    lds_barrier();
    const uint32_t pre = s_prefix;
    for (uint32_t i = tid; i < T8; i += kTopkThr) {
      const uint4 v0 = ((const uint4*)sc)[2 * i + 0];
      const uint4 v1 = ((const uint4*)sc)[2 * i + 1];
      const uint32_t ks[8] = {
        mono_u(v0.x), mono_u(v0.y), mono_u(v0.z), mono_u(v0.w),
        mono_u(v1.x), mono_u(v1.y), mono_u(v1.z), mono_u(v1.w)
      };
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t key = ks[j];
        hist_add(s_u.hist, (key >> sh) & bmsk, (key > KEY_NEG_INF) && ((key & msk) == pre));
      }
    }
    for (uint32_t i = T8 * 8u + tid; i < n_keys; i += kTopkThr) {
      const uint32_t key = mono(sc[i]);
      hist_add(s_u.hist, (key >> sh) & bmsk, (key > KEY_NEG_INF) && ((key & msk) == pre));
    }
    lds_barrier();
    uint32_t b = 0, acc = 0;
    if constexpr (V2) {
      if (pass < 2) hist_scan_v2<2048u>(s_u.hist, &s_b, &s_any, s_need, tid, &b, &acc);
      else          hist_scan_v2<1024u>(s_u.hist, &s_b, &s_any, s_need, tid, &b, &acc);
    } else {
      hist_scan(s_u.hist, &s_b, &s_any, s_need, tid, &b, &acc);
    }
    if (pass == 0 && !s_any) {
      if (tid == 0) {
        s_prefix = KEY_NEG_INF;
        s_need = 0;
      }
      break;
    }
    if constexpr (V3) {
      if (pass == 0) {
        const uint32_t eq_cnt = s_u.hist[b] - acc;
        if (eq_cnt <= kTieCap && (k <= kV3TopkMax || (row != nullptr && adm == nullptr))) {
          const uint32_t need_in_bin = k - acc;
          const bool collect_gt = (k <= kV3TopkMax) && (adm != nullptr);
          lds_barrier();
          if (tid == 0u) { s_nt = 0u; s_base = 0u; }
          lds_barrier();
          for (uint32_t i = tid; i < T8; i += kTopkThr) {
            const uint4 v0 = ((const uint4*)sc)[2 * i + 0];
            const uint4 v1 = ((const uint4*)sc)[2 * i + 1];
            const uint32_t ks[8] = {
              mono_u(v0.x), mono_u(v0.y), mono_u(v0.z), mono_u(v0.w),
              mono_u(v1.x), mono_u(v1.y), mono_u(v1.z), mono_u(v1.w)
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const uint32_t idx = i * 8u + (uint32_t)j;
              const uint32_t key = ks[j];
              const bool finite = (key > KEY_NEG_INF);
              const uint32_t bin = key >> 21;
              const bool is_gt = finite && (bin > b);
              const bool is_eq = finite && (bin == b);
              if (row && is_gt) {
                const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, idx);
                if (g < mlen) row[g] = 1u;
              }
              if (collect_gt) {
                wave_append_u32(is_gt, idx, &s_base, s_tie_u.gt_idx, kV3TopkMax);
              }
              wave_append_kv(is_eq, key, idx, &s_nt, s_u.eq.keys, s_u.eq.ids, kTieCap);
            }
          }
          for (uint32_t i = T8 * 8u + tid; i < n_keys; i += kTopkThr) {
            const uint32_t key = mono(sc[i]);
            const bool finite = (key > KEY_NEG_INF);
            const uint32_t bin = key >> 21;
            const bool is_gt = finite && (bin > b);
            const bool is_eq = finite && (bin == b);
            if (row && is_gt) {
              const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, i);
              if (g < mlen) row[g] = 1u;
            }
            if (collect_gt) {
              wave_append_u32(is_gt, i, &s_base, s_tie_u.gt_idx, kV3TopkMax);
            }
            wave_append_kv(is_eq, key, i, &s_nt, s_u.eq.keys, s_u.eq.ids, kTieCap);
          }
          lds_barrier();
          if (need_in_bin == eq_cnt) {
            if (tid < eq_cnt) {
              const uint32_t ia = s_u.eq.ids[tid];
              if (row) {
                const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, ia);
                if (g < mlen) row[g] = 1u;
              }
              if (collect_gt && acc + tid < kV3TopkMax) s_tie_u.gt_idx[acc + tid] = ia;
            }
          } else if (tid < eq_cnt) {
            const uint32_t ka = s_u.eq.keys[tid];
            const uint32_t ia = s_u.eq.ids[tid];
            uint32_t rank = 0u;
#pragma unroll 4
            for (uint32_t b_i = 0u; b_i < eq_cnt; ++b_i) {
              const uint32_t kb = s_u.eq.keys[b_i];
              const uint32_t ib = s_u.eq.ids[b_i];
              if ((kb > ka) || (kb == ka && ib < ia)) ++rank;
            }
            if (rank < need_in_bin) {
              if (row) {
                const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, ia);
                if (g < mlen) row[g] = 1u;
              }
              if (collect_gt && acc + rank < kV3TopkMax) s_tie_u.gt_idx[acc + rank] = ia;
            }
          }
          if (collect_gt) {
            lds_barrier();
            lds_bitonic_sort_u32(s_tie_u.gt_idx, k, tid);
            if (tid < k) {
              adm[(size_t)t * adm_stride + tid] =
                  cand_global_key<FixedBlock>(cids, cand_block, s_tie_u.gt_idx[tid]);
            }
            if (tid == 0u) admn[t] = k;
          }
          return;
        }
      }
    }
    if (tid == 0) {
      s_gt += acc;
      s_need -= acc;
      s_prefix = pre | (b << sh);
    }
    lds_barrier();
  }

  const uint32_t T = s_prefix, need = s_need;
  if (tid == 0) s_nt = 0;
  lds_barrier();
  for (uint32_t i = tid; i < T8; i += kTopkThr) {
    const uint4 v0 = ((const uint4*)sc)[2 * i + 0];
    const uint4 v1 = ((const uint4*)sc)[2 * i + 1];
    const uint32_t ks[8] = {
      mono_u(v0.x), mono_u(v0.y), mono_u(v0.z), mono_u(v0.w),
      mono_u(v1.x), mono_u(v1.y), mono_u(v1.z), mono_u(v1.w)
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t idx = i * 8u + (uint32_t)j;
      const uint32_t key = ks[j];
      if (row && (key > T) && (key > KEY_NEG_INF)) {
        const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, idx);
        if (g < mlen) row[g] = 1u;
      }
      if (key == T && key > KEY_NEG_INF) {
        const uint32_t p = atomicAdd(&s_nt, 1u);
        if (p < kTieCap) s_tie_u.tie[p] = idx;
      }
    }
  }
  for (uint32_t i = T8 * 8u + tid; i < n_keys; i += kTopkThr) {
    const uint32_t key = mono(sc[i]);
    if (row && (key > T) && (key > KEY_NEG_INF)) {
      const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, i);
      if (g < mlen) row[g] = 1u;
    }
    if (key == T && key > KEY_NEG_INF) {
      const uint32_t p = atomicAdd(&s_nt, 1u);
      if (p < kTieCap) s_tie_u.tie[p] = i;
    }
  }
  __syncthreads();
  if (row) {
    tie_admit_cand<FixedBlock>(s_tie_u.tie, s_nt, need, tid, sc, cids, cand_block, row, n_keys,
                               mlen, T);
  }
  if (adm) {
    if (row) lds_barrier();
    tie_cutoff_excl(s_tie_u.tie, s_nt, need, tid, sc, n_keys, T, &s_tie_end);
    lds_barrier();
    compact_admitted_cand<FixedBlock>(sc, cids, cand_block, n_keys, T, s_tie_end, tid,
                                      adm + (size_t)t * adm_stride, adm_stride, s_wc, &s_base);
    if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
  }
}

__global__ __launch_bounds__(kTopkThr) void idx_topk_cand_hist_kernel(
    const float* __restrict__ cand_scores, const uint32_t* __restrict__ cand_n, uint32_t sstride,
    uint32_t cand_stride, uint32_t cand_block, uint32_t cand_max_blocks, uint32_t k, int sh,
    uint32_t nbins, uint32_t msk, uint32_t* __restrict__ hist, uint32_t* __restrict__ state,
    bool allow_v3) {
  __shared__ uint32_t s_h[kTopkHist];
  __shared__ uint32_t s_last, s_b, s_any;
  const uint32_t t = blockIdx.y, tid = threadIdx.x;
  const float* sc = cand_scores + (size_t)t * sstride;
  const uint32_t n_keys =
      cand_row_len(cand_n, t, sstride, cand_stride, cand_block, cand_max_blocks);
  uint32_t* g_h = hist + (size_t)t * kTopkHist;
  uint32_t* g_s = state + (size_t)t * 4u;
  const bool is_first = (msk == 0u);
  if (n_keys <= k) return;
  if (!is_first && ((g_s[0] == KEY_NEG_INF && g_s[1] == 0u) || (g_s[2] & 0x80000000u) != 0u)) {
    return;
  }

  const uint32_t bmsk = nbins - 1u;
  for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) s_h[bi] = 0u;
  lds_barrier();
  const uint32_t pre = is_first ? 0u : g_s[0];
  const uint32_t per = (n_keys + gridDim.x - 1u) / gridDim.x;
  const uint32_t lo = blockIdx.x * per;
  const uint32_t hi = (lo + per < n_keys) ? lo + per : n_keys;
  for (uint32_t i = lo + tid; i < hi; i += kTopkThr) {
    const uint32_t key = mono(sc[i]);
    hist_add(s_h, (key >> sh) & bmsk, (key > KEY_NEG_INF) && ((key & msk) == pre));
  }
  lds_barrier();
  for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) {
    if (s_h[bi]) atomicAdd(&g_h[bi], s_h[bi]);
  }
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  __threadfence();
#endif
  lds_barrier();
  if (tid == 0) {
    s_last = (__hip_atomic_fetch_add(&g_s[3], 1u, __ATOMIC_RELEASE,
                                     __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u)
                 ? 1u
                 : 0u;
  }
  lds_barrier();
  if (!s_last) return;
#ifdef __HIP_DEVICE_COMPILE__
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
  __threadfence();
#endif
  const uint32_t need = is_first ? k : g_s[1];
  for (uint32_t bi = tid; bi < nbins; bi += kTopkThr) {
    s_h[bi] = g_h[bi];
    g_h[bi] = 0u;
  }
  lds_barrier();
  uint32_t b = 0, acc = 0;
  if (nbins == 2048u)      hist_scan_v2<2048u>(s_h, &s_b, &s_any, need, tid, &b, &acc);
  else if (nbins == 1024u) hist_scan_v2<1024u>(s_h, &s_b, &s_any, need, tid, &b, &acc);
  else                     hist_scan(s_h, &s_b, &s_any, need, tid, &b, &acc);
  if (tid == 0) {
    if (is_first && !s_any) {
      g_s[0] = KEY_NEG_INF;
      g_s[1] = 0u;
      g_s[2] = 0u;
    } else {
      const uint32_t eq_cnt = (is_first && allow_v3) ? (s_h[b] - acc) : 0u;
      if (is_first && allow_v3 && k <= kV3TopkMax && eq_cnt <= kTieCap) {
        g_s[0] = acc;
        g_s[1] = need - acc;
        g_s[2] = b | 0x80000000u;
      } else {
        g_s[0] = pre | (b << sh);
        g_s[1] = need - acc;
        g_s[2] = ((is_first ? 0u : g_s[2]) + acc) & 0x7FFFFFFFu;
      }
    }
    g_s[3] = 0;
  }
}

template <uint32_t FixedBlock>
__global__ __launch_bounds__(kTopkThr) void idx_topk_cand_mark_kernel(
    const float* __restrict__ cand_scores, uint8_t* __restrict__ mask,
    const uint16_t* __restrict__ cand_ids, const uint32_t* __restrict__ cand_n, uint32_t sstride,
    uint32_t cand_stride, uint32_t cand_block, uint32_t cand_max_blocks, uint32_t mstride,
    uint32_t mlen, uint32_t k, const uint32_t* __restrict__ state, uint32_t* __restrict__ tie) {
  const uint32_t t = blockIdx.y, tid = threadIdx.x;
  const float* sc = cand_scores + (size_t)t * sstride;
  const uint16_t* cids = cand_ids + (size_t)t * cand_stride;
  uint8_t* row = mask ? (mask + (size_t)t * mstride) : nullptr;
  const uint32_t n_keys =
      cand_row_len(cand_n, t, sstride, cand_stride, cand_block, cand_max_blocks);
  const uint32_t str = kTopkThr * gridDim.x;
  const uint32_t g0 = blockIdx.x * kTopkThr + tid;
  if (n_keys <= k) {
    if (row) {
      for (uint32_t i = g0; i < n_keys; i += str) {
        if (mono(sc[i]) > KEY_NEG_INF) {
          const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, i);
          if (g < mlen) row[g] = 1u;
        }
      }
    }
    return;
  }
  const uint32_t st2 = state[(size_t)t * 4u + 2u];
  uint32_t* g_t = tie + (size_t)t * kTieStride;
  if (st2 & 0x80000000u) {
    const uint32_t thr_bin = st2 & 0x7FFu;
    for (uint32_t i = g0; i < n_keys; i += str) {
      const uint32_t key = mono(sc[i]);
      const bool finite = (key > KEY_NEG_INF);
      const uint32_t bin = key >> 21;
      if (row && finite && bin > thr_bin) {
        const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, i);
        if (g < mlen) row[g] = 1u;
      }
      wave_append_kv_interleaved(finite && bin == thr_bin, key, i, g_t, kTieCap);
    }
    return;
  }
  const uint32_t T = state[(size_t)t * 4u];
  for (uint32_t i = g0; i < n_keys; i += str) {
    const uint32_t key = mono(sc[i]);
    if (row && (key > T) && (key > KEY_NEG_INF)) {
      const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, i);
      if (g < mlen) row[g] = 1u;
    }
    if (key == T && key > KEY_NEG_INF) {
      const uint32_t p = atomicAdd(&g_t[0], 1u);
      if (p < kTieCap) g_t[1u + p] = i;
    }
  }
}

template <uint32_t FixedBlock, bool V3>
__global__ __launch_bounds__(kTopkThr) void idx_topk_cand_tie_kernel(
    const float* __restrict__ cand_scores, uint8_t* __restrict__ mask,
    const uint16_t* __restrict__ cand_ids, const uint32_t* __restrict__ cand_n, uint32_t sstride,
    uint32_t cand_stride, uint32_t cand_block, uint32_t cand_max_blocks, uint32_t mstride,
    uint32_t mlen, uint32_t k, const uint32_t* __restrict__ state, uint32_t* __restrict__ tie,
    uint32_t* __restrict__ adm, uint32_t* __restrict__ admn, uint32_t adm_stride) {
  __shared__ std::conditional_t<V3, V3TieStorage, V2TieStorage> s_u;
  __shared__ uint32_t s_wc[2u * kTopkWaves];
  __shared__ uint32_t s_base, s_tie_end;
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* sc = cand_scores + (size_t)t * sstride;
  const uint16_t* cids = cand_ids + (size_t)t * cand_stride;
  uint8_t* row = mask ? (mask + (size_t)t * mstride) : nullptr;
  const uint32_t n_keys =
      cand_row_len(cand_n, t, sstride, cand_stride, cand_block, cand_max_blocks);
  if (n_keys <= k) {
    if (adm) {
      compact_admitted_cand<FixedBlock>(sc, cids, cand_block, n_keys, KEY_NEG_INF, 0u, tid,
                                        adm + (size_t)t * adm_stride, adm_stride, s_wc, &s_base);
      if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
    }
    return;
  }
  uint32_t* g_t = tie + (size_t)t * kTieStride;
  const uint32_t nt = g_t[0];
  const uint32_t nc = nt < kTieCap ? nt : kTieCap;
  const uint32_t need = state[(size_t)t * 4u + 1u];
  if constexpr (V3) {
    __shared__ uint32_t s_T;
    const uint32_t st2 = state[(size_t)t * 4u + 2u];
    if (st2 & 0x80000000u) {
      for (uint32_t i = tid; i < nc; i += kTopkThr) {
        s_u.eq.keys[i] = g_t[1u + 2u * i + 0u];
        s_u.eq.ids[i] = g_t[1u + 2u * i + 1u];
      }
      if (tid == 0u) { s_T = 0u; s_tie_end = 0u; }
      lds_barrier();
      if (tid == 0u) g_t[0] = 0u;
      if (tid < nc) {
        const uint32_t ka = s_u.eq.keys[tid];
        const uint32_t ia = s_u.eq.ids[tid];
        uint32_t rank = 0u;
#pragma unroll 4
        for (uint32_t b_i = 0u; b_i < nc; ++b_i) {
          const uint32_t kb = s_u.eq.keys[b_i];
          const uint32_t ib = s_u.eq.ids[b_i];
          if ((kb > ka) || (kb == ka && ib < ia)) ++rank;
        }
        if (row && rank < need) {
          const uint32_t g = cand_global_key<FixedBlock>(cids, cand_block, ia);
          if (g < mlen) row[g] = 1u;
        }
        if (adm && rank + 1u == need) {
          s_T = ka;
          s_tie_end = (ia < UINT32_MAX) ? (ia + 1u) : UINT32_MAX;
        }
      }
      if (adm) {
        lds_barrier();
        compact_admitted_cand<FixedBlock>(sc, cids, cand_block, n_keys, s_T, s_tie_end, tid,
                                          adm + (size_t)t * adm_stride, adm_stride, s_wc, &s_base);
        if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
      }
      return;
    }
  }
  for (uint32_t i = tid; i < nc; i += kTopkThr) s_u.tie[i] = g_t[1u + i];
  lds_barrier();
  const uint32_t T = state[(size_t)t * 4u];
  if (row) {
    tie_admit_cand<FixedBlock>(s_u.tie, nt, need, tid, sc, cids, cand_block, row, n_keys, mlen, T);
  }
  if (adm) {
    if (row) lds_barrier();
    tie_cutoff_excl(s_u.tie, nt, need, tid, sc, n_keys, T, &s_tie_end);
  }
  lds_barrier();
  if (tid == 0) g_t[0] = 0;
  if (adm) {
    compact_admitted_cand<FixedBlock>(sc, cids, cand_block, n_keys, T, s_tie_end, tid,
                                      adm + (size_t)t * adm_stride, adm_stride, s_wc, &s_base);
    if (tid == 0) admn[t] = s_base < adm_stride ? s_base : adm_stride;
  }
}

void idx_topk_mask_dispatch(const float* scores, uint8_t* mask, const uint32_t* nkeys, uint32_t nb,
                            uint32_t stride, uint32_t max_keys, uint32_t mstride, uint32_t mlen,
                            uint32_t k, void* stream, const TopkScratch* sp, uint32_t* adm,
                            uint32_t* admn, uint32_t adm_stride, uint16_t* cand_ids_out,
                            uint32_t* cand_n_out, uint32_t cand_stride) {
  if (!nb || !stride || !max_keys) return;
  if (adm && (!admn || adm_stride < k)) { adm = nullptr; admn = nullptr; }
  if (cand_ids_out && (!cand_n_out || cand_stride < k)) {
    cand_ids_out = nullptr; cand_n_out = nullptr;
  }
  if (!mask && !adm && !cand_ids_out) return;
  hipStream_t st = (hipStream_t)stream;
  if (k == 0u) {
    const uint32_t clr = mlen > max_keys ? mlen : max_keys;
    if (aff_fast_memset_p2p_enabled()) {
      hipLaunchKernelGGL(idx_clear_mask_kernel, dim3(nb), dim3(mask ? kTopkThr : 32u), 0, st, mask,
                         mstride, mask ? clr : 0u, admn, cand_n_out);
      AFF_HIP_LAUNCH_CHECK();
    } else {
      if (mask) {
        hipLaunchKernelGGL(idx_clear_mask_kernel, dim3(nb), dim3(kTopkThr), 0, st, mask, mstride,
                           clr, nullptr, nullptr);
        AFF_HIP_LAUNCH_CHECK();
      }
      if (admn) AFF_HIP_CHECK(hipMemsetAsync(admn, 0, (size_t)nb * sizeof(uint32_t), st));
      if (cand_n_out) AFF_HIP_CHECK(hipMemsetAsync(cand_n_out, 0, (size_t)nb * sizeof(uint32_t), st));
    }
    return;
  }
  // One block a workgroup processor, which is what `multiProcessorCount` reports on RDNA and what
  // `device_cus` doubles. Queried once a device: this is on the dispatch path and
  // hipGetDeviceProperties is a driver call.
  const uint32_t blocks = topk_blocks();
  const bool topk_v2 = idx_topk_v2_enabled();
  const bool topk_v3 = topk_v2 && idx_topk_v3_enabled();
  const bool dec_v2 = idx_dec_v2_enabled();
  const uint32_t spread_min_keys = (dec_v2 && nb <= 16u) ? idx_spread_min_keys() : 4096u;
  // Spread it only when the token count cannot fill the card by itself.
  if (sp && sp->hist && sp->tie && nb <= sp->tok_cap && nb < blocks &&
      max_keys >= spread_min_keys) {
    const dim3 g(blocks, nb), b(kTopkThr);
    if (topk_v2) {
      static constexpr int sh[3] = {21, 10, 0};
      static constexpr uint32_t nbins[3] = {2048u, 2048u, 1024u};
      static constexpr uint32_t pmask[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
      for (int p = 0; p < 3; ++p) {
        hipLaunchKernelGGL(idx_topk_hist_kernel, g, b, 0, st, scores, nkeys, stride, max_keys, k,
                           sh[p], nbins[p], pmask[p], sp->hist, sp->state,
                           topk_v3 && (p == 0));
        AFF_HIP_LAUNCH_CHECK();
      }
    } else {
      for (int sh = 24; sh >= 0; sh -= 8) {
        const uint32_t pm = (sh == 24) ? 0u : (0xFFFFFFFFu << (sh + 8));
        hipLaunchKernelGGL(idx_topk_hist_kernel, g, b, 0, st, scores, nkeys, stride, max_keys, k,
                           sh, 256u, pm, sp->hist, sp->state, false);
        AFF_HIP_LAUNCH_CHECK();
      }
    }
    hipLaunchKernelGGL(idx_topk_mark_kernel, g, b, 0, st, scores, mask, nkeys, stride, max_keys,
                       mstride, mlen, k, sp->state, sp->tie);
    AFF_HIP_LAUNCH_CHECK();
    if (topk_v3) {
      hipLaunchKernelGGL((idx_topk_tie_kernel<true>), dim3(nb), dim3(kTopkThr), 0, st, scores,
                         mask, nkeys, stride, max_keys, mstride, k, sp->state, sp->tie, adm, admn,
                         adm_stride, cand_ids_out, cand_n_out, cand_stride);
    } else {
      hipLaunchKernelGGL((idx_topk_tie_kernel<false>), dim3(nb), dim3(kTopkThr), 0, st, scores,
                         mask, nkeys, stride, max_keys, mstride, k, sp->state, sp->tie, adm, admn,
                         adm_stride, cand_ids_out, cand_n_out, cand_stride);
    }
    AFF_HIP_LAUNCH_CHECK();
    return;
  }
  if (topk_v3) {
    hipLaunchKernelGGL((idx_topk_mask_kernel<true, true>), dim3(nb), dim3(kTopkThr), 0, st, scores,
                       mask, nkeys, stride, max_keys, mstride, mlen, k, adm, admn, adm_stride,
                       cand_ids_out, cand_n_out, cand_stride);
  } else if (topk_v2) {
    hipLaunchKernelGGL((idx_topk_mask_kernel<true, false>), dim3(nb), dim3(kTopkThr), 0, st, scores,
                       mask, nkeys, stride, max_keys, mstride, mlen, k, adm, admn, adm_stride,
                       cand_ids_out, cand_n_out, cand_stride);
  } else {
    hipLaunchKernelGGL((idx_topk_mask_kernel<false, false>), dim3(nb), dim3(kTopkThr), 0, st,
                       scores, mask, nkeys, stride, max_keys, mstride, mlen, k, adm, admn,
                       adm_stride, cand_ids_out, cand_n_out, cand_stride);
  }
  AFF_HIP_LAUNCH_CHECK();
}

}  // namespace

bool idx_cand_gather_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_cand_gather, []() {
    const char* s = std::getenv("AFF_IDX_CAND_GATHER");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline uint32_t idx_narrow_max_nb() {
  static const uint32_t cap = []() -> uint32_t {
    const char* narrow_env = std::getenv("AFF_IDX_NARROW");
    if (narrow_env && *narrow_env && std::strcmp(narrow_env, "0") == 0) return 1u;
    const char* max_env = std::getenv("AFF_IDX_NARROW_MAX_NB");
    if (!max_env || !*max_env) return 16u;
    char* end = nullptr;
    const long x = std::strtol(max_env, &end, 10);
    if (end == max_env) return 16u;
    return (uint32_t)(x < 1L ? 1L : (x > 16L ? 16L : x));
  }();
  return cap;
}

void indexer_scores_hip(const uint8_t* q8, const float* qs, const uint8_t* k8, const float* ks,
                        const float* hw, float* out, uint32_t nb, uint32_t n_keys,
                        uint32_t n_head, void* stream, const uint32_t* n_comp) {
  if (!nb || !n_keys || !n_head) return;
  const bool nt_store = idx_score_nt_store_enabled() &&
                        ((uint64_t)nb * n_keys * sizeof(float) > idx_score_nt_threshold_bytes());
  const uint32_t dec_max_nb = idx_narrow_max_nb();
  if (nb <= dec_max_nb && n_head <= kIdxDecHeads && (n_head % 16u) == 0u) {
    const uint32_t kpb = kWaves * 16u;                // 64 keys a block
    const uint32_t gx = (n_keys + kpb - 1u) / kpb;
    const bool dec_multitok = AFF_CACHED_ENV_BOOL(idx_dec_multitok, []() {
      const char* mt_env = std::getenv("AFF_IDX_DEC_MULTITOK");
      return !(mt_env && *mt_env && std::strcmp(mt_env, "0") == 0);
    }());
    const uint32_t min_gx = idx_dec_v2_enabled() ? 8u : 64u;
    const bool use_mt = dec_multitok && nb > 1u && (!idx_cand_multitok_enabled() || gx >= min_gx);
    auto launch_dec = [&]<bool MT, uint32_t MH, bool NT>() {
      const dim3 g(gx, 1u, MT ? 1u : nb);
      hipLaunchKernelGGL((indexer_dec_kernel<MT, MH, NT>), g, dim3(kThreads), 0, (hipStream_t)stream,
                         q8, qs, k8, ks, hw, out, n_keys, n_head, nb);
    };
    if (nt_store) {
      if (use_mt) {
        if (n_head <= 32u) launch_dec.template operator()<true, 32u, true>();
        else               launch_dec.template operator()<true, kIdxDecHeads, true>();
      } else {
        if (n_head <= 32u) launch_dec.template operator()<false, 32u, true>();
        else               launch_dec.template operator()<false, kIdxDecHeads, true>();
      }
    } else {
      if (use_mt) {
        if (n_head <= 32u) launch_dec.template operator()<true, 32u, false>();
        else               launch_dec.template operator()<true, kIdxDecHeads, false>();
      } else {
        if (n_head <= 32u) launch_dec.template operator()<false, 32u, false>();
        else               launch_dec.template operator()<false, kIdxDecHeads, false>();
      }
    }
    AFF_HIP_LAUNCH_CHECK();
    return;
  }
  const dim3 g((nb + kIdxTokTile - 1) / kIdxTokTile, (n_keys + kIdxKeys - 1) / kIdxKeys);
  if (nt_store) {
    hipLaunchKernelGGL((indexer_kernel<true>), g, dim3(kThreads), 0, (hipStream_t)stream, q8, qs,
                       k8, ks, hw, out, nb, n_keys, n_head, n_comp);
  } else {
    hipLaunchKernelGGL((indexer_kernel<false>), g, dim3(kThreads), 0, (hipStream_t)stream, q8, qs,
                       k8, ks, hw, out, nb, n_keys, n_head, n_comp);
  }
  AFF_HIP_LAUNCH_CHECK();
}

void idx_rope_qat_hip(float* q, uint32_t n, uint32_t n_head, uint32_t n_rot, uint32_t pos0,
                      float freq_scale, float theta_scale, float ext_factor, float lo, float hi,
                      void* stream, bool hadamard) {
  if (!n || !n_head) return;
  if (hadamard)
    hipLaunchKernelGGL(idx_rope_qat_kernel<true>, dim3(n * n_head), dim3(kIdxDim), 0,
                       (hipStream_t)stream, q, n_head, n_rot, pos0, freq_scale, theta_scale,
                       ext_factor, lo, hi);
  else
    hipLaunchKernelGGL(idx_rope_qat_kernel<false>, dim3(n * n_head), dim3(kIdxDim), 0,
                       (hipStream_t)stream, q, n_head, n_rot, pos0, freq_scale, theta_scale,
                       ext_factor, lo, hi);
  AFF_HIP_LAUNCH_CHECK();
}

bool idx_rope_qat_quant_hip(const float* q, uint8_t* q8, float* qs, uint32_t n, uint32_t n_head,
                            uint32_t n_rot, uint32_t pos0, float freq_scale, float theta_scale,
                            float ext_factor, float lo, float hi, void* stream, bool hadamard) {
  if (!n || !n_head) return true;
  if (n_head > 64u) return false;
  if (hadamard) {
    hipLaunchKernelGGL(idx_rope_qat_quant_kernel<true>, dim3(n), dim3(kIdxDim), 0,
                       (hipStream_t)stream, q, q8, qs, n_head, n_rot, pos0, freq_scale,
                       theta_scale, ext_factor, lo, hi);
  } else {
    hipLaunchKernelGGL(idx_rope_qat_quant_kernel<false>, dim3(n), dim3(kIdxDim), 0,
                       (hipStream_t)stream, q, q8, qs, n_head, n_rot, pos0, freq_scale,
                       theta_scale, ext_factor, lo, hi);
  }
  AFF_HIP_LAUNCH_CHECK();
  return true;
}

void idx_quant_rows_hip(const float* src, uint8_t* dst, float* scale, uint32_t n, uint32_t dim,
                        void* stream) {
  if (!n || !dim) return;
  if (dim == 128u && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
    hipLaunchKernelGGL(idx_quant128_kernel, dim3(n), dim3(32), 0, (hipStream_t)stream, src, dst,
                       scale);
  } else {
    hipLaunchKernelGGL(idx_quant_kernel, dim3(n), dim3(256), 0, (hipStream_t)stream, src, dst,
                       scale, dim);
  }
  AFF_HIP_LAUNCH_CHECK();
}

uint64_t idx_topk_scratch_bytes(uint32_t tok, uint64_t* state_bytes, uint64_t* tie_bytes) {
  if (state_bytes) *state_bytes = (uint64_t)tok * 4u * sizeof(uint32_t);
  if (tie_bytes) *tie_bytes = (uint64_t)tok * kTieStride * sizeof(uint32_t);
  return (uint64_t)tok * kTopkHist * sizeof(uint32_t);
}

void idx_topk_mask_hip(const float* scores, uint8_t* mask, const uint32_t* nkeys, uint32_t nb,
                       uint32_t stride, uint32_t mstride, uint32_t mlen, uint32_t k,
                       void* stream, const TopkScratch* sp, uint32_t* adm, uint32_t* admn,
                       uint32_t adm_stride, uint16_t* cand_ids_out, uint32_t* cand_n_out,
                       uint32_t cand_stride) {
  if (cand_ids_out && !nkeys && stride > kIdxCandMaxBlocks) {
    cand_ids_out = nullptr; cand_n_out = nullptr;
  }
  idx_topk_mask_dispatch(scores, mask, nkeys, nb, stride, stride, mstride, mlen, k, stream, sp, adm,
                         admn, adm_stride, cand_ids_out, cand_n_out, cand_stride);
}

bool idx_topk_mask_cand_emit_hip(const float* bsc, uint8_t* cand_mask, const uint32_t* nblocks,
                                 uint32_t nb, uint32_t bstride, uint32_t mstride,
                                 uint32_t nb_blocks, uint32_t cand_topk_blocks,
                                 uint16_t* cand_ids_out, uint32_t* cand_n_out,
                                 uint32_t cand_stride, void* stream, const TopkScratch* sp) {
  if (!nb_blocks || !idx_cand_blocks_fit_u16(nb_blocks)) return false;
  if (!cand_ids_out || !cand_n_out || cand_stride < cand_topk_blocks) return false;
  if (!nb) return true;
  const uint32_t eff_blocks = nb_blocks < bstride ? nb_blocks : bstride;
  idx_topk_mask_dispatch(bsc, cand_mask, nblocks, nb, bstride, eff_blocks, mstride, nb_blocks,
                         cand_topk_blocks, stream, sp, nullptr, nullptr, 0u, cand_ids_out,
                         cand_n_out, cand_stride);
  return true;
}

void indexer_scores_cand_hip(const uint8_t* q8, const float* qs, const uint8_t* k8,
                             const float* ks, const float* hw, const uint16_t* cand_ids,
                             const uint32_t* cand_n, const uint32_t* nkeys, float* out,
                             uint32_t nb, uint32_t n_keys, uint32_t n_head, uint32_t cand_stride,
                             uint32_t cand_block, uint32_t cand_max_blocks, uint32_t out_stride,
                             void* stream) {
  if (!nb || !n_keys || !n_head || !cand_ids || !cand_block || !cand_max_blocks || !out_stride) {
    return;
  }
  const uint32_t eff_blocks = cand_max_blocks < cand_stride ? cand_max_blocks : cand_stride;
  const uint32_t n_cand_max = eff_blocks * cand_block;
  if (!n_cand_max) return;
  const uint32_t dec_max_nb = idx_narrow_max_nb();
  const bool exact_head_order = !(nb <= dec_max_nb && n_head <= kIdxDecHeads && (n_head % 16u) == 0u);
  const bool cand_kpt2 =
      idx_cand_multitok_enabled() && exact_head_order && n_cand_max >= 256u;
  const bool nt_opt = idx_nt_score_enabled();
  const bool nt_score = nt_opt && (nb > dec_max_nb);
  constexpr uint32_t kMaxGridZ = 65535u;
  hipStream_t st = (hipStream_t)stream;

  auto launch = [&]<bool Exact, uint32_t FixedBlk, uint32_t KPT, bool NtScore>() {
    const uint32_t kpb = KPT * kWaves * 16u;
    const uint32_t raw_tiles = (n_cand_max + kpb - 1u) / kpb;
    uint32_t tpb = 1u;
    if (nt_opt && n_head <= kIdxDecHeads && raw_tiles > 1u) {
      // Reuse hoisted s_q across up to 8 key tiles while keeping >= 256 blocks across 64 CUs.
      while (tpb < 8u && tpb < raw_tiles &&
             (uint64_t)((raw_tiles + (tpb * 2u) - 1u) / (tpb * 2u)) * nb >= 256ull) {
        tpb *= 2u;
      }
    }
    const uint32_t gx = (raw_tiles + tpb - 1u) / tpb;
    for (uint32_t t_off = 0; t_off < nb; t_off += kMaxGridZ) {
      const uint32_t chunk = std::min(nb - t_off, kMaxGridZ);
      const dim3 g(gx, 1u, chunk);
      if (n_head <= 32u) {
        hipLaunchKernelGGL((indexer_scores_cand_kernel<Exact, FixedBlk, KPT, 32u, NtScore>), g,
                           dim3(kThreads), 0, st, q8 + (size_t)t_off * n_head * kD, qs + t_off, k8,
                           ks, hw + (size_t)t_off * n_head, cand_ids + (size_t)t_off * cand_stride,
                           cand_n ? cand_n + t_off : nullptr, nkeys ? nkeys + t_off : nullptr,
                           out + (size_t)t_off * out_stride, n_keys, n_head, cand_stride,
                           cand_block, eff_blocks, out_stride, tpb);
      } else {
        hipLaunchKernelGGL((indexer_scores_cand_kernel<Exact, FixedBlk, KPT, kIdxDecHeads, NtScore>),
                           g, dim3(kThreads), 0, st, q8 + (size_t)t_off * n_head * kD, qs + t_off,
                           k8, ks, hw + (size_t)t_off * n_head,
                           cand_ids + (size_t)t_off * cand_stride,
                           cand_n ? cand_n + t_off : nullptr, nkeys ? nkeys + t_off : nullptr,
                           out + (size_t)t_off * out_stride, n_keys, n_head, cand_stride,
                           cand_block, eff_blocks, out_stride, tpb);
      }
      AFF_HIP_LAUNCH_CHECK();
    }
  };
  auto dispatch = [&]<bool Exact, uint32_t FixedBlk, uint32_t KPT>() {
    if (nt_score) launch.template operator()<Exact, FixedBlk, KPT, true>();
    else          launch.template operator()<Exact, FixedBlk, KPT, false>();
  };
  if (exact_head_order) {
    if (cand_kpt2) {
      if (cand_block == 16u) dispatch.template operator()<true, 16u, 2u>();
      else if (cand_block == 8u) dispatch.template operator()<true, 8u, 2u>();
      else dispatch.template operator()<true, 0u, 2u>();
    } else {
      if (cand_block == 16u) dispatch.template operator()<true, 16u, 1u>();
      else if (cand_block == 8u) dispatch.template operator()<true, 8u, 1u>();
      else dispatch.template operator()<true, 0u, 1u>();
    }
  } else {
    if (cand_block == 16u) dispatch.template operator()<false, 16u, 1u>();
    else if (cand_block == 8u) dispatch.template operator()<false, 8u, 1u>();
    else dispatch.template operator()<false, 0u, 1u>();
  }
}

void idx_topk_mask_cand_hip(const float* cand_scores, uint8_t* mask, const uint16_t* cand_ids,
                            const uint32_t* cand_n, uint32_t nb, uint32_t sstride,
                            uint32_t cand_stride, uint32_t cand_block, uint32_t cand_max_blocks,
                            uint32_t mstride, uint32_t mlen, uint32_t k, void* stream,
                            const TopkScratch* sp, uint32_t* adm, uint32_t* admn,
                            uint32_t adm_stride) {
  if (!nb || !sstride || !cand_ids || !cand_block || !cand_max_blocks) return;
  if (adm && (!admn || adm_stride < k)) { adm = nullptr; admn = nullptr; }
  if (!mask && !adm) return;
  hipStream_t st = (hipStream_t)stream;
  if (k == 0u) {
    if (aff_fast_memset_p2p_enabled()) {
      hipLaunchKernelGGL(idx_clear_mask_kernel, dim3(nb), dim3(mask ? kTopkThr : 32u), 0, st, mask,
                         mstride, mask ? mlen : 0u, admn, nullptr);
      AFF_HIP_LAUNCH_CHECK();
    } else {
      if (mask) {
        hipLaunchKernelGGL(idx_clear_mask_kernel, dim3(nb), dim3(kTopkThr), 0, st, mask, mstride,
                           mlen, nullptr, nullptr);
        AFF_HIP_LAUNCH_CHECK();
      }
      if (admn) AFF_HIP_CHECK(hipMemsetAsync(admn, 0, (size_t)nb * sizeof(uint32_t), st));
    }
    return;
  }
  const uint32_t eff_blocks = cand_max_blocks < cand_stride ? cand_max_blocks : cand_stride;
  const uint32_t max_cand_keys = std::min(sstride, eff_blocks * cand_block);
  const uint32_t blocks = topk_blocks();
  const bool topk_v2 = idx_topk_v2_enabled();
  const bool topk_v3 = topk_v2 && idx_topk_v3_enabled();
  const uint32_t spread_min_keys = (idx_dec_v2_enabled() && nb <= 16u) ? idx_spread_min_keys() : 4096u;
  const bool use_spread =
      sp && sp->hist && sp->tie && nb <= sp->tok_cap && nb < blocks &&
      max_cand_keys >= spread_min_keys;

  auto run = [&]<uint32_t FixedBlk>() {
    if (use_spread) {
      const dim3 g(blocks, nb), b(kTopkThr);
      if (topk_v2) {
        static constexpr int sh[3] = {21, 10, 0};
        static constexpr uint32_t nbins[3] = {2048u, 2048u, 1024u};
        static constexpr uint32_t pmask[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
        for (int p = 0; p < 3; ++p) {
          hipLaunchKernelGGL(idx_topk_cand_hist_kernel, g, b, 0, st, cand_scores, cand_n, sstride,
                             cand_stride, cand_block, eff_blocks, k, sh[p], nbins[p], pmask[p],
                             sp->hist, sp->state, topk_v3 && (p == 0));
          AFF_HIP_LAUNCH_CHECK();
        }
      } else {
        for (int sh = 24; sh >= 0; sh -= 8) {
          const uint32_t pm = (sh == 24) ? 0u : (0xFFFFFFFFu << (sh + 8));
          hipLaunchKernelGGL(idx_topk_cand_hist_kernel, g, b, 0, st, cand_scores, cand_n, sstride,
                             cand_stride, cand_block, eff_blocks, k, sh, 256u, pm, sp->hist,
                             sp->state, false);
          AFF_HIP_LAUNCH_CHECK();
        }
      }
      if (mask) {
        hipLaunchKernelGGL(idx_clear_mask_kernel, dim3(nb), dim3(kTopkThr), 0, st, mask, mstride,
                           mlen, nullptr, nullptr);
        AFF_HIP_LAUNCH_CHECK();
      }
      hipLaunchKernelGGL((idx_topk_cand_mark_kernel<FixedBlk>), g, b, 0, st, cand_scores, mask,
                         cand_ids, cand_n, sstride, cand_stride, cand_block, eff_blocks, mstride,
                         mlen, k, sp->state, sp->tie);
      AFF_HIP_LAUNCH_CHECK();
      if (topk_v3) {
        hipLaunchKernelGGL((idx_topk_cand_tie_kernel<FixedBlk, true>), dim3(nb), dim3(kTopkThr), 0,
                           st, cand_scores, mask, cand_ids, cand_n, sstride, cand_stride,
                           cand_block, eff_blocks, mstride, mlen, k, sp->state, sp->tie, adm, admn,
                           adm_stride);
      } else {
        hipLaunchKernelGGL((idx_topk_cand_tie_kernel<FixedBlk, false>), dim3(nb), dim3(kTopkThr),
                           0, st, cand_scores, mask, cand_ids, cand_n, sstride, cand_stride,
                           cand_block, eff_blocks, mstride, mlen, k, sp->state, sp->tie, adm, admn,
                           adm_stride);
      }
      AFF_HIP_LAUNCH_CHECK();
      return;
    }
    if (topk_v3) {
      hipLaunchKernelGGL((idx_topk_cand_mask_kernel<FixedBlk, true, true>), dim3(nb),
                         dim3(kTopkThr), 0, st, cand_scores, mask, cand_ids, cand_n, sstride,
                         cand_stride, cand_block, eff_blocks, mstride, mlen, k, adm, admn,
                         adm_stride);
    } else if (topk_v2) {
      hipLaunchKernelGGL((idx_topk_cand_mask_kernel<FixedBlk, true, false>), dim3(nb),
                         dim3(kTopkThr), 0, st, cand_scores, mask, cand_ids, cand_n, sstride,
                         cand_stride, cand_block, eff_blocks, mstride, mlen, k, adm, admn,
                         adm_stride);
    } else {
      hipLaunchKernelGGL((idx_topk_cand_mask_kernel<FixedBlk, false, false>), dim3(nb),
                         dim3(kTopkThr), 0, st, cand_scores, mask, cand_ids, cand_n, sstride,
                         cand_stride, cand_block, eff_blocks, mstride, mlen, k, adm, admn,
                         adm_stride);
    }
    AFF_HIP_LAUNCH_CHECK();
  };

  if (cand_block == 16u) run.template operator()<16u>();
  else if (cand_block == 8u) run.template operator()<8u>();
  else run.template operator()<0u>();
}

void idx_encode_rows(const float* src, uint8_t* dst, float* scale, uint32_t n, uint32_t dim) {
  for (uint32_t r = 0; r < n; ++r) {
    const float* s = src + (size_t)r * dim;
    float amax = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) amax = std::fmax(amax, std::fabs(s[i]));
    const float sc = (amax > 0.0f) ? amax / 448.0f : 1.0f;
    scale[r] = sc;
    const float inv = 1.0f / sc;
    for (uint32_t i = 0; i < dim; ++i) {
      float a = std::fmin(448.0f, std::fmax(-448.0f, s[i] * inv));
      uint32_t u;
      __builtin_memcpy(&u, &a, 4);
      const uint32_t sign = (u >> 24) & 0x80u;
      float m = std::fabs(a);
      uint8_t b;
      if (!(m > 0.0f)) {
        b = (uint8_t)sign;
      } else if (m >= 0x1p-6f) {
        __builtin_memcpy(&u, &m, 4);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        uint32_t mm = (u & 0x7FFFFFu) >> 20;
        const uint32_t rem = u & 0xFFFFFu, half = 1u << 19;
        if (rem > half || (rem == half && (mm & 1u))) { if (++mm == 8u) { mm = 0; ++e; } }
        if (e > 8) { e = 8; mm = 7; }
        b = (uint8_t)(sign | ((uint32_t)(e + 7) << 3) | mm);
      } else {
        uint32_t mm = (uint32_t)std::lrintf(m * 512.0f);
        if (mm > 7u) mm = 7u;
        b = (uint8_t)(sign | mm);
      }
      dst[(size_t)r * dim + i] = b;
    }
  }
}

void idx_block_max_hip(const float* scores, float* bsc, const uint32_t* nkeys, uint32_t nb,
                       uint32_t sstride, uint32_t bstride, uint32_t nb_blocks, uint32_t block,
                       uint32_t keys_all, void* stream) {
  if (!nb || !nb_blocks || !block) return;
  const bool use_b8 = (block == 8u) && idx_topk_v2_enabled();
  constexpr uint32_t kMaxGridY = 65535;
  for (uint32_t t_off = 0; t_off < nb; t_off += kMaxGridY) {
    const uint32_t chunk = std::min(nb - t_off, kMaxGridY);
    if (use_b8) {
      const dim3 g((nb_blocks + 31u) / 32u, chunk), b(256);
      hipLaunchKernelGGL(idx_block_max_b8_kernel, g, b, 0, (hipStream_t)stream,
                         scores + (size_t)t_off * sstride, bsc + (size_t)t_off * bstride,
                         nkeys ? nkeys + t_off : nullptr, sstride, bstride, nb_blocks, keys_all);
    } else {
      const dim3 g((nb_blocks + 255u) / 256u, chunk), b(256);
      hipLaunchKernelGGL(idx_block_max_kernel, g, b, 0, (hipStream_t)stream,
                         scores + (size_t)t_off * sstride, bsc + (size_t)t_off * bstride,
                         nkeys ? nkeys + t_off : nullptr, sstride, bstride, nb_blocks, block,
                         keys_all);
    }
    AFF_HIP_LAUNCH_CHECK();
  }
}

void idx_apply_cand_hip(float* scores, const uint8_t* cand, const uint32_t* nkeys, uint32_t nb,
                        uint32_t sstride, uint32_t cstride, uint32_t keys_max, uint32_t block,
                        uint32_t keys_all, void* stream) {
  if (!nb || !keys_max || !block) return;
  constexpr uint32_t kMaxGridY = 65535;
  for (uint32_t t_off = 0; t_off < nb; t_off += kMaxGridY) {
    const uint32_t chunk = std::min(nb - t_off, kMaxGridY);
    const dim3 g((keys_max + 255u) / 256u, chunk), b(256);
    hipLaunchKernelGGL(idx_apply_cand_kernel, g, b, 0, (hipStream_t)stream,
                       scores + (size_t)t_off * sstride,
                       cand + (size_t)t_off * cstride,
                       nkeys ? nkeys + t_off : nullptr,
                       sstride, cstride, block, keys_all);
    AFF_HIP_LAUNCH_CHECK();
  }
}

}  // namespace aff

// amdnas-fixes launch-check: every hipLaunchKernelGGL in this file is followed by a launch-error check (2026-09-22).
