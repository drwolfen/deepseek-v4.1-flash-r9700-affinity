#include "gpu/engram_gpu.h"
#include "gpu/device_math.h"
#include "gpu/hip_common.h"
#include "gpu/wmma.h"

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <cstring>

namespace aff {
namespace {

inline bool engram_64wg_enabled() {
  return AFF_CACHED_ENV_BOOL(engram_64wg, []() {
    const char* v = std::getenv("AFF_ENGRAM_64WG");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

constexpr uint32_t kEngSplitD = 16u;

struct EngramScratch {
  float* partials = nullptr;  // [kEngMaxHc][kEngSplitD][3][16]
  float* gates = nullptr;     // [kEngMaxHc][16]
  uint32_t* ctr = nullptr;    // [kEngMaxHc], reset to 0 by last arriving block (graph-safe)
};

static EngramScratch g_eng_scratch[aff::kMaxGpuDevices];

static EngramScratch* engram_scratch_get(hipStream_t st) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= aff::kMaxGpuDevices) return nullptr;
  EngramScratch& s = g_eng_scratch[dev];
  if (s.partials) return &s;
  hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
  if (st && hipStreamIsCapturing(st, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone) {
    return nullptr;
  }
  // Single 32 KiB zero-initialized allocation: partials (24 KiB) + gates (512 B) + ctr (32 B).
  constexpr size_t kPartFloats = 8u * kEngSplitD * 3u * 16u;  // 6144 floats = 24576 B
  constexpr size_t kGateFloats = 8u * 16u;                    // 128 floats = 512 B
  constexpr size_t kTotalBytes = 32u * 1024u;
  void* raw = nullptr;
  if (hipMalloc(&raw, kTotalBytes) != hipSuccess || !raw) return nullptr;
  if (hipMemset(raw, 0, kTotalBytes) != hipSuccess) {
    (void)hipFree(raw);
    return nullptr;
  }
  uint8_t* const base = static_cast<uint8_t*>(raw);
  s.partials = reinterpret_cast<float*>(base);
  s.gates = reinterpret_cast<float*>(base + kPartFloats * sizeof(float));
  s.ctr = reinterpret_cast<uint32_t*>(base + (kPartFloats + kGateFloats) * sizeof(float));
  return &s;
}

// The project's own bf16 conversion, not the HIP intrinsic: `b_hc` is written by batch_hc_seed and
// by hc_post through `wmma::f32_to_bf16`, which rounds to nearest even, and a second writer that
// truncated instead would bias this one contribution toward zero against every other.
__device__ __forceinline__ float ld_hc(const void* p, size_t i, bool bf16) {
  return bf16 ? wmma::bf16_to_f32(((const uint16_t*)p)[i]) : ((const float*)p)[i];
}
__device__ __forceinline__ void st_hc(void* p, size_t i, float v, bool bf16) {
  if (bf16) ((uint16_t*)p)[i] = wmma::f32_to_bf16(v);
  else      ((float*)p)[i] = v;
}

constexpr uint32_t kEngThreads = 256u;
constexpr uint32_t kEngWaves = kEngThreads / 32u;
constexpr uint32_t kEngMaxHc = 8u;

// 256-thread-per-token kernel for all batches (nb == 1 or nb > 16; nb in 2..16 uses tok_v2), eliminating
// the 1-6 thread/WG stall while loading the shared `kv` value vector once across all `n_hc` copies.
template <bool BF16>
__global__ __launch_bounds__(kEngThreads) void engram_gate_tok_kernel(
    void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, float eps) {
  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  if (t >= nb || n_hc > kEngMaxHc) return;

  __shared__ float s_sh[kEngMaxHc][kEngWaves];
  __shared__ float s_sk[kEngMaxHc][kEngWaves];
  __shared__ float s_dot[kEngMaxHc][kEngWaves];
  __shared__ float s_gate[kEngMaxHc];

  const size_t vband = (size_t)n_hc * n_embd;

  for (uint32_t c = 0; c < n_hc; ++c) {
    const size_t band = (size_t)c * n_embd;
    float sh = 0.0f, sk = 0.0f, dot = 0.0f;
    for (uint32_t i = tid; i < n_embd; i += kEngThreads) {
      const float h = ld_hc(hc, (band + i) * hs + t, BF16);
      const float k = kv[(band + i) * nb + t];
      sh = fmaf(h, h, sh);
      sk = fmaf(k, k, sk);
      dot = fmaf(h * w[band + i], k, dot);
    }
    sh = aff::wave_reduce_add_dpp(sh);
    sk = aff::wave_reduce_add_dpp(sk);
    dot = aff::wave_reduce_add_dpp(dot);
    if (lane == 0u) {
      s_sh[c][wave] = sh;
      s_sk[c][wave] = sk;
      s_dot[c][wave] = dot;
    }
  }
  aff::lds_barrier();

  if (tid < n_hc) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
#pragma unroll
    for (uint32_t wp = 0; wp < kEngWaves; ++wp) {
      fsh += s_sh[tid][wp];
      fsk += s_sk[tid][wp];
      fdot += s_dot[tid][wp];
    }
    const float rstd = rsqrtf(fsh / (float)n_embd + eps) * rsqrtf(fsk / (float)n_embd + eps);
    const float d = fdot * rstd * rsqrtf((float)n_embd);
    const float s = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
    s_gate[tid] = 1.0f / (1.0f + __expf(-s));
  }
  aff::lds_barrier();

  for (uint32_t i = tid; i < n_embd; i += kEngThreads) {
    const float val = kv[(vband + i) * nb + t];
    for (uint32_t c = 0; c < n_hc; ++c) {
      const size_t off = ((size_t)c * n_embd + i) * hs + t;
      st_hc(hc, off, ld_hc(hc, off, BF16) + s_gate[c] * val, BF16);
    }
  }
}

// One block a (hc copy, token tile); one thread a token. BF16 is a template parameter so the branch
// is resolved at compile time rather than inside two loops over `dim`.
template <bool BF16>
__global__ __launch_bounds__(256) void engram_gate_kernel(
    void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, float eps) {
  const uint32_t c = blockIdx.x;
  const uint32_t t = blockIdx.y * blockDim.x + threadIdx.x;
  if (t >= nb || c >= n_hc) return;

  const size_t band = (size_t)c * n_embd;
  const size_t vband = (size_t)n_hc * n_embd;          // the shared value's band in `kv`

  // Pass one: the two RMS terms and the weighted dot, in f32 whatever the state is stored as —
  // the reference does this in float and casts only on the way back.
  float sh = 0.0f, sk = 0.0f, dot = 0.0f;
  for (uint32_t i = 0; i < n_embd; ++i) {
    const float h = ld_hc(hc, (band + i) * hs + t, BF16);
    const float k = kv[(band + i) * nb + t];
    sh = fmaf(h, h, sh);
    sk = fmaf(k, k, sk);
    dot = fmaf(h * w[band + i], k, dot);
  }
  const float rstd = rsqrtf(sh / (float)n_embd + eps) * rsqrtf(sk / (float)n_embd + eps);
  const float d = dot * rstd * rsqrtf((float)n_embd);
  // Signed sqrt before the sigmoid, matching the training kernel: the magnitude is clamped away
  // from zero first, then the sign is put back.
  const float s = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
  const float gate = 1.0f / (1.0f + __expf(-s));

  // Pass two: the write. ONE value for every copy, each scaled by its own gate.
  for (uint32_t i = 0; i < n_embd; ++i) {
    const size_t off = (band + i) * hs + t;
    st_hc(hc, off, ld_hc(hc, off, BF16) + gate * kv[(vband + i) * nb + t], BF16);
  }
}

__global__ __launch_bounds__(32) void engram_mxfp8_requant_fp8_kernel(
    const uint8_t* __restrict__ raw_mxfp8, uint8_t* __restrict__ out_q8,
    float* __restrict__ out_scales, uint32_t nkb, uint32_t in_dim, uint32_t raw_stride) {
  const uint32_t kb = blockIdx.x;
  const uint32_t tok = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  const uint32_t sb = lane >> 3;

  const uint8_t* const tok_base = raw_mxfp8 + (size_t)tok * raw_stride;
  const uint8_t* const w_ptr = tok_base + (size_t)kb * 128u + lane * 4u;
  const uint8_t* const s_ptr = tok_base + in_dim + (size_t)kb * 4u;

  uint32_t w4;
  uint32_t s4;
  if ((reinterpret_cast<uintptr_t>(raw_mxfp8) & 3u) == 0u) {
    w4 = *reinterpret_cast<const uint32_t*>(w_ptr);
    s4 = *reinterpret_cast<const uint32_t*>(s_ptr);
  } else {
    w4 = (uint32_t)w_ptr[0] | ((uint32_t)w_ptr[1] << 8) |
         ((uint32_t)w_ptr[2] << 16) | ((uint32_t)w_ptr[3] << 24);
    s4 = (uint32_t)s_ptr[0] | ((uint32_t)s_ptr[1] << 8) |
         ((uint32_t)s_ptr[2] << 16) | ((uint32_t)s_ptr[3] << 24);
  }

  const uint32_t e = (s4 >> (sb * 8u)) & 0xFFu;
  // Match engram.cpp:247 E8M0 decode bit-for-bit: 0xFF -> 0.0f, 0 -> 2^-127 subnormal, else 2^(e-127).
  const float s = (e == 0xFFu) ? 0.0f
                : (e == 0u)    ? __uint_as_float(0x00400000u)
                               : __uint_as_float(e << 23);

  const aff_f32x2 d01 = e4m3_decode_pk<false>(w4);
  const aff_f32x2 d23 = e4m3_decode_pk<true>(w4);
  const float v0 = d01.x * s;
  const float v1 = d01.y * s;
  const float v2 = d23.x * s;
  const float v3 = d23.y * s;

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  amax = aff::wave_reduce_max_dpp(amax);
  const float sc128 = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
  if (lane == 0u) out_scales[(size_t)tok * nkb + kb] = sc128;

  // Match batch_quant_tm_fp8_kernel: multiply by `1.0f / sc128` rather than dividing by `sc128`.
  const float inv = 1.0f / sc128;
  const float c0 = fminf(448.0f, fmaxf(-448.0f, v0 * inv));
  const float c1 = fminf(448.0f, fmaxf(-448.0f, v1 * inv));
  const float c2 = fminf(448.0f, fmaxf(-448.0f, v2 * inv));
  const float c3 = fminf(448.0f, fmaxf(-448.0f, v3 * inv));
  int pk = 0;
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, pk, false);
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, pk, true);

  const size_t out_off = (size_t)tok * in_dim + (size_t)kb * 128u;
  if ((reinterpret_cast<uintptr_t>(out_q8) & 3u) == 0u) {
    reinterpret_cast<uint32_t*>(out_q8 + out_off)[lane] = (uint32_t)pk;
  } else {
    uint8_t* dst = out_q8 + out_off + lane * 4u;
    dst[0] = (uint8_t)((uint32_t)pk & 0xFFu);
    dst[1] = (uint8_t)(((uint32_t)pk >> 8) & 0xFFu);
    dst[2] = (uint8_t)(((uint32_t)pk >> 16) & 0xFFu);
    dst[3] = (uint8_t)(((uint32_t)pk >> 24) & 0xFFu);
  }
}

}  // namespace

// Coalesced nb<=16 kernel: lanes map `t = tid & 15`, `d = (tid >> 4) + 16*k` so `hc`, `kv`,
// and `w` loads hit single 64B sectors and share `w` across all tokens via scalar cache.
template <bool BF16>
__global__ __launch_bounds__(kEngThreads) void engram_gate_tok_v2_kernel(
    void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, float eps) {
  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t = tid & 15u;
  if (c >= n_hc || nb > 16u) return;

  __shared__ float s_red[3][16][kEngWaves];
  __shared__ float s_gate[16];

  const size_t band = (size_t)c * n_embd;
  const size_t vband = (size_t)n_hc * n_embd;
  const bool tok_live = (t < nb);
  float sh = 0.0f, sk = 0.0f, dot = 0.0f;
  for (uint32_t d = tid >> 4; d < n_embd; d += 16u) {
    if (tok_live) {
      const float h = ld_hc(hc, (band + d) * hs + t, BF16);
      const float k = kv[(band + d) * nb + t];
      sh = fmaf(h, h, sh);
      sk = fmaf(k, k, sk);
      dot = fmaf(h * w[band + d], k, dot);
    }
  }
  sh += aff::dpp_xor_lane<16u>(sh);
  sk += aff::dpp_xor_lane<16u>(sk);
  dot += aff::dpp_xor_lane<16u>(dot);
  if (lane < nb) {
    s_red[0][lane][wave] = sh;
    s_red[1][lane][wave] = sk;
    s_red[2][lane][wave] = dot;
  }
  aff::lds_barrier();

  if (tid < nb) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
#pragma unroll
    for (uint32_t wp = 0; wp < kEngWaves; ++wp) {
      fsh += s_red[0][tid][wp];
      fsk += s_red[1][tid][wp];
      fdot += s_red[2][tid][wp];
    }
    const float rstd = rsqrtf(fsh / (float)n_embd + eps) * rsqrtf(fsk / (float)n_embd + eps);
    const float d = fdot * rstd * rsqrtf((float)n_embd);
    const float s = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
    s_gate[tid] = 1.0f / (1.0f + __expf(-s));
  }
  aff::lds_barrier();

  const float gate = tok_live ? s_gate[t] : 0.0f;
  for (uint32_t d = tid >> 4; d < n_embd; d += 16u) {
    if (tok_live) {
      const size_t off = (band + d) * hs + t;
      st_hc(hc, off, ld_hc(hc, off, BF16) + gate * kv[(vband + d) * nb + t], BF16);
    }
  }
}

__device__ __forceinline__ float engram_gate_from_partials(float fsh, float fsk, float fdot,
                                                       uint32_t n_embd, float eps) {
  const float rstd = rsqrtf(fsh / (float)n_embd + eps) * rsqrtf(fsk / (float)n_embd + eps);
  const float d = fdot * rstd * rsqrtf((float)n_embd);
  const float s = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
  return 1.0f / (1.0f + __expf(-s));
}

// Track 610C (C4): 64-WG (dim3(n_hc, 16)) split-D reduction for engram_gate_tok_v2 (100% CU use).
template <bool BF16>
__global__ __launch_bounds__(kEngThreads) void engram_gate_v2_reduce_64wg_kernel(
    const void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    float* __restrict__ partials, float* __restrict__ gates, uint32_t* __restrict__ ctr,
    uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, float eps) {
  const uint32_t c = blockIdx.x;
  const uint32_t sb = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t = tid & 15u;
  if (c >= n_hc || sb >= kEngSplitD || n_hc > kEngMaxHc || nb > 16u) return;

  __shared__ float s_red[3][16][kEngWaves];
  __shared__ uint32_t s_last;

  const uint32_t chunk = (n_embd + kEngSplitD - 1u) / kEngSplitD;
  const uint32_t d_lo = sb * chunk;
  const uint32_t d_hi = (d_lo + chunk < n_embd) ? (d_lo + chunk) : n_embd;
  const size_t band = (size_t)c * n_embd;
  const bool tok_live = (t < nb);
  float sh = 0.0f, sk = 0.0f, dot = 0.0f;
  for (uint32_t d = d_lo + (tid >> 4); d < d_hi; d += 16u) {
    if (tok_live) {
      const float h = ld_hc(hc, (band + d) * hs + t, BF16);
      const float k = kv[(band + d) * nb + t];
      sh = fmaf(h, h, sh);
      sk = fmaf(k, k, sk);
      dot = fmaf(h * w[band + d], k, dot);
    }
  }
  sh += aff::dpp_xor_lane<16u>(sh);
  sk += aff::dpp_xor_lane<16u>(sk);
  dot += aff::dpp_xor_lane<16u>(dot);
  if (lane < nb) {
    s_red[0][lane][wave] = sh;
    s_red[1][lane][wave] = sk;
    s_red[2][lane][wave] = dot;
  }
  aff::lds_barrier();

  uint32_t* const p_u32 = reinterpret_cast<uint32_t*>(partials);
  if (tid < nb) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
#pragma unroll
    for (uint32_t wp = 0; wp < kEngWaves; ++wp) {
      fsh += s_red[0][tid][wp];
      fsk += s_red[1][tid][wp];
      fdot += s_red[2][tid][wp];
    }
    const size_t pbase = ((size_t)c * kEngSplitD + sb) * 48u;
    __hip_atomic_store(&p_u32[pbase + 0u + tid], __float_as_uint(fsh), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&p_u32[pbase + 16u + tid], __float_as_uint(fsk), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&p_u32[pbase + 32u + tid], __float_as_uint(fdot), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
  aff::lds_barrier();

  if (tid == 0u) {
    const uint32_t prev =
        __hip_atomic_fetch_add(&ctr[c], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    const uint32_t is_last = (prev == kEngSplitD - 1u) ? 1u : 0u;
    if (is_last) {
      __hip_atomic_store(&ctr[c], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    s_last = is_last;
  }
  aff::lds_barrier();

  if (s_last && tid < nb) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
    const size_t cbase = (size_t)c * kEngSplitD * 48u;
#pragma unroll
    for (uint32_t s = 0u; s < kEngSplitD; ++s) {
      const size_t pbase = cbase + (size_t)s * 48u;
      fsh += __uint_as_float(
          __hip_atomic_load(&p_u32[pbase + 0u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
      fsk += __uint_as_float(
          __hip_atomic_load(&p_u32[pbase + 16u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
      fdot += __uint_as_float(
          __hip_atomic_load(&p_u32[pbase + 32u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }
    gates[(size_t)c * 16u + tid] = engram_gate_from_partials(fsh, fsk, fdot, n_embd, eps);
  }
}

template <bool BF16>
__global__ __launch_bounds__(kEngThreads) void engram_gate_v2_apply_64wg_kernel(
    void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ gates,
    uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs) {
  const uint32_t c = blockIdx.x;
  const uint32_t sb = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t t = tid & 15u;
  if (c >= n_hc || sb >= kEngSplitD || n_hc > kEngMaxHc || nb > 16u) return;

  const bool tok_live = (t < nb);
  const float gate = tok_live ? gates[(size_t)c * 16u + t] : 0.0f;
  const uint32_t chunk = (n_embd + kEngSplitD - 1u) / kEngSplitD;
  const uint32_t d_lo = sb * chunk;
  const uint32_t d_hi = (d_lo + chunk < n_embd) ? (d_lo + chunk) : n_embd;
  const size_t band = (size_t)c * n_embd;
  const size_t vband = (size_t)n_hc * n_embd;
  for (uint32_t d = d_lo + (tid >> 4); d < d_hi; d += 16u) {
    if (tok_live) {
      const size_t off = (band + d) * hs + t;
      st_hc(hc, off, ld_hc(hc, off, BF16) + gate * kv[(vband + d) * nb + t], BF16);
    }
  }
}

// Track 610C (C4): 64-WG (dim3(n_hc, 16)) split-D partial reducer for TP=2 split_gate.
template <bool BF16, uint32_t T_LANE>
__global__ __launch_bounds__(kEngThreads) void engram_gate_partial_dec_64wg_kernel(
    const void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    float* __restrict__ partials, uint32_t* __restrict__ ctr, float* __restrict__ part_out,
    uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, uint32_t row_lo, uint32_t row_hi) {
  static_assert(T_LANE == 1u || T_LANE == 8u || T_LANE == 16u,
                "T_LANE must be 1, 8, or 16");
  const uint32_t c = blockIdx.x;
  const uint32_t sb = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t = (T_LANE == 1u) ? 0u : (tid & (T_LANE - 1u));
  if (c >= n_hc || sb >= kEngSplitD || n_hc > kEngMaxHc || nb > T_LANE) return;

  const uint32_t key_hi = row_hi < n_hc * n_embd ? row_hi : n_hc * n_embd;
  const uint32_t b_lo = c * n_embd;
  const uint32_t b_hi = b_lo + n_embd;
  const uint32_t lo = (row_lo > b_lo) ? (row_lo - b_lo) : 0u;
  const uint32_t hi = (key_hi < b_hi) ? (key_hi > b_lo ? key_hi - b_lo : 0u) : n_embd;
  if (lo >= hi) {
    if (sb == 0u && tid < nb) {
      part_out[(size_t)c * nb + tid] = 0.0f;
      part_out[((size_t)n_hc + c) * nb + tid] = 0.0f;
      part_out[((size_t)2u * n_hc + c) * nb + tid] = 0.0f;
    }
    return;
  }

  __shared__ float s_red[3][T_LANE][kEngWaves];
  __shared__ uint32_t s_last;

  const uint32_t span = hi - lo;
  const uint32_t chunk = (span + kEngSplitD - 1u) / kEngSplitD;
  const uint32_t d_lo = lo + sb * chunk;
  const uint32_t d_hi = (d_lo < hi) ? ((d_lo + chunk < hi) ? (d_lo + chunk) : hi) : hi;

  const bool tok_live = (T_LANE == 1u) ? true : (t < nb);
  constexpr uint32_t d_stride = kEngThreads / T_LANE;
  const uint32_t d_off = (T_LANE == 1u) ? tid : (tid / T_LANE);
  float sh = 0.0f, sk = 0.0f, dot = 0.0f;
  for (uint32_t i = d_lo + d_off; i < d_hi; i += d_stride) {
    if (tok_live) {
      const float h = ld_hc(hc, ((size_t)b_lo + i) * hs + t, BF16);
      const float k = kv[((size_t)b_lo + i) * nb + t];
      sh = fmaf(h, h, sh);
      sk = fmaf(k, k, sk);
      dot = fmaf(h * w[b_lo + i], k, dot);
    }
  }
  if constexpr (T_LANE == 1u) {
    sh = aff::wave_reduce_add_dpp(sh);
    sk = aff::wave_reduce_add_dpp(sk);
    dot = aff::wave_reduce_add_dpp(dot);
    if (lane == 0u) {
      s_red[0][0][wave] = sh;
      s_red[1][0][wave] = sk;
      s_red[2][0][wave] = dot;
    }
  } else if constexpr (T_LANE == 8u) {
    sh += aff::dpp_xor_lane<16u>(sh);
    sk += aff::dpp_xor_lane<16u>(sk);
    dot += aff::dpp_xor_lane<16u>(dot);
    sh += aff::dpp_xor_lane<8u>(sh);
    sk += aff::dpp_xor_lane<8u>(sk);
    dot += aff::dpp_xor_lane<8u>(dot);
    if (lane < nb) {
      s_red[0][lane][wave] = sh;
      s_red[1][lane][wave] = sk;
      s_red[2][lane][wave] = dot;
    }
  } else {
    sh += aff::dpp_xor_lane<16u>(sh);
    sk += aff::dpp_xor_lane<16u>(sk);
    dot += aff::dpp_xor_lane<16u>(dot);
    if (lane < nb) {
      s_red[0][lane][wave] = sh;
      s_red[1][lane][wave] = sk;
      s_red[2][lane][wave] = dot;
    }
  }
  aff::lds_barrier();

  uint32_t* const p_u32 = reinterpret_cast<uint32_t*>(partials);
  if (tid < nb) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
#pragma unroll
    for (uint32_t wp = 0; wp < kEngWaves; ++wp) {
      fsh += s_red[0][tid][wp];
      fsk += s_red[1][tid][wp];
      fdot += s_red[2][tid][wp];
    }
    const size_t pbase = ((size_t)c * kEngSplitD + sb) * 48u;
    __hip_atomic_store(&p_u32[pbase + 0u + tid], __float_as_uint(fsh), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&p_u32[pbase + 16u + tid], __float_as_uint(fsk), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&p_u32[pbase + 32u + tid], __float_as_uint(fdot), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
  aff::lds_barrier();

  if (tid == 0u) {
    const uint32_t prev =
        __hip_atomic_fetch_add(&ctr[c], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    const uint32_t is_last = (prev == kEngSplitD - 1u) ? 1u : 0u;
    if (is_last) {
      __hip_atomic_store(&ctr[c], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    s_last = is_last;
  }
  aff::lds_barrier();

  if (s_last && tid < nb) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
    const size_t cbase = (size_t)c * kEngSplitD * 48u;
#pragma unroll
    for (uint32_t s = 0u; s < kEngSplitD; ++s) {
      const size_t pbase = cbase + (size_t)s * 48u;
      fsh += __uint_as_float(
          __hip_atomic_load(&p_u32[pbase + 0u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
      fsk += __uint_as_float(
          __hip_atomic_load(&p_u32[pbase + 16u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
      fdot += __uint_as_float(
          __hip_atomic_load(&p_u32[pbase + 32u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }
    part_out[(size_t)c * nb + tid] = fsh;
    part_out[((size_t)n_hc + c) * nb + tid] = fsk;
    part_out[((size_t)2u * n_hc + c) * nb + tid] = fdot;
  }
}

template <bool BF16>
__global__ __launch_bounds__(kEngThreads) void engram_gate_tok_wide_kernel(
    void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, float eps) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t = blockIdx.x * 32u + lane;
  if (n_hc > kEngMaxHc) return;
  const bool tok_live = (t < nb);

  __shared__ float s_red[3][kEngWaves][32];
  __shared__ float s_gate[kEngMaxHc][32];

  for (uint32_t c = 0; c < n_hc; ++c) {
    const size_t band = (size_t)c * n_embd;
    float sh = 0.0f, sk = 0.0f, dot = 0.0f;
    for (uint32_t i = wave; i < n_embd; i += kEngWaves) {
      if (tok_live) {
        const float h = ld_hc(hc, (band + i) * hs + t, BF16);
        const float k = kv[(band + i) * nb + t];
        sh = fmaf(h, h, sh);
        sk = fmaf(k, k, sk);
        dot = fmaf(h * w[band + i], k, dot);
      }
    }
    s_red[0][wave][lane] = sh;
    s_red[1][wave][lane] = sk;
    s_red[2][wave][lane] = dot;
    aff::lds_barrier();

    if (wave == 0u && tok_live) {
      float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
#pragma unroll
      for (uint32_t wp = 0; wp < kEngWaves; ++wp) {
        fsh += s_red[0][wp][lane];
        fsk += s_red[1][wp][lane];
        fdot += s_red[2][wp][lane];
      }
      s_gate[c][lane] = engram_gate_from_partials(fsh, fsk, fdot, n_embd, eps);
    }
    aff::lds_barrier();
  }

  const size_t vband = (size_t)n_hc * n_embd;
  for (uint32_t i = wave; i < n_embd; i += kEngWaves) {
    if (tok_live) {
      const float val = kv[(vband + i) * nb + t];
      for (uint32_t c = 0; c < n_hc; ++c) {
        const size_t off = ((size_t)c * n_embd + i) * hs + t;
        st_hc(hc, off, ld_hc(hc, off, BF16) + s_gate[c][lane] * val, BF16);
      }
    }
  }
}

void engram_gate_hip(void* hc, bool hc_bf16, const float* kv, const float* w, uint32_t n_embd,
                     uint32_t n_hc, uint32_t nb, uint32_t hc_stride, float eps, void* stream) {
  if (!hc || !kv || !w || !n_embd || !n_hc || !nb || hc_stride < nb) return;
  if (nb >= 2u && nb <= 16u) {
    hipStream_t st = (hipStream_t)stream;
    if (engram_64wg_enabled() && n_embd >= 512u && n_hc <= kEngMaxHc) {
      if (EngramScratch* const sc = engram_scratch_get(st)) {
        const dim3 g(n_hc, kEngSplitD), b(kEngThreads);
        if (hc_bf16) {
          hipLaunchKernelGGL(engram_gate_v2_reduce_64wg_kernel<true>, g, b, 0, st, hc, kv, w,
                             sc->partials, sc->gates, sc->ctr, n_embd, n_hc, nb, hc_stride, eps);
          hipLaunchKernelGGL(engram_gate_v2_apply_64wg_kernel<true>, g, b, 0, st, hc, kv, sc->gates,
                             n_embd, n_hc, nb, hc_stride);
        } else {
          hipLaunchKernelGGL(engram_gate_v2_reduce_64wg_kernel<false>, g, b, 0, st, hc, kv, w,
                             sc->partials, sc->gates, sc->ctr, n_embd, n_hc, nb, hc_stride, eps);
          hipLaunchKernelGGL(engram_gate_v2_apply_64wg_kernel<false>, g, b, 0, st, hc, kv,
                             sc->gates, n_embd, n_hc, nb, hc_stride);
        }
        AFF_HIP_CHECK(hipGetLastError());
        return;
      }
    }
    const dim3 g(n_hc), b(kEngThreads);
    if (hc_bf16)
      hipLaunchKernelGGL(engram_gate_tok_v2_kernel<true>, g, b, 0, st, hc, kv, w,
                         n_embd, n_hc, nb, hc_stride, eps);
    else
      hipLaunchKernelGGL(engram_gate_tok_v2_kernel<false>, g, b, 0, st, hc, kv,
                         w, n_embd, n_hc, nb, hc_stride, eps);
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  if (nb > 16u && n_hc <= kEngMaxHc) {
    const dim3 g((nb + 31u) / 32u), b(kEngThreads);
    if (hc_bf16)
      hipLaunchKernelGGL(engram_gate_tok_wide_kernel<true>, g, b, 0, (hipStream_t)stream, hc, kv,
                         w, n_embd, n_hc, nb, hc_stride, eps);
    else
      hipLaunchKernelGGL(engram_gate_tok_wide_kernel<false>, g, b, 0, (hipStream_t)stream, hc, kv,
                         w, n_embd, n_hc, nb, hc_stride, eps);
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  if (n_hc <= kEngMaxHc) {
    const dim3 g(nb), b(kEngThreads);
    if (hc_bf16)
      hipLaunchKernelGGL(engram_gate_tok_kernel<true>, g, b, 0, (hipStream_t)stream, hc, kv, w,
                         n_embd, n_hc, nb, hc_stride, eps);
    else
      hipLaunchKernelGGL(engram_gate_tok_kernel<false>, g, b, 0, (hipStream_t)stream, hc, kv, w,
                         n_embd, n_hc, nb, hc_stride, eps);
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  const uint32_t thr = nb < 256u ? nb : 256u;
  const dim3 g(n_hc, (nb + thr - 1u) / thr), b(thr);
  if (hc_bf16)
    hipLaunchKernelGGL(engram_gate_kernel<true>, g, b, 0, (hipStream_t)stream, hc, kv, w, n_embd,
                       n_hc, nb, hc_stride, eps);
  else
    hipLaunchKernelGGL(engram_gate_kernel<false>, g, b, 0, (hipStream_t)stream, hc, kv, w, n_embd,
                       n_hc, nb, hc_stride, eps);
  AFF_HIP_CHECK(hipGetLastError());
}

template <bool BF16, uint32_t T_LANE>
__global__ __launch_bounds__(kEngThreads) void engram_gate_partial_dec_kernel(
    const void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    float* __restrict__ part_out, uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs,
    uint32_t row_lo, uint32_t row_hi) {
  static_assert(T_LANE == 1u || T_LANE == 8u || T_LANE == 16u,
                "T_LANE must be 1, 8, or 16");
  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t = (T_LANE == 1u) ? 0u : (tid & (T_LANE - 1u));
  if (c >= n_hc || n_hc > kEngMaxHc || nb > T_LANE) return;

  const uint32_t key_hi = row_hi < n_hc * n_embd ? row_hi : n_hc * n_embd;
  const uint32_t b_lo = c * n_embd;
  const uint32_t b_hi = b_lo + n_embd;
  const uint32_t lo = (row_lo > b_lo) ? (row_lo - b_lo) : 0u;
  const uint32_t hi = (key_hi < b_hi) ? (key_hi > b_lo ? key_hi - b_lo : 0u) : n_embd;
  if (lo >= hi) {
    if (tid < nb) {
      part_out[(size_t)c * nb + tid] = 0.0f;
      part_out[((size_t)n_hc + c) * nb + tid] = 0.0f;
      part_out[((size_t)2u * n_hc + c) * nb + tid] = 0.0f;
    }
    return;
  }

  __shared__ float s_red[3][T_LANE][kEngWaves];
  const bool tok_live = (T_LANE == 1u) ? true : (t < nb);
  constexpr uint32_t d_stride = kEngThreads / T_LANE;
  const uint32_t d_off = (T_LANE == 1u) ? tid : (tid / T_LANE);
  float sh = 0.0f, sk = 0.0f, dot = 0.0f;
  for (uint32_t i = lo + d_off; i < hi; i += d_stride) {
    if (tok_live) {
      const float h = ld_hc(hc, ((size_t)b_lo + i) * hs + t, BF16);
      const float k = kv[((size_t)b_lo + i) * nb + t];
      sh = fmaf(h, h, sh);
      sk = fmaf(k, k, sk);
      dot = fmaf(h * w[b_lo + i], k, dot);
    }
  }
  if constexpr (T_LANE == 1u) {
    sh = aff::wave_reduce_add_dpp(sh);
    sk = aff::wave_reduce_add_dpp(sk);
    dot = aff::wave_reduce_add_dpp(dot);
    if (lane == 0u) {
      s_red[0][0][wave] = sh;
      s_red[1][0][wave] = sk;
      s_red[2][0][wave] = dot;
    }
  } else if constexpr (T_LANE == 8u) {
    sh += aff::dpp_xor_lane<16u>(sh);
    sk += aff::dpp_xor_lane<16u>(sk);
    dot += aff::dpp_xor_lane<16u>(dot);
    sh += aff::dpp_xor_lane<8u>(sh);
    sk += aff::dpp_xor_lane<8u>(sk);
    dot += aff::dpp_xor_lane<8u>(dot);
    if (lane < nb) {
      s_red[0][lane][wave] = sh;
      s_red[1][lane][wave] = sk;
      s_red[2][lane][wave] = dot;
    }
  } else {
    sh += aff::dpp_xor_lane<16u>(sh);
    sk += aff::dpp_xor_lane<16u>(sk);
    dot += aff::dpp_xor_lane<16u>(dot);
    if (lane < nb) {
      s_red[0][lane][wave] = sh;
      s_red[1][lane][wave] = sk;
      s_red[2][lane][wave] = dot;
    }
  }
  aff::lds_barrier();

  if (tid < nb) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
#pragma unroll
    for (uint32_t wp = 0; wp < kEngWaves; ++wp) {
      fsh += s_red[0][tid][wp];
      fsk += s_red[1][tid][wp];
      fdot += s_red[2][tid][wp];
    }
    part_out[(size_t)c * nb + tid] = fsh;
    part_out[((size_t)n_hc + c) * nb + tid] = fsk;
    part_out[((size_t)2u * n_hc + c) * nb + tid] = fdot;
  }
}

template <bool BF16>
__global__ __launch_bounds__(kEngThreads) void engram_gate_partial_tok_kernel(
    const void* __restrict__ hc, const float* __restrict__ kv, const float* __restrict__ w,
    float* __restrict__ part_out, uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs,
    uint32_t row_lo, uint32_t row_hi) {
  const uint32_t block_t0 = blockIdx.x * 32u;
  const uint32_t c = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t = block_t0 + lane;
  if (c >= n_hc || n_hc > kEngMaxHc) return;

  const bool tok_live = (t < nb);
  const uint32_t key_hi = row_hi < n_hc * n_embd ? row_hi : n_hc * n_embd;
  const uint32_t b_lo = c * n_embd;
  const uint32_t b_hi = b_lo + n_embd;
  const uint32_t lo = (row_lo > b_lo) ? (row_lo - b_lo) : 0u;
  const uint32_t hi = (key_hi < b_hi) ? (key_hi > b_lo ? key_hi - b_lo : 0u) : n_embd;
  if (lo >= hi) {
    if (wave == 0u && tok_live) {
      part_out[(size_t)c * nb + t] = 0.0f;
      part_out[((size_t)n_hc + c) * nb + t] = 0.0f;
      part_out[((size_t)2u * n_hc + c) * nb + t] = 0.0f;
    }
    return;
  }

  __shared__ float s_red[3][kEngWaves][32];
  float sh = 0.0f, sk = 0.0f, dot = 0.0f;
  for (uint32_t i = lo + wave; i < hi; i += kEngWaves) {
    if (tok_live) {
      const float h = ld_hc(hc, ((size_t)b_lo + i) * hs + t, BF16);
      const float k = kv[((size_t)b_lo + i) * nb + t];
      sh = fmaf(h, h, sh);
      sk = fmaf(k, k, sk);
      dot = fmaf(h * w[b_lo + i], k, dot);
    }
  }
  s_red[0][wave][lane] = sh;
  s_red[1][wave][lane] = sk;
  s_red[2][wave][lane] = dot;
  aff::lds_barrier();

  if (wave == 0u && tok_live) {
    float fsh = 0.0f, fsk = 0.0f, fdot = 0.0f;
#pragma unroll
    for (uint32_t wp = 0; wp < kEngWaves; ++wp) {
      fsh += s_red[0][wp][lane];
      fsk += s_red[1][wp][lane];
      fdot += s_red[2][wp][lane];
    }
    part_out[(size_t)c * nb + t] = fsh;
    part_out[((size_t)n_hc + c) * nb + t] = fsk;
    part_out[((size_t)2u * n_hc + c) * nb + t] = fdot;
  }
}

template <bool BF16, uint32_t T_LANE, bool V_BF16 = false>
__global__ __launch_bounds__(kEngThreads) void engram_gate_apply_dec_kernel(
    void* __restrict__ hc, const float* __restrict__ kv, const uint16_t* __restrict__ v_bf16,
    const float* __restrict__ part_a, const float* __restrict__ part_b, uint32_t n_embd,
    uint32_t n_hc, uint32_t nb, uint32_t hs, float eps) {
  static_assert(T_LANE == 1u || T_LANE == 8u || T_LANE == 16u,
                "T_LANE must be 1, 8, or 16");
  const uint32_t tid = threadIdx.x;
  const uint32_t t = (T_LANE == 1u) ? 0u : (tid & (T_LANE - 1u));
  if (n_hc > kEngMaxHc || nb > T_LANE) return;

  __shared__ float s_gate[kEngMaxHc][T_LANE];
  if (tid < n_hc * T_LANE) {
    const uint32_t c = (T_LANE == 1u) ? tid : (tid / T_LANE);
    const uint32_t tt = (T_LANE == 1u) ? 0u : (tid & (T_LANE - 1u));
    if (tt < nb) {
      const float fsh = part_a[(size_t)c * nb + tt] + part_b[(size_t)c * nb + tt];
      const float fsk = part_a[((size_t)n_hc + c) * nb + tt] +
                        part_b[((size_t)n_hc + c) * nb + tt];
      const float fdot = part_a[((size_t)2u * n_hc + c) * nb + tt] +
                         part_b[((size_t)2u * n_hc + c) * nb + tt];
      s_gate[c][tt] = engram_gate_from_partials(fsh, fsk, fdot, n_embd, eps);
    }
  }
  aff::lds_barrier();

  const bool tok_live = (T_LANE == 1u) ? true : (t < nb);
  const uint32_t d_per = (n_embd + gridDim.x - 1u) / gridDim.x;
  const uint32_t d_lo = blockIdx.x * d_per;
  const uint32_t d_hi = (d_lo + d_per < n_embd) ? (d_lo + d_per) : n_embd;
  constexpr uint32_t d_stride = kEngThreads / T_LANE;
  const uint32_t d_off = (T_LANE == 1u) ? tid : (tid / T_LANE);
  const size_t vband = (size_t)n_hc * n_embd;
  for (uint32_t i = d_lo + d_off; i < d_hi; i += d_stride) {
    if (tok_live) {
      const float val = V_BF16 ? wmma::bf16_to_f32(v_bf16[(size_t)i * nb + t])
                               : kv[(vband + i) * nb + t];
      for (uint32_t c = 0; c < n_hc; ++c) {
        const size_t off = ((size_t)c * n_embd + i) * hs + t;
        st_hc(hc, off, ld_hc(hc, off, BF16) + s_gate[c][t] * val, BF16);
      }
    }
  }
}

template <bool BF16, bool V_BF16 = false>
__global__ __launch_bounds__(kEngThreads) void engram_gate_apply_tok_kernel(
    void* __restrict__ hc, const float* __restrict__ kv, const uint16_t* __restrict__ v_bf16,
    const float* __restrict__ part_a, const float* __restrict__ part_b, uint32_t n_embd,
    uint32_t n_hc, uint32_t nb, uint32_t hs, float eps) {
  const uint32_t block_t0 = blockIdx.x * 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t = block_t0 + lane;
  if (n_hc > kEngMaxHc) return;

  const bool tok_live = (t < nb);
  __shared__ float s_gate[kEngMaxHc][32];
  if (wave < n_hc && tok_live) {
    const float fsh = part_a[(size_t)wave * nb + t] + part_b[(size_t)wave * nb + t];
    const float fsk = part_a[((size_t)n_hc + wave) * nb + t] +
                      part_b[((size_t)n_hc + wave) * nb + t];
    const float fdot = part_a[((size_t)2u * n_hc + wave) * nb + t] +
                       part_b[((size_t)2u * n_hc + wave) * nb + t];
    s_gate[wave][lane] = engram_gate_from_partials(fsh, fsk, fdot, n_embd, eps);
  }
  aff::lds_barrier();

  const uint32_t d_per = (n_embd + gridDim.y - 1u) / gridDim.y;
  const uint32_t d_lo = blockIdx.y * d_per;
  const uint32_t d_hi = (d_lo + d_per < n_embd) ? (d_lo + d_per) : n_embd;
  const size_t vband = (size_t)n_hc * n_embd;
  for (uint32_t i = d_lo + wave; i < d_hi; i += kEngWaves) {
    if (tok_live) {
      const float val = V_BF16 ? wmma::bf16_to_f32(v_bf16[(size_t)i * nb + t])
                               : kv[(vband + i) * nb + t];
      for (uint32_t c = 0; c < n_hc; ++c) {
        const size_t off = ((size_t)c * n_embd + i) * hs + t;
        st_hc(hc, off, ld_hc(hc, off, BF16) + s_gate[c][lane] * val, BF16);
      }
    }
  }
}

__global__ __launch_bounds__(kEngThreads) void engram_pack_f32_to_bf16_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst, uint64_t n) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 7u) == 0u) && ((n & 3ull) == 0ull)) {
    const uint64_t n4 = n >> 2;
    const float4* const s4 = reinterpret_cast<const float4*>(src);
    uint2* const d2 = reinterpret_cast<uint2*>(dst);
    for (uint64_t i = idx; i < n4; i += stride) {
      const float4 v = s4[i];
      const uint32_t lo =
          (uint32_t)wmma::f32_to_bf16(v.x) | ((uint32_t)wmma::f32_to_bf16(v.y) << 16);
      const uint32_t hi =
          (uint32_t)wmma::f32_to_bf16(v.z) | ((uint32_t)wmma::f32_to_bf16(v.w) << 16);
      d2[i] = make_uint2(lo, hi);
    }
    return;
  }
  for (uint64_t i = idx; i < n; i += stride) {
    dst[i] = wmma::f32_to_bf16(src[i]);
  }
}

void engram_gate_partial_hip(const void* hc, bool hc_bf16, const float* kv, const float* w,
                             float* part_out, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                             uint32_t hc_stride, uint32_t row_lo, uint32_t row_hi, void* stream) {
  if (!hc || !kv || !w || !part_out || !n_embd || !n_hc || !nb || hc_stride < nb ||
      n_hc > kEngMaxHc)
    return;
  if (nb <= 16u) {
    hipStream_t st = (hipStream_t)stream;
    if (engram_64wg_enabled() && n_embd >= 512u) {
      if (EngramScratch* const sc = engram_scratch_get(st)) {
        const dim3 g(n_hc, kEngSplitD), b(kEngThreads);
#define AFF_EG_PARTIAL_DEC_64WG(TL_)                                                               \
  do {                                                                                             \
    if (hc_bf16)                                                                                   \
      hipLaunchKernelGGL((engram_gate_partial_dec_64wg_kernel<true, TL_>), g, b, 0, st, hc, kv, w, \
                         sc->partials, sc->ctr, part_out, n_embd, n_hc, nb, hc_stride, row_lo,     \
                         row_hi);                                                                  \
    else                                                                                           \
      hipLaunchKernelGGL((engram_gate_partial_dec_64wg_kernel<false, TL_>), g, b, 0, st, hc, kv,   \
                         w, sc->partials, sc->ctr, part_out, n_embd, n_hc, nb, hc_stride, row_lo,  \
                         row_hi);                                                                  \
  } while (0)
        if (nb == 1u)      AFF_EG_PARTIAL_DEC_64WG(1u);
        else if (nb <= 8u) AFF_EG_PARTIAL_DEC_64WG(8u);
        else               AFF_EG_PARTIAL_DEC_64WG(16u);
#undef AFF_EG_PARTIAL_DEC_64WG
        AFF_HIP_CHECK(hipGetLastError());
        return;
      }
    }
    const dim3 g(n_hc), b(kEngThreads);
#define AFF_EG_PARTIAL_DEC(TL_)                                                                 \
  do {                                                                                          \
    if (hc_bf16)                                                                                \
      hipLaunchKernelGGL((engram_gate_partial_dec_kernel<true, TL_>), g, b, 0,                  \
                         (hipStream_t)stream, hc, kv, w, part_out, n_embd, n_hc, nb, hc_stride, \
                         row_lo, row_hi);                                                       \
    else                                                                                        \
      hipLaunchKernelGGL((engram_gate_partial_dec_kernel<false, TL_>), g, b, 0,                 \
                         (hipStream_t)stream, hc, kv, w, part_out, n_embd, n_hc, nb, hc_stride, \
                         row_lo, row_hi);                                                       \
  } while (0)
    if (nb == 1u)      AFF_EG_PARTIAL_DEC(1u);
    else if (nb <= 8u) AFF_EG_PARTIAL_DEC(8u);
    else               AFF_EG_PARTIAL_DEC(16u);
#undef AFF_EG_PARTIAL_DEC
  } else {
    const dim3 g((nb + 31u) / 32u, n_hc), b(kEngThreads);
    if (hc_bf16)
      hipLaunchKernelGGL(engram_gate_partial_tok_kernel<true>, g, b, 0, (hipStream_t)stream, hc, kv,
                         w, part_out, n_embd, n_hc, nb, hc_stride, row_lo, row_hi);
    else
      hipLaunchKernelGGL(engram_gate_partial_tok_kernel<false>, g, b, 0, (hipStream_t)stream, hc,
                         kv, w, part_out, n_embd, n_hc, nb, hc_stride, row_lo, row_hi);
  }
  AFF_HIP_CHECK(hipGetLastError());
}

void engram_pack_f32_to_bf16_hip(const float* src, uint16_t* dst, uint64_t n, void* stream) {
  if (!src || !dst || !n) return;
  const bool vec4 =
      (((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 7u) == 0u) && ((n & 3ull) == 0ull);
  const uint64_t work = vec4 ? (n >> 2) : n;
  const uint64_t raw_blk = (work + kEngThreads - 1ull) / kEngThreads;
  const uint32_t blocks = (raw_blk > 1024ull) ? 1024u : (uint32_t)raw_blk;
  hipLaunchKernelGGL(engram_pack_f32_to_bf16_kernel, dim3(blocks), dim3(kEngThreads), 0,
                     (hipStream_t)stream, src, dst, n);
  AFF_HIP_CHECK(hipGetLastError());
}

void engram_gate_apply_hip(void* hc, bool hc_bf16, const float* kv, const float* part_a,
                           const float* part_b, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                           uint32_t hc_stride, float eps, void* stream, const uint16_t* v_bf16) {
  if (!hc || (!kv && !v_bf16) || !part_a || !part_b || !n_embd || !n_hc || !nb ||
      hc_stride < nb || n_hc > kEngMaxHc)
    return;
  const bool use_v_bf16 = (v_bf16 != nullptr);
  if (nb <= 16u) {
    const uint32_t d_step = (nb == 1u) ? 256u : (nb <= 8u ? 32u : 16u);
    uint32_t d_tiles = engram_64wg_enabled() ? ((n_embd >= 512u) ? 64u : 1u)
                                             : ((n_embd >= 2048u) ? 8u : 1u);
    const uint32_t max_tiles = (n_embd + d_step - 1u) / d_step;
    if (d_tiles > max_tiles) d_tiles = max_tiles;
    const dim3 g(d_tiles), b(kEngThreads);
#define AFF_EG_APPLY_DEC(TL_, VB_)                                                              \
  do {                                                                                          \
    if (hc_bf16)                                                                                \
      hipLaunchKernelGGL((engram_gate_apply_dec_kernel<true, TL_, VB_>), g, b, 0,               \
                         (hipStream_t)stream, hc, kv, v_bf16, part_a, part_b, n_embd, n_hc, nb, \
                         hc_stride, eps);                                                       \
    else                                                                                        \
      hipLaunchKernelGGL((engram_gate_apply_dec_kernel<false, TL_, VB_>), g, b, 0,              \
                         (hipStream_t)stream, hc, kv, v_bf16, part_a, part_b, n_embd, n_hc, nb, \
                         hc_stride, eps);                                                       \
  } while (0)
    if (use_v_bf16) {
      if (nb == 1u)      AFF_EG_APPLY_DEC(1u, true);
      else if (nb <= 8u) AFF_EG_APPLY_DEC(8u, true);
      else               AFF_EG_APPLY_DEC(16u, true);
    } else {
      if (nb == 1u)      AFF_EG_APPLY_DEC(1u, false);
      else if (nb <= 8u) AFF_EG_APPLY_DEC(8u, false);
      else               AFF_EG_APPLY_DEC(16u, false);
    }
#undef AFF_EG_APPLY_DEC
  } else {
    uint32_t d_tiles = (nb < 512u) ? 8u : 4u;
    const uint32_t max_tiles = (n_embd + kEngWaves - 1u) / kEngWaves;
    if (d_tiles > max_tiles) d_tiles = max_tiles;
    const dim3 g((nb + 31u) / 32u, d_tiles), b(kEngThreads);
#define AFF_EG_APPLY_TOK(VB_)                                                                   \
  do {                                                                                          \
    if (hc_bf16)                                                                                \
      hipLaunchKernelGGL((engram_gate_apply_tok_kernel<true, VB_>), g, b, 0,                    \
                         (hipStream_t)stream, hc, kv, v_bf16, part_a, part_b, n_embd, n_hc, nb, \
                         hc_stride, eps);                                                       \
    else                                                                                        \
      hipLaunchKernelGGL((engram_gate_apply_tok_kernel<false, VB_>), g, b, 0,                   \
                         (hipStream_t)stream, hc, kv, v_bf16, part_a, part_b, n_embd, n_hc, nb, \
                         hc_stride, eps);                                                       \
  } while (0)
    if (use_v_bf16) AFF_EG_APPLY_TOK(true);
    else            AFF_EG_APPLY_TOK(false);
#undef AFF_EG_APPLY_TOK
  }
  AFF_HIP_CHECK(hipGetLastError());
}

bool engram_mxfp8_requant_fp8_hip(const uint8_t* raw_mxfp8, uint8_t* out_q8, float* out_scales,
                                  uint32_t nt, uint32_t in_dim, hipStream_t stream) {
  if ((in_dim % 128u) != 0u) return false;
  if (nt == 0u) return true;
  if (in_dim == 0u || !raw_mxfp8 || !out_q8 || !out_scales) return false;
  const uint32_t nkb = in_dim >> 7;
  const uint32_t raw_stride = in_dim + (in_dim >> 5);
  hipLaunchKernelGGL(engram_mxfp8_requant_fp8_kernel, dim3(nkb, nt), dim3(32), 0, stream,
                     raw_mxfp8, out_q8, out_scales, nkb, in_dim, raw_stride);
  AFF_HIP_CHECK(hipGetLastError());
  return true;
}

}  // namespace aff
