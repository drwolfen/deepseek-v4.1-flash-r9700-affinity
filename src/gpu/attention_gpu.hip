// Shared-KV MQA attention on device, with the KV cache resident in VRAM.
//
// On the host this was the single largest remaining CPU cost. It is COMPUTE
// bound, not bandwidth bound, which is why it is worth moving: the work is n_heads x n_keys x width
// twice per layer — scores, then the weighted sum — and the CPU sustains a small fraction of what
// one card does on it.
//
// THE SHAPE IS FIXED, WHICH IS WHY ONE BLOCK PER HEAD IS ENOUGH.
// n_keys is bounded no matter how long the context gets: the raw sliding window is 128 and the
// lightning indexer admits at most index_topk (512) compressed rows, so a layer never attends over
// more than ~640 keys. aiter's unified attention splits the KV sequence across programs and then
// reduces the partials (its 3D path) precisely because a decode step with one KV head otherwise
// leaves the device idle — worth doing when n_keys is unbounded. Here 64 heads already give 64
// blocks and each block has real work, so the split-K machinery would add a reduction pass and a
// second kernel launch to solve a problem this model's sparsity already solved. If index_topk ever
// grows, that is the change to make.
//
// SEMANTICS THAT ARE EASY TO GET WRONG, all of them load-bearing:
//  * The value is the FULL 512-wide latent, rope tail included — not the leading 448. The rotation
//    is undone afterwards by re-applying RoPE with the sine negated.
//  * The sink SEEDS the softmax: m starts at sinks[h] and the denominator starts at exp(sink - m).
//    It contributes NO value vector, so the weights may sum to less than one. Adding it as a
//    pseudo-key with a value silently changes every output.
//  * One shared latent serves all 64 heads. The score uses all 512 dims and the value is the same
//    512 dims of the same vector; per-head K/V is never materialised.
//  * A compressed row the indexer did not select is skipped ENTIRELY — it must not reach the max
//    reduction either, or it shifts the softmax.

#include "gpu/attention_gpu.h"
#include "gpu/attn_flash.h"
#include "gpu/hip_common.h"
#include "gpu/device_math.h"

#include "ui/log.h"
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace aff {

// ---- cache element codecs ----------------------------------------------------------------------
//
// A row is laid out data-then-scales: `width` elements, followed for FP8 by width/64 f32 scales.
// The scale is a power of two chosen exactly as fp8_kv_qat chooses it, so for the nope part the
// encode below reproduces bytes the model already committed to rather than introducing rounding.

// f32 -> E4M3 byte, round-to-nearest-even, clamped to the format's +-448. For the nope part the
// input has already been through fp8_kv_qat, so this reproduces the exact byte the model chose;
// the rounding below only does real work on the rope tail.
static inline uint8_t e4m3_encode(float f) {
  uint32_t u; __builtin_memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 24) & 0x80u;
  float a = std::fabs(f);
  if (!(a > 0.0f)) return (uint8_t)sign;
  if (a > 448.0f) a = 448.0f;
  if (a >= 0x1p-6f) {                                   // normal
    __builtin_memcpy(&u, &a, 4);
    int e = (int)((u >> 23) & 0xFFu) - 127;
    const uint32_t m = u & 0x7FFFFFu;
    uint32_t mm = m >> 20;
    const uint32_t rem = m & 0xFFFFFu, half = 1u << 19;
    if (rem > half || (rem == half && (mm & 1u))) {
      if (++mm == 8u) { mm = 0; ++e; }
    }
    if (e > 8) { e = 8; mm = 7; }
    return (uint8_t)(sign | ((uint32_t)(e + 7) << 3) | mm);
  }
  uint32_t mm = (uint32_t)std::lrintf(a * 512.0f);       // subnormal: m * 2^-9
  if (mm >= 8u) return (uint8_t)(sign | 0x08u);
  return (uint8_t)(sign | mm);
}

// f32 -> IEEE binary16 bits, round-to-nearest-even. The input has already been rounded to fp16 on
// the way into the cache, so on the model's own data this is exact; the general path is here so the
// format is a format and not an assumption.
static inline uint16_t f16_encode(float f) {
  uint32_t u; __builtin_memcpy(&u, &f, 4);
  const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
  int e = (int)((u >> 23) & 0xFFu) - 127;
  uint32_t m = u & 0x7FFFFFu;
  if (e == 128) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));   // inf / nan
  if (e > 15) return (uint16_t)(sign | 0x7C00u);                         // overflow -> inf
  if (e >= -14) {                                                        // normal
    uint32_t mm = m >> 13;
    const uint32_t rem = m & 0x1FFFu, half = 1u << 12;
    if (rem > half || (rem == half && (mm & 1u))) {
      if (++mm == 0x400u) { mm = 0; ++e; if (e > 15) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)(e + 15) << 10) | mm);
  }
  if (e < -25) return sign;                                              // underflow -> +-0
  m |= 0x800000u;                                                        // subnormal
  const int sh = -e - 14 + 13;
  uint32_t mm = m >> sh;
  const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
  if (rem > half || (rem == half && (mm & 1u))) ++mm;
  return (uint16_t)(sign | mm);
}

// One 64-wide group of the nope part: the power-of-2 scale, then the bytes. Shared by FP8 and MIXED
// so there is exactly one place that decides what an E4M3 cache group looks like.
static inline float e4m3_group(const float* src, uint8_t* o) {
  float amax = 0.0f;
  for (uint32_t i = 0; i < kKvScaleGroup; ++i) amax = std::max(amax, std::fabs(src[i]));
  if (amax < 1e-4f) amax = 1e-4f;
  const float scale = std::ldexp(1.0f, (int)std::ceil(std::log2(amax / 448.0f)));
  for (uint32_t i = 0; i < kKvScaleGroup; ++i)
    o[i] = e4m3_encode(std::min(448.0f, std::max(-448.0f, src[i] / scale)));
  return scale;
}

void kv_encode_row(KvDtype d, const float* src, uint32_t width, uint32_t n_rot, void* dst) {
  if (d == KvDtype::F32) { __builtin_memcpy(dst, src, (size_t)width * 4); return; }
  // One encoder for FP8R, shared with the flash kernel's bench, so a change to the row layout
  // cannot land in one of them and not the other.
  if (d == KvDtype::FP8R) { kv_encode_fp8r_row(src, (uint8_t*)dst); return; }
  uint8_t* o = (uint8_t*)dst;
  // MIXED stops the E4M3 part at the rope tail and stores the tail at the precision the model kept
  // it in; FP8 runs E4M3 over the whole row, which re-rounds a tail that was never quantised.
  const uint32_t n_e4m3 = (d == KvDtype::MIXED) ? width - n_rot : width;
  float* sc = (float*)(o + ((d == KvDtype::MIXED) ? n_e4m3 + n_rot * 2 : width));
  for (uint32_t g = 0; g * kKvScaleGroup < n_e4m3; ++g) {
    const uint32_t off = g * kKvScaleGroup;
    sc[g] = e4m3_group(src + off, o + off);
  }
  if (d != KvDtype::MIXED) return;
  uint16_t* h = (uint16_t*)(o + n_e4m3);
  for (uint32_t i = 0; i < n_rot; ++i) h[i] = f16_encode(src[n_e4m3 + i]);
}

namespace {

constexpr int kAttnThreads = 256;
constexpr int kAttnWaves = kAttnThreads / kWave;


// One cached row, decoded on read. DT is a template parameter so the branch is resolved at compile
// time and the f32 path stays a plain load. The row stride comes in from the host rather than being
// recomputed here: two independent expressions for the same layout is how a cache silently reads
// the wrong row.
template <int DT>
struct KvRow {
  const uint8_t* p;
  const float* sc;
  const __half* h;
  uint32_t n_nope;
  __device__ __forceinline__ KvRow(const void* base, uint32_t row, uint32_t stride, uint32_t width,
                                   uint32_t nope)
      : p((const uint8_t*)base + (size_t)row * stride), sc(nullptr), h(nullptr), n_nope(nope) {
    if (DT == 2 || DT == 4) sc = (const float*)(p + width);
    if (DT == 3) {
      h  = (const __half*)(p + nope);
      sc = (const float*)(p + nope + (size_t)(width - nope) * 2);
    }
  }
  __device__ __forceinline__ float operator[](uint32_t i) const {
    if (DT == 0) return ((const float*)p)[i];
    if (DT == 4) return e4m3_decode(p[i]) * sc[0];   // one scale, the whole row
    if (DT == 3 && i >= n_nope) return __half2float(h[i - n_nope]);
    return e4m3_decode(p[i]) * sc[i >> 6];
  }
  __device__ __forceinline__ float row_scale() const { return sc[0]; }
  __device__ __forceinline__ bool is_aligned4() const {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
  }
};

// One block per (query head, token). The body is a __device__ function and not a kernel because
// there are now two entry points into it — decode's one token and prefill's sub-batch — and a
// difference between them would not be a crash, it would be text that reads correctly and attends
// to the wrong keys.
//
//   phase 1  each wave cooperatively dots one key at a time, scores land in LDS
//   phase 2  block-wide max, seeded by the sink
//   phase 3  every thread owns width/threads output dims and walks the keys
//
// The raw keys are ring slots raw0, raw0+1, ... raw0+n_raw-1 modulo `ring`. raw0 + j < 2 * ring
// always (raw0 < ring and j < n_raw <= ring), so the wrap is one conditional subtract.
// ---- the attention body, over kHeadsPerBlk query heads at once -------------------------------------
//
// This model is MQA: ONE kv head shared by every query head. With a grid of (head, token), one block
// per pair, every block re-reads the whole K/V window for its token — once per head. That made the
// kernel L2-bandwidth-bound at several times its own VALU roofline. The bytes were the problem, not
// the arithmetic.
//
// So a block now owns kHeadsPerBlk heads and loads each K/V element ONCE for all of them:
//
//   scores  a wave loads k[j] into registers and dots it against kHeadsPerBlk q vectors
//   AV      a thread loads k[d] once and accumulates into kHeadsPerBlk outputs
//
// kHeadsPerBlk == kAttnWaves is not a coincidence: it lets wave `w` own head `w`'s softmax entirely,
// so the per-head max and denominator are wave reductions with no block barrier at all.
constexpr uint32_t kHeadsPerBlk = kAttnWaves;          // 8
// Elements a lane stages in registers during the score loop. The real trip count is `width / kWave`,
// so this is the widest head the kernel can hold — a compile-time bound on a runtime shape.
constexpr uint32_t kQPerLane = 16;
constexpr uint32_t kMaxWidth = kQPerLane * (uint32_t)kWave;   // 512

// A wider head would run off the end of that register array, which is not a crash: it is text that
// reads correctly and attended to whatever was in the neighbouring registers.
void require_width(uint32_t width, const char* who) {
  if (width <= kMaxWidth) return;
  aff::ui::fatal("fatal: %s was given a %u-wide head. This kernel stages a head in registers "
               "and is compiled for at most %u.\n", who, width, kMaxWidth);
  std::abort();
}

__device__ __forceinline__ float bf16_to_f32_att(uint16_t h) {
  return __uint_as_float((uint32_t)h << 16);
}

// QB: the query buffer is bf16 rather than f32. The batched prefill path feeds it from the arena,
// where the heads buffer is bf16 and the flash kernel beside it reads the same thing; the
// single-token path still passes f32.
template <int DT, bool QB = false, bool DRAFT_SKIP = false, bool LOOKAHEAD = false,
          bool HAS_ALLOWED = true>
__device__ __forceinline__ void attend_body(
    const void* __restrict__ qbase, const void* __restrict__ raw, const void* __restrict__ comp,
    const uint8_t* __restrict__ allowed, const float* __restrict__ sinks, bool has_sink,
    float* __restrict__ obase, float* __restrict__ s_score, float* __restrict__ s_q,
    uint32_t raw0, uint32_t n_raw, uint32_t ring, uint32_t n_comp, uint32_t width, uint32_t nope,
    uint32_t stride, float scale, uint32_t nh) {

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1), wave = tid / kWave;
  const uint32_t n_keys = n_raw + n_comp;
  // Indexed by the block's OWN head count, not the constant. The launcher sizes LDS as
  // nhb * n_keys + nhb, so a fixed kHeadsPerBlk stride wrote past the end for any smaller nhb --
  // and the small-key cases still passed, because the stray address was at least consistent between
  // the write and the read. Only n_keys >= 128 pushed it far enough out to corrupt anything.
  float* s_inv = s_score + (size_t)nh * n_keys;               // nh floats

  const float NEG = -3.0e38f;
  const uint32_t per_lane = width / kWave;                  // 16 at width 512

  if (s_q) {
    const uint32_t tot_q = nh * width;
    for (uint32_t i = tid; i < tot_q; i += kAttnThreads) {
      s_q[i] = QB ? bf16_to_f32_att(static_cast<const uint16_t*>(qbase)[i])
                  : static_cast<const float*>(qbase)[i];
    }
    lds_barrier();
  }

  // ---- scores. One K row per wave iteration, reused across every head in the block.
  if constexpr (LOOKAHEAD) {
    uint32_t j = wave;
    if (j < n_keys) {
      bool cur_skip = HAS_ALLOWED && (j >= n_raw) && allowed && !allowed[j - n_raw];
      float cur_kv[kQPerLane];
      if (!cur_skip) {
        uint32_t rs = raw0 + j; if (rs >= ring) rs -= ring;
        const KvRow<DT> k = (j < n_raw) ? KvRow<DT>(raw, rs, stride, width, nope)
                                        : KvRow<DT>(comp, j - n_raw, stride, width, nope);
        for (uint32_t t = 0; t < per_lane; ++t) cur_kv[t] = k[lane + t * kWave];
      }
      while (j < n_keys) {
        const uint32_t j_next = j + kAttnWaves;
        bool next_skip = false;
        float next_kv[kQPerLane];
        if (j_next < n_keys) {
          next_skip = HAS_ALLOWED && (j_next >= n_raw) && allowed && !allowed[j_next - n_raw];
          if (!next_skip) {
            uint32_t rs_next = raw0 + j_next; if (rs_next >= ring) rs_next -= ring;
            const KvRow<DT> k_next = (j_next < n_raw) ? KvRow<DT>(raw, rs_next, stride, width, nope)
                                                      : KvRow<DT>(comp, j_next - n_raw, stride, width, nope);
            for (uint32_t t = 0; t < per_lane; ++t) next_kv[t] = k_next[lane + t * kWave];
          }
        }
        if (cur_skip) {
          if (lane == 0)
            for (uint32_t h = 0; h < nh; ++h) s_score[(size_t)h * n_keys + j] = NEG;
        } else {
          for (uint32_t h = 0; h < nh; ++h) {
            const float* qhs = s_q ? (s_q + (size_t)h * width) : nullptr;
            const float* qh = (s_q || QB) ? qhs : (const float*)qbase + (size_t)h * width;
            const uint16_t* qhb = (!s_q && QB) ? (const uint16_t*)qbase + (size_t)h * width : nullptr;
            float d = 0.0f;
            for (uint32_t t = 0; t < per_lane; ++t) {
              const float qv = qhb ? bf16_to_f32_att(qhb[lane + t * kWave]) : qh[lane + t * kWave];
              d = fmaf(qv, cur_kv[t], d);
            }
            d = wave_reduce_add_dpp(d);
            if (lane == 0) s_score[(size_t)h * n_keys + j] = d * scale;
          }
        }
        j = j_next;
        cur_skip = next_skip;
        for (uint32_t t = 0; t < per_lane; ++t) cur_kv[t] = next_kv[t];
      }
    }
  } else {
    for (uint32_t j = wave; j < n_keys; j += kAttnWaves) {
      const bool skip = HAS_ALLOWED && (j >= n_raw) && allowed && !allowed[j - n_raw];
      if (skip) {
        if (lane == 0)
          for (uint32_t h = 0; h < nh; ++h) s_score[(size_t)h * n_keys + j] = NEG;
        continue;
      }
      uint32_t rs = raw0 + j; if (rs >= ring) rs -= ring;
      const KvRow<DT> k = (j < n_raw) ? KvRow<DT>(raw, rs, stride, width, nope)
                                      : KvRow<DT>(comp, j - n_raw, stride, width, nope);
      if constexpr (DT == 4) {
        if (s_q && (width % 128u) == 0u && k.is_aligned4()) {
          const float ksc = k.row_scale();
          const uint32_t v_iters = per_lane >> 2;
          const uint32_t* p32 = reinterpret_cast<const uint32_t*>(k.p);
          uint32_t kv_pk[kQPerLane / 4u];
          for (uint32_t t = 0; t < v_iters; ++t) kv_pk[t] = p32[t * kWave + lane];
          for (uint32_t h = 0; h < nh; ++h) {
            const float4* q4 = reinterpret_cast<const float4*>(s_q + (size_t)h * width);
            float d = 0.0f;
            for (uint32_t t = 0; t < v_iters; ++t) {
              const uint32_t u = kv_pk[t];
              const float4 qv = q4[t * kWave + lane];
              const aff_f32x2 k01 = e4m3_decode_pk<false>(u);
              const aff_f32x2 k23 = e4m3_decode_pk<true>(u);
              d = fmaf(qv.x, k01.x, d);
              d = fmaf(qv.y, k01.y, d);
              d = fmaf(qv.z, k23.x, d);
              d = fmaf(qv.w, k23.y, d);
            }
            d = wave_reduce_add_dpp(d);
            if (lane == 0) s_score[(size_t)h * n_keys + j] = d * (ksc * scale);
          }
          continue;
        }
      }
      {
        float kv[kQPerLane];
        for (uint32_t t = 0; t < per_lane; ++t) kv[t] = k[lane + t * kWave];
        for (uint32_t h = 0; h < nh; ++h) {
          const float* qhs = s_q ? (s_q + (size_t)h * width) : nullptr;
          const float* qh = (s_q || QB) ? qhs : (const float*)qbase + (size_t)h * width;
          const uint16_t* qhb = (!s_q && QB) ? (const uint16_t*)qbase + (size_t)h * width : nullptr;
          float d = 0.0f;
          for (uint32_t t = 0; t < per_lane; ++t) {
            const float qv = qhb ? bf16_to_f32_att(qhb[lane + t * kWave]) : qh[lane + t * kWave];
            d = fmaf(qv, kv[t], d);
          }
          d = wave_reduce_add_dpp(d);
          if (lane == 0) s_score[(size_t)h * n_keys + j] = d * scale;
        }
      }
    }
  }
  lds_barrier();

  // ---- softmax, one head per wave. Purely wave-level, so no barrier until the scores are needed
  // by every thread again.
  if (wave < nh) {
    float* row = s_score + (size_t)wave * n_keys;
    const float sink = sinks ? sinks[wave] : 0.0f;
    float m = has_sink ? sink : NEG;
    for (uint32_t j = lane; j < n_keys; j += kWave) m = fmaxf(m, row[j]);
    m = wave_reduce_max_dpp(m);
    float den = 0.0f;
    for (uint32_t j = lane; j < n_keys; j += kWave) {
      const float sj = row[j];
      const float e = (sj != NEG) ? __expf(sj - m) : 0.0f;
      row[j] = e;
      den += e;
    }
    den = wave_reduce_add_dpp(den);
    if (has_sink) den += __expf(sink - m);
    if (lane == 0) s_inv[wave] = (den > 0.0f) ? 1.0f / den : 0.0f;
  }
  lds_barrier();

  // ---- weighted sum. k[d] is loaded once and feeds every head, which is the other half of the
  // per-head re-read this kernel used to pay.
  if constexpr (DT == 4 && !LOOKAHEAD) {
    const bool vec4_av =
        ((width & 3u) == 0u) && ((stride & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(raw) | reinterpret_cast<uintptr_t>(comp)) & 3u) == 0u);
    if (vec4_av) {
      const uint32_t w4 = width >> 2;
      for (uint32_t d4 = tid; d4 < w4; d4 += kAttnThreads) {
        float acc0[kHeadsPerBlk], acc1[kHeadsPerBlk], acc2[kHeadsPerBlk], acc3[kHeadsPerBlk];
#pragma unroll
        for (uint32_t h = 0; h < kHeadsPerBlk; ++h) {
          acc0[h] = 0.0f;
          acc1[h] = 0.0f;
          acc2[h] = 0.0f;
          acc3[h] = 0.0f;
        }
        for (uint32_t j = 0; j < n_keys; ++j) {
          if constexpr (DRAFT_SKIP) {
            bool all_zero = true;
            for (uint32_t h = 0; h < nh; ++h) {
              if (s_score[(size_t)h * n_keys + j] != 0.0f) { all_zero = false; break; }
            }
            if (all_zero) continue;
          }
          uint32_t rs = raw0 + j; if (rs >= ring) rs -= ring;
          const KvRow<DT> k = (j < n_raw) ? KvRow<DT>(raw, rs, stride, width, nope)
                                          : KvRow<DT>(comp, j - n_raw, stride, width, nope);
          const uint32_t u = reinterpret_cast<const uint32_t*>(k.p)[d4];
          const float ksc = k.row_scale();
          const aff_f32x2 k01 = e4m3_decode_pk<false>(u);
          const aff_f32x2 k23 = e4m3_decode_pk<true>(u);
          const float kd0 = k01.x * ksc, kd1 = k01.y * ksc;
          const float kd2 = k23.x * ksc, kd3 = k23.y * ksc;
#pragma unroll
          for (uint32_t h = 0; h < kHeadsPerBlk; ++h) {
            if (h < nh) {
              const float p = s_score[(size_t)h * n_keys + j];
              acc0[h] = fmaf(p, kd0, acc0[h]);
              acc1[h] = fmaf(p, kd1, acc1[h]);
              acc2[h] = fmaf(p, kd2, acc2[h]);
              acc3[h] = fmaf(p, kd3, acc3[h]);
            }
          }
        }
        const uint32_t d = d4 << 2;
#pragma unroll
        for (uint32_t h = 0; h < kHeadsPerBlk; ++h) {
          if (h < nh) {
            const float inv = s_inv[h];
            float* const dst = obase + (size_t)h * width + d;
            dst[0] = acc0[h] * inv;
            dst[1] = acc1[h] * inv;
            dst[2] = acc2[h] * inv;
            dst[3] = acc3[h] * inv;
          }
        }
      }
      return;
    }
  }
  for (uint32_t d = tid; d < width; d += kAttnThreads) {
    float acc[kHeadsPerBlk];
    for (uint32_t h = 0; h < nh; ++h) acc[h] = 0.0f;
    if constexpr (LOOKAHEAD) {
      float next_kd = 0.0f;
      if (0 < n_keys) {
        uint32_t rs0 = raw0; if (rs0 >= ring) rs0 -= ring;
        const KvRow<DT> k0 = (0 < n_raw) ? KvRow<DT>(raw, rs0, stride, width, nope)
                                         : KvRow<DT>(comp, 0 - n_raw, stride, width, nope);
        next_kd = k0[d];
      }
      for (uint32_t j = 0; j < n_keys; ++j) {
        const float cur_kd = next_kd;
        if (j + 1 < n_keys) {
          const uint32_t j_next = j + 1;
          uint32_t rs_next = raw0 + j_next; if (rs_next >= ring) rs_next -= ring;
          const KvRow<DT> k_next = (j_next < n_raw) ? KvRow<DT>(raw, rs_next, stride, width, nope)
                                                    : KvRow<DT>(comp, j_next - n_raw, stride, width, nope);
          next_kd = k_next[d];
        }
        if constexpr (DRAFT_SKIP) {
          bool all_zero = true;
          for (uint32_t h = 0; h < nh; ++h) {
            if (s_score[(size_t)h * n_keys + j] != 0.0f) { all_zero = false; break; }
          }
          if (all_zero) continue;
        }
        for (uint32_t h = 0; h < nh; ++h) acc[h] = fmaf(s_score[(size_t)h * n_keys + j], cur_kd, acc[h]);
      }
    } else {
      for (uint32_t j = 0; j < n_keys; ++j) {
        if constexpr (DRAFT_SKIP) {
          bool all_zero = true;
          for (uint32_t h = 0; h < nh; ++h) {
            if (s_score[(size_t)h * n_keys + j] != 0.0f) { all_zero = false; break; }
          }
          if (all_zero) continue;
        }
        uint32_t rs = raw0 + j; if (rs >= ring) rs -= ring;
        const KvRow<DT> k = (j < n_raw) ? KvRow<DT>(raw, rs, stride, width, nope)
                                        : KvRow<DT>(comp, j - n_raw, stride, width, nope);
        const float kd = k[d];
        for (uint32_t h = 0; h < nh; ++h) acc[h] = fmaf(s_score[(size_t)h * n_keys + j], kd, acc[h]);
      }
    }
    for (uint32_t h = 0; h < nh; ++h) obase[(size_t)h * width + d] = acc[h] * s_inv[h];
  }
}

static inline bool draft_skip_masked_enabled() {
  return AFF_CACHED_ENV_BOOL(draft_skip_masked, []() {
    const char* v = std::getenv("AFF_DRAFT_SKIP_MASKED");
    if (!v || !*v) v = std::getenv("AFF_DRAFT_RING_MASK_SKIP");
    if (v && (*v == '0' || std::strcmp(v, "false") == 0)) return false;
    return true; // default 1 for A/B candidate testing
  }());
}

static inline bool attn_lookahead_enabled() {
  return AFF_CACHED_ENV_BOOL(attn_lookahead, []() {
    const char* v = std::getenv("AFF_ATTN_LOOKAHEAD");
    if (v && (*v == '1' || std::strcmp(v, "true") == 0)) return true;
    return false;
  }());
}

template <int DT, bool DRAFT_SKIP = false, bool LOOKAHEAD = false, bool HAS_ALLOWED = true>
__global__ __launch_bounds__(kAttnThreads) void mqa_attend_kernel(
    const float* __restrict__ q, const void* __restrict__ raw, const void* __restrict__ comp,
    const uint8_t* __restrict__ allowed, const float* __restrict__ sinks,
    float* __restrict__ out, uint32_t raw0, uint32_t n_raw, uint32_t ring, uint32_t n_comp,
    uint32_t width, uint32_t nope, uint32_t stride, float scale, uint32_t n_head, uint32_t nhb,
    bool use_sq) {
  extern __shared__ __align__(16) float s_score[];              // nhb * n_keys, then nhb[, then s_q]
  const uint32_t h0 = blockIdx.x * nhb;
  const uint32_t nh = min(nhb, n_head - h0);
  const size_t q_off = (((size_t)nh * (n_raw + n_comp) + nh) + 3u) & ~size_t(3);
  float* const s_q = use_sq ? (s_score + q_off) : nullptr;
  attend_body<DT, false, DRAFT_SKIP, LOOKAHEAD, HAS_ALLOWED>(
      (const void*)(q + (size_t)h0 * width), raw, comp, allowed,
      sinks ? sinks + h0 : nullptr, sinks != nullptr, out + (size_t)h0 * width, s_score, s_q,
      raw0, n_raw, ring, n_comp, width, nope, stride, scale, nh);
}

// grid(n_head, n). blockIdx.y names the token; everything else is the same attention.
//
// The window comes from the ABSOLUTE position and nothing else — no cursor is threaded through,
// which is what makes committing the whole sub-batch first safe. `n_comp_v` is per token because
// the compressor emits a row every `ratio` positions, so tokens inside one sub-batch legitimately
// see different numbers of compressed rows; taking the batch's max here would let an early token
// attend to a row derived from a later one.
template <int DT, bool QB, bool DRAFT_SKIP = false, bool LOOKAHEAD = false, bool HAS_ALLOWED = true>
__global__ __launch_bounds__(kAttnThreads) void mqa_attend_batch_kernel(
    const void* __restrict__ q, const void* __restrict__ raw, const void* __restrict__ comp,
    const uint8_t* __restrict__ allowed, const uint32_t* __restrict__ n_comp_v,
    const float* __restrict__ sinks, float* __restrict__ out, uint32_t b0, uint32_t pos0,
    uint32_t sliding, uint32_t ring, uint32_t max_comp, uint32_t n_head, uint32_t width,
    uint32_t nope, uint32_t stride, float scale, uint32_t nhb, uint32_t flat_n,
    uint32_t flat_raw0, uint32_t raw_floor, bool use_sq) {

  extern __shared__ __align__(16) float s_score[];
  const uint32_t h0 = blockIdx.x * nhb, t = blockIdx.y;
  const uint32_t pos = pos0 + t;
  // Causal by construction: the window IS [pos-sliding+1, pos], so there is no mask to apply. The
  // DSpark draft is the one caller that wants the same window for every token — see the header.
  const uint32_t raw_avail = (pos >= raw_floor) ? (pos - raw_floor + 1u) : 0u;
  const uint32_t n_raw = flat_n ? flat_n : ((raw_avail < sliding) ? raw_avail : sliding);
  const uint32_t raw0 = flat_n ? flat_raw0 : ((pos + 1u - n_raw) % ring);
  const uint32_t n_comp = n_comp_v ? n_comp_v[t] : 0u;
  const uint32_t nh = min(nhb, n_head - h0);
  const size_t q_off = (((size_t)nh * (n_raw + n_comp) + nh) + 3u) & ~size_t(3);
  float* const s_q = use_sq ? (s_score + q_off) : nullptr;
  const size_t tok = (size_t)(b0 + t) * n_head * width + (size_t)h0 * width;
  const void* qp = QB ? (const void*)((const uint16_t*)q + tok)
                      : (const void*)((const float*)q + tok);
  attend_body<DT, QB, DRAFT_SKIP, LOOKAHEAD, HAS_ALLOWED>(
      qp, raw, comp, allowed ? allowed + (size_t)t * max_comp : nullptr,
      sinks ? sinks + h0 : nullptr, sinks != nullptr, out + tok, s_score, s_q, raw0,
      n_raw, ring, n_comp, width, nope, stride, scale, nh);
}

// kv_qat + kv_store for a whole sub-batch, one block per token, from the chunk's dim-major latent.
//
// The two steps are fused rather than merely batched because they were never separable in the
// first place: the pair only existed as two launches so that the single-token path could reuse
// kv_store_hip for the host-supplied row. Both halves are transcribed from the kernels above and
// must stay identical to them — the QAT's per-64 scale is chosen from the RAW column and the
// store's from the QAT'd, f16-rounded value, and swapping those two silently widens the cache
// error by the factor that the "reduction goes through LDS, not shuffles" comment describes.
// The learned norm and the RoPE tail that used to run in front of this kernel, as a prologue.
// `attn_kv` wrote the latent to d_u with a single-block launch and this kernel read it straight
// back — two launches for a couple of KiB, with nothing between them. Norm=true takes `v`
// from the prologue instead of from memory and NOTHING ELSE CHANGES — the QAT, the f16 round and
// the store are the same code, not a transcription of it.
//
// Bit-identical to rms_norm_rope_kernel followed by this kernel. That one ran 256 threads, so the
// reduction here is restricted to threads 0-255 with the same strided partition: 256 is 8 whole
// waves, so the __shfl_down is never partially predicated. The rotation is the same rope_cs and the
// same two expressions; a tail thread reads its partner out of LDS instead of out of global.
struct KvNorm {
  const float* w;                                   // learned norm weight, may be null
  float eps;
  uint32_t n_rot;
  uint32_t pos;
  float freq_scale, theta_scale, ext_factor, lo, hi;
};

template <int DT, bool Norm = false>
__global__ void kv_commit_batch_kernel(const float* __restrict__ kv, uint32_t nb, uint32_t b0,
                                       uint8_t* __restrict__ raw, uint64_t rb, uint32_t pos0,
                                       uint32_t ring, uint32_t width, uint32_t nope,
                                       KvNorm nrm = KvNorm{}) {
  extern __shared__ float s_abs[];                  // Norm only: width floats, then 32-float red
  __shared__ float s_wmax[32];                      // DPP16 per-wave maxes for QAT
  __shared__ float s_wmax2[32];                     // DPP16 per-wave maxes for cache encode
  const uint32_t t = blockIdx.x;
  const uint32_t i = threadIdx.x;
  const uint32_t lane = i & 31u, wave = i >> 5;
  uint8_t* slot = raw + (size_t)((pos0 + t) % ring) * rb;

  float v;
  if (Norm) {
    float* red = s_abs + width;                     // 64 more floats; the launcher adds them
    const float kv_i = (i < width) ? kv[(size_t)i * nb + b0 + t] : 0.0f;
    if (nb == 1u) {
      constexpr uint32_t kNT = 256;                 // rms_norm_rope_kernel's blockDim, exactly
      if (i < kNT) {
        float acc = 0.0f;
        for (uint32_t j = i; j < width; j += kNT) {
          const float f = kv[(size_t)j * nb + b0 + t];
          acc += f * f;
        }
        acc = wave_reduce_add_dpp(acc);
        if (lane == 0u) red[wave] = acc;
      }
      lds_barrier();
      if (i == 0u) {
        float s = 0.0f;
        for (uint32_t k = 0; k < kNT / 32u; ++k) s += red[k];
        red[0] = rsqrtf(s / (float)width + nrm.eps);
      }
    } else {
      if (i < width) s_abs[i] = kv_i;
      lds_barrier();
      if (i < 64u) {
        float acc = 0.0f;
        for (uint32_t j = i; j < width; j += 64u) {
          const float f = s_abs[j];
          acc += f * f;
        }
        red[i] = acc;
      }
      lds_barrier();
      if (i == 0u) {
        float s = 0.0f;
        for (uint32_t k = 0; k < 64u; ++k) s += red[k];
        red[0] = rsqrtf(s / (float)width + nrm.eps);
      }
    }
    lds_barrier();
    const float inv = red[0];
    if (i < width)
      s_abs[i] = kv_i * inv * (nrm.w ? nrm.w[i] : 1.0f);
    lds_barrier();
    if (i < nope) {
      v = s_abs[i];
    } else if (i < width) {
      // This thread's element is half of a rotated pair; the other half is its LDS neighbour.
      const uint32_t r = i - nope, k = r >> 1;
      float c, sn;
      rope_cs(k, pos0 + t, nrm.freq_scale, nrm.theta_scale, nrm.ext_factor, nrm.lo, nrm.hi, 1.0f,
              &c, &sn);
      const float x0 = s_abs[nope + 2u * k], x1 = s_abs[nope + 2u * k + 1u];
      v = (r & 1u) ? (x0 * sn + x1 * c) : (x0 * c - x1 * sn);
    } else {
      v = 0.0f;
    }
  } else {
    v = (i < width) ? kv[(size_t)i * nb + b0 + t] : 0.0f;
  }

  // ---- fp8_kv_qat, in place, NOPE part only ----
  const uint32_t n_qat = (nope / 64u) * 64u;
  {
    const float wmax = wave_reduce_max_dpp((i < n_qat) ? fabsf(v) : 0.0f);
    if (lane == 0u && i < n_qat) s_wmax[wave] = wmax;
  }
  lds_barrier();
  if (i < n_qat) {
    const uint32_t g = i >> 6;
    const float amax = fmaxf(s_wmax[2u * g], s_wmax[2u * g + 1u]);
    const float sc = exp2f(ceilf(log2f(fmaxf(amax, 1e-4f) / 448.0f)));
    v = e4m3_decode(e4m3_enc(fminf(448.0f, fmaxf(-448.0f, v / sc)))) * sc;
  }

  // ---- kv_store: f16-round first, then encode ----
  v = __half2float(__float2half(v));
  if (DT == 0) {
    if (i < width) ((float*)slot)[i] = v;
    return;
  }
  if (DT == 4) {
    const uint32_t n_waves = (width + 31u) >> 5;
    const float wmax = wave_reduce_max_dpp((i < width) ? fabsf(v) : 0.0f);
    if (lane == 0u) s_wmax2[wave] = wmax;
    lds_barrier();
    const float rmax = wave_reduce_max_dpp((lane < n_waves) ? s_wmax2[lane] : 0.0f);
    const float sc = exp2f(ceilf(log2f(fmaxf(rmax, 1e-4f) / 448.0f)));
    if (i == 0u) *(float*)(slot + width) = sc;
    if (i < width) slot[i] = e4m3_enc(fminf(448.0f, fmaxf(-448.0f, v / sc)));
    return;
  }
  const uint32_t n_e4m3 = (DT == 3) ? nope : width;
  float* g_scale = (float*)(slot + ((DT == 3) ? nope + (size_t)(width - nope) * 2 : width));
  {
    const float wmax = wave_reduce_max_dpp((i < n_e4m3) ? fabsf(v) : 0.0f);
    if (lane == 0u && i < n_e4m3) s_wmax2[wave] = wmax;
  }
  lds_barrier();

  if (i < n_e4m3) {
    const uint32_t g = i >> 6;
    const float amax = fmaxf(s_wmax2[2u * g], s_wmax2[2u * g + 1u]);
    const float sc = exp2f(ceilf(log2f(fmaxf(amax, 1e-4f) / 448.0f)));
    if ((i & 63u) == 0u) g_scale[g] = sc;
    slot[i] = e4m3_enc(fminf(448.0f, fmaxf(-448.0f, v / sc)));
  } else if (DT == 3 && i < width) {
    ((__half*)(slot + nope))[i - nope] = __float2half(v);
  }
}

__device__ __forceinline__ uint32_t kv_lds_swz(uint32_t tk, uint32_t d) {
  const uint32_t swz = ((tk & 15u) << 1) | ((tk >> 3) & 1u);
  return d ^ swz;
}

// 2-op IEEE-754 power-of-2 bit-ceil for positive normal F32 values (exact match to exp2f(ceilf(log2f(x)))).
__device__ __forceinline__ float kv_pow2_ceil_pos(float x) {
  const uint32_t u = __float_as_uint(x);
  return __uint_as_float((u + 0x007FFFFFu) & 0xFF800000u);
}

// Coalesced KV norm+rope+FP8R commit for width=512, n_rot=64: 16 tokens per WG read dim-major
// kv in contiguous 64-byte chunks along the token axis, then each wave owns one token in registers
// with bit-identical 64-bucket RMS sum, DPP RoPE/QAT, and coalesced 32-byte/128-byte slot writes.
template <bool FAST, bool FAST_SUM = false>
__global__ __launch_bounds__(256) void kv_norm_commit_fp8r_coalesced_kernel(
    const float* __restrict__ kv, uint32_t nb, uint32_t b0, uint32_t n, uint8_t* __restrict__ raw,
    uint64_t rb, uint32_t pos0, uint32_t ring, KvNorm nrm,
    const uint32_t* __restrict__ pos_dev = nullptr) {
  __shared__ float s_buf[16][512];
  const uint32_t t0 = blockIdx.x * 16u;
  const uint32_t tid = threadIdx.x;
  const uint32_t tk_ld = tid & 15u, d0 = tid >> 4;
  const bool tok_live = (t0 + tk_ld) < n;
  const uint32_t eff_pos0 = pos_dev ? *pos_dev : pos0;
#pragma unroll
  for (uint32_t step = 0u; step < 32u; ++step) {
    const uint32_t d = step * 16u + d0;
    const float v = tok_live ? kv[(size_t)d * nb + b0 + t0 + tk_ld] : 0.0f;
    s_buf[tk_ld][kv_lds_swz(tk_ld, d)] = v;
  }
  lds_barrier();

  const uint32_t lane = tid & 31u, wave = tid >> 5;
  for (uint32_t pass = 0u; pass < 2u; ++pass) {
    const uint32_t tk = pass * 8u + wave;
    float v[16];
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float x0 = s_buf[tk][kv_lds_swz(tk, lane + (uint32_t)m * 64u)];
      const float x1 = s_buf[tk][kv_lds_swz(tk, lane + 32u + (uint32_t)m * 64u)];
      v[m] = x0;
      v[8 + m] = x1;
      acc0 += x0 * x0;
      acc1 += x1 * x1;
    }
    float s = 0.0f;
    if constexpr (FAST && FAST_SUM) {
      s = wave_reduce_add_dpp(acc0 + acc1);
    } else {
#pragma unroll
      for (int k = 0; k < 32; ++k) s += __shfl(acc0, k, 32);
#pragma unroll
      for (int k = 0; k < 32; ++k) s += __shfl(acc1, k, 32);
    }
    const float inv = rsqrtf(s / 512.0f + nrm.eps);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      v[m] = v[m] * inv * (nrm.w ? nrm.w[lane + (uint32_t)m * 64u] : 1.0f);
      v[8 + m] = v[8 + m] * inv * (nrm.w ? nrm.w[lane + 32u + (uint32_t)m * 64u] : 1.0f);
    }
    {
      const float p7 = dpp_xor_lane<1u>(v[7]);
      const float p15 = dpp_xor_lane<1u>(v[15]);
      float c0, sn0, c1, sn1;
      rope_cs(lane >> 1, eff_pos0 + t0 + tk, nrm.freq_scale, nrm.theta_scale, nrm.ext_factor,
              nrm.lo, nrm.hi, 1.0f, &c0, &sn0);
      rope_cs(16u + (lane >> 1), eff_pos0 + t0 + tk, nrm.freq_scale, nrm.theta_scale,
              nrm.ext_factor, nrm.lo, nrm.hi, 1.0f, &c1, &sn1);
      v[7]  = (lane & 1u) ? (p7  * sn0 + v[7]  * c0) : (v[7]  * c0 - p7  * sn0);
      v[15] = (lane & 1u) ? (p15 * sn1 + v[15] * c1) : (v[15] * c1 - p15 * sn1);
    }
#pragma unroll
    for (int m = 0; m < 7; ++m) {
      float amax = fmaxf(fabsf(v[m]), fabsf(v[8 + m]));
      amax = wave_reduce_max_dpp(amax);
      if constexpr (FAST) {
        const float qsc = kv_pow2_ceil_pos(fmaxf(amax, 1e-4f) / 448.0f);
        const float inv_qsc = 1.0f / qsc;
        const float c0 = fminf(448.0f, fmaxf(-448.0f, v[m] * inv_qsc));
        const float c1 = fminf(448.0f, fmaxf(-448.0f, v[8 + m] * inv_qsc));
#if __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
        const uint32_t pk = (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, 0, false);
#else
        const uint32_t pk = (uint32_t)e4m3_enc_sw(c0) | ((uint32_t)e4m3_enc_sw(c1) << 8);
#endif
        const aff_f32x2 dq = e4m3_decode_pk<false>(pk);
        v[m]     = dq.x * qsc;
        v[8 + m] = dq.y * qsc;
      } else {
        const float qsc = exp2f(ceilf(log2f(fmaxf(amax, 1e-4f) / 448.0f)));
        v[m]     = e4m3_decode(e4m3_enc(fminf(448.0f, fmaxf(-448.0f, v[m]     / qsc)))) * qsc;
        v[8 + m] = e4m3_decode(e4m3_enc(fminf(448.0f, fmaxf(-448.0f, v[8 + m] / qsc)))) * qsc;
      }
    }
    float lmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = __half2float(__float2half(v[j]));
      lmax = fmaxf(lmax, fabsf(v[j]));
    }
    const float rmax = wave_reduce_max_dpp(lmax);
    const float sc = FAST ? kv_pow2_ceil_pos(fmaxf(rmax, 1e-4f) / 448.0f)
                          : exp2f(ceilf(log2f(fmaxf(rmax, 1e-4f) / 448.0f)));
    if (t0 + tk < n) {
      uint8_t* const slot = raw + (size_t)((eff_pos0 + t0 + tk) % ring) * rb;
      if (lane == 0u) *(float*)(slot + 512u) = sc;
      if constexpr (FAST) {
        const float inv_sc = 1.0f / sc;
        uint32_t* const slot_u32 = reinterpret_cast<uint32_t*>(slot);
        const uint32_t seg = lane >> 3;
        const uint32_t base_l = (lane & 7u) * 4u;
        const uint32_t shift = seg * 8u;
#pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
          const uint32_t m0 = g * 2u;
          const uint32_t m1 = m0 + 1u;
          const float a0 = fminf(448.0f, fmaxf(-448.0f, v[m0] * inv_sc));
          const float a1 = fminf(448.0f, fmaxf(-448.0f, v[8u + m0] * inv_sc));
          const float a2 = fminf(448.0f, fmaxf(-448.0f, v[m1] * inv_sc));
          const float a3 = fminf(448.0f, fmaxf(-448.0f, v[8u + m1] * inv_sc));
#if __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
          int pk_i = 0;
          pk_i = __builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, pk_i, false);
          pk_i = __builtin_amdgcn_cvt_pk_fp8_f32(a2, a3, pk_i, true);
          const uint32_t pk = (uint32_t)pk_i;
#else
          const uint32_t pk = (uint32_t)e4m3_enc_sw(a0) | ((uint32_t)e4m3_enc_sw(a1) << 8) |
                              ((uint32_t)e4m3_enc_sw(a2) << 16) | ((uint32_t)e4m3_enc_sw(a3) << 24);
#endif
          const uint32_t p0 = (uint32_t)__shfl((int)pk, (int)(base_l + 0u), 32);
          const uint32_t p1 = (uint32_t)__shfl((int)pk, (int)(base_l + 1u), 32);
          const uint32_t p2 = (uint32_t)__shfl((int)pk, (int)(base_l + 2u), 32);
          const uint32_t p3 = (uint32_t)__shfl((int)pk, (int)(base_l + 3u), 32);
          const uint32_t word = ((p0 >> shift) & 0xFFu) |
                                (((p1 >> shift) & 0xFFu) << 8) |
                                (((p2 >> shift) & 0xFFu) << 16) |
                                (((p3 >> shift) & 0xFFu) << 24);
          slot_u32[g * 32u + lane] = word;
        }
      } else {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          slot[lane + (uint32_t)m * 64u]       = e4m3_enc(fminf(448.0f, fmaxf(-448.0f, v[m]     / sc)));
          slot[lane + 32u + (uint32_t)m * 64u] = e4m3_enc(fminf(448.0f, fmaxf(-448.0f, v[8 + m] / sc)));
        }
      }
    }
  }
}

} // namespace


void kv_commit_batch_hip(KvDtype d, const float* kv, uint32_t nb, uint32_t b0, uint32_t n,
                         uint8_t* raw, uint32_t pos0, uint32_t ring, uint32_t width,
                         uint32_t n_rot, void* stream) {
  if (!n || !width) return;
  const dim3 g(n), b(width);
  hipStream_t st = (hipStream_t)stream;
  const uint32_t nope = width - n_rot;
  const uint64_t rb = kv_row_bytes(d, width, n_rot);
  switch (d) {
    case KvDtype::F32:
      hipLaunchKernelGGL((kv_commit_batch_kernel<0>), g, b, 0, st, kv, nb, b0, raw, rb, pos0,
                         ring, width, nope, KvNorm{}); break;
    case KvDtype::FP8:
      hipLaunchKernelGGL((kv_commit_batch_kernel<2>), g, b, 0, st, kv, nb, b0, raw, rb, pos0,
                         ring, width, nope, KvNorm{}); break;
    case KvDtype::MIXED:
      hipLaunchKernelGGL((kv_commit_batch_kernel<3>), g, b, 0, st, kv, nb, b0, raw, rb, pos0,
                         ring, width, nope, KvNorm{}); break;
    case KvDtype::FP8R:
      hipLaunchKernelGGL((kv_commit_batch_kernel<4>), g, b, 0, st, kv, nb, b0, raw, rb, pos0,
                         ring, width, nope, KvNorm{}); break;
  }
  AFF_HIP_CHECK(hipGetLastError());
}

bool kv_fuse_batch_norm_enabled() {
  return AFF_CACHED_ENV_BOOL(kv_fuse_batch_norm, []() {
    const char* v = std::getenv("AFF_FUSE_BATCH_KV_NORM");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }());
}

static inline bool kv_commit_fast_sum_enabled() {
  return AFF_CACHED_ENV_BOOL(kv_commit_fast_sum, []() {
    const char* const env = std::getenv("AFF_KV_COMMIT_FAST_SUM");
    return !(env && *env && std::strcmp(env, "0") == 0);
  }());
}

bool kv_norm_commit_batch_hip(KvDtype d, const float* latent, const float* nw, float eps,
                              uint32_t nb, uint32_t b0, uint32_t n, uint8_t* raw, uint32_t pos0,
                              uint32_t ring, uint32_t width, uint32_t n_rot, float freq_scale,
                              float theta_scale, float ext_factor, float lo, float hi,
                              void* stream) {
  // 256 threads must be 8 whole waves inside a block of `width` (<= 1024 for s_wmax[32]), the
  // rotated tail must be an even count inside the block, and Norm needs s_abs[width] + red[32].
  if (!n || !nb || width < 256u || width > 1024u || (width % 64u) || (n_rot % 2u) ||
      n_rot > width) {
    return false;
  }
  const size_t lds = ((size_t)width + 64u) * sizeof(float);
  const dim3 g(n), b(width);
  hipStream_t st = (hipStream_t)stream;
  const uint32_t nope = width - n_rot;
  const uint64_t rb = kv_row_bytes(d, width, n_rot);
  const KvNorm nrm{nw, eps, n_rot, pos0, freq_scale, theta_scale, ext_factor, lo, hi};
  const bool use_coal = AFF_CACHED_ENV_BOOL(kv_commit_coalesced, []() {
    const char* const coal_env = std::getenv("AFF_KV_COMMIT_COALESCED");
    return !(coal_env && *coal_env && std::strcmp(coal_env, "0") == 0);
  }());
  const bool use_fast = AFF_CACHED_ENV_BOOL(kv_commit_fast, []() {
    const char* const fast_env = std::getenv("AFF_KV_COMMIT_FAST");
    return !(fast_env && *fast_env && std::strcmp(fast_env, "0") == 0);
  }());
  if (use_coal && d == KvDtype::FP8R && width == 512u && n_rot == 64u && n >= 1u && nb > 1u) {
    if (use_fast) {
      if (kv_commit_fast_sum_enabled()) {
        hipLaunchKernelGGL((kv_norm_commit_fp8r_coalesced_kernel<true, true>), dim3((n + 15u) / 16u),
                           dim3(256), 0, st, latent, nb, b0, n, raw, rb, pos0, ring, nrm, nullptr);
      } else {
        hipLaunchKernelGGL((kv_norm_commit_fp8r_coalesced_kernel<true, false>), dim3((n + 15u) / 16u),
                           dim3(256), 0, st, latent, nb, b0, n, raw, rb, pos0, ring, nrm, nullptr);
      }
    } else {
      hipLaunchKernelGGL((kv_norm_commit_fp8r_coalesced_kernel<false, false>), dim3((n + 15u) / 16u),
                         dim3(256), 0, st, latent, nb, b0, n, raw, rb, pos0, ring, nrm, nullptr);
    }
    AFF_HIP_CHECK(hipGetLastError());
    return true;
  }
  switch (d) {
    case KvDtype::F32:
      hipLaunchKernelGGL((kv_commit_batch_kernel<0, true>), g, b, lds, st, latent, nb, b0, raw, rb,
                         pos0, ring, width, nope, nrm); break;
    case KvDtype::FP8:
      hipLaunchKernelGGL((kv_commit_batch_kernel<2, true>), g, b, lds, st, latent, nb, b0, raw, rb,
                         pos0, ring, width, nope, nrm); break;
    case KvDtype::MIXED:
      hipLaunchKernelGGL((kv_commit_batch_kernel<3, true>), g, b, lds, st, latent, nb, b0, raw, rb,
                         pos0, ring, width, nope, nrm); break;
    case KvDtype::FP8R:
      hipLaunchKernelGGL((kv_commit_batch_kernel<4, true>), g, b, lds, st, latent, nb, b0, raw, rb,
                         pos0, ring, width, nope, nrm); break;
  }
  AFF_HIP_CHECK(hipGetLastError());
  return true;
}

bool kv_norm_commit_batch_dynpos_hip(KvDtype d, const float* latent, const float* nw, float eps,
                                     uint32_t nb, uint32_t b0, uint32_t n, uint8_t* raw,
                                     const uint32_t* pos_dev, uint32_t ring, uint32_t width,
                                     uint32_t n_rot, float freq_scale, float theta_scale,
                                     float ext_factor, float lo, float hi, void* stream) {
  if (!n || !nb || !pos_dev || d != KvDtype::FP8R || width != 512u || n_rot != 64u || nb <= 1u) {
    return false;
  }
  const uint64_t rb = kv_row_bytes(d, width, n_rot);
  const KvNorm nrm{nw, eps, n_rot, 0u, freq_scale, theta_scale, ext_factor, lo, hi};
  const bool use_fast = AFF_CACHED_ENV_BOOL(kv_commit_fast, []() {
    const char* const fast_env = std::getenv("AFF_KV_COMMIT_FAST");
    return !(fast_env && *fast_env && std::strcmp(fast_env, "0") == 0);
  }());
  hipStream_t st = (hipStream_t)stream;
  if (use_fast) {
    if (kv_commit_fast_sum_enabled()) {
      hipLaunchKernelGGL((kv_norm_commit_fp8r_coalesced_kernel<true, true>), dim3((n + 15u) / 16u),
                         dim3(256), 0, st, latent, nb, b0, n, raw, rb, 0u, ring, nrm, pos_dev);
    } else {
      hipLaunchKernelGGL((kv_norm_commit_fp8r_coalesced_kernel<true, false>), dim3((n + 15u) / 16u),
                         dim3(256), 0, st, latent, nb, b0, n, raw, rb, 0u, ring, nrm, pos_dev);
    }
  } else {
    hipLaunchKernelGGL((kv_norm_commit_fp8r_coalesced_kernel<false, false>), dim3((n + 15u) / 16u),
                       dim3(256), 0, st, latent, nb, b0, n, raw, rb, 0u, ring, nrm, pos_dev);
  }
  AFF_HIP_CHECK(hipGetLastError());
  return true;
}

// The same commit with the learned norm and the RoPE tail folded in front of it, for the ONE-token
// decode shape. Returns false having launched nothing when the shape is not the one the prologue
// assumes, and the caller must then run rms_norm_rope_kernel itself.
bool kv_norm_commit_hip(KvDtype d, const float* latent, const float* nw, float eps, uint8_t* raw,
                        uint32_t pos, uint32_t ring, uint32_t width, uint32_t n_rot,
                        float freq_scale, float theta_scale, float ext_factor, float lo, float hi,
                        void* stream) {
  return kv_norm_commit_batch_hip(d, latent, nw, eps, 1u, 0u, 1u, raw, pos, ring, width, n_rot,
                                  freq_scale, theta_scale, ext_factor, lo, hi, stream);
}

void mqa_attend_hip(KvDtype dt, const float* q, const void* raw, const void* comp,
                    const uint8_t* allowed, const float* sinks, float* out, uint32_t n_head,
                    uint32_t raw0, uint32_t n_raw, uint32_t ring, uint32_t n_comp, uint32_t width,
                    uint32_t n_rot, float scale, void* stream) {
  const uint32_t n_keys = n_raw + n_comp;
  if (!n_head || !n_keys) return;
  require_width(width, "mqa_attend_hip");
  // ONE head a block here, unlike the batched path. Grouping heads trades grid width for K/V reuse,
  // and at a single token the grid IS the parallelism: grouping makes this kernel twice as slow
  // while making the batched one more than twice as fast. The reuse is worth nothing when there is
  // only one token's window to reuse and most of the card is left idle to get it.
  const uint32_t nhb = 1;
  const size_t base_lds = ((((size_t)nhb * n_keys + nhb) + 3u) & ~size_t(3)) * sizeof(float);
  const size_t q_lds = (size_t)nhb * width * sizeof(float);
  const bool use_sq = (base_lds + q_lds) <= (48u * 1024u);
  const size_t lds = use_sq ? (base_lds + q_lds) : ((size_t)nhb * n_keys + nhb) * sizeof(float);
  const dim3 g((n_head + nhb - 1) / nhb), b(kAttnThreads);
  hipStream_t st = (hipStream_t)stream;
  const uint32_t sd = (uint32_t)kv_row_bytes(dt, width, n_rot);
  const uint32_t nope = width - n_rot;
  const bool has_allowed = (allowed != nullptr);
  const bool draft_mask_skip = has_allowed && draft_skip_masked_enabled();
  const bool lookahead = attn_lookahead_enabled();
#define AFF_ATT_S_LA(DTV, LA)                                                                      \
  do {                                                                                             \
    if (!has_allowed) {                                                                            \
      hipLaunchKernelGGL((mqa_attend_kernel<DTV, false, LA, false>), g, b, lds, st, q, raw, comp,  \
                         allowed, sinks, out, raw0, n_raw, ring, n_comp, width, nope, sd, scale,   \
                         n_head, nhb, use_sq);                                                     \
    } else if (draft_mask_skip) {                                                                  \
      hipLaunchKernelGGL((mqa_attend_kernel<DTV, true, LA, true>), g, b, lds, st, q, raw, comp,    \
                         allowed, sinks, out, raw0, n_raw, ring, n_comp, width, nope, sd, scale,   \
                         n_head, nhb, use_sq);                                                     \
    } else {                                                                                       \
      hipLaunchKernelGGL((mqa_attend_kernel<DTV, false, LA, true>), g, b, lds, st, q, raw, comp,   \
                         allowed, sinks, out, raw0, n_raw, ring, n_comp, width, nope, sd, scale,   \
                         n_head, nhb, use_sq);                                                     \
    }                                                                                              \
  } while (0)
#define AFF_ATT_S(DTV)                                                                             \
  do {                                                                                             \
    if (lookahead) AFF_ATT_S_LA(DTV, true);                                                        \
    else AFF_ATT_S_LA(DTV, false);                                                                 \
  } while (0)
  switch (dt) {
    case KvDtype::F32:   AFF_ATT_S(0); break;
    case KvDtype::FP8:   AFF_ATT_S(2); break;
    case KvDtype::MIXED: AFF_ATT_S(3); break;
    case KvDtype::FP8R:  AFF_ATT_S(4); break;
  }
#undef AFF_ATT_S
#undef AFF_ATT_S_LA
  AFF_HIP_CHECK(hipGetLastError());
}

void mqa_attend_batch_hip(KvDtype dt, const void* q, const void* raw, const void* comp,
                          const uint8_t* allowed, const uint32_t* n_comp_v, const float* sinks,
                          float* out, uint32_t b0, uint32_t n, uint32_t /*nb*/, uint32_t pos0,
                          uint32_t sliding, uint32_t ring, uint32_t n_comp_max, uint32_t max_comp,
                          uint32_t n_head, uint32_t width, uint32_t n_rot, float scale,
                          void* stream, bool q_bf16, uint32_t flat_n, uint32_t flat_raw0,
                          uint32_t raw_floor) {
  if (!n_head || !n) return;
  require_width(width, "mqa_attend_batch_hip");
  // Sized for the WORST token in the sub-batch. Every block allocates the same LDS, so this is the
  // batch max of n_raw + n_comp, not each token's own; a block simply leaves the tail unused.
  const uint32_t last = pos0 + n - 1;
  const uint32_t last_avail = (last >= raw_floor) ? (last - raw_floor + 1u) : 0u;
  const uint32_t n_raw_max = flat_n ? flat_n : ((last_avail < sliding) ? last_avail : sliding);
  // Batched: n tokens already give the grid its width, so spend head-grouping on K/V reuse.
  // For narrow flat_n (DSpark draft_attend, n=5), smaller nhb boosts CU occupancy on 64-CU GPUs.
  const uint32_t draft_nhb = AFF_CACHED_ENV_U32(draft_attn_nhb, []() -> uint32_t {
    const char* v = std::getenv("AFF_DRAFT_ATTN_NHB");
    if (!v || !*v) return 2u;
    const uint32_t val = (uint32_t)std::strtoul(v, nullptr, 10);
    if (val == 1u || val == 2u || val == 4u || val == 8u) return val;
    return 2u;
  }());
  const uint32_t nhb =
      (flat_n != 0u && n <= 8u && n_head >= 16u) ? std::min<uint32_t>(draft_nhb, kHeadsPerBlk)
                                                 : kHeadsPerBlk;
  const size_t n_keys_max = (size_t)n_raw_max + n_comp_max;
  const size_t base_lds = ((((size_t)nhb * n_keys_max + nhb) + 3u) & ~size_t(3)) * sizeof(float);
  const size_t q_lds = (size_t)nhb * width * sizeof(float);
  const bool use_sq = (base_lds + q_lds) <= (48u * 1024u);
  const size_t lds = use_sq ? (base_lds + q_lds) : ((size_t)nhb * n_keys_max + nhb) * sizeof(float);
  hipStream_t st = (hipStream_t)stream;
  const uint32_t sd = (uint32_t)kv_row_bytes(dt, width, n_rot);
  const uint32_t nope = width - n_rot;
  const bool has_allowed = (allowed != nullptr);
  const bool draft_mask_skip = has_allowed && draft_skip_masked_enabled();
  const bool lookahead = attn_lookahead_enabled();
  // Hardware gridDim.y max is 65535 on RDNA. Chunking n into slices <= 65535 guards against
  // hardware overflow for long prefill (>65535 rows up to 262144 context).
  constexpr uint32_t kMaxGridY = 65535;
  for (uint32_t t_off = 0; t_off < n; t_off += kMaxGridY) {
    const uint32_t chunk_n = std::min(n - t_off, kMaxGridY);
    const dim3 g((n_head + nhb - 1) / nhb, chunk_n), b(kAttnThreads);
    const uint32_t b0_chunk = b0 + t_off;
    const uint32_t pos0_chunk = pos0 + t_off;
    const uint32_t* n_comp_v_chunk = n_comp_v ? (n_comp_v + t_off) : nullptr;
    const uint8_t* allowed_chunk = allowed ? (allowed + (size_t)t_off * max_comp) : nullptr;
#define AFF_ATTB_LA(DTV, QBV, LA)                                                                  \
    do {                                                                                           \
      if (!has_allowed) {                                                                          \
        hipLaunchKernelGGL((mqa_attend_batch_kernel<DTV, QBV, false, LA, false>), g, b, lds, st,   \
                           q, raw, comp, allowed_chunk, n_comp_v_chunk, sinks, out, b0_chunk,      \
                           pos0_chunk, sliding, ring, max_comp, n_head, width, nope, sd, scale,    \
                           nhb, flat_n, flat_raw0, raw_floor, use_sq);                             \
      } else if (draft_mask_skip) {                                                                \
        hipLaunchKernelGGL((mqa_attend_batch_kernel<DTV, QBV, true, LA, true>), g, b, lds, st, q,  \
                           raw, comp, allowed_chunk, n_comp_v_chunk, sinks, out, b0_chunk,         \
                           pos0_chunk, sliding, ring, max_comp, n_head, width, nope, sd, scale,    \
                           nhb, flat_n, flat_raw0, raw_floor, use_sq);                             \
      } else {                                                                                     \
        hipLaunchKernelGGL((mqa_attend_batch_kernel<DTV, QBV, false, LA, true>), g, b, lds, st, q, \
                           raw, comp, allowed_chunk, n_comp_v_chunk, sinks, out, b0_chunk,         \
                           pos0_chunk, sliding, ring, max_comp, n_head, width, nope, sd, scale,    \
                           nhb, flat_n, flat_raw0, raw_floor, use_sq);                             \
      }                                                                                            \
    } while (0)
#define AFF_ATTB(DTV, QBV)                                                                         \
    do {                                                                                           \
      if (lookahead) AFF_ATTB_LA(DTV, QBV, true);                                                  \
      else AFF_ATTB_LA(DTV, QBV, false);                                                           \
    } while (0)
#define AFF_ATTQ(DTV) do { if (q_bf16) AFF_ATTB(DTV, true); else AFF_ATTB(DTV, false); } while (0)
    switch (dt) {
      case KvDtype::F32:   AFF_ATTQ(0); break;
      case KvDtype::FP8:   AFF_ATTQ(2); break;
      case KvDtype::MIXED: AFF_ATTQ(3); break;
      case KvDtype::FP8R:  AFF_ATTQ(4); break;
    }
#undef AFF_ATTQ
#undef AFF_ATTB
#undef AFF_ATTB_LA
  }
  AFF_HIP_CHECK(hipGetLastError());
}

} // namespace aff
