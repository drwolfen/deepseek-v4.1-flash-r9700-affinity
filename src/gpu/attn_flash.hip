// Flash-style fp8 WMMA attention. See attn_flash.h for the cache format and why the row scale is
// per row and not per 64 dims.
//
// ---- why neither operand needs an LDS tile -----------------------------------------------------
//
// Both WMMA operands want the REDUCTION index contiguous (`wmma.h`, "A is free, B is not"). The two
// halves of attention reduce over different axes, so they want the KV tile in opposite layouts:
//
//   S^T = K . Q^T   reduces over dim   -> K wants dim contiguous  == the cache's own layout
//   O   = P . V     reduces over key   -> V wants key contiguous  == the transpose of it
//
// One tile cannot be both, and at 512 dims a 64-key tile is 32 KB, so holding both layouts in LDS is
// impossible. Every flash implementation pays for this somewhere: a pre-transposed V in memory, an
// LDS round trip, or a hardware transpose.
//
// RDNA4 has the hardware transpose — `global_load_tr_b64`, 8-bit, column-major, wave32 — and
// a measured probe pinned the lane mapping AMD does not document. The crossbar is
//
//     out[l][j] = in[ 16*(l>>4) + 4*((l>>3)&1) + (j&3) + 8*(j>>2) ][ l & 7 ]
//
// which is a fixed lane permutation and therefore invertible. Feeding each lane the address
//
//     addr(L) = (8*b4 + 4*b3 + 2*b1 + b0) * ldb + 8*b2        (b4..b0 = bits of L)
//
// makes the instruction deliver exactly the fragment `wmma.h` describes — verified byte for byte
// against `load_b_fp8` at strides 16, 64, 520 and 528. So there is NO K relabelling to do and no
// cross-lane fixup: A keeps this header's labelling and B comes back in it.
//
// The consequence is the shape of this kernel: LDS holds Q, P and the softmax state and nothing
// else, ~21 KB, independent of context length. K comes from global as a plain 128-bit load, V from
// global as a transpose load, both 8 bytes a lane.
//
// `global_load_tr_b64` REQUIRES EXEC TO BE ALL ONES (§11.6.2 — "otherwise the operation is
// undefined"). The PV loop is therefore unconditional: out-of-range keys are given a valid row
// pointer and a zero weight rather than being branched around.

#include "gpu/attn_flash.h"
#include "gpu/hip_common.h"
#include "gpu/device_math.h"
#include "gpu/wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace aff {
namespace {

constexpr uint32_t kW = kFlashWidth;         // 512
constexpr uint32_t kRowB = kFlashRowBytes;   // 528

__device__ __forceinline__ float flash_rcpf(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  return __builtin_amdgcn_rcpf(x);
#else
  return 1.0f / x;
#endif
}

// FOUR waves. LDS caps occupancy, so eight waves a block would buy one more wave a SIMD — and that
// does not pay: the key tile has to grow with the wave count (QK gives one 16-key M-tile to each
// wave, so kKT = 16 * kWaves), which halves the output dims a wave owns, and the dims a wave owns
// are exactly what lets ONE transposed V fragment feed many accumulators. Occupancy is not the
// binding constraint here; operand reuse is.
constexpr uint32_t kWaves = 4;
constexpr uint32_t kThreads = kWaves * 32;   // 128
constexpr uint32_t kKT = 16u * kWaves;       // 64 keys a tile
constexpr uint32_t kDW = kW / kWaves;        // 128 output dims a wave
constexpr uint32_t kOT = kDW / 16u;          // 8 accumulator tiles a wave a head tile

// Prologue split: 16 heads a pass, so the threads a head and the dims each of them owns both follow
// from the block size rather than being written out.
constexpr uint32_t kQTh = kThreads / 16u;    // threads a head
constexpr uint32_t kQD = kW / kQTh;          // dims a thread
constexpr uint32_t kQV = kQD / 4u;           // float4s a thread

// LDS row strides. A bare 512 puts every lane on bank 0 — a 16-way conflict.
//   Q: 528 is 132 dwords, so lane c starts at bank 4c and its four dwords cover four consecutive
//      banks; the wave's 512 bytes hit every bank exactly four times, which is the 128 B/cycle
//      bandwidth floor for a 128-bit read. It is also 16-byte aligned, which the paired load needs.
//   P: kKT alone would be 16 dwords -> banks 0/16 only; +8 fixes it, see the constant.
constexpr uint32_t kQLd = kW + 16;           // 528
constexpr uint32_t kPLd = kKT + 8;           // 72 = 18 dwords, and 18c mod 32 is a bijection

constexpr float kNeg = -3.0e38f;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float flash_exp2f(float x) {
#if defined(__gfx1201__) && __has_builtin(__builtin_amdgcn_exp2f)
  return __builtin_amdgcn_exp2f(x);
#else
  return exp2f(x);
#endif
}

typedef wmma::i2v __attribute__((address_space(1))) * i2v_gp;

// A pointer that has been through LDS is generic, and generic loads compile to flat_, which has no
// SGPR-base form and waits on the LDS counter as well as the memory one. s_ptr holds key rows —
// device memory, always — so say so. Empty on the host pass, where address spaces do not exist and
// uint4 is a class the qualifier cannot bind to.
// uint4 is a class, and dereferencing a qualified pointer to one casts straight back to generic to
// copy-construct — the load stays flat_. A native vector is a plain load and keeps the space.
#ifdef __HIP_DEVICE_COMPILE__
#define AFF_GLOBAL __attribute__((address_space(1)))
#else
#define AFF_GLOBAL
#endif
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// The inverted transpose-load addressing, from the crossbar mapping above.
__device__ __forceinline__ uint32_t tr_row(uint32_t l) {
  return ((l >> 4) << 3) | (((l >> 3) & 1u) << 2) | (l & 3u);
}
__device__ __forceinline__ uint32_t tr_col(uint32_t l) { return ((l >> 2) & 1u) * 8u; }

template <bool NT_KV = false>
__device__ __forceinline__ wmma::i2v load_b_tr(const uint8_t* p) {
#ifdef __HIP_DEVICE_COMPILE__
  // Note: raw `asm("global_load_tr_b64 ... th:TH_LOAD_NT")` is not tracked by LLVM's
  // SIInsertWaitcnts pass on gfx1201, so the compiler omits `s_wait_loadcnt` before `v_wmma`.
  // Always use the compiler builtin for V; `NT_KV` still applies NT hints to K and row scales.
  (void)NT_KV;
  return __builtin_amdgcn_global_load_tr_b64_v2i32((i2v_gp)p);
#else
  (void)NT_KV;
  wmma::i2v z;
  z[0] = z[1] = 0;
  return z;
#endif
}

// v_cvt_pk_fp8_f32 emits NaN, not a saturated 448, for out-of-range input — and `max(x, NaN)`
// returns x, so an unclamped conversion reports zero error while poisoning the result. Clamp.
__device__ __forceinline__ float clamp448(float x) { return fminf(448.0f, fmaxf(-448.0f, x)); }

__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) {
  uint32_t p = 0;
  p = __builtin_amdgcn_cvt_pk_fp8_f32(clamp448(a), clamp448(b), p, false);
  p = __builtin_amdgcn_cvt_pk_fp8_f32(clamp448(c), clamp448(d), p, true);
  return p;
}

// One block: NT * 16 query heads of ONE token, a contiguous RUN of keys.
// grid = (tokens, n_head / (NT*16), key slices).
//
//   wave w owns key sub-tile [16w, 16w+16) for the scores, and output dims [kDW*w, kDW*w+kDW) for
//   the weighted sum. The first split makes the per-head softmax a wave reduction (lane c and c+16
//   both hold head c); the second keeps the O accumulator to NT*kOT tiles a lane.
//
// gridDim.z slices the KEYS. At gridDim.z == 1 the kernel is exactly what it was — same loop
// bounds, same write, bit-identical — and that is the prefill path, which already has 1536 blocks.
// Above 1 each block walks tiles [lo, hi) of its own, seeds the softmax cold (the sink belongs to
// slice 0 alone, since it must be counted once), and writes its UNNORMALISED numerator O*S_last
// plus its (m, l) to the arena for `flash_combine_kernel` to merge. The slices are disjoint, so the
// bytes read are the same as one block would have read.
//
// NT is the arithmetic-intensity knob and the only one that matters at this point. A block reads the
// key tile twice — once as K, once as V — no matter how many heads it serves, so intensity scales
// with NT. At NT=1 both throughput and byte rate are flat across every context, which is a bandwidth
// ceiling and not a latency one: the fix is to spend more matrix ops per byte fetched, not to fetch
// faster. NT=2 also lets one K fragment feed two head tiles and one V fragment feed two
// accumulators, so the operand-load count per mma falls from 1.0 to 0.75 (QK) and 1.125 to 0.625
// (PV) as a side effect.
template <uint32_t NT, bool HAS_SINK, bool HAS_MASK, bool RESOLVE_4W = true, bool NT_KV = false,
          bool EXP2 = false, bool KLATE = false, int MIN_W = 1, int MAX_W = 16>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(MIN_W, MAX_W)))
#endif
__global__ __launch_bounds__(kThreads) void flash_kernel(
    const void* __restrict__ qp, const uint8_t* __restrict__ raw, const uint8_t* __restrict__ comp,
    const uint8_t* __restrict__ allowed, const uint32_t* __restrict__ n_comp_v, uint32_t n_comp1,
    const float* __restrict__ sinks, float* __restrict__ out, uint32_t b0, uint32_t pos0,
    uint32_t sliding, uint32_t ring, uint32_t max_comp, uint32_t n_head, float scale,
    int q_bf16, float* __restrict__ part_o, float* __restrict__ part_ml, uint32_t part_tok,
    const uint32_t* __restrict__ adm, uint32_t adm_stride, uint32_t raw_floor,
    const float* __restrict__ q_scales, uint32_t flat_win = 0u, uint32_t flat_raw0 = 0u,
    int skip_masked = 0, const uint32_t* __restrict__ dyn_draft = nullptr) {

  constexpr uint32_t NH = NT * 16u;                   // query heads a block
  constexpr bool kLate = KLATE && RESOLVE_4W;

  __shared__ __align__(16) uint8_t s_q[NH * kQLd];   // Q, E4M3, head-major
  __shared__ __align__(16) uint8_t s_p[NH * kPLd];   // P, E4M3, head-major, key contiguous
  __shared__ const uint8_t* s_ptr[kKT];              // this tile's key rows, ring/comp resolved
  __shared__ float s_rs[kKT];                        // their row scales; 0 marks absent or masked
  __shared__ float s_qs[NH];                         // Q dequant scale a head
  __shared__ float s_m[NH], s_l[NH];               // running max and denominator
  __shared__ float s_red[kWaves * NH];               // cross-wave max/sum scratch
  float* const s_ps = s_red;
  __shared__ float s_af[NH];
  __shared__ float s_scur, s_sprev;
  __shared__ int s_skip;
  __shared__ float s_wmx[kWaves];

  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t c = lane & 15u, hlf = lane >> 4;    // fragment column, lane half
  const uint32_t h0 = blockIdx.y * NH;
  const uint32_t tk = blockIdx.x;
  const uint32_t eff_pos0 = dyn_draft ? dyn_draft[0] : pos0;
  const uint32_t eff_flat_win = dyn_draft ? dyn_draft[1] : flat_win;
  const uint32_t eff_flat_raw0 = dyn_draft ? dyn_draft[2] : flat_raw0;
  const uint32_t pos = eff_pos0 + tk;
  const uint32_t raw_avail = (pos >= raw_floor) ? (pos - raw_floor + 1u) : 0u;
  const uint32_t n_raw =
      eff_flat_win ? eff_flat_win : ((raw_avail < sliding) ? raw_avail : sliding);
  const uint32_t raw0 = eff_flat_win ? eff_flat_raw0 : ((pos + 1u - n_raw) % ring);
  const uint32_t n_comp = eff_flat_win ? 0u : (n_comp_v ? n_comp_v[tk] : n_comp1);
  const uint32_t n_keys = n_raw + n_comp;
  const size_t qoff = (size_t)(b0 + tk) * n_head * kW + (size_t)h0 * kW;

  // ---- this block's key run. Slice boundaries are multiples of the tile so every tile but the
  // very last is full and the resolve loop below needs no extra case. Tokens in the same launch
  // legitimately hold different key counts (n_comp_v), so the cut is computed per block from ITS
  // own n_keys rather than passed in — a token short enough to fit in fewer slices simply leaves
  // the tail ones empty, and an empty slice reports m = -inf, l = 0 and merges as nothing.
  const uint32_t nsp = gridDim.z, sp = blockIdx.z;
  uint32_t kt_lo = 0u, kt_hi = n_keys;
  if (nsp > 1u) {
    const uint32_t tiles = (n_keys + kKT - 1u) / kKT;
    const uint32_t tps = (tiles + nsp - 1u) / nsp;
    const uint32_t lo = sp * tps * kKT, hi = lo + tps * kKT;
    kt_lo = lo < n_keys ? lo : n_keys;
    kt_hi = hi < n_keys ? hi : n_keys;
  }
  // The sink SEEDS the softmax, so exactly one slice may hold it or the denominator gains a term
  // per block.
  const bool sink0 = HAS_SINK && sp == 0u;

  // ---- Q -> E4M3, one scale a head. 8 threads a head, 64 dims each, 16 heads a pass.
  //
  // The 64 floats are HELD, not re-read: reading twice costs a second full pass over Q, and the
  // prologue and epilogue together are a large share of a short-context call. The 16 float4s are
  // live only here, before the O accumulator exists, so they cost nothing at the kernel's register
  // peak. Passing over 16 heads at a time rather than NH at once is what keeps that true for NT > 1.
#pragma unroll
  for (uint32_t sb = 0; sb < NT; ++sb) {
    const uint32_t hh = sb * 16u + tid / kQTh, seg = (tid % kQTh) * kQD;
    const size_t qo = qoff + (size_t)hh * kW + seg;
    if (q_scales) {
      const uint8_t* src8 = (const uint8_t*)qp + qo;
      uint8_t* dst = s_q + hh * kQLd + seg;
#pragma unroll
      for (uint32_t i = 0; i < kQD / 16u; ++i)
        *(uint4*)(dst + i * 16u) = *(const uint4*)(src8 + i * 16u);
      if (tid < 16u) {
        const uint32_t hd = sb * 16u + tid;
        s_qs[hd] = q_scales[(size_t)(b0 + tk) * n_head + (h0 + hd)];
        s_m[hd] = sink0 ? (EXP2 ? sinks[h0 + hd] * kLog2e : sinks[h0 + hd]) : kNeg;
        s_l[hd] = sink0 ? 1.0f : 0.0f;
      }
      continue;
    }
    float4 v[kQV];
    float a = 0.0f;
    // q_bf16 is uniform across the launch. Q is 8.4 MB a launch at prefill's shape and this
    // prologue is a full pass over it, so halving the element halves the pass; nothing downstream
    // notices, because the very next thing that happens to these values is E4M3.
    if (q_bf16) {
      const uint16_t* src = (const uint16_t*)qp + qo;
#pragma unroll
      for (uint32_t i = 0; i < kQV; ++i) {
        const ushort4 h = *(const ushort4*)(src + i * 4);
        v[i] = make_float4(wmma::bf16_to_f32(h.x), wmma::bf16_to_f32(h.y),
                           wmma::bf16_to_f32(h.z), wmma::bf16_to_f32(h.w));
        a = fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fmaxf(fabsf(v[i].z), fabsf(v[i].w)), a));
      }
    } else {
      const float* src = (const float*)qp + qo;
#pragma unroll
      for (uint32_t i = 0; i < kQV; ++i) {
        v[i] = *(const float4*)(src + i * 4);
        a = fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fmaxf(fabsf(v[i].z), fabsf(v[i].w)), a));
      }
    }
    a = fmaxf(a, dpp_xor_lane<4u>(a));
    a = fmaxf(a, dpp_xor_lane<2u>(a));
    a = fmaxf(a, dpp_xor_lane<1u>(a));
    if ((tid & 7u) == 0u) {
      const uint32_t hd = sb * 16u + (tid >> 3);
      s_qs[hd] = (a > 0.0f) ? a * (1.0f / 448.0f) : 1.0f;
      s_m[hd] = sink0 ? (EXP2 ? sinks[h0 + hd] * kLog2e : sinks[h0 + hd]) : kNeg;
      // The sink contributes no value vector: the denominator starts at exp(sink - sink) = 1 and
      // the numerator at zero.
      s_l[hd] = sink0 ? 1.0f : 0.0f;
    }
    lds_barrier();
    const float inv = 1.0f / s_qs[hh];
    uint8_t* dst = s_q + hh * kQLd + seg;
#pragma unroll
    for (uint32_t i = 0; i < kQV; ++i)
      *(uint32_t*)(dst + i * 4) = pack4(v[i].x * inv, v[i].y * inv, v[i].z * inv, v[i].w * inv);
  }
  if (tid == 0) s_sprev = 1.0f;
  lds_barrier();

  wmma::f8v o[NT][kOT];
#pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt)
#pragma unroll
    for (uint32_t n = 0; n < kOT; ++n) o[nt][n] = wmma::acc_zero();

  const uint32_t kr = tr_row(lane), co = tr_col(lane);
  auto resolve_4w_regs = [&](uint32_t kbase, const uint8_t*& p_out, float& r_out,
                             float& wmx_out) __attribute__((always_inline)) {
    float r = 0.0f;
    const uint8_t* p = raw;                          // valid fallback: absent keys get weight 0
    if (lane < 16u) {
      const uint32_t k = kbase + wave * 16u + lane;
      if (k < kt_hi) {
        if (k < n_raw) {
          uint32_t sl = raw0 + k;
          if (sl >= ring) sl -= ring;
          p = raw + (size_t)sl * kRowB;
          r = aff::load_nt<NT_KV>((const AFF_GLOBAL float*)(p + kW));
        } else {
          const bool allow_k = !HAS_MASK || allowed[(size_t)tk * max_comp + (k - n_raw)] != 0u;
          if (allow_k) {
            const uint32_t cr = adm ? adm[(size_t)tk * adm_stride + (k - n_raw)] : (k - n_raw);
            p = comp + (size_t)cr * kRowB;
            r = aff::load_nt<NT_KV>((const AFF_GLOBAL float*)(p + kW));
          }
        }
      }
    }
    p_out = p;
    r_out = r;
    float wmx = (lane < 16u) ? r : 0.0f;
    wmx = fmaxf(wmx, dpp_xor_lane<8u>(wmx));
    wmx = fmaxf(wmx, dpp_xor_lane<4u>(wmx));
    wmx = fmaxf(wmx, dpp_xor_lane<2u>(wmx));
    wmx = fmaxf(wmx, dpp_xor_lane<1u>(wmx));
    wmx_out = wmx;
  };

  const uint8_t* late_p = raw;
  float late_r = 0.0f;
  if constexpr (kLate) {
    float unused_wmx = 0.0f;
    if (kt_lo < kt_hi) resolve_4w_regs(kt_lo, late_p, late_r, unused_wmx);
  }

  for (uint32_t kt0 = kt_lo; kt0 < kt_hi; kt0 += kKT) {
    const uint8_t* kp = nullptr;
    if constexpr (kLate) {
      float wmx = (lane < 16u) ? late_r : 0.0f;
      wmx = fmaxf(wmx, dpp_xor_lane<8u>(wmx));
      wmx = fmaxf(wmx, dpp_xor_lane<4u>(wmx));
      wmx = fmaxf(wmx, dpp_xor_lane<2u>(wmx));
      wmx = fmaxf(wmx, dpp_xor_lane<1u>(wmx));
      if (lane == 0u) s_wmx[wave] = wmx;
      if constexpr (HAS_MASK) {
        if (skip_masked) {
          lds_barrier();
          const float tile_mx = fmaxf(fmaxf(s_wmx[0], s_wmx[1]), fmaxf(s_wmx[2], s_wmx[3]));
          if (tile_mx <= 0.0f) {
            const uint32_t kt_next = kt0 + kKT;
            float unused_wmx = 0.0f;
            if (kt_next < kt_hi) resolve_4w_regs(kt_next, late_p, late_r, unused_wmx);
            lds_barrier();
            continue;
          }
        }
      }
      if (lane < 16u) {
        const uint32_t i = wave * 16u + lane;
        s_ptr[i] = late_p;
        s_rs[i] = late_r;
      }
      const uint64_t pu = (uint64_t)(uintptr_t)late_p;
      const uint32_t plo = dpp_xor_lane<16u>((uint32_t)pu);
      const uint32_t phi = dpp_xor_lane<16u>((uint32_t)(pu >> 32));
      const uint8_t* kp_base =
          hlf ? (const uint8_t*)(uintptr_t)(((uint64_t)phi << 32) | plo) : late_p;
      kp = kp_base + hlf * 16u;
    } else {
      // ---- resolve the tile's rows: 4 waves x 16 keys (RESOLVE_4W) or wave 0 alone.
      if constexpr (RESOLVE_4W) {
        const uint8_t* p = raw;
        float r = 0.0f, wmx = 0.0f;
        resolve_4w_regs(kt0, p, r, wmx);
        if (lane < 16u) {
          const uint32_t i = wave * 16u + lane;
          s_ptr[i] = p;
          s_rs[i] = r;
        }
        if (lane == 0u) s_wmx[wave] = wmx;
      } else if (wave == 0) {
        float rs[kKT / 32u];
#pragma unroll
        for (uint32_t u = 0; u < kKT / 32u; ++u) {
          const uint32_t i = lane + u * 32u;
          const uint32_t k = kt0 + i;
          const uint8_t* p = raw;                    // valid fallback: absent keys get weight 0
          float r = 0.0f;
          if (k < kt_hi) {
            if (k < n_raw) {
              uint32_t sl = raw0 + k;
              if (sl >= ring) sl -= ring;
              p = raw + (size_t)sl * kRowB;
              r = aff::load_nt<NT_KV>((const AFF_GLOBAL float*)(p + kW));
            } else {
              const bool allow_k = !HAS_MASK || allowed[(size_t)tk * max_comp + (k - n_raw)] != 0u;
              if (allow_k) {
                const uint32_t cr = adm ? adm[(size_t)tk * adm_stride + (k - n_raw)] : (k - n_raw);
                p = comp + (size_t)cr * kRowB;
                r = aff::load_nt<NT_KV>((const AFF_GLOBAL float*)(p + kW));
              }
            }
          }
          s_ptr[i] = p;
          s_rs[i] = r;
          rs[u] = r;
        }
        float mx = rs[0];
#pragma unroll
        for (uint32_t u = 1; u < kKT / 32u; ++u) mx = fmaxf(mx, rs[u]);
        mx = wave_reduce_max_dpp(mx);
        if (lane == 0) {
          s_wmx[0] = mx;
          s_scur = (mx > 0.0f) ? mx : s_sprev;
        }
      }
      lds_barrier();
      if constexpr (HAS_MASK) {
        if (skip_masked) {
          const float tile_mx = RESOLVE_4W
              ? fmaxf(fmaxf(s_wmx[0], s_wmx[1]), fmaxf(s_wmx[2], s_wmx[3]))
              : s_wmx[0];
          if (tile_mx <= 0.0f) {
            lds_barrier();
            continue;
          }
        }
      }
      if constexpr (RESOLVE_4W) {
        if (tid == 0u) {
          const float tile_mx = fmaxf(fmaxf(s_wmx[0], s_wmx[1]), fmaxf(s_wmx[2], s_wmx[3]));
          s_scur = (tile_mx > 0.0f) ? tile_mx : s_sprev;
        }
      }
      kp = s_ptr[16u * wave + c] + hlf * 16u;
    }

    // ---- S^T = K . Q^T over all 512 dims. A is K (dim contiguous, plain load), B is Q from LDS.
    wmma::f8v acc[NT];
#pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) acc[nt] = wmma::acc_zero();
#pragma unroll 2
    for (uint32_t d = 0; d < kW; d += 32) {
      const uint4 k4 = aff::load_uint4_nt<NT_KV>((const AFF_GLOBAL void*)(kp + d));
      const u32x4 kk = {k4.x, k4.y, k4.z, k4.w};
      wmma::i2v a0, a1;
      a0[0] = (int)kk.x; a0[1] = (int)kk.y; a1[0] = (int)kk.z; a1[1] = (int)kk.w;
#pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint4 qq = *(const uint4*)(s_q + (size_t)(nt * 16u + c) * kQLd + hlf * 16u + d);
        wmma::i2v b0, b1;
        b0[0] = (int)qq.x; b0[1] = (int)qq.y; b1[0] = (int)qq.z; b1[1] = (int)qq.w;
        acc[nt] = wmma::mma_fp8(a0, b0, acc[nt]);
        acc[nt] = wmma::mma_fp8(a1, b1, acc[nt]);
      }
    }

    // ---- online softmax.
    float rw[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) rw[j] = s_rs[16u * wave + hlf * 8u + (uint32_t)j];

    float mnew[NT], alpha[NT];
    const float qscale = EXP2 ? (scale * kLog2e) : scale;
#pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const float qs = s_qs[nt * 16u + c] * qscale;
      float mt = kNeg;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[nt][j] = (rw[j] > 0.0f) ? acc[nt][j] * rw[j] * qs : kNeg;
        mt = fmaxf(mt, acc[nt][j]);
      }
      mt = fmaxf(mt, dpp_xor_lane<16u>(mt));
      if (lane < 16) s_red[wave * NH + nt * 16u + c] = mt;
    }
    lds_barrier();
    if constexpr (kLate) {
      if (tid == 0u) {
        const float tile_mx = fmaxf(fmaxf(s_wmx[0], s_wmx[1]), fmaxf(s_wmx[2], s_wmx[3]));
        s_scur = (tile_mx > 0.0f) ? tile_mx : s_sprev;
      }
    }
#pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t hd = nt * 16u + c;
      float mtile = s_red[hd];
#pragma unroll
      for (uint32_t w = 1; w < kWaves; ++w) mtile = fmaxf(mtile, s_red[w * NH + hd]);
      const float mold = s_m[hd];
      mnew[nt] = fmaxf(mold, mtile);
      alpha[nt] = (mold <= kNeg) ? 0.0f
                                 : (EXP2 ? flash_exp2f(mold - mnew[nt]) : __expf(mold - mnew[nt]));
      float psum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float e = (acc[nt][j] > kNeg)
                            ? (EXP2 ? flash_exp2f(acc[nt][j] - mnew[nt]) : __expf(acc[nt][j] - mnew[nt]))
                            : 0.0f;
        acc[nt][j] = e;                               // acc becomes P in place
        psum += e;
      }
      const float ps = psum + dpp_xor_lane<16u>(psum);
      if (lane < 16) s_ps[wave * NH + hd] = ps;
    }
    lds_barrier();

    // ---- P -> E4M3, with the key's row scale folded in.
    const float inv_scur = flash_rcpf(s_scur);
    const float sratio = s_sprev * inv_scur;
    int skip = 1;
#pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t hd = nt * 16u + c;
      const float fac = alpha[nt] * sratio;
      if (wave == 0) {
        if (__ballot(fac == 1.0f) != 0xFFFFFFFFull) skip = 0;
        if (lane < 16) {
          float ltile = s_ps[hd];
#pragma unroll
          for (uint32_t w = 1; w < kWaves; ++w) ltile += s_ps[w * NH + hd];
          s_m[hd] = mnew[nt];
          s_l[hd] = __builtin_fmaf(s_l[hd], alpha[nt], ltile);
          s_af[hd] = fac;
        }
      }
      uint8_t* pdst = s_p + (size_t)hd * kPLd + 16u * wave + hlf * 8u;
      *(uint2*)(pdst) = make_uint2(
          pack4(acc[nt][0] * (rw[0] * inv_scur), acc[nt][1] * (rw[1] * inv_scur),
                acc[nt][2] * (rw[2] * inv_scur), acc[nt][3] * (rw[3] * inv_scur)),
          pack4(acc[nt][4] * (rw[4] * inv_scur), acc[nt][5] * (rw[5] * inv_scur),
                acc[nt][6] * (rw[6] * inv_scur), acc[nt][7] * (rw[7] * inv_scur)));
    }
    if (wave == 0 && lane == 0) s_skip = skip;
    lds_barrier();

    // ---- rescale O, then overlap next tile's key row resolution with O += P . V.
    if (!s_skip) {
#pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = s_af[nt * 16u + hlf * 8u + (uint32_t)j];
#pragma unroll
        for (uint32_t n = 0; n < kOT; ++n)
#pragma unroll
          for (int j = 0; j < 8; ++j) o[nt][n][j] *= f[j];
      }
    }

    if constexpr (kLate) {
      const uint32_t kt_next = kt0 + kKT;
      float unused_wmx = 0.0f;
      if (kt_next < kt_hi) resolve_4w_regs(kt_next, late_p, late_r, unused_wmx);
    }

#pragma unroll 2
    for (uint32_t t = 0; t < kKT / 16u; ++t) {
      wmma::i2v a[NT];
#pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt)
        a[nt] = *(const wmma::i2v*)(s_p + (size_t)(nt * 16u + c) * kPLd + 16u * t + hlf * 8u);
      const uint8_t* vp = s_ptr[16u * t + kr] + co + wave * kDW;
#pragma unroll
      for (uint32_t n = 0; n < kOT; ++n) {
        const wmma::i2v b = load_b_tr<NT_KV>(vp + n * 16u);   // one V fragment feeds every head tile
#pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) o[nt][n] = wmma::mma_fp8(a[nt], b, o[nt][n]);
      }
    }
    if (tid == 0) s_sprev = s_scur;
    lds_barrier();
  }

  // ---- out = O * S_last / denominator. O's row is the head, its column the dim.
  //
  // O carries the units of the LAST tile's row scale (see the P encode above), so O * S_last is the
  // true numerator. A slice writes exactly that, undivided, and lets the combine pass do the
  // division once it knows every slice's (m, l); an empty slice writes zeros over a max of -inf,
  // which merges as nothing.
  const float sfin = s_sprev;
  if (nsp > 1u) {
    float* po = part_o + (((size_t)sp * part_tok + tk) * n_head + h0) * kW;
#pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt)
#pragma unroll
      for (uint32_t n = 0; n < kOT; ++n) {
        const uint32_t dim = wave * kDW + n * 16u + c;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          po[(size_t)(nt * 16u + hlf * 8u + (uint32_t)j) * kW + dim] = o[nt][n][j] * sfin;
      }
    if (wave == 0 && lane < 16u) {
      float* pm = part_ml + (((size_t)sp * part_tok + tk) * n_head + h0) * 2;
#pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t hd = nt * 16u + lane;
        pm[(size_t)hd * 2 + 0] = s_m[hd];
        pm[(size_t)hd * 2 + 1] = s_l[hd];
      }
    }
    return;
  }
#pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt)
#pragma unroll
    for (uint32_t n = 0; n < kOT; ++n) {
      const uint32_t dim = wave * kDW + n * 16u + c;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t hd = nt * 16u + hlf * 8u + (uint32_t)j;
        const float den = s_l[hd];
        out[qoff + (size_t)hd * kW + dim] = o[nt][n][j] * sfin * ((den > 0.0f) ? 1.0f / den : 0.0f);
      }
    }
}

// ---- merge the slices. One block a (token, head): 128 threads, four dims each, one float4 a slice.
//
// This is the same online-softmax update the kernel applies tile to tile, done once across slices
// instead: take the maximum, rescale every numerator and denominator into it, divide at the end.
// The arithmetic is associative in exactly the way the tile loop already relies on, so the ONLY
// difference from the single-block answer is summation ORDER — which is not nothing in fp32, and
// is why this path is checked by hash-and-compare rather than by bit-identity.
constexpr uint32_t kCT = 128;                        // threads a combine block; kW / 4 exactly
constexpr uint32_t kMaxSlices = 64;

template <bool EXP2 = false, int MIN_W = 1>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(MIN_W, 16)))
#endif
__global__ __launch_bounds__(kCT) void flash_combine_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, float* __restrict__ out,
    uint32_t nsp, uint32_t part_tok, uint32_t n_head, uint32_t b0) {
  __shared__ float s_w[kMaxSlices];                  // exp(m_s - M), the slice's rescale
  __shared__ float s_inv;                            // 1 / sum_s l_s * w_s

  const uint32_t tk = blockIdx.x, hd = blockIdx.y;
  const size_t row = (size_t)tk * n_head + hd;       // within a slice
  const size_t plane = (size_t)part_tok * n_head;    // slice to slice

  // The (m, l) pairs are 2 * nsp floats a block, so one wave reads them and shares the result
  // rather than 128 threads each walking the same 512 bytes.
  if (threadIdx.x < 32u) {
    float m = kNeg;
    for (uint32_t s = threadIdx.x; s < nsp; s += 32u)
      m = fmaxf(m, part_ml[(row + (size_t)s * plane) * 2]);
    m = wave_reduce_max_dpp(m);
    float l = 0.0f;
    for (uint32_t s = threadIdx.x; s < nsp; s += 32u) {
      const float ms = part_ml[(row + (size_t)s * plane) * 2];
      const float w =
          (ms > kNeg) ? (EXP2 ? flash_exp2f(ms - m) : __expf(ms - m)) : 0.0f;
      s_w[s] = w;
      l = __builtin_fmaf(part_ml[(row + (size_t)s * plane) * 2 + 1], w, l);
    }
    l = wave_reduce_add_dpp(l);
    if (threadIdx.x == 0) s_inv = (l > 0.0f) ? 1.0f / l : 0.0f;
  }
  lds_barrier();

  const uint32_t d = threadIdx.x * 4u;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint32_t s = 0; s < nsp; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;                         // an empty slice, and at depth most are not
    const float4 v = *(const float4*)(part_o + (row + (size_t)s * plane) * kW + d);
    acc.x = __builtin_fmaf(v.x, w, acc.x);
    acc.y = __builtin_fmaf(v.y, w, acc.y);
    acc.z = __builtin_fmaf(v.z, w, acc.z);
    acc.w = __builtin_fmaf(v.w, w, acc.w);
  }
  const float inv = s_inv;
  *(float4*)(out + ((size_t)(b0 + tk) * n_head + hd) * kW + d) =
      make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

// 2-query-token-per-WG (2T) shared-KV prefill kernel with K_TILE=32 (32 x 528 B = 16.5 KiB <= 32 KiB
// L0/CU!). Uses 2-way D-split QK^T (16 waves / 512 thr at NT_H=2; 8 waves / 256 thr at NT_H=1) so O
// accumulators stay at 64 VGPRs/wave (0 spills!) while serving 64 query rows (248 FLOP/B AI, 4x V reuse).
template <uint32_t NT_H, bool HAS_SINK, bool HAS_MASK, bool EXP2 = true>
__global__ __launch_bounds__((4u * 2u * NT_H) * 32u) void flash_prefill_2t_kernel(
    const void* __restrict__ qp, const uint8_t* __restrict__ raw, const uint8_t* __restrict__ comp,
    const uint8_t* __restrict__ allowed, const uint32_t* __restrict__ n_comp_v, uint32_t n_comp1,
    const float* __restrict__ sinks, float* __restrict__ out, uint32_t b0, uint32_t n,
    uint32_t pos0, uint32_t sliding, uint32_t ring, uint32_t max_comp, uint32_t n_head,
    float scale, int q_bf16, const uint32_t* __restrict__ adm, uint32_t adm_stride,
    uint32_t raw_floor, const float* __restrict__ q_scales) {
  static_assert(NT_H == 1u || NT_H == 2u, "flash_prefill_2t_kernel supports NT_H=1 or 2");
  constexpr uint32_t kNH = NT_H * 16u;
  constexpr uint32_t kQT = 2u * NT_H;          // 4 query tiles (NT_H=2) or 2 (NT_H=1)
  constexpr uint32_t kQRows = kQT * 16u;       // 64 or 32 query rows per WG
  constexpr uint32_t kW2 = 4u * kQT;           // 16 waves (512 thr) or 8 waves (256 thr)
  constexpr uint32_t kTh2 = kW2 * 32u;
  constexpr uint32_t kKT2 = 32u;               // 32 keys x 528 B = 16.5 KiB <= 32 KiB L0!
  constexpr uint32_t kPLd2 = kKT2 + 8u;        // 40 B, 8-byte aligned
  constexpr uint32_t kDW2 = kW / kW2;          // 32 dims/wave (NT_H=2) or 64 (NT_H=1)
  constexpr uint32_t kOT2 = kDW2 / 16u;        // 2 or 4 output tiles/wave -> 64 VGPRs total!
  constexpr uint32_t kQTh2 = kTh2 / 16u;       // 32 or 16 threads per head
  constexpr uint32_t kQD2 = kW / kQTh2;        // 16 or 32 dims per thread
  constexpr uint32_t kQV2 = kQD2 / 4u;         // 4 or 8 float4s per thread

  __shared__ __align__(16) uint8_t s_q[kQRows * kQLd];
  __shared__ __align__(16) union {
    float qk[2u * kQT * 256u];                 // 8 KiB (NT_H=2) or 4 KiB (NT_H=1) D-split scratch
    uint8_t p[kQRows * kPLd2];                 // 2.5 KiB or 1.25 KiB P staging
  } s_u;
  __shared__ const uint8_t* s_ptr[kKT2];
  __shared__ float s_rs[2][kKT2];
  __shared__ float s_qs[kQRows];
  __shared__ float s_m[kQRows], s_l[kQRows], s_af[kQRows];
  __shared__ float s_red[2u * kQRows];
  __shared__ float s_ps[2u * kQRows];
  __shared__ float s_scur[2], s_sprev[2];
  __shared__ int s_skip[2], s_empty[2];
  __shared__ uint32_t s_cr[kKT2];
  __shared__ uint8_t s_m0[kKT2], s_m1[kKT2];
  __shared__ uint32_t s_adm_i0, s_adm_i1;
  // Phase metadata in LDS so scalar bounds never occupy VGPRs across the main loop.
  // [0]=n_raw0 [1]=rlo0 [2]=rhi0 [3]=n_raw1 [4]=rlo1 [5]=rhi1 [6]=u_lo [7]=n_raw_u
  // [8]=nc0    [9]=nc1  [10]=n_cu
  __shared__ uint32_t s_meta[11];

  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t c = lane & 15u, hlf = lane >> 4;
  const uint32_t kw = wave & 1u;
  const uint32_t dh = (wave >> 1) & 1u;
  const uint32_t qt_w = wave >> 2;
  const uint32_t tl_w = (NT_H == 2u) ? (qt_w >> 1) : qt_w;

  const uint32_t tk0 = blockIdx.x * 2u;
  const uint32_t tk1 = tk0 + 1u;
  const bool has_tk1 = (tk1 < n);
  const uint32_t h0 = blockIdx.y * kNH;
  const uint8_t* const safe_fallback = raw ? raw : comp;

  // Stage Q -> E4M3 for token 0 and (if present) token 1, 16 heads per pass.
#pragma nounroll
  for (uint32_t qt = 0u; qt < kQT; ++qt) {
    const uint32_t tl = (NT_H == 2u) ? (qt >> 1) : qt;
    const uint32_t ht = (NT_H == 2u) ? (qt & 1u) : 0u;
    const uint32_t tk_q = tl ? tk1 : tk0;
    const uint32_t hh_loc = tid / kQTh2;
    const uint32_t seg = (tid % kQTh2) * kQD2;
    const uint32_t qr_row = qt * 16u + hh_loc;
    if (tl == 1u && !has_tk1) {
      if (tid < 16u) {
        const uint32_t qr = qt * 16u + tid;
        s_qs[qr] = 1.0f;
        s_m[qr] = kNeg;
        s_l[qr] = 0.0f;
      }
      uint8_t* dst = s_q + (size_t)qr_row * kQLd + seg;
      for (uint32_t i = 0u; i < kQD2 / 16u; ++i)
        *(uint4*)(dst + i * 16u) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const size_t qoff_t = (size_t)(b0 + tk_q) * n_head * kW + (size_t)h0 * kW;
    const size_t qo = qoff_t + (size_t)(ht * 16u + hh_loc) * kW + seg;
    if (q_scales) {
      const uint8_t* src8 = (const uint8_t*)qp + qo;
      uint8_t* dst = s_q + (size_t)qr_row * kQLd + seg;
      for (uint32_t i = 0u; i < kQD2 / 16u; ++i)
        *(uint4*)(dst + i * 16u) = *(const uint4*)(src8 + i * 16u);
      if (tid < 16u) {
        const uint32_t hd = ht * 16u + tid;
        const uint32_t qr = qt * 16u + tid;
        s_qs[qr] = q_scales[(size_t)(b0 + tk_q) * n_head + (h0 + hd)];
        s_m[qr] = HAS_SINK ? (EXP2 ? sinks[h0 + hd] * kLog2e : sinks[h0 + hd]) : kNeg;
        s_l[qr] = HAS_SINK ? 1.0f : 0.0f;
      }
      continue;
    }
    float a = 0.0f;
    if (q_bf16) {
      const uint16_t* src = (const uint16_t*)qp + qo;
      for (uint32_t i = 0u; i < kQV2; ++i) {
        const ushort4 h = *(const ushort4*)(src + i * 4u);
        a = fmaxf(fmaxf(fabsf(wmma::bf16_to_f32(h.x)), fabsf(wmma::bf16_to_f32(h.y))),
                  fmaxf(fmaxf(fabsf(wmma::bf16_to_f32(h.z)), fabsf(wmma::bf16_to_f32(h.w))), a));
      }
    } else {
      const float* src = (const float*)qp + qo;
      for (uint32_t i = 0u; i < kQV2; ++i) {
        const float4 v = *(const float4*)(src + i * 4u);
        a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fmaxf(fabsf(v.z), fabsf(v.w)), a));
      }
    }
    if constexpr (kQTh2 == 32u) {
      a = wave_reduce_max_dpp(a);
    } else {
      a = fmaxf(a, dpp_xor_lane<8u>(a));
      a = fmaxf(a, dpp_xor_lane<4u>(a));
      a = fmaxf(a, dpp_xor_lane<2u>(a));
      a = fmaxf(a, dpp_xor_lane<1u>(a));
    }
    if ((tid & (kQTh2 - 1u)) == 0u) {
      const uint32_t hd = ht * 16u + hh_loc;
      const uint32_t qr = qt * 16u + hh_loc;
      s_qs[qr] = (a > 0.0f) ? a * (1.0f / 448.0f) : 1.0f;
      s_m[qr] = HAS_SINK ? (EXP2 ? sinks[h0 + hd] * kLog2e : sinks[h0 + hd]) : kNeg;
      s_l[qr] = HAS_SINK ? 1.0f : 0.0f;
    }
    lds_barrier();
    const float inv = 1.0f / s_qs[qr_row];
    uint8_t* dst = s_q + (size_t)qr_row * kQLd + seg;
    if (q_bf16) {
      const uint16_t* src = (const uint16_t*)qp + qo;
      for (uint32_t i = 0u; i < kQV2; ++i) {
        const ushort4 h = *(const ushort4*)(src + i * 4u);
        *(uint32_t*)(dst + i * 4u) = pack4(wmma::bf16_to_f32(h.x) * inv,
                                           wmma::bf16_to_f32(h.y) * inv,
                                           wmma::bf16_to_f32(h.z) * inv,
                                           wmma::bf16_to_f32(h.w) * inv);
      }
    } else {
      const float* src = (const float*)qp + qo;
      for (uint32_t i = 0u; i < kQV2; ++i) {
        const float4 v = *(const float4*)(src + i * 4u);
        *(uint32_t*)(dst + i * 4u) = pack4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
      }
    }
  }
  if (tid == 0u) {
    s_sprev[0] = 1.0f;
    s_sprev[1] = 1.0f;
    s_adm_i0 = 0u;
    s_adm_i1 = 0u;
    uint32_t nr0 = 0u, rl0 = 0u, rh0 = 0u, nr1 = 0u, rl1 = 0u, rh1 = 0u, ulo = 0u, nru = 0u;
    if (raw && sliding > 0u && ring > 0u) {
      const uint32_t pos_t0 = pos0 + tk0;
      const uint32_t raw_avail0 = (pos_t0 >= raw_floor) ? (pos_t0 - raw_floor + 1u) : 0u;
      nr0 = (raw_avail0 < sliding) ? raw_avail0 : sliding;
      rl0 = pos_t0 + 1u - nr0;
      rh0 = pos_t0 + 1u;
      rl1 = rl0;
      rh1 = rl0;
      if (has_tk1) {
        const uint32_t pos_t1 = pos0 + tk1;
        const uint32_t raw_avail1 = (pos_t1 >= raw_floor) ? (pos_t1 - raw_floor + 1u) : 0u;
        nr1 = (raw_avail1 < sliding) ? raw_avail1 : sliding;
        rl1 = pos_t1 + 1u - nr1;
        rh1 = pos_t1 + 1u;
      }
      uint32_t uhi = 0u;
      if (nr0 > 0u && nr1 > 0u) {
        ulo = (rl0 < rl1) ? rl0 : rl1;
        uhi = (rh0 > rh1) ? rh0 : rh1;
      } else if (nr0 > 0u) {
        ulo = rl0;
        uhi = rh0;
      } else if (nr1 > 0u) {
        ulo = rl1;
        uhi = rh1;
      }
      nru = uhi - ulo;
    }
    const uint32_t nc0 = comp ? (n_comp_v ? n_comp_v[tk0] : n_comp1) : 0u;
    const uint32_t nc1 = (comp && has_tk1) ? (n_comp_v ? n_comp_v[tk1] : n_comp1) : 0u;
    s_meta[0] = nr0; s_meta[1] = rl0; s_meta[2] = rh0;
    s_meta[3] = nr1; s_meta[4] = rl1; s_meta[5] = rh1;
    s_meta[6] = ulo; s_meta[7] = nru;
    s_meta[8] = nc0; s_meta[9] = nc1; s_meta[10] = (nc0 > nc1) ? nc0 : nc1;
  }
  lds_barrier();

  // Only 64 VGPRs for O across all kQT x kOT2 tiles (zero spills guaranteed!).
  wmma::f8v o[kQT * kOT2];
#pragma unroll
  for (uint32_t oi = 0u; oi < kQT * kOT2; ++oi) o[oi] = wmma::acc_zero();

  const uint32_t kr = tr_row(lane), co = tr_col(lane);
  const float qscale = EXP2 ? (scale * kLog2e) : scale;
  const uint32_t qr_w = qt_w * 16u + c;
  const float qs_w = s_qs[qr_w] * qscale;

  uint32_t phase = 0u;  // 0 = raw union, 1 = dense comp, 2 = adm union, 3 = done
  uint32_t k0 = 0u;
  while (phase < 3u) {
    if (phase == 0u) {
      if (k0 >= s_meta[7]) {
        phase = (comp && !adm) ? 1u : ((comp && adm) ? 2u : 3u);
        k0 = 0u;
        continue;
      }
      if (tid < kKT2) {
        const uint32_t ki = k0 + tid;
        const uint32_t p_pos = s_meta[6] + ki;
        const bool v0 = (ki < s_meta[7]) && (s_meta[0] > 0u) && (p_pos >= s_meta[1]) &&
                        (p_pos < s_meta[2]);
        const bool v1 = (ki < s_meta[7]) && (s_meta[3] > 0u) && (p_pos >= s_meta[4]) &&
                        (p_pos < s_meta[5]);
        if (v0 || v1) {
          const uint8_t* const ptr = raw + (size_t)(p_pos % ring) * kRowB;
          const float r = *(const AFF_GLOBAL float*)(ptr + kW);
          s_ptr[tid] = ptr;
          s_rs[0][tid] = v0 ? r : 0.0f;
          s_rs[1][tid] = v1 ? r : 0.0f;
        } else {
          s_ptr[tid] = safe_fallback;
          s_rs[0][tid] = 0.0f;
          s_rs[1][tid] = 0.0f;
        }
      }
      k0 += kKT2;
    } else if (phase == 1u) {
      if (k0 >= s_meta[10]) {
        phase = 3u;
        continue;
      }
      if (tid < kKT2) {
        const uint32_t c_idx = k0 + tid;
        const bool v0 =
            (c_idx < s_meta[8]) && (!HAS_MASK || allowed[(size_t)tk0 * max_comp + c_idx] != 0u);
        const bool v1 =
            (c_idx < s_meta[9]) && (!HAS_MASK || allowed[(size_t)tk1 * max_comp + c_idx] != 0u);
        if (v0 || v1) {
          const uint8_t* const ptr = comp + (size_t)c_idx * kRowB;
          const float r = *(const AFF_GLOBAL float*)(ptr + kW);
          s_ptr[tid] = ptr;
          s_rs[0][tid] = v0 ? r : 0.0f;
          s_rs[1][tid] = v1 ? r : 0.0f;
        } else {
          s_ptr[tid] = safe_fallback;
          s_rs[0][tid] = 0.0f;
          s_rs[1][tid] = 0.0f;
        }
      }
      k0 += kKT2;
    } else {
      const uint32_t nc0 = s_meta[8];
      const uint32_t nc1 = s_meta[9];
      if (s_adm_i0 >= nc0 && s_adm_i1 >= nc1) {
        phase = 3u;
        continue;
      }
      if (tid == 0u) {
        const uint32_t* const adm0 = adm + (size_t)tk0 * adm_stride;
        const uint32_t* const adm1 = has_tk1 ? (adm + (size_t)tk1 * adm_stride) : nullptr;
        uint32_t i0 = s_adm_i0, i1 = s_adm_i1;
        for (uint32_t k = 0u; k < kKT2; ++k) {
          if (i0 >= nc0 && i1 >= nc1) {
            s_cr[k] = 0u;
            s_m0[k] = 0u;
            s_m1[k] = 0u;
          } else {
            const uint32_t a0 = (i0 < nc0) ? adm0[i0] : 0xFFFFFFFFu;
            const uint32_t a1 = (i1 < nc1) ? adm1[i1] : 0xFFFFFFFFu;
            const uint32_t cr = (a0 < a1) ? a0 : a1;
            const bool hit0 = (a0 == cr);
            const bool hit1 = (a1 == cr);
            s_cr[k] = cr;
            s_m0[k] = hit0 ? 1u : 0u;
            s_m1[k] = hit1 ? 1u : 0u;
            if (hit0) ++i0;
            if (hit1) ++i1;
          }
        }
        s_adm_i0 = i0;
        s_adm_i1 = i1;
      }
      lds_barrier();
      if (tid < kKT2) {
        const uint8_t m0 = s_m0[tid], m1 = s_m1[tid];
        if (m0 | m1) {
          const uint8_t* const ptr = comp + (size_t)s_cr[tid] * kRowB;
          const float r = *(const AFF_GLOBAL float*)(ptr + kW);
          s_ptr[tid] = ptr;
          s_rs[0][tid] = m0 ? r : 0.0f;
          s_rs[1][tid] = m1 ? r : 0.0f;
        } else {
          s_ptr[tid] = safe_fallback;
          s_rs[0][tid] = 0.0f;
          s_rs[1][tid] = 0.0f;
        }
      }
    }
    lds_barrier();

    if (wave == 0u) {
      const float mx0 = wave_reduce_max_dpp(s_rs[0][lane]);
      const float mx1 = wave_reduce_max_dpp(s_rs[1][lane]);
      if (lane == 0u) {
        s_scur[0] = (mx0 > 0.0f) ? mx0 : s_sprev[0];
        s_scur[1] = (mx1 > 0.0f) ? mx1 : s_sprev[1];
        s_empty[0] = (mx0 <= 0.0f) ? 1 : 0;
        s_empty[1] = (mx1 <= 0.0f) ? 1 : 0;
        s_skip[0] = 1;
        s_skip[1] = 1;
      }
    }
    lds_barrier();
    if (s_empty[0] != 0 && s_empty[1] != 0) {
      lds_barrier();
      continue;
    }

    // 2-way D-split QK^T: dh=0 covers dims [0..255], dh=1 covers dims [256..511].
    const uint8_t* const kp = s_ptr[16u * kw + c] + hlf * 16u;
    wmma::f8v acc = wmma::acc_zero();
    const uint32_t d_start = dh * 256u;
    const uint32_t d_end = d_start + 256u;
#pragma unroll 2
    for (uint32_t d = d_start; d < d_end; d += 32u) {
      const uint4 k4 = *(const AFF_GLOBAL uint4*)(kp + d);
      wmma::i2v a0, a1;
      a0[0] = (int)k4.x; a0[1] = (int)k4.y;
      a1[0] = (int)k4.z; a1[1] = (int)k4.w;
      const uint4 qq = *(const uint4*)(s_q + (size_t)qr_w * kQLd + hlf * 16u + d);
      wmma::i2v b0, b1;
      b0[0] = (int)qq.x; b0[1] = (int)qq.y;
      b1[0] = (int)qq.z; b1[1] = (int)qq.w;
      acc = wmma::mma_fp8(a0, b0, acc);
      acc = wmma::mma_fp8(a1, b1, acc);
    }

    const uint32_t qk_off = ((qt_w * 2u + kw) * 32u + lane) * 8u;
    if (dh == 1u) {
      *(float4*)(&s_u.qk[qk_off + 0u]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
      *(float4*)(&s_u.qk[qk_off + 4u]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    lds_barrier();

    const uint32_t rs_base = 16u * kw + hlf * 8u;
    float mnew = kNeg, alpha = 0.0f;
    if (dh == 0u) {
      const float4 hi0 = *(const float4*)(&s_u.qk[qk_off + 0u]);
      const float4 hi1 = *(const float4*)(&s_u.qk[qk_off + 4u]);
      acc[0] += hi0.x; acc[1] += hi0.y; acc[2] += hi0.z; acc[3] += hi0.w;
      acc[4] += hi1.x; acc[5] += hi1.y; acc[6] += hi1.z; acc[7] += hi1.w;

      float mt = kNeg;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float rwj = s_rs[tl_w][rs_base + (uint32_t)j];
        acc[j] = (rwj > 0.0f) ? acc[j] * rwj * qs_w : kNeg;
        mt = fmaxf(mt, acc[j]);
      }
      mt = fmaxf(mt, dpp_xor_lane<16u>(mt));
      if (lane < 16u) s_red[kw * kQRows + qr_w] = mt;
    }
    lds_barrier();

    if (dh == 0u) {
      const float mtile = fmaxf(s_red[qr_w], s_red[kQRows + qr_w]);
      const float mold = s_m[qr_w];
      mnew = fmaxf(mold, mtile);
      alpha = (mold <= kNeg) ? 0.0f : (EXP2 ? flash_exp2f(mold - mnew) : __expf(mold - mnew));
      float psum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float e = (acc[j] > kNeg)
                            ? (EXP2 ? flash_exp2f(acc[j] - mnew) : __expf(acc[j] - mnew))
                            : 0.0f;
        acc[j] = e;
        psum += e;
      }
      const float ps = psum + dpp_xor_lane<16u>(psum);
      if (lane < 16u) s_ps[kw * kQRows + qr_w] = ps;
    }
    lds_barrier();

    if (dh == 0u) {
      uint8_t* pdst = s_u.p + (size_t)qr_w * kPLd2 + 16u * kw + hlf * 8u;
      if (s_empty[tl_w] != 0) {
        if (kw == 0u && lane < 16u) s_af[qr_w] = 1.0f;
        *(uint2*)(pdst) = make_uint2(0u, 0u);
      } else {
        const float inv_scur = flash_rcpf(s_scur[tl_w]);
        const float fac = alpha * (s_sprev[tl_w] * inv_scur);
        if (kw == 0u && lane < 16u) {
          const float ltile = s_ps[qr_w] + s_ps[kQRows + qr_w];
          s_m[qr_w] = mnew;
          s_l[qr_w] = __builtin_fmaf(s_l[qr_w], alpha, ltile);
          s_af[qr_w] = fac;
          if (fac != 1.0f) s_skip[tl_w] = 0;
        }
        *(uint2*)(pdst) = make_uint2(
            pack4(acc[0] * (s_rs[tl_w][rs_base + 0u] * inv_scur),
                  acc[1] * (s_rs[tl_w][rs_base + 1u] * inv_scur),
                  acc[2] * (s_rs[tl_w][rs_base + 2u] * inv_scur),
                  acc[3] * (s_rs[tl_w][rs_base + 3u] * inv_scur)),
            pack4(acc[4] * (s_rs[tl_w][rs_base + 4u] * inv_scur),
                  acc[5] * (s_rs[tl_w][rs_base + 5u] * inv_scur),
                  acc[6] * (s_rs[tl_w][rs_base + 6u] * inv_scur),
                  acc[7] * (s_rs[tl_w][rs_base + 7u] * inv_scur)));
      }
    }
    lds_barrier();

    // Rescale O (single branch across both tokens; unchanged token has s_af == 1.0f).
    if (!s_skip[0] || !s_skip[1]) {
#pragma unroll
      for (uint32_t qt = 0u; qt < kQT; ++qt) {
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = s_af[qt * 16u + hlf * 8u + (uint32_t)j];
#pragma unroll
        for (uint32_t n_i = 0u; n_i < kOT2; ++n_i)
#pragma unroll
          for (int j = 0; j < 8; ++j) o[qt * kOT2 + n_i][j] *= f[j];
      }
    }

    // PV: one hardware transpose V fragment feeds all kQT query tiles (4x reuse at NT_H=2!).
#pragma nounroll
    for (uint32_t t = 0u; t < 2u; ++t) {
      const uint8_t* const vp = s_ptr[16u * t + kr] + co + wave * kDW2;
#pragma unroll
      for (uint32_t n_i = 0u; n_i < kOT2; ++n_i) {
        const wmma::i2v b = load_b_tr<false>(vp + n_i * 16u);
#pragma unroll
        for (uint32_t qt = 0u; qt < kQT; ++qt) {
          const wmma::i2v aq =
              *(const wmma::i2v*)(s_u.p + (size_t)(qt * 16u + c) * kPLd2 + 16u * t + hlf * 8u);
          o[qt * kOT2 + n_i] = wmma::mma_fp8(aq, b, o[qt * kOT2 + n_i]);
        }
      }
    }
    if (tid == 0u) {
      s_sprev[0] = s_scur[0];
      s_sprev[1] = s_scur[1];
    }
    lds_barrier();
  }

  // Epilogue: normalize O and write output for both tokens.
#pragma unroll
  for (uint32_t qt = 0u; qt < kQT; ++qt) {
    const uint32_t tl = (NT_H == 2u) ? (qt >> 1) : qt;
    if (tl == 1u && !has_tk1) continue;
    const uint32_t ht = (NT_H == 2u) ? (qt & 1u) : 0u;
    const uint32_t tk_out = tl ? tk1 : tk0;
    const size_t qoff_t = (size_t)(b0 + tk_out) * n_head * kW + (size_t)h0 * kW;
    const float sfin = s_sprev[tl];
#pragma unroll
    for (uint32_t n_i = 0u; n_i < kOT2; ++n_i) {
      const uint32_t dim = wave * kDW2 + n_i * 16u + c;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t hd = ht * 16u + hlf * 8u + (uint32_t)j;
        const uint32_t qr = qt * 16u + hlf * 8u + (uint32_t)j;
        const float den = s_l[qr];
        out[qoff_t + (size_t)hd * kW + dim] =
            o[qt * kOT2 + n_i][j] * sfin * ((den > 0.0f) ? 1.0f / den : 0.0f);
      }
    }
  }
}

}  // namespace

// Head tiles a block, 16 heads each — the kernel's arithmetic-intensity knob.
//
// 4 IS NOT OFFERED, and the reason is arithmetic rather than tuning. The O accumulator is
// `o[NT][kOT]` of 8 floats, i.e. NT * kOT * 8 = NT * 64 VGPRs — 64 at NT=1, 128 at NT=2, and 256 at
// NT=4, which is the whole register file before a single other value exists. Compiled, NT=4 reports
// 1234 spilled VGPRs, 1268 bytes/lane of scratch and occupancy 3 against NT=2's 240 VGPRs, no
// scratch and occupancy 6. Any sweep that included it was pricing the spill, not the tile.
static uint32_t flash_head_tiles() { return 2u; }

// ---- host-side row encode ----------------------------------------------------------------------
//
// The scale is a power of two chosen exactly as fp8_kv_qat chooses it, so for a row the model has
// already quantised this reproduces its bytes rather than rounding them again.
void kv_encode_fp8r_row(const float* src, uint8_t* dst) {
  float amax = 0.0f;
  for (uint32_t i = 0; i < kFlashWidth; ++i) amax = std::fmax(amax, std::fabs(src[i]));
  if (amax < 1e-6f) amax = 1e-6f;
  const float s = std::ldexp(1.0f, (int)std::ceil(std::log2(amax / 448.0f)));
  const float inv = 1.0f / s;
  for (uint32_t i = 0; i < kFlashWidth; ++i) {
    float a = src[i] * inv;
    a = std::fmin(448.0f, std::fmax(-448.0f, a));
    // round-to-nearest-even E4M3, matching the device converter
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
      if (rem > half || (rem == half && (mm & 1u))) {
        if (++mm == 8u) { mm = 0; ++e; }
      }
      if (e > 8) { e = 8; mm = 7; }
      b = (uint8_t)(sign | ((uint32_t)(e + 7) << 3) | mm);
    } else {
      uint32_t mm = (uint32_t)std::lrintf(m * 512.0f);
      b = (mm >= 8u) ? (uint8_t)(sign | 0x08u) : (uint8_t)(sign | mm);
    }
    dst[i] = b;
  }
  *(float*)(dst + kFlashWidth) = s;
}

uint64_t flash_split_bytes(uint32_t tok, uint32_t heads, uint32_t slots, uint64_t* ml_bytes) {
  const uint64_t o = (uint64_t)slots * tok * heads * kW * sizeof(float);
  const uint64_t m = (uint64_t)slots * tok * heads * 2 * sizeof(float);
  if (ml_bytes) *ml_bytes = m;
  return o;
}

// How many ways to cut the keys: two ceilings and a floor. The arena is preallocated, so `slots` is
// hard, and a slice wants enough tiles to amortise its own prologue (Q is re-quantised per block)
// and its share of the combine pass, so below `kMinTiles` the cut is not taken.
//
// kTargetBlocks is a TUNING DEFAULT, not an occupancy figure: it is the point past which a finer
// cut stops gaining, on a 64-CU part, and it is also the cheapest arena. A card with a very
// different CU count would want it re-tuned — but it is only a ceiling on a grid that is otherwise
// one workgroup, so a wrong value costs a coarse split and nothing worse.
static uint32_t flash_split_slices(uint32_t n_tok, uint32_t head_tiles, uint32_t n_keys,
                                   const FlashSplit* sp) {
  if (!sp || !sp->o || !sp->ml || !sp->slots || n_tok > sp->tok_cap) return 1u;
  constexpr uint32_t kTargetBlocks = 128u;
  const uint32_t env_min_tiles = AFF_CACHED_ENV_U32(flash_min_tiles, []() -> uint32_t {
    const char* s = std::getenv("AFF_FLASH_MIN_TILES");
    if (!s || !*s) return 0u;
    const long v = std::strtol(s, nullptr, 10);
    return v > 0 ? (uint32_t)v : 1u;
  }());
  const bool split_v2 = AFF_CACHED_ENV_BOOL(flash_split_v2, []() {
    const char* v = std::getenv("AFF_FLASH_SPLIT_V2");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
  const bool tok_cap16 = AFF_CACHED_ENV_BOOL(flash_tok_cap16, []() {
    const char* v = std::getenv("AFF_FLASH_TOK_CAP16");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
  if (!tok_cap16 && !split_v2 && n_tok > 8u) return 1u;
  const uint32_t min_tiles =
      env_min_tiles ? env_min_tiles : (n_tok <= 16u ? (split_v2 ? 2u : 1u) : 4u);
  const uint32_t nat = n_tok * head_tiles;
  if (!nat || nat >= kTargetBlocks) return 1u;
  const uint32_t tiles = (n_keys + kKT - 1u) / kKT;
  const bool lowm_on = AFF_CACHED_ENV_BOOL(flash_lowm_nosplit, []() {
    const char* lowm = std::getenv("AFF_FLASH_LOWM_NOSPLIT");
    return !lowm || !*lowm || std::strcmp(lowm, "0") != 0;
  }());
  if (lowm_on && (tiles <= 2u || (n_tok >= 4u && tiles <= 4u))) return 1u;
  uint32_t s = std::min(kTargetBlocks / nat, sp->slots);
  s = std::min(s, kMaxSlices);
  s = std::min(s, tiles / min_tiles);
  return s ? s : 1u;
}

inline bool flash_longctx_nt_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_longctx_nt, []() {
    const char* s = std::getenv("AFF_FLASH_LONGCTX_NT");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline uint64_t flash_nt_threshold_mib() {
  return (uint64_t)AFF_CACHED_ENV_SIZE(flash_nt_mib, []() -> size_t {
    const char* s = std::getenv("AFF_FLASH_NT_MIB");
    if (!s || !*s) return 32ull;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    return (end != s) ? (size_t)v : 32ull;
  }());
}

static inline bool flash_exp2_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_exp2, []() {
    const char* s = std::getenv("AFF_FLASH_EXP2");
    return !(s && s[0] == '0' && s[1] == '\0');
  }());
}

static inline bool flash_klate_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_klate, []() {
    const char* s = std::getenv("AFF_FLASH_KLATE");
    return !(s && s[0] == '0' && s[1] == '\0');
  }());
}

static inline bool draft_attn_split_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_draft_attn_split, []() {
    const char* s = std::getenv("AFF_DRAFT_ATTN_SPLIT");
    return !(s && s[0] == '0' && s[1] == '\0');
  }());
}

static inline bool flash_skip_masked_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_skip_masked, []() {
    const char* s = std::getenv("AFF_FLASH_SKIP_MASKED");
    return !(s && s[0] == '0' && s[1] == '\0');
  }());
}

static inline bool flash_prefill_waves_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_prefill_waves, []() {
    const char* s = std::getenv("AFF_FLASH_PREFILL_WAVES");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

static inline bool flash_decode_waves_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_decode_waves, []() {
    const char* s = std::getenv("AFF_FLASH_DECODE_WAVES");
    return !(s && s[0] == '0' && s[1] == '\0');
  }());
}

static inline bool flash_prefill_2t_enabled() {
  return AFF_CACHED_ENV_BOOL(flash_prefill_2t, []() {
    const char* s = std::getenv("AFF_FLASH_PREFILL_2T");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

static void mqa_attend_flash_impl(const void* q, const void* raw, const void* comp,
                                  const uint8_t* allowed, const uint32_t* n_comp_v,
                                  uint32_t n_comp1, const float* sinks, float* out, uint32_t b0,
                                  uint32_t n, uint32_t pos0, uint32_t sliding, uint32_t ring,
                                  uint32_t max_comp, uint32_t n_head, float scale, void* stream,
                                  bool q_bf16, const FlashSplit* split, uint32_t n_comp_hint,
                                  const uint32_t* adm, uint32_t adm_stride, uint32_t raw_floor,
                                  const float* q_scales, uint32_t flat_win, uint32_t flat_raw0,
                                  const uint32_t* dyn_draft) {
  if (!n || !n_head) return;
  hipStream_t st = (hipStream_t)stream;
  const uint8_t* r8 = (const uint8_t*)raw;
  const uint8_t* c8 = (const uint8_t*)comp;
  const bool draft_split = (flat_win > 0u) && (n <= 8u) && draft_attn_split_enabled();
  uint32_t nt = draft_split ? 1u : flash_head_tiles();
  while (nt > 1u && n_head % (nt * 16u) != 0u) nt >>= 1;
  const uint32_t ntiles = n_head / (nt * 16u);
  const uint32_t raw_avail0 = (pos0 >= raw_floor) ? (pos0 - raw_floor + 1u) : 0u;
  const uint32_t nraw0 = flat_win ? flat_win : ((raw_avail0 < sliding) ? raw_avail0 : sliding);
  const uint32_t nkeys = flat_win ? flat_win : (nraw0 + (n_comp_v ? n_comp_hint : n_comp1));
  const bool can_draft_split =
      draft_split && flat_win >= 64u && split && split->o && split->ml && split->slots >= 2u &&
      n <= split->tok_cap;
  const uint32_t nsp =
      flat_win ? (can_draft_split ? 2u : 1u) : flash_split_slices(n, ntiles, nkeys, split);
  const bool exp2 = flash_exp2_enabled();
  const bool nt_kv = (n <= 16u) && flash_longctx_nt_enabled() &&
                     ((uint64_t)nkeys * kRowB > (flash_nt_threshold_mib() << 20));
  if (flash_prefill_2t_enabled() && !dyn_draft && flat_win == 0u && nsp == 1u && n > 16u &&
      !nt_kv && (nt == 1u || nt == 2u)) {
    const dim3 g2((n + 1u) / 2u, ntiles, 1u);
    const dim3 b2((nt == 2u) ? 512u : 256u);
#define AFF_LAUNCH_2T(NTH_, S_, M_, E2_)                                                           \
  hipLaunchKernelGGL((flash_prefill_2t_kernel<NTH_, S_, M_, E2_>), g2, b2, 0, st, q, r8, c8,       \
                     allowed, n_comp_v, n_comp1, sinks, out, b0, n, pos0, sliding, ring, max_comp, \
                     n_head, scale, q_bf16 ? 1 : 0, adm, adm_stride, raw_floor, q_scales)
#define AFF_PICK_2T_SM(NTH_, E2_)                                                                  \
  do {                                                                                             \
    if (sinks && allowed) AFF_LAUNCH_2T(NTH_, true, true, E2_);                                    \
    else if (sinks)       AFF_LAUNCH_2T(NTH_, true, false, E2_);                                   \
    else if (allowed)     AFF_LAUNCH_2T(NTH_, false, true, E2_);                                   \
    else                  AFF_LAUNCH_2T(NTH_, false, false, E2_);                                  \
  } while (0)
    if (nt == 2u) {
      if (exp2) AFF_PICK_2T_SM(2u, true);
      else      AFF_PICK_2T_SM(2u, false);
    } else {
      if (exp2) AFF_PICK_2T_SM(1u, true);
      else      AFF_PICK_2T_SM(1u, false);
    }
#undef AFF_PICK_2T_SM
#undef AFF_LAUNCH_2T
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  float* po = nsp > 1u ? split->o : nullptr;
  float* pm = nsp > 1u ? split->ml : nullptr;
  const uint32_t ptok = nsp > 1u ? split->tok_cap : 0u;
  const bool resolve_4w = AFF_CACHED_ENV_BOOL(flash_4wave_resolve, []() {
    const char* r4v = std::getenv("AFF_FLASH_4WAVE_RESOLVE");
    return !r4v || !*r4v || !(r4v[0] == '0' && r4v[1] == '\0');
  }());
  const bool klate = flash_klate_enabled();
  const int skip_masked = (allowed && flash_skip_masked_enabled()) ? 1 : 0;
  const bool prefill_waves = flash_prefill_waves_enabled() && !nt_kv && (n > 16u);
  const bool decode_waves_on = flash_decode_waves_enabled();
  const bool decode_waves = decode_waves_on && (n <= 16u);
  const dim3 g(n, ntiles, nsp), b(kThreads);
#define AFF_LAUNCH(T, S, M, R4, NK, E2, KL, MW, XW)                                                \
  hipLaunchKernelGGL((flash_kernel<T, S, M, R4, NK, E2, KL, MW, XW>), g, b, 0, st, q, r8, c8,      \
                     allowed, n_comp_v, n_comp1, sinks, out, b0, pos0, sliding, ring, max_comp,    \
                     n_head, scale, q_bf16 ? 1 : 0, po, pm, ptok, adm, adm_stride, raw_floor,      \
                     q_scales, flat_win, flat_raw0, skip_masked, dyn_draft)
#define AFF_PICK_OPT(T, S, M, R4, NK, MW, XW)                                                      \
  do {                                                                                             \
    if (exp2 && klate && (R4))   AFF_LAUNCH(T, S, M, R4, NK, true, true, MW, XW);                  \
    else if (exp2)               AFF_LAUNCH(T, S, M, R4, NK, true, false, MW, XW);                 \
    else if (klate && (R4))      AFF_LAUNCH(T, S, M, R4, NK, false, true, MW, XW);                 \
    else                         AFF_LAUNCH(T, S, M, R4, NK, false, false, MW, XW);                \
  } while (0)
#define AFF_PICK(T, R4, NK, MW, XW)                                                                \
  do {                                                                                             \
    if (sinks && allowed)  AFF_PICK_OPT(T, true, true, R4, NK, MW, XW);                            \
    else if (sinks)        AFF_PICK_OPT(T, true, false, R4, NK, MW, XW);                           \
    else if (allowed)      AFF_PICK_OPT(T, false, true, R4, NK, MW, XW);                           \
    else                   AFF_PICK_OPT(T, false, false, R4, NK, MW, XW);                          \
  } while (0)
#define AFF_PICK_W(T, R4, NK)                                                                      \
  do {                                                                                             \
    if constexpr (!(NK)) {                                                                         \
      if (prefill_waves) {                                                                         \
        AFF_PICK(T, R4, NK, ((T) == 1u ? 8 : 6), 16);                                              \
      } else if (decode_waves) {                                                                   \
        AFF_PICK(T, R4, NK, 4, 6);                                                                 \
      } else {                                                                                     \
        AFF_PICK(T, R4, NK, 1, 16);                                                                \
      }                                                                                            \
    } else {                                                                                       \
      if (decode_waves) AFF_PICK(T, R4, NK, 4, 6);                                                 \
      else              AFF_PICK(T, R4, NK, 1, 16);                                                \
    }                                                                                              \
  } while (0)
  if (nt_kv) {
    if (resolve_4w) {
      if (nt == 2u) AFF_PICK_W(2u, true, true);
      else          AFF_PICK_W(1u, true, true);
    } else {
      if (nt == 2u) AFF_PICK_W(2u, false, true);
      else          AFF_PICK_W(1u, false, true);
    }
  } else {
    if (resolve_4w) {
      if (nt == 2u) AFF_PICK_W(2u, true, false);
      else          AFF_PICK_W(1u, true, false);
    } else {
      if (nt == 2u) AFF_PICK_W(2u, false, false);
      else          AFF_PICK_W(1u, false, false);
    }
  }
#undef AFF_PICK_W
#undef AFF_PICK
#undef AFF_PICK_OPT
#undef AFF_LAUNCH
  if (nsp > 1u) {
    if (decode_waves_on) {
      if (exp2) {
        hipLaunchKernelGGL((flash_combine_kernel<true, 8>), dim3(n, n_head), dim3(kCT), 0, st, po,
                           pm, out, nsp, ptok, n_head, b0);
      } else {
        hipLaunchKernelGGL((flash_combine_kernel<false, 8>), dim3(n, n_head), dim3(kCT), 0, st, po,
                           pm, out, nsp, ptok, n_head, b0);
      }
    } else {
      if (exp2) {
        hipLaunchKernelGGL((flash_combine_kernel<true, 1>), dim3(n, n_head), dim3(kCT), 0, st, po,
                           pm, out, nsp, ptok, n_head, b0);
      } else {
        hipLaunchKernelGGL((flash_combine_kernel<false, 1>), dim3(n, n_head), dim3(kCT), 0, st, po,
                           pm, out, nsp, ptok, n_head, b0);
      }
    }
  }
  AFF_HIP_CHECK(hipGetLastError());
}

void mqa_attend_flash_hip(const void* q, const void* raw, const void* comp,
                          const uint8_t* allowed, const uint32_t* n_comp_v, uint32_t n_comp1,
                          const float* sinks, float* out, uint32_t b0, uint32_t n, uint32_t /*nb*/,
                          uint32_t pos0, uint32_t sliding, uint32_t ring, uint32_t max_comp,
                          uint32_t n_head, float scale, void* stream, bool q_bf16,
                          const FlashSplit* split, uint32_t n_comp_hint, const uint32_t* adm,
                          uint32_t adm_stride, uint32_t raw_floor, const float* q_scales,
                          uint32_t flat_win, uint32_t flat_raw0) {
  mqa_attend_flash_impl(q, raw, comp, allowed, n_comp_v, n_comp1, sinks, out, b0, n, pos0, sliding,
                        ring, max_comp, n_head, scale, stream, q_bf16, split, n_comp_hint, adm,
                        adm_stride, raw_floor, q_scales, flat_win, flat_raw0, nullptr);
}

void mqa_attend_flash_dynpos_hip(const void* q, const void* raw, const void* comp,
                                 const uint8_t* allowed, const uint32_t* n_comp_v,
                                 uint32_t n_comp1, const float* sinks, float* out, uint32_t b0,
                                 uint32_t n, uint32_t /*nb*/, uint32_t pos0, uint32_t sliding,
                                 uint32_t ring, uint32_t max_comp, uint32_t n_head, float scale,
                                 void* stream, bool q_bf16, const FlashSplit* split,
                                 uint32_t n_comp_hint, const uint32_t* adm, uint32_t adm_stride,
                                 uint32_t raw_floor, const float* q_scales, uint32_t flat_win,
                                 uint32_t flat_raw0, const uint32_t* dyn_draft) {
  mqa_attend_flash_impl(q, raw, comp, allowed, n_comp_v, n_comp1, sinks, out, b0, n, pos0, sliding,
                        ring, max_comp, n_head, scale, stream, q_bf16, split, n_comp_hint, adm,
                        adm_stride, raw_floor, q_scales, flat_win, flat_raw0, dyn_draft);
}

}  // namespace aff
