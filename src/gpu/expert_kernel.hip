#include "gpu/expert_kernel_hip.h"
#include "gpu/hip_common.h"
#include "gpu/device_math.h"
#include "gpu/wmma.h"
#include "format/aff_format.h"
#include "ui/log.h"
#include <hip/hip_cooperative_groups.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace aff {

// Defined near expert_planes_are_colgroup_major, at the bottom with the other host entry points.
static inline void aff_tr_guard(const char* who);

namespace {

// A pointer loaded out of a struct in device memory is generic, so it compiles to `flat_*`: no
// SGPR-base addressing, and a wait on the LDS counter as well as the memory one. Casting to
// address_space(1) asserts what is already true — these never point at LDS. `__restrict__` cannot
// do this; it promises non-aliasing, not an address space.
//
// Device pass only: on the host `uint4` is a class whose assignment cannot bind an addrspace(1)
// object, and the qualifier means nothing there anyway.
#ifdef __HIP_DEVICE_COMPILE__
#define AFF_GLOBAL __attribute__((address_space(1)))
#define AFF_CONST  __attribute__((address_space(4)))
#else
#define AFF_GLOBAL
#define AFF_CONST
#endif
template <class T>
__device__ __forceinline__ const AFF_GLOBAL T* as_global(const T* p) {
  return (const AFF_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ AFF_GLOBAL T* as_global_mut(T* p) {
  return (AFF_GLOBAL T*)p;
}

// address_space(4) is CONSTANT; on AMDGPU it shares the flat aperture with global, so the cast is
// free. It promises the load is invariant for the dispatch, which lets a wave-uniform address become
// one `s_load_*` through the scalar cache instead of 32 lanes of `global_load_*`.
//
// Only sound when nothing in the same dispatch writes those bytes. Every use here reads an
// activation a previous kernel produced, and a kernel boundary invalidates K$.
template <class T>
__device__ __forceinline__ const AFF_CONST T* as_const(const T* p) {
  return (const AFF_CONST T*)p;
}

__device__ __forceinline__ const void* uniform_ptr(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
  const uint64_t u = (uint64_t)(uintptr_t)p;
  const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)u);
  const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(u >> 32));
  return (const void*)(uintptr_t)(((uint64_t)hi << 32) | lo);
#else
  return p;
#endif
}

__device__ __forceinline__ void s_prefetch_data_u(const void* p, int len) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && __has_builtin(__builtin_amdgcn_s_prefetch_data)
  __builtin_amdgcn_s_prefetch_data(uniform_ptr(p), len);
#else
  (void)p; (void)len;
#endif
}

// Targeted LDS wait for wave-local staging without draining unrelated VMEM/scalar/store counters.
__device__ __forceinline__ void s_wait_ds_only() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_s_waitcnt(0);
#endif
}

// Intra-wave LDS synchronization without a cross-wave s_barrier: waits for this wave's DS queue
// to drain to LDS and prevents compiler reordering across the wave boundary.
__device__ __forceinline__ void wave_lds_barrier() {
  s_wait_ds_only();
  __builtin_amdgcn_wave_barrier();
}

// `threadIdx.x / kWave` is constant across a wave, but LLVM's divergence analysis does not know the
// wave size and calls the quotient divergent, so everything derived from it lands in VGPRs.
// readfirstlane asserts what is true for one instruction, after which the loop bounds and the
// activation address are scalar.
__device__ __forceinline__ uint32_t wave_uniform(uint32_t v) {
#ifdef __HIP_DEVICE_COMPILE__
  return (uint32_t)__builtin_amdgcn_readfirstlane((int)v);
#else
  return v;
#endif
}

// 128-column-aligned Split-K=4 column slice bounds [c_beg, c_end) for slice `sk` in 0..3.
__device__ __forceinline__ void splitk_col_range(uint32_t cols, uint32_t sk,
                                                 uint32_t& c_beg, uint32_t& c_end) {
  const uint32_t n_kb = cols >> 7;
  const uint32_t kb_per = (n_kb + 3u) >> 2;
  const uint32_t kb0 = sk * kb_per;
  const uint32_t kb1 = kb0 + kb_per;
  c_beg = (kb0 < n_kb ? kb0 : n_kb) << 7;
  c_end = (kb1 < n_kb ? kb1 : n_kb) << 7;
}

// Work decomposition: one wave per output row, each lane owning a contiguous run of 16-weight
// blocks. Splitting by block rather than by column keeps every lane's start byte-aligned, since a
// lane's codes span bpl*40 bits (= bpl*5 bytes) and its scales bpl*6 bits. Both cols=4096 and
// cols=2048 land on byte boundaries, so no lane pays a cross-byte shift chain to find its data, and
// the wave's 32 lanes sweep one row in a single contiguous span.

// Pointer tables travel as kernel arguments rather than through device memory: a table in VRAM would
// need an allocation, a synchronous copy and a sync on the critical path, which the decode path
// cannot afford at fourteen small launches an FFN. A full batch is a few hundred bytes, comfortably
// inside the kernel argument budget.
constexpr int kMaxBatch = 32;
struct BatchPtrs {
  const uint8_t*  data[kMaxBatch];
  const uint8_t*  scales[kMaxBatch];
  const uint16_t* rscales[kMaxBatch];
  const float*    xs[kMaxBatch];
  float           w[kMaxBatch];
  // Only the SPLIT-output form uses this: one destination a matrix, rather than every matrix
  // accumulating into one y. See expert_gemv_split_hip.
  float*          ys[kMaxBatch];
};

constexpr int kWavesPerBlock = 8;                       // 8 waves x 32 lanes = 256 threads
constexpr int kThreads = kWavesPerBlock * kWave;
constexpr int kMaxCols = 4096;                          // LDS staging for the activation

// Truncation, which for a value that came out of an f32 accumulator is what every other bf16 store
// in this engine does — see wmma::f32_to_bf16.
__device__ inline uint16_t f32_to_bf16_dev(float f) {
  uint32_t u; __builtin_memcpy(&u, &f, 4);
  return (uint16_t)(u >> 16);
}

__device__ inline float bf16_to_f32_dev(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  return __uint_as_float(u);
}

// Sums `v` across a wave32. Explicit width — a width-less shuffle silently means "whatever the
// wave is", and this kernel is only correct at 32.
__device__ inline float wave_reduce_add(float v) {
  return aff::wave_reduce_add_dpp(v);
}

// SwiGLU over EVERY expert's intermediate in one launch. The scratch layout is
// [expert][gate|up][inter], so gate for expert k sits at 2*k*inter and up at (2*k+1)*inter — a
// single flat index maps onto it, and n_experts launches collapse to one.
__global__ __launch_bounds__(256) void swiglu_all_kernel(float* __restrict__ scratch,
                                                       uint32_t n_experts, uint32_t inter,
                                                       aff::FastDivU32 inter_fd, float limit) {
  const uint32_t total = n_experts * inter;
  for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t < total;
       t += gridDim.x * blockDim.x) {
    uint32_t i = 0u;
    const uint32_t k = aff::fast_div_u32(t, inter_fd, &i);
    float* g = scratch + (size_t)(2 * k) * inter + i;
    const float* u = scratch + (size_t)(2 * k + 1) * inter + i;
    float gv = *g, uv = *u;
    if (limit > 0.0f) {
      gv = fminf(gv, limit);
      uv = fminf(limit, fmaxf(-limit, uv));
    }
    *g = (gv / (1.0f + expf(-gv))) * uv;
  }
}

// A lane's run is contiguous and byte-aligned by construction, so it is pulled in whole rather than
// assembled from byte loads, and extraction happens in registers. The 40-bit code window never
// straddles three dwords: bit offset b*40 is 0, 8, 16 or 24 mod 32, and 64 - 24 = 40.
constexpr int kMaxCodeWords = 10;               // 40 bytes, the cols=4096 case
constexpr int kMaxFieldBytes = 6;

// Four independent partial sums rather than one: a single accumulator makes every FMA wait on the
// previous, and this kernel is far from both the bandwidth and the fp32 wall, so that serial
// dependency is the limit. Costs a ~1e-7 change in summation order.

// Coalesced staging. Lane l owns blocks [l*bpl, (l+1)*bpl), so reading them directly gives 32 lanes
// a 40-byte stride and the wave touches a whole row to consume a tenth of it. Separating how the row
// is READ from who OWNS which block fixes that: lane l takes dword l, l+32, l+64 into LDS, then
// reads its own blocks back out. `x` moves out of LDS to pay for it — every wave reads it, so it
// stays hot in L1.

// The batched form: one expert, T token columns, one pass over the weights. A GEMV called once per
// token re-reads each selected expert tens of times over a prefill chunk; this reads it once.
//
// The lane mapping stays the GEMV's, because that is what makes the code loads coalesce: lane =
// column slice, but each lane carries T accumulators and each decoded weight multiplies into all T.
// It amortises the DECODE, not the load.
//
// `x` is [cols][T] dim-major and compact, so the caller gathers the expert's token columns out of
// the chunk arena first; that gather is small against the weight re-reads it removes. `y` is
// [rows][T] and accumulated into, so several experts can share an output tile. blockIdx.y selects
// one of up to two matrices sharing `x` — gate and up are exactly that pair.
// ---- the W8A8 expert GEMM ---------------------------------------------------------------------
//
// The scalar kernel was activation bound, not weight bound: one wave owned one output row and its
// lanes re-read the whole [cols][T] tile per row. A 16x16 WMMA tile reuses each activation sixteen
// times.
//
// Three scales sit on a weight: a 4-bit scale per 16-column block, a codebook variant per the same
// block, and a bf16 rscale per row. Left as they are, the block scale varies per row and every 16
// columns, forcing an accumulator flush at every WMMA K-step. Expanding the codebook to absorb the
// 4-bit scale removes that:
//
//   s_lut[(variant*16 + scale4)*32 + code]  ->  two E4M3 bytes, the pair that code addresses
//
// Decoding a pair is then one LDS lookup and no arithmetic. The row rscale is constant along K so it
// applies once in the epilogue, and only the activation scale folds at the 128-column boundary.
// E4M3 carries 4 significant bits, so the table adds error on top of the code; bench/expert_wmma.hip
// measures it against an exact CPU reference rather than assuming it is dominated.
//
// MT (M tiles a wave owns) is a template parameter because the accumulators cost 2*MT*NT*8 VGPRs.
// More waves a SIMD is not automatically better: halving MT doubles the block count, and every block
// rebuilds the LUT and re-stages the activation tile. That per-block overhead can outweigh the
// occupancy. MT=2 also gives a wave two independent WMMA chains, which matters most at nt=16 where
// there is only one N tile.
//
// RDNA4 does not co-issue VALU with WMMA, so the code extraction and LUT loads are serial with the
// matrix ops and dominate the K loop. Staging decoded granules through `d[][]` before storing is
// deliberate — it lets all the LUT loads issue before any is consumed. Everything except the decode
// is shared between the formats below, so an A/B measures the decode and nothing else.
enum : uint32_t {
  kFmtPair16 = 0,   // shipped: 5-bit pair codes, 4 variants x 16 integer scales folded in (4 KB)
  kFmtQuad4  = 4,   // 10-bit quad codes, 4 variants (16 KB)
  kFmtQuad8  = 8,   // 10-bit quad codes, 8 variants (32 KB)
  // 10-bit quad codes, 4 variants, and the field's sixth bit negates the block. Three scale bits
  // plus two variant bits is five of six; spending the spare bit on a sign buys an extra bit of
  // codebook, since a symmetric fit otherwise stores the negative of half its entries. Costs one
  // `^` on the dword the scale already adds to. kFmtQuad4 is its no-sign control.
  kFmtQuad4S = 5,
  // The LUT competes with the activation staging for the WGP's 128 KB of LDS, so a wider table costs
  // blocks per WGP. Two variants is the largest table that still fits four blocks, which is why it
  // is the one that gets the decode saving without paying occupancy for it. The field bit the second
  // variant no longer needs goes to ROT2 below.
  kFmtQuad2S = 6,   // 10-bit quads, 2 variants, sign, and a 2-byte rotate. 8 KB.
};
constexpr bool     fmt_is_quad(uint32_t f) {
  return f == kFmtQuad4 || f == kFmtQuad8 || f == kFmtQuad4S || f == kFmtQuad2S;
}
constexpr uint32_t fmt_variants(uint32_t f) {
  return f == kFmtQuad4S ? 4u : f == kFmtQuad2S ? 2u : f;
}
constexpr bool     fmt_has_sign(uint32_t f) { return f == kFmtQuad4S || f == kFmtQuad2S; }
// The sixth field bit, only where the variant does not need it: it rotates the decoded quad by two
// bytes, so (a,b,c,d) also spells (c,d,a,b). Weights within a row have no positional structure, so a
// codebook fitted to them holds both orderings anyway; this bit reclaims one of the two copies for a
// single v_alignbit and no extra LDS.
constexpr bool     fmt_has_rot2(uint32_t f) { return f == kFmtQuad2S; }
constexpr uint32_t kEWaves = 4, kEThreads = kEWaves * kWave;
constexpr uint32_t kEK = 64;           // columns staged per iteration = bytes per LDS row
// 8-byte XOR LDS swizzle for Q2 and MXFP4 (`kEMxPitch = 64u`): 8 qwords/row gives two row-parity
// phases (`row * 8 mod 16` in {0, 8}), so XORing `qcol` by `(row >> 1) & 7u` maps each 16-row
// tile across all 32 banks with zero bank conflicts for both half-waves (`lanes 0..15`, `16..31`)
// and saves 1-2.5 KiB LDS/CTA vs `kEPitch = 72`.
constexpr uint32_t kEMxPitch = 64u;

// Single-buffer the A stage to cross an occupancy step. Compile-time so the two arms differ in the
// kernel and nowhere else; see the note at the LDS declarations for why it is legal and what it
// costs. -DAFF_ESINGLE_A=0 to measure the other arm.
#ifndef AFF_ESINGLE_A
#define AFF_ESINGLE_A 1
#endif
constexpr bool kSingleAWanted = AFF_ESINGLE_A != 0;
#ifndef AFF_EXPERT_HALFTR_DEDUP
#define AFF_EXPERT_HALFTR_DEDUP 0
#endif
constexpr bool kHalfTrDedup = (AFF_EXPERT_HALFTR_DEDUP != 0) && ((kWave % 2u) == 0u);
// LDS a WGP holds, so blocks a WGP = kWgpLds / bytes a block. 128 KiB is RDNA's, and this has to be
// a literal because the occupancy predicate below it is constexpr — a device query cannot pick a
// template arm. An architecture with a different LDS budget needs this changed by hand.
constexpr uint32_t kWgpLds = 128u * 1024u;

__device__ __forceinline__ uint32_t e4m3_pack2(float a, float b) {
  int p = 0;
  p = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, p, false);
  return (uint32_t)p & 0xffffu;
}

__device__ __forceinline__ uint32_t mxfp4_lds_off(uint32_t row, uint32_t k) {
  return row * kEMxPitch + (((k >> 3) ^ ((row >> 1) & 7u)) << 3);
}

// NOT `__restrict__` on `lds`, and that is load-bearing under kSingleA. A noalias scope on the LDS
// pointer licenses hoisting a later store to s_a above these loads, and under kSingleA the next
// half's staging is exactly such a store to the rows these loads read. Dropping the qualifier denies
// that reorder while still letting the compiler hoist stage_a's global loads above the MMA — a
// different address space, so no aliasing question — which is the prefetch the single-buffered arm
// depends on. A memory-clobber asm would block both.
__device__ __forceinline__ wmma::i2v load_efrag_mx(const uint8_t* lds, uint32_t row0,
                                                   uint32_t k0, uint32_t lane) {
  const uint32_t row = row0 + wmma::frag_c(lane);
  const uint32_t k = k0 + wmma::frag_k0(lane);
  const uint2 v = *(const uint2*)(lds + mxfp4_lds_off(row, k));
  wmma::i2v f;
  f[0] = (int)v.x;
  f[1] = (int)v.y;
  return f;
}

// One block per (row tile, expert). One expert at kEM=128 is only a handful of blocks, which leaves
// most of the card idle, so batching the experts into one launch is not a launch-count optimisation
// — it is what fills the grid.
//
// TR — the weight planes are colgroup-major, `[c0/kEK][row][bytes]` instead of row-major
// `[row][block]`. Same bytes, only the order differs. Row-major puts a thread's code bytes a whole
// row stride from its neighbour's, so a wave asks for 32 scattered partial cache lines and gets a
// fraction of streaming bandwidth. Colgroup-major makes those spans adjacent, and the read then
// lands on the plain-stream ceiling. Widening the scattered read instead does not close the gap:
// the request size was never the problem, the addressing was.
template <uint32_t NT, uint32_t MT, uint32_t FMT, bool TR>
constexpr int expert_gemm_min_waves() {
  if constexpr (kSingleAWanted) {
    if constexpr (NT == 2u && MT == 2u && FMT == kFmtQuad2S) return 6;
    if constexpr (NT == 4u && MT == 2u && FMT == kFmtQuad2S) return 5;
  } else {
    if constexpr (NT == 2u && MT == 2u && FMT == kFmtQuad2S) return 4;
    if constexpr (NT == 4u && MT == 2u && FMT == kFmtQuad2S && !TR) return 3;
  }
  return 1;
}

template <uint32_t NT, uint32_t MT, uint32_t FMT, bool TR>
constexpr int expert_gemm_max_waves() {
  if constexpr (kSingleAWanted) {
    if constexpr (NT == 2u && MT == 2u && FMT == kFmtQuad2S) return 6;
    if constexpr (NT == 4u && MT == 2u && FMT == kFmtQuad2S) return 5;
  } else {
    if constexpr (NT == 2u && MT == 2u && FMT == kFmtQuad2S) return 4;
    if constexpr (NT == 4u && MT == 2u && FMT == kFmtQuad2S && !TR) return 3;
  }
  return 16;
}

template <uint32_t NT, uint32_t MT, uint32_t FMT, bool DIRECT_B>
constexpr bool expert_gemm_is_single_a() {
  constexpr uint32_t kEM = kEWaves * MT * 16u;
  constexpr uint32_t kLutW = (FMT == kFmtPair16) ? 1024u : fmt_variants(FMT) * 1024u;
  constexpr uint32_t kASz = kEM * kEMxPitch;
  constexpr uint32_t kBSz = NT * 16u * kEMxPitch;
  constexpr uint32_t kLdsRest =
      kLutW * 4u + (DIRECT_B ? 0u : (2u * kBSz + NT * 16u * 4u));
  return kSingleAWanted &&
         kWgpLds / (kLdsRest + kASz) > kWgpLds / (kLdsRest + 2u * kASz);
}

constexpr uint32_t kExpertGemmZOuterFlag = 1u;
constexpr uint32_t kExpertGemmSlotMajorFlag = 2u;

template <uint32_t NT, uint32_t MT, bool HasRscales>
__device__ __forceinline__ void expert_wmma_store_epilogue(
    const wmma::f8v (&out)[MT][NT], void* __restrict__ y,
    const uint16_t* __restrict__ rscales, float wscale, uint32_t m0, uint32_t wave,
    uint32_t lane, uint32_t tok0, uint32_t nt, uint32_t rows, uint32_t yld,
    int y_bf16, bool y_slot_major) {
  if (y_slot_major) {
    const uint32_t h_lane = lane >> 4;
    const bool aligned16 = ((((uintptr_t)y & 15u) == 0u) && ((rows & 7u) == 0u));
#pragma unroll
    for (uint32_t i = 0u; i < MT; ++i) {
      const uint32_t r0 = m0 + (wave * MT + i) * 16u + h_lane * 8u;
      if (r0 >= rows) continue;
      float rs[HasRscales ? 8u : 1u];
      if constexpr (HasRscales) {
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
          const uint32_t row = r0 + q;
          rs[q] = (row < rows)
                      ? (bf16_to_f32_dev(aff::load_nt<true>(&as_global(rscales)[row])) * wscale)
                      : 0.0f;
        }
      }
      if (y_bf16 && aligned16 && (r0 + 8u <= rows)) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
          const uint32_t t = tok0 + j * 16u;
          if (t >= nt) continue;
          uint32_t pk[4];
#pragma unroll
          for (uint32_t p = 0u; p < 4u; ++p) {
            float s0 = wscale, s1 = wscale;
            if constexpr (HasRscales) {
              s0 = rs[2u * p + 0u];
              s1 = rs[2u * p + 1u];
            }
            const float v0 = out[i][j][2u * p + 0u] * s0;
            const float v1 = out[i][j][2u * p + 1u] * s1;
            pk[p] = (uint32_t)f32_to_bf16_dev(v0) | ((uint32_t)f32_to_bf16_dev(v1) << 16);
          }
          *(AFF_GLOBAL aff::aff_u32x4*)((AFF_GLOBAL uint16_t*)y + (size_t)t * rows + r0) =
              aff::aff_u32x4{pk[0], pk[1], pk[2], pk[3]};
        }
      } else {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
          const uint32_t t = tok0 + j * 16u;
          if (t >= nt) continue;
#pragma unroll
          for (uint32_t q = 0u; q < 8u; ++q) {
            const uint32_t row = r0 + q;
            if (row >= rows) continue;
            float s = wscale;
            if constexpr (HasRscales) s = rs[q];
            const float v = out[i][j][q] * s;
            if (y_bf16) ((AFF_GLOBAL uint16_t*)y)[(size_t)t * rows + row] = f32_to_bf16_dev(v);
            else        ((AFF_GLOBAL float*)y)[(size_t)t * rows + row] = v;
          }
        }
      }
    }
    return;
  }

#pragma unroll
  for (uint32_t i = 0u; i < MT; ++i)
#pragma unroll
    for (uint32_t q = 0u; q < 8u; ++q) {
      const uint32_t row = m0 + (wave * MT + i) * 16u + wmma::acc_row(lane, q);
      if (row >= rows) continue;
      float rs = wscale;
      if constexpr (HasRscales) {
        rs = bf16_to_f32_dev(aff::load_nt<true>(&as_global(rscales)[row])) * wscale;
      }
#pragma unroll
      for (uint32_t j = 0u; j < NT; ++j) {
        const uint32_t t = tok0 + j * 16u;
        if (t >= nt) continue;
        const float v = out[i][j][q] * rs;
        if (y_bf16) ((AFF_GLOBAL uint16_t*)y)[(size_t)row * yld + t] = f32_to_bf16_dev(v);
        else        ((AFF_GLOBAL float*)y)[(size_t)row * yld + t] = v;
      }
    }
}

template <uint32_t NT, uint32_t MT, uint32_t FMT, bool TR, bool BUF_V2, bool DIRECT_B,
          bool HALFTR_DEDUP = kHalfTrDedup, bool LOWM_BCAST = false, bool SPLITK = false>
__device__ __forceinline__ void expert_gemm_wmma_body(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, const float* __restrict__ cb,
    float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2, uint32_t allow_cache_pooled,
    uint32_t z_outer, uint32_t* s_lut, uint8_t* s_a_all,
    [[maybe_unused]] uint8_t* s_b_all, [[maybe_unused]] uint32_t* s_tok,
    [[maybe_unused]] float* splitk_partial = nullptr,
    [[maybe_unused]] uint32_t splitk_stride_t = 0u) {
  static_assert(!DIRECT_B || NT == 1u, "Q2 DIRECT_B requires NT == 1");
  static_assert(!LOWM_BCAST || (NT == 1u && MT == 1u && !DIRECT_B && FMT == kFmtQuad2S && TR),
                "Q2 LOWM_BCAST requires NT=1, MT=1, !DIRECT_B, kFmtQuad2S, TR");
  static_assert(!SPLITK || (NT == 1u && MT == 1u && !DIRECT_B && FMT == kFmtQuad2S && TR),
                "Q2 SPLITK requires NT=1, MT=1, !DIRECT_B, kFmtQuad2S, TR");
  constexpr uint32_t kEM = kEWaves * MT * 16u;     // weight rows a block owns
  // Threads that cooperate on ONE row of the weight, and how many 16-column blocks each decodes.
  // At MT=2 the block owns 128 rows and there is one thread per row decoding all four; at MT=1 it
  // owns 64 and two threads split them. Both cover the same kEK columns.
  constexpr uint32_t kETPR = kEThreads / kEM;
  constexpr uint32_t kEBPT = (kEK / 16u) / kETPR;
  static_assert(kEThreads % kEM == 0u && (kEK / 16u) % kETPR == 0u, "A staging does not divide");
  [[maybe_unused]] const bool z_outer_on = (z_outer & kExpertGemmZOuterFlag) != 0u;
  [[maybe_unused]] const bool y_slot_major = (z_outer & kExpertGemmSlotMajorFlag) != 0u;
  [[maybe_unused]] const uint32_t sk = SPLITK ? (blockIdx.z & 3u) : 0u;
  [[maybe_unused]] const uint32_t sk_mat = SPLITK ? (blockIdx.z >> 2) : 0u;
  const ExpertTile tile = SPLITK
      ? ((tiles2 && sk_mat) ? tiles2[blockIdx.y] : tiles[blockIdx.y])
      : (z_outer_on
             ? ((tiles2 && blockIdx.y) ? tiles2[blockIdx.z] : tiles[blockIdx.z])
             : ((tiles2 && blockIdx.z) ? tiles2[blockIdx.y] : tiles[blockIdx.y]));
  // AN EMPTY TILE IS A PAD, AND IT COSTS A RETURN.
  //
  // The grid's y/z extent is the number of tiles, which is a fact about ROUTING — how many distinct
  // experts a dispatch touched. A host that has not seen the routing cannot know it, so the
  // device-built dispatch launches the worst case and fills the surplus with `nt = 0`. Cheaper than
  // it looks: falling through would rebuild the whole LDS codebook and walk every column to store
  // nothing, since the epilogue writes `t < nt` and there is no such `t`. So this is not a new
  // behaviour, only an early one — the padded tile was always a no-op, and this makes it a fast one.
  if (!tile.nt) return;
  const uint8_t* __restrict__ data = tile.data;
  const uint8_t* __restrict__ fields = tile.fields;
  const uint16_t* __restrict__ rscales = tile.rscales;
  const uint32_t* __restrict__ tok = tile.tok;
  void* __restrict__ y = tile.y;
  const uint32_t nt = tile.nt;
  const uint32_t raw_ld = tile.ld;
  const bool cache_pooled =
      (allow_cache_pooled != 0u) && ((raw_ld & 0x80000000u) != 0u);
  const uint32_t clean_ld = raw_ld & 0x7fffffffu;
  const uint32_t yld = clean_ld ? clean_ld : nt;   // one shared arena, or this tile's own block
  constexpr uint32_t kLutW =
      FMT == kFmtPair16 ? 1024u : fmt_variants(FMT) * 1024u;
  constexpr uint32_t kASz = kEM * kEMxPitch;
  [[maybe_unused]] constexpr uint32_t kBSz = NT * 16u * kEMxPitch;
  constexpr bool kSingleA = expert_gemm_is_single_a<NT, MT, FMT, DIRECT_B>();

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u), wave = tid / kWave;
  const uint32_t m0 = blockIdx.x * kEM;
  const uint32_t code_bytes_row = cols / 2u * 5u / 8u;
  const uint32_t field_bytes_row = cols / 16u * 6u / 8u;
  const uint32_t sc_cols = cols >> 7;

  // The expanded codebook, strided so it does not depend on the block size. A fixed trip count here
  // was sized for 256 threads and silently built only half the table when the block became 128.
  if constexpr (fmt_is_quad(FMT)) {
    // Nothing to compute: the 4-wide codebook is stored as packed E4M3 quads, so this is a dword
    // copy of coalesced L2 reads and no VALU. Building the entries from floats instead would be
    // thousands of codebook loads and converts in every block, and per-block table cost is exactly
    // what the MT choice above turns on.
    const auto* cb4 = (const AFF_GLOBAL uint32_t*)cb;
    for (uint32_t e = tid; e < kLutW; e += kEThreads) s_lut[e] = cb4[e];
  } else {
    auto* lut2 = (uint16_t*)s_lut;
    for (uint32_t e = tid; e < 2048u; e += kEThreads) {
      const uint32_t code = e & 31u, sc = (e >> 5) & 15u, var = e >> 9;
      const float f = (float)sc;
      lut2[e] = (uint16_t)e4m3_pack2(cb[var * 64u + code * 2u + 0u] * f,
                                     cb[var * 64u + code * 2u + 1u] * f);
    }
  }
  if constexpr (!DIRECT_B) {
    for (uint32_t sn = tid; sn < NT * 16u; sn += kEThreads) {
      s_tok[sn] = (sn < nt) ? (tok ? as_global(tok)[sn] : sn) : 0u;
    }
  }

  // `raw` is written before it is read on every iteration of the K loop below — the first WMMA of a
  // 128-column block produces it — so it needs no initialiser and gets none.
  wmma::f8v out[MT][NT];
  // Only the double-buffered arm carries a persistent `raw`; the kSingleA arm keeps its
  // accumulators local to a j-group inside mma_half, which is the whole point of the split.
  [[maybe_unused]] wmma::f8v raw[kSingleA ? 1u : MT][kSingleA ? 1u : NT];
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) out[i][j] = wmma::acc_zero();

  const uint32_t sm = tid / kETPR;                      // A: the row this thread decodes into
  const uint32_t sblk = (tid % kETPR) * kEBPT;          // its first 16-column block
  const uint32_t tok0 = wmma::frag_c(lane);
  const uint32_t k0_half = wmma::frag_k0(lane);
  const bool live_t = (tok0 < nt);
  const uint32_t tok_idx_0 = (DIRECT_B && live_t) ? (tok ? as_global(tok)[tok0] : tok0) : 0u;
  const AFF_GLOBAL uint8_t* const x8_row =
      DIRECT_B ? (as_global(x8) + (size_t)tok_idx_0 * cols) : nullptr;
  const AFF_GLOBAL float* const xs_row0 =
      DIRECT_B ? (as_global(xs) + (size_t)tok_idx_0 * sc_cols) : nullptr;

  // The activation scale row for each of this lane's NT token columns, hoisted out of the K loop.
  // `tok[t]` is loop-invariant, and reloading it inside the fold makes a dependent pair of global
  // loads — tok[t], then xs[tok[t]*sc_cols + kb] — so the fold stalls on a pointer chase every 128
  // columns. Dead columns (t >= nt) point at row 0 rather than branching: `stage` zeroes the B
  // fragment past `nt` so their `raw` is zero, and the epilogue does not store them.
  [[maybe_unused]] const AFF_GLOBAL float* xrow[DIRECT_B ? 1u : NT];
  if constexpr (!DIRECT_B) {
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
      const uint32_t t = tok0 + j * 16u;
      xrow[j] = as_global(xs) +
                (t < nt ? (size_t)(tok ? as_global(tok)[t] : t) * sc_cols : (size_t)0);
    }
  }

  // Everything that fills one LDS buffer, so the loop can call it for the NEXT column block while
  // the WMMA below still reads the current one. A and B are SEPARATE lambdas because under kSingleA
  // they no longer belong at the same point in the loop: B still stages a block ahead, A cannot.
  // ---- THE WEIGHT PLANES ARE READ ONCE AND NEVER AGAIN --------------------------------------------
  //
  // grid.x partitions the rows and grid.y the tiles, so within a launch every (row, column group) of
  // every expert is staged by exactly one block exactly once. Nothing re-reads it — the next launch
  // is a different expert set, and by the time this one comes round again 43 layers have gone past.
  // So caching it is pure eviction: 86 MB a layer a card flowing through an 8 MB L2, displacing the
  // activation and the codebook, which ARE reused (every tile of the layer reads the same `x8`).
  //
  // Non-temporal on the CODE and FIELD planes only, and not on `x8`/`xs`/`cb`. Caching is not
  // arithmetic, so the output hash must not move across this change.
  auto ld_nt = [](const auto* p) { return __builtin_nontemporal_load(p); };
  const bool cp_u = wave_uniform(cache_pooled ? 1u : 0u) != 0u;
  const aff::gfx12_rsrc_t rsrc_d = aff::make_gfx12_rsrc(data);
  const aff::gfx12_rsrc_t rsrc_f = aff::make_gfx12_rsrc(fields);
  // NAMED SCALARS, NOT AN ARRAY. `uint32_t cw[5]` indexed by an unrolled `bb` looks like it
  // must fold and does not — it lands in scratch and costs a double-digit percentage of the
  // kernel. Check ScratchSize in `-Rpass-analysis=kernel-resource-usage` before changing this.
  constexpr bool kWide = kETPR == 1 && kEBPT == 4;
  constexpr bool kHalfTR = TR && (kETPR == 2 && kEBPT == 2);
  constexpr bool kPrefA = kSingleA && (FMT == kFmtQuad2S) && (kWide || kHalfTR);
  using u16_ua = uint16_t __attribute__((aligned(1)));
  struct PrefA { uint32_t w0, w1, w2, w3, w4, f01, f2; };

  auto load_a_regs_mode = [&](uint32_t c0, auto cache_tag) -> PrefA {
    constexpr bool kCachePooled = decltype(cache_tag)::value;
    constexpr int kThData = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNt;
    constexpr int kThFields = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNtHt;
    auto ld_w = [&](const auto* p) {
      if constexpr (kCachePooled) return *p;
      else return __builtin_nontemporal_load(p);
    };
    PrefA p{};
    const uint32_t row = m0 + sm;
    if (row < rows) {
      if constexpr (kWide) {
        uint32_t coff = 0u, foff = 0u;
        const AFF_GLOBAL uint8_t* cp0 = nullptr;
        const AFF_GLOBAL uint8_t* fp0 = nullptr;
        if constexpr (TR) {
          const size_t g = (size_t)(c0 / kEK) * rows + row;
          if constexpr (BUF_V2) {
            coff = (uint32_t)(g * (kEK / 16u * 5u) + (size_t)sblk * 5u);
            foff = (uint32_t)(g * (kEK / 16u * 6u / 8u));
          } else {
            cp0 = as_global(data + g * (kEK / 16 * 5) + (size_t)sblk * 5);
            fp0 = as_global(fields + g * (kEK / 16 * 6 / 8));
          }
        } else {
          const uint32_t b0 = (c0 >> 4) + sblk;
          if constexpr (BUF_V2) {
            coff = (uint32_t)((size_t)row * code_bytes_row + (size_t)b0 * 5u);
            foff = (uint32_t)((size_t)row * field_bytes_row + (size_t)b0 * 6u / 8u);
          } else {
            cp0 = as_global(data + (size_t)row * code_bytes_row) + (size_t)b0 * 5;
            fp0 = as_global(fields + (size_t)row * field_bytes_row) + (size_t)b0 * 6 / 8;
          }
        }
        if constexpr (BUF_V2) {
          const aff::aff_u32x4 v4 = aff::buf_load_u32x4<kThData>(rsrc_d, coff);
          p.w0 = v4[0]; p.w1 = v4[1]; p.w2 = v4[2]; p.w3 = v4[3];
          p.w4 = aff::buf_load_u32<kThData>(rsrc_d, coff + 16u);
          const uint32_t f0 = aff::buf_load_u8<kThFields>(rsrc_f, foff);
          const uint32_t f1 = aff::buf_load_u8<kThFields>(rsrc_f, foff + 1u);
          p.f01 = f0 | (f1 << 8);
          p.f2  = aff::buf_load_u8<kThFields>(rsrc_f, foff + 2u);
        } else {
          const auto* cp32 = (const AFF_GLOBAL uint32_t*)cp0;
          p.w0 = ld_w(&cp32[0]); p.w1 = ld_w(&cp32[1]); p.w2 = ld_w(&cp32[2]);
          p.w3 = ld_w(&cp32[3]); p.w4 = ld_w(&cp32[4]);
          p.f01 = (uint32_t)ld_w((const AFF_GLOBAL u16_ua*)fp0);
          p.f2  = (uint32_t)ld_w(&fp0[2]);
        }
      } else if constexpr (kHalfTR) {
        const size_t g = (size_t)(c0 / kEK) * rows + row;
        if constexpr (HALFTR_DEDUP) {
          if (sblk == 0u) {
            if constexpr (BUF_V2) {
              const uint32_t goff = (uint32_t)(g * (kEK / 16u * 5u));
              const uint3 w3 = aff::buf_load_u32x3<kThData>(rsrc_d, goff);
              p.w0 = w3.x; p.w1 = w3.y; p.w2 = w3.z;
              const uint32_t foff = (uint32_t)(g * (kEK / 16u * 6u / 8u));
              const uint32_t f0 = aff::buf_load_u8<kThFields>(rsrc_f, foff);
              const uint32_t f1 = aff::buf_load_u8<kThFields>(rsrc_f, foff + 1u);
              p.f01 = f0 | (f1 << 8);
              p.f2  = aff::buf_load_u8<kThFields>(rsrc_f, foff + 2u);
            } else {
              const auto* g32 = (const AFF_GLOBAL uint32_t*)as_global(data + g * (kEK / 16 * 5));
              p.w0 = ld_w(&g32[0]); p.w1 = ld_w(&g32[1]); p.w2 = ld_w(&g32[2]);
              const AFF_GLOBAL uint8_t* fp0 = as_global(fields + g * (kEK / 16 * 6 / 8));
              p.f01 = (uint32_t)ld_w((const AFF_GLOBAL u16_ua*)fp0);
              p.f2  = (uint32_t)ld_w(&fp0[2]);
            }
          } else {
            if constexpr (BUF_V2) {
              const uint32_t goff = (uint32_t)(g * (kEK / 16u * 5u) + 12u);
              const uint2 w2 = aff::buf_load_u32x2<kThData>(rsrc_d, goff);
              p.w1 = w2.x; p.w2 = w2.y;
            } else {
              const auto* g32 = (const AFF_GLOBAL uint32_t*)as_global(data + g * (kEK / 16 * 5));
              p.w1 = ld_w(&g32[3]); p.w2 = ld_w(&g32[4]);
            }
          }
        } else {
          if constexpr (BUF_V2) {
            const uint32_t goff = (uint32_t)(g * (kEK / 16u * 5u) + (sblk ? 8u : 0u));
            const uint3 w3 = aff::buf_load_u32x3<kThData>(rsrc_d, goff);
            p.w0 = w3.x; p.w1 = w3.y; p.w2 = w3.z;
            if (sblk == 0u) {
              const uint32_t foff = (uint32_t)(g * (kEK / 16u * 6u / 8u));
              const uint32_t f0 = aff::buf_load_u8<kThFields>(rsrc_f, foff);
              const uint32_t f1 = aff::buf_load_u8<kThFields>(rsrc_f, foff + 1u);
              p.f01 = f0 | (f1 << 8);
              p.f2  = aff::buf_load_u8<kThFields>(rsrc_f, foff + 2u);
            }
          } else {
            const auto* g32 = (const AFF_GLOBAL uint32_t*)as_global(data + g * (kEK / 16 * 5));
            const auto* gp = g32 + (sblk ? 2u : 0u);
            p.w0 = ld_w(&gp[0]); p.w1 = ld_w(&gp[1]); p.w2 = ld_w(&gp[2]);
            if (sblk == 0u) {
              const AFF_GLOBAL uint8_t* fp0 = as_global(fields + g * (kEK / 16 * 6 / 8));
              p.f01 = (uint32_t)ld_w((const AFF_GLOBAL u16_ua*)fp0);
              p.f2  = (uint32_t)ld_w(&fp0[2]);
            }
          }
        }
      }
    }
    return p;
  };
  auto load_a_regs = [&](uint32_t c0) -> PrefA {
    if (cp_u) return load_a_regs_mode(c0, std::true_type{});
    return load_a_regs_mode(c0, std::false_type{});
  };

  auto decode_store_a = [&](uint32_t buf, uint32_t c0, const PrefA& p) {
    uint8_t* const s_a = s_a_all + (size_t)(kSingleA ? 0u : buf) * kASz;

    // ---- A: decode 32 weights (two 16-column blocks) a thread, straight into LDS as E4M3.
    {
      const uint32_t row = m0 + sm;
      uint32_t kht_w0 = p.w0;
      uint32_t kht_f24 = p.f01 | (p.f2 << 16);
      if constexpr (kHalfTR) {
        if constexpr (HALFTR_DEDUP) {
          const uint32_t w0_partner = aff::dpp_xor_lane<1u>(p.w2);
          if (sblk != 0u) kht_w0 = w0_partner;
        }
        const uint32_t f24_partner = aff::dpp_xor_lane<1u>(kht_f24);
        if (sblk != 0u) kht_f24 = f24_partner;
      }
      uint32_t d[kEBPT * 2][2];
      if (row < rows) {
        const uint32_t b0 = (c0 >> 4) + sblk;
        // This thread's kEBPT*5 code bytes, and the field byte-group covering them.
        //
        // Under TR the whole column group's kEK/16 fields are ONE aligned 3-byte unit shared by the
        // kETPR threads that split the group, so `fsh0` picks out this thread's share rather than
        // the address doing it. That retires the straddle branch at MT=1 too: at kETPR=2 a thread's
        // two 6-bit fields start 12 bits into the group, which is not a byte, but it is a shift.
        const AFF_GLOBAL uint8_t* cp0 = nullptr;
        const AFF_GLOBAL uint8_t* fp0 = nullptr;
        uint32_t fsh0 = 0;
        if constexpr (!kWide && !kHalfTR) {
          if constexpr (TR) {
            const size_t g = (size_t)(c0 / kEK) * rows + row;
            cp0 = as_global(data + g * (kEK / 16 * 5) + (size_t)sblk * 5);
            fp0 = as_global(fields + g * (kEK / 16 * 6 / 8));
            fsh0 = sblk * 6;
          } else {
            cp0 = as_global(data + (size_t)row * code_bytes_row) + (size_t)b0 * 5;
            fp0 = as_global(fields + (size_t)row * field_bytes_row) + (size_t)b0 * 6 / 8;
            fsh0 = 0;
          }
        } else if constexpr (TR) {
          fsh0 = sblk * 6;
        }

        // The two loads, widened. A thread's kEBPT blocks are consecutive and both planes are packed
        // with no per-block padding, so its share of each is one contiguous span rather than kEBPT
        // separate reads.
        //
        // Codes: 5*kEBPT contiguous bytes, dword-aligned — `crow` is 16-aligned and 5*b0 is a
        // multiple of 20 — so five dword loads. A block's 5 bytes never span more than two of them,
        // so its window is one 64-bit shift of an adjacent pair.
        //
        // Fields: b0 a multiple of 4 makes 6*b0 a multiple of 24 bits, so the group starts on a byte
        // and is exactly 3 bytes wide, which retires both the straddle branch and the one-byte plane
        // overrun it existed to avoid.
        //
        // Under TR the same five dwords are still one aligned span, so the widened load survives the
        // reorder untouched.
        const uint32_t w0 = kht_w0, w1 = p.w1, w2 = p.w2, w3 = p.w3, w4 = p.w4;
        uint32_t f24 = kht_f24;
        // Row-major reaches this only when kWide made 6*b0 a multiple of 24; TR always can, because
        // the group's three bytes are a unit by construction.
        if constexpr (!kHalfTR && !kWide && TR) {
          f24 = (uint32_t)ld_nt(&fp0[0]) | ((uint32_t)ld_nt(&fp0[1]) << 8) |
                ((uint32_t)ld_nt(&fp0[2]) << 16);
        }

#pragma unroll
        for (uint32_t bb = 0; bb < kEBPT; ++bb) {
          const uint32_t b = b0 + bb;
          uint32_t field;
          uint64_t win;                                 // 8 pairs = 40 bits at byte b*5
          if (kWide) {
            field = (f24 >> (fsh0 + bb * 6)) & 63u;
            // Bytes [5bb, 5bb+5) never span more than two dwords, and `bb` is a literal here.
            const uint32_t lo = bb == 0 ? w0 : bb == 1 ? w1 : bb == 2 ? w2 : w3;
            const uint32_t hi = bb == 0 ? w1 : bb == 1 ? w2 : bb == 2 ? w3 : w4;
            win = ((((uint64_t)hi) << 32) | lo) >> (((bb * 5) & 3u) * 8);
          } else if (kHalfTR) {
            field = (f24 >> (fsh0 + bb * 6)) & 63u;
            if (sblk == 0u) {
              win = (bb == 0u)
                        ? ((uint64_t)w0 | ((uint64_t)(w1 & 0xFFu) << 32))
                        : ((uint64_t)(w1 >> 8) | ((uint64_t)(w2 & 0xFFFFu) << 24));
            } else {
              win = (bb == 0u)
                        ? ((uint64_t)(w0 >> 16) | ((uint64_t)(w1 & 0xFFFFFFu) << 16))
                        : ((uint64_t)(w1 >> 24) | ((uint64_t)w2 << 8));
            }
          } else if (TR) {
            // MT=1: a thread owns half a group, so its span starts 10 bytes in and is only 2-byte
            // aligned. Bytes, not dwords — but the field still comes out of the group's f24.
            field = (f24 >> (fsh0 + bb * 6)) & 63u;
            const auto* cp = cp0 + (size_t)bb * 5;
            win = 0;
#pragma unroll
            for (uint32_t i = 0; i < 5; ++i) win |= (uint64_t)ld_nt(&cp[i]) << (8 * i);
          } else {
            const auto* crow = as_global(data + (size_t)row * code_bytes_row);
            const auto* frow = as_global(fields + (size_t)row * field_bytes_row);
            const uint32_t fb = b * 6;
            // The second byte is only needed when the 6-bit field straddles a byte, and reading it
            // unconditionally overruns the plane by one on the final block of the final row.
            const uint32_t fi = fb >> 3;
            const uint32_t fw = (uint32_t)frow[fi] |
                                ((fb & 7u) > 2u ? ((uint32_t)frow[fi + 1] << 8) : 0u);
            field = (fw >> (fb & 7)) & 63u;
            const auto* cp = crow + (size_t)b * 5;
            win = 0;
#pragma unroll
            for (uint32_t i = 0; i < 5; ++i) win |= (uint64_t)cp[i] << (8 * i);
          }
          // 3 variant bits pick the table, 3 scale bits become an exponent add. `sc * 0x08080808`
          // is `sc << 3` in each byte and cannot carry out of one: the largest is 7*8 = 56. It
          // lands on the PACKED dword, so it scales four weights at once whichever format built
          // them, and both pow2 paths pay exactly one v_add per four weights.
          const uint32_t add = (field & 7u) * 0x08080808u;
          if (fmt_is_quad(FMT)) {
            // Where the variant starts depends on whether the sign bit is between it and the scale.
            // The mask folds away at 8 variants, where a 6-bit field already makes `field >> 3`
            // three bits; it is here for the 4-variant instantiations.
            constexpr uint32_t kVSh = 3u + (fmt_has_sign(FMT) ? 1u : 0u) +
                                            (fmt_has_rot2(FMT) ? 1u : 0u);
            const uint32_t* tab = s_lut + ((field >> kVSh) & (fmt_variants(FMT) - 1u)) * 1024u;
            // The sign rides the same dword as the scale and cannot collide with it: the add lands
            // in bits 3-6 of each byte (exponent <= 7 by construction of the table, plus at most 7)
            // and this lands in bit 7. `(field & 8) * 0x10101010` is exactly 0x80808080 or nothing,
            // with no carry to reason about, and the compiler folds it to one v_mul_lo_u32.
            const uint32_t neg = fmt_has_sign(FMT) ? (field & 8u) * 0x10101010u : 0u;
            // A 2-byte rotate is a funnel shift of the dword with itself, and it commutes with both
            // the exponent add and the sign xor because all three act on whole bytes.
            const uint32_t rsh = (fmt_has_rot2(FMT) && (field & 16u)) ? 16u : 0u;
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
              uint32_t q = (tab[(uint32_t)((win >> (10 * i)) & 1023u)] + add) ^ neg;
              if constexpr (fmt_has_rot2(FMT)) q = __builtin_amdgcn_alignbit(q, q, rsh);
              d[bb * 2 + (i >> 1)][i & 1] = q;
            }
          } else {
            const uint16_t* tab = (const uint16_t*)s_lut + ((field >> 4) * 16u + (field & 15u)) * 32u;
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
              const uint32_t lo = tab[(uint32_t)((win >> (10 * i)) & 31u)];
              const uint32_t hi = tab[(uint32_t)((win >> (10 * i + 5)) & 31u)];
              d[bb * 2 + (i >> 1)][i & 1] = lo | (hi << 16);
            }
          }
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kEBPT * 2; ++i) { d[i][0] = 0; d[i][1] = 0; }
      }
#pragma unroll
      for (uint32_t g = 0; g < kEBPT * 2u; ++g) {
        const uint32_t k = sblk * 16u + g * 8u;
        *(uint2*)(s_a + mxfp4_lds_off(sm, k)) = make_uint2(d[g][0], d[g][1]);
      }
    }
  };

  auto stage_a = [&](uint32_t buf, uint32_t c0) {
    decode_store_a(buf, c0, load_a_regs(c0));
  };

  [[maybe_unused]] auto stage_b = [&](uint32_t buf, uint32_t c0) {
    if constexpr (!DIRECT_B) {
      uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
      // ---- B: the activation, already E4M3 and token-major, so a pure copy. Strided over
      // (token, half) for the same reason the table build is: NT*16 tokens can exceed the block.
      for (uint32_t idx = tid; idx < NT * 16u * 2u; idx += kEThreads) {
        const uint32_t sn = idx >> 1, sk = (idx & 1u) * 32u;
        const bool live = sn < nt && c0 + sk + 32u <= cols;
        uint4 v = make_uint4(0, 0, 0, 0), w = make_uint4(0, 0, 0, 0);
        if (live) {
          // One indirection: an expert owns an arbitrary subset of the chunk's tokens.
          const auto* p = as_global(x8 + (size_t)s_tok[sn] * cols + c0 + sk);
          v = *(const AFF_GLOBAL uint4*)p;
          w = *(const AFF_GLOBAL uint4*)(p + 16);
        }
        const uint2 gr[4] = {make_uint2(v.x, v.y), make_uint2(v.z, v.w), make_uint2(w.x, w.y),
                             make_uint2(w.z, w.w)};
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) {
          const uint32_t k = sk + g * 8u;
          *(uint2*)(s_b + mxfp4_lds_off(sn, k)) = gr[g];
        }
      }
    }
  };

  // The LUT is read by `stage`, so it has to be complete before the first call; the loop's own
  // barrier comes too late to cover it. When DIRECT_B or LOWM_BCAST (nt <= 2) is active, this
  // single barrier covers `s_lut` for the entire dispatch and `s_a` stays strictly wave-private.
  uint32_t c_beg = 0u, c_end = cols;
  if constexpr (SPLITK) {
    splitk_col_range(cols, sk, c_beg, c_end);
  }
  constexpr bool kCanLowM = LOWM_BCAST && (NT == 1u) && (MT == 1u) && !DIRECT_B;
  const bool use_lowm = kCanLowM && (nt <= 2u);
  aff::lds_barrier();
  if (c_beg < c_end) {
    stage_a(0, c_beg);
    if constexpr (!DIRECT_B) {
      if (!use_lowm) stage_b(0, c_beg);
    }
  }

  // One 128-column block an iteration, two staged buffers, hand-unrolled. The point is not the
  // branch: it puts the activation-scale fold at a static point, so `raw` is dead at the top of
  // every iteration and the first WMMA of a block produces it rather than accumulating into a
  // freshly zeroed copy. The half index also becomes a literal, which makes the LDS base a constant
  // offset.
  //
  // One barrier a staged buffer, not two. Past it, buffer `buf` is fully staged and `buf^1` is dead,
  // so a wave may stage the next column block and run WMMA on this one in either order, and waves
  // may sit in different halves. That is the whole point — WMMA and VALU do not co-issue within a
  // wave, so the dequant can only hide behind another wave's matrix work, and a second barrier would
  // make that impossible.
  const wmma::f8v zero8 = wmma::acc_zero();
  // Two bodies, because single-buffering s_a changes what stays live. `raw[MT][NT]` and `out[MT][NT]`
  // are eight f32 each and already pin half the wave32 register file; overlapping the staging with
  // the MMA adds enough on top to spill, which costs more than the extra wave is worth.
  //
  // The fix is where the fold sits, not how wide the groups are: with the fold after the second
  // half, `raw` spans both halves and every accumulator stays live across the stage_a that
  // overwrites s_a. Folding inside mma_half ends that span. kJG only buys headroom beyond it, and is
  // set to 2 for the register margin rather than for measured time.
  //
  // NOT BIT-IDENTICAL to the double-buffered arm, and cannot be: folding per half computes
  // `out += raw_h0*s + raw_h1*s` where the other shape computes `out += (raw_h0 + raw_h1)*s`. That
  // is a legitimate f32 reassociation, and it moves the output hash. The double-buffered body is
  // kept verbatim so arm 0 stays a fixed numeric reference.
  constexpr uint32_t kJG = (NT >= 2) ? 2u : 1u;
  auto mma_half = [&](uint32_t buf, bool init, const float (&xs_cur)[NT],
                      [[maybe_unused]] uint32_t c_half) {
    // The same fold as stage_a's, and it has to be: with one A buffer, `s_a_all + buf * kASz` at
    // buf=1 walks off the end of the array and into s_b_all. Half 1 would then read activations as
    // weights — a wrong answer, and a faster one, since the LDS really is smaller. Only the
    // reference residual catches that.
    const uint8_t* const s_a = s_a_all + (size_t)(kSingleA ? 0u : buf) * kASz;
    [[maybe_unused]] const uint8_t* const s_b =
        DIRECT_B ? nullptr : (s_b_all + (size_t)buf * kBSz);
    auto load_b_frag = [&](uint32_t j_idx, uint32_t ks) -> wmma::i2v {
      if constexpr (DIRECT_B) {
        (void)j_idx;
        wmma::i2v f{};
        if (live_t) {
          const aff::aff_u32x2 v =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_row + c_half + ks + k0_half);
          f[0] = (int)v[0];
          f[1] = (int)v[1];
        } else {
          f[0] = 0;
          f[1] = 0;
        }
        return f;
      } else {
        return load_efrag_mx(s_b, j_idx * 16u, ks, lane);
      }
    };
    if constexpr (kSingleA) {
      (void)init;
      if constexpr (NT == 4u && kJG == 2u) {
        wmma::i2v af_all[MT][kEK / wmma::kK];
#pragma unroll
        for (uint32_t ksi = 0; ksi < kEK / wmma::kK; ++ksi) {
#pragma unroll
          for (uint32_t i = 0; i < MT; ++i)
            af_all[i][ksi] = load_efrag_mx(s_a, (wave * MT + i) * 16u, ksi * wmma::kK, lane);
        }
#pragma unroll
        for (uint32_t j0 = 0; j0 < NT; j0 += kJG) {
          wmma::f8v acc[MT][kJG];
#pragma unroll
          for (uint32_t ksi = 0; ksi < kEK / wmma::kK; ++ksi) {
            const uint32_t ks = ksi * wmma::kK;
#pragma unroll
            for (uint32_t jj = 0; jj < kJG; ++jj) {
              const wmma::i2v bf = load_b_frag(j0 + jj, ks);
#pragma unroll
              for (uint32_t i = 0; i < MT; ++i)
                acc[i][jj] = wmma::mma_fp8(af_all[i][ksi], bf, ksi == 0 ? zero8 : acc[i][jj]);
            }
          }
#pragma unroll
          for (uint32_t jj = 0; jj < kJG; ++jj) {
            const float s = xs_cur[j0 + jj];
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
              for (uint32_t q = 0; q < 8; ++q)
                out[i][j0 + jj][q] = __builtin_fmaf(acc[i][jj][q], s, out[i][j0 + jj][q]);
          }
        }
      } else {
#pragma unroll
        for (uint32_t j0 = 0; j0 < NT; j0 += kJG) {
          wmma::f8v acc[MT][kJG];
#pragma unroll
          for (uint32_t ks = 0; ks < kEK; ks += wmma::kK) {
            wmma::i2v af[MT];
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i)
              af[i] = load_efrag_mx(s_a, (wave * MT + i) * 16u, ks, lane);
#pragma unroll
            for (uint32_t jj = 0; jj < kJG; ++jj) {
              const wmma::i2v bf = load_b_frag(j0 + jj, ks);
#pragma unroll
              for (uint32_t i = 0; i < MT; ++i)
                acc[i][jj] = wmma::mma_fp8(af[i], bf, ks == 0 ? zero8 : acc[i][jj]);
            }
          }
          // Folded HERE, while this group's accumulators are still the only ones live.
#pragma unroll
          for (uint32_t jj = 0; jj < kJG; ++jj) {
            const float s = xs_cur[j0 + jj];
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
              for (uint32_t q = 0; q < 8; ++q)
                out[i][j0 + jj][q] = __builtin_fmaf(acc[i][jj][q], s, out[i][j0 + jj][q]);
          }
        }
      }
    } else {
#pragma unroll
      for (uint32_t ks = 0; ks < kEK; ks += wmma::kK) {
        wmma::i2v af[MT];
#pragma unroll
        for (uint32_t i = 0; i < MT; ++i)
          af[i] = load_efrag_mx(s_a, (wave * MT + i) * 16u, ks, lane);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
          const wmma::i2v bf = load_b_frag(j, ks);
#pragma unroll
          for (uint32_t i = 0; i < MT; ++i)
            raw[i][j] = wmma::mma_fp8(af[i], bf, (init && ks == 0) ? zero8 : raw[i][j]);
        }
      }
    }
  };

  // Under kSingleA the A stage moves to after the mma_half that reads it. That is legal without a
  // cross-wave barrier only because s_a is wave-private (see the declarations); s_b keeps its
  // position when !DIRECT_B. When DIRECT_B or LOWM_BCAST (nt <= 2) is active, `wave_lds_barrier()`
  // orders intra-wave LDS writes and reads on `s_a` without stalling any other wave in the CTA.
  if constexpr (kCanLowM) {
    if (use_lowm) {
      // GL2-coherent per-lane global loads on active token lanes (tok0 < nt <= 2): avoids
      // non-coherent scalar cache (`K$`) hazards on mutable `x8`/`xs`/`tok` across concurrent
      // `st` + `hyb` streams sharing 256 B cache lines, while skipping all `s_b` LDS traffic.
      const uint32_t lowm_tid = live_t ? (tok ? as_global(tok)[tok0] : tok0) : 0u;
      const AFF_GLOBAL uint8_t* const x8_lowm = as_global(x8) + (size_t)lowm_tid * cols;
      auto mma_half_lowm = [&](uint32_t buf, float xs_v, uint32_t c_half) {
        const uint8_t* const s_a = s_a_all + (size_t)(kSingleA ? 0u : buf) * kASz;
        wmma::f8v acc;
#pragma unroll
        for (uint32_t ks = 0u; ks < kEK; ks += wmma::kK) {
          const wmma::i2v af = load_efrag_mx(s_a, wave * 16u, ks, lane);
          wmma::i2v bf;
          if (live_t) {
            const aff::aff_u32x2 v =
                *(const AFF_GLOBAL aff::aff_u32x2*)(x8_lowm + c_half + ks + k0_half);
            bf[0] = (int)v[0];
            bf[1] = (int)v[1];
          } else {
            bf[0] = 0;
            bf[1] = 0;
          }
          acc = wmma::mma_fp8(af, bf, ks == 0u ? zero8 : acc);
        }
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
          out[0][0][q] = __builtin_fmaf(acc[q], xs_v, out[0][0][q]);
        }
      };
      for (uint32_t c0 = c_beg; c0 < c_end; c0 += 128u) {
        if (c0 + 128u < c_end) {
          const uint32_t w_row = m0 + wave_uniform(wave) * (kEM / 4u);
          if (w_row < rows) {
            const size_t gn = (size_t)((c0 + 128u) / kEK) * rows + w_row;
            constexpr uint32_t kWavePrefBytes = (kEM / 4u) * (kEK / 16u * 5u);
            constexpr int cl = (int)((kWavePrefBytes + 63u) >> 6);
            s_prefetch_data_u(data + gn * (kEK / 16u * 5u), cl > 31 ? 31 : (cl > 0 ? cl : 1));
          }
        }
        wave_lds_barrier();
        const uint32_t kb = c0 >> 7;
        const float xs_v = live_t ? xrow[0][kb] : 0.0f;
        PrefA p1{};
        if (c0 + kEK < c_end) p1 = load_a_regs(c0 + kEK);
        mma_half_lowm(0u, xs_v, c0);
        if (c0 + kEK < c_end) {
          wave_lds_barrier();
          decode_store_a(1, c0 + kEK, p1);
          wave_lds_barrier();
          PrefA p0{};
          if (c0 + 128u < c_end) p0 = load_a_regs(c0 + 128u);
          mma_half_lowm(1u, xs_v, c0 + kEK);
          if (c0 + 128u < c_end) {
            wave_lds_barrier();
            decode_store_a(0, c0 + 128u, p0);
          }
        }
      }
    }
  }
  if (!use_lowm) {
  for (uint32_t c0 = c_beg; c0 < c_end; c0 += 128) {
    if constexpr (TR) {
      if (c0 + 128 < c_end) {
        const uint32_t w_row = m0 + wave_uniform(wave) * (kEM / 4u);
        if (w_row < rows) {
          const size_t gn = (size_t)((c0 + 128u) / kEK) * rows + w_row;
          constexpr uint32_t kWavePrefBytes = (kEM / 4u) * (kEK / 16u * 5u);
          constexpr int cl = (int)((kWavePrefBytes + 63u) >> 6);
          s_prefetch_data_u(data + gn * (kEK / 16u * 5u), cl > 31 ? 31 : (cl > 0 ? cl : 1));
        }
      }
    }
    if constexpr (DIRECT_B) wave_lds_barrier();
    else                    aff::lds_barrier();
    const uint32_t kb = c0 >> 7;
    float xs_cur[NT];
    if constexpr (DIRECT_B) {
      xs_cur[0] = live_t ? xs_row0[kb] : 0.0f;
    } else {
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) xs_cur[j] = xrow[j][kb];
    }
    PrefA p1{};
    if (c0 + kEK < c_end) {
      if constexpr (kPrefA) p1 = load_a_regs(c0 + kEK);
      else if constexpr (!kSingleA) stage_a(1, c0 + kEK);
      if constexpr (!DIRECT_B) stage_b(1, c0 + kEK);
    }
    mma_half(0, /*init=*/true, xs_cur, c0);
    // A tail half-block only happens if `cols` is not a multiple of 128, which no shipped shape is
    // — `sc_cols = cols >> 7` above already assumes it. The guard is a guard, not a path.
    if (c0 + kEK < c_end) {
      if constexpr (kPrefA) {
        if constexpr (DIRECT_B && kSingleA) wave_lds_barrier();
        decode_store_a(1, c0 + kEK, p1);
      } else if constexpr (kSingleA) {
        if constexpr (DIRECT_B) wave_lds_barrier();
        stage_a(1, c0 + kEK);
      }
      if constexpr (DIRECT_B) wave_lds_barrier();
      else                    aff::lds_barrier();
      PrefA p0{};
      if (c0 + 128 < c_end) {
        if constexpr (kPrefA) p0 = load_a_regs(c0 + 128);
        else if constexpr (!kSingleA) stage_a(0, c0 + 128);
        if constexpr (!DIRECT_B) stage_b(0, c0 + 128);
      }
      mma_half(1, /*init=*/false, xs_cur, c0 + kEK);
      if constexpr (kPrefA) {
        if (c0 + 128 < c_end) {
          if constexpr (DIRECT_B && kSingleA) wave_lds_barrier();
          decode_store_a(0, c0 + 128, p0);
        }
      } else if constexpr (kSingleA) {
        if (c0 + 128 < c_end) {
          if constexpr (DIRECT_B) wave_lds_barrier();
          stage_a(0, c0 + 128);
        }
      }
    }

    if constexpr (!kSingleA) {
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) {
        const float s = xs_cur[j];
#pragma unroll
        for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
          for (uint32_t q = 0; q < 8; ++q) {
            // __builtin_fmaf, not `out += raw * s`. The build carries -ffp-contract=off so a GPU
            // result stays comparable with the CPU reference, and that flag would split this into a
            // separate multiply and add. An explicit fma is not contraction, so the flag does not
            // forbid it, and it is the more accurate of the two.
            out[i][j][q] = __builtin_fmaf(raw[i][j][q], s, out[i][j][q]);
          }
      }
    }
  }
  }

  if constexpr (SPLITK) {
    const uint32_t nt_eff = (nt < splitk_stride_t) ? nt : splitk_stride_t;
    const uint32_t r0 = m0 + wave * 16u + (lane >> 4) * 8u;
    if (tok0 < nt_eff && r0 < rows) {
      const size_t slice_elems = (size_t)splitk_stride_t * rows;
      const size_t base = ((size_t)sk_mat * gridDim.y + blockIdx.y) * 4u * slice_elems +
                          (size_t)sk * slice_elems + (size_t)tok0 * rows;
      if (r0 + 8u <= rows && ((rows & 3u) == 0u)) {
        *(AFF_GLOBAL float4*)(as_global_mut(splitk_partial) + base + r0 + 0u) =
            make_float4(out[0][0][0], out[0][0][1], out[0][0][2], out[0][0][3]);
        *(AFF_GLOBAL float4*)(as_global_mut(splitk_partial) + base + r0 + 4u) =
            make_float4(out[0][0][4], out[0][0][5], out[0][0][6], out[0][0][7]);
      } else {
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
          if (r0 + q < rows) as_global_mut(splitk_partial)[base + r0 + q] = out[0][0][q];
        }
      }
    }
    return;
  }

  // The row rscale is constant along K, so it lands here and nowhere in the loop.
  expert_wmma_store_epilogue<NT, MT, true>(out, y, rscales, wscale, m0, wave, lane, tok0, nt, rows,
                                           yld, y_bf16, y_slot_major);
}

template <uint32_t NT, uint32_t MT, uint32_t FMT = kFmtPair16, bool TR = false, bool BUF_V2 = false,
          bool HALFTR_DEDUP = kHalfTrDedup, bool LOWM_BCAST = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gemm_min_waves<NT, MT, FMT, TR>()),
                                   (expert_gemm_max_waves<NT, MT, FMT, TR>()))))
#endif
__global__ __launch_bounds__(kEThreads) void expert_gemm_wmma_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, const float* __restrict__ cb,
    float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2 = nullptr,
    uint32_t allow_cache_pooled = 0u, uint32_t z_outer = 0u) {
  constexpr uint32_t kEM = kEWaves * MT * 16u;
  constexpr uint32_t kLutW = FMT == kFmtPair16 ? 1024u : fmt_variants(FMT) * 1024u;
  constexpr uint32_t kASz = kEM * kEMxPitch, kBSz = NT * 16u * kEMxPitch;
  constexpr bool kSingleA = expert_gemm_is_single_a<NT, MT, FMT, false>();
  __shared__ uint32_t s_lut[kLutW];
  alignas(16) __shared__ uint8_t s_a_all[(kSingleA ? 1u : 2u) * kASz];
  alignas(16) __shared__ uint8_t s_b_all[2u * kBSz];
  __shared__ uint32_t s_tok[NT * 16u];
  expert_gemm_wmma_body<NT, MT, FMT, TR, BUF_V2, false, HALFTR_DEDUP, LOWM_BCAST, false>(
      tiles, x8, xs, cb, wscale, rows, cols, y_bf16, tiles2, allow_cache_pooled, z_outer,
      s_lut, s_a_all, s_b_all, s_tok);
}

template <uint32_t MT, uint32_t FMT = kFmtPair16, bool TR = false, bool BUF_V2 = false,
          bool HALFTR_DEDUP = kHalfTrDedup>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gemm_min_waves<1u, MT, FMT, TR>()),
                                   (expert_gemm_max_waves<1u, MT, FMT, TR>()))))
#endif
__global__ __launch_bounds__(kEThreads) void expert_gemm_wmma_direct_b_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, const float* __restrict__ cb,
    float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2 = nullptr,
    uint32_t allow_cache_pooled = 0u, uint32_t z_outer = 0u) {
  constexpr uint32_t kEM = kEWaves * MT * 16u;
  constexpr uint32_t kLutW = FMT == kFmtPair16 ? 1024u : fmt_variants(FMT) * 1024u;
  constexpr uint32_t kASz = kEM * kEMxPitch;
  constexpr bool kSingleA = expert_gemm_is_single_a<1u, MT, FMT, true>();
  __shared__ uint32_t s_lut[kLutW];
  alignas(16) __shared__ uint8_t s_a_all[(kSingleA ? 1u : 2u) * kASz];
  expert_gemm_wmma_body<1u, MT, FMT, TR, BUF_V2, true, HALFTR_DEDUP, false, false>(
      tiles, x8, xs, cb, wscale, rows, cols, y_bf16, tiles2, allow_cache_pooled, z_outer,
      s_lut, s_a_all, nullptr, nullptr);
}

template <bool BUF_V2, bool HALFTR_DEDUP>
__global__ __launch_bounds__(kEThreads) void expert_gemm_wmma_splitk_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, const float* __restrict__ cb,
    uint32_t rows, uint32_t cols, const ExpertTile* __restrict__ tiles2,
    uint32_t allow_cache_pooled, float* __restrict__ splitk_partial,
    uint32_t splitk_stride_t) {
  constexpr uint32_t kEM = kEWaves * 16u;
  constexpr uint32_t kLutW = fmt_variants(kFmtQuad2S) * 1024u;
  constexpr uint32_t kASz = kEM * kEMxPitch, kBSz = 16u * kEMxPitch;
  constexpr bool kSingleA = expert_gemm_is_single_a<1u, 1u, kFmtQuad2S, false>();
  __shared__ uint32_t s_lut[kLutW];
  alignas(16) __shared__ uint8_t s_a_all[(kSingleA ? 1u : 2u) * kASz];
  alignas(16) __shared__ uint8_t s_b_all[2u * kBSz];
  __shared__ uint32_t s_tok[16u];
  expert_gemm_wmma_body<1u, 1u, kFmtQuad2S, true, BUF_V2, false, HALFTR_DEDUP, true, true>(
      tiles, x8, xs, cb, 1.0f, rows, cols, 0, tiles2, allow_cache_pooled, 0u,
      s_lut, s_a_all, s_b_all, s_tok, splitk_partial, splitk_stride_t);
}

template <bool HasRscales>
__global__ __launch_bounds__(128) void expert_splitk_reduce_epilogue_kernel(
    const float* __restrict__ partial, const ExpertTile* __restrict__ tiles,
    const ExpertTile* __restrict__ tiles2, float wscale, uint32_t rows,
    uint32_t stride_t, int y_bf16, bool y_slot_major) {
  const uint32_t row = blockIdx.x * 128u + threadIdx.x;
  if (row >= rows) return;
  const uint32_t tile_idx = blockIdx.y;
  const uint32_t mat = blockIdx.z;
  const ExpertTile tile = (mat && tiles2) ? tiles2[tile_idx] : tiles[tile_idx];
  const uint32_t nt = tile.nt;
  if (!nt) return;
  const uint32_t nt_eff = (nt < stride_t) ? nt : stride_t;
  const uint32_t clean_ld = tile.ld & 0x7fffffffu;
  const uint32_t yld = clean_ld ? clean_ld : nt;
  float rs = wscale;
  if constexpr (HasRscales) {
    if (tile.rscales) {
      rs = bf16_to_f32_dev(aff::load_nt<true>(&as_global(tile.rscales)[row])) * wscale;
    }
  }
  const size_t slice_elems = (size_t)stride_t * rows;
  const size_t tile_base = ((size_t)mat * gridDim.y + tile_idx) * 4u * slice_elems;
  const AFF_GLOBAL float* const p0 = as_global(partial) + tile_base + 0u * slice_elems + row;
  const AFF_GLOBAL float* const p1 = as_global(partial) + tile_base + 1u * slice_elems + row;
  const AFF_GLOBAL float* const p2 = as_global(partial) + tile_base + 2u * slice_elems + row;
  const AFF_GLOBAL float* const p3 = as_global(partial) + tile_base + 3u * slice_elems + row;
  void* const y = tile.y;
  for (uint32_t t = 0u; t < nt_eff; ++t) {
    const size_t toff = (size_t)t * rows;
    const float sum = ((p0[toff] + p1[toff]) + p2[toff]) + p3[toff];
    const float v = sum * rs;
    if (y_slot_major) {
      if (y_bf16) ((AFF_GLOBAL uint16_t*)y)[(size_t)t * rows + row] = f32_to_bf16_dev(v);
      else        ((AFF_GLOBAL float*)y)[(size_t)t * rows + row] = v;
    } else {
      if (y_bf16) ((AFF_GLOBAL uint16_t*)y)[(size_t)row * yld + t] = f32_to_bf16_dev(v);
      else        ((AFF_GLOBAL float*)y)[(size_t)row * yld + t] = v;
    }
  }
}

template <uint32_t NT, uint32_t MT>
constexpr int expert_gemm_mxfp4_min_waves() {
  if constexpr (kSingleAWanted) {
    if constexpr (NT == 2u && MT == 2u) return 10;
    if constexpr (NT == 4u && MT == 2u) return 7;
    if constexpr (NT == 8u && MT == 1u) return 6;
  }
  return 1;
}

template <uint32_t NT, uint32_t MT>
constexpr int expert_gemm_mxfp4_max_waves() {
  if constexpr (kSingleAWanted) {
    if constexpr (NT == 2u && MT == 2u) return 10;
    if constexpr (NT == 4u && MT == 2u) return 7;
    if constexpr (NT == 8u && MT == 1u) return 6;
  }
  return 16;
}

__device__ __forceinline__ float e8m0_to_f32(uint32_t e) {
  return __uint_as_float(e == 0u ? 0x00400000u : (e << 23));
}

__device__ __forceinline__ void mxfp4_unpack_8(uint32_t w, uint32_t& q0, uint32_t& q1) {
#ifdef __HIP_DEVICE_COMPILE__
  const uint32_t sel_even = w & 0x07070707u;
  const uint32_t sgn_even = (w & 0x08080808u) << 4;
  const uint32_t out_even = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_even) | sgn_even;
  const uint32_t sel_odd  = (w >> 4) & 0x07070707u;
  const uint32_t sgn_odd  = w & 0x80808080u;
  const uint32_t out_odd  = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_odd) | sgn_odd;
  q0 = __builtin_amdgcn_perm(out_odd, out_even, 0x05010400u);
  q1 = __builtin_amdgcn_perm(out_odd, out_even, 0x07030602u);
#else
  static constexpr uint8_t kFp4ToE4M3[16] = {
    0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
    0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
  };
  q0 = (uint32_t)kFp4ToE4M3[w & 0xFu] |
       ((uint32_t)kFp4ToE4M3[(w >> 4) & 0xFu] << 8) |
       ((uint32_t)kFp4ToE4M3[(w >> 8) & 0xFu] << 16) |
       ((uint32_t)kFp4ToE4M3[(w >> 12) & 0xFu] << 24);
  q1 = (uint32_t)kFp4ToE4M3[(w >> 16) & 0xFu] |
       ((uint32_t)kFp4ToE4M3[(w >> 20) & 0xFu] << 8) |
       ((uint32_t)kFp4ToE4M3[(w >> 24) & 0xFu] << 16) |
       ((uint32_t)kFp4ToE4M3[(w >> 28) & 0xFu] << 24);
#endif
}

// Deinterleaved MXFP4 unpack: each byte holds (low=n_k, high=n_{k+4}) so two v_perm_b32 ops
// directly produce q0=[n3,n2,n1,n0] and q1=[n7,n6,n5,n4] without re-interleave permutes.
__device__ __forceinline__ void mxfp4_unpack_8_deinterleaved(uint32_t w, uint32_t& q0,
                                                             uint32_t& q1) {
#ifdef __HIP_DEVICE_COMPILE__
  const uint32_t sel_lo = w & 0x07070707u;
  const uint32_t sgn_lo = (w & 0x08080808u) << 4;
  q0 = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_lo) | sgn_lo;
  const uint32_t sel_hi = (w >> 4) & 0x07070707u;
  const uint32_t sgn_hi = w & 0x80808080u;
  q1 = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, sel_hi) | sgn_hi;
#else
  static constexpr uint8_t kFp4ToE4M3[16] = {
    0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
    0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
  };
  q0 = (uint32_t)kFp4ToE4M3[w & 0xFu] |
       ((uint32_t)kFp4ToE4M3[(w >> 8) & 0xFu] << 8) |
       ((uint32_t)kFp4ToE4M3[(w >> 16) & 0xFu] << 16) |
       ((uint32_t)kFp4ToE4M3[(w >> 24) & 0xFu] << 24);
  q1 = (uint32_t)kFp4ToE4M3[(w >> 4) & 0xFu] |
       ((uint32_t)kFp4ToE4M3[(w >> 12) & 0xFu] << 8) |
       ((uint32_t)kFp4ToE4M3[(w >> 20) & 0xFu] << 16) |
       ((uint32_t)kFp4ToE4M3[(w >> 28) & 0xFu] << 24);
#endif
}

// Lossless deinterleaved MXFP4 -> BF8 (E5M2) LUT precompute + unpack with E8M0 scale fold
// (bias S=8: 2^8 folded into BF8 weight, 0x1p-8f applied once per 128-K group epilogue).
// Valid for 106 <= e <= 132: max(0x12) + ((132-106)<<2) = 0x12 + 0x68 = 0x7A < 0x80 (no carry),
// and byte 0 (nibble 0 == 0.0) is masked with 0xFFFFFF00u so it stays exact 0x00 (+0.0).
__device__ __forceinline__ void mxfp4_bf8_lut(uint32_t e, uint32_t& lut_lo, uint32_t& lut_hi) {
  const uint32_t d4 = ((e - 106u) << 2) * 0x01010101u;
  lut_lo = 0x0A080400u + (d4 & 0xFFFFFF00u);
  lut_hi = 0x12100E0Cu + d4;
}

__device__ __forceinline__ void mxfp4_unpack_8_deinterleaved_bf8_lut(
    uint32_t w, uint32_t lut_lo, uint32_t lut_hi, uint32_t& q0, uint32_t& q1) {
#ifdef __HIP_DEVICE_COMPILE__
  const uint32_t sel_lo = w & 0x07070707u;
  const uint32_t sgn_lo = (w & 0x08080808u) << 4;
  q0 = __builtin_amdgcn_perm(lut_hi, lut_lo, sel_lo) | sgn_lo;
  const uint32_t sel_hi = (w >> 4) & 0x07070707u;
  const uint32_t sgn_hi = w & 0x80808080u;
  q1 = __builtin_amdgcn_perm(lut_hi, lut_lo, sel_hi) | sgn_hi;
#else
  (void)lut_lo; (void)lut_hi; q0 = 0; q1 = 0;
#endif
}

__device__ __forceinline__ void mxfp4_unpack_8_deinterleaved_bf8(uint32_t w, uint32_t e,
                                                                 uint32_t& q0, uint32_t& q1) {
#ifdef __HIP_DEVICE_COMPILE__
  uint32_t lut_lo, lut_hi;
  mxfp4_bf8_lut(e, lut_lo, lut_hi);
  mxfp4_unpack_8_deinterleaved_bf8_lut(w, lut_lo, lut_hi, q0, q1);
#else
  static constexpr uint8_t kFp4ToBf8Base[8] = {
    0x00, 0x04, 0x08, 0x0A, 0x0C, 0x0E, 0x10, 0x12
  };
  const uint32_t d = (e - 106u) << 2;
  auto cvt = [&](uint32_t n) -> uint32_t {
    const uint32_t m = n & 7u;
    const uint32_t s = (n & 8u) << 4;
    return (m ? (kFp4ToBf8Base[m] + d) : 0u) | s;
  };
  q0 = cvt(w & 0xFu) |
       (cvt((w >> 8) & 0xFu) << 8) |
       (cvt((w >> 16) & 0xFu) << 16) |
       (cvt((w >> 24) & 0xFu) << 24);
  q1 = cvt((w >> 4) & 0xFu) |
       (cvt((w >> 12) & 0xFu) << 8) |
       (cvt((w >> 20) & 0xFu) << 16) |
       (cvt((w >> 28) & 0xFu) << 24);
#endif
}

__device__ __forceinline__ uint32_t mxfp4_sc4_lane_exp(const aff::aff_u32x4& sc4, uint32_t lane) {
  const uint32_t r = lane & 15u;
  const uint32_t w01 = (r & 4u) ? sc4[1] : sc4[0];
  const uint32_t w23 = (r & 4u) ? sc4[3] : sc4[2];
  const uint32_t w = (r & 8u) ? w23 : w01;
  return (w >> ((r & 3u) * 8u)) & 0xFFu;
}

template <uint32_t NT, uint32_t MT, bool TR = true, bool BUF_V2 = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gemm_mxfp4_min_waves<NT, MT>()),
                                   (expert_gemm_mxfp4_max_waves<NT, MT>()))))
#endif
__global__ __launch_bounds__(kEThreads) void expert_gemm_mxfp4_wmma_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2 = nullptr, uint32_t allow_cache_pooled = 0u,
    uint32_t z_outer = 0u) {
  constexpr uint32_t kEM = kEWaves * MT * 16;
  constexpr uint32_t kETPR = kEThreads / kEM;
  static_assert(kEThreads % kEM == 0 && (kEK / 16) % kETPR == 0 && (kETPR == 1u || kETPR == 2u),
                "MXFP4 A staging requires kETPR 1 or 2");
  const bool z_outer_on = (z_outer & kExpertGemmZOuterFlag) != 0u;
  const bool y_slot_major = (z_outer & kExpertGemmSlotMajorFlag) != 0u;
  const ExpertTile tile = z_outer_on
      ? ((tiles2 && blockIdx.y) ? tiles2[blockIdx.z] : tiles[blockIdx.z])
      : ((tiles2 && blockIdx.z) ? tiles2[blockIdx.y] : tiles[blockIdx.y]);
  if (!tile.nt) return;
  const uint8_t* __restrict__ data = tile.data;
  const uint8_t* __restrict__ fields = tile.fields;
  const uint32_t* __restrict__ tok = tile.tok;
  void* __restrict__ y = tile.y;
  const uint32_t nt = tile.nt;
  const uint32_t raw_ld = tile.ld;
  const bool cache_pooled =
      (allow_cache_pooled != 0u) && ((raw_ld & 0x80000000u) != 0u);
  const uint32_t clean_ld = raw_ld & 0x7fffffffu;
  const uint32_t yld = clean_ld ? clean_ld : nt;

  constexpr uint32_t kASz = kEM * kEMxPitch, kBSz = NT * 16 * kEMxPitch;
  constexpr uint32_t kLdsRest = 2u * kBSz + NT * 16u * 4u;
  constexpr bool kSingleA = kSingleAWanted &&
      kWgpLds / (kLdsRest + kASz + kEM * 2u) > kWgpLds / (kLdsRest + 2u * (kASz + kEM * 2u));
  alignas(16) __shared__ uint8_t s_a_all[(kSingleA ? 1 : 2) * kASz];
  alignas(16) __shared__ uint8_t s_b_all[2 * kBSz];
  __shared__ uint16_t s_sc_all[(kSingleA ? 1 : 2) * kEM];
  __shared__ uint32_t s_tok[NT * 16];

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
  const uint32_t m0 = blockIdx.x * kEM;
  const uint32_t ng = cols / kEK;
  const uint32_t sc_cols = (cols + 127u) >> 7;

  for (uint32_t sn = tid; sn < NT * 16u; sn += kEThreads) {
    s_tok[sn] = (sn < nt) ? (tok ? as_global(tok)[sn] : sn) : 0u;
  }

  wmma::f8v out[MT][NT];
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) out[i][j] = wmma::acc_zero();

  const uint32_t sm = tid / kETPR;
  const uint32_t half_idx = (kETPR == 1u) ? 0u : (tid & 1u);
  const uint32_t tok0 = wmma::frag_c(lane);

  constexpr bool kCacheXRow = (NT <= 4u);
  constexpr bool kCompactLoop = (NT >= 8u);
  uint32_t xrow_off[kCacheXRow ? NT : 1u];
  if constexpr (kCacheXRow) {
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
      const uint32_t t = tok0 + j * 16;
      xrow_off[j] = (t < nt) ? (tok ? as_global(tok)[t] : t) * sc_cols : 0u;
    }
  }

  const bool cp_u = wave_uniform(cache_pooled ? 1u : 0u) != 0u;
  const aff::gfx12_rsrc_t rsrc_d = aff::make_gfx12_rsrc(data);
  const aff::gfx12_rsrc_t rsrc_f = aff::make_gfx12_rsrc(fields);
  constexpr bool kWide = (kETPR == 1u);
  constexpr bool kPrefA = kSingleA && ((NT <= 2u) || (NT == 4u && TR));
  struct PrefMxfp4A {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7, sc16;
  };

  auto load_a_regs_mode = [&](uint32_t c0, auto cache_tag) -> PrefMxfp4A {
    constexpr bool kCachePooled = decltype(cache_tag)::value;
    constexpr int kThData = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNt;
    constexpr int kThFields = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNtHt;
    auto ld_w = [&](const auto* p) {
      if constexpr (kCachePooled) return *p;
      else return __builtin_nontemporal_load(p);
    };
    PrefMxfp4A p{};
    const uint32_t row = m0 + sm;
    if (row < rows) {
      const size_t g = TR ? ((size_t)(c0 / kEK) * rows + row) : ((size_t)row * ng + (c0 / kEK));
      if constexpr (kWide) {
        if constexpr (BUF_V2) {
          const uint32_t doff = (uint32_t)(g * 32u);
          const aff::aff_u32x4 v0 = aff::buf_load_u32x4<kThData>(rsrc_d, doff);
          const aff::aff_u32x4 v1 = aff::buf_load_u32x4<kThData>(rsrc_d, doff + 16u);
          p.w0 = v0[0]; p.w1 = v0[1]; p.w2 = v0[2]; p.w3 = v0[3];
          p.w4 = v1[0]; p.w5 = v1[1]; p.w6 = v1[2]; p.w7 = v1[3];
          p.sc16 = (uint32_t)aff::buf_load_u16<kThFields>(rsrc_f, (uint32_t)(g * 2u));
        } else {
          const auto* dp4 = (const AFF_GLOBAL aff::aff_u32x4*)as_global(data + g * 32u);
          const aff::aff_u32x4 v0 = ld_w(&dp4[0]);
          const aff::aff_u32x4 v1 = ld_w(&dp4[1]);
          p.w0 = v0[0]; p.w1 = v0[1]; p.w2 = v0[2]; p.w3 = v0[3];
          p.w4 = v1[0]; p.w5 = v1[1]; p.w6 = v1[2]; p.w7 = v1[3];
          p.sc16 = (uint32_t)ld_w((const AFF_GLOBAL uint16_t*)as_global(fields + g * 2u));
        }
      } else {
        if constexpr (BUF_V2) {
          const uint32_t doff = (uint32_t)(g * 32u + half_idx * 16u);
          const aff::aff_u32x4 v0 = aff::buf_load_u32x4<kThData>(rsrc_d, doff);
          p.w0 = v0[0]; p.w1 = v0[1]; p.w2 = v0[2]; p.w3 = v0[3];
          if (half_idx == 0u) {
            p.sc16 = (uint32_t)aff::buf_load_u16<kThFields>(rsrc_f, (uint32_t)(g * 2u));
          }
        } else {
          const auto* dp4 =
              (const AFF_GLOBAL aff::aff_u32x4*)as_global(data + g * 32u + half_idx * 16u);
          const aff::aff_u32x4 v0 = ld_w(&dp4[0]);
          p.w0 = v0[0]; p.w1 = v0[1]; p.w2 = v0[2]; p.w3 = v0[3];
          if (half_idx == 0u) {
            p.sc16 = (uint32_t)ld_w((const AFF_GLOBAL uint16_t*)as_global(fields + g * 2u));
          }
        }
      }
    }
    return p;
  };
  auto load_a_regs = [&](uint32_t c0) -> PrefMxfp4A {
    if (cp_u) return load_a_regs_mode(c0, std::true_type{});
    return load_a_regs_mode(c0, std::false_type{});
  };

  auto decode_store_a = [&](uint32_t buf, const PrefMxfp4A& p) {
    uint8_t* const s_a = s_a_all + (size_t)(kSingleA ? 0u : buf) * kASz;
    uint16_t* const s_sc = s_sc_all + (size_t)(kSingleA ? 0u : buf) * kEM;
    const uint32_t row = m0 + sm;
    const uint32_t kbase = half_idx * 32u;
    if (row < rows) {
      uint32_t q0, q1;
      mxfp4_unpack_8(p.w0, q0, q1);
      *(uint2*)(s_a + mxfp4_lds_off(sm, kbase + 0u)) = make_uint2(q0, q1);
      mxfp4_unpack_8(p.w1, q0, q1);
      *(uint2*)(s_a + mxfp4_lds_off(sm, kbase + 8u)) = make_uint2(q0, q1);
      mxfp4_unpack_8(p.w2, q0, q1);
      *(uint2*)(s_a + mxfp4_lds_off(sm, kbase + 16u)) = make_uint2(q0, q1);
      mxfp4_unpack_8(p.w3, q0, q1);
      *(uint2*)(s_a + mxfp4_lds_off(sm, kbase + 24u)) = make_uint2(q0, q1);
      if constexpr (kWide) {
        mxfp4_unpack_8(p.w4, q0, q1);
        *(uint2*)(s_a + mxfp4_lds_off(sm, 32u)) = make_uint2(q0, q1);
        mxfp4_unpack_8(p.w5, q0, q1);
        *(uint2*)(s_a + mxfp4_lds_off(sm, 40u)) = make_uint2(q0, q1);
        mxfp4_unpack_8(p.w6, q0, q1);
        *(uint2*)(s_a + mxfp4_lds_off(sm, 48u)) = make_uint2(q0, q1);
        mxfp4_unpack_8(p.w7, q0, q1);
        *(uint2*)(s_a + mxfp4_lds_off(sm, 56u)) = make_uint2(q0, q1);
      }
      if (half_idx == 0u) s_sc[sm] = (uint16_t)p.sc16;
    } else {
      const uint2 z2 = make_uint2(0u, 0u);
#pragma unroll
      for (uint32_t g = 0; g < 4u; ++g)
        *(uint2*)(s_a + mxfp4_lds_off(sm, kbase + g * 8u)) = z2;
      if constexpr (kWide) {
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g)
          *(uint2*)(s_a + mxfp4_lds_off(sm, 32u + g * 8u)) = z2;
      }
      if (half_idx == 0u) s_sc[sm] = 0u;
    }
  };

  auto stage_a = [&](uint32_t buf, uint32_t c0) {
    decode_store_a(buf, load_a_regs(c0));
  };

  auto stage_b = [&](uint32_t buf, uint32_t c0) {
    uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
    auto copy_half = [&](uint32_t idx) {
      const uint32_t sn = idx >> 1, sk = (idx & 1u) * 32;
      const bool live = sn < nt && c0 + sk + 32 <= cols;
      uint4 v = make_uint4(0, 0, 0, 0), w = make_uint4(0, 0, 0, 0);
      if (live) {
        const auto* p = as_global(x8 + (size_t)s_tok[sn] * cols + c0 + sk);
        v = *(const AFF_GLOBAL uint4*)p;
        w = *(const AFF_GLOBAL uint4*)(p + 16);
      }
      const uint2 gr[4] = {make_uint2(v.x, v.y), make_uint2(v.z, v.w), make_uint2(w.x, w.y),
                           make_uint2(w.z, w.w)};
#pragma unroll
      for (uint32_t g = 0; g < 4; ++g) {
        const uint32_t k = sk + g * 8;
        *(uint2*)(s_b + mxfp4_lds_off(sn, k)) = gr[g];
      }
    };
    if constexpr (kCompactLoop) {
#pragma unroll 1
      for (uint32_t idx = tid; idx < NT * 16 * 2; idx += kEThreads) copy_half(idx);
    } else {
      for (uint32_t idx = tid; idx < NT * 16 * 2; idx += kEThreads) copy_half(idx);
    }
  };

  auto prefetch_a_cg = [&](uint32_t col) {
    if constexpr (TR) {
      if (col < cols) {
        const uint32_t w_row = m0 + wave_uniform(wave) * (kEM / 4u);
        if (w_row < rows) {
          const size_t gn = (size_t)(col / kEK) * rows + w_row;
          constexpr uint32_t kWavePrefBytes = (kEM / 4u) * 32u;
          constexpr int cl = (int)((kWavePrefBytes + 63u) >> 6);
          s_prefetch_data_u(data + gn * 32u, cl > 31 ? 31 : (cl > 0 ? cl : 1));
        }
      }
    }
  };

  aff::lds_barrier();
  stage_a(0, 0);
  prefetch_a_cg(kEK);
  stage_b(0, 0);

  const wmma::f8v zero8 = wmma::acc_zero();
  constexpr uint32_t kJG = (NT == 2u || NT == 8u) ? 2u : 1u;
  constexpr bool kHoistSc = (NT > kJG);
  constexpr bool kHoistAf = (NT >= 4u);
  auto mma_half = [&](uint32_t buf, uint32_t kb, const float (&xs_cur)[kCacheXRow ? NT : 1u]) {
    const uint8_t* const s_a = s_a_all + (size_t)(kSingleA ? 0u : buf) * kASz;
    const uint16_t* const s_sc = s_sc_all + (size_t)(kSingleA ? 0u : buf) * kEM;
    const uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
    auto load_xs = [&](uint32_t j0, float (&xs_loc)[kJG]) {
      if constexpr (!kCacheXRow) {
#pragma unroll
        for (uint32_t jj = 0; jj < kJG; ++jj) {
          const uint32_t t = tok0 + (j0 + jj) * 16u;
          xs_loc[jj] = (t < nt) ? as_global(xs)[(size_t)s_tok[t] * sc_cols + kb] : 0.0f;
        }
      }
    };
    auto mma_h32 = [&](uint32_t h32) {
      float w_sc[kHoistSc ? MT : 1u][kHoistSc ? 8u : 1u];
      if constexpr (kHoistSc) {
#pragma unroll
        for (uint32_t i = 0; i < MT; ++i) {
          const uint32_t sc_base = (wave * MT + i) * 16u + (lane >> 4) * 8u;
#pragma unroll
          for (uint32_t q = 0; q < 8u; ++q) {
            const uint32_t sc16 = s_sc[sc_base + q];
            const uint32_t e = h32 == 0u ? (sc16 & 0xFFu) : (sc16 >> 8);
            w_sc[i][q] = e8m0_to_f32(e);
          }
        }
      }
      wmma::i2v af_h[kHoistAf ? MT : 1u][kHoistAf ? 2u : 1u];
      if constexpr (kHoistAf) {
#pragma unroll
        for (uint32_t kk = 0; kk < 2u; ++kk) {
          const uint32_t ks = h32 * 32u + kk * 16u;
#pragma unroll
          for (uint32_t i = 0; i < MT; ++i)
            af_h[i][kk] = load_efrag_mx(s_a, (wave * MT + i) * 16u, ks, lane);
        }
      }
      // Always unroll `j0` so `out[MT][NT]` stays register-resident with zero scratch.
#pragma unroll
      for (uint32_t j0 = 0; j0 < NT; j0 += kJG) {
        float xs_loc[kJG];
        load_xs(j0, xs_loc);
        wmma::f8v acc[MT][kJG];
#pragma unroll
        for (uint32_t kk = 0; kk < 2u; ++kk) {
          const uint32_t ks = h32 * 32u + kk * 16u;
          wmma::i2v af_loc[MT];
          if constexpr (!kHoistAf) {
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i)
              af_loc[i] = load_efrag_mx(s_a, (wave * MT + i) * 16u, ks, lane);
          }
#pragma unroll
          for (uint32_t jj = 0; jj < kJG; ++jj) {
            const wmma::i2v bf = load_efrag_mx(s_b, (j0 + jj) * 16u, ks, lane);
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i) {
              const wmma::i2v af_cur = kHoistAf ? af_h[i][kk] : af_loc[i];
              acc[i][jj] = wmma::mma_fp8(af_cur, bf, kk == 0u ? zero8 : acc[i][jj]);
            }
          }
        }
#pragma unroll
        for (uint32_t i = 0; i < MT; ++i) {
          const uint32_t sc_base = (wave * MT + i) * 16u + (lane >> 4) * 8u;
#pragma unroll
          for (uint32_t q = 0; q < 8u; ++q) {
            float ws;
            if constexpr (kHoistSc) {
              ws = w_sc[i][q];
            } else {
              const uint32_t sc16 = s_sc[sc_base + q];
              const uint32_t e = h32 == 0u ? (sc16 & 0xFFu) : (sc16 >> 8);
              ws = e8m0_to_f32(e);
            }
#pragma unroll
            for (uint32_t jj = 0; jj < kJG; ++jj) {
              const float xsv = kCacheXRow ? xs_cur[j0 + jj] : xs_loc[jj];
              const float s = ws * xsv;
              out[i][j0 + jj][q] = __builtin_fmaf(acc[i][jj][q], s, out[i][j0 + jj][q]);
            }
          }
        }
      }
    };
    if constexpr (kCompactLoop) {
#pragma unroll 1
      for (uint32_t h32 = 0; h32 < 2u; ++h32) mma_h32(h32);
    } else {
#pragma unroll
      for (uint32_t h32 = 0; h32 < 2u; ++h32) mma_h32(h32);
    }
  };

  for (uint32_t c0 = 0; c0 < cols; c0 += 128) {
    prefetch_a_cg(c0 + 128u);
    aff::lds_barrier();
    const uint32_t kb = c0 >> 7;
    float xs_cur[kCacheXRow ? NT : 1u];
    if constexpr (kCacheXRow) {
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) xs_cur[j] = as_global(xs)[(size_t)xrow_off[j] + kb];
    }
    PrefMxfp4A p1{};
    if (c0 + kEK < cols) {
      if constexpr (kPrefA) p1 = load_a_regs(c0 + kEK);
      else if constexpr (!kSingleA) stage_a(1, c0 + kEK);
      stage_b(1, c0 + kEK);
    }
    if constexpr (kCompactLoop) asm volatile("" ::: "memory");
    mma_half(0, kb, xs_cur);
    if (c0 + kEK < cols) {
      if constexpr (kPrefA) decode_store_a(1, p1);
      else if constexpr (kSingleA) stage_a(1, c0 + kEK);
      prefetch_a_cg(c0 + 128u + kEK);
      aff::lds_barrier();
      PrefMxfp4A p0{};
      if (c0 + 128 < cols) {
        if constexpr (kPrefA) p0 = load_a_regs(c0 + 128);
        else if constexpr (!kSingleA) stage_a(0, c0 + 128);
        stage_b(0, c0 + 128);
      }
      if constexpr (kCompactLoop) asm volatile("" ::: "memory");
      mma_half(1, kb, xs_cur);
      if constexpr (kPrefA) {
        if (c0 + 128 < cols) decode_store_a(0, p0);
      } else if constexpr (kSingleA) {
        if (c0 + 128 < cols) stage_a(0, c0 + 128);
      }
    }
  }

  expert_wmma_store_epilogue<NT, MT, false>(out, y, nullptr, wscale, m0, wave, lane, tok0, nt,
                                            rows, yld, y_bf16, y_slot_major);
}

// Bank-conflict-free 32B-pitch LDS swizzle for register-direct preshuffled MXFP4 B staging.
__device__ __forceinline__ uint32_t mxfp4_sb_lds_off(uint32_t row, uint32_t k32) {
  return row * 32u + (((k32 >> 3) ^ ((row >> 2) & 3u)) << 3);
}

// Keep `lds` without `__restrict__` so the compiler preserves WAR ordering across s_b double-buffering.
__device__ __forceinline__ wmma::i2v load_efrag_mx_sb(const uint8_t* lds, uint32_t row0,
                                                      uint32_t k0, uint32_t lane) {
  const uint32_t row = row0 + wmma::frag_c(lane);
  const uint32_t k32 = k0 + wmma::frag_k0(lane);
  const uint2 v = *(const uint2*)(lds + mxfp4_sb_lds_off(row, k32));
  wmma::i2v f;
  f[0] = (int)v.x;
  f[1] = (int)v.y;
  return f;
}

template <uint32_t NT, uint32_t MT>
constexpr int expert_gemm_mxfp4_ps_min_waves() {
  if constexpr (NT == 2u && MT == 2u) return 10;
  if constexpr (NT == 4u && MT == 2u) return 8;
  if constexpr (NT == 8u && MT == 1u) return 8;
  return 1;
}

template <uint32_t NT, uint32_t MT>
constexpr int expert_gemm_mxfp4_ps_max_waves() {
  if constexpr (NT == 2u && MT == 2u) return 12;
  if constexpr (NT == 4u && MT == 2u) return 12;
  if constexpr (NT == 8u && MT == 1u) return 12;
  return 16;
}

template <uint32_t NT, uint32_t MT, bool BUF_V2, bool DIRECT_B, bool DEINTERLEAVE = true,
          bool PS_V2 = true, bool LOWM_BCAST = false, bool SPLITK = false,
          bool PREFILL_V2 = false, bool BF8_FOLD = false>
__device__ __forceinline__ void expert_gemm_mxfp4_ps_wmma_body(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2, uint32_t allow_cache_pooled, uint32_t z_outer,
    [[maybe_unused]] uint8_t* s_b_all, [[maybe_unused]] uint32_t* s_tok,
    [[maybe_unused]] float* splitk_partial = nullptr,
    [[maybe_unused]] uint32_t splitk_stride_t = 0u) {
  static_assert(!DIRECT_B || NT == 1u, "MXFP4 PS DIRECT_B requires NT == 1");
  static_assert(!LOWM_BCAST || (NT == 1u && MT == 1u && !DIRECT_B),
                "MXFP4 PS LOWM_BCAST requires NT=1, MT=1, !DIRECT_B");
  static_assert(!SPLITK || (NT == 1u && MT == 1u && !DIRECT_B),
                "MXFP4 PS SPLITK requires NT=1, MT=1, !DIRECT_B");
  static_assert(!PREFILL_V2 || (NT >= 2u && !DIRECT_B && !LOWM_BCAST && !SPLITK),
                "MXFP4 PS PREFILL_V2 requires NT >= 2");
  static_assert(!BF8_FOLD || (PS_V2 && DEINTERLEAVE),
                "MXFP4 PS BF8_FOLD requires PS_V2 and DEINTERLEAVE");
  constexpr uint32_t kEM = kEWaves * MT * 16u;
  [[maybe_unused]] const bool z_outer_on = (z_outer & kExpertGemmZOuterFlag) != 0u;
  [[maybe_unused]] const bool y_slot_major = (z_outer & kExpertGemmSlotMajorFlag) != 0u;
  [[maybe_unused]] const uint32_t sk = SPLITK ? (blockIdx.z & 3u) : 0u;
  [[maybe_unused]] const uint32_t sk_mat = SPLITK ? (blockIdx.z >> 2) : 0u;
  const ExpertTile tile = SPLITK
      ? ((tiles2 && sk_mat) ? tiles2[blockIdx.y] : tiles[blockIdx.y])
      : (z_outer_on
             ? ((tiles2 && blockIdx.y) ? tiles2[blockIdx.z] : tiles[blockIdx.z])
             : ((tiles2 && blockIdx.z) ? tiles2[blockIdx.y] : tiles[blockIdx.y]));
  if (!tile.nt || !rows || !cols) return;
  const uint8_t* __restrict__ data = tile.data;
  const uint8_t* __restrict__ fields = tile.fields;
  const uint32_t* __restrict__ tok = tile.tok;
  void* __restrict__ y = tile.y;
  const uint32_t nt = tile.nt;
  [[maybe_unused]] const uint32_t nt_sub = [&]() -> uint32_t {
    if constexpr (PREFILL_V2) {
      const uint32_t s = wave_uniform((nt + 15u) >> 4);
      return (s < NT) ? s : NT;
    }
    return NT;
  }();
  const uint32_t raw_ld = tile.ld;
  const bool cache_pooled =
      (allow_cache_pooled != 0u) && ((raw_ld & 0x80000000u) != 0u);
  const uint32_t clean_ld = raw_ld & 0x7fffffffu;
  const uint32_t yld = clean_ld ? clean_ld : nt;

  [[maybe_unused]] constexpr uint32_t kBSz = NT * 16u * 32u;
  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u), wave = tid / kWave;
  const uint32_t m0 = blockIdx.x * kEM;
  const uint32_t rt_cnt = rows >> 4;
  const uint32_t wave_rt0 = wave_uniform((m0 >> 4) + wave * MT);
  const uint32_t sc_cols = (cols + 127u) >> 7;
  const uint32_t tok0 = wmma::frag_c(lane);
  const uint32_t k0_half = wmma::frag_k0(lane);
  const bool live_t = (tok0 < nt);
  const uint32_t tok_idx_0 = (DIRECT_B && live_t) ? (tok ? as_global(tok)[tok0] : tok0) : 0u;
  const AFF_GLOBAL uint8_t* const x8_row =
      DIRECT_B ? (as_global(x8) + (size_t)tok_idx_0 * cols) : nullptr;
  const AFF_GLOBAL float* const xs_row0 =
      DIRECT_B ? (as_global(xs) + (size_t)tok_idx_0 * sc_cols) : nullptr;

  constexpr bool kCanLowM = PS_V2 && LOWM_BCAST && (NT == 1u) && (MT == 1u) && !DIRECT_B;
  const bool use_lowm = kCanLowM && (nt <= 2u);

  if constexpr (!DIRECT_B) {
    if (!use_lowm) {
      for (uint32_t sn = tid; sn < NT * 16u; sn += kEThreads) {
        s_tok[sn] = (sn < nt) ? (tok ? as_global(tok)[sn] : sn) : 0u;
      }
    }
  }

  wmma::f8v out[MT][NT];
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) out[i][j] = wmma::acc_zero();

  constexpr bool kCacheXRow = !DIRECT_B && (NT <= 4u);
  constexpr bool kCompactLoop = (NT >= 8u);
  [[maybe_unused]] uint32_t xrow_off[kCacheXRow ? NT : 1u];
  if constexpr (kCacheXRow) {
    if (!use_lowm) {
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t t = tok0 + j * 16u;
        xrow_off[j] = (t < nt) ? (tok ? as_global(tok)[t] : t) * sc_cols : 0u;
      }
    }
  }

  const bool cp_u = wave_uniform(cache_pooled ? 1u : 0u) != 0u;
  const aff::gfx12_rsrc_t rsrc_d = aff::make_gfx12_rsrc(data);
  [[maybe_unused]] const aff::gfx12_rsrc_t rsrc_f = aff::make_gfx12_rsrc(fields);

  uint32_t c_beg = 0u, c_end = cols;
  if constexpr (SPLITK) {
    splitk_col_range(cols, sk, c_beg, c_end);
  }

  [[maybe_unused]] auto stage_b = [&](uint32_t buf, uint32_t c32) {
    if constexpr (!DIRECT_B) {
      uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
      auto copy_b16 = [&](uint32_t idx) {
        const uint32_t sn = idx >> 1, sk_off = (idx & 1u) * 16u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (sn < nt) {
          const auto* p = as_global(x8 + (size_t)s_tok[sn] * cols + c32 + sk_off);
          v = *(const AFF_GLOBAL uint4*)p;
        }
        *(uint2*)(s_b + mxfp4_sb_lds_off(sn, sk_off + 0u)) = make_uint2(v.x, v.y);
        *(uint2*)(s_b + mxfp4_sb_lds_off(sn, sk_off + 8u)) = make_uint2(v.z, v.w);
      };
      const uint32_t idx_lim = PREFILL_V2 ? (nt_sub * 32u) : (NT * 16u * 2u);
      if constexpr (kCompactLoop) {
#pragma unroll 1
        for (uint32_t idx = tid; idx < idx_lim; idx += kEThreads) copy_b16(idx);
      } else {
        for (uint32_t idx = tid; idx < idx_lim; idx += kEThreads) copy_b16(idx);
      }
    }
  };

  const wmma::f8v zero8 = wmma::acc_zero();

  if constexpr (PS_V2) {
    // Track 610B B2: wave-uniform scalar s_load_b128 for 16B fields, hoisted e8m0_to_f32
    // outside j=0..NT-1, and 2-stage h32 prefetch (pa0, pa1, pa2).
    const AFF_CONST uint8_t* const fields_const =
        as_const((const uint8_t*)uniform_ptr(fields));
    struct PrefPsAV2 {
      uint2 d;
      aff::aff_u32x4 sc4;
    };

    auto load_a_regs_v2_mode = [&](uint32_t c32, PrefPsAV2 (&pa)[MT], auto cache_tag) {
      constexpr bool kCachePooled = decltype(cache_tag)::value;
      constexpr int kThData = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNt;
      const uint32_t g = wave_uniform(c32 >> 6);
      const uint32_t h32 = wave_uniform((c32 >> 5) & 1u);
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i) {
        const uint32_t rt = wave_rt0 + i;
        if (rt < rt_cnt) {
          const size_t blk = ((size_t)g * rt_cnt + rt) * 2u + h32;
          if constexpr (BUF_V2) {
            const uint32_t doff = (uint32_t)(blk * 256u + (size_t)lane * 8u);
            pa[i].d = aff::buf_load_u32x2<kThData>(rsrc_d, doff);
          } else {
            const size_t doff = blk * 256u + (size_t)lane * 8u;
            pa[i].d = aff::load_uint2_nt<!kCachePooled>(as_global(data + doff));
          }
          pa[i].sc4 = *(const AFF_CONST aff::aff_u32x4*)(fields_const + blk * 16u);
        } else {
          pa[i].d = make_uint2(0u, 0u);
          pa[i].sc4 = aff::aff_u32x4{0u, 0u, 0u, 0u};
        }
      }
    };

    auto load_a_regs_v2 = [&](uint32_t c32, PrefPsAV2 (&pa)[MT]) {
      if (cp_u) load_a_regs_v2_mode(c32, pa, std::true_type{});
      else      load_a_regs_v2_mode(c32, pa, std::false_type{});
    };

    auto mma_step_v2_core = [&](uint32_t buf, [[maybe_unused]] uint32_t c32, uint32_t kb,
                                const PrefPsAV2 (&pa)[MT],
                                const float (&xs_cur)[(DIRECT_B || kCacheXRow) ? NT : 1u],
                                bool lowm_mode,
                                [[maybe_unused]] const AFF_GLOBAL uint8_t* x8_lowm) {
      wmma::i2v bf_imm[(DIRECT_B || kCanLowM) ? 2u : 1u];
      if constexpr (DIRECT_B) {
        if (live_t) {
          const aff::aff_u32x2 v0 =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_row + c32 + k0_half);
          const aff::aff_u32x2 v1 =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_row + c32 + 16u + k0_half);
          bf_imm[0][0] = (int)v0[0]; bf_imm[0][1] = (int)v0[1];
          bf_imm[1][0] = (int)v1[0]; bf_imm[1][1] = (int)v1[1];
        } else {
          bf_imm[0][0] = 0; bf_imm[0][1] = 0;
          bf_imm[1][0] = 0; bf_imm[1][1] = 0;
        }
      } else if constexpr (kCanLowM) {
        if (lowm_mode) {
          if (live_t) {
            const aff::aff_u32x2 v0 =
                *(const AFF_GLOBAL aff::aff_u32x2*)(x8_lowm + c32 + k0_half);
            const aff::aff_u32x2 v1 =
                *(const AFF_GLOBAL aff::aff_u32x2*)(x8_lowm + c32 + 16u + k0_half);
            bf_imm[0][0] = (int)v0[0]; bf_imm[0][1] = (int)v0[1];
            bf_imm[1][0] = (int)v1[0]; bf_imm[1][1] = (int)v1[1];
          } else {
            bf_imm[0][0] = 0; bf_imm[0][1] = 0;
            bf_imm[1][0] = 0; bf_imm[1][1] = 0;
          }
        }
      }
      [[maybe_unused]] const uint8_t* const s_b =
          DIRECT_B ? nullptr : (s_b_all + (size_t)buf * kBSz);

      // Hoist e8m0_to_f32 outside j = 0..NT-1: decoded in SALU from wave-uniform sc4, then
      // half-wave selected once per row (0 redundant scale decodes across prefill N tiles).
      // Under BF8_FOLD, E8M0 scales are folded losslessly into BF8 weights (ws_hoist eliminated).
      [[maybe_unused]] const bool hi_half = (lane >= 16u);
      [[maybe_unused]] float ws_hoist[BF8_FOLD ? 1u : MT][BF8_FOLD ? 1u : 8u];
      if constexpr (!BF8_FOLD) {
#pragma unroll
        for (uint32_t i = 0u; i < MT; ++i) {
          const aff::aff_u32x4 sc4 = pa[i].sc4;
#pragma unroll
          for (uint32_t q = 0u; q < 8u; ++q) {
            const uint32_t sh = (q & 3u) * 8u;
            const uint32_t e0 = (((q < 4u) ? sc4[0] : sc4[1]) >> sh) & 0xFFu;
            const uint32_t e1 = (((q < 4u) ? sc4[2] : sc4[3]) >> sh) & 0xFFu;
            const float f0 = e8m0_to_f32(e0);
            const float f1 = e8m0_to_f32(e1);
            ws_hoist[i][q] = hi_half ? f1 : f0;
          }
        }
      }

      wmma::i2v af[MT][2];
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i) {
        uint32_t q0, q1;
        if constexpr (BF8_FOLD) {
          const uint32_t e = mxfp4_sc4_lane_exp(pa[i].sc4, lane);
          uint32_t lut_lo, lut_hi;
          mxfp4_bf8_lut(e, lut_lo, lut_hi);
          mxfp4_unpack_8_deinterleaved_bf8_lut(pa[i].d.x, lut_lo, lut_hi, q0, q1);
          af[i][0][0] = (int)q0;
          af[i][0][1] = (int)q1;
          mxfp4_unpack_8_deinterleaved_bf8_lut(pa[i].d.y, lut_lo, lut_hi, q0, q1);
          af[i][1][0] = (int)q0;
          af[i][1][1] = (int)q1;
        } else {
          auto unpack = [&](uint32_t w, uint32_t& o0, uint32_t& o1) {
            if constexpr (DEINTERLEAVE) mxfp4_unpack_8_deinterleaved(w, o0, o1);
            else                      mxfp4_unpack_8(w, o0, o1);
          };
          unpack(pa[i].d.x, q0, q1);
          af[i][0][0] = (int)q0;
          af[i][0][1] = (int)q1;
          unpack(pa[i].d.y, q0, q1);
          af[i][1][0] = (int)q0;
          af[i][1][1] = (int)q1;
        }
      }

      [[maybe_unused]] uint32_t seq_sgpr = 0u;
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) {
        if constexpr (PREFILL_V2) {
          if (j >= nt_sub) break;
        }
        float xsv;
        if constexpr (DIRECT_B) {
          xsv = xs_cur[0];
        } else if constexpr (kCacheXRow) {
          xsv = xs_cur[j];
        } else {
          const uint32_t t = tok0 + j * 16u;
          xsv = (t < nt) ? as_global(xs)[(size_t)s_tok[t] * sc_cols + kb] : 0.0f;
        }
        wmma::f8v acc[MT];
#pragma unroll
        for (uint32_t kk = 0; kk < 2u; ++kk) {
          wmma::i2v bf;
          if constexpr (DIRECT_B) {
            bf = bf_imm[kk];
          } else if constexpr (kCanLowM) {
            bf = lowm_mode ? bf_imm[kk] : load_efrag_mx_sb(s_b, j * 16u, kk * 16u, lane);
          } else {
            bf = load_efrag_mx_sb(s_b, j * 16u, kk * 16u, lane);
          }
#pragma unroll
          for (uint32_t i = 0; i < MT; ++i) {
            if constexpr (BF8_FOLD) {
              acc[i] = wmma::mma_bf8_fp8(af[i][kk], bf, kk == 0u ? zero8 : acc[i]);
            } else {
              acc[i] = wmma::mma_fp8(af[i][kk], bf, kk == 0u ? zero8 : acc[i]);
            }
          }
        }
        if constexpr (BF8_FOLD) {
          const float xsv_s = xsv * 0x1p-8f;
#pragma unroll
          for (uint32_t i = 0; i < MT; ++i) {
#pragma unroll
            for (uint32_t q = 0; q < 8u; ++q) {
              out[i][j][q] = __builtin_fmaf(acc[i][q], xsv_s, out[i][j][q]);
            }
          }
        } else {
#pragma unroll
          for (uint32_t i = 0; i < MT; ++i) {
#pragma unroll
            for (uint32_t q = 0; q < 8u; ++q) {
              const float s = ws_hoist[i][q] * xsv;
              out[i][j][q] = __builtin_fmaf(acc[i][q], s, out[i][j][q]);
            }
          }
        }
        if constexpr (NT >= 2u) {
          if constexpr (MT == 1u) {
            asm volatile("" : "+s"(seq_sgpr) : "v"(out[0][j]) : "memory");
          } else {
            asm volatile("" : "+s"(seq_sgpr) : "v"(out[0][j]), "v"(out[1][j]) : "memory");
          }
        }
      }
    };

    if (c_beg < c_end) {
      if constexpr (kCanLowM) {
        if (use_lowm) {
          // GL2-coherent per-lane global loads on active token lanes (tok0 < nt <= 2).
          const uint32_t lowm_tid = live_t ? (tok ? as_global(tok)[tok0] : tok0) : 0u;
          const AFF_GLOBAL uint8_t* const x8_lowm = as_global(x8) + (size_t)lowm_tid * cols;
          const AFF_GLOBAL float* const xs_lowm = as_global(xs) + (size_t)lowm_tid * sc_cols;

          PrefPsAV2 pa0[MT], pa1[MT];
          load_a_regs_v2(c_beg, pa0);
          load_a_regs_v2(c_beg + 32u, pa1);
          float xs_cur[1];
#pragma unroll 1
          for (uint32_t c64 = c_beg; c64 < c_end; c64 += 64u) {
            const uint32_t kb = c64 >> 7;
            if ((c64 & 64u) == 0u) {
              xs_cur[0] = live_t ? xs_lowm[kb] : 0.0f;
            }
            PrefPsAV2 pa2[MT];
            if (c64 + 64u < c_end) load_a_regs_v2(c64 + 64u, pa2);
            mma_step_v2_core(0u, c64, kb, pa0, xs_cur, true, x8_lowm);
            if (c64 + 96u < c_end) load_a_regs_v2(c64 + 96u, pa0);
            mma_step_v2_core(1u, c64 + 32u, kb, pa1, xs_cur, true, x8_lowm);
#pragma unroll
            for (uint32_t i = 0u; i < MT; ++i) {
              pa1[i] = pa0[i];
              pa0[i] = pa2[i];
            }
          }
        }
      }
      if (!use_lowm) {
        if constexpr (!DIRECT_B) aff::lds_barrier();
        PrefPsAV2 pa0[MT], pa1[MT];
        load_a_regs_v2(c_beg, pa0);
        load_a_regs_v2(c_beg + 32u, pa1);
        if constexpr (!DIRECT_B) stage_b(0u, c_beg);

        float xs_cur[(DIRECT_B || kCacheXRow) ? NT : 1u];
#pragma unroll 1
        for (uint32_t c64 = c_beg; c64 < c_end; c64 += 64u) {
          const uint32_t kb = c64 >> 7;
          if constexpr (DIRECT_B) {
            if ((c64 & 64u) == 0u) xs_cur[0] = live_t ? xs_row0[kb] : 0.0f;
          } else if constexpr (kCacheXRow) {
            if ((c64 & 64u) == 0u) {
#pragma unroll
              for (uint32_t j = 0; j < NT; ++j) {
                if constexpr (PREFILL_V2) {
                  if (j >= nt_sub) break;
                }
                xs_cur[j] = as_global(xs)[(size_t)xrow_off[j] + kb];
              }
            }
          }
          if constexpr (!DIRECT_B) aff::lds_barrier();
          PrefPsAV2 pa2[MT];
          if (c64 + 64u < c_end) load_a_regs_v2(c64 + 64u, pa2);
          if constexpr (!DIRECT_B) stage_b(1u, c64 + 32u);
          mma_step_v2_core(0u, c64, kb, pa0, xs_cur, false, nullptr);
          if constexpr (!DIRECT_B) aff::lds_barrier();
          if (c64 + 96u < c_end) load_a_regs_v2(c64 + 96u, pa0);
          if (c64 + 64u < c_end) {
            if constexpr (!DIRECT_B) stage_b(0u, c64 + 64u);
          }
          mma_step_v2_core(1u, c64 + 32u, kb, pa1, xs_cur, false, nullptr);
#pragma unroll
          for (uint32_t i = 0u; i < MT; ++i) {
            pa1[i] = pa0[i];
            pa0[i] = pa2[i];
          }
        }
      }
    }
  } else {
    struct PrefPsA {
      uint2 d;
      uint2 sc;
    };

    auto load_a_regs_mode = [&](uint32_t c32, PrefPsA (&pa)[MT], auto cache_tag) {
      constexpr bool kCachePooled = decltype(cache_tag)::value;
      constexpr int kThData = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNt;
      constexpr int kThFields = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNtHt;
      const uint32_t g = c32 >> 6;
      const uint32_t h32 = (c32 >> 5) & 1u;
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i) {
        const uint32_t rt = wave_rt0 + i;
        if (rt < rt_cnt) {
          const size_t blk = ((size_t)g * rt_cnt + rt) * 2u + h32;
          if constexpr (BUF_V2) {
            const uint32_t doff = (uint32_t)(blk * 256u + (size_t)lane * 8u);
            const uint32_t foff = (uint32_t)(blk * 16u + (size_t)(lane >> 4) * 8u);
            pa[i].d = aff::buf_load_u32x2<kThData>(rsrc_d, doff);
            pa[i].sc = aff::buf_load_u32x2<kThFields>(rsrc_f, foff);
          } else {
            const size_t doff = blk * 256u + (size_t)lane * 8u;
            const size_t foff = blk * 16u + (size_t)(lane >> 4) * 8u;
            pa[i].d = aff::load_uint2_nt<!kCachePooled>(as_global(data + doff));
            pa[i].sc = aff::load_uint2_nt<!kCachePooled>(as_global(fields + foff));
          }
        } else {
          pa[i].d = make_uint2(0u, 0u);
          pa[i].sc = make_uint2(0u, 0u);
        }
      }
    };

    auto load_a_regs = [&](uint32_t c32, PrefPsA (&pa)[MT]) {
      if (cp_u) load_a_regs_mode(c32, pa, std::true_type{});
      else      load_a_regs_mode(c32, pa, std::false_type{});
    };

    auto mma_step = [&](uint32_t buf, [[maybe_unused]] uint32_t c32, uint32_t kb,
                        const PrefPsA (&pa)[MT],
                        const float (&xs_cur)[(DIRECT_B || kCacheXRow) ? NT : 1u]) {
      wmma::i2v bf_direct[DIRECT_B ? 2u : 1u];
      if constexpr (DIRECT_B) {
        if (live_t) {
          const aff::aff_u32x2 v0 =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_row + c32 + k0_half);
          const aff::aff_u32x2 v1 =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_row + c32 + 16u + k0_half);
          bf_direct[0][0] = (int)v0[0]; bf_direct[0][1] = (int)v0[1];
          bf_direct[1][0] = (int)v1[0]; bf_direct[1][1] = (int)v1[1];
        } else {
          bf_direct[0][0] = 0; bf_direct[0][1] = 0;
          bf_direct[1][0] = 0; bf_direct[1][1] = 0;
        }
      }
      [[maybe_unused]] const uint8_t* const s_b =
          DIRECT_B ? nullptr : (s_b_all + (size_t)buf * kBSz);
      wmma::i2v af[MT][2];
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i) {
        uint32_t q0, q1;
        auto unpack = [&](uint32_t w, uint32_t& o0, uint32_t& o1) {
          if constexpr (DEINTERLEAVE) mxfp4_unpack_8_deinterleaved(w, o0, o1);
          else                      mxfp4_unpack_8(w, o0, o1);
        };
        unpack(pa[i].d.x, q0, q1);
        af[i][0][0] = (int)q0;
        af[i][0][1] = (int)q1;
        unpack(pa[i].d.y, q0, q1);
        af[i][1][0] = (int)q0;
        af[i][1][1] = (int)q1;
      }
      // Always unroll j (kJG = 1) so out[MT][NT] stays register-resident with zero scratch.
      // Chain each j iteration through an empty SGPR+memory fence so LLVM finishes the FMA fold
      // (freeing acc[MT] and bf) before starting the next j's LDS/WMMA chain.
      [[maybe_unused]] uint32_t seq_sgpr = 0u;
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) {
        if constexpr (PREFILL_V2) {
          if (j >= nt_sub) break;
        }
        float xsv;
        if constexpr (DIRECT_B) {
          xsv = xs_cur[0];
        } else if constexpr (kCacheXRow) {
          xsv = xs_cur[j];
        } else {
          const uint32_t t = tok0 + j * 16u;
          xsv = (t < nt) ? as_global(xs)[(size_t)s_tok[t] * sc_cols + kb] : 0.0f;
        }
        wmma::f8v acc[MT];
#pragma unroll
        for (uint32_t kk = 0; kk < 2u; ++kk) {
          const wmma::i2v bf = DIRECT_B ? bf_direct[kk]
                                        : load_efrag_mx_sb(s_b, j * 16u, kk * 16u, lane);
#pragma unroll
          for (uint32_t i = 0; i < MT; ++i) {
            acc[i] = wmma::mma_fp8(af[i][kk], bf, kk == 0u ? zero8 : acc[i]);
          }
        }
#pragma unroll
        for (uint32_t i = 0; i < MT; ++i) {
          const uint2 sc2 = pa[i].sc;
#pragma unroll
          for (uint32_t q = 0; q < 8u; ++q) {
            const uint32_t w4 = (q < 4u) ? sc2.x : sc2.y;
            const uint32_t e = (w4 >> ((q & 3u) * 8u)) & 0xFFu;
            const float ws = e8m0_to_f32(e);
            const float s = ws * xsv;
            out[i][j][q] = __builtin_fmaf(acc[i][q], s, out[i][j][q]);
          }
        }
        if constexpr (NT >= 2u) {
          if constexpr (MT == 1u) {
            asm volatile("" : "+s"(seq_sgpr) : "v"(out[0][j]) : "memory");
          } else {
            asm volatile("" : "+s"(seq_sgpr) : "v"(out[0][j]), "v"(out[1][j]) : "memory");
          }
        }
      }
    };

    if (c_beg < c_end) {
      if constexpr (!DIRECT_B) aff::lds_barrier();
      PrefPsA pa[MT];
      load_a_regs(c_beg, pa);
      if constexpr (!DIRECT_B) stage_b(0u, c_beg);

      float xs_cur[(DIRECT_B || kCacheXRow) ? NT : 1u];
#pragma unroll 1
      for (uint32_t c64 = c_beg; c64 < c_end; c64 += 64u) {
        const uint32_t kb = c64 >> 7;
        if constexpr (DIRECT_B) {
          if ((c64 & 64u) == 0u) xs_cur[0] = live_t ? xs_row0[kb] : 0.0f;
        } else if constexpr (kCacheXRow) {
          if ((c64 & 64u) == 0u) {
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j)
              xs_cur[j] = as_global(xs)[(size_t)xrow_off[j] + kb];
          }
        }
        if constexpr (!DIRECT_B) aff::lds_barrier();
        PrefPsA pa1[MT];
        load_a_regs(c64 + 32u, pa1);
        if constexpr (!DIRECT_B) stage_b(1u, c64 + 32u);
        mma_step(0u, c64, kb, pa, xs_cur);
        if constexpr (!DIRECT_B) aff::lds_barrier();
        if (c64 + 64u < c_end) {
          load_a_regs(c64 + 64u, pa);
          if constexpr (!DIRECT_B) stage_b(0u, c64 + 64u);
        }
        mma_step(1u, c64 + 32u, kb, pa1, xs_cur);
      }
    }
  }

  if constexpr (SPLITK) {
    const uint32_t nt_eff = (nt < splitk_stride_t) ? nt : splitk_stride_t;
    const uint32_t r0 = m0 + wave * 16u + (lane >> 4) * 8u;
    if (tok0 < nt_eff && r0 < rows) {
      const size_t slice_elems = (size_t)splitk_stride_t * rows;
      const size_t base = ((size_t)sk_mat * gridDim.y + blockIdx.y) * 4u * slice_elems +
                          (size_t)sk * slice_elems + (size_t)tok0 * rows;
      if (r0 + 8u <= rows && ((rows & 3u) == 0u)) {
        *(AFF_GLOBAL float4*)(as_global_mut(splitk_partial) + base + r0 + 0u) =
            make_float4(out[0][0][0], out[0][0][1], out[0][0][2], out[0][0][3]);
        *(AFF_GLOBAL float4*)(as_global_mut(splitk_partial) + base + r0 + 4u) =
            make_float4(out[0][0][4], out[0][0][5], out[0][0][6], out[0][0][7]);
      } else {
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
          if (r0 + q < rows) as_global_mut(splitk_partial)[base + r0 + q] = out[0][0][q];
        }
      }
    }
    return;
  }

  expert_wmma_store_epilogue<NT, MT, false>(out, y, nullptr, wscale, m0, wave, lane, tok0, nt,
                                            rows, yld, y_bf16, y_slot_major);
}

template <uint32_t NT, uint32_t MT, bool BUF_V2 = false, bool DEINTERLEAVE = true,
          bool PS_V2 = true, bool LOWM_BCAST = false, bool PREFILL_V2 = false,
          bool BF8_FOLD = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gemm_mxfp4_ps_min_waves<NT, MT>()),
                                   (expert_gemm_mxfp4_ps_max_waves<NT, MT>()))))
#endif
__global__ __launch_bounds__(kEThreads) void expert_gemm_mxfp4_ps_wmma_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2 = nullptr, uint32_t allow_cache_pooled = 0u,
    uint32_t z_outer = 0u) {
  // Zero s_a, zero s_sc LDS: only double-buffered 32B-pitch s_b and s_tok.
  constexpr uint32_t kBSz = NT * 16u * 32u;
  alignas(16) __shared__ uint8_t s_b_all[2u * kBSz];
  __shared__ uint32_t s_tok[NT * 16u];
  expert_gemm_mxfp4_ps_wmma_body<NT, MT, BUF_V2, false, DEINTERLEAVE, PS_V2, LOWM_BCAST, false,
                                 PREFILL_V2, BF8_FOLD>(
      tiles, x8, xs, wscale, rows, cols, y_bf16, tiles2, allow_cache_pooled, z_outer,
      s_b_all, s_tok);
}

template <uint32_t MT, bool BUF_V2 = false, bool DEINTERLEAVE = true, bool PS_V2 = true,
          bool BF8_FOLD = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gemm_mxfp4_ps_min_waves<1u, MT>()),
                                   (expert_gemm_mxfp4_ps_max_waves<1u, MT>()))))
#endif
__global__ __launch_bounds__(kEThreads) void expert_gemm_mxfp4_ps_direct_b_wmma_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2 = nullptr, uint32_t allow_cache_pooled = 0u,
    uint32_t z_outer = 0u) {
  // Zero LDS (0 B) and zero lds_barrier() calls for NT=1 decode.
  expert_gemm_mxfp4_ps_wmma_body<1u, MT, BUF_V2, true, DEINTERLEAVE, PS_V2, false, false, false,
                                 BF8_FOLD>(
      tiles, x8, xs, wscale, rows, cols, y_bf16, tiles2, allow_cache_pooled, z_outer,
      nullptr, nullptr);
}

template <bool BUF_V2, bool DEINTERLEAVE, bool PS_V2, bool BF8_FOLD = false>
__global__ __launch_bounds__(kEThreads) void expert_gemm_mxfp4_ps_splitk_wmma_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, uint32_t rows, uint32_t cols,
    const ExpertTile* __restrict__ tiles2, uint32_t allow_cache_pooled,
    float* __restrict__ splitk_partial, uint32_t splitk_stride_t) {
  constexpr uint32_t kBSz = 16u * 32u;
  alignas(16) __shared__ uint8_t s_b_all[2u * kBSz];
  __shared__ uint32_t s_tok[16u];
  expert_gemm_mxfp4_ps_wmma_body<1u, 1u, BUF_V2, false, DEINTERLEAVE, PS_V2, true, true, false,
                                 BF8_FOLD>(
      tiles, x8, xs, 1.0f, rows, cols, 0, tiles2, allow_cache_pooled, 0u,
      s_b_all, s_tok, splitk_partial, splitk_stride_t);
}

template <uint32_t NT, uint32_t MT, bool DIRECT_B>
constexpr int expert_gemm_q2_ps_min_waves() {
  if constexpr (NT == 1u && MT == 1u && DIRECT_B) return 12;
  if constexpr (NT == 1u && MT == 1u && !DIRECT_B) return 10;
  if constexpr (NT == 2u && MT == 2u) return 10;
  if constexpr (NT == 4u && MT == 2u) return 8;
  if constexpr (NT == 8u && MT == 1u) return 7;
  return 1;
}

template <uint32_t NT, uint32_t MT, bool DIRECT_B>
constexpr int expert_gemm_q2_ps_max_waves() {
  if constexpr (NT == 1u && MT == 1u && DIRECT_B) return 16;
  if constexpr (NT == 1u && MT == 1u && !DIRECT_B) return 12;
  if constexpr (NT == 2u && MT == 2u) return 12;
  if constexpr (NT == 4u && MT == 2u) return 10;
  if constexpr (NT == 8u && MT == 1u) return 8;
  return 16;
}

template <uint32_t NT, uint32_t MT, bool BUF_V2, bool DIRECT_B>
__device__ __forceinline__ void expert_gemm_q2_ps_wmma_body(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, const float* __restrict__ cb,
    float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2, uint32_t allow_cache_pooled, uint32_t z_outer,
    uint32_t* s_lut, [[maybe_unused]] uint8_t* s_b_all,
    [[maybe_unused]] uint32_t* s_tok) {
  static_assert(!DIRECT_B || NT == 1u, "Q2 PS DIRECT_B requires NT == 1");
  constexpr uint32_t kEM = kEWaves * MT * 16u;
  const bool z_outer_on = (z_outer & kExpertGemmZOuterFlag) != 0u;
  const bool y_slot_major = (z_outer & kExpertGemmSlotMajorFlag) != 0u;
  const ExpertTile tile = z_outer_on
      ? ((tiles2 && blockIdx.y) ? tiles2[blockIdx.z] : tiles[blockIdx.z])
      : ((tiles2 && blockIdx.z) ? tiles2[blockIdx.y] : tiles[blockIdx.y]);
  if (!tile.nt || !rows || !cols) return;
  const uint8_t* __restrict__ data = tile.data;
  const uint8_t* __restrict__ fields = tile.fields;
  const uint16_t* __restrict__ rscales = tile.rscales;
  const uint32_t* __restrict__ tok = tile.tok;
  void* __restrict__ y = tile.y;
  const uint32_t nt = tile.nt;
  const uint32_t raw_ld = tile.ld;
  const bool cache_pooled =
      (allow_cache_pooled != 0u) && ((raw_ld & 0x80000000u) != 0u);
  const uint32_t clean_ld = raw_ld & 0x7fffffffu;
  const uint32_t yld = clean_ld ? clean_ld : nt;

  [[maybe_unused]] constexpr uint32_t kBSz = NT * 16u * 32u;
  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u), wave = tid / kWave;
  const uint32_t m_lane = lane & 15u, h = lane >> 4;
  const uint32_t m0 = blockIdx.x * kEM;
  const uint32_t rt_cnt = rows >> 4;
  const uint32_t wave_rt0 = wave_uniform((m0 >> 4) + wave * MT);
  const uint32_t sc_cols = cols >> 7;
  const uint32_t tok0 = wmma::frag_c(lane);
  const uint32_t k0_half = wmma::frag_k0(lane);
  [[maybe_unused]] const bool live_t = (tok0 < nt);
  [[maybe_unused]] const uint32_t tok_idx_0 =
      (DIRECT_B && live_t) ? (tok ? as_global(tok)[tok0] : tok0) : 0u;
  [[maybe_unused]] const AFF_GLOBAL uint8_t* const x8_row =
      DIRECT_B ? (as_global(x8) + (size_t)tok_idx_0 * cols) : nullptr;
  [[maybe_unused]] const AFF_GLOBAL float* const xs_row0 =
      DIRECT_B ? (as_global(xs) + (size_t)tok_idx_0 * sc_cols) : nullptr;

  {
    const auto* cb4 = (const AFF_GLOBAL uint32_t*)cb;
    for (uint32_t e = tid; e < 2048u; e += kEThreads) s_lut[e] = cb4[e];
  }
  if constexpr (!DIRECT_B) {
    for (uint32_t sn = tid; sn < NT * 16u; sn += kEThreads) {
      s_tok[sn] = (sn < nt) ? (tok ? as_global(tok)[sn] : sn) : 0u;
    }
  }

  wmma::f8v out[MT][NT];
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) out[i][j] = wmma::acc_zero();

  constexpr bool kCacheXRow = !DIRECT_B && (NT <= 4u);
  constexpr bool kCompactLoop = (NT >= 8u);
  [[maybe_unused]] uint32_t xrow_off[kCacheXRow ? NT : 1u];
  if constexpr (kCacheXRow) {
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
      const uint32_t t = tok0 + j * 16u;
      xrow_off[j] = (t < nt) ? (tok ? as_global(tok)[t] : t) * sc_cols : 0u;
    }
  }

  const bool cp_u = wave_uniform(cache_pooled ? 1u : 0u) != 0u;
  const aff::gfx12_rsrc_t rsrc_d = aff::make_gfx12_rsrc(data);
  const aff::gfx12_rsrc_t rsrc_f = aff::make_gfx12_rsrc(fields);

  struct PrefQ2A {
    uint2 d8;
    uint32_t hi;
    uint32_t f_half;
  };

  auto load_a_regs_mode = [&](uint32_t c64, PrefQ2A (&pa)[MT], auto cache_tag) {
    constexpr bool kCachePooled = decltype(cache_tag)::value;
    constexpr int kThData = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNt;
    constexpr int kThFields = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNtHt;
    const uint32_t g = c64 >> 6;
#pragma unroll
    for (uint32_t i = 0; i < MT; ++i) {
      const uint32_t rt = wave_rt0 + i;
      if (rt < rt_cnt) {
        const size_t blk = (size_t)g * rt_cnt + rt;
        if constexpr (BUF_V2) {
          const uint32_t base_c = (uint32_t)(blk * 320u);
          const uint32_t base_f = (uint32_t)(blk * 48u);
          pa[i].d8 = aff::buf_load_u32x2<kThData>(rsrc_d, base_c + lane * 8u);
          pa[i].hi = (uint32_t)aff::buf_load_u16<kThData>(rsrc_d, base_c + 256u + lane * 2u);
          pa[i].f_half = (h == 0u)
              ? (uint32_t)aff::buf_load_u16<kThFields>(rsrc_f, base_f + m_lane * 2u)
              : (uint32_t)aff::buf_load_u8<kThFields>(rsrc_f, base_f + 32u + m_lane);
        } else {
          const size_t base_c = blk * 320u;
          const size_t base_f = blk * 48u;
          pa[i].d8 =
              aff::load_uint2_nt<!kCachePooled>(as_global(data + base_c + (size_t)lane * 8u));
          pa[i].hi = (uint32_t)aff::load_nt<!kCachePooled>(
              (const AFF_GLOBAL uint16_t*)as_global(data + base_c + 256u + (size_t)lane * 2u));
          pa[i].f_half = (h == 0u)
              ? (uint32_t)aff::load_nt<!kCachePooled>(
                    (const AFF_GLOBAL uint16_t*)as_global(fields + base_f + (size_t)m_lane * 2u))
              : (uint32_t)aff::load_nt<!kCachePooled>(
                    as_global(fields + base_f + 32u + (size_t)m_lane));
        }
      } else {
        pa[i].d8 = make_uint2(0u, 0u);
        pa[i].hi = 0u;
        pa[i].f_half = 0u;
      }
    }
  };

  auto load_a_regs = [&](uint32_t c64, PrefQ2A (&pa)[MT]) {
    if (cp_u) load_a_regs_mode(c64, pa, std::true_type{});
    else      load_a_regs_mode(c64, pa, std::false_type{});
  };

  [[maybe_unused]] auto stage_b = [&]([[maybe_unused]] uint32_t c64) {
    if constexpr (!DIRECT_B) {
      auto copy_b16 = [&](uint32_t idx) {
        const uint32_t sn = idx >> 2;
        const uint32_t q16 = idx & 3u;
        const uint32_t half32 = q16 >> 1;
        const uint32_t sk = (q16 & 1u) * 16u;
        uint8_t* const s_b = s_b_all + (size_t)half32 * kBSz;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (sn < nt) {
          const auto* p = as_global(x8 + (size_t)s_tok[sn] * cols + c64 + q16 * 16u);
          v = *(const AFF_GLOBAL uint4*)p;
        }
        *(uint2*)(s_b + mxfp4_sb_lds_off(sn, sk + 0u)) = make_uint2(v.x, v.y);
        *(uint2*)(s_b + mxfp4_sb_lds_off(sn, sk + 8u)) = make_uint2(v.z, v.w);
      };
      if constexpr (NT == 1u) {
        const uint32_t sn = tid >> 3;
        const uint32_t q8 = tid & 7u;
        const uint32_t half32 = q8 >> 2;
        const uint32_t sk = (q8 & 3u) * 8u;
        uint8_t* const s_b = s_b_all + (size_t)half32 * kBSz;
        uint2 v = make_uint2(0u, 0u);
        if (sn < nt) {
          const auto* p = as_global(x8 + (size_t)s_tok[sn] * cols + c64 + q8 * 8u);
          v = *(const AFF_GLOBAL uint2*)p;
        }
        *(uint2*)(s_b + mxfp4_sb_lds_off(sn, sk)) = v;
      } else if constexpr (kCompactLoop) {
#pragma unroll 1
        for (uint32_t idx = tid; idx < NT * 16u * 4u; idx += kEThreads) copy_b16(idx);
      } else {
        for (uint32_t idx = tid; idx < NT * 16u * 4u; idx += kEThreads) copy_b16(idx);
      }
    }
  };

  const wmma::f8v zero8 = wmma::acc_zero();
  auto mma_step = [&]([[maybe_unused]] uint32_t c64, [[maybe_unused]] uint32_t kb,
                      const PrefQ2A (&pa)[MT],
                      const float (&xs_cur)[(DIRECT_B || kCacheXRow) ? NT : 1u]) {
    wmma::i2v bf_direct[DIRECT_B ? 4u : 1u];
    if constexpr (DIRECT_B) {
      if (live_t) {
#pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
          const aff::aff_u32x2 v =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_row + c64 + b * 16u + k0_half);
          bf_direct[b][0] = (int)v[0];
          bf_direct[b][1] = (int)v[1];
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
          bf_direct[b][0] = 0;
          bf_direct[b][1] = 0;
        }
      }
    }
    [[maybe_unused]] const uint8_t* const s_b0 = DIRECT_B ? nullptr : s_b_all;
    [[maybe_unused]] const uint8_t* const s_b1 = DIRECT_B ? nullptr : (s_b_all + kBSz);

    wmma::i2v af[MT][4];
#pragma unroll
    for (uint32_t i = 0; i < MT; ++i) {
      const uint32_t f_other = aff::dpp_xor_lane<16u>(pa[i].f_half);
      const uint32_t fb = (h == 0u) ? (pa[i].f_half | (f_other << 16))
                                    : (f_other | (pa[i].f_half << 16));
#pragma unroll
      for (uint32_t b = 0; b < 4u; ++b) {
        const uint32_t dw = (b < 2u) ? pa[i].d8.x : pa[i].d8.y;
        const uint32_t hb = (b < 2u) ? (pa[i].hi & 0xffu) : (pa[i].hi >> 8);
        const uint32_t c_lo = ((b & 1u) == 0u) ? (dw & 1023u) : ((dw >> 20) & 1023u);
        const uint32_t c_hi = ((b & 1u) == 0u) ? ((dw >> 10) & 1023u)
                                               : (((dw >> 30) | (hb << 2)) & 1023u);
        const uint32_t fld = (fb >> (6u * b)) & 63u;
        const uint32_t* tab = s_lut + ((fld >> 5) & 1u) * 1024u;
        const uint32_t add = (fld & 7u) * 0x08080808u;
        const uint32_t neg = (fld & 8u) * 0x10101010u;
        const uint32_t rsh = (fld & 16u) ? 16u : 0u;
        uint32_t qx = (tab[c_lo] + add) ^ neg;
        uint32_t qy = (tab[c_hi] + add) ^ neg;
        qx = __builtin_amdgcn_alignbit(qx, qx, rsh);
        qy = __builtin_amdgcn_alignbit(qy, qy, rsh);
        af[i][b][0] = (int)qx;
        af[i][b][1] = (int)qy;
      }
    }

    [[maybe_unused]] uint32_t seq_sgpr = 0u;
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
      float xsv;
      if constexpr (DIRECT_B) {
        xsv = xs_cur[0];
      } else if constexpr (kCacheXRow) {
        xsv = xs_cur[j];
      } else {
        const uint32_t t = tok0 + j * 16u;
        xsv = (t < nt) ? as_global(xs)[(size_t)s_tok[t] * sc_cols + kb] : 0.0f;
      }
      wmma::f8v acc[MT];
#pragma unroll
      for (uint32_t b = 0; b < 4u; ++b) {
        const wmma::i2v bf = DIRECT_B
            ? bf_direct[b]
            : load_efrag_mx_sb((b < 2u) ? s_b0 : s_b1, j * 16u, (b & 1u) * 16u, lane);
#pragma unroll
        for (uint32_t i = 0; i < MT; ++i) {
          acc[i] = wmma::mma_fp8(af[i][b], bf, b == 0u ? zero8 : acc[i]);
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i) {
#pragma unroll
        for (uint32_t q = 0; q < 8u; ++q) {
          out[i][j][q] = __builtin_fmaf(acc[i][q], xsv, out[i][j][q]);
        }
      }
      if constexpr (NT >= 2u) {
        if constexpr (MT == 1u) {
          asm volatile("" : "+s"(seq_sgpr) : "v"(out[0][j]) : "memory");
        } else {
          asm volatile("" : "+s"(seq_sgpr) : "v"(out[0][j]), "v"(out[1][j]) : "memory");
        }
      }
    }
  };

  // Single startup barrier covers s_lut (and s_tok when !DIRECT_B). DIRECT_B runs 0 K-loop barriers.
  aff::lds_barrier();
  if constexpr (!DIRECT_B) stage_b(0u);
  PrefQ2A pa[MT];
  load_a_regs(0u, pa);

  float xs_cur[(DIRECT_B || kCacheXRow) ? NT : 1u];
#pragma unroll 1
  for (uint32_t c0 = 0u; c0 < cols; c0 += 128u) {
    const uint32_t kb = c0 >> 7;
    if constexpr (DIRECT_B) {
      xs_cur[0] = live_t ? xs_row0[kb] : 0.0f;
    } else if constexpr (kCacheXRow) {
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) xs_cur[j] = as_global(xs)[(size_t)xrow_off[j] + kb];
    }
    if constexpr (!DIRECT_B) aff::lds_barrier();
    PrefQ2A pa1[MT];
    load_a_regs(c0 + 64u, pa1);
    mma_step(c0, kb, pa, xs_cur);
    if constexpr (!DIRECT_B) {
      aff::lds_barrier();
      stage_b(c0 + 64u);
    }
    if (c0 + 128u < cols) load_a_regs(c0 + 128u, pa);
    if constexpr (!DIRECT_B) aff::lds_barrier();
    mma_step(c0 + 64u, kb, pa1, xs_cur);
    if (c0 + 128u < cols) {
      if constexpr (!DIRECT_B) {
        aff::lds_barrier();
        stage_b(c0 + 128u);
      }
    }
  }

  expert_wmma_store_epilogue<NT, MT, true>(out, y, rscales, wscale, m0, wave, lane, tok0, nt, rows,
                                           yld, y_bf16, y_slot_major);
}

template <uint32_t NT, uint32_t MT, bool BUF_V2 = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gemm_q2_ps_min_waves<NT, MT, false>()),
                                   (expert_gemm_q2_ps_max_waves<NT, MT, false>()))))
#endif
__global__ __launch_bounds__(kEThreads) void expert_gemm_q2_ps_wmma_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, const float* __restrict__ cb,
    float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2 = nullptr, uint32_t allow_cache_pooled = 0u,
    uint32_t z_outer = 0u) {
  constexpr uint32_t kBSz = NT * 16u * 32u;
  __shared__ uint32_t s_lut[2048u];
  alignas(16) __shared__ uint8_t s_b_all[2u * kBSz];
  __shared__ uint32_t s_tok[NT * 16u];
  expert_gemm_q2_ps_wmma_body<NT, MT, BUF_V2, false>(
      tiles, x8, xs, cb, wscale, rows, cols, y_bf16, tiles2, allow_cache_pooled, z_outer,
      s_lut, s_b_all, s_tok);
}

template <uint32_t MT, bool BUF_V2 = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gemm_q2_ps_min_waves<1u, MT, true>()),
                                   (expert_gemm_q2_ps_max_waves<1u, MT, true>()))))
#endif
__global__ __launch_bounds__(kEThreads) void expert_gemm_q2_ps_direct_b_wmma_kernel(
    const ExpertTile* __restrict__ tiles, const uint8_t* __restrict__ x8,
    const float* __restrict__ xs, const float* __restrict__ cb,
    float wscale, uint32_t rows, uint32_t cols, int y_bf16,
    const ExpertTile* __restrict__ tiles2 = nullptr, uint32_t allow_cache_pooled = 0u,
    uint32_t z_outer = 0u) {
  // 8,192 B LDS (s_lut only; 0 s_a, 0 s_b, 0 s_tok) -> 16 waves/SIMD, 0 K-loop barriers.
  __shared__ uint32_t s_lut[2048u];
  expert_gemm_q2_ps_wmma_body<1u, MT, BUF_V2, true>(
      tiles, x8, xs, cb, wscale, rows, cols, y_bf16, tiles2, allow_cache_pooled, z_outer,
      s_lut, nullptr, nullptr);
}

// SwiGLU and the requantise in one pass, so the f32 intermediate never reaches memory. This is
// `batch_quant_fp8_kernel` with its load replaced by the SwiGLU of two arenas and the router weight;
// keeping them separate would write [inter][total] f32 and read it straight back for a value used
// once. Fused, the only thing that lands is the E4M3 the down GEMM consumes.
//
// The weight rides here rather than in the scatter for a reason worth keeping: the quantise picks a
// scale per (slot, 128-row block) from this very data, so a per-slot factor applied BEFORE the
// amax is absorbed into that scale exactly and costs no precision at all.
//
// The clamp is the asymmetric one from Expert.forward in the checkpoint's own inference/model.py --
// gate bounded above only, `up` on both sides -- and is written out here rather than shared with
// the dense SwiGLU so the two cannot drift by someone editing the other file.
constexpr uint32_t kSQTok = 32, kSQThreads = 256;
constexpr uint32_t kSQTokNarrow = 8, kSQThreadsNarrow = 128;

__device__ __forceinline__ uint32_t swiglu_pack4_fp8(float v0, float v1, float v2, float v3,
                                                       float inv) {
  // Clamp, do not trust the round trip: smax is max/448, so max*(1/smax) can land an ulp
  // above 448 in float, and v_cvt_pk_fp8_f32 answers an out-of-range input with NaN rather
  // than saturating -- so the block's own maximum is the element that breaks.
  const float c0 = fminf(fmaxf(v0 * inv, -448.0f), 448.0f);
  const float c1 = fminf(fmaxf(v1 * inv, -448.0f), 448.0f);
  const float c2 = fminf(fmaxf(v2 * inv, -448.0f), 448.0f);
  const float c3 = fminf(fmaxf(v3 * inv, -448.0f), 448.0f);
  int pk = 0;
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, pk, false);
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, pk, true);
  return (uint32_t)pk;
}

template <bool Hadamard32 = false>
__global__ __launch_bounds__(kSQThreads) void expert_swiglu_quant_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, const float* __restrict__ w,
    uint8_t* __restrict__ out, float* __restrict__ scales, uint32_t dim, uint32_t total,
    float limit) {
  __shared__ float tile[128][kSQTok];
  __shared__ float part[8][kSQTok];
  __shared__ float smax[kSQTok];

  const uint32_t tid = threadIdx.x, tt = tid & 31u, kk = tid >> 5;
  const uint32_t t0 = blockIdx.x * kSQTok;
  const uint32_t sl = t0 + tt;
  const uint32_t nkb = dim >> 7;
  const float wv = (sl < total && w) ? w[sl] : 1.0f;

  // blockIdx.y is the 128-column band. Everything here is independent per band — the scale is per
  // (slot, band) and the store is to that band alone — so bands are grid, not a loop. At a prefill
  // chunk `total` alone makes the grid wide enough that it does not matter; at a speculative block
  // it is only a couple of slots, and serialising the bands would leave the card nearly idle.
  for (uint32_t kb = blockIdx.y; kb < nkb; kb += gridDim.y) {
    aff::lds_barrier();
    float m = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
      const uint32_t k = kk + i * 8;
      float v = 0.0f;
      if (sl < total) {
        const size_t o = (size_t)(kb * 128 + k) * total + sl;
        float gv = bf16_to_f32_dev(g[o]), uv = bf16_to_f32_dev(u[o]);
        if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(limit, fmaxf(-limit, uv)); }
        v = (gv / (1.0f + expf(-gv))) * uv * wv;
      }
      if constexpr (Hadamard32) {
        constexpr uint32_t kSignMask = 0x96696996u ^ 0xA53C965Au;
        if ((kSignMask >> (k & 31u)) & 1u) v = -v;
      }
      tile[k][tt ^ ((k >> 4) & 7u)] = v;
      if constexpr (!Hadamard32) m = fmaxf(m, fabsf(v));
    }
    if constexpr (Hadamard32) {
      aff::lds_barrier();
      for (uint32_t stride = 1; stride < 32u; stride <<= 1) {
#pragma unroll
        for (uint32_t b32 = 0; b32 < 4u; ++b32) {
          for (uint32_t pair_idx = kk; pair_idx < 16u; pair_idx += 8u) {
            const uint32_t base = b32 * 32u + (pair_idx / stride) * (2u * stride) + (pair_idx % stride);
            const uint32_t c_a = tt ^ ((base >> 4) & 7u);
            const uint32_t c_b = tt ^ (((base + stride) >> 4) & 7u);
            const float a = tile[base][c_a], b = tile[base + stride][c_b];
            tile[base][c_a] = a + b;
            tile[base + stride][c_b] = a - b;
          }
        }
        aff::lds_barrier();
      }
#pragma unroll
      for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t k = kk + i * 8;
        const uint32_t c_k = tt ^ ((k >> 4) & 7u);
        const float v = tile[k][c_k] * 0.17677669529663689f;
        tile[k][c_k] = v;
        m = fmaxf(m, fabsf(v));
      }
    }
    part[kk][tt] = m;
    aff::lds_barrier();
    if (kk == 0) {
      float mm = part[0][tt];
#pragma unroll
      for (uint32_t i = 1; i < 8; ++i) mm = fmaxf(mm, part[i][tt]);
      smax[tt] = mm > 0.0f ? mm * (1.0f / 448.0f) : 1.0f;
      if (sl < total) scales[(size_t)sl * nkb + kb] = smax[tt];
    }
    aff::lds_barrier();

    const uint32_t wt = tid >> 3, wk = (tid & 7u) * 16;
    const uint32_t swz_wt = wt ^ ((wk >> 4) & 7u);
    if (t0 + wt < total) {
      const float inv = 1.0f / smax[wt];
      uint32_t wo[4];
#pragma unroll
      for (uint32_t q = 0; q < 4; ++q) {
        wo[q] = swiglu_pack4_fp8(
            tile[wk + q * 4 + 0][swz_wt], tile[wk + q * 4 + 1][swz_wt],
            tile[wk + q * 4 + 2][swz_wt], tile[wk + q * 4 + 3][swz_wt], inv);
      }
      *(uint4*)(out + (size_t)(t0 + wt) * dim + kb * 128 + wk) =
          make_uint4(wo[0], wo[1], wo[2], wo[3]);
    }
  }
}

// Narrow-decode non-Hadamard SwiGLU+quant (`kSQTokNarrow = 8`, `4,096 B` tile LDS) for `total <= 64`:
// yields 3-4x more WGs across 32 WGPs with bit-identical FP8 outputs and scales.
__global__ __launch_bounds__(kSQThreadsNarrow) void expert_swiglu_quant_narrow_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, const float* __restrict__ w,
    uint8_t* __restrict__ out, float* __restrict__ scales, uint32_t dim, uint32_t total,
    float limit) {
  __shared__ float tile[128][kSQTokNarrow];
  __shared__ float part[kSQThreadsNarrow >> 5][kSQTokNarrow];
  __shared__ float smax[kSQTokNarrow];

  const uint32_t tid = threadIdx.x, tt = tid & 7u, kk = tid >> 3;
  const uint32_t t0 = blockIdx.x * kSQTokNarrow;
  const uint32_t sl = t0 + tt;
  const uint32_t nkb = dim >> 7;
  const float wv = (sl < total && w) ? w[sl] : 1.0f;

  for (uint32_t kb = blockIdx.y; kb < nkb; kb += gridDim.y) {
    if (kb > blockIdx.y) aff::lds_barrier();
    float m = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t k = kk + i * 16u;
      float v = 0.0f;
      if (sl < total) {
        const size_t o = (size_t)(kb * 128u + k) * total + sl;
        float gv = bf16_to_f32_dev(g[o]), uv = bf16_to_f32_dev(u[o]);
        if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(limit, fmaxf(-limit, uv)); }
        v = (gv / (1.0f + expf(-gv))) * uv * wv;
      }
      tile[k][tt ^ ((k >> 4) & 7u)] = v;
      m = fmaxf(m, fabsf(v));
    }
    m = fmaxf(m, aff::dpp_xor_lane<16u>(m));
    m = fmaxf(m, aff::dpp_xor_lane<8u>(m));
    if ((tid & 24u) == 0u) part[tid >> 5][tt] = m;
    aff::lds_barrier();
    if (tid < kSQTokNarrow) {
      const float mm = fmaxf(fmaxf(part[0][tt], part[1][tt]), fmaxf(part[2][tt], part[3][tt]));
      const float sc = mm > 0.0f ? mm * (1.0f / 448.0f) : 1.0f;
      smax[tt] = sc;
      if (sl < total) scales[(size_t)sl * nkb + kb] = sc;
    }
    aff::lds_barrier();

    const uint32_t wt = tid >> 4, wk = (tid & 15u) * 8u;
    const uint32_t swz_wt = wt ^ ((wk >> 4) & 7u);
    if (t0 + wt < total) {
      const float inv = 1.0f / smax[wt];
      const uint32_t w0 = swiglu_pack4_fp8(
          tile[wk + 0u][swz_wt], tile[wk + 1u][swz_wt],
          tile[wk + 2u][swz_wt], tile[wk + 3u][swz_wt], inv);
      const uint32_t w1 = swiglu_pack4_fp8(
          tile[wk + 4u][swz_wt], tile[wk + 5u][swz_wt],
          tile[wk + 6u][swz_wt], tile[wk + 7u][swz_wt], inv);
      *(uint2*)(out + (size_t)(t0 + wt) * dim + kb * 128u + wk) = make_uint2(w0, w1);
    }
  }
}

template <int VPL, uint32_t MASK>
__device__ __forceinline__ void expert_fwht_xstage(float* v, uint32_t lane) {
  const uint32_t sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
  for (int j = 0; j < VPL; ++j) {
    const float o = aff::dpp_xor_lane<MASK>(v[j]);
    v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
  }
}

// Wave32 DPP Hadamard32 butterfly + direct coalesced pack: eliminates 6 LDS butterfly barriers,
// `part`/`smax` scratch, and the second tile pass while producing bit-identical FP8 outputs.
__global__ __launch_bounds__(kSQThreads) void expert_swiglu_quant_dpp_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, const float* __restrict__ w,
    uint8_t* __restrict__ out, float* __restrict__ scales, uint32_t dim, uint32_t total,
    float limit) {
  __shared__ float tile[128][kSQTok + 1];

  const uint32_t tid = threadIdx.x, tt = tid & 31u, kk = tid >> 5;
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t t0 = blockIdx.x * kSQTok;
  const uint32_t sl = t0 + tt;
  const uint32_t nkb = dim >> 7;
  const float wv = (sl < total && w) ? w[sl] : 1.0f;
  constexpr uint32_t kSignMask = 0x96696996u ^ 0xA53C965Au;

  for (uint32_t kb = blockIdx.y; kb < nkb; kb += gridDim.y) {
    if (kb > blockIdx.y) aff::lds_barrier();
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
      const uint32_t k = kk + i * 8;
      float v = 0.0f;
      if (sl < total) {
        const size_t o = (size_t)(kb * 128 + k) * total + sl;
        float gv = bf16_to_f32_dev(g[o]), uv = bf16_to_f32_dev(u[o]);
        if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(limit, fmaxf(-limit, uv)); }
        v = (gv / (1.0f + expf(-gv))) * uv * wv;
      }
      if ((kSignMask >> (k & 31u)) & 1u) v = -v;
      tile[k][tt] = v;
    }
    aff::lds_barrier();

    constexpr uint32_t kWaves = kSQThreads >> 5;
    for (uint32_t tbase = 0u; tbase < kSQTok; tbase += kWaves) {
      const uint32_t tok = tbase + wave;
      const uint32_t tok_idx = t0 + tok;
      if (tok_idx >= total) continue;
      float v[4];
#pragma unroll
      for (uint32_t b32 = 0u; b32 < 4u; ++b32) v[b32] = tile[b32 * 32u + lane][tok];
      expert_fwht_xstage<4, 1u>(v, lane);
      expert_fwht_xstage<4, 2u>(v, lane);
      expert_fwht_xstage<4, 4u>(v, lane);
      expert_fwht_xstage<4, 8u>(v, lane);
      expert_fwht_xstage<4, 16u>(v, lane);
      float m = 0.0f;
#pragma unroll
      for (uint32_t b32 = 0u; b32 < 4u; ++b32) {
        v[b32] *= 0.17677669529663689f;
        m = fmaxf(m, fabsf(v[b32]));
      }
      m = aff::wave_reduce_max_dpp(m);
      const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
      if (lane == 0u) scales[(size_t)tok_idx * nkb + kb] = sc;
      const float inv = 1.0f / sc;
#pragma unroll
      for (uint32_t b32 = 0u; b32 < 4u; ++b32) {
        const float c = fminf(fmaxf(v[b32] * inv, -448.0f), 448.0f);
        const uint32_t q =
            (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0, false) & 0xffu;
        const uint32_t p1 = aff::dpp_xor_lane<1u>(q);
        const uint32_t pair = ((lane & 1u) == 0u) ? (q | (p1 << 8)) : 0u;
        const uint32_t p2 = aff::dpp_xor_lane<2u>(pair);
        const uint32_t quad = pair | (p2 << 16);
        if ((lane & 3u) == 0u) {
          *(uint32_t*)(out + (size_t)tok_idx * dim + kb * 128u + b32 * 32u + lane) = quad;
        }
      }
    }
  }
}

// ---- Track 610B B3: Single-pass fused Gate + Up + SwiGLU + E4M3-requant kernels ---------------
// Each 256-thread (8-wave) CTA owns kGUM = 128 output rows = exactly one 128-element E4M3 scale
// block (1152 = 9 x 128). Both Gate and Up accumulators stay in registers; `s_b` (x8) and `s_lut`
// (for Q2P875) are loaded once; SwiGLU + per-128-row amax + hardware E4M3 pack execute in-place
// with `s_amax[8][16]` (512 B) aliased onto `s_b_all`, eliminating all `bg_`/`bu_` VRAM traffic.
constexpr uint32_t kGUWaves = 8u;
constexpr uint32_t kGUThreads = kGUWaves * kWave;
constexpr uint32_t kGUM = kGUWaves * 16u;

template <uint32_t NT, bool HasRscales>
__device__ __forceinline__ void expert_gu_swiglu_q8_epilogue(
    const wmma::f8v (&out_g)[NT], const wmma::f8v (&out_u)[NT],
    const uint16_t* __restrict__ rscales_g, const uint16_t* __restrict__ rscales_u,
    float wscale, float limit, const float* __restrict__ slot_w,
    uint8_t* __restrict__ out_q8, float* __restrict__ out_scales,
    uint32_t rows, uint32_t m0, uint32_t kb, uint32_t nkb, uint32_t slot_off_base,
    uint32_t nt_sub, uint32_t wave, uint32_t lane, float* s_amax) {
  const uint32_t fc = lane & 15u;
  const uint32_t hlf = lane >> 4;
  const uint32_t r0 = m0 + wave * 16u + hlf * 8u;

  float rs_g[HasRscales ? 8u : 1u];
  float rs_u[HasRscales ? 8u : 1u];
  if constexpr (HasRscales) {
#pragma unroll
    for (uint32_t q = 0u; q < 8u; ++q) {
      const uint32_t row = r0 + q;
      rs_g[q] = rscales_g
                    ? (bf16_to_f32_dev(aff::load_nt<true>(&as_global(rscales_g)[row])) * wscale)
                    : wscale;
      rs_u[q] = rscales_u
                    ? (bf16_to_f32_dev(aff::load_nt<true>(&as_global(rscales_u)[row])) * wscale)
                    : wscale;
    }
  }

  // Ensure all waves finished reading `s_b_all` before aliasing `s_amax[8][16]` onto it.
  aff::lds_barrier();

#pragma unroll
  for (uint32_t j = 0u; j < NT; ++j) {
    const uint32_t t = j * 16u + fc;
    const uint32_t slot = slot_off_base + t;
    const bool live = (t < nt_sub);
    float yv[8];
    float m = 0.0f;
    if (live) {
      const float wv = slot_w ? as_global(slot_w)[slot] : 1.0f;
#pragma unroll
      for (uint32_t q = 0u; q < 8u; ++q) {
        const float sg = HasRscales ? rs_g[q] : wscale;
        const float su = HasRscales ? rs_u[q] : wscale;
        float gv = out_g[j][q] * sg;
        float uv = out_u[j][q] * su;
        if (limit > 0.0f) {
          gv = fminf(gv, limit);
          uv = fminf(limit, fmaxf(-limit, uv));
        }
        const float v = (gv / (1.0f + expf(-gv))) * uv * wv;
        yv[q] = v;
        m = fmaxf(m, fabsf(v));
      }
    } else {
#pragma unroll
      for (uint32_t q = 0u; q < 8u; ++q) yv[q] = 0.0f;
    }
    m = fmaxf(m, aff::dpp_xor_lane<16u>(m));
    if (j > 0u) aff::lds_barrier();
    if (hlf == 0u) s_amax[wave * 16u + fc] = m;
    aff::lds_barrier();
    float mm = s_amax[0u * 16u + fc];
#pragma unroll
    for (uint32_t ww = 1u; ww < kGUWaves; ++ww) {
      mm = fmaxf(mm, s_amax[ww * 16u + fc]);
    }
    const float sc = (mm > 0.0f) ? (mm * (1.0f / 448.0f)) : 1.0f;
    if (live) {
      if (wave == 0u && hlf == 0u) {
        as_global_mut(out_scales)[(size_t)slot * nkb + kb] = sc;
      }
      const float inv = 1.0f / sc;
      const uint32_t w0 = swiglu_pack4_fp8(yv[0], yv[1], yv[2], yv[3], inv);
      const uint32_t w1 = swiglu_pack4_fp8(yv[4], yv[5], yv[6], yv[7], inv);
      *(AFF_GLOBAL uint2*)(as_global_mut(out_q8) + (size_t)slot * rows + r0) = make_uint2(w0, w1);
    }
  }
}

__device__ __forceinline__ void expert_gu_splitk_store_partials(
    const wmma::f8v& out_g, const wmma::f8v& out_u, float* __restrict__ partial,
    uint32_t tile_idx, uint32_t kb, uint32_t nkb, uint32_t sk, uint32_t stride_t,
    uint32_t nt_sub, uint32_t wave, uint32_t lane) {
  const uint32_t fc = lane & 15u;
  const uint32_t hlf = lane >> 4;
  const uint32_t nt_eff = (nt_sub < stride_t) ? nt_sub : stride_t;
  if (fc >= nt_eff) return;
  const uint32_t r_local0 = wave * 16u + hlf * 8u;
  const size_t slice_elems = (size_t)stride_t * 2u * 128u;
  const size_t base = (((size_t)tile_idx * nkb + kb) * 4u + sk) * slice_elems;
  const size_t goff = base + (size_t)(fc * 2u + 0u) * 128u + r_local0;
  const size_t uoff = base + (size_t)(fc * 2u + 1u) * 128u + r_local0;
  *(AFF_GLOBAL float4*)(as_global_mut(partial) + goff + 0u) =
      make_float4(out_g[0], out_g[1], out_g[2], out_g[3]);
  *(AFF_GLOBAL float4*)(as_global_mut(partial) + goff + 4u) =
      make_float4(out_g[4], out_g[5], out_g[6], out_g[7]);
  *(AFF_GLOBAL float4*)(as_global_mut(partial) + uoff + 0u) =
      make_float4(out_u[0], out_u[1], out_u[2], out_u[3]);
  *(AFF_GLOBAL float4*)(as_global_mut(partial) + uoff + 4u) =
      make_float4(out_u[4], out_u[5], out_u[6], out_u[7]);
}

template <bool HasRscales>
__global__ __launch_bounds__(128) void expert_gu_splitk_swiglu_q8_reduce_kernel(
    const float* __restrict__ partial, const ExpertTile* __restrict__ tiles_gate,
    const ExpertTile* __restrict__ tiles_up, const uint32_t* __restrict__ tok_base,
    const float* __restrict__ slot_w, uint8_t* __restrict__ out_q8,
    float* __restrict__ out_scales, uint32_t rows, uint32_t stride_t,
    float wscale, float limit) {
  __shared__ float s_wmax[4];
  const uint32_t kb = blockIdx.x;
  const uint32_t tile_idx = blockIdx.y;
  const uint32_t r_local = threadIdx.x;
  const uint32_t wave = r_local >> 5;
  const uint32_t lane = r_local & 31u;
  const uint32_t m0 = kb * 128u;
  const uint32_t row = m0 + r_local;
  const uint32_t nkb = rows >> 7;

  const ExpertTile tile_g = tiles_gate[tile_idx];
  const uint32_t nt = tile_g.nt;
  if (!nt) return;
  const ExpertTile tile_u = tiles_up[tile_idx];
  const uint32_t nt_eff = (nt < stride_t) ? nt : stride_t;
  const uint32_t slot_off = (tok_base && tile_g.tok) ? (uint32_t)(tile_g.tok - tok_base) : 0u;

  float rs_g = wscale;
  float rs_u = wscale;
  if constexpr (HasRscales) {
    if (tile_g.rscales) {
      rs_g = bf16_to_f32_dev(aff::load_nt<true>(&as_global(tile_g.rscales)[row])) * wscale;
    }
    if (tile_u.rscales) {
      rs_u = bf16_to_f32_dev(aff::load_nt<true>(&as_global(tile_u.rscales)[row])) * wscale;
    }
  }

  const size_t slice_elems = (size_t)stride_t * 2u * 128u;
  const size_t blk_base = ((size_t)tile_idx * nkb + kb) * 4u * slice_elems;
  const AFF_GLOBAL float* const p0 = as_global(partial) + blk_base + 0u * slice_elems + r_local;
  const AFF_GLOBAL float* const p1 = as_global(partial) + blk_base + 1u * slice_elems + r_local;
  const AFF_GLOBAL float* const p2 = as_global(partial) + blk_base + 2u * slice_elems + r_local;
  const AFF_GLOBAL float* const p3 = as_global(partial) + blk_base + 3u * slice_elems + r_local;

  for (uint32_t t = 0u; t < nt_eff; ++t) {
    const uint32_t slot = slot_off + t;
    const float wv = slot_w ? as_global(slot_w)[slot] : 1.0f;
    const size_t goff = (size_t)(t * 2u + 0u) * 128u;
    const size_t uoff = (size_t)(t * 2u + 1u) * 128u;
    const float sg = ((p0[goff] + p1[goff]) + p2[goff]) + p3[goff];
    const float su = ((p0[uoff] + p1[uoff]) + p2[uoff]) + p3[uoff];
    float gv = sg * rs_g;
    float uv = su * rs_u;
    if (limit > 0.0f) {
      gv = fminf(gv, limit);
      uv = fminf(limit, fmaxf(-limit, uv));
    }
    const float v = (gv / (1.0f + expf(-gv))) * uv * wv;

    const float m = aff::wave_reduce_max_dpp(fabsf(v));
    if (lane == 0u) s_wmax[wave] = m;
    aff::lds_barrier();
    const float mm = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    const float sc = (mm > 0.0f) ? (mm * (1.0f / 448.0f)) : 1.0f;
    if (r_local == 0u) {
      as_global_mut(out_scales)[(size_t)slot * nkb + kb] = sc;
    }
    const float inv = 1.0f / sc;
    const float c = fminf(fmaxf(v * inv, -448.0f), 448.0f);
    const uint32_t q = (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0, false) & 0xffu;
    const uint32_t q1 = aff::dpp_xor_lane<1u>(q);
    const uint32_t pair = ((lane & 1u) == 0u) ? (q | (q1 << 8)) : 0u;
    const uint32_t p2v = aff::dpp_xor_lane<2u>(pair);
    const uint32_t quad = pair | (p2v << 16);
    if ((lane & 3u) == 0u) {
      *(AFF_GLOBAL uint32_t*)(as_global_mut(out_q8) + (size_t)slot * rows + m0 + r_local) = quad;
    }
    if (t + 1u < nt_eff) aff::lds_barrier();
  }
}

template <uint32_t NT, bool BUF_V2, bool DEINTERLEAVE, bool LOWM_BCAST, bool SPLITK,
          bool BF8_FOLD = false>
__global__ __launch_bounds__(kGUThreads) void expert_gu_swiglu_q8_mxfp4_ps_kernel(
    const ExpertTile* __restrict__ tiles_gate, const ExpertTile* __restrict__ tiles_up,
    const uint8_t* __restrict__ x8, const float* __restrict__ xs,
    const uint32_t* __restrict__ tok_base, const float* __restrict__ slot_w,
    uint8_t* __restrict__ out_q8, float* __restrict__ out_scales,
    uint32_t rows, uint32_t cols, float wscale, float limit,
    uint32_t allow_cache_pooled, float* __restrict__ splitk_partial = nullptr,
    uint32_t splitk_stride_t = 0u, uint32_t lowm_max_nt = 2u) {
  static_assert(NT == 1u || NT == 2u || NT == 4u, "Fused GU MXFP4 PS supports NT in {1,2,4}");
  static_assert(!LOWM_BCAST || NT == 1u, "Fused GU LOWM_BCAST requires NT == 1");
  static_assert(!SPLITK || NT == 1u, "Fused GU SPLITK requires NT == 1");
  static_assert(!BF8_FOLD || DEINTERLEAVE, "Fused GU BF8_FOLD requires DEINTERLEAVE");

  constexpr uint32_t kBSz = NT * 16u * 32u;
  alignas(16) __shared__ uint8_t s_b_all[2u * kBSz];
  __shared__ uint32_t s_tok[NT * 16u];

  const ExpertTile tile_g = tiles_gate[blockIdx.y];
  const uint32_t tok_start = (!SPLITK && NT == 4u) ? (blockIdx.z * 64u) : 0u;
  if (tok_start >= tile_g.nt || !rows || !cols) return;
  const ExpertTile tile_u = tiles_up[blockIdx.y];

  const uint32_t rem_nt = tile_g.nt - tok_start;
  const uint32_t nt_sub = (rem_nt < NT * 16u) ? rem_nt : (NT * 16u);
  const uint32_t slot_off_base =
      ((tok_base && tile_g.tok) ? (uint32_t)(tile_g.tok - tok_base) : 0u) + tok_start;
  const uint32_t* const tok_sub = tile_g.tok ? (tile_g.tok + tok_start) : nullptr;
  const bool cache_pooled =
      (allow_cache_pooled != 0u) && ((tile_g.ld & 0x80000000u) != 0u);

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = tid >> 5;
  const uint32_t kb_row = blockIdx.x;
  const uint32_t m0 = kb_row * kGUM;
  const uint32_t nkb = rows >> 7;
  const uint32_t rt_cnt = rows >> 4;
  const uint32_t wave_rt = wave_uniform((m0 >> 4) + wave);
  const uint32_t sc_cols = (cols + 127u) >> 7;
  const uint32_t tok0 = wmma::frag_c(lane);

  constexpr bool kCanLowM = LOWM_BCAST && (NT == 1u);
  const bool use_lowm = kCanLowM && (nt_sub <= lowm_max_nt);

  if (!use_lowm) {
    for (uint32_t sn = tid; sn < NT * 16u; sn += kGUThreads) {
      s_tok[sn] = (sn < nt_sub) ? (tok_sub ? as_global(tok_sub)[sn] : (tok_start + sn)) : 0u;
    }
  }

  wmma::f8v out_g[NT], out_u[NT];
#pragma unroll
  for (uint32_t j = 0u; j < NT; ++j) {
    out_g[j] = wmma::acc_zero();
    out_u[j] = wmma::acc_zero();
  }

  uint32_t xrow_off[NT];
  if (!use_lowm) {
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
      const uint32_t t = tok0 + j * 16u;
      xrow_off[j] =
          (t < nt_sub) ? (tok_sub ? as_global(tok_sub)[t] : (tok_start + t)) * sc_cols : 0u;
    }
  }

  const bool cp_u = wave_uniform(cache_pooled ? 1u : 0u) != 0u;
  const uint8_t* const data_g = tile_g.data;
  const uint8_t* const data_u = tile_u.data;
  const AFF_CONST uint8_t* const fields_g = as_const((const uint8_t*)uniform_ptr(tile_g.fields));
  const AFF_CONST uint8_t* const fields_u = as_const((const uint8_t*)uniform_ptr(tile_u.fields));
  const aff::gfx12_rsrc_t rsrc_dg = aff::make_gfx12_rsrc(data_g);
  const aff::gfx12_rsrc_t rsrc_du = aff::make_gfx12_rsrc(data_u);

  uint32_t c_beg = 0u, c_end = cols;
  [[maybe_unused]] const uint32_t sk = SPLITK ? blockIdx.z : 0u;
  if constexpr (SPLITK) {
    splitk_col_range(cols, sk, c_beg, c_end);
  }

  struct PrefGuMx {
    uint2 dg;
    uint2 du;
  };

  auto load_gu_mode = [&](uint32_t c32, PrefGuMx& p, auto cache_tag) {
    constexpr bool kCachePooled = decltype(cache_tag)::value;
    constexpr int kThData = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNt;
    const uint32_t g = wave_uniform(c32 >> 6);
    const uint32_t h32 = wave_uniform((c32 >> 5) & 1u);
    if (wave_rt < rt_cnt) {
      const size_t blk = ((size_t)g * rt_cnt + wave_rt) * 2u + h32;
      if constexpr (BUF_V2) {
        const uint32_t doff = (uint32_t)(blk * 256u + (size_t)lane * 8u);
        p.dg = aff::buf_load_u32x2<kThData>(rsrc_dg, doff);
        p.du = aff::buf_load_u32x2<kThData>(rsrc_du, doff);
      } else {
        const size_t doff = blk * 256u + (size_t)lane * 8u;
        p.dg = aff::load_uint2_nt<!kCachePooled>(as_global(data_g + doff));
        p.du = aff::load_uint2_nt<!kCachePooled>(as_global(data_u + doff));
      }
    } else {
      p.dg = make_uint2(0u, 0u);
      p.du = make_uint2(0u, 0u);
    }
  };
  auto load_gu = [&](uint32_t c32, PrefGuMx& p) {
    if (cp_u) load_gu_mode(c32, p, std::true_type{});
    else      load_gu_mode(c32, p, std::false_type{});
  };

  auto stage_b = [&](uint32_t buf, uint32_t c32) {
    uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
    for (uint32_t idx = tid; idx < NT * 16u * 2u; idx += kGUThreads) {
      const uint32_t sn = idx >> 1;
      const uint32_t sk_off = (idx & 1u) * 16u;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (sn < nt_sub) {
        const auto* p = as_global(x8 + (size_t)s_tok[sn] * cols + c32 + sk_off);
        v = *(const AFF_GLOBAL uint4*)p;
      }
      *(uint2*)(s_b + mxfp4_sb_lds_off(sn, sk_off + 0u)) = make_uint2(v.x, v.y);
      *(uint2*)(s_b + mxfp4_sb_lds_off(sn, sk_off + 8u)) = make_uint2(v.z, v.w);
    }
  };

  const wmma::f8v zero8 = wmma::acc_zero();
  auto run_one_mat = [&](const uint2& d_w, const aff::aff_u32x4& sc4,
                         wmma::f8v (&out_m)[NT], const uint8_t* s_b,
                         const float (&xs_cur)[NT], bool lowm_mode,
                         const wmma::i2v (&bf_lowm)[kCanLowM ? 2u : 1u]) {
    [[maybe_unused]] const bool hi_half = (lane >= 16u);
    [[maybe_unused]] const uint32_t sc_lo = hi_half ? sc4[2] : sc4[0];
    [[maybe_unused]] const uint32_t sc_hi = hi_half ? sc4[3] : sc4[1];
    [[maybe_unused]] float ws[BF8_FOLD ? 1u : 8u];
    if constexpr (!BF8_FOLD) {
#pragma unroll
      for (uint32_t q = 0u; q < 8u; ++q) {
        const uint32_t sh = (q & 3u) * 8u;
        const uint32_t e = (((q < 4u) ? sc_lo : sc_hi) >> sh) & 0xFFu;
        ws[q] = e8m0_to_f32(e);
      }
    }
    wmma::i2v af[2];
    uint32_t q0, q1;
    if constexpr (BF8_FOLD) {
      const uint32_t e = mxfp4_sc4_lane_exp(sc4, lane);
      uint32_t lut_lo, lut_hi;
      mxfp4_bf8_lut(e, lut_lo, lut_hi);
      mxfp4_unpack_8_deinterleaved_bf8_lut(d_w.x, lut_lo, lut_hi, q0, q1);
      af[0][0] = (int)q0; af[0][1] = (int)q1;
      mxfp4_unpack_8_deinterleaved_bf8_lut(d_w.y, lut_lo, lut_hi, q0, q1);
      af[1][0] = (int)q0; af[1][1] = (int)q1;
    } else if constexpr (DEINTERLEAVE) {
      mxfp4_unpack_8_deinterleaved(d_w.x, q0, q1);
      af[0][0] = (int)q0; af[0][1] = (int)q1;
      mxfp4_unpack_8_deinterleaved(d_w.y, q0, q1);
      af[1][0] = (int)q0; af[1][1] = (int)q1;
    } else {
      mxfp4_unpack_8(d_w.x, q0, q1);
      af[0][0] = (int)q0; af[0][1] = (int)q1;
      mxfp4_unpack_8(d_w.y, q0, q1);
      af[1][0] = (int)q0; af[1][1] = (int)q1;
    }
    [[maybe_unused]] uint32_t seq_sgpr = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
      const float xsv = xs_cur[j];
      wmma::f8v acc;
#pragma unroll
      for (uint32_t kk = 0u; kk < 2u; ++kk) {
        wmma::i2v bf;
        if constexpr (kCanLowM) {
          bf = lowm_mode ? bf_lowm[kk] : load_efrag_mx_sb(s_b, j * 16u, kk * 16u, lane);
        } else {
          bf = load_efrag_mx_sb(s_b, j * 16u, kk * 16u, lane);
        }
        if constexpr (BF8_FOLD) {
          acc = wmma::mma_bf8_fp8(af[kk], bf, kk == 0u ? zero8 : acc);
        } else {
          acc = wmma::mma_fp8(af[kk], bf, kk == 0u ? zero8 : acc);
        }
      }
      if constexpr (BF8_FOLD) {
        const float xsv_s = xsv * 0x1p-8f;
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
          out_m[j][q] = __builtin_fmaf(acc[q], xsv_s, out_m[j][q]);
        }
      } else {
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
          out_m[j][q] = __builtin_fmaf(acc[q], ws[q] * xsv, out_m[j][q]);
        }
      }
      if constexpr (NT >= 2u) {
        asm volatile("" : "+s"(seq_sgpr) : "v"(out_m[j]) : "memory");
      }
    }
  };

  const bool live_lowm = (tok0 < nt_sub);
  const uint32_t k0_half = wmma::frag_k0(lane);
  auto mma_gu_step = [&](uint32_t buf, uint32_t c32, const PrefGuMx& p,
                         const float (&xs_cur)[NT], bool lowm_mode,
                         [[maybe_unused]] const AFF_GLOBAL uint8_t* x8_lowm) {
    wmma::i2v bf_lowm[kCanLowM ? 2u : 1u];
    if constexpr (kCanLowM) {
      if (lowm_mode) {
        if (live_lowm) {
          const aff::aff_u32x2 v0 =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_lowm + c32 + k0_half);
          const aff::aff_u32x2 v1 =
              *(const AFF_GLOBAL aff::aff_u32x2*)(x8_lowm + c32 + 16u + k0_half);
          bf_lowm[0][0] = (int)v0[0]; bf_lowm[0][1] = (int)v0[1];
          bf_lowm[1][0] = (int)v1[0]; bf_lowm[1][1] = (int)v1[1];
        } else {
          bf_lowm[0][0] = 0; bf_lowm[0][1] = 0;
          bf_lowm[1][0] = 0; bf_lowm[1][1] = 0;
        }
      }
    }
    const uint32_t g = wave_uniform(c32 >> 6);
    const uint32_t h32 = wave_uniform((c32 >> 5) & 1u);
    const size_t blk = ((size_t)g * rt_cnt + wave_rt) * 2u + h32;
    const uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
    const aff::aff_u32x4 scg = (wave_rt < rt_cnt)
        ? *(const AFF_CONST aff::aff_u32x4*)(fields_g + blk * 16u)
        : aff::aff_u32x4{0u, 0u, 0u, 0u};
    run_one_mat(p.dg, scg, out_g, s_b, xs_cur, lowm_mode, bf_lowm);
    const aff::aff_u32x4 scu = (wave_rt < rt_cnt)
        ? *(const AFF_CONST aff::aff_u32x4*)(fields_u + blk * 16u)
        : aff::aff_u32x4{0u, 0u, 0u, 0u};
    run_one_mat(p.du, scu, out_u, s_b, xs_cur, lowm_mode, bf_lowm);
  };

  if (c_beg < c_end) {
    if constexpr (kCanLowM) {
      if (use_lowm) {
        // GL2-coherent per-lane global loads on active token lanes (tok0 < nt_sub <= lowm_max_nt).
        const uint32_t lowm_tid =
            live_lowm ? (tok_sub ? as_global(tok_sub)[tok0] : (tok_start + tok0)) : 0u;
        const AFF_GLOBAL uint8_t* const x8_lowm = as_global(x8) + (size_t)lowm_tid * cols;
        const AFF_GLOBAL float* const xs_lowm = as_global(xs) + (size_t)lowm_tid * sc_cols;
        PrefGuMx pa0{};
        load_gu(c_beg, pa0);
        float xs_cur[NT];
#pragma unroll 1
        for (uint32_t c64 = c_beg; c64 < c_end; c64 += 64u) {
          const uint32_t kb = c64 >> 7;
          if ((c64 & 64u) == 0u) {
            xs_cur[0] = live_lowm ? xs_lowm[kb] : 0.0f;
          }
          PrefGuMx pa1{};
          load_gu(c64 + 32u, pa1);
          mma_gu_step(0u, c64, pa0, xs_cur, true, x8_lowm);
          if (c64 + 64u < c_end) load_gu(c64 + 64u, pa0);
          mma_gu_step(1u, c64 + 32u, pa1, xs_cur, true, x8_lowm);
        }
      }
    }
    if (!use_lowm) {
      aff::lds_barrier();
      PrefGuMx pa0{};
      load_gu(c_beg, pa0);
      stage_b(0u, c_beg);
      float xs_cur[NT];
#pragma unroll 1
      for (uint32_t c64 = c_beg; c64 < c_end; c64 += 64u) {
        const uint32_t kb = c64 >> 7;
        if ((c64 & 64u) == 0u) {
#pragma unroll
          for (uint32_t j = 0u; j < NT; ++j)
            xs_cur[j] = as_global(xs)[(size_t)xrow_off[j] + kb];
        }
        aff::lds_barrier();
        PrefGuMx pa1{};
        load_gu(c64 + 32u, pa1);
        stage_b(1u, c64 + 32u);
        mma_gu_step(0u, c64, pa0, xs_cur, false, nullptr);
        aff::lds_barrier();
        if (c64 + 64u < c_end) {
          load_gu(c64 + 64u, pa0);
          stage_b(0u, c64 + 64u);
        }
        mma_gu_step(1u, c64 + 32u, pa1, xs_cur, false, nullptr);
      }
    }
  }

  if constexpr (SPLITK) {
    expert_gu_splitk_store_partials(out_g[0], out_u[0], splitk_partial, blockIdx.y, kb_row, nkb,
                                    sk, splitk_stride_t, nt_sub, wave, lane);
    return;
  }

  expert_gu_swiglu_q8_epilogue<NT, false>(
      out_g, out_u, nullptr, nullptr, wscale, limit, slot_w, out_q8, out_scales,
      rows, m0, kb_row, nkb, slot_off_base, nt_sub, wave, lane,
      reinterpret_cast<float*>(s_b_all));
}

template <uint32_t NT>
constexpr int expert_gu_q2_min_waves() {
  if constexpr (NT == 1u) return 12;
  if constexpr (NT == 2u) return 10;
  return 8;
}

template <uint32_t NT>
constexpr int expert_gu_q2_max_waves() {
  if constexpr (NT == 1u) return 16;
  if constexpr (NT == 2u) return 12;
  return 10;
}

template <uint32_t NT, bool BUF_V2, bool HALFTR_DEDUP, bool LOWM_BCAST, bool SPLITK>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((expert_gu_q2_min_waves<NT>()),
                                   (expert_gu_q2_max_waves<NT>()))))
#endif
__global__ __launch_bounds__(kGUThreads) void expert_gu_swiglu_q8_q2_kernel(
    const ExpertTile* __restrict__ tiles_gate, const ExpertTile* __restrict__ tiles_up,
    const uint8_t* __restrict__ x8, const float* __restrict__ xs, const float* __restrict__ cb,
    const uint32_t* __restrict__ tok_base, const float* __restrict__ slot_w,
    uint8_t* __restrict__ out_q8, float* __restrict__ out_scales,
    uint32_t rows, uint32_t cols, float wscale, float limit,
    uint32_t allow_cache_pooled, float* __restrict__ splitk_partial = nullptr,
    uint32_t splitk_stride_t = 0u, uint32_t lowm_max_nt = 2u) {
  static_assert(NT == 1u || NT == 2u || NT == 4u, "Fused GU Q2 supports NT in {1,2,4}");
  static_assert(!LOWM_BCAST || NT == 1u, "Fused GU Q2 LOWM_BCAST requires NT == 1");
  static_assert(!SPLITK || NT == 1u, "Fused GU Q2 SPLITK requires NT == 1");

  constexpr uint32_t kLutW = fmt_variants(kFmtQuad2S) * 1024u;  // 2048 dwords = 8 KiB
  constexpr uint32_t kASz = kGUM * kEMxPitch;                   // 128 * 64 = 8 KiB (wave-private)
  constexpr uint32_t kBSz = NT * 16u * kEMxPitch;
  __shared__ uint32_t s_lut[kLutW];
  alignas(16) __shared__ uint8_t s_a[kASz];
  alignas(16) __shared__ uint8_t s_b_all[2u * kBSz];
  __shared__ uint32_t s_tok[NT * 16u];

  const ExpertTile tile_g = tiles_gate[blockIdx.y];
  const uint32_t tok_start = (!SPLITK && NT == 4u) ? (blockIdx.z * 64u) : 0u;
  if (tok_start >= tile_g.nt || !rows || !cols) return;
  const ExpertTile tile_u = tiles_up[blockIdx.y];

  const uint32_t rem_nt = tile_g.nt - tok_start;
  const uint32_t nt_sub = (rem_nt < NT * 16u) ? rem_nt : (NT * 16u);
  const uint32_t slot_off_base =
      ((tok_base && tile_g.tok) ? (uint32_t)(tile_g.tok - tok_base) : 0u) + tok_start;
  const uint32_t* const tok_sub = tile_g.tok ? (tile_g.tok + tok_start) : nullptr;
  const bool cache_pooled =
      (allow_cache_pooled != 0u) && ((tile_g.ld & 0x80000000u) != 0u);

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = tid >> 5;
  const uint32_t sm = tid >> 1;             // 0..127: wave * 16 + (lane >> 1), wave-private!
  const uint32_t sblk = (tid & 1u) * 2u;    // 0 or 2 (2 blocks of 16 cols per thread)
  const uint32_t kb_row = blockIdx.x;
  const uint32_t m0 = kb_row * kGUM;
  const uint32_t nkb = rows >> 7;
  const uint32_t sc_cols = cols >> 7;
  const uint32_t tok0 = wmma::frag_c(lane);

  {
    const auto* cb4 = (const AFF_GLOBAL uint32_t*)cb;
    for (uint32_t e = tid; e < kLutW; e += kGUThreads) s_lut[e] = cb4[e];
  }

  constexpr bool kCanLowM = LOWM_BCAST && (NT == 1u);
  const bool use_lowm = kCanLowM && (nt_sub <= lowm_max_nt);

  if (!use_lowm) {
    for (uint32_t sn = tid; sn < NT * 16u; sn += kGUThreads) {
      s_tok[sn] = (sn < nt_sub) ? (tok_sub ? as_global(tok_sub)[sn] : (tok_start + sn)) : 0u;
    }
  }

  wmma::f8v out_g[NT], out_u[NT];
#pragma unroll
  for (uint32_t j = 0u; j < NT; ++j) {
    out_g[j] = wmma::acc_zero();
    out_u[j] = wmma::acc_zero();
  }

  const AFF_GLOBAL float* xrow[NT];
  if (!use_lowm) {
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
      const uint32_t t = tok0 + j * 16u;
      xrow[j] = as_global(xs) +
                (t < nt_sub ? (size_t)(tok_sub ? as_global(tok_sub)[t] : (tok_start + t)) * sc_cols
                            : (size_t)0);
    }
  }

  const bool cp_u = wave_uniform(cache_pooled ? 1u : 0u) != 0u;
  const uint8_t* const data_g = tile_g.data;
  const uint8_t* const fields_g = tile_g.fields;
  const uint8_t* const data_u = tile_u.data;
  const uint8_t* const fields_u = tile_u.fields;
  const aff::gfx12_rsrc_t rsrc_dg = aff::make_gfx12_rsrc(data_g);
  const aff::gfx12_rsrc_t rsrc_fg = aff::make_gfx12_rsrc(fields_g);
  const aff::gfx12_rsrc_t rsrc_du = aff::make_gfx12_rsrc(data_u);
  const aff::gfx12_rsrc_t rsrc_fu = aff::make_gfx12_rsrc(fields_u);

  uint32_t c_beg = 0u, c_end = cols;
  [[maybe_unused]] const uint32_t sk = SPLITK ? blockIdx.z : 0u;
  if constexpr (SPLITK) {
    splitk_col_range(cols, sk, c_beg, c_end);
  }

  using u16_ua = uint16_t __attribute__((aligned(1)));
  struct PrefGuQ2 {
    uint32_t w0, w1, w2, f01, f2;
  };

  auto load_q2_mode = [&](uint32_t c0, const uint8_t* data_m, const uint8_t* fields_m,
                          const aff::gfx12_rsrc_t& rsrc_d, const aff::gfx12_rsrc_t& rsrc_f,
                          auto cache_tag) -> PrefGuQ2 {
    constexpr bool kCachePooled = decltype(cache_tag)::value;
    constexpr int kThData = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNt;
    constexpr int kThFields = kCachePooled ? aff::kGfx12ThRt : aff::kGfx12ThNtHt;
    auto ld_w = [&](const auto* ptr) {
      if constexpr (kCachePooled) return *ptr;
      else return __builtin_nontemporal_load(ptr);
    };
    PrefGuQ2 p{};
    const uint32_t row = m0 + sm;
    if (row < rows) {
      const size_t g = (size_t)(c0 / kEK) * rows + row;
      if constexpr (HALFTR_DEDUP) {
        if (sblk == 0u) {
          if constexpr (BUF_V2) {
            const uint32_t goff = (uint32_t)(g * 20u);
            const uint3 w3 = aff::buf_load_u32x3<kThData>(rsrc_d, goff);
            p.w0 = w3.x; p.w1 = w3.y; p.w2 = w3.z;
            const uint32_t foff = (uint32_t)(g * 3u);
            const uint32_t f0 = aff::buf_load_u8<kThFields>(rsrc_f, foff);
            const uint32_t f1 = aff::buf_load_u8<kThFields>(rsrc_f, foff + 1u);
            p.f01 = f0 | (f1 << 8);
            p.f2  = aff::buf_load_u8<kThFields>(rsrc_f, foff + 2u);
          } else {
            const auto* g32 = (const AFF_GLOBAL uint32_t*)as_global(data_m + g * 20u);
            p.w0 = ld_w(&g32[0]); p.w1 = ld_w(&g32[1]); p.w2 = ld_w(&g32[2]);
            const AFF_GLOBAL uint8_t* fp0 = as_global(fields_m + g * 3u);
            p.f01 = (uint32_t)ld_w((const AFF_GLOBAL u16_ua*)fp0);
            p.f2  = (uint32_t)ld_w(&fp0[2]);
          }
        } else {
          if constexpr (BUF_V2) {
            const uint32_t goff = (uint32_t)(g * 20u + 12u);
            const uint2 w2 = aff::buf_load_u32x2<kThData>(rsrc_d, goff);
            p.w1 = w2.x; p.w2 = w2.y;
          } else {
            const auto* g32 = (const AFF_GLOBAL uint32_t*)as_global(data_m + g * 20u);
            p.w1 = ld_w(&g32[3]); p.w2 = ld_w(&g32[4]);
          }
        }
      } else {
        if constexpr (BUF_V2) {
          const uint32_t goff = (uint32_t)(g * 20u + (sblk ? 8u : 0u));
          const uint3 w3 = aff::buf_load_u32x3<kThData>(rsrc_d, goff);
          p.w0 = w3.x; p.w1 = w3.y; p.w2 = w3.z;
          if (sblk == 0u) {
            const uint32_t foff = (uint32_t)(g * 3u);
            const uint32_t f0 = aff::buf_load_u8<kThFields>(rsrc_f, foff);
            const uint32_t f1 = aff::buf_load_u8<kThFields>(rsrc_f, foff + 1u);
            p.f01 = f0 | (f1 << 8);
            p.f2  = aff::buf_load_u8<kThFields>(rsrc_f, foff + 2u);
          }
        } else {
          const auto* g32 = (const AFF_GLOBAL uint32_t*)as_global(data_m + g * 20u);
          const auto* gp = g32 + (sblk ? 2u : 0u);
          p.w0 = ld_w(&gp[0]); p.w1 = ld_w(&gp[1]); p.w2 = ld_w(&gp[2]);
          if (sblk == 0u) {
            const AFF_GLOBAL uint8_t* fp0 = as_global(fields_m + g * 3u);
            p.f01 = (uint32_t)ld_w((const AFF_GLOBAL u16_ua*)fp0);
            p.f2  = (uint32_t)ld_w(&fp0[2]);
          }
        }
      }
    }
    return p;
  };
  auto load_q2_g = [&](uint32_t c0) -> PrefGuQ2 {
    if (cp_u) return load_q2_mode(c0, data_g, fields_g, rsrc_dg, rsrc_fg, std::true_type{});
    return load_q2_mode(c0, data_g, fields_g, rsrc_dg, rsrc_fg, std::false_type{});
  };
  auto load_q2_u = [&](uint32_t c0) -> PrefGuQ2 {
    if (cp_u) return load_q2_mode(c0, data_u, fields_u, rsrc_du, rsrc_fu, std::true_type{});
    return load_q2_mode(c0, data_u, fields_u, rsrc_du, rsrc_fu, std::false_type{});
  };

  auto decode_store_a = [&](const PrefGuQ2& p) {
    uint32_t w0 = p.w0;
    uint32_t f24 = p.f01 | (p.f2 << 16);
    if constexpr (HALFTR_DEDUP) {
      const uint32_t w0_partner = aff::dpp_xor_lane<1u>(p.w2);
      if (sblk != 0u) w0 = w0_partner;
    }
    const uint32_t f24_partner = aff::dpp_xor_lane<1u>(f24);
    if (sblk != 0u) f24 = f24_partner;
    const uint32_t w1 = p.w1, w2 = p.w2;
    const uint32_t fsh0 = sblk * 6u;
    const bool live_row = (m0 + sm < rows);
#pragma unroll
    for (uint32_t bb = 0u; bb < 2u; ++bb) {
      uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
      if (live_row) {
        const uint32_t field = (f24 >> (fsh0 + bb * 6u)) & 63u;
        uint64_t win;
        if (sblk == 0u) {
          win = (bb == 0u) ? ((uint64_t)w0 | ((uint64_t)(w1 & 0xFFu) << 32))
                           : ((uint64_t)(w1 >> 8) | ((uint64_t)(w2 & 0xFFFFu) << 24));
        } else {
          win = (bb == 0u) ? ((uint64_t)(w0 >> 16) | ((uint64_t)(w1 & 0xFFFFFFu) << 16))
                           : ((uint64_t)(w1 >> 24) | ((uint64_t)w2 << 8));
        }
        const uint32_t add = (field & 7u) * 0x08080808u;
        const uint32_t* tab = s_lut + ((field >> 5) & 1u) * 1024u;
        const uint32_t neg = (field & 8u) * 0x10101010u;
        const uint32_t rsh = (field & 16u) ? 16u : 0u;
        auto dec1 = [&](uint32_t idx) -> uint32_t {
          uint32_t q = (tab[(uint32_t)((win >> (10u * idx)) & 1023u)] + add) ^ neg;
          return __builtin_amdgcn_alignbit(q, q, rsh);
        };
        q0 = dec1(0u); q1 = dec1(1u); q2 = dec1(2u); q3 = dec1(3u);
      }
      const uint32_t k0 = sblk * 16u + bb * 16u;
      *(uint2*)(s_a + mxfp4_lds_off(sm, k0))      = make_uint2(q0, q1);
      *(uint2*)(s_a + mxfp4_lds_off(sm, k0 + 8u)) = make_uint2(q2, q3);
    }
  };

  auto stage_b = [&](uint32_t buf, uint32_t c0) {
    uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
    for (uint32_t idx = tid; idx < NT * 16u * 2u; idx += kGUThreads) {
      const uint32_t sn = idx >> 1;
      const uint32_t sk_off = (idx & 1u) * 32u;
      const bool live = sn < nt_sub && c0 + sk_off + 32u <= cols;
      uint4 v = make_uint4(0u, 0u, 0u, 0u), w = make_uint4(0u, 0u, 0u, 0u);
      if (live) {
        const auto* p = as_global(x8 + (size_t)s_tok[sn] * cols + c0 + sk_off);
        v = *(const AFF_GLOBAL uint4*)p;
        w = *(const AFF_GLOBAL uint4*)(p + 16u);
      }
      const uint2 gr[4] = {make_uint2(v.x, v.y), make_uint2(v.z, v.w),
                           make_uint2(w.x, w.y), make_uint2(w.z, w.w)};
#pragma unroll
      for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t k = sk_off + g * 8u;
        *(uint2*)(s_b + mxfp4_lds_off(sn, k)) = gr[g];
      }
    }
  };

  const wmma::f8v zero8 = wmma::acc_zero();
  auto mma_one_q2_sb = [&](uint32_t buf, wmma::f8v (&out_m)[NT], const float (&xs_cur)[NT]) {
    const uint8_t* const s_b = s_b_all + (size_t)buf * kBSz;
    [[maybe_unused]] uint32_t seq_sgpr = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
      wmma::f8v acc;
#pragma unroll
      for (uint32_t ksi = 0u; ksi < 4u; ++ksi) {
        const uint32_t ks = ksi * wmma::kK;
        const wmma::i2v af = load_efrag_mx(s_a, wave * 16u, ks, lane);
        const wmma::i2v bf = load_efrag_mx(s_b, j * 16u, ks, lane);
        acc = wmma::mma_fp8(af, bf, ksi == 0u ? zero8 : acc);
      }
      const float s = xs_cur[j];
#pragma unroll
      for (uint32_t q = 0u; q < 8u; ++q) {
        out_m[j][q] = __builtin_fmaf(acc[q], s, out_m[j][q]);
      }
      if constexpr (NT >= 2u) {
        asm volatile("" : "+s"(seq_sgpr) : "v"(out_m[j]) : "memory");
      }
    }
  };

  // Single barrier covers s_lut (and s_tok when !use_lowm).
  aff::lds_barrier();

  if (c_beg < c_end) {
    PrefGuQ2 pg = load_q2_g(c_beg);
    if (!use_lowm) stage_b(0u, c_beg);

    if constexpr (kCanLowM) {
      if (use_lowm) {
        // GL2-coherent per-lane global loads on active token lanes (tok0 < nt_sub <= lowm_max_nt).
        const bool live_lowm = (tok0 < nt_sub);
        const uint32_t k0_half = wmma::frag_k0(lane);
        const uint32_t lowm_tid =
            live_lowm ? (tok_sub ? as_global(tok_sub)[tok0] : (tok_start + tok0)) : 0u;
        const AFF_GLOBAL uint8_t* const x8_lowm = as_global(x8) + (size_t)lowm_tid * cols;
        const AFF_GLOBAL float* const xs_lowm = as_global(xs) + (size_t)lowm_tid * sc_cols;
        auto mma_one_q2_lowm = [&](uint32_t c_cur, wmma::f8v& out_m, float xs_v) {
          wmma::f8v acc;
#pragma unroll
          for (uint32_t ksi = 0u; ksi < 4u; ++ksi) {
            const uint32_t ks = ksi * 16u;
            const wmma::i2v af = load_efrag_mx(s_a, wave * 16u, ks, lane);
            wmma::i2v bf;
            if (live_lowm) {
              const aff::aff_u32x2 v =
                  *(const AFF_GLOBAL aff::aff_u32x2*)(x8_lowm + c_cur + ks + k0_half);
              bf[0] = (int)v[0];
              bf[1] = (int)v[1];
            } else {
              bf[0] = 0;
              bf[1] = 0;
            }
            acc = wmma::mma_fp8(af, bf, ksi == 0u ? zero8 : acc);
          }
#pragma unroll
          for (uint32_t q = 0u; q < 8u; ++q) {
            out_m[q] = __builtin_fmaf(acc[q], xs_v, out_m[q]);
          }
        };
#pragma unroll 1
        for (uint32_t c0 = c_beg; c0 < c_end; c0 += kEK) {
          const uint32_t kb = c0 >> 7;
          const float xs_v = live_lowm ? xs_lowm[kb] : 0.0f;
          const uint32_t c_next = c0 + kEK;
          const bool has_next = (c_next < c_end);
          decode_store_a(pg);
          wave_lds_barrier();
          const PrefGuQ2 pu = load_q2_u(c0);
          mma_one_q2_lowm(c0, out_g[0], xs_v);
          wave_lds_barrier();
          decode_store_a(pu);
          wave_lds_barrier();
          if (has_next) pg = load_q2_g(c_next);
          mma_one_q2_lowm(c0, out_u[0], xs_v);
          if (has_next) wave_lds_barrier();
        }
      }
    }
    if (!use_lowm) {
      uint32_t buf_id = 0u;
#pragma unroll 1
      for (uint32_t c0 = c_beg; c0 < c_end; c0 += kEK) {
        const uint32_t kb = c0 >> 7;
        float xs_cur[NT];
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) xs_cur[j] = xrow[j][kb];
        const uint32_t c_next = c0 + kEK;
        const bool has_next = (c_next < c_end);
        decode_store_a(pg);
        aff::lds_barrier();
        const PrefGuQ2 pu = load_q2_u(c0);
        if (has_next) stage_b(buf_id ^ 1u, c_next);
        mma_one_q2_sb(buf_id, out_g, xs_cur);
        wave_lds_barrier();
        decode_store_a(pu);
        wave_lds_barrier();
        if (has_next) pg = load_q2_g(c_next);
        mma_one_q2_sb(buf_id, out_u, xs_cur);
        if (has_next) wave_lds_barrier();
        buf_id ^= 1u;
      }
    }
  }

  if constexpr (SPLITK) {
    expert_gu_splitk_store_partials(out_g[0], out_u[0], splitk_partial, blockIdx.y, kb_row, nkb,
                                    sk, splitk_stride_t, nt_sub, wave, lane);
    return;
  }

  expert_gu_swiglu_q8_epilogue<NT, true>(
      out_g, out_u, tile_g.rscales, tile_u.rscales, wscale, limit, slot_w, out_q8, out_scales,
      rows, m0, kb_row, nkb, slot_off_base, nt_sub, wave, lane,
      reinterpret_cast<float*>(s_b_all));
}

// Coalesced decode scatter (`nb_tok <= 16`, `total <= 192`): each WG of 128 threads owns 8 dims,
// cooperatively loads `y[d][0..total)` coalesced along `slot` into 3 KiB LDS, then reduces in exact
// `i = a..b-1` sequential FP32 order and stores `block[d][0..nb_tok)` coalesced along `t`.
constexpr uint32_t kScatterDecCoalD = 8u;
constexpr uint32_t kScatterDecCoalMaxTotal = 192u;
constexpr uint32_t kScatterDecCoalThreads = 128u;

template <bool K6_FAST = false>
__global__ __launch_bounds__(kScatterDecCoalThreads) void expert_scatter_slots_dec_coal_kernel(
    const uint16_t* __restrict__ y, float* __restrict__ block, const uint32_t* __restrict__ ord,
    const uint32_t* __restrict__ run, uint32_t dim, uint32_t nb_tok, uint32_t nb_stride,
    uint32_t total) {
  __shared__ uint16_t s_y[kScatterDecCoalD][kScatterDecCoalMaxTotal];
  const uint32_t tid = threadIdx.x;
  const uint32_t r = tid >> 4;
  const uint32_t t = tid & 15u;
  const uint32_t d = blockIdx.x * kScatterDecCoalD + r;
  if (d < dim) {
    const uint16_t* __restrict__ yrow = y + (size_t)d * total;
    for (uint32_t s = t; s < total; s += 16u) {
      s_y[r][s] = yrow[s];
    }
  }
  aff::lds_barrier();
  if (d >= dim || t >= nb_tok) return;
  const uint32_t a = run[t], b = run[t + 1u];
  if (a == b) return;
  float acc = 0.0f;
  if constexpr (K6_FAST) {
    if (b - a == 6u) {
      const uint32_t o0 = ord[a + 0u], o1 = ord[a + 1u], o2 = ord[a + 2u];
      const uint32_t o3 = ord[a + 3u], o4 = ord[a + 4u], o5 = ord[a + 5u];
      const uint16_t v0 = s_y[r][o0], v1 = s_y[r][o1], v2 = s_y[r][o2];
      const uint16_t v3 = s_y[r][o3], v4 = s_y[r][o4], v5 = s_y[r][o5];
      {
#pragma clang fp reassociate(off)
        acc = bf16_to_f32_dev(v0) + bf16_to_f32_dev(v1) + bf16_to_f32_dev(v2) +
              bf16_to_f32_dev(v3) + bf16_to_f32_dev(v4) + bf16_to_f32_dev(v5);
      }
      block[(size_t)d * nb_stride + t] += acc;
      return;
    }
  }
  for (uint32_t i = a; i < b; ++i) {
    acc += bf16_to_f32_dev(s_y[r][ord[i]]);
  }
  block[(size_t)d * nb_stride + t] += acc;
}

// Decode scatter fallback (nb_tok in 17..32, total > 192, or AFF_MOE_SCATTER_COAL=0): one WG of
// 64 dims per token so `run[t]`, `run[t+1]`, and `ord[i]` are wave-uniform across 64 dims.
template <bool K6_FAST = false>
__global__ __launch_bounds__(64) void expert_scatter_slots_dec_kernel(
    const uint16_t* __restrict__ y, float* __restrict__ block, const uint32_t* __restrict__ ord,
    const uint32_t* __restrict__ run, uint32_t dim, uint32_t nb_stride, uint32_t total) {
  const uint32_t d = blockIdx.x * 64u + threadIdx.x;
  if (d >= dim) return;
  const uint32_t t = blockIdx.y;
  const uint32_t a = run[t], b = run[t + 1];
  if (a == b) return;
  const uint16_t* __restrict__ row = y + (size_t)d * total;
  float acc = 0.0f;
  if constexpr (K6_FAST) {
    if (b - a == 6u) {
      const uint32_t o0 = ord[a + 0u], o1 = ord[a + 1u], o2 = ord[a + 2u];
      const uint32_t o3 = ord[a + 3u], o4 = ord[a + 4u], o5 = ord[a + 5u];
      const uint16_t v0 = row[o0], v1 = row[o1], v2 = row[o2];
      const uint16_t v3 = row[o3], v4 = row[o4], v5 = row[o5];
      {
#pragma clang fp reassociate(off)
        acc = bf16_to_f32_dev(v0) + bf16_to_f32_dev(v1) + bf16_to_f32_dev(v2) +
              bf16_to_f32_dev(v3) + bf16_to_f32_dev(v4) + bf16_to_f32_dev(v5);
      }
      block[(size_t)d * nb_stride + t] += acc;
      return;
    }
  }
  for (uint32_t i = a; i < b; ++i) acc += bf16_to_f32_dev(row[ord[i]]);
  block[(size_t)d * nb_stride + t] += acc;
}

// Prefill scatter: each WG of 256 threads owns `D` adjacent dims so `run[t]`, `run[t+1]`, and
// `ord[i]` are loaded once across `D` rows while token stores remain coalesced.
template <uint32_t D>
__global__ __launch_bounds__(256) void expert_scatter_slots_wide_kernel(
    const uint16_t* __restrict__ y, float* __restrict__ block, const uint32_t* __restrict__ ord,
    const uint32_t* __restrict__ run, uint32_t dim, uint32_t nb_tok, uint32_t nb_stride,
    uint32_t total) {
  const uint32_t d0 = blockIdx.x * D;
  for (uint32_t t = threadIdx.x; t < nb_tok; t += blockDim.x) {
    const uint32_t a = run[t], b = run[t + 1];
    if (a == b) continue;
    float acc[D];
#pragma unroll
    for (uint32_t k = 0; k < D; ++k) acc[k] = 0.0f;
    for (uint32_t i = a; i < b; ++i) {
      const uint32_t slot = ord[i];
#pragma unroll
      for (uint32_t k = 0; k < D; ++k) {
        if (d0 + k < dim) acc[k] += bf16_to_f32_dev(y[(size_t)(d0 + k) * total + slot]);
      }
    }
#pragma unroll
    for (uint32_t k = 0; k < D; ++k) {
      if (d0 + k < dim) block[(size_t)(d0 + k) * nb_stride + t] += acc[k];
    }
  }
}

// Slot-major prefill scatter (`y` is [total][dim] BF16): each Wave32 streams 128 contiguous dims
// (`256 B` = 1 full cacheline per slot via `uint2`), stages `[16][128]` FP32 in 8,448 B LDS, then
// reads/writes `block[d][t0..t0+15]` as `64 B` coalesced bursts in exact `i = a..b-1` FP32 order.
template <bool FullDim, bool K6_FAST = false>
__global__ __launch_bounds__(256) void expert_scatter_slots_wide_slot_major_kernel(
    const uint16_t* __restrict__ y, float* __restrict__ block, const uint32_t* __restrict__ ord,
    const uint32_t* __restrict__ run, uint32_t dim, uint32_t nb_tok, uint32_t nb_stride) {
  using f32x4_t = float __attribute__((ext_vector_type(4)));
  alignas(16) __shared__ float s_acc[16][132];
  __shared__ uint8_t s_live[16];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = wave_uniform(tid >> 5);
  const uint32_t lane = tid & 31u;
  const uint32_t d0 = blockIdx.x * 128u;
  const uint32_t t0 = blockIdx.y * 16u;
  const uint32_t d_base = d0 + lane * 4u;
  const bool full_blk = FullDim || (d0 + 128u <= dim);
  const bool y_aligned8 = (((uintptr_t)y & 7u) == 0u) && ((dim & 3u) == 0u);

#pragma unroll
  for (uint32_t tt = 0u; tt < 2u; ++tt) {
    const uint32_t tl = tt * 8u + wave;
    const uint32_t t = t0 + tl;
    bool live = false;
    if (t < nb_tok) {
      const uint32_t a = as_const(run)[t];
      const uint32_t b = as_const(run)[t + 1u];
      if (a < b) {
        live = true;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (full_blk && y_aligned8) {
          if constexpr (K6_FAST) {
            if (b - a == 6u) {
              const uint32_t s0 = as_const(ord)[a + 0u], s1 = as_const(ord)[a + 1u];
              const uint32_t s2 = as_const(ord)[a + 2u], s3 = as_const(ord)[a + 3u];
              const uint32_t s4 = as_const(ord)[a + 4u], s5 = as_const(ord)[a + 5u];
              const AFF_GLOBAL uint16_t* const yb = as_global(y) + d_base;
              const aff::aff_u32x2 v0 = *(const AFF_GLOBAL aff::aff_u32x2*)(yb + (size_t)s0 * dim);
              const aff::aff_u32x2 v1 = *(const AFF_GLOBAL aff::aff_u32x2*)(yb + (size_t)s1 * dim);
              const aff::aff_u32x2 v2 = *(const AFF_GLOBAL aff::aff_u32x2*)(yb + (size_t)s2 * dim);
              const aff::aff_u32x2 v3 = *(const AFF_GLOBAL aff::aff_u32x2*)(yb + (size_t)s3 * dim);
              const aff::aff_u32x2 v4 = *(const AFF_GLOBAL aff::aff_u32x2*)(yb + (size_t)s4 * dim);
              const aff::aff_u32x2 v5 = *(const AFF_GLOBAL aff::aff_u32x2*)(yb + (size_t)s5 * dim);
              {
#pragma clang fp reassociate(off)
                acc0 = bf16_to_f32_dev((uint16_t)(v0[0] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v1[0] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v2[0] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v3[0] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v4[0] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v5[0] & 0xFFFFu));
                acc1 = bf16_to_f32_dev((uint16_t)(v0[0] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v1[0] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v2[0] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v3[0] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v4[0] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v5[0] >> 16));
                acc2 = bf16_to_f32_dev((uint16_t)(v0[1] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v1[1] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v2[1] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v3[1] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v4[1] & 0xFFFFu)) +
                       bf16_to_f32_dev((uint16_t)(v5[1] & 0xFFFFu));
                acc3 = bf16_to_f32_dev((uint16_t)(v0[1] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v1[1] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v2[1] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v3[1] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v4[1] >> 16)) +
                       bf16_to_f32_dev((uint16_t)(v5[1] >> 16));
              }
              goto store_acc_sm;
            }
          }
          for (uint32_t i = a; i < b; ++i) {
            const uint32_t slot = as_const(ord)[i];
            const aff::aff_u32x2 v2 =
                *(const AFF_GLOBAL aff::aff_u32x2*)(as_global(y) + (size_t)slot * dim + d_base);
            acc0 += bf16_to_f32_dev((uint16_t)(v2[0] & 0xFFFFu));
            acc1 += bf16_to_f32_dev((uint16_t)(v2[0] >> 16));
            acc2 += bf16_to_f32_dev((uint16_t)(v2[1] & 0xFFFFu));
            acc3 += bf16_to_f32_dev((uint16_t)(v2[1] >> 16));
          }
        } else if (full_blk) {
          for (uint32_t i = a; i < b; ++i) {
            const uint32_t slot = as_const(ord)[i];
            const AFF_GLOBAL uint16_t* const yp = as_global(y) + (size_t)slot * dim + d_base;
            acc0 += bf16_to_f32_dev(yp[0]);
            acc1 += bf16_to_f32_dev(yp[1]);
            acc2 += bf16_to_f32_dev(yp[2]);
            acc3 += bf16_to_f32_dev(yp[3]);
          }
        } else {
          for (uint32_t i = a; i < b; ++i) {
            const uint32_t slot = as_const(ord)[i];
            const AFF_GLOBAL uint16_t* const yp = as_global(y) + (size_t)slot * dim;
            if (d_base + 0u < dim) acc0 += bf16_to_f32_dev(yp[d_base + 0u]);
            if (d_base + 1u < dim) acc1 += bf16_to_f32_dev(yp[d_base + 1u]);
            if (d_base + 2u < dim) acc2 += bf16_to_f32_dev(yp[d_base + 2u]);
            if (d_base + 3u < dim) acc3 += bf16_to_f32_dev(yp[d_base + 3u]);
          }
        }
store_acc_sm:
        *(f32x4_t*)(&s_acc[tl][lane * 4u]) = f32x4_t{acc0, acc1, acc2, acc3};
      }
    }
    if (lane == 0u) s_live[tl] = live ? 1u : 0u;
  }

  aff::lds_barrier();

  const uint32_t t_lane = tid & 15u;
  const uint32_t d_sub = tid >> 4;
  const uint32_t t_out = t0 + t_lane;
  if (!s_live[t_lane]) return;
#pragma unroll
  for (uint32_t d_blk = 0u; d_blk < 8u; ++d_blk) {
    const uint32_t d_local = d_blk * 16u + d_sub;
    const uint32_t d = d0 + d_local;
    if constexpr (!FullDim) {
      if (d >= dim) break;
    }
    ((AFF_GLOBAL float*)block)[(size_t)d * nb_stride + t_out] += s_acc[t_lane][d_local];
  }
}

__global__ __launch_bounds__(256) void expert_scatter_slots_summed_kernel(
    const uint16_t* __restrict__ y, float* __restrict__ block, const uint32_t* __restrict__ ord,
    const uint32_t* __restrict__ run, uint32_t nb_tok, uint32_t nb_stride, uint32_t total,
    bool first_pass) {
  const uint16_t* __restrict__ row = y + (size_t)blockIdx.x * total;
  for (uint32_t t = threadIdx.x; t < nb_tok; t += blockDim.x) {
    const uint32_t a = run[t], b = run[t + 1];
    if (a == b) {
      if (first_pass) {
        block[(size_t)blockIdx.x * nb_stride + t] = 0.0f;
      }
      continue;
    }
    float acc = 0.0f;
    for (uint32_t i = a; i < b; ++i) acc += bf16_to_f32_dev(row[ord[i]]);
    if (first_pass) {
      block[(size_t)blockIdx.x * nb_stride + t] = acc;
    } else {
      block[(size_t)blockIdx.x * nb_stride + t] += acc;
    }
  }
}

// Each matrix carries its own activation. The down projections of six experts share an output vector
// but not an input, so batching them needs this form. `x` is read from global: it is per-matrix, so
// staging it in LDS would have to be redone for every matrix anyway.
template <bool NT_LOAD>
__global__ __launch_bounds__(kThreads) void expert_gemv_multix_kernel(
    BatchPtrs p,
    const float* __restrict__ weights,
    uint32_t n_mats,
    const float* __restrict__ cb,
    float* __restrict__ y,
    uint32_t rows, uint32_t cols) {

  __shared__ float s_cb[4 * 32 * 2];
  __shared__ uint32_t s_code[kWavesPerBlock][320];
  __shared__ uint32_t s_field[kWavesPerBlock][48];

  const int tid  = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  for (int i = tid; i < 4 * 32 * 2; i += kThreads) s_cb[i] = cb[i];
  aff::lds_barrier();

  const uint32_t nblk = cols / 16;
  const uint32_t bpl  = nblk / kWave;
  const uint32_t code_words_row  = cols / 2 * 5 / 8 / 4;
  const uint32_t field_words_row = nblk * 6 / 8 / 4;
  const uint32_t field_bytes_lane = bpl * 6 / 8;

  for (uint32_t row = blockIdx.x * kWavesPerBlock + wave; row < rows;
       row += gridDim.x * kWavesPerBlock) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t m = 0; m < n_mats; ++m) {
      const float rs = bf16_to_f32_dev(aff::load_nt<NT_LOAD>(&as_global(p.rscales[m])[row])) *
                       weights[m];
      if (rs == 0.0f) continue;
      const float* xm = p.xs[m];
      const AFF_GLOBAL uint32_t* crow =
          as_global((const uint32_t*)(p.data[m]) + (size_t)row * code_words_row);
      const AFF_GLOBAL uint32_t* frow =
          as_global((const uint32_t*)(p.scales[m]) + (size_t)row * field_words_row);
      for (uint32_t i = lane; i < code_words_row; i += kWave)
        s_code[wave][i] = aff::load_nt<NT_LOAD>(&crow[i]);
      for (uint32_t i = lane; i < field_words_row; i += kWave)
        s_field[wave][i] = aff::load_nt<NT_LOAD>(&frow[i]);
      if (m + 1u < n_mats) {
        const uint32_t code_bytes = code_words_row * 4u;
        const int cl = (int)((code_bytes + 127u) >> 7);
        s_prefetch_data_u((const uint32_t*)(p.data[m + 1u]) + (size_t)row * code_words_row,
                          cl > 31 ? 31 : cl);
      }
      s_wait_ds_only();
      __builtin_amdgcn_wave_barrier();

      const uint32_t nwords = bpl * 5 / 4;
      const uint32_t base_w = lane * bpl * 5 / 4;
      const uint32_t fbyte = lane * field_bytes_lane;
      const uint32_t fa = fbyte & ~3u;
      const uint64_t fwin =
          (((uint64_t)s_field[wave][fa / 4 + 1] << 32) | s_field[wave][fa / 4]) >> ((fbyte - fa) * 8);
      for (uint32_t b = 0; b < bpl; ++b) {
        const uint32_t field = (uint32_t)((fwin >> (b * 6)) & 63u);
        const float bs = rs * (float)(field & 15u);
        if (bs == 0.0f) continue;
        const float* lut = s_cb + (size_t)(field >> 4) * 64;
        const uint32_t cbit = b * 40;
        const uint32_t w = cbit >> 5;
        const uint32_t lo = s_code[wave][base_w + w];
        const uint32_t hi = (w + 1u < nwords) ? s_code[wave][base_w + w + 1u] : 0u;
        const uint64_t win = (((uint64_t)hi << 32) | lo) >> (cbit & 31);
        const float* xb = xm + (size_t)(lane * bpl + b) * 16;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
          const uint32_t c0 = (uint32_t)((win >> (5 * (i + 0))) & 31u);
          const uint32_t c1 = (uint32_t)((win >> (5 * (i + 1))) & 31u);
          const uint32_t c2 = (uint32_t)((win >> (5 * (i + 2))) & 31u);
          const uint32_t c3 = (uint32_t)((win >> (5 * (i + 3))) & 31u);
          s0 = fmaf(lut[c0 * 2 + 0], xb[(i + 0) * 2 + 0], s0);
          s1 = fmaf(lut[c1 * 2 + 0], xb[(i + 1) * 2 + 0], s1);
          s2 = fmaf(lut[c2 * 2 + 0], xb[(i + 2) * 2 + 0], s2);
          s3 = fmaf(lut[c3 * 2 + 0], xb[(i + 3) * 2 + 0], s3);
          s0 = fmaf(lut[c0 * 2 + 1], xb[(i + 0) * 2 + 1], s0);
          s1 = fmaf(lut[c1 * 2 + 1], xb[(i + 1) * 2 + 1], s1);
          s2 = fmaf(lut[c2 * 2 + 1], xb[(i + 2) * 2 + 1], s2);
          s3 = fmaf(lut[c3 * 2 + 1], xb[(i + 3) * 2 + 1], s3);
        }
        acc0 = fmaf(bs, s0, acc0);
        acc1 = fmaf(bs, s1, acc1);
        acc2 = fmaf(bs, s2, acc2);
        acc3 = fmaf(bs, s3, acc3);
      }
      __builtin_amdgcn_wave_barrier();
    }
    const float total = wave_reduce_add((acc0 + acc1) + (acc2 + acc3));
    if (lane == 0) y[row] += total;
  }
}

// The colgroup-major decode matvec: lane = row instead of lane = column.
//
// The row-major kernel put one row per wave and split its columns across lanes, which coalesced the
// code loads. The batched GEMM cannot use that mapping — it needs 32 rows at once, and row-major
// puts those a row stride apart — so the layout changed for it and the two kernels share one buffer.
// Turning the mapping inside out brings the coalescing back: lane l owns row r0+l for the whole
// matrix, so at each column group the 32 lanes' spans are adjacent. Three things follow: the codes
// need no LDS staging (a lane's bytes go straight to registers as five dwords), each lane holds a
// complete row dot product so there is no wave reduction, and the store coalesces as well. The cost
// is that the `rs == 0` and `bs == 0` skips are per-lane now, and rare enough not to matter.
//
// This is decode's routed-expert matvec and the only reader of the packed planes decode reaches, so
// it must understand exactly the wire formats the batched WMMA kernel does. FMT is templated for the
// same reason it is there: an A/B changes the decode and nothing else, and a mismatch is a link
// error rather than silently wrong numbers. The quad table stays PACKED rather than expanded to
// floats so the block scale is an exponent add and the sign an xor — the same two integer ops the
// WMMA path uses, on the same bytes, so the two cannot drift.
//
// One matrix, RB rows a lane, this wave's slice of the column groups. Factored out because both the
// accumulating kernel and the split-output one call it, and two copies of a decode have drifted
// apart in this file before.
//
// RB blocks rows because the activation dominates the load issue: per column group a lane issues a
// couple of loads for codes and fields against sixteen for the activation, and every lane and every
// row in the block wants the same values. RB rows share one activation window, so blocking rows cuts
// loads per FMA without touching the activation count at all.
//
// `row[r]` are the RB rows this lane owns; they are kWave apart, so each row's 32 lanes still read
// 32 consecutive `idx` and the code loads stay coalesced.
template <uint32_t FMT, uint32_t RB, bool NT_LOAD = true>
__device__ __forceinline__ void tr_mat_dot_rb(const BatchPtrs& p, uint32_t m,
                                              const uint32_t* __restrict__ row,
                                              const bool* __restrict__ live,
                                              uint32_t g_lo, uint32_t g_hi, uint32_t rows,
                                              const uint32_t* __restrict__ s_lut,
                                              float* __restrict__ sacc) {
  const uint8_t* __restrict__ dm = p.data[m];
  const uint8_t* __restrict__ fm = p.scales[m];
  // The activation dominates this loop's VMEM instruction count while being a few percent of its
  // bytes, and it arrives at a wave-uniform address — every lane and every row wants the same
  // floats. As a generic pointer it compiles to flat_load_b128, which also waits on the LDS counter;
  // as constant the uniform address scalarises off the vector memory pipe entirely.
  const AFF_CONST float* __restrict__ xm = as_const(p.xs[m]);
  const float* const s_cb = (const float*)s_lut;
  // One column group's weights for the RB rows this lane owns.
  auto fetch = [&](uint32_t g, uint32_t* a0, uint32_t* a1, uint32_t* a2, uint32_t* a3, uint32_t* a4,
                   uint32_t* af) {
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) {
      a0[r] = a1[r] = a2[r] = a3[r] = a4[r] = af[r] = 0;
      if (live[r]) {
        const size_t idx = (size_t)g * rows + row[r];
        // idx*20 is a multiple of 4 for every idx, and the plane is exactly ng*rows*20 bytes, so
        // the fifth dword of the last lane of the last group is the last dword of the plane —
        // this addressing needs no tail padding, where row-major did.
        const auto* c32 = (const AFF_GLOBAL uint32_t*)(dm + idx * 20);
        a0[r] = aff::load_nt<NT_LOAD>(&c32[0]);
        a1[r] = aff::load_nt<NT_LOAD>(&c32[1]);
        a2[r] = aff::load_nt<NT_LOAD>(&c32[2]);
        a3[r] = aff::load_nt<NT_LOAD>(&c32[3]);
        a4[r] = aff::load_nt<NT_LOAD>(&c32[4]);
        // `idx * 3` is 1-byte aligned (odd for odd idx), so read 2+1 bytes via aff_u16_ua.
        const auto* fp = as_global(fm + idx * 3);
        af[r] = (uint32_t)aff::load_nt<NT_LOAD>((const AFF_GLOBAL aff::aff_u16_ua*)fp) |
                ((uint32_t)aff::load_nt<NT_LOAD>(&fp[2]) << 16);
      }
    }
  };
#pragma unroll
  for (uint32_t r = 0; r < RB; ++r) sacc[r] = 0.0f;
  // No software pipelining here: fetching group g+1 while g decodes does not pay.
  // The other waves already hide that latency, and a prefetch still waits immediately on the field
  // bytes anyway, because `fetch` folds them into f24 before storing.
  for (uint32_t g = g_lo; g < g_hi; ++g) {
    uint32_t w0[RB], w1[RB], w2[RB], w3[RB], w4[RB], f24[RB];
    fetch(g, w0, w1, w2, w3, w4, f24);
    // Every lane in the wave wants the SAME 64 activations, so this is one request broadcast, not
    // 32 — and now it feeds RB rows rather than one.
    const auto* xg = xm + (size_t)g * kEK;
#pragma unroll
    for (uint32_t bb = 0; bb < 4; ++bb) {
      const auto* xb = xg + bb * 16;
      float xr[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) xr[k] = xb[k];
#pragma unroll
      for (uint32_t r = 0; r < RB; ++r) {
        const uint32_t field = (f24[r] >> (bb * 6)) & 63u;
        const uint32_t lo = bb == 0 ? w0[r] : bb == 1 ? w1[r] : bb == 2 ? w2[r] : w3[r];
        const uint32_t hi = bb == 0 ? w1[r] : bb == 1 ? w2[r] : bb == 2 ? w3[r] : w4[r];
        const uint64_t win = ((((uint64_t)hi) << 32) | lo) >> (((bb * 5) & 3u) * 8);
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (fmt_is_quad(FMT)) {
          // The block scale is already inside the bytes: `+ (e << 3)` per byte is a multiply by
          // 2^e, and the row scale carries the bias (see block_scale_from_code). So there is no
          // `bs` factor here at all, which is one fewer FMA per 16 weights than the pair form.
          constexpr uint32_t kVSh = 3u + (fmt_has_sign(FMT) ? 1u : 0u) +
                                          (fmt_has_rot2(FMT) ? 1u : 0u);
          const uint32_t* lut = s_lut + ((field >> kVSh) & (fmt_variants(FMT) - 1u)) * 1024u;
          const uint32_t add = (field & 7u) * 0x08080808u;
          const uint32_t neg = fmt_has_sign(FMT) ? (field & 8u) * 0x10101010u : 0u;
          // The 2-byte rotate as a funnel shift by a variable amount rather than a rotate under a
          // select. `alignbit(q, q, s)` is `(((u64)q << 32) | q) >> s` truncated, so s=16 is exactly
          // (q >> 16) | (q << 16) and s=0 is q — one instruction either way, where the conditional
          // form needs an alignbit and a v_cndmask. `rsh` is per block field, so it hoists out of
          // the unrolled quad loop.
          const uint32_t rsh = (fmt_has_rot2(FMT) && (field & 16u)) ? 16u : 0u;
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            uint32_t q = (lut[(uint32_t)((win >> (10 * i)) & 1023u)] + add) ^ neg;
            if constexpr (fmt_has_rot2(FMT)) q = __builtin_amdgcn_alignbit(q, q, rsh);
            // The whole quad in two instructions. This kernel is ALU-bound and the decode is the
            // ALU, so unpacking E4M3 a byte at a time dominated it; v_cvt_pk_f32_fp8 does two at a
            // time and gfx1201 has it. See e4m3_decode_pk.
            const aff_f32x2 d01 = e4m3_decode_pk<false>(q);
            const aff_f32x2 d23 = e4m3_decode_pk<true>(q);
            s0 = fmaf(d01.x, xr[i * 4 + 0], s0);
            s1 = fmaf(d01.y, xr[i * 4 + 1], s1);
            s0 = fmaf(d23.x, xr[i * 4 + 2], s0);
            s1 = fmaf(d23.y, xr[i * 4 + 3], s1);
          }
          sacc[r] += s0 + s1;
        } else {
          const float bs = (float)(field & 15u);
          const float* lut = s_cb + (size_t)(field >> 4) * 64;
#pragma unroll
          for (int i = 0; i < 8; i += 2) {
            const uint32_t c0 = (uint32_t)((win >> (5 * (i + 0))) & 31u);
            const uint32_t c1 = (uint32_t)((win >> (5 * (i + 1))) & 31u);
            s0 = fmaf(lut[c0 * 2 + 0], xr[(i + 0) * 2 + 0], s0);
            s1 = fmaf(lut[c1 * 2 + 0], xr[(i + 1) * 2 + 0], s1);
            s0 = fmaf(lut[c0 * 2 + 1], xr[(i + 0) * 2 + 1], s0);
            s1 = fmaf(lut[c1 * 2 + 1], xr[(i + 1) * 2 + 1], s1);
          }
          sacc[r] = fmaf(bs, s0 + s1, sacc[r]);
        }
      }
    }
  }
}

// One matrix, one row — the RB=1 case, kept as the name the accumulating kernel calls.
template <uint32_t FMT, bool NT_LOAD = true>
__device__ __forceinline__ float tr_mat_dot(const BatchPtrs& p, uint32_t m, uint32_t row, bool live,
                                            uint32_t g_lo, uint32_t g_hi, uint32_t rows,
                                            const uint32_t* __restrict__ s_lut) {
  float acc = 0.0f;
  tr_mat_dot_rb<FMT, 1, NT_LOAD>(p, m, &row, &live, g_lo, g_hi, rows, s_lut, &acc);
  return acc;
}

// Factored out of the kernel so the accumulating form and the split-output one cannot drift.
template <uint32_t FMT, uint32_t NW = (uint32_t)kWavesPerBlock, bool NT_LOAD = true>
__device__ __forceinline__ void expert_gemv_tr_body(
    const BatchPtrs& p,
    const float* __restrict__ weights,
    uint32_t n_mats,
    const float* __restrict__ cb,
    float* __restrict__ y,
    uint32_t rows, uint32_t cols) {

  constexpr uint32_t kNWThreads = NW * kWave;
  constexpr uint32_t kLutW = fmt_is_quad(FMT) ? fmt_variants(FMT) * 1024u : 4u * 32u * 2u;
  __shared__ uint32_t s_lut[kLutW];
  __shared__ float s_part[NW][kWave];
  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = wave_uniform(tid / kWave);
  float* const s_cb = (float*)s_lut;
  for (uint32_t i = tid; i < kLutW; i += kNWThreads) s_lut[i] = ((const uint32_t*)cb)[i];
  aff::lds_barrier();

  const uint32_t ng = cols / kEK;              // column groups: 4 blocks, 20 code bytes, 3 field
  // THE WAVES OF A BLOCK SPLIT THE COLUMNS, NOT THE ROWS. Giving each wave its own 32 rows is the
  // obvious reading of lane-per-row and starves the grid — the whole matvec becomes rows/32 waves.
  // Instead a block owns 32 rows and all of the columns, and its NW waves take 1/NW of the
  // column groups each. The NW partial sums per row then reduce through LDS in a FIXED order, so
  // the result is deterministic; an atomicAdd would be simpler and would make decode irreproducible
  // run to run.
  const uint32_t gpw = (ng + NW - 1) / NW;
  const uint32_t g_lo = wave * gpw, g_hi = g_lo + gpw < ng ? g_lo + gpw : ng;
  for (uint32_t r0 = blockIdx.x * kWave; r0 < rows; r0 += gridDim.x * kWave) {
    const uint32_t row = r0 + lane;
    const bool live = row < rows;
    float acc = 0.0f;
    for (uint32_t m = 0; m < n_mats; ++m) {
      const float rs =
          live ? bf16_to_f32_dev(aff::load_nt<NT_LOAD>(&as_global(p.rscales[m])[row])) * weights[m]
               : 0.0f;
      acc = fmaf(rs, tr_mat_dot<FMT, NT_LOAD>(p, m, row, live, g_lo, g_hi, rows, s_lut), acc);
    }
    // The block's column-partials for this row, summed in wave order and stored once.
    aff::lds_barrier();
    s_part[wave][lane] = acc;
    aff::lds_barrier();
    if (wave == 0) {
      float t = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < NW; ++w) t += s_part[w][lane];
      if (live) y[row] += t;      // 32 lanes, 32 consecutive floats — the store coalesces too
    }
  }
  (void)s_cb;
}

template <uint32_t FMT, uint32_t NW = (uint32_t)kWavesPerBlock, bool NT_LOAD = true>
__global__ __launch_bounds__(NW * kWave) void expert_gemv_kernel_tr(
    BatchPtrs p,
    const float* __restrict__ weights,
    uint32_t n_mats,
    const float* __restrict__ cb,
    float* __restrict__ y,
    uint32_t rows, uint32_t cols) {
  expert_gemv_tr_body<FMT, NW, NT_LOAD>(p, weights, n_mats, cb, y, rows, cols);
}

// Split output: n_mats matrices of identical shape, each writing its own vector.
//
// The accumulating kernel above is the `down` form, where every expert sums into one hidden vector.
// Gate and up each write their own intermediate, so they would otherwise be one launch per matrix —
// and a matvec that small reads well under what its bytes stream at.
//
// So the grid covers (matrix, row) instead of row, and the matrix loop disappears. `rows` is a
// multiple of kWave for every expert shape here, so a 32-row block never straddles two matrices and
// the LDS reduction is unchanged. The store is a store rather than an accumulate, which also retires
// the memset that had to zero the scratch buffer first.
template <uint32_t FMT, uint32_t RB, uint32_t NW = (uint32_t)kWavesPerBlock, bool NT_LOAD = true>
__device__ __forceinline__ void expert_gemv_tr_split_body(
    const BatchPtrs& p,
    const float* __restrict__ weights,
    uint32_t n_mats,
    const float* __restrict__ cb,
    uint32_t rows, uint32_t cols) {

  constexpr uint32_t kNWThreads = NW * kWave;
  constexpr uint32_t kLutW = fmt_is_quad(FMT) ? fmt_variants(FMT) * 1024u : 4u * 32u * 2u;
  __shared__ uint32_t s_lut[kLutW];
  __shared__ float s_part[NW][RB * kWave];
  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = wave_uniform(tid / kWave);
  for (uint32_t i = tid; i < kLutW; i += kNWThreads) s_lut[i] = ((const uint32_t*)cb)[i];
  aff::lds_barrier();

  const uint32_t ng = cols / kEK;
  const uint32_t gpw = (ng + NW - 1) / NW;
  const uint32_t g_lo = wave * gpw, g_hi = g_lo + gpw < ng ? g_lo + gpw : ng;
  const uint32_t nb = (rows + RB * kWave - 1) / (RB * kWave);   // row-blocks a matrix
  for (uint32_t b = blockIdx.x; b < n_mats * nb; b += gridDim.x) {
    const uint32_t m = b / nb;
    const uint32_t r0 = (b - m * nb) * RB * kWave;
    uint32_t row[RB];
    bool live[RB];
    float rs[RB], sacc[RB];
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) {
      row[r] = r0 + r * kWave + lane;
      live[r] = row[r] < rows;
      rs[r] = live[r]
                  ? bf16_to_f32_dev(aff::load_nt<NT_LOAD>(&as_global(p.rscales[m])[row[r]])) *
                        weights[m]
                  : 0.0f;
    }
    tr_mat_dot_rb<FMT, RB, NT_LOAD>(p, m, row, live, g_lo, g_hi, rows, s_lut, sacc);
    aff::lds_barrier();
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) s_part[wave][r * kWave + lane] = rs[r] * sacc[r];
    aff::lds_barrier();
    if (wave == 0) {
#pragma unroll
      for (uint32_t r = 0; r < RB; ++r) {
        float t = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < NW; ++w) t += s_part[w][r * kWave + lane];
        if (live[r]) p.ys[m][row[r]] = t;
      }
    }
  }
}

template <uint32_t FMT, uint32_t RB, uint32_t NW = (uint32_t)kWavesPerBlock, bool NT_LOAD = true>
__global__ __launch_bounds__(NW * kWave) void expert_gemv_kernel_tr_split(
    BatchPtrs p,
    const float* __restrict__ weights,
    uint32_t n_mats,
    const float* __restrict__ cb,
    uint32_t rows, uint32_t cols) {
  expert_gemv_tr_split_body<FMT, RB, NW, NT_LOAD>(p, weights, n_mats, cb, rows, cols);
}

// The row-major decode gemv. Only a test or a bench that builds its own planes reaches it — the
// engine's slab is colgroup-major and takes expert_gemv_kernel_tr.
template <bool NT_LOAD>
__global__ __launch_bounds__(kThreads) void expert_gemv_kernel_v8(
    BatchPtrs p,
    const float* __restrict__ weights,
    uint32_t n_mats,
    const float* __restrict__ cb,
    float* __restrict__ y,
    uint32_t rows, uint32_t cols) {

  __shared__ float s_cb[4 * 32 * 2];
  __shared__ uint32_t s_code[kWavesPerBlock][320];
  __shared__ uint32_t s_field[kWavesPerBlock][48];

  const int tid  = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;

  for (int i = tid; i < 4 * 32 * 2; i += kThreads) s_cb[i] = cb[i];
  aff::lds_barrier();

  const uint32_t nblk = cols / 16;
  const uint32_t bpl  = nblk / kWave;
  const uint32_t code_words_row  = cols / 2 * 5 / 8 / 4;
  const uint32_t field_words_row = nblk * 6 / 8 / 4;
  const uint32_t nwords = bpl * 5 / 4;                 // 10 at cols 4096, 5 at 2048

  for (uint32_t row = blockIdx.x * kWavesPerBlock + wave; row < rows;
       row += gridDim.x * kWavesPerBlock) {

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t m = 0; m < n_mats; ++m) {
      const float rs = bf16_to_f32_dev(aff::load_nt<NT_LOAD>(&as_global(p.rscales[m])[row])) *
                       weights[m];
      const AFF_GLOBAL uint32_t* crow =
          as_global((const uint32_t*)(p.data[m]) + (size_t)row * code_words_row);
      const AFF_GLOBAL uint32_t* frow =
          as_global((const uint32_t*)(p.scales[m]) + (size_t)row * field_words_row);
      for (uint32_t i = lane; i < code_words_row; i += kWave)
        s_code[wave][i] = aff::load_nt<NT_LOAD>(&crow[i]);
      for (uint32_t i = lane; i < field_words_row; i += kWave)
        s_field[wave][i] = aff::load_nt<NT_LOAD>(&frow[i]);
      if (m + 1u < n_mats) {
        const uint32_t code_bytes = code_words_row * 4u;
        const int cl = (int)((code_bytes + 127u) >> 7);
        s_prefetch_data_u((const uint32_t*)(p.data[m + 1u]) + (size_t)row * code_words_row,
                          cl > 31 ? 31 : cl);
      }
      s_wait_ds_only();
      __builtin_amdgcn_wave_barrier();
      if (rs == 0.0f) continue;

      // Direct LDS reads keep codes out of stack scratch (`cw[]` spill).
      const uint32_t base_w = lane * bpl * 5 / 4;
      // Fields: bpl*6 bits per lane, starting at a 2-byte boundary, so two dwords always cover it.
      const uint32_t fbyte = lane * bpl * 6 / 8;
      const uint32_t fa = fbyte & ~3u;
      const uint32_t fsh = (fbyte - fa) * 8;
      const uint64_t fwin = (((uint64_t)s_field[wave][fa / 4 + 1] << 32) | s_field[wave][fa / 4]) >> fsh;

      for (uint32_t b = 0; b < bpl; ++b) {
        const uint32_t field = (uint32_t)((fwin >> (b * 6)) & 63u);
        const float bs = rs * (float)(field & 15u);
        if (bs == 0.0f) continue;
        const float* lut = s_cb + (size_t)(field >> 4) * 64;

        // b*40 mod 32 is always in {0,8,16,24}, so two dwords always hold the 40-bit window.
        const uint32_t cbit = b * 40;
        const uint32_t w = cbit >> 5;
        const uint32_t lo = s_code[wave][base_w + w];
        const uint32_t hi = (w + 1u < nwords) ? s_code[wave][base_w + w + 1u] : 0u;
        const uint64_t win = (((uint64_t)hi << 32) | lo) >> (cbit & 31);

        const float* xb = p.xs[m] + (size_t)(lane * bpl + b) * 16;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
          const uint32_t c0 = (uint32_t)((win >> (5 * (i + 0))) & 31u);
          const uint32_t c1 = (uint32_t)((win >> (5 * (i + 1))) & 31u);
          const uint32_t c2 = (uint32_t)((win >> (5 * (i + 2))) & 31u);
          const uint32_t c3 = (uint32_t)((win >> (5 * (i + 3))) & 31u);
          s0 = fmaf(lut[c0 * 2 + 0], xb[(i + 0) * 2 + 0], s0);
          s1 = fmaf(lut[c1 * 2 + 0], xb[(i + 1) * 2 + 0], s1);
          s2 = fmaf(lut[c2 * 2 + 0], xb[(i + 2) * 2 + 0], s2);
          s3 = fmaf(lut[c3 * 2 + 0], xb[(i + 3) * 2 + 0], s3);
          s0 = fmaf(lut[c0 * 2 + 1], xb[(i + 0) * 2 + 1], s0);
          s1 = fmaf(lut[c1 * 2 + 1], xb[(i + 1) * 2 + 1], s1);
          s2 = fmaf(lut[c2 * 2 + 1], xb[(i + 2) * 2 + 1], s2);
          s3 = fmaf(lut[c3 * 2 + 1], xb[(i + 3) * 2 + 1], s3);
        }
        acc0 = fmaf(bs, s0, acc0);
        acc1 = fmaf(bs, s1, acc1);
        acc2 = fmaf(bs, s2, acc2);
        acc3 = fmaf(bs, s3, acc3);
      }
      __builtin_amdgcn_wave_barrier();
    }
    const float total = wave_reduce_add((acc0 + acc1) + (acc2 + acc3));
    if (lane == 0) y[row] += total;
  }
}

// Monolithic FFN: the whole routed-expert block in one cooperative launch, which removes thirteen
// of the fourteen launches the staged form needs.
//
// It has to be cooperative rather than merely bigger: down(a_k) needs every row of gate_k and up_k,
// which is a grid-wide dependency, and __syncthreads() only covers a workgroup. The alternatives are
// worse — one workgroup per expert leaves most of the card idle, and recomputing gate/up per
// workgroup adds most of the arithmetic back. The grid is sized from queried occupancy, not assumed,
// because the whole grid must be resident for grid.sync().

// One matrix row: coalesced staging into LDS, lane-major read-back, four independent FMA chains.
// Returns this lane's partial sum; the caller reduces across the wave.
__device__ inline float gemv_row_staged(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scales,
    const uint16_t* __restrict__ rscales, uint32_t row, uint32_t cols,
    const float* __restrict__ xv, const float* __restrict__ s_cb,
    uint32_t* __restrict__ s_code, uint32_t* __restrict__ s_field, int lane, float wmul) {

  const uint32_t nblk = cols / 16;
  const uint32_t bpl  = nblk / kWave;
  const uint32_t code_words_row  = cols / 2 * 5 / 8 / 4;
  const uint32_t field_words_row = nblk * 6 / 8 / 4;

  const float rs = bf16_to_f32_dev(rscales[row]) * wmul;
  const uint32_t* crow = (const uint32_t*)data + (size_t)row * code_words_row;
  const uint32_t* frow = (const uint32_t*)scales + (size_t)row * field_words_row;
  for (uint32_t i = lane; i < code_words_row; i += kWave) s_code[i] = crow[i];
  for (uint32_t i = lane; i < field_words_row; i += kWave) s_field[i] = frow[i];
  s_wait_ds_only();
  __builtin_amdgcn_wave_barrier();
  if (rs == 0.0f) return 0.0f;

  // Direct LDS reads keep codes out of stack scratch (`cw[]` spill).
  const uint32_t nwords = bpl * 5 / 4;
  const uint32_t base_w = lane * bpl * 5 / 4;
  const uint32_t fbyte = lane * bpl * 6 / 8;
  const uint32_t fa = fbyte & ~3u;
  const uint32_t fsh = (fbyte - fa) * 8;
  const uint64_t fwin = (((uint64_t)s_field[fa / 4 + 1] << 32) | s_field[fa / 4]) >> fsh;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint32_t b = 0; b < bpl; ++b) {
    const uint32_t field = (uint32_t)((fwin >> (b * 6)) & 63u);
    const float bs = rs * (float)(field & 15u);
    if (bs == 0.0f) continue;
    const float* lut = s_cb + (size_t)(field >> 4) * 64;
    const uint32_t cbit = b * 40;
    const uint32_t w = cbit >> 5;
    const uint32_t lo = s_code[base_w + w];
    const uint32_t hi = (w + 1u < nwords) ? s_code[base_w + w + 1u] : 0u;
    const uint64_t win = (((uint64_t)hi << 32) | lo) >> (cbit & 31);
    const float* xb = xv + (size_t)(lane * bpl + b) * 16;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
      const uint32_t c0 = (uint32_t)((win >> (5 * (i + 0))) & 31u);
      const uint32_t c1 = (uint32_t)((win >> (5 * (i + 1))) & 31u);
      const uint32_t c2 = (uint32_t)((win >> (5 * (i + 2))) & 31u);
      const uint32_t c3 = (uint32_t)((win >> (5 * (i + 3))) & 31u);
      s0 = fmaf(lut[c0 * 2 + 0], xb[(i + 0) * 2 + 0], s0);
      s1 = fmaf(lut[c1 * 2 + 0], xb[(i + 1) * 2 + 0], s1);
      s2 = fmaf(lut[c2 * 2 + 0], xb[(i + 2) * 2 + 0], s2);
      s3 = fmaf(lut[c3 * 2 + 0], xb[(i + 3) * 2 + 0], s3);
      s0 = fmaf(lut[c0 * 2 + 1], xb[(i + 0) * 2 + 1], s0);
      s1 = fmaf(lut[c1 * 2 + 1], xb[(i + 1) * 2 + 1], s1);
      s2 = fmaf(lut[c2 * 2 + 1], xb[(i + 2) * 2 + 1], s2);
      s3 = fmaf(lut[c3 * 2 + 1], xb[(i + 3) * 2 + 1], s3);
    }
    acc0 = fmaf(bs, s0, acc0);
    acc1 = fmaf(bs, s1, acc1);
    acc2 = fmaf(bs, s2, acc2);
    acc3 = fmaf(bs, s3, acc3);
  }
  return (acc0 + acc1) + (acc2 + acc3);
}

struct MonoArgs {
  BatchPtrs gate, up, down;
  const float* weights;
  const float* cb;
  const float* x;
  float* scratch;
  float* out;
  uint32_t n_experts, inter, hidden;
  float limit;
};

__global__ __launch_bounds__(kThreads) void expert_ffn_mono_kernel(MonoArgs a) {
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();

  // x is NOT staged in LDS: reading it from global costs nothing measurable, and the LDS it would
  // take halves resident blocks per CU — which for a cooperative kernel also halves the grid, since
  // the whole grid must be resident for grid.sync().
  __shared__ float s_cb[4 * 32 * 2];
  __shared__ uint32_t s_code[kWavesPerBlock][320];
  __shared__ uint32_t s_field[kWavesPerBlock][48];

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const uint32_t waves_per_grid = gridDim.x * kWavesPerBlock;
  const uint32_t gwave = blockIdx.x * kWavesPerBlock + wave;

  for (int i = tid; i < 4 * 32 * 2; i += kThreads) s_cb[i] = a.cb[i];
  aff::lds_barrier();

  // --- phase 1: gate and up for every expert, straight into scratch ---------------------------
  // One flat work list over (expert, gate|up, row) so the whole grid stays busy regardless of how
  // the expert count divides into the block count.
  const uint32_t n_gu = a.n_experts * 2 * a.inter;
  for (uint32_t item = gwave; item < n_gu; item += waves_per_grid) {
    const uint32_t e = item / (2 * a.inter);
    const uint32_t rest = item - e * 2 * a.inter;
    const uint32_t which = rest / a.inter;
    const uint32_t row = rest - which * a.inter;
    const BatchPtrs& src = which == 0 ? a.gate : a.up;
    const float v = gemv_row_staged(src.data[e], src.scales[e], src.rscales[e], row, a.hidden,
                                    a.x, s_cb, s_code[wave], s_field[wave], lane, 1.0f);
    const float total = wave_reduce_add(v);
    if (lane == 0) a.scratch[(size_t)(2 * e + which) * a.inter + row] = total;
  }
  grid.sync();

  // --- phase 2: SwiGLU over every expert's intermediate ----------------------------------------
  const uint32_t n_act = a.n_experts * a.inter;
  for (uint32_t t = blockIdx.x * kThreads + tid; t < n_act; t += gridDim.x * kThreads) {
    const uint32_t k = t / a.inter, i = t - k * a.inter;
    float* g = a.scratch + (size_t)(2 * k) * a.inter + i;
    const float* u = a.scratch + (size_t)(2 * k + 1) * a.inter + i;
    float gv = *g, uv = *u;
    if (a.limit > 0.0f) { gv = fminf(gv, a.limit); uv = fminf(a.limit, fmaxf(-a.limit, uv)); }
    *g = (gv / (1.0f + expf(-gv))) * uv;
  }
  grid.sync();

  // --- phase 3: down, all experts summed into out ----------------------------------------------
  // One wave per OUTPUT row, looping the experts, so the sum happens in registers and `out` is
  // written once — no atomics and no second reduction pass.
  for (uint32_t row = gwave; row < a.hidden; row += waves_per_grid) {
    float sum = 0.0f;
    for (uint32_t e = 0; e < a.n_experts; ++e) {
      const float* act = a.scratch + (size_t)(2 * e) * a.inter;
      const float v = gemv_row_staged(a.down.data[e], a.down.scales[e], a.down.rscales[e], row,
                                      a.inter, act, s_cb, s_code[wave], s_field[wave], lane,
                                      a.weights[e]);
      sum += wave_reduce_add(v);
    }
    if (lane == 0) a.out[row] += sum;
  }
}

// Dense bf16 matvec. The dense weights are most of the per-token traffic and, unlike the routed
// experts, they fit in VRAM — so this reads at device bandwidth rather than over the host bus.
//
// One wave per output row, each lane loading a uint4 (8 bf16), so a wave covers 512 contiguous bytes
// and every read is fully coalesced.

constexpr int kDenseWaves = 8;
constexpr int kDenseThreads = kDenseWaves * kWave;

// The same for bf16.
template <bool NT_LOAD, class WPtr>
__device__ __forceinline__ float bf16_row_dot(WPtr W,
                                              const float* __restrict__ xv, uint32_t row,
                                              uint32_t cols, int lane) {
  const uint32_t stride = kWave * 8u;
  const uint32_t full = (cols / stride) * stride;
  auto w = W + (size_t)row * cols;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint32_t c = (uint32_t)lane * 8u; c < full; c += stride) {
    const uint4 packed = aff::load_uint4_nt<NT_LOAD>(w + c);
    const uint32_t* pw = (const uint32_t*)&packed;
    a0 = fmaf(__uint_as_float((pw[0] & 0xFFFFu) << 16), xv[c + 0], a0);
    a0 = fmaf(__uint_as_float(pw[0] & 0xFFFF0000u),     xv[c + 1], a0);
    a1 = fmaf(__uint_as_float((pw[1] & 0xFFFFu) << 16), xv[c + 2], a1);
    a1 = fmaf(__uint_as_float(pw[1] & 0xFFFF0000u),     xv[c + 3], a1);
    a2 = fmaf(__uint_as_float((pw[2] & 0xFFFFu) << 16), xv[c + 4], a2);
    a2 = fmaf(__uint_as_float(pw[2] & 0xFFFF0000u),     xv[c + 5], a2);
    a3 = fmaf(__uint_as_float((pw[3] & 0xFFFFu) << 16), xv[c + 6], a3);
    a3 = fmaf(__uint_as_float(pw[3] & 0xFFFF0000u),     xv[c + 7], a3);
  }
  for (uint32_t t = full + (uint32_t)lane; t < cols; t += kWave)
    a0 = fmaf(__uint_as_float((uint32_t)aff::load_nt<NT_LOAD>(&w[t]) << 16), xv[t], a0);
  return wave_reduce_add((a0 + a1) + (a2 + a3));
}



template <bool NT_LOAD>
__global__ __launch_bounds__(kDenseThreads) void matvec_bf16_tall_kernel(
    const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ out,
    uint32_t cols) {
  __shared__ float red[kDenseWaves];
  const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
  const uint16_t* w = W + (size_t)blockIdx.x * cols;

  // Eight halves a thread, so each read is a uint4 and the block covers kDenseThreads*8 consecutive
  // columns a step — one fully coalesced sweep rather than kDenseWaves interleaved ones.
  const uint32_t stride = kDenseThreads * 8u;
  const uint32_t full = (cols / stride) * stride;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint32_t c = (uint32_t)tid * 8u; c < full; c += stride) {
    const uint4 packed = aff::load_uint4_nt<NT_LOAD>(w + c);
    const uint32_t* pw = (const uint32_t*)&packed;
    a0 = fmaf(__uint_as_float((pw[0] & 0xFFFFu) << 16), x[c + 0], a0);
    a0 = fmaf(__uint_as_float(pw[0] & 0xFFFF0000u),     x[c + 1], a0);
    a1 = fmaf(__uint_as_float((pw[1] & 0xFFFFu) << 16), x[c + 2], a1);
    a1 = fmaf(__uint_as_float(pw[1] & 0xFFFF0000u),     x[c + 3], a1);
    a2 = fmaf(__uint_as_float((pw[2] & 0xFFFFu) << 16), x[c + 4], a2);
    a2 = fmaf(__uint_as_float(pw[2] & 0xFFFF0000u),     x[c + 5], a2);
    a3 = fmaf(__uint_as_float((pw[3] & 0xFFFFu) << 16), x[c + 6], a3);
    a3 = fmaf(__uint_as_float(pw[3] & 0xFFFF0000u),     x[c + 7], a3);
  }
  for (uint32_t t = full + (uint32_t)tid; t < cols; t += kDenseThreads)
    a0 = fmaf(__uint_as_float((uint32_t)aff::load_nt<NT_LOAD>(&w[t]) << 16), x[t], a0);

  const float v = wave_reduce_add((a0 + a1) + (a2 + a3));
  if (lane == 0) red[wave] = v;
  aff::lds_barrier();
  if (tid == 0) {
    float t = 0.0f;
    for (int k = 0; k < kDenseWaves; ++k) t += red[k];
    out[blockIdx.x] = t;
  }
}

template <bool NT_LOAD>
__global__ __launch_bounds__(kDenseThreads) void matvec_bf16_kernel(
    const uint16_t* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t cols, int stage_x) {

  extern __shared__ float s_x[];
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;

  if (stage_x) {
    for (uint32_t i = tid; i < cols; i += kDenseThreads) s_x[i] = x[i];
    aff::lds_barrier();
  }
  const float* xv = stage_x ? s_x : x;

  for (uint32_t row = blockIdx.x * kDenseWaves + wave; row < rows;
       row += gridDim.x * kDenseWaves) {
    const float total = bf16_row_dot<NT_LOAD>(W, xv, row, cols, lane);
    if (lane == 0) out[row] = total;
  }
}


} // namespace

void matvec_bf16_hip(const uint16_t* W, const float* x, uint32_t rows, uint32_t cols,
                     float* out, void* stream, bool want_tall) {
  const size_t lds = (size_t)cols * sizeof(float);
  // Staged, unlike the FP8 kernel below. Both hit LDS bank conflicts on the staged activation, but
  // at half the factor here — 8 floats a lane rather than 16 — and at that width the conflicts cost
  // nothing measurable, so this keeps the staging and the L1 pressure it relieves.
  const int stage = lds <= 32768 ? 1 : 0;      // 32 KiB ceiling keeps two blocks resident per CU
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + kDenseWaves - 1) / kDenseWaves), kDenseWaves);
  // A row per wave leaves the card idle when the matrix is short, so below the crossover each row
  // gets a whole block instead — same bytes, 8x the threads, still one launch. `cols` has to be wide
  // enough that a block-wide sweep is worth its cross-wave reduction.
  //
  // `want_tall` IS A NUMERIC REQUEST, NOT A PERFORMANCE HINT. The two kernels reduce a row
  // differently — one wave reduction against eight waves through LDS — so they agree to about the
  // last bit and no further. That is invisible almost everywhere and decisive in the router, where
  // near-tied selection values are compared against each other and a row landing one ulp lower swaps
  // an expert. A caller that computes different row counts on different paths must pin this, or the
  // two will route differently.
  const bool nt_load = aff::dense_nt_load_enabled();
  if ((want_tall || blocks < 32u) && cols >= (uint32_t)kDenseThreads * 8u) {
    if (nt_load) {
      hipLaunchKernelGGL((matvec_bf16_tall_kernel<true>), dim3(rows), dim3(kDenseThreads), 0,
                         (hipStream_t)stream, W, x, out, cols);
    } else {
      hipLaunchKernelGGL((matvec_bf16_tall_kernel<false>), dim3(rows), dim3(kDenseThreads), 0,
                         (hipStream_t)stream, W, x, out, cols);
    }
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  if (nt_load) {
    hipLaunchKernelGGL((matvec_bf16_kernel<true>), dim3(blocks), dim3(kDenseThreads),
                       stage ? lds : 0, (hipStream_t)stream, W, x, out, rows, cols, stage);
  } else {
    hipLaunchKernelGGL((matvec_bf16_kernel<false>), dim3(blocks), dim3(kDenseThreads),
                       stage ? lds : 0, (hipStream_t)stream, W, x, out, rows, cols, stage);
  }
  AFF_HIP_CHECK(hipGetLastError());
}

// FP8-E4M3 dense matvec, one UE8M0 scale per 128x128 tile — the checkpoint's own dense format.
//
// Same shape as the bf16 kernel: one wave per row, LDS-staged activation when it fits. The scale is
// constant across a 128-wide run, so the row splits into tiles, each tile accumulates in its own
// register chain and is folded in with a single multiply. That keeps the scale off the inner FMA.
//
// E4M3 -> f32 decode: gpu/device_math.h, shared with the attention and batched paths.

// One output row of an FP8 matrix, reduced across the wave. Factored out so the single-matrix
// kernel and the batched one below are literally the same arithmetic rather than two copies that
// drift apart.
//
// 32 lanes x uint4 = 512 contiguous bytes a pass, fully coalesced. That width also fixes the
// reduction: a 512 B pass spans four scale tiles and 128/16 = 8, so lanes 0-7 land entirely inside
// the first tile, 8-15 the second, and so on. Every lane's 16 columns therefore share one scale, so
// a lane applies its own scale locally and the row needs a single wave reduction at the end rather
// than one per tile. Summation order changes — per-lane then across, rather than across then
// per-tile — but the value does not.
//
// `XV` is anything with `operator[](uint32_t) -> float`. A raw `const float*` satisfies it, and so
// does `RmsView` below, which is how the RMSNorm folds in without a second copy of this loop.
template <bool NT_LOAD, class WPtr, class SPtr, class XV>
__device__ __forceinline__ float fp8_row_dot(WPtr W, SPtr S,
                                             const XV& xv, uint32_t row,
                                             uint32_t cols, uint32_t sc_cols, int lane) {
  const uint32_t stride = kWave * 16u;
  const uint32_t full = (cols / stride) * stride;
  auto w = W + (size_t)row * cols;
  auto srow = S + (size_t)(row >> 7) * sc_cols;
  float acc = 0.0f;
  for (uint32_t c = (uint32_t)lane * 16u; c < full; c += stride) {
    const uint4 packed = aff::load_uint4_nt<NT_LOAD>(w + c);
    const uint32_t* pw = (const uint32_t*)&packed;
    // UE8M0: value = 2^(e-127). Built directly rather than through exp2f.
    const uint32_t e = aff::load_nt<NT_LOAD>(&srow[c >> 7]);
    const float scale = __uint_as_float(e ? (e << 23) : 0u);
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < 4; ++k) {
      const uint32_t p = pw[k];
      const uint32_t c4 = c + (uint32_t)k * 4u;
      // Two instructions for four bytes: v_cvt_pk_f32_fp8. No precondition here, unlike the
      // expert codebook -- these are arbitrary model weights and can be subnormal, which the
      // HARDWARE handles correctly where the software fast path does not.
      const aff_f32x2 e01 = e4m3_decode_pk<false>(p);
      const aff_f32x2 e23 = e4m3_decode_pk<true>(p);
      a0 = fmaf(e01.x, xv[c4 + 0], a0);
      a1 = fmaf(e01.y, xv[c4 + 1], a1);
      a0 = fmaf(e23.x, xv[c4 + 2], a0);
      a1 = fmaf(e23.y, xv[c4 + 3], a1);
    }
    acc = fmaf(a0 + a1, scale, acc);
  }
  // Tail, when cols is not a multiple of 512. Same per-lane-scale rule, one column at a time.
  for (uint32_t c = full + (uint32_t)lane; c < cols; c += kWave) {
    const uint32_t e = aff::load_nt<NT_LOAD>(&srow[c >> 7]);
    acc = fmaf(e4m3_decode(aff::load_nt<NT_LOAD>(&w[c])) * xv[c],
               __uint_as_float(e ? (e << 23) : 0u), acc);
  }
  return wave_reduce_add(acc);
}

// Rows a wave in the dense FP8 matvec, picked by shape. Blocking trades waves for memory-level
// parallelism, so where it lands depends on whether the kernel is waiting on loads or on the ALU.
// That makes this a property of the shape AND the inner loop, fitted to the engine's own per-rank
// shapes — re-measure it whenever that loop changes.
static uint32_t mv_rb(uint32_t rows, uint32_t cols) {
  // Wide rows already have enough loads in flight, so blocking would only remove waves.
  if (cols > 2048u) return 1u;
  // Narrow rows cannot hide a load behind two inner iterations, so block — harder the fewer rows
  // there are to make waves from.
  return rows >= 8192u ? 2u : 4u;
}

// The same dot, RB rows at a time, so one activation load feeds RB weight loads. The one-row form
// spends six memory instructions per 16 weight bytes and only one of them is the weight, which sits
// alone on the critical path; a narrow matrix runs too few inner iterations to hide that latency
// behind.
//
// RB consecutive rows share the activation window and the UE8M0 scale — `r0` is RB-aligned and RB
// divides 128, so `row>>7` cannot change inside the block. What multiplies is the weight load, which
// is the point: RB of them issue back to back and are in flight together.
//
// Summation order is untouched: each row still accumulates per lane and reduces once at the end.
template <uint32_t RB, bool NT_LOAD, class XV>
__device__ __forceinline__ void fp8_rows_dot(const uint8_t* __restrict__ W,
                                             const uint8_t* __restrict__ S,
                                             const XV& xv, uint32_t row0,
                                             uint32_t nr, uint32_t cols, uint32_t sc_cols,
                                             int lane, float* __restrict__ acc) {
  const uint32_t stride = kWave * 16u;
  const uint32_t full = (cols / stride) * stride;
  const uint8_t* w[RB];
  // Rows past `rows` re-read row0 rather than branching: the result is discarded by the caller, and
  // a guarded load inside the inner loop would cost more than the duplicate traffic on the one
  // ragged wave of the grid.
#pragma unroll
  for (uint32_t r = 0; r < RB; ++r) w[r] = W + (size_t)(row0 + (r < nr ? r : 0)) * cols;
  const uint8_t* srow = S + (size_t)(row0 >> 7) * sc_cols;
#pragma unroll
  for (uint32_t r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint32_t c = (uint32_t)lane * 16u; c < full; c += stride) {
    uint4 packed[RB];
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) packed[r] = aff::load_uint4_nt<NT_LOAD>(w[r] + c);
    float xr[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) xr[k] = xv[c + (uint32_t)k];
    const uint32_t e = aff::load_nt<NT_LOAD>(&srow[c >> 7]);
    const float scale = __uint_as_float(e ? (e << 23) : 0u);
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) {
      const uint32_t* pw = (const uint32_t*)&packed[r];
      float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t p = pw[k];
        // Two instructions for four bytes: v_cvt_pk_f32_fp8. No precondition here, unlike the
        // expert codebook -- these are arbitrary model weights and can be subnormal, which the
        // HARDWARE handles correctly where the software fast path does not.
        const aff_f32x2 e01 = e4m3_decode_pk<false>(p);
        const aff_f32x2 e23 = e4m3_decode_pk<true>(p);
        a0 = fmaf(e01.x, xr[k * 4 + 0], a0);
        a1 = fmaf(e01.y, xr[k * 4 + 1], a1);
        a0 = fmaf(e23.x, xr[k * 4 + 2], a0);
        a1 = fmaf(e23.y, xr[k * 4 + 3], a1);
      }
      acc[r] = fmaf(a0 + a1, scale, acc[r]);
    }
  }
  for (uint32_t c = full + (uint32_t)lane; c < cols; c += kWave) {
    const uint32_t e = aff::load_nt<NT_LOAD>(&srow[c >> 7]);
    const float sc = __uint_as_float(e ? (e << 23) : 0u);
    const float xc = xv[c];
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r)
      acc[r] = fmaf(e4m3_decode(aff::load_nt<NT_LOAD>(&w[r][c])) * xc, sc, acc[r]);
  }
#pragma unroll
  for (uint32_t r = 0; r < RB; ++r) acc[r] = wave_reduce_add(acc[r]);
}

template <uint32_t RB, bool NT_LOAD>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((RB == 8u ? 12 : 1), (RB == 8u ? 12 : 16))))
#endif
__global__ __launch_bounds__(kDenseThreads) void matvec_fp8_rb_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t cols, uint32_t sc_cols) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const uint32_t step = gridDim.x * kDenseWaves * RB;
  for (uint32_t r0 = ((uint32_t)blockIdx.x * kDenseWaves + (uint32_t)wave) * RB; r0 < rows;
       r0 += step) {
    const uint32_t nr = min(RB, rows - r0);
    float acc[RB];
    fp8_rows_dot<RB, NT_LOAD>(W, S, x, r0, nr, cols, sc_cols, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (uint32_t r = 0; r < RB; ++r)
        if (r < nr) out[r0 + r] = acc[r];
    }
  }
}

// RMSNorm folded into the matvec that reads its output. A standalone norm over one hidden vector is
// a single-block launch — one CU of the card — and the matvec then reads its result hundreds of
// times over. Every block recomputing the whole reduction instead is the cheap side of that trade:
// the re-read is all L1 after the first block, and the global round trip disappears with the launch.
//
// BIT-IDENTICAL to the standalone kernel on purpose, so the A/B is one flag and not a quality
// argument: the same thread count and strided accumulation order, the same shuffle reduction and
// serial add of the warp partials, and `x[i] * inv * w[i]` associating left exactly as it did.
struct RmsView {
  const float* __restrict__ x;
  const float* __restrict__ w;
  float inv;
  __device__ __forceinline__ float operator[](uint32_t i) const { return x[i] * inv * w[i]; }
};

// Lifted verbatim out of rms_norm_f32_kernel, which is the only thing that keeps the two from
// drifting apart in the one way that would matter. `red` is the caller's __shared__ scratch.
__device__ __forceinline__ float rms_inv_256(const float* __restrict__ x, uint32_t n, float eps,
                                             float* red) {
  const uint32_t tid = threadIdx.x, nt = blockDim.x;
  float acc = 0.0f;
  for (uint32_t i = tid; i < n; i += nt) { const float v = x[i]; acc += v * v; }
  const uint32_t lane = tid & 31, warp = tid >> 5;
  acc = aff::wave_reduce_add_dpp(acc);
  if (lane == 0) red[warp] = acc;
  aff::lds_barrier();
  if (tid == 0) {
    float t = 0.0f;
    for (uint32_t k = 0; k < (nt + 31) / 32; ++k) t += red[k];
    red[0] = rsqrtf(t / (float)n + eps);
  }
  aff::lds_barrier();
  return red[0];
}

template <uint32_t RB, bool NT_LOAD>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((RB == 8u ? 12 : 1), (RB == 8u ? 12 : 16))))
#endif
__global__ __launch_bounds__(kDenseThreads) void matvec_fp8_rn_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ x,
    const float* __restrict__ nw, float* __restrict__ out, float* __restrict__ xn, uint32_t rows,
    uint32_t cols, uint32_t sc_cols, float eps) {
  __shared__ float red[32];
  const RmsView xv{x, nw, rms_inv_256(x, cols, eps, red)};
  // The lightning indexer reads the normalised vector, but only once the context is long enough to
  // run at all. One block writes it; the other 511 would be writing the same bytes again.
  if (xn && blockIdx.x == 0)
    for (uint32_t i = threadIdx.x; i < cols; i += kDenseThreads) xn[i] = xv[i];

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const uint32_t step = gridDim.x * kDenseWaves * RB;
  for (uint32_t r0 = ((uint32_t)blockIdx.x * kDenseWaves + (uint32_t)wave) * RB; r0 < rows;
       r0 += step) {
    const uint32_t nr = min(RB, rows - r0);
    float acc[RB];
    fp8_rows_dot<RB, NT_LOAD>(W, S, xv, r0, nr, cols, sc_cols, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (uint32_t r = 0; r < RB; ++r)
        if (r < nr) out[r0 + r] = acc[r];
    }
  }
}

template <bool NT_LOAD>
__global__ __launch_bounds__(kDenseThreads) void matvec_fp8_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t cols, uint32_t sc_cols, int stage_x) {

  extern __shared__ float s_x[];
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;

  if (stage_x) {
    for (uint32_t i = tid; i < cols; i += kDenseThreads) s_x[i] = x[i];
    aff::lds_barrier();
  }
  const float* xv = stage_x ? s_x : x;

  for (uint32_t row = blockIdx.x * kDenseWaves + wave; row < rows;
       row += gridDim.x * kDenseWaves) {
    const float total = fp8_row_dot<NT_LOAD>(W, S, xv, row, cols, sc_cols, lane);
    if (lane == 0) out[row] = total;
  }
}

// Grouped variant: row i of the output reads x + (i / rank) * group_dim. The groups of the attention
// output projection are contiguous row blocks, so the whole thing is one launch over n_groups*rank
// rows instead of one launch per group.
//
// The inverse RoPE folds in here too. As its own kernel it is a handful of blocks undoing in place
// the rotation V carried — arithmetic too small to measure, in a launch that is not.
// Nothing reads a_out between that kernel and this one, so the rotation can happen on the way in.
//
// Rotated ONCE PER BLOCK into LDS, not once per row. Every row of a group reads the same activation
// vector, so rotating per row would repeat the transcendentals once for every row in the group; per
// block it is one pair a thread, once, behind a __syncthreads the block needed anyway.
//
// The BRANCH is the reason this is cheap rather than merely correct. A head is head_dim wide and
// only its last n_rot floats move, head_dim - n_rot is 16-aligned, and a lane owns 16 consecutive
// columns — so a lane's window is entirely inside the tail or entirely outside it and the test is
// per-window. At the shape that matters (cols 4096, head_dim 512) a 512-column pass is exactly one
// head, so lanes 28-31 take the LDS side and the other 28 never do.
struct RopeTail {
  uint32_t head_dim, n_rot, pos;
  uint32_t hd_shift, rot_shift, nope;     // shifts precomputed on the host; both are powers of two
  float freq_scale, theta_scale, ext_factor, lo, hi;
};
constexpr uint32_t kGroupTailMax = 1024;  // floats of LDS for one group's rotated tail

template <bool Rope, bool NT_LOAD>
__global__ __launch_bounds__(kDenseThreads) void matvec_fp8_grouped_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t cols, uint32_t sc_cols, uint32_t rank,
    RopeTail rt) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const uint32_t stride = kWave * 16u;                  // see matvec_fp8_kernel for why 16
  const uint32_t full = (cols / stride) * stride;

  __shared__ float s_tail[Rope ? kGroupTailMax : 1];
  if (Rope) {
    // One group per block: the launcher refuses unless rank % kDenseWaves == 0 and the grid covers
    // every row without striding, which together make row/rank constant inside the block.
    const float* xg = x + (size_t)(((uint32_t)blockIdx.x * kDenseWaves) / rank) * cols;
    const uint32_t hp = rt.n_rot >> 1;
    for (uint32_t t = (uint32_t)tid; t < (cols / rt.head_dim) * hp; t += kDenseThreads) {
      const uint32_t h = t / hp, k = t - h * hp;
      const float* p = xg + (size_t)h * rt.head_dim + rt.nope;
      float c, sn;
      // Sine negated: this is the INVERSE, exactly as rope_tail_kernel's -1.0f argument.
      rope_cs(k, rt.pos, rt.freq_scale, rt.theta_scale, rt.ext_factor, rt.lo, rt.hi, -1.0f, &c, &sn);
      const float x0 = p[2 * k], x1 = p[2 * k + 1];
      float* d = s_tail + (h << rt.rot_shift);
      d[2 * k] = x0 * c - x1 * sn;
      d[2 * k + 1] = x0 * sn + x1 * c;
    }
    aff::lds_barrier();
  }

  for (uint32_t row = blockIdx.x * kDenseWaves + wave; row < rows;
       row += gridDim.x * kDenseWaves) {
    const uint8_t* w = W + (size_t)row * cols;
    const uint8_t* srow = S + (size_t)(row >> 7) * sc_cols;
    const float* xv = x + (size_t)(row / rank) * cols;
    float acc = 0.0f;
    for (uint32_t c = (uint32_t)lane * 16u; c < full; c += stride) {
      const uint4 packed = aff::load_uint4_nt<NT_LOAD>(w + c);
      const uint32_t* pw = (const uint32_t*)&packed;
      const uint32_t e = aff::load_nt<NT_LOAD>(&srow[c >> 7]);
      const float scale = __uint_as_float(e ? (e << 23) : 0u);
      float xr[16];
      if (Rope && (c & (rt.head_dim - 1u)) >= rt.nope) {
        const float* s = s_tail + (((c >> rt.hd_shift) << rt.rot_shift) +
                                   ((c & (rt.head_dim - 1u)) - rt.nope));
#pragma unroll
        for (int k = 0; k < 16; ++k) xr[k] = s[k];
      } else {
#pragma unroll
        for (int k = 0; k < 16; ++k) xr[k] = xv[c + k];
      }
      float a0 = 0.0f, a1 = 0.0f;
      for (int k = 0; k < 4; ++k) {
        const uint32_t p = pw[k];
        // Two instructions for four bytes: v_cvt_pk_f32_fp8. No precondition here, unlike the
        // expert codebook -- these are arbitrary model weights and can be subnormal, which the
        // HARDWARE handles correctly where the software fast path does not.
        const aff_f32x2 e01 = e4m3_decode_pk<false>(p);
        const aff_f32x2 e23 = e4m3_decode_pk<true>(p);
        a0 = fmaf(e01.x, xr[k * 4 + 0], a0);
        a1 = fmaf(e01.y, xr[k * 4 + 1], a1);
        a0 = fmaf(e23.x, xr[k * 4 + 2], a0);
        a1 = fmaf(e23.y, xr[k * 4 + 3], a1);
      }
      acc = fmaf(a0 + a1, scale, acc);
    }
    // Rope never gets here: the launcher requires cols % 512 == 0, so `full` is `cols`.
    for (uint32_t c = full + (uint32_t)lane; c < cols; c += kWave) {
      const uint32_t e = aff::load_nt<NT_LOAD>(&srow[c >> 7]);
      acc = fmaf(e4m3_decode(aff::load_nt<NT_LOAD>(&w[c])) * xv[c],
                 __uint_as_float(e ? (e << 23) : 0u), acc);
    }
    const float total = wave_reduce_add(acc);
    if (lane == 0) out[row] = total;
  }
}

// Row-blocked grouped variant. RB consecutive rows share an activation window only if they are in
// the same group, which holds exactly when `rank % RB == 0` — r0 is RB-aligned, so the group index
// r0/rank cannot change inside the block. The launcher checks it rather than assuming.
template <uint32_t RB, bool NT_LOAD>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((RB == 8u ? 12 : 1), (RB == 8u ? 12 : 16))))
#endif
__global__ __launch_bounds__(kDenseThreads) void matvec_fp8_grouped_rb_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t cols, uint32_t sc_cols, uint32_t rank) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const uint32_t step = gridDim.x * kDenseWaves * RB;
  for (uint32_t r0 = ((uint32_t)blockIdx.x * kDenseWaves + (uint32_t)wave) * RB; r0 < rows;
       r0 += step) {
    const uint32_t nr = min(RB, rows - r0);
    float acc[RB];
    fp8_rows_dot<RB, NT_LOAD>(W, S, x + (size_t)(r0 / rank) * cols, r0, nr, cols, sc_cols, lane,
                              acc);
    if (lane == 0) {
#pragma unroll
      for (uint32_t r = 0; r < RB; ++r)
        if (r < nr) out[r0 + r] = acc[r];
    }
  }
}

void matvec_fp8_grouped_hip(const uint8_t* W, const uint8_t* S, const float* x, uint32_t n_groups,
                            uint32_t group_dim, uint32_t rank, float* out, void* stream) {
  const uint32_t rows = n_groups * rank;
  const uint32_t rb = mv_rb(rows, group_dim);       // group_dim IS this kernel's row width
  const bool nt_load = aff::dense_nt_load_enabled();
  if (rb > 1u && rank % rb == 0u) {
    const uint32_t per = kDenseWaves * rb;
    const uint32_t blocks = aff::safe_grid_blocks(
        std::min<uint32_t>(2048u, (rows + per - 1) / per), kDenseWaves);
    const uint32_t sc = (group_dim + 127) / 128;
#define AFF_MVGRB(N, NT)                                                                        \
  hipLaunchKernelGGL((matvec_fp8_grouped_rb_kernel<N, NT>), dim3(blocks), dim3(kDenseThreads), \
                     0, (hipStream_t)stream, W, S, x, out, rows, group_dim, sc, rank)
    if (nt_load) {
      if (rb == 2u) { AFF_MVGRB(2, true); }
      else if (rb == 4u) { AFF_MVGRB(4, true); }
      else { AFF_MVGRB(8, true); }
    } else {
      if (rb == 2u) { AFF_MVGRB(2, false); }
      else if (rb == 4u) { AFF_MVGRB(4, false); }
      else { AFF_MVGRB(8, false); }
    }
#undef AFF_MVGRB
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + kDenseWaves - 1) / kDenseWaves), kDenseWaves);
  if (nt_load) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(matvec_fp8_grouped_kernel<false, true>), dim3(blocks),
                       dim3(kDenseThreads), 0, (hipStream_t)stream, W, S, x, out, rows, group_dim,
                       (group_dim + 127) / 128, rank, RopeTail{});
  } else {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(matvec_fp8_grouped_kernel<false, false>), dim3(blocks),
                       dim3(kDenseThreads), 0, (hipStream_t)stream, W, S, x, out, rows, group_dim,
                       (group_dim + 127) / 128, rank, RopeTail{});
  }
  AFF_HIP_CHECK(hipGetLastError());
}

static bool pow2(uint32_t v) { return v && !(v & (v - 1)); }
static uint32_t log2u(uint32_t v) { uint32_t s = 0; while ((1u << s) < v) ++s; return s; }

bool matvec_fp8_grouped_rope_hip(const uint8_t* W, const uint8_t* S, const float* x,
                                 uint32_t n_groups, uint32_t group_dim, uint32_t rank,
                                 uint32_t head_dim, uint32_t n_rot, uint32_t pos,
                                 float freq_scale, float theta_scale, float ext_factor, float lo,
                                 float hi, float* out, void* stream) {
  const uint32_t rows = n_groups * rank;
  // Every one of these is what the kernel's LDS staging and its per-window branch ASSUME. Returning
  // false hands the caller back to rope_tail_kernel + the plain grouped matvec, which is the same
  // answer one launch slower; getting any of them wrong silently would be the same answer wrong.
  if (mv_rb(rows, group_dim) != 1u) return false;              // the RB kernel has no rope form
  if (!pow2(head_dim) || !pow2(n_rot) || n_rot > head_dim) return false;
  if (group_dim % head_dim || group_dim % (kWave * 16u)) return false;  // no ragged tail loop
  const uint32_t nope = head_dim - n_rot;
  if (nope % 16u) return false;                                // a lane's 16 columns must not split
  if ((group_dim / head_dim) * n_rot > kGroupTailMax) return false;
  if (rank % kDenseWaves) return false;                        // one group per block
  const uint32_t blocks = std::min<uint32_t>(2048u, (rows + kDenseWaves - 1) / kDenseWaves);
  if ((uint64_t)blocks * kDenseWaves < rows) return false;     // no grid stride across groups

  const RopeTail rt{head_dim, n_rot,           pos,        log2u(head_dim), log2u(n_rot), nope,
                    freq_scale, theta_scale,   ext_factor, lo,              hi};
  if (aff::dense_nt_load_enabled()) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(matvec_fp8_grouped_kernel<true, true>), dim3(blocks),
                       dim3(kDenseThreads), 0, (hipStream_t)stream, W, S, x, out, rows, group_dim,
                       (group_dim + 127) / 128, rank, rt);
  } else {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(matvec_fp8_grouped_kernel<true, false>), dim3(blocks),
                       dim3(kDenseThreads), 0, (hipStream_t)stream, W, S, x, out, rows, group_dim,
                       (group_dim + 127) / 128, rank, rt);
  }
  AFF_HIP_CHECK(hipGetLastError());
  return true;
}

// Several dense matvecs sharing one x, in one launch. The grid is sized from the total rows and a
// wave finds its matrix by walking a prefix sum held in registers. A short matrix on its own asks
// for too few blocks to fill the card; batched with its siblings it contributes to a grid that does,
// and the launch count falls to one at the same time.
//
// Descriptors travel as a kernel argument rather than through a device buffer — a struct under the
// 4 KiB argument limit costs nothing, where an allocation and a synchronous copy per dispatch would
// dominate a kernel this size.
struct MvGuArgs {
  const void* wg; const uint8_t* sg; uint32_t quant_g;
  const void* wu; const uint8_t* su; uint32_t quant_u;
  float* out;
  uint32_t rows, cols, sc_cols;
  float limit;
};

struct MvBatchArgs {
  const void* data[kMvBatchMax];
  const uint8_t* scales[kMvBatchMax];
  float* out[kMvBatchMax];
  uint32_t row_end[kMvBatchMax];       // prefix sum, so a global row index locates its matrix
  uint32_t quant[kMvBatchMax];
  float scale[kMvBatchMax];            // folded into the store; 1.0f for every caller but idx_proj
  uint32_t n_jobs, cols, sc_cols, total_rows;
  // The optional side copy — see MvStage. Null dst is the common case and costs one uniform branch.
  const float* stage_src;
  float* stage_dst;
  uint32_t stage_n, stage_stride;
};

template <bool NT_LOAD>
__global__ __launch_bounds__(kDenseThreads) void matvec_batch_kernel(MvBatchArgs a,
                                                                    const float* __restrict__ x) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;

  for (uint32_t g = blockIdx.x * kDenseWaves + wave; g < a.total_rows;
       g += gridDim.x * kDenseWaves) {
    // Which matrix owns global row g. At most eight jobs, so a scan beats anything cleverer, and
    // every lane of the wave takes the same branch — the whole wave is on one row.
    uint32_t j = 0;
    while (g >= a.row_end[j]) ++j;
    const uint32_t row = g - (j ? a.row_end[j - 1] : 0u);
    const float total = a.quant[j] == AFF_FP8_E4M3
        ? fp8_row_dot<NT_LOAD>(as_global((const uint8_t*)a.data[j]), as_global(a.scales[j]), x, row,
                               a.cols, a.sc_cols, lane)
        : bf16_row_dot<NT_LOAD>(as_global((const uint16_t*)a.data[j]), x, row, a.cols, lane);
    if (lane == 0) a.out[j][row] = total * a.scale[j];
  }

  // Block 0 also carries the side copy: a few iterations per thread against a row loop that reads
  // kilobytes a wave, so it disappears into the matvec it rides on.
  if (a.stage_dst && blockIdx.x == 0)
    for (uint32_t i = (uint32_t)tid; i < a.stage_n; i += (uint32_t)blockDim.x)
      a.stage_dst[(size_t)i * a.stage_stride] = a.stage_src[i];
}

// One weight row against T activation vectors, T accumulators, one pass over the weight.
//
// The point is what does NOT change: each of the T accumulators runs the same four partials in the
// same fold order as `bf16_row_dot`, so this is bit-identical to T separate calls. What moves is the
// weight — the unpack hoists out of the token loop, so the row is read once for the group rather
// than once per token. A WMMA GEMM cannot do that cheaply at small T, because its N tile is a floor:
// a few-token GEMM computes a full-width tile and throws most of the arithmetic away.
//
// The cost is registers — 4T partials plus the unpacked weights — which is what sets the T cap.
template <uint32_t T, bool NT_LOAD, class WPtr>
__device__ __forceinline__ void bf16_row_dot_multix(WPtr W,
                                                    const float* __restrict__ x, uint32_t xs,
                                                    uint32_t row, uint32_t cols, int lane,
                                                    float* __restrict__ out) {
  const uint32_t stride = kWave * 8u;
  const uint32_t full = (cols / stride) * stride;
  auto w = W + (size_t)row * cols;
  float a0[T], a1[T], a2[T], a3[T];
#pragma unroll
  for (uint32_t t = 0; t < T; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f; }
  for (uint32_t c = (uint32_t)lane * 8u; c < full; c += stride) {
    const uint4 packed = aff::load_uint4_nt<NT_LOAD>(w + c);
    const uint32_t* pw = (const uint32_t*)&packed;
    const float w0 = __uint_as_float((pw[0] & 0xFFFFu) << 16);
    const float w1 = __uint_as_float(pw[0] & 0xFFFF0000u);
    const float w2 = __uint_as_float((pw[1] & 0xFFFFu) << 16);
    const float w3 = __uint_as_float(pw[1] & 0xFFFF0000u);
    const float w4 = __uint_as_float((pw[2] & 0xFFFFu) << 16);
    const float w5 = __uint_as_float(pw[2] & 0xFFFF0000u);
    const float w6 = __uint_as_float((pw[3] & 0xFFFFu) << 16);
    const float w7 = __uint_as_float(pw[3] & 0xFFFF0000u);
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) {
      // Two float4 loads, not eight scalar ones. Same eight values in the same eight fmas, so it is
      // bit-identical; `c` is a multiple of 8 and `xs` is n_embd, so both are 32-byte aligned.
      //
      // THE COST HERE IS x, NOT THE WEIGHT. A wave owns one row and re-reads all T activation
      // vectors for it, so the working set grows with T while the weight traffic does not. There is
      // a T above which that set no longer fits in cache, and crossing it costs far more than the
      // extra arithmetic is worth — which is what `kMvMultiXFast` caps, and where a caller chooses
      // between this and the GEMM.
      const float* xv = x + (size_t)t * xs + c;
      const float4 xa = *(const float4*)(xv);
      const float4 xb = *(const float4*)(xv + 4);
      a0[t] = fmaf(w0, xa.x, a0[t]);
      a0[t] = fmaf(w1, xa.y, a0[t]);
      a1[t] = fmaf(w2, xa.z, a1[t]);
      a1[t] = fmaf(w3, xa.w, a1[t]);
      a2[t] = fmaf(w4, xb.x, a2[t]);
      a2[t] = fmaf(w5, xb.y, a2[t]);
      a3[t] = fmaf(w6, xb.z, a3[t]);
      a3[t] = fmaf(w7, xb.w, a3[t]);
    }
  }
  for (uint32_t c = full + (uint32_t)lane; c < cols; c += kWave) {
    const float wv = __uint_as_float((uint32_t)aff::load_nt<NT_LOAD>(&w[c]) << 16);
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) a0[t] = fmaf(wv, x[(size_t)t * xs + c], a0[t]);
  }
#pragma unroll
  for (uint32_t t = 0; t < T; ++t) out[t] = wave_reduce_add((a0[t] + a1[t]) + (a2[t] + a3[t]));
}

template <uint32_t T, bool NT_LOAD>
__global__ __launch_bounds__(kDenseThreads) void matvec_multix_kernel(MvBatchArgs a,
                                                                     const float* __restrict__ x,
                                                                     uint32_t xs) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  for (uint32_t g = blockIdx.x * kDenseWaves + wave; g < a.total_rows;
       g += gridDim.x * kDenseWaves) {
    uint32_t j = 0;
    while (g >= a.row_end[j]) ++j;
    const uint32_t base = j ? a.row_end[j - 1] : 0u;
    const uint32_t row = g - base, rows_j = a.row_end[j] - base;
    float acc[T];
    bf16_row_dot_multix<T, NT_LOAD>(as_global((const uint16_t*)a.data[j]), x, xs, row, a.cols,
                                    lane, acc);
    if (lane == 0) {
      // Token-major, so the pool reads token t's whole projection as one contiguous row and needs
      // no transpose behind this at all.
#pragma unroll
      for (uint32_t t = 0; t < T; ++t) a.out[j][(size_t)t * rows_j + row] = acc[t] * a.scale[j];
    }
  }
}

bool matvec_multix_hip(const MvJob* jobs, uint32_t n_jobs, const float* x, uint32_t cols,
                       uint32_t nt, uint32_t x_stride, void* stream) {
  if (!n_jobs || n_jobs > kMvBatchMax || !nt || nt > kMvMultiXMax) return false;
  for (uint32_t i = 0; i < n_jobs; ++i)
    if (jobs[i].quant != AFF_BF16) return false;
  MvBatchArgs a{};
  uint32_t acc = 0;
  for (uint32_t i = 0; i < n_jobs; ++i) {
    a.data[i] = jobs[i].data;
    a.scales[i] = jobs[i].scales;
    a.out[i] = jobs[i].out;
    a.quant[i] = jobs[i].quant;
    a.scale[i] = jobs[i].scale;
    acc += jobs[i].rows;
    a.row_end[i] = acc;
  }
  for (uint32_t i = n_jobs; i < kMvBatchMax; ++i) a.row_end[i] = 0xFFFFFFFFu;
  a.n_jobs = n_jobs;
  a.cols = cols;
  a.sc_cols = (cols + 127) / 128;
  a.total_rows = acc;
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (acc + kDenseWaves - 1) / kDenseWaves), kDenseWaves);
  const bool nt_load = aff::dense_nt_load_enabled();
#define AFF_MULTIX(T, NT)                                                                         \
  case T:                                                                                         \
    hipLaunchKernelGGL((matvec_multix_kernel<T, NT>), dim3(blocks), dim3(kDenseThreads), 0,       \
                       (hipStream_t)stream, a, x, x_stride); AFF_HIP_CHECK(hipGetLastError());    \
    break
#define AFF_MULTIX_ALL(NT)                                                                        \
  switch (nt) {                                                                                   \
    AFF_MULTIX(1, NT); AFF_MULTIX(2, NT); AFF_MULTIX(3, NT); AFF_MULTIX(4, NT);                   \
    AFF_MULTIX(5, NT); AFF_MULTIX(6, NT); AFF_MULTIX(7, NT); AFF_MULTIX(8, NT);                   \
    default: return false;                                                                        \
  }
  if (nt_load) { AFF_MULTIX_ALL(true); } else { AFF_MULTIX_ALL(false); }
#undef AFF_MULTIX_ALL
#undef AFF_MULTIX
  AFF_HIP_CHECK(hipGetLastError());
  return true;
}

// Gate and up share `x` and the row index, so one wave takes both dots and applies the SwiGLU on the
// spot. Separately they are a batched matvec followed by an elementwise kernel over a few thousand
// floats — far too little work to be worth a dependent launch.
//
// The two row dots cost twice the registers of one, which is fine here: the wave still owns one row
// and nothing crosses lanes until the reductions at the end.
template <bool NT_LOAD>
__global__ __launch_bounds__(kDenseThreads) void mv_gate_up_swiglu_kernel(
    MvGuArgs a, const float* __restrict__ x) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  for (uint32_t row = blockIdx.x * kDenseWaves + wave; row < a.rows;
       row += gridDim.x * kDenseWaves) {
    const float g = a.quant_g == AFF_FP8_E4M3
        ? fp8_row_dot<NT_LOAD>(as_global((const uint8_t*)a.wg), as_global(a.sg), x, row, a.cols,
                               a.sc_cols, lane)
        : bf16_row_dot<NT_LOAD>(as_global((const uint16_t*)a.wg), x, row, a.cols, lane);
    const float u = a.quant_u == AFF_FP8_E4M3
        ? fp8_row_dot<NT_LOAD>(as_global((const uint8_t*)a.wu), as_global(a.su), x, row, a.cols,
                               a.sc_cols, lane)
        : bf16_row_dot<NT_LOAD>(as_global((const uint16_t*)a.wu), x, row, a.cols, lane);
    if (lane == 0) {
      float gv = g, uv = u;
      // Identical to the standalone SwiGLU above, deliberately: this is the same arithmetic moved,
      // not a new formulation, and the two must not drift.
      if (a.limit > 0.0f) { gv = fminf(gv, a.limit); uv = fminf(a.limit, fmaxf(-a.limit, uv)); }
      a.out[row] = (gv / (1.0f + expf(-gv))) * uv;
    }
  }
}

void mv_gate_up_swiglu_hip(const void* wg, const uint8_t* sg, uint32_t quant_g, const void* wu,
                           const uint8_t* su, uint32_t quant_u, const float* x, float* out,
                           uint32_t rows, uint32_t cols, float limit, void* stream) {
  MvGuArgs a{};
  a.wg = wg; a.sg = sg; a.quant_g = quant_g;
  a.wu = wu; a.su = su; a.quant_u = quant_u;
  a.out = out; a.rows = rows; a.cols = cols;
  a.sc_cols = (cols + 127) / 128;
  a.limit = limit;
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + kDenseWaves - 1) / kDenseWaves), kDenseWaves);
  if (aff::dense_nt_load_enabled()) {
    hipLaunchKernelGGL((mv_gate_up_swiglu_kernel<true>), dim3(blocks), dim3(kDenseThreads), 0,
                       (hipStream_t)stream, a, x);
  } else {
    hipLaunchKernelGGL((mv_gate_up_swiglu_kernel<false>), dim3(blocks), dim3(kDenseThreads), 0,
                       (hipStream_t)stream, a, x);
  }
  AFF_HIP_CHECK(hipGetLastError());
}

void matvec_batch_hip(const MvJob* jobs, uint32_t n_jobs, const float* x, uint32_t cols,
                      void* stream, const MvStage* stage) {
  if (!n_jobs || n_jobs > kMvBatchMax) return;
  MvBatchArgs a{};
  if (stage && stage->dst && stage->n) {
    a.stage_src = stage->src; a.stage_dst = stage->dst;
    a.stage_n = stage->n;     a.stage_stride = stage->stride;
  }
  uint32_t acc = 0;
  for (uint32_t i = 0; i < n_jobs; ++i) {
    a.data[i] = jobs[i].data;
    a.scales[i] = jobs[i].scales;
    a.out[i] = jobs[i].out;
    a.quant[i] = jobs[i].quant;
    a.scale[i] = jobs[i].scale;
    acc += jobs[i].rows;
    a.row_end[i] = acc;
  }
  // The scan in the kernel is unguarded, so every index below total_rows must terminate it. Pad the
  // unused slots past the end rather than bounds-checking on the hot path.
  for (uint32_t i = n_jobs; i < kMvBatchMax; ++i) a.row_end[i] = 0xFFFFFFFFu;
  a.n_jobs = n_jobs;
  a.cols = cols;
  a.sc_cols = (cols + 127) / 128;
  a.total_rows = acc;
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (acc + kDenseWaves - 1) / kDenseWaves), kDenseWaves);
  if (aff::dense_nt_load_enabled()) {
    hipLaunchKernelGGL((matvec_batch_kernel<true>), dim3(blocks), dim3(kDenseThreads), 0,
                       (hipStream_t)stream, a, x);
  } else {
    hipLaunchKernelGGL((matvec_batch_kernel<false>), dim3(blocks), dim3(kDenseThreads), 0,
                       (hipStream_t)stream, a, x);
  }
  AFF_HIP_CHECK(hipGetLastError());
}


void matvec_fp8_hip(const uint8_t* W, const uint8_t* S, const float* x, uint32_t rows,
                    uint32_t cols, float* out, void* stream) {
  // NO LDS STAGING, deliberately. With uint4 loads a lane reads 16 consecutive activations, so 16
  // lanes land on the same LDS bank and the conflicts cost more than the staging saves. `x` is small
  // enough that every wave in the block keeps it in L1 regardless.
  const uint32_t rb = mv_rb(rows, cols);
  const bool nt_load = aff::dense_nt_load_enabled();
  if (rb > 1u) {
    const uint32_t per = kDenseWaves * rb;
    const uint32_t blocks = aff::safe_grid_blocks(
        std::min<uint32_t>(2048u, (rows + per - 1) / per), kDenseWaves);
    const uint32_t sc = (cols + 127) / 128;
#define AFF_MVRB(N, NT)                                                                        \
  hipLaunchKernelGGL((matvec_fp8_rb_kernel<N, NT>), dim3(blocks), dim3(kDenseThreads), 0,      \
                     (hipStream_t)stream, W, S, x, out, rows, cols, sc)
    if (nt_load) {
      if (rb == 2u) { AFF_MVRB(2, true); }
      else if (rb == 4u) { AFF_MVRB(4, true); }
      else { AFF_MVRB(8, true); }
    } else {
      if (rb == 2u) { AFF_MVRB(2, false); }
      else if (rb == 4u) { AFF_MVRB(4, false); }
      else { AFF_MVRB(8, false); }
    }
#undef AFF_MVRB
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + kDenseWaves - 1) / kDenseWaves), kDenseWaves);
  if (nt_load) {
    hipLaunchKernelGGL((matvec_fp8_kernel<true>), dim3(blocks), dim3(kDenseThreads),
                       0, (hipStream_t)stream, W, S, x, out, rows, cols,
                       (cols + 127) / 128, 0);
  } else {
    hipLaunchKernelGGL((matvec_fp8_kernel<false>), dim3(blocks), dim3(kDenseThreads),
                       0, (hipStream_t)stream, W, S, x, out, rows, cols,
                       (cols + 127) / 128, 0);
  }
  AFF_HIP_CHECK(hipGetLastError());
}

// out = W * rmsnorm(x, nw), in one launch. `xn` may be null; when it is not, the normalised vector
// is also written there for whoever else wanted it.
//
// The grid comes out of the SAME mv_rb as the unfused path, so the fold cannot silently re-block
// the matvec underneath itself — the A/B stays a fold and not a fold plus a geometry change.
void matvec_fp8_rmsnorm_hip(const uint8_t* W, const uint8_t* S, const float* x, const float* nw,
                            float eps, uint32_t rows, uint32_t cols, float* out, float* xn,
                            void* stream) {
  const uint32_t rb = mv_rb(rows, cols);
  const uint32_t per = kDenseWaves * rb;
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + per - 1) / per), kDenseWaves);
  const uint32_t sc = (cols + 127) / 128;
#define AFF_MVRN(N, NT)                                                                        \
  hipLaunchKernelGGL((matvec_fp8_rn_kernel<N, NT>), dim3(blocks), dim3(kDenseThreads), 0,      \
                     (hipStream_t)stream, W, S, x, nw, out, xn, rows, cols, sc, eps); AFF_HIP_CHECK(hipGetLastError())
  if (aff::dense_nt_load_enabled()) {
    if (rb == 1u) { AFF_MVRN(1, true); }
    else if (rb == 2u) { AFF_MVRN(2, true); }
    else if (rb == 4u) { AFF_MVRN(4, true); }
    else { AFF_MVRN(8, true); }
  } else {
    if (rb == 1u) { AFF_MVRN(1, false); }
    else if (rb == 2u) { AFF_MVRN(2, false); }
    else if (rb == 4u) { AFF_MVRN(4, false); }
    else { AFF_MVRN(8, false); }
  }
#undef AFF_MVRN
  AFF_HIP_CHECK(hipGetLastError());
}

void expert_ffn_mono_hip(const DeviceExpert* experts, const float* weights, uint32_t n_experts,
                         const float* cb, const float* x, float swiglu_limit,
                         float* scratch, float* out, void* stream) {
  aff_tr_guard("expert_ffn_mono_hip");
  if (!n_experts || n_experts > kMaxBatch) return;
  MonoArgs a{};
  for (uint32_t k = 0; k < n_experts; ++k) {
    a.gate.data[k] = experts[k].gate.data; a.gate.scales[k] = experts[k].gate.scales;
    a.gate.rscales[k] = experts[k].gate.rscales;
    a.up.data[k] = experts[k].up.data; a.up.scales[k] = experts[k].up.scales;
    a.up.rscales[k] = experts[k].up.rscales;
    a.down.data[k] = experts[k].down.data; a.down.scales[k] = experts[k].down.scales;
    a.down.rscales[k] = experts[k].down.rscales;
  }
  a.weights = weights; a.cb = cb; a.x = x; a.scratch = scratch; a.out = out;
  a.n_experts = n_experts;
  a.inter = experts[0].gate.rows;
  a.hidden = experts[0].gate.cols;
  a.limit = swiglu_limit;

  // The grid MUST fit on the device at once or grid.sync() deadlocks, so it is sized from the
  // occupancy this kernel actually achieves — never from a guess. Cached per device, and per
  // device is the point: HIP device 0 need not be one of ours (see gfx12_devices), and the two
  // cards do not have to be the same part.
  int dev = 0;
  AFF_HIP_CHECK(hipGetDevice(&dev));
  if (dev < 0 || dev >= kMaxGpuDevices) {
    aff::ui::fatal("device ordinal %d is outside kMaxGpuDevices (%d)\n", dev, kMaxGpuDevices);
    std::abort();
  }
  static int grid_blocks[kMaxGpuDevices] = {};
  if (!grid_blocks[dev]) {
    int per_wgp = 0;
    AFF_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_wgp, (const void*)expert_ffn_mono_kernel, kThreads, 0));
    hipDeviceProp_t pr{};
    AFF_HIP_CHECK(hipGetDeviceProperties(&pr, dev));
    grid_blocks[dev] = per_wgp * pr.multiProcessorCount;
    if (grid_blocks[dev] < 1) grid_blocks[dev] = 1;
  }

  AFF_HIP_CHECK(hipMemsetAsync(scratch, 0, (size_t)2 * n_experts * a.inter * sizeof(float),
                               (hipStream_t)stream));
  void* args[] = {&a};
  AFF_HIP_CHECK(hipLaunchCooperativeKernel((const void*)expert_ffn_mono_kernel,
                                           dim3(grid_blocks[dev]), dim3(kThreads), args, 0,
                                           (hipStream_t)stream));
}

void expert_gemv_multix_hip(const DeviceMatrix* mats, const float* const* xs, const float* weights,
                            uint32_t n_mats, const float* cb, float* y, void* stream) {
  if (!n_mats) return;
  const uint32_t rows = mats[0].rows, cols = mats[0].cols;
  // expert_gemv_kernel_tr already reads p.xs[m] per matrix, so it is the multix form — a shared-x
  // caller just passes the same pointer n times. One kernel covers both cases here, where the
  // row-major path needs two that differ in one line.
  const bool tr = expert_planes_are_colgroup_major();
  const uint32_t rows_per_block = tr ? kWave : kWavesPerBlock;
  const uint32_t blocks = (rows + rows_per_block - 1) / rows_per_block;
  const uint32_t ng = cols / kEK;
  const bool use6 = tr && (ng % (uint32_t)kWavesPerBlock != 0u) && (ng % 6u == 0u);
  const uint32_t tr_blocks = aff::safe_grid_blocks(blocks, use6 ? 6u : (uint32_t)kWavesPerBlock);
  const uint32_t v8_blocks = aff::safe_grid_blocks(blocks, (uint32_t)kWavesPerBlock);
  const bool nt_load = aff::dense_nt_load_enabled();
  for (uint32_t off = 0; off < n_mats; off += kMaxBatch) {
    const uint32_t n = std::min<uint32_t>(kMaxBatch, n_mats - off);
    BatchPtrs p{};
    for (uint32_t i = 0; i < n; ++i) {
      p.data[i] = mats[off + i].data;
      p.scales[i] = mats[off + i].scales;
      p.rscales[i] = mats[off + i].rscales;
      p.xs[i] = xs[off + i];
    }
    if (tr) {
      // Same wire-format switch as expert_gemv_batch_hip; see the comment there.
      const uint32_t fmt = expert_wire_format();
#define AFF_GTRX(FV, NT)                                                                          \
  do {                                                                                             \
    if (use6) {                                                                                    \
      hipLaunchKernelGGL((expert_gemv_kernel_tr<FV, 6u, NT>), dim3(tr_blocks), dim3(6u * kWave),  \
                         0, (hipStream_t)stream, p, weights + off, n, cb, y, rows, cols);          \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gemv_kernel_tr<FV, (uint32_t)kWavesPerBlock, NT>),                \
                         dim3(tr_blocks), dim3(kThreads), 0, (hipStream_t)stream, p,               \
                         weights + off, n, cb, y, rows, cols);                                     \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_GTRX_FMT(NT)                                                                           \
  do {                                                                                             \
    if (fmt == kFmtQuad2S) { AFF_GTRX(kFmtQuad2S, NT); }                                           \
    else if (fmt == kFmtQuad4S) { AFF_GTRX(kFmtQuad4S, NT); }                                      \
    else if (fmt == kFmtQuad4) { AFF_GTRX(kFmtQuad4, NT); }                                        \
    else if (fmt == kFmtQuad8) { AFF_GTRX(kFmtQuad8, NT); }                                        \
    else { AFF_GTRX(kFmtPair16, NT); }                                                             \
  } while (0)
      if (nt_load) { AFF_GTRX_FMT(true); } else { AFF_GTRX_FMT(false); }
#undef AFF_GTRX_FMT
#undef AFF_GTRX
    } else if (nt_load) {
      hipLaunchKernelGGL((expert_gemv_multix_kernel<true>), dim3(v8_blocks), dim3(kThreads), 0,
                         (hipStream_t)stream, p, weights + off, n, cb, y, rows, cols);
    } else {
      hipLaunchKernelGGL((expert_gemv_multix_kernel<false>), dim3(v8_blocks), dim3(kThreads), 0,
                         (hipStream_t)stream, p, weights + off, n, cb, y, rows, cols);
    }
    AFF_HIP_CHECK(hipGetLastError());
  }
}

// n_mats matrices of the SAME shape, each reading its own x and writing its own y. See
// expert_gemv_kernel_tr_split for why decode wants this and the accumulating form cannot serve it.
//
// Returns false when the planes are not colgroup-major — the row-major layout has no split kernel
// and the caller falls back to a launch per matrix, which is what it did for every layout before.
bool expert_gemv_split_hip(const DeviceMatrix* mats, const float* const* xs, float* const* ys,
                           const float* weights, uint32_t n_mats, const float* cb, void* stream) {
  if (!n_mats) return true;
  if (!expert_planes_are_colgroup_major()) return false;
  const uint32_t rows = mats[0].rows, cols = mats[0].cols;
  // RB=1: blocking rows measures worse here, unlike the dense FP8 matvec. The two kernels differ in
  // what the activation load is — there each lane reads its own 16 columns, so sharing the window
  // across rows removes real traffic, while here every lane wants the same values and L0 already
  // broadcasts them. Blocking would remove nothing and pay RB times the code registers.
  constexpr uint32_t rb = 1u;
  // A block owns rb*kWave rows; anything that would leave the last block ragged falls back, because
  // the ragged lanes re-read row0 and a STORE (unlike the accumulate) would then write it twice.
  const uint32_t use_rb = (rows % (rb * kWave) == 0) ? rb : 1u;
  const uint32_t nb = rows / (use_rb * kWave);
  const bool nt_load = aff::dense_nt_load_enabled();
  for (uint32_t off = 0; off < n_mats; off += kMaxBatch) {
    const uint32_t n = std::min<uint32_t>(kMaxBatch, n_mats - off);
    BatchPtrs p{};
    for (uint32_t i = 0; i < n; ++i) {
      // Same shape for every member, or the (matrix, row) grid maps to the wrong plane. A mixed
      // batch here would read one expert's bytes with another's stride and still finish.
      if (mats[off + i].rows != rows || mats[off + i].cols != cols) return false;
      p.data[i] = mats[off + i].data;
      p.scales[i] = mats[off + i].scales;
      p.rscales[i] = mats[off + i].rscales;
      p.xs[i] = xs[off + i];
      p.ys[i] = ys[off + i];
    }
    const uint32_t blocks = n * nb;
    const uint32_t ng = cols / kEK;
    const bool use6 = (ng % (uint32_t)kWavesPerBlock != 0u) && (ng % 6u == 0u);
    const uint32_t launch_blocks =
        aff::safe_grid_blocks(blocks, use6 ? 6u : (uint32_t)kWavesPerBlock);
    const uint32_t fmt = expert_wire_format();
#define AFF_GSPL(FV, RV, NT)                                                                      \
  do {                                                                                             \
    if (use6) {                                                                                    \
      hipLaunchKernelGGL((expert_gemv_kernel_tr_split<FV, RV, 6u, NT>), dim3(launch_blocks),       \
                         dim3(6u * kWave), 0, (hipStream_t)stream, p, weights + off, n, cb, rows,  \
                         cols);                                                                    \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gemv_kernel_tr_split<FV, RV, (uint32_t)kWavesPerBlock, NT>),      \
                         dim3(launch_blocks), dim3(kThreads), 0, (hipStream_t)stream, p,           \
                         weights + off, n, cb, rows, cols);                                        \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_GSPR(FV, NT)                                                                           \
  do { if (use_rb == 4u) { AFF_GSPL(FV, 4, NT); }                                                  \
       else if (use_rb == 2u) { AFF_GSPL(FV, 2, NT); }                                             \
       else { AFF_GSPL(FV, 1, NT); } } while (0)
#define AFF_GSPR_FMT(NT)                                                                           \
  do {                                                                                             \
    if (fmt == kFmtQuad2S) { AFF_GSPR(kFmtQuad2S, NT); }                                           \
    else if (fmt == kFmtQuad4S) { AFF_GSPR(kFmtQuad4S, NT); }                                      \
    else if (fmt == kFmtQuad4) { AFF_GSPR(kFmtQuad4, NT); }                                        \
    else if (fmt == kFmtQuad8) { AFF_GSPR(kFmtQuad8, NT); }                                        \
    else { AFF_GSPR(kFmtPair16, NT); }                                                             \
  } while (0)
    if (nt_load) { AFF_GSPR_FMT(true); } else { AFF_GSPR_FMT(false); }
#undef AFF_GSPR_FMT
#undef AFF_GSPR
#undef AFF_GSPL
    AFF_HIP_CHECK(hipGetLastError());
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------

bool hip_available() { return !gfx12_devices().empty(); }

std::string hip_device_summary() {
  const std::vector<int> devs = gfx12_devices();
  if (devs.empty()) return "no gfx12 devices";
  std::string out;
  for (int i : devs) {
    DeviceInfo d;
    std::string err;
    if (!hip_device_info(i, &d, &err)) { out += err + "\n"; continue; }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "gpu%d %s  %d CUs  %.1f/%.1f GiB free  %d KiB LDS/block\n",
                  d.index, d.arch.c_str(), d.cus, d.vram_free / 1073741824.0,
                  d.vram_total / 1073741824.0, d.lds_per_block / 1024);
    out += buf;
  }
  return out;
}

void expert_gemv_batch_hip(const DeviceMatrix* mats, const float* weights, uint32_t n_mats,
                           const float* cb, const float* x, float* y, void* stream) {
  if (!n_mats) return;
  const uint32_t rows = mats[0].rows, cols = mats[0].cols;
  const bool tr = expert_planes_are_colgroup_major();
  // A block covers ONE row per wave row-major, and 32 rows (all waves splitting the columns)
  // colgroup-major. Getting this wrong is not a fault — it is a grid that silently covers a
  // fraction of the matrix.
  const uint32_t rows_per_block = tr ? kWave : kWavesPerBlock;
  const uint32_t blocks = (rows + rows_per_block - 1) / rows_per_block;
  const uint32_t ng = cols / kEK;
  const bool use6 = tr && (ng % (uint32_t)kWavesPerBlock != 0u) && (ng % 6u == 0u);
  const uint32_t tr_blocks = aff::safe_grid_blocks(blocks, use6 ? 6u : (uint32_t)kWavesPerBlock);
  const uint32_t v8_blocks = aff::safe_grid_blocks(blocks, (uint32_t)kWavesPerBlock);

  const bool nt_load = aff::dense_nt_load_enabled();
  for (uint32_t off = 0; off < n_mats; off += kMaxBatch) {
    const uint32_t n = std::min<uint32_t>(kMaxBatch, n_mats - off);
    BatchPtrs p{};
    for (uint32_t i = 0; i < n; ++i) {
      p.data[i] = mats[off + i].data;
      p.scales[i] = mats[off + i].scales;
      p.rscales[i] = mats[off + i].rscales;
      p.xs[i] = x;
    }
    // `weights` is a device pointer, so the kernel still reads it from memory; only the pointer
    // TABLES move into arguments. That keeps the router weights where the caller put them.
    // The layout wins over the variant knob: the older variants all read row-major and would
    // return silently wrong numbers against a colgroup-major slab.
    if (tr) {
      // Same wire-format switch as the batched GEMM, and for the same reason: decode reads the
      // very same planes through this kernel, so a container the GEMM understands and this does
      // not is silently wrong output rather than a failure.
      const uint32_t fmt = expert_wire_format();
#define AFF_GTR(FV, NT)                                                                           \
  do {                                                                                             \
    if (use6) {                                                                                    \
      hipLaunchKernelGGL((expert_gemv_kernel_tr<FV, 6u, NT>), dim3(tr_blocks), dim3(6u * kWave),  \
                         0, (hipStream_t)stream, p, weights + off, n, cb, y, rows, cols);          \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gemv_kernel_tr<FV, (uint32_t)kWavesPerBlock, NT>),                \
                         dim3(tr_blocks), dim3(kThreads), 0, (hipStream_t)stream, p,               \
                         weights + off, n, cb, y, rows, cols);                                     \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_GTR_FMT(NT)                                                                            \
  do {                                                                                             \
    if (fmt == kFmtQuad2S) { AFF_GTR(kFmtQuad2S, NT); }                                            \
    else if (fmt == kFmtQuad4S) { AFF_GTR(kFmtQuad4S, NT); }                                       \
    else if (fmt == kFmtQuad4) { AFF_GTR(kFmtQuad4, NT); }                                         \
    else if (fmt == kFmtQuad8) { AFF_GTR(kFmtQuad8, NT); }                                         \
    else { AFF_GTR(kFmtPair16, NT); }                                                              \
  } while (0)
      if (nt_load) { AFF_GTR_FMT(true); } else { AFF_GTR_FMT(false); }
#undef AFF_GTR_FMT
#undef AFF_GTR
      AFF_HIP_CHECK(hipGetLastError());
      continue;
    }
    // Row-major, which only a test or a bench that builds its own planes ever asks for.
    if (nt_load) {
      hipLaunchKernelGGL((expert_gemv_kernel_v8<true>), dim3(v8_blocks), dim3(kThreads), 0,
                         (hipStream_t)stream, p, weights + off, n, cb, y, rows, cols);
    } else {
      hipLaunchKernelGGL((expert_gemv_kernel_v8<false>), dim3(v8_blocks), dim3(kThreads), 0,
                         (hipStream_t)stream, p, weights + off, n, cb, y, rows, cols);
    }
    AFF_HIP_CHECK(hipGetLastError());
  }
  // No synchronise here. Work is ordered on the stream, and the caller's download (or explicit
  // sync) is what needs to wait — not every intermediate stage of an FFN.
}

void expert_ffn_hip(const DeviceExpert* experts, const float* weights, uint32_t n_experts,
                    const float* cb, const float* x, float swiglu_limit,
                    float* scratch, float* out, void* stream) {
  if (!n_experts) return;
  // The staged path is the default, not the megakernel. The megakernel's overhead is fixed — two
  // grid.sync barriers and a grid sized to what fits resident rather than to the work — so it wins
  // only while the per-launch cost is a large share of the FFN. Faster row kernels shrank the work
  // it overlaps until that stopped being true. It is kept and still verified bit-identical, because
  // the balance tips back as soon as the FFN grows: more experts, or a batch above one.
  const uint32_t inter = experts[0].gate.rows;
  hipStream_t st = (hipStream_t)stream;

  // Unit weights for gate/up: the router weight belongs on the DOWN projection, where it scales an
  // expert's whole contribution exactly once. One persistent device float, not a per-call malloc.
  // Keyed by device. A single function-local static is a device-0 pointer that gets dereferenced
  // on device 1 the moment placement spreads a token's experts across both cards — a page fault
  // that no single-GPU test can reach, and whose address is identical every run because the
  // allocation is tiny and deterministic.
  static DeviceBuffer<float> ones[kMaxGpuDevices];
  int cur_dev = 0;
  AFF_HIP_CHECK(hipGetDevice(&cur_dev));
  DeviceBuffer<float>& ones_d = ones[cur_dev % kMaxGpuDevices];
  if (ones_d.size() < 2 * kMaxBatch) {
    ones_d.alloc(2 * kMaxBatch);
    const std::vector<float> o(2 * kMaxBatch, 1.0f);
    ones_d.upload(o.data(), o.size());
  }

  // Three of the four stages collapse to one launch each:
  //   * gate and up write their own intermediates, so they cannot accumulate into one vector the way
  //     `down` does — but they can share a launch, which is what expert_gemv_split_hip does. Without
  //     it this is two launches per expert, each on a matrix too small to reach streaming bandwidth.
  //   * swiglu is elementwise over every expert           -> one launch
  //   * down accumulates all experts into the same vector -> one launch
  //
  // The split kernel stores rather than accumulates, which also retires the memset that had to zero
  // the whole scratch buffer first.
  thread_local std::vector<DeviceMatrix> gu;
  thread_local std::vector<const float*> gu_x;
  thread_local std::vector<float*> gu_y;
  gu.resize(2 * (size_t)n_experts);
  gu_x.assign(2 * (size_t)n_experts, x);
  gu_y.resize(2 * (size_t)n_experts);
  for (uint32_t k = 0; k < n_experts; ++k) {
    float* g = scratch + (size_t)(2 * k) * inter;
    gu[2 * k] = experts[k].gate;     gu_y[2 * k] = g;
    gu[2 * k + 1] = experts[k].up;   gu_y[2 * k + 1] = g + inter;
  }
  if (!expert_gemv_split_hip(gu.data(), gu_x.data(), gu_y.data(), ones_d.get(),
                             (uint32_t)gu.size(), cb, stream)) {
    // Row-major planes have no split kernel. The old shape, memset included, because the
    // accumulating form it falls back to needs a zeroed destination.
    AFF_HIP_CHECK(hipMemsetAsync(scratch, 0, (size_t)2 * n_experts * inter * sizeof(float), st));
    for (uint32_t k = 0; k < n_experts; ++k) {
      float* g = scratch + (size_t)(2 * k) * inter;
      expert_gemv_batch_hip(&experts[k].gate, ones_d.get(), 1, cb, x, g, stream);
      expert_gemv_batch_hip(&experts[k].up, ones_d.get(), 1, cb, x, g + inter, stream);
    }
  }
  {
    const uint32_t threads = 256;
    const uint32_t total = n_experts * inter;
    const uint32_t blocks = (total + threads - 1) / threads;
    const aff::FastDivU32 inter_fd = aff::make_fast_div_u32(inter);
    hipLaunchKernelGGL(swiglu_all_kernel, dim3(blocks), dim3(threads), 0, st,
                       scratch, n_experts, inter, inter_fd, swiglu_limit);
    AFF_HIP_CHECK(hipGetLastError());
  }
  thread_local std::vector<DeviceMatrix> downs;
  thread_local std::vector<const float*> acts;
  downs.resize(n_experts);
  acts.resize(n_experts);
  for (uint32_t k = 0; k < n_experts; ++k) {
    downs[k] = experts[k].down;
    acts[k] = scratch + (size_t)(2 * k) * inter;
  }
  expert_gemv_multix_hip(downs.data(), acts.data(), weights, n_experts, cb, out, stream);
}

void expert_gemv_hip(const DeviceMatrix& m, const float* cb, const float* x, float w, float* y,
                     void* stream) {
  static DeviceBuffer<float> wbuf[kMaxGpuDevices];   // per device, see expert_ffn_hip
  int cur_dev = 0;
  AFF_HIP_CHECK(hipGetDevice(&cur_dev));
  DeviceBuffer<float>& wb = wbuf[cur_dev % kMaxGpuDevices];
  if (wb.size() < 1) wb.alloc(1);
  AFF_HIP_CHECK(hipMemcpy(wb.get(), &w, sizeof(float), hipMemcpyHostToDevice));
  expert_gemv_batch_hip(&m, wb.get(), 1, cb, x, y, stream);
  AFF_HIP_CHECK(hipStreamSynchronize((hipStream_t)stream));
}

static inline bool env_default_on(const char* name) {
  const char* s = std::getenv(name);
  return !s || !*s || std::strcmp(s, "0") != 0;
}

static inline bool env_default_off(const char* name) {
  const char* s = std::getenv(name);
  return s && *s && std::strcmp(s, "0") != 0;
}

bool expert_mxfp4_ps_direct_b_enabled() {
  return AFF_CACHED_ENV_BOOL(mxfp4_ps_direct_b, env_default_off("AFF_MXFP4_PS_DIRECT_B"));
}

bool expert_q2_direct_b_enabled() {
  return AFF_CACHED_ENV_BOOL(q2_direct_b, env_default_off("AFF_Q2_DIRECT_B"));
}

bool moe_gu_z_outer_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_gu_z_outer, env_default_off("AFF_MOE_GU_Z_OUTER"));
}

bool swiglu_narrow_tok_enabled() {
  return AFF_CACHED_ENV_BOOL(swiglu_narrow_tok, env_default_on("AFF_SWIGLU_NARROW_TOK"));
}

bool expert_halftr_dedup_enabled() {
  return AFF_CACHED_ENV_BOOL(expert_halftr_dedup, [] {
    const char* s = std::getenv("AFF_EXPERT_HALFTR_DEDUP");
    if (!s || !*s) return AFF_EXPERT_HALFTR_DEDUP != 0;
    return std::strcmp(s, "0") != 0;
  }());
}

bool expert_buf_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(expert_buf_v2, [] {
    if (const char* s = std::getenv("AFF_EXPERT_BUF_V2"); s && *s) {
      return std::strcmp(s, "0") != 0;
    }
    if (const char* s = std::getenv("AFF_EXPERT_DECODE_V2"); s && *s) {
      return std::strcmp(s, "0") != 0;
    }
    return false;
  }());
}

bool expert_mxfp4_ps_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(mxfp4_ps_v2, env_default_on("AFF_MXFP4_PS_V2"));
}

bool expert_mxfp4_prefill_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(mxfp4_prefill_v2, env_default_on("AFF_MXFP4_PREFILL_V2"));
}

static std::atomic<bool> g_mxfp4_oor_seen{false};

void expert_mxfp4_reset_oor_flag() {
  g_mxfp4_oor_seen.store(false, std::memory_order_relaxed);
}

bool expert_mxfp4_oor_seen() {
  return g_mxfp4_oor_seen.load(std::memory_order_relaxed);
}

bool mxfp4_bf8_scale_fold_enabled() {
  return AFF_CACHED_ENV_BOOL(mxfp4_bf8_scale_fold, env_default_off("AFF_MXFP4_BF8_SCALE_FOLD"));
}

bool moe_scatter_k6_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_scatter_k6, [] {
    const char* s = std::getenv("AFF_MOE_SCATTER_K6");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

static inline uint32_t moe_fuse_gu_swiglu_mode() {
  return AFF_CACHED_ENV_U32(moe_fuse_gu_swiglu_mode, []() -> uint32_t {
    const char* s = std::getenv("AFF_MOE_FUSE_GU_SWIGLU");
    if (!s || !*s) return 1u;
    if (std::strcmp(s, "0") == 0) return 0u;
    if (std::strcmp(s, "2") == 0) return 2u;
    return 1u;
  }());
}

bool moe_fuse_gu_swiglu_enabled() {
  return moe_fuse_gu_swiglu_mode() != 0u;
}

bool moe_lowm_splitk_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_lowm_splitk, env_default_off("AFF_MOE_LOWM_SPLITK"));
}

static inline uint32_t moe_gu_direct_b_mode() {
  return AFF_CACHED_ENV_U32(moe_gu_direct_b_mode, []() -> uint32_t {
    const char* s = std::getenv("AFF_MOE_GU_DIRECT_B");
    if (!s || !*s) return 0u;
    if (std::strcmp(s, "0") == 0) return 0u;
    if (std::strcmp(s, "2") == 0) return 2u;
    return 1u;
  }());
}

void expert_swiglu_quant_hip(const uint16_t* g, const uint16_t* u, const float* w, uint8_t* out,
                             float* scales, uint32_t dim, uint32_t total, float limit,
                             void* stream, bool allow_hadamard) {
  if (!dim || !total) return;
  // Enough bands to keep every CU busy when the slot axis alone cannot: ~64 blocks, capped at the
  // band count. A prefill chunk already has more than that along the slot axis and takes gy = 1.
  const uint32_t bands = dim >> 7;
  const bool had_env = AFF_CACHED_ENV_BOOL(hadamard_rot, [] {
    const char* had_s = std::getenv("AFF_HADAMARD_ROT");
    return had_s && *had_s && *had_s != '0';
  }());
  const bool had = allow_hadamard && had_env;
  const bool had_dpp = AFF_CACHED_ENV_BOOL(expert_had32_dpp, [] {
    const char* dpp_s = std::getenv("AFF_EXPERT_HAD32_DPP");
    return !(dpp_s && dpp_s[0] == '0' && dpp_s[1] == '\0');
  }());
  if (!had && total <= 64u && swiglu_narrow_tok_enabled()) {
    const uint32_t narrow_slot_blocks = (total + kSQTokNarrow - 1u) / kSQTokNarrow;
    const uint32_t narrow_gy =
        bands ? std::min(bands, std::max(1u, 128u / std::max(1u, narrow_slot_blocks))) : 1u;
    hipLaunchKernelGGL(expert_swiglu_quant_narrow_kernel, dim3(narrow_slot_blocks, narrow_gy),
                       dim3(kSQThreadsNarrow), 0, (hipStream_t)stream, g, u, w, out, scales, dim,
                       total, limit);
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  const uint32_t slot_blocks = (total + kSQTok - 1) / kSQTok;
  const uint32_t gy = bands ? std::min(bands, std::max(1u, 64u / std::max(1u, slot_blocks))) : 1u;
  if (had && had_dpp) {
    hipLaunchKernelGGL(expert_swiglu_quant_dpp_kernel, dim3(slot_blocks, gy), dim3(kSQThreads),
                       0, (hipStream_t)stream, g, u, w, out, scales, dim, total, limit);
  } else if (had) {
    hipLaunchKernelGGL((expert_swiglu_quant_kernel<true>), dim3(slot_blocks, gy),
                       dim3(kSQThreads), 0, (hipStream_t)stream, g, u, w, out, scales, dim, total,
                       limit);
  } else {
    hipLaunchKernelGGL((expert_swiglu_quant_kernel<false>), dim3(slot_blocks, gy),
                       dim3(kSQThreads), 0, (hipStream_t)stream, g, u, w, out, scales, dim, total,
                       limit);
  }
  AFF_HIP_CHECK(hipGetLastError());
}

void expert_scatter_slots_hip(const uint16_t* y, float* block, const uint32_t* ord,
                              const uint32_t* run, uint32_t dim, uint32_t nb_tok,
                              uint32_t nb_stride, uint32_t total, void* stream,
                              bool y_slot_major) {
  if (!dim || !nb_tok || !total) return;
  const bool k6_fast = moe_scatter_k6_enabled();
  if (y_slot_major) {
    const dim3 grid((dim + 127u) / 128u, (nb_tok + 15u) / 16u);
    if ((dim & 127u) == 0u) {
      if (k6_fast) {
        hipLaunchKernelGGL((expert_scatter_slots_wide_slot_major_kernel<true, true>), grid,
                           dim3(256), 0, (hipStream_t)stream, y, block, ord, run, dim, nb_tok,
                           nb_stride);
      } else {
        hipLaunchKernelGGL((expert_scatter_slots_wide_slot_major_kernel<true, false>), grid,
                           dim3(256), 0, (hipStream_t)stream, y, block, ord, run, dim, nb_tok,
                           nb_stride);
      }
    } else {
      if (k6_fast) {
        hipLaunchKernelGGL((expert_scatter_slots_wide_slot_major_kernel<false, true>), grid,
                           dim3(256), 0, (hipStream_t)stream, y, block, ord, run, dim, nb_tok,
                           nb_stride);
      } else {
        hipLaunchKernelGGL((expert_scatter_slots_wide_slot_major_kernel<false, false>), grid,
                           dim3(256), 0, (hipStream_t)stream, y, block, ord, run, dim, nb_tok,
                           nb_stride);
      }
    }
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  const bool coal = AFF_CACHED_ENV_BOOL(moe_scatter_coal, [] {
    const char* s = std::getenv("AFF_MOE_SCATTER_COAL");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
  if (nb_tok <= 16u && total <= kScatterDecCoalMaxTotal && coal) {
    if (k6_fast) {
      hipLaunchKernelGGL((expert_scatter_slots_dec_coal_kernel<true>),
                         dim3((dim + kScatterDecCoalD - 1u) / kScatterDecCoalD),
                         dim3(kScatterDecCoalThreads), 0, (hipStream_t)stream,
                         y, block, ord, run, dim, nb_tok, nb_stride, total);
    } else {
      hipLaunchKernelGGL((expert_scatter_slots_dec_coal_kernel<false>),
                         dim3((dim + kScatterDecCoalD - 1u) / kScatterDecCoalD),
                         dim3(kScatterDecCoalThreads), 0, (hipStream_t)stream,
                         y, block, ord, run, dim, nb_tok, nb_stride, total);
    }
  } else if (nb_tok <= 32u) {
    if (k6_fast) {
      hipLaunchKernelGGL((expert_scatter_slots_dec_kernel<true>), dim3((dim + 63u) / 64u, nb_tok),
                         dim3(64), 0, (hipStream_t)stream, y, block, ord, run, dim, nb_stride,
                         total);
    } else {
      hipLaunchKernelGGL((expert_scatter_slots_dec_kernel<false>), dim3((dim + 63u) / 64u, nb_tok),
                         dim3(64), 0, (hipStream_t)stream, y, block, ord, run, dim, nb_stride,
                         total);
    }
  } else {
    hipLaunchKernelGGL((expert_scatter_slots_wide_kernel<4u>), dim3((dim + 3u) / 4u),
                       dim3(256), 0, (hipStream_t)stream, y, block, ord, run, dim, nb_tok,
                       nb_stride, total);
  }
  AFF_HIP_CHECK(hipGetLastError());
}

bool moe_wide_slot_major_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_wide_slot_major, env_default_on("AFF_MOE_WIDE_SLOT_MAJOR"));
}

bool moe_summed_down_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_summed_down, [] {
    const char* s = std::getenv("AFF_MOE_SUMMED_DOWN");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

bool moe_tail_skip_enabled(uint32_t n_tokens) {
  // Avalon 9e4f26f: disable TAIL_SKIP whenever n_tokens > 16
  if (n_tokens > 16u) return false;
  return AFF_CACHED_ENV_BOOL(moe_tail_skip, [] {
    const char* s = std::getenv("AFF_MOE_TAIL_SKIP");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

void expert_scatter_slots_summed_hip(const uint16_t* y, float* block, const uint32_t* ord,
                                     const uint32_t* run, uint32_t dim, uint32_t nb_tok,
                                     uint32_t nb_stride, uint32_t total, bool first_pass,
                                     void* stream) {
  if (!dim || !nb_tok || !total) return;
  hipLaunchKernelGGL(expert_scatter_slots_summed_kernel, dim3(dim), dim3(256), 0, (hipStream_t)stream,
                     y, block, ord, run, nb_tok, nb_stride, total, first_pass);
  AFF_HIP_CHECK(hipGetLastError());
}

// ---- the device weight layout ----------------------------------------------------------------
//
// One switch, consulted by the loader and by every kernel that touches the two planes. They MUST
// agree: a mismatch is not a crash, it is silently wrong numbers, because both layouts are the same
// size and every address stays in bounds. Colgroup-major is what the engine uses; the setter exists
// for tests and tools that build their own row-major planes.
static int g_colgroup_major = 1;

bool expert_planes_are_colgroup_major() { return g_colgroup_major != 0; }

void expert_set_plane_layout_colgroup(bool on) { g_colgroup_major = on ? 1 : 0; }

static int g_mxfp4_preshuffle_mode = -1;

bool expert_mxfp4_preshuffle_enabled() {
  if (g_mxfp4_preshuffle_mode >= 0) return g_mxfp4_preshuffle_mode != 0;
  return AFF_CACHED_ENV_BOOL(mxfp4_preshuffle, [] {
    const char* s = std::getenv("AFF_MXFP4_PRESHUFFLE");
    return !s || !*s || !(s[0] == '0' && s[1] == '\0');
  }());
}

void expert_set_mxfp4_preshuffle(int mode) {
  if (mode < 0) g_mxfp4_preshuffle_mode = -1;
  else g_mxfp4_preshuffle_mode = (mode != 0) ? 1 : 0;
}

bool expert_mxfp4_plane_preshuffled(uint64_t rows, uint64_t cols, uint32_t quant,
                                    uint32_t row_parts) {
  if (!row_parts) row_parts = 1u;
  return expert_mxfp4_preshuffle_enabled() &&
         quant == (uint32_t)AFF_MXFP4 && (cols % 64ull == 0ull) &&
         (rows % (16ull * (uint64_t)row_parts) == 0ull);
}

static bool expert_mxfp4_deinterleave_enabled() {
  return AFF_CACHED_ENV_BOOL(mxfp4_deinterleave, [] {
    const char* s = std::getenv("AFF_MXFP4_DEINTERLEAVE");
    return !s || !*s || !(s[0] == '0' && s[1] == '\0');
  }());
}

static int g_q2_preshuffle_mode = -1;

bool expert_q2_preshuffle_enabled() {
  if (g_q2_preshuffle_mode >= 0) return g_q2_preshuffle_mode != 0;
  return AFF_CACHED_ENV_BOOL(q2_preshuffle, [] {
    const char* s = std::getenv("AFF_Q2_PRESHUFFLE");
    return s && *s && !(s[0] == '0' && s[1] == '\0');
  }());
}

void expert_set_q2_preshuffle(int mode) {
  if (mode < 0) g_q2_preshuffle_mode = -1;
  else g_q2_preshuffle_mode = (mode != 0) ? 1 : 0;
}

bool expert_q2_plane_preshuffled(uint64_t rows, uint64_t cols, uint32_t quant,
                                 uint32_t row_parts, uint32_t col_parts) {
  if (!row_parts) row_parts = 1u;
  if (!col_parts) col_parts = 1u;
  if (!rows || !cols) return false;
  return expert_planes_are_colgroup_major() &&
         expert_q2_preshuffle_enabled() &&
         quant == (uint32_t)AFF_Q2P875_Q4 &&
         (cols % (uint64_t)col_parts == 0ull) &&
         ((cols / (uint64_t)col_parts) % 128ull == 0ull) &&
         (rows % (uint64_t)row_parts == 0ull) &&
         ((rows / (uint64_t)row_parts) % 64ull == 0ull);
}

// ---- the wire format -------------------------------------------------------------------------
//
// Which of the five decode paths the packed codes are. Unlike the plane layout this is NOT a
// preference — it is a property of the container, and reading a 5-bit-pair model as 10-bit quads
// (or the reverse) is in-bounds, right-sized and completely wrong. The loader sets it from the
// quant id; a bench with no loader must set it for itself before it builds a plane.
static int g_wire_format = 0;

uint32_t expert_wire_format() { return (uint32_t)g_wire_format; }

uint32_t expert_wire_format_for_quant(uint32_t q) {
  // This must track whatever the writer emits for the quant id. Pointing it at the wrong variant
  // count does not fault: the variant comes out of the wrong field bits, the LUT copy runs past its
  // buffer, and the output is merely uncorrelated. `aff-gpucheck --dq` is what catches it.
  if (q == (uint32_t)AFF_Q2P875_Q4) return (uint32_t)kFmtQuad2S;
  if (q == (uint32_t)AFF_MXFP4) return (uint32_t)AFF_MXFP4;
  return (uint32_t)kFmtPair16;
}

void expert_set_wire_format(uint32_t fmt) { g_wire_format = (int)fmt; }

// Every other reader of the two planes is row-major. Against a colgroup-major slab they do not
// fault and do not read out of bounds — both layouts are the same size and every address stays
// inside it — they just return wrong numbers, quietly, in a model whose output is plausible either
// way. So they abort instead. If one of these fires it is a live path that still needs converting,
// and the message says which.
static inline void aff_tr_guard(const char* who) {
  if (!expert_planes_are_colgroup_major()) return;
  aff::ui::fatal("aff: %s reads the expert planes ROW-MAJOR, but the slab is colgroup-major. That "
               "combination is silently wrong, not merely slow.\n", who);
  std::abort();
}

namespace {
struct ExpertPlaneGeom {
  uint32_t cg;               // data bytes per colgroup (kEK columns)
  uint32_t fg;               // scale/field bytes per colgroup
  uint32_t cbr;              // row-major data bytes per row
  uint32_t fbr;              // row-major scale/field bytes per row
  uint32_t rscale_row_bytes; // per-row scale bytes (0 for MXFP4, 2 for Q2)
};

inline ExpertPlaneGeom expert_plane_geom(uint64_t cols, uint32_t quant) {
  if (quant == (uint32_t)AFF_MXFP4) {
    return {
        kEK / 2u,
        kEK / 32u,
        (uint32_t)(cols / 2u),
        (uint32_t)(cols / 32u),
        0u,
    };
  }
  return {
      kEK / 16u * 5u,
      kEK / 16u * 6u / 8u,
      (uint32_t)(cols / 2u * 5u / 8u),
      (uint32_t)(cols / 16u * 6u / 8u),
      2u,
  };
}

// Plane byte counts. Layout-independent — the colgroup permutation moves bytes, never counts.
inline size_t plane_codes(uint64_t rows, uint64_t cols, uint32_t quant) {
  return (size_t)rows * expert_plane_geom(cols, quant).cbr;
}
inline size_t plane_fields(uint64_t rows, uint64_t cols, uint32_t quant) {
  return (size_t)rows * expert_plane_geom(cols, quant).fbr;
}
inline uint32_t align256(size_t v) { return (uint32_t)((v + 255) & ~(size_t)255); }
} // namespace

namespace {
void colgroup_transpose_plane_host(const uint8_t* src_codes, const uint8_t* src_fields,
                                  uint8_t* dst_codes, uint8_t* dst_fields,
                                  uint32_t rows, uint32_t cols, uint32_t quant) {
  // A column group is kEK=64 columns: 20 code + 3 field bytes for Q2, 32 data + 2 scale bytes for MXFP4.
  const ExpertPlaneGeom pg = expert_plane_geom(cols, quant);
  const uint32_t ng = cols / kEK;
  // Both planes in one pass over the groups, so their strided reads stay hot together rather than
  // sweeping the same rows twice.
  for (uint32_t g = 0; g < ng; ++g)
    for (uint32_t r = 0; r < rows; ++r) {
      std::memcpy(dst_codes + ((size_t)g * rows + r) * pg.cg,
                  src_codes + (size_t)r * pg.cbr + (size_t)g * pg.cg, pg.cg);
      const uint8_t* const sf = src_fields + (size_t)r * pg.fbr + (size_t)g * pg.fg;
      if (quant == (uint32_t)AFF_MXFP4) {
        for (uint32_t i = 0; i < pg.fg; ++i) {
          const uint8_t e = sf[i];
          if (e < 106u || e > 132u) g_mxfp4_oor_seen.store(true, std::memory_order_relaxed);
        }
      }
      std::memcpy(dst_fields + ((size_t)g * rows + r) * pg.fg, sf, pg.fg);
    }
}

// Repack 4 consecutive MXFP4 nibble-packed bytes b0..b3 (nibbles n0..n7) so each output byte
// pairs (low=n_k, high=n_{k+4}), allowing 2-op v_perm_b32 unpack on device.
inline uint32_t mxfp4_deinterleave_u32(const uint8_t* p) {
  const uint32_t b0 = p[0];
  const uint32_t b1 = p[1];
  const uint32_t b2 = p[2];
  const uint32_t b3 = p[3];
  const uint32_t d0 = (b0 & 0x0Fu) | ((b2 & 0x0Fu) << 4);
  const uint32_t d1 = ((b0 >> 4) & 0x0Fu) | (b2 & 0xF0u);
  const uint32_t d2 = (b1 & 0x0Fu) | ((b3 & 0x0Fu) << 4);
  const uint32_t d3 = ((b1 >> 4) & 0x0Fu) | (b3 & 0xF0u);
  return d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
}

void mxfp4_preshuffle_plane_host(const uint8_t* src_data, const uint8_t* src_scales,
                                 uint8_t* dst_data, uint8_t* dst_scales,
                                 uint32_t rows, uint32_t cols) {
  const uint32_t ng = cols / kEK;
  const uint32_t rt_cnt = rows / 16u;
  const size_t cbr = cols / 2u;
  const size_t fbr = cols / 32u;
  const bool deint = expert_mxfp4_deinterleave_enabled();
  for (uint32_t g = 0; g < ng; ++g) {
    for (uint32_t rt = 0; rt < rt_cnt; ++rt) {
      for (uint32_t h32 = 0; h32 < 2u; ++h32) {
        const size_t blk = ((size_t)g * rt_cnt + rt) * 2u + h32;
        uint8_t* const out_d = dst_data + blk * 256u;
        uint8_t* const out_s = dst_scales + blk * 16u;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
          const uint32_t m_lane = lane & 15u;
          const uint32_t h = lane >> 4;
          const uint32_t r = rt * 16u + m_lane;
          const uint8_t* const sp =
              src_data + (size_t)r * cbr + (size_t)g * 32u + (size_t)h32 * 16u;
          const uint8_t* const p0 = sp + (size_t)h * 4u;
          const uint8_t* const p1 = sp + 8u + (size_t)h * 4u;
          if (deint) {
            const uint32_t d0 = mxfp4_deinterleave_u32(p0);
            const uint32_t d1 = mxfp4_deinterleave_u32(p1);
            std::memcpy(out_d + (size_t)lane * 8u, &d0, 4u);
            std::memcpy(out_d + (size_t)lane * 8u + 4u, &d1, 4u);
          } else {
            std::memcpy(out_d + (size_t)lane * 8u, p0, 4u);
            std::memcpy(out_d + (size_t)lane * 8u + 4u, p1, 4u);
          }
          if (h == 0u) {
            const uint8_t e = src_scales[(size_t)r * fbr + (size_t)g * 2u + h32];
            if (e < 106u || e > 132u) g_mxfp4_oor_seen.store(true, std::memory_order_relaxed);
            out_s[m_lane] = e;
          }
        }
      }
    }
  }
}

inline void q2_pack_lane_words(const uint8_t* crow_g, uint32_t h,
                               uint32_t& out_w0_lo, uint32_t& out_w1_lo, uint16_t& out_hi) {
  auto read_q = [&](uint32_t b, uint32_t idx_in_b) -> uint64_t {
    const uint8_t* const bp = crow_g + (size_t)b * 5u;
    uint64_t win = 0ull;
    for (uint32_t k = 0u; k < 5u; ++k) win |= (uint64_t)bp[k] << (8u * k);
    return (win >> (10u * idx_in_b)) & 1023ull;
  };
  const uint32_t q0 = 2u * h, q1 = q0 + 1u;
  const uint64_t w0 = read_q(0u, q0) | (read_q(0u, q1) << 10) |
                      (read_q(1u, q0) << 20) | (read_q(1u, q1) << 30);
  const uint64_t w1 = read_q(2u, q0) | (read_q(2u, q1) << 10) |
                      (read_q(3u, q0) << 20) | (read_q(3u, q1) << 30);
  out_w0_lo = (uint32_t)(w0 & 0xffffffffull);
  out_w1_lo = (uint32_t)(w1 & 0xffffffffull);
  out_hi = (uint16_t)(((w0 >> 32) & 0xffull) | (((w1 >> 32) & 0xffull) << 8));
}

void q2_preshuffle_plane_host(const uint8_t* src_codes, const uint8_t* src_fields,
                              uint8_t* dst_codes, uint8_t* dst_fields,
                              uint32_t rows, uint32_t cols) {
  const uint32_t ng = cols / kEK;
  const uint32_t rt_cnt = rows / 16u;
  const size_t cbr = (size_t)(cols / 2u * 5u / 8u);
  const size_t fbr = (size_t)(cols / 16u * 6u / 8u);
  for (uint32_t g = 0u; g < ng; ++g) {
    for (uint32_t rt = 0u; rt < rt_cnt; ++rt) {
      const size_t blk = (size_t)g * rt_cnt + rt;
      uint8_t* const out_c = dst_codes + blk * 320u;
      uint8_t* const out_f = dst_fields + blk * 48u;
      for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t m_lane = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t r = rt * 16u + m_lane;
        const uint8_t* const sc = src_codes + (size_t)r * cbr + (size_t)g * 20u;
        uint32_t w0_lo = 0u, w1_lo = 0u;
        uint16_t hi16 = 0u;
        q2_pack_lane_words(sc, h, w0_lo, w1_lo, hi16);
        std::memcpy(out_c + (size_t)lane * 8u + 0u, &w0_lo, 4u);
        std::memcpy(out_c + (size_t)lane * 8u + 4u, &w1_lo, 4u);
        std::memcpy(out_c + 256u + (size_t)lane * 2u, &hi16, 2u);
        if (h == 0u) {
          const uint8_t* const sf = src_fields + (size_t)r * fbr + (size_t)g * 3u;
          const uint32_t fb =
              (uint32_t)sf[0] | ((uint32_t)sf[1] << 8) | ((uint32_t)sf[2] << 16);
          const uint16_t fl = (uint16_t)(fb & 0xffffu);
          const uint8_t fh = (uint8_t)((fb >> 16) & 0xffu);
          std::memcpy(out_f + (size_t)m_lane * 2u, &fl, 2u);
          out_f[32u + m_lane] = fh;
        }
      }
    }
  }
}
} // namespace

void expert_transpose_plane_host(const uint8_t* src_codes, const uint8_t* src_fields,
                                 uint8_t* dst_codes, uint8_t* dst_fields,
                                 uint32_t rows, uint32_t cols, uint32_t quant) {
  if (expert_mxfp4_plane_preshuffled(rows, cols, quant, 1u)) {
    mxfp4_preshuffle_plane_host(src_codes, src_fields, dst_codes, dst_fields, rows, cols);
    return;
  }
  if (quant == (uint32_t)AFF_Q2P875_Q4 && expert_planes_are_colgroup_major() &&
      expert_q2_preshuffle_enabled() &&
      expert_q2_plane_preshuffled(rows, cols, quant, 1u, 1u)) {
    q2_preshuffle_plane_host(src_codes, src_fields, dst_codes, dst_fields, rows, cols);
    return;
  }
  colgroup_transpose_plane_host(src_codes, src_fields, dst_codes, dst_fields, rows, cols, quant);
}

bool expert_shard_layout(const AffLayerDesc& L, uint32_t parts, ExpertShardLayout* out) {
  if (!out || parts < 1) return false;
  const AffMatrixDesc* ms[3] = {&L.gate, &L.up, &L.down};
  ExpertShardLayout S{};
  uint32_t off = 0;
  for (int i = 0; i < 3; ++i) {
    const uint64_t rows = ms[i]->rows, cols = ms[i]->cols;
    const uint32_t q = ms[i]->quant;
    // gate and up shard by rows; down (i == 2) shards by columns.
    const uint64_t rs = (i == 2) ? rows : rows / parts;
    const uint64_t cs = (i == 2) ? cols / parts : cols;
    if (i == 2) {
      if (cols % ((uint64_t)kEK * parts)) return false;    // whole column GROUPS only
      // The shard's own width only has to be whole column groups: the colgroup-major kernels stage
      // kEK columns an iteration and address the plane by group, so kEK is the unit. The old rule
      // here was 512, which V4's 2048-wide intermediate met by accident and V4.1's 2304 does not
      // (1152 at two ranks) -- it cost the whole TP=2 path on V4.1 for no kernel reason. The 2048
      // rule in the TILE path is a different kernel, which the engine declines while its planes are
      // colgroup-major. AFF_SLAB_VERIFY checks every shard against the container's row-major bytes
      // on load, which is what makes relaxing this testable rather than hopeful.
      if (cs % kEK) return false;
    } else {
      if (rows % parts) return false;
      if (cols % kEK) return false;
    }
    const ExpertPlaneGeom pg = expert_plane_geom(cs, q);
    S.rows[i] = (uint32_t)rs;
    S.cols[i] = (uint32_t)cs;
    S.quant[i] = q;
    S.data_off[i] = off;   off = align256(off + plane_codes(rs, cs, q));
    S.scale_off[i] = off;  off = align256(off + plane_fields(rs, cs, q));
    if (pg.rscale_row_bytes) {
      S.rscale_off[i] = off;
      off = align256(off + (size_t)rs * pg.rscale_row_bytes);
    } else {
      S.rscale_off[i] = 0u;
    }
  }
  S.stride = off;
  *out = S;
  return true;
}

void expert_shard_host(const uint8_t* whole, const AffLayerDesc& L, const ExpertShardLayout& S,
                       uint32_t parts, uint32_t part, uint8_t* dst) {
  const AffMatrixDesc* ms[3] = {&L.gate, &L.up, &L.down};
  for (int i = 0; i < 3; ++i) {
    const uint32_t rows = (uint32_t)ms[i]->rows, cols = (uint32_t)ms[i]->cols;
    const ExpertPlaneGeom pg = expert_plane_geom(cols, ms[i]->quant);
    const uint32_t ng = cols / kEK;
    const uint32_t rs = S.rows[i];
    const uint8_t* src_c = whole + ms[i]->data_off;
    const uint8_t* src_f = whole + ms[i]->scale_off;
    const uint8_t* src_r = whole + ms[i]->rscale_off;
    if (i == 2) {
      // Column shard: a contiguous run of groups in BOTH planes, and every row scale.
      const uint32_t gs = ng / parts, g0 = part * gs;
      std::memcpy(dst + S.data_off[i], src_c + (size_t)g0 * rows * pg.cg, (size_t)gs * rows * pg.cg);
      std::memcpy(dst + S.scale_off[i], src_f + (size_t)g0 * rows * pg.fg, (size_t)gs * rows * pg.fg);
      if (pg.rscale_row_bytes) {
        std::memcpy(dst + S.rscale_off[i], src_r, (size_t)rows * pg.rscale_row_bytes);
      }
    } else {
      // Row shard: one span per group, since rows are the INNER index of a colgroup plane.
      const uint32_t r0 = part * rs;
      for (uint32_t g = 0; g < ng; ++g) {
        std::memcpy(dst + S.data_off[i] + (size_t)g * rs * pg.cg,
                    src_c + ((size_t)g * rows + r0) * pg.cg, (size_t)rs * pg.cg);
        std::memcpy(dst + S.scale_off[i] + (size_t)g * rs * pg.fg,
                    src_f + ((size_t)g * rows + r0) * pg.fg, (size_t)rs * pg.fg);
      }
      if (pg.rscale_row_bytes) {
        std::memcpy(dst + S.rscale_off[i], src_r + (size_t)r0 * pg.rscale_row_bytes,
                    (size_t)rs * pg.rscale_row_bytes);
      }
    }
  }
}

size_t expert_shard_check_host(const uint8_t* raw, const AffLayerDesc& L,
                               const ExpertShardLayout& S, uint32_t parts, uint32_t part,
                               const uint8_t* shard) {
  const AffMatrixDesc* ms[3] = {&L.gate, &L.up, &L.down};
  size_t bad = 0;
  for (int i = 0; i < 3; ++i) {
    const uint32_t cols = (uint32_t)ms[i]->cols;
    const ExpertPlaneGeom pg = expert_plane_geom(cols, ms[i]->quant);
    const uint32_t rs = S.rows[i], ngs = S.cols[i] / kEK;
    // Where this shard's (group, row) sits in the ORIGINAL logical matrix.
    const uint32_t row0 = (i == 2) ? 0 : part * rs;
    const uint32_t grp0 = (i == 2) ? part * ngs : 0;
    if (expert_mxfp4_plane_preshuffled(rs, S.cols[i], ms[i]->quant, 1u)) {
      const uint32_t rt_cnt = rs / 16u;
      const bool deint = expert_mxfp4_deinterleave_enabled();
      for (uint32_t g = 0; g < ngs; ++g) {
        const uint32_t g_orig = grp0 + g;
        for (uint32_t rt = 0; rt < rt_cnt; ++rt) {
          for (uint32_t h32 = 0; h32 < 2u; ++h32) {
            const size_t blk = ((size_t)g * rt_cnt + rt) * 2u + h32;
            const uint8_t* const ac_blk = shard + S.data_off[i] + blk * 256u;
            const uint8_t* const af_blk = shard + S.scale_off[i] + blk * 16u;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
              const uint32_t m_lane = lane & 15u;
              const uint32_t h = lane >> 4;
              const uint32_t r_orig = row0 + rt * 16u + m_lane;
              const uint8_t* const ec = raw + ms[i]->data_off + (size_t)r_orig * pg.cbr +
                                        (size_t)g_orig * 32u + (size_t)h32 * 16u;
              const uint8_t* const p0 = ec + (size_t)h * 4u;
              const uint8_t* const p1 = ec + 8u + (size_t)h * 4u;
              if (deint) {
                const uint32_t d0 = mxfp4_deinterleave_u32(p0);
                const uint32_t d1 = mxfp4_deinterleave_u32(p1);
                if (std::memcmp(&d0, ac_blk + (size_t)lane * 8u, 4u)) ++bad;
                if (std::memcmp(&d1, ac_blk + (size_t)lane * 8u + 4u, 4u)) ++bad;
              } else {
                if (std::memcmp(p0, ac_blk + (size_t)lane * 8u, 4u)) ++bad;
                if (std::memcmp(p1, ac_blk + (size_t)lane * 8u + 4u, 4u)) ++bad;
              }
              if (h == 0u) {
                const uint8_t* const ef = raw + ms[i]->scale_off + (size_t)r_orig * pg.fbr +
                                          (size_t)g_orig * 2u + h32;
                if (*ef != af_blk[m_lane]) ++bad;
              }
            }
          }
        }
      }
    } else if (ms[i]->quant == (uint32_t)AFF_Q2P875_Q4 &&
               expert_planes_are_colgroup_major() && expert_q2_preshuffle_enabled() &&
               expert_q2_plane_preshuffled(rs, S.cols[i], ms[i]->quant, 1u, 1u)) {
      const uint32_t rt_cnt = rs / 16u;
      for (uint32_t g = 0u; g < ngs; ++g) {
        const uint32_t g_orig = grp0 + g;
        for (uint32_t rt = 0u; rt < rt_cnt; ++rt) {
          const size_t blk = (size_t)g * rt_cnt + rt;
          const uint8_t* const ac_blk = shard + S.data_off[i] + blk * 320u;
          const uint8_t* const af_blk = shard + S.scale_off[i] + blk * 48u;
          for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t m_lane = lane & 15u;
            const uint32_t h = lane >> 4;
            const uint32_t r_orig = row0 + rt * 16u + m_lane;
            const uint8_t* const ec = raw + ms[i]->data_off + (size_t)r_orig * pg.cbr +
                                      (size_t)g_orig * 20u;
            uint32_t w0_lo = 0u, w1_lo = 0u;
            uint16_t exp_hi = 0u;
            q2_pack_lane_words(ec, h, w0_lo, w1_lo, exp_hi);
            uint8_t exp_c8[8];
            std::memcpy(exp_c8 + 0, &w0_lo, 4u);
            std::memcpy(exp_c8 + 4, &w1_lo, 4u);
            if (std::memcmp(exp_c8, ac_blk + (size_t)lane * 8u, 8u)) ++bad;
            uint16_t got_hi = 0u;
            std::memcpy(&got_hi, ac_blk + 256u + (size_t)lane * 2u, 2u);
            if (exp_hi != got_hi) ++bad;
            if (h == 0u) {
              const uint8_t* const ef = raw + ms[i]->scale_off + (size_t)r_orig * pg.fbr +
                                        (size_t)g_orig * 3u;
              const uint32_t fb =
                  (uint32_t)ef[0] | ((uint32_t)ef[1] << 8) | ((uint32_t)ef[2] << 16);
              const uint16_t exp_fl = (uint16_t)(fb & 0xffffu);
              const uint8_t exp_fh = (uint8_t)((fb >> 16) & 0xffu);
              uint16_t got_fl = 0u;
              std::memcpy(&got_fl, af_blk + (size_t)m_lane * 2u, 2u);
              if (exp_fl != got_fl) ++bad;
              if (exp_fh != af_blk[32u + m_lane]) ++bad;
            }
          }
        }
      }
    } else {
      for (uint32_t g = 0; g < ngs; ++g)
        for (uint32_t r = 0; r < rs; ++r) {
          const uint8_t* ec = raw + ms[i]->data_off + (size_t)(row0 + r) * pg.cbr + (size_t)(grp0 + g) * pg.cg;
          const uint8_t* ef = raw + ms[i]->scale_off + (size_t)(row0 + r) * pg.fbr + (size_t)(grp0 + g) * pg.fg;
          const uint8_t* ac = shard + S.data_off[i] + ((size_t)g * rs + r) * pg.cg;
          const uint8_t* af = shard + S.scale_off[i] + ((size_t)g * rs + r) * pg.fg;
          if (std::memcmp(ec, ac, pg.cg)) ++bad;
          if (std::memcmp(ef, af, pg.fg)) ++bad;
        }
    }
    if (pg.rscale_row_bytes &&
        std::memcmp(raw + ms[i]->rscale_off + (size_t)row0 * pg.rscale_row_bytes,
                    shard + S.rscale_off[i], (size_t)rs * pg.rscale_row_bytes))
      ++bad;
  }
  return bad;
}

void expert_transpose_planes_host(uint8_t* buf, const AffLayerDesc& L,
                                  std::vector<uint8_t>& scratch, uint32_t tp_parts) {
  if (!tp_parts) tp_parts = 1u;
  const AffMatrixDesc* ms[3] = {&L.gate, &L.up, &L.down};
  for (int i = 0; i < 3; ++i) {
    const AffMatrixDesc* d = ms[i];
    const uint32_t rows = (uint32_t)d->rows, cols = (uint32_t)d->cols;
    const uint32_t row_parts = (i < 2) ? tp_parts : 1u;
    const uint32_t col_parts = (i == 2) ? tp_parts : 1u;
    const size_t cbytes = plane_codes(rows, cols, d->quant);
    const size_t fbytes = plane_fields(rows, cols, d->quant);
    scratch.resize(cbytes + fbytes);
    if (expert_mxfp4_plane_preshuffled(rows, cols, d->quant, row_parts)) {
      mxfp4_preshuffle_plane_host(buf + d->data_off, buf + d->scale_off, scratch.data(),
                                  scratch.data() + cbytes, rows, cols);
    } else if (d->quant == (uint32_t)AFF_Q2P875_Q4 && expert_planes_are_colgroup_major() &&
               expert_q2_preshuffle_enabled() &&
               expert_q2_plane_preshuffled(rows, cols, d->quant, row_parts, col_parts)) {
      q2_preshuffle_plane_host(buf + d->data_off, buf + d->scale_off, scratch.data(),
                               scratch.data() + cbytes, rows, cols);
    } else {
      colgroup_transpose_plane_host(buf + d->data_off, buf + d->scale_off, scratch.data(),
                                    scratch.data() + cbytes, rows, cols, d->quant);
    }
    std::memcpy(buf + d->data_off, scratch.data(), cbytes);
    std::memcpy(buf + d->scale_off, scratch.data() + cbytes, fbytes);
  }
}

static int g_recon_tiles = -1;

void expert_set_recon_tiles(uint32_t max_tiles) { g_recon_tiles = (int)max_tiles; }

uint32_t expert_recon_tiles() {
  if (g_recon_tiles >= 0) return (uint32_t)g_recon_tiles;
  return AFF_CACHED_ENV_U32(moe_recon_tiles, []() -> uint32_t {
    const char* s = std::getenv("AFF_MOE_RECON_TILES");
    return (s && *s) ? (uint32_t)std::max(0, std::atoi(s)) : 0u;
  }());
}

inline bool expert_decode_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(expert_decode_v2, [] {
    const char* s = std::getenv("AFF_EXPERT_DECODE_V2");
    return s && *s && !(s[0] == '0' && s[1] == '\0');
  }());
}

inline bool pooled_mall_multi_enabled() {
  return AFF_CACHED_ENV_BOOL(pooled_mall_multi, [] {
    const char* s = std::getenv("AFF_POOLED_MALL_MULTI");
    return !s || !*s || !(s[0] == '0' && s[1] == '\0');
  }());
}

namespace {
struct SplitKScratchSlot {
  int dev = -1;
  hipStream_t stream = nullptr;
  float* buf = nullptr;
  size_t cap_floats = 0;
};
constexpr size_t kMaxSplitKSlots = 32;
constexpr size_t kMaxSplitKScratchBytes = 64ull << 20;  // 64 MiB safety cap per (dev, stream)
std::mutex g_splitk_mu;
SplitKScratchSlot g_splitk_slots[kMaxSplitKSlots];

float* acquire_splitk_scratch(void* stream_v, size_t need_floats) {
  const size_t need_bytes = need_floats * sizeof(float);
  if (need_floats == 0u || need_bytes > kMaxSplitKScratchBytes) return nullptr;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  const hipStream_t st = (hipStream_t)stream_v;
  hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
  const hipError_t cap_err = hipStreamIsCapturing(st, &cs);
  if (cap_err != hipSuccess) (void)hipGetLastError();
  const bool capturing = (cap_err == hipSuccess && cs != hipStreamCaptureStatusNone);
  std::lock_guard<std::mutex> lk(g_splitk_mu);
  SplitKScratchSlot* slot = nullptr;
  for (size_t i = 0; i < kMaxSplitKSlots; ++i) {
    if (g_splitk_slots[i].dev == dev && g_splitk_slots[i].stream == st) {
      slot = &g_splitk_slots[i];
      break;
    }
  }
  if (!slot) {
    for (size_t i = 0; i < kMaxSplitKSlots; ++i) {
      if (g_splitk_slots[i].dev < 0) {
        slot = &g_splitk_slots[i];
        slot->dev = dev;
        slot->stream = st;
        break;
      }
    }
  }
  if (!slot) return nullptr;
  // Once allocated, NEVER hipFree slot->buf: a captured decode HIP graph may have baked the raw
  // device pointer into an earlier node, and freeing on growth causes HSA_STATUS_ERROR_MEMORY_FAULT
  // on subsequent graph replays. If a later call needs more than cap_floats, fall back to SK=1.
  if (slot->buf) {
    return (slot->cap_floats >= need_floats) ? slot->buf : nullptr;
  }
  if (capturing) return nullptr;
  constexpr size_t kMinSplitKAllocBytes = 32ull << 20;  // covers up to 48 tiles x 16 tok x 1152 rows
  size_t alloc_bytes =
      std::min(kMaxSplitKScratchBytes, std::max(need_bytes, kMinSplitKAllocBytes));
  float* p = nullptr;
  hipError_t err = ::hipMalloc((void**)&p, alloc_bytes);
  if ((err != hipSuccess || !p) && alloc_bytes > need_bytes) {
    (void)hipGetLastError();
    p = nullptr;
    alloc_bytes = need_bytes;
    err = ::hipMalloc((void**)&p, alloc_bytes);
  }
  if (err != hipSuccess || !p) {
    (void)hipGetLastError();
    return nullptr;
  }
  slot->buf = p;
  slot->cap_floats = alloc_bytes / sizeof(float);
  return p;
}
}  // namespace

static void expert_gemm_mxfp4_wmma_hip(const ExpertTile* tiles, uint32_t n_tiles, uint32_t max_nt,
                                       const uint8_t* x8, const float* xs, uint32_t rows,
                                       uint32_t cols, float wscale, void* stream, bool y_bf16,
                                       bool allow_recon, const ExpertTile* tiles2,
                                       bool y_slot_major) {
  const uint32_t ntiles = (max_nt + 15) / 16;
  const bool recon_devplan = AFF_CACHED_ENV_BOOL(moe_recon_devplan, [] {
    const char* s = std::getenv("AFF_MOE_RECON_DEVPLAN");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
  const uint32_t rcap = (allow_recon || recon_devplan) ? expert_recon_tiles() : 0u;
  const uint32_t step = (ntiles > 1u && rcap > 0u && rcap < n_tiles) ? rcap : n_tiles;
  const bool tr = expert_planes_are_colgroup_major();
  const bool ps = tr && expert_mxfp4_plane_preshuffled(rows, cols, (uint32_t)AFF_MXFP4, 1u);
  const bool buf_v2 = expert_buf_v2_enabled() && ((uint64_t)rows * cols <= 0xffffff00ull);
  const uint32_t allow_cache_pooled = pooled_mall_multi_enabled() ? 1u : 0u;
  const bool ps_direct_b = expert_mxfp4_ps_direct_b_enabled();
  const bool ps_deint = expert_mxfp4_deinterleave_enabled();
  const bool ps_v2 = expert_mxfp4_ps_v2_enabled();
  const bool prefill_v2 = expert_mxfp4_prefill_v2_enabled();
  const bool bf8_fold = mxfp4_bf8_scale_fold_enabled() &&
                        !g_mxfp4_oor_seen.load(std::memory_order_relaxed) &&
                        ps_v2 && ps_deint && ((cols & 31u) == 0u);
  const bool lowm_splitk = moe_lowm_splitk_enabled();
  const bool gu_z_outer = moe_gu_z_outer_enabled();
  for (uint32_t t0 = 0; t0 < n_tiles; t0 += step) {
    const uint32_t chunk_tiles = std::min<uint32_t>(step, n_tiles - t0);
    const ExpertTile* cur_tiles = tiles + t0;
    const ExpertTile* cur_tiles2 = tiles2 ? (tiles2 + t0) : nullptr;
    const bool use_z_outer = gu_z_outer && (cur_tiles2 != nullptr);
    const uint32_t gy = use_z_outer ? 2u : chunk_tiles;
    const uint32_t gz = use_z_outer ? chunk_tiles : (cur_tiles2 ? 2u : 1u);
    const uint32_t z_outer_arg =
        (use_z_outer ? kExpertGemmZOuterFlag : 0u) |
        (y_slot_major ? kExpertGemmSlotMajorFlag : 0u);
    if (ps) {
      // Track 610B B4: Split-K=4 on low-tile Gate/Up decode (n_tiles <= 48, cols >= 2560).
      if (ntiles <= 1u && !ps_direct_b && lowm_splitk && chunk_tiles <= 48u &&
          cols >= 2560u && (cols & 127u) == 0u) {
        const uint32_t stride_t = std::max<uint32_t>(1u, std::min<uint32_t>(16u, max_nt));
        const uint32_t n_mats = cur_tiles2 ? 2u : 1u;
        const size_t need_floats = (size_t)n_mats * chunk_tiles * 4u * stride_t * rows;
        if (float* partial = acquire_splitk_scratch(stream, need_floats)) {
          const dim3 sk_grid((rows + kEWaves * 16u - 1u) / (kEWaves * 16u), chunk_tiles,
                             4u * n_mats);
#define AFF_MXPS_SK3(V2V, DIV, PSV2)                                                               \
  do {                                                                                             \
    if constexpr ((PSV2) && (DIV)) {                                                               \
      if (bf8_fold) {                                                                              \
        hipLaunchKernelGGL((expert_gemm_mxfp4_ps_splitk_wmma_kernel<V2V, DIV, PSV2, true>),        \
                           sk_grid, dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs,    \
                           rows, cols, cur_tiles2, allow_cache_pooled, partial, stride_t);         \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gemm_mxfp4_ps_splitk_wmma_kernel<V2V, DIV, PSV2, false>),       \
                           sk_grid, dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs,    \
                           rows, cols, cur_tiles2, allow_cache_pooled, partial, stride_t);         \
      }                                                                                            \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gemm_mxfp4_ps_splitk_wmma_kernel<V2V, DIV, PSV2, false>),         \
                         sk_grid, dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs,      \
                         rows, cols, cur_tiles2, allow_cache_pooled, partial, stride_t);           \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_MXPS_SK2(V2V, DIV)                                                                     \
  do {                                                                                             \
    if (ps_v2) AFF_MXPS_SK3(V2V, DIV, true);                                                       \
    else       AFF_MXPS_SK3(V2V, DIV, false);                                                      \
  } while (0)
#define AFF_MXPS_SK1(V2V)                                                                          \
  do {                                                                                             \
    if (ps_deint) AFF_MXPS_SK2(V2V, true);                                                         \
    else          AFF_MXPS_SK2(V2V, false);                                                        \
  } while (0)
          if (buf_v2) AFF_MXPS_SK1(true);
          else        AFF_MXPS_SK1(false);
#undef AFF_MXPS_SK1
#undef AFF_MXPS_SK2
#undef AFF_MXPS_SK3
          hipLaunchKernelGGL((expert_splitk_reduce_epilogue_kernel<false>),
                             dim3((rows + 127u) / 128u, chunk_tiles, n_mats), dim3(128u), 0,
                             (hipStream_t)stream, partial, cur_tiles, cur_tiles2, wscale, rows,
                             stride_t, y_bf16 ? 1 : 0, y_slot_major);
          AFF_HIP_CHECK(hipGetLastError());
          continue;
        }
      }
#define AFF_MXPS3(NTV, MTV, V2V, DIV, PSV2)                                                        \
  do {                                                                                             \
    if constexpr ((NTV) == 1u) {                                                                   \
      if (ps_direct_b) {                                                                           \
        if constexpr ((PSV2) && (DIV)) {                                                           \
          if (bf8_fold) {                                                                          \
            hipLaunchKernelGGL(                                                                    \
                (expert_gemm_mxfp4_ps_direct_b_wmma_kernel<MTV, V2V, DIV, PSV2, true>),            \
                dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),              \
                dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,    \
                y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                      \
          } else {                                                                                 \
            hipLaunchKernelGGL(                                                                    \
                (expert_gemm_mxfp4_ps_direct_b_wmma_kernel<MTV, V2V, DIV, PSV2, false>),           \
                dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),              \
                dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,    \
                y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                      \
          }                                                                                        \
        } else {                                                                                   \
          hipLaunchKernelGGL(                                                                      \
              (expert_gemm_mxfp4_ps_direct_b_wmma_kernel<MTV, V2V, DIV, PSV2, false>),             \
              dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),                \
              dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,      \
              y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                        \
        }                                                                                          \
      } else if constexpr (PSV2) {                                                                 \
        if constexpr (DIV) {                                                                       \
          if (bf8_fold) {                                                                          \
            if (lowm_splitk) {                                                                     \
              hipLaunchKernelGGL(                                                                  \
                  (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, true, false, true>), \
                  dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),            \
                  dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,  \
                  y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                    \
            } else {                                                                               \
              hipLaunchKernelGGL(                                                                  \
                  (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false, false, true>),\
                  dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),            \
                  dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,  \
                  y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                    \
            }                                                                                      \
          } else if (lowm_splitk) {                                                                \
            hipLaunchKernelGGL(                                                                    \
                (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, true>),                \
                dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),              \
                dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,    \
                y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                      \
          } else {                                                                                 \
            hipLaunchKernelGGL(                                                                    \
                (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false>),               \
                dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),              \
                dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,    \
                y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                      \
          }                                                                                        \
        } else if (lowm_splitk) {                                                                  \
          hipLaunchKernelGGL((expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, true>),   \
                             dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz), \
                             dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale,   \
                             rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled,           \
                             z_outer_arg);                                                         \
        } else {                                                                                   \
          hipLaunchKernelGGL((expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false>),  \
                             dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz), \
                             dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale,   \
                             rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled,           \
                             z_outer_arg);                                                         \
        }                                                                                          \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false>),    \
                           dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),   \
                           dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale,     \
                           rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled,             \
                           z_outer_arg);                                                           \
      }                                                                                            \
    } else {                                                                                       \
      if constexpr (PSV2 && DIV) {                                                                 \
        if (bf8_fold) {                                                                            \
          if (prefill_v2) {                                                                        \
            hipLaunchKernelGGL(                                                                    \
                (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false, true, true>),   \
                dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),              \
                dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,    \
                y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                      \
          } else {                                                                                 \
            hipLaunchKernelGGL(                                                                    \
                (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false, false, true>),  \
                dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),              \
                dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,    \
                y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                      \
          }                                                                                        \
        } else if (prefill_v2) {                                                                   \
          hipLaunchKernelGGL(                                                                      \
              (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false, true>),           \
              dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),                \
              dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,      \
              y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                        \
        } else {                                                                                   \
          hipLaunchKernelGGL(                                                                      \
              (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false, false>),          \
              dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),                \
              dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,      \
              y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                        \
        }                                                                                          \
      } else {                                                                                     \
        hipLaunchKernelGGL(                                                                        \
            (expert_gemm_mxfp4_ps_wmma_kernel<NTV, MTV, V2V, DIV, PSV2, false, false>),            \
            dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),                  \
            dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows, cols,        \
            y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);                          \
      }                                                                                            \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_MXPS2(NTV, MTV, V2V, DIV)                                                              \
  do {                                                                                             \
    if (ps_v2) AFF_MXPS3(NTV, MTV, V2V, DIV, true);                                                \
    else       AFF_MXPS3(NTV, MTV, V2V, DIV, false);                                               \
  } while (0)
#define AFF_MXPS1(NTV, MTV, V2V)                                                                   \
  do {                                                                                             \
    if (ps_deint) AFF_MXPS2(NTV, MTV, V2V, true);                                                  \
    else          AFF_MXPS2(NTV, MTV, V2V, false);                                                 \
  } while (0)
#define AFF_MXPS(NTV, MTV)                                                                         \
  do {                                                                                             \
    if (buf_v2) AFF_MXPS1(NTV, MTV, true);                                                         \
    else        AFF_MXPS1(NTV, MTV, false);                                                        \
  } while (0)
      if (ntiles <= 1) AFF_MXPS(1, 1);
      else if (ntiles <= 2) AFF_MXPS(2, 2);
      else if (ntiles <= 4) AFF_MXPS(4, 2);
      else AFF_MXPS(8, 1);
#undef AFF_MXPS
#undef AFF_MXPS1
#undef AFF_MXPS2
#undef AFF_MXPS3
      continue;
    }
#define AFF_MX1(NTV, MTV, TRV, V2V)                                                               \
  do {                                                                                             \
    hipLaunchKernelGGL((expert_gemm_mxfp4_wmma_kernel<NTV, MTV, TRV, V2V>),                        \
                       dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),       \
                       dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, wscale, rows,   \
                       cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg);         \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_MX2(NTV, MTV, TRV)                                                                    \
  do {                                                                                             \
    if constexpr ((MTV) == 2 || (TRV)) {                                                           \
      if (buf_v2) AFF_MX1(NTV, MTV, TRV, true);                                                    \
      else        AFF_MX1(NTV, MTV, TRV, false);                                                   \
    } else {                                                                                       \
      AFF_MX1(NTV, MTV, TRV, false);                                                               \
    }                                                                                              \
  } while (0)
#define AFF_MX(NTV, MTV)                                                                          \
  do {                                                                                             \
    if (tr) AFF_MX2(NTV, MTV, true); else AFF_MX2(NTV, MTV, false);                                \
  } while (0)
    if (ntiles <= 1) AFF_MX(1, 1);
    else if (ntiles <= 2) AFF_MX(2, 2);
    else if (ntiles <= 4) AFF_MX(4, 2);
    else AFF_MX(8, 1);
#undef AFF_MX
#undef AFF_MX2
#undef AFF_MX1
  }
}

static void expert_gemm_q2_ps_wmma_hip(const ExpertTile* tiles, uint32_t n_tiles, uint32_t max_nt,
                                       const uint8_t* x8, const float* xs, const float* cb,
                                       uint32_t rows, uint32_t cols, float wscale, void* stream,
                                       bool y_bf16, bool allow_recon, const ExpertTile* tiles2,
                                       bool y_slot_major) {
  const uint32_t ntiles = (max_nt + 15u) / 16u;
  const bool recon_devplan = AFF_CACHED_ENV_BOOL(moe_recon_devplan, [] {
    const char* s = std::getenv("AFF_MOE_RECON_DEVPLAN");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
  const uint32_t rcap = (allow_recon || recon_devplan) ? expert_recon_tiles() : 0u;
  const uint32_t step = (ntiles > 1u && rcap > 0u && rcap < n_tiles) ? rcap : n_tiles;
  const bool buf_v2 = expert_buf_v2_enabled() && ((uint64_t)rows * cols <= 0xffffff00ull);
  const uint32_t allow_cache_pooled = pooled_mall_multi_enabled() ? 1u : 0u;
  const bool q2_direct_b = expert_q2_direct_b_enabled();
  const bool gu_z_outer = moe_gu_z_outer_enabled();
  for (uint32_t t0 = 0u; t0 < n_tiles; t0 += step) {
    const uint32_t chunk_tiles = std::min<uint32_t>(step, n_tiles - t0);
    const ExpertTile* cur_tiles = tiles + t0;
    const ExpertTile* cur_tiles2 = tiles2 ? (tiles2 + t0) : nullptr;
    const bool use_z_outer = gu_z_outer && (cur_tiles2 != nullptr);
    const uint32_t gy = use_z_outer ? 2u : chunk_tiles;
    const uint32_t gz = use_z_outer ? chunk_tiles : (cur_tiles2 ? 2u : 1u);
    const uint32_t z_outer_arg =
        (use_z_outer ? kExpertGemmZOuterFlag : 0u) |
        (y_slot_major ? kExpertGemmSlotMajorFlag : 0u);
#define AFF_Q2PS1(NTV, MTV, V2V)                                                                   \
  do {                                                                                             \
    if constexpr ((NTV) == 1u) {                                                                   \
      if (q2_direct_b) {                                                                           \
        hipLaunchKernelGGL((expert_gemm_q2_ps_direct_b_wmma_kernel<MTV, V2V>),                    \
                           dim3((rows + kEWaves * MTV * 16u - 1u) / (kEWaves * MTV * 16u),         \
                                gy, gz),                                                           \
                           dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb, wscale, \
                           rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled,             \
                           z_outer_arg);                                                           \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gemm_q2_ps_wmma_kernel<NTV, MTV, V2V>),                         \
                           dim3((rows + kEWaves * MTV * 16u - 1u) / (kEWaves * MTV * 16u),         \
                                gy, gz),                                                           \
                           dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb, wscale, \
                           rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled,             \
                           z_outer_arg);                                                           \
      }                                                                                            \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gemm_q2_ps_wmma_kernel<NTV, MTV, V2V>),                           \
                         dim3((rows + kEWaves * MTV * 16u - 1u) / (kEWaves * MTV * 16u),           \
                              gy, gz),                                                             \
                         dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb, wscale,   \
                         rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg); \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_Q2PS(NTV, MTV)                                                                         \
  do {                                                                                             \
    if (buf_v2) AFF_Q2PS1(NTV, MTV, true);                                                         \
    else        AFF_Q2PS1(NTV, MTV, false);                                                        \
  } while (0)
    if (ntiles <= 1u) AFF_Q2PS(1, 1);
    else if (ntiles <= 2u) AFF_Q2PS(2, 2);
    else if (ntiles <= 4u) AFF_Q2PS(4, 2);
    else AFF_Q2PS(8, 1);
#undef AFF_Q2PS
#undef AFF_Q2PS1
  }
}

void expert_gemm_wmma_hip(const ExpertTile* tiles, uint32_t n_tiles, uint32_t max_nt,
                          const uint8_t* x8, const float* xs, const float* cb, uint32_t rows,
                          uint32_t cols, float wscale, void* stream, bool y_bf16,
                          bool allow_recon, const ExpertTile* tiles2, uint32_t quant,
                          bool y_slot_major) {
  if (!n_tiles) return;
  const uint32_t eff_q = quant ? quant : expert_wire_format();
  if (eff_q == (uint32_t)AFF_MXFP4) {
    expert_gemm_mxfp4_wmma_hip(tiles, n_tiles, max_nt, x8, xs, rows, cols, wscale, stream,
                               y_bf16, allow_recon, tiles2, y_slot_major);
    return;
  }
  if (eff_q == (uint32_t)AFF_Q2P875_Q4 &&
      expert_planes_are_colgroup_major() &&
      expert_q2_preshuffle_enabled() &&
      expert_q2_plane_preshuffled(rows, cols, eff_q, 1u, 1u)) {
    expert_gemm_q2_ps_wmma_hip(tiles, n_tiles, max_nt, x8, xs, cb, rows, cols, wscale, stream,
                               y_bf16, allow_recon, tiles2, y_slot_major);
    return;
  }
  const uint32_t ntiles = (max_nt + 15) / 16;
  const bool recon_devplan = AFF_CACHED_ENV_BOOL(moe_recon_devplan, [] {
    const char* s = std::getenv("AFF_MOE_RECON_DEVPLAN");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
  const uint32_t rcap = (allow_recon || recon_devplan) ? expert_recon_tiles() : 0u;
  // Gate tile-chunking on ntiles > 1 (wide prefill buckets). At decode (max_nt <= 16, ntiles == 1),
  // moe_plan pads n_tiles to cap (e.g. 36) with nt == 0 dummy tiles, so splitting at rcap == 32
  // issues a second launch per plane just to early-return on 4 empty tiles (+480 launches/step).
  const uint32_t step = (ntiles > 1u && rcap > 0u && rcap < n_tiles) ? rcap : n_tiles;
  // The wire format follows the CONTAINER, not taste: each one needs its own codebook tensor. See
  // expert_wire_format_for_quant.
  const uint32_t fmt = (eff_q == (uint32_t)AFF_Q2P875 || eff_q == (uint32_t)AFF_Q2P875_Q4)
                           ? expert_wire_format_for_quant(eff_q)
                           : eff_q;
  const bool tr = expert_planes_are_colgroup_major();
  const bool buf_v2 = expert_buf_v2_enabled() && ((uint64_t)rows * cols <= 0xffffff00ull);
  const uint32_t allow_cache_pooled = pooled_mall_multi_enabled() ? 1u : 0u;
  const bool q2_direct_b = expert_q2_direct_b_enabled();
  const bool halftr_dedup = expert_halftr_dedup_enabled();
  const bool lowm_splitk = moe_lowm_splitk_enabled();
  const bool gu_z_outer = moe_gu_z_outer_enabled();
  for (uint32_t t0 = 0; t0 < n_tiles; t0 += step) {
    const uint32_t chunk_tiles = std::min<uint32_t>(step, n_tiles - t0);
    const ExpertTile* cur_tiles = tiles + t0;
    const ExpertTile* cur_tiles2 = tiles2 ? (tiles2 + t0) : nullptr;
    const bool use_z_outer = gu_z_outer && (cur_tiles2 != nullptr);
    const uint32_t gy = use_z_outer ? 2u : chunk_tiles;
    const uint32_t gz = use_z_outer ? chunk_tiles : (cur_tiles2 ? 2u : 1u);
    const uint32_t z_outer_arg =
        (use_z_outer ? kExpertGemmZOuterFlag : 0u) |
        (y_slot_major ? kExpertGemmSlotMajorFlag : 0u);
    // Track 610B B4: Split-K=4 on low-tile Q2P875_Q4 Gate/Up decode (n_tiles <= 48, cols >= 2560).
    if (ntiles <= 1u && tr && fmt == kFmtQuad2S && !q2_direct_b && lowm_splitk &&
        chunk_tiles <= 48u && cols >= 2560u && (cols & 127u) == 0u) {
      const uint32_t stride_t = std::max<uint32_t>(1u, std::min<uint32_t>(16u, max_nt));
      const uint32_t n_mats = cur_tiles2 ? 2u : 1u;
      const size_t need_floats = (size_t)n_mats * chunk_tiles * 4u * stride_t * rows;
      if (float* partial = acquire_splitk_scratch(stream, need_floats)) {
        const dim3 sk_grid((rows + kEWaves * 16u - 1u) / (kEWaves * 16u), chunk_tiles, 4u * n_mats);
#define AFF_Q2_SK2(V2V, DDV)                                                                       \
  do {                                                                                             \
    hipLaunchKernelGGL((expert_gemm_wmma_splitk_kernel<V2V, DDV>), sk_grid, dim3(kEThreads), 0,    \
                       (hipStream_t)stream, cur_tiles, x8, xs, cb, rows, cols, cur_tiles2,         \
                       allow_cache_pooled, partial, stride_t);                                     \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_Q2_SK1(V2V)                                                                            \
  do {                                                                                             \
    if (halftr_dedup) AFF_Q2_SK2(V2V, true);                                                       \
    else              AFF_Q2_SK2(V2V, false);                                                      \
  } while (0)
        if (buf_v2) AFF_Q2_SK1(true);
        else        AFF_Q2_SK1(false);
#undef AFF_Q2_SK1
#undef AFF_Q2_SK2
        hipLaunchKernelGGL((expert_splitk_reduce_epilogue_kernel<true>),
                           dim3((rows + 127u) / 128u, chunk_tiles, n_mats), dim3(128u), 0,
                           (hipStream_t)stream, partial, cur_tiles, cur_tiles2, wscale, rows,
                           stride_t, y_bf16 ? 1 : 0, y_slot_major);
        AFF_HIP_CHECK(hipGetLastError());
        continue;
      }
    }
#define AFF_EW1(NTV, MTV, FV, TRV, V2V)                                                           \
  do {                                                                                             \
    if constexpr ((NTV) == 1u) {                                                                   \
      if constexpr ((FV) == kFmtQuad2S && (TRV) && (MTV) == 1u) {                                  \
        if (q2_direct_b) {                                                                         \
          if (halftr_dedup) {                                                                      \
            hipLaunchKernelGGL((expert_gemm_wmma_direct_b_kernel<MTV, FV, TRV, V2V, true>),        \
                               dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy,    \
                                    gz),                                                           \
                               dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb,     \
                               wscale, rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, \
                               z_outer_arg);                                                       \
          } else {                                                                                 \
            hipLaunchKernelGGL((expert_gemm_wmma_direct_b_kernel<MTV, FV, TRV, V2V, false>),       \
                               dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy,    \
                                    gz),                                                           \
                               dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb,     \
                               wscale, rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, \
                               z_outer_arg);                                                       \
          }                                                                                        \
        } else if (lowm_splitk) {                                                                  \
          if (halftr_dedup) {                                                                      \
            hipLaunchKernelGGL((expert_gemm_wmma_kernel<NTV, MTV, FV, TRV, V2V, true, true>),      \
                               dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy,    \
                                    gz),                                                           \
                               dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb,     \
                               wscale, rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, \
                               z_outer_arg);                                                       \
          } else {                                                                                 \
            hipLaunchKernelGGL((expert_gemm_wmma_kernel<NTV, MTV, FV, TRV, V2V, false, true>),     \
                               dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy,    \
                                    gz),                                                           \
                               dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb,     \
                               wscale, rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, \
                               z_outer_arg);                                                       \
          }                                                                                        \
        } else {                                                                                   \
          if (halftr_dedup) {                                                                      \
            hipLaunchKernelGGL((expert_gemm_wmma_kernel<NTV, MTV, FV, TRV, V2V, true, false>),     \
                               dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy,    \
                                    gz),                                                           \
                               dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb,     \
                               wscale, rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, \
                               z_outer_arg);                                                       \
          } else {                                                                                 \
            hipLaunchKernelGGL((expert_gemm_wmma_kernel<NTV, MTV, FV, TRV, V2V, false, false>),    \
                               dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy,    \
                                    gz),                                                           \
                               dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb,     \
                               wscale, rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, \
                               z_outer_arg);                                                       \
          }                                                                                        \
        }                                                                                          \
      } else if (q2_direct_b) {                                                                    \
        hipLaunchKernelGGL((expert_gemm_wmma_direct_b_kernel<MTV, FV, TRV, V2V>),                  \
                           dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),   \
                           dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb, wscale, \
                           rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled,             \
                           z_outer_arg);                                                           \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gemm_wmma_kernel<NTV, MTV, FV, TRV, V2V>),                      \
                           dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),   \
                           dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb, wscale, \
                           rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled,             \
                           z_outer_arg);                                                           \
      }                                                                                            \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gemm_wmma_kernel<NTV, MTV, FV, TRV, V2V>),                        \
                         dim3((rows + kEWaves * MTV * 16 - 1) / (kEWaves * MTV * 16), gy, gz),     \
                         dim3(kEThreads), 0, (hipStream_t)stream, cur_tiles, x8, xs, cb, wscale,   \
                         rows, cols, y_bf16 ? 1 : 0, cur_tiles2, allow_cache_pooled, z_outer_arg); \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_EW2(NTV, MTV, FV, TRV)                                                                \
  do {                                                                                             \
    if (buf_v2 && ((MTV) == 2 || (TRV))) AFF_EW1(NTV, MTV, FV, TRV, true);                         \
    else                                 AFF_EW1(NTV, MTV, FV, TRV, false);                        \
  } while (0)
// The plane layout and the wire format are INDEPENDENT, and both `tr` branches carry every format
// on purpose: dispatching `tr` first and falling through to kFmtPair16 would read the shipped
// layout with the wrong decode — right size, in-bounds addresses, wrong weights.
#define AFF_EWF(NTV, MTV, TRV)                                                                    \
  do {                                                                                             \
    if (fmt == kFmtQuad8) AFF_EW2(NTV, MTV, kFmtQuad8, TRV);                                       \
    else if (fmt == kFmtQuad2S) AFF_EW2(NTV, MTV, kFmtQuad2S, TRV);                                \
    else if (fmt == kFmtQuad4S) AFF_EW2(NTV, MTV, kFmtQuad4S, TRV);                                \
    else if (fmt == kFmtQuad4) AFF_EW2(NTV, MTV, kFmtQuad4, TRV);                                  \
    else AFF_EW2(NTV, MTV, kFmtPair16, TRV);                                                       \
  } while (0)
#define AFF_EW(NTV, MTV)                                                                          \
  do {                                                                                             \
    if (tr) AFF_EWF(NTV, MTV, true); else AFF_EWF(NTV, MTV, false);                                \
  } while (0)
  // MT differs between the arms, and that is the point. At prefill's tile width the grid is already
  // hundreds of blocks, so MT=2 is right: fewer blocks, fewer per-block LUT rebuilds. Decode's arm
  // runs one narrow tile over a row shard, where the grid is small enough that it cannot supply the
  // waves the registers have paid for — there MT=1 doubles the block count and closes the gap. The
  // two are bit-identical by construction, since MT decides which rows a wave owns and not the order
  // of the K reduction.
    if (ntiles <= 1) AFF_EW(1, 1);
    else if (ntiles <= 2) AFF_EW(2, 2);
    else if (ntiles <= 4) AFF_EW(4, 2);
    else AFF_EW(8, 1);
#undef AFF_EW
#undef AFF_EWF
#undef AFF_EW2
#undef AFF_EW1
  }
}

bool expert_gemm_gu_swiglu_q8_hip(const ExpertTile* tiles_gate, const ExpertTile* tiles_up,
                                  uint32_t n_tiles, uint32_t max_nt,
                                  const uint8_t* x8, const float* xs, const float* cb,
                                  const uint32_t* tok_base, const float* slot_w,
                                  uint8_t* out_q8, float* out_scales,
                                  uint32_t rows, uint32_t cols, float wscale, float limit,
                                  void* stream, uint32_t quant, bool hadamard, bool allow_recon) {
  const uint32_t fuse_mode = moe_fuse_gu_swiglu_mode();
  if (fuse_mode == 0u) return false;
  if (hadamard) return false;
  if (!n_tiles || !max_nt) return true;
  if (!tiles_gate || !tiles_up || !x8 || !xs || !out_q8 || !out_scales) return false;
  if (!rows || (rows & 127u) != 0u || !cols || (cols & 127u) != 0u) return false;

  const uint32_t ntiles = (max_nt + 15u) / 16u;
  // Default mode (=1) fuses narrow decode tiles only (ntiles == 1 && max_nt <= 16);
  // wide prefill (NT=2/4) regresses due to dual-accumulator VGPR pressure unless opted in via =2.
  if ((ntiles > 1u || max_nt > 16u) && fuse_mode < 2u) return false;

  const uint32_t eff_q = quant ? quant : expert_wire_format();
  const bool tr = expert_planes_are_colgroup_major();
  const bool is_mxfp4 =
      (eff_q == (uint32_t)AFF_MXFP4) && tr &&
      expert_mxfp4_plane_preshuffled(rows, cols, (uint32_t)AFF_MXFP4, 1u);
  const uint32_t q2_fmt =
      (eff_q == (uint32_t)AFF_Q2P875 || eff_q == (uint32_t)AFF_Q2P875_Q4)
          ? expert_wire_format_for_quant(eff_q)
          : eff_q;
  const bool is_q2 =
      !is_mxfp4 && tr && (q2_fmt == kFmtQuad2S) && (cb != nullptr) &&
      !expert_q2_plane_preshuffled(rows, cols, (uint32_t)AFF_Q2P875_Q4, 1u, 1u);
  if (!is_mxfp4 && !is_q2) return false;

  const bool recon_devplan = AFF_CACHED_ENV_BOOL(moe_recon_devplan, [] {
    const char* s = std::getenv("AFF_MOE_RECON_DEVPLAN");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
  const uint32_t rcap = (allow_recon || recon_devplan) ? expert_recon_tiles() : 0u;
  const uint32_t step = (ntiles > 1u && rcap > 0u && rcap < n_tiles) ? rcap : n_tiles;
  const bool buf_v2 = expert_buf_v2_enabled() && ((uint64_t)rows * cols <= 0xffffff00ull);
  const uint32_t allow_cache_pooled = pooled_mall_multi_enabled() ? 1u : 0u;
  const bool lowm_splitk = moe_lowm_splitk_enabled();
  const uint32_t gu_direct_b = moe_gu_direct_b_mode();
  const uint32_t gu_lowm_max_nt = (gu_direct_b == 2u) ? 16u : 2u;
  const uint32_t gx = rows >> 7;  // exact 128-row E4M3 quantization blocks

  for (uint32_t t0 = 0u; t0 < n_tiles; t0 += step) {
    const uint32_t chunk_tiles = std::min<uint32_t>(step, n_tiles - t0);
    const ExpertTile* cur_g = tiles_gate + t0;
    const ExpertTile* cur_u = tiles_up + t0;

    if (is_mxfp4) {
      const bool ps_deint = expert_mxfp4_deinterleave_enabled();
      const bool bf8_fold = mxfp4_bf8_scale_fold_enabled() &&
                            !g_mxfp4_oor_seen.load(std::memory_order_relaxed) &&
                            ps_deint && ((cols & 31u) == 0u);
      if (ntiles <= 1u && lowm_splitk && chunk_tiles <= 48u && cols >= 2560u) {
        const uint32_t stride_t = std::max<uint32_t>(1u, std::min<uint32_t>(16u, max_nt));
        const size_t need_floats = (size_t)chunk_tiles * gx * 4u * stride_t * 2u * 128u;
        if (float* partial = acquire_splitk_scratch(stream, need_floats)) {
          const dim3 sk_grid(gx, chunk_tiles, 4u);
#define AFF_GUMX_SK2(V2V, DIV)                                                                     \
  do {                                                                                             \
    if constexpr (DIV) {                                                                           \
      if (bf8_fold) {                                                                              \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, true, true, true>),  \
                           sk_grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8,    \
                           xs, tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,    \
                           allow_cache_pooled, partial, stride_t);                                 \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, true, true, false>), \
                           sk_grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8,    \
                           xs, tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,    \
                           allow_cache_pooled, partial, stride_t);                                 \
      }                                                                                            \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, true, true, false>),   \
                         sk_grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs,  \
                         tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,          \
                         allow_cache_pooled, partial, stride_t);                                   \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_GUMX_SK1(V2V)                                                                          \
  do {                                                                                             \
    if (ps_deint) AFF_GUMX_SK2(V2V, true);                                                         \
    else          AFF_GUMX_SK2(V2V, false);                                                        \
  } while (0)
          if (buf_v2) AFF_GUMX_SK1(true);
          else        AFF_GUMX_SK1(false);
#undef AFF_GUMX_SK1
#undef AFF_GUMX_SK2
          hipLaunchKernelGGL((expert_gu_splitk_swiglu_q8_reduce_kernel<false>),
                             dim3(gx, chunk_tiles), dim3(128u), 0, (hipStream_t)stream, partial,
                             cur_g, cur_u, tok_base, slot_w, out_q8, out_scales, rows, stride_t,
                             wscale, limit);
          AFF_HIP_CHECK(hipGetLastError());
          continue;
        }
      }
      const uint32_t gz = (ntiles <= 2u) ? 1u : ((max_nt + 63u) / 64u);
      const dim3 grid(gx, chunk_tiles, gz);
#define AFF_GUMX2(NTV, V2V, DIV)                                                                   \
  do {                                                                                             \
    if constexpr ((NTV) == 1u) {                                                                   \
      if constexpr (DIV) {                                                                         \
        if (bf8_fold) {                                                                            \
          if (gu_direct_b > 0u) {                                                                  \
            hipLaunchKernelGGL(                                                                    \
                (expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, true, false, true>), grid,      \
                dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, tok_base, slot_w,  \
                out_q8, out_scales, rows, cols, wscale, limit, allow_cache_pooled, nullptr, 0u,    \
                gu_lowm_max_nt);                                                                   \
          } else {                                                                                 \
            hipLaunchKernelGGL(                                                                    \
                (expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, false, false, true>), grid,     \
                dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, tok_base, slot_w,  \
                out_q8, out_scales, rows, cols, wscale, limit, allow_cache_pooled);                \
          }                                                                                        \
        } else if (gu_direct_b > 0u) {                                                             \
          hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, true, false>),     \
                             grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, \
                             tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,      \
                             allow_cache_pooled, nullptr, 0u, gu_lowm_max_nt);                     \
        } else {                                                                                   \
          hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, false, false>),    \
                             grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, \
                             tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,      \
                             allow_cache_pooled);                                                  \
        }                                                                                          \
      } else if (gu_direct_b > 0u) {                                                               \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, true, false>), grid, \
                           dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs,         \
                           tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,        \
                           allow_cache_pooled, nullptr, 0u, gu_lowm_max_nt);                       \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<1u, V2V, DIV, false, false>),      \
                           grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs,   \
                           tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,        \
                           allow_cache_pooled);                                                    \
      }                                                                                            \
    } else if constexpr (DIV) {                                                                    \
      if (bf8_fold) {                                                                              \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<NTV, V2V, DIV, false, false, true>),\
                           grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs,   \
                           tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,        \
                           allow_cache_pooled);                                                    \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<NTV, V2V, DIV, false, false>),     \
                           grid, dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs,   \
                           tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,        \
                           allow_cache_pooled);                                                    \
      }                                                                                            \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gu_swiglu_q8_mxfp4_ps_kernel<NTV, V2V, DIV, false, false>), grid, \
                         dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, tok_base, \
                         slot_w, out_q8, out_scales, rows, cols, wscale, limit,                    \
                         allow_cache_pooled);                                                      \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_GUMX1(NTV, V2V)                                                                        \
  do {                                                                                             \
    if (ps_deint) AFF_GUMX2(NTV, V2V, true);                                                       \
    else          AFF_GUMX2(NTV, V2V, false);                                                      \
  } while (0)
#define AFF_GUMX(NTV)                                                                              \
  do {                                                                                             \
    if (buf_v2) AFF_GUMX1(NTV, true);                                                              \
    else        AFF_GUMX1(NTV, false);                                                             \
  } while (0)
      if (ntiles <= 1u) AFF_GUMX(1u);
      else if (ntiles == 2u) AFF_GUMX(2u);
      else AFF_GUMX(4u);
#undef AFF_GUMX
#undef AFF_GUMX1
#undef AFF_GUMX2
    } else {
      const bool halftr_dedup = expert_halftr_dedup_enabled();
      if (ntiles <= 1u && lowm_splitk && chunk_tiles <= 48u && cols >= 2560u) {
        const uint32_t stride_t = std::max<uint32_t>(1u, std::min<uint32_t>(16u, max_nt));
        const size_t need_floats = (size_t)chunk_tiles * gx * 4u * stride_t * 2u * 128u;
        if (float* partial = acquire_splitk_scratch(stream, need_floats)) {
          const dim3 sk_grid(gx, chunk_tiles, 4u);
#define AFF_GUQ2_SK2(V2V, DDV)                                                                     \
  do {                                                                                             \
    hipLaunchKernelGGL((expert_gu_swiglu_q8_q2_kernel<1u, V2V, DDV, true, true>), sk_grid,         \
                       dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, cb,         \
                       tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,            \
                       allow_cache_pooled, partial, stride_t);                                     \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_GUQ2_SK1(V2V)                                                                          \
  do {                                                                                             \
    if (halftr_dedup) AFF_GUQ2_SK2(V2V, true);                                                     \
    else              AFF_GUQ2_SK2(V2V, false);                                                    \
  } while (0)
          if (buf_v2) AFF_GUQ2_SK1(true);
          else        AFF_GUQ2_SK1(false);
#undef AFF_GUQ2_SK1
#undef AFF_GUQ2_SK2
          hipLaunchKernelGGL((expert_gu_splitk_swiglu_q8_reduce_kernel<true>),
                             dim3(gx, chunk_tiles), dim3(128u), 0, (hipStream_t)stream, partial,
                             cur_g, cur_u, tok_base, slot_w, out_q8, out_scales, rows, stride_t,
                             wscale, limit);
          AFF_HIP_CHECK(hipGetLastError());
          continue;
        }
      }
      const uint32_t gz = (ntiles <= 2u) ? 1u : ((max_nt + 63u) / 64u);
      const dim3 grid(gx, chunk_tiles, gz);
#define AFF_GUQ2_2(NTV, V2V, DDV)                                                                  \
  do {                                                                                             \
    if constexpr ((NTV) == 1u) {                                                                   \
      if (gu_direct_b > 0u) {                                                                      \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_q2_kernel<1u, V2V, DDV, true, false>), grid,       \
                           dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, cb,     \
                           tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,        \
                           allow_cache_pooled, nullptr, 0u, gu_lowm_max_nt);                       \
      } else {                                                                                     \
        hipLaunchKernelGGL((expert_gu_swiglu_q8_q2_kernel<1u, V2V, DDV, false, false>), grid,      \
                           dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, cb,     \
                           tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,        \
                           allow_cache_pooled);                                                    \
      }                                                                                            \
    } else {                                                                                       \
      hipLaunchKernelGGL((expert_gu_swiglu_q8_q2_kernel<NTV, V2V, DDV, false, false>), grid,       \
                         dim3(kGUThreads), 0, (hipStream_t)stream, cur_g, cur_u, x8, xs, cb,       \
                         tok_base, slot_w, out_q8, out_scales, rows, cols, wscale, limit,          \
                         allow_cache_pooled);                                                      \
    }                                                                                              \
    AFF_HIP_CHECK(hipGetLastError());                                                              \
  } while (0)
#define AFF_GUQ2_1(NTV, V2V)                                                                       \
  do {                                                                                             \
    if (halftr_dedup) AFF_GUQ2_2(NTV, V2V, true);                                                  \
    else              AFF_GUQ2_2(NTV, V2V, false);                                                 \
  } while (0)
#define AFF_GUQ2(NTV)                                                                              \
  do {                                                                                             \
    if (buf_v2) AFF_GUQ2_1(NTV, true);                                                             \
    else        AFF_GUQ2_1(NTV, false);                                                            \
  } while (0)
      if (ntiles <= 1u) AFF_GUQ2(1u);
      else if (ntiles == 2u) AFF_GUQ2(2u);
      else AFF_GUQ2(4u);
#undef AFF_GUQ2
#undef AFF_GUQ2_1
#undef AFF_GUQ2_2
    }
  }
  return true;
}

} // namespace aff

// amdnas-fixes launch-check: every hipLaunchKernelGGL in this file is followed by a launch-error check (2026-09-22).
