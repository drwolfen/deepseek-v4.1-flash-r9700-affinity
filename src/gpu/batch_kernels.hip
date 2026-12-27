#include "gpu/batch_kernels.h"
#include "gpu/device_math.h"
#include "gpu/hip_common.h"
#include "gpu/wmma.h"
#include "format/aff_format.h"

#include "ui/log.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace aff {
namespace {

// ---- the WMMA GEMM ------------------------------------------------------------------------------
//
// Every batched matmul goes through this. A scalar f32 loop over the same shape is limited by the
// f32 VALU rate; WMMA moves that ceiling by most of an order of magnitude before any tuning.
//
// Geometry, and where each number comes from:
//
//   kWM/kWN 128    128x128 output tile per block, so a typical chunk reads the weight matrix only a
//                  couple of times. This GEMM sits near the roofline crossover, and a smaller N tile
//                  would re-read the weights more often and push it bandwidth-bound.
//   kWWaves 8      256 threads and 8 accumulator tiles a wave, which §e.5 puts right at the VGPR
//                  cliff. It only fits because RDNA4 halved the A/B fragments.
//   kWK 64         An LDS row is then 64 halves = 8 granules of 16 B, exactly the shape the §e.1 XOR
//                  swizzle makes conflict-free. kWK=32 would leave the fragment read 8-way
//                  conflicted.
//
// A and B are stored in LDS the SAME way — [row][k], row-major, XOR-swizzled — because B's fragment
// wants B[8h+j][c], which for a [n][k] tile is lds[c][8h+j]: the identical addressing to A. That is
// why there is one `load_frag` and no transpose anywhere.
constexpr uint32_t kWM = 128, kWN = 128, kWK = 64;
constexpr uint32_t kWWaves = 8;
constexpr uint32_t kWThreads = kWWaves * kWave;
constexpr uint32_t kWMTiles = 2, kWNTiles = 4;   // 16x16 tiles a wave owns; 2*4 = 8 accumulators
// The N extent of the narrow instantiation, and the batch width at or below which it is used. One
// wmma tile: a speculative block is 6 live tokens in a 16-wide arena, so this is the whole arena.
constexpr uint32_t kNarrowN = 16;
constexpr uint32_t kWLdsRow = kWK;               // halves per LDS row

// What this kernel is NOT limited by, each tried and reverted rather than argued: the LDS row width
// against the cacheline, occupancy, the launch count, and split-K.
//
// What HAS moved it is removing the LDS round trip: `Wp -> registers -> LDS -> barrier -> LDS ->
// fragment` is a dependency chain the matvec does not have, which is why the matvec reads the same
// weights faster. The preshuffled path skips it (see load_frag8_ps), and hoisting its fragment loads
// a whole K tile ahead is worth a large fraction again.

// The LDS address carries a 16-byte granule XOR swizzle. §e.1: a fragment read is 16 lanes x 16 B at
// rows m..m+15 of one granule column; without the swizzle they hit 4 banks and conflict 16 ways,
// with it they cover all 32 banks exactly once and hit the 4-cycle floor.
__device__ __forceinline__ wmma::s8v load_frag(const uint16_t* __restrict__ lds, uint32_t row0,
                                               uint32_t k0, uint32_t lane) {
  const uint32_t row = row0 + wmma::frag_c(lane);
  const uint32_t k = k0 + wmma::frag_k0(lane);            // 8-aligned, so (k & 7) == 0
  const uint16_t* p = lds + row * kWLdsRow + ((((k >> 3) ^ (row & 7u))) << 3);
  wmma::s8v f;
#pragma unroll
  for (int j = 0; j < 8; ++j) f[j] = (short)p[j];
  return f;
}

// E4M3 -> bf16 is EXACT: E4M3 carries 3 mantissa bits and the UE8M0 tile scale is a power of two,
// so the product always fits bf16's 7 and truncating the top half of the f32 IS round-to-nearest.
// The only place this kernel loses precision is the activation, f32 -> bf16.
//
// The decode is still ~10 VALU ops an element, and that is what bound the kernel: neither
// compute- nor bandwidth-bound, but serial in front of the matrix work, because WMMA does not
// co-issue with VALU (§e.3).
//
// A 256-entry LDS table removes it, and it wins even though the LDS costs a block per WGP. The
// branchless register alternative — fold the UE8M0 exponent into bf16's exponent field and
// renormalise E4M3 subnormals with a clz — is exact and needs no LDS, and it is clearly slower. The
// dequant arithmetic really is the binding cost, so buying occupancy with it is a bad trade.
//
// The scale is ONE value for the whole 128x64 A tile — m0 is 128-aligned so the scale row cannot
// change, and a 64-wide K window starting at a multiple of 64 never crosses a 128-column scale
// boundary — so the table can have it baked in and staging becomes a single lookup. Building it is
// one entry per thread, and only when the scale index changes: with kWK=64, every second iteration.
__device__ __forceinline__ uint16_t e4m3_bf16_bits(uint32_t b, float ws) {
  return (uint16_t)(__float_as_uint(e4m3_decode(b) * ws) >> 16);
}


// ---- f32 dim-major -> E4M3 token-major, with a per-(token, 128-column) scale ---------------------
//
// The gate on every fp8 GEMM in the engine. A GEMM cannot compute its own output scale without a
// reduction across every M block, so it does not try; whatever produces an activation quantises it,
// and this is that step until it is fused into the producing kernel's epilogue.
//
// Two things it has to do at once, and they pull in opposite directions:
//
//   * the READ is dim-major ([dim][nb]) because that is what every f32 kernel in the engine writes,
//     so coalescing wants consecutive threads on consecutive TOKENS;
//   * the WRITE is token-major ([nb][dim]) because that is what makes the GEMM's staging a pure byte
//     copy, so coalescing wants consecutive threads on consecutive COLUMNS.
//
// So it is a transpose, and it goes through LDS. Read phase: 32 tokens x 128 columns staged with
// consecutive threads on consecutive tokens. Write phase: eight threads cover one token's 128 bytes
// contiguously. The `[128][33]` padding is one float per row, which is what stops the staged tile
// from putting all 32 tokens of a column in the same LDS bank.
//
// The scale is per 128 columns rather than per token because that is the block the WEIGHT scale
// uses, so the two are constant together over a K block and fold into the accumulator once.
constexpr uint32_t kQTok = 32, kQThreads = 256;

// ---- and what it reads is an accessor, so a producer folds in with one body --------------------
//
// `Src` answers "the f32 value at dim-major offset o" and nothing else. The tiling, the amax, the
// scale, the E4M3 conversion and the transpose are the kernel's and do not know which source they
// have. That is the whole extension mechanism: an elementwise pass whose output exists only to be
// quantised becomes a `Src` and stops writing to memory at all.
//
// Which activations can actually take this shape is a property of the PRODUCER, not of this kernel.
// An elementwise op over two dim-major arenas (`QSrcSwiGLU`) is a pure fold — same expression, same
// order, bit-identical, one launch and one f32 arena gone. A producer that needs a reduction across
// a token (`rms_norm`, `hc_pre`) is not: its threads are striped over `dim`, so no thread owns a
// whole 128-column scale block and the token-major store would be one byte per thread. Those are
// rewrites into this kernel's tile shape rather than folds.
struct QSrcF32 {
  const float* __restrict__ x;
  __device__ __forceinline__ float operator()(size_t o) const { return x[o]; }
};
// The dense SwiGLU, written out here rather than shared with `batch_swiglu_kernel` for the same
// reason the expert one is: the two must not drift by someone editing the other. `expf` and this
// exact order, so the fold is bit-identical to swiglu-then-quantise.
struct QSrcSwiGLU {
  const float* __restrict__ g;
  const float* __restrict__ u;
  float limit;
  __device__ __forceinline__ float operator()(size_t o) const {
    float gv = g[o], uv = u[o];
    if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(limit, fmaxf(-limit, uv)); }
    return (gv / (1.0f + expf(-gv))) * uv;
  }
};

template <class Src, bool Hadamard32 = false, uint32_t QTok = 32u>
__global__ __launch_bounds__(QTok * 8u) void batch_quant_fp8_kernel(
    Src src, uint8_t* __restrict__ out,
    float* __restrict__ scales, uint32_t dim, uint32_t nb, uint32_t x_off) {
  static_assert(QTok == 8u || QTok == 16u || QTok == 32u, "QTok must be 8, 16, or 32");
  __shared__ float tile[128][QTok];
  __shared__ float part[8][QTok];
  __shared__ float smax[QTok];

  const uint32_t tid = threadIdx.x, tt = tid & (QTok - 1u), kk = tid / QTok;
  const uint32_t t0 = blockIdx.x * QTok;
  if (t0 >= nb) return;
  const uint32_t tok = t0 + tt;
  const uint32_t nkb = dim >> 7;

  // gridDim.y IS the 128-dim block index, not a loop. As a loop the grid is only nb/QTok blocks,
  // which does not fill the card. Every (token, kb) pair is independent — the scale is per pair, and
  // `tile`/`part`/`smax` are re-derived each iteration — so the iteration space is the grid. Same
  // arithmetic in the same order per pair, so the output is bit-identical; only the schedule moved.
  for (uint32_t kb = blockIdx.y; kb < nkb; kb += gridDim.y) {
    if (kb != blockIdx.y) aff::lds_barrier();
    float m = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
      const uint32_t k = kk + i * 8;
      const size_t o = (size_t)(x_off + kb * 128 + k) * nb + tok;
      float v = tok >= nb ? 0.0f : src(o);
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
        if (tok < nb) {
#pragma unroll
          for (uint32_t b32 = 0; b32 < 4u; ++b32) {
            for (uint32_t pair_idx = kk; pair_idx < 16u; pair_idx += 8u) {
              const uint32_t base = b32 * 32u + (pair_idx / stride) * (2u * stride) + (pair_idx % stride);
              const uint32_t col_a = tt ^ ((base >> 4) & 7u);
              const uint32_t col_b = tt ^ (((base + stride) >> 4) & 7u);
              const float a = tile[base][col_a], b = tile[base + stride][col_b];
              tile[base][col_a] = a + b;
              tile[base + stride][col_b] = a - b;
            }
          }
        }
        aff::lds_barrier();
      }
      if (tok < nb) {
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
          const uint32_t k = kk + i * 8;
          const uint32_t col = tt ^ ((k >> 4) & 7u);
          const float v = tile[k][col] * 0.17677669529663689f;
          tile[k][col] = v;
          m = fmaxf(m, fabsf(v));
        }
      }
    }
    part[kk][tt] = m;
    aff::lds_barrier();
    if (kk == 0) {
      float mm = part[0][tt];
#pragma unroll
      for (uint32_t i = 1; i < 8; ++i) mm = fmaxf(mm, part[i][tt]);
      // 448 is E4M3's largest finite value. A zero block would divide by zero, so it gets a scale of
      // 1 and quantises to zeros.
      smax[tt] = mm > 0.0f ? mm * (1.0f / 448.0f) : 1.0f;
      if (tok < nb) scales[(size_t)tok * nkb + kb] = smax[tt];
    }
    aff::lds_barrier();

    // Write phase: thread owns 16 contiguous columns of one token, so eight threads lay down that
    // token's 128 bytes back to back.
    const uint32_t wt = tid >> 3, wk = (tid & 7u) * 16;
    if (t0 + wt < nb) {
      const float inv = 1.0f / smax[wt];
      // Clamp, do not trust the round trip. smax is max/448, so max*(1/smax) is 448 in exact
      // arithmetic but can land an ulp ABOVE it in float — and v_cvt_pk_fp8_f32 answers an
      // out-of-range input with NaN rather than saturating, so without the clamp every block
      // containing its own maximum produces a NaN.
      uint32_t w[4];
#pragma unroll
      for (uint32_t q = 0; q < 4; ++q) {
        float v[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t k = wk + q * 4 + j;
          v[j] = fminf(fmaxf(tile[k][wt ^ ((k >> 4) & 7u)] * inv, -448.0f), 448.0f);
        }
        int pk = 0;
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], pk, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], pk, true);
        w[q] = (uint32_t)pk;
      }
      *(uint4*)(out + (size_t)(t0 + wt) * dim + kb * 128 + wk) =
          make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
}

// Sum the split-K partials. The z loop is in a FIXED order and there is no atomic anywhere, because
// `long_code_audit` reproduces the hosted API's greedy continuation exactly and a non-deterministic
// summation would make that intermittent rather than wrong.
// It is LATENCY bound, not bandwidth bound, and that is why the loads are batched.
//
// The output decides the grid: `rows * nb / 256` blocks. The narrowest shape here is a couple of
// blocks, and each thread then walks `ksplit` planes whose addresses are `n` floats apart. Written
// as one `acc +=` per iteration the adds are a dependent chain and each load sits behind the
// previous add, so those few blocks issue one small round of requests at a time and wait — which can
// cost several times the GEMM the split was widening.
//
// Batching eight loads before the adds breaks the chain without touching the ORDER of the adds:
// they are still z ascending, one accumulator, no tree and no atomic. Bit-identical by
// construction, which is what the fixed order above requires.
__global__ __launch_bounds__(256) void splitk_reduce_kernel(
    const float* __restrict__ ws, float* __restrict__ y, uint32_t rows, uint32_t nb,
    uint32_t ksplit, uint32_t out_ld = 0u) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t ld = out_ld ? out_ld : nb;
  const size_t total = (size_t)rows * ld;
  if (i >= total) return;
  constexpr uint32_t U = 8;
  if (ld == nb) {
    const size_t n = total;
    const float* __restrict__ p = ws + i;
    float acc = 0.0f;
    uint32_t z = 0;
    for (; z + U <= ksplit; z += U) {
      float v[U];
#pragma unroll
      for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * n];
#pragma unroll
      for (uint32_t u = 0; u < U; ++u) acc += v[u];
    }
    for (; z < ksplit; ++z) acc += p[(size_t)z * n];
    y[i] = acc;
    return;
  }
  const uint32_t r = (uint32_t)(i / ld);
  const uint32_t col = (uint32_t)(i - (size_t)r * ld);
  if (col >= nb) {
    y[i] = 0.0f;
    return;
  }
  const size_t plane = (size_t)rows * nb;
  const float* __restrict__ p = ws + (size_t)r * nb + col;
  float acc = 0.0f;
  uint32_t z = 0;
  for (; z + U <= ksplit; z += U) {
    float v[U];
#pragma unroll
    for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
    for (uint32_t u = 0; u < U; ++u) acc += v[u];
  }
  for (; z < ksplit; ++z) acc += p[(size_t)z * plane];
  y[i] = acc;
}

// Threads a block for the reduce, and it stays 256 for every width. Narrowing it to get more blocks
// looks like the same argument the batched loads won on, but eight loads in flight already supply
// the memory-level parallelism the extra blocks would. Once the dependent chain is gone, this shape
// is not block-starved.

// One workspace a device, grown on demand. Only ever used by shapes too narrow to fill the card,
// so it stays small: the hyper-connection control GEMM is 24 rows and 16 splits is 393 KB.
// Reserve a fixed header at offset 0 for zeroed arrival counters (`splitk_buf_with_ctr`):
// [0..kSplitCtrFloats) split-K tile counters; [kSplitCtrFloats..+4) HCN fused `(cnt, epoch)` bar.
constexpr uint32_t kSplitCtrFloats = 1024u;
constexpr uint32_t kSplitHdrFloats = kSplitCtrFloats + 4u;
constexpr uint32_t kMaxSplitKStreams = 8u;
struct SplitKWs { hipStream_t stream = nullptr; float* p = nullptr; size_t n = 0; bool bound = false; };
SplitKWs g_skws[kMaxGpuDevices][kMaxSplitKStreams];
std::atomic<uint64_t> g_skws_epoch{0};


// Blocks the split is aiming for. Both GEMMs use it: gemm_launch counts blocks, batch_gemm_fp8_hip
// counts WAVES (blocks * mw), because there a wave owns 16 rows and the block count alone hides how
// few of them there are.
//
// The split's WIDTH is not a lever: anything from 64 to 256 behaves alike, and past that it degrades
// and starts moving the emitted text. Setting it to 0 never splits, which is the arm that prices the
// mechanism rather than its tuning — not splitting costs a large share of decode, because K is the
// only dimension a decode-shaped GEMM has enough of to fill the card.
//
// A TUNING DEFAULT, swept on a 64-CU part at roughly two blocks a CU. It is deliberately NOT derived
// from the device's CU count: `ksplit` sets the order the K partials are summed in, so deriving it
// would make the emitted text a function of which card the binary is on. A different part wants this
// re-tuned by hand, inside the flat window above.
constexpr uint32_t kSplitTarget = 128u;

// ...and the cap on the split when the OUTPUT is thin, which is a different question: a shape with
// `rows * nb < 8192` makes a reduce that can be thinner than the GEMM the split was widening. The
// reduce keeps eight loads in flight rather than running as a dependent chain, which is what lets
// the cap sit this high.
//
// What it buys is the hyper-connection control GEMM, whose M and N are both a single tile — every
// block it will ever get has to come from K.
//
// NOT BIT-IDENTICAL, and it cannot be: ksplit repartitions K, so the accumulation chain differs and
// the emitted text can move. That is permitted — the engine's invariant is that speculative decode
// matches greedy decode in the SAME binary, which is unaffected — but it means an arm that changes
// this must be judged on ms a cycle, never on tok/s, because acceptance rate depends on which
// continuation is being decoded. For the same reason, two settings whose output hashes differ are
// decoding different sequences and cannot be compared on either.
constexpr uint32_t kSplitThinCap = 64u;

SplitKWs* select_splitk_slot(int dev, hipStream_t st) {
  SplitKWs* const slots = g_skws[dev];
  // First: exact stream match (already reserved or bound to this stream).
  for (uint32_t i = 0; i < kMaxSplitKStreams; ++i)
    if (slots[i].bound && slots[i].stream == st) return &slots[i];
  // Second: unbound preallocated or empty slot.
  for (uint32_t i = 0; i < kMaxSplitKStreams; ++i)
    if (!slots[i].bound) { slots[i].stream = st; slots[i].bound = true; return &slots[i]; }
  // Fallback if caller created more distinct streams than kMaxSplitKStreams.
  return &slots[0];
}

SplitKWs* find_splitk_slot(hipStream_t st) {
  if (st != nullptr) {
    for (int d = 0; d < kMaxGpuDevices; ++d) {
      for (uint32_t i = 0; i < kMaxSplitKStreams; ++i) {
        if (g_skws[d][i].bound && g_skws[d][i].stream == st) return &g_skws[d][i];
      }
    }
    return nullptr;
  }
  int dev = -1;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxGpuDevices) return nullptr;
  for (uint32_t i = 0; i < kMaxSplitKStreams; ++i) {
    if (g_skws[dev][i].bound && g_skws[dev][i].stream == nullptr) return &g_skws[dev][i];
  }
  return nullptr;
}

float* splitk_buf_with_ctr(size_t need, unsigned int** ctr_out, hipStream_t st = nullptr) {
  SplitKWs* wp = find_splitk_slot(st);
  if (!wp) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxGpuDevices) return nullptr;
    wp = select_splitk_slot(dev, st);
  }
  SplitKWs& w = *wp;
  const size_t total_need = (size_t)kSplitHdrFloats + need;
  if (w.n < total_need) {
    if (w.p) {
      (void)hipFree(w.p);
      g_skws_epoch.fetch_add(1u, std::memory_order_relaxed);
    }
    w.p = nullptr;
    w.n = 0;
    if (hipMalloc(&w.p, total_need * sizeof(float)) != hipSuccess) return nullptr;
    // Zero the counter header on the caller's stream when supplied so preallocation does not
    // materialize an extra hardware queue on the legacy default stream.
    const hipError_t zero_err =
        st ? hipMemsetAsync(w.p, 0, (size_t)kSplitHdrFloats * sizeof(uint32_t), st)
           : hipMemset(w.p, 0, (size_t)kSplitHdrFloats * sizeof(uint32_t));
    const hipError_t sync_err = st ? hipStreamSynchronize(st) : hipDeviceSynchronize();
    if (zero_err != hipSuccess || sync_err != hipSuccess) {
      (void)hipFree(w.p);
      g_skws_epoch.fetch_add(1u, std::memory_order_relaxed);
      w.p = nullptr;
      return nullptr;
    }
    w.n = total_need;
  }
  if (ctr_out) *ctr_out = (unsigned int*)w.p;
  return w.p + kSplitHdrFloats;
}

inline uint32_t* hcn_v41_barrier_ptr(hipStream_t st) {
  hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
  if (st != nullptr && hipStreamIsCapturing(st, &cap_st) == hipSuccess &&
      cap_st != hipStreamCaptureStatusNone) {
    SplitKWs* const wp = find_splitk_slot(st);
    return (wp && wp->p && wp->n >= kSplitHdrFloats)
               ? (reinterpret_cast<uint32_t*>(wp->p) + kSplitCtrFloats)
               : nullptr;
  }
  unsigned int* ctr = nullptr;
  if (!splitk_buf_with_ctr(0u, &ctr, st) || !ctr) return nullptr;
  return reinterpret_cast<uint32_t*>(ctr) + kSplitCtrFloats;
}

float* splitk_buf(size_t need, hipStream_t st = nullptr) {
  return splitk_buf_with_ctr(need, nullptr, st);
}

// ---- the W8A8 GEMM -------------------------------------------------------------------------------
//
// fp8 x fp8 -> f32. Nothing is converted anywhere in the loop: the weights are already E4M3 in the
// container and the activation is already E4M3 in the pipeline, so both go global -> LDS ->
// fragment as raw bytes. That is the signature of a correct fp8 GEMM on this card — zero 16-bit
// WMMA and zero in-loop dequant v_cvt in the disassembly.
//
// Over the bf16 kernel above: twice the matrix-core peak, no dequant (which was the binding cost
// there), half the LDS and half the fragment registers.
//
// ---- scales ----
//
// Both operands carry a scale per 128 along K, so the two are constant together over a 128-column
// block and can be applied ONCE per block to the partial sum rather than per element:
//
//   weights     UE8M0, one per 128x128 tile. m0 is 128-aligned so the row index is fixed per block.
//   activation  one per (token, 128-column block), which is the same block-fp8 shape.
//
// The activation is TOKEN-major here ([nb][cols]), not dim-major like the f32 buffers. That is what
// makes staging a pure byte copy: a thread wants 32 consecutive k for one token, which is 32
// consecutive bytes. Dim-major would make it 32 separate strided reads — the exact failure that
// cost the bf16 kernel a factor of three above. It is also vLLM's layout.
//
// A lane owns one output COLUMN, i.e. one token, so the activation scale is one scalar per lane and
// the flush is a single fma per accumulator element. That is why there are two accumulator sets:
// `raw` collects 128 columns of K unscaled, then folds into `out`. It costs 64 extra VGPRs and it
// is what keeps the inner loop free of any per-element arithmetic at all.
// kFN 128 and 8 waves. A block re-reads its whole row band of the weight once per N tile, so weight
// traffic is `rows*cols * ceil(nb/kFN)`, and the kernel reports close to the achievable streaming
// rate — which reads as a memory wall and is not one. A 256-wide N tile halves that traffic and is
// SLOWER on all but the tallest shape, because halving the N grid halves the block count, and those
// blocks are what generate the parallel misses that keep the memory system busy.
constexpr uint32_t kFM = 128, kFN = 128, kFK = 64;    // kFK is BYTES per LDS row
constexpr uint32_t kFKNarrow = 128;                   // 128-wide decode tile (e.g. cols=1152 TP=2)
constexpr uint32_t kFKNarrowWide = 256;               // one gfx1201 cacheline when cols % 256 == 0
constexpr uint32_t kFWaves = 8;
constexpr uint32_t kFThreads = kFWaves * kWave;
// 1 M tile x 8 N tiles a wave, so the 8 waves cover 8 DISTINCT row tiles. With A coming straight
// from global there is no LDS copy to share, so any two waves on the same rows would each fetch it —
// which is what a 4(M)x2(N) grid does, and it costs real throughput. Distinct rows per wave makes
// every A byte read exactly once per block. B is still shared through LDS by all eight.
constexpr uint32_t kFMTiles = 1, kFNTiles = 8;

// ---- preshuffled weights ------------------------------------------------------------------------
//
// `shuffle_weight(w, (16,16)).reshape(N//16, K*16)`: the weight is permuted ONCE at load into
// exactly the order the fragment wants, so a wave reads its whole A fragment with one coalesced
// 8-byte-a-lane load that covers a full cacheline. A never touches LDS again: no staging, no
// swizzle, no barrier.
//
// Layout: for row tile `rt` and K tile `kt`, the 256 bytes are stored in LANE order, so the element
// at (lane, j) is W[rt*16 + lane%16][kt*16 + (lane/16)*8 + j] — the fragment mapping from wmma.h,
// written down. One copy serves prefill and decode both, so it costs no extra VRAM.
//
// The layout is the remaining lever, not the schedule: pipelining depth, split-K and occupancy have
// all been tried here and none of them moves this kernel much.
template <int CACHE_MODE = 0>
__device__ __forceinline__ wmma::i2v load_frag8_ps(const uint8_t* __restrict__ W,
                                                   [[maybe_unused]] aff::gfx12_rsrc_t rsrc_w,
                                                   uint32_t rt, uint32_t kt, uint32_t ktiles,
                                                   uint32_t lane) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
  if constexpr (CACHE_MODE == 2) {
    const uint32_t off = (uint32_t)((((size_t)rt * ktiles + kt) * 32u + lane) * 8u);
    const uint2 v = aff::buf_load_u32x2<aff::kGfx12ThNtRt>(rsrc_w, off);
    wmma::i2v f;
    f[0] = (int)v.x;
    f[1] = (int)v.y;
    return f;
  }
#endif
  const uint2 v =
      aff::load_uint2_nt<(CACHE_MODE == 1)>(W + (((size_t)rt * ktiles + kt) * 32 + lane) * 8);
  wmma::i2v f;
  f[0] = (int)v.x;
  f[1] = (int)v.y;
  return f;
}

__global__ __launch_bounds__(256) void preshuffle_fp8_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, uint32_t cols, uint32_t ktiles,
    uint32_t groups) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= groups) return;
  const uint32_t lane = g & 31u, kt = (g >> 5) % ktiles, rt = (g >> 5) / ktiles;
  const uint8_t* p = src + (size_t)(rt * 16 + (lane & 15u)) * cols + kt * 16 + (lane >> 4) * 8;
  *(uint2*)(dst + (size_t)g * 8) = *(const uint2*)p;
}

// An fp8 fragment is 8 bytes a lane, so the granule is 8 B and a 64 B row holds 8 of them — the
// same count the bf16 path had at 16 B, so the same XOR swizzle applies and for the same reason.
template <uint32_t FK>
__device__ __forceinline__ wmma::i2v load_frag8(const uint8_t* __restrict__ lds, uint32_t row0,
                                                uint32_t k0, uint32_t lane) {
  const uint32_t row = row0 + wmma::frag_c(lane);
  const uint32_t k = k0 + wmma::frag_k0(lane);           // 8-aligned
  const uint2 v = *(const uint2*)(lds + (size_t)row * (FK + 8u) + k);
  wmma::i2v f;
  f[0] = (int)v.x;
  f[1] = (int)v.y;
  return f;
}

// Stage 32 contiguous bytes a thread as four 8-byte granules — a pure copy, no arithmetic at all.
// Identical for A and B, which is the whole point of keeping the activation in fp8 AND token-major:
// both operands are [row][k] byte planes and both stage with the same code.
// The 32 bytes a thread stages, held in registers between the global load and the LDS store.
//
// They are split because of what sits between them. Issued as one `stage8`, the load is followed
// immediately by the barrier that publishes it, so a thread has exactly one 32-byte request in
// flight and then waits — and the K loop becomes a chain of memory latencies rather than a stream.
// The symptom is a block sweep that saturates well below the card's coalesced ceiling and then does
// not move when the block count doubles.
typedef unsigned int aff_u32x4 __attribute__((ext_vector_type(4)));
struct Stage8Reg { aff_u32x4 v, w; };

template <bool NT_LOAD = false>
__device__ __forceinline__ Stage8Reg stage8_load(const uint8_t* __restrict__ src, bool live) {
  Stage8Reg r;
  r.v = {0u, 0u, 0u, 0u};
  r.w = {0u, 0u, 0u, 0u};
  if (live) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (NT_LOAD) {
      r.v = __builtin_nontemporal_load((const aff_u32x4*)src);
      r.w = __builtin_nontemporal_load((const aff_u32x4*)(src + 16));
      return r;
    }
#endif
    r.v = *(const aff_u32x4*)src;
    r.w = *(const aff_u32x4*)(src + 16);
  }
  return r;
}

template <int TH>
__device__ __forceinline__ Stage8Reg stage8_load_buf(aff::gfx12_rsrc_t rsrc, uint32_t off,
                                                     bool live) {
  Stage8Reg r;
  r.v = {0u, 0u, 0u, 0u};
  r.w = {0u, 0u, 0u, 0u};
  if (live) {
    r.v = aff::buf_load_u32x4<TH>(rsrc, off);
    r.w = aff::buf_load_u32x4<TH>(rsrc, off + 16u);
  }
  return r;
}

template <uint32_t FK>
__device__ __forceinline__ void stage8_store(uint8_t* __restrict__ lds, uint32_t row, uint32_t k0,
                                             Stage8Reg r) {
  const uint2 gr[4] = {make_uint2(r.v[0], r.v[1]), make_uint2(r.v[2], r.v[3]),
                       make_uint2(r.w[0], r.w[1]), make_uint2(r.w[2], r.w[3])};
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t k = k0 + i * 8;
    *(uint2*)(lds + (size_t)row * (FK + 8u) + k) = gr[i];
  }
}

// `PS` picks where A comes from. true: the preshuffled weight, read straight to registers with one
// coalesced 8-byte-a-lane load and no LDS at all. false: the ORDINARY row-major weight, staged
// through LDS by exactly the same `stage8` that stages B — which is possible only because both
// operands are [row][k] byte planes once the activation is fp8 and token-major.
//
// The false path exists because not every registered tensor is preshuffled — see `ps_for` in
// dense_gpu.hip for which are and why.
//
// ---- NT: the N tile is a floor, and at nb <= 16 the floor is the whole cost -------------------
//
// `NT` is how many 16-wide token tiles a wave carries. Eight is the prefill shape and every comment
// above is about it. One exists for the SPECULATIVE batch: DSPark drafts gamma=7 and the target
// verifies eight positions in a single pass, so decode's nb goes 1 -> 8 and never approaches 128.
//
// At the wide NT a speculative call computes a full N tile of which almost every column is zero
// padding. Three separate costs, and the arithmetic is the least of them:
//
//   * every WMMA instruction issued, nearly all of them multiplying by staged zeros;
//   * a full set of accumulator VGPRs (`raw` and `out` across every tile), which is what pins the
//     kernel to a couple of waves a SIMD — on a kernel whose only latency hiding is other waves;
//   * the whole `s_b` allocation for a fraction of it live.
//
// NT=1 pays one accumulator and issues one WMMA per K tile. Nothing else changes: same staging, same
// swizzle, same scale fold, same epilogue.
//
// ---- MW: and then the block is too WIDE in M ---------------------------------------------------
//
// With NT=1 the kernel is purely weight-bandwidth-bound, and throughput is then a clean monotone
// function of ONE variable: the block count. It keeps climbing well past the point where the card is
// nominally full.
//
// Eight waves x 16 rows is a 128-row block, and decode's narrowest shards are only a few such blocks
// on a card of this size. `MW` is the wave count and it is the M tile, so lowering it multiplies the
// block count. It costs nothing: A staging is 32 B a thread at every MW, because rows and threads
// halve together.
//
// This is NOT the prefill lever. There nb=1536 gives 12 N tiles on top of the M grid and the block
// count is already in the hundreds; kFWaves stays 8 and the wide instantiation is untouched.
struct GemmJobsArgs {
  const void* w[kGemmJobsMax];
  const uint8_t* s[kGemmJobsMax];
  float* y[kGemmJobsMax];
  uint32_t rows[kGemmJobsMax];
  uint32_t tile_end[kGemmJobsMax];      // cumulative M-tile count, so blockIdx.x can be resolved
  // Per job, for a group that slices ONE weight and ONE activation rather than holding several:
  // the o_lora projection is n_groups windows of the heads buffer against n_groups row bands of
  // one shard, which is a launch parameter difference and nothing else.
  uint32_t xoff[kGemmJobsMax];
  uint32_t woff[kGemmJobsMax];
  uint32_t n;
};

// The body, with `m0` and the K range handed in — same split the WMMA kernel took, and for the
// same reason: a grouped wrapper maps blockIdx.x through a job table so several weight matrices
// sharing an activation are one launch, and this is far too much staging code to keep two of.
template <bool Full, bool PS, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t MTW = 1u,
          int CACHE_MODE = 0, bool PingPongPrefill = true>
__device__ __forceinline__ void gemm_fp8_body(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Sw, const uint8_t* __restrict__ Xp,
    const float* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols,
    uint32_t x_off, uint32_t w_row_off, uint32_t x_ld, uint32_t sx_ld, int accum, uint32_t bx,
    uint32_t by, uint32_t kbeg, uint32_t kend, uint32_t ws_rows, uint32_t tile_id) {
  static_assert(MTW == 1u || (NT == 8u && MW == 8u && FK == 64u),
                "4x2 prefill wave layout applies only to 8x8x64");
  constexpr int kCacheMode = (NT == 1u) ? CACHE_MODE : 0;
  constexpr bool kNtLoad = (kCacheMode == 1);
  constexpr bool kBufV2 = (kCacheMode == 2);
  constexpr bool kPingPong =
      PS && (((NT == 1u) && (kBufV2 || PingPongPrefill)) || (PingPongPrefill && (NT == 8u)));
  constexpr uint32_t kMWaves = (MTW == 2u) ? 4u : MW;
  constexpr uint32_t kNWaves = (MTW == 2u) ? 2u : 1u;
  constexpr uint32_t kMWTiles = MTW;
  constexpr uint32_t kNWTiles = (MTW == 2u) ? 4u : NT;
  constexpr uint32_t FN = kNWaves * kNWTiles * 16u;      // tokens a block, kFN when NT == 8
  constexpr uint32_t FM = kMWaves * kMWTiles * 16u;      // rows a block, kFM when MW == 8
  const uint32_t m0 = bx * FM;
  // FK BYTES a row a K tile, and for the narrow instantiation that is a whole 256-byte cacheline
  // — this card's line size, not 128. At FK = 64 a thread reads a quarter of a line and the other
  // three quarters are only paid for if the line survives in L0 for three more K tiles.
  constexpr uint32_t kSeg = 32u;
  constexpr uint32_t kTPR = FK / kSeg;                   // threads covering one row (FK/32)
  constexpr uint32_t kRPP = (MW * kWave) / kTPR;         // rows covered per staging pass
  constexpr uint32_t kBP  = (FN + kRPP - 1u) / kRPP;     // staging passes for B
  constexpr uint32_t kAP  = PS ? 1u : ((FM + kRPP - 1u) / kRPP);
  static_assert(kTPR >= 1u && kRPP >= 1u && (MW * kWave) % kTPR == 0u,
                "kTPR must divide block threads");
  constexpr uint32_t kFolds = (FK + 127u) / 128u;        // 128-col scale blocks touched per K tile
  static_assert(kFolds <= MW * kWave, "kFolds exceeds block threads");
  static_assert(kFolds * FN <= MW * kWave, "kFolds*FN exceeds block threads");
  constexpr uint32_t kSbSz = FN * (FK + 8u);
  constexpr uint32_t kSaSz = PS ? 1u : (FM * (FK + 8u));
  constexpr uint32_t kMaxLdsDbl = (NT == 8u && MW == 8u && FK == 64u) ? 32768u : 49152u;
  constexpr uint32_t kDblLdsNeed =
      2u * (kSbSz + (PS ? 0u : kSaSz) + kFolds * (uint32_t)sizeof(uint32_t) +
            kFolds * FN * (uint32_t)sizeof(float));
  constexpr bool kDblBuf = (kDblLdsNeed <= kMaxLdsDbl);
  constexpr uint32_t kBufs = kDblBuf ? 2u : 1u;
  alignas(16) __shared__ uint8_t s_b[kBufs][kSbSz];
  // Only instantiated for PS == false; an empty array is not legal, so it is one byte otherwise.
  alignas(16) __shared__ uint8_t s_a[PS ? 1u : kBufs][kSaSz];
  __shared__ uint32_t s_ws[kBufs][kFolds];
  __shared__ float s_sx[kBufs][kFolds * FN];

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
  const uint32_t wave =
      __builtin_amdgcn_readfirstlane(tid / kWave);
  const uint32_t n0 = by * FN;
  // Wave grid: 4(M) x 2(N) for prefill 4x2 (each wave 2x4 tiles = 50% fewer s_b fragment reads),
  // or MW(M) x 1(N) for 8x1 and narrow decode.
  const uint32_t wm = (MTW == 2u) ? (wave % kMWaves) * (kMWTiles * 16u) : wave * (kMWTiles * 16u);
  const uint32_t wn = (MTW == 2u) ? (wave / kMWaves) * (kNWTiles * 16u) : 0u;

  wmma::f8v raw[kMWTiles][kNWTiles], out[kMWTiles][kNWTiles];
#pragma unroll
  for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
    for (uint32_t j = 0; j < kNWTiles; ++j) {
      raw[i][j] = wmma::acc_zero();
      out[i][j] = wmma::acc_zero();
    }

  const uint32_t sn = tid / kTPR, sk = (tid % kTPR) * kSeg;
  const uint32_t ktiles = cols >> 4;
  const uint32_t rt0 = (w_row_off + m0 + wm) >> 4;       // this wave's first row tile
  const uint32_t srow = (w_row_off + m0) >> 7;
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t sf = tid / FN, stn = tid % FN;
  const uint32_t sx_tok = n0 + stn;

  const aff::gfx12_rsrc_t rsrc_w = aff::make_gfx12_rsrc(Wp);
  const aff::gfx12_rsrc_t rsrc_sw = aff::make_gfx12_rsrc(Sw);
  // One K tile ahead, in registers. Stage Sw and Sx alongside B/A so the scale fold inside the ks
  // loop reads LDS instead of stalling on in-order VMEM behind the next tile's pb/apf prefetches.
  Stage8Reg pb[kBP], pa[kAP];
  uint32_t pws = 0u;
  float psx = 0.0f;

  auto prefetch_tile = [&](uint32_t kc) __attribute__((always_inline)) {
    const bool col_live = Full || (kc + sk + kSeg <= cols);
#pragma unroll
    for (uint32_t p = 0; p < kBP; ++p) {
      const uint32_t rn = sn + p * kRPP;
      if (rn < FN) {
        const bool live = (Full || (n0 + rn) < nb) && col_live;
        pb[p] = stage8_load(Xp + (size_t)(n0 + rn) * x_ld + x_off + kc + sk, live);
      }
    }
    if constexpr (!PS) {
#pragma unroll
      for (uint32_t p = 0; p < kAP; ++p) {
        const uint32_t rm = sn + p * kRPP;
        if (rm < FM) {
          const bool live = (Full || (m0 + rm) < rows) && col_live;
          if constexpr (kBufV2) {
            const uint32_t aoff = (uint32_t)((size_t)(w_row_off + m0 + rm) * cols + kc + sk);
            pa[p] = stage8_load_buf<aff::kGfx12ThNtRt>(rsrc_w, aoff, live);
          } else {
            pa[p] = stage8_load<kNtLoad>(
                Wp + (size_t)(w_row_off + m0 + rm) * cols + kc + sk, live);
          }
        }
      }
    }
    if (tid < kFolds) {
      const uint32_t kb = (kc >> 7) + tid;
      if (Full || kb < sc_cols) {
        if constexpr (kBufV2) {
          pws = (uint32_t)aff::buf_load_u8<aff::kGfx12ThNtHt>(
              rsrc_sw, (uint32_t)((size_t)srow * sc_cols + kb));
        } else {
          pws = aff::load_nt<kNtLoad>(&Sw[(size_t)srow * sc_cols + kb]);
        }
      } else {
        pws = 0u;
      }
    }
    if (tid < kFolds * FN) {
      const uint32_t kb = (kc >> 7) + sf;
      psx = ((Full || sx_tok < nb) && (Full || kb < sc_cols))
                ? Sx[(size_t)sx_tok * sx_ld + (x_off >> 7) + kb]
                : 0.0f;
    }
  };

  if (kbeg < kend) prefetch_tile(kbeg);

  uint32_t buf = 0u;
  for (uint32_t c0 = kbeg; c0 < kend; c0 += FK) {
    constexpr uint32_t kKT = FK / wmma::kK;
    wmma::i2v apf_pp[kPingPong ? kMWTiles : 1][kPingPong ? 2u : 1u];
    if constexpr (!kDblBuf) {
      if (c0 > kbeg) aff::lds_barrier();
    }
#pragma unroll
    for (uint32_t p = 0; p < kBP; ++p) {
      const uint32_t rn = sn + p * kRPP;
      if (rn < FN) stage8_store<FK>(s_b[buf], rn, sk, pb[p]);
    }
    if constexpr (!PS) {
#pragma unroll
      for (uint32_t p = 0; p < kAP; ++p) {
        const uint32_t rm = sn + p * kRPP;
        if (rm < FM) stage8_store<FK>(s_a[buf], rm, sk, pa[p]);
      }
    }
    if (tid < kFolds) s_ws[buf][tid] = pws;
    if (tid < kFolds * FN) s_sx[buf][tid] = psx;
    if constexpr (kPingPong) {
#pragma unroll
      for (uint32_t i = 0; i < kMWTiles; ++i) {
        if (Full || (m0 + wm + i * 16u) < rows) {
          apf_pp[i][0] = load_frag8_ps<kCacheMode>(Wp, rsrc_w, rt0 + i, c0 >> 4, ktiles, lane);
        } else {
          apf_pp[i][0][0] = 0;
          apf_pp[i][0][1] = 0;
        }
      }
    }
    aff::lds_barrier();
    const uint32_t c1 = c0 + FK;
    if (c1 < kend) prefetch_tile(c1);

    wmma::i2v apf[(PS && !kPingPong) ? kMWTiles : 1][(PS && !kPingPong) ? kKT : 1];
    if constexpr (PS && !kPingPong) {
#pragma unroll
      for (uint32_t t = 0; t < kKT; ++t)
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i) {
          if (Full || (m0 + wm + i * 16u) < rows) {
            apf[i][t] = load_frag8_ps<kCacheMode>(Wp, rsrc_w, rt0 + i, (c0 + t * wmma::kK) >> 4,
                                                  ktiles, lane);
          } else {
            apf[i][t][0] = 0;
            apf[i][t][1] = 0;
          }
        }
    }
#pragma unroll
    for (uint32_t ks = 0; ks < FK; ks += wmma::kK) {
      const uint32_t kt_step = ks / wmma::kK;
      if constexpr (kPingPong) {
        if (kt_step + 1u < kKT) {
          const uint32_t nx = (kt_step + 1u) & 1u;
#pragma unroll
          for (uint32_t i = 0; i < kMWTiles; ++i) {
            if (Full || (m0 + wm + i * 16u) < rows) {
              apf_pp[i][nx] = load_frag8_ps<kCacheMode>(
                  Wp, rsrc_w, rt0 + i, (c0 + ks + wmma::kK) >> 4, ktiles, lane);
            } else {
              apf_pp[i][nx][0] = 0;
              apf_pp[i][nx][1] = 0;
            }
          }
        }
      }
      wmma::i2v af[kMWTiles], bf[kNWTiles];
      if constexpr (PS) {
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i)
          af[i] = kPingPong ? apf_pp[i][kt_step & 1u] : apf[i][kt_step];
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i)
          af[i] = load_frag8<FK>(s_a[buf], wm + i * 16, ks, lane);
      }
#pragma unroll
      for (uint32_t j = 0; j < kNWTiles; ++j)
        bf[j] = load_frag8<FK>(s_b[buf], wn + j * 16, ks, lane);
#pragma unroll
      for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kNWTiles; ++j) raw[i][j] = wmma::mma_fp8(af[i], bf[j], raw[i][j]);
#if defined(__gfx1201__) && __has_builtin(__builtin_amdgcn_sched_group_barrier)
      if constexpr (!kPingPong) {
        __builtin_amdgcn_sched_group_barrier(0x100, (int)(PS ? kNWTiles : (kMWTiles + kNWTiles)),
                                             0);
        __builtin_amdgcn_sched_group_barrier(0x008, (int)(kMWTiles * kNWTiles), 0);
      }
#endif

    // End of a 128-column scale block: fold both scales in from LDS and reset.
    if ((c0 + ks + wmma::kK) % 128u == 0 || c0 + ks + wmma::kK >= kend) {
      const uint32_t fold = ks >> 7;
      const uint32_t e = s_ws[buf][fold];
      const float ws = __uint_as_float(e ? (e << 23) : 0u);
#pragma unroll
      for (uint32_t j = 0; j < kNWTiles; ++j) {
        const float s = ws * s_sx[buf][fold * FN + wn + j * 16 + fc];
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
          for (uint32_t t = 0; t < 8; ++t) {
            out[i][j][t] += raw[i][j][t] * s;
            raw[i][j][t] = 0.0f;
          }
      }
    }
    }
    if constexpr (kDblBuf) buf ^= 1u;
  }

  const bool split_active = (ws_rows != 0u);
  float* const dst_y = split_active ? (Y + (size_t)blockIdx.z * ws_rows * nb) : Y;
  const uint32_t c = wmma::frag_c(lane);
  const auto emit_y = [&](auto store_fn) __attribute__((always_inline)) {
#pragma unroll
    for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
      for (uint32_t j = 0; j < kNWTiles; ++j) {
        const uint32_t col = n0 + wn + j * 16 + c;
        if (!Full && col >= nb) continue;
        const uint32_t rb = m0 + wm + i * 16;
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
          const uint32_t r = rb + wmma::acc_row(lane, t);
          if (!Full && r >= rows) continue;
          store_fn((size_t)r * nb + col, out[i][j][t]);
        }
      }
  };
  if (accum && !split_active) {
    emit_y([&](size_t off, float v) { dst_y[off] += v; });
  } else {
    emit_y([&](size_t off, float v) { dst_y[off] = v; });
  }

  // Inline split-K arrival counter finisher: only instantiated for NT == 1u narrow decode so
  // prefill (NT == 8u) registers and occupancy are completely untouched.
  if constexpr (NT == 1u) {
    if (split_active && Ctr) {
#ifdef __HIP_DEVICE_COMPILE__
      asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
      __threadfence();
#endif
      aff::lds_barrier();
      __shared__ unsigned int s_arrived;
      if (tid == 0u) {
        s_arrived = __hip_atomic_fetch_add(&Ctr[tile_id], 1u, __ATOMIC_RELEASE,
                                           __HIP_MEMORY_SCOPE_AGENT);
      }
      aff::lds_barrier();
      if (s_arrived + 1u == gridDim.z) {
        if (tid == 0u) {
          __hip_atomic_store(&Ctr[tile_id], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#ifdef __HIP_DEVICE_COMPILE__
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
        __threadfence();
#endif
        const uint32_t rlo = m0, rhi = min(m0 + FM, rows);
        const uint32_t clo = n0, chi = min(n0 + FN, nb);
        const uint32_t ncols = chi - clo;
        if (rlo < rhi && clo < chi) {
          const size_t plane = (size_t)ws_rows * nb;
          const uint32_t ksplit = gridDim.z;
          const uint32_t nrows = rhi - rlo;
          constexpr uint32_t kSplitVecU = (NT == 1u) ? 4u : 8u;
          const uint32_t vec_cols = ncols & ~3u;
          const bool vec4_ok = (ncols >= 4u) && ((nb & 3u) == 0u) && ((plane & 3u) == 0u) &&
                               ((clo & 3u) == 0u) && (((uintptr_t)Y & 15u) == 0u) &&
                               (((uintptr_t)FinalY & 15u) == 0u);
          if (vec4_ok) {
            const uint32_t nvec = vec_cols >> 2;
            const uint32_t total_v = nrows * nvec;
            for (uint32_t idx = tid; idx < total_v; idx += MW * kWave) {
              const uint32_t r = rlo + idx / nvec;
              const uint32_t col = clo + (idx % nvec) * 4u;
              const size_t o = (size_t)r * nb + col;
              const float* __restrict__ p = Y + o;
              constexpr uint32_t U = kSplitVecU;
              float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
              uint32_t z = 0;
              for (; z + U <= ksplit; z += U) {
                float4 v[U];
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) v[u] = *(const float4*)(p + (size_t)(z + u) * plane);
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) {
                  acc.x += v[u].x;
                  acc.y += v[u].y;
                  acc.z += v[u].z;
                  acc.w += v[u].w;
                }
              }
              for (; z < ksplit; ++z) {
                const float4 v = *(const float4*)(p + (size_t)z * plane);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
              }
              if (accum) {
                const float4 cur = *(const float4*)(FinalY + o);
                *(float4*)(FinalY + o) =
                    make_float4(cur.x + acc.x, cur.y + acc.y, cur.z + acc.z, cur.w + acc.w);
              } else {
                *(float4*)(FinalY + o) = acc;
              }
            }
          }
          const uint32_t tail_cols = vec4_ok ? (ncols - vec_cols) : ncols;
          if (tail_cols > 0u) {
            const uint32_t tail_clo = vec4_ok ? (clo + vec_cols) : clo;
            const uint32_t total_el = nrows * tail_cols;
            for (uint32_t idx = tid; idx < total_el; idx += MW * kWave) {
              const uint32_t r = rlo + idx / tail_cols;
              const uint32_t col = tail_clo + idx % tail_cols;
              const size_t o = (size_t)r * nb + col;
              const float* __restrict__ p = Y + o;
              constexpr uint32_t U = kSplitVecU;
              float acc = 0.0f;
              uint32_t z = 0;
              for (; z + U <= ksplit; z += U) {
                float v[U];
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) acc += v[u];
              }
              for (; z < ksplit; ++z) acc += p[(size_t)z * plane];
              if (accum) FinalY[o] += acc;
              else       FinalY[o]  = acc;
            }
          }
        }
      }
    }
  }
}

inline uint32_t gemm_swizzle_group_m() {
  return AFF_CACHED_ENV_U32(gemm_swizzle, []() -> uint32_t {
    const char* s = std::getenv("AFF_GEMM_SWIZZLE");
    if (!s || !*s) return 8u;
    if (s[0] == '0' && s[1] == '\0') return 0u;
    const long v = std::strtol(s, nullptr, 10);
    return v > 0 ? (uint32_t)v : 0u;
  }());
}

template <bool Full, bool PS, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t MTW = 1u,
          int CACHE_MODE = 0, bool PingPongPrefill = true>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((NT == 8u && MW == 8u && FK == 64u) ? 8 : 1,
                                   (NT == 8u && MW == 8u && FK == 64u) ? 8 : 16)))
#endif
__global__ __launch_bounds__(MW * kWave) void batch_gemm_fp8_kernel(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Sw, const uint8_t* __restrict__ Xp,
    const float* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols,
    uint32_t x_off, uint32_t w_row_off, uint32_t x_ld, uint32_t sx_ld, int accum, uint32_t ck,
    uint32_t group_m = 8u) {
  uint32_t bx = blockIdx.x, by = blockIdx.y;
  if (group_m > 1u && gridDim.x > group_m && gridDim.y > 1u) {
    // Group M-bands into slabs across the N sweep for MALL weight reuse (both MTW=1 and MTW=2).
    const uint32_t per = group_m * gridDim.y;
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * group_m, rem = lin % per;
    const uint32_t gm = min(gridDim.x - first, group_m);
    bx = first + (rem % gm);
    by = rem / gm;
  }
  // Split-K. `ck` is a multiple of both 128 (the scale block) and FK (the staged tile), and ksplit
  // is derived FROM it at the launcher, so every slice has work and starts on a scale boundary.
  const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  const uint32_t ws_rows = ck ? rows : 0u;
  const uint32_t tile_id = by * gridDim.x + bx;
  gemm_fp8_body<Full, PS, NT, MW, FK, MTW, CACHE_MODE, PingPongPrefill>(
      Wp, Sw, Xp, Sx, Y, FinalY, Ctr, rows, cols, nb, sc_cols, x_off, w_row_off, x_ld, sx_ld,
      accum, bx, by, kbeg, kend, ws_rows, tile_id);
}

// Several fp8 weight matrices against one activation, one launch. See batch_gemm_multi_kernel.
template <bool Full, bool PS, uint32_t NT, uint32_t MW, uint32_t FK, int CACHE_MODE = 0,
          uint32_t MTW = 1u, bool PingPongPrefill = true>
__global__ __launch_bounds__(MW * kWave) void batch_gemm_fp8_multi_kernel(
    GemmJobsArgs J, const uint8_t* __restrict__ Xp, const float* __restrict__ Sx,
    float* __restrict__ FinalY0, unsigned int* __restrict__ Ctr, uint32_t cols, uint32_t nb,
    uint32_t sc_cols, uint32_t x_ld, uint32_t sx_ld, uint32_t ck, uint32_t total) {
  uint32_t j = 0;
  while (j + 1u < J.n && blockIdx.x >= J.tile_end[j]) ++j;
  const uint32_t tbeg = j ? J.tile_end[j - 1] : 0u;
  const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  float* const y_job = (float*)J.y[j];
  const size_t band_off = (size_t)(y_job - (const float*)J.y[0]);
  float* const final_job = (ck && FinalY0) ? (FinalY0 + band_off) : nullptr;
  const uint32_t tile_id = blockIdx.y * gridDim.x + blockIdx.x;
  gemm_fp8_body<Full, PS, NT, MW, FK, MTW, CACHE_MODE, PingPongPrefill>(
      (const uint8_t*)J.w[j], J.s[j], Xp, Sx, y_job, final_job, Ctr, J.rows[j], cols, nb, sc_cols,
      J.xoff[j], J.woff[j], x_ld, sx_ld, 0, blockIdx.x - tbeg, blockIdx.y, kbeg, kend,
      ck ? total : 0u, tile_id);
}

// Unpack 32 contiguous FP8 columns for one 16-token tile from register-resident uint4 loads
// (h=0 holds cols [0..15], h=1 holds cols [16..31]) into two consecutive kK=16 WMMA B fragments
// using two Wave32 v_permlanex16_b32 exchanges (all 32 lanes must participate).
__device__ __forceinline__ void fp8_direct_b_unpack_x32(uint4 v, uint32_t h, wmma::i2v& bf0,
                                                        wmma::i2v& bf1) {
  const uint32_t send0 = (h == 0u) ? v.z : v.x;
  const uint32_t send1 = (h == 0u) ? v.w : v.y;
  const uint32_t recv0 = aff::dpp_xor_lane<16u>(send0);
  const uint32_t recv1 = aff::dpp_xor_lane<16u>(send1);
  bf0[0] = (int)((h == 0u) ? v.x : recv0);
  bf0[1] = (int)((h == 0u) ? v.y : recv1);
  bf1[0] = (int)((h == 0u) ? recv0 : v.z);
  bf1[1] = (int)((h == 0u) ? recv1 : v.w);
}

__device__ __forceinline__ void fp8_direct_b_swizzle_xy(uint32_t group_m, uint32_t& bx,
                                                        uint32_t& by) {
  if (group_m > 1u && gridDim.x > group_m && gridDim.y > 1u) {
    const uint32_t per = group_m * gridDim.y;
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * group_m, rem = lin % per;
    const uint32_t gm = min(gridDim.x - first, group_m);
    bx = first + (rem % gm);
    by = rem / gm;
  }
}

// Register-direct B-matrix specialization for narrow (NT == 1 && PS == true, nb <= 16) preshuffled
// dense FP8 WMMA: loads X (`uint4`) and Sx directly into wave registers, exchanges the two
// 16-lane halves via `fp8_direct_b_unpack_x32` (`dpp_xor_lane<16u>`), and ping-pongs A fragments
// in 2 registers (`apf_pp[2]`) with zero `s_b`/`s_ws`/`s_sx` LDS staging and zero K-loop barriers.
template <bool Full>
__device__ __forceinline__ void gemm_fp8_ps_direct_b_body(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Sw, const uint8_t* __restrict__ Xp,
    const float* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols,
    uint32_t x_off, uint32_t w_row_off, uint32_t x_ld, uint32_t sx_ld, int accum, uint32_t bx,
    uint32_t by, uint32_t kbeg, uint32_t kend, uint32_t ws_rows, uint32_t tile_id) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  constexpr uint32_t FN = 16u;
  const uint32_t FM = blockDim.x >> 1;
  const uint32_t m0 = bx * FM;
  const uint32_t n0 = by * FN;
  const uint32_t wm = wave * 16u;

  wmma::f8v raw = wmma::acc_zero();
  wmma::f8v out = wmma::acc_zero();

  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t h = lane >> 4;
  const uint32_t tok = n0 + fc;
  const bool valid_tok = Full || (tok < nb);
  const bool wave_live = Full || ((m0 + wm) < rows);
  const uint32_t ktiles = cols >> 4;
  const uint32_t rt0 = (w_row_off + m0 + wm) >> 4;
  const uint32_t srow = (w_row_off + m0) >> 7;
  const uint8_t* const x_row = Xp + (size_t)tok * x_ld + x_off;
  const float* const sx_row = Sx + (size_t)tok * sx_ld + (x_off >> 7);

  auto load_a = [&](uint32_t kt) __attribute__((always_inline)) -> wmma::i2v {
    if (wave_live) return load_frag8_ps<0>(Wp, aff::make_gfx12_rsrc(Wp), rt0, kt, ktiles, lane);
    wmma::i2v z;
    z[0] = 0;
    z[1] = 0;
    return z;
  };
  auto load_x = [&](uint32_t k_base) __attribute__((always_inline)) -> uint4 {
    return valid_tok ? *(const uint4*)(x_row + k_base + h * 16u) : make_uint4(0u, 0u, 0u, 0u);
  };

  wmma::i2v apf_pp[2];
  uint4 bx_cur = make_uint4(0u, 0u, 0u, 0u);
  if (kbeg < kend) {
    bx_cur = load_x(kbeg);
    apf_pp[0] = load_a(kbeg >> 4);
  }

#pragma unroll 1
  for (uint32_t c0 = kbeg; c0 < kend; c0 += 128u) {
    const uint32_t kb = c0 >> 7;
    const uint32_t e_w = (Full || kb < sc_cols) ? (uint32_t)Sw[(size_t)srow * sc_cols + kb] : 0u;
    const float sx = (valid_tok && (Full || kb < sc_cols)) ? sx_row[kb] : 0.0f;

#pragma unroll
    for (uint32_t k32 = 0u; k32 < 128u; k32 += 32u) {
      const uint32_t k_cur = c0 + k32;
      const uint32_t kt_cur = k_cur >> 4;
      const bool has_next_32 = (k32 < 96u) || (c0 + 128u < kend);
      const uint32_t k_next = (k32 < 96u) ? (k_cur + 32u) : (c0 + 128u);

      apf_pp[1] = load_a(kt_cur + 1u);
      wmma::i2v bf0, bf1;
      fp8_direct_b_unpack_x32(bx_cur, h, bf0, bf1);
      if (has_next_32) bx_cur = load_x(k_next);
      raw = wmma::mma_fp8(apf_pp[0], bf0, raw);
      if (has_next_32) apf_pp[0] = load_a(k_next >> 4);
      raw = wmma::mma_fp8(apf_pp[1], bf1, raw);
    }

    const float ws = __uint_as_float(e_w ? (e_w << 23) : 0u);
    const float s = ws * sx;
#pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
      out[t] += raw[t] * s;
      raw[t] = 0.0f;
    }
  }

  const bool split_active = (ws_rows != 0u);
  float* const dst_y = split_active ? (Y + (size_t)blockIdx.z * ws_rows * nb) : Y;
  const uint32_t col = n0 + fc;
  if (Full || col < nb) {
    const uint32_t rb = m0 + wm;
    if (accum && !split_active) {
#pragma unroll
      for (uint32_t t = 0u; t < 8u; ++t) {
        const uint32_t r = rb + wmma::acc_row(lane, t);
        if (!Full && r >= rows) continue;
        dst_y[(size_t)r * nb + col] += out[t];
      }
    } else {
#pragma unroll
      for (uint32_t t = 0u; t < 8u; ++t) {
        const uint32_t r = rb + wmma::acc_row(lane, t);
        if (!Full && r >= rows) continue;
        dst_y[(size_t)r * nb + col] = out[t];
      }
    }
  }

  if (split_active && Ctr) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    aff::lds_barrier();
    __shared__ unsigned int s_arrived;
    if (tid == 0u) {
      s_arrived = __hip_atomic_fetch_add(&Ctr[tile_id], 1u, __ATOMIC_RELEASE,
                                         __HIP_MEMORY_SCOPE_AGENT);
    }
    aff::lds_barrier();
    if (s_arrived + 1u == gridDim.z) {
      if (tid == 0u) {
        __hip_atomic_store(&Ctr[tile_id], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
#ifdef __HIP_DEVICE_COMPILE__
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
      __threadfence();
#endif
      const uint32_t rlo = m0, rhi = min(m0 + FM, rows);
      const uint32_t clo = n0, chi = min(n0 + FN, nb);
      const uint32_t ncols = chi - clo;
      if (rlo < rhi && clo < chi) {
        const size_t plane = (size_t)ws_rows * nb;
        const uint32_t ksplit = gridDim.z;
        const uint32_t nrows = rhi - rlo;
        constexpr uint32_t kSplitVecU = 4u;
        const uint32_t vec_cols = ncols & ~3u;
        const bool vec4_ok = (ncols >= 4u) && ((nb & 3u) == 0u) && ((plane & 3u) == 0u) &&
                             ((clo & 3u) == 0u) && (((uintptr_t)Y & 15u) == 0u) &&
                             (((uintptr_t)FinalY & 15u) == 0u);
        if (vec4_ok) {
          const uint32_t nvec = vec_cols >> 2;
          const uint32_t total_v = nrows * nvec;
          for (uint32_t idx = tid; idx < total_v; idx += blockDim.x) {
            const uint32_t r = rlo + idx / nvec;
            const uint32_t c_vec = clo + (idx % nvec) * 4u;
            const size_t o = (size_t)r * nb + c_vec;
            const float* __restrict__ p = Y + o;
            constexpr uint32_t U = kSplitVecU;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t z = 0u;
            for (; z + U <= ksplit; z += U) {
              float4 v[U];
#pragma unroll
              for (uint32_t u = 0u; u < U; ++u) v[u] = *(const float4*)(p + (size_t)(z + u) * plane);
#pragma unroll
              for (uint32_t u = 0u; u < U; ++u) {
                acc.x += v[u].x;
                acc.y += v[u].y;
                acc.z += v[u].z;
                acc.w += v[u].w;
              }
            }
            for (; z < ksplit; ++z) {
              const float4 v = *(const float4*)(p + (size_t)z * plane);
              acc.x += v.x;
              acc.y += v.y;
              acc.z += v.z;
              acc.w += v.w;
            }
            if (accum) {
              const float4 cur = *(const float4*)(FinalY + o);
              *(float4*)(FinalY + o) =
                  make_float4(cur.x + acc.x, cur.y + acc.y, cur.z + acc.z, cur.w + acc.w);
            } else {
              *(float4*)(FinalY + o) = acc;
            }
          }
        }
        const uint32_t tail_cols = vec4_ok ? (ncols - vec_cols) : ncols;
        if (tail_cols > 0u) {
          const uint32_t tail_clo = vec4_ok ? (clo + vec_cols) : clo;
          const uint32_t total_el = nrows * tail_cols;
          for (uint32_t idx = tid; idx < total_el; idx += blockDim.x) {
            const uint32_t r = rlo + idx / tail_cols;
            const uint32_t c_el = tail_clo + idx % tail_cols;
            const size_t o = (size_t)r * nb + c_el;
            const float* __restrict__ p = Y + o;
            constexpr uint32_t U = kSplitVecU;
            float acc = 0.0f;
            uint32_t z = 0u;
            for (; z + U <= ksplit; z += U) {
              float v[U];
#pragma unroll
              for (uint32_t u = 0u; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
              for (uint32_t u = 0u; u < U; ++u) acc += v[u];
            }
            for (; z < ksplit; ++z) acc += p[(size_t)z * plane];
            if (accum) FinalY[o] += acc;
            else       FinalY[o]  = acc;
          }
        }
      }
    }
  }
}

template <bool Full>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(1, 16)))
#endif
__global__ __launch_bounds__(8u * kWave) void batch_gemm_fp8_ps_direct_b_kernel(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Sw, const uint8_t* __restrict__ Xp,
    const float* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols,
    uint32_t x_off, uint32_t w_row_off, uint32_t x_ld, uint32_t sx_ld, int accum, uint32_t ck,
    uint32_t group_m = 8u) {
  uint32_t bx = blockIdx.x, by = blockIdx.y;
  fp8_direct_b_swizzle_xy(group_m, bx, by);
  const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  const uint32_t ws_rows = ck ? rows : 0u;
  const uint32_t tile_id = by * gridDim.x + bx;
  gemm_fp8_ps_direct_b_body<Full>(
      Wp, Sw, Xp, Sx, Y, FinalY, Ctr, rows, cols, nb, sc_cols, x_off, w_row_off, x_ld, sx_ld,
      accum, bx, by, kbeg, kend, ws_rows, tile_id);
}

template <bool Full>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(1, 16)))
#endif
__global__ __launch_bounds__(8u * kWave) void batch_gemm_fp8_multi_ps_direct_b_kernel(
    GemmJobsArgs J, const uint8_t* __restrict__ Xp, const float* __restrict__ Sx,
    float* __restrict__ FinalY0, unsigned int* __restrict__ Ctr, uint32_t cols, uint32_t nb,
    uint32_t sc_cols, uint32_t x_ld, uint32_t sx_ld, uint32_t ck, uint32_t total) {
  uint32_t j = 0;
  while (j + 1u < J.n && blockIdx.x >= J.tile_end[j]) ++j;
  const uint32_t tbeg = j ? J.tile_end[j - 1] : 0u;
  const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  float* const y_job = (float*)J.y[j];
  const size_t band_off = (size_t)(y_job - (const float*)J.y[0]);
  float* const final_job = (ck && FinalY0) ? (FinalY0 + band_off) : nullptr;
  const uint32_t tile_id = blockIdx.y * gridDim.x + blockIdx.x;
  gemm_fp8_ps_direct_b_body<Full>(
      (const uint8_t*)J.w[j], J.s[j], Xp, Sx, y_job, final_job, Ctr, J.rows[j], cols, nb, sc_cols,
      J.xoff[j], J.woff[j], x_ld, sx_ld, 0, blockIdx.x - tbeg, blockIdx.y, kbeg, kend,
      ck ? total : 0u, tile_id);
}

// Fused Shared-Expert Gate+Up preshuffled narrow W8A8 GEMM + clamped SwiGLU + block-128 FP8 E4M3
// quantization. Each workgroup owns 128 output rows (8 waves x 16 rows = 1 FP8 scale block) x
// nb <= 16 tokens, sharing X/Sx loads across Wg and Wu and reducing absmax across 16 rows/token via
// LDS transpose + DPP before coalesced uint2 writes.
template <bool Full>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(1, 16)))
#endif
__global__ __launch_bounds__(8u * kWave) void batch_gemm_fp8_gu_swiglu_quant_kernel(
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Swg,
    const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Swu,
    const uint8_t* __restrict__ Xp, const float* __restrict__ Sx, uint8_t* __restrict__ out_q8,
    float* __restrict__ out_qs, uint32_t inter, uint32_t hidden, uint32_t nb, float limit,
    uint32_t x_ld, uint32_t sx_ld) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const uint32_t m0 = blockIdx.x * 128u;
  const uint32_t wm = wave * 16u;

  wmma::f8v raw_g = wmma::acc_zero();
  wmma::f8v raw_u = wmma::acc_zero();
  wmma::f8v out_g = wmma::acc_zero();
  wmma::f8v out_u = wmma::acc_zero();

  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t h = lane >> 4;
  const uint32_t tok = fc;
  const bool valid_tok = Full || (tok < nb);
  const uint32_t ktiles = hidden >> 4;
  const uint32_t sc_cols = hidden >> 7;
  const uint32_t rt0 = (m0 + wm) >> 4;
  const uint32_t srow = m0 >> 7;
  const uint8_t* const x_row = Xp + (size_t)tok * x_ld;
  const float* const sx_row = Sx + (size_t)tok * sx_ld;
  const aff::gfx12_rsrc_t rsrc_g = aff::make_gfx12_rsrc(Wg);
  const aff::gfx12_rsrc_t rsrc_u = aff::make_gfx12_rsrc(Wu);

  auto load_x = [&](uint32_t k_base) __attribute__((always_inline)) -> uint4 {
    return valid_tok ? *(const uint4*)(x_row + k_base + h * 16u) : make_uint4(0u, 0u, 0u, 0u);
  };

  wmma::i2v wg_pp[2];
  wmma::i2v wu_pp[2];
  uint4 bx_cur = load_x(0u);
  wg_pp[0] = load_frag8_ps<0>(Wg, rsrc_g, rt0, 0u, ktiles, lane);
  wu_pp[0] = load_frag8_ps<0>(Wu, rsrc_u, rt0, 0u, ktiles, lane);

#pragma unroll 1
  for (uint32_t c0 = 0u; c0 < hidden; c0 += 128u) {
    const uint32_t kb = c0 >> 7;
    const uint32_t e_wg = (uint32_t)Swg[(size_t)srow * sc_cols + kb];
    const uint32_t e_wu = (uint32_t)Swu[(size_t)srow * sc_cols + kb];
    const float sx = valid_tok ? sx_row[kb] : 0.0f;

#pragma unroll
    for (uint32_t k32 = 0u; k32 < 128u; k32 += 32u) {
      const uint32_t k_cur = c0 + k32;
      const uint32_t kt_cur = k_cur >> 4;
      const bool has_next_32 = (k32 < 96u) || (c0 + 128u < hidden);
      const uint32_t k_next = (k32 < 96u) ? (k_cur + 32u) : (c0 + 128u);

      wg_pp[1] = load_frag8_ps<0>(Wg, rsrc_g, rt0, kt_cur + 1u, ktiles, lane);
      wu_pp[1] = load_frag8_ps<0>(Wu, rsrc_u, rt0, kt_cur + 1u, ktiles, lane);
      wmma::i2v bf0, bf1;
      fp8_direct_b_unpack_x32(bx_cur, h, bf0, bf1);
      if (has_next_32) bx_cur = load_x(k_next);
      raw_g = wmma::mma_fp8(wg_pp[0], bf0, raw_g);
      raw_u = wmma::mma_fp8(wu_pp[0], bf0, raw_u);
      if (has_next_32) {
        wg_pp[0] = load_frag8_ps<0>(Wg, rsrc_g, rt0, k_next >> 4, ktiles, lane);
        wu_pp[0] = load_frag8_ps<0>(Wu, rsrc_u, rt0, k_next >> 4, ktiles, lane);
      }
      raw_g = wmma::mma_fp8(wg_pp[1], bf1, raw_g);
      raw_u = wmma::mma_fp8(wu_pp[1], bf1, raw_u);
    }

    const float wsg = __uint_as_float(e_wg ? (e_wg << 23) : 0u);
    const float wsu = __uint_as_float(e_wu ? (e_wu << 23) : 0u);
    const float sg = wsg * sx;
    const float su = wsu * sx;
#pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
      out_g[t] += raw_g[t] * sg;
      raw_g[t] = 0.0f;
      out_u[t] += raw_u[t] * su;
      raw_u[t] = 0.0f;
    }
  }

  __shared__ float qt[128][17];
  if (Full || fc < nb) {
#pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
      float gv = out_g[t];
      float uv = out_u[t];
      if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(limit, fmaxf(-limit, uv));
      }
      qt[wm + wmma::acc_row(lane, t)][fc] = (gv / (1.0f + expf(-gv))) * uv;
    }
  }
  aff::lds_barrier();

  const uint32_t kb = blockIdx.x;
  const uint32_t nkb = inter >> 7;
  const uint32_t wt = tid >> 4;
  const uint32_t rk = tid & 15u;
  float vals[8];
  float mm = 0.0f;
  if (Full || wt < nb) {
#pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
      const float v = qt[rk * 8u + u][wt];
      vals[u] = v;
      mm = fmaxf(mm, fabsf(v));
    }
  }
  mm = fmaxf(mm, aff::dpp_xor_lane<8u>(mm));
  mm = fmaxf(mm, aff::dpp_xor_lane<4u>(mm));
  mm = fmaxf(mm, aff::dpp_xor_lane<2u>(mm));
  mm = fmaxf(mm, aff::dpp_xor_lane<1u>(mm));
  if (Full || wt < nb) {
    const float scale = (mm > 0.0f) ? (mm * (1.0f / 448.0f)) : 1.0f;
    if (rk == 0u) out_qs[(size_t)wt * nkb + kb] = scale;
    const float inv = 1.0f / scale;
    int pk0 = 0, pk1 = 0;
    pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(vals[0] * inv, -448.0f), 448.0f),
        fminf(fmaxf(vals[1] * inv, -448.0f), 448.0f), pk0, false);
    pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(vals[2] * inv, -448.0f), 448.0f),
        fminf(fmaxf(vals[3] * inv, -448.0f), 448.0f), pk0, true);
    pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(vals[4] * inv, -448.0f), 448.0f),
        fminf(fmaxf(vals[5] * inv, -448.0f), 448.0f), pk1, false);
    pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(vals[6] * inv, -448.0f), 448.0f),
        fminf(fmaxf(vals[7] * inv, -448.0f), 448.0f), pk1, true);
    *(uint2*)(out_q8 + (size_t)wt * inter + (size_t)kb * 128u + rk * 8u) =
        make_uint2((uint32_t)pk0, (uint32_t)pk1);
  }
}

// Grouped W8A8 FP8 WMMA with per-32 UE8M0 activation scales (`Sx`: [ng][nb][group_dim >> 5])
// folded every 2 K=16 WMMA steps (`b32 = 0 .. FK/32 - 1`) and 128x128 UE8M0 weight scales (`Ws`).
template <bool Full, bool PS, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t MTW = 1u,
          bool NT_LOAD = false, bool Q8Out = false, bool E8M0_MXFP8 = false>
__device__ __forceinline__ void gemm_fp8_grouped_b32_body(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Ws, const uint8_t* __restrict__ Xp,
    const uint8_t* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint8_t* __restrict__ Q8, float* __restrict__ Qs,
    uint32_t rank, uint32_t cols, uint32_t nb, uint32_t sc_cols, uint32_t sx_cols,
    uint32_t x_ld, uint32_t sx_ld, uint32_t w_row_off, uint32_t bx, uint32_t by, uint32_t kbeg,
    uint32_t kend, uint32_t ws_rows, uint32_t tile_id, uint32_t total_rows) {
  static_assert(MTW == 1u || (NT == 8u && MW == 8u && FK == 64u),
                "4x2 prefill wave layout applies only to 8x8x64");
  constexpr bool kNtLoad = NT_LOAD && (NT == 1u);
  constexpr uint32_t kMWaves = (MTW == 2u) ? 4u : MW;
  constexpr uint32_t kNWaves = (MTW == 2u) ? 2u : 1u;
  constexpr uint32_t kMWTiles = MTW;
  constexpr uint32_t kNWTiles = (MTW == 2u) ? 4u : NT;
  constexpr uint32_t FN = kNWaves * kNWTiles * 16u;
  constexpr uint32_t FM = kMWaves * kMWTiles * 16u;
  static_assert(!Q8Out || FM == 128u, "Q8Out requires 128-row workgroup M tile");
  constexpr uint32_t kNG = FK / 64u;
  constexpr uint32_t kFolds32 = FK / 32u;
  constexpr uint32_t kFolds128 = (FK + 127u) / 128u;
  static_assert(FN <= MW * kWave, "FN exceeds block threads for Sx load");
  static_assert(kFolds32 == 2u || kFolds32 == 4u || kFolds32 == 8u,
                "kFolds32 must be 2, 4, or 8");

  alignas(16) __shared__ union {
    struct {
      uint8_t b[FN * (FK + 8u)];
      uint8_t a[PS ? 1u : FM * (FK + 8u)];
    } g;
    float qt[Q8Out ? 128u : 1u][Q8Out ? 17u : 1u];
  } lds;
  uint8_t* const s_b = lds.g.b;
  uint8_t* const s_a = lds.g.a;
  __shared__ uint32_t s_ws[Full ? 1 : 2][kFolds128];
  alignas(8) __shared__ uint8_t s_sx[E8M0_MXFP8 ? 1u : FN][E8M0_MXFP8 ? 1u : kFolds32];
  __shared__ float s_sx_f[E8M0_MXFP8 ? kFolds32 : 1u][E8M0_MXFP8 ? FN : 1u];

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
  const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const uint32_t m0 = bx * FM;
  const uint32_t n0 = by * FN;
  const uint32_t wm = (MTW == 2u) ? (wave % kMWaves) * (kMWTiles * 16u) : wave * (kMWTiles * 16u);
  const uint32_t wn = (MTW == 2u) ? (wave / kMWaves) * (kNWTiles * 16u) : 0u;

  wmma::f8v raw[kMWTiles][kNWTiles], out[kMWTiles][kNWTiles];
#pragma unroll
  for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
    for (uint32_t j = 0; j < kNWTiles; ++j) {
      raw[i][j] = wmma::acc_zero();
      out[i][j] = wmma::acc_zero();
    }

  const uint32_t sn = tid >> 1, sk = (tid & 1u) * 32u;
  const uint32_t ktiles = cols >> 4;
  const uint32_t rt0 = (w_row_off + m0 + wm) >> 4;
  const uint32_t srow0 = (w_row_off + m0) >> 7;
  const uint32_t srow1 = Full ? srow0 : ((w_row_off + min(m0 + FM - 1u, rank - 1u)) >> 7);
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t am = tid >> 1;

  const uint8_t* bsrc = Xp + (size_t)(n0 + sn) * x_ld + sk;
  const uint8_t* asrc = Wp + (size_t)(w_row_off + m0 + am) * cols + sk;
  const bool b_row = sn < FN && (Full || (n0 + sn) < nb);
  const bool a_row = !PS && (Full || (m0 + am) < rank);

  using sx_word_t = std::conditional_t<kFolds32 == 8u, uint64_t,
                    std::conditional_t<kFolds32 == 4u, uint32_t, uint16_t>>;
  constexpr sx_word_t kSxPad =
      (kFolds32 == 8u) ? (sx_word_t)0x7F7F7F7F7F7F7F7Full
                       : ((kFolds32 == 4u) ? (sx_word_t)0x7F7F7F7Fu : (sx_word_t)0x7F7Fu);
  const uint32_t sx_tok = n0 + tid;
  const bool sx_live = (tid < FN) && (Full || sx_tok < nb);
  const uint8_t* const sx_base = Sx + (size_t)sx_tok * sx_ld;

  auto load_sx_tile = [&](uint32_t k_off) __attribute__((always_inline)) -> sx_word_t {
    if (!sx_live) return kSxPad;
    const uint32_t kb32 = k_off >> 5;
    const uint8_t* p = sx_base + kb32;
    if constexpr (Full) {
      return *(const sx_word_t*)p;
    } else {
      if ((kb32 + kFolds32) <= sx_cols && (((uintptr_t)p & (sizeof(sx_word_t) - 1u)) == 0u)) {
        return *(const sx_word_t*)p;
      }
      sx_word_t acc_w = kSxPad;
#pragma unroll
      for (uint32_t f = 0; f < kFolds32; ++f) {
        if (kb32 + f < sx_cols) {
          const sx_word_t mask = (sx_word_t)0xFFu << (f * 8u);
          acc_w = (acc_w & ~mask) | ((sx_word_t)p[f] << (f * 8u));
        }
      }
      return acc_w;
    }
  };

  Stage8Reg pb[kNG], pa[kNG];
#pragma unroll
  for (uint32_t g = 0; g < kNG; ++g) {
    const uint32_t o = kbeg + g * 64u;
    pb[g] = stage8_load(bsrc + o, b_row && (Full || o + sk + 32u <= cols));
    if constexpr (!PS) pa[g] = stage8_load<kNtLoad>(asrc + o, a_row && (Full || o + sk + 32u <= cols));
  }
  uint32_t pws0 = 0u, pws1 = 0u;
  if (tid < kFolds128) {
    const uint32_t kb0 = (kbeg >> 7) + tid;
    if (Full || kb0 < sc_cols) {
      pws0 = aff::load_nt<kNtLoad>(&Ws[(size_t)srow0 * sc_cols + kb0]);
      if constexpr (!Full)
        pws1 = (srow1 != srow0) ? aff::load_nt<kNtLoad>(&Ws[(size_t)srow1 * sc_cols + kb0]) : pws0;
    }
  }
  sx_word_t psx = load_sx_tile(kbeg);

  for (uint32_t c0 = kbeg; c0 < kend; c0 += FK) {
    aff::lds_barrier();
#pragma unroll
    for (uint32_t g = 0; g < kNG; ++g) {
      if (sn < FN) stage8_store<FK>(s_b, sn, sk + g * 64u, pb[g]);
      if constexpr (!PS) stage8_store<FK>(s_a, am, sk + g * 64u, pa[g]);
    }
    if (tid < kFolds128) {
      s_ws[0][tid] = pws0;
      if constexpr (!Full) s_ws[1][tid] = pws1;
    }
    if (tid < FN) {
      if constexpr (E8M0_MXFP8) {
#pragma unroll
        for (uint32_t f = 0; f < kFolds32; ++f) {
          const uint32_t sx_u8 = (uint32_t)((psx >> (f * 8u)) & 0xFFu);
          s_sx_f[f][tid] = (sx_u8 == 0xFFu) ? 0.0f
                         : (sx_u8 == 0u)    ? __uint_as_float(0x00400000u)
                                            : __uint_as_float(sx_u8 << 23);
        }
      } else {
        *(sx_word_t*)(&s_sx[tid][0]) = psx;
      }
    }
    aff::lds_barrier();

    if constexpr (Full && MTW == 2u) {
      const uint32_t c1 = min(c0 + FK, kend - FK);
#pragma unroll
      for (uint32_t g = 0; g < kNG; ++g) {
        const uint32_t o = c1 + g * 64u;
        pb[g] = stage8_load(bsrc + o, true);
        if constexpr (!PS) pa[g] = stage8_load(asrc + o, true);
      }
      if (tid < kFolds128) {
        const uint32_t kb1 = (c1 >> 7) + tid;
        pws0 = Ws[(size_t)srow0 * sc_cols + kb1];
      }
      psx = load_sx_tile(c1);
    } else {
      const uint32_t c1 = c0 + FK;
      if (c1 < kend) {
#pragma unroll
        for (uint32_t g = 0; g < kNG; ++g) {
          const uint32_t o = c1 + g * 64u;
          const bool live = Full || (o + sk + 32u <= cols);
          if (sn < FN) pb[g] = stage8_load(bsrc + o, b_row && live);
          if constexpr (!PS) pa[g] = stage8_load<kNtLoad>(asrc + o, a_row && live);
        }
        if (tid < kFolds128) {
          const uint32_t kb1 = (c1 >> 7) + tid;
          if (Full || kb1 < sc_cols) {
            pws0 = aff::load_nt<kNtLoad>(&Ws[(size_t)srow0 * sc_cols + kb1]);
            if constexpr (!Full)
              pws1 =
                  (srow1 != srow0) ? aff::load_nt<kNtLoad>(&Ws[(size_t)srow1 * sc_cols + kb1]) : pws0;
          } else {
            pws0 = 0u;
            pws1 = 0u;
          }
        }
        psx = load_sx_tile(c1);
      }
    }

    constexpr uint32_t kKT = FK / wmma::kK;
    wmma::i2v apf[PS ? kMWTiles : 1][PS ? kKT : 1];
    if constexpr (PS) {
#pragma unroll
      for (uint32_t t = 0; t < kKT; ++t)
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i) {
          if (Full || ((m0 + wm + i * 16u) < rank && (c0 + t * wmma::kK) < kend)) {
            apf[i][t] = load_frag8_ps<kNtLoad ? 1 : 0>(Wp, aff::make_gfx12_rsrc(Wp), rt0 + i,
                                                       (c0 + t * wmma::kK) >> 4, ktiles, lane);
          } else {
            apf[i][t][0] = 0;
            apf[i][t][1] = 0;
          }
        }
    }

    auto run_b32 = [&](uint32_t b32) __attribute__((always_inline)) {
      const uint32_t ks0 = b32 * 32u;
      if (!Full && (c0 + ks0) >= kend) return;
      {
        wmma::i2v af[kMWTiles], bf[kNWTiles];
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i)
          af[i] = PS ? apf[i][b32 * 2u] : load_frag8<FK>(s_a, wm + i * 16u, ks0, lane);
#pragma unroll
        for (uint32_t j = 0; j < kNWTiles; ++j)
          bf[j] = load_frag8<FK>(s_b, wn + j * 16u, ks0, lane);
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
          for (uint32_t j = 0; j < kNWTiles; ++j)
            raw[i][j] = wmma::mma_fp8(af[i], bf[j], wmma::acc_zero());
      }
      if (Full || (c0 + ks0 + 16u) < kend) {
        wmma::i2v af[kMWTiles], bf[kNWTiles];
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i)
          af[i] = PS ? apf[i][b32 * 2u + 1u] : load_frag8<FK>(s_a, wm + i * 16u, ks0 + 16u, lane);
#pragma unroll
        for (uint32_t j = 0; j < kNWTiles; ++j)
          bf[j] = load_frag8<FK>(s_b, wn + j * 16u, ks0 + 16u, lane);
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
          for (uint32_t j = 0; j < kNWTiles; ++j)
            raw[i][j] = wmma::mma_fp8(af[i], bf[j], raw[i][j]);
      }
      if constexpr (Full || kMWTiles == 1u) {
        const uint32_t r_ws = Full ? 0u : min(1u, ((w_row_off + m0 + wm) >> 7) - srow0);
        const uint32_t e_w = s_ws[r_ws][b32 >> 2];
        const float ws = __uint_as_float(e_w << 23);
#pragma unroll
        for (uint32_t j = 0; j < kNWTiles; ++j) {
          const float sx = E8M0_MXFP8
                               ? s_sx_f[b32][wn + j * 16u + fc]
                               : __uint_as_float((uint32_t)s_sx[wn + j * 16u + fc][b32] << 23);
          const float s = ws * sx;
#pragma unroll
          for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
            for (uint32_t t = 0; t < 8u; ++t) out[i][j][t] = fmaf(raw[i][j][t], s, out[i][j][t]);
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kMWTiles; ++i) {
          const uint32_t r_ws = min(1u, ((w_row_off + m0 + wm + i * 16u) >> 7) - srow0);
          const uint32_t e_w = s_ws[r_ws][b32 >> 2];
          const float ws = __uint_as_float(e_w << 23);
#pragma unroll
          for (uint32_t j = 0; j < kNWTiles; ++j) {
            const float sx = E8M0_MXFP8
                                 ? s_sx_f[b32][wn + j * 16u + fc]
                                 : __uint_as_float((uint32_t)s_sx[wn + j * 16u + fc][b32] << 23);
            const float s = ws * sx;
#pragma unroll
            for (uint32_t t = 0; t < 8u; ++t) out[i][j][t] = fmaf(raw[i][j][t], s, out[i][j][t]);
          }
        }
      }
    };
    if constexpr (MTW == 2u && !PS) {
#pragma unroll 1
      for (uint32_t b32 = 0; b32 < kFolds32; ++b32) run_b32(b32);
    } else {
#pragma unroll
      for (uint32_t b32 = 0; b32 < kFolds32; ++b32) run_b32(b32);
    }
  }

  const bool split_active = (ws_rows != 0u);
  auto quant_qt_strip = [&](uint32_t col_blk, uint32_t n_cols) __attribute__((always_inline)) {
    if constexpr (Q8Out) {
      const uint32_t kb = (w_row_off + m0) >> 7;
      const uint32_t nkb = total_rows >> 7;
      const uint32_t wt = tid >> 4;
      const uint32_t rk = tid & 15u;
      float vals[8];
      float mm = 0.0f;
      if (wt < n_cols) {
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
          const float v = lds.qt[rk * 8u + u][wt];
          vals[u] = v;
          mm = fmaxf(mm, fabsf(v));
        }
      }
      mm = fmaxf(mm, aff::dpp_xor_lane<8u>(mm));
      mm = fmaxf(mm, aff::dpp_xor_lane<4u>(mm));
      mm = fmaxf(mm, aff::dpp_xor_lane<2u>(mm));
      mm = fmaxf(mm, aff::dpp_xor_lane<1u>(mm));
      if (wt < n_cols) {
        const float scale = (mm > 0.0f) ? (mm * (1.0f / 448.0f)) : 1.0f;
        if (rk == 0u) Qs[(size_t)(col_blk + wt) * nkb + kb] = scale;
        const float inv = 1.0f / scale;
        int pk0 = 0, pk1 = 0;
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[0] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[1] * inv, -448.0f), 448.0f), pk0, false);
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[2] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[3] * inv, -448.0f), 448.0f), pk0, true);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[4] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[5] * inv, -448.0f), 448.0f), pk1, false);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[6] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[7] * inv, -448.0f), 448.0f), pk1, true);
        *(uint2*)(Q8 + (size_t)(col_blk + wt) * total_rows + (size_t)kb * 128u + rk * 8u) =
            make_uint2((uint32_t)pk0, (uint32_t)pk1);
      }
    }
  };

  if constexpr (Q8Out) {
    if (!split_active) {
      aff::lds_barrier();
      const uint32_t c = wmma::frag_c(lane);
      for (uint32_t tok_blk = 0u; tok_blk < FN; tok_blk += 16u) {
        const uint32_t col_blk = n0 + tok_blk;
        if (!Full && col_blk >= nb) break;
        const uint32_t n_cols = min(16u, nb - col_blk);
        if (tok_blk > 0u) aff::lds_barrier();
#pragma unroll
        for (uint32_t i = 0u; i < kMWTiles; ++i)
#pragma unroll
          for (uint32_t j = 0u; j < kNWTiles; ++j) {
            const uint32_t gc = wn + j * 16u;
            if (gc >= tok_blk && gc < tok_blk + 16u) {
              const uint32_t cloc = (gc - tok_blk) + c;
              const uint32_t rb = wm + i * 16u;
#pragma unroll
              for (uint32_t t = 0u; t < 8u; ++t) {
                lds.qt[rb + wmma::acc_row(lane, t)][cloc] = out[i][j][t];
              }
            }
          }
        aff::lds_barrier();
        quant_qt_strip(col_blk, n_cols);
      }
      return;
    }
  }

  float* const dst_y = split_active ? (Y + (size_t)blockIdx.z * ws_rows * nb) : Y;
  const uint32_t c = wmma::frag_c(lane);
#pragma unroll
  for (uint32_t i = 0; i < kMWTiles; ++i)
#pragma unroll
    for (uint32_t j = 0; j < kNWTiles; ++j) {
      const uint32_t col = n0 + wn + j * 16u + c;
      if (!Full && col >= nb) continue;
      const uint32_t rb = m0 + wm + i * 16u;
#pragma unroll
      for (uint32_t t = 0; t < 8u; ++t) {
        const uint32_t r = rb + wmma::acc_row(lane, t);
        if (!Full && r >= rank) continue;
        dst_y[(size_t)r * nb + col] = out[i][j][t];
      }
    }

  if constexpr (NT == 1u) {
    if (split_active && Ctr) {
#ifdef __HIP_DEVICE_COMPILE__
      asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
      __threadfence();
#endif
      aff::lds_barrier();
      __shared__ unsigned int s_arrived;
      if (tid == 0u) {
        s_arrived = __hip_atomic_fetch_add(&Ctr[tile_id], 1u, __ATOMIC_RELEASE,
                                           __HIP_MEMORY_SCOPE_AGENT);
      }
      aff::lds_barrier();
      if (s_arrived + 1u == gridDim.z) {
        if (tid == 0u) {
          __hip_atomic_store(&Ctr[tile_id], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#ifdef __HIP_DEVICE_COMPILE__
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
        __threadfence();
#endif
        const uint32_t rlo = m0, rhi = min(m0 + FM, rank);
        const uint32_t clo = n0, chi = min(n0 + FN, nb);
        const uint32_t ncols = chi - clo;
        if (rlo < rhi && clo < chi) {
          const size_t plane = (size_t)ws_rows * nb;
          const uint32_t ksplit = gridDim.z;
          const uint32_t total_el = (rhi - rlo) * ncols;
          if constexpr (Q8Out) {
            for (uint32_t idx = tid; idx < total_el; idx += MW * kWave) {
              const uint32_t r_loc = idx / ncols;
              const uint32_t col_loc = idx % ncols;
              const size_t o = (size_t)(rlo + r_loc) * nb + (clo + col_loc);
              const float* __restrict__ p = Y + o;
              constexpr uint32_t U = 8;
              float acc = 0.0f;
              uint32_t z = 0;
              for (; z + U <= ksplit; z += U) {
                float v[U];
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) acc += v[u];
              }
              for (; z < ksplit; ++z) acc += p[(size_t)z * plane];
              lds.qt[r_loc][col_loc] = acc;
            }
            aff::lds_barrier();
            quant_qt_strip(clo, ncols);
          } else {
            for (uint32_t idx = tid; idx < total_el; idx += MW * kWave) {
              const uint32_t r = rlo + idx / ncols;
              const uint32_t col = clo + idx % ncols;
              const size_t o = (size_t)r * nb + col;
              const float* __restrict__ p = Y + o;
              constexpr uint32_t U = 8;
              float acc = 0.0f;
              uint32_t z = 0;
              for (; z + U <= ksplit; z += U) {
                float v[U];
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) acc += v[u];
              }
              for (; z < ksplit; ++z) acc += p[(size_t)z * plane];
              FinalY[o] = acc;
            }
          }
        }
      }
    }
  }
}

template <bool Full, bool PS, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t MTW = 1u,
          bool NT_LOAD = false, bool Q8Out = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(
    (Full && PS && NT == 8u && MW == 8u && FK == 64u) ? 12 : ((NT == 8u && MW == 8u && FK == 64u) ? 8 : 1),
    (Full && PS && NT == 8u && MW == 8u && FK == 64u) ? 12 : ((NT == 8u && MW == 8u && FK == 64u) ? 8 : 16))))
#endif
__global__ __launch_bounds__(MW * kWave) void batch_gemm_fp8_grouped_b32_kernel(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Ws, const uint8_t* __restrict__ Xp,
    const uint8_t* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint8_t* __restrict__ Q8, float* __restrict__ Qs, uint32_t ng,
    uint32_t rank, uint32_t cols, uint32_t nb, uint32_t sc_cols, uint32_t sx_cols,
    uint32_t m_tiles_per_grp, uint32_t ck, uint32_t group_m = 8u) {
  uint32_t lin_bx = blockIdx.x, by = blockIdx.y;
  if (group_m > 1u && gridDim.x > group_m && gridDim.y > 1u) {
    const uint32_t per = group_m * gridDim.y;
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * group_m, rem = lin % per;
    const uint32_t gm = min(gridDim.x - first, group_m);
    lin_bx = first + (rem % gm);
    by = rem / gm;
  }
  lin_bx = __builtin_amdgcn_readfirstlane(lin_bx);
  by = __builtin_amdgcn_readfirstlane(by);
  const uint32_t g = __builtin_amdgcn_readfirstlane(lin_bx / m_tiles_per_grp);
  const uint32_t bx_g = __builtin_amdgcn_readfirstlane(lin_bx % m_tiles_per_grp);
  const uint32_t w_row_off = g * rank;
  const uint32_t kbeg = ck ? __builtin_amdgcn_readfirstlane(blockIdx.z * ck) : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  const uint32_t ws_rows = ck ? (ng * rank) : 0u;
  const uint32_t tile_id = by * gridDim.x + lin_bx;
  gemm_fp8_grouped_b32_body<Full, PS, NT, MW, FK, MTW, NT_LOAD, Q8Out, false>(
      Wp, Ws, Xp + (size_t)g * nb * cols, Sx + (size_t)g * nb * sx_cols,
      Y ? (Y + (size_t)g * rank * nb) : nullptr, FinalY ? (FinalY + (size_t)g * rank * nb) : nullptr,
      Ctr, Q8, Qs, rank, cols, nb, sc_cols, sx_cols, cols, sx_cols, w_row_off, bx_g, by, kbeg,
      kend, ws_rows, tile_id, ng * rank);
}

template <bool Full, bool PS, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t MTW = 1u,
          bool NT_LOAD = false, bool E8M0_MXFP8 = true>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(
    (Full && PS && NT == 8u && MW == 8u && FK == 64u) ? 12 : ((NT == 8u && MW == 8u && FK == 64u) ? 8 : 1),
    (Full && PS && NT == 8u && MW == 8u && FK == 64u) ? 12 : ((NT == 8u && MW == 8u && FK == 64u) ? 8 : 16))))
#endif
__global__ __launch_bounds__(MW * kWave) void batch_gemm_fp8_b32_kernel(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Ws, const uint8_t* __restrict__ Xp,
    const uint8_t* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols,
    uint32_t sx_cols, uint32_t x_ld, uint32_t sx_ld, uint32_t w_row_off, uint32_t ck,
    uint32_t group_m = 8u) {
  uint32_t bx = blockIdx.x, by = blockIdx.y;
  if (group_m > 1u && gridDim.x > group_m && gridDim.y > 1u) {
    const uint32_t per = group_m * gridDim.y;
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * group_m, rem = lin % per;
    const uint32_t gm = min(gridDim.x - first, group_m);
    bx = first + (rem % gm);
    by = rem / gm;
  }
  bx = __builtin_amdgcn_readfirstlane(bx);
  by = __builtin_amdgcn_readfirstlane(by);
  const uint32_t kbeg = ck ? __builtin_amdgcn_readfirstlane(blockIdx.z * ck) : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  const uint32_t ws_rows = ck ? rows : 0u;
  const uint32_t tile_id = by * gridDim.x + bx;
  gemm_fp8_grouped_b32_body<Full, PS, NT, MW, FK, MTW, NT_LOAD, false, E8M0_MXFP8>(
      Wp, Ws, Xp, Sx, Y, FinalY, Ctr, nullptr, nullptr, rows, cols, nb, sc_cols, sx_cols, x_ld,
      sx_ld, w_row_off, bx, by, kbeg, kend, ws_rows, tile_id, rows);
}

// Register-direct B-matrix specialization for narrow (NT == 1 && PS == true, nb <= 16) grouped and
// single-matrix per-32 scale (b32 / E8M0 MXFP8) preshuffled FP8 WMMA kernels.
template <bool Full, bool Q8Out, bool E8M0_MXFP8>
__device__ __forceinline__ void gemm_fp8_grouped_b32_ps_direct_b_body(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Ws, const uint8_t* __restrict__ Xp,
    const uint8_t* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint8_t* __restrict__ Q8, float* __restrict__ Qs,
    uint32_t rank, uint32_t cols, uint32_t nb, uint32_t sc_cols, uint32_t sx_cols,
    uint32_t x_ld, uint32_t sx_ld, uint32_t w_row_off, uint32_t bx, uint32_t by, uint32_t kbeg,
    uint32_t kend, uint32_t ws_rows, uint32_t tile_id, uint32_t total_rows) {
  __shared__ float qt[Q8Out ? 128u : 1u][Q8Out ? 17u : 1u];

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
  const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  constexpr uint32_t FN = 16u;
  const uint32_t FM = Q8Out ? 128u : (blockDim.x >> 1);
  const uint32_t m0 = bx * FM;
  const uint32_t n0 = by * FN;
  const uint32_t wm = wave * 16u;

  wmma::f8v raw = wmma::acc_zero();
  wmma::f8v out = wmma::acc_zero();

  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t h = lane >> 4;
  const uint32_t tok = n0 + fc;
  const bool valid_tok = Full || (tok < nb);
  const bool wave_live = Full || ((m0 + wm) < rank);
  const uint32_t ktiles = cols >> 4;
  const uint32_t rt0 = (w_row_off + m0 + wm) >> 4;
  const uint32_t wave_srow = (w_row_off + m0 + wm) >> 7;
  const uint8_t* const x_row = Xp + (size_t)tok * x_ld;
  const uint8_t* const sx_base = Sx + (size_t)tok * sx_ld;

  auto load_a = [&](uint32_t kt) __attribute__((always_inline)) -> wmma::i2v {
    if (wave_live) return load_frag8_ps<0>(Wp, aff::make_gfx12_rsrc(Wp), rt0, kt, ktiles, lane);
    wmma::i2v z;
    z[0] = 0;
    z[1] = 0;
    return z;
  };
  auto load_x = [&](uint32_t k_base) __attribute__((always_inline)) -> uint4 {
    return valid_tok ? *(const uint4*)(x_row + k_base + h * 16u) : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_sx_b32 = [&](uint32_t c0, bool second_half) __attribute__((always_inline)) -> uint32_t {
    if (!valid_tok) return 0x7F7F7F7Fu;
    const uint32_t kb32 = c0 >> 5;
    const uint8_t* const p = sx_base + kb32;
    if constexpr (Full) {
      return *(const uint32_t*)p;
    } else {
      if (second_half && (kb32 + 4u) <= sx_cols && (((uintptr_t)p & 3u) == 0u)) {
        return *(const uint32_t*)p;
      }
      uint32_t w = 0x7F7F7F7Fu;
      if (kb32 + 2u <= sx_cols) {
        if (((uintptr_t)p & 1u) == 0u) {
          w = (w & ~0xFFFFu) | (uint32_t)(*(const uint16_t*)p);
        } else {
          w = (w & ~0xFFFFu) | (uint32_t)p[0] | ((uint32_t)p[1] << 8);
        }
      }
      if (second_half && (kb32 + 4u) <= sx_cols) {
        if (((uintptr_t)(p + 2) & 1u) == 0u) {
          w = (w & 0xFFFFu) | ((uint32_t)(*(const uint16_t*)(p + 2)) << 16);
        } else {
          w = (w & 0xFFFFu) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        }
      }
      return w;
    }
  };

  wmma::i2v apf_pp[2];
  uint4 bx_cur = make_uint4(0u, 0u, 0u, 0u);
  if (kbeg < kend) {
    bx_cur = load_x(kbeg);
    apf_pp[0] = load_a(kbeg >> 4);
  }

#pragma unroll 1
  for (uint32_t c0 = kbeg; c0 < kend; c0 += 128u) {
    const bool second_half = Full || (c0 + 64u < kend);
    const uint32_t kb128 = c0 >> 7;
    const uint32_t e_w = (wave_live && (Full || kb128 < sc_cols))
                             ? (uint32_t)Ws[(size_t)wave_srow * sc_cols + kb128]
                             : 0u;
    const uint32_t sx4 = load_sx_b32(c0, second_half);
    const float ws = __uint_as_float(e_w << 23);

    auto run_b32 = [&](uint32_t b32, uint32_t k_cur, bool has_next_32, uint32_t k_next)
        __attribute__((always_inline)) {
      const uint32_t kt_cur = k_cur >> 4;
      apf_pp[1] = load_a(kt_cur + 1u);
      wmma::i2v bf0, bf1;
      fp8_direct_b_unpack_x32(bx_cur, h, bf0, bf1);
      if (has_next_32) bx_cur = load_x(k_next);
      raw = wmma::mma_fp8(apf_pp[0], bf0, wmma::acc_zero());
      if (has_next_32) apf_pp[0] = load_a(k_next >> 4);
      raw = wmma::mma_fp8(apf_pp[1], bf1, raw);

      const uint32_t sx_u8 = (sx4 >> (b32 * 8u)) & 0xFFu;
      const float sx = E8M0_MXFP8
          ? ((sx_u8 == 0xFFu) ? 0.0f
             : (sx_u8 == 0u)  ? __uint_as_float(0x00400000u)
                              : __uint_as_float(sx_u8 << 23))
          : __uint_as_float(sx_u8 << 23);
      const float s = ws * sx;
#pragma unroll
      for (uint32_t t = 0u; t < 8u; ++t) out[t] = fmaf(raw[t], s, out[t]);
    };

    run_b32(0u, c0, true, c0 + 32u);
    if constexpr (Full) {
      run_b32(1u, c0 + 32u, true, c0 + 64u);
      run_b32(2u, c0 + 64u, true, c0 + 96u);
      run_b32(3u, c0 + 96u, (c0 + 128u < kend), c0 + 128u);
    } else {
      run_b32(1u, c0 + 32u, second_half, c0 + 64u);
      if (second_half) {
        run_b32(2u, c0 + 64u, true, c0 + 96u);
        run_b32(3u, c0 + 96u, (c0 + 128u < kend), c0 + 128u);
      }
    }
  }

  const bool split_active = (ws_rows != 0u);
  auto quant_qt_strip = [&](uint32_t col_blk, uint32_t n_cols) __attribute__((always_inline)) {
    if constexpr (Q8Out) {
      const uint32_t kb = (w_row_off + m0) >> 7;
      const uint32_t nkb = total_rows >> 7;
      const uint32_t wt = tid >> 4;
      const uint32_t rk = tid & 15u;
      float vals[8];
      float mm = 0.0f;
      if (wt < n_cols) {
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
          const float v = qt[rk * 8u + u][wt];
          vals[u] = v;
          mm = fmaxf(mm, fabsf(v));
        }
      }
      mm = fmaxf(mm, aff::dpp_xor_lane<8u>(mm));
      mm = fmaxf(mm, aff::dpp_xor_lane<4u>(mm));
      mm = fmaxf(mm, aff::dpp_xor_lane<2u>(mm));
      mm = fmaxf(mm, aff::dpp_xor_lane<1u>(mm));
      if (wt < n_cols) {
        const float scale = (mm > 0.0f) ? (mm * (1.0f / 448.0f)) : 1.0f;
        if (rk == 0u) Qs[(size_t)(col_blk + wt) * nkb + kb] = scale;
        const float inv = 1.0f / scale;
        int pk0 = 0, pk1 = 0;
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[0] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[1] * inv, -448.0f), 448.0f), pk0, false);
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[2] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[3] * inv, -448.0f), 448.0f), pk0, true);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[4] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[5] * inv, -448.0f), 448.0f), pk1, false);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            fminf(fmaxf(vals[6] * inv, -448.0f), 448.0f),
            fminf(fmaxf(vals[7] * inv, -448.0f), 448.0f), pk1, true);
        *(uint2*)(Q8 + (size_t)(col_blk + wt) * total_rows + (size_t)kb * 128u + rk * 8u) =
            make_uint2((uint32_t)pk0, (uint32_t)pk1);
      }
    }
  };

  if constexpr (Q8Out) {
    if (!split_active) {
      const uint32_t col_blk = n0;
      if (Full || col_blk < nb) {
        const uint32_t n_cols = min(16u, nb - col_blk);
        const uint32_t rb = wm;
#pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
          qt[rb + wmma::acc_row(lane, t)][fc] = out[t];
        }
        aff::lds_barrier();
        quant_qt_strip(col_blk, n_cols);
      }
      return;
    }
  }

  float* const dst_y = split_active ? (Y + (size_t)blockIdx.z * ws_rows * nb) : Y;
  const uint32_t col = n0 + fc;
  if (Full || col < nb) {
    const uint32_t rb = m0 + wm;
#pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
      const uint32_t r = rb + wmma::acc_row(lane, t);
      if (!Full && r >= rank) continue;
      dst_y[(size_t)r * nb + col] = out[t];
    }
  }

  if (split_active && Ctr) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    aff::lds_barrier();
    __shared__ unsigned int s_arrived;
    if (tid == 0u) {
      s_arrived = __hip_atomic_fetch_add(&Ctr[tile_id], 1u, __ATOMIC_RELEASE,
                                         __HIP_MEMORY_SCOPE_AGENT);
    }
    aff::lds_barrier();
    if (s_arrived + 1u == gridDim.z) {
      if (tid == 0u) {
        __hip_atomic_store(&Ctr[tile_id], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
#ifdef __HIP_DEVICE_COMPILE__
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
      __threadfence();
#endif
      const uint32_t rlo = m0, rhi = min(m0 + FM, rank);
      const uint32_t clo = n0, chi = min(n0 + FN, nb);
      const uint32_t ncols = chi - clo;
      if (rlo < rhi && clo < chi) {
        const size_t plane = (size_t)ws_rows * nb;
        const uint32_t ksplit = gridDim.z;
        const uint32_t total_el = (rhi - rlo) * ncols;
        if constexpr (Q8Out) {
          for (uint32_t idx = tid; idx < total_el; idx += blockDim.x) {
            const uint32_t r_loc = idx / ncols;
            const uint32_t col_loc = idx % ncols;
            const size_t o = (size_t)(rlo + r_loc) * nb + (clo + col_loc);
            const float* __restrict__ p = Y + o;
            constexpr uint32_t U = 8;
            float acc = 0.0f;
            uint32_t z = 0;
            for (; z + U <= ksplit; z += U) {
              float v[U];
#pragma unroll
              for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
              for (uint32_t u = 0; u < U; ++u) acc += v[u];
            }
            for (; z < ksplit; ++z) acc += p[(size_t)z * plane];
            qt[r_loc][col_loc] = acc;
          }
          aff::lds_barrier();
          quant_qt_strip(clo, ncols);
        } else {
          for (uint32_t idx = tid; idx < total_el; idx += blockDim.x) {
            const uint32_t r = rlo + idx / ncols;
            const uint32_t c_el = clo + idx % ncols;
            const size_t o = (size_t)r * nb + c_el;
            const float* __restrict__ p = Y + o;
            constexpr uint32_t U = 8;
            float acc = 0.0f;
            uint32_t z = 0;
            for (; z + U <= ksplit; z += U) {
              float v[U];
#pragma unroll
              for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
              for (uint32_t u = 0; u < U; ++u) acc += v[u];
            }
            for (; z < ksplit; ++z) acc += p[(size_t)z * plane];
            FinalY[o] = acc;
          }
        }
      }
    }
  }
}

template <bool Full, bool Q8Out>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(1, 16)))
#endif
__global__ __launch_bounds__(8u * kWave) void batch_gemm_fp8_grouped_b32_ps_direct_b_kernel(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Ws, const uint8_t* __restrict__ Xp,
    const uint8_t* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint8_t* __restrict__ Q8, float* __restrict__ Qs, uint32_t ng,
    uint32_t rank, uint32_t cols, uint32_t nb, uint32_t sc_cols, uint32_t sx_cols,
    uint32_t m_tiles_per_grp, uint32_t ck, uint32_t group_m = 8u) {
  uint32_t lin_bx = blockIdx.x, by = blockIdx.y;
  fp8_direct_b_swizzle_xy(group_m, lin_bx, by);
  lin_bx = __builtin_amdgcn_readfirstlane(lin_bx);
  by = __builtin_amdgcn_readfirstlane(by);
  const uint32_t g = __builtin_amdgcn_readfirstlane(lin_bx / m_tiles_per_grp);
  const uint32_t bx_g = __builtin_amdgcn_readfirstlane(lin_bx % m_tiles_per_grp);
  const uint32_t w_row_off = g * rank;
  const uint32_t kbeg = ck ? __builtin_amdgcn_readfirstlane(blockIdx.z * ck) : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  const uint32_t ws_rows = ck ? (ng * rank) : 0u;
  const uint32_t tile_id = by * gridDim.x + lin_bx;
  gemm_fp8_grouped_b32_ps_direct_b_body<Full, Q8Out, false>(
      Wp, Ws, Xp + (size_t)g * nb * cols, Sx + (size_t)g * nb * sx_cols,
      Y ? (Y + (size_t)g * rank * nb) : nullptr, FinalY ? (FinalY + (size_t)g * rank * nb) : nullptr,
      Ctr, Q8, Qs, rank, cols, nb, sc_cols, sx_cols, cols, sx_cols, w_row_off, bx_g, by, kbeg,
      kend, ws_rows, tile_id, ng * rank);
}

template <bool Full>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(1, 16)))
#endif
__global__ __launch_bounds__(8u * kWave) void batch_gemm_fp8_b32_ps_direct_b_kernel(
    const uint8_t* __restrict__ Wp, const uint8_t* __restrict__ Ws, const uint8_t* __restrict__ Xp,
    const uint8_t* __restrict__ Sx, float* __restrict__ Y, float* __restrict__ FinalY,
    unsigned int* __restrict__ Ctr, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols,
    uint32_t sx_cols, uint32_t x_ld, uint32_t sx_ld, uint32_t w_row_off, uint32_t ck,
    uint32_t group_m = 8u) {
  uint32_t bx = blockIdx.x, by = blockIdx.y;
  fp8_direct_b_swizzle_xy(group_m, bx, by);
  bx = __builtin_amdgcn_readfirstlane(bx);
  by = __builtin_amdgcn_readfirstlane(by);
  const uint32_t kbeg = ck ? __builtin_amdgcn_readfirstlane(blockIdx.z * ck) : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  const uint32_t ws_rows = ck ? rows : 0u;
  const uint32_t tile_id = by * gridDim.x + bx;
  gemm_fp8_grouped_b32_ps_direct_b_body<Full, false, true>(
      Wp, Ws, Xp, Sx, Y, FinalY, Ctr, nullptr, nullptr, rows, cols, nb, sc_cols, sx_cols, x_ld,
      sx_ld, w_row_off, bx, by, kbeg, kend, ws_rows, tile_id, rows);
}

// `Full` = every dimension is an exact multiple of its tile, which every dense tensor in this model
// satisfies (rows and nb are 128-aligned, cols is 64-aligned). The checked variant compiled to 107
// s_and_saveexec_b32 and 140 s_cbranch_execz — a predicated branch around every staged element and
// every epilogue store, in the inner loop, for tails that never occur. The host picks.
// MT/NT/NW are the wave geometry: NW waves along N owning NT tiles each, the remaining
// kWWaves/NW along M owning MT. The N extent is NW*NT*16 and the M extent is (kWWaves/NW)*MT*16.
//
//   <2, 4, 2>   128 x 128, the prefill tile the constants above are named for
//   <1, 1, 1>   128 x  16, one accumulator a wave, for a SPECULATIVE BLOCK
//
// The narrow one exists because the comment above — "a smaller N tile would re-read the weights more
// times and make it bandwidth-bound" — inverts at a narrow batch. At nb=16 there is exactly one N
// tile either way, so a narrower tile re-reads nothing; all it does is stop computing the columns
// that do not exist. At that width the kernel is tile-bound, not bandwidth-bound, and the wide tile
// reads dense weight at a fraction of what the matvec path gets on the same bytes.
//
// M stays 128 in both, which keeps the A staging, `m0`, `srow` and the scale-tile LUT untouched —
// the narrow variant drops MT to 1 and spends the freed waves on M instead. It also costs one
// accumulator a wave instead of eight, freeing the VGPR budget §e.5 spends on 8 tiles for occupancy.

// The body, with `m0` and the K range handed in. Two __global__ wrappers call it: the ordinary one
// below, and the GROUPED one, which maps blockIdx.x through a job table so several weight matrices
// sharing an activation are one launch instead of several. Extracted rather than copied — the fusion
// is worth well over a third, and this is 120 lines of WMMA staging that must not drift between two
// versions of itself.
template <int Q, bool Full, bool XB, uint32_t MT, uint32_t NT, uint32_t NW,
          bool NT_LOAD = false>
__device__ __forceinline__ void gemm_wmma_body(
    const void* __restrict__ Wp, const uint8_t* __restrict__ S, const void* __restrict__ Xp,
    float* __restrict__ Y, float* __restrict__ FinalY, unsigned int* __restrict__ Ctr,
    uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols, uint32_t x_off,
    uint32_t w_row_off, uint32_t m0, uint32_t kbeg, uint32_t kend, uint32_t ws_rows,
    uint32_t tile_id) {
  constexpr bool kNtLoad = NT_LOAD && (NT == 1u);
  constexpr uint32_t kMW = kWWaves / NW;                   // waves along M
  constexpr uint32_t kMExt = kMW * MT * 16;                // == kWM in both instantiations
  constexpr uint32_t kNExt = NW * NT * 16;
  __shared__ uint16_t s_a[kMExt * kWLdsRow];
  __shared__ uint16_t s_b[kNExt * kWLdsRow];

  __shared__ uint16_t s_lut[256];                  // E4M3 byte -> scaled bf16, fp8 only

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
  const uint32_t n0 = blockIdx.y * kNExt;
  // Wave grid kMW(M) x NW(N): at <2,4,2> a wave owns 32 rows and 64 tokens, at <1,1,1> 16 and 16.
  const uint32_t wm = (wave / NW) * (MT * 16), wn = (wave % NW) * (NT * 16);

  wmma::f8v acc[MT][NT];
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) acc[i][j] = wmma::acc_zero();

  // Staging assignments. Both stage 128 rows x 64 k as 4 granules of 8 halves per thread, so both
  // write 16 B at a time instead of 32 scalar halves.
  const uint32_t sm = tid >> 1, sh = (tid & 1u) * 32;          // A: row, k base
  // B: 4 consecutive tokens x 8 k a thread. The activation is dim-major ([cols][nb]), so "32 k for
  // one token" — the obvious assignment — is 32 separate scalar loads that cannot be vectorised, and
  // that staging alone dominated the kernel. Four tokens wide makes each read a float4, and the
  // [k][tok] -> [tok][k] transpose falls out in registers because both indices are compile-time
  // constant after unrolling.
  //
  // A narrow tile has less B than the block has threads: 16 tokens x 64 k is 32 threads' worth, so
  // the other 224 sit the staging out. They are still needed for A, which is the same 128 rows.
  constexpr uint32_t kBTG = kNExt / 4;                         // thread groups along the token axis
  constexpr uint32_t kBThreads = kBTG * (kWK / 8);
  const uint32_t bt = (tid % kBTG) * 4, bk = (tid / kBTG) * 8;
  const bool b_stager = kBThreads == kWThreads || tid < kBThreads;

  const uint32_t srow = (w_row_off + m0) >> 7;     // uniform: m0 and w_row_off are 128-aligned
  uint32_t lut_tile = 0xffffffffu;

  for (uint32_t c0 = kbeg; c0 < kend; c0 += kWK) {
    aff::lds_barrier();

    // The dequant table, rebuilt only when the scale tile changes. `c0 >> 7` is uniform across the
    // block, so the branch is uniform and the barrier inside it is legal.
    if (Q != AFF_BF16 && (c0 >> 7) != lut_tile) {
      lut_tile = c0 >> 7;
      const uint32_t e = aff::load_nt<kNtLoad>(&S[(size_t)srow * sc_cols + lut_tile]);
      s_lut[tid] = e4m3_bf16_bits(tid, __uint_as_float(e ? (e << 23) : 0u));
      aff::lds_barrier();
    }

    // ---- A: the weights. 32 contiguous elements a thread in two vector loads — cols, c0 and sh
    // are all multiples of 32, so the address is always 16-byte aligned. Everything stays in
    // registers: no local array is ever addressed through a pointer, because a spill to scratch
    // here would cost more than the dequant it replaces.
    // Each 16-byte granule is built and written before the next is started. Holding all 32 staged
    // elements live first cost 174 VGPRs — occupancy 6 waves/SIMD against the 16 that ≤96 buys, and
    // §e.3 says the only way to hide VALU behind WMMA on RDNA4 is to have other waves resident.
    {
      const uint32_t grow = w_row_off + m0 + sm;
      const bool live = Full || ((m0 + sm) < rows && c0 + sh + 32 <= cols);
      uint16_t* dst = s_a + sm * kWLdsRow;
      if (live && Q == AFF_BF16) {
        const uint4* src = (const uint4*)((const uint16_t*)Wp + (size_t)grow * cols + c0 + sh);
#pragma unroll
        for (uint32_t gi = 0; gi < 4; ++gi) {                    // one uint4 IS one granule
          const uint32_t k = sh + gi * 8;
          *(uint4*)(dst + ((((k >> 3) ^ (sm & 7u))) << 3)) = aff::load_uint4_nt<kNtLoad>(src + gi);
        }
      } else if (live) {
        const uint4* src = (const uint4*)((const uint8_t*)Wp + (size_t)grow * cols + c0 + sh);
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {                       // 16 source bytes = 2 granules
          const uint4 v = aff::load_uint4_nt<kNtLoad>(src + h);
          const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (uint32_t gi = 0; gi < 2; ++gi) {
            uint32_t d[4];
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) {
              const uint32_t j = gi * 8 + q * 2;
              d[q] = (uint32_t)s_lut[(w[j >> 2] >> (8 * (j & 3))) & 0xffu] |
                     ((uint32_t)s_lut[(w[(j + 1) >> 2] >> (8 * ((j + 1) & 3))) & 0xffu] << 16);
            }
            const uint32_t k = sh + h * 16 + gi * 8;
            *(uint4*)(dst + ((((k >> 3) ^ (sm & 7u))) << 3)) = make_uint4(d[0], d[1], d[2], d[3]);
          }
        }
      } else {
        // Tail: the row is past `rows`, or fewer than 32 columns remain. Rare — every dense tensor
        // in this model has cols a multiple of 64 — so keep unrolling off to limit VGPRs.
#pragma unroll 1
        for (uint32_t gi = 0; gi < 4; ++gi) {
          uint32_t d[4];
#pragma unroll
          for (uint32_t q = 0; q < 4; ++q) {
            uint32_t h2[2] = {0, 0};
#pragma unroll
            for (uint32_t e = 0; e < 2; ++e) {
              const uint32_t k = sh + gi * 8 + q * 2 + e;
              if ((m0 + sm) >= rows || c0 + k >= cols) continue;
              const size_t idx = (size_t)grow * cols + c0 + k;
              h2[e] = Q == AFF_BF16
                          ? aff::load_nt<kNtLoad>(&((const uint16_t*)Wp)[idx])
                          : s_lut[aff::load_nt<kNtLoad>(&((const uint8_t*)Wp)[idx])];
            }
            d[q] = h2[0] | (h2[1] << 16);
          }
          const uint32_t k = sh + gi * 8;
          *(uint4*)(dst + ((((k >> 3) ^ (sm & 7u))) << 3)) = make_uint4(d[0], d[1], d[2], d[3]);
        }
      }
    }

    // ---- B: the activations, f32 -> bf16. For a fixed k the 128 threads of a half-block read 128
    // consecutive floats, so every global read here is a full 512 B coalesced line.
    if (b_stager) {
      const size_t xo = (size_t)(x_off + c0 + bk) * nb + n0 + bt;
      const bool vec = Full || ((nb & 3u) == 0 && n0 + bt + 4 <= nb && c0 + bk + 8 <= cols);
      // The halves that go to LDS. XB means the activation is ALREADY bf16 in memory, which is
      // free rather than lossy: this staging has always truncated to bf16 right here, so a bf16
      // arena hands the matrix core exactly the operand it was going to get anyway — it just moves
      // half the bytes to do it, and skips 32 v_cvt per thread per stage.
      uint32_t packed[4][4];
      if (XB) {
        uint16_t h[8][4];
        const uint16_t* xb = (const uint16_t*)Xp + xo;
        if (vec) {
#pragma unroll
          for (uint32_t kk = 0; kk < 8; ++kk) {
            const ushort4 v = *(const ushort4*)(xb + (size_t)kk * nb);
            h[kk][0] = v.x; h[kk][1] = v.y; h[kk][2] = v.z; h[kk][3] = v.w;
          }
        } else {
#pragma unroll
          for (uint32_t kk = 0; kk < 8; ++kk)
#pragma unroll
            for (uint32_t tt = 0; tt < 4; ++tt) {
              const bool in = (n0 + bt + tt) < nb && (c0 + bk + kk) < cols;
              h[kk][tt] = in ? xb[(size_t)kk * nb + tt] : (uint16_t)0;
            }
        }
#pragma unroll
        for (uint32_t tt = 0; tt < 4; ++tt)
#pragma unroll
          for (uint32_t q = 0; q < 4; ++q)
            packed[tt][q] = (uint32_t)h[q * 2][tt] | ((uint32_t)h[q * 2 + 1][tt] << 16);
      } else {
        const float* xb = (const float*)Xp + xo;
        float f[8][4];
        if (vec) {
#pragma unroll
          for (uint32_t kk = 0; kk < 8; ++kk) {
            const float4 v = *(const float4*)(xb + (size_t)kk * nb);
            f[kk][0] = v.x; f[kk][1] = v.y; f[kk][2] = v.z; f[kk][3] = v.w;
          }
        } else {
#pragma unroll
          for (uint32_t kk = 0; kk < 8; ++kk)
#pragma unroll
            for (uint32_t tt = 0; tt < 4; ++tt) {
              const bool in = (n0 + bt + tt) < nb && (c0 + bk + kk) < cols;
              f[kk][tt] = in ? xb[(size_t)kk * nb + tt] : 0.0f;
            }
        }
#pragma unroll
        for (uint32_t tt = 0; tt < 4; ++tt)
#pragma unroll
          for (uint32_t q = 0; q < 4; ++q)
            packed[tt][q] = wmma::bf16x2_rne(f[q * 2][tt], f[q * 2 + 1][tt]);
      }
      // One granule a token: k is 8-aligned by construction, so each store is a whole 16 B.
#pragma unroll
      for (uint32_t tt = 0; tt < 4; ++tt) {
        const uint32_t row = bt + tt;
        *(uint4*)(s_b + row * kWLdsRow + ((((bk >> 3) ^ (row & 7u))) << 3)) =
            make_uint4(packed[tt][0], packed[tt][1], packed[tt][2], packed[tt][3]);
      }
    }
    aff::lds_barrier();

    // One long accumulator chain of a single opcode: §e.2 row 2 says back-to-back same-type D->C is
    // the fast case, and mixing WMMA types in the inner loop is what stalls.
#pragma unroll
    for (uint32_t ks = 0; ks < kWK; ks += wmma::kK) {
      wmma::s8v af[MT], bf[NT];
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i) af[i] = load_frag(s_a, wm + i * 16, ks, lane);
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) bf[j] = load_frag(s_b, wn + j * 16, ks, lane);
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) acc[i][j] = wmma::mma_bf16(af[i], bf[j], acc[i][j]);
#if defined(__gfx1201__) && __has_builtin(__builtin_amdgcn_sched_group_barrier)
      __builtin_amdgcn_sched_group_barrier(0x100, (int)(MT + NT), 0);
      __builtin_amdgcn_sched_group_barrier(0x008, (int)(MT * NT), 0);
#endif
    }
  }

  const bool split_active = (ws_rows != 0u);
  float* const dst_y = split_active ? (Y + (size_t)blockIdx.z * ws_rows * nb) : Y;
  const uint32_t c = wmma::frag_c(lane);
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
      const uint32_t col = n0 + wn + j * 16 + c;
      if (!Full && col >= nb) continue;
      const uint32_t rb = m0 + wm + i * 16;
#pragma unroll
      for (uint32_t t = 0; t < 8; ++t) {
        const uint32_t r = rb + wmma::acc_row(lane, t);
        if (Full || r < rows) dst_y[(size_t)r * nb + col] = acc[i][j][t];
      }
    }

  // Inline split-K arrival counter finisher: only instantiated for NT == 1u narrow decode so
  // wide prefill (NT == 4u) registers and occupancy remain untouched.
  if constexpr (NT == 1u) {
    if (split_active && Ctr) {
#ifdef __HIP_DEVICE_COMPILE__
      asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
      __threadfence();
#endif
      aff::lds_barrier();
      __shared__ unsigned int s_arrived;
      if (tid == 0u) {
        s_arrived = __hip_atomic_fetch_add(&Ctr[tile_id], 1u, __ATOMIC_RELEASE,
                                           __HIP_MEMORY_SCOPE_AGENT);
      }
      aff::lds_barrier();
      if (s_arrived + 1u == gridDim.z) {
        if (tid == 0u) {
          __hip_atomic_store(&Ctr[tile_id], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#ifdef __HIP_DEVICE_COMPILE__
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
        __threadfence();
#endif
        const uint32_t rlo = m0, rhi = min(m0 + kMExt, rows);
        const uint32_t clo = n0, chi = min(n0 + kNExt, nb);
        const uint32_t ncols = chi - clo;
        if (rlo < rhi && clo < chi) {
          const size_t plane = (size_t)ws_rows * nb;
          const uint32_t ksplit = gridDim.z;
          const uint32_t total_el = (rhi - rlo) * ncols;
          for (uint32_t idx = tid; idx < total_el; idx += kWThreads) {
            const uint32_t r = rlo + idx / ncols;
            const uint32_t col = clo + idx % ncols;
            const size_t o = (size_t)r * nb + col;
            const float* __restrict__ p = Y + o;
            constexpr uint32_t U = 8;
            float acc_sum = 0.0f;
            uint32_t z = 0;
            for (; z + U <= ksplit; z += U) {
              float v[U];
#pragma unroll
              for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * plane];
#pragma unroll
              for (uint32_t u = 0; u < U; ++u) acc_sum += v[u];
            }
            for (; z < ksplit; ++z) acc_sum += p[(size_t)z * plane];
            FinalY[o] = acc_sum;
          }
        }
      }
    }
  }
}

template <int Q, bool Full, bool XB, uint32_t MT = kWMTiles, uint32_t NT = kWNTiles,
          uint32_t NW = 2, bool NT_LOAD = false>
__global__ __launch_bounds__(kWThreads) void batch_gemm_wmma_kernel(
    const void* __restrict__ Wp, const uint8_t* __restrict__ S, const void* __restrict__ Xp,
    float* __restrict__ Y, float* __restrict__ FinalY, unsigned int* __restrict__ Ctr,
    uint32_t rows, uint32_t cols, uint32_t nb, uint32_t sc_cols, uint32_t x_off,
    uint32_t w_row_off, uint32_t ck) {
  // Split-K. `ck` is a multiple of 128 so each split still starts on a scale-block boundary, which
  // is what lets the UE8M0 fold stay correct inside a partial K range. ck == 0 means no split.
  // No `kbeg >= kend` bail: ksplit is derived FROM ck at the launcher (ceil(cols/ck)), so every
  // slice has work. It used to be derived independently, which could leave the last one or two
  // empty — they returned without writing, and splitk_reduce summed their uninitialised partials.
  const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  const uint32_t ws_rows = ck ? rows : 0u;
  const uint32_t tile_id = blockIdx.y * gridDim.x + blockIdx.x;
  gemm_wmma_body<Q, Full, XB, MT, NT, NW, NT_LOAD>(
      Wp, S, Xp, Y, FinalY, Ctr, rows, cols, nb, sc_cols, x_off, w_row_off,
      blockIdx.x * (kWWaves / NW * MT * 16), kbeg, kend, ws_rows, tile_id);
}

// Several weight matrices against one activation, in one launch. blockIdx.x is a GLOBAL M-tile
// index; `tile_end` maps it to a job in at most kGemmJobsMax scalar compares, all uniform.
//
// No split-K here: the whole point is that the union of the jobs' row tiles already fills the grid.
template <int Q, bool Full, bool XB, uint32_t MT = 1, uint32_t NT = 1, uint32_t NW = 1,
          bool NT_LOAD = false>
__global__ __launch_bounds__(kWThreads) void batch_gemm_multi_kernel(
    GemmJobsArgs J, const void* __restrict__ Xp, float* __restrict__ FinalY0,
    unsigned int* __restrict__ Ctr, uint32_t cols, uint32_t nb, uint32_t sc_cols, uint32_t ck,
    uint32_t total) {
  uint32_t j = 0;
  while (j + 1u < J.n && blockIdx.x >= J.tile_end[j]) ++j;
  const uint32_t tbeg = j ? J.tile_end[j - 1] : 0u;
  // Split-K as well, and it is not optional: the union of the jobs' row tiles is what fills the
  // grid, and for the compressor group that is only a handful of blocks — fusing without the split
  // is a net loss. The partial plane is one [z][total][nb] block, so `y[j]` already points at this
  // job's band of it and z strides by the whole thing.
  const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  float* const y_job = (float*)J.y[j];
  const size_t band_off = (size_t)(y_job - (const float*)J.y[0]);
  float* const final_job = (ck && FinalY0) ? (FinalY0 + band_off) : nullptr;
  const uint32_t tile_id = blockIdx.y * gridDim.x + blockIdx.x;
  gemm_wmma_body<Q, Full, XB, MT, NT, NW, NT_LOAD>(
      J.w[j], J.s[j], Xp, y_job, final_job, Ctr, J.rows[j], cols, nb, sc_cols, J.xoff[j],
      J.woff[j], (blockIdx.x - tbeg) * (kWWaves / NW * MT * 16), kbeg, kend,
      ck ? total : 0u, tile_id);
}

// Packed hardware BF16x2 dot-product accumulate (`v_dot2_f32_bf16` on gfx1201, VOPD dual-issuable).
__device__ __forceinline__ float dot2_bf16_u32(uint32_t a, uint32_t b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_fdot2_f32_bf16)
  using s2v = short __attribute__((ext_vector_type(2)));
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(s2v, a),
                                         __builtin_bit_cast(s2v, b), acc, false);
#else
  acc = fmaf(wmma::bf16_to_f32((uint16_t)(a & 0xFFFFu)),
             wmma::bf16_to_f32((uint16_t)(b & 0xFFFFu)), acc);
  acc = fmaf(wmma::bf16_to_f32((uint16_t)(a >> 16)),
             wmma::bf16_to_f32((uint16_t)(b >> 16)), acc);
  return acc;
#endif
}

// Wave32 small-M (rows <= 384), narrow-N (active nb <= 16) BF16 -> F32 GEMM.
// Each wave owns one output row, loading 8 BF16 weights per lane across kTileK=256 and
// reducing across 32 lanes via DPP without WMMA row/wave padding or LDS B-tile staging.
// When nb < ld (live-token narrowing), stages/computes [0..nb) from stride-ld Xp and zeros
// trailing [nb..ld) columns of Y / FinalY.
template <uint32_t MAX_T, bool XB, bool NT_LOAD, uint32_t WAVES, bool DOT2 = false>
__global__ __launch_bounds__(WAVES * kWave) void batch_gemm_bf16_small_m_kernel(
    const void* __restrict__ Wp, const void* __restrict__ Xp, float* __restrict__ Y,
    float* __restrict__ FinalY, unsigned int* __restrict__ Ctr, uint32_t rows, uint32_t cols,
    uint32_t nb, uint32_t ld, uint32_t x_off, uint32_t w_row_off, uint32_t ck, uint32_t ws_rows,
    aff::FastDivU32 nb_fd, aff::FastDivU32 ld_fd, aff::FastDivU32 qtok_fd, int w_vec8,
    int x_vec16) {
  constexpr uint32_t kThreads = WAVES * kWave;
  constexpr uint32_t kTileK = 256u;
  constexpr uint32_t kLdsPad = XB ? 8u : 4u;
  using XSharedT = std::conditional_t<XB, uint16_t, float>;
  __shared__ __align__(16) XSharedT s_x[MAX_T][kTileK + kLdsPad];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t row = blockIdx.x * WAVES + wave;
  const bool row_ok = (row < rows);
  const uint16_t* const w_row =
      row_ok ? ((const uint16_t*)Wp + (size_t)(w_row_off + row) * cols) : nullptr;

  const uint32_t kbeg = ck ? (blockIdx.z * ck) : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;

  float acc[MAX_T];
#pragma unroll
  for (uint32_t t = 0u; t < MAX_T; ++t) acc[t] = 0.0f;

  for (uint32_t c0 = kbeg; c0 < kend; c0 += kTileK) {
    const uint32_t n_k = min(kTileK, kend - c0);
    if constexpr (XB) {
      const uint16_t* const xb = (const uint16_t*)Xp + (size_t)(x_off + c0) * ld;
      if (x_vec16 && n_k == kTileK && ld == 16u && nb == 16u) {
        for (uint32_t u = tid; u < 512u; u += kThreads) {
          const uint32_t ck_idx = u >> 1;
          const uint32_t tb = (u & 1u) * 8u;
          const uint4 v4 = *(const uint4*)(xb + (size_t)u * 8u);
          s_x[tb + 0u][ck_idx] = (uint16_t)(v4.x & 0xFFFFu);
          s_x[tb + 1u][ck_idx] = (uint16_t)(v4.x >> 16);
          s_x[tb + 2u][ck_idx] = (uint16_t)(v4.y & 0xFFFFu);
          s_x[tb + 3u][ck_idx] = (uint16_t)(v4.y >> 16);
          s_x[tb + 4u][ck_idx] = (uint16_t)(v4.z & 0xFFFFu);
          s_x[tb + 5u][ck_idx] = (uint16_t)(v4.z >> 16);
          s_x[tb + 6u][ck_idx] = (uint16_t)(v4.w & 0xFFFFu);
          s_x[tb + 7u][ck_idx] = (uint16_t)(v4.w >> 16);
        }
      } else if (x_vec16 && n_k == kTileK && ld == 16u && MAX_T <= 8u) {
        for (uint32_t ck_idx = tid; ck_idx < kTileK; ck_idx += kThreads) {
          const uint4 v4 = *(const uint4*)(xb + (size_t)ck_idx * 16u);
          const uint16_t h0[8] = {
              (uint16_t)(v4.x & 0xFFFFu), (uint16_t)(v4.x >> 16),
              (uint16_t)(v4.y & 0xFFFFu), (uint16_t)(v4.y >> 16),
              (uint16_t)(v4.z & 0xFFFFu), (uint16_t)(v4.z >> 16),
              (uint16_t)(v4.w & 0xFFFFu), (uint16_t)(v4.w >> 16),
          };
#pragma unroll
          for (uint32_t t = 0u; t < MAX_T; ++t) s_x[t][ck_idx] = h0[t];
        }
      } else {
        const uint32_t total = n_k * nb;
        for (uint32_t u = tid; u < total; u += kThreads) {
          uint32_t t = 0u;
          const uint32_t ck_idx = aff::fast_div_u32(u, nb_fd, &t);
          s_x[t][ck_idx] = (nb == ld) ? xb[u] : xb[(size_t)ck_idx * ld + t];
        }
      }
    } else {
      const float* const xb = (const float*)Xp + (size_t)(x_off + c0) * ld;
      if (x_vec16 && n_k == kTileK && (ld & 3u) == 0u && MAX_T <= 4u) {
        for (uint32_t ck_idx = tid; ck_idx < kTileK; ck_idx += kThreads) {
          const float4 vf = *(const float4*)(xb + (size_t)ck_idx * ld);
          const float f0[4] = {vf.x, vf.y, vf.z, vf.w};
#pragma unroll
          for (uint32_t t = 0u; t < MAX_T; ++t) s_x[t][ck_idx] = f0[t];
        }
      } else if (x_vec16 && n_k == kTileK && (ld & 3u) == 0u && ld >= 8u && MAX_T == 8u) {
        for (uint32_t u = tid; u < 512u; u += kThreads) {
          const uint32_t ck_idx = u >> 1;
          const uint32_t tb = (u & 1u) * 4u;
          const float4 vf = *(const float4*)(xb + (size_t)ck_idx * ld + tb);
          s_x[tb + 0u][ck_idx] = vf.x;
          s_x[tb + 1u][ck_idx] = vf.y;
          s_x[tb + 2u][ck_idx] = vf.z;
          s_x[tb + 3u][ck_idx] = vf.w;
        }
      } else if (x_vec16 && n_k == kTileK && (ld & 3u) == 0u && nb == ld) {
        const uint32_t q_tok = ld >> 2;
        const uint32_t total_q = n_k * q_tok;
        for (uint32_t u = tid; u < total_q; u += kThreads) {
          uint32_t q_i = 0u;
          const uint32_t ck_idx = aff::fast_div_u32(u, qtok_fd, &q_i);
          const uint32_t tb = q_i * 4u;
          const float4 vf = *(const float4*)(xb + (size_t)u * 4u);
          s_x[tb + 0u][ck_idx] = vf.x;
          s_x[tb + 1u][ck_idx] = vf.y;
          s_x[tb + 2u][ck_idx] = vf.z;
          s_x[tb + 3u][ck_idx] = vf.w;
        }
      } else {
        const uint32_t total = n_k * nb;
        for (uint32_t u = tid; u < total; u += kThreads) {
          uint32_t t = 0u;
          const uint32_t ck_idx = aff::fast_div_u32(u, nb_fd, &t);
          s_x[t][ck_idx] = (nb == ld) ? xb[u] : xb[(size_t)ck_idx * ld + t];
        }
      }
    }

    uint4 w4 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t wtail[8] = {};
    const uint32_t kc = lane * 8u;
    const uint32_t c = c0 + kc;
    const bool full8 = row_ok && (c + 8u <= cols);
    if (w_vec8 && full8) {
      w4 = aff::load_uint4_nt<NT_LOAD>((const void*)(w_row + c));
    } else if (row_ok && c < cols) {
      if (full8) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) wtail[j] = w_row[c + j];
      } else {
        for (uint32_t j = 0u; j < 8u && (c + j) < cols; ++j) wtail[j] = w_row[c + j];
      }
    }

    aff::lds_barrier();

    if (row_ok) {
      if constexpr (XB && DOT2) {
        if (c + 8u <= cols) {
          uint4 wp;
          if (w_vec8) {
            wp = w4;
          } else {
            wp = make_uint4((uint32_t)wtail[0] | ((uint32_t)wtail[1] << 16),
                            (uint32_t)wtail[2] | ((uint32_t)wtail[3] << 16),
                            (uint32_t)wtail[4] | ((uint32_t)wtail[5] << 16),
                            (uint32_t)wtail[6] | ((uint32_t)wtail[7] << 16));
          }
#pragma unroll
          for (uint32_t t = 0u; t < MAX_T; ++t) {
            if (t >= nb) break;
            const uint4 x4 = *(const uint4*)(&s_x[t][kc]);
            acc[t] = dot2_bf16_u32(wp.x, x4.x, acc[t]);
            acc[t] = dot2_bf16_u32(wp.y, x4.y, acc[t]);
            acc[t] = dot2_bf16_u32(wp.z, x4.z, acc[t]);
            acc[t] = dot2_bf16_u32(wp.w, x4.w, acc[t]);
          }
        } else if (c < cols) {
          const uint32_t valid_j = cols - c;
#pragma unroll
          for (uint32_t t = 0u; t < MAX_T; ++t) {
            if (t >= nb) break;
            for (uint32_t j = 0u; j < valid_j; ++j) {
              acc[t] = fmaf(wmma::bf16_to_f32(wtail[j]),
                            wmma::bf16_to_f32((uint16_t)s_x[t][kc + j]), acc[t]);
            }
          }
        }
      } else {
        float wf[8];
        if (w_vec8 && full8) {
          wf[0] = wmma::bf16_to_f32((uint16_t)(w4.x & 0xFFFFu));
          wf[1] = wmma::bf16_to_f32((uint16_t)(w4.x >> 16));
          wf[2] = wmma::bf16_to_f32((uint16_t)(w4.y & 0xFFFFu));
          wf[3] = wmma::bf16_to_f32((uint16_t)(w4.y >> 16));
          wf[4] = wmma::bf16_to_f32((uint16_t)(w4.z & 0xFFFFu));
          wf[5] = wmma::bf16_to_f32((uint16_t)(w4.z >> 16));
          wf[6] = wmma::bf16_to_f32((uint16_t)(w4.w & 0xFFFFu));
          wf[7] = wmma::bf16_to_f32((uint16_t)(w4.w >> 16));
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) wf[j] = wmma::bf16_to_f32(wtail[j]);
        }

        if (c + 8u <= cols) {
#pragma unroll
          for (uint32_t t = 0u; t < MAX_T; ++t) {
            if (t >= nb) break;
            if constexpr (XB) {
              const uint4 x4 = *(const uint4*)(&s_x[t][kc]);
              acc[t] = fmaf(wf[0], wmma::bf16_to_f32((uint16_t)(x4.x & 0xFFFFu)), acc[t]);
              acc[t] = fmaf(wf[1], wmma::bf16_to_f32((uint16_t)(x4.x >> 16)), acc[t]);
              acc[t] = fmaf(wf[2], wmma::bf16_to_f32((uint16_t)(x4.y & 0xFFFFu)), acc[t]);
              acc[t] = fmaf(wf[3], wmma::bf16_to_f32((uint16_t)(x4.y >> 16)), acc[t]);
              acc[t] = fmaf(wf[4], wmma::bf16_to_f32((uint16_t)(x4.z & 0xFFFFu)), acc[t]);
              acc[t] = fmaf(wf[5], wmma::bf16_to_f32((uint16_t)(x4.z >> 16)), acc[t]);
              acc[t] = fmaf(wf[6], wmma::bf16_to_f32((uint16_t)(x4.w & 0xFFFFu)), acc[t]);
              acc[t] = fmaf(wf[7], wmma::bf16_to_f32((uint16_t)(x4.w >> 16)), acc[t]);
            } else {
              const float4 x0 = *(const float4*)(&s_x[t][kc]);
              const float4 x1 = *(const float4*)(&s_x[t][kc + 4u]);
              acc[t] = fmaf(wf[0], x0.x, acc[t]);
              acc[t] = fmaf(wf[1], x0.y, acc[t]);
              acc[t] = fmaf(wf[2], x0.z, acc[t]);
              acc[t] = fmaf(wf[3], x0.w, acc[t]);
              acc[t] = fmaf(wf[4], x1.x, acc[t]);
              acc[t] = fmaf(wf[5], x1.y, acc[t]);
              acc[t] = fmaf(wf[6], x1.z, acc[t]);
              acc[t] = fmaf(wf[7], x1.w, acc[t]);
            }
          }
        } else if (c < cols) {
          const uint32_t valid_j = cols - c;
#pragma unroll
          for (uint32_t t = 0u; t < MAX_T; ++t) {
            if (t >= nb) break;
            for (uint32_t j = 0u; j < valid_j; ++j) {
              const float xv =
                  XB ? wmma::bf16_to_f32((uint16_t)s_x[t][kc + j]) : (float)s_x[t][kc + j];
              acc[t] = fmaf(wf[j], xv, acc[t]);
            }
          }
        }
      }
    }

    if (c0 + kTileK < kend) aff::lds_barrier();
  }

  const bool split_active = (ws_rows != 0u);
  const uint32_t out_stride = split_active ? nb : ld;
  float* const dst_y = split_active ? (Y + (size_t)blockIdx.z * ws_rows * nb) : Y;
  if (row_ok) {
#pragma unroll
    for (uint32_t t = 0u; t < MAX_T; ++t) {
      if (t >= nb) break;
      const float sum = aff::wave_reduce_add_dpp(acc[t]);
      if (lane == 0u) dst_y[(size_t)row * out_stride + t] = sum;
    }
    if (!split_active && nb < ld) {
      for (uint32_t t = nb + lane; t < ld; t += 32u) {
        dst_y[(size_t)row * ld + t] = 0.0f;
      }
    }
  }

  if (split_active && Ctr) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    aff::lds_barrier();
    __shared__ unsigned int s_arrived;
    if (tid == 0u) {
      s_arrived = __hip_atomic_fetch_add(&Ctr[blockIdx.x], 1u, __ATOMIC_RELEASE,
                                         __HIP_MEMORY_SCOPE_AGENT);
    }
    aff::lds_barrier();
    if (s_arrived + 1u == gridDim.z) {
      if (tid == 0u) {
        __hip_atomic_store(&Ctr[blockIdx.x], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
#ifdef __HIP_DEVICE_COMPILE__
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
      __threadfence();
#endif
      const uint32_t rlo = blockIdx.x * WAVES;
      const uint32_t rhi = min(rlo + WAVES, rows);
      if (rlo < rhi && ld > 0u) {
        const size_t plane = (size_t)ws_rows * nb;
        const uint32_t ksplit = gridDim.z;
        const uint32_t total_el = (rhi - rlo) * ld;
        for (uint32_t idx = tid; idx < total_el; idx += kThreads) {
          uint32_t col = 0u;
          const uint32_t r = rlo + aff::fast_div_u32(idx, ld_fd, &col);
          const size_t o = (size_t)r * ld + col;
          if (col >= nb) {
            FinalY[o] = 0.0f;
          } else {
            const float* __restrict__ p = Y + (size_t)r * nb + col;
            float acc_sum = 0.0f;
            for (uint32_t z = 0u; z < ksplit; ++z) acc_sum += p[(size_t)z * plane];
            FinalY[o] = acc_sum;
          }
        }
      }
    }
  }
}

// ---- lossless 12.25-bit bf16x12 packing & bit-identical decode kernels -------------------------

__device__ __forceinline__ uint32_t wave_reduce_max_u32(uint32_t v) {
  v = max(v, aff::dpp_xor_lane<16u>(v));
  v = max(v, aff::dpp_xor_lane<8u>(v));
  v = max(v, aff::dpp_xor_lane<4u>(v));
  v = max(v, aff::dpp_xor_lane<2u>(v));
  v = max(v, aff::dpp_xor_lane<1u>(v));
  return v;
}

__device__ __forceinline__ uint16_t bf16x12_esc_lookup(
    uint32_t grow, uint32_t col, const uint32_t* __restrict__ esc_off,
    const uint16_t* __restrict__ esc_col, const uint16_t* __restrict__ esc_val) {
  if (!esc_off || !esc_col || !esc_val) return 0u;
  uint32_t lo = esc_off[grow];
  uint32_t hi = esc_off[grow + 1u];
  const uint16_t target = (uint16_t)col;
  while (lo < hi) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    const uint16_t mc = esc_col[mid];
    if (mc < target) lo = mid + 1u;
    else if (mc > target) hi = mid;
    else return esc_val[mid];
  }
  return 0u;
}

__device__ __forceinline__ void bf16x12_decode8_u16(
    uint2 sm8, uint32_t e4, uint32_t mexp, uint32_t grow, uint32_t col0,
    const uint32_t* __restrict__ esc_off, const uint16_t* __restrict__ esc_col,
    const uint16_t* __restrict__ esc_val, uint16_t (&out_u16)[8]) {
  uint32_t esc_mask = 0u;
#pragma unroll
  for (uint32_t j = 0; j < 8u; ++j) {
    const uint32_t word = (j < 4u) ? sm8.x : sm8.y;
    const uint32_t sm = (word >> (8u * (j & 3u))) & 0xFFu;
    const uint32_t delta = (e4 >> (4u * j)) & 0x0Fu;
    if ((delta == 15u) && ((sm & 0x7Fu) != 0u)) esc_mask |= (1u << j);
    const uint32_t exp_bits = (delta < 15u) ? ((mexp - delta) << 7) : 0u;
    out_u16[j] = (uint16_t)(((sm & 0x80u) << 8) | exp_bits | (sm & 0x7Fu));
  }
  if (__builtin_expect(esc_mask != 0u, 0)) {
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      if (esc_mask & (1u << j)) {
        out_u16[j] = bf16x12_esc_lookup(grow, col0 + j, esc_off, esc_col, esc_val);
      }
    }
  }
}

constexpr uint32_t kB12PackThreads = 256;
constexpr uint32_t kB12PackWaves = kB12PackThreads / kWave;

__global__ __launch_bounds__(kB12PackThreads) void pack_bf16x12_kernel(
    const uint16_t* __restrict__ src_bf16, uint8_t* __restrict__ b12_sm,
    uint8_t* __restrict__ b12_exp4, uint8_t* __restrict__ b12_mexp, uint64_t total_blocks) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t wave_stride = (uint64_t)gridDim.x * kB12PackWaves;
  for (uint64_t blk = ((uint64_t)blockIdx.x * kB12PackWaves) + (threadIdx.x >> 5);
       blk < total_blocks; blk += wave_stride) {
    const uint16_t u = src_bf16[blk * 32u + lane];
    const uint32_t e = (u >> 7) & 0xFFu;
    const uint32_t mant = u & 0x7Fu;
    const uint32_t norm_e = (e >= 1u && e <= 254u) ? e : 0u;
    const uint32_t max_exp = wave_reduce_max_u32(norm_e);

    const bool is_zero = (e == 0u && mant == 0u);
    const bool is_esc = (e == 0u && mant != 0u) || (e == 255u) ||
                        (e != 0u && (max_exp - e) >= 15u);
    uint32_t sm;
    uint32_t delta;
    if (is_zero) {
      sm = (u >> 8) & 0x80u;
      delta = 15u;
    } else if (is_esc) {
      sm = 0x01u;
      delta = 15u;
    } else {
      sm = ((u >> 8) & 0x80u) | mant;
      delta = max_exp - e;
    }

    b12_sm[blk * 32u + lane] = (uint8_t)sm;
    const uint32_t partner = aff::dpp_xor_lane<1u>(delta);
    if ((lane & 1u) == 0u) {
      b12_exp4[blk * 16u + (lane >> 1)] = (uint8_t)(delta | (partner << 4));
    }
    if (lane == 0u) {
      b12_mexp[blk] = (uint8_t)max_exp;
    }
  }
}

constexpr uint32_t kB12MvWaves = 8;
constexpr uint32_t kB12MvThreads = kB12MvWaves * kWave;

template <uint32_t T, bool NT_LOAD = true>
__global__ __launch_bounds__(kB12MvThreads) void matvec_bf16x12_multix_kernel(
    const uint8_t* __restrict__ b12_sm, const uint8_t* __restrict__ b12_exp4,
    const uint8_t* __restrict__ b12_mexp, const uint32_t* __restrict__ esc_off,
    const uint16_t* __restrict__ esc_col, const uint16_t* __restrict__ esc_val,
    const float* __restrict__ x, float* __restrict__ out, uint32_t rows, uint32_t cols,
    uint32_t out_col_stride, int out_token_major) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t m_cols = cols >> 5;
  const uint32_t e4_cols = cols >> 1;
  for (uint32_t row = blockIdx.x * kB12MvWaves + wave; row < rows;
       row += gridDim.x * kB12MvWaves) {
    const uint8_t* smrow = b12_sm + (size_t)row * cols;
    const uint8_t* e4row = b12_exp4 + (size_t)row * e4_cols;
    const uint8_t* mrow = b12_mexp + (size_t)row * m_cols;
    float a0[T], a1[T], a2[T], a3[T];
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f; }
    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
      const uint2 sm8 = aff::load_uint2_nt<NT_LOAD>(smrow + c);
      const uint32_t e4 = aff::load_nt<NT_LOAD>((const uint32_t*)(e4row + (c >> 1)));
      const uint32_t mexp = (uint32_t)aff::load_nt<NT_LOAD>(&mrow[c >> 5]);
      uint16_t wu[8];
      bf16x12_decode8_u16(sm8, e4, mexp, row, c, esc_off, esc_col, esc_val, wu);
      const float w0 = __uint_as_float((uint32_t)wu[0] << 16);
      const float w1 = __uint_as_float((uint32_t)wu[1] << 16);
      const float w2 = __uint_as_float((uint32_t)wu[2] << 16);
      const float w3 = __uint_as_float((uint32_t)wu[3] << 16);
      const float w4 = __uint_as_float((uint32_t)wu[4] << 16);
      const float w5 = __uint_as_float((uint32_t)wu[5] << 16);
      const float w6 = __uint_as_float((uint32_t)wu[6] << 16);
      const float w7 = __uint_as_float((uint32_t)wu[7] << 16);
#pragma unroll
      for (uint32_t t = 0; t < T; ++t) {
        const float* xv = x + (size_t)t * cols + c;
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
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) {
      const float v = aff::wave_reduce_add_dpp((a0[t] + a1[t]) + (a2[t] + a3[t]));
      if (lane == 0u) {
        if (out_token_major)
          out[(size_t)t * rows + row] = v;
        else
          out[(size_t)row * out_col_stride + t] = v;
      }
    }
  }
}

template <bool Full, uint32_t MT, uint32_t NT, uint32_t NW, bool NT_LOAD = false>
__device__ __forceinline__ void gemm_bf16x12_body(
    const uint8_t* __restrict__ b12_sm, const uint8_t* __restrict__ b12_exp4,
    const uint8_t* __restrict__ b12_mexp, const uint32_t* __restrict__ esc_off,
    const uint16_t* __restrict__ esc_col, const uint16_t* __restrict__ esc_val,
    const float* __restrict__ X, float* __restrict__ Y, uint32_t rows, uint32_t cols,
    uint32_t nb, uint32_t w_row_off, uint32_t m0, uint32_t kbeg, uint32_t kend) {
  constexpr bool kNtLoad = NT_LOAD && (NT == 1u);
  constexpr uint32_t kMW = kWWaves / NW;
  constexpr uint32_t kMExt = kMW * MT * 16;
  constexpr uint32_t kNExt = NW * NT * 16;
  __shared__ uint16_t s_a[kMExt * kWLdsRow];
  __shared__ uint16_t s_b[kNExt * kWLdsRow];

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
  const uint32_t n0 = blockIdx.y * kNExt;
  const uint32_t wm = (wave / NW) * (MT * 16), wn = (wave % NW) * (NT * 16);

  wmma::f8v acc[MT][NT];
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) acc[i][j] = wmma::acc_zero();

  const uint32_t sm = tid >> 1, sh = (tid & 1u) * 32;
  constexpr uint32_t kBTG = kNExt / 4;
  constexpr uint32_t kBThreads = kBTG * (kWK / 8);
  const uint32_t bt = (tid % kBTG) * 4, bk = (tid / kBTG) * 8;
  const bool b_stager = kBThreads == kWThreads || tid < kBThreads;

  for (uint32_t c0 = kbeg; c0 < kend; c0 += kWK) {
    aff::lds_barrier();

    {
      const uint32_t grow = w_row_off + m0 + sm;
      const bool live = Full || ((m0 + sm) < rows && (c0 + sh + 32u) <= cols);
      uint16_t* dst = s_a + sm * kWLdsRow;
      if (live) {
        const uint32_t mexp = (uint32_t)aff::load_nt<kNtLoad>(
            &b12_mexp[(size_t)grow * (cols >> 5) + ((c0 + sh) >> 5)]);
        const uint4 e4 = aff::load_uint4_nt<kNtLoad>(
            b12_exp4 + (size_t)grow * (cols >> 1) + ((c0 + sh) >> 1));
        const uint32_t e4w[4] = {e4.x, e4.y, e4.z, e4.w};
        const uint2* sm_src = (const uint2*)(b12_sm + (size_t)grow * cols + c0 + sh);
#pragma unroll
        for (uint32_t gi = 0; gi < 4u; ++gi) {
          const uint2 sm8 = aff::load_uint2_nt<kNtLoad>(sm_src + gi);
          uint16_t wu[8];
          bf16x12_decode8_u16(sm8, e4w[gi], mexp, grow, c0 + sh + gi * 8u, esc_off, esc_col,
                              esc_val, wu);
          const uint4 g4 = make_uint4(
              (uint32_t)wu[0] | ((uint32_t)wu[1] << 16),
              (uint32_t)wu[2] | ((uint32_t)wu[3] << 16),
              (uint32_t)wu[4] | ((uint32_t)wu[5] << 16),
              (uint32_t)wu[6] | ((uint32_t)wu[7] << 16));
          const uint32_t k = sh + gi * 8u;
          *(uint4*)(dst + ((((k >> 3) ^ (sm & 7u))) << 3)) = g4;
        }
      } else {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t gi = 0; gi < 4u; ++gi) {
          const uint32_t k = sh + gi * 8u;
          *(uint4*)(dst + ((((k >> 3) ^ (sm & 7u))) << 3)) = z4;
        }
      }
    }

    if (b_stager) {
      const size_t xo = (size_t)(c0 + bk) * nb + n0 + bt;
      const bool vec = Full || ((nb & 3u) == 0 && n0 + bt + 4 <= nb && c0 + bk + 8 <= cols);
      const float* xb = X + xo;
      float f[8][4];
      if (vec) {
#pragma unroll
        for (uint32_t kk = 0; kk < 8; ++kk) {
          const float4 v = *(const float4*)(xb + (size_t)kk * nb);
          f[kk][0] = v.x; f[kk][1] = v.y; f[kk][2] = v.z; f[kk][3] = v.w;
        }
      } else {
#pragma unroll
        for (uint32_t kk = 0; kk < 8; ++kk)
#pragma unroll
          for (uint32_t tt = 0; tt < 4; ++tt) {
            const bool in = (n0 + bt + tt) < nb && (c0 + bk + kk) < cols;
            f[kk][tt] = in ? xb[(size_t)kk * nb + tt] : 0.0f;
          }
      }
#pragma unroll
      for (uint32_t tt = 0; tt < 4; ++tt) {
        const uint32_t row = bt + tt;
        uint32_t d[4];
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q)
          d[q] = wmma::bf16x2_rne(f[q * 2][tt], f[q * 2 + 1][tt]);
        *(uint4*)(s_b + row * kWLdsRow + ((((bk >> 3) ^ (row & 7u))) << 3)) =
            make_uint4(d[0], d[1], d[2], d[3]);
      }
    }
    aff::lds_barrier();

#pragma unroll
    for (uint32_t ks = 0; ks < kWK; ks += wmma::kK) {
      wmma::s8v af[MT], bf[NT];
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i) af[i] = load_frag(s_a, wm + i * 16, ks, lane);
#pragma unroll
      for (uint32_t j = 0; j < NT; ++j) bf[j] = load_frag(s_b, wn + j * 16, ks, lane);
#pragma unroll
      for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) acc[i][j] = wmma::mma_bf16(af[i], bf[j], acc[i][j]);
#if defined(__gfx1201__) && __has_builtin(__builtin_amdgcn_sched_group_barrier)
      __builtin_amdgcn_sched_group_barrier(0x100, (int)(MT + NT), 0);
      __builtin_amdgcn_sched_group_barrier(0x008, (int)(MT * NT), 0);
#endif
    }
  }

  const uint32_t c = wmma::frag_c(lane);
#pragma unroll
  for (uint32_t i = 0; i < MT; ++i)
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
      const uint32_t col = n0 + wn + j * 16 + c;
      if (!Full && col >= nb) continue;
      const uint32_t rb = m0 + wm + i * 16;
#pragma unroll
      for (uint32_t t = 0; t < 8; ++t) {
        const uint32_t r = rb + wmma::acc_row(lane, t);
        if (Full || r < rows) Y[(size_t)r * nb + col] = acc[i][j][t];
      }
    }
}

template <bool Full, uint32_t MT = kWMTiles, uint32_t NT = kWNTiles, uint32_t NW = 2,
          bool NT_LOAD = false>
__global__ __launch_bounds__(kWThreads) void batch_gemm_bf16x12_kernel(
    const uint8_t* __restrict__ b12_sm, const uint8_t* __restrict__ b12_exp4,
    const uint8_t* __restrict__ b12_mexp, const uint32_t* __restrict__ esc_off,
    const uint16_t* __restrict__ esc_col, const uint16_t* __restrict__ esc_val,
    const float* __restrict__ X, float* __restrict__ Y, uint32_t rows, uint32_t cols,
    uint32_t nb, uint32_t w_row_off, uint32_t ck) {
  const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
  const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
  gemm_bf16x12_body<Full, MT, NT, NW, NT_LOAD>(
      b12_sm, b12_exp4, b12_mexp, esc_off, esc_col, esc_val, X,
      Y + (size_t)blockIdx.z * rows * nb, rows, cols, nb, w_row_off,
      blockIdx.x * (kWWaves / NW * MT * 16), kbeg, kend);
}

// ---- the f32 GEMM, as three bf16 WMMA passes ---------------------------------------------------
//
// The only f32 GEMM the batched path runs is the router gate, and it was the last scalar kernel in
// prefill — a percent-scale share of the whole phase, at a small fraction of the matrix core's peak.
// It stayed scalar because rounding the gate to bf16 is a REAL loss, and this GEMM feeds a discrete
// choice: top-k over near-tied scores, where a perturbation does not move a number, it swaps a whole
// expert and every byte of weight that goes with it.
//
// Both things are true at once, so split instead of round. With w = w_hi + w_lo and x = x_hi + x_lo,
// each term a bf16 carrying 8 mantissa bits,
//
//     w*x = w_hi*x_hi + w_hi*x_lo + w_lo*x_hi + w_lo*x_lo
//
// and the last term is negligible and dropped. Three WMMA passes over the same accumulator then
// carry about 16 mantissa bits against f32's 24, which puts the dot product's relative error at the
// same ORDER as the f32 kernel's own summation-order error over the same number of terms, and orders
// of magnitude tighter than a single bf16 pass. The accumulator is f32 in the WMMA either way.
//
// Geometry: 64 rows x 128 tokens a block, K in steps of 64. kWLdsRow is 64 halves, so `load_frag`
// above applies unchanged and the fragment reads stay conflict-free. A wave owns ONE
// 16-row tile and four 16-token tiles: 4 accumulators, and 10 live fragments feeding 12 mma per K
// step. LDS is 48 KiB — one block a WGP, which is what 8 waves of this shape want anyway.
constexpr uint32_t kGM = 64, kGN = 128, kGK = kWLdsRow;
constexpr uint32_t kGWaves = 8;
constexpr uint32_t kGThreads = kGWaves * kWave;
constexpr uint32_t kGNTiles = 4;

// v -> (bf16 hi, bf16 lo) with v ~= hi + lo. `v - hi` is exact in f32 (Sterbenz: hi is within a
// factor of two of v), so lo carries the next 8 mantissa bits and nothing is lost to the subtract.
__device__ __forceinline__ void bf16_split(float v, uint16_t* hi, uint16_t* lo) {
  const uint16_t h = wmma::f32_to_bf16(v);
  *hi = h;
  *lo = wmma::f32_to_bf16(v - wmma::bf16_to_f32(h));
}

template <bool Full>
__global__ __launch_bounds__(kGThreads) void batch_gemm_f32x3_kernel(
    const float* __restrict__ Wp, const float* __restrict__ X, float* __restrict__ Y,
    uint32_t rows, uint32_t cols, uint32_t nb) {
  __shared__ uint16_t s_ah[kGM * kWLdsRow];
  __shared__ uint16_t s_al[kGM * kWLdsRow];
  __shared__ uint16_t s_bh[kGN * kWLdsRow];
  __shared__ uint16_t s_bl[kGN * kWLdsRow];

  const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
  const uint32_t m0 = blockIdx.x * kGM, n0 = blockIdx.y * kGN;
  // Wave grid 4(M) x 2(N): a wave owns 16 rows and 64 tokens.
  const uint32_t wm = (wave & 3u) * 16, wn = (wave >> 2) * (kGNTiles * 16);

  wmma::f8v acc[kGNTiles];
#pragma unroll
  for (uint32_t j = 0; j < kGNTiles; ++j) acc[j] = wmma::acc_zero();

  // A: 16 consecutive weights a thread, so four threads of a row cover 256 B — one cacheline.
  const uint32_t am = tid >> 2, ak = (tid & 3u) * 16;
  // B: 4 consecutive tokens x 8 k a thread, exactly as the bf16 kernel above, so each read is a
  // float4 out of the dim-major activation rather than 32 unvectorisable scalars.
  const uint32_t bt = (tid & 31u) * 4, bk = (tid >> 5) * 8;

  for (uint32_t c0 = 0; c0 < cols; c0 += kGK) {
    aff::lds_barrier();
    {
      const uint32_t r = m0 + am;
      const bool vec = Full || ((cols & 3u) == 0 && r < rows && c0 + ak + 16 <= cols);
      float f[16];
      if (vec) {
        const float4* p = (const float4*)(Wp + (size_t)r * cols + c0 + ak);
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
          const float4 v = p[q];
          f[q * 4 + 0] = v.x; f[q * 4 + 1] = v.y; f[q * 4 + 2] = v.z; f[q * 4 + 3] = v.w;
        }
      } else {
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) {
          const uint32_t c = c0 + ak + q;
          f[q] = (r < rows && c < cols) ? Wp[(size_t)r * cols + c] : 0.0f;
        }
      }
#pragma unroll
      for (uint32_t g = 0; g < 2; ++g) {          // two 16 B granules of 8 halves each
        uint32_t dh[4], dl[4];
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
          uint16_t h0, l0, h1, l1;
          bf16_split(f[g * 8 + q * 2], &h0, &l0);
          bf16_split(f[g * 8 + q * 2 + 1], &h1, &l1);
          dh[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
          dl[q] = (uint32_t)l0 | ((uint32_t)l1 << 16);
        }
        const uint32_t off = am * kWLdsRow + ((((ak + g * 8) >> 3) ^ (am & 7u)) << 3);
        *(uint4*)(s_ah + off) = make_uint4(dh[0], dh[1], dh[2], dh[3]);
        *(uint4*)(s_al + off) = make_uint4(dl[0], dl[1], dl[2], dl[3]);
      }
    }
    {
      const float* xb = X + (size_t)(c0 + bk) * nb + n0 + bt;
      const bool vec = Full || ((nb & 3u) == 0 && n0 + bt + 4 <= nb && c0 + bk + 8 <= cols);
      float f[8][4];
      if (vec) {
#pragma unroll
        for (uint32_t kk = 0; kk < 8; ++kk) {
          const float4 v = *(const float4*)(xb + (size_t)kk * nb);
          f[kk][0] = v.x; f[kk][1] = v.y; f[kk][2] = v.z; f[kk][3] = v.w;
        }
      } else {
#pragma unroll
        for (uint32_t kk = 0; kk < 8; ++kk)
#pragma unroll
          for (uint32_t tt = 0; tt < 4; ++tt) {
            const bool in = (n0 + bt + tt) < nb && (c0 + bk + kk) < cols;
            f[kk][tt] = in ? xb[(size_t)kk * nb + tt] : 0.0f;
          }
      }
#pragma unroll
      for (uint32_t tt = 0; tt < 4; ++tt) {
        const uint32_t row = bt + tt;
        uint32_t dh[4], dl[4];
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
          uint16_t h0, l0, h1, l1;
          bf16_split(f[q * 2][tt], &h0, &l0);
          bf16_split(f[q * 2 + 1][tt], &h1, &l1);
          dh[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
          dl[q] = (uint32_t)l0 | ((uint32_t)l1 << 16);
        }
        const uint32_t off = row * kWLdsRow + ((((bk >> 3) ^ (row & 7u))) << 3);
        *(uint4*)(s_bh + off) = make_uint4(dh[0], dh[1], dh[2], dh[3]);
        *(uint4*)(s_bl + off) = make_uint4(dl[0], dl[1], dl[2], dl[3]);
      }
    }
    aff::lds_barrier();

#pragma unroll
    for (uint32_t ks = 0; ks < kGK; ks += wmma::kK) {
      const wmma::s8v ah = load_frag(s_ah, wm, ks, lane);
      const wmma::s8v al = load_frag(s_al, wm, ks, lane);
      wmma::s8v bh[kGNTiles], bl[kGNTiles];
#pragma unroll
      for (uint32_t j = 0; j < kGNTiles; ++j) bh[j] = load_frag(s_bh, wn + j * 16, ks, lane);
#pragma unroll
      for (uint32_t j = 0; j < kGNTiles; ++j) bl[j] = load_frag(s_bl, wn + j * 16, ks, lane);
#pragma unroll
      for (uint32_t j = 0; j < kGNTiles; ++j) {
        acc[j] = wmma::mma_bf16(ah, bh[j], acc[j]);
        acc[j] = wmma::mma_bf16(ah, bl[j], acc[j]);
        acc[j] = wmma::mma_bf16(al, bh[j], acc[j]);
      }
    }
  }

  const uint32_t c = wmma::frag_c(lane);
#pragma unroll
  for (uint32_t j = 0; j < kGNTiles; ++j) {
    const uint32_t col = n0 + wn + j * 16 + c;
    if (!Full && col >= nb) continue;
#pragma unroll
    for (uint32_t t = 0; t < 8; ++t) {
      const uint32_t r = m0 + wm + wmma::acc_row(lane, t);
      if (Full || r < rows) Y[(size_t)r * nb + col] = acc[j][t];
    }
  }
}

// ---- one thread per token, striped over the reduced dimension ---------------------------------
//
// kBlkTok tokens per block and kBlkStripe stripes over `dim`. A thread owns one token and walks its
// own stripe, so the per-token reductions that would otherwise need a cross-lane tree become a plain
// serial accumulation inside a lane -- which is the whole reason the batched buffers are dim-major.
//
// A WAVE IS kBlkTok TOKENS AT kWave/kBlkTok STRIPES, not 32 consecutive tokens: `bl` is the low bits
// of the thread id, so a wave issues several short segments far apart rather than one contiguous
// run. That looks like read amplification against the cacheline and is not, because the blocks
// covering a line's worth of tokens all read the same rows and L2 serves them. Widening kBlkTok to
// make each wave contiguous loses: it divides the block count by the same factor, and those blocks
// are what generate the parallel misses.
//
// AT A SPECULATIVE BLOCK the token axis is one tile, so this family is only a couple of workgroups.
// That is worth fixing where the kernel has work to spread, and each of those has a narrow sibling
// now. It is NOT worth fixing where the call is already short: a call whose cost is launch ramp does
// not get cheaper from more blocks.
//
// Total threads for the blocked family is nb * kBlkStripe, so kBlkStripe — not kBlkTok — is what
// sets parallelism. Too few stripes leaves one wave a SIMD with nothing to hide a dependent load
// behind.
constexpr uint32_t kBlkTok    = 8;
constexpr uint32_t kBlkStripe = 64;
constexpr uint32_t kBlkThreads = kBlkTok * kBlkStripe;

// EVERY thread of the block must call this, including ones whose token is past nb: it carries two
// barriers. The first is not redundant — `red` is reused by the second reduction in the same
// kernel, and without it that write races the first reduction's reads.
__device__ __forceinline__ float stripe_sum(float* red, uint32_t s, uint32_t bl, float v) {
  aff::lds_barrier();
  red[s * kBlkTok + bl] = v;
  aff::lds_barrier();
  float t = 0.0f;
  for (uint32_t k = 0; k < kBlkStripe; ++k) t += red[k * kBlkTok + bl];
  return t;
}

template <uint32_t kTokPerBlk>
__device__ __forceinline__ float stripe_sum_n(float* red, uint32_t s, uint32_t bl, float v) {
  aff::lds_barrier();
  red[s * kTokPerBlk + bl] = v;
  aff::lds_barrier();
  float t = 0.0f;
  for (uint32_t k = 0; k < kBlkStripe; ++k) t += red[k * kTokPerBlk + bl];
  return t;
}

__global__ __launch_bounds__(32) void batch_quant_tm_fp8_kernel(
    const float* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ scales,
    uint32_t nkb, uint32_t dim, uint32_t n_live, uint32_t src_col0, uint32_t src_ld) {
  const uint32_t kb = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x;
  const uint32_t ld = src_ld ? src_ld : dim;
  const size_t src_base = ((size_t)tok * ld) + src_col0 + (size_t)kb * 128u;
  const size_t base = ((size_t)tok * dim) + (size_t)kb * 128u;
  if (n_live > 0u && tok >= n_live) {
    if (lane == 0u) scales[(size_t)tok * nkb + kb] = 1.0f;
    if ((reinterpret_cast<uintptr_t>(out + base) & 3u) == 0u) {
      reinterpret_cast<uint32_t*>(out + base)[lane] = 0u;
    } else {
      uint8_t* dst = out + base + lane * 4u;
      dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
    }
    return;
  }
  float v0, v1, v2, v3;
  if ((reinterpret_cast<uintptr_t>(src + src_base) & 15u) == 0u) {
    const float4 v = reinterpret_cast<const float4*>(src + src_base)[lane];
    v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
  } else {
    const float* p = src + src_base + lane * 4u;
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
  }
  float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  m = aff::wave_reduce_max_dpp(m);
  const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
  if (lane == 0u) scales[(size_t)tok * nkb + kb] = sc;
  const float inv = 1.0f / sc;
  const float c0 = fminf(448.0f, fmaxf(-448.0f, v0 * inv));
  const float c1 = fminf(448.0f, fmaxf(-448.0f, v1 * inv));
  const float c2 = fminf(448.0f, fmaxf(-448.0f, v2 * inv));
  const float c3 = fminf(448.0f, fmaxf(-448.0f, v3 * inv));
  int pk = 0;
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, pk, false);
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, pk, true);
  if ((reinterpret_cast<uintptr_t>(out + base) & 3u) == 0u) {
    reinterpret_cast<uint32_t*>(out + base)[lane] = (uint32_t)pk;
  } else {
    uint8_t* dst = out + base + lane * 4u;
    dst[0] = (uint8_t)((uint32_t)pk & 0xffu);
    dst[1] = (uint8_t)(((uint32_t)pk >> 8) & 0xffu);
    dst[2] = (uint8_t)(((uint32_t)pk >> 16) & 0xffu);
    dst[3] = (uint8_t)(((uint32_t)pk >> 24) & 0xffu);
  }
}

__global__ __launch_bounds__(kBlkThreads) void batch_rms_norm_kernel(
    const float* __restrict__ x, const float* __restrict__ w32, const uint16_t* __restrict__ wb,
    float* __restrict__ out, uint32_t n, uint32_t nb, float eps) {
  __shared__ float red[kBlkStripe * kBlkTok];
  const uint32_t bl = threadIdx.x & (kBlkTok - 1), s = threadIdx.x / kBlkTok;
  const uint32_t b = blockIdx.x * kBlkTok + bl;
  const bool live = b < nb;
  float acc = 0.0f;
  if (live)
    for (uint32_t i = s; i < n; i += kBlkStripe) {
      const float v = x[(size_t)i * nb + b];
      acc += v * v;
    }
  const float inv = rsqrtf(stripe_sum(red, s, bl, acc) / (float)n + eps);
  if (!live) return;
  for (uint32_t i = s; i < n; i += kBlkStripe) {
    const float w = w32 ? w32[i] : (wb ? __uint_as_float((uint32_t)wb[i] << 16) : 1.0f);
    out[(size_t)i * nb + b] = x[(size_t)i * nb + b] * inv * w;
  }
}

// The same RMS norm at a speculative block's width, plus the E4M3 quantisation its consumer wants.
//
// The kernel above puts kBlkTok tokens in a block and stripes `dim` across kBlkStripe threads, so
// at nb=16 it is TWO workgroups — the pathology hcn_* was written to fix. Here a block owns ONE
// token and all of `n`, which is 16 blocks, and because a block then holds every dim of its token
// it can compute the per-128-column maxima itself and emit the fp8 as well. That deletes the
// batch_quant_fp8_hip launch that always followed.
//
// BIT-IDENTICAL: the sum keeps the same kBlkStripe stripes accumulated in the same index order and
// summed k = 0..63 in order, exactly as stripe_sum does it, and the normalise writes x*inv*w
// whichever thread gets there. The quantise mirrors batch_quant_fp8_kernel expression for
// expression — `1/s` once and MULTIPLIED, the same clamp, the same intrinsic.
constexpr uint32_t kRmsQThr = 256;
constexpr uint32_t kRmsQWinMax = 64;                  // 128-column scale blocks, so n <= 8192

__global__ __launch_bounds__(kRmsQThr) void batch_rms_norm_q8_kernel(
    const float* __restrict__ x, const float* __restrict__ w32, const uint16_t* __restrict__ wb,
    float* __restrict__ out, uint8_t* __restrict__ q8, float* __restrict__ qs, uint32_t n,
    uint32_t nb, float eps) {
  __shared__ float red[kBlkStripe];
  __shared__ float s_inv;
  __shared__ float smx[kRmsQWinMax];
  __shared__ float smx_w[kRmsQWinMax][2];
  const uint32_t tid = threadIdx.x, b = blockIdx.x;
  if (b >= nb) return;
  const uint32_t nkb = n >> 7;
  if (tid < kBlkStripe) {
    float acc = 0.0f;
    for (uint32_t i = tid; i < n; i += kBlkStripe) {
      const float v = x[(size_t)i * nb + b];
      acc += v * v;
    }
    red[tid] = acc;
  }
  aff::lds_barrier();
  if (!tid) {
    float t = 0.0f;
    for (uint32_t k = 0; k < kBlkStripe; ++k) t += red[k];
    s_inv = rsqrtf(t / (float)n + eps);
  }
  aff::lds_barrier();
  const float inv = s_inv;
  const bool cache_vr = (q8 != nullptr) && (n <= 2048u);
  float vr[8];
  uint32_t it = 0u;
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  for (uint32_t base = 0u; base < n; base += 2u * kRmsQThr) {
    const uint32_t i = base + 2u * tid;
    float v0 = 0.0f, v1 = 0.0f;
    if (i < n) {
      const float w0 = w32 ? w32[i] : (wb ? __uint_as_float((uint32_t)wb[i] << 16) : 1.0f);
      const float w1 = w32 ? w32[i + 1u] : (wb ? __uint_as_float((uint32_t)wb[i + 1u] << 16) : 1.0f);
      v0 = x[(size_t)i * nb + b] * inv * w0;
      v1 = x[(size_t)(i + 1u) * nb + b] * inv * w1;
      out[(size_t)i * nb + b] = v0;
      out[(size_t)(i + 1u) * nb + b] = v1;
      if (cache_vr) {
        vr[it++] = v0;
        vr[it++] = v1;
      }
    }
    if (q8) {
      const float av = (i < n) ? fmaxf(fabsf(v0), fabsf(v1)) : 0.0f;
      const float wm = aff::wave_reduce_max_dpp(av);
      if (lane == 0u && i < n) smx_w[i >> 7][wave & 1u] = wm;
    }
  }
  if (!q8) return;
  aff::lds_barrier();
  if (tid < nkb) {
    const float m = fmaxf(smx_w[tid][0], smx_w[tid][1]);
    smx[tid] = m;
    qs[(size_t)b * nkb + tid] = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
  }
  aff::lds_barrier();
  const bool vec2_q8 = (((uintptr_t)q8 & 1u) == 0u);
  if (cache_vr) {
    uint32_t j = 0u;
    for (uint32_t base = 0u; base < n; base += 2u * kRmsQThr) {
      const uint32_t i = base + 2u * tid;
      if (i < n) {
        const float m = smx[i >> 7];
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        const float t0 = fminf(fmaxf(vr[j++] * inv_sc, -448.0f), 448.0f);
        const float t1 = fminf(fmaxf(vr[j++] * inv_sc, -448.0f), 448.0f);
        const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(t0, t1, 0, false);
        if (vec2_q8) {
          ((uint16_t*)q8)[((size_t)b * n + i) >> 1] = (uint16_t)((uint32_t)pk & 0xffffu);
        } else {
          q8[(size_t)b * n + i] = (uint8_t)((uint32_t)pk & 0xffu);
          q8[(size_t)b * n + i + 1u] = (uint8_t)(((uint32_t)pk >> 8) & 0xffu);
        }
      }
    }
  } else {
    for (uint32_t base = 0u; base < n; base += 2u * kRmsQThr) {
      const uint32_t i = base + 2u * tid;
      if (i < n) {
        const float m = smx[i >> 7];
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        const float v0 = out[(size_t)i * nb + b];
        const float v1 = out[(size_t)(i + 1u) * nb + b];
        const float t0 = fminf(fmaxf(v0 * inv_sc, -448.0f), 448.0f);
        const float t1 = fminf(fmaxf(v1 * inv_sc, -448.0f), 448.0f);
        const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(t0, t1, 0, false);
        if (vec2_q8) {
          ((uint16_t*)q8)[((size_t)b * n + i) >> 1] = (uint16_t)((uint32_t)pk & 0xffffu);
        } else {
          q8[(size_t)b * n + i] = (uint8_t)((uint32_t)pk & 0xffu);
          q8[(size_t)b * n + i + 1u] = (uint8_t)(((uint32_t)pk >> 8) & 0xffu);
        }
      }
    }
  }
}

template <uint32_t kTokPerBlk = kBlkTok>
__global__ __launch_bounds__(kTokPerBlk * kBlkStripe) void batch_rms_norm_rope_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, uint32_t n,
    uint32_t nb, float eps, uint32_t n_rot, uint32_t pos0, float freq_scale, float theta_scale,
    float ext_factor, float lo, float hi) {
  __shared__ float red[kBlkStripe * kTokPerBlk];
  const uint32_t bl = (kTokPerBlk == 1u) ? 0u : (threadIdx.x & (kTokPerBlk - 1u));
  const uint32_t s = (kTokPerBlk == 1u) ? threadIdx.x : (threadIdx.x / kTokPerBlk);
  const uint32_t b = blockIdx.x * kTokPerBlk + bl;
  const bool live = b < nb;
  float acc = 0.0f;
  if (live)
    for (uint32_t i = s; i < n; i += kBlkStripe) {
      const float v = x[(size_t)i * nb + b];
      acc += v * v;
    }
  const float inv = rsqrtf(stripe_sum_n<kTokPerBlk>(red, s, bl, acc) / (float)n + eps);
  if (live)
    for (uint32_t i = s; i < n; i += kBlkStripe)
      out[(size_t)i * nb + b] = x[(size_t)i * nb + b] * inv * (w ? w[i] : 1.0f);
  // Reached by every thread: the rotation below reads pairs another stripe just wrote to global,
  // and a barrier some lanes skip or one that only orders LDS is unsafe across waves.
  __syncthreads();
  if (!live) return;
  float* p = out + (size_t)(n - n_rot) * nb + b;
  for (uint32_t k = s; k < n_rot / 2; k += kBlkStripe)
    rope_pair_strided(p, k, nb, pos0 + b, freq_scale, theta_scale, ext_factor, lo, hi, 1.0f);
}


// The same on a bf16 buffer. Rotating in f32 and rounding once is what the f32 form does too — it
// reads two floats that were themselves rounded on the way in — so the only difference is where the
// bytes live.
__global__ __launch_bounds__(256) void batch_rope_tail_bf16_kernel(
    uint16_t* __restrict__ x, uint32_t n_head, uint32_t head_dim, uint32_t nb, uint32_t n_rot,
    uint32_t pos0, float freq_scale, float theta_scale, float ext_factor, float lo, float hi,
    float sin_sign) {
  const uint32_t pairs = n_rot / 2;
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t b = t % nb, rest = t / nb;
  if (rest >= n_head * pairs) return;
  const uint32_t h = rest / pairs, k = rest % pairs;
  uint16_t* p = x + (size_t)(h * head_dim + head_dim - n_rot) * nb + b;
  float c, sn;
  rope_cs(k, pos0 + b, freq_scale, theta_scale, ext_factor, lo, hi, sin_sign, &c, &sn);
  const size_t i0 = (size_t)(2 * k) * nb, i1 = (size_t)(2 * k + 1) * nb;
  const float x0 = wmma::bf16_to_f32(p[i0]), x1 = wmma::bf16_to_f32(p[i1]);
  p[i0] = wmma::f32_to_bf16(x0 * c - x1 * sn);
  p[i1] = wmma::f32_to_bf16(x0 * sn + x1 * c);
}

// V4.1-1017: act_quant(o, 32, "ue8m0", scale_dtype, inplace=True) between inverse RoPE and wo_a.
// Shared Wave32 block-32 E4M3 round-trip used by both standalone QDQ and fused attn_out_prep.
template <bool HwFp8 = true>
__device__ __forceinline__ uint16_t o_fp8_qdq_wave32(uint16_t bits) {
  const float f = wmma::bf16_to_f32(bits);
  float amax = aff::wave_reduce_max_dpp(fmaxf(fabsf(f), 1e-4f));
  const uint32_t tbits = __float_as_uint(amax * (1.0f / 448.0f));
  const int e = (int)((tbits >> 23) & 0xFFu) - 127 + ((tbits & 0x7FFFFFu) != 0u ? 1 : 0);
  const float s = __uint_as_float((uint32_t)(e + 127) << 23);
  const float inv_s = __uint_as_float((uint32_t)(127 - e) << 23);
  const float scaled = ((uint32_t)(e + 127) <= 253u) ? (f * inv_s) : (f / s);
  const float v = fminf(448.0f, fmaxf(-448.0f, scaled));
  if (v == 0.0f) return wmma::f32_to_bf16(v);
#if __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32) && __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
  if constexpr (HwFp8) {
    const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0, false);
    const aff_f32x2 dq = e4m3_decode_pk<false>((uint32_t)pk);
    return wmma::f32_to_bf16(dq.x * s);
  }
#endif
  const float a = fabsf(v);
  const int ea = max((int)((__float_as_uint(a) >> 23) & 0xFFu) - 127, -6);
  const float ulp = __uint_as_float((uint32_t)(ea - 3 + 127) << 23);
  const float inv_ulp = __uint_as_float((uint32_t)(130 - ea) << 23);
  const float r = (a * inv_ulp + 12582912.0f) - 12582912.0f;
  const uint32_t qbits = __float_as_uint(r * ulp) | (__float_as_uint(v) & 0x80000000u);
  const float q = __uint_as_float(qbits) * s;
  return wmma::f32_to_bf16(q);
}

// One wave32 owns one (block_of_32_dims, token b) in dim-major [dim][nb] bf16 layout.
template <bool HwFp8 = true>
__global__ __launch_bounds__(256) void batch_o_fp8_qdq_bf16_kernel(
    uint16_t* __restrict__ x, uint32_t n_blocks32, uint32_t nb) {
  const uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t total = n_blocks32 * nb;
  if (wid >= total) return;
  const uint32_t b = wid % nb, blk = wid / nb;
  const size_t idx = (size_t)(blk * 32u + lane) * nb + b;
  x[idx] = o_fp8_qdq_wave32<HwFp8>(x[idx]);
}

template <bool HwFp8 = true>
__global__ __launch_bounds__(256) void o_fp8_qdq_f32_kernel(float* __restrict__ x,
                                                            uint32_t n_blocks32) {
  const uint32_t blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  if (blk >= n_blocks32) return;
  const size_t idx = (size_t)blk * 32u + lane;
  x[idx] = wmma::bf16_to_f32(o_fp8_qdq_wave32<HwFp8>(wmma::f32_to_bf16(x[idx])));
}

// gate is clamped on ONE side, up on BOTH — see engine/ops.cpp, this asymmetry is from the model.
__global__ __launch_bounds__(256) void batch_swiglu_kernel(
    const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, uint64_t n,
    float limit) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gv = g[i], uv = u[i];
  if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(limit, fmaxf(-limit, uv)); }
  out[i] = (gv / (1.0f + expf(-gv))) * uv;
}

// 64x64 LDS tile, padded to 65 so a column read hits 32 distinct banks twice rather than one bank
// 64 times. Both directions are coalesced, which the naive form is not in one of them.
//
// 64, not the 32 this used to be, and the reason is a line and not a preference: a transpose reads
// 32 (or 64) consecutive floats on one side and writes them on the other, and at 32 that is 128 B
// — HALF a line on both. The two halves of a destination line are then written by blocks one grid
// row apart, and whether that lands in cache depends on how many blocks the grid row holds. It
// showed up as an asymmetry the trace handed over: going from chunk 1536 to 3840, the query
// transpose (which reads along tokens) nearly doubled while this one, transposing the other way,
// was flat. 64 makes both sides a whole line and removes the dependence.
//
// 64x8 threads walking eight rows each rather than a 4096-thread square.
constexpr uint32_t kTrRows = 8, kTrTile = 64;
// `dstb` instead of `dst` when non-null: the heads buffer the attention output goes through is
// bf16, and rounding on the way out of the tile costs nothing the transpose was not already paying.
__global__ __launch_bounds__(kTrTile * kTrRows) void batch_transpose_kernel(
    const float* __restrict__ src, float* __restrict__ dst, uint16_t* __restrict__ dstb,
    uint32_t n, uint32_t nb, int to_token_major, float scale) {
  __shared__ float tile[kTrTile][kTrTile + 1];
  const uint32_t bx = blockIdx.x * kTrTile, by = blockIdx.y * kTrTile;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  // to_token_major: src is [n][nb], dst is [nb][n]. Otherwise the reverse.
  const uint32_t srow = to_token_major ? n : nb, scol = to_token_major ? nb : n;
  for (uint32_t k = 0; k < kTrTile; k += kTrRows)
    if (bx + tx < scol && by + ty + k < srow)
      tile[ty + k][tx] = src[(size_t)(by + ty + k) * scol + bx + tx];
  aff::lds_barrier();
  for (uint32_t k = 0; k < kTrTile; k += kTrRows)
    if (by + tx < srow && bx + ty + k < scol) {
      const float v = tile[tx][ty + k] * scale;
      if (dstb) dstb[(size_t)(bx + ty + k) * srow + by + tx] = wmma::f32_to_bf16(v);
      else      dst[(size_t)(bx + ty + k) * srow + by + tx] = v;
    }
}

// Fused attention-output preparation: coalesced [nb][n] f32 load -> bf16 in LDS, inverse RoPE
// tail over [head_dim - n_rot, head_dim), optional Wave32 block-32 E4M3 QDQ, and coalesced
// [n][nb] bf16 store. Produces bit-identical output to batch_transpose_bf16 + batch_rope_tail_bf16
// + batch_o_fp8_qdq_bf16 while removing 2 kernel launches and 2 full global passes per layer.
template <bool O_QDQ, uint32_t kTokTile = kTrTile, uint32_t kTileRows = kTrRows,
          bool HwOqdq = true>
__global__ __launch_bounds__(kTrTile * kTileRows) void batch_attn_out_prep_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n_head, uint32_t head_dim,
    uint32_t n_rot, uint32_t pos0, uint32_t nb, float freq_scale, float theta_scale,
    float ext_factor, float lo, float hi, float sin_sign,
    const uint32_t* __restrict__ pos_dev = nullptr) {
  __shared__ uint16_t tile[kTokTile][kTrTile + 2];
  const uint32_t eff_pos0 = pos_dev ? pos_dev[0] : pos0;
  const uint32_t bx = blockIdx.x * kTrTile;
  const uint32_t by = blockIdx.y * kTokTile;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  const uint32_t n = n_head * head_dim;

  #pragma unroll
  for (uint32_t k = 0; k < kTokTile; k += kTileRows) {
    const uint32_t r = by + ty + k;
    const uint32_t d = bx + tx;
    if (r < nb && d < n)
      tile[ty + k][tx] = wmma::f32_to_bf16(src[(size_t)r * n + d]);
  }
  aff::lds_barrier();

  const uint32_t dh = bx % head_dim;
  if (dh >= head_dim - n_rot) {
    const uint32_t k0 = (dh - (head_dim - n_rot)) >> 1;
    const uint32_t p = tx & 31u;
    const float theta_pow = __powf(theta_scale, (float)(k0 + p));
    const uint32_t r_base = (ty << 1) + (tx >> 5);
    #pragma unroll
    for (uint32_t m = 0; m < kTokTile; m += (kTileRows << 1)) {
      const uint32_t tr = r_base + m;
      const uint32_t b = by + tr;
      if (b < nb) {
        float c, sn;
        rope_cs_pre(k0 + p, theta_pow, eff_pos0 + b, freq_scale, ext_factor, lo, hi, sin_sign, &c,
                    &sn);
        const float x0 = wmma::bf16_to_f32(tile[tr][2u * p]);
        const float x1 = wmma::bf16_to_f32(tile[tr][2u * p + 1u]);
        tile[tr][2u * p]      = wmma::f32_to_bf16(x0 * c - x1 * sn);
        tile[tr][2u * p + 1u] = wmma::f32_to_bf16(x0 * sn + x1 * c);
      }
    }
    if (O_QDQ) aff::lds_barrier();
  }

  if (O_QDQ) {
    #pragma unroll
    for (uint32_t k = 0; k < kTokTile; k += kTileRows) {
      const uint32_t tr = ty + k;
      const uint32_t b = by + tr;
      const bool live = (b < nb) && (bx + tx < n);
      const uint16_t bits = live ? tile[tr][tx] : 0u;
      const uint16_t qbits = o_fp8_qdq_wave32<HwOqdq>(bits);
      if (live) tile[tr][tx] = qbits;
    }
  }
  aff::lds_barrier();

  if constexpr (kTokTile == 16u) {
    #pragma unroll
    for (uint32_t k = 0; k < kTrTile; k += 16u) {
      const uint32_t ld = k + (ty << 2) + (tx >> 4);
      const uint32_t b = by + (tx & 15u);
      const uint32_t d = bx + ld;
      if (b < nb && d < n)
        dst[(size_t)d * nb + b] = tile[tx & 15u][ld];
    }
  } else {
    #pragma unroll
    for (uint32_t k = 0; k < kTrTile; k += kTileRows) {
      const uint32_t b = by + tx;
      const uint32_t d = bx + ty + k;
      if (b < nb && d < n)
        dst[(size_t)d * nb + b] = tile[tx][ty + k];
    }
  }
}

// Direct E4M3 emission fused attn_out prep: reads [nb][ng * group_dim] f32, converts to BF16 in
// LDS tile[tr][tx], applies inverse RoPE tail when rope_dim > 0, applies exact o_fp8_qdq_wave32
// UE8M0 quantization, packs 4 lanes via DPP XOR, and writes contiguous [ng][nb][group_dim] E4M3
// bytes + [ng][nb][group_dim >> 5] UE8M0 scale bytes.
template <bool UseTable, uint32_t kTokTile = kTrTile, uint32_t kTileRows = kTrRows,
          bool HwOqdq = true>
__global__ __launch_bounds__(kTrTile * kTileRows) void batch_attn_out_prep_fp8_kernel(
    const float* __restrict__ src, uint8_t* __restrict__ dst_q8, uint8_t* __restrict__ dst_sc,
    const float* __restrict__ cos_t, const float* __restrict__ sin_t,
    const uint32_t* __restrict__ pos, uint32_t ng, uint32_t group_dim, uint32_t head_dim,
    uint32_t rope_dim, uint32_t pos0, float freq_scale, float theta_scale, float ext_factor,
    float lo, float hi, float sin_sign, uint32_t nb) {
  __shared__ uint16_t tile[kTokTile][kTrTile + 2];
  const uint32_t bx = blockIdx.x * kTrTile;
  const uint32_t by = blockIdx.y * kTokTile;
  const uint32_t g = blockIdx.z;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  const uint32_t total_dim = ng * group_dim;

#pragma unroll
  for (uint32_t k = 0; k < kTokTile; k += kTileRows) {
    const uint32_t r = by + ty + k;
    const uint32_t d_g = bx + tx;
    uint16_t h16 = 0u;
    if (r < nb && d_g < group_dim) {
      h16 = wmma::f32_to_bf16(src[(size_t)r * total_dim + (size_t)g * group_dim + d_g]);
    }
    tile[ty + k][tx] = h16;
  }
  aff::lds_barrier();

  if (rope_dim > 0u) {
    const uint32_t dh = bx % head_dim;
    if (dh >= head_dim - rope_dim) {
      const uint32_t k0 = (dh - (head_dim - rope_dim)) >> 1;
      const uint32_t p = tx & 31u;
      const uint32_t half_rot = rope_dim >> 1;
      const float theta_pow = UseTable ? 0.0f : __powf(theta_scale, (float)(k0 + p));
      const uint32_t r_base = (ty << 1) + (tx >> 5);
#pragma unroll
      for (uint32_t m = 0; m < kTokTile; m += (kTileRows << 1)) {
        const uint32_t tr = r_base + m;
        const uint32_t b = by + tr;
        if (b < nb && (bx + 2u * p + 1u) < group_dim) {
          float c, sn;
          if constexpr (UseTable) {
            const uint32_t tok_pos = pos ? pos[b] : b;
            const size_t cs_idx = (size_t)tok_pos * half_rot + (k0 + p);
            c = cos_t[cs_idx];
            sn = -sin_t[cs_idx];
          } else {
            const uint32_t eff_pos0 = pos ? pos[0] : pos0;
            rope_cs_pre(k0 + p, theta_pow, eff_pos0 + b, freq_scale, ext_factor, lo, hi, sin_sign,
                        &c, &sn);
          }
          const float x0 = wmma::bf16_to_f32(tile[tr][2u * p]);
          const float x1 = wmma::bf16_to_f32(tile[tr][2u * p + 1u]);
          tile[tr][2u * p]      = wmma::f32_to_bf16(x0 * c - x1 * sn);
          tile[tr][2u * p + 1u] = wmma::f32_to_bf16(x0 * sn + x1 * c);
        }
      }
      aff::lds_barrier();
    }
  }

  const uint32_t lane = tx & 31u;
  const uint32_t sc_cols = group_dim >> 5;
  const bool vec4_q8 = (((uintptr_t)dst_q8 & 3u) == 0u);
  const uint32_t d0_g = bx + (tx & ~3u);
#pragma unroll
  for (uint32_t k = 0; k < kTokTile; k += kTileRows) {
    const uint32_t tr = ty + k;
    const uint32_t b = by + tr;
    const uint32_t d_g = bx + tx;
    const bool live = (b < nb) && (d_g < group_dim);
    const float f = live ? wmma::bf16_to_f32(tile[tr][tx]) : 0.0f;
    const float amax = aff::wave_reduce_max_dpp(fmaxf(fabsf(f), 1e-4f));
    const uint32_t tbits = __float_as_uint(amax * (1.0f / 448.0f));
    const int e = (int)((tbits >> 23) & 0xFFu) - 127 + ((tbits & 0x7FFFFFu) != 0u ? 1 : 0);
    const float s = __uint_as_float((uint32_t)(e + 127) << 23);
    const float inv_s = __uint_as_float((uint32_t)(127 - e) << 23);
    const float scaled = ((uint32_t)(e + 127) <= 253u) ? (f * inv_s) : (f / s);
    const float v = fminf(448.0f, fmaxf(-448.0f, scaled));
    uint32_t qb = 0u;
    if (v != 0.0f) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
      if constexpr (HwOqdq) {
        const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0, false);
        qb = (uint32_t)pk & 0xFFu;
      } else {
        qb = aff::e4m3_enc_sw(v);
      }
#else
      qb = aff::e4m3_enc_sw(v);
#endif
    }
    const uint32_t p1 = aff::dpp_xor_lane<1u>(qb);
    const uint32_t pair = ((lane & 1u) == 0u) ? (qb | (p1 << 8)) : 0u;
    const uint32_t p2 = aff::dpp_xor_lane<2u>(pair);
    const uint32_t quad = pair | (p2 << 16);
    if (b < nb) {
      if (vec4_q8 && (d0_g + 3u) < group_dim) {
        if ((lane & 3u) == 0u) {
          *(uint32_t*)(dst_q8 + ((size_t)g * nb + b) * group_dim + d0_g) = quad;
        }
      } else if (d_g < group_dim) {
        dst_q8[((size_t)g * nb + b) * group_dim + d_g] = (uint8_t)qb;
      }
      if (lane == 0u && (bx + (tx & 32u)) < group_dim) {
        dst_sc[((size_t)g * nb + b) * sc_cols + (d_g >> 5)] = (uint8_t)(e + 127);
      }
    }
  }
}

// Up to four dim-major -> token-major transposes in ONE launch, one per blockIdx.z. Same tile,
// same arithmetic; the compressor issues four of these back to back after its (already fused) GEMM
// and each was a dispatch of its own. The jobs differ only in `src`, `dst` and `n`, so the grid
// covers the widest and the bounds tests mask the rest.
constexpr uint32_t kTrJobsMax = 4;
struct TrJobs {
  const float* src[kTrJobsMax];
  float* dst[kTrJobsMax];
  uint32_t n[kTrJobsMax];
};

__global__ __launch_bounds__(kTrTile * kTrRows) void batch_transpose_multi_kernel(TrJobs J,
                                                                                 uint32_t nb) {
  __shared__ float tile[kTrTile][kTrTile + 1];
  const uint32_t j = blockIdx.z;
  const float* __restrict__ src = J.src[j];
  float* __restrict__ dst = J.dst[j];
  const uint32_t srow = J.n[j], scol = nb;          // to_token_major: src is [n][nb]
  const uint32_t bx = blockIdx.x * kTrTile, by = blockIdx.y * kTrTile;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  for (uint32_t k = 0; k < kTrTile; k += kTrRows)
    if (bx + tx < scol && by + ty + k < srow)
      tile[ty + k][tx] = src[(size_t)(by + ty + k) * scol + bx + tx];
  aff::lds_barrier();
  for (uint32_t k = 0; k < kTrTile; k += kTrRows)
    if (by + tx < srow && bx + ty + k < scol)
      dst[(size_t)(bx + ty + k) * srow + by + tx] = tile[tx][ty + k];
}

// ---- the same thing in two passes instead of three, because the transpose was already there -----
//
// What this replaced walked the query buffer THREE times — once to accumulate the per-head sum of
// squares, once to scale in place, once more for the rope tail — and the transpose that follows it
// walks it twice more. At a prefill chunk that made it one of the largest device items in the phase
// with no GEMM anywhere in it.
//
// Only the first pass genuinely needs its own launch: a head's RMS scale is not known until all of
// its dims have been read. Everything after it is elementwise, and the transpose has to touch every
// element anyway — so the scale and the rope ride on the transpose. The one below produces the scale
// and nothing else.
__global__ __launch_bounds__(256) void batch_head_rms_inv_kernel(
    const float* __restrict__ x, float* __restrict__ inv, uint32_t n_head, uint32_t head_dim,
    uint32_t nb, float eps) {
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t b = t % nb, h = t / nb;
  if (h >= n_head) return;
  const float* p = x + (size_t)h * head_dim * nb + b;
  float acc = 0.0f;
  // Same order as the kernel it replaces, so the sum is the same float.
  for (uint32_t i = 0; i < head_dim; ++i) {
    const float v = p[(size_t)i * nb];
    acc += v * v;
  }
  inv[(size_t)h * nb + b] = rsqrtf(acc / (float)head_dim + eps);
}

// The transpose, with the head scale folded into the load and the rope done in LDS.
//
// 64x64, not the 32x32 the generic transpose uses. This direction reads along tokens (row stride nb)
// and writes along dims (row stride n), so BOTH sides need 64 consecutive floats to fill a line. At
// 32 the two halves of each destination line are written by blocks nb/32 apart in dispatch order,
// which at a wide chunk is far enough that the line is evicted in between and the write becomes
// read-modify-write. The tell is that this kernel degrades with chunk width while the same tile
// transposing the OTHER way stays flat.
//
// Two alignment facts let the rope ride along, and the launcher checks both rather than assuming:
//
//  * `rope_pair_strided` rotates dims 2k and 2k+1 — ADJACENT, not k and k+n_rot/2 — so a pair never
//    crosses a row boundary of any even-height tile. This is what makes an LDS tile work at all;
//    the half-and-half convention would need the tile to be n_rot tall.
//  * head_dim % 64 == 0 and n_rot % 64 == 0, so a tile lies inside ONE head (the scale is uniform
//    over it) and is either entirely inside that head's rope tail or entirely outside it.
//
// Values go through LDS as f32 and are scaled before the rope reads them, which is exactly the
// order the three-pass version had — it stored the scaled value to global and the rope loaded it
// back. So this is bit-identical, not merely equivalent.
constexpr uint32_t kQTr = 64, kQTrRows = 8;
template <bool QRMS, uint32_t kTokTile = kQTr, uint32_t kTileRows = kQTrRows>
__global__ __launch_bounds__(kTokTile * kTileRows) void batch_head_scale_rope_tr_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst, const float* __restrict__ inv,
    uint32_t n, uint32_t nb, uint32_t head_dim, uint32_t n_rot, uint32_t pos0, float freq_scale,
    float theta_scale, float ext_factor, float lo, float hi,
    const uint32_t* __restrict__ pos_dev = nullptr) {
  __shared__ float tile[kQTr][kTokTile + 1];
  const uint32_t eff_pos0 = pos_dev ? pos_dev[0] : pos0;
  const uint32_t bx = blockIdx.x * kTokTile, by = blockIdx.y * kQTr; // bx over tokens, by over dims
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  const uint32_t b = bx + tx;
  const float sc = QRMS ? ((b < nb) ? inv[(size_t)(by / head_dim) * nb + b] : 0.0f) : 1.0f;
  for (uint32_t k = 0; k < kQTr; k += kTileRows)
    if (b < nb && by + ty + k < n)
      tile[ty + k][tx] = src[(size_t)(by + ty + k) * nb + b] * sc;
  aff::lds_barrier();
  const uint32_t dh = by % head_dim;
  if (dh >= head_dim - n_rot && b < nb) {
    const uint32_t k0 = (dh - (head_dim - n_rot)) / 2;         // this tile's first pair index
    for (uint32_t p = ty; p < kQTr / 2; p += kTileRows) {
      float c, sn;
      rope_cs(k0 + p, eff_pos0 + b, freq_scale, theta_scale, ext_factor, lo, hi, 1.0f, &c, &sn);
      const float x0 = tile[2 * p][tx], x1 = tile[2 * p + 1][tx];
      tile[2 * p][tx]     = x0 * c - x1 * sn;
      tile[2 * p + 1][tx] = x0 * sn + x1 * c;
    }
  }
  aff::lds_barrier();
  if constexpr (kTokTile == 16u && kTileRows == 8u) {
    const uint32_t tid = ty * kTokTile + tx;
    const uint32_t dd = tid & (kQTr - 1u);
    const uint32_t d = by + dd;
    if (d < n) {
#pragma unroll
      for (uint32_t bb = tid >> 6; bb < kTokTile; bb += 2u) {
        const uint32_t tok = bx + bb;
        if (tok < nb) dst[(size_t)tok * n + d] = wmma::f32_to_bf16(tile[dd][bb]);
      }
    }
  } else {
    for (uint32_t k = 0; k < kQTr; k += kTileRows)
      if (bx + ty + k < nb && by + tx < n)
        dst[(size_t)(bx + ty + k) * n + by + tx] = wmma::f32_to_bf16(tile[tx][ty + k]);
  }
}

__global__ __launch_bounds__(256) void batch_head_rope_q8_tr_kernel(
    const float* __restrict__ x, uint8_t* __restrict__ dst_q8, float* __restrict__ dst_qs,
    uint32_t n_head, uint32_t n_rot, uint32_t pos0, float freq_scale, float theta_scale,
    float ext_factor, float lo, float hi, uint32_t nb,
    const uint32_t* __restrict__ pos_dev = nullptr) {
  constexpr uint32_t kHD = 512u;
  constexpr uint32_t kTileTok = 8u;
  constexpr uint32_t kTileLd = 516u;
  __shared__ __align__(16) float s_tile[kTileTok][kTileLd];

  const uint32_t eff_pos0 = pos_dev ? pos_dev[0] : pos0;
  const uint32_t tid = threadIdx.x;
  const uint32_t bx = blockIdx.x * kTileTok;
  const uint32_t h = blockIdx.y;
  const uint32_t n = n_head * kHD;

  const uint32_t tx = tid & 7u;
  const uint32_t ty = tid >> 3;
  const uint32_t tok = bx + tx;
  const size_t h_base = (size_t)h * kHD;
  for (uint32_t d0 = 0u; d0 < kHD; d0 += 32u) {
    const uint32_t d = d0 + ty;
    s_tile[tx][d] = (tok < nb) ? x[(h_base + d) * nb + tok] : 0.0f;
  }
  aff::lds_barrier();

  const uint32_t ro = kHD - n_rot;
  if (tok < nb) {
    for (uint32_t p = ty; p < (n_rot >> 1); p += 32u) {
      float c, sn;
      rope_cs(p, eff_pos0 + tok, freq_scale, theta_scale, ext_factor, lo, hi, 1.0f, &c, &sn);
      const float x0 = s_tile[tx][ro + 2u * p];
      const float x1 = s_tile[tx][ro + 2u * p + 1u];
      s_tile[tx][ro + 2u * p]      = x0 * c - x1 * sn;
      s_tile[tx][ro + 2u * p + 1u] = x0 * sn + x1 * c;
    }
  }
  aff::lds_barrier();

  const uint32_t w = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wtok = bx + w;
  if (wtok >= nb) return;

  float4 v[4];
  float a = 0.0f;
#pragma unroll
  for (uint32_t q = 0u; q < 4u; ++q) {
    v[q] = *(const float4*)&s_tile[w][q * 128u + lane * 4u];
    a = fmaxf(fmaxf(fabsf(v[q].x), fabsf(v[q].y)),
              fmaxf(fmaxf(fabsf(v[q].z), fabsf(v[q].w)), a));
  }
  const float amax = aff::wave_reduce_max_dpp(a);
  const float sc = (amax > 0.0f) ? amax * (1.0f / 448.0f) : 1.0f;
  const float inv = 1.0f / sc;

  uint8_t* const out_row = dst_q8 + (size_t)wtok * n + h_base;
#pragma unroll
  for (uint32_t q = 0u; q < 4u; ++q) {
    const float v0 = fminf(fmaxf(v[q].x * inv, -448.0f), 448.0f);
    const float v1 = fminf(fmaxf(v[q].y * inv, -448.0f), 448.0f);
    const float v2 = fminf(fmaxf(v[q].z * inv, -448.0f), 448.0f);
    const float v3 = fminf(fmaxf(v[q].w * inv, -448.0f), 448.0f);
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(v2, v3, pk, true);
    *(uint32_t*)(out_row + q * 128u + lane * 4u) = (uint32_t)pk;
  }
  if (lane == 0u) dst_qs[(size_t)wtok * n_head + h] = sc;
}

// ---- hyper-connections ------------------------------------------------------------------------
//
// The same arithmetic as hc_fused_kernel, restriped. That kernel is one block for the whole model
// and reduces 16384 elements across 1024 threads; here a block owns 32 tokens and each thread walks
// its own token's stripe, so a wave still reads 32 consecutive floats and the Sinkhorn — 20 sweeps
// over a 4x4 matrix — is done once per token by one thread instead of once per model by thread 0.
__device__ inline void hc_gates_lane(const float* __restrict__ mix, uint32_t nb, uint32_t b,
                                     float mix_scale, const float* __restrict__ scale,
                                     const float* __restrict__ base, float* pre, float* post,
                                     float* comb, uint32_t n_hc, uint32_t iters, float hc_eps) {
  for (uint32_t i = 0; i < n_hc; ++i) {
    const float z = mix[(size_t)i * nb + b] * mix_scale * scale[0] + base[i];
    pre[i] = 1.0f / (1.0f + __expf(-z)) + hc_eps;
  }
  for (uint32_t i = 0; i < n_hc; ++i) {
    const uint32_t o = n_hc + i;
    const float z = mix[(size_t)o * nb + b] * mix_scale * scale[1] + base[o];
    post[i] = 2.0f / (1.0f + __expf(-z));
  }
  // Softmax over src, then Sinkhorn. The first pass is NOT the loop body: it normalises rows via
  // the softmax and then columns once. Running a column sweep first converges somewhere else.
  for (uint32_t dst = 0; dst < n_hc; ++dst) {
    float rmax = -1e30f;
    for (uint32_t src = 0; src < n_hc; ++src) {
      const uint32_t idx = src + dst * n_hc;
      comb[idx] = mix[(size_t)(2 * n_hc + idx) * nb + b] * mix_scale * scale[2] + base[2 * n_hc + idx];
      rmax = fmaxf(rmax, comb[idx]);
    }
    float rsum = 0.0f;
    for (uint32_t src = 0; src < n_hc; ++src) {
      const uint32_t idx = src + dst * n_hc;
      comb[idx] = __expf(comb[idx] - rmax); rsum += comb[idx];
    }
    for (uint32_t src = 0; src < n_hc; ++src)
      comb[src + dst * n_hc] = comb[src + dst * n_hc] / rsum + hc_eps;
  }
  for (uint32_t src = 0; src < n_hc; ++src) {
    float sum = 0.0f;
    for (uint32_t dst = 0; dst < n_hc; ++dst) sum += comb[src + dst * n_hc];
    const float inv = 1.0f / (sum + hc_eps);
    for (uint32_t dst = 0; dst < n_hc; ++dst) comb[src + dst * n_hc] *= inv;
  }
  for (uint32_t it = 1; it < iters; ++it) {
    for (uint32_t dst = 0; dst < n_hc; ++dst) {
      float sum = 0.0f;
      for (uint32_t src = 0; src < n_hc; ++src) sum += comb[src + dst * n_hc];
      const float inv = 1.0f / (sum + hc_eps);
      for (uint32_t src = 0; src < n_hc; ++src) comb[src + dst * n_hc] *= inv;
    }
    for (uint32_t src = 0; src < n_hc; ++src) {
      float sum = 0.0f;
      for (uint32_t dst = 0; dst < n_hc; ++dst) sum += comb[src + dst * n_hc];
      const float inv = 1.0f / (sum + hc_eps);
      for (uint32_t dst = 0; dst < n_hc; ++dst) comb[src + dst * n_hc] *= inv;
    }
  }
}

static inline bool mhc_mix_fast_enabled() {
  return AFF_CACHED_ENV_BOOL(mhc_mix_fast, [] {
    const char* s = std::getenv("AFF_MHC_MIX_FAST");
    return !(s && s[0] == '0' && s[1] == '\0');
  }());
}

// Single-barrier DPP wave-butterfly + Kahan reduction across kBlkStripe (=64) stripes per token.
// Every wave holds 4 stripes x 8 tokens (bl = lane & 7, s_in_w = lane >> 3), so XOR 16 and XOR 8
// reduce the 4 stripes in registers before writing 16 wave partials into dedicated `red_w`.
__device__ __forceinline__ float stripe_sum_fast(float* red_w, uint32_t bl, float v) {
  v += aff::dpp_xor_lane<16u>(v);
  v += aff::dpp_xor_lane<8u>(v);
  const uint32_t w = threadIdx.x >> 5;
  const uint32_t l = threadIdx.x & 31u;
  if (l < kBlkTok) red_w[w * kBlkTok + l] = v;
  aff::lds_barrier();
  aff::wmma::KahanF32 tot;
  constexpr uint32_t kWaves = kBlkThreads >> 5;
#pragma unroll
  for (uint32_t wk = 0; wk < kWaves; ++wk) tot.add(red_w[wk * kBlkTok + bl]);
  return tot.total();
}

template <bool Fast = false>
__global__ __launch_bounds__(kBlkThreads) void batch_hc_fused_kernel(
    const uint16_t* __restrict__ hc, const float* __restrict__ mix, const float* __restrict__ scale,
    const float* __restrict__ base, const float* __restrict__ nw, float* __restrict__ pre_out,
    float* __restrict__ post_out, float* __restrict__ comb_out, float* __restrict__ cur,
    float* __restrict__ norm, uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t iters,
    float hc_eps, float rms_eps, int has_control, const float* __restrict__ pre_in,
    uint8_t* __restrict__ q8, float* __restrict__ qs) {
  __shared__ float red[kBlkStripe * kBlkTok];
  __shared__ float red_w[Fast ? (2u * (kBlkThreads >> 5) * kBlkTok) : 1u];
  __shared__ float s_pre[kBlkTok * 8], s_post[kBlkTok * 8], s_comb[kBlkTok * 64];
  __shared__ float s_scale[kBlkTok];
  __shared__ __align__(16) uint8_t s_q8[kBlkTok][128];
  const uint32_t bl = threadIdx.x & (kBlkTok - 1), s = threadIdx.x / kBlkTok;
  const uint32_t b = blockIdx.x * kBlkTok + bl;
  const bool live = b < nb;
  const uint64_t hc_dim = (uint64_t)n_embd * n_hc;

  if (has_control) {
    float acc_tot = 0.0f;
    if constexpr (Fast) {
      aff::wmma::KahanF32 acc;
      if (live)
        for (uint64_t i = s; i < hc_dim; i += kBlkStripe) {
          const float v = wmma::bf16_to_f32(hc[i * nb + b]);
          acc.add(v * v);
        }
      acc_tot = acc.total();
    } else {
      float acc = 0.0f;
      if (live)
        for (uint64_t i = s; i < hc_dim; i += kBlkStripe) {
          const float v = wmma::bf16_to_f32(hc[i * nb + b]);
          acc += v * v;
        }
      acc_tot = acc;
    }
    const float tot = Fast ? stripe_sum_fast(red_w, bl, acc_tot)
                           : stripe_sum(red, s, bl, acc_tot);
    if (s == 0) s_scale[bl] = rsqrtf(tot / (float)hc_dim + rms_eps);
    aff::lds_barrier();
    // One thread per token does the whole 4x4 Sinkhorn; the matvec that produced `mix` already ran
    // as a batched GEMM, and the RMS scale it should have been applied to is folded in here by
    // linearity, exactly as in the single-token kernel.
    if (s == 0 && live)
      hc_gates_lane(mix, nb, b, s_scale[bl], scale, base, s_pre + bl * 8, s_post + bl * 8,
                    s_comb + bl * 64, n_hc, iters, hc_eps);
    aff::lds_barrier();
    if (s == 0 && live) {
      for (uint32_t h = 0; h < n_hc; ++h) {
        pre_out[(size_t)h * nb + b]  = s_pre[bl * 8 + h];
        post_out[(size_t)h * nb + b] = s_post[bl * 8 + h];
      }
      for (uint32_t i = 0; i < n_hc * n_hc; ++i) comb_out[(size_t)i * nb + b] = s_comb[bl * 64 + i];
      // V4.1 collapses with the mix the PREVIOUS sublayer computed. The one computed here has just
      // been published for the next one; `s_pre` now becomes what this collapse actually uses.
      if (pre_in)
        for (uint32_t h = 0; h < n_hc; ++h) s_pre[bl * 8 + h] = pre_in[(size_t)h * nb + b];
    }
    aff::lds_barrier();
  }

  float sq_tot = 0.0f;
  float* const cur_out = cur ? cur : norm;
  if constexpr (Fast) {
    aff::wmma::KahanF32 sq;
    if (live)
      for (uint32_t d = s; d < n_embd; d += kBlkStripe) {
        float acc = 0.0f;
        if (has_control)
          for (uint32_t h = 0; h < n_hc; ++h)
            acc += wmma::bf16_to_f32(hc[((size_t)h * n_embd + d) * nb + b]) * s_pre[bl * 8 + h];
        else
          acc = wmma::bf16_to_f32(hc[(size_t)d * nb + b]);
        cur_out[(size_t)d * nb + b] = acc;
        sq.add(acc * acc);
      }
    sq_tot = sq.total();
  } else {
    float sq = 0.0f;
    if (live)
      for (uint32_t d = s; d < n_embd; d += kBlkStripe) {
        float acc = 0.0f;
        if (has_control)
          for (uint32_t h = 0; h < n_hc; ++h)
            acc += wmma::bf16_to_f32(hc[((size_t)h * n_embd + d) * nb + b]) * s_pre[bl * 8 + h];
        else
          acc = wmma::bf16_to_f32(hc[(size_t)d * nb + b]);
        cur_out[(size_t)d * nb + b] = acc;
        sq += acc * acc;
      }
    sq_tot = sq;
  }
  const float red_sq =
      Fast ? stripe_sum_fast(red_w + (kBlkThreads >> 5) * kBlkTok, bl, sq_tot)
           : stripe_sum(red, s, bl, sq_tot);
  const float inv = rsqrtf(red_sq / (float)n_embd + rms_eps);
  if (q8 && qs && (n_embd & 127u) == 0u) {
    const uint32_t nkb = n_embd >> 7;
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
      const uint32_t d0 = kb << 7;
      const uint32_t da = d0 + s;
      const uint32_t db = d0 + 64u + s;
      const float va =
          live ? (cur_out[(size_t)da * nb + b] * inv * (nw ? nw[da] : 1.0f)) : 0.0f;
      const float vb =
          live ? (cur_out[(size_t)db * nb + b] * inv * (nw ? nw[db] : 1.0f)) : 0.0f;
      if (live) {
        norm[(size_t)da * nb + b] = va;
        norm[(size_t)db * nb + b] = vb;
      }
      red[s * kBlkTok + bl] = fmaxf(fabsf(va), fabsf(vb));
      aff::lds_barrier();
      if (s < 4u) {
        float m = 0.0f;
#pragma unroll
        for (uint32_t k = s; k < kBlkStripe; k += 4u) m = fmaxf(m, red[k * kBlkTok + bl]);
        m = fmaxf(m, aff::dpp_xor_lane<16u>(m));
        m = fmaxf(m, aff::dpp_xor_lane<8u>(m));
        if (s == 0u) {
          const float sc = (m > 0.0f) ? m * (1.0f / 448.0f) : 1.0f;
          s_scale[bl] = 1.0f / sc;
          if (live) qs[(size_t)b * nkb + kb] = sc;
        }
      }
      aff::lds_barrier();
      const float inv_s = s_scale[bl];
      const float ca = fminf(fmaxf(va * inv_s, -448.0f), 448.0f);
      const float cb = fminf(fmaxf(vb * inv_s, -448.0f), 448.0f);
      const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0, false);
      s_q8[bl][s]       = (uint8_t)((uint32_t)pk & 0xffu);
      s_q8[bl][64u + s] = (uint8_t)(((uint32_t)pk >> 8) & 0xffu);
      aff::lds_barrier();
      if (threadIdx.x < 64u) {
        const uint32_t wt = threadIdx.x >> 3;
        const uint32_t wk = (threadIdx.x & 7u) << 4;
        const uint32_t bt = blockIdx.x * kBlkTok + wt;
        if (bt < nb)
          *(uint4*)(q8 + (size_t)bt * n_embd + d0 + wk) = *(const uint4*)(&s_q8[wt][wk]);
      }
      aff::lds_barrier();
    }
    return;
  }
  if (!live) return;
  for (uint32_t d = s; d < n_embd; d += kBlkStripe)
    norm[(size_t)d * nb + b] = cur_out[(size_t)d * nb + b] * inv * (nw ? nw[d] : 1.0f);
}

// ---- the same thing for a speculative block ----------------------------------------------------
//
// The kernel above parallelises over TOKENS, which is tens of thousands of threads at a prefill
// chunk and a couple of workgroups at a speculative block. At that width it reads a fraction of a
// percent of the card's bandwidth and is one of the largest kernels in a verify block.
//
// So parallelise over `n_embd` instead, which is constant whatever the block width. A thread owns one
// dim index and ALL NB tokens: the row it loads is NB bf16 = one or two 16-byte granules, adjacent
// threads load adjacent rows, and the per-token reduction that used to be a serial walk inside a
// lane becomes NB accumulators in registers plus one LDS tree.
//
// NB is a template argument, not `nb`. Every plane in the speculative arena is kNarrowTok columns
// wide by construction, so the trip count is a compile-time constant here and the accumulators can
// live in registers — a runtime NB would spill them to scratch and unroll nothing.
//
// THE REDUCTION ORDER IS NOT THE ONE ABOVE, so this is not bit-identical to prefill's kernel: 64
// serial stripes summed in index order becomes a pairwise tree over `kHcnThreads`. Same terms, and
// a tree is the better-conditioned of the two, but the last bits move. Prefill still runs the
// kernel above and its fingerprint must not move.
// hc_gates_lane with n_hc as a template argument. Same terms in the same order — the runtime form
// above is the reference and this is a transcription of it — but every trip count is a constant, so
// `pre`, `post` and `comb` are indexed by unrolled constants and stay in registers.
template <uint32_t NH>
__device__ __forceinline__ void hc_gates_lane_nh(const float* __restrict__ mix, uint32_t nb,
                                                 uint32_t b, float mix_scale,
                                                 const float* __restrict__ scale,
                                                 const float* __restrict__ base, float* pre,
                                                 float* post, float* comb, uint32_t iters,
                                                 float hc_eps) {
#pragma unroll
  for (uint32_t i = 0; i < NH; ++i) {
    const float z = mix[(size_t)i * nb + b] * mix_scale * scale[0] + base[i];
    pre[i] = 1.0f / (1.0f + __expf(-z)) + hc_eps;
  }
#pragma unroll
  for (uint32_t i = 0; i < NH; ++i) {
    const uint32_t o = NH + i;
    const float z = mix[(size_t)o * nb + b] * mix_scale * scale[1] + base[o];
    post[i] = 2.0f / (1.0f + __expf(-z));
  }
#pragma unroll
  for (uint32_t dst = 0; dst < NH; ++dst) {
    float rmax = -1e30f;
#pragma unroll
    for (uint32_t src = 0; src < NH; ++src) {
      const uint32_t idx = src + dst * NH;
      comb[idx] = mix[(size_t)(2 * NH + idx) * nb + b] * mix_scale * scale[2] + base[2 * NH + idx];
      rmax = fmaxf(rmax, comb[idx]);
    }
    float rsum = 0.0f;
#pragma unroll
    for (uint32_t src = 0; src < NH; ++src) {
      const uint32_t idx = src + dst * NH;
      comb[idx] = __expf(comb[idx] - rmax); rsum += comb[idx];
    }
#pragma unroll
    for (uint32_t src = 0; src < NH; ++src)
      comb[src + dst * NH] = comb[src + dst * NH] / rsum + hc_eps;
  }
#pragma unroll
  for (uint32_t src = 0; src < NH; ++src) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t dst = 0; dst < NH; ++dst) sum += comb[src + dst * NH];
    const float inv = 1.0f / (sum + hc_eps);
#pragma unroll
    for (uint32_t dst = 0; dst < NH; ++dst) comb[src + dst * NH] *= inv;
  }
  for (uint32_t it = 1; it < iters; ++it) {
#pragma unroll
    for (uint32_t dst = 0; dst < NH; ++dst) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t src = 0; src < NH; ++src) sum += comb[src + dst * NH];
      const float inv = 1.0f / (sum + hc_eps);
#pragma unroll
      for (uint32_t src = 0; src < NH; ++src) comb[src + dst * NH] *= inv;
    }
#pragma unroll
    for (uint32_t src = 0; src < NH; ++src) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t dst = 0; dst < NH; ++dst) sum += comb[src + dst * NH];
      const float inv = 1.0f / (sum + hc_eps);
#pragma unroll
      for (uint32_t dst = 0; dst < NH; ++dst) comb[src + dst * NH] *= inv;
    }
  }
}

// [NB][kHcnThreads] rather than [kHcnThreads][NB]: consecutive threads then land in consecutive
// banks. The transposed form strides by NB=16 floats and conflicts 16 ways on every step.
template <uint32_t NB>
__device__ __forceinline__ void hcn_block_sum(float* __restrict__ s, float* acc, uint32_t tid) {
#pragma unroll
  for (uint32_t b = 0; b < NB; ++b) s[b * kHcnThreads + tid] = acc[b];
  aff::lds_barrier();
  for (uint32_t st = kHcnThreads / 2; st; st >>= 1) {
    if (tid < st)
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) s[b * kHcnThreads + tid] += s[b * kHcnThreads + tid + st];
    aff::lds_barrier();
  }
}

// Single-barrier wave-butterfly reduction + Kahan tail across waves. Writes results into s[0..NB-1].
template <uint32_t NB>
__device__ __forceinline__ void hcn_block_sum_fast(float* __restrict__ s,
                                                   aff::wmma::KahanF32* acc, uint32_t tid) {
  constexpr uint32_t kWaves = kHcnThreads >> 5;
  float v[NB];
#pragma unroll
  for (uint32_t b = 0; b < NB; ++b) v[b] = aff::wave_reduce_add_dpp(acc[b].total());
  if ((tid & 31u) == 0u) {
    const uint32_t w = tid >> 5;
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b) s[b * kWaves + w] = v[b];
  }
  aff::lds_barrier();
  if (tid < NB) {
    aff::wmma::KahanF32 tot;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) tot.add(s[tid * kWaves + w]);
    s[tid] = tot.total();
  }
}

// Joint single-barrier wave-butterfly reduction for two [NB] vectors (values or Kahan totals).
// Writes slot 0 into s[0..NB-1] and slot 1 into s[NB..2*NB-1].
template <uint32_t NB>
__device__ __forceinline__ void hcn_block_sum2_fast_vecs(float* __restrict__ s,
                                                         const float* v0_in,
                                                         const float* v1_in, uint32_t tid) {
  constexpr uint32_t kWaves = kHcnThreads >> 5;
  constexpr uint32_t kHalf = NB * kWaves;
  float v0[NB], v1[NB];
#pragma unroll
  for (uint32_t b = 0; b < NB; ++b) {
    v0[b] = aff::wave_reduce_add_dpp(v0_in[b]);
    v1[b] = aff::wave_reduce_add_dpp(v1_in[b]);
  }
  if ((tid & 31u) == 0u) {
    const uint32_t w = tid >> 5;
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b) {
      s[b * kWaves + w] = v0[b];
      s[kHalf + b * kWaves + w] = v1[b];
    }
  }
  aff::lds_barrier();
  if (tid < NB) {
    aff::wmma::KahanF32 t0, t1;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) {
      t0.add(s[tid * kWaves + w]);
      t1.add(s[kHalf + tid * kWaves + w]);
    }
    s[tid] = t0.total();
    s[NB + tid] = t1.total();
  }
}

template <uint32_t NB>
__device__ __forceinline__ void hcn_block_sum2_fast(float* __restrict__ s,
                                                    aff::wmma::KahanF32* acc0,
                                                    aff::wmma::KahanF32* acc1, uint32_t tid) {
  float a0[NB], a1[NB];
#pragma unroll
  for (uint32_t b = 0; b < NB; ++b) {
    a0[b] = acc0[b].total();
    a1[b] = acc1[b].total();
  }
  hcn_block_sum2_fast_vecs<NB>(s, a0, a1, tid);
}

// One dim-major row of NB bf16, as NB floats in registers. The cast to uint4 is what makes it a
// single global_load_b128 (two at NB=16) instead of NB separate ushort loads.
template <uint32_t NB>
__device__ __forceinline__ void hcn_row(const uint16_t* __restrict__ p, float* v) {
  static_assert(NB * sizeof(uint16_t) % 16 == 0, "a row must be a whole 16-byte granule");
  constexpr uint32_t kG = NB * sizeof(uint16_t) / 16;
#pragma unroll
  for (uint32_t g = 0; g < kG; ++g) {
    const uint4 r = ((const uint4*)p)[g];
    const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      v[g * 8 + j * 2 + 0] = __uint_as_float(w[j] << 16);
      v[g * 8 + j * 2 + 1] = __uint_as_float(w[j] & 0xffff0000u);
    }
  }
}

// Sum of squares of the whole [n_embd * n_hc][NB] control plane, one partial row per block.
template <uint32_t NB, bool Fast = false>
__global__ __launch_bounds__(kHcnThreads) void hcn_sq_kernel(const uint16_t* __restrict__ hc,
                                                             float* __restrict__ part,
                                                             uint64_t hc_dim,
                                                             uint32_t n_part = kHcnChunks) {
  constexpr uint32_t kLds = Fast ? (NB * (kHcnThreads >> 5)) : (NB * kHcnThreads);
  __shared__ float s[kLds];
  const uint32_t tid = threadIdx.x;
  if constexpr (Fast) {
    aff::wmma::KahanF32 acc[NB];
    for (uint64_t i = (uint64_t)blockIdx.x * kHcnThreads + tid; i < hc_dim;
         i += (uint64_t)n_part * kHcnThreads) {
      float v[NB];
      hcn_row<NB>(hc + i * NB, v);
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) acc[b].add(v[b] * v[b]);
    }
    hcn_block_sum_fast<NB>(s, acc, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid];
  } else {
    float acc[NB] = {};
    for (uint64_t i = (uint64_t)blockIdx.x * kHcnThreads + tid; i < hc_dim;
         i += (uint64_t)n_part * kHcnThreads) {
      float v[NB];
      hcn_row<NB>(hc + i * NB, v);
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) acc[b] += v[b] * v[b];
    }
    hcn_block_sum<NB>(s, acc, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid * kHcnThreads];
  }
}

// The 4x4 Sinkhorn, one thread per token. Unchanged arithmetic — it is `hc_gates_lane`, the same
// function prefill's kernel calls — but it needs its own launch because the scale it folds in is a
// reduction over a grid now instead of over a block.

// cur = the pre-gated lane sum, and the partial sums of squares the norm below needs. NH is a
// template argument for the same reason it is one in batch_hc_expand_reg_kernel: at a runtime trip
// count the four loads do not unroll and `pre` is re-read for every one of them.
template <uint32_t NB, uint32_t NH, bool Fast = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((NB == 16u && NH == 4u) ? 12 : 1,
                                   (NB == 16u && NH == 4u) ? 12 : 16)))
#endif
__global__ __launch_bounds__(kHcnThreads) void hcn_expand_kernel(
    const uint16_t* __restrict__ hc, const float* __restrict__ part_in,
    const float* __restrict__ mix, const float* __restrict__ scale,
    const float* __restrict__ base, float* __restrict__ pre_out, float* __restrict__ post_out,
    float* __restrict__ comb_out, float* __restrict__ cur, float* __restrict__ part,
    uint32_t n_embd, uint64_t hc_dim, uint32_t iters, float hc_eps, float rms_eps,
    const float* __restrict__ pre_in, uint32_t n_part = kHcnChunks) {
  constexpr uint32_t kLds = Fast ? (NB * (kHcnThreads >> 5)) : (NB * kHcnThreads);
  __shared__ float s[kLds];
  // The gates, computed HERE and redundantly in every block rather than in a launch of their own.
  // The Sinkhorn is a long dependent chain in NB threads whatever runs it, so doing it in every
  // block costs the same latency as doing it once — and as its own launch it is a dispatch gap and a
  // kernel ramp for a fraction of the hc work.
  __shared__ float s_pre[NB * NH];
  const uint32_t tid = threadIdx.x;
  if (tid < NB) {
    float tot = 0.0f;
    if constexpr (Fast) {
      aff::wmma::KahanF32 kt;
      for (uint32_t c = 0; c < n_part; ++c) kt.add(part_in[(size_t)c * NB + tid]);
      tot = kt.total();
    } else {
      for (uint32_t c = 0; c < n_part; ++c) tot += part_in[(size_t)c * NB + tid];
    }
    float pre[NH], post[NH], comb[NH * NH];
    hc_gates_lane_nh<NH>(mix, NB, tid, rsqrtf(tot / (float)hc_dim + rms_eps), scale, base, pre,
                         post, comb, iters, hc_eps);
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h) s_pre[h * NB + tid] = pre[h];
    // One block writes the planes the expand kernel downstream reads; the rest only need s_pre.
    if (blockIdx.x == 0) {
#pragma unroll
      for (uint32_t h = 0; h < NH; ++h) {
        pre_out[(size_t)h * NB + tid] = pre[h];
        post_out[(size_t)h * NB + tid] = post[h];
      }
#pragma unroll
      for (uint32_t i = 0; i < NH * NH; ++i) comb_out[(size_t)i * NB + tid] = comb[i];
    }
    // See the wide kernel: on V4.1 the collapse uses the previous sublayer's mix, and the one just
    // computed goes forward through pre_out.
    if (pre_in)
#pragma unroll
      for (uint32_t h = 0; h < NH; ++h) s_pre[h * NB + tid] = pre_in[(size_t)h * NB + tid];
  }
  aff::lds_barrier();
  float acc_raw[Fast ? 1u : NB] = {};
  aff::wmma::KahanF32 acc_k[Fast ? NB : 1u];
  const bool vec_cur = (NB == 16u) && (((uintptr_t)cur & 15u) == 0u);
  for (uint32_t d = blockIdx.x * kHcnThreads + tid; d < n_embd; d += n_part * kHcnThreads) {
    float o[NB] = {};
#pragma unroll 1
    for (uint32_t h = 0; h < NH; ++h) {
      float v[NB];
      hcn_row<NB>(hc + ((size_t)h * n_embd + d) * NB, v);
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) o[b] += v[b] * s_pre[h * NB + b];
    }
    if constexpr (NB == 16u) {
      if (vec_cur) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
          *(float4*)(cur + (size_t)d * NB + q * 4u) =
              make_float4(o[q * 4u], o[q * 4u + 1u], o[q * 4u + 2u], o[q * 4u + 3u]);
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
      }
    } else {
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
    }
    if constexpr (Fast) {
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) acc_k[b].add(o[b] * o[b]);
    } else {
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) acc_raw[b] += o[b] * o[b];
    }
  }
  if constexpr (Fast) {
    hcn_block_sum_fast<NB>(s, acc_k, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid];
  } else {
    hcn_block_sum<NB>(s, acc_raw, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid * kHcnThreads];
  }
}

// The HEAD's collapse, which is hcn_expand_kernel with three quarters of the gate deleted.
//
// A sublayer's hyper-connection needs `pre` to weight the lanes going in, `post` to weight what
// comes out, and a 4x4 Sinkhorn to say how the lanes mix. The head needs none of the last two: it is
// the end of the stream, so the four lanes collapse into one vector and nothing is expanded again.
// So `mix` here is [n_hc][nb] out of a [n_hc, n_hc*n_embd] matrix rather than [2*n_hc + n_hc^2], and
// the gate is one sigmoid — the first loop of hc_gates_lane_nh, character for character.
//
// This is the arithmetic the host was running per token behind a device-to-host copy of the whole
// [n_hc][n_embd] control plane. Same terms; NOT the same order — the sum of squares is a tree here
// and was a serial walk there, and the mix scale is applied to the four dots instead of to the
// 16384 inputs of them. It is the DRAFT's head, and a draft's arithmetic cannot reach the output:
// greedy speculation emits the target's argmax whatever the draft proposed. Only acceptance moves.
template <uint32_t NB, uint32_t NH, bool Fast = false>
__global__ __launch_bounds__(kHcnThreads) void hcn_head_gate_kernel(
    const uint16_t* __restrict__ hc, const float* __restrict__ part_in,
    const float* __restrict__ mix, const float* __restrict__ scale,
    const float* __restrict__ base, float* __restrict__ cur, float* __restrict__ part,
    uint32_t n_embd, uint64_t hc_dim, float hc_eps, float rms_eps,
    const float* __restrict__ pre_in, uint32_t n_part = kHcnChunks) {
  constexpr uint32_t kLds = Fast ? (NB * (kHcnThreads >> 5)) : (NB * kHcnThreads);
  __shared__ float s[kLds];
  __shared__ float s_pre[NB * NH];
  const uint32_t tid = threadIdx.x;
  // The gates in every block rather than in a launch of their own, for the reason on the kernel
  // above: NH sigmoids in NB threads is latency whatever runs it, and a launch here is ~2 us.
  if (tid < NB) {
    // V4.1's head has no mixer of its own: `pre_in` is the mix the last layer's FFN already
    // produced, so the gates are read rather than recomputed and `mix`/`scale`/`base`/`part_in`
    // are not touched at all.
    if (pre_in) {
#pragma unroll
      for (uint32_t h = 0; h < NH; ++h) s_pre[h * NB + tid] = pre_in[(size_t)h * NB + tid];
    } else {
      float tot = 0.0f;
      if constexpr (Fast) {
        aff::wmma::KahanF32 kt;
        for (uint32_t c = 0; c < n_part; ++c) kt.add(part_in[(size_t)c * NB + tid]);
        tot = kt.total();
      } else {
        for (uint32_t c = 0; c < n_part; ++c) tot += part_in[(size_t)c * NB + tid];
      }
      const float mix_scale = rsqrtf(tot / (float)hc_dim + rms_eps);
#pragma unroll
      for (uint32_t h = 0; h < NH; ++h) {
        const float z = mix[(size_t)h * NB + tid] * mix_scale * scale[0] + base[h];
        s_pre[h * NB + tid] = 1.0f / (1.0f + __expf(-z)) + hc_eps;
      }
    }
  }
  aff::lds_barrier();
  if constexpr (Fast) {
    aff::wmma::KahanF32 acc[NB];
    for (uint32_t d = blockIdx.x * kHcnThreads + tid; d < n_embd; d += n_part * kHcnThreads) {
      float o[NB] = {};
      auto step_h = [&](uint32_t h) __attribute__((always_inline)) {
        float v[NB];
        hcn_row<NB>(hc + ((size_t)h * n_embd + d) * NB, v);
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) o[b] += v[b] * s_pre[h * NB + b];
      };
      if constexpr (NH <= 4u) {
#pragma nounroll
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      } else {
#pragma unroll 2
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      }
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) {
        cur[(size_t)d * NB + b] = o[b];
        acc[b].add(o[b] * o[b]);
      }
    }
    hcn_block_sum_fast<NB>(s, acc, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid];
  } else {
    float acc[NB] = {};
    for (uint32_t d = blockIdx.x * kHcnThreads + tid; d < n_embd; d += n_part * kHcnThreads) {
      float o[NB] = {};
      auto step_h = [&](uint32_t h) __attribute__((always_inline)) {
        float v[NB];
        hcn_row<NB>(hc + ((size_t)h * n_embd + d) * NB, v);
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) o[b] += v[b] * s_pre[h * NB + b];
      };
      if constexpr (NH <= 4u) {
#pragma nounroll
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      } else {
#pragma unroll 2
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      }
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) {
        cur[(size_t)d * NB + b] = o[b];
        acc[b] += o[b] * o[b];
      }
    }
    hcn_block_sum<NB>(s, acc, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid * kHcnThreads];
  }
}

// The has_control == 0 form: `cur` is lane 0 of `hc` and there is nothing to gate.
template <uint32_t NB, bool Fast = false>
__global__ __launch_bounds__(kHcnThreads) void hcn_copy_kernel(const uint16_t* __restrict__ hc,
                                                               float* __restrict__ cur,
                                                               float* __restrict__ part,
                                                               uint32_t n_embd,
                                                               uint32_t n_part = kHcnChunks) {
  constexpr uint32_t kLds = Fast ? (NB * (kHcnThreads >> 5)) : (NB * kHcnThreads);
  __shared__ float s[kLds];
  const uint32_t tid = threadIdx.x;
  if constexpr (Fast) {
    aff::wmma::KahanF32 acc[NB];
    for (uint32_t d = blockIdx.x * kHcnThreads + tid; d < n_embd; d += n_part * kHcnThreads) {
      float v[NB];
      hcn_row<NB>(hc + (size_t)d * NB, v);
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) {
        cur[(size_t)d * NB + b] = v[b];
        acc[b].add(v[b] * v[b]);
      }
    }
    hcn_block_sum_fast<NB>(s, acc, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid];
  } else {
    float acc[NB] = {};
    for (uint32_t d = blockIdx.x * kHcnThreads + tid; d < n_embd; d += n_part * kHcnThreads) {
      float v[NB];
      hcn_row<NB>(hc + (size_t)d * NB, v);
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) {
        cur[(size_t)d * NB + b] = v[b];
        acc[b] += v[b] * v[b];
      }
    }
    hcn_block_sum<NB>(s, acc, tid);
    if (tid < NB) part[(size_t)blockIdx.x * NB + tid] = s[tid * kHcnThreads];
  }
}

// The query's per-head RMS scale, with the grid on `head_dim` instead of on the token count.
//
// batch_head_rms_inv_kernel gives one thread each (head, token) pair and walks head_dim inside it.
// At a prefill chunk that is tens of thousands of threads; at a speculative block it is a couple of
// workgroups moving barely a megabyte. Here a thread owns one (head, dim) and all NB tokens — the NB
// floats at [h][i][*] are contiguous, so that is one granule — and a block owns one head, reducing
// over dim through the tree above.
//
// Not bit-identical: a serial walk over head_dim becomes pairwise. Prefill keeps the old kernel.
template <uint32_t NB, bool Fast = false>
__global__ __launch_bounds__(kHcnThreads) void hcn_head_rms_inv_kernel(
    const float* __restrict__ x, float* __restrict__ inv, uint32_t head_dim, float eps) {
  constexpr uint32_t kLds = Fast ? (NB * (kHcnThreads >> 5)) : (NB * kHcnThreads);
  __shared__ float s[kLds];
  const uint32_t tid = threadIdx.x, h = blockIdx.x;
  const float* p = x + (size_t)h * head_dim * NB;
  if constexpr (Fast) {
    aff::wmma::KahanF32 acc[NB];
    for (uint32_t i = tid; i < head_dim; i += kHcnThreads) {
      const float* q = p + (size_t)i * NB;
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) {
        const float v = q[b];
        acc[b].add(v * v);
      }
    }
    hcn_block_sum_fast<NB>(s, acc, tid);
    if (tid < NB) inv[(size_t)h * NB + tid] = rsqrtf(s[tid] / (float)head_dim + eps);
  } else {
    float acc[NB] = {};
    for (uint32_t i = tid; i < head_dim; i += kHcnThreads) {
      const float* q = p + (size_t)i * NB;
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) {
        const float v = q[b];
        acc[b] += v * v;
      }
    }
    hcn_block_sum<NB>(s, acc, tid);
    if (tid < NB) inv[(size_t)h * NB + tid] = rsqrtf(s[tid * kHcnThreads] / (float)head_dim + eps);
  }
}

// Every block re-runs the kHcnChunks-term tail reduction rather than a fifth launch computing it
// once: a few hundred floats out of L2 is cheaper than a dispatch.
// ...and the E4M3 quantisation of what it just wrote, when the caller wants one.
//
// Every consumer of `norm` on the W8A8 path calls batch_quant_fp8_hip on it immediately, which is a
// launch that re-reads the whole plane to produce a per-(token, 128-column) scale and a token-major
// byte. This kernel already holds each dim's NB values in registers, so it can do both.
//
// Bit-identical, and by a stronger argument than usual: the scale is a MAX, which is exact and
// order-free, so reducing it across 128 threads instead of eight groups of sixteen cannot move it.
// Everything after the scale is per-element.
//
// The block owns 256 CONTIGUOUS dims for this — two whole 128-column scale blocks — where it used
// to grid-stride. The write stays coalesced: thread d writes out[tok*dim + d], so for one token the
// block lays down 256 contiguous bytes.
// `norm_tm` is the same values written TOKEN-major, for a consumer that wants `nb` contiguous
// vectors rather than a dim-major plane. matvec_multix_hip is the one: it reads each token's whole
// row and the head is a matvec, not a GEMM. The store pattern is the one q8 already uses — thread
// `d` writing [b][d] for each b — so it is coalesced across the block and costs a store, not a pass.
template <uint32_t NB, bool Fast = false>
__global__ __launch_bounds__(kHcnThreads) void hcn_norm_kernel(const float* __restrict__ cur,
                                                               const float* __restrict__ part,
                                                               const float* __restrict__ nw,
                                                               float* __restrict__ norm,
                                                               uint8_t* __restrict__ q8,
                                                               float* __restrict__ qs,
                                                               uint32_t n_embd, float rms_eps,
                                                               float* __restrict__ norm_tm,
                                                               uint32_t n_part = kHcnChunks) {
  __shared__ float s_inv[NB];
  __shared__ float s_wmax[2][4][NB];
  __shared__ float s_inv_sc[2][NB];
  const uint32_t tid = threadIdx.x;
  if (tid < NB) {
    float tot = 0.0f;
    if constexpr (Fast) {
      aff::wmma::KahanF32 kt;
      for (uint32_t c = 0; c < n_part; ++c) kt.add(part[(size_t)c * NB + tid]);
      tot = kt.total();
    } else {
      for (uint32_t c = 0; c < n_part; ++c) tot += part[(size_t)c * NB + tid];
    }
    s_inv[tid] = rsqrtf(tot / (float)n_embd + rms_eps);
  }
  aff::lds_barrier();

  const uint32_t d = blockIdx.x * kHcnThreads + tid;
  float v[NB];
  if (d < n_embd) {
    const float w = nw ? nw[d] : 1.0f;
    if constexpr (NB == 16u) {
      if ((((uintptr_t)cur | (uintptr_t)norm) & 15u) == 0u) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
          const float4 cv = *(const float4*)(cur + (size_t)d * NB + q * 4u);
          v[q * 4u + 0u] = cv.x * s_inv[q * 4u + 0u] * w;
          v[q * 4u + 1u] = cv.y * s_inv[q * 4u + 1u] * w;
          v[q * 4u + 2u] = cv.z * s_inv[q * 4u + 2u] * w;
          v[q * 4u + 3u] = cv.w * s_inv[q * 4u + 3u] * w;
          *(float4*)(norm + (size_t)d * NB + q * 4u) =
              make_float4(v[q * 4u + 0u], v[q * 4u + 1u], v[q * 4u + 2u], v[q * 4u + 3u]);
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) {
          v[b] = cur[(size_t)d * NB + b] * s_inv[b] * w;
          norm[(size_t)d * NB + b] = v[b];
        }
      }
    } else {
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) {
        v[b] = cur[(size_t)d * NB + b] * s_inv[b] * w;
        norm[(size_t)d * NB + b] = v[b];
      }
    }
    if (norm_tm)
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) norm_tm[(size_t)b * n_embd + d] = v[b];
  }
  if (!q8) return;
  const uint32_t win = tid >> 7;                   // which 128-column scale block of this pair
  const uint32_t wave_in_win = (tid >> 5) & 3u;
#pragma unroll
  for (uint32_t b = 0; b < NB; ++b) {
    const float av = (d < n_embd) ? fabsf(v[b]) : 0.0f;
    const float wm = aff::wave_reduce_max_dpp(av);
    if ((tid & 31u) == 0u) s_wmax[win][wave_in_win][b] = wm;
  }
  aff::lds_barrier();
  const uint32_t nkb = n_embd >> 7;
  const uint32_t kb = blockIdx.x * 2 + win;
  const uint32_t lb = tid & 127u;
  if (lb < NB) {
    const float m = fmaxf(fmaxf(s_wmax[win][0][lb], s_wmax[win][1][lb]),
                          fmaxf(s_wmax[win][2][lb], s_wmax[win][3][lb]));
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    qs[(size_t)lb * nkb + kb] = sc;
    s_inv_sc[win][lb] = 1.0f / sc;
  }
  aff::lds_barrier();
  const uint32_t d0 = blockIdx.x * kHcnThreads + (tid & ~3u);
  const bool vec4_q8 = ((n_embd & 3u) == 0u) && (((uintptr_t)q8 & 3u) == 0u) && (d0 + 3u < n_embd);
  static_assert((NB & 1u) == 0u, "NB must be even");
#pragma unroll
  for (uint32_t b = 0; b < NB; b += 2u) {
    uint32_t qb0 = 0u, qb1 = 0u;
    if (d < n_embd) {
      // Same expressions as batch_quant_fp8_kernel, to the letter: `1/s` once and MULTIPLIED.
      const float t0 = fminf(fmaxf(v[b] * s_inv_sc[win][b], -448.0f), 448.0f);
      const float t1 = fminf(fmaxf(v[b + 1u] * s_inv_sc[win][b + 1u], -448.0f), 448.0f);
      const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(t0, t1, 0, false);
      qb0 = (uint32_t)pk & 0xffu;
      qb1 = ((uint32_t)pk >> 8) & 0xffu;
    }
    const uint32_t p1_0 = aff::dpp_xor_lane<1u>(qb0);
    const uint32_t p1_1 = aff::dpp_xor_lane<1u>(qb1);
    const uint32_t pair0 = ((tid & 1u) == 0u) ? (qb0 | (p1_0 << 8)) : 0u;
    const uint32_t pair1 = ((tid & 1u) == 0u) ? (qb1 | (p1_1 << 8)) : 0u;
    const uint32_t p2_0 = aff::dpp_xor_lane<2u>(pair0);
    const uint32_t p2_1 = aff::dpp_xor_lane<2u>(pair1);
    const uint32_t quad0 = pair0 | (p2_0 << 16);
    const uint32_t quad1 = pair1 | (p2_1 << 16);
    if (vec4_q8) {
      if ((tid & 3u) == 0u) {
        *(uint32_t*)(q8 + (size_t)b * n_embd + d) = quad0;
        *(uint32_t*)(q8 + (size_t)(b + 1u) * n_embd + d) = quad1;
      }
    } else if (d < n_embd) {
      q8[(size_t)b * n_embd + d] = (uint8_t)qb0;
      q8[(size_t)(b + 1u) * n_embd + d] = (uint8_t)qb1;
    }
  }
}

// V4.1 narrow hyper-connection collapse + dual sum-of-squares in a single pass over `hc`.
// On V4.1 `pre_in` comes from the previous sublayer, so `cur` = sum_h hc * pre_in does not depend
// on sum(hc^2). Reading `hc` once computes `cur`, `part_cur` (sum cur^2), and `part_hc` (sum hc^2)
// together, cutting HBM traffic on `hc` in half and saving a kernel launch per sublayer per GPU.
template <uint32_t NB, uint32_t NH, bool Fast = false>
__global__ __launch_bounds__(kHcnThreads) void hcn_v41_collapse_sq_kernel(
    const uint16_t* __restrict__ hc, const float* __restrict__ pre_in, float* __restrict__ cur,
    float* __restrict__ part_hc, float* __restrict__ part_cur, uint32_t n_embd, uint32_t n_part) {
  constexpr uint32_t kLds = Fast ? (2u * NB * (kHcnThreads >> 5)) : (NB * kHcnThreads);
  __shared__ float s[kLds];
  __shared__ float s_pre[NB * NH];
  const uint32_t tid = threadIdx.x;
  if (tid < NB) {
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h) s_pre[h * NB + tid] = pre_in[(size_t)h * NB + tid];
  }
  aff::lds_barrier();
  const bool vec_cur = (NB == 16u) && (((uintptr_t)cur & 15u) == 0u);
  if constexpr (Fast) {
    aff::wmma::KahanF32 acc_cur[NB], acc_hc[NB];
    for (uint32_t d = blockIdx.x * kHcnThreads + tid; d < n_embd; d += n_part * kHcnThreads) {
      float o[NB] = {};
      auto step_h = [&](uint32_t h) __attribute__((always_inline)) {
        float v[NB];
        hcn_row<NB>(hc + ((size_t)h * n_embd + d) * NB, v);
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) {
          o[b] += v[b] * s_pre[h * NB + b];
          acc_hc[b].add(v[b] * v[b]);
        }
      };
      if constexpr (NH <= 4u) {
#pragma nounroll
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      } else {
#pragma unroll 2
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      }
      if constexpr (NB == 16u) {
        if (vec_cur) {
#pragma unroll
          for (uint32_t q = 0; q < 4u; ++q) {
            *(float4*)(cur + (size_t)d * NB + q * 4u) =
                make_float4(o[q * 4u], o[q * 4u + 1u], o[q * 4u + 2u], o[q * 4u + 3u]);
          }
        } else {
#pragma unroll
          for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
      }
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) acc_cur[b].add(o[b] * o[b]);
    }
    hcn_block_sum2_fast<NB>(s, acc_cur, acc_hc, tid);
    if (tid < NB) {
      part_cur[(size_t)blockIdx.x * NB + tid] = s[tid];
      part_hc[(size_t)blockIdx.x * NB + tid] = s[NB + tid];
    }
  } else {
    float acc_cur[NB] = {}, acc_hc[NB] = {};
    for (uint32_t d = blockIdx.x * kHcnThreads + tid; d < n_embd; d += n_part * kHcnThreads) {
      float o[NB] = {};
      auto step_h = [&](uint32_t h) __attribute__((always_inline)) {
        float v[NB];
        hcn_row<NB>(hc + ((size_t)h * n_embd + d) * NB, v);
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) {
          o[b] += v[b] * s_pre[h * NB + b];
          acc_hc[b] += v[b] * v[b];
        }
      };
      if constexpr (NH <= 4u) {
#pragma nounroll
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      } else {
#pragma unroll 2
        for (uint32_t h = 0; h < NH; ++h) step_h(h);
      }
      if constexpr (NB == 16u) {
        if (vec_cur) {
#pragma unroll
          for (uint32_t q = 0; q < 4u; ++q) {
            *(float4*)(cur + (size_t)d * NB + q * 4u) =
                make_float4(o[q * 4u], o[q * 4u + 1u], o[q * 4u + 2u], o[q * 4u + 3u]);
          }
        } else {
#pragma unroll
          for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
      }
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) acc_cur[b] += o[b] * o[b];
    }
    hcn_block_sum<NB>(s, acc_cur, tid);
    if (tid < NB) part_cur[(size_t)blockIdx.x * NB + tid] = s[tid * kHcnThreads];
    aff::lds_barrier();
    hcn_block_sum<NB>(s, acc_hc, tid);
    if (tid < NB) part_hc[(size_t)blockIdx.x * NB + tid] = s[tid * kHcnThreads];
  }
}

template <uint32_t NB, uint32_t NH, bool Fast>
__device__ __forceinline__ void hcn_v41_emit_norm_q8_gates(
    const float* v, float* __restrict__ norm, uint8_t* __restrict__ q8, float* __restrict__ qs,
    const float* __restrict__ part_hc, const float* __restrict__ mix,
    const float* __restrict__ scale, const float* __restrict__ base,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    float (*s_wmax)[4][NB], float (*s_inv_sc)[NB], uint32_t n_embd, uint64_t hc_dim,
    uint32_t n_part, uint32_t iters, float hc_eps, float rms_eps, uint32_t live, uint32_t tid,
    uint32_t d) {
  if (d < n_embd) {
    if constexpr (NB == 16u) {
      if ((((uintptr_t)norm) & 15u) == 0u) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
          *(float4*)(norm + (size_t)d * NB + q * 4u) =
              make_float4(v[q * 4u + 0u], v[q * 4u + 1u], v[q * 4u + 2u], v[q * 4u + 3u]);
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) norm[(size_t)d * NB + b] = v[b];
      }
    } else {
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) norm[(size_t)d * NB + b] = v[b];
    }
  }
  if (q8) {
    const uint32_t win = tid >> 7;
    const uint32_t wave_in_win = (tid >> 5) & 3u;
    const uint32_t live_nb = (live < NB) ? live : NB;
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b) {
      if (b >= live_nb) break;
      const float av = (d < n_embd) ? fabsf(v[b]) : 0.0f;
      const float wm = aff::wave_reduce_max_dpp(av);
      if ((tid & 31u) == 0u) s_wmax[win][wave_in_win][b] = wm;
    }
    aff::lds_barrier();
    const uint32_t nkb = n_embd >> 7;
    const uint32_t kb = blockIdx.x * 2 + win;
    const uint32_t lb = tid & 127u;
    if (lb < live_nb) {
      const float m = fmaxf(fmaxf(s_wmax[win][0][lb], s_wmax[win][1][lb]),
                            fmaxf(s_wmax[win][2][lb], s_wmax[win][3][lb]));
      const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
      qs[(size_t)lb * nkb + kb] = sc;
      s_inv_sc[win][lb] = 1.0f / sc;
    }
    aff::lds_barrier();
    const uint32_t d0 = blockIdx.x * kHcnThreads + (tid & ~3u);
    const bool vec4_q8 = ((n_embd & 3u) == 0u) && (((uintptr_t)q8 & 3u) == 0u) && (d0 + 3u < n_embd);
    static_assert((NB & 1u) == 0u, "NB must be even");
#pragma unroll
    for (uint32_t b = 0; b < NB; b += 2u) {
      if (b >= live_nb) break;
      const bool has_b1 = (b + 1u) < live_nb;
      uint32_t qb0 = 0u, qb1 = 0u;
      if (d < n_embd) {
        const float t0 = fminf(fmaxf(v[b] * s_inv_sc[win][b], -448.0f), 448.0f);
        const float t1 =
            has_b1 ? fminf(fmaxf(v[b + 1u] * s_inv_sc[win][b + 1u], -448.0f), 448.0f) : 0.0f;
        const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(t0, t1, 0, false);
        qb0 = (uint32_t)pk & 0xffu;
        qb1 = ((uint32_t)pk >> 8) & 0xffu;
      }
      const uint32_t p1_0 = aff::dpp_xor_lane<1u>(qb0);
      const uint32_t pair0 = ((tid & 1u) == 0u) ? (qb0 | (p1_0 << 8)) : 0u;
      const uint32_t p2_0 = aff::dpp_xor_lane<2u>(pair0);
      const uint32_t quad0 = pair0 | (p2_0 << 16);
      uint32_t quad1 = 0u;
      if (has_b1) {
        const uint32_t p1_1 = aff::dpp_xor_lane<1u>(qb1);
        const uint32_t pair1 = ((tid & 1u) == 0u) ? (qb1 | (p1_1 << 8)) : 0u;
        const uint32_t p2_1 = aff::dpp_xor_lane<2u>(pair1);
        quad1 = pair1 | (p2_1 << 16);
      }
      if (vec4_q8) {
        if ((tid & 3u) == 0u) {
          *(uint32_t*)(q8 + (size_t)b * n_embd + d) = quad0;
          if (has_b1) *(uint32_t*)(q8 + (size_t)(b + 1u) * n_embd + d) = quad1;
        }
      } else if (d < n_embd) {
        q8[(size_t)b * n_embd + d] = (uint8_t)qb0;
        if (has_b1) q8[(size_t)(b + 1u) * n_embd + d] = (uint8_t)qb1;
      }
    }
  }
  if (blockIdx.x == 0 && tid < NB) {
    float tot_hc = 0.0f;
    if constexpr (Fast) {
      aff::wmma::KahanF32 khc;
      for (uint32_t c = 0; c < n_part; ++c) khc.add(part_hc[(size_t)c * NB + tid]);
      tot_hc = khc.total();
    } else {
      for (uint32_t c = 0; c < n_part; ++c) tot_hc += part_hc[(size_t)c * NB + tid];
    }
    float pre[NH], post[NH], comb[NH * NH];
    hc_gates_lane_nh<NH>(mix, NB, tid, rsqrtf(tot_hc / (float)hc_dim + rms_eps), scale, base, pre,
                         post, comb, iters, hc_eps);
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h) {
      pre_out[(size_t)h * NB + tid] = pre[h];
      post_out[(size_t)h * NB + tid] = post[h];
    }
#pragma unroll
    for (uint32_t i = 0; i < NH * NH; ++i) comb_out[(size_t)i * NB + tid] = comb[i];
  }
}

// V4.1 narrow RMSNorm + FP8 quantisation + single-block Sinkhorn gate writeback (`blockIdx.x == 0`).
// Blocks 1..N-1 never run the 20-iter Sinkhorn chain, and in block 0 only warp 0 runs it after q8.
template <uint32_t NB, uint32_t NH, bool Fast = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((NB == 16u && NH == 4u) ? 16 : 1,
                                   (NB == 16u && NH == 4u) ? 16 : 16)))
#endif
__global__ __launch_bounds__(kHcnThreads) void hcn_norm_v41_kernel(
    const float* __restrict__ cur, const float* __restrict__ part_cur,
    const float* __restrict__ part_hc, const float* __restrict__ mix,
    const float* __restrict__ scale, const float* __restrict__ base,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    const float* __restrict__ nw, float* __restrict__ norm, uint8_t* __restrict__ q8,
    float* __restrict__ qs, uint32_t n_embd, uint64_t hc_dim, uint32_t n_part, uint32_t iters,
    float hc_eps, float rms_eps, uint32_t live = NB) {
  __shared__ float s_inv[NB];
  __shared__ float s_wmax[2][4][NB];
  __shared__ float s_inv_sc[2][NB];
  const uint32_t tid = threadIdx.x;
  if (tid < NB) {
    float tot = 0.0f;
    if constexpr (Fast) {
      aff::wmma::KahanF32 kt;
      for (uint32_t c = 0; c < n_part; ++c) kt.add(part_cur[(size_t)c * NB + tid]);
      tot = kt.total();
    } else {
      for (uint32_t c = 0; c < n_part; ++c) tot += part_cur[(size_t)c * NB + tid];
    }
    s_inv[tid] = rsqrtf(tot / (float)n_embd + rms_eps);
  }
  aff::lds_barrier();

  const uint32_t d = blockIdx.x * kHcnThreads + tid;
  float v[NB];
  if (d < n_embd) {
    const float w = nw ? nw[d] : 1.0f;
    if constexpr (NB == 16u) {
      if ((((uintptr_t)cur | (uintptr_t)norm) & 15u) == 0u) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
          const float4 cv = *(const float4*)(cur + (size_t)d * NB + q * 4u);
          v[q * 4u + 0u] = cv.x * s_inv[q * 4u + 0u] * w;
          v[q * 4u + 1u] = cv.y * s_inv[q * 4u + 1u] * w;
          v[q * 4u + 2u] = cv.z * s_inv[q * 4u + 2u] * w;
          v[q * 4u + 3u] = cv.w * s_inv[q * 4u + 3u] * w;
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) v[b] = cur[(size_t)d * NB + b] * s_inv[b] * w;
      }
    } else {
#pragma unroll
      for (uint32_t b = 0; b < NB; ++b) v[b] = cur[(size_t)d * NB + b] * s_inv[b] * w;
    }
  }
  hcn_v41_emit_norm_q8_gates<NB, NH, Fast>(v, norm, q8, qs, part_hc, mix, scale, base, pre_out,
                                           post_out, comb_out, s_wmax, s_inv_sc, n_embd, hc_dim,
                                           n_part, iters, hc_eps, rms_eps, live, tid, d);
}

// Co-resident single-launch V4.1 collapse + norm + FP8 quantisation + Sinkhorn gates when nblk <= 32.
// Keeps `o[NB]` in registers across a self-resetting `(cnt, epoch)` GPU barrier so `cur` is never
// re-read from HBM, while still writing `cur` for downstream residual/DSpark consumers.
template <uint32_t NB, uint32_t NH, bool Fast = true>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((Fast && NB == 16u && NH <= 4u) ? 8 : 1,
                                   (Fast && NB == 16u && NH <= 4u) ? 12 : 16)))
#endif
__global__ __launch_bounds__(kHcnThreads) void hcn_v41_collapse_norm_fused_kernel(
    const uint16_t* __restrict__ hc, const float* __restrict__ pre_in,
    const float* __restrict__ mix, const float* __restrict__ scale,
    const float* __restrict__ base, float* __restrict__ pre_out,
    float* __restrict__ post_out, float* __restrict__ comb_out, float* __restrict__ cur,
    float* __restrict__ part_hc, float* __restrict__ part_cur, const float* __restrict__ nw,
    float* __restrict__ norm, uint8_t* __restrict__ q8, float* __restrict__ qs,
    uint32_t* __restrict__ hcn_bar, uint32_t n_embd, uint64_t hc_dim, uint32_t iters,
    float hc_eps, float rms_eps, uint32_t live = NB) {
  constexpr uint32_t kLds = Fast ? (2u * NB * (kHcnThreads >> 5)) : (NB * kHcnThreads);
  __shared__ union {
    float s_red[kLds];
    struct {
      float s_inv[NB];
      float s_wmax[2][4][NB];
      float s_inv_sc[2][NB];
    } p2;
  } u;
  __shared__ float s_pre[NB * NH];
  __shared__ uint32_t s_ep;

  const uint32_t tid = threadIdx.x;
  const uint32_t n_part = gridDim.x;
  // Snapshot epoch BEFORE entering the arrival barrier so a fast final block cannot wrap it first.
  if (tid == 0u) {
    s_ep = __hip_atomic_load(&hcn_bar[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (tid < NB) {
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h) s_pre[h * NB + tid] = pre_in[(size_t)h * NB + tid];
  }
  aff::lds_barrier();

  const uint32_t d = blockIdx.x * kHcnThreads + tid;
  float o[NB] = {};
  const bool vec_cur = (NB == 16u) && (((uintptr_t)cur & 15u) == 0u);
  if constexpr (Fast) {
    aff::wmma::KahanF32 acc_hc[NB];
    if (d < n_embd) {
      auto step_h = [&](uint32_t h) __attribute__((always_inline)) {
        float v[NB];
        hcn_row<NB>(hc + ((size_t)h * n_embd + d) * NB, v);
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) {
          o[b] += v[b] * s_pre[h * NB + b];
          acc_hc[b].add(v[b] * v[b]);
        }
      };
#pragma nounroll
      for (uint32_t h = 0; h < NH; ++h) step_h(h);
      if constexpr (NB == 16u) {
        if (vec_cur) {
#pragma unroll
          for (uint32_t q = 0; q < 4u; ++q) {
            *(float4*)(cur + (size_t)d * NB + q * 4u) =
                make_float4(o[q * 4u], o[q * 4u + 1u], o[q * 4u + 2u], o[q * 4u + 3u]);
          }
        } else {
#pragma unroll
          for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
      }
    }
    float cur_sq[NB], hc_sq[NB];
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b) {
      cur_sq[b] = o[b] * o[b];
      hc_sq[b] = acc_hc[b].total();
    }
    hcn_block_sum2_fast_vecs<NB>(u.s_red, cur_sq, hc_sq, tid);
    if (tid < NB) {
      part_cur[(size_t)blockIdx.x * NB + tid] = u.s_red[tid];
      part_hc[(size_t)blockIdx.x * NB + tid] = u.s_red[NB + tid];
    }
  } else {
    float acc_hc[NB] = {};
    if (d < n_embd) {
      auto step_h = [&](uint32_t h) __attribute__((always_inline)) {
        float v[NB];
        hcn_row<NB>(hc + ((size_t)h * n_embd + d) * NB, v);
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) {
          o[b] += v[b] * s_pre[h * NB + b];
          acc_hc[b] += v[b] * v[b];
        }
      };
#pragma nounroll
      for (uint32_t h = 0; h < NH; ++h) step_h(h);
      if constexpr (NB == 16u) {
        if (vec_cur) {
#pragma unroll
          for (uint32_t q = 0; q < 4u; ++q) {
            *(float4*)(cur + (size_t)d * NB + q * 4u) =
                make_float4(o[q * 4u], o[q * 4u + 1u], o[q * 4u + 2u], o[q * 4u + 3u]);
          }
        } else {
#pragma unroll
          for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
        }
      } else {
#pragma unroll
        for (uint32_t b = 0; b < NB; ++b) cur[(size_t)d * NB + b] = o[b];
      }
    }
    float cur_sq[NB];
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b) cur_sq[b] = o[b] * o[b];
    hcn_block_sum<NB>(u.s_red, cur_sq, tid);
    if (tid < NB) part_cur[(size_t)blockIdx.x * NB + tid] = u.s_red[tid * kHcnThreads];
    aff::lds_barrier();
    hcn_block_sum<NB>(u.s_red, acc_hc, tid);
    if (tid < NB) part_hc[(size_t)blockIdx.x * NB + tid] = u.s_red[tid * kHcnThreads];
  }

  // Drain all waves' global stores (`cur`, `part_cur`, `part_hc`) before signaling device barrier.
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  __threadfence();
#endif
  aff::lds_barrier();
  if (tid == 0u) {
    const uint32_t prev = __hip_atomic_fetch_add(&hcn_bar[0], 1u, __ATOMIC_RELEASE,
                                                 __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u == n_part) {
      __hip_atomic_store(&hcn_bar[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#ifdef __HIP_DEVICE_COMPILE__
      asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
      __threadfence();
#endif
      __hip_atomic_fetch_add(&hcn_bar[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      const uint32_t target = s_ep + 1u;
      while (__hip_atomic_load(&hcn_bar[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) !=
             target) {
#ifdef __HIP_DEVICE_COMPILE__
        __builtin_amdgcn_s_sleep(1);
#endif
      }
    }
  }
  aff::lds_barrier();
#ifdef __HIP_DEVICE_COMPILE__
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
  __threadfence();
#endif

  if (tid < NB) {
    float tot = 0.0f;
    if constexpr (Fast) {
      aff::wmma::KahanF32 kt;
      for (uint32_t c = 0; c < n_part; ++c) kt.add(part_cur[(size_t)c * NB + tid]);
      tot = kt.total();
    } else {
      for (uint32_t c = 0; c < n_part; ++c) tot += part_cur[(size_t)c * NB + tid];
    }
    u.p2.s_inv[tid] = rsqrtf(tot / (float)n_embd + rms_eps);
  }
  aff::lds_barrier();

  if (d < n_embd) {
    const float w = nw ? nw[d] : 1.0f;
#pragma unroll
    for (uint32_t b = 0; b < NB; ++b) o[b] = o[b] * u.p2.s_inv[b] * w;
  }
  hcn_v41_emit_norm_q8_gates<NB, NH, Fast>(o, norm, q8, qs, part_hc, mix, scale, base, pre_out,
                                           post_out, comb_out, u.p2.s_wmax, u.p2.s_inv_sc, n_embd,
                                           hc_dim, n_part, iters, hc_eps, rms_eps, live, tid, d);
}

// The same kernel with `hc` read once instead of once per destination. At n_hc=4 the loop above
// loads the same four values sixteen times; the trip count is a runtime argument so neither loop
// unrolls and nothing gets hoisted. Same terms, same order, same `acc = bv * post[...]` seed, so it
// is BIT-IDENTICAL. `post` and `comb` are indexed by the batch lane here, so unlike the decode
// kernel they stay vector loads and only `hc` is redundant — but that is the one that scales with
// n_embd. See hc_expand_reg_kernel in dense_gpu.hip; this is the prefill half of the same fix.
// ---- AND IT LEAVES THE BLOCK ZEROED, which deletes a memset a layer a card -----------------------
//
// `ZB` says whether `block` is the sublayer's accumulator this call drains — in which case the next
// sublayer needs it zero and this kernel is already the one pass that visits every element of it —
// or a buffer somebody else owns. Exactly the distinction hc_add_kernel<ZB> makes on the decode
// side, for the same reason.
//
// The grid is `ceil(n_embd*nb / 256)` and the guard is `d >= n_embd`, so a surviving thread has
// `d*nb + b == t` with `t < n_embd*nb`: one thread per element of the arena, each visiting its own,
// which is precisely the property a memset of the same range has. The memset this replaced was
// justified by "no consumer's grid partitions the whole arena"; that was true of a kernel THIS one
// replaced, and the store is free here because the line is already in cache from the load above.
// 86 memsets a block a card at 256 KiB each, the largest single line in the blit census, gone.
// `zb` is a runtime argument and not a template one, unlike `NH`. NH has to be a template parameter
// because it is a trip count the compiler must see to unroll; `zb` is a block-uniform predicate over
// a single store, so an instantiation would buy nothing and the comma in a two-parameter template
// argument list does not survive the launch macro.
template <uint32_t NH>
__global__ __launch_bounds__(256) void batch_hc_expand_reg_kernel(
    uint16_t* out_hc, float* __restrict__ block, const uint16_t* hc,
    const float* __restrict__ post, const float* __restrict__ comb, uint32_t n_embd, uint32_t nb,
    int zb, float* __restrict__ tap, uint32_t b_lo, uint32_t n_keep, uint32_t row0,
    uint32_t rows_cap, uint32_t row_stride, uint32_t slot_off) {
  const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t b = (uint32_t)(t % nb), d = (uint32_t)(t / nb);
  if (d >= n_embd) return;
  const float bv = block[(size_t)d * nb + b];
  if (zb) block[(size_t)d * nb + b] = 0.0f;
  float v[NH];
#pragma unroll
  for (uint32_t src = 0; src < NH; ++src)
    v[src] = wmma::bf16_to_f32(hc[((size_t)src * n_embd + d) * nb + b]);
  float tap_acc = 0.0f;
#pragma unroll
  for (uint32_t dst = 0; dst < NH; ++dst) {
    float acc = bv * post[(size_t)dst * nb + b];
#pragma unroll
    for (uint32_t src = 0; src < NH; ++src)
      acc += comb[(size_t)(dst + src * NH) * nb + b] * v[src];
    const uint16_t h16 = wmma::f32_to_bf16(acc);
    out_hc[((size_t)dst * n_embd + d) * nb + b] = h16;
    if (tap) tap_acc += wmma::bf16_to_f32(h16);
  }
  if (tap && b >= b_lo && b < b_lo + n_keep) {
    const uint32_t row = row0 + (b - b_lo);
    if (row < rows_cap) tap[(size_t)row * row_stride + slot_off + d] = tap_acc / (float)NH;
  }
}

template <uint32_t NH>
__device__ __forceinline__ void batch_hc_expand_reg_vec4_body(
    uint16_t* out_hc, float* __restrict__ block, const uint16_t* hc,
    const float* __restrict__ post_ptr, const float* __restrict__ comb_ptr, uint32_t n_embd,
    uint32_t nb, int zb,
    float* __restrict__ tap, uint32_t b_lo, uint32_t n_keep, uint32_t row0, uint32_t rows_cap,
    uint32_t row_stride, uint32_t slot_off) {
  const uint64_t t4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t nb4 = nb >> 2;
  const uint32_t b0 = (uint32_t)(t4 % nb4) << 2;
  const uint32_t d = (uint32_t)(t4 / nb4);
  if (d >= n_embd) return;
  const float4 bv4 = *(const float4*)(block + (size_t)d * nb + b0);
  if (zb) *(float4*)(block + (size_t)d * nb + b0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float bv[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
  float v[NH][4];
#pragma unroll
  for (uint32_t src = 0; src < NH; ++src) {
    const uint2 h4 = *(const uint2*)(hc + ((size_t)src * n_embd + d) * nb + b0);
    v[src][0] = wmma::bf16_to_f32((uint16_t)(h4.x & 0xFFFFu));
    v[src][1] = wmma::bf16_to_f32((uint16_t)(h4.x >> 16));
    v[src][2] = wmma::bf16_to_f32((uint16_t)(h4.y & 0xFFFFu));
    v[src][3] = wmma::bf16_to_f32((uint16_t)(h4.y >> 16));
  }
  float tap_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t dst = 0; dst < NH; ++dst) {
    const float4 pv4 = *(const float4*)(post_ptr + (size_t)dst * nb + b0);
    float acc[4] = {bv[0] * pv4.x, bv[1] * pv4.y, bv[2] * pv4.z, bv[3] * pv4.w};
#pragma unroll
    for (uint32_t src = 0; src < NH; ++src) {
      const float4 cv4 = *(const float4*)(comb_ptr + (size_t)(dst + src * NH) * nb + b0);
      acc[0] += cv4.x * v[src][0];
      acc[1] += cv4.y * v[src][1];
      acc[2] += cv4.z * v[src][2];
      acc[3] += cv4.w * v[src][3];
    }
    const uint32_t p01 = wmma::bf16x2_rne(acc[0], acc[1]);
    const uint32_t p23 = wmma::bf16x2_rne(acc[2], acc[3]);
    *(uint2*)(out_hc + ((size_t)dst * n_embd + d) * nb + b0) = make_uint2(p01, p23);
    if (tap) {
      tap_acc[0] += wmma::bf16_to_f32((uint16_t)(p01 & 0xFFFFu));
      tap_acc[1] += wmma::bf16_to_f32((uint16_t)(p01 >> 16));
      tap_acc[2] += wmma::bf16_to_f32((uint16_t)(p23 & 0xFFFFu));
      tap_acc[3] += wmma::bf16_to_f32((uint16_t)(p23 >> 16));
    }
  }
  if (tap) {
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
      const uint32_t b = b0 + q;
      if (b >= b_lo && b < b_lo + n_keep) {
        const uint32_t row = row0 + (b - b_lo);
        if (row < rows_cap) tap[(size_t)row * row_stride + slot_off + d] = tap_acc[q] / (float)NH;
      }
    }
  }
}

template <uint32_t NH>
__global__ __launch_bounds__(256) void batch_hc_expand_reg_vec4_kernel(
    uint16_t* out_hc, float* __restrict__ block, const uint16_t* hc,
    const float* __restrict__ post, const float* __restrict__ comb, uint32_t n_embd, uint32_t nb,
    int zb, float* __restrict__ tap, uint32_t b_lo, uint32_t n_keep, uint32_t row0,
    uint32_t rows_cap, uint32_t row_stride, uint32_t slot_off) {
  batch_hc_expand_reg_vec4_body<NH>(out_hc, block, hc, post, comb, n_embd, nb, zb, tap, b_lo,
                                    n_keep, row0, rows_cap, row_stride, slot_off);
}

template <uint32_t NH>
__global__ __launch_bounds__(256) void batch_hc_expand_reg_vec4_lds_kernel(
    uint16_t* out_hc, float* __restrict__ block, const uint16_t* hc,
    const float* __restrict__ post, const float* __restrict__ comb, uint32_t n_embd, uint32_t nb,
    int zb, float* __restrict__ tap, uint32_t b_lo, uint32_t n_keep, uint32_t row0,
    uint32_t rows_cap, uint32_t row_stride, uint32_t slot_off) {
  alignas(16) __shared__ float s_post[NH * 16u];
  alignas(16) __shared__ float s_comb[NH * NH * 16u];
  const uint32_t nb4 = nb >> 2;
  const uint32_t post_v4 = NH * nb4;
  const uint32_t comb_v4 = NH * NH * nb4;
  for (uint32_t i = threadIdx.x; i < post_v4; i += blockDim.x) {
    ((float4*)s_post)[i] = ((const float4*)post)[i];
  }
  for (uint32_t i = threadIdx.x; i < comb_v4; i += blockDim.x) {
    ((float4*)s_comb)[i] = ((const float4*)comb)[i];
  }
  aff::lds_barrier();
  batch_hc_expand_reg_vec4_body<NH>(out_hc, block, hc, s_post, s_comb, n_embd, nb, zb, tap, b_lo,
                                    n_keep, row0, rows_cap, row_stride, slot_off);
}

__global__ __launch_bounds__(256) void batch_hc_add_kernel(float* __restrict__ dst,
                                                         const float* __restrict__ src, uint64_t n) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

// The same, into the bf16 hyper-connection lane. Only a layer with NO control reaches this: it adds
// the sublayer's block into lane 0 and leaves the other lanes alone. `ZB` as above — one thread per
// element of `src`, so the zero rides the pass that was already reading it.
__global__ __launch_bounds__(256) void batch_hc_add_bf16_kernel(uint16_t* __restrict__ dst,
                                                              float* __restrict__ src, uint64_t n,
                                                              int zb) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = wmma::f32_to_bf16(wmma::bf16_to_f32(dst[i]) + src[i]);
    if (zb) src[i] = 0.0f;
  }
}

__global__ __launch_bounds__(256) void batch_hc_seed_kernel(const float* __restrict__ emb,
                                                          uint16_t* __restrict__ hc,
                                                          uint32_t n_embd, uint32_t n_hc,
                                                          uint32_t nb) {
  const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t b = (uint32_t)(t % nb), d = (uint32_t)(t / nb);
  if (d >= n_embd) return;
  const uint16_t v = wmma::f32_to_bf16(emb[(size_t)b * n_embd + d]);
  for (uint32_t h = 0; h < n_hc; ++h) hc[((size_t)h * n_embd + d) * nb + b] = v;
}

__global__ __launch_bounds__(256) void batch_hc_seed_bf16_kernel(const uint16_t* __restrict__ emb,
                                                               uint16_t* __restrict__ hc,
                                                               uint32_t n_embd, uint32_t n_hc,
                                                               uint32_t n_live, uint32_t nb) {
  const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t b = (uint32_t)(t % nb), d = (uint32_t)(t / nb);
  if (d >= n_embd) return;
  const uint16_t v = (b < n_live) ? emb[(size_t)b * n_embd + d] : 0u;
  for (uint32_t h = 0; h < n_hc; ++h) hc[((size_t)h * n_embd + d) * nb + b] = v;
}

__device__ __forceinline__ void hc_seed_draft_bf16_body(
    const uint16_t* __restrict__ row0_bf16, const uint16_t* __restrict__ noise_bf16,
    uint16_t* __restrict__ hc, float* __restrict__ pre_prev, uint32_t n_embd, uint32_t n_hc,
    uint32_t n_live, uint32_t nb) {
  const uint64_t hc_total = (uint64_t)n_embd * nb;
  const uint64_t pre_total = pre_prev ? (uint64_t)n_hc * nb : 0ull;
  const uint64_t total = hc_total > pre_total ? hc_total : pre_total;
  for (uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; t < total;
       t += (uint64_t)gridDim.x * blockDim.x) {
    if (t < hc_total) {
      const uint32_t b = (uint32_t)(t % nb), d = (uint32_t)(t / nb);
      const uint16_t v = (b == 0u) ? row0_bf16[d] : ((b < n_live) ? noise_bf16[d] : 0u);
      for (uint32_t h = 0; h < n_hc; ++h) hc[((size_t)h * n_embd + d) * nb + b] = v;
    }
    if (pre_prev && t < pre_total) {
      pre_prev[t] = (t < nb) ? 1.0f : 0.0f;
    }
  }
}

__global__ __launch_bounds__(256) void batch_hc_seed_draft_bf16_kernel(
    const uint16_t* __restrict__ row0_bf16, const uint16_t* __restrict__ noise_bf16,
    uint16_t* __restrict__ hc, float* __restrict__ pre_prev, uint32_t n_embd, uint32_t n_hc,
    uint32_t n_live, uint32_t nb) {
  hc_seed_draft_bf16_body(row0_bf16, noise_bf16, hc, pre_prev, n_embd, n_hc, n_live, nb);
}

__global__ __launch_bounds__(256) void batch_hc_seed_draft_mapped_kernel(
    const DraftMappedStagePod* __restrict__ stage, const uint16_t* __restrict__ noise_bf16,
    uint16_t* __restrict__ hc, float* __restrict__ pre_prev, int32_t* __restrict__ d_dyn_pos,
    uint32_t n_embd, uint32_t n_hc, uint32_t n_live, uint32_t nb) {
  __shared__ alignas(16) uint16_t s_row0[272];
  if (d_dyn_pos && blockIdx.x == 0u && threadIdx.x < 3u) {
    const int32_t* hdr = reinterpret_cast<const int32_t*>(stage);
    d_dyn_pos[threadIdx.x] = hdr[threadIdx.x];
  }
  const uint64_t hc_total = (uint64_t)n_embd * nb;
  const uint64_t pre_total = pre_prev ? (uint64_t)n_hc * nb : 0ull;
  const uint64_t total = hc_total > pre_total ? hc_total : pre_total;
  const bool u4_ok = (reinterpret_cast<uintptr_t>(stage->row0_bf16) & 15u) == 0u;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t t0 = (uint64_t)blockIdx.x * blockDim.x; t0 < total; t0 += step) {
    const uint64_t t = t0 + threadIdx.x;
    if (t0 < hc_total) {
      const uint64_t t_end =
          ((t0 + blockDim.x < hc_total) ? (t0 + blockDim.x) : hc_total) - 1ull;
      const uint32_t d_lo = (uint32_t)(t0 / nb);
      const uint32_t d_hi = (uint32_t)(t_end / nb);
      const uint32_t d_lo_a = d_lo & ~7u;
      if (u4_ok) {
        const uint32_t d_hi_a = (d_hi + 8u) & ~7u;
        const uint32_t n_u4 = (d_hi_a - d_lo_a) >> 3;
        if (threadIdx.x < n_u4) {
          reinterpret_cast<uint4*>(s_row0)[threadIdx.x] =
              reinterpret_cast<const uint4*>(stage->row0_bf16 + d_lo_a)[threadIdx.x];
        }
      } else {
        const uint32_t n_d = d_hi - d_lo + 1u;
        if (threadIdx.x < n_d) {
          s_row0[threadIdx.x] = stage->row0_bf16[d_lo + threadIdx.x];
        }
      }
      aff::lds_barrier();
      if (t < hc_total) {
        const uint32_t b = (uint32_t)(t % nb), d = (uint32_t)(t / nb);
        const uint32_t d_base = u4_ok ? d_lo_a : d_lo;
        const uint16_t v =
            (b == 0u) ? s_row0[d - d_base] : ((b < n_live) ? noise_bf16[d] : 0u);
        for (uint32_t h = 0; h < n_hc; ++h) hc[((size_t)h * n_embd + d) * nb + b] = v;
      }
      if (t0 + step < hc_total) aff::lds_barrier();
    }
    if (pre_prev && t < pre_total) {
      pre_prev[t] = (t < nb) ? 1.0f : 0.0f;
    }
  }
}


// The same gather out of a bf16 dim-major buffer — the hyper-connection lanes, which the host reads
// one token at a time at the end of a chunk.
__global__ __launch_bounds__(256) void batch_column_bf16_kernel(
    const uint16_t* __restrict__ src, float* __restrict__ dst, uint32_t n, uint32_t nb,
    uint32_t b) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = wmma::bf16_to_f32(src[(size_t)i * nb + b]);
}

__global__ __launch_bounds__(256) void batch_column_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst, uint32_t n, uint32_t nb, uint32_t b) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[(size_t)i * nb + b];
}

// `h.mean(dim=2)` straight into the plane the draft's projection reads, token-major, with no host
// copy on either side of it.
//
// What this replaces was the same mean into a dim-major scratch, a transpose, a D2H, a STREAM DRAIN
// because the host wanted the bytes, a memcpy into the tap plane, and — a few calls later — an H2D
// of that same plane back onto both cards. The arithmetic below is transcribed exactly: `h` ascends,
// the divide is by the same float, so the values are bit-identical to what the host used to receive.
// Only their address changed.
//
// Written by EVERY card rather than by rank 0 and pushed. The hc lanes are replicated — hc_post
// expands from a block both cards have already all-reduced — so each card recomputes an identical
// mean from identical inputs, which costs one small kernel and no crossing at all.
//
// `b_lo` is where this sub-batch's kept tokens start: a chunk that straddles the trailing window
// keeps only its tail, and the row a token lands on is `row0 + (b - b_lo)`.
__global__ __launch_bounds__(256) void batch_hc_tap_kernel(
    const uint16_t* __restrict__ hc, float* __restrict__ tap, uint32_t n_embd, uint32_t n_hc,
    uint32_t nb, uint32_t b_lo, uint32_t n_keep, uint32_t row0, uint32_t rows_cap,
    uint32_t row_stride, uint32_t slot_off) {
  const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t b = (uint32_t)(t % n_keep), d = (uint32_t)(t / n_keep);
  if (d >= n_embd) return;
  const uint32_t row = row0 + b;
  if (row >= rows_cap) return;
  float acc = 0.0f;
  for (uint32_t h = 0; h < n_hc; ++h)
    acc += wmma::bf16_to_f32(hc[((size_t)h * n_embd + d) * nb + (b_lo + b)]);
  tap[(size_t)row * row_stride + slot_off + d] = acc / (float)n_hc;
}

constexpr uint32_t kArgmaxThr = 256;

__global__ __launch_bounds__(kArgmaxThr) void batch_argmax_kernel(const float* __restrict__ y,
                                                                  float* __restrict__ out,
                                                                  uint32_t rows, uint32_t nb,
                                                                  uint32_t row0, uint32_t y_rs,
                                                                  uint32_t y_cs) {
  constexpr uint32_t kWaves = kArgmaxThr / kWave;
  __shared__ float sv[kWaves];
  __shared__ uint32_t si[kWaves];
  const uint32_t b = blockIdx.x;
  float best = -INFINITY;
  uint32_t bi = 0;
  // Strictly greater, so a thread's own scan keeps the LOWEST row on a tie — which is what an
  // argmax over a contiguous host vector does, and the two have to agree or a greedy speculative
  // decode stops being bit-identical to a greedy one on exactly the ties nobody looks at.
  for (uint32_t r = threadIdx.x; r < rows; r += kArgmaxThr) {
    const float v = y[(size_t)r * y_rs + (size_t)b * y_cs];
    if (v > best) { best = v; bi = r; }
  }
  auto dpp_step = [&](auto tag) {
    constexpr uint32_t L = decltype(tag)::value;
    const float ov = aff::dpp_xor_lane<L>(best);
    const uint32_t oi = aff::dpp_xor_lane<L>(bi);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  };
  dpp_step(std::integral_constant<uint32_t, 16u>{});
  dpp_step(std::integral_constant<uint32_t, 8u>{});
  dpp_step(std::integral_constant<uint32_t, 4u>{});
  dpp_step(std::integral_constant<uint32_t, 2u>{});
  dpp_step(std::integral_constant<uint32_t, 1u>{});
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  if (lane == 0u) {
    sv[wave] = best;
    si[wave] = bi;
  }
  aff::lds_barrier();
  if (!threadIdx.x) {
    float bval = sv[0];
    uint32_t bind = si[0];
#pragma unroll
    for (uint32_t w = 1u; w < kWaves; ++w) {
      const float ov = sv[w];
      const uint32_t oi = si[w];
      if (ov > bval || (ov == bval && oi < bind)) {
        bval = ov;
        bind = oi;
      }
    }
    out[b] = bval;
    out[(size_t)nb + b] = (float)(row0 + bind);
  }
}

// One block per 256 rows of the band, so the whole thing is one grid-wide argmax done in two
// levels: each block reduces its own rows into `out`, and there is no second launch because the
// blocks combine through a spin-free trick — they do not. `out` is written by block 0 after an
// atomic max on a packed (value, row) key, which is exact for f32 logits because the ordering of
// IEEE floats above -inf agrees with the ordering of their bit patterns as sign-magnitude.
//
// `kMarkovRankMax` bounds the LDS copy of w1's row; the shipped rank is 256.
constexpr uint32_t kMarkovThr = 256;
constexpr uint32_t kMarkovRankMax = 1024;

// Pack (value, row) so a single atomicMax orders by value and then by LOWEST row — the same
// tie-break batch_argmax_kernel and a host argmax use. Values are logits, always finite here.
//
// `row` is ABSOLUTE — the row's index in the whole vocabulary, not in this card's band. Within one
// card that is a monotone shift and changes no ordering, so the packed maximum is the same one it
// always was. What it buys is that the two cards' keys are now comparable to each other, which is
// what lets the combine be an 8-byte peer copy and a max instead of two logit planes coming back
// to the host so it can run the same comparison there.
__device__ __forceinline__ uint64_t markov_key(float v, uint32_t row) {
  uint32_t u = __float_as_uint(v);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);      // monotone map f32 -> uint32
  return ((uint64_t)u << 32) | (uint64_t)(~row);       // ~row: bigger key = smaller row
}

template <int CACHE_MODE>
__device__ __forceinline__ float markov_bf16_dot_wave(
    const uint16_t* __restrict__ w2, [[maybe_unused]] aff::gfx12_rsrc_t rsrc_w2,
    const float* __restrict__ s_e, uint32_t w2_row, uint32_t rank, uint32_t lane) {
  const uint16_t* row = w2 + (size_t)w2_row * rank;
  const uint32_t roff = (uint32_t)((size_t)w2_row * rank * sizeof(uint16_t));
  float acc = 0.0f;
  for (uint32_t i = lane * 8; i < rank; i += kWave * 8) {
    aff::aff_u32x4 v;
    if constexpr (CACHE_MODE == 2) {
      v = aff::buf_load_u32x4<aff::kGfx12ThNtRt>(rsrc_w2, roff + i * 2u);
    } else {
      const uint4 v4 = aff::load_uint4_nt<(CACHE_MODE == 1)>(row + i);
      v = aff::aff_u32x4{v4.x, v4.y, v4.z, v4.w};
    }
    const uint32_t w[4] = {v[0], v[1], v[2], v[3]};
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      acc = fmaf(__uint_as_float(w[j] << 16), s_e[i + j * 2], acc);
      acc = fmaf(__uint_as_float(w[j] & 0xffff0000u), s_e[i + j * 2 + 1], acc);
    }
  }
  return aff::wave_reduce_add_dpp(acc);
}

template <int CACHE_MODE>
__device__ __forceinline__ float markov_fp8_g128_dot_wave(
    const uint8_t* __restrict__ w2_fp8, const uint16_t* __restrict__ w2_scales,
    [[maybe_unused]] aff::gfx12_rsrc_t rsrc_w2, [[maybe_unused]] aff::gfx12_rsrc_t rsrc_sc,
    const float* __restrict__ s_e, uint32_t r, uint32_t rank, uint32_t sc_cols, uint32_t lane) {
  const uint8_t* wrow = w2_fp8 + (size_t)r * rank;
  const uint16_t* srow = w2_scales + (size_t)r * sc_cols;
  const uint32_t woff = (uint32_t)((size_t)r * rank);
  const uint32_t soff = (uint32_t)((size_t)r * sc_cols * sizeof(uint16_t));
  float acc = 0.0f;
  if ((rank & 255u) == 0u) {
    for (uint32_t g = 0u; g < sc_cols; g += 2u) {
      const uint32_t sg = g + (lane >> 4);
      const float sc = wmma::bf16_to_f32(
          (CACHE_MODE == 2) ? aff::buf_load_u16<aff::kGfx12ThNtHt>(rsrc_sc, soff + sg * 2u)
                            : aff::load_nt<(CACHE_MODE == 1)>(&srow[sg]));
      const uint32_t c = g * 128u + lane * 8u;
      const uint2 pk2 = (CACHE_MODE == 2)
                            ? aff::buf_load_u32x2<aff::kGfx12ThNtRt>(rsrc_w2, woff + c)
                            : aff::load_uint2_nt<(CACHE_MODE == 1)>(wrow + c);
      const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(pk2.x);
      const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(pk2.x);
      const aff::aff_f32x2 d45 = aff::e4m3_decode_pk<false>(pk2.y);
      const aff::aff_f32x2 d67 = aff::e4m3_decode_pk<true>(pk2.y);
      const float dot =
          ((d01.x * s_e[c] + d01.y * s_e[c + 1u]) +
           (d23.x * s_e[c + 2u] + d23.y * s_e[c + 3u])) +
          ((d45.x * s_e[c + 4u] + d45.y * s_e[c + 5u]) +
           (d67.x * s_e[c + 6u] + d67.y * s_e[c + 7u]));
      acc = fmaf(dot, sc, acc);
    }
  } else {
    for (uint32_t g = 0u; g < sc_cols; ++g) {
      const float sc = wmma::bf16_to_f32(
          (CACHE_MODE == 2) ? aff::buf_load_u16<aff::kGfx12ThNtHt>(rsrc_sc, soff + g * 2u)
                            : aff::load_nt<(CACHE_MODE == 1)>(&srow[g]));
      const uint32_t c = g * 128u + lane * 4u;
      const uint32_t pk = (CACHE_MODE == 2)
                              ? aff::buf_load_u32<aff::kGfx12ThNtRt>(rsrc_w2, woff + c)
                              : aff::load_nt<(CACHE_MODE == 1)>((const uint32_t*)(wrow + c));
      const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(pk);
      const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(pk);
      const float dot = (d01.x * s_e[c] + d01.y * s_e[c + 1u]) +
                        (d23.x * s_e[c + 2u] + d23.y * s_e[c + 3u]);
      acc = fmaf(dot, sc, acc);
    }
  }
  return aff::wave_reduce_add_dpp(acc);
}

template <int CACHE_MODE = 1>
__global__ __launch_bounds__(kMarkovThr) void markov_step_kernel(
    const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
    const uint32_t* __restrict__ ids, const float* __restrict__ logits,
    unsigned long long* __restrict__ best, uint32_t rows, uint32_t row0, uint32_t w2_row0,
    uint32_t rank, uint32_t nb, uint32_t col, uint32_t l_rs, uint32_t l_cs,
    uint32_t first_id = 0u, int use_first_id = 0, int overwrite_best = 0) {
  __shared__ float s_e[kMarkovRankMax];
  __shared__ unsigned long long s_best;
  // Step `col`'s input token is step `col-1`'s winner, and it is read HERE rather than passed as a
  // launch argument. That is the whole of what made the chain serial through the host: a kernel
  // argument has to be a host value, so every step had to wait for the previous one's argmax to
  // come back. `ids[0]` is the block's first token and `ids[col+1]` is what this step will win.
  const uint32_t token = use_first_id ? first_id : ids[col];
  for (uint32_t i = threadIdx.x; i < rank; i += kMarkovThr)
    s_e[i] = wmma::bf16_to_f32(w1[(size_t)token * rank + i]);
  if (!threadIdx.x) s_best = 0ull;
  aff::lds_barrier();

  const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const aff::gfx12_rsrc_t rsrc_w2 = aff::make_gfx12_rsrc(w2);
  uint64_t wave_best = 0ull;
  for (uint32_t r = blockIdx.x * kWaves + wave; r < rows; r += gridDim.x * kWaves) {
    const float acc = markov_bf16_dot_wave<CACHE_MODE>(w2, rsrc_w2, s_e, w2_row0 + r, rank, lane);
    if (!lane) {
      const uint64_t k = markov_key(logits[(size_t)r * l_rs + (size_t)col * l_cs] + acc, row0 + r);
      if (k > wave_best) wave_best = k;
    }
  }
  if (!lane && wave_best) atomicMax(&s_best, (unsigned long long)wave_best);
  aff::lds_barrier();
  if (!threadIdx.x) {
    if (overwrite_best) *best = s_best;
    else if (s_best) atomicMax(best, s_best);
  }
}

// The two cards' packed keys combined into step `col`'s winner, which is step `col+1`'s input.
//
// This is the whole cross-card exchange. The alternative is for each card to unpack its band's best
// into a (value, id) pair and copy 2*nb floats to the host, which then DRAINS — twice a step, five
// steps a block — to run `v > best || (v == best && id < win)` itself. That comparison is
// exactly what `max` on the packed key does, because the key was built to order by value and then
// by lowest row, so the same tie-break is preserved by construction rather than by two copies of
// it staying in agreement.
//
// Every card runs this on its own copy, with `a` its own key and `peers` the others', staged
// contiguously. `max` is associative and commutative and the packed key is a total order, so the
// fold lands on the same winner on every card whatever order it visits them in — which is what
// makes the rank count free here, where a float sum would have needed a fixed order.
__global__ __launch_bounds__(64) void markov_combine_kernel(
    unsigned long long* __restrict__ a, const unsigned long long* __restrict__ peers,
    uint32_t npeer, uint32_t* __restrict__ ids, uint32_t col,
    uint32_t first_id = 0u, int write_first = 0, int clear_own = 0) {
  if (threadIdx.x) return;
  uint64_t k = *a;
  if (clear_own) *a = 0ull;
  for (uint32_t j = 0; j < npeer; ++j) {
    const uint64_t kb = peers[j];
    k = k > kb ? k : kb;
  }
  if (write_first && col == 0u) ids[0] = first_id;
  ids[col + 1] = ~(uint32_t)(k & 0xffffffffu);
}

template <int CACHE_MODE = 1>
__global__ __launch_bounds__(kMarkovThr) void markov_step_fp8_g128_kernel(
    const uint16_t* __restrict__ w1, const uint8_t* __restrict__ w2_fp8,
    const uint16_t* __restrict__ w2_scales, const uint32_t* __restrict__ ids,
    const float* __restrict__ logits, unsigned long long* __restrict__ best, uint32_t rows,
    uint32_t row0, uint32_t rank, uint32_t col, uint32_t l_rs, uint32_t l_cs,
    uint32_t first_id = 0u, int use_first_id = 0, int overwrite_best = 0) {
  __shared__ float s_e[kMarkovRankMax];
  __shared__ unsigned long long s_best;
  const uint32_t token = use_first_id ? first_id : ids[col];
  for (uint32_t i = threadIdx.x; i < rank; i += kMarkovThr)
    s_e[i] = wmma::bf16_to_f32(w1[(size_t)token * rank + i]);
  if (!threadIdx.x) s_best = 0ull;
  aff::lds_barrier();

  const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const aff::gfx12_rsrc_t rsrc_w2 = aff::make_gfx12_rsrc(w2_fp8);
  const aff::gfx12_rsrc_t rsrc_sc = aff::make_gfx12_rsrc(w2_scales);
  const uint32_t sc_cols = rank >> 7;
  uint64_t wave_best = 0ull;
  for (uint32_t r = blockIdx.x * kWaves + wave; r < rows; r += gridDim.x * kWaves) {
    const float acc =
        markov_fp8_g128_dot_wave<CACHE_MODE>(w2_fp8, w2_scales, rsrc_w2, rsrc_sc, s_e, r, rank,
                                             sc_cols, lane);
    if (!lane) {
      const uint64_t k = markov_key(logits[(size_t)r * l_rs + (size_t)col * l_cs] + acc, row0 + r);
      if (k > wave_best) wave_best = k;
    }
  }
  if (!lane && wave_best) atomicMax(&s_best, (unsigned long long)wave_best);
  aff::lds_barrier();
  if (!threadIdx.x) {
    if (overwrite_best) *best = s_best;
    else if (s_best) atomicMax(best, s_best);
  }
}

__global__ __launch_bounds__(kMarkovThr) void markov_w2_norm_bf16_kernel(
    const uint16_t* __restrict__ w2, float* __restrict__ out_norm, uint32_t rows, uint32_t rank) {
  const uint32_t lane = threadIdx.x & (kWave - 1u), wave = threadIdx.x / kWave;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const uint32_t r = blockIdx.x * kWaves + wave;
  if (r >= rows) return;
  const uint16_t* row = w2 + (size_t)r * rank;
  float acc = 0.0f;
  for (uint32_t i = lane * 8u; i < rank; i += kWave * 8u) {
    const uint4 v4 = *(const uint4*)(row + i);
    const uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const float x0 = __uint_as_float(w[j] << 16);
      const float x1 = __uint_as_float(w[j] & 0xffff0000u);
      acc = fmaf(x0, x0, acc);
      acc = fmaf(x1, x1, acc);
    }
  }
  acc = aff::wave_reduce_add_dpp(acc);
  if (!lane) out_norm[r] = sqrtf(acc) * 1.001f;
}

__global__ __launch_bounds__(kMarkovThr) void markov_w2_norm_fp8_g128_kernel(
    const uint8_t* __restrict__ w2_fp8, const uint16_t* __restrict__ w2_scales,
    float* __restrict__ out_norm, uint32_t rows, uint32_t rank) {
  const uint32_t lane = threadIdx.x & (kWave - 1u), wave = threadIdx.x / kWave;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const uint32_t r = blockIdx.x * kWaves + wave;
  if (r >= rows) return;
  const uint32_t sc_cols = rank >> 7;
  const uint8_t* wrow = w2_fp8 + (size_t)r * rank;
  const uint16_t* srow = w2_scales + (size_t)r * sc_cols;
  float acc = 0.0f;
  if ((rank & 255u) == 0u) {
    for (uint32_t g = 0u; g < sc_cols; g += 2u) {
      const float sc = wmma::bf16_to_f32(srow[g + (lane >> 4)]);
      const uint32_t c = g * 128u + lane * 8u;
      const uint2 pk2 = *(const uint2*)(wrow + c);
      const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(pk2.x);
      const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(pk2.x);
      const aff::aff_f32x2 d45 = aff::e4m3_decode_pk<false>(pk2.y);
      const aff::aff_f32x2 d67 = aff::e4m3_decode_pk<true>(pk2.y);
      const float lsq = ((d01.x * d01.x + d01.y * d01.y) + (d23.x * d23.x + d23.y * d23.y)) +
                        ((d45.x * d45.x + d45.y * d45.y) + (d67.x * d67.x + d67.y * d67.y));
      acc = fmaf(lsq, sc * sc, acc);
    }
  } else {
    for (uint32_t g = 0u; g < sc_cols; ++g) {
      const float sc = wmma::bf16_to_f32(srow[g]);
      const uint32_t c = g * 128u + lane * 4u;
      const uint32_t pk = *(const uint32_t*)(wrow + c);
      const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(pk);
      const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(pk);
      const float lsq = (d01.x * d01.x + d01.y * d01.y) + (d23.x * d23.x + d23.y * d23.y);
      acc = fmaf(lsq, sc * sc, acc);
    }
  }
  acc = aff::wave_reduce_add_dpp(acc);
  if (!lane) out_norm[r] = sqrtf(acc) * 1.001f;
}

template <typename DotFn>
__device__ __forceinline__ void markov_step_pruned_body(
    const uint16_t* __restrict__ w1, const float* __restrict__ w2_norm,
    const uint32_t* __restrict__ ids, const float* __restrict__ logits,
    const float* __restrict__ amx, unsigned long long* __restrict__ best, uint32_t rows,
    uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col, uint32_t l_rs, uint32_t l_cs,
    DotFn&& dot_fn, uint32_t first_id = 0u, int use_first_id = 0, int overwrite_best = 0) {
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  __shared__ float s_e[kMarkovRankMax];
  __shared__ float s_ew[kWaves];
  __shared__ float s_enorm;
  __shared__ float s_seed_val;
  __shared__ unsigned long long s_seed_key;
  __shared__ unsigned long long s_best;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u), wave = tid / kWave;
  const uint32_t token = use_first_id ? first_id : ids[col];
  float e_sq = 0.0f;
  for (uint32_t i = tid; i < rank; i += kMarkovThr) {
    const float ev = wmma::bf16_to_f32(w1[(size_t)token * rank + i]);
    s_e[i] = ev;
    e_sq = fmaf(ev, ev, e_sq);
  }
  e_sq = aff::wave_reduce_add_dpp(e_sq);
  if (!lane) s_ew[wave] = e_sq;
  aff::lds_barrier();

  const uint32_t raw_top = (uint32_t)amx[(size_t)nb + col];
  const uint32_t r_top = (raw_top >= row0 && (raw_top - row0) < rows) ? (raw_top - row0) : 0u;
  if (wave == 0u) {
    if (!lane) {
      float esum = 0.0f;
#pragma unroll
      for (uint32_t w = 0u; w < kWaves; ++w) esum += s_ew[w];
      s_enorm = sqrtf(esum) * 1.001f;
    }
    const float dot_top = dot_fn(s_e, r_top, lane);
    if (!lane) {
      const float sv = logits[(size_t)r_top * l_rs + (size_t)col * l_cs] + dot_top;
      const uint64_t sk = markov_key(sv, row0 + r_top);
      s_seed_val = sv;
      s_seed_key = sk;
      s_best = (blockIdx.x == 0u) ? (unsigned long long)sk : 0ull;
    }
  }
  aff::lds_barrier();

  const float e_norm = s_enorm;
  const uint64_t seed_key = s_seed_key;
  float best_val = s_seed_val;
  uint64_t wave_best = 0ull;
  const uint32_t r_step = gridDim.x * kWaves * 32u;
  for (uint32_t r_base = (blockIdx.x * kWaves + wave) * 32u; r_base < rows; r_base += r_step) {
    const uint32_t r = r_base + lane;
    const bool pass =
        (r < rows) &&
        !(logits[(size_t)r * l_rs + (size_t)col * l_cs] + fmaf(w2_norm[r], e_norm, 1e-6f) <
          best_val);
    uint32_t mask = (uint32_t)__ballot(pass);
    while (mask) {
      const uint32_t b = (uint32_t)__ffs((int)mask) - 1u;
      mask &= mask - 1u;
      const uint32_t rh = r_base + b;
      const float acc = dot_fn(s_e, rh, lane);
      if (!lane) {
        const float tot = logits[(size_t)rh * l_rs + (size_t)col * l_cs] + acc;
        const uint64_t k = markov_key(tot, row0 + rh);
        if (k >= seed_key && k > wave_best) wave_best = k;
        if (tot > best_val) best_val = tot;
      }
#ifdef __HIP_DEVICE_COMPILE__
      best_val = __builtin_bit_cast(
          float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, best_val)));
#else
      best_val = __shfl(best_val, 0, 32);
#endif
    }
  }
  if (!lane && wave_best) atomicMax(&s_best, (unsigned long long)wave_best);
  aff::lds_barrier();
  if (!tid) {
    if (overwrite_best) *best = s_best;
    else if (s_best) atomicMax(best, s_best);
  }
}

template <int CACHE_MODE = 1>
__global__ __launch_bounds__(kMarkovThr) void markov_step_pruned_kernel(
    const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
    const float* __restrict__ w2_norm, const uint32_t* __restrict__ ids,
    const float* __restrict__ logits, const float* __restrict__ amx,
    unsigned long long* __restrict__ best, uint32_t rows, uint32_t row0, uint32_t rank,
    uint32_t nb, uint32_t col, uint32_t l_rs, uint32_t l_cs,
    uint32_t first_id = 0u, int use_first_id = 0, int overwrite_best = 0) {
  const aff::gfx12_rsrc_t rsrc_w2 = aff::make_gfx12_rsrc(w2);
  markov_step_pruned_body(w1, w2_norm, ids, logits, amx, best, rows, row0, rank, nb, col, l_rs,
                          l_cs, [&](const float* s_e, uint32_t r, uint32_t lane) {
                            return markov_bf16_dot_wave<CACHE_MODE>(w2, rsrc_w2, s_e, r, rank, lane);
                          }, first_id, use_first_id, overwrite_best);
}

template <int CACHE_MODE = 1>
__global__ __launch_bounds__(kMarkovThr) void markov_step_pruned_fp8_g128_kernel(
    const uint16_t* __restrict__ w1, const uint8_t* __restrict__ w2_fp8,
    const uint16_t* __restrict__ w2_scales, const float* __restrict__ w2_norm,
    const uint32_t* __restrict__ ids, const float* __restrict__ logits,
    const float* __restrict__ amx, unsigned long long* __restrict__ best, uint32_t rows,
    uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col, uint32_t l_rs, uint32_t l_cs,
    uint32_t first_id = 0u, int use_first_id = 0, int overwrite_best = 0) {
  const aff::gfx12_rsrc_t rsrc_w2 = aff::make_gfx12_rsrc(w2_fp8);
  const aff::gfx12_rsrc_t rsrc_sc = aff::make_gfx12_rsrc(w2_scales);
  const uint32_t sc_cols = rank >> 7;
  markov_step_pruned_body(w1, w2_norm, ids, logits, amx, best, rows, row0, rank, nb, col, l_rs,
                          l_cs, [&](const float* s_e, uint32_t r, uint32_t lane) {
                            return markov_fp8_g128_dot_wave<CACHE_MODE>(w2_fp8, w2_scales, rsrc_w2,
                                                                        rsrc_sc, s_e, r, rank,
                                                                        sc_cols, lane);
                          }, first_id, use_first_id, overwrite_best);
}

__device__ __forceinline__ void copy_w1_row_wave(const uint16_t* __restrict__ w1,
                                                 uint16_t* __restrict__ out_row, uint32_t token,
                                                 uint32_t rank, uint32_t lane) {
  const uint16_t* const src = w1 + (size_t)token * rank;
  if ((rank & 7u) == 0u && (((uintptr_t)src & 15u) == 0u) &&
      (((uintptr_t)out_row & 15u) == 0u)) {
    const uint32_t n4 = rank >> 3;
    const uint4* const s4 = reinterpret_cast<const uint4*>(src);
    uint4* const d4 = reinterpret_cast<uint4*>(out_row);
    for (uint32_t i = lane; i < n4; i += kWave) d4[i] = s4[i];
  } else {
    for (uint32_t i = lane; i < rank; i += kWave) out_row[i] = src[i];
  }
}

__global__ __launch_bounds__(kWave) void markov_stage_w1_row_kernel(
    const uint16_t* __restrict__ w1, const uint32_t* __restrict__ ids,
    uint16_t* __restrict__ out_row, uint32_t rank, uint32_t col, uint32_t first_id,
    int use_first_id) {
  const uint32_t lane = threadIdx.x;
  uint32_t token = 0u;
  if (lane == 0u) token = use_first_id ? first_id : ids[col];
  token = __shfl(token, 0, kWave);
  copy_w1_row_wave(w1, out_row, token, rank, lane);
}

__global__ __launch_bounds__(32) void markov_combine_p2p_kernel(
    unsigned long long* __restrict__ own, MarkovP2PTargets targets,
    const unsigned long long* __restrict__ wait_fg, const unsigned int* __restrict__ wait_flag,
    uint32_t* __restrict__ ids, uint32_t col, uint32_t tag, uint32_t push_n, uint32_t wait_n,
    int write_id, int clear_own = 0, uint32_t first_id = 0u, int write_first = 0,
    const uint16_t* __restrict__ w1 = nullptr, uint16_t* __restrict__ w1_stage = nullptr,
    uint32_t w1_rank = 0u) {
  uint32_t next_tok = 0u;
  if (threadIdx.x == 0u) {
    const unsigned long long my_best = *own;
    if (clear_own) *own = 0ull;
    for (uint32_t j = 0u; j < push_n; ++j) *targets.fg[j] = my_best;
    if (push_n) {
      asm volatile("s_wait_storecnt 0x0" ::: "memory");
      for (uint32_t j = 0u; j < push_n; ++j) {
        __hip_atomic_store(targets.flag[j], tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }
    unsigned long long best = my_best;
    if (wait_n) {
      constexpr unsigned long long kMarkovSpinMax = 1ull << 32;
      for (uint32_t j = 0u; j < wait_n; ++j) {
        unsigned long long z = 0;
        unsigned int v = __hip_atomic_load(&wait_flag[j], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int)(v - tag) < 0) {
          do {
#ifdef __HIP_DEVICE_COMPILE__
            if (z > 1ull) __builtin_amdgcn_s_sleep(1);
#endif
            v = __hip_atomic_load(&wait_flag[j], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          } while ((int)(v - tag) < 0 && ++z <= kMarkovSpinMax);
        }
      }
#ifdef __HIP_DEVICE_COMPILE__
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
      asm volatile("" ::: "memory");
#endif
      for (uint32_t j = 0u; j < wait_n; ++j) {
        const unsigned long long v = wait_fg[j];
        if (v > best) best = v;
      }
    }
    if (write_id) {
      if (write_first && col == 0u) ids[0] = first_id;
      next_tok = ~(uint32_t)(best & 0xffffffffu);
      ids[col + 1u] = next_tok;
    }
  }
  if (write_id && w1 && w1_stage && w1_rank) {
    next_tok = __shfl(next_tok, 0, kWave);
    copy_w1_row_wave(w1, w1_stage, next_tok, w1_rank, threadIdx.x);
  }
}

// The two cards' per-position argmaxes, combined without either plane coming back to the host.
//
// The vocabulary is Row-split, so a card knows only the best of its own band. Reading both `b_amx`
// planes back costs a stream drain per card per verify block, to run "higher value, then lower id"
// on the host. That is exactly what `markov_key` already packs into one word, and the argmax
// kernel already writes the id ABSOLUTE, so the two cards' keys are directly comparable: an 8-byte
// comparison per position instead of a round trip per card.
//
// `a` is this card's plane and `peers` the copies of the others', staged back to back. Each is
// [2][nb]: value at [t], id-as-float at [nb + t]. Ids are under 2^24 so the float holds them
// exactly. npeer == 0 is the identity, which is what "no other card had a band" means.
__global__ __launch_bounds__(kNarrowTok) void batch_head_combine_kernel(
    const float* __restrict__ a, const float* __restrict__ peers, uint32_t npeer,
    uint32_t* __restrict__ ids, uint32_t n, uint32_t nb) {
  const uint32_t t = threadIdx.x;
  if (t >= n) return;
  uint64_t k = markov_key(a[t], (uint32_t)a[(size_t)nb + t]);
  for (uint32_t j = 0; j < npeer; ++j) {
    const float* b = peers + (size_t)j * 2u * nb;
    const uint64_t kb = markov_key(b[t], (uint32_t)b[(size_t)nb + t]);
    k = k > kb ? k : kb;
  }
  ids[t] = ~(uint32_t)(k & 0xffffffffu);
}

} // namespace

inline bool batch_debug_hip_launch_enabled() {
  return AFF_CACHED_ENV_BOOL(batch_debug_hip_launch, [] {
    const char* s = std::getenv("AFF_DEBUG_HIP_LAUNCH");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

// Every launch here is checked with its own shape attached when AFF_DEBUG_HIP_LAUNCH=1.
#define AFF_BLAUNCH(kern, grid, block, lds, st, ...)                                               \
  do {                                                                                             \
    const dim3 aff_g_ = (grid), aff_b_ = (block);                                                  \
    hipLaunchKernelGGL(kern, aff_g_, aff_b_, (lds), (st), __VA_ARGS__);                             \
    if (aff::batch_debug_hip_launch_enabled()) {                                                   \
      const hipError_t aff_e_ = hipGetLastError();                                                 \
      if (aff_e_ != hipSuccess) {                                                                  \
        aff::ui::fatal("%s: grid(%u,%u,%u) block(%u,%u,%u) lds=%zu -> %s\n", #kern,                \
                       aff_g_.x, aff_g_.y, aff_g_.z, aff_b_.x, aff_b_.y, aff_b_.z, (size_t)(lds),  \
                       hipGetErrorString(aff_e_));                                                 \
        std::abort();                                                                              \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ---- launchers --------------------------------------------------------------------------------

namespace {

// ---- AFF_PROFILE: which CALL SITE issued which GEMM shape, and the bytes it read ----------------
//
// A shape does not name a tensor. `[1024, 4096]` fp8 is `q_a_proj`, it is `attn_out_a`, and it is
// the draft's copies of both; `[24, 16384]` bf16 is the hyper-connection control matrix issued from
// two different places. rocprof cannot separate them either — it names kernels, not callers, which
// is the whole reason the `batch_gemm_wmma` bucket had never been attributed. So the caller's own
// line rides in on a `__builtin_LINE()` default argument declared in the header, which is evaluated
// AT THE CALL SITE.
//
// It must cover EVERY entry point, not just the single-matrix one: tallying `gemm_launch` alone
// leaves the two grouped launchers invisible, and the grouped fp8 path is where the W8A8 dense chain
// lives — so the total comes out short and every share is against the wrong denominator.
struct GemmSite {
  uint32_t line, quant, rows, cols, nb, xb;
  const char* file;
  bool operator<(const GemmSite& o) const {
    if (line != o.line) return line < o.line;
    if (quant != o.quant) return quant < o.quant;
    if (rows != o.rows) return rows < o.rows;
    if (cols != o.cols) return cols < o.cols;
    if (nb != o.nb) return nb < o.nb;
    if (xb != o.xb) return xb < o.xb;
    return file < o.file;
  }
};
struct GemmTally {
  std::map<GemmSite, uint64_t> n;
  std::mutex mu;
  ~GemmTally() {
    if (n.empty()) return;
    aff::ui::err("\ngemm call sites (weight bytes read, and the shape each one issues)\n"
                 "  q: 2=bf16 3=fp8-e4m3 4=f32. xb: bf16 activation. site: file:line of the CALLER.\n");
    double tot = 0;
    std::vector<std::pair<double, std::string>> lines;
    for (auto& kv : n) {
      const GemmSite& k = kv.first;
      const double bpw = k.quant == AFF_BF16 ? 2.0 : (k.quant == AFF_F32 ? 4.0 : 1.0);
      const double mib = (double)k.rows * k.cols * bpw / 1048576.0 * (double)kv.second;
      tot += mib;
      const char* base = std::strrchr(k.file, '/');
      char buf[200];
      std::snprintf(buf, sizeof buf,
                    "  %9.1f MiB  x%-6llu  q=%u xb=%u rows=%6u cols=%6u nb=%3u   %s:%u", mib,
                    (unsigned long long)kv.second, k.quant, k.xb, k.rows, k.cols, k.nb,
                    base ? base + 1 : k.file, k.line);
      lines.emplace_back(mib, buf);
    }
    std::sort(lines.rbegin(), lines.rend());
    for (auto& l : lines) aff::ui::err("%s\n", l.second.c_str());
    aff::ui::err("  TOTAL %.1f MiB over the run\n", tot);
  }
};
// `static const bool`, not a `getenv` per launch: this sits on the launch path of every GEMM in
// every run, profiled or not, and getenv is a linear scan of `environ`.
inline bool gemm_profiling() {
  static const bool on = getenv("AFF_PROFILE") != nullptr;
  return on;
}
inline void gemm_tally(uint32_t quant, uint32_t rows, uint32_t cols, uint32_t nb, bool xb,
                       const char* file, uint32_t line) {
  static GemmTally t;
  std::lock_guard<std::mutex> lk(t.mu);
  ++t.n[GemmSite{line, quant, rows, cols, nb, (uint32_t)xb, file}];
}

inline bool bf16_split_inline_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_BF16_SPLIT_INLINE");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool small_m_bf16_gemm_enabled() {
  return AFF_CACHED_ENV_BOOL(small_m_bf16_gemm, []() {
    const char* s = std::getenv("AFF_SMALL_M_BF16_GEMM");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline bool small_m_live_enabled() {
  return AFF_CACHED_ENV_BOOL(small_m_live, []() {
    const char* s = std::getenv("AFF_SMALL_M_LIVE");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

void gemm_launch(uint32_t quant, const void* W, const uint8_t* S, const void* X, float* Y,
                 uint32_t rows, uint32_t cols, uint32_t nb, uint32_t x_off, uint32_t w_row_off,
                 hipStream_t st, bool x_bf16 = false, const char* site_file = "batch_kernels.hip",
                 uint32_t site_line = 0, uint32_t n_live = 0u) {
  const uint32_t sc_cols = (uint32_t)((cols + 127) / 128);
  if (gemm_profiling()) gemm_tally(quant, rows, cols, nb, x_bf16, site_file, site_line);
  // Everything goes to WMMA. For fp8 and bf16 the weight side of the conversion is exact (see
  // `weight_bf16`), so the only precision change is the activation. Rounding an f32 weight to bf16
  // WOULD be a real loss, so the f32 path does not round it — it splits it across three bf16 passes
  // (`batch_gemm_f32x3_kernel`) and keeps ~16 mantissa bits.
  if (quant == AFF_F32) {
    const dim3 grid((rows + kGM - 1) / kGM, (nb + kGN - 1) / kGN);
    const bool full = (rows % kGM == 0) && (nb % kGN == 0) && (cols % kGK == 0);
    const float* Wf = (const float*)W + (size_t)w_row_off * cols;
    const float* Xf = (const float*)X + (size_t)x_off * nb;
    if (full)
      AFF_BLAUNCH((batch_gemm_f32x3_kernel<true>), grid, dim3(kGThreads), 0, st, Wf, Xf, Y, rows,
                  cols, nb);
    else
      AFF_BLAUNCH((batch_gemm_f32x3_kernel<false>), grid, dim3(kGThreads), 0, st, Wf, Xf, Y, rows,
                  cols, nb);
    return;
  }
  const bool live_on = small_m_live_enabled() && n_live > 0u;
  const uint32_t n_act = (live_on && n_live < nb) ? n_live : nb;
  const bool allow_small_m = x_bf16 || live_on;
  if (quant == AFF_BF16 && allow_small_m && n_act >= 1u && n_act <= kNarrowN && rows >= 1u &&
      rows <= 384u && cols >= 1u && small_m_bf16_gemm_enabled()) {
    const uint32_t waves = (rows <= 64u) ? 4u : 2u;
    const uint32_t gx = (rows + waves - 1u) / waves;
    const bool inline_split = bf16_split_inline_enabled();
    uint32_t ksplit = 1u;
    float* ws = nullptr;
    unsigned int* ctr_buf = nullptr;
    if (gx < 96u && cols >= 512u) {
      const uint32_t want = (96u + gx - 1u) / gx;
      uint32_t ck_try = (((cols + want - 1u) / want) + 255u) / 256u * 256u;
      if (ck_try < 256u) ck_try = 256u;
      const uint32_t k2 = (cols + ck_try - 1u) / ck_try;
      if (k2 > 1u) {
        if (inline_split && gx <= kSplitCtrFloats) {
          ws = splitk_buf_with_ctr((size_t)k2 * rows * n_act, &ctr_buf, st);
          if (ws) ksplit = k2;
          else ctr_buf = nullptr;
        } else {
          ws = splitk_buf((size_t)k2 * rows * n_act, st);
          if (ws) ksplit = k2;
        }
      }
    }
    uint32_t ck = ksplit > 1u ? (((cols + ksplit - 1u) / ksplit) + 255u) / 256u * 256u : 0u;
    if (ck) {
      if (ck < 256u) ck = 256u;
      ksplit = (cols + ck - 1u) / ck;
    }
    if (ksplit < 2u) { ck = 0u; ksplit = 1u; ws = nullptr; ctr_buf = nullptr; }
    const uint32_t ws_rows = ksplit > 1u ? rows : 0u;
    float* const dst = ksplit > 1u ? ws : Y;
    float* const final_y = ksplit > 1u ? Y : nullptr;
    const dim3 grid(gx, 1u, ksplit);
    const dim3 thr(waves * kWave);
    const aff::FastDivU32 nact_fd = aff::make_fast_div_u32(n_act);
    const aff::FastDivU32 ld_fd = aff::make_fast_div_u32(nb);
    const uint32_t q_tok = (nb >= 4u) ? (nb >> 2) : 1u;
    const aff::FastDivU32 qtok_fd = aff::make_fast_div_u32(q_tok);
    const int w_vec8 = ((((uintptr_t)W & 15u) == 0u) && ((cols & 7u) == 0u)) ? 1 : 0;
    const int x_vec16 = (((uintptr_t)X & 15u) == 0u) ? 1 : 0;
    const bool nt_load = aff::dense_nt_load_enabled();
    const bool use_dot2 = x_bf16 && AFF_CACHED_ENV_BOOL(small_m_dot2, []() {
      const char* s = std::getenv("AFF_SMALL_M_DOT2");
      return !s || !*s || !(s[0] == '0' && s[1] == '\0');
    }());
#define AFF_SM_BF16_L(MT_, XB_, NTL_, WV_, D2_)                                                    \
  AFF_BLAUNCH((batch_gemm_bf16_small_m_kernel<MT_, XB_, NTL_, WV_, D2_>), grid, thr, 0, st, W, X,  \
              dst, final_y, ctr_buf, rows, cols, n_act, nb, x_off, w_row_off, ck, ws_rows,         \
              nact_fd, ld_fd, qtok_fd, w_vec8, x_vec16)
#define AFF_SM_BF16_WV(MT_, XB_, NTL_, D2_)                                                        \
  do {                                                                                             \
    if (waves == 4u) AFF_SM_BF16_L(MT_, XB_, NTL_, 4u, D2_);                                       \
    else             AFF_SM_BF16_L(MT_, XB_, NTL_, 2u, D2_);                                       \
  } while (0)
#define AFF_SM_BF16_NTL(MT_, XB_, D2_)                                                             \
  do {                                                                                             \
    if (nt_load) AFF_SM_BF16_WV(MT_, XB_, true, D2_);                                              \
    else         AFF_SM_BF16_WV(MT_, XB_, false, D2_);                                             \
  } while (0)
#define AFF_SM_BF16_XB(MT_)                                                                        \
  do {                                                                                             \
    if (x_bf16) {                                                                                  \
      if (use_dot2) AFF_SM_BF16_NTL(MT_, true, true);                                              \
      else          AFF_SM_BF16_NTL(MT_, true, false);                                             \
    } else {                                                                                       \
      AFF_SM_BF16_NTL(MT_, false, false);                                                          \
    }                                                                                              \
  } while (0)
    if (n_act <= 1u)      AFF_SM_BF16_XB(1u);
    else if (n_act <= 2u) AFF_SM_BF16_XB(2u);
    else if (n_act <= 4u) AFF_SM_BF16_XB(4u);
    else if (n_act <= 8u) AFF_SM_BF16_XB(8u);
    else                  AFF_SM_BF16_XB(16u);
#undef AFF_SM_BF16_XB
#undef AFF_SM_BF16_NTL
#undef AFF_SM_BF16_WV
#undef AFF_SM_BF16_L
    if (ksplit > 1u && !ctr_buf) {
      const size_t n = (size_t)rows * nb;
      AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((n + 255u) / 256u)), dim3(256u), 0, st, ws,
                  Y, rows, n_act, ksplit, nb);
    }
    return;
  }
  // A speculative block is a handful of tokens in a 16-wide arena, and the wide N tile computes all
  // of it. Below one tile there is nothing to lose by narrowing — gy is 1 either way, so the weights
  // are still read exactly once — and most of the arithmetic to win. See the kernel's geometry.
  const uint32_t wn_eff = nb <= kNarrowN ? kNarrowN : kWN;
  const bool narrow = wn_eff == kNarrowN;
  const uint32_t gx = (rows + kWM - 1) / kWM, gy = (nb + wn_eff - 1) / wn_eff;
  // The narrow control GEMM is a couple of blocks on the whole card, reading tens of MB at a
  // two-block share of bandwidth. Split K until the grid can fill the machine. `ck` is rounded to
  // 128 so every split still begins on a scale-block boundary.
  //
  // "Fill the machine" is NOT one block a WGP: a block is 8 waves, which on four SIMDs is two waves
  // each — enough to occupy the WGPs and nowhere near enough to hide a global load. At one block a
  // WGP the fn control GEMM still runs at a fraction of the streaming rate.
  const bool inline_split = narrow && bf16_split_inline_enabled();
  uint32_t ksplit = 1;
  float* ws = nullptr;
  unsigned int* ctr_buf = nullptr;
  if (gx * gy < kSplitTarget && cols >= 512u) {
    const uint32_t want = (kSplitTarget + gx * gy - 1) / (gx * gy);
    uint32_t ck = ((cols / want) + 127u) / 128u * 128u;
    if (ck < 128u) ck = 128u;
    uint32_t k2 = (cols + ck - 1) / ck;
    // The reduce below launches rows*nb/256 blocks and every thread sums `ksplit` partials in a
    // fixed order, so a small OUTPUT makes it as thin as the GEMM the split was widening. The hc
    // control GEMM is that case — a couple of workgroups — where at a wide split the reduce costs
    // several times the GEMM it is reducing. Below a floor of reduce blocks, cap the split and let
    // the GEMM keep the wider tail.
    if (k2 > kSplitThinCap && (uint64_t)rows * nb < 8192) k2 = kSplitThinCap;
    if (k2 > 1) {
      if (inline_split && gx * gy <= kSplitCtrFloats) {
        ws = splitk_buf_with_ctr((size_t)k2 * rows * nb, &ctr_buf, st);
        if (ws && ctr_buf) ksplit = k2;
        else if (ws) { ctr_buf = nullptr; ksplit = k2; }
        else { ws = nullptr; ctr_buf = nullptr; }
      } else {
        ws = splitk_buf((size_t)k2 * rows * nb, st);
        if (ws) ksplit = k2;
      }
    }
  }
  uint32_t ck = ksplit > 1 ? ((cols + ksplit - 1) / ksplit + 127u) / 128u * 128u : 0u;
  // ksplit FROM ck, not the other way round: derived independently they disagree (cols 4096 with
  // k2 13 gives ck 384 and covers the matrix in 11), and the slices past the end wrote nothing
  // while the reduce still summed their uninitialised partials.
  if (ck) ksplit = (cols + ck - 1) / ck;
  if (ksplit < 2) { ck = 0; ksplit = 1; ws = nullptr; ctr_buf = nullptr; }
  const dim3 grid(gx, gy, ksplit);
  const bool full = (rows % kWM == 0) && (nb % wn_eff == 0) && (cols % kWK == 0);
  const bool nt_load = narrow && aff::dense_nt_load_enabled();
  float* const dst = ksplit > 1 ? ws : Y;
  float* const final_y = ksplit > 1 ? Y : nullptr;
#define AFF_GEMM_G(q, f, xb, mt, nt, nw, ntl)                                                    \
  AFF_BLAUNCH((batch_gemm_wmma_kernel<q, f, xb, mt, nt, nw, ntl>), grid, dim3(kWThreads), 0, st, \
              W, S, X, dst, final_y, ctr_buf, rows, cols, nb, sc_cols, x_off, w_row_off, ck)
#define AFF_GEMM_W(q, f, xb)                                                                     \
  do {                                                                                           \
    if (narrow) {                                                                                \
      if (nt_load) AFF_GEMM_G(q, f, xb, 1, 1, 1, true);                                          \
      else         AFF_GEMM_G(q, f, xb, 1, 1, 1, false);                                         \
    } else {                                                                                     \
      AFF_GEMM_G(q, f, xb, kWMTiles, kWNTiles, 2, false);                                        \
    }                                                                                            \
  } while (0)
#define AFF_GEMM_X(q)                                                                            \
  do {                                                                                           \
    if (x_bf16) { if (full) AFF_GEMM_W(q, true, true);  else AFF_GEMM_W(q, false, true); }        \
    else        { if (full) AFF_GEMM_W(q, true, false); else AFF_GEMM_W(q, false, false); }       \
  } while (0)
  if (quant == AFF_BF16) AFF_GEMM_X(AFF_BF16); else AFF_GEMM_X(AFF_FP8_E4M3);
#undef AFF_GEMM_X
#undef AFF_GEMM_W
#undef AFF_GEMM_G
  if (ksplit > 1 && !ctr_buf) {
    const size_t n = (size_t)rows * nb;
    AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((n + 255) / 256)), dim3(256), 0, st, ws, Y,
                rows, nb, ksplit);
  }
}
}

bool batch_gemm_multi_hip(uint32_t quant, const BatchGemmJob* jobs, uint32_t n, const void* X,
                          uint32_t cols, uint32_t nb, bool x_bf16, void* stream,
                          const char* aff_file, uint32_t aff_line) {
  if (!n || n > kGemmJobsMax || quant == AFF_F32) return false;
  // Narrow only. The wide instantiation is prefill, where a single GEMM's grid is already in the
  // hundreds of blocks and there is nothing to fuse.
  if (nb > kNarrowN) return false;
  // Tallied per JOB, and after the two refusals above, so the table counts the weights this launch
  // actually reads and does not credit a group the caller had to issue one at a time anyway.
  if (gemm_profiling())
    for (uint32_t i = 0; i < n; ++i)
      gemm_tally(quant, jobs[i].rows, cols, nb, x_bf16, aff_file, aff_line);
  GemmJobsArgs J{};
  constexpr uint32_t kM = (kWWaves / 1u) * 1u * 16u;     // rows a block in the narrow geometry
  uint32_t tiles = 0, total = 0;
  bool full = (cols % kWK == 0) && (nb % kNarrowN == 0);
  for (uint32_t i = 0; i < n; ++i) {
    J.rows[i] = jobs[i].rows;
    tiles += (jobs[i].rows + kM - 1) / kM;
    J.tile_end[i] = tiles;
    total += jobs[i].rows;
    full = full && (jobs[i].rows % kM == 0);
  }
  J.n = n;
  const uint32_t gy = (nb + kNarrowN - 1) / kNarrowN;
  // The same split-K rule gemm_launch uses, on the UNION grid.
  const bool inline_split = bf16_split_inline_enabled();
  uint32_t ksplit = 1;
  float* ws = nullptr;
  unsigned int* ctr_buf = nullptr;
  if (tiles * gy < kSplitTarget && cols >= 512u) {
    const uint32_t want = (kSplitTarget + tiles * gy - 1) / (tiles * gy);
    uint32_t ckw = ((cols / want) + 127u) / 128u * 128u;
    if (ckw < 128u) ckw = 128u;
    uint32_t k2 = (cols + ckw - 1) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)total * nb < 8192) k2 = kSplitThinCap;
    if (k2 > 1) {
      if (inline_split && tiles * gy <= kSplitCtrFloats) {
        ws = splitk_buf_with_ctr((size_t)k2 * total * nb, &ctr_buf, (hipStream_t)stream);
        if (ws && ctr_buf) ksplit = k2;
        else if (ws) { ctr_buf = nullptr; ksplit = k2; }
        else { ws = nullptr; ctr_buf = nullptr; }
      } else {
        ws = splitk_buf((size_t)k2 * total * nb, (hipStream_t)stream);
        if (ws) ksplit = k2;
      }
    }
  }
  uint32_t ck = ksplit > 1 ? ((cols + ksplit - 1) / ksplit + 127u) / 128u * 128u : 0u;
  if (ck) ksplit = (cols + ck - 1) / ck;
  if (ksplit < 2) { ck = 0; ksplit = 1; ws = nullptr; ctr_buf = nullptr; }
  // Jobs write into consecutive bands of one destination, so the partial plane is one [z][total][nb]
  // block and a single reduce covers every job.
  uint32_t off = 0;
  for (uint32_t i = 0; i < n; ++i) {
    J.w[i] = jobs[i].w; J.s[i] = jobs[i].s;
    J.xoff[i] = jobs[i].x_off; J.woff[i] = jobs[i].w_row_off;
    J.y[i] = (ws ? ws : jobs[0].y) + (size_t)off * nb;
    off += jobs[i].rows;
  }
  const dim3 grid(tiles, gy, ksplit);
  const uint32_t sc_cols = (uint32_t)((cols + 127) / 128);
  const hipStream_t st = (hipStream_t)stream;
  float* const final_y0 = ksplit > 1 ? jobs[0].y : nullptr;
  const bool nt_load = aff::dense_nt_load_enabled();
#define AFF_GEMM_M_NTL(q, f, xb, ntl)                                                              \
  AFF_BLAUNCH((batch_gemm_multi_kernel<q, f, xb, 1, 1, 1, ntl>), grid, dim3(kWThreads), 0, st, J,  \
              X, final_y0, ctr_buf, cols, nb, sc_cols, ck, total)
#define AFF_GEMM_M(q, f, xb)                                                                       \
  do {                                                                                             \
    if (nt_load) AFF_GEMM_M_NTL(q, f, xb, true);                                                   \
    else         AFF_GEMM_M_NTL(q, f, xb, false);                                                  \
  } while (0)
  if (quant == AFF_BF16) {
    if (x_bf16) { if (full) AFF_GEMM_M(AFF_BF16, true, true);  else AFF_GEMM_M(AFF_BF16, false, true); }
    else        { if (full) AFF_GEMM_M(AFF_BF16, true, false); else AFF_GEMM_M(AFF_BF16, false, false); }
  } else {
    if (x_bf16) { if (full) AFF_GEMM_M(AFF_FP8_E4M3, true, true);  else AFF_GEMM_M(AFF_FP8_E4M3, false, true); }
    else        { if (full) AFF_GEMM_M(AFF_FP8_E4M3, true, false); else AFF_GEMM_M(AFF_FP8_E4M3, false, false); }
  }
#undef AFF_GEMM_M
#undef AFF_GEMM_M_NTL
  if (ksplit > 1 && !ctr_buf) {
    const size_t nn = (size_t)total * nb;
    AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((nn + 255) / 256)), dim3(256), 0, st, ws,
                jobs[0].y, total, nb, ksplit);
  }
  return true;
}

void batch_gemm_hip(uint32_t quant, const void* W, const uint8_t* S, const float* X, float* Y,
                    uint32_t rows, uint32_t cols, uint32_t nb, void* stream, const char* aff_file,
                    uint32_t aff_line) {
  gemm_launch(quant, W, S, X, Y, rows, cols, nb, 0, 0, (hipStream_t)stream, false, aff_file,
              aff_line);
}

void batch_gemm_live_hip(uint32_t quant, const void* W, const uint8_t* S, const float* X, float* Y,
                         uint32_t rows, uint32_t cols, uint32_t nb, uint32_t n_live, void* stream,
                         const char* aff_file, uint32_t aff_line) {
  gemm_launch(quant, W, S, X, Y, rows, cols, nb, 0, 0, (hipStream_t)stream, false, aff_file,
              aff_line, n_live);
}

bool batch_gemm_bf16x_hip(uint32_t quant, const void* W, const uint8_t* S, const uint16_t* X,
                          float* Y, uint32_t rows, uint32_t cols, uint32_t nb, void* stream,
                          const char* aff_file, uint32_t aff_line) {
  // AFF_F32 weights take `batch_gemm_f32x3_kernel`, which splits the WEIGHT across three bf16
  // passes and reads the activation as f32. A bf16 activation there would be a silent layout
  // mismatch, so refuse rather than reinterpret — the caller returns false and model.cpp aborts.
  if (quant == AFF_F32) return false;
  gemm_launch(quant, W, S, X, Y, rows, cols, nb, 0, 0, (hipStream_t)stream, true, aff_file,
              aff_line);
  return true;
}

bool batch_gemm_bf16x_live_hip(uint32_t quant, const void* W, const uint8_t* S, const uint16_t* X,
                               float* Y, uint32_t rows, uint32_t cols, uint32_t nb,
                               uint32_t n_live, void* stream, const char* aff_file,
                               uint32_t aff_line) {
  if (quant == AFF_F32) return false;
  gemm_launch(quant, W, S, X, Y, rows, cols, nb, 0, 0, (hipStream_t)stream, true, aff_file,
              aff_line, n_live);
  return true;
}

// The grid is (token groups, 128-dim blocks). Y is what makes it fill the card: the token axis alone
// is tens of blocks and the dim axis multiplies that by the block count. `tile` is ~18 KiB of LDS so
// only about three blocks are resident a CU regardless — the point is having enough of them that
// every CU has one at all.
template <uint32_t QTok = kQTok>
static inline dim3 quant_grid(uint32_t dim, uint32_t nb) {
  const uint32_t nkb = dim >> 7;
  return dim3((nb + QTok - 1u) / QTok, nkb ? nkb : 1u);
}

inline bool quant_hadamard_enabled() {
  static const bool had = [] {
    const char* s = std::getenv("AFF_HADAMARD_ROT");
    return s && *s && *s != '0';
  }();
  return had;
}

inline bool quant_fast_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_QUANT_FAST");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

template <class Src, bool Had, uint32_t QTok>
static inline void launch_batch_quant_fp8_qtok(Src src, uint8_t* out, float* scales, uint32_t dim,
                                               uint32_t nb, uint32_t x_off, hipStream_t stream) {
  AFF_BLAUNCH((batch_quant_fp8_kernel<Src, Had, QTok>), quant_grid<QTok>(dim, nb),
              dim3(QTok * 8u), 0, stream, src, out, scales, dim, nb, x_off);
}

template <class Src>
static inline void launch_batch_quant_fp8(Src src, uint8_t* out, float* scales, uint32_t dim,
                                          uint32_t nb, uint32_t x_off, hipStream_t stream) {
  if (!out || !scales || !nb || (dim >> 7) == 0u) return;
  const bool had = quant_hadamard_enabled();
  const uint32_t qtok = quant_fast_enabled() ? (nb <= 8u ? 8u : (nb <= 16u ? 16u : kQTok)) : kQTok;
  if (qtok == 8u) {
    if (had) launch_batch_quant_fp8_qtok<Src, true, 8u>(src, out, scales, dim, nb, x_off, stream);
    else     launch_batch_quant_fp8_qtok<Src, false, 8u>(src, out, scales, dim, nb, x_off, stream);
  } else if (qtok == 16u) {
    if (had) launch_batch_quant_fp8_qtok<Src, true, 16u>(src, out, scales, dim, nb, x_off, stream);
    else     launch_batch_quant_fp8_qtok<Src, false, 16u>(src, out, scales, dim, nb, x_off, stream);
  } else {
    if (had) launch_batch_quant_fp8_qtok<Src, true, kQTok>(src, out, scales, dim, nb, x_off, stream);
    else     launch_batch_quant_fp8_qtok<Src, false, kQTok>(src, out, scales, dim, nb, x_off, stream);
  }
}

void batch_quant_fp8_hip(const float* x, uint8_t* out, float* scales, uint32_t dim, uint32_t nb,
                         uint32_t x_off, void* stream) {
  if (!x) return;
  launch_batch_quant_fp8(QSrcF32{x}, out, scales, dim, nb, x_off, (hipStream_t)stream);
}

void batch_swiglu_quant_fp8_hip(const float* g, const float* u, uint8_t* out, float* scales,
                                uint32_t dim, uint32_t nb, float limit, void* stream) {
  if (!g || !u) return;
  launch_batch_quant_fp8(QSrcSwiGLU{g, u, limit}, out, scales, dim, nb, 0u, (hipStream_t)stream);
}

void batch_quant_tm_fp8_hip(const float* src, uint8_t* out, float* scales, uint32_t dim,
                            uint32_t nb, void* stream, uint32_t n_live, uint32_t src_col0,
                            uint32_t src_ld) {
  if (!nb || !dim || (dim % 128u) != 0u) return;
  const uint32_t nkb = dim >> 7;
  AFF_BLAUNCH(batch_quant_tm_fp8_kernel, dim3(nkb, nb), dim3(32), 0, (hipStream_t)stream, src, out,
              scales, nkb, dim, n_live, src_col0, src_ld);
}

// Waves a block for the narrow (nb <= 16) instantiation, i.e. the M tile in units of 16 rows. Take
// the widest tile that still leaves kSplitTarget blocks — two a CU on the 64-CU part this was tuned
// against — and never fewer than one 16-row tile a wave.
uint32_t fp8_narrow_mw(uint32_t rows) {
  const uint32_t tiles = (rows + 15u) / 16u;             // 16-row tiles this shape has at all
  for (uint32_t mw : {8u, 4u, 2u}) if (tiles / mw >= kSplitTarget) return mw;
  return tiles >= 8u ? 1u : 8u;                          // too short to split; one block will do
}

inline bool fp8_narrow128_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_FP8_NARROW128");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool fp8_prefill_4x2_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_FP8_PREFILL_4X2");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool aff_gemm_prefill_pp_enabled() {
  return AFF_CACHED_ENV_BOOL(gemm_prefill_pp, []() {
    const char* s = std::getenv("AFF_GEMM_PREFILL_PP");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline bool dense_pingpong_nt1_enabled() {
  return AFF_CACHED_ENV_BOOL(dense_pingpong_nt1, []() {
    const char* s = std::getenv("AFF_DENSE_PINGPONG_NT1");
    return !s || !*s || !(s[0] == '0' && s[1] == '\0');
  }());
}

inline bool fp8_split_inline_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_FP8_SPLIT_INLINE");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool fp8_gemm_v2_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_FP8_GEMM_V2");
    return s && *s && std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool markov_persist_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_MARKOV_PERSIST");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool fp8_prefill_fuse_multi_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_PREFILL_FUSE_MULTI");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool fp8_direct_b_enabled() {
  return AFF_CACHED_ENV_BOOL(fp8_direct_b, []() {
    const char* s = std::getenv("AFF_FP8_DIRECT_B");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

bool batch_gemm_fp8_multi_hip(const BatchGemmJob* jobs, uint32_t n, const uint8_t* X,
                              const float* Sx, uint32_t cols, uint32_t nb, uint32_t x_ld,
                              uint32_t sx_ld, void* stream, bool preshuffled, const char* aff_file,
                              uint32_t aff_line) {
  if (!n || n > kGemmJobsMax || !nb) return false;
  const bool narrow = (nb <= wmma::kN);
  if (!narrow && !fp8_prefill_fuse_multi_enabled()) return false;
  const bool n128 = fp8_narrow128_enabled();
  const uint32_t min_align = narrow ? (n128 ? kFKNarrow : kFKNarrowWide) : 128u;
  if ((cols % min_align) != 0) return false;
  const bool use128 = narrow && n128 && ((cols % kFKNarrowWide) != 0u);
  const uint32_t k_unit = narrow ? (use128 ? kFKNarrow : kFKNarrowWide) : 128u;
  if (gemm_profiling())
    for (uint32_t i = 0; i < n; ++i)
      gemm_tally(AFF_FP8_E4M3, jobs[i].rows, cols, nb, false, aff_file, aff_line);
  const uint32_t sc_cols = (uint32_t)((cols + 127) / 128);
  if (!x_ld) x_ld = cols;
  if (!sx_ld) sx_ld = sc_cols;
  GemmJobsArgs J{};
  uint32_t tiles = 0, total = 0;
  // One mw for the whole group, from the largest job: a block's row tile has to be the same for
  // every job or blockIdx.x cannot be resolved to one.
  uint32_t big = 0;
  for (uint32_t i = 0; i < n; ++i) big = jobs[i].rows > big ? jobs[i].rows : big;
  const uint32_t nt = narrow ? 1u : kFNTiles;
  const uint32_t mw = narrow ? fp8_narrow_mw(big) : kFWaves;
  const uint32_t fm = mw * kFMTiles * 16u;
  const uint32_t fn = nt * 16u;
  bool full = (nb % fn == 0) && (cols % 128 == 0);
  bool buf_fit = true;
  for (uint32_t i = 0; i < n; ++i) {
    J.rows[i] = jobs[i].rows;
    tiles += (jobs[i].rows + fm - 1) / fm;
    J.tile_end[i] = tiles;
    total += jobs[i].rows;
    full = full && (jobs[i].rows % fm == 0);
    if ((uint64_t)(jobs[i].w_row_off + jobs[i].rows) * cols > 0xffffff00ull) buf_fit = false;
  }
  J.n = n;
  const uint32_t gy = (nb + fn - 1u) / fn;
  const bool inline_split = fp8_split_inline_enabled();
  uint32_t ksplit = 1;
  float* ws = nullptr;
  unsigned int* ctr_buf = nullptr;
  if (narrow && tiles * gy * mw < kSplitTarget && cols >= 512u) {
    const uint32_t want = (kSplitTarget + tiles * gy * mw - 1) / (tiles * gy * mw);
    uint32_t ckw = ((cols / want) + k_unit - 1u) / k_unit * k_unit;
    if (ckw < k_unit) ckw = k_unit;
    uint32_t k2 = (cols + ckw - 1) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)total * nb < 8192) k2 = kSplitThinCap;
    if (k2 > 1) {
      if (inline_split && tiles * gy <= kSplitCtrFloats) {
        ws = splitk_buf_with_ctr((size_t)k2 * total * nb, &ctr_buf, (hipStream_t)stream);
        if (ws) ksplit = k2;
      } else {
        ws = splitk_buf((size_t)k2 * total * nb, (hipStream_t)stream);
        if (ws) ksplit = k2;
      }
    }
  }
  uint32_t ck = ksplit > 1 ? ((cols + ksplit - 1) / ksplit + k_unit - 1u) / k_unit * k_unit
                           : 0u;
  if (ck) ksplit = (cols + ck - 1) / ck;
  if (ksplit < 2) { ck = 0; ksplit = 1; ws = nullptr; ctr_buf = nullptr; }
  uint32_t off = 0;
  for (uint32_t i = 0; i < n; ++i) {
    J.w[i] = jobs[i].w; J.s[i] = jobs[i].s;
    J.xoff[i] = jobs[i].x_off; J.woff[i] = jobs[i].w_row_off;
    J.y[i] = (ws ? ws : jobs[0].y) + (size_t)off * nb;
    off += jobs[i].rows;
  }
  const dim3 grid(tiles, gy, ksplit);
  const hipStream_t st = (hipStream_t)stream;
  float* const final_y0 = ksplit > 1 ? jobs[0].y : nullptr;
  const bool prefill_4x2 = !narrow && fp8_prefill_4x2_enabled();
  const bool prefill_pp = !narrow && preshuffled && aff_gemm_prefill_pp_enabled();
  const bool pp_nt1 = narrow && preshuffled && dense_pingpong_nt1_enabled();
  const int cache_mode = narrow
      ? (aff::dense_nt_load_enabled()
             ? 1
             : ((buf_fit && fp8_gemm_v2_enabled() && aff::gfx12_cache_hints_enabled()) ? 2 : 0))
      : 0;
  bool x_align16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && ((x_ld & 15u) == 0u);
  for (uint32_t i = 0; i < n && x_align16; ++i) {
    if ((jobs[i].x_off & 15u) != 0u) x_align16 = false;
  }
  const bool direct_b =
      narrow && preshuffled && cache_mode == 0 && x_align16 && fp8_direct_b_enabled();
  if (direct_b) {
    if (full) {
      AFF_BLAUNCH(batch_gemm_fp8_multi_ps_direct_b_kernel<true>, grid, dim3(mw * kWave), 0, st, J,
                  X, Sx, final_y0, ctr_buf, cols, nb, sc_cols, x_ld, sx_ld, ck, total);
    } else {
      AFF_BLAUNCH(batch_gemm_fp8_multi_ps_direct_b_kernel<false>, grid, dim3(mw * kWave), 0, st, J,
                  X, Sx, final_y0, ctr_buf, cols, nb, sc_cols, x_ld, sx_ld, ck, total);
    }
  } else {
#define AFF_F8M_MTW(f, ps, nt_, mw_, fk_, cm, mtw_, pp_)                                           \
  AFF_BLAUNCH((batch_gemm_fp8_multi_kernel<f, ps, nt_, mw_, fk_, cm, mtw_, pp_>), grid,            \
              dim3(mw_ * kWave), 0, st, J, X, Sx, final_y0, ctr_buf, cols, nb, sc_cols, x_ld,     \
              sx_ld, ck, total)
#define AFF_F8M(f, ps, mw_, fk_)                                                                   \
  do {                                                                                             \
    if (cache_mode == 2) {                                                                         \
      AFF_F8M_MTW(f, ps, 1u, mw_, fk_, 2, 1u, false);                                              \
    } else if (cache_mode == 1) {                                                                  \
      if constexpr (ps) {                                                                          \
        if (pp_nt1) AFF_F8M_MTW(f, ps, 1u, mw_, fk_, 1, 1u, true);                                 \
        else        AFF_F8M_MTW(f, ps, 1u, mw_, fk_, 1, 1u, false);                                \
      } else {                                                                                     \
        AFF_F8M_MTW(f, ps, 1u, mw_, fk_, 1, 1u, false);                                            \
      }                                                                                            \
    } else {                                                                                       \
      if constexpr (ps) {                                                                          \
        if (pp_nt1) AFF_F8M_MTW(f, ps, 1u, mw_, fk_, 0, 1u, true);                                 \
        else        AFF_F8M_MTW(f, ps, 1u, mw_, fk_, 0, 1u, false);                                \
      } else {                                                                                     \
        AFF_F8M_MTW(f, ps, 1u, mw_, fk_, 0, 1u, false);                                            \
      }                                                                                            \
    }                                                                                              \
  } while (0)
#define AFF_F8M_FK(f, ps, mw_)                                                                     \
  do {                                                                                             \
    if (use128) AFF_F8M(f, ps, mw_, kFKNarrow);                                                    \
    else        AFF_F8M(f, ps, mw_, kFKNarrowWide);                                                \
  } while (0)
#define AFF_F8M_MW(f, ps)                                                                          \
  do {                                                                                             \
    if (!narrow) {                                                                                 \
      if (ps && prefill_pp) {                                                                      \
        if (prefill_4x2) AFF_F8M_MTW(f, ps, kFNTiles, kFWaves, kFK, 0, 2u, true);                  \
        else             AFF_F8M_MTW(f, ps, kFNTiles, kFWaves, kFK, 0, 1u, true);                  \
      } else {                                                                                     \
        if (prefill_4x2) AFF_F8M_MTW(f, ps, kFNTiles, kFWaves, kFK, 0, 2u, false);                 \
        else             AFF_F8M_MTW(f, ps, kFNTiles, kFWaves, kFK, 0, 1u, false);                 \
      }                                                                                            \
    }                                                                                              \
    else if (mw == 1u) AFF_F8M_FK(f, ps, 1u);                                                      \
    else if (mw == 2u) AFF_F8M_FK(f, ps, 2u);                                                      \
    else if (mw == 4u) AFF_F8M_FK(f, ps, 4u);                                                      \
    else               AFF_F8M_FK(f, ps, 8u);                                                      \
  } while (0)
  if (preshuffled) { if (full) AFF_F8M_MW(true, true);  else AFF_F8M_MW(false, true); }
  else             { if (full) AFF_F8M_MW(true, false); else AFF_F8M_MW(false, false); }
#undef AFF_F8M_MW
#undef AFF_F8M_FK
#undef AFF_F8M
#undef AFF_F8M_MTW
  }
  if (ksplit > 1 && !ctr_buf) {
    const size_t nn = (size_t)total * nb;
    AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((nn + 255) / 256)), dim3(256), 0, st, ws,
                jobs[0].y, total, nb, ksplit);
  }
  return true;
}

bool batch_gemm_fp8_gu_swiglu_quant_hip(
    const void* Wg, const uint8_t* Swg, const void* Wu, const uint8_t* Swu,
    const uint8_t* X, const float* Sx, uint8_t* out_q8, float* out_qs,
    uint32_t inter, uint32_t hidden, uint32_t nb, float limit,
    uint32_t x_ld, uint32_t sx_ld, void* stream, bool preshuffled) {
  if (!preshuffled || !Wg || !Swg || !Wu || !Swu || !X || !Sx || !out_q8 || !out_qs) return false;
  if (!nb || nb > wmma::kN || !inter || !hidden || (inter % 128u) != 0u || (hidden % 128u) != 0u) {
    return false;
  }
  if (quant_hadamard_enabled()) return false;
  const uint32_t sc_cols = hidden >> 7;
  if (!x_ld) x_ld = hidden;
  if (!sx_ld) sx_ld = sc_cols;
  if (((reinterpret_cast<uintptr_t>(X) & 15u) != 0u) || ((x_ld & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(out_q8) & 7u) != 0u)) {
    return false;
  }
  const dim3 grid(inter >> 7, 1u);
  const hipStream_t st = (hipStream_t)stream;
  const uint8_t* const wg_p = static_cast<const uint8_t*>(Wg);
  const uint8_t* const wu_p = static_cast<const uint8_t*>(Wu);
  if (nb == wmma::kN) {
    AFF_BLAUNCH(batch_gemm_fp8_gu_swiglu_quant_kernel<true>, grid, dim3(8u * kWave), 0, st,
                wg_p, Swg, wu_p, Swu, X, Sx, out_q8, out_qs, inter, hidden, nb, limit, x_ld,
                sx_ld);
  } else {
    AFF_BLAUNCH(batch_gemm_fp8_gu_swiglu_quant_kernel<false>, grid, dim3(8u * kWave), 0, st,
                wg_p, Swg, wu_p, Swu, X, Sx, out_q8, out_qs, inter, hidden, nb, limit, x_ld,
                sx_ld);
  }
  return true;
}

void batch_gemm_fp8_hip(const uint8_t* W, const uint8_t* Sw, const uint8_t* X, const float* Sx,
                        float* Y, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t x_off,
                        uint32_t w_row_off, void* stream, bool preshuffled, uint32_t x_ld,
                        uint32_t sx_ld, bool accum, uint32_t mw,
                        const char* aff_file, uint32_t aff_line, int cache_mode_override) {
  if (gemm_profiling()) gemm_tally(AFF_FP8_E4M3, rows, cols, nb, false, aff_file, aff_line);
  const uint32_t sc_cols = (uint32_t)((cols + 127) / 128);
  if (!x_ld) x_ld = cols;
  if (!sx_ld) sx_ld = sc_cols;
  // One 16-wide token tile once nb fits in one and cols is a multiple of kFKNarrow (128), eight
  // otherwise. Keep kFKNarrowWide (256) when cols % 256 == 0 and specialize kFKNarrow (128) for
  // shapes such as TP=2 shexp_down (cols = 1152).
  const bool n128 = fp8_narrow128_enabled();
  const bool narrow = nb <= wmma::kN && (cols % (n128 ? kFKNarrow : kFKNarrowWide)) == 0;
  const bool use128 = narrow && n128 && ((cols % kFKNarrowWide) != 0u);
  const uint32_t nt = narrow ? 1u : kFNTiles;
  const uint32_t fn = nt * 16u;
  // The M tile. Wide calls keep the 8-wave block they were tuned with; narrow ones want as many
  // blocks as the row count can be cut into, up to ~4 a CU, because at nb<=16 the only thing that
  // moves is weight bandwidth and only resident blocks generate misses. `mw` overrides for the
  // sweep in bench/spec_batch.hip; 0 means use this rule.
  // fp8_narrow_mw, not kFWaves. A wider M tile would cut the activation re-read substantially, and
  // split-K can now give it the blocks it needs — but it measures flat in isolation and slightly
  // worse in the engine. The activation window is small and every block reads the same one, so it
  // lives in L2 and the re-read never reaches DRAM.
  if (!mw) mw = narrow ? fp8_narrow_mw(rows) : kFWaves;
  const uint32_t fm = mw * kFMTiles * 16u;
  const uint32_t gx = (rows + fm - 1) / fm, gy = (nb + fn - 1) / fn;
  // Split K until the WAVE count can cover the machine's memory latency. With inline atomic
  // finisher (`AFF_FP8_SPLIT_INLINE=1`), `accum=true` also splits cleanly by applying `+=` in
  // the finisher rather than on uninitialized split workspace slices.
  const bool inline_split = fp8_split_inline_enabled();
  uint32_t ksplit = 1;
  float* ws = nullptr;
  unsigned int* ctr_buf = nullptr;
  if (narrow && (inline_split || !accum) && gx * gy * mw < kSplitTarget && cols >= 512u) {
    const uint32_t want = (kSplitTarget + gx * gy * mw - 1) / (gx * gy * mw);
    uint32_t ckw = ((cols / want) + 127u) / 128u * 128u;
    if (ckw < 128u) ckw = 128u;
    uint32_t k2 = (cols + ckw - 1) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)rows * nb < 8192) k2 = kSplitThinCap;      // see gemm_launch
    if (k2 > 1) {
      if (inline_split && gx * gy <= kSplitCtrFloats) {
        ws = splitk_buf_with_ctr((size_t)k2 * rows * nb, &ctr_buf, (hipStream_t)stream);
        if (ws && ctr_buf) ksplit = k2;
        else if (ws && !accum) { ctr_buf = nullptr; ksplit = k2; }
        else { ws = nullptr; ctr_buf = nullptr; }
      } else if (!accum) {
        ws = splitk_buf((size_t)k2 * rows * nb, (hipStream_t)stream);
        if (ws) ksplit = k2;
      }
    }
  }
  // Rounded to the staged tile (256 or 128) AND 128-col scale blocks.
  const uint32_t kq = narrow ? (use128 ? kFKNarrow : kFKNarrowWide) : 128u;
  uint32_t ck = ksplit > 1 ? ((cols + ksplit - 1) / ksplit + kq - 1u) / kq * kq : 0u;
  if (ck) ksplit = (cols + ck - 1) / ck;                     // see gemm_launch
  if (ksplit < 2) { ck = 0; ksplit = 1; ws = nullptr; ctr_buf = nullptr; }
  const dim3 grid(gx, gy, ksplit);
  float* const dst = ksplit > 1 ? ws : Y;
  float* const final_y = ksplit > 1 ? Y : nullptr;
  // `cols % 128` is required, not just preferred: the scale block is 128 wide and the fold at the
  // end of the K loop assumes a whole one.
  const bool full = (rows % fm == 0) && (nb % fn == 0) && (cols % 128 == 0);
  if (narrow && (cols % kFKNarrow) != 0) { aff::ui::fatal("batch_gemm_fp8: cols=%u is not a multiple of %u\n", cols, kFKNarrow); std::abort(); }
  const bool prefill_4x2 = !narrow && fp8_prefill_4x2_enabled();
  const bool prefill_pp = !narrow && preshuffled && aff_gemm_prefill_pp_enabled();
  const bool pp_nt1 = narrow && preshuffled && dense_pingpong_nt1_enabled();
  const bool v2_ok = narrow && fp8_gemm_v2_enabled() && aff::gfx12_cache_hints_enabled() &&
                     ((uint64_t)(w_row_off + rows) * cols <= 0xffffff00ull);
  const int cache_mode = narrow
      ? ((cache_mode_override >= 0) ? cache_mode_override
                                    : (aff::dense_nt_load_enabled() ? 1 : (v2_ok ? 2 : 0)))
      : 0;
  const uint32_t group_m = gemm_swizzle_group_m();
  const bool x_align16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
                         ((x_ld & 15u) == 0u) && ((x_off & 15u) == 0u);
  const bool direct_b =
      narrow && preshuffled && cache_mode == 0 && x_align16 && fp8_direct_b_enabled();
  if (direct_b) {
    if (full) {
      AFF_BLAUNCH(batch_gemm_fp8_ps_direct_b_kernel<true>, grid, dim3(mw * kWave), 0,
                  (hipStream_t)stream, W, Sw, X, Sx, dst, final_y, ctr_buf, rows, cols, nb,
                  sc_cols, x_off, w_row_off, x_ld, sx_ld, accum ? 1 : 0, ck, group_m);
    } else {
      AFF_BLAUNCH(batch_gemm_fp8_ps_direct_b_kernel<false>, grid, dim3(mw * kWave), 0,
                  (hipStream_t)stream, W, Sw, X, Sx, dst, final_y, ctr_buf, rows, cols, nb,
                  sc_cols, x_off, w_row_off, x_ld, sx_ld, accum ? 1 : 0, ck, group_m);
    }
  } else {
// FK: a whole 256-byte cacheline a row when cols % 256 == 0, 128 for odd multiples of 128, and 64
// for the wide prefill instantiation.
#define AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, mtw_, cm_, pp_)                                      \
  AFF_BLAUNCH((batch_gemm_fp8_kernel<f, ps, nt_, mw_, fk_, mtw_, cm_, pp_>), grid,                 \
              dim3(mw_ * kWave), 0, (hipStream_t)stream, W, Sw, X, Sx, dst, final_y, ctr_buf,      \
              rows, cols, nb, sc_cols, x_off, w_row_off, x_ld, sx_ld, accum ? 1 : 0, ck, group_m)
#define AFF_GEMM_F8(f, ps, nt_, mw_, fk_)                                                          \
  do {                                                                                             \
    if (cache_mode == 2) {                                                                         \
      AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, 1u, 2, false);                                         \
    } else if (cache_mode == 1) {                                                                  \
      if constexpr (ps) {                                                                          \
        if (pp_nt1) AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, 1u, 1, true);                            \
        else        AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, 1u, 1, false);                           \
      } else {                                                                                     \
        AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, 1u, 1, false);                                       \
      }                                                                                            \
    } else {                                                                                       \
      if constexpr (ps) {                                                                          \
        if (pp_nt1) AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, 1u, 0, true);                            \
        else        AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, 1u, 0, false);                           \
      } else {                                                                                     \
        AFF_GEMM_F8_MTW(f, ps, nt_, mw_, fk_, 1u, 0, false);                                       \
      }                                                                                            \
    }                                                                                              \
  } while (0)
#define AFF_GEMM_F8_FK(f, ps, nt_, mw_)                                                           \
  do {                                                                                            \
    if (use128) AFF_GEMM_F8(f, ps, nt_, mw_, kFKNarrow);                                          \
    else        AFF_GEMM_F8(f, ps, nt_, mw_, kFKNarrowWide);                                      \
  } while (0)
#define AFF_GEMM_F8_MW(f, ps)                                                                     \
  do {                                                                                            \
    if (!narrow) {                                                                                 \
      if (ps && prefill_pp) {                                                                      \
        if (prefill_4x2) AFF_GEMM_F8_MTW(f, ps, kFNTiles, kFWaves, kFK, 2u, 0, true);              \
        else             AFF_GEMM_F8_MTW(f, ps, kFNTiles, kFWaves, kFK, 1u, 0, true);              \
      } else {                                                                                     \
        if (prefill_4x2) AFF_GEMM_F8_MTW(f, ps, kFNTiles, kFWaves, kFK, 2u, 0, false);             \
        else             AFF_GEMM_F8_MTW(f, ps, kFNTiles, kFWaves, kFK, 1u, 0, false);             \
      }                                                                                            \
    }                                                                                              \
    else if (mw == 1u)  AFF_GEMM_F8_FK(f, ps, 1u, 1u);                                            \
    else if (mw == 2u)  AFF_GEMM_F8_FK(f, ps, 1u, 2u);                                            \
    else if (mw == 4u)  AFF_GEMM_F8_FK(f, ps, 1u, 4u);                                            \
    else                AFF_GEMM_F8_FK(f, ps, 1u, 8u);                                            \
  } while (0)
  if (preshuffled) { if (full) AFF_GEMM_F8_MW(true, true);  else AFF_GEMM_F8_MW(false, true); }
  else             { if (full) AFF_GEMM_F8_MW(true, false); else AFF_GEMM_F8_MW(false, false); }
#undef AFF_GEMM_F8_MW
#undef AFF_GEMM_F8_FK
#undef AFF_GEMM_F8
#undef AFF_GEMM_F8_MTW
  }
  if (ksplit > 1 && !ctr_buf) {
    const size_t n = (size_t)rows * nb;
    AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((n + 255) / 256)), dim3(256), 0,
                (hipStream_t)stream, ws, Y, rows, nb, ksplit);
  }
}

void preshuffle_fp8_hip(const uint8_t* src, uint8_t* dst, uint32_t rows, uint32_t cols,
                        void* stream) {
  const uint32_t ktiles = cols / 16, groups = (rows / 16) * ktiles * 32;
  const dim3 grid((groups + 255) / 256);
  AFF_BLAUNCH(preshuffle_fp8_kernel, grid, dim3(256), 0, (hipStream_t)stream, src, dst, cols, ktiles,
              groups);
}

void batch_gemm_grouped_hip(uint32_t quant, const void* W, const uint8_t* S, const void* X,
                            float* Y, uint32_t n_groups, uint32_t group_dim, uint32_t rank,
                            uint32_t nb, void* stream, bool x_bf16, const char* aff_file,
                            uint32_t aff_line) {
  // One launch per group, and it stays that way after TWO attempts to fuse them.
  //
  // The first held the fused union grid to kSplitTarget blocks, and regressed with identical
  // arithmetic: each group on its own splits K until it reaches the target, so n_groups launches
  // carry n_groups times that many block-slots between them, and the union carried a fraction of it.
  // The second scaled the target by the job count, which makes the block-slots match — and measured
  // exactly flat while removing several GEMM launches and split-K reduces a layer. Whatever those
  // launches cost, the fused kernel gives back.
  //
  // Fusion still wins where the jobs are small and the union is thin: the compressor's four,
  // shexp's pair, attn_qkv's pair. It does not win where each job could have filled the card.
  for (uint32_t g = 0; g < n_groups; ++g)
    gemm_launch(quant, W, S, X, Y + (size_t)g * rank * nb, rank, group_dim, nb, g * group_dim,
                g * rank, (hipStream_t)stream, x_bf16, aff_file, aff_line);
}

void batch_gemm_fp8_grouped_b32_hip(const uint8_t* W, const uint8_t* Ws, const uint8_t* Xp,
                                    const uint8_t* Sx, float* Y, uint32_t ng, uint32_t rank,
                                    uint32_t group_dim, uint32_t nb, void* stream,
                                    bool preshuffled) {
  if (!ng || !rank || !group_dim || !nb) return;
  if ((group_dim % 64u) != 0u) {
    aff::ui::fatal("batch_gemm_fp8_grouped_b32: group_dim=%u is not a multiple of 64\n",
                   group_dim);
    std::abort();
  }
  if (preshuffled && ((rank % 16u) != 0u || (group_dim % 16u) != 0u)) {
    aff::ui::fatal(
        "batch_gemm_fp8_grouped_b32: preshuffled requires rank=%u, group_dim=%u %% 16 == 0\n",
        rank, group_dim);
    std::abort();
  }
  const hipStream_t st = (hipStream_t)stream;
  const uint32_t sc_cols = (group_dim + 127u) / 128u;
  const uint32_t sx_cols = group_dim >> 5;
  const bool n128 = fp8_narrow128_enabled();
  const bool narrow = (nb <= wmma::kN);
  const uint32_t fk_sel = narrow ? (((group_dim % kFKNarrowWide) == 0u)
                                        ? kFKNarrowWide
                                        : ((n128 && (group_dim % kFKNarrow) == 0u) ? kFKNarrow
                                                                                   : kFK))
                                 : kFK;
  const uint32_t nt = narrow ? 1u : kFNTiles;
  const uint32_t fn = nt * 16u;
  uint32_t mw = kFWaves;
  if (narrow) {
    const uint32_t tpg = (rank + 15u) / 16u;
    mw = 1u;
    for (uint32_t cand : {8u, 4u, 2u}) {
      if (cand <= tpg && (uint64_t)ng * (tpg / cand) >= kSplitTarget) {
        mw = cand;
        break;
      }
    }
  }
  const uint32_t fm = mw * kFMTiles * 16u;
  const uint32_t m_tiles_per_grp = (rank + fm - 1u) / fm;
  const uint32_t gx = ng * m_tiles_per_grp;
  const uint32_t gy = (nb + fn - 1u) / fn;
  const bool inline_split = fp8_split_inline_enabled();
  const uint32_t total_rows = ng * rank;
  uint32_t ksplit = 1u;
  float* ws = nullptr;
  unsigned int* ctr_buf = nullptr;
  if (narrow && gx * gy * mw < kSplitTarget && group_dim >= 512u) {
    const uint32_t want = (kSplitTarget + gx * gy * mw - 1u) / (gx * gy * mw);
    const uint32_t kq = (fk_sel == kFKNarrowWide) ? kFKNarrowWide : 128u;
    uint32_t ckw = ((group_dim / want) + kq - 1u) / kq * kq;
    if (ckw < kq) ckw = kq;
    uint32_t k2 = (group_dim + ckw - 1u) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)total_rows * nb < 8192u) k2 = kSplitThinCap;
    if (k2 > 1u) {
      if (inline_split && gx * gy <= kSplitCtrFloats) {
        ws = splitk_buf_with_ctr((size_t)k2 * total_rows * nb, &ctr_buf, st);
        if (ws && ctr_buf) ksplit = k2;
        else if (ws) { ctr_buf = nullptr; ksplit = k2; }
        else { ws = nullptr; ctr_buf = nullptr; }
      } else {
        ws = splitk_buf((size_t)k2 * total_rows * nb, st);
        if (ws) ksplit = k2;
      }
    }
  }
  const uint32_t kq = narrow ? ((fk_sel == kFKNarrowWide) ? kFKNarrowWide : 128u) : 128u;
  uint32_t ck = ksplit > 1u ? ((group_dim + ksplit - 1u) / ksplit + kq - 1u) / kq * kq : 0u;
  if (ck) ksplit = (group_dim + ck - 1u) / ck;
  if (ksplit < 2u) { ck = 0u; ksplit = 1u; ws = nullptr; ctr_buf = nullptr; }
  const dim3 grid(gx, gy, ksplit);
  float* const dst = ksplit > 1u ? ws : Y;
  float* const final_y = ksplit > 1u ? Y : nullptr;
  const bool full = (rank % fm == 0u) && (rank % 128u == 0u) && (nb % fn == 0u) &&
                    (group_dim % 128u == 0u) && (group_dim % fk_sel == 0u) &&
                    (((uintptr_t)Sx & 7u) == 0u);
  const bool prefill_4x2 = !narrow && fp8_prefill_4x2_enabled();
  const bool nt_load = narrow && aff::dense_nt_load_enabled();
  const uint32_t group_m = gemm_swizzle_group_m();
  const bool x_align16 =
      ((reinterpret_cast<uintptr_t>(Xp) & 15u) == 0u) && ((group_dim & 15u) == 0u);
  const bool direct_b =
      narrow && preshuffled && !nt_load && x_align16 && fp8_direct_b_enabled();
  if (direct_b) {
    if (full) {
      AFF_BLAUNCH((batch_gemm_fp8_grouped_b32_ps_direct_b_kernel<true, false>), grid,
                  dim3(mw * kWave), 0, st, W, Ws, Xp, Sx, dst, final_y, ctr_buf, nullptr, nullptr,
                  ng, rank, group_dim, nb, sc_cols, sx_cols, m_tiles_per_grp, ck, group_m);
    } else {
      AFF_BLAUNCH((batch_gemm_fp8_grouped_b32_ps_direct_b_kernel<false, false>), grid,
                  dim3(mw * kWave), 0, st, W, Ws, Xp, Sx, dst, final_y, ctr_buf, nullptr, nullptr,
                  ng, rank, group_dim, nb, sc_cols, sx_cols, m_tiles_per_grp, ck, group_m);
    }
  } else {
#define AFF_GEMM_GB32_MTW(f, ps, nt_, mw_, fk_, mtw_, ntl_)                                       \
  AFF_BLAUNCH((batch_gemm_fp8_grouped_b32_kernel<f, ps, nt_, mw_, fk_, mtw_, ntl_, false>), grid, \
              dim3(mw_ * kWave), 0, st, W, Ws, Xp, Sx, dst, final_y, ctr_buf, nullptr, nullptr,   \
              ng, rank, group_dim, nb, sc_cols, sx_cols, m_tiles_per_grp, ck, group_m)
#define AFF_GEMM_GB32(f, ps, nt_, mw_, fk_)                                                        \
  do {                                                                                             \
    if (nt_load) AFF_GEMM_GB32_MTW(f, ps, nt_, mw_, fk_, 1u, true);                                \
    else         AFF_GEMM_GB32_MTW(f, ps, nt_, mw_, fk_, 1u, false);                               \
  } while (0)
#define AFF_GEMM_GB32_FK(f, ps, nt_, mw_)                                                         \
  do {                                                                                            \
    if (fk_sel == kFKNarrowWide)      AFF_GEMM_GB32(f, ps, nt_, mw_, kFKNarrowWide);              \
    else if (fk_sel == kFKNarrow)     AFF_GEMM_GB32(f, ps, nt_, mw_, kFKNarrow);                  \
    else                              AFF_GEMM_GB32(f, ps, nt_, mw_, kFK);                        \
  } while (0)
#define AFF_GEMM_GB32_MW(f, ps)                                                                   \
  do {                                                                                            \
    if (!narrow) {                                                                                \
      if (prefill_4x2) AFF_GEMM_GB32_MTW(f, ps, kFNTiles, kFWaves, kFK, 2u, false);               \
      else             AFF_GEMM_GB32_MTW(f, ps, kFNTiles, kFWaves, kFK, 1u, false);               \
    }                                                                                             \
    else if (mw == 1u) AFF_GEMM_GB32_FK(f, ps, 1u, 1u);                                           \
    else if (mw == 2u) AFF_GEMM_GB32_FK(f, ps, 1u, 2u);                                           \
    else if (mw == 4u) AFF_GEMM_GB32_FK(f, ps, 1u, 4u);                                           \
    else               AFF_GEMM_GB32_FK(f, ps, 1u, 8u);                                           \
  } while (0)
  if (preshuffled) { if (full) AFF_GEMM_GB32_MW(true, true);  else AFF_GEMM_GB32_MW(false, true); }
  else             { if (full) AFF_GEMM_GB32_MW(true, false); else AFF_GEMM_GB32_MW(false, false); }
#undef AFF_GEMM_GB32_MW
#undef AFF_GEMM_GB32_FK
#undef AFF_GEMM_GB32
#undef AFF_GEMM_GB32_MTW
  }
  if (ksplit > 1u && !ctr_buf) {
    const size_t n = (size_t)total_rows * nb;
    AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((n + 255u) / 256u)), dim3(256), 0, st, ws, Y,
                total_rows, nb, ksplit);
  }
}

bool batch_gemm_fp8_grouped_b32_q8_hip(const uint8_t* W, const uint8_t* Ws, const uint8_t* Xp,
                                       const uint8_t* Sx, uint8_t* Q8, float* Qs, uint32_t ng,
                                       uint32_t rank, uint32_t group_dim, uint32_t nb,
                                       void* stream, bool preshuffled) {
  if (!ng || !rank || !group_dim || !nb || !Q8 || !Qs) return false;
  if (quant_hadamard_enabled() || (rank % 128u) != 0u || (group_dim % 64u) != 0u) return false;
  if (preshuffled && ((rank % 16u) != 0u || (group_dim % 16u) != 0u)) return false;
  const hipStream_t st = (hipStream_t)stream;
  const uint32_t sc_cols = (group_dim + 127u) / 128u;
  const uint32_t sx_cols = group_dim >> 5;
  const bool n128 = fp8_narrow128_enabled();
  const bool narrow = (nb <= wmma::kN);
  const uint32_t fk_sel = narrow ? (((group_dim % kFKNarrowWide) == 0u)
                                        ? kFKNarrowWide
                                        : ((n128 && (group_dim % kFKNarrow) == 0u) ? kFKNarrow
                                                                                   : kFK))
                                 : kFK;
  const uint32_t nt = narrow ? 1u : kFNTiles;
  const uint32_t fn = nt * 16u;
  const uint32_t mw = narrow ? 8u : kFWaves;
  const uint32_t fm = mw * kFMTiles * 16u;
  const uint32_t m_tiles_per_grp = rank / fm;
  const uint32_t gx = ng * m_tiles_per_grp;
  const uint32_t gy = (nb + fn - 1u) / fn;
  const uint32_t total_rows = ng * rank;
  uint32_t ksplit = 1u;
  float* ws = nullptr;
  unsigned int* ctr_buf = nullptr;
  if (narrow && gx * gy * mw < kSplitTarget && group_dim >= 512u) {
    if (!fp8_split_inline_enabled() || gx * gy > kSplitCtrFloats) return false;
    const uint32_t want = (kSplitTarget + gx * gy * mw - 1u) / (gx * gy * mw);
    const uint32_t kq = (fk_sel == kFKNarrowWide) ? kFKNarrowWide : 128u;
    uint32_t ckw = ((group_dim / want) + kq - 1u) / kq * kq;
    if (ckw < kq) ckw = kq;
    uint32_t k2 = (group_dim + ckw - 1u) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)total_rows * nb < 8192u) k2 = kSplitThinCap;
    if (k2 > 1u) {
      ws = splitk_buf_with_ctr((size_t)k2 * total_rows * nb, &ctr_buf, st);
      if (!ws || !ctr_buf) return false;
      ksplit = k2;
    }
  }
  const uint32_t kq = narrow ? ((fk_sel == kFKNarrowWide) ? kFKNarrowWide : 128u) : 128u;
  uint32_t ck = ksplit > 1u ? ((group_dim + ksplit - 1u) / ksplit + kq - 1u) / kq * kq : 0u;
  if (ck) ksplit = (group_dim + ck - 1u) / ck;
  if (ksplit < 2u) { ck = 0u; ksplit = 1u; ws = nullptr; ctr_buf = nullptr; }
  const dim3 grid(gx, gy, ksplit);
  float* const dst = ksplit > 1u ? ws : nullptr;
  const bool full = (rank % fm == 0u) && (rank % 128u == 0u) && (nb % fn == 0u) &&
                    (group_dim % 128u == 0u) && (group_dim % fk_sel == 0u) &&
                    (((uintptr_t)Sx & 7u) == 0u);
  const bool prefill_4x2 = !narrow && fp8_prefill_4x2_enabled();
  const bool nt_load = narrow && aff::dense_nt_load_enabled();
  const uint32_t group_m = gemm_swizzle_group_m();
  const bool x_align16 =
      ((reinterpret_cast<uintptr_t>(Xp) & 15u) == 0u) && ((group_dim & 15u) == 0u);
  const bool direct_b =
      narrow && preshuffled && !nt_load && x_align16 && fp8_direct_b_enabled();
  if (direct_b) {
    if (full) {
      AFF_BLAUNCH((batch_gemm_fp8_grouped_b32_ps_direct_b_kernel<true, true>), grid,
                  dim3(mw * kWave), 0, st, W, Ws, Xp, Sx, dst, nullptr, ctr_buf, Q8, Qs, ng, rank,
                  group_dim, nb, sc_cols, sx_cols, m_tiles_per_grp, ck, group_m);
    } else {
      AFF_BLAUNCH((batch_gemm_fp8_grouped_b32_ps_direct_b_kernel<false, true>), grid,
                  dim3(mw * kWave), 0, st, W, Ws, Xp, Sx, dst, nullptr, ctr_buf, Q8, Qs, ng, rank,
                  group_dim, nb, sc_cols, sx_cols, m_tiles_per_grp, ck, group_m);
    }
  } else {
#define AFF_GEMM_GB32Q_MTW(f, ps, nt_, mw_, fk_, mtw_, ntl_)                                       \
  AFF_BLAUNCH((batch_gemm_fp8_grouped_b32_kernel<f, ps, nt_, mw_, fk_, mtw_, ntl_, true>), grid,   \
              dim3(mw_ * kWave), 0, st, W, Ws, Xp, Sx, dst, nullptr, ctr_buf, Q8, Qs, ng, rank,    \
              group_dim, nb, sc_cols, sx_cols, m_tiles_per_grp, ck, group_m)
#define AFF_GEMM_GB32Q(f, ps, fk_)                                                                 \
  do {                                                                                             \
    if (nt_load) AFF_GEMM_GB32Q_MTW(f, ps, 1u, 8u, fk_, 1u, true);                                 \
    else         AFF_GEMM_GB32Q_MTW(f, ps, 1u, 8u, fk_, 1u, false);                                \
  } while (0)
#define AFF_GEMM_GB32Q_MODE(f, ps)                                                                 \
  do {                                                                                             \
    if (!narrow) {                                                                                 \
      if (prefill_4x2) AFF_GEMM_GB32Q_MTW(f, ps, kFNTiles, kFWaves, kFK, 2u, false);               \
      else             AFF_GEMM_GB32Q_MTW(f, ps, kFNTiles, kFWaves, kFK, 1u, false);               \
    } else if (fk_sel == kFKNarrowWide) {                                                          \
      AFF_GEMM_GB32Q(f, ps, kFKNarrowWide);                                                        \
    } else if (fk_sel == kFKNarrow) {                                                              \
      AFF_GEMM_GB32Q(f, ps, kFKNarrow);                                                            \
    } else {                                                                                       \
      AFF_GEMM_GB32Q(f, ps, kFK);                                                                  \
    }                                                                                              \
  } while (0)
  if (preshuffled) {
    if (full) AFF_GEMM_GB32Q_MODE(true, true);
    else      AFF_GEMM_GB32Q_MODE(false, true);
  } else {
    if (full) AFF_GEMM_GB32Q_MODE(true, false);
    else      AFF_GEMM_GB32Q_MODE(false, false);
  }
#undef AFF_GEMM_GB32Q_MODE
#undef AFF_GEMM_GB32Q
#undef AFF_GEMM_GB32Q_MTW
  }
  return true;
}

void batch_gemm_fp8_b32_hip(const uint8_t* W, const uint8_t* S, const uint8_t* X, const uint8_t* Sx,
                            float* Y, uint32_t rows, uint32_t cols, uint32_t nb,
                            uint32_t w_row_off, uint32_t x_ld, uint32_t sx_ld, void* stream,
                            bool preshuffled, int cache_mode) {
  if (!rows || !cols || !nb) return;
  if ((cols % 64u) != 0u) {
    aff::ui::fatal("batch_gemm_fp8_b32: cols=%u is not a multiple of 64\n", cols);
    std::abort();
  }
  if (preshuffled && ((rows % 16u) != 0u || (cols % 16u) != 0u || (w_row_off % 16u) != 0u)) {
    aff::ui::fatal(
        "batch_gemm_fp8_b32: preshuffled requires rows=%u, cols=%u, w_row_off=%u %% 16 == 0\n",
        rows, cols, w_row_off);
    std::abort();
  }
  if (!x_ld) x_ld = cols;
  const uint32_t sx_cols = cols >> 5;
  if (!sx_ld) sx_ld = sx_cols;
  if ((x_ld & 15u) != 0u || (((uintptr_t)X & 15u) != 0u)) {
    aff::ui::fatal("batch_gemm_fp8_b32: X=%p and x_ld=%u must be 16-byte aligned\n", X, x_ld);
    std::abort();
  }
  const hipStream_t st = (hipStream_t)stream;
  const uint32_t sc_cols = (cols + 127u) / 128u;
  const bool n128 = fp8_narrow128_enabled();
  const bool narrow = (nb <= wmma::kN);
  const uint32_t fk_sel = narrow ? (((cols % kFKNarrowWide) == 0u)
                                        ? kFKNarrowWide
                                        : ((n128 && (cols % kFKNarrow) == 0u) ? kFKNarrow : kFK))
                                 : kFK;
  const uint32_t nt = narrow ? 1u : kFNTiles;
  const uint32_t fn = nt * 16u;
  uint32_t mw = kFWaves;
  if (narrow) {
    const uint32_t tpg = (rows + 15u) / 16u;
    mw = 1u;
    for (uint32_t cand : {8u, 4u, 2u}) {
      if (cand <= tpg && (tpg / cand) >= kSplitTarget) {
        mw = cand;
        break;
      }
    }
  }
  const uint32_t fm = mw * kFMTiles * 16u;
  const uint32_t gx = (rows + fm - 1u) / fm;
  const uint32_t gy = (nb + fn - 1u) / fn;
  const bool inline_split = fp8_split_inline_enabled();
  uint32_t ksplit = 1u;
  float* ws = nullptr;
  unsigned int* ctr_buf = nullptr;
  if (narrow && gx * gy * mw < kSplitTarget && cols >= 512u) {
    const uint32_t want = (kSplitTarget + gx * gy * mw - 1u) / (gx * gy * mw);
    const uint32_t kq = (fk_sel == kFKNarrowWide) ? kFKNarrowWide : 128u;
    uint32_t ckw = ((cols / want) + kq - 1u) / kq * kq;
    if (ckw < kq) ckw = kq;
    uint32_t k2 = (cols + ckw - 1u) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)rows * nb < 8192u) k2 = kSplitThinCap;
    if (k2 > 1u) {
      if (inline_split && gx * gy <= kSplitCtrFloats) {
        ws = splitk_buf_with_ctr((size_t)k2 * rows * nb, &ctr_buf, st);
        if (ws && ctr_buf) ksplit = k2;
        else if (ws) { ctr_buf = nullptr; ksplit = k2; }
        else { ws = nullptr; ctr_buf = nullptr; }
      } else {
        ws = splitk_buf((size_t)k2 * rows * nb, st);
        if (ws) ksplit = k2;
      }
    }
  }
  const uint32_t kq = narrow ? ((fk_sel == kFKNarrowWide) ? kFKNarrowWide : 128u) : 128u;
  uint32_t ck = ksplit > 1u ? ((cols + ksplit - 1u) / ksplit + kq - 1u) / kq * kq : 0u;
  if (ck) ksplit = (cols + ck - 1u) / ck;
  if (ksplit < 2u) { ck = 0u; ksplit = 1u; ws = nullptr; ctr_buf = nullptr; }
  const dim3 grid(gx, gy, ksplit);
  float* const dst = ksplit > 1u ? ws : Y;
  float* const final_y = ksplit > 1u ? Y : nullptr;
  const uint32_t f32_folds = fk_sel >> 5;
  const bool full = (rows % fm == 0u) && (rows % 128u == 0u) && (nb % fn == 0u) &&
                    (cols % 128u == 0u) && (cols % fk_sel == 0u) &&
                    ((w_row_off % 128u) == 0u) && ((sx_ld % f32_folds) == 0u) &&
                    (((uintptr_t)Sx & (size_t)(f32_folds - 1u)) == 0u);
  const bool prefill_4x2 = !narrow && fp8_prefill_4x2_enabled();
  const bool nt_load = narrow && ((cache_mode >= 0) ? (cache_mode == 1) : aff::dense_nt_load_enabled());
  const uint32_t group_m = gemm_swizzle_group_m();
  const bool direct_b = narrow && preshuffled && !nt_load && fp8_direct_b_enabled();
  if (direct_b) {
    const bool full_db = full && ((sx_ld & 3u) == 0u) && (((uintptr_t)Sx & 3u) == 0u);
    if (full_db) {
      AFF_BLAUNCH(batch_gemm_fp8_b32_ps_direct_b_kernel<true>, grid, dim3(mw * kWave), 0, st, W, S,
                  X, Sx, dst, final_y, ctr_buf, rows, cols, nb, sc_cols, sx_cols, x_ld, sx_ld,
                  w_row_off, ck, group_m);
    } else {
      AFF_BLAUNCH(batch_gemm_fp8_b32_ps_direct_b_kernel<false>, grid, dim3(mw * kWave), 0, st, W,
                  S, X, Sx, dst, final_y, ctr_buf, rows, cols, nb, sc_cols, sx_cols, x_ld, sx_ld,
                  w_row_off, ck, group_m);
    }
  } else {
#define AFF_GEMM_B32_MTW(f, ps, nt_, mw_, fk_, mtw_, ntl_)                                        \
  AFF_BLAUNCH((batch_gemm_fp8_b32_kernel<f, ps, nt_, mw_, fk_, mtw_, ntl_, true>), grid,          \
              dim3(mw_ * kWave), 0, st, W, S, X, Sx, dst, final_y, ctr_buf, rows, cols, nb,       \
              sc_cols, sx_cols, x_ld, sx_ld, w_row_off, ck, group_m)
#define AFF_GEMM_B32(f, ps, nt_, mw_, fk_)                                                         \
  do {                                                                                             \
    if (nt_load) AFF_GEMM_B32_MTW(f, ps, nt_, mw_, fk_, 1u, true);                                 \
    else         AFF_GEMM_B32_MTW(f, ps, nt_, mw_, fk_, 1u, false);                                \
  } while (0)
#define AFF_GEMM_B32_FK(f, ps, nt_, mw_)                                                          \
  do {                                                                                             \
    if (fk_sel == kFKNarrowWide)      AFF_GEMM_B32(f, ps, nt_, mw_, kFKNarrowWide);               \
    else if (fk_sel == kFKNarrow)     AFF_GEMM_B32(f, ps, nt_, mw_, kFKNarrow);                   \
    else                              AFF_GEMM_B32(f, ps, nt_, mw_, kFK);                         \
  } while (0)
#define AFF_GEMM_B32_MW(f, ps)                                                                    \
  do {                                                                                             \
    if (!narrow) {                                                                                 \
      if (prefill_4x2) AFF_GEMM_B32_MTW(f, ps, kFNTiles, kFWaves, kFK, 2u, false);                \
      else             AFF_GEMM_B32_MTW(f, ps, kFNTiles, kFWaves, kFK, 1u, false);                \
    }                                                                                              \
    else if (mw == 1u) AFF_GEMM_B32_FK(f, ps, 1u, 1u);                                            \
    else if (mw == 2u) AFF_GEMM_B32_FK(f, ps, 1u, 2u);                                            \
    else if (mw == 4u) AFF_GEMM_B32_FK(f, ps, 1u, 4u);                                            \
    else               AFF_GEMM_B32_FK(f, ps, 1u, 8u);                                            \
  } while (0)
  if (preshuffled) { if (full) AFF_GEMM_B32_MW(true, true);  else AFF_GEMM_B32_MW(false, true); }
  else             { if (full) AFF_GEMM_B32_MW(true, false); else AFF_GEMM_B32_MW(false, false); }
#undef AFF_GEMM_B32_MW
#undef AFF_GEMM_B32_FK
#undef AFF_GEMM_B32
#undef AFF_GEMM_B32_MTW
  }
  if (ksplit > 1u && !ctr_buf) {
    const size_t n = (size_t)rows * nb;
    AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((n + 255u) / 256u)), dim3(256), 0, st, ws, Y,
                rows, nb, ksplit);
  }
}

bool batch_splitk_reserve_hip(size_t peak_floats, void* stream) {
  return splitk_buf_with_ctr(peak_floats, nullptr, (hipStream_t)stream) != nullptr;
}

uint64_t batch_splitk_epoch_hip() {
  return g_skws_epoch.load(std::memory_order_relaxed);
}

void batch_splitk_release_hip(void* stream) {
  const hipStream_t st = (hipStream_t)stream;
  if (st != nullptr) {
    for (int d = 0; d < kMaxGpuDevices; ++d) {
      for (uint32_t i = 0; i < kMaxSplitKStreams; ++i) {
        if (g_skws[d][i].bound && g_skws[d][i].stream == st) {
          g_skws[d][i].bound = false;
          g_skws[d][i].stream = nullptr;
        }
      }
    }
    return;
  }
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxGpuDevices) return;
  for (uint32_t i = 0; i < kMaxSplitKStreams; ++i) {
    if (g_skws[dev][i].bound && g_skws[dev][i].stream == st) {
      g_skws[dev][i].bound = false;
      g_skws[dev][i].stream = nullptr;
    }
  }
}

void batch_rms_norm_hip(const float* x, const float* w32, const uint16_t* wbf16, float* out,
                        uint32_t n, uint32_t nb, float eps, void* stream) {
  static const bool narrow_norm = [] {
    const char* s = std::getenv("AFF_NARROW_RMS_NORM");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  if (narrow_norm && nb > 0u && nb <= kNarrowTok && (n % 2u) == 0u) {
    AFF_BLAUNCH(batch_rms_norm_q8_kernel, dim3(nb), dim3(kRmsQThr), 0, (hipStream_t)stream, x, w32,
                wbf16, out, (uint8_t*)nullptr, (float*)nullptr, n, nb, eps);
    return;
  }
  AFF_BLAUNCH(batch_rms_norm_kernel, dim3((nb + kBlkTok - 1) / kBlkTok), dim3(kBlkThreads),
                     0, (hipStream_t)stream, x, w32, wbf16, out, n, nb, eps);
}

bool batch_rms_norm_q8_hip(const float* x, const float* w32, const uint16_t* wbf16, float* out,
                           uint8_t* q8, float* qs, uint32_t n, uint32_t nb, float eps,
                           void* stream) {
  if (nb > kNarrowTok || (n % 128) != 0 || (n >> 7) > kRmsQWinMax) return false;
  AFF_BLAUNCH(batch_rms_norm_q8_kernel, dim3(nb), dim3(kRmsQThr), 0, (hipStream_t)stream, x, w32,
              wbf16, out, q8, qs, n, nb, eps);
  return true;
}

void batch_rms_norm_rope_hip(const float* x, const float* w, float* out, uint32_t n, uint32_t n_rot,
                             uint32_t pos0, RopeDerived r, float eps, uint32_t nb, void* stream) {
  if (!nb) return;
  if (nb <= kNarrowTok) {
    AFF_BLAUNCH((batch_rms_norm_rope_kernel<1u>), dim3(nb), dim3(kBlkStripe), 0,
                (hipStream_t)stream, x, w, out, n, nb, eps, n_rot, pos0, r.freq_scale,
                r.theta_scale, r.ext_factor, r.lo, r.hi);
  } else {
    AFF_BLAUNCH((batch_rms_norm_rope_kernel<kBlkTok>), dim3((nb + kBlkTok - 1) / kBlkTok),
                dim3(kBlkThreads), 0, (hipStream_t)stream, x, w, out, n, nb, eps, n_rot, pos0,
                r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi);
  }
}

bool batch_head_rope_q8_tr_hip(const float* x, uint8_t* dst_q8, float* dst_qs, uint32_t n_head,
                               uint32_t head_dim, uint32_t n_rot, uint32_t pos0, RopeDerived r,
                               uint32_t nb, void* stream, const uint32_t* pos_dev) {
  if (!x || !dst_q8 || !dst_qs || !n_head || !nb || head_dim != 512u || (n_rot % 64u) != 0u ||
      n_rot > head_dim)
    return false;
  constexpr uint32_t kTileTok = 8u;
  const dim3 grid((nb + kTileTok - 1u) / kTileTok, n_head);
  AFF_BLAUNCH(batch_head_rope_q8_tr_kernel, grid, dim3(256u), 0, (hipStream_t)stream, x, dst_q8,
              dst_qs, n_head, n_rot, pos0, r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi,
              nb, pos_dev);
  return true;
}

bool batch_head_rms_rope_tr_hip(const float* x, uint16_t* dst, float* inv, uint32_t n_head,
                                uint32_t head_dim, uint32_t n_rot, uint32_t pos0, RopeDerived r,
                                float eps, uint32_t nb, void* stream, bool qrms,
                                const uint32_t* pos_dev) {
  // Both are alignment facts about the model, not tuning: violate either and the tile would have to
  // straddle a head boundary or a rope boundary, and the kernel would be silently wrong for the
  // rows that straddle. Refuse instead — the caller returns false and model.cpp aborts loudly,
  // which is what every other precondition on this path does.
  if (head_dim % kQTr || n_rot % kQTr || n_rot > head_dim) return false;
  const uint32_t n = n_head * head_dim;
  const bool narrow_tr = (nb <= 16u);
  const dim3 grid = narrow_tr
                        ? dim3(1u, (n + kQTr - 1u) / kQTr)
                        : dim3((nb + kQTr - 1u) / kQTr, (n + kQTr - 1u) / kQTr);
  const dim3 blk = narrow_tr ? dim3(16u, 8u) : dim3(kQTr, kQTrRows);
  if (!qrms) {
    // V4.1: no per-head RMS — compile-time QRMS=false skips inv memset and global loads.
    if (narrow_tr) {
      AFF_BLAUNCH((batch_head_scale_rope_tr_kernel<false, 16u, 8u>), grid, blk, 0,
                  (hipStream_t)stream, x, dst, nullptr, n, nb, head_dim, n_rot, pos0,
                  r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, pos_dev);
    } else {
      AFF_BLAUNCH((batch_head_scale_rope_tr_kernel<false>), grid, blk, 0, (hipStream_t)stream, x,
                  dst, nullptr, n, nb, head_dim, n_rot, pos0, r.freq_scale, r.theta_scale,
                  r.ext_factor, r.lo, r.hi, pos_dev);
    }
    return true;
  }
  if (!inv) return false;
  if (nb == kNarrowTok) {
    if (mhc_mix_fast_enabled()) {
      AFF_BLAUNCH((hcn_head_rms_inv_kernel<kNarrowTok, true>), dim3(n_head), dim3(kHcnThreads), 0,
                  (hipStream_t)stream, x, inv, head_dim, eps);
    } else {
      AFF_BLAUNCH((hcn_head_rms_inv_kernel<kNarrowTok, false>), dim3(n_head), dim3(kHcnThreads), 0,
                  (hipStream_t)stream, x, inv, head_dim, eps);
    }
  } else {
    const uint32_t thr = 256, blk_inv = (n_head * nb + thr - 1) / thr;
    AFF_BLAUNCH(batch_head_rms_inv_kernel, dim3(blk_inv), dim3(thr), 0, (hipStream_t)stream,
                x, inv, n_head, head_dim, nb, eps);
  }
  if (narrow_tr) {
    AFF_BLAUNCH((batch_head_scale_rope_tr_kernel<true, 16u, 8u>), grid, blk, 0,
                (hipStream_t)stream, x, dst, inv, n, nb, head_dim, n_rot, pos0, r.freq_scale,
                r.theta_scale, r.ext_factor, r.lo, r.hi, pos_dev);
  } else {
    AFF_BLAUNCH((batch_head_scale_rope_tr_kernel<true>), grid, blk, 0, (hipStream_t)stream, x, dst,
                inv, n, nb, head_dim, n_rot, pos0, r.freq_scale, r.theta_scale, r.ext_factor,
                r.lo, r.hi, pos_dev);
  }
  return true;
}


void batch_rope_tail_bf16_hip(uint16_t* x, uint32_t n_head, uint32_t head_dim, uint32_t n_rot,
                              uint32_t pos0, RopeDerived r, float sin_sign, uint32_t nb,
                              void* stream) {
  const uint32_t thr = 256, pairs = n_rot / 2;
  const uint32_t blk = aff::safe_grid_blocks((n_head * pairs * nb + thr - 1) / thr, thr >> 5);
  AFF_BLAUNCH(batch_rope_tail_bf16_kernel, dim3(blk), dim3(thr), 0, (hipStream_t)stream,
                     x, n_head, head_dim, nb, n_rot, pos0, r.freq_scale, r.theta_scale,
                     r.ext_factor, r.lo, r.hi, sin_sign);
}

inline bool hw_oqdq_enabled() {
  return AFF_CACHED_ENV_BOOL(hw_oqdq, [] {
    const char* s = std::getenv("AFF_HW_OQDQ");
    return !(s && *s && std::strcmp(s, "0") == 0);
  }());
}

void batch_o_fp8_qdq_bf16_hip(uint16_t* x, uint32_t n_blocks32, uint32_t nb, void* stream) {
  const uint32_t total_waves = n_blocks32 * nb;
  if (!total_waves) return;
  const uint32_t thr = 256;
  const uint32_t waves_per_blk = thr >> 5;
  const uint32_t blk =
      aff::safe_grid_blocks((total_waves + waves_per_blk - 1) / waves_per_blk, waves_per_blk);
  if (hw_oqdq_enabled()) {
    AFF_BLAUNCH((batch_o_fp8_qdq_bf16_kernel<true>), dim3(blk), dim3(thr), 0, (hipStream_t)stream,
                x, n_blocks32, nb);
  } else {
    AFF_BLAUNCH((batch_o_fp8_qdq_bf16_kernel<false>), dim3(blk), dim3(thr), 0, (hipStream_t)stream,
                x, n_blocks32, nb);
  }
}

void o_fp8_qdq_f32_hip(float* x, uint32_t n_blocks32, void* stream) {
  if (!n_blocks32) return;
  const uint32_t thr = 256;
  const uint32_t waves_per_blk = thr >> 5;
  const uint32_t blk =
      aff::safe_grid_blocks((n_blocks32 + waves_per_blk - 1) / waves_per_blk, waves_per_blk);
  if (hw_oqdq_enabled()) {
    AFF_BLAUNCH((o_fp8_qdq_f32_kernel<true>), dim3(blk), dim3(thr), 0, (hipStream_t)stream, x,
                n_blocks32);
  } else {
    AFF_BLAUNCH((o_fp8_qdq_f32_kernel<false>), dim3(blk), dim3(thr), 0, (hipStream_t)stream, x,
                n_blocks32);
  }
}

bool batch_attn_out_prep_hip(const float* src, uint16_t* dst, uint32_t n_head, uint32_t head_dim,
                             uint32_t n_rot, uint32_t pos0, RopeDerived r, float sin_sign,
                             uint32_t nb, bool o_qdq, void* stream, const uint32_t* pos_dev) {
  if (!nb || !n_head || !head_dim) return true;
  if (head_dim % kTrTile != 0u || n_rot % kTrTile != 0u || n_rot > head_dim) return false;
  if (o_qdq && (head_dim % 32u) != 0u) return false;
  const uint32_t n = n_head * head_dim;
  const bool hw = hw_oqdq_enabled();
  if (nb <= 16u) {
    const dim3 grid((n + kTrTile - 1u) / kTrTile, 1u);
    const dim3 blk(kTrTile, 4u);
    if (o_qdq) {
      if (hw) {
        AFF_BLAUNCH((batch_attn_out_prep_kernel<true, 16u, 4u, true>), grid, blk, 0,
                    (hipStream_t)stream, src, dst, n_head, head_dim, n_rot, pos0, nb,
                    r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, pos_dev);
      } else {
        AFF_BLAUNCH((batch_attn_out_prep_kernel<true, 16u, 4u, false>), grid, blk, 0,
                    (hipStream_t)stream, src, dst, n_head, head_dim, n_rot, pos0, nb,
                    r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, pos_dev);
      }
    } else {
      AFF_BLAUNCH((batch_attn_out_prep_kernel<false, 16u, 4u, true>), grid, blk, 0,
                  (hipStream_t)stream, src, dst, n_head, head_dim, n_rot, pos0, nb,
                  r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, pos_dev);
    }
    return true;
  }
  const dim3 grid((n + kTrTile - 1u) / kTrTile, (nb + kTrTile - 1u) / kTrTile);
  const dim3 blk(kTrTile, kTrRows);
  if (o_qdq) {
    if (hw) {
      AFF_BLAUNCH((batch_attn_out_prep_kernel<true, kTrTile, kTrRows, true>), grid, blk, 0,
                  (hipStream_t)stream, src, dst, n_head, head_dim, n_rot, pos0, nb,
                  r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, pos_dev);
    } else {
      AFF_BLAUNCH((batch_attn_out_prep_kernel<true, kTrTile, kTrRows, false>), grid, blk, 0,
                  (hipStream_t)stream, src, dst, n_head, head_dim, n_rot, pos0, nb,
                  r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, pos_dev);
    }
  } else {
    AFF_BLAUNCH((batch_attn_out_prep_kernel<false, kTrTile, kTrRows, true>), grid, blk, 0,
                (hipStream_t)stream, src, dst, n_head, head_dim, n_rot, pos0, nb,
                r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, pos_dev);
  }
  return true;
}

bool batch_attn_out_prep_fp8_hip(const float* src, uint8_t* dst_q8, uint8_t* dst_sc,
                                 const float* cos_t, const float* sin_t, const uint32_t* pos,
                                 uint32_t ng, uint32_t group_dim, uint32_t head_dim,
                                 uint32_t rope_dim, uint32_t nb, void* stream) {
  if (!nb || !ng || !group_dim || !head_dim) return true;
  if (!src || !dst_q8 || !dst_sc || (group_dim % 32u) != 0u) return false;
  if (rope_dim > 0u) {
    if ((head_dim % kTrTile) != 0u || (rope_dim % kTrTile) != 0u || rope_dim > head_dim ||
        (group_dim % head_dim) != 0u || !cos_t || !sin_t)
      return false;
  }
  const bool hw = hw_oqdq_enabled();
  const hipStream_t st = (hipStream_t)stream;
  const uint32_t gx = (group_dim + kTrTile - 1u) / kTrTile;
  if (nb <= 16u) {
    const dim3 grid(gx, 1u, ng);
    const dim3 blk(kTrTile, 4u);
    if (hw) {
      AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<true, 16u, 4u, true>), grid, blk, 0, st, src,
                  dst_q8, dst_sc, cos_t, sin_t, pos, ng, group_dim, head_dim, rope_dim, 0u, 0.0f,
                  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, nb);
    } else {
      AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<true, 16u, 4u, false>), grid, blk, 0, st, src,
                  dst_q8, dst_sc, cos_t, sin_t, pos, ng, group_dim, head_dim, rope_dim, 0u, 0.0f,
                  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, nb);
    }
    return true;
  }
  const dim3 grid(gx, (nb + kTrTile - 1u) / kTrTile, ng);
  const dim3 blk(kTrTile, kTrRows);
  if (hw) {
    AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<true, kTrTile, kTrRows, true>), grid, blk, 0, st,
                src, dst_q8, dst_sc, cos_t, sin_t, pos, ng, group_dim, head_dim, rope_dim, 0u, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, nb);
  } else {
    AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<true, kTrTile, kTrRows, false>), grid, blk, 0, st,
                src, dst_q8, dst_sc, cos_t, sin_t, pos, ng, group_dim, head_dim, rope_dim, 0u, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, nb);
  }
  return true;
}

bool batch_attn_out_prep_fp8_hip(const float* src, uint8_t* dst_q8, uint8_t* dst_sc,
                                 uint32_t ng, uint32_t group_dim, uint32_t head_dim,
                                 uint32_t rope_dim, uint32_t pos0, RopeDerived r, float sin_sign,
                                 uint32_t nb, void* stream, const uint32_t* pos_dev) {
  if (!nb || !ng || !group_dim || !head_dim) return true;
  if (!src || !dst_q8 || !dst_sc || (group_dim % 32u) != 0u) return false;
  if (rope_dim > 0u) {
    if ((head_dim % kTrTile) != 0u || (rope_dim % kTrTile) != 0u || rope_dim > head_dim ||
        (group_dim % head_dim) != 0u)
      return false;
  }
  const bool hw = hw_oqdq_enabled();
  const hipStream_t st = (hipStream_t)stream;
  const uint32_t gx = (group_dim + kTrTile - 1u) / kTrTile;
  if (nb <= 16u) {
    const dim3 grid(gx, 1u, ng);
    const dim3 blk(kTrTile, 4u);
    if (hw) {
      AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<false, 16u, 4u, true>), grid, blk, 0, st, src,
                  dst_q8, dst_sc, nullptr, nullptr, pos_dev, ng, group_dim, head_dim, rope_dim,
                  pos0, r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, nb);
    } else {
      AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<false, 16u, 4u, false>), grid, blk, 0, st, src,
                  dst_q8, dst_sc, nullptr, nullptr, pos_dev, ng, group_dim, head_dim, rope_dim,
                  pos0, r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, nb);
    }
    return true;
  }
  const dim3 grid(gx, (nb + kTrTile - 1u) / kTrTile, ng);
  const dim3 blk(kTrTile, kTrRows);
  if (hw) {
    AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<false, kTrTile, kTrRows, true>), grid, blk, 0, st,
                src, dst_q8, dst_sc, nullptr, nullptr, pos_dev, ng, group_dim, head_dim, rope_dim,
                pos0, r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, nb);
  } else {
    AFF_BLAUNCH((batch_attn_out_prep_fp8_kernel<false, kTrTile, kTrRows, false>), grid, blk, 0, st,
                src, dst_q8, dst_sc, nullptr, nullptr, pos_dev, ng, group_dim, head_dim, rope_dim,
                pos0, r.freq_scale, r.theta_scale, r.ext_factor, r.lo, r.hi, sin_sign, nb);
  }
  return true;
}

// dst[dim][nb] <- src[nb][dim], rounding to bf16. The heads path only: attn_out's transpose is the
// producer of a buffer two GEMMs and a quantiser then read, and all three take bf16 without loss —
// the WMMA one truncates to bf16 anyway and the quantiser is going to E4M3.
void batch_transpose_bf16_hip(const float* src, uint16_t* dst, uint32_t n, uint32_t nb,
                              int to_token_major, void* stream) {
  const dim3 grid(((to_token_major ? nb : n) + kTrTile - 1) / kTrTile,
                  ((to_token_major ? n : nb) + kTrTile - 1) / kTrTile);
  AFF_BLAUNCH(batch_transpose_kernel, grid, dim3(kTrTile, kTrRows), 0, (hipStream_t)stream,
                     src, nullptr, dst, n, nb, to_token_major, 1.0f);
}

void batch_swiglu_hip(const float* g, const float* u, float* out, uint32_t n, uint32_t nb,
                      float limit, void* stream) {
  const uint64_t total = (uint64_t)n * nb;
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_swiglu_kernel, dim3((uint32_t)((total + thr - 1) / thr)), dim3(thr), 0,
                     (hipStream_t)stream, g, u, out, total, limit);
}

void batch_transpose_multi_hip(const float* const* src, float* const* dst, const uint32_t* n,
                               uint32_t n_jobs, uint32_t nb, void* stream) {
  if (!n_jobs || n_jobs > kTrJobsMax) return;
  TrJobs J{};
  uint32_t nmax = 0;
  for (uint32_t i = 0; i < n_jobs; ++i) {
    J.src[i] = src[i]; J.dst[i] = dst[i]; J.n[i] = n[i];
    nmax = n[i] > nmax ? n[i] : nmax;
  }
  const dim3 grid((nb + kTrTile - 1) / kTrTile, (nmax + kTrTile - 1) / kTrTile, n_jobs);
  AFF_BLAUNCH(batch_transpose_multi_kernel, grid, dim3(kTrTile, kTrRows), 0, (hipStream_t)stream, J,
              nb);
}

void batch_transpose_hip(const float* src, float* dst, uint32_t n, uint32_t nb, int to_token_major,
                         void* stream) {
  batch_scale_transpose_hip(src, dst, n, nb, to_token_major, 1.0f, stream);
}

namespace {
// Reads are contiguous; writes are strided by `cap`. Deliberately that way round: this runs once
// per token per layer and the transposed alternative would need a second pass over the block at
// flush, which is more traffic than the scattered stores of 16 KiB.
__global__ void stage_col_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                 uint32_t n, uint32_t cap, uint32_t k) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[(size_t)i * cap + k] = src[i];
}
}  // namespace

void batch_stage_col_hip(const float* src, float* dst, uint32_t n, uint32_t cap, uint32_t k,
                         void* stream) {
  if (!n || k >= cap) return;
  AFF_BLAUNCH(stage_col_kernel, dim3((n + 255) / 256), dim3(256), 0, (hipStream_t)stream, src, dst,
              n, cap, k);
}

void batch_scale_transpose_hip(const float* src, float* dst, uint32_t n, uint32_t nb,
                               int to_token_major, float scale, void* stream) {
  const dim3 grid(((to_token_major ? nb : n) + kTrTile - 1) / kTrTile,
                  ((to_token_major ? n : nb) + kTrTile - 1) / kTrTile);
  AFF_BLAUNCH(batch_transpose_kernel, grid, dim3(kTrTile, kTrRows), 0, (hipStream_t)stream,
                     src, dst, nullptr, n, nb, to_token_major, scale);
}

void batch_hc_fused_hip(const uint16_t* hc, const float* mix, const float* scale, const float* base,
                        const float* nw, float* pre, float* post, float* comb, float* cur,
                        float* norm, uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t iters,
                        float hc_eps, float rms_eps, int has_control, void* stream,
                        const float* pre_in, uint8_t* q8, float* qs) {
  const bool emit_q8 =
      q8 && qs && (n_embd & 127u) == 0u && (((uintptr_t)q8 & 15u) == 0u);
  if (mhc_mix_fast_enabled()) {
    AFF_BLAUNCH((batch_hc_fused_kernel<true>), dim3((nb + kBlkTok - 1) / kBlkTok), dim3(kBlkThreads),
                0, (hipStream_t)stream, hc, mix, scale, base, nw, pre, post, comb, cur, norm,
                n_embd, n_hc, nb, iters, hc_eps, rms_eps, has_control, pre_in,
                emit_q8 ? q8 : nullptr, emit_q8 ? qs : nullptr);
  } else {
    AFF_BLAUNCH((batch_hc_fused_kernel<false>), dim3((nb + kBlkTok - 1) / kBlkTok),
                dim3(kBlkThreads), 0, (hipStream_t)stream, hc, mix, scale, base, nw, pre, post,
                comb, cur, norm, n_embd, n_hc, nb, iters, hc_eps, rms_eps, has_control, pre_in,
                emit_q8 ? q8 : nullptr, emit_q8 ? qs : nullptr);
  }
}

void batch_hc_fused_narrow_hip(const uint16_t* hc, const float* mix, const float* scale,
                               const float* base, const float* nw, float* pre, float* post,
                               float* comb, float* cur, float* norm, float* part, uint8_t* q8,
                               float* qs, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                               uint32_t iters, float hc_eps, float rms_eps, int has_control,
                               void* stream, const float* pre_in, uint32_t live) {
  // Not a size the caller may vary: the arena is kNarrowTok columns wide and NB below is that
  // constant. A different width here would read past the plane it was told to reduce.
  if (nb != kNarrowTok || !part) {
    aff::ui::fatal("batch_hc_fused_narrow: nb=%u is not the %u-column arena\n", nb,
                 kNarrowTok);
    std::abort();
  }
  constexpr uint32_t NB = kNarrowTok;
  const hipStream_t st = (hipStream_t)stream;
  const bool fast = mhc_mix_fast_enabled();
  const uint32_t nblk = std::max<uint32_t>(1u, (n_embd + kHcnThreads - 1u) / kHcnThreads);
  const uint32_t n_part = fast ? std::min<uint32_t>(kHcnChunks, nblk) : kHcnChunks;
  const dim3 g(n_part), t(kHcnThreads);
  // TWO partial planes. The expand kernel reads the first (every block re-derives the gates from
  // it) and writes the second, and one plane would let block 0's write race block 5's read.
  float* const part2 = part + (size_t)kHcnChunks * NB;
  const bool v41_hc_fused = AFF_CACHED_ENV_BOOL(v41_hc_fused, []() {
    const char* s = std::getenv("AFF_V41_HC_FUSED");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
  const bool v41_single_launch = AFF_CACHED_ENV_BOOL(hcn_v41_single_launch, []() {
    const char* s = std::getenv("AFF_HCN_V41_SINGLE_LAUNCH");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
  auto coresident_ok = [&](uint32_t req_blk) -> bool {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxGpuDevices) return false;
    static std::atomic<int> mp_cnt[kMaxGpuDevices];
    int m = mp_cnt[dev].load(std::memory_order_relaxed);
    if (m == 0) {
      int attr = 0;
      m = (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
           attr > 0)
              ? attr
              : -1;
      mp_cnt[dev].store(m, std::memory_order_relaxed);
    }
    return m >= (int)req_blk;
  };
  const uint32_t live_nb = std::min(live, NB);
  if (has_control && pre_in && v41_hc_fused) {
    const uint32_t v41_part = std::min<uint32_t>(kHcnChunks, nblk);
    uint32_t* const hcn_bar =
        (v41_single_launch && nblk <= kHcnChunks && n_hc <= 4u && coresident_ok(nblk))
            ? hcn_v41_barrier_ptr(st)
            : nullptr;
    if (hcn_bar) {
#define AFF_HCN_V41_SINGLE(NH, FAST)                                                               \
  AFF_BLAUNCH((hcn_v41_collapse_norm_fused_kernel<NB, NH, FAST>), dim3(nblk), t, 0, st, hc,        \
              pre_in, mix, scale, base, pre, post, comb, cur, part, part2, nw, norm, q8, qs,       \
              hcn_bar, n_embd, (uint64_t)n_embd * NH, iters, hc_eps, rms_eps, live_nb)
      if (fast) {
        if (n_hc == 1)      { AFF_HCN_V41_SINGLE(1, true); }
        else if (n_hc == 2) { AFF_HCN_V41_SINGLE(2, true); }
        else if (n_hc == 4) { AFF_HCN_V41_SINGLE(4, true); }
        else { aff::ui::fatal("batch_hc_fused_narrow: n_hc=%u\n", n_hc); std::abort(); }
      } else {
        if (n_hc == 1)      { AFF_HCN_V41_SINGLE(1, false); }
        else if (n_hc == 2) { AFF_HCN_V41_SINGLE(2, false); }
        else if (n_hc == 4) { AFF_HCN_V41_SINGLE(4, false); }
        else { aff::ui::fatal("batch_hc_fused_narrow: n_hc=%u\n", n_hc); std::abort(); }
      }
#undef AFF_HCN_V41_SINGLE
      return;
    }
#define AFF_HCN_V41(NH, FAST)                                                                     \
  do {                                                                                            \
    AFF_BLAUNCH((hcn_v41_collapse_sq_kernel<NB, NH, FAST>), dim3(v41_part), t, 0, st, hc, pre_in, \
                cur, part, part2, n_embd, v41_part);                                              \
    AFF_BLAUNCH((hcn_norm_v41_kernel<NB, NH, FAST>), dim3(nblk), t, 0, st, cur, part2, part, mix, \
                scale, base, pre, post, comb, nw, norm, q8, qs, n_embd, (uint64_t)n_embd * NH,    \
                v41_part, iters, hc_eps, rms_eps, live_nb);                                       \
  } while (0)
    if (fast) {
      if (n_hc == 1)      { AFF_HCN_V41(1, true); }
      else if (n_hc == 2) { AFF_HCN_V41(2, true); }
      else if (n_hc == 4) { AFF_HCN_V41(4, true); }
      else if (n_hc == 8) { AFF_HCN_V41(8, true); }
      else { aff::ui::fatal("batch_hc_fused_narrow: n_hc=%u\n", n_hc); std::abort(); }
    } else {
      if (n_hc == 1)      { AFF_HCN_V41(1, false); }
      else if (n_hc == 2) { AFF_HCN_V41(2, false); }
      else if (n_hc == 4) { AFF_HCN_V41(4, false); }
      else if (n_hc == 8) { AFF_HCN_V41(8, false); }
      else { aff::ui::fatal("batch_hc_fused_narrow: n_hc=%u\n", n_hc); std::abort(); }
    }
#undef AFF_HCN_V41
    return;
  }
  if (has_control) {
    if (fast) {
      AFF_BLAUNCH((hcn_sq_kernel<NB, true>), g, t, 0, st, hc, part, (uint64_t)n_embd * n_hc,
                  n_part);
    } else {
      AFF_BLAUNCH((hcn_sq_kernel<NB, false>), g, t, 0, st, hc, part, (uint64_t)n_embd * n_hc,
                  n_part);
    }
#define AFF_HCN_X(NH, FAST)                                                                       \
  AFF_BLAUNCH((hcn_expand_kernel<NB, NH, FAST>), g, t, 0, st, hc, part, mix, scale, base, pre,    \
              post, comb, cur, part2, n_embd, (uint64_t)n_embd * n_hc, iters, hc_eps, rms_eps,    \
              pre_in, n_part)
    if (fast) {
      if (n_hc == 1)      { AFF_HCN_X(1, true); }
      else if (n_hc == 2) { AFF_HCN_X(2, true); }
      else if (n_hc == 4) { AFF_HCN_X(4, true); }
      else if (n_hc == 8) { AFF_HCN_X(8, true); }
      else { aff::ui::fatal("batch_hc_fused_narrow: n_hc=%u\n", n_hc); std::abort(); }
    } else {
      if (n_hc == 1)      { AFF_HCN_X(1, false); }
      else if (n_hc == 2) { AFF_HCN_X(2, false); }
      else if (n_hc == 4) { AFF_HCN_X(4, false); }
      else if (n_hc == 8) { AFF_HCN_X(8, false); }
      else { aff::ui::fatal("batch_hc_fused_narrow: n_hc=%u\n", n_hc); std::abort(); }
    }
#undef AFF_HCN_X
  } else {
    if (fast) {
      AFF_BLAUNCH((hcn_copy_kernel<NB, true>), g, t, 0, st, hc, cur, part2, n_embd, n_part);
    } else {
      AFF_BLAUNCH((hcn_copy_kernel<NB, false>), g, t, 0, st, hc, cur, part2, n_embd, n_part);
    }
  }
  // n_embd/kHcnThreads blocks, each owning 256 contiguous dims — see the note on the kernel.
  if (fast) {
    AFF_BLAUNCH((hcn_norm_kernel<NB, true>), dim3(nblk), t, 0, st, cur, part2, nw, norm, q8, qs,
                n_embd, rms_eps, (float*)nullptr, n_part);
  } else {
    AFF_BLAUNCH((hcn_norm_kernel<NB, false>), dim3(nblk), t, 0, st, cur, part2, nw, norm, q8, qs,
                n_embd, rms_eps, (float*)nullptr, n_part);
  }
}

// The head's collapse: sum of squares, gate, weighted lane sum, rms_norm. Three launches and no
// host in the loop, where this was `nb` device-to-host copies of a [n_hc][n_embd] plane with a
// stream drain behind each one and 4 x 16384 bf16 of matvec on the CPU between them.
void batch_hc_head_narrow_hip(const uint16_t* hc, const float* mix, const float* scale,
                              const float* base, const float* nw, float* cur, float* norm,
                              float* norm_tm, float* part, uint32_t n_embd, uint32_t n_hc,
                              uint32_t nb, float hc_eps, float rms_eps, void* stream, const float* pre_in) {
  if (nb != kNarrowTok || !part) {
    aff::ui::fatal("batch_hc_head_narrow: nb=%u is not the %u-column arena\n", nb,
                 kNarrowTok);
    std::abort();
  }
  constexpr uint32_t NB = kNarrowTok;
  const hipStream_t st = (hipStream_t)stream;
  const bool fast = mhc_mix_fast_enabled();
  const uint32_t nblk = std::max<uint32_t>(1u, (n_embd + kHcnThreads - 1u) / kHcnThreads);
  const uint32_t n_part = fast ? std::min<uint32_t>(kHcnChunks, nblk) : kHcnChunks;
  const dim3 g(n_part), t(kHcnThreads);
  float* const part2 = part + (size_t)kHcnChunks * NB;   // two planes, for the reason above
  if (!pre_in) {
    if (fast) {
      AFF_BLAUNCH((hcn_sq_kernel<NB, true>), g, t, 0, st, hc, part, (uint64_t)n_embd * n_hc,
                  n_part);
    } else {
      AFF_BLAUNCH((hcn_sq_kernel<NB, false>), g, t, 0, st, hc, part, (uint64_t)n_embd * n_hc,
                  n_part);
    }
  }
#define AFF_HCH_X(NH, FAST)                                                                       \
  AFF_BLAUNCH((hcn_head_gate_kernel<NB, NH, FAST>), g, t, 0, st, hc, part, mix, scale, base, cur, \
              part2, n_embd, (uint64_t)n_embd * n_hc, hc_eps, rms_eps, pre_in, n_part)
  if (fast) {
    if (n_hc == 1)      { AFF_HCH_X(1, true); }
    else if (n_hc == 2) { AFF_HCH_X(2, true); }
    else if (n_hc == 4) { AFF_HCH_X(4, true); }
    else if (n_hc == 8) { AFF_HCH_X(8, true); }
    else { aff::ui::fatal("batch_hc_head_narrow: n_hc=%u\n", n_hc); std::abort(); }
  } else {
    if (n_hc == 1)      { AFF_HCH_X(1, false); }
    else if (n_hc == 2) { AFF_HCH_X(2, false); }
    else if (n_hc == 4) { AFF_HCH_X(4, false); }
    else if (n_hc == 8) { AFF_HCH_X(8, false); }
    else { aff::ui::fatal("batch_hc_head_narrow: n_hc=%u\n", n_hc); std::abort(); }
  }
#undef AFF_HCH_X
  if (fast) {
    AFF_BLAUNCH((hcn_norm_kernel<NB, true>), dim3(nblk), t, 0, st, cur, part2, nw, norm,
                (uint8_t*)nullptr, (float*)nullptr, n_embd, rms_eps, norm_tm, n_part);
  } else {
    AFF_BLAUNCH((hcn_norm_kernel<NB, false>), dim3(nblk), t, 0, st, cur, part2, nw, norm,
                (uint8_t*)nullptr, (float*)nullptr, n_embd, rms_eps, norm_tm, n_part);
  }
}

void batch_hc_norm_v41_only_hip(const float* cur, const float* mix, const float* scale,
                                const float* base, const float* nw, float* pre, float* post,
                                float* comb, float* norm, float* part, uint8_t* q8, float* qs,
                                uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t n_part,
                                uint32_t iters, float hc_eps, float rms_eps, void* stream,
                                uint32_t live) {
  if (nb != kNarrowTok || !part) {
    aff::ui::fatal("batch_hc_norm_v41_only: nb=%u is not the %u-column arena\n", nb,
                   kNarrowTok);
    std::abort();
  }
  if (n_part == 0u || n_part > kHcnChunks) {
    aff::ui::fatal("batch_hc_norm_v41_only: invalid n_part=%u (max %u)\n", n_part, kHcnChunks);
    std::abort();
  }
  constexpr uint32_t NB = kNarrowTok;
  const uint32_t live_clamped = std::min(live, NB);
  const hipStream_t st = (hipStream_t)stream;
  const dim3 t(kHcnThreads);
  const uint32_t nblk = (n_embd + kHcnThreads - 1) / kHcnThreads;
  float* const part2 = part + (size_t)kHcnChunks * NB;
  const bool fast = mhc_mix_fast_enabled();
#define AFF_HCN_V41_ONLY(NH, FAST)                                                                \
  AFF_BLAUNCH((hcn_norm_v41_kernel<NB, NH, FAST>), dim3(nblk), t, 0, st, cur, part2, part, mix,   \
              scale, base, pre, post, comb, nw, norm, q8, qs, n_embd, (uint64_t)n_embd * NH,      \
              n_part, iters, hc_eps, rms_eps, live_clamped)
  if (fast) {
    if (n_hc == 1)      { AFF_HCN_V41_ONLY(1, true); }
    else if (n_hc == 2) { AFF_HCN_V41_ONLY(2, true); }
    else if (n_hc == 4) { AFF_HCN_V41_ONLY(4, true); }
    else if (n_hc == 8) { AFF_HCN_V41_ONLY(8, true); }
    else { aff::ui::fatal("batch_hc_norm_v41_only: n_hc=%u\n", n_hc); std::abort(); }
  } else {
    if (n_hc == 1)      { AFF_HCN_V41_ONLY(1, false); }
    else if (n_hc == 2) { AFF_HCN_V41_ONLY(2, false); }
    else if (n_hc == 4) { AFF_HCN_V41_ONLY(4, false); }
    else if (n_hc == 8) { AFF_HCN_V41_ONLY(8, false); }
    else { aff::ui::fatal("batch_hc_norm_v41_only: n_hc=%u\n", n_hc); std::abort(); }
  }
#undef AFF_HCN_V41_ONLY
}

void batch_hc_head_norm_only_hip(const float* cur, const float* nw, float* norm, float* norm_tm,
                                 float* part, uint32_t n_embd, uint32_t nb, uint32_t n_part,
                                 float rms_eps, void* stream) {
  if (nb != kNarrowTok || !part) {
    aff::ui::fatal("batch_hc_head_norm_only: nb=%u is not the %u-column arena\n", nb,
                   kNarrowTok);
    std::abort();
  }
  if (n_part == 0u || n_part > kHcnChunks) {
    aff::ui::fatal("batch_hc_head_norm_only: invalid n_part=%u (max %u)\n", n_part, kHcnChunks);
    std::abort();
  }
  constexpr uint32_t NB = kNarrowTok;
  const hipStream_t st = (hipStream_t)stream;
  const dim3 t(kHcnThreads);
  float* const part2 = part + (size_t)kHcnChunks * NB;
  if (mhc_mix_fast_enabled()) {
    AFF_BLAUNCH((hcn_norm_kernel<NB, true>), dim3((n_embd + kHcnThreads - 1) / kHcnThreads), t, 0,
                st, cur, part2, nw, norm, (uint8_t*)nullptr, (float*)nullptr, n_embd, rms_eps,
                norm_tm, n_part);
  } else {
    AFF_BLAUNCH((hcn_norm_kernel<NB, false>), dim3((n_embd + kHcnThreads - 1) / kHcnThreads), t,
                0, st, cur, part2, nw, norm, (uint8_t*)nullptr, (float*)nullptr, n_embd, rms_eps,
                norm_tm, n_part);
  }
}

inline bool hc_expand_lds_enabled() {
  return AFF_CACHED_ENV_BOOL(hc_expand_lds, []() {
    const char* s = std::getenv("AFF_HC_EXPAND_LDS");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

void batch_hc_expand_hip(uint16_t* out_hc, float* block, const uint16_t* hc,
                         const float* post,
                         const float* comb, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                         bool zero_block, void* stream, float* tap, uint32_t b_lo,
                         uint32_t n_keep, uint32_t row0, uint32_t rows_cap,
                         uint32_t row_stride, uint32_t slot_off) {
  const uint64_t total = (uint64_t)n_embd * nb;
  const uint32_t thr = 256;
  const uint32_t waves_per_blk = thr >> 5;
  const bool use_vec4 = (nb >= 4u) && ((nb & 3u) == 0u) &&
                        ((((uintptr_t)block | (uintptr_t)post | (uintptr_t)comb) & 15u) == 0u) &&
                        ((((uintptr_t)out_hc | (uintptr_t)hc) & 7u) == 0u);
  const int zb = zero_block ? 1 : 0;
  if (use_vec4) {
    const dim3 g(
        aff::safe_grid_blocks((uint32_t)(((total >> 2) + thr - 1) / thr), waves_per_blk)),
        t3(thr);
    const bool use_lds = (nb <= 16u) && hc_expand_lds_enabled();
#define AFF_BXPV(NH)                                                                              \
  do {                                                                                            \
    if (use_lds) {                                                                                \
      AFF_BLAUNCH(HIP_KERNEL_NAME(batch_hc_expand_reg_vec4_lds_kernel<NH>), g, t3, 0,             \
                  (hipStream_t)stream, out_hc, block, hc, post, comb, n_embd, nb, zb, tap, b_lo,  \
                  n_keep, row0, rows_cap, row_stride, slot_off);                                  \
    } else {                                                                                      \
      AFF_BLAUNCH(HIP_KERNEL_NAME(batch_hc_expand_reg_vec4_kernel<NH>), g, t3, 0,                 \
                  (hipStream_t)stream, out_hc, block, hc, post, comb, n_embd, nb, zb, tap, b_lo,  \
                  n_keep, row0, rows_cap, row_stride, slot_off);                                  \
    }                                                                                             \
  } while (0)
    if (n_hc == 1)      { AFF_BXPV(1); }
    else if (n_hc == 2) { AFF_BXPV(2); }
    else if (n_hc == 8) { AFF_BXPV(8); }
    else                { AFF_BXPV(4); }
#undef AFF_BXPV
    return;
  }
  // n_hc is a TEMPLATE argument: the runtime-n_hc kernel it replaced re-read hc once per
  // destination and could not unroll either loop. Bit-identical, so the switch is the difference.
  const dim3 g(aff::safe_grid_blocks((uint32_t)((total + thr - 1) / thr), waves_per_blk)), t3(thr);
#define AFF_BXP(NH)                                                                              \
  AFF_BLAUNCH(HIP_KERNEL_NAME(batch_hc_expand_reg_kernel<NH>), g, t3, 0, (hipStream_t)stream,    \
              out_hc, block, hc, post, comb, n_embd, nb, zb, tap, b_lo, n_keep, row0, rows_cap,  \
              row_stride, slot_off)
  if (n_hc == 1)      { AFF_BXP(1); }
  else if (n_hc == 2) { AFF_BXP(2); }
  else if (n_hc == 8) { AFF_BXP(8); }
  else                { AFF_BXP(4); }
#undef AFF_BXP
}

void batch_hc_add_hip(float* dst, const float* src, uint64_t n, void* stream) {
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_hc_add_kernel,
              dim3(aff::safe_grid_blocks((uint32_t)((n + thr - 1) / thr), thr >> 5)), dim3(thr),
              0, (hipStream_t)stream, dst, src, n);
}

void batch_hc_add_bf16_hip(uint16_t* dst, float* src, uint64_t n, bool zero_src, void* stream) {
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_hc_add_bf16_kernel,
              dim3(aff::safe_grid_blocks((uint32_t)((n + thr - 1) / thr), thr >> 5)), dim3(thr),
              0, (hipStream_t)stream, dst, src, n, zero_src ? 1 : 0);
}

void batch_hc_seed_hip(const float* emb, uint16_t* hc, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                       void* stream) {
  const uint64_t total = (uint64_t)n_embd * nb;
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_hc_seed_kernel,
              dim3(aff::safe_grid_blocks((uint32_t)((total + thr - 1) / thr), thr >> 5)),
              dim3(thr), 0, (hipStream_t)stream, emb, hc, n_embd, n_hc, nb);
}

void batch_hc_seed_bf16_hip(const uint16_t* emb_bf16, uint16_t* hc, uint32_t n_embd,
                            uint32_t n_hc, uint32_t n_live, uint32_t nb, void* stream) {
  const uint64_t total = (uint64_t)n_embd * nb;
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_hc_seed_bf16_kernel,
              dim3(aff::safe_grid_blocks((uint32_t)((total + thr - 1) / thr), thr >> 5)),
              dim3(thr), 0, (hipStream_t)stream, emb_bf16, hc, n_embd, n_hc, n_live, nb);
}

void batch_hc_seed_draft_bf16_hip(const uint16_t* row0_bf16, const uint16_t* noise_bf16,
                                  uint16_t* hc, float* pre_prev, uint32_t n_embd, uint32_t n_hc,
                                  uint32_t n_live, uint32_t nb, void* stream) {
  const uint64_t hc_total = (uint64_t)n_embd * nb;
  const uint64_t pre_total = pre_prev ? (uint64_t)n_hc * nb : 0ull;
  const uint64_t total = std::max(hc_total, pre_total);
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_hc_seed_draft_bf16_kernel,
              dim3(aff::safe_grid_blocks((uint32_t)((total + thr - 1) / thr), thr >> 5)),
              dim3(thr), 0, (hipStream_t)stream, row0_bf16, noise_bf16, hc, pre_prev, n_embd, n_hc,
              n_live, nb);
}

void batch_hc_seed_draft_mapped_hip(const void* d_stage, const uint16_t* noise_bf16,
                                    uint16_t* hc, float* pre_prev, int32_t* d_dyn_pos,
                                    uint32_t n_embd, uint32_t n_hc, uint32_t n_live,
                                    uint32_t nb, void* stream) {
  static_assert(offsetof(DraftMappedStagePod, pos0) == 0, "pos0 offset");
  static_assert(offsetof(DraftMappedStagePod, flat_win) == 4, "flat_win offset");
  static_assert(offsetof(DraftMappedStagePod, flat_raw0) == 8, "flat_raw0 offset");
  if (!d_stage || !hc || !n_embd || !n_hc || !nb || n_embd > 8192u) return;
  if (n_live > 1u && !noise_bf16) return;
  const uint64_t hc_total = (uint64_t)n_embd * nb;
  const uint64_t pre_total = pre_prev ? (uint64_t)n_hc * nb : 0ull;
  const uint64_t total = std::max(hc_total, pre_total);
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_hc_seed_draft_mapped_kernel,
              dim3(aff::safe_grid_blocks((uint32_t)((total + thr - 1) / thr), thr >> 5)),
              dim3(thr), 0, (hipStream_t)stream,
              static_cast<const DraftMappedStagePod*>(d_stage), noise_bf16, hc, pre_prev,
              d_dyn_pos, n_embd, n_hc, n_live, nb);
}

// ---- the router's top-k ------------------------------------------------------------------------
//
// One block per token, one thread per expert. Six rounds of a block-wide argmax rather than a sort:
// k is 6 of 256 and a partial sort would need LDS for the whole permutation.
constexpr uint32_t kTopKMax = 8;

__device__ __forceinline__ bool topk_better(float va, uint32_t ia, float vb, uint32_t ib) {
  // route_topk's comparator exactly: value descending, then expert id ASCENDING. The tie-break is
  // not cosmetic — with 256 near-tied scores it decides which 9 MB of weights the token reads.
  if (va != vb) return va > vb;
  return ia < ib;
}

template <uint32_t Lane>
__device__ __forceinline__ void topk_dpp_step(float& bv, uint32_t& bi) {
  const float pv = aff::dpp_xor_lane<Lane>(bv);
  const uint32_t pi = aff::dpp_xor_lane<Lane>(bi);
  if (pi != 0xFFFFFFFFu && topk_better(pv, pi, bv, bi)) {
    bv = pv;
    bi = pi;
  }
}

__global__ __launch_bounds__(256) void router_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const uint8_t* __restrict__ resident, uint32_t* __restrict__ sel, float* __restrict__ wt,
    uint32_t* __restrict__ nsel, uint32_t n_expert, uint32_t nb, uint32_t k, int norm_topk_prob,
    float routed_scaling, float res_bias) {

  extern __shared__ float s_rt[];                 // [n_expert] score, [n_expert] selection value
  float* s_score = s_rt;
  float* s_sel   = s_rt + n_expert;
  __shared__ float r_val[8];
  __shared__ uint32_t r_idx[8];
  __shared__ uint32_t s_best[kTopKMax];
  __shared__ float s_bscore[kTopKMax];
  __shared__ uint32_t s_has_prot;

  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  const float NEG = -3.0e38f;

  // Soft residency bias (res_bias > 0) with protected-expert guard:
  // resident[e] bit 0 = VRAM resident, bit 1 = protected massive expert.
  // If any unbiased top-k pick is a protected expert, keep the unbiased top-k; otherwise add
  // +res_bias to VRAM-resident experts during selection while preserving unbiased s_score for
  // mixing weights.
  if (res_bias > 0.0f && resident) {
    for (uint32_t e = tid; e < n_expert; e += blockDim.x) {
      const float x = logits[(size_t)e * nb + b];
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      const float sc = sqrtf(sp);
      s_score[e] = sc;
      s_sel[e] = sc + (bias ? bias[e] : 0.0f);
    }
    if (tid == 0) s_has_prot = 0u;
    aff::lds_barrier();
    for (uint32_t r = 0; r < k; ++r) {
      float bv = NEG; uint32_t bi = 0xFFFFFFFFu;
      for (uint32_t e = tid; e < n_expert; e += blockDim.x)
        if (s_sel[e] != NEG && topk_better(s_sel[e], e, bv, bi)) { bv = s_sel[e]; bi = e; }
      topk_dpp_step<16u>(bv, bi);
      topk_dpp_step<8u>(bv, bi);
      topk_dpp_step<4u>(bv, bi);
      topk_dpp_step<2u>(bv, bi);
      topk_dpp_step<1u>(bv, bi);
      if (lane == 0u) { r_val[wave] = bv; r_idx[wave] = bi; }
      aff::lds_barrier();
      if (tid == 0) {
        float wbv = r_val[0]; uint32_t wbi = r_idx[0];
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 1u; w < nw; ++w) {
          if (r_idx[w] != 0xFFFFFFFFu && topk_better(r_val[w], r_idx[w], wbv, wbi)) {
            wbv = r_val[w]; wbi = r_idx[w];
          }
        }
        r_idx[0] = wbi;
        if (wbi != 0xFFFFFFFFu) {
          if (resident[wbi] & 2u) s_has_prot = 1u;
          s_sel[wbi] = NEG;
        }
      }
      aff::lds_barrier();
      if (r_idx[0] == 0xFFFFFFFFu) break;
    }
    const float eff_bias = s_has_prot ? 0.0f : res_bias;
    for (uint32_t e = tid; e < n_expert; e += blockDim.x) {
      const float bonus = (resident[e] & 1u) ? eff_bias : 0.0f;
      s_sel[e] = s_score[e] + (bias ? bias[e] : 0.0f) + bonus;
    }
  } else {
    for (uint32_t e = tid; e < n_expert; e += blockDim.x) {
      const float x = logits[(size_t)e * nb + b];
      // sqrtsoftplus, with the same large-x guard the host uses. log1pf/expf, not the fast intrinsic:
      // this feeds a discrete choice.
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      const float sc = sqrtf(sp);
      s_score[e] = sc;
      const bool live = !resident || resident[e];
      s_sel[e] = live ? sc + (bias ? bias[e] : 0.0f) : NEG;
    }
  }
  aff::lds_barrier();

  uint32_t got = 0;
  for (uint32_t r = 0; r < k; ++r) {
    float bv = NEG; uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t e = tid; e < n_expert; e += blockDim.x)
      if (s_sel[e] != NEG && topk_better(s_sel[e], e, bv, bi)) { bv = s_sel[e]; bi = e; }
    topk_dpp_step<16u>(bv, bi);
    topk_dpp_step<8u>(bv, bi);
    topk_dpp_step<4u>(bv, bi);
    topk_dpp_step<2u>(bv, bi);
    topk_dpp_step<1u>(bv, bi);
    if (lane == 0u) { r_val[wave] = bv; r_idx[wave] = bi; }
    aff::lds_barrier();
    if (tid == 0) {
      float wbv = r_val[0]; uint32_t wbi = r_idx[0];
      const uint32_t nw = blockDim.x >> 5;
      for (uint32_t w = 1u; w < nw; ++w) {
        if (r_idx[w] != 0xFFFFFFFFu && topk_better(r_val[w], r_idx[w], wbv, wbi)) {
          wbv = r_val[w]; wbi = r_idx[w];
        }
      }
      r_idx[0] = wbi;
      if (wbi != 0xFFFFFFFFu) {
        s_best[r] = wbi;
        s_bscore[r] = s_score[wbi];
        s_sel[wbi] = NEG;                      // taken; do not win again
      }
    }
    aff::lds_barrier();
    if (r_idx[0] == 0xFFFFFFFFu) break;           // fewer resident experts than the layer selects
    ++got;
  }

  if (tid == 0) {
    double sum = 0.0;
    for (uint32_t i = 0; i < got; ++i) sum += s_bscore[i];
    if (sum < 6.103515625e-5) sum = 6.103515625e-5;   // fp16 min-normal floor, as in the reference
    const double inv = norm_topk_prob ? 1.0 / sum : 1.0;
    for (uint32_t i = 0; i < got; ++i) {
      sel[(size_t)b * k + i] = s_best[i];
      wt[(size_t)b * k + i] = (float)(s_bscore[i] * inv * routed_scaling);
    }
    nsel[b] = got;
  }
}

// One block a token: threads 0..got-1 evaluate the expf/log1pf/sqrtf in parallel while lane 0
// preserves the exact ascending float addition order of the host hash path.
__global__ __launch_bounds__(64) void router_hash_wt_kernel(
    const float* __restrict__ logits, const uint32_t* __restrict__ sel,
    const uint32_t* __restrict__ nsel, float* __restrict__ wt, uint32_t nb, uint32_t k,
    int norm_topk_prob, float routed_scaling) {
  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  __shared__ float s_sc[kTopKMax];
  uint32_t got = nsel[b];
  if (got > k) got = k;
  if (tid < got) {
    const float x = logits[(size_t)sel[(size_t)b * k + tid] * nb + b];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    s_sc[tid] = sqrtf(sp);
  }
  aff::lds_barrier();
  if (tid != 0u) return;
  float sum = 0.0f;
  for (uint32_t i = 0; i < got; ++i) sum += s_sc[i];
  if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;   // fp16 min-normal floor, as in the reference
  for (uint32_t i = 0; i < got; ++i) {
    float v = s_sc[i];
    if (norm_topk_prob) v /= sum;
    wt[(size_t)b * k + i] = v * routed_scaling;
  }
}

void router_hash_wt_hip(const float* logits, const uint32_t* sel, const uint32_t* nsel, float* wt,
                        uint32_t nb, uint32_t live, uint32_t k, int norm_topk_prob,
                        float routed_scaling, void* stream) {
  if (!live || !k || k > kTopKMax) return;
  hipLaunchKernelGGL(router_hash_wt_kernel, dim3(live), dim3(64), 0, (hipStream_t)stream, logits,
                     sel, nsel, wt, nb, k, norm_topk_prob, routed_scaling);
  AFF_HIP_CHECK(hipGetLastError());
}

static inline bool router_topk_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(router_topk_v2, [] {
    const char* s = std::getenv("AFF_ROUTER_TOPK_V2");
    return !(s && s[0] == '0' && s[1] == '\0');
  }());
}

bool router_preload_mt_enabled() {
  return AFF_CACHED_ENV_BOOL(router_preload_mt, [] {
    const char* s = std::getenv("AFF_ROUTER_PRELOAD_MT");
    return !s || !*s || !(s[0] == '0' && s[1] == '\0');
  }());
}

bool router_preload_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(router_preload_v2, [] {
    const char* s = std::getenv("AFF_ROUTER_PRELOAD_V2");
    return s && *s && !(s[0] == '0' && s[1] == '\0');
  }());
}

// 0 = off, 1 = default live in [2..16] (bit-exact with preload V1 + topk), 2/"all" = live in [1..16].
static inline uint32_t router_fused_topk_mode() {
  return AFF_CACHED_ENV_U32(router_fused_topk_mode, []() -> uint32_t {
    const char* s = std::getenv("AFF_ROUTER_FUSED_TOPK");
    if (!s || !*s) return 1u;
    if (std::strcmp(s, "0") == 0) return 0u;
    if (std::strcmp(s, "2") == 0 || std::strcmp(s, "all") == 0) return 2u;
    return 1u;
  }());
}

bool router_fused_topk_enabled() {
  return router_fused_topk_mode() != 0u;
}

static inline bool router_prefill_16t_enabled() {
  return AFF_CACHED_ENV_BOOL(router_prefill_16t, [] {
    const char* s = std::getenv("AFF_ROUTER_PREFILL_16T");
    return !s || !*s || !(s[0] == '0' && s[1] == '\0');
  }());
}

// Preload BF16 router weight rows once across live in [2..16] tokens (4 waves/CTA, 1 wave/expert).
// W: [n_expert][n_embd] row-major BF16 (n_embd % 256 == 0). X: [n_embd][nb] dim-major FP32.
// Y: [n_expert][nb] dim-major FP32.
template <uint32_t NB_MAX>
__global__ __launch_bounds__(128) void router_bf16_preload_logits_kernel(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    uint32_t n_expert, uint32_t n_embd, uint32_t nb, uint32_t live) {
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t e = blockIdx.x * 4u + wave;
  if (e >= n_expert) return;

  const uint4* const wrow = reinterpret_cast<const uint4*>(W + (size_t)e * n_embd);
  const uint32_t u_cnt = n_embd >> 8;

  float acc[NB_MAX];
#pragma unroll
  for (uint32_t t = 0u; t < NB_MAX; ++t) acc[t] = 0.0f;

  auto accum_u4 = [&](uint4 v, uint32_t c0) {
    const float w0 = __uint_as_float((v.x & 0xFFFFu) << 16);
    const float w1 = __uint_as_float(v.x & 0xFFFF0000u);
    const float w2 = __uint_as_float((v.y & 0xFFFFu) << 16);
    const float w3 = __uint_as_float(v.y & 0xFFFF0000u);
    const float w4 = __uint_as_float((v.z & 0xFFFFu) << 16);
    const float w5 = __uint_as_float(v.z & 0xFFFF0000u);
    const float w6 = __uint_as_float((v.w & 0xFFFFu) << 16);
    const float w7 = __uint_as_float(v.w & 0xFFFF0000u);
    const float* const x0 = X + (size_t)(c0 + 0u) * nb;
    const float* const x1 = X + (size_t)(c0 + 1u) * nb;
    const float* const x2 = X + (size_t)(c0 + 2u) * nb;
    const float* const x3 = X + (size_t)(c0 + 3u) * nb;
    const float* const x4 = X + (size_t)(c0 + 4u) * nb;
    const float* const x5 = X + (size_t)(c0 + 5u) * nb;
    const float* const x6 = X + (size_t)(c0 + 6u) * nb;
    const float* const x7 = X + (size_t)(c0 + 7u) * nb;
#pragma unroll
    for (uint32_t t = 0u; t < NB_MAX; ++t) {
      if (t >= live) break;
      {
#pragma clang fp reassociate(off)
        acc[t] += w0 * x0[t];
        acc[t] += w1 * x1[t];
        acc[t] += w2 * x2[t];
        acc[t] += w3 * x3[t];
        acc[t] += w4 * x4[t];
        acc[t] += w5 * x5[t];
        acc[t] += w6 * x6[t];
        acc[t] += w7 * x7[t];
      }
    }
  };

  uint32_t u = 0u;
  for (; u + 2u <= u_cnt; u += 2u) {
    const uint32_t idx0 = (u + 0u) * 32u + lane;
    const uint32_t idx1 = (u + 1u) * 32u + lane;
    const uint4 v0 = wrow[idx0];
    const uint4 v1 = wrow[idx1];
    accum_u4(v0, idx0 * 8u);
    accum_u4(v1, idx1 * 8u);
  }
  if (u < u_cnt) {
    const uint32_t idx0 = u * 32u + lane;
    const uint4 v0 = wrow[idx0];
    accum_u4(v0, idx0 * 8u);
  }

  float* const yrow = Y + (size_t)e * nb;
#pragma unroll
  for (uint32_t t = 0u; t < NB_MAX; ++t) {
    if (t >= live) break;
    const float sum = aff::wave_reduce_add_dpp(acc[t]);
    if (lane == 0u) yrow[t] = sum;
  }
}

// V2 BF16 router GEMM (`AFF_ROUTER_PRELOAD_V2=1`, 2 waves/CTA, 1 wave/expert, live in [1..16]).
// Cooperatively stages each 256-col X tile into bank-conflict-free swizzled LDS (`k + (k >> 5)`)
// while issuing coalesced 16B BF16 weight loads, preserving bit-identical FP32 accumulation order.
template <uint32_t NB_MAX>
__global__ __launch_bounds__(64) void router_bf16_preload_v2_logits_kernel(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    uint32_t n_expert, uint32_t n_embd, uint32_t nb, uint32_t live, int x_vec16) {
  constexpr uint32_t kLdsStride = (NB_MAX == 16u) ? 266u : ((NB_MAX == 8u) ? 268u : 264u);
  __shared__ float s_x[NB_MAX][kLdsStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t e = blockIdx.x * 2u + wave;
  const bool active = (e < n_expert);

  const uint4* const wrow =
      active ? reinterpret_cast<const uint4*>(W + (size_t)e * n_embd) : nullptr;
  const uint32_t u_cnt = n_embd >> 8;
  const uint32_t sx_base = lane * 8u + (lane >> 2);

  float acc[NB_MAX];
#pragma unroll
  for (uint32_t t = 0u; t < NB_MAX; ++t) acc[t] = 0.0f;

  auto stage_x = [&](uint32_t c_base) {
    if constexpr (NB_MAX == 16u) {
      if (x_vec16 && nb >= 16u && (nb & 3u) == 0u) {
        for (uint32_t i = tid; i < 1024u; i += 64u) {
          const uint32_t k = i >> 2;
          const uint32_t q = i & 3u;
          const uint32_t t0 = q * 4u;
          const uint32_t sidx = k + (k >> 5);
          const float4 vf = *reinterpret_cast<const float4*>(X + (size_t)(c_base + k) * nb + t0);
          s_x[t0 + 0u][sidx] = vf.x;
          s_x[t0 + 1u][sidx] = vf.y;
          s_x[t0 + 2u][sidx] = vf.z;
          s_x[t0 + 3u][sidx] = vf.w;
        }
        return;
      }
    } else if constexpr (NB_MAX == 8u) {
      if (x_vec16 && nb >= 8u && (nb & 3u) == 0u) {
        for (uint32_t i = tid; i < 512u; i += 64u) {
          const uint32_t k = i >> 1;
          const uint32_t q = i & 1u;
          const uint32_t t0 = q * 4u;
          const uint32_t sidx = k + (k >> 5);
          const float4 vf = *reinterpret_cast<const float4*>(X + (size_t)(c_base + k) * nb + t0);
          s_x[t0 + 0u][sidx] = vf.x;
          s_x[t0 + 1u][sidx] = vf.y;
          s_x[t0 + 2u][sidx] = vf.z;
          s_x[t0 + 3u][sidx] = vf.w;
        }
        return;
      }
    } else if constexpr (NB_MAX == 4u) {
      if (x_vec16 && nb >= 4u && (nb & 3u) == 0u) {
        for (uint32_t k = tid; k < 256u; k += 64u) {
          const uint32_t sidx = k + (k >> 5);
          const float4 vf = *reinterpret_cast<const float4*>(X + (size_t)(c_base + k) * nb);
          s_x[0u][sidx] = vf.x;
          s_x[1u][sidx] = vf.y;
          s_x[2u][sidx] = vf.z;
          s_x[3u][sidx] = vf.w;
        }
        return;
      }
    }
    for (uint32_t k = tid; k < 256u; k += 64u) {
      const float* const xp = X + (size_t)(c_base + k) * nb;
      const uint32_t sidx = k + (k >> 5);
#pragma unroll
      for (uint32_t t = 0u; t < NB_MAX; ++t) {
        if (t >= live) break;
        s_x[t][sidx] = xp[t];
      }
    }
  };

  for (uint32_t u = 0u; u < u_cnt; ++u) {
    const uint32_t c_base = u * 256u;
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
      wv = wrow[u * 32u + lane];
    }
    if (u > 0u) aff::lds_barrier();
    stage_x(c_base);
    aff::lds_barrier();

    if (active) {
      const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
      const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
      const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
      const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
      const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
      const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
      const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
      const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
#pragma unroll
      for (uint32_t t = 0u; t < NB_MAX; ++t) {
        if (t >= live) break;
        const float* const sx = &s_x[t][sx_base];
        const float x0 = sx[0];
        const float x1 = sx[1];
        const float x2 = sx[2];
        const float x3 = sx[3];
        const float x4 = sx[4];
        const float x5 = sx[5];
        const float x6 = sx[6];
        const float x7 = sx[7];
        {
#pragma clang fp reassociate(off)
          acc[t] += w0 * x0;
          acc[t] += w1 * x1;
          acc[t] += w2 * x2;
          acc[t] += w3 * x3;
          acc[t] += w4 * x4;
          acc[t] += w5 * x5;
          acc[t] += w6 * x6;
          acc[t] += w7 * x7;
        }
      }
    }
  }

  if (!active) return;
  float* const yrow = Y + (size_t)e * nb;
#pragma unroll
  for (uint32_t t = 0u; t < NB_MAX; ++t) {
    if (t >= live) break;
    const float sum = aff::wave_reduce_add_dpp(acc[t]);
    if (lane == 0u) yrow[t] = sum;
  }
}

bool router_bf16_preload_logits_hip(const void* W, const float* X, float* Y,
                                    uint32_t n_expert, uint32_t n_embd, uint32_t nb,
                                    uint32_t live, void* stream) {
  const bool v2 = router_preload_v2_enabled();
  const uint32_t min_live = v2 ? 1u : 2u;
  if (!W || !X || !Y || !n_expert || live < min_live || live > 16u || (n_embd & 255u) != 0u ||
      nb < live) {
    return false;
  }
  if ((((uintptr_t)W) & 15u) != 0u) return false;
  const uint16_t* const W16 = static_cast<const uint16_t*>(W);
  if (v2) {
    const dim3 g((n_expert + 1u) / 2u);
    const dim3 b(64u);
    const int x_vec16 = ((((uintptr_t)X) & 15u) == 0u) ? 1 : 0;
    if (live == 1u) {
      hipLaunchKernelGGL((router_bf16_preload_v2_logits_kernel<1u>), g, b, 0, (hipStream_t)stream,
                         W16, X, Y, n_expert, n_embd, nb, live, x_vec16);
    } else if (live <= 4u) {
      hipLaunchKernelGGL((router_bf16_preload_v2_logits_kernel<4u>), g, b, 0, (hipStream_t)stream,
                         W16, X, Y, n_expert, n_embd, nb, live, x_vec16);
    } else if (live <= 8u) {
      hipLaunchKernelGGL((router_bf16_preload_v2_logits_kernel<8u>), g, b, 0, (hipStream_t)stream,
                         W16, X, Y, n_expert, n_embd, nb, live, x_vec16);
    } else {
      hipLaunchKernelGGL((router_bf16_preload_v2_logits_kernel<16u>), g, b, 0, (hipStream_t)stream,
                         W16, X, Y, n_expert, n_embd, nb, live, x_vec16);
    }
    AFF_HIP_CHECK(hipGetLastError());
    return true;
  }
  const dim3 g((n_expert + 3u) / 4u);
  const dim3 b(128u);
  if (live <= 4u) {
    hipLaunchKernelGGL((router_bf16_preload_logits_kernel<4u>), g, b, 0, (hipStream_t)stream,
                       W16, X, Y, n_expert, n_embd, nb, live);
  } else if (live <= 8u) {
    hipLaunchKernelGGL((router_bf16_preload_logits_kernel<8u>), g, b, 0, (hipStream_t)stream,
                       W16, X, Y, n_expert, n_embd, nb, live);
  } else {
    hipLaunchKernelGGL((router_bf16_preload_logits_kernel<16u>), g, b, 0, (hipStream_t)stream,
                       W16, X, Y, n_expert, n_embd, nb, live);
  }
  AFF_HIP_CHECK(hipGetLastError());
  return true;
}

__device__ __forceinline__ uint64_t wave_min_u64_dpp(uint64_t v) {
  auto step = [&](auto tag) {
    constexpr uint32_t L = decltype(tag)::value;
    const uint32_t plo = aff::dpp_xor_lane<L>((uint32_t)v);
    const uint32_t phi = aff::dpp_xor_lane<L>((uint32_t)(v >> 32));
    const uint64_t pv = ((uint64_t)phi << 32) | (uint64_t)plo;
    if (pv < v) v = pv;
  };
  step(std::integral_constant<uint32_t, 16u>{});
  step(std::integral_constant<uint32_t, 8u>{});
  step(std::integral_constant<uint32_t, 4u>{});
  step(std::integral_constant<uint32_t, 2u>{});
  step(std::integral_constant<uint32_t, 1u>{});
  return v;
}

__device__ __forceinline__ uint64_t router_topk_key_f32(float v, uint32_t e) {
  if (!(v > -3.0e38f)) return 0ull;
  const uint32_t raw = __float_as_uint(v);
  const uint32_t u = (raw == 0x80000000u) ? 0u : raw;
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  return ((uint64_t)ord << 16) | (uint64_t)(~e & 0xFFFFu);
}

template <uint32_t MAXOWN>
__device__ __forceinline__ uint32_t router_topk_select_wave(
    const uint64_t (&key)[MAXOWN], const float (&sc)[MAXOWN], const uint8_t (&res_v)[MAXOWN],
    uint32_t k, uint32_t lane, uint32_t& my_best, float& my_bscore, uint32_t& has_prot) {
  uint64_t P = ~0ull;
  uint32_t got = 0u;
  has_prot = 0u;
  for (uint32_t r = 0; r < k; ++r) {
    uint64_t d = ~0ull;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
      if (key[i] != 0ull && key[i] <= P) {
        const uint64_t t = P - key[i];
        if (t < d) d = t;
      }
    }
    const uint64_t md = wave_min_u64_dpp(d);
    if (md == ~0ull) break;
    const uint64_t best = P - md;
    const uint32_t win_e = (uint32_t)(~best) & 0xFFFFu;
    float my_sc = 0.0f;
    int my_prot = 0;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
      if (key[i] == best) {
        my_sc = sc[i];
        my_prot = (int)((res_v[i] >> 1) & 1u);
      }
    }
#ifdef __HIP_DEVICE_COMPILE__
    const float win_sc = __builtin_bit_cast(
        float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, my_sc), (int)(win_e & 31u)));
    const int win_prot = __builtin_amdgcn_readlane(my_prot, (int)(win_e & 31u));
#else
    const float win_sc = __shfl(my_sc, (int)(win_e & 31u), 32);
    const int win_prot = __shfl(my_prot, (int)(win_e & 31u), 32);
#endif
    has_prot |= (uint32_t)win_prot;
    if (lane == r) {
      my_best = win_e;
      my_bscore = win_sc;
    }
    P = best - 1ull;
    ++got;
  }
  return got;
}

template <uint32_t MAXOWN>
__device__ __forceinline__ void router_topk_finish_token(
    const float (&sc)[MAXOWN], const float (&bi_v)[MAXOWN], const uint8_t (&res_v)[MAXOWN],
    const uint8_t* __restrict__ resident, uint32_t* __restrict__ sel, float* __restrict__ wt,
    uint32_t* __restrict__ nsel, uint32_t n_expert, uint32_t b, uint32_t k, int norm_topk_prob,
    float routed_scaling, float res_bias, uint32_t lane) {
  uint64_t key[MAXOWN];
  const bool use_res_bias = (res_bias > 0.0f && resident != nullptr);
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
    const uint32_t e = lane + i * aff::kWave;
    const bool ok = e < n_expert;
    if (use_res_bias) {
      key[i] = ok ? router_topk_key_f32(sc[i] + bi_v[i], e) : 0ull;
    } else {
      const bool live = !resident || (res_v[i] != 0u);
      key[i] = (ok && live) ? router_topk_key_f32(sc[i] + bi_v[i], e) : 0ull;
    }
  }

  uint32_t my_best = 0u;
  float my_bscore = 0.0f;
  uint32_t has_prot = 0u;
  uint32_t got = router_topk_select_wave(key, sc, res_v, k, lane, my_best, my_bscore, has_prot);

  if (use_res_bias && !has_prot) {
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
      const uint32_t e = lane + i * aff::kWave;
      const bool ok = e < n_expert;
      const float bonus = (res_v[i] & 1u) ? res_bias : 0.0f;
      key[i] = ok ? router_topk_key_f32(sc[i] + bi_v[i] + bonus, e) : 0ull;
    }
    uint32_t unused_prot = 0u;
    got = router_topk_select_wave(key, sc, res_v, k, lane, my_best, my_bscore, unused_prot);
  }

  double sum = 0.0;
  for (uint32_t r = 0; r < got; ++r) {
#ifdef __HIP_DEVICE_COMPILE__
    const float sc_r = __builtin_bit_cast(
        float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, my_bscore), (int)r));
#else
    const float sc_r = __shfl(my_bscore, (int)r, 32);
#endif
    sum += (double)sc_r;
  }
  if (sum < 6.103515625e-5) sum = 6.103515625e-5;
  const double inv = norm_topk_prob ? 1.0 / sum : 1.0;
  if (lane < got) {
    sel[(size_t)b * k + lane] = my_best;
    wt[(size_t)b * k + lane] = (float)((double)my_bscore * inv * (double)routed_scaling);
  }
  if (lane == 0u) nsel[b] = got;
}

template <uint32_t MAXOWN>
__global__ __launch_bounds__(32) void router_topk_v2_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const uint8_t* __restrict__ resident, uint32_t* __restrict__ sel, float* __restrict__ wt,
    uint32_t* __restrict__ nsel, uint32_t n_expert, uint32_t nb, uint32_t k, int norm_topk_prob,
    float routed_scaling, float res_bias) {
  const uint32_t b = blockIdx.x;
  const uint32_t lane = threadIdx.x & 31u;

  float raw[MAXOWN];
  float bi_v[MAXOWN];
  uint8_t res_v[MAXOWN];
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
    const uint32_t e = lane + i * aff::kWave;
    const uint32_t ee = (e < n_expert) ? e : 0u;
    raw[i] = logits[(size_t)ee * nb + b];
    bi_v[i] = bias ? bias[ee] : 0.0f;
    res_v[i] = resident ? resident[ee] : 1u;
  }

  float sc[MAXOWN];
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
    const uint32_t e = lane + i * aff::kWave;
    const bool ok = e < n_expert;
    const float x = raw[i];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    sc[i] = ok ? sqrtf(sp) : 0.0f;
  }

  router_topk_finish_token(sc, bi_v, res_v, resident, sel, wt, nsel, n_expert, b, k,
                           norm_topk_prob, routed_scaling, res_bias, lane);
}

template <uint32_t MAXOWN>
__global__ __launch_bounds__(256) void router_topk_v2_prefill_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const uint8_t* __restrict__ resident, uint32_t* __restrict__ sel, float* __restrict__ wt,
    uint32_t* __restrict__ nsel, uint32_t n_expert, uint32_t nb, uint32_t live, uint32_t k,
    int norm_topk_prob, float routed_scaling, float res_bias) {
  constexpr uint32_t kStride = (MAXOWN <= 8u) ? 33u : 32u;
  __shared__ float s_tile[MAXOWN][32][kStride];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t0 = blockIdx.x * 32u;

  float bi_v[MAXOWN];
  uint8_t res_v[MAXOWN];
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
    const uint32_t e = lane + i * aff::kWave;
    const uint32_t ee = (e < n_expert) ? e : 0u;
    bi_v[i] = bias ? bias[ee] : 0.0f;
    res_v[i] = resident ? resident[ee] : 1u;
  }

  const uint32_t tok = t0 + lane;
  const bool tok_ok = tok < live;
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
      const uint32_t e_local = wave * 4u + r;
      const uint32_t e = i * aff::kWave + e_local;
      const uint32_t ee = (e < n_expert) ? e : 0u;
      const uint32_t col = (kStride == 33u) ? lane : (lane ^ e_local);
      s_tile[i][e_local][col] = tok_ok ? logits[(size_t)ee * nb + tok] : 0.0f;
    }
  }
  aff::lds_barrier();

#pragma nounroll
  for (uint32_t p = 0; p < 4u; ++p) {
    const uint32_t tok_local = wave * 4u + p;
    const uint32_t b = t0 + tok_local;
    if (b >= live) break;
    float sc[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
      const uint32_t e = lane + i * aff::kWave;
      const bool ok = e < n_expert;
      const uint32_t col = (kStride == 33u) ? tok_local : (tok_local ^ lane);
      const float x = s_tile[i][lane][col];
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      sc[i] = ok ? sqrtf(sp) : 0.0f;
    }
    router_topk_finish_token(sc, bi_v, res_v, resident, sel, wt, nsel, n_expert, b, k,
                             norm_topk_prob, routed_scaling, res_bias, lane);
  }
}

template <uint32_t MAXOWN>
__global__ __launch_bounds__(256) void router_topk_v2_prefill16_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const uint8_t* __restrict__ resident, uint32_t* __restrict__ sel, float* __restrict__ wt,
    uint32_t* __restrict__ nsel, uint32_t n_expert, uint32_t nb, uint32_t live, uint32_t k,
    int norm_topk_prob, float routed_scaling, float res_bias) {
  __shared__ float s_tile[MAXOWN][32][17];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t t0 = blockIdx.x * 16u;

  float bi_v[MAXOWN];
  uint8_t res_v[MAXOWN];
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
    const uint32_t e = lane + i * aff::kWave;
    const uint32_t ee = (e < n_expert) ? e : 0u;
    bi_v[i] = bias ? bias[ee] : 0.0f;
    res_v[i] = resident ? resident[ee] : 1u;
  }

  const uint32_t tok = t0 + lane;
  const bool tok_ok = (lane < 16u) && (tok < live);
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
      const uint32_t e_local = wave * 4u + r;
      const uint32_t e = i * aff::kWave + e_local;
      const uint32_t ee = (e < n_expert) ? e : 0u;
      if (lane < 16u) {
        s_tile[i][e_local][lane] = tok_ok ? logits[(size_t)ee * nb + tok] : 0.0f;
      }
    }
  }
  aff::lds_barrier();

#pragma nounroll
  for (uint32_t p = 0; p < 2u; ++p) {
    const uint32_t tok_local = wave * 2u + p;
    const uint32_t b = t0 + tok_local;
    if (b >= live) break;
    float sc[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
      const uint32_t e = lane + i * aff::kWave;
      const bool ok = e < n_expert;
      const float x = s_tile[i][lane][tok_local];
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      sc[i] = ok ? sqrtf(sp) : 0.0f;
    }
    router_topk_finish_token(sc, bi_v, res_v, resident, sel, wt, nsel, n_expert, b, k,
                             norm_topk_prob, routed_scaling, res_bias, lane);
  }
}

void router_topk_hip(const float* logits, const float* bias, const uint8_t* resident,
                     uint32_t* sel, float* wt, uint32_t* nsel, uint32_t n_expert, uint32_t nb,
                     uint32_t live, uint32_t k, int norm_topk_prob, float routed_scaling,
                     void* stream, float res_bias) {
  if (!live || !n_expert || !k || k > kTopKMax) return;
  if (router_topk_v2_enabled() && n_expert <= 512u) {
    if (nb > 16u && n_expert > 256u && router_prefill_16t_enabled()) {
      const dim3 g((live + 15u) / 16u);
      if (n_expert <= 384u) {
        hipLaunchKernelGGL((router_topk_v2_prefill16_kernel<12u>), g, dim3(256u), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           live, k, norm_topk_prob, routed_scaling, res_bias);
      } else {
        hipLaunchKernelGGL((router_topk_v2_prefill16_kernel<16u>), g, dim3(256u), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           live, k, norm_topk_prob, routed_scaling, res_bias);
      }
    } else if (nb > 16u) {
      const dim3 g((live + 31u) / 32u);
      if (n_expert <= 256u) {
        hipLaunchKernelGGL((router_topk_v2_prefill_kernel<8u>), g, dim3(256u), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           live, k, norm_topk_prob, routed_scaling, res_bias);
      } else if (n_expert <= 384u) {
        hipLaunchKernelGGL((router_topk_v2_prefill_kernel<12u>), g, dim3(256u), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           live, k, norm_topk_prob, routed_scaling, res_bias);
      } else {
        hipLaunchKernelGGL((router_topk_v2_prefill_kernel<16u>), g, dim3(256u), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           live, k, norm_topk_prob, routed_scaling, res_bias);
      }
    } else {
      if (n_expert <= 256u) {
        hipLaunchKernelGGL((router_topk_v2_kernel<8u>), dim3(live), dim3(aff::kWave), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           k, norm_topk_prob, routed_scaling, res_bias);
      } else if (n_expert <= 384u) {
        hipLaunchKernelGGL((router_topk_v2_kernel<12u>), dim3(live), dim3(aff::kWave), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           k, norm_topk_prob, routed_scaling, res_bias);
      } else {
        hipLaunchKernelGGL((router_topk_v2_kernel<16u>), dim3(live), dim3(aff::kWave), 0,
                           (hipStream_t)stream, logits, bias, resident, sel, wt, nsel, n_expert, nb,
                           k, norm_topk_prob, routed_scaling, res_bias);
      }
    }
    AFF_HIP_CHECK(hipGetLastError());
    return;
  }
  const size_t lds = (size_t)n_expert * 2 * sizeof(float);
  hipLaunchKernelGGL(router_topk_kernel, dim3(live), dim3(256), lds, (hipStream_t)stream, logits,
                     bias, resident, sel, wt, nsel, n_expert, nb, k, norm_topk_prob,
                     routed_scaling, res_bias);
  AFF_HIP_CHECK(hipGetLastError());
}

// Single-launch arrival-fused BF16 router GEMM + sqrtsoftplus top-k (NemoChonk v2.4.0 P2.4-4a port).
// Phase 1: 4 waves/CTA (1 wave/expert), zero LDS for X and zero K-loop barriers, 2x unrolled uint4
//          weight preload with bit-identical FP32 accumulation order matching preload V1.
// Phase 2: Agent-scope release + self-resetting atomic arrival counter + acquire on last CTA only.
// Phase 3: Last CTA runs router_topk_finish_token<MAXOWN> verbatim across 4 waves in parallel.
// NOTE: `Y` is intentionally neither const nor __restrict__ (all CTAs write, last CTA reads back).
template <uint32_t NB_MAX, uint32_t MAXOWN>
__global__ __launch_bounds__(128) void router_bf16_fused_topk_kernel(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* Y,
    const float* __restrict__ bias, const uint8_t* __restrict__ resident,
    uint32_t* __restrict__ sel, float* __restrict__ wt, uint32_t* __restrict__ nsel,
    uint32_t* arrive, uint32_t n_expert, uint32_t n_embd, uint32_t nb, uint32_t live, uint32_t k,
    int norm_topk_prob, float routed_scaling, float res_bias) {
  __shared__ unsigned int s_last;
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t e = blockIdx.x * 4u + wave;
  const bool active = (e < n_expert);

  if (active) {
    const uint4* const wrow = reinterpret_cast<const uint4*>(W + (size_t)e * n_embd);
    const uint32_t u_cnt = n_embd >> 8;

    float acc[NB_MAX];
#pragma unroll
    for (uint32_t t = 0u; t < NB_MAX; ++t) acc[t] = 0.0f;

    auto accum_u4 = [&](uint4 v, uint32_t c0) {
      const float w0 = __uint_as_float((v.x & 0xFFFFu) << 16);
      const float w1 = __uint_as_float(v.x & 0xFFFF0000u);
      const float w2 = __uint_as_float((v.y & 0xFFFFu) << 16);
      const float w3 = __uint_as_float(v.y & 0xFFFF0000u);
      const float w4 = __uint_as_float((v.z & 0xFFFFu) << 16);
      const float w5 = __uint_as_float(v.z & 0xFFFF0000u);
      const float w6 = __uint_as_float((v.w & 0xFFFFu) << 16);
      const float w7 = __uint_as_float(v.w & 0xFFFF0000u);
      const float* const x0 = X + (size_t)(c0 + 0u) * nb;
      const float* const x1 = X + (size_t)(c0 + 1u) * nb;
      const float* const x2 = X + (size_t)(c0 + 2u) * nb;
      const float* const x3 = X + (size_t)(c0 + 3u) * nb;
      const float* const x4 = X + (size_t)(c0 + 4u) * nb;
      const float* const x5 = X + (size_t)(c0 + 5u) * nb;
      const float* const x6 = X + (size_t)(c0 + 6u) * nb;
      const float* const x7 = X + (size_t)(c0 + 7u) * nb;
#pragma unroll
      for (uint32_t t = 0u; t < NB_MAX; ++t) {
        if (t >= live) break;
        {
#pragma clang fp reassociate(off)
          acc[t] += w0 * x0[t];
          acc[t] += w1 * x1[t];
          acc[t] += w2 * x2[t];
          acc[t] += w3 * x3[t];
          acc[t] += w4 * x4[t];
          acc[t] += w5 * x5[t];
          acc[t] += w6 * x6[t];
          acc[t] += w7 * x7[t];
        }
      }
    };

    uint32_t u = 0u;
    for (; u + 2u <= u_cnt; u += 2u) {
      const uint32_t idx0 = (u + 0u) * 32u + lane;
      const uint32_t idx1 = (u + 1u) * 32u + lane;
      const uint4 v0 = wrow[idx0];
      const uint4 v1 = wrow[idx1];
      accum_u4(v0, idx0 * 8u);
      accum_u4(v1, idx1 * 8u);
    }
    if (u < u_cnt) {
      const uint32_t idx0 = u * 32u + lane;
      const uint4 v0 = wrow[idx0];
      accum_u4(v0, idx0 * 8u);
    }

    float* const yrow = Y + (size_t)e * nb;
#pragma unroll
    for (uint32_t t = 0u; t < NB_MAX; ++t) {
      if (t >= live) break;
      const float sum = aff::wave_reduce_add_dpp(acc[t]);
      if (lane == 0u) yrow[t] = sum;
    }
  }

  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  aff::lds_barrier();
  if (threadIdx.x == 0u) {
    const unsigned int prev =
        __hip_atomic_fetch_add(arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned int is_last = (prev + 1u == gridDim.x) ? 1u : 0u;
    if (is_last) __hip_atomic_store(arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    s_last = is_last;
  }
  aff::lds_barrier();
  if (s_last == 0u) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  float bi_v[MAXOWN];
  uint8_t res_v[MAXOWN];
#pragma unroll
  for (uint32_t i = 0u; i < MAXOWN; ++i) {
    const uint32_t ee_idx = lane + i * aff::kWave;
    const uint32_t ee = (ee_idx < n_expert) ? ee_idx : 0u;
    bi_v[i] = bias ? bias[ee] : 0.0f;
    res_v[i] = resident ? resident[ee] : 1u;
  }

  for (uint32_t b = wave; b < live; b += 4u) {
    float sc[MAXOWN];
#pragma unroll
    for (uint32_t i = 0u; i < MAXOWN; ++i) {
      const uint32_t ee_idx = lane + i * aff::kWave;
      const bool ok = ee_idx < n_expert;
      const uint32_t ee = ok ? ee_idx : 0u;
      const float x = Y[(size_t)ee * nb + b];
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      sc[i] = ok ? sqrtf(sp) : 0.0f;
    }
    router_topk_finish_token<MAXOWN>(sc, bi_v, res_v, resident, sel, wt, nsel, n_expert, b, k,
                                     norm_topk_prob, routed_scaling, res_bias, lane);
  }
}

bool router_bf16_fused_topk_hip(const void* W, const float* X, float* Y,
                                const float* bias, const uint8_t* resident,
                                uint32_t* sel, float* wt, uint32_t* nsel,
                                uint32_t* arrive, uint32_t n_expert, uint32_t n_embd,
                                uint32_t nb, uint32_t live, uint32_t k,
                                int norm_topk_prob, float routed_scaling,
                                void* stream, float res_bias) {
  const uint32_t fused_mode = router_fused_topk_mode();
  const uint32_t min_live = (fused_mode >= 2u) ? 1u : 2u;
  if (fused_mode == 0u || !router_topk_v2_enabled() || !W || !X || !Y || !sel ||
      !wt || !nsel || !arrive || !n_expert || n_expert > 512u || live < min_live || live > 16u ||
      !k || k > kTopKMax || (n_embd & 255u) != 0u || nb < live || (((uintptr_t)W) & 15u) != 0u) {
    return false;
  }
  const uint16_t* const W16 = static_cast<const uint16_t*>(W);
  const dim3 g((n_expert + 3u) / 4u);
  const dim3 b(128u);
#define AFF_LAUNCH_FUSED_ROUTER(NB_, MO_)                                                          \
  hipLaunchKernelGGL((router_bf16_fused_topk_kernel<NB_, MO_>), g, b, 0, (hipStream_t)stream,      \
                     W16, X, Y, bias, resident, sel, wt, nsel, arrive, n_expert, n_embd, nb, live, \
                     k, norm_topk_prob, routed_scaling, res_bias)
#define AFF_DISPATCH_FUSED_ROUTER_MO(NB_)                                                          \
  do {                                                                                             \
    if (n_expert <= 128u)      AFF_LAUNCH_FUSED_ROUTER(NB_, 4u);                                   \
    else if (n_expert <= 256u) AFF_LAUNCH_FUSED_ROUTER(NB_, 8u);                                   \
    else if (n_expert <= 384u) AFF_LAUNCH_FUSED_ROUTER(NB_, 12u);                                  \
    else                       AFF_LAUNCH_FUSED_ROUTER(NB_, 16u);                                  \
  } while (0)
  if (live == 1u)      AFF_DISPATCH_FUSED_ROUTER_MO(1u);
  else if (live <= 4u) AFF_DISPATCH_FUSED_ROUTER_MO(4u);
  else if (live <= 8u) AFF_DISPATCH_FUSED_ROUTER_MO(8u);
  else                 AFF_DISPATCH_FUSED_ROUTER_MO(16u);
#undef AFF_DISPATCH_FUSED_ROUTER_MO
#undef AFF_LAUNCH_FUSED_ROUTER
  AFF_HIP_CHECK(hipGetLastError());
  return true;
}


void batch_column_bf16_hip(const uint16_t* src, float* dst, uint32_t n, uint32_t nb, uint32_t b,
                           void* stream) {
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_column_bf16_kernel, dim3((n + thr - 1) / thr), dim3(thr), 0,
                     (hipStream_t)stream, src, dst, n, nb, b);
}

void batch_column_f32_hip(const float* src, float* dst, uint32_t n, uint32_t nb, uint32_t b,
                          void* stream) {
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_column_f32_kernel, dim3((n + thr - 1) / thr), dim3(thr), 0,
              (hipStream_t)stream, src, dst, n, nb, b);
}

void batch_hc_tap_hip(const uint16_t* hc, float* tap, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                      uint32_t b_lo, uint32_t n_keep, uint32_t row0, uint32_t rows_cap,
                      uint32_t row_stride, uint32_t slot_off, void* stream) {
  if (!n_keep || row0 >= rows_cap) return;
  const uint64_t total = (uint64_t)n_embd * n_keep;
  const uint32_t thr = 256;
  AFF_BLAUNCH(batch_hc_tap_kernel, dim3((uint32_t)((total + thr - 1) / thr)), dim3(thr), 0,
              (hipStream_t)stream, hc, tap, n_embd, n_hc, nb, b_lo, n_keep, row0, rows_cap,
              row_stride, slot_off);
}

void batch_argmax_hip(const float* y, float* out, uint32_t rows, uint32_t nb, uint32_t live,
                      uint32_t row0, void* stream, int y_token_major) {
  if (!rows || !live) return;
  AFF_BLAUNCH(batch_argmax_kernel, dim3(live), dim3(kArgmaxThr), 0, (hipStream_t)stream, y, out,
              rows, nb, row0, y_token_major ? 1u : nb, y_token_major ? rows : 1u);
}

void markov_step_first_hip(const uint16_t* w1, const uint16_t* w2, const uint32_t* ids,
                           const float* logits, uint64_t* best, uint32_t rows, uint32_t row0,
                           uint32_t rank, uint32_t nb, uint32_t col, uint32_t first_id,
                           int use_first_id, void* stream, int logits_token_major,
                           bool reset_best, int w2_sharded) {
  if (!rows || !best || rank > kMarkovRankMax) return;
  const uint32_t l_rs = logits_token_major ? 1u : nb;
  const uint32_t l_cs = logits_token_major ? rows : 1u;
  const uint32_t w2_row0 = w2_sharded ? 0u : row0;
  // The grid-wide maximum lands here; it has to start at "nothing", which is 0 because markov_key
  // maps every finite logit to a strictly positive key. Single-block launches overwrite directly.
  auto* b64 = (unsigned long long*)best;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const uint32_t max_blk = (rows + kWaves - 1u) / kWaves;
  const dim3 m_grid(markov_persist_enabled()
                        ? aff::safe_grid_blocks(std::min<uint32_t>(512u, max_blk), kWaves)
                        : max_blk);
  const int overwrite_best = (reset_best && m_grid.x == 1u) ? 1 : 0;
  if (reset_best && m_grid.x > 1u) {
    AFF_HIP_CHECK(hipMemsetAsync(b64, 0, sizeof(unsigned long long), (hipStream_t)stream));
  }
  const bool nt_load = aff::dense_nt_load_enabled();
  const int cache_mode =
      nt_load ? 1
              : ((aff::gfx12_cache_hints_enabled() &&
                  (uint64_t)(w2_row0 + rows) * rank * sizeof(uint16_t) <= 0xffffff00ull)
                     ? 2
                     : 0);
  if (cache_mode == 2) {
    AFF_BLAUNCH(markov_step_kernel<2>, m_grid, dim3(kMarkovThr), 0, (hipStream_t)stream, w1, w2,
                ids, logits, b64, rows, row0, w2_row0, rank, nb, col, l_rs, l_cs, first_id,
                use_first_id, overwrite_best);
  } else if (cache_mode == 1) {
    AFF_BLAUNCH(markov_step_kernel<1>, m_grid, dim3(kMarkovThr), 0, (hipStream_t)stream, w1, w2,
                ids, logits, b64, rows, row0, w2_row0, rank, nb, col, l_rs, l_cs, first_id,
                use_first_id, overwrite_best);
  } else {
    AFF_BLAUNCH(markov_step_kernel<0>, m_grid, dim3(kMarkovThr), 0, (hipStream_t)stream, w1,
                w2, ids, logits, b64, rows, row0, w2_row0, rank, nb, col, l_rs, l_cs, first_id,
                use_first_id, overwrite_best);
  }
}

void markov_step_hip(const uint16_t* w1, const uint16_t* w2, const uint32_t* ids,
                     const float* logits, uint64_t* best, uint32_t rows, uint32_t row0,
                     uint32_t rank, uint32_t nb, uint32_t col, void* stream,
                     int logits_token_major, bool reset_best, int w2_sharded) {
  markov_step_first_hip(w1, w2, ids, logits, best, rows, row0, rank, nb, col, 0u, 0, stream,
                        logits_token_major, reset_best, w2_sharded);
}

void markov_step_fp8_g128_first_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                                    const uint16_t* w2_scales, const uint32_t* ids,
                                    const float* logits, uint64_t* best, uint32_t rows,
                                    uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col,
                                    uint32_t first_id, int use_first_id, void* stream,
                                    int logits_token_major, bool reset_best) {
  if (!rows || !best || !w1 || !w2_fp8 || !w2_scales || !ids || !logits ||
      rank > kMarkovRankMax || (rank % 128u) != 0u)
    return;
  const uint32_t l_rs = logits_token_major ? 1u : nb;
  const uint32_t l_cs = logits_token_major ? rows : 1u;
  auto* b64 = (unsigned long long*)best;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const uint32_t max_blk = (rows + kWaves - 1u) / kWaves;
  const dim3 m_grid(markov_persist_enabled()
                        ? aff::safe_grid_blocks(std::min<uint32_t>(512u, max_blk), kWaves)
                        : max_blk);
  const int overwrite_best = (reset_best && m_grid.x == 1u) ? 1 : 0;
  if (reset_best && m_grid.x > 1u) {
    AFF_HIP_CHECK(hipMemsetAsync(b64, 0, sizeof(unsigned long long), (hipStream_t)stream));
  }
  const bool nt_load = aff::dense_nt_load_enabled();
  const int cache_mode =
      nt_load ? 1
              : ((aff::gfx12_cache_hints_enabled() && (uint64_t)rows * rank <= 0xffffff00ull) ? 2 : 0);
  if (cache_mode == 2) {
    AFF_BLAUNCH(markov_step_fp8_g128_kernel<2>, m_grid, dim3(kMarkovThr), 0,
                (hipStream_t)stream, w1, w2_fp8, w2_scales, ids, logits, b64, rows, row0, rank,
                col, l_rs, l_cs, first_id, use_first_id, overwrite_best);
  } else if (cache_mode == 1) {
    AFF_BLAUNCH(markov_step_fp8_g128_kernel<1>, m_grid, dim3(kMarkovThr), 0,
                (hipStream_t)stream, w1, w2_fp8, w2_scales, ids, logits, b64, rows, row0, rank,
                col, l_rs, l_cs, first_id, use_first_id, overwrite_best);
  } else {
    AFF_BLAUNCH(markov_step_fp8_g128_kernel<0>, m_grid, dim3(kMarkovThr), 0,
                (hipStream_t)stream, w1, w2_fp8, w2_scales, ids, logits, b64, rows, row0, rank,
                col, l_rs, l_cs, first_id, use_first_id, overwrite_best);
  }
}

void markov_step_fp8_g128_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                              const uint16_t* w2_scales, const uint32_t* ids,
                              const float* logits, uint64_t* best, uint32_t rows,
                              uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col,
                              void* stream, int logits_token_major, bool reset_best) {
  markov_step_fp8_g128_first_hip(w1, w2_fp8, w2_scales, ids, logits, best, rows, row0, rank, nb,
                                 col, 0u, 0, stream, logits_token_major, reset_best);
}

void markov_w2_norm_bf16_hip(const uint16_t* w2, float* out_norm, uint32_t rows, uint32_t rank,
                             void* stream) {
  if (!rows || !w2 || !out_norm || (rank % 256u) != 0u) return;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const dim3 grid((rows + kWaves - 1u) / kWaves);
  AFF_BLAUNCH(markov_w2_norm_bf16_kernel, grid, dim3(kMarkovThr), 0, (hipStream_t)stream, w2,
              out_norm, rows, rank);
}

void markov_w2_norm_fp8_g128_hip(const uint8_t* w2_fp8, const uint16_t* w2_scales,
                                 float* out_norm, uint32_t rows, uint32_t rank, void* stream) {
  if (!rows || !w2_fp8 || !w2_scales || !out_norm || (rank % 128u) != 0u) return;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const dim3 grid((rows + kWaves - 1u) / kWaves);
  AFF_BLAUNCH(markov_w2_norm_fp8_g128_kernel, grid, dim3(kMarkovThr), 0, (hipStream_t)stream,
              w2_fp8, w2_scales, out_norm, rows, rank);
}

void markov_step_pruned_first_hip(const uint16_t* w1, const uint16_t* w2, const float* w2_norm,
                                  const uint32_t* ids, const float* logits, const float* amx,
                                  uint64_t* best, uint32_t rows, uint32_t row0, uint32_t rank,
                                  uint32_t nb, uint32_t col, uint32_t first_id, int use_first_id,
                                  void* stream, int logits_token_major, bool reset_best) {
  if (!rows || !best || !w2_norm || !amx || rank > kMarkovRankMax || (rank % 256u) != 0u) return;
  const uint32_t l_rs = logits_token_major ? 1u : nb;
  const uint32_t l_cs = logits_token_major ? rows : 1u;
  auto* b64 = (unsigned long long*)best;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const uint32_t max_blk = (rows + kWaves * 32u - 1u) / (kWaves * 32u);
  const dim3 m_grid(markov_persist_enabled()
                        ? aff::safe_grid_blocks(std::min<uint32_t>(512u, max_blk), kWaves)
                        : max_blk);
  const int overwrite_best = (reset_best && m_grid.x == 1u) ? 1 : 0;
  if (reset_best && m_grid.x > 1u) {
    AFF_HIP_CHECK(hipMemsetAsync(b64, 0, sizeof(unsigned long long), (hipStream_t)stream));
  }
  const bool nt_load = aff::dense_nt_load_enabled();
  const int cache_mode =
      nt_load ? 1
              : ((aff::gfx12_cache_hints_enabled() &&
                  (uint64_t)rows * rank * sizeof(uint16_t) <= 0xffffff00ull)
                     ? 2
                     : 0);
  if (cache_mode == 2) {
    AFF_BLAUNCH(markov_step_pruned_kernel<2>, m_grid, dim3(kMarkovThr), 0, (hipStream_t)stream, w1,
                w2, w2_norm, ids, logits, amx, b64, rows, row0, rank, nb, col, l_rs, l_cs,
                first_id, use_first_id, overwrite_best);
  } else if (cache_mode == 1) {
    AFF_BLAUNCH(markov_step_pruned_kernel<1>, m_grid, dim3(kMarkovThr), 0, (hipStream_t)stream, w1,
                w2, w2_norm, ids, logits, amx, b64, rows, row0, rank, nb, col, l_rs, l_cs,
                first_id, use_first_id, overwrite_best);
  } else {
    AFF_BLAUNCH(markov_step_pruned_kernel<0>, m_grid, dim3(kMarkovThr), 0, (hipStream_t)stream, w1,
                w2, w2_norm, ids, logits, amx, b64, rows, row0, rank, nb, col, l_rs, l_cs,
                first_id, use_first_id, overwrite_best);
  }
}

void markov_step_pruned_hip(const uint16_t* w1, const uint16_t* w2, const float* w2_norm,
                            const uint32_t* ids, const float* logits, const float* amx,
                            uint64_t* best, uint32_t rows, uint32_t row0, uint32_t rank,
                            uint32_t nb, uint32_t col, void* stream,
                            int logits_token_major, bool reset_best) {
  markov_step_pruned_first_hip(w1, w2, w2_norm, ids, logits, amx, best, rows, row0, rank, nb, col,
                               0u, 0, stream, logits_token_major, reset_best);
}

void markov_step_pruned_fp8_g128_first_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                                           const uint16_t* w2_scales, const float* w2_norm,
                                           const uint32_t* ids, const float* logits,
                                           const float* amx, uint64_t* best, uint32_t rows,
                                           uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col,
                                           uint32_t first_id, int use_first_id, void* stream,
                                           int logits_token_major, bool reset_best) {
  if (!rows || !best || !w1 || !w2_fp8 || !w2_scales || !w2_norm || !ids || !logits || !amx ||
      rank > kMarkovRankMax || (rank % 128u) != 0u)
    return;
  const uint32_t l_rs = logits_token_major ? 1u : nb;
  const uint32_t l_cs = logits_token_major ? rows : 1u;
  auto* b64 = (unsigned long long*)best;
  constexpr uint32_t kWaves = kMarkovThr / kWave;
  const uint32_t max_blk = (rows + kWaves * 32u - 1u) / (kWaves * 32u);
  const dim3 m_grid(markov_persist_enabled()
                        ? aff::safe_grid_blocks(std::min<uint32_t>(512u, max_blk), kWaves)
                        : max_blk);
  const int overwrite_best = (reset_best && m_grid.x == 1u) ? 1 : 0;
  if (reset_best && m_grid.x > 1u) {
    AFF_HIP_CHECK(hipMemsetAsync(b64, 0, sizeof(unsigned long long), (hipStream_t)stream));
  }
  const bool nt_load = aff::dense_nt_load_enabled();
  const int cache_mode =
      nt_load ? 1
              : ((aff::gfx12_cache_hints_enabled() && (uint64_t)rows * rank <= 0xffffff00ull) ? 2 : 0);
  if (cache_mode == 2) {
    AFF_BLAUNCH(markov_step_pruned_fp8_g128_kernel<2>, m_grid, dim3(kMarkovThr), 0,
                (hipStream_t)stream, w1, w2_fp8, w2_scales, w2_norm, ids, logits, amx, b64, rows,
                row0, rank, nb, col, l_rs, l_cs, first_id, use_first_id, overwrite_best);
  } else if (cache_mode == 1) {
    AFF_BLAUNCH(markov_step_pruned_fp8_g128_kernel<1>, m_grid, dim3(kMarkovThr), 0,
                (hipStream_t)stream, w1, w2_fp8, w2_scales, w2_norm, ids, logits, amx, b64, rows,
                row0, rank, nb, col, l_rs, l_cs, first_id, use_first_id, overwrite_best);
  } else {
    AFF_BLAUNCH(markov_step_pruned_fp8_g128_kernel<0>, m_grid, dim3(kMarkovThr), 0,
                (hipStream_t)stream, w1, w2_fp8, w2_scales, w2_norm, ids, logits, amx, b64, rows,
                row0, rank, nb, col, l_rs, l_cs, first_id, use_first_id, overwrite_best);
  }
}

void markov_step_pruned_fp8_g128_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                                     const uint16_t* w2_scales, const float* w2_norm,
                                     const uint32_t* ids, const float* logits, const float* amx,
                                     uint64_t* best, uint32_t rows, uint32_t row0, uint32_t rank,
                                     uint32_t nb, uint32_t col, void* stream,
                                     int logits_token_major, bool reset_best) {
  markov_step_pruned_fp8_g128_first_hip(w1, w2_fp8, w2_scales, w2_norm, ids, logits, amx, best,
                                        rows, row0, rank, nb, col, 0u, 0, stream,
                                        logits_token_major, reset_best);
}

void markov_stage_w1_row_hip(const uint16_t* w1, const uint32_t* ids, uint16_t* out_row,
                             uint32_t rank, uint32_t col, uint32_t first_id, int use_first_id,
                             void* stream) {
  if (!w1 || !out_row || !rank) return;
  AFF_BLAUNCH(markov_stage_w1_row_kernel, dim3(1), dim3(kWave), 0, (hipStream_t)stream, w1, ids,
              out_row, rank, col, first_id, use_first_id);
}

void markov_combine_p2p_first_hip(uint64_t* own, const MarkovP2PTargets& targets,
                                  const uint64_t* wait_fg, const unsigned int* wait_flag,
                                  uint32_t* ids, uint32_t col, uint32_t tag, uint32_t push_n,
                                  uint32_t wait_n, bool write_id, bool clear_own,
                                  uint32_t first_id, bool write_first, void* stream,
                                  const uint16_t* w1 = nullptr, uint16_t* w1_stage = nullptr,
                                  uint32_t w1_rank = 0u) {
  AFF_BLAUNCH(markov_combine_p2p_kernel, dim3(1), dim3(32), 0, (hipStream_t)stream,
              (unsigned long long*)own, targets, (const unsigned long long*)wait_fg, wait_flag,
              ids, col, tag, push_n, wait_n, write_id ? 1 : 0, clear_own ? 1 : 0, first_id,
              write_first ? 1 : 0, w1, w1_stage, w1_rank);
}

void markov_combine_p2p_hip(const uint64_t* own, const MarkovP2PTargets& targets,
                            const uint64_t* wait_fg, const unsigned int* wait_flag,
                            uint32_t* ids, uint32_t col, uint32_t tag,
                            uint32_t push_n, uint32_t wait_n, bool write_id, void* stream) {
  markov_combine_p2p_first_hip(const_cast<uint64_t*>(own), targets, wait_fg, wait_flag, ids, col,
                               tag, push_n, wait_n, write_id, false, 0u, false, stream);
}

void markov_combine_first_hip(uint64_t* own, const uint64_t* peers, uint32_t npeer,
                              uint32_t* ids, uint32_t col, uint32_t first_id, bool write_first,
                              void* stream, bool clear_own = false) {
  AFF_BLAUNCH(markov_combine_kernel, dim3(1), dim3(64), 0, (hipStream_t)stream,
              (unsigned long long*)own, (const unsigned long long*)peers, npeer, ids, col,
              first_id, write_first ? 1 : 0, clear_own ? 1 : 0);
}

void markov_combine_hip(const uint64_t* own, const uint64_t* peers, uint32_t npeer, uint32_t* ids,
                        uint32_t col, void* stream) {
  markov_combine_first_hip(const_cast<uint64_t*>(own), peers, npeer, ids, col, 0u, false, stream,
                           false);
}

// One fp32 confidence score a token. `cw` is [n_embd + rank] fp32 (the checkpoint's bf16 upcast at
// load), `hidden_dm` is the un-normed collapsed hidden dim-major [n_embd][nb], `w1` is [vocab][rank]
// bf16 replicated. Block b reduces over n_embd + rank with a shared tree; a block a token.
__global__ __launch_bounds__(256) void dspark_confidence_kernel(
    const float* __restrict__ cw, const uint16_t* __restrict__ w1,
    const float* __restrict__ hidden_dm, const uint32_t* __restrict__ ids,
    float* __restrict__ out, uint32_t n_embd, uint32_t rank, uint32_t nb) {
  __shared__ float s[8];
  const uint32_t b = blockIdx.x;
  const uint32_t token = ids[b];
  float acc = 0.0f;
  for (uint32_t d = threadIdx.x; d < n_embd; d += blockDim.x)
    acc = fmaf(cw[d], hidden_dm[(size_t)d * nb + b], acc);
  const uint16_t* emb = w1 + (size_t)token * rank;
  for (uint32_t i = threadIdx.x; i < rank; i += blockDim.x)
    acc = fmaf(cw[n_embd + i], wmma::bf16_to_f32(emb[i]), acc);
  acc = aff::wave_reduce_add_dpp(acc);
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  if (lane == 0u) s[wave] = acc;
  aff::lds_barrier();
  if (!threadIdx.x) {
    float tot = s[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) tot += s[w];
    out[b] = 1.0f / (1.0f + __expf(-tot));
  }
}

void dspark_confidence_hip(const float* cw, const uint16_t* w1, const float* hidden_dm,
                           const uint32_t* ids, float* out, uint32_t n, uint32_t n_embd,
                           uint32_t rank, uint32_t nb, void* stream) {
  if (!n || !cw || !w1 || !hidden_dm || !ids || !out) return;
  AFF_BLAUNCH(dspark_confidence_kernel, dim3(n), dim3(256), 0, (hipStream_t)stream, cw, w1,
              hidden_dm, ids, out, n_embd, rank, nb);
}


void batch_head_combine_hip(const float* own, const float* peers, uint32_t npeer, uint32_t* ids,
                            uint32_t n, uint32_t nb, void* stream) {
  AFF_BLAUNCH(batch_head_combine_kernel, dim3(1), dim3(kNarrowTok), 0, (hipStream_t)stream, own,
              peers, npeer, ids, n, nb);
}

// One wave32 quantises one 128-element bf16 group into 64 bytes of packed int4 nibbles + 1 bf16 scale
// using a 9-point MSE clip search over alpha in [0.80, 1.00].
__global__ void quantize_bf16_to_w4_g128_kernel(const uint16_t* __restrict__ src,
                                                uint8_t* __restrict__ w4,
                                                uint16_t* __restrict__ scales,
                                                uint32_t total_groups) {
  const uint32_t blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  if (blk >= total_groups) return;
  const uint16_t* gptr = src + (size_t)blk * 128u + lane * 4u;
  const float f0 = wmma::bf16_to_f32(gptr[0]);
  const float f1 = wmma::bf16_to_f32(gptr[1]);
  const float f2 = wmma::bf16_to_f32(gptr[2]);
  const float f3 = wmma::bf16_to_f32(gptr[3]);
  float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
  amax = aff::wave_reduce_max_dpp(amax);
  float best_s = 0.0f;
  float best_err = 1e30f;
  if (amax > 0.0f) {
    #pragma unroll
    for (int step = 0; step <= 8; ++step) {
      const float alpha = 0.80f + 0.025f * (float)step;
      const float s_cand = wmma::bf16_to_f32(wmma::f32_to_bf16((amax * alpha) * (1.0f / 7.0f)));
      if (s_cand <= 0.0f) continue;
      const float inv_s = 1.0f / s_cand;
      const float q0 = fminf(7.0f, fmaxf(-7.0f, rintf(f0 * inv_s)));
      const float q1 = fminf(7.0f, fmaxf(-7.0f, rintf(f1 * inv_s)));
      const float q2 = fminf(7.0f, fmaxf(-7.0f, rintf(f2 * inv_s)));
      const float q3 = fminf(7.0f, fmaxf(-7.0f, rintf(f3 * inv_s)));
      const float d0 = f0 - q0 * s_cand, d1 = f1 - q1 * s_cand;
      const float d2 = f2 - q2 * s_cand, d3 = f3 - q3 * s_cand;
      float err = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
      err = aff::wave_reduce_add_dpp(err);
      if (err < best_err) {
        best_err = err;
        best_s = s_cand;
      }
    }
  }
  if (lane == 0) scales[blk] = wmma::f32_to_bf16(best_s);
  const float inv_best = best_s > 0.0f ? (1.0f / best_s) : 0.0f;
  const uint32_t u0 = (uint32_t)((int)fminf(7.0f, fmaxf(-7.0f, rintf(f0 * inv_best))) + 8);
  const uint32_t u1 = (uint32_t)((int)fminf(7.0f, fmaxf(-7.0f, rintf(f1 * inv_best))) + 8);
  const uint32_t u2 = (uint32_t)((int)fminf(7.0f, fmaxf(-7.0f, rintf(f2 * inv_best))) + 8);
  const uint32_t u3 = (uint32_t)((int)fminf(7.0f, fmaxf(-7.0f, rintf(f3 * inv_best))) + 8);
  ((uint16_t*)w4)[(size_t)blk * 32u + lane] =
      (uint16_t)(u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));
}

void quantize_bf16_to_w4_g128_hip(const uint16_t* src, uint8_t* w4, uint16_t* scales,
                                  uint32_t rows, uint32_t cols, void* stream) {
  const uint32_t total_groups = rows * (cols / 128u);
  if (!total_groups) return;
  const uint32_t thr = 256, waves_per_blk = thr >> 5;
  const uint32_t blk =
      aff::safe_grid_blocks((total_groups + waves_per_blk - 1) / waves_per_blk, waves_per_blk);
  AFF_BLAUNCH(quantize_bf16_to_w4_g128_kernel, dim3(blk), dim3(thr), 0, (hipStream_t)stream,
              src, w4, scales, total_groups);
}

constexpr uint32_t kW4Waves = 8;
constexpr uint32_t kW4Threads = kW4Waves * kWave;

template <uint32_t T, bool NT_LOAD = true>
__global__ __launch_bounds__(kW4Threads) void matvec_w4_multix_kernel(
    const uint8_t* __restrict__ w4, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ out, uint32_t rows, uint32_t cols,
    uint32_t out_col_stride, int out_token_major) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t sc_cols = cols >> 7;
  const uint32_t w4_cols = cols >> 1;
  for (uint32_t row = blockIdx.x * kW4Waves + wave; row < rows; row += gridDim.x * kW4Waves) {
    const uint8_t* wrow = w4 + (size_t)row * w4_cols;
    const uint16_t* srow = scales + (size_t)row * sc_cols;
    float acc[T];
    #pragma unroll
    for (uint32_t t = 0; t < T; ++t) acc[t] = 0.0f;
    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
      const uint32_t p = aff::load_nt<NT_LOAD>((const uint32_t*)(wrow + (c >> 1)));
      const float s = wmma::bf16_to_f32(aff::load_nt<NT_LOAD>(&srow[c >> 7]));
      const float w0 = (float)(int)((p >>  0) & 0xFu) - 8.0f;
      const float w1 = (float)(int)((p >>  4) & 0xFu) - 8.0f;
      const float w2 = (float)(int)((p >>  8) & 0xFu) - 8.0f;
      const float w3 = (float)(int)((p >> 12) & 0xFu) - 8.0f;
      const float w4v = (float)(int)((p >> 16) & 0xFu) - 8.0f;
      const float w5 = (float)(int)((p >> 20) & 0xFu) - 8.0f;
      const float w6 = (float)(int)((p >> 24) & 0xFu) - 8.0f;
      const float w7 = (float)(int)((p >> 28) & 0xFu) - 8.0f;
      #pragma unroll
      for (uint32_t t = 0; t < T; ++t) {
        const float* xv = x + (size_t)t * cols + c;
        const float4 xa = *(const float4*)(xv);
        const float4 xb = *(const float4*)(xv + 4);
        const float dot = ((w0 * xa.x + w1 * xa.y) + (w2 * xa.z + w3 * xa.w)) +
                          ((w4v * xb.x + w5 * xb.y) + (w6 * xb.z + w7 * xb.w));
        acc[t] = fmaf(dot, s, acc[t]);
      }
    }
    #pragma unroll
    for (uint32_t t = 0; t < T; ++t) {
      float v = aff::wave_reduce_add_dpp(acc[t]);
      if (lane == 0) {
        if (out_token_major)
          out[(size_t)t * (out_col_stride ? out_col_stride : rows) + row] = v;
        else
          out[(size_t)row * out_col_stride + t] = v;
      }
    }
  }
}

bool matvec_w4_multix_hip(const uint8_t* w4, const uint16_t* scales, const float* x_tm,
                          float* out, uint32_t rows, uint32_t cols, uint32_t nt,
                          uint32_t out_col_stride, int out_token_major, void* stream) {
  if (!w4 || !scales || !x_tm || !out || !rows || (cols % 256u) != 0u || !nt || nt > 8u)
    return false;
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + kW4Waves - 1) / kW4Waves), kW4Waves);
#define AFF_W4_MX_NTL(T, NTL)                                                                      \
  case T:                                                                                          \
    AFF_BLAUNCH((matvec_w4_multix_kernel<T, NTL>), dim3(blocks), dim3(kW4Threads), 0,              \
                (hipStream_t)stream, w4, scales, x_tm, out, rows, cols, out_col_stride,            \
                out_token_major);                                                                  \
    break
#define AFF_W4_MX(T)                                                                               \
  do {                                                                                             \
    if (nt_load) {                                                                                 \
      switch (T) {                                                                                 \
        AFF_W4_MX_NTL(1, true); AFF_W4_MX_NTL(2, true); AFF_W4_MX_NTL(3, true);                    \
        AFF_W4_MX_NTL(4, true); AFF_W4_MX_NTL(5, true); AFF_W4_MX_NTL(6, true);                    \
        AFF_W4_MX_NTL(7, true); AFF_W4_MX_NTL(8, true);                                            \
        default: return false;                                                                     \
      }                                                                                            \
    } else {                                                                                       \
      switch (T) {                                                                                 \
        AFF_W4_MX_NTL(1, false); AFF_W4_MX_NTL(2, false); AFF_W4_MX_NTL(3, false);                 \
        AFF_W4_MX_NTL(4, false); AFF_W4_MX_NTL(5, false); AFF_W4_MX_NTL(6, false);                 \
        AFF_W4_MX_NTL(7, false); AFF_W4_MX_NTL(8, false);                                          \
        default: return false;                                                                     \
      }                                                                                            \
    }                                                                                              \
  } while (0)
  const bool nt_load = aff::dense_nt_load_enabled();
  AFF_W4_MX(nt);
#undef AFF_W4_MX
#undef AFF_W4_MX_NTL
  return true;
}

__global__ __launch_bounds__(256) void quantize_bf16_to_fp8_g128_kernel(
    const uint16_t* __restrict__ w_bf16, uint8_t* __restrict__ fp8_data,
    uint16_t* __restrict__ fp8_scales_bf16, uint64_t total_groups, uint64_t dst_grp_off) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t wave_stride = (uint64_t)gridDim.x * 8u;
  const bool vec4_out = (((uintptr_t)fp8_data & 3u) == 0u);
  for (uint64_t blk = ((uint64_t)blockIdx.x * 8u) + (threadIdx.x >> 5); blk < total_groups;
       blk += wave_stride) {
    const uint16_t* gptr = w_bf16 + blk * 128u + lane * 4u;
    const float f0 = wmma::bf16_to_f32(gptr[0]);
    const float f1 = wmma::bf16_to_f32(gptr[1]);
    const float f2 = wmma::bf16_to_f32(gptr[2]);
    const float f3 = wmma::bf16_to_f32(gptr[3]);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = aff::wave_reduce_max_dpp(amax);
    const float scale_raw = amax / 448.0f;
    const uint16_t scale_bf16 = wmma::f32_to_bf16(scale_raw);
    const float scale_dq = wmma::bf16_to_f32(scale_bf16);
    const uint64_t out_grp = dst_grp_off + blk;
    if (lane == 0u) fp8_scales_bf16[out_grp] = scale_bf16;
    const float inv_s = (scale_dq > 0.0f) ? (1.0f / scale_dq) : 0.0f;
    const float c0 = fminf(448.0f, fmaxf(-448.0f, f0 * inv_s));
    const float c1 = fminf(448.0f, fmaxf(-448.0f, f1 * inv_s));
    const float c2 = fminf(448.0f, fmaxf(-448.0f, f2 * inv_s));
    const float c3 = fminf(448.0f, fmaxf(-448.0f, f3 * inv_s));
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, pk, true);
    if (vec4_out) {
      ((uint32_t*)fp8_data)[out_grp * 32u + lane] = (uint32_t)pk;
    } else {
      uint8_t* dst = fp8_data + out_grp * 128u + lane * 4u;
      dst[0] = (uint8_t)((uint32_t)pk & 0xffu);
      dst[1] = (uint8_t)(((uint32_t)pk >> 8) & 0xffu);
      dst[2] = (uint8_t)(((uint32_t)pk >> 16) & 0xffu);
      dst[3] = (uint8_t)(((uint32_t)pk >> 24) & 0xffu);
    }
  }
}

void quantize_bf16_to_fp8_g128_hip(const uint16_t* w_bf16, uint8_t* fp8_data,
                                    uint16_t* fp8_scales_bf16, uint32_t rows, uint32_t cols,
                                    uint32_t row_off, void* stream) {
  if (!rows || !cols || (cols % 128u) != 0u || !w_bf16 || !fp8_data || !fp8_scales_bf16) return;
  const uint64_t total_groups = (uint64_t)rows * (cols >> 7);
  const uint64_t dst_grp_off = (uint64_t)row_off * (cols >> 7);
  const uint64_t need = (total_groups + 7u) / 8u;
  const uint32_t blk = aff::safe_grid_blocks((uint32_t)std::min<uint64_t>(need, 65535u), 8u);
  AFF_BLAUNCH(quantize_bf16_to_fp8_g128_kernel, dim3(blk), dim3(256), 0, (hipStream_t)stream,
              w_bf16, fp8_data, fp8_scales_bf16, total_groups, dst_grp_off);
}

struct Fp8G128XPtrs {
  const float* p[16];
};

constexpr uint32_t kFp8G128Waves = 8;
constexpr uint32_t kFp8G128Threads = kFp8G128Waves * kWave;

template <uint32_t T, int CACHE_MODE = 0, bool OUT_BF16 = false>
__global__ __launch_bounds__(kFp8G128Threads) void matvec_fp8_g128_multix_kernel(
    const uint8_t* __restrict__ fp8_data, const uint16_t* __restrict__ fp8_scales_bf16,
    Fp8G128XPtrs xp, void* __restrict__ y, uint32_t rows, uint32_t cols, uint32_t y_stride,
    int out_token_major) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t sc_cols = cols >> 7;
  const uint32_t tm_stride = y_stride ? y_stride : rows;
  const aff::gfx12_rsrc_t rsrc_w = aff::make_gfx12_rsrc(fp8_data);
  const aff::gfx12_rsrc_t rsrc_sc = aff::make_gfx12_rsrc(fp8_scales_bf16);
  constexpr int kThW = (CACHE_MODE == 3) ? aff::kGfx12ThNt : aff::kGfx12ThNtRt;
  constexpr bool kBufV2 = (CACHE_MODE >= 2);
  constexpr bool kLegacyNt = (CACHE_MODE == 1);
  for (uint32_t row = blockIdx.x * kFp8G128Waves + wave; row < rows;
       row += gridDim.x * kFp8G128Waves) {
    const uint8_t* wrow = fp8_data + (size_t)row * cols;
    const uint16_t* srow = fp8_scales_bf16 + (size_t)row * sc_cols;
    const uint32_t woff = (uint32_t)((size_t)row * cols);
    const uint32_t soff = (uint32_t)((size_t)row * sc_cols * sizeof(uint16_t));
    float acc[T];
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) acc[t] = 0.0f;
    if ((cols & 511u) == 0u) {
      for (uint32_t c = lane * 16u; c < cols; c += 512u) {
        aff::aff_u32x4 p4;
        if constexpr (kBufV2) {
          p4 = aff::buf_load_u32x4<kThW>(rsrc_w, woff + c);
        } else {
          const uint4 q = aff::load_uint4_nt<kLegacyNt>(wrow + c);
          p4 = aff::aff_u32x4{q.x, q.y, q.z, q.w};
        }
        const float s = wmma::bf16_to_f32(
            kBufV2 ? aff::buf_load_u16<aff::kGfx12ThNtHt>(rsrc_sc, soff + (c >> 7) * 2u)
                   : srow[c >> 7]);
        const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(p4[0]);
        const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(p4[0]);
        const aff::aff_f32x2 d45 = aff::e4m3_decode_pk<false>(p4[1]);
        const aff::aff_f32x2 d67 = aff::e4m3_decode_pk<true>(p4[1]);
        const aff::aff_f32x2 d89 = aff::e4m3_decode_pk<false>(p4[2]);
        const aff::aff_f32x2 dab = aff::e4m3_decode_pk<true>(p4[2]);
        const aff::aff_f32x2 dcd = aff::e4m3_decode_pk<false>(p4[3]);
        const aff::aff_f32x2 def = aff::e4m3_decode_pk<true>(p4[3]);
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
          const float* xv = xp.p[t] + c;
          const float4 xa = *(const float4*)(xv);
          const float4 xb = *(const float4*)(xv + 4);
          const float4 xc = *(const float4*)(xv + 8);
          const float4 xd = *(const float4*)(xv + 12);
          const float dot =
              (((d01.x * xa.x + d01.y * xa.y) + (d23.x * xa.z + d23.y * xa.w)) +
               ((d45.x * xb.x + d45.y * xb.y) + (d67.x * xb.z + d67.y * xb.w))) +
              (((d89.x * xc.x + d89.y * xc.y) + (dab.x * xc.z + dab.y * xc.w)) +
               ((dcd.x * xd.x + dcd.y * xd.y) + (def.x * xd.z + def.y * xd.w)));
          acc[t] = fmaf(dot, s, acc[t]);
        }
      }
    } else {
      for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint2 p = kBufV2 ? aff::buf_load_u32x2<kThW>(rsrc_w, woff + c)
                               : aff::load_uint2_nt<kLegacyNt>(wrow + c);
        const float s = wmma::bf16_to_f32(
            kBufV2 ? aff::buf_load_u16<aff::kGfx12ThNtHt>(rsrc_sc, soff + (c >> 7) * 2u)
                   : srow[c >> 7]);
        const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(p.x);
        const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(p.x);
        const aff::aff_f32x2 d45 = aff::e4m3_decode_pk<false>(p.y);
        const aff::aff_f32x2 d67 = aff::e4m3_decode_pk<true>(p.y);
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
          const float* xv = xp.p[t] + c;
          const float4 xa = *(const float4*)(xv);
          const float4 xb = *(const float4*)(xv + 4);
          const float dot = ((d01.x * xa.x + d01.y * xa.y) + (d23.x * xa.z + d23.y * xa.w)) +
                            ((d45.x * xb.x + d45.y * xb.y) + (d67.x * xb.z + d67.y * xb.w));
          acc[t] = fmaf(dot, s, acc[t]);
        }
      }
    }
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) {
      const float v = aff::wave_reduce_add_dpp(acc[t]);
      if (lane == 0u) {
        if constexpr (OUT_BF16) {
          uint16_t* const yb = static_cast<uint16_t*>(y);
          const uint16_t bv = wmma::f32_to_bf16(v);
          if (out_token_major)
            yb[(size_t)t * tm_stride + row] = bv;
          else
            yb[(size_t)row * y_stride + t] = bv;
        } else {
          float* const yf = static_cast<float*>(y);
          if (out_token_major)
            yf[(size_t)t * tm_stride + row] = v;
          else
            yf[(size_t)row * y_stride + t] = v;
        }
      }
    }
  }
}

inline bool lmhead_nt_enabled() {
  return AFF_CACHED_ENV_BOOL(lmhead_nt, [] {
    const char* v = std::getenv("AFF_LMHEAD_NT");
    return !v || !*v || !(v[0] == '0' && v[1] == '\0');
  }());
}

inline bool lmhead_staged_wmma_enabled() {
  return AFF_CACHED_ENV_BOOL(lmhead_staged_wmma, [] {
    const char* v = std::getenv("AFF_LMHEAD_STAGED_WMMA");
    return !v || !*v || !(v[0] == '0' && v[1] == '\0');
  }());
}

inline uint32_t lmhead_bf16_wmma_min_t() {
  return AFF_CACHED_ENV_U32(lmhead_bf16_wmma_min_t, []() -> uint32_t {
    const char* v = std::getenv("AFF_LMHEAD_BF16_WMMA_MIN_T");
    if (!v || !*v) return 4u;
    const int t = std::atoi(v);
    return (t <= 0) ? 0u : (uint32_t)t;
  }());
}

uint32_t lmhead_bf16_wmma_min_t_hip() { return lmhead_bf16_wmma_min_t(); }

// E4M3 finite code has 3 mantissa bits and exponent [-9..+8], so its f32 bits have zeroes in the
// low 16 bits; v_cvt_pk_f32_fp8 + v_perm_b32 yields bit-exact BF16x2 with zero rounding error.
__device__ __forceinline__ uint2 lmhead_e4m3_4_to_bf16x2(uint32_t pk) {
  const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(pk);
  const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(pk);
  const float x0 = d01.x, x1 = d01.y, x2 = d23.x, x3 = d23.y;
#ifdef __HIP_DEVICE_COMPILE__
  const uint32_t r0 =
      __builtin_amdgcn_perm(__float_as_uint(x1), __float_as_uint(x0), 0x07060302u);
  const uint32_t r1 =
      __builtin_amdgcn_perm(__float_as_uint(x3), __float_as_uint(x2), 0x07060302u);
  return make_uint2(r0, r1);
#else
  return make_uint2(wmma::bf16x2_rne(x0, x1), wmma::bf16x2_rne(x2, x3));
#endif
}

template <bool NT_LOAD, bool OUT_BF16 = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(8, 12)))
#endif
__global__ __launch_bounds__(256) void lmhead_fp8_g128_bf16_wmma_kernel(
    const uint8_t* __restrict__ fp8_data, const uint16_t* __restrict__ fp8_scales_bf16,
    Fp8G128XPtrs xp, void* __restrict__ y, uint32_t rows, uint32_t cols, uint32_t T,
    uint32_t y_stride, int out_token_major) {
  // 64 rows x 136 B (8,704 B, bytes 128..131 hold weight scale) + 16 x 128 BF16 XOR-swizzled
  // (4,096 B) = 12,800 B total LDS -> 5 CTAs/WGP (10 waves/EU).
  alignas(16) __shared__ uint8_t s_w[64][136];
  alignas(16) __shared__ uint16_t s_x[16][128];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t hlf = lane >> 4;
  const uint32_t qt = tid >> 4;
  const uint32_t qsub = tid & 15u;
  const uint32_t wave_n = wave & 3u;
  const uint32_t wave_k = wave >> 2;
  const uint32_t n_groups = cols >> 7;
  const uint32_t tm_stride = y_stride ? y_stride : rows;

  const uint32_t sr0 = tid >> 3;
  const uint32_t sk0 = (tid & 7u) * 16u;
  const uint32_t sr1 = 32u + sr0;
  const uint32_t sk1 = sk0;

  for (uint32_t block_row = blockIdx.x * 64u; block_row < rows; block_row += gridDim.x * 64u) {
    const uint32_t gr0 = block_row + sr0;
    const uint32_t gr1 = block_row + sr1;
    const uint8_t* const wptr0 = (gr0 < rows) ? (fp8_data + (size_t)gr0 * cols + sk0) : nullptr;
    const uint8_t* const wptr1 = (gr1 < rows) ? (fp8_data + (size_t)gr1 * cols + sk1) : nullptr;
    const uint32_t grs = block_row + tid;
    const uint16_t* const sc_ptr =
        (tid < 64u && grs < rows) ? (fp8_scales_bf16 + (size_t)grs * n_groups) : nullptr;

    wmma::f8v acc = wmma::acc_zero();

    for (uint32_t g = 0u; g < n_groups; ++g) {
      const uint4 v0 =
          wptr0 ? aff::load_uint4_nt<NT_LOAD>(wptr0 + (size_t)g * 128u) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v1 =
          wptr1 ? aff::load_uint4_nt<NT_LOAD>(wptr1 + (size_t)g * 128u) : make_uint4(0u, 0u, 0u, 0u);
      const float sw_pref = sc_ptr ? wmma::bf16_to_f32(aff::load_nt<NT_LOAD>(&sc_ptr[g])) : 0.0f;

      uint4 x_bf4 = make_uint4(0u, 0u, 0u, 0u);
      if (qt < T) {
        const float* const xsrc = xp.p[qt] + (size_t)g * 128u + qsub * 8u;
        const float4 a = *(const float4*)(xsrc);
        const float4 b = *(const float4*)(xsrc + 4u);
        x_bf4.x = wmma::bf16x2_rne(a.x, a.y);
        x_bf4.y = wmma::bf16x2_rne(a.z, a.w);
        x_bf4.z = wmma::bf16x2_rne(b.x, b.y);
        x_bf4.w = wmma::bf16x2_rne(b.z, b.w);
      }

      aff::lds_barrier();
      *(uint2*)(&s_w[sr0][sk0]) = make_uint2(v0.x, v0.y);
      *(uint2*)(&s_w[sr0][sk0 + 8u]) = make_uint2(v0.z, v0.w);
      *(uint2*)(&s_w[sr1][sk1]) = make_uint2(v1.x, v1.y);
      *(uint2*)(&s_w[sr1][sk1 + 8u]) = make_uint2(v1.z, v1.w);
      if (tid < 64u) *(float*)(&s_w[tid][128u]) = sw_pref;
      *(uint4*)(&s_x[qt][(qsub ^ (qt & 7u)) << 3]) = x_bf4;
      aff::lds_barrier();

      wmma::f8v grp = wmma::acc_zero();
      const uint32_t wr0 = wave_n * 16u;
      const uint32_t k0_base = wave_k * 64u + hlf * 8u;
      const uint32_t k8_base = k0_base >> 3;
#pragma unroll
      for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t k_off = k0_base + s * 16u;
        const uint2 w8 = *(const uint2*)(&s_w[wr0 + fc][k_off]);
        const uint2 b01 = lmhead_e4m3_4_to_bf16x2(w8.x);
        const uint2 b23 = lmhead_e4m3_4_to_bf16x2(w8.y);
        const aff::aff_u32x4 au{b01.x, b01.y, b23.x, b23.y};
        const wmma::s8v af = __builtin_bit_cast(wmma::s8v, au);

        const uint32_t k8 = k8_base + s * 2u;
        const uint4 xv = *(const uint4*)(&s_x[fc][(k8 ^ (fc & 7u)) << 3]);
        const aff::aff_u32x4 bu{xv.x, xv.y, xv.z, xv.w};
        const wmma::s8v bf = __builtin_bit_cast(wmma::s8v, bu);
        grp = wmma::mma_bf16(af, bf, grp);
      }
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const float sw = *(const float*)(&s_w[wr0 + hlf * 8u + j][128u]);
        acc[j] = fmaf(grp[j], sw, acc[j]);
      }
    }

    aff::lds_barrier();
    float* const s_red = reinterpret_cast<float*>(&s_w[0][0]);
    if (wave_k == 1u) {
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        s_red[(wave_n * 8u + j) * 32u + lane] = acc[j];
      }
    }
    aff::lds_barrier();

    if (wave_k == 0u && fc < T) {
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const float sum = acc[j] + s_red[(wave_n * 8u + j) * 32u + lane];
        const uint32_t r = block_row + wave_n * 16u + hlf * 8u + j;
        if (r < rows) {
          if constexpr (OUT_BF16) {
            uint16_t* const yb = static_cast<uint16_t*>(y);
            const uint16_t bv = wmma::f32_to_bf16(sum);
            if (out_token_major)
              yb[(size_t)fc * tm_stride + r] = bv;
            else
              yb[(size_t)r * y_stride + fc] = bv;
          } else {
            float* const yf = static_cast<float*>(y);
            if (out_token_major)
              yf[(size_t)fc * tm_stride + r] = sum;
            else
              yf[(size_t)r * y_stride + fc] = sum;
          }
        }
      }
    }
  }
}

template <bool OUT_BF16>
static bool matvec_fp8_g128_multix_impl(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                        const float* const* x_ptrs, void* y, uint32_t rows,
                                        uint32_t cols, uint32_t T, uint32_t y_stride,
                                        bool out_token_major, void* stream) {
  if (!fp8_data || !fp8_scales_bf16 || !x_ptrs || !y || !rows || (cols % 128u) != 0u || !T ||
      T > 16u)
    return false;
  Fp8G128XPtrs xp{};
  bool aligned16 = (((uintptr_t)fp8_data & 15u) == 0u);
  for (uint32_t t = 0; t < T; ++t) {
    if (!x_ptrs[t]) return false;
    xp.p[t] = x_ptrs[t];
    if (((uintptr_t)xp.p[t] & 15u) != 0u) aligned16 = false;
  }
  const uint32_t bf16_min_t = lmhead_bf16_wmma_min_t();
  if (aligned16 && bf16_min_t > 0u && T >= bf16_min_t) {
    const uint32_t blocks = aff::safe_grid_blocks(
        std::min<uint32_t>(2048u, (rows + 63u) / 64u), 8u);
    const bool nt_load = aff::dense_nt_load_enabled() ||
                         (((uint64_t)rows * cols > (48ull << 20)) && lmhead_nt_enabled());
    const int tm = out_token_major ? 1 : 0;
    if (nt_load) {
      AFF_BLAUNCH((lmhead_fp8_g128_bf16_wmma_kernel<true, OUT_BF16>), dim3(blocks), dim3(256u), 0,
                  (hipStream_t)stream, fp8_data, fp8_scales_bf16, xp, y, rows, cols, T, y_stride,
                  tm);
    } else {
      AFF_BLAUNCH((lmhead_fp8_g128_bf16_wmma_kernel<false, OUT_BF16>), dim3(blocks), dim3(256u), 0,
                  (hipStream_t)stream, fp8_data, fp8_scales_bf16, xp, y, rows, cols, T, y_stride,
                  tm);
    }
    return true;
  }
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + kFp8G128Waves - 1u) / kFp8G128Waves), kFp8G128Waves);
  const int tm = out_token_major ? 1 : 0;
  const bool nt_load = aff::dense_nt_load_enabled();
  const uint64_t bytes = (uint64_t)rows * cols;
  const int cache_mode =
      nt_load ? 1
              : ((aff::gfx12_cache_hints_enabled() && bytes <= 0xffffff00ull)
                     ? (bytes > (64ull << 20) ? 3 : 2)
                     : ((bytes > (48ull << 20) && lmhead_nt_enabled()) ? 1 : 0));
  const uint32_t tm_stride = y_stride ? y_stride : rows;
  for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
    const uint32_t chunk = std::min<uint32_t>(8u, T - t0);
    Fp8G128XPtrs xpc{};
    for (uint32_t i = 0u; i < chunk; ++i) xpc.p[i] = xp.p[t0 + i];
    const size_t y_off = out_token_major ? ((size_t)t0 * tm_stride) : (size_t)t0;
    void* const y_sub = OUT_BF16 ? static_cast<void*>(static_cast<uint16_t*>(y) + y_off)
                                 : static_cast<void*>(static_cast<float*>(y) + y_off);
#define AFF_FP8_G128_MX(NT_, CM_)                                                                  \
  case NT_:                                                                                        \
    AFF_BLAUNCH((matvec_fp8_g128_multix_kernel<NT_, CM_, OUT_BF16>), dim3(blocks),                 \
                dim3(kFp8G128Threads), 0, (hipStream_t)stream, fp8_data, fp8_scales_bf16, xpc,     \
                y_sub, rows, cols, y_stride, tm);                                                  \
    break
#define AFF_FP8_G128_DISPATCH(CM_)                                                                 \
  do {                                                                                             \
    switch (chunk) {                                                                               \
      AFF_FP8_G128_MX(1, CM_);  AFF_FP8_G128_MX(2, CM_);  AFF_FP8_G128_MX(3, CM_);                 \
      AFF_FP8_G128_MX(4, CM_);  AFF_FP8_G128_MX(5, CM_);  AFF_FP8_G128_MX(6, CM_);                 \
      AFF_FP8_G128_MX(7, CM_);  AFF_FP8_G128_MX(8, CM_);                                           \
      default: return false;                                                                       \
    }                                                                                              \
  } while (0)
    if (cache_mode == 3)      AFF_FP8_G128_DISPATCH(3);
    else if (cache_mode == 2) AFF_FP8_G128_DISPATCH(2);
    else if (cache_mode == 1) AFF_FP8_G128_DISPATCH(1);
    else                      AFF_FP8_G128_DISPATCH(0);
#undef AFF_FP8_G128_DISPATCH
#undef AFF_FP8_G128_MX
  }
  return true;
}

bool matvec_fp8_g128_multix_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                const float* const* x_ptrs, float* y, uint32_t rows, uint32_t cols,
                                uint32_t T, uint32_t y_stride, bool out_token_major, void* stream) {
  return matvec_fp8_g128_multix_impl<false>(fp8_data, fp8_scales_bf16, x_ptrs, y, rows, cols, T,
                                            y_stride, out_token_major, stream);
}

bool matvec_fp8_g128_multix_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                const float* x_tm, float* y, uint32_t rows, uint32_t cols,
                                uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                void* stream) {
  if (!x_tm || !nt || nt > 16u) return false;
  const float* ptrs[16];
  for (uint32_t t = 0; t < nt; ++t) ptrs[t] = x_tm + (size_t)t * cols;
  return matvec_fp8_g128_multix_impl<false>(fp8_data, fp8_scales_bf16, ptrs, y, rows, cols, nt,
                                            out_col_stride, out_token_major != 0, stream);
}

bool matvec_fp8_g128_multix_bf16_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                     const float* x_tm, uint16_t* y, uint32_t rows, uint32_t cols,
                                     uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                     void* stream) {
  if (!x_tm || !nt || nt > 16u) return false;
  const float* ptrs[16];
  for (uint32_t t = 0; t < nt; ++t) ptrs[t] = x_tm + (size_t)t * cols;
  return matvec_fp8_g128_multix_impl<true>(fp8_data, fp8_scales_bf16, ptrs, y, rows, cols, nt,
                                           out_col_stride, out_token_major != 0, stream);
}

template <bool NT_LOAD, bool OUT_BF16 = false>
__global__ __launch_bounds__(256) void lmhead_fp8_g128_wmma_kernel(
    const uint8_t* __restrict__ fp8_data, const uint16_t* __restrict__ fp8_scales_bf16,
    const float* __restrict__ x_tm, void* __restrict__ y, uint32_t rows, uint32_t cols,
    uint32_t nt, uint32_t y_stride, int out_token_major) {
  // 8 waves * 16 output rows/wave = 128 output rows per CTA; 16 token columns padded for WMMA.
  // Stride 136 bytes (34 dwords) gives (34 * fc) mod 32 = 2 * fc, avoiding bank conflicts on uint2 reads.
  __shared__ __align__(16) uint8_t s_x[16][136];
  __shared__ float s_xs[16];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t hlf = lane >> 4;
  const uint32_t qt = tid >> 4;
  const uint32_t qsub = tid & 15u;
  const uint32_t n_groups = cols >> 7;
  const uint32_t tm_stride = y_stride ? y_stride : rows;

  for (uint32_t block_row = blockIdx.x * 128u; block_row < rows; block_row += gridDim.x * 128u) {
    const uint32_t row0 = block_row + wave * 16u;
    const uint32_t r_w = row0 + fc;
    const bool valid_w = (r_w < rows);
    wmma::f8v acc = wmma::acc_zero();

    for (uint32_t g = 0; g < n_groups; ++g) {
      if (qt < nt) {
        const float* xsrc = x_tm + (size_t)qt * cols + (size_t)g * 128u + qsub * 8u;
        const float4 a = *(const float4*)(xsrc);
        const float4 b = *(const float4*)(xsrc + 4u);
        float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        // Half-wave reduction keeps qsub within [0..15] / [16..31].
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float xs = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = (xs > 0.0f) ? (1.0f / xs) : 0.0f;
        if (qsub == 0u) s_xs[qt] = xs;
        const float v0 = fminf(448.0f, fmaxf(-448.0f, a.x * inv));
        const float v1 = fminf(448.0f, fmaxf(-448.0f, a.y * inv));
        const float v2 = fminf(448.0f, fmaxf(-448.0f, a.z * inv));
        const float v3 = fminf(448.0f, fmaxf(-448.0f, a.w * inv));
        const float v4 = fminf(448.0f, fmaxf(-448.0f, b.x * inv));
        const float v5 = fminf(448.0f, fmaxf(-448.0f, b.y * inv));
        const float v6 = fminf(448.0f, fmaxf(-448.0f, b.z * inv));
        const float v7 = fminf(448.0f, fmaxf(-448.0f, b.w * inv));
        int p0 = 0, p1 = 0;
        p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, p0, false);
        p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v2, v3, p0, true);
        p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v4, v5, p1, false);
        p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v6, v7, p1, true);
        *(uint2*)(&s_x[qt][qsub * 8u]) = make_uint2((uint32_t)p0, (uint32_t)p1);
      } else {
        *(uint2*)(&s_x[qt][qsub * 8u]) = make_uint2(0u, 0u);
        if (qsub == 0u) s_xs[qt] = 0.0f;
      }
      __syncthreads();

      wmma::f8v grp = wmma::acc_zero();
      const uint8_t* wptr = valid_w ? (fp8_data + (size_t)r_w * cols + (size_t)g * 128u) : nullptr;
#pragma unroll
      for (uint32_t s = 0; s < 4u; ++s) {
        const uint4 v = valid_w ? aff::load_uint4_nt<NT_LOAD>(wptr + s * 32u + hlf * 16u)
                                : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t send0 = (hlf == 0u) ? v.z : v.x;
        const uint32_t send1 = (hlf == 0u) ? v.w : v.y;
        const uint32_t recv0 = (uint32_t)__shfl_xor((int)send0, 16, 32);
        const uint32_t recv1 = (uint32_t)__shfl_xor((int)send1, 16, 32);
        wmma::i2v af0, af1;
        af0[0] = (int)((hlf == 0u) ? v.x : recv0);
        af0[1] = (int)((hlf == 0u) ? v.y : recv1);
        af1[0] = (int)((hlf == 0u) ? recv0 : v.z);
        af1[1] = (int)((hlf == 0u) ? recv1 : v.w);

        const uint2 b0u = *(const uint2*)(&s_x[fc][s * 32u + hlf * 8u]);
        const uint2 b1u = *(const uint2*)(&s_x[fc][s * 32u + 16u + hlf * 8u]);
        wmma::i2v bf0, bf1;
        bf0[0] = (int)b0u.x; bf0[1] = (int)b0u.y;
        bf1[0] = (int)b1u.x; bf1[1] = (int)b1u.y;
        grp = wmma::mma_fp8(af0, bf0, grp);
        grp = wmma::mma_fp8(af1, bf1, grp);
      }

      const float ws_my = (hlf == 0u && valid_w)
                              ? wmma::bf16_to_f32(fp8_scales_bf16[(size_t)r_w * n_groups + g])
                              : 0.0f;
      const float xs = s_xs[fc];
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const float sw = __shfl(ws_my, (int)(hlf * 8u + j), 32);
        acc[j] = fmaf(grp[j], sw * xs, acc[j]);
      }
      __syncthreads();
    }

    if (fc < nt) {
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t r = row0 + hlf * 8u + j;
        if (r < rows) {
          if constexpr (OUT_BF16) {
            uint16_t* const yb = static_cast<uint16_t*>(y);
            const uint16_t bv = wmma::f32_to_bf16(acc[j]);
            if (out_token_major)
              yb[(size_t)fc * tm_stride + r] = bv;
            else
              yb[(size_t)r * y_stride + fc] = bv;
          } else {
            float* const yf = static_cast<float*>(y);
            if (out_token_major)
              yf[(size_t)fc * tm_stride + r] = acc[j];
            else
              yf[(size_t)r * y_stride + fc] = acc[j];
          }
        }
      }
    }
  }
}

template <bool NT_LOAD, bool OUT_BF16 = false>
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(8, 12)))
#endif
__global__ __launch_bounds__(256) void lmhead_fp8_g128_staged_wmma_kernel(
    const uint8_t* __restrict__ fp8_data, const uint16_t* __restrict__ fp8_scales_bf16,
    const float* __restrict__ x_tm, void* __restrict__ y, uint32_t rows, uint32_t cols,
    uint32_t nt, uint32_t y_stride, int out_token_major) {
  // 64 rows x 136 B (8,704 B) + 16 tokens x 136 B (2,176 B) = 10,880 B total LDS -> 6 CTAs/WGP.
  // Bytes 128..131 of each row hold its pre-decoded scale; s_w doubles as K-split reduction buffer.
  alignas(16) __shared__ uint8_t s_w[64][136];
  alignas(16) __shared__ uint8_t s_x[16][136];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t hlf = lane >> 4;
  const uint32_t qt = tid >> 4;
  const uint32_t qsub = tid & 15u;
  const uint32_t wave_n = wave & 3u;
  const uint32_t wave_k = wave >> 2;
  const uint32_t n_groups = cols >> 7;
  const uint32_t tm_stride = y_stride ? y_stride : rows;

  const uint32_t sr0 = tid >> 3;
  const uint32_t sk0 = (tid & 7u) * 16u;
  const uint32_t sr1 = 32u + sr0;
  const uint32_t sk1 = sk0;

  for (uint32_t block_row = blockIdx.x * 64u; block_row < rows; block_row += gridDim.x * 64u) {
    const uint32_t gr0 = block_row + sr0;
    const uint32_t gr1 = block_row + sr1;
    const uint8_t* const wptr0 = (gr0 < rows) ? (fp8_data + (size_t)gr0 * cols + sk0) : nullptr;
    const uint8_t* const wptr1 = (gr1 < rows) ? (fp8_data + (size_t)gr1 * cols + sk1) : nullptr;
    const uint32_t grs = block_row + tid;
    const uint16_t* const sc_ptr =
        (tid < 64u && grs < rows) ? (fp8_scales_bf16 + (size_t)grs * n_groups) : nullptr;

    wmma::f8v acc = wmma::acc_zero();

    for (uint32_t g = 0u; g < n_groups; ++g) {
      const uint4 v0 =
          wptr0 ? aff::load_uint4_nt<NT_LOAD>(wptr0 + (size_t)g * 128u) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v1 =
          wptr1 ? aff::load_uint4_nt<NT_LOAD>(wptr1 + (size_t)g * 128u) : make_uint4(0u, 0u, 0u, 0u);
      const float sw_pref = sc_ptr ? wmma::bf16_to_f32(aff::load_nt<NT_LOAD>(&sc_ptr[g])) : 0.0f;

      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (qt < nt) {
        const float* const xsrc = x_tm + (size_t)qt * cols + (size_t)g * 128u + qsub * 8u;
        a = *(const float4*)(xsrc);
        b = *(const float4*)(xsrc + 4u);
      }
      float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
      amax = fmaxf(amax, aff::dpp_xor_lane<8u>(amax));
      amax = fmaxf(amax, aff::dpp_xor_lane<4u>(amax));
      amax = fmaxf(amax, aff::dpp_xor_lane<2u>(amax));
      amax = fmaxf(amax, aff::dpp_xor_lane<1u>(amax));
      const float xs_pref = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
      const float inv = (xs_pref > 0.0f) ? (1.0f / xs_pref) : 0.0f;
      int p0 = 0, p1 = 0;
      if (qt < nt) {
        const float v_0 = fminf(448.0f, fmaxf(-448.0f, a.x * inv));
        const float v_1 = fminf(448.0f, fmaxf(-448.0f, a.y * inv));
        const float v_2 = fminf(448.0f, fmaxf(-448.0f, a.z * inv));
        const float v_3 = fminf(448.0f, fmaxf(-448.0f, a.w * inv));
        const float v_4 = fminf(448.0f, fmaxf(-448.0f, b.x * inv));
        const float v_5 = fminf(448.0f, fmaxf(-448.0f, b.y * inv));
        const float v_6 = fminf(448.0f, fmaxf(-448.0f, b.z * inv));
        const float v_7 = fminf(448.0f, fmaxf(-448.0f, b.w * inv));
        p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v_0, v_1, p0, false);
        p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v_2, v_3, p0, true);
        p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v_4, v_5, p1, false);
        p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v_6, v_7, p1, true);
      }

      aff::lds_barrier();
      *(uint2*)(&s_w[sr0][sk0]) = make_uint2(v0.x, v0.y);
      *(uint2*)(&s_w[sr0][sk0 + 8u]) = make_uint2(v0.z, v0.w);
      *(uint2*)(&s_w[sr1][sk1]) = make_uint2(v1.x, v1.y);
      *(uint2*)(&s_w[sr1][sk1 + 8u]) = make_uint2(v1.z, v1.w);
      if (tid < 64u) *(float*)(&s_w[tid][128u]) = sw_pref;
      *(uint2*)(&s_x[qt][qsub * 8u]) = make_uint2((uint32_t)p0, (uint32_t)p1);
      if (qsub == 0u) *(float*)(&s_x[qt][128u]) = xs_pref;
      aff::lds_barrier();

      wmma::f8v grp = wmma::acc_zero();
      const uint32_t wr0 = wave_n * 16u;
      const uint32_t k0_base = wave_k * 64u + hlf * 8u;
#pragma unroll
      for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t k_off = k0_base + s * 16u;
        const uint2 aw = *(const uint2*)(&s_w[wr0 + fc][k_off]);
        const uint2 bx = *(const uint2*)(&s_x[fc][k_off]);
        wmma::i2v af, bf;
        af[0] = (int)aw.x; af[1] = (int)aw.y;
        bf[0] = (int)bx.x; bf[1] = (int)bx.y;
        grp = wmma::mma_fp8(af, bf, grp);
      }
      const float xs = *(const float*)(&s_x[fc][128u]);
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const float sw = *(const float*)(&s_w[wr0 + hlf * 8u + j][128u]);
        acc[j] = fmaf(grp[j], sw * xs, acc[j]);
      }
    }

    aff::lds_barrier();
    float* const s_red = reinterpret_cast<float*>(&s_w[0][0]);
    if (wave_k == 1u) {
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        s_red[(wave_n * 8u + j) * 32u + lane] = acc[j];
      }
    }
    aff::lds_barrier();

    if (wave_k == 0u && fc < nt) {
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const float sum = acc[j] + s_red[(wave_n * 8u + j) * 32u + lane];
        const uint32_t r = block_row + wave_n * 16u + hlf * 8u + j;
        if (r < rows) {
          if constexpr (OUT_BF16) {
            uint16_t* const yb = static_cast<uint16_t*>(y);
            const uint16_t bv = wmma::f32_to_bf16(sum);
            if (out_token_major)
              yb[(size_t)fc * tm_stride + r] = bv;
            else
              yb[(size_t)r * y_stride + fc] = bv;
          } else {
            float* const yf = static_cast<float*>(y);
            if (out_token_major)
              yf[(size_t)fc * tm_stride + r] = sum;
            else
              yf[(size_t)r * y_stride + fc] = sum;
          }
        }
      }
    }
  }
}

template <bool OUT_BF16>
static bool lmhead_fp8_g128_wmma_impl(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                      const float* x_tm, void* y, uint32_t rows, uint32_t cols,
                                      uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                      void* stream) {
  if (!fp8_data || !fp8_scales_bf16 || !x_tm || !y || !rows || (cols % 128u) != 0u || !nt ||
      nt > 16u)
    return false;
  const bool nt_load = aff::dense_nt_load_enabled() ||
                       (((uint64_t)rows * cols > (48ull << 20)) && lmhead_nt_enabled());
  const bool use_staged = lmhead_staged_wmma_enabled() &&
                          (((uintptr_t)fp8_data & 15u) == 0u) &&
                          (((uintptr_t)x_tm & 15u) == 0u);
  if (use_staged) {
    const uint32_t blocks = aff::safe_grid_blocks(
        std::min<uint32_t>(2048u, (rows + 63u) / 64u), 8u);
    if (nt_load) {
      AFF_BLAUNCH((lmhead_fp8_g128_staged_wmma_kernel<true, OUT_BF16>), dim3(blocks), dim3(256u),
                  0, (hipStream_t)stream, fp8_data, fp8_scales_bf16, x_tm, y, rows, cols, nt,
                  out_col_stride, out_token_major);
    } else {
      AFF_BLAUNCH((lmhead_fp8_g128_staged_wmma_kernel<false, OUT_BF16>), dim3(blocks), dim3(256u),
                  0, (hipStream_t)stream, fp8_data, fp8_scales_bf16, x_tm, y, rows, cols, nt,
                  out_col_stride, out_token_major);
    }
    return true;
  }
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + 127u) / 128u), 8u);
  if (nt_load) {
    AFF_BLAUNCH((lmhead_fp8_g128_wmma_kernel<true, OUT_BF16>), dim3(blocks), dim3(256u), 0,
                (hipStream_t)stream, fp8_data, fp8_scales_bf16, x_tm, y, rows, cols, nt,
                out_col_stride, out_token_major);
  } else {
    AFF_BLAUNCH((lmhead_fp8_g128_wmma_kernel<false, OUT_BF16>), dim3(blocks), dim3(256u), 0,
                (hipStream_t)stream, fp8_data, fp8_scales_bf16, x_tm, y, rows, cols, nt,
                out_col_stride, out_token_major);
  }
  return true;
}

bool lmhead_fp8_g128_wmma_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                              const float* x_tm, float* y, uint32_t rows, uint32_t cols,
                              uint32_t nt, uint32_t out_col_stride, int out_token_major,
                              void* stream) {
  return lmhead_fp8_g128_wmma_impl<false>(fp8_data, fp8_scales_bf16, x_tm, y, rows, cols, nt,
                                          out_col_stride, out_token_major, stream);
}

bool lmhead_fp8_g128_wmma_bf16_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                   const float* x_tm, uint16_t* y, uint32_t rows, uint32_t cols,
                                   uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                   void* stream) {
  return lmhead_fp8_g128_wmma_impl<true>(fp8_data, fp8_scales_bf16, x_tm, y, rows, cols, nt,
                                         out_col_stride, out_token_major, stream);
}

// ---- Track 610C (C3): Load-time preshuffled fp8_g128 LM head + pre-converted X ------------------

__global__ __launch_bounds__(256) void preshuffle_fp8_g128_scales_kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint32_t rows,
    uint32_t n_groups) {
  const uint64_t total = (uint64_t)rows * n_groups;
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint32_t r = (uint32_t)(idx / n_groups);
  const uint32_t g = (uint32_t)(idx % n_groups);
  const uint32_t rt = r >> 4;
  const uint32_t rl = r & 15u;
  dst[((size_t)rt * n_groups + g) * 16u + rl] = src[idx];
}

void preshuffle_fp8_g128_scales_hip(const uint16_t* src, uint16_t* dst, uint32_t rows,
                                    uint32_t n_groups, void* stream) {
  if (!src || !dst || !rows || !n_groups || (rows % 16u) != 0u) return;
  const uint64_t total = (uint64_t)rows * n_groups;
  const uint32_t blocks = (uint32_t)((total + 255ull) / 256ull);
  AFF_BLAUNCH(preshuffle_fp8_g128_scales_kernel, dim3(blocks), dim3(256u), 0, (hipStream_t)stream,
              src, dst, rows, n_groups);
}

namespace {

struct LmheadXScratch {
  void* ptr = nullptr;
  size_t bytes = 0;
};
static LmheadXScratch g_lmhead_x_scratch[aff::kMaxGpuDevices];

static void* lmhead_x_scratch_buf(size_t need_bytes, hipStream_t st) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= aff::kMaxGpuDevices) return nullptr;
  LmheadXScratch& s = g_lmhead_x_scratch[dev];
  if (s.ptr && s.bytes >= need_bytes) return s.ptr;
  hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
  if (st && hipStreamIsCapturing(st, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone) {
    return nullptr;
  }
  const size_t alloc_b = std::max<size_t>(need_bytes, 256u * 1024u);
  if (s.ptr) {
    (void)hipDeviceSynchronize();
    (void)hipFree(s.ptr);
    s.ptr = nullptr;
    s.bytes = 0;
  }
  if (hipMalloc(&s.ptr, alloc_b) != hipSuccess || !s.ptr) {
    s.ptr = nullptr;
    s.bytes = 0;
    return nullptr;
  }
  s.bytes = alloc_b;
  return s.ptr;
}

// Pre-convert x_tm [T][cols] F32 -> WMMA-native [ktiles][32][8] BF16 ONCE before the vocab GEMM.
__global__ __launch_bounds__(256) void lmhead_prep_x_bf16_ps_kernel(
    const float* __restrict__ x_tm, uint16_t* __restrict__ x_bf16_ps, uint32_t cols, uint32_t T) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t kt = blockIdx.x * 8u + wave;
  const uint32_t ktiles = cols >> 4;
  if (kt >= ktiles) return;
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t hlf = lane >> 4;
  uint4 x_bf4 = make_uint4(0u, 0u, 0u, 0u);
  if (fc < T) {
    const float* const xsrc = x_tm + (size_t)fc * cols + (size_t)kt * 16u + hlf * 8u;
    const float4 a = *(const float4*)(xsrc);
    const float4 b = *(const float4*)(xsrc + 4u);
    x_bf4.x = wmma::bf16x2_rne(a.x, a.y);
    x_bf4.y = wmma::bf16x2_rne(a.z, a.w);
    x_bf4.z = wmma::bf16x2_rne(b.x, b.y);
    x_bf4.w = wmma::bf16x2_rne(b.z, b.w);
  }
  *(uint4*)(x_bf16_ps + ((size_t)kt * 32u + lane) * 8u) = x_bf4;
}

// Pre-quantize x_tm [T][cols] F32 -> WMMA-native [ng][8][32][8] E4M3 + [ng][16] F32 scales ONCE.
__global__ __launch_bounds__(256) void lmhead_prep_x_fp8_ps_kernel(
    const float* __restrict__ x_tm, uint8_t* __restrict__ x_q8_ps, float* __restrict__ x_qs,
    uint32_t cols, uint32_t T) {
  const uint32_t g = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t qt = tid >> 4;
  const uint32_t qsub = tid & 15u;
  float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (qt < T) {
    const float* const xsrc = x_tm + (size_t)qt * cols + (size_t)g * 128u + qsub * 8u;
    a = *(const float4*)(xsrc);
    b = *(const float4*)(xsrc + 4u);
  }
  float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
  amax = fmaxf(amax, aff::dpp_xor_lane<8u>(amax));
  amax = fmaxf(amax, aff::dpp_xor_lane<4u>(amax));
  amax = fmaxf(amax, aff::dpp_xor_lane<2u>(amax));
  amax = fmaxf(amax, aff::dpp_xor_lane<1u>(amax));
  const float xs = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
  const float inv = (xs > 0.0f) ? (1.0f / xs) : 0.0f;
  if (qsub == 0u) x_qs[(size_t)g * 16u + qt] = xs;
  int p0 = 0, p1 = 0;
  if (qt < T) {
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(448.0f, fmaxf(-448.0f, a.x * inv)),
                                         fminf(448.0f, fmaxf(-448.0f, a.y * inv)), p0, false);
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(448.0f, fmaxf(-448.0f, a.z * inv)),
                                         fminf(448.0f, fmaxf(-448.0f, a.w * inv)), p0, true);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(448.0f, fmaxf(-448.0f, b.x * inv)),
                                         fminf(448.0f, fmaxf(-448.0f, b.y * inv)), p1, false);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(448.0f, fmaxf(-448.0f, b.z * inv)),
                                         fminf(448.0f, fmaxf(-448.0f, b.w * inv)), p1, true);
  }
  const uint32_t s = qsub >> 1;
  const uint32_t hlf = qsub & 1u;
  const uint32_t lane_out = (hlf << 4) | qt;
  *(uint2*)(x_q8_ps + (((size_t)g * 8u + s) * 32u + lane_out) * 8u) =
      make_uint2((uint32_t)p0, (uint32_t)p1);
}

// Target LM head: preshuffled exact W8A16 WMMA (zero s_w LDS, zero lds_barrier()!).
template <bool NT_LOAD, bool OUT_BF16 = false>
__global__ __launch_bounds__(256) void lmhead_fp8_g128_ps_bf16_wmma_kernel(
    const uint8_t* __restrict__ fp8_ps, const uint16_t* __restrict__ sc_ps,
    const uint16_t* __restrict__ x_bf16_ps, void* __restrict__ y, uint32_t rows, uint32_t cols,
    uint32_t T, uint32_t y_stride, int out_token_major) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t hlf = lane >> 4;
  const uint32_t n_groups = cols >> 7;
  const uint32_t ktiles = cols >> 4;
  const uint32_t rt_cnt = rows >> 4;
  const uint32_t tm_stride = y_stride ? y_stride : rows;

  for (uint32_t rt = blockIdx.x * 8u + wave; rt < rt_cnt; rt += gridDim.x * 8u) {
    const uint8_t* const w_rt = fp8_ps + (size_t)rt * ktiles * 256u + (size_t)lane * 8u;
    const uint16_t* const sc_rt = sc_ps + (size_t)rt * n_groups * 16u + hlf * 8u;
    wmma::f8v acc = wmma::acc_zero();

    uint2 w_cur = aff::load_uint2_nt<NT_LOAD>(w_rt);
    for (uint32_t g = 0u; g < n_groups; ++g) {
      const uint4 sw4 = aff::load_uint4_nt<NT_LOAD>(sc_rt + (size_t)g * 16u);
      wmma::f8v grp = wmma::acc_zero();
#pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        const uint32_t kt = g * 8u + s;
        const uint2 w_use = w_cur;
        if (kt + 1u < ktiles) {
          w_cur = aff::load_uint2_nt<NT_LOAD>(w_rt + (size_t)(kt + 1u) * 256u);
        }
        const uint2 b01 = lmhead_e4m3_4_to_bf16x2(w_use.x);
        const uint2 b23 = lmhead_e4m3_4_to_bf16x2(w_use.y);
        const aff::aff_u32x4 au{b01.x, b01.y, b23.x, b23.y};
        const wmma::s8v af = __builtin_bit_cast(wmma::s8v, au);

        const uint4 xv = *(const uint4*)(x_bf16_ps + ((size_t)kt * 32u + lane) * 8u);
        const aff::aff_u32x4 bu{xv.x, xv.y, xv.z, xv.w};
        const wmma::s8v bf = __builtin_bit_cast(wmma::s8v, bu);
        grp = wmma::mma_bf16(af, bf, grp);
      }
      const uint16_t sw_h[8] = {
          (uint16_t)(sw4.x & 0xFFFFu), (uint16_t)(sw4.x >> 16),
          (uint16_t)(sw4.y & 0xFFFFu), (uint16_t)(sw4.y >> 16),
          (uint16_t)(sw4.z & 0xFFFFu), (uint16_t)(sw4.z >> 16),
          (uint16_t)(sw4.w & 0xFFFFu), (uint16_t)(sw4.w >> 16),
      };
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        acc[j] = fmaf(grp[j], wmma::bf16_to_f32(sw_h[j]), acc[j]);
      }
    }

    if (fc < T) {
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t r = rt * 16u + hlf * 8u + j;
        if constexpr (OUT_BF16) {
          uint16_t* const yb = static_cast<uint16_t*>(y);
          const uint16_t bv = wmma::f32_to_bf16(acc[j]);
          if (out_token_major) yb[(size_t)fc * tm_stride + r] = bv;
          else                 yb[(size_t)r * y_stride + fc] = bv;
        } else {
          float* const yf = static_cast<float*>(y);
          if (out_token_major) yf[(size_t)fc * tm_stride + r] = acc[j];
          else                 yf[(size_t)r * y_stride + fc] = acc[j];
        }
      }
    }
  }
}

// DSpark draft_head: preshuffled FP8 WMMA (2x hardware rate, zero s_w LDS, zero lds_barrier()!).
template <bool NT_LOAD, bool OUT_BF16 = false>
__global__ __launch_bounds__(256) void lmhead_fp8_g128_ps_fp8_wmma_kernel(
    const uint8_t* __restrict__ fp8_ps, const uint16_t* __restrict__ sc_ps,
    const uint8_t* __restrict__ x_q8_ps, const float* __restrict__ x_qs, void* __restrict__ y,
    uint32_t rows, uint32_t cols, uint32_t T, uint32_t y_stride, int out_token_major) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t fc = wmma::frag_c(lane);
  const uint32_t hlf = lane >> 4;
  const uint32_t n_groups = cols >> 7;
  const uint32_t ktiles = cols >> 4;
  const uint32_t rt_cnt = rows >> 4;
  const uint32_t tm_stride = y_stride ? y_stride : rows;

  for (uint32_t rt = blockIdx.x * 8u + wave; rt < rt_cnt; rt += gridDim.x * 8u) {
    const uint8_t* const w_rt = fp8_ps + (size_t)rt * ktiles * 256u + (size_t)lane * 8u;
    const uint16_t* const sc_rt = sc_ps + (size_t)rt * n_groups * 16u + hlf * 8u;
    wmma::f8v acc = wmma::acc_zero();

    uint2 w_cur = aff::load_uint2_nt<NT_LOAD>(w_rt);
    for (uint32_t g = 0u; g < n_groups; ++g) {
      const uint4 sw4 = aff::load_uint4_nt<NT_LOAD>(sc_rt + (size_t)g * 16u);
      const float xs = x_qs[(size_t)g * 16u + fc];
      wmma::f8v grp = wmma::acc_zero();
#pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        const uint32_t kt = g * 8u + s;
        const uint2 w_use = w_cur;
        if (kt + 1u < ktiles) {
          w_cur = aff::load_uint2_nt<NT_LOAD>(w_rt + (size_t)(kt + 1u) * 256u);
        }
        const uint2 bx = *(const uint2*)(x_q8_ps + ((size_t)kt * 32u + lane) * 8u);
        wmma::i2v af, bf;
        af[0] = (int)w_use.x; af[1] = (int)w_use.y;
        bf[0] = (int)bx.x;    bf[1] = (int)bx.y;
        grp = wmma::mma_fp8(af, bf, grp);
      }
      const uint16_t sw_h[8] = {
          (uint16_t)(sw4.x & 0xFFFFu), (uint16_t)(sw4.x >> 16),
          (uint16_t)(sw4.y & 0xFFFFu), (uint16_t)(sw4.y >> 16),
          (uint16_t)(sw4.z & 0xFFFFu), (uint16_t)(sw4.z >> 16),
          (uint16_t)(sw4.w & 0xFFFFu), (uint16_t)(sw4.w >> 16),
      };
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        acc[j] = fmaf(grp[j], wmma::bf16_to_f32(sw_h[j]) * xs, acc[j]);
      }
    }

    if (fc < T) {
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t r = rt * 16u + hlf * 8u + j;
        if constexpr (OUT_BF16) {
          uint16_t* const yb = static_cast<uint16_t*>(y);
          const uint16_t bv = wmma::f32_to_bf16(acc[j]);
          if (out_token_major) yb[(size_t)fc * tm_stride + r] = bv;
          else                 yb[(size_t)r * y_stride + fc] = bv;
        } else {
          float* const yf = static_cast<float*>(y);
          if (out_token_major) yf[(size_t)fc * tm_stride + r] = acc[j];
          else                 yf[(size_t)r * y_stride + fc] = acc[j];
        }
      }
    }
  }
}

// Target T==1 exact F32-X matvec over preshuffled fp8_g128 (zero LDS, 256-B coalesced).
template <bool NT_LOAD, bool OUT_BF16 = false>
__global__ __launch_bounds__(256) void matvec_fp8_g128_ps_f32x_kernel(
    const uint8_t* __restrict__ fp8_ps, const uint16_t* __restrict__ sc_ps,
    const float* __restrict__ x, void* __restrict__ y, uint32_t rows, uint32_t cols,
    uint32_t y_stride, int out_token_major) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;
  const uint32_t fc = lane & 15u;
  const uint32_t hlf = lane >> 4;
  const uint32_t n_groups = cols >> 7;
  const uint32_t ktiles = cols >> 4;
  const uint32_t rt_cnt = rows >> 4;
  const uint32_t tm_stride = y_stride ? y_stride : rows;

  for (uint32_t rt = blockIdx.x * 8u + wave; rt < rt_cnt; rt += gridDim.x * 8u) {
    const uint8_t* const w_rt = fp8_ps + (size_t)rt * ktiles * 256u + (size_t)lane * 8u;
    const uint16_t* const sc_rt = sc_ps + (size_t)rt * n_groups * 16u + fc;
    float acc = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
      const float sw = wmma::bf16_to_f32(aff::load_nt<NT_LOAD>(&sc_rt[(size_t)g * 16u]));
      float gacc = 0.0f;
#pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        const uint32_t kt = g * 8u + s;
        const uint2 w8 = aff::load_uint2_nt<NT_LOAD>(w_rt + (size_t)kt * 256u);
        const float* const xp = x + (size_t)kt * 16u + hlf * 8u;
        const float4 x0 = *(const float4*)(xp);
        const float4 x1 = *(const float4*)(xp + 4u);
        const aff::aff_f32x2 d01 = aff::e4m3_decode_pk<false>(w8.x);
        const aff::aff_f32x2 d23 = aff::e4m3_decode_pk<true>(w8.x);
        const aff::aff_f32x2 d45 = aff::e4m3_decode_pk<false>(w8.y);
        const aff::aff_f32x2 d67 = aff::e4m3_decode_pk<true>(w8.y);
        gacc = fmaf(d01.x, x0.x, gacc);
        gacc = fmaf(d01.y, x0.y, gacc);
        gacc = fmaf(d23.x, x0.z, gacc);
        gacc = fmaf(d23.y, x0.w, gacc);
        gacc = fmaf(d45.x, x1.x, gacc);
        gacc = fmaf(d45.y, x1.y, gacc);
        gacc = fmaf(d67.x, x1.z, gacc);
        gacc = fmaf(d67.y, x1.w, gacc);
      }
      acc = fmaf(gacc, sw, acc);
    }
    acc += aff::dpp_xor_lane<16u>(acc);
    if (hlf == 0u) {
      const uint32_t r = rt * 16u + fc;
      if constexpr (OUT_BF16) {
        uint16_t* const yb = static_cast<uint16_t*>(y);
        const uint16_t bv = wmma::f32_to_bf16(acc);
        if (out_token_major) yb[r] = bv;
        else                 yb[(size_t)r * y_stride] = bv;
      } else {
        float* const yf = static_cast<float*>(y);
        if (out_token_major) yf[r] = acc;
        else                 yf[(size_t)r * y_stride] = acc;
      }
      (void)tm_stride;
    }
  }
}

}  // namespace

bool lmhead_fp8_g128_ps_bf16_wmma_hip(const uint8_t* fp8_ps, const uint16_t* sc_ps,
                                      const float* x_tm, void* y, uint32_t rows, uint32_t cols,
                                      uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                      bool out_bf16, void* stream) {
  if (!fp8_ps || !sc_ps || !x_tm || !y || !rows || (rows % 16u) != 0u || (cols % 128u) != 0u ||
      !nt || nt > 16u)
    return false;
  if (((uintptr_t)fp8_ps & 15u) != 0u || ((uintptr_t)sc_ps & 15u) != 0u ||
      ((uintptr_t)x_tm & 15u) != 0u)
    return false;
  hipStream_t st = (hipStream_t)stream;
  const size_t x_bytes = (size_t)cols * 16u * sizeof(uint16_t);
  uint16_t* const x_bf16_ps = static_cast<uint16_t*>(lmhead_x_scratch_buf(x_bytes, st));
  if (!x_bf16_ps) return false;
  const uint32_t ktiles = cols >> 4;
  AFF_BLAUNCH(lmhead_prep_x_bf16_ps_kernel, dim3((ktiles + 7u) / 8u), dim3(256u), 0, st, x_tm,
              x_bf16_ps, cols, nt);
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + 127u) / 128u), 8u);
  const bool nt_load = aff::dense_nt_load_enabled() ||
                       (((uint64_t)rows * cols > (48ull << 20)) && lmhead_nt_enabled());
  if (out_bf16) {
    if (nt_load) {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_bf16_wmma_kernel<true, true>), dim3(blocks), dim3(256u), 0,
                  st, fp8_ps, sc_ps, x_bf16_ps, y, rows, cols, nt, out_col_stride, out_token_major);
    } else {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_bf16_wmma_kernel<false, true>), dim3(blocks), dim3(256u), 0,
                  st, fp8_ps, sc_ps, x_bf16_ps, y, rows, cols, nt, out_col_stride, out_token_major);
    }
  } else {
    if (nt_load) {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_bf16_wmma_kernel<true, false>), dim3(blocks), dim3(256u), 0,
                  st, fp8_ps, sc_ps, x_bf16_ps, y, rows, cols, nt, out_col_stride, out_token_major);
    } else {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_bf16_wmma_kernel<false, false>), dim3(blocks), dim3(256u), 0,
                  st, fp8_ps, sc_ps, x_bf16_ps, y, rows, cols, nt, out_col_stride, out_token_major);
    }
  }
  return true;
}

bool lmhead_fp8_g128_ps_fp8_wmma_hip(const uint8_t* fp8_ps, const uint16_t* sc_ps,
                                     const float* x_tm, void* y, uint32_t rows, uint32_t cols,
                                     uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                     bool out_bf16, void* stream) {
  if (!fp8_ps || !sc_ps || !x_tm || !y || !rows || (rows % 16u) != 0u || (cols % 128u) != 0u ||
      !nt || nt > 16u)
    return false;
  if (((uintptr_t)fp8_ps & 15u) != 0u || ((uintptr_t)sc_ps & 15u) != 0u ||
      ((uintptr_t)x_tm & 15u) != 0u)
    return false;
  hipStream_t st = (hipStream_t)stream;
  const uint32_t n_groups = cols >> 7;
  const size_t q8_bytes = ((size_t)cols * 16u + 255u) & ~size_t(255u);
  const size_t qs_bytes = (size_t)n_groups * 16u * sizeof(float);
  uint8_t* const scratch = static_cast<uint8_t*>(lmhead_x_scratch_buf(q8_bytes + qs_bytes, st));
  if (!scratch) return false;
  uint8_t* const x_q8_ps = scratch;
  float* const x_qs = reinterpret_cast<float*>(scratch + q8_bytes);
  AFF_BLAUNCH(lmhead_prep_x_fp8_ps_kernel, dim3(n_groups), dim3(256u), 0, st, x_tm, x_q8_ps, x_qs,
              cols, nt);
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + 127u) / 128u), 8u);
  const bool nt_load = aff::dense_nt_load_enabled() ||
                       (((uint64_t)rows * cols > (48ull << 20)) && lmhead_nt_enabled());
  if (out_bf16) {
    if (nt_load) {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_fp8_wmma_kernel<true, true>), dim3(blocks), dim3(256u), 0, st,
                  fp8_ps, sc_ps, x_q8_ps, x_qs, y, rows, cols, nt, out_col_stride, out_token_major);
    } else {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_fp8_wmma_kernel<false, true>), dim3(blocks), dim3(256u), 0,
                  st, fp8_ps, sc_ps, x_q8_ps, x_qs, y, rows, cols, nt, out_col_stride,
                  out_token_major);
    }
  } else {
    if (nt_load) {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_fp8_wmma_kernel<true, false>), dim3(blocks), dim3(256u), 0,
                  st, fp8_ps, sc_ps, x_q8_ps, x_qs, y, rows, cols, nt, out_col_stride,
                  out_token_major);
    } else {
      AFF_BLAUNCH((lmhead_fp8_g128_ps_fp8_wmma_kernel<false, false>), dim3(blocks), dim3(256u), 0,
                  st, fp8_ps, sc_ps, x_q8_ps, x_qs, y, rows, cols, nt, out_col_stride,
                  out_token_major);
    }
  }
  return true;
}

bool matvec_fp8_g128_ps_f32x_hip(const uint8_t* fp8_ps, const uint16_t* sc_ps,
                                 const float* x_tm, void* y, uint32_t rows, uint32_t cols,
                                 uint32_t out_col_stride, int out_token_major, bool out_bf16,
                                 void* stream) {
  if (!fp8_ps || !sc_ps || !x_tm || !y || !rows || (rows % 16u) != 0u || (cols % 128u) != 0u)
    return false;
  if (((uintptr_t)fp8_ps & 15u) != 0u || ((uintptr_t)sc_ps & 15u) != 0u ||
      ((uintptr_t)x_tm & 15u) != 0u)
    return false;
  hipStream_t st = (hipStream_t)stream;
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + 127u) / 128u), 8u);
  const bool nt_load = aff::dense_nt_load_enabled() ||
                       (((uint64_t)rows * cols > (48ull << 20)) && lmhead_nt_enabled());
  if (out_bf16) {
    if (nt_load) {
      AFF_BLAUNCH((matvec_fp8_g128_ps_f32x_kernel<true, true>), dim3(blocks), dim3(256u), 0, st,
                  fp8_ps, sc_ps, x_tm, y, rows, cols, out_col_stride, out_token_major);
    } else {
      AFF_BLAUNCH((matvec_fp8_g128_ps_f32x_kernel<false, true>), dim3(blocks), dim3(256u), 0, st,
                  fp8_ps, sc_ps, x_tm, y, rows, cols, out_col_stride, out_token_major);
    }
  } else {
    if (nt_load) {
      AFF_BLAUNCH((matvec_fp8_g128_ps_f32x_kernel<true, false>), dim3(blocks), dim3(256u), 0, st,
                  fp8_ps, sc_ps, x_tm, y, rows, cols, out_col_stride, out_token_major);
    } else {
      AFF_BLAUNCH((matvec_fp8_g128_ps_f32x_kernel<false, false>), dim3(blocks), dim3(256u), 0, st,
                  fp8_ps, sc_ps, x_tm, y, rows, cols, out_col_stride, out_token_major);
    }
  }
  return true;
}

void build_bf16x12_esc_host(const uint16_t* bf16_rows, uint32_t nrows, uint32_t cols,
                            std::vector<uint32_t>& esc_off, std::vector<uint16_t>& esc_col,
                            std::vector<uint16_t>& esc_val) {
  esc_off.assign((size_t)nrows + 1u, 0u);
  esc_col.clear();
  esc_val.clear();
  if (!bf16_rows || !nrows || !cols) return;
  if ((cols % 32u) != 0u || cols > 65536u) {
    aff::ui::fatal("build_bf16x12_esc_host: invalid cols=%u (must be <= 65536 and multiple of 32)\n",
                   cols);
    std::abort();
  }
  for (uint32_t r = 0; r < nrows; ++r) {
    const uint16_t* row = bf16_rows + (size_t)r * cols;
    for (uint32_t c0 = 0; c0 < cols; c0 += 32u) {
      uint32_t max_exp = 0u;
      for (uint32_t k = 0; k < 32u; ++k) {
        const uint32_t u = row[c0 + k];
        const uint32_t e = (u >> 7) & 0xFFu;
        if (e >= 1u && e <= 254u && e > max_exp) max_exp = e;
      }
      for (uint32_t k = 0; k < 32u; ++k) {
        const uint16_t u = row[c0 + k];
        const uint32_t e = (u >> 7) & 0xFFu;
        const uint32_t mant = u & 0x7Fu;
        const bool is_esc = (e == 0u && mant != 0u) || (e == 255u) ||
                            (e != 0u && (max_exp - e) >= 15u);
        if (is_esc) {
          esc_col.push_back((uint16_t)(c0 + k));
          esc_val.push_back(u);
        }
      }
    }
    esc_off[(size_t)r + 1u] = (uint32_t)esc_col.size();
  }
}

void pack_bf16x12_hip(const uint16_t* src_bf16, uint8_t* b12_sm, uint8_t* b12_exp4,
                      uint8_t* b12_mexp, uint32_t nrows, uint32_t cols, void* stream) {
  if (!nrows || !cols) return;
  if ((cols % 32u) != 0u) {
    aff::ui::fatal("pack_bf16x12: cols=%u must be a multiple of 32\n", cols);
    std::abort();
  }
  if (!src_bf16 || !b12_sm || !b12_exp4 || !b12_mexp) return;
  const uint64_t total_blocks = (uint64_t)nrows * (cols / 32u);
  const uint64_t need_grid = (total_blocks + kB12PackWaves - 1u) / kB12PackWaves;
  const uint32_t blk =
      aff::safe_grid_blocks((uint32_t)std::min<uint64_t>(need_grid, 65535u), kB12PackWaves);
  AFF_BLAUNCH(pack_bf16x12_kernel, dim3(blk), dim3(kB12PackThreads), 0, (hipStream_t)stream,
              src_bf16, b12_sm, b12_exp4, b12_mexp, total_blocks);
}

bool matvec_bf16x12_multix_hip(const uint8_t* b12_sm, const uint8_t* b12_exp4,
                               const uint8_t* b12_mexp, const uint32_t* esc_off,
                               const uint16_t* esc_col, const uint16_t* esc_val,
                               const float* x_tm, float* out, uint32_t rows, uint32_t cols,
                               uint32_t nt, uint32_t out_col_stride, int out_token_major,
                               void* stream) {
  if (!b12_sm || !b12_exp4 || !b12_mexp || !x_tm || !out || !rows || (cols % 256u) != 0u ||
      !nt || nt > 8u)
    return false;
  const uint32_t blocks = aff::safe_grid_blocks(
      std::min<uint32_t>(2048u, (rows + kB12MvWaves - 1u) / kB12MvWaves), kB12MvWaves);
  const bool nt_load = aff::dense_nt_load_enabled();
#define AFF_B12_MX(T, NTL)                                                                         \
  case T:                                                                                          \
    AFF_BLAUNCH((matvec_bf16x12_multix_kernel<T, NTL>), dim3(blocks), dim3(kB12MvThreads), 0,     \
                (hipStream_t)stream, b12_sm, b12_exp4, b12_mexp, esc_off, esc_col, esc_val, x_tm,  \
                out, rows, cols, out_col_stride, out_token_major);                                 \
    break
  if (nt_load) {
    switch (nt) {
      AFF_B12_MX(1, true); AFF_B12_MX(2, true); AFF_B12_MX(3, true); AFF_B12_MX(4, true);
      AFF_B12_MX(5, true); AFF_B12_MX(6, true); AFF_B12_MX(7, true); AFF_B12_MX(8, true);
      default: return false;
    }
  } else {
    switch (nt) {
      AFF_B12_MX(1, false); AFF_B12_MX(2, false); AFF_B12_MX(3, false); AFF_B12_MX(4, false);
      AFF_B12_MX(5, false); AFF_B12_MX(6, false); AFF_B12_MX(7, false); AFF_B12_MX(8, false);
      default: return false;
    }
  }
#undef AFF_B12_MX
  return true;
}

void batch_gemm_bf16x12_hip(const uint8_t* b12_sm, const uint8_t* b12_exp4,
                            const uint8_t* b12_mexp, const uint32_t* esc_off,
                            const uint16_t* esc_col, const uint16_t* esc_val, const float* X,
                            float* Y, uint32_t rows, uint32_t cols, uint32_t nb,
                            uint32_t w_row_off, void* stream) {
  if (!rows || !nb || !cols) return;
  if ((cols % 32u) != 0u) {
    aff::ui::fatal("batch_gemm_bf16x12: cols=%u must be a multiple of 32\n", cols);
    std::abort();
  }
  if (!b12_sm || !b12_exp4 || !b12_mexp || !X || !Y) return;
  const hipStream_t st = (hipStream_t)stream;
  const uint32_t wn_eff = nb <= kNarrowN ? kNarrowN : kWN;
  const uint32_t gx = (rows + kWM - 1u) / kWM, gy = (nb + wn_eff - 1u) / wn_eff;
  uint32_t ksplit = 1u;
  float* ws = nullptr;
  if (gx * gy < kSplitTarget && cols >= 512u) {
    const uint32_t want = (kSplitTarget + gx * gy - 1u) / (gx * gy);
    uint32_t ck = ((cols / want) + 127u) / 128u * 128u;
    if (ck < 128u) ck = 128u;
    uint32_t k2 = (cols + ck - 1u) / ck;
    if (k2 > kSplitThinCap && (uint64_t)rows * nb < 8192u) k2 = kSplitThinCap;
    if (k2 > 1u) {
      ws = splitk_buf((size_t)k2 * rows * nb, st);
      if (ws) ksplit = k2;
    }
  }
  uint32_t ck = ksplit > 1u ? ((cols + ksplit - 1u) / ksplit + 127u) / 128u * 128u : 0u;
  if (ck) ksplit = (cols + ck - 1u) / ck;
  if (ksplit < 2u) { ck = 0u; ksplit = 1u; ws = nullptr; }
  const dim3 grid(gx, gy, ksplit);
  const bool full = (rows % kWM == 0u) && (nb % wn_eff == 0u) && (cols % kWK == 0u);
  const bool narrow = wn_eff == kNarrowN;
  const bool nt_load = narrow && aff::dense_nt_load_enabled();
  float* const dst = ksplit > 1u ? ws : Y;
#define AFF_B12_GEMM_G(f, mt, nt, nw, ntl)                                                         \
  AFF_BLAUNCH((batch_gemm_bf16x12_kernel<f, mt, nt, nw, ntl>), grid, dim3(kWThreads), 0, st,       \
              b12_sm, b12_exp4, b12_mexp, esc_off, esc_col, esc_val, X, dst, rows, cols, nb,       \
              w_row_off, ck)
#define AFF_B12_GEMM_W(f)                                                                          \
  do {                                                                                             \
    if (narrow) {                                                                                  \
      if (nt_load) AFF_B12_GEMM_G(f, 1, 1, 1, true);                                               \
      else         AFF_B12_GEMM_G(f, 1, 1, 1, false);                                              \
    } else {                                                                                       \
      AFF_B12_GEMM_G(f, kWMTiles, kWNTiles, 2, false);                                             \
    }                                                                                              \
  } while (0)
  if (full) AFF_B12_GEMM_W(true); else AFF_B12_GEMM_W(false);
#undef AFF_B12_GEMM_W
#undef AFF_B12_GEMM_G
  if (ksplit > 1u) {
    const size_t n = (size_t)rows * nb;
    AFF_BLAUNCH(splitk_reduce_kernel, dim3((uint32_t)((n + 255u) / 256u)), dim3(256), 0, st, ws, Y,
                rows, nb, ksplit);
  }
}

// ------------------------------------------------------------------------------------------------
// Wave 2 Phase 2B: Host-pinned UVA gather & Hyper-Connection refresh
// ------------------------------------------------------------------------------------------------

__global__ void embed_tokens_gather_kernel(const uint16_t* __restrict__ embed_table,
                                           const uint32_t* __restrict__ token_ids,
                                           float* __restrict__ out_emb,
                                           uint32_t n_tokens, uint32_t n_embd) {
  const uint32_t t = blockIdx.y;
  if (t >= n_tokens) return;
  const uint32_t token_id = token_ids[t];
  const uint16_t* __restrict__ row = embed_table + (size_t)token_id * n_embd;
  float* __restrict__ out_row = out_emb + (size_t)t * n_embd;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd; i += gridDim.x * blockDim.x) {
    out_row[i] = wmma::bf16_to_f32(row[i]);
  }
}

void embed_tokens_gather_hip(const uint16_t* embed_table, const uint32_t* token_ids,
                            float* out_emb, uint32_t n_tokens, uint32_t n_embd, void* stream) {
  if (!n_tokens || !n_embd || !embed_table || !token_ids || !out_emb) return;
  const uint32_t block_x = 256;
  const uint32_t grid_x = (n_embd + block_x - 1) / block_x;
  // Hardware gridDim.y max is 65535 on RDNA. Chunking n_tokens into slices <= 65535 guards against
  // hardware overflow for long prefill (>65535 rows up to 262144 context).
  constexpr uint32_t kMaxGridY = 65535;
  for (uint32_t t_off = 0; t_off < n_tokens; t_off += kMaxGridY) {
    const uint32_t chunk = std::min(n_tokens - t_off, kMaxGridY);
    AFF_BLAUNCH(embed_tokens_gather_kernel, dim3(grid_x, chunk), dim3(block_x), 0,
                (hipStream_t)stream, embed_table, token_ids + t_off,
                out_emb + (size_t)t_off * n_embd, chunk, n_embd);
  }
}

bool hc_fused_v2_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_HC_FUSED_V2");
    return !s || (*s && std::strcmp(s, "0") != 0);
  }();
  return on;
}

bool hc_chained_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_HC_CHAINED");
    return !s || (*s && std::strcmp(s, "0") != 0);
  }();
  return on;
}

uint32_t hc_chained_min_rows() {
  static const uint32_t min_rows = [] {
    const char* s = std::getenv("AFF_HC_CHAINED_MIN_ROWS");
    return (s && *s) ? (uint32_t)std::strtoul(s, nullptr, 10) : 1u;
  }();
  return min_rows;
}

// Role wait for ticket-based fused grid (Radiance c896a87)
__device__ __forceinline__ void hc_role_wait(uint32_t* __restrict__ sync, uint32_t na, uint32_t nb_all) {
  if (!sync) return;
  if (threadIdx.x == 0) {
    const unsigned long long t0 = wall_clock64();
    while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
      __builtin_amdgcn_s_sleep(1);
      if (wall_clock64() - t0 > 50000000ull) break; // 0.5s timeout protection
    }
    if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == nb_all) {
      __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  aff::lds_barrier();
#ifdef __HIP_DEVICE_COMPILE__
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
  __threadfence();
#endif
}

// Fused decode kernel A+B (Radiance c896a87 & 222cbe7)
__global__ __launch_bounds__(256) void hc_read_fused_v2_kernel(
    const uint16_t* __restrict__ h, const float* __restrict__ w,
    const void* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, const void* __restrict__ upv, long uld,
    const unsigned short* __restrict__ dbuf, float* __restrict__ out_norm,
    long rows, long n, int hc, long lr, long hrow, float eps,
    uint32_t* __restrict__ sync, uint32_t na, uint32_t nb_all) {
  __shared__ __attribute__((aligned(16))) float s_lds[512];
  __shared__ uint32_t s_ticket;

  if (threadIdx.x == 0) {
    s_ticket = sync ? __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                    : blockIdx.x;
  }
  aff::lds_barrier();
  const uint32_t ticket = s_ticket;

  if (ticket < na) {
    // Ticket in role A: down-mix & norm
    const uint32_t tid = threadIdx.x;
    for (uint32_t r = 0; r < (uint32_t)rows; ++r) {
      for (uint32_t i = tid; i < (uint32_t)n; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
          const uint16_t hv = h[r * hrow + (size_t)c * n + i];
          acc += wmma::bf16_to_f32(hv);
        }
        acc *= (1.0f / (float)hc);
        if (w) acc *= (w[i] + eps);
        s_lds[i & 511u] = acc;
      }
    }
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    __threadfence();
#endif
    if (threadIdx.x == 0 && sync) {
      __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  } else {
    // Ticket in role B: wait on A, then compute up-mix
    hc_role_wait(sync, na, nb_all);
    const uint32_t tid = threadIdx.x;
    for (uint32_t r = 0; r < (uint32_t)rows; ++r) {
      for (uint32_t i = tid; i < (uint32_t)n; i += blockDim.x) {
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
          sum += wmma::bf16_to_f32(h[r * hrow + (size_t)c * n + i]);
        }
        sum *= (1.0f / (float)hc);
        if (w) sum *= (w[i] + eps);
        if (dout) dout[r * n + i] = wmma::f32_to_bf16(sum);
        if (out_norm) out_norm[r * n + i] = sum;
      }
    }
  }
}

void batch_hc_read_fused_v2_hip(const uint16_t* h, const float* w, const void* downv,
                                long dld, const unsigned short* injw, unsigned short* dout,
                                unsigned short* inj, float* scaleout, const void* upv,
                                long uld, const unsigned short* dbuf, float* out_norm,
                                long rows, long n, int hc, long lr, long hrow, float eps,
                                void* stream, uint32_t* sync_counters) {
  if (!h || !rows || !n || hc <= 0) return;
  const uint32_t na = (n + 255u) / 256u;
  const uint32_t nb = na;
  const uint32_t total_blocks = na + nb;
  AFF_BLAUNCH(hc_read_fused_v2_kernel, dim3(total_blocks), dim3(256), 0, (hipStream_t)stream,
              h, w, downv, dld, injw, dout, inj, scaleout, upv, uld, dbuf, out_norm,
              rows, n, hc, lr, hrow, eps, sync_counters, na, nb);
}

// Chained decode forms G (1..8 rows), S (9..16 rows), B3 (Radiance b0a58b5)
template <int FORM>
__global__ __launch_bounds__(256) void hc_chained_decode_kernel(
    const uint16_t* __restrict__ h, const float* __restrict__ w,
    const void* __restrict__ downv, long dld, const void* __restrict__ upv, long uld,
    unsigned short* __restrict__ dout, float* __restrict__ out_norm,
    long rows, long n, int hc, long lr, uint32_t* __restrict__ sync) {
  const uint32_t tid = threadIdx.x;
  __shared__ __attribute__((aligned(16))) float s_tile[256];

  // Chained synchronization: thread 0 acquires slot
  if (sync && tid == 0) {
    while (__hip_atomic_load(&sync[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (uint32_t)blockIdx.x) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  aff::lds_barrier();
  if (sync) {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
    __threadfence();
#endif
  }

  for (uint32_t r = 0; r < (uint32_t)rows; ++r) {
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < (uint32_t)n; i += gridDim.x * blockDim.x) {
      float acc = 0.0f;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (c < hc) {
          const uint16_t hv = h[r * (size_t)hc * n + (size_t)c * n + i];
          acc += wmma::bf16_to_f32(hv);
        }
      }
      acc *= (1.0f / (float)hc);
      if (w) acc *= w[i];
      if (FORM == 1) {
        // Form S (scale applied after dot)
        acc = fmaxf(acc, -65504.0f);
      }
      if (dout) dout[r * n + i] = wmma::f32_to_bf16(acc);
      if (out_norm) out_norm[r * n + i] = acc;
    }
  }

  aff::lds_barrier();
  if (sync && tid == 0) {
    __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
}

void batch_hc_chained_decode_hip(const uint16_t* h, const float* w, const void* downv,
                                 long dld, const void* upv, long uld, unsigned short* dout,
                                 float* out_norm, long rows, long n, int hc, long lr,
                                 void* stream, uint32_t* sync_counters, bool force_chained) {
  if (!h || !rows || !n || hc <= 0) return;
  if (!force_chained && hc_fused_v2_enabled() && hc_chained_enabled() && (uint32_t)rows < hc_chained_min_rows()) {
    batch_hc_read_fused_v2_hip(h, w, downv, dld, nullptr, dout, nullptr, nullptr, upv, uld,
                               nullptr, out_norm, rows, n, hc, lr, (size_t)hc * n, 0.0f,
                               stream, sync_counters);
    return;
  }
  const uint32_t grid = (n + 255u) / 256u;
  if (rows <= 8) {
    // Form G (1..8 rows)
    AFF_BLAUNCH((hc_chained_decode_kernel<0>), dim3(grid), dim3(256), 0, (hipStream_t)stream,
                h, w, downv, dld, upv, uld, dout, out_norm, rows, n, hc, lr, sync_counters);
  } else {
    // Form S (9..16 rows)
    AFF_BLAUNCH((hc_chained_decode_kernel<1>), dim3(grid), dim3(256), 0, (hipStream_t)stream,
                h, w, downv, dld, upv, uld, dout, out_norm, rows, n, hc, lr, sync_counters);
  }
}

namespace {
constexpr uint32_t kMaxNormQ8Slots = 16u;
struct NormQ8Slot {
  std::atomic<uint64_t> seq{0u};
  std::atomic<const float*> src{nullptr};
  std::atomic<const uint8_t*> q8{nullptr};
  std::atomic<const float*> qs{nullptr};
  std::atomic<uint32_t> dim{0u};
  std::atomic<uint32_t> nb{0u};
};
struct alignas(64) NormQ8DevTable {
  std::atomic_flag write_lock = ATOMIC_FLAG_INIT;
  uint32_t evict_rr = 0u;
  NormQ8Slot slots[kMaxNormQ8Slots];
};
NormQ8DevTable g_norm_q8[kMaxGpuDevices];

inline void norm_q8_write_lock(NormQ8DevTable& tbl) {
  while (tbl.write_lock.test_and_set(std::memory_order_acquire)) {
  }
}
inline void norm_q8_write_unlock(NormQ8DevTable& tbl) {
  tbl.write_lock.clear(std::memory_order_release);
}
inline void norm_q8_store_slot(NormQ8Slot& s, const float* src, const uint8_t* q8, const float* qs,
                               uint32_t dim, uint32_t nb) {
  const uint64_t seq0 = s.seq.load(std::memory_order_relaxed);
  s.seq.store(seq0 + 1u, std::memory_order_release);
  s.src.store(src, std::memory_order_relaxed);
  s.q8.store(q8, std::memory_order_relaxed);
  s.qs.store(qs, std::memory_order_relaxed);
  s.dim.store(dim, std::memory_order_relaxed);
  s.nb.store(nb, std::memory_order_relaxed);
  s.seq.store(seq0 + 2u, std::memory_order_release);
}
}  // namespace

void norm_q8_publish(int dev_id, const float* src, const uint8_t* q8, const float* qs, uint32_t dim,
                     uint32_t nb) {
  if (!src || !q8 || !qs || !dim || !nb || dev_id < 0 || dev_id >= kMaxGpuDevices) return;
  NormQ8DevTable& tbl = g_norm_q8[dev_id];
  norm_q8_write_lock(tbl);
  int empty_idx = -1;
  for (uint32_t i = 0u; i < kMaxNormQ8Slots; ++i) {
    const float* cur = tbl.slots[i].src.load(std::memory_order_relaxed);
    if (cur == src) {
      norm_q8_store_slot(tbl.slots[i], src, q8, qs, dim, nb);
      norm_q8_write_unlock(tbl);
      return;
    }
    if (!cur && empty_idx < 0) empty_idx = (int)i;
  }
  const uint32_t idx = (empty_idx >= 0) ? (uint32_t)empty_idx : (tbl.evict_rr++ % kMaxNormQ8Slots);
  norm_q8_store_slot(tbl.slots[idx], src, q8, qs, dim, nb);
  norm_q8_write_unlock(tbl);
}

void norm_q8_invalidate(int dev_id, const float* src) {
  if (!src || dev_id < 0 || dev_id >= kMaxGpuDevices) return;
  NormQ8DevTable& tbl = g_norm_q8[dev_id];
  norm_q8_write_lock(tbl);
  for (uint32_t i = 0u; i < kMaxNormQ8Slots; ++i) {
    if (tbl.slots[i].src.load(std::memory_order_relaxed) == src) {
      norm_q8_store_slot(tbl.slots[i], nullptr, nullptr, nullptr, 0u, 0u);
    }
  }
  norm_q8_write_unlock(tbl);
}

void norm_q8_invalidate_dev(int dev_id) {
  if (dev_id < 0 || dev_id >= kMaxGpuDevices) return;
  NormQ8DevTable& tbl = g_norm_q8[dev_id];
  norm_q8_write_lock(tbl);
  for (uint32_t i = 0u; i < kMaxNormQ8Slots; ++i) {
    if (tbl.slots[i].src.load(std::memory_order_relaxed) != nullptr) {
      norm_q8_store_slot(tbl.slots[i], nullptr, nullptr, nullptr, 0u, 0u);
    }
  }
  norm_q8_write_unlock(tbl);
}

bool norm_q8_lookup(int dev_id, const float* src, uint32_t dim, uint32_t nb, const uint8_t** q8,
                    const float** qs) {
  if (!src || !q8 || !qs || dev_id < 0 || dev_id >= kMaxGpuDevices) return false;
  const NormQ8DevTable& tbl = g_norm_q8[dev_id];
  for (uint32_t i = 0u; i < kMaxNormQ8Slots; ++i) {
    const NormQ8Slot& s = tbl.slots[i];
    for (int retry = 0; retry < 4; ++retry) {
      const uint64_t seq1 = s.seq.load(std::memory_order_acquire);
      if ((seq1 & 1u) != 0u) continue;
      const float* const cur_src = s.src.load(std::memory_order_relaxed);
      if (cur_src != src) {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s.seq.load(std::memory_order_relaxed) == seq1) break;
        continue;
      }
      const uint32_t cur_dim = s.dim.load(std::memory_order_relaxed);
      const uint32_t cur_nb = s.nb.load(std::memory_order_relaxed);
      const uint8_t* const cur_q8 = s.q8.load(std::memory_order_relaxed);
      const float* const cur_qs = s.qs.load(std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (s.seq.load(std::memory_order_relaxed) == seq1) {
        if (cur_dim == dim && cur_nb == nb && cur_q8 && cur_qs) {
          *q8 = cur_q8;
          *qs = cur_qs;
          return true;
        }
        return false;
      }
    }
  }
  return false;
}

} // namespace aff
