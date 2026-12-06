// The MoE dispatch plan, built on the device. See moe_plan.h for what this replaces and why.
//
// ONE WORKGROUP, because every phase here is a scan or a histogram over at most a few thousand
// values and the whole thing is bounded by its barriers rather than its arithmetic. A multi-CTA
// form would need a grid-wide barrier between each phase, and a cooperative launch's barrier costs
// more than the entire host pass it is replacing.
//
// THE FOUR THINGS THAT FIX THE BITS, restated because every phase below exists to reproduce one of
// them exactly:
//
//   1. `uniq` = resident experts ascending, then pooled experts ascending      -> phase B
//   2. `counts[e]`, and `start[e]` as the prefix over that order               -> phase A, B
//   3. within an expert, slots taken in ascending slot index                   -> phase C
//   4. `ord`: per token, its slots in ascending arena column                   -> phase E
//
// Anything else — the tile order, how an expert's slots split across tiles — cannot change a bit:
// the expert GEMM's epilogue STORES to disjoint arena columns and its K-loop order is fixed.

#include "gpu/moe_plan.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

#include "gpu/hip_common.h"

namespace aff {
namespace {

constexpr uint32_t kPlanThreads = 1024;

// LDS a workgroup may claim on the current device, cached per device because this is consulted on
// the dispatch path and hipGetDeviceProperties is a driver call. 64 KiB is RDNA's figure and the
// fallback when the query fails.
size_t device_lds_per_block() {
  static std::atomic<size_t> cached[kMaxGpuDevices]{};
  const int d = aff_get_device_cached();
  if (d < 0 || d >= kMaxGpuDevices) return 64u * 1024u;
  size_t v = cached[d].load(std::memory_order_relaxed);
  if (!v) {
    hipDeviceProp_t p{};
    v = (hipGetDeviceProperties(&p, d) == hipSuccess && p.sharedMemPerBlock > 0)
            ? (size_t)p.sharedMemPerBlock
            : (size_t)64u * 1024u;
    cached[d].store(v, std::memory_order_relaxed);
  }
  return v;
}

// Tokens per pass of phase C. A token's top-k experts are DISTINCT, so within a group of 64 tokens
// an expert is named by at most one slot per token and a 64-bit mask per expert says exactly which.
// That is what turns rank-within-an-expert from a sequential cursor into a popcount.
constexpr uint32_t kPlanGroup = 64;
static_assert(kPlanGroup <= 64, "phase C's per-expert group mask is 64 bits");

// `nt <= 16 ? 0 : nt <= 32 ? 1 : nt <= 64 ? 2 : 3`, byte for byte the host's lambda. Bucket 3 is
// unreachable while tiles split at kExpertWmmaTok = 64; it is kept so the two agree by construction
// rather than by an argument about reachability.
__device__ inline uint32_t plan_bucket(uint32_t nt) {
  return nt <= 16u ? 0u : nt <= 32u ? 1u : nt <= 64u ? 2u : 3u;
}

// Exclusive prefix sum over `nrow` independent rows of `n` values, laid out row-major with stride
// `n`. Hillis-Steele: O(n log n) work, but n is at most a few thousand and the alternative is a
// tree with twice the barriers. `tmp` must hold nrow*n.
__device__ __forceinline__ uint32_t wave_incl_scan_u32_dpp(uint32_t x, uint32_t lane) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
  x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x111, 0xF, 0xF, true);  // row_shr:1
  x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x112, 0xF, 0xF, true);  // row_shr:2
  x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x114, 0xF, 0xF, true);  // row_shr:4
  x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x118, 0xF, 0xF, true);  // row_shr:8
  const uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int)x, 15);
  return (lane >= 16u) ? (x + lo) : x;
#else
#pragma unroll
  for (uint32_t d = 1u; d < 32u; d <<= 1) {
    const uint32_t up = __shfl_up(x, d, 32);
    if (lane >= d) x += up;
  }
  return x;
#endif
}

template <uint32_t NWaves = 32u>
__device__ void wg_excl_scan(uint32_t* __restrict__ a, uint32_t* __restrict__ tmp, uint32_t n,
                             uint32_t nrow) {
  const uint32_t w = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t nw_row = (n + 31u) >> 5;
  if (nw_row == 1u) {
    for (uint32_t r = w; r < nrow; r += NWaves) {
      const uint32_t val = (lane < n) ? a[r * n + lane] : 0u;
      const uint32_t inc = wave_incl_scan_u32_dpp(val, lane);
      if (lane < n) a[r * n + lane] = inc - val;
    }
    lds_barrier();
    return;
  }

  const uint32_t n_chunks = nrow * nw_row;
  for (uint32_t chunk = w; chunk < n_chunks; chunk += NWaves) {
    const uint32_t r = chunk / nw_row;
    const uint32_t blk = chunk - r * nw_row;
    const uint32_t c = (blk << 5) + lane;
    const uint32_t val = (c < n) ? a[r * n + c] : 0u;
    const uint32_t inc = wave_incl_scan_u32_dpp(val, lane);
    if (c < n) a[r * n + c] = inc - val;
    if (lane == 31u) tmp[chunk] = inc;
  }
  lds_barrier();

  for (uint32_t r = w; r < nrow; r += NWaves) {
    uint32_t base = 0u;
    for (uint32_t b0 = 0u; b0 < nw_row; b0 += 32u) {
      const uint32_t idx = b0 + lane;
      const uint32_t cv = (idx < nw_row) ? tmp[r * nw_row + idx] : 0u;
      const uint32_t ci = wave_incl_scan_u32_dpp(cv, lane);
      if (idx < nw_row) tmp[r * nw_row + idx] = base + (ci - cv);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
      base += (uint32_t)__builtin_amdgcn_readlane((int)ci, 31);
#else
      base += __shfl(ci, 31, 32);
#endif
    }
  }
  lds_barrier();

  for (uint32_t chunk = w; chunk < n_chunks; chunk += NWaves) {
    const uint32_t r = chunk / nw_row;
    const uint32_t blk = chunk - r * nw_row;
    if (blk > 0u) {
      const uint32_t c = (blk << 5) + lane;
      if (c < n) a[r * n + c] += tmp[r * nw_row + blk];
    }
  }
  lds_barrier();
}

// The dynamic LDS block, carved in one place so the host's size calculation and the kernel's
// addressing cannot drift.
struct PlanLds {
  uint32_t* counts;      // [n_expert] slots routed to each expert
  uint32_t* start;       // [n_expert] that expert's first arena column
  uint32_t* fill;        // [n_expert] running slot cursor across phase C's groups
  uint32_t* uniq;        // [n_expert] the expert at each index, residents first
  uint32_t* tc;          // [8][n_expert] tiles each uniq entry puts in each (class, bucket)
  uint32_t* run;         // [nb_tok+1] (aliases tc[2*NE..8*NE) + gm, disjoint Phases C/D-E/F)
  uint32_t* tmp;         // scan scratch, the largest of the above
  unsigned long long* gm;  // [n_expert] phase C's per-group token mask
};

__device__ inline PlanLds plan_lds(char* raw, uint32_t n_expert, uint32_t nb_tok) {
  PlanLds L;
  uint32_t* p = (uint32_t*)raw;
  L.counts = p; p += n_expert;
  L.start = p; p += n_expert;
  L.fill = p; p += n_expert;
  L.uniq = p; p += n_expert;
  L.tc = p;
  // Base is 4*NE uint32s from 16B-aligned raw; tc + 8*NE is 12*NE uint32s = 48*NE B (8B-aligned).
  L.gm = (unsigned long long*)(L.tc + 8u * n_expert);
  // Union-alias L.run over L.tc[2*NE..8*NE) + L.gm (Phase C ends before D; Phase E ends before F).
  L.run = L.tc + 2u * n_expert;
  const uint32_t alias_words = (8u * n_expert > nb_tok + 1u) ? (8u * n_expert) : (nb_tok + 1u);
  p = L.run + alias_words;
  const uint32_t nw_e = (n_expert + 31u) >> 5;
  const uint32_t nw_t = (nb_tok + 32u) >> 5;
  const uint32_t t1 = (8u * nw_e > nw_t) ? (8u * nw_e) : nw_t;
  const uint32_t tmpn = (n_expert > t1) ? n_expert : t1;
  L.tmp = p; p += tmpn;
  return L;
}

constexpr uint32_t kNone = 0xffffffffu;

__device__ __forceinline__ bool plc_is_skip(uint64_t pv, uint8_t ep_mode) {
  if (ep_mode == 2u) return (pv & kPlcEpFullBit) == 0ull;
  return (pv & kPlcSkipPeerBit) != 0ull;
}

__device__ __forceinline__ bool plc_is_ep_dual(uint64_t pv, uint8_t ep_mode) {
  return (ep_mode == 0u) && ((pv & kPlcEpFullBit) != 0ull);
}

__device__ __forceinline__ void actring_publish_head(unsigned long long* head_ptr,
                                                     unsigned long long next_head,
                                                     bool fast_act_rel) {
  __syncthreads();
  if (!threadIdx.x) {
    if (fast_act_rel) {
#ifdef __HIP_DEVICE_COMPILE__
      asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
      __hip_atomic_store(head_ptr, next_head, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
      __threadfence_system();
      *head_ptr = next_head;
    }
  }
}

__global__ __launch_bounds__(kPlanThreads) void moe_plan_kernel(MoePlanArgs a,
                                                               uint32_t last_group_res,
                                                               uint32_t last_group_hyb,
                                                               bool fast_act_rel) {
  extern __shared__ char raw[];
  const uint32_t NE = a.n_expert, NB = a.nb_tok, K = a.k, TOTAL = NB * K;
  PlanLds L = plan_lds(raw, NE, NB);
  const uint64_t* __restrict__ plc = a.plc + (size_t)a.layer * NE;

  // ---- A. histogram ----------------------------------------------------------------------------
  for (uint32_t e = threadIdx.x; e < NE; e += kPlanThreads) {
    L.counts[e] = 0u; L.fill[e] = 0u; L.gm[e] = 0ull;
  }
  aff::lds_barrier();
  for (uint32_t i = threadIdx.x; i < TOTAL; i += kPlanThreads) {
    const uint32_t e = a.sel[i];
    if (e < NE) atomicAdd(&L.counts[e], 1u);
  }
  aff::lds_barrier();

  // ---- B. uniq, and the prefix that fixes start[e] ----------------------------------------------
  //
  // The host builds `uniq` by scanning the slot list once per class and sorting each run. Walking
  // the experts in order instead produces the identical list with no sort, because "ascending
  // within the class" is the whole of the ordering.
  //
  // `tc` is borrowed as the scan input: row 0 marks residents, row 1 marks pooled.
  for (uint32_t e = threadIdx.x; e < NE; e += kPlanThreads) {
    const uint64_t pv = plc[e];
    const uint32_t live = L.counts[e] ? 1u : 0u;
    if (plc_is_skip(pv, a.ep_mode)) {
      L.tc[e] = 0u;
      L.tc[NE + e] = 0u;
      L.counts[e] = 0u;
      continue;
    }
    const uint32_t res = (pv & kPlcResidentBit) ? 1u : 0u;
    L.tc[e] = live & res;                                  // row 0: resident and routed to
    L.tc[NE + e] = live & (res ^ 1u) & (pv ? 1u : 0u);     // row 1: pooled and routed to
    // NEITHER TIER. The engine's invariant is that no expert reachable by a live dispatch is on
    // disk, and the host pass aborts when one is. A kernel cannot abort, so it records and the host
    // reads this whenever it next looks — which is not on the dispatch path. `counts` is cleared
    // with it so every phase downstream behaves as though the expert were not routed to at all,
    // rather than handing it an arena column and a null base pointer.
    if (live && !pv) { atomicAdd(&a.status->bad, 1u); L.counts[e] = 0u; }
  }
  aff::lds_barrier();
  wg_excl_scan(L.tc, L.tmp, NE, 2u);
  // The scan is exclusive, so the totals have to be recovered from the last entry plus its own flag,
  // and that flag is gone. Recompute both counts directly; NE is 256 and this is one pass.
  __shared__ uint32_t s_nres, s_npool, s_taken, s_ntile[2];
  if (!threadIdx.x) { s_nres = 0u; s_npool = 0u; s_taken = 0u; s_ntile[0] = 0u; s_ntile[1] = 0u; }
  aff::lds_barrier();
  for (uint32_t e = threadIdx.x; e < NE; e += kPlanThreads) {
    const uint64_t pv = plc[e];
    if (!L.counts[e]) continue;
    const uint32_t span = plc_is_ep_dual(pv, a.ep_mode) ? (L.counts[e] * 2u) : L.counts[e];
    atomicAdd(&s_taken, span);
    if (pv & kPlcResidentBit) atomicAdd(&s_nres, 1u);
    else if (pv) atomicAdd(&s_npool, 1u);
  }
  aff::lds_barrier();
  const uint32_t n_res = s_nres, n_uniq = s_nres + s_npool;
  for (uint32_t e = threadIdx.x; e < NE; e += kPlanThreads) {
    const uint64_t pv = plc[e];
    if (!L.counts[e] || !pv) continue;
    const uint32_t j = (pv & kPlcResidentBit) ? L.tc[e] : n_res + L.tc[NE + e];
    L.uniq[j] = e;
  }
  aff::lds_barrier();
  // start[e] = prefix of slot spans in uniq order. Permute into `tmp`, scan, permute back.
  for (uint32_t j = threadIdx.x; j < n_uniq; j += kPlanThreads) {
    const uint32_t e = L.uniq[j];
    L.start[j] = plc_is_ep_dual(plc[e], a.ep_mode) ? (L.counts[e] * 2u) : L.counts[e];
  }
  for (uint32_t j = n_uniq + threadIdx.x; j < NE; j += kPlanThreads) L.start[j] = 0u;
  aff::lds_barrier();
  wg_excl_scan(L.start, L.tmp, NE, 1u);
  // `start` is indexed by uniq position at this point; fold it back onto the expert id.
  for (uint32_t j = threadIdx.x; j < n_uniq; j += kPlanThreads) L.tmp[L.uniq[j]] = L.start[j];
  aff::lds_barrier();
  for (uint32_t e = threadIdx.x; e < NE; e += kPlanThreads) L.start[e] = L.tmp[e];
  aff::lds_barrier();

  // ---- C. the arena column of every slot --------------------------------------------------------
  //
  // Column = start[e] + (how many earlier slots chose e). The host keeps a per-expert cursor and
  // walks the slots in order; a kernel cannot, so the tokens are taken kPlanGroup at a time and the
  // rank inside a group comes from a popcount. That is exact rather than approximate because a
  // token's top-k experts are distinct: expert e is named by at most one slot per token, so one bit
  // per token is a complete record of the group, and ascending token order IS ascending slot order.
  for (uint32_t g0 = 0; g0 < NB; g0 += kPlanGroup) {
    const uint32_t gn = (NB - g0 < kPlanGroup) ? NB - g0 : kPlanGroup;
    for (uint32_t i = threadIdx.x; i < gn * K; i += kPlanThreads) {
      const uint32_t e = a.sel[(size_t)(g0 + i / K) * K + i % K];
      if (e < NE && L.counts[e]) atomicOr(&L.gm[e], 1ull << (i / K));
    }
    aff::lds_barrier();
    for (uint32_t i = threadIdx.x; i < gn * K; i += kPlanThreads) {
      const uint32_t b = i / K, t = g0 + b;
      const size_t s = (size_t)t * K + i % K;
      const uint32_t e = a.sel[s];
      if (e >= NE || !L.counts[e]) { a.slot_col[s] = kNone; continue; }
      const unsigned long long below = L.gm[e] & ((1ull << b) - 1ull);
      const uint32_t col = L.start[e] + L.fill[e] + (uint32_t)__popcll(below);
      a.slot_col[s] = col;
      a.tok[col] = t;
      a.wt_out[col] = a.wt[s];
      if (plc_is_ep_dual(plc[e], a.ep_mode)) {
        const uint32_t col2 = col + L.counts[e];
        a.tok[col2] = t;
        a.wt_out[col2] = a.wt[s];
      }
    }
    // Global stores to a.slot_col/a.tok/a.wt_out must be visible across waves before Phase D/E reads a.slot_col.
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < NE; e += kPlanThreads) {
      L.fill[e] += (uint32_t)__popcll(L.gm[e]);
      L.gm[e] = 0ull;
    }
    aff::lds_barrier();
  }
  const uint32_t taken = s_taken;
  const uint32_t eff_ld = a.arena_ld ? a.arena_ld : taken;
  // The down tiles read the SwiGLU arena, which is indexed by slot rather than by token, so their
  // token list is the identity.
  for (uint32_t s = threadIdx.x; s < taken; s += kPlanThreads) a.tok[eff_ld + s] = s;

  // ---- D. run: the per-token slot prefix ---------------------------------------------------------
  // The scan input is the per-token COUNT at index t — not at t+1, which is where the host
  // accumulates it before summing in place. An exclusive scan of the counts gives
  // run[t] = sum of counts below t directly, and run[NB] = taken, which is what run[] means:
  // token t owns ord[run[t] .. run[t+1]).
  for (uint32_t t = threadIdx.x; t <= NB; t += kPlanThreads) L.run[t] = 0u;
  aff::lds_barrier();
  for (uint32_t t = threadIdx.x; t < NB; t += kPlanThreads) {
    uint32_t n = 0;
    for (uint32_t j = 0; j < K; ++j) {
      const size_t s = (size_t)t * K + j;
      if (a.slot_col[s] != kNone) {
        const uint32_t e = a.sel[s];
        n += (e < NE && plc_is_ep_dual(plc[e], a.ep_mode)) ? 2u : 1u;
      }
    }
    L.run[t] = n;
  }
  // Keep full barrier after global reads/a.tok global stores before Phase D scan & Phase E global writes.
  __syncthreads();
  wg_excl_scan(L.run, L.tmp, NB + 1u, 1u);
  for (uint32_t t = threadIdx.x; t <= NB; t += kPlanThreads) a.run[t] = L.run[t];

  // ---- E. ord: each token's slots in ascending column --------------------------------------------
  //
  // At most K (or 2*K under EP-Full dual-emit, <= kMoePlanMaxK) per token, so an insertion sort in
  // registers by one thread per token.
  for (uint32_t t = threadIdx.x; t < NB; t += kPlanThreads) {
    uint32_t c[kMoePlanMaxK], n = 0;
    auto ins = [&](uint32_t v) {
      if (n >= kMoePlanMaxK) return;
      uint32_t m = n++;
      while (m && c[m - 1] > v) { c[m] = c[m - 1]; --m; }
      c[m] = v;
    };
    for (uint32_t j = 0; j < K; ++j) {
      const size_t s = (size_t)t * K + j;
      const uint32_t v = a.slot_col[s];
      if (v == kNone) continue;
      ins(v);
      const uint32_t e = a.sel[s];
      if (e < NE && plc_is_ep_dual(plc[e], a.ep_mode)) ins(v + L.counts[e]);
    }
    const uint32_t base = L.run[t];
    for (uint32_t m = 0; m < n; ++m) a.ord[base + m] = c[m];
  }

  // ---- F. tiles ----------------------------------------------------------------------------------
  //
  // Expert e with counts[e] = q*64 + r puts q full tiles in bucket 2 and, when r is non-zero, one
  // tile of width r in bucket(r). `tc[cls*4 + b][j]` is what uniq entry j contributes to each, and
  // the scan over j turns that into the offset of j's first tile in that group — which reproduces
  // the host's stable sort, whose order within a group is exactly (uniq index, then offset).
  aff::lds_barrier();
  for (uint32_t i = threadIdx.x; i < 8u * NE; i += kPlanThreads) L.tc[i] = 0u;
  aff::lds_barrier();
  const uint32_t n_pool = n_uniq - n_res;
  for (uint32_t j = threadIdx.x; j < n_uniq; j += kPlanThreads) {
    const uint32_t e = L.uniq[j], c = L.counts[e];
    const bool is_pooled = (j >= n_res);
    if (a.skip_pooled_tiles && is_pooled) continue;
    const uint32_t cls = is_pooled ? 1u : 0u;
    const uint32_t emit_cls = a.unified_stream ? 0u : cls;
    const uint32_t u = a.unified_stream ? (is_pooled ? (j - n_res) : (j + n_pool)) : j;
    const bool tile128 = (cls == 0u) ? a.res_tile128 : a.hybrid_tile128;
    const uint32_t wmax = tile128 ? 128u : kExpertWmmaTok;
    const uint32_t full_b = tile128 ? 3u : 2u;
    const uint32_t q = c / wmax, r = c % wmax;
    const uint32_t mult = plc_is_ep_dual(plc[e], a.ep_mode) ? 2u : 1u;
    // One thread owns j, so these accumulate rather than race — and they DO have to accumulate:
    // when the remainder lands in `full_b` it sits in the same row as the full tiles.
    L.tc[(emit_cls * 4u + full_b) * NE + u] += q * mult;
    if (r) L.tc[(emit_cls * 4u + plan_bucket(r)) * NE + u] += mult;
  }
  aff::lds_barrier();
  // The per-group totals, needed both for `bbeg` and for the pad. Recomputed rather than recovered
  // from the scan, for the same reason as in phase B.
  __shared__ uint32_t s_gtot[8];
  for (uint32_t b = threadIdx.x; b < 8u; b += kPlanThreads) s_gtot[b] = 0u;
  aff::lds_barrier();
  const uint32_t n_scan_rows = a.unified_stream ? 4u : 8u;
  for (uint32_t i = threadIdx.x; i < n_scan_rows * NE; i += kPlanThreads)
    if (L.tc[i]) atomicAdd(&s_gtot[i / NE], L.tc[i]);
  aff::lds_barrier();
  wg_excl_scan(L.tc, L.tmp, NE, n_scan_rows);
  __shared__ uint32_t s_npref, s_elig;
  if (!threadIdx.x) {
    s_npref = 0u;
    s_elig = 0u;
    for (uint32_t cls = 0; cls < 2; ++cls)
      s_ntile[cls] = s_gtot[cls * 4] + s_gtot[cls * 4 + 1] + s_gtot[cls * 4 + 2] +
                     s_gtot[cls * 4 + 3];
  }
  aff::lds_barrier();

  const uint32_t cap = a.tile_cap;
  const bool custom_caps = a.plane_stride > 0u;
  const uint32_t pstride = custom_caps ? a.plane_stride : 8u * cap;
  const bool split_phase_pref =
      (a.pref_cap_dn > 0u && a.shard.data_off[2] > 0u && a.shard.stride > a.shard.data_off[2]);
  const uint32_t max_pref_cap =
      split_phase_pref ? (a.pref_cap_dn > a.pref_cap ? a.pref_cap_dn : a.pref_cap) : a.pref_cap;
  const bool pref_on = (!a.skip_pooled_tiles && a.pref_slab && a.pref_src && max_pref_cap > 0u && n_uniq > n_res);
  const uint32_t min_pref_hits =
      (a.pref_min_tok > a.pref_min_hits) ? a.pref_min_tok : a.pref_min_hits;
  const bool rank_pref =
      pref_on && (min_pref_hits > 0u || (n_uniq - n_res) > a.pref_cap ||
                  (split_phase_pref && (n_uniq - n_res) > a.pref_cap_dn));
  if (rank_pref) {
    // O(P) 2-level histogram ranking over `ce >> 6` (130 bins covering up to 8319 tokens) and
    // `ce & 63` in the cutoff bin, with Wave32 ballot deterministic ascending-expert tie-break.
    constexpr uint32_t kPrefHistBins = 130u;
    constexpr uint32_t kPrefSubBins = 64u;
    __shared__ uint32_t s_pref_hist[kPrefHistBins];
    __shared__ uint32_t s_sub_hist[kPrefSubBins];
    __shared__ uint32_t s_tie_wpop[16], s_tie_woff[16];
    __shared__ uint32_t s_cut_bin, s_sub_cut, s_tie_base, s_tie_rem;
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < kPrefHistBins; b += kPlanThreads) s_pref_hist[b] = 0u;
    for (uint32_t b = tid; b < kPrefSubBins; b += kPlanThreads) s_sub_hist[b] = 0u;
    aff::lds_barrier();

    const uint32_t j_me = n_res + tid;
    const bool me_valid = (j_me < n_uniq);
    uint32_t e_me = 0u, ce_me = 0u, bin_me = 0u;
    bool elig_me = false;
    if (me_valid) {
      e_me = L.uniq[j_me];
      ce_me = L.counts[e_me];
      if (ce_me >= min_pref_hits) {
        elig_me = true;
        atomicAdd(&s_elig, 1u);
        bin_me = (ce_me >> 6) < kPrefHistBins ? (ce_me >> 6) : (kPrefHistBins - 1u);
        atomicAdd(&s_pref_hist[bin_me], 1u);
      } else {
        L.fill[e_me] = kNone;
      }
    }
    aff::lds_barrier();

    const uint32_t elig = s_elig;
    const uint32_t nw = (n_pool + 31u) >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    if (elig <= max_pref_cap) {
      const uint32_t mask = (uint32_t)__ballot(elig_me);
      if (wave < nw && lane == 0u) s_tie_wpop[wave] = (uint32_t)__popc(mask);
      aff::lds_barrier();
      if (!tid) {
        uint32_t run = 0u;
        for (uint32_t w = 0u; w < nw; ++w) {
          s_tie_woff[w] = run;
          run += s_tie_wpop[w];
        }
        s_npref = elig;
      }
      aff::lds_barrier();
      if (elig_me) {
        L.fill[e_me] = s_tie_woff[wave] + (uint32_t)__popc(mask & ((1u << lane) - 1u));
      }
      aff::lds_barrier();
    } else {
      if (!tid) {
        uint32_t above = 0u;
        uint32_t cut = 0u;
        for (uint32_t b = kPrefHistBins; b-- > 0u;) {
          const uint32_t cnt = s_pref_hist[b];
          s_pref_hist[b] = above;
          if (above < max_pref_cap && above + cnt >= max_pref_cap) {
            cut = b;
            break;
          }
          above += cnt;
        }
        s_cut_bin = cut;
        s_npref = max_pref_cap;
      }
      aff::lds_barrier();

      const uint32_t cut_bin = s_cut_bin;
      if (elig_me && bin_me == cut_bin) {
        atomicAdd(&s_sub_hist[ce_me & 63u], 1u);
      }
      aff::lds_barrier();

      if (!tid) {
        uint32_t sub_above = s_pref_hist[cut_bin];
        uint32_t sub_cut = 0u;
        for (uint32_t sb = kPrefSubBins; sb-- > 0u;) {
          const uint32_t cnt = s_sub_hist[sb];
          s_sub_hist[sb] = sub_above;
          if (sub_above < max_pref_cap && sub_above + cnt >= max_pref_cap) {
            sub_cut = sb;
            s_tie_base = sub_above;
            s_tie_rem = max_pref_cap - sub_above;
            break;
          }
          sub_above += cnt;
        }
        s_sub_cut = sub_cut;
      }
      aff::lds_barrier();

      const uint32_t sub_cut = s_sub_cut;
      const uint32_t sub_me = ce_me & 63u;
      const bool in_tie = elig_me && (bin_me == cut_bin) && (sub_me == sub_cut);
      const uint32_t mask = (uint32_t)__ballot(in_tie);
      if (wave < nw && lane == 0u) s_tie_wpop[wave] = (uint32_t)__popc(mask);
      aff::lds_barrier();
      if (!tid) {
        uint32_t run = 0u;
        for (uint32_t w = 0u; w < nw; ++w) {
          s_tie_woff[w] = run;
          run += s_tie_wpop[w];
        }
      }
      aff::lds_barrier();

      if (elig_me) {
        uint32_t pidx = kNone;
        if (bin_me > cut_bin) {
          pidx = atomicAdd(&s_pref_hist[bin_me], 1u);
        } else if (bin_me == cut_bin) {
          if (sub_me > sub_cut) {
            pidx = atomicAdd(&s_sub_hist[sub_me], 1u);
          } else if (sub_me == sub_cut) {
            const uint32_t trank = s_tie_woff[wave] + (uint32_t)__popc(mask & ((1u << lane) - 1u));
            if (trank < s_tie_rem) pidx = s_tie_base + trank;
          }
        }
        L.fill[e_me] = pidx;
      }
      aff::lds_barrier();
    }
  } else if (pref_on) {
    if (!threadIdx.x) s_npref = n_pool;
  }
  for (uint32_t j = threadIdx.x; j < n_uniq; j += kPlanThreads) {
    const uint32_t e = L.uniq[j], c = L.counts[e];
    const bool is_pooled = (j >= n_res);
    if (a.skip_pooled_tiles && is_pooled) continue;
    const uint32_t cls = is_pooled ? 1u : 0u;
    const uint32_t emit_cls = a.unified_stream ? 0u : cls;
    const uint32_t u = a.unified_stream ? (is_pooled ? (j - n_res) : (j + n_pool)) : j;
    const bool tile128 = (cls == 0u) ? a.res_tile128 : a.hybrid_tile128;
    const uint32_t wmax = tile128 ? 128u : kExpertWmmaTok;
    const uint32_t full_b = tile128 ? 3u : 2u;
    const uint32_t q = c / wmax, r = c % wmax;
    const uint64_t pv = plc[e];
    const uint32_t mult = plc_is_ep_dual(pv, a.ep_mode) ? 2u : 1u;
    uint8_t* base = (uint8_t*)(uintptr_t)(pv & kPlcAddrMask);
    if (a.ep_mode == 2u) base += a.shard.stride;
    uint8_t* base_gu = base;
    uint8_t* base_dn = base;
    if (cls == 1u && a.pref_slab && a.pref_src && max_pref_cap > 0u) {
      const uint32_t pidx = rank_pref ? L.fill[e] : (j - n_res);
      if (pidx < max_pref_cap) {
        a.pref_src[pidx] = base;
      }
      if (split_phase_pref) {
        if (pidx < a.pref_cap) {
          base_gu = a.pref_slab + (size_t)pidx * a.shard.data_off[2];
        }
        if (pidx < a.pref_cap_dn) {
          const uint32_t dn_stride = a.shard.stride - a.shard.data_off[2];
          base_dn = a.pref_slab + (size_t)pidx * dn_stride - a.shard.data_off[2];
        }
      } else if (pidx < a.pref_cap) {
        base_gu = a.pref_slab + (size_t)pidx * a.shard.stride;
        base_dn = base_gu;
      }
    }
    const bool cache_pooled_multi = is_pooled && (c > 128u);
    auto emit = [&](uint32_t grp, uint32_t slot, uint32_t off, uint32_t nt,
                    uint8_t* hbase_gu, uint8_t* hbase_dn) {
      const uint32_t gcap = custom_caps ? a.group_cap[grp] : cap;
      if (slot >= gcap) return;
      const uint32_t goff = custom_caps ? a.group_off[grp] : grp * cap;
      const uint32_t at = goff + slot;
      for (uint32_t pl = 0; pl < 3; ++pl) {
        uint8_t* const pbase = (pl == 2u) ? hbase_dn : hbase_gu;
        ExpertTile& T = a.tiles[(size_t)pl * pstride + at];
        T.data = pbase + a.shard.data_off[pl];
        T.fields = pbase + a.shard.scale_off[pl];
        T.rscales = (const uint16_t*)(pbase + a.shard.rscale_off[pl]);
        // gate and up read the chunk's token columns; down reads the slot arena, so its token list
        // is the identity half of `tok`.
        T.tok = a.tok + (pl == 2u ? eff_ld : 0u) + off;
        T.y = (pl == 0u) ? (a.bg + off)
            : (pl == 1u) ? (a.bu + off)
                         : (a.bydn + (a.dn_slot_major_dim
                                          ? (size_t)off * a.dn_slot_major_dim
                                          : (size_t)off));
        T.nt = nt;
        const bool cp =
            (c > 128u) && ((is_pooled && (pbase == base)) ? cache_pooled_multi : a.res_mall_multi);
        T.ld = eff_ld | (cp ? kExpertTileCachePooledBit : 0u);
      }
    };
    // Within its own region a group starts at 0, so the scan offset IS the slot.
    const uint32_t sf = L.tc[(emit_cls * 4u + full_b) * NE + u];
    const uint32_t b_rem = r ? plan_bucket(r) : 99u;
    const uint32_t per_half_full = q + ((r && b_rem == full_b) ? 1u : 0u);
    for (uint32_t h = 0u; h < mult; ++h) {
      uint8_t* const hbase_gu = base_gu + (size_t)h * a.shard.stride;
      uint8_t* const hbase_dn = base_dn + (size_t)h * a.shard.stride;
      const uint32_t hoff = L.start[e] + h * c;
      for (uint32_t i = 0; i < q; ++i)
        emit(emit_cls * 4u + full_b, sf + h * per_half_full + i, hoff + i * wmax, wmax,
             hbase_gu, hbase_dn);
      if (r) {
        const uint32_t at = (b_rem == full_b)
                                ? (sf + h * per_half_full + q)
                                : (L.tc[(emit_cls * 4u + b_rem) * NE + u] + h);
        emit(emit_cls * 4u + b_rem, at, hoff + q * wmax, r, hbase_gu, hbase_dn);
      }
    }
  }
  aff::lds_barrier();

  // ---- A1: compact active-pooled-expert bitmask + metadata for double-buffered SDMA ring --------
  if (a.pool_plan_out) {
    __shared__ unsigned long long s_pmask[8];
    if (threadIdx.x < 8u) s_pmask[threadIdx.x] = 0ull;
    aff::lds_barrier();
    const uint32_t n_lim = (NE < kActExperts) ? NE : kActExperts;
    for (uint32_t e = threadIdx.x; e < n_lim; e += kPlanThreads) {
      const uint64_t pv = plc[e];
      const uint32_t c = L.counts[e];
      const bool is_p = (c > 0u) && (pv != 0ull) && ((pv & (kPlcResidentBit | kPlcSkipPeerBit)) == 0ull);
      if (is_p) {
        atomicOr(&s_pmask[e >> 6], 1ull << (e & 63u));
        a.pool_plan_out->counts[e] = (uint16_t)(c > 65535u ? 65535u : c);
        a.pool_plan_out->start[e] = L.start[e];
      } else {
        a.pool_plan_out->counts[e] = 0u;
        a.pool_plan_out->start[e] = 0u;
      }
    }
    aff::lds_barrier();
    if (threadIdx.x < 8u) {
      a.pool_plan_out->pool_mask[threadIdx.x] = s_pmask[threadIdx.x];
    }
    if (!threadIdx.x) {
      const uint32_t n_res_slots = (n_res < n_uniq) ? L.start[L.uniq[n_res]] : taken;
      a.pool_plan_out->taken = taken;
      a.pool_plan_out->n_res_slots = n_res_slots;
      a.pool_plan_out->n_pool = n_pool;
      a.pool_plan_out->bad = a.status->bad;
    }
  }

  // ---- G. the pad, and the status ----------------------------------------------------------------
  //
  // The host sizes the grid from `tile_cap`, which it can compute without the routing, and the
  // surplus is `nt = 0` — a tile the GEMM returns on before it builds its codebook.
  const uint32_t g_lim = (a.unified_stream || a.skip_pooled_tiles) ? 4u : 8u;
  for (uint32_t g = 0; g < g_lim; ++g) {
    const uint32_t lg = (g < 4u) ? last_group_res : last_group_hyb;
    if ((g & 3u) > lg) continue;
    const uint32_t gcap = custom_caps ? a.group_cap[g] : cap;
    const uint32_t goff = custom_caps ? a.group_off[g] : g * cap;
    for (uint32_t i = s_gtot[g] + threadIdx.x; i < gcap; i += kPlanThreads)
      for (uint32_t pl = 0; pl < 3u; ++pl)
        a.tiles[(size_t)pl * pstride + goff + i].nt = 0u;
  }
  // ---- the activation record ---------------------------------------------------------------------
  //
  // Written after the tiles, so a reader that sees the head has seen a dispatch that was fully
  // planned. The slot is chosen from the head the kernel is ABOUT to publish, which is safe because
  // one workgroup writes this and dispatches are ordered on the stream.
  if (a.act) {
    __shared__ unsigned long long s_head;
    __shared__ uint32_t s_wpop[16];
    __shared__ uint32_t s_woff[16];
    if (!threadIdx.x) {
      s_head = a.act_head ? *a.act_head : a.act->head;
      if (a.act_head) *a.act_head = s_head + 1ull;
    }
    const uint32_t n_act = (NE < kActExperts) ? NE : kActExperts;
    if (a.sparse_act) {
      const uint32_t nw = (n_act + 31u) >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t wave = threadIdx.x >> 5;
      const uint32_t cnt = (threadIdx.x < n_act) ? L.counts[threadIdx.x] : 0u;
      const uint64_t mask = (uint64_t)__ballot(cnt > 0u) & 0xFFFFFFFFull;
      if (wave < nw && lane == 0u) s_wpop[wave] = (uint32_t)__popcll(mask);
      aff::lds_barrier();
      const unsigned long long h = s_head;
      ActRecord* const rec = &a.act->slot[h % kActSlots];
      if (!threadIdx.x) {
        uint32_t run = 0u;
        for (uint32_t w = 0u; w < nw; ++w) {
          s_woff[w] = run;
          run += s_wpop[w];
        }
        rec->layer = a.layer;
        rec->mode = 1u;
        rec->count = run;
        rec->pad = 0u;
      }
      aff::lds_barrier();
      if (cnt > 0u) {
        const uint32_t pos = s_woff[wave] + (uint32_t)__popcll(mask & ((1ull << lane) - 1ull));
        rec->entries[pos].exp = (uint16_t)threadIdx.x;
        rec->entries[pos].cnt = (uint16_t)(cnt > 65535u ? 65535u : cnt);
      }
      // Global/system stores to rec->entries must drain before thread 0 publishes head.
      actring_publish_head(&a.act->head, h + 1ull, fast_act_rel);
    } else {
      aff::lds_barrier();
      const unsigned long long h = s_head;
      ActRecord* const rec = &a.act->slot[h % kActSlots];
      for (uint32_t e = threadIdx.x; e < kActExperts; e += kPlanThreads)
        rec->counts[e] = e < NE ? L.counts[e] : 0u;
      if (!threadIdx.x) {
        rec->layer = a.layer;
        rec->mode = 0u;
        rec->count = n_act;
        rec->pad = 0u;
      }
      // System scope: the reader is the CPU, and a device-scope fence would leave the record in a
      // cache the host cannot see while the head says it is there.
      actring_publish_head(&a.act->head, h + 1ull, fast_act_rel);
    }
  }
  if (!threadIdx.x) {
    const uint32_t n_res_slots = (n_res < n_uniq) ? L.start[L.uniq[n_res]] : taken;
    a.status->taken = taken;
    a.status->n_res = n_res;
    a.status->n_uniq = n_uniq;
    a.status->n_tiles = s_ntile[0] + s_ntile[1];
    a.status->n_pref = s_npref;
    a.status->n_res_slots = n_res_slots;
    a.status->arena_ld = eff_ld;
    for (uint32_t b = 0; b < 8u; ++b) a.counts[b] = s_gtot[b];
    // An overflowing class is a bug in the host's bound, and it has already silently dropped tiles
    // by the time anyone can read this — so it is recorded beside `bad` rather than clamped, and
    // the host treats a non-zero value as fatal.
    for (uint32_t g = 0; g < 8u; ++g) {
      const uint32_t gcap = custom_caps ? a.group_cap[g] : cap;
      if (s_gtot[g] > gcap) a.status->over = 1u;
    }
  }
}

// Narrow plan kernel (NB <= 64, NB*K <= 384): 256 threads (8 waves), `slot_col[384]` staged in
// 1.5 KiB LDS so Phases D/E avoid global-store drain and reload, and active-bucket-only `tc` scan
// (`{0, 4}` for NB <= 16; `{0, 1, 2, 4, 5, 6}` for 16 < NB <= 64).
constexpr uint32_t kNarrowThreads = 256u;
constexpr uint32_t kNarrowWaves = kNarrowThreads / 32u;

struct NarrowPlanLds {
  uint32_t* counts;
  uint32_t* start;
  uint32_t* uniq;
  uint32_t* tc;
  uint32_t* run;
  uint32_t* tmp;
  unsigned long long* gm;
};

__device__ inline NarrowPlanLds narrow_plan_lds(char* raw, uint32_t n_expert, uint32_t nb_tok,
                                                uint32_t tc_rows) {
  NarrowPlanLds L;
  uint32_t* p = (uint32_t*)raw;
  L.counts = p; p += n_expert;
  L.start  = p; p += n_expert;
  L.uniq   = p; p += n_expert;
  L.tc     = p; p += tc_rows * n_expert;
  L.run    = p; p += nb_tok + 1u;
  L.tmp    = p; p += n_expert;
  p += ((uintptr_t)p & 7u) ? 1u : 0u;
  L.gm = (unsigned long long*)p;
  return L;
}

inline bool res_mall_multi_enabled() {
  return AFF_CACHED_ENV_BOOL(res_mall_multi, [] {
    const char* s = std::getenv("AFF_RES_MALL_MULTI");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline int pref_by_min_hits_env() {
  static const int v = []() -> int {
    const char* s = std::getenv("AFF_PREF_BY_MIN_HITS");
    if (!s || !*s) return -1;
    return std::max(0, std::atoi(s));
  }();
  return v;
}

inline bool moe_plan_fast_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_plan_fast, [] {
    const char* s = std::getenv("AFF_MOE_PLAN_FAST");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline bool actring_fast_rel_enabled() {
  return AFF_CACHED_ENV_BOOL(actring_fast_rel, [] {
    const char* s = std::getenv("AFF_ACTRING_FAST_REL");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

template <bool Decode16, bool FastPlan = false>
__global__ __launch_bounds__(kNarrowThreads) void moe_plan_narrow_kernel(
    MoePlanArgs a, uint32_t last_group, bool fast_act_rel) {
  extern __shared__ char raw[];
  __shared__ uint32_t s_slot_col[kMoePlanNarrowMaxSlots];
  __shared__ uint32_t s_nres, s_npool, s_taken;
  __shared__ uint32_t s_gtot[8];

  constexpr uint32_t kTcRows = Decode16 ? 2u : 6u;
  const uint32_t tid = threadIdx.x;
  const uint32_t NE = a.n_expert, NB = a.nb_tok, K = a.k, TOTAL = NB * K;
  NarrowPlanLds L = narrow_plan_lds(raw, NE, NB, kTcRows);
  const uint64_t* __restrict__ plc = a.plc + (size_t)a.layer * NE;

  // ---- A. histogram ----------------------------------------------------------------------------
  if (!tid) { s_nres = 0u; s_npool = 0u; s_taken = 0u; }
  if (tid < 8u) s_gtot[tid] = 0u;
  for (uint32_t e = tid; e < NE; e += kNarrowThreads) {
    L.counts[e] = 0u; L.gm[e] = 0ull;
  }
  aff::lds_barrier();
  for (uint32_t i = tid; i < TOTAL; i += kNarrowThreads) {
    const uint32_t e = a.sel[i];
    if (e < NE) atomicAdd(&L.counts[e], 1u);
  }
  aff::lds_barrier();

  // ---- B. uniq, and the prefix that fixes start[e] ----------------------------------------------
  for (uint32_t e = tid; e < NE; e += kNarrowThreads) {
    const uint64_t pv = plc[e];
    const uint32_t c = L.counts[e];
    const uint32_t live = c ? 1u : 0u;
    if (plc_is_skip(pv, a.ep_mode)) {
      L.tc[e] = 0u;
      L.tc[NE + e] = 0u;
      L.counts[e] = 0u;
      continue;
    }
    const uint32_t res = (pv & kPlcResidentBit) ? 1u : 0u;
    L.tc[e] = live & res;
    L.tc[NE + e] = live & (res ^ 1u) & (pv ? 1u : 0u);
    if (live) {
      if (!pv) {
        atomicAdd(&a.status->bad, 1u);
        L.counts[e] = 0u;
      } else {
        const uint32_t span = plc_is_ep_dual(pv, a.ep_mode) ? (c * 2u) : c;
        atomicAdd(&s_taken, span);
        if (res) atomicAdd(&s_nres, 1u);
        else atomicAdd(&s_npool, 1u);
      }
    }
  }
  aff::lds_barrier();
  wg_excl_scan<kNarrowWaves>(L.tc, L.tmp, NE, 2u);
  const uint32_t n_res = s_nres, n_uniq = s_nres + s_npool;
  for (uint32_t e = tid; e < NE; e += kNarrowThreads) {
    const uint64_t pv = plc[e];
    if (!L.counts[e] || !pv) continue;
    const uint32_t j = (pv & kPlcResidentBit) ? L.tc[e] : n_res + L.tc[NE + e];
    L.uniq[j] = e;
  }
  aff::lds_barrier();

  for (uint32_t j = tid; j < n_uniq; j += kNarrowThreads) {
    const uint32_t e = L.uniq[j];
    L.start[j] = plc_is_ep_dual(plc[e], a.ep_mode) ? (L.counts[e] * 2u) : L.counts[e];
  }
  if constexpr (FastPlan && Decode16) {
    const uint32_t scan_n = n_uniq ? n_uniq : 1u;
    for (uint32_t j = n_uniq + tid; j < scan_n; j += kNarrowThreads) L.start[j] = 0u;
    aff::lds_barrier();
    wg_excl_scan<kNarrowWaves>(L.start, L.tmp, scan_n, 1u);
    for (uint32_t j = tid; j < n_uniq; j += kNarrowThreads) L.tmp[L.uniq[j]] = L.start[j];
    aff::lds_barrier();
  } else {
    for (uint32_t j = n_uniq + tid; j < NE; j += kNarrowThreads) L.start[j] = 0u;
    aff::lds_barrier();
    wg_excl_scan<kNarrowWaves>(L.start, L.tmp, NE, 1u);
    for (uint32_t j = tid; j < n_uniq; j += kNarrowThreads) L.tmp[L.uniq[j]] = L.start[j];
    aff::lds_barrier();
    for (uint32_t e = tid; e < NE; e += kNarrowThreads) L.start[e] = L.tmp[e];
    aff::lds_barrier();
  }
  uint32_t* const s_exp_start = (FastPlan && Decode16) ? L.tmp : L.start;

  // ---- C. single-group arena column, staged into LDS slot_col[384] -------------------------------
  for (uint32_t i = tid; i < TOTAL; i += kNarrowThreads) {
    const uint32_t e = a.sel[i];
    if (e < NE && L.counts[e]) atomicOr(&L.gm[e], 1ull << (i / K));
  }
  aff::lds_barrier();
  for (uint32_t i = tid; i < TOTAL; i += kNarrowThreads) {
    const uint32_t t = i / K;
    const uint32_t e = a.sel[i];
    if (e >= NE || !L.counts[e]) {
      s_slot_col[i] = kNone;
      a.slot_col[i] = kNone;
      continue;
    }
    const unsigned long long below = L.gm[e] & ((1ull << t) - 1ull);
    const uint32_t col = s_exp_start[e] + (uint32_t)__popcll(below);
    s_slot_col[i] = col;
    a.slot_col[i] = col;
    a.tok[col] = t;
    a.wt_out[col] = a.wt[i];
    if (plc_is_ep_dual(plc[e], a.ep_mode)) {
      const uint32_t col2 = col + L.counts[e];
      a.tok[col2] = t;
      a.wt_out[col2] = a.wt[i];
    }
  }
  const uint32_t taken = s_taken;
  const uint32_t eff_ld = a.arena_ld ? a.arena_ld : taken;
  for (uint32_t s = tid; s < taken; s += kNarrowThreads) a.tok[eff_ld + s] = s;
  // Pure LDS barrier: Phases D and E read s_slot_col from LDS instead of draining global stores.
  aff::lds_barrier();

  // ---- D & E. run + ord --------------------------------------------------------------------------
  if constexpr (FastPlan && Decode16) {
    // NB <= 16 fits inside Wave 0; compute per-token prefix sum and sorted slot order in registers
    // with zero extra LDS barriers.
    if (tid < NB) {
      uint32_t c[kMoePlanMaxK], n = 0u;
      for (uint32_t j = 0u; j < K; ++j) {
        const uint32_t v = s_slot_col[tid * K + j];
        if (v == kNone) continue;
        uint32_t m = n++;
        while (m && c[m - 1u] > v) { c[m] = c[m - 1u]; --m; }
        c[m] = v;
      }
      uint32_t inc = n;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
      inc += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)inc, 0x111, 0xF, 0xF, true);
      inc += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)inc, 0x112, 0xF, 0xF, true);
      inc += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)inc, 0x114, 0xF, 0xF, true);
      inc += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)inc, 0x118, 0xF, 0xF, true);
#else
      #pragma unroll
      for (uint32_t d = 1u; d <= 8u; d <<= 1) {
        const uint32_t up = __shfl_up(inc, d, 32);
        if ((tid & 31u) >= d) inc += up;
      }
#endif
      const uint32_t base = inc - n;
      a.run[tid] = base;
      if (tid + 1u == NB) a.run[NB] = inc;
      for (uint32_t m = 0u; m < n; ++m) a.ord[base + m] = c[m];
    }
  } else {
    if (tid < NB) {
      uint32_t n = 0u;
      for (uint32_t j = 0u; j < K; ++j) {
        const uint32_t s = tid * K + j;
        if (s_slot_col[s] != kNone) {
          const uint32_t e = a.sel[s];
          n += (e < NE && plc_is_ep_dual(plc[e], a.ep_mode)) ? 2u : 1u;
        }
      }
      L.run[tid] = n;
    } else if (tid == NB) {
      L.run[NB] = 0u;
    }
    aff::lds_barrier();
    wg_excl_scan<kNarrowWaves>(L.run, L.tmp, NB + 1u, 1u);
    if (tid <= NB) a.run[tid] = L.run[tid];

    // ---- E. ord: each token's slots in ascending column ------------------------------------------
    if (tid < NB) {
      uint32_t c[kMoePlanMaxK], n = 0u;
      auto ins = [&](uint32_t v) {
        if (n >= kMoePlanMaxK) return;
        uint32_t m = n++;
        while (m && c[m - 1u] > v) { c[m] = c[m - 1u]; --m; }
        c[m] = v;
      };
      for (uint32_t j = 0u; j < K; ++j) {
        const uint32_t s = tid * K + j;
        const uint32_t v = s_slot_col[s];
        if (v == kNone) continue;
        ins(v);
        const uint32_t e = a.sel[s];
        if (e < NE && plc_is_ep_dual(plc[e], a.ep_mode)) ins(v + L.counts[e]);
      }
      const uint32_t base = L.run[tid];
      for (uint32_t m = 0u; m < n; ++m) a.ord[base + m] = c[m];
    }
  }

  // ---- F. tiles (active buckets only) ------------------------------------------------------------
  const uint32_t n_pool = n_uniq - n_res;
  if constexpr (FastPlan && Decode16) {
    if (!tid) {
      s_gtot[0] = a.unified_stream ? n_uniq : n_res;
      s_gtot[4] = a.unified_stream ? 0u : n_pool;
    }
  } else {
    aff::lds_barrier();
    for (uint32_t i = tid; i < kTcRows * NE; i += kNarrowThreads) L.tc[i] = 0u;
    aff::lds_barrier();
    for (uint32_t j = tid; j < n_uniq; j += kNarrowThreads) {
      const uint32_t e = L.uniq[j], c = L.counts[e];
      const bool is_pooled = (j >= n_res);
      const uint32_t emit_cls = a.unified_stream ? 0u : (is_pooled ? 1u : 0u);
      const uint32_t u = a.unified_stream ? (is_pooled ? (j - n_res) : (j + n_pool)) : j;
      const uint32_t mult = plc_is_ep_dual(plc[e], a.ep_mode) ? 2u : 1u;
      if constexpr (Decode16) {
        L.tc[emit_cls * NE + u] = mult;
        atomicAdd(&s_gtot[emit_cls * 4u], mult);
      } else {
        const uint32_t q = c / kExpertWmmaTok, r = c % kExpertWmmaTok;
        if (q) {
          L.tc[(emit_cls * 3u + 2u) * NE + u] += q * mult;
          atomicAdd(&s_gtot[emit_cls * 4u + 2u], q * mult);
        }
        if (r) {
          const uint32_t b = plan_bucket(r);
          L.tc[(emit_cls * 3u + b) * NE + u] += mult;
          atomicAdd(&s_gtot[emit_cls * 4u + b], mult);
        }
      }
    }
    aff::lds_barrier();
    const uint32_t n_narrow_scan = a.unified_stream ? (Decode16 ? 1u : 3u) : kTcRows;
    wg_excl_scan<kNarrowWaves>(L.tc, L.tmp, NE, n_narrow_scan);
  }

  const uint32_t cap = a.tile_cap;
  const bool custom_caps = a.plane_stride > 0u;
  const uint32_t pstride = custom_caps ? a.plane_stride : 8u * cap;
  const bool split_phase_pref =
      (a.pref_cap_dn > 0u && a.shard.data_off[2] > 0u && a.shard.stride > a.shard.data_off[2]);
  const uint32_t max_pref_cap =
      split_phase_pref ? (a.pref_cap_dn > a.pref_cap ? a.pref_cap_dn : a.pref_cap) : a.pref_cap;
  const uint32_t min_pref_hits =
      (a.pref_min_tok > a.pref_min_hits) ? a.pref_min_tok : a.pref_min_hits;
  for (uint32_t j = tid; j < n_uniq; j += kNarrowThreads) {
    const uint32_t e = L.uniq[j], c = L.counts[e];
    const bool is_pooled = (j >= n_res);
    const uint32_t cls = is_pooled ? 1u : 0u;
    const uint32_t emit_cls = a.unified_stream ? 0u : cls;
    const uint32_t u = a.unified_stream ? (is_pooled ? (j - n_res) : (j + n_pool)) : j;
    const uint64_t pv = plc[e];
    const uint32_t mult = plc_is_ep_dual(pv, a.ep_mode) ? 2u : 1u;
    uint8_t* base = (uint8_t*)(uintptr_t)(pv & kPlcAddrMask);
    if (a.ep_mode == 2u) base += a.shard.stride;
    uint8_t* base_gu = base;
    uint8_t* base_dn = base;
    if (cls == 1u && a.pref_slab && a.pref_src && min_pref_hits <= 1u &&
        (j - n_res) < max_pref_cap) {
      const uint32_t pidx = j - n_res;
      a.pref_src[pidx] = base;
      if (split_phase_pref) {
        if (pidx < a.pref_cap) {
          base_gu = a.pref_slab + (size_t)pidx * a.shard.data_off[2];
        }
        if (pidx < a.pref_cap_dn) {
          const uint32_t dn_stride = a.shard.stride - a.shard.data_off[2];
          base_dn = a.pref_slab + (size_t)pidx * dn_stride - a.shard.data_off[2];
        }
      } else if (pidx < a.pref_cap) {
        base_gu = a.pref_slab + (size_t)pidx * a.shard.stride;
        base_dn = base_gu;
      }
    }
    auto emit = [&](uint32_t grp, uint32_t slot, uint32_t off, uint32_t nt,
                    uint8_t* hbase_gu, uint8_t* hbase_dn) {
      const uint32_t gcap = custom_caps ? a.group_cap[grp] : cap;
      if (slot >= gcap) return;
      const uint32_t goff = custom_caps ? a.group_off[grp] : grp * cap;
      const uint32_t at = goff + slot;
      if (a.pool_tile_exp && grp == 4u) {
        a.pool_tile_exp[slot] = (uint16_t)e;
      }
      for (uint32_t pl = 0u; pl < 3u; ++pl) {
        uint8_t* const pbase = (pl == 2u) ? hbase_dn : hbase_gu;
        ExpertTile& T = a.tiles[(size_t)pl * pstride + at];
        T.data = pbase + a.shard.data_off[pl];
        T.fields = pbase + a.shard.scale_off[pl];
        T.rscales = (const uint16_t*)(pbase + a.shard.rscale_off[pl]);
        T.tok = a.tok + (pl == 2u ? eff_ld : 0u) + off;
        T.y = (pl == 0u) ? (a.bg + off)
            : (pl == 1u) ? (a.bu + off)
                         : (a.bydn + (a.dn_slot_major_dim
                                          ? (size_t)off * a.dn_slot_major_dim
                                          : (size_t)off));
        T.nt = nt;
        T.ld = eff_ld;
      }
    };
    if constexpr (Decode16) {
      const uint32_t slot0 =
          FastPlan ? (a.unified_stream ? u : (cls == 0u ? j : (j - n_res)))
                   : L.tc[emit_cls * NE + u];
      for (uint32_t h = 0u; h < mult; ++h) {
        emit(emit_cls * 4u, slot0 + h, s_exp_start[e] + h * c, c,
             base_gu + (size_t)h * a.shard.stride, base_dn + (size_t)h * a.shard.stride);
      }
    } else {
      const uint32_t q = c / kExpertWmmaTok, r = c % kExpertWmmaTok;
      const uint32_t sf = L.tc[(emit_cls * 3u + 2u) * NE + u];
      const uint32_t b_rem = r ? plan_bucket(r) : 99u;
      const uint32_t per_half_full = q + ((r && b_rem == 2u) ? 1u : 0u);
      for (uint32_t h = 0u; h < mult; ++h) {
        uint8_t* const hbase_gu = base_gu + (size_t)h * a.shard.stride;
        uint8_t* const hbase_dn = base_dn + (size_t)h * a.shard.stride;
        const uint32_t hoff = s_exp_start[e] + h * c;
        for (uint32_t i = 0u; i < q; ++i)
          emit(emit_cls * 4u + 2u, sf + h * per_half_full + i, hoff + i * kExpertWmmaTok,
               kExpertWmmaTok, hbase_gu, hbase_dn);
        if (r) {
          const uint32_t at = (b_rem == 2u)
                                  ? (sf + h * per_half_full + q)
                                  : (L.tc[(emit_cls * 3u + b_rem) * NE + u] + h);
          emit(emit_cls * 4u + b_rem, at, hoff + q * kExpertWmmaTok, r, hbase_gu, hbase_dn);
        }
      }
    }
  }
  aff::lds_barrier();

  // ---- A4: decode route mailbox publish for NUMA-0 SDMA feeder (strictly CWSR-safe) -------------
  if constexpr (Decode16) {
    if (a.dec_mail && n_pool > 0u) {
      __shared__ unsigned long long s_mhead;
      if (!tid) {
        s_mhead = a.dec_mail_head ? *a.dec_mail_head : a.dec_mail->head;
        if (a.dec_mail_head) *a.dec_mail_head = s_mhead + 1ull;
      }
      aff::lds_barrier();
      const unsigned long long mh = s_mhead;
      DecPrestageMailSlot* const ms = &a.dec_mail->slot[mh % kDecPrestageMailSlots];
      const uint32_t np = n_pool < kDecPrestageMaxExp ? n_pool : kDecPrestageMaxExp;
      if (tid < np) {
        ms->exp[tid] = (uint16_t)L.uniq[n_res + tid];
      }
      if (!tid) {
        ms->seq = a.dec_mail_seq;
        ms->layer = a.layer;
        ms->n_pool = np;
        ms->pad = 0u;
      }
      actring_publish_head(&a.dec_mail->head, mh + 1ull, fast_act_rel);
    }
  }

  // ---- G. the pad, and the status ----------------------------------------------------------------
  const uint32_t g_lim = (a.unified_stream || a.skip_pooled_tiles) ? 4u : 8u;
  if constexpr (Decode16) {
    for (uint32_t g = 0u; g < g_lim; g += 4u) {
      const uint32_t gcap = custom_caps ? a.group_cap[g] : cap;
      const uint32_t goff = custom_caps ? a.group_off[g] : g * cap;
      for (uint32_t i = s_gtot[g] + tid; i < gcap; i += kNarrowThreads)
        for (uint32_t pl = 0u; pl < 3u; ++pl)
          a.tiles[(size_t)pl * pstride + goff + i].nt = 0u;
    }
  } else {
    for (uint32_t g = 0u; g < g_lim; ++g) {
      if ((g & 3u) > last_group) continue;
      const uint32_t gcap = custom_caps ? a.group_cap[g] : cap;
      const uint32_t goff = custom_caps ? a.group_off[g] : g * cap;
      for (uint32_t i = s_gtot[g] + tid; i < gcap; i += kNarrowThreads)
        for (uint32_t pl = 0u; pl < 3u; ++pl)
          a.tiles[(size_t)pl * pstride + goff + i].nt = 0u;
    }
  }

  // ---- the activation record ---------------------------------------------------------------------
  if (a.act) {
    __shared__ unsigned long long s_head;
    __shared__ uint32_t s_wpop[16];
    __shared__ uint32_t s_woff[16];
    if (!tid) {
      s_head = a.act_head ? *a.act_head : a.act->head;
      if (a.act_head) *a.act_head = s_head + 1ull;
    }
    const uint32_t n_act = (NE < kActExperts) ? NE : kActExperts;
    if (a.sparse_act) {
      const uint32_t nw = (n_act + 31u) >> 5;
      const uint32_t lane = tid & 31u;
      const uint32_t wave = tid >> 5;
      const uint32_t cnt0 = (tid < n_act) ? L.counts[tid] : 0u;
      const uint64_t mask0 = (uint64_t)__ballot(cnt0 > 0u) & 0xFFFFFFFFull;
      if (wave < nw && lane == 0u) s_wpop[wave] = (uint32_t)__popcll(mask0);
      uint32_t cnt1 = 0u;
      uint64_t mask1 = 0ull;
      if (n_act > kNarrowThreads) {
        const uint32_t e1 = kNarrowThreads + tid;
        cnt1 = (e1 < n_act) ? L.counts[e1] : 0u;
        mask1 = (uint64_t)__ballot(cnt1 > 0u) & 0xFFFFFFFFull;
        if (kNarrowWaves + wave < nw && lane == 0u)
          s_wpop[kNarrowWaves + wave] = (uint32_t)__popcll(mask1);
      }
      aff::lds_barrier();
      const unsigned long long h = s_head;
      ActRecord* const rec = &a.act->slot[h % kActSlots];
      if (!tid) {
        uint32_t run = 0u;
        for (uint32_t w = 0u; w < nw; ++w) {
          s_woff[w] = run;
          run += s_wpop[w];
        }
        rec->layer = a.layer;
        rec->mode = 1u;
        rec->count = run;
        rec->pad = 0u;
      }
      aff::lds_barrier();
      if (cnt0 > 0u) {
        const uint32_t pos = s_woff[wave] + (uint32_t)__popcll(mask0 & ((1ull << lane) - 1ull));
        rec->entries[pos].exp = (uint16_t)tid;
        rec->entries[pos].cnt = (uint16_t)(cnt0 > 65535u ? 65535u : cnt0);
      }
      if (n_act > kNarrowThreads && cnt1 > 0u) {
        const uint32_t pos = s_woff[kNarrowWaves + wave] +
                             (uint32_t)__popcll(mask1 & ((1ull << lane) - 1ull));
        rec->entries[pos].exp = (uint16_t)(kNarrowThreads + tid);
        rec->entries[pos].cnt = (uint16_t)(cnt1 > 65535u ? 65535u : cnt1);
      }
      // Global/system stores to rec->entries must drain before thread 0 issues sys-release head.
      actring_publish_head(&a.act->head, h + 1ull, fast_act_rel);
    } else {
      aff::lds_barrier();
      const unsigned long long h = s_head;
      ActRecord* const rec = &a.act->slot[h % kActSlots];
      for (uint32_t e = tid; e < kActExperts; e += kNarrowThreads)
        rec->counts[e] = e < NE ? L.counts[e] : 0u;
      if (!tid) {
        rec->layer = a.layer;
        rec->mode = 0u;
        rec->count = n_act;
        rec->pad = 0u;
      }
      actring_publish_head(&a.act->head, h + 1ull, fast_act_rel);
    }
  }
  if (!tid) {
    const uint32_t n_res_slots = (n_res < n_uniq) ? s_exp_start[L.uniq[n_res]] : taken;
    a.status->taken = taken;
    a.status->n_res = n_res;
    a.status->n_uniq = n_uniq;
    uint32_t n_tiles = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
      a.counts[b] = s_gtot[b];
      n_tiles += s_gtot[b];
    }
    a.status->n_tiles = n_tiles;
    const uint32_t n_pool = (n_uniq > n_res) ? (n_uniq - n_res) : 0u;
    a.status->n_pref = (a.pref_slab && a.pref_src && max_pref_cap > 0u && min_pref_hits <= 1u)
                           ? (n_pool < max_pref_cap ? n_pool : max_pref_cap)
                           : 0u;
    a.status->n_res_slots = n_res_slots;
    a.status->arena_ld = eff_ld;
    for (uint32_t g = 0u; g < 8u; ++g) {
      const uint32_t gcap = custom_caps ? a.group_cap[g] : cap;
      if (s_gtot[g] > gcap) a.status->over = 1u;
    }
  }
}

// One wave, one store each. See the note in moe_plan.h: this exists so that a placement edit lands
// at the point in the QUEUE the host published it from, rather than at the point in TIME.
__global__ __launch_bounds__(kPlcPatchMax) void plc_publish_kernel(uint64_t* __restrict__ plc,
                                                                  PlcPatch p) {
  const uint32_t i = threadIdx.x;
  if (i < p.n) plc[p.idx[i]] = p.val[i];
}

} // namespace

bool plc_publish_hip(uint64_t* plc, const PlcPatch& p, void* stream) {
  if (!plc || p.n > kPlcPatchMax) return false;
  if (!p.n) return true;
  hipLaunchKernelGGL(plc_publish_kernel, dim3(1), dim3(kPlcPatchMax), 0, (hipStream_t)stream, plc, p);
  // amdnas-fixes: a publish launch that never ran leaves the DEVICE table stale while the host bookkeeping
  // (offset_of_, pool binding, free lists) advances — the freed slot is then handed to another expert and the table
  // points two experts at one slot for the life of the process. The caller aborts on false; that is the right outcome.
  if (aff_debug_hip_launch_enabled()) return hipGetLastError() == hipSuccess;
  return true;
}

size_t moe_plan_lds_bytes(uint32_t n_expert, uint32_t nb_tok) {
  const uint32_t nw_e = (n_expert + 31u) >> 5;
  const uint32_t nw_t = (nb_tok + 32u) >> 5;
  const uint32_t t1 = (8u * nw_e > nw_t) ? (8u * nw_e) : nw_t;
  const uint32_t tmpn = (n_expert > t1) ? n_expert : t1;
  const uint32_t alias_words = (8u * n_expert > nb_tok + 1u) ? (8u * n_expert) : (nb_tok + 1u);
  return (size_t)(6u * n_expert + alias_words + tmpn) * sizeof(uint32_t);
}

size_t moe_plan_narrow_lds_bytes(uint32_t n_expert, uint32_t nb_tok) {
  const uint32_t tc_rows = (nb_tok <= 16u) ? 2u : 6u;
  return (size_t)(4u * n_expert + tc_rows * n_expert + nb_tok + 1u) * sizeof(uint32_t) + 8u +
         (size_t)n_expert * sizeof(unsigned long long);
}

bool moe_plan_hip(const MoePlanArgs& a, void* stream) {
  // Refusals, not fallbacks. A silent fallback here is how an A/B measures one arm twice.
  if (a.n_expert > kMoePlanMaxExperts || a.k > kMoePlanMaxK || !a.nb_tok || !a.k) return false;
  // A ring that cannot hold the model's experts would silently starve the placement engine, which
  // presents as an engine that has stopped promoting rather than as a refusal.
  if (a.act && a.n_expert > kActExperts) return false;
  if (!a.shard.stride) return false;      // the tile records are built from the shard layout
  if (a.plane_stride > 0u) {
    for (uint32_t g = 0; g < 8u; ++g) {
      if ((uint64_t)a.group_off[g] + a.group_cap[g] > a.plane_stride) return false;
    }
  }
  MoePlanArgs args = a;
  args.res_mall_multi = a.res_mall_multi && res_mall_multi_enabled();
  const int env_min_hits = pref_by_min_hits_env();
  if (env_min_hits >= 0) {
    args.pref_min_hits = (uint32_t)env_min_hits;
  } else if (args.pref_min_hits == 0u) {
    args.pref_min_hits = (args.nb_tok >= 512u) ? 4u : (args.nb_tok >= 129u ? 2u : 0u);
  }
  const bool narrow_on = AFF_CACHED_ENV_BOOL(moe_plan_narrow, [] {
    const char* s = std::getenv("AFF_MOE_PLAN_NARROW");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
  const uint32_t min_pref_hits =
      (args.pref_min_tok > args.pref_min_hits) ? args.pref_min_tok : args.pref_min_hits;
  const bool pref_needs_rank =
      (args.pref_slab && args.pref_src && (args.pref_cap > 0u || args.pref_cap_dn > 0u) &&
       min_pref_hits > 1u && min_pref_hits <= args.nb_tok);
  const bool allow_narrow =
      narrow_on && !pref_needs_rank && !args.skip_pooled_tiles && !args.pool_plan_out &&
      args.nb_tok <= kMoePlanNarrowMaxTok &&
      (uint64_t)args.nb_tok * args.k <= kMoePlanNarrowMaxSlots &&
      !(args.has_ep_full && args.ep_mode == 0u && args.nb_tok > 16u);
  if (allow_narrow) {
    const size_t dyn_lds = moe_plan_narrow_lds_bytes(args.n_expert, args.nb_tok);
    constexpr size_t kNarrowStaticLds = kMoePlanNarrowMaxSlots * sizeof(uint32_t) + 256u;
    if (dyn_lds + kNarrowStaticLds <= device_lds_per_block()) {
      const uint32_t last_res = moe_plan_last_group(args.nb_tok);
      const bool fast_rel = actring_fast_rel_enabled();
      const bool use_fast = moe_plan_fast_enabled() && !args.has_ep_full && args.ep_mode == 0u;
      if (args.nb_tok <= 16u) {
        if (use_fast) {
          hipLaunchKernelGGL((moe_plan_narrow_kernel<true, true>), dim3(1), dim3(kNarrowThreads),
                             dyn_lds, (hipStream_t)stream, args, last_res, fast_rel);
        } else {
          hipLaunchKernelGGL((moe_plan_narrow_kernel<true, false>), dim3(1), dim3(kNarrowThreads),
                             dyn_lds, (hipStream_t)stream, args, last_res, fast_rel);
        }
      } else {
        if (use_fast) {
          hipLaunchKernelGGL((moe_plan_narrow_kernel<false, true>), dim3(1), dim3(kNarrowThreads),
                             dyn_lds, (hipStream_t)stream, args, last_res, fast_rel);
        } else {
          hipLaunchKernelGGL((moe_plan_narrow_kernel<false, false>), dim3(1), dim3(kNarrowThreads),
                             dyn_lds, (hipStream_t)stream, args, last_res, fast_rel);
        }
      }
      if (aff_debug_hip_launch_enabled()) return hipGetLastError() == hipSuccess;
      return true;
    }
  }
  // Against what the card will actually give a workgroup, not a literal. Queried once a device:
  // this is on the dispatch path and hipGetDeviceProperties is a driver call.
  const size_t lds = moe_plan_lds_bytes(args.n_expert, args.nb_tok);
  if (lds > device_lds_per_block()) return false;
  const uint32_t last_res_only =
      (args.res_tile128 && args.nb_tok > kExpertWmmaTok) ? 3u : moe_plan_last_group(args.nb_tok);
  const uint32_t last_hyb =
      (args.hybrid_tile128 && args.nb_tok > kExpertWmmaTok) ? 3u : moe_plan_last_group(args.nb_tok);
  const uint32_t last_res =
      args.unified_stream ? (last_res_only > last_hyb ? last_res_only : last_hyb) : last_res_only;
  const bool fast_rel = actring_fast_rel_enabled();
  hipLaunchKernelGGL(moe_plan_kernel, dim3(1), dim3(kPlanThreads), lds, (hipStream_t)stream, args,
                     last_res, last_hyb, fast_rel);
  if (aff_debug_hip_launch_enabled()) return hipGetLastError() == hipSuccess;
  return true;
}

__global__ __launch_bounds__(256) void moe_prefetch_pack_kernel(
    uint8_t* __restrict__ pref_slab, const uint8_t* const* __restrict__ pref_src,
    const MoePlanStatus* __restrict__ status, uint32_t stride, uint32_t pref_cap,
    uint32_t src_off, uint32_t copy_bytes) {
  const uint32_t n = status->n_pref < pref_cap ? status->n_pref : pref_cap;
  const uint32_t pidx = blockIdx.y;
  if (pidx >= n) return;
  const uint8_t* __restrict__ src = pref_src[pidx];
  if (!src) return;
  src += src_off;
  uint8_t* __restrict__ dst = pref_slab + (size_t)pidx * stride;
  const uint32_t bytes = copy_bytes > 0u ? copy_bytes : stride;
  const uint32_t n_vec = bytes >> 4;
  const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
  uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vec;
       i += gridDim.x * blockDim.x) {
    d4[i] = aff::load_uint4_nt<true>(&s4[i]);
  }
}

void moe_prefetch_pack_hip(uint8_t* pref_slab, const uint8_t* const* pref_src,
                           const MoePlanStatus* status, uint32_t stride, uint32_t pref_cap,
                           void* stream, uint32_t src_off, uint32_t copy_bytes) {
  if (!pref_slab || !pref_src || !status || !stride || !pref_cap) return;
  const uint32_t bytes = copy_bytes > 0u ? copy_bytes : stride;
  const uint32_t gx = std::min<uint32_t>(16u, ((bytes >> 4) + 255u) / 256u);
  if (!gx) return;
  hipLaunchKernelGGL(moe_prefetch_pack_kernel, dim3(gx, pref_cap), dim3(256), 0,
                     (hipStream_t)stream, pref_slab, pref_src, status, stride, pref_cap, src_off,
                     bytes);
  AFF_HIP_LAUNCH_CHECK();
}

namespace {
constexpr uint32_t kSplitSQTok = 32u;
constexpr uint32_t kSplitSQThreads = 256u;

__device__ __forceinline__ float sq_bf16_to_f32(uint16_t h) {
  return __uint_as_float((uint32_t)h << 16);
}

template <int VPL, uint32_t MASK>
__device__ __forceinline__ void sq_fwht_xstage(float* v, uint32_t lane) {
  const uint32_t sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
  for (int j = 0; j < VPL; ++j) {
    const float o = aff::dpp_xor_lane<MASK>(v[j]);
    v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
  }
}

template <bool Hadamard32 = false>
__global__ __launch_bounds__(kSplitSQThreads) void moe_swiglu_quant_split_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, const float* __restrict__ w,
    uint8_t* __restrict__ out, float* __restrict__ scales, uint32_t dim,
    const MoePlanStatus* __restrict__ st_dev, uint32_t part, float limit) {
  __shared__ float tile[128][kSplitSQTok];
  __shared__ float part_max[8][kSplitSQTok];
  __shared__ float smax[kSplitSQTok];

  const uint32_t total = st_dev->taken;
  const uint32_t ld = st_dev->arena_ld ? st_dev->arena_ld : total;
  const uint32_t res_slots = st_dev->n_res_slots < total ? st_dev->n_res_slots : total;
  const uint32_t sl_beg = (part == 1u) ? res_slots : 0u;
  const uint32_t sl_end = (part == 0u) ? res_slots : total;
  if (sl_beg >= sl_end) return;

  const uint32_t tid = threadIdx.x, tt = tid & 31u, kk = tid >> 5;
  const uint32_t nkb = dim >> 7;

  for (uint32_t t0 = sl_beg + blockIdx.x * kSplitSQTok; t0 < sl_end;
       t0 += gridDim.x * kSplitSQTok) {
    const uint32_t sl = t0 + tt;
    const float wv = (sl < sl_end && w) ? w[sl] : 1.0f;
    for (uint32_t kb = blockIdx.y; kb < nkb; kb += gridDim.y) {
      aff::lds_barrier();
      float m = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t k = kk + i * 8;
        float v = 0.0f;
        if (sl < sl_end) {
          const size_t o = (size_t)(kb * 128 + k) * ld + sl;
          float gv = sq_bf16_to_f32(g[o]), uv = sq_bf16_to_f32(u[o]);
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
              const uint32_t base =
                  b32 * 32u + (pair_idx / stride) * (2u * stride) + (pair_idx % stride);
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
      part_max[kk][tt] = m;
      aff::lds_barrier();
      if (kk == 0) {
        float mm = part_max[0][tt];
#pragma unroll
        for (uint32_t i = 1; i < 8; ++i) mm = fmaxf(mm, part_max[i][tt]);
        smax[tt] = mm > 0.0f ? mm * (1.0f / 448.0f) : 1.0f;
        if (sl < sl_end) scales[(size_t)sl * nkb + kb] = smax[tt];
      }
      aff::lds_barrier();

      const uint32_t wt = tid >> 3, wk = (tid & 7u) * 16;
      const uint32_t swz_wt = wt ^ ((wk >> 4) & 7u);
      if (t0 + wt < sl_end) {
        const float inv = 1.0f / smax[wt];
        uint32_t wo[4];
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
          float v[4];
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j)
            v[j] = fminf(fmaxf(tile[wk + q * 4 + j][swz_wt] * inv, -448.0f), 448.0f);
          int pk = 0;
          pk = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], pk, false);
          pk = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], pk, true);
          wo[q] = (uint32_t)pk;
        }
        *(uint4*)(out + (size_t)(t0 + wt) * dim + kb * 128 + wk) =
            make_uint4(wo[0], wo[1], wo[2], wo[3]);
      }
    }
  }
}

__global__ __launch_bounds__(kSplitSQThreads) void moe_swiglu_quant_split_dpp_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, const float* __restrict__ w,
    uint8_t* __restrict__ out, float* __restrict__ scales, uint32_t dim,
    const MoePlanStatus* __restrict__ st_dev, uint32_t part, float limit) {
  __shared__ float tile[128][kSplitSQTok + 1];

  const uint32_t total = st_dev->taken;
  const uint32_t ld = st_dev->arena_ld ? st_dev->arena_ld : total;
  const uint32_t res_slots = st_dev->n_res_slots < total ? st_dev->n_res_slots : total;
  const uint32_t sl_beg = (part == 1u) ? res_slots : 0u;
  const uint32_t sl_end = (part == 0u) ? res_slots : total;
  if (sl_beg >= sl_end) return;

  const uint32_t tid = threadIdx.x, tt = tid & 31u, kk = tid >> 5;
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t nkb = dim >> 7;
  constexpr uint32_t kSignMask = 0x96696996u ^ 0xA53C965Au;

  bool first_tile = true;
  for (uint32_t t0 = sl_beg + blockIdx.x * kSplitSQTok; t0 < sl_end;
       t0 += gridDim.x * kSplitSQTok) {
    const uint32_t sl = t0 + tt;
    const float wv = (sl < sl_end && w) ? w[sl] : 1.0f;
    for (uint32_t kb = blockIdx.y; kb < nkb; kb += gridDim.y) {
      if (!first_tile) aff::lds_barrier();
      first_tile = false;
#pragma unroll
      for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t k = kk + i * 8;
        float v = 0.0f;
        if (sl < sl_end) {
          const size_t o = (size_t)(kb * 128 + k) * ld + sl;
          float gv = sq_bf16_to_f32(g[o]), uv = sq_bf16_to_f32(u[o]);
          if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(limit, fmaxf(-limit, uv)); }
          v = (gv / (1.0f + expf(-gv))) * uv * wv;
        }
        if ((kSignMask >> (k & 31u)) & 1u) v = -v;
        tile[k][tt] = v;
      }
      aff::lds_barrier();

      constexpr uint32_t kWaves = kSplitSQThreads >> 5;
      for (uint32_t tbase = 0u; tbase < kSplitSQTok; tbase += kWaves) {
        const uint32_t tok = tbase + wave;
        const uint32_t tok_idx = t0 + tok;
        if (tok_idx >= sl_end) continue;
        float v[4];
#pragma unroll
        for (uint32_t b32 = 0u; b32 < 4u; ++b32) v[b32] = tile[b32 * 32u + lane][tok];
        sq_fwht_xstage<4, 1u>(v, lane);
        sq_fwht_xstage<4, 2u>(v, lane);
        sq_fwht_xstage<4, 4u>(v, lane);
        sq_fwht_xstage<4, 8u>(v, lane);
        sq_fwht_xstage<4, 16u>(v, lane);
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
}
} // namespace

void moe_swiglu_quant_split_hip(const uint16_t* g, const uint16_t* u, const float* wt,
                                uint8_t* q8, float* qs, uint32_t inter,
                                const MoePlanStatus* st_dev, uint32_t part, float limit,
                                void* stream, uint32_t taken_hint, bool allow_hadamard) {
  if (!inter || !st_dev) return;
  const uint32_t bands = inter >> 7;
  if (!bands) return;
  const uint32_t slot_blocks =
      taken_hint > 0u ? ((taken_hint + kSplitSQTok - 1u) / kSplitSQTok) : 64u;
  const uint32_t gy =
      taken_hint > 0u ? std::min(bands, std::max(1u, 128u / std::max(1u, slot_blocks))) : bands;
  const bool had_env = AFF_CACHED_ENV_BOOL(hadamard_rot, [] {
    const char* had_s = std::getenv("AFF_HADAMARD_ROT");
    return had_s && *had_s && *had_s != '0';
  }());
  const bool had = allow_hadamard && had_env;
  const bool had_dpp = AFF_CACHED_ENV_BOOL(expert_had32_dpp, [] {
    const char* dpp_s = std::getenv("AFF_EXPERT_HAD32_DPP");
    return !(dpp_s && dpp_s[0] == '0' && dpp_s[1] == '\0');
  }());
  if (had && had_dpp) {
    hipLaunchKernelGGL(moe_swiglu_quant_split_dpp_kernel, dim3(slot_blocks, gy),
                       dim3(kSplitSQThreads), 0, (hipStream_t)stream, g, u, wt, q8, qs, inter,
                       st_dev, part, limit);
  } else if (had) {
    hipLaunchKernelGGL((moe_swiglu_quant_split_kernel<true>), dim3(slot_blocks, gy),
                       dim3(kSplitSQThreads), 0, (hipStream_t)stream, g, u, wt, q8, qs, inter,
                       st_dev, part, limit);
  } else {
    hipLaunchKernelGGL((moe_swiglu_quant_split_kernel<false>), dim3(slot_blocks, gy),
                       dim3(kSplitSQThreads), 0, (hipStream_t)stream, g, u, wt, q8, qs, inter,
                       st_dev, part, limit);
  }
  AFF_HIP_LAUNCH_CHECK();
}

namespace {
__global__ __launch_bounds__(64) void moe_patch_pooled_ptrs_kernel(
    ExpertTile* __restrict__ tiles, uint32_t plane_stride, uint32_t group4_off,
    uint32_t group4_cap, const uint32_t* __restrict__ counts,
    const uint16_t* __restrict__ tile_exp, ExpertShardLayout shard,
    const uint32_t* __restrict__ ring_tags, uint8_t* const* __restrict__ ring_ptrs,
    uint32_t n_slots, uint32_t seq, uint32_t layer, uint32_t* __restrict__ hit_counter,
    bool down_only) {
  __shared__ uint32_t s_tags[kDecPrestageRingCap];
  __shared__ uint8_t* s_ptrs[kDecPrestageRingCap];
  const uint32_t tid = threadIdx.x;
  const uint32_t ns = (n_slots < kDecPrestageRingCap) ? n_slots : kDecPrestageRingCap;
  if (tid < ns) {
    // Check ONCE without spinning (strictly CWSR-safe under amdgpu.cwsr_enable=0).
    s_tags[tid] = __hip_atomic_load(const_cast<uint32_t*>(&ring_tags[tid]), __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM);
    s_ptrs[tid] = ring_ptrs[tid];
  }
  aff::lds_barrier();
  const uint32_t n_tiles = counts[4] < group4_cap ? counts[4] : group4_cap;
  for (uint32_t i = tid; i < n_tiles; i += blockDim.x) {
    const uint32_t exp = tile_exp[i];
    const uint32_t want = dec_prestage_make_tag(seq, layer, exp);
    uint8_t* hit_base = nullptr;
    for (uint32_t s = 0u; s < ns; ++s) {
      if (s_tags[s] == want && s_ptrs[s] != nullptr) {
        hit_base = s_ptrs[s];
        break;
      }
    }
    if (hit_base) {
      const uint32_t at = group4_off + i;
      if (down_only) {
        ExpertTile& T = tiles[(size_t)2u * plane_stride + at];
        T.data = hit_base;
        T.fields = hit_base + (shard.scale_off[2] - shard.data_off[2]);
        T.rscales = (shard.rscale_off[2] >= shard.data_off[2])
                        ? (const uint16_t*)(hit_base + (shard.rscale_off[2] - shard.data_off[2]))
                        : nullptr;
      } else {
        for (uint32_t pl = 0u; pl < 3u; ++pl) {
          ExpertTile& T = tiles[(size_t)pl * plane_stride + at];
          T.data = hit_base + shard.data_off[pl];
          T.fields = hit_base + shard.scale_off[pl];
          T.rscales = (const uint16_t*)(hit_base + shard.rscale_off[pl]);
        }
      }
      if (hit_counter) atomicAdd(hit_counter, 1u);
    }
  }
}

__global__ __launch_bounds__(1) void moe_dec_prestage_mark_done_kernel(
    uint32_t* __restrict__ done_seq_dev, uint32_t seq) {
  if (!threadIdx.x && !blockIdx.x) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    __hip_atomic_store(done_seq_dev, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

__global__ __launch_bounds__(256) void moe_sdma_build_batch_tiles_kernel(
    SdmaBatchExps batch, const MoePoolPlanOut* __restrict__ d_plan, uint8_t* __restrict__ ring_buf,
    uint32_t stride_al, ExpertShardLayout shard, const uint32_t* __restrict__ tok_base,
    uint16_t* __restrict__ bg, uint16_t* __restrict__ bu, uint16_t* __restrict__ bydn,
    uint32_t arena_ld, uint32_t wmax, uint32_t phase, uint32_t dn_slot_major_dim,
    ExpertTile* __restrict__ out_tiles, uint32_t cap0, uint32_t cap1) {
  __shared__ uint32_t s_cnt[kSdmaBatchMaxExp];
  __shared__ uint32_t s_start[kSdmaBatchMaxExp];
  __shared__ uint32_t s_bk0_off[kSdmaBatchMaxExp + 1u];
  __shared__ uint32_t s_bk1_off[kSdmaBatchMaxExp + 1u];

  const uint32_t tid = threadIdx.x;
  const uint32_t n_exp = batch.n_exp < kSdmaBatchMaxExp ? batch.n_exp : kSdmaBatchMaxExp;
  const uint32_t pstride = cap0 + cap1;
  const uint32_t eff_wmax = wmax ? wmax : kExpertWmmaTok;

  if (tid < n_exp) {
    const uint32_t e = batch.exps[tid];
    const uint32_t c = (e < kActExperts) ? (uint32_t)d_plan->counts[e] : 0u;
    const uint32_t st = (c > 0u) ? d_plan->start[e] : 0u;
    s_cnt[tid] = c;
    s_start[tid] = st;
    uint32_t n0 = 0u, n1 = 0u;
    if (c > 0u) {
      const uint32_t q = c / eff_wmax;
      const uint32_t r = c % eff_wmax;
      if (eff_wmax > 32u) {
        n0 = (r > 0u && r <= 32u) ? 1u : 0u;
        n1 = q + ((r > 32u) ? 1u : 0u);
      } else {
        n0 = q + (r > 0u ? 1u : 0u);
      }
    }
    s_bk0_off[tid] = n0;
    s_bk1_off[tid] = n1;
  }
  aff::lds_barrier();

  if (tid == 0u) {
    uint32_t acc0 = 0u, acc1 = 0u;
    for (uint32_t i = 0u; i < n_exp; ++i) {
      const uint32_t c0 = s_bk0_off[i];
      const uint32_t c1 = s_bk1_off[i];
      s_bk0_off[i] = acc0;
      s_bk1_off[i] = acc1;
      acc0 += c0;
      acc1 += c1;
    }
    s_bk0_off[n_exp] = acc0;
    s_bk1_off[n_exp] = acc1;
  }
  aff::lds_barrier();

  // 256 threads / 8 threads per expert covers all 32 experts concurrently.
  const uint32_t i = tid >> 3;
  const uint32_t sub = tid & 7u;
  if (i < n_exp) {
    const uint32_t c = s_cnt[i];
    if (c > 0u) {
      const uint32_t n_tiles_i = (c + eff_wmax - 1u) / eff_wmax;
      const uint32_t st_col = s_start[i];
      const uint32_t ld_val = arena_ld | ((c > eff_wmax) ? kExpertTileCachePooledBit : 0u);
      uint8_t* const base = ring_buf + (size_t)i * stride_al;
      for (uint32_t t = sub; t < n_tiles_i; t += 8u) {
        const uint32_t lo = t * eff_wmax;
        const uint32_t nt = (c - lo < eff_wmax) ? (c - lo) : eff_wmax;
        const uint32_t col = st_col + lo;
        uint32_t out_at = UINT32_MAX;
        if (eff_wmax > 32u) {
          if (nt <= 32u) {
            const uint32_t s0 = s_bk0_off[i];
            if (s0 < cap0) out_at = s0;
          } else {
            const uint32_t s1 = s_bk1_off[i] + t;
            if (s1 < cap1) out_at = cap0 + s1;
          }
        } else {
          const uint32_t s0 = s_bk0_off[i] + t;
          if (s0 < cap0) out_at = s0;
        }
        if (out_at == UINT32_MAX) continue;
        if (phase == 0u) {
          ExpertTile& tg = out_tiles[out_at];
          tg.data = base + shard.data_off[0];
          tg.fields = base + shard.scale_off[0];
          tg.rscales = (const uint16_t*)(base + shard.rscale_off[0]);
          tg.tok = tok_base + col;
          tg.y = bg + col;
          tg.nt = nt;
          tg.ld = ld_val;

          ExpertTile& tu = out_tiles[(size_t)pstride + out_at];
          tu.data = base + shard.data_off[1];
          tu.fields = base + shard.scale_off[1];
          tu.rscales = (const uint16_t*)(base + shard.rscale_off[1]);
          tu.tok = tok_base + col;
          tu.y = bu + col;
          tu.nt = nt;
          tu.ld = ld_val;
        } else {
          ExpertTile& td = out_tiles[(size_t)2u * pstride + out_at];
          td.data = base;
          td.fields = base + (shard.scale_off[2] - shard.data_off[2]);
          td.rscales = (shard.rscale_off[2] >= shard.data_off[2])
                           ? (const uint16_t*)(base + (shard.rscale_off[2] - shard.data_off[2]))
                           : nullptr;
          td.tok = tok_base + arena_ld + col;
          td.y = dn_slot_major_dim ? (void*)(bydn + (size_t)col * dn_slot_major_dim)
                                   : (void*)(bydn + col);
          td.nt = nt;
          td.ld = ld_val;
        }
      }
    }
  }

  // Pad unused tail slots in both buckets so empty WMMA CTAs exit immediately.
  const uint32_t tot0 = s_bk0_off[n_exp] < cap0 ? s_bk0_off[n_exp] : cap0;
  const uint32_t tot1 = s_bk1_off[n_exp] < cap1 ? s_bk1_off[n_exp] : cap1;
  for (uint32_t s = tot0 + tid; s < cap0; s += 256u) {
    if (phase == 0u) {
      out_tiles[s].nt = 0u;
      out_tiles[(size_t)pstride + s].nt = 0u;
    } else {
      out_tiles[(size_t)2u * pstride + s].nt = 0u;
    }
  }
  for (uint32_t s = tot1 + tid; s < cap1; s += 256u) {
    if (phase == 0u) {
      out_tiles[cap0 + s].nt = 0u;
      out_tiles[(size_t)pstride + cap0 + s].nt = 0u;
    } else {
      out_tiles[(size_t)2u * pstride + cap0 + s].nt = 0u;
    }
  }
}
} // namespace

void moe_patch_pooled_ptrs_hip(ExpertTile* tiles, uint32_t plane_stride, uint32_t group4_off,
                               uint32_t group4_cap, const uint32_t* counts,
                               const uint16_t* tile_exp, ExpertShardLayout shard,
                               const uint32_t* ring_tags, uint8_t* const* ring_ptrs,
                               uint32_t n_slots, uint32_t seq, uint32_t layer,
                               uint32_t* hit_counter, void* stream, bool down_only) {
  if (!tiles || !counts || !tile_exp || !ring_tags || !ring_ptrs || !n_slots || !group4_cap) return;
  hipLaunchKernelGGL(moe_patch_pooled_ptrs_kernel, dim3(1), dim3(64), 0, (hipStream_t)stream,
                     tiles, plane_stride, group4_off, group4_cap, counts, tile_exp, shard,
                     ring_tags, ring_ptrs, n_slots, seq, layer, hit_counter, down_only);
  AFF_HIP_LAUNCH_CHECK();
}

void moe_dec_prestage_mark_done_hip(uint32_t* done_seq_dev, uint32_t seq, void* stream) {
  if (!done_seq_dev) return;
  hipLaunchKernelGGL(moe_dec_prestage_mark_done_kernel, dim3(1), dim3(1), 0, (hipStream_t)stream,
                     done_seq_dev, seq);
  AFF_HIP_LAUNCH_CHECK();
}

void moe_sdma_build_batch_tiles_hip(
    SdmaBatchExps batch, const MoePoolPlanOut* d_plan, uint8_t* ring_buf, uint32_t stride_al,
    ExpertShardLayout shard, const uint32_t* tok_base, uint16_t* bg, uint16_t* bu,
    uint16_t* bydn, uint32_t arena_ld, uint32_t wmax, uint32_t phase,
    uint32_t dn_slot_major_dim, ExpertTile* out_tiles, uint32_t cap0, uint32_t cap1,
    void* stream) {
  if (!d_plan || !ring_buf || !out_tiles || (cap0 + cap1) == 0u) return;
  hipLaunchKernelGGL(moe_sdma_build_batch_tiles_kernel, dim3(1), dim3(256), 0, (hipStream_t)stream,
                     batch, d_plan, ring_buf, stride_al, shard, tok_base, bg, bu, bydn, arena_ld,
                     wmax, phase, dn_slot_major_dim, out_tiles, cap0, cap1);
  AFF_HIP_LAUNCH_CHECK();
}

} // namespace aff

// amdnas-fixes launch-check: every hipLaunchKernelGGL in this file is followed by a launch-error check (2026-09-22).
