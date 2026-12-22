#include "gpu/sampler_gpu.h"
#include "gpu/hip_common.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace aff {

namespace {

inline bool sampler_fast_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_SAMPLER_FAST");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

constexpr uint32_t kThr = 1024;
constexpr uint32_t kCandCap = 2048;

// A monotone map from float to uint32, so a radix pass on the bits orders the values. The same trick
// the indexer's top-k uses; written for the general case even though probabilities are non-negative,
// so it cannot surprise anyone who reuses it.
__device__ __forceinline__ uint32_t mono(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Everything the block shares, declared once. Shared memory inside a nested scope is a portability
// question nobody should have to ask while reading a sampler.
struct Shared {
  float    red[kThr];       // the general-purpose reduction buffer
  uint32_t red_i[kThr];     // ...and the ids that ride along with it
  float    mass[256];       // radix buckets by probability mass (top_p)
  uint32_t cnt[256];        // ...and by count (top_k)
  uint32_t cand_id[kCandCap];   // compacted survivor token ids after top-byte radix filter
  float    cand_p[kCandCap];    // ...and their probabilities
  uint32_t n_cand;          // count of compacted survivors (or > kCandCap on overflow)
  uint32_t prefix;          // the threshold key being narrowed, high byte first
  uint32_t slice;           // which thread's slice an inverse-CDF draw landed in
  float    slice_base;      // the cumulative mass before that slice
  uint32_t pick;
  float    keep_total;
  float    excl_total;
  float    p_query;
};

__device__ __forceinline__ float reduce_max(Shared& sh, float v) {
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  float wm = wave_reduce_max_dpp(v);
  if (lane == 0u) sh.red[wave] = wm;
  lds_barrier();
  if (wave == 0u) {
    wm = wave_reduce_max_dpp(sh.red[lane]);
    if (lane == 0u) sh.red[0] = wm;
  }
  lds_barrier();
  return sh.red[0];
}

__device__ __forceinline__ float reduce_sum(Shared& sh, float v) {
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  float ws = wave_reduce_add_dpp(v);
  if (lane == 0u) sh.red[wave] = ws;
  lds_barrier();
  if (wave == 0u) {
    ws = wave_reduce_add_dpp(sh.red[lane]);
    if (lane == 0u) sh.red[0] = ws;
  }
  lds_barrier();
  return sh.red[0];
}

__device__ __forceinline__ void cnt_wave_accum(bool match, uint32_t bin, uint32_t lane,
                                               uint32_t* cnt) {
  uint32_t rem = (uint32_t)__ballot(match);
  while (rem) {
    const int leader = __ffs(rem) - 1;
    const uint32_t b_lead = __shfl(bin, leader, 32);
    const uint32_t same = (uint32_t)__ballot(match && (bin == b_lead)) & rem;
    if ((int)lane == leader) atomicAdd(&cnt[b_lead], (uint32_t)__popc(same));
    rem &= ~same;
  }
}

__device__ __forceinline__ void mass_wave_accum(bool match, uint32_t bin, float p, uint32_t lane,
                                                float* mass) {
  uint32_t rem = (uint32_t)__ballot(match);
  while (rem) {
    const int leader = __ffs(rem) - 1;
    const uint32_t b_lead = __shfl(bin, leader, 32);
    const uint32_t same = (uint32_t)__ballot(match && (bin == b_lead)) & rem;
    const bool mine = ((same >> lane) & 1u) != 0u;
    const float b_sum = wave_reduce_add_dpp(mine ? p : 0.0f);
    if ((int)lane == leader) atomicAdd(&mass[b_lead], b_sum);
    rem &= ~same;
  }
}

__device__ __forceinline__ void compact_push(Shared& sh, uint32_t lane, bool take,
                                             uint32_t id, float val) {
  const uint32_t bm = (uint32_t)__ballot(take);
  if (bm) {
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(&sh.n_cand, (uint32_t)__popc(bm));
    base = __shfl(base, 0, 32);
    if (take) {
      const uint32_t mask_lt = (lane == 0u) ? 0u : ((1u << lane) - 1u);
      const uint32_t idx = base + (uint32_t)__popc(bm & mask_lt);
      if (idx < kCandCap) {
        sh.cand_id[idx] = id;
        sh.cand_p[idx] = val;
      }
    }
  }
}

__device__ __forceinline__ void wave_argmax_step(float& bv, uint32_t& bi, uint32_t off) {
  const float ov = wave32_shuffle_xor(bv, off);
  const uint32_t oi = wave32_shuffle_xor(bi, off);
  if (ov > bv || (ov == bv && oi < bi)) {
    bv = ov;
    bi = oi;
  }
}

__device__ __forceinline__ void wave_argmax_reduce(float& bv, uint32_t& bi) {
  wave_argmax_step(bv, bi, 16u);
  wave_argmax_step(bv, bi, 8u);
  wave_argmax_step(bv, bi, 4u);
  wave_argmax_step(bv, bi, 2u);
  wave_argmax_step(bv, bi, 1u);
}

template <class Lg>
__device__ __forceinline__ void greedy_argmax_emit(
    Shared& sh, Lg lg, uint32_t vocab, uint32_t tid, uint32_t lane, uint32_t wave,
    uint32_t pos, uint32_t q, SpecDraw* __restrict__ out) {
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t v = tid; v < vocab; v += kThr) {
    const float x = lg(v);
    if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
  }
  wave_argmax_reduce(bv, bi);
  if (lane == 0u) {
    sh.red[wave] = bv;
    sh.red_i[wave] = bi;
  }
  lds_barrier();
  if (wave == 0u) {
    bv = sh.red[lane];
    bi = sh.red_i[lane];
    wave_argmax_reduce(bv, bi);
    if (lane == 0u) {
      out[pos].tok = bi;
      out[pos].tok_excl = bi;
      out[pos].p_query = (q == bi) ? 1.0f : 0.0f;
    }
  }
}

// ---- the kernel ---------------------------------------------------------------------------------
//
// One block owns one position and walks the vocabulary several times. Every pass reads the same
// plane, so after the first it is L2-resident; at this vocabulary that beats any staging.
//
// The order is vLLM's — temperature, softmax, top_k, top_p, min_p, renormalise, sample — and it is
// not a detail: reordering changes which tokens survive.
template <bool Fast>
__global__ __launch_bounds__(kThr) void sample_kernel(
    const float* __restrict__ logits, uint32_t vocab, uint32_t row_stride, uint32_t col_stride,
    const uint32_t* __restrict__ query, const float* __restrict__ u, float temperature,
    float top_p, uint32_t top_k, float min_p, SpecDraw* __restrict__ out) {
  __shared__ Shared sh;

  const uint32_t pos = blockIdx.x, tid = threadIdx.x;
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  const float* const col = logits + (size_t)pos * col_stride;
  const uint32_t q = query ? query[pos] : 0xFFFFFFFFu;

  auto lg = [&](uint32_t v) { return col[(size_t)v * row_stride]; };

  // ---- temperature 0 is greedy, and stays a real path ------------------------------------------
  //
  // Kept here rather than special-cased by the caller so that a request asking for determinism gets
  // it from the same code, with the SAME tie-break the argmax kernel uses (lowest id wins) — the two
  // must agree or a temperature-0 request stops matching a greedy run. Under Fast=true, exit
  // BEFORE reduce_max so greedy computes argmax in a single full-vocab pass instead of two.
  if constexpr (Fast) {
    if (!(temperature > 0.0f)) {
      greedy_argmax_emit(sh, lg, vocab, tid, lane, wave, pos, q, out);
      return;
    }
  }

  const float m = reduce_max(sh, [&] {
    float best = -INFINITY;
    for (uint32_t v = tid; v < vocab; v += kThr) best = fmaxf(best, lg(v));
    return best;
  }());

  if constexpr (!Fast) {
    if (!(temperature > 0.0f)) {
      greedy_argmax_emit(sh, lg, vocab, tid, lane, wave, pos, q, out);
      return;
    }
  }

  const float inv_t = 1.0f / temperature;
  float zs = 0.0f;
  for (uint32_t v = tid; v < vocab; v += kThr) zs += __expf((lg(v) - m) * inv_t);
  const float z = reduce_sum(sh, zs);
  const float inv_z = z > 0.0f ? 1.0f / z : 0.0f;
  auto prob_from_logit = [&](float x) { return __expf((x - m) * inv_t) * inv_z; };
  auto is_finite_bits = [](float v) -> bool {
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
  };
  const bool logit_order_ok = is_finite_bits(m) && is_finite_bits(z) && (z > 0.0f);
  auto logit_key = [](float x) -> uint32_t {
    return mono((x == 0.0f) ? 0.0f : x);
  };

  // ---- top_k, as an exact threshold on the monotone key ----------------------------------------
  //
  // Four radix passes narrowing one byte at a time, counting tokens. When logits are finite / -inf
  // (no NaN/+inf edge), exp((v - m) / T) is strictly monotone in raw logit v, so top_k runs in
  // logit space with zero __expf calls per vocab item and compacts b24/survivors into LDS.
  uint32_t k_key = 0u;
  uint32_t k_lkey = 0u;
  bool has_k_lkey = false;
  bool compacted = false;
  if (top_k > 0 && top_k < vocab) {
    if (logit_order_ok) {
      if (tid == 0) { sh.prefix = 0u; sh.n_cand = 0u; sh.slice = 0u; }
      if (tid < 256) sh.cnt[tid] = 0u;
      lds_barrier();
      uint32_t remaining = top_k;
      for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
        const uint32_t v = v0 + tid;
        const bool in_r = (v < vocab);
        const float x = in_r ? lg(v) : -INFINITY;
        const uint32_t key = in_r ? logit_key(x) : 0u;
        cnt_wave_accum(in_r, (key >> 24) & 0xFFu, lane, sh.cnt);
      }
      lds_barrier();
      if (tid == 0) {
        uint32_t acc = 0u, b = 0u;
        for (int i = 255; i >= 0; --i) {
          if (acc + sh.cnt[i] >= remaining) { b = (uint32_t)i; break; }
          acc += sh.cnt[i];
        }
        const uint32_t b24_total = acc + sh.cnt[b];
        remaining -= acc;
        sh.prefix = b << 24;
        sh.slice = (b24_total <= kCandCap) ? 1u : 0u;
      }
      lds_barrier();
      const uint32_t b24 = sh.prefix >> 24;
      const bool compact_b24 = (sh.slice != 0u);
      if (compact_b24) {
        for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
          const uint32_t v = v0 + tid;
          const bool in_r = (v < vocab);
          const float x = in_r ? lg(v) : -INFINITY;
          const uint32_t key = in_r ? logit_key(x) : 0u;
          const bool take = in_r && ((key >> 24) >= b24);
          compact_push(sh, lane, take, v, x);
        }
        lds_barrier();
        compacted = (sh.n_cand <= kCandCap);
      }
      const uint32_t nc_b24 = sh.n_cand;
      for (int shift = 16; shift >= 0; shift -= 8) {
        if (tid < 256) sh.cnt[tid] = 0u;
        lds_barrier();
        const uint32_t mask = 0xFFFFFFFFu << (shift + 8);
        if (compacted) {
          for (uint32_t i0 = 0; i0 < nc_b24; i0 += kThr) {
            const uint32_t i = i0 + tid;
            const bool in_r = (i < nc_b24);
            const uint32_t key = in_r ? logit_key(sh.cand_p[i]) : 0u;
            const bool match = in_r && ((key & mask) == (sh.prefix & mask));
            cnt_wave_accum(match, (key >> shift) & 0xFFu, lane, sh.cnt);
          }
        } else {
          for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
            const uint32_t v = v0 + tid;
            const bool in_r = (v < vocab);
            const uint32_t key = in_r ? logit_key(lg(v)) : 0u;
            const bool match = in_r && ((key & mask) == (sh.prefix & mask));
            cnt_wave_accum(match, (key >> shift) & 0xFFu, lane, sh.cnt);
          }
        }
        lds_barrier();
        if (tid == 0) {
          uint32_t acc = 0u, b = 0u;
          for (int i = 255; i >= 0; --i) {
            if (acc + sh.cnt[i] >= remaining) { b = (uint32_t)i; break; }
            acc += sh.cnt[i];
          }
          remaining -= acc;
          sh.prefix |= b << shift;
        }
        lds_barrier();
      }
      k_lkey = sh.prefix;
      has_k_lkey = true;

      if (compacted) {
        // Filter b24 superset in-place to exact top_k survivors and convert logits -> probs once.
        const uint32_t i0 = tid, i1 = tid + kThr;
        const bool has0 = (i0 < nc_b24);
        const bool has1 = (i1 < nc_b24);
        const uint32_t id0 = has0 ? sh.cand_id[i0] : 0u;
        const float x0 = has0 ? sh.cand_p[i0] : -INFINITY;
        const bool keep0 = has0 && (logit_key(x0) >= k_lkey);
        const float p0 = keep0 ? prob_from_logit(x0) : 0.0f;
        const uint32_t id1 = has1 ? sh.cand_id[i1] : 0u;
        const float x1 = has1 ? sh.cand_p[i1] : -INFINITY;
        const bool keep1 = has1 && (logit_key(x1) >= k_lkey);
        const float p1 = keep1 ? prob_from_logit(x1) : 0.0f;
        lds_barrier();
        if (tid == 0) sh.n_cand = 0u;
        lds_barrier();
        compact_push(sh, lane, keep0, id0, p0);
        compact_push(sh, lane, keep1, id1, p1);
        lds_barrier();
      } else if ((top_p < 1.0f || min_p > 0.0f || top_k <= kCandCap)) {
        if (tid == 0) sh.n_cand = 0u;
        lds_barrier();
        for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
          const uint32_t v = v0 + tid;
          const bool in_r = (v < vocab);
          const float x = in_r ? lg(v) : -INFINITY;
          const bool take = in_r && (logit_key(x) >= k_lkey);
          const float p = take ? prob_from_logit(x) : 0.0f;
          compact_push(sh, lane, take, v, p);
        }
        lds_barrier();
        compacted = (sh.n_cand <= kCandCap);
      }
    } else {
      if (tid == 0) sh.prefix = 0u;
      lds_barrier();
      uint32_t remaining = top_k;
      for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) sh.cnt[tid] = 0u;
        lds_barrier();
        const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
          const uint32_t v = v0 + tid;
          const bool in_r = (v < vocab);
          const uint32_t key = in_r ? mono(prob_from_logit(lg(v))) : 0u;
          const bool match = in_r && ((key & mask) == (sh.prefix & mask));
          cnt_wave_accum(match, (key >> shift) & 0xFFu, lane, sh.cnt);
        }
        lds_barrier();
        if (tid == 0) {
          uint32_t acc = 0u, b = 0u;
          for (int i = 255; i >= 0; --i) {
            if (acc + sh.cnt[i] >= remaining) { b = (uint32_t)i; break; }
            acc += sh.cnt[i];
          }
          remaining -= acc;
          sh.prefix |= b << shift;
        }
        lds_barrier();
      }
      k_key = sh.prefix;
    }
  }

  // ---- top_p, the same passes accumulating MASS ------------------------------------------------
  //
  // Descend the buckets summing probability until the nucleus target is reached; the bucket that
  // crosses it holds the threshold and the next pass narrows inside it. Ties AT the threshold are
  // all kept, which can overshoot top_p by the mass of the tie — the alternative is inventing an
  // order among equal probabilities.
  //
  // Fast compaction path: when top_k already compacted survivors into LDS, all 4 top_p passes run
  // directly in LDS. Otherwise, after the top byte (shift == 24) is resolved, compact all tokens
  // with high byte >= b into LDS when <= kCandCap so shifts 16, 8, 0 and draw run in LDS.
  uint32_t p_key = 0u;
  if (top_p < 1.0f) {
    if (tid == 0) { sh.prefix = 0u; if (!compacted) sh.n_cand = 0u; }
    if (tid < 256) sh.mass[tid] = 0.0f;
    lds_barrier();
    float target = top_p;
    if (compacted) {
      const uint32_t nc = sh.n_cand;
      for (uint32_t i0 = 0; i0 < nc; i0 += kThr) {
        const uint32_t i = i0 + tid;
        const bool in_r = (i < nc);
        const float p = in_r ? sh.cand_p[i] : 0.0f;
        const uint32_t key = in_r ? mono(p) : 0u;
        mass_wave_accum(in_r, (key >> 24) & 0xFFu, p, lane, sh.mass);
      }
    } else {
      for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
        const uint32_t v = v0 + tid;
        const bool in_r = (v < vocab);
        const float x = in_r ? lg(v) : -INFINITY;
        const bool k_ok = in_r && (has_k_lkey ? (logit_key(x) >= k_lkey) : true);
        const float p = k_ok ? prob_from_logit(x) : 0.0f;
        const uint32_t key = k_ok ? mono(p) : 0u;
        const bool match = k_ok && (has_k_lkey || k_key == 0u || key >= k_key);
        mass_wave_accum(match, (key >> 24) & 0xFFu, p, lane, sh.mass);
      }
    }
    lds_barrier();
    if (tid == 0) {
      float acc = 0.0f;
      uint32_t b = 0u;
      for (int i = 255; i >= 0; --i) {
        if (acc + sh.mass[i] >= target) { b = (uint32_t)i; break; }
        acc += sh.mass[i];
      }
      target -= acc;
      sh.prefix = b << 24;
    }
    lds_barrier();
    if (!compacted) {
      const uint32_t b24 = sh.prefix >> 24;
      for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
        const uint32_t v = v0 + tid;
        const bool in_r = (v < vocab);
        const float x = in_r ? lg(v) : -INFINITY;
        const bool k_ok = in_r && (has_k_lkey ? (logit_key(x) >= k_lkey) : true);
        const float p = k_ok ? prob_from_logit(x) : 0.0f;
        const uint32_t key = k_ok ? mono(p) : 0u;
        const bool take = k_ok && (has_k_lkey || k_key == 0u || key >= k_key) && ((key >> 24) >= b24);
        compact_push(sh, lane, take, v, p);
      }
      lds_barrier();
      compacted = (sh.n_cand <= kCandCap);
    }
    const uint32_t nc = sh.n_cand;
    for (int shift = 16; shift >= 0; shift -= 8) {
      if (tid < 256) sh.mass[tid] = 0.0f;
      lds_barrier();
      const uint32_t mask = 0xFFFFFFFFu << (shift + 8);
      if (compacted) {
        for (uint32_t i0 = 0; i0 < nc; i0 += kThr) {
          const uint32_t i = i0 + tid;
          const bool in_r = (i < nc);
          const float p = in_r ? sh.cand_p[i] : 0.0f;
          const uint32_t key = in_r ? mono(p) : 0u;
          const bool match = in_r && ((key & mask) == (sh.prefix & mask));
          mass_wave_accum(match, (key >> shift) & 0xFFu, p, lane, sh.mass);
        }
      } else {
        for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
          const uint32_t v = v0 + tid;
          const bool in_r = (v < vocab);
          const float x = in_r ? lg(v) : -INFINITY;
          const bool k_ok = in_r && (has_k_lkey ? (logit_key(x) >= k_lkey) : true);
          const float p = k_ok ? prob_from_logit(x) : 0.0f;
          const uint32_t key = k_ok ? mono(p) : 0u;
          const bool match = k_ok && ((key & mask) == (sh.prefix & mask)) &&
                             (has_k_lkey || k_key == 0u || key >= k_key);
          mass_wave_accum(match, (key >> shift) & 0xFFu, p, lane, sh.mass);
        }
      }
      lds_barrier();
      if (tid == 0) {
        float acc = 0.0f;
        uint32_t b = 0u;
        for (int i = 255; i >= 0; --i) {
          if (acc + sh.mass[i] >= target) { b = (uint32_t)i; break; }
          acc += sh.mass[i];
        }
        target -= acc;
        sh.prefix |= b << shift;
      }
      lds_barrier();
    }
    p_key = sh.prefix;
  }

  // min_p is a floor relative to the mode, and the mode's probability is exp(0)/Z.
  const float floor_p = min_p > 0.0f ? min_p * inv_z : 0.0f;

  auto keep_p = [&](float p) {
    const uint32_t key = mono(p);
    if (!has_k_lkey && k_key && key < k_key) return false;
    if (p_key && key < p_key) return false;
    return !(p < floor_p);
  };
  auto keep_xp = [&](float x, float p) {
    if (has_k_lkey && logit_key(x) < k_lkey) return false;
    return keep_p(p);
  };

  if (!compacted && min_p > 0.0f) {
    if (tid == 0) sh.n_cand = 0u;
    lds_barrier();
    for (uint32_t v0 = 0; v0 < vocab; v0 += kThr) {
      const uint32_t v = v0 + tid;
      const bool in_r = (v < vocab);
      const float x = in_r ? lg(v) : -INFINITY;
      const float p = in_r ? prob_from_logit(x) : 0.0f;
      const bool take = in_r && keep_xp(x, p) && (p > 0.0f);
      compact_push(sh, lane, take, v, p);
    }
    lds_barrier();
    compacted = (sh.n_cand <= kCandCap);
  }

  // ---- the surviving mass, with and without the proposal ----------------------------------------
  float kt = 0.0f, ke = 0.0f, pq = 0.0f;
  uint32_t c_id0 = 0u, c_id1 = 0u;
  float c_p0 = 0.0f, c_p1 = 0.0f;
  bool c_keep0 = false, c_keep1 = false;
  if (compacted) {
    const uint32_t nc = sh.n_cand;
    const uint32_t i0 = tid, i1 = tid + kThr;
    if (i0 < nc) {
      c_p0 = sh.cand_p[i0];
      if (keep_p(c_p0)) {
        c_id0 = sh.cand_id[i0];
        kt += c_p0;
        if (c_id0 == q) pq += c_p0; else ke += c_p0;
        c_keep0 = (c_p0 > 0.0f);
      }
    }
    if (i1 < nc) {
      c_p1 = sh.cand_p[i1];
      if (keep_p(c_p1)) {
        c_id1 = sh.cand_id[i1];
        kt += c_p1;
        if (c_id1 == q) pq += c_p1; else ke += c_p1;
        c_keep1 = (c_p1 > 0.0f);
      }
    }
  } else {
    for (uint32_t v = tid; v < vocab; v += kThr) {
      const float x = lg(v);
      const float p = prob_from_logit(x);
      if (!keep_xp(x, p)) continue;
      kt += p;
      if (v == q) pq += p; else ke += p;
    }
  }
  const float keep_total = reduce_sum(sh, kt);
  const float excl_total = reduce_sum(sh, ke);
  const float p_query = reduce_sum(sh, pq);
  if (tid == 0) {
    sh.keep_total = keep_total;
    sh.excl_total = excl_total;
    sh.p_query = p_query;
  }
  lds_barrier();

  if (compacted) {
    // Filter/compact survivors in parallel, then sort via 1024-thread LDS bitonic sort
    // (descending prob, ascending token_id on exact ties) before inverse-CDF draw.
    if (tid == 0) sh.n_cand = 0u;
    lds_barrier();
    compact_push(sh, lane, c_keep0, c_id0, c_p0);
    compact_push(sh, lane, c_keep1, c_id1, c_p1);
    lds_barrier();
    const uint32_t ns = sh.n_cand;
    if (ns > 1u) {
      uint32_t npow2 = 1u;
      while (npow2 < ns) npow2 <<= 1;
      for (uint32_t i = ns + tid; i < npow2; i += kThr) {
        sh.cand_id[i] = 0xFFFFFFFFu;
        sh.cand_p[i] = -1.0f;
      }
      lds_barrier();
      auto comes_before = [](float pa, uint32_t ida, float pb, uint32_t idb) -> bool {
        return (pa > pb) || (pa == pb && ida < idb);
      };
      const uint32_t half = npow2 >> 1;
      for (uint32_t k = 2u; k <= npow2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
          if (tid < half) {
            const uint32_t lo_mask = j - 1u;
            const uint32_t i = ((tid & ~lo_mask) << 1) | (tid & lo_mask);
            const uint32_t ixj = i | j;
            const float pa = sh.cand_p[i];
            const float pb = sh.cand_p[ixj];
            const uint32_t ida = sh.cand_id[i];
            const uint32_t idb = sh.cand_id[ixj];
            const bool asc = ((i & k) == 0u);
            const bool swap = asc ? comes_before(pb, idb, pa, ida)
                                  : comes_before(pa, ida, pb, idb);
            if (swap) {
              sh.cand_p[i] = pb;
              sh.cand_p[ixj] = pa;
              sh.cand_id[i] = idb;
              sh.cand_id[ixj] = ida;
            }
          }
          lds_barrier();
        }
      }
    }
    if (tid == 0) {
      auto draw_compacted = [&](float uu, float total, uint32_t excl) -> uint32_t {
        if (!(total > 0.0f) || ns == 0u) return 0u;
        const float want = uu * total;
        float acc = 0.0f;
        uint32_t last = 0u;
        for (uint32_t i = 0; i < ns; ++i) {
          const uint32_t v = sh.cand_id[i];
          const float p = sh.cand_p[i];
          if (v == excl) continue;
          last = v;
          acc += p;
          if (acc >= want) return v;
        }
        return last;
      };
      out[pos].tok = draw_compacted(u[2 * pos + 0], sh.keep_total, 0xFFFFFFFFu);
      out[pos].tok_excl = draw_compacted(u[2 * pos + 1], sh.excl_total, q);
      out[pos].p_query = sh.keep_total > 0.0f ? sh.p_query / sh.keep_total : 0.0f;
    }
    return;
  }

  // ---- inverse CDF, in two stages ---------------------------------------------------------------
  //
  // CONTIGUOUS slices, not the strided ones every other loop here uses, and that is the whole
  // correctness argument. An inverse CDF walks the distribution in some order, and any fixed order
  // samples correctly — but only ASCENDING TOKEN ID makes the answer a property of the uniform
  // rather than of the block size. Strided slices put token 256 second; a host reference, another
  // implementation, or this kernel at a different kThr would all disagree about which token a given
  // draw selects. Contiguous slices make the per-thread prefix the id prefix, so they agree.
  //
  // Each thread sums its own range, thread 0 finds which range the draw lands in, that thread
  // rescans it. Exact, and no sort. Every thread reaches both calls, so the barriers are uniform.
  const uint32_t chunk = (vocab + kThr - 1) / kThr;
  const uint32_t lo = tid * chunk;
  const uint32_t hi = lo + chunk < vocab ? lo + chunk : vocab;

  auto draw = [&](float uu, float total, uint32_t excl) -> uint32_t {
    if (!(total > 0.0f)) return 0u;
    const float want = uu * total;
    float mine = 0.0f;
    // amdnas-fixes 2026-09-21: remember the highest kept id in THIS slice so a drift miss below can fall back to the
    // highest kept id in the whole block rather than to 0xFFFFFFFF (see the fallback after the slice walk).
    int32_t my_last = -1;
    for (uint32_t v = lo; v < hi; ++v) {
      const float x = lg(v);
      const float p = prob_from_logit(x);
      if (!keep_xp(x, p) || v == excl || !(p > 0.0f)) continue;
      mine += p;
      my_last = (int32_t)v;
    }
    sh.red[tid] = mine;
    lds_barrier();
    if (tid == 0) {
      float acc = 0.0f;
      uint32_t who = kThr - 1;
      for (uint32_t k = 0; k < kThr; ++k) {
        if (acc + sh.red[k] >= want) { who = k; break; }
        acc += sh.red[k];
      }
      sh.slice = who;
      sh.slice_base = acc;
      sh.pick = 0xFFFFFFFFu;
    }
    lds_barrier();
    if (tid == sh.slice) {
      float acc = sh.slice_base;
      uint32_t last = 0xFFFFFFFFu;
      for (uint32_t v = lo; v < hi; ++v) {
        const float x = lg(v);
        const float p = prob_from_logit(x);
        if (!keep_xp(x, p) || v == excl || !(p > 0.0f)) continue;
        last = v;
        acc += p;
        if (acc >= want) { sh.pick = v; break; }
      }
      // Float drift can leave the walk a hair short at the very top of the range; the last kept
      // token in this range is the right answer there, not token 0.
      if (sh.pick == 0xFFFFFFFFu) sh.pick = last;
    }
    lds_barrier();
    // amdnas-fixes 2026-09-21 (BUG): `keep_total` is a STRIDED sum and the slices are CONTIGUOUS sums, so with a flat
    // distribution `want` can exceed the sum of every slice. The walk above then falls to slice kThr-1 — the top of the
    // vocabulary, the special-token region that top_p filters out — which holds no kept token, `last` stays 0xFFFFFFFF
    // and the kernel returned an OUT-OF-RANGE token id. Fall back to the highest kept id anywhere in the block.
    if (sh.pick == 0xFFFFFFFFu) {
      uint32_t mx = (uint32_t)(my_last + 1);      // 0 = none, else id+1, so a plain max reduction works
      for (uint32_t o = 16u; o; o >>= 1) mx = max(mx, wave32_shuffle_xor(mx, o));
      if (lane == 0u) sh.red_i[wave] = mx;
      lds_barrier();
      if (wave == 0u) {
        mx = sh.red_i[lane];
        for (uint32_t o = 16u; o; o >>= 1) mx = max(mx, wave32_shuffle_xor(mx, o));
        if (lane == 0u) sh.pick = mx ? mx - 1u : 0u;
      }
      lds_barrier();
    }
    const uint32_t r = sh.pick;
    lds_barrier();
    return r;
  };

  const uint32_t t1 = draw(u[2 * pos + 0], sh.keep_total, 0xFFFFFFFFu);
  const uint32_t t2 = draw(u[2 * pos + 1], sh.excl_total, q);

  if (tid == 0) {
    out[pos].tok = t1;
    out[pos].tok_excl = t2;
    out[pos].p_query = sh.keep_total > 0.0f ? sh.p_query / sh.keep_total : 0.0f;
  }
}

}  // namespace

__global__ void repeat_penalty_kernel(float* __restrict__ plane, uint32_t vocab,
                                      uint32_t row_stride, uint32_t col_stride, uint32_t n,
                                      const uint32_t* __restrict__ ids, uint32_t n_ids,
                                      float penalty) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_ids) return;
  const uint32_t id = ids[i];
  if (id >= vocab) return;
  float* const row = plane + (size_t)id * row_stride;
  for (uint32_t c = 0; c < n; ++c) {
    float& x = row[(size_t)c * col_stride];
    // The same rule sampler.cpp uses: divide a positive logit, multiply a negative one. Squaring
    // the penalty on an already-negative token would make it MORE likely, which is the opposite of
    // what a repetition penalty is for.
    x = (x > 0.0f) ? x / penalty : x * penalty;
  }
}

bool apply_repeat_penalty_hip(float* logits, uint32_t vocab, uint32_t n,
                              uint32_t row_stride, uint32_t col_stride,
                              const uint32_t* d_ids, uint32_t n_ids, float penalty, void* stream) {
  if (!logits || !d_ids || !n_ids || !vocab || !n) return true;   // nothing to do, not a failure
  if (!(penalty > 0.0f) || penalty == 1.0f) return true;
  const uint32_t threads = 128;
  const uint32_t blocks = (n_ids + threads - 1) / threads;
  hipLaunchKernelGGL(repeat_penalty_kernel, dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                     logits, vocab, row_stride, col_stride, n, d_ids, n_ids, penalty);
  return hipGetLastError() == hipSuccess;
}

// DRY, on the same plane and for a different failure: a token-level penalty cannot break a cycle
// whose tokens are individually ordinary ("Hmm", " —", ".", "\n\n"). What repeats there is the
// SEQUENCE, so the suppression has to be aimed by the sequence — the ids the host found after the
// current suffix n-gram last time — and it has to be a constart subtraction rather than a ratio,
// because a confident loop can sit several logits above its alternatives and a divide of 2 leaves
// it on top. Subtracting is the only shape that removes a token from the nucleus outright.
__global__ void dry_penalty_kernel(float* __restrict__ plane, uint32_t vocab, uint32_t row_stride,
                                   uint32_t col_stride, uint32_t n,
                                   const uint32_t* __restrict__ ids, uint32_t n_ids,
                                   float delta) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_ids) return;
  const uint32_t id = ids[i];
  if (id >= vocab) return;
  float* const row = plane + (size_t)id * row_stride;
  for (uint32_t c = 0; c < n; ++c) row[(size_t)c * col_stride] -= delta;
}

bool apply_dry_penalty_hip(float* logits, uint32_t vocab, uint32_t n, uint32_t row_stride,
                           uint32_t col_stride, const uint32_t* d_ids, uint32_t n_ids,
                           float delta, void* stream) {
  if (!logits || !d_ids || !n_ids || !vocab || !n) return true;
  if (!(delta > 0.0f)) return true;
  const uint32_t threads = 128;
  const uint32_t blocks = (n_ids + threads - 1) / threads;
  hipLaunchKernelGGL(dry_penalty_kernel, dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                     logits, vocab, row_stride, col_stride, n, d_ids, n_ids, delta);
  return hipGetLastError() == hipSuccess;
}

// Fused repeat + DRY penalties in one kernel pass: exact sequential equivalence
// (repeat_penalty divide/multiply applied first, then dry_delta subtraction) with zero
// cross-thread races even when repeat_ids and dry_ids overlap or contain duplicates.
__global__ void penalties_kernel(
    float* __restrict__ plane, uint32_t vocab, uint32_t row_stride, uint32_t col_stride,
    uint32_t n, const uint32_t* __restrict__ repeat_ids, uint32_t n_repeat, float repeat_penalty,
    const uint32_t* __restrict__ dry_ids, uint32_t n_dry, float dry_delta) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const bool do_rep = (repeat_penalty > 0.0f) && (repeat_penalty != 1.0f);
  const bool do_dry = (dry_delta > 0.0f);
  if (tid < n_repeat) {
    if (!do_rep) return;
    const uint32_t id = repeat_ids[tid];
    if (id >= vocab) return;
    for (uint32_t k = 0u; k < tid; ++k) {
      if (repeat_ids[k] == id) return;
    }
    uint32_t cnt_rep = 1u;
    for (uint32_t k = tid + 1u; k < n_repeat; ++k) {
      if (repeat_ids[k] == id) ++cnt_rep;
    }
    uint32_t cnt_dry = 0u;
    if (do_dry && dry_ids) {
      for (uint32_t k = 0u; k < n_dry; ++k) {
        if (dry_ids[k] == id) ++cnt_dry;
      }
    }
    float* const row = plane + (size_t)id * row_stride;
    for (uint32_t c = 0u; c < n; ++c) {
      float x = row[(size_t)c * col_stride];
      for (uint32_t r = 0u; r < cnt_rep; ++r) {
        x = (x > 0.0f) ? x / repeat_penalty : x * repeat_penalty;
      }
      for (uint32_t d = 0u; d < cnt_dry; ++d) {
        x -= dry_delta;
      }
      row[(size_t)c * col_stride] = x;
    }
    return;
  }
  const uint32_t j = tid - n_repeat;
  if (j >= n_dry || !do_dry) return;
  const uint32_t id = dry_ids[j];
  if (id >= vocab) return;
  if (do_rep && repeat_ids) {
    for (uint32_t k = 0u; k < n_repeat; ++k) {
      if (repeat_ids[k] == id) return;
    }
  }
  for (uint32_t k = 0u; k < j; ++k) {
    if (dry_ids[k] == id) return;
  }
  uint32_t cnt_dry = 1u;
  for (uint32_t k = j + 1u; k < n_dry; ++k) {
    if (dry_ids[k] == id) ++cnt_dry;
  }
  float* const row = plane + (size_t)id * row_stride;
  for (uint32_t c = 0u; c < n; ++c) {
    float x = row[(size_t)c * col_stride];
    for (uint32_t d = 0u; d < cnt_dry; ++d) {
      x -= dry_delta;
    }
    row[(size_t)c * col_stride] = x;
  }
}

bool apply_penalties_hip(float* logits, uint32_t vocab, uint32_t n, uint32_t row_stride,
                       uint32_t col_stride, const uint32_t* d_repeat_ids, uint32_t n_repeat,
                       float repeat_penalty, const uint32_t* d_dry_ids, uint32_t n_dry,
                       float dry_delta, void* stream) {
  if (!logits || !vocab || !n) return true;
  const bool do_rep = d_repeat_ids && n_repeat && (repeat_penalty > 0.0f) &&
                      (repeat_penalty != 1.0f);
  const bool do_dry = d_dry_ids && n_dry && (dry_delta > 0.0f);
  if (!do_rep && !do_dry) return true;
  if (sampler_fast_enabled() && (!do_rep || n_repeat <= 1024u) && (!do_dry || n_dry <= 1024u)) {
    if (do_rep && do_dry) {
      const uint32_t total = n_repeat + n_dry;
      const uint32_t threads = 128u;
      const uint32_t blocks = (total + threads - 1u) / threads;
      hipLaunchKernelGGL(penalties_kernel, dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                         logits, vocab, row_stride, col_stride, n, d_repeat_ids, n_repeat,
                         repeat_penalty, d_dry_ids, n_dry, dry_delta);
      return hipGetLastError() == hipSuccess;
    }
    if (do_rep) {
      return apply_repeat_penalty_hip(logits, vocab, n, row_stride, col_stride, d_repeat_ids,
                                      n_repeat, repeat_penalty, stream);
    }
    return apply_dry_penalty_hip(logits, vocab, n, row_stride, col_stride, d_dry_ids, n_dry,
                                 dry_delta, stream);
  }
  if (do_rep &&
      !apply_repeat_penalty_hip(logits, vocab, n, row_stride, col_stride, d_repeat_ids, n_repeat,
                                repeat_penalty, stream)) {
    return false;
  }
  if (do_dry &&
      !apply_dry_penalty_hip(logits, vocab, n, row_stride, col_stride, d_dry_ids, n_dry, dry_delta,
                             stream)) {
    return false;
  }
  return true;
}

bool batch_sample_hip(const float* logits, uint32_t vocab, uint32_t n,
                      uint32_t row_stride, uint32_t col_stride,
                      const uint32_t* d_query, const float* d_u, SampleParams p,
                      SpecDraw* d_out, void* stream) {
  if (!logits || !d_out || !d_u || !n || !vocab) return false;
  if (sampler_fast_enabled()) {
    hipLaunchKernelGGL((sample_kernel<true>), dim3(n), dim3(kThr), 0, (hipStream_t)stream, logits,
                       vocab, row_stride, col_stride, d_query, d_u, p.temperature, p.top_p,
                       p.top_k, p.min_p, d_out);
  } else {
    hipLaunchKernelGGL((sample_kernel<false>), dim3(n), dim3(kThr), 0, (hipStream_t)stream, logits,
                       vocab, row_stride, col_stride, d_query, d_u, p.temperature, p.top_p,
                       p.top_k, p.min_p, d_out);
  }
  return hipGetLastError() == hipSuccess;
}

}  // namespace aff
