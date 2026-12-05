#include "engine/cpu_dispatch.h"
#include "engine/expert_heat.h"
#include "engine/expert_kernel.h"
#include "engine/model.h"
#include "format/aff_format.h"
#include "quant/blockquant.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      std::abort();                                                               \
    }                                                                             \
  } while (0)

namespace {

using namespace aff;

void test_basic_tie_break_and_guards() {
  ExpertHeat eh;
  HeatParams p;
  p.decay = 0.98f;
  p.hysteresis = 1.25f;
  p.min_gain = 1.5f;
  eh.init(/*n_layer=*/2, /*n_expert=*/4, p);

  // Layer 0 holds 3 resident experts; layer 1 holds 1 resident expert.
  eh.set_tier(0, ExpertTier::Vram);
  eh.set_tier(1, ExpertTier::Vram);
  eh.set_tier(2, ExpertTier::Vram);
  eh.set_tier(3, ExpertTier::Pool);

  eh.set_tier(4, ExpertTier::Vram);
  eh.set_tier(5, ExpertTier::Pool);
  eh.set_tier(6, ExpertTier::Pool);
  eh.set_tier(7, ExpertTier::Pool);

  const uint32_t sel_e = 1; // expert 1 in layer 1 -> global idx 5
  const uint32_t cnt = 2;
  eh.observe(1, &sel_e, 1, &cnt);

  uint32_t prom = 0, dem = 0;
  CHECK(eh.pick(&prom, &dem));
  CHECK(prom == 5u);
  // Victim at heat==0 comes from layer 0 (most resident experts = 3).
  CHECK(dem < 4u);

  std::printf("PASS: test_basic_tie_break_and_guards\n");
}

void test_max_block_credit() {
  ExpertHeat eh;
  HeatParams p;
  p.decay = 0.992f;
  p.hysteresis = 1.25f;
  p.min_gain = 3.0f;
  p.max_block_credit = 2;
  eh.init(/*n_layer=*/1, /*n_expert=*/4, p);

  eh.set_tier(0, ExpertTier::Vram);
  eh.set_tier(1, ExpertTier::Pool);

  // Single-block sighting with count=6 must be capped at +2.0 (< min_gain 3.0).
  const uint32_t e = 1;
  const uint32_t count = 6;
  eh.observe(0, &e, 1, &count);
  CHECK(eh.heat(1) == 2.0f);

  uint32_t prom = 0, dem = 0;
  CHECK(!eh.pick(&prom, &dem));

  eh.note_missing(0, &e, 1);
  CHECK(!eh.pick_demand(&prom, &dem));

  // Second block sighting reaches 2.0 * 0.992 + 2.0 = 3.984 >= 3.0 -> passes.
  eh.observe(0, &e, 1, &count);
  CHECK(eh.pick(&prom, &dem));
  CHECK(prom == 1u && dem == 0u);

  eh.note_missing(0, &e, 1);
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 1u && dem == 0u);

  std::printf("PASS: test_max_block_credit\n");
}

void test_cooldown_steps() {
  ExpertHeat eh;
  HeatParams p;
  p.decay = 1.0f;
  p.hysteresis = 1.0f;
  p.min_gain = 1.0f;
  p.cooldown_steps = 16;
  const uint32_t n_layer = 3;
  const uint32_t n_expert = 4;
  eh.init(n_layer, n_expert, p);

  // Initial tier setup (ticks == 0) must not arm cooldown.
  eh.set_tier(0, ExpertTier::Vram);
  eh.set_tier(1, ExpertTier::Vram);
  eh.set_tier(2, ExpertTier::Pool);
  eh.set_tier(3, ExpertTier::Pool);

  // Advance 1 tick so ticks_ > 0, and heat up pooled expert 2.
  const uint32_t e2 = 2;
  const uint32_t c5 = 5;
  eh.observe(0, &e2, 1, &c5);
  CHECK(eh.ticks() == 1);

  uint32_t prom = 0, dem = 0;
  CHECK(eh.pick(&prom, &dem));
  CHECK(prom == 2u);

  // Publish swap: 2 -> Vram, 0 -> Pool (both enter cooldown for 16 * n_layer = 48 ticks).
  eh.set_tier(2, ExpertTier::Vram);
  eh.set_tier(0, ExpertTier::Pool);

  // Even if expert 0 becomes hotter than expert 1, cooldown blocks re-promotion/demotion
  // for 16 * n_layer - 1 ticks.
  const uint32_t e0 = 0;
  const uint32_t c10 = 10;
  for (uint32_t t = 0; t < p.cooldown_steps * n_layer - 1; ++t) {
    eh.observe(0, &e0, 1, &c10);
    // Expert 0 (on cooldown) cannot be promoted; expert 2 (on cooldown) cannot be demoted,
    // though expert 1 is not on cooldown so only 0 is blocked as candidate.
    CHECK(!eh.pick(&prom, &dem));
    eh.note_missing(0, &e0, 1);
    CHECK(!eh.pick_demand(&prom, &dem));
  }

  // On the 16 * n_layer-th tick, cooldown expires and expert 0 can be promoted again.
  eh.observe(0, &e0, 1, &c10);
  CHECK(eh.pick(&prom, &dem));
  CHECK(prom == 0u && dem == 1u);

  eh.note_missing(0, &e0, 1);
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 0u && dem == 1u);

  // Verify cooldown also protects a recently promoted Vram victim from immediate demotion.
  // Publish the (0 -> Vram, 1 -> Pool) swap, then place idx 4 in Vram (all at ticks > 0 -> cooldown).
  // Expert 3 was placed in Pool at ticks==0 (not on cooldown).
  eh.set_tier(0, ExpertTier::Vram);
  eh.set_tier(1, ExpertTier::Pool);
  eh.set_tier(4, ExpertTier::Vram);
  const uint32_t e_l0_2 = 2;
  const uint32_t e_l0_3 = 3;
  eh.observe(0, &e_l0_2, 1, &c10);
  eh.observe(0, &e_l0_3, 1, &c10);
  // Now Vram experts: 0 (high heat, on cooldown), 2 (cooldown expired, heat=15), 4 (ON COOLDOWN, heat=0).
  // Pool expert 3 (not on cooldown, heat=10): fails against 2 (10 < 15+1) and must skip 4 due to cooldown.
  CHECK(!eh.pick(&prom, &dem));
  eh.note_missing(0, &e_l0_3, 1);
  CHECK(!eh.pick_demand(&prom, &dem));

  // Advance cooldown_steps * n_layer ticks on layer 2 (leaves layer 0 & 1 heats untouched).
  const uint32_t e_l2_0 = 0;
  for (uint32_t t = 0; t < p.cooldown_steps * n_layer; ++t) eh.observe(2, &e_l2_0, 1, &c5);
  CHECK(eh.pick(&prom, &dem));
  CHECK(prom == 3u && dem == 4u);

  std::printf("PASS: test_cooldown_steps\n");
}

void test_expert_kernel_v2_parity() {
  const int saved_var = cpu_kernel_variant();
  if (active_cpu_isa() == CpuIsa::Avx512) {
    // Skylake-SP (AVX512F without VBMI) must default to dual-accumulator v2 (2), not v4/v1 fallback.
    CHECK(saved_var == 2);
  }

  const QuantSpec spec = expert_quant_spec(AFF_Q2P875);
  Codebook cb;
  cb.pair = 2u;
  cb.variants = 4u;
  cb.k = 32u;
  cb.v.resize((size_t)cb.variants * cb.k * cb.pair);
  for (uint32_t v = 0; v < cb.variants; ++v) {
    for (uint32_t c = 0; c < cb.k; ++c) {
      cb.v[((size_t)v * cb.k + c) * 2u + 0u] = (static_cast<float>(c) - 15.5f) * (0.05f + 0.01f * v);
      cb.v[((size_t)v * cb.k + c) * 2u + 1u] = (15.5f - static_cast<float>(c)) * (0.04f + 0.015f * v);
    }
  }

  for (uint64_t cols : {64ULL, 96ULL}) {
    const uint64_t rows = 16u;
    std::vector<float> W(rows * cols, 0.0f);
    for (uint64_t r = 0; r < rows; ++r) {
      for (uint64_t c = 0; c < cols; ++c) {
        // Leave row 3 blocks 2..3 zero so zero-scale fast-skip path is also exercised.
        if (r == 3u && c >= 32u && c < 64u) continue;
        const uint64_t idx = r * cols + c;
        W[idx] = std::sin(static_cast<float>(idx) * 0.37f) * 1.3f;
      }
    }
    QuantizedMatrix q;
    std::string err;
    CHECK(quantize_matrix(W.data(), rows, cols, spec, cb, &q, &err));
    const ExpertMatrixView view = view_of(q);

    std::vector<float> x(cols);
    for (uint64_t c = 0; c < cols; ++c) x[c] = std::cos(static_cast<float>(c) * 0.23f);

    std::vector<float> y_ref(rows, 0.25f), y_v1(rows, 0.25f), y_v2(rows, 0.25f), y_v4(rows, 0.25f);
    {
      std::vector<float> tmp(rows, 0.0f);
      expert_gemv_reference(view, cb, x.data(), tmp.data());
      for (uint64_t r = 0; r < rows; ++r) y_ref[r] += 0.75f * tmp[r];
    }

    cpu_kernel_variant(1);
    expert_gemv_scaled(view, cb, x.data(), 0.75f, y_v1.data());

    cpu_kernel_variant(2);
    expert_gemv_scaled(view, cb, x.data(), 0.75f, y_v2.data());

    cpu_kernel_variant(4);
    expert_gemv_scaled(view, cb, x.data(), 0.75f, y_v4.data());

    cpu_kernel_variant(saved_var);

    for (uint64_t r = 0; r < rows; ++r) {
      CHECK(std::fabs(y_v2[r] - y_ref[r]) < 1e-3f);
      CHECK(std::fabs(y_v2[r] - y_v1[r]) < 1e-4f);
      CHECK(std::fabs(y_v4[r] - y_v2[r]) < 1e-4f);
    }
  }
  std::printf("PASS: test_expert_kernel_v2_parity\n");
}

void test_pin_numa0_behavior() {
#ifdef __linux__
  const char* orig_env = std::getenv("AFF_PIN_NUMA0");
  const std::string saved_env = orig_env ? orig_env : "";
  const bool had_env = orig_env != nullptr;

  // Test AFF_PIN_NUMA0=0 disables pinning cleanly on a dedicated thread.
  ::setenv("AFF_PIN_NUMA0", "0", 1);
  {
    bool res = true;
    std::thread([&] { res = pin_thread_numa0(); }).join();
    CHECK(!res);
  }

  // Test empty intersection (if CPU 24 is online & allowed in current cpuset) no-ops gracefully.
  ::setenv("AFF_PIN_NUMA0", "1", 1);
  cpu_set_t cur;
  CPU_ZERO(&cur);
  if (sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_ISSET(24, &cur)) {
    std::thread([&] {
      cpu_set_t s1, before, after;
      CPU_ZERO(&s1);
      CPU_SET(24, &s1);
      if (sched_setaffinity(0, sizeof(s1), &s1) == 0) {
        CPU_ZERO(&before);
        CPU_ZERO(&after);
        CHECK(sched_getaffinity(0, sizeof(before), &before) == 0);
        const bool pinned = pin_thread_numa0();
        CHECK(!pinned);
        CHECK(sched_getaffinity(0, sizeof(after), &after) == 0);
        CHECK(CPU_EQUAL(&before, &after));
      }
    }).join();
  }

  if (had_env) ::setenv("AFF_PIN_NUMA0", saved_env.c_str(), 1);
  else ::unsetenv("AFF_PIN_NUMA0");
#endif
  std::printf("PASS: test_pin_numa0_behavior\n");
}

void test_demand_append_dedup_and_clear() {
  ExpertHeat eh;
  HeatParams p;
  p.decay = 1.0f;
  p.hysteresis = 1.25f;
  p.min_gain = 1.5f;
  // 3 layers, 4 experts each -> 12 global indices.
  eh.init(/*n_layer=*/3, /*n_expert=*/4, p);

  // Layer 0: 3 in Vram (0,1,2), 1 in Pool (3).
  eh.set_tier(0, ExpertTier::Vram);
  eh.set_tier(1, ExpertTier::Vram);
  eh.set_tier(2, ExpertTier::Vram);
  eh.set_tier(3, ExpertTier::Pool);
  // Layer 1: 1 in Vram (4), 3 in Pool (5,6,7).
  eh.set_tier(4, ExpertTier::Vram);
  eh.set_tier(5, ExpertTier::Pool);
  eh.set_tier(6, ExpertTier::Pool);
  eh.set_tier(7, ExpertTier::Pool);
  // Layer 2: 2 in Vram (8,9), 2 in Pool (10,11).
  eh.set_tier(8, ExpertTier::Vram);
  eh.set_tier(9, ExpertTier::Vram);
  eh.set_tier(10, ExpertTier::Pool);
  eh.set_tier(11, ExpertTier::Pool);

  // Warm up pooled candidates with distinct credits:
  // idx 3 (cold miss: heat 1.0 < min_gain 1.5, rejected),
  // idx 5 (heat 2.0 >= 1.5, accepted),
  // idx 7 (heat 3.0 >= 1.5, accepted),
  // idx 11 (heat 4.0 >= 1.5, accepted).
  const uint32_t e0[] = {3};
  const uint32_t c0[] = {1};
  eh.observe(0, e0, 1, c0);
  const uint32_t e1[] = {1, 3};
  const uint32_t c1[] = {2, 3};
  eh.observe(1, e1, 2, c1);
  const uint32_t e2[] = {3};
  const uint32_t c2[] = {4};
  eh.observe(2, e2, 1, c2);

  // Multi-layer append with duplicates both within a call and across calls.
  const uint32_t m0[] = {3, 3};
  const uint32_t m1[] = {1, 3, 1};
  const uint32_t m1_dup[] = {1};
  const uint32_t m2[] = {3, 3};
  eh.clear_demand();
  eh.note_missing(0, m0, 2, /*append=*/true);
  eh.note_missing(1, m1, 3, /*append=*/true);
  eh.note_missing(1, m1_dup, 1, /*append=*/true);
  eh.note_missing(2, m2, 2, /*append=*/true);

  uint32_t prom = 0, dem = 0;
  // First pick skips idx 3 (heat 1.0 < 1.5), admits idx 5 (layer 1 expert 1),
  // demotes coldest from layer 0 (res_count 3 > layer 2's 2 > layer 1's 1).
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 5u);
  CHECK(dem < 4u);
  eh.set_busy(prom, true);
  eh.set_busy(dem, true);

  // Second pick continues through remaining queue: idx 7 (deduped from [1, 3, 1] + [1]).
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 7u);
  CHECK(dem < 4u);
  eh.set_busy(prom, true);
  eh.set_busy(dem, true);

  // Third pick returns idx 11 (deduped from [3, 3] on layer 2).
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 11u);
  CHECK(dem < 4u);
  eh.set_busy(prom, true);
  eh.set_busy(dem, true);

  // Queue is now empty because duplicates were filtered.
  CHECK(!eh.pick_demand(&prom, &dem));

  // Verify clear_demand() resets demand_seen_ and drops queued misses.
  eh.set_busy(5, false);
  eh.set_busy(7, false);
  eh.set_busy(11, false);
  eh.set_busy(0, false);
  eh.set_busy(1, false);
  eh.set_busy(2, false);
  eh.note_missing(1, m1, 3, /*append=*/true);
  eh.clear_demand();
  CHECK(!eh.pick_demand(&prom, &dem));
  eh.note_missing(1, m1, 3, /*append=*/true);
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 5u);

  // Verify default append=false clears prior queued layers.
  eh.note_missing(2, m2, 2);
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 11u);
  CHECK(!eh.pick_demand(&prom, &dem));

  // Verify pick_demand() and pick() choose the exact same victim (tie-break included) when
  // the hottest pooled expert is also at the head of demand_.
  const uint32_t d_hot[] = {3};
  eh.note_missing(2, d_hot, 1);  // idx 11 (heat 4.0, hottest overall)
  uint32_t p_pick = 0, d_pick = 0;
  CHECK(eh.pick(&p_pick, &d_pick));
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == p_pick && dem == d_pick);

  std::printf("PASS: test_demand_append_dedup_and_clear\n");
}

void test_set_tier_no_cooldown() {
  ExpertHeat eh;
  HeatParams p;
  p.decay = 1.0f;
  p.hysteresis = 1.0f;
  p.min_gain = 1.0f;
  p.cooldown_steps = 8;
  const uint32_t n_layer = 2;
  const uint32_t n_expert = 4;
  eh.init(n_layer, n_expert, p);

  // Initial setup at ticks == 0: 2 resident in layer 0 (0, 1), 2 resident in layer 1 (4, 5).
  eh.set_tier(0, ExpertTier::Vram);
  eh.set_tier(1, ExpertTier::Vram);
  eh.set_tier(2, ExpertTier::Pool);
  eh.set_tier(3, ExpertTier::Pool);
  eh.set_tier(4, ExpertTier::Vram);
  eh.set_tier(5, ExpertTier::Vram);
  eh.set_tier(6, ExpertTier::Pool);
  eh.set_tier(7, ExpertTier::Pool);

  // Advance ticks_ > 0 so cooldowns arm on set_tier().
  const uint32_t e3 = 3;
  const uint32_t c5 = 5;
  eh.observe(0, &e3, 1, &c5);
  CHECK(eh.ticks() == 1);

  // Demote idx 5 via set_tier_no_cooldown -> res_count[1] drops 2 -> 1, res_count[0] remains 2.
  eh.set_tier_no_cooldown(5, ExpertTier::Pool);
  CHECK(eh.tier(5) == ExpertTier::Pool);

  // Toggle idx 3 Pool -> Vram -> Pool via set_tier_no_cooldown: must update tier & res_count
  // without setting cooldown_until_[3].
  eh.set_tier_no_cooldown(3, ExpertTier::Vram);
  CHECK(eh.tier(3) == ExpertTier::Vram);
  eh.set_tier_no_cooldown(3, ExpertTier::Pool);
  CHECK(eh.tier(3) == ExpertTier::Pool);

  // Out-of-bounds index is a safe no-op.
  eh.set_tier_no_cooldown(9999u, ExpertTier::Vram);

  // pick() & pick_demand() must immediately select idx 3 (no cooldown) and demote from layer 0
  // (res_count[0] == 2 > res_count[1] == 1 at heat == 0).
  uint32_t prom = 0, dem = 0;
  CHECK(eh.pick(&prom, &dem));
  CHECK(prom == 3u && dem < 4u);

  eh.note_missing(0, &e3, 1);
  CHECK(eh.pick_demand(&prom, &dem));
  CHECK(prom == 3u && dem < 4u);

  // Contrast with set_tier() at ticks_ > 0: arms cooldown_until_[3] and blocks idx 3.
  const uint32_t e1 = 1;
  eh.observe(1, &e1, 1, &c5);  // idx 5 (Pool) now has heat 5.0
  eh.set_tier(3, ExpertTier::Vram);
  eh.set_tier(3, ExpertTier::Pool);

  CHECK(eh.pick(&prom, &dem));
  CHECK(prom == 5u && dem < 4u);

  eh.note_missing(0, &e3, 1);
  CHECK(!eh.pick_demand(&prom, &dem));

  std::printf("PASS: test_set_tier_no_cooldown\n");
}

void test_demand_skip_loan_and_scaled_guard_cooldown() {
  // 1. Default multi-class cooldown_steps=8 prevents immediate re-admission thrash.
  {
    ExpertHeat eh;
    HeatParams p;
    p.decay = 1.0f;
    p.hysteresis = 1.25f;
    p.min_gain = 1.5f;
    p.cooldown_steps = 8u;
    const uint32_t n_layer = 2u, n_expert = 4u;
    eh.init(n_layer, n_expert, p);

    eh.set_tier(0, ExpertTier::Vram);
    eh.set_tier(1, ExpertTier::Vram);
    eh.set_tier(2, ExpertTier::Pool);
    eh.set_tier(3, ExpertTier::Pool);
    eh.set_tier(4, ExpertTier::Vram);
    eh.set_tier(5, ExpertTier::Vram);
    eh.set_tier(6, ExpertTier::Pool);
    eh.set_tier(7, ExpertTier::Pool);

    const uint32_t e2 = 2u, c4 = 4u;
    eh.observe(0, &e2, 1, &c4);
    eh.note_missing(0, &e2, 1);
    uint32_t prom = 0, dem = 0;
    CHECK(eh.pick_demand(&prom, &dem));
    CHECK(prom == 2u && dem < 4u);
    eh.set_tier(prom, ExpertTier::Vram);
    eh.set_tier(dem, ExpertTier::Pool);

    const uint32_t orig_dem = dem;
    const uint32_t dem_e = orig_dem % n_expert;
    const uint32_t c10 = 10u;
    for (uint32_t t = 0; t < p.cooldown_steps * n_layer - 1u; ++t) {
      eh.observe(0, &dem_e, 1, &c10);
      eh.note_missing(0, &dem_e, 1);
      CHECK(!eh.pick_demand(&prom, &dem));
    }
    eh.observe(0, &dem_e, 1, &c10);
    eh.note_missing(0, &dem_e, 1);
    CHECK(eh.pick_demand(&prom, &dem));
    CHECK(prom == orig_dem && dem != orig_dem);
  }

  // 2. Byte-scaled min_gain (1.48x for largest class) and skipping non-missing/VRAM hits.
  {
    ExpertHeat eh;
    HeatParams p;
    p.decay = 1.0f;
    p.hysteresis = 1.25f;
    p.min_gain = 1.5f * 1.48f;  // 2.22f
    eh.init(/*n_layer=*/1u, /*n_expert=*/4u, p);

    eh.set_tier(0, ExpertTier::Vram);
    eh.set_tier(1, ExpertTier::Vram);  // e.g. VRAM/loan-resident
    eh.set_tier(2, ExpertTier::Pool);
    eh.set_tier(3, ExpertTier::Pool);

    const uint32_t es[] = {1u, 2u, 3u};
    const uint32_t cs[] = {10u, 2u, 3u};
    eh.observe(0, es, 3u, cs);

    // Even if VRAM-resident idx 1 is passed alongside pooled misses, pick_demand ignores it,
    // refuses idx 2 (heat 2.0 < scaled min_gain 2.22), and promotes idx 3 (heat 3.0 >= 2.22).
    eh.note_missing(0, es, 3u);
    uint32_t prom = 0, dem = 0;
    CHECK(eh.pick_demand(&prom, &dem));
    CHECK(prom == 3u && dem == 0u);
    CHECK(!eh.pick_demand(&prom, &dem));
  }

  std::printf("PASS: test_demand_skip_loan_and_scaled_guard_cooldown\n");
}

#ifdef AFF_WITH_RUST
struct RustHeatParams {
  float decay;
  float hysteresis;
  float min_gain;
  uint32_t warmup_ticks;
  uint32_t max_block_credit;
  uint32_t cooldown_steps;
};

extern "C" {
void* aff_rust_expert_heat_new();
void aff_rust_expert_heat_free(void* eh);
void aff_rust_expert_heat_init(void* eh, uint32_t n_layer, uint32_t n_expert,
                               const RustHeatParams* params);
bool aff_rust_expert_heat_ready(const void* eh);
void aff_rust_expert_heat_set_tier(void* eh, uint32_t idx, uint8_t tier);
uint8_t aff_rust_expert_heat_tier(const void* eh, uint32_t idx);
void aff_rust_expert_heat_set_busy(void* eh, uint32_t idx, bool busy);
void aff_rust_expert_heat_set_protected(void* eh, uint32_t idx, bool prot);
bool aff_rust_expert_heat_is_protected(const void* eh, uint32_t idx);
void aff_rust_expert_heat_observe(void* eh, uint32_t layer, const uint32_t* experts, uint32_t n,
                                  const uint32_t* counts);
uint64_t aff_rust_expert_heat_ticks(const void* eh);
float aff_rust_expert_heat_heat(const void* eh, uint32_t idx);
bool aff_rust_expert_heat_pick(const void* eh, uint32_t* promote, uint32_t* demote);
void aff_rust_expert_heat_clear_demand(void* eh);
void aff_rust_expert_heat_note_missing(void* eh, uint32_t layer, const uint32_t* experts,
                                       uint32_t n, bool append);
bool aff_rust_expert_heat_pick_demand(void* eh, uint32_t* promote, uint32_t* demote);
bool aff_rust_expert_heat_pick_hint(const void* eh, uint32_t idx, uint32_t* demote,
                                    const uint32_t* protect_list, uint32_t n_protect);
size_t aff_rust_expert_heat_resident_per_layer(const void* eh, uint32_t* out, size_t cap);
bool aff_rust_expert_heat_save_profile(const void* eh, const char* path);
bool aff_rust_is_v41_massive_expert(uint32_t n_layer, uint32_t n_expert, uint32_t idx);
size_t aff_rust_pretouch_thread_count(size_t cores, uint64_t n_pages);
void aff_rust_block_record(uint8_t site, uint64_t ns);
uint64_t aff_rust_drain_count();
void* aff_rust_route_trace_new();
void aff_rust_route_trace_free(void* rt);
bool aff_rust_route_trace_open(void* rt, const char* path, uint32_t nl, uint32_t ne, uint32_t k);
void aff_rust_route_trace_resident(void* rt, uint32_t layer, const uint32_t* experts, uint32_t n);
void aff_rust_route_trace_dispatch(void* rt, char tag, uint32_t layer, uint32_t nb_tok,
                                   const uint32_t* sel, uint32_t n_sel, const uint32_t* miss,
                                   uint32_t n_miss);
uint64_t aff_rust_route_trace_records(const void* rt);
bool aff_rust_route_trace_close(void* rt);
}

void test_rust_expert_heat_differential_parity() {
  const uint32_t n_layer = 3u, n_expert = 6u;
  HeatParams cp;
  cp.decay = 0.985f;
  cp.hysteresis = 1.25f;
  cp.min_gain = 1.5f;
  cp.warmup_ticks = 0u;
  cp.max_block_credit = 3u;
  cp.cooldown_steps = 4u;
  RustHeatParams rp{cp.decay, cp.hysteresis, cp.min_gain, cp.warmup_ticks,
                    cp.max_block_credit, cp.cooldown_steps};

  ExpertHeat cpp_eh;
  cpp_eh.init(n_layer, n_expert, cp);
  void* rust_eh = aff_rust_expert_heat_new();
  CHECK(rust_eh != nullptr);
  aff_rust_expert_heat_init(rust_eh, n_layer, n_expert, &rp);
  CHECK(aff_rust_expert_heat_ready(rust_eh));

  // Asymmetric initial residency: L0 has 4 VRAM, L1 has 2 VRAM, L2 has 3 VRAM.
  for (uint32_t l = 0; l < n_layer; ++l) {
    const uint32_t vram_n = (l == 0) ? 4u : (l == 1 ? 2u : 3u);
    for (uint32_t e = 0; e < n_expert; ++e) {
      const uint32_t idx = l * n_expert + e;
      const ExpertTier t = (e < vram_n) ? ExpertTier::Vram
                         : (e + 1u == n_expert ? ExpertTier::Ssd : ExpertTier::Pool);
      cpp_eh.set_tier(idx, t);
      aff_rust_expert_heat_set_tier(rust_eh, idx, static_cast<uint8_t>(t));
      CHECK(aff_rust_expert_heat_tier(rust_eh, idx) == static_cast<uint8_t>(cpp_eh.tier(idx)));
    }
  }
  cpp_eh.set_protected(0, true);
  aff_rust_expert_heat_set_protected(rust_eh, 0, true);
  CHECK(aff_rust_expert_heat_is_protected(rust_eh, 0));

  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
  };

  for (uint32_t step = 0; step < 64u; ++step) {
    const uint32_t l = step % n_layer;
    const uint32_t e_arr[3] = {next_u32() % n_expert, next_u32() % n_expert, next_u32() % n_expert};
    const uint32_t c_arr[3] = {1u + (next_u32() % 5u), 1u + (next_u32() % 5u), 1u + (next_u32() % 5u)};
    cpp_eh.observe(l, e_arr, 3u, c_arr);
    aff_rust_expert_heat_observe(rust_eh, l, e_arr, 3u, c_arr);
    CHECK(aff_rust_expert_heat_ticks(rust_eh) == cpp_eh.ticks());

    for (uint32_t i = 0; i < n_layer * n_expert; ++i) {
      CHECK(std::fabs(aff_rust_expert_heat_heat(rust_eh, i) - cpp_eh.heat(i)) < 1e-6f);
    }

    uint32_t cp_p = 0, cp_d = 0, rp_p = 0, rp_d = 0;
    const bool c_ok = cpp_eh.pick(&cp_p, &cp_d);
    const bool r_ok = aff_rust_expert_heat_pick(rust_eh, &rp_p, &rp_d);
    CHECK(c_ok == r_ok);
    if (c_ok) {
      CHECK(cp_p == rp_p && cp_d == rp_d);
      cpp_eh.set_tier(cp_p, ExpertTier::Vram);
      cpp_eh.set_tier(cp_d, ExpertTier::Pool);
      aff_rust_expert_heat_set_tier(rust_eh, rp_p, static_cast<uint8_t>(ExpertTier::Vram));
      aff_rust_expert_heat_set_tier(rust_eh, rp_d, static_cast<uint8_t>(ExpertTier::Pool));
    }

    cpp_eh.note_missing(l, e_arr, 3u, (step & 1u) != 0u);
    aff_rust_expert_heat_note_missing(rust_eh, l, e_arr, 3u, (step & 1u) != 0u);
    const bool cd_ok = cpp_eh.pick_demand(&cp_p, &cp_d);
    const bool rd_ok = aff_rust_expert_heat_pick_demand(rust_eh, &rp_p, &rp_d);
    CHECK(cd_ok == rd_ok);
    if (cd_ok) CHECK(cp_p == rp_p && cp_d == rp_d);

    const uint32_t hint_idx = l * n_expert + (e_arr[0] % n_expert);
    const uint32_t prot_list[2] = {1u, 2u};
    const bool ch_ok = cpp_eh.pick_hint(hint_idx, &cp_d, prot_list, 2u);
    const bool rh_ok = aff_rust_expert_heat_pick_hint(rust_eh, hint_idx, &rp_d, prot_list, 2u);
    CHECK(ch_ok == rh_ok);
    if (ch_ok) CHECK(cp_d == rp_d);
  }

  std::vector<uint32_t> c_rpl;
  cpp_eh.resident_per_layer(&c_rpl);
  uint32_t r_rpl[8] = {};
  CHECK(aff_rust_expert_heat_resident_per_layer(rust_eh, r_rpl, 8) == n_layer);
  for (uint32_t l = 0; l < n_layer; ++l) CHECK(r_rpl[l] == c_rpl[l]);

  // Verify save_heat_profile file format and Rust callbacks.
  const std::string ppath = "/tmp/aff_w4_heat_prof_" + std::to_string(::getpid()) + ".bin";
  CHECK(aff_rust_expert_heat_save_profile(rust_eh, ppath.c_str()));
  {
    std::FILE* f = std::fopen(ppath.c_str(), "rb");
    CHECK(f != nullptr);
    char magic[8] = {};
    uint32_t dims[2] = {};
    CHECK(std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "affprof1", 8) == 0);
    CHECK(std::fread(dims, sizeof(uint32_t), 2, f) == 2 && dims[0] == n_layer && dims[1] == n_expert);
    std::vector<float> loaded(n_layer * n_expert);
    CHECK(std::fread(loaded.data(), sizeof(float), loaded.size(), f) == loaded.size());
    std::fclose(f);
    for (size_t i = 0; i < loaded.size(); ++i) CHECK(loaded[i] == cpp_eh.heat((uint32_t)i));
  }
  std::remove(ppath.c_str());

  CHECK(aff_rust_is_v41_massive_expert(40u, 384u, 79u));
  CHECK(aff_rust_pretouch_thread_count(32u, 100u) == 16u);
  const uint64_t dc0 = aff_rust_drain_count();
  aff_rust_block_record(12u, 1000u);
  CHECK(aff_rust_drain_count() >= dc0 + 1u);

  const std::string rtpath = "/tmp/aff_w4_rt_" + std::to_string(::getpid()) + ".txt";
  void* rt = aff_rust_route_trace_new();
  CHECK(rt != nullptr);
  CHECK(aff_rust_route_trace_open(rt, rtpath.c_str(), 2u, 4u, 2u));
  const uint32_t res_e[2] = {0u, 1u};
  const uint32_t sel_e[2] = {0u, 2u};
  const uint32_t miss_e[1] = {2u};
  aff_rust_route_trace_resident(rt, 0u, res_e, 2u);
  aff_rust_route_trace_dispatch(rt, 'D', 0u, 1u, sel_e, 2u, miss_e, 1u);
  CHECK(aff_rust_route_trace_records(rt) == 1u);
  CHECK(aff_rust_route_trace_close(rt));
  aff_rust_route_trace_free(rt);
  std::remove(rtpath.c_str());

  aff_rust_expert_heat_free(rust_eh);
  std::printf("PASS: test_rust_expert_heat_differential_parity\n");
}
#endif

}  // namespace

int main() {
  test_basic_tie_break_and_guards();
  test_max_block_credit();
  test_cooldown_steps();
  test_expert_kernel_v2_parity();
  test_pin_numa0_behavior();
  test_demand_append_dedup_and_clear();
  test_set_tier_no_cooldown();
  test_demand_skip_loan_and_scaled_guard_cooldown();
#ifdef AFF_WITH_RUST
  test_rust_expert_heat_differential_parity();
#endif
  std::printf("PASS: all expert_heat tests passed.\n");
  return 0;
}
