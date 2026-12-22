#include "gpu/static_placement.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/batch_kernels.h"
#include "gpu/dense_gpu.h"
#include "gpu/vmem.h"
#include <array>

#include "gpu/digest.h"
#include "gpu/hip_common.h"
#include "gpu/moe_plan.h"
#include "gpu/trace.h"
#include "engine/instrument.h"
#include "engine/ops.h"
#include "engine/route_trace.h"
#include "quant/imatrix.h"

#include "ui/log.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <mutex>
#include <fstream>
#include <sched.h>
#include <unistd.h>

namespace aff {

namespace {
// V4.1 (40 layers x 384 experts) protected massive/outlier experts (from Lucebox
// share/deepseek41/massive_experts.json). Always admitted to primary VRAM at load and never
// demoted by the placement engine.
bool is_v41_massive_expert(uint32_t n_layer, uint32_t n_expert, uint32_t idx) {
  if (n_layer != 40u || n_expert != 384u) return false;
  static constexpr uint16_t kMassive[74][2] = {
    {0, 79}, {1, 382}, {2, 222}, {8, 237}, {10, 102}, {14, 199}, {15, 355}, {16, 3},
    {17, 311}, {18, 350}, {19, 370}, {20, 180}, {21, 320}, {22, 121}, {23, 268}, {24, 339},
    {25, 244}, {26, 157}, {26, 170}, {27, 223}, {28, 7}, {29, 243}, {30, 50}, {31, 280},
    {31, 370}, {33, 332}, {34, 344}, {35, 316}, {35, 364}, {36, 7}, {36, 53}, {36, 335},
    {36, 370}, {37, 123}, {37, 127}, {37, 224}, {37, 288}, {37, 290}, {38, 67}, {38, 100},
    {38, 121}, {38, 173}, {38, 222}, {38, 239}, {38, 250}, {38, 383}, {39, 4}, {39, 7},
    {39, 12}, {39, 13}, {39, 33}, {39, 62}, {39, 82}, {39, 83}, {39, 87}, {39, 92},
    {39, 103}, {39, 105}, {39, 118}, {39, 119}, {39, 139}, {39, 178}, {39, 180}, {39, 182},
    {39, 188}, {39, 190}, {39, 229}, {39, 269}, {39, 307}, {39, 312}, {39, 318}, {39, 331},
    {39, 350}, {39, 351}
  };
  static constexpr uint16_t kMassiveTail[5][2] = {
    {39, 356}, {39, 359}, {39, 366}, {39, 375}, {39, 378}
  };
  const uint32_t l = idx / 384u, e = idx % 384u;
  if (l == 39u && e == 382u) return true;
  for (const auto& p : kMassive) if (p[0] == l && p[1] == e) return true;
  for (const auto& p : kMassiveTail) if (p[0] == l && p[1] == e) return true;
  return false;
}

inline bool env_default_on(const char* name) {
  const char* s = std::getenv(name);
  return !s || !*s || std::strcmp(s, "0") != 0;
}
inline bool env_default_off(const char* name) {
  const char* s = std::getenv(name);
  return s && *s && std::strcmp(s, "0") != 0 && std::strcmp(s, "false") != 0 &&
         std::strcmp(s, "FALSE") != 0;
}
inline bool batch_arena_alias_enabled() {
  return AFF_CACHED_ENV_BOOL(batch_arena_alias, env_default_on("AFF_BATCH_ARENA_ALIAS"));
}
inline bool moe_cross_alias_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_cross_alias, env_default_on("AFF_MOE_CROSS_ALIAS"));
}
inline bool skip_bounce_pin_enabled() {
  return AFF_CACHED_ENV_BOOL(skip_bounce_pin, env_default_on("AFF_SKIP_BOUNCE_PIN"));
}
inline bool mover_ev_wait_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_mover_ev_wait, [] {
    const char* s = std::getenv("AFF_MOVER_EV_WAIT");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}
inline bool moe_bucket_caps_enabled() {
  return AFF_CACHED_ENV_BOOL(moe_bucket_caps, env_default_on("AFF_MOE_BUCKET_CAPS"));
}
inline bool hybrid_tile128_enabled() {
  return AFF_CACHED_ENV_BOOL(hybrid_tile128, env_default_on("AFF_HYBRID_TILE128"));
}
inline bool res_tile128_enabled() {
  return AFF_CACHED_ENV_BOOL(res_tile128, env_default_on("AFF_RES_TILE128"));
}
inline bool prefill_hyb_split_enabled() {
  return AFF_CACHED_ENV_BOOL(prefill_hyb_split, env_default_on("AFF_PREFILL_HYB_SPLIT"));
}
inline bool sp_dspark_hip_graph_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_dspark_hip_graph, [] {
    const char* s = std::getenv("AFF_DSPARK_HIP_GRAPH");
    const char* v2 = std::getenv("AFF_DSPARK_HIP_GRAPH_V2");
    const bool v1_on = s && *s && !(s[0] == '0' && s[1] == '\0');
    const bool v2_on = !v2 || !*v2 || !(v2[0] == '0' && v2[1] == '\0');
    return v1_on || v2_on;
  }());
}
inline void sp_stage_kick(hipEvent_t ev) {
  if (!ev || !aff::aff_stage_kick_enabled()) return;
  if (hipEventQuery(ev) != hipSuccess) (void)hipGetLastError();
}
inline bool sp_prefill_freeze_plc_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_prefill_freeze_plc, env_default_on("AFF_PREFILL_FREEZE_PLC"));
}
inline bool sp_pref_miss_gate_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_pref_miss_gate, env_default_off("AFF_PREF_MISS_GATE"));
}
inline bool sp_plc_suffix_guard_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_plc_suffix_guard, env_default_off("AFF_PLC_SUFFIX_GUARD"));
}
inline bool sp_moe_single_join_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_moe_single_join, [] {
    const char* s = std::getenv("AFF_MOE_SINGLE_JOIN");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}
inline bool sp_pref_by_split_phase_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_pref_by_split_phase, [] {
    const char* s = std::getenv("AFF_PREF_BY_SPLIT_PHASE");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}
inline bool sp_pref_by_split_unified_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_pref_by_split_unified, env_default_on("AFF_BY_SPLIT_UNIFIED"));
}
inline uint32_t sp_pref_by_split_min_tok() {
  return AFF_CACHED_ENV_U32(sp_pref_by_split_min_tok, []() -> uint32_t {
    const char* s = std::getenv("AFF_BY_SPLIT_MIN_TOK");
    if (!s || !*s) return 2048u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 0u : (uint32_t)v;
  }());
}
inline bool sp_moe_unified_stream_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_moe_unified_stream, env_default_on("AFF_MOE_UNIFIED_STREAM"));
}
inline bool sp_moe_interleave_ranks_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_moe_interleave_ranks, env_default_on("AFF_MOE_INTERLEAVE_RANKS"));
}
inline uint32_t sp_res_tile128_min() {
  return AFF_CACHED_ENV_U32(sp_res_tile128_min, []() -> uint32_t {
    const char* s = std::getenv("AFF_RES_TILE128_MIN");
    if (!s || !*s) return 512u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 512u : (uint32_t)v;
  }());
}
inline bool sp_lead_gate_nonblock_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_lead_gate_nonblock, env_default_off("AFF_LEAD_GATE_NONBLOCK"));
}
inline bool sp_loan_attn_window_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_loan_attn_window, env_default_on("AFF_LOAN_ATTN_WINDOW"));
}
inline bool sp_loan_attn_post_p2_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_loan_attn_post_p2, env_default_on("AFF_LOAN_ATTN_POST_P2"));
}
inline bool sp_skip_draft_moe_evt_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_skip_draft_moe_evt, env_default_on("AFF_SKIP_DRAFT_MOE_EVT"));
}
inline bool sp_prefill_copy_after_res_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_prefill_copy_after_res, env_default_off("AFF_PREFILL_COPY_AFTER_RES"));
}
// 0 = off, 1 = all batches, 2 = decode/verify only (nb_tok <= 16, default).
inline uint32_t sp_router_pre_shexp_mode() {
  return AFF_CACHED_ENV_U32(sp_router_pre_shexp_mode, []() -> uint32_t {
    const char* s = std::getenv("AFF_ROUTER_PRE_SHEXP");
    if (!s || !*s) return 2u;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 ||
        std::strcmp(s, "FALSE") == 0) return 0u;
    if (std::strcmp(s, "1") == 0) return 1u;
    return 2u;
  }());
}
inline bool sp_prefill_sdma_ring_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_prefill_sdma_ring, env_default_off("AFF_PREFILL_SDMA_RING"));
}
inline uint32_t sp_prefill_sdma_ring_min_tok() {
  return AFF_CACHED_ENV_U32(sp_prefill_sdma_ring_min_tok, []() -> uint32_t {
    const char* s = std::getenv("AFF_PREFILL_SDMA_RING_MIN_TOK");
    if (!s || !*s) return 1024u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 1024u : (uint32_t)v;
  }());
}
inline bool sp_bonus_ep_full_enabled() {
  return env_default_off("AFF_BONUS_EP_FULL");
}
// 0 = off (default), 1 = Down-only SDMA + single-stream resident-first (opt-in),
// 2 = pure single-stream resident-first (0 borrowed loan slots, 0 feeder threads; opt-in).
inline uint32_t sp_decode_sdma_prestage_mode() {
  return AFF_CACHED_ENV_U32(sp_decode_sdma_prestage_mode, []() -> uint32_t {
    const char* s = std::getenv("AFF_DECODE_SDMA_PRESTAGE");
    if (!s || !*s) return 0u;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0)
      return 0u;
    if (std::strcmp(s, "2") == 0) return 2u;
    return 1u;
  }());
}
inline bool sp_decode_sdma_prestage_enabled() {
  return sp_decode_sdma_prestage_mode() > 0u;
}
inline bool sp_fast_startup_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_fast_startup, env_default_on("AFF_FAST_STARTUP"));
}

void pin_feeder_numa0() {
  std::ifstream f("/sys/devices/system/node/node0/cpulist");
  std::string line;
  if (!f || !std::getline(f, line) || line.empty()) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  bool any = false;
  size_t pos = 0;
  while (pos < line.size()) {
    size_t comma = line.find(',', pos);
    if (comma == std::string::npos) comma = line.size();
    const std::string tok = line.substr(pos, comma - pos);
    const size_t dash = tok.find('-');
    if (dash != std::string::npos) {
      const int lo = std::atoi(tok.substr(0, dash).c_str());
      const int hi = std::atoi(tok.substr(dash + 1).c_str());
      for (int c = lo; c <= hi && c < CPU_SETSIZE; ++c) {
        if (c >= 0) { CPU_SET(c, &set); any = true; }
      }
    } else if (!tok.empty()) {
      const int c = std::atoi(tok.c_str());
      if (c >= 0 && c < CPU_SETSIZE) { CPU_SET(c, &set); any = true; }
    }
    pos = comma + 1;
  }
  if (any) (void)sched_setaffinity(0, sizeof(set), &set);
}
inline uint32_t sp_loan_burst_admit() {
  return AFF_CACHED_ENV_U32(sp_loan_burst_admit, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_BURST_ADMIT");
    if (!s || !*s) return 1u;
    const long v = std::strtol(s, nullptr, 10);
    if (v <= 0) return 1u;
    return (uint32_t)std::min<long>(v, 8l);
  }());
}
inline uint32_t sp_loan_refill_stride() {
  return AFF_CACHED_ENV_U32(sp_loan_refill_stride, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_REFILL_STRIDE");
    if (!s || !*s) return 8u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 1u : (uint32_t)v;
  }());
}
inline bool sp_loan_yield_primary_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_loan_yield_primary, env_default_on("AFF_LOAN_YIELD_PRIMARY"));
}
inline bool sp_loan_cold_burst_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_loan_cold_burst, env_default_on("AFF_LOAN_COLD_BURST"));
}
inline uint32_t sp_loan_cold_stride() {
  return AFF_CACHED_ENV_U32(sp_loan_cold_stride, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_COLD_STRIDE");
    if (!s || !*s) return 2u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 1u : (uint32_t)v;
  }());
}
inline uint32_t sp_loan_cold_burst_admit() {
  return AFF_CACHED_ENV_U32(sp_loan_cold_burst_admit, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_COLD_BURST_ADMIT");
    if (!s || !*s) return 4u;
    const long v = std::strtol(s, nullptr, 10);
    if (v <= 0) return 1u;
    return (uint32_t)std::min<long>(v, 16l);
  }());
}
inline uint32_t sp_loan_cold_max_mib_per_pass() {
  return AFF_CACHED_ENV_U32(sp_loan_cold_max_mib_per_pass, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_COLD_MAX_MIB_PER_PASS");
    if (!s || !*s) return 128u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 0u : (uint32_t)v;
  }());
}
inline float sp_loan_evict_hysteresis() {
  const uint32_t bits = AFF_CACHED_ENV_U32(sp_loan_evict_hysteresis, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_EVICT_HYSTERESIS");
    float val = 1.35f;
    if (s && *s) {
      if (std::strcmp(s, "heat") == 0 || std::strcmp(s, "HEAT") == 0) {
        val = 0.0f;
      } else {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end != s && std::isfinite(v)) {
          val = (v <= 0.0f) ? 0.0f : v;
        }
      }
    }
    uint32_t u = 0u;
    static_assert(sizeof(float) == sizeof(uint32_t), "float size");
    std::memcpy(&u, &val, sizeof(u));
    return u;
  }());
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}
inline float sp_loan_evict_min_gain() {
  const uint32_t bits = AFF_CACHED_ENV_U32(sp_loan_evict_min_gain, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_EVICT_MIN_GAIN");
    float val = 1.5f;
    if (s && *s) {
      if (std::strcmp(s, "heat") == 0 || std::strcmp(s, "HEAT") == 0) {
        val = -1.0f;
      } else {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end != s && std::isfinite(v)) {
          val = (v < 0.0f) ? -1.0f : v;
        }
      }
    }
    uint32_t u = 0u;
    static_assert(sizeof(float) == sizeof(uint32_t), "float size");
    std::memcpy(&u, &val, sizeof(u));
    return u;
  }());
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}
inline uint32_t sp_loan_evict_stride() {
  return AFF_CACHED_ENV_U32(sp_loan_evict_stride, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_EVICT_STRIDE");
    if (!s || !*s) return 16u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 1u : (uint32_t)v;
  }());
}
inline uint32_t sp_loan_evict_batch() {
  return AFF_CACHED_ENV_U32(sp_loan_evict_batch, []() -> uint32_t {
    const char* s = std::getenv("AFF_LOAN_EVICT_BATCH");
    if (!s || !*s) return 2u;
    const long v = std::strtol(s, nullptr, 10);
    if (v <= 0) return 1u;
    return (uint32_t)std::min<long>(v, 4l);
  }());
}
inline bool sp_loan_per_class_cand_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_loan_per_class_cand, env_default_on("AFF_LOAN_PER_CLASS_CAND"));
}
inline bool sp_loan_pair_symmetric_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_loan_pair_symmetric, env_default_on("AFF_LOAN_PAIR_SYMMETRIC"));
}
inline bool sp_act_ring_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_act_ring_v2, env_default_on("AFF_ACT_RING_V2"));
}
inline bool sp_reuse_norm_q8_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_reuse_norm_q8, env_default_on("AFF_REUSE_NORM_Q8"));
}
inline bool sp_hadamard_rot_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_hadamard_rot, [] {
    const char* s = std::getenv("AFF_HADAMARD_ROT");
    return s && *s && *s != '0';
  }());
}
inline bool sp_moe_fuse_gu_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_moe_fuse_gu, env_default_on("AFF_MOE_FUSE_GU_LAUNCH"));
}
inline bool sp_pref_by_stage_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_pref_by_stage, env_default_on("AFF_PREF_BY_STAGE"));
}
inline uint32_t sp_pref_by_min_tok() {
  return AFF_CACHED_ENV_U32(sp_pref_by_min_tok, []() -> uint32_t {
    const char* s = std::getenv("AFF_PREF_BY_MIN_TOK");
    if (!s || !*s) return 129u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 0u : (uint32_t)v;
  }());
}
} // namespace

bool bonus_d2d_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_bonus_d2d, [] {
    const char* s = std::getenv("AFF_BONUS_D2D");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

inline bool sp_vram_loan_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_vram_loan, env_default_on("AFF_VRAM_LOAN"));
}

inline bool sp_mover_skip_loaned_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_mover_skip_loaned, env_default_on("AFF_MOVER_SKIP_LOANED"));
}

inline bool sp_loan_multi_class_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_loan_multi_class, env_default_on("AFF_LOAN_MULTI_CLASS"));
}

inline bool sp_plc_class_gain_scale_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_plc_class_gain_scale, [] {
    const char* s = std::getenv("AFF_PLC_CLASS_GAIN_SCALE");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

inline uint32_t sp_plc_cooldown_steps() {
  return AFF_CACHED_ENV_U32(sp_plc_cooldown_steps, []() -> uint32_t {
    const char* s = std::getenv("AFF_PLC_COOLDOWN_STEPS");
    if (!s || !*s) return 4u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 0u : (uint32_t)v;
  }());
}

inline uint32_t sp_plc_multiclass_tick_cap() {
  return AFF_CACHED_ENV_U32(sp_plc_multiclass_tick_cap, []() -> uint32_t {
    const char* s = std::getenv("AFF_PLC_MULTICLASS_TICK_CAP");
    if (!s || !*s) return 0u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 0u : (uint32_t)v;
  }());
}

static inline bool sp_prefill_stager_enabled() {
  return AFF_CACHED_ENV_BOOL(sp_prefill_stager, [] {
    const char* s = std::getenv("AFF_PREFILL_STAGER");
    return s && *s && std::strcmp(s, "0") != 0;
  }());
}

static inline uint32_t sp_prefill_stage_slots() {
  return AFF_CACHED_ENV_U32(sp_prefill_stage_slots, []() -> uint32_t {
    const char* s = std::getenv("AFF_PREFILL_STAGE_SLOTS");
    if (!s || !*s) return 32u;
    const long v = std::strtol(s, nullptr, 10);
    if (v <= 0) return 0u;
    return (uint32_t)std::min<long>(v, 256l);
  }());
}

static inline bool sp_capturing(hipStream_t st) {
  if (aff::trace::g_capturing) return true;
  if (!st) return false;
  if (aff::env_cache_frozen() && !sp_dspark_hip_graph_enabled()) return false;
  hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
  return hipStreamIsCapturing(st, &cs) == hipSuccess && cs == hipStreamCaptureStatusActive;
}

struct StaticPlacement::Impl {
  // One big slab per card rather than 7000 small allocations: the expert stride is uniform, so a
  // slot index is arithmetic, and hipMalloc is slow enough that per-expert calls dominate load.
  std::vector<uint8_t*> slab;
  std::vector<VirtualSpan> slab_span;
  std::vector<uint8_t*> bonus_slab;  // optional asymmetric extra resident shards per card
  std::vector<VirtualSpan> bonus_span;
  std::vector<uint64_t> bonus_slots; // per card: total slot capacity of bonus_slab[dv]
  std::vector<std::vector<uint64_t>> bonus_cls_slots; // [card][cls]
  std::vector<std::vector<std::vector<uint32_t>>> bonus_owner; // [card][cls][bslot] -> global idx or UINT32_MAX
  std::vector<std::vector<std::vector<uint8_t>>>  bonus_busy;  // [card][cls][bslot] -> 1 while in Move/Retire
  std::vector<std::vector<std::vector<uint64_t>>> free_bonus;  // [card][cls] -> quarantined free bslot indices
  mutable std::mutex bonus_mu;                    // guards bonus_off_, bonus_owner, free_bonus
  struct BonusRetire {
    bool active = false;
    bool pending_record = false;
    size_t dv = 0;
    uint32_t cls = 0;
    uint64_t bslot = 0;
    hipEvent_t ev = nullptr;
  };
  std::vector<BonusRetire> bonus_retires;
  std::vector<float>   bonus_evict_heat; // [dv * n_cls + cls]
  std::vector<uint8_t> bonus_evict_want; // [dv * n_cls + cls]
  std::vector<float*>   d_cb;        // codebook, per card
  // ---- the hybrid stream ------------------------------------------------------------------------
  //
  // One per card, and it exists so that the experts this card does NOT hold can be read over PCIe
  // at the same time as the ones it does are read out of VRAM. Two different pieces of hardware; a
  // single stream would serialise them and there would be no hybrid tier worth the name.
  //
  // Created when the pool is registered, because that is the moment the tier becomes possible, and
  // never used when a layer misses nothing — a stream that carries no work still costs two event
  // records and two waits.
  std::vector<hipStream_t> hyb;
  // ---- THE FOUR CROSS-STREAM EVENTS, AS RINGS ---------------------------------------------------
  //
  // One event per card was correct only while the router's drain bounded the host to a layer ahead.
  // With the drain gone the host queues dozens of layers, and an event is a single signal: layer
  // L+1's record resets it, and a wait from layer L that has not been serviced yet is satisfied by
  // whichever record happens to have set it. The compute stream then reads the hybrid stream's gate
  // and up before they have landed — fluent output, and a different `ids-md5` every run.
  //
  // kEvSlots > the 43 layers of a block, so a slot cannot be reused inside one.
  static constexpr uint32_t kEvSlots = 64;
  std::vector<std::array<hipEvent_t, kEvSlots>> ev_q, ev_gu, ev_sw, ev_dn;
  std::vector<uint64_t> ev_seq;
  uint64_t stride = 0;               // == the container's expert stride; experts are verbatim

  // ---- the mover: everything the placement engine needs that has a HIP type in it ---------------
  //
  // One stream a card, so a promotion's H2D and a demotion's D2H run on the copy engine beside the
  // compute stream rather than in front of it. SDMA copies barely inflate a resident GEMM running
  // next to them, where zero-copy tiles inflate it several times over — the copy engine is the cheap
  // way to move bytes here, and it is the one the hybrid tier does not use.
  std::vector<hipStream_t> mv;
  // Recorded on each card's COMPUTE stream at the top of a tick that is about to issue, and waited
  // on by every transfer that tick. This is the whole of §3.3's answer: a slot the mover writes was
  // last read by a kernel launched before this record, so ordering behind it is ordering behind
  // every reader. It is recorded lazily — a tick that moves nothing pays nothing.
  std::vector<hipEvent_t> ev_layer;
  std::array<hipEvent_t, kMaxGpuDevices> last_ev_dn{}; // per-card ev_dn recorded in current dispatch (non-owning)
  // The lead gate's event ring, `kLeadRing` blocks deep, R events a block.
  std::vector<hipEvent_t> lead_ev;
  uint64_t lead_blk = 0;
  uint64_t gate_tick = UINT64_MAX;   // the tick `ev_layer` was last recorded for

  // A transfer in flight and its afterlife. The same event set is used twice, in sequence: once for
  // the copy, and once — re-recorded on the compute stream at publish time — as the quarantine
  // barrier that says no kernel can still be reading the slot being freed.
  struct Move {
    // `Published` is a within-tick state and never survives `engine_retire`: the edit has gone into
    // this tick's patch, and the move is waiting for the patch to reach the stream so its quarantine
    // event can be recorded downstream of it.
    enum class State : uint8_t { Free, Copying, Published, Quarantine };
    State state = State::Free;
    bool promote = false;
    bool zero_d2h = false;
    uint32_t idx = 0;                       // layer * n_expert + expert
    uint32_t cls = 0;                       // size class index
    uint64_t slab_slot = 0;                 // promote: written. demote: read, then freed.
    int64_t  pool_slot = -1;                // promote: read, then freed. demote: written.
    int64_t  bonus_src[8] = {-1, -1, -1, -1, -1, -1, -1, -1}; // promote: bslot read via D2D
    int64_t  bonus_dst[8] = {-1, -1, -1, -1, -1, -1, -1, -1}; // demote: bslot written via D2D
    bool     copy_issued[8] = {};           // per-card copy issued on mv[dv] in Copying state
    hipEvent_t ev[8] = {};
  };
  std::vector<Move> moves;
  // Slots that hold nothing. `free_slab_cls[c]` starts with class c's shadow slots; `free_pool`
  // starts EMPTY, because at load the pool holds the complement of VRAM.
  std::vector<std::vector<uint64_t>> free_slab_cls;
  std::vector<int64_t>  free_pool;
  // Mirrored mover busy/cooldown/demand state for same-class selection when n_cls_ > 1.
  std::vector<uint8_t>  mv_busy;
  std::vector<uint64_t> mv_cooldown_until;
  std::vector<uint32_t> mv_demand;
  std::vector<uint8_t>  mv_demand_seen;

  // ---- the SSD tier's staging ring --------------------------------------------------------------
  //
  // An expert with neither a slab offset nor a pool slot has its bytes only on disk. A dispatch that
  // selects one claims a slot here, reads the container into it and runs the pool's own transform,
  // and from that point the tile is indistinguishable from a pooled expert's — same registered
  // memory, same zero-copy stream, no kernel change.
  //
  // The slot has to outlive the kernel that reads it, which is why each carries a per-card event
  // recorded after that layer's launches. A slot is reusable once every card's event has fired, so
  // the ring self-paces: with enough slots nothing waits, and with too few the claim blocks rather
  // than handing out memory a running GEMM is still streaming.
  //
  // A correctness path, not a fast one: a staged expert costs a pread plus the transform before its
  // layer can launch, an order of magnitude more than bytes already in RAM. Every one is reported so
  // that landing here reads as a misconfigured budget.
  //
  // TRANSPORT, NOT PLACEMENT. Retaining bindings and evicting by LRU was tried here and the reuse is
  // real and large — but it is a second placement
  // policy with its own eviction order running beside the engine's heat plane, and two policies
  // over one set of tiers is how they disagree. That finding belongs in the engine: an SSD expert
  // the heat plane sees selected repeatedly should be PROMOTED into the pool, once.
  //
  //   idx      the expert this slot holds for the dispatch being built
  //   claimed  a tile points here and its launches are not yet issued; never reuse
  //   armed    launches issued; free once every card's event has fired
  struct StageSlot {
    uint64_t idx = UINT64_MAX;
    bool claimed = false;
    bool armed = false;
    hipEvent_t ev[8] = {};
  };
  std::vector<StageSlot> stage;
  std::vector<uint32_t> stage_claimed;        // slots claimed by the dispatch being built
  std::vector<uint8_t> stage_raw;             // container bytes, reused across fetches

  // Per-card count of pooled / EP-full / skip-peer experts in each layer (`dev * n_layer + layer`).
  std::vector<uint32_t> pooled_layer_cnt;
  std::vector<uint8_t> pooled_mark;
  std::vector<uint32_t> ep_full_layer_cnt;
  std::vector<uint8_t> ep_full_mark;
  std::vector<uint32_t> skip_peer_layer_cnt;
  std::vector<uint8_t> skip_peer_mark;
  std::vector<uint8_t> ssd_mark;

  // Non-blocking async pinned readback state for periodic MoePlanStatus verification.
  MoePlanStatus* plan_h_st[8] = {};
  hipEvent_t plan_ev[8] = {};
  bool plan_inflight[8] = {};
  uint32_t plan_expect_total[8] = {};
  uint32_t plan_expect_min[8] = {};
  uint32_t plan_expect_max[8] = {};
  bool plan_any_inflight = false;
  std::vector<void*> pool_reg_chunks;

  // A2: MoE completion event for shifting background loan/mover SDMA into next Attention window.
  std::vector<hipEvent_t> ev_moe_done;
  std::vector<hipEvent_t> ev_hot_sync;
  std::array<uint8_t, kMaxGpuDevices> ev_moe_done_valid{};
  std::mutex mv_mu[8];

  // A1 v2: Zero-sync double-buffered hardware SDMA batch ring in D.b_y (`nb_tok >= 1024`).
  static constexpr uint32_t kSdmaEvRing = 32u;
  MoePoolPlanOut* sdma_d_pool_plan[8] = {};
  ExpertTile*     sdma_d_tiles[8][2] = {};
  size_t          sdma_d_tiles_cap[8] = {};
  hipEvent_t      sdma_ev_by_ready[8] = {};
  hipEvent_t      sdma_ev_copy[8][kSdmaEvRing] = {};
  hipEvent_t      sdma_ev_comp[8][kSdmaEvRing] = {};
  uint32_t        sdma_ev_seq[8] = {};
  uint64_t        sdma_ring_layers = 0;
  uint64_t        sdma_ring_bytes = 0;

  // A4: Decode SDMA prestage ring (borrowed from vram_loan tail) + per-card NUMA-0 feeder threads.
  struct DecPrestageDev {
    std::vector<uint8_t*> slot_ptrs;
    uint64_t slot_bytes = 0;
    uint32_t n_slots = 0;
    uint32_t next_slot = 0;
    uint32_t slot_use_seq[kDecPrestageRingCap] = {};
    uint32_t* h_tags = nullptr;
    uint32_t* d_tags = nullptr;
    uint8_t** d_ptrs = nullptr;
    uint32_t* h_done_seq = nullptr;
    uint32_t* d_done_seq = nullptr;
    uint32_t* d_hits = nullptr;
    uint16_t* d_tile_exp = nullptr;
    DecPrestageMailbox* h_mail = nullptr;
    DecPrestageMailbox* d_mail = nullptr;
    uint64_t* d_mail_head = nullptr;
    uint64_t mail_tail = 0;
    uint32_t next_seq = 0;
    hipEvent_t ev_copy[kDecPrestageRingCap] = {};
    uint32_t pending_tag[kDecPrestageRingCap] = {};
    bool pending_ev[kDecPrestageRingCap] = {};
    bool write_val_ok = true;
    std::atomic<bool> used_since_pause{false};
  };
  DecPrestageDev dec_ps[8];
  std::atomic<bool> dec_ps_stop{false};
  std::atomic<bool> dec_ps_pause_req{false};
  std::atomic<bool> dec_ps_paused[8] = {};
  std::atomic<bool> dec_ps_active{false};
  std::thread dec_ps_threads[8];
  bool dec_ps_reported = false;

  // W4: Decode-only VRAM loan slots carved in idle DenseGpu prefill tails.
  struct LoanSlot {
    uint8_t* ptr = nullptr;
    uint64_t bytes = 0;
    uint32_t cls = 0;
    uint32_t owner = UINT32_MAX;
    bool copying = false;
    bool published = false;
    bool use_pending = false;
    bool pending_use_record = false;
    hipEvent_t ev_copy = nullptr;
    hipEvent_t ev_use = nullptr;
  };
  std::vector<std::vector<LoanSlot>> loan_slots;
  std::vector<hipStream_t> compute_streams;
  std::vector<hipEvent_t> loan_prefill_barrier;
  std::vector<uint8_t> loan_need_barrier;
  uint64_t loan_calls = 0;
  std::vector<std::vector<uint32_t>> loan_cand_cls_t1[kMaxGpuDevices];
  std::vector<std::vector<uint32_t>> loan_cand_cls_t2[kMaxGpuDevices];
  uint64_t loan_cand_tick[kMaxGpuDevices] = {};
  uint64_t loan_cold_win_start[kMaxGpuDevices] = {};
  uint64_t loan_cold_win_bytes[kMaxGpuDevices] = {};

  // W4: Bounded prefill SDMA staging slots overlapped across layers via mv[dv].
  struct PStageSlot {
    uint8_t* ptr = nullptr;
    uint32_t owner_idx = UINT32_MAX;
    int32_t  pool_slot = -1;
    bool staged = false;
    bool published = false;
    bool mv_pending = false;
    bool use_pending = false;
    hipEvent_t ev_mv = nullptr;
    hipEvent_t ev_use = nullptr;
  };
  std::vector<std::vector<PStageSlot>> pstage_slots;
  std::vector<uint64_t> pstage_addr; // [dv * n_total + idx] -> ptr when published in plc_[dv]
  std::vector<uint32_t> pstage_used_idx[kMaxGpuDevices];
};

static void unregister_host_chunks(std::vector<void*>& chunks) {
  for (void* c : chunks) {
    if (c && hipHostUnregister(c) != hipSuccess) (void)hipGetLastError();
  }
  chunks.clear();
}

void StaticPlacement::free_batch_arenas() {
  HipDeviceGuard dev_guard;
  for (size_t i = 0; i < devs_.size() && i < 8; ++i) {
    (void)aff_set_device_force(devs_[i]);
    // Interior/external pointers aliased into dense/bydn arenas must NEVER be passed to hipFree().
    if (!barena_aliased_[i]) {
      for (void* p : {bg_[i], bu_[i], bq8_[i], bqs_[i]})
        if (p) (void)hipFree(p);
    }
    if (!ba8_ext_[i]) {
      for (void* p : {ba8_[i], bas_[i]})
        if (p) (void)hipFree(p);
    }
    if (!bydn_ext_[i] && bydn_[i]) (void)hipFree(bydn_[i]);
    if (bpack_[i]) (void)hipFree(bpack_[i]);
    bg_[i] = bu_[i] = bq8_[i] = bqs_[i] = nullptr;
    ba8_[i] = bas_[i] = bydn_[i] = bpack_[i] = nullptr;
    btok_[i] = bwt_[i] = bord_[i] = brun_[i] = btiles_[i] = nullptr;
    barena_aliased_[i] = false;
    barena_narrow_[i] = false;
    bydn_ext_[i] = false;
    ba8_ext_[i] = false;
    barena_bytes_[i] = 0;
    bpack_n_[i] = 0;
    bcap_slot_[i] = bcap_tile_[i] = bcap_nb_[i] = bcap_tok_[i] = 0;
    bcap_prefill_slot_[i] = bcap_prefill_nb_[i] = 0;
    if (bpin_[i]) {
      (void)hipHostFree(bpin_[i]);
      bpin_[i] = nullptr;
    }
    bpin_stride_[i] = 0;
    bpin_next_[i] = 0;
    for (uint32_t s = 0; s < kPinSlots; ++s) {
      if (bpin_ev_[i][s]) {
        (void)hipEventDestroy((hipEvent_t)bpin_ev_[i][s]);
        bpin_ev_[i][s] = nullptr;
      }
    }
  }
}

StaticPlacement::~StaticPlacement() {
  if (engine_on_ && !reported_ &&
      (estats_.loan_promotes || estats_.loan_evicts || estats_.loan_reclaims ||
       estats_.loan_bytes)) {
    const double gib = 1.0 / 1073741824.0;
    aff::ui::err("  vram loan: %llu promotes, %llu evicts, %llu reclaims (%.2f GiB H2D)\n",
                 (unsigned long long)estats_.loan_promotes,
                 (unsigned long long)estats_.loan_evicts,
                 (unsigned long long)estats_.loan_reclaims,
                 (double)estats_.loan_bytes * gib);
    reported_ = true;
  }
  stop_dec_prestage_feeder();
  if (impl_ && !impl_->dec_ps_reported) {
    uint32_t per_card_hits[8] = {};
    uint32_t dec_slots = 0u;
    const size_t n_dev = std::min<size_t>(devs_.size(), 8u);
    HipDeviceGuard dev_guard;
    for (size_t dv = 0; dv < n_dev; ++dv) {
      dec_slots += impl_->dec_ps[dv].n_slots;
      if (impl_->dec_ps[dv].d_hits && aff_set_device_force(devs_[dv]) == hipSuccess) {
        uint32_t h = 0u;
        if (hipMemcpy(&h, impl_->dec_ps[dv].d_hits, sizeof(h), hipMemcpyDeviceToHost) == hipSuccess) {
          per_card_hits[dv] = h;
        }
      }
    }
    if (dec_slots > 0u) {
      impl_->dec_ps_reported = true;
      if (n_dev >= 2u) {
        aff::ui::err("decode sdma prestage: card 0 %u hits, card 1 %u hits (across %u borrowed slots)\n",
                     per_card_hits[0], per_card_hits[1], dec_slots);
      } else if (n_dev == 1u) {
        aff::ui::err("decode sdma prestage: card 0 %u hits (across %u borrowed slots)\n",
                     per_card_hits[0], dec_slots);
      }
    }
  }
  free_dec_prestage();
  free_sdma_ring();
  drain_prefill_stager();
  free_prefill_stager();
  if (impl_) {
    for (size_t dv = 0; dv < impl_->ev_moe_done.size(); ++dv) {
      if (dv < devs_.size()) (void)aff_set_device_force(devs_[dv]);
      if (impl_->ev_moe_done[dv]) (void)hipEventDestroy(impl_->ev_moe_done[dv]);
    }
    impl_->ev_moe_done.clear();
    for (size_t dv = 0; dv < impl_->ev_hot_sync.size(); ++dv) {
      if (dv < devs_.size()) (void)aff_set_device_force(devs_[dv]);
      if (impl_->ev_hot_sync[dv]) (void)hipEventDestroy(impl_->ev_hot_sync[dv]);
    }
    impl_->ev_hot_sync.clear();
    for (size_t dv = 0; dv < impl_->loan_slots.size(); ++dv) {
      if (dv < devs_.size()) (void)aff_set_device_force(devs_[dv]);
      if (dv < impl_->mv.size() && impl_->mv[dv]) (void)hipStreamSynchronize(impl_->mv[dv]);
      for (auto& ls : impl_->loan_slots[dv]) {
        if (ls.ev_copy) (void)hipEventDestroy(ls.ev_copy);
        if (ls.ev_use) (void)hipEventDestroy(ls.ev_use);
      }
    }
    impl_->loan_slots.clear();
    for (size_t dv = 0; dv < impl_->loan_prefill_barrier.size(); ++dv) {
      if (dv < devs_.size()) (void)aff_set_device_force(devs_[dv]);
      if (impl_->loan_prefill_barrier[dv]) (void)hipEventDestroy(impl_->loan_prefill_barrier[dv]);
    }
    impl_->loan_prefill_barrier.clear();
  }
  free_batch_arenas();
  if (!impl_) return;
  for (size_t i = 0; i < impl_->mv.size(); ++i) {
    if (i < devs_.size()) (void)aff_set_device_force(devs_[i]);
    if (impl_->mv[i]) (void)hipStreamDestroy(impl_->mv[i]);
    if (i < impl_->ev_layer.size() && impl_->ev_layer[i])
      (void)hipEventDestroy(impl_->ev_layer[i]);
  }
  for (auto& m : impl_->moves)
    for (size_t i = 0; i < devs_.size(); ++i)
      if (m.ev[i]) (void)hipEventDestroy(m.ev[i]);
  for (auto& br : impl_->bonus_retires) {
    if (br.ev && br.dv < devs_.size()) {
      (void)aff_set_device_force(devs_[br.dv]);
      (void)hipEventDestroy(br.ev);
    }
  }
  for (size_t i = 0; i < impl_->slab.size(); ++i) {
    (void)aff_set_device_force(devs_[i]);
    if (i < impl_->slab_span.size() && impl_->slab_span[i].reserved() > 0u) {
      impl_->slab_span[i].release();
    } else if (impl_->slab[i]) {
      (void)hipFree(impl_->slab[i]);
    }
    impl_->slab[i] = nullptr;
    if (i < impl_->bonus_span.size() && impl_->bonus_span[i].reserved() > 0u) {
      impl_->bonus_span[i].release();
    } else if (i < impl_->bonus_slab.size() && impl_->bonus_slab[i]) {
      (void)hipFree(impl_->bonus_slab[i]);
    }
    if (i < impl_->bonus_slab.size()) impl_->bonus_slab[i] = nullptr;
    if (i < impl_->d_cb.size() && impl_->d_cb[i]) (void)hipFree(impl_->d_cb[i]);
  }
  for (size_t i = 0; i < plc_.size(); ++i)
    if (plc_[i]) { (void)aff_set_device_force(devs_[i]); (void)hipFree(plc_[i]); }
  plc_.clear();
  for (size_t i = 0; i < devs_.size() && i < 8; ++i) {
    (void)aff_set_device_force(devs_[i]);
    if (impl_->plan_ev[i]) {
      if (impl_->plan_inflight[i]) (void)hipEventSynchronize(impl_->plan_ev[i]);
      (void)hipEventDestroy(impl_->plan_ev[i]);
      impl_->plan_ev[i] = nullptr;
    }
    if (impl_->plan_h_st[i]) {
      (void)hipHostFree(impl_->plan_h_st[i]);
      impl_->plan_h_st[i] = nullptr;
    }
    for (void* p : {(void*)plan_col_[i], (void*)plan_cnt_[i], (void*)plan_st_[i],
                    (void*)d_imat_w2_[i], (void*)d_pref_slab_[i], (void*)d_pref_src_[i]})
      if (p) (void)hipFree(p);
    d_imat_w2_[i] = nullptr;
    d_pref_slab_[i] = nullptr;
    d_pref_src_[i] = nullptr;
  }
  if (!devs_.empty()) {
    (void)aff_set_device_force(devs_[0]);
    if (d_imat_w13_) { (void)hipFree(d_imat_w13_); d_imat_w13_ = nullptr; }
    if (d_imat_cnt_) { (void)hipFree(d_imat_cnt_); d_imat_cnt_ = nullptr; }
    if (act_dev_head_) { (void)hipFree(act_dev_head_); act_dev_head_ = nullptr; }
  }
  if (act_ring_) {
    (void)hipHostFree(act_ring_);
    act_ring_ = nullptr;
    act_dev_ = nullptr;
  }
  if (impl_) unregister_host_chunks(impl_->pool_reg_chunks);
  delete impl_;
  impl_ = nullptr;
}

// The residency loader's permutation, run on the pool's reader threads. Row-major bytes in,
// colgroup-major shards out — see the note in static_placement.h on why the pool cannot hold what
// the container holds, and expert_kernel_hip.h on why colgroup-major is so much faster to read.
//
// The scratch is function-local and thread-local because this runs on every reader at once, once per
// pooled expert; a vector per call would be the load cost.
void StaticPlacement::pool_tf(void* ctx, uint32_t layer, const uint8_t* src, uint8_t* dst) {
  StaticPlacement* self = (StaticPlacement*)ctx;
  if (!self || layer >= self->layers_.size()) return;
  const AffLayerDesc& L = self->layers_[layer];
  static thread_local std::vector<uint8_t> whole, scratch;
  whole.assign(src, src + L.stride);
  expert_transpose_planes_host(whole.data(), L, scratch, self->tp_parts_);
  if (self->tp_parts_ > 1) {
    const ExpertShardLayout& S = self->layer_shards_[layer];
    for (uint32_t p = 0; p < self->tp_parts_; ++p)
      expert_shard_host(whole.data(), L, S, self->tp_parts_, p,
                        dst + (size_t)p * S.stride);
  } else {
    std::memcpy(dst, whole.data(), L.stride);
  }
}

uint64_t StaticPlacement::slot_stride() const {
  return max_slot_stride_;
}

uint64_t StaticPlacement::slot_stride(uint32_t layer) const {
  if (tp_parts_ > 1) return layer < layer_shards_.size() ? layer_shards_[layer].stride : 0;
  return layer < layers_.size() ? layers_[layer].stride : 0;
}

uint64_t StaticPlacement::pool_out_stride() const {
  if (tp_parts_ > 1) return (uint64_t)tp_parts_ * max_slot_stride_;
  return max_disk_stride_;
}

uint64_t StaticPlacement::pool_out_stride(uint32_t layer) const {
  if (tp_parts_ > 1)
    return layer < layer_shards_.size() ? (uint64_t)tp_parts_ * layer_shards_[layer].stride : 0;
  return layer < layers_.size() ? layers_[layer].stride : 0;
}

// ---- WHICH BUILD RUNS, AND WHY THAT IS NOT A SETTING --------------------------------------------
//
// The dispatch is built ON THE CARD for every layer that can be, always. There is no flag for it and
// no host-built alternative to fall back to: the two were compared field by field over ~1500
// dispatches and by the emitted text over whole runs, and they agree exactly (moe_plan.h names the
// four things that fix the bits and the kernel reproduces all four).
//
// The one layer it cannot claim is one holding an expert on the SSD TIER, which has no address until
// the host reads it off disk — and a kernel cannot read a disk. That is not a fallback either, it is
// the only code that can serve those bytes, and which layers they are is a fact about PLACEMENT that
// the host knows without asking the card anything (`ssd_layer_`, maintained in publish_base).
//
// The tier is not a misconfiguration to be tuned away. host_pool.cpp sizes the staging ring from the
// worst layer's spill and records why growing the pool cannot empty the tier: every slot the ring
// takes displaces a pooled expert and so creates spill, and the fixed point is always the ceiling.
// ---- AND THE ROUTER NO LONGER READS THE SELECTION BACK -------------------------------------------
//
// Which was the point of the whole exercise: it removes more than half the host blocking events a
// token. Removing the drain also exposed every buffer that drain had been guarding: the emitted text
// went NON-DETERMINISTIC, the same binary and seed giving a different `ids-md5` most runs, even under
// `--placement-strategy static` where the mover never runs at all.
//
// The cause was not this file. A per-stage fingerprint put the first divergence between the query and
// the attention output — the flash kernel producing a different result from an IDENTICAL query — and
// it was `batch_attend` staging its per-token compressed-row counts through a single pinned buffer.
// Pinned means the H2D is genuinely asynchronous, so the DMA read it later; the drain was the only
// thing stopping the next layer's memcpy from overwriting it first, and `b_ncomp` is how many KV rows
// each token attends to. It is a ring now, and the two arms are bit-identical.
//
// THE LESSON GENERALISES AND THE NEXT ONE IS ALREADY MARKED. Every host buffer feeding an
// asynchronous H2D on the layer path needs a ring or an event, not just a pin. `batch_router_hash`
// has the identical shape and is safe only because of its own drain; there is a comment there
// saying so.

const uint8_t* StaticPlacement::pool_shard_dev(uint32_t layer, uint32_t expert, size_t dv) const {
  if (!pool_dev_ || !pool_enabled()) return nullptr;
  const uint8_t* h = pool_resident(layer, expert);
  if (!h) return nullptr;
  const uint64_t rank_off =
      (tp_parts_ > 1 && layer < layer_shards_.size()) ? (uint64_t)dv * layer_shards_[layer].stride : 0ull;
  return pool_dev_ + (size_t)(h - pool_base()) + (size_t)rank_off;
}

// ---- the placement table ------------------------------------------------------------------------
//
// See static_placement.h for what it is and why it is not the device-side residency mirror that was
// deleted. These two functions are the whole of it: one allocation, and one publish that every site
// which changes placement calls.

bool StaticPlacement::plc_alloc(std::string* err) {
  const size_t n = (size_t)n_layer_ * n_expert_;
  if (!n || devs_.empty()) return true;
  plc_.assign(devs_.size(), nullptr);
  plc_host_.assign(devs_.size() * n, 0ull);
  ssd_layer_.assign(n_layer_, 0u);
  for (size_t dv = 0; dv < devs_.size(); ++dv) {
    if (aff_set_device_force(devs_[dv]) != hipSuccess) { if (err) *err = "plc: hipSetDevice"; return false; }
    void* p = nullptr;
    // Fine-grained so the CPU can store into it directly — same allocation the all-reduce uses for
    // its flags. A plain hipMalloc would need a copy per publish and a stream to order it on.
    if (hipExtMallocWithFlags(&p, n * sizeof(uint64_t), hipDeviceMallocFinegrained) != hipSuccess) {
      if (err) *err = "plc: fine-grained alloc of " + std::to_string(n * 8) + " bytes failed";
      return false;
    }
    plc_[dv] = (uint64_t*)p;
    for (size_t i = 0; i < n; ++i) plc_[dv][i] = 0;
  }
  return true;
}

// Recompute one entry on every card. Called from the two places placement changes — the load fill,
// and the engine's publish — so the table cannot fall behind `device_of_`/`offset_of_` without one of
// them being edited to drop the call.
//
// `sink` decides where the DEVICE-side word goes; see the declaration. The host mirror is stored
// directly either way: its reader is this thread.
void StaticPlacement::publish_base_card(size_t dv, size_t idx, PlcPatch* patch_dv) {
  if (plc_.empty() || dv >= plc_.size() || !plc_[dv]) return;
  const size_t n = (size_t)n_layer_ * n_expert_;
  const uint32_t layer = (uint32_t)(idx / n_expert_), e = (uint32_t)(idx % n_expert_);
  // The tier rides in BIT 0. A shard base is 256-aligned on both tiers — `shard_.stride` is
  // 256-aligned per plane and the pool's slots are strided by it — so the low bits are free, and a
  // consumer needs the tier as well as the address: it decides which stream the tile goes on, and
  // it fixes `uniq`'s resident-before-pooled order, which fixes `start[e]` and therefore the bits.
  // One word rather than an address table plus a tier table, so there is one thing to publish and
  // one thing that can be stale.
  uint64_t boff = UINT64_MAX;
  int8_t ep_owner = -1;
  if (impl_) {
    std::lock_guard<std::mutex> lk(impl_->bonus_mu);
    if (dv < impl_->bonus_slab.size() && impl_->bonus_slab[dv] &&
        dv * n + idx < bonus_off_.size()) {
      boff = bonus_off_[dv * n + idx];
    }
    if (bonus_ep_full_mode_ && idx < bonus_ep_owner_.size()) {
      ep_owner = bonus_ep_owner_[idx];
    }
  }
  const uint64_t laddr = (dv * n + idx < loan_addr_.size()) ? loan_addr_[dv * n + idx] : 0ull;
  const uint64_t paddr =
      (impl_ && dv * n + idx < impl_->pstage_addr.size()) ? impl_->pstage_addr[dv * n + idx] : 0ull;
  uint64_t a = 0;
  if (is_resident_on_card(dv, (uint32_t)idx))
    a = (uint64_t)(uintptr_t)(impl_->slab[dv] + offset_of_[idx]) | kPlcResident;
  else if (ep_owner == (int8_t)dv && boff != UINT64_MAX)
    a = (uint64_t)(uintptr_t)(impl_->bonus_slab[dv] + boff) | kPlcResident | kPlcEpFull;
  else if (ep_owner >= 0 && ep_owner != (int8_t)dv)
    a = kPlcSkipPeer;
  else if (boff != UINT64_MAX)
    a = (uint64_t)(uintptr_t)(impl_->bonus_slab[dv] + boff) | kPlcResident;
  else if (laddr != 0ull)
    a = laddr | kPlcResident;
  else if (paddr != 0ull)
    a = paddr | kPlcResident;
  else if (const uint8_t* p = pool_shard_dev(layer, e, dv))
    a = (uint64_t)(uintptr_t)p;
  if (patch_dv) {
    // Queued, to land on this card's compute stream where the host published it from. Overflow is
    // a caller bug — the flush runs whenever a tick retires anything and the tick's move budget is
    // well under the patch's capacity — so it is fatal rather than dropped: a dropped publish is a
    // table that has silently fallen behind placement, which is the one thing this design must not
    // be able to do.
    PlcPatch& P = *patch_dv;
    if (P.n >= kPlcPatchMax) {
      aff::ui::fatal("fatal: more than %u placement publishes in one tick on card %zu\n",
                   kPlcPatchMax, dv);
      std::abort();
    }
    P.idx[P.n] = (uint32_t)idx;
    P.val[P.n] = a;
    ++P.n;
  } else {
    plc_[dv][idx] = a;                   // load-time fill: nothing is in flight, nothing to order
  }
  plc_host_[dv * n + idx] = a;           // and the copy the host reads, from the same value

  if (impl_ && layer < n_layer_) {
    const size_t n_cards = plc_.size();
    if (impl_->pooled_mark.size() != n_cards * n)
      impl_->pooled_mark.assign(n_cards * n, 0u);
    if (impl_->pooled_layer_cnt.size() != n_cards * n_layer_)
      impl_->pooled_layer_cnt.assign(n_cards * n_layer_, 0u);
    if (impl_->ep_full_mark.size() != n_cards * n)
      impl_->ep_full_mark.assign(n_cards * n, 0u);
    if (impl_->ep_full_layer_cnt.size() != n_cards * n_layer_)
      impl_->ep_full_layer_cnt.assign(n_cards * n_layer_, 0u);
    if (impl_->skip_peer_mark.size() != n_cards * n)
      impl_->skip_peer_mark.assign(n_cards * n, 0u);
    if (impl_->skip_peer_layer_cnt.size() != n_cards * n_layer_)
      impl_->skip_peer_layer_cnt.assign(n_cards * n_layer_, 0u);
    const uint8_t is_pooled =
        (a != 0ull && (a & (kPlcResident | kPlcSkipPeer)) == 0ull) ? 1u : 0u;
    uint8_t& prev = impl_->pooled_mark[dv * n + idx];
    if (prev != is_pooled) {
      impl_->pooled_layer_cnt[dv * n_layer_ + layer] += is_pooled ? 1u : (uint32_t)-1;
      prev = is_pooled;
    }
    const uint8_t is_ep = ((a & kPlcEpFull) != 0ull) ? 1u : 0u;
    uint8_t& prev_ep = impl_->ep_full_mark[dv * n + idx];
    if (prev_ep != is_ep) {
      impl_->ep_full_layer_cnt[dv * n_layer_ + layer] += is_ep ? 1u : (uint32_t)-1;
      prev_ep = is_ep;
    }
    const uint8_t is_skip = ((a & kPlcSkipPeer) != 0ull) ? 1u : 0u;
    uint8_t& prev_skip = impl_->skip_peer_mark[dv * n + idx];
    if (prev_skip != is_skip) {
      impl_->skip_peer_layer_cnt[dv * n_layer_ + layer] += is_skip ? 1u : (uint32_t)-1;
      prev_skip = is_skip;
    }
  }
  // And the layer's addressless count, maintained here because here is the only place an address
  // appears or disappears. Recomputed across the cards rather than incremented: a promote and a
  // demote both pass through this function and a delta would have to know which it was.
  if (impl_ && layer < ssd_layer_.size()) {
    bool none = false;
    for (size_t c = 0; c < plc_.size(); ++c) none |= (plc_host_[c * n + idx] == 0ull);
    const uint32_t was = ssd_layer_[layer];
    // One expert, one unit, whichever cards lack it: the dispatch runs on all of them and one card
    // without an address is enough to make the layer unclaimable.
    if (impl_->ssd_mark.size() != n) impl_->ssd_mark.assign(n, 0u);
    const uint8_t now = none ? 1u : 0u;
    if (impl_->ssd_mark[idx] != now) {
      ssd_layer_[layer] += now ? 1u : (uint32_t)-1;
      impl_->ssd_mark[idx] = now;
    }
    if ((was == 0u) != (ssd_layer_[layer] == 0u))
      ssd_layers_hot_ += ssd_layer_[layer] ? 1u : (uint32_t)-1;
  }
}

void StaticPlacement::publish_base(size_t idx, PlcPatch* sink) {
  if (plc_.empty()) return;
  for (size_t dv = 0; dv < plc_.size(); ++dv) {
    publish_base_card(dv, idx, sink ? &sink[dv] : nullptr);
  }
}

// The plan kernel's per-card scratch. Grown with slack for the same reason `grow_w8a8` grows with
// slack: a realloc a layer would serialise the stream on the free.
bool StaticPlacement::plan_scratch(size_t dv, uint32_t total) {
  if (dv >= 8) return false;
  if (!plan_st_[dv]) {
    if (hipMalloc((void**)&plan_st_[dv], sizeof(MoePlanStatus)) != hipSuccess) return false;
    if (hipMalloc((void**)&plan_cnt_[dv], 8 * sizeof(uint32_t)) != hipSuccess) return false;
    // Zeroed once and never again: `bad` and `over` are monotone counters over the whole run, so
    // clearing them per call would turn a fault the host has not looked at yet into no fault at all.
    AFF_HIP_CHECK(hipMemset(plan_st_[dv], 0, sizeof(MoePlanStatus)));
    aff::aff_sp_bump_scratch_epoch();
  }
  if (plan_col_n_[dv] < total) {
    const uint32_t cap = total + (total >> 1) + 64u;
    if (plan_col_[dv]) {
      // Same argument as grow_w8a8's: the plan kernel of a dispatch still in flight is writing it.
      AFF_BLOCK_AT(aff::BlockSite::ArenaGrow, (void)hipDeviceSynchronize());
      AFF_HIP_CHECK(hipFree(plan_col_[dv]));
    }
    plan_col_[dv] = nullptr;
    if (hipMalloc((void**)&plan_col_[dv], (size_t)cap * sizeof(uint32_t)) != hipSuccess) return false;
    plan_col_n_[dv] = cap;
    aff::aff_sp_bump_scratch_epoch();
  }
  return true;
}

bool StaticPlacement::act_alloc() {
  if (act_ring_) return true;
  if (devs_.empty()) return false;
  AFF_HIP_CHECK(aff_set_device_force(devs_[0]));
  void* h = nullptr;
  if (hipHostMalloc(&h, sizeof(ActRing), hipHostMallocMapped) != hipSuccess) return false;
  std::memset(h, 0, sizeof(ActRing));
  void* d = nullptr;
  if (hipHostGetDevicePointer(&d, h, 0) != hipSuccess) { (void)hipHostFree(h); return false; }
  uint64_t* dh = nullptr;
  if (hipMalloc(&dh, sizeof(uint64_t)) != hipSuccess) { (void)hipHostFree(h); return false; }
  if (hipMemset(dh, 0, sizeof(uint64_t)) != hipSuccess) {
    (void)hipFree(dh);
    (void)hipHostFree(h);
    return false;
  }
  act_ring_ = (ActRing*)h;
  act_dev_ = (ActRing*)d;
  act_dev_head_ = dh;
  return true;
}

// How many blocks of events the lead gate keeps. Deeper than any lead worth allowing.
static constexpr uint32_t kLeadRing = 128;

// Hold the host within `max_lead_blocks` LAYER DISPATCHES of the cards.
//
// WHY LAYERS AND NOT BLOCKS. A freed slab or pool slot returns to the free list only after its
// quarantine event signals, and that event is on the compute stream — so the recycle latency is
// however deep that stream is queued, and the move rate is `shadow slots / recycle latency`. The
// counters say it plainly: as shipped, 3026 of 3141 rounds find no free slot to move into and the
// engine manages 1017 promotions; with a per-layer drain restored it is 87 of 3181 and 4131. A
// block-granular gate does nothing about this, because one block IS 43 layers of queued work — it
// was built and measured first, and it moved the clock by 0.3%.
//
// One event a layer a card, waited on `max_lead_blocks` later. Not a drain: the host may still run
// that many dispatches ahead, which is far more lookahead than the issue path needs.
bool StaticPlacement::lead_gate(void* const* streams, uint32_t nb_tok, size_t R) {
  if (!ecfg_.max_lead_blocks || !impl_) return true;
  // DECODE ONLY. A prefill chunk is hundreds of tokens through one dispatch, so there are few of
  // them and each is enormous; holding the host two dispatches behind the cards throttles the issue
  // path for no gain, because the mover is not what bounds prefill. Measured at 8.5% of prefill for
  // nothing. The same nb_tok test the route trace uses to tell the two apart.
  if (nb_tok > 64) return true;
  Impl& I = *impl_;
  if (AFF_CACHED_ENV_BOOL(sp_lead_gate_idle, [] {
        const char* s = std::getenv("AFF_LEAD_GATE_IDLE");
        return s && *s && std::strcmp(s, "0") != 0;
      }())) {
    (void)I;
  } else {
    if (!engine_on_) {
      I.lead_blk = 0;
      return true;
    }
    bool any_active_move = false;
    for (const auto& m : I.moves) {
      if (m.state != Impl::Move::State::Free) {
        any_active_move = true;
        break;
      }
    }
    if (!any_active_move) {
      I.lead_blk = 0;
      return true;
    }
  }
  if (I.lead_ev.empty()) {
    I.lead_ev.assign(kLeadRing * R, nullptr);
    for (size_t i = 0; i < I.lead_ev.size(); ++i) {
      if (aff_set_device_force(devs_[i % R]) != hipSuccess) return true;
      if (hipEventCreateWithFlags(&I.lead_ev[i], hipEventDisableTiming) != hipSuccess) return true;
    }
  }
  const uint64_t blk = I.lead_blk;
  const uint32_t d = ecfg_.max_lead_blocks < kLeadRing ? ecfg_.max_lead_blocks : kLeadRing - 1;
  if (blk >= d) {
    const size_t old = (size_t)((blk - d) % kLeadRing) * R;
    const bool nonblock = sp_lead_gate_nonblock_enabled();
    for (size_t dv = 0; dv < R; ++dv) {
      hipEvent_t ev = I.lead_ev[old + dv];
      if (!ev) continue;
      if (hipEventQuery(ev) == hipSuccess) continue;
      (void)hipGetLastError();
      if (nonblock) return false;
      (void)hipEventSynchronize(ev);
    }
  }
  I.lead_blk = blk + 1;
  const size_t cur = (size_t)(blk % kLeadRing) * R;
  for (size_t dv = 0; dv < R; ++dv) {
    if (!streams[dv] || !I.lead_ev[cur + dv]) continue;
    if (aff_set_device(devs_[dv]) != hipSuccess) continue;
    (void)hipEventRecord(I.lead_ev[cur + dv], (hipStream_t)streams[dv]);
  }
  return true;
}

// Take every record published since the last call. Deliberately non-blocking: whatever has landed is
// what heat sees, and what has not will be there next time.
uint32_t StaticPlacement::act_drain() {
  if (!act_ring_) return 0;
  const uint64_t h = __atomic_load_n(&act_ring_->head, __ATOMIC_ACQUIRE);
  if (h <= act_tail_) return 0;
  // Overrun. The writer never checks for space, so a reader this far behind is reading records the
  // card has already overwritten — skip to the oldest one still intact and SAY how many were lost.
  if (h - act_tail_ > kActSlots) {
    act_drop_ += h - act_tail_ - kActSlots;
    act_tail_ = h - kActSlots;
  }
  static thread_local std::vector<uint32_t> distinct, cnts;
  if (ecfg_.strategy == PlacementEngineConfig::Strategy::Demand) {
    heat_.clear_demand();
    if (impl_ && n_cls_ > 1u) {
      impl_->mv_demand.clear();
      std::fill(impl_->mv_demand_seen.begin(), impl_->mv_demand_seen.end(), 0u);
    }
  }
  uint32_t took = 0;
  for (; act_tail_ < h; ++act_tail_, ++took) {
    const ActRecord& R = act_ring_->slot[act_tail_ % kActSlots];
    const uint32_t layer = R.layer;
    if (layer >= n_layer_) continue;
    distinct.clear(); cnts.clear();
    // ASCENDING by expert id, which is what note_missing's comment says the list is. The host loop
    // this replaces built it in order of first appearance in `sel` and the comment was simply
    // wrong; `observe` credits each expert once and is order-free, so heat is unaffected either way,
    // and `Demand` now drains its admissions in the order it documents.
    if (R.mode == 1u) {
      const uint32_t nz = std::min<uint32_t>(R.count, kActExperts);
      for (uint32_t k = 0; k < nz; ++k) {
        const uint32_t e = R.entries[k].exp;
        const uint32_t c = R.entries[k].cnt;
        if (e < n_expert_ && c) { distinct.push_back(e); cnts.push_back(c); }
      }
    } else {
      for (uint32_t e = 0; e < n_expert_ && e < kActExperts; ++e)
        if (R.counts[e]) { distinct.push_back(e); cnts.push_back(R.counts[e]); }
    }
    heat_.observe(layer, distinct.data(), (uint32_t)distinct.size(), cnts.data());
    if (ecfg_.strategy == PlacementEngineConfig::Strategy::Demand) {
      static thread_local std::vector<uint32_t> missing;
      missing.clear();
      for (uint32_t e : distinct) {
        const uint32_t idx = (uint32_t)((size_t)layer * n_expert_ + e);
        if (!is_decode_vram_resident_all_cards(idx)) {
          missing.push_back(e);
          if (impl_ && n_cls_ > 1u && idx < impl_->mv_demand_seen.size() &&
              !impl_->mv_demand_seen[idx]) {
            impl_->mv_demand_seen[idx] = 1u;
            impl_->mv_demand.push_back(idx);
          }
        }
      }
      heat_.note_missing(layer, missing.data(), (uint32_t)missing.size(), true);
    }
    ++act_seen_;
  }
  return took;
}

void StaticPlacement::publish_all() {
  if (plc_.empty()) return;
  const size_t n = (size_t)n_layer_ * n_expert_;
  // Directly: this runs at load, before a dispatch exists, so there is nothing queued for a store to
  // land in the middle of and no stream to order it on.
  for (size_t i = 0; i < n; ++i) publish_base(i, nullptr);
}

// ---- the SSD tier, made dispatchable ------------------------------------------------------------
//
// Return the address a tile carries for an expert whose bytes are only on disk: a pread plus the
// pool's own transform into a staging slot, after which the expert is byte-for-byte a pooled one
// and every stage downstream treats it as such.
//
// Blocking, deliberately. The alternative is issuing a layer whose weights have not arrived, and
// there is no correct version of that.
//
// `pool_`, not `pool_mut_`: staging only reads the pool (fetch and stage_base are both const), and
// pool_mut_ is set by placement_engine_init, which returns early under the static strategy. Gating
// on it made the SSD tier dispatchable under `heat` and fatal under `static`.
const uint8_t* StaticPlacement::ssd_stage(uint32_t layer, uint32_t expert, size_t dv) {
  if (!pool_enabled() || !pool_dev_ || !impl_) return nullptr;
  Impl& I = *impl_;
  if (I.stage.empty()) return nullptr;
  const uint64_t idx = (uint64_t)layer * n_expert_ + expert;
  auto addr = [&](uint64_t s) {
    const uint64_t rank_off =
        (tp_parts_ > 1 && layer < layer_shards_.size()) ? (uint64_t)dv * layer_shards_[layer].stride : 0ull;
    return pool_dev_ + (size_t)(pool_stage_base(s) - pool_base()) + (size_t)rank_off;
  };

  // Within ONE dispatch the same expert is asked for by both cards — the slot holds both shards and
  // only the offset differs. Answering from the claim list is deduplication, not caching: it never
  // outlives the dispatch and it never decides where an expert lives.
  for (uint32_t s : I.stage_claimed)
    if (I.stage[s].idx == idx) return addr(s);

  // `claimed` must never be reused: a tile in the dispatch being built points at it, its launches
  // have not been issued, so there is no event to wait on and no instant at which overwriting it
  // would be safe. Treating it as free produces fluent output with a different md5 every run.
  int64_t pick = -1;
  for (size_t s = 0; s < I.stage.size() && pick < 0; ++s) {
    if (I.stage[s].claimed) continue;
    if (!I.stage[s].armed) { pick = (int64_t)s; continue; }
    bool done = true;
    for (size_t i = 0; i < devs_.size() && done; ++i)
      if (I.stage[s].ev[i] && hipEventQuery(I.stage[s].ev[i]) != hipSuccess) done = false;
    if (done) { I.stage[s].armed = false; pick = (int64_t)s; }
  }
  // Nothing retired yet: wait on the first slot an earlier dispatch still owns.
  if (pick < 0)
    for (size_t s = 0; s < I.stage.size() && pick < 0; ++s) {
      if (I.stage[s].claimed || !I.stage[s].armed) continue;
      for (size_t i = 0; i < devs_.size(); ++i)
        if (I.stage[s].ev[i])
          AFF_BLOCK_AT(aff::BlockSite::SsdRing, (void)hipEventSynchronize(I.stage[s].ev[i]));
      I.stage[s].armed = false;
      pick = (int64_t)s;
    }
  if (pick < 0) {
    // Every slot belongs to the layer being built. Waiting cannot help, because the launches that
    // would release them are behind this call. Decline; the caller leaves the pair unhandled and
    // the model reports it by name rather than reading bytes that are being overwritten.
    aff::ui::err("ssd tier: layer %u needs more than %zu staged experts at once. Raise the staging "
                 "ring or the host pool so fewer experts live on disk.\n",
                 layer, I.stage.size());
    return nullptr;
  }

  uint8_t* dst = pool_stage_base((uint64_t)pick);
  if (!dst) return nullptr;
  if (I.stage_raw.size() < pool_stride()) I.stage_raw.resize(pool_stride());
  I.stage[pick].idx = UINT64_MAX;
  // The pread AND the colgroup transform, both on the dispatch thread. Counted as one event because
  // that is how the caller experiences it: the layer does not proceed until both are done.
  {
    bool ok = true;
    AFF_BLOCK_AT(aff::BlockSite::SsdRead, {
      ok = pool_fetch(layer, expert, I.stage_raw.data(), I.stage_raw.size());
      if (ok) pool_tf(this, layer, I.stage_raw.data(), dst);
    });
    if (!ok) return nullptr;
  }

  I.stage[pick].idx = idx;
  I.stage[pick].claimed = true;
  I.stage[pick].armed = false;
  I.stage_claimed.push_back((uint32_t)pick);
  ++estats_.ssd_staged;
  return addr((uint64_t)pick);
}

// Every slot this dispatch claimed is now behind the layer's launches. Recording here rather than
// freeing outright is what lets the GEMM keep streaming from a slot after the host has moved on.
void StaticPlacement::ssd_stage_arm(void* const* streams) {
  if (!impl_) return;
  Impl& I = *impl_;
  for (uint32_t s : I.stage_claimed) {
    for (size_t i = 0; i < devs_.size(); ++i) {
      if (!I.stage[s].ev[i] || !streams[i]) continue;
      if (aff_set_device(devs_[i]) != hipSuccess) continue;
      (void)hipEventRecord(I.stage[s].ev[i], (hipStream_t)streams[i]);
    }
    I.stage[s].armed = true;
    I.stage[s].claimed = false;
  }
  I.stage_claimed.clear();
}

// How much of the card a hybrid dispatch may occupy, as a FRACTION of whatever the device reports.
// Default 1.0 uses an unmasked compute stream per card (6 KFD queues total across both GPUs),
// avoiding the RDNA4 extra-KFD-queue CP-pipe wait penalty (ROCm/TheRock #9297) seen with
// hipExtStreamCreateWithCUMask (e.g., opt-in AFF_HYBRID_CU_FRAC=0.25).
// Override with AFF_HYBRID_CU_FRAC / AFF_HYBRID_CU_STRIPE=1.
static double hybrid_cu_frac() {
  static const double f = [] {
    const char* v = std::getenv("AFF_HYBRID_CU_FRAC");
    double d = (v && *v) ? std::strtod(v, nullptr) : 1.0;
    if (!(d > 0.0)) d = 1.0;
    if (d < 0.0625) d = 0.0625;
    if (d > 1.0) d = 1.0;
    return d;
  }();
  return f;
}

static bool hybrid_cu_stripe() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_HYBRID_CU_STRIPE");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

// How many times the mover issues each shard copy. 1 always, unless AFF_MOVER_DUP says otherwise —
// a measurement knob for what the mover's link traffic actually costs, read once. See its use.
static const uint32_t kMoverDup = [] {
  const char* v = std::getenv("AFF_MOVER_DUP");
  const uint32_t n = v ? (uint32_t)std::strtoul(v, nullptr, 10) : 1u;
  return n ? n : 1u;
}();

// ...and WHICH DIRECTION it duplicates, because the two are not interchangeable and the difference
// decides a design. A promotion reads host RAM (H2D) on the same half of the link the hybrid tier
// streams misses on; a demotion writes it (D2H) on the half that tier leaves idle. If PCIe is
// full-duplex here then the demotion is nearly free and there is nothing to win by removing it; if
// the two share one budget, demotions are half the mover's cost. Duplicating both at once — which is
// what this knob did before — measures their sum and cannot tell the two cases apart.
//
// AFF_MOVER_DUP_DIR = both (default) | h2d | d2h
enum class MoverDupDir { Both, H2D, D2H };
static const MoverDupDir kMoverDupDir = [] {
  const char* v = std::getenv("AFF_MOVER_DUP_DIR");
  if (!v) return MoverDupDir::Both;
  if (!std::strcmp(v, "h2d")) return MoverDupDir::H2D;
  if (!std::strcmp(v, "d2h")) return MoverDupDir::D2H;
  return MoverDupDir::Both;
}();
static inline uint32_t mover_dup(bool h2d) {
  if (kMoverDupDir == MoverDupDir::Both) return kMoverDup;
  return ((kMoverDupDir == MoverDupDir::H2D) == h2d) ? kMoverDup : 1u;
}

namespace {
bool cpp_pool_fetch_cb(const void* ctx, uint32_t layer, uint32_t expert, uint8_t* dst,
                       size_t dst_cap) {
  const HostExpertPool* p = static_cast<const HostExpertPool*>(ctx);
  if (!p || dst_cap < p->layer_stride(layer)) return false;
  return p->fetch(layer, expert, dst);
}

void cpp_pool_bind_cb(void* ctx, uint32_t layer, uint32_t expert, int64_t slot) {
  HostExpertPool* p = static_cast<HostExpertPool*>(ctx);
  if (p) p->bind(layer, expert, slot);
}

HostPoolView make_cpp_pool_view(const HostExpertPool* p) {
  HostPoolView v;
  if (!p) return v;
  v.ctx = const_cast<HostExpertPool*>(p);
  v.base = const_cast<uint8_t*>(p->base());
  v.bytes = p->bytes();
  v.stride = p->stride();
  v.out_stride = p->out_stride();
  v.slots = p->slots();
  v.stage0 = p->stage0();
  v.n_stage = p->stage_slots();
  v.n_layer = p->n_layer();
  v.n_expert = p->n_expert();
  v.slots_ro = p->slots_data();
  v.fetch = &cpp_pool_fetch_cb;
  v.bind = &cpp_pool_bind_cb;
  v.layer_out_stride_ro = p->layer_out_strides_data();
  v.byte_off_ro = p->byte_off_data();
  return v;
}

uint64_t cpp_reader_expert_offset_cb(const void* ctx, uint32_t layer, uint32_t expert) {
  const AffReader* r = static_cast<const AffReader*>(ctx);
  return r ? r->expert_file_offset(layer, expert) : 0ull;
}

void cpp_reader_advise_cb(const void* ctx, uint32_t layer, uint32_t expert, bool want) {
  const AffReader* r = static_cast<const AffReader*>(ctx);
  if (r) r->advise_expert(layer, expert, want);
}
} // namespace

bool StaticPlacement::set_host_pool(const HostExpertPool* p) {
  return set_host_pool_view(make_cpp_pool_view(p));
}

bool StaticPlacement::set_host_pool_view(const HostPoolView& p) {
  // Fast-startup pre-init stash: caller prepped layout metadata via init_view(budget < 0),
  // loaded HostExpertPool first, and stashes its view before full init_view() uploads slabs.
  if (!enabled_ && !impl_ && meta_prepped_ && p.base != nullptr && p.bytes > 0 &&
      sp_fast_startup_enabled()) {
    preloaded_pool_view_ = p;
    has_preloaded_pool_ = true;
    return true;
  }
  const bool reuse_reg =
      enabled_ && impl_ && pool_registered_ && pool_view_.base == p.base &&
      pool_view_.bytes == p.bytes && !impl_->pool_reg_chunks.empty();
  pool_view_ = p;
  pool_dev_ = nullptr;
  pool_mut_ready_ = false;
  if (!reuse_reg) {
    pool_registered_ = false;
    if (impl_) unregister_host_chunks(impl_->pool_reg_chunks);
  }
  if (!enabled_ || !impl_ || !pool_enabled()) return false;

  const auto t0 = std::chrono::steady_clock::now();
  if (!reuse_reg) {
    constexpr size_t kPinChunk = kHipPinChunkBytes;
    std::vector<void*> reg_chunks;
    for (size_t off = 0; off < p.bytes; ) {
      uint8_t* const cptr = const_cast<uint8_t*>(p.base) + off;
      const size_t to_gib = kPinChunk - ((uintptr_t)cptr & (kPinChunk - 1u));
      const size_t cur = std::min(p.bytes - off, to_gib);
      const hipError_t err = hipHostRegister(cptr, cur, hipHostRegisterDefault);
      if (err != hipSuccess) {
        (void)hipGetLastError();
        unregister_host_chunks(reg_chunks);
        aff::ui::err("expert streaming off: hipHostRegister(%.1f GiB, chunk@%zu MiB=%zu MiB) failed: %s\n",
                     (double)p.bytes / (1 << 30), off >> 20, cur >> 20, hipGetErrorString(err));
        return false;
      }
      reg_chunks.push_back(cptr);
      off += cur;
    }
    impl_->pool_reg_chunks = std::move(reg_chunks);
  }
  const double reg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  {
    Impl& I2 = *impl_;
    I2.hyb.assign(devs_.size(), nullptr);
    const std::array<hipEvent_t, Impl::kEvSlots> zero{};
    I2.ev_q.assign(devs_.size(), zero);
    I2.ev_gu.assign(devs_.size(), zero);
    I2.ev_sw.assign(devs_.size(), zero);
    I2.ev_dn.assign(devs_.size(), zero);
    I2.ev_seq.assign(devs_.size(), 0ull);
    for (size_t i = 0; i < devs_.size(); ++i) {
      if (aff_set_device_force(devs_[i]) != hipSuccess) { I2.hyb[i] = nullptr; continue; }
      hipDeviceProp_t prop{};
      (void)hipGetDeviceProperties(&prop, devs_[i]);
      const bool wgp_mask = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
      const uint32_t total_cu = device_cus(devs_[i]);
      const uint32_t mask_bits = (wgp_mask && total_cu >= 2u) ? (total_cu / 2u) : total_cu;
      const double frac = hybrid_cu_frac();
      const uint32_t want_bits = std::clamp<uint32_t>((uint32_t)std::lround(mask_bits * frac),
                                                      1u, mask_bits);
      const bool stripe = hybrid_cu_stripe();
      std::vector<uint32_t> mask((mask_bits + 31u) / 32u, 0u);
      const char* mode = "unmasked";
      hipError_t merr = hipSuccess;
      if (want_bits >= mask_bits) {
        for (uint32_t b = 0; b < mask_bits; ++b) mask[b >> 5] |= 1u << (b & 31u);
        if (hipStreamCreateWithFlags(&I2.hyb[i], hipStreamNonBlocking) != hipSuccess) {
          I2.hyb[i] = nullptr;
          continue;
        }
      } else {
        if (stripe && mask_bits >= 8u && (mask_bits % 4u) == 0u) {
          const uint32_t per_se = mask_bits / 4u;
          for (uint32_t c = 0; c < want_bits; ++c) {
            const uint32_t b = (c & 3u) * per_se + (c >> 2);
            mask[b >> 5] |= 1u << (b & 31u);
          }
          mode = "striped";
        } else {
          for (uint32_t b = 0; b < want_bits; ++b) mask[b >> 5] |= 1u << (b & 31u);
          mode = "contiguous";
        }
        merr = hipExtStreamCreateWithCUMask(&I2.hyb[i], (uint32_t)mask.size(), mask.data());
        if (merr != hipSuccess &&
            hipStreamCreateWithFlags(&I2.hyb[i], hipStreamNonBlocking) != hipSuccess) {
          I2.hyb[i] = nullptr;
          continue;
        }
      }
      auto fmt_mask = [](const std::vector<uint32_t>& m) {
        std::string hex = "0x";
        for (size_t w = m.size(); w-- > 0;) {
          char buf[16];
          std::snprintf(buf, sizeof buf, "%08x", m[w]);
          hex += buf;
        }
        return hex;
      };
      std::vector<uint32_t> hw(mask.size(), 0u);
      bool have_hw = false;
      if (merr == hipSuccess) {
        if (want_bits >= mask_bits) {
          hw = mask;
          have_hw = true;
        } else {
          have_hw = (hipExtStreamGetCUMask(I2.hyb[i], (uint32_t)hw.size(), hw.data()) == hipSuccess);
        }
      }
      const std::string req_hex = fmt_mask(mask);
      const char* unit = wgp_mask ? "WGPs" : "CUs";
      if (merr == hipSuccess) {
        const std::string hw_hex = have_hw ? fmt_mask(hw) : std::string("unknown");
        aff::ui::err("hybrid stream card %d: %u/%u %s (%s, req=%s, hw=%s)\n",
                     devs_[i], want_bits, mask_bits, unit, mode, req_hex.c_str(), hw_hex.c_str());
      } else {
        aff::ui::err("hybrid stream card %d: %s (fallback unmasked, wanted %s req=%s)\n",
                     devs_[i], hipGetErrorString(merr), mode, req_hex.c_str());
      }
      std::array<hipEvent_t, Impl::kEvSlots>* rings[4] = {&I2.ev_q[i], &I2.ev_gu[i], &I2.ev_sw[i],
                                                          &I2.ev_dn[i]};
      hipEvent_t* evs[4 * Impl::kEvSlots];
      for (uint32_t a = 0; a < 4; ++a)
        for (uint32_t b = 0; b < Impl::kEvSlots; ++b) evs[a * Impl::kEvSlots + b] = &(*rings[a])[b];
      for (hipEvent_t* e : evs)
        if (hipEventCreateWithFlags(e, hipEventDisableTiming) != hipSuccess) {
          (void)hipStreamDestroy(I2.hyb[i]);
          I2.hyb[i] = nullptr;
          break;
        }
    }
  }

  {
    void* dp0 = nullptr;
    if (hipHostGetDevicePointer(&dp0, p.base, 0) == hipSuccess && dp0) {
      uint8_t* const dev_base = (uint8_t*)dp0;
      bool contig = true;
      for (size_t ci = 1; ci < impl_->pool_reg_chunks.size(); ++ci) {
        void* dpc = nullptr;
        const size_t off = (size_t)((const uint8_t*)impl_->pool_reg_chunks[ci] - p.base);
        if (hipHostGetDevicePointer(&dpc, impl_->pool_reg_chunks[ci], 0) != hipSuccess ||
            (uint8_t*)dpc != dev_base + off) {
          (void)hipGetLastError();
          contig = false;
          break;
        }
      }
      if (contig) {
        pool_dev_ = dev_base;
      } else {
        aff::ui::err("hybrid tier off: piecewise hipHostRegister device pointers non-contiguous\n");
      }
    } else {
      (void)hipGetLastError();
      aff::ui::err("hybrid tier off: hipHostGetDevicePointer on the pool failed\n");
    }
  }

  {
    Impl& I3 = *impl_;
    I3.stage.assign(p.n_stage, Impl::StageSlot{});
    I3.stage_claimed.clear();
    I3.stage_raw.resize(p.stride);
    for (auto& s : I3.stage)
      for (size_t i = 0; i < devs_.size(); ++i) {
        if (aff_set_device_force(devs_[i]) != hipSuccess) continue;
        (void)hipEventCreateWithFlags(&s.ev[i], hipEventDisableTiming);
      }
    if (!I3.stage.empty())
      aff::ui::err("ssd tier: %llu staging slots (%.1f MiB) for demand reads\n",
                   (unsigned long long)I3.stage.size(),
                   (double)I3.stage.size() * p.out_stride / (1 << 20));
  }

  pool_registered_ = true;
  if (n_layer_ && n_expert_) {
    bool all_in_pool = true;
    for (uint32_t l = 0; l < n_layer_ && all_in_pool; ++l)
      for (uint32_t e = 0; e < n_expert_; ++e)
        if (pool_slot_of(l, e) < 0) { all_in_pool = false; break; }
    pool_full_ = all_in_pool;
  }
  if (vram_elastic_) {
    if (pool_full_) {
      aff::ui::err("vram-elastic: ready (segment %zu MiB, full host pool %zu*%zu covered)\n",
                   vram_segment_bytes_ >> 20, (size_t)n_layer_, (size_t)n_expert_);
    } else {
      aff::ui::err("vram-elastic: disabled at runtime because host pool does not cover all %u*%u experts\n",
                   n_layer_, n_expert_);
    }
  }
  init_prefill_stager();
  publish_all();
  aff::ui::err("expert streaming: %.1f GiB pool registered in %.2f s, read in place by the "
               "GEMM over PCIe\n", (double)p.bytes / (1 << 30), reg_s);
  return true;
}

bool StaticPlacement::init(const AffReader* aff, const Codebook& cb, double budget_gib,
                           uint32_t n_layer, uint32_t n_expert, uint32_t batch_tok, uint32_t k,
                           std::string* err) {
  if (!aff) {
    if (err) *err = "null AffReader";
    return false;
  }
  const uint32_t lc = (uint32_t)std::min<uint64_t>(aff->layer_count(), n_layer);
  ReaderView v;
  v.ctx = aff;
  v.fd = aff->fd();
  v.n_layer = lc;
  v.layers = lc ? &aff->layer(0) : nullptr;
  v.profile = aff->profile();
  v.expert_offset = &cpp_reader_expert_offset_cb;
  v.advise_expert = &cpp_reader_advise_cb;
  return init_view(v, cb, budget_gib, n_layer, n_expert, batch_tok, k, err);
}

bool StaticPlacement::init_view(const ReaderView& aff, const Codebook& cb, double budget_gib,
                                uint32_t n_layer, uint32_t n_expert, uint32_t batch_tok,
                                uint32_t k, std::string* err) {
  if (!aff.layers || aff.n_layer < n_layer || aff.fd < 0 || !aff.expert_offset) {
    if (err) *err = "invalid ReaderView";
    return false;
  }
  layers_.assign(aff.layers, aff.layers + n_layer);
  cb_ = cb;
  n_layer_ = n_layer;
  n_expert_ = n_expert;
  device_of_.assign((size_t)n_layer * n_expert, -1);
  offset_of_.assign((size_t)n_layer * n_expert, 0);
  stats_.total_experts = (uint64_t)n_layer * n_expert;
  if (!vram_elastic_configured_) {
    if (const char* ev = std::getenv("AFF_VRAM_ELASTIC"); ev && *ev && std::strcmp(ev, "0") != 0) {
      size_t seg_mib = 512;
      if (const char* sm = std::getenv("AFF_VRAM_SEGMENT_MIB"); sm && *sm) {
        const long long v = std::atoll(sm);
        if (v > 0) seg_mib = (size_t)v;
      }
      set_vram_elastic(true, seg_mib);
    }
  }

  const auto t_start = std::chrono::steady_clock::now();
  if (devs_.empty()) devs_ = gfx12_devices();
  if (devs_.empty()) {
    if (err) *err = "no gfx12 device — expert cache disabled, CPU only";
    return false;
  }
  if (devs_.size() > kMaxRanks) {
    aff::ui::err("found %zu supported GPUs; this build's tables hold %zu. Ignoring the rest — set "
                 "HIP_VISIBLE_DEVICES to choose which.\n", devs_.size(), kMaxRanks);
    devs_.resize(kMaxRanks);
  }

  if (n_layer > Impl::kEvSlots) {
    if (err) *err = "model has " + std::to_string(n_layer) + " layers; the hybrid stream's event "
                    "rings hold " + std::to_string(Impl::kEvSlots) + ". Raise kEvSlots.";
    return false;
  }

  const AffLayerDesc& L0 = layers_[0];

  // Metadata-only pre-init (budget_gib < 0): populate layer shard layouts & wire format so
  // AFF_FAST_STARTUP=1 can load HostExpertPool first (single disk read) and then call init_view
  // normally to size VRAM identically and upload via batched async dual-PCIe SDMA.
  const bool meta_only = (budget_gib < 0.0);
  if (!meta_only) {
    impl_ = new Impl();
    impl_->stride = L0.stride;
  }

  const uint32_t hidden = (uint32_t)L0.gate.cols;
  const uint32_t inter = (uint32_t)L0.gate.rows;

  if (devs_.size() > 1 &&
      expert_shard_layout(L0, (uint32_t)devs_.size(), &shard_)) {
    tp_parts_ = (uint32_t)devs_.size();
  } else {
    shard_ = ExpertShardLayout{};
    tp_parts_ = 1;
  }

  layer_shards_.resize(n_layer);
  layer_cls_.assign(n_layer, 0u);
  cls_stride_.clear();
  cls_shadow_.clear();
  min_slot_stride_ = 0;
  max_slot_stride_ = 0;
  max_disk_stride_ = 0;
  uint32_t max_inter_shard = inter;
  for (uint32_t l = 0; l < n_layer; ++l) {
    max_disk_stride_ = std::max(max_disk_stride_, layers_[l].stride);
    if (tp_parts_ > 1) {
      if (!expert_shard_layout(layers_[l], tp_parts_, &layer_shards_[l])) {
        if (err) *err = "expert_shard_layout failed for layer " + std::to_string(l);
        delete impl_; impl_ = nullptr;
        return false;
      }
      max_inter_shard = std::max(max_inter_shard, layer_shards_[l].rows[0]);
    } else {
      layer_shards_[l] = ExpertShardLayout{};
    }
    const uint64_t ss_l = (tp_parts_ > 1) ? layer_shards_[l].stride : layers_[l].stride;
    max_slot_stride_ = std::max(max_slot_stride_, ss_l);
    uint32_t cls = UINT32_MAX;
    for (uint32_t c = 0; c < cls_stride_.size(); ++c) {
      if (cls_stride_[c] == ss_l) { cls = c; break; }
    }
    if (cls == UINT32_MAX) {
      cls = (uint32_t)cls_stride_.size();
      cls_stride_.push_back(ss_l);
    }
    layer_cls_[l] = cls;
  }
  min_slot_stride_ =
      cls_stride_.empty() ? 0ull : *std::min_element(cls_stride_.begin(), cls_stride_.end());
  n_cls_ = std::max<uint32_t>(1u, (uint32_t)cls_stride_.size());
  if (meta_only) {
    bool has_q2_m = false, has_mxfp4_m = false;
    uint32_t q2_wq = (uint32_t)layers_[0].gate.quant;
    for (uint32_t l = 0; l < n_layer; ++l) {
      const AffLayerDesc& L = layers_[l];
      const uint32_t qs[3] = {(uint32_t)L.gate.quant, (uint32_t)L.up.quant, (uint32_t)L.down.quant};
      for (uint32_t q : qs) {
        if (q == (uint32_t)AFF_Q2P875 || q == (uint32_t)AFF_Q2P875_Q4) {
          if (!has_q2_m || q == (uint32_t)AFF_Q2P875_Q4) q2_wq = q;
          has_q2_m = true;
        } else if (q == (uint32_t)AFF_MXFP4) {
          has_mxfp4_m = true;
        }
      }
    }
    const uint32_t wire_m = has_q2_m
        ? aff::expert_wire_format_for_quant(q2_wq)
        : aff::expert_wire_format_for_quant(has_mxfp4_m ? (uint32_t)AFF_MXFP4 : (uint32_t)layers_[0].gate.quant);
    if (has_q2_m || aff::expert_wire_format() == 0u) aff::expert_set_wire_format(wire_m);
    if (has_q2_m && q2_wq == (uint32_t)AFF_Q2P875_Q4) {
      (void)aff::expert_q2_preshuffle_enabled();
      (void)aff::expert_q2_direct_b_enabled();
    }
    if (has_mxfp4_m) {
      (void)aff::expert_mxfp4_preshuffle_enabled();
      (void)aff::expert_mxfp4_ps_direct_b_enabled();
    }
    if (!has_q2_m && has_mxfp4_m) {
      if (const char* hr = std::getenv("AFF_HADAMARD_ROT"); hr && *hr && std::strcmp(hr, "0") != 0)
        unsetenv("AFF_HADAMARD_ROT");
    }
    meta_prepped_ = true;
    return true;
  }
  Impl& I = *impl_;
  if (n_cls_ == 1u) {
    cls_shadow_.assign(1u, shadow_slots_);
  } else if (shadow_slots_ == 0u) {
    cls_shadow_.assign(n_cls_, 0u);
  } else {
    std::vector<uint32_t> layer_cnt(n_cls_, 0u);
    for (uint32_t l = 0; l < n_layer; ++l) ++layer_cnt[layer_cls_[l]];
    uint32_t active_cls = 0u;
    for (uint32_t c = 0; c < n_cls_; ++c) {
      if (layer_cnt[c] > 0u) ++active_cls;
    }
    if (active_cls == 0u) {
      cls_shadow_.assign(n_cls_, 0u);
    } else {
      const uint32_t min_per_cls = std::min<uint32_t>(
          std::max<uint32_t>(ecfg_.moves_per_tick + 2u, 10u), shadow_slots_ / active_cls);
      cls_shadow_.assign(n_cls_, 0u);
      std::vector<uint8_t> fixed(n_cls_, 0u);
      uint32_t rem = shadow_slots_;
      uint32_t active_layers = n_layer;
      for (uint32_t c = 0; c < n_cls_; ++c) {
        if (layer_cnt[c] == 0u) fixed[c] = 1u;
      }
      // Water-filling: pin classes whose proportional share falls below min_per_cls, then
      // distribute remaining shadow slots proportionally to layer count via largest-remainder.
      for (;;) {
        bool any_clamped = false;
        for (uint32_t c = 0; c < n_cls_; ++c) {
          if (fixed[c]) continue;
          if (active_layers == 0u ||
              (uint64_t)rem * layer_cnt[c] < (uint64_t)min_per_cls * active_layers) {
            cls_shadow_[c] = min_per_cls;
            rem -= min_per_cls;
            active_layers -= layer_cnt[c];
            fixed[c] = 1u;
            any_clamped = true;
          }
        }
        if (!any_clamped) break;
      }
      struct Rem { uint32_t c; uint64_t num; };
      std::vector<Rem> rems;
      uint32_t sum_unfixed = 0u;
      for (uint32_t c = 0; c < n_cls_; ++c) {
        if (fixed[c]) continue;
        if (active_layers > 0u) {
          const uint64_t prod = (uint64_t)rem * layer_cnt[c];
          const uint32_t q = (uint32_t)(prod / active_layers);
          cls_shadow_[c] = q;
          sum_unfixed += q;
          rems.push_back({c, prod % active_layers});
        }
      }
      uint32_t left = (rem > sum_unfixed) ? (rem - sum_unfixed) : 0u;
      std::sort(rems.begin(), rems.end(), [&](const Rem& a, const Rem& b) {
        if (a.num != b.num) return a.num > b.num;
        if (layer_cnt[a.c] != layer_cnt[b.c]) return layer_cnt[a.c] > layer_cnt[b.c];
        return a.c < b.c;
      });
      for (size_t i = 0; i < rems.size() && left > 0u; ++i, --left) {
        ++cls_shadow_[rems[i].c];
      }
    }
  }

  // ---- the batched routed arena comes FIRST, and it is allocated rather than estimated ---------
  //
  // Placement is greedy: it takes free VRAM minus a constant, so everything allocated after it lives
  // on that constant — and the routed arena, the only such thing, scales with the prefill chunk.
  // Three estimates failed before this: a flat constant, the constant plus a measured split share
  // (how the cards split is a property of where placement put each expert, not of the model), and
  // the constant plus the provable bound (grow_w8a8 reallocates per layer as `taken` climbs, so the
  // peak is the final size plus what the freed predecessors fragmented). All three surfaced as
  // hipErrorOutOfMemory from an unrelated launch much later, because a failed hipMalloc only sets
  // the sticky error and this path declines the work.
  //
  // So: allocate the worst case here, once, before anyone measures free VRAM. `taken <= nb_tok*k`
  // because a token has k picks and each lands on one card. Exact cap over the sharded intermediate
  // width avoids both the 1.5x over-reserve and mid-run ArenaGrow syncs.
  if (batch_tok && k) {
    const uint64_t bound = (uint64_t)batch_tok * k;
    const uint32_t inter_shard = (tp_parts_ > 1) ? max_inter_shard : inter;
    uint32_t n_tiles_init = 0;
    if (moe_bucket_caps_enabled()) {
      uint32_t gcap[8] = {};
      const bool hyb128 = hybrid_tile128_enabled();
      const bool res128 = res_tile128_enabled() && (batch_tok >= sp_res_tile128_min());
      n_tiles_init = aff::moe_plan_bucket_caps(batch_tok, k, n_expert, hyb128, gcap, res128);
      if (res128) {
        const uint32_t n_tiles_64 =
            aff::moe_plan_bucket_caps(batch_tok, k, n_expert, hyb128, gcap, false);
        if (n_tiles_64 > n_tiles_init) n_tiles_init = n_tiles_64;
      }
    } else {
      n_tiles_init = (uint32_t)std::max<uint64_t>(
          bound, 8ull * aff::moe_plan_tile_cap(batch_tok, k, n_expert));
    }
    impl_->ev_hot_sync.resize(devs_.size(), nullptr);
    for (size_t i = 0; i < devs_.size(); ++i) {
      AFF_HIP_CHECK(aff_set_device_force(devs_[i]));
      aff::aff_hip_apply_device_spin_flag(devs_[i]);
      (void)hipEventCreateWithFlags(&impl_->ev_hot_sync[i], hipEventDisableTiming);
      if (!grow_w8a8(i, (uint32_t)bound, n_tiles_init, batch_tok, hidden, inter_shard, batch_tok,
                     /*exact_cap=*/true, /*need_bpin=*/false)) {
        if (err) *err = "no VRAM for the batched routed arena at this prefill chunk";
        free_batch_arenas();
        delete impl_; impl_ = nullptr;
        return false;
      }
    }
  }

  // How many experts fit per card, after leaving room for activations and scratch.
  //
  // PER CARD, not the minimum across cards. The cards are not symmetric: with `--tp-dense 1` the
  // whole dense set lives on card 0 and card 1 holds nothing but experts, so taking the minimum
  // sizes both slabs to the smaller card and leaves gigabytes of card 1 — hundreds of experts —
  // allocated and unused.

  pref_cap_ = 0;
  if (const char* pr = std::getenv("AFF_PREFETCH_RING"); pr && *pr) {
    const int want_pref = std::atoi(pr);
    if (want_pref > 0 && tp_parts_ > 1 && route_tag_ != 'S' &&
        (uint64_t)n_layer * n_expert > 512u) {
      pref_cap_ = std::min<uint32_t>((uint32_t)want_pref, 64u);
      for (size_t i = 0; i < devs_.size() && i < 8; ++i) {
        AFF_HIP_CHECK(aff_set_device_force(devs_[i]));
        if (hipMalloc((void**)&d_pref_slab_[i], (size_t)pref_cap_ * max_slot_stride_) != hipSuccess ||
            hipMalloc((void**)&d_pref_src_[i], (size_t)pref_cap_ * sizeof(uint8_t*)) != hipSuccess) {
          pref_cap_ = 0;
          break;
        }
      }
      if (pref_cap_)
        aff::ui::err("prefetch ring: %u slots/card (%.1f MiB/card) allocated on hybrid stream\n",
                     pref_cap_, (double)pref_cap_ * (double)max_slot_stride_ / 1048576.0);
    }
  }
  if (pref_cap_ == 0 && tp_parts_ > 1 && route_tag_ != 'S') {
    for (size_t i = 0; i < devs_.size() && i < 8; ++i) {
      if (d_pref_src_[i]) continue;
      if (aff_set_device_force(devs_[i]) == hipSuccess) {
        if (hipMalloc((void**)&d_pref_src_[i], size_t{128} * sizeof(uint8_t*)) != hipSuccess) {
          d_pref_src_[i] = nullptr;
          (void)hipGetLastError();
        }
      } else {
        (void)hipGetLastError();
      }
    }
  }

  // ---- the wire format, latched from the container before any expert kernel runs ---------------
  //
  // Scan all layers: a container may mix Q2 (e.g. Q2P875_Q4) and MXFP4 across layers, or contain
  // pure MXFP4 (no Q2 codebook).
  bool has_q2 = false;
  bool has_mxfp4 = false;
  uint32_t q2_wire_quant = (uint32_t)layers_[0].gate.quant;
  for (uint32_t l = 0; l < n_layer; ++l) {
    const AffLayerDesc& L = layers_[l];
    const uint32_t qs[3] = {(uint32_t)L.gate.quant, (uint32_t)L.up.quant, (uint32_t)L.down.quant};
    for (uint32_t q : qs) {
      if (q == (uint32_t)AFF_Q2P875 || q == (uint32_t)AFF_Q2P875_Q4) {
        if (!has_q2 || q == (uint32_t)AFF_Q2P875_Q4) q2_wire_quant = q;
        has_q2 = true;
      } else if (q == (uint32_t)AFF_MXFP4) {
        has_mxfp4 = true;
      }
    }
  }
  const uint32_t wire = has_q2
      ? aff::expert_wire_format_for_quant(q2_wire_quant)
      : aff::expert_wire_format_for_quant(has_mxfp4 ? (uint32_t)AFF_MXFP4 : (uint32_t)layers_[0].gate.quant);
  if (has_q2 || aff::expert_wire_format() == 0u) {
    aff::expert_set_wire_format(wire);
  }
  if (has_q2 && q2_wire_quant == (uint32_t)AFF_Q2P875_Q4) {
    (void)aff::expert_q2_preshuffle_enabled();
    (void)aff::expert_q2_direct_b_enabled();
  }
  if (has_mxfp4) {
    (void)aff::expert_mxfp4_preshuffle_enabled();
    (void)aff::expert_mxfp4_ps_direct_b_enabled();
  }
  if (!has_q2 && has_mxfp4) {
    if (const char* hr = std::getenv("AFF_HADAMARD_ROT"); hr && *hr && std::strcmp(hr, "0") != 0) {
      unsetenv("AFF_HADAMARD_ROT");
    }
  }
  std::vector<uint32_t> cb_packed;
  if (cb_.pair == 4 && !cb_.v.empty()) cb_packed = pack_codebook_e4m3_quads(cb_);
  const void* cb_src = cb_.pair == 4 ? (const void*)cb_packed.data() : (const void*)cb_.v.data();
  const size_t cb_bytes = cb_.pair == 4 ? cb_packed.size() * 4 : cb_.v.size() * 4;
  if (has_q2 && !cb_bytes) {
    if (err) *err = "container codebook is empty";
    free_batch_arenas();
    delete impl_; impl_ = nullptr;
    return false;
  }

  // The decode kernel's precondition, checked once, loudly. e4m3_decode_norm drops the subnormal
  // branch because project_codebook_e4m3 clamps every entry to [2^-6, 1.875] — stored exponent
  // 1..7 — which is also what lets the block scale be an ADD to that field. A table that violated
  // it would decode to 2^-7 * 1.MMM instead of MMM * 2^-9: a wrong number, not a NaN, and nothing
  // downstream would notice. 8192 bytes, once, at load.
  if (has_q2 && cb_.pair == 4) {
    for (size_t i = 0; i < cb_packed.size(); ++i) {
      const uint32_t q = cb_packed[i];
      for (int k = 0; k < 4; ++k) {
        const uint32_t ex = ((q >> (8 * k)) >> 3) & 0x0Fu;
        if (ex == 0u || ex > 7u) {
          if (err) *err = "codebook entry " + std::to_string(i) + " byte " + std::to_string(k) +
                          " has E4M3 exponent " + std::to_string(ex) +
                          ", outside the 1..7 the expert decode assumes";
          free_batch_arenas();
          delete impl_; impl_ = nullptr;
          return false;
        }
      }
    }
  }

  uint64_t shadow_bytes_total = 0;
  for (uint32_t c = 0; c < n_cls_; ++c)
    shadow_bytes_total += (uint64_t)cls_shadow_[c] * cls_stride_[c];

  std::vector<uint64_t> cap_bytes(devs_.size(), 0);
  std::vector<uint64_t> per_gpu(devs_.size(), 0);
  startup_reserve_bytes_.assign(devs_.size(), 0);
  full_slots_.assign(devs_.size(), 0);
  active_slots_.assign(devs_.size(), 0);
  slab_full_bytes_.assign(devs_.size(), 0);
  bonus_full_bytes_.assign(devs_.size(), 0);
  full_bytes_.assign(devs_.size(), 0);
  uint64_t shared_cap_bytes = UINT64_MAX;
  for (size_t i = 0; i < devs_.size(); ++i) {
    AFF_HIP_CHECK(aff_set_device_force(devs_[i]));
    size_t freeb = 0, totalb = 0;
    // Driver counter, not hipMemGetInfo alone: see hip_free_vram_checked. HIP over-reports free
    // VRAM by ~350 MiB a card here, which is the same order as the KV growth this reserve pays for.
    if (!hip_free_vram_checked(devs_[i], (uint64_t*)&freeb, (uint64_t*)&totalb))
      AFF_HIP_CHECK(hipMemGetInfo(&freeb, &totalb));
    const uint64_t want = (uint64_t)(budget_gib * 1073741824.0);
    constexpr double kDriverHeadroomFrac = 0.008;
    const uint64_t keep = headroom_mib_ > 0.0 ? (uint64_t)(headroom_mib_ * 1048576.0)
                                              : (uint64_t)((double)totalb * kDriverHeadroomFrac);
    startup_reserve_bytes_[i] = keep;
    const uint32_t ps_want =
        (pref_cap_ == 0u && sp_prefill_stager_enabled() && route_tag_ != 'S' && tp_parts_ > 1 &&
         (uint64_t)n_layer * n_expert > 512u)
            ? sp_prefill_stage_slots()
            : 0u;
    const uint64_t engine_after = shadow_bytes_total + (uint64_t)ps_want * max_slot_stride_ +
                                  (uint64_t)cb_bytes + 4096;
    const uint64_t want_i =
        (i < 8 && card_cap_gib_[i] >= 0.0) ? (uint64_t)(card_cap_gib_[i] * 1073741824.0) : want;
    const uint64_t avail = freeb > keep + engine_after ? freeb - keep - engine_after : 0;
    cap_bytes[i] = std::min<uint64_t>(want_i, avail);
    per_gpu[i] = max_slot_stride_ > 0 ? cap_bytes[i] / max_slot_stride_ : 0;
    size_t hip_freeb = 0, hip_totalb = 0;
    (void)hipMemGetInfo(&hip_freeb, &hip_totalb);
    aff::ui::err("placement sizing: card %zu free %.0f MiB (HIP %.0f MiB), reserve %.0f MiB + "
                 "engine-after %.0f MiB (shadow %.0f MiB, codebook %.1f MiB) -> cap %.0f MiB\n",
                 i, (double)freeb / 1048576.0, (double)hip_freeb / 1048576.0,
                 (double)keep / 1048576.0, (double)engine_after / 1048576.0,
                 (double)shadow_bytes_total / 1048576.0, (double)cb_bytes / 1048576.0,
                 (double)cap_bytes[i] / 1048576.0);
    if (tp_parts_ > 1) shared_cap_bytes = i ? std::min(shared_cap_bytes, cap_bytes[i]) : cap_bytes[i];
  }

  // Rank experts by the container's popularity profile, hottest first.
  const float* prof = aff.profile;
  std::vector<uint32_t> order((size_t)n_layer * n_expert);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    const bool ma = is_v41_massive_expert(n_layer, n_expert, a);
    const bool mb = is_v41_massive_expert(n_layer, n_expert, b);
    if (ma != mb) return ma > mb;
    if (prof && prof[a] != prof[b]) return prof[a] > prof[b];
    const uint32_t ea = a % n_expert;
    const uint32_t eb = b % n_expert;
    if (ea != eb) return ea < eb;
    return a < b;
  });

  // Popularity-first greedy sizing across classes (K == 1 uses identical capacity to v6.5.0).
  std::vector<std::vector<uint64_t>> cls_res_slots(devs_.size(), std::vector<uint64_t>(n_cls_, 0));
  std::vector<std::pair<uint32_t, std::pair<size_t, uint64_t>>> jobs;   // idx -> (dev, class-local slot)
  jobs.reserve(order.size());
  std::vector<uint8_t> shared_taken(order.size(), 0u);
  const uint64_t min_cls_stride = min_slot_stride_;
  uint64_t shared_used_bytes = 0;

  if (tp_parts_ > 1) {
    for (uint64_t k = 0; k < order.size(); ++k) {
      if (shared_used_bytes + min_cls_stride > shared_cap_bytes) break;
      const uint32_t idx = order[k];
      const uint32_t c = layer_cls_[idx / n_expert];
      const uint64_t ss = cls_stride_[c];
      if (shared_used_bytes + ss > shared_cap_bytes) continue;
      shared_used_bytes += ss;
      const uint64_t slot_base_c = vram_elastic_ ? (uint64_t)cls_shadow_[c] : 0ull;
      const uint64_t slot = slot_base_c + cls_res_slots[0][c];
      for (size_t d = 0; d < devs_.size(); ++d) cls_res_slots[d][c]++;
      shared_taken[idx] = 1u;
      jobs.push_back({idx, {0, slot}});
    }
    for (size_t d = 0; d < devs_.size(); ++d) {
      per_gpu[d] = 0;
      for (uint32_t c = 0; c < n_cls_; ++c) per_gpu[d] += cls_res_slots[d][c];
    }
  } else {
    std::vector<uint64_t> rem_bytes = cap_bytes;
    size_t rr = 0;
    for (uint64_t k = 0; k < order.size(); ++k) {
      bool any_min = false;
      for (uint64_t rb : rem_bytes) {
        if (rb >= min_cls_stride) { any_min = true; break; }
      }
      if (!any_min) break;
      const uint32_t idx = order[k];
      const uint32_t c = layer_cls_[idx / n_expert];
      const uint64_t ss = cls_stride_[c];
      size_t tries = 0;
      while (rem_bytes[rr] < ss && tries < devs_.size()) {
        rr = (rr + 1) % devs_.size();
        ++tries;
      }
      if (tries == devs_.size()) continue;
      rem_bytes[rr] -= ss;
      const uint64_t slot_base_c = vram_elastic_ ? (uint64_t)cls_shadow_[c] : 0ull;
      const uint64_t slot = slot_base_c + cls_res_slots[rr][c]++;
      shared_taken[idx] = 1u;
      jobs.push_back({idx, {rr, slot}});
      rr = (rr + 1) % devs_.size();
    }
    for (size_t d = 0; d < devs_.size(); ++d) {
      per_gpu[d] = 0;
      for (uint32_t c = 0; c < n_cls_; ++c) per_gpu[d] += cls_res_slots[d][c];
    }
  }

  const uint64_t n_resident = jobs.size();
  const uint64_t total_slots = n_resident;
  if (tp_parts_ > 1 && n_resident > 0) {
    aff::ui::err("routed experts: %u-way shards, gate/up %u of %u rows, down %u of %u cols, "
                 "%.2f MiB max shard (%u size class%s), %llu experts a card\n",
                 tp_parts_, shard_.rows[0], (unsigned)layers_[0].gate.rows, shard_.cols[2],
                 (unsigned)layers_[0].down.cols, max_slot_stride_ / 1048576.0,
                 n_cls_, n_cls_ == 1u ? "" : "es",
                 (unsigned long long)total_slots);
  }

  if (total_slots == 0) {
    if (err) *err = "no VRAM available for the expert cache";
    free_batch_arenas();
    delete impl_; impl_ = nullptr;
    return false;
  }

  cls_base_.assign(devs_.size(), std::vector<uint64_t>(n_cls_, 0ull));
  cls_full_slots_.assign(devs_.size(), std::vector<uint64_t>(n_cls_, 0ull));
  cls_active_slots_.assign(devs_.size(), std::vector<uint64_t>(n_cls_, 0ull));
  bonus_cls_base_.assign(devs_.size(), std::vector<uint64_t>(n_cls_, 0ull));
  bonus_cls_full_slots_.assign(devs_.size(), std::vector<uint64_t>(n_cls_, 0ull));
  elastic_evicted_cls_.assign(n_cls_, {});

  I.slab.assign(devs_.size(), nullptr);
  I.slab_span.resize(devs_.size());
  I.bonus_slab.assign(devs_.size(), nullptr);
  I.bonus_span.resize(devs_.size());
  I.bonus_slots.assign(devs_.size(), 0);
  I.bonus_cls_slots.assign(devs_.size(), std::vector<uint64_t>(n_cls_, 0ull));
  I.bonus_owner.assign(devs_.size(), std::vector<std::vector<uint32_t>>(n_cls_));
  I.bonus_busy.assign(devs_.size(), std::vector<std::vector<uint8_t>>(n_cls_));
  I.free_bonus.assign(devs_.size(), std::vector<std::vector<uint64_t>>(n_cls_));
  I.free_slab_cls.assign(n_cls_, {});
  I.bonus_evict_heat.assign(devs_.size() * n_cls_, 0.0f);
  I.bonus_evict_want.assign(devs_.size() * n_cls_, 0u);
  bonus_off_.assign(devs_.size() * order.size(), UINT64_MAX);
  I.d_cb.assign(devs_.size(), nullptr);
  slab_alloc_bytes_.clear();

  const bool bonus_slab_on = AFF_CACHED_ENV_BOOL(bonus_slab, env_default_on("AFF_BONUS_SLAB"));
  bonus_ep_full_mode_ =
      bonus_slab_on && sp_bonus_ep_full_enabled() && (tp_parts_ == 2u) && (devs_.size() == 2u);
  bonus_ep_owner_.assign(order.size(), -1);
  std::vector<std::vector<uint32_t>> bonus_items(devs_.size());

  for (size_t i = 0; i < devs_.size(); ++i) {
    AFF_HIP_CHECK(aff_set_device_force(devs_[i]));
    uint64_t cur_off = 0;
    uint64_t alloc_slots = 0;
    for (uint32_t c = 0; c < n_cls_; ++c) {
      const uint64_t cls_slots = cls_res_slots[i][c] + cls_shadow_[c];
      cls_base_[i][c] = cur_off;
      cls_full_slots_[i][c] = cls_slots;
      cls_active_slots_[i][c] = cls_slots;
      cur_off += cls_slots * cls_stride_[c];
      alloc_slots += cls_slots;
    }
    const uint64_t slab_bytes = cur_off + 4096;
    if (vram_elastic_) {
      std::string verr;
      if (!I.slab_span[i].reserve(devs_[i], slab_bytes, &verr) ||
          !I.slab_span[i].commit_segments(slab_bytes, vram_segment_bytes_, nullptr, &verr)) {
        if (err) *err = "vram-elastic slab alloc failed on dev " + std::to_string(devs_[i]) + ": " + verr;
        free_batch_arenas();
        delete impl_; impl_ = nullptr;
        return false;
      }
      I.slab[i] = static_cast<uint8_t*>(I.slab_span[i].ptr());
      const uint64_t committed_b = I.slab_span[i].committed();
      slab_alloc_bytes_.push_back(committed_b);
      slab_full_bytes_[i] = committed_b;
      full_slots_[i] = alloc_slots;
      active_slots_[i] = alloc_slots;
    } else {
      AFF_HIP_CHECK(hipMalloc(&I.slab[i], slab_bytes));
      slab_alloc_bytes_.push_back(slab_bytes);   // amdnas-fixes weight-verify
      slab_full_bytes_[i] = slab_bytes;
      full_slots_[i] = alloc_slots;
      active_slots_[i] = alloc_slots;
    }
    if (cb_bytes > 0) {
      AFF_HIP_CHECK(hipMalloc(&I.d_cb[i], cb_bytes));
      cb_bytes_ = cb_bytes;
      AFF_HIP_CHECK(hipMemcpy(I.d_cb[i], cb_src, cb_bytes, hipMemcpyHostToDevice));
    }
    if (bonus_slab_on && tp_parts_ > 1 && cap_bytes[i] > shared_used_bytes &&
        n_resident < order.size()) {
      const uint64_t bonus_budget = cap_bytes[i] - shared_used_bytes;
      const uint64_t mult = bonus_ep_full_mode_ ? 2ull : 1ull;
      std::vector<uint64_t> b_cls_cnt(n_cls_, 0ull);
      uint64_t b_used = 0;
      for (uint64_t k = 0; k < order.size(); ++k) {
        if (b_used + min_cls_stride * mult > bonus_budget) break;
        const uint32_t idx = order[k];
        if (shared_taken[idx]) continue;
        if (bonus_ep_full_mode_ && bonus_ep_owner_[idx] >= 0) continue;
        const uint32_t c = layer_cls_[idx / n_expert];
        const uint64_t ss = cls_stride_[c] * mult;
        if (b_used + ss > bonus_budget) continue;
        b_used += ss;
        b_cls_cnt[c]++;
        if (bonus_ep_full_mode_) bonus_ep_owner_[idx] = (int8_t)i;
        bonus_items[i].push_back(idx);
      }
      if (!bonus_items[i].empty()) {
        const uint64_t bslots = bonus_items[i].size();
        const uint64_t bwant = b_used + 4096;
        uint64_t boff = 0;
        auto init_bonus_meta = [&] {
          I.bonus_slots[i] = bslots;
          for (uint32_t c = 0; c < n_cls_; ++c) {
            bonus_cls_base_[i][c] = boff;
            bonus_cls_full_slots_[i][c] = b_cls_cnt[c];
            I.bonus_cls_slots[i][c] = b_cls_cnt[c];
            I.bonus_owner[i][c].assign(b_cls_cnt[c], UINT32_MAX);
            I.bonus_busy[i][c].assign(b_cls_cnt[c], 0u);
            boff += b_cls_cnt[c] * cls_stride_[c] * mult;
          }
        };
        auto clear_ep_items = [&] {
          if (bonus_ep_full_mode_) {
            for (uint32_t bidx : bonus_items[i]) {
              if (bidx < bonus_ep_owner_.size() && bonus_ep_owner_[bidx] == (int8_t)i)
                bonus_ep_owner_[bidx] = -1;
            }
          }
          bonus_items[i].clear();
        };
        if (vram_elastic_) {
          std::string berr;
          if (I.bonus_span[i].reserve(devs_[i], bwant, &berr) &&
              I.bonus_span[i].commit_segments(bwant, vram_segment_bytes_, nullptr, &berr)) {
            I.bonus_slab[i] = static_cast<uint8_t*>(I.bonus_span[i].ptr());
            init_bonus_meta();
            bonus_full_bytes_[i] = I.bonus_span[i].committed();
            aff::ui::err("bonus slab (%selastic): card %zu holds %llu %s (%.1f MiB)\n",
                         bonus_ep_full_mode_ ? "EP-full, " : "", i, (unsigned long long)bslots,
                         bonus_ep_full_mode_ ? "full 2-shard experts" : "asymmetric extra expert shards",
                         (double)b_used / 1048576.0);
          } else {
            I.bonus_span[i].release();
            I.bonus_slab[i] = nullptr;
            clear_ep_items();
          }
        } else if (hipMalloc(&I.bonus_slab[i], bwant) == hipSuccess) {
          init_bonus_meta();
          bonus_full_bytes_[i] = bwant;
          aff::ui::err("bonus slab%s: card %zu holds %llu %s (%.1f MiB)\n",
                       bonus_ep_full_mode_ ? " (EP-full)" : "", i, (unsigned long long)bslots,
                       bonus_ep_full_mode_ ? "full 2-shard experts" : "asymmetric extra expert shards",
                       (double)b_used / 1048576.0);
        } else {
          (void)hipGetLastError();
          I.bonus_slab[i] = nullptr;
          clear_ep_items();
        }
      }
    }
    full_bytes_[i] = slab_full_bytes_[i] + bonus_full_bytes_[i];
  }
  {
    // The slabs exist, so a resident expert's address is now computable. Pooled ones are still 0
    // until set_host_pool runs; publish_all() there fills them in.
    std::string perr;
    if (!plc_alloc(&perr)) {
      aff::ui::err("fatal: %s\n", perr.c_str());
      return false;
    }
  }

  // Upload, pipelined. Reader threads pread an expert into a pinned staging buffer and hand it to an
  // async H2D on their own stream, so the disk stays at depth and PCIe overlaps it. The floor is the
  // disk, which is an order of magnitude slower than the bus.
  {
    const int kReaders = 8;
    const bool tr = aff::expert_planes_are_colgroup_major();

    std::vector<std::pair<uint32_t, std::pair<size_t, uint64_t>>> bjobs;  // idx -> (dev, bslot_in_cls)
    for (size_t d = 0; d < devs_.size(); ++d) {
      std::vector<uint64_t> next_b(n_cls_, 0ull);
      for (uint32_t idx : bonus_items[d]) {
        const uint32_t c = layer_cls_[idx / n_expert];
        bjobs.push_back({idx, {d, next_b[c]++}});
      }
    }

    std::atomic<size_t> cursor{0}, bcursor{0};
    const size_t tp2_check = 0;
    std::atomic<size_t> tp2_bad{0}, tp2_seen{0};
    // The load loop used to (void)-cast every HIP return. That is the exact shape of the failure
    // that cost this project the most time: with the slab sized to nearly all of the card, the
    // FIRST thing to fail is not the slab's own hipMalloc but one of these — a reader's stream,
    // its pinned buffer, or a copy — and a swallowed failure here leaves the slot holding whatever
    // the allocator had there before. No crash: fluent token soup, wrong expert weights, DSpark
    // acceptance pinned at 0.0%. So every return is counted, the first message is kept, and any
    // failure is FATAL after the join. AFF_SLAB_VERIFY=N additionally reads every Nth expert back
    // off the card and memcmps it against the pinned source it was copied from — that is the
    // decisive test between "the bytes never arrived" and "the bytes are there but read wrong".
    std::atomic<size_t> hip_errs{0};
    std::atomic<size_t> vrf_n{0}, vrf_bad{0};
    std::mutex err_mu;
    std::string first_err;
    auto note = [&](hipError_t e, const char* what, size_t dev, uint64_t slot) {
      if (e == hipSuccess) return;
      if (!hip_errs.fetch_add(1)) {
        std::lock_guard<std::mutex> g(err_mu);
        first_err = std::string(what) + ": " + hipGetErrorString(e) + " (dev " +
                    std::to_string(dev) + ", slot " + std::to_string(slot) + ")";
      }
    };
    size_t verify_every = 0;
    if (const char* v = getenv("AFF_SLAB_VERIFY")) verify_every = (size_t)atoll(v);

    // A5 (`AFF_FAST_STARTUP=1`): if HostExpertPool was already loaded into RAM before init_view,
    // register it once (after VRAM slab sizing!) and upload every main + bonus slab via batched
    // async dual-PCIe SDMA directly from RAM without re-reading the .aff container off disk.
    bool uploaded_from_pool = false;
    if (has_preloaded_pool_ && sp_fast_startup_enabled() && preloaded_pool_view_.base &&
        preloaded_pool_view_.bytes > 0) {
      pool_view_ = preloaded_pool_view_;
      bool all_present = true;
      for (const auto& jb : jobs) {
        if (!pool_resident(jb.first / n_expert, jb.first % n_expert)) { all_present = false; break; }
      }
      for (size_t bj = 0; bj < bjobs.size() && all_present; ++bj) {
        if (!pool_resident(bjobs[bj].first / n_expert, bjobs[bj].first % n_expert)) {
          all_present = false;
          break;
        }
      }
      if (all_present) {
        constexpr size_t kPinChunk = kHipPinChunkBytes;
        std::vector<void*> reg_chunks;
        bool reg_ok = true;
        for (size_t off = 0; off < pool_view_.bytes; ) {
          uint8_t* const cptr = const_cast<uint8_t*>(pool_view_.base) + off;
          const size_t to_gib = kPinChunk - ((uintptr_t)cptr & (kPinChunk - 1u));
          const size_t cur = std::min(pool_view_.bytes - off, to_gib);
          const hipError_t rerr = hipHostRegister(cptr, cur, hipHostRegisterDefault);
          if (rerr != hipSuccess) {
            (void)hipGetLastError();
            unregister_host_chunks(reg_chunks);
            reg_ok = false;
            break;
          }
          reg_chunks.push_back(cptr);
          off += cur;
        }
        if (reg_ok) {
          I.pool_reg_chunks = std::move(reg_chunks);
          pool_registered_ = true;
          const auto t_sdma0 = std::chrono::steady_clock::now();
          std::vector<std::thread> sdma_th;
          sdma_th.reserve(devs_.size());
          for (size_t p = 0; p < devs_.size(); ++p) {
            sdma_th.emplace_back([&, p] {
              pin_feeder_numa0();
              hipStream_t st_p = nullptr;
              note(aff_set_device_force(devs_[p]), "hipSetDevice(sdma)", p, 0);
              note(hipStreamCreateWithFlags(&st_p, hipStreamNonBlocking),
                   "hipStreamCreateWithFlags(sdma)", p, 0);
              std::vector<uint8_t> vrf;
              uint32_t batch_cnt = 0;
              constexpr uint32_t kBatchSync = 64u;
              for (size_t j = 0; j < jobs.size(); ++j) {
                const uint32_t idx = jobs[j].first;
                const size_t d = jobs[j].second.first;
                const uint64_t slot = jobs[j].second.second;
                if (tp_parts_ <= 1 && d != p) continue;
                const uint32_t layer = idx / n_expert, e = idx % n_expert;
                const uint32_t c = layer_cls_[layer];
                const uint64_t ss = cls_stride_[c];
                const uint64_t dst_off = cls_base_[p][c] + slot * ss;
                const uint8_t* src = pool_resident(layer, e);
                const uint64_t src_off = (tp_parts_ > 1) ? (uint64_t)p * ss : 0ull;
                note(hip_memcpy_h2d_pinchunk_async(I.slab[p] + dst_off, src + src_off, ss, st_p),
                     "hipMemcpyAsync(sdma-slab)", p, slot);
                if (tp_parts_ > 1) {
                  if (p == 0) {
                    device_of_[idx] = 0;
                    offset_of_[idx] = cls_base_[0][c] + slot * ss;
                  }
                } else {
                  device_of_[idx] = (int)p;
                  offset_of_[idx] = dst_off;
                }
                if (++batch_cnt >= kBatchSync || (verify_every && j % verify_every == 0)) {
                  note(hipStreamSynchronize(st_p), "hipStreamSynchronize(sdma-slab)", p, slot);
                  batch_cnt = 0;
                  if (verify_every && j % verify_every == 0) {
                    if (vrf.size() < ss) vrf.resize(ss);
                    note(hipMemcpy(vrf.data(), I.slab[p] + dst_off, ss, hipMemcpyDeviceToHost),
                         "hipMemcpy(sdma-verify)", p, slot);
                    vrf_n.fetch_add(1);
                    if (memcmp(vrf.data(), src + src_off, ss)) vrf_bad.fetch_add(1);
                  }
                }
              }
              for (size_t bj = 0; bj < bjobs.size(); ++bj) {
                const size_t d = bjobs[bj].second.first;
                if (d != p) continue;
                const uint32_t idx = bjobs[bj].first;
                const uint64_t bslot = bjobs[bj].second.second;
                const uint32_t layer = idx / n_expert, e = idx % n_expert;
                const uint32_t c = layer_cls_[layer];
                const uint64_t ss = cls_stride_[c];
                const uint64_t mult = bonus_ep_full_mode_ ? 2ull : 1ull;
                const uint64_t boff = bonus_cls_base_[p][c] + bslot * (ss * mult);
                const uint8_t* src = pool_resident(layer, e);
                const uint64_t src_off = bonus_ep_full_mode_ ? 0ull : (uint64_t)p * ss;
                note(hip_memcpy_h2d_pinchunk_async(I.bonus_slab[p] + boff, src + src_off,
                                                   ss * mult, st_p),
                     "hipMemcpyAsync(sdma-bonus)", p, bslot);
                bonus_off_[p * order.size() + idx] = boff;
                I.bonus_owner[p][c][bslot] = idx;
                if (++batch_cnt >= kBatchSync) {
                  note(hipStreamSynchronize(st_p), "hipStreamSynchronize(sdma-bonus)", p, bslot);
                  batch_cnt = 0;
                }
              }
              if (st_p) {
                note(hipStreamSynchronize(st_p), "hipStreamSynchronize(sdma-end)", p, 0);
                (void)hipStreamDestroy(st_p);
              }
            });
          }
          for (auto& x : sdma_th) x.join();
          const double sdma_s =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sdma0).count();
          aff::ui::err("fast startup: uploaded %zu slab + %zu bonus experts from HostExpertPool via "
                       "batched dual-PCIe SDMA in %.2f s\n",
                       jobs.size(), bjobs.size(), sdma_s);
          uploaded_from_pool = true;
        }
      }
      if (!uploaded_from_pool) {
        pool_view_ = HostPoolView{};
      }
      has_preloaded_pool_ = false;
    }

    std::vector<std::thread> th;
    for (int t = 0; !uploaded_from_pool && t < kReaders; ++t) {
      th.emplace_back([&, t] {
        // One pinned buffer and one non-blocking loader stream per worker per card so H2D
        // staging and hipStreamSynchronize never serialize behind a per-device mutex.
        std::vector<void*> pin(devs_.size(), nullptr);
        std::vector<hipStream_t> worker_st(devs_.size(), nullptr);
        std::vector<uint8_t> scratch;      // one plane's worth, reused; grows once per reader
        for (size_t d = 0; d < devs_.size(); ++d) {
          note(aff_set_device_force(devs_[d]), "hipSetDevice", d, 0);
          note(hipStreamCreateWithFlags(&worker_st[d], hipStreamNonBlocking),
               "hipStreamCreateWithFlags", d, 0);
          note(hipHostMalloc(&pin[d], max_disk_stride_, hipHostMallocDefault),
               "hipHostMalloc(pin)", d, 0);
        }
        std::vector<uint8_t> vrf;    // readback target, grown on first use
        // Under TP=2 the pread lands in pin[0] and each card's shard is cut out of it into its own
        // pinned buffer, so the H2D is still a DMA from pinned memory and still one per card.
        std::vector<void*> pin_sh(tp_parts_ > 1 ? devs_.size() : 0, nullptr);
        for (size_t d = 0; d < pin_sh.size(); ++d) {
          note(aff_set_device_force(devs_[d]), "hipSetDevice", d, 0);
          note(hipHostMalloc(&pin_sh[d], max_slot_stride_, hipHostMallocDefault),
               "hipHostMalloc(pin_sh)", d, 0);
        }
        for (;;) {
          const size_t j = cursor.fetch_add(1);
          if (j >= jobs.size()) break;
          const uint32_t idx = jobs[j].first;
          const size_t d = jobs[j].second.first;
          const uint64_t slot = jobs[j].second.second;
          const uint32_t layer = idx / n_expert, e = idx % n_expert;
          const AffLayerDesc& L = layers_[layer];
          const uint32_t c = layer_cls_[layer];
          const uint64_t ss = cls_stride_[c];
          const uint64_t off = aff.expert_offset(aff.ctx, layer, e);

          uint64_t got = 0;
          while (got < L.stride) {
            const ssize_t r = ::pread(aff.fd, (uint8_t*)pin[d] + got, L.stride - got,
                                      (off_t)(off + got));
            if (r <= 0) break;
            got += (uint64_t)r;
          }
          // AFF_EXPERT_TP2_CHECK=N: verify the first N experts a reader shards, against the bytes
          // as they came off disk. Costs a copy of the raw expert, so it is off by default.
          std::vector<uint8_t> raw;
          if (tp2_check && tp2_seen.fetch_add(1) < tp2_check)
            raw.assign((const uint8_t*)pin[d], (const uint8_t*)pin[d] + L.stride);
          if (tr) aff::expert_transpose_planes_host((uint8_t*)pin[d], L, scratch, tp_parts_);
          if (tp_parts_ > 1) {
            const ExpertShardLayout& S = layer_shards_[layer];
            for (size_t p = 0; p < devs_.size(); ++p) {
              const uint64_t dst_off = cls_base_[p][c] + slot * ss;
              aff::expert_shard_host((const uint8_t*)pin[d], L, S, tp_parts_,
                                     (uint32_t)p, (uint8_t*)pin_sh[p]);
              if (!raw.empty()) {
                const size_t bad = aff::expert_shard_check_host(
                    raw.data(), L, S, tp_parts_, (uint32_t)p,
                    (const uint8_t*)pin_sh[p]);
                if (bad) tp2_bad.fetch_add(bad);
              }
              note(aff_set_device_force(devs_[p]), "hipSetDevice", p, slot);
              note(hipMemcpyAsync(I.slab[p] + dst_off, pin_sh[p], ss,
                                  hipMemcpyHostToDevice, worker_st[p]), "hipMemcpyAsync(shard)", p, slot);
            }
            for (size_t p = 0; p < devs_.size(); ++p) {
              const uint64_t dst_off = cls_base_[p][c] + slot * ss;
              note(aff_set_device_force(devs_[p]), "hipSetDevice", p, slot);
              note(hipStreamSynchronize(worker_st[p]), "hipStreamSynchronize(shard)", p, slot);
              if (verify_every && j % verify_every == 0) {
                if (vrf.size() < ss) vrf.resize(ss);
                note(hipMemcpy(vrf.data(), I.slab[p] + dst_off, ss,
                               hipMemcpyDeviceToHost), "hipMemcpy(verify)", p, slot);
                vrf_n.fetch_add(1);
                if (memcmp(vrf.data(), pin_sh[p], ss)) vrf_bad.fetch_add(1);
              }
            }
            device_of_[idx] = 0;                    // resident; "which card" no longer applies
            offset_of_[idx] = cls_base_[0][c] + slot * ss;
          } else {
            const uint64_t dst_off = cls_base_[d][c] + slot * ss;
            note(aff_set_device_force(devs_[d]), "hipSetDevice", d, slot);
            note(hipMemcpyAsync(I.slab[d] + dst_off, pin[d], ss,
                                hipMemcpyHostToDevice, worker_st[d]), "hipMemcpyAsync", d, slot);
            note(hipStreamSynchronize(worker_st[d]), "hipStreamSynchronize", d, slot);
            if (verify_every && j % verify_every == 0) {
              if (vrf.size() < ss) vrf.resize(ss);
              note(hipMemcpy(vrf.data(), I.slab[d] + dst_off, ss,
                             hipMemcpyDeviceToHost), "hipMemcpy(verify)", d, slot);
              vrf_n.fetch_add(1);
              if (memcmp(vrf.data(), pin[d], ss)) vrf_bad.fetch_add(1);
            }
            device_of_[idx] = (int)d;
            offset_of_[idx] = dst_off;
          }
        }
        for (;;) {
          const size_t bj = bcursor.fetch_add(1);
          if (bj >= bjobs.size()) break;
          const uint32_t idx = bjobs[bj].first;
          const size_t d = bjobs[bj].second.first;
          const uint64_t bslot = bjobs[bj].second.second;
          const uint32_t layer = idx / n_expert, e = idx % n_expert;
          const AffLayerDesc& L = layers_[layer];
          const ExpertShardLayout& S = layer_shards_[layer];
          const uint32_t c = layer_cls_[layer];
          const uint64_t ss = cls_stride_[c];
          const uint64_t mult = bonus_ep_full_mode_ ? 2ull : 1ull;
          const uint64_t boff = bonus_cls_base_[d][c] + bslot * (ss * mult);
          const uint64_t off = aff.expert_offset(aff.ctx, layer, e);
          uint64_t got = 0;
          while (got < L.stride) {
            const ssize_t r = ::pread(aff.fd, (uint8_t*)pin[0] + got, L.stride - got,
                                      (off_t)(off + got));
            if (r <= 0) break;
            got += (uint64_t)r;
          }
          if (tr) aff::expert_transpose_planes_host((uint8_t*)pin[0], L, scratch, tp_parts_);
          note(aff_set_device_force(devs_[d]), "hipSetDevice(bonus)", d, bslot);
          if (bonus_ep_full_mode_) {
            for (uint32_t p = 0; p < 2u; ++p) {
              aff::expert_shard_host((const uint8_t*)pin[0], L, S, tp_parts_, p,
                                     (uint8_t*)pin_sh[p]);
              note(hipMemcpyAsync(I.bonus_slab[d] + boff + (uint64_t)p * ss, pin_sh[p], ss,
                                  hipMemcpyHostToDevice, worker_st[d]),
                   "hipMemcpyAsync(bonus-ep)", d, bslot);
            }
          } else {
            aff::expert_shard_host((const uint8_t*)pin[0], L, S, tp_parts_,
                                   (uint32_t)d, (uint8_t*)pin_sh[d]);
            note(hipMemcpyAsync(I.bonus_slab[d] + boff, pin_sh[d], ss,
                                hipMemcpyHostToDevice, worker_st[d]), "hipMemcpyAsync(bonus)", d, bslot);
          }
          note(hipStreamSynchronize(worker_st[d]), "hipStreamSynchronize(bonus)", d, bslot);
          bonus_off_[d * order.size() + idx] = boff;
          I.bonus_owner[d][c][bslot] = idx;
        }
        for (size_t d = 0; d < devs_.size(); ++d) {
          (void)aff_set_device_force(devs_[d]);
          if (worker_st[d]) (void)hipStreamDestroy(worker_st[d]);
          (void)hipHostFree(pin[d]);
        }
        for (size_t d = 0; d < pin_sh.size(); ++d) {
          (void)aff_set_device_force(devs_[d]);
          (void)hipHostFree(pin_sh[d]);
        }
      });
    }
    for (auto& x : th) x.join();
    if (verify_every)
      aff::ui::err("slab verify: %zu experts read back, %zu mismatched\n",
                   vrf_n.load(), vrf_bad.load());
    if (hip_errs.load() || vrf_bad.load()) {
      // Refuse to run degraded — the alternative is a server that answers fluently and wrongly.
      aff::ui::err("fatal: slab load: %zu swallowed HIP failures, %zu verify mismatches — first: "
                   "%s. The slab is not what the file holds; refusing to serve. Free VRAM was "
                   "probably exhausted by the slab itself — raise --gpu-headroom-mib.\n",
                   hip_errs.load(), vrf_bad.load(),
                   first_err.empty() ? "(verify only)" : first_err.c_str());
      return false;
    }
    if (tp2_check)
      aff::ui::err("TP=2 shard check: %llu experts, %llu mismatching spans\n",
                   (unsigned long long)std::min<size_t>(tp2_check, tp2_seen.load()),
                   (unsigned long long)tp2_bad.load());
    stats_.resident_experts = jobs.size();
    resident_now_ = jobs.size();
    resident_target_ = resident_now_;
    bonus_shards_ = bjobs.size();
    elastic_split_protected_.assign((size_t)n_layer * n_expert, 0u);
    for (uint32_t c = 0; c < n_cls_; ++c) elastic_evicted_cls_[c].clear();
    cls_slot_owner_.assign(devs_.size(), std::vector<std::vector<uint32_t>>(n_cls_));
    for (size_t d = 0; d < devs_.size(); ++d) {
      for (uint32_t c = 0; c < n_cls_; ++c) {
        cls_slot_owner_[d][c].assign(cls_full_slots_[d][c], UINT32_MAX);
      }
    }
    uint64_t total_resident_bytes = 0;
    for (const auto& jb : jobs) {
      const uint32_t idx = jb.first;
      const size_t d = jb.second.first;
      const uint64_t slot = jb.second.second;
      const uint32_t layer = idx / n_expert;
      const uint32_t c = layer_cls_[layer];
      total_resident_bytes += layers_[layer].stride;
      if (tp_parts_ > 1) {
        for (size_t p = 0; p < devs_.size(); ++p) {
          if (slot < cls_slot_owner_[p][c].size()) cls_slot_owner_[p][c][slot] = idx;
        }
      } else {
        if (d < cls_slot_owner_.size() && slot < cls_slot_owner_[d][c].size()) {
          cls_slot_owner_[d][c][slot] = idx;
        }
      }
    }
    last_reserve_mib_ =
        startup_reserve_bytes_.empty() ? 0 : (int64_t)(startup_reserve_bytes_[0] >> 20);
    // Latch enabled_ before publish_all() so publish_base_card() / is_resident_on_card() see
    // resident entries even when set_host_pool() is never called (e.g., all-resident DSpark).
    // Nothing below this point in init() can fail.
    enabled_ = true;
    // Every resident expert now has a slab address. set_host_pool calls this again once the pooled
    // ones do too; running it twice costs 11008 stores and removes an ordering dependency between
    // the two, which is the better trade.
    publish_all();
    // Those bytes now live in VRAM; drop the host copies so the page cache can hold the complement.
    if (aff.advise_expert) {
      for (const auto& j : jobs)
        aff.advise_expert(aff.ctx, j.first / n_expert, j.first % n_expert, /*want=*/false);
    }
    stats_.vram_used_gib = (double)total_resident_bytes / 1073741824.0;
  }

  // The complement is NOT warmed into the page cache. Nothing reads those experts from the mapping:
  // the pool preads straight into its own registered pages and drops the cache copy behind it
  // (HostExpertPool::init), and an SSD-tier expert preads on demand. Warming them would make the
  // kernel hold a second copy of the pool's bytes during the exact window the pool is being
  // populated — gigabytes of peak RAM the pool then could not have.

  for (size_t d = 0; d < devs_.size(); ++d) {
    size_t fb = 0, tb = 0;
    (void)aff_set_device_force(devs_[d]);
    (void)hipMemGetInfo(&fb, &tb);
    uint64_t sfb = 0, stb = 0;
    const bool ok_sys = hip_free_vram_checked(devs_[d], &sfb, &stb);
    aff::ui::err("placement headroom: card %zu %.0f MiB free (HIP %.0f MiB) after the slabs\n",
                 d, (ok_sys ? (double)sfb : (double)fb) / 1048576.0, fb / 1048576.0);
  }
  stats_.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  return true;
}

// Build the DeviceExpert triple for one resident expert. The slab holds it verbatim at the
// container's own stride, so the container's descriptors address it directly.
static inline DeviceExpert make_expert(uint8_t* slab_base, const AffLayerDesc& L) {
  auto mk = [&](const AffMatrixDesc& d) {
    DeviceMatrix m;
    m.data = slab_base + d.data_off;
    m.scales = slab_base + d.scale_off;
    m.rscales = (const uint16_t*)(slab_base + d.rscale_off);
    m.rows = (uint32_t)d.rows; m.cols = (uint32_t)d.cols;
    return m;
  };
  DeviceExpert e;
  e.gate = mk(L.gate); e.up = mk(L.up); e.down = mk(L.down);
  return e;
}

// The same, for a slab that holds SHARDS. The offsets and shapes come from the shard layout rather
// than the container's, and nothing else about a descriptor changes — a shard is just a smaller
// matrix in the identical colgroup-major form.
static inline DeviceExpert make_shard(uint8_t* base, const ExpertShardLayout& S) {
  DeviceExpert e;
  DeviceMatrix* m[3] = {&e.gate, &e.up, &e.down};
  for (int i = 0; i < 3; ++i) {
    m[i]->data = base + S.data_off[i];
    m[i]->scales = base + S.scale_off[i];
    m[i]->rscales = (const uint16_t*)(base + S.rscale_off[i]);
    m[i]->rows = S.rows[i];
    m[i]->cols = S.cols[i];
  }
  return e;
}

// EVERY CARD RUNS ITS OWN RESIDENT SUBSET, INTO ITS OWN BLOCK. There is no home card here any
// more, and no peer copy: the caller holds a block on each card and reduces them once per sublayer
// anyway (DenseOps::block_reduce), so an expert that lives on card 1 can accumulate into card 1's
// block and be summed in for free. What that deleted, in order: the peer copy of the activation,
// the double-buffered partial, the two-phase join events, and the entire class of ordering bug they
// existed to manage.
//
// It also fixes the batched path's worst limitation without touching it. Taking only the experts
// resident on a HOME card leaves every other pair to the per-token fallback, and with residency
// split across both cards that is most of the routed pairs on the slow path.
// Byte offsets of the five uploads inside one pinned slot, in the order they are filled. Sized
// from the arena caps rather than from `taken`, so a slot laid out once holds any layer.
namespace {
struct PinLayout { size_t tok, wt, ord, run, tiles, total; };
inline PinLayout pin_layout(uint32_t cap_tok, uint32_t cap_slot, uint32_t cap_nb,
                            uint32_t cap_tile) {
  auto a8 = [](size_t n) { return (n + 7u) & ~(size_t)7u; };
  PinLayout L{};
  L.tok   = 0;
  L.wt    = a8(L.tok + (size_t)cap_tok * sizeof(uint32_t));
  L.ord   = a8(L.wt + (size_t)cap_tok * sizeof(float));
  L.run   = a8(L.ord + (size_t)cap_slot * sizeof(uint32_t));
  L.tiles = a8(L.run + ((size_t)cap_nb + 1) * sizeof(uint32_t));
  L.total = a8(L.tiles + (size_t)cap_tile * 3 * sizeof(ExpertTile));
  return L;
}
}  // namespace

bool StaticPlacement::grow_w8a8(size_t dv, uint32_t taken, uint32_t n_tiles, uint32_t nb_tok,
                                uint32_t hidden, uint32_t inter, uint32_t nb_stride,
                                bool exact_cap, bool need_bpin) {
  // ---- A GROWTH FREES MEMORY THE CARDS ARE STILL READING -----------------------------------------
  //
  // Every buffer below is named by tiles and launch arguments of dispatches already in flight, and
  // `hipFree` does not wait for them. That was safe only while the router's drain held the host to a
  // layer of lookahead — it is the exact shape of "removing a sync exposes every buffer it guarded",
  // and it is deterministic rather than flaky because a growth happens at a fixed point in the run.
  //
  // A growth is RARE: the caps are set by the first prefill chunk and are monotone, so this costs a
  // handful of synchronises for the life of the process. Draining here is not on the hot path in any
  // sense — reaching it at all means the shape changed.
  bool grew = false;
  auto sync_all_devs = [&] {
    if (!grew) {
      grew = true;
      aff::aff_sp_bump_scratch_epoch();
      for (size_t i = 0; i < devs_.size(); ++i) {
        if (aff_set_device_force(devs_[i]) != hipSuccess) continue;
        AFF_BLOCK_AT(aff::BlockSite::ArenaGrow, (void)hipDeviceSynchronize());
      }
      AFF_HIP_CHECK(aff_set_device_force(devs_[dv]));
    }
  };
  auto grow = [&](void** p, size_t bytes) {
    if (*p) {
      sync_all_devs();
      AFF_HIP_CHECK(hipFree(*p));
    }
    *p = nullptr;
    const bool ok = hipMalloc(p, bytes) == hipSuccess;
    if (ok) aff::aff_sp_bump_scratch_epoch();
    return ok;
  };
  auto free_bydn = [&] {
    if (bydn_[dv]) {
      sync_all_devs();
      if (!bydn_ext_[dv]) AFF_HIP_CHECK(hipFree(bydn_[dv]));
      bydn_[dv] = nullptr;
    }
    bydn_ext_[dv] = false;
  };
  auto free_ba8 = [&] {
    if (ba8_[dv] || bas_[dv]) {
      sync_all_devs();
      if (!ba8_ext_[dv]) {
        if (ba8_[dv]) AFF_HIP_CHECK(hipFree(ba8_[dv]));
        if (bas_[dv]) AFF_HIP_CHECK(hipFree(bas_[dv]));
      }
      ba8_[dv] = nullptr;
      bas_[dv] = nullptr;
    }
    ba8_ext_[dv] = false;
  };
  // Slack on every growth: layers differ in how many slots land on a card, and a realloc a layer
  // would serialise the stream on the free.
  //
  // Phase lifetimes inside one layer dispatch on (st, hyb) when !imat_on_:
  //   Phase 1/2: batch_quant_fp8 writes (bq8_, bqs_), Gate/Up GEMMs read them and write (bg_, bu_),
  //              expert_swiglu_quant reads (bg_, bu_) and writes separate (ba8_, bas_), followed by
  //              ev_gu/ev_sw stream barriers.
  //   Phase 3:   Down GEMMs read (ba8_, bas_) and write (bydn_), then scatter reads (bydn_).
  // Thus (bg_, bu_, bq8_, bqs_) and (bydn_) are strictly disjoint in lifetime and can share one
  // backing allocation at `bydn_[dv]` (saving ~19.6-78.4 MiB/card). `ba8_`/`bas_` overlap both
  // phases and stay separate allocations (or alias unused dense tail under AFF_MOE_CROSS_ALIAS=1).
  const bool want_alias = batch_arena_alias_enabled() && !imat_on_;
  const bool cross_alias = want_alias && moe_cross_alias_enabled();
  if (want_alias) {
    if (!barena_aliased_[dv]) {
      for (void** p : {&bg_[dv], &bu_[dv], &bq8_[dv], &bqs_[dv]}) {
        if (*p) {
          sync_all_devs();
          AFF_HIP_CHECK(hipFree(*p));
          *p = nullptr;
        }
      }
    }
    constexpr uint32_t kDecodeSlotCap = kSpecTok * kMoePlanMaxK;
    const bool narrow_ext = cross_alias && (nb_stride <= kSpecTok) && (taken <= kDecodeSlotCap) &&
                            (ext_bydn_[dv] || ext_ba8_narrow_[dv] || ext_ba8_[dv]);
    const bool single_join_disjoint =
        (sp_moe_single_join_enabled() || sp_decode_sdma_prestage_enabled()) && narrow_ext;
    const bool mode_switch = (barena_narrow_[dv] != narrow_ext);
    const bool need_slot_grow = (bcap_slot_[dv] < taken);
    const bool need_nb_grow = (bcap_nb_[dv] < nb_stride);
    if (mode_switch || need_slot_grow || need_nb_grow || !barena_aliased_[dv] || !bydn_[dv]) {
      if (!narrow_ext) {
        if (bcap_prefill_slot_[dv] < taken) {
          bcap_prefill_slot_[dv] = exact_cap ? taken : (taken + (taken >> 1) + 64u);
        }
        if (bcap_prefill_nb_[dv] < nb_stride) {
          bcap_prefill_nb_[dv] = nb_stride;
        }
      }
      const uint32_t slot_cap = narrow_ext ? kDecodeSlotCap : bcap_prefill_slot_[dv];
      const uint32_t nb_cap = narrow_ext ? kSpecTok : bcap_prefill_nb_[dv];
      auto align256 = [](size_t n) { return (n + 255u) & ~(size_t)255u; };

      const size_t ba8_bytes = (size_t)slot_cap * inter;
      const size_t bas_bytes = (size_t)slot_cap * (inter / 128u) * sizeof(float);
      const size_t off_bas = align256(ba8_bytes);
      const size_t ba8_need = off_bas + bas_bytes;
      if (mode_switch || need_slot_grow || !ba8_[dv]) {
        void* ba8_src = narrow_ext
                            ? (ext_ba8_narrow_[dv] ? ext_ba8_narrow_[dv] : ext_ba8_[dv])
                            : ext_ba8_[dv];
        const size_t ba8_avail =
            narrow_ext
                ? (ext_ba8_narrow_[dv] ? ext_ba8_narrow_bytes_[dv] : ext_ba8_bytes_[dv])
                : ext_ba8_bytes_[dv];
        if (cross_alias && ba8_src && ba8_need <= ba8_avail) {
          if (ba8_ext_[dv]) sync_all_devs();
          else free_ba8();
          ba8_[dv] = ba8_src;
          bas_[dv] = reinterpret_cast<uint8_t*>(ba8_src) + off_bas;
          ba8_ext_[dv] = true;
        } else if (ba8_ext_[dv] || !ba8_[dv] || bcap_slot_[dv] < slot_cap) {
          if (ba8_ext_[dv]) free_ba8();
          if (!grow(&ba8_[dv], ba8_bytes)) return false;
          if (!grow(&bas_[dv], bas_bytes)) return false;
        }
      }

      const size_t dn_bytes  = (size_t)hidden * slot_cap * sizeof(uint16_t);
      const size_t bg_bytes  = (size_t)inter * slot_cap * sizeof(uint16_t);
      const size_t bu_bytes  = (size_t)inter * slot_cap * sizeof(uint16_t);
      const size_t bq8_bytes = (size_t)nb_cap * hidden;
      const size_t bqs_bytes = (size_t)nb_cap * (hidden / 128u) * sizeof(float);
      const size_t off_bg    = single_join_disjoint ? align256(dn_bytes) : 0u;
      const size_t off_bu    = align256(off_bg + bg_bytes);
      const size_t off_bq8   = align256(off_bu + bu_bytes);
      const size_t off_bqs   = align256(off_bq8 + bq8_bytes);
      const size_t need_arena = single_join_disjoint ? (off_bqs + bqs_bytes)
                                                     : std::max(dn_bytes, off_bqs + bqs_bytes);

      if (!bydn_[dv] || need_arena > barena_bytes_[dv] || (mode_switch && bydn_ext_[dv])) {
        // Clear interior aliases before freeing/repointing bydn_[dv] so OOM never leaves dangling aliases.
        if (barena_aliased_[dv]) {
          bg_[dv] = bu_[dv] = bq8_[dv] = bqs_[dv] = nullptr;
          barena_aliased_[dv] = false;
        }
        if (cross_alias && ext_bydn_[dv] && need_arena <= ext_bydn_bytes_[dv]) {
          if (bydn_ext_[dv]) sync_all_devs();
          else free_bydn();
          bydn_[dv] = ext_bydn_[dv];
          bydn_ext_[dv] = true;
          barena_bytes_[dv] = need_arena;
        } else {
          if (bydn_ext_[dv]) free_bydn();
          if (!grow(&bydn_[dv], need_arena)) {
            barena_bytes_[dv] = 0;
            bcap_slot_[dv] = 0;
            bcap_nb_[dv] = 0;
            barena_narrow_[dv] = false;
            return false;
          }
          barena_bytes_[dv] = need_arena;
        }
      } else if (barena_aliased_[dv]) {
        sync_all_devs();
        if (bydn_ext_[dv]) barena_bytes_[dv] = need_arena;
      }

      if (narrow_ext && impl_ && dv < impl_->loan_slots.size()) {
        auto check_no_loan_overlap = [&](const char* tag, void* ptr, size_t len) {
          if (!ptr || !len) return;
          const uintptr_t pa = reinterpret_cast<uintptr_t>(ptr);
          const uintptr_t pb = pa + len;
          for (const Impl::LoanSlot& ls : impl_->loan_slots[dv]) {
            const uint64_t lbytes = ls.bytes ? ls.bytes : max_slot_stride_;
            if (!ls.ptr || !lbytes) continue;
            const uintptr_t la = reinterpret_cast<uintptr_t>(ls.ptr);
            const uintptr_t lb = la + lbytes;
            if (pa < lb && pb > la) {
              aff::ui::fatal("fatal: decode ext arena %s [0x%llx, 0x%llx) overlaps vram_loan slot "
                             "[0x%llx, 0x%llx) on dev %zu\n",
                             tag, (unsigned long long)pa, (unsigned long long)pb,
                             (unsigned long long)la, (unsigned long long)lb, dv);
              std::abort();
            }
          }
          if (dv < 8) {
            const auto& dps = impl_->dec_ps[dv];
            const uint64_t lbytes = dps.slot_bytes ? dps.slot_bytes : max_slot_stride_;
            for (uint8_t* sp : dps.slot_ptrs) {
              if (!sp || !lbytes) continue;
              const uintptr_t la = reinterpret_cast<uintptr_t>(sp);
              const uintptr_t lb = la + lbytes;
              if (pa < lb && pb > la) {
                aff::ui::fatal("fatal: decode ext arena %s [0x%llx, 0x%llx) overlaps dec_prestage slot "
                               "[0x%llx, 0x%llx) on dev %zu\n",
                               tag, (unsigned long long)pa, (unsigned long long)pb,
                               (unsigned long long)la, (unsigned long long)lb, dv);
                std::abort();
              }
            }
          }
        };
        if (bydn_ext_[dv]) check_no_loan_overlap("ext_bydn", bydn_[dv], need_arena);
        if (ba8_ext_[dv]) check_no_loan_overlap("ext_ba8", ba8_[dv], ba8_need);
      }

      uint8_t* const base = (uint8_t*)bydn_[dv];
      bg_[dv]  = base + off_bg;
      bu_[dv]  = base + off_bu;
      bq8_[dv] = base + off_bq8;
      bqs_[dv] = base + off_bqs;
      barena_aliased_[dv] = true;
      barena_narrow_[dv] = narrow_ext;
      bcap_slot_[dv] = slot_cap;
      bcap_nb_[dv] = nb_cap;
    }
    if (!narrow_ext && (loan_any_active_ || loan_eligible_) && (bydn_ext_[dv] || ba8_ext_[dv])) {
      LoanRange used_arr[2];
      size_t n_used = 0;
      if (bydn_ext_[dv] && bydn_[dv] && barena_bytes_[dv] > 0u)
        used_arr[n_used++] = {bydn_[dv], barena_bytes_[dv]};
      if (ba8_ext_[dv] && ba8_[dv] && bcap_slot_[dv] > 0u) {
        const size_t ba8_reclaim =
            (((size_t)bcap_slot_[dv] * inter + 255u) & ~(size_t)255u) +
            (size_t)bcap_slot_[dv] * (inter / 128u) * sizeof(float);
        used_arr[n_used++] = {ba8_[dv], ba8_reclaim};
      }
      if (n_used > 0u) {
        const LoanRange* ptrs[8] = {};
        size_t cnts[8] = {};
        ptrs[dv] = used_arr;
        cnts[dv] = n_used;
        reclaim_vram_loan_used(dv + 1u, ptrs, cnts);
      }
    }
  } else {
    barena_narrow_[dv] = false;
    if (barena_aliased_[dv]) {
      // Never hipFree interior alias pointers when switching back to standalone allocations.
      sync_all_devs();
      bg_[dv] = bu_[dv] = bq8_[dv] = bqs_[dv] = nullptr;
      barena_aliased_[dv] = false;
      bcap_slot_[dv] = 0;
      bcap_nb_[dv] = 0;
    }
    if (ba8_ext_[dv]) { free_ba8(); bcap_slot_[dv] = 0; }
    if (bydn_ext_[dv]) { free_bydn(); bcap_slot_[dv] = 0; }
    if (bcap_slot_[dv] < taken) {
      const uint32_t cap = exact_cap ? taken : (taken + (taken >> 1) + 64);
      // bf16: gate/up are read once by the SwiGLU, which requantises to E4M3 immediately, and `down`
      // once by the scatter, which sums into an f32 block. Both consumers run close to their DRAM
      // roofline over hundreds of MB a call, so the element width is most of what they cost.
      if (!grow(&bg_[dv], (size_t)inter * cap * sizeof(uint16_t))) return false;
      if (!grow(&bu_[dv], (size_t)inter * cap * sizeof(uint16_t))) return false;
      if (!grow(&ba8_[dv], (size_t)cap * inter)) return false;
      if (!grow(&bas_[dv], (size_t)cap * (inter / 128u) * sizeof(float))) return false;
      const size_t dn_bytes = (size_t)hidden * cap * sizeof(uint16_t);
      if (!grow(&bydn_[dv], dn_bytes)) { barena_bytes_[dv] = 0; return false; }
      barena_bytes_[dv] = dn_bytes;
      bcap_slot_[dv] = cap;
    }
    if (bcap_nb_[dv] < nb_stride) {
      if (!grow(&bq8_[dv], (size_t)nb_stride * hidden)) return false;
      if (!grow(&bqs_[dv], (size_t)nb_stride * (hidden / 128u) * sizeof(float))) return false;
      bcap_nb_[dv] = nb_stride;
    }
  }
  if (bcap_tok_[dv] < taken * 2u) {
    const uint32_t cap = exact_cap ? (taken * 2u) : (taken * 2u + taken + 64);
    bcap_tok_[dv] = cap;
  }
  if (bcap_tile_[dv] < n_tiles) {
    const uint32_t cap = exact_cap ? n_tiles : (n_tiles + (n_tiles >> 1) + 16);
    bcap_tile_[dv] = cap;
  }
  // ONE device buffer for the five uploads, laid out exactly like the pinned slot, so the layer's
  // whole argument block is a single copy. ROCm runs a copyBuffer KERNEL for small host-to-device
  // copies whether the source is pinned or not, and at five a layer those blits and the dispatch
  // gaps behind them are a real share of a cycle. Five become one.
  {
    const PinLayout PL =
        pin_layout(bcap_tok_[dv], bcap_slot_[dv], bcap_nb_[dv], bcap_tile_[dv]);
    if (PL.total > bpack_n_[dv]) {
      if (!grow(&bpack_[dv], PL.total)) return false;
      bpack_n_[dv] = PL.total;
    }
    uint8_t* const P = (uint8_t*)bpack_[dv];
    btok_[dv] = P + PL.tok; bwt_[dv] = P + PL.wt; bord_[dv] = P + PL.ord;
    brun_[dv] = P + PL.run; btiles_[dv] = P + PL.tiles;
  }
  // The pinned ring, sized from the caps just settled so a slot always holds a whole layer.
  // When AFF_SKIP_BOUNCE_PIN is enabled, defer allocation until host-build (!plan_on) needs it,
  // and skip entirely when AFF_POOL_FULL=1 / registered pinned host pool is in effect.
  {
    const bool pf_set_on = AFF_CACHED_ENV_BOOL(sp_pool_full, [] {
      const char* pf_env = std::getenv("AFF_POOL_FULL");
      return pf_env && *pf_env && std::strcmp(pf_env, "0") != 0;
    }());
    const bool skip_bpin = skip_bounce_pin_enabled() &&
                           (!need_bpin || pool_full_ || pool_registered_ || pf_set_on);
    if (!skip_bpin) {
      const size_t need =
          pin_layout(bcap_tok_[dv], bcap_slot_[dv], bcap_nb_[dv], bcap_tile_[dv]).total;
      if (need > bpin_stride_[dv]) {
        if (bpin_[dv]) {
          sync_all_devs();
          AFF_HIP_CHECK(hipHostFree(bpin_[dv]));
        }
        bpin_[dv] = nullptr;
        if (hipHostMalloc(&bpin_[dv], need * kPinSlots, hipHostMallocDefault) != hipSuccess)
          return false;
        bpin_stride_[dv] = need;
        for (uint32_t s = 0; s < kPinSlots; ++s)
          if (!bpin_ev_[dv][s] &&
              hipEventCreateWithFlags((hipEvent_t*)&bpin_ev_[dv][s], hipEventDisableTiming) !=
                  hipSuccess)
            return false;
      }
    }
  }
  (void)nb_tok;
  return true;
}

namespace {
__global__ __launch_bounds__(256) void imatrix_accum_x_kernel(
    const uint32_t* __restrict__ sel, const uint32_t* __restrict__ slot_col,
    const float* __restrict__ d_x, uint32_t nb_tok, uint32_t k, uint32_t n_expert,
    uint32_t hidden, uint32_t nb_stride, float* __restrict__ sum2, float* __restrict__ counts) {
  const uint32_t s = blockIdx.x;
  if (s >= nb_tok * k) return;
  const uint32_t e = sel[s];
  const uint32_t col = slot_col[s];
  if (e >= n_expert || col == 0xFFFFFFFFu) return;
  if (threadIdx.x == 0) atomicAdd(&counts[e], 1.0f);
  const uint32_t t = s / k;
  float* dst = sum2 + (size_t)e * hidden;
  for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = d_x[(size_t)i * nb_stride + t];
    atomicAdd(&dst[i], v * v);
  }
}

__global__ __launch_bounds__(256) void imatrix_accum_swiglu_kernel(
    const uint32_t* __restrict__ sel, const uint32_t* __restrict__ slot_col,
    const uint16_t* __restrict__ bg, const uint16_t* __restrict__ bu,
    uint32_t nb_tok, uint32_t k, uint32_t n_expert, uint32_t inter, uint32_t taken,
    float limit, float* __restrict__ sum2_half) {
  const uint32_t s = blockIdx.x;
  if (s >= nb_tok * k) return;
  const uint32_t e = sel[s];
  const uint32_t col = slot_col[s];
  if (e >= n_expert || col >= taken) return;
  float* dst = sum2_half + (size_t)e * inter;
  for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
    const size_t o = (size_t)i * taken + col;
    float gv = __uint_as_float((uint32_t)bg[o] << 16);
    float uv = __uint_as_float((uint32_t)bu[o] << 16);
    if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(limit, fmaxf(-limit, uv)); }
    const float v = (gv / (1.0f + expf(-gv))) * uv;
    atomicAdd(&dst[i], v * v);
  }
}
} // namespace

uint32_t StaticPlacement::run_batch_device(uint32_t layer, const uint32_t* sel, const float* w,
                                           uint32_t nb_tok, uint32_t k, const float* const* d_x,
                                           float* const* d_block, uint32_t nb_stride,
                                           uint32_t hidden, uint32_t inter, float limit,
                                           void* const* streams, uint8_t* handled,
                                           const RouteDev* route, void* const* block_wait_ev,
                                           uint8_t* block_wait_done) {
  if (!enabled_ || !nb_tok || !k || !d_x || !d_block || !streams) return 0;
  if (layer >= n_layer_) return 0;
  Impl& I = *impl_;
  const size_t R = devs_.size();
  if (R > 8) return 0;
  const bool capturing = aff::trace::g_capturing || (streams[0] && sp_capturing((hipStream_t)streams[0]));
  if (!capturing) aff_invalidate_tls_device();
  const bool lead_ok = capturing ? true : lead_gate(streams, nb_tok, R);
  inter = shard_inter(inter);
  if (nb_tok <= 16u && pstage_active_) drain_prefill_stager();
  if (!capturing && nb_tok > 16u && pstage_cap_ > 0u && pool_full_ && sp_prefill_stager_enabled() &&
      !pstage_mover_drained_) {
    if (ensure_loan_streams_and_stager()) {
      for (size_t dv = 0; dv < R; ++dv) {
        if (dv < I.mv.size() && I.mv[dv]) {
          AFF_HIP_CHECK(aff_set_device_force(devs_[dv]));
          AFF_HIP_CHECK(hipStreamSynchronize(I.mv[dv]));
        }
      }
      if (engine_on_) engine_retire(streams);
    }
    pstage_mover_drained_ = true;
    pstage_active_ = true;
  }

  const size_t total = (size_t)nb_tok * k;
  // ---- scratch, allocated ONCE ----------------------------------------------------------------
  //
  // These were locals, so a call heap-allocated a dozen vectors and zeroed three 256-entry planes,
  // 43 layers a block on two cards. A speculative block routes at most nb_tok*k = 36 (token,
  // expert) pairs, so everything here is tiny and the bookkeeping was the cost rather than the work.
  // `uniq` is what makes the n_expert-wide sweeps go away: the DISTINCT experts this card takes,
  // ascending, which is the order `start`, the tile list and every prefix sum below already walk.
  // counts/start/fill are touched only at those indices and cleared through the same list, so
  // nothing here reads an entry a previous layer wrote.
  // `mark` is a DEDICATED membership plane and deliberately not one of the three below. `fill` was
  // the obvious candidate — it is already per-expert scratch and the prefix loop zeroes it — but it
  // is zeroed there and then used as the per-expert FILL CURSOR, so it ends every call holding
  // counts[e] and is not clean on entry to the next one. Reusing it made every expert any previous
  // layer had touched read as already-claimed, which took the dispatch down to a handful of slots
  // and pushed the rest onto the host path, where it was merely very slow rather than wrong.
  static thread_local std::vector<uint32_t> counts, start, fill, uniq, mark;
  static thread_local std::vector<uint32_t> grp, h_tok, h_ord, h_run;
  static thread_local std::vector<float> gwt;
  static thread_local std::vector<ExpertTile> h_tiles;
  if (counts.size() != n_expert_) {
    counts.assign(n_expert_, 0u); start.assign(n_expert_, 0u); fill.assign(n_expert_, 0u);
    mark.assign(n_expert_, 0u);
  }
  uint32_t taken_all = 0;

  // ---- which build runs -----------------------------------------------------------------------
  //
  // Every condition here is a real impossibility rather than a preference, and each is checked once
  // per call because each can change between calls: the mirror is built on the first router call,
  // the placement table on the first dispatch, and the route trace and the census are per run but
  // ask for host-side facts the device build does not produce.
  //
  // The run-level half, latched once. Everything in it is either constant for the run or a
  // misconfiguration; nothing here may change between layers, because `device_dispatch` is what the
  // ROUTER consulted to decide whether to read the selection back at all.
  //
  // ---- TWO KINDS OF "THE DEVICE CANNOT BUILD THIS", AND THEY GO IN DIFFERENT PLACES -------------
  //
  // A MISCONFIGURATION is a run that cannot proceed correctly either way: no placement table, tp=1,
  // more experts or a wider k than the plan kernel was compiled for. Those belong in `ok`, and `ok`
  // is fatal, because a silent fallback is how an A/B measures one arm twice.
  //
  // A DIAGNOSTIC OPT-OUT is a run that has deliberately asked for something the device build does
  // not produce, and for which the host build is the correct answer rather than a fallback. Those
  // belong in the LATCH GUARD, so `plan_ready_` simply never sets and every layer takes the host
  // path.
  //
  // `--route-trace` is one, and it was in the wrong place. It records the router's selection and
  // the experts placement had to stream, both of which are host-side facts the device build does not
  // produce — so it must keep the host build, exactly as the plan check does. Sitting inside `ok` it
  // could only ever ABORT, and the abort was unreachable for as long as the SSD tier was non-empty:
  // an addressless expert forced the host build for its layer anyway, so `route[0].sel` was
  // populated by a layer that never consulted the latch. Emptying the tier made every layer
  // device-built and turned `--route-trace` from working into an immediate abort — which is how a
  // flag that had been fine for months broke without being touched.
  //
  // That matters beyond the flag: the route trace is the INPUT to `aff-predict`, so the entire
  // offline placement-design loop went with it. A diagnostic that cannot run is not a diagnostic,
  // and this one is the only instrument that can rank a placement policy without the card.
  if (!plan_ready_ && !route_trace().on() && route && route[0].sel &&
      (R < 2 || route[R - 1].sel)) {
    const bool ok = !plc_.empty() && tp_parts_ > 1 &&
                    n_expert_ <= kMoePlanMaxExperts && k <= kMoePlanMaxK;
    if (!ok) {
      aff::ui::fatal("fatal: the dispatch cannot be built on the card (table %d, tp %u, "
                   "experts %u, k %u) and there is no host-built alternative to run "
                   "instead. Refusing rather than falling back: a silent fallback is how an A/B "
                   "measures one arm twice.\n",
                   plc_.empty() ? 0 : 1, tp_parts_, n_expert_, k);
      std::abort();
    }
    plan_ready_ = true;
  }
  // The LDS bound is the one run-level condition that depends on a per-call number, so it is checked
  // per call and it is fatal too. At n_expert 256 it does not bind below ~6100 tokens a chunk, which
  // is three times the widest prefill chunk the engine takes.
  if (plan_ready_ && moe_plan_lds_bytes(n_expert_, nb_tok) > 64u * 1024u) {
    aff::ui::fatal("fatal: the plan kernel needs %zu bytes of LDS for a %u-token chunk and "
                 "the limit is 65536.\n", moe_plan_lds_bytes(n_expert_, nb_tok), nb_tok);
    std::abort();
  }
  const bool plan_on = plan_layer(layer);
  if (!plan_on && !handled) return 0;
  // A refusal that is never announced is how a configuration that never engaged becomes the noise
  // floor. Said once, with the reason, and separately for the two kinds: the SSD layers are an
  // expected, priced share of the run, and everything else is a misconfiguration.
  //
  // Counted as well as said, because "it printed no banner" is not evidence that it ran — this
  // project has twice been fooled by a flag whose absence of complaint meant it had never fired.
  // `aff-info`-style totals go out at exit beside the placement engine's.
  if (plan_on) ++plan_dispatch_; else ++host_dispatch_;
  {
    const bool ssd_here = layer < ssd_layer_.size() && ssd_layer_[layer];
    if (!plan_on && !ssd_here && !said_host_) {
      said_host_ = true;
      // No device-readable selection reached this placement, so the dispatch keeps the host build.
      // Not fatal, because the host build is still correct and still bit-identical — but
      // `host_dispatch_` counts every one and the exit line prints it, so a run that quietly fell
      // back says so with a number.
      aff::ui::err("moe dispatch: no device-readable selection reached this placement "
                   "(tag %c, route %s), so it keeps the host build and its drain.\n",
                   route_tag_, !route ? "absent" : route[0].sel ? "present" : "null");
    }
    if (ssd_here && !said_ssd_) {
      said_ssd_ = true;
      aff::ui::err("moe dispatch: %u of %u layers hold an expert with no address and keep "
                   "the host build and its drain — a kernel cannot read one off disk. This is a "
                   "property of how full both tiers are, not of the routing.\n",
                   ssd_layers_hot_, n_layer_);
    }
  }
  // What the launches read, whichever build filled it in.
  struct Groups { ExpertTile* base[8][3] = {}; uint32_t n[8] = {}, max_nt[8] = {}; };
  std::fill_n(I.last_ev_dn.begin(), R, nullptr);

  const bool unified_stream =
      plan_on && sp_moe_unified_stream_enabled() && (hybrid_cu_frac() == 1.0);
  const bool interleave_ranks = (R > 1u) && sp_moe_interleave_ranks_enabled();
  const bool summed_down = moe_summed_down_enabled();
  const bool dn_slot_major =
      (nb_tok > 32u && !summed_down && hidden > 0u && (hidden % 64u == 0u) &&
       (inter % 128u == 0u) && moe_wide_slot_major_enabled());
  const size_t n_total = (size_t)n_layer_ * n_expert_;

  struct RankState {
    bool active = false;
    bool block_waited = false;
    bool unified_dv = false;
    bool split = false;
    bool single_join = false;
    bool fuse_gu_launch = false;
    bool fused_res_gu = false;
    bool fused_pool_gu = false;
    bool by_pref_split = false;
    bool has_pooled = false;
    bool sdma_ring_on = false;
    bool dec_prestage_on = false;
    bool dec_prestage_sdma = false;
    bool hybrid_tile128 = false;
    uint8_t ep_mode = 0u;
    uint32_t ep_cnt = 0u;
    uint32_t skip_cnt = 0u;
    uint32_t taken = 0u;
    uint32_t arena_ld = 0u;
    uint32_t plane_tiles = 0u;
    uint32_t group4_off = 0u;
    uint32_t group4_cap = 0u;
    uint32_t sdma_cap0 = 0u;
    uint32_t sdma_cap1 = 0u;
    uint32_t dec_seq = 0u;
    uint32_t q_gate = 0u;
    uint32_t q_up = 0u;
    uint32_t expect_min = 0u;
    uint32_t expect_max = 0u;
    uint32_t n_miss_tiles = 0u;
    uint32_t es = 0u;
    uint32_t pref_min_tok = 0u;
    uint32_t by_pref_cap = 0u;
    uint32_t by_pref_cap_dn = 0u;
    uint32_t gu_bytes_raw = 0u;
    uint32_t dn_bytes_raw = 0u;
    uint32_t gu_stride_al = 0u;
    uint32_t dn_stride_al = 0u;
    size_t sdma_half_bytes = 0u;
    uint8_t* by_pref_slab = nullptr;
    const uint8_t* q8_ptr = nullptr;
    const float* qs_ptr = nullptr;
    hipStream_t st = nullptr;
    hipStream_t hyb = nullptr;
    Groups GRP{};
    MoePlanArgs plan_args{};
  };
  RankState rs[kMaxGpuDevices];
  bool alloc_failed = false;

  auto restore_pstage_used = [&](size_t dv) {
    std::vector<uint32_t>& pstage_used_idx = I.pstage_used_idx[dv];
    if (pstage_used_idx.empty()) return;
    PlcPatch up_dv;
    hipStream_t ust = (hipStream_t)streams[dv];
    auto flush_up = [&] {
      if (!up_dv.n) return;
      if (plc_[dv]) plc_publish_hip(plc_[dv], up_dv, ust);
      up_dv.n = 0;
    };
    for (uint32_t idx : pstage_used_idx) {
      if (dv * n_total + idx < I.pstage_addr.size()) I.pstage_addr[dv * n_total + idx] = 0ull;
      if (up_dv.n == kPlcPatchMax) flush_up();
      publish_base_card(dv, idx, &up_dv);
    }
    flush_up();
    for (auto& ps : I.pstage_slots[dv]) {
      if (!ps.published) continue;
      ps.published = false;
      ps.staged = false;
      ps.owner_idx = UINT32_MAX;
      ps.pool_slot = -1;
      if (ps.ev_use) {
        AFF_HIP_CHECK(hipEventRecord(ps.ev_use, ust));
        ps.use_pending = true;
      }
    }
    pstage_used_idx.clear();
  };

  auto run_phase1 = [&](size_t dv) {
    if (!d_x[dv] || !d_block[dv] || !streams[dv]) return;
    if (dv < I.compute_streams.size()) I.compute_streams[dv] = (hipStream_t)streams[dv];
    std::vector<uint32_t>& pstage_used_idx = I.pstage_used_idx[dv];
    pstage_used_idx.clear();
    if (!capturing && nb_tok > 16u && pstage_cap_ > 0u && pool_full_ && sp_prefill_stager_enabled() &&
        dv < I.pstage_slots.size() && !I.pstage_slots[dv].empty()) {
      if (I.pstage_addr.size() != R * n_total) I.pstage_addr.assign(R * n_total, 0ull);
      AFF_HIP_CHECK(aff_set_device(devs_[dv]));
      hipStream_t pst = (hipStream_t)streams[dv];
      PlcPatch sp_dv;
      auto flush_sp = [&] {
        if (!sp_dv.n) return;
        if (plc_[dv]) plc_publish_hip(plc_[dv], sp_dv, pst);
        sp_dv.n = 0;
      };
      for (auto& ps : I.pstage_slots[dv]) {
        if (!ps.staged || ps.owner_idx == UINT32_MAX) continue;
        if ((ps.owner_idx / n_expert_) != layer) continue;
        if (ps.mv_pending && ps.ev_mv) {
          AFF_HIP_CHECK(hipStreamWaitEvent(pst, ps.ev_mv, 0));
          ps.mv_pending = false;
        }
        I.pstage_addr[dv * n_total + ps.owner_idx] = (uint64_t)(uintptr_t)ps.ptr;
        ps.published = true;
        if (sp_dv.n == kPlcPatchMax) flush_sp();
        publish_base_card(dv, ps.owner_idx, &sp_dv);
        pstage_used_idx.push_back(ps.owner_idx);
        ++estats_.prefill_stage_hits;
      }
      flush_sp();
    }
    // Opened here rather than at the top of the function so a card that is handed nothing does not
    // register a call. Stopped by hand just before the uploads.
    trace::XScope _xbucket((int)dv, 0, nullptr);
    uniq.clear();
    uint32_t taken = 0, n_res = 0;
    const bool hybrid = hybrid_ready();
    Groups GRP{};
    const uint32_t ep_cnt =
        ((dv * n_layer_ + layer) < I.ep_full_layer_cnt.size())
            ? I.ep_full_layer_cnt[dv * n_layer_ + layer]
            : 0u;
    const uint32_t skip_cnt =
        ((dv * n_layer_ + layer) < I.skip_peer_layer_cnt.size())
            ? I.skip_peer_layer_cnt[dv * n_layer_ + layer]
            : 0u;
    if (plan_on) {
      taken = (uint32_t)total;
    }
    if (!plan_on)
    for (int pass = 0; pass < 3; ++pass) {
      const size_t first = uniq.size();
      for (size_t i = 0; i < total; ++i) {
        const uint32_t e = sel[i];
        if (e >= n_expert_ || mark[e]) continue;
        const uint64_t pv = plc_at(dv, layer, e);
        if ((pv & kPlcSkipPeer) != 0ull) continue;
        const bool res = (pv & kPlcResident) != 0;
        bool want;
        if (pass == 0) want = res;
        else if (pass == 1) want = hybrid && !res && pv != 0;
        else want = hybrid && !res && pv == 0 && ssd_stage(layer, e, dv) != nullptr;
        if (!want) continue;
        mark[e] = 1u;
        uniq.push_back(e);
      }
      std::sort(uniq.begin() + first, uniq.end());
      if (pass == 0) n_res = (uint32_t)uniq.size();
    }
    if (!plan_on) {
      if (dv == 0 && route_trace().on())
        route_trace().dispatch(route_tag_, layer, nb_tok, sel, (uint32_t)total, uniq.data() + n_res,
                               (uint32_t)(uniq.size() - n_res));
      if (handled && skip_cnt > 0u) {
        for (size_t i = 0; i < total; ++i) {
          const uint32_t e = sel[i];
          if (e < n_expert_ && (plc_at(dv, layer, e) & kPlcSkipPeer) != 0ull) handled[i] = 1;
        }
      }
      if (uniq.empty()) { restore_pstage_used(dv); return; }
      for (size_t i = 0; i < total; ++i) {
        const uint32_t e = sel[i];
        if (e < n_expert_ && mark[e]) {
          ++counts[e];
          const uint64_t pv = plc_at(dv, layer, e);
          taken += ((pv & kPlcEpFull) != 0ull) ? 2u : 1u;
        }
      }
      if (!taken) {
        for (uint32_t e : uniq) { mark[e] = 0u; counts[e] = 0u; }
        restore_pstage_used(dv);
        return;
      }
    }

    AFF_HIP_CHECK(aff_set_device(devs_[dv]));
    hipStream_t st = (hipStream_t)streams[dv];
    bool block_waited_early = false;
    // If AFF_ROUTER_PRE_SHEXP=1 was opted in, join async batch_shexp (D.sstream) onto D.stream
    // immediately so D.sstream's D.b_y / D.b_q / D.b_block += writes can never race MoE kernels
    // or expert_scatter_slots.
    const uint32_t rps_mode = sp_router_pre_shexp_mode();
    if (block_wait_ev && block_wait_ev[dv] &&
        (rps_mode == 1u || (rps_mode == 2u && nb_tok <= 16u))) {
      AFF_HIP_CHECK(hipStreamWaitEvent(st, (hipEvent_t)block_wait_ev[dv], 0));
      if (block_wait_done) block_wait_done[dv] = 1u;
      block_waited_early = true;
    }
    if (plan_on && route[dv].ready && route[dv].ready != aff::p2p_route_done_token())
      AFF_HIP_CHECK(hipStreamWaitEvent(st, (hipEvent_t)route[dv].ready, 0));

    if (!plan_on) {
      grp.resize(taken);
      gwt.resize(taken);
      {
        uint32_t acc = 0;
        for (uint32_t e : uniq) {
          start[e] = acc;
          fill[e] = 0u;
          const bool is_ep = (plc_at(dv, layer, e) & kPlcEpFull) != 0ull;
          acc += is_ep ? (2u * counts[e]) : counts[e];
        }
      }
      for (size_t i = 0; i < total; ++i) {
        const uint32_t e = sel[i];
        if (e >= n_expert_ || !counts[e]) continue;
        const uint32_t at = start[e] + fill[e]++;
        grp[at] = (uint32_t)(i / k);
        gwt[at] = w[i];
        if ((plc_at(dv, layer, e) & kPlcEpFull) != 0ull) {
          const uint32_t at2 = at + counts[e];
          grp[at2] = (uint32_t)(i / k);
          gwt[at2] = w[i];
        }
        if (handled) handled[i] = 1;
      }
    } else {
      if (handled) std::memset(handled, 1, total);
    }

    RankState& Rst = rs[dv];
    Rst = RankState{};
    Rst.st = st;
    Rst.taken = taken;
    Rst.arena_ld = taken;
    Rst.ep_cnt = ep_cnt;
    Rst.skip_cnt = skip_cnt;
    uint32_t n_miss_tiles = 0;
    uint8_t* by_pref_slab = nullptr;
    uint32_t by_pref_cap = 0u;
    uint32_t by_pref_cap_dn = 0u;
    bool by_pref_split = false;
    bool has_pooled = false;
    uint32_t pref_min_tok = 0u;
    bool unified_dv = unified_stream;
    bool sdma_ring_on = false;
    bool dec_prestage_on = false;
    bool dec_prestage_sdma = false;
    bool hybrid_tile128_dv = false;
    uint8_t ep_mode = 0u;
    uint32_t arena_ld = taken;
    uint32_t plane_tiles_dv = 0u;
    uint32_t group4_off_dv = 0u;
    uint32_t group4_cap_dv = 0u;
    uint32_t dec_seq = 0u;
    uint32_t gu_bytes_raw = 0u;
    uint32_t dn_bytes_raw = 0u;
    uint32_t gu_stride_al = 0u;
    uint32_t dn_stride_al = 0u;
    size_t sdma_half_bytes = 0u;

    const ExpertShardLayout& Lshard =
        (tp_parts_ > 1 && layer < layer_shards_.size()) ? layer_shards_[layer] : shard_;

    if (plan_on) {
      has_pooled =
          I.pooled_layer_cnt.empty() ||
          ((dv * n_layer_ + layer) < I.pooled_layer_cnt.size() &&
           I.pooled_layer_cnt[dv * n_layer_ + layer] > 0u);

      // A3 (`AFF_BONUS_EP_FULL=1`): decode (nb_tok<=16, 2*k<=kMoePlanMaxK) runs dual-slot single-pass
      // (ep_mode=0); prefill runs Pass 1 (ep_mode=1) + Card-0 shard-1 Pass 2 (ep_mode=2).
      const bool ep_single_pass = (nb_tok <= 16u && (2u * k <= kMoePlanMaxK));
      ep_mode = ep_single_pass ? 0u : 1u;
      if (ep_mode == 0u && ep_cnt > 0u) {
        const uint32_t max_ep_extra = nb_tok * std::min<uint32_t>(k, ep_cnt);
        arena_ld = std::min<uint32_t>(256u, (uint32_t)total + max_ep_extra);
      } else {
        arena_ld = (uint32_t)total;
      }

      // A1 (`AFF_PREFILL_SDMA_RING=1`): wide prefill double-buffered hardware SDMA ring in D.b_y.
      gu_bytes_raw = Lshard.data_off[2];
      dn_bytes_raw =
          (Lshard.stride > Lshard.data_off[2]) ? (Lshard.stride - Lshard.data_off[2]) : 0u;
      gu_stride_al = (gu_bytes_raw + 255u) & ~255u;
      dn_stride_al = (dn_bytes_raw + 255u) & ~255u;
      sdma_half_bytes = pref_by_ptr_[dv] ? ((pref_by_bytes_[dv] / 2u) & ~size_t(255u)) : 0u;
      const bool sdma_ring_want =
          !capturing && !imat_on_ && pref_cap_ == 0u && has_pooled &&
          nb_tok >= sp_prefill_sdma_ring_min_tok() && sp_prefill_sdma_ring_enabled() &&
          pool_enabled() && pool_base() != nullptr && dv < 8 &&
          pref_by_ptr_[dv] != nullptr && gu_bytes_raw > 0u && dn_bytes_raw > 0u &&
          Lshard.scale_off[2] >= Lshard.data_off[2] &&
          (Lshard.rscale_off[2] == 0u || Lshard.rscale_off[2] >= Lshard.data_off[2]) &&
          sdma_half_bytes >= std::max<size_t>(gu_stride_al, dn_stride_al) &&
          n_expert_ <= kActExperts;

      // A4 (`AFF_DECODE_SDMA_PRESTAGE`):
      //   mode 1 (default) = Down-only SDMA prestage (6 borrowed slots/card) + single-stream res-first
      //   mode 2           = pure single-stream res-first (0 borrowed slots, 0 feeder threads)
      const bool moe_plan_narrow_on = AFF_CACHED_ENV_BOOL(sp_moe_plan_narrow_chk, [] {
        const char* s = std::getenv("AFF_MOE_PLAN_NARROW");
        return !s || !*s || std::strcmp(s, "0") != 0;
      }());
      const uint32_t dec_ps_mode = sp_decode_sdma_prestage_mode();
      const bool dec_ps_sdma_ready =
          (dec_ps_mode == 1u) && loan_eligible_ && dv < 8 && I.dec_ps[dv].n_slots > 0u &&
          I.dec_ps[dv].d_mail && I.dec_ps[dv].d_tags && I.dec_ps[dv].d_ptrs &&
          I.dec_ps[dv].d_tile_exp && I.dec_ps[dv].d_done_seq &&
          Lshard.stride > Lshard.data_off[2] && Lshard.scale_off[2] >= Lshard.data_off[2] &&
          (Lshard.rscale_off[2] == 0u || Lshard.rscale_off[2] >= Lshard.data_off[2]);
      const bool dec_prestage_want =
          !sdma_ring_want && !capturing && !imat_on_ && pref_cap_ == 0u &&
          nb_tok <= 16u && total <= kMoePlanNarrowMaxSlots && has_pooled &&
          route_tag_ != 'S' && moe_plan_narrow_on && ep_single_pass &&
          ((dec_ps_mode == 2u) || dec_ps_sdma_ready);

      const bool hybrid_tile128 = hybrid_tile128_enabled();
      hybrid_tile128_dv = hybrid_tile128;
      const bool res_tile128 = res_tile128_enabled() && (nb_tok >= sp_res_tile128_min());
      const bool use_bucket_caps = moe_bucket_caps_enabled();

      uint32_t sdma_cap0_dv = 0u;
      uint32_t sdma_cap1_dv = 0u;
      if (sdma_ring_want) {
        sdma_cap0_dv = kSdmaBatchMaxExp;
        sdma_cap1_dv = (uint32_t)(total / 33u) + kSdmaBatchMaxExp;
        if (ensure_loan_streams_and_stager() &&
            ensure_sdma_ring(dv, (size_t)sdma_cap0_dv + sdma_cap1_dv)) {
          sdma_ring_on = true;
        }
      }
      unified_dv = unified_stream && !sdma_ring_on && !dec_prestage_want;

      uint32_t gcap[8] = {}, goff[8] = {};
      uint32_t cap = 0, plane_tiles = 0;
      if (use_bucket_caps) {
        plane_tiles = moe_plan_bucket_caps(nb_tok, k, n_expert_, hybrid_tile128, gcap, res_tile128,
                                           unified_dv);
        if (ep_mode == 0u && ep_cnt > 0u) {
          const uint32_t ep_extra_tiles = std::min<uint32_t>(gcap[0], ep_cnt);
          gcap[0] += ep_extra_tiles;
          plane_tiles += ep_extra_tiles;
        }
        for (uint32_t g = 1; g < 8u; ++g) goff[g] = goff[g - 1] + gcap[g - 1];
        group4_off_dv = goff[4];
        group4_cap_dv = gcap[4];
      } else {
        cap = moe_plan_tile_cap(nb_tok, k, n_expert_);
        if (ep_mode == 0u && ep_cnt > 0u) {
          cap += std::min<uint32_t>(cap, ep_cnt);
        }
        plane_tiles = (unified_dv ? 4u : 8u) * cap;
        group4_off_dv = 4u * cap;
        group4_cap_dv = cap;
      }
      plane_tiles_dv = plane_tiles;
      if (!grow_w8a8(dv, arena_ld, plane_tiles, nb_tok, hidden, inter, nb_stride,
                     /*exact_cap=*/false, /*need_bpin=*/false)) {
        aff::ui::fatal("fatal: the routed arena would not grow to %u slots and %u tiles on "
                     "card %zu\n", arena_ld, plane_tiles, dv);
        std::abort();
      }
      // grow_w8a8 sets single_join_disjoint when barena_narrow_[dv] is true so bydn_ and
      // (bg_, bu_, bq8_, bqs_) are strictly disjoint even under AFF_BATCH_ARENA_ALIAS=1.
      dec_prestage_on = dec_prestage_want && (!barena_aliased_[dv] || barena_narrow_[dv]);
      dec_prestage_sdma = dec_prestage_on && dec_ps_sdma_ready;
      if (!plan_scratch(dv, (uint32_t)total)) {
        aff::ui::fatal("fatal: the plan scratch would not allocate on card %zu\n", dv);
        std::abort();
      }
      if (engine_on_ && !act_ring_ && !act_alloc()) {
        aff::ui::fatal("fatal: the activation ring would not allocate — the placement "
                     "engine cannot be fed without it and running it off a stale selection is "
                     "worse than not running it.\n");
        std::abort();
      }
      auto* const Tg = (ExpertTile*)btiles_[dv];
      MoePlanArgs A;
      A.sel = route[dv].sel; A.wt = route[dv].wt; A.plc = plc_[dv];
      A.layer = layer; A.nb_tok = nb_tok; A.k = k; A.n_expert = n_expert_;
      A.tok = (uint32_t*)btok_[dv]; A.wt_out = (float*)bwt_[dv];
      A.ord = (uint32_t*)bord_[dv]; A.run = (uint32_t*)brun_[dv];
      A.slot_col = plan_col_[dv]; A.tiles = Tg; A.counts = plan_cnt_[dv];
      A.status = plan_st_[dv];
      const bool prefill_freeze_plc = sp_prefill_freeze_plc_enabled();
      const bool plc_suffix_guard = sp_plc_suffix_guard_enabled() && nb_tok >= 8u && nb_tok <= 16u;
      const bool act_ring_v2 = sp_act_ring_v2_enabled();
      const bool freeze_plc = (prefill_freeze_plc && nb_tok > 16u) || plc_suffix_guard;
      A.act = (!freeze_plc && dv == 0) ? act_dev_ : nullptr;
      A.act_head = (A.act && act_ring_v2) ? act_dev_head_ : nullptr;
      A.sparse_act = act_ring_v2;
      A.shard = Lshard;
      A.bg = (uint16_t*)bg_[dv]; A.bu = (uint16_t*)bu_[dv]; A.bydn = (uint16_t*)bydn_[dv];
      A.arena_ld = arena_ld;
      A.ep_mode = ep_mode;
      A.has_ep_full = (ep_cnt > 0u);
      if (use_bucket_caps) {
        A.tile_cap = 0u;
        A.plane_stride = plane_tiles;
        for (uint32_t g = 0; g < 8u; ++g) {
          A.group_off[g] = goff[g];
          A.group_cap[g] = gcap[g];
        }
      } else {
        A.tile_cap = cap;
      }
      const uint32_t by_min_tok = sp_pref_by_min_tok();
      bool pref_miss_skip = false;
      if (sp_pref_miss_gate_enabled()) {
        const uint32_t layer_pooled_cnt =
            ((dv * n_layer_ + layer) < I.pooled_layer_cnt.size())
                ? I.pooled_layer_cnt[dv * n_layer_ + layer]
                : n_expert_;
        if (layer_pooled_cnt == 0u) {
          pref_miss_skip = true;
        } else if (sel && total > 0u) {
          uint32_t miss_slots = 0u;
          for (size_t s = 0; s < total; ++s) {
            const uint32_t e = sel[s];
            if (e < n_expert_) {
              const uint64_t pv = plc_at(dv, layer, e);
              if (pv != 0ull && (pv & (kPlcResident | kPlcSkipPeer)) == 0ull) ++miss_slots;
            }
          }
          if (miss_slots < total / 64u) pref_miss_skip = true;
        }
      }
      if (sdma_ring_on) {
        A.skip_pooled_tiles = true;
        A.pool_plan_out = I.sdma_d_pool_plan[dv];
        // Join any pending batch_shexp on D.sstream before recording D.b_y readiness for I.mv[dv].
        if (!block_waited_early && block_wait_ev && block_wait_ev[dv]) {
          AFF_HIP_CHECK(hipStreamWaitEvent(st, (hipEvent_t)block_wait_ev[dv], 0));
          if (block_wait_done) block_wait_done[dv] = 1u;
          block_waited_early = true;
        }
        AFF_HIP_CHECK(hipEventRecord(I.sdma_ev_by_ready[dv], st));
      } else if (dec_prestage_sdma) {
        if (dv < I.loan_need_barrier.size() && I.loan_need_barrier[dv]) {
          std::lock_guard<std::mutex> mv_lk(I.mv_mu[dv]);
          if (I.loan_prefill_barrier[dv] && dv < I.mv.size() && I.mv[dv]) {
            AFF_HIP_CHECK(hipEventRecord(I.loan_prefill_barrier[dv], st));
            AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], I.loan_prefill_barrier[dv], 0));
          }
          I.loan_need_barrier[dv] = 0u;
        }
        auto& Dps = I.dec_ps[dv];
        dec_seq = ++Dps.next_seq;
        if (dec_seq == 0u) dec_seq = ++Dps.next_seq;
        A.dec_mail = Dps.d_mail;
        A.dec_mail_head = Dps.d_mail_head;
        A.dec_mail_seq = dec_seq;
        A.pool_tile_exp = Dps.d_tile_exp;
      } else if (!pref_miss_skip && !dec_prestage_on && pref_cap_ > 0u && has_pooled) {
        A.pref_slab = d_pref_slab_[dv];
        A.pref_src  = d_pref_src_[dv];
        A.pref_cap  = pref_cap_;
      } else if (!pref_miss_skip && has_pooled && nb_tok > 16u && nb_tok >= by_min_tok &&
                 d_pref_src_[dv] && sp_pref_by_stage_enabled() && pref_by_ptr_[dv] &&
                 Lshard.stride > 0u) {
        const uint32_t single_cap =
            (pref_by_bytes_[dv] >= Lshard.stride)
                ? std::min<uint32_t>(128u, (uint32_t)(pref_by_bytes_[dv] / Lshard.stride))
                : 0u;
        const uint32_t layer_pooled =
            ((dv * n_layer_ + layer) < I.pooled_layer_cnt.size())
                ? I.pooled_layer_cnt[dv * n_layer_ + layer]
                : n_expert_;
        const uint32_t n_cand_bound = std::min<uint32_t>(layer_pooled, (uint32_t)total);
        const bool want_split =
            (unified_dv ? sp_pref_by_split_unified_enabled()
                        : sp_pref_by_split_phase_enabled()) &&
            nb_tok >= sp_pref_by_split_min_tok() && n_cand_bound > single_cap &&
            Lshard.data_off[2] > 0u && Lshard.stride > Lshard.data_off[2];
        if (want_split) {
          const uint32_t gu_stride = Lshard.data_off[2];
          const uint32_t dn_stride = Lshard.stride - Lshard.data_off[2];
          if (pref_by_bytes_[dv] >= std::max(gu_stride, dn_stride)) {
            by_pref_slab = (uint8_t*)pref_by_ptr_[dv];
            by_pref_cap = std::min<uint32_t>(128u, (uint32_t)(pref_by_bytes_[dv] / gu_stride));
            by_pref_cap_dn = std::min<uint32_t>(128u, (uint32_t)(pref_by_bytes_[dv] / dn_stride));
            by_pref_split = true;
            A.pref_slab = by_pref_slab;
            A.pref_src  = d_pref_src_[dv];
            A.pref_cap  = by_pref_cap;
            A.pref_cap_dn = by_pref_cap_dn;
            A.pref_min_tok = by_min_tok;
            pref_min_tok = by_min_tok;
          }
        } else if (single_cap > 0u) {
          by_pref_slab = (uint8_t*)pref_by_ptr_[dv];
          by_pref_cap = single_cap;
          A.pref_slab = by_pref_slab;
          A.pref_src  = d_pref_src_[dv];
          A.pref_cap  = by_pref_cap;
          A.pref_min_tok = by_min_tok;
          pref_min_tok = by_min_tok;
        }
      }
      if (by_pref_slab && !block_waited_early && block_wait_ev && block_wait_ev[dv]) {
        AFF_HIP_CHECK(hipStreamWaitEvent(st, (hipEvent_t)block_wait_ev[dv], 0));
        if (block_wait_done) block_wait_done[dv] = 1u;
        block_waited_early = true;
      }
      A.hybrid_tile128 = hybrid_tile128;
      A.res_tile128 = res_tile128;
      A.unified_stream = unified_dv;
      A.dn_slot_major_dim = dn_slot_major ? hidden : 0u;
      Rst.plan_args = A;
      if (!moe_plan_hip(A, st)) {
        aff::ui::fatal("fatal: the plan kernel refused nb_tok %u k %u experts %u on card "
                     "%zu\n", nb_tok, k, n_expert_, dv);
        std::abort();
      }
      Rst.sdma_cap0 = sdma_cap0_dv;
      Rst.sdma_cap1 = sdma_cap1_dv;
      const uint32_t w_res = std::min<uint32_t>(nb_tok, res_tile128 ? 128u : kExpertWmmaTok);
      const uint32_t last_res = w_res > 64u ? 3u : moe_plan_last_group(nb_tok);
      const uint32_t w_hyb = std::min<uint32_t>(nb_tok, hybrid_tile128 ? 128u : kExpertWmmaTok);
      const uint32_t last_hyb = w_hyb > 64u ? 3u : moe_plan_last_group(nb_tok);
      uint64_t launched_tiles = 0;
      if (unified_dv) {
        const uint32_t last_b = has_pooled ? std::max(last_res, last_hyb) : last_res;
        for (uint32_t b = 0; b <= last_b; ++b) {
          const uint32_t gn = use_bucket_caps ? gcap[b] : cap;
          const uint32_t go = use_bucket_caps ? goff[b] : b * cap;
          GRP.n[b] = gn;
          GRP.max_nt[b] = moe_plan_group_max_nt(b);
          launched_tiles += gn;
          for (uint32_t pl = 0; pl < 3u; ++pl)
            GRP.base[b][pl] = Tg + (size_t)pl * plane_tiles + go;
        }
        n_miss_tiles = has_pooled
                           ? (use_bucket_caps ? (gcap[0] + gcap[1] + gcap[2] + gcap[3]) : cap)
                           : 0u;
      } else {
        const uint32_t n_cls = (has_pooled && !sdma_ring_on) ? 2u : 1u;
        for (uint32_t cls = 0; cls < n_cls; ++cls) {
          const uint32_t last_b = (cls == 0u) ? last_res : last_hyb;
          for (uint32_t b = 0; b <= last_b; ++b) {
            const uint32_t g = cls * 4u + b;
            const uint32_t gn = use_bucket_caps ? gcap[g] : cap;
            const uint32_t go = use_bucket_caps ? goff[g] : g * cap;
            GRP.n[g] = gn;
            GRP.max_nt[g] = moe_plan_group_max_nt(g);
            launched_tiles += gn;
            for (uint32_t pl = 0; pl < 3u; ++pl)
              GRP.base[g][pl] = Tg + (size_t)pl * plane_tiles + go;
          }
        }
        n_miss_tiles = (has_pooled && !sdma_ring_on)
                           ? (use_bucket_caps ? (gcap[4] + gcap[5] + gcap[6] + gcap[7]) : cap)
                           : 0u;
      }
      _xbucket.stop();
      trace::g_xt.taken[dv] += taken;
      trace::g_xt.tiles[dv] += launched_tiles;
    } else {
      struct Tile { uint32_t e, off, nt; uint32_t miss; uint8_t ep_shard; };
      static thread_local std::vector<Tile> tl;
      tl.clear();
      for (uint32_t j = 0; j < uniq.size(); ++j) {
        const uint32_t e = uniq[j], m = j < n_res ? 0u : 1u;
        const bool is_ep = (plc_at(dv, layer, e) & kPlcEpFull) != 0ull;
        for (uint32_t off = 0; off < counts[e]; off += kExpertWmmaTok)
          tl.push_back({e, start[e] + off, std::min<uint32_t>(kExpertWmmaTok, counts[e] - off), m, 0u});
        if (is_ep) {
          for (uint32_t off = 0; off < counts[e]; off += kExpertWmmaTok)
            tl.push_back({e, start[e] + counts[e] + off,
                          std::min<uint32_t>(kExpertWmmaTok, counts[e] - off), m, 1u});
        }
      }
      for (uint32_t e : uniq) { counts[e] = 0u; mark[e] = 0u; }
      auto bucket = [](uint32_t nt) { return nt <= 16u ? 0u : nt <= 32u ? 1u : nt <= 64u ? 2u : 3u; };
      auto grp8 = [&](const Tile& t) { return t.miss * 4u + bucket(t.nt); };
      std::stable_sort(tl.begin(), tl.end(),
                       [&](const Tile& a, const Tile& b) { return grp8(a) < grp8(b); });
      uint32_t bbeg[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, bmax[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      { uint32_t b = 0;
        for (uint32_t i = 0; i < tl.size(); ++i) {
          while (b < grp8(tl[i])) bbeg[++b] = i;
          bmax[b] = std::max(bmax[b], tl[i].nt);
        }
        while (b < 8) bbeg[++b] = (uint32_t)tl.size(); }
      const uint32_t nt_tiles = (uint32_t)tl.size();
      n_miss_tiles = nt_tiles - bbeg[4];
      has_pooled = (n_miss_tiles > 0u);

      h_ord.resize(taken);
      h_run.assign((size_t)nb_tok + 1, 0u);
      for (uint32_t s = 0; s < taken; ++s) ++h_run[grp[s] + 1];
      for (uint32_t t = 0; t < nb_tok; ++t) h_run[t + 1] += h_run[t];
      { static thread_local std::vector<uint32_t> fillt;
        fillt.assign(h_run.begin(), h_run.end() - 1);
        for (uint32_t s = 0; s < taken; ++s) h_ord[fillt[grp[s]]++] = s; }

      h_tok.resize((size_t)taken * 2);
      std::memcpy(h_tok.data(), grp.data(), (size_t)taken * sizeof(uint32_t));
      for (uint32_t s = 0; s < taken; ++s) h_tok[taken + s] = s;

      if (!grow_w8a8(dv, taken, nt_tiles, nb_tok, hidden, inter, nb_stride,
                     /*exact_cap=*/false, /*need_bpin=*/true)) {
        static bool said = false;
        if (!said) {
          said = true;
          size_t freeb = 0, totb = 0;
          (void)hipMemGetInfo(&freeb, &totb);
          aff::ui::err("batched routed arena FAILED to grow on card %zu (%u slots, %u tiles, chunk "
                       "%u, %.0f MiB free): the routed FFN is falling back to the host path.\n",
                       dv, taken, nt_tiles, nb_tok, freeb / 1048576.0);
        }
        restore_pstage_used(dv);
        alloc_failed = true;
        return;
      }
      auto* Tg = (ExpertTile*)btiles_[dv];
      h_tiles.resize((size_t)nt_tiles * 3);
      for (uint32_t i = 0; i < nt_tiles; ++i) {
        const uint64_t pv = plc_at(dv, layer, tl[i].e);
        uint8_t* base = (uint8_t*)(uintptr_t)(pv & kPlcAddrMask);
        if (!base) base = const_cast<uint8_t*>(ssd_stage(layer, tl[i].e, dv));
        if (tl[i].ep_shard == 1u && tp_parts_ > 1) base += layer_shards_[layer].stride;
        const DeviceExpert de =
            tp_parts_ > 1 ? make_shard(base, layer_shards_[layer]) : make_expert(base, layers_[layer]);
        const uint32_t off = tl[i].off, nt = tl[i].nt;
        auto set = [&](ExpertTile& t, const DeviceMatrix& m, const uint32_t* tok, void* y) {
          t.data = m.data; t.fields = m.scales; t.rscales = m.rscales;
          t.tok = tok; t.y = y; t.nt = nt; t.ld = taken;
        };
        set(h_tiles[i], de.gate, (const uint32_t*)btok_[dv] + off, (uint16_t*)bg_[dv] + off);
        set(h_tiles[nt_tiles + i], de.up, (const uint32_t*)btok_[dv] + off, (uint16_t*)bu_[dv] + off);
        set(h_tiles[2 * nt_tiles + i], de.down,
            (const uint32_t*)btok_[dv] + taken + off,
            dn_slot_major ? (void*)((uint16_t*)bydn_[dv] + (size_t)off * hidden)
                          : (void*)((uint16_t*)bydn_[dv] + off));
      }

      for (uint32_t b = 0; b < 8; ++b) {
        GRP.n[b] = bbeg[b + 1] - bbeg[b];
        GRP.max_nt[b] = bmax[b];
        for (uint32_t pl = 0; pl < 3; ++pl) GRP.base[b][pl] = Tg + pl * nt_tiles + bbeg[b];
      }

      _xbucket.stop();
      trace::g_xt.taken[dv] += taken;
      trace::g_xt.tiles[dv] += nt_tiles;
      for (uint32_t b = 0; b < 4; ++b)
        trace::g_xt.padded[dv] += (uint64_t)(bbeg[b + 1] - bbeg[b]) * bmax[b];

      { AFF_XTRACE((int)dv, 1, st);
      const size_t n_tok = (size_t)taken * 2 * sizeof(uint32_t);
      const size_t n_wt = (size_t)taken * sizeof(float);
      const size_t n_ord = (size_t)taken * sizeof(uint32_t);
      const size_t n_run = ((size_t)nb_tok + 1) * sizeof(uint32_t);
      const size_t n_tiles_b = h_tiles.size() * sizeof(ExpertTile);
      if (bpin_[dv]) {
        const uint32_t ps = bpin_next_[dv];
        bpin_next_[dv] = (ps + 1) % kPinSlots;
        AFF_BLOCK_AT(aff::BlockSite::PinRing, {
          if (nb_tok <= 16u && aff::aff_hip_spin_sync_mode() == 1u) {
            aff::aff_event_sync_hot((hipEvent_t)bpin_ev_[dv][ps]);
          } else {
            AFF_HIP_CHECK(hipEventSynchronize((hipEvent_t)bpin_ev_[dv][ps]));
          }
        });
        const PinLayout PL = pin_layout(bcap_tok_[dv], bcap_slot_[dv], bcap_nb_[dv], bcap_tile_[dv]);
        uint8_t* const slot = (uint8_t*)bpin_[dv] + (size_t)ps * bpin_stride_[dv];
        std::memcpy(slot + PL.tok, h_tok.data(), n_tok);
        std::memcpy(slot + PL.wt, gwt.data(), n_wt);
        std::memcpy(slot + PL.ord, h_ord.data(), n_ord);
        std::memcpy(slot + PL.run, h_run.data(), n_run);
        std::memcpy(slot + PL.tiles, h_tiles.data(), n_tiles_b);
        AFF_HIP_CHECK(hipMemcpyAsync(bpack_[dv], slot, PL.tiles + n_tiles_b, hipMemcpyHostToDevice,
                                     st));
        AFF_HIP_CHECK(hipEventRecord((hipEvent_t)bpin_ev_[dv][ps], st));
      } else {
        if (n_tok) AFF_HIP_CHECK(hipMemcpyAsync(btok_[dv], h_tok.data(), n_tok, hipMemcpyHostToDevice, st));
        if (n_wt) AFF_HIP_CHECK(hipMemcpyAsync(bwt_[dv], gwt.data(), n_wt, hipMemcpyHostToDevice, st));
        if (n_ord) AFF_HIP_CHECK(hipMemcpyAsync(bord_[dv], h_ord.data(), n_ord, hipMemcpyHostToDevice, st));
        if (n_run) AFF_HIP_CHECK(hipMemcpyAsync(brun_[dv], h_run.data(), n_run, hipMemcpyHostToDevice, st));
        if (n_tiles_b) AFF_HIP_CHECK(hipMemcpyAsync(btiles_[dv], h_tiles.data(), n_tiles_b, hipMemcpyHostToDevice, st));
        if (nb_tok <= 16u && aff::aff_hip_spin_sync_mode() == 1u &&
            dv < I.ev_hot_sync.size() && I.ev_hot_sync[dv]) {
          aff::aff_stream_sync_hot(st, I.ev_hot_sync[dv]);
        } else {
          AFF_HIP_CHECK(hipStreamSynchronize(st));
        }
      }
      (void)Tg; }
    }

    const bool split =
        !unified_dv && !sdma_ring_on && !dec_prestage_on &&
        ((nb_tok <= 16u) || prefill_hyb_split_enabled()) && n_miss_tiles &&
        I.hyb.size() > dv && I.hyb[dv];
    hipStream_t hyb = split ? I.hyb[dv] : st;
    const uint32_t es = split ? (uint32_t)(I.ev_seq[dv]++ % Impl::kEvSlots) : 0u;
    if (imat_on_ && route_tag_ == 'D' && plan_on && dv == 0 && d_imat_w13_ && d_imat_cnt_) {
      hipLaunchKernelGGL(imatrix_accum_x_kernel, dim3(nb_tok * k), dim3(256), 0, st,
                         route[0].sel, plan_col_[0], d_x[0], nb_tok, k, n_expert_, hidden,
                         nb_stride, d_imat_w13_ + (size_t)layer * n_expert_ * hidden,
                         d_imat_cnt_ + (size_t)layer * n_expert_);
      AFF_HIP_LAUNCH_CHECK();
    }
    const uint32_t q_gate = layer < layers_.size() ? (uint32_t)layers_[layer].gate.quant : 0u;
    const uint32_t q_up = layer < layers_.size() ? (uint32_t)layers_[layer].up.quant : 0u;
    const bool gu_mxfp4 = (q_gate == (uint32_t)AFF_MXFP4 || q_up == (uint32_t)AFF_MXFP4);
    const uint8_t* q8_ptr = nullptr;
    const float* qs_ptr = nullptr;
    { AFF_XTRACE((int)dv, 2, st);
    const bool reuse_norm_q8 = sp_reuse_norm_q8_enabled();
    const bool had_rot = sp_hadamard_rot_enabled() && !gu_mxfp4;
    if (!reuse_norm_q8 || had_rot ||
        !norm_q8_lookup(devs_[dv], d_x[dv], hidden, nb_stride, &q8_ptr, &qs_ptr)) {
      batch_quant_fp8_hip(d_x[dv], (uint8_t*)bq8_[dv], (float*)bqs_[dv], hidden, nb_stride, 0, st);
      q8_ptr = (const uint8_t*)bq8_[dv];
      qs_ptr = (const float*)bqs_[dv];
    }
    }
    if (split) {
      AFF_HIP_CHECK(hipEventRecord(I.ev_q[dv][es], st));
      AFF_HIP_CHECK(hipStreamWaitEvent(hyb, I.ev_q[dv][es], 0));
    }
    const bool fuse_gu_launch = sp_moe_fuse_gu_enabled() && (q_gate == q_up);
    const uint32_t q_down_p1 = layer < layers_.size() ? (uint32_t)layers_[layer].down.quant : 0u;
    const bool dn_allow_had_p1 = (q_down_p1 != (uint32_t)AFF_MXFP4);
    const bool had_env_p1 = AFF_CACHED_ENV_BOOL(sp_hadamard_rot, [] {
      const char* s = std::getenv("AFF_HADAMARD_ROT");
      return s && *s && *s != '0';
    }());
    const bool gu_had_p1 = dn_allow_had_p1 && had_env_p1;
    const bool try_fuse_gu_sw =
        fuse_gu_launch && !sdma_ring_on && !imat_on_ && !gu_had_p1 && moe_fuse_gu_swiglu_enabled() &&
        (inter & 127u) == 0u && (hidden & 127u) == 0u;
    auto all_buckets_fit_fuse = [&](uint32_t b0, uint32_t b1) -> bool {
      if (nb_tok <= 16u) return true;
      const char* s = std::getenv("AFF_MOE_FUSE_GU_SWIGLU");
      if (s && s[0] == '2' && s[1] == '\0') return true;
      for (uint32_t b = b0; b < b1; ++b) {
        if (GRP.n[b] && GRP.max_nt[b] > 16u) return false;
      }
      return true;
    };
    bool fused_res_gu = try_fuse_gu_sw && all_buckets_fit_fuse(0u, 4u);
    bool fused_pool_gu = try_fuse_gu_sw && all_buckets_fit_fuse(4u, 8u);
    const bool single_join =
        split && plan_on && !imat_on_ && sp_moe_single_join_enabled() && barena_narrow_[dv];

    auto launch_res_gu = [&] {
      AFF_XTRACE((int)dv, 3, st);
      for (uint32_t b = 0; b < 4; ++b) {
        if (!GRP.n[b]) continue;
        if (fused_res_gu &&
            expert_gemm_gu_swiglu_q8_hip(GRP.base[b][0], GRP.base[b][1], GRP.n[b], GRP.max_nt[b],
                                         q8_ptr, qs_ptr, I.d_cb[dv], (const uint32_t*)btok_[dv],
                                         (const float*)bwt_[dv], (uint8_t*)ba8_[dv],
                                         (float*)bas_[dv], inter, hidden, 1.0f, limit, st, q_gate,
                                         /*hadamard=*/gu_had_p1, /*allow_recon=*/!plan_on)) {
          continue;
        }
        fused_res_gu = false;
        if (fuse_gu_launch) {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], q8_ptr,
                               qs_ptr, I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/!plan_on, GRP.base[b][1], q_gate);
        } else {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], q8_ptr,
                               qs_ptr, I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/!plan_on, nullptr, q_gate);
          expert_gemm_wmma_hip(GRP.base[b][1], GRP.n[b], GRP.max_nt[b], q8_ptr,
                               qs_ptr, I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/!plan_on, nullptr, q_up);
        }
      }
    };
    auto launch_pool_copy_and_gu = [&] {
      if (sdma_ring_on || dec_prestage_on) return;
      AFF_XTRACE((int)dv, 8, hyb);
      if (plan_on && has_pooled && Rst.plan_args.pref_slab != nullptr) {
        if (pref_cap_ > 0u && d_pref_slab_[dv] && d_pref_src_[dv]) {
          moe_prefetch_pack_hip(d_pref_slab_[dv], d_pref_src_[dv], plan_st_[dv],
                                Lshard.stride, pref_cap_, hyb);
        } else if (nb_tok >= pref_min_tok && by_pref_split && by_pref_cap > 0u && by_pref_slab &&
                   d_pref_src_[dv]) {
          moe_prefetch_pack_hip(by_pref_slab, d_pref_src_[dv], plan_st_[dv],
                                Lshard.data_off[2], by_pref_cap, hyb, 0u, Lshard.data_off[2]);
        } else if (nb_tok >= pref_min_tok && by_pref_cap > 0u && by_pref_slab && d_pref_src_[dv]) {
          moe_prefetch_pack_hip(by_pref_slab, d_pref_src_[dv], plan_st_[dv],
                                Lshard.stride, by_pref_cap, hyb);
        }
      }
      for (uint32_t b = 4; b < 8; ++b) {
        if (!GRP.n[b]) continue;
        if (fused_pool_gu &&
            expert_gemm_gu_swiglu_q8_hip(GRP.base[b][0], GRP.base[b][1], GRP.n[b], GRP.max_nt[b],
                                         q8_ptr, qs_ptr, I.d_cb[dv], (const uint32_t*)btok_[dv],
                                         (const float*)bwt_[dv], (uint8_t*)ba8_[dv],
                                         (float*)bas_[dv], inter, hidden, 1.0f, limit, hyb, q_gate,
                                         /*hadamard=*/gu_had_p1, /*allow_recon=*/!plan_on)) {
          continue;
        }
        fused_pool_gu = false;
        if (fuse_gu_launch) {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], q8_ptr,
                               qs_ptr, I.d_cb[dv], inter, hidden, 1.0f, hyb, /*y_bf16=*/true,
                               /*allow_recon=*/!plan_on, GRP.base[b][1], q_gate);
        } else {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], q8_ptr,
                               qs_ptr, I.d_cb[dv], inter, hidden, 1.0f, hyb, /*y_bf16=*/true,
                               /*allow_recon=*/!plan_on, nullptr, q_gate);
          expert_gemm_wmma_hip(GRP.base[b][1], GRP.n[b], GRP.max_nt[b], q8_ptr,
                               qs_ptr, I.d_cb[dv], inter, hidden, 1.0f, hyb, /*y_bf16=*/true,
                               /*allow_recon=*/!plan_on, nullptr, q_up);
        }
      }
    };
    if (nb_tok > 16u && sp_prefill_copy_after_res_enabled()) {
      launch_res_gu();
      launch_pool_copy_and_gu();
    } else {
      launch_pool_copy_and_gu();
      launch_res_gu();
    }

    Rst.active = true;
    Rst.block_waited = block_waited_early;
    Rst.unified_dv = unified_dv;
    Rst.split = split;
    Rst.single_join = single_join;
    Rst.fuse_gu_launch = fuse_gu_launch;
    Rst.fused_res_gu = fused_res_gu;
    Rst.fused_pool_gu = fused_pool_gu;
    Rst.by_pref_split = by_pref_split;
    Rst.has_pooled = has_pooled;
    Rst.sdma_ring_on = sdma_ring_on;
    Rst.dec_prestage_on = dec_prestage_on;
    Rst.dec_prestage_sdma = dec_prestage_sdma;
    Rst.hybrid_tile128 = hybrid_tile128_dv;
    Rst.ep_mode = ep_mode;
    Rst.arena_ld = arena_ld;
    Rst.plane_tiles = plane_tiles_dv;
    Rst.group4_off = group4_off_dv;
    Rst.group4_cap = group4_cap_dv;
    Rst.dec_seq = dec_seq;
    Rst.q_gate = q_gate;
    Rst.q_up = q_up;
    if (ep_cnt == 0u && skip_cnt == 0u) {
      Rst.expect_min = (uint32_t)total;
      Rst.expect_max = (uint32_t)total;
    } else if (ep_mode == 1u && ep_cnt > 0u) {
      // Pass 2 (`ep_mode == 2`) runs last on plan_st_[dv] and takes 0..total slots.
      Rst.expect_min = 0u;
      Rst.expect_max = (uint32_t)total;
    } else if (ep_mode == 0u && ep_cnt > 0u) {
      Rst.expect_min = (skip_cnt > 0u) ? 0u : (uint32_t)total;
      Rst.expect_max = arena_ld;
    } else {
      Rst.expect_min = 0u;
      Rst.expect_max = (uint32_t)total;
    }
    Rst.n_miss_tiles = n_miss_tiles;
    Rst.es = es;
    Rst.pref_min_tok = pref_min_tok;
    Rst.by_pref_cap = by_pref_cap;
    Rst.by_pref_cap_dn = by_pref_cap_dn;
    Rst.gu_bytes_raw = gu_bytes_raw;
    Rst.dn_bytes_raw = dn_bytes_raw;
    Rst.gu_stride_al = gu_stride_al;
    Rst.dn_stride_al = dn_stride_al;
    Rst.sdma_half_bytes = sdma_half_bytes;
    Rst.by_pref_slab = by_pref_slab;
    Rst.q8_ptr = q8_ptr;
    Rst.qs_ptr = qs_ptr;
    Rst.hyb = hyb;
    Rst.GRP = GRP;
  };

  auto finish_scatter_and_ep2 = [&](size_t dv) {
    RankState& Rst = rs[dv];
    AFF_HIP_CHECK(aff_set_device(devs_[dv]));
    hipStream_t st = Rst.st;
    const uint32_t taken = Rst.taken;
    const uint32_t arena_ld = Rst.arena_ld ? Rst.arena_ld : taken;
    const Groups& GRP = Rst.GRP;
    const uint32_t q_down = layer < layers_.size() ? (uint32_t)layers_[layer].down.quant : 0u;
    const bool dn_allow_had = (q_down != (uint32_t)AFF_MXFP4);

    if (!Rst.block_waited && block_wait_ev && block_wait_ev[dv]) {
      AFF_HIP_CHECK(hipStreamWaitEvent(st, (hipEvent_t)block_wait_ev[dv], 0));
      if (block_wait_done) block_wait_done[dv] = 1u;
    }
    { AFF_XTRACE((int)dv, 6, st);
    if (summed_down) {
      expert_scatter_slots_summed_hip((const uint16_t*)bydn_[dv], d_block[dv], (const uint32_t*)bord_[dv],
                                      (const uint32_t*)brun_[dv], hidden, nb_tok, nb_stride, arena_ld,
                                      /*first_pass=*/false, st);
    } else {
      expert_scatter_slots_hip((const uint16_t*)bydn_[dv], d_block[dv], (const uint32_t*)bord_[dv],
                               (const uint32_t*)brun_[dv], hidden, nb_tok, nb_stride, arena_ld, st,
                               /*y_slot_major=*/dn_slot_major);
    } }
    if (nb_tok <= 16u && !capturing) {
      aff::aff_launch_cp_bridge(st);
    }

    // A3 (`AFF_BONUS_EP_FULL=1`, opt-in): Prefill Pass 2 on EP-Full owner card computes shard 1
    // of bonus_slab experts in VRAM and accumulates (+=) into d_block[dv].
    if (plan_on && Rst.ep_mode == 1u && Rst.ep_cnt > 0u) {
      MoePlanArgs A2 = Rst.plan_args;
      A2.ep_mode = 2u;
      A2.has_ep_full = true;
      A2.act = nullptr;
      A2.act_head = nullptr;
      A2.pref_slab = nullptr;
      A2.pref_src = nullptr;
      A2.pref_cap = 0u;
      A2.pref_cap_dn = 0u;
      A2.skip_pooled_tiles = false;
      A2.pool_plan_out = nullptr;
      A2.dec_mail = nullptr;
      A2.dec_mail_head = nullptr;
      A2.pool_tile_exp = nullptr;
      if (!moe_plan_hip(A2, st)) {
        aff::ui::fatal("fatal: EP-full Pass 2 plan refused on card %zu\n", dv);
        std::abort();
      }
      if (barena_aliased_[dv] && Rst.q8_ptr == (const uint8_t*)bq8_[dv]) {
        batch_quant_fp8_hip(d_x[dv], (uint8_t*)bq8_[dv], (float*)bqs_[dv], hidden, nb_stride, 0, st);
      }
      const bool had_env_ep2 = AFF_CACHED_ENV_BOOL(sp_hadamard_rot_ep2, [] {
        const char* s = std::getenv("AFF_HADAMARD_ROT");
        return s && *s && *s != '0';
      }());
      const bool gu_had_ep2 = dn_allow_had && had_env_ep2;
      bool fused_ep2 =
          Rst.fuse_gu_launch && !Rst.sdma_ring_on && !imat_on_ && !gu_had_ep2 &&
          moe_fuse_gu_swiglu_enabled() && (inter & 127u) == 0u && (hidden & 127u) == 0u;
      if (fused_ep2 && nb_tok > 16u) {
        const char* s = std::getenv("AFF_MOE_FUSE_GU_SWIGLU");
        if (!(s && s[0] == '2' && s[1] == '\0')) {
          for (uint32_t b = 0u; b < 4u; ++b) {
            if (GRP.n[b] && GRP.max_nt[b] > 16u) { fused_ep2 = false; break; }
          }
        }
      }
      { AFF_XTRACE((int)dv, 3, st);
      for (uint32_t b = 0; b < 4; ++b) {
        if (!GRP.n[b]) continue;
        if (fused_ep2 &&
            expert_gemm_gu_swiglu_q8_hip(GRP.base[b][0], GRP.base[b][1], GRP.n[b], GRP.max_nt[b],
                                         Rst.q8_ptr, Rst.qs_ptr, I.d_cb[dv],
                                         (const uint32_t*)btok_[dv], (const float*)bwt_[dv],
                                         (uint8_t*)ba8_[dv], (float*)bas_[dv], inter, hidden, 1.0f,
                                         limit, st, Rst.q_gate, /*hadamard=*/gu_had_ep2,
                                         /*allow_recon=*/false)) {
          continue;
        }
        fused_ep2 = false;
        if (Rst.fuse_gu_launch) {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], Rst.q8_ptr, Rst.qs_ptr,
                               I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/false, GRP.base[b][1], Rst.q_gate);
        } else {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], Rst.q8_ptr, Rst.qs_ptr,
                               I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/false, nullptr, Rst.q_gate);
          expert_gemm_wmma_hip(GRP.base[b][1], GRP.n[b], GRP.max_nt[b], Rst.q8_ptr, Rst.qs_ptr,
                               I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/false, nullptr, Rst.q_up);
        }
      } }
      if (!fused_ep2) {
        AFF_XTRACE((int)dv, 4, st);
        moe_swiglu_quant_split_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                   (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv],
                                   inter, plan_st_[dv], 2u, limit, st, arena_ld, dn_allow_had);
      }
      { AFF_XTRACE((int)dv, 5, st);
      for (uint32_t b = 0; b < 4; ++b) {
        if (!GRP.n[b]) continue;
        expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                             (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st,
                             /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                             /*y_slot_major=*/dn_slot_major);
      } }
      { AFF_XTRACE((int)dv, 6, st);
      if (summed_down) {
        expert_scatter_slots_summed_hip((const uint16_t*)bydn_[dv], d_block[dv],
                                        (const uint32_t*)bord_[dv], (const uint32_t*)brun_[dv],
                                        hidden, nb_tok, nb_stride, arena_ld,
                                        /*first_pass=*/false, st);
      } else {
        expert_scatter_slots_hip((const uint16_t*)bydn_[dv], d_block[dv],
                                 (const uint32_t*)bord_[dv], (const uint32_t*)brun_[dv], hidden,
                                 nb_tok, nb_stride, arena_ld, st, /*y_slot_major=*/dn_slot_major);
      } }
      if (nb_tok <= 16u && !capturing) {
        aff::aff_launch_cp_bridge(st);
      }
    }

    // A2 (`AFF_LOAN_ATTN_WINDOW=1`, opt-in): record MoE completion on D.stream so background
    // vram_loan / mover SDMA execute during the next layer's Attention window. Draft ('S') layers
    // do not trigger async host->VRAM promotions, so skip recording ev_moe_done by default there.
    if (!sp_loan_attn_post_p2_enabled() && !capturing && nb_tok <= 16u &&
        sp_loan_attn_window_enabled() &&
        (!sp_skip_draft_moe_evt_enabled() || route_tag_ != 'S') &&
        dv < I.ev_moe_done.size() && I.ev_moe_done[dv] && dv < kMaxGpuDevices) {
      AFF_HIP_CHECK(hipEventRecord(I.ev_moe_done[dv], st));
      I.ev_moe_done_valid[dv] = 1u;
    }

    taken_all += taken;
    restore_pstage_used(dv);
  };

  auto run_phase2 = [&](size_t dv) {
    RankState& Rst = rs[dv];
    if (!Rst.active || Rst.sdma_ring_on) return;
    AFF_HIP_CHECK(aff_set_device(devs_[dv]));
    hipStream_t st = Rst.st;
    hipStream_t hyb = Rst.hyb;
    const uint32_t es = Rst.es;
    const uint32_t taken = Rst.taken;
    const uint32_t arena_ld = Rst.arena_ld ? Rst.arena_ld : taken;
    const Groups& GRP = Rst.GRP;
    const uint32_t q_down = layer < layers_.size() ? (uint32_t)layers_[layer].down.quant : 0u;
    const bool dn_allow_had = (q_down != (uint32_t)AFF_MXFP4);
    const ExpertShardLayout& Lshard =
        (tp_parts_ > 1 && layer < layer_shards_.size()) ? layer_shards_[layer] : shard_;
    const bool need_split_swiglu = (Rst.ep_cnt > 0u || Rst.skip_cnt > 0u);

    auto launch_swiglu_all = [&] {
      AFF_XTRACE((int)dv, 4, st);
      if (plan_on && need_split_swiglu) {
        moe_swiglu_quant_split_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                   (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv],
                                   inter, plan_st_[dv], 2u, limit, st, arena_ld, dn_allow_had);
      } else {
        expert_swiglu_quant_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv], inter,
                                arena_ld, limit, st, dn_allow_had);
      }
    };

    if (Rst.dec_prestage_on) {
      // A4 (`AFF_DECODE_SDMA_PRESTAGE`):
      //   mode 1: Resident GU+Down -> Pooled GU+SwiGLU -> non-spinning Down-only check-once patch
      //           (~1,800-2,500 us window for 165-240 us Down SDMA!) -> Pooled Down -> mark_done.
      //   mode 2: Pure single-stream Resident-First -> Pooled-Second (0 borrowed slots, 0 mailbox).
      auto& Dps = I.dec_ps[dv];
      if (!Rst.fused_res_gu) {
        AFF_XTRACE((int)dv, 4, st);
        moe_swiglu_quant_split_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                   (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv],
                                   inter, plan_st_[dv], 0u, limit, st, arena_ld, dn_allow_had);
      }
      { AFF_XTRACE((int)dv, 5, st);
      for (uint32_t b = 0; b < 4; ++b) {
        if (!GRP.n[b]) continue;
        expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                             (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st,
                             /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                             /*y_slot_major=*/dn_slot_major);
      } }
      const bool had_env_dec = AFF_CACHED_ENV_BOOL(sp_hadamard_rot_dec, [] {
        const char* s = std::getenv("AFF_HADAMARD_ROT");
        return s && *s && *s != '0';
      }());
      const bool gu_had_dec = dn_allow_had && had_env_dec;
      bool fused_pool_dec =
          Rst.fuse_gu_launch && !imat_on_ && !gu_had_dec && moe_fuse_gu_swiglu_enabled() &&
          (inter & 127u) == 0u && (hidden & 127u) == 0u;
      if (fused_pool_dec && nb_tok > 16u) {
        const char* s = std::getenv("AFF_MOE_FUSE_GU_SWIGLU");
        if (!(s && s[0] == '2' && s[1] == '\0')) {
          for (uint32_t b = 4u; b < 8u; ++b) {
            if (GRP.n[b] && GRP.max_nt[b] > 16u) { fused_pool_dec = false; break; }
          }
        }
      }
      { AFF_XTRACE((int)dv, 8, st);
      for (uint32_t b = 4; b < 8; ++b) {
        if (!GRP.n[b]) continue;
        if (fused_pool_dec &&
            expert_gemm_gu_swiglu_q8_hip(GRP.base[b][0], GRP.base[b][1], GRP.n[b], GRP.max_nt[b],
                                         Rst.q8_ptr, Rst.qs_ptr, I.d_cb[dv],
                                         (const uint32_t*)btok_[dv], (const float*)bwt_[dv],
                                         (uint8_t*)ba8_[dv], (float*)bas_[dv], inter, hidden, 1.0f,
                                         limit, st, Rst.q_gate, /*hadamard=*/gu_had_dec,
                                         /*allow_recon=*/false)) {
          continue;
        }
        fused_pool_dec = false;
        if (Rst.fuse_gu_launch) {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], Rst.q8_ptr, Rst.qs_ptr,
                               I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/false, GRP.base[b][1], Rst.q_gate);
        } else {
          expert_gemm_wmma_hip(GRP.base[b][0], GRP.n[b], GRP.max_nt[b], Rst.q8_ptr, Rst.qs_ptr,
                               I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/false, nullptr, Rst.q_gate);
          expert_gemm_wmma_hip(GRP.base[b][1], GRP.n[b], GRP.max_nt[b], Rst.q8_ptr, Rst.qs_ptr,
                               I.d_cb[dv], inter, hidden, 1.0f, st, /*y_bf16=*/true,
                               /*allow_recon=*/false, nullptr, Rst.q_up);
        }
      } }
      if (!fused_pool_dec) {
        AFF_XTRACE((int)dv, 4, st);
        moe_swiglu_quant_split_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                   (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv],
                                   inter, plan_st_[dv], 1u, limit, st, arena_ld, dn_allow_had);
      }
      if (Rst.dec_prestage_sdma) {
        moe_patch_pooled_ptrs_hip((ExpertTile*)btiles_[dv], Rst.plane_tiles, Rst.group4_off,
                                  Rst.group4_cap, plan_cnt_[dv], Dps.d_tile_exp, Lshard,
                                  Dps.d_tags, Dps.d_ptrs, Dps.n_slots, Rst.dec_seq, layer,
                                  Dps.d_hits, st, /*down_only=*/true);
      }
      { AFF_XTRACE((int)dv, 9, st);
      for (uint32_t b = 4; b < 8; ++b) {
        if (!GRP.n[b]) continue;
        expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                             (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st,
                             /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                             /*y_slot_major=*/dn_slot_major);
      } }
      if (Rst.dec_prestage_sdma) {
        moe_dec_prestage_mark_done_hip(Dps.d_done_seq, Rst.dec_seq, st);
      }
      trace::g_xt.hyb_tiles[dv] += Rst.n_miss_tiles;
    } else if (Rst.single_join) {
      if (!Rst.fused_pool_gu) {
        AFF_XTRACE((int)dv, 4, hyb);
        moe_swiglu_quant_split_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                    (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv],
                                    inter, plan_st_[dv], 1u, limit, hyb, arena_ld, dn_allow_had);
      }
      { AFF_XTRACE((int)dv, 9, hyb);
      if (Rst.has_pooled && nb_tok >= Rst.pref_min_tok && Rst.by_pref_split &&
          Rst.by_pref_cap_dn > 0u && Rst.by_pref_slab && d_pref_src_[dv]) {
        const uint32_t dn_stride = Lshard.stride - Lshard.data_off[2];
        moe_prefetch_pack_hip(Rst.by_pref_slab, d_pref_src_[dv], plan_st_[dv],
                              dn_stride, Rst.by_pref_cap_dn, hyb, Lshard.data_off[2], dn_stride);
      }
      for (uint32_t b = 4; b < 8; ++b) {
        if (!GRP.n[b]) continue;
        expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                             (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, hyb,
                             /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                             /*y_slot_major=*/dn_slot_major);
      } }
      AFF_HIP_CHECK(hipEventRecord(I.ev_dn[dv][es], hyb));
      if (dv < I.last_ev_dn.size()) I.last_ev_dn[dv] = I.ev_dn[dv][es];
      if (!Rst.fused_res_gu) {
        AFF_XTRACE((int)dv, 4, st);
        moe_swiglu_quant_split_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                    (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv],
                                    inter, plan_st_[dv], 0u, limit, st, arena_ld, dn_allow_had);
      }
      { AFF_XTRACE((int)dv, 5, st);
      for (uint32_t b = 0; b < 4; ++b) {
        if (!GRP.n[b]) continue;
        expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                             (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st,
                             /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                             /*y_slot_major=*/dn_slot_major);
      } }
      AFF_HIP_CHECK(hipStreamWaitEvent(st, I.ev_dn[dv][es], 0));
      trace::g_xt.hyb_tiles[dv] += Rst.n_miss_tiles;
    } else {
      if (Rst.split) {
        AFF_HIP_CHECK(hipEventRecord(I.ev_gu[dv][es], hyb));
        AFF_HIP_CHECK(hipStreamWaitEvent(st, I.ev_gu[dv][es], 0));
      }
      if (!(Rst.fused_res_gu && (!Rst.has_pooled || Rst.fused_pool_gu))) {
        launch_swiglu_all();
      }
      if (imat_on_ && route_tag_ == 'D' && plan_on && dv < 8 && d_imat_w2_[dv]) {
        hipLaunchKernelGGL(imatrix_accum_swiglu_kernel, dim3(nb_tok * k), dim3(256), 0, st,
                           route[dv].sel, plan_col_[dv], (const uint16_t*)bg_[dv],
                           (const uint16_t*)bu_[dv], nb_tok, k, n_expert_, inter, arena_ld, limit,
                           d_imat_w2_[dv] + (size_t)layer * n_expert_ * inter);
        AFF_HIP_LAUNCH_CHECK();
      }
      // Launch Phase-2 down copy on hyb BEFORE waiting on ev_sw so the PCIe copy overlaps SwiGLU.
      { AFF_XTRACE((int)dv, 9, hyb);
      if (plan_on && Rst.has_pooled && nb_tok >= Rst.pref_min_tok && Rst.by_pref_split &&
          Rst.by_pref_cap_dn > 0u && Rst.by_pref_slab && d_pref_src_[dv]) {
        const uint32_t dn_stride = Lshard.stride - Lshard.data_off[2];
        moe_prefetch_pack_hip(Rst.by_pref_slab, d_pref_src_[dv], plan_st_[dv],
                              dn_stride, Rst.by_pref_cap_dn, hyb, Lshard.data_off[2], dn_stride);
      }
      if (Rst.split) {
        AFF_HIP_CHECK(hipEventRecord(I.ev_sw[dv][es], st));
        AFF_HIP_CHECK(hipStreamWaitEvent(hyb, I.ev_sw[dv][es], 0));
      }
      for (uint32_t b = 4; b < 8; ++b) {
        if (!GRP.n[b]) continue;
        expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                             (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, hyb, /*y_bf16=*/true,
                             /*allow_recon=*/!plan_on, nullptr, q_down,
                             /*y_slot_major=*/dn_slot_major);
      } }
      { AFF_XTRACE((int)dv, 5, st);
      for (uint32_t b = 0; b < 4; ++b) {
        if (!GRP.n[b]) continue;
        expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                             (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st, /*y_bf16=*/true,
                             /*allow_recon=*/!plan_on, nullptr, q_down,
                             /*y_slot_major=*/dn_slot_major);
      } }
      if (Rst.split) {
        AFF_HIP_CHECK(hipEventRecord(I.ev_dn[dv][es], hyb));
        AFF_HIP_CHECK(hipStreamWaitEvent(st, I.ev_dn[dv][es], 0));
        if (dv < I.last_ev_dn.size()) I.last_ev_dn[dv] = I.ev_dn[dv][es];
      }
      trace::g_xt.hyb_tiles[dv] += Rst.n_miss_tiles;
    }
    finish_scatter_and_ep2(dv);
  };

  // A1 v2 (`AFF_PREFILL_SDMA_RING=1`, Zero-Sync Interleaved Dual-PCIe3 Prefill SDMA Ring):
  // Zero hipEventSynchronize, zero D2H readback, zero H2D tile upload! GPU builds per-batch
  // tiles directly from device `I.sdma_d_pool_plan[dv]` while Card 0 & Card 1 interleave batches.
  auto run_phase2_sdma_v2 = [&] {
    const uint32_t q_down = layer < layers_.size() ? (uint32_t)layers_[layer].down.quant : 0u;
    const bool dn_allow_had = (q_down != (uint32_t)AFF_MXFP4);
    const ExpertShardLayout& Lshard =
        (tp_parts_ > 1 && layer < layer_shards_.size()) ? layer_shards_[layer] : shard_;
    const size_t R_lim = std::min<size_t>(R, 8u);

    static thread_local std::vector<uint16_t> pool_exps[8];
    uint32_t gu_batch_cap[8] = {}, dn_batch_cap[8] = {};
    uint32_t n_gu[8] = {}, n_dn[8] = {};
    uint8_t* ring_buf[8][2] = {};
    hipEvent_t ev_copy_slot[8][2] = {};
    hipEvent_t ev_comp_slot[8][2] = {};
    std::unique_lock<std::mutex> mv_lks[8];
    uint32_t max_n_gu = 0u, max_n_dn = 0u;

    auto next_copy_ev = [&](size_t dv) -> hipEvent_t {
      const uint32_t idx = I.sdma_ev_seq[dv]++ & (Impl::kSdmaEvRing - 1u);
      return I.sdma_ev_copy[dv][idx];
    };
    auto next_comp_ev = [&](size_t dv) -> hipEvent_t {
      const uint32_t idx = I.sdma_ev_seq[dv]++ & (Impl::kSdmaEvRing - 1u);
      return I.sdma_ev_comp[dv][idx];
    };
    auto issue_gu_batch = [&](size_t dv, uint32_t b) {
      const RankState& Rst = rs[dv];
      const uint32_t slot = b & 1u;
      const uint32_t np = (uint32_t)pool_exps[dv].size();
      const uint32_t e0 = b * gu_batch_cap[dv];
      const uint32_t e1 = std::min<uint32_t>(np, e0 + gu_batch_cap[dv]);
      const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * Lshard.stride : 0ull;
      uint8_t* const dst_base = ring_buf[dv][slot];
      hipStream_t mst = I.mv[dv];
      for (uint32_t i = e0; i < e1; ++i) {
        const uint8_t* src = pool_resident(layer, pool_exps[dv][i]);
        if (!src) {
          aff::ui::fatal("fatal: SDMA ring pooled expert (%u, %u) missing from host pool\n",
                         layer, (uint32_t)pool_exps[dv][i]);
          std::abort();
        }
        AFF_HIP_CHECK(hip_memcpy_h2d_pinchunk_async(
            dst_base + (size_t)(i - e0) * Rst.gu_stride_al, src + dv_off, Rst.gu_bytes_raw, mst));
      }
      hipEvent_t ev = next_copy_ev(dv);
      AFF_HIP_CHECK(hipEventRecord(ev, mst));
      sp_stage_kick(ev);
      if (hipStreamQuery(mst) != hipSuccess) (void)hipGetLastError();
      ev_copy_slot[dv][slot] = ev;
    };
    auto issue_dn_batch = [&](size_t dv, uint32_t b) {
      const RankState& Rst = rs[dv];
      const uint32_t slot = b & 1u;
      const uint32_t np = (uint32_t)pool_exps[dv].size();
      const uint32_t e0 = b * dn_batch_cap[dv];
      const uint32_t e1 = std::min<uint32_t>(np, e0 + dn_batch_cap[dv]);
      const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * Lshard.stride : 0ull;
      uint8_t* const dst_base = ring_buf[dv][slot];
      hipStream_t mst = I.mv[dv];
      for (uint32_t i = e0; i < e1; ++i) {
        const uint8_t* src = pool_resident(layer, pool_exps[dv][i]);
        AFF_HIP_CHECK(hip_memcpy_h2d_pinchunk_async(
            dst_base + (size_t)(i - e0) * Rst.dn_stride_al,
            src + dv_off + Lshard.data_off[2], Rst.dn_bytes_raw, mst));
      }
      hipEvent_t ev = next_copy_ev(dv);
      AFF_HIP_CHECK(hipEventRecord(ev, mst));
      sp_stage_kick(ev);
      if (hipStreamQuery(mst) != hipSuccess) (void)hipGetLastError();
      ev_copy_slot[dv][slot] = ev;
    };

    // 1. Collect static pooled expert lists from host plc_at() and prime Batch 0+1 on ALL cards!
    for (size_t dv = 0; dv < R_lim; ++dv) {
      const RankState& Rst = rs[dv];
      if (!Rst.active || !Rst.sdma_ring_on) continue;
      pool_exps[dv].clear();
      for (uint32_t e = 0u; e < n_expert_; ++e) {
        const uint64_t pv = plc_at(dv, layer, e);
        if (pv != 0ull && (pv & (kPlcResident | kPlcSkipPeer)) == 0ull) {
          pool_exps[dv].push_back((uint16_t)e);
        }
      }
      const uint32_t np = (uint32_t)pool_exps[dv].size();
      if (np == 0u) continue;
      ring_buf[dv][0] = (uint8_t*)pref_by_ptr_[dv];
      ring_buf[dv][1] = (uint8_t*)pref_by_ptr_[dv] + Rst.sdma_half_bytes;
      gu_batch_cap[dv] = std::min<uint32_t>(
          kSdmaBatchMaxExp,
          std::max<uint32_t>(1u, (uint32_t)(Rst.sdma_half_bytes / Rst.gu_stride_al)));
      dn_batch_cap[dv] = std::min<uint32_t>(
          kSdmaBatchMaxExp,
          std::max<uint32_t>(1u, (uint32_t)(Rst.sdma_half_bytes / Rst.dn_stride_al)));
      n_gu[dv] = (np + gu_batch_cap[dv] - 1u) / gu_batch_cap[dv];
      n_dn[dv] = (np + dn_batch_cap[dv] - 1u) / dn_batch_cap[dv];
      max_n_gu = std::max(max_n_gu, n_gu[dv]);
      max_n_dn = std::max(max_n_dn, n_dn[dv]);

      mv_lks[dv] = std::unique_lock<std::mutex>(I.mv_mu[dv]);
      AFF_HIP_CHECK(aff_set_device(devs_[dv]));
      AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], I.sdma_ev_by_ready[dv], 0));
      issue_gu_batch(dv, 0u);
      if (n_gu[dv] > 1u) issue_gu_batch(dv, 1u);
    }

    // 2. Interleaved Phase-1 Gate+Up across Card 0 and Card 1 (unfused WMMA, 0 host syncs!).
    for (uint32_t b = 0u; b < max_n_gu; ++b) {
      for (size_t dv = 0; dv < R_lim; ++dv) {
        if (b >= n_gu[dv]) continue;
        const RankState& Rst = rs[dv];
        AFF_HIP_CHECK(aff_set_device(devs_[dv]));
        hipStream_t st = Rst.st;
        const uint32_t slot = b & 1u;
        const uint32_t arena_ld = Rst.arena_ld ? Rst.arena_ld : Rst.taken;
        const uint32_t wmax = Rst.hybrid_tile128 ? 128u : kExpertWmmaTok;
        const uint32_t np = (uint32_t)pool_exps[dv].size();
        const uint32_t e0 = b * gu_batch_cap[dv];
        const uint32_t e1 = std::min<uint32_t>(np, e0 + gu_batch_cap[dv]);
        SdmaBatchExps bx{};
        bx.n_exp = e1 - e0;
        for (uint32_t i = 0u; i < bx.n_exp; ++i) bx.exps[i] = pool_exps[dv][e0 + i];
        const uint32_t cap0 = bx.n_exp;
        const uint32_t cap1 = Rst.sdma_cap1;
        const uint32_t pstride = cap0 + cap1;
        ExpertTile* const d_t = I.sdma_d_tiles[dv][slot];
        ExpertTile* const d_tg = d_t;
        ExpertTile* const d_tu = d_t + pstride;

        AFF_HIP_CHECK(hipStreamWaitEvent(st, ev_copy_slot[dv][slot], 0));
        { AFF_XTRACE((int)dv, 8, st);
        moe_sdma_build_batch_tiles_hip(
            bx, I.sdma_d_pool_plan[dv], ring_buf[dv][slot], Rst.gu_stride_al, Lshard,
            (const uint32_t*)btok_[dv], (uint16_t*)bg_[dv], (uint16_t*)bu_[dv],
            (uint16_t*)bydn_[dv], arena_ld, wmax, /*phase=*/0u,
            dn_slot_major ? hidden : 0u, d_t, cap0, cap1, st);
        auto launch_gu_bk = [&](uint32_t off, uint32_t cnt, uint32_t mnt) {
          if (!cnt) return;
          if (Rst.fuse_gu_launch) {
            expert_gemm_wmma_hip(d_tg + off, cnt, mnt, Rst.q8_ptr, Rst.qs_ptr, I.d_cb[dv], inter,
                                 hidden, 1.0f, st, /*y_bf16=*/true, /*allow_recon=*/false,
                                 d_tu + off, Rst.q_gate);
          } else {
            expert_gemm_wmma_hip(d_tg + off, cnt, mnt, Rst.q8_ptr, Rst.qs_ptr, I.d_cb[dv], inter,
                                 hidden, 1.0f, st, /*y_bf16=*/true, /*allow_recon=*/false,
                                 nullptr, Rst.q_gate);
            expert_gemm_wmma_hip(d_tu + off, cnt, mnt, Rst.q8_ptr, Rst.qs_ptr, I.d_cb[dv], inter,
                                 hidden, 1.0f, st, /*y_bf16=*/true, /*allow_recon=*/false,
                                 nullptr, Rst.q_up);
          }
        };
        launch_gu_bk(0u, cap0, 32u);
        launch_gu_bk(cap0, cap1, wmax);
        }
        hipEvent_t cev = next_comp_ev(dv);
        AFF_HIP_CHECK(hipEventRecord(cev, st));
        ev_comp_slot[dv][slot] = cev;
        if (b + 2u < n_gu[dv]) {
          AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], cev, 0));
          issue_gu_batch(dv, b + 2u);
        }
      }
    }

    // 3. SwiGLU + Prime Phase-2 Batch 0+1 Down SDMA + Resident Down on ALL cards!
    for (size_t dv = 0; dv < R_lim; ++dv) {
      const RankState& Rst = rs[dv];
      if (!Rst.active || !Rst.sdma_ring_on) continue;
      AFF_HIP_CHECK(aff_set_device(devs_[dv]));
      hipStream_t st = Rst.st;
      const uint32_t arena_ld = Rst.arena_ld ? Rst.arena_ld : Rst.taken;
      const bool need_split_swiglu = (Rst.ep_cnt > 0u || Rst.skip_cnt > 0u);
      { AFF_XTRACE((int)dv, 4, st);
      if (plan_on && need_split_swiglu) {
        moe_swiglu_quant_split_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                   (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv],
                                   inter, plan_st_[dv], 2u, limit, st, arena_ld, dn_allow_had);
      } else {
        expert_swiglu_quant_hip((const uint16_t*)bg_[dv], (const uint16_t*)bu_[dv],
                                (const float*)bwt_[dv], (uint8_t*)ba8_[dv], (float*)bas_[dv], inter,
                                arena_ld, limit, st, dn_allow_had);
      } }
      auto launch_sdma_dn_prime = [&] {
        if (n_dn[dv] > 0u) {
          if (ev_comp_slot[dv][0]) AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], ev_comp_slot[dv][0], 0));
          issue_dn_batch(dv, 0u);
        }
        if (n_dn[dv] > 1u) {
          if (ev_comp_slot[dv][1]) AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], ev_comp_slot[dv][1], 0));
          issue_dn_batch(dv, 1u);
        }
      };
      auto launch_sdma_res_dn = [&] {
        AFF_XTRACE((int)dv, 5, st);
        const Groups& GRP = Rst.GRP;
        for (uint32_t b = 0; b < 4; ++b) {
          if (!GRP.n[b]) continue;
          expert_gemm_wmma_hip(GRP.base[b][2], GRP.n[b], GRP.max_nt[b], (const uint8_t*)ba8_[dv],
                               (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st,
                               /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                               /*y_slot_major=*/dn_slot_major);
        }
      };
      if (sp_prefill_copy_after_res_enabled()) {
        launch_sdma_res_dn();
        launch_sdma_dn_prime();
      } else {
        launch_sdma_dn_prime();
        launch_sdma_res_dn();
      }
    }

    // 4. Interleaved Phase-2 Down across Card 0 and Card 1 (0 host syncs!).
    for (uint32_t b = 0u; b < max_n_dn; ++b) {
      for (size_t dv = 0; dv < R_lim; ++dv) {
        if (b >= n_dn[dv]) continue;
        const RankState& Rst = rs[dv];
        AFF_HIP_CHECK(aff_set_device(devs_[dv]));
        hipStream_t st = Rst.st;
        const uint32_t slot = b & 1u;
        const uint32_t arena_ld = Rst.arena_ld ? Rst.arena_ld : Rst.taken;
        const uint32_t wmax = Rst.hybrid_tile128 ? 128u : kExpertWmmaTok;
        const uint32_t np = (uint32_t)pool_exps[dv].size();
        const uint32_t e0 = b * dn_batch_cap[dv];
        const uint32_t e1 = std::min<uint32_t>(np, e0 + dn_batch_cap[dv]);
        SdmaBatchExps bx{};
        bx.n_exp = e1 - e0;
        for (uint32_t i = 0u; i < bx.n_exp; ++i) bx.exps[i] = pool_exps[dv][e0 + i];
        const uint32_t cap0 = bx.n_exp;
        const uint32_t cap1 = Rst.sdma_cap1;
        const uint32_t pstride = cap0 + cap1;
        ExpertTile* const d_t = I.sdma_d_tiles[dv][slot];
        ExpertTile* const d_td = d_t + (size_t)2u * pstride;

        AFF_HIP_CHECK(hipStreamWaitEvent(st, ev_copy_slot[dv][slot], 0));
        { AFF_XTRACE((int)dv, 9, st);
        moe_sdma_build_batch_tiles_hip(
            bx, I.sdma_d_pool_plan[dv], ring_buf[dv][slot], Rst.dn_stride_al, Lshard,
            (const uint32_t*)btok_[dv], (uint16_t*)bg_[dv], (uint16_t*)bu_[dv],
            (uint16_t*)bydn_[dv], arena_ld, wmax, /*phase=*/1u,
            dn_slot_major ? hidden : 0u, d_t, cap0, cap1, st);
        if (cap0) {
          expert_gemm_wmma_hip(d_td, cap0, 32u, (const uint8_t*)ba8_[dv],
                               (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st,
                               /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                               /*y_slot_major=*/dn_slot_major);
        }
        if (cap1) {
          expert_gemm_wmma_hip(d_td + cap0, cap1, wmax, (const uint8_t*)ba8_[dv],
                               (const float*)bas_[dv], I.d_cb[dv], hidden, inter, 1.0f, st,
                               /*y_bf16=*/true, /*allow_recon=*/false, nullptr, q_down,
                               /*y_slot_major=*/dn_slot_major);
        } }
        if (b + 2u < n_dn[dv]) {
          hipEvent_t cev = next_comp_ev(dv);
          AFF_HIP_CHECK(hipEventRecord(cev, st));
          AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], cev, 0));
          issue_dn_batch(dv, b + 2u);
        }
      }
    }

    // 5. Finalize scatter + stats across all SDMA-ring cards.
    for (size_t dv = 0; dv < R_lim; ++dv) {
      const RankState& Rst = rs[dv];
      if (!Rst.active || !Rst.sdma_ring_on) continue;
      if (!pool_exps[dv].empty()) {
        ++I.sdma_ring_layers;
        I.sdma_ring_bytes += (uint64_t)pool_exps[dv].size() * Lshard.stride;
      }
      finish_scatter_and_ep2(dv);
    }
  };

  const bool sdma_ring_possible =
      plan_on && !capturing && !imat_on_ && pref_cap_ == 0u &&
      nb_tok >= sp_prefill_sdma_ring_min_tok() && sp_prefill_sdma_ring_enabled();
  if (interleave_ranks || sdma_ring_possible) {
    bool any_sdma_ring = false;
    for (size_t dv = 0; dv < R; ++dv) {
      run_phase1(dv);
      if (rs[dv].active && rs[dv].sdma_ring_on) any_sdma_ring = true;
    }
    if (any_sdma_ring) run_phase2_sdma_v2();
    for (size_t dv = 0; dv < R; ++dv) run_phase2(dv);
  } else {
    for (size_t dv = 0; dv < R; ++dv) {
      run_phase1(dv);
      run_phase2(dv);
    }
  }
  if (alloc_failed) return taken_all;

  // Cross-layer lookahead SDMA overlap on I.mv[dv] runs after all ranks queue compute kernels.
  if (!capturing && nb_tok > 16u && pstage_cap_ > 0u && pool_full_ && sp_prefill_stager_enabled()) {
    const uint32_t next_l = (layer + 1u < n_layer_) ? (layer + 1u) : 0u;
    struct Cand { uint32_t idx; int64_t pslot; float heat; };
    static thread_local std::vector<Cand> cands;
    for (size_t dv = 0; dv < R; ++dv) {
      if (!d_x[dv] || !d_block[dv] || !streams[dv]) continue;
      if (dv >= I.pstage_slots.size() || I.pstage_slots[dv].empty() ||
          dv >= I.mv.size() || !I.mv[dv])
        continue;
      cands.clear();
      for (uint32_t e = 0; e < n_expert_; ++e) {
        const uint32_t nidx = next_l * n_expert_ + e;
        if (is_resident_on_card(dv, nidx)) continue;
        const int64_t ps = pool_slot_of(next_l, e);
        if (ps < 0) continue;
        bool already = false;
        for (const auto& s : I.pstage_slots[dv]) {
          if (s.staged && s.owner_idx == nidx) { already = true; break; }
        }
        if (already) continue;
        const float h = heat_.ready() ? heat_.heat(nidx) : 0.0f;
        cands.push_back({nidx, ps, h});
      }
      if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
          if (a.heat != b.heat) return a.heat > b.heat;
          return a.idx < b.idx;
        });
        size_t avail_slots = 0;
        for (const auto& s : I.pstage_slots[dv]) if (!s.staged) ++avail_slots;
        if (avail_slots < cands.size() && avail_slots > 0) cands.resize(avail_slots);
        if (avail_slots > 0) {
          // Grouped host-pool affinity: sort selected lookahead copies by ascending pool_slot.
          std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.pslot < b.pslot;
          });
          const uint64_t ss = slot_stride(next_l);
          const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * ss : 0ull;
          AFF_HIP_CHECK(aff_set_device(devs_[dv]));
          std::unique_lock<std::mutex> mv_lk;
          if (dv < 8) mv_lk = std::unique_lock<std::mutex>(I.mv_mu[dv]);
          size_t ci = 0;
          for (auto& s : I.pstage_slots[dv]) {
            if (s.staged || ci >= cands.size()) continue;
            const Cand& c = cands[ci++];
            const uint8_t* src = pool_resident(next_l, c.idx % n_expert_);
            if (!src) continue;
            if (s.use_pending && s.ev_use) {
              AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], s.ev_use, 0));
              s.use_pending = false;
            }
            AFF_HIP_CHECK(hip_memcpy_h2d_pinchunk_async(s.ptr, src + dv_off, ss, I.mv[dv]));
            if (s.ev_mv) {
              AFF_HIP_CHECK(hipEventRecord(s.ev_mv, I.mv[dv]));
              s.mv_pending = true;
              sp_stage_kick(s.ev_mv);
            }
            s.owner_idx = c.idx;
            s.pool_slot = (int32_t)c.pslot;
            s.staged = true;
            estats_.prefill_stage_bytes += ss;
          }
        }
      }
    }
  }

  // Also restore any staged slots if !plan_on skipped early (`uniq.empty()`): done safely if loop exited cleanly.
  if (sp_loan_attn_post_p2_enabled() && !capturing && nb_tok <= 16u &&
      sp_loan_attn_window_enabled() &&
      (!sp_skip_draft_moe_evt_enabled() || route_tag_ != 'S')) {
    for (size_t dv = 0; dv < R && dv < I.ev_moe_done.size() && dv < kMaxGpuDevices; ++dv) {
      if (rs[dv].active && rs[dv].st && I.ev_moe_done[dv]) {
        AFF_HIP_CHECK(aff_set_device(devs_[dv]));
        AFF_HIP_CHECK(hipEventRecord(I.ev_moe_done[dv], rs[dv].st));
        I.ev_moe_done_valid[dv] = 1u;
      }
    }
  }
  if (!capturing) ssd_stage_arm(streams);
  const bool plc_suffix_guard = sp_plc_suffix_guard_enabled() && nb_tok >= 8u && nb_tok <= 16u;
  if (engine_on_ && !capturing) {
    const bool prefill_freeze_plc = sp_prefill_freeze_plc_enabled();
    if (plc_suffix_guard) {
      // Wide suffix burst guard: skip placement engine tick/moves during nb_tok in [8, 16].
    } else if (prefill_freeze_plc && nb_tok > 16u) {
      engine_retire(streams);
      if (plan_on) act_drain();
    } else if (!pstage_active_) {
      if (lead_ok) {
        engine_tick(layer, sel, total, streams, plan_on);
      } else {
        // A2 (`AFF_LEAD_GATE_NONBLOCK=1`): lazily retire completed moves via non-blocking
        // hipEventQuery without issuing new moves while lead exceeds max_lead_blocks.
        engine_retire(streams);
      }
    }
  }
  if (!capturing && !plc_suffix_guard && nb_tok <= 16u && loan_eligible_ && pool_full_ &&
      sp_vram_loan_enabled() && route_tag_ != 'S') {
    loan_tick_admit(streams);
  }
  std::fill_n(I.last_ev_dn.begin(), R, nullptr);
  I.ev_moe_done_valid.fill(0u);

  // ---- what the card says about the plan, read BEHIND the issue frontier -------------------------
  //
  // Two things are fatal and neither can be checked where it happens: a slot whose expert is on the
  // SSD tier, which the dispatch has no way to compute, and a class that overflowed `tile_cap`,
  // which silently drops tiles. Both are counters the kernel bumps and nobody reads on the hot path.
  //
  // Read every 512th call and WITHOUT a synchronise: whatever has landed by then is what gets seen,
  // and one stale read costs at most another 512 layers before the next. The point is that the
  // process stops rather than emitting wrong text for a whole run — not that it stops on the exact
  // layer. Checking per layer is what the drain was for.
  if (plan_on && !capturing && impl_->plan_any_inflight) {
    bool still = false;
    for (size_t dv = 0; dv < R && dv < 8; ++dv) {
      if (!impl_->plan_inflight[dv]) continue;
      if (aff_set_device(devs_[dv]) != hipSuccess) { still = true; continue; }
      const hipError_t q = hipEventQuery(impl_->plan_ev[dv]);
      if (q == hipErrorNotReady) {
        (void)hipGetLastError();
        still = true;
        continue;
      }
      impl_->plan_inflight[dv] = false;
      if (q != hipSuccess) {
        (void)hipGetLastError();
        continue;
      }
      const MoePlanStatus S = *impl_->plan_h_st[dv];
      if (S.bad > plan_bad_ || S.over > plan_over_) {
        aff::ui::err("fatal: the device dispatch could not place %u routed (token, expert) slots "
                     "on card %zu (%u tile overflows). A slot with no address is on the SSD tier "
                     "and nothing can compute it — raise %s.\n", S.bad, dv, S.over,
                     // Which model, and therefore which knob: the draft's tier is sized at load and
                     // refuses to start with anything on disk, so `bad` on tag 'S' means the pool
                     // lost slots after that check rather than never having had them.
                     route_tag_ == 'S' ? "--host-pool-reserve-mib, or --dspark-placement vram"
                                       : "--host-pool-mib");
        std::abort();
      }
      if (S.taken < impl_->plan_expect_min[dv] || S.taken > impl_->plan_expect_max[dv]) {
        aff::ui::fatal("fatal: the device dispatch took %u slots (expected [%u, %u]) on card %zu; "
                     "the arena width the host launched with is wrong.\n", S.taken,
                     impl_->plan_expect_min[dv], impl_->plan_expect_max[dv], dv);
        std::abort();
      }
    }
    impl_->plan_any_inflight = still;
  }
  if (plan_on && !capturing && (++plan_calls_ & 511u) == 0u) {
    for (size_t dv = 0; dv < R && dv < 8; ++dv) {
      if (impl_->plan_inflight[dv] || !plan_st_[dv] || !rs[dv].active) continue;
      if (aff_set_device(devs_[dv]) != hipSuccess) continue;
      if (!impl_->plan_h_st[dv] &&
          hipHostMalloc((void**)&impl_->plan_h_st[dv], sizeof(MoePlanStatus),
                        hipHostMallocDefault) != hipSuccess)
        continue;
      if (!impl_->plan_ev[dv] &&
          hipEventCreateWithFlags(&impl_->plan_ev[dv], hipEventDisableTiming) != hipSuccess)
        continue;
      hipStream_t st = (hipStream_t)streams[dv];
      impl_->plan_expect_total[dv] = (uint32_t)total;
      impl_->plan_expect_min[dv] = rs[dv].expect_min;
      impl_->plan_expect_max[dv] = rs[dv].expect_max;
      if (hipMemcpyAsync(impl_->plan_h_st[dv], plan_st_[dv], sizeof(MoePlanStatus),
                         hipMemcpyDeviceToHost, st) == hipSuccess &&
          hipEventRecord(impl_->plan_ev[dv], st) == hipSuccess) {
        impl_->plan_inflight[dv] = true;
        impl_->plan_any_inflight = true;
      }
    }
  }

  return taken_all;
}

// ================================================================================================
// The placement engine
// ================================================================================================

bool StaticPlacement::placement_engine_init(HostExpertPool* pool,
                                            const PlacementEngineConfig& cfg, std::string* err) {
  return placement_engine_init_view(make_cpp_pool_view(pool), cfg, err);
}

bool StaticPlacement::placement_engine_init_view(const HostPoolView& pool,
                                                 const PlacementEngineConfig& cfg,
                                                 std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  if (!enabled_ || !impl_) return fail("placement is not enabled");
  if (cfg.strategy == PlacementEngineConfig::Strategy::Static) {
    // Not an error and not an engine. The static arm is the control every heat measurement is
    // against, and it is exactly today's code path with nothing added to it — no shadow slots
    // touched, no stream created, no per-tick work. That is what makes the A/B a fair one.
    engine_on_ = false;
    return true;
  }
  // ---- the refusals, and each of them is a real impossibility rather than a preference ----------
  // A slab slot has to be layer- AND card-agnostic for the mover's bookkeeping to hold, which
  // needs every card to hold a piece of every resident expert. The TP split gives that at two
  // cards; ONE card gives it trivially, because the only card holds the whole of every resident
  // expert and "which card" was never a question. Anything else — three or more cards with whole
  // experts spread across them — genuinely does not, and is refused.
  if (tp_parts_ <= 1 && devs_.size() != 1)
    return fail("the placement engine needs either the TP=2 expert shard split or a single card: "
                "a slab slot is only layer- and card-agnostic when every card holds a piece of "
                "every resident expert");
  const bool pool_ok = (pool.base != nullptr && pool.bytes > 0);
  if (!pool_ok || !pool_registered_) {
    if (stats_.resident_experts >= stats_.total_experts) {
      aff::ui::out("placement engine: all %llu experts resident in VRAM and host pool is disabled; "
                   "falling back to static placement\n",
                   (unsigned long long)stats_.resident_experts);
      ecfg_.strategy = PlacementEngineConfig::Strategy::Static;
      engine_on_ = false;
      return true;
    }
    return fail("the placement engine needs the registered host pool — a demoted expert's bytes "
                "have nowhere else to go");
  }
  if (!shadow_slots_)
    return fail("no shadow slab slots reserved; call reserve_shadow_slots() before init()");
  // Read directly rather than through Model::force_resident_routing(), to keep this file off
  // model.h. It is the same switch — model.h owns what it MEANS, and what it means is the reason
  // this is fatal: the flag rewrites the router's top-k to whatever is resident, so with a
  // placement that moves, the generated text becomes a function of when a transfer happened to
  // land. Two runs of the same binary would produce different text and neither would be wrong.
  if (const char* fr = std::getenv("AFF_FORCE_RESIDENT"); fr && *fr && *fr != '0')
    return fail("AFF_FORCE_RESIDENT confines routing to whatever is resident, and the engine moves "
                "what is resident — together they make the generated text a function of transfer "
                "timing. Run one or the other");

  pool_view_ = pool;
  pool_mut_ready_ = pool_ok;
  ecfg_ = cfg;
  if (n_cls_ > 1u && ecfg_.heat.cooldown_steps == 0u) {
    ecfg_.heat.cooldown_steps = sp_plc_cooldown_steps();
  }
  estats_ = {};
  reported_ = false;
  Impl& I = *impl_;
  const size_t R = devs_.size();

  // The strategy's tier map starts as a mirror of what load produced, and `Ssd` is the default in
  // init() rather than an afterthought: an expert that is in neither table is on disk, and the
  // strategy has to know not to pick it.
  heat_.init(n_layer_, n_expert_, ecfg_.heat);
  resident_now_ = 0;
  uint64_t pooled = 0, ssd = 0;
  bool all_in_pool = true;
  for (uint32_t l = 0; l < n_layer_; ++l)
    for (uint32_t e = 0; e < n_expert_; ++e) {
      const uint32_t idx = l * n_expert_ + e;
      const bool split_prot =
          idx < elastic_split_protected_.size() && elastic_split_protected_[idx] != 0u;
      if (is_v41_massive_expert(n_layer_, n_expert_, idx) || split_prot)
        heat_.set_protected(idx, true);
      const bool in_pool = pool_slot_of(l, e) >= 0;
      all_in_pool &= in_pool;
      if (device_of_[idx] >= 0) { heat_.set_tier(idx, ExpertTier::Vram); ++resident_now_; }
      else if (in_pool) { heat_.set_tier(idx, ExpertTier::Pool); ++pooled; }
      else { heat_.set_tier(idx, ExpertTier::Ssd); ++ssd; }
    }
  pool_full_ = all_in_pool && (n_layer_ * n_expert_ > 0u);
  resident_target_ = resident_now_;
  heat_.resident_per_layer(&resident_at_load_);
  ever_moved_.assign((size_t)n_layer_ * n_expert_, 0u);

  const size_t n_total = (size_t)n_layer_ * n_expert_;
  I.mv_busy.assign(n_total, 0u);
  I.mv_cooldown_until.assign(n_total, 0ull);
  I.mv_demand.clear();
  I.mv_demand_seen.assign(n_total, 0u);

  // Under vram_elastic_, shadow slots sit at [0, cls_shadow_[c]) per class so incremental shrink
  // preserves them; check cls_slot_owner_ across all cards for free slots below min(cls_active_slots_).
  I.free_slab_cls.assign(n_cls_, {});
  uint64_t total_shadow = 0;
  for (uint32_t c = 0; c < n_cls_; ++c) {
    total_shadow += cls_shadow_[c];
    if (vram_elastic_ && !cls_active_slots_.empty()) {
      uint64_t lim = UINT64_MAX;
      for (size_t dv = 0; dv < R && dv < cls_active_slots_.size(); ++dv) {
        if (c < cls_active_slots_[dv].size()) lim = std::min(lim, cls_active_slots_[dv][c]);
      }
      if (lim == UINT64_MAX) lim = 0;
      for (uint64_t s = 0; s < lim; ++s) {
        bool free_all = true;
        for (size_t dv = 0; dv < R; ++dv) {
          if (dv < cls_slot_owner_.size() && c < cls_slot_owner_[dv].size() &&
              s < cls_slot_owner_[dv][c].size() && cls_slot_owner_[dv][c][s] != UINT32_MAX) {
            free_all = false;
            break;
          }
        }
        if (free_all) I.free_slab_cls[c].push_back(s);
      }
    } else if (!cls_full_slots_.empty() && c < cls_full_slots_[0].size() &&
               cls_full_slots_[0][c] >= cls_shadow_[c]) {
      const uint64_t base_sh = cls_full_slots_[0][c] - cls_shadow_[c];
      for (uint32_t s = 0; s < cls_shadow_[c]; ++s) I.free_slab_cls[c].push_back(base_sh + s);
    }
  }
  I.free_pool.clear();

  if (I.mv.size() < R) I.mv.resize(R, nullptr);
  if (I.ev_layer.size() < R) I.ev_layer.resize(R, nullptr);
  for (size_t i = 0; i < R; ++i) {
    if (aff_set_device_force(devs_[i]) != hipSuccess) return fail("hipSetDevice failed for the mover");
    if (!I.mv[i] && hipStreamCreateWithFlags(&I.mv[i], hipStreamNonBlocking) != hipSuccess)
      return fail("could not create the mover stream");
    if (!I.ev_layer[i] &&
        hipEventCreateWithFlags(&I.ev_layer[i], hipEventDisableTiming) != hipSuccess)
      return fail("could not create the mover's layer-boundary event");
  }

  // One record per shadow slot is the natural bound for bounded pools; under `pool_full_`
  // zero-D2H demotes can issue concurrently with promotes, so size to `total_shadow * 2`.
  const uint32_t move_slots = (uint32_t)(pool_full_ ? total_shadow * 2u : total_shadow);
  I.moves.assign(move_slots, Impl::Move{});

  for (uint32_t m = 0; m < move_slots; ++m) {
    for (size_t i = 0; i < R; ++i) {
      if (aff_set_device_force(devs_[i]) != hipSuccess) return fail("hipSetDevice failed for a move event");
      if (hipEventCreateWithFlags(&I.moves[m].ev[i], hipEventDisableTiming) != hipSuccess)
        return fail("could not create a move event");
    }
  }

  I.bonus_evict_heat.assign(R * n_cls_, 0.0f);
  I.bonus_evict_want.assign(R * n_cls_, 0u);
  for (auto& br : I.bonus_retires) {
    if (br.ev && br.dv < R) {
      (void)aff_set_device_force(devs_[br.dv]);
      (void)hipEventDestroy(br.ev);
    }
  }
  I.bonus_retires.clear();
  for (size_t i = 0; i < R; ++i) {
    if (i < I.bonus_slots.size() && I.bonus_slots[i] > 0) {
      for (uint32_t c = 0; c < n_cls_; ++c) {
        if (c < I.bonus_busy[i].size()) std::fill(I.bonus_busy[i][c].begin(), I.bonus_busy[i][c].end(), 0u);
        if (c < I.free_bonus[i].size()) I.free_bonus[i][c].clear();
      }
      if (aff_set_device_force(devs_[i]) != hipSuccess) return fail("hipSetDevice failed for bonus retire");
      constexpr uint32_t kBonusRetireEvents = 16u;
      for (uint32_t k = 0; k < kBonusRetireEvents; ++k) {
        Impl::BonusRetire br;
        br.dv = i;
        if (hipEventCreateWithFlags(&br.ev, hipEventDisableTiming) != hipSuccess)
          return fail("could not create a bonus retire event");
        I.bonus_retires.push_back(br);
      }
    }
  }

  engine_on_ = true;
  if (pool_full_ && pref_cap_ == 0u && sp_prefill_stager_enabled() && pstage_cap_ == 0u)
    init_prefill_stager();
  aff::ui::err(// The strategy BY NAME: a banner that says "heat" whatever is running is how a
               // measurement ends up attributed to the arm that did not produce it.
               "placement engine: %s, %u shadow slots, %u move%s a layer%s\n"
               "                  at load %llu in VRAM / %llu pooled / %llu on ssd\n",
               cfg.strategy == PlacementEngineConfig::Strategy::Demand ? "demand" : "heat",
               shadow_slots_, cfg.moves_per_tick, cfg.moves_per_tick == 1 ? "" : "s",
               pool_full_ ? " (zero-D2H full immutable host pool)" : "",
               (unsigned long long)resident_now_, (unsigned long long)pooled,
               (unsigned long long)ssd);
  return true;
}

bool StaticPlacement::pick_same_class(uint32_t* promote, uint32_t* demote) const {
  if (!impl_ || !heat_.ready() || !heat_.warm() || !n_cls_ || !promote || !demote) return false;
  const Impl& I = *impl_;
  const uint64_t cur_ticks = heat_.ticks();
  const bool filter_free_slab = (n_cls_ > 1u || pool_full_ || I.free_pool.empty());
  const bool scale_gain = (n_cls_ > 1u && sp_plc_class_gain_scale_enabled() && min_slot_stride_ > 0ull);
  static thread_local std::vector<uint32_t> res_cnt;
  heat_.resident_per_layer(&res_cnt);

  static thread_local std::vector<uint32_t> best_up, best_dn, up_res, dn_res;
  static thread_local std::vector<float> up_h, dn_h;
  best_up.assign(n_cls_, UINT32_MAX);
  best_dn.assign(n_cls_, UINT32_MAX);
  up_h.assign(n_cls_, -1.0f);
  dn_h.assign(n_cls_, 0.0f);
  up_res.assign(n_cls_, 0u);
  dn_res.assign(n_cls_, 0u);

  for (uint32_t l = 0; l < n_layer_; ++l) {
    const uint32_t c = layer_class(l);
    if (c >= n_cls_) continue;
    if (filter_free_slab && (c >= I.free_slab_cls.size() || I.free_slab_cls[c].empty())) continue;
    const uint32_t lr = (l < res_cnt.size()) ? res_cnt[l] : 0u;
    const size_t base = (size_t)l * n_expert_;
    for (uint32_t e = 0; e < n_expert_; ++e) {
      const uint32_t i = (uint32_t)(base + e);
      if (i < I.mv_busy.size() && I.mv_busy[i]) continue;
      if (i < I.mv_cooldown_until.size() && cur_ticks < I.mv_cooldown_until[i]) continue;
      const ExpertTier t = heat_.tier(i);
      const float h = heat_.heat(i);
      if (t == ExpertTier::Pool) {
        if (is_decode_vram_resident_all_cards(i)) continue;
        if (best_up[c] == UINT32_MAX || h > up_h[c] || (h == up_h[c] && lr < up_res[c])) {
          best_up[c] = i; up_h[c] = h; up_res[c] = lr;
        }
      } else if (t == ExpertTier::Vram && !heat_.is_protected(i)) {
        if (best_dn[c] == UINT32_MAX || h < dn_h[c] || (h == dn_h[c] && lr > dn_res[c])) {
          best_dn[c] = i; dn_h[c] = h; dn_res[c] = lr;
        }
      }
    }
  }

  bool found = false;
  float best_gain_h = -1.0f;
  uint32_t win_up = 0, win_dn = 0;
  for (uint32_t c = 0; c < n_cls_; ++c) {
    if (filter_free_slab && (c >= I.free_slab_cls.size() || I.free_slab_cls[c].empty())) continue;
    float min_gain_c = ecfg_.heat.min_gain;
    if (scale_gain && c < cls_stride_.size()) {
      min_gain_c *= std::sqrt((float)cls_stride_[c] / (float)min_slot_stride_);
    }
    if (best_up[c] != UINT32_MAX && best_dn[c] != UINT32_MAX &&
        up_h[c] >= dn_h[c] * ecfg_.heat.hysteresis + min_gain_c) {
      if (!found || up_h[c] > best_gain_h) {
        found = true;
        best_gain_h = up_h[c];
        win_up = best_up[c];
        win_dn = best_dn[c];
      }
    }
  }
  if (!found) return false;
  *promote = win_up;
  *demote = win_dn;
  return true;
}

bool StaticPlacement::pick_demand_same_class(uint32_t* promote, uint32_t* demote) {
  if (!impl_ || !heat_.ready() || !heat_.warm() || !n_cls_ || !promote || !demote) return false;
  Impl& I = *impl_;
  if (I.mv_demand.empty()) return false;
  const uint32_t n_total = n_layer_ * n_expert_;
  const uint64_t cur_ticks = heat_.ticks();
  const bool filter_free_slab = (n_cls_ > 1u || pool_full_ || I.free_pool.empty());
  const bool scale_gain = (n_cls_ > 1u && sp_plc_class_gain_scale_enabled() && min_slot_stride_ > 0ull);
  static thread_local std::vector<uint32_t> res_cnt;
  heat_.resident_per_layer(&res_cnt);

  static thread_local std::vector<uint32_t> cold, cold_res;
  static thread_local std::vector<float> cold_h;
  cold.assign(n_cls_, UINT32_MAX);
  cold_h.assign(n_cls_, 0.0f);
  cold_res.assign(n_cls_, 0u);

  for (uint32_t l = 0; l < n_layer_; ++l) {
    const uint32_t c = layer_class(l);
    if (c >= n_cls_) continue;
    if (filter_free_slab && (c >= I.free_slab_cls.size() || I.free_slab_cls[c].empty())) continue;
    const uint32_t lr = (l < res_cnt.size()) ? res_cnt[l] : 0u;
    const size_t base = (size_t)l * n_expert_;
    for (uint32_t e = 0; e < n_expert_; ++e) {
      const uint32_t j = (uint32_t)(base + e);
      if (heat_.tier(j) != ExpertTier::Vram || heat_.is_protected(j)) continue;
      if (j < I.mv_busy.size() && I.mv_busy[j]) continue;
      if (j < I.mv_cooldown_until.size() && cur_ticks < I.mv_cooldown_until[j]) continue;
      const float h = heat_.heat(j);
      if (cold[c] == UINT32_MAX || h < cold_h[c] || (h == cold_h[c] && lr > cold_res[c])) {
        cold[c] = j;
        cold_h[c] = h;
        cold_res[c] = lr;
      }
    }
  }

  bool found = false;
  size_t write_pos = 0;
  size_t i = 0;
  for (; i < I.mv_demand.size(); ++i) {
    const uint32_t up = I.mv_demand[i];
    if (up >= n_total || heat_.tier(up) != ExpertTier::Pool ||
        is_decode_vram_resident_all_cards(up) ||
        (up < I.mv_busy.size() && I.mv_busy[up]) ||
        (up < I.mv_cooldown_until.size() && cur_ticks < I.mv_cooldown_until[up])) {
      if (up < I.mv_demand_seen.size()) I.mv_demand_seen[up] = 0u;
      continue;
    }
    const uint32_t c = layer_class(up / n_expert_);
    if (c >= n_cls_) {
      if (up < I.mv_demand_seen.size()) I.mv_demand_seen[up] = 0u;
      continue;
    }
    if (filter_free_slab && (c >= I.free_slab_cls.size() || I.free_slab_cls[c].empty())) {
      // Preserve demand candidate for class c while its shadow slab list is temporarily empty.
      I.mv_demand[write_pos++] = up;
      continue;
    }
    float min_gain_c = ecfg_.heat.min_gain;
    if (scale_gain && c < cls_stride_.size()) {
      min_gain_c *= std::sqrt((float)cls_stride_[c] / (float)min_slot_stride_);
    }
    // Match ExpertHeat::pick_demand(): unguarded 1-hit admission thrashes PCIe and starves loans.
    if (cold[c] == UINT32_MAX ||
        heat_.heat(up) < cold_h[c] * ecfg_.heat.hysteresis + min_gain_c) {
      if (up < I.mv_demand_seen.size()) I.mv_demand_seen[up] = 0u;
      continue;
    }
    *promote = up;
    *demote = cold[c];
    if (up < I.mv_demand_seen.size()) I.mv_demand_seen[up] = 0u;
    found = true;
    ++i;
    break;
  }
  for (; i < I.mv_demand.size(); ++i) {
    I.mv_demand[write_pos++] = I.mv_demand[i];
  }
  I.mv_demand.resize(write_pos);
  return found;
}

bool StaticPlacement::pick_hint_same_class(uint32_t idx, uint32_t* demote,
                                           const uint32_t* protect_list, uint32_t n_protect) const {
  if (!impl_ || !heat_.ready() || !n_cls_) return false;
  const Impl& I = *impl_;
  const uint32_t n_total = n_layer_ * n_expert_;
  if (idx >= n_total || heat_.tier(idx) != ExpertTier::Pool) return false;
  if (is_decode_vram_resident_all_cards(idx)) return false;
  if (idx < I.mv_busy.size() && I.mv_busy[idx]) return false;
  const uint32_t c = layer_class(idx / n_expert_);
  static thread_local std::vector<uint32_t> res_cnt;
  heat_.resident_per_layer(&res_cnt);
  auto is_prot_list = [&](uint32_t j) {
    for (uint32_t k = 0; k < n_protect; ++k) if (protect_list[k] == j) return true;
    return false;
  };
  uint32_t down = UINT32_MAX;
  float down_h = 0.0f;
  uint32_t down_res = 0;
  for (uint32_t j = 0; j < n_total; ++j) {
    if (layer_class(j / n_expert_) != c) continue;
    if (heat_.tier(j) != ExpertTier::Vram || heat_.is_protected(j)) continue;
    if (j < I.mv_busy.size() && I.mv_busy[j]) continue;
    if (is_prot_list(j)) continue;
    const float h = heat_.heat(j);
    const uint32_t lr = (j / n_expert_ < res_cnt.size()) ? res_cnt[j / n_expert_] : 0u;
    if (down == UINT32_MAX || h < down_h || (h == down_h && lr > down_res)) {
      down = j; down_h = h; down_res = lr;
    }
  }
  if (down == UINT32_MAX) return false;
  *demote = down;
  return true;
}

void StaticPlacement::engine_tick(uint32_t layer, const uint32_t* sel, size_t total,
                                  void* const* streams, bool from_ring) {
  Impl& I = *impl_;
  ++estats_.ticks;

  // Whatever landed since the last layer, applied HERE and by this thread: the transfers are async,
  // the table edits are not.
  engine_retire(streams);
  // amdnas-fixes plc-verify: every AFF_PLC_VERIFY ticks, read the device table back and compare it with the host words.
  {
    static const long kPlcVerifyEvery = std::getenv("AFF_PLC_VERIFY") ? std::atol(std::getenv("AFF_PLC_VERIFY")) : 0;
    if (kPlcVerifyEvery > 0 && (estats_.ticks % (uint64_t)kPlcVerifyEvery) == 0) verify_plc("tick");
  }

  // The DISTINCT experts, not the slots. A batched dispatch reads an expert's weights once however
  // many of the block's tokens chose it, so a repeat inside one block costs nothing and must not be
  // counted twice — the heat table has to rank what the engine PAYS for.
  //
  // ...but it is credited by HOW MANY of the block's tokens agreed, which is a different question
  // and is free here: `seen` was already a per-expert cell, so counting costs the same pass that
  // deduplicating did. See ExpertHeat::observe for what it buys.
  // FROM THE RING WHEN THERE IS ONE. The record the cards publish carries the same two arrays this
  // loop builds, so heat's input is unchanged — what changes is that it arrives without the host
  // ever having asked for the selection, which is the whole of why the dispatch used to drain.
  //
  // `act_drain` returns 0 whenever nothing new has landed, and then this tick observes nothing and
  // issues nothing. That is the correct behaviour and not a stall: there is no new information, so
  // there is no new decision to take.
  // WHICHEVER BUILT THIS DISPATCH IS WHERE THE OBSERVATION COMES FROM, and the choice has to be per
  // dispatch rather than per run: a layer holding an addressless expert keeps the host build, and
  // the plan kernel that would have written its record never ran. Keying on `act_ring_` existing
  // instead made those layers invisible to heat — a large fraction of the run, silently unobserved,
  // which reads as an engine that has simply stopped promoting.
  //
  // Interleaving the two sources is safe because `observe` touches one LAYER's row and decays only
  // that row, so a device-built layer arriving late cannot disturb a host-built layer's history.
  uint32_t rounds = 1;
  if (from_ring) {
    rounds = act_drain();
    if (!rounds) return;
  } else {
  static thread_local std::vector<uint32_t> seen, distinct, counts;
  if (seen.size() != n_expert_) seen.assign(n_expert_, 0u);
  distinct.clear();
  counts.clear();
  for (size_t i = 0; i < total; ++i) {
    const uint32_t e = sel[i];
    if (e >= n_expert_) continue;
    if (!seen[e]) distinct.push_back(e);
    ++seen[e];
  }
  for (uint32_t e : distinct) { counts.push_back(seen[e]); seen[e] = 0u; }
  heat_.observe(layer, distinct.data(), (uint32_t)distinct.size(), counts.data());

  // The MISSES, which is what `Demand` admits on. Recomputed here from `device_of_` rather than
  // handed down from the dispatch loop above: that loop runs per card and this must run once, and
  // residency is a property of (layer, expert) rather than of a card — every card holds a shard of
  // every resident expert at the same slab offset.
  if (ecfg_.strategy == PlacementEngineConfig::Strategy::Demand) {
    static thread_local std::vector<uint32_t> missing;
    missing.clear();
    if (n_cls_ > 1u) {
      I.mv_demand.clear();
      std::fill(I.mv_demand_seen.begin(), I.mv_demand_seen.end(), 0u);
    }
    for (uint32_t e : distinct) {
      const uint32_t idx = (uint32_t)((size_t)layer * n_expert_ + e);
      if (!is_decode_vram_resident_all_cards(idx)) {
        missing.push_back(e);
        if (n_cls_ > 1u && idx < I.mv_demand_seen.size() && !I.mv_demand_seen[idx]) {
          I.mv_demand_seen[idx] = 1u;
          I.mv_demand.push_back(idx);
        }
      }
    }
    heat_.note_missing(layer, missing.data(), (uint32_t)missing.size());
  }
  }

  estats_.rounds_total += rounds;
  if (!rounds) ++estats_.dry;
  const uint32_t mc_cap = (n_cls_ > 1u) ? sp_plc_multiclass_tick_cap() : 0u;
  uint32_t tick_moved = 0u;
  for (uint32_t r = 0; r < rounds; ++r) {
    if (mc_cap > 0u && tick_moved >= mc_cap) break;
    for (uint32_t m = 0; m < ecfg_.moves_per_tick; ++m) {
      if (mc_cap > 0u && tick_moved >= mc_cap) break;
      bool any_slab_free = false;
      for (const auto& fs : I.free_slab_cls) {
        if (!fs.empty()) { any_slab_free = true; break; }
      }
      if (!pool_full_ && !any_slab_free && I.free_pool.empty()) {
        ++estats_.no_supply; break;
      }
      if ((pool_full_ || n_cls_ > 1u) && !any_slab_free) {
        ++estats_.starved_slab; break;
      }
      uint32_t up = 0, down = 0;
      bool got = false;
      if (n_cls_ <= 1u) {
        if (ecfg_.strategy == PlacementEngineConfig::Strategy::Demand) {
          while (heat_.pick_demand(&up, &down)) {
            if (!is_decode_vram_resident_all_cards(up)) { got = true; break; }
          }
        } else if (sp_mover_skip_loaned_enabled() && (loan_any_active_ || bonus_shards_ > 0)) {
          got = pick_same_class(&up, &down);
        } else {
          got = heat_.pick(&up, &down);
        }
      } else {
        got = ecfg_.strategy == PlacementEngineConfig::Strategy::Demand
                  ? pick_demand_same_class(&up, &down)
                  : pick_same_class(&up, &down);
      }
      if (!got) {
        if (n_cls_ > 1u && ecfg_.strategy == PlacementEngineConfig::Strategy::Demand &&
            !I.mv_demand.empty()) {
          ++estats_.starved_slab;
        } else {
          ++estats_.refused;
        }
        break;
      }
      const uint32_t uc = layer_class(up / n_expert_);
      bool moved = false;
      if (pool_full_) {
        if (uc >= I.free_slab_cls.size() || I.free_slab_cls[uc].empty()) {
          ++estats_.starved_slab;
          break;
        }
        uint32_t free_mv = 0;
        for (const Impl::Move& M : I.moves) {
          if (M.state == Impl::Move::State::Free && ++free_mv >= 2u) break;
        }
        if (free_mv < 2u) {
          ++estats_.no_slot;
          break;
        }
        if (engine_issue(up, /*promote=*/true, streams)) {
          moved = true;
          (void)engine_issue(down, /*promote=*/false, streams);
        }
      } else {
        if (uc < I.free_slab_cls.size() && !I.free_slab_cls[uc].empty())
          moved |= engine_issue(up, /*promote=*/true, streams);
        else ++estats_.starved_slab;
        if (!I.free_pool.empty()) moved |= engine_issue(down, /*promote=*/false, streams);
        else ++estats_.starved_pool;
      }
      if (!moved) break;
      ++tick_moved;
    }
  }
}

// amdnas-fixes move-verify counters (file scope; one engine per process)
static unsigned long long mv_verified_ = 0, mv_bad_ = 0;
bool StaticPlacement::engine_issue(uint32_t idx, bool promote, void* const* streams) {
  Impl& I = *impl_;
  const size_t R = devs_.size();
  const uint32_t l = idx / n_expert_, e = idx % n_expert_;
  const uint32_t c = layer_class(l);
  const uint64_t ss = cls_stride_[c];

  uint32_t slot = UINT32_MAX;
  for (uint32_t m = 0; m < I.moves.size(); ++m)
    if (I.moves[m].state == Impl::Move::State::Free) { slot = m; break; }
  if (slot == UINT32_MAX) { ++estats_.no_slot; return false; }
  for (size_t dv = 0; dv < R; ++dv)
    if (!streams[dv]) return false;
  Impl::Move& M = I.moves[slot];

  const bool mover_ev_wait = mover_ev_wait_enabled();
  auto ensure_ev_layer = [&] {
    if (I.gate_tick != estats_.ticks) {
      for (size_t dv = 0; dv < R; ++dv) {
        AFF_HIP_CHECK(aff_set_device(devs_[dv]));
        AFF_HIP_CHECK(hipEventRecord(I.ev_layer[dv], (hipStream_t)streams[dv]));
      }
      I.gate_tick = estats_.ticks;
    }
  };

  M.promote = promote;
  M.idx = idx;
  M.cls = c;
  M.zero_d2h = false;

  if (promote) {
    if (c >= I.free_slab_cls.size() || I.free_slab_cls[c].empty()) return false;
    const int64_t ps = pool_slot_of(l, e);
    const uint8_t* src = pool_resident(l, e);
    if (!src) return false;                       // on the ssd tier: not ours to move, see pick()
    const bool bonus_d2d = bonus_d2d_enabled() && !bonus_ep_full_mode_;
    const size_t n_total = (size_t)n_layer_ * n_expert_;
    bool any_h2d = false;
    for (size_t dv = 0; dv < R; ++dv) {
      M.bonus_src[dv] = -1;
      M.bonus_dst[dv] = -1;
      M.copy_issued[dv] = false;
      if (bonus_d2d && dv < I.bonus_slab.size() && I.bonus_slab[dv] &&
          dv < I.bonus_cls_slots.size() && c < I.bonus_cls_slots[dv].size() &&
          I.bonus_cls_slots[dv][c] > 0) {
        std::lock_guard<std::mutex> lk(I.bonus_mu);
        const uint64_t boff =
            (dv * n_total + idx < bonus_off_.size()) ? bonus_off_[dv * n_total + idx] : UINT64_MAX;
        const uint64_t bbase = bonus_cls_base_[dv][c];
        if (boff != UINT64_MAX && boff >= bbase) {
          const uint64_t bs = (boff - bbase) / ss;
          if (bs < I.bonus_cls_slots[dv][c] && !I.bonus_busy[dv][c][bs]) {
            M.bonus_src[dv] = (int64_t)bs;
            I.bonus_busy[dv][c][bs] = 1u;
          }
        }
      }
      if (M.bonus_src[dv] < 0) any_h2d = true;
    }
    if (!mover_ev_wait && any_h2d) ensure_ev_layer();
    M.pool_slot = ps;
    M.slab_slot = I.free_slab_cls[c].back();
    I.free_slab_cls[c].pop_back();
    for (size_t dv = 0; dv < R; ++dv) {
      AFF_HIP_CHECK(aff_set_device(devs_[dv]));
      const uint64_t dst_off = cls_base_[dv][c] + M.slab_slot * ss;
      std::lock_guard<std::mutex> mv_lk(I.mv_mu[dv]);
      if (M.bonus_src[dv] >= 0) {
        const uint64_t bs = (uint64_t)M.bonus_src[dv];
        const uint64_t bsrc_off = bonus_cls_base_[dv][c] + bs * ss;
        AFF_HIP_CHECK(hipMemcpyAsync(I.slab[dv] + dst_off, I.bonus_slab[dv] + bsrc_off,
                                     ss, hipMemcpyDeviceToDevice, I.mv[dv]));
        ++estats_.bonus_d2d_promotes;
        estats_.bonus_d2d_bytes += ss;
      } else {
        if (sp_loan_attn_window_enabled() && dv < I.ev_moe_done.size() && I.ev_moe_done[dv] &&
            I.ev_moe_done_valid[dv]) {
          AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], I.ev_moe_done[dv], 0));
          I.ev_moe_done_valid[dv] = 0u;
        } else if (mover_ev_wait) {
          if (I.last_ev_dn[dv])
            AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], I.last_ev_dn[dv], 0));
        } else {
          AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], I.ev_layer[dv], 0));
        }
        const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * ss : 0ull;
        for (uint32_t rep = 0; rep < mover_dup(true); ++rep)
          AFF_HIP_CHECK(hip_memcpy_h2d_pinchunk_async(I.slab[dv] + dst_off,
                                                      src + dv_off, ss, I.mv[dv]));
        estats_.h2d_bytes += ss;
      }
      AFF_HIP_CHECK(hipEventRecord(M.ev[dv], I.mv[dv]));
      M.copy_issued[dv] = true;
      if (M.bonus_src[dv] < 0) sp_stage_kick(M.ev[dv]);
    }
  } else {
    const bool bonus_d2d = bonus_d2d_enabled() && !bonus_ep_full_mode_;
    int64_t g = -1;
    uint8_t* dst = nullptr;
    if (pool_full_) {
      const int64_t ps = pool_slot_of(l, e);
      if (ps < 0) return false;
      g = ps;
      M.zero_d2h = true;
    } else {
      if (I.free_pool.empty()) return false;
      g = I.free_pool.back();
      dst = pool_slot_base(g);
      if (!dst) return false;
      ensure_ev_layer();
      I.free_pool.pop_back();
      M.zero_d2h = false;
    }
    M.pool_slot = g;
    const size_t card_ref = (tp_parts_ > 1) ? 0 : (size_t)std::max(0, device_of_[idx]);
    M.slab_slot = (offset_of_[idx] - cls_base_[card_ref][c]) / ss;
    for (size_t dv = 0; dv < R; ++dv) {
      M.bonus_src[dv] = -1;
      M.bonus_dst[dv] = -1;
      M.copy_issued[dv] = false;
      if (bonus_d2d && dv < I.bonus_slab.size() && I.bonus_slab[dv] &&
          dv < I.free_bonus.size() && c < I.free_bonus[dv].size()) {
        std::lock_guard<std::mutex> lk(I.bonus_mu);
        if (!I.free_bonus[dv][c].empty()) {
          const uint64_t bs = I.free_bonus[dv][c].back();
          I.free_bonus[dv][c].pop_back();
          I.bonus_busy[dv][c][bs] = 1u;
          M.bonus_dst[dv] = (int64_t)bs;
        } else if (c < I.bonus_cls_slots[dv].size() && I.bonus_cls_slots[dv][c] > 0) {
          const float h_down = heat_.heat(idx);
          const size_t eidx = dv * n_cls_ + c;
          if (eidx < I.bonus_evict_heat.size() && h_down > I.bonus_evict_heat[eidx])
            I.bonus_evict_heat[eidx] = h_down;
          if (eidx < I.bonus_evict_want.size()) I.bonus_evict_want[eidx] = 1u;
        }
      }
    }
    for (size_t dv = 0; dv < R; ++dv) {
      const bool do_d2h = !M.zero_d2h;
      const bool do_d2d = M.bonus_dst[dv] >= 0;
      if (!do_d2h && !do_d2d) continue;
      AFF_HIP_CHECK(aff_set_device(devs_[dv]));
      std::lock_guard<std::mutex> mv_lk(I.mv_mu[dv]);
      if (do_d2h) {
        if (sp_loan_attn_window_enabled() && dv < I.ev_moe_done.size() && I.ev_moe_done[dv] &&
            I.ev_moe_done_valid[dv]) {
          AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], I.ev_moe_done[dv], 0));
          I.ev_moe_done_valid[dv] = 0u;
        } else {
          AFF_HIP_CHECK(hipStreamWaitEvent(I.mv[dv], I.ev_layer[dv], 0));
        }
        const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * ss : 0ull;
        for (uint32_t rep = 0; rep < mover_dup(false); ++rep)
          AFF_HIP_CHECK(hip_memcpy_d2h_pinchunk_async(dst + dv_off,
                                                      I.slab[dv] + offset_of_[idx], ss, I.mv[dv]));
        estats_.d2h_bytes += ss;
      }
      if (do_d2d) {
        const uint64_t bs = (uint64_t)M.bonus_dst[dv];
        const uint64_t bdst_off = bonus_cls_base_[dv][c] + bs * ss;
        AFF_HIP_CHECK(hipMemcpyAsync(I.bonus_slab[dv] + bdst_off, I.slab[dv] + offset_of_[idx], ss,
                                     hipMemcpyDeviceToDevice, I.mv[dv]));
        ++estats_.bonus_d2d_demotes;
        estats_.bonus_d2d_bytes += ss;
      }
      AFF_HIP_CHECK(hipEventRecord(M.ev[dv], I.mv[dv]));
      M.copy_issued[dv] = true;
      if (M.bonus_src[dv] < 0) sp_stage_kick(M.ev[dv]);
    }
  }
  heat_.set_busy(idx, true);
  if (idx < I.mv_busy.size()) I.mv_busy[idx] = 1u;
  M.state = Impl::Move::State::Copying;
  return true;
}

void StaticPlacement::engine_retire(void* const* streams) {
  Impl& I = *impl_;
  bool any_work = false;
  for (const auto& br : I.bonus_retires) {
    if (br.active) { any_work = true; break; }
  }
  if (!any_work) {
    for (const Impl::Move& M : I.moves) {
      if (M.state != Impl::Move::State::Free) { any_work = true; break; }
    }
  }
  if (!any_work && bonus_d2d_enabled()) {
    for (uint8_t w : I.bonus_evict_want) {
      if (w) { any_work = true; break; }
    }
  }
  if (!any_work) return;

  const size_t R = devs_.size();
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  HipDeviceGuard dev_guard;
  auto recount_bonus_locked = [&] {
    uint64_t cnt = 0;
    for (const auto& cls_vecs : I.bonus_owner)
      for (const auto& owners : cls_vecs)
        for (uint32_t o : owners)
          if (o != UINT32_MAX) ++cnt;
    bonus_shards_ = cnt;
  };
  auto landed = [&](Impl::Move& M) {
    for (size_t dv = 0; dv < R; ++dv)
      if (M.ev[dv] && hipEventQuery(M.ev[dv]) != hipSuccess) return false;
    return true;
  };
  auto landed_copy = [&](Impl::Move& M) {
    for (size_t dv = 0; dv < R; ++dv)
      if (M.copy_issued[dv] && M.ev[dv] && hipEventQuery(M.ev[dv]) != hipSuccess) return false;
    return true;
  };

  for (auto& br : I.bonus_retires) {
    if (!br.active) continue;
    if (hipEventQuery(br.ev) != hipSuccess) continue;
    {
      std::lock_guard<std::mutex> lk(I.bonus_mu);
      if (br.dv < I.bonus_busy.size() && br.cls < I.bonus_busy[br.dv].size() &&
          br.bslot < I.bonus_busy[br.dv][br.cls].size()) {
        I.bonus_busy[br.dv][br.cls][br.bslot] = 0u;
      }
      if (br.dv < I.free_bonus.size() && br.cls < I.free_bonus[br.dv].size()) {
        I.free_bonus[br.dv][br.cls].push_back(br.bslot);
      }
    }
    br.active = false;
  }

  // This tick's edits, one patch a card, applied on the compute streams below. Collected rather than
  // stored because the CARDS read the table when they RUN: a plain store lands in the middle of
  // dispatches the host has issued and the device has not reached. See moe_plan.h.
  PlcPatch patch[8];
  // A card with no stream cannot be ordered against, so the table would have to be stored blind.
  // That cannot happen on the shipped path — `engine_issue` already refuses a tick when a stream is
  // missing — and guessing here is how a correctness property quietly becomes a conditional one.
  auto flush = [&] {
    for (size_t dv = 0; dv < R; ++dv) {
      if (!patch[dv].n) continue;
      if (!streams[dv]) {
        aff::ui::fatal("fatal: the placement engine has no compute stream for card %zu and "
                     "cannot publish %u table edits in order.\n", dv, patch[dv].n);
        std::abort();
      }
      AFF_HIP_CHECK(aff_set_device(devs_[dv]));
      if (!plc_publish_hip(plc_[dv], patch[dv], (hipStream_t)streams[dv])) std::abort();
      patch[dv] = PlcPatch{};
    }
  };

  for (Impl::Move& M : I.moves) {
    if (M.state == Impl::Move::State::Free) continue;
    const uint32_t l = M.idx / n_expert_, e = M.idx % n_expert_;
    const uint32_t c = M.cls;
    const uint64_t ss = cls_stride_[c];

    if (M.state == Impl::Move::State::Copying) {
      if (!landed_copy(M)) continue;

      if (M.promote) {
        static const bool kMoveVerify = std::getenv("AFF_MOVE_VERIFY") != nullptr;
        if (kMoveVerify) {
          const uint8_t* src_v = pool_resident(l, e);
          static std::vector<uint8_t> rb;
          if (rb.size() < ss) rb.resize(ss);
          for (size_t dv = 0; dv < R && src_v; ++dv) {
            const uint64_t dst_off = cls_base_[dv][c] + M.slab_slot * ss;
            const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * ss : 0ull;
            AFF_HIP_CHECK(aff_set_device(devs_[dv]));
            AFF_HIP_CHECK(hipMemcpy(rb.data(), I.slab[dv] + dst_off, ss, hipMemcpyDeviceToHost));
            ++mv_verified_;
            if (std::memcmp(rb.data(), src_v + dv_off, ss) != 0) {
              ++mv_bad_;
              size_t first = 0; while (first < ss && rb[first] == src_v[dv_off + first]) ++first;
              aff::ui::err("MOVE-VERIFY MISMATCH #%llu: layer %u expert %u -> slab slot %llu card %zu, first bad byte at %zu of %llu "
                           "(verified %llu so far)\n", (unsigned long long)mv_bad_, l, e, (unsigned long long)M.slab_slot, dv,
                           first, (unsigned long long)ss, (unsigned long long)mv_verified_);
            }
          }
          const uint64_t off_new = cls_base_[0][c] + M.slab_slot * ss;
          for (size_t j = 0; j < device_of_.size(); ++j)
            if (j != M.idx && device_of_[j] >= 0 && offset_of_[j] == off_new)
              aff::ui::err("MOVE-VERIFY DOUBLE-MAP: slab slot %llu already owned by layer %u expert %u while publishing "
                           "layer %u expert %u\n", (unsigned long long)M.slab_slot, (unsigned)(j / n_expert_),
                           (unsigned)(j % n_expert_), l, e);
        }
        device_of_[M.idx] = 0;                        // sharded: "which card" is not a question
        offset_of_[M.idx] = cls_base_[0][c] + M.slab_slot * ss;
        for (size_t dv = 0; dv < R; ++dv) {
          if (dv < cls_slot_owner_.size() && c < cls_slot_owner_[dv].size() &&
              M.slab_slot < cls_slot_owner_[dv][c].size())
            cls_slot_owner_[dv][c][M.slab_slot] = M.idx;
        }
        loan_free_expert_on_promote(M.idx);
        {
          std::lock_guard<std::mutex> lk(I.bonus_mu);
          bool touched = false;
          if (bonus_ep_full_mode_ && M.idx < bonus_ep_owner_.size() && bonus_ep_owner_[M.idx] >= 0) {
            const size_t ep_d = (size_t)bonus_ep_owner_[M.idx];
            if (ep_d * n_total + M.idx < bonus_off_.size()) bonus_off_[ep_d * n_total + M.idx] = UINT64_MAX;
            bonus_ep_owner_[M.idx] = -1;
            if (ep_d < I.bonus_owner.size() && c < I.bonus_owner[ep_d].size()) {
              for (uint32_t& o : I.bonus_owner[ep_d][c]) {
                if (o == M.idx) { o = UINT32_MAX; touched = true; }
              }
            }
          }
          for (size_t dv = 0; dv < R; ++dv) {
            if (M.bonus_src[dv] >= 0) {
              const uint64_t bs = (uint64_t)M.bonus_src[dv];
              if (dv * n_total + M.idx < bonus_off_.size()) bonus_off_[dv * n_total + M.idx] = UINT64_MAX;
              if (dv < I.bonus_owner.size() && c < I.bonus_owner[dv].size() &&
                  bs < I.bonus_owner[dv][c].size())
                I.bonus_owner[dv][c][bs] = UINT32_MAX;
              touched = true;
            }
          }
          if (touched) recount_bonus_locked();
        }
        if (!pool_full_) pool_bind(l, e, -1);
        heat_.set_tier(M.idx, ExpertTier::Vram);
        if (ecfg_.heat.cooldown_steps > 0u && M.idx < I.mv_cooldown_until.size())
          I.mv_cooldown_until[M.idx] = heat_.ticks() + (uint64_t)ecfg_.heat.cooldown_steps * n_layer_;
        ++resident_now_;
        ++estats_.promotions;
        if (ever_moved_[M.idx] & 2u) ++estats_.readmits;
        if (!(ever_moved_[M.idx] & 1u)) { ++estats_.distinct_promoted; ever_moved_[M.idx] |= 1u; }
      } else {
        static const bool kMoveVerifyD = std::getenv("AFF_MOVE_VERIFY") != nullptr;
        if (kMoveVerifyD) {
          const uint8_t* dst_v = M.zero_d2h ? nullptr : pool_slot_base(M.pool_slot);
          static std::vector<uint8_t> rb2, rb_b;
          if (rb2.size() < ss) rb2.resize(ss);
          for (size_t dv = 0; dv < R; ++dv) {
            if (!dst_v && M.bonus_dst[dv] < 0) continue;
            const uint64_t src_off = cls_base_[dv][c] + M.slab_slot * ss;
            const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * ss : 0ull;
            AFF_HIP_CHECK(aff_set_device(devs_[dv]));
            AFF_HIP_CHECK(hipMemcpy(rb2.data(), I.slab[dv] + src_off, ss, hipMemcpyDeviceToHost));
            if (dst_v) {
              ++mv_verified_;
              if (std::memcmp(rb2.data(), dst_v + dv_off, ss) != 0) {
                ++mv_bad_;
                size_t first = 0; while (first < ss && rb2[first] == dst_v[dv_off + first]) ++first;
                aff::ui::err("DEMOTE-MISMATCH #%llu: layer %u expert %u slab slot %llu -> pool slot %lld card %zu, first bad byte %zu of %llu\n",
                             (unsigned long long)mv_bad_, l, e, (unsigned long long)M.slab_slot, (long long)M.pool_slot, dv, first,
                             (unsigned long long)ss);
              }
            }
            if (M.bonus_dst[dv] >= 0) {
              if (rb_b.size() < ss) rb_b.resize(ss);
              const uint64_t bdst_off = bonus_cls_base_[dv][c] + (uint64_t)M.bonus_dst[dv] * ss;
              AFF_HIP_CHECK(hipMemcpy(rb_b.data(), I.bonus_slab[dv] + bdst_off,
                                      ss, hipMemcpyDeviceToHost));
              ++mv_verified_;
              if (std::memcmp(rb2.data(), rb_b.data(), ss) != 0) {
                ++mv_bad_;
                size_t first = 0; while (first < ss && rb2[first] == rb_b[first]) ++first;
                aff::ui::err("BONUS-D2D-MISMATCH #%llu: layer %u expert %u slab slot %llu -> bonus slot %lld card %zu, first bad byte %zu of %llu\n",
                             (unsigned long long)mv_bad_, l, e, (unsigned long long)M.slab_slot, (long long)M.bonus_dst[dv], dv, first,
                             (unsigned long long)ss);
              }
            }
          }
          if (!pool_full_) {
            for (uint32_t ll = 0; ll < n_layer_; ++ll)
              for (uint32_t ee = 0; ee < n_expert_; ++ee)
                if (!(ll == l && ee == e) && pool_slot_of(ll, ee) == M.pool_slot)
                  aff::ui::err("POOL-DOUBLE-MAP: pool slot %lld already bound to layer %u expert %u while demoting layer %u expert %u\n",
                               (long long)M.pool_slot, ll, ee, l, e);
          }
        }
        if (!pool_full_) pool_bind(l, e, M.pool_slot);
        device_of_[M.idx] = -1;
        for (size_t dv = 0; dv < R; ++dv) {
          if (dv < cls_slot_owner_.size() && c < cls_slot_owner_[dv].size() &&
              M.slab_slot < cls_slot_owner_[dv][c].size() &&
              cls_slot_owner_[dv][c][M.slab_slot] == M.idx) {
            cls_slot_owner_[dv][c][M.slab_slot] = UINT32_MAX;
          }
        }
        {
          std::lock_guard<std::mutex> lk(I.bonus_mu);
          bool touched = false;
          for (size_t dv = 0; dv < R; ++dv) {
            if (M.bonus_dst[dv] >= 0) {
              const uint64_t bs = (uint64_t)M.bonus_dst[dv];
              if (dv * n_total + M.idx < bonus_off_.size())
                bonus_off_[dv * n_total + M.idx] = bonus_cls_base_[dv][c] + bs * ss;
              if (dv < I.bonus_owner.size() && c < I.bonus_owner[dv].size() &&
                  bs < I.bonus_owner[dv][c].size())
                I.bonus_owner[dv][c][bs] = M.idx;
              touched = true;
            }
          }
          if (touched) recount_bonus_locked();
        }
        heat_.set_tier(M.idx, ExpertTier::Pool);
        if (ecfg_.heat.cooldown_steps > 0u && M.idx < I.mv_cooldown_until.size())
          I.mv_cooldown_until[M.idx] = heat_.ticks() + (uint64_t)ecfg_.heat.cooldown_steps * n_layer_;
        --resident_now_;
        ++estats_.demotions;
        ever_moved_[M.idx] |= 2u;
      }
      heat_.set_busy(M.idx, false);
      if (M.idx < I.mv_busy.size()) I.mv_busy[M.idx] = 0u;
      for (size_t dv = 0; dv < R; ++dv)
        if (patch[dv].n == kPlcPatchMax) { flush(); break; }
      publish_base(M.idx, patch);

      M.state = Impl::Move::State::Published;
      continue;
    }

    if (M.state == Impl::Move::State::Published) continue;   // this tick's; handled below

    if (!landed(M)) continue;
    if (M.promote) {
      if (!pool_full_) I.free_pool.push_back(M.pool_slot);
      std::lock_guard<std::mutex> lk(I.bonus_mu);
      for (size_t dv = 0; dv < R; ++dv) {
        if (M.bonus_src[dv] >= 0) {
          const uint64_t bs = (uint64_t)M.bonus_src[dv];
          if (dv < I.bonus_busy.size() && c < I.bonus_busy[dv].size() && bs < I.bonus_busy[dv][c].size())
            I.bonus_busy[dv][c][bs] = 0u;
          if (dv < I.free_bonus.size() && c < I.free_bonus[dv].size())
            I.free_bonus[dv][c].push_back(bs);
          M.bonus_src[dv] = -1;
        }
      }
    } else {
      bool keep_free = true;
      if (vram_elastic_ && !cls_active_slots_.empty()) {
        uint64_t min_active = UINT64_MAX;
        for (size_t dv = 0; dv < R && dv < cls_active_slots_.size(); ++dv) {
          if (c < cls_active_slots_[dv].size())
            min_active = std::min(min_active, cls_active_slots_[dv][c]);
        }
        keep_free = (min_active != UINT64_MAX && M.slab_slot < min_active);
      }
      if (keep_free && c < I.free_slab_cls.size()) I.free_slab_cls[c].push_back(M.slab_slot);
      std::lock_guard<std::mutex> lk(I.bonus_mu);
      for (size_t dv = 0; dv < R; ++dv) {
        if (M.bonus_dst[dv] >= 0) {
          const uint64_t bs = (uint64_t)M.bonus_dst[dv];
          if (dv < I.bonus_busy.size() && c < I.bonus_busy[dv].size() && bs < I.bonus_busy[dv][c].size())
            I.bonus_busy[dv][c][bs] = 0u;
          M.bonus_dst[dv] = -1;
        }
      }
    }
    M.zero_d2h = false;
    for (size_t dv = 0; dv < 8; ++dv) {
      M.bonus_src[dv] = -1;
      M.bonus_dst[dv] = -1;
      M.copy_issued[dv] = false;
    }
    M.state = Impl::Move::State::Free;
  }

  if (bonus_d2d_enabled()) {
    for (size_t dv = 0; dv < R; ++dv)
    for (uint32_t c = 0; c < n_cls_; ++c) {
      const size_t eidx = dv * n_cls_ + c;
      if (eidx >= I.bonus_evict_want.size() || !I.bonus_evict_want[eidx]) continue;
      I.bonus_evict_want[eidx] = 0u;
      const float want_heat = I.bonus_evict_heat[eidx];
      I.bonus_evict_heat[eidx] = 0.0f;
      if (dv >= I.bonus_cls_slots.size() || c >= I.bonus_cls_slots[dv].size() ||
          !I.bonus_cls_slots[dv][c])
        continue;
      bool has_pending_bonus_free = !I.free_bonus[dv][c].empty();
      if (!has_pending_bonus_free) {
        for (const Impl::Move& M : I.moves) {
          if (M.state != Impl::Move::State::Free && M.cls == c && M.bonus_src[dv] >= 0) {
            has_pending_bonus_free = true;
            break;
          }
        }
      }
      if (has_pending_bonus_free) continue;
      Impl::BonusRetire* br_slot = nullptr;
      for (auto& br : I.bonus_retires) {
        if (!br.active && !br.pending_record && br.dv == dv) { br_slot = &br; break; }
      }
      if (!br_slot) continue;

      uint64_t best_bs = UINT64_MAX;
      uint32_t best_idx = UINT32_MAX;
      float best_heat = 0.0f;
      {
        std::lock_guard<std::mutex> lk(I.bonus_mu);
        for (uint64_t bs = 0; bs < I.bonus_cls_slots[dv][c]; ++bs) {
          if (I.bonus_busy[dv][c][bs]) continue;
          const uint32_t cidx = I.bonus_owner[dv][c][bs];
          if (cidx == UINT32_MAX || device_of_[cidx] >= 0) continue;
          if (is_v41_massive_expert(n_layer_, n_expert_, cidx)) continue;
          const uint32_t cl = cidx / n_expert_, ce = cidx % n_expert_;
          if (!pool_shard_dev(cl, ce, dv)) continue;
          const float ch = heat_.heat(cidx);
          if (best_bs == UINT64_MAX || ch < best_heat) {
            best_bs = bs;
            best_idx = cidx;
            best_heat = ch;
          }
        }
        if (best_bs != UINT64_MAX && want_heat > best_heat * 1.25f + 0.5f) {
          I.bonus_busy[dv][c][best_bs] = 1u;
          if (dv * n_total + best_idx < bonus_off_.size())
            bonus_off_[dv * n_total + best_idx] = UINT64_MAX;
          I.bonus_owner[dv][c][best_bs] = UINT32_MAX;
          recount_bonus_locked();
        } else {
          best_bs = UINT64_MAX;
        }
      }
      if (best_bs != UINT64_MAX) {
        for (size_t ch = 0; ch < R; ++ch)
          if (patch[ch].n == kPlcPatchMax) { flush(); break; }
        publish_base(best_idx, patch);
        br_slot->cls = c;
        br_slot->bslot = best_bs;
        br_slot->pending_record = true;
      }
    }
  }

  flush();

  // ---- QUARANTINE. The slot being freed was named by tiles built in earlier layers, and those
  // kernels may still be running. Re-recording the move's own events on the COMPUTE stream is the
  // barrier: when they signal, every launch made before the publish has retired and the slot is safe
  // to write. This is §3.3, and it is the bug class that has cost this project the most time — a slot
  // reused too early is not a crash, it is fluent text with a new md5.
  //
  // AFTER the flush, and that is the whole reason this is a second pass. The claim the quarantine
  // makes is "every kernel that can still name the old address has retired"; a kernel issued between
  // the event and the publish would name it, so the event has to sit downstream of the publish in
  // stream order for the sentence to be true.
  for (Impl::Move& M : I.moves) {
    if (M.state != Impl::Move::State::Published) continue;
    for (size_t dv = 0; dv < R; ++dv) {
      // A null stream would record on the LEGACY DEFAULT stream, and the quarantine would then look
      // satisfied for a reason that has nothing to do with the kernels it is guarding. A card the
      // caller did not hand a stream for cannot be reasoned about; this cannot happen on the shipped
      // path — `engine_issue` refuses a tick without one — so it says so rather than being clever.
      if (!streams[dv]) {
        aff::ui::fatal("fatal: the placement engine has no compute stream for card %zu and "
                     "cannot quarantine the slot it just freed.\n", dv);
        std::abort();
      }
      AFF_HIP_CHECK(aff_set_device(devs_[dv]));
      AFF_HIP_CHECK(hipEventRecord(M.ev[dv], (hipStream_t)streams[dv]));
    }
    M.state = Impl::Move::State::Quarantine;
  }
  for (auto& br : I.bonus_retires) {
    if (!br.pending_record) continue;
    if (!streams[br.dv]) {
      aff::ui::fatal("fatal: the placement engine has no compute stream for card %zu and "
                   "cannot quarantine the bonus slot it just evicted.\n", br.dv);
      std::abort();
    }
    AFF_HIP_CHECK(aff_set_device(devs_[br.dv]));
    AFF_HIP_CHECK(hipEventRecord(br.ev, (hipStream_t)streams[br.dv]));
    br.pending_record = false;
    br.active = true;
  }
  // Quarantine promoted-away VRAM loan slots strictly AFTER flush() has published the new
  // base table entries on the compute stream so no kernel naming the old loaned pointer runs after
  // ev_use is recorded.
  for (size_t dv = 0; dv < R && dv < I.loan_slots.size(); ++dv) {
    for (auto& ls : I.loan_slots[dv]) {
      if (!ls.pending_use_record) continue;
      if (ls.ev_use && streams[dv]) {
        AFF_HIP_CHECK(aff_set_device(devs_[dv]));
        AFF_HIP_CHECK(hipEventRecord(ls.ev_use, (hipStream_t)streams[dv]));
        ls.use_pending = true;
      }
      ls.pending_use_record = false;
    }
  }
}

void StaticPlacement::snapshot_plane(std::vector<float>* heat, std::vector<uint8_t>* tier,
                                     std::vector<uint32_t>* per_layer) const {
  heat->clear();
  tier->clear();
  per_layer->clear();
  if (!enabled_ || !n_layer_ || !n_expert_) return;
  const size_t n = (size_t)n_layer_ * (size_t)n_expert_;
  tier->assign(n, (uint8_t)ExpertTier::Ssd);
  per_layer->assign(n_layer_, 0);
  if (engine_on_) heat->assign(n, 0.0f);

  for (uint32_t l = 0; l < n_layer_; ++l) {
    uint32_t res = 0;
    for (uint32_t e = 0; e < n_expert_; ++e) {
      const size_t i = (size_t)l * n_expert_ + e;
      // The engine's own tier map when it is running, because it is the one the strategy is acting
      // on; derived from the dispatch's own predicates otherwise, so the two never disagree about
      // an expert that moved between them.
      ExpertTier t;
      if (engine_on_) {
        t = heat_.tier((uint32_t)i);
        (*heat)[i] = heat_.heat((uint32_t)i);
      } else {
        t = resident(l, e) ? ExpertTier::Vram
                           : (pool_shard_dev(l, e, 0) ? ExpertTier::Pool : ExpertTier::Ssd);
      }
      (*tier)[i] = (uint8_t)t;
      if (t == ExpertTier::Vram) ++res;
    }
    (*per_layer)[l] = res;
  }
}

bool StaticPlacement::save_heat_profile(const std::string& path, std::string* err) const {
  if (!engine_on_) {
    if (err) *err = "placement engine not running";
    return false;
  }
  std::vector<float> plane;
  heat_.snapshot(&plane);
  const size_t want = (size_t)n_layer_ * (size_t)n_expert_;
  if (plane.size() != want) {
    if (err) *err = "heat plane is not layer x expert";
    return false;
  }
  // Temp + rename: a crash or a kill mid-write must not leave a short file the next boot would rank
  // by (the loader checks the header count, but a torn body would still load a prefix).
  const std::string tmp = path + ".tmp";
  std::FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    if (err) *err = "cannot open " + tmp;
    return false;
  }
  struct { char magic[8]; uint32_t n_layer, n_expert; } h{};
  std::memcpy(h.magic, "affprof1", 8);
  h.n_layer = n_layer_;
  h.n_expert = n_expert_;
  bool ok = std::fwrite(&h, sizeof h, 1, f) == 1;
  if (ok) ok = std::fwrite(plane.data(), sizeof(float), plane.size(), f) == plane.size();
  ok = (std::fclose(f) == 0) && ok;
  if (ok) ok = (std::rename(tmp.c_str(), path.c_str()) == 0);
  if (!ok) {
    if (err) *err = "write failed for " + path;
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

void StaticPlacement::seed_heat(const float* p, size_t n) {
  if (!engine_on_) return;
  heat_.seed(p, n);
}

void StaticPlacement::engine_report() const {
  reported_ = true;
  if (std::getenv("AFF_MOVE_VERIFY"))
    aff::ui::err("move-verify: %llu promoted shards read back, %llu mismatched\n", mv_verified_, mv_bad_);
  if (std::getenv("AFF_PLC_VERIFY")) {
    verify_plc("report");
    aff::ui::err("plc-verify: %llu table checks, %llu persistent device/host mismatches\n",
                 (unsigned long long)plc_checks_, (unsigned long long)plc_bad_);
  }
  // Before the engine guard: the SSD tier is reachable under every strategy, including static, and
  // a run that touched it is a run whose throughput has an explanation the other counters cannot
  // give. Silence here is the useful case.
  if (estats_.ssd_staged)
    aff::ui::err("\nssd tier: %llu demand reads, each a pread plus a transform that blocks dispatch."
                 " The RAM budget does not cover the non-resident experts — raise --host-pool-mib "
                 "or lower --kv-size.\n",
                 (unsigned long long)estats_.ssd_staged);
  // Which build actually ran, and how the ring behind it fared. Printed whenever the device build
  // was asked for, even when it never engaged — especially then.
  // Tagged, because two placements report: 'D' is the target's 43 layers and 'S' the draft's three
  // stages. Untagged, the draft's line read as a second opinion about the target's.
  if (plan_dispatch_ || host_dispatch_) {
    const uint64_t tot = plan_dispatch_ + host_dispatch_;
    aff::ui::err("\nmoe dispatch [%c]: %llu of %llu built on the device (%.1f%%), %llu on the host; "
                 "%u of %u layers hold an addressless expert\n",
                 route_tag_, (unsigned long long)plan_dispatch_, (unsigned long long)tot,
                 tot ? 100.0 * (double)plan_dispatch_ / (double)tot : 0.0,
                 (unsigned long long)host_dispatch_, ssd_layers_hot_, n_layer_);
    if (act_seen_ || act_drop_)
      aff::ui::err("  activation ring: %llu records read, %llu dropped (%.2f%%)\n",
                   (unsigned long long)act_seen_, (unsigned long long)act_drop_,
                   (act_seen_ + act_drop_)
                       ? 100.0 * (double)act_drop_ / (double)(act_seen_ + act_drop_) : 0.0);
  }
  if (!engine_on_) return;
  const double gib = 1.0 / 1073741824.0;
  aff::ui::err("\nplacement engine: %llu ticks, %llu promotions, %llu demotions "
              "(%.2f GiB h2d, %.2f GiB d2h)\n",
              (unsigned long long)estats_.ticks, (unsigned long long)estats_.promotions,
              (unsigned long long)estats_.demotions, (double)estats_.h2d_bytes * gib,
              (double)estats_.d2h_bytes * gib);
  if (estats_.bonus_d2d_promotes || estats_.bonus_d2d_demotes) {
    aff::ui::err("  bonus_slab D2D: %llu promotes, %llu demotes (%.2f GiB D2D, %llu live shards)\n",
                 (unsigned long long)estats_.bonus_d2d_promotes,
                 (unsigned long long)estats_.bonus_d2d_demotes,
                 (double)estats_.bonus_d2d_bytes * gib, (unsigned long long)bonus_shards_);
  }
  if (estats_.loan_promotes || estats_.loan_evicts || estats_.loan_reclaims ||
      estats_.loan_bytes) {
    if (devs_.size() > 1u && loan_any_active_) {
      aff::ui::err("  vram loan: %llu promotes, %llu evicts, %llu reclaims (%.2f GiB H2D, %zu paired)\n",
                   (unsigned long long)estats_.loan_promotes,
                   (unsigned long long)estats_.loan_evicts,
                   (unsigned long long)estats_.loan_reclaims,
                   (double)estats_.loan_bytes * gib,
                   loan_paired_count());
    } else {
      aff::ui::err("  vram loan: %llu promotes, %llu evicts, %llu reclaims (%.2f GiB H2D)\n",
                   (unsigned long long)estats_.loan_promotes,
                   (unsigned long long)estats_.loan_evicts,
                   (unsigned long long)estats_.loan_reclaims,
                   (double)estats_.loan_bytes * gib);
    }
  }
  if (estats_.prefill_stage_hits || estats_.prefill_stage_bytes) {
    aff::ui::err("  prefill stager: %llu hits (%.2f GiB SDMA over %u slots/card)\n",
                 (unsigned long long)estats_.prefill_stage_hits,
                 (double)estats_.prefill_stage_bytes * gib, pstage_cap_);
  }
  if (impl_ && (impl_->sdma_ring_layers || impl_->sdma_ring_bytes)) {
    aff::ui::err("  prefill sdma ring: %llu layer-ranks (%.2f GiB SDMA via D.b_y)\n",
                 (unsigned long long)impl_->sdma_ring_layers,
                 (double)impl_->sdma_ring_bytes * gib);
  }
  if (impl_ && !impl_->dec_ps_reported) {
    uint32_t per_card_hits[8] = {};
    uint32_t dec_slots = 0u;
    const size_t n_dev = std::min<size_t>(devs_.size(), 8u);
    HipDeviceGuard dev_guard;
    for (size_t dv = 0; dv < n_dev; ++dv) {
      dec_slots += impl_->dec_ps[dv].n_slots;
      if (impl_->dec_ps[dv].d_hits && aff_set_device_force(devs_[dv]) == hipSuccess) {
        uint32_t h = 0u;
        if (hipMemcpy(&h, impl_->dec_ps[dv].d_hits, sizeof(h), hipMemcpyDeviceToHost) == hipSuccess) {
          per_card_hits[dv] = h;
        }
      }
    }
    if (dec_slots > 0u) {
      impl_->dec_ps_reported = true;
      if (n_dev >= 2u) {
        aff::ui::err("  decode sdma prestage: card 0 %u hits, card 1 %u hits (across %u borrowed slots)\n",
                     per_card_hits[0], per_card_hits[1], dec_slots);
      } else if (n_dev == 1u) {
        aff::ui::err("  decode sdma prestage: card 0 %u hits (across %u borrowed slots)\n",
                     per_card_hits[0], dec_slots);
      }
    }
  }
  aff::ui::err("  %llu ticks declined on hysteresis, %llu starved of a slab slot, %llu of a pool "
              "slot; %llu resident now against %llu at load\n",
              (unsigned long long)estats_.refused, (unsigned long long)estats_.starved_slab,
              (unsigned long long)estats_.starved_pool, (unsigned long long)resident_now_,
              (unsigned long long)resident_target_);
  // The two ways a tick issues nothing WITHOUT the guard declining, which the line above cannot
  // distinguish and which is the difference between a mover at its budget and one that never got
  // to spend it.
  aff::ui::err("  %llu ticks got no ring record, %llu issues found every in-flight slot busy, "
               "%llu rounds found no free slot to move into; %llu rounds over %llu ticks\n",
               (unsigned long long)estats_.dry, (unsigned long long)estats_.no_slot,
               (unsigned long long)estats_.no_supply,
               (unsigned long long)estats_.rounds_total, (unsigned long long)estats_.ticks);
  // Whether the traffic above was worth paying. A re-promotion is an expert this engine demoted
  // and then fetched back: both directions of the bus spent to return to where it started, on the
  // link the hybrid tier needs. Read the COUNT against the distinct count, not the percentage: with
  // D distinct experts ever promoted out of P promotions, the ratio cannot fall below 1 - D/P, so
  // any long run approaches that bound no matter how tight the guards are. The guards move the
  // count, and moves per tick (the period line), not this fraction.
  aff::ui::err("  %llu distinct experts promoted, %llu re-promotions (%.0f%% of promotions; the "
              "floor is 1 - distinct/promotions, so this saturates as the run lengthens)\n",
              (unsigned long long)estats_.distinct_promoted, (unsigned long long)estats_.readmits,
              estats_.promotions ? 100.0 * (double)estats_.readmits / (double)estats_.promotions
                                 : 0.0);

  // ---- the histogram this engine exists for ----------------------------------------------------
  //
  // Static placement ranks every expert globally by the container's profile, which leaves the
  // per-layer resident count wherever that ranking happens to put it — in practice badly skewed. A
  // layer starved of slots misses on nearly every token no matter how good the ranking inside it is,
  // which is how a hit rate can land below what picking at random would give. Whether the engine
  // repaired that is a question about THIS distribution, not about the mean.
  std::vector<uint32_t> now;
  heat_.resident_per_layer(&now);
  auto spread = [&](const std::vector<uint32_t>& v, uint32_t* lo, uint32_t* hi, double* sd) {
    if (v.empty()) { *lo = *hi = 0; *sd = 0; return; }
    double sum = 0;
    *lo = v[0]; *hi = v[0];
    for (uint32_t x : v) { sum += x; *lo = std::min(*lo, x); *hi = std::max(*hi, x); }
    const double mean = sum / (double)v.size();
    double var = 0;
    for (uint32_t x : v) var += (x - mean) * (x - mean);
    *sd = std::sqrt(var / (double)v.size());
  };
  uint32_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
  double sd0 = 0, sd1 = 0;
  spread(resident_at_load_, &lo0, &hi0, &sd0);
  spread(now, &lo1, &hi1, &sd1);
  aff::ui::err("  resident experts a layer (of %u): at load min %u max %u sd %.1f"
              " -> now min %u max %u sd %.1f\n",
              n_expert_, lo0, hi0, sd0, lo1, hi1, sd1);
  if (estats_.preload_hints > 0) {
    aff::ui::err("  dspark preload hints: %llu missing, %llu issued\n",
                 (unsigned long long)estats_.preload_hints,
                 (unsigned long long)estats_.preload_issued);
  }
}

void StaticPlacement::hint_preload(uint32_t layer, const uint32_t* experts, uint32_t n,
                                   void* const* streams) {
  if (!enabled_ || !engine_on_ || !pool_mut_ready_ || !experts || !n || !streams || layer >= n_layer_)
    return;
  aff_invalidate_tls_device();
  Impl& I = *impl_;
  engine_retire(streams);

  static thread_local std::vector<uint32_t> protect_idx, missing_idx;
  protect_idx.clear();
  missing_idx.clear();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t e = experts[i];
    if (e >= n_expert_) continue;
    const uint32_t idx = (uint32_t)layer * n_expert_ + e;
    if (std::find(protect_idx.begin(), protect_idx.end(), idx) != protect_idx.end()) continue;
    protect_idx.push_back(idx);
    if (device_of_[idx] < 0 && pool_slot_of(layer, e) >= 0) missing_idx.push_back(idx);
  }
  estats_.preload_hints += (uint64_t)missing_idx.size();
  if (missing_idx.empty()) return;

  const uint32_t max_moves = AFF_CACHED_ENV_U32(sp_dspark_preload_max, []() -> uint32_t {
    const char* v = std::getenv("AFF_DSPARK_PRELOAD_MAX");
    if (!v || !*v) return 4u;
    const int m = std::atoi(v);
    return m > 1 ? (uint32_t)m : 1u;
  }());
  const uint32_t cap = std::min<uint32_t>(max_moves, shadow_slots_ > 0u ? shadow_slots_ : 4u);

  // Force ensure_ev_layer() inside engine_issue() to record a fresh compute-stream event.
  I.gate_tick = UINT64_MAX;
  const uint32_t c = layer_class(layer);
  uint32_t issued = 0u;
  for (uint32_t up : missing_idx) {
    if (issued >= cap) break;
    if (c >= I.free_slab_cls.size() || I.free_slab_cls[c].empty() ||
        (!pool_full_ && I.free_pool.empty()))
      break;
    uint32_t down = 0u;
    const bool ok = (n_cls_ <= 1u)
                        ? heat_.pick_hint(up, &down, protect_idx.data(), (uint32_t)protect_idx.size())
                        : pick_hint_same_class(up, &down, protect_idx.data(), (uint32_t)protect_idx.size());
    if (!ok) continue;
    if (!engine_issue(up, /*promote=*/true, streams)) break;
    (void)engine_issue(down, /*promote=*/false, streams);
    ++issued;
    ++estats_.preload_issued;
  }
}

bool StaticPlacement::ensure_loan_streams_and_stager() {
  if (!enabled_ || !impl_) return false;
  Impl& I = *impl_;
  const size_t R = devs_.size();
  if (I.mv.size() < R) I.mv.resize(R, nullptr);
  if (I.ev_layer.size() < R) I.ev_layer.resize(R, nullptr);
  if (I.ev_moe_done.size() < R) I.ev_moe_done.resize(R, nullptr);
  if (I.compute_streams.size() < R) I.compute_streams.resize(R, nullptr);
  if (I.loan_prefill_barrier.size() < R) I.loan_prefill_barrier.resize(R, nullptr);
  if (I.loan_need_barrier.size() < R) I.loan_need_barrier.resize(R, 0u);
  HipDeviceGuard dev_guard;
  for (size_t dv = 0; dv < R; ++dv) {
    if (aff_set_device_force(devs_[dv]) != hipSuccess) continue;
    if (!I.mv[dv]) {
      if (hipStreamCreateWithFlags(&I.mv[dv], hipStreamNonBlocking) != hipSuccess) {
        return false;
      }
    }
    if (!I.ev_layer[dv]) (void)hipEventCreateWithFlags(&I.ev_layer[dv], hipEventDisableTiming);
    if (!I.ev_moe_done[dv]) (void)hipEventCreateWithFlags(&I.ev_moe_done[dv], hipEventDisableTiming);
    if (!I.loan_prefill_barrier[dv])
      (void)hipEventCreateWithFlags(&I.loan_prefill_barrier[dv], hipEventDisableTiming);
  }
  return true;
}

bool StaticPlacement::ensure_sdma_ring(size_t dv, size_t max_tiles) {
  if (!impl_ || dv >= devs_.size() || dv >= 8) return false;
  Impl& I = *impl_;
  HipDeviceGuard dev_guard;
  if (aff_set_device_force(devs_[dv]) != hipSuccess) return false;
  if (!I.sdma_d_pool_plan[dv]) {
    if (hipMalloc((void**)&I.sdma_d_pool_plan[dv], sizeof(MoePoolPlanOut)) != hipSuccess) {
      I.sdma_d_pool_plan[dv] = nullptr;
      (void)hipGetLastError();
      return false;
    }
  }
  const size_t need_tiles = std::max<size_t>(max_tiles, 256u);
  if (I.sdma_d_tiles_cap[dv] < need_tiles) {
    if (I.sdma_d_tiles[dv][0] || I.sdma_d_tiles[dv][1]) {
      // Wait for any in-flight async layer reading the previous ring tile buffers before freeing.
      if (dv < I.compute_streams.size() && I.compute_streams[dv]) {
        (void)hipStreamSynchronize(I.compute_streams[dv]);
      } else {
        (void)hipDeviceSynchronize();
      }
      for (int s = 0; s < 2; ++s) {
        if (I.sdma_d_tiles[dv][s]) {
          (void)hipFree(I.sdma_d_tiles[dv][s]);
          I.sdma_d_tiles[dv][s] = nullptr;
        }
      }
      I.sdma_d_tiles_cap[dv] = 0u;
    }
    const size_t bytes = 3u * need_tiles * sizeof(ExpertTile);
    for (int s = 0; s < 2; ++s) {
      if (hipMalloc((void**)&I.sdma_d_tiles[dv][s], bytes) != hipSuccess) {
        for (int j = 0; j < s; ++j) {
          if (I.sdma_d_tiles[dv][j]) {
            (void)hipFree(I.sdma_d_tiles[dv][j]);
            I.sdma_d_tiles[dv][j] = nullptr;
          }
        }
        I.sdma_d_tiles[dv][s] = nullptr;
        (void)hipGetLastError();
        return false;
      }
    }
    I.sdma_d_tiles_cap[dv] = need_tiles;
    aff::aff_sp_bump_scratch_epoch();
  }
  auto mk_ev = [](hipEvent_t& ev) -> bool {
    if (ev) return true;
    return hipEventCreateWithFlags(&ev, hipEventDisableTiming) == hipSuccess;
  };
  if (!mk_ev(I.sdma_ev_by_ready[dv])) {
    (void)hipGetLastError();
    return false;
  }
  for (uint32_t i = 0; i < Impl::kSdmaEvRing; ++i) {
    if (!mk_ev(I.sdma_ev_copy[dv][i]) || !mk_ev(I.sdma_ev_comp[dv][i])) {
      (void)hipGetLastError();
      return false;
    }
  }
  return true;
}

void StaticPlacement::free_sdma_ring() {
  if (!impl_) return;
  Impl& I = *impl_;
  HipDeviceGuard dev_guard;
  for (size_t dv = 0; dv < devs_.size() && dv < 8; ++dv) {
    (void)aff_set_device_force(devs_[dv]);
    if (I.sdma_d_pool_plan[dv]) { (void)hipFree(I.sdma_d_pool_plan[dv]); I.sdma_d_pool_plan[dv] = nullptr; }
    for (int s = 0; s < 2; ++s) {
      if (I.sdma_d_tiles[dv][s]) { (void)hipFree(I.sdma_d_tiles[dv][s]); I.sdma_d_tiles[dv][s] = nullptr; }
    }
    I.sdma_d_tiles_cap[dv] = 0u;
    if (I.sdma_ev_by_ready[dv]) { (void)hipEventDestroy(I.sdma_ev_by_ready[dv]); I.sdma_ev_by_ready[dv] = nullptr; }
    for (uint32_t i = 0; i < Impl::kSdmaEvRing; ++i) {
      if (I.sdma_ev_copy[dv][i]) { (void)hipEventDestroy(I.sdma_ev_copy[dv][i]); I.sdma_ev_copy[dv][i] = nullptr; }
      if (I.sdma_ev_comp[dv][i]) { (void)hipEventDestroy(I.sdma_ev_comp[dv][i]); I.sdma_ev_comp[dv][i] = nullptr; }
    }
  }
}

bool StaticPlacement::init_dec_prestage_ring(size_t dv) {
  if (!impl_ || dv >= devs_.size() || dv >= 8) return false;
  Impl& I = *impl_;
  auto& D = I.dec_ps[dv];
  if (D.n_slots == 0u || D.slot_ptrs.empty()) return false;
  HipDeviceGuard dev_guard;
  if (aff_set_device_force(devs_[dv]) != hipSuccess) return false;
  if (!D.h_tags) {
    void* hp = nullptr;
    void* dp = nullptr;
    if (hipHostMalloc(&hp, kDecPrestageRingCap * sizeof(uint32_t),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess &&
        hipHostMalloc(&hp, kDecPrestageRingCap * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    std::memset(hp, 0, kDecPrestageRingCap * sizeof(uint32_t));
    if (hipHostGetDevicePointer(&dp, hp, 0) != hipSuccess || !dp) {
      (void)hipHostFree(hp);
      (void)hipGetLastError();
      return false;
    }
    D.h_tags = (uint32_t*)hp;
    D.d_tags = (uint32_t*)dp;
  } else {
    std::memset(D.h_tags, 0, kDecPrestageRingCap * sizeof(uint32_t));
  }
  if (!D.h_done_seq) {
    void* hp = nullptr;
    void* dp = nullptr;
    if (hipHostMalloc(&hp, sizeof(uint32_t),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess &&
        hipHostMalloc(&hp, sizeof(uint32_t), hipHostMallocMapped) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    *(uint32_t*)hp = 0u;
    if (hipHostGetDevicePointer(&dp, hp, 0) != hipSuccess || !dp) {
      (void)hipHostFree(hp);
      (void)hipGetLastError();
      return false;
    }
    D.h_done_seq = (uint32_t*)hp;
    D.d_done_seq = (uint32_t*)dp;
  } else {
    __atomic_store_n(D.h_done_seq, 0u, __ATOMIC_RELEASE);
  }
  if (!D.h_mail) {
    void* hp = nullptr;
    void* dp = nullptr;
    if (hipHostMalloc(&hp, sizeof(DecPrestageMailbox),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess &&
        hipHostMalloc(&hp, sizeof(DecPrestageMailbox), hipHostMallocMapped) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    std::memset(hp, 0, sizeof(DecPrestageMailbox));
    if (hipHostGetDevicePointer(&dp, hp, 0) != hipSuccess || !dp) {
      (void)hipHostFree(hp);
      (void)hipGetLastError();
      return false;
    }
    D.h_mail = (DecPrestageMailbox*)hp;
    D.d_mail = (DecPrestageMailbox*)dp;
  }
  if (!D.d_mail_head) {
    if (hipMalloc((void**)&D.d_mail_head, sizeof(uint64_t)) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    (void)hipMemset(D.d_mail_head, 0, sizeof(uint64_t));
  }
  if (!D.d_ptrs) {
    if (hipMalloc((void**)&D.d_ptrs, kDecPrestageRingCap * sizeof(uint8_t*)) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
  }
  uint8_t* h_ptrs[kDecPrestageRingCap] = {};
  for (uint32_t s = 0; s < D.n_slots && s < kDecPrestageRingCap; ++s) {
    h_ptrs[s] = D.slot_ptrs[s];
    D.slot_use_seq[s] = 0u;
    D.pending_ev[s] = false;
    D.pending_tag[s] = 0u;
    if (!D.ev_copy[s]) (void)hipEventCreateWithFlags(&D.ev_copy[s], hipEventDisableTiming);
  }
  if (hipMemcpy(D.d_ptrs, h_ptrs, kDecPrestageRingCap * sizeof(uint8_t*), hipMemcpyHostToDevice) !=
      hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (!D.d_tile_exp) {
    if (hipMalloc((void**)&D.d_tile_exp, 256u * sizeof(uint16_t)) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
  }
  if (!D.d_hits) {
    if (hipMalloc((void**)&D.d_hits, sizeof(uint32_t)) == hipSuccess) {
      (void)hipMemset(D.d_hits, 0, sizeof(uint32_t));
    } else {
      D.d_hits = nullptr;
      (void)hipGetLastError();
    }
  }
  return true;
}

void StaticPlacement::start_dec_prestage_feeder() {
  if (!impl_ || sp_decode_sdma_prestage_mode() != 1u || !pool_full_ || !pool_enabled()) return;
  Impl& I = *impl_;
  const size_t R = std::min<size_t>(devs_.size(), 8u);
  bool any_ring = false;
  for (size_t dv = 0; dv < R; ++dv) {
    if (I.dec_ps[dv].n_slots > 0u && I.dec_ps[dv].h_mail && I.dec_ps[dv].h_tags) {
      any_ring = true;
      break;
    }
  }
  if (!any_ring) return;
  if (!ensure_loan_streams_and_stager()) return;
  I.dec_ps_stop.store(false, std::memory_order_release);
  I.dec_ps_pause_req.store(!loan_eligible_, std::memory_order_release);
  I.dec_ps_active.store(true, std::memory_order_release);

  // Per-card dedicated NUMA-0 SDMA feeder threads: both PCIe 3.0 x16 SDMA engines fire in
  // true parallel at t = 0 us with zero cross-card polling or hipSetDevice switching.
  for (size_t dv = 0; dv < R; ++dv) {
    auto& D0 = I.dec_ps[dv];
    if (I.dec_ps_threads[dv].joinable()) continue;
    if (!D0.n_slots || !D0.h_mail || !D0.h_tags || !D0.h_done_seq) continue;
    I.dec_ps_paused[dv].store(false, std::memory_order_release);
    I.dec_ps_threads[dv] = std::thread([this, dv] {
      pin_feeder_numa0();
      Impl& I2 = *impl_;
      auto& D = I2.dec_ps[dv];
      (void)aff_set_device_force(devs_[dv]);
      uint32_t idle_spins = 0u;
      bool was_paused = false;
      while (!I2.dec_ps_stop.load(std::memory_order_acquire)) {
        if (I2.dec_ps_pause_req.load(std::memory_order_acquire)) {
          if (!was_paused) {
            if (D.h_mail) {
              D.mail_tail = __atomic_load_n(&D.h_mail->head, __ATOMIC_ACQUIRE);
            }
            if (D.h_tags) {
              for (uint32_t s = 0; s < D.n_slots && s < kDecPrestageRingCap; ++s) {
                __atomic_store_n(&D.h_tags[s], 0u, __ATOMIC_RELEASE);
                D.pending_ev[s] = false;
              }
            }
            was_paused = true;
          }
          I2.dec_ps_paused[dv].store(true, std::memory_order_release);
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          idle_spins = 0u;
          continue;
        }
        if (was_paused) {
          (void)aff_set_device_force(devs_[dv]);
          was_paused = false;
        }
        if (dv >= I2.mv.size() || !I2.mv[dv]) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        bool did_work = false;
        // Complete any fallback event-based tag writes.
        if (!D.write_val_ok) {
          for (uint32_t s = 0; s < D.n_slots && s < kDecPrestageRingCap; ++s) {
            if (!D.pending_ev[s] || !D.ev_copy[s]) continue;
            if (hipEventQuery(D.ev_copy[s]) == hipSuccess) {
              __atomic_store_n(&D.h_tags[s], D.pending_tag[s], __ATOMIC_RELEASE);
              D.pending_ev[s] = false;
              did_work = true;
            } else {
              (void)hipGetLastError();
            }
          }
        }
        const uint64_t head = __atomic_load_n(&D.h_mail->head, __ATOMIC_ACQUIRE);
        if (head > D.mail_tail) {
          did_work = true;
          if (head - D.mail_tail > kDecPrestageMailSlots) {
            D.mail_tail = head - kDecPrestageMailSlots;
          }
          const uint64_t latest = head - 1ull;
          D.mail_tail = head;
          const DecPrestageMailSlot ms = D.h_mail->slot[latest % kDecPrestageMailSlots];
          const uint64_t ss = (ms.layer < n_layer_) ? slot_stride(ms.layer) : 0ull;
          const ExpertShardLayout& Lsh =
              (tp_parts_ > 1 && ms.layer < layer_shards_.size()) ? layer_shards_[ms.layer] : shard_;
          const uint64_t dn_off = Lsh.data_off[2];
          const uint64_t dn_bytes = (ss > dn_off) ? (ss - dn_off) : 0ull;
          const bool dn_ok =
              (dn_bytes > 0ull && dn_bytes <= D.slot_bytes && Lsh.scale_off[2] >= dn_off &&
               (Lsh.rscale_off[2] == 0u || Lsh.rscale_off[2] >= dn_off));
          const uint32_t done_seq = __atomic_load_n(D.h_done_seq, __ATOMIC_ACQUIRE);
          if (ms.seq && ms.n_pool && ss && dn_ok && (int32_t)(done_seq - ms.seq) < 0) {
            std::unique_lock<std::mutex> mv_lk(I2.mv_mu[dv], std::try_to_lock);
            if (mv_lk.owns_lock()) {
              const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * ss : 0ull;
              constexpr uint32_t kMaxCopy = 4u;
              const uint32_t np =
                  std::min<uint32_t>(std::min<uint32_t>(ms.n_pool, kDecPrestageMaxExp), kMaxCopy);
              for (uint32_t i = 0; i < np; ++i) {
                if (I2.dec_ps_pause_req.load(std::memory_order_acquire) ||
                    I2.dec_ps_stop.load(std::memory_order_acquire))
                  break;
                const uint32_t exp = ms.exp[i];
                if (exp >= n_expert_) continue;
                const uint8_t* src = pool_resident(ms.layer, exp);
                if (!src) continue;
                uint32_t chosen = UINT32_MAX;
                for (uint32_t probe = 0; probe < D.n_slots; ++probe) {
                  const uint32_t s = (D.next_slot + probe) % D.n_slots;
                  if (D.pending_ev[s]) continue;
                  if (D.slot_use_seq[s] == 0u ||
                      (int32_t)(done_seq - D.slot_use_seq[s]) >= 0) {
                    chosen = s;
                    D.next_slot = (s + 1u) % D.n_slots;
                    break;
                  }
                }
                if (chosen == UINT32_MAX) break;
                __atomic_store_n(&D.h_tags[chosen], 0u, __ATOMIC_RELEASE);
                D.slot_use_seq[chosen] = ms.seq;
                D.used_since_pause.store(true, std::memory_order_release);
                if (hip_memcpy_h2d_pinchunk_async(D.slot_ptrs[chosen], src + dv_off + dn_off,
                                                  dn_bytes, I2.mv[dv]) != hipSuccess) {
                  (void)hipGetLastError();
                  break;
                }
                const uint32_t tag = dec_prestage_make_tag(ms.seq, ms.layer, exp);
                if (D.write_val_ok) {
                  const hipError_t werr = hipStreamWriteValue32(I2.mv[dv], &D.d_tags[chosen], tag, 0);
                  if (werr != hipSuccess) {
                    (void)hipGetLastError();
                    D.write_val_ok = false;
                    if (D.ev_copy[chosen] && hipEventRecord(D.ev_copy[chosen], I2.mv[dv]) == hipSuccess) {
                      D.pending_tag[chosen] = tag;
                      D.pending_ev[chosen] = true;
                    }
                  }
                } else if (D.ev_copy[chosen]) {
                  if (hipEventRecord(D.ev_copy[chosen], I2.mv[dv]) == hipSuccess) {
                    D.pending_tag[chosen] = tag;
                    D.pending_ev[chosen] = true;
                  }
                }
                // Flush ROCm SDMA command queue immediately to avoid 50-150 us batching latency.
                if (hipStreamQuery(I2.mv[dv]) != hipSuccess) (void)hipGetLastError();
              }
            }
          }
        }
        if (did_work) {
          idle_spins = 0u;
        } else {
          if (++idle_spins < 800u) {
            std::this_thread::yield();
          } else {
            std::this_thread::sleep_for(std::chrono::microseconds(250));
          }
        }
      }
      I2.dec_ps_paused[dv].store(true, std::memory_order_release);
    });
  }
}

void StaticPlacement::pause_dec_prestage_feeder(bool pause) {
  if (!impl_) return;
  Impl& I = *impl_;
  const size_t R = std::min<size_t>(devs_.size(), 8u);
  bool any_thread = false;
  for (size_t dv = 0; dv < R; ++dv) any_thread |= I.dec_ps_threads[dv].joinable();
  if (!any_thread) {
    I.dec_ps_pause_req.store(pause, std::memory_order_release);
    return;
  }
  if (pause) {
    I.dec_ps_pause_req.store(true, std::memory_order_release);
    for (size_t dv = 0; dv < R; ++dv) {
      if (!I.dec_ps_threads[dv].joinable()) continue;
      while (!I.dec_ps_paused[dv].load(std::memory_order_acquire) &&
             !I.dec_ps_stop.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }
    // Drain any in-flight SDMA copies issued into borrowed vram_loan tail slots before returning.
    HipDeviceGuard dev_guard;
    for (size_t dv = 0; dv < R; ++dv) {
      auto& D = I.dec_ps[dv];
      if (!D.used_since_pause.exchange(false, std::memory_order_acq_rel)) continue;
      if (dv < I.mv.size() && I.mv[dv]) {
        std::lock_guard<std::mutex> mv_lk(I.mv_mu[dv]);
        if (aff_set_device_force(devs_[dv]) == hipSuccess) (void)hipStreamSynchronize(I.mv[dv]);
      }
      if (D.h_tags) {
        for (uint32_t s = 0; s < D.n_slots && s < kDecPrestageRingCap; ++s) {
          __atomic_store_n(&D.h_tags[s], 0u, __ATOMIC_RELEASE);
          D.slot_use_seq[s] = 0u;
          D.pending_ev[s] = false;
        }
      }
    }
  } else {
    // Clear paused flags BEFORE releasing pause_req so a subsequent pause(true) never observes
    // a stale paused==true from the previous pause cycle.
    for (size_t dv = 0; dv < R; ++dv) {
      I.dec_ps_paused[dv].store(false, std::memory_order_release);
    }
    I.dec_ps_pause_req.store(false, std::memory_order_release);
  }
}

void StaticPlacement::stop_dec_prestage_feeder() {
  if (!impl_) return;
  Impl& I = *impl_;
  I.dec_ps_pause_req.store(true, std::memory_order_release);
  I.dec_ps_stop.store(true, std::memory_order_release);
  for (size_t dv = 0; dv < 8u; ++dv) {
    if (I.dec_ps_threads[dv].joinable()) I.dec_ps_threads[dv].join();
  }
  I.dec_ps_active.store(false, std::memory_order_release);
}

void StaticPlacement::free_dec_prestage() {
  if (!impl_) return;
  stop_dec_prestage_feeder();
  Impl& I = *impl_;
  HipDeviceGuard dev_guard;
  for (size_t dv = 0; dv < devs_.size() && dv < 8; ++dv) {
    (void)aff_set_device_force(devs_[dv]);
    auto& D = I.dec_ps[dv];
    if (D.h_tags) { (void)hipHostFree(D.h_tags); D.h_tags = nullptr; D.d_tags = nullptr; }
    if (D.h_done_seq) { (void)hipHostFree(D.h_done_seq); D.h_done_seq = nullptr; D.d_done_seq = nullptr; }
    if (D.h_mail) { (void)hipHostFree(D.h_mail); D.h_mail = nullptr; D.d_mail = nullptr; }
    if (D.d_mail_head) { (void)hipFree(D.d_mail_head); D.d_mail_head = nullptr; }
    if (D.d_ptrs) { (void)hipFree(D.d_ptrs); D.d_ptrs = nullptr; }
    if (D.d_tile_exp) { (void)hipFree(D.d_tile_exp); D.d_tile_exp = nullptr; }
    if (D.d_hits) { (void)hipFree(D.d_hits); D.d_hits = nullptr; }
    for (uint32_t s = 0; s < kDecPrestageRingCap; ++s) {
      if (D.ev_copy[s]) { (void)hipEventDestroy(D.ev_copy[s]); D.ev_copy[s] = nullptr; }
    }
    D.slot_ptrs.clear();
    D.n_slots = 0u;
    D.slot_bytes = 0u;
  }
}

void StaticPlacement::init_prefill_stager() {
  if (!enabled_ || !impl_ || !pool_full_ || pref_cap_ > 0u || route_tag_ == 'S' ||
      !sp_prefill_stager_enabled() || !max_slot_stride_ || pstage_cap_ > 0u)
    return;
  const uint32_t want = sp_prefill_stage_slots();
  if (!want) return;
  const size_t R = devs_.size();
  const uint64_t ss = max_slot_stride_;
  uint32_t fit = want;
  HipDeviceGuard dev_guard;
  constexpr uint64_t kStagerReserve = 64ull << 20;
  for (size_t dv = 0; dv < R && dv < 8; ++dv) {
    if (aff_set_device_force(devs_[dv]) != hipSuccess) { fit = 0u; break; }
    size_t fb = 0, tb = 0;
    if (!hip_free_vram_checked(devs_[dv], (uint64_t*)&fb, (uint64_t*)&tb))
      (void)hipMemGetInfo(&fb, &tb);
    const uint64_t card_slots = (fb > kStagerReserve) ? ((fb - kStagerReserve) / ss) : 0ull;
    fit = std::min<uint32_t>(fit, (uint32_t)card_slots);
  }
  if (!fit) {
    return;
  }
  if (!ensure_loan_streams_and_stager()) {
    return;
  }
  Impl& I = *impl_;
  I.pstage_slots.assign(R, {});
  bool ok = true;
  for (size_t dv = 0; dv < R && dv < 8; ++dv) {
    if (aff_set_device_force(devs_[dv]) != hipSuccess ||
        hipMalloc((void**)&pstage_slab_[dv], (size_t)fit * ss) != hipSuccess) {
      ok = false;
      break;
    }
    I.pstage_slots[dv].resize(fit);
    for (uint32_t s = 0; s < fit; ++s) {
      auto& ps = I.pstage_slots[dv][s];
      ps.ptr = pstage_slab_[dv] + (size_t)s * ss;
      if (hipEventCreateWithFlags(&ps.ev_mv, hipEventDisableTiming) != hipSuccess ||
          hipEventCreateWithFlags(&ps.ev_use, hipEventDisableTiming) != hipSuccess) {
        ok = false;
        break;
      }
    }
    if (!ok) break;
  }
  if (!ok) {
    free_prefill_stager();
    (void)hipGetLastError();
    return;
  }
  pstage_cap_ = fit;
  I.pstage_addr.assign(R * (size_t)n_layer_ * n_expert_, 0ull);
  aff::ui::err("prefill stager: %u SDMA staging slots/card (%.1f MiB/card, immutable pool)\n",
               pstage_cap_, (double)pstage_cap_ * (double)ss / 1048576.0);
}

void StaticPlacement::free_prefill_stager() {
  if (!impl_) return;
  Impl& I = *impl_;
  HipDeviceGuard dev_guard;
  for (size_t dv = 0; dv < devs_.size() && dv < 8; ++dv) {
    (void)aff_set_device_force(devs_[dv]);
    if (dv < I.pstage_slots.size()) {
      for (auto& ps : I.pstage_slots[dv]) {
        if (ps.ev_mv) (void)hipEventDestroy(ps.ev_mv);
        if (ps.ev_use) (void)hipEventDestroy(ps.ev_use);
      }
    }
    if (pstage_slab_[dv]) {
      (void)hipFree(pstage_slab_[dv]);
      pstage_slab_[dv] = nullptr;
    }
  }
  I.pstage_slots.clear();
  I.pstage_addr.clear();
  pstage_cap_ = 0u;
  pstage_active_ = false;
  pstage_mover_drained_ = false;
}

void StaticPlacement::drain_prefill_stager() {
  if (!impl_ || !pstage_active_) return;
  Impl& I = *impl_;
  HipDeviceGuard dev_guard;
  for (size_t dv = 0; dv < devs_.size(); ++dv) {
    (void)aff_set_device_force(devs_[dv]);
    if (dv < I.mv.size() && I.mv[dv]) (void)hipStreamSynchronize(I.mv[dv]);
    if (dv < I.pstage_slots.size()) {
      for (auto& ps : I.pstage_slots[dv]) {
        ps.staged = false;
        ps.published = false;
        ps.mv_pending = false;
        ps.use_pending = false;
        ps.owner_idx = UINT32_MAX;
        ps.pool_slot = -1;
      }
    }
  }
  if (!I.pstage_addr.empty()) std::fill(I.pstage_addr.begin(), I.pstage_addr.end(), 0ull);
  pstage_active_ = false;
  pstage_mover_drained_ = false;
}

void StaticPlacement::set_compute_streams(void* const* streams, size_t n) {
  if (!impl_ || !streams) return;
  Impl& I = *impl_;
  if (I.compute_streams.size() < devs_.size()) I.compute_streams.resize(devs_.size(), nullptr);
  const size_t cnt = std::min(n, devs_.size());
  for (size_t dv = 0; dv < cnt; ++dv) I.compute_streams[dv] = (hipStream_t)streams[dv];
}

bool StaticPlacement::set_vram_loan_ranges(size_t dv, const LoanRange* ranges, size_t n) {
  if (!enabled_ || !impl_ || dv >= devs_.size()) return false;
  pause_dec_prestage_feeder(true);
  if (loan_any_active_) reclaim_vram_loan();
  Impl& I = *impl_;
  const size_t R = devs_.size();
  if (I.loan_slots.size() < R) I.loan_slots.resize(R);
  if (loan_addr_.size() != R * (size_t)n_layer_ * n_expert_)
    loan_addr_.assign(R * (size_t)n_layer_ * n_expert_, 0ull);
  HipDeviceGuard dev_guard;
  (void)aff_set_device_force(devs_[dv]);
  for (auto& ls : I.loan_slots[dv]) {
    if (ls.ev_copy) (void)hipEventDestroy(ls.ev_copy);
    if (ls.ev_use) (void)hipEventDestroy(ls.ev_use);
  }
  I.loan_slots[dv].clear();
  if (dv < 8) {
    I.dec_ps[dv].slot_ptrs.clear();
    I.dec_ps[dv].n_slots = 0u;
    I.dec_ps[dv].slot_bytes = 0u;
  }
  if (dv < kMaxGpuDevices) {
    I.loan_cand_cls_t1[dv].clear();
    I.loan_cand_cls_t2[dv].clear();
    I.loan_cand_tick[dv] = 0u;
    I.loan_cold_win_start[dv] = 0u;
    I.loan_cold_win_bytes[dv] = 0ull;
  }

  if (!sp_vram_loan_enabled() || !ranges || !n || !max_slot_stride_) {
    return true;
  }

  // Exclude any interior decode-active slices of DenseGpu external arenas (`bydn_`/`ba8_`).
  struct Band { uintptr_t lo, hi; };
  std::vector<Band> excl;
  uint32_t max_rows = std::max<uint32_t>(1u, shard_.rows[0]);
  for (const auto& S : layer_shards_) max_rows = std::max(max_rows, S.rows[0]);
  const size_t gu_guard = std::max<size_t>(
      4u << 20,
      (size_t)kSpecTok * kMoePlanMaxK * (size_t)max_rows * sizeof(uint16_t) +
          (1u << 20));
  auto add_excl = [&](void* p, size_t len) {
    if (!p || !len) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    excl.push_back({a, a + len});
  };
  if (dv < 8 && ext_bydn_[dv] && ext_bydn_bytes_[dv] > 0u)
    add_excl(ext_bydn_[dv], std::min<size_t>(ext_bydn_bytes_[dv], 8u << 20));
  if (dv < 8 && ext_ba8_narrow_[dv] && ext_ba8_narrow_bytes_[dv] > 0u)
    add_excl(ext_ba8_narrow_[dv], std::min<size_t>(ext_ba8_narrow_bytes_[dv], 4u << 20));
  else if (dv < 8 && ext_ba8_[dv] && ext_ba8_bytes_[dv] > 0u)
    add_excl(ext_ba8_[dv], std::min<size_t>(ext_ba8_bytes_[dv], 4u << 20));
  if (dv < 8 && bydn_ext_[dv] && barena_narrow_[dv]) {
    add_excl(bg_[dv], gu_guard);
    add_excl(bu_[dv], gu_guard);
    add_excl(bq8_[dv], 2u << 20);
    add_excl(bqs_[dv], 1u << 20);
  }
  if (dv < 8 && ba8_ext_[dv] && barena_narrow_[dv]) {
    add_excl(ba8_[dv], 4u << 20);
    add_excl(bas_[dv], 1u << 20);
  }
  std::sort(excl.begin(), excl.end(), [](const Band& a, const Band& b) { return a.lo < b.lo; });
  {
    std::vector<Band> merged;
    merged.reserve(excl.size());
    for (const Band& b : excl) {
      if (b.lo >= b.hi) continue;
      if (!merged.empty() && b.lo <= merged.back().hi)
        merged.back().hi = std::max(merged.back().hi, b.hi);
      else
        merged.push_back(b);
    }
    excl.swap(merged);
  }

  const bool multi_cls = (n_cls_ > 1u && sp_loan_multi_class_enabled());
  std::vector<uint64_t> cls_ss(n_cls_, 0ull);
  uint64_t min_ss = UINT64_MAX;
  uint64_t max_ss = 0ull;
  for (uint32_t c = 0; c < n_cls_; ++c) {
    const uint64_t a = (cls_stride_[c] + 255ull) & ~255ull;
    cls_ss[c] = a;
    if (a > 0ull) {
      min_ss = std::min(min_ss, a);
      max_ss = std::max(max_ss, a);
    }
  }
  if (min_ss == UINT64_MAX || max_ss == 0ull) {
    return true;
  }

  std::vector<uint64_t> cls_w(n_cls_, 0ull);
  uint64_t w_sum = 0ull;
  if (multi_cls) {
    if (pool_enabled()) {
      const size_t n_total = (size_t)n_layer_ * n_expert_;
      std::unique_lock<std::mutex> bonus_lk;
      const bool chk_bonus = !I.bonus_slab.empty() && dv < I.bonus_slab.size() &&
                             I.bonus_slab[dv] != nullptr &&
                             bonus_off_.size() >= (dv + 1u) * n_total;
      if (chk_bonus) bonus_lk = std::unique_lock<std::mutex>(I.bonus_mu);
      for (uint32_t l = 0; l < n_layer_; ++l) {
        const uint32_t c = layer_class(l);
        for (uint32_t e = 0; e < n_expert_; ++e) {
          const uint32_t idx = l * n_expert_ + e;
          if (is_resident_on_card(dv, idx)) continue;
          if (bonus_ep_full_mode_ && idx < bonus_ep_owner_.size() && bonus_ep_owner_[idx] >= 0) continue;
          if (chk_bonus && bonus_off_[dv * n_total + idx] != UINT64_MAX) continue;
          if (!pool_resident(l, e)) continue;
          ++cls_w[c];
          ++w_sum;
        }
      }
    }
    if (w_sum == 0ull) {
      for (uint32_t l = 0; l < n_layer_; ++l) {
        ++cls_w[layer_class(l)];
        ++w_sum;
      }
    }
  } else {
    cls_w[0] = 1ull;
    w_sum = 1ull;
  }

  std::vector<int64_t> deficit(n_cls_, 0ll);
  const uint64_t step_min = multi_cls ? min_ss : max_ss;
  bool event_oom = false;
  for (size_t i = 0; i < n && !event_oom; ++i) {
    if (!ranges[i].ptr || ranges[i].bytes < step_min) continue;
    uintptr_t cur = (reinterpret_cast<uintptr_t>(ranges[i].ptr) + 255u) & ~uintptr_t(255u);
    const uintptr_t end =
        (reinterpret_cast<uintptr_t>(ranges[i].ptr) + ranges[i].bytes) & ~uintptr_t(255u);
    size_t ex_i = 0u;
    while (cur + step_min <= end) {
      while (ex_i < excl.size() && excl[ex_i].hi <= cur) ++ex_i;
      if (ex_i < excl.size() && excl[ex_i].lo <= cur) {
        cur = (excl[ex_i].hi + 255u) & ~uintptr_t(255u);
        continue;
      }
      const uintptr_t seg_end = (ex_i < excl.size()) ? std::min(end, excl[ex_i].lo) : end;
      const uint64_t avail = (seg_end > cur) ? (uint64_t)(seg_end - cur) : 0ull;
      if (avail < step_min) {
        if (ex_i < excl.size() && seg_end == excl[ex_i].lo) {
          cur = (excl[ex_i].hi + 255u) & ~uintptr_t(255u);
          continue;
        }
        break;
      }

      uint32_t chosen = UINT32_MAX;
      uint64_t slot_bytes = 0ull;
      if (!multi_cls) {
        chosen = (n_cls_ == 1u) ? 0u : UINT32_MAX;
        slot_bytes = max_ss;
      } else {
        bool any_weighted_fits = false;
        for (uint32_t c = 0; c < n_cls_; ++c) {
          if (cls_w[c] > 0ull && cls_ss[c] > 0ull && cls_ss[c] <= avail) {
            any_weighted_fits = true;
            break;
          }
        }
        if (any_weighted_fits) {
          uint32_t target = UINT32_MAX;
          for (uint32_t c = 0; c < n_cls_; ++c) {
            if (cls_w[c] == 0ull) continue;
            deficit[c] += (int64_t)cls_w[c];
            if (target == UINT32_MAX || deficit[c] > deficit[target] ||
                (deficit[c] == deficit[target] && cls_ss[c] > cls_ss[target])) {
              target = c;
            }
          }
          if (target != UINT32_MAX && cls_ss[target] > 0ull && cls_ss[target] <= avail) {
            chosen = target;
          } else {
            // Largest smaller weighted class that fits in the gap/tail before ex_lo or end.
            for (uint32_t c = 0; c < n_cls_; ++c) {
              if (cls_w[c] == 0ull || cls_ss[c] == 0ull || cls_ss[c] > avail) continue;
              if (chosen == UINT32_MAX || cls_ss[c] > cls_ss[chosen] ||
                  (cls_ss[c] == cls_ss[chosen] && deficit[c] > deficit[chosen])) {
                chosen = c;
              }
            }
          }
          if (chosen != UINT32_MAX) deficit[chosen] -= (int64_t)w_sum;
        }
        if (chosen == UINT32_MAX) {
          for (uint32_t c = 0; c < n_cls_; ++c) {
            if (cls_ss[c] == 0ull || cls_ss[c] > avail) continue;
            if (chosen == UINT32_MAX || cls_ss[c] > cls_ss[chosen]) chosen = c;
          }
        }
        if (chosen == UINT32_MAX) break;
        slot_bytes = cls_ss[chosen];
      }

      Impl::LoanSlot ls;
      ls.ptr = reinterpret_cast<uint8_t*>(cur);
      ls.bytes = slot_bytes;
      ls.cls = chosen;
      if (hipEventCreateWithFlags(&ls.ev_copy, hipEventDisableTiming) != hipSuccess ||
          hipEventCreateWithFlags(&ls.ev_use, hipEventDisableTiming) != hipSuccess) {
        if (ls.ev_copy) (void)hipEventDestroy(ls.ev_copy);
        if (ls.ev_use) (void)hipEventDestroy(ls.ev_use);
        event_oom = true;
        break;
      }
      I.loan_slots[dv].push_back(ls);
      cur += slot_bytes;
    }
  }
  // A4 (`AFF_DECODE_SDMA_PRESTAGE=1`): borrow ONLY 6 slots/card from vram_loan tail for Down-only
  // SDMA prestaging (mode 2 borrows 0 slots; keeps 400/412 vram_loan slots!).
  if (sp_decode_sdma_prestage_mode() == 1u && route_tag_ != 'S' && dv < 8 &&
      I.loan_slots[dv].size() >= 48u && max_ss > 0ull) {
    constexpr uint32_t kDecPrestageBorrowCap = 6u;
    uint64_t max_dn_bytes = 0ull;
    if (tp_parts_ > 1) {
      for (const auto& S : layer_shards_) {
        if (S.stride > S.data_off[2])
          max_dn_bytes = std::max<uint64_t>(max_dn_bytes, S.stride - S.data_off[2]);
      }
    } else if (shard_.stride > shard_.data_off[2]) {
      max_dn_bytes = shard_.stride - shard_.data_off[2];
    }
    const uint64_t want_bytes = max_dn_bytes ? ((max_dn_bytes + 255ull) & ~255ull) : max_ss;
    auto& D = I.dec_ps[dv];
    D.slot_ptrs.clear();
    D.slot_bytes = UINT64_MAX;
    std::vector<size_t> borrow_idx;
    borrow_idx.reserve(kDecPrestageBorrowCap);
    for (size_t idx = I.loan_slots[dv].size();
         idx-- > 0 && borrow_idx.size() < kDecPrestageBorrowCap;) {
      const auto& ls = I.loan_slots[dv][idx];
      const uint64_t lbytes = ls.bytes ? ls.bytes : max_ss;
      if (ls.ptr && lbytes >= want_bytes) {
        borrow_idx.push_back(idx);
      }
    }
    if (!borrow_idx.empty()) {
      for (size_t bi : borrow_idx) {
        auto& ls = I.loan_slots[dv][bi];
        const uint64_t lbytes = ls.bytes ? ls.bytes : max_ss;
        D.slot_ptrs.push_back(ls.ptr);
        D.slot_bytes = std::min<uint64_t>(D.slot_bytes, lbytes);
        if (ls.ev_copy) (void)hipEventDestroy(ls.ev_copy);
        if (ls.ev_use) (void)hipEventDestroy(ls.ev_use);
        I.loan_slots[dv].erase(I.loan_slots[dv].begin() + (ptrdiff_t)bi);
      }
      D.n_slots = (uint32_t)D.slot_ptrs.size();
      if (init_dec_prestage_ring(dv)) {
        aff::ui::err("decode sdma prestage (down-only): card %zu borrowed %u ring slots from "
                     "vram_loan tail (remaining loan=%zu)\n",
                     dv, D.n_slots, I.loan_slots[dv].size());
      } else {
        D.slot_ptrs.clear();
        D.n_slots = 0u;
        D.slot_bytes = 0u;
      }
    } else {
      D.slot_bytes = 0u;
    }
  }
  ensure_loan_streams_and_stager();
  if (dv + 1 == R) {
    if (sp_decode_sdma_prestage_mode() == 1u && route_tag_ != 'S') {
      start_dec_prestage_feeder();
    }
    size_t tot_slots = 0;
    uint64_t tot_bytes = 0ull;
    std::vector<size_t> tot_cls(n_cls_, 0u);
    for (const auto& v : I.loan_slots) {
      tot_slots += v.size();
      for (const auto& ls : v) {
        tot_bytes += ls.bytes ? ls.bytes : max_ss;
        if (ls.cls < n_cls_) ++tot_cls[ls.cls];
      }
    }
    if (tot_slots > 0) {
      const double mib_per_card = (double)tot_bytes / (double)R / 1048576.0;
      if (multi_cls) {
        std::string cls_desc;
        for (uint32_t c = 0; c < n_cls_; ++c) {
          char buf[64];
          std::snprintf(buf, sizeof(buf), "%sc%u=%zu@%lluKiB", c ? " " : "", c, tot_cls[c],
                        (unsigned long long)(cls_ss[c] >> 10));
          cls_desc += buf;
        }
        aff::ui::err("vram loan: %zu slot(s) across %zu card(s) (%.1f MiB/card, %s)\n",
                     tot_slots, R, mib_per_card, cls_desc.c_str());
      } else {
        aff::ui::err("vram loan: %zu slot(s) across %zu card(s) (%.1f MiB/card, %llu KiB/slot)\n",
                     tot_slots, R, mib_per_card, (unsigned long long)(max_ss >> 10));
      }
    }
  }
  return true;
}

size_t StaticPlacement::loan_slot_count(size_t dv) const {
  if (!impl_ || dv >= impl_->loan_slots.size()) return 0u;
  return impl_->loan_slots[dv].size();
}

size_t StaticPlacement::loan_active_count(size_t dv) const {
  if (!impl_ || dv >= impl_->loan_slots.size()) return 0u;
  size_t cnt = 0u;
  for (const auto& ls : impl_->loan_slots[dv])
    if (ls.published || ls.copying) ++cnt;
  return cnt;
}

size_t StaticPlacement::loan_cls_free_count(size_t dv, uint32_t cls) const {
  if (!impl_ || dv >= impl_->loan_slots.size()) return 0u;
  size_t cnt = 0u;
  for (const auto& ls : impl_->loan_slots[dv]) {
    if (!ls.copying && !ls.published && !ls.pending_use_record && ls.cls == cls) ++cnt;
  }
  return cnt;
}

size_t StaticPlacement::loan_paired_count() const {
  if (!enabled_ || !impl_ || !loan_any_active_ || devs_.size() < 2u) return 0u;
  const Impl& I = *impl_;
  const size_t R = devs_.size();
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  if (!n_total || loan_addr_.size() < R * n_total) return 0u;
  const bool chk_bonus =
      !I.bonus_slab.empty() && bonus_off_.size() >= R * n_total;
  std::unique_lock<std::mutex> bonus_lk;
  if (chk_bonus) bonus_lk = std::unique_lock<std::mutex>(I.bonus_mu);
  size_t paired = 0u;
  for (uint32_t idx = 0; idx < n_total; ++idx) {
    bool any_loan = false;
    bool all_vram = true;
    for (size_t d = 0; d < R; ++d) {
      const bool on_loan = (loan_addr_[d * n_total + idx] != 0ull);
      const bool on_bonus = chk_bonus && d < I.bonus_slab.size() &&
                            I.bonus_slab[d] != nullptr &&
                            bonus_off_[d * n_total + idx] != UINT64_MAX;
      const bool on_res = is_resident_on_card(d, idx);
      any_loan |= on_loan;
      if (!on_loan && !on_bonus && !on_res) {
        all_vram = false;
        break;
      }
    }
    if (any_loan && all_vram) ++paired;
  }
  return paired;
}

uint64_t StaticPlacement::loan_cold_window_bytes(size_t dv) const {
  if (!impl_ || dv >= kMaxGpuDevices) return 0ull;
  return impl_->loan_cold_win_bytes[dv];
}

void StaticPlacement::loan_free_expert_on_promote(uint32_t idx) {
  if (!impl_) return;
  Impl& I = *impl_;
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  for (size_t dv = 0; dv < I.loan_slots.size() && dv < devs_.size(); ++dv) {
    if (dv * n_total + idx < loan_addr_.size()) loan_addr_[dv * n_total + idx] = 0ull;
    for (auto& ls : I.loan_slots[dv]) {
      if (ls.owner != idx) continue;
      ls.owner = UINT32_MAX;
      // Leave ls.copying intact if a loan H2D is still in flight on I.mv[dv]; loan_tick_admit()
      // retires it once ls.ev_copy signals and sees ls.owner == UINT32_MAX.
      if (ls.published) {
        ls.published = false;
        // Deferred until after engine_retire()'s flush() so ls.ev_use sits after plc_publish_hip.
        ls.pending_use_record = true;
      }
    }
  }
}

bool StaticPlacement::loan_admit_slot(size_t dv, uint32_t layer, uint32_t expert,
                                      void* copy_stream) {
  if (!enabled_ || !impl_ || !sp_vram_loan_enabled() || !loan_eligible_ || !pool_full_ ||
      !pool_enabled())
    return false;
  if (dv >= devs_.size() || dv >= impl_->loan_slots.size() || layer >= n_layer_ ||
      expert >= n_expert_)
    return false;
  const uint32_t idx = layer * n_expert_ + expert;
  if (is_resident_on_card(dv, idx)) return false;
  if (bonus_ep_full_mode_ && idx < bonus_ep_owner_.size() && bonus_ep_owner_[idx] >= 0) return false;
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  if (dv * n_total + idx < loan_addr_.size() && loan_addr_[dv * n_total + idx] != 0ull)
    return true;
  const uint8_t* src = pool_resident(layer, expert);
  if (!src) return false;
  if (!ensure_loan_streams_and_stager()) return false;
  Impl& I = *impl_;
  for (auto& ls : I.loan_slots[dv]) {
    if (ls.copying && ls.owner == idx) return true;
  }
  const uint32_t want_cls = layer_class(layer);
  const uint64_t ss = slot_stride(layer);
  Impl::LoanSlot* slot = nullptr;
  for (auto& ls : I.loan_slots[dv]) {
    if (ls.copying || ls.published || ls.pending_use_record) continue;
    const uint64_t lbytes = ls.bytes ? ls.bytes : max_slot_stride_;
    if (ls.cls == want_cls && lbytes >= ss) {
      slot = &ls;
      break;
    }
  }
  if (!slot) {
    uint64_t best_bytes = UINT64_MAX;
    for (auto& ls : I.loan_slots[dv]) {
      if (ls.copying || ls.published || ls.pending_use_record) continue;
      const uint64_t lbytes = ls.bytes ? ls.bytes : max_slot_stride_;
      if (lbytes >= ss && lbytes < best_bytes) {
        best_bytes = lbytes;
        slot = &ls;
      }
    }
  }
  if (!slot) return false;
  const uint64_t dv_off = (tp_parts_ > 1) ? (uint64_t)dv * ss : 0ull;
  HipDeviceGuard dev_guard;
  AFF_HIP_CHECK(aff_set_device_force(devs_[dv]));
  hipStream_t mst = copy_stream ? (hipStream_t)copy_stream : I.mv[dv];
  if (!mst) {
    return false;
  }
  std::unique_lock<std::mutex> mv_lk;
  if (dv < 8 && mst == I.mv[dv]) {
    mv_lk = std::unique_lock<std::mutex>(I.mv_mu[dv]);
  }
  if (dv < I.loan_need_barrier.size() && I.loan_need_barrier[dv]) {
    hipStream_t cst = (dv < I.compute_streams.size()) ? I.compute_streams[dv] : nullptr;
    if (cst && I.loan_prefill_barrier[dv]) {
      AFF_HIP_CHECK(hipEventRecord(I.loan_prefill_barrier[dv], cst));
      AFF_HIP_CHECK(hipStreamWaitEvent(mst, I.loan_prefill_barrier[dv], 0));
    }
    I.loan_need_barrier[dv] = 0u;
  }
  if (sp_loan_attn_window_enabled() && mst == I.mv[dv] && dv < I.ev_moe_done.size() &&
      I.ev_moe_done[dv] && I.ev_moe_done_valid[dv]) {
    AFF_HIP_CHECK(hipStreamWaitEvent(mst, I.ev_moe_done[dv], 0));
    I.ev_moe_done_valid[dv] = 0u;
  }
  if (slot->use_pending && slot->ev_use) {
    AFF_HIP_CHECK(hipStreamWaitEvent(mst, slot->ev_use, 0));
    slot->use_pending = false;
  }
  AFF_HIP_CHECK(hip_memcpy_h2d_pinchunk_async(slot->ptr, src + dv_off, ss, mst));
  if (slot->ev_copy) {
    AFF_HIP_CHECK(hipEventRecord(slot->ev_copy, mst));
    sp_stage_kick(slot->ev_copy);
  }
  slot->owner = idx;
  slot->copying = true;
  loan_any_active_ = true;
  estats_.loan_bytes += ss;
  return true;
}

void StaticPlacement::loan_tick_admit(void* const* streams) {
  if (!enabled_ || !impl_ || !pool_full_ || !pool_enabled() || !loan_eligible_ ||
      !sp_vram_loan_enabled() || n_cls_ == 0u)
    return;
  Impl& I = *impl_;
  const size_t R = devs_.size();
  const size_t R_lim = std::min<size_t>(R, kMaxGpuDevices);
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  if (!n_total || !streams) return;
  if (loan_addr_.size() != R * n_total) loan_addr_.assign(R * n_total, 0ull);
  if (!ensure_loan_streams_and_stager()) return;
  const uint64_t tick = ++I.loan_calls;
  HipDeviceGuard dev_guard;

  const uint32_t nc = n_cls_;
  static thread_local std::vector<uint8_t> dv_ready;
  static thread_local std::vector<size_t> n_free_total_dv, n_free_univ_dv;
  static thread_local std::vector<uint64_t> max_free_dv, max_free_univ_dv, max_pub_univ_dv;
  static thread_local std::vector<uint8_t> has_pub_univ_dv;
  static thread_local std::vector<size_t> n_free_cls_dv;
  static thread_local std::vector<uint64_t> max_free_cls_dv;
  static thread_local std::vector<uint8_t> has_pub_cls_dv, cls_has_free_dv, cls_can_evict_dv;
  dv_ready.assign(R_lim, 0u);
  n_free_total_dv.assign(R_lim, 0u);
  n_free_univ_dv.assign(R_lim, 0u);
  max_free_dv.assign(R_lim, 0ull);
  max_free_univ_dv.assign(R_lim, 0ull);
  max_pub_univ_dv.assign(R_lim, 0ull);
  has_pub_univ_dv.assign(R_lim, 0u);
  n_free_cls_dv.assign(R_lim * nc, 0u);
  max_free_cls_dv.assign(R_lim * nc, 0ull);
  has_pub_cls_dv.assign(R_lim * nc, 0u);
  cls_has_free_dv.assign(R_lim * nc, 0u);
  cls_can_evict_dv.assign(R_lim * nc, 0u);

  // 1. Retire landed loan copies across all cards first so peer residency is consistent.
  for (size_t dv = 0; dv < R_lim; ++dv) {
    if (dv >= I.loan_slots.size() || I.loan_slots[dv].empty() || !streams[dv] || !I.mv[dv])
      continue;
    dv_ready[dv] = 1u;
    AFF_HIP_CHECK(aff_set_device(devs_[dv]));
    hipStream_t cst = (hipStream_t)streams[dv];
    PlcPatch patch_dv;
    auto flush_dv = [&] {
      if (!patch_dv.n) return;
      if (dv < plc_.size() && plc_[dv]) {
        if (!plc_publish_hip(plc_[dv], patch_dv, cst)) std::abort();
      }
      patch_dv.n = 0;
    };
    for (auto& ls : I.loan_slots[dv]) {
      if (ls.copying) {
        if (ls.ev_copy && hipEventQuery(ls.ev_copy) == hipSuccess) {
          ls.copying = false;
          if (ls.owner < n_total && !is_resident_on_card(dv, ls.owner)) {
            loan_addr_[dv * n_total + ls.owner] = (uint64_t)(uintptr_t)ls.ptr;
            ls.published = true;
            if (patch_dv.n == kPlcPatchMax) flush_dv();
            publish_base_card(dv, ls.owner, &patch_dv);
            ++estats_.loan_promotes;
          } else {
            ls.owner = UINT32_MAX;
          }
        }
      }
      const uint64_t lbytes = ls.bytes ? ls.bytes : max_slot_stride_;
      if (!ls.copying && !ls.published && !ls.pending_use_record) {
        ++n_free_total_dv[dv];
        if (lbytes > max_free_dv[dv]) max_free_dv[dv] = lbytes;
        if (ls.cls < nc) {
          ++n_free_cls_dv[dv * nc + ls.cls];
          if (lbytes > max_free_cls_dv[dv * nc + ls.cls]) max_free_cls_dv[dv * nc + ls.cls] = lbytes;
        } else {
          ++n_free_univ_dv[dv];
          if (lbytes > max_free_univ_dv[dv]) max_free_univ_dv[dv] = lbytes;
        }
      } else if (ls.published && ls.owner < n_total) {
        if (ls.cls < nc) {
          has_pub_cls_dv[dv * nc + ls.cls] = 1u;
        } else {
          has_pub_univ_dv[dv] = 1u;
          if (lbytes > max_pub_univ_dv[dv]) max_pub_univ_dv[dv] = lbytes;
        }
      }
    }
    flush_dv();
  }

  // 2. Admit hot pooled experts into free loan slots (cold burst when free slots exist) or run
  // steady-state per-class eviction once all slots of a class are full, while never starving
  // primary slab promotions when shadow free_slab drops below half.
  bool primary_copying = false;
  for (const Impl::Move& M : I.moves) {
    if (M.state == Impl::Move::State::Copying) { primary_copying = true; break; }
  }
  size_t free_slab_total = 0;
  for (const auto& fs : I.free_slab_cls) free_slab_total += fs.size();
  const size_t min_free_slab = std::max<size_t>(2u, shadow_slots_ / 2u);
  if (free_slab_total < min_free_slab || !heat_.ready()) {
    return;
  }

  const bool yield_primary = sp_loan_yield_primary_enabled();
  const bool cold_burst = sp_loan_cold_burst_enabled();
  const bool per_class_cand = sp_loan_per_class_cand_enabled();
  const bool pair_symmetric = sp_loan_pair_symmetric_enabled() && (R_lim > 1u);
  const uint32_t admit_stride = cold_burst ? sp_loan_cold_stride() : sp_loan_refill_stride();
  const bool admit_stride_ok = (admit_stride <= 1u || (tick % admit_stride) == 0u);
  const uint32_t evict_stride = sp_loan_evict_stride();
  const bool evict_tick = !(primary_copying && yield_primary) && ((tick % evict_stride) == 0u);
  const uint64_t pass_ticks = std::max<uint64_t>(1ull, n_layer_);
  const uint64_t cold_max_bytes = (uint64_t)sp_loan_cold_max_mib_per_pass() << 20;

  bool any_dv_work = false;
  static thread_local std::vector<uint8_t> dv_do_admit, dv_do_evict;
  dv_do_admit.assign(R_lim, 0u);
  dv_do_evict.assign(R_lim, 0u);
  for (size_t dv = 0; dv < R_lim; ++dv) {
    if (!dv_ready[dv]) continue;
    if (cold_burst && (I.loan_cold_win_start[dv] == 0u ||
                       (tick - I.loan_cold_win_start[dv]) >= pass_ticks)) {
      I.loan_cold_win_start[dv] = tick;
      I.loan_cold_win_bytes[dv] = 0ull;
    }
    bool any_cls_free = false, any_cls_evict = false;
    uint64_t min_free_ss = UINT64_MAX;
    for (uint32_t c = 0; c < nc; ++c) {
      const uint64_t css = (c < cls_stride_.size()) ? cls_stride_[c] : max_slot_stride_;
      if (per_class_cand) {
        const bool cfree = (n_free_cls_dv[dv * nc + c] > 0u &&
                            max_free_cls_dv[dv * nc + c] >= css) ||
                           (n_free_univ_dv[dv] > 0u && max_free_univ_dv[dv] >= css);
        const bool cev = !cfree && (has_pub_cls_dv[dv * nc + c] ||
                                    (has_pub_univ_dv[dv] && max_pub_univ_dv[dv] >= css));
        cls_has_free_dv[dv * nc + c] = cfree ? 1u : 0u;
        cls_can_evict_dv[dv * nc + c] = cev ? 1u : 0u;
        if (cfree) {
          any_cls_free = true;
          if (css < min_free_ss) min_free_ss = css;
        }
        any_cls_evict |= cev;
      } else {
        const bool cfree = (n_free_total_dv[dv] > 0u && max_free_dv[dv] >= css);
        cls_has_free_dv[dv * nc + c] = cfree ? 1u : 0u;
        if (cfree) {
          any_cls_free = true;
          if (css < min_free_ss) min_free_ss = css;
        }
      }
    }
    if (!per_class_cand) {
      any_cls_evict = (max_free_dv[dv] < max_slot_stride_);
      for (uint32_t c = 0; c < nc; ++c) cls_can_evict_dv[dv * nc + c] = any_cls_evict ? 1u : 0u;
    }
    bool can_admit = any_cls_free && admit_stride_ok &&
                     (cold_burst || !(primary_copying && yield_primary));
    if (can_admit && cold_burst && cold_max_bytes > 0ull &&
        min_free_ss != UINT64_MAX && I.loan_cold_win_bytes[dv] + min_free_ss > cold_max_bytes) {
      can_admit = false;
    }
    const bool can_evict = evict_tick && any_cls_evict;
    dv_do_admit[dv] = can_admit ? 1u : 0u;
    dv_do_evict[dv] = can_evict ? 1u : 0u;
    any_dv_work |= (can_admit || can_evict);
  }
  if (!any_dv_work) {
    return;
  }

  static thread_local std::vector<uint8_t> pre_copying, copying_cur;
  static thread_local std::vector<uint32_t> copying_dirty;
  if (pre_copying.size() != R_lim * n_total) {
    pre_copying.assign(R_lim * n_total, 0u);
    copying_cur.assign(R_lim * n_total, 0u);
    copying_dirty.clear();
  } else {
    for (uint32_t k : copying_dirty) {
      pre_copying[k] = 0u;
      copying_cur[k] = 0u;
    }
    copying_dirty.clear();
  }
  for (size_t d = 0; d < R_lim && d < I.loan_slots.size(); ++d) {
    for (const auto& ls : I.loan_slots[d]) {
      if (ls.copying && ls.owner < n_total) {
        const uint32_t k = (uint32_t)(d * n_total + ls.owner);
        pre_copying[k] = 1u;
        copying_cur[k] = 1u;
        copying_dirty.push_back(k);
      }
    }
  }

  const size_t bonus_limit = bonus_off_.size();
  const uint32_t num_buckets = per_class_cand ? nc : 1u;
  const size_t bucket_cap = per_class_cand ? 128u : 256u;
  const uint64_t kCandRefreshTicks = per_class_cand ? 64u : 256u;
  const uint64_t kCandFallbackMinTicks = per_class_cand ? 16u : 64u;
  const size_t kMaxAdmitCold = (size_t)sp_loan_cold_burst_admit();
  const size_t burst_legacy = (size_t)sp_loan_burst_admit();
  const size_t kMaxAdmitPerTick = cold_burst
      ? kMaxAdmitCold
      : (primary_copying ? std::min<size_t>(burst_legacy, 2u) : burst_legacy);

  auto has_vram_pre_unlocked = [&](size_t d, uint32_t idx) -> bool {
    const size_t bpos = d * n_total + idx;
    if (is_resident_on_card(d, idx) || loan_addr_[bpos] != 0ull) return true;
    if (bonus_ep_full_mode_ && idx < bonus_ep_owner_.size() && bonus_ep_owner_[idx] >= 0) return true;
    if (bpos < bonus_limit && bonus_off_[bpos] != UINT64_MAX) return true;
    return pre_copying[bpos] != 0u || copying_cur[bpos] != 0u;
  };
  auto classify_cand_unlocked = [&](size_t card, uint32_t idx, bool* out_peer) -> bool {
    if (idx >= n_total) return false;
    if (bonus_ep_full_mode_ && idx < bonus_ep_owner_.size() && bonus_ep_owner_[idx] >= 0)
      return false;
    const size_t bpos = card * n_total + idx;
    if (is_resident_on_card(card, idx) || loan_addr_[bpos] != 0ull ||
        (bpos < bonus_limit && bonus_off_[bpos] != UINT64_MAX) || copying_cur[bpos])
      return false;
    bool peer = false;
    if (pair_symmetric) {
      for (size_t od = 0; od < R_lim; ++od) {
        if (od != card && has_vram_pre_unlocked(od, idx)) {
          peer = true;
          break;
        }
      }
    }
    *out_peer = peer;
    return true;
  };

  struct Cand { uint32_t idx; float h; };
  auto cand_cmp = [](const Cand& a, const Cand& b) {
    if (a.h != b.h) return a.h > b.h;
    return a.idx < b.idx;
  };
  auto refresh_cache = [&](bool all_devs, size_t single_dv) {
    const size_t d_beg = all_devs ? 0u : single_dv;
    const size_t d_end = all_devs ? R_lim : (single_dv + 1u);
    static thread_local std::vector<std::vector<Cand>> b_t1, b_t2;
    b_t1.resize(R_lim * num_buckets);
    b_t2.resize(R_lim * num_buckets);
    for (size_t d = d_beg; d < d_end; ++d) {
      for (uint32_t b = 0; b < num_buckets; ++b) {
        b_t1[d * num_buckets + b].clear();
        b_t2[d * num_buckets + b].clear();
      }
    }
    {
      std::lock_guard<std::mutex> bonus_lk(I.bonus_mu);
      for (uint32_t idx = 0; idx < n_total; ++idx) {
        const float h = heat_.heat(idx);
        if (h <= 0.0f) continue;
        const uint32_t b = per_class_cand ? layer_class(idx / n_expert_) : 0u;
        if (b >= num_buckets) continue;
        uint32_t has_mask = 0u;
        if (pair_symmetric) {
          for (size_t od = 0; od < R_lim; ++od) {
            if (has_vram_pre_unlocked(od, idx)) has_mask |= (1u << od);
          }
          if (has_mask == ((1u << R_lim) - 1u)) continue;
        }
        for (size_t d = d_beg; d < d_end; ++d) {
          const size_t bpos = d * n_total + idx;
          if (has_vram_pre_unlocked(d, idx) || copying_cur[bpos]) continue;
          const bool peer = pair_symmetric && ((has_mask & ~(1u << d)) != 0u);
          if (peer) b_t1[d * num_buckets + b].push_back({idx, h});
          else b_t2[d * num_buckets + b].push_back({idx, h});
        }
      }
    }
    for (size_t d = d_beg; d < d_end; ++d) {
      I.loan_cand_cls_t1[d].resize(num_buckets);
      I.loan_cand_cls_t2[d].resize(num_buckets);
      for (uint32_t b = 0; b < num_buckets; ++b) {
        auto& v1 = b_t1[d * num_buckets + b];
        const size_t k1 = std::min(bucket_cap, v1.size());
        if (k1 > 0u) std::partial_sort(v1.begin(), v1.begin() + k1, v1.end(), cand_cmp);
        I.loan_cand_cls_t1[d][b].clear();
        for (size_t ci = 0; ci < k1; ++ci) I.loan_cand_cls_t1[d][b].push_back(v1[ci].idx);

        auto& v2 = b_t2[d * num_buckets + b];
        const size_t k2 = std::min(bucket_cap, v2.size());
        if (k2 > 0u) std::partial_sort(v2.begin(), v2.begin() + k2, v2.end(), cand_cmp);
        I.loan_cand_cls_t2[d][b].clear();
        for (size_t ci = 0; ci < k2; ++ci) I.loan_cand_cls_t2[d][b].push_back(v2[ci].idx);
      }
      I.loan_cand_tick[d] = tick;
    }
  };

  bool refreshed_this_tick = false;
  for (size_t dv = 0; dv < R_lim; ++dv) {
    if (!dv_do_admit[dv] && !dv_do_evict[dv]) continue;
    AFF_HIP_CHECK(aff_set_device(devs_[dv]));
    hipStream_t cst = (hipStream_t)streams[dv];
    hipStream_t mst = I.mv[dv];
    size_t issued = 0u;

    const bool never_scanned = (I.loan_cand_tick[dv] == 0u) ||
                               (I.loan_cand_cls_t2[dv].size() != num_buckets);
    const bool due_refresh = never_scanned || ((tick - I.loan_cand_tick[dv]) >= kCandRefreshTicks);
    bool caches_empty = true;
    for (uint32_t b = 0; b < num_buckets && caches_empty; ++b) {
      if ((b < I.loan_cand_cls_t1[dv].size() && !I.loan_cand_cls_t1[dv][b].empty()) ||
          (b < I.loan_cand_cls_t2[dv].size() && !I.loan_cand_cls_t2[dv][b].empty())) {
        caches_empty = false;
      }
    }
    const bool need_refresh =
        due_refresh && (never_scanned || !refreshed_this_tick || caches_empty || pair_symmetric);
    if (need_refresh) {
      refresh_cache(pair_symmetric, dv);
      refreshed_this_tick = true;
    }

    if (dv_do_admit[dv]) {
      static thread_local std::vector<Cand> top_t1, top_t2;
      static thread_local std::vector<size_t> rem_free_cls;
      rem_free_cls.resize(nc);
      for (uint32_t c = 0; c < nc; ++c) rem_free_cls[c] = n_free_cls_dv[dv * nc + c];
      size_t rem_free_univ = n_free_univ_dv[dv];

      auto gather_from_cache = [&] {
        top_t1.clear();
        top_t2.clear();
        std::lock_guard<std::mutex> bonus_lk(I.bonus_mu);
        for (uint32_t b = 0; b < num_buckets; ++b) {
          if (per_class_cand && !cls_has_free_dv[dv * nc + b]) continue;
          const std::vector<uint32_t>* vecs[2] = {
              b < I.loan_cand_cls_t1[dv].size() ? &I.loan_cand_cls_t1[dv][b] : nullptr,
              b < I.loan_cand_cls_t2[dv].size() ? &I.loan_cand_cls_t2[dv][b] : nullptr,
          };
          for (const std::vector<uint32_t>* vec : vecs) {
            if (!vec) continue;
            for (uint32_t idx : *vec) {
              bool peer = false;
              if (!classify_cand_unlocked(dv, idx, &peer)) continue;
              const float h = heat_.heat(idx);
              if (h <= 0.0f) continue;
              if (peer) top_t1.push_back({idx, h});
              else top_t2.push_back({idx, h});
            }
          }
        }
      };
      auto admit_list = [&](const std::vector<Cand>& list) {
        for (size_t ci = 0; ci < list.size() && issued < kMaxAdmitPerTick; ++ci) {
          const uint32_t idx = list[ci].idx;
          const uint32_t l = idx / n_expert_, e = idx % n_expert_;
          const uint32_t c = layer_class(l);
          const uint64_t cand_ss = slot_stride(l);
          bool fits_exact = false, fits_univ = false;
          if (per_class_cand) {
            if (c >= nc) continue;
            fits_exact = (rem_free_cls[c] > 0u && max_free_cls_dv[dv * nc + c] >= cand_ss);
            fits_univ = (rem_free_univ > 0u && max_free_univ_dv[dv] >= cand_ss);
            if (!fits_exact && !fits_univ) continue;
          } else {
            if (cand_ss > max_free_dv[dv]) continue;
          }
          if (cold_burst && cold_max_bytes > 0ull &&
              I.loan_cold_win_bytes[dv] + cand_ss > cold_max_bytes) {
            continue;
          }
          if (loan_admit_slot(dv, l, e, mst)) {
            ++issued;
            if (cold_burst) I.loan_cold_win_bytes[dv] += cand_ss;
            if (per_class_cand) {
              if (fits_exact) --rem_free_cls[c];
              else --rem_free_univ;
            }
            const uint32_t ck = (uint32_t)(dv * n_total + idx);
            if (!copying_cur[ck]) {
              copying_cur[ck] = 1u;
              copying_dirty.push_back(ck);
            }
          }
        }
      };
      auto admit_pass = [&] {
        std::sort(top_t1.begin(), top_t1.end(), cand_cmp);
        std::sort(top_t2.begin(), top_t2.end(), cand_cmp);
        admit_list(top_t1);
        if (issued < kMaxAdmitPerTick) admit_list(top_t2);
      };
      gather_from_cache();
      admit_pass();
      if (issued == 0u && !need_refresh && (!refreshed_this_tick || pair_symmetric) &&
          (tick - I.loan_cand_tick[dv]) >= kCandFallbackMinTicks) {
        refresh_cache(pair_symmetric, dv);
        refreshed_this_tick = true;
        gather_from_cache();
        admit_pass();
      }
    }

    if (dv_do_evict[dv]) {
      const float loan_hyst =
          (sp_loan_evict_hysteresis() > 0.0f) ? sp_loan_evict_hysteresis() : ecfg_.heat.hysteresis;
      const float loan_mg =
          (sp_loan_evict_min_gain() >= 0.0f) ? sp_loan_evict_min_gain() : ecfg_.heat.min_gain;
      const uint32_t loan_evict_batch = sp_loan_evict_batch();
      static thread_local std::vector<Impl::LoanSlot*> cold_exact, cold_compat;
      static thread_local std::vector<float> cold_exact_h, cold_compat_h;
      static thread_local std::vector<uint8_t> cold_exact_paired;
      for (uint32_t eb = 0u; eb < loan_evict_batch; ++eb) {
        cold_exact.assign(nc, nullptr);
        cold_compat.assign(nc, nullptr);
        cold_exact_h.assign(nc, 1e30f);
        cold_compat_h.assign(nc, 1e30f);
        cold_exact_paired.assign(nc, 1u);
        {
          std::lock_guard<std::mutex> bonus_lk(I.bonus_mu);
          for (auto& ls : I.loan_slots[dv]) {
            if (!ls.published || ls.owner >= n_total) continue;
            const float h = heat_.heat(ls.owner);
            const uint64_t lbytes = ls.bytes ? ls.bytes : max_slot_stride_;
            uint8_t paired = 0u;
            if (pair_symmetric) {
              paired = 1u;
              for (size_t od = 0; od < R_lim; ++od) {
                if (od != dv && !has_vram_pre_unlocked(od, ls.owner)) {
                  paired = 0u;
                  break;
                }
              }
            }
            for (uint32_t c = 0; c < nc; ++c) {
              if (per_class_cand && !cls_can_evict_dv[dv * nc + c]) continue;
              if (c >= cls_stride_.size() || lbytes < cls_stride_[c]) continue;
              const bool exact_match = (ls.cls == c) || (per_class_cand && ls.cls >= nc);
              if (exact_match) {
                const bool better_exact =
                    !cold_exact[c] || h < cold_exact_h[c] ||
                    (h == cold_exact_h[c] && paired < cold_exact_paired[c]) ||
                    (h == cold_exact_h[c] && paired == cold_exact_paired[c] &&
                     ls.owner < cold_exact[c]->owner);
                if (better_exact) {
                  cold_exact[c] = &ls;
                  cold_exact_h[c] = h;
                  cold_exact_paired[c] = paired;
                }
              }
              if (!per_class_cand) {
                const uint64_t cur_b =
                    cold_compat[c] ? (cold_compat[c]->bytes ? cold_compat[c]->bytes : max_slot_stride_)
                                   : UINT64_MAX;
                const bool better =
                    !cold_compat[c] || h < cold_compat_h[c] ||
                    (h == cold_compat_h[c] &&
                     ((ls.cls == c) > (cold_compat[c]->cls == c) ||
                      ((ls.cls == c) == (cold_compat[c]->cls == c) && lbytes < cur_b)));
                if (better) {
                  cold_compat[c] = &ls;
                  cold_compat_h[c] = h;
                }
              }
            }
          }
        }
        uint32_t hot_idx = UINT32_MAX;
        Impl::LoanSlot* cold_slot = nullptr;
        float hot_h = 0.0f;
        bool hot_peer = false;
        auto scan_evict = [&] {
          std::lock_guard<std::mutex> bonus_lk(I.bonus_mu);
          for (uint32_t b = 0; b < num_buckets; ++b) {
            if (per_class_cand && (!cls_can_evict_dv[dv * nc + b] || !cold_exact[b])) continue;
            const std::vector<uint32_t>* vecs[2] = {
                b < I.loan_cand_cls_t1[dv].size() ? &I.loan_cand_cls_t1[dv][b] : nullptr,
                b < I.loan_cand_cls_t2[dv].size() ? &I.loan_cand_cls_t2[dv][b] : nullptr,
            };
            for (const std::vector<uint32_t>* vec : vecs) {
              if (!vec) continue;
              for (uint32_t idx : *vec) {
                bool peer = false;
                if (!classify_cand_unlocked(dv, idx, &peer)) continue;
                const uint32_t l = idx / n_expert_;
                if (!per_class_cand && slot_stride(l) <= max_free_dv[dv]) continue;
                const uint32_t c = layer_class(l);
                if (c >= nc || (per_class_cand && !cls_can_evict_dv[dv * nc + c])) continue;
                const float h = heat_.heat(idx);
                if (h <= 0.0f) continue;
                Impl::LoanSlot* victim = nullptr;
                if (cold_exact[c] &&
                    h > cold_exact_h[c] * loan_hyst + loan_mg) {
                  victim = cold_exact[c];
                } else if (!per_class_cand && cold_compat[c] &&
                           h > cold_compat_h[c] * loan_hyst + loan_mg) {
                  victim = cold_compat[c];
                }
                if (victim) {
                  const bool better =
                      (hot_idx == UINT32_MAX) ||
                      (peer != hot_peer ? peer > hot_peer
                                        : (h != hot_h ? h > hot_h : idx < hot_idx));
                  if (better) {
                    hot_h = h;
                    hot_idx = idx;
                    hot_peer = peer;
                    cold_slot = victim;
                  }
                }
              }
            }
          }
        };
        scan_evict();
        if (hot_idx == UINT32_MAX && !need_refresh && (!refreshed_this_tick || pair_symmetric) &&
            (tick - I.loan_cand_tick[dv]) >= kCandFallbackMinTicks) {
          refresh_cache(pair_symmetric, dv);
          refreshed_this_tick = true;
          scan_evict();
        }
        if (!(hot_idx != UINT32_MAX && cold_slot)) {
          break;
        }
        const uint32_t old_idx = cold_slot->owner;
        loan_addr_[dv * n_total + old_idx] = 0ull;
        cold_slot->published = false;
        cold_slot->owner = UINT32_MAX;
        PlcPatch ep_dv;
        publish_base_card(dv, old_idx, &ep_dv);
        if (ep_dv.n && dv < plc_.size() && plc_[dv]) {
          if (!plc_publish_hip(plc_[dv], ep_dv, cst)) std::abort();
        }
        if (cold_slot->ev_use) {
          AFF_HIP_CHECK(hipEventRecord(cold_slot->ev_use, cst));
          cold_slot->use_pending = true;
        }
        ++estats_.loan_evicts;
        if (loan_admit_slot(dv, hot_idx / n_expert_, hot_idx % n_expert_, mst)) {
          const uint32_t ck = (uint32_t)(dv * n_total + hot_idx);
          if (!copying_cur[ck]) {
            copying_cur[ck] = 1u;
            copying_dirty.push_back(ck);
          }
        }
      }
    }
    (void)issued;
  }
}

void StaticPlacement::reclaim_vram_loan() {
  loan_eligible_ = false;
  pause_dec_prestage_feeder(true);
  if (!impl_) return;
  Impl& I = *impl_;
  const size_t R = devs_.size();
  if (I.loan_need_barrier.size() != R) I.loan_need_barrier.assign(R, 1u);
  else std::fill(I.loan_need_barrier.begin(), I.loan_need_barrier.end(), 1u);
  for (size_t dv = 0; dv < R && dv < kMaxGpuDevices; ++dv) {
    I.loan_cand_tick[dv] = 0u;
    I.loan_cold_win_start[dv] = 0u;
    I.loan_cold_win_bytes[dv] = 0ull;
  }
  if (!loan_any_active_) return;
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  HipDeviceGuard dev_guard;
  bool need_mv_sync[8] = {};
  bool need_cst_sync[8] = {};
  for (size_t dv = 0; dv < R; ++dv) {
    if (dv >= I.loan_slots.size() || I.loan_slots[dv].empty()) continue;
    const bool has_mv = (dv < I.mv.size() && I.mv[dv] != nullptr);
    bool any_pub = false, any_state = false;
    for (const auto& ls : I.loan_slots[dv]) {
      any_pub |= ls.published;
      any_state |=
          (ls.published || ls.copying || ls.use_pending || ls.pending_use_record ||
           ls.owner != UINT32_MAX);
    }
    if (!has_mv && !any_state) continue;
    AFF_HIP_CHECK(aff_set_device_force(devs_[dv]));
    hipStream_t cst = (dv < I.compute_streams.size()) ? I.compute_streams[dv] : nullptr;
    PlcPatch patch_dv;
    auto flush_dv = [&] {
      if (!patch_dv.n) return;
      if (dv < plc_.size() && plc_[dv]) {
        if (cst) {
          if (!plc_publish_hip(plc_[dv], patch_dv, cst)) std::abort();
        } else {
          for (uint32_t j = 0; j < patch_dv.n; ++j)
            plc_[dv][patch_dv.idx[j]] = patch_dv.val[j];
        }
      }
      patch_dv.n = 0;
    };
    for (auto& ls : I.loan_slots[dv]) {
      if (ls.published && ls.owner < n_total) {
        if (dv * n_total + ls.owner < loan_addr_.size())
          loan_addr_[dv * n_total + ls.owner] = 0ull;
        if (patch_dv.n == kPlcPatchMax) flush_dv();
        publish_base_card(dv, ls.owner, &patch_dv);
      }
      ls.owner = UINT32_MAX;
      ls.copying = false;
      ls.published = false;
      ls.use_pending = false;
      ls.pending_use_record = false;
    }
    if (any_pub) flush_dv();
    need_mv_sync[dv] = has_mv;
    need_cst_sync[dv] = (any_state && cst != nullptr);
  }
  for (size_t dv = 0; dv < R; ++dv) {
    if (!need_mv_sync[dv] && !need_cst_sync[dv]) continue;
    AFF_HIP_CHECK(aff_set_device_force(devs_[dv]));
    if (need_mv_sync[dv]) AFF_HIP_CHECK(hipStreamSynchronize(I.mv[dv]));
    if (need_cst_sync[dv]) {
      hipStream_t cst = I.compute_streams[dv];
      AFF_HIP_CHECK(hipStreamSynchronize(cst));
    }
  }
  loan_any_active_ = false;
  ++estats_.loan_reclaims;
}

void StaticPlacement::reclaim_vram_loan_used(size_t n_ranks, const LoanRange* const* used_per_rank,
                                             const size_t* counts_per_rank) {
  loan_eligible_ = false;
  pause_dec_prestage_feeder(true);
  if (!impl_) return;
  Impl& I = *impl_;
  const size_t R = devs_.size();
  if (I.loan_need_barrier.size() != R) I.loan_need_barrier.assign(R, 1u);
  else std::fill(I.loan_need_barrier.begin(), I.loan_need_barrier.end(), 1u);
  if (!loan_any_active_) return;
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  const uint64_t fallback_ss = (max_slot_stride_ + 255ull) & ~255ull;
  if (!fallback_ss) {
    reclaim_vram_loan();
    return;
  }
  HipDeviceGuard dev_guard;
  bool need_mv_sync[8] = {};
  bool need_cst_sync[8] = {};
  bool any_reclaimed_all = false;
  for (size_t dv = 0; dv < R; ++dv) {
    if (dv >= I.loan_slots.size() || I.loan_slots[dv].empty()) continue;
    const LoanRange* used = (dv < n_ranks && used_per_rank) ? used_per_rank[dv] : nullptr;
    const size_t cnt = (dv < n_ranks && counts_per_rank && used) ? counts_per_rank[dv] : 0u;
    if (!cnt) continue;
    auto overlaps_used = [&](const Impl::LoanSlot& ls) -> bool {
      if (!ls.ptr) return false;
      const uint64_t lbytes = ls.bytes ? ls.bytes : fallback_ss;
      const uintptr_t la = reinterpret_cast<uintptr_t>(ls.ptr);
      const uintptr_t lb = la + lbytes;
      for (size_t ui = 0; ui < cnt; ++ui) {
        if (!used[ui].ptr || !used[ui].bytes) continue;
        const uintptr_t ua = reinterpret_cast<uintptr_t>(used[ui].ptr);
        const uintptr_t ub = ua + used[ui].bytes;
        if (la < ub && lb > ua) return true;
      }
      return false;
    };
    const bool has_mv = (dv < I.mv.size() && I.mv[dv] != nullptr);
    hipStream_t cst = (dv < I.compute_streams.size()) ? I.compute_streams[dv] : nullptr;
    PlcPatch patch_dv;
    bool dev_selected = false;
    auto ensure_dev = [&] {
      if (!dev_selected) {
        AFF_HIP_CHECK(aff_set_device_force(devs_[dv]));
        dev_selected = true;
      }
    };
    auto flush_dv = [&] {
      if (!patch_dv.n) return;
      ensure_dev();
      if (dv < plc_.size() && plc_[dv]) {
        if (cst) {
          if (!plc_publish_hip(plc_[dv], patch_dv, cst)) std::abort();
        } else {
          for (uint32_t j = 0; j < patch_dv.n; ++j)
            plc_[dv][patch_dv.idx[j]] = patch_dv.val[j];
        }
      }
      patch_dv.n = 0;
    };
    bool any_pub = false, any_state = false, any_copy = false;
    for (auto& ls : I.loan_slots[dv]) {
      if (!overlaps_used(ls)) continue;
      const bool had_state =
          (ls.published || ls.copying || ls.use_pending || ls.pending_use_record ||
           ls.owner != UINT32_MAX);
      if (!had_state) continue;
      any_state = true;
      any_reclaimed_all = true;
      if (dv < kMaxGpuDevices) I.loan_cand_tick[dv] = 0u;
      if (ls.copying) any_copy = true;
      if (ls.published && ls.owner < n_total) {
        if (dv * n_total + ls.owner < loan_addr_.size())
          loan_addr_[dv * n_total + ls.owner] = 0ull;
        if (patch_dv.n == kPlcPatchMax) flush_dv();
        publish_base_card(dv, ls.owner, &patch_dv);
        any_pub = true;
      }
      ls.owner = UINT32_MAX;
      ls.copying = false;
      ls.published = false;
      ls.use_pending = false;
      ls.pending_use_record = false;
    }
    if (any_pub) flush_dv();
    need_mv_sync[dv] = (any_copy && has_mv);
    need_cst_sync[dv] = (any_state && cst != nullptr);
  }
  for (size_t dv = 0; dv < R; ++dv) {
    if (!need_mv_sync[dv] && !need_cst_sync[dv]) continue;
    AFF_HIP_CHECK(aff_set_device_force(devs_[dv]));
    if (need_mv_sync[dv]) AFF_HIP_CHECK(hipStreamSynchronize(I.mv[dv]));
    if (need_cst_sync[dv]) AFF_HIP_CHECK(hipStreamSynchronize(I.compute_streams[dv]));
  }
  bool still_active = false;
  for (size_t dv = 0; dv < R && dv < I.loan_slots.size(); ++dv) {
    for (const auto& ls : I.loan_slots[dv]) {
      if (ls.published || ls.copying) {
        still_active = true;
        break;
      }
    }
    if (still_active) break;
  }
  loan_any_active_ = still_active;
  if (any_reclaimed_all) ++estats_.loan_reclaims;
}

void StaticPlacement::mark_vram_loan_eligible(bool on) {
  if (!sp_vram_loan_enabled() || !pool_full_) {
    pause_dec_prestage_feeder(true);
    if (loan_any_active_) reclaim_vram_loan();
    loan_eligible_ = false;
    return;
  }
  if (!on) {
    reclaim_vram_loan();
    return;
  }
  loan_eligible_ = true;
  pause_dec_prestage_feeder(false);
}

void StaticPlacement::set_vram_elastic(bool on, size_t seg_mib) {
  vram_elastic_configured_ = true;
  vram_elastic_ = on;
  const size_t clamped = std::max<size_t>(64u, seg_mib ? seg_mib : 512u);
  vram_segment_bytes_ = clamped << 20;
}

bool StaticPlacement::is_resident_on_card(size_t dv, uint32_t idx) const {
  if (!impl_ || idx >= device_of_.size() || dv >= devs_.size()) return false;
  if (device_of_[idx] < 0) return false;
  if (tp_parts_ <= 1) return device_of_[idx] == (int)dv;
  if (!vram_elastic_ || dv >= cls_slot_owner_.size() || dv >= cls_active_slots_.size()) return true;
  const uint32_t c = layer_class(idx / n_expert_);
  if (c >= cls_slot_owner_[dv].size() || c >= cls_active_slots_[dv].size() || c >= cls_base_[dv].size())
    return false;
  const uint64_t ss = cls_stride_[c];
  if (!ss || offset_of_[idx] < cls_base_[dv][c]) return false;
  const uint64_t slot = (offset_of_[idx] - cls_base_[dv][c]) / ss;
  return slot < cls_active_slots_[dv][c] && slot < cls_slot_owner_[dv][c].size() &&
         cls_slot_owner_[dv][c][slot] == idx;
}

bool StaticPlacement::is_decode_vram_resident_all_cards(uint32_t idx) const {
  if (idx >= device_of_.size()) return false;
  if (device_of_[idx] >= 0) return true;
  if (bonus_ep_full_mode_ && idx < bonus_ep_owner_.size() && bonus_ep_owner_[idx] >= 0) return true;
  if (!sp_mover_skip_loaned_enabled()) return false;
  const size_t R = devs_.size();
  if (!R) return false;
  const size_t n_total = (size_t)n_layer_ * n_expert_;
  if (idx >= n_total) return false;
  const bool check_bonus =
      impl_ && !impl_->bonus_slab.empty() && bonus_off_.size() >= R * n_total;
  std::unique_lock<std::mutex> lk;
  if (check_bonus) lk = std::unique_lock<std::mutex>(impl_->bonus_mu);
  for (size_t dv = 0; dv < R; ++dv) {
    if (is_resident_on_card(dv, idx)) continue;
    if (dv * n_total + idx < loan_addr_.size() && loan_addr_[dv * n_total + idx] != 0ull)
      continue;
    if (check_bonus && impl_->bonus_slab[dv] != nullptr &&
        bonus_off_[dv * n_total + idx] != UINT64_MAX)
      continue;
    return false;
  }
  return true;
}

bool StaticPlacement::elastic_quiesce_mover(std::string* err) {
  if (!impl_) return true;
  Impl& I = *impl_;
  const size_t R = devs_.size();

  HipDeviceGuard dev_guard;

  if (pstage_active_) drain_prefill_stager();
  reclaim_vram_loan();

  auto sync_all = [&]() -> bool {
    for (size_t d = 0; d < R; ++d) {
      if (aff_set_device_force(devs_[d]) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        if (err) *err = "hipDeviceSynchronize failed on device " + std::to_string(devs_[d]);
        return false;
      }
    }
    return true;
  };
  if (!sync_all()) return false;
  if (act_ring_) {
    if (engine_on_ && heat_.ready()) (void)act_drain();
    const uint64_t h = __atomic_load_n(&act_ring_->head, __ATOMIC_ACQUIRE);
    if (h > act_tail_) act_tail_ = h;
  }

  if (engine_on_) {
    bool any_busy = false;
    for (const Impl::Move& M : I.moves) {
      if (M.state != Impl::Move::State::Free) { any_busy = true; break; }
    }
    for (const Impl::BonusRetire& br : I.bonus_retires) {
      if (br.active || br.pending_record) { any_busy = true; break; }
    }
    if (any_busy) {
      void* cs[kMaxRanks] = {};
      bool have_cs = (I.compute_streams.size() >= R && R > 0);
      for (size_t d = 0; d < R && have_cs; ++d) {
        cs[d] = (void*)I.compute_streams[d];
        if (!cs[d]) have_cs = false;
      }
      if (have_cs) {
        engine_retire(cs);
        if (!sync_all()) return false;
  if (act_ring_) {
    if (engine_on_ && heat_.ready()) (void)act_drain();
    const uint64_t h = __atomic_load_n(&act_ring_->head, __ATOMIC_ACQUIRE);
    if (h > act_tail_) act_tail_ = h;
  }
        engine_retire(cs);
        if (!sync_all()) return false;
  if (act_ring_) {
    if (engine_on_ && heat_.ready()) (void)act_drain();
    const uint64_t h = __atomic_load_n(&act_ring_->head, __ATOMIC_ACQUIRE);
    if (h > act_tail_) act_tail_ = h;
  }
      } else {
        {
          std::lock_guard<std::mutex> lk(I.bonus_mu);
          for (Impl::BonusRetire& br : I.bonus_retires) {
            if (br.active && br.dv < I.bonus_busy.size() && br.cls < I.bonus_busy[br.dv].size() &&
                br.bslot < I.bonus_busy[br.dv][br.cls].size()) {
              I.bonus_busy[br.dv][br.cls][br.bslot] = 0u;
              if (br.dv < I.free_bonus.size() && br.cls < I.free_bonus[br.dv].size())
                I.free_bonus[br.dv][br.cls].push_back(br.bslot);
            }
            br.active = false;
            br.pending_record = false;
          }
        }
        for (Impl::Move& M : I.moves) {
          if (M.state == Impl::Move::State::Free) continue;
          if (M.state == Impl::Move::State::Quarantine) {
            const uint32_t c = M.cls;
            if (M.promote) {
              if (!pool_full_) I.free_pool.push_back(M.pool_slot);
              std::lock_guard<std::mutex> lk(I.bonus_mu);
              for (size_t dv = 0; dv < R; ++dv) {
                if (M.bonus_src[dv] >= 0) {
                  const uint64_t bs = (uint64_t)M.bonus_src[dv];
                  if (dv < I.bonus_busy.size() && c < I.bonus_busy[dv].size() &&
                      bs < I.bonus_busy[dv][c].size())
                    I.bonus_busy[dv][c][bs] = 0u;
                  if (dv < I.free_bonus.size() && c < I.free_bonus[dv].size())
                    I.free_bonus[dv][c].push_back(bs);
                  M.bonus_src[dv] = -1;
                }
              }
            } else {
              uint64_t min_act_c = UINT64_MAX;
              for (size_t dv = 0; dv < R && dv < cls_active_slots_.size(); ++dv) {
                if (c < cls_active_slots_[dv].size())
                  min_act_c = std::min(min_act_c, cls_active_slots_[dv][c]);
              }
              if (min_act_c != UINT64_MAX && M.slab_slot < min_act_c && c < I.free_slab_cls.size())
                I.free_slab_cls[c].push_back(M.slab_slot);
              std::lock_guard<std::mutex> lk(I.bonus_mu);
              for (size_t dv = 0; dv < R; ++dv) {
                if (M.bonus_dst[dv] >= 0) {
                  const uint64_t bs = (uint64_t)M.bonus_dst[dv];
                  if (dv < I.bonus_busy.size() && c < I.bonus_busy[dv].size() &&
                      bs < I.bonus_busy[dv][c].size())
                    I.bonus_busy[dv][c][bs] = 0u;
                  M.bonus_dst[dv] = -1;
                }
              }
            }
            M.zero_d2h = false;
            for (size_t dv = 0; dv < 8; ++dv) {
              M.bonus_src[dv] = -1;
              M.bonus_dst[dv] = -1;
              M.copy_issued[dv] = false;
            }
            M.state = Impl::Move::State::Free;
          } else {
            if (err) *err = "cannot pause active background mover without compute streams";
            return false;
          }
        }
      }
      for (const Impl::Move& M : I.moves) {
        if (M.state != Impl::Move::State::Free) {
          if (err) *err = "background mover did not quiesce";
          return false;
        }
      }
    }
  }

  if (I.mv.size() < R) I.mv.resize(R, nullptr);
  for (size_t d = 0; d < R; ++d) {
    if (!I.mv[d]) {
      if (aff_set_device_force(devs_[d]) != hipSuccess ||
          hipStreamCreateWithFlags(&I.mv[d], hipStreamNonBlocking) != hipSuccess) {
        if (err) *err = "failed to create transfer stream for elastic resize";
        return false;
      }
    }
  }
  return true;
}

bool StaticPlacement::elastic_publish_cards(const std::vector<std::pair<size_t, uint32_t>>& edits,
                                            std::string* err) {
  if (edits.empty()) return true;
  if (plc_.empty() || !impl_) return true;
  Impl& I = *impl_;
  const size_t R = plc_.size();

  HipDeviceGuard dev_guard;

  std::vector<std::pair<size_t, uint32_t>> uniq = edits;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

  PlcPatch patch[8];
  bool touched[8] = {};
  auto flush_dv = [&](size_t dv) -> bool {
    if (dv >= R || !patch[dv].n) return true;
    if (!plc_[dv]) { patch[dv].n = 0; return true; }
    if (dv < I.compute_streams.size() && I.compute_streams[dv]) {
      if (aff_set_device_force(devs_[dv]) != hipSuccess) {
        if (err) *err = "hipSetDevice failed during placement table publish";
        return false;
      }
      if (!plc_publish_hip(plc_[dv], patch[dv], I.compute_streams[dv])) {
        if (err) *err = "plc_publish_hip failed during elastic resize";
        return false;
      }
      touched[dv] = true;
    } else {
      for (uint32_t j = 0; j < patch[dv].n; ++j)
        plc_[dv][patch[dv].idx[j]] = patch[dv].val[j];
    }
    patch[dv].n = 0;
    return true;
  };

  for (const auto& ed : uniq) {
    const size_t dv = ed.first;
    const uint32_t idx = ed.second;
    if (dv >= R) continue;
    if (dv < I.compute_streams.size() && I.compute_streams[dv]) {
      if (patch[dv].n == kPlcPatchMax && !flush_dv(dv)) return false;
      publish_base_card(dv, idx, &patch[dv]);
    } else {
      publish_base_card(dv, idx, nullptr);
    }
  }
  for (size_t dv = 0; dv < R; ++dv) {
    if (!flush_dv(dv)) return false;
    if (touched[dv]) {
      if (aff_set_device_force(devs_[dv]) != hipSuccess ||
          hipStreamSynchronize(I.compute_streams[dv]) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed after placement table publish";
        return false;
      }
    }
  }
  return true;
}

VramElasticStatus StaticPlacement::build_vram_elastic_status_locked(int64_t reserve_mib, int device,
                                                                    const std::string& note) const {
  VramElasticStatus st;
  st.enabled = enabled_ && vram_elastic_ && pool_full_;
  st.reserve_mib = (reserve_mib >= 0) ? reserve_mib : last_reserve_mib_;
  st.device = device;
  st.note = note;
  if (!enabled_ || !impl_) return st;

  const size_t R = devs_.size();
  HipDeviceGuard dev_guard;

  uint64_t cache_bytes = 0, cache_full_bytes = 0;
  uint64_t min_usable = UINT64_MAX, sum_usable = 0;
  uint64_t min_full = UINT64_MAX, sum_full = 0;
  uint64_t min_free_mib = UINT64_MAX;
  st.per_device.reserve(R);
  for (size_t d = 0; d < R; ++d) {
    (void)aff_set_device_force(devs_[d]);
    uint64_t freeb = 0, totalb = 0;
    if (!hip_free_vram_checked(devs_[d], &freeb, &totalb)) {
      size_t fb = 0, tb = 0;
      if (hipMemGetInfo(&fb, &tb) == hipSuccess) { freeb = fb; totalb = tb; }
    }
    const uint64_t mapped_bytes =
        (d < impl_->slab_span.size() && impl_->slab_span[d].reserved() > 0u
             ? impl_->slab_span[d].committed()
             : (d < slab_alloc_bytes_.size() ? slab_alloc_bytes_[d] : 0ull)) +
        (d < impl_->bonus_span.size() ? impl_->bonus_span[d].committed() : 0ull);
    const uint64_t full_b = (d < full_bytes_.size() && full_bytes_[d]) ? full_bytes_[d] : mapped_bytes;
    uint64_t usable_act = 0, usable_full = 0;
    if (d < cls_active_slots_.size() && !cls_active_slots_[d].empty()) {
      for (uint32_t c = 0; c < n_cls_; ++c) {
        const uint64_t act_c = (c < cls_active_slots_[d].size()) ? cls_active_slots_[d][c] : 0ull;
        const uint64_t full_c = (c < cls_full_slots_[d].size()) ? cls_full_slots_[d][c] : 0ull;
        const uint64_t sh_c = (c < cls_shadow_.size()) ? (uint64_t)cls_shadow_[c] : 0ull;
        usable_act += (act_c > sh_c) ? (act_c - sh_c) : (sh_c ? 0ull : act_c);
        usable_full += (full_c > sh_c) ? (full_c - sh_c) : (sh_c ? 0ull : full_c);
      }
    } else {
      const uint64_t act_s = (d < active_slots_.size()) ? active_slots_[d] : 0ull;
      const uint64_t full_s = (d < full_slots_.size()) ? full_slots_[d] : 0ull;
      usable_act = (act_s > shadow_slots_) ? (act_s - shadow_slots_) : (shadow_slots_ ? 0ull : act_s);
      usable_full = (full_s > shadow_slots_) ? (full_s - shadow_slots_) : (shadow_slots_ ? 0ull : full_s);
    }

    VramElasticDeviceStatus ds;
    ds.device = (int)d;
    ds.mapped_mib = mapped_bytes >> 20;
    ds.full_mib = full_b >> 20;
    ds.free_mib = freeb >> 20;
    ds.slots = usable_act;
    ds.slots_full = usable_full;
    st.per_device.push_back(ds);

    cache_bytes += mapped_bytes;
    cache_full_bytes += full_b;
    min_usable = std::min(min_usable, usable_act);
    sum_usable += usable_act;
    min_full = std::min(min_full, usable_full);
    sum_full += usable_full;
    min_free_mib = std::min(min_free_mib, ds.free_mib);
  }
  st.expert_cache_mib = cache_bytes >> 20;
  st.expert_cache_full_mib = cache_full_bytes >> 20;
  st.expert_slots = (R == 0) ? 0ull : (tp_parts_ > 1 ? min_usable : sum_usable);
  st.expert_slots_full = (R == 0) ? 0ull : (tp_parts_ > 1 ? min_full : sum_full);
  st.vram_free_mib = (R == 0) ? 0ull : min_free_mib;
  if (device >= 0 && (size_t)device < st.per_device.size()) {
    st.vram_free_on_device_mib = st.per_device[(size_t)device].free_mib;
  }
  return st;
}

VramElasticStatus StaticPlacement::vram_elastic_status() const {
  std::lock_guard<std::mutex> lk(elastic_mu_);
  return build_vram_elastic_status_locked(-1, -1, "");
}

bool StaticPlacement::vram_elastic_resize(int64_t reserve_mib, int device, VramElasticStatus* out,
                                          std::string* err) {
  std::lock_guard<std::mutex> lk(elastic_mu_);
  if (!enabled_ || !impl_) {
    if (err) *err = "placement not initialized";
    return false;
  }
  if (!vram_elastic_) {
    if (err) *err = "vram_elastic is disabled; restart with --vram-elastic";
    return false;
  }
  if (!pool_full_ || !pool_enabled()) {
    if (err) *err = "host expert pool does not cover all experts immutably";
    return false;
  }
  const size_t R = devs_.size();
  if (device < -1 || (device >= 0 && (size_t)device >= R)) {
    if (err) *err = "invalid device index " + std::to_string(device);
    return false;
  }
  if (reserve_mib < 0 && device >= 0) {
    if (err) *err = "device cannot be specified when reserve_mib is null";
    return false;
  }
  Impl& I = *impl_;
  const uint64_t ss = slot_stride();
  if (!ss || !n_cls_ || I.slab_span.size() != R) {
    if (err) *err = "elastic slabs are not initialized";
    return false;
  }

  HipDeviceGuard dev_guard;

  if (!elastic_quiesce_mover(err)) return false;

  auto query_free = [&](size_t d) -> uint64_t {
    (void)aff_set_device_force(devs_[d]);
    uint64_t fb = 0, tb = 0;
    if (!hip_free_vram_checked(devs_[d], &fb, &tb)) {
      size_t hfb = 0, htb = 0;
      if (hipMemGetInfo(&hfb, &htb) == hipSuccess) fb = hfb;
    }
    return fb;
  };

  std::vector<size_t> target_devs;
  if (device >= 0) {
    target_devs.push_back((size_t)device);
  } else {
    for (size_t d = 0; d < R; ++d) target_devs.push_back(d);
  }

  std::vector<uint64_t> target_reserve(R, 0);
  for (size_t d = 0; d < R; ++d) {
    if (reserve_mib < 0) {
      target_reserve[d] = (d < startup_reserve_bytes_.size()) ? startup_reserve_bytes_[d] : 0ull;
    } else {
      const uint64_t r64 = (uint64_t)reserve_mib;
      target_reserve[d] = (r64 >= (1ull << 44)) ? UINT64_MAX : (r64 << 20);
    }
  }

  const size_t n_total = (size_t)n_layer_ * n_expert_;
  bool hit_floor = false;
  bool any_grew = false;

  auto active_slots_for_bytes = [&](size_t d, uint32_t c, uint64_t bytes) -> uint64_t {
    if (d >= cls_base_.size() || c >= cls_base_[d].size() || !cls_stride_[c]) return 0ull;
    const uint64_t base = cls_base_[d][c];
    if (bytes <= base + 4096u) return 0ull;
    return std::min<uint64_t>(cls_full_slots_[d][c], (bytes - 4096u - base) / cls_stride_[c]);
  };
  auto bonus_slots_for_bytes = [&](size_t d, uint32_t c, uint64_t bytes) -> uint64_t {
    if (d >= bonus_cls_base_.size() || c >= bonus_cls_base_[d].size() || !cls_stride_[c]) return 0ull;
    const uint64_t base = bonus_cls_base_[d][c];
    if (bytes <= base + 4096u) return 0ull;
    const uint64_t bstride = bonus_ep_full_mode_ ? (2ull * cls_stride_[c]) : cls_stride_[c];
    return std::min<uint64_t>(bonus_cls_full_slots_[d][c], (bytes - 4096u - base) / bstride);
  };

  auto reconcile_resident = [&]() {
    uint64_t actual_res = 0;
    uint64_t used_b = 0;
    for (size_t idx = 0; idx < device_of_.size(); ++idx) {
      if (device_of_[idx] >= 0) {
        ++actual_res;
        used_b += layers_[idx / n_expert_].stride;
      }
    }
    if (actual_res != resident_now_) {
      aff::ui::err("vram-elastic: reconciled resident count %llu -> %llu\n",
                   (unsigned long long)resident_now_, (unsigned long long)actual_res);
      resident_now_ = actual_res;
    }
    resident_target_ = resident_now_;
    stats_.resident_experts = resident_now_;
    stats_.vram_used_gib = (double)used_b / 1073741824.0;
  };

  auto push_evicted_sorted_cls = [&](uint32_t c, std::vector<std::pair<uint32_t, uint64_t>>& evs) {
    if (evs.empty() || c >= elastic_evicted_cls_.size()) return;
    // Sort coldest first, hottest last so elastic_evicted_cls_[c].back() pops hottest.
    std::sort(evs.begin(), evs.end(), [&](const auto& a, const auto& b) {
      const bool ma = is_v41_massive_expert(n_layer_, n_expert_, a.first);
      const bool mb = is_v41_massive_expert(n_layer_, n_expert_, b.first);
      if (ma != mb) return ma < mb;
      if (engine_on_ && heat_.ready()) {
        const float ha = heat_.heat(a.first);
        const float hb = heat_.heat(b.first);
        if (ha != hb) return ha < hb;
      }
      if (a.second != b.second) return a.second > b.second;
      return a.first > b.first;
    });
    for (const auto& kv : evs) elastic_evicted_cls_[c].push_back(kv.first);
  };

  auto wait_vram_freed_settled = [&](size_t d, uint64_t free_before, uint64_t freed_bytes) {
    if (!freed_bytes) return;
    // amdgpu TTM updates /sys/bus/pci/devices/.../mem_info_vram_used asynchronously via a delayed
    // destroy workqueue (~100-200 ms) after hipMemUnmap/hipMemRelease, so hip_free_vram_checked
    // (min of hipFree and sysFree) can briefly lag behind hipMemGetInfo right after decommit_to.
    constexpr uint64_t kSlack = 16ull << 20;
    const uint64_t min_gain = (freed_bytes > kSlack) ? (freed_bytes - kSlack) : 0ull;
    const uint64_t target =
        (UINT64_MAX - free_before >= min_gain) ? (free_before + min_gain) : UINT64_MAX;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    for (;;) {
      (void)aff_set_device_force(devs_[d]);
      size_t hfb = 0, htb = 0;
      const bool have_hip = (hipMemGetInfo(&hfb, &htb) == hipSuccess);
      uint64_t fb = have_hip ? (uint64_t)hfb : 0ull;
      uint64_t tb = have_hip ? (uint64_t)htb : 0ull;
      if (!hip_free_vram_checked(devs_[d], &fb, &tb) && have_hip) fb = (uint64_t)hfb;
      const uint64_t goal = have_hip ? std::min<uint64_t>((uint64_t)hfb, target) : target;
      if (fb >= goal || std::chrono::steady_clock::now() >= deadline) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  };

  // Pass 1: shrink target devices whose free VRAM falls below target_reserve.
  std::vector<uint8_t> shrunk_dev(R, 0u);
  for (size_t d : target_devs) {
    uint64_t freeb = query_free(d);
    if (freeb >= target_reserve[d]) continue;

    std::vector<std::pair<size_t, uint32_t>> plc_edits;
    if (d < I.bonus_span.size() && I.bonus_span[d].committed() > 0u) {
      const uint64_t bonus_before = I.bonus_span[d].committed();
      {
        std::lock_guard<std::mutex> lk(I.bonus_mu);
        if (d < I.bonus_owner.size()) {
          for (uint32_t c = 0; c < I.bonus_owner[d].size(); ++c) {
            for (size_t bs = 0; bs < I.bonus_owner[d][c].size(); ++bs) {
              const uint32_t bidx = I.bonus_owner[d][c][bs];
              if (bidx != UINT32_MAX) {
                if (d * n_total + bidx < bonus_off_.size()) bonus_off_[d * n_total + bidx] = UINT64_MAX;
                I.bonus_owner[d][c][bs] = UINT32_MAX;
                if (bonus_ep_full_mode_ && bidx < bonus_ep_owner_.size() &&
                    bonus_ep_owner_[bidx] == (int8_t)d) {
                  bonus_ep_owner_[bidx] = -1;
                  for (size_t p = 0; p < R; ++p) plc_edits.emplace_back(p, bidx);
                } else {
                  plc_edits.emplace_back(d, bidx);
                }
              }
              if (d < I.bonus_busy.size() && c < I.bonus_busy[d].size() && bs < I.bonus_busy[d][c].size())
                I.bonus_busy[d][c][bs] = 0u;
            }
            if (d < I.free_bonus.size() && c < I.free_bonus[d].size()) I.free_bonus[d][c].clear();
            if (d < I.bonus_cls_slots.size() && c < I.bonus_cls_slots[d].size())
              I.bonus_cls_slots[d][c] = 0u;
          }
        }
        if (d < I.bonus_slots.size()) I.bonus_slots[d] = 0u;
        uint64_t bcnt = 0;
        for (const auto& cls_vecs : I.bonus_owner)
          for (const auto& owners : cls_vecs)
            for (uint32_t o : owners)
              if (o != UINT32_MAX) ++bcnt;
        bonus_shards_ = bcnt;
      }
      if (!elastic_publish_cards(plc_edits, err)) {
        reconcile_resident();
        return false;
      }
      plc_edits.clear();
      if (!I.bonus_span[d].decommit_to(0u, err)) {
        reconcile_resident();
        return false;
      }
      I.bonus_slab[d] = static_cast<uint8_t*>(I.bonus_span[d].ptr());
      const uint64_t bonus_freed =
          (bonus_before > I.bonus_span[d].committed()) ? (bonus_before - I.bonus_span[d].committed()) : 0ull;
      if (bonus_freed > 0u) shrunk_dev[d] = 1u;
      wait_vram_freed_settled(d, freeb, bonus_freed);
      freeb = query_free(d);
      if (freeb >= target_reserve[d]) continue;
    }

    const uint64_t rem_shortfall = target_reserve[d] - freeb;
    const uint64_t floor_want =
        (n_cls_ == 1u)
            ? (std::min<uint64_t>(full_slots_[d], (uint64_t)shadow_slots_ + 64u) * ss + 4096u)
            : std::min<uint64_t>(slab_full_bytes_[d],
                                 (uint64_t)cls_shadow_[0] * cls_stride_[0] + 64ull * ss + 4096u);
    const uint64_t min_bytes = floor_want;
    const uint64_t cur_bytes = I.slab_span[d].committed();
    uint64_t target_bytes = cur_bytes;
    uint64_t freed = 0;
    const auto& ch = I.slab_span[d].chunks();
    for (auto it = ch.rbegin(); it != ch.rend() && freed < rem_shortfall; ++it) {
      if (target_bytes < it->second) break;
      const uint64_t next_b = target_bytes - it->second;
      if (next_b < min_bytes) break;
      target_bytes = next_b;
      freed += it->second;
    }
    if (freed < rem_shortfall) hit_floor = true;
    if (target_bytes >= cur_bytes) continue;

    uint64_t sum_new_act = 0;
    for (uint32_t c = 0; c < n_cls_; ++c) {
      const uint64_t old_act = cls_active_slots_[d][c];
      const uint64_t new_act = std::min<uint64_t>(old_act, active_slots_for_bytes(d, c, target_bytes));
      cls_active_slots_[d][c] = new_act;
      sum_new_act += new_act;

      std::vector<std::pair<uint32_t, uint64_t>> newly_evicted;
      for (uint64_t s = old_act; s-- > new_act;) {
        if (s >= cls_slot_owner_[d][c].size()) continue;
        const uint32_t idx = cls_slot_owner_[d][c][s];
        if (idx == UINT32_MAX) continue;
        cls_slot_owner_[d][c][s] = UINT32_MAX;

        bool still_any = false;
        if (tp_parts_ > 1) {
          for (size_t p = 0; p < R; ++p) {
            if (p != d && s < cls_active_slots_[p][c] && s < cls_slot_owner_[p][c].size() &&
                cls_slot_owner_[p][c][s] == idx) {
              still_any = true;
              break;
            }
          }
        }
        if (still_any) {
          if (idx < elastic_split_protected_.size()) elastic_split_protected_[idx] = 1u;
          if (engine_on_) heat_.set_protected(idx, true);
          plc_edits.emplace_back(d, idx);
        } else {
          device_of_[idx] = -1;
          offset_of_[idx] = 0;
          if (idx < elastic_split_protected_.size()) elastic_split_protected_[idx] = 0u;
          if (engine_on_) {
            heat_.set_tier_no_cooldown(idx, ExpertTier::Pool);
            heat_.set_protected(idx, is_v41_massive_expert(n_layer_, n_expert_, idx));
          }
          if (resident_now_ > 0) --resident_now_;
          newly_evicted.emplace_back(idx, s);
          for (size_t p = 0; p < R; ++p) plc_edits.emplace_back(p, idx);
        }
      }

      uint64_t min_active_c = UINT64_MAX;
      for (size_t p = 0; p < R; ++p) min_active_c = std::min(min_active_c, cls_active_slots_[p][c]);
      if (min_active_c == UINT64_MAX) min_active_c = 0;
      if (c < I.free_slab_cls.size()) {
        I.free_slab_cls[c].erase(
            std::remove_if(I.free_slab_cls[c].begin(), I.free_slab_cls[c].end(),
                           [&](uint64_t slot) { return slot >= min_active_c; }),
            I.free_slab_cls[c].end());
      }

      const uint64_t want_sh_c = std::min<uint64_t>(cls_shadow_[c], min_active_c);
      if (engine_on_ && want_sh_c > 0 && c < I.free_slab_cls.size() &&
          I.free_slab_cls[c].size() < want_sh_c) {
        struct ShCand { uint32_t idx; uint64_t slot; float h; bool massive; };
        std::vector<ShCand> cands;
        for (uint64_t s = 0; s < min_active_c; ++s) {
          const uint32_t idx = (s < cls_slot_owner_[d][c].size()) ? cls_slot_owner_[d][c][s] : UINT32_MAX;
          if (idx == UINT32_MAX) continue;
          bool all_own = true;
          for (size_t p = 0; p < R; ++p) {
            if (s >= cls_slot_owner_[p][c].size() || cls_slot_owner_[p][c][s] != idx) {
              all_own = false;
              break;
            }
          }
          if (!all_own) continue;
          if (idx < elastic_split_protected_.size() && elastic_split_protected_[idx]) continue;
          cands.push_back({idx, s, heat_.ready() ? heat_.heat(idx) : 0.0f,
                           is_v41_massive_expert(n_layer_, n_expert_, idx)});
        }
        std::sort(cands.begin(), cands.end(), [](const ShCand& a, const ShCand& b) {
          if (a.massive != b.massive) return a.massive < b.massive;
          if (a.h != b.h) return a.h < b.h;
          return a.slot > b.slot;
        });
        const size_t need_shadow = want_sh_c - I.free_slab_cls[c].size();
        for (size_t ci = 0; ci < cands.size() && ci < need_shadow; ++ci) {
          const uint32_t idx = cands[ci].idx;
          const uint64_t s = cands[ci].slot;
          for (size_t p = 0; p < R; ++p) {
            if (s < cls_slot_owner_[p][c].size()) cls_slot_owner_[p][c][s] = UINT32_MAX;
            plc_edits.emplace_back(p, idx);
          }
          device_of_[idx] = -1;
          offset_of_[idx] = 0;
          heat_.set_tier_no_cooldown(idx, ExpertTier::Pool);
          heat_.set_protected(idx, is_v41_massive_expert(n_layer_, n_expert_, idx));
          if (resident_now_ > 0) --resident_now_;
          newly_evicted.emplace_back(idx, s);
          I.free_slab_cls[c].push_back(s);
        }
      }
      push_evicted_sorted_cls(c, newly_evicted);
    }
    active_slots_[d] = sum_new_act;
    if (!elastic_publish_cards(plc_edits, err)) {
      reconcile_resident();
      return false;
    }
    if (!I.slab_span[d].decommit_to(target_bytes, err)) {
      reconcile_resident();
      return false;
    }
    slab_alloc_bytes_[d] = I.slab_span[d].committed();
    if (cur_bytes > slab_alloc_bytes_[d]) {
      shrunk_dev[d] = 1u;
      wait_vram_freed_settled(d, freeb, cur_bytes - slab_alloc_bytes_[d]);
    }
  }

  // Pass 2: grow target devices that have free VRAM headroom above target_reserve.
  bool pass2_ok = true;
  for (size_t d : target_devs) {
    if (shrunk_dev[d]) continue;
    const uint64_t cur_bytes = I.slab_span[d].committed();
    const uint64_t want_full = (d < slab_full_bytes_.size()) ? slab_full_bytes_[d] : cur_bytes;
    if (cur_bytes < want_full) {
      const uint64_t freeb = query_free(d);
      if (freeb > target_reserve[d]) {
        const uint64_t avail = freeb - target_reserve[d];
        const uint64_t gran = std::max<uint64_t>(1u, I.slab_span[d].granularity());
        const uint64_t add_gran = (avail / gran) * gran;
        if (add_gran > 0u) {
          const uint64_t cand_bytes = std::min<uint64_t>(want_full, cur_bytes + add_gran);
          uint64_t cand_slots = 0;
          for (uint32_t c = 0; c < n_cls_; ++c) cand_slots += active_slots_for_bytes(d, c, cand_bytes);
          if (cand_slots > active_slots_[d] || cand_bytes == want_full) {
            auto apply_slab_commit = [&](uint64_t comm_b) {
              uint64_t sum_act = 0;
              for (uint32_t c = 0; c < n_cls_; ++c) {
                const uint64_t na = active_slots_for_bytes(d, c, comm_b);
                if (na > cls_active_slots_[d][c]) {
                  cls_active_slots_[d][c] = na;
                  any_grew = true;
                }
                sum_act += cls_active_slots_[d][c];
              }
              active_slots_[d] = sum_act;
            };
            if (!I.slab_span[d].commit_segments(cand_bytes, vram_segment_bytes_, nullptr, err)) {
              I.slab[d] = static_cast<uint8_t*>(I.slab_span[d].ptr());
              slab_alloc_bytes_[d] = I.slab_span[d].committed();
              apply_slab_commit(slab_alloc_bytes_[d]);
              pass2_ok = false;
              break;
            }
            I.slab[d] = static_cast<uint8_t*>(I.slab_span[d].ptr());
            slab_alloc_bytes_[d] = I.slab_span[d].committed();
            apply_slab_commit(slab_alloc_bytes_[d]);
          }
        }
      }
    }

    // Re-commit bonus_span[d] after slab_span[d] has reached want_full when free VRAM allows.
    if (I.slab_span[d].committed() >= want_full && d < I.bonus_span.size() &&
        d < bonus_full_bytes_.size() && bonus_full_bytes_[d] > 0u &&
        I.bonus_span[d].reserved() > 0u &&
        I.bonus_span[d].committed() < bonus_full_bytes_[d]) {
      const uint64_t freeb = query_free(d);
      if (freeb > target_reserve[d]) {
        const uint64_t avail = freeb - target_reserve[d];
        const uint64_t gran = std::max<uint64_t>(1u, I.bonus_span[d].granularity());
        const uint64_t add_gran = (avail / gran) * gran;
        if (add_gran > 0u) {
          const uint64_t b_cur = I.bonus_span[d].committed();
          const uint64_t b_want = bonus_full_bytes_[d];
          const uint64_t b_cand = std::min<uint64_t>(b_want, b_cur + add_gran);
          const uint64_t cur_bslots = (d < I.bonus_slots.size()) ? I.bonus_slots[d] : 0u;
          uint64_t cand_bslots = 0;
          for (uint32_t c = 0; c < n_cls_; ++c) cand_bslots += bonus_slots_for_bytes(d, c, b_cand);
          if (cand_bslots > cur_bslots || b_cand == b_want) {
            const bool b_ok =
                I.bonus_span[d].commit_segments(b_cand, vram_segment_bytes_, nullptr, err);
            I.bonus_slab[d] = static_cast<uint8_t*>(I.bonus_span[d].ptr());
            const uint64_t b_comm = I.bonus_span[d].committed();
            uint64_t new_bslots = 0;
            for (uint32_t c = 0; c < n_cls_; ++c) {
              const uint64_t nbc = bonus_slots_for_bytes(d, c, b_comm);
              new_bslots += nbc;
            }
            if (new_bslots > cur_bslots) {
              std::lock_guard<std::mutex> lk(I.bonus_mu);
              if (d < I.bonus_slots.size()) I.bonus_slots[d] = new_bslots;
              for (uint32_t c = 0; c < n_cls_; ++c) {
                const uint64_t nbc = bonus_slots_for_bytes(d, c, b_comm);
                if (d < I.bonus_cls_slots.size() && c < I.bonus_cls_slots[d].size() &&
                    nbc > I.bonus_cls_slots[d][c]) {
                  I.bonus_cls_slots[d][c] = nbc;
                  I.bonus_owner[d][c].resize(nbc, UINT32_MAX);
                  I.bonus_busy[d][c].resize(nbc, 0u);
                }
              }
              any_grew = true;
            }
            if (!b_ok) {
              pass2_ok = false;
              break;
            }
          }
        }
      }
    }
  }

  bool refill_ok = pass2_ok;
  if (any_grew) {
    bool copied_dev[8] = {};
    std::vector<std::pair<size_t, uint32_t>> plc_edits;

    // G1: Repair split-card slots on newly regrown cards where peer cards still hold a shard.
    if (tp_parts_ > 1) {
      for (uint32_t c = 0; c < n_cls_ && refill_ok; ++c) {
        const uint64_t ssc = cls_stride_[c];
        uint64_t max_act_c = 0;
        for (size_t p = 0; p < R; ++p) max_act_c = std::max(max_act_c, cls_active_slots_[p][c]);
        for (uint64_t s = 0; s < max_act_c && refill_ok; ++s) {
          uint32_t owner = UINT32_MAX;
          for (size_t p = 0; p < R; ++p) {
            if (s < cls_active_slots_[p][c] && s < cls_slot_owner_[p][c].size() &&
                cls_slot_owner_[p][c][s] != UINT32_MAX) {
              owner = cls_slot_owner_[p][c][s];
              break;
            }
          }
          if (owner == UINT32_MAX) continue;
          const uint32_t l = owner / n_expert_, e = owner % n_expert_;
          const uint8_t* src = pool_resident(l, e);
          for (size_t p = 0; p < R; ++p) {
            if (s < cls_active_slots_[p][c] && s < cls_slot_owner_[p][c].size() &&
                cls_slot_owner_[p][c][s] == UINT32_MAX && src) {
              const uint64_t dst_off = cls_base_[p][c] + s * ssc;
              const uint64_t dv_off = (uint64_t)p * ssc;
              if (aff_set_device_force(devs_[p]) != hipSuccess ||
                  hip_memcpy_h2d_pinchunk_async(I.slab[p] + dst_off, src + dv_off, ssc, I.mv[p]) !=
                      hipSuccess) {
                if (err && refill_ok) *err = "elastic grow H2D shard repair failed";
                refill_ok = false;
                break;
              }
              cls_slot_owner_[p][c][s] = owner;
              copied_dev[p] = true;
              plc_edits.emplace_back(p, owner);
            }
          }
          if (!refill_ok) break;
          bool all_own = true;
          for (size_t p = 0; p < R; ++p) {
            if (s >= cls_active_slots_[p][c] || s >= cls_slot_owner_[p][c].size() ||
                cls_slot_owner_[p][c][s] != owner) {
              all_own = false;
              break;
            }
          }
          if (all_own && owner < elastic_split_protected_.size() && elastic_split_protected_[owner]) {
            elastic_split_protected_[owner] = 0u;
            if (engine_on_) heat_.set_protected(owner, is_v41_massive_expert(n_layer_, n_expert_, owner));
          }
        }
      }
    }

    bool fallback_built = false;
    std::vector<std::vector<uint32_t>> fallback_cands_cls(n_cls_);
    auto build_fallback_cands = [&]() {
      if (fallback_built) return;
      fallback_built = true;
      for (uint32_t c = 0; c < n_cls_; ++c) fallback_cands_cls[c].clear();
      for (uint32_t idx = 0; idx < (uint32_t)n_total; ++idx) {
        if (device_of_[idx] >= 0) continue;
        const uint32_t l = idx / n_expert_, e = idx % n_expert_;
        if (!pool_resident(l, e)) continue;
        fallback_cands_cls[layer_class(l)].push_back(idx);
      }
      for (uint32_t c = 0; c < n_cls_; ++c) {
        std::sort(fallback_cands_cls[c].begin(), fallback_cands_cls[c].end(),
                  [&](uint32_t a, uint32_t b) {
                    const bool ma = is_v41_massive_expert(n_layer_, n_expert_, a);
                    const bool mb = is_v41_massive_expert(n_layer_, n_expert_, b);
                    if (ma != mb) return ma < mb;
                    if (engine_on_ && heat_.ready()) {
                      const float ha = heat_.heat(a);
                      const float hb = heat_.heat(b);
                      if (ha != hb) return ha < hb;
                    }
                    return a > b;
                  });
      }
    };
    auto pop_evicted_cls = [&](uint32_t c) -> uint32_t {
      while (c < elastic_evicted_cls_.size() && !elastic_evicted_cls_[c].empty()) {
        const uint32_t cand = elastic_evicted_cls_[c].back();
        elastic_evicted_cls_[c].pop_back();
        if (cand >= n_total || device_of_[cand] >= 0) continue;
        if (!pool_resident(cand / n_expert_, cand % n_expert_)) continue;
        return cand;
      }
      build_fallback_cands();
      while (c < fallback_cands_cls.size() && !fallback_cands_cls[c].empty()) {
        const uint32_t cand = fallback_cands_cls[c].back();
        fallback_cands_cls[c].pop_back();
        if (cand >= n_total || device_of_[cand] >= 0) continue;
        if (!pool_resident(cand / n_expert_, cand % n_expert_)) continue;
        return cand;
      }
      return UINT32_MAX;
    };

    if (tp_parts_ > 1) {
      for (uint32_t c = 0; c < n_cls_; ++c) {
        const uint64_t ssc = cls_stride_[c];
        uint64_t min_act_c = UINT64_MAX;
        for (size_t p = 0; p < R; ++p) min_act_c = std::min(min_act_c, cls_active_slots_[p][c]);
        if (min_act_c == UINT64_MAX) min_act_c = 0;
        const size_t keep_shadow = engine_on_ ? std::min<size_t>(cls_shadow_[c], min_act_c) : 0u;
        const bool have_fs = (c < I.free_slab_cls.size());
        auto slot_free_all = [&](uint64_t s) -> bool {
          if (s >= min_act_c) return false;
          for (size_t p = 0; p < R; ++p) {
            if (s >= cls_slot_owner_[p][c].size() || cls_slot_owner_[p][c][s] != UINT32_MAX) {
              return false;
            }
          }
          return true;
        };
        std::vector<uint8_t> in_free(min_act_c, 0u);
        if (have_fs) {
          std::vector<uint64_t> clean_fs;
          clean_fs.reserve(I.free_slab_cls[c].size());
          for (uint64_t fs : I.free_slab_cls[c]) {
            if (slot_free_all(fs) && !in_free[fs]) {
              in_free[fs] = 1u;
              clean_fs.push_back(fs);
            }
          }
          I.free_slab_cls[c].swap(clean_fs);
        }
        std::vector<uint64_t> refill_slots;
        while (have_fs && I.free_slab_cls[c].size() > keep_shadow) {
          const uint64_t fs = I.free_slab_cls[c].back();
          I.free_slab_cls[c].pop_back();
          in_free[fs] = 0u;
          refill_slots.push_back(fs);
        }
        for (uint64_t s = 0; s < min_act_c; ++s) {
          if (!slot_free_all(s) || in_free[s]) continue;
          if (keep_shadow > 0u && have_fs && I.free_slab_cls[c].size() < keep_shadow) {
            I.free_slab_cls[c].push_back(s);
            in_free[s] = 1u;
          } else {
            refill_slots.push_back(s);
          }
        }
        if (engine_on_ && have_fs && keep_shadow > 0u && I.free_slab_cls[c].size() < keep_shadow) {
          struct ShCand { uint32_t idx; uint64_t slot; float h; bool massive; };
          std::vector<ShCand> cands;
          for (uint64_t s = 0; s < min_act_c; ++s) {
            if (in_free[s]) continue;
            const uint32_t idx = (0 < cls_slot_owner_.size() && c < cls_slot_owner_[0].size() &&
                                  s < cls_slot_owner_[0][c].size())
                                     ? cls_slot_owner_[0][c][s]
                                     : UINT32_MAX;
            if (idx == UINT32_MAX) continue;
            bool all_own = true;
            for (size_t p = 0; p < R; ++p) {
              if (s >= cls_slot_owner_[p][c].size() || cls_slot_owner_[p][c][s] != idx) {
                all_own = false;
                break;
              }
            }
            if (!all_own) continue;
            if (idx < elastic_split_protected_.size() && elastic_split_protected_[idx]) continue;
            cands.push_back({idx, s, heat_.ready() ? heat_.heat(idx) : 0.0f,
                             is_v41_massive_expert(n_layer_, n_expert_, idx)});
          }
          std::sort(cands.begin(), cands.end(), [](const ShCand& a, const ShCand& b) {
            if (a.massive != b.massive) return a.massive < b.massive;
            if (a.h != b.h) return a.h < b.h;
            return a.slot > b.slot;
          });
          const size_t need_sh = keep_shadow - I.free_slab_cls[c].size();
          std::vector<std::pair<uint32_t, uint64_t>> sh_evicted;
          for (size_t ci = 0; ci < cands.size() && ci < need_sh; ++ci) {
            const uint32_t idx = cands[ci].idx;
            const uint64_t s = cands[ci].slot;
            for (size_t p = 0; p < R; ++p) {
              if (s < cls_slot_owner_[p][c].size()) cls_slot_owner_[p][c][s] = UINT32_MAX;
              plc_edits.emplace_back(p, idx);
            }
            device_of_[idx] = -1;
            offset_of_[idx] = 0;
            heat_.set_tier_no_cooldown(idx, ExpertTier::Pool);
            heat_.set_protected(idx, is_v41_massive_expert(n_layer_, n_expert_, idx));
            if (resident_now_ > 0) --resident_now_;
            sh_evicted.emplace_back(idx, s);
            I.free_slab_cls[c].push_back(s);
            in_free[s] = 1u;
          }
          push_evicted_sorted_cls(c, sh_evicted);
        }
        std::sort(refill_slots.begin(), refill_slots.end());
        for (uint64_t s : refill_slots) {
          if (!refill_ok) {
            if (engine_on_ && have_fs && I.free_slab_cls[c].size() < keep_shadow) I.free_slab_cls[c].push_back(s);
            continue;
          }
          const uint32_t idx = pop_evicted_cls(c);
          if (idx == UINT32_MAX) {
            if (engine_on_ && have_fs && I.free_slab_cls[c].size() < keep_shadow) I.free_slab_cls[c].push_back(s);
            continue;
          }
          const uint8_t* src = pool_resident(idx / n_expert_, idx % n_expert_);
          bool slot_copy_ok = true;
          for (size_t p = 0; p < R; ++p) {
            const uint64_t dst_off = cls_base_[p][c] + s * ssc;
            if (aff_set_device_force(devs_[p]) != hipSuccess ||
                hip_memcpy_h2d_pinchunk_async(I.slab[p] + dst_off, src + (size_t)p * ssc, ssc,
                                              I.mv[p]) != hipSuccess) {
              if (err && refill_ok) *err = "elastic grow H2D refill failed";
              slot_copy_ok = false;
              refill_ok = false;
              break;
            }
          }
          if (!slot_copy_ok) {
            if (engine_on_ && have_fs && I.free_slab_cls[c].size() < keep_shadow) I.free_slab_cls[c].push_back(s);
            continue;
          }
          for (size_t p = 0; p < R; ++p) {
            cls_slot_owner_[p][c][s] = idx;
            copied_dev[p] = true;
            plc_edits.emplace_back(p, idx);
          }
          device_of_[idx] = 0;
          offset_of_[idx] = cls_base_[0][c] + s * ssc;
          if (engine_on_) {
            heat_.set_tier_no_cooldown(idx, ExpertTier::Vram);
            heat_.set_protected(idx, is_v41_massive_expert(n_layer_, n_expert_, idx));
          }
          ++resident_now_;
        }
      }
    } else {
      for (size_t p = 0; p < R && refill_ok; ++p) {
        for (uint32_t c = 0; c < n_cls_ && refill_ok; ++c) {
          const uint64_t ssc = cls_stride_[c];
          const uint64_t act_pc = cls_active_slots_[p][c];
          const size_t card_shadow = (p == 0 && engine_on_) ? std::min<size_t>(cls_shadow_[c], act_pc) : 0u;
          const bool have_fs = (c < I.free_slab_cls.size());
          std::vector<uint8_t> in_free(act_pc, 0u);
          std::vector<uint64_t> refill_slots;
          if (p == 0 && have_fs) {
            for (uint64_t fs : I.free_slab_cls[c]) {
              if (fs < act_pc) in_free[fs] = 1u;
            }
            while (I.free_slab_cls[c].size() > card_shadow) {
              const uint64_t fs = I.free_slab_cls[c].back();
              I.free_slab_cls[c].pop_back();
              if (fs < act_pc) { in_free[fs] = 0u; refill_slots.push_back(fs); }
            }
          }
          for (uint64_t s = 0; s < act_pc; ++s) {
            if (s >= cls_slot_owner_[p][c].size() || cls_slot_owner_[p][c][s] != UINT32_MAX || in_free[s])
              continue;
            if (p == 0 && card_shadow > 0u && have_fs && I.free_slab_cls[c].size() < card_shadow) {
              I.free_slab_cls[c].push_back(s);
              in_free[s] = 1u;
            } else {
              refill_slots.push_back(s);
            }
          }
          std::sort(refill_slots.begin(), refill_slots.end());
          for (uint64_t s : refill_slots) {
            if (!refill_ok) {
              if (engine_on_ && p == 0 && have_fs && I.free_slab_cls[c].size() < card_shadow) I.free_slab_cls[c].push_back(s);
              continue;
            }
            const uint32_t idx = pop_evicted_cls(c);
            if (idx == UINT32_MAX) {
              if (engine_on_ && p == 0 && have_fs && I.free_slab_cls[c].size() < card_shadow) I.free_slab_cls[c].push_back(s);
              continue;
            }
            const uint8_t* src = pool_resident(idx / n_expert_, idx % n_expert_);
            const uint64_t dst_off = cls_base_[p][c] + s * ssc;
            if (aff_set_device_force(devs_[p]) != hipSuccess ||
                hip_memcpy_h2d_pinchunk_async(I.slab[p] + dst_off, src, ssc, I.mv[p]) != hipSuccess) {
              if (err && refill_ok) *err = "elastic grow H2D refill failed";
              if (engine_on_ && p == 0 && have_fs && I.free_slab_cls[c].size() < card_shadow) I.free_slab_cls[c].push_back(s);
              refill_ok = false;
              break;
            }
            cls_slot_owner_[p][c][s] = idx;
            device_of_[idx] = (int)p;
            offset_of_[idx] = dst_off;
            copied_dev[p] = true;
            plc_edits.emplace_back(p, idx);
            if (engine_on_) {
              heat_.set_tier_no_cooldown(idx, ExpertTier::Vram);
              heat_.set_protected(idx, is_v41_massive_expert(n_layer_, n_expert_, idx));
            }
            ++resident_now_;
          }
        }
      }
    }

    // Refill empty slots on any re-committed bonus_span[d].
    if (refill_ok && tp_parts_ > 1) {
      build_fallback_cands();
      for (size_t d = 0; d < R && refill_ok; ++d) {
        if (d >= I.bonus_slots.size() || I.bonus_slots[d] == 0u || !I.bonus_slab[d] ||
            d >= I.bonus_owner.size())
          continue;
        for (uint32_t c = 0; c < n_cls_ && refill_ok; ++c) {
          const uint64_t ssc = cls_stride_[c];
          if (d < I.free_bonus.size() && c < I.free_bonus[d].size()) I.free_bonus[d][c].clear();
          const uint64_t bcnt_c = (d < I.bonus_cls_slots.size() && c < I.bonus_cls_slots[d].size())
                                      ? I.bonus_cls_slots[d][c]
                                      : 0ull;
          size_t cand_pos = fallback_cands_cls[c].size();
          for (uint64_t bs = 0; bs < bcnt_c; ++bs) {
            if (I.bonus_owner[d][c][bs] != UINT32_MAX) continue;
            if (d < I.bonus_busy.size() && c < I.bonus_busy[d].size() &&
                bs < I.bonus_busy[d][c].size() && I.bonus_busy[d][c][bs])
              continue;
            uint32_t bidx = UINT32_MAX;
            while (cand_pos > 0u) {
              const uint32_t cand = fallback_cands_cls[c][--cand_pos];
              if (cand >= n_total || device_of_[cand] >= 0) continue;
              if (bonus_ep_full_mode_ && cand < bonus_ep_owner_.size() && bonus_ep_owner_[cand] >= 0)
                continue;
              if (d * n_total + cand < bonus_off_.size() &&
                  bonus_off_[d * n_total + cand] != UINT64_MAX)
                continue;
              if (!pool_resident(cand / n_expert_, cand % n_expert_)) continue;
              bidx = cand;
              break;
            }
            if (bidx == UINT32_MAX) {
              if (d < I.free_bonus.size() && c < I.free_bonus[d].size()) I.free_bonus[d][c].push_back(bs);
              continue;
            }
            const uint8_t* src = pool_resident(bidx / n_expert_, bidx % n_expert_);
            const uint64_t mult = bonus_ep_full_mode_ ? 2ull : 1ull;
            const uint64_t boff = bonus_cls_base_[d][c] + bs * (ssc * mult);
            const uint64_t src_off = bonus_ep_full_mode_ ? 0ull : d * ssc;
            if (aff_set_device_force(devs_[d]) != hipSuccess ||
                hip_memcpy_h2d_pinchunk_async(I.bonus_slab[d] + boff, src + src_off, ssc * mult,
                                              I.mv[d]) != hipSuccess) {
              if (err && refill_ok) *err = "elastic grow H2D bonus refill failed";
              if (d < I.free_bonus.size() && c < I.free_bonus[d].size()) I.free_bonus[d][c].push_back(bs);
              refill_ok = false;
              break;
            }
            {
              std::lock_guard<std::mutex> lk(I.bonus_mu);
              if (d * n_total + bidx < bonus_off_.size()) bonus_off_[d * n_total + bidx] = boff;
              if (bonus_ep_full_mode_ && bidx < bonus_ep_owner_.size())
                bonus_ep_owner_[bidx] = (int8_t)d;
              I.bonus_owner[d][c][bs] = bidx;
            }
            copied_dev[d] = true;
            if (bonus_ep_full_mode_) {
              for (size_t p = 0; p < R; ++p) plc_edits.emplace_back(p, bidx);
            } else {
              plc_edits.emplace_back(d, bidx);
            }
          }
        }
      }
      {
        std::lock_guard<std::mutex> lk(I.bonus_mu);
        uint64_t bcnt = 0;
        for (const auto& cls_vecs : I.bonus_owner)
          for (const auto& owners : cls_vecs)
            for (uint32_t o : owners)
              if (o != UINT32_MAX) ++bcnt;
        bonus_shards_ = bcnt;
      }
    }

    for (size_t c = 0; c < R; ++c) {
      if (!copied_dev[c]) continue;
      if (aff_set_device_force(devs_[c]) != hipSuccess || hipStreamSynchronize(I.mv[c]) != hipSuccess) {
        if (err && refill_ok) *err = "hipStreamSynchronize failed during elastic H2D refill";
        refill_ok = false;
      }
    }
    if (!elastic_publish_cards(plc_edits, refill_ok ? err : nullptr)) refill_ok = false;
  }

  reconcile_resident();
  if (!refill_ok) return false;
  last_reserve_mib_ =
      (reserve_mib >= 0) ? reserve_mib
                         : (startup_reserve_bytes_.empty() ? 0 : (int64_t)(startup_reserve_bytes_[0] >> 20));
  const std::string note = hit_floor ? "clamped at minimum resident floor" : "";
  const VramElasticStatus st = build_vram_elastic_status_locked(last_reserve_mib_, device, note);
  if (out) *out = st;
  aff::ui::err("vram-elastic: reserve=%lld MiB dev=%d -> slots=%llu/%llu cache=%llu/%llu MiB free=%llu MiB res=%llu bonus=%llu\n",
               (long long)st.reserve_mib, device, (unsigned long long)st.expert_slots,
               (unsigned long long)st.expert_slots_full, (unsigned long long)st.expert_cache_mib,
               (unsigned long long)st.expert_cache_full_mib, (unsigned long long)st.vram_free_mib,
               (unsigned long long)stats_.resident_experts, (unsigned long long)bonus_shards_);
  return true;
}

} // namespace aff

// amdnas-fixes move-verify: AFF_MOVE_VERIFY readback + owner-map checks in engine_retire (2026-09-22).

// amdnas-fixes demote-verify: AFF_MOVE_VERIFY also checks demotion D2H copies and pool-slot ownership (2026-09-22).

// ---- amdnas-fixes plc-verify -----------------------------------------------------------------------------------------
// The cards consume `plc_[dv]`; every other check in this fork compared host bookkeeping and expert bytes. This reads the
// fine-grained device table from the host (the same host-visible memory publish_base stores into at load time — no sync,
// no staging), compares it word for word with `plc_host_`, and treats a disagreement as real only if it survives a
// device sync (a PlcPatch queued on the compute stream and not yet run is stale by design, not wrong).
void aff::StaticPlacement::verify_plc(const char* tag) const {
  if (plc_.empty() || plc_host_.empty() || !impl_) return;
  const size_t n = (size_t)n_layer_ * n_expert_;
  for (size_t dv = 0; dv < plc_.size(); ++dv) {
    if (!plc_[dv]) continue;
    volatile const uint64_t* dtab = plc_[dv];
    const uint64_t* htab = plc_host_.data() + dv * n;
    std::vector<size_t> bad;
    for (size_t i = 0; i < n; ++i)
      if (dtab[i] != htab[i]) bad.push_back(i);
    ++plc_checks_;
    if (plc_checks_ <= plc_.size())
      aff::ui::err("plc-verify [%s]: card %zu first check, %zu words, %zu differ before sync\n", tag, dv, n, bad.size());
    if (bad.empty()) continue;
    (void)aff::aff_set_device_force(devs_[dv]);
    (void)hipDeviceSynchronize();
    auto decode = [&](size_t idx, uint64_t v, char* out, size_t cap) {
      if (v == 0) { snprintf(out, cap, "ssd(0)"); return; }
      if (v & kPlcSkipPeer) { snprintf(out, cap, "skip-peer"); return; }
      const uint32_t l = (uint32_t)(idx / n_expert_);
      const uint32_t c = layer_class(l);
      const uint64_t ss = slot_stride(l);
      const uint64_t bss = bonus_ep_full_mode_ ? (2ull * ss) : ss;
      const uint64_t a = v & kPlcAddrMask;
      if (v & kPlcResident) {
        if (dv < impl_->bonus_slab.size() && impl_->bonus_slab[dv] &&
            dv < impl_->bonus_slots.size() && impl_->bonus_slots[dv] && bss &&
            a >= (uintptr_t)impl_->bonus_slab[dv] + bonus_cls_base_[dv][c] &&
            c < impl_->bonus_cls_slots[dv].size() &&
            a < (uintptr_t)impl_->bonus_slab[dv] + bonus_cls_base_[dv][c] +
                    impl_->bonus_cls_slots[dv][c] * bss) {
          const int64_t boff =
              (int64_t)((uintptr_t)a - ((uintptr_t)impl_->bonus_slab[dv] + bonus_cls_base_[dv][c]));
          snprintf(out, cap, "bonus%s[c%u]+%lld(slot %lld%s)",
                   (v & kPlcEpFull) ? "-ep" : "", c, (long long)boff,
                   (long long)(boff / (int64_t)bss), (boff % (int64_t)bss) ? " UNALIGNED" : "");
        } else {
          const uint64_t cbase = (dv < cls_base_.size() && c < cls_base_[dv].size()) ? cls_base_[dv][c] : 0ull;
          const int64_t off = (int64_t)((uintptr_t)a - ((uintptr_t)impl_->slab[dv] + cbase));
          snprintf(out, cap, "slab[c%u]+%lld(slot %lld%s)", c, (long long)off,
                   (long long)(ss ? off / (int64_t)ss : -1),
                   (ss && (off % (int64_t)ss)) ? " UNALIGNED" : "");
        }
      } else {
        snprintf(out, cap, "pool 0x%llx", (unsigned long long)a);
      }
    };
    size_t persistent = 0;
    for (size_t i : bad) {
      const uint64_t d = dtab[i], hw = htab[i];
      if (d == hw) continue;
      ++persistent; ++plc_bad_;
      if (persistent <= 12) {
        char sd[96], sh[96];
        decode(i, d, sd, sizeof sd); decode(i, hw, sh, sizeof sh);
        aff::ui::err("PLC-MISMATCH [%s] card %zu layer %u expert %u: device=%s host=%s (0x%llx vs 0x%llx)\n", tag, dv,
                     (unsigned)(i / n_expert_), (unsigned)(i % n_expert_), sd, sh, (unsigned long long)d,
                     (unsigned long long)hw);
      }
    }
    if (persistent)
      aff::ui::err("PLC-MISMATCH [%s] card %zu: %zu of %zu entries differ after a device sync (check #%llu)\n", tag, dv,
                   persistent, n, (unsigned long long)plc_checks_);
  }
}

// ---- amdnas-fixes weight-verify -------------------------------------------------------------------------------------
namespace {
uint64_t aff_sp_hash(const uint8_t* p, size_t n, uint64_t h) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w; std::memcpy(&w, p + i, 8);
    h ^= w; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29;
  }
  for (; i < n; ++i) { h ^= p[i]; h *= 0x100000001B3ull; }
  return h;
}
}  // namespace

uint64_t aff::StaticPlacement::digest_invariants(std::vector<std::pair<std::string, uint64_t>>* out) const {
  if (!impl_) return 0;
  aff::HipDeviceGuard dev_guard;
  std::vector<uint8_t> buf;
  uint64_t total = 0;
  for (size_t dv = 0; dv < devs_.size(); ++dv) {
    (void)aff::aff_set_device_force(devs_[dv]);
    if (dv < impl_->d_cb.size() && impl_->d_cb[dv] && cb_bytes_) {
      buf.resize(cb_bytes_);
      uint64_t h = 0xCBF29CE484222325ull;
      if (hipMemcpy(buf.data(), impl_->d_cb[dv], cb_bytes_, hipMemcpyDeviceToHost) == hipSuccess)
        h = aff_sp_hash(buf.data(), cb_bytes_, h);
      else h = 0xDEADull;
      out->emplace_back("codebook card" + std::to_string(dv), h);
      total += cb_bytes_;
    }
    if (dv < impl_->slab.size() && impl_->slab[dv] && dv < slab_alloc_bytes_.size() && slab_alloc_bytes_[dv] >= 4096) {
      buf.resize(4096);
      uint64_t h = 0xCBF29CE484222325ull;
      if (hipMemcpy(buf.data(), impl_->slab[dv] + slab_alloc_bytes_[dv] - 4096, 4096, hipMemcpyDeviceToHost) == hipSuccess)
        h = aff_sp_hash(buf.data(), 4096, h);
      else h = 0xDEADull;
      out->emplace_back("slab-tail-pad card" + std::to_string(dv), h);
      total += 4096;
    }
  }
  return total;
}

bool aff::StaticPlacement::imatrix_init(uint32_t hidden, uint32_t inter_full,
                                        const std::string& in_path, std::string* err) {
  if (!enabled_ || devs_.empty()) {
    if (err) *err = "placement not enabled";
    return false;
  }
  imat_hidden_ = hidden;
  imat_inter_full_ = inter_full;
  imat_inter_shard_ = shard_inter(inter_full);
  const size_t n_le = (size_t)n_layer_ * n_expert_;
  h_imat_w13_.assign(n_le * hidden, 0.0);
  h_imat_w2_.assign(n_le * inter_full, 0.0);
  h_imat_cnt_.assign(n_le, 0.0);
  imat_loaded_chunks_ = 0;

  if (!in_path.empty()) {
    ImatrixFile im;
    std::string ierr;
    if (!im.open(in_path, &ierr)) {
      if (err) *err = "imatrix-in " + in_path + ": " + ierr;
      return false;
    }
    imat_loaded_chunks_ = im.chunk_count();
    for (uint32_t l = 0; l < n_layer_; ++l) {
      const ImatrixEntry* e1 = im.find(ImatrixFile::gguf_name_for_expert(l, "w1"));
      const ImatrixEntry* e2 = im.find(ImatrixFile::gguf_name_for_expert(l, "w2"));
      if (e1 && e1->sum2 && e1->counts && e1->cols == hidden && e1->n_expert == n_expert_) {
        for (uint32_t ex = 0; ex < n_expert_; ++ex) {
          h_imat_cnt_[(size_t)l * n_expert_ + ex] = (double)e1->counts[ex];
          const float* s = e1->sum2 + (size_t)ex * hidden;
          double* d = h_imat_w13_.data() + ((size_t)l * n_expert_ + ex) * hidden;
          for (uint32_t c = 0; c < hidden; ++c) d[c] = (double)s[c];
        }
      }
      if (e2 && e2->sum2 && e2->cols == inter_full && e2->n_expert == n_expert_) {
        for (uint32_t ex = 0; ex < n_expert_; ++ex) {
          const float* s = e2->sum2 + (size_t)ex * inter_full;
          double* d = h_imat_w2_.data() + ((size_t)l * n_expert_ + ex) * inter_full;
          for (uint32_t c = 0; c < inter_full; ++c) d[c] = (double)s[c];
        }
      }
    }
  }

  aff::HipDeviceGuard dev_guard;
  (void)aff::aff_set_device_force(devs_[0]);
  const size_t b_w13 = n_le * hidden * sizeof(float);
  const size_t b_cnt = n_le * sizeof(float);
  if (hipMalloc(&d_imat_w13_, b_w13) != hipSuccess ||
      hipMalloc(&d_imat_cnt_, b_cnt) != hipSuccess) {
    if (err) *err = "hipMalloc failed for d_imat_w13 / d_imat_cnt on card 0";
    return false;
  }
  (void)hipMemset(d_imat_w13_, 0, b_w13);
  (void)hipMemset(d_imat_cnt_, 0, b_cnt);

  const size_t b_w2 = n_le * imat_inter_shard_ * sizeof(float);
  for (size_t dv = 0; dv < devs_.size() && dv < 8; ++dv) {
    (void)aff::aff_set_device_force(devs_[dv]);
    if (hipMalloc(&d_imat_w2_[dv], b_w2) != hipSuccess) {
      if (err) *err = "hipMalloc failed for d_imat_w2 on card " + std::to_string(dv);
      return false;
    }
    (void)hipMemset(d_imat_w2_[dv], 0, b_w2);
    // Un-alias phase slices when imatrix is enabled after init() so imatrix_on_ never relies on aliasing.
    if (barena_aliased_[dv]) {
      void* n_bg = nullptr; void* n_bu = nullptr; void* n_bq8 = nullptr; void* n_bqs = nullptr;
      const size_t s_bg  = (size_t)imat_inter_shard_ * bcap_slot_[dv] * sizeof(uint16_t);
      const size_t s_bu  = s_bg;
      const size_t s_bq8 = (size_t)bcap_nb_[dv] * imat_hidden_;
      const size_t s_bqs = (size_t)bcap_nb_[dv] * (imat_hidden_ / 128u) * sizeof(float);
      if ((s_bg && hipMalloc(&n_bg, s_bg) != hipSuccess) ||
          (s_bu && hipMalloc(&n_bu, s_bu) != hipSuccess) ||
          (s_bq8 && hipMalloc(&n_bq8, s_bq8) != hipSuccess) ||
          (s_bqs && hipMalloc(&n_bqs, s_bqs) != hipSuccess)) {
        for (void* p : {n_bg, n_bu, n_bq8, n_bqs}) if (p) (void)hipFree(p);
        if (err) *err = "hipMalloc failed un-aliasing batch arena for imatrix on card " + std::to_string(dv);
        return false;
      }
      bg_[dv] = n_bg; bu_[dv] = n_bu; bq8_[dv] = n_bq8; bqs_[dv] = n_bqs;
      barena_aliased_[dv] = false;
    }
  }
  imat_on_ = true;
  return true;
}

void aff::StaticPlacement::imatrix_flush_chunk() {
  if (!imat_on_ || devs_.empty()) return;
  aff::HipDeviceGuard dev_guard;
  const size_t n_le = (size_t)n_layer_ * n_expert_;
  std::vector<float> tmp_w13(n_le * imat_hidden_);
  std::vector<float> tmp_cnt(n_le);
  (void)aff::aff_set_device_force(devs_[0]);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(tmp_w13.data(), d_imat_w13_, tmp_w13.size() * sizeof(float), hipMemcpyDeviceToHost);
  (void)hipMemcpy(tmp_cnt.data(), d_imat_cnt_, tmp_cnt.size() * sizeof(float), hipMemcpyDeviceToHost);
  (void)hipMemset(d_imat_w13_, 0, tmp_w13.size() * sizeof(float));
  (void)hipMemset(d_imat_cnt_, 0, tmp_cnt.size() * sizeof(float));
  for (size_t i = 0; i < tmp_w13.size(); ++i) h_imat_w13_[i] += (double)tmp_w13[i];
  for (size_t i = 0; i < tmp_cnt.size(); ++i) h_imat_cnt_[i] += (double)tmp_cnt[i];

  std::vector<float> tmp_w2(n_le * imat_inter_shard_);
  for (size_t dv = 0; dv < devs_.size() && dv < 8; ++dv) {
    (void)aff::aff_set_device_force(devs_[dv]);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(tmp_w2.data(), d_imat_w2_[dv], tmp_w2.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemset(d_imat_w2_[dv], 0, tmp_w2.size() * sizeof(float));
    const size_t col0 = dv * imat_inter_shard_;
    for (size_t le = 0; le < n_le; ++le) {
      const float* src = tmp_w2.data() + le * imat_inter_shard_;
      double* dst = h_imat_w2_.data() + le * imat_inter_full_ + col0;
      for (uint32_t c = 0; c < imat_inter_shard_; ++c) dst[c] += (double)src[c];
    }
  }
}

bool aff::StaticPlacement::imatrix_save_gguf(const std::string& path, const std::string& dataset,
                                             uint32_t chunk_count, uint32_t chunk_size,
                                             std::string* err) const {
  if (!imat_on_) {
    if (err) *err = "imatrix not initialized";
    return false;
  }
  const std::string tmp = path + ".tmp";
  std::FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    if (err) *err = "cannot open " + tmp + " for write";
    return false;
  }
  auto wr = [&](const void* p, size_t n) -> bool { return std::fwrite(p, 1, n, f) == n; };
  auto u32 = [&](uint32_t v) -> bool { return wr(&v, 4); };
  auto u64 = [&](uint64_t v) -> bool { return wr(&v, 8); };
  auto wstr = [&](const std::string& s) -> bool {
    return u64((uint64_t)s.size()) && (s.empty() || wr(s.data(), s.size()));
  };

  const uint64_t ntensor = (uint64_t)n_layer_ * 6ull;
  const uint64_t nkv = 4ull;
  if (!wr("GGUF", 4) || !u32(3u) || !u64(ntensor) || !u64(nkv)) {
    std::fclose(f); return false;
  }
  // KV 1: general.alignment = 32 (GT_U32 = 4)
  if (!wstr("general.alignment") || !u32(4u) || !u32(32u)) { std::fclose(f); return false; }
  // KV 2: imatrix.chunk_count (GT_U32 = 4)
  if (!wstr("imatrix.chunk_count") || !u32(4u) || !u32(chunk_count)) { std::fclose(f); return false; }
  // KV 3: imatrix.chunk_size (GT_U32 = 4)
  if (!wstr("imatrix.chunk_size") || !u32(4u) || !u32(chunk_size)) { std::fclose(f); return false; }
  // KV 4: imatrix.datasets (GT_ARR = 9, elem GT_STR = 8, count = 1)
  if (!wstr("imatrix.datasets") || !u32(9u) || !u32(8u) || !u64(1ull) || !wstr(dataset)) {
    std::fclose(f); return false;
  }

  struct TDesc {
    std::string name;
    uint64_t d0, d1;
    uint64_t bytes;
    uint64_t off;
    int kind; // 0=w13_sum2, 1=w2_sum2, 2=counts
    uint32_t layer;
  };
  std::vector<TDesc> tds;
  tds.reserve(ntensor);
  uint64_t cur_off = 0;
  auto align32 = [](uint64_t x) { return (x + 31ull) & ~31ull; };

  const char* names[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
  for (uint32_t l = 0; l < n_layer_; ++l) {
    for (int m = 0; m < 3; ++m) {
      const std::string base = "blk." + std::to_string(l) + "." + names[m] + ".weight";
      const uint64_t cols = (m < 2) ? imat_hidden_ : imat_inter_full_;
      {
        TDesc t;
        t.name = base + ".in_sum2";
        t.d0 = cols;
        t.d1 = n_expert_;
        t.bytes = cols * n_expert_ * sizeof(float);
        cur_off = align32(cur_off);
        t.off = cur_off;
        cur_off += t.bytes;
        t.kind = (m < 2) ? 0 : 1;
        t.layer = l;
        tds.push_back(std::move(t));
      }
      {
        TDesc t;
        t.name = base + ".counts";
        t.d0 = 1;
        t.d1 = n_expert_;
        t.bytes = (uint64_t)n_expert_ * sizeof(float);
        cur_off = align32(cur_off);
        t.off = cur_off;
        cur_off += t.bytes;
        t.kind = 2;
        t.layer = l;
        tds.push_back(std::move(t));
      }
    }
  }

  for (const TDesc& t : tds) {
    if (!wstr(t.name) || !u32(2u) || !u64(t.d0) || !u64(t.d1) || !u32(0u) || !u64(t.off)) {
      std::fclose(f); return false;
    }
  }

  const long pos = std::ftell(f);
  if (pos < 0) { std::fclose(f); return false; }
  const uint64_t data_start = align32((uint64_t)pos);
  const uint8_t zero[32] = {};
  if (data_start > (uint64_t)pos && !wr(zero, (size_t)(data_start - (uint64_t)pos))) {
    std::fclose(f); return false;
  }

  std::vector<float> fbuf;
  uint64_t written = 0;
  for (const TDesc& t : tds) {
    if (t.off > written) {
      if (!wr(zero, (size_t)(t.off - written))) { std::fclose(f); return false; }
      written = t.off;
    }
    const size_t n_elem = (size_t)(t.d0 * t.d1);
    fbuf.resize(n_elem);
    if (t.kind == 0) {
      const double* src = h_imat_w13_.data() + (size_t)t.layer * n_expert_ * imat_hidden_;
      for (size_t i = 0; i < n_elem; ++i) fbuf[i] = (float)src[i];
    } else if (t.kind == 1) {
      const double* src = h_imat_w2_.data() + (size_t)t.layer * n_expert_ * imat_inter_full_;
      for (size_t i = 0; i < n_elem; ++i) fbuf[i] = (float)src[i];
    } else {
      const double* src = h_imat_cnt_.data() + (size_t)t.layer * n_expert_;
      for (size_t i = 0; i < n_elem; ++i) fbuf[i] = (float)src[i];
    }
    if (!wr(fbuf.data(), t.bytes)) { std::fclose(f); return false; }
    written += t.bytes;
  }
  std::fflush(f);
  std::fclose(f);
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    if (err) *err = "rename " + tmp + " -> " + path + " failed";
    return false;
  }
  return true;
}
