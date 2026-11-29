// affinity — CLI entry point: serve an OpenAI-compatible endpoint from a .aff model.
#include "build_stamp.h"
#include <mutex>

#include "engine/model.h"
#include "engine/instrument.h"
#include "engine/route_trace.h"
#include "engine/sampler.h"
#include "engine/tokenizer.h"
#ifdef AFF_WITH_HIP
#include "gpu/hip_common.h"
#include "gpu/digest.h"
#include "gpu/static_placement.h"
#include "gpu/dense_gpu.h"
#include "gpu/keepalive.h"
#endif
#include "server/server.h"
#include "engine/chat_encode.h"
#include "engine/prefix_cache.h"
#include "engine/cactus.h"
#include "engine/thinking_budget.h"
#include "engine/suffix_draft.h"
#include "vision/vit.h"

#include "ui/dashboard.h"
#include "ui/log.h"
#include <atomic>
#include <cstdarg>
#include <dirent.h>
#include <future>
#include <thread>
#include <random>
#include <cstdio>
#include <csignal>
#include <functional>
#include <unistd.h>
#include <sys/statvfs.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <string>
#include <string_view>

using namespace aff;

static volatile std::sig_atomic_t g_stop = 0;

// A line assembled from pieces, for the few places that build one in a loop. ui::out takes a whole
// line at a time — a dashboard pane cannot show half of one — so the loop builds a string instead of
// printing fragments.
static std::string sfmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static std::string sfmt(const char* f, ...) {
  char b[512];
  va_list ap;
  va_start(ap, f);
  const int n = std::vsnprintf(b, sizeof b, f, ap);
  va_end(ap);
  return n > 0 ? std::string(b, (size_t)std::min<int>(n, (int)sizeof b - 1)) : std::string();
}

// <｜end▁of▁sentence｜> in DeepSeek-V4-Flash's tokenizer, and eos_token_id in its config.json.
constexpr uint32_t kEosToken = 1;

// VmHWM, the high-water mark: the pool is populated in one pass and never shrinks, so the peak is
// the number that has to fit, not the resident set at any later moment. 0 if /proc is unreadable.
static double peak_rss_gib() {
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0.0;
  char line[256];
  double gib = 0.0;
  while (std::fgets(line, sizeof line, f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "VmHWM: %llu kB", &kb) == 1) { gib = (double)kb / 1048576.0; break; }
  }
  std::fclose(f);
  return gib;
}

// A path with its final extension removed, whatever that extension is. Not `rfind(".aff")`: the
// container is identified by its magic and not by its name, so a path reached through a symlink or
// a copy with another suffix loads fine — and then a companion path derived by stripping a literal
// ".aff" finds nothing at all, which reads as a checkpoint with no draft rather than as a name this
// code could not parse.
static std::string drop_ext(const std::string& p) {
  const size_t slash = p.find_last_of('/');
  const size_t dot = p.find_last_of('.');
  if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return p;
  return p.substr(0, dot);
}

// The phase breakdown's rows, in report order. ONE definition: the end-of-run table and the
// dashboard's timing pane both read it, and two copies drift the first time a phase is added.
static std::vector<std::pair<const char*, Model::PhaseProfile::Ph>>
phase_rows(const Model::PhaseProfile& p) {
  return {
    {"embed+hyper-conn", p.hyper}, {"attn projections", p.attn_proj},
    {"compressor", p.compressor},  {"lightning indexer", p.indexer},
    {"attention (softmax+AV)", p.attention}, {"attn out (inv rope, wo_a/b, hc)", p.attn_out},
    {"router (gate matvec+topk)", p.router},
    {"ffn dense (shared expert)", p.ffn_dense},
    // Named for the drain, not the top-k. Labelled "routing (host top-k)" this row reads as most
    // of a decode token and gets believed. The host top-k is a narrow argmax over a few tokens;
    // the number is batch_router_topk's hipStreamSynchronize, which cannot return until the
    // layer's whole device chain has — and that chain is mostly the hybrid tier streaming missing
    // experts over PCIe. The wait column beside it says so on every run.
    {"route + drain (waits for layer)", p.route}, {"expert dispatch (device)", p.dispatch},
    {"ffn routed experts", p.ffn_routed}, {"head (vocab)", p.head},
    // The draft, separate: a different model at a different batch size, and folding it into the
    // target's buckets makes both unreadable.
    {"dspark main_x + draft kv", p.draft_kv}, {"dspark attn (3 stages)", p.draft_attn},
    {"dspark ffn (3 stages)", p.draft_ffn}, {"dspark head + markov", p.draft_head},
    {"dspark block seed (emb h2d)", p.draft_seed},
    {"dspark router drain (3x d2h)", p.draft_route},
    {"dspark head epilogue (host)", p.draft_ep},
  };
}

#ifdef AFF_WITH_HIP
// ---- the VRAM ledger ----------------------------------------------------------------------------
//
// Per-card VRAM, priced by differencing the driver's own free-memory count across each load phase
// rather than by summing what the engine asked for. Those are different numbers: the allocator
// rounds, and the runtime takes a reserve of its own before the engine allocates anything.
//
// `report` prints an `unattributed` row on purpose. A residual folded into the rows that ARE
// counted stops being findable.
struct VramLedger {
  std::vector<std::pair<std::string, std::vector<double>>> rows;   // label -> per-card GiB
  std::vector<aff::VramSample> last, first;

  void begin() { last = first = aff::vram_sample(); }
  void mark(const char* label) {
    std::vector<aff::VramSample> now = aff::vram_sample();
    if (now.size() != last.size()) { last = now; return; }
    std::vector<double> d(now.size());
    for (size_t i = 0; i < now.size(); ++i) d[i] = (now[i].used_gib - last[i].used_gib) * 1024.0;
    // A phase that moved less than a MiB on every card does not earn a row.
    for (double v : d) if (v > 1.0 || v < -1.0) { rows.emplace_back(label, d); break; }
    last = now;
  }
  void report() const {
    const std::vector<aff::VramSample> now = aff::vram_sample();
    if (now.empty()) return;
    auto line = [&](const char* label, const std::vector<double>& mib) {
      std::string s = sfmt("  %-30s", label);
      for (double v : mib) s += sfmt("%10.0f", v);
      aff::ui::out("%s\n", s.c_str());
    };
    aff::ui::out("\nVRAM per card, MiB, measured by differencing the driver's free count per phase:\n");
    std::vector<double> sum(now.size(), 0.0);
    for (const auto& r : rows) {
      line(r.first.c_str(), r.second);
      for (size_t i = 0; i < r.second.size() && i < sum.size(); ++i) sum[i] += r.second[i];
    }
    // The runtime's context exists before the first sample, so no phase can be differenced
    // against it and it is named separately.
    std::vector<double> base(now.size()), gap(now.size()), used(now.size()), tot(now.size());
    for (size_t i = 0; i < now.size(); ++i) {
      base[i] = (i < first.size() ? first[i].used_gib : 0.0) * 1024.0;
      sum[i] += base[i];
      used[i] = now[i].used_gib * 1024.0;
      gap[i]  = used[i] - sum[i];
      tot[i]  = now[i].total_gib * 1024.0;
    }
    line("runtime, before any phase", base);
    line("unattributed", gap);
    line("= in use", used);
    line("  card total", tot);
  }
};
#endif

#ifdef AFF_WITH_HIP
// The prefix cache's view of the cards. It moves opaque rows and never learns the compress
// schedule, so these two are the whole of the coupling between it and the GPU.
static bool pc_save(void* ctx, uint8_t part, uint32_t layer, uint32_t rank, uint64_t row0,
                    uint64_t nrows, void* dst) {
  return ((DenseGpu*)ctx)->kv_part_save((DenseGpu::KvPart)part, layer, rank, row0, nrows, dst);
}
static bool pc_load(void* ctx, uint8_t part, uint32_t layer, uint32_t rank, uint64_t row0,
                    uint64_t nrows, const void* src) {
  return ((DenseGpu*)ctx)->kv_part_load((DenseGpu::KvPart)part, layer, rank, row0, nrows, src);
}
static bool pc_save_async(void* ctx, uint8_t part, uint32_t layer, uint32_t rank, uint64_t row0,
                          uint64_t nrows, void* dst) {
  return ((DenseGpu*)ctx)->kv_part_save_async((DenseGpu::KvPart)part, layer, rank, row0, nrows, dst);
}
static bool pc_load_async(void* ctx, uint8_t part, uint32_t layer, uint32_t rank, uint64_t row0,
                          uint64_t nrows, const void* src) {
  return ((DenseGpu*)ctx)->kv_part_load_async((DenseGpu::KvPart)part, layer, rank, row0, nrows, src);
}
static bool pc_sync_all(void* ctx) {
  return ((DenseGpu*)ctx)->kv_sync_all();
}
static bool pc_pin_host(void* /*ctx*/, void* ptr, uint64_t bytes) {
  return DenseGpu::pin_host(ptr, (size_t)bytes);
}
static void pc_unpin_host(void* /*ctx*/, void* ptr) {
  DenseGpu::unpin_host(ptr);
}
#endif

// `aff-profile`'s output: a magic, two dimensions, then n_layer*n_expert float32 layer-major. The
// dimensions are in the file rather than inferred from its length because the failure they prevent
// is silent — a profile of the wrong shape still ranks, just wrongly, and the run would look like a
// placement regression rather than a mistyped path. The reader checks the count against the
// container separately, so a profile fitted for another model is caught too.
static bool load_expert_profile(const std::string& path, std::vector<float>* out, std::string* err) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { *err = "cannot open"; return false; }
  struct { char magic[8]; uint32_t n_layer, n_expert; } h{};
  if (std::fread(&h, sizeof h, 1, f) != 1) { std::fclose(f); *err = "truncated header"; return false; }
  if (std::memcmp(h.magic, "affprof1", 8) != 0) {
    std::fclose(f); *err = "not a aff-profile file (bad magic)"; return false;
  }
  const size_t n = (size_t)h.n_layer * h.n_expert;
  if (!n) { std::fclose(f); *err = "zero-sized profile"; return false; }
  out->resize(n);
  const bool ok = std::fread(out->data(), sizeof(float), n, f) == n;
  std::fclose(f);
  if (!ok) { *err = "truncated body"; return false; }
  return true;
}

// `ToolBlockScanState` and `tool_block_close_end` live in `engine/chat_encode.h`.

// On RDNA4 (gfx12xx, e.g. gfx1201), ROCm/TheRock#9297 causes pending hipStreamWaitEvent calls
// on secondary hardware queues mapped to the same CP pipe as a busy queue to add ~10-17 us per
// small kernel launch. Limiting HIP to 1 normal hardware queue per priority keeps regular streams
// on one queue while CU-masked hipExtStreamCreateWithCUMask streams retain their dedicated queue.
static bool apply_gfx12_hw_queue_workaround() {
  if (std::getenv("GPU_MAX_HW_QUEUES") != nullptr) return false;
  if (const char* keep = std::getenv("AFF_KEEP_HW_QUEUES");
      keep && *keep && std::strcmp(keep, "0") != 0)
    return false;
  DIR* dir = ::opendir("/sys/class/kfd/kfd/topology/nodes");
  if (!dir) return false;
  bool is_gfx12 = false;
  while (struct dirent* ent = ::readdir(dir)) {
    if (ent->d_name[0] == '.') continue;
    char path[320];
    std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%s/properties", ent->d_name);
    if (std::FILE* f = std::fopen(path, "r")) {
      char line[256];
      while (std::fgets(line, sizeof line, f)) {
        unsigned long ver = 0;
        if (std::sscanf(line, "gfx_target_version %lu", &ver) == 1 &&
            ver >= 120000ul && ver < 121000ul) {
          is_gfx12 = true;
          break;
        }
      }
      std::fclose(f);
    }
    if (is_gfx12) break;
  }
  ::closedir(dir);
  if (!is_gfx12) return false;
  return ::setenv("GPU_MAX_HW_QUEUES", "1", 0) == 0;
}

int main(int argc, char** argv) {
  const bool gfx12_hq_applied = apply_gfx12_hw_queue_workaround();
  aff::print_build_stamp("affinity");
  if (gfx12_hq_applied)
    aff::ui::err("rocm/gfx12: set GPU_MAX_HW_QUEUES=1 (avoids ROCm/TheRock#9297 multi-queue wait "
                 "penalty; set GPU_MAX_HW_QUEUES or AFF_KEEP_HW_QUEUES=1 to override)\n");
  // dspark_path empty means "<model>.dspark.aff if present". Naming one explicitly makes a load
  // failure fatal: a run that asked for the draft and silently did not get it measures the wrong
  // thing while looking healthy.
  std::string model_path, tok_path, dspark_path, host = "127.0.0.1";
  // Off does NOT mean single-token decode — that path aborts on a preshuffled fp8 shard (see
  // no_ps in dense_gpu.hip), because the W8A8 GEMM is the only reader of that layout. It means the
  // same block verify at width 1: one token a cycle instead of 1+B, through the same code.
  //
  // The two arms are not bit-comparable and are not meant to be. The block head picks its kernel by
  // width, so width 1 takes the multi-x matvec and width B the GEMM, and they round differently; the
  // draft's VRAM is also expert residency the target does not get. Placement alone does not move the
  // text, but the head kernel does.
  //
  // The draft pays for its VRAM everywhere except an answer too short to amortise one block.
  // Acceptance is a property of the prompt, so a tok/s figure from any single prompt is not a speed
  // number for a code change — ms a cycle is. See bench/spec.sh.
  bool dspark_on = true;
  // Which tier the draft's experts live in. The draft has the same two tiers the target does, so
  // `ram` pools its slab and streams it over PCIe through the same GEMM, handing the VRAM to the
  // target's slab instead.
  //
  // `vram` by default because `ram` costs more a block than it saves. The residency it hands the
  // target is real, but the target already hits nearly everything it selects while a pooled draft
  // misses all of it, every block, so the bus gains less than it pays. The balance is a property of
  // a machine's PCIe-to-residency ratio rather than of the idea, so re-measure it before assuming
  // the default is right elsewhere.
  bool dspark_ram = false;
  uint32_t dspark_vram_experts = 0;
  uint16_t port = 8080;
  // Per card, and a CAP rather than a target: StaticPlacement::init takes min(this, free VRAM minus
  // a fixed reserve), so the default is deliberately larger than any card here and the free-VRAM
  // term is what binds. Lower it only to leave room for something else on the card.
  double gpu_budget_mib = 1048576.0;
  // Host RAM held for the experts that did not fit in VRAM. Negative sizes it from MemAvailable at
  // load; 0 disables the pool and reads the container's mapping instead. See engine/host_pool.h.
  double host_pool_mib = -1.0;
  // How much of MemAvailable the auto-sizer refuses to take.
  //
  // Every MiB of it is a MiB the expert pool does not get, and whatever the pool cannot hold falls
  // to the SSD tier and is re-read on each activation. It is not covering the engine's own
  // allocations — those are already resident when the pool is sized, so MemAvailable has excluded
  // them — it is deciding how much of the machine one process should take.
  //
  // ---- a floor, not a tax, and the SSD tier is why it is set this low --------------------------
  //
  // HostPool sizes its allocation by DEMAND — `n_pool = min(budget / stride, want.size())` — so
  // while the complement fits, lowering this frees nothing to anyone and costs nothing to anybody.
  // It binds in exactly one case: the complement does not fit, and then every MiB of it is experts
  // on disk.
  //
  // The cost of that is not proportional to the shortfall, which is what makes the knob sharp. A
  // layer holding even ONE addressless expert cannot use the device-built dispatch at all — a kernel
  // cannot read an expert off disk — so the whole layer reverts to the host build and the drain
  // behind it. A shortfall of a few tenths of one per cent of the expert set, spread thinly, can
  // therefore take half the engine's layer-dispatches off the device path.
  //
  // It trades against cold prefill, which is faster at a larger reserve: a smaller reserve is a
  // larger pool, and the pool has to be filled and registered before the first token. The default
  // buys the steady state at the cold start's expense.
  //
  // Raise --host-pool-reserve-mib on the command line for a machine that shares its RAM, and read
  // the pool's own line at startup — it prints the exact shortfall and the value that would close
  // it.
  double host_pool_reserve_mib = 1536.0;
  // VRAM a card the expert slab must leave alone; 0 derives it from the card.
  double gpu_headroom_mib = 0.0;
  // Per-card heartbeat interval, microseconds. Off by default: a clear win in the microbenchmark
  // and a small loss in the engine (gpu/keepalive.h). Kept because the balance tips if the CPU
  // expert share grows.
  double keepalive_us = 0.0;
  // How many GPUs to run across. 0 means every supported card the machine has, which is what a
  // dedicated box wants. Set it lower to leave cards for something else; HIP_VISIBLE_DEVICES is the
  // way to choose WHICH, since this only takes a prefix of what the runtime enumerates.
  //
  // One card is supported and runs the whole model on it, with no collective at all. It is not the
  // design point — what tensor parallel buys is dividing the dense weight read every token — and on
  // a card that cannot hold the experts it spills them to the host pool and the SSD tier.
  size_t kGpuCount = 0;
  // Positions the KV cache is sized for. 1M is the model's maximum and the default, and since the
  // cache became lazily backed it is very nearly free: --kv-size reserves address space, and only
  // --kv-commit below spends VRAM. Lowering it no longer buys residency.
  // Independent sequences the engine holds device state for. 1 is the historical engine.
  // --kv-size is PER SLOT, so N slots cost N times the KV: the budget is total positions.
  uint32_t kSlots = 1;
  uint64_t kMaxKvPositions = 1048576;
  // Positions the compressed cache is BACKED with at load. The rest of --kv-size is reserved
  // address space that costs no VRAM until the sequence reaches it, and the difference goes to the
  // expert slab: at the shipped 1M that is 621 more resident experts, worth 11.5% of decode cold
  // and 3.7% once the placement engine has converged.
  // Grown from the placement thread on a watermark, never on the dispatch path.
  uint64_t kKvCommitPositions = 65536;
  // How far ahead of the sequence the grower keeps the cache backed. Large enough that it fires
  // roughly once every 3700 blocks at decode's ~4.4 positions a block; small values exist so the
  // growth path can be exercised in a short run instead of only by a 65k-token prompt.
  uint64_t kKvMarginPositions = 16384;
  // A floor under the server's per-request generation budget, in tokens.
  //
  // `max_tokens` is the caller's, and the engine spends it on reasoning and answer together (see
  // the block above the budget). A reasoning turn that needs more than the caller allowed returns
  // finish_reason "length" with no answer at all, which is correct and is also useless to an
  // operator whose client hardcodes a small number it will not send. This raises such a request to
  // the floor; it never lowers one, and the context still bounds it. 0 honours the caller exactly.
  uint32_t max_tokens_floor = 256000;
  // The prefix cache. Off unless a directory is named, because it writes gigabytes and where it
  // writes them is not something to guess at.
  PrefixCache::Options pcache;
  // Hash the live attention state once the prompt is in, and print it. Two runs of the same
  // conversation must agree whether the state came from a prefill or from the store — that is the
  // one claim the whole design rests on, and nothing else can check it from outside.
  bool pcache_verify = false;
  std::string prompt;
  bool one_shot = false;
  int n_predict = 32;
  int dump_topk = 0;
  std::string token_list;
  // Ids that override the sampler, cycling if shorter than -n. A measurement tool: it makes decode
  // throughput a property of the code rather than of the continuation.
  std::string force_list;
  bool no_routed = false;
  bool ignore_eos = false;
  bool raw_completions = false;
  // One-shot sampling. Greedy by default because it is reproducible, but temperature 0 degenerates
  // and changes which experts route, so a throughput or acceptance figure should be taken at real
  // sampler settings with a fixed seed instead.
  SamplerConfig sample_cfg;
  sample_cfg.temperature = 0.0f;
  // Whether any of them was given, so that passing none leaves the decode on its argmax path
  // rather than on the sampler at temperature 0. The two agree on the token but not on the code
  // that picks it, and every recorded fingerprint here was taken on the former.
  bool sampling_set = false;
  std::string logits_out;
  bool kl_eval_mode = false;
  std::string kl_corpus_path;
  std::string kl_out_bin;
  // Oracle knobs, for tools/ref_forward.py: at the shipped index_topk the lightning indexer needs
  // ~2048 positions and all 43 layers before it engages. See Model::set_index_topk.
  uint32_t index_topk = 0, max_layers = 0, cand_topk_blocks = 0;
  const char* engram_file = nullptr;    // tools/v41/engram_prep.py output
  const char* engram_dir = nullptr;     // the checkpoint the 91.6-GiB-a-layer tables are mmapped from
  bool dump_tokens = false;
  // Tokens per batched-prefill chunk; 0 disables the batched path. Rounded up to a multiple of 128.
  //
  // Bigger amortises the routed-expert weights over more tokens, and costs VRAM twice: the dense
  // activation arena, and the routed arena that placement allocates before it sizes the expert
  // slabs. So the chunk trades prefill throughput against how many experts stay resident, and the
  // best value is the largest one whose complement still fits the host pool.
  // The default is the largest chunk whose complement still fit the host pool on the machine this
  // was tuned on; re-sweep it on a machine with a different VRAM-to-RAM split.
  uint32_t prefill_chunk = 1408;
  bool prefill_chunk_set = false;
  bool echo_prompt = true;
  // The live dashboard, on when stdout is a terminal and off when it is not. That condition is what
  // keeps a piped run byte-identical to what it has always been — every bench script parses these
  // streams, and a reworked banner is a harness reporting an empty column.
  aff::ui::UiMode ui_mode = aff::ui::UiMode::Auto;
#ifdef AFF_WITH_HIP
  // Placement. `heat` is the default, and by a wide margin on measurement. `static` decides at load
  // and adds nothing to any tick, which makes it the control arm rather than a configuration anyone
  // should run.
  PlacementEngineConfig pcfg;
  pcfg.strategy = PlacementEngineConfig::Strategy::Heat;
  if (const char* v = std::getenv("AFF_PLC_DECAY"); v && *v)
    pcfg.heat.decay = (float)std::strtod(v, nullptr);
  else
    pcfg.heat.decay = 0.98f;
  if (const char* v = std::getenv("AFF_PLC_MAX_BLOCK_CREDIT"); v && *v)
    pcfg.heat.max_block_credit = (uint32_t)std::strtoul(v, nullptr, 10);
  else
    pcfg.heat.max_block_credit = 0u;
  if (const char* v = std::getenv("AFF_PLC_COOLDOWN"); v && *v)
    pcfg.heat.cooldown_steps = (uint32_t)std::strtoul(v, nullptr, 10);
  else
    pcfg.heat.cooldown_steps = 0u;
  // Taken from the free VRAM left after the slabs rather than from residency, so turning the engine
  // on costs no hit rate. It also bounds how many transfers can be in flight, which is why it is not
  // larger.
  uint32_t placement_shadow = 32;
  bool placement_shadow_set = false;
  std::string route_trace_path;
  // Fitted by `aff-profile` from --route-trace records; overrides the container's imatrix-derived
  // profile for BOTH consumers. See AffReader::profile().
  std::string expert_profile_path;
  // Where the placement engine writes its learned heat plane at exit (and periodically while
  // serving), in the same `aff-profile` format `--expert-profile` reads. On the NEXT boot, when no
  // --expert-profile is given and this file exists, it is loaded back as the profile override AND
  // used to seed the engine, so a restart resumes from learned placement instead of all-zero. Empty
  // disables both directions. See StaticPlacement::save_heat_profile / seed_heat.
  std::string placement_save_path;
  // Interval between periodic saves while serving. The heat plane is ~60 KiB, so this is a cheap
  // fwrite; frequent enough that a kill -9 loses at most this much convergence, rare enough not to
  // touch the dispatch path meaningfully.
  uint32_t placement_save_secs = 30;
  // Repeat the prefill in-process and report the steady state. See the block that uses it.
  uint32_t prefill_reps = 1;
  // A second prompt to rotate in, so convergence is measured against a union rather than one set.
  std::string prefill_alt;
  std::string calibrate_tokens_path;
  uint32_t calibrate_chunk_size = 4096;
  uint32_t calibrate_max_chunks = 0;
  std::string imatrix_out_path;
  std::string imatrix_in_path;
  uint32_t imatrix_save_chunks = 100;
  bool vram_elastic = [] {
    const char* s = std::getenv("AFF_VRAM_ELASTIC");
    return s && *s && std::strcmp(s, "0") != 0;
  }();
  size_t vram_segment_mib = [] {
    const char* s = std::getenv("AFF_VRAM_SEGMENT_MIB");
    if (!s || !*s) return size_t{512};
    const unsigned long v = std::strtoul(s, nullptr, 10);
    return v ? (size_t)v : size_t{512};
  }();
#endif
  int default_effort = 75;
  int think_reply_reserve = 4096;
  if (const char* v = std::getenv("AFF_THINK_REPLY_RESERVE"))
    think_reply_reserve = std::max(0, std::atoi(v));
  int think_loop_repeats = 3;
  if (const char* v = std::getenv("AFF_THINK_LOOP_REPEATS"))
    think_loop_repeats = std::max(0, std::atoi(v));
  bool think_freeze_breaker = true;
  if (const char* v = std::getenv("AFF_THINK_FREEZE_BREAKER"))
    think_freeze_breaker = std::atoi(v) != 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "-m" || a == "--model") model_path = nxt();
    else if (a == "--tokenizer") tok_path = nxt();
    else if (a == "--host") host = nxt();
    else if (a == "--port") port = (uint16_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--max-tokens-floor") max_tokens_floor = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--default-effort") default_effort = std::max(1, std::min(100, std::atoi(nxt())));
    else if (a == "--thinking-reply-reserve") think_reply_reserve = std::max(0, std::atoi(nxt()));
    else if (a == "--thinking-loop-repeats") think_loop_repeats = std::max(0, std::atoi(nxt()));
    else if (a == "--thinking-freeze-breaker") think_freeze_breaker = std::atoi(nxt()) != 0;
    else if (a == "-p" || a == "--prompt") { prompt = nxt(); one_shot = true; }
    else if (a == "--temp") { sample_cfg.temperature = std::strtof(nxt(), nullptr); sampling_set = true; }
    else if (a == "--top-k") { sample_cfg.top_k = (uint32_t)std::strtoul(nxt(), nullptr, 10); sampling_set = true; }
    else if (a == "--top-p") { sample_cfg.top_p = std::strtof(nxt(), nullptr); sampling_set = true; }
    else if (a == "--min-p") { sample_cfg.min_p = std::strtof(nxt(), nullptr); sampling_set = true; }
    else if (a == "--repeat-penalty") { sample_cfg.repeat_penalty = std::strtof(nxt(), nullptr); sampling_set = true; }
    else if (a == "--repeat-last-n") { sample_cfg.repeat_last_n = (uint32_t)std::strtoul(nxt(), nullptr, 10); sampling_set = true; }
    else if (a == "--dry-delta") { sample_cfg.dry_delta = std::strtof(nxt(), nullptr); sampling_set = true; }
    else if (a == "--dry-ngram") { sample_cfg.dry_ngram = (uint32_t)std::strtoul(nxt(), nullptr, 10); sampling_set = true; }
    else if (a == "--dry-window") { sample_cfg.dry_window = (uint32_t)std::strtoul(nxt(), nullptr, 10); sampling_set = true; }
    else if (a == "--dry-min-repeats") { sample_cfg.dry_min_repeats = (uint32_t)std::strtoul(nxt(), nullptr, 10); sampling_set = true; }
    else if (a == "--seed") { sample_cfg.seed = std::strtoull(nxt(), nullptr, 10); sampling_set = true; }
    // ARG_MAX stops `-p "$(cat file)"` at a few hundred KiB — ~30K tokens, well short of what the
    // cache is sized for — so a deep-context prompt has to come from a file.
    else if (a == "--prompt-file") {
      const char* pf = nxt();
      std::FILE* f = std::fopen(pf, "rb");
      if (!f) { aff::ui::err("cannot open prompt file %s\n", pf); return 1; }
      std::string buf;
      char chunk[65536];
      size_t got;
      while ((got = std::fread(chunk, 1, sizeof chunk, f)) > 0) buf.append(chunk, got);
      std::fclose(f);
      prompt = buf;
      one_shot = true;
    }
    else if (a == "-n" || a == "--n-predict") n_predict = (int)std::strtol(nxt(), nullptr, 10);
    else if (a == "--dump-logits") dump_topk = (int)std::strtol(nxt(), nullptr, 10);
    else if (a == "--tokens") token_list = nxt();
    else if (a == "--force-tokens") force_list = nxt();
    else if (a == "--no-routed-experts") no_routed = true;
    else if (a == "--ignore-eos") ignore_eos = true;
    else if (a == "--raw-completions") raw_completions = true;
    else if (a == "--gpu-mib") gpu_budget_mib = std::strtod(nxt(), nullptr);
    else if (a == "--host-pool-mib") host_pool_mib = std::strtod(nxt(), nullptr);
    else if (a == "--dspark") {
      const std::string v = nxt();
      if (v == "on") dspark_on = true;
      else if (v == "off") dspark_on = false;
      else { aff::ui::err("unknown --dspark '%s' (want on or off; the container path is "
                          "--dspark-model)\n", v.c_str()); return 2; }
    }
    else if (a == "--dspark-model") dspark_path = nxt();
    else if (a == "--dspark-placement") {
      const std::string v = nxt();
      if (v == "ram") dspark_ram = true;
      else if (v == "vram") dspark_ram = false;
      else { aff::ui::err("unknown --dspark-placement '%s' (want ram or vram)\n", v.c_str());
             return 2; }
    }
    else if (a == "--dspark-vram-experts") dspark_vram_experts = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--host-pool-reserve-mib") host_pool_reserve_mib = std::strtod(nxt(), nullptr);
    else if (a == "--gpu-headroom-mib") gpu_headroom_mib = std::strtod(nxt(), nullptr);
    else if (a == "--keepalive-us") keepalive_us = std::strtod(nxt(), nullptr);
    else if (a == "--gpus") kGpuCount = (size_t)std::strtoull(nxt(), nullptr, 10);
    else if (a == "--slots") kSlots = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--kv-size") kMaxKvPositions = std::strtoull(nxt(), nullptr, 10);
    else if (a == "--kv-commit") kKvCommitPositions = std::strtoull(nxt(), nullptr, 10);
    else if (a == "--kv-margin") kKvMarginPositions = std::strtoull(nxt(), nullptr, 10);
    else if (a == "--prefix-cache-dir") pcache.dir = nxt();
    else if (a == "--prefix-cache-gib")
      pcache.budget_bytes = (uint64_t)(std::strtod(nxt(), nullptr) * 1073741824.0);
    else if (a == "--prefix-cache-block")
      pcache.block_tokens = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--persistent-prefix-cache") pcache.persistent = true;
    else if (a == "--prefix-cache-verify") pcache_verify = true;
    else if (a == "--logits-out") logits_out = nxt();
    else if (a == "--kl-eval") {
      kl_corpus_path = nxt();
      kl_out_bin = nxt();
      kl_eval_mode = true;
      one_shot = true;
    }
    else if (a == "--engram") engram_file = nxt();
    else if (a == "--engram-tables") engram_dir = nxt();
    else if (a == "--index-topk") index_topk = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--candidate-topk-blocks")
      cand_topk_blocks = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--max-layers") max_layers = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--dump-tokens") dump_tokens = true;
    else if (a == "--no-echo") echo_prompt = false;
    else if (a == "--ui") {
      std::string uerr;
      if (!aff::ui::parse_ui_mode(nxt(), &ui_mode, &uerr)) {
        std::fprintf(stderr, "error: %s\n", uerr.c_str());
        return 2;
      }
    }
    else if (a == "--prefill-chunk-size") {
      const unsigned long req = std::strtoul(nxt(), nullptr, 10);
      if (req > 8192ul) {
        aff::ui::err("warning: --prefill-chunk-size %lu clamped to 8192 (64 KiB moe_plan LDS limit)\n",
                     req);
        prefill_chunk = 8192u;
      } else {
        prefill_chunk = (uint32_t)req;
      }
      prefill_chunk_set = true;
    }
    else if (a == "--pin-numa0") {
      const char* v = nxt();
      ::setenv("AFF_PIN_NUMA0", (v && *v && std::strcmp(v, "0") != 0) ? "1" : "0", 1);
    }
#ifdef AFF_WITH_HIP
    // One accessor per flag, each parsing its value rather than testing for presence: a flag an A/B
    // sets on both sides has to be read the same way by everything that consults it.
    else if (a == "--placement-strategy") {
      const std::string v = nxt();
      if (v == "static") pcfg.strategy = PlacementEngineConfig::Strategy::Static;
      else if (v == "heat") pcfg.strategy = PlacementEngineConfig::Strategy::Heat;
      else if (v == "demand") pcfg.strategy = PlacementEngineConfig::Strategy::Demand;
      else { aff::ui::err("unknown --placement-strategy '%s' (want static, heat or "
                          "demand)\n", v.c_str()); return 2; }
    }
    else if (a == "--placement-moves") pcfg.moves_per_tick = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--placement-decay") pcfg.heat.decay = (float)std::strtod(nxt(), nullptr);
    else if (a == "--placement-hysteresis") pcfg.heat.hysteresis = (float)std::strtod(nxt(), nullptr);
    else if (a == "--placement-min-gain") pcfg.heat.min_gain = (float)std::strtod(nxt(), nullptr);
    else if (a == "--placement-shadow") {
      placement_shadow = (uint32_t)std::strtoul(nxt(), nullptr, 10);
      placement_shadow_set = true;
    }
    else if (a == "--placement-lead") pcfg.max_lead_blocks = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--route-trace") route_trace_path = nxt();
    else if (a == "--expert-profile") expert_profile_path = nxt();
    else if (a == "--placement-save") placement_save_path = nxt();
    else if (a == "--placement-save-secs") placement_save_secs = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--prefill-reps") prefill_reps = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--prefill-alt") prefill_alt = nxt();
    else if (a == "--calibrate-tokens") calibrate_tokens_path = nxt();
    else if (a == "--calibrate-chunk-size") calibrate_chunk_size = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--calibrate-max-chunks") calibrate_max_chunks = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--imatrix-out") imatrix_out_path = nxt();
    else if (a == "--imatrix-in") imatrix_in_path = nxt();
    else if (a == "--imatrix-save-chunks") imatrix_save_chunks = (uint32_t)std::strtoul(nxt(), nullptr, 10);
    else if (a == "--vram-elastic") vram_elastic = true;
    else if (a == "--vram-segment-mib") vram_segment_mib = (size_t)std::strtoul(nxt(), nullptr, 10);
#endif
    else if (a == "-h" || a == "--help") {
      aff::ui::out(
        "affinity — hybrid CPU+GPU MoE inference\n"
        "\n"
        "Model and memory\n"
        "  -m, --model FILE            .aff model container (required)\n"
        "      --tokenizer FILE        tokenizer.json\n"
        "      --raw-completions       raw text /v1/completions with ignore_eos and cache usage\n"
        "      --dspark on|off         speculative decode via the DSpark draft (default on). Off\n"
        "                              runs the same block verify one token wide and does not load\n"
        "                              the draft, handing its VRAM back to the routed experts. The\n"
        "                              arms differ in residency and in head kernel, so the text\n"
        "                              moves between them.\n"
        "      --dspark-model FILE     draft container (default <model>.dspark.aff)\n"
        "      --dspark-placement T    where the draft's experts live: vram (default) or ram. `ram`\n"
        "                              pools the slab and streams it over PCIe through the same GEMM\n"
        "                              the target's non-resident experts use, handing the VRAM to\n"
        "                              the target's slab. It is a trade, not a saving: the draft\n"
        "                              reads its experts several times a block, so what it streams\n"
        "                              can cost more than the VRAM it hands back.\n"
        "      --dspark-vram-experts N keep N draft experts in VRAM (0 = all under vram) and pool the\n"
        "                              remainder in host RAM.\n"
        "      --gpu-mib M             cap on VRAM per card for the expert slabs. The default is\n"
        "                              larger than any card, so free VRAM is what binds; lower it\n"
        "                              only to leave room for something else on the card.\n"
        "      --host-pool-mib M       RAM held for the non-VRAM experts; 0 disables the pool and\n"
        "                              reads the mapping instead (default: from MemAvailable)\n"
        "      --gpu-headroom-mib M    VRAM a card the expert slab leaves alone; 0 (default)\n"
        "                              derives it from the card. Too small and the slab's own\n"
        "                              allocation fails -- free VRAM and one contiguous block of\n"
        "                              that size are not the same quantity.\n"
        "      --host-pool-reserve-mib M  RAM left free when auto-sizing (default 1536). Every\n"
        "                              MiB of it is a MiB the expert pool does not get, and what\n"
        "                              does not fit the pool falls to the SSD tier. Raise it to\n"
        "                              share the machine with other work.\n"
        "                              A layer holding even one expert on the SSD tier reverts to\n"
        "                              the HOST dispatch and the drain behind it, so a small\n"
        "                              shortfall can cost a large share of the device-built\n"
        "                              dispatch. The pool says how short it is at load.\n"
        "      --gpus N                GPUs to run across (default 0 = every supported card).\n"
        "                              HIP_VISIBLE_DEVICES chooses WHICH; this takes a prefix.\n"
        "      --kv-size N             KV cache positions (default 1048576, the model's maximum).\n"
        "                              Address space, not VRAM — the cache is backed lazily, so\n"
        "                              lowering this does not buy residency. --kv-commit does.\n"
        "      --slots N               independent sequences to hold device state for (default 1).\n"
        "                              --kv-size is PER SLOT, so N slots cost N times the KV and\n"
        "                              the budget is TOTAL positions: 4 slots of 128K costs what\n"
        "                              one slot of 512K does. Above 1 requires --kv-commit ==\n"
        "                              --kv-size (a slot is fully backed; the grower is per-\n"
        "                              sequence and does not run).\n"
        "      --kv-commit N           positions BACKED with VRAM at load (default 65536). The\n"
        "                              rest of --kv-size costs no VRAM until the sequence reaches\n"
        "                              it, and the difference goes to the expert slab: 621 more\n"
        "                              resident experts, worth 11.5%% of decode cold and 3.7%%\n"
        "                              once placement has converged.\n"
        "      --kv-margin N           positions the grower keeps backed ahead of the sequence\n"
        "                              (default 16384). It runs on its own thread, never on the\n"
        "                              dispatch path.\n"
        "\n"
        "Prefix cache\n"
        "      --prefix-cache-dir D    keep the attention state for served prefixes under D, on the\n"
        "                              SSD. Off unless given. An agent session re-sends its whole\n"
        "                              transcript every turn, and without this the engine re-prefills\n"
        "                              every earlier turn every time. D must be on a filesystem that\n"
        "                              supports O_DIRECT.\n"
        "      --prefix-cache-gib N    how much of D to use. The default sizes itself from the free\n"
        "                              space on D and caps at 64. Blocks are shared between\n"
        "                              conversations; checkpoints are not, and take a quarter.\n"
        "      --prefix-cache-block N  tokens a block (default 512). Must divide evenly by the\n"
        "                              largest compress ratio. Larger reads faster and shares less.\n"
        "      --persistent-prefix-cache\n"
        "                              keep the store across restarts. Without it the files are\n"
        "                              unlinked at startup and the space returns when the process\n"
        "                              exits, however it exits. NOTE that a persistent store holds\n"
        "                              conversation content on disk, unencrypted, until it is\n"
        "                              evicted.\n"
        "      --prefix-cache-verify   print a hash of the attention state once each prompt is in.\n"
        "                              Two runs of the same conversation must print the same hash\n"
        "                              whether the state was prefilled or restored. Reads the whole\n"
        "                              live cache off the cards, so it is a check and not a mode to\n"
        "                              serve in.\n"
        "\n"
        "Serving\n"
        "      --host ADDR             bind address (default 127.0.0.1)\n"
        "      --port N                bind port (default 8080)\n"
        "      --max-tokens-floor N    raise a request's max_tokens to at least N (default\n"
        "                              256000, 0 honours the caller). Reasoning and answer share\n"
        "                              one budget, so a client that hardcodes a small max_tokens\n"
        "                              gets a truncated reasoning block and no answer.\n"
        "      --thinking-reply-reserve N\n"
        "                              tokens reserved for the final reply before force-closing\n"
        "                              </think> (default 4096, env AFF_THINK_REPLY_RESERVE; 0 off)\n"
        "      --thinking-loop-repeats N\n"
        "                              force-close </think> after N repeats of a 64-tok span\n"
        "                              (default 3, env AFF_THINK_LOOP_REPEATS; 0 off)\n"
        "      --thinking-freeze-breaker 0|1\n"
        "                              close </think> on low-diversity newline churn after 512\n"
        "                              thinking tokens (default 1, env AFF_THINK_FREEZE_BREAKER)\n"
        "\n"
        "One-shot generation\n"
        "  -p, --prompt TEXT           generate once to stdout instead of serving\n"
        "      --prompt-file F         read the prompt from F; needed past ~30K tokens, where\n"
        "                              -p \"$(cat F)\" dies on ARG_MAX\n"
        "  -n, --n-predict N           tokens to generate (default 32)\n"
        "      --ignore-eos            keep generating past EOS, so -n N really is N tokens\n"
        "      --no-echo               do not echo the prompt\n"
        "      --ui auto|dash|plain    the live dashboard: devices, throughput, acceptance, the\n"
        "                              expert plane and where the time goes, redrawn in place.\n"
        "                              `auto` draws it when stdout is a terminal and prints the\n"
        "                              ordinary line output when it is not, so a piped or scripted\n"
        "                              run is unchanged. `dash` fails rather than downgrade.\n"
        "                              Keys: 1-4 or tab switch the lower pane, q stops after the\n"
        "                              current block.\n"
        "      --temp F                sampling temperature (default 0, greedy). Greedy is\n"
        "                              reproducible but degenerates, and it changes which experts\n"
        "                              route — take throughput and acceptance figures at real\n"
        "                              settings with --seed instead.\n"
        "      --top-k N               keep only the N highest-probability tokens (0 = off)\n"
        "      --top-p F               nucleus sampling threshold (default 1.0)\n"
        "      --min-p F               keep tokens scoring at least F times the top (default 0)\n"
        "      --seed N                RNG seed. Reproducible only under --placement-strategy\n"
        "                              static: the mover changes residency, and residency sets the\n"
        "                              summation order.\n"
        "\n"
        "Performance\n"
        "      --prefill-chunk-size N  tokens per batched prefill chunk (auto up to 8192, max 8192, 0 = off),\n"
        "                              rounded up to a multiple of 128. Bigger amortises the\n"
        "                              routed experts further but leaves fewer of them resident.\n"
        "      --placement-strategy S  routed-expert placement: heat (default; LFU with decay,\n"
        "                              promotes the hottest pooled expert), demand (promotes one\n"
        "                              the dispatch just streamed) or static (nothing moves, the\n"
        "                              control arm). Demand cuts misses a dispatch but spends more\n"
        "                              link doing it: a swap costs two shards and a miss costs one.\n"
        "      --placement-moves N     swaps started per layer dispatch (default 8; above 8 the\n"
        "                              guard binds before the budget does)\n"
        "      --placement-decay F     heat decay per dispatch (default 0.98, env AFF_PLC_DECAY)\n"
        "      --placement-hysteresis F  promote only at this heat ratio (default 1.25)\n"
        "      --placement-min-gain F  ...and by at least this many activations (default 1.5).\n"
        "                              Link traffic is U-shaped in this and the default is near the\n"
        "                              bottom; raising it moves more bytes, not fewer.\n"
        "      --placement-lead N      hold the host within N layer dispatches of the cards\n"
        "                              (default 2; 0 = unbounded). A freed slot returns to the free\n"
        "                              list only when its quarantine event signals, and that event\n"
        "                              is on the compute stream — so an unbounded lead means the\n"
        "                              mover runs out of slots to move into and issues a quarter of\n"
        "                              what it should. Worth 2.6-28.6%% of decode. Decode only.\n"
        "      --placement-shadow N    spare slab slots for in-flight promotions (default 32),\n"
        "                              taken from free VRAM rather than from residency\n"
        "      --keepalive-us U        per-card heartbeat interval; 0 = off (default). See\n"
        "                              src/gpu/keepalive.h\n"
        "      --pin-numa0 0|1         pin dispatch/HTTP/worker threads to NUMA node 0 when the\n"
        "                              allowed CPU mask intersects node 0 (default 1, env\n"
        "                              AFF_PIN_NUMA0)\n"
        "      --vram-elastic          allocate expert slabs in VirtualSpan segments for POST /v1/vram\n"
        "                              hot resize (requires full host pool, env AFF_VRAM_ELASTIC=1)\n"
        "      --vram-segment-mib N    segment size in MiB for --vram-elastic (min 64, default 512)\n"
        "\n"
        "Diagnostics\n"
        "      --prefill-reps N        re-run the prefill N times in ONE process and report the\n"
        "                              median and spread, discarding the first as warm-up. Timing\n"
        "                              one prefill behind the cold load folds the load's own\n"
        "                              variance into the result; this takes the load out.\n"
        "                              THE PLACEMENT ENGINE CONVERGES ACROSS REPS, so a\n"
        "                              one-prefill-per-process number is a COLD-placement number\n"
        "                              and understates a long-lived server. Quote the plateau.\n"
        "                              Prints a logits checksum per rep: constant under\n"
        "                              --placement-strategy static (the reset is complete), and\n"
        "                              drifting under heat (the mover is working).\n"
        "      --prefill-alt FILE      rotate a second prompt through --prefill-reps, so\n"
        "                              convergence is measured against a union of two expert sets\n"
        "                              rather than the single set one prompt converges onto.\n"
        "      --route-trace FILE      record every layer dispatch: the router's selection and the\n"
        "                              experts placement had to stream. Off the hot path, ~1 MB per\n"
        "                              512 tokens. The record format is documented at the top of\n"
        "                              src/engine/route_trace.h.\n"
        "                              Forces the HOST-built dispatch, since it records host-side\n"
        "                              facts, so its tok/s is not the shipping rate.\n"
        "      --expert-profile FILE   use this expert-popularity profile instead of the\n"
        "                              container's, for both the VRAM slab and the host pool.\n"
        "                              A magic, two dimensions, then n_layer*n_expert float32,\n"
        "                              layer-major. The container's own is derived from the\n"
        "                              imatrix, which ranks weights by importance rather than by\n"
        "                              how often the router picks them.\n"
        "      --placement-save FILE   persist the placement engine's learned heat plane to FILE (the\n"
        "                              same aff-profile format) periodically while serving and at\n"
        "                              exit. On the next boot, if no --expert-profile is given and\n"
        "                              FILE exists, it is loaded back as the profile AND seeds the\n"
        "                              engine, so a restart resumes learned placement instead of\n"
        "                              re-learning from zero. See --placement-save-secs.\n"
        "      --placement-save-secs N seconds between periodic saves while serving (default 30)\n"
        "      --dump-logits K         print the top-K logits after --tokens and exit\n"
        "      --tokens a,b,c          explicit token ids for --dump-logits\n"
        "      --logits-out FILE       also write the full float32 logit vector\n"
        "      --dump-tokens           print the token ids for -p and exit (feeds --tokens)\n"
        "      --force-tokens a,b,c    decode these ids instead of the sampler's, cycling as\n"
        "                              needed. Decode speed depends on which experts each token\n"
        "                              routes to, so two builds that generate different text report\n"
        "                              different tok/s for reasons unrelated to either.\n"
        "      --no-routed-experts     zero the routed experts to isolate the dense path. THE\n"
        "                              OUTPUT IS NOT THE MODEL'S — most of the FFN is gone.\n"
        "      --candidate-topk-blocks B  override the candidate pre-filter's block budget. Oracle\n"
        "                              use only, and the same reason as --index-topk: the shipped\n"
        "                              2048 blocks of 8 keep EVERY block below 16,384 compressed\n"
        "                              positions, so nothing short enough to iterate on exercises\n"
        "                              level two at all. Lowering it moves the same code path into\n"
        "                              range. 0 leaves the container's value alone.\n"
        "      --engram FILE           the n-gram hash constants, from tools/v41/engram_prep.py.\n"
        "      --engram-tables DIR     the checkpoint whose shards hold the tables (91.6 GiB a\n"
        "                              layer, mmapped and demand-paged, never read whole).\n"
        "                              Both are needed together; without them a V4.1 model runs\n"
        "                              with layers 1 and 14 contributing nothing, which is not the\n"
        "                              released model.\n"
        "      --index-topk K          override the indexer's top-k. Oracle use only: the shipped\n"
        "                              512 needs ~2048 positions before the indexer engages, which\n"
        "                              no numpy reference reaches. Pass the same K to\n"
        "                              ref_forward.py --index-topk or the comparison is meaningless.\n"
        "      --max-layers N          stop after N layers; pairs with ref_forward.py --layers.\n"
        "                              THE OUTPUT IS NOT THE MODEL'S — a truncated network is\n"
        "                              fluent and wrong.\n"
        "\n"
        "Environment\n"
        "      AFF_PROFILE=1           print the per-phase breakdown for prefill and decode\n"
        "      AFF_BLOCK=1             print the host blocking table alone, without AFF_PROFILE's\n"
        "                              readback (which would force the drain it measures)\n"
        "      AFF_FORCE_RESIDENT=1    restrict routing to VRAM-resident experts. The output is\n"
        "                              wrong on purpose; this measures the all-resident ceiling.\n"
        "      AFF_TRACE=dense[,events][,deep][,sync][,evsync]  per-entry-point device timing\n"
        "      AFF_MOVER_DUP=K         re-issue each mover shard copy K times (default 1). Same\n"
        "                              placement decisions and same text, K times the mover's link\n"
        "                              bytes — which is how what a move costs gets measured\n"
        "                              without changing what the engine decides.\n"
        "      AFF_MOVER_DUP_DIR=both|h2d|d2h   which direction AFF_MOVER_DUP duplicates (default\n"
        "                              both). Promotions read host RAM, demotions write it;\n"
        "                              duplicating both at once measures their sum and cannot say\n"
        "                              whether the two directions share one PCIe budget.\n"
        "      AFF_LOGICAL_RANKS=N     run N tensor-parallel ranks over however many cards are\n"
        "                              present, dealt round-robin. A CORRECTNESS harness for\n"
        "                              rank counts the machine cannot supply — the ranks then\n"
        "                              share a card, so timings from it mean nothing, and each\n"
        "                              still pays its own VRAM. Needs GPU_MAX_HW_QUEUES above\n"
        "                              the ranks-per-card, or the collective deadlocks.\n"
        "      AFF_XRANK_INJECT=N      perturb one rank's cross-rank digest at sample N, so the\n"
        "                              check that compares the two cards against each other can be\n"
        "                              shown to fire. A check reporting zero checks is a failed\n"
        "                              check.\n"
        "      AFF_PIN_NUMA0=0|1       pin dispatch/HTTP/worker threads to NUMA node 0 (default 1)\n"
        "      AFF_ENGRAM_ASYNC_DEC=0|1  overlap tail Engram layer gathers on decode blocks\n"
        "                              (live >= 1) during layers 0..13 GPU execution (default 1)\n"
        "\n"
        "Serves /v1/chat/completions, /v1/completions and /v1/models.\n");
      return 0;
    }
    // Anything unrecognised is fatal. Silently ignoring it means a mistyped flag runs the default
    // and says nothing, which in an A/B measures one arm twice.
    else {
      aff::ui::err("error: unrecognised argument '%s'. Try --help.\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty()) { aff::ui::err("error: -m/--model is required\n"); return 2; }
  (void)aff::pin_thread_numa0();

  std::string err;
  // Before the model, because it needs nothing but the tokenizer and the container is 101 GiB.
  if (dump_tokens) {
    Tokenizer t;
    if (!t.load(tok_path, &err)) { aff::ui::err("tokenizer: %s\n", err.c_str()); return 1; }
    const std::vector<uint32_t> ids = t.encode(prompt, true);
    std::string csv;
    for (size_t i = 0; i < ids.size(); ++i) csv += sfmt("%s%u", i ? "," : "", ids[i]);
    aff::ui::out("%s\n", csv.c_str());
    return 0;
  }
  Model model;
  if (index_topk) model.set_index_topk(index_topk);
  if (cand_topk_blocks) model.set_candidate_topk_blocks(cand_topk_blocks);
  // Before load(), which registers the q*k product per engram layer.
  if (engram_file || engram_dir) {
    if (!engram_file || !engram_dir) {
      aff::ui::err("fatal: --engram and --engram-tables go together\n");
      return 1;
    }
    std::string eerr;
    if (!model.set_engram(engram_file, engram_dir, &eerr)) {
      aff::ui::err("fatal: engram: %s\n", eerr.c_str());
      return 1;
    }
    aff::ui::out("engram: %s, tables %.1f GiB mmapped from %s\n", engram_file,
                 (double)model.engram_bytes() / (1024.0 * 1024 * 1024), engram_dir);
  }
  if (max_layers) model.set_max_layers(max_layers);

  aff::ViT vit;
  std::string vision_dir = engram_dir ? engram_dir : "";
  if (vision_dir.empty() && !tok_path.empty()) {
    std::string tp = tok_path;
    size_t slash = tp.find_last_of("/\\");
    if (slash != std::string::npos) vision_dir = tp.substr(0, slash);
  }
  if (!vision_dir.empty()) {
    std::string verr;
    if (vit.load(vision_dir, &verr)) {
      aff::ui::out("vision: DeepSeek ViT loaded from %s (32 layers, BF16)\n", vision_dir.c_str());
    } else {
      aff::ui::out("vision: ViT not enabled (%s)\n", verr.c_str());
    }
  }
#ifdef AFF_WITH_HIP
  // Dense goes to VRAM first; placement sizes the expert slabs from what is left. Reversed,
  // placement claims nearly all of it and every dense tensor falls back to the CPU.
  DenseGpu dense_gpu;
  // The devices backing ranks 0..n-1, resolved by dense_gpu.init and handed to both
  // StaticPlacements so every tier agrees on which card a rank is.
  std::vector<int> rank_plan;
  PrefixCache prefix_cache;
  // Kept past the setup block because --prefix-cache-verify hashes exactly these, in this order.
  std::vector<KvRegion> pcache_regions;
  VramLedger vram;
  {
    std::string derr;
    // Bounds for the staging buffers: the widest dense row (vocab) and the widest input (8*o_lora).
    // The ledger's baseline is taken BEFORE this: hipMalloc here is the first thing that brings up
    // a device context, and the context is hundreds of MiB that belongs to no phase.
    vram.begin();
    if (dense_gpu.init(129280 + 4096, 32768, &derr, kGpuCount)) {
      model.set_dense_ops(dense_gpu.ops());
      // Placement's slabs must land on the cards the dense ranks read from, in the same order. It
      // would otherwise enumerate for itself, which agrees only as long as nothing has capped or
      // reordered the plan. Both StaticPlacements are declared further down, so the plan is carried
      // to them rather than applied here.
      rank_plan.resize(dense_gpu.ranks());
      for (size_t r = 0; r < rank_plan.size(); ++r) rank_plan[r] = dense_gpu.device(r);
      // ---- WHERE THE RANK COUNT ACTUALLY STOPS -----------------------------------------------
      //
      // Past two cards the engine runs to completion and emits DEGENERATE TEXT — a handful of tokens
      // repeated. It is not the expert split, which is checked byte-for-byte and arithmetically at
      // four ways by tests/test_expert_shard.hip; not the collective, which is bit-identical across
      // ranks at 1, 3, 4 and 8; not the flash kernel, which matches its reference at every per-card
      // head count; and not numerical drift, which is LARGER between one card and two — both of
      // which are correct — than between two and four. The cause is not known.
      //
      // Refused here rather than left to be found in the output, because fluent-and-wrong is the
      // failure mode this project can least afford.
      const char* allow = std::getenv("AFF_ALLOW_NRANK");
      if (dense_gpu.ranks() > 2 && !(allow && *allow && *allow != '0')) {
        aff::ui::err("fatal: %zu GPUs were found and this engine supports 1 or 2. The rank count is "
                     "a runtime value throughout, and the expert split, the collective and "
                     "attention are all tested past two — but the engine as a whole emits "
                     "degenerate text at more than two ranks and the cause is not yet known.\n"
                     "Use --gpus 2 (or --gpus 1), or HIP_VISIBLE_DEVICES to choose which.\n"
                     "AFF_ALLOW_NRANK=1 runs it anyway, for working ON the fault. The output is "
                     "wrong; nothing measured under it means anything.\n",
                     dense_gpu.ranks());
        return 1;
      }
      aff::ui::out("tensor parallel across %zu GPU%s\n", dense_gpu.ranks(),
                   dense_gpu.ranks() == 1 ? "" : "s");
    } else {
      // Fatal, not a warning. Without the dense path the whole forward pass falls to the CPU
      // reference, which is orders of magnitude slower — it looks like a working engine having a
      // bad day rather than a configuration that cannot work. Say what was found and stop.
      aff::ui::err("fatal: %s\n", derr.c_str());
      aff::ui::err("Check `rocminfo | grep gfx` against the architecture this binary was built "
                   "for.\n");
      return 1;
    }
    vram.mark("hip context + staging");
  }
#endif

  // ---- the live view ---------------------------------------------------------------------------
  //
  // Started here and not earlier: the cards' PCI addresses are what the sysfs probe resolves its
  // nodes from, and asking for them before the runtime has a context would take the VRAM ledger's
  // baseline with it. Nothing prints between the context coming up and this point.
  //
  // From here on every banner goes through ui::log, which draws it into the console pane while the
  // dashboard is up and prints exactly the bytes it always did when it is not.
  aff::ui::Dashboard& dash = aff::ui::dashboard();
#ifdef AFF_WITH_HIP
  for (const GpuDeviceDesc& g : gpu_devices())
    dash.add_device({g.name, g.bus_id, g.arch, g.cus, g.vram_total_gib});
#endif
  if (!dash.start(ui_mode) && ui_mode == aff::ui::UiMode::Dash) {
    // Not a silent downgrade. A flag that quietly does nothing is indistinguishable from one that
    // worked, which is the failure this project has spent the most time on.
    std::fprintf(stderr, "error: --ui dash needs stdout to be a terminal.\n");
    return 2;
  }
  // Every fatal path out of main is a `return`, and there are dozens. One guard rather than a
  // teardown at each: without it a configuration error prints into a pane that is then destroyed
  // with the alternate screen, and the operator gets a restored terminal, a non-zero status and no
  // reason. Idempotent, so the ordinary path's explicit stop() before the summary still wins.
  // Joined before anything it touches is destroyed. It maps VRAM on its own schedule, so leaving
  // it running into teardown is a use-after-free with a driver call in it.
  struct GrowGuard {
    aff::DenseGpu* g;
    ~GrowGuard() { if (g) g->kv_autogrow_stop(); }
  };
  struct DashGuard {
    ~DashGuard() { aff::ui::dashboard().stop(); }
  } dash_guard;
  GrowGuard grow_guard{nullptr};
  dash.stage(aff::ui::Stage::LoadDense, "dense weights");
  if (!model.load(model_path, &err)) { aff::ui::err("load: %s\n", err.c_str()); return 1; }
#ifdef AFF_WITH_HIP
  vram.mark("dense weights");
#endif
  const ModelConfig& c = model.config();
  aff::ui::out("model: %u layers, %u experts (top-%u), hidden %u, vocab %u\n",
              c.n_layer, c.n_expert, c.n_expert_used, c.n_embd, c.vocab);
  {
    // The geometry never changes after this, so the header reads it once.
    const std::string stem = model_path.substr(model_path.find_last_of('/') + 1);
    dash.bus().publish_sync([&](aff::ui::Snapshot& w) {
      w.model = drop_ext(stem);
      w.n_layer = c.n_layer;
      w.n_expert = c.n_expert;
      w.top_k = c.n_expert_used;
      w.n_embd = c.n_embd;
      w.vocab = c.vocab;
      w.spec_width = dspark_on ? c.dspark_block : 0u;
      w.experts_total = (uint64_t)c.n_layer * c.n_expert;
      const AffReader& r = model.reader();
      if (r.layer_count()) w.quant = quant_name((AffQuant)r.layer(0).gate.quant);
#ifdef AFF_WITH_HIP
      w.ranks = (uint32_t)dense_gpu.ranks();
#endif
    });
  }

  // Required whenever the checkpoint declares one, with no fallback path. A draft that failed to
  // bind does not crash — it emits ids that are never accepted, so decode still produces correct
  // text at roughly its old speed, and the only symptom is a number reading "speculation does not
  // pay on this model". That is indistinguishable from a real result. Exiting keeps it distinct.
  if (c.dspark_block && dspark_on) {
    const std::string dsp = dspark_path.empty()
        ? drop_ext(model_path) + ".dspark.aff" : dspark_path;
    std::string derr;
    if (!model.load_dspark(dsp, &derr)) {
      aff::ui::err("dspark: %s\n       (%s)\n"
                           "       the checkpoint declares dspark_block_size=%u, so the draft is\n"
                           "       required. Write it with:\n"
                           "         aff-quantize --src <ckpt> --out %s --dspark --codebook %s\n",
                   derr.c_str(), dsp.c_str(), c.dspark_block, dsp.c_str(), model_path.c_str());
      return 1;
    }
    const DsparkWeights& d = model.dspark();
    std::string taps;
    for (int32_t t : c.dspark_taps) taps += sfmt(" %d", t);
    aff::ui::out("dspark: %zu stages, block %u, taps%s, %.2f GiB\n", d.stage.size(),
                 c.dspark_block, taps.c_str(), model.dspark_bytes() / 1073741824.0);
    // Enable the confidence head when adaptive width (default on) or explicit confidence gating is
    // active. AFF_ADAPTIVE_WIDTH=0 and AFF_SPEC_CONF_T=0 without AFF_SPEC_CONF_DEBUG skips the
    // scoring kernel and its readback entirely.
    {
      const char* ct = std::getenv("AFF_SPEC_CONF_T");
      const char* aw = std::getenv("AFF_ADAPTIVE_WIDTH");
      const bool adaptive_on = !aw || !*aw || std::strcmp(aw, "0") != 0;
      const bool want_conf = adaptive_on || (ct && std::strtod(ct, nullptr) > 0.0) ||
                             (std::getenv("AFF_SPEC_CONF_DEBUG") != nullptr);
      if (want_conf) model.set_dspark_confidence_enabled(true);
    }
#ifdef AFF_WITH_HIP
    vram.mark("draft dense weights");
#endif
  }

  Tokenizer tok;
  if (!tok_path.empty() && !tok.load(tok_path, &err))
    aff::ui::err("warning: tokenizer: %s\n", err.c_str());

  std::vector<int32_t> think_marker_ids;
  std::vector<int32_t> think_close_ids;
  std::vector<int32_t> think_nl_ids;
  std::vector<uint32_t> dry_exempt_ids;
  std::vector<uint8_t> dry_exempt_lut;
  if (tok.vocab_size()) {
    for (uint32_t id : tok.encode(kThinkEnd, false))
      think_marker_ids.push_back((int32_t)id);
    // Omit any leading '\n' before "</think>": appending a newline to reasoning_content merges with
    // preceding '.', ',', ':', ')', or '\n' under Turn-2 BPE re-tokenization and invalidates the
    // prefix-cache checkpoint. "</think>" is an added_token split before BPE and closes at st.pos
    // immediately before itself, matching natural think-close checkpoint alignment.
    for (uint32_t id : tok.encode(std::string(kThinkEnd) + "\n\n", false))
      think_close_ids.push_back((int32_t)id);
    if (tok.eos() >= 0) dry_exempt_ids.push_back((uint32_t)tok.eos());
    for (int32_t mid : think_marker_ids)
      if (mid >= 0) dry_exempt_ids.push_back((uint32_t)mid);
    const uint32_t vsz = tok.vocab_size();
    for (uint32_t id = 0; id < vsz; ++id) {
      const std::string& p = tok.decode_one(id);
      if (p.find('\n') != std::string::npos)
        think_nl_ids.push_back((int32_t)id);
      if (p.rfind("<\xef\xbd\x9c", 0) == 0 || p == "</think>" || p == "<think>")
        dry_exempt_ids.push_back(id);
    }
    std::sort(dry_exempt_ids.begin(), dry_exempt_ids.end());
    dry_exempt_ids.erase(std::unique(dry_exempt_ids.begin(), dry_exempt_ids.end()),
                         dry_exempt_ids.end());
    dry_exempt_lut.assign(vsz, 0u);
    for (uint32_t id : dry_exempt_ids) {
      if (id < dry_exempt_lut.size()) dry_exempt_lut[id] = 1u;
    }
  }
  auto is_dry_exempt = [&](uint32_t id) noexcept -> bool {
    if (id < dry_exempt_lut.size()) return dry_exempt_lut[id] != 0;
    return std::binary_search(dry_exempt_ids.begin(), dry_exempt_ids.end(), id);
  };


#ifdef AFF_WITH_HIP
  {
    // Compressed rows per layer. Only a KV-SOURCE layer owns a compressed cache: a layer sharing a
    // ratio reads the source's, and the source propagates its row count to its consumers
    // (Model::kv_owner_ -> device `kvl()`, see model.cpp). Sizing EVERY ratio layer its own copy
    // allocated 11.6x the rows the reference needs — 38 of 40 layers compress here but only
    // [2,8,14,20] store, so 3.74 GiB a card reserved where 0.32 is used, at a 262144 cache. See the
    // reference: "layers sharing a ratio also share one compressed KV ... produced by the first".
    // V4 has no sharing (is_kv_source == ratio != 0), so its sizing is unchanged.
    std::string kerr;
    // The draft's stages get KV slots immediately after the model's layers. They are ratio 0, so
    // they cost one sliding window each and no compressed cache; sharing the array is what lets the
    // draft call kv_commit and attend unchanged.
    const uint32_t n_stage = (uint32_t)model.dspark().stage.size();
    std::vector<uint32_t> comp_rows(c.n_layer + n_stage, 0u);
    uint32_t max_comp = 0;
    uint64_t comp_total = 0;
    for (uint32_t l = 0; l < c.n_layer; ++l) {
      const uint32_t r = c.ratio_for(l);
      comp_rows[l] = (r && c.is_kv_source(l)) ? (uint32_t)(kMaxKvPositions / r + 2) : 0u;
      max_comp = std::max(max_comp, comp_rows[l]);
      comp_total += comp_rows[l];
    }
    std::string herr;
    if (!dense_gpu.hc_init(c.n_embd, c.hc_mult, &herr))
      aff::ui::out("hidden state: on host (%s)\n", herr.c_str());
    // FP8R is the only layout the flash attention kernel reads; the enum's other arms exist for
    // aff-verify's reference paths, not for a runtime choice.
    if (kSlots > 1) {
      if (kKvCommitPositions != kMaxKvPositions) {
        aff::ui::fatal("--slots %u needs --kv-commit == --kv-size (%llu != %llu): a slot is backed "
                       "in full at load, because the KV grower tracks one sequence.\n",
                       kSlots, (unsigned long long)kKvCommitPositions,
                       (unsigned long long)kMaxKvPositions);
        return 1;
      }
      if (!dense_gpu.set_n_slots(kSlots)) {
        aff::ui::fatal("--slots %u out of range (1..16)\n", kSlots);
        return 1;
      }
      aff::ui::out("slots: %u sequences, %llu positions each (%llu total)\n", kSlots,
                   (unsigned long long)kMaxKvPositions,
                   (unsigned long long)kMaxKvPositions * kSlots);
    }
    // The prefix cache is slot-safe: every entry point — lookup+restore, the promote publish, the
    // main prefill, and the end-of-turn publish — runs under engine_mu with set_slot() current, so
    // one slot is inside cache code at a time and always reads/writes its own KV rows (PR #4).
    if (dense_gpu.attn_init(c.n_layer + n_stage, c.n_head, c.head_dim, c.rope_dim, c.sliding,
                            comp_rows.data(), KvDtype::FP8R, kMaxKvPositions, kKvCommitPositions,
                            &kerr))
      aff::ui::out("kv cache: %llu positions reserved, %llu backed with %.2f GiB of VRAM "
                  "(%u raw/layer, widest %u of %llu comp rows)\n",
                  (unsigned long long)kMaxKvPositions, (unsigned long long)kKvCommitPositions,
                  dense_gpu.stats().kv_bytes / 1073741824.0,
                  c.sliding, max_comp, (unsigned long long)comp_total);
    else
      aff::ui::out("kv cache: on host (%s)\n", kerr.c_str());
    // The grower runs from here until shutdown. Margin 16384 positions: decode advances ~4.4 a
    // block, so it fires about once every 3700 blocks and always long before the position that
    // needs the memory.
    dense_gpu.kv_autogrow_start(kKvMarginPositions);
    grow_guard.g = &dense_gpu;
    vram.mark("kv cache");
    // After attn_init, because the batch arena sizes its mask staging from the compressed cache;
    // before StaticPlacement, because ~170 MiB of activations must come out of the VRAM the expert
    // slabs are sized against rather than out from under them.
    std::string berr;
    if (prefill_chunk > 0) {
      const uint32_t orig_prefill_chunk = prefill_chunk;
      if (!prefill_chunk_set) {
        const size_t ranks = std::max<size_t>(1u, dense_gpu.ranks());
        const std::vector<aff::VramSample> vs = aff::vram_sample();
        uint64_t min_free = UINT64_MAX;
        for (size_t i = 0; i < vs.size() && i < ranks; ++i) {
          const double free_g = std::max(0.0, vs[i].total_gib - vs[i].used_gib);
          min_free = std::min<uint64_t>(min_free, (uint64_t)(free_g * 1073741824.0));
        }
        uint32_t want = (min_free != UINT64_MAX && min_free >= (24ULL << 30)) ? 8192u : 4096u;
        if (const char* ce = std::getenv("AFF_PREFILL_CHUNK"); ce && *ce) {
          const unsigned long v = std::strtoul(ce, nullptr, 10);
          if (v > 0ul) {
            const uint32_t r128 = (uint32_t)((v + 127ul) & ~127ul);
            if (r128 > 8192u) {
              aff::ui::err("warning: AFF_PREFILL_CHUNK=%lu clamped to 8192 (64 KiB moe_plan LDS limit)\n",
                           v);
            }
            want = std::clamp<uint32_t>(r128, 128u, 8192u);
          }
        }
        if (want > prefill_chunk) {
          const uint64_t nh_r = std::max<uint64_t>(1ull, c.n_head / ranks);
          const uint64_t per_tok =
              (uint64_t)c.n_embd * ((uint64_t)c.hc_mult * 4ull + 8ull) +
              8ull * (uint64_t)c.o_lora_rank * 4ull + nh_r * c.head_dim * 6ull;
          constexpr uint64_t kHeadroom = 1024ULL << 20;
          uint32_t scaled = want;
          if (min_free != UINT64_MAX) {
            while (scaled > prefill_chunk &&
                   ((uint64_t)scaled * per_tok + kHeadroom > min_free)) {
              scaled = (scaled > prefill_chunk + 128u) ? (scaled - 128u) : prefill_chunk;
            }
          }
          prefill_chunk = scaled;
        }
      }
      // max_mid is the widest intermediate that is not the query block: 8*o_lora_rank.
      bool batch_ok = dense_gpu.batch_init(prefill_chunk, c.n_embd, c.hc_mult, c.n_head, c.head_dim,
                                           8 * c.o_lora_rank, c.vocab, c.index_topk, &berr);
      if (!batch_ok && prefill_chunk > orig_prefill_chunk) {
        prefill_chunk = orig_prefill_chunk;
        berr.clear();
        batch_ok = dense_gpu.batch_init(prefill_chunk, c.n_embd, c.hc_mult, c.n_head, c.head_dim,
                                        8 * c.o_lora_rank, c.vocab, c.index_topk, &berr);
      }
      if (batch_ok) {
        model.set_batch_ops(dense_gpu.batch_ops());
        aff::ui::out("prefill: batched, up to %u tokens per chunk\n", dense_gpu.batch_cap());
      } else {
        aff::ui::out("prefill: one token at a time (%s)\n", berr.c_str());
      }
      vram.mark("prefill arena");
    }
    // ---- refuse to run degraded ------------------------------------------------------------------
    //
    // A dense tensor that did not fit stays on the CPU, and the engine then comes up "successfully":
    // the KV cache falls to the host, prefill drops to one token at a time, and the first request dies
    // somewhere unrelated — the observed shape was `invalid device ordinal` from a placement whose
    // device list never got built. Hours can go into that before anyone scrolls back to the load log.
    //
    // The usual cause is another affinity still holding VRAM, because a process exits before the
    // driver releases its memory. So the message says that, and the run stops here where the reason is
    // still on screen. This is the no-fallback rule the rest of the engine follows: a half-working
    // accelerator reads as an honest negative result, and it is not one.
    if (dense_gpu.stats().cpu_fallbacks) {
      size_t freeb = 0, totalb = 0;
      const std::vector<aff::VramSample> vs = aff::vram_sample();
      if (!vs.empty()) { freeb = (size_t)((vs[0].total_gib - vs[0].used_gib) * 1073741824.0);
                         totalb = (size_t)(vs[0].total_gib * 1073741824.0); }
      aff::ui::err("\nfatal: %llu dense tensors did not fit and were left on the CPU, so this engine "
                   "cannot run.\n"
                   "       card 0 has %.0f MiB free of %.0f MiB.\n"
                   "       The usual cause is another affinity still holding VRAM: a process exits "
                   "before\n"
                   "       the driver releases its memory, so a restart that only waits for the "
                   "process\n"
                   "       comes up starved. Check with `rocm-smi --showpids` and wait for the memory "
                   "to\n"
                   "       come back, not just for the pid to go.\n",
                   (unsigned long long)dense_gpu.stats().cpu_fallbacks,
                   freeb / 1048576.0, totalb / 1048576.0);
      return 1;
    }

    // The draft's arena, before placement like everything else. Fatal rather than a print: every
    // other path here has a slower thing to fall back to, and this one does not.
    if (n_stage) {
      std::string derr;
      if (!dense_gpu.draft_init(c.n_embd, c.n_embd * (uint32_t)c.dspark_taps.size(), c.vocab,
                                c.dspark_markov_rank, &derr)) {
        aff::ui::err("dspark: draft arena: %s\n", derr.c_str());
        return 1;
      }
      vram.mark("draft arena");
    }
    // Last, and still before StaticPlacement: the compressor's history and the indexer's key and
    // score planes otherwise appear on first use, mid-prefill, long after placement has handed the
    // leftover VRAM to expert shards. At 1M that is 2.56 GiB arriving after the fact.
    std::vector<uint32_t> ratios(c.n_layer);
    // V4.1 splits "has an index compressor" from "owns index keys": its kv-source layers build the
    // keys with `wk` and have no compressor of their own, so the key cache has to be reserved by
    // that set and not by the ratio.
    std::vector<uint8_t> key_layers(c.n_layer, 0);
    for (uint32_t l = 0; l < c.n_layer; ++l) {
      ratios[l] = c.ratio_for(l);
      key_layers[l] = (c.v41 && c.is_kv_source(l)) ? 1 : 0;
    }
    std::string rerr;
    if (!dense_gpu.reserve_runtime(c.n_layer, ratios.data(), c.head_dim, c.index_head_dim,
                                   c.index_n_heads, &rerr, c.v41 ? key_layers.data() : nullptr,
                                   c.v41 && c.candidate_source_layer >= 0 ? c.candidate_block : 0u,
                                   c.v41 && c.candidate_source_layer >= 0 ? c.candidate_topk_blocks : 0u))
      aff::ui::out("runtime reservation: %s — expert placement will over-commit\n", rerr.c_str());
    vram.mark("compressor + indexer");
    // Engram's buffers at the full prefill chunk, for the same reason and in the same place.
    if (model.engram_on() && prefill_chunk > 0) {
      const uint32_t out_dim = (uint32_t)(c.hc_mult + 1u) * c.n_embd;
      if (!dense_gpu.engram_reserve(prefill_chunk, model.engram_in_dim(), out_dim))
        aff::ui::out("engram reservation failed — its buffers will come out of the free-VRAM reserve\n");
      vram.mark("engram");
    }

    // ---- the prefix cache ------------------------------------------------------------------------
    //
    // Last, because it enumerates the buffers everything above has just allocated. Nothing here
    // costs VRAM: the store is on the SSD and the staging arenas are host memory.
    if (!pcache.dir.empty() || pcache_verify) {
      std::vector<KvRegion>& regions = pcache_regions;
      auto add = [&](DenseGpu::KvPart part, uint32_t layer, uint32_t ratio) {
        uint64_t rb = 0, rows = 0;
        if (!dense_gpu.kv_part_geometry(part, layer, &rb, &rows)) return;
        KvRegion r;
        r.part = (uint8_t)part; r.layer = layer; r.row_bytes = rb; r.rows = rows; r.ratio = ratio;
        regions.push_back(r);
      };
      // A fixed order, because it is also the order of the bytes in a stored block. The draft's
      // stages are in the raw sweep: they share a_raw, so saving it saves the draft's conditioning
      // and there is nothing separate to keep.
      for (uint32_t l = 0; l < c.n_layer + n_stage; ++l) add(DenseGpu::KvPart::Raw, l, 0);
      for (uint32_t l = 0; l < c.n_layer; ++l) {
        const uint32_t r = c.ratio_for(l);
        if (!r) continue;
        add(DenseGpu::KvPart::Comp, l, r);
        add(DenseGpu::KvPart::Idx8, l, r);
        add(DenseGpu::KvPart::IdxScale, l, r);
        add(DenseGpu::KvPart::Hist, l, 0);
        add(DenseGpu::KvPart::IdxHist, l, 0);
      }
      // Everything that decides the bytes. --kv-size is in it even though it only sizes the
      // buffers: a store is cheap to rebuild and a store read under the wrong geometry is not
      // detectable from its contents.
      uint64_t fp = 1469598103934665603ull;
      auto mix = [&](uint64_t v) { for (int i = 0; i < 8; ++i) { fp ^= (v >> (8*i)) & 0xFF; fp *= 1099511628211ull; } };
      mix((uint64_t)KvDtype::FP8R); mix(c.n_layer); mix(n_stage); mix(c.head_dim);
      mix(c.rope_dim); mix(c.sliding); mix(c.n_head); mix(c.index_head_dim);
      mix(kMaxKvPositions); mix(pcache.block_tokens); mix(model.reader().header().file_size);
      for (uint32_t l = 0; l < c.n_layer; ++l) mix(c.ratio_for(l));

      KvIo pio; pio.save = pc_save; pio.load = pc_load; pio.ctx = &dense_gpu;
      const char* batch_io_env = std::getenv("AFF_PCACHE_BATCH_IO");
      const bool batch_io = !batch_io_env || !*batch_io_env || std::strcmp(batch_io_env, "0") != 0;
      if (batch_io) {
        pio.save_async = pc_save_async;
        pio.load_async = pc_load_async;
        pio.sync_all = pc_sync_all;
        pio.pin_host = pc_pin_host;
        pio.unpin_host = pc_unpin_host;
      }
      // Size the default from what the filesystem actually has rather than assuming a large SSD:
      // the store is preallocated, so a fixed default either fails to open or fills the disk.
      // A quarter of the free space, capped, and never more than is there.
      if (!pcache.budget_bytes && !pcache.dir.empty()) {
        struct statvfs vfs {};
        if (statvfs(pcache.dir.c_str(), &vfs) == 0) {
          const uint64_t freeb = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
          pcache.budget_bytes = std::min<uint64_t>(freeb / 4, 64ull << 30);
        } else {
          pcache.budget_bytes = 8ull << 30;
        }
        aff::ui::err("prefix cache: sized to %.1f GiB from free space on %s; set "
                     "--prefix-cache-gib to choose.\n",
                     pcache.budget_bytes / 1073741824.0, pcache.dir.c_str());
      }
      pcache.ranks = (uint32_t)dense_gpu.ranks();
      std::string cerr_;
      if (pcache.dir.empty()) {
        // --prefix-cache-verify alone: the regions are what it hashes, and there is no store.
      } else if (!prefix_cache.open(pcache, regions, pio, fp, &cerr_)) {
        aff::ui::err("fatal: prefix cache: %s\n", cerr_.c_str());
        return 1;
      }
      else aff::ui::out("prefix cache: %s, %.1f GiB, %u-token blocks (%.2f MiB each, %u slots), "
                  "checkpoint %.2f MiB (%u slots)%s\n",
                  pcache.dir.c_str(), pcache.budget_bytes / 1073741824.0, pcache.block_tokens,
                  prefix_cache.block_bytes() / 1048576.0, prefix_cache.block_slots(),
                  prefix_cache.ckpt_bytes() / 1048576.0, prefix_cache.ckpt_slots(),
                  pcache.persistent ? ", persistent" : "");
    }
  }
  aff::ui::out("dense on gpu: %llu tensors, %.2f GiB across %zu ranks (%.2f GiB/card) in %.1f s\n",
              (unsigned long long)dense_gpu.stats().tensors,
              dense_gpu.stats().bytes / 1073741824.0, dense_gpu.stats().ranks,
              dense_gpu.stats().bytes / 1073741824.0 / std::max<size_t>(1, dense_gpu.stats().ranks),
              dense_gpu.stats().upload_seconds);
  // The draft's expert pool, before the target's. It is its own container and so its own
  // StaticPlacement, and it goes first because the target's placement is what gives way — it is
  // sized from whatever VRAM is left.
  //
  // By default every draft expert is VRAM-resident. `--dspark-placement ram` pools the slab
  // instead, which is the same two-tier arrangement the target runs: a missing expert's tile points
  // into registered RAM and the GEMM streams it over PCIe. It is a trade, not a saving — see the
  // note on the flag.
  //
  // This is also why the draft moves the target's fingerprint: under AFF_FORCE_RESIDENT the text is
  // a function of which experts fit, and the draft takes some of them. So the A/B for speculation is
  // `--dspark off` against `--dspark on` in one binary with the draft loaded both times, never
  // against a build that never heard of it.
  //
  // Declared before `draft_placement` so it is destroyed after it, which set_host_pool requires.
  HostExpertPool draft_pool;
  StaticPlacement draft_placement;
  struct DrCtx { StaticPlacement* c; const ModelConfig* cfg; DenseGpu* g; };
  DrCtx drctx{nullptr, nullptr, nullptr};
  bool draft_wants_pool = false;
  if (c.dspark_block && dspark_on) {
    const uint32_t n_stage = (uint32_t)model.dspark().stage.size();
    const uint32_t d_n_expert = c.dspark_n_expert ? c.dspark_n_expert : c.n_expert;
    const uint32_t d_n_used = c.dspark_n_expert_used ? c.dspark_n_expert_used : c.n_expert_used;
    // What the slab needs plus a little, never greedy: everything it takes is an expert the target
    // does not get.
    const double shard_gib = (double)model.dspark_reader().layer(0).stride /
                             (double)std::max<size_t>(1, dense_gpu.ranks()) / 1073741824.0;
    const double need = shard_gib * d_n_expert * n_stage * 1.005 + 0.01;
    // Under `ram` the slab is not empty but token: a placement with no slots at all cannot
    // initialise, and this is the smallest one that can. Those few experts are under a percent of
    // the draft and the pool holds the rest.
    constexpr uint32_t kMinDraftSlots = 8;
    const uint32_t total_draft_exp = d_n_expert * n_stage;
    const bool partial_vram = (dspark_vram_experts > 0u && dspark_vram_experts < total_draft_exp);
    const double want = partial_vram
        ? (shard_gib * std::max<uint32_t>(dspark_vram_experts, kMinDraftSlots) * 1.005 + 0.01)
        : (dspark_ram ? shard_gib * kMinDraftSlots : need);
    draft_wants_pool = dspark_ram || partial_vram;
    std::string derr;
    draft_placement.set_rank_plan(rank_plan.data(), rank_plan.size());
    draft_placement.set_route_trace_tag('S');
    if (!draft_placement.init(&model.dspark_reader(), model.codebook(), want, n_stage, d_n_expert,
                              kSpecTok, d_n_used, &derr)) {
      aff::ui::err("dspark: draft expert placement: %s\n", derr.c_str());
      return 1;
    }
    if (!draft_wants_pool &&
        draft_placement.stats().resident_experts != draft_placement.stats().total_experts) {
      aff::ui::err("dspark: only %llu of %llu draft experts fit in VRAM (%.1f GiB taken).\n"
                   "        Under --dspark-placement vram the draft has no host tier, so a partial\n"
                   "        slab is not a slower draft, it is a different one. Free VRAM, lower\n"
                   "        --kv-size, or ask for the tier with --dspark-placement ram.\n",
                   (unsigned long long)draft_placement.stats().resident_experts,
                   (unsigned long long)draft_placement.stats().total_experts,
                   draft_placement.stats().vram_used_gib);
      return 1;
    }
    vram.mark("draft expert slab");
    aff::ui::out("dspark: %llu/%llu draft experts resident, %.2f GiB VRAM in %.1f s\n",
                (unsigned long long)draft_placement.stats().resident_experts,
                (unsigned long long)draft_placement.stats().total_experts,
                draft_placement.stats().vram_used_gib, draft_placement.stats().load_seconds);
    drctx = {&draft_placement, &c, &dense_gpu};
    Model::DraftOps dops;
    dops.ctx = &drctx;
    dops.ffn_batch = [](void* v, uint32_t stage, const uint32_t* sel, const float* w,
                        uint32_t nb_tok, uint32_t k, uint8_t* handled) -> uint32_t {
      DrCtx* f = (DrCtx*)v;
      const float* d_x[kMaxRanks]; float* d_blk[kMaxRanks]; void* st[kMaxRanks];
      StaticPlacement::RouteDev rt[kMaxRanks];
      for (size_t r = 0; r < f->g->ranks(); ++r) {
        d_x[r] = f->g->batch_norm_dev(r); d_blk[r] = f->g->batch_block_dev(r);
        st[r] = f->g->stream(r);
        if (!d_x[r] || !d_blk[r]) return 0;
        // The SAME ring the target's dispatch reads, because it is the same router: the draft's
        // stages call `batch_router_topk`, which publishes every selection it computes. `route_dev`
        // hands back the slot of the LAST publish, and the draft's dispatch is the next thing the
        // host issues after the draft's own top-k, so that slot is this stage's.
        const DenseGpu::RouteDev d = f->g->route_dev(r);
        rt[r].sel = d.sel; rt[r].wt = d.wt; rt[r].ready = d.ready;
      }
      void* bwev[kMaxRanks] = {};
      uint8_t bwdone[kMaxRanks] = {};
      for (size_t r = 0; r < f->g->ranks(); ++r) bwev[r] = f->g->batch_shexp_event(r);
      const uint32_t ret = f->c->run_batch_device(
          stage, sel, w, nb_tok, k, d_x, d_blk, f->g->batch_nb(), f->cfg->n_embd,
          f->cfg->moe_inter, f->cfg->swiglu_limit, st, handled, rt, bwev, bwdone);
      for (size_t r = 0; r < f->g->ranks(); ++r)
        if (bwdone[r]) f->g->clear_batch_shexp_event(r);
      return ret;
    };
    dops.dev_plan = [](void* v, uint32_t stage) {
      return ((DrCtx*)v)->c->device_dispatch(stage);
    };
    model.set_draft_ops(dops);
  }

  // Declared before `placement` and destroyed after it, which StaticPlacement::set_host_pool
  // requires ("must outlive this"). It is BUILT after placement, ~50 lines below, because it needs
  // placement's residency predicate — but locals destruct in reverse declaration order, so
  // declaring it there would destroy it first. The placement engine's mover writes into the pool
  // for the life of the run, so the ordering is load-bearing rather than tidy.
  HostExpertPool host_pool;

  StaticPlacement placement;
  std::string cerr;
  // Must outlive every forward pass: the model reads it on every expert FFN.
  struct FCtx { StaticPlacement* c; const ModelConfig* cfg; DenseGpu* g; };
  FCtx fctx{nullptr, nullptr, nullptr};
  // Before init(), because the shadow slots are part of the slab allocation. Reserved only for the
  // moving strategies: the static arm has to be byte-for-byte the old configuration, or the A/B
  // compares two amounts of free VRAM as well as two placements.
  if (pcfg.strategy != PlacementEngineConfig::Strategy::Static) {
    placement.reserve_shadow_slots(placement_shadow);
  }
  if (!imatrix_out_path.empty())
    gpu_headroom_mib = std::max(gpu_headroom_mib, 512.0) + 420.0;
  placement.set_driver_headroom_mib(gpu_headroom_mib);
  if (vram_elastic) {
    placement.set_vram_elastic(true, vram_segment_mib);
  }
  // ---- the expert profile override, and it must land BEFORE both consumers --------------------
  //
  // `placement.init` ranks the whole expert set to choose the VRAM residents, and `host_pool.init`
  // ranks it again to choose the pool's fill order. They partition the set between them, so they
  // must see the SAME profile — which is why the override lives behind `AffReader::profile()`
  // rather than being passed to either. Here is simply the last point before the first of them
  // runs. Fatal on a bad file: falling through to the container's profile would run the baseline
  // arm under the flag's name, which is the one failure an A/B cannot detect.
  // A saved heat plane (--placement-save from a previous run) is the learned replacement for the
  // container profile: load it back automatically when the operator did not name one explicitly.
  // Same format, so it rides the exact same path and both consumers see it.
  std::vector<float> learned_profile;
  if (expert_profile_path.empty() && !placement_save_path.empty()) {
    std::FILE* probe = std::fopen(placement_save_path.c_str(), "rb");
    if (probe) { std::fclose(probe); expert_profile_path = placement_save_path; }
  }
  if (!expert_profile_path.empty()) {
    std::vector<float> prof;
    std::string perr;
    if (!load_expert_profile(expert_profile_path, &prof, &perr)) {
      aff::ui::err("fatal: --expert-profile %s: %s\n", expert_profile_path.c_str(),
                   perr.c_str());
      return 1;
    }
    if (!model.reader_mut().set_profile_override(prof.data(), prof.size(), &perr)) {
      aff::ui::err("fatal: --expert-profile %s: %s\n", expert_profile_path.c_str(),
                   perr.c_str());
      return 1;
    }
    aff::ui::out("expert profile: %zu entries from %s, overriding the container's\n",
                prof.size(), expert_profile_path.c_str());
    // Kept to seed the placement engine after it starts, so a learned plane is not only the initial
    // upload ranking but the engine's warm start.
    learned_profile = std::move(prof);
  }
  dash.stage(aff::ui::Stage::LoadExperts, "uploading the hottest experts");
  // The chunk has to reach placement: the routed arena scales with it, placement allocates that
  // arena before it sizes its slabs, and a chunk it never heard about aborts the run mid-prefill.
  placement.set_rank_plan(rank_plan.data(), rank_plan.size());
  for (size_t d = 0; d < dense_gpu.ranks(); ++d) {
    void *bydn = nullptr, *ba8 = nullptr, *ba8_narrow = nullptr;
    size_t bydn_b = 0, ba8_b = 0, ba8_narrow_b = 0;
    dense_gpu.moe_ext_arenas(d, &bydn, &bydn_b, &ba8, &ba8_b, &ba8_narrow, &ba8_narrow_b);
    placement.set_ext_batch_arenas(d, bydn, bydn_b, ba8, ba8_b);
    placement.set_ext_ba8_narrow(d, ba8_narrow, ba8_narrow_b);
  }
  if (placement.init(&model.reader(), model.codebook(), gpu_budget_mib / 1024.0, c.n_layer,
                     c.n_expert,
                     dense_gpu.batch_cap(), c.n_expert_used, &cerr)) {
    aff::ui::out("static placement: %llu/%llu experts resident (%.1f%%), %.1f GiB VRAM in %.1f s"
                " (%.2f GB/s)\n",
                (unsigned long long)placement.stats().resident_experts,
                (unsigned long long)placement.stats().total_experts,
                100.0 * (double)placement.stats().resident_experts / (double)placement.stats().total_experts,
                placement.stats().vram_used_gib, placement.stats().load_seconds,
                placement.stats().vram_used_gib * 1.0737 / std::max(0.001, placement.stats().load_seconds));
    vram.mark("routed expert slab");
    fctx = {&placement, &c, &dense_gpu};
    // Prefill and DSpark verify both reach the routed experts through this hook. It reads the chunk
    // arena and accumulates into the chunk block, both already in VRAM on each card, so it takes
    // nothing from the host and returns nothing to it. Anything it declines is fatal in the model.
    model.set_expert_ffn_batch([](void* v, uint32_t layer, const uint32_t* sel, const float* w,
                                  uint32_t nb_tok, uint32_t k, uint8_t* handled) -> uint32_t {
      FCtx* f = (FCtx*)v;
      const float* d_x[kMaxRanks]; float* d_blk[kMaxRanks]; void* st[kMaxRanks];
      StaticPlacement::RouteDev rt[kMaxRanks];
      for (size_t r = 0; r < f->g->ranks(); ++r) {
        d_x[r] = f->g->batch_norm_dev(r); d_blk[r] = f->g->batch_block_dev(r);
        st[r] = f->g->stream(r);
        if (!d_x[r] || !d_blk[r]) return 0;
        // The selection as card r can read it. Null unless the peer mirror was built, in which case
        // the dispatch keeps the host build — see run_batch_device's refusal banner.
        const DenseGpu::RouteDev d = f->g->route_dev(r);
        rt[r].sel = d.sel; rt[r].wt = d.wt; rt[r].ready = d.ready;
      }
      void* bwev[kMaxRanks] = {};
      uint8_t bwdone[kMaxRanks] = {};
      for (size_t r = 0; r < f->g->ranks(); ++r) bwev[r] = f->g->batch_shexp_event(r);
      const uint32_t ret = f->c->run_batch_device(
          layer, sel, w, nb_tok, k, d_x, d_blk, f->g->batch_nb(), f->cfg->n_embd,
          f->cfg->moe_inter, f->cfg->swiglu_limit, st, handled, rt, bwev, bwdone);
      for (size_t r = 0; r < f->g->ranks(); ++r)
        if (bwdone[r]) f->g->clear_batch_shexp_event(r);
      return ret;
    }, &fctx);
    model.set_resident_pred([](void* v, uint32_t l, uint32_t e) {
      return ((StaticPlacement*)v)->resident(l, e);
    }, &placement);
    // The router asks this before it decides whether to bring the selection back to the host. The
    // dispatch asks the same function, so they cannot disagree about who owns it.
    model.set_device_dispatch_pred([](void* v, uint32_t l) {
      return ((StaticPlacement*)v)->device_dispatch(l);
    }, &placement);
    model.set_expert_preload_hint([](void* v, uint32_t layer, const uint32_t* experts, uint32_t n) {
      FCtx* f = (FCtx*)v;
      void* st[kMaxRanks] = {};
      const size_t R = f->g->ranks();
      for (size_t r = 0; r < R; ++r) st[r] = f->g->stream(r);
      f->c->hint_preload(layer, experts, n, st);
    }, &fctx);
    if (Model::force_resident_routing())
      aff::ui::out("AFF_FORCE_RESIDENT: routing restricted to VRAM-resident experts. "
                  "THE OUTPUT IS WRONG ON PURPOSE — this measures the all-resident ceiling.\n");
    if (!imatrix_out_path.empty()) {
      std::string ierr;
      if (!placement.imatrix_init(c.n_embd, c.moe_inter, imatrix_in_path, &ierr)) {
        aff::ui::err("fatal: imatrix_init failed: %s\n", ierr.c_str());
        return 1;
      }
      aff::ui::out("imatrix producer: initialized (hidden=%u, inter=%u, loaded_chunks=%u) -> %s\n",
                  c.n_embd, c.moe_inter, placement.imatrix_loaded_chunks(), imatrix_out_path.c_str());
    }
  } else {
    aff::ui::out("static placement: disabled (%s)\n", cerr.c_str());
  }

  // Same treatment as AFF_FORCE_RESIDENT: a flag that changes the arithmetic says so at runtime,
  // or its output gets quoted as the model's.
  if (no_routed)
    aff::ui::out("--no-routed-experts: the routed experts are zeroed. THE OUTPUT IS NOT THE "
                "MODEL'S — this isolates the dense path.\n");
  if (max_layers)
    aff::ui::out("--max-layers %u: the network is truncated. THE OUTPUT IS NOT THE MODEL'S.\n",
                max_layers);

  // Give the container's page cache back. Every tier has taken its copy by now — VRAM slabs, the
  // draft's slabs, the registered pool — and nothing reads the mapping again: the pool preads into
  // its own registered pages and an SSD-tier expert preads on demand.
  //
  // Two things: the unmapped page cache (most of the 108 GiB, seen as MemFree rising) and this
  // process's own page tables over the mapping, which take a MAP_FIXED remap rather than
  // MADV_DONTNEED — see AffReader::release_cache. The second is what decides how large a pool
  // hipHostRegister will take.
  //
  // It must come before placement_engine_init. With the cache still held the process sits close
  // enough to the machine's RAM that a larger prefill arena tips it into a SIGSEGV inside
  // libamdhip64 that reads as neither an OOM nor a crash.
  {
    auto meminfo = [](const char* key) -> double {
      std::FILE* f = std::fopen("/proc/meminfo", "r");
      if (!f) return 0.0;
      char line[256];
      double v = 0;
      const size_t n = std::strlen(key);
      while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, n)) { v = std::strtod(line + n + 1, nullptr) / 1048576.0; break; }
      std::fclose(f);
      return v;
    };
    const double f0 = meminfo("MemFree:"), c0 = meminfo("Cached:");
    const uint64_t asked = model.reader().release_cache() + model.dspark_reader().release_cache();
    const double f1 = meminfo("MemFree:"), c1 = meminfo("Cached:");
    // stderr, not stdout: stdout is block-buffered to a pipe, so if the process crashes next this
    // line is lost and the transcript shows the pool registering and then nothing, so a crash after
    // the release reads as one before it.
    if (asked)
      aff::ui::err("page cache: released %.1f GiB of container mapping — free %.1f -> %.1f GiB, "
                   "cached %.1f -> %.1f GiB\n",
                   asked / 1073741824.0, f0, f1, c0, c1);
  }

  // The draft's host tier, BEFORE the target's. Both size themselves from MemAvailable, so whichever
  // runs first gets its bytes and the other adapts; the draft's claim is the small, fixed one and
  // the target's is "whatever is left", so this order is the one that cannot fail.
  //
  // Sized to cover the whole complement exactly, plus a staging ring. A draft dispatch selects at
  // most `dspark_block * n_expert_used` distinct experts, so a ring that size cannot be exhausted by
  // one — which matters because a staging slot is only released by the events of the layer that
  // claimed it, and a layer wanting more slots than exist cannot wait its way out.
  if (draft_wants_pool && draft_placement.enabled()) {
    const uint32_t d_n_expert = c.dspark_n_expert ? c.dspark_n_expert : c.n_expert;
    const uint32_t d_n_used = c.dspark_n_expert_used ? c.dspark_n_expert_used : c.n_expert_used;
    const uint64_t missing = draft_placement.stats().total_experts -
                             draft_placement.stats().resident_experts;
    const uint64_t ring = (uint64_t)c.dspark_block * d_n_used;
    const uint64_t stride = draft_placement.pool_out_stride();
    std::string perr;
    if (draft_pool.init(&model.dspark_reader(), (missing + ring) * stride,
                        [](void* v, uint32_t l, uint32_t e) {
                          return !((StaticPlacement*)v)->resident(l, e);
                        }, &draft_placement, (uint32_t)model.dspark().stage.size(), d_n_expert,
                        &perr, &StaticPlacement::pool_tf, &draft_placement, stride, ring,
                        (uint64_t)(host_pool_reserve_mib * 1048576.0)) &&
        draft_placement.set_host_pool(&draft_pool)) {
      const auto& dp = draft_pool.stats();
      aff::ui::out("dspark: %llu draft experts streamed from %.2f GiB of RAM (%llu on the ssd tier)\n",
                  (unsigned long long)dp.pooled, dp.bytes / 1073741824.0,
                  (unsigned long long)dp.ssd);
      if (dp.ssd) {
        // Not survivable: the draft's dispatch aborts on an expert it cannot reach, and an SSD read
        // in the drafting loop would cost more than the block it is drafting.
        aff::ui::err("dspark: %llu draft experts reached neither VRAM nor RAM. Free host memory,\n"
                     "        or run --dspark-placement vram.\n",
                     (unsigned long long)dp.ssd);
        return 1;
      }
    } else {
      aff::ui::err("dspark: draft host tier: %s\n",
                   perr.empty() ? "hipHostRegister declined the pool" : perr.c_str());
      return 1;
    }
  }

  if (placement.enabled() && host_pool_mib != 0.0) {
    uint64_t avail_kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
      char line[256];
      while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %llu kB", (unsigned long long*)&avail_kb) == 1) break;
      std::fclose(f);
    }
    const uint64_t reserve = (uint64_t)(host_pool_reserve_mib * 1048576.0);
    const uint64_t avail = avail_kb * 1024ull;
    const uint64_t ceiling = avail > reserve ? avail - reserve : 0;
    uint64_t budget = 0;
    if (host_pool_mib > 0) {
      budget = (uint64_t)(host_pool_mib * 1048576.0);
    } else {
      // What the kernel says is available now, minus a reserve. MemAvailable already counts
      // reclaimable page cache, which is exactly the memory to convert into an owned pool; the
      // reserve is not optional because the machine brings up other work too.
      budget = ceiling;
    }
    std::string perr;
    // The pool holds DEVICE bytes, not container bytes. A missing expert is never copied anywhere:
    // its tile points into this pool and the GEMM streams the weights over PCIe as it computes
    // rather than stalling. That only works if the contents match what a VRAM slab would
    // hold — colgroup-major, sharded the same way — so placement's permutation runs on the pool's
    // reader threads and the slot stride is placement's, not the container's.
    // The SSD tier's staging ring. It must hold one LAYER's worth of staged experts at once — a
    // slot is only released by the events its layer's launches record, so a layer that needs more
    // slots than exist cannot wait its way out. `n_expert` is the hard bound on distinct experts a
    // single layer can select, which makes the ring exhaustion-proof by construction.
    //
    // The slots come off the pool's own budget, so they cost that many experts of residency. That
    // is the price of the tier being dispatchable at all, and it is only paid when the pool cannot
    // cover the complement — which the report at exit names explicitly.
    const bool pool_full_env = [] {
      const char* s = std::getenv("AFF_POOL_FULL");
      return !s || !*s || std::strcmp(s, "0") != 0;
    }();
    const uint64_t full_need = (uint64_t)c.n_layer * c.n_expert * placement.pool_out_stride();
    const uint64_t eff_budget = (reserve && ceiling && budget > ceiling) ? ceiling : budget;
    const bool need_pool_for_elastic = vram_elastic && placement.vram_elastic_enabled();
    const bool want_full = (pool_full_env || need_pool_for_elastic) &&
                           (need_pool_for_elastic ||
                            placement.stats().resident_experts < placement.stats().total_experts) &&
                           eff_budget >= full_need;
    if (pool_full_env && placement.stats().resident_experts < placement.stats().total_experts &&
        !want_full) {
      aff::ui::err("host pool: AFF_POOL_FULL=1 fell back to partial pool (eff_budget %.1f GiB < full_need %.1f GiB)\n",
                   (double)eff_budget / 1073741824.0, (double)full_need / 1073741824.0);
    }
    dash.stage(aff::ui::Stage::LoadPool,
               want_full ? "reading all experts into immutable RAM pool"
                         : "reading the non-resident experts into RAM");
    const HostExpertPool::Wanted pred =
        want_full ? [](void*, uint32_t, uint32_t) { return true; }
                  : [](void* v, uint32_t l, uint32_t e) {
                      return !((StaticPlacement*)v)->resident(l, e);
                    };
    const uint64_t n_stage_pool = want_full ? 0ull : (uint64_t)c.n_expert;
    if (host_pool.init(&model.reader(), budget, pred, &placement, c.n_layer, c.n_expert, &perr,
                       &StaticPlacement::pool_tf, &placement, placement.pool_out_stride(),
                       n_stage_pool, reserve)) {
      const auto& hp = host_pool.stats();
      aff::ui::out("host pool: %llu experts in %.1f GiB of RAM in %.1f s (%.2f GB/s)"
                  ", %llu on the ssd tier, %.0f%% on 2 MiB pages\n",
                  (unsigned long long)hp.pooled, hp.bytes / 1073741824.0, hp.load_seconds,
                  hp.load_gbps, (unsigned long long)hp.ssd,
                  hp.bytes ? 100.0 * (double)hp.thp_bytes / (double)hp.bytes : 0.0);
      placement.set_host_pool(&host_pool);
    } else {
      aff::ui::out("host pool: disabled (%s) — the cpu fallback reads the mapping\n", perr.c_str());
    }
  }

  // The placement engine last: it needs both tiers final. Fatal on failure rather than falling back
  // to static — asking for --placement heat and silently getting static reads as "runtime placement
  // is not worth it", which is the same failure mode the dspark loader refuses.
  // Auto-fallback: when total VRAM fits all experts and host pool is disabled,
  // heat/demand placement has nothing to move/pool; fall back to static instead of aborting (Issue #12).
  if (pcfg.strategy != PlacementEngineConfig::Strategy::Static &&
      placement.stats().resident_experts >= placement.stats().total_experts &&
      !host_pool.enabled()) {
    aff::ui::out("placement engine: all %llu experts resident in VRAM and host pool is disabled; "
                 "falling back to static placement\n",
                 (unsigned long long)placement.stats().resident_experts);
    pcfg.strategy = PlacementEngineConfig::Strategy::Static;
  }
  {
    std::string eerr;
    if (!placement.placement_engine_init(&host_pool, pcfg, &eerr)) {
      aff::ui::err("placement engine: %s\n", eerr.c_str());
      return 1;
    }
    // Resume from a learned plane if one was loaded: the engine starts from the heat it converged to
    // last run rather than all-zero, so it does not rediscover the working set on the first prompt.
    if (!learned_profile.empty()) {
      placement.seed_heat(learned_profile.data(), learned_profile.size());
      aff::ui::out("placement engine: seeded from a learned heat plane (%zu entries)\n",
                  learned_profile.size());
    }
    if (placement.enabled()) {
      std::vector<void*> cstreams(dense_gpu.ranks());
      for (size_t d = 0; d < dense_gpu.ranks(); ++d) cstreams[d] = dense_gpu.stream(d);
      placement.set_compute_streams(cstreams.data(), cstreams.size());
      for (size_t d = 0; d < dense_gpu.ranks(); ++d) {
        std::vector<aff::DenseGpu::VramLoanRange> dg_ranges;
        dense_gpu.vram_loan_ranges(d, &dg_ranges);
        std::vector<aff::StaticPlacement::LoanRange> sp_ranges;
        sp_ranges.reserve(dg_ranges.size());
        for (const auto& r : dg_ranges) sp_ranges.push_back({r.ptr, r.bytes});
        placement.set_vram_loan_ranges(d, sp_ranges.data(), sp_ranges.size());
      }
      dense_gpu.set_prefill_reclaim_cb(
          [](void* ctx) { static_cast<aff::StaticPlacement*>(ctx)->reclaim_vram_loan(); },
          [](void* ctx) { static_cast<aff::StaticPlacement*>(ctx)->mark_vram_loan_eligible(true); },
          &placement);
    }
  }

  // One-shot save for the batch (non-serving) paths, which return rather than run the periodic
  // saver. Serving persists through the periodic saver in publish_run.
  auto persist_placement = [&]() {
    if (placement_save_path.empty() || !placement.engine_running()) return;
    std::string serr;
    if (placement.save_heat_profile(placement_save_path, &serr))
      aff::ui::out("placement: saved the learned heat plane to %s\n", placement_save_path.c_str());
    else
      aff::ui::err("placement: save to %s failed: %s\n", placement_save_path.c_str(), serr.c_str());
  };

  // Load is over; both budgets are final. Printed together because they are coupled: the KV cache
  // and the expert slabs share VRAM, and what does not fit there has to live in host RAM.
  vram.mark("placement engine (shadow slots)");
  vram.report();
  aff::ui::out("host RAM: %.2f GiB expert pool + %.2f GiB everything else (peak so far %.2f GiB)\n",
              host_pool.stats().bytes / 1073741824.0,
              std::max(0.0, peak_rss_gib() - host_pool.stats().bytes / 1073741824.0),
              peak_rss_gib());

  // ---- what the dashboard reads -----------------------------------------------------------------
  //
  // Called from the DISPATCH THREAD and nowhere else. The heat plane and the placement tables are
  // written by the mover on this thread, so this is the only thread allowed to read them; the bus
  // takes its lock with try_lock and gives up rather than wait, so a frame the renderer happens to
  // be holding costs a skipped publish and not a stalled dispatch.
  //
  // It is called whether or not a dashboard is running. With no reader the copy still happens, and
  // one code path that is always taken is worth more than a branch that is only exercised under a
  // flag nobody sets when it matters.
  // Periodic saver for the learned heat plane. Called once per decode block, NOT from publish_run,
  // because publish_run only runs when a dashboard is attached and a serving process usually has
  // none — the checkpoint must not depend on the dashboard. Cheap: a 60 KiB fwrite every
  // --placement-save-secs at most, and the heat plane is only read on this (the dispatch) thread.
  std::chrono::steady_clock::time_point placement_saved_at{};
  auto maybe_save_placement = [&]() {
    if (!placement.engine_running()) return;
    const auto now = std::chrono::steady_clock::now();
    if (placement_saved_at.time_since_epoch().count() != 0 &&
        now - placement_saved_at < std::chrono::seconds(placement_save_secs))
      return;
    if (!placement_save_path.empty()) {
      std::string serr;
      // The stamp moves on SUCCESS, as it always has: a failing save path must not turn into one
      // write attempt per decode block.
      if (placement.save_heat_profile(placement_save_path, &serr)) placement_saved_at = now;
    } else {
      placement_saved_at = now;
    }
    // ---- the counters, on a timer ---------------------------------------------------------------
    //
    // engine_report() prints exactly these at exit, and the dashboard reads them through the bus,
    // but a serving process has neither: an HTTP run otherwise leaves NOTHING behind to explain its
    // throughput. Once per save interval is enough to see the exchange rate the strategy is tuned
    // against — and a starved count that is not zero says the pipeline, not the policy, is the
    // limit.
    //
    // The re-promotion RATE is not a pass/fail number, and printing it as one made a healthy
    // 24-hour run read as 99% thrash. `readmits` counts a promotion of an expert that was demoted
    // at least once, so with D distinct experts ever promoted out of P promotions the ratio is
    // bounded below by 1 - D/P and approaches that bound as the run lengthens. On this box P
    // reached 2.1M against D = 10.7k, i.e. 99.5% was arithmetic, not policy. What the guards
    // actually control is moves per unit of work: promotions and H2D per 1000 ticks. Print those.
    const PlacementEngineStats& es = placement.engine_stats();
    const double per1k = es.ticks ? 1000.0 / (double)es.ticks : 0.0;
    aff::ui::err("placement: %llu ticks, %llu promotions / %llu demotions (%.0f per 1000 ticks), "
                 "%llu re-promotions (%.0f%%, saturates at 1 - distinct/promotions), "
                 "%llu distinct, %llu refused, starved %llu slab / %llu pool; "
                 "%.2f GiB h2d (%.2f GiB per 1000 ticks), %.2f GiB d2h\n",
                 (unsigned long long)es.ticks, (unsigned long long)es.promotions,
                 (unsigned long long)es.demotions, (double)es.promotions * per1k,
                 (unsigned long long)es.readmits,
                 es.promotions ? 100.0 * (double)es.readmits / (double)es.promotions : 0.0,
                 (unsigned long long)es.distinct_promoted,
                 (unsigned long long)es.refused, (unsigned long long)es.starved_slab,
                 (unsigned long long)es.starved_pool, (double)es.h2d_bytes / 1073741824.0,
                 (double)es.h2d_bytes / 1073741824.0 * per1k,
                 (double)es.d2h_bytes / 1073741824.0);
  };
  auto publish_run = [&](uint64_t generated, uint64_t target, uint64_t prompt_tokens, uint64_t pos,
                         double decode_tok_s, double prefill_tok_s, double ms_block) {
    if (!dash.running()) return;
    dash.bus().publish([&](aff::ui::Snapshot& w) {
      const Model::PhaseProfile& p = model.profile();
      w.generated = generated;
      w.target = target;
      w.prompt_tokens = prompt_tokens;
      w.pos = pos;
      w.kv_capacity = kMaxKvPositions;
      w.decode_tok_s = decode_tok_s;
      w.prefill_tok_s = prefill_tok_s;
      w.ms_per_block = ms_block;
      w.blocks = p.blocks;
      w.drafted = p.drafted;
      w.accepted = p.accepted;
      // Marginal, one entry per position the draft has actually proposed at. Positions with no
      // observations are left out rather than drawn as zero, which reads as "never accepted".
      w.pos_valid = 0;
      for (uint32_t j = 0; j < kSpecTok && j < (uint32_t)aff::ui::kMaxSpecPos; ++j) {
        if (!p.pos_n[j]) break;
        w.pos_rate[j] = (double)p.pos_hit[j] / (double)p.pos_n[j];
        w.pos_valid = j + 1;
      }
      const PlacementEngineStats& es = placement.engine_stats();
      w.promotions = es.promotions;
      w.demotions = es.demotions;
      w.readmits = es.readmits;
      w.ssd_staged = es.ssd_staged;
      w.refused = es.refused;
      w.starved_slab = es.starved_slab;
      w.starved_pool = es.starved_pool;
      w.h2d_bytes = es.h2d_bytes;
      w.d2h_bytes = es.d2h_bytes;
      placement.snapshot_plane(&w.heat, &w.tier, &w.resident_per_layer);
      w.resident = 0;
      for (uint32_t r : w.resident_per_layer) w.resident += r;
      w.pool_gib = host_pool.stats().bytes / 1073741824.0;
      w.rss_gib = peak_rss_gib();

      w.phases.clear();
      if (aff::block_timed() && p.tokens) {
        const double n = (double)p.tokens;
        for (const auto& e : phase_rows(p))
          if (e.second.t > 0)
            w.phases.push_back({e.first, 1000.0 * e.second.t / n, e.second.wait_frac()});
        w.blocked_ms_per_token = 1000.0 * p.total_wait() / n;
      }
      w.drain_count = aff::drain_count().load(std::memory_order_relaxed);
      w.drain_max_ms = 1e-6 * (double)aff::drain_max_ns().load(std::memory_order_relaxed);
    });
  };
  publish_run(0, 0, 0, 0, 0, 0, 0);
  dash.stage(aff::ui::Stage::Ready, "loaded");

  // Prefill takes the prompt in one call and returns once; at a million positions that is minutes
  // with nothing on the screen, and the chunk hook is the only progress there is.
  //
  // ARMED ONLY AROUND A REAL PREFILL. The verify block is a forward_prefill too — one call a block,
  // a handful of tokens wide — so a hook left installed fires all through decode and leaves the
  // header reading "prefill 0 / 6 tokens" for the whole run.
  // A prompt jumps the position by thousands at once and can outrun any watermark, so prefill
  // commits for itself. This is the one place growth is synchronous, and it is between chunks
  // rather than inside a block.
  auto kv_reserve_for = [&](uint64_t upto) {
    std::string kerr;
    if (!dense_gpu.kv_commit_positions(upto, &kerr))
      aff::ui::fatal("kv cache: cannot back %llu positions: %s\n", (unsigned long long)upto,
                     kerr.c_str());
    dense_gpu.kv_note_position(upto);
  };

  auto watch_prefill = [&](bool on) {
    if (!on) { model.set_prefill_progress(nullptr, nullptr); return; }
    model.set_prefill_progress([](void* ctx, uint32_t done, uint32_t total) {
      auto* d = static_cast<aff::ui::Dashboard*>(ctx);
      d->stage(aff::ui::Stage::Prefill,
               std::to_string(done) + " / " + std::to_string(total) + " tokens",
               total ? (double)done / (double)total : -1.0);
    }, &dash);
  };

  // After the engine, so the residency map it writes is the one the first dispatch sees. Fatal if
  // the file cannot be opened: a --route-trace run that silently produces no trace is an hour of
  // GPU time spent on nothing.
  if (!route_trace_path.empty()) {
    if (!route_trace().open(route_trace_path, placement.n_layer(), placement.n_expert(),
                            c.n_expert_used)) {
      aff::ui::err("route trace: cannot open %s\n", route_trace_path.c_str());
      return 1;
    }
    std::vector<uint32_t> res;
    for (uint32_t l = 0; l < placement.n_layer(); ++l) {
      res.clear();
      for (uint32_t e = 0; e < placement.n_expert(); ++e)
        if (placement.resident(l, e)) res.push_back(e);
      route_trace().resident(l, res.data(), (uint32_t)res.size());
    }
    aff::ui::out("route trace: %s (%u layers, %u experts, top-%u)\n", route_trace_path.c_str(),
                placement.n_layer(), placement.n_expert(), c.n_expert_used);
  }

  // Not earlier: during the upload above the cards are already saturated and a heartbeat would only
  // take dispatch slots from it. See gpu/keepalive.h.
  GpuKeepalive keepalive;
  if (placement.enabled() && keepalive_us > 0 && !placement.devices().empty()) {
    keepalive.start(placement.devices(), keepalive_us);
    aff::ui::out("keepalive: %zu card(s), %.0f us heartbeat\n",
                placement.devices().size(), keepalive_us);
  }
#endif

  // Feeds an explicit token list and prints the top-k logits after the last one. This is what
  // tools/ref_forward.py compares against: an exact-id interface, so a tokenizer difference cannot
  // confound the comparison.
  if (dump_topk > 0) {
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < token_list.size(); ) {
      const size_t c = token_list.find(',', i);
      ids.push_back((uint32_t)std::strtoul(token_list.substr(i, c - i).c_str(), nullptr, 10));
      if (c == std::string::npos) break;
      i = c + 1;
    }
    SeqState st;
    model.init_state(&st, ids.size() + 8);
    std::vector<float> logits;
    if (!model.forward_prefill(ids.data(), (uint32_t)ids.size(), &st, nullptr, nullptr, &logits,
                               !no_routed))
      for (uint32_t id : ids) model.forward_token(id, &st, nullptr, nullptr, &logits, !no_routed);
    std::vector<uint32_t> order(logits.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + dump_topk, order.end(),
                      [&](uint32_t x, uint32_t y) { return logits[x] > logits[y]; });
    double sum = 0.0, amax = 0.0;
    for (float v : logits) { sum += v; amax = std::max(amax, (double)std::fabs(v)); }
    // Truncated: the id list runs to thousands when the point is to reach the indexer, and echoing
    // it in full buries the numbers the comparison is about.
    aff::ui::out("engine layers=%u tokens=%zu (%.40s%s) routed=%d topk=%u\n", c.n_layer, ids.size(),
                token_list.c_str(), token_list.size() > 40 ? "..." : "", no_routed ? 0 : 1,
                c.index_topk);
    for (int i = 0; i < dump_topk; ++i)
      aff::ui::out("%6u %.6f\n", order[i], logits[order[i]]);
    aff::ui::out("checksum %.6f %.6f\n", sum, amax);
    if (!logits_out.empty()) {
      FILE* f = std::fopen(logits_out.c_str(), "wb");
      if (f) { std::fwrite(logits.data(), 4, logits.size(), f); std::fclose(f); }
    }
    return 0;
  }

  if (kl_eval_mode) {
    if (kl_corpus_path.empty() || kl_out_bin.empty()) {
      aff::ui::err("fatal: --kl-eval requires <corpus_txt> and <out_bin>\n");
      return 1;
    }
    std::FILE* cf = std::fopen(kl_corpus_path.c_str(), "rb");
    if (!cf) {
      aff::ui::err("fatal: cannot open corpus file %s\n", kl_corpus_path.c_str());
      return 1;
    }
    std::string text;
    char chunk[65536];
    size_t nr;
    while ((nr = std::fread(chunk, 1, sizeof(chunk), cf)) > 0) text.append(chunk, nr);
    std::fclose(cf);

    std::vector<uint32_t> ids = tok.encode(text);
    aff::ui::out("kl-eval: tokenized %zu tokens from %s\n", ids.size(), kl_corpus_path.c_str());
    if (ids.size() < 8184) {
      aff::ui::err("fatal: corpus produced %zu tokens, need >= 8184\n", ids.size());
      return 1;
    }
    const uint32_t eval_len = 8184;
    kv_reserve_for(eval_len + 64);
    if (!model.forward_kl_eval(ids.data(), eval_len, kl_out_bin, 64)) {
      aff::ui::err("fatal: forward_kl_eval failed\n");
      return 1;
    }
    return 0;
  }

#ifdef AFF_WITH_HIP
  if (!calibrate_tokens_path.empty()) {
    std::FILE* cf = std::fopen(calibrate_tokens_path.c_str(), "rb");
    if (!cf) {
      aff::ui::err("fatal: cannot open --calibrate-tokens %s\n", calibrate_tokens_path.c_str());
      return 1;
    }
    std::fseek(cf, 0, SEEK_END);
    const long fbytes = std::ftell(cf);
    std::fseek(cf, 0, SEEK_SET);
    const uint64_t total_toks = fbytes > 0 ? (uint64_t)fbytes / sizeof(uint32_t) : 0;
    uint64_t total_chunks = calibrate_chunk_size ? (total_toks / calibrate_chunk_size) : 0;
    if (calibrate_max_chunks > 0 && total_chunks > calibrate_max_chunks)
      total_chunks = calibrate_max_chunks;
    const uint32_t start_chunk = placement.imatrix_loaded_chunks();
    if (start_chunk > 0 && start_chunk < total_chunks) {
      std::fseek(cf, (long)((uint64_t)start_chunk * calibrate_chunk_size * sizeof(uint32_t)), SEEK_SET);
      aff::ui::out("calibrate: resuming at chunk %u/%llu\n", start_chunk, (unsigned long long)total_chunks);
    }
    std::vector<uint32_t> chunk(calibrate_chunk_size);
    std::vector<float> logits;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t toks_done = 0;
    kv_reserve_for(calibrate_chunk_size + 16);
    for (uint32_t ci = start_chunk; ci < total_chunks; ++ci) {
      if (std::fread(chunk.data(), sizeof(uint32_t), calibrate_chunk_size, cf) != calibrate_chunk_size)
        break;
      SeqState st;
      model.init_state(&st, calibrate_chunk_size + 16);
      if (!model.forward_prefill(chunk.data(), calibrate_chunk_size, &st, nullptr, nullptr, &logits, true)) {
        aff::ui::err("fatal: forward_prefill failed at calibration chunk %u\n", ci);
        std::fclose(cf);
        return 1;
      }
      placement.imatrix_flush_chunk();
      toks_done += calibrate_chunk_size;
      const uint32_t done_chunks = ci + 1;
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (done_chunks % 5 == 0 || done_chunks == total_chunks) {
        aff::ui::err("calibrate: chunk %u/%llu (%llu tok, %.1f tok/s, %.1f s elapsed)\n",
                     done_chunks, (unsigned long long)total_chunks,
                     (unsigned long long)((uint64_t)done_chunks * calibrate_chunk_size),
                     toks_done / std::max(el, 1e-6), el);
      }
      if (!imatrix_out_path.empty() && imatrix_save_chunks > 0 &&
          (done_chunks % imatrix_save_chunks == 0 || done_chunks == total_chunks)) {
        std::string serr;
        if (!placement.imatrix_save_gguf(imatrix_out_path, calibrate_tokens_path,
                                         done_chunks, calibrate_chunk_size, &serr)) {
          aff::ui::err("calibrate: save failed: %s\n", serr.c_str());
          std::fclose(cf);
          return 1;
        }
        aff::ui::err("calibrate: saved %s (%u chunks, %llu tokens)\n",
                     imatrix_out_path.c_str(), done_chunks,
                     (unsigned long long)((uint64_t)done_chunks * calibrate_chunk_size));
      }
    }
    std::fclose(cf);
    persist_placement();
    return 0;
  }
#endif

  // The phase breakdown, for whichever half of the run just finished. A single dump at the end of
  // a run only ever describes decode, because prefill's counters are reset unread, which leaves the
  // longer of the two phases undecomposed.
  auto dump_profile = [&](const char* label) {
    const Model::PhaseProfile& p = model.profile();
    const double n = (double)std::max<uint64_t>(1, p.tokens), tot = p.total();
    aff::ui::out("\n%s phase breakdown (%llu tokens, %.2f ms/token measured, "
                "%.0f%% of it blocked on the cards)\n", label,
                (unsigned long long)p.tokens, 1000.0 * tot / n,
                tot > 0 ? 100.0 * p.total_wait() / tot : 0.0);
    const std::vector<std::pair<const char*, Model::PhaseProfile::Ph>> ph = phase_rows(p);
#ifdef AFF_WITH_HIP
    // Under static placement a non-zero ssd figure means the RAM budget did not cover the
    // complement. Under the placement engine it means the strategy put experts there by design.
    // Either way it should never be a surprise, which is what the counter is for.
    if (host_pool.enabled() && host_pool.stats().ssd_reads)
      aff::ui::out("  %-28s %8llu demand reads from disk (%llu experts on the ssd tier)\n",
                  "ssd tier:", (unsigned long long)host_pool.stats().ssd_reads,
                  (unsigned long long)host_pool.stats().ssd);
#endif
    // How many drains, and how long each waited: this separates "the host round trip is the
    // problem" from "the card has that much work to do", and the two want opposite fixes. A drain
    // averaging microseconds is a synchronisation to remove; one averaging milliseconds is a
    // dependency, and the only way to shorten it is to give the card less to do.
    //
    // The obvious reading of a 100%-wait phase is "stop synchronising", but layer L's routing
    // depends on layer L's activation, which depends on layer L-1's routed experts — the wait is
    // the model's own chain. Device-side dispatch removes the round trip on top (one host wakeup, a
    // 48 KB copy and seven launches, per layer per block rather than per token), not the chain.
    //
    // A delta since the previous dump: the counter is process-global and reset_profile() between
    // prefill and decode does not touch it.
    {
      static uint64_t seen = 0;
      const uint64_t all = aff::drain_count().load(std::memory_order_relaxed);
      const uint64_t nd = all - seen;
      seen = all;
      if (nd) {
        // The max and the over-10 ms count, not just the mean. A decode can contain a handful of
        // whole-machine stalls of hundreds of milliseconds each, which move the average by a
        // fraction of a millisecond and are invisible in it. Whether the engine has
        // them without a profiler attached decides whether they are the largest item in decode or
        // an artefact of measuring, and the mean cannot say which.
        aff::ui::out("  %-32s %9llu drains, %.3f ms each on average, worst %.1f ms at #%llu, "
                    "%llu over 10 ms\n",
                    "stream drains:", (unsigned long long)nd, 1000.0 * p.total_wait() / (double)nd,
                    1e-6 * (double)aff::drain_max_ns().load(std::memory_order_relaxed),
                    (unsigned long long)aff::drain_max_at().load(std::memory_order_relaxed),
                    (unsigned long long)aff::drain_slow().load(std::memory_order_relaxed));
        aff::drain_max_ns().store(0, std::memory_order_relaxed);
        aff::drain_slow().store(0, std::memory_order_relaxed);
        aff::drain_max_at().store(0, std::memory_order_relaxed);
      }
    }
    // ---- and the same total, split by WHERE ------------------------------------------------------
    //
    // The aggregate above answers "how much"; this answers "which", and only the second one can say
    // whether a wait was removed or merely moved. Two stalls under one name absorb each other:
    // remove either and the other takes on the identical wait, which against a single counter reads
    // as no change at all.
    //
    // A stream drain is one of at least eight ways this thread can stop. The rows that are not
    // drains are the ones a drain counter cannot see: the pinned ring's event sync, the SSD
    // tier's pread, and a `hipMemcpyAsync` from pageable memory, which is host-synchronous at these
    // sizes while looking like an async copy that cost nothing.
    //
    // Deltas since the previous dump, and zero rows are omitted — the target for each row is zero,
    // so a short table is the result and a long one is the work list.
    {
      static uint64_t seen_ns[(size_t)aff::BlockSite::kCount] = {};
      static uint64_t seen_ct[(size_t)aff::BlockSite::kCount] = {};
      bool any = false;
      for (size_t i = 0; i < (size_t)aff::BlockSite::kCount; ++i) {
        aff::BlockStat& b = aff::block_stats()[i];
        const uint64_t ct = b.count.load(std::memory_order_relaxed) - seen_ct[i];
        if (!ct) continue;
        const uint64_t ns = b.ns.load(std::memory_order_relaxed) - seen_ns[i];
        if (!any) {
          aff::ui::out("  %-32s %10s %9s %10s %9s\n", "blocked, by site:", "calls", "a token",
                      "ms/token", "worst ms");
          any = true;
        }
        aff::ui::out("  %-32s %10llu %9.1f %9.3f %9.1f\n", aff::block_site_name((aff::BlockSite)i),
                    (unsigned long long)ct, (double)ct / n, 1000.0 * 1e-9 * (double)ns / n,
                    1e-6 * (double)b.max_ns.load(std::memory_order_relaxed));
        b.max_ns.store(0, std::memory_order_relaxed);
      }
      for (size_t i = 0; i < (size_t)aff::BlockSite::kCount; ++i) {
        seen_ct[i] = aff::block_stats()[i].count.load(std::memory_order_relaxed);
        seen_ns[i] = aff::block_stats()[i].ns.load(std::memory_order_relaxed);
      }
    }
    // Read the wait column first. A row that is nearly all wall time is code to make faster; a row
    // that is nearly all wait is a queue, and what to fix is whatever is in it.
    aff::ui::out("  %-32s %10s %7s %10s\n", "", "ms/token", "share", "of it wait");
    for (const auto& e : ph)
      aff::ui::out("  %-32s %9.2f ms %6.1f%% %9.0f%%\n", e.first, 1000.0 * e.second.t / n,
                  tot > 0 ? 100.0 * e.second.t / tot : 0.0, 100.0 * e.second.wait_frac());
  };

  // What the block loop needs to turn its own counters into the header's numbers, and cannot know
  // for itself: which call it is inside, what that call is aiming at, and when it started. Set by
  // whichever caller is about to run a decode — the one-shot path and the server both.
  struct RunView {
    uint64_t prompt_tokens = 0, target = 0, base_hist = 0;
    double prefill_rate = 0;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  } run_view;
  // Assigned once the listener has a port; read by the request handler when it returns to idle.
  std::string serve_addr;

  // ---- greedy speculative decode, shared by one-shot and the server ------------------------------
  //
  // ONE COPY, shared by one-shot and the server. A second loop drifts from this one: the
  // single-token `forward_token` path aborts in the dense matvec the moment a shard is preshuffled
  // for the W8A8 GEMM, which every shipped container is, so a caller left on it fails on its first
  // generated token while a caller on the block path is fine. Two loops that are "the same decode"
  // until one of them is left behind is exactly that hazard.
  //
  // GREEDY, and not by omission: `BlockOut` returns each position's argmax and deliberately not its
  // logits (the block head's plane is kNarrowTok wide, and a block of logits is megabytes over
  // PCIe). Sampling would need the head to return them. Greedy speculation is bit-identical to
  // greedy decode by construction, so this is exactly temperature 0 — the caller is told rather
  // than quietly given something else.
  //
  // ---- the engine step lock ---------------------------------------------------------------------
  //
  // Sequence state is per SLOT since --slots, but the per-step scratch is not: one set of staging
  // buffers, one prefill arena, one indexer score plane. So requests may be in flight together and
  // their STEPS may not overlap. This is held across one step — a prefill chunk, or one speculative
  // block — and released around anything that waits on the network, so a slow reader cannot stall
  // the cards.
  std::mutex engine_mu;
  auto activate_slot = [&](uint32_t s) -> bool {
    return dense_gpu.set_slot(s);
  };
  // Context-bucketed adaptive verification EMAs (<32K, 32K..128K, >=128K), seeded across turns.
  struct SpecEmaBucket {
    std::mutex mu;
    bool initialized = false;
    enum : uint32_t { kMaxQ = aff::kSpecTok + 1 };
    float surv_ema[kMaxQ] = {};
    float conf_pred_ema[kMaxQ] = {};
    float conf_act_ema[kMaxQ] = {};
    float cost_ema[kMaxQ] = {};
    uint32_t cost_samples[kMaxQ] = {};
  };
  SpecEmaBucket spec_ema_buckets[3];
  // 8-entry LRU LCP pool of SuffixDraftIndex instances so consecutive agent turns
  // (e.g. 64K -> 140K) reuse prefix automaton state and only append delta tokens.
  aff::SuffixSessionPool suffix_pool;
  const bool persist_spec_ema = [] {
    const char* s = std::getenv("AFF_PERSIST_SPEC_EMA");
    return s && *s && std::strcmp(s, "0") != 0;
  }();
  auto launch_suffix_acquire = [&](const std::vector<uint32_t>& seq, const SamplerConfig* sc_opt)
      -> std::future<aff::SuffixSessionPool::Lease> {
    const char* v = std::getenv("AFF_DRAFT_SUFFIX");
    const bool draft_sfx_on = !(v && *v && std::strcmp(v, "0") == 0);
    const bool need = draft_sfx_on || (sc_opt && sc_opt->dry_delta > 0.0f && sc_opt->dry_ngram > 0);
    if (!need || seq.size() < 256u) return {};
    return std::async(std::launch::async, [&suffix_pool, seq]() {
      return suffix_pool.acquire(seq, 1ull);
    });
  };
  // `emit` takes each accepted token and returns false to stop. Returns how many were emitted.
  auto spec_decode = [&](uint32_t slot, SeqState& st, const Model::BlockOut& seed_blk, uint32_t first,
                         std::vector<uint32_t>& hist, uint32_t max_new, bool ignore_eos_,
                         const std::function<bool(uint32_t)>& emit,
                         const SamplerConfig* sc = nullptr,
                         // Teacher forcing, and a PARAMETER rather than a capture because this
                         // lambda is defined above where `force_ids` is parsed. Only ever non-null
                         // from the one-shot benchmark path; the server never forces.
                         const std::vector<uint32_t>* force = nullptr,
                         ThinkingBudget* budget = nullptr,
                         const std::function<bool()>& check_think_closed = nullptr,
                         const std::function<void(uint32_t)>& on_think_ckpt = nullptr,
                         const size_t* dry_floor = nullptr,
                         std::future<aff::SuffixSessionPool::Lease>* pre_sfx_fut = nullptr) -> uint32_t {
    const uint32_t B = dspark_on ? c.dspark_block : 0u;
    const bool draft_on = dspark_on && c.dspark_block > 0;
    (void)aff::pin_thread_numa0();
    // Sized from the checkpoint, not from B: dspark_draft writes dspark_block_size ids through this
    // pointer and takes no count, so the buffer's length must come from where the writer's does,
    // and at least aff::kSpecTok - 1 so SuffixDecoding proposals up to 15 tokens fit cleanly.
    std::vector<uint32_t> draft(
        std::max<size_t>(c.dspark_block ? c.dspark_block : 1u, aff::kSpecTok - 1u));
    std::vector<uint32_t> fed(aff::kSpecTok);
    std::vector<uint8_t> match(aff::kSpecTok - 1u);
    Model::BlockOut vb;
    // Sampling is the model card's operating point (temperature 1.0, top_p 0.95); greedy is what a
    // caller gets by passing nothing, and is still what the benchmarks that need a fixed stream use.
    std::mt19937_64 rng(sc ? sc->seed : 0ull);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const bool repeat_penalty_dynamic = [] {
      const char* s = std::getenv("AFF_REPEAT_PENALTY_DYNAMIC");
      return !s || !*s || std::strcmp(s, "0") != 0;
    }();
    auto refresh_penalty_ids = [&]() {
      if (sc && sc->repeat_penalty != 1.0f && sc->repeat_last_n) {
        const size_t take = std::min<size_t>(hist.size(), sc->repeat_last_n);
        vb.penalty_ids.assign(hist.end() - (std::ptrdiff_t)take, hist.end());
        auto is_penalty_exempt = [&](uint32_t id) {
          if (tok.eos() >= 0 && id == (uint32_t)tok.eos()) return true;
          for (int32_t mid : think_marker_ids)
            if (mid >= 0 && id == (uint32_t)mid) return true;
          return is_dry_exempt(id);
        };
        vb.penalty_ids.erase(
            std::remove_if(vb.penalty_ids.begin(), vb.penalty_ids.end(), is_penalty_exempt),
            vb.penalty_ids.end());
      } else {
        vb.penalty_ids.clear();
      }
    };
    if (sc) {
      vb.sample = true;
      vb.temperature = sc->temperature;
      vb.top_p = sc->top_p;
      vb.top_k = sc->top_k;
      vb.min_p = sc->min_p;
      vb.repeat_penalty = sc->repeat_penalty;
      // The window is the tail of the sequence as it stands BEFORE this block, which already ends
      // with the seed token `next` — hist is appended to only after a block is accepted. It
      // therefore penalises what the model has already said, never a proposal it has not committed
      // to, which is the same set a host sampler would see (`sampler.cpp` reads `history`).
      refresh_penalty_ids();
      // DRY is computed per block, below: the suffix n-gram moves with every accepted token.
      vb.dry_delta = sc->dry_delta;
    }
    const size_t gen_start_pos = hist.size();
    const bool dry_gen_only = [] {
      const char* s = std::getenv("AFF_DRY_GEN_ONLY");
      return !s || !*s || std::strcmp(s, "0") != 0;
    }();
    const bool draft_suffix_on = [] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX");
      return !(v && *v && std::strcmp(v, "0") == 0);
    }();
    const bool need_suffix_idx =
        draft_suffix_on || (sc && sc->dry_delta > 0.0f && sc->dry_ngram > 0);
    aff::SuffixSessionPool::Lease sfx_lease;
    if (need_suffix_idx) {
      if (pre_sfx_fut && pre_sfx_fut->valid()) {
        sfx_lease = pre_sfx_fut->get();
      } else {
        sfx_lease = suffix_pool.acquire(hist, 1ull);
      }
    }
    aff::SuffixDraftIndex* suffix_idx = need_suffix_idx ? &sfx_lease.index() : nullptr;
    std::vector<uint32_t> dry_probe_ngram;
    // DRY ids for THIS block: the tokens that continued a repeated key.
    //
    // The signal is how often the CURRENT suffix key has already occurred in the recent window.
    // A cycle in this model is not exactly periodic — "Hmm — hmm / Hmm — run" comes back with
    // variations ("and then sign", "pause") — so a periodicity test sees nothing, while the key
    // still recurs dozens of times and the same handful of tokens keep following it.
    //
    // The key is deliberately LONG. At four tokens the key `(\n        return self.` matched eight
    // times in a class of eight generated getters and the continuation `a` was suppressed, which
    // wrote `self.5`. At eight tokens the key carries the method's own digit, so a systematically
    // varied passage never matches and only a real loop does.
    auto dry_ids_for = [&](std::vector<uint32_t>& out) {
      out.clear();
      if (!(sc && sc->dry_delta > 0.0f && sc->dry_ngram)) return;
      const size_t ng = sc->dry_ngram;
      if (hist.size() <= ng + 1) return;
      const size_t end = hist.size();
      // O(1) fast-path: if Rust SAM match_len < ng, the trailing ng-gram never occurred earlier.
      if (suffix_idx && suffix_idx->rust_sam_active() && suffix_idx->match_len() < ng) return;
      size_t lo = end > (size_t)sc->dry_window + ng ? end - (size_t)sc->dry_window - ng : 0;
      if (dry_gen_only) {
        size_t floor_pos = gen_start_pos;
        if (dry_floor && *dry_floor > floor_pos) floor_pos = *dry_floor;
        lo = std::max(lo, floor_pos);
      }
      if (end <= lo + ng) return;
      const size_t need = std::max<size_t>(2, sc->dry_min_repeats);
      std::vector<std::pair<uint32_t, uint32_t>> cont;   // (token, times it followed the key)
      uint32_t occurrences = 0;
      for (size_t i = lo; i + ng < end; ++i) {
        bool same = true;
        for (size_t k = 0; k < ng; ++k)
          if (hist[i + k] != hist[end - ng + k]) { same = false; break; }
        if (!same) continue;
        ++occurrences;
        const uint32_t nx = hist[i + ng];
        if (is_dry_exempt(nx))
          continue;            // never suppress structural markers or EOS
        bool found = false;
        for (auto& c : cont)
          if (c.first == nx) { ++c.second; found = true; break; }
        if (!found) cont.push_back({nx, 1u});
      }
      if (occurrences >= need) {
        auto in_prompt = [&](uint32_t nx) -> bool {
          if (gen_start_pos <= ng) return false;
          if (suffix_idx && suffix_idx->rust_sam_active()) {
            // O(ng) SAM lookup via first_endpos <= gen_start_pos instead of O(prompt_len) scan.
            dry_probe_ngram.resize(ng + 1);
            for (size_t k = 0; k < ng; ++k) dry_probe_ngram[k] = hist[end - ng + k];
            dry_probe_ngram[ng] = nx;
            return suffix_idx->contains_ngram_before(dry_probe_ngram.data(), ng + 1,
                                                     gen_start_pos);
          }
          const uint32_t k0 = hist[end - ng];
          for (size_t i = 0; i + ng < gen_start_pos; ++i) {
            if (hist[i] != k0 || hist[i + ng] != nx) continue;
            bool same = true;
            for (size_t k = 1; k < ng; ++k)
              if (hist[i + k] != hist[end - ng + k]) { same = false; break; }
            if (same) return true;
          }
          return false;
        };
        const bool in_think = budget && !budget->settled();
        for (const auto& c : cont) {
          const size_t req_c =
              (dry_gen_only && !in_think && in_prompt(c.first)) ? (need * 2) : need;
          if (c.second >= req_c) out.push_back(c.first);
        }
      }
      static const bool dry_dbg = std::getenv("AFF_DRY_DEBUG") != nullptr;
      if (dry_dbg)
        aff::ui::err("dry: hist %zu ng %zu occ %u cont %zu kept %zu delta %.1f\n", hist.size(), ng,
                     occurrences, cont.size(), out.size(), (double)sc->dry_delta);
    };
    const bool slot_dbg = std::getenv("AFF_SLOT_DEBUG") != nullptr;
    uint64_t tap_hash_prev = 0, kv_hash_prev = 0;
    const uint32_t dbg_layer = dense_gpu.kv_layers_debug() ? dense_gpu.kv_layers_debug() - 1u : 0u;
    uint32_t my_blocks = 0, my_accepted = 0;   // LOCAL, not model.profile(): uncontaminated
    // Optional speculative backoff (AFF_SPEC_BACKOFF=N, default 0 = off). After N consecutive
    // drafted blocks that accepted nothing, take one plain undrafted step: the draft's three stages
    // and the 6-wide verify cost the most exactly where the draft predicts worst, and a run it
    // cannot follow pays for both. One skipped block then retries, so a lone hit is not missed.
    const char* backoff_env = std::getenv("AFF_SPEC_BACKOFF");
    const uint32_t kBackoff = backoff_env ? (uint32_t)std::strtoul(backoff_env, nullptr, 10) : 0u;
    // Optional confidence gating (AFF_SPEC_CONF_T=T, default 0 = off). The DSpark confidence head
    // scores each drafted token; verifying only the prefix the draft is confident about narrows the
    // target's block. Output-identical by construction — the accept rule is still exact agreement,
    // and a proposal dropped here would at most have lengthened the block — so this only trades
    // tokens-per-block against target compute. AFF_SPEC_CONF_DEBUG prints the raw scores to
    // calibrate T. Off unless T > 0, and the head must be bound.
    const char* conf_env = std::getenv("AFF_SPEC_CONF_T");
    const float kConfT = conf_env ? (float)std::strtod(conf_env, nullptr) : 0.0f;
    const bool conf_dbg = std::getenv("AFF_SPEC_CONF_DEBUG") != nullptr;
    // Cost-aware adaptive verify width (ported from Lucebox AdaptiveSpecWidth).
    // Width q = nd + 1 (seed + nd draft candidates, q in [2, B+1]).
    // Online per-depth calibration tracks EMA of predicted confidence vs actual acceptance,
    // and online per-width cost EMA tracks step latency (ms) per width q.
    const char* aw_env = std::getenv("AFF_ADAPTIVE_WIDTH");
    const bool adaptive_width_on = (!aw_env || !*aw_env || std::strcmp(aw_env, "0") != 0) && kConfT <= 0.0f;
    const char* aq1_env = std::getenv("AFF_DRAFT_ADAPTIVE_Q1");
    const bool adaptive_q1_on = aq1_env && *aq1_env && std::strcmp(aq1_env, "0") != 0;
    // SuffixDecoding empirical n-gram drafting and adaptive draft depth stop.
    const int sfx_min_match = [] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_MIN_MATCH");
      if (!v || !*v) return 4;
      char* end = nullptr;
      const long x = std::strtol(v, &end, 10);
      if (end == v) return 4;
      return (int)std::clamp<long>(x, 1L, (long)aff::SuffixDraftIndex::kMaxMinMatch);
    }();
    const float sfx_min_score = [] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_MIN_SCORE");
      if (!v || !*v) return 0.35f;
      char* end = nullptr;
      const float x = std::strtof(v, &end);
      return (end != v && std::isfinite(x)) ? std::max(0.0f, x) : 0.35f;
    }();
    const uint32_t sfx_max = [] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_MAX");
      if (!v || !*v) return 12u;
      char* end = nullptr;
      const long x = std::strtol(v, &end, 10);
      if (end == v) return 12u;
      return (uint32_t)std::clamp<long>(x, 1L, (long)(aff::kSpecTok - 1u));
    }();
    const uint32_t sfx_burst_max = [sfx_max] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_BURST_MAX");
      if (!v || !*v) return sfx_max;
      char* end = nullptr;
      const long x = std::strtol(v, &end, 10);
      if (end == v) return sfx_max;
      return (uint32_t)std::clamp<long>(x, (long)sfx_max, (long)(aff::kSpecTok - 1u));
    }();
    const uint32_t sfx_burst_hi = [sfx_burst_max] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_BURST_HI");
      const uint32_t def = std::clamp<uint32_t>(15u, sfx_burst_max, aff::kSpecTok - 1u);
      if (!v || !*v) return def;
      char* end = nullptr;
      const long x = std::strtol(v, &end, 10);
      if (end == v) return def;
      return (uint32_t)std::clamp<long>(x, (long)sfx_burst_max, (long)(aff::kSpecTok - 1u));
    }();
    const float sfx_min_expect = [] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_MIN_EXPECT");
      if (!v || !*v) return 2.0f;
      char* end = nullptr;
      const float x = std::strtof(v, &end);
      return (end != v && std::isfinite(x)) ? std::max(0.0f, x) : 2.0f;
    }();
    const bool draft_suffix_dynamic_on = [] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_DYNAMIC");
      return !(v && *v && std::strcmp(v, "0") == 0);
    }();
    const float sfx_gain = [] {
      const char* v = std::getenv("AFF_DRAFT_SUFFIX_GAIN");
      if (!v || !*v) return 1.05f;
      char* end = nullptr;
      const float x = std::strtof(v, &end);
      return (end != v && std::isfinite(x)) ? std::max(0.5f, x) : 1.05f;
    }();
    const bool draft_depth_stop_on = [] {
      const char* v = std::getenv("AFF_DRAFT_DEPTH_STOP");
      return !(v && *v && std::strcmp(v, "0") == 0);
    }();
    aff::SuffixGate sfx_gate;
    sfx_gate.reset();
    std::vector<int32_t> suffix_buf(aff::kSpecTok);
    // Cactus rejection sampling with escape mixture, length-fade and acceptance cap (AFF_CACTUS_DELTA, default 0 = off; AFF_CACTUS_ESCAPE, default 0.25).
    const aff::CactusParams cactus_params = aff::CactusParams::from_env();
    constexpr uint32_t kMaxQ = aff::kSpecTok + 1;
    static_assert(SpecEmaBucket::kMaxQ == kMaxQ, "SpecEmaBucket size must match kMaxQ");
    float surv_ema[kMaxQ] = {1.0f, 0.75f, 0.60f, 0.48f, 0.38f, 0.30f, 0.24f, 0.19f};
    float conf_pred_ema[kMaxQ] = {1.0f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
    float conf_act_ema[kMaxQ]  = {1.0f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
    // Seed relative step costs (ms) for q = 0..7 on dual R9700 hybrid PCIe tier:
    // narrower verify touches proportionally fewer non-resident PCIe experts per layer.
    float cost_ema[kMaxQ] = {0.0f, 48.0f, 68.0f, 82.0f, 95.0f, 108.0f, 120.0f, 132.0f};
    for (uint32_t q = 8; q < kMaxQ; ++q) {
      surv_ema[q] = (q == 8) ? 0.15f : surv_ema[q - 1] * 0.8f;
      conf_pred_ema[q] = 0.75f;
      conf_act_ema[q] = 0.75f;
      cost_ema[q] = cost_ema[7] + 12.0f * (float)(q - 7);
    }
    uint32_t cost_samples[kMaxQ] = {};
    uint32_t cost_last_step[kMaxQ] = {};
    const char* cr_env = std::getenv("AFF_ADAPTIVE_COST_RESCALE");
    const bool adaptive_cost_rescale_on = !(cr_env && *cr_env && std::strcmp(cr_env, "0") == 0);
    const size_t ema_bucket_idx = st.pos < 32768u ? 0u : (st.pos < 131072u ? 1u : 2u);
    if (persist_spec_ema && adaptive_width_on) {
      SpecEmaBucket& b = spec_ema_buckets[ema_bucket_idx];
      std::lock_guard<std::mutex> lk(b.mu);
      if (b.initialized) {
        for (uint32_t qi = 0; qi < kMaxQ; ++qi) {
          surv_ema[qi] = b.surv_ema[qi];
          conf_pred_ema[qi] = b.conf_pred_ema[qi];
          conf_act_ema[qi] = b.conf_act_ema[qi];
          cost_ema[qi] = b.cost_ema[qi];
          cost_samples[qi] = b.cost_samples[qi];
        }
      }
    }
    const char* probe_env = std::getenv("AFF_SPEC_PROBE_NEIGHBOR");
    const bool probe_neighbor_on = probe_env && *probe_env && std::strcmp(probe_env, "0") != 0;
    bool probe_in_flight = false;
    uint32_t probe_phase = 0; // 0..3 anchor, 4..7 neighbor
    uint32_t probe_anchor_q = 0;
    uint32_t probe_target_q = 0;
    uint32_t steps_since_probe = 0;
    std::vector<float> probe_samples_anchor;
    std::vector<float> probe_samples_target;
    float cost_row_exact_ema[kMaxQ] = {};
    uint32_t cost_row_exact_samples[kMaxQ] = {};
    bool last_clean_accept = false;
    uint32_t zero_run = 0;
    uint32_t depth_stop_skips = 0;
    uint32_t seed_n = seed_blk.tap_rows, seed_pos0 = seed_blk.tap_pos0;
    uint32_t next = first, generated = 0;
    bool stop = false;
    std::vector<double> accept_u;
    accept_u.reserve(aff::kSpecTok);
    while (generated < max_new && !stop) {
      if (suffix_idx) suffix_idx->append_delta(hist.data(), hist.size());
      if (sc) {
        if (repeat_penalty_dynamic) refresh_penalty_ids();
        dry_ids_for(vb.dry_ids);
      }
      // ONE BLOCK is one step. Taken here and dropped right after `rollback`, which is the last
      // thing in the iteration that touches the device: everything below it is host bookkeeping and
      // the emit callback, and emit writes to a socket.
      std::unique_lock<std::mutex> step(engine_mu);
      const auto step_t0 = std::chrono::steady_clock::now();
      if (!activate_slot(slot)) {
        aff::ui::fatal("fatal: slot %u out of range\n", slot);
        std::abort();
      }
      if (slot_dbg && draft_on && seed_n) {
        const uint64_t now = dense_gpu.tap_hash_debug();
        if (tap_hash_prev && now != tap_hash_prev)
          aff::ui::err("slot %u: TAP CHANGED between blocks (%016llx -> %016llx)\n", slot,
                       (unsigned long long)tap_hash_prev, (unsigned long long)now);
        else if (tap_hash_prev)
          aff::ui::err("slot %u: tap intact across the gap (%016llx)\n", slot,
                       (unsigned long long)now);
        const uint64_t kvnow = dense_gpu.kv_hash_debug(dbg_layer);
        if (kv_hash_prev && kvnow != kv_hash_prev)
          aff::ui::err("slot %u: DRAFT KV CHANGED between blocks (%016llx -> %016llx)\n", slot,
                       (unsigned long long)kv_hash_prev, (unsigned long long)kvnow);
        else if (kv_hash_prev)
          aff::ui::err("slot %u: draft kv intact\n", slot);
      }
      if (draft_on && seed_n && !model.dspark_seed(seed_n, seed_pos0)) {
        aff::ui::fatal("fatal: dspark_seed refused %u positions at %u\n", seed_n, seed_pos0);
        std::abort();
      }
      // Position 0 leaves the draft's window nothing to look at, which happens only for a
      // single-token prompt. One unspeculated block gets past it.
      const uint32_t rem_out = max_new - generated;
      uint32_t nd = 0;
      bool used_suffix = false;
      const bool forcing = budget && budget->injecting();
      const bool has_force = force && !force->empty();
      const bool skip_draft = !forcing && kBackoff && zero_run >= kBackoff;
      if (forcing) {
        nd = (uint32_t)std::min<std::size_t>(
            {budget->pending_close_tokens(), (std::size_t)B, (std::size_t)(rem_out - 1u)});
      } else if (!has_force && rem_out > 1u) {
        const uint32_t max_nd = std::min<uint32_t>(aff::kSpecTok - 1u, rem_out - 1u);
        const bool dspark_eligible = draft_on && st.pos && !skip_draft;
        if (draft_suffix_on && suffix_idx && max_nd >= (uint32_t)sfx_min_match) {
          const size_t cur_mlen = suffix_idx->match_len();
          const bool burst_ok = aff::suffix_gate_v2_enabled() && sfx_gate.good_steps >= 2u &&
                                sfx_gate.miss_streak == 0u && sfx_gate.acc_ema >= 0.85f &&
                                cur_mlen >= 12u;
          const bool burst_hi_ok = burst_ok && sfx_gate.good_steps >= 3u &&
                                   sfx_gate.acc_ema >= 0.94f && cur_mlen >= 16u;
          const uint32_t eff_sfx_max =
              burst_hi_ok ? sfx_burst_hi : (burst_ok ? sfx_burst_max : sfx_max);
          auto prop = suffix_idx->propose(
              hist, 1ull, sfx_min_match,
              (int)std::min<uint32_t>(eff_sfx_max, max_nd), sfx_min_score, suffix_buf.data());
          bool accept_suffix = false;
          if (draft_suffix_dynamic_on) {
            const uint32_t max_d = std::min<uint32_t>(B, kMaxQ - 1u);
            float dspark_exp_acc = 0.0f;
            for (uint32_t d = 1; d <= max_d; ++d) dspark_exp_acc += surv_ema[d];
            const float dspark_cost_ms = cost_ema[std::min<uint32_t>(B + 1u, kMaxQ - 1u)];
            const uint32_t prop_nd =
                std::min<uint32_t>(prop.n > 0 ? static_cast<uint32_t>(prop.n) : 0u, max_nd);
            const float raw_sfx_ms = cost_ema[std::min<uint32_t>(prop_nd + 1u, kMaxQ - 1u)];
            // Suffix proposals skip GPU DSpark drafting (~20 ms across 3 stages + Markov head).
            const float sfx_cost_ms = aff::suffix_gate_v2_enabled()
                ? std::max(raw_sfx_ms - 20.0f, cost_ema[1])
                : raw_sfx_ms;
            accept_suffix = sfx_gate.should_preempt(prop, sfx_min_match, sfx_min_expect,
                                                    dspark_eligible, dspark_exp_acc,
                                                    dspark_cost_ms, sfx_cost_ms, sfx_gain);
          } else {
            accept_suffix = (prop.n >= sfx_min_match && prop.expect >= sfx_min_expect);
          }
          if (accept_suffix) {
            nd = std::min<uint32_t>((uint32_t)prop.n, max_nd);
            used_suffix = true;
            for (uint32_t i = 0; i < nd; ++i)
              draft[i] = static_cast<uint32_t>(suffix_buf[i]);
          }
        }
        if (!used_suffix && dspark_eligible) {
          sfx_gate.observe_dspark();
          bool depth_stop = false;
          if (draft_depth_stop_on && !probe_in_flight) {
            if (adaptive_width_on && B >= 2 && my_blocks >= 4 &&
                cost_samples[1] >= 4 && cost_samples[2] >= 4 &&
                surv_ema[1] < 0.25f &&
                (1.0f + surv_ema[1]) / std::max(cost_ema[2], 1.0f) <
                    1.0f / std::max(cost_ema[1], 1.0f)) {
              if ((depth_stop_skips & 7u) != 7u) {
                depth_stop = true;
                ++depth_stop_skips;
              } else {
                depth_stop_skips = 0u;
              }
            } else if (kBackoff == 0u && zero_run >= 2u) {
              depth_stop = true;
            }
          }
          if (!depth_stop) {
            if (!model.dspark_draft(next, &st, draft.data())) {
              aff::ui::fatal("fatal: dspark_draft refused at position %u\n", st.pos);
              std::abort();
            }
            nd = std::min<uint32_t>(B, max_nd);
            const std::vector<float>& conf = model.dspark_confidence();
            // Confidence gating: verify only the prefix the draft is confident about. `nd` may fall to
            // 0, which is a plain one-token step through the same code. See the note at kConfT.
            if (kConfT > 0.0f) {
              if (conf.size() >= B) {
                uint32_t n2 = 0;
                while (n2 < B && conf[n2] >= kConfT) ++n2;
                nd = n2;
              }
            } else if (adaptive_width_on && B >= 2) {
              // Cost-aware adaptive width selection over q = 1..max_q (or 2..max_q if AFF_DRAFT_ADAPTIVE_Q1=0).
              const uint32_t max_q = std::min<uint32_t>({B + 1u, kMaxQ - 1u, max_nd + 1u});
              const uint32_t min_q = adaptive_q1_on ? 1u : 2u;
              float util[kMaxQ] = {};
              float best_u = -1.0f;
              uint32_t best_q = max_q;
              float survival = 1.0f;
              float exp_commits = 1.0f; // target bonus token at the accept frontier
              if (adaptive_q1_on) {
                // model.dspark_draft() already ran this step, so q=1 still pays the sunk draft cost.
                const float c1_raw = std::max(cost_ema[1], cost_ema[2] * 0.98f);
                util[1] = 1.0f / std::max(c1_raw, 1.0f);
                best_u = util[1];
                best_q = 1u;
              }
              for (uint32_t q = 2; q <= max_q; ++q) {
                const uint32_t d = q - 1; // candidate index 1..B (conf[d-1])
                float p_cond = 0.0f;
                if (d - 1 < conf.size()) {
                  const float scale = std::clamp(
                      conf_act_ema[d] / std::max(conf_pred_ema[d], 0.05f), 0.25f, 1.50f);
                  p_cond = std::clamp(conf[d - 1] * scale, 0.0f, 1.0f);
                  survival *= p_cond;
                } else {
                  const float prev_s = std::max(surv_ema[d - 1], 0.05f);
                  p_cond = std::clamp(surv_ema[d] / prev_s, 0.0f, 1.0f);
                  survival *= p_cond;
                }
                exp_commits += survival;
                const float c_ms = std::max(cost_ema[q], 1.0f);
                util[q] = exp_commits / c_ms;
                if (util[q] > best_u) {
                  best_u = util[q];
                  best_q = q;
                }
              }
              // After a clean all-accepted block, explore one wider width if within 3% utility.
              if (last_clean_accept && best_q < max_q && util[best_q + 1] >= best_u * 0.97f)
                best_q += 1;
              if (probe_neighbor_on) {
                if (!probe_in_flight) {
                  steps_since_probe++;
                  if (steps_since_probe >= 32) {
                    const uint32_t nbr = (best_q < max_q) ? best_q + 1 : best_q - 1;
                    if (nbr >= min_q) {
                      probe_in_flight = true;
                      probe_phase = 0;
                      probe_anchor_q = best_q;
                      probe_target_q = nbr;
                      probe_samples_anchor.clear();
                      probe_samples_target.clear();
                    }
                  }
                }
                if (probe_in_flight) {
                  const uint32_t run_q = (probe_phase < 4) ? probe_anchor_q : probe_target_q;
                  nd = run_q - 1;
                } else {
                  nd = best_q - 1;
                }
              } else {
                nd = best_q - 1;
              }
            }
            if (conf_dbg) {
              std::string cs;
              for (uint32_t i = 0; i < conf.size(); ++i)
                cs += std::to_string(conf[i]) + (i + 1 < conf.size() ? "," : "");
              aff::ui::err("spec-conf P=%u nd=%u conf=[%s]\n", st.pos, nd, cs.c_str());
            }
          }
        }
      }
      if (!forcing) nd = std::min(nd, rem_out - 1u);
      if (skip_draft && !used_suffix) zero_run = 0;   // this step was the backoff; draft again next block
      const uint32_t P = st.pos;
      if (slot_dbg && nd) {
        std::string ds;
        for (uint32_t i = 0; i < nd; ++i)
          ds += std::to_string(forcing ? (uint32_t)budget->pending_close_token(i) : draft[i]) +
                (i + 1 < nd ? "," : "");
        aff::ui::err("slot %u DRAFT P=%u next=%u -> [%s]%s\n", slot, P, next, ds.c_str(),
                     forcing ? " (forced)" : (used_suffix ? " (suffix)" : ""));
      }
      fed[0] = next;
      if (forcing) {
        for (uint32_t i = 0; i < nd; ++i) fed[1 + i] = (uint32_t)budget->pending_close_token(i);
      } else {
        for (uint32_t i = 0; i < nd; ++i) fed[1 + i] = draft[i];
      }
      // The proposals the target is asked to price, and the uniforms its draws use. Position j is
      // the target's prediction for fed[j+1], so that is the proposal at j; the last position has
      // none and is the bonus token.
      if (sc) {
        vb.query.assign(nd + 1, 0xFFFFFFFFu);
        vb.uniforms.assign(2u * (nd + 1), 0.0f);
        accept_u.resize(nd + 1);
        if (!forcing) {
          for (uint32_t j = 0; j < nd; ++j) vb.query[j] = fed[j + 1];
        }
        for (uint32_t j = 0; j <= nd; ++j) {
          vb.uniforms[2 * j + 0] = (float)uni(rng);
          vb.uniforms[2 * j + 1] = (float)uni(rng);
          accept_u[j] = uni(rng);
        }
      }
      if (!model.forward_prefill(fed.data(), nd + 1, &st, nullptr, nullptr, nullptr, !no_routed,
                                 &vb)) {
        aff::ui::fatal("fatal: the verify block refused %u tokens at %u\n", nd + 1, P);
        std::abort();
      }
      // amdnas-fixes 2026-09-21: a sampled id outside the vocabulary must never reach the embedding lookup, the
      // tokenizer or the KV (the sampler kernel's drift fallback could return 0xFFFFFFFF — see sampler_gpu.hip).
      // Log loudly and clamp to the proposal (or 0) so the stream stays in range.
      if (sc) {
        for (uint32_t j = 0; j <= nd && j < vb.draws.size(); ++j) {
          Model::PosDraw& d = vb.draws[j];
          if (d.tok >= c.vocab || d.tok_excl >= c.vocab) {
            aff::ui::err("SAMPLER OOB: slot %u P=%u j=%u tok=%u tok_excl=%u p_query=%.4f (vocab %u, temp %.2f top_p %.2f)\n",
                         slot, P, j, d.tok, d.tok_excl, d.p_query, (unsigned)c.vocab, vb.temperature, vb.top_p);
            const uint32_t safe = (j < nd && fed[j + 1] < c.vocab) ? fed[j + 1] : 0u;
            if (d.tok >= c.vocab) d.tok = safe;
            if (d.tok_excl >= c.vocab) d.tok_excl = safe;
          }
        }
      }
      // ---- how far the block is accepted ---------------------------------------------------------
      //
      // Greedy: the longest prefix the target would have produced itself, which makes the whole
      // thing bit-identical to greedy decode.
      //
      // Sampling: REJECTION SAMPLING, because "equals the argmax" is only the right test at
      // temperature 0. The draft proposes greedily, so its distribution is a point mass and the
      // proposal is accepted with probability p(x) under the target's own filtered distribution —
      // not whenever the two agree. On rejection the emitted token comes from the residual, which
      // for a point mass is the same distribution with the proposal removed. Together those make the
      // emitted stream the target's distribution exactly, which is the only reason speculation is
      // allowed to change nothing.
      //
      // Acceptance therefore falls against the greedy arm, and that is the price of sampling rather
      // than a regression.
      uint32_t k = 0;
      uint32_t reject_tok = 0;
      bool rejected = false;
      if (forcing) {
        k = nd;
        rejected = false;
      } else if (!sc) {
        while (k < nd && vb.greedy[k] == fed[k + 1]) ++k;
        for (uint32_t j = 0; j < nd; ++j) match[j] = vb.greedy[j] == fed[j + 1];
      } else {
        auto accept_prob = [&](uint32_t j) -> double {
          const double q = (double)vb.draws[j].p_query;
          return aff::cactus_accept_prob(q, 1.0, generated + j, cactus_params);
        };
        while (k < nd && accept_u[k] < accept_prob(k)) ++k;
        if (k < nd) { rejected = true; reject_tok = vb.draws[k].tok_excl; }
        for (uint32_t j = 0; j < nd; ++j) match[j] = accept_u[j] < accept_prob(j);
      }
      // The token at position k: the target's own, from whichever rule applied above.
      uint32_t tail = !sc ? vb.greedy[k] : (rejected ? reject_tok : vb.draws[k].tok);
      bool close_cut = false;
      if (budget) {
        for (uint32_t i = 0; i <= k; ++i) {
          const int32_t cand = (int32_t)((i < k) ? fed[i + 1] : tail);
          const auto dec = budget->apply(cand);
          if (dec.cut) {
            k = i;
            tail = (uint32_t)dec.token;
            close_cut = true;
            break;
          }
          if (i == k) tail = (uint32_t)dec.token;
        }
      }
      if (slot_dbg && nd && !forcing) {
        std::string gs;
        for (uint32_t i = 0; i < nd; ++i)
          gs += std::to_string(!sc ? vb.greedy[i] : vb.draws[i].tok) + (i + 1 < nd ? "," : "");
        aff::ui::err("slot %u VERIFY P=%u k=%u target=[%s]\n", slot, P, k, gs.c_str());
      }
      if (!forcing && !close_cut) {
        my_blocks++; my_accepted += k;
        zero_run = (nd && k == 0) ? zero_run + 1u : 0u;   // streak of drafted blocks that accepted none
        model.note_block(nd, k, match.data());
        if (used_suffix && draft_suffix_dynamic_on) sfx_gate.observe(nd, k);
      }
      // Positions P..P+k are real; P+k+1 holds tail and is fed by the next block.
      model.rollback(&st, P + k + 1);
      if (slot_dbg) { tap_hash_prev = dense_gpu.tap_hash_debug();
                      kv_hash_prev = dense_gpu.kv_hash_debug(dbg_layer); }
      const double step_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
      step.unlock();                    // the cards are free from here; the rest is host-side
      if (adaptive_width_on && !forcing && !close_cut) {
        const uint32_t q_off = std::min<uint32_t>(nd + 1, kMaxQ - 1);
        // Update step cost EMA after warmup (ignore first 2 cold steps per width, clamp outliers).
        // Under greedy decoding (temp<=0 / !sc), avoid wall-clock timing jitter altering verify width decisions (PR #967).
        // Also isolate from SuffixDecoding steps, which skip dspark_draft overhead.
        if (sc && sc->temperature > 0.0f && !used_suffix && q_off < kMaxQ && ++cost_samples[q_off] > 2 && step_ms > 1.0) {
          const float old_c = cost_ema[q_off];
          const float clamped_ms = (old_c > 0.0f)
              ? std::min((float)step_ms, old_c * 1.25f)
              : (float)step_ms;
          const float new_c = (old_c > 0.0f)
              ? (0.85f * old_c + 0.15f * clamped_ms)
              : clamped_ms;
          cost_ema[q_off] = new_c;
          cost_last_step[q_off] = my_blocks;
          if (adaptive_cost_rescale_on && old_c > 1.0f && new_c > 1.0f) {
            const float ratio = std::clamp(new_c / old_c, 0.85f, 1.15f);
            auto is_stale_q = [&](uint32_t qi) {
              return cost_samples[qi] <= 2u || my_blocks >= cost_last_step[qi] + 8u;
            };
            for (uint32_t qi = 1u; qi < kMaxQ; ++qi) {
              if (qi == q_off || cost_ema[qi] <= 0.0f) continue;
              if (cost_samples[qi] <= 2u) {
                cost_ema[qi] *= ratio;
              } else if (my_blocks >= cost_last_step[qi] + 8u) {
                cost_ema[qi] *= (1.0f + 0.5f * (ratio - 1.0f));
              }
            }
            for (uint32_t qi = q_off; qi > 1u; ) {
              --qi;
              if (is_stale_q(qi) && cost_ema[qi] > cost_ema[qi + 1u] * 0.99f)
                cost_ema[qi] = cost_ema[qi + 1u] * 0.99f;
            }
            for (uint32_t qi = q_off + 1u; qi < kMaxQ; ++qi) {
              if (is_stale_q(qi) && cost_ema[qi] < cost_ema[qi - 1u] * 1.01f)
                cost_ema[qi] = cost_ema[qi - 1u] * 1.01f;
            }
          }
        }
        if (nd > 0 && !used_suffix) {
          last_clean_accept = (k == nd);
          if (probe_neighbor_on && step_ms > 1.0) {
            // Exact row count tracking (PR #429 / PR #452)
            if (++cost_row_exact_samples[q_off] > 2) {
              if (cost_row_exact_ema[q_off] <= 0.0f) {
                cost_row_exact_ema[q_off] = (float)step_ms;
              } else {
                const float cl = std::min((float)step_ms, cost_row_exact_ema[q_off] * 1.30f);
                cost_row_exact_ema[q_off] = 0.85f * cost_row_exact_ema[q_off] + 0.15f * cl;
              }
            }
            if (probe_in_flight) {
              if (probe_phase < 4) {
                probe_samples_anchor.push_back((float)step_ms);
              } else {
                probe_samples_target.push_back((float)step_ms);
              }
              probe_phase++;
              if (probe_phase >= 8) {
                if (probe_samples_anchor.size() >= 4 && probe_samples_target.size() >= 4) {
                  std::sort(probe_samples_anchor.begin(), probe_samples_anchor.end());
                  std::sort(probe_samples_target.begin(), probe_samples_target.end());
                  const float med_anchor = 0.5f * (probe_samples_anchor[1] + probe_samples_anchor[2]);
                  const float med_target = 0.5f * (probe_samples_target[1] + probe_samples_target[2]);
                  if (med_anchor > 0.0f && med_target > 0.0f) {
                    const float ratio = med_target / med_anchor;
                    cost_ema[probe_target_q] = 0.70f * cost_ema[probe_target_q] + 0.30f * (cost_ema[probe_anchor_q] * ratio);
                  }
                }
                probe_in_flight = false;
                steps_since_probe = 0;
              }
            }
          }
          // Update prefix survival EMAs and per-depth confidence calibration.
          const std::vector<float>& conf = model.dspark_confidence();
          for (uint32_t d = 1; d <= nd && d < kMaxQ; ++d) {
            const float survived = (k >= d) ? 1.0f : 0.0f;
            surv_ema[d] = 0.80f * surv_ema[d] + 0.20f * survived;
            // Conditional acceptance at depth d is observed when depth d-1 was accepted.
            if (d - 1 <= k && d - 1 < conf.size()) {
              const float cond_hit = (k >= d) ? 1.0f : 0.0f;
              conf_pred_ema[d] = 0.90f * conf_pred_ema[d] + 0.10f * conf[d - 1];
              conf_act_ema[d]  = 0.90f * conf_act_ema[d]  + 0.10f * cond_hit;
            }
          }
          // If rejected at depth k+1, deeper prefix survival gets a zero observation.
          if (k < nd) {
            for (uint32_t d = nd + 1; d <= B && d < kMaxQ; ++d)
              surv_ema[d] = 0.80f * surv_ema[d];
          }
        }
      }
      seed_n = vb.tap_rows ? std::min<uint32_t>(vb.tap_rows, k + 1) : 0u;
      seed_pos0 = P;
      // ---- TEACHER FORCING, AND ONLY AT WIDTH 1 --------------------------------------------------
      //
      // Decode throughput is a property of the token stream as much as of the code: the token
      // decides which experts a step needs, and the resident fraction swings widely with it. Across
      // two RESIDENCIES that is not a nuisance, it is fatal to the measurement — a different
      // resident set changes the summation order, hence the emitted text, hence how well the draft
      // predicts it. Between two placements a few per cent apart in block cost, that drift in
      // tokens a block can be LARGER than the effect under test and point the other way.
      //
      // `!draft_on` is the whole safety argument and it is not a conservatism. With a draft running,
      // the block's KV was computed from the ids the draft PROPOSED; overriding the committed token
      // leaves the cache holding a continuation the model never produced, and every later position
      // attends to it. With `--dspark off` the block is one token wide, nd is 0, k is 0, and nothing
      // was proposed — so the forced token is simply the token, exactly as the (dead) single-token
      // loop below intended. Forcing `tail` rather than the emit expression covers the `next = tail`
      // that feeds the following block as well, which is the same value at width 1.
      if (force && !force->empty() && !draft_on) tail = (*force)[generated % force->size()];
      for (uint32_t i = 0; i <= k && generated < max_new; ++i) {
        next = (i < k) ? fed[i + 1] : tail;
        hist.push_back(next);
        ++generated;
        if (next == kEosToken && !ignore_eos_) { stop = true; break; }
        if (!emit(next)) { stop = true; break; }
        if ((!forcing || i == k) && check_think_closed && check_think_closed()) {
          std::unique_lock<std::mutex> step(engine_mu);
          activate_slot(slot);
          if (i < k) {
            model.rollback(&st, P + i + 1);
            seed_n = vb.tap_rows ? std::min<uint32_t>(vb.tap_rows, i + 1) : 0u;
            seed_pos0 = P;
            tail = next;
          }
          if (on_think_ckpt) {
            const uint32_t pub_pos = (uint32_t)std::min<size_t>(st.pos, hist.size());
            on_think_ckpt(pub_pos);
          }
          break;
        }
      }
      // `next` must be the token at s->pos whatever the loop above did with the count.
      next = tail;
      // Once a block, not once a token: the placement plane is 44 KiB and a block is where every
      // counter on the screen actually moves. Both callers get it, so the server's dashboard is the
      // one-shot one.
      if (dash.running()) {
        const double el =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_view.t0).count();
        const uint64_t g = hist.size() > run_view.base_hist ? hist.size() - run_view.base_hist : 0;
        const uint64_t nb = model.profile().blocks;
        publish_run(g, run_view.target, run_view.prompt_tokens, st.pos,
                    el > 0 ? (double)g / el : 0.0, run_view.prefill_rate,
                    nb ? 1000.0 * el / (double)nb : 0.0);
      }
      // Persist the learned placement, dashboard or not. See maybe_save_placement.
      maybe_save_placement();
      // Where the sequence has reached, for the KV grower. A relaxed store of one word — the
      // growing happens on its own thread precisely so that none of it lands here.
      dense_gpu.kv_note_position(st.pos);
      // ...and the check that it kept up. Writing past the backed range is a memory violation
      // inside an attention kernel with no useful diagnostic, so this refuses instead. It cannot
      // fire in normal operation: the margin is thousands of blocks of lookahead.
      if (st.pos + aff::kSpecTok + 1 > dense_gpu.kv_backed_positions()) {
        aff::ui::err("kv cache: sequence reached %u and only %llu positions are backed; stopping\n",
                     st.pos, (unsigned long long)dense_gpu.kv_backed_positions());
        stop = true;
      }
      // Stopping BETWEEN blocks, never inside one: the fingerprint, the acceptance counters and the
      // placement report are the result of the run and all of them still get printed.
      if (dash.quit_requested()) stop = true;
    }
    if (persist_spec_ema && adaptive_width_on && my_blocks >= 4) {
      SpecEmaBucket& b = spec_ema_buckets[ema_bucket_idx];
      std::lock_guard<std::mutex> lk(b.mu);
      const float alpha = b.initialized ? 0.5f : 1.0f;
      for (uint32_t qi = 0; qi < kMaxQ; ++qi) {
        auto blend_clamp = [&](float cur, float prev, float lo, float hi) {
          if (!std::isfinite(cur)) return prev;
          const float v = b.initialized ? ((1.0f - alpha) * prev + alpha * cur) : cur;
          return std::clamp(v, lo, hi);
        };
        b.surv_ema[qi] = blend_clamp(surv_ema[qi], b.surv_ema[qi], 0.05f, 1.0f);
        b.conf_pred_ema[qi] = blend_clamp(conf_pred_ema[qi], b.conf_pred_ema[qi], 0.05f, 1.0f);
        b.conf_act_ema[qi] = blend_clamp(conf_act_ema[qi], b.conf_act_ema[qi], 0.05f, 1.0f);
        b.cost_ema[qi] = (qi == 0) ? 0.0f : blend_clamp(cost_ema[qi], b.cost_ema[qi], 5.0f, 500.0f);
        b.cost_samples[qi] =
            std::min<uint32_t>(std::max(b.cost_samples[qi], cost_samples[qi]), 256u);
      }
      b.initialized = true;
    }
    if (need_suffix_idx) sfx_lease.release(hist);
    if (slot_dbg)
      aff::ui::err("LOCAL slot %u: %u blocks, %u accepted (%.2f tok/blk), %u generated\n", slot, my_blocks,
                   my_accepted, my_blocks ? (double)generated / my_blocks : 0.0, generated);
    return generated;
  };

  // One-shot: the same code path the server uses, minus the socket.
  if (one_shot) {
    std::vector<uint32_t> ids = tok.vocab_size() ? tok.encode(prompt, true)
                                                 : std::vector<uint32_t>{1u};
    std::vector<uint32_t> force_ids;
    for (size_t i = 0; i < force_list.size(); ) {
      const size_t c = force_list.find(',', i);
      force_ids.push_back((uint32_t)std::strtoul(force_list.substr(i, c - i).c_str(), nullptr, 10));
      if (c == std::string::npos) break;
      i = c + 1;
    }
    if (!force_ids.empty())
      aff::ui::out("forcing %zu token ids (decode is teacher-forced; tok/s compares BUILDS)\n",
                  force_ids.size());
    SeqState st;
    model.init_state(&st, ids.size() + (uint64_t)n_predict + 8);
    std::vector<uint32_t> hist = ids;

    // The draft's window is seeded from the prompt before the first block can be drafted: its
    // attention conditions on the target's tap over the last `sliding` positions, and prefill is
    // where those were computed. Prefill hands over the taps only — not a per-position head, which
    // a prompt chunk is far too wide for.
    //
    // The block width is the checkpoint's and is not configurable: dspark_draft writes
    // dspark_block_size ids unconditionally (its Markov chain is sequential, so step i's winner is
    // step i+1's input and there is no shorter run of it), so any other width sizes the receiving
    // buffer for fewer tokens than get written.
    // `spec` selects the BLOCK VERIFY path, which is the only decode path there is; `draft_on`
    // decides whether that block carries drafted tokens or is one token wide.
    const uint32_t B = dspark_on ? c.dspark_block : 0u;
    const bool draft_on = dspark_on && c.dspark_block > 0;
    // A property of the CONTAINER, and deliberately so: `--dspark off` means "a one-token-wide
    // verify block", not "a token loop". There is no token loop.
    const bool spec = c.dspark_block > 0;
    // `spec` and `draft_on` differ on exactly the configuration that matters, so do not simplify
    // them together: `spec` is true whenever the checkpoint declares a draft, which is always.
    // Teacher forcing lives in the block path (see spec_decode), so the refusal is on `draft_on` —
    // the condition under which it is actually unsafe.
    if (draft_on && !force_ids.empty()) {
      aff::ui::err("--force-tokens needs --dspark off: with a draft running, the block's KV "
                   "is computed from the ids\n"
                   "       the draft proposed, and overriding the committed token leaves the cache "
                   "holding a continuation\n"
                   "       the model never produced. At width 1 nothing is proposed and the stream "
                   "is simply forced.\n");
      return 1;
    }
    Model::BlockOut blk;
    blk.per_position_head = false;
    blk.tap_keep = c.sliding;

    const auto t0 = std::chrono::steady_clock::now();
    std::future<aff::SuffixSessionPool::Lease> sfx_fut =
        (spec && force_ids.empty() && prefill_reps <= 1)
            ? launch_suffix_acquire(ids, sampling_set ? &sample_cfg : nullptr)
            : std::future<aff::SuffixSessionPool::Lease>{};
    kv_reserve_for(st.pos + (uint64_t)ids.size() + 2);
    watch_prefill(true);
    // --no-routed-experts has to reach here too, not only --dump-logits, or the one flag for
    // isolating the dense path is a silent no-op in the mode the benchmark runs in.
    if (ids.size() > 1 &&
        !model.forward_prefill(ids.data(), (uint32_t)ids.size() - 1, &st, nullptr, nullptr, nullptr,
                               !no_routed, spec ? &blk : nullptr)) {
      // With the draft on this is not a slower prefill but one that produced no tap, after which
      // the draft attends to 128 rows of zeros and proposes nothing anyone accepts.
      if (spec) {
        aff::ui::err("fatal: speculation needs the batched prefill and it refused\n");
        return 1;
      }
      for (size_t i = 0; i + 1 < ids.size(); ++i)
        model.forward_token(ids[i], &st, nullptr, nullptr, nullptr, !no_routed);
    }
    watch_prefill(false);
    const auto t1 = std::chrono::steady_clock::now();
    // Held for the header, which keeps showing what prefill achieved once decode has started: it is
    // the same prompt's number and the two are read together.
    const double pre_s = std::chrono::duration<double>(t1 - t0).count();
    const double pre_rate = pre_s > 0 && ids.size() > 1 ? (double)(ids.size() - 1) / pre_s : 0.0;

    // Prefill's own counters, before they are cleared. Its phase mix differs from decode's — cold
    // caches, a compressor firing every fourth position, page faults — and averaging the two gives
    // a ms/token that describes neither.
    if (aff::block_timed()) dump_profile("prefill");
    model.reset_profile();

    // ---- --prefill-reps: take the LOAD out of the prefill measurement ---------------------------
    //
    // One prefill a process times a few seconds of work behind a cold load of tens of gigabytes,
    // whose own rate varies run to run. That variance lands inside the arm, where it is wider than
    // the differences worth changing anything for.
    //
    // Prefill is DETERMINISTIC given the prompt: no sampler, no draft, no text in the loop. So
    // unlike decode the noise is not the workload, it is the machine, and the fix is to stop paying
    // the load per measurement rather than to average over it. The prefill above is the warm-up and
    // is deliberately not counted.
    //
    // `init_state` is the whole reset. It zeroes `pos`, the hyper-connection carry and every layer's
    // counts; the compressor's cross-chunk state needs nothing because it is a RING indexed by
    // position rather than an accumulator, so a prefill starting at 0 overwrites every slot it will
    // later read (the argument is spelled out on Model::rollback).
    //
    // The logits checksum is the control, and it is not decoration — but read it against the
    // strategy. Under `--placement-strategy static` nothing moves and it MUST be constant, which is
    // what proves the reset above is complete. Under `heat` it drifts on purpose: the mover changes
    // which experts are resident, which changes the order the dispatch sums them in. A constant
    // checksum under heat would mean the mover was not running.
    //
    // WHAT THIS FLAG EXISTS TO SHOW: under `heat` the rate climbs across reps and flattens only
    // at the end, where the `static` arm is flat throughout at a lower rate. Same process, same page
    // cache, same clocks — so the climb is the placement engine converging and nothing else.
    // **A one-prefill-per-process figure is therefore a COLD-PLACEMENT figure**, and it understates
    // a long-lived server substantially. Quote the plateau, or say "cold" explicitly.
    if (prefill_reps > 1 && ids.size() > 1) {
      // ---- ONE PROMPT IS THE FRIENDLIEST CASE, SO OFFER MORE THAN ONE ---------------------------
      //
      // Re-prefilling a single prompt converges the mover onto exactly the expert set that prompt
      // needs, which is the strongest attractor there is and an optimistic bound on what a server
      // sees. `--prefill-alt FILE` rotates a second prompt in, so the mover has to hold a union
      // instead. The gap between the two is the part of the convergence gain that is real for
      // varied traffic.
      std::vector<std::vector<uint32_t>> sets{ids};
      if (!prefill_alt.empty()) {
        std::FILE* af = std::fopen(prefill_alt.c_str(), "rb");
        if (!af) { aff::ui::err("fatal: --prefill-alt %s: cannot open\n", prefill_alt.c_str()); return 1; }
        std::string txt;
        char buf[8192]; size_t got;
        while ((got = std::fread(buf, 1, sizeof buf, af)) > 0) txt.append(buf, got);
        std::fclose(af);
        std::vector<uint32_t> alt = tok.vocab_size() ? tok.encode(txt, true) : std::vector<uint32_t>{1u};
        if (alt.size() < 2) { aff::ui::err("fatal: --prefill-alt tokenised to %zu ids\n", alt.size()); return 1; }
        sets.push_back(std::move(alt));
        aff::ui::out("\nrotating %zu prompts (%zu and %zu ids)\n", sets.size(), sets[0].size(), sets[1].size());
      }
      aff::ui::out("\nprefill x%u (the run above was the warm-up and is not counted)\n", prefill_reps);
      aff::ui::out("  %-4s %4s %10s %10s %12s\n", "rep", "set", "ms", "tok/s", "logits-sum");
      // Median over tok/s, not ms: rotating prompts of different lengths makes ms incomparable
      // between reps while the rate stays the thing being measured.
      std::vector<double> rate_all;
      std::vector<float> logits;
      uint64_t cap = 0;
      for (const auto& s : sets) cap = std::max<uint64_t>(cap, s.size());
      for (uint32_t r = 0; r < prefill_reps; ++r) {
        const std::vector<uint32_t>& cur = sets[r % sets.size()];
        // The phase breakdown is only worth reading at the PLATEAU. Accumulated over every rep it
        // averages a converging series — the first reps are a cold placement and describe a state
        // the engine leaves and never returns to. Reset here so the dump below is the last rep
        // alone, which is the steady state a live server actually runs in.
        if (r + 1 == prefill_reps) model.reset_profile();
        model.init_state(&st, cap + (uint64_t)n_predict + 8);
        const auto a0 = std::chrono::steady_clock::now();
        kv_reserve_for(st.pos + (uint64_t)cur.size() + 2);
        watch_prefill(true);
        const bool ok = model.forward_prefill(cur.data(), (uint32_t)cur.size() - 1, &st, nullptr,
                                              nullptr, &logits, !no_routed, spec ? &blk : nullptr);
        watch_prefill(false);
        const auto a1 = std::chrono::steady_clock::now();
        if (!ok) { aff::ui::err("fatal: prefill rep %u refused\n", r); return 1; }
        const double ms = std::chrono::duration<double>(a1 - a0).count() * 1e3;
        const double rate = (double)(cur.size() - 1) * 1e3 / ms;
        rate_all.push_back(rate);
        // Sum rather than a hash: the point is to catch a DIFFERENT prefill, and a sum over 129280
        // floats does that while staying readable when it drifts by a little rather than a lot.
        double s = 0.0;
        for (float v : logits) s += (double)v;
        aff::ui::out("  %-4u %4zu %10.1f %10.1f %12.4f\n", r, r % sets.size(), ms, rate, s);
      }
      std::sort(rate_all.begin(), rate_all.end());
      const double med = rate_all[rate_all.size() / 2];
      aff::ui::out("  median %.1f tok/s   spread %.1f%% (%.1f to %.1f)\n", med,
                  100.0 * (rate_all.back() - rate_all.front()) / med, rate_all.front(),
                  rate_all.back());
      // The last rep only — see the reset in the loop. This is the converged breakdown, and it is
      // the one worth optimising against; a profile taken from a single prefill is a cold-placement
      // profile.
      if (aff::block_timed()) dump_profile("prefill (converged, last rep)");
      // Explicitly, because returning here skips the normal exit path that would have printed it —
      // and this is the mode where the placement counters matter MOST, since the whole point of the
      // flag is to watch the engine converge.
      placement.engine_report();
      persist_placement();
      return 0;
    }

    uint32_t next = ids.empty() ? 1u : ids.back();
    // Through the token sink, not the log sink: it is the head of the same stream the model is
    // about to continue, and it belongs in the pane the continuation goes to.
    if (echo_prompt) aff::ui::tok("\n" + prompt);
    int generated = 0;
    // Speculative decode. A cycle hands the draft whatever the last block committed, drafts B
    // tokens, runs the target over [next, draft...] as one chunk, and keeps the longest prefix the
    // target agrees with.
    //
    // Accept means exact agreement with the target's argmax, which makes this bit-identical to
    // greedy decode: same text, same fingerprint, only the time differs. That is the check as well
    // as the point — a subtly wrong draft cannot corrupt the output, only stop being accepted. So
    // acceptance rate is the correctness signal for the draft, and the md5 for the target.
    if (!spec) {
      aff::ui::fatal("error: this container declares dspark_block = 0, and there is no single-token\n"
                     "       decode path to fall back to — the dense FP8 shards are preshuffled for\n"
                     "       the W8A8 GEMM, which the fused one-token matvec cannot read.\n");
      return 2;
    }
    dash.stage(aff::ui::Stage::Decode);
    run_view = {ids.size() ? ids.size() - 1 : 0, (uint64_t)n_predict, hist.size(), pre_rate, t1};
    generated += (int)spec_decode(/*slot=*/0u, st, blk, next, hist, (uint32_t)n_predict, ignore_eos,
                                    [&](uint32_t id) {
        aff::ui::tok(tok.vocab_size() ? tok.decode_one(id) : std::to_string(id) + " ");
        return true;
      }, sampling_set ? &sample_cfg : nullptr,
         force_ids.empty() ? nullptr : &force_ids, nullptr, nullptr, nullptr, nullptr, &sfx_fut);
    dash.stage(aff::ui::Stage::Done);
    // Down before anything below prints. The summary, the fingerprint and the placement report are
    // the run's result and belong on a restored terminal, in the order and on the streams they have
    // always been on; the dashboard replays whatever the console pane still held first.
    dash.stop();
    const auto t2 = std::chrono::steady_clock::now();
    const double pre = pre_s;
    const double gen = std::chrono::duration<double>(t2 - t1).count();
    // `generated`, not n_predict: an EOS break makes them differ, and dividing the requested count
    // by a shorter run's elapsed time reports a throughput that was never achieved.
    // The exact fingerprint of what was generated, on stderr and unconditional. It is what a bench
    // hashes: the generated TEXT is not usable for that, because a short continuation is shorter
    // than the load banners and any "longest line" rule silently hashes a line carrying load times
    // instead — which reads as a nondeterministic engine and is not one.
    aff::ui::err("\ngenerated ids: ");
    for (size_t i = ids.size(); i < hist.size(); ++i)
      aff::ui::err("%u%s", hist[i], i + 1 < hist.size() ? "," : "");
    aff::ui::err("\n");
    if (aff::block_timed()) dump_profile("decode per-token");
    // Always: the speedup is linear in acceptance and everything else here is downstream of it.
    if (draft_on) {
      const auto& p = model.profile();
      aff::ui::out("\n\ndspark: %llu blocks, %llu drafted, %llu accepted (%.1f%%, %.2f of %u a "
                  "block), %.2f tokens a block\n",
                  (unsigned long long)p.blocks, (unsigned long long)p.drafted,
                  (unsigned long long)p.accepted,
                  p.drafted ? 100.0 * (double)p.accepted / (double)p.drafted : 0.0,
                  p.blocks ? (double)p.accepted / (double)p.blocks : 0.0, B,
                  p.blocks ? (double)(p.accepted + p.blocks) / (double)p.blocks : 0.0);
      // The marginal rate per position, which decides whether the block is too long. Not the
      // accepted fraction: acceptance stops at the first miss, so position 4's contribution to the
      // total is conditioned on 0..3 all being right, while this is not.
      aff::ui::out("        marginal hit by position:");
      uint32_t max_pos = std::min<uint32_t>(B, kSpecTok);
      for (uint32_t j = max_pos; j < kSpecTok; ++j)
        if (p.pos_n[j]) max_pos = j + 1;
      for (uint32_t j = 0; j < max_pos; ++j)
        aff::ui::out(" %u:%.0f%%", j, p.pos_n[j] ? 100.0 * (double)p.pos_hit[j] / (double)p.pos_n[j]
                                                : 0.0);
      aff::ui::out("\n");
    }
#ifdef AFF_WITH_HIP
    // Always, not only under AFF_PROFILE: the engine moves bytes over the same link the hybrid tier
    // uses, so a run that does not say how many is one whose throughput cannot be explained.
    placement.engine_report();
    // The draft's too, and for the same reason: its three stages build their dispatch on the card
    // as well, so "how many of them actually did" is a number the run has to print. Without it a
    // draft that silently kept the host build for every block would look exactly like one that did
    // not, and a flag that never fires reads as a noise floor.
    if (draft_placement.enabled()) draft_placement.engine_report();
    // How many times the two cards were actually compared against each other. Printed rather than
    // assumed, because a check that reports zero checks is a failed check and reads exactly like a
    // check that passed — and this is the one instrument that can name a field diverging between
    // the cards.
    if (dense_gpu.ranks() > 1) {
      // ...and ZERO says something different from "all equal", which is the whole point of printing
      // it. The sampler fires every kXrEvery-th call, so a run shorter than that interval compares
      // nothing — correct, but it must not read as a pass.
      const unsigned long long xr = (unsigned long long)aff::xrank_compared();
      if (xr) aff::ui::err("cross-rank: %llu replicated-activation samples compared, "
                           "all equal\n", xr);
      else aff::ui::err("cross-rank: NOT CHECKED — this run was shorter than the sampling "
                        "interval, so the two cards were never compared.\n");
    }
#endif
    aff::ui::out("\n\nprefill %zu tok in %.2fs (%.1f tok/s), decode %d tok in %.2fs (%.2f tok/s)%s\n",
                ids.size() ? ids.size() - 1 : 0, pre, pre > 0 ? (double)(ids.size() - 1) / pre : 0.0,
                generated, gen, gen > 0 ? generated / gen : 0.0,
                generated < n_predict ? "  [stopped at EOS]" : "");
    // The pool is the budget the operator sets; this is what the process actually took, and the
    // difference between them is what --host-pool-reserve-mib has to cover.
    if (const double hwm = peak_rss_gib(); hwm > 0.0)
      aff::ui::out("peak host RSS %.1f GiB, of which %.1f GiB is the expert pool\n",
                  hwm, host_pool.stats().bytes / 1073741824.0);
    persist_placement();
    return 0;
  }

  Server srv;
  // The MODEL, not the engine. A client picks a model by this string and routes on it, so naming
  // the server here made every deployment claim to serve something called "affinity" and made two
  // engines serving the same weights look like two different models. `owned_by` is where the engine
  // belongs, and that still says affinity.
  srv.set_model_name(model.config().v41 ? "DeepSeek-V4.1-Flash" : "DeepSeek-V4-Flash");
  // The container's own encoder, not a hand-rolled template: this release ships no Jinja
  // chat_template and points at `encoding/` instead. src/engine/chat_encode.cpp transcribes it and
  // tests/test_chat_encode.cpp holds it to the container's fixtures byte for byte.
  //
  // Defaults are the model card's: temperature 1.0, top_p 0.95 (its agentic recommendation, and this
  // server exists to be driven by agents), and a random seed per request so two identical requests
  // are two samples rather than one answer twice.
  srv.set_slots(kSlots);

  ServerContext srv_ctx;
  srv_ctx.status = "ok";
  srv_ctx.version = AFF_VERSION;
  srv_ctx.git_sha = AFF_GIT_SHA;
  srv_ctx.build_stamp = AFF_BUILD_STAMP;
#ifdef AFF_WITH_HIP
  srv_ctx.get_resident_experts = [&placement]() -> int64_t {
    return (int64_t)(placement.stats().resident_experts + placement.bonus_shards());
  };
  struct SysfsVramPaths {
    int dev = 0;
    std::string total_path;
    std::string used_path;
  };
  std::vector<SysfsVramPaths> vram_paths;
  {
    const std::vector<int>& devs = !placement.devices().empty() ? placement.devices() : gfx12_devices();
    int prev = 0;
    const bool have_prev = hipGetDevice(&prev) == hipSuccess;
    for (int d : devs) {
      SysfsVramPaths sp;
      sp.dev = d;
      char bus[32] = {0};
      if (hipSetDevice(d) == hipSuccess &&
          hipDeviceGetPCIBusId(bus, (int)sizeof(bus), d) == hipSuccess && bus[0]) {
        for (char* p = bus; *p; ++p) *p = (char)std::tolower((unsigned char)*p);
        const std::string base = std::string("/sys/bus/pci/devices/") + bus;
        uint64_t tmp = 0;
        if (read_sysfs_u64(base + "/mem_info_vram_total", &tmp) &&
            read_sysfs_u64(base + "/mem_info_vram_used", &tmp)) {
          sp.total_path = base + "/mem_info_vram_total";
          sp.used_path = base + "/mem_info_vram_used";
        }
      }
      vram_paths.push_back(std::move(sp));
    }
    if (have_prev) (void)hipSetDevice(prev);
  }
  srv_ctx.get_free_vram_mib = [vram_paths]() -> std::vector<uint64_t> {
    std::vector<uint64_t> out;
    out.reserve(vram_paths.size());
    for (const auto& sp : vram_paths) {
      uint64_t sys_total = 0, sys_used = 0;
      if (!sp.total_path.empty() &&
          read_sysfs_u64(sp.total_path, &sys_total) &&
          read_sysfs_u64(sp.used_path, &sys_used) && sys_used <= sys_total) {
        out.push_back((sys_total - sys_used) / 1048576);
      } else if (sp.total_path.empty()) {
        uint64_t fb = 0, tb = 0;
        if (hip_free_vram_checked(sp.dev, &fb, &tb)) out.push_back(fb / 1048576);
        else out.push_back(0);
      } else {
        out.push_back(0);
      }
    }
    return out;
  };
  if (const char* v = std::getenv("AFF_VRAM_WAIT_MS"); v && *v) {
    srv_ctx.vram_wait_ms = (uint32_t)std::strtoul(v, nullptr, 10);
  }
  srv_ctx.resize_vram = [&](int64_t reserve_mib, int device, VramElasticStatus* out,
                            std::string* rerr) -> bool {
    std::lock_guard<std::mutex> step(engine_mu);
    dense_gpu.sync_devices();
    if (prefix_cache.ready()) prefix_cache.drain();
    return placement.vram_elastic_resize(reserve_mib, device, out, rerr);
  };
  srv_ctx.get_vram_elastic_status = [&placement]() -> VramElasticStatus {
    return placement.vram_elastic_status();
  };
#else
  srv_ctx.get_resident_experts = []() -> int64_t { return 0; };
  srv_ctx.get_free_vram_mib = []() -> std::vector<uint64_t> { return {}; };
#endif
  srv_ctx.preflight_check = [&](const CompletionRequest& req) -> std::string {
    if (req.n > 1) {
      return "n > 1 is not supported: this engine decodes one sequence per request";
    }
    const std::string& tc = req.tool_choice;
    if (!tc.empty() && tc != "auto" && tc != "none") {
      return "tool_choice \"" + tc + "\" requires constrained decoding, which this engine does "
             "not implement. Send \"auto\" or \"none\".";
    }
    std::vector<ChatMsg> msgs;
    bool has_image = false;
    if (req.messages.empty()) {
      ChatMsg m; m.role = "user"; m.content = req.prompt;
      msgs.push_back(std::move(m));
    } else {
      msgs.reserve(req.messages.size());
      for (const ChatMessage& in : req.messages) {
        if (in.role != "system" && in.role != "user" && in.role != "assistant" &&
            in.role != "tool" && in.role != "latest_reminder") {
          return "unsupported message role \"" + in.role + "\"";
        }
        if (in.role == "user" && in.has_image && !in.image_data.empty()) has_image = true;
        ChatMsg m;
        m.role = in.role;
        m.content = in.content;
        m.reasoning_content = in.reasoning_content;
        m.tool_call_id = in.tool_call_id;
        for (const ToolCallIO& t : in.tool_calls) m.tool_calls.push_back({t.id, t.name, t.arguments, t.ns});
        msgs.push_back(std::move(m));
      }
    }
    const bool want_tools = !req.tools.empty() && tc != "none";
    if (want_tools || !req.response_format.empty()) {
      if (msgs.empty() || msgs[0].role != "system") {
        ChatMsg sys; sys.role = "system";
        msgs.insert(msgs.begin(), std::move(sys));
      }
      if (want_tools)
        for (const std::string& t : req.tools) msgs[0].tools.push_back(ToolDef{t});
      msgs[0].response_format = req.response_format;
    }
    bool any_text = false;
    for (const ChatMsg& m : msgs)
      any_text = any_text || !m.content.empty() || !m.tool_calls.empty() || !m.tools.empty();
    if (!any_text) {
      return "every message is empty — if the client sends content as typed blocks, this build "
             "reads only the \"text\" type";
    }
    if (!has_image && tok.vocab_size()) {
      EncodeOpts eo;
      eo.thinking_mode = req.thinking_mode == "chat" ? ThinkingMode::Chat : ThinkingMode::Thinking;
      eo.suppress_final_think = req.suppress_final_think && eo.thinking_mode == ThinkingMode::Thinking;
      eo.reasoning_effort = req.reasoning_effort == "low"  ? ReasoningEffort::Low
                          : req.reasoning_effort == "high" ? ReasoningEffort::High
                                                           : ReasoningEffort::Max;
      eo.v41 = model.config().v41;
      if (eo.v41) {
        const std::string& e = req.reasoning_effort;
        int b = default_effort;
        if (e == "none" || e == "off" || e == "0") b = default_effort;
        else if (e == "low") b = 50;
        else if (e == "medium") b = 60;
        else if (e == "high") b = 75;
        else if (e == "xhigh") b = 90;
        else if (e == "max") b = 100;
        else if (!e.empty() && e.find_first_not_of("0123456789") == std::string::npos && e.size() <= 3)
          b = std::max(1, std::min(100, std::atoi(e.c_str())));
        eo.effort_budget = b;
      }
      const bool raw_mode = raw_completions && req.raw_prompt;
      const std::string prompt = raw_mode ? req.prompt : encode_messages(msgs, eo);
      std::vector<uint32_t> ids = tok.encode(prompt, false);
      if (ids.size() + 32 >= kMaxKvPositions) {
        return "context_length_exceeded: the prompt is " + std::to_string(ids.size()) +
               " tokens and this engine serves at most " +
               std::to_string(kMaxKvPositions > 32 ? kMaxKvPositions - 32 : 0) +
               " (--kv-size " + std::to_string(kMaxKvPositions) + ")";
      }
      req.preencoded_ids = std::move(ids);
      req.has_preencoded_ids = true;
    }
    return {};
  };
  srv.set_context(std::move(srv_ctx));
  // amdnas-fixes weight-verify (AFF_WEIGHT_VERIFY=1): hash the read-only device state before each chat request and
  // compare it with the first result. A WEIGHT-MISMATCH names what changed; a clean line is the positive evidence.
  std::vector<std::pair<std::string, uint64_t>> wv_base;
  std::mutex wv_mu;
  auto weight_verify = [&](const char* tag) {
    static const bool on = std::getenv("AFF_WEIGHT_VERIFY") != nullptr;
    if (!on) return;
    std::lock_guard<std::mutex> lk(wv_mu);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::pair<std::string, uint64_t>> cur;
    uint64_t bytes = dense_gpu.digest_weights(&cur);
    bytes += placement.digest_invariants(&cur);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (wv_base.empty()) {
      wv_base = cur;
      aff::ui::err("weight-verify [%s]: baseline %zu regions, %.2f GiB hashed in %.0f ms\n", tag, cur.size(),
                   (double)bytes / 1073741824.0, ms);
      return;
    }
    size_t bad = 0;
    for (size_t i = 0; i < cur.size() && i < wv_base.size(); ++i)
      if (cur[i].second != wv_base[i].second || cur[i].first != wv_base[i].first) {
        ++bad;
        aff::ui::err("WEIGHT-MISMATCH [%s]: %s hash 0x%016llx was 0x%016llx\n", tag, cur[i].first.c_str(),
                     (unsigned long long)cur[i].second, (unsigned long long)wv_base[i].second);
      }
    if (cur.size() != wv_base.size()) ++bad;
    aff::ui::err("weight-verify [%s]: %zu regions, %zu changed, %.0f ms\n", tag, cur.size(), bad, ms);
  };
  const bool ok = srv.start(host, port, [&](const CompletionRequest& req, const TokenSink& sink,
                                            GenResult* res, uint32_t slot) {
    std::vector<ChatMsg> msgs;
    std::string req_image_b64;
    for (const ChatMessage& in : req.messages) {
      if (in.role == "user" && in.has_image && !in.image_data.empty()) {
        req_image_b64 = in.image_data;
        break;
      }
    }
    std::vector<float> vision_embeddings;
    uint32_t n_vision_tokens = 0;
    if (!req_image_b64.empty() && vit.ready()) {
      std::string verr;
      if (!vit.process_base64_image(req_image_b64, &vision_embeddings, &n_vision_tokens, &verr)) {
        aff::ui::err("warning: vision processing failed (%s) — continuing as text-only\n", verr.c_str());
        req_image_b64.clear();
        vision_embeddings.clear();
        n_vision_tokens = 0;
      }
    }
    if (req.messages.empty()) {
      // The legacy completions endpoint: a raw prompt with no roles, so it is encoded as a bare
      // user turn rather than smuggled past the template.
      ChatMsg m; m.role = "user"; m.content = req.prompt;
      msgs.push_back(m);
    } else {
      for (const ChatMessage& in : req.messages) {
        ChatMsg m;
        m.role = in.role;
        m.content = in.content;
        if (in.role == "user" && in.has_image && !req_image_b64.empty() && n_vision_tokens > 0 &&
            m.content.find("<｜deepseek_image｜>") == std::string::npos) {
          m.content = "<｜deepseek_image｜>\n" + m.content;
        }
        m.reasoning_content = in.reasoning_content;
        m.tool_call_id = in.tool_call_id;
        for (const ToolCallIO& t : in.tool_calls) m.tool_calls.push_back({t.id, t.name, t.arguments, t.ns});
        msgs.push_back(m);
      }
    }
    // Tools ride on the first system message, which is where the encoder renders them. With no
    // system message there is one to carry them, because a tools block in a user turn is a
    // different prompt.
    // `tool_choice: "none"` means the model must not call a tool, and the way to mean it is to not
    // offer them. "required" and a named function need constrained decoding, which this engine does
    // not do; the request is refused rather than served as "auto", because a caller that asked for a
    // guaranteed call and got prose has no way to tell that the guarantee was dropped.
    // The encoder renders the roles it knows and emits nothing for anything else, so an unrecognised
    // role would drop that message out of the prompt without a word. The caller is told instead.
    for (const ChatMsg& m : msgs) {
      if (m.role != "system" && m.role != "user" && m.role != "assistant" &&
          m.role != "tool" && m.role != "latest_reminder") {
        res->error = "unsupported message role \"" + m.role + "\"";
        return;
      }
    }

    // One sequence is decoded per request, so `n` above 1 would return fewer choices than asked for
    // and the caller could not tell. It is refused rather than under-served.
    if (req.n > 1) {
      res->error = "n > 1 is not supported: this engine decodes one sequence per request";
      return;
    }
    const std::string& tc = req.tool_choice;
    if (!tc.empty() && tc != "auto" && tc != "none") {
      res->error = "tool_choice \"" + tc + "\" requires constrained decoding, which this engine does "
                   "not implement. Send \"auto\" or \"none\".";
      return;
    }
    // Tools and the response schema both ride on the first system message, which is where the
    // encoder renders them. With no system message there is one to carry them, because either block
    // in a user turn is a different prompt.
    const bool want_tools = !req.tools.empty() && tc != "none";
    if (want_tools || !req.response_format.empty()) {
      if (msgs.empty() || msgs[0].role != "system") {
        ChatMsg sys; sys.role = "system";
        msgs.insert(msgs.begin(), sys);
      }
      if (want_tools)
        for (const std::string& t : req.tools) msgs[0].tools.push_back(ToolDef{t});
      msgs[0].response_format = req.response_format;
    }

    EncodeOpts eo;
    eo.thinking_mode = req.thinking_mode == "chat" ? ThinkingMode::Chat : ThinkingMode::Thinking;
    eo.suppress_final_think = req.suppress_final_think && eo.thinking_mode == ThinkingMode::Thinking;
    // `max` by default, which is what the card evaluates its agentic scores at. The level is only a
    // text prefix telling the model how hard to think, so it costs nothing to set and everything to
    // get wrong; a client that wants a faster, shallower answer sends "low".
    eo.reasoning_effort = req.reasoning_effort == "low"  ? ReasoningEffort::Low
                        : req.reasoning_effort == "high" ? ReasoningEffort::High
                                                         : ReasoningEffort::Max;
    // V4.1 takes a number: low/high/max = 50/75/100 per its encoding.py, or "1".."100". Unset is
    // `max` (100) here for the same reason as above, where V4.1's reference defaults to 75.
    eo.v41 = model.config().v41;
    if (eo.v41) {
      const std::string& e = req.reasoning_effort;
      int b = default_effort;
      if (e == "none" || e == "off" || e == "0") {
        b = default_effort;
      } else if (e == "low") {
        b = 50;
      } else if (e == "medium") {
        b = 60;
      } else if (e == "high") {
        b = 75;
      } else if (e == "xhigh") {
        b = 90;
      } else if (e == "max") {
        b = 100;
      } else if (!e.empty() && e.find_first_not_of("0123456789") == std::string::npos && e.size() <= 3) {
        b = std::max(1, std::min(100, std::atoi(e.c_str())));
      }
      eo.effort_budget = b;
    }
    // A conversation with nothing in it is refused rather than encoded. The prompt would be four
    // control tokens, which the model answers by observing that it has not been asked anything --
    // and a degenerate sequence has, separately, been seen to fault the engine downstream. Neither
    // is a good way to report that a client sent no text.
    bool any_text = false;
    for (const ChatMsg& m : msgs)
      any_text = any_text || !m.content.empty() || !m.tool_calls.empty() || !m.tools.empty();
    if (!any_text) {
      res->error = "every message is empty — if the client sends content as typed blocks, this build "
                   "reads only the \"text\" type";
      return;
    }

    const bool raw_mode = raw_completions && req.raw_prompt;
    std::vector<uint32_t> ids;
    if (req_image_b64.empty() && req.has_preencoded_ids) {
      ids = std::move(req.preencoded_ids);
      req.has_preencoded_ids = false;
    } else {
      const std::string prompt = raw_mode ? req.prompt : encode_messages(msgs, eo);
      // add_bos false: the encoder put the BOS in the string, and a second one is a different prompt.
      ids = tok.vocab_size() ? tok.encode(prompt, false) : std::vector<uint32_t>{1};
    }

    Model::PrefillVision pv;
    if (!req_image_b64.empty() && n_vision_tokens > 0 && vit.ready()) {
      size_t img_idx = std::string::npos;
      for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == 129264) { img_idx = i; break; }
      }
      if (img_idx != std::string::npos && n_vision_tokens > 0) {
        std::vector<uint32_t> new_ids;
        new_ids.reserve(ids.size() + n_vision_tokens - 1);
        new_ids.insert(new_ids.end(), ids.begin(), ids.begin() + img_idx);
        new_ids.insert(new_ids.end(), n_vision_tokens, 129264);
        new_ids.insert(new_ids.end(), ids.begin() + img_idx + 1, ids.end());
        ids = std::move(new_ids);

        pv.embeddings = vision_embeddings.data();
        pv.start = (uint32_t)img_idx;
        pv.count = n_vision_tokens;
      }
    }

    // A prompt that cannot fit is refused HERE, as a 400, and not by the KV grower. The grower's
    // answer to an over-long prompt is `ui::fatal`, which takes the serving process down: a client
    // that outgrew --kv-size then looks like a dead server instead of a request that asked for too
    // much. 32 is the slack ctx_room already keeps, so this is exactly the point where the budget
    // below would reach zero.
    if (ids.size() + 32 >= kMaxKvPositions) {
      res->error = "context_length_exceeded: the prompt is " + std::to_string(ids.size()) +
                   " tokens and this engine serves at most " +
                   std::to_string(kMaxKvPositions > 32 ? kMaxKvPositions - 32 : 0) +
                   " (--kv-size " + std::to_string(kMaxKvPositions) + ")";
      return;
    }

    // ---- what max_tokens bounds ------------------------------------------------------------------
    //
    // EVERY generated token counts, reasoning included. That is what the OpenAI schema says for a
    // reasoning model — `max_completion_tokens` is defined over reasoning and answer together — and
    // more importantly it is the only thing a caller can bound its own latency and spend with.
    //
    // Charging only the answer, and letting the reasoning run to the context, reads as generous and
    // is not: a request with a small `max_tokens` then generates to the end of the context, because
    // nothing in the shape of it can stop it. A budget the client cannot set is not a budget.
    //
    // The cost of this is that a request whose reasoning fills the allowance returns
    // finish_reason "length" with empty content. That is the documented behaviour of every reasoning
    // model and it is honest — the tokens were spent — where an unbounded run is neither. A caller
    // that wants the whole allowance spent on the answer sends thinking_mode "chat".
    //
    // --max-tokens-floor is the operator's answer to a client that hardcodes a `max_tokens` too
    // small for a reasoning turn and offers no way to change it. It raises the request's budget and
    // never lowers it, and the context still bounds the result.
    const uint64_t ctx_room = kMaxKvPositions > ids.size() + 32
                            ? kMaxKvPositions - ids.size() - 32 : 0;
    uint64_t no_budget = ctx_room;
    if (const char* nb = std::getenv("AFF_NOBUDGET_MAX_TOKENS")) {
      const uint64_t v = std::strtoull(nb, nullptr, 10);
      if (v) no_budget = std::min(ctx_room, v);
    }
    const uint64_t asked = req.has_max_tokens ? (uint64_t)req.max_tokens : no_budget;
    const bool floored = req.has_max_tokens && asked < (uint64_t)max_tokens_floor;
    const uint32_t total_budget = (uint32_t)std::min<uint64_t>(
        ctx_room, std::max<uint64_t>(asked, (uint64_t)max_tokens_floor));

    SeqState st;
    // The budget covers the whole generation, so it is also exactly what the state has to hold.
    weight_verify("pre-request");   // amdnas-fixes weight-verify
    model.init_state(&st, ids.size() + total_budget + 8);
    std::vector<uint32_t> hist = ids;

    // Prefill liveness & SSE keepalive callback (stream emits OpenAI empty-delta SSE chunk every
    // 15s and checks fd_alive; non-stream checks fd_alive).
    std::function<bool()> heartbeat_fn = [&sink]() -> bool {
      return sink(std::string(), Delta::Content, false);
    };
    struct PrefillAliveGuard {
      Model& m;
      PrefillAliveGuard(Model& model, std::function<bool()>* fn) : m(model) {
        m.set_prefill_alive(
            [](void* ctx) -> bool { return (*static_cast<std::function<bool()>*>(ctx))(); }, fn);
      }
      ~PrefillAliveGuard() { m.set_prefill_alive(nullptr, nullptr); }
      PrefillAliveGuard(const PrefillAliveGuard&) = delete;
      PrefillAliveGuard& operator=(const PrefillAliveGuard&) = delete;
    };

    Model::BlockOut blk;
    blk.per_position_head = false;
    blk.tap_keep = c.sliding;
    // The prompt feeds every position but the last, which the first verify block feeds.
    const uint32_t n_pre = ids.empty() ? 0u : (uint32_t)ids.size() - 1;
    uint32_t from = 0;
    uint32_t matched_blocks = 0;              // read again below, by the promotion boundary
    uint32_t last_ckpt_pos = 0;
    if (prefix_cache.ready() && n_pre && pv.count == 0) {
      uint32_t& matched = matched_blocks;
      std::string rerr;
      uint32_t hit = 0;
      {
        // lookup reads the cache index and restore writes this slot's KV; both must be serialized
        // against the other slot's publish, which mutates the same index and stage pool. lookup
        // was previously outside the lock, racing publish's hash-table writes.
        std::unique_lock<std::mutex> step(engine_mu);
        activate_slot(slot);
        hit = prefix_cache.lookup(ids.data(), n_pre, &matched);   // index only, no I/O
        if (hit) kv_reserve_for((uint64_t)hit + 2);
        if (hit && prefix_cache.restore(ids.data(), hit, &rerr)) {
          model.restore_state(&st, hit, ids.data());
          from = hit;
          last_ckpt_pos = hit;
        }
      }
      // One line a request. What a prefix cache does is invisible from the outside — a miss and a
      // hit differ only in how long the reply took — so the hit length is reported rather than left
      // to be inferred from a latency that also moves with residency and acceptance.
      // A digest of the leading tokens, because "0 blocks matched" has two very different causes:
      // a store that never got them, and a render that does not begin the same way twice.
      uint64_t idh = 1469598103934665603ull;
      const uint32_t nlead = std::min<uint32_t>(n_pre, prefix_cache.block_tokens());
      for (uint32_t i = 0; i < nlead; ++i)
        for (int k = 0; k < 4; ++k) { idh ^= (ids[i] >> (8*k)) & 0xFF; idh *= 1099511628211ull; }
      aff::ui::err("prefix cache: %u/%u prompt tokens restored, %u to prefill (%u blocks of %u "
                   "matched, lead %u tok %016llx)\n", from, n_pre, n_pre - from, matched,
                   n_pre / prefix_cache.block_tokens(), nlead, (unsigned long long)idh);
      if (hit && !from) {
        // Loud, and then a full prefill. A cache that cannot be read is a slow request rather than
        // a wrong one — the restore either completed or wrote rows that the prefill about to run
        // overwrites before anything reads them — but it is still a fault, and a silent one would
        // read for months as a cache that simply never helps.
        aff::ui::err("prefix cache: %s — prefilling %u tokens from scratch\n",
                     rerr.c_str(), n_pre);
      }
    }
    res->cached_tokens = from;  // Actual successful restore, before any recomputation/promotion.
    // ---- the promotion boundary --------------------------------------------------------------
    //
    // `lookup` returns two different numbers and both of them matter. `from` is where a
    // RESUME POINT exists, and one exists only where some request ended; `matched` is how many
    // leading BLOCKS the store holds, and blocks are shared between conversations, so a fresh
    // conversation whose opening is a common system prompt routinely matches many blocks and
    // resumes at none of them. Those blocks are then re-derived on this prefill and thrown away.
    //
    // Ending a prefill exactly on that boundary and publishing there converts them into a resume
    // point for every later request through the same prefix. It costs one extra `publish` — the
    // blocks below it are already held, so what is written is the checkpoint alone — and no extra
    // model work: the same tokens are prefilled either way, in two calls instead of one.
    //
    // GUARDED BY THE TAP. `forward_prefill` hands back the DSpark taps for the last `sliding`
    // positions of ITS OWN call, so a split that leaves the second call shorter than the window
    // seeds the draft with fewer rows and changes what it proposes. A boundary that close to the
    // end is also worth nothing, so it is simply not taken.
    const bool dry_requested =
        req.dry_delta < 0.0f ? false : (req.dry_delta > 0.0f || sample_cfg.dry_delta > 0.0f);
    std::future<aff::SuffixSessionPool::Lease> sfx_fut = [&] {
      if (!n_pre && !ids.size()) return std::future<aff::SuffixSessionPool::Lease>{};
      SamplerConfig dry_hint;
      dry_hint.dry_delta = dry_requested ? 1.0f : 0.0f;
      dry_hint.dry_ngram = sample_cfg.dry_ngram;
      return launch_suffix_acquire(ids, &dry_hint);
    }();
    const uint32_t promote_min_rem = [] {
      const char* s = std::getenv("AFF_PCACHE_PROMOTE_MIN_REM");
      if (!s || !*s) return 512u;
      char* end = nullptr;
      const unsigned long x = std::strtoul(s, &end, 10);
      return end == s ? 512u : (uint32_t)x;
    }();
    uint32_t promote = 0;
    if (prefix_cache.ready() && pv.count == 0) {
      const uint64_t b = (uint64_t)matched_blocks * prefix_cache.block_tokens();
      if (b > from && b + std::max<uint32_t>(c.sliding, promote_min_rem) <= n_pre) promote = (uint32_t)b;
    }
    if (promote) {
      if (!heartbeat_fn()) {
        res->finish_reason = "stop";
        sink("", Delta::Content, true);
        return;
      }
      std::unique_lock<std::mutex> step(engine_mu);
      activate_slot(slot);
      kv_reserve_for((uint64_t)promote + 2);
      watch_prefill(true);
      bool pre_ok = false;
      {
        PrefillAliveGuard alive_guard(model, &heartbeat_fn);
        pre_ok = model.forward_prefill(ids.data() + from, promote - from, &st, nullptr,
                                       nullptr, nullptr, true, &blk);
      }
      dense_gpu.sync_devices();
      if (dense_gpu.n_slots() > 1) dense_gpu.tp_reset_seq();
      watch_prefill(false);
      if (!pre_ok || !heartbeat_fn()) {
        dash.stage(aff::ui::Stage::Serve, serve_addr);
        res->finish_reason = "stop";
        sink("", Delta::Content, true);
        return;
      }
      std::string perr;
      if (!prefix_cache.publish(ids.data(), promote, &perr))
        aff::ui::err("prefix cache: %s\n", perr.c_str());
      else {
        last_ckpt_pos = promote;
        aff::ui::err("prefix cache: promoted a resume point at %u (%u blocks held)\n",
                     promote, matched_blocks);
      }
      from = promote;
    }
    const uint32_t stride_blocks = [] {
      const char* s = std::getenv("AFF_PCACHE_STRIDE_BLOCKS");
      return (s && *s) ? (uint32_t)std::strtoul(s, nullptr, 10) : 64u;
    }();
    const bool prefill_ckpt_on = [] {
      const char* s = std::getenv("AFF_PCACHE_PREFILL_CKPT");
      return s && *s && std::strcmp(s, "0") != 0;
    }();
    // Leave the final sliding window (128 tokens) past the prefill checkpoint when DSpark is active
    // so a full prompt restore still prefills that tail and warms the 3-layer draft KV cache.
    const uint32_t prefill_ckpt_pos =
        (prefill_ckpt_on && prefix_cache.ready() && pv.count == 0)
            ? (dspark_on ? (n_pre > c.sliding ? n_pre - c.sliding : 0u) : n_pre)
            : 0u;
    while (n_pre > from) {
      uint32_t target = n_pre;
      if (prefix_cache.ready() && pv.count == 0 && stride_blocks > 0) {
        const uint32_t B = prefix_cache.block_tokens();
        const uint64_t raw_stride = (uint64_t)stride_blocks * B;
        uint64_t step = raw_stride;
        if (prefill_chunk > 0 && B > 0) {
          const uint64_t g = std::gcd((uint64_t)prefill_chunk, (uint64_t)B);
          const uint64_t unit = ((uint64_t)prefill_chunk / g) * (uint64_t)B;
          if (unit > 0 && unit <= raw_stride * 2)
            step = ((raw_stride + unit - 1) / unit) * unit;
          else
            step = ((raw_stride + prefill_chunk - 1) / prefill_chunk) * prefill_chunk;
        }
        const uint64_t next_ckpt = (uint64_t)from + step;
        if (next_ckpt > from && next_ckpt < n_pre && next_ckpt + c.sliding <= n_pre)
          target = (uint32_t)next_ckpt;
      }
      if (prefill_ckpt_pos > from && prefill_ckpt_pos < target &&
          prefill_ckpt_pos >= last_ckpt_pos + prefix_cache.block_tokens()) {
        target = prefill_ckpt_pos;
      }
      if (!heartbeat_fn()) {
        res->finish_reason = "stop";
        sink("", Delta::Content, true);
        return;
      }
      std::unique_lock<std::mutex> step(engine_mu);
      activate_slot(slot);
      kv_reserve_for(target == n_pre ? (uint64_t)ids.size() + 2 : (uint64_t)target + 2);
      watch_prefill(true);
      bool pre_ok = false;
      {
        PrefillAliveGuard alive_guard(model, &heartbeat_fn);
        pre_ok = model.forward_prefill(ids.data() + from, target - from, &st, nullptr,
                                       nullptr, nullptr, true, &blk,
                                       pv.count > 0 ? &pv : nullptr);
      }
      dense_gpu.sync_devices();
      if (dense_gpu.n_slots() > 1) dense_gpu.tp_reset_seq();
      watch_prefill(false);
      if (!pre_ok || !heartbeat_fn()) {
        dash.stage(aff::ui::Stage::Serve, serve_addr);
        res->finish_reason = "stop";
        sink("", Delta::Content, true);
        return;
      }
      if (target < n_pre && prefix_cache.ready()) {
        std::string perr;
        if (!prefix_cache.publish(ids.data(), target, &perr))
          aff::ui::err("prefix cache: %s\n", perr.c_str());
        else {
          last_ckpt_pos = target;
          if (target == prefill_ckpt_pos)
            aff::ui::err("prefix cache: prefill checkpoint at %u/%u tokens\n", target, n_pre);
          else
            aff::ui::err("prefix cache: stride checkpoint at %u/%u tokens\n", target, n_pre);
        }
      }
      from = target;
    }
    if (prefill_ckpt_pos == n_pre && prefix_cache.ready() && pv.count == 0 &&
        n_pre >= last_ckpt_pos + prefix_cache.block_tokens()) {
      std::unique_lock<std::mutex> step(engine_mu);
      activate_slot(slot);
      std::string perr;
      if (!prefix_cache.publish(ids.data(), n_pre, &perr))
        aff::ui::err("prefix cache: %s\n", perr.c_str());
      else {
        last_ckpt_pos = n_pre;
        aff::ui::err("prefix cache: prefill checkpoint at %u tokens\n", n_pre);
      }
    }
#ifdef AFF_WITH_HIP
    if (pcache_verify && n_pre) {
      std::unique_lock<std::mutex> step(engine_mu);
      activate_slot(slot);
      // Every live row, in the region order the store uses. The append-only parts are hashed only
      // as far as the position reaches, because rows past it are whatever the last conversation
      // left and are never read; the rings are hashed whole, because all of them are live.
      //
      // Both ranks, separately. The cache is replicated and a save reads rank 0 alone, so if the
      // two ever disagreed a restore would quietly make them agree — and every claim about the
      // cache being one thing would have been wrong for as long as it had been running.
      static const char* kPartName[] = {"raw", "comp", "idx8", "idxscale", "hist", "idxhist"};
      // One column a rank, and every rank compared against rank 0. Comparing against rank 0 rather
      // than pairwise is what keeps this complete at any rank count: the cache is meant to be one
      // replicated thing, so agreeing with rank 0 is agreeing with each other, and a rank that
      // drifted shows up whichever one it is.
      const size_t nrank = dense_gpu.ranks();
      uint64_t h[kMaxRanks];
      for (size_t r = 0; r < kMaxRanks; ++r) h[r] = 1469598103934665603ull;
      uint32_t split = 0;
      std::string first_split;
      for (const KvRegion& r : pcache_regions) {
        // What attention will actually READ, not what the buffer holds. The raw ring is 383 slots so
        // that a whole sub-batch can commit before any of it attends, but only the last `sliding`
        // of them are ever in a window; the rest hold positions that have scrolled out, and rows
        // that speculation wrote and rolled back. Hashing those compares the engine's litter and
        // says nothing about the state.
        const bool raw = (DenseGpu::KvPart)r.part == DenseGpu::KvPart::Raw;
        const uint64_t rows = r.ratio ? n_pre / r.ratio
                                      : (raw ? std::min<uint64_t>(n_pre, c.sliding) : r.rows);
        if (!rows) continue;
        const uint64_t lo = raw ? (n_pre - rows) % r.rows : 0;
        // The window wraps, so it is up to two runs of slots.
        const uint64_t n0 = std::min(rows, r.rows - lo), n1 = rows - n0;
        uint64_t rh[kMaxRanks];
        for (size_t rank = 0; rank < kMaxRanks; ++rank) rh[rank] = 1469598103934665603ull;
        for (size_t rank = 0; rank < nrank; ++rank)
          for (uint64_t* dst : {&rh[rank], &h[rank]}) {
            dense_gpu.kv_part_hash((DenseGpu::KvPart)r.part, r.layer, lo, n0, rank, dst);
            if (n1) dense_gpu.kv_part_hash((DenseGpu::KvPart)r.part, r.layer, 0, n1, rank, dst);
          }
        bool region_split = false;
        for (size_t rank = 1; rank < nrank; ++rank) region_split |= rh[rank] != rh[0];
        if (region_split) {
          if (!split++)
            first_split = std::string(kPartName[r.part < 6 ? r.part : 0]) + " layer " +
                          std::to_string(r.layer);
        }
        // Per region, so two runs can be diffed to say WHICH state a restore failed to reproduce.
        // A single total tells you only that something moved.
        std::string cols;
        for (size_t rank = 0; rank < nrank; ++rank) {
          char buf[24];
          std::snprintf(buf, sizeof buf, " %016llx", (unsigned long long)rh[rank]);
          cols += buf;
        }
        aff::ui::err("kv-region pos %u %-8s L%-2u rows %-7llu%s\n", n_pre,
                     kPartName[r.part < 6 ? r.part : 0], r.layer, (unsigned long long)rows,
                     cols.c_str());
        // ...and, for the append-only parts, at quarter points of the row order. Rows are laid down
        // in position order, so the first quarter to disagree between two runs says which POSITIONS
        // a restore reproduced and which it did not. Without this a whole-region mismatch cannot be
        // told apart from a mismatch in the last row.
        if (r.ratio)
          for (int q = 1; q <= 4; ++q) {
            const uint64_t n = rows * q / 4;
            if (!n) continue;
            uint64_t qh = 1469598103934665603ull;
            dense_gpu.kv_part_hash((DenseGpu::KvPart)r.part, r.layer, 0, n, 0, &qh);
            aff::ui::err("kv-quart pos %u %-8s L%-2u q%d rows %-7llu %016llx\n", n_pre,
                         kPartName[r.part < 6 ? r.part : 0], r.layer, q,
                         (unsigned long long)n, (unsigned long long)qh);
          }
      }
      std::string totals;
      for (size_t rank = 0; rank < nrank; ++rank) {
        char buf[40];
        std::snprintf(buf, sizeof buf, " rank%zu %016llx", rank, (unsigned long long)h[rank]);
        totals += buf;
      }
      aff::ui::err("kv-hash: pos %u restored %u prefilled %u %s"
                   "  cross-rank splits %u/%zu%s%s\n",
                   n_pre, from, n_pre - from, totals.c_str(),
                   split, pcache_regions.size(), split ? " first at " : "", first_split.c_str());
    }
#endif

    // The raw turn, kept whole. Tool markup is not content and cannot be understood a piece at a
    // time, so what streams is text and what is parsed is the whole thing.
    std::string raw;
    const std::string think_end = kThinkEnd;
    size_t streamed = 0;
    bool saw_marker = false;
    size_t marker_at = std::string::npos;   // where the tool-call block opened (for the close search)
    ToolBlockScanState tool_scan;
    // Every string that must be recognised whole before any of it is emitted (zero-alloc views).
    static constexpr std::string_view kToolSentinels[] = {
      "\n\n<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls",
      "\n\n<\xef\xbd\x9c" "DSML\xef\xbd\x9c" " calls",
      "\n\n<\xef\xbd\x9c" "DSML\xef\xbd\x9c",
      "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" " calls",
      "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "tool_calls",
      "<\xef\xbd\x9c" "DSML\xef\xbd\x9c",
      "<invoke",
    };
    // In thinking mode the reasoning streams on its OWN channel. It must not go out as
    // `delta.content` — that puts the model's deliberation, and then a bare </think>, into the
    // client's transcript as if it were the reply — but dropping it is just as wrong, because a
    // client that renders reasoning has nothing to render. So it goes out as `reasoning_content`
    // until the block closes, and as content after.
    const ThinkingMode gen_tm = (eo.thinking_mode == ThinkingMode::Thinking && !eo.suppress_final_think)
                                    ? ThinkingMode::Thinking
                                    : ThinkingMode::Chat;
    bool open_think = !raw_mode && gen_tm == ThinkingMode::Thinking;
    size_t think_streamed = 0;
    uint32_t counted_think_tokens = 0;
    // A token boundary is not a character boundary: an emoji arrives as two tokens, and cutting
    // between them puts half a character in a JSON string, which is not valid UTF-8 and not valid
    // JSON. Back the cut up to the last complete character; the rest goes out with the next token.
    auto utf8_end = [](const std::string& s, size_t end) -> size_t {
      return aff::utf8_safe_end(s, end);
    };

    // The model card's settings unless the request overrides them, and a random seed so two
    // identical requests are two samples rather than one answer twice. `temperature: 0` still
    // reaches the greedy path inside the sampler, so a caller can ask for determinism.
    SamplerConfig sc;
    sc.temperature = req.has_temperature ? req.temperature : 1.0f;
    sc.top_p = req.has_top_p ? req.top_p : 0.95f;
    sc.top_k = req.top_k;
    sc.min_p = req.min_p;
    // Request value wins; the process default (`--repeat-penalty`) applies when the request leaves
    // it at the neutral 1.0. A penalty of 0 or less is a client error worth ignoring rather than
    // dividing by zero: fall back to neutral.
    sc.repeat_penalty = (req.repeat_penalty > 0.0f && req.repeat_penalty != 1.0f)
                            ? req.repeat_penalty : sample_cfg.repeat_penalty;
    sc.repeat_last_n = req.repeat_last_n ? req.repeat_last_n : sample_cfg.repeat_last_n;
    // A NEGATIVE request value disables DRY for this call; 0 means "engine default".
    sc.dry_delta = req.dry_delta < 0.0f ? 0.0f
                 : (req.dry_delta > 0.0f ? req.dry_delta : sample_cfg.dry_delta);
    sc.dry_ngram = sample_cfg.dry_ngram;
    sc.dry_window = sample_cfg.dry_window;
    sc.dry_min_repeats = sample_cfg.dry_min_repeats;
    sc.seed = req.seed ? req.seed : (uint64_t)std::random_device{}();


    const bool arm_budget = !raw_mode && eo.thinking_mode == ThinkingMode::Thinking &&
                            !eo.suppress_final_think && !think_close_ids.empty() &&
                            total_budget > think_close_ids.size() + 1 && think_reply_reserve > 0;
    BudgetHook budget_hook;
    ThinkingBudget budget;
    ThinkingBudget* budget_ptr = nullptr;
    if (arm_budget) {
      auto env_int = [](const char* k, int def) {
        const char* s = std::getenv(k);
        return (s && *s) ? std::atoi(s) : def;
      };
      auto env_float = [](const char* k, float def) {
        const char* s = std::getenv(k);
        return (s && *s) ? std::strtof(s, nullptr) : def;
      };
      budget_hook.close_token_ids = think_close_ids;
      budget_hook.marker_token_ids = think_marker_ids;
      budget_hook.hard_limit_remaining =
          reply_reserve_within(think_reply_reserve, (int)total_budget);
      budget_hook.loop_span = 64;
      budget_hook.loop_repeats = think_loop_repeats;
      budget_hook.freeze_enabled = think_freeze_breaker;
      budget_hook.freeze_min_tokens = 512;
      budget_hook.freeze_window = 256;
      budget_hook.freeze_nl_thresh = 64;
      budget_hook.freeze_distinct_max = std::max(1, env_int("AFF_THINK_FREEZE_DISTINCT", 56));
      budget_hook.freeze_nl_sorted = &think_nl_ids;
      budget_hook.short_loop_span = std::max(0, env_int("AFF_THINK_SHORT_LOOP_SPAN", 16));
      budget_hook.short_loop_repeats = std::max(0, env_int("AFF_THINK_SHORT_LOOP_REPEATS", 3));
      budget_hook.short_loop_window = std::max(1, env_int("AFF_THINK_SHORT_LOOP_WINDOW", 1024));
      budget_hook.novelty_window = std::max(0, env_int("AFF_THINK_NOVELTY_WINDOW", 512));
      budget_hook.novelty_min_ratio = std::clamp(env_float("AFF_THINK_NOVELTY_MIN", 0.28f), 0.0f, 1.0f);
      budget_hook.novelty_min_tokens = std::max(0, env_int("AFF_THINK_NOVELTY_MIN_TOKENS", 1024));
      budget_hook.short_novelty_window =
          std::max(0, env_int("AFF_THINK_SHORT_NOVELTY_WINDOW", 128));
      budget_hook.short_novelty_min_tokens =
          std::max(0, env_int("AFF_THINK_SHORT_NOVELTY_MIN_TOKENS", 160));
      budget_hook.short_novelty_min_ratio =
          std::clamp(env_float("AFF_THINK_SHORT_NOVELTY_MIN", 0.20f), 0.0f, 1.0f);
      budget = ThinkingBudget(&budget_hook, (int)total_budget);
      budget_ptr = &budget;
    }

    const bool think_ckpt_on = [] {
      const char* s = std::getenv("AFF_PCACHE_THINK_CKPT");
      return !s || !*s || std::strcmp(s, "0") != 0;
    }();
    bool think_ckpt_armed = think_ckpt_on && prefix_cache.ready() && !raw_mode &&
                            gen_tm == ThinkingMode::Thinking && pv.count == 0;
    bool think_ckpt_pending = false;
    auto check_think_closed = [&]() -> bool {
      if (!think_ckpt_pending) return false;
      think_ckpt_pending = false;
      return true;
    };
    auto on_think_ckpt = [&](uint32_t pub_pos) {
      std::string perr;
      if (pub_pos && !prefix_cache.publish(hist.data(), pub_pos, &perr))
        aff::ui::err("prefix cache: %s\n", perr.c_str());
      else if (pub_pos) {
        last_ckpt_pos = pub_pos;
        aff::ui::err("prefix cache: think-close checkpoint at %u tokens\n", pub_pos);
      }
    };

    const bool dry_reset_on_think_close = [] {
      const char* s = std::getenv("AFF_DRY_RESET_ON_THINK_CLOSE");
      return !s || !*s || std::strcmp(s, "0") != 0;
    }();
    size_t dry_floor = hist.size();

    run_view = {ids.size(), total_budget, hist.size(), 0.0, std::chrono::steady_clock::now()};
    // Per-request speculation accounting. The counters are global and cumulative, so a snapshot
    // either side of the call is this request's share — which is the only way to see acceptance
    // collapse for ONE sequence while another is interleaved with it.
    const Model::PhaseProfile p_before = model.profile();
    const auto t_dec0 = std::chrono::steady_clock::now();
    const uint32_t made = spec_decode(slot, st, blk, ids.empty() ? 1u : ids.back(), hist, total_budget,
                                      /*ignore_eos_=*/req.ignore_eos, [&](uint32_t id) {
      if ((int32_t)id == tok.eos() && !req.ignore_eos) return false;
      if (tok.vocab_size()) raw += tok.decode_one(id);
      if (raw_mode) {
        size_t safe = raw.size();
        bool stopped = false;
        for (const auto& stop : req.stop) {
          if (stop.empty()) continue;
          const size_t at = raw.find(stop, streamed);
          if (at != std::string::npos && at < safe) { safe = at; stopped = true; }
        }
        if (!stopped) {
          const size_t orig_safe = safe;
          size_t min_safe = orig_safe;
          for (const auto& stop : req.stop)
            for (size_t n = std::min(stop.empty() ? size_t(0) : stop.size() - 1, orig_safe - streamed); n; --n)
              if (raw.compare(orig_safe - n, n, stop, 0, n) == 0) {
                min_safe = std::min(min_safe, orig_safe - n);
                break;
              }
          safe = std::max(streamed, utf8_end(raw, min_safe));
        }
        if (safe > streamed) {
          const auto piece = aff::sanitize_utf8(raw.substr(streamed, safe - streamed));
          streamed = safe;
          if (!sink(piece,Delta::Content,false)) return false;
        }
        if (stopped) raw.resize(safe);
        return !stopped;
      }
      if (open_think) {
        const size_t te = raw.find(think_end, think_streamed);
        // Everything up to the closing marker is reasoning. Hold back any tail that could still
        // BECOME that marker, or a partial "</thi" reaches the client as reasoning text.
        size_t safe_r = te == std::string::npos ? raw.size() : te;
        if (te == std::string::npos)
          for (size_t back = std::min(think_end.size() - 1, safe_r - think_streamed); back; --back)
            if (raw.compare(safe_r - back, back, think_end, 0, back) == 0) { safe_r -= back; break; }
        if (te == std::string::npos) safe_r = std::max(think_streamed, utf8_end(raw, safe_r));
        if (safe_r > think_streamed) {
          const std::string piece = aff::sanitize_utf8(raw.substr(think_streamed, safe_r - think_streamed));
          think_streamed = safe_r;
          if (!sink(piece, Delta::Reasoning, false)) return false;
        }
        if (te == std::string::npos) { ++counted_think_tokens; return true; }        // still reasoning
        open_think = false;
        if (dry_reset_on_think_close) dry_floor = hist.size();
        streamed = te + think_end.size();
        if (think_ckpt_armed) {
          think_ckpt_armed = false;
          if (hist.size() >= last_ckpt_pos + prefix_cache.block_tokens())
            think_ckpt_pending = true;
        }
      }
      // A tool call is withheld until it is complete, so nothing streams while its arguments are generated.
      // An empty, not-done piece is a heartbeat: the server turns it into an empty-delta SSE chunk when
      // the stream has been silent too long.
      if (saw_marker) {
        const size_t ce = tool_scan.scan(raw, marker_at);
        if (ce != std::string::npos) { raw.resize(ce); return false; }
        return sink(std::string(), Delta::Content, false);
      }
      // Hold back anything that might still become the tool-call marker. Without this the opening
      // "\n\n<" of a tool call is streamed as content and the client renders markup.
      size_t at = std::string::npos;
      for (const std::string_view m : kToolSentinels) {
        const size_t pos = raw.find(m, streamed);
        if (pos != std::string::npos && (at == std::string::npos || pos < at)) at = pos;
      }
      if (at != std::string::npos) { saw_marker = true; if (marker_at == std::string::npos) marker_at = at; }
      size_t safe = saw_marker ? at : raw.size();
      // A stop string is sought in the accumulated text, not in the piece: one that straddles two
      // tokens appears in neither. It also CUTS the reply — the stop text is not part of the answer
      // and OpenAI does not return it — so `raw` is truncated and not merely abandoned.
      size_t stop_at = std::string::npos;
      for (const std::string& sp : req.stop) {
        if (sp.empty()) continue;
        const size_t s = raw.find(sp, streamed);
        if (s < stop_at) stop_at = s;
      }
      const bool hit_stop = stop_at != std::string::npos && stop_at <= safe;
      if (hit_stop) safe = stop_at;
      // Neither a marker nor a stop string may be emitted in halves, so any tail that could still
      // become one waits for the next token — as does a partial UTF-8 character.
      if (!saw_marker && !hit_stop) {
        const size_t orig_safe = safe;
        size_t min_safe = orig_safe;
        for (const std::string_view sen : kToolSentinels) {
          for (size_t back = std::min(sen.size() - 1, orig_safe - streamed); back; --back)
            if (raw.compare(orig_safe - back, back, sen.data(), back) == 0) {
              min_safe = std::min(min_safe, orig_safe - back);
              break;
            }
        }
        for (const std::string& sen : req.stop) {
          if (sen.empty()) continue;
          for (size_t back = std::min(sen.size() - 1, orig_safe - streamed); back; --back)
            if (raw.compare(orig_safe - back, back, sen.data(), back) == 0) {
              min_safe = std::min(min_safe, orig_safe - back);
              break;
            }
        }
        safe = std::max(streamed, utf8_end(raw, min_safe));
      }
      if (safe > streamed) {
        const std::string piece = aff::sanitize_utf8(raw.substr(streamed, safe - streamed));
        streamed = safe;
        if (!sink(piece, Delta::Content, false)) return false;
      }
      if (hit_stop) { raw.resize(stop_at); return false; }
      return true;
    }, &sc, nullptr, budget_ptr, check_think_closed, on_think_ckpt, &dry_floor, &sfx_fut);
    const auto t_dec_end = std::chrono::steady_clock::now();
    if (arm_budget && budget.force_closed()) {
      aff::ui::err("server: thinking budget force-closed </think> at %d/%u tokens (reason=%s)\n",
                   budget.thought_tokens(), total_budget, budget.close_reason());
    }
    res->prompt_tokens = (uint32_t)ids.size();
    res->completion_tokens = made;
    res->reasoning_tokens = arm_budget ? (uint32_t)budget.thought_tokens() : counted_think_tokens;
    // Back to the idle banner: the stage was moved to prefill and then decode by this request, and
    // a server that stayed on "decode" between requests would report the last one forever.
    dash.stage(aff::ui::Stage::Serve, serve_addr);
    // Offer the whole turn to the store while the cards still hold it.
    //
    // The caches can be AHEAD of the transcript here. A verify block runs `nd + 1` tokens through
    // the model and only then emits them, so a budget that runs out mid-block leaves positions fed
    // that no client ever saw. Publishing `st.pos` of them would store a prefix that does not match
    // its own token ids and could never be looked up again; refusing to publish when they disagree
    // silently disables the cache for exactly those requests, and whether a request is one of them
    // depends on where acceptance happens to land.
    //
    // So the state is wound back to the transcript first. That is the same rollback speculation
    // already does after a rejected tail, and it is safe for the same reason: the rows above `upto`
    // are overwritten by the next tokens before anything reads them.
    if (prefix_cache.ready() && !hist.empty()) {
      const char* post_sse_env = std::getenv("AFF_PCACHE_POST_SSE");
      const bool post_sse = !post_sse_env || !*post_sse_env || std::strcmp(post_sse_env, "0") != 0;
      // A raw one-token request is also used to prime an input prefix. Speculative
      // verification can have consumed its generated token; do not let that discarded
      // output become a cache hit in the following request. Keep normal turns unchanged.
      const size_t cache_end = raw_mode && total_budget == 1 ? ids.size() : hist.size();
      const uint32_t upto = (uint32_t)std::min<size_t>(st.pos, cache_end);
      {
        std::unique_lock<std::mutex> step(engine_mu);
        activate_slot(slot);
        if (st.pos > upto) model.rollback(&st, upto);
        if (!post_sse && upto) {
          const auto t_pub0 = std::chrono::steady_clock::now();
          std::string perr;
          if (!prefix_cache.publish(hist.data(), upto, &perr))
            aff::ui::err("prefix cache: %s\n", perr.c_str());
          const double pub_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pub0).count();
          if (pub_ms > 10.0)
            aff::ui::err("prefix cache: published %u tokens in %.1f ms\n", upto, pub_ms);
        }
      }
      if (post_sse && upto) {
        res->post_send = [&prefix_cache, &activate_slot, &engine_mu, slot, upto,
                          pub_ids = std::move(hist)]() {
          std::unique_lock<std::mutex> step(engine_mu);
          activate_slot(slot);
          const auto t_pub0 = std::chrono::steady_clock::now();
          std::string perr;
          if (!prefix_cache.publish(pub_ids.data(), upto, &perr))
            aff::ui::err("prefix cache: %s\n", perr.c_str());
          const double pub_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pub0).count();
          if (pub_ms > 10.0)
            aff::ui::err("prefix cache: published %u tokens in %.1f ms\n", upto, pub_ms);
        };
      }
    }
    // Truncation has to be distinguishable from a finished answer: a caller that sees "stop" on a
    // reply cut at max_tokens has no way to know it was cut, and will hand the fragment on as whole.
    {
      const Model::PhaseProfile& pa = model.profile();
      const uint64_t nb = pa.blocks - p_before.blocks;
      const uint64_t nd = pa.drafted - p_before.drafted;
      const uint64_t na = pa.accepted - p_before.accepted;
      const double el =
          std::chrono::duration<double>(t_dec_end - t_dec0).count();
      aff::ui::err("slot %u: %u tok in %.2fs (%.1f t/s), %llu blocks, %llu drafted, %llu accepted "
                   "(%.1f%%, %.2f tok/block)\n", slot, made, el, el > 0 ? made / el : 0.0,
                   (unsigned long long)nb, (unsigned long long)nd, (unsigned long long)na,
                   nd ? 100.0 * (double)na / (double)nd : 0.0,
                   nb ? (double)made / (double)nb : 0.0);
    }
    // The budget is spent inside spec_decode rather than in the sink below it, so the only thing
    // that says which way the run ended is whether it produced the whole allowance -- EOS and every
    // stop string return early and leave `made` short.
    const bool hit_budget = total_budget && made >= total_budget;
    // Whatever a hold-back is still holding. Without this the last characters are dropped whenever
    // the turn ends on something that could have begun a marker -- a trailing newline is enough,
    // and the tool marker starts with two. A block that never closed stays on its own channel: the
    // whole turn is reasoning, and flushing it as content would hand the caller deliberation as an
    // answer.
    if (open_think) {
      if (think_streamed < raw.size())
        sink(aff::sanitize_utf8(raw.substr(think_streamed)), Delta::Reasoning, false);
    } else if (!saw_marker && streamed < raw.size()) {
      sink(aff::sanitize_utf8(raw.substr(streamed)), Delta::Content, false);
    }

    const std::string clean_raw = aff::sanitize_utf8(raw);

    if (raw_mode) {
      res->content = clean_raw;
      res->finish_reason = hit_budget ? "length" : "stop";
      sink("", Delta::Content, true);
      return;
    }

    const ThinkingMode tm = gen_tm;
    ParsedMessage pm = parse_completion(clean_raw + kEosStr, tm);
    if (tm == ThinkingMode::Thinking && clean_raw.find(kThinkEnd) == std::string::npos) {
      // The model sometimes writes a complete tool-call block inside the reasoning channel and
      // EOSes without ever closing <think>. Its intent is a tool call, just in the wrong
      // channel. Re-parse the raw text in Chat mode, which skips the think-block framing and
      // reads straight to the <|DSML|tool_calls marker. If that yields tool calls, emit them
      // as structured tool_calls instead of dropping the turn as a budget failure.
      // Re-parse in Chat mode: it skips the think-block framing and reads straight to the
      // <|DSML|tool_calls marker. Use its .content (the lead-in text, DSML stripped) as
      // reasoning_content — NOT raw, which still holds the DSML block. Replaying raw back as
      // reasoning_content would re-encode the tool-call markup INSIDE the next turn's
      //  span and poison the model's view of its own prior turn.
      ParsedMessage recovered = parse_completion(clean_raw + kEosStr, ThinkingMode::Chat);
      if (recovered.ok && !recovered.tool_calls.empty()) {
        res->reasoning_content = recovered.content;
        static std::atomic<uint64_t> tc_seq{0};
        const uint64_t tseq = ++tc_seq;
        for (size_t i = 0; i < recovered.tool_calls.size(); ++i)
          res->tool_calls.push_back(ToolCallIO{"call_" + std::to_string(tseq) + "_" + std::to_string(i),
                                               recovered.tool_calls[i].name,
                                               recovered.tool_calls[i].arguments,
                                               recovered.tool_calls[i].ns});
        res->finish_reason = "tool_calls";
      } else if (hit_budget) {
      // The reasoning allowance ran out before the block closed. That text is reasoning, not an
      // answer, and returning it as `content` hands the caller the model's deliberation as if it had
      // replied. Said on stderr too, because an empty content with finish_reason "length" is easy
      // for a client to render as "the model stopped" when the cause is a budget.
      res->reasoning_content = clean_raw;
      res->finish_reason = "length";
      aff::ui::err("server: the reasoning block did not close within the %u token budget (%s), so "
                   "there is no answer to return. Raise it with --max-tokens-floor, or send "
                   "thinking_mode \"chat\" to spend the whole budget on the answer.\n",
                   total_budget,
                   floored              ? "--max-tokens-floor"
                   : req.has_max_tokens ? "max_tokens"
                                        : "the context left after the prompt");
      } else {
      // Premature EOS (or stop string) inside <think> well below the token budget. Returning
      // finish_reason "length" here misleads agent harnesses into thinking-budget-exhaustion abort
      // paths instead of empty-turn / thinking-prefill continuation nudges.
      res->reasoning_content = clean_raw;
      res->finish_reason = "stop";
      aff::ui::err("server: the reasoning block ended early at %u/%u tokens before </think>; "
                   "returning finish_reason \"stop\" with reasoning_content only.\n",
                   made, total_budget);
      }
    } else if (!pm.ok) {
      // A generation the parser cannot frame is still the model's output, and the client gets it
      // rather than an error: the alternative is discarding a turn because its markup was odd.
      split_thinking_fallback(clean_raw, tm, &res->reasoning_content, &res->content);
      aff::ui::err("server: unframed completion (%s); preserved %s split\n",
                   pm.error.c_str(),
                   res->reasoning_content.empty() ? "raw" : "thinking");
      res->finish_reason = "stop";
    } else {
      res->content = pm.content;
      res->reasoning_content = pm.reasoning_content;
      static std::atomic<uint64_t> tc_seq_ok{0};
      const uint64_t tseq = pm.tool_calls.empty() ? 0 : ++tc_seq_ok;
      for (size_t i = 0; i < pm.tool_calls.size(); ++i)
        res->tool_calls.push_back(ToolCallIO{"call_" + std::to_string(tseq) + "_" + std::to_string(i),
                                             pm.tool_calls[i].name,
                                             pm.tool_calls[i].arguments,
                                             pm.tool_calls[i].ns});
      res->finish_reason = pm.tool_calls.empty() ? "stop" : "tool_calls";
    }
    if (hit_budget && res->finish_reason == "stop") res->finish_reason = "length";
    sink("", Delta::Content, true);
  }, &err);
  if (!ok) { aff::ui::err("server: %s\n", err.c_str()); return 1; }

  aff::ui::out("listening on http://%s:%u  (hit rate will be reported on exit)\n", host.c_str(), srv.port());
  serve_addr = sfmt("http://%s:%u", host.c_str(), srv.port());
  dash.stage(aff::ui::Stage::Serve, serve_addr);

  // Interactively, "q" or EOF on stdin quits. Detached, stdin is closed or /dev/null and waiting on
  // it would exit immediately, so the server waits for a signal instead.
  if (dash.running()) {
    // The dashboard holds stdin in raw mode with VMIN=0 and reads `q` itself. An fgets against that
    // returns nothing and would take the EOF branch below, so the server would exit the instant it
    // started listening.
    while (!dash.quit_requested() && !g_stop)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
  } else if (::isatty(STDIN_FILENO)) {
    for (;;) {
      char line[64];
      if (!std::fgets(line, sizeof(line), stdin)) break;
      if (!std::strncmp(line, "q", 1)) break;
    }
  } else {
    std::signal(SIGINT, [](int) { g_stop = 1; });
    std::signal(SIGTERM, [](int) { g_stop = 1; });
    while (!g_stop) ::pause();
  }
  srv.stop();
  if (prefix_cache.ready()) {
    const PrefixCacheStats& p = prefix_cache.stats();
    aff::ui::out("prefix cache: %llu/%llu requests resumed, %llu tokens restored, "
                "%llu blocks written (%llu evicted), %llu checkpoints, %.1f GiB read / %.1f GiB "
                "written\n",
                (unsigned long long)p.hits, (unsigned long long)p.lookups,
                (unsigned long long)p.tokens_restored, (unsigned long long)p.blocks_written,
                (unsigned long long)p.blocks_evicted, (unsigned long long)p.ckpts_written,
                p.bytes_read / 1073741824.0, p.bytes_written / 1073741824.0);
    if (p.verify_misses)
      aff::ui::out("prefix cache: %llu entries failed verification and were not used\n",
                  (unsigned long long)p.verify_misses);
  }
  return 0;
}
