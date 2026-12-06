// The MoE dispatch plan, built on the device.
//
// WHAT THIS REPLACES. Per layer per card, `run_batch_device` does a host-side pass that decides
// which experts this dispatch touches, where each one's bytes are, how the routed (token, expert)
// slots are grouped, and what the expert GEMM's tile list looks like. That pass needs the router's
// selection, the router's selection lives on the device, and the only way the host gets it is a
// `hipStreamSynchronize` — which waits for the whole previous layer's chain including the hybrid
// tier's PCIe reads, once a layer.
//
// The host pass is not free either: it is tens of microseconds a call on the card that pays the cold
// misses, on top of the drain.
//
// WHAT MAKES IT POSSIBLE. Two things the engine already has:
//
//   * the placement table (static_placement.h) — one 64-bit word per (layer, expert) per card
//     holding that card's shard base address with the tier in bit 0, written by the CPU at the one
//     point placement changes. That is the whole of what the host pass was computing from
//     `device_of_`/`offset_of_`/`pool_shard_dev`.
//   * `ExpertTile` was ALREADY a device array read by `expert_gemm_wmma_kernel` through
//     `tiles[blockIdx.y]`. The host was only filling it in.
//
// WHAT FIXES THE BITS, and it is narrower than it looks. The GEMM's epilogue STORES rather than
// accumulates and tiles cover disjoint arena columns, so permuting the tile list cannot change a
// bit. Exactly four things can:
//
//   1. `uniq` order — resident ascending, then pooled ascending — which fixes `start[e]`;
//   2. `counts[e]` and the prefix over that order;
//   3. within an expert, slots taken in ascending slot index, which fixes each slot's column;
//   4. `ord`/`run` — per token, its slots in ascending arena column — which fixes the scatter's
//      reduction order.
//
// This kernel reproduces all four exactly, and reproduces the tile order too, so the differential
// check against the host pass is a `memcmp` rather than a set comparison.
//
// THE ONE SIMPLIFICATION WORTH KNOWING. A token's top-k experts are distinct, so an expert appears
// at most once per token. Ordering the slots of one expert by slot index is therefore the same as
// ordering them by token, which is what lets rank-within-an-expert be a popcount over a per-token
// bitmask instead of a sequential cursor.

#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu/expert_kernel_hip.h"

namespace aff {

// Placement table entry low bits (all slab/pool shard bases are 256-byte aligned).
constexpr uint64_t kPlcResidentBit = 1ull;  // bit 0: shard is in VRAM
constexpr uint64_t kPlcEpFullBit   = 2ull;  // bit 1: owner card holds shard 0 + shard 1 contiguously
constexpr uint64_t kPlcSkipPeerBit = 4ull;  // bit 2: peer card skips expert (0 tiles, 0 PCIe, non-SSD)
constexpr uint64_t kPlcAddrMask    = ~7ull;

// Written by the kernel, read by the host only when it wants to know — never on the dispatch path.
struct MoePlanStatus {
  uint32_t taken;        // routed (token, expert) slots this card took
  uint32_t n_res;        // distinct resident experts; the rest of `uniq` is pooled
  uint32_t n_uniq;       // distinct experts touched
  uint32_t n_tiles;      // tiles emitted, both classes
  uint32_t bad;          // slots whose expert has no address: the SSD tier. Fatal, read lazily.
  uint32_t over;         // a class needed more tiles than `tile_cap`. Fatal: tiles were dropped.
  uint32_t n_pref = 0;   // pooled experts staged into `pref_slab`
  uint32_t n_res_slots = 0;  // resident slots [0, n_res_slots); pooled slots [n_res_slots, taken)
  uint32_t arena_ld = 0;     // column stride used by bg/bu/bydn and tok identity half
};

// ---- THE ACTIVATION RING: what the cards tell the CPU about routing ------------------------------
//
// The placement engine's only input is which experts a dispatch touched and how many of the block's
// tokens agreed — `ExpertHeat::observe` takes exactly that. Reading it off the host's copy of the
// selection is what forces the selection back, which is what makes the dispatch drain.
//
// The plan kernel already has the answer: `counts[e]` is a by-product of its histogram. It appends
// one record here and bumps a monotone head; the CPU reads it whenever it next wakes, one or more
// dispatches behind, and never on the critical path in either direction.
//
// Indexed by expert rather than a (list, count) pair, which is the shape `observe` takes. The
// conversion costs one 256-iteration pass on the host and buys a fixed-size record — and it makes
// the distinct list ASCENDING, which is what `ExpertHeat::note_missing`'s own comment already claims
// it is and the host loop it replaces was not.
//
// DELIBERATELY LOSSY AND COUNTED. The writer never blocks and never checks for space; a reader that
// falls more than `kActSlots` behind loses records and `head - tail` says exactly how many. Heat's
// ranking is insensitive to a small fraction of dropped records — but a ring that silently drops is
// a lie, so the harness asserts the drop rate rather than trusting it.
// 512, not the 256 V4 needed: V4.1 routes over 384 and the record is fixed-size, so a smaller one
// makes moe_plan_hip REFUSE (it will not silently drop a model's experts out of the heat ranking).
// The cost is the ring: kActSlots records of 4 bytes an expert, ~132 KiB a card at 512.
constexpr uint32_t kActExperts = 512;
constexpr uint32_t kActSlots = 64;

struct ActEntry {
  uint16_t exp;
  uint16_t cnt;
};

struct ActRecord {
  uint32_t layer;
  uint32_t mode;   // 0 = dense counts[], 1 = sparse entries[0..count)
  uint32_t count;  // mode==1: number of non-zero entries written
  uint32_t pad;
  union {
    uint32_t counts[kActExperts];     // slots per expert, 0 = not routed to
    ActEntry entries[kActExperts];    // sorted ascending by exp when mode == 1
  };
};

// `head` is on its own line and published last: the record's bytes are written, then a system-scope
// fence, then this. A reader that sees head > n has seen record n complete.
struct ActRing {
  ActRecord slot[kActSlots];
  alignas(128) unsigned long long head;
};

// Compact active-pooled-expert summary written by moe_plan_kernel when `pool_plan_out != nullptr`
// (`AFF_PREFILL_SDMA_RING=1`, wide prefill). In A1 v2 (zero-sync), `moe_sdma_build_batch_tiles_hip`
// reads `counts[]` and `start[]` directly on device without any host readback or synchronization.
struct MoePoolPlanOut {
  uint64_t pool_mask[8];         // 64 B bitmask over up to 512 experts (1 = active pooled)
  uint16_t counts[kActExperts];  // routed hit count per expert (0 if unrouted or non-pooled)
  uint32_t start[kActExperts];   // arena column start per expert
  uint32_t taken;                // total slots taken by this card
  uint32_t n_res_slots;          // resident slot boundary [0, n_res_slots)
  uint32_t n_pool;               // distinct active pooled experts
  uint32_t bad;                  // bad counter snapshot
};

constexpr uint32_t kSdmaBatchMaxExp = 32u;

// By-value batch expert list passed in kernarg to `moe_sdma_build_batch_tiles_hip` (68 B).
struct SdmaBatchExps {
  uint16_t exps[kSdmaBatchMaxExp];
  uint32_t n_exp;
};

// Lightweight pinned mapped host route mailbox written by moe_plan_narrow_kernel in decode
// (`nb_tok <= 16`) and polled by the NUMA-0 SDMA feeder thread (`AFF_DECODE_SDMA_PRESTAGE=1`).
// Strictly CWSR-safe: GPU publishes with system-scope release and NEVER spins on CPU.
constexpr uint32_t kDecPrestageMaxExp = 16u;
constexpr uint32_t kDecPrestageMailSlots = 32u;
constexpr uint32_t kDecPrestageRingCap = 16u;

struct DecPrestageMailSlot {
  uint32_t seq;
  uint32_t layer;
  uint32_t n_pool;
  uint32_t pad;
  uint16_t exp[kDecPrestageMaxExp];
};

struct DecPrestageMailbox {
  DecPrestageMailSlot slot[kDecPrestageMailSlots];
  alignas(128) unsigned long long head;
};

constexpr uint32_t dec_prestage_make_tag(uint32_t seq, uint32_t layer, uint32_t exp) {
  const uint32_t s16 = (seq % 65535u) + 1u;
  return (s16 << 16) | ((layer & 0x3Fu) << 10) | (exp & 0x3FFu);
}

// ---- PUBLISHING A PLACEMENT EDIT, IN STREAM ORDER ------------------------------------------------
//
// The placement table is written by the CPU and read by the cards. While the HOST built the
// dispatch, those two happened at the same instant: the mover's store and the membership pass that
// read it were the same thread, so a layer's dispatch saw exactly the placement that existed when
// that layer was issued.
//
// A KERNEL reads the table when it RUNS, which is an unbounded distance after the host issued it —
// and how far is set by how much lookahead the host has. So a plain host store publishes into the
// middle of a queue of dispatches that have not executed yet, and a promotion lands on some layer
// the host never chose. Nothing reads bad bytes (the mover's copy has landed and the quarantine
// still holds the old slot), but the expert's CLASS changes, `uniq` is ordered resident-before-
// pooled, that order fixes `start[e]`, and `start[e]` fixes the summation order. Different text,
// from the same binary and the same seed.
//
// It is not a race: it is one host store read at a distance the drain used to pin to one layer, so
// each drain interval gives its own reproducible answer.
//
// So the publish goes on the compute stream instead, as a handful of 64-bit stores in one launch.
// Then "the table a layer sees" is again "the table as of the moment that layer was issued", which
// is the property the host build had for free, and the device build is bit-identical to it at ANY
// lookahead depth — which is also what unblocks issuing more than one block ahead.
//
// A tick's worth, in one launch: the mover retires up to `moves_per_tick` moves at a time, and one
// launch for all of them is the difference between paying per tick and paying per move.
// The patch travels as a kernel ARGUMENT — 196 bytes, well inside the 4 KiB limit — so there is no
// staging buffer to allocate, no copy to order, and nothing to keep alive after the launch.
constexpr uint32_t kPlcPatchMax = 16;

struct PlcPatch {
  uint32_t n = 0;
  uint32_t idx[kPlcPatchMax] = {};
  uint64_t val[kPlcPatchMax] = {};
};

// `plc` is one card's table. Returns false only if the patch is over-full, which is a caller bug.
bool plc_publish_hip(uint64_t* plc, const PlcPatch& p, void* stream);

// The tile array is [3 planes][8 groups][tile_cap], a group being (class, NT bucket) — so the host
// can name the base of any region without knowing the routing, which is the whole point.
//
// EIGHT groups and not two, and that is not a convenience. `expert_gemm_wmma_hip` picks its
// (NT, MT) instantiation from the `max_nt` it is handed, and the instantiations are NOT bit-identical
// to one another: MT decides `kASz`, `kASz` decides `kSingleA`, and the single-buffered arm keeps its
// accumulators local to a j-group where the double-buffered one carries them across. Putting a whole
// class in one region forces one `max_nt` on every tile in it — a 6-wide decode tile computed on the
// arm a 64-wide one wants — and the summation changes, so identical plans emit different text.
//
// `counts[cls*4 + bucket]` is how many tiles each region actually holds; the host launches the
// regions its `nb_tok` makes reachable and pads the rest.
struct MoePlanArgs {
  // ---- in, all device-resident -------------------------------------------------------------------
  const uint32_t* sel = nullptr;      // [nb_tok][k] the router's choice, padded with e >= n_expert
  const float*    wt = nullptr;       // [nb_tok][k]
  const uint64_t* plc = nullptr;      // [n_layer][n_expert] this card's placement table
  uint32_t layer = 0, nb_tok = 0, k = 0, n_expert = 0;

  // ---- out, into the arena the dispatch already owns ---------------------------------------------
  uint32_t* tok = nullptr;            // [2*taken]: token id per slot, then identity for `down`
  float*    wt_out = nullptr;         // [taken] the router weight per slot
  uint32_t* ord = nullptr;            // [taken] slots sorted by token
  uint32_t* run = nullptr;            // [nb_tok+1] prefix of per-token slot counts
  uint32_t* slot_col = nullptr;       // [nb_tok*k] scratch: the arena column of each slot
  ExpertTile* tiles = nullptr;        // [3][8][tile_cap] or [3][plane_stride] when plane_stride>0
  uint32_t* counts = nullptr;         // [8] tiles per (class, bucket)
  MoePlanStatus* status = nullptr;
  // The activation ring, or null. One card writes it — the two select the same experts, so a ring
  // per card would carry every dispatch twice with identical contents.
  ActRing* act = nullptr;
  uint64_t* act_head = nullptr;
  bool sparse_act = true;

  // ---- the tile records' constants ---------------------------------------------------------------
  ExpertShardLayout shard{};
  uint16_t* bg = nullptr;             // gate/up/down output arenas, column-strided by `taken`
  uint16_t* bu = nullptr;
  uint16_t* bydn = nullptr;
  uint32_t tile_cap = 0;              // per-class capacity; see moe_plan_tile_cap
  // Optional per-group tile layout (AFF_MOVER_EV_WAIT=1): when `plane_stride > 0`, plane `pl`
  // spans `plane_stride` tiles and group `g` occupies `[group_off[g], group_off[g] + group_cap[g])`.
  // When `plane_stride == 0`, the legacy uniform `[3][8][tile_cap]` layout is used.
  uint32_t group_off[8] = {};
  uint32_t group_cap[8] = {};
  uint32_t plane_stride = 0;

  // Optional VRAM prefetch ring for pooled (cls == 1) experts (AFF_PREFETCH_RING=N) or
  // split-phase D.b_y prefill staging (`pref_cap_dn > 0`: Phase 1 gate/up uses `pref_cap`,
  // Phase 2 down uses `pref_cap_dn`).
  uint8_t*        pref_slab = nullptr;
  const uint8_t** pref_src  = nullptr;
  uint32_t        pref_cap  = 0;
  uint32_t        pref_cap_dn = 0;
  uint32_t        pref_min_tok = 0;
  bool            hybrid_tile128 = false;
  bool            res_tile128 = false;
  bool            unified_stream = false;
  bool            res_mall_multi = true;
  uint32_t        pref_min_hits = 0u;
  // When > 0, Down (`pl == 2`) writes [taken][dn_slot_major_dim] BF16 instead of [dim][taken], so
  // `T.y = bydn + (size_t)off * dn_slot_major_dim` (`T.ld` keeps `taken` + pooled bit unchanged).
  uint32_t        dn_slot_major_dim = 0u;

  // Explicit arena column stride for bg/bu/bydn and tok identity offset (0 = use `taken`).
  uint32_t        arena_ld = 0u;
  // Hybrid EP-Full mode (`AFF_BONUS_EP_FULL=1`):
  //   0 = dual-slot single-pass (decode/narrow: owner emits shard 0 + shard 1 in one dispatch)
  //   1 = prefill Pass 1 (owner emits shard 0 for EP-Full; peer skips kPlcSkipPeerBit)
  //   2 = prefill Pass 2 (owner emits ONLY shard 1 of kPlcEpFullBit experts)
  uint8_t         ep_mode = 0u;
  bool            has_ep_full = false;

  // A1 (`AFF_PREFILL_SDMA_RING=1`): skip pooled tile emission in moe_plan_kernel and populate
  // compact `pool_plan_out` so host drives double-buffered hardware SDMA batches on I.mv[dv].
  bool            skip_pooled_tiles = false;
  MoePoolPlanOut* pool_plan_out = nullptr;

  // A4 (`AFF_DECODE_SDMA_PRESTAGE=1`): decode route mailbox + per-pooled-tile expert id array.
  DecPrestageMailbox* dec_mail = nullptr;
  uint64_t*           dec_mail_head = nullptr;
  uint32_t            dec_mail_seq = 0u;
  uint16_t*           pool_tile_exp = nullptr;
};

// Bit 31 of ExpertTile::ld: marks pooled (host/non-resident) multi-tile experts (`ce > 128`)
// so expert_gemm_wmma_kernel uses MALL-cacheable loads (TH_LOAD_RT) instead of TH_LOAD_NT,
// allowing Tile 0 to populate gfx1201's 64 MiB MALL and Tiles 1..q-1 to hit MALL.
constexpr uint32_t kExpertTileCachePooledBit = 0x80000000u;

// One workgroup. `nb_tok` is handled in groups of 64 tokens, so decode is one group and a 1408-token
// prefill chunk is 22 — the same code either way.
//
// Returns false when the shape is outside what the kernel serves (n_expert or k above its bound, or
// the LDS block over what the device gives a workgroup), in which case the caller keeps the host
// pass. Refusing is deliberate: a silent fallback is how an A/B measures one arm twice.
bool moe_plan_hip(const MoePlanArgs& a, void* stream);

// Linear uint4 coalesced burst copy of pooled expert shards from `pref_src[i] + src_off` into
// `pref_slab + i * stride` on `stream` (the hybrid stream). When `copy_bytes == 0`, copies `stride`.
void moe_prefetch_pack_hip(uint8_t* pref_slab, const uint8_t* const* pref_src,
                           const MoePlanStatus* status, uint32_t stride, uint32_t pref_cap,
                           void* stream, uint32_t src_off = 0, uint32_t copy_bytes = 0);

// Range-partitioned SwiGLU + FP8 E4M3 quantization reading `[0, st_dev->n_res_slots)` for `part==0`,
// `[st_dev->n_res_slots, st_dev->taken)` for `part==1`, or `[0, st_dev->taken)` for `part==2`
// directly from device `MoePlanStatus` (using `st_dev->arena_ld` as row stride when non-zero).
void moe_swiglu_quant_split_hip(const uint16_t* g, const uint16_t* u, const float* wt,
                                uint8_t* q8, float* qs, uint32_t inter,
                                const MoePlanStatus* st_dev, uint32_t part, float limit,
                                void* stream, uint32_t taken_hint = 0,
                                bool allow_hadamard = true);

// A4 (`AFF_DECODE_SDMA_PRESTAGE=1`): 1-block non-spinning check-once kernel patching pooled tile
// pointers in group 4 to borrowed VRAM ring slots when `ring_tags[s] == expected_tag`, otherwise
// keeping UVA host_pool pointers unchanged. Zero GPU spin on CPU (100% CWSR-safe).
// When `down_only` is true, patches ONLY plane 2 (Down) assuming each ring slot starts at
// `shard.data_off[2]` (so `fields` and `rscales` use relative offsets `*_off[2] - data_off[2]`).
void moe_patch_pooled_ptrs_hip(ExpertTile* tiles, uint32_t plane_stride, uint32_t group4_off,
                               uint32_t group4_cap, const uint32_t* counts,
                               const uint16_t* tile_exp, ExpertShardLayout shard,
                               const uint32_t* ring_tags, uint8_t* const* ring_ptrs,
                               uint32_t n_slots, uint32_t seq, uint32_t layer,
                               uint32_t* hit_counter, void* stream, bool down_only = false);

// A4: 1-thread completion marker on D.stream signaling CPU SDMA feeder that `seq` finished reading
// pooled ring slots so slots with `use_seq <= done_seq` may be recycled safely.
void moe_dec_prestage_mark_done_hip(uint32_t* done_seq_dev, uint32_t seq, void* stream);

// A1 v2 (`AFF_PREFILL_SDMA_RING=1`, zero-sync): 1-block GPU kernel building ExpertTile arrays
// for one SDMA batch directly from device `MoePoolPlanOut` (`counts[]`, `start[]`) without host
// sync or H2D tile upload.
// Output layout per plane (`plane_stride = cap0 + cap1`):
//   bk0 `[0, cap0)`:         tiles with `1 <= nt <= 32` (`max_nt = 32`, `cap0 >= n_exp`)
//   bk1 `[cap0, cap0+cap1)`: tiles with `33 <= nt <= wmax` (`max_nt = wmax`)
// Unused tail entries are zeroed (`nt = 0`).
// `phase == 0`: populates Gate (`out_tiles`) and Up (`out_tiles + plane_stride`).
// `phase == 1`: populates Down (`out_tiles + 2 * plane_stride`), expecting `data_off[2]` at byte 0
//               of each `stride_al`-spaced slot in `ring_buf`.
void moe_sdma_build_batch_tiles_hip(
    SdmaBatchExps batch, const MoePoolPlanOut* d_plan, uint8_t* ring_buf, uint32_t stride_al,
    ExpertShardLayout shard, const uint32_t* tok_base, uint16_t* bg, uint16_t* bu,
    uint16_t* bydn, uint32_t arena_ld, uint32_t wmax, uint32_t phase,
    uint32_t dn_slot_major_dim, ExpertTile* out_tiles, uint32_t cap0, uint32_t cap1,
    void* stream);

// The dynamic LDS the kernel needs, so the caller can refuse before launching rather than after.
size_t moe_plan_lds_bytes(uint32_t n_expert, uint32_t nb_tok);

// Narrow specialization bounds (`AFF_MOE_PLAN_NARROW=1`, default ON): 256-thread single-WG plan
// staging `slot_col[384]` in 1.5 KiB LDS and scanning only active buckets for `nb_tok <= 64`.
constexpr uint32_t kMoePlanNarrowMaxTok = 64u;
constexpr uint32_t kMoePlanNarrowMaxSlots = 384u;
size_t moe_plan_narrow_lds_bytes(uint32_t n_expert, uint32_t nb_tok);

// The largest `n_expert` and `k` the single-workgroup form serves. 256 and 6 are this model's.
constexpr uint32_t kMoePlanMaxExperts = 512;
constexpr uint32_t kMoePlanMaxK = 16;

// TILES ONE CLASS CAN NEED, from `nb_tok` and `k` alone — which is what lets the host size the grid
// without seeing the routing.
//
// An expert routed `c` slots emits `c/64` full tiles and, when `c % 64` is non-zero, one narrow one.
// Summing over the experts: the full tiles are bounded by `taken/64` because they are 64 slots each,
// and the narrow ones by the number of distinct experts. Either class could be the whole dispatch,
// so the bound holds for each separately.
constexpr uint32_t moe_plan_tile_cap(uint32_t nb_tok, uint32_t k, uint32_t n_expert) {
  const uint32_t taken = nb_tok * k;
  const uint32_t distinct = taken < n_expert ? taken : n_expert;
  return distinct + taken / kExpertWmmaTok;
}

// The `max_nt` region `b` must be launched with. Resident tiles split at kExpertWmmaTok = 64
// (buckets 0..2), while pooled hybrid tiles with `hybrid_tile128` also emit bucket 3 up to 128
// tokens (`16 << 3 = 128`).
constexpr uint32_t moe_plan_group_max_nt(uint32_t group) { return 16u << (group & 3u); }

// The widest tile `nb_tok` can produce, and therefore the last bucket that can be non-empty. An
// expert cannot be routed the same token twice, so a tile is at most `min(nb_tok, 64)` wide.
// Launching only these keeps decode at the six launches a layer it makes today.
constexpr uint32_t moe_plan_last_group(uint32_t nb_tok) {
  const uint32_t w = nb_tok < kExpertWmmaTok ? nb_tok : kExpertWmmaTok;
  return w <= 16u ? 0u : w <= 32u ? 1u : 2u;
}

// Tight per-(class, NT bucket) tile capacities: sizes each bucket by the minimum slots per tile
// that bucket requires (`>=1`, `>=17`, `>=33`, `>=65`) and zeros unreachable buckets rather than
// allocating worst-case `tile_cap` uniformly across all 8 groups. Returns total tiles per plane.
constexpr uint32_t moe_plan_bucket_caps(uint32_t nb_tok, uint32_t k, uint32_t n_expert,
                                        bool hybrid_tile128, uint32_t cap[8],
                                        bool res_tile128 = false,
                                        bool unified_stream = false) {
  for (uint32_t g = 0; g < 8u; ++g) cap[g] = 0u;
  if (!nb_tok || !k || !n_expert) return 0u;
  const uint64_t taken64 = (uint64_t)nb_tok * k;
  const uint32_t taken = taken64 > 0xffffffffull ? 0xffffffffu : (uint32_t)taken64;
  const uint32_t distinct = taken < n_expert ? taken : n_expert;

  if (unified_stream) {
    const uint32_t last_uni =
        ((res_tile128 || hybrid_tile128) && nb_tok > kExpertWmmaTok) ? 3u
                                                                     : moe_plan_last_group(nb_tok);
    cap[0] = distinct;
    if (last_uni >= 1u) {
      const uint32_t b1 = taken / 17u;
      cap[1] = distinct < b1 ? distinct : b1;
    }
    if (last_uni >= 2u) {
      const uint32_t b2a = taken / 33u;
      if (res_tile128 && hybrid_tile128) {
        cap[2] = distinct < b2a ? distinct : b2a;
      } else {
        const uint32_t b2b = distinct + taken / kExpertWmmaTok;
        cap[2] = b2a < b2b ? b2a : b2b;
      }
    }
    if (last_uni >= 3u) {
      const uint32_t b3a = taken / 65u;
      const uint32_t b3b = distinct + taken / 128u;
      cap[3] = b3a < b3b ? b3a : b3b;
    }
    uint32_t sum = 0u;
    for (uint32_t g = 0; g < 4u; ++g) sum += cap[g];
    return sum;
  }

  const uint32_t last_res =
      (res_tile128 && nb_tok > kExpertWmmaTok) ? 3u : moe_plan_last_group(nb_tok);
  const uint32_t last_hyb =
      (hybrid_tile128 && nb_tok > kExpertWmmaTok) ? 3u : moe_plan_last_group(nb_tok);

  cap[0] = distinct;
  if (last_res >= 1u) {
    const uint32_t b1 = taken / 17u;
    cap[1] = distinct < b1 ? distinct : b1;
  }
  if (last_res >= 2u) {
    const uint32_t b2a = taken / 33u;
    if (res_tile128) {
      cap[2] = distinct < b2a ? distinct : b2a;
    } else {
      const uint32_t b2b = distinct + taken / kExpertWmmaTok;
      cap[2] = b2a < b2b ? b2a : b2b;
    }
  }
  if (last_res >= 3u) {
    const uint32_t b3a = taken / 65u;
    const uint32_t b3b = distinct + taken / 128u;
    cap[3] = b3a < b3b ? b3a : b3b;
  }

  cap[4] = distinct;
  if (last_hyb >= 1u) {
    const uint32_t b5 = taken / 17u;
    cap[5] = distinct < b5 ? distinct : b5;
  }
  if (last_hyb >= 2u) {
    const uint32_t b6a = taken / 33u;
    if (hybrid_tile128) {
      cap[6] = distinct < b6a ? distinct : b6a;
    } else {
      const uint32_t b6b = distinct + taken / kExpertWmmaTok;
      cap[6] = b6a < b6b ? b6a : b6b;
    }
  }
  if (last_hyb >= 3u) {
    const uint32_t b7a = taken / 65u;
    const uint32_t b7b = distinct + taken / 128u;
    cap[7] = b7a < b7b ? b7a : b7b;
  }

  uint32_t sum = 0u;
  for (uint32_t g = 0; g < 8u; ++g) sum += cap[g];
  return sum;
}

} // namespace aff
