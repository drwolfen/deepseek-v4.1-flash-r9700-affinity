// Minimal stable C ABI over libaff_gpu.a (`DenseGpu`, `StaticPlacement`, `VirtualSpan`,
// keepalive ping, and HIP device/PCI/VRAM/host-pin utilities).
//
// Zero device kernels live here; every hot-path kernel, hipGraph capture/replay, pinned
// StageRing, DenseGpu per-layer forward dispatch, and StaticPlacement::run_batch_device
// stays untouched inside libaff_gpu.a (`src/gpu/*.hip`).

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AffDenseGpu AffDenseGpu;
typedef struct AffPlacement AffPlacement;
typedef struct AffVirtualSpan AffVirtualSpan;

// Matches aff::kMaxGpuDevices / aff::kMaxRanks.
#define AFF_GPU_MAX_DEVICES 8u

// Matches aff::KvDtype.
enum AffKvDtype {
  AFF_KV_DTYPE_F32   = 0,
  AFF_KV_DTYPE_FP8   = 2,
  AFF_KV_DTYPE_MIXED = 3,
  AFF_KV_DTYPE_FP8R  = 4,
};

// Matches aff::DenseGpu::KvPart.
enum AffKvPart {
  AFF_KV_PART_RAW       = 0,
  AFF_KV_PART_COMP      = 1,
  AFF_KV_PART_IDX8      = 2,
  AFF_KV_PART_IDX_SCALE = 3,
  AFF_KV_PART_HIST      = 4,
  AFF_KV_PART_IDX_HIST  = 5,
};

// Matches aff::PlacementEngineConfig::Strategy.
enum AffPlacementStrategy {
  AFF_PLACEMENT_STATIC = 0,
  AFF_PLACEMENT_HEAT   = 1,
  AFF_PLACEMENT_DEMAND = 2,
};

typedef struct AffDenseGpuStats {
  uint64_t tensors;
  uint64_t bytes;
  uint64_t calls;
  size_t   ranks;
  double   upload_seconds;
  uint64_t kv_bytes;
  uint64_t cpu_fallbacks;
} AffDenseGpuStats;

typedef struct AffRouteDev {
  const uint32_t* sel;
  const float*    wt;
  void*           ready;
} AffRouteDev;

typedef struct AffPlacementBatchPtrs {
  const float* d_x;
  float*       d_block;
  void*        stream;
  AffRouteDev  route;
  void*        block_wait_ev;
  bool         has_route;
} AffPlacementBatchPtrs;

typedef struct AffVramLoanRange {
  void*  ptr;
  size_t bytes;
} AffVramLoanRange;

typedef struct AffHeatParams {
  float    decay;
  float    hysteresis;
  float    min_gain;
  uint32_t warmup_ticks;
  uint32_t max_block_credit;
  uint32_t cooldown_steps;
} AffHeatParams;

typedef struct AffPlacementEngineConfig {
  uint8_t       strategy;
  AffHeatParams heat;
  uint32_t      moves_per_tick;
  uint32_t      max_lead_blocks;
} AffPlacementEngineConfig;

typedef struct AffPlacementStats {
  uint64_t resident_experts;
  uint64_t total_experts;
  double   vram_used_gib;
  double   load_seconds;
} AffPlacementStats;

typedef struct AffPlacementEngineStats {
  uint64_t ticks;
  uint64_t promotions;
  uint64_t demotions;
  uint64_t h2d_bytes;
  uint64_t d2h_bytes;
  uint64_t refused;
  uint64_t starved_slab;
  uint64_t starved_pool;
  uint64_t no_slot;
  uint64_t dry;
  uint64_t rounds_total;
  uint64_t no_supply;
  uint64_t distinct_promoted;
  uint64_t readmits;
  uint64_t ssd_staged;
  uint64_t bonus_d2d_promotes;
  uint64_t bonus_d2d_demotes;
  uint64_t bonus_d2d_bytes;
  uint64_t preload_hints;
  uint64_t preload_issued;
  uint64_t loan_promotes;
  uint64_t loan_evicts;
  uint64_t loan_reclaims;
  uint64_t loan_bytes;
  uint64_t prefill_stage_hits;
  uint64_t prefill_stage_bytes;
} AffPlacementEngineStats;

// Matches aff_core::VramElasticDeviceStatus (#[repr(C)]).
typedef struct AffVramElasticDeviceStatus {
  int32_t  device;
  uint64_t mapped_mib;
  uint64_t full_mib;
  uint64_t free_mib;
  uint64_t slots;
  uint64_t slots_full;
} AffVramElasticDeviceStatus;

typedef struct AffVramElasticStatus {
  bool                       enabled;
  int64_t                    reserve_mib;
  int32_t                    device;
  uint64_t                   expert_slots;
  uint64_t                   expert_slots_full;
  uint64_t                   expert_cache_mib;
  uint64_t                   expert_cache_full_mib;
  uint64_t                   vram_free_mib;
  uint64_t                   vram_free_on_device_mib;
  uint32_t                   per_device_count;
  AffVramElasticDeviceStatus per_device[AFF_GPU_MAX_DEVICES];
  char                       note[256];
} AffVramElasticStatus;

typedef struct AffGpuDeviceInfo {
  int32_t  index;
  int32_t  cus;
  int32_t  lds_per_block;
  uint64_t vram_total;
  uint64_t vram_free;
  char     name[128];
  char     bus_id[32];
  char     arch[64];
} AffGpuDeviceInfo;

typedef struct AffVramSample {
  double used_gib;
  double total_gib;
} AffVramSample;

typedef struct AffDigestItem {
  char     name[96];
  uint64_t hash;
} AffDigestItem;

typedef struct AffReaderView {
  const void*  ctx;
  int32_t      fd;
  uint32_t     n_layer;
  const void*  layers;   // const aff::AffLayerDesc[n_layer]
  const float* profile;  // optional popularity profile [n_layer * n_expert]
  uint64_t (*expert_offset)(const void* ctx, uint32_t layer, uint32_t expert);
  void (*advise_expert)(const void* ctx, uint32_t layer, uint32_t expert, bool want);
} AffReaderView;

typedef struct AffHostPoolView {
  void*           ctx;
  uint8_t*        base;
  uint64_t        bytes;
  uint64_t        stride;
  uint64_t        out_stride;
  uint64_t        slots;
  uint64_t        stage0;
  uint64_t        n_stage;
  uint32_t        n_layer;
  uint32_t        n_expert;
  const int64_t*  slots_ro;
  bool (*fetch)(const void* ctx, uint32_t layer, uint32_t expert, uint8_t* dst, size_t dst_cap);
  void (*bind)(void* ctx, uint32_t layer, uint32_t expert, int64_t slot);
  const uint64_t* layer_out_stride_ro;
  const uint64_t* byte_off_ro;
} AffHostPoolView;

// ---- DenseGpu C ABI ---------------------------------------------------------------------------

AffDenseGpu* aff_gpu_dense_new(void);
void aff_gpu_dense_free(AffDenseGpu* g);

bool aff_gpu_dense_init(AffDenseGpu* g, uint64_t max_rows, uint64_t max_cols, size_t want_ranks,
                        char* err, size_t err_cap);
bool aff_gpu_dense_hc_init(AffDenseGpu* g, uint32_t n_embd, uint32_t n_hc,
                           char* err, size_t err_cap);
bool aff_gpu_dense_set_n_slots(AffDenseGpu* g, uint32_t n);
uint32_t aff_gpu_dense_n_slots(const AffDenseGpu* g);
bool aff_gpu_dense_attn_init(AffDenseGpu* g, uint32_t n_layer, uint32_t n_head, uint32_t width,
                             uint32_t n_rot, uint32_t sliding, const uint32_t* comp_rows,
                             uint8_t kv_dtype, uint64_t max_pos, uint64_t init_pos,
                             char* err, size_t err_cap);
void aff_gpu_dense_kv_autogrow_start(AffDenseGpu* g, uint64_t margin);
void aff_gpu_dense_kv_autogrow_stop(AffDenseGpu* g);
bool aff_gpu_dense_batch_init(AffDenseGpu* g, uint32_t max_tokens, uint32_t n_embd, uint32_t n_hc,
                              uint32_t n_head, uint32_t width, uint32_t max_mid, uint32_t vocab,
                              uint32_t index_topk, char* err, size_t err_cap);
bool aff_gpu_dense_draft_init(AffDenseGpu* g, uint32_t n_embd, uint32_t tap_in, uint32_t vocab,
                              uint32_t markov_rank, char* err, size_t err_cap);
bool aff_gpu_dense_reserve_runtime(AffDenseGpu* g, uint32_t n_layer, const uint32_t* ratios,
                                   uint32_t width, uint32_t idx_dim, uint32_t idx_heads,
                                   const uint8_t* key_layers, uint32_t cand_block,
                                   uint32_t cand_topk_blocks, char* err, size_t err_cap);
bool aff_gpu_dense_engram_reserve(AffDenseGpu* g, uint32_t tile, uint32_t in_dim, uint32_t out_dim);
void* aff_gpu_dense_engram_stage_claim(AffDenseGpu* g, size_t bytes, size_t layer_slot);
void aff_gpu_dense_set_prefill_reclaim_cb(AffDenseGpu* g, void (*pre_cb)(void*),
                                          void (*post_cb)(void*), void* ctx);
void aff_gpu_dense_set_prefill_reclaim_range_cb(
    AffDenseGpu* g,
    void (*cb)(void* ctx, size_t n_ranks, const AffVramLoanRange* const* used_per_rank,
               const size_t* counts),
    void* ctx);

// Copies `Model::DenseOps` / `Model::BatchOps` into caller-supplied struct storage when
// `sizeof_ops` matches `sizeof(aff::Model::DenseOps)` / `sizeof(aff::Model::BatchOps)`.
bool aff_gpu_dense_get_dense_ops(AffDenseGpu* g, void* out_dense_ops, size_t sizeof_dense_ops);
bool aff_gpu_dense_get_batch_ops(AffDenseGpu* g, void* out_batch_ops, size_t sizeof_batch_ops);

bool aff_gpu_dense_get_route_dev(const AffDenseGpu* g, size_t rank, AffRouteDev* out);
void aff_gpu_dense_moe_ext_arenas(const AffDenseGpu* g, size_t rank,
                                  void** bydn_ptr, size_t* bydn_bytes,
                                  void** ba8_ptr, size_t* ba8_bytes,
                                  void** ba8_narrow_ptr, size_t* ba8_narrow_bytes);
void aff_gpu_dense_moe_pref_arena(const AffDenseGpu* g, size_t rank,
                                  void** ptr, size_t* bytes);
size_t aff_gpu_dense_vram_loan_ranges(const AffDenseGpu* g, size_t rank,
                                      AffVramLoanRange* out, size_t cap);

bool aff_gpu_dense_set_slot(AffDenseGpu* g, uint32_t slot);
uint32_t aff_gpu_dense_slot(const AffDenseGpu* g);
bool aff_gpu_dense_kv_commit_positions(AffDenseGpu* g, uint64_t positions,
                                       char* err, size_t err_cap);
void aff_gpu_dense_kv_note_position(AffDenseGpu* g, uint64_t pos);
uint64_t aff_gpu_dense_kv_backed_positions(const AffDenseGpu* g);
void aff_gpu_dense_sync_devices(AffDenseGpu* g);
void aff_gpu_dense_tp_reset_seq(AffDenseGpu* g);

bool aff_gpu_dense_kv_part_geometry(const AffDenseGpu* g, uint8_t part, uint32_t layer,
                                    uint64_t* row_bytes, uint64_t* rows);
bool aff_gpu_dense_kv_part_save(const AffDenseGpu* g, uint8_t part, uint32_t layer, uint32_t rank,
                                uint64_t row0, uint64_t nrows, void* dst);
bool aff_gpu_dense_kv_part_load(AffDenseGpu* g, uint8_t part, uint32_t layer, uint32_t rank,
                                uint64_t row0, uint64_t nrows, const void* src);
bool aff_gpu_dense_kv_part_save_async(const AffDenseGpu* g, uint8_t part, uint32_t layer,
                                      uint32_t rank, uint64_t row0, uint64_t nrows, void* dst);
bool aff_gpu_dense_kv_part_load_async(AffDenseGpu* g, uint8_t part, uint32_t layer, uint32_t rank,
                                      uint64_t row0, uint64_t nrows, const void* src);
bool aff_gpu_dense_kv_part_hash(const AffDenseGpu* g, uint8_t part, uint32_t layer, uint64_t row0,
                                uint64_t nrows, size_t rank, uint64_t* h);
bool aff_gpu_dense_kv_sync_rank(const AffDenseGpu* g, uint32_t rank);
bool aff_gpu_dense_kv_sync_all(const AffDenseGpu* g);

uint64_t aff_gpu_dense_digest_weights(const AffDenseGpu* g, AffDigestItem* out, size_t cap,
                                      size_t* out_count);
uint32_t aff_gpu_dense_kv_layers_debug(const AffDenseGpu* g);
uint64_t aff_gpu_dense_tap_hash_debug(AffDenseGpu* g);
uint64_t aff_gpu_dense_kv_hash_debug(AffDenseGpu* g, uint32_t layer);

bool aff_gpu_dense_stats(const AffDenseGpu* g, AffDenseGpuStats* out);
uint32_t aff_gpu_dense_batch_cap(const AffDenseGpu* g);
uint32_t aff_gpu_dense_batch_nb(const AffDenseGpu* g);
size_t aff_gpu_dense_ranks(const AffDenseGpu* g);
int32_t aff_gpu_dense_device(const AffDenseGpu* g, size_t rank);
void* aff_gpu_dense_stream(const AffDenseGpu* g, size_t rank);
float* aff_gpu_dense_batch_norm_dev(const AffDenseGpu* g, size_t rank);
float* aff_gpu_dense_batch_block_dev(const AffDenseGpu* g, size_t rank);
void* aff_gpu_dense_batch_shexp_event(const AffDenseGpu* g, size_t rank);
void aff_gpu_dense_clear_batch_shexp_event(AffDenseGpu* g, size_t rank);
AffPlacementBatchPtrs aff_gpu_placement_batch_ptrs(const AffDenseGpu* g, size_t rank);

// ---- StaticPlacement C ABI --------------------------------------------------------------------

AffPlacement* aff_gpu_placement_new(void);
void aff_gpu_placement_free(AffPlacement* p);

bool aff_gpu_placement_init(AffPlacement* p, const void* aff_reader, const void* codebook,
                            double vram_budget_gib_per_gpu, uint32_t n_layer, uint32_t n_expert,
                            uint32_t batch_tok, uint32_t k, char* err, size_t err_cap);
bool aff_gpu_placement_init_with_views(
    AffPlacement* p, const AffReaderView* aff_view, uint32_t cb_variants, uint32_t cb_k,
    uint32_t cb_pair, const float* cb_values, size_t cb_values_len, double vram_budget_gib_per_gpu,
    uint32_t n_layer, uint32_t n_expert, uint32_t batch_tok, uint32_t k, char* err,
    size_t err_cap);
void aff_gpu_placement_set_rank_plan(AffPlacement* p, const int32_t* devs, size_t n);
void aff_gpu_placement_set_route_trace_tag(AffPlacement* p, char tag);
void aff_gpu_placement_reserve_shadow_slots(AffPlacement* p, uint32_t n);
void aff_gpu_placement_set_driver_headroom_mib(AffPlacement* p, double m);
void aff_gpu_placement_set_vram_elastic(AffPlacement* p, bool on, size_t seg_mib);
void aff_gpu_placement_set_ext_batch_arenas(AffPlacement* p, size_t dv,
                                            void* bydn, size_t bydn_bytes,
                                            void* ba8, size_t ba8_bytes);
void aff_gpu_placement_set_ext_ba8_narrow(AffPlacement* p, size_t dv,
                                          void* ba8_narrow, size_t bytes);
bool aff_gpu_placement_set_host_pool(AffPlacement* p, const void* host_pool);
bool aff_gpu_placement_set_host_pool_view(AffPlacement* p, const AffHostPoolView* pool_view);
bool aff_gpu_placement_engine_init(AffPlacement* p, void* host_pool_mut,
                                   const AffPlacementEngineConfig* cfg,
                                   char* err, size_t err_cap);
bool aff_gpu_placement_engine_init_view(AffPlacement* p, const AffHostPoolView* pool_view,
                                        const AffPlacementEngineConfig* cfg, char* err,
                                        size_t err_cap);
uint32_t aff_gpu_placement_run_batch_from_dense(AffPlacement* p, AffDenseGpu* g, uint32_t layer,
                                                const uint32_t* sel, const float* w,
                                                uint32_t nb_tok, uint32_t k, uint32_t hidden,
                                                uint32_t inter, float limit, uint8_t* handled);
void aff_gpu_env_cache_freeze(bool on);
void aff_gpu_placement_seed_heat(AffPlacement* p, const float* heat, size_t n);
void aff_gpu_placement_set_compute_streams(AffPlacement* p, void* const* streams, size_t n);
bool aff_gpu_placement_set_vram_loan_ranges(AffPlacement* p, size_t dv,
                                            const AffVramLoanRange* ranges, size_t n);

uint32_t aff_gpu_placement_run_batch_device(
    AffPlacement* p, uint32_t layer, const uint32_t* sel, const float* w, uint32_t nb_tok,
    uint32_t k, const float* const* d_x, float* const* d_block, uint32_t nb_stride,
    uint32_t hidden, uint32_t inter, float limit, void* const* streams, uint8_t* handled,
    const AffRouteDev* route, void* const* block_wait_ev, uint8_t* block_wait_done);

bool aff_gpu_placement_enabled(const AffPlacement* p);
bool aff_gpu_placement_resident(const AffPlacement* p, uint32_t layer, uint32_t expert);
bool aff_gpu_placement_device_dispatch(const AffPlacement* p, uint32_t layer);
void aff_gpu_placement_preload_experts(AffPlacement* p, uint32_t layer, const uint32_t* experts,
                                       uint32_t n, void* const* streams);
void aff_gpu_placement_pool_tf(void* placement_ctx, uint32_t layer,
                               const uint8_t* src, uint8_t* dst);
uint64_t aff_gpu_placement_pool_out_stride(const AffPlacement* p);
uint64_t aff_gpu_placement_pool_out_stride_layer(const AffPlacement* p, uint32_t layer);
void aff_gpu_placement_reclaim_vram_loan(AffPlacement* p);
void aff_gpu_placement_reclaim_vram_loan_used(AffPlacement* p, size_t n_ranks,
                                              const AffVramLoanRange* const* used_per_rank,
                                              const size_t* counts);
void aff_gpu_placement_mark_vram_loan_eligible(AffPlacement* p, bool on);

bool aff_gpu_placement_stats(const AffPlacement* p, AffPlacementStats* out);
uint64_t aff_gpu_placement_bonus_shards(const AffPlacement* p);
bool aff_gpu_placement_engine_stats(const AffPlacement* p, AffPlacementEngineStats* out);
bool aff_gpu_placement_engine_running(const AffPlacement* p);
void aff_gpu_placement_engine_report(const AffPlacement* p);

// Copies current heat/tier/per-layer arrays into caller buffers. On entry `*len` is buffer
// capacity; on return `*len` is the actual count (even if truncated or output ptr is NULL).
void aff_gpu_placement_snapshot_plane(const AffPlacement* p,
                                      float* heat_out, size_t* heat_len,
                                      uint8_t* tier_out, size_t* tier_len,
                                      uint32_t* per_layer_out, size_t* per_layer_len);
bool aff_gpu_placement_save_heat_profile(const AffPlacement* p, const char* path,
                                         char* err, size_t err_cap);
uint64_t aff_gpu_placement_digest_invariants(const AffPlacement* p, AffDigestItem* out,
                                             size_t cap, size_t* out_count);

bool aff_gpu_placement_vram_elastic_enabled(const AffPlacement* p);
bool aff_gpu_placement_vram_elastic_resize(AffPlacement* p, int64_t reserve_mib, int32_t device,
                                           AffVramElasticStatus* out, char* err, size_t err_cap);
bool aff_gpu_placement_vram_elastic_status(const AffPlacement* p, AffVramElasticStatus* out);

bool aff_gpu_placement_imatrix_init(AffPlacement* p, uint32_t hidden, uint32_t inter_full,
                                    const char* in_path, char* err, size_t err_cap);
void aff_gpu_placement_imatrix_flush_chunk(AffPlacement* p);
bool aff_gpu_placement_imatrix_save_gguf(const AffPlacement* p, const char* path,
                                         const char* dataset, uint32_t chunk_count,
                                         uint32_t chunk_size, char* err, size_t err_cap);
uint32_t aff_gpu_placement_imatrix_loaded_chunks(const AffPlacement* p);

void aff_gpu_placement_publish_base_card(AffPlacement* p, size_t dv, size_t idx);
uint64_t aff_gpu_placement_plc_at(const AffPlacement* p, size_t dv, uint32_t layer, uint32_t e);
uint32_t aff_gpu_placement_n_layer(const AffPlacement* p);
uint32_t aff_gpu_placement_n_expert(const AffPlacement* p);
size_t aff_gpu_placement_devices(const AffPlacement* p, int32_t* out, size_t cap);

// ---- VirtualSpan (VMM commit/decommit) C ABI --------------------------------------------------

AffVirtualSpan* aff_gpu_vspan_new(void);
void aff_gpu_vspan_free(AffVirtualSpan* s);
bool aff_gpu_vspan_granularity(int32_t dev, size_t* out, char* err, size_t err_cap);
bool aff_gpu_vspan_reserve(AffVirtualSpan* s, int32_t dev, size_t bytes,
                           char* err, size_t err_cap);
bool aff_gpu_vspan_commit_to(AffVirtualSpan* s, size_t bytes, void* zero_stream,
                             char* err, size_t err_cap);
bool aff_gpu_vspan_commit_segments(AffVirtualSpan* s, size_t target_bytes, size_t seg_bytes,
                                   void* zero_stream, char* err, size_t err_cap);
bool aff_gpu_vspan_decommit_to(AffVirtualSpan* s, size_t bytes, char* err, size_t err_cap);
void* aff_gpu_vspan_ptr(const AffVirtualSpan* s);
size_t aff_gpu_vspan_reserved(const AffVirtualSpan* s);
size_t aff_gpu_vspan_committed(const AffVirtualSpan* s);
size_t aff_gpu_vspan_granularity_bytes(const AffVirtualSpan* s);
size_t aff_gpu_vspan_segment_count(const AffVirtualSpan* s);
void aff_gpu_vspan_release(AffVirtualSpan* s);

// ---- Keepalive & HIP Device / PCI / VRAM / Host-Pin Utilities ---------------------------------

bool aff_gpu_keepalive_ping(int32_t dev);
void aff_gpu_keepalive_notify_active(int32_t dev);

size_t aff_gpu_gfx12_devices(int32_t* out, size_t cap);
bool aff_gpu_device_info(int32_t dev, AffGpuDeviceInfo* out, char* err, size_t err_cap);
bool aff_gpu_free_vram_checked(int32_t dev, uint64_t* free_bytes, uint64_t* total_bytes);
bool aff_gpu_pci_bus_id(int32_t dev, char* buf, size_t cap);
size_t aff_gpu_vram_sample(AffVramSample* out, size_t cap);
bool aff_gpu_pin_host(void* ptr, size_t bytes);
void aff_gpu_unpin_host(void* ptr);

// ---- Wave 5 Engine / CLI Bridge Shims (host-only, zero device kernels) ------------------------

typedef struct AffCppReader AffCppReader;
typedef struct AffCppCodebook AffCppCodebook;
typedef struct AffCppHostPool AffCppHostPool;

typedef struct AffHostPoolStats {
  uint64_t pooled;
  uint64_t ssd;
  uint64_t bytes;
  uint64_t ssd_reads;
  uint64_t thp_bytes;
  double   load_seconds;
  double   load_gbps;
} AffHostPoolStats;

void aff_gpu_ops_layout_sizes(size_t* dense_ops_sz, size_t* batch_ops_sz,
                              size_t* compress_args_sz, size_t* index_args_sz,
                              size_t* pos_draw_sz);

uint64_t aff_gpu_xrank_compared(void);

bool aff_gpu_dense_embed_init(AffDenseGpu* g, uint64_t vocab, uint64_t n_embd,
                              const void* src, char* err, size_t err_cap);
const uint16_t* aff_gpu_dense_embed_uva_ptr(const AffDenseGpu* g);

// C++ AffReader / Codebook / HostExpertPool handles required by StaticPlacement inside libaff_gpu.a.
AffCppReader* aff_gpu_reader_open(const char* path, char* err, size_t err_cap);
void aff_gpu_reader_free(AffCppReader* r);
bool aff_gpu_reader_set_profile_override(AffCppReader* r, const float* prof, uint64_t count,
                                         char* err, size_t err_cap);
uint64_t aff_gpu_reader_release_cache(const AffCppReader* r);
const void* aff_gpu_reader_as_cpp(const AffCppReader* r);

AffCppCodebook* aff_gpu_codebook_new(uint32_t variants, uint32_t k, uint32_t pair,
                                     const float* values, size_t n);
void aff_gpu_codebook_free(AffCppCodebook* cb);
const void* aff_gpu_codebook_as_cpp(const AffCppCodebook* cb);

AffCppHostPool* aff_gpu_host_pool_new(void);
void aff_gpu_host_pool_free(AffCppHostPool* p);
bool aff_gpu_host_pool_init(
    AffCppHostPool* p, const AffCppReader* reader, uint64_t budget_bytes,
    bool (*wanted)(void*, uint32_t, uint32_t), void* wanted_ctx,
    uint32_t n_layer, uint32_t n_expert,
    void (*tf)(void*, uint32_t, const uint8_t*, uint8_t*), void* tf_ctx,
    uint64_t out_stride, uint64_t n_stage, uint64_t reserve_bytes,
    char* err, size_t err_cap);
bool aff_gpu_host_pool_enabled(const AffCppHostPool* p);
bool aff_gpu_host_pool_stats(const AffCppHostPool* p, AffHostPoolStats* out);
const void* aff_gpu_host_pool_as_cpp(const AffCppHostPool* p);
void* aff_gpu_host_pool_as_cpp_mut(AffCppHostPool* p);

// C++ libaff_gpu.a instrumentation, route trace, and UI log sink bridge.
bool aff_gpu_block_timed(void);
uint64_t aff_gpu_drain_ns_now(void);
uint64_t aff_gpu_drain_count(void);
uint64_t aff_gpu_drain_max_ns(void);
uint64_t aff_gpu_drain_slow(void);
uint64_t aff_gpu_drain_max_at(void);
void aff_gpu_drain_reset_peaks(void);
size_t aff_gpu_block_site_count(void);
const char* aff_gpu_block_site_read(size_t idx, uint64_t* count_out, uint64_t* ns_out,
                                    uint64_t* max_ns_out, bool reset_max);

bool aff_gpu_route_trace_open(const char* path, uint32_t n_layer, uint32_t n_expert, uint32_t k);
void aff_gpu_route_trace_resident(uint32_t layer, const uint32_t* experts, uint32_t n);

typedef struct AffVitBlockWeights {
  const uint16_t* norm1_w;
  const uint16_t* wqkv_w;
  const uint16_t* wqkv_b;
  const uint16_t* wo_w;
  const uint16_t* wo_b;
  const uint16_t* norm2_w;
  const uint16_t* mlp_w1_w;
  const uint16_t* mlp_w2_w;
} AffVitBlockWeights;

typedef struct AffVitWeights {
  const uint16_t*     patch_w;
  const uint16_t*     patch_b;
  AffVitBlockWeights  blocks[32];
  const uint16_t*     post_norm_w;
  const uint16_t*     align_w1_w;
  const uint16_t*     align_w1_b;
  const uint16_t*     align_w2_w;
  const uint16_t*     align_w2_b;
  const uint16_t*     image_start;
  const uint16_t*     image_end;
  const uint16_t*     image_nl;
} AffVitWeights;

bool aff_gpu_vit_warmup(AffDenseGpu* dense, char* err, size_t err_cap);
bool aff_gpu_vit_forward_bf16(AffDenseGpu* dense, const AffVitWeights* weights,
                              const float* pixels_f32, uint32_t width, uint32_t height,
                              float* out_f32, uint32_t* out_ntok,
                              char* err, size_t err_cap);

typedef void (*AffUiSinkFn)(uint8_t level, const char* data, size_t len);
typedef void (*AffUiTeardownFn)(void);
void aff_gpu_ui_set_bridge(AffUiSinkFn sink, AffUiTeardownFn teardown);

#ifdef __cplusplus
}  // extern "C"
#endif
