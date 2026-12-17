// Host-only C ABI shim over libaff_gpu.a. Contains zero __global__/__device__ kernels.

#include "gpu/aff_gpu_capi.h"

#include "engine/host_pool.h"
#include "engine/instrument.h"
#include "engine/model.h"
#include "engine/route_trace.h"
#include "format/aff_reader.h"
#include "gpu/dense_gpu.h"
#include "gpu/digest.h"
#include "gpu/hip_common.h"
#include "gpu/keepalive.h"
#include "gpu/static_placement.h"
#include "gpu/vit_gpu.h"
#include "gpu/vmem.h"
#include "quant/blockquant.h"
#include "ui/log.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

struct AffDenseGpu {
  aff::DenseGpu inner;
  void (*range_cb)(void* ctx, size_t n_ranks, const AffVramLoanRange* const* used_per_rank,
                   const size_t* counts) = nullptr;
  void* range_ctx = nullptr;
};

struct AffPlacement {
  aff::StaticPlacement inner;
};

struct AffVirtualSpan {
  aff::VirtualSpan inner;
};

namespace {

void copy_str(const std::string& src, char* dst, size_t cap) {
  if (!dst || cap == 0u) return;
  const size_t n = std::min(src.size(), cap - 1u);
  if (n > 0u) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

void copy_cstr(const char* src, char* dst, size_t cap) {
  if (!dst || cap == 0u) return;
  if (!src) {
    dst[0] = '\0';
    return;
  }
  const size_t n = std::min(std::strlen(src), cap - 1u);
  if (n > 0u) std::memcpy(dst, src, n);
  dst[n] = '\0';
}

void fill_elastic_status(const aff::VramElasticStatus& src, AffVramElasticStatus* out) {
  if (!out) return;
  std::memset(out, 0, sizeof(*out));
  out->enabled = src.enabled;
  out->reserve_mib = src.reserve_mib;
  out->device = src.device;
  out->expert_slots = src.expert_slots;
  out->expert_slots_full = src.expert_slots_full;
  out->expert_cache_mib = src.expert_cache_mib;
  out->expert_cache_full_mib = src.expert_cache_full_mib;
  out->vram_free_mib = src.vram_free_mib;
  out->vram_free_on_device_mib = src.vram_free_on_device_mib;
  const size_t n = std::min<size_t>(src.per_device.size(), AFF_GPU_MAX_DEVICES);
  out->per_device_count = static_cast<uint32_t>(n);
  for (size_t i = 0; i < n; ++i) {
    out->per_device[i].device = src.per_device[i].device;
    out->per_device[i].mapped_mib = src.per_device[i].mapped_mib;
    out->per_device[i].full_mib = src.per_device[i].full_mib;
    out->per_device[i].free_mib = src.per_device[i].free_mib;
    out->per_device[i].slots = src.per_device[i].slots;
    out->per_device[i].slots_full = src.per_device[i].slots_full;
  }
  copy_str(src.note, out->note, sizeof(out->note));
}

void fill_digest_items(const std::vector<std::pair<std::string, uint64_t>>& src,
                       AffDigestItem* out, size_t cap, size_t* out_count) {
  if (out_count) *out_count = src.size();
  if (!out || cap == 0u) return;
  const size_t n = std::min(src.size(), cap);
  for (size_t i = 0; i < n; ++i) {
    copy_str(src[i].first, out[i].name, sizeof(out[i].name));
    out[i].hash = src[i].second;
  }
}

aff::KvDtype decode_kv_dtype(uint8_t dt) {
  switch (dt) {
    case AFF_KV_DTYPE_F32:   return aff::KvDtype::F32;
    case AFF_KV_DTYPE_FP8:   return aff::KvDtype::FP8;
    case AFF_KV_DTYPE_MIXED: return aff::KvDtype::MIXED;
    case AFF_KV_DTYPE_FP8R:  return aff::KvDtype::FP8R;
    default:                 return aff::KvDtype::FP8R;
  }
}

aff::DenseGpu::KvPart decode_kv_part(uint8_t part) {
  switch (part) {
    case AFF_KV_PART_RAW:       return aff::DenseGpu::KvPart::Raw;
    case AFF_KV_PART_COMP:      return aff::DenseGpu::KvPart::Comp;
    case AFF_KV_PART_IDX8:      return aff::DenseGpu::KvPart::Idx8;
    case AFF_KV_PART_IDX_SCALE: return aff::DenseGpu::KvPart::IdxScale;
    case AFF_KV_PART_HIST:      return aff::DenseGpu::KvPart::Hist;
    case AFF_KV_PART_IDX_HIST:  return aff::DenseGpu::KvPart::IdxHist;
    default:                    return aff::DenseGpu::KvPart::Raw;
  }
}

}  // namespace

extern "C" {

// ---- DenseGpu C ABI ---------------------------------------------------------------------------

AffDenseGpu* aff_gpu_dense_new(void) { return new AffDenseGpu(); }

void aff_gpu_dense_free(AffDenseGpu* g) { delete g; }

bool aff_gpu_dense_init(AffDenseGpu* g, uint64_t max_rows, uint64_t max_cols, size_t want_ranks,
                        char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.init(max_rows, max_cols, &e, want_ranks);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_dense_hc_init(AffDenseGpu* g, uint32_t n_embd, uint32_t n_hc,
                           char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.hc_init(n_embd, n_hc, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_dense_set_n_slots(AffDenseGpu* g, uint32_t n) {
  return g ? g->inner.set_n_slots(n) : false;
}

uint32_t aff_gpu_dense_n_slots(const AffDenseGpu* g) {
  return g ? g->inner.n_slots() : 0u;
}

bool aff_gpu_dense_attn_init(AffDenseGpu* g, uint32_t n_layer, uint32_t n_head, uint32_t width,
                             uint32_t n_rot, uint32_t sliding, const uint32_t* comp_rows,
                             uint8_t kv_dtype, uint64_t max_pos, uint64_t init_pos,
                             char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.attn_init(n_layer, n_head, width, n_rot, sliding, comp_rows,
                                     decode_kv_dtype(kv_dtype), max_pos, init_pos, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

void aff_gpu_dense_kv_autogrow_start(AffDenseGpu* g, uint64_t margin) {
  if (g) g->inner.kv_autogrow_start(margin);
}

void aff_gpu_dense_kv_autogrow_stop(AffDenseGpu* g) {
  if (g) g->inner.kv_autogrow_stop();
}

bool aff_gpu_dense_batch_init(AffDenseGpu* g, uint32_t max_tokens, uint32_t n_embd, uint32_t n_hc,
                              uint32_t n_head, uint32_t width, uint32_t max_mid, uint32_t vocab,
                              uint32_t index_topk, char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.batch_init(max_tokens, n_embd, n_hc, n_head, width, max_mid, vocab,
                                      index_topk, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_dense_draft_init(AffDenseGpu* g, uint32_t n_embd, uint32_t tap_in, uint32_t vocab,
                              uint32_t markov_rank, char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.draft_init(n_embd, tap_in, vocab, markov_rank, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_dense_reserve_runtime(AffDenseGpu* g, uint32_t n_layer, const uint32_t* ratios,
                                   uint32_t width, uint32_t idx_dim, uint32_t idx_heads,
                                   const uint8_t* key_layers, uint32_t cand_block,
                                   uint32_t cand_topk_blocks, char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.reserve_runtime(n_layer, ratios, width, idx_dim, idx_heads, &e,
                                           key_layers, cand_block, cand_topk_blocks);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_dense_engram_reserve(AffDenseGpu* g, uint32_t tile, uint32_t in_dim,
                                  uint32_t out_dim) {
  return g ? g->inner.engram_reserve(tile, in_dim, out_dim) : false;
}

void* aff_gpu_dense_engram_stage_claim(AffDenseGpu* g, size_t bytes, size_t layer_slot) {
  return g ? g->inner.engram_stage_claim(bytes, layer_slot) : nullptr;
}

namespace {
void dense_reclaim_range_trampoline(void* ctx, size_t n_ranks,
                                    const aff::DenseGpu::VramLoanRange* const* used_per_rank,
                                    const size_t* counts) {
  auto* g = static_cast<AffDenseGpu*>(ctx);
  if (!g || !g->range_cb || !used_per_rank || !counts || n_ranks == 0u) return;
  constexpr size_t kStackRanks = AFF_GPU_MAX_DEVICES;
  constexpr size_t kStackItems = 16u;
  if (n_ranks <= kStackRanks) {
    AffVramLoanRange buf[kStackRanks][kStackItems];
    const AffVramLoanRange* ptrs[kStackRanks] = {};
    bool stack_ok = true;
    for (size_t r = 0; r < n_ranks; ++r) {
      if (counts[r] > kStackItems) {
        stack_ok = false;
        break;
      }
      for (size_t i = 0; i < counts[r]; ++i) {
        buf[r][i].ptr = used_per_rank[r][i].ptr;
        buf[r][i].bytes = used_per_rank[r][i].bytes;
      }
      ptrs[r] = buf[r];
    }
    if (stack_ok) {
      g->range_cb(g->range_ctx, n_ranks, ptrs, counts);
      return;
    }
  }
  std::vector<std::vector<AffVramLoanRange>> vecs(n_ranks);
  std::vector<const AffVramLoanRange*> ptrs(n_ranks, nullptr);
  for (size_t r = 0; r < n_ranks; ++r) {
    vecs[r].resize(counts[r]);
    for (size_t i = 0; i < counts[r]; ++i) {
      vecs[r][i].ptr = used_per_rank[r][i].ptr;
      vecs[r][i].bytes = used_per_rank[r][i].bytes;
    }
    ptrs[r] = vecs[r].data();
  }
  g->range_cb(g->range_ctx, n_ranks, ptrs.data(), counts);
}
}  // namespace

void aff_gpu_dense_set_prefill_reclaim_cb(AffDenseGpu* g, void (*pre_cb)(void*),
                                          void (*post_cb)(void*), void* ctx) {
  if (g) g->inner.set_prefill_reclaim_cb(pre_cb, post_cb, ctx);
}

void aff_gpu_dense_set_prefill_reclaim_range_cb(
    AffDenseGpu* g,
    void (*cb)(void* ctx, size_t n_ranks, const AffVramLoanRange* const* used_per_rank,
               const size_t* counts),
    void* ctx) {
  if (!g) return;
  g->range_cb = cb;
  g->range_ctx = ctx;
  g->inner.set_prefill_reclaim_range_cb(cb ? dense_reclaim_range_trampoline : nullptr, g);
}

bool aff_gpu_dense_get_dense_ops(AffDenseGpu* g, void* out_dense_ops, size_t sizeof_dense_ops) {
  if (!g || !out_dense_ops || sizeof_dense_ops != sizeof(aff::Model::DenseOps)) return false;
  const aff::Model::DenseOps ops = g->inner.ops();
  std::memcpy(out_dense_ops, &ops, sizeof(ops));
  return true;
}

bool aff_gpu_dense_get_batch_ops(AffDenseGpu* g, void* out_batch_ops, size_t sizeof_batch_ops) {
  if (!g || !out_batch_ops || sizeof_batch_ops != sizeof(aff::Model::BatchOps)) return false;
  const aff::Model::BatchOps ops = g->inner.batch_ops();
  std::memcpy(out_batch_ops, &ops, sizeof(ops));
  return true;
}

bool aff_gpu_dense_get_route_dev(const AffDenseGpu* g, size_t rank, AffRouteDev* out) {
  if (!g || !out) return false;
  const aff::DenseGpu::RouteDev r = g->inner.route_dev(rank);
  out->sel = r.sel;
  out->wt = r.wt;
  out->ready = r.ready;
  return r.sel != nullptr && r.wt != nullptr;
}

void aff_gpu_dense_moe_ext_arenas(const AffDenseGpu* g, size_t rank,
                                  void** bydn_ptr, size_t* bydn_bytes,
                                  void** ba8_ptr, size_t* ba8_bytes,
                                  void** ba8_narrow_ptr, size_t* ba8_narrow_bytes) {
  if (!g) return;
  g->inner.moe_ext_arenas(rank, bydn_ptr, bydn_bytes, ba8_ptr, ba8_bytes,
                          ba8_narrow_ptr, ba8_narrow_bytes);
}

void aff_gpu_dense_moe_pref_arena(const AffDenseGpu* g, size_t rank,
                                  void** ptr, size_t* bytes) {
  if (ptr) *ptr = nullptr;
  if (bytes) *bytes = 0;
  if (!g) return;
  g->inner.moe_pref_arena(rank, ptr, bytes);
}

size_t aff_gpu_dense_vram_loan_ranges(const AffDenseGpu* g, size_t rank,
                                      AffVramLoanRange* out, size_t cap) {
  if (!g) return 0u;
  std::vector<aff::DenseGpu::VramLoanRange> ranges;
  g->inner.vram_loan_ranges(rank, &ranges);
  if (out && cap > 0u) {
    const size_t n = std::min(ranges.size(), cap);
    for (size_t i = 0; i < n; ++i) {
      out[i].ptr = ranges[i].ptr;
      out[i].bytes = ranges[i].bytes;
    }
  }
  return ranges.size();
}

bool aff_gpu_dense_set_slot(AffDenseGpu* g, uint32_t slot) {
  return g ? g->inner.set_slot(slot) : false;
}

uint32_t aff_gpu_dense_slot(const AffDenseGpu* g) {
  return g ? g->inner.slot() : 0u;
}

bool aff_gpu_dense_kv_commit_positions(AffDenseGpu* g, uint64_t positions,
                                       char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.kv_commit_positions(positions, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

void aff_gpu_dense_kv_note_position(AffDenseGpu* g, uint64_t pos) {
  if (g) g->inner.kv_note_position(pos);
}

uint64_t aff_gpu_dense_kv_backed_positions(const AffDenseGpu* g) {
  return g ? g->inner.kv_backed_positions() : 0ull;
}

void aff_gpu_dense_sync_devices(AffDenseGpu* g) {
  if (g) g->inner.sync_devices();
}

void aff_gpu_dense_tp_reset_seq(AffDenseGpu* g) {
  if (g) g->inner.tp_reset_seq();
}

bool aff_gpu_dense_kv_part_geometry(const AffDenseGpu* g, uint8_t part, uint32_t layer,
                                    uint64_t* row_bytes, uint64_t* rows) {
  return g ? g->inner.kv_part_geometry(decode_kv_part(part), layer, row_bytes, rows) : false;
}

bool aff_gpu_dense_kv_part_save(const AffDenseGpu* g, uint8_t part, uint32_t layer, uint32_t rank,
                                uint64_t row0, uint64_t nrows, void* dst) {
  return g ? g->inner.kv_part_save(decode_kv_part(part), layer, rank, row0, nrows, dst) : false;
}

bool aff_gpu_dense_kv_part_load(AffDenseGpu* g, uint8_t part, uint32_t layer, uint32_t rank,
                                uint64_t row0, uint64_t nrows, const void* src) {
  return g ? g->inner.kv_part_load(decode_kv_part(part), layer, rank, row0, nrows, src) : false;
}

bool aff_gpu_dense_kv_part_save_async(const AffDenseGpu* g, uint8_t part, uint32_t layer,
                                      uint32_t rank, uint64_t row0, uint64_t nrows, void* dst) {
  return g ? g->inner.kv_part_save_async(decode_kv_part(part), layer, rank, row0, nrows, dst)
           : false;
}

bool aff_gpu_dense_kv_part_load_async(AffDenseGpu* g, uint8_t part, uint32_t layer, uint32_t rank,
                                      uint64_t row0, uint64_t nrows, const void* src) {
  return g ? g->inner.kv_part_load_async(decode_kv_part(part), layer, rank, row0, nrows, src)
           : false;
}

bool aff_gpu_dense_kv_part_hash(const AffDenseGpu* g, uint8_t part, uint32_t layer, uint64_t row0,
                                uint64_t nrows, size_t rank, uint64_t* h) {
  return g ? g->inner.kv_part_hash(decode_kv_part(part), layer, row0, nrows, rank, h) : false;
}

bool aff_gpu_dense_kv_sync_rank(const AffDenseGpu* g, uint32_t rank) {
  return g ? g->inner.kv_sync_rank(rank) : false;
}

bool aff_gpu_dense_kv_sync_all(const AffDenseGpu* g) {
  return g ? g->inner.kv_sync_all() : false;
}

uint64_t aff_gpu_dense_digest_weights(const AffDenseGpu* g, AffDigestItem* out, size_t cap,
                                      size_t* out_count) {
  if (!g) {
    if (out_count) *out_count = 0u;
    return 0ull;
  }
  std::vector<std::pair<std::string, uint64_t>> items;
  const uint64_t bytes = g->inner.digest_weights(&items);
  fill_digest_items(items, out, cap, out_count);
  return bytes;
}

uint32_t aff_gpu_dense_kv_layers_debug(const AffDenseGpu* g) {
  return g ? g->inner.kv_layers_debug() : 0u;
}

uint64_t aff_gpu_dense_tap_hash_debug(AffDenseGpu* g) {
  return g ? g->inner.tap_hash_debug() : 0ull;
}

uint64_t aff_gpu_dense_kv_hash_debug(AffDenseGpu* g, uint32_t layer) {
  return g ? g->inner.kv_hash_debug(layer) : 0ull;
}

bool aff_gpu_dense_stats(const AffDenseGpu* g, AffDenseGpuStats* out) {
  if (!g || !out) return false;
  const aff::DenseGpuStats& s = g->inner.stats();
  out->tensors = s.tensors;
  out->bytes = s.bytes;
  out->calls = s.calls;
  out->ranks = s.ranks;
  out->upload_seconds = s.upload_seconds;
  out->kv_bytes = s.kv_bytes;
  out->cpu_fallbacks = s.cpu_fallbacks;
  return true;
}

uint32_t aff_gpu_dense_batch_cap(const AffDenseGpu* g) {
  return g ? g->inner.batch_cap() : 0u;
}

uint32_t aff_gpu_dense_batch_nb(const AffDenseGpu* g) {
  return g ? g->inner.batch_nb() : 0u;
}

size_t aff_gpu_dense_ranks(const AffDenseGpu* g) {
  return g ? g->inner.ranks() : 0u;
}

int32_t aff_gpu_dense_device(const AffDenseGpu* g, size_t rank) {
  return g ? g->inner.device(rank) : -1;
}

void* aff_gpu_dense_stream(const AffDenseGpu* g, size_t rank) {
  return g ? g->inner.stream(rank) : nullptr;
}

float* aff_gpu_dense_batch_norm_dev(const AffDenseGpu* g, size_t rank) {
  return g ? g->inner.batch_norm_dev(rank) : nullptr;
}

float* aff_gpu_dense_batch_block_dev(const AffDenseGpu* g, size_t rank) {
  return g ? g->inner.batch_block_dev(rank) : nullptr;
}

void* aff_gpu_dense_batch_shexp_event(const AffDenseGpu* g, size_t rank) {
  return g ? g->inner.batch_shexp_event(rank) : nullptr;
}

void aff_gpu_dense_clear_batch_shexp_event(AffDenseGpu* g, size_t rank) {
  if (g) g->inner.clear_batch_shexp_event(rank);
}

AffPlacementBatchPtrs aff_gpu_placement_batch_ptrs(const AffDenseGpu* g, size_t rank) {
  AffPlacementBatchPtrs out{};
  if (!g) return out;
  out.d_x = g->inner.batch_norm_dev(rank);
  out.d_block = g->inner.batch_block_dev(rank);
  out.stream = g->inner.stream(rank);
  const aff::DenseGpu::RouteDev r = g->inner.route_dev(rank);
  if (r.sel != nullptr && r.wt != nullptr) {
    out.route.sel = r.sel;
    out.route.wt = r.wt;
    out.route.ready = r.ready;
    out.has_route = true;
  }
  out.block_wait_ev = g->inner.batch_shexp_event(rank);
  return out;
}

// ---- StaticPlacement C ABI --------------------------------------------------------------------

AffPlacement* aff_gpu_placement_new(void) { return new AffPlacement(); }

void aff_gpu_placement_free(AffPlacement* p) { delete p; }

bool aff_gpu_placement_init(AffPlacement* p, const void* aff_reader, const void* codebook,
                            double vram_budget_gib_per_gpu, uint32_t n_layer, uint32_t n_expert,
                            uint32_t batch_tok, uint32_t k, char* err, size_t err_cap) {
  if (!p || !aff_reader || !codebook) {
    copy_cstr("null argument to aff_gpu_placement_init", err, err_cap);
    return false;
  }
  std::string e;
  const bool ok = p->inner.init(static_cast<const aff::AffReader*>(aff_reader),
                                *static_cast<const aff::Codebook*>(codebook),
                                vram_budget_gib_per_gpu, n_layer, n_expert, batch_tok, k, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_placement_init_with_views(
    AffPlacement* p, const AffReaderView* aff_view, uint32_t cb_variants, uint32_t cb_k,
    uint32_t cb_pair, const float* cb_values, size_t cb_values_len, double vram_budget_gib_per_gpu,
    uint32_t n_layer, uint32_t n_expert, uint32_t batch_tok, uint32_t k, char* err,
    size_t err_cap) {
  if (!p || !aff_view || (!cb_values && cb_values_len > 0u)) {
    copy_cstr("null argument to aff_gpu_placement_init_with_views", err, err_cap);
    return false;
  }
  aff::ReaderView rv;
  rv.ctx = aff_view->ctx;
  rv.fd = aff_view->fd;
  rv.n_layer = aff_view->n_layer;
  rv.layers = static_cast<const aff::AffLayerDesc*>(aff_view->layers);
  rv.profile = aff_view->profile;
  rv.expert_offset = aff_view->expert_offset;
  rv.advise_expert = aff_view->advise_expert;

  aff::Codebook cb;
  cb.variants = cb_variants;
  cb.k = cb_k;
  cb.pair = cb_pair;
  if (cb_values && cb_values_len > 0u) cb.v.assign(cb_values, cb_values + cb_values_len);

  std::string e;
  const bool ok =
      p->inner.init_view(rv, cb, vram_budget_gib_per_gpu, n_layer, n_expert, batch_tok, k, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

void aff_gpu_placement_set_rank_plan(AffPlacement* p, const int32_t* devs, size_t n) {
  if (p && devs && n > 0u) p->inner.set_rank_plan(devs, n);
}

void aff_gpu_placement_set_route_trace_tag(AffPlacement* p, char tag) {
  if (p) p->inner.set_route_trace_tag(tag);
}

void aff_gpu_placement_reserve_shadow_slots(AffPlacement* p, uint32_t n) {
  if (p) p->inner.reserve_shadow_slots(n);
}

void aff_gpu_placement_set_driver_headroom_mib(AffPlacement* p, double m) {
  if (p) p->inner.set_driver_headroom_mib(m);
}

void aff_gpu_placement_set_vram_elastic(AffPlacement* p, bool on, size_t seg_mib) {
  if (p) p->inner.set_vram_elastic(on, seg_mib);
}

void aff_gpu_placement_set_ext_batch_arenas(AffPlacement* p, size_t dv,
                                            void* bydn, size_t bydn_bytes,
                                            void* ba8, size_t ba8_bytes) {
  if (p) p->inner.set_ext_batch_arenas(dv, bydn, bydn_bytes, ba8, ba8_bytes);
}

void aff_gpu_placement_set_ext_ba8_narrow(AffPlacement* p, size_t dv,
                                          void* ba8_narrow, size_t bytes) {
  if (p) p->inner.set_ext_ba8_narrow(dv, ba8_narrow, bytes);
}

namespace {
aff::HostPoolView decode_pool_view(const AffHostPoolView* pv) {
  aff::HostPoolView v;
  if (!pv) return v;
  v.ctx = pv->ctx;
  v.base = pv->base;
  v.bytes = pv->bytes;
  v.stride = pv->stride;
  v.out_stride = pv->out_stride;
  v.slots = pv->slots;
  v.stage0 = pv->stage0;
  v.n_stage = pv->n_stage;
  v.n_layer = pv->n_layer;
  v.n_expert = pv->n_expert;
  v.slots_ro = pv->slots_ro;
  v.fetch = pv->fetch;
  v.bind = pv->bind;
  v.layer_out_stride_ro = pv->layer_out_stride_ro;
  v.byte_off_ro = pv->byte_off_ro;
  return v;
}

aff::PlacementEngineConfig decode_engine_cfg(const AffPlacementEngineConfig* cfg) {
  aff::PlacementEngineConfig c;
  switch (cfg->strategy) {
    case AFF_PLACEMENT_HEAT:   c.strategy = aff::PlacementEngineConfig::Strategy::Heat; break;
    case AFF_PLACEMENT_DEMAND: c.strategy = aff::PlacementEngineConfig::Strategy::Demand; break;
    default:                   c.strategy = aff::PlacementEngineConfig::Strategy::Static; break;
  }
  c.heat.decay = cfg->heat.decay;
  c.heat.hysteresis = cfg->heat.hysteresis;
  c.heat.min_gain = cfg->heat.min_gain;
  c.heat.warmup_ticks = cfg->heat.warmup_ticks;
  c.heat.max_block_credit = cfg->heat.max_block_credit;
  c.heat.cooldown_steps = cfg->heat.cooldown_steps;
  c.moves_per_tick = cfg->moves_per_tick;
  c.max_lead_blocks = cfg->max_lead_blocks;
  return c;
}
} // namespace

bool aff_gpu_placement_set_host_pool(AffPlacement* p, const void* host_pool) {
  if (!p) return false;
  return p->inner.set_host_pool(static_cast<const aff::HostExpertPool*>(host_pool));
}

bool aff_gpu_placement_set_host_pool_view(AffPlacement* p, const AffHostPoolView* pool_view) {
  if (!p || !pool_view) return false;
  return p->inner.set_host_pool_view(decode_pool_view(pool_view));
}

bool aff_gpu_placement_engine_init(AffPlacement* p, void* host_pool_mut,
                                   const AffPlacementEngineConfig* cfg,
                                   char* err, size_t err_cap) {
  if (!p || !cfg) {
    copy_cstr("null argument to aff_gpu_placement_engine_init", err, err_cap);
    return false;
  }
  std::string e;
  const bool ok = p->inner.placement_engine_init(
      static_cast<aff::HostExpertPool*>(host_pool_mut), decode_engine_cfg(cfg), &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_placement_engine_init_view(AffPlacement* p, const AffHostPoolView* pool_view,
                                        const AffPlacementEngineConfig* cfg, char* err,
                                        size_t err_cap) {
  if (!p || !cfg) {
    copy_cstr("null argument to aff_gpu_placement_engine_init_view", err, err_cap);
    return false;
  }
  const aff::HostPoolView pv = decode_pool_view(pool_view);
  std::string e;
  const bool ok = p->inner.placement_engine_init_view(pv, decode_engine_cfg(cfg), &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

uint32_t aff_gpu_placement_run_batch_from_dense(AffPlacement* p, AffDenseGpu* g, uint32_t layer,
                                                const uint32_t* sel, const float* w,
                                                uint32_t nb_tok, uint32_t k, uint32_t hidden,
                                                uint32_t inter, float limit, uint8_t* handled) {
  if (!p || !g) return 0u;
  const size_t ranks = std::min<size_t>(g->inner.ranks(), AFF_GPU_MAX_DEVICES);
  const float* d_x[AFF_GPU_MAX_DEVICES] = {};
  float* d_blk[AFF_GPU_MAX_DEVICES] = {};
  void* st[AFF_GPU_MAX_DEVICES] = {};
  aff::StaticPlacement::RouteDev rt[AFF_GPU_MAX_DEVICES] = {};
  void* bwev[AFF_GPU_MAX_DEVICES] = {};
  uint8_t bwdone[AFF_GPU_MAX_DEVICES] = {};
  bool any_route = false;

  for (size_t r = 0; r < ranks; ++r) {
    d_x[r] = g->inner.batch_norm_dev(r);
    d_blk[r] = g->inner.batch_block_dev(r);
    st[r] = g->inner.stream(r);
    if (!d_x[r] || !d_blk[r]) return 0u;
    const aff::DenseGpu::RouteDev gr = g->inner.route_dev(r);
    if (gr.sel && gr.wt) {
      rt[r].sel = gr.sel;
      rt[r].wt = gr.wt;
      rt[r].ready = gr.ready;
      any_route = true;
    }
    bwev[r] = g->inner.batch_shexp_event(r);
    void* by_ptr = nullptr;
    size_t by_bytes = 0;
    g->inner.moe_pref_arena(r, &by_ptr, &by_bytes);
    p->inner.set_pref_by_arena(r, by_ptr, by_bytes);
  }

  const uint32_t ret = p->inner.run_batch_device(
      layer, sel, w, nb_tok, k, d_x, d_blk, g->inner.batch_nb(), hidden, inter, limit, st,
      handled, any_route ? rt : nullptr, bwev, bwdone);
  for (size_t r = 0; r < ranks; ++r) {
    if (bwdone[r]) g->inner.clear_batch_shexp_event(r);
  }
  return ret;
}

void aff_gpu_env_cache_freeze(bool on) { aff::set_env_cache_frozen(on); }

void aff_gpu_placement_seed_heat(AffPlacement* p, const float* heat, size_t n) {
  if (p) p->inner.seed_heat(heat, n);
}

void aff_gpu_placement_set_compute_streams(AffPlacement* p, void* const* streams, size_t n) {
  if (p) p->inner.set_compute_streams(streams, n);
}

bool aff_gpu_placement_set_vram_loan_ranges(AffPlacement* p, size_t dv,
                                            const AffVramLoanRange* ranges, size_t n) {
  if (!p) return false;
  std::vector<aff::StaticPlacement::LoanRange> tmp;
  if (ranges && n > 0u) {
    tmp.reserve(n);
    for (size_t i = 0; i < n; ++i) tmp.push_back({ranges[i].ptr, ranges[i].bytes});
  }
  return p->inner.set_vram_loan_ranges(dv, tmp.empty() ? nullptr : tmp.data(), tmp.size());
}

uint32_t aff_gpu_placement_run_batch_device(
    AffPlacement* p, uint32_t layer, const uint32_t* sel, const float* w, uint32_t nb_tok,
    uint32_t k, const float* const* d_x, float* const* d_block, uint32_t nb_stride,
    uint32_t hidden, uint32_t inter, float limit, void* const* streams, uint8_t* handled,
    const AffRouteDev* route, void* const* block_wait_ev, uint8_t* block_wait_done) {
  if (!p) return 0u;
  aff::StaticPlacement::RouteDev rt[AFF_GPU_MAX_DEVICES];
  const aff::StaticPlacement::RouteDev* rt_ptr = nullptr;
  if (route) {
    const size_t n = std::min<size_t>(p->inner.devices().size(), AFF_GPU_MAX_DEVICES);
    for (size_t i = 0; i < n; ++i) {
      rt[i].sel = route[i].sel;
      rt[i].wt = route[i].wt;
      rt[i].ready = route[i].ready;
    }
    rt_ptr = rt;
  }
  return p->inner.run_batch_device(layer, sel, w, nb_tok, k, d_x, d_block, nb_stride, hidden,
                                   inter, limit, streams, handled, rt_ptr, block_wait_ev,
                                   block_wait_done);
}

bool aff_gpu_placement_enabled(const AffPlacement* p) {
  return p ? p->inner.enabled() : false;
}

bool aff_gpu_placement_resident(const AffPlacement* p, uint32_t layer, uint32_t expert) {
  return p ? p->inner.resident(layer, expert) : false;
}

bool aff_gpu_placement_device_dispatch(const AffPlacement* p, uint32_t layer) {
  return p ? p->inner.device_dispatch(layer) : false;
}

void aff_gpu_placement_preload_experts(AffPlacement* p, uint32_t layer, const uint32_t* experts,
                                       uint32_t n, void* const* streams) {
  if (p) p->inner.hint_preload(layer, experts, n, streams);
}

void aff_gpu_placement_pool_tf(void* placement_ctx, uint32_t layer,
                               const uint8_t* src, uint8_t* dst) {
  if (!placement_ctx) return;
  aff::StaticPlacement::pool_tf(&static_cast<AffPlacement*>(placement_ctx)->inner, layer, src, dst);
}

uint64_t aff_gpu_placement_pool_out_stride(const AffPlacement* p) {
  return p ? p->inner.pool_out_stride() : 0ull;
}

uint64_t aff_gpu_placement_pool_out_stride_layer(const AffPlacement* p, uint32_t layer) {
  return p ? p->inner.pool_out_stride(layer) : 0ull;
}

void aff_gpu_placement_reclaim_vram_loan(AffPlacement* p) {
  if (p) p->inner.reclaim_vram_loan();
}

void aff_gpu_placement_reclaim_vram_loan_used(AffPlacement* p, size_t n_ranks,
                                              const AffVramLoanRange* const* used_per_rank,
                                              const size_t* counts) {
  if (!p) return;
  if (!used_per_rank || !counts || n_ranks == 0u) {
    p->inner.reclaim_vram_loan_used(0u, nullptr, nullptr);
    return;
  }
  constexpr size_t kStackRanks = AFF_GPU_MAX_DEVICES;
  constexpr size_t kStackItems = 16u;
  if (n_ranks <= kStackRanks) {
    aff::StaticPlacement::LoanRange buf[kStackRanks][kStackItems];
    const aff::StaticPlacement::LoanRange* ptrs[kStackRanks] = {};
    bool stack_ok = true;
    for (size_t r = 0; r < n_ranks; ++r) {
      if (counts[r] > kStackItems || (counts[r] > 0u && !used_per_rank[r])) {
        stack_ok = false;
        break;
      }
      for (size_t i = 0; i < counts[r]; ++i) {
        buf[r][i].ptr = used_per_rank[r][i].ptr;
        buf[r][i].bytes = used_per_rank[r][i].bytes;
      }
      ptrs[r] = buf[r];
    }
    if (stack_ok) {
      p->inner.reclaim_vram_loan_used(n_ranks, ptrs, counts);
      return;
    }
  }
  std::vector<std::vector<aff::StaticPlacement::LoanRange>> vecs(n_ranks);
  std::vector<const aff::StaticPlacement::LoanRange*> ptrs(n_ranks, nullptr);
  std::vector<size_t> cnts(n_ranks, 0u);
  for (size_t r = 0; r < n_ranks; ++r) {
    if (counts[r] > 0u && used_per_rank[r]) {
      cnts[r] = counts[r];
      vecs[r].resize(counts[r]);
      for (size_t i = 0; i < counts[r]; ++i) {
        vecs[r][i].ptr = used_per_rank[r][i].ptr;
        vecs[r][i].bytes = used_per_rank[r][i].bytes;
      }
      ptrs[r] = vecs[r].data();
    }
  }
  p->inner.reclaim_vram_loan_used(n_ranks, ptrs.data(), cnts.data());
}

void aff_gpu_placement_mark_vram_loan_eligible(AffPlacement* p, bool on) {
  if (p) p->inner.mark_vram_loan_eligible(on);
}

bool aff_gpu_placement_stats(const AffPlacement* p, AffPlacementStats* out) {
  if (!p || !out) return false;
  const aff::PlacementStats& s = p->inner.stats();
  out->resident_experts = s.resident_experts;
  out->total_experts = s.total_experts;
  out->vram_used_gib = s.vram_used_gib;
  out->load_seconds = s.load_seconds;
  return true;
}

uint64_t aff_gpu_placement_bonus_shards(const AffPlacement* p) {
  return p ? p->inner.bonus_shards() : 0ull;
}

bool aff_gpu_placement_engine_stats(const AffPlacement* p, AffPlacementEngineStats* out) {
  if (!p || !out) return false;
  const aff::PlacementEngineStats& s = p->inner.engine_stats();
  out->ticks = s.ticks;
  out->promotions = s.promotions;
  out->demotions = s.demotions;
  out->h2d_bytes = s.h2d_bytes;
  out->d2h_bytes = s.d2h_bytes;
  out->refused = s.refused;
  out->starved_slab = s.starved_slab;
  out->starved_pool = s.starved_pool;
  out->no_slot = s.no_slot;
  out->dry = s.dry;
  out->rounds_total = s.rounds_total;
  out->no_supply = s.no_supply;
  out->distinct_promoted = s.distinct_promoted;
  out->readmits = s.readmits;
  out->ssd_staged = s.ssd_staged;
  out->bonus_d2d_promotes = s.bonus_d2d_promotes;
  out->bonus_d2d_demotes = s.bonus_d2d_demotes;
  out->bonus_d2d_bytes = s.bonus_d2d_bytes;
  out->preload_hints = s.preload_hints;
  out->preload_issued = s.preload_issued;
  out->loan_promotes = s.loan_promotes;
  out->loan_evicts = s.loan_evicts;
  out->loan_reclaims = s.loan_reclaims;
  out->loan_bytes = s.loan_bytes;
  out->prefill_stage_hits = s.prefill_stage_hits;
  out->prefill_stage_bytes = s.prefill_stage_bytes;
  return true;
}

bool aff_gpu_placement_engine_running(const AffPlacement* p) {
  return p ? p->inner.engine_running() : false;
}

void aff_gpu_placement_engine_report(const AffPlacement* p) {
  if (p) p->inner.engine_report();
}

void aff_gpu_placement_snapshot_plane(const AffPlacement* p,
                                      float* heat_out, size_t* heat_len,
                                      uint8_t* tier_out, size_t* tier_len,
                                      uint32_t* per_layer_out, size_t* per_layer_len) {
  if (!p) {
    if (heat_len) *heat_len = 0u;
    if (tier_len) *tier_len = 0u;
    if (per_layer_len) *per_layer_len = 0u;
    return;
  }
  std::vector<float> heat;
  std::vector<uint8_t> tier;
  std::vector<uint32_t> per_layer;
  p->inner.snapshot_plane(&heat, &tier, &per_layer);
  if (heat_len) {
    const size_t cap = *heat_len;
    *heat_len = heat.size();
    if (heat_out && cap > 0u && !heat.empty())
      std::memcpy(heat_out, heat.data(), std::min(cap, heat.size()) * sizeof(float));
  }
  if (tier_len) {
    const size_t cap = *tier_len;
    *tier_len = tier.size();
    if (tier_out && cap > 0u && !tier.empty())
      std::memcpy(tier_out, tier.data(), std::min(cap, tier.size()) * sizeof(uint8_t));
  }
  if (per_layer_len) {
    const size_t cap = *per_layer_len;
    *per_layer_len = per_layer.size();
    if (per_layer_out && cap > 0u && !per_layer.empty())
      std::memcpy(per_layer_out, per_layer.data(),
                  std::min(cap, per_layer.size()) * sizeof(uint32_t));
  }
}

bool aff_gpu_placement_save_heat_profile(const AffPlacement* p, const char* path,
                                         char* err, size_t err_cap) {
  if (!p || !path) { copy_cstr("null argument", err, err_cap); return false; }
  std::string e;
  const bool ok = p->inner.save_heat_profile(path, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

uint64_t aff_gpu_placement_digest_invariants(const AffPlacement* p, AffDigestItem* out,
                                             size_t cap, size_t* out_count) {
  if (!p) {
    if (out_count) *out_count = 0u;
    return 0ull;
  }
  std::vector<std::pair<std::string, uint64_t>> items;
  const uint64_t bytes = p->inner.digest_invariants(&items);
  fill_digest_items(items, out, cap, out_count);
  return bytes;
}

bool aff_gpu_placement_vram_elastic_enabled(const AffPlacement* p) {
  return p ? p->inner.vram_elastic_enabled() : false;
}

bool aff_gpu_placement_vram_elastic_resize(AffPlacement* p, int64_t reserve_mib, int32_t device,
                                           AffVramElasticStatus* out, char* err, size_t err_cap) {
  if (!p) { copy_cstr("null AffPlacement", err, err_cap); return false; }
  aff::VramElasticStatus st;
  std::string e;
  const bool ok = p->inner.vram_elastic_resize(reserve_mib, device, &st, &e);
  if (ok) fill_elastic_status(st, out);
  else copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_placement_vram_elastic_status(const AffPlacement* p, AffVramElasticStatus* out) {
  if (!p || !out) return false;
  fill_elastic_status(p->inner.vram_elastic_status(), out);
  return true;
}

bool aff_gpu_placement_imatrix_init(AffPlacement* p, uint32_t hidden, uint32_t inter_full,
                                    const char* in_path, char* err, size_t err_cap) {
  if (!p) { copy_cstr("null AffPlacement", err, err_cap); return false; }
  std::string e;
  const bool ok = p->inner.imatrix_init(hidden, inter_full, in_path ? in_path : "", &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

void aff_gpu_placement_imatrix_flush_chunk(AffPlacement* p) {
  if (p) p->inner.imatrix_flush_chunk();
}

bool aff_gpu_placement_imatrix_save_gguf(const AffPlacement* p, const char* path,
                                         const char* dataset, uint32_t chunk_count,
                                         uint32_t chunk_size, char* err, size_t err_cap) {
  if (!p || !path) { copy_cstr("null argument", err, err_cap); return false; }
  std::string e;
  const bool ok = p->inner.imatrix_save_gguf(path, dataset ? dataset : "", chunk_count,
                                             chunk_size, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

uint32_t aff_gpu_placement_imatrix_loaded_chunks(const AffPlacement* p) {
  return p ? p->inner.imatrix_loaded_chunks() : 0u;
}

void aff_gpu_placement_publish_base_card(AffPlacement* p, size_t dv, size_t idx) {
  if (p) p->inner.publish_card_direct(dv, idx);
}

uint64_t aff_gpu_placement_plc_at(const AffPlacement* p, size_t dv, uint32_t layer, uint32_t e) {
  return p ? p->inner.plc_at(dv, layer, e) : 0ull;
}

uint32_t aff_gpu_placement_n_layer(const AffPlacement* p) {
  return p ? p->inner.n_layer() : 0u;
}

uint32_t aff_gpu_placement_n_expert(const AffPlacement* p) {
  return p ? p->inner.n_expert() : 0u;
}

size_t aff_gpu_placement_devices(const AffPlacement* p, int32_t* out, size_t cap) {
  if (!p) return 0u;
  const std::vector<int>& devs = p->inner.devices();
  if (out && cap > 0u) {
    const size_t n = std::min(devs.size(), cap);
    for (size_t i = 0; i < n; ++i) out[i] = devs[i];
  }
  return devs.size();
}

// ---- VirtualSpan (VMM commit/decommit) C ABI --------------------------------------------------

AffVirtualSpan* aff_gpu_vspan_new(void) { return new AffVirtualSpan(); }

void aff_gpu_vspan_free(AffVirtualSpan* s) { delete s; }

bool aff_gpu_vspan_granularity(int32_t dev, size_t* out, char* err, size_t err_cap) {
  if (!out) { copy_cstr("null out pointer", err, err_cap); return false; }
  std::string e;
  const bool ok = aff::VirtualSpan::granularity_for(dev, out, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_vspan_reserve(AffVirtualSpan* s, int32_t dev, size_t bytes,
                           char* err, size_t err_cap) {
  if (!s) { copy_cstr("null AffVirtualSpan", err, err_cap); return false; }
  std::string e;
  const bool ok = s->inner.reserve(dev, bytes, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_vspan_commit_to(AffVirtualSpan* s, size_t bytes, void* zero_stream,
                             char* err, size_t err_cap) {
  if (!s) { copy_cstr("null AffVirtualSpan", err, err_cap); return false; }
  std::string e;
  const bool ok = s->inner.commit_to(bytes, static_cast<hipStream_t>(zero_stream), &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_vspan_commit_segments(AffVirtualSpan* s, size_t target_bytes, size_t seg_bytes,
                                   void* zero_stream, char* err, size_t err_cap) {
  if (!s) { copy_cstr("null AffVirtualSpan", err, err_cap); return false; }
  std::string e;
  const bool ok =
      s->inner.commit_segments(target_bytes, seg_bytes, static_cast<hipStream_t>(zero_stream), &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_vspan_decommit_to(AffVirtualSpan* s, size_t bytes, char* err, size_t err_cap) {
  if (!s) { copy_cstr("null AffVirtualSpan", err, err_cap); return false; }
  std::string e;
  const bool ok = s->inner.decommit_to(bytes, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

void* aff_gpu_vspan_ptr(const AffVirtualSpan* s) { return s ? s->inner.ptr() : nullptr; }

size_t aff_gpu_vspan_reserved(const AffVirtualSpan* s) { return s ? s->inner.reserved() : 0u; }

size_t aff_gpu_vspan_committed(const AffVirtualSpan* s) { return s ? s->inner.committed() : 0u; }

size_t aff_gpu_vspan_granularity_bytes(const AffVirtualSpan* s) {
  return s ? s->inner.granularity() : 0u;
}

size_t aff_gpu_vspan_segment_count(const AffVirtualSpan* s) {
  return s ? s->inner.segment_count() : 0u;
}

void aff_gpu_vspan_release(AffVirtualSpan* s) {
  if (s) s->inner.release();
}

// ---- Keepalive & HIP Device / PCI / VRAM / Host-Pin Utilities ---------------------------------

bool aff_gpu_keepalive_ping(int32_t dev) { return aff::keepalive_ping_device(dev); }

void aff_gpu_keepalive_notify_active(int32_t dev) { aff::keepalive_notify_active(dev); }

size_t aff_gpu_gfx12_devices(int32_t* out, size_t cap) {
  const std::vector<int> devs = aff::gfx12_devices();
  if (out && cap > 0u) {
    const size_t n = std::min(devs.size(), cap);
    for (size_t i = 0; i < n; ++i) out[i] = devs[i];
  }
  return devs.size();
}

bool aff_gpu_device_info(int32_t dev, AffGpuDeviceInfo* out, char* err, size_t err_cap) {
  if (!out) { copy_cstr("null AffGpuDeviceInfo", err, err_cap); return false; }
  std::memset(out, 0, sizeof(*out));
  aff::DeviceInfo info;
  std::string e;
  if (!aff::hip_device_info(dev, &info, &e)) {
    copy_str(e, err, err_cap);
    return false;
  }
  hipDeviceProp_t pr{};
  if (hipGetDeviceProperties(&pr, dev) == hipSuccess) {
    copy_cstr(pr.name, out->name, sizeof(out->name));
  }
  char bus[32] = {};
  if (hipDeviceGetPCIBusId(bus, static_cast<int>(sizeof(bus)), dev) == hipSuccess) {
    copy_cstr(bus, out->bus_id, sizeof(out->bus_id));
  }
  out->index = info.index;
  out->cus = info.cus;
  out->lds_per_block = info.lds_per_block;
  out->vram_total = static_cast<uint64_t>(info.vram_total);
  out->vram_free = static_cast<uint64_t>(info.vram_free);
  copy_str(info.arch, out->arch, sizeof(out->arch));
  return true;
}

bool aff_gpu_free_vram_checked(int32_t dev, uint64_t* free_bytes, uint64_t* total_bytes) {
  return aff::hip_free_vram_checked(dev, free_bytes, total_bytes);
}

bool aff_gpu_pci_bus_id(int32_t dev, char* buf, size_t cap) {
  if (!buf || cap == 0u) return false;
  buf[0] = '\0';
  aff::HipDeviceGuard dg;
  if (aff::aff_set_device(dev) != hipSuccess) return false;
  return (hipDeviceGetPCIBusId(buf, static_cast<int>(cap), dev) == hipSuccess) && buf[0];
}

size_t aff_gpu_vram_sample(AffVramSample* out, size_t cap) {
  const std::vector<aff::VramSample> samples = aff::vram_sample();
  if (out && cap > 0u) {
    const size_t n = std::min(samples.size(), cap);
    for (size_t i = 0; i < n; ++i) {
      out[i].used_gib = samples[i].used_gib;
      out[i].total_gib = samples[i].total_gib;
    }
  }
  return samples.size();
}

bool aff_gpu_pin_host(void* ptr, size_t bytes) { return aff::DenseGpu::pin_host(ptr, bytes); }

void aff_gpu_unpin_host(void* ptr) { aff::DenseGpu::unpin_host(ptr); }

// ---- Wave 5 Engine / CLI Bridge Shims ---------------------------------------------------------

struct AffCppReader {
  aff::AffReader inner;
};

struct AffCppCodebook {
  aff::Codebook inner;
};

struct AffCppHostPool {
  aff::HostExpertPool inner;
};

void aff_gpu_ops_layout_sizes(size_t* dense_ops_sz, size_t* batch_ops_sz,
                              size_t* compress_args_sz, size_t* index_args_sz,
                              size_t* pos_draw_sz) {
  if (dense_ops_sz) *dense_ops_sz = sizeof(aff::Model::DenseOps);
  if (batch_ops_sz) *batch_ops_sz = sizeof(aff::Model::BatchOps);
  if (compress_args_sz) *compress_args_sz = sizeof(aff::Model::CompressArgs);
  if (index_args_sz) *index_args_sz = sizeof(aff::Model::IndexArgs);
  if (pos_draw_sz) *pos_draw_sz = sizeof(aff::Model::PosDraw);
}

uint64_t aff_gpu_xrank_compared(void) { return aff::xrank_compared(); }

bool aff_gpu_dense_embed_init(AffDenseGpu* g, uint64_t vocab, uint64_t n_embd,
                              const void* src, char* err, size_t err_cap) {
  if (!g) { copy_cstr("null AffDenseGpu", err, err_cap); return false; }
  std::string e;
  const bool ok = g->inner.embed_host_init(vocab, n_embd, src, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

const uint16_t* aff_gpu_dense_embed_uva_ptr(const AffDenseGpu* g) {
  return g ? g->inner.embed_dev_ptr() : nullptr;
}

AffCppReader* aff_gpu_reader_open(const char* path, char* err, size_t err_cap) {
  if (!path) { copy_cstr("null path", err, err_cap); return nullptr; }
  auto* r = new AffCppReader();
  std::string e;
  if (!r->inner.open(path, &e)) {
    copy_str(e, err, err_cap);
    delete r;
    return nullptr;
  }
  return r;
}

void aff_gpu_reader_free(AffCppReader* r) { delete r; }

bool aff_gpu_reader_set_profile_override(AffCppReader* r, const float* prof, uint64_t count,
                                         char* err, size_t err_cap) {
  if (!r || !prof) { copy_cstr("null argument", err, err_cap); return false; }
  std::string e;
  const bool ok = r->inner.set_profile_override(prof, count, &e);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

uint64_t aff_gpu_reader_release_cache(const AffCppReader* r) {
  return r ? r->inner.release_cache() : 0ull;
}

const void* aff_gpu_reader_as_cpp(const AffCppReader* r) {
  return r ? static_cast<const void*>(&r->inner) : nullptr;
}

AffCppCodebook* aff_gpu_codebook_new(uint32_t variants, uint32_t k, uint32_t pair,
                                     const float* values, size_t n) {
  auto* cb = new AffCppCodebook();
  cb->inner.variants = variants;
  cb->inner.k = k;
  cb->inner.pair = pair;
  if (values && n > 0u) cb->inner.v.assign(values, values + n);
  return cb;
}

void aff_gpu_codebook_free(AffCppCodebook* cb) { delete cb; }

const void* aff_gpu_codebook_as_cpp(const AffCppCodebook* cb) {
  return cb ? static_cast<const void*>(&cb->inner) : nullptr;
}

AffCppHostPool* aff_gpu_host_pool_new(void) { return new AffCppHostPool(); }

void aff_gpu_host_pool_free(AffCppHostPool* p) { delete p; }

bool aff_gpu_host_pool_init(
    AffCppHostPool* p, const AffCppReader* reader, uint64_t budget_bytes,
    bool (*wanted)(void*, uint32_t, uint32_t), void* wanted_ctx,
    uint32_t n_layer, uint32_t n_expert,
    void (*tf)(void*, uint32_t, const uint8_t*, uint8_t*), void* tf_ctx,
    uint64_t out_stride, uint64_t n_stage, uint64_t reserve_bytes,
    char* err, size_t err_cap) {
  if (!p || !reader) { copy_cstr("null argument to aff_gpu_host_pool_init", err, err_cap); return false; }
  std::string e;
  const bool ok = p->inner.init(&reader->inner, budget_bytes, wanted, wanted_ctx, n_layer,
                                n_expert, &e, tf, tf_ctx, out_stride, n_stage, reserve_bytes);
  if (!ok) copy_str(e, err, err_cap);
  return ok;
}

bool aff_gpu_host_pool_enabled(const AffCppHostPool* p) {
  return p ? p->inner.enabled() : false;
}

bool aff_gpu_host_pool_stats(const AffCppHostPool* p, AffHostPoolStats* out) {
  if (!p || !out) return false;
  const aff::HostPoolStats& s = p->inner.stats();
  out->pooled = s.pooled;
  out->ssd = s.ssd;
  out->bytes = s.bytes;
  out->ssd_reads = s.ssd_reads;
  out->thp_bytes = s.thp_bytes;
  out->load_seconds = s.load_seconds;
  out->load_gbps = s.load_gbps;
  return true;
}

const void* aff_gpu_host_pool_as_cpp(const AffCppHostPool* p) {
  return p ? static_cast<const void*>(&p->inner) : nullptr;
}

void* aff_gpu_host_pool_as_cpp_mut(AffCppHostPool* p) {
  return p ? static_cast<void*>(&p->inner) : nullptr;
}

bool aff_gpu_block_timed(void) { return aff::block_timed(); }

uint64_t aff_gpu_drain_ns_now(void) { return aff::drain_ns_now(); }

uint64_t aff_gpu_drain_count(void) {
  return aff::drain_count().load(std::memory_order_relaxed);
}

uint64_t aff_gpu_drain_max_ns(void) {
  return aff::drain_max_ns().load(std::memory_order_relaxed);
}

uint64_t aff_gpu_drain_slow(void) {
  return aff::drain_slow().load(std::memory_order_relaxed);
}

uint64_t aff_gpu_drain_max_at(void) {
  return aff::drain_max_at().load(std::memory_order_relaxed);
}

void aff_gpu_drain_reset_peaks(void) {
  aff::drain_max_ns().store(0, std::memory_order_relaxed);
  aff::drain_slow().store(0, std::memory_order_relaxed);
  aff::drain_max_at().store(0, std::memory_order_relaxed);
}

size_t aff_gpu_block_site_count(void) { return static_cast<size_t>(aff::BlockSite::kCount); }

const char* aff_gpu_block_site_read(size_t idx, uint64_t* count_out, uint64_t* ns_out,
                                    uint64_t* max_ns_out, bool reset_max) {
  if (idx >= static_cast<size_t>(aff::BlockSite::kCount)) return "";
  aff::BlockStat& b = aff::block_stats()[idx];
  if (count_out) *count_out = b.count.load(std::memory_order_relaxed);
  if (ns_out) *ns_out = b.ns.load(std::memory_order_relaxed);
  if (max_ns_out) *max_ns_out = b.max_ns.load(std::memory_order_relaxed);
  if (reset_max) b.max_ns.store(0, std::memory_order_relaxed);
  return aff::block_site_name(static_cast<aff::BlockSite>(idx));
}

bool aff_gpu_route_trace_open(const char* path, uint32_t n_layer, uint32_t n_expert, uint32_t k) {
  if (!path) return false;
  return aff::route_trace().open(path, n_layer, n_expert, k);
}

void aff_gpu_route_trace_resident(uint32_t layer, const uint32_t* experts, uint32_t n) {
  aff::route_trace().resident(layer, experts, n);
}

static AffUiSinkFn g_rust_ui_sink = nullptr;
static AffUiTeardownFn g_rust_ui_teardown = nullptr;

static void cpp_ui_sink_trampoline(void*, aff::ui::Level lvl, std::string_view text) {
  if (g_rust_ui_sink) {
    g_rust_ui_sink(static_cast<uint8_t>(lvl), text.data(), text.size());
  }
}

static void cpp_ui_teardown_trampoline() {
  if (g_rust_ui_teardown) g_rust_ui_teardown();
}

bool aff_gpu_vit_warmup(AffDenseGpu* dense, char* err, size_t err_cap) {
  int dev_id = 0;
  if (dense) {
    dev_id = dense->inner.device(0);
    if (dev_id < 0) dev_id = 0;
  } else {
    const std::vector<int> devs = aff::gfx12_devices();
    if (!devs.empty()) dev_id = devs[0];
  }
  return vit_gpu_warmup(dev_id, err, err_cap);
}

bool aff_gpu_vit_forward_bf16(AffDenseGpu* dense, const AffVitWeights* weights,
                              const float* pixels_f32, uint32_t width, uint32_t height,
                              float* out_f32, uint32_t* out_ntok,
                              char* err, size_t err_cap) {
  if (!weights || !pixels_f32 || !out_f32 || !out_ntok) {
    copy_cstr("vit_gpu: null argument", err, err_cap);
    return false;
  }
  if (width == 0u || height == 0u || (width % 14u) != 0u || (height % 14u) != 0u) {
    copy_cstr("vit_gpu: width and height must be positive multiples of 14", err, err_cap);
    return false;
  }
  const uint32_t hp = height / 14u;
  const uint32_t wp = width / 14u;
  const size_t need = vit_gpu_min_scratch_bytes(hp, wp);
  void* scratch = nullptr;
  size_t scratch_bytes = 0u;
  int dev_id = 0;
  if (dense) {
    dev_id = dense->inner.device(0);
    if (dev_id < 0) dev_id = 0;
    dense->inner.vit_scratch_view(&scratch, &scratch_bytes, need);
    if (scratch_bytes < need) {
      scratch = nullptr;
      scratch_bytes = 0u;
    }
  } else {
    const std::vector<int> devs = aff::gfx12_devices();
    if (!devs.empty()) dev_id = devs[0];
  }
  VitGpuWeights gw{};
  gw.patch_w = weights->patch_w;
  gw.patch_b = weights->patch_b;
  for (uint32_t i = 0u; i < AFF_VIT_BLOCKS; ++i) {
    gw.blocks[i].norm1_w = weights->blocks[i].norm1_w;
    gw.blocks[i].wqkv_w = weights->blocks[i].wqkv_w;
    gw.blocks[i].wqkv_b = weights->blocks[i].wqkv_b;
    gw.blocks[i].wo_w = weights->blocks[i].wo_w;
    gw.blocks[i].wo_b = weights->blocks[i].wo_b;
    gw.blocks[i].norm2_w = weights->blocks[i].norm2_w;
    gw.blocks[i].mlp_w1_w = weights->blocks[i].mlp_w1_w;
    gw.blocks[i].mlp_w2_w = weights->blocks[i].mlp_w2_w;
  }
  gw.post_norm_w = weights->post_norm_w;
  gw.align_w1_w = weights->align_w1_w;
  gw.align_w1_b = weights->align_w1_b;
  gw.align_w2_w = weights->align_w2_w;
  gw.align_w2_b = weights->align_w2_b;
  gw.image_start = weights->image_start;
  gw.image_end = weights->image_end;
  gw.image_nl = weights->image_nl;
  return vit_gpu_forward_bf16(dev_id, &gw, pixels_f32, width, height, out_f32, out_ntok,
                              scratch, scratch_bytes, err, err_cap);
}

void aff_gpu_ui_set_bridge(AffUiSinkFn sink, AffUiTeardownFn teardown) {
  g_rust_ui_sink = sink;
  g_rust_ui_teardown = teardown;
  aff::ui::set_sink(sink ? &cpp_ui_sink_trampoline : nullptr, nullptr);
  aff::ui::set_teardown(teardown ? &cpp_ui_teardown_trampoline : nullptr);
}

}  // extern "C"
