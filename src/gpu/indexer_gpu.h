// The lightning indexer on device.
//
// This is the single largest cost in long-prompt prefill, and it is why prefill throughput falls off
// with prompt length: the indexer engages only once the compressed cache outgrows `index_topk`, so a
// short prompt never pays it at all.
//
//   scores[t][s] = sum_h w[h] * relu(dot(q[t][h], k[s]))
//
// The work is quadratic in context, so it cannot stay on the host at any context worth having.
//
// ---- why it is a WMMA kernel and not a matvec ---------------------------------------------------
//
// It is the attention QK product with a different reduction: M = tokens, N = keys, K = the index
// dims. A is Q token-major and B is K key-major, both with the reduction index contiguous, so
// NEITHER operand needs a transpose — unlike the PV half of attention, which needed the hardware
// transpose load.
//
// The ReLU is the whole difficulty. It sits between the per-head product and the sum over heads, so
// the 64 heads cannot collapse into one accumulator chain: each head's 16x16 tile has to complete,
// be rectified, scaled and added. That costs about one ReLU and one FMA per mma.
//
// ---- the scales, and why one per token ----------------------------------------------------------
//
// Q carries ONE f32 scale per token, not one per (token, head), and K one per key. ReLU commutes
// with a positive scale, so
//
//   out[t][s] = qs[t] * ks[s] * sum_h w[h] * relu(raw_h[t][s])
//
// and both scales leave the head loop entirely — the epilogue is one multiply by a per-row value and
// one by a per-column value. A per-head scale would instead need eight lookups indexed by the
// accumulator row inside every head iteration. E4M3 spans ~18 binades, so one scale over a token's
// 8192 values costs nothing measurable; `bench/indexer.hip` checks that against an f32 reference.
#pragma once

#include <cstdint>

namespace aff {

constexpr uint32_t kIdxDim = 128;        // index_head_dim; the kernel is compiled for it
constexpr uint32_t kIdxTokTile = 16;     // tokens a block
constexpr uint32_t kIdxKeys = 128;       // keys a block

// `q8` is [nb][n_head][kIdxDim] E4M3 with `qs` one f32 a token; `k8` is [n_keys][kIdxDim] E4M3 with
// `ks` one f32 a key; `hw` is [nb][n_head], the indexer's own per-token projection. `out` is
// [nb][n_keys] f32, row-major.
//
// `n_head` must be a multiple of 8 and `n_keys` may be anything — the tail is masked on store.
void indexer_scores_hip(const uint8_t* q8, const float* qs, const uint8_t* k8, const float* ks,
                        const float* hw, float* out, uint32_t nb, uint32_t n_keys,
                        uint32_t n_head, void* stream, const uint32_t* n_comp = nullptr);

// RoPE tail + the indexer's QAT (an E2M1 round trip per 32, behind an optional 128-wide Hadamard)
// over the whole chunk's queries, in place. `q` is [n][n_head][kIdxDim] f32 and token t sits at
// position pos0 + t.
//
// On the host this cost more than the scoring did, because `rope_tail` recomputes theta inside the
// head loop when theta depends only on (pos, i).
//
// `hadamard` is V4's rotation and must match what wrote the KEYS — the two are quantised
// independently and their scores only mean anything in a shared basis. V4 rotates both (here and
// in compress_kernel<1>); V4.1 rotates neither (here and in idx_key_kernel).
void idx_rope_qat_hip(float* q, uint32_t n, uint32_t n_head, uint32_t n_rot, uint32_t pos0,
                      float freq_scale, float theta_scale, float ext_factor, float lo, float hi,
                      void* stream, bool hadamard = true);

// Fused query RoPE+QAT+E4M3 quantization (`q` [n][n_head][128] f32 -> `q8` [n][n_head*128] E4M3,
// `qs` [n] f32). Returns false (without launching) if n_head > 64 so callers fall back cleanly.
bool idx_rope_qat_quant_hip(const float* q, uint8_t* q8, float* qs, uint32_t n, uint32_t n_head,
                            uint32_t n_rot, uint32_t pos0, float freq_scale, float theta_scale,
                            float ext_factor, float lo, float hi, void* stream,
                            bool hadamard = true);

// f32 [n][dim] -> E4M3 [n][dim] + one f32 scale a row, on device. `dim` is n_head*kIdxDim for a
// query token and kIdxDim for a key.
void idx_quant_rows_hip(const float* src, uint8_t* dst, float* scale, uint32_t n, uint32_t dim,
                        void* stream);

// Top-k of each token's score row into an admission mask, `mstride` bytes a row.
//
// Matches `top_k_select` exactly: score descending, ties broken by the LOWER index. That is not
// cosmetic — the golden fixture reproduces a greedy continuation, and a different tie rule admits a
// different set of rows.
// `nkeys` is a per-token count (null = `stride` for every token): the compressed cache grows inside
// a chunk, so each token sees its own prefix. A token with fewer keys than `k` admits all of them.
//
// `mstride` is the PLANE's row pitch and `mlen` the prefix of each row that anyone will read — the
// attention's own compressed-row count, which can exceed the indexer's key count when the two
// compressors' capacities diverge, so the rows in between must read as "not admitted". They are two
// numbers because they are two different facts: the pitch is sized from the cache's CAPACITY and at
// a 1M cache that is 262146 bytes a row, where the prefix is what the context has actually filled.

// Device scratch for the multi-block select. Preallocated at startup and ZEROED once: every pass
// leaves the histogram, the arrival counter and the tie list back at zero, so no call has to clear
// them.
struct TopkScratch {
  uint32_t* hist = nullptr;    // [tok_cap][2048]    bucket counts
  uint32_t* state = nullptr;   // [tok_cap][4]       prefix, need, gt/v3_thr, arrivals
  uint32_t* tie = nullptr;     // [tok_cap][1+2048]  count, then tied indices or V3 (key, idx) pairs
  uint32_t tok_cap = 0;
  bool ready() const { return hist && state && tie && tok_cap > 0u; }
};

// Bytes the scratch needs for `tok` tokens: the return value is the histogram's.
uint64_t idx_topk_scratch_bytes(uint32_t tok, uint64_t* state_bytes, uint64_t* tie_bytes);

// `sp` null, or a token count too large to be worth spreading, takes the single-block kernel — the
// one prefill wants, since a 1536-token chunk is already 1536 blocks.
// `adm` (optional) receives each token's admitted rows as an ASCENDING list, `adm_stride` entries
// a token, with the count in `admn[t]`. That is what attention actually wants: at most index_topk
// of a context's worth of candidate rows survive, and walking the rest to give them a weight of
// zero is the single largest read in a deep-context token. Null, or a stride below `k`, keeps the
// mask alone.
void idx_topk_mask_hip(const float* scores, uint8_t* mask, const uint32_t* nkeys, uint32_t nb,
                       uint32_t stride, uint32_t mstride, uint32_t mlen, uint32_t k, void* stream,
                       const TopkScratch* sp = nullptr, uint32_t* adm = nullptr,
                       uint32_t* admn = nullptr, uint32_t adm_stride = 0,
                       uint16_t* cand_ids_out = nullptr, uint32_t* cand_n_out = nullptr,
                       uint32_t cand_stride = 0);

// f32 [n][dim] -> E4M3 [n][dim] + one f32 scale a row. Host side, for the bench and for rows the
// engine still builds on the host.
void idx_encode_rows(const float* src, uint8_t* dst, float* scale, uint32_t n, uint32_t dim);

// ---- V4.1's candidate pre-filter --------------------------------------------------------------
//
// Level one of a two-level top-k (`select_candidate_blocks`, model.py:583). The candidate SOURCE
// layer scores blocks of `block` compressed positions by their best position and keeps the best
// `topk_blocks` of them; the index sources after it may only select inside that set.
//
// ⚠️ This is a CORRECTNESS feature, not a speed one. Every index source still scores every key —
// the plane is unchanged — and what the filter restricts is the CHOICE the top-k then makes. It is
// also a no-op below `topk_blocks * block` positions (16,384 on the shipped config), where every
// block is kept, so nothing about a short or medium context moves.
//
// `bsc` is [nb][bstride] f32, the block scores. `nkeys` is the per-token key count (null = `keys_all`
// for every token). The block holding a token's newest position comes back +inf, pinned the way the
// reference pins it. The top-k over `bsc` is `idx_topk_mask_hip` — the same select, one level up.
void idx_block_max_hip(const float* scores, float* bsc, const uint32_t* nkeys, uint32_t nb,
                       uint32_t sstride, uint32_t bstride, uint32_t nb_blocks, uint32_t block,
                       uint32_t keys_all, void* stream);

// Everything outside the published set to -inf, in place, before this layer's own top-k runs.
// `keys_max` bounds the launch; each token is still cut at its own `nkeys`.
void idx_apply_cand_hip(float* scores, const uint8_t* cand, const uint32_t* nkeys, uint32_t nb,
                        uint32_t sstride, uint32_t cstride, uint32_t keys_max, uint32_t block,
                        uint32_t keys_all, void* stream);

// ---- W3-2a: Gather-only candidate indexer -------------------------------------------------------
//
// Runtime toggle (`AFF_IDX_CAND_GATHER`, default ON unless "0").
bool idx_cand_gather_enabled();

// Maximum candidate blocks representable by uint16_t block IDs (block indices 0..65534).
constexpr uint32_t kIdxCandMaxBlocks = 65535u;
inline bool idx_cand_blocks_fit_u16(uint32_t nb_blocks) {
  return nb_blocks <= kIdxCandMaxBlocks;
}

// Layer 20 candidate publisher: selects top `cand_topk_blocks` blocks per token from `bsc`
// ([nb][bstride], clamped to `nb_blocks` and optional per-token `nblocks[t]`) and emits strictly
// ascending uint16_t block IDs into `cand_ids_out[t][0..cand_n_out[t]-1]` (`[nb][cand_stride]`).
// Skips writing the dense [nb][mstride] byte plane when `cand_mask == nullptr`.
// Returns false (without launching) if `nb_blocks > kIdxCandMaxBlocks` (uint16_t overflow guard)
// or `cand_ids_out` output parameters are invalid (`!cand_n_out || cand_stride < cand_topk_blocks`),
// so callers can fall back to the legacy dense candidate byte plane.
bool idx_topk_mask_cand_emit_hip(const float* bsc, uint8_t* cand_mask, const uint32_t* nblocks,
                                 uint32_t nb, uint32_t bstride, uint32_t mstride,
                                 uint32_t nb_blocks, uint32_t cand_topk_blocks,
                                 uint16_t* cand_ids_out, uint32_t* cand_n_out,
                                 uint32_t cand_stride, void* stream,
                                 const TopkScratch* sp = nullptr);

// Gather-only candidate scorer for consumer layers (after Layer 20 candidate source).
// Scores ONLY the `cand_n[t] * cand_block` keys referenced by `cand_ids[t]` (`[nb][cand_stride]`,
// ascending uint16_t block IDs) for each token `t`, writing compact scores
// `out[t][0 .. cand_n[t]*cand_block - 1]` (`[nb][out_stride]`).
// Positions inside an active block with global key `>= min(nkeys[t], n_keys)` emit `-INFINITY`.
// Preserves exact bit-for-bit accumulation order vs `indexer_scores_hip` across both decode
// (`nb <= dec_max_nb`, M=heads reduction) and prefill (`nb > dec_max_nb`, sequential head order).
void indexer_scores_cand_hip(const uint8_t* q8, const float* qs, const uint8_t* k8,
                             const float* ks, const float* hw, const uint16_t* cand_ids,
                             const uint32_t* cand_n, const uint32_t* nkeys, float* out,
                             uint32_t nb, uint32_t n_keys, uint32_t n_head, uint32_t cand_stride,
                             uint32_t cand_block, uint32_t cand_max_blocks, uint32_t out_stride,
                             void* stream);

// Gather-only top-k over compact candidate scores `cand_scores` (`[nb][sstride]`) produced by
// `indexer_scores_cand_hip`. Selects top-`k` keys per token using the identical 4-pass radix
// threshold and lower-global-index tie rule, emitting ascending GLOBAL key indices into `adm`
// (`[nb][adm_stride]`, count `admn[t]`) and/or dense byte mask `mask` (`[nb][mstride]`, cleared
// up to `mlen` bytes per row). When `mask == nullptr`, skips dense mask zeroing and writes.
void idx_topk_mask_cand_hip(const float* cand_scores, uint8_t* mask, const uint16_t* cand_ids,
                            const uint32_t* cand_n, uint32_t nb, uint32_t sstride,
                            uint32_t cand_stride, uint32_t cand_block, uint32_t cand_max_blocks,
                            uint32_t mstride, uint32_t mlen, uint32_t k, void* stream,
                            const TopkScratch* sp = nullptr, uint32_t* adm = nullptr,
                            uint32_t* admn = nullptr, uint32_t adm_stride = 0);

}  // namespace aff
