// The same forward pass, for a CHUNK of tokens at a time.
//
// WHY THIS FILE EXISTS. Prefill as a loop over `forward_token` costs the same per token as decode
// does, and that equality is the whole problem: decode has one token and must read every weight for
// it, while prefill has the entire prompt available at once and was reading every weight per token
// anyway. The profile says the rest: the router bucket ran orders of magnitude above its own
// bandwidth cost, almost all of it stream synchronisations, and the routed-expert bucket spent its
// time streaming non-resident weights that the very next token would ask for again.
//
// Both of those divide by the chunk size, and neither needed a faster kernel.
//
// ---- the one design decision here ------------------------------------------------------------
//
// LANE = TOKEN. The single-token kernels in expert_kernel.hip put a wave on an output ROW and split
// that row's columns across the wave's lanes, which costs a cross-lane reduction per row and reads
// the weight once per token. Here each lane owns four whole dot products — four tokens, same row —
// so there is no reduction at all, the weight value is wave-uniform and is read once for 128
// tokens, and what streams through the lanes is the activation.
//
// That inverts the storage order: batched activations are [dim][nb], dim-major, so that the 32
// lanes of a wave read 32 (or 4x32) CONSECUTIVE floats. Every buffer crossing between these
// kernels is in that layout; `batch_transpose_hip` converts at the two edges where the host wants
// one token's vector contiguous (the routed-expert dispatch and the compressor).
//
// Sizing, from the balance point rather than taste: the card's FMA rate against its bandwidth puts
// the roofline knee at a flop-per-byte this shape reaches at a fairly small token count. The chunk
// tile is deliberately well past that knee — compute-side — which leaves read bandwidth for the
// routed experts streaming from host RAM at the same time, and those are prefill's real bottleneck.

#pragma once

#include "engine/ops.h"

#include <cstdint>
#include <vector>

namespace aff {

// Tokens per pass: 32 lanes x 4 tokens per lane. A chunk larger than this costs one extra pass over
// the weights per 128 tokens, which is the ratio the whole file is about — so chunk sizes should be
// multiples of 128 to avoid paying for a pass that is mostly padding.
constexpr uint32_t kBatchTok = 128;

// The smallest batch the W8A8 GEMM has a kernel for -- wmma::kN, the NT=1 instantiation. It is
// engine/ops.h's kSpecTok, which the engine core sizes its speculative runs against without being
// able to include this header.
constexpr uint32_t kNarrowTok = kSpecTok;

// THE batch stride for `n` live tokens. Every site that sizes a batch buffer and every site that
// strides one must call this and no other expression: the arena's rounding and the per-chunk
// rounding disagreeing by one tile is not a slow path, it is `batch_begin` refusing the chunk and
// the caller silently looping single tokens instead -- which reads as a real measurement, because
// the answer stays correct and only the speed says anything.
//
// Below one 128-token pass, rounding up to 128 is the entire cost rather than a rounding: a DSpark
// verify pass is six tokens, and at a 128-wide stride every GEMM in it computes 128 columns of
// which 122 are padding.
inline uint32_t batch_round(uint32_t n) {
  return n <= kNarrowTok ? kNarrowTok : ((n + kBatchTok - 1) / kBatchTok) * kBatchTok;
}

// Several weight matrices against ONE activation, in ONE launch.
//
// A small weight read gets a fraction of the streaming rate and the same bytes fused get all of it:
// `bytes/peak + a fixed launch cost` fits every shape, so a small GEMM spends most of itself on
// ramp. The batched dense path issues hundreds of launches a rank a speculative cycle.
//
// Every job shares `cols`, the activation and nb; each has its own weight, scales, row count and
// destination, and the destinations must be CONSECUTIVE bands of one buffer — `jobs[0].y` is the
// base and each job's band follows the previous one's rows, which is how the split-K partial plane
// stays a single [z][total][nb] block that one reduce covers. Narrow (nb <= 16) only. Returns false
// if the group cannot be served, and the caller must then issue the jobs one at a time.
// At most this many matrices in one grouped launch. Eight covers every call site.
constexpr uint32_t kGemmJobsMax = 8;
struct BatchGemmJob {
  const void* w;
  const uint8_t* s;                     // fp8 tile scales, null for bf16
  float* y;                             // [rows][nb], dim-major
  uint32_t rows;
  // For a group that slices one weight and one activation rather than holding several: the column
  // of X this job starts at, and the row of W (and of its scale plane) it starts at.
  uint32_t x_off;
  uint32_t w_row_off;
};
// The trailing `aff_file`/`aff_line` on this and the three below are the AFF_PROFILE call-site
// attribution and nothing else. A default argument is evaluated AT THE CALL SITE, so declaring them
// here gives every caller in the engine its own row in the profile table without one of them being
// edited — and without a macro, which would have hidden the real signature from every reader.
// Ignored entirely unless AFF_PROFILE is set. See `GemmTally` in batch_kernels.hip.
bool batch_gemm_multi_hip(uint32_t quant, const BatchGemmJob* jobs, uint32_t n, const void* X,
                          uint32_t cols, uint32_t nb, bool x_bf16, void* stream,
                          const char* aff_file = __builtin_FILE(),
                          uint32_t aff_line = __builtin_LINE());

// The same for the W8A8 path, whose activation is already E4M3 with a per-(token, 128-col) scale.
// `preshuffled` is one flag for the whole group, so every job's weight must be in the same layout —
// which is what the caller has anyway, since a group is several shards of the same registration.
bool batch_gemm_fp8_multi_hip(const BatchGemmJob* jobs, uint32_t n, const uint8_t* X,
                              const float* Sx, uint32_t cols, uint32_t nb, uint32_t x_ld,
                              uint32_t sx_ld, void* stream, bool preshuffled = false,
                              const char* aff_file = __builtin_FILE(),
                              uint32_t aff_line = __builtin_LINE());

// Fused narrow (nb <= 16) Shared-Expert Gate+Up preshuffled W8A8 GEMM + clamped SwiGLU +
// block-128 FP8 E4M3 quantization. Reads X/Sx once across Wg and Wu and emits token-major
// `out_q8` [nb][inter] and `out_qs` [nb][inter >> 7]. Returns false cleanly if unsupported
// (e.g. !preshuffled, nb == 0 || nb > 16, inter/hidden not multiples of 128, misaligned pointers,
// or null pointers).
bool batch_gemm_fp8_gu_swiglu_quant_hip(
    const void* Wg, const uint8_t* Swg, const void* Wu, const uint8_t* Swu,
    const uint8_t* X, const float* Sx, uint8_t* out_q8, float* out_qs,
    uint32_t inter, uint32_t hidden, uint32_t nb, float limit,
    uint32_t x_ld, uint32_t sx_ld, void* stream, bool preshuffled);

// Y[row][b] = sum_c W[row][c] * X[c][b], for b < nb. W is row-major in the container's own format;
// `quant` is AFF_BF16, AFF_FP8_E4M3 or AFF_F32. `S` is the FP8 tile-scale plane and is ignored
// otherwise. X and Y are dim-major with stride `nb`.
void batch_gemm_hip(uint32_t quant, const void* W, const uint8_t* S, const float* X, float* Y,
                    uint32_t rows, uint32_t cols, uint32_t nb, void* stream,
                    const char* aff_file = __builtin_FILE(),
                    uint32_t aff_line = __builtin_LINE());

// Active-column variant where X and Y stay dim-major at physical stride `nb` while only columns
// [0, n_live) hold active tokens and trailing columns [n_live, nb) in Y are zeroed.
void batch_gemm_live_hip(uint32_t quant, const void* W, const uint8_t* S, const float* X, float* Y,
                         uint32_t rows, uint32_t cols, uint32_t nb, uint32_t n_live, void* stream,
                         const char* aff_file = __builtin_FILE(),
                         uint32_t aff_line = __builtin_LINE());

// The same, with a bf16 activation. Not a precision trade: the f32 form has always truncated X to
// bf16 while staging it into LDS for the matrix core, so this hands the WMMA the identical operand
// and merely halves the bytes read to get there. False for an AFF_F32 weight, which takes a
// different kernel entirely.
bool batch_gemm_bf16x_hip(uint32_t quant, const void* W, const uint8_t* S, const uint16_t* X,
                          float* Y, uint32_t rows, uint32_t cols, uint32_t nb, void* stream,
                          const char* aff_file = __builtin_FILE(),
                          uint32_t aff_line = __builtin_LINE());

bool batch_gemm_bf16x_live_hip(uint32_t quant, const void* W, const uint8_t* S, const uint16_t* X,
                               float* Y, uint32_t rows, uint32_t cols, uint32_t nb,
                               uint32_t n_live, void* stream,
                               const char* aff_file = __builtin_FILE(),
                               uint32_t aff_line = __builtin_LINE());

// Quantise a dim-major f32 activation into the token-major E4M3 + per-(token, 128-column) scale
// that `batch_gemm_fp8_hip` consumes. `dim % 128 == 0`. This is a transpose as well as a quantise,
// so it goes through LDS; it exists as its own launch until it can be folded into the epilogue of
// whichever kernel produced `x`.
void batch_quant_fp8_hip(const float* x, uint8_t* out, float* scales, uint32_t dim, uint32_t nb,
                         uint32_t x_off, void* stream = nullptr);
// ...and the same with the dense SwiGLU as its source, which is `batch_swiglu_hip` followed by
// `batch_quant_fp8_hip` with the f32 intermediate deleted rather than written and read back. Same
// expression in the same order, so it is bit-identical to the pair. This is the one of prefill's
// six activations where the producer is elementwise over dim-major arenas and therefore folds; the
// rest need a reduction across a token and are rewrites into this kernel's tile shape, not folds.
void batch_swiglu_quant_fp8_hip(const float* g, const float* u, uint8_t* out, float* scales,
                                uint32_t dim, uint32_t nb, float limit, void* stream = nullptr);

// Quantise a token-major [nb][dim] f32 buffer directly into token-major E4M3 + per-(token,
// 128-column) scale without a transpose pass. Requires dim % 128 == 0. When n_live > 0, tokens
// tok >= n_live emit zeroed E4M3 0x00 bytes and scale 1.0f.
void batch_quant_tm_fp8_hip(const float* src, uint8_t* out, float* scales, uint32_t dim,
                            uint32_t nb, void* stream = nullptr, uint32_t n_live = 0,
                            uint32_t src_col0 = 0, uint32_t src_ld = 0);

// Permute an E4M3 weight into the order the WMMA fragment wants, once at load. This is
// vllm-radiance's shuffle_weight(w, (16,16)) and it is what `batch_gemm_fp8_hip` expects `W` to be
// in. `dst` is the same size as `src`; rows and cols must both be multiples of 16.
void preshuffle_fp8_hip(const uint8_t* src, uint8_t* dst, uint32_t rows, uint32_t cols,
                        void* stream);

// W8A8. Both operands are E4M3 and NOTHING is converted in the loop -- the weights come straight
// from the container and the activation straight from the pipeline.
//
//   W   PRESHUFFLED by preshuffle_fp8_hip, with `Sw` the UE8M0 plane, one byte per 128x128 tile
//       of the ORIGINAL row-major shape.
//   X   [nb][cols]   E4M3, TOKEN-major (not dim-major like the f32 buffers), with `Sx` one f32 per
//                    (token, 128-column block). Token-major is what makes staging a pure byte copy.
//   Y   [rows][nb]   f32, dim-major. The GEMM cannot compute its own output scale without a
//                    reduction across every M block, so it does not try; whichever elementwise op
//                    consumes Y next already reads a whole token vector and re-quantises for free.
//
// Requires cols % 128 == 0.
// `preshuffled` says which layout `W` is in. True is the vllm order that `preshuffle_fp8_hip`
// produces, read straight to registers with no LDS. False is the ORDINARY row-major weight, staged
// through the same `stage8` as the activation — possible only because both operands are [row][k]
// byte planes once the activation is fp8 and token-major, and the reason it matters is that the
// decode matvecs read the same bytes row-major and there is no VRAM for a second copy.
// `x_ld`/`sx_ld` are the row strides of `X` and `Sx`; 0 means "cols" and "ceil(cols/128)", i.e. the
// activation is exactly this GEMM's operand. They differ when one quantised buffer serves a whole
// sublayer and a grouped GEMM reads a `cols`-wide window of it at `x_off`.
//
// `nb <= 16` — the speculative-decode batch, DSPark's gamma+1 — takes a separate instantiation with
// one 16-wide token tile and a narrower M tile. `mw` forces the wave count of that instantiation
// (1, 2, 4 or 8) and exists for `bench/spec_batch.hip`; 0 lets `fp8_narrow_mw` pick and is what the
// engine passes. It is ignored for nb > 16.
void batch_gemm_fp8_hip(const uint8_t* W, const uint8_t* Sw, const uint8_t* X, const float* Sx,
                        float* Y, uint32_t rows, uint32_t cols, uint32_t nb, uint32_t x_off,
                        uint32_t w_row_off, void* stream, bool preshuffled = true,
                        uint32_t x_ld = 0, uint32_t sx_ld = 0, bool accum = false,
                        uint32_t mw = 0,
                        const char* aff_file = __builtin_FILE(),
                        uint32_t aff_line = __builtin_LINE(),
                        int cache_mode_override = -1);
uint32_t fp8_narrow_mw(uint32_t rows);

// Grouped form, for wo_a: Y[g*rank + r][b] = sum_c W[(g*rank+r)*group_dim + c] * X[g*group_dim+c][b].
// Requires rank % 128 == 0 for FP8 so each group starts on a scale-tile row.
void batch_gemm_grouped_hip(uint32_t quant, const void* W, const uint8_t* S, const void* X,
                            float* Y, uint32_t n_groups, uint32_t group_dim, uint32_t rank,
                            uint32_t nb, void* stream, bool x_bf16 = false,
                            const char* aff_file = __builtin_FILE(),
                            uint32_t aff_line = __builtin_LINE());

// Grouped W8A8 FP8 WMMA across all ng groups in one launch, folding per-32 UE8M0 activation
// scales (`Sx`: [ng][nb][group_dim >> 5]) with 128x128 UE8M0 weight scales (`Ws`).
void batch_gemm_fp8_grouped_b32_hip(const uint8_t* W, const uint8_t* Ws, const uint8_t* Xp,
                                    const uint8_t* Sx, float* Y, uint32_t ng, uint32_t rank,
                                    uint32_t group_dim, uint32_t nb, void* stream,
                                    bool preshuffled = true);
// Fused grouped W8A8 FP8 WMMA directly to per-(token, 128-row) E4M3 activations (`Q8`/`Qs`),
// skipping intermediate FP32 `woa_buf` write and standalone `batch_quant_fp8_hip`.
bool batch_gemm_fp8_grouped_b32_q8_hip(const uint8_t* W, const uint8_t* Ws, const uint8_t* Xp,
                                       const uint8_t* Sx, uint8_t* Q8, float* Qs, uint32_t ng,
                                       uint32_t rank, uint32_t group_dim, uint32_t nb,
                                       void* stream, bool preshuffled = true);
// Single-matrix W8A8 FP8 WMMA with per-32 UE8M0 activation scales (`Sx`: [nb][sx_ld]) folded
// every 2 K=16 WMMA steps (`b32`) and 128x128 UE8M0 weight scales (`S`). Supports strided raw
// MXFP8 token buffers (`x_ld`, `sx_ld`), `w_row_off`, and MXFP8 0xFF->0.0f / 0x00->subnormal
// scale decode.
void batch_gemm_fp8_b32_hip(const uint8_t* W, const uint8_t* S, const uint8_t* X, const uint8_t* Sx,
                            float* Y, uint32_t rows, uint32_t cols, uint32_t nb,
                            uint32_t w_row_off, uint32_t x_ld, uint32_t sx_ld, void* stream,
                            bool preshuffled = true, int cache_mode = -1);

// Pre-allocates the per-device Split-K scratch buffer (plus its 4 KiB arrival counter header) on
// the current device for `stream`, eliminating mid-run hipMalloc + hipDeviceSynchronize pauses.
// `batch_splitk_release_hip` unbinds the stream tag on teardown so another stream can reuse it.
bool batch_splitk_reserve_hip(size_t peak_floats, void* stream = nullptr);
uint64_t batch_splitk_epoch_hip();
void batch_splitk_release_hip(void* stream);

// ---- the elementwise half ---------------------------------------------------------------------
// All of these are one thread per token: dim-major storage puts consecutive tokens in consecutive
// addresses, so a thread walking `dim` for its own token reads a fully coalesced column each step
// and the per-token reductions need no cross-lane work at all.

// out[i][b] = x[i][b] * rsqrt(mean(x[.][b]^2) + eps) * w[i]. Exactly one of `w32`/`wbf16` may be
// non-null; both null means no weight.
void batch_rms_norm_hip(const float* x, const float* w32, const uint16_t* wbf16, float* out,
                        uint32_t n, uint32_t nb, float eps, void* stream);

// The same at a speculative block's width — one block a TOKEN rather than kBlkTok tokens a block,
// which is 16 workgroups instead of two — and emitting the E4M3 its consumer would otherwise need
// a whole launch to produce. Bit-identical. False if the shape does not fit, and then the caller
// must issue the pair.
bool batch_rms_norm_q8_hip(const float* x, const float* w32, const uint16_t* wbf16, float* out,
                           uint8_t* q8, float* qs, uint32_t n, uint32_t nb, float eps,
                           void* stream);

// Per-head RMS (no weight), the RoPE tail, and the dim-major -> token-major transpose the query
// path needs anyway, in two passes over `x` instead of five. `inv` is [n_head][nb] scratch for the
// per-head scale; `dst` is [nb][n_head*head_dim]. `x` is left UNSCALED — its only reader was this
// transpose. Position is pos0 + b, exact for prefill because a chunk is contiguous in position.
//
// False if the model's head_dim or n_rot is not a multiple of 64, which is the alignment the tile
// depends on. `dst` is bf16: its only consumer is the attention, which quantises Q to E4M3.
// `qrms` false (V4.1) skips the per-head RMS: `inv` is filled with 1.0 and only rope + transpose run.
bool batch_head_rms_rope_tr_hip(const float* x, uint16_t* dst, float* inv, uint32_t n_head,
                                uint32_t head_dim, uint32_t n_rot, uint32_t pos0, RopeDerived rope,
                                float eps, uint32_t nb, void* stream, bool qrms = true,
                                const uint32_t* pos_dev = nullptr);

// Direct E4M3 emission + RoPE tail + transpose [n_head * head_dim][nb] f32 -> [nb][n_head * head_dim]
// E4M3 with per-(token, head) scale [nb][n_head] when head_dim == 512 and (n_rot % 64) == 0.
bool batch_head_rope_q8_tr_hip(const float* x, uint8_t* dst_q8, float* dst_qs,
                               uint32_t n_head, uint32_t head_dim, uint32_t n_rot,
                               uint32_t pos0, RopeDerived rope, uint32_t nb, void* stream,
                               const uint32_t* pos_dev = nullptr);

// Learned RMS then the RoPE tail — the KV path.
void batch_rms_norm_rope_hip(const float* x, const float* w, float* out, uint32_t n, uint32_t n_rot,
                             uint32_t pos0, RopeDerived rope, float eps, uint32_t nb, void* stream);

// The same in place on a bf16 buffer — the attention output heads.
void batch_rope_tail_bf16_hip(uint16_t* x, uint32_t n_head, uint32_t head_dim, uint32_t n_rot,
                              uint32_t pos0, RopeDerived rope, float sin_sign, uint32_t nb,
                              void* stream);

// V4.1-1017: in-place block-32 ue8m0 E4M3 quantise-dequantise on attention output `o` before wo_a.
void batch_o_fp8_qdq_bf16_hip(uint16_t* x, uint32_t n_blocks32, uint32_t nb, void* stream);
void o_fp8_qdq_f32_hip(float* x, uint32_t n_blocks32, void* stream);

// Fused attn_out prep: transpose [nb][n] f32 -> [n][nb] bf16, inverse RoPE tail in LDS, and
// optional Wave32 E4M3 block-32 QDQ. Returns false when alignment preconditions are not met.
bool batch_attn_out_prep_hip(const float* src, uint16_t* dst, uint32_t n_head, uint32_t head_dim,
                             uint32_t n_rot, uint32_t pos0, RopeDerived rope, float sin_sign,
                             uint32_t nb, bool o_qdq, void* stream,
                             const uint32_t* pos_dev = nullptr);

// Direct E4M3 emission fused attn_out prep: reads [nb][ng * group_dim] f32, converts to BF16 in
// LDS, applies inverse RoPE tail when rope_dim > 0, quantises per-32 via o_fp8_qdq_wave32 UE8M0
// rules, and writes contiguous [ng][nb][group_dim] E4M3 + [ng][nb][group_dim >> 5] UE8M0.
bool batch_attn_out_prep_fp8_hip(const float* src, uint8_t* dst_q8, uint8_t* dst_sc,
                                 const float* cos_t, const float* sin_t, const uint32_t* pos,
                                 uint32_t ng, uint32_t group_dim, uint32_t head_dim,
                                 uint32_t rope_dim, uint32_t nb, void* stream);
bool batch_attn_out_prep_fp8_hip(const float* src, uint8_t* dst_q8, uint8_t* dst_sc,
                                 uint32_t ng, uint32_t group_dim, uint32_t head_dim,
                                 uint32_t rope_dim, uint32_t pos0, RopeDerived rope,
                                 float sin_sign, uint32_t nb, void* stream,
                                 const uint32_t* pos_dev = nullptr);

// Cross-module registry allowing StaticPlacement to reuse D.q8/D.qs when batch_hc_pre already
// quantised D.b_norm with matching geometry and AFF_HADAMARD_ROT == 0.
void norm_q8_publish(int dev_id, const float* src, const uint8_t* q8, const float* qs, uint32_t dim,
                     uint32_t nb);
void norm_q8_invalidate(int dev_id, const float* src);
void norm_q8_invalidate_dev(int dev_id);
bool norm_q8_lookup(int dev_id, const float* src, uint32_t dim, uint32_t nb, const uint8_t** q8,
                    const float** qs);

void batch_swiglu_hip(const float* g, const float* u, float* out, uint32_t n, uint32_t nb,
                      float limit, void* stream);

// dst[b][n] <- src[n][b], or the reverse. The only two places a batched buffer changes layout: the
// host expert dispatch and the compressor both want one token's vector contiguous.
// Up to four dim-major -> token-major transposes in one launch. The compressor issues exactly four
// back to back, and each as its own dispatch pays a full launch gap before the kernel even starts.
// Same arithmetic as batch_transpose_hip with to_token_major=1.
void batch_transpose_multi_hip(const float* const* src, float* const* dst, const uint32_t* n,
                               uint32_t n_jobs, uint32_t nb, void* stream);

void batch_transpose_hip(const float* src, float* dst, uint32_t n, uint32_t nb, int to_token_major,
                         void* stream);
// The same, rounding to bf16 on the way out.
void batch_transpose_bf16_hip(const float* src, uint16_t* dst, uint32_t n, uint32_t nb,
                              int to_token_major, void* stream);

// The same, times a constant. The indexer's per-token head weights carry a 1/sqrt(dim*heads) that
// the host used to apply in a loop over 64 floats a token; here it costs nothing at all.
void batch_scale_transpose_hip(const float* src, float* dst, uint32_t n, uint32_t nb,
                               int to_token_major, float scale, void* stream);

// dst[i*cap + k] <- src[i]: one decoded token's activation written into column `k` of a dim-major
// [n][cap] staging block, which is the layout batch_gemm_hip reads. This is the whole per-token
// cost of the deferred compressor -- 16 KiB of stores in place of a 20 MiB weight read.
void batch_stage_col_hip(const float* src, float* dst, uint32_t n, uint32_t cap, uint32_t k,
                         void* stream);

// ---- hyper-connections ------------------------------------------------------------------------
// Same arithmetic as hc_fused_kernel, one block per token instead of one block for the model.

void batch_hc_fused_hip(const uint16_t* hc, const float* mix, const float* scale, const float* base,
                        const float* nw, float* pre, float* post, float* comb, float* cur,
                        float* norm, uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t iters,
                        float hc_eps, float rms_eps, int has_control, void* stream,
                        const float* pre_in, uint8_t* q8 = nullptr, float* qs = nullptr);

// Dim chunks in the narrow form below, and therefore both its block count and the row count of the
// partial plane the caller has to own. Here rather than beside the kernels because the arena that
// holds `part` is sized in dense_gpu.hip.
constexpr uint32_t kHcnChunks = 32;
// Threads a block in that family; the norm kernel's block owns this many CONTIGUOUS dims, which is
// what lets it emit the E4M3 scale for the 128-column blocks it covers.
constexpr uint32_t kHcnThreads = 256;

// The same op at a speculative block's width, where the kernel above has nb*64 threads to cover the
// machine with and that is 1024. Parallel over `n_embd` instead, in four launches around a grid-wide
// reduction, with `part` a [kHcnChunks][nb] scratch plane. `nb` MUST be kNarrowTok.
//
// NOT bit-identical to batch_hc_fused_hip: the reduction is a tree rather than 64 serial stripes.
void batch_hc_fused_narrow_hip(const uint16_t* hc, const float* mix, const float* scale,
                               const float* base, const float* nw, float* pre, float* post,
                               float* comb, float* cur, float* norm, float* part, uint8_t* q8,
                               float* qs, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                               uint32_t iters, float hc_eps, float rms_eps, int has_control,
                               void* stream, const float* pre_in, uint32_t live = kNarrowTok);

// The same family at the END of the stream: gate the four lanes, sum them into one vector, rms_norm
// it against `nw`. No post gate, no Sinkhorn, and `mix` is [n_hc][nb] rather than the sublayer's
// [2*n_hc + n_hc^2][nb] — the head expands nothing. `nb` MUST be kNarrowTok; `part` is the same
// two-plane [2][kHcnChunks][nb] scratch batch_hc_fused_narrow_hip wants.
// `norm_tm`, when non-null, is the same result written token-major — `nb` contiguous n_embd-float
// vectors, which is the layout matvec_multix_hip reads and the dim-major plane is not.
void batch_hc_head_narrow_hip(const uint16_t* hc, const float* mix, const float* scale,
                              const float* base, const float* nw, float* cur, float* norm,
                              float* norm_tm, float* part, uint32_t n_embd, uint32_t n_hc,
                              uint32_t nb, float hc_eps, float rms_eps, void* stream, const float* pre_in);

// Norm-only helpers for pre-collapsed V4.1 AR+Expand+Collapse (`cur` and `part` already computed).
void batch_hc_norm_v41_only_hip(const float* cur, const float* mix, const float* scale,
                                const float* base, const float* nw, float* pre, float* post,
                                float* comb, float* norm, float* part, uint8_t* q8, float* qs,
                                uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t n_part,
                                uint32_t iters, float hc_eps, float rms_eps, void* stream,
                                uint32_t live = kNarrowTok);
void batch_hc_head_norm_only_hip(const float* cur, const float* nw, float* norm, float* norm_tm,
                                 float* part, uint32_t n_embd, uint32_t nb, uint32_t n_part,
                                 float rms_eps, void* stream);

// out_hc[dst][d][b] = block[d][b]*post[dst][b] + sum_src comb[dst + src*n_hc][b] * hc[src][d][b]
//
// `zero_block` leaves `block` zeroed on the way out. Both of these visit every element of the arena
// exactly once, so the sublayer accumulator's memset is theirs to absorb — see the kernel. The flag
// exists rather than being unconditional so the memset can be restored as a control; the two arms
// are bit-identical.
void batch_hc_expand_hip(uint16_t* out_hc, float* block, const uint16_t* hc,
                         const float* post,
                         const float* comb, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                         bool zero_block, void* stream, float* tap = nullptr, uint32_t b_lo = 0,
                         uint32_t n_keep = 0, uint32_t row0 = 0, uint32_t rows_cap = 0,
                         uint32_t row_stride = 0, uint32_t slot_off = 0);
void batch_hc_add_hip(float* dst, const float* src, uint64_t n, void* stream);
// The same into the bf16 lanes, for a layer with no hyper-connection control.
void batch_hc_add_bf16_hip(uint16_t* dst, float* src, uint64_t n, bool zero_src, void* stream);

// Every lane of the 4-wide hidden state starts as the token embedding. `emb` arrives token-major
// (the host dequantised it out of the container's bf16 table) and is transposed into place.
void batch_hc_seed_hip(const float* emb, uint16_t* hc, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                       void* stream);
// Direct BF16 embedding seed: takes token-major BF16 rows, zeroing columns >= n_live.
void batch_hc_seed_bf16_hip(const uint16_t* emb_bf16, uint16_t* hc, uint32_t n_embd,
                            uint32_t n_hc, uint32_t n_live, uint32_t nb, void* stream);
// Cached-noise DSpark BF16 seed + optional one-hot pre_prev initialization.
void batch_hc_seed_draft_bf16_hip(const uint16_t* row0_bf16, const uint16_t* noise_bf16,
                                  uint16_t* hc, float* pre_prev, uint32_t n_embd, uint32_t n_hc,
                                  uint32_t n_live, uint32_t nb, void* stream);

// Mapped-host POD staged once per DSpark draft step for zero-H2D-copy seeding and dyn-pos update.
struct DraftMappedStagePod {
  int32_t pos0;
  int32_t flat_win;
  int32_t flat_raw0;
  int32_t pad;
  uint16_t row0_bf16[8192];
};

// Direct mapped-host DSpark BF16 seed: reads `row0_bf16` directly from `d_stage` and, when
// `d_dyn_pos != nullptr`, copies `(pos0, flat_win, flat_raw0)` into `d_dyn_pos[0..2]` in the
// same launch.
void batch_hc_seed_draft_mapped_hip(const void* d_stage, const uint16_t* noise_bf16,
                                    uint16_t* hc, float* pre_prev, int32_t* d_dyn_pos,
                                    uint32_t n_embd, uint32_t n_hc, uint32_t n_live,
                                    uint32_t nb, void* stream);

// The hc lanes averaged — `h.mean(dim=2)`, which is what DSpark conditions its draft on — written
// TOKEN-MAJOR straight into the tap plane the draft's projection reads, so the value never leaves
// VRAM. `tap` is [rows_cap][row_stride] and this call fills one layer's `n_embd`-wide column at
// `slot_off`, for the `n_keep` tokens starting at `b_lo`, into rows `row0` upward.
void batch_hc_tap_hip(const uint16_t* hc, float* tap, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
                      uint32_t b_lo, uint32_t n_keep, uint32_t row0, uint32_t rows_cap,
                      uint32_t row_stride, uint32_t slot_off, void* stream);

// Per-token argmax over the head's [rows][nb] plane, one block a token — dim-major when a GEMM
// wrote it, token-major [nb][rows] when the multi-x matvec did. `out` is 2*nb floats: the band's
// best value in the first nb and `row0 +` its row in the second, so a caller with the matrix split
// across ranks compares two of these and never moves a logit.
//
// The row index goes back as a float on purpose — the vocabulary is 129280 and every integer below
// 2^24 is exact, so this stays one buffer and one copy instead of two of each.
void batch_argmax_hip(const float* y, float* out, uint32_t rows, uint32_t nb, uint32_t live,
                      uint32_t row0, void* stream, int y_token_major = 0);

// ONE step of DSpark's Markov correction: the bias, the add and the argmax, in a single launch.
//
//   logits[v] += dot(w2[v], w1[token])   for v in this card's band,   then argmax over the band.
//
// It is fused because it cannot be pipelined: step i's argmax IS step i+1's token, so the five
// steps of a block are serial and every launch between them is on the critical path. Splitting it
// into a gather, a GEMM and an argmax would be three launches and an 8.3 MB scratch for a value
// nothing reads — only the winner leaves.
//
// The chain is serial on the DEVICE, which is not the same as serial through the host, and it used
// to be both. `ids` is the chain itself, in device memory: `ids[0]` is the block's first token,
// step `col` reads `ids[col]` and the combine writes `ids[col+1]`. Nothing is a launch argument, so
// the host issues all five steps without ever learning what any of them chose.
//
// `w1` and `w2` are both [vocab][rank] bf16 and REPLICATED, so `row0`/`rows` slice w2 to whatever
// band the vocabulary head produced. Only column `col` of `logits` is read: dim-major [rows][nb]
// when a GEMM wrote it, token-major [nb][rows] when the multi-x matvec did — say which with
// `logits_token_major`. `best` is one uint64 of device scratch, owned by the caller and zeroed when
// `reset_best` is true; it holds this card's band's packed (value, ABSOLUTE row) maximum.
void markov_step_hip(const uint16_t* w1, const uint16_t* w2, const uint32_t* ids,
                     const float* logits, uint64_t* best, uint32_t rows, uint32_t row0,
                     uint32_t rank, uint32_t nb, uint32_t col, void* stream,
                     int logits_token_major = 0, bool reset_best = true, int w2_sharded = 0);

// FP8 g128 quantized `mtp_markov_w2` variant (`w2_fp8` local rows [rows][rank], `w2_scales`
// [rows][rank/128] bf16). Global tie-break still uses `row0 + r`.
void markov_step_fp8_g128_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                              const uint16_t* w2_scales, const uint32_t* ids,
                              const float* logits, uint64_t* best, uint32_t rows,
                              uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col,
                              void* stream, int logits_token_major = 0,
                              bool reset_best = true);

// Exact Cauchy-Schwarz row L2-norm precomputation & pruned Markov argmax steps (bit-identical).
void markov_w2_norm_bf16_hip(const uint16_t* w2, float* out_norm, uint32_t rows, uint32_t rank,
                             void* stream);
void markov_w2_norm_fp8_g128_hip(const uint8_t* w2_fp8, const uint16_t* w2_scales,
                                 float* out_norm, uint32_t rows, uint32_t rank, void* stream);
void markov_step_pruned_hip(const uint16_t* w1, const uint16_t* w2, const float* w2_norm,
                            const uint32_t* ids, const float* logits, const float* amx,
                            uint64_t* best, uint32_t rows, uint32_t row0, uint32_t rank,
                            uint32_t nb, uint32_t col, void* stream,
                            int logits_token_major = 0, bool reset_best = true);
void markov_step_pruned_fp8_g128_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                                     const uint16_t* w2_scales, const float* w2_norm,
                                     const uint32_t* ids, const float* logits, const float* amx,
                                     uint64_t* best, uint32_t rows, uint32_t row0, uint32_t rank,
                                     uint32_t nb, uint32_t col, void* stream,
                                     int logits_token_major = 0, bool reset_best = true);
// Stage one BF16 row of `w1` (`w1[token * rank .. +rank]`) into `out_row` via 1 wave32 WG.
void markov_stage_w1_row_hip(const uint16_t* w1, const uint32_t* ids, uint16_t* out_row,
                             uint32_t rank, uint32_t col, uint32_t first_id, int use_first_id,
                             void* stream);

// The cross-card half of one step: `own` is this card's packed key and `peers` the other cards',
// staged contiguously; the largest wins, which is the same "higher value, then lower id" the host
// used to apply after a readback per card. Writes the winner into `ids[col + 1]`, where the next
// step will read it. npeer == 0 is the identity.
void markov_combine_hip(const uint64_t* own, const uint64_t* peers, uint32_t npeer, uint32_t* ids,
                        uint32_t col, void* stream);

constexpr uint32_t kMarkovMaxPeers = 7;

struct MarkovP2PTargets {
  uint64_t* fg[kMarkovMaxPeers] = {};
  unsigned int* flag[kMarkovMaxPeers] = {};
};

// Fine-grained P2P push+spin Markov combine (eliminates per-step peer memcpy and event waits).
void markov_combine_p2p_hip(const uint64_t* own, const MarkovP2PTargets& targets,
                            const uint64_t* wait_fg, const unsigned int* wait_flag,
                            uint32_t* ids, uint32_t col, uint32_t tag,
                            uint32_t push_n, uint32_t wait_n, bool write_id, void* stream);

// The DSpark confidence head: one fp32 score a drafted token, from the block's UN-NORMED collapsed
// hidden (dim-major [n_embd][nb], the same plane `collapse_pre` leaves in b_cur) and the Markov
// embedding of the token that entered the step. `cw` is the [n_embd + rank] fp32 projection — the
// checkpoint stores it bf16, upcast at load, exactly as the reference casts hidden to fp32 before
// the Linear. `w1` is [vocab][rank] bf16 and replicated, so any card can serve the lookup; `ids[b]`
// is the token entering step b (ids[0] is the block's first token). One block a token, a tree
// reduce over n_embd + rank. Not bit-identical to the reference's fp32 matmul (tree vs serial), but
// this only ever drives a heuristic: the accept rule stays exact agreement with the target.
void dspark_confidence_hip(const float* cw, const uint16_t* w1, const float* hidden_dm,
                           const uint32_t* ids, float* out, uint32_t n, uint32_t n_embd,
                           uint32_t rank, uint32_t nb, void* stream);

// The same exchange for the TARGET's head: `own` and each of the `npeer` planes in `peers` are
// [2][nb] argmax planes (value at [t], absolute id at [nb + t]) and the winner per position lands
// in `ids[t]`. A card with no band of the vocabulary contributes no plane.
void batch_head_combine_hip(const float* own, const float* peers, uint32_t npeer, uint32_t* ids,
                            uint32_t n, uint32_t nb, void* stream);

// Gather one token's column out of a dim-major buffer into a contiguous vector, so the per-token
// attention kernel can consume it unchanged.
void batch_column_bf16_hip(const uint16_t* src, float* dst, uint32_t n, uint32_t nb, uint32_t b,
                           void* stream);
void batch_column_f32_hip(const float* src, float* dst, uint32_t n, uint32_t nb, uint32_t b,
                          void* stream);

// The router's top-k, on the device where the logits already are. One block per token.
//
// This is route_topk() and Model::force_resident()'s masked re-rank, transcribed. It has to be
// transcribed exactly rather than approximated: the selection is a DISCRETE choice over 256
// near-tied scores, so a different rounding does not perturb a number, it swaps a whole expert and
// with it 9 MB of weights. The two rules that are easy to lose are the tie-break (lower expert id
// wins) and that the aux-loss-free `bias` is added AFTER sqrtsoftplus and affects only WHICH
// experts win, never how much they contribute.
//
// `logits` is [n_expert][nb] dim-major, as the gate GEMM leaves it. `resident`, when non-null, is
// an [n_expert] byte mask and a zero excludes that expert from the selection entirely — the
// AFF_FORCE_RESIDENT measurement mode, and the only place the two implementations may diverge: if
// fewer than k experts are resident this emits what it found, where the host walks forward and
// duplicates. A layer that thin is not what the flag is for.
void router_topk_hip(const float* logits, const float* bias, const uint8_t* resident,
                     uint32_t* sel, float* wt, uint32_t* nsel, uint32_t n_expert, uint32_t nb,
                     uint32_t live, uint32_t k, int norm_topk_prob, float routed_scaling,
                     void* stream, float res_bias = 0.0f);

// BF16 router GEMM preloading each weight chunk once across live tokens
// (`AFF_ROUTER_PRELOAD_MT`, default ON; V2 LDS-staged 2-wave/CTA path gated by
// `AFF_ROUTER_PRELOAD_V2`, default OFF, supporting live in [1..16]; single-launch
// arrival-fused GEMM+topk gated by `AFF_ROUTER_FUSED_TOPK`, default ON).
bool router_preload_mt_enabled();
bool router_preload_v2_enabled();
bool router_fused_topk_enabled();
bool router_bf16_preload_logits_hip(const void* W, const float* X, float* Y,
                                    uint32_t n_expert, uint32_t n_embd, uint32_t nb,
                                    uint32_t live, void* stream);
bool router_bf16_fused_topk_hip(const void* W, const float* X, float* Y,
                                const float* bias, const uint8_t* resident,
                                uint32_t* sel, float* wt, uint32_t* nsel,
                                uint32_t* arrive, uint32_t n_expert, uint32_t n_embd,
                                uint32_t nb, uint32_t live, uint32_t k,
                                int norm_topk_prob, float routed_scaling,
                                void* stream, float res_bias = 0.0f);

// The WEIGHTING half of the router, for a selection somebody else already made.
//
// Hash-routed layers pick their experts from a table keyed on the token id rather than from the
// logits — but they still weight each contribution by the router's own probability, and that is a
// `router_w[e] . norm` dot per selected expert. On the host that is `live * k` of them, scalar bf16,
// single-threaded, with the card idle throughout — the single largest stall in prefill. The gate
// GEMM that feeds router_topk_kernel already produces every logit for the whole chunk in a fraction
// of the time, so this just gathers the chosen ones out of it.
//
// `logits` is [n_expert][nb] dim-major, as the gate GEMM leaves it. `sel`/`nsel` are the caller's
// selection, on device. Same sqrtsoftplus, same fp16 min-normal floor, same divide-then-scale and
// the same order as the host loop it replaces — only the dot product itself is computed
// differently, and it is computed by the same GEMM the non-hash layers have used all along.
void router_hash_wt_hip(const float* logits, const uint32_t* sel, const uint32_t* nsel, float* wt,
                        uint32_t nb, uint32_t live, uint32_t k, int norm_topk_prob,
                        float routed_scaling, void* stream);

// Group-128 symmetric int4 (with 9-point MSE clip search) for vocabulary head (`output`).
void quantize_bf16_to_w4_g128_hip(const uint16_t* src, uint8_t* w4, uint16_t* scales,
                                  uint32_t rows, uint32_t cols, void* stream);
bool matvec_w4_multix_hip(const uint8_t* w4, const uint16_t* scales, const float* x_tm,
                          float* out, uint32_t rows, uint32_t cols, uint32_t nt,
                          uint32_t out_col_stride, int out_token_major, void* stream);

// Group-128 per-(row, 128-col) E4M3 quantisation with BF16 scales for vocabulary head (`output`).
void quantize_bf16_to_fp8_g128_hip(const uint16_t* w_bf16, uint8_t* fp8_data,
                                    uint16_t* fp8_scales_bf16, uint32_t rows, uint32_t cols,
                                    uint32_t row_off, void* stream);
bool matvec_fp8_g128_multix_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                const float* const* x_ptrs, float* y, uint32_t rows,
                                uint32_t cols, uint32_t T, uint32_t y_stride,
                                bool out_token_major, void* stream);
bool matvec_fp8_g128_multix_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                const float* x_tm, float* y, uint32_t rows, uint32_t cols,
                                uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                void* stream);
bool matvec_fp8_g128_multix_bf16_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                     const float* x_tm, uint16_t* y, uint32_t rows, uint32_t cols,
                                     uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                     void* stream);
bool lmhead_fp8_g128_wmma_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                              const float* x_tm, float* y, uint32_t rows, uint32_t cols,
                              uint32_t nt, uint32_t out_col_stride, int out_token_major,
                              void* stream);
bool lmhead_fp8_g128_wmma_bf16_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                   const float* x_tm, uint16_t* y, uint32_t rows, uint32_t cols,
                                   uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                   void* stream);

// Load-time preshuffle of group-128 BF16 scales [rows][n_groups] -> [rows/16][n_groups][16]
// (paired with preshuffle_fp8_hip for weights) and zero-LDS/zero-barrier preshuffled LM-head
// kernels with pre-converted activations (W8A16 exact for target, FP8 WMMA for DSpark draft_head,
// and exact F32-X T=1 matvec).
void preshuffle_fp8_g128_scales_hip(const uint16_t* src, uint16_t* dst, uint32_t rows,
                                    uint32_t n_groups, void* stream);
bool lmhead_fp8_g128_ps_bf16_wmma_hip(const uint8_t* fp8_ps, const uint16_t* sc_ps,
                                      const float* x_tm, void* y, uint32_t rows, uint32_t cols,
                                      uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                      bool out_bf16, void* stream);
bool lmhead_fp8_g128_ps_fp8_wmma_hip(const uint8_t* fp8_ps, const uint16_t* sc_ps,
                                     const float* x_tm, void* y, uint32_t rows, uint32_t cols,
                                     uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                     bool out_bf16, void* stream);
bool matvec_fp8_g128_ps_f32x_hip(const uint8_t* fp8_ps, const uint16_t* sc_ps,
                                 const float* x_tm, void* y, uint32_t rows, uint32_t cols,
                                 uint32_t out_col_stride, int out_token_major, bool out_bf16,
                                 void* stream);
uint32_t lmhead_bf16_wmma_min_t_hip();

// Lossless 12.25-bit bf16x12 (32-elem K-block SoA + host CSR escapes) packing and bit-identical
// decode kernels.
void build_bf16x12_esc_host(const uint16_t* bf16_rows, uint32_t nrows, uint32_t cols,
                            std::vector<uint32_t>& esc_off, std::vector<uint16_t>& esc_col,
                            std::vector<uint16_t>& esc_val);
void pack_bf16x12_hip(const uint16_t* src_bf16, uint8_t* b12_sm, uint8_t* b12_exp4,
                      uint8_t* b12_mexp, uint32_t nrows, uint32_t cols, void* stream);
bool matvec_bf16x12_multix_hip(const uint8_t* b12_sm, const uint8_t* b12_exp4,
                               const uint8_t* b12_mexp, const uint32_t* esc_off,
                               const uint16_t* esc_col, const uint16_t* esc_val,
                               const float* x_tm, float* out, uint32_t rows, uint32_t cols,
                               uint32_t nt, uint32_t out_col_stride, int out_token_major,
                               void* stream);
void batch_gemm_bf16x12_hip(const uint8_t* b12_sm, const uint8_t* b12_exp4,
                            const uint8_t* b12_mexp, const uint32_t* esc_off,
                            const uint16_t* esc_col, const uint16_t* esc_val, const float* X,
                            float* Y, uint32_t rows, uint32_t cols, uint32_t nb,
                            uint32_t w_row_off, void* stream);

// Host-Pinned / UVA embed_tokens gather (Radiance 1c10454 / AFF_EMBED_HOST). Read-only loads.
void embed_tokens_gather_hip(const uint16_t* embed_table, const uint32_t* token_ids,
                            float* out_emb, uint32_t n_tokens, uint32_t n_embd, void* stream);

// Hyper-Connection kernel refresh (Radiance c896a87, 222cbe7, b0a58b5).
bool hc_fused_v2_enabled();
bool hc_chained_enabled();
uint32_t hc_chained_min_rows();

void batch_hc_read_fused_v2_hip(const uint16_t* h, const float* w, const void* downv,
                                long dld, const unsigned short* injw, unsigned short* dout,
                                unsigned short* inj, float* scaleout, const void* upv,
                                long uld, const unsigned short* dbuf, float* out_norm,
                                long rows, long n, int hc, long lr, long hrow, float eps,
                                void* stream, uint32_t* sync_counters = nullptr);

void batch_hc_chained_decode_hip(const uint16_t* h, const float* w, const void* downv,
                                 long dld, const void* upv, long uld, unsigned short* dout,
                                 float* out_norm, long rows, long n, int hc, long lr,
                                 void* stream, uint32_t* sync_counters = nullptr,
                                 bool force_chained = false);

} // namespace aff
