#include "gpu/dense_gpu.h"

#include "gpu/vmem.h"

#include "gpu/digest.h"
#include "gpu/sampler_gpu.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/attention_gpu.h"
#include "gpu/attn_flash.h"
#include "gpu/compressor_gpu.h"
#include "gpu/engram_gpu.h"
#include "gpu/indexer_gpu.h"
#include "gpu/batch_kernels.h"
#include "gpu/hip_common.h"
#include "gpu/wmma.h"
#include "gpu/device_math.h"
#include "gpu/tp_allreduce.h"
#include "gpu/keepalive.h"
#include "gpu/trace.h"
#include "engine/instrument.h"
#include "engine/route_trace.h"
#include "ui/log.h"
#include <hip/hip_fp16.h>

#include <string>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace aff {

void markov_step_first_hip(const uint16_t* w1, const uint16_t* w2, const uint32_t* ids,
                           const float* logits, uint64_t* best, uint32_t rows, uint32_t row0,
                           uint32_t rank, uint32_t nb, uint32_t col, uint32_t first_id,
                           int use_first_id, void* stream, int logits_token_major,
                           bool reset_best, int w2_sharded);
void markov_step_fp8_g128_first_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                                    const uint16_t* w2_scales, const uint32_t* ids,
                                    const float* logits, uint64_t* best, uint32_t rows,
                                    uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col,
                                    uint32_t first_id, int use_first_id, void* stream,
                                    int logits_token_major, bool reset_best);
void markov_step_pruned_first_hip(const uint16_t* w1, const uint16_t* w2, const float* w2_norm,
                                  const uint32_t* ids, const float* logits, const float* amx,
                                  uint64_t* best, uint32_t rows, uint32_t row0, uint32_t rank,
                                  uint32_t nb, uint32_t col, uint32_t first_id, int use_first_id,
                                  void* stream, int logits_token_major, bool reset_best);
void markov_step_pruned_fp8_g128_first_hip(const uint16_t* w1, const uint8_t* w2_fp8,
                                           const uint16_t* w2_scales, const float* w2_norm,
                                           const uint32_t* ids, const float* logits,
                                           const float* amx, uint64_t* best, uint32_t rows,
                                           uint32_t row0, uint32_t rank, uint32_t nb, uint32_t col,
                                           uint32_t first_id, int use_first_id, void* stream,
                                           int logits_token_major, bool reset_best);
void markov_combine_p2p_first_hip(uint64_t* own, const MarkovP2PTargets& targets,
                                  const uint64_t* wait_fg, const unsigned int* wait_flag,
                                  uint32_t* ids, uint32_t col, uint32_t tag, uint32_t push_n,
                                  uint32_t wait_n, bool write_id, bool clear_own,
                                  uint32_t first_id, bool write_first, void* stream,
                                  const uint16_t* w1 = nullptr, uint16_t* w1_stage = nullptr,
                                  uint32_t w1_rank = 0u);
void markov_combine_first_hip(uint64_t* own, const uint64_t* peers, uint32_t npeer,
                              uint32_t* ids, uint32_t col, uint32_t first_id, bool write_first,
                              void* stream, bool clear_own = false);
bool matvec_fp8_g128_multix_bf16_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                     const float* x_tm, uint16_t* y, uint32_t rows, uint32_t cols,
                                     uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                     void* stream);
bool lmhead_fp8_g128_wmma_bf16_hip(const uint8_t* fp8_data, const uint16_t* fp8_scales_bf16,
                                   const float* x_tm, uint16_t* y, uint32_t rows, uint32_t cols,
                                   uint32_t nt, uint32_t out_col_stride, int out_token_major,
                                   void* stream);
bool tp_ar_fp8_batch_hc_expand_live(TpContext& ctx, uint16_t* const out_hc[kTpMaxRanks],
                                    float* const block[kTpMaxRanks],
                                    const uint16_t* const hc[kTpMaxRanks],
                                    const float* const post[kTpMaxRanks],
                                    const float* const comb[kTpMaxRanks], uint32_t n_embd,
                                    uint32_t n_hc, uint32_t nb, uint32_t n_live,
                                    bool has_control, int zb);
bool kv_norm_commit_batch_dynpos_hip(KvDtype d, const float* latent, const float* nw, float eps,
                                     uint32_t nb, uint32_t b0, uint32_t n, uint8_t* raw,
                                     const uint32_t* pos_dev, uint32_t ring, uint32_t width,
                                     uint32_t n_rot, float freq_scale, float theta_scale,
                                     float ext_factor, float lo, float hi, void* stream);
void mqa_attend_flash_dynpos_hip(const void* q, const void* raw, const void* comp,
                                 const uint8_t* allowed, const uint32_t* n_comp_v,
                                 uint32_t n_comp1, const float* sinks, float* out, uint32_t b0,
                                 uint32_t n, uint32_t nb, uint32_t pos0, uint32_t sliding,
                                 uint32_t ring, uint32_t max_comp, uint32_t n_head, float scale,
                                 void* stream, bool q_bf16, const FlashSplit* split,
                                 uint32_t n_comp_hint, const uint32_t* adm, uint32_t adm_stride,
                                 uint32_t raw_floor, const float* q_scales, uint32_t flat_win,
                                 uint32_t flat_raw0, const uint32_t* dyn_draft);

// Largest index_topk the attention gather serves. Above it the top-k keeps the mask alone and
// attention walks every candidate row.
constexpr uint32_t kAdmCap = 512;

// Repetition window staged for the device penalty. 256 ids is four times the longest window any
// shipped recipe uses, and it is six vector loads once a block — the cap exists so the stack of
// the dedup loop in batch_head_sample is bounded, not because the transfer matters.
constexpr uint32_t kPenaltyCap = 256;

namespace {

struct SmpCtrlBuf {
  uint32_t query[kNarrowTok];
  float u[2u * kNarrowTok];
  uint32_t tail[2u * kPenaltyCap];
};
// FP8 carries one UE8M0 scale per 128x128 tile picked by row, so every shard split must land on a
// tile boundary or a shard reads another's scales. Every dense tensor here divides cleanly at 128.
constexpr uint64_t kRowAlign = 128;

// ---- the small ops -----------------------------------------------------------------------------
//
// None of these move meaningful bytes. They are on device because they sat BETWEEN GPU matvecs on
// the host and each forced the activation back across the bus — ~730 round trips a token.

// yarn_ramp_d and rope_pair: gpu/device_math.h, one definition for every caller on device.

template <typename T>
__global__ __launch_bounds__(256) void slice_tail_pack_kernel(const T* __restrict__ src,
                                                              T* __restrict__ dst,
                                                              uint32_t rows, uint32_t old_nb,
                                                              uint32_t new_nb, uint32_t off,
                                                              uint32_t keep) {
  const uint32_t row = blockIdx.y;
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || col >= new_nb) return;
  dst[(size_t)row * new_nb + col] =
      (col < keep) ? src[(size_t)row * old_nb + off + col] : T(0);
}

__global__ __launch_bounds__(256) void batch_gather_embed_bf16_kernel(
    const uint16_t* __restrict__ embed_uva, uint64_t embed_elems,
    const uint32_t* __restrict__ ids, uint16_t* __restrict__ dst_bf16,
    uint32_t n_live, uint32_t n_embd) {
  const uint32_t b = blockIdx.y;
  const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t pairs = n_embd >> 1;
  if (b >= n_live || p >= pairs) return;
  const uint32_t tok = ids[b];
  const uint64_t base = (uint64_t)tok * n_embd;
  uint32_t v = 0u;
  if (base + n_embd <= embed_elems) {
    v = reinterpret_cast<const uint32_t*>(embed_uva + base)[p];
  }
  reinterpret_cast<uint32_t*>(dst_bf16 + (size_t)b * n_embd)[p] = v;
}

__global__ __launch_bounds__(256) void last_tok_collapse_kernel(
    const uint16_t* __restrict__ b_hc, const float* __restrict__ pre_in,
    const float* __restrict__ mix, const float* __restrict__ scale,
    const float* __restrict__ base, const float* __restrict__ nw,
    float* __restrict__ out, uint32_t n_embd, uint32_t n_hc, uint32_t nb,
    uint32_t tok_idx, float hc_eps, float rms_eps) {
  __shared__ float s_pre[8];
  __shared__ float red[8];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  if (pre_in) {
    if (tid < n_hc) s_pre[tid] = pre_in[(size_t)tid * nb + tok_idx];
  } else {
    float acc_hc = 0.0f;
    for (uint32_t h = 0u; h < n_hc; ++h) {
      const uint16_t* row = b_hc + (size_t)h * n_embd * nb + tok_idx;
      for (uint32_t d = tid; d < n_embd; d += blockDim.x) {
        const float v = wmma::bf16_to_f32(row[(size_t)d * nb]);
        acc_hc += v * v;
      }
    }
    acc_hc = aff::wave_reduce_add_dpp(acc_hc);
    if (lane == 0u) red[warp] = acc_hc;
    aff::lds_barrier();
    if (tid == 0u) {
      float tot = 0.0f;
      for (uint32_t w = 0u; w < 8u; ++w) tot += red[w];
      red[0] = rsqrtf(tot / (float)((uint64_t)n_embd * n_hc) + rms_eps);
    }
    aff::lds_barrier();
    if (tid < n_hc) {
      const float z = mix[tid] * red[0] * scale[0] + base[tid];
      s_pre[tid] = 1.0f / (1.0f + __expf(-z)) + hc_eps;
    }
  }
  aff::lds_barrier();
  float acc = 0.0f;
  for (uint32_t d = tid; d < n_embd; d += blockDim.x) {
    float o = 0.0f;
    for (uint32_t h = 0u; h < n_hc; ++h) {
      const float v = wmma::bf16_to_f32(b_hc[((size_t)h * n_embd + d) * nb + tok_idx]);
      o += v * s_pre[h];
    }
    out[d] = o;
    acc += o * o;
  }
  acc = aff::wave_reduce_add_dpp(acc);
  if (lane == 0u) red[warp] = acc;
  aff::lds_barrier();
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) tot += red[w];
    red[0] = rsqrtf(tot / (float)n_embd + rms_eps);
  }
  aff::lds_barrier();
  const float inv = red[0];
  for (uint32_t d = tid; d < n_embd; d += blockDim.x) {
    out[d] = out[d] * inv * (nw ? nw[d] : 1.0f);
  }
}

__global__ __launch_bounds__(256) void rope_tail_kernel(float* __restrict__ x, uint32_t n_head,
                                                        uint32_t head_dim, uint32_t n_rot,
                                                        uint32_t pos, float freq_scale,
                                                        float theta_scale, float ext_factor,
                                                        float lo, float hi, float sin_sign) {
  const uint32_t pairs = n_rot / 2;
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_head * pairs) return;
  const uint32_t h = t / pairs, k = t % pairs;
  rope_pair(x + (size_t)h * head_dim + (head_dim - n_rot), k, pos, freq_scale, theta_scale,
            ext_factor, lo, hi, sin_sign);
}

// A norm and the RoPE tail after it are two dispatches over at most 32 KiB, and a dispatch costs
// about what 12 MB of weights do. Fused: they are separated only by a barrier the block has anyway.
__global__ __launch_bounds__(128) void head_rms_rope_kernel(float* __restrict__ x,
                                                            uint32_t head_dim, float eps,
                                                            uint32_t n_rot, uint32_t pos,
                                                            float freq_scale, float theta_scale,
                                                            float ext_factor, float lo, float hi,
                                                            float sin_sign, int qrms) {
  __shared__ float red[32];
  float* p = x + (size_t)blockIdx.x * head_dim;
  const uint32_t tid = threadIdx.x, nt = blockDim.x;
  float acc = 0.0f;
  for (uint32_t i = tid; i < head_dim; i += nt) { const float v = p[i]; acc += v * v; }
  const uint32_t lane = tid & 31, warp = tid >> 5;
  acc = aff::wave_reduce_add_dpp(acc);
  if (lane == 0) red[warp] = acc;
  aff::lds_barrier();
  if (tid == 0) {
    float t = 0.0f;
    for (uint32_t w = 0; w < (nt + 31) / 32; ++w) t += red[w];
    red[0] = rsqrtf(t / (float)head_dim + eps);
  }
  aff::lds_barrier();
  const float inv = qrms ? red[0] : 1.0f;             // V4.1 has no q RMS: rope only
  for (uint32_t i = tid; i < head_dim; i += nt) p[i] = p[i] * inv;
  __syncthreads();                                   // the scaled values, before they are rotated
  for (uint32_t k = tid; k < n_rot / 2; k += nt)
    rope_pair(p + (head_dim - n_rot), k, pos, freq_scale, theta_scale, ext_factor, lo, hi,
              sin_sign);
}

__global__ __launch_bounds__(256) void rms_norm_rope_kernel(const float* __restrict__ x,
                                                            const float* __restrict__ w,
                                                            float* __restrict__ out, uint32_t n,
                                                            float eps, uint32_t n_rot, uint32_t pos,
                                                            float freq_scale, float theta_scale,
                                                            float ext_factor, float lo, float hi,
                                                            float sin_sign) {
  __shared__ float red[32];
  const uint32_t tid = threadIdx.x, nt = blockDim.x;
  float acc = 0.0f;
  for (uint32_t i = tid; i < n; i += nt) { const float v = x[i]; acc += v * v; }
  const uint32_t lane = tid & 31, warp = tid >> 5;
  acc = aff::wave_reduce_add_dpp(acc);
  if (lane == 0) red[warp] = acc;
  aff::lds_barrier();
  if (tid == 0) {
    float t = 0.0f;
    for (uint32_t k = 0; k < (nt + 31) / 32; ++k) t += red[k];
    red[0] = rsqrtf(t / (float)n + eps);
  }
  aff::lds_barrier();
  const float inv = red[0];
  for (uint32_t i = tid; i < n; i += nt) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
  __syncthreads();
  for (uint32_t k = tid; k < n_rot / 2; k += nt)
    rope_pair(out + (n - n_rot), k, pos, freq_scale, theta_scale, ext_factor, lo, hi, sin_sign);
}

__global__ __launch_bounds__(1) void aff_signal_drain_kernel(
    unsigned long long* __restrict__ d_seq, unsigned long long val) {
  __threadfence_system();
  __hip_atomic_store(d_seq, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ __launch_bounds__(256) void seed_pre_identity_kernel(
    float* __restrict__ pre, uint32_t n_hc, uint32_t n) {
  const uint32_t total = n_hc * n;
  for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += gridDim.x * blockDim.x) {
    pre[idx] = (idx < n) ? 1.0f : 0.0f;
  }
}

__global__ __launch_bounds__(64) void p2p_push_bytes_flag_kernel(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst_peer,
    uint32_t n_u32, unsigned long long* __restrict__ peer_flag,
    unsigned long long* __restrict__ local_seq, unsigned long long eager_tag) {
  const uint32_t tid = threadIdx.x;
  if ((n_u32 & 3u) == 0u &&
      (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_peer)) & 15u) == 0u)) {
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst_peer);
    const uint32_t n4 = n_u32 >> 2;
    for (uint32_t i = tid; i < n4; i += blockDim.x) d4[i] = s4[i];
  } else {
    for (uint32_t i = tid; i < n_u32; i += blockDim.x) dst_peer[i] = src[i];
  }
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  if (tid == 0u && peer_flag) {
    unsigned long long tag = eager_tag;
    if (!tag && local_seq) {
      tag = *local_seq + 1ull;
      *local_seq = tag;
    }
    __hip_atomic_store(peer_flag, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

__global__ __launch_bounds__(1) void p2p_wait_flags_kernel(
    const unsigned long long* __restrict__ peer_flags, uint32_t wait_n,
    unsigned long long* __restrict__ local_seq, unsigned long long eager_tag) {
  if (threadIdx.x != 0u || !wait_n) return;
  unsigned long long want = eager_tag;
  if (!want && local_seq) {
    want = *local_seq + 1ull;
    *local_seq = want;
  }
  unsigned long long z = 0;
#ifdef __HIP_DEVICE_COMPILE__
  const unsigned long long t0 = wall_clock64();
#endif
  for (uint32_t i = 0u; i < wait_n; ++i) {
    if (__hip_atomic_load(&peer_flags[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) >= want) {
      continue;
    }
    do {
#ifdef __HIP_DEVICE_COMPILE__
      if (z > 1ull) __builtin_amdgcn_s_sleep(1);
      if ((++z & 63u) == 0u && (wall_clock64() - t0 > 200000000ull)) break;
#else
      if (++z > (1ull << 26)) break;
#endif
    } while (__hip_atomic_load(&peer_flags[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < want);
  }
#ifdef __HIP_DEVICE_COMPILE__
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
  std::atomic_thread_fence(std::memory_order_acquire);
#endif
}

__global__ __launch_bounds__(1) void set_draft_dyn_pos_kernel(
    uint32_t* __restrict__ dst, uint32_t pos0, uint32_t flat_win, uint32_t flat_raw0) {
  if (threadIdx.x == 0u) {
    dst[0] = pos0;
    dst[1] = flat_win;
    dst[2] = flat_raw0;
    dst[3] = 0u;
  }
}

__global__ __launch_bounds__(256) void copy_u32_local_kernel(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, uint32_t n_u32) {
  const uint32_t tid = threadIdx.x;
  if ((n_u32 & 3u) == 0u &&
      (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    const uint32_t n4 = n_u32 >> 2;
    for (uint32_t i = tid; i < n4; i += blockDim.x) d4[i] = s4[i];
  } else {
    for (uint32_t i = tid; i < n_u32; i += blockDim.x) dst[i] = src[i];
  }
}

__global__ __launch_bounds__(256) void p2p_push_2buf_flag_kernel(
    const uint32_t* __restrict__ src1, uint32_t* __restrict__ dst1_peer, uint32_t n1_u32,
    const uint32_t* __restrict__ src2, uint32_t* __restrict__ dst2_peer, uint32_t n2_u32,
    unsigned long long* __restrict__ peer_flag, unsigned long long* __restrict__ local_seq) {
  const uint32_t tid = threadIdx.x;
  auto copy_region = [&](const uint32_t* s, uint32_t* d, uint32_t n_u32) {
    if (!n_u32 || !s || !d) return;
    if ((n_u32 & 3u) == 0u &&
        (((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 15u) == 0u)) {
      const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(s);
      uint4* __restrict__ d4 = reinterpret_cast<uint4*>(d);
      const uint32_t n4 = n_u32 >> 2;
      for (uint32_t i = tid; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
      for (uint32_t i = tid; i < n_u32; i += blockDim.x) d[i] = s[i];
    }
  };
  copy_region(src1, dst1_peer, n1_u32);
  copy_region(src2, dst2_peer, n2_u32);
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  if (tid == 0u && peer_flag) {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#endif
    unsigned long long tag = *local_seq + 1ull;
    *local_seq = tag;
    __hip_atomic_store(peer_flag, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

}

template <typename DevT>
inline void aff_drain_stream_at(DevT& D, aff::BlockSite site) {
  const bool direct_site =
      (site == aff::BlockSite::HeadSample || site == aff::BlockSite::Head ||
       site == aff::BlockSite::DraftHead || site == aff::BlockSite::HcRead);
  auto run_drain = [&]() {
    if (direct_site && aff::aff_direct_signal_drain_enabled() &&
        D.h_drain_seq && D.d_drain_seq && !aff::trace::g_capturing) {
      (void)aff::aff_set_device(D.id);
      hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(D.stream, &cs) == hipSuccess &&
          cs == hipStreamCaptureStatusNone) {
        const uint64_t seq = ++D.drain_seq_next;
        hipLaunchKernelGGL(
            aff_signal_drain_kernel, dim3(1), dim3(1), 0, D.stream,
            reinterpret_cast<unsigned long long*>(D.d_drain_seq),
            static_cast<unsigned long long>(seq));
        AFF_HIP_LAUNCH_CHECK();
        if (__atomic_load_n(D.h_drain_seq, __ATOMIC_ACQUIRE) < seq) {
          const auto t0 = std::chrono::steady_clock::now();
          uint32_t iter = 0;
          for (;;) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            if (__atomic_load_n(D.h_drain_seq, __ATOMIC_ACQUIRE) >= seq) break;
            if ((++iter & 63u) == 0u) {
              const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count();
              if (elapsed_ns >= 150000ll) {
                if (D.hot_sync && aff::aff_hip_spin_sync_mode() == 1u) {
                  aff::aff_stream_sync_hot(D.stream, D.ev_hot_sync);
                } else {
                  AFF_HIP_CHECK(hipStreamSynchronize(D.stream));
                }
                break;
              }
            }
          }
        }
        AFF_HIP_CHECK(hipGetLastError());
        ++D.drained;
        return;
      }
    }
    (void)aff::aff_set_device(D.id);
    if (D.hot_sync && aff::aff_hip_spin_sync_mode() == 1u) {
      aff::aff_stream_sync_hot(D.stream, D.ev_hot_sync);
    } else {
      AFF_HIP_CHECK(hipStreamSynchronize(D.stream));
    }
    AFF_HIP_CHECK(hipGetLastError());
    ++D.drained;
  };
  if (aff::block_timed()) {
    const auto _d0 = std::chrono::steady_clock::now();
    run_drain();
    aff::block_record(site, (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - _d0)
                                .count());
  } else {
    run_drain();
  }
}

// Every full drain of a device stream bumps a counter, so code that only needs "did an async copy
// issued before now certainly land?" can answer it without synchronising again.
//
// Timed, because a phase counter cannot otherwise tell work from wait — a label naming host work can
// be almost entirely this drain. The clock pair runs under AFF_BLOCK or AFF_PROFILE.
//
// It must honour BOTH variables, like every other AFF_BLOCK_AT site. Gating a drain on AFF_PROFILE
// alone makes the table blind in both directions at once: `AFF_BLOCK=1` measures the shipped path
// and would report no drains at all, while `AFF_PROFILE=1` turns the hybrid census on, which walks
// the host's copy of the selection and so forces the very readback the table exists to show the
// absence of.
//
// TAGGED BY SITE, not just counted. A single aggregate is what lets a drain hide inside a phase
// named for host work; the per-site table in engine/instrument.h is the fix, and the target for
// each row is zero rather than "small in sum". See the second half of that header.
#define AFF_DRAIN_AT(D, SITE) aff_drain_stream_at((D), (SITE))

// Untagged sites still count, into `Other`. Widening the instrument must never shrink the total it
// is meant to widen, so there is no untracked spelling of a drain.
#define AFF_DRAIN(D) AFF_DRAIN_AT(D, aff::BlockSite::Other)

// ---- A PINNED STAGING RING, AND WHY EVERY H2D OFF THE HOT PATH NEEDS ONE --------------------------
//
// A host buffer that feeds `hipMemcpyAsync` is read by the DMA at some point AFTER the call returns.
// While a drain followed the copy that was invisible, because the drain guaranteed the transfer had
// landed before anything could overwrite the source. Take the drain away and every such buffer
// becomes a race whose symptom is not a crash: it is fluent text with a different hash, because the
// value that arrived was the NEXT layer's.
//
// The two wrong fixes, both of which this file has held at some point:
//
//   * pageable source. The driver then stages synchronously, which is correct and is a hidden host
//     stall — the very thing being removed, wearing a name no counter reads.
//   * one pinned slot with an event. Correct, and it reintroduces the stall exactly: in the steady
//     state the host IS ahead, so the wait binds on every call and pins the host back to one call of
//     lookahead, which is the drain again with extra steps.
//
// So: N slots, each with the event of the transfer that last read it. Deeper than the host's
// lookahead and it never binds; `slot()` waits only if it has wrapped onto a transfer still pending,
// and that wait is counted at the caller's site so the depth is checked by the instrument rather
// than by whoever picked the number.
// ---- HOW DEEP, AND WHY IT IS A BYTE BUDGET AND NOT A SLOT COUNT ----------------------------------
//
// Depth only has to exceed the host's lookahead, which is counted in CALLS of the site that owns the
// ring. A per-layer site needs tens; a per-block site needs a handful. But the stride is set by the
// widest chunk the engine will ever hand it, and for anything token-major that is a prefill chunk —
// 1408 x 16384 f32 is 92 MiB a slot, so a fixed 64 slots would ask for 5.9 GiB of PINNED memory.
//
// That is not merely large, it is the most expensive memory in the engine. Pinned pages come out of
// the same host RAM the expert pool is sized from, and a MiB not in the pool is an expert nearer the
// SSD tier. So a ring is given a BYTE budget and takes
// as many slots as fit, at least one. A site whose stride is small gets the depth it wants for free;
// a site handed a prefill-width chunk gets one slot and waits, which is correct, is confined to a
// path that is not the one being freed, and is visible in the table rather than silent.
struct StageRing {
  static constexpr uint32_t kMaxSlots = 64;
  uint8_t* host = nullptr;                  // pinned, slots * stride bytes
  hipEvent_t ev[kMaxSlots] = {};
  uint32_t next = 0;
  uint32_t slots = 0;
  size_t stride = 0;                        // bytes a slot

  // ---- WHY THIS IS `fit` AND NOT `alloc` --------------------------------------------------------
  //
  // The stride a site needs is a function of the CALL, not of the arena, and the two differ by two
  // orders of magnitude on the same site: `batch_begin` stages 1408 x 4096 f32 = 23 MiB for a
  // prefill chunk and 16 x 4096 = 256 KiB for a decode block. Size the ring from the arena and
  // decode inherits a one-slot ring that binds every block — the drain again, wearing a ring's name.
  // Size it from decode and prefill does not fit at all.
  //
  // So the ring follows the width, and reallocates when the width moves out of its range. The
  // hysteresis is what keeps that from thrashing: a stride is kept while it is big enough and not
  // wastefully big, so the prefill -> decode transition pays one realloc and the steady state pays
  // none. `nb` is constant within a phase, which is what makes this a transition cost and not a
  // per-call one.
  bool fit(size_t bytes_per_slot, size_t budget_bytes, int dev_id = -1) {
    if (!bytes_per_slot) return false;
    if (ready() && stride >= bytes_per_slot &&
        (stride <= (2u << 20) || stride <= 4 * bytes_per_slot))
      return true;
    if (dev_id >= 0) (void)aff_set_device_force(dev_id);
    // Every outstanding transfer is reading the memory about to be freed. This is the one place the
    // ring blocks by design, and it is a phase change rather than a call.
    for (uint32_t i = 0; i < slots; ++i) {
      if (ev[i] && hipEventSynchronize(ev[i]) != hipSuccess) {
        if (hipDeviceSynchronize() != hipSuccess) return false;
        break;
      }
    }
    free();
    size_t n = budget_bytes / bytes_per_slot;
    if (n < 1) n = 1;
    if (n > kMaxSlots) n = kMaxSlots;
    if (hipHostMalloc((void**)&host, n * bytes_per_slot) != hipSuccess) { host = nullptr; return false; }
    stride = bytes_per_slot;
    slots = (uint32_t)n;
    next = 0;
    for (uint32_t i = 0; i < slots; ++i)
      if (hipEventCreateWithFlags(&ev[i], hipEventDisableTiming) != hipSuccess) { free(); return false; }
    return true;
  }
  void free() {
    if (host) { (void)hipHostFree(host); host = nullptr; }
    for (hipEvent_t& e : ev) if (e) { (void)hipEventDestroy(e); e = nullptr; }
    stride = 0; next = 0; slots = 0;
  }
  bool ready() const { return host != nullptr && slots != 0; }

  // Claim the next slot. Returns its pinned address; `s` receives the index so the caller can record
  // against it after issuing the copy. The wait is the caller's to wrap in AFF_BLOCK_AT: a ring that
  // is too shallow has to show up under the site that owns it, not under a shared one.
  uint8_t* claim(uint32_t* s) {
    const uint32_t i = next;
    next = (i + 1) % slots;
    if (s) *s = i;
    return host + (size_t)i * stride;
  }
  hipError_t wait(uint32_t s) { return ev[s] ? hipEventSynchronize(ev[s]) : hipSuccess; }
  hipError_t done(uint32_t s, hipStream_t st) { return hipEventRecord(ev[s], st); }
};

// Shared portable pinned ring across all ranks so multi-GPU Engram staging copies host rows once
// and every rank's H2D DMA reads from the same pinned slot.
struct SharedStageRing {
  static constexpr uint32_t kMaxSlots = StageRing::kMaxSlots;
  std::mutex mu;
  uint8_t* host = nullptr;
  hipEvent_t ev[kMaxSlots][kMaxRanks] = {};
  uint32_t next = 0;
  uint32_t slots = 0;
  size_t stride = 0;
  size_t ranks = 0;

  template <typename DevVec>
  bool fit(size_t bytes_per_slot, size_t budget_bytes, const DevVec& devs) {
    if (!bytes_per_slot || devs.empty() || devs.size() > kMaxRanks) return false;
    if (ready() && ranks == devs.size() && stride >= bytes_per_slot &&
        (stride <= (2u << 20) || stride <= 4 * bytes_per_slot))
      return true;
    for (uint32_t i = 0; i < slots; ++i) {
      for (size_t d = 0; d < ranks; ++d) {
        if (ev[i][d]) {
          (void)aff_set_device_force(devs[d].id);
          if (hipEventSynchronize(ev[i][d]) != hipSuccess) {
            (void)hipDeviceSynchronize();
            break;
          }
        }
      }
    }
    free(devs);
    size_t n = budget_bytes / bytes_per_slot;
    if (n < 1) n = 1;
    if (n > kMaxSlots) n = kMaxSlots;
    if (hipHostMalloc((void**)&host, n * bytes_per_slot, hipHostMallocPortable) != hipSuccess) {
      host = nullptr;
      return false;
    }
    stride = bytes_per_slot;
    slots = (uint32_t)n;
    ranks = devs.size();
    next = 0;
    for (size_t d = 0; d < ranks; ++d) {
      if (aff_set_device_force(devs[d].id) != hipSuccess) { free(devs); return false; }
      for (uint32_t i = 0; i < slots; ++i) {
        if (hipEventCreateWithFlags(&ev[i][d], hipEventDisableTiming) != hipSuccess) {
          free(devs);
          return false;
        }
      }
    }
    return true;
  }
  template <typename DevVec>
  void free(const DevVec& devs) {
    if (host) { (void)hipHostFree(host); host = nullptr; }
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
      for (size_t d = 0; d < kMaxRanks; ++d) {
        if (ev[i][d]) {
          if (d < devs.size()) (void)aff_set_device_force(devs[d].id);
          (void)hipEventDestroy(ev[i][d]);
          ev[i][d] = nullptr;
        }
      }
    }
    stride = 0; next = 0; slots = 0; ranks = 0;
  }
  bool ready() const { return host != nullptr && slots != 0; }
  uint8_t* claim(uint32_t* s) {
    const uint32_t i = next;
    next = (i + 1) % slots;
    if (s) *s = i;
    return host + (size_t)i * stride;
  }
  hipError_t wait(uint32_t s) {
    for (size_t d = 0; d < ranks; ++d) {
      if (ev[s][d]) {
        const hipError_t e = hipEventSynchronize(ev[s][d]);
        if (e != hipSuccess) return e;
      }
    }
    return hipSuccess;
  }
  hipError_t done(uint32_t s, size_t d, hipStream_t st) { return hipEventRecord(ev[s][d], st); }
};

// ---- THE RING BUDGETS, AND WHY THEY ARE SMALL ----------------------------------------------------
//
// These are PINNED pages, and pinned pages come out of the same host RAM the expert pool is sized
// from, so a ring is priced in EXPERTS: at ~4.3 MiB a shard, 16 MiB of ring is about four of them.
// That is the right frame for choosing these, and the reason neither number is larger. A ring only
// has to out-run the host's lookahead, and the host's lookahead is a handful of blocks. Converting
// ring bytes into decode time needs the VRAM-to-decode rate, which FLATTENS as the hit rate rises —
// do not treat it as a constant when re-deriving these.
constexpr size_t kRingPlaneBudget = 16u << 20;   // strides that scale with tokens x n_embd
constexpr size_t kEngRingBudget   = 128u << 20;  // 2x 8192-tok Engram layers (~49.5 MiB each) for direct pinned gather without host memcpy
constexpr size_t kRingCountBudget =  4u << 20;   // strides that scale with tokens alone

// Headroom kept free when an allocation is sized against hipMemGetInfo. The driver's own working
// set grows with what we allocate, so a request that exactly fits the reported free figure fails
// later rather than here. Fixed rather than a fraction of the card, because what it covers is the
// driver's overhead and not a share of VRAM; the KV cache's is larger because its allocation is.
constexpr size_t kAllocHeadroom   = 256u << 20;
constexpr size_t kKvAllocHeadroom = 512u << 20;

struct DenseGpu::Impl {
  // Every device buffer the engine owns lives here, one instance per rank — including the hidden
  // state, the KV cache and the batch arena. Both cards carry the whole state and each computes its
  // own shard of every weight; a chain cannot run on card 1 if its activation only exists on card 0.
  struct Dev {
    int id = -1;
    hipStream_t stream = nullptr;
    // The shared expert's own stream. On one stream it and the routed dispatch serialise, though
    // they share only the activation they read — shexp writes d_p, the routed set d_block. Two
    // events per rank are the whole ordering the hardware needs.
    hipStream_t sstream = nullptr;
    hipEvent_t  ev_sx = nullptr;   // recorded on `stream`: d_norm is ready for the side stream
    hipEvent_t  ev_sd = nullptr;   // recorded on `sstream`: d_p holds the shared expert's partial
    hipEvent_t  ev_hot_sync = nullptr; // pre-created event for AFF_HIP_SPIN_SYNC=1
    bool hot_sync = false;         // true when live batch fits decode/verify (<= 16)
    bool shexp_side = false;       // this rank has a partial in d_p that collect() must fold in
    // ev_sd carries a record for THIS layer; waiting on one last recorded in some other layer, or
    // never, is a different ordering.
    bool sx_ev = false;
    bool b_shexp_ev = false;       // recorded ev_sd on sstream for in-flight async batch_shexp
    // The held launch: everything shexp() would have passed to its two calls, kept until the router
    // has issued and the side stream can be released behind it. Shard pointers rather than copies —
    // `ent_` outlives every call and reg() does not move a shard once placed.
    const Shard* sx_g = nullptr; const Shard* sx_u = nullptr; const Shard* sx_w = nullptr;
    uint32_t sx_qg = 0, sx_qu = 0, sx_qw = 0;
    const float* sx_x = nullptr;
    uint32_t sx_li = 0, sx_hidden = 0;
    float sx_limit = 0.0f;
    float* d_x = nullptr;
    float* d_y = nullptr;
    // Scratch for fused chains: two intermediates plus the activation between them. Allocated once,
    // never freed until teardown, so a fused block issues no allocation at all.
    float* d_g = nullptr;
    float* d_u = nullptr;
    float* d_a = nullptr;
    // One more, for the Col half of a chain to write its PARTIAL into without clobbering the
    // operand the Row half left in d_a.
    float* d_p = nullptr;
    uint64_t cap_mid = 0;

    // ---- the hidden state, replicated ---------------------------------------------------------
    float* d_hc = nullptr;    float* d_hc_next = nullptr;
    float* d_pre = nullptr;   float* d_post = nullptr;    float* d_comb = nullptr;
    // V4.1: the mix the PREVIOUS sublayer computed, which is what this one collapses with.
    float* d_pre_prev = nullptr;  float* b_pre_prev = nullptr;
    float* d_mix = nullptr;
    // Per-block partial Gram matrices for the wide hc path: nblk * n_hc*(n_hc+1)/2 floats, 640
    // bytes at this shape, and the reason hc_fused_kernel need not be one block. See hc_gram_kernel.
    float* d_gpart = nullptr;
    float* d_mpart = nullptr;   // split x KM matvec partials
    float* d_cur = nullptr;   float* d_norm = nullptr;    float* d_block = nullptr;
    // qr_norm, kept where attn_q left it. d_u is scratch that attn_kv overwrites, and the single
    // token's indexer reads this two chains later.
    float* d_qrn = nullptr;   uint32_t d_qrn_cap = 0;

    // ---- attention, replicated cache and this rank's half of the heads -------------------------
    // ---- PER-SEQUENCE state, one set per SLOT (see --slots). Slot-major so a slot is a
    // contiguous, independently allocated sequence: its own KV ring, compressed cache, indexer
    // key cache and compressor window. Everything else in Dev is shared model state.
    std::vector<std::vector<uint8_t*>> a_raw_s, a_comp_s;
    uint8_t* a_raw_slab = nullptr;
    // The compressed cache is reserved for the whole context the engine can serve and backed only
    // as far as the sequence has actually reached. `a_comp[l]` is the span's base and never moves,
    // so every kernel keeps its linear addressing. See gpu/vmem.h for why this and not paging.
    std::vector<std::vector<VirtualSpan>> a_comp_span_s;
    std::vector<std::vector<VirtualSpan>> a_idx8_span_s;
    std::vector<std::vector<VirtualSpan>> a_idxs_span_s;
    std::vector<float*>   a_sink;
    // The indexer's compressed keys as the scoring kernel wants them: E4M3 rows with one f32 scale
    // each, written once when the compressor emits them.
    std::vector<std::vector<uint8_t*>> a_idx8_s;
    std::vector<std::vector<float*>>   a_idxs_s;
    // The compressor's cross-chunk window, per layer: kCompHist raw positions of each projection,
    // indexed by `position & 7`.
    std::vector<std::vector<float*>>   c_hkv_s, c_hsc_s, ci_hkv_s, ci_hsc_s;
    std::vector<uint32_t> c_ratio;      // the ring size follows from it, so it is remembered
    // Per-layer constants, uploaded on the layer's first chunk and kept.
    std::vector<float*>   c_ape, c_norm, ci_ape, ci_norm;
    std::vector<uint8_t>  c_norm_uploaded;
    // This chunk's four projections, token-major, which is what the pool indexes by position.
    mutable float* c_kv = nullptr;  mutable float* c_sc = nullptr;
    mutable float* ci_kv = nullptr; mutable float* ci_sc = nullptr;
    // V4.1's index keys, both DIM-major [dim][n_out] because that is the layout batch_gemm_hip
    // reads and writes: `c_lat` is the compressor's pre-RoPE latent (width a_width_) and `ci_ky`
    // is `wk` applied to it (width kIdxDim). Null on V4, which builds its keys from a second
    // compressor and needs neither. Sized with the four above, off c_cap_tok.
    mutable float* c_lat = nullptr; mutable float* ci_ky = nullptr;
    mutable uint32_t c_cap_tok = 0;
    // The deferred decode compressor, per layer: `norm` for every position since this layer's last
    // pool, dim-major [n_embd][c_pcap], the layout batch_gemm_hip reads. Only the pool reads the
    // projections, and the ring between them is keyed to absolute position, so nothing needs them
    // until then.
    std::vector<float*>   c_pend;
    std::vector<uint32_t> c_np;         // positions buffered
    std::vector<uint32_t> c_ppos0;      // absolute position of column 0
    std::vector<uint32_t> c_pcap;       // = the layer's ratio
    mutable float* c_py = nullptr;      // flush GEMM output, dim-major, shared across layers
    mutable uint32_t c_py_cap = 0;      // in floats
    float*   a_q = nullptr;      // a_hpr heads
    float*   a_out = nullptr;    // a_hpr heads
    uint8_t* a_allow = nullptr;
    // V4.1's candidate blocks, published by one layer and read by the index sources after it. One
    // BYTE a block, not a bit: the produce side is `idx_topk_mask_hip`, which writes a byte mask,
    // and reusing that select verbatim is worth more than the 8x. Decode holds one token's worth.
    uint8_t* a_cand = nullptr;
    uint16_t* a_cand_ids = nullptr; uint32_t* a_cand_n = nullptr;
    float*   i_bsc = nullptr;                             // the block scores it selects over
    uint32_t i_bsc_rows = 0;                              // allocated rows in i_bsc
    uint32_t* i_ncb = nullptr;                            // per-token block counts

    // ---- small f32 vectors and the router gate --------------------------------------------------
    // The vectors are replicated (norm weights, hyper-connection scales — a few KiB each).
    std::vector<float*> vec;
    // bf16: 2 MiB a layer rather than 4. Top-6 over a softmax needs the ORDER of the leading
    // logits, not their last bits, and the accumulator is f32 either way. Allocated on rank 0 only
    // by default (AFF_ROUTER_RANK0_ONLY=1) since batch_router_topk only executes on rank 0.
    std::vector<uint16_t*> router;
    uint64_t router_row0 = 0;
    float* d_rlog = nullptr;
    uint32_t d_rlog_cap = 0;

    // ---- the batch arena ------------------------------------------------------------------------
    // bf16, not f32: the hc lanes are n_embd * n_hc = 16384 rows a token, the largest item in the
    // arena, and every kernel touching them was at its DRAM roofline. The GEMM that reads them
    // truncates to bf16 in LDS anyway; the two elementwise kernels round.
    uint16_t* b_hc = nullptr; uint16_t* b_hc_next = nullptr;
    float* b_mix = nullptr;
    float* b_pre = nullptr;  float* b_post = nullptr;    float* b_comb = nullptr;
    float* b_cur = nullptr;  float* b_norm = nullptr;    float* b_block = nullptr;
    // DSpark confidence head: one fp32 score a drafted token, [1][nb], and its pinned readback.
    float* b_conf = nullptr; float* h_conf = nullptr;
    // The narrow hc path's cross-block partials, [kHcnChunks][kNarrowTok] — 2 KiB, so the reduction
    // can span a grid instead of a workgroup.
    float* b_hcp = nullptr;
    bool b_ar_precollapsed = false;
    uint32_t b_ar_npart = 0;
    float* b_q = nullptr;    float* b_kv = nullptr;
    // bf16, like b_hc: 16384 rows a token, and both readers (attention, which quantises Q to E4M3,
    // and wo_a's GEMM, which truncates in LDS) round anyway. b_heads aliases it.
    uint16_t* b_qtm = nullptr;
    float* b_hinv = nullptr;                              // [n_head/R][nb], the per-head RMS scale
    mutable float* b_qr = nullptr;   float* b_g = nullptr;       float* b_u = nullptr;
    float* b_y = nullptr;    float* b_tm = nullptr;      float* b_emb = nullptr;
    // Aliases, not allocations — see batch_init for the lifetime proof. Head-sized buffers are a
    // large share of the arena between them, and the chunk size is rationed against the arena. Not
    // freed.
    float* b_htm = nullptr;                               // == b_q
    uint16_t* b_heads = nullptr;                          // == b_qtm
    // ---- the vocabulary head for a whole speculative block --------------------------------------
    // Sized for kNarrowTok columns and not for b_cap_: a block is six tokens and the plane is
    // [vocab][nb], so at a prefill chunk's width this would be 634 MB a card for a buffer only a
    // six-token pass ever writes. b_amx is the per-token (best, row) pair the argmax leaves behind,
    // which is all that crosses the bus — 129280 logits a token would be 3.1 MB a block.
    float* b_head = nullptr;
    float* b_amx = nullptr;
    uint64_t* b_mbest = nullptr;                          // the Markov step's grid-wide maximum
    float* mk_w2_norm = nullptr;                          // cached Markov W2 row L2 norms (for pruning)
    const void* mk_w2_src = nullptr;
    uint32_t mk_w2_rows = 0;
    uint32_t mk_w2_rank = 0;
    uint32_t mk_w2_norm_cap = 0;
    uint16_t* b_noise_bf16 = nullptr;                     // cached DSpark noise embedding row
    uint32_t b_noise_embd = 0;
    uint32_t b_noise_tok = 0xFFFFFFFFu;
    uint16_t* b_mw1_row = nullptr;                        // 1-WG staged W1 row (avoiding 253-WG UVA)
    uint32_t b_mw1_cap = 0;
    // The Markov chain, entirely on the card: `b_ids` is [1 + kNarrowTok] with the block's first
    // token at 0 and each step's winner after it, `b_mpeer` the eight bytes of each other card's key,
    // `ev_mk` one event a step so the cards' steps can be ordered against each other without the
    // host waiting on any of them. `h_ids` is the single readback at the end of the block.
    uint32_t* b_ids = nullptr;  uint32_t* h_ids = nullptr;
    uint64_t* b_mpeer = nullptr;
    uint64_t* b_mk_fg = nullptr;
    unsigned int* b_mk_flag = nullptr;
    bool b_qtm_e4m3 = false;
    hipEvent_t ev_mk[kNarrowTok] = {};
    // The TARGET's head does the same exchange, once a block instead of once a step: `b_apeer` holds
    // the other cards' [2][nb] argmax planes, `b_hids` the combined winner per position and `h_hids`
    // the one readback. `ev_amx` is recorded after this card's argmax so the peer's stream can order
    // its copy against it. Kept separate from the Markov chain's buffers rather than aliased —
    // they are 64 and 128 bytes, and two logically different things sharing one allocation is how a
    // reordering becomes a silent wrong token.
    float* b_apeer = nullptr;
    float* b_apeer_fg = nullptr;
    unsigned long long* b_amx_fg_flag = nullptr;
    uint32_t* b_hids = nullptr;  uint32_t* h_hids = nullptr;
    uint32_t* b_pen = nullptr;   uint32_t* h_pen = nullptr;
    hipEvent_t ev_amx = nullptr;
    StageRing tok;                                        // the block's first token, 4 bytes a slot
    // The draft's own two: transposed tap, and main_norm(main_proj(.)), which is all three stages
    // ever see of the target.
    float* b_dx = nullptr;  float* b_dm = nullptr;
    // The DSpark tap plane itself, [rows][taps * n_embd] token-major — written by batch_hc_tap as
    // the target runs and read by draft_proj, both on this card. It is the whole of what used to be
    // Block::main_hidden, a host vector that crossed the bus twice.
    // PER SLOT: the target's verify writes this plane and the NEXT block's draft reads it, so it
    // is per-sequence state, not scratch. Sharing it across slots leaves each sequence's draft
    // conditioned on its neighbour's hidden states — correct output (the verify rejects the bad
    // proposals) at a collapsed acceptance rate, i.e. a silent ~2.4x slowdown.
    std::vector<float*> b_tap_s;  std::vector<size_t> tap_bytes_s;
    // ---- the W8A8 activation ------------------------------------------------------------------
    // One slot, and no memo: a cache keyed on the source pointer would be wrong, because b_norm is
    // rewritten by hc_pre every layer and keeps its address. quant_act() is called where the
    // activation is ready and every GEMM reading it is issued before the next quant_act().
    uint8_t* q8 = nullptr;  float* qs = nullptr;
    size_t q8_bytes = 0;                                  // byte capacity of q8
    uint32_t q_cap = 0;                                   // dim this slot was sized for
    uint32_t q_dim = 0;                                   // dim currently in it: the X row stride
    const float* q8_src = nullptr;                        // which plane the slot holds, or null
    uint8_t* q8_sw = nullptr;  float* qs_sw = nullptr;    // narrow SwiGLU FP8 scratch (<= kNarrowTok)
    uint32_t q_sw_cap = 0;
    const uint8_t* q8_act = nullptr;                      // active E4M3 buffer for batch_gemm_ent_q8
    const float* qs_act = nullptr;
    uint32_t q_active_dim = 0;
    mutable const void* q8_tail_src = nullptr;
    mutable uint32_t q8_tail_dim = 0;
    mutable uint32_t q8_tail_nb = 0;
    mutable uint8_t* q8_tail_ptr = nullptr;
    mutable float* qs_tail_ptr = nullptr;
    void clear_q8_tail() const {
      q8_tail_src = nullptr;
      q8_tail_dim = 0;
      q8_tail_nb = 0;
      q8_tail_ptr = nullptr;
      qs_tail_ptr = nullptr;
    }
    float* h_tm = nullptr;                                // pinned, b_mid_ * b_cap_ floats
    uint8_t* b_allow = nullptr;                           // device, the same plane
    uint32_t b_allow_rows = 0;                            // allocated rows in b_allow
    uint8_t* b_cand = nullptr;                            // the chunk's candidate blocks
    uint16_t* b_cand_ids = nullptr; uint32_t* b_cand_n = nullptr; // compact W3-2a candidate list
    // Engram. `e_in` is the dequantised table lookup, dim-major [n_cols*head_dim][tile]; `e_out`
    // the wkv result, [(n_hc+1)*n_embd][tile]. Their own buffers rather than a band of b_y: the
    // wkv output is 25,600 rows, which is wider than the widest intermediate that arena is sized
    // for, and borrowing it would tie one lane's capacity to another's.
    float* e_in = nullptr; float* e_out = nullptr; float* e_stage = nullptr;
    float* e_stage_buf[2] = {};
    uint32_t e_stage_idx = 0;
    uint32_t e_tile = 0;
    size_t e_in_bytes = 0, e_out_bytes = 0, e_stg_bytes = 0;
    bool e_narrow = false;
    hipEvent_t ev_eng = nullptr, ev_eng_done = nullptr;
    static constexpr size_t kEngFgRxBytes = 512u << 10; // finegrained P2P rx for split-gate engram
    uint8_t* eng_fg_rx = nullptr;                   // finegrained P2P receive buffer (part + V)
    unsigned long long* eng_fg_flag = nullptr;      // finegrained P2P data-ready flag
    unsigned long long* eng_fg_done_flag = nullptr; // finegrained P2P buffer-free flag
    unsigned long long* eng_seq = nullptr;          // [4] device monotonic seq counters
    uint32_t* b_draft_dyn_pos = nullptr;            // [4] {pos0, flat_win, flat_raw0, 0}
    void* d_draft_stage[2] = {nullptr, nullptr};    // device pointers into mapped DraftMappedStagePod
    hipEvent_t ev_idx = nullptr, ev_idx_read = nullptr;
    // ---- THE FOUR STAGING RINGS -----------------------------------------------------------------
    //
    // Every H2D on the hot path whose source the host rewrites. See StageRing for why each is a ring
    // and not a buffer; what follows is only what each one carries and how often it turns over.
    //
    //   ncomp   how many KV rows each token attends to, one uint32 a token. Once per SUB-BATCH per
    //           layer — not once per layer — so a prefill chunk split into groups reaches it several
    //           times more often than 43. This is the one that was a single buffer and produced an
    //           attention output that differed from an identical q, non-deterministically.
    //   rsel    a hash layer's selection and its per-token count, handed to the card because a hash
    //           is a host table lookup. Three layers a block.
    //   emb     the block's seed embedding. Its source is a member buffer, but one that is rebuilt
    //           in place every block, which is the same hazard with a longer fuse.
    //
    // If any of the ring rows is ever non-zero in the AFF_BLOCK table, that ring is shallower than
    // the host's lookahead and the fix is a larger budget, not a different design.
    StageRing ncomp, ncomp_idx, ncomp_idxb, rsel, rres;
    uint32_t* b_ncomp = nullptr;                          // device, the same counts
    // The lightning indexer, all of it on device. `i_q`/`i_w`/`i_k` are the staged f32 inputs,
    // `i_q8`/`i_k8` their E4M3 forms with one scale a row, `i_sc` the [n][n_keys] score plane.
    // Its output IS b_allow, so the mask never crosses the bus in either direction.
    float* i_q = nullptr;   uint8_t* i_q8 = nullptr;  float* i_qs = nullptr;
    float* i_w = nullptr;
    float* i_sc = nullptr;
    // The flash key split's partial (O, m, l) arena. Preallocated in reserve_runtime and never
    // grown: the split is only taken when the natural grid is small, so this holds a handful of
    // tokens and not a prefill chunk. See attn_flash.h.
    FlashSplit fsplit;
    // The multi-block top-k's histogram and per-token state. Tiny — 8 tokens is 8.3 KiB — and
    // zeroed once here, because every pass of the select leaves it back at zero.
    TopkScratch topk;
    // The indexer's admitted-row LISTS, which is what attention gathers through. `n` holds the
    // count a token, written by the same kernel, so nothing about it crosses the bus.
    uint32_t* a_adm = nullptr;   uint32_t* a_admn = nullptr;    // decode: one token
    uint32_t* b_adm = nullptr;   uint32_t* b_admn = nullptr;    // prefill: the chunk
    uint32_t* i_nc = nullptr;                               // per-token key counts
    uint32_t i_cap_tok = 0, i_cap_key = 0;
    uint32_t i_head_cap = 0, i_dim_cap = 0;
    mutable uint32_t i_tok_view = 0;
    mutable bool i_dec_mode = false;
    uint32_t i_q_row_elems = 0;
    size_t i_q8_bytes = 0;
    size_t i_sc_bytes = 0;
    // The router's top-k, rank 0 only. sel/wt/nsel come back; bias and the residency mask go out.
    uint32_t* b_rsel = nullptr;  float* b_rwt = nullptr;  uint32_t* b_rn = nullptr;
    float* b_rbias = nullptr;                    // [n_router][r_bias_stride], one slice a layer
    std::vector<const float*> rbias_src;         // tracks which bias pointer is currently on device
    size_t r_back = 0, r_woff = 0, r_noff = 0;   // the sel/wt/n block and its interior offsets
    uint32_t r_k = 0;
    uint32_t r_k_cap = 0;
    uint32_t r_bias_stride = 0;
    uint8_t* b_rres = nullptr;
    uint32_t* b_rarrive = nullptr;               // 4-byte zero-restored arrival counter for fused router+topk
    // ---- THE SELECTION, ON EVERY CARD ------------------------------------------------------------
    //
    // The top-k runs on rank 0 over the whole gate replica, so rank 0 owns the answer and every
    // other rank needs a copy of it before its own dispatch can name an expert. Today that copy goes
    // through the host: a drain, a D2H, and the host hands `sel` to both cards. A device-built
    // dispatch reads it on the card instead, so rank r gets its own block and rank 0 pushes into it
    // over the peer link — the same one-shot push with a release the all-reduce already runs.
    //
    // ---- A RING, AND ONE EVENT PER SLOT --------------------------------------------------------
    //
    // Both halves have to be ringed, and for the same reason: nothing orders the NEXT layer's push
    // after THIS layer's read of it. The forward edge exists — card r waits on the event card 0
    // records after the copy — but there is no back edge, and with the router's drain gone the host
    // is no longer bounded to a layer ahead.
    //
    // The event matters as much as the buffer. A single event re-recorded every layer is a single
    // signal: a wait submitted while that signal is still set from an EARLIER record is satisfied
    // immediately, and the card reads a mirror the push has not landed in yet. That is what three
    // different `ids-md5` values from three runs of one binary looked like, with the plan itself
    // verified identical on 1050 dispatches.
    //
    // 64 slots: more than the 43 layers of a block, so it cannot wrap inside one, and the block
    // boundary still has waits of its own. `route_wait` guards the wrap anyway — a host that IS 128
    // layers ahead is not the bottleneck, so blocking it there costs nothing.
    static constexpr uint32_t kRouteSlots = 64;
    static constexpr size_t kRouteDecSlotStride = 2048u;
    static constexpr size_t kRouteFgSlotStride = 4096u;
    uint32_t* b_rsel_m = nullptr;  float* b_rwt_m = nullptr;   // owner: its own block, unringed
    void* m_ring = nullptr;                      // peer: kRouteSlots blocks
    void* m_ring_dec = nullptr;                  // tiny decode peer ring (<= kNarrowTok)
    void* m_route_fg = nullptr;                  // finegrained P2P route slots (<= kRouteFgSlotStride)
    unsigned long long* route_fg_eager_flag = nullptr; // [kMaxRanks][kRouteSlots] finegrained
    unsigned long long* route_fg_graph_flag = nullptr; // [kMaxRanks][kRouteSlots] finegrained
    unsigned long long* route_prod_seq = nullptr;      // device [kMaxRanks][kRouteSlots]
    unsigned long long* route_cons_seq = nullptr;      // device [kMaxRanks][kRouteSlots]
    size_t m_ring_bytes = 0;                     // byte capacity of m_ring
    size_t b_adm_bytes = 0;                      // byte capacity of b_adm
    size_t b_cand_ids_bytes = 0;                 // byte capacity of b_cand_ids
    void* ev_route[kRouteSlots] = {};            // owner: one per slot
    mutable void* ev_route_cons[kRouteSlots] = {}; // consumer: recorded on consumer's stream
    mutable bool route_cons_recorded[kRouteSlots] = {};
    mutable bool route_cons_pending = false;
    mutable uint32_t route_cons_slot = 0;
    mutable uint64_t route_cons_waited_seq = 0;
    size_t b_q_floats = 0;                       // float capacity of b_q (nq * b_cap_)
    size_t b_qtm_bytes = 0;                      // byte capacity of b_qtm
    mutable size_t b_q_c_end = 0;                // byte end of c_* alias band in b_q
    size_t b_q_i_tail_off = 0;                   // byte start of i_q8/i_qs/i_w tail in b_q
    mutable size_t b_q_loan_lo = 0;              // loaned slice [lo, hi) byte bounds inside b_q
    mutable size_t b_q_loan_hi = 0;
    mutable size_t b_qtm_loan_lo = 0;            // loaned slice [lo, hi) byte bounds inside b_qtm
    mutable size_t b_qtm_loan_hi = 0;
    mutable size_t b_y_loan_lo = 0;              // loaned slice [lo, hi) byte bounds inside b_y
    mutable size_t b_y_loan_hi = 0;
    mutable size_t q8_loan_lo = 0;               // loaned slice [lo, hi) byte bounds inside q8
    mutable size_t q8_loan_hi = 0;
    mutable size_t m_ring_loan_lo = 0;           // loaned slice [lo, hi) byte bounds inside m_ring
    mutable size_t m_ring_loan_hi = 0;
    mutable size_t b_adm_loan_lo = 0;            // loaned slice [lo, hi) byte bounds inside b_adm
    mutable size_t b_adm_loan_hi = 0;
    mutable size_t b_cand_ids_loan_lo = 0;       // loaned slice [lo, hi) byte bounds inside b_cand_ids
    mutable size_t b_cand_ids_loan_hi = 0;
    mutable size_t b_q_reclaimed_hi = 0;         // prefill reclaimed high-water offset inside b_q
    mutable size_t b_qtm_reclaimed_hi = 0;       // prefill reclaimed high-water offset inside b_qtm
    mutable size_t b_y_reclaimed_hi = 0;         // prefill reclaimed high-water offset inside b_y
    mutable size_t q8_reclaimed_hi = 0;
    mutable size_t m_ring_reclaimed_hi = 0;
    mutable size_t b_adm_reclaimed_hi = 0;
    mutable size_t b_cand_ids_reclaimed_hi = 0;
    void*  b_hc_alloc = nullptr;                 // original b_hc allocation (for loan ranges/parity)
    void*  b_hc_next_alloc = nullptr;            // original b_hc_next allocation
    float* b_pre_base = nullptr;                 // original b_pre allocation (for parity)
    size_t b_hc_bytes = 0;
    size_t b_hc_next_bytes = 0;
    size_t b_norm_bytes = 0;
    size_t b_block_bytes = 0;
    size_t b_y_bytes = 0;
    bool route_wt_packed = false;                // b_rwt aliases D.b_rsel + live_nk
    bool single_ready = false;
    bool is_bq_alias(const void* p) const {
      if (!b_q || !b_q_floats || !p) return false;
      const uintptr_t base = reinterpret_cast<uintptr_t>(b_q);
      const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
      return addr >= base && addr < base + b_q_floats * sizeof(float);
    }
    static bool overlaps_loan_band(const void* base_ptr, size_t lo, size_t hi,
                                   const void* p, size_t bytes) {
      if (!base_ptr || hi <= lo || !p || !bytes) return false;
      const uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);
      const uintptr_t la = base + lo;
      const uintptr_t lb = base + hi;
      const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
      const uintptr_t pb = pa + bytes;
      return pa < lb && pb > la;
    }
    static void abort_if_loan_overlap(const char* op, const char* arena, size_t dev_idx,
                                      const void* base_ptr, size_t lo, size_t hi,
                                      const void* p, size_t bytes) {
      if (!overlaps_loan_band(base_ptr, lo, hi, p, bytes)) return;
      aff::ui::fatal("fatal: decode %s write (%p +%zuB) overlaps vram_loan %s range "
                     "[0x%zx, 0x%zx) on dev %zu\n",
                     op, p, bytes, arena, lo, hi, dev_idx);
      std::abort();
    }
    bool overlaps_bq_loan(const void* p, size_t bytes) const {
      return overlaps_loan_band(b_q, b_q_loan_lo, b_q_loan_hi, p, bytes);
    }
    void check_bq_loan_write(const char* op, size_t dev_idx, const void* p, size_t bytes) const {
      abort_if_loan_overlap(op, "b_q", dev_idx, b_q, b_q_loan_lo, b_q_loan_hi, p, bytes);
    }
    void check_qtm_loan_write(const char* op, size_t dev_idx, const void* p, size_t bytes) const {
      abort_if_loan_overlap(op, "b_qtm", dev_idx, b_qtm, b_qtm_loan_lo, b_qtm_loan_hi, p, bytes);
    }
    void check_by_loan_write(const char* op, size_t dev_idx, const void* p, size_t bytes) const {
      abort_if_loan_overlap(op, "b_y", dev_idx, b_y, b_y_loan_lo, b_y_loan_hi, p, bytes);
    }
    void check_q8_loan_write(const char* op, size_t dev_idx, const void* p, size_t bytes) const {
      abort_if_loan_overlap(op, "q8", dev_idx, q8, q8_loan_lo, q8_loan_hi, p, bytes);
    }
    void check_mring_loan_write(const char* op, size_t dev_idx, const void* p, size_t bytes) const {
      abort_if_loan_overlap(op, "m_ring", dev_idx, m_ring, m_ring_loan_lo, m_ring_loan_hi, p, bytes);
    }
    void check_badm_loan_write(const char* op, size_t dev_idx, const void* p, size_t bytes) const {
      abort_if_loan_overlap(op, "b_adm", dev_idx, b_adm, b_adm_loan_lo, b_adm_loan_hi, p, bytes);
    }
    void check_bcand_loan_write(const char* op, size_t dev_idx, const void* p, size_t bytes) const {
      abort_if_loan_overlap(op, "b_cand_ids", dev_idx, b_cand_ids, b_cand_ids_loan_lo,
                            b_cand_ids_loan_hi, p, bytes);
    }
    bool ensure_tap_slot(uint32_t slot, uint32_t n_slots, size_t want) {
      const size_t need = std::max<size_t>(n_slots, (size_t)slot + 1u);
      if (b_tap_s.size() < need) {
        b_tap_s.resize(need, nullptr);
        tap_bytes_s.resize(need, 0u);
      }
      if (tap_bytes_s[slot] < want) {
        if (b_tap_s[slot]) (void)hipFree(b_tap_s[slot]);
        b_tap_s[slot] = nullptr;
        tap_bytes_s[slot] = 0u;
        if (hipMalloc(&b_tap_s[slot], want) != hipSuccess) return false;
        // Zeroed once so a row the taps never reach — a chunk shorter than the window — carries
        // zeros rather than whatever the allocator returned. The host plane it replaces was
        // value-initialised for the same reason.
        AFF_HIP_CHECK(hipMemsetAsync(b_tap_s[slot], 0, want, stream));
        tap_bytes_s[slot] = want;
      }
      return true;
    }
    uint32_t* h_rsel = nullptr;  float* h_rwt = nullptr;  uint32_t* h_rn = nullptr;
    // Pinned staging for the host side of every transfer. A hipMemcpyAsync out of pageable memory is
    // neither async nor a DMA — the runtime pins and copies through its own bounce buffer, which
    // costs far more than the kernel it accompanies. A memcpy into pinned memory is nearly free at
    // the sizes these carry.
    //
    // One slot per call site, each with an event recorded after its H2D is enqueued: a site that
    // does not synchronise (attn_q and attn_kv leave their work in flight by design) would
    // otherwise let the next token's memcpy overwrite a buffer a DMA is still reading.
    float* h_y = nullptr;          // max_rows floats, D2H only: every reader synchronises first
    // Separate from h_y: the deferred `norm` copy stays in flight across the device router, and the
    // router lands its logits in h_y.
    float* h_norm = nullptr;
    float* h_last_head = nullptr;
    size_t h_last_head_cap = 0;
    // Bumped by AFF_DRAIN. See the macro for why this is cheaper than asking HIP.
    uint64_t drained = 0;
    uint64_t* h_drain_seq = nullptr;
    uint64_t* d_drain_seq = nullptr;
    uint64_t drain_seq_next = 0;
    struct Stage { float* h = nullptr; hipEvent_t ev = nullptr; };
    Stage stg[5];                  // indexed by StageSlot below
    struct WeightSlab {
      uint8_t* base = nullptr;
      size_t cap = 0;
      size_t used = 0;
    };
    std::vector<WeightSlab> weight_slabs;
    struct RuntimeSlab {
      uint8_t* base = nullptr;
      size_t cap = 0;
      bool finegrained = false;
    };
    std::vector<RuntimeSlab> runtime_slabs;
  };
  std::vector<Dev> dev;
  SharedStageRing eng, eng_dec, emb_shared, emb_dec_shared;
  TpContext tp;
  bool router_split = false;
  size_t router_owner = 0;
  std::vector<size_t> router_owners;
  std::vector<uint8_t> router_replicated;
  bool last_route_replicated = false;
  bool draft_graph_capturing = false;
  bool draft_graph_full_stage = false;
  struct DraftGraphKey {
    uint32_t slot = 0;
    uint32_t B = 0;
    uint32_t stage = 0;
    uint32_t b_nb = 0;
    uint32_t b_live = 0;
    uint32_t norm_rows_in = 0;
    uint32_t ar_pending_in = 0;
    uint8_t  with_collapse = 0;
    uint8_t  hc_parity = 0;
    uint8_t  pre_parity = 0;
    uint8_t  precollapsed_in = 0;
    bool operator==(const DraftGraphKey& o) const {
      return slot == o.slot && B == o.B && stage == o.stage && b_nb == o.b_nb &&
             b_live == o.b_live && norm_rows_in == o.norm_rows_in &&
             ar_pending_in == o.ar_pending_in && with_collapse == o.with_collapse &&
             hc_parity == o.hc_parity && pre_parity == o.pre_parity &&
             precollapsed_in == o.precollapsed_in;
    }
  };
  struct DraftGraphEntry {
    DraftGraphKey key;
    hipGraphExec_t exec[kMaxRanks] = {};
    bool ready = false;
    bool failed = false;
    uint8_t exit_hc_parity = 0;
    uint8_t exit_pre_parity = 0;
    uint8_t exit_precollapsed = 0;
    uint32_t exit_ar_npart[kMaxRanks] = {};
    uint32_t exit_ar_pending = 0;
    uint32_t exit_b_norm_rows = 0;
  };
  struct DraftWarmKey { uint32_t slot = 0; uint32_t B = 0; uint32_t stage = 0; };
  std::vector<DraftGraphEntry> draft_graphs;
  std::vector<DraftWarmKey> draft_warms;
  uint64_t draft_graphs_splitk_epoch = 0;
  uint64_t draft_graphs_sp_epoch = 0;
  bool capture_active = false;
  DraftGraphKey capture_key{};
  uint32_t capture_entry_ar_npart[kMaxRanks] = {};
  uint32_t capture_entry_b_ar_pending = 0;
  uint32_t capture_entry_b_norm_rows = 0;
  size_t route_slot_stride = 0;
  size_t last_route_owner = 0;
  size_t route_owner_slot[Dev::kRouteSlots] = {};
  size_t route_woff_slot[Dev::kRouteSlots] = {};
  bool route_dec_slot[Dev::kRouteSlots] = {};
  bool route_p2p_slot[Dev::kRouteSlots] = {};
  bool route_p2p_graph_slot[Dev::kRouteSlots] = {};
  bool route_has_ev_slot[Dev::kRouteSlots] = {};
  uint64_t route_p2p_tag_slot[Dev::kRouteSlots][kMaxRanks] = {};
  uint64_t route_fg_eager_seq[kMaxRanks][kMaxRanks][Dev::kRouteSlots] = {};
  uint64_t head_p2p_seq = 0;
  uint8_t route_ready_owner[kMaxRanks] = {};
  struct RegisteredRouterBias {
    const float* src = nullptr;
    uint32_t n_expert = 0;
    bool replicated = false;
    size_t owner = 0;
    std::vector<float> host_copy;
  };
  std::vector<RegisteredRouterBias> reg_bias;
  size_t router_owner_for(int32_t h) const {
    const size_t R = dev.size();
    if (R < 2u) return 0u;
    if (h >= 0 && (size_t)h < router_owners.size()) {
      const size_t o = router_owners[(size_t)h];
      return o < R ? o : 0u;
    }
    if (router_split && h >= 0) return (size_t)h % R;
    return router_owner < R ? router_owner : 0u;
  }
  uint64_t single_max_rows = 0;
  uint64_t single_max_cols = 0;
  uint16_t* h_embed_pinned = nullptr;
  uint16_t* d_embed_uva = nullptr;
  size_t embed_bytes = 0;
  uint32_t embed_n_embd = 0;
  void* coherent_host_base = nullptr;
  size_t coherent_host_bytes = 0;
  void* coherent_host_ctrl = nullptr;
  void* coherent_dev_ctrl = nullptr;
  void* coherent_host_out = nullptr;
  void* coherent_dev_out = nullptr;
  DraftMappedStagePod* h_draft_stage[2] = {nullptr, nullptr};
  uint32_t draft_stage_parity = 0u;
  bool draft_dyn_pos_staged = false;
  uint32_t draft_dyn_pos_p = 0u;
  uint32_t draft_dyn_pos_b = 0u;
  uint32_t mk_seq = 0;
  ihipStream_t* const* streams() {
    for (size_t r = 0; r < dev.size(); ++r) sp[r] = (ihipStream_t*)dev[r].stream;
    return sp;
  }
  ihipStream_t* sp[kMaxRanks] = {nullptr};
};

// Which pinned slot a call site owns.
enum StageSlot { kStgMv = 0, kStgMvg = 1, kStgQ = 2, kStgKv = 3, kStgShexp = 4 };

inline bool fuse_ar_rmsnorm_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_FUSE_AR_RMSNORM");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

inline bool lmhead_bf16x12_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_LMHEAD_BF16X12");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

inline bool lmhead_fp8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_LMHEAD_FP8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool lmhead_int4_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_LMHEAD_INT4");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool idx_wqb_fp8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_IDX_WQB_FP8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool o_fp8_qdq_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_O_FP8_QDQ");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool attn_out_a_fp8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_ATTN_OUT_A_FP8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool mtp_proj_fp8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_MTP_PROJ_FP8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool markov_w2_fp8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_MARKOV_W2_FP8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool markov_w1_uva_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_MARKOV_W1_UVA");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool markov_w1_stage_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_markov_w1_stage, []() {
    const char* v = std::getenv("AFF_MARKOV_W1_STAGE");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool markov_p2p_spin_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_MARKOV_P2P_SPIN");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool markov_exact_prune_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_MARKOV_EXACT_PRUNE");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool fuse_woa_q8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_FUSE_WOA_Q8");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool head_sample_bf16_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_HEAD_SAMPLE_BF16");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool flash_q_e4m3_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_FLASH_Q_E4M3");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool dense_arena_alias_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_DENSE_ARENA_ALIAS");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

inline bool hc_inplace_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_HC_INPLACE");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool dense_arena_alias_v2_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_DENSE_ARENA_ALIAS_V2");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool skip_single_arena_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_SKIP_SINGLE_ARENA");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool lazy_b_kv_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_LAZY_BKV");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool kv_align_commit_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_KV_ALIGN_COMMIT");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool kv_skip_dead_ncomp_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_KV_SKIP_DEAD_NCOMP");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool alias_bg_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_ALIAS_BG");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool alias_bdx_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_ALIAS_BDX");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool idx_full_bq_enabled(uint32_t b_cap = 0u) {
  static const int env = []() -> int {
    const char* v = std::getenv("AFF_IDX_FULL_BQ");
    if (!v || !*v) return -1;
    return std::strcmp(v, "0") != 0 ? 1 : 0;
  }();
  if (env >= 0) return env != 0;
  return b_cap >= 4096u;
}

inline bool fuse_idx_q_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_FUSE_IDX_Q");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool flash_split_v2_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_FLASH_SPLIT_V2");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool flash_tok_cap16_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_flash_tok_cap16, []() {
    const char* v = std::getenv("AFF_FLASH_TOK_CAP16");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
}

inline bool idx_dec_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_idx_dec_v2, []() {
    const char* v = std::getenv("AFF_IDX_DEC_V2");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool loan_extra_ranges_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_loan_extra_ranges, []() {
    const char* v = std::getenv("AFF_LOAN_EXTRA_RANGES");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
}

inline bool comp_idx_w8a8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_COMP_IDX_W8A8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool idx_tp_split_enabled() {
  return AFF_CACHED_ENV_BOOL(idx_tp_split, []() {
    const char* v = std::getenv("AFF_IDX_TP_SPLIT");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool prefill_fuse_ar_hc_enabled() {
  return AFF_CACHED_ENV_BOOL(prefill_fuse_ar_hc, []() {
    const char* v = std::getenv("AFF_PREFILL_FUSE_AR_HC");
    return !v || !*v || !(v[0] == '0' && v[1] == '\0');
  }());
}

inline bool tp_scratch_fp8_enabled() {
  return AFF_CACHED_ENV_BOOL(tp_scratch_fp8, []() {
    const char* v = std::getenv("AFF_TP_SCRATCH_FP8");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }());
}

inline uint32_t engram_tile_max_cfg() {
  return AFF_CACHED_ENV_U32(engram_tile_max, []() -> uint32_t {
    const char* v = std::getenv("AFF_ENGRAM_TILE_MAX");
    if (!v || !*v) return 4096u;
    const int t = std::atoi(v);
    return t > 0 ? (uint32_t)t : 1u;
  }());
}

inline bool idx_topk_v2_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_IDX_TOPK_V2");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool moe_cross_alias_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_MOE_CROSS_ALIAS");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

// 0 = off, 1 = all batches (legacy), 2 = decode/verify only (b_nb_ <= kNarrowTok, default).
inline uint32_t overlap_shexp_mode() {
  return AFF_CACHED_ENV_U32(overlap_shexp_mode, []() -> uint32_t {
    const char* s = std::getenv("AFF_OVERLAP_SHEXP");
    if (!s || !*s) return 2u;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 ||
        std::strcmp(s, "FALSE") == 0) return 0u;
    if (std::strcmp(s, "1") == 0) return 1u;
    return 2u;
  }());
}

inline bool idx_vmem_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_IDX_VMEM");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool engram_tp_shard_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_ENGRAM_TP_SHARD");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool mtp_proj_tp_shard_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_MTP_PROJ_TP_SHARD");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool route_wt_alias_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_ROUTE_WT_ALIAS");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

inline bool head_tm_fast_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_HEAD_TM_FAST");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

inline bool head_greedy_local_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_HEAD_GREEDY_LOCAL");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

inline bool vram_loan_enabled() {
  return AFF_CACHED_ENV_BOOL(vram_loan, []() {
    const char* v = std::getenv("AFF_VRAM_LOAN");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool shexp_preserve_q8_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_shexp_preserve_q8, []() {
    const char* v = std::getenv("AFF_SHEXP_PRESERVE_Q8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool route_async_ring_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_route_async_ring, []() {
    const char* v = std::getenv("AFF_ROUTE_ASYNC_RING");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool prefill_ar_live_clamp_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_prefill_ar_live_clamp, []() {
    const char* v = std::getenv("AFF_PREFILL_AR_LIVE_CLAMP");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool dspark_hip_graph_enabled() {
  return AFF_CACHED_ENV_BOOL(dspark_hip_graph, []() {
    const char* v = std::getenv("AFF_DSPARK_HIP_GRAPH");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
}

inline bool dspark_hip_graph_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(dspark_hip_graph_v2, []() {
    const char* v = std::getenv("AFF_DSPARK_HIP_GRAPH_V2");
    return !v || !*v || !(v[0] == '0' && v[1] == '\0');
  }());
}

inline bool dspark_mapped_input_enabled() {
  return AFF_CACHED_ENV_BOOL(dspark_mapped_input, []() {
    const char* v = std::getenv("AFF_DSPARK_MAPPED_INPUT");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool shexp_fuse_gu_swiglu_enabled() {
  return AFF_CACHED_ENV_BOOL(shexp_fuse_gu_swiglu, []() {
    const char* v = std::getenv("AFF_SHEXP_FUSE_GU_SWIGLU");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
}

inline bool dg_tp_ar_parity_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_TP_AR_PARITY");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline size_t loan_tail_pad() {
  return loan_extra_ranges_enabled() ? (1u << 20) : (4u << 20);
}

inline size_t router_back_bytes(uint32_t tok_cap, uint32_t k) {
  const size_t nk = (size_t)tok_cap * k;
  return nk * sizeof(uint32_t) + nk * sizeof(float) + (size_t)tok_cap * sizeof(uint32_t);
}

inline size_t idx_tail_layout_bytes(uint32_t tok, uint32_t n_head, uint32_t dim,
                                    size_t* q8_out = nullptr, size_t* qs_out = nullptr,
                                    size_t* w_out = nullptr) {
  const size_t q8_b = align256((size_t)tok * n_head * dim);
  const size_t qs_b = align256((size_t)tok * sizeof(float));
  const size_t w_b = align256((size_t)tok * n_head * sizeof(float));
  if (q8_out) *q8_out = q8_b;
  if (qs_out) *qs_out = qs_b;
  if (w_out) *w_out = w_b;
  return q8_b + qs_b + w_b;
}

template <typename DevT>
static bool ensure_comp_scratch(DevT& D, uint32_t tok, uint32_t width,
                                uint32_t idx_dim, bool need_csc, bool need_idx, uint32_t py_need,
                                std::string* err) {
  const bool base_ok = (D.c_cap_tok >= tok) && (!need_csc || D.c_sc) &&
                       (!need_idx || (D.ci_kv && D.ci_sc));
  const bool py_ok = (!py_need || (D.c_py_cap >= py_need && D.c_py));
  if (base_ok && py_ok) return true;

  const size_t usable_bq =
      (D.b_q && D.b_q_floats) ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u)) : 0u;
  size_t c_limit = (D.b_q_i_tail_off > 0u) ? D.b_q_i_tail_off : usable_bq;
  if (D.is_bq_alias(D.i_q8)) {
    const size_t iq_off = (size_t)(reinterpret_cast<const uint8_t*>(D.i_q8) -
                                   reinterpret_cast<const uint8_t*>(D.b_q));
    c_limit = std::min(c_limit, iq_off);
  }
  if (D.b_q_loan_hi > D.b_q_loan_lo && D.b_q_reclaimed_hi < D.b_q_loan_hi) {
    c_limit = std::min(c_limit, std::max(D.b_q_loan_lo, D.b_q_reclaimed_hi));
  }

  if (!base_ok) {
    const uint32_t target_tok = std::max(tok, D.c_cap_tok);
    const bool want_csc = need_csc || (D.c_sc != nullptr);
    const bool want_idx = need_idx || (D.ci_kv != nullptr);
    const uint32_t aw = 2u * width, aiw = 2u * idx_dim;
    for (void** p : {(void**)&D.c_kv, (void**)&D.c_sc, (void**)&D.ci_kv, (void**)&D.ci_sc,
                     (void**)&D.c_lat, (void**)&D.ci_ky}) {
      if (*p && !D.is_bq_alias(*p)) (void)hipFree(*p);
      *p = nullptr;
    }
    if (D.is_bq_alias(D.c_py)) {
      D.c_py = nullptr;
      D.c_py_cap = 0;
    }
    D.c_cap_tok = 0u;
    D.b_q_c_end = 0u;

    const size_t b_kv = align256((size_t)target_tok * aw * sizeof(float));
    const size_t b_sc = want_csc ? align256((size_t)target_tok * aw * sizeof(float)) : 0u;
    const size_t b_ikv = want_idx ? align256((size_t)target_tok * aiw * sizeof(float)) : 0u;
    const size_t b_isc = want_idx ? align256((size_t)target_tok * aiw * sizeof(float)) : 0u;
    const size_t b_lat = align256((size_t)target_tok * width * sizeof(float));
    const size_t b_ky = align256((size_t)target_tok * idx_dim * sizeof(float));
    const size_t total = b_kv + b_sc + b_ikv + b_isc + b_lat + b_ky;

    // Layer-lifetime safe alias: c_* scratch is dead after batch_compress/compress_one returns
    // and sits in the bottom partition below [b_q_i_tail_off, usable_bq).
    if (dense_arena_alias_enabled() && D.b_q && total <= c_limit) {
      uint8_t* const base = reinterpret_cast<uint8_t*>(D.b_q);
      size_t off = 0u;
      D.c_kv = reinterpret_cast<float*>(base + off); off += b_kv;
      if (want_csc) { D.c_sc = reinterpret_cast<float*>(base + off); off += b_sc; }
      if (want_idx) {
        D.ci_kv = reinterpret_cast<float*>(base + off); off += b_ikv;
        D.ci_sc = reinterpret_cast<float*>(base + off); off += b_isc;
      }
      D.c_lat = reinterpret_cast<float*>(base + off); off += b_lat;
      D.ci_ky = reinterpret_cast<float*>(base + off); off += b_ky;
      D.b_q_c_end = off;
      D.c_cap_tok = target_tok;
    } else {
      if (!hip_try(hipMalloc(&D.c_kv, (size_t)target_tok * aw * sizeof(float)), "compressor kv",
                   err))
        return false;
      if (want_csc &&
          !hip_try(hipMalloc(&D.c_sc, (size_t)target_tok * aw * sizeof(float)), "compressor sc",
                   err))
        return false;
      if (want_idx &&
          (!hip_try(hipMalloc(&D.ci_kv, (size_t)target_tok * aiw * sizeof(float)), "indexer kv",
                    err) ||
           !hip_try(hipMalloc(&D.ci_sc, (size_t)target_tok * aiw * sizeof(float)), "indexer sc",
                    err)))
        return false;
      if (!hip_try(hipMalloc(&D.c_lat, (size_t)target_tok * width * sizeof(float)),
                   "compressor latent", err) ||
          !hip_try(hipMalloc(&D.ci_ky, (size_t)target_tok * idx_dim * sizeof(float)),
                   "indexer keys", err))
        return false;
      D.c_cap_tok = target_tok;
    }
  }

  if (py_need && (D.c_py_cap < py_need || !D.c_py)) {
    const uint32_t target_py = std::max(py_need, D.c_py_cap);
    if (D.c_py && !D.is_bq_alias(D.c_py)) (void)hipFree(D.c_py);
    D.c_py = nullptr;
    D.c_py_cap = 0;
    const size_t c_base_end = D.is_bq_alias(D.c_kv) ? D.b_q_c_end : 0u;
    const size_t b_py = align256((size_t)target_py * sizeof(float));
    if (dense_arena_alias_enabled() && D.b_q && c_base_end + b_py <= c_limit) {
      D.c_py = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(D.b_q) + c_base_end);
      D.c_py_cap = target_py;
    } else {
      if (!hip_try(hipMalloc(&D.c_py, (size_t)target_py * sizeof(float)), "compressor flush y",
                   err))
        return false;
      D.c_py_cap = target_py;
    }
  }
  return true;
}

template <typename DevT>
static void shrink_comp_scratch_dev(DevT& D, uint32_t width) {
  if (!(D.is_bq_alias(D.c_kv) && D.c_cap_tok > kNarrowTok)) return;
  const bool want_csc = (D.c_sc != nullptr);
  const bool want_idx = (D.ci_kv != nullptr);
  const uint32_t w = width ? width : kFlashWidth;
  D.c_kv = nullptr;
  D.c_sc = nullptr;
  D.ci_kv = nullptr;
  D.ci_sc = nullptr;
  D.c_lat = nullptr;
  D.ci_ky = nullptr;
  if (D.is_bq_alias(D.c_py)) {
    D.c_py = nullptr;
    D.c_py_cap = 0u;
  }
  D.c_cap_tok = 0u;
  D.b_q_c_end = 0u;
  (void)ensure_comp_scratch(D, kNarrowTok, w, kIdxDim, want_csc, want_idx, 0u, nullptr);
}

inline bool idx_dyn_tile_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_IDX_DYN_TILE");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool idx_compact_alloc_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_IDX_COMPACT_ALLOC");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool kv_fuse_batch_norm_prefill_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_FUSE_BATCH_KV_NORM_PREFILL");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline bool prefill_fuse_hc_q8_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_PREFILL_FUSE_HC_Q8");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline uint32_t lmhead_fp8_max_t_cfg() {
  static const uint32_t max_t = []() -> uint32_t {
    const char* v = std::getenv("AFF_LMHEAD_FP8_MAX_T");
    if (!v || !*v) return 16u;
    const int t = std::atoi(v);
    if (t <= 1) return 1u;
    return t > 16 ? 16u : (uint32_t)t;
  }();
  return max_t;
}

inline bool draft_kv_fp8_wmma_enabled() {
  return AFF_CACHED_ENV_BOOL(draft_kv_fp8_wmma, []() {
    const char* v = std::getenv("AFF_DRAFT_KV_FP8_WMMA");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool lmhead_ps_v2_enabled() {
  return AFF_CACHED_ENV_BOOL(lmhead_ps_v2, []() {
    const char* v = std::getenv("AFF_LMHEAD_PS_V2");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool lmhead_ps_target_enabled() {
  return AFF_CACHED_ENV_BOOL(lmhead_ps_target, []() {
    const char* v = std::getenv("AFF_LMHEAD_PS_TARGET");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
}

inline bool lmhead_wmma_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_LMHEAD_WMMA");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline uint32_t lmhead_wmma_min_t_cfg() {
  static const uint32_t min_t = []() -> uint32_t {
    const char* v = std::getenv("AFF_LMHEAD_WMMA_MIN_T");
    if (!v || !*v) return 2u;
    const int t = std::atoi(v);
    if (t <= 1) return 1u;
    return t > 16 ? 16u : (uint32_t)t;
  }();
  return min_t;
}

inline float* b_qtm_qscales(uint16_t* b_qtm, uint32_t nh, uint32_t width, uint32_t nb) {
  const size_t q8_bytes = (size_t)nh * width * nb;
  const size_t aligned = (q8_bytes + 15u) & ~size_t(15u);
  return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(b_qtm) + aligned);
}

static bool launch_fp8_g128_head(const uint8_t* fp8, const uint16_t* sc, const float* x_tm,
                                 void* y, uint32_t nr_rows, uint32_t cols, uint32_t nt,
                                 uint32_t out_ld, int out_tm, hipStream_t st,
                                 bool out_bf16 = false, bool fp8_ps = false,
                                 bool is_draft = false) {
  if (!fp8 || !sc || (cols % 256u) != 0u || !nt) return false;
  const uint32_t max_t = lmhead_fp8_max_t_cfg();
  if (fp8_ps) {
    if ((nr_rows % 16u) != 0u) return false;
    const uint32_t min_t = is_draft ? lmhead_wmma_min_t_cfg() : lmhead_bf16_wmma_min_t_hip();
    for (uint32_t t0 = 0u; t0 < nt; t0 += max_t) {
      const uint32_t chunk = std::min<uint32_t>(max_t, nt - t0);
      const size_t elem_off = out_tm ? ((size_t)t0 * out_ld) : (size_t)t0;
      void* const dst = out_bf16 ? static_cast<void*>(static_cast<uint16_t*>(y) + elem_off)
                                 : static_cast<void*>(static_cast<float*>(y) + elem_off);
      if (chunk >= min_t) {
        if (is_draft) {
          if (lmhead_fp8_g128_ps_fp8_wmma_hip(fp8, sc, x_tm + (size_t)t0 * cols, dst, nr_rows, cols,
                                              chunk, out_ld, out_tm, out_bf16, st))
            continue;
        } else if (lmhead_ps_target_enabled()) {
          if (lmhead_fp8_g128_ps_bf16_wmma_hip(fp8, sc, x_tm + (size_t)t0 * cols, dst, nr_rows,
                                               cols, chunk, out_ld, out_tm, out_bf16, st))
            continue;
        }
      }
      for (uint32_t ti = 0u; ti < chunk; ++ti) {
        const size_t e_off = out_tm ? ((size_t)(t0 + ti) * out_ld) : (size_t)(t0 + ti);
        void* const d_ti = out_bf16 ? static_cast<void*>(static_cast<uint16_t*>(y) + e_off)
                                    : static_cast<void*>(static_cast<float*>(y) + e_off);
        if (!matvec_fp8_g128_ps_f32x_hip(fp8, sc, x_tm + (size_t)(t0 + ti) * cols, d_ti, nr_rows,
                                         cols, out_ld, out_tm, out_bf16, st))
          return false;
      }
    }
    return true;
  }
  for (uint32_t t0 = 0u; t0 < nt; t0 += max_t) {
    const uint32_t chunk = std::min<uint32_t>(max_t, nt - t0);
    const size_t elem_off = out_tm ? ((size_t)t0 * out_ld) : (size_t)t0;
    if (out_bf16) {
      uint16_t* const dst = static_cast<uint16_t*>(y) + elem_off;
      if (lmhead_wmma_enabled() && chunk >= lmhead_wmma_min_t_cfg()) {
        if (lmhead_fp8_g128_wmma_bf16_hip(fp8, sc, x_tm + (size_t)t0 * cols, dst, nr_rows, cols,
                                          chunk, out_ld, out_tm, st))
          continue;
      }
      if (!matvec_fp8_g128_multix_bf16_hip(fp8, sc, x_tm + (size_t)t0 * cols, dst, nr_rows, cols,
                                           chunk, out_ld, out_tm, st))
        return false;
    } else {
      float* const dst = static_cast<float*>(y) + elem_off;
      if (lmhead_wmma_enabled() && chunk >= lmhead_wmma_min_t_cfg()) {
        if (lmhead_fp8_g128_wmma_hip(fp8, sc, x_tm + (size_t)t0 * cols, dst, nr_rows, cols,
                                     chunk, out_ld, out_tm, st))
          continue;
      }
      if (!matvec_fp8_g128_multix_hip(fp8, sc, x_tm + (size_t)t0 * cols, dst, nr_rows, cols,
                                      chunk, out_ld, out_tm, st))
        return false;
    }
  }
  return true;
}

inline bool prefetch_beside_enabled() {
  return AFF_CACHED_ENV_BOOL(prefetch_beside, []() {
    const char* v = std::getenv("AFF_PREFETCH_BESIDE");
    return v && *v && std::strcmp(v, "0") != 0;
  }());
}

inline uint32_t prefetch_blocks_cfg() {
  return AFF_CACHED_ENV_U32(prefetch_blocks, []() -> uint32_t {
    const char* v = std::getenv("AFF_PREFETCH_BLOCKS");
    if (!v || !*v) return 16u;
    const int n = std::atoi(v);
    return n > 1 ? (uint32_t)n : 1u;
  }());
}

inline bool engram_wkv_nt_enabled() {
  return AFF_CACHED_ENV_BOOL(engram_wkv_nt, []() {
    const char* v = std::getenv("AFF_ENGRAM_WKV_NT");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool engram_64wg_enabled() {
  return AFF_CACHED_ENV_BOOL(engram_64wg, []() {
    const char* v = std::getenv("AFF_ENGRAM_64WG");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline bool dense_weight_slab_enabled() {
  return AFF_CACHED_ENV_BOOL(dense_weight_slab, []() {
    const char* v = std::getenv("AFF_DENSE_WEIGHT_SLAB");
    return !v || !*v || std::strcmp(v, "0") != 0;
  }());
}

inline size_t align_up_sz(size_t v, size_t a) {
  return (v + a - 1u) & ~(a - 1u);
}

template <typename DevT>
inline bool weight_slab_owns(const DevT& D, const void* p) {
  if (!p) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  for (const auto& sl : D.weight_slabs) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(sl.base);
    if (sl.base && addr >= base && addr < base + sl.cap) return true;
  }
  return false;
}

template <typename DevT>
inline bool runtime_slab_owns(const DevT& D, const void* p) {
  if (!p) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  for (const auto& sl : D.runtime_slabs) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(sl.base);
    if (sl.base && addr >= base && addr < base + sl.cap) return true;
  }
  return false;
}

struct RuntimeAllocItem {
  void** out = nullptr;
  size_t bytes = 0;
  bool zero = false;
};

template <typename DevT>
inline bool runtime_slab_alloc(DevT& D, const RuntimeAllocItem* items, size_t n,
                               const char* tag, std::string* err, bool finegrained = false) {
  size_t total = 0;
  bool any_zero = false;
  for (size_t i = 0; i < n; ++i) {
    if (!items[i].out || !items[i].bytes) continue;
    total += align_up_sz(items[i].bytes, 256u);
    any_zero |= items[i].zero;
  }
  if (!total) return true;
  uint8_t* base = nullptr;
  const hipError_t e = finegrained
      ? hipExtMallocWithFlags(reinterpret_cast<void**>(&base), total, hipDeviceMallocFinegrained)
      : hipMalloc(reinterpret_cast<void**>(&base), total);
  if (!hip_try(e, tag, err) || !base) return false;
  if (any_zero) AFF_HIP_CHECK(hipMemset(base, 0, total));
  size_t off = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!items[i].out || !items[i].bytes) continue;
    *items[i].out = base + off;
    off += align_up_sz(items[i].bytes, 256u);
  }
  D.runtime_slabs.push_back(typename DevT::RuntimeSlab{base, total, finegrained});
  return true;
}

template <typename DevVecT>
inline bool all_ranks_p2p_ok(const DevVecT& devs) {
  const size_t R = devs.size();
  for (size_t d = 0; d < R; ++d) {
    for (size_t rr = 0; rr < R; ++rr) {
      if (d != rr && !p2p_peer_access_ok(devs[d].id, devs[rr].id)) return false;
    }
  }
  return true;
}

// Consolidate finegrained P2P buffers (Markov top-1, MoE route mirror, vocab argmax) into a
// single KFD finegrained allocation per device so sub-2 MiB allocations share one BO.
template <typename DevT>
inline bool p2p_fg_slab_alloc_dev(DevT& D, bool is_rank0, bool need_mk, bool need_route,
                                  bool need_head, std::string* err, bool need_eng = false) {
  std::vector<RuntimeAllocItem> fg_items;
  fg_items.reserve(9);
  if (need_mk && !D.b_mk_fg && !D.b_mk_flag) {
    const size_t fg_cnt = 2u * kNarrowTok * (kMaxRanks - 1u);
    fg_items.push_back({reinterpret_cast<void**>(&D.b_mk_fg), fg_cnt * sizeof(uint64_t), true});
    fg_items.push_back(
        {reinterpret_cast<void**>(&D.b_mk_flag), fg_cnt * sizeof(unsigned int), true});
  }
  if (need_route && !D.m_route_fg && !D.route_fg_eager_flag && !D.route_fg_graph_flag) {
    const size_t flag_bytes = (size_t)kMaxRanks * DevT::kRouteSlots * sizeof(unsigned long long);
    fg_items.push_back({&D.m_route_fg, DevT::kRouteFgSlotStride * DevT::kRouteSlots, false});
    fg_items.push_back({reinterpret_cast<void**>(&D.route_fg_eager_flag), flag_bytes, true});
    fg_items.push_back({reinterpret_cast<void**>(&D.route_fg_graph_flag), flag_bytes, true});
  }
  if (need_head && is_rank0 && !D.b_apeer_fg && !D.b_amx_fg_flag) {
    const size_t apeer_bytes =
        std::max<size_t>(4096u, (kMaxRanks - 1u) * 2u * kNarrowTok * sizeof(float));
    const size_t fl_bytes = (size_t)kMaxRanks * sizeof(unsigned long long);
    fg_items.push_back({reinterpret_cast<void**>(&D.b_apeer_fg), apeer_bytes, false});
    fg_items.push_back({reinterpret_cast<void**>(&D.b_amx_fg_flag), fl_bytes, true});
  }
  if (need_eng && !D.eng_fg_rx && !D.eng_fg_flag && !D.eng_fg_done_flag) {
    fg_items.push_back(
        {reinterpret_cast<void**>(&D.eng_fg_rx), DevT::kEngFgRxBytes, false});
    fg_items.push_back(
        {reinterpret_cast<void**>(&D.eng_fg_flag), sizeof(unsigned long long), true});
    fg_items.push_back(
        {reinterpret_cast<void**>(&D.eng_fg_done_flag), sizeof(unsigned long long), true});
  }
  if (fg_items.empty()) return true;
  return runtime_slab_alloc(D, fg_items.data(), fg_items.size(), "p2p finegrained slab", err,
                            /*finegrained=*/true);
}

struct WeightSlabMark {
  size_t dev_idx = 0;
  size_t slab_idx = 0;
  size_t prev_used = 0;
  size_t end_used = 0;
};

template <typename DevT>
inline bool weight_slab_can_fit(const DevT& D, size_t bytes, size_t align = 256u) {
  if (!bytes) return true;
  if (!dense_weight_slab_enabled()) return false;
  for (const auto& sl : D.weight_slabs) {
    const size_t off = align_up_sz(sl.used, align);
    if (off + bytes <= sl.cap) return true;
  }
  return false;
}

template <typename DevT, typename PtrT>
inline bool dense_weight_alloc(DevT& D, size_t dev_idx, size_t bytes,
                               size_t freeb_hint, size_t headroom, PtrT** out,
                               std::vector<WeightSlabMark>* marks = nullptr,
                               size_t align = 256u) {
  if (!out) return false;
  *out = nullptr;
  if (!bytes) return true;
  constexpr size_t kSlabGran = 2u << 20;
  constexpr size_t kSlabChunk = 32u << 20;
  // Tensors > 16 MiB that already align to exact 2 MiB KFD BOs (e.g., 16/20 MiB attn projections)
  // suffer zero BO tail waste on direct hipMalloc and avoid fragmenting 32 MiB shared slabs.
  const bool exact_large_bo = (bytes > (16u << 20)) && ((bytes & (kSlabGran - 1u)) == 0u);
  if (dense_weight_slab_enabled() && !exact_large_bo) {
    size_t best_idx = SIZE_MAX;
    size_t best_off = 0;
    size_t best_slack = SIZE_MAX;
    for (size_t i = 0; i < D.weight_slabs.size(); ++i) {
      const auto& sl = D.weight_slabs[i];
      const size_t off = align_up_sz(sl.used, align);
      if (off + bytes <= sl.cap) {
        const size_t slack = sl.cap - (off + bytes);
        if (slack < best_slack) {
          best_slack = slack;
          best_idx = i;
          best_off = off;
          if (slack == 0) break;
        }
      }
    }
    if (best_idx != SIZE_MAX) {
      auto& sl = D.weight_slabs[best_idx];
      const size_t prev_u = sl.used;
      sl.used = best_off + bytes;
      *out = reinterpret_cast<PtrT*>(sl.base + best_off);
      if (marks) {
        marks->push_back(WeightSlabMark{dev_idx, best_idx, prev_u, sl.used});
      }
      return true;
    }
    const size_t min_cap = align_up_sz(bytes, kSlabGran);
    size_t cap = std::max<size_t>(kSlabChunk, min_cap);
    if (freeb_hint < cap + headroom) cap = min_cap;
    uint8_t* base = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&base), cap) != hipSuccess || !base) {
      if (cap > min_cap) {
        cap = min_cap;
        if (hipMalloc(reinterpret_cast<void**>(&base), cap) != hipSuccess || !base) base = nullptr;
      }
    }
    if (base) {
      const size_t idx = D.weight_slabs.size();
      D.weight_slabs.push_back(typename DevT::WeightSlab{base, cap, bytes});
      *out = reinterpret_cast<PtrT*>(base);
      if (marks) {
        marks->push_back(WeightSlabMark{dev_idx, idx, 0u, bytes});
      }
      return true;
    }
  }
  return hipMalloc(reinterpret_cast<void**>(out), bytes) == hipSuccess && *out != nullptr;
}

struct RouterOwnerCfg {
  bool split = false;
  size_t fixed = 0;
};

template <typename DevVecT>
inline RouterOwnerCfg resolve_router_owner(const DevVecT& devs) {
  if (devs.size() < 2u) return {false, 0u};
  const char* env = std::getenv("AFF_ROUTER_RANK");
  if (!env || !*env || std::strcmp(env, "split") == 0) return {true, 0u};
  if (std::strcmp(env, "auto") != 0) {
    char* end = nullptr;
    const long idx = std::strtol(env, &end, 10);
    if (end != env && *end == '\0' && idx >= 0 && (size_t)idx < devs.size())
      return {false, (size_t)idx};
  }
  size_t best = 0u;
  uint64_t best_free = 0u;
  for (size_t d = 0; d < devs.size(); ++d) {
    uint64_t fb = 0u, tb = 0u;
    if (hip_free_vram_checked(devs[d].id, &fb, &tb) && (d == 0u || fb > best_free)) {
      best_free = fb;
      best = d;
    }
  }
  return {false, best};
}

template <typename ShardT, typename DevT>
inline void free_shard_bufs(ShardT& sh, const DevT& D) {
  auto free_if = [&](auto*& p) {
    if (p && !weight_slab_owns(D, p)) (void)hipFree(p);
    p = nullptr;
  };
  if (sh.data && !sh.is_uva && !weight_slab_owns(D, sh.data)) (void)hipFree(sh.data);
  sh.data = nullptr;
  sh.is_uva = false;
  free_if(sh.scales);
  free_if(sh.fp8_data);
  free_if(sh.fp8_scales);
  sh.fp8_ps = false;
  free_if(sh.w4_data);
  free_if(sh.w4_scales);
  free_if(sh.b12_sm);
  free_if(sh.b12_exp4);
  free_if(sh.b12_mexp);
  free_if(sh.b12_esc_off);
  free_if(sh.b12_esc_col);
  free_if(sh.b12_esc_val);
  sh.b12_n_esc = 0;
}

void DenseGpu::release_sampler_staging() {
  if (smp_slab_) {
    (void)hipFree(smp_slab_);
    smp_slab_ = nullptr;
    smp_ctrl_ = nullptr;
    smp_out_ = nullptr;
  } else if (!smp_uva_mapped_) {
    for (void* p : {smp_ctrl_, smp_out_}) if (p) (void)hipFree(p);
    smp_ctrl_ = nullptr;
    smp_out_ = nullptr;
  } else {
    smp_ctrl_ = nullptr;
    smp_out_ = nullptr;
  }
  if (smp_uva_mapped_) {
    if (smp_uva_owns_alloc_ && smp_h_ctrl_) (void)hipHostFree(smp_h_ctrl_);
  } else {
    if (smp_h_ctrl_) (void)hipHostFree(smp_h_ctrl_);
    if (smp_h_out_) (void)hipHostFree(smp_h_out_);
  }
  smp_h_ctrl_ = nullptr;
  smp_h_out_ = nullptr;
  smp_uva_mapped_ = false;
  smp_uva_owns_alloc_ = false;
  smp_cap_ = 0u;
}

DenseGpu::~DenseGpu() {
  if (!impl_) return;
  invalidate_draft_graphs();
  if (impl_->h_embed_pinned) {
    (void)hipHostFree(impl_->h_embed_pinned);
    impl_->h_embed_pinned = nullptr;
    impl_->d_embed_uva = nullptr;
  }
  if (impl_->tp.ready) {
    tp_free(&impl_->tp);
    aff_invalidate_tls_device();
  }
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    (void)aff_set_device_force(D.id);
    for (Entry& e : ent_) free_shard_bufs(e.sh[d], D);
    // Non-owning aliases: b_conf==b_ids, b_htm==b_q, b_heads==b_qtm, and under
    // AFF_DENSE_ARENA_ALIAS[_V2] b_emb==b_y, b_head==b_u, b_u==b_qtm, b_qr in b_g,
    // fsplit.o==b_y, i_bsc==b_y, plus {e_*, c_*, c_py, i_*} inside b_q.
    D.b_conf = nullptr;
    D.h_conf = nullptr;
    D.b_htm = nullptr;
    D.b_heads = nullptr;
    if (D.b_emb == D.b_y) D.b_emb = nullptr;
    if (D.b_head == D.b_u) D.b_head = nullptr;
    if (D.b_u == reinterpret_cast<float*>(D.b_qtm)) D.b_u = nullptr;
    if (D.b_head == reinterpret_cast<float*>(D.b_qtm)) D.b_head = nullptr;
    if (D.b_g && D.b_qr && D.b_qr >= D.b_g &&
        D.b_qr < D.b_g + (size_t)b_g_cap_ * (b_cap_ ? b_cap_ : b_nb_))
      D.b_qr = nullptr;
    if (D.b_g == D.b_block) D.b_g = nullptr;
    if (D.b_dx == D.b_q) D.b_dx = nullptr;
    if (D.fsplit.o == D.b_y) D.fsplit.o = nullptr;
    if (D.i_bsc == D.b_y) D.i_bsc = nullptr;
    auto free_rt = [&](auto*& p) {
      if (p && !runtime_slab_owns(D, p) && !weight_slab_owns(D, p) && !D.is_bq_alias(p))
        (void)hipFree(p);
      p = nullptr;
    };
    if (D.e_stage_buf[1] && D.e_stage_buf[1] != D.e_stage_buf[0]) {
      free_rt(D.e_stage_buf[1]);
    } else {
      D.e_stage_buf[1] = nullptr;
    }
    free_rt(D.e_stage_buf[0]);
    D.e_stage = nullptr;
    for (float** p : {&D.e_in, &D.e_out,
                      &D.c_kv, &D.c_sc, &D.ci_kv, &D.ci_sc, &D.c_lat, &D.ci_ky, &D.c_py,
                      &D.i_q, &D.i_qs, &D.i_w, &D.i_sc}) {
      free_rt(*p);
    }
    free_rt(D.i_q8);
    free_rt(D.i_bsc);
    free_rt(D.i_nc);
    free_rt(D.i_ncb);
    free_rt(D.a_cand);
    free_rt(D.b_cand);
    free_rt(D.a_cand_ids);
    free_rt(D.a_cand_n);
    free_rt(D.b_cand_ids);
    free_rt(D.b_cand_n);
    float** const bufs[] = {
      &D.d_g, &D.d_u, &D.d_a, &D.d_p, &D.d_x, &D.d_y,
      &D.d_hc, &D.d_hc_next, &D.d_pre, &D.d_pre_prev, &D.d_post, &D.d_comb, &D.d_mix, &D.d_cur,
      &D.d_norm, &D.d_block, &D.d_gpart, &D.d_mpart, &D.d_qrn,
      &D.a_q, &D.a_out, &D.d_rlog,
      &D.b_mix, &D.b_pre, &D.b_pre_prev, &D.b_post, &D.b_comb, &D.b_cur, &D.b_norm, &D.b_block,
      &D.b_hcp, &D.b_emb, &D.b_q, &D.b_hinv, &D.b_kv, &D.b_qr, &D.b_g, &D.b_u, &D.b_y, &D.b_tm,
      &D.b_head, &D.b_amx, &D.mk_w2_norm, &D.b_dx, &D.b_dm};
    for (float** p : bufs) free_rt(*p);
    for (uint16_t** p : {&D.b_hc, &D.b_hc_next, &D.b_qtm, &D.b_noise_bf16, &D.b_mw1_row})
      free_rt(*p);
    for (float* p : D.vec) if (p && !weight_slab_owns(D, p)) (void)hipFree(p);
    for (uint16_t* p : D.router) if (p && !weight_slab_owns(D, p)) (void)hipFree(p);
    for (float* p : D.a_sink) if (p && !weight_slab_owns(D, p)) (void)hipFree(p);
    for (auto& sl : D.weight_slabs) if (sl.base) { (void)hipFree(sl.base); sl.base = nullptr; }
    D.weight_slabs.clear();
    for (float* p : D.b_tap_s) if (p) (void)hipFree(p);
    if (D.a_raw_slab) {
      (void)hipFree(D.a_raw_slab);
      D.a_raw_slab = nullptr;
    } else {
      for (auto& v : D.a_raw_s) for (uint8_t* p : v) if (p) (void)hipFree(p);
    }
    for (size_t sl = 0; sl < D.a_comp_s.size(); ++sl) {
      for (size_t l = 0; l < D.a_comp_s[sl].size(); ++l) {
        const bool is_vmem = sl < D.a_comp_span_s.size() && l < D.a_comp_span_s[sl].size() &&
                             D.a_comp_span_s[sl][l].reserved();
        if (is_vmem) D.a_comp_span_s[sl][l].release();
        else if (D.a_comp_s[sl][l]) (void)hipFree(D.a_comp_s[sl][l]);
      }
    }
    for (size_t sl = 0; sl < D.a_idx8_s.size(); ++sl) {
      for (size_t l = 0; l < D.a_idx8_s[sl].size(); ++l) {
        const bool is_vmem = sl < D.a_idx8_span_s.size() && l < D.a_idx8_span_s[sl].size() &&
                             D.a_idx8_span_s[sl][l].reserved();
        if (is_vmem) D.a_idx8_span_s[sl][l].release();
        else free_rt(D.a_idx8_s[sl][l]);
      }
    }
    for (size_t sl = 0; sl < D.a_idxs_s.size(); ++sl) {
      for (size_t l = 0; l < D.a_idxs_s[sl].size(); ++l) {
        const bool is_vmem = sl < D.a_idxs_span_s.size() && l < D.a_idxs_span_s[sl].size() &&
                             D.a_idxs_span_s[sl][l].reserved();
        if (is_vmem) D.a_idxs_span_s[sl][l].release();
        else free_rt(D.a_idxs_s[sl][l]);
      }
    }
    for (auto& v : D.c_hkv_s)  for (float*& p : v) free_rt(p);
    for (auto& v : D.c_hsc_s)  for (float*& p : v) free_rt(p);
    for (auto& v : D.ci_hkv_s) for (float*& p : v) free_rt(p);
    for (auto& v : D.ci_hsc_s) for (float*& p : v) free_rt(p);
    for (float*& p : D.c_norm)  free_rt(p);
    for (float*& p : D.ci_norm) free_rt(p);
    for (float*& p : D.c_ape)   free_rt(p);
    for (float*& p : D.ci_ape)  free_rt(p);
    for (float*& p : D.c_pend)  free_rt(p);
    free_rt(D.a_allow);
    free_rt(D.fsplit.o);
    free_rt(D.fsplit.ml);
    free_rt(D.topk.hist);
    free_rt(D.topk.state);
    free_rt(D.topk.tie);
    free_rt(D.a_adm);
    free_rt(D.a_admn);
    free_rt(D.b_adm);
    free_rt(D.b_admn);
    free_rt(D.b_mbest);
    free_rt(D.b_mpeer);
    free_rt(D.b_mk_fg);
    free_rt(D.b_mk_flag);
    free_rt(D.b_ids);
    if (D.h_ids) (void)hipHostFree(D.h_ids);
    for (hipEvent_t& e : D.ev_mk) if (e) (void)hipEventDestroy(e);
    if (D.ev_amx) (void)hipEventDestroy(D.ev_amx);
    free_rt(D.b_apeer);
    free_rt(D.b_apeer_fg);
    free_rt(D.b_amx_fg_flag);
    free_rt(D.b_hids);
    if (D.h_hids) (void)hipHostFree(D.h_hids);
    free_rt(D.b_pen);
    if (D.h_pen) (void)hipHostFree(D.h_pen);
    D.tok.free();
    if (D.h_y) (void)hipHostFree(D.h_y);
    if (D.h_norm) (void)hipHostFree(D.h_norm);
    if (D.h_last_head) (void)hipHostFree(D.h_last_head);
    if (D.h_tm) (void)hipHostFree(D.h_tm);
    free_rt(D.b_allow);
    norm_q8_invalidate_dev(D.id);
    free_rt(D.q8);
    free_rt(D.qs);
    free_rt(D.q8_sw);
    free_rt(D.qs_sw);
    for (StageRing* r : {&D.ncomp, &D.ncomp_idx, &D.ncomp_idxb, &D.rsel, &D.rres})
      r->free();
    free_rt(D.b_ncomp);
    // b_rwt/b_rn alias interior offsets of b_rsel; h_rwt/h_rn alias interior offsets of h_rsel.
    free_rt(D.b_rsel);
    free_rt(D.b_rbias);
    free_rt(D.b_rres);
    free_rt(D.b_rarrive);
    free_rt(D.m_ring);
    free_rt(D.m_ring_dec);
    free_rt(D.m_route_fg);
    free_rt(D.route_fg_eager_flag);
    free_rt(D.route_fg_graph_flag);
    free_rt(D.route_prod_seq);
    free_rt(D.route_cons_seq);
    free_rt(D.eng_fg_rx);
    free_rt(D.eng_fg_flag);
    free_rt(D.eng_fg_done_flag);
    free_rt(D.eng_seq);
    free_rt(D.b_draft_dyn_pos);
    for (auto& sl : D.runtime_slabs) if (sl.base) { (void)hipFree(sl.base); sl.base = nullptr; }
    D.runtime_slabs.clear();
    for (void*& ev : D.ev_route) if (ev) { (void)hipEventDestroy((hipEvent_t)ev); ev = nullptr; }
    for (void*& ev : D.ev_route_cons) if (ev) { (void)hipEventDestroy((hipEvent_t)ev); ev = nullptr; }
    if (D.h_rsel) (void)hipHostFree(D.h_rsel);
    for (auto& s : D.stg) {
      if (s.h) (void)hipHostFree(s.h);
      if (s.ev) (void)hipEventDestroy(s.ev);
    }
    if (D.ev_sx) (void)hipEventDestroy(D.ev_sx);
    if (D.ev_sd) (void)hipEventDestroy(D.ev_sd);
    if (D.ev_hot_sync) (void)hipEventDestroy(D.ev_hot_sync);
    if (D.ev_eng) (void)hipEventDestroy(D.ev_eng);
    if (D.ev_eng_done) (void)hipEventDestroy(D.ev_eng_done);
    if (D.ev_idx) (void)hipEventDestroy(D.ev_idx);
    if (D.ev_idx_read) (void)hipEventDestroy(D.ev_idx_read);
    if (D.sstream) {
      batch_splitk_release_hip(D.sstream);
      (void)hipStreamDestroy(D.sstream);
    }
    batch_splitk_release_hip(D.stream);
    if (D.stream) (void)hipStreamDestroy(D.stream);
    D.h_drain_seq = nullptr;
    D.d_drain_seq = nullptr;
    D.d_draft_stage[0] = nullptr;
    D.d_draft_stage[1] = nullptr;
  }
  impl_->eng.free(impl_->dev);
  impl_->eng_dec.free(impl_->dev);
  impl_->emb_shared.free(impl_->dev);
  impl_->emb_dec_shared.free(impl_->dev);
  for (Entry& e : ent_) {
    if (e.uva_host) { (void)hipHostFree(e.uva_host); e.uva_host = nullptr; }
  }
  if (!impl_->dev.empty()) (void)aff_set_device_force(impl_->dev[0].id);
  release_sampler_staging();
  if (impl_->coherent_host_base) {
    (void)hipHostFree(impl_->coherent_host_base);
    impl_->coherent_host_base = nullptr;
    impl_->coherent_host_bytes = 0;
    impl_->coherent_host_ctrl = nullptr;
    impl_->coherent_dev_ctrl = nullptr;
    impl_->h_draft_stage[0] = nullptr;
    impl_->h_draft_stage[1] = nullptr;
    impl_->coherent_host_out = nullptr;
    impl_->coherent_dev_out = nullptr;
  }
  delete impl_;
  impl_ = nullptr;
}

// How many logical ranks to run, and which physical device backs each.
//
// AFF_LOGICAL_RANKS oversubscribes: N ranks are dealt round-robin over the cards that are actually
// present, so a two-card box can execute the N-rank sharding math, the N-way collective and the
// placement engine's per-rank loops at N=4 and N=8. Two ranks on one card get their own streams and
// their own allocations, so every protocol runs for real — a "peer" that happens to be the same
// device is a local write, which is the degenerate case and not a skipped one.
//
// It is a CORRECTNESS instrument and says nothing about speed: the ranks contend for one card's
// bandwidth and each still pays the full per-rank VRAM. Nothing in the shipping path reads it.
static size_t rank_plan(const std::vector<int>& devs, size_t want, std::vector<int>* out) {
  size_t use = want ? std::min(want, devs.size()) : devs.size();
  bool logical = false;
  if (const char* s = std::getenv("AFF_LOGICAL_RANKS")) {
    const long n = std::strtol(s, nullptr, 10);
    if (n > 0) { use = (size_t)n; logical = true; }
  }
  if (use > kMaxRanks) {
    ui::err("%zu ranks requested, this build's tables hold %zu — using %zu. Raise kMaxRanks in "
            "dense_gpu.h to go wider.\n", use, kMaxRanks, kMaxRanks);
    use = kMaxRanks;
  }
  out->resize(use);
  for (size_t r = 0; r < use; ++r) (*out)[r] = devs[r % devs.size()];
  if (logical)
    ui::err("AFF_LOGICAL_RANKS: %zu logical ranks over %zu physical cards. This is a correctness "
            "harness — timings from it mean nothing.\n", use, devs.size());
  return use;
}

bool DenseGpu::ensure_single_arena(Impl& I, size_t d) {
  Impl::Dev& D = I.dev[d];
  if (D.single_ready) return true;
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  const RuntimeAllocItem items[] = {
    {reinterpret_cast<void**>(&D.d_x), I.single_max_cols * sizeof(float), false},
    {reinterpret_cast<void**>(&D.d_y), I.single_max_rows * sizeof(float), false},
    {reinterpret_cast<void**>(&D.d_g), I.single_max_rows * sizeof(float), false},
    {reinterpret_cast<void**>(&D.d_u), I.single_max_rows * sizeof(float), false},
    {reinterpret_cast<void**>(&D.d_a), I.single_max_rows * sizeof(float), false},
    {reinterpret_cast<void**>(&D.d_p), I.single_max_rows * sizeof(float), false},
  };
  if (!runtime_slab_alloc(D, items, 6, "single-token arena", nullptr)) return false;
  if (hipHostMalloc(&D.h_y, I.single_max_rows * sizeof(float), hipHostMallocDefault) != hipSuccess)
    return false;
  for (auto& s : D.stg) {
    if (hipHostMalloc(&s.h, I.single_max_cols * sizeof(float), hipHostMallocDefault) != hipSuccess)
      return false;
  }
  D.single_ready = true;
  return true;
}

bool DenseGpu::ensure_single_attn(size_t d) {
  if (!attn_ok_) return true;
  Impl::Dev& D = impl_->dev[d];
  if (D.a_q && D.a_out && D.a_allow) return true;
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  const size_t q_bytes = (size_t)a_hpr_ * a_width_ * sizeof(float);
  const size_t allow_bytes = a_maxcomp_ ? a_maxcomp_ : 1u;
  const RuntimeAllocItem items[] = {
    {reinterpret_cast<void**>(&D.a_q), D.a_q ? 0u : q_bytes, false},
    {reinterpret_cast<void**>(&D.a_out), D.a_out ? 0u : q_bytes, false},
    {reinterpret_cast<void**>(&D.a_allow), D.a_allow ? 0u : allow_bytes, false},
  };
  return runtime_slab_alloc(D, items, 3, "single-token attn", nullptr);
}

bool DenseGpu::ensure_shexp_stream(size_t d) {
  Impl::Dev& D = impl_->dev[d];
  if (D.sstream) return true;
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  if (hipStreamCreate(&D.sstream) != hipSuccess) return false;
  constexpr size_t kSplitKSidePeakFloats = 262144u;  // 1.00 MiB for overlapped shexp
  (void)batch_splitk_reserve_hip(kSplitKSidePeakFloats, D.sstream);
  return true;
}

bool DenseGpu::init(uint64_t max_rows, uint64_t max_cols, std::string* err, size_t want_ranks) {
  static_assert(kMaxRanks == (size_t)kMaxGpuDevices, "per-rank and per-device tables must agree");
  const std::vector<int> devs = gfx12_devices();
  if (devs.empty()) {
    if (err)
      *err = std::string("no ") + AFF_GPU_ARCH + " GPU found (of " +
             std::to_string(hip_device_count()) + " HIP devices)";
    // Name every card that was enumerated and rejected, so "found 0" with two cards installed is
    // diagnosable rather than mysterious.
    report_rejected_devices();
    return false;
  }
  std::vector<int> plan;
  const size_t use = rank_plan(devs, want_ranks, &plan);

  // Host-side spin-waiting instead of blocking on the completion interrupt lands inside the
  // run-to-run spread. Do not re-try it.

  impl_ = new Impl();
  impl_->dev.resize(use);
  impl_->single_max_rows = max_rows;
  impl_->single_max_cols = max_cols;
  // Every per-sequence vector is slot-major; give each its outer dimension before anything
  // indexes [slot_]. n_slots_ is 1 unless --slots raised it.
  init_slot_keys();
  for (auto& D : impl_->dev) {
    D.a_raw_s.resize(n_slots_);   D.a_comp_s.resize(n_slots_);
    D.a_comp_span_s.resize(n_slots_);
    D.a_idx8_s.resize(n_slots_);  D.a_idxs_s.resize(n_slots_);
    D.a_idx8_span_s.resize(n_slots_); D.a_idxs_span_s.resize(n_slots_);
    D.c_hkv_s.resize(n_slots_);   D.c_hsc_s.resize(n_slots_);
    D.ci_hkv_s.resize(n_slots_);  D.ci_hsc_s.resize(n_slots_);
  }
  const bool defer_single = skip_single_arena_enabled();
  const size_t coh_seq_area = align_up_sz(use * 64u, 256u);
  const size_t coh_ctrl_b = align_up_sz(sizeof(SmpCtrlBuf), 256u);
  const size_t coh_out_b = align_up_sz((size_t)kNarrowTok * sizeof(SpecDraw), 256u);
  const size_t coh_draft_stride = align_up_sz(sizeof(DraftMappedStagePod), 256u);
  const size_t coh_draft_off = coh_seq_area + coh_ctrl_b + coh_out_b;
  const size_t coh_total = align_up_sz(coh_draft_off + 2u * coh_draft_stride, 4096u);
  for (size_t d = 0; d < use; ++d) {
    impl_->dev[d].id = plan[d];
    AFF_HIP_CHECK(aff_set_device_force(plan[d]));
    aff::aff_hip_apply_device_spin_flag(plan[d]);
    // Each rank only ever writes its own row slice, but sizing to the full width keeps the
    // arithmetic obvious and costs half a megabyte.
    AFF_HIP_CHECK(hipStreamCreate(&impl_->dev[d].stream));
    if (d == 0 && !impl_->coherent_host_base) {
      void* h_base = nullptr;
      if (hipHostMalloc(&h_base, coh_total,
                        hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable) ==
              hipSuccess &&
          h_base) {
        std::memset(h_base, 0, coh_total);
        impl_->coherent_host_base = h_base;
        impl_->coherent_host_bytes = coh_total;
        void* d0_base = nullptr;
        if (hipHostGetDevicePointer(&d0_base, h_base, 0) == hipSuccess && d0_base) {
          impl_->coherent_host_ctrl = static_cast<uint8_t*>(h_base) + coh_seq_area;
          impl_->coherent_dev_ctrl = static_cast<uint8_t*>(d0_base) + coh_seq_area;
          impl_->coherent_host_out = static_cast<uint8_t*>(h_base) + coh_seq_area + coh_ctrl_b;
          impl_->coherent_dev_out = static_cast<uint8_t*>(d0_base) + coh_seq_area + coh_ctrl_b;
          impl_->h_draft_stage[0] = reinterpret_cast<DraftMappedStagePod*>(
              static_cast<uint8_t*>(h_base) + coh_draft_off);
          impl_->h_draft_stage[1] = reinterpret_cast<DraftMappedStagePod*>(
              static_cast<uint8_t*>(h_base) + coh_draft_off + coh_draft_stride);
        } else {
          (void)hipGetLastError();
        }
      } else {
        (void)hipGetLastError();
      }
    }
    if (impl_->coherent_host_base) {
      void* d_base = nullptr;
      if (hipHostGetDevicePointer(&d_base, impl_->coherent_host_base, 0) == hipSuccess && d_base) {
        impl_->dev[d].h_drain_seq = reinterpret_cast<uint64_t*>(
            static_cast<uint8_t*>(impl_->coherent_host_base) + d * 64u);
        impl_->dev[d].d_drain_seq =
            reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(d_base) + d * 64u);
        impl_->dev[d].d_draft_stage[0] = static_cast<uint8_t*>(d_base) + coh_draft_off;
        impl_->dev[d].d_draft_stage[1] =
            static_cast<uint8_t*>(d_base) + coh_draft_off + coh_draft_stride;
      } else {
        (void)hipGetLastError();
      }
    }
    // The trace watches ONE card's stream. Its events are created here, not lazily: an event
    // belongs to the device current at creation and may only be recorded on that device's stream.
    // Read a slot the two cards run differently (`reduce`) as "somebody waited", not as a cost.
    if (d == 0) trace::g_trace.bind(impl_->dev[d].stream);

    // Intermediates are bounded by the widest thing a fused chain carries: n_head*qk_width for the
    // query path, moe_inter for the shared expert. max_rows covers both.
    impl_->dev[d].cap_mid = max_rows;
    for (auto& s : impl_->dev[d].stg) {
      AFF_HIP_CHECK(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming));
    }
    if (!defer_single) {
      if (!ensure_single_arena(*impl_, d)) {
        if (err) *err = "hipMalloc single-token arena";
        return false;
      }
    }
    // hipEventDisableTiming: nothing asks these for elapsed time, and the timing variant costs a
    // host-visible timestamp write on every record, twice a layer a rank.
    //
    // ONE side stream serves both users. Within a layer the KV commit is issued, joined by
    // attn_run, and only then does shexp queue behind it, so sstream's FIFO order is program order
    // and neither user waits on the other.
    AFF_HIP_CHECK(hipEventCreateWithFlags(&impl_->dev[d].ev_sx, hipEventDisableTiming));
    AFF_HIP_CHECK(hipEventCreateWithFlags(&impl_->dev[d].ev_sd, hipEventDisableTiming));
    AFF_HIP_CHECK(hipEventCreateWithFlags(&impl_->dev[d].ev_hot_sync, hipEventDisableTiming));
    // Pre-allocate per-stream Split-K buffers to exact 2.00 MiB (524288 floats total incl.
    // 1028-float header: 1024 Split-K counters + 4 HCN barrier words) so steady-state decode GEMMs
    // fit inside a single 2 MiB KFD BO.
    constexpr size_t kSplitKMainPeakFloats = 523260u;
    (void)batch_splitk_reserve_hip(kSplitKMainPeakFloats, impl_->dev[d].stream);
  }
  st_.ranks = use;
  {
    const RouterOwnerCfg rcfg = resolve_router_owner(impl_->dev);
    impl_->router_split = rcfg.split;
    impl_->router_owner = rcfg.fixed;
    impl_->router_owners.clear();
  }

  // The all-reduce runs on the ENGINE's streams: the reduction consumes what the previous kernel
  // on that stream produced, and a separate stream would need an event pair per call — 86 a token
  // to express an ordering the stream already had. batch_init grows it for a wider chunk.
  std::string terr;
  const bool tp_ok =
      tp_init(&impl_->tp, max_cols, &terr, impl_->streams(), impl_->dev.size(), plan.data());
  aff_invalidate_tls_device();
  if (!tp_ok) {
    if (err) *err = "tp_init: " + terr;
    return false;
  }
  return true;
}

// n floats on each rank, summed, left on both. Enqueued on the ranks' own streams and NOT waited
// on: the caller's next kernel on that stream is already ordered behind it, and the one place a
// result has to reach the host synchronises there anyway.
void DenseGpu::reduce(float* const in[kMaxRanks], float* const out[kMaxRanks], uint64_t n) {
  AFF_TRACE(19);
  if (!impl_ || !impl_->tp.ready || !n) return;
  tp_all_reduce(impl_->tp, in, out, (size_t)n);
  aff_invalidate_tls_device();
}

Model::DenseOps DenseGpu::ops() {
  Model::DenseOps o;
  o.ctx = this;
  o.reg = &DenseGpu::reg_cb;
  o.mv  = &DenseGpu::mv_cb;
  o.mvg = &DenseGpu::mvg_cb;
  o.mv_multi = &DenseGpu::mv_multi_cb;
  o.attn_pre = &DenseGpu::attn_pre_cb;
  o.comp_collect = &DenseGpu::comp_collect_cb;
  o.shexp = &DenseGpu::shexp_cb;
  o.shexp_collect = &DenseGpu::shexp_collect_cb;
  o.reg_vec = &DenseGpu::reg_vec_cb;
  o.reg_router = &DenseGpu::reg_router_cb;
  o.reg_router_rep = &DenseGpu::reg_router_rep_cb;
  o.router = &DenseGpu::router_cb;
  o.attn_q = &DenseGpu::attn_q_cb;
  o.attn_kv = &DenseGpu::attn_kv_cb;
  o.kv_sinks = &DenseGpu::kv_sinks_cb;
  o.kv_commit = &DenseGpu::kv_commit_cb;
  o.compress_one = [](void* c, const Model::CompressArgs& a) {
    return static_cast<DenseGpu*>(c)->compress_one(a);
  };
  o.set_kv_owner = [](void* c, const uint32_t* owner, uint32_t n) {
    static_cast<DenseGpu*>(c)->set_kv_owner(owner, n);
  };
  o.set_idx_owner = [](void* c, const uint32_t* owner, uint32_t n) {
    static_cast<DenseGpu*>(c)->set_idx_owner(owner, n);
  };
  o.engram = [](void* c, int32_t w, int32_t qk, const float* r, uint32_t in, uint32_t ne,
                uint32_t nh, float eps) {
    return static_cast<DenseGpu*>(c)->engram(w, qk, r, 1u, in, ne, nh, eps, /*batched=*/false);
  };
  o.engram_mxfp8 = [](void* c, int32_t w, int32_t qk, const uint8_t* r, uint32_t in, uint32_t ne,
                      uint32_t nh, float eps) {
    return static_cast<DenseGpu*>(c)->engram_mxfp8(w, qk, r, 1u, in, ne, nh, eps,
                                                   /*batched=*/false);
  };
  o.set_shift_pre = [](void* c, bool v) { static_cast<DenseGpu*>(c)->set_shift_pre(v); };
  o.set_no_qrms = [](void* c, bool v) { static_cast<DenseGpu*>(c)->set_no_qrms(v); };
  o.indexer_one = [](void* c, const Model::IndexArgs& a) {
    return static_cast<DenseGpu*>(c)->indexer_one(a);
  };
  // Called at the top of every layer, which is also where last layer's admissions are forgotten:
  // a token whose indexer stopped running would otherwise inherit them.
  o.want_qrn_dev = [](void* c, bool v) { static_cast<DenseGpu*>(c)->set_idx_want_qrn(v); };
  o.attend = &DenseGpu::attend_cb;
  o.attn_out = &DenseGpu::attn_out_cb;
  o.hc_ready = &DenseGpu::hc_ready_cb;
  o.hc_seed = &DenseGpu::hc_seed_cb;
  o.hc_pre = &DenseGpu::hc_pre_cb;
  o.norm_collect = &DenseGpu::norm_collect_cb;
  o.hc_post = &DenseGpu::hc_post_cb;
  o.block_add = &DenseGpu::block_add_cb;
  o.block_reduce = &DenseGpu::block_reduce_cb;
  o.fused_ok = &DenseGpu::fused_ok_cb;
  o.hc_read = &DenseGpu::hc_read_cb;
  o.embed_init = [](void* c, uint64_t v, uint64_t e, const void* s, std::string* err) {
    return static_cast<DenseGpu*>(c)->embed_host_init(v, e, s, err);
  };
  o.embed_uva_ptr = [](void* c) {
    return static_cast<DenseGpu*>(c)->embed_dev_ptr();
  };
  return o;
}

int32_t DenseGpu::reg_cb(void* ctx, const char* n, const void* h, const uint8_t* s, uint32_t q,
                         uint64_t r, uint64_t c) {
  return static_cast<DenseGpu*>(ctx)->reg(n, h, s, q, r, c);
}
void DenseGpu::mv_cb(void* ctx, int32_t h, const float* x, uint64_t r, uint64_t c, float* y) {
  static_cast<DenseGpu*>(ctx)->mv(h, x, r, c, y);
}
void DenseGpu::mvg_cb(void* ctx, int32_t h, const float* x, uint32_t g, uint64_t gd, uint64_t rk,
                      float* y) {
  static_cast<DenseGpu*>(ctx)->mvg(h, x, g, gd, rk, y);
}
bool DenseGpu::mv_multi_cb(void* ctx, const int32_t* h, const uint64_t* rows, uint64_t cols,
                           uint32_t n, const float* x, float* const* y) {
  return static_cast<DenseGpu*>(ctx)->mv_multi(h, rows, cols, n, x, y);
}
bool DenseGpu::attn_pre_cb(void* ctx, int32_t qa, int32_t kv, uint64_t qr, uint32_t width,
                           const int32_t* h, const uint64_t* rows, uint64_t cols, uint32_t n,
                           float* const* y) {
  return static_cast<DenseGpu*>(ctx)->attn_pre(qa, kv, qr, width, h, rows, cols, n, y);
}
bool DenseGpu::comp_collect_cb(void* ctx) {
  return static_cast<DenseGpu*>(ctx)->comp_collect();
}
bool DenseGpu::shexp_cb(void* ctx, int32_t g, int32_t u, int32_t d, const float* x, uint64_t hid,
                        uint64_t inter, float lim, float* out, bool defer) {
  return static_cast<DenseGpu*>(ctx)->shexp(g, u, d, x, hid, inter, lim, out, defer);
}
bool DenseGpu::shexp_collect_cb(void* ctx, float* out, uint64_t hidden) {
  return static_cast<DenseGpu*>(ctx)->shexp_collect(out, hidden);
}

// Which fp8 tensors are stored in WMMA fragment order rather than row-major.
//
// An ALLOWLIST, and that direction is the safety argument: a tensor nobody thought about stays
// row-major and merely misses the speedup, whereas a missed exclusion is a wrong answer that
// decodes fluently. These seven are exactly the fp8 tensors whose only reader is the narrow W8A8
// GEMM. The two left out are attn_out_a (q8_mode leaves it on the bf16 grouped kernel, which reads
// rows, because W8A8 loses there) and idx_wq_b (its own kernels in indexer_gpu.hip).
//
// Everything that reads these bytes as rows aborts rather than proceeding; see `shard_rows`.
inline bool engram_fp8_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_ENGRAM_FP8");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool engram_raw_h2d_enabled() {
  if (!engram_fp8_enabled()) return false;
  static const bool on = [] {
    const char* s = std::getenv("AFF_ENGRAM_RAW_H2D");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool engram_split_gate_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("AFF_ENGRAM_SPLIT_GATE");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }();
  return on;
}

inline bool engram_native_b32_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_engram_native_b32, []() {
    const char* s = std::getenv("AFF_ENGRAM_NATIVE_B32");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

inline bool engram_bf16_p2p_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_engram_bf16_p2p, []() {
    const char* s = std::getenv("AFF_ENGRAM_BF16_P2P");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

bool DenseGpu::ps_for(const char* name) {
  if (!name) return false;
  const char* s = std::strrchr(name, '.');
  s = s ? s + 1 : name;
  // The one exception, and it is a second reader rather than a second layout: a draft stage's wkv
  // is read by `batch_attn_qkv` like the target's AND by `draft_kv`, which goes through the bf16
  // kernel. The cost is that the draft's three stages lose the wq_a+wkv fusion — three launches a
  // block — against putting draft_kv on W8A8, which moves the emitted text. See draft_kv.
  if (!std::strcmp(s, "attn_kv") && !std::strncmp(name, "mtp.", 4)) return false;
  if (!std::strcmp(s, "engram_wkv")) return engram_fp8_enabled();
  if (!std::strcmp(s, "idx_wq_b")) return idx_wqb_fp8_enabled();
  if (!std::strcmp(s, "attn_out_a")) return o_fp8_qdq_enabled() && attn_out_a_fp8_enabled();
  if (!std::strcmp(s, "mtp_main_proj")) return mtp_proj_fp8_enabled();
  for (const char* w : {"attn_q_a", "attn_q_b", "attn_kv", "attn_out_b", "shexp_gate", "shexp_up",
                        "shexp_down"})
    if (!std::strcmp(s, w)) return true;
  return false;
}

// How a tensor is cut, from the name the loader binds it under: the loader has no business knowing
// about ranks, and these lines ARE the tensor-parallel plan. Anything unnamed is Row, which is both
// the safe default and the right one for every matrix whose result goes back to the host.
DenseGpu::Split DenseGpu::split_for(const char* name) {
  if (!name) return Split::Row;
  const char* s = std::strrchr(name, '.');
  s = s ? s + 1 : name;                               // "blk.17.attn_q_a" -> "attn_q_a"
  // Second matrix of a chain: consumes the first's shard over the INPUT dimension and yields a
  // partial the sublayer's one all-reduce completes.
  if (!std::strcmp(s, "attn_out_b") || !std::strcmp(s, "shexp_down")) return Split::Col;
  // Small, and both cards need the whole result: wq_a feeds an RMS over all q_lora_rank rows, wkv
  // feeds a cache that is replicated anyway (MQA). Splitting would trade less reading for more
  // exchange than it saves.
  if (!std::strcmp(s, "attn_q_a") || !std::strcmp(s, "attn_kv")) return Split::Rep;
  // strstr, not strncmp: the draft's head gate is `mtp_hc_head_fn`. Row-split it is 4 rows across
  // two cards, so rank 1 would get none and read whatever was in its shard — silently, since a
  // 0-row shard is legal.
  if (std::strstr(s, "hc_") && std::strstr(s, "_fn")) return Split::Rep;
  // The indexer needs WHOLE queries, and attention splits by head rather than by token, so both
  // cards want the same admission mask. Row-split, the result has to be drained to the host,
  // reassembled and uploaded again, every layer of every chunk.
  if (!std::strcmp(s, "idx_wq_b")) return Split::Rep;
  // The compressors, one step further on: their pool needs a whole projection row (a softmax over
  // 2*ratio candidates of one dimension) and emits into a replicated cache. ~6 MB a layer, so the
  // duplicate is cheaper than an exchange per layer.
  if (!std::strcmp(s, "comp_wkv") || !std::strcmp(s, "comp_wgate")) return Split::Rep;
  if (!std::strcmp(s, "idx_comp_wkv") || !std::strcmp(s, "idx_comp_wgate")) return Split::Rep;
  // V4.1's index keys, which succeed that second compressor: `wk` reads the pooled latent — a
  // whole row, already replicated — and writes into a replicated key cache that every card scores
  // in full. 128x512 a layer on four layers, so the duplicate is noise against an exchange.
  if (!std::strcmp(s, "idx_wk")) return Split::Rep;
  // Engram's projection. Its output is one key per hc copy plus a shared value, and the gate that
  // consumes them reads the hidden state, which is replicated — so a row split would hand each card
  // half a key and an exchange per engram layer per token to put them back together. 150 MiB a
  // layer a card, for two layers, against that.
  if (!std::strcmp(s, "engram_wkv")) return engram_tp_shard_enabled() ? Split::Row : Split::Rep;
  // 64 rows. The indexer weights every head by it and every card scores every head-group.
  if (!std::strcmp(s, "idx_proj")) return Split::Rep;
  // ---- DSpark ---------------------------------------------------------------------------------
  // main_proj is the one activation the whole draft is conditioned on and every stage reads all of
  // it; Col-sharding halves the VRAM footprint and reads, followed by one 320 KiB reduce.
  if (!std::strcmp(s, "mtp_main_proj")) return mtp_proj_tp_shard_enabled() ? Split::Col : Split::Rep;
  // The Markov correction. w1 is an embedding — one row chosen at run time — so Row-split only one
  // card would hold it. w2 is a [vocab][rank] head whose band must match the vocabulary head's, and
  // those are different tensors with no reason to agree on a boundary; replicated, each card slices
  // w2 by the head's own band. 66 MB a card each.
  if (!std::strcmp(s, "mtp_markov_w1")) return Split::Rep;
  if (!std::strcmp(s, "mtp_markov_w2")) return Split::Row;
  return Split::Row;
}

int32_t DenseGpu::reg(const char* name, const void* host, const uint8_t* scales, uint32_t quant,
                      uint64_t rows, uint64_t cols) {
  if (!impl_ || !host || (quant != AFF_BF16 && quant != AFF_FP8_E4M3)) return -1;
  const auto t0 = std::chrono::steady_clock::now();
  const size_t R = impl_->dev.size();
  const uint64_t elem = (quant == AFF_FP8_E4M3) ? 1 : 2;
  const uint64_t sc_cols = (cols + 127) / 128;

  Entry e;
  e.quant = quant; e.rows = rows; e.cols = cols;
  e.split = split_for(name);
  const char* s_leaf = name ? std::strrchr(name, '.') : nullptr;
  s_leaf = s_leaf ? s_leaf + 1 : (name ? name : "");
  e.is_engram = !std::strcmp(s_leaf, "engram_wkv");

  // FP8 carries one UE8M0 scale per 128x128 tile, so a split of either axis has to land on a tile
  // boundary or a shard reads a neighbour's scales. A Col split that cannot align is demoted to
  // Rep rather than refused: replication is always arithmetically correct, only redundant.
  //
  // The boundary is the SCALE TILE. A shard that clears it but not the narrow GEMM's 256-column
  // staging width (V4.1: 2304 halves to 1152) is handled by that kernel choosing its wide tile
  // instead — see batch_gemm_fp8 — rather than by replicating the matrix.
  constexpr uint64_t kColAlign = kRowAlign;         // the scale tile; the GEMM picks a tile that fits
  if (e.split == Split::Col && (cols % (kColAlign * R)) != 0) {
    aff::ui::err("dense-gpu: %s has %llu columns, which do not split %zu ways on a %llu "
                 "boundary — replicating instead\n", name, (unsigned long long)cols, R,
                 (unsigned long long)kColAlign);
    e.split = Split::Rep;
  }

  // Row: the output dimension. Rank r owns rows [r*chunk, ...) outright.
  uint64_t chunk = (rows + R - 1) / R;
  chunk = ((chunk + kRowAlign - 1) / kRowAlign) * kRowAlign;
  const uint64_t cchunk = cols / R;                   // Col: exact, guaranteed by the check above

  std::vector<WeightSlabMark> marks;
  auto rollback_shards = [&](size_t max_d) {
    for (auto it = marks.rbegin(); it != marks.rend(); ++it) {
      Impl::Dev& MD = impl_->dev[it->dev_idx];
      if (it->slab_idx < MD.weight_slabs.size() &&
          MD.weight_slabs[it->slab_idx].used == it->end_used) {
        MD.weight_slabs[it->slab_idx].used = it->prev_used;
      }
    }
    marks.clear();
    for (size_t k = 0; k <= max_d; ++k) {
      if (e.sh[k].nrows == 0 || e.sh[k].ncols == 0) continue;
      (void)aff_set_device_force(impl_->dev[k].id);
      free_shard_bufs(e.sh[k], impl_->dev[k]);
    }
    if (e.uva_host) {
      (void)hipHostFree(e.uva_host);
      e.uva_host = nullptr;
    }
  };
  auto slab_slack_bytes = [](const Impl::Dev& D) -> size_t {
    if (!dense_weight_slab_enabled()) return 0u;
    size_t slack = 0u;
    for (const auto& sl : D.weight_slabs) {
      const size_t off = align_up_sz(sl.used, 256u);
      if (sl.cap > off) slack += (sl.cap - off);
    }
    return slack;
  };

  const bool lmhead_int4_only = lmhead_int4_enabled();
  static const bool draft_head_int4 = [] {
    const char* d_int4 = std::getenv("AFF_DRAFT_HEAD_INT4");
    return d_int4 && *d_int4 && std::strcmp(d_int4, "0") != 0;
  }();
  const bool want_w4_head = draft_head_int4 || lmhead_int4_only;
  const bool lmhead_fp8 = lmhead_fp8_enabled();
  const bool lmhead_bf16x12 = lmhead_bf16x12_enabled();
  const bool want_w1_uva =
      markov_w1_uva_enabled() && !std::strcmp(s_leaf, "mtp_markov_w1") && quant == AFF_BF16 &&
      e.split == Split::Rep;
  const bool want_w2_fp8 =
      markov_w2_fp8_enabled() && !std::strcmp(s_leaf, "mtp_markov_w2") && quant == AFF_BF16 &&
      (cols % 128) == 0;
  if (want_w1_uva) {
    const uint64_t full_bytes = rows * cols * elem;
    void* uh = nullptr;
    if (hipHostMalloc(&uh, full_bytes, hipHostMallocMapped | hipHostMallocPortable) == hipSuccess &&
        uh != nullptr) {
      std::memcpy(uh, host, full_bytes);
      e.uva_host = uh;
    } else {
      aff::ui::err("dense-gpu: %s hipHostMalloc UVA failed, falling back to VRAM\n", name);
    }
  }

  uint64_t placed = 0;
  for (size_t d = 0; d < R; ++d) {
    Shard& s = e.sh[d];
    switch (e.split) {
      case Split::Row:
        s.row0 = std::min(rows, (uint64_t)d * chunk);
        s.nrows = std::min(chunk, rows - s.row0);
        s.col0 = 0; s.ncols = cols;
        break;
      case Split::Col:
        s.row0 = 0; s.nrows = rows;
        s.col0 = (uint64_t)d * cchunk; s.ncols = cchunk;
        break;
      case Split::Rep:
        s.row0 = 0; s.nrows = rows;
        s.col0 = 0; s.ncols = cols;
        break;
    }
    if (s.nrows == 0 || s.ncols == 0) continue;

    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    const uint64_t nbytes = s.nrows * s.ncols * elem;
    const uint64_t sh_sc_cols = (s.ncols + 127) / 128;
    const uint64_t sc_bytes = (quant == AFF_FP8_E4M3) ? ((s.nrows + 127) / 128) * sh_sc_cols : 0;

    const bool is_draft_output =
        name && std::strstr(name, "draft") != nullptr && std::strstr(name, "output") != nullptr &&
        quant == AFF_BF16 && (s.ncols % 256) == 0;
    const bool is_output =
        ((name && !std::strcmp(name, "output")) || is_draft_output) && quant == AFF_BF16 &&
        (s.ncols % 256) == 0;
    const bool is_w4_chunked_output = want_w4_head && lmhead_int4_only && is_output;
    const bool is_fp8_output = lmhead_fp8 && !lmhead_int4_only && is_output && (s.ncols % 128) == 0;
    const bool is_fp8_markov_w2 = want_w2_fp8 && (s.ncols % 128) == 0;
    const bool is_b12_output = lmhead_bf16x12 && !lmhead_int4_only && !is_fp8_output && is_output &&
                               s.ncols <= 65536;
    const char* b12_env = std::getenv("AFF_LMHEAD_BF16X12");
    if (d == 0 && is_fp8_output && b12_env && *b12_env && std::strcmp(b12_env, "0") != 0 &&
        s.ncols <= 65536) {
      aff::ui::err("dense-gpu: AFF_LMHEAD_FP8=1 supersedes AFF_LMHEAD_BF16X12 on %s\n", name);
    }
    bool freed_bf16 = false;

    size_t freeb = 0, totalb = 0;
    AFF_HIP_CHECK(hipMemGetInfo(&freeb, &totalb));
    const size_t avail_vram = freeb + slab_slack_bytes(D);

    if (e.uva_host) {
      void* dptr = nullptr;
      if (hipHostGetDevicePointer(&dptr, e.uva_host, 0) != hipSuccess || !dptr) {
        rollback_shards(d);
        return -1;
      }
      s.data = dptr;
      s.data_bytes = 0;
      s.is_uva = true;
      freed_bf16 = true;
      if (d == 0) {
        aff::ui::err("dense-gpu: %s mapped via UVA host RAM (%.1f MiB, 0 MiB VRAM/card)\n",
                     name, nbytes / 1048576.0);
      }
    } else if (is_b12_output) {
      std::vector<uint32_t> esc_off;
      std::vector<uint16_t> esc_col, esc_val;
      build_bf16x12_esc_host((const uint16_t*)host + s.row0 * cols, (uint32_t)s.nrows,
                             (uint32_t)s.ncols, esc_off, esc_col, esc_val);
      const uint64_t sm_b = s.nrows * s.ncols;
      const uint64_t e4_b = s.nrows * (s.ncols / 2);
      const uint64_t me_b = s.nrows * (s.ncols / 32);
      const uint64_t eo_b = (uint64_t)esc_off.size() * sizeof(uint32_t);
      const uint64_t ec_b = (uint64_t)esc_col.size() * sizeof(uint16_t);
      const uint64_t ev_b = (uint64_t)esc_val.size() * sizeof(uint16_t);
      const uint64_t esc_b = eo_b + ec_b + ev_b;
      const uint64_t w4_bytes = want_w4_head ? s.nrows * (s.ncols / 2) : 0ull;
      const uint64_t w4s_bytes = want_w4_head ? s.nrows * (s.ncols / 128) * sizeof(uint16_t) : 0ull;
      constexpr uint64_t kChunkRows = 1024;
      const uint64_t chunk_bytes = std::min<uint64_t>(kChunkRows, s.nrows) * s.ncols * elem;
      const uint64_t need_bytes = sm_b + e4_b + me_b + esc_b + w4_bytes + w4s_bytes + chunk_bytes;
      if (avail_vram < need_bytes + kAllocHeadroom) {
        aff::ui::err("dense-gpu: %s shard %zu bf16x12 (%.1f MiB) does not fit, tensor stays on CPU\n",
                     name, d, (sm_b + e4_b + me_b + esc_b + w4_bytes + w4s_bytes) / 1048576.0);
        ++st_.cpu_fallbacks;
        rollback_shards(d);
        return -1;
      }
      uint16_t* d_chunk = nullptr;
      const bool ok_alloc =
          dense_weight_alloc(D, d, sm_b, freeb, kAllocHeadroom, &s.b12_sm, &marks) &&
          dense_weight_alloc(D, d, e4_b, freeb, kAllocHeadroom, &s.b12_exp4, &marks) &&
          dense_weight_alloc(D, d, me_b, freeb, kAllocHeadroom, &s.b12_mexp, &marks) &&
          dense_weight_alloc(D, d, eo_b, freeb, kAllocHeadroom, &s.b12_esc_off, &marks) &&
          (ec_b == 0 ||
           (dense_weight_alloc(D, d, ec_b, freeb, kAllocHeadroom, &s.b12_esc_col, &marks) &&
            dense_weight_alloc(D, d, ev_b, freeb, kAllocHeadroom, &s.b12_esc_val, &marks))) &&
          (!want_w4_head ||
           (dense_weight_alloc(D, d, w4_bytes, freeb, kAllocHeadroom, &s.w4_data, &marks) &&
            dense_weight_alloc(D, d, w4s_bytes, freeb, kAllocHeadroom, &s.w4_scales, &marks))) &&
          hipMalloc((void**)&d_chunk, chunk_bytes) == hipSuccess;
      if (!ok_alloc) {
        if (d_chunk) (void)hipFree(d_chunk);
        rollback_shards(d);
        return -1;
      }
      s.b12_n_esc = (uint32_t)esc_col.size();
      AFF_HIP_CHECK(hipMemcpy(s.b12_esc_off, esc_off.data(), eo_b, hipMemcpyHostToDevice));
      if (!esc_col.empty()) {
        AFF_HIP_CHECK(hipMemcpy(s.b12_esc_col, esc_col.data(), ec_b, hipMemcpyHostToDevice));
        AFF_HIP_CHECK(hipMemcpy(s.b12_esc_val, esc_val.data(), ev_b, hipMemcpyHostToDevice));
      }
      for (uint64_t r = 0; r < s.nrows; r += kChunkRows) {
        const uint64_t cur_r = std::min<uint64_t>(kChunkRows, s.nrows - r);
        AFF_HIP_CHECK(hipMemcpy(d_chunk, (const uint8_t*)host + (s.row0 + r) * cols * elem,
                                cur_r * s.ncols * elem, hipMemcpyHostToDevice));
        pack_bf16x12_hip(d_chunk, s.b12_sm + r * s.ncols, s.b12_exp4 + r * (s.ncols / 2),
                         s.b12_mexp + r * (s.ncols / 32), (uint32_t)cur_r, (uint32_t)s.ncols,
                         nullptr);
        if (want_w4_head) {
          quantize_bf16_to_w4_g128_hip(d_chunk, s.w4_data + r * (s.ncols / 2),
                                       s.w4_scales + r * (s.ncols / 128),
                                       (uint32_t)cur_r, (uint32_t)s.ncols, nullptr);
        }
      }
      AFF_HIP_CHECK(hipDeviceSynchronize());
      AFF_HIP_CHECK(hipFree(d_chunk));
      s.data = nullptr;
      s.data_bytes = 0;
      freed_bf16 = true;
      const uint64_t b12_bytes = sm_b + e4_b + me_b + esc_b;
      placed += b12_bytes + w4_bytes + w4s_bytes;
      aff::ui::err("dense-gpu: packed %s shard %zu to bf16x12 (%.1f MiB vs %.1f MiB bf16, esc=%u%s)\n",
                   name, d, b12_bytes / 1048576.0, nbytes / 1048576.0, s.b12_n_esc,
                   want_w4_head ? " + int4_g128" : "");
    } else if (is_fp8_output || is_fp8_markov_w2) {
      const bool want_w4_here = want_w4_head && is_output;
      const uint64_t fp8_bytes = s.nrows * s.ncols;
      const uint64_t fp8s_bytes = s.nrows * (s.ncols / 128) * sizeof(uint16_t);
      const uint64_t w4_bytes = want_w4_here ? s.nrows * (s.ncols / 2) : 0ull;
      const uint64_t w4s_bytes = want_w4_here ? s.nrows * (s.ncols / 128) * sizeof(uint16_t) : 0ull;
      constexpr uint64_t kChunkRows = 1024;
      const uint64_t chunk_bytes = std::min<uint64_t>(kChunkRows, s.nrows) * s.ncols * elem;
      const uint64_t need_bytes = fp8_bytes + fp8s_bytes + w4_bytes + w4s_bytes + chunk_bytes;
      if (avail_vram < need_bytes + kAllocHeadroom) {
        aff::ui::err("dense-gpu: %s shard %zu fp8_g128 (%.1f MiB) does not fit, tensor stays on CPU\n",
                     name, d, (fp8_bytes + fp8s_bytes + w4_bytes + w4s_bytes) / 1048576.0);
        ++st_.cpu_fallbacks;
        rollback_shards(d);
        return -1;
      }
      uint16_t* d_chunk = nullptr;
      const bool ok_alloc =
          dense_weight_alloc(D, d, fp8_bytes, freeb, kAllocHeadroom, &s.fp8_data, &marks) &&
          dense_weight_alloc(D, d, fp8s_bytes, freeb, kAllocHeadroom, &s.fp8_scales, &marks) &&
          (!want_w4_here ||
           (dense_weight_alloc(D, d, w4_bytes, freeb, kAllocHeadroom, &s.w4_data, &marks) &&
            dense_weight_alloc(D, d, w4s_bytes, freeb, kAllocHeadroom, &s.w4_scales, &marks))) &&
          hipMalloc((void**)&d_chunk, chunk_bytes) == hipSuccess;
      if (!ok_alloc) {
        if (d_chunk) (void)hipFree(d_chunk);
        rollback_shards(d);
        return -1;
      }
      const bool want_fp8_ps =
          is_fp8_output && lmhead_ps_v2_enabled() &&
          (is_draft_output || lmhead_ps_target_enabled()) &&
          (s.nrows % 16u) == 0u && (s.ncols % 128u) == 0u;
      const uint64_t ng = s.ncols / 128;
      uint8_t* const fp8_base = static_cast<uint8_t*>(s.fp8_data);
      for (uint64_t r = 0; r < s.nrows; r += kChunkRows) {
        const uint64_t cur_r = std::min<uint64_t>(kChunkRows, s.nrows - r);
        AFF_HIP_CHECK(hipMemcpy(d_chunk, (const uint8_t*)host + (s.row0 + r) * cols * elem,
                                cur_r * s.ncols * elem, hipMemcpyHostToDevice));
        quantize_bf16_to_fp8_g128_hip(d_chunk, fp8_base, s.fp8_scales,
                                      (uint32_t)cur_r, (uint32_t)s.ncols, (uint32_t)r, nullptr);
        if (want_w4_here) {
          quantize_bf16_to_w4_g128_hip(d_chunk, s.w4_data + r * (s.ncols / 2),
                                       s.w4_scales + r * ng,
                                       (uint32_t)cur_r, (uint32_t)s.ncols, nullptr);
        }
        if (want_fp8_ps) {
          // Reuse d_chunk (cur_r * ncols * 2 B >= cur_r * ncols B) to preshuffle in-place with
          // zero extra permanent or peak VRAM.
          preshuffle_fp8_hip(fp8_base + r * s.ncols, reinterpret_cast<uint8_t*>(d_chunk),
                             (uint32_t)cur_r, (uint32_t)s.ncols, nullptr);
          AFF_HIP_CHECK(hipMemcpyAsync(fp8_base + r * s.ncols, d_chunk, cur_r * s.ncols,
                                       hipMemcpyDeviceToDevice, nullptr));
          preshuffle_fp8_g128_scales_hip(s.fp8_scales + r * ng, d_chunk, (uint32_t)cur_r,
                                         (uint32_t)ng, nullptr);
          AFF_HIP_CHECK(hipMemcpyAsync(s.fp8_scales + r * ng, d_chunk,
                                       cur_r * ng * sizeof(uint16_t), hipMemcpyDeviceToDevice,
                                       nullptr));
        }
      }
      s.fp8_ps = want_fp8_ps;
      AFF_HIP_CHECK(hipDeviceSynchronize());
      AFF_HIP_CHECK(hipFree(d_chunk));
      s.data = nullptr;
      s.data_bytes = 0;
      freed_bf16 = true;
      const uint64_t fp8_tot = fp8_bytes + fp8s_bytes;
      placed += fp8_tot + w4_bytes + w4s_bytes;
      aff::ui::err("dense-gpu: chunked-quantised %s shard %zu to fp8_g128%s (%.1f MiB vs %.1f MiB bf16%s)\n",
                   name, d, want_fp8_ps ? " [ps_v2]" : "", fp8_tot / 1048576.0,
                   nbytes / 1048576.0, want_w4_here ? " + int4_g128" : "");
    } else if (is_w4_chunked_output) {
      // Radiance 2ec647c: chunked staging trim (CH = 1024) avoids 1.3 GiB peak VRAM allocation
      const uint64_t w4_bytes = s.nrows * (s.ncols / 2);
      const uint64_t w4s_bytes = s.nrows * (s.ncols / 128) * sizeof(uint16_t);
      constexpr uint64_t kChunkRows = 1024;
      const uint64_t chunk_bytes = std::min<uint64_t>(kChunkRows, s.nrows) * s.ncols * elem;
      if (avail_vram < w4_bytes + w4s_bytes + chunk_bytes + kAllocHeadroom) {
        aff::ui::err("dense-gpu: %s shard %zu (%.1f MiB) does not fit, tensor stays on CPU\n",
                     name, d, (w4_bytes + w4s_bytes) / 1048576.0);
        ++st_.cpu_fallbacks;
        rollback_shards(d);
        return -1;
      }
      if (!dense_weight_alloc(D, d, w4_bytes, freeb, kAllocHeadroom, &s.w4_data, &marks) ||
          !dense_weight_alloc(D, d, w4s_bytes, freeb, kAllocHeadroom, &s.w4_scales, &marks)) {
        rollback_shards(d);
        return -1;
      }
      uint16_t* d_chunk = nullptr;
      if (hipMalloc((void**)&d_chunk, chunk_bytes) != hipSuccess) {
        rollback_shards(d);
        return -1;
      }
      for (uint64_t r = 0; r < s.nrows; r += kChunkRows) {
        const uint64_t cur_r = std::min<uint64_t>(kChunkRows, s.nrows - r);
        AFF_HIP_CHECK(hipMemcpy(d_chunk, (const uint8_t*)host + (s.row0 + r) * cols * elem,
                                cur_r * s.ncols * elem, hipMemcpyHostToDevice));
        quantize_bf16_to_w4_g128_hip(d_chunk, s.w4_data + r * (s.ncols / 2),
                                     s.w4_scales + r * (s.ncols / 128),
                                     (uint32_t)cur_r, (uint32_t)s.ncols, nullptr);
      }
      AFF_HIP_CHECK(hipDeviceSynchronize());
      AFF_HIP_CHECK(hipFree(d_chunk));
      s.data = nullptr;
      s.data_bytes = 0;
      freed_bf16 = true;
      placed += w4_bytes + w4s_bytes;
      aff::ui::err("dense-gpu: chunked-quantised %s shard %zu to int4_g128 (%.1f MiB, trimmed %.1f MiB bf16 peak)\n",
                   name, d, (w4_bytes + w4s_bytes) / 1048576.0, nbytes / 1048576.0);
    } else {
      if (avail_vram < nbytes + sc_bytes + kAllocHeadroom) {
        aff::ui::err("dense-gpu: %s shard %zu (%.1f MiB) does not fit, tensor stays on CPU\n",
                     name, d, nbytes / 1048576.0);
        ++st_.cpu_fallbacks;
        rollback_shards(d);
        return -1;
      }
      if (!dense_weight_alloc(D, d, nbytes, freeb, kAllocHeadroom, &s.data, &marks)) {
        rollback_shards(d);
        return -1;
      }
      s.data_bytes = nbytes;   // amdnas-fixes weight-verify
      if (s.ncols == cols) {
        // Row and Rep: the slice is contiguous in the container's row-major layout.
        AFF_HIP_CHECK(hipMemcpy(s.data, (const uint8_t*)host + s.row0 * cols * elem, nbytes,
                                hipMemcpyHostToDevice));
      } else {
        // Col: a column band, so `rows` separate runs. Load-time only, and hipMemcpy2D expresses the
        // stride to the driver rather than issuing `rows` separate calls.
        AFF_HIP_CHECK(hipMemcpy2D(s.data, s.ncols * elem,
                                  (const uint8_t*)host + s.col0 * elem, cols * elem,
                                  s.ncols * elem, s.nrows, hipMemcpyHostToDevice));
      }
      if (sc_bytes) {
        if (!dense_weight_alloc(D, d, sc_bytes, freeb, kAllocHeadroom, &s.scales, &marks)) {
          rollback_shards(d);
          return -1;
        }
        s.scales_bytes = sc_bytes;   // amdnas-fixes weight-verify
        if (sh_sc_cols == sc_cols) {
          AFF_HIP_CHECK(hipMemcpy(s.scales, scales + (s.row0 / 128) * sc_cols, sc_bytes,
                                  hipMemcpyHostToDevice));
        } else {
          AFF_HIP_CHECK(hipMemcpy2D(s.scales, sh_sc_cols, scales + s.col0 / 128, sc_cols,
                                    sh_sc_cols, (s.nrows + 127) / 128, hipMemcpyHostToDevice));
        }
      }
      const bool ps_shape_ok =
          (std::strcmp(s_leaf, "engram_wkv") != 0 || (s.ncols % 128u) == 0u) &&
          (std::strcmp(s_leaf, "idx_wq_b") != 0 || (s.ncols % 128u) == 0u) &&
          (std::strcmp(s_leaf, "attn_out_a") != 0 ||
           ((s.nrows % 128u) == 0u && (s.ncols % 128u) == 0u)) &&
          (std::strcmp(s_leaf, "mtp_main_proj") != 0 || (s.ncols % 128u) == 0u);
      if (ps_for(name) && quant == AFF_FP8_E4M3 && (s.nrows % 16) == 0 && (s.ncols % 16) == 0 &&
          ps_shape_ok) {
        void* tmp = nullptr;
        if (hipMalloc(&tmp, nbytes) != hipSuccess) { rollback_shards(d); return -1; }
        AFF_HIP_CHECK(hipMemcpy(tmp, s.data, nbytes, hipMemcpyDeviceToDevice));
        preshuffle_fp8_hip((const uint8_t*)tmp, (uint8_t*)s.data, (uint32_t)s.nrows,
                           (uint32_t)s.ncols, nullptr);
        AFF_HIP_CHECK(hipDeviceSynchronize());
        AFF_HIP_CHECK(hipFree(tmp));
        s.ps = true;
      }
      if (want_w4_head && is_output) {
        const uint64_t w4_bytes = s.nrows * (s.ncols / 2);
        const uint64_t w4s_bytes = s.nrows * (s.ncols / 128) * sizeof(uint16_t);
        if (hipMalloc((void**)&s.w4_data, w4_bytes) == hipSuccess &&
            hipMalloc((void**)&s.w4_scales, w4s_bytes) == hipSuccess) {
          quantize_bf16_to_w4_g128_hip((const uint16_t*)s.data, s.w4_data, s.w4_scales,
                                       (uint32_t)s.nrows, (uint32_t)s.ncols, nullptr);
          AFF_HIP_CHECK(hipDeviceSynchronize());
          placed += w4_bytes + w4s_bytes;
          if (lmhead_int4_only) {
            if (!weight_slab_owns(D, s.data)) AFF_HIP_CHECK(hipFree(s.data));
            s.data = nullptr;
            s.data_bytes = 0;
            freed_bf16 = true;
          }
          aff::ui::err("dense-gpu: quantised %s shard %zu to int4_g128 (%.1f MiB vs %.1f MiB bf16%s)\n",
                       name, d, (w4_bytes + w4s_bytes) / 1048576.0, nbytes / 1048576.0,
                       freed_bf16 ? ", freed bf16 shard" : "");
        } else {
          if (s.w4_data) { (void)hipFree(s.w4_data); s.w4_data = nullptr; }
          if (s.w4_scales) { (void)hipFree(s.w4_scales); s.w4_scales = nullptr; }
        }
      }
    }
    placed += (freed_bf16 ? 0ull : nbytes) + sc_bytes;
  }

  ent_.push_back(e);
  ++st_.tensors;
  st_.bytes += placed;
  st_.upload_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return (int32_t)(ent_.size() - 1);
}

// Copy `n` floats from pageable host memory into this device's pinned slot, then enqueue the H2D.
// The wait on the slot's own event marks the last transfer out of it, which is what makes
// overwriting safe when the call site never synchronises; already signalled in the steady state.
static inline void stage_up(float* pin, hipEvent_t ev, void* dst, const float* src, uint64_t n,
                            hipStream_t st) {
  AFF_HIP_CHECK(hipEventSynchronize(ev));
  std::memcpy(pin, src, n * sizeof(float));
  AFF_HIP_CHECK(hipMemcpyAsync(dst, pin, n * sizeof(float), hipMemcpyHostToDevice, st));
  AFF_HIP_CHECK(hipEventRecord(ev, st));
}
#define AFF_STAGE_UP(D, slot, dst, src, n, st) \
  stage_up((D).stg[slot].h, (D).stg[slot].ev, (dst), (src), (n), (st))

namespace {
// The same refusal as `shard_rows`, for readers that hold a Shard rather than ask for its rows.
inline void no_ps(bool ps, const char* where) {
  if (!ps) return;
  aff::ui::fatal("dense-gpu: %s reads a preshuffled fp8 shard as row-major. That layout is "
               "readable only by the W8A8 GEMM, and this is the single-token path DSpark replaces.\n",
               where);
  std::abort();
}

struct ShardRef { const void* data; const uint8_t* scales; uint32_t quant; bool ps = false; };
inline void launch_mv(const ShardRef& s, const float* dx, uint32_t rows, uint32_t cols, float* dy,
                      hipStream_t st) {
  no_ps(s.ps, "matvec");
  if (s.quant == AFF_FP8_E4M3)
    matvec_fp8_hip((const uint8_t*)s.data, s.scales, dx, rows, cols, dy, st);
  else
    matvec_bf16_hip((const uint16_t*)s.data, dx, rows, cols, dy, st);
}
}

int32_t DenseGpu::reg_vec_cb(void* ctx, const float* h, uint64_t n) {
  return static_cast<DenseGpu*>(ctx)->reg_vec(h, n);
}
int32_t DenseGpu::reg_router_cb(void* ctx, const uint16_t* w, const float* bias, uint32_t ne,
                                uint64_t nd) {
  return static_cast<DenseGpu*>(ctx)->reg_router(w, bias, ne, nd, false);
}
int32_t DenseGpu::reg_router_rep_cb(void* ctx, const uint16_t* w, const float* bias, uint32_t ne,
                                    uint64_t nd, bool replicated) {
  return static_cast<DenseGpu*>(ctx)->reg_router(w, bias, ne, nd, replicated);
}
bool DenseGpu::router_cb(void* ctx, int32_t h, const float* x, uint32_t ne, uint64_t nd,
                         float* logits) {
  return static_cast<DenseGpu*>(ctx)->router(h, x, ne, nd, logits);
}
bool DenseGpu::attn_q_cb(void* ctx, int32_t qa, int32_t qb, int32_t qn, const float* x,
                         uint64_t hid, uint64_t qr, uint32_t nh, uint32_t w, uint32_t nr,
                         uint32_t pos, RopeDerived rope, float eps, float* q, float* qn_out) {
  return static_cast<DenseGpu*>(ctx)->attn_q(qa, qb, qn, x, hid, qr, nh, w, nr, pos, rope, eps,
                                             q, qn_out);
}
bool DenseGpu::attn_kv_cb(void* ctx, int32_t kv, int32_t kvn, const float* x, uint64_t hid,
                          uint32_t w, uint32_t nr, uint32_t pos, RopeDerived rope, float eps,
                          float* out) {
  return static_cast<DenseGpu*>(ctx)->attn_kv(kv, kvn, x, hid, w, nr, pos, rope, eps, out);
}

void DenseGpu::kv_sinks_cb(void* c, uint32_t l, const float* s, uint32_t n) {
  static_cast<DenseGpu*>(c)->attn_set_sinks(l, s, n);
}
bool DenseGpu::kv_commit_cb(void* c, uint32_t l, uint32_t pos, uint32_t w, uint32_t nr) {
  return static_cast<DenseGpu*>(c)->kv_commit(l, pos, w, nr);
}
bool DenseGpu::attend_cb(void* c, uint32_t l, const float* q, const uint8_t* a, uint32_t pos,
                         uint32_t nc, float sc, float* h) {
  return static_cast<DenseGpu*>(c)->attn_run(l, q, a, pos, nc, sc, h);
}

bool DenseGpu::hc_ready_cb(void* c) { return static_cast<DenseGpu*>(c)->hc_ready(); }
void DenseGpu::hc_seed_cb(void* c, const float* e, uint32_t n, uint32_t h) {
  static_cast<DenseGpu*>(c)->hc_seed(e, n, h);
}
bool DenseGpu::hc_pre_cb(void* c, int32_t fn, int32_t sv, int32_t bv, int32_t nw, uint32_t n,
                         uint32_t h, uint32_t it, float he, float re, float* nh, bool defer) {
  return static_cast<DenseGpu*>(c)->hc_pre(fn, sv, bv, nw, n, h, it, he, re, nh, defer);
}
bool DenseGpu::norm_collect_cb(void* c, float* nh, uint32_t n) {
  return static_cast<DenseGpu*>(c)->norm_collect(nh, n);
}
bool DenseGpu::hc_post_cb(void* c, bool hasc, uint32_t n, uint32_t h) {
  return static_cast<DenseGpu*>(c)->hc_post(hasc, n, h);
}
bool DenseGpu::block_add_cb(void* c, const float* src, uint32_t n) {
  return static_cast<DenseGpu*>(c)->block_add_host(src, n);
}
// Whether the device-resident path is live at all — the caller has to know before it leaves
// attention's heads in VRAM.
bool DenseGpu::fused_ok_cb(void* c) {
  DenseGpu* g = static_cast<DenseGpu*>(c);
  return g->hc_ok_ && g->attn_ok_;
}
bool DenseGpu::block_reduce_cb(void* c, uint32_t n) {
  return static_cast<DenseGpu*>(c)->block_reduce(n);
}
void DenseGpu::hc_read_cb(void* c, float* dst, uint32_t n, uint32_t h) {
  static_cast<DenseGpu*>(c)->hc_read(dst, n, h);
}
bool DenseGpu::attn_out_cb(void* c, int32_t wa, int32_t wb, uint32_t nh, uint32_t w, uint32_t nr,
                           uint32_t pos, RopeDerived rope, uint32_t ng, uint64_t rank,
                           uint64_t hid, float* blk) {
  return static_cast<DenseGpu*>(c)->attn_out(wa, wb, nh, w, nr, pos, rope, ng, rank, hid, blk);
}

// Replicated. These are norm weights and hyper-connection scales — a few KiB each, read by kernels
// that run identically on both cards.
int32_t DenseGpu::reg_vec(const float* host, uint64_t n) {
  if (!impl_ || !host || impl_->dev.empty()) return -1;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    float* p = nullptr;
    const size_t bytes = n * sizeof(float);
    size_t freeb = 0, totalb = 0;
    if (!weight_slab_can_fit(D, bytes)) (void)hipMemGetInfo(&freeb, &totalb);
    if (!dense_weight_alloc(D, d, bytes, freeb, 0u, &p)) return -1;
    AFF_HIP_CHECK(hipMemcpy(p, host, bytes, hipMemcpyHostToDevice));
    D.vec.push_back(p);
  }
  return (int32_t)(n_vec_++);
}

void DenseGpu::row_band(const Shard& s, uint64_t want, uint64_t* r0, uint64_t* nr) {
  *r0 = std::min(want, s.row0);
  *nr = std::min(s.nrows, want > *r0 ? want - *r0 : 0);
}
// Every reader that wants row-major bytes comes through here, so the check lives here rather than
// at fifteen call sites. A preshuffled shard read as rows is neither a crash nor garbage — it is a
// permuted-but-plausible activation that decodes fluently, so only the hash would move.
const void* DenseGpu::shard_rows(const Shard& s, uint32_t quant, uint64_t local) {
  if (s.ps) {
    aff::ui::fatal("dense-gpu: a preshuffled fp8 shard was asked for row-major rows. That "
                 "layout is readable only by the W8A8 GEMM, and this path is the single-token one "
                 "that DSpark replaces.\n");
    std::abort();
  }
  const uint64_t elem = (quant == AFF_FP8_E4M3) ? 1 : 2;
  return (const uint8_t*)s.data + local * s.ncols * elem;
}
const uint8_t* DenseGpu::shard_scales(const Shard& s, uint64_t local) {
  return s.scales ? s.scales + (local / 128) * ((s.ncols + 127) / 128) : nullptr;
}

bool DenseGpu::mv_multi(const int32_t* h, const uint64_t* rows, uint64_t cols, uint32_t n,
                        const float* x, float* const* y) {
  AFF_TRACE(0);
  if (!impl_ || impl_->dev.empty() || !n) return false;
  aff_invalidate_tls_device();
  const size_t R = impl_->dev.size();
  for (uint32_t i = 0; i < n; ++i) {
    if (h[i] < 0 || (size_t)h[i] >= ent_.size() || !y[i]) return false;
    const Entry& e = ent_[h[i]];
    // Same x for all of them, so they must agree on width. Col has no host-side concatenation and
    // nothing routed through here is Col; refuse rather than silently return a partial.
    if (e.cols != cols || e.split == Split::Col) return false;
  }

  uint64_t r0[kMaxRanks][kMvBatchMax], nr[kMaxRanks][kMvBatchMax], total[kMaxRanks] = {0};
  if (n > kMvBatchMax) return false;
  for (size_t d = 0; d < R; ++d) {
    for (uint32_t i = 0; i < n; ++i) {
      row_band(ent_[h[i]].sh[d], rows[i], &r0[d][i], &nr[d][i]);
      total[d] += nr[d][i];
    }
    if (total[d] > impl_->dev[d].cap_mid) return false;
  }

  // Issue both cards before waiting on either.
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!total[d]) continue;
    if (!ensure_single_arena(*impl_, d)) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    const float* xin = x ? D.d_x : D.d_norm;
    if (x) AFF_STAGE_UP(D, kStgMv, D.d_x, x, cols, D.stream);
    // ONE launch for all of them: they already shared a round trip, but not the grid. Issued
    // separately, `idx_comp_wkv`'s 256 rows ask for 32 blocks on a 64-CU card while `comp_wkv`'s
    // 1024 ask for 128, so each ran on a fraction of the machine. Batched, the grid is sized from
    // the rows they add up to.
    MvJob jobs[kMvBatchMax];
    uint32_t nj = 0;
    uint64_t off = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (!nr[d][i]) continue;
      const Entry& e = ent_[h[i]];
      const uint64_t local = r0[d][i] - e.sh[d].row0;
      const bool lmhead_int4 = lmhead_int4_enabled();
      if (!e.sh[d].data && e.sh[d].b12_sm && (cols % 256) == 0) {
        if (!matvec_bf16x12_multix_hip(
                e.sh[d].b12_sm + local * cols,
                e.sh[d].b12_exp4 + local * (cols / 2),
                e.sh[d].b12_mexp + local * (cols / 32),
                e.sh[d].b12_esc_off ? (e.sh[d].b12_esc_off + local) : nullptr,
                e.sh[d].b12_esc_col, e.sh[d].b12_esc_val, xin, D.d_y + off,
                (uint32_t)nr[d][i], (uint32_t)cols, 1u, (uint32_t)nr[d][i],
                /*out_token_major=*/1, D.stream))
          return false;
      } else if (!lmhead_int4 && !e.sh[d].data && e.sh[d].fp8_data && e.sh[d].fp8_scales &&
                 (cols % 256) == 0) {
        if (!launch_fp8_g128_head(static_cast<const uint8_t*>(e.sh[d].fp8_data) + local * cols,
                                  e.sh[d].fp8_scales + local * (cols / 128), xin, D.d_y + off,
                                  (uint32_t)nr[d][i], (uint32_t)cols, 1u, (uint32_t)nr[d][i],
                                  /*out_token_major=*/1, D.stream, /*out_bf16=*/false,
                                  e.sh[d].fp8_ps, /*is_draft=*/false))
          return false;
      } else if (!e.sh[d].data && e.sh[d].w4_data && e.sh[d].w4_scales && (cols % 256) == 0) {
        if (!matvec_w4_multix_hip(e.sh[d].w4_data + local * (cols / 2),
                                  e.sh[d].w4_scales + local * (cols / 128), xin, D.d_y + off,
                                  (uint32_t)nr[d][i], (uint32_t)cols, 1u, (uint32_t)nr[d][i],
                                  /*out_token_major=*/1, D.stream))
          return false;
      } else {
        jobs[nj++] = MvJob{shard_rows(e.sh[d], e.quant, local), shard_scales(e.sh[d], local),
                           e.quant, (uint32_t)nr[d][i], D.d_y + off};
      }
      off += nr[d][i];
    }
    if (nj) matvec_batch_hip(jobs, nj, xin, (uint32_t)cols, D.stream);
    // One copy back for all of them: the outputs were laid out contiguously on device for exactly
    // this reason.
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_y, total[d] * sizeof(float), hipMemcpyDeviceToHost,
                                 D.stream));
  }
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!total[d]) continue;
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_DRAIN(D);
    uint64_t off = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (!nr[d][i]) continue;
      std::memcpy(y[i] + r0[d][i], D.h_y + off, nr[d][i] * sizeof(float));
      off += nr[d][i];
    }
  }
  st_.calls += n;
  return true;
}

// A SECOND STREAM OVERLAPS EXECUTION, NOT DISPATCH, which is why kv_commit stays on the main stream:
// an extra small launch costs the same on either stream, so moving one there measures flat. The
// shared expert's side stream pays only because shexp is bandwidth work with an idle memory pipeline
// beside it. Do not try it on `router`, `reduce`, `hc_pre`, `hc_post` or `comp_coll` — those are
// dispatch-bound, and the lever there is fewer launches, not more streams.

bool DenseGpu::attn_pre(int32_t qa, int32_t kv, uint64_t qr, uint32_t width, const int32_t* h,
                        const uint64_t* rows, uint64_t cols, uint32_t n, float* const* y) {
  AFF_TRACE(1);
  if (!impl_ || impl_->dev.empty()) return false;
  // `norm` must already be in VRAM: this is the one entry point with no host-x fallback, because
  // the whole point is that the batch reads the device copy exactly once for six matrices.
  if (!impl_->dev[0].d_norm || pre_q_ || pre_kv_ || pre_n_) return false;
  if (qa < 0 || kv < 0 || (size_t)qa >= ent_.size() || (size_t)kv >= ent_.size()) return false;
  if (n + 2 > kMvBatchMax) return false;
  const size_t R = impl_->dev.size();
  for (size_t d = 0; d < R; ++d) {
    if (!ensure_single_arena(*impl_, d)) return false;
  }

  // Every check attn_q and attn_kv make about their FIRST matvec, made here. If one of them would
  // have refused, the caller must be left on a path where it still owns the whole chain. Both are
  // Rep, so the projections land whole at the same two offsets on both cards and attn_q/attn_kv
  // find them there without knowing anything about ranks.
  const Entry& A = ent_[qa];
  const Entry& K = ent_[kv];
  if (A.cols != cols || A.split != Split::Rep || A.rows < qr) return false;
  if (K.cols != cols || K.split != Split::Rep || K.rows < width) return false;
  for (uint32_t i = 0; i < n; ++i) {
    if (h[i] < 0 || (size_t)h[i] >= ent_.size() || !y[i]) return false;
    const Entry& e = ent_[h[i]];
    if (e.cols != cols || e.split == Split::Col) return false;
  }
  for (size_t d = 0; d < R; ++d) {
    uint64_t total = qr + width;
    for (uint32_t i = 0; i < n; ++i) {
      row_band(ent_[h[i]].sh[d], rows[i], &pre_r0_[d][i], &pre_nr_[d][i]);
      total += pre_nr_[d][i];
    }
    if (total > impl_->dev[d].cap_mid) return false;
    pre_total_[d] = total - (qr + width);
  }

  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));

    MvJob jobs[kMvBatchMax];
    no_ps(A.sh[d].ps || K.sh[d].ps, "the fused single-token wq_a/wkv matvec");
    jobs[0] = MvJob{A.sh[d].data, A.sh[d].scales, A.quant, (uint32_t)qr, D.d_y};
    jobs[1] = MvJob{K.sh[d].data, K.sh[d].scales, K.quant, width, D.d_y + qr};
    uint32_t nj = 2;
    uint64_t off = qr + width;
    for (uint32_t i = 0; i < n; ++i) {
      if (!pre_nr_[d][i]) continue;
      const Entry& e = ent_[h[i]];
      const uint64_t local = pre_r0_[d][i] - e.sh[d].row0;
      jobs[nj++] = MvJob{shard_rows(e.sh[d], e.quant, local), shard_scales(e.sh[d], local),
                         e.quant, (uint32_t)pre_nr_[d][i], D.d_y + off};
      off += pre_nr_[d][i];
    }
    matvec_batch_hip(jobs, nj, D.d_norm, (uint32_t)cols, D.stream);

    // The compressor half goes to the host now and is WAITED FOR LATER. Between here and
    // comp_collect the caller issues the rest of both attention chains, and every one of those
    // launches is queued behind this copy on the same stream, so the wait costs nothing that was
    // not going to be spent anyway.
    if (pre_total_[d])
      AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_y + qr + width, pre_total_[d] * sizeof(float),
                                   hipMemcpyDeviceToHost, D.stream));
  }
  pre_q_ = true; pre_kv_ = true;
  pre_qr_ = qr; pre_width_ = width;
  pre_n_ = n;
  for (uint32_t i = 0; i < n; ++i) pre_y_[i] = y[i];
  st_.calls += n + 2;
  return true;
}

bool DenseGpu::comp_collect() {
  if (!impl_ || impl_->dev.empty()) return false;
  // attn_q and attn_kv must both have taken their projection by now. If either did not, the batch
  // computed an operand nobody consumed and the chain that skipped it ran on stale scratch — silent
  // wrong output, so refuse rather than paper over it.
  if (pre_q_ || pre_kv_) {
    aff::ui::fatal("fatal: attn_pre's projections were never consumed (q=%d kv=%d)\n",
                 (int)pre_q_, (int)pre_kv_);
    std::abort();
  }
  const uint32_t n = pre_n_;
  pre_n_ = 0;
  if (!n) return true;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!pre_total_[d]) continue;
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_DRAIN(D);
    uint64_t off = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (!pre_nr_[d][i]) continue;
      std::memcpy(pre_y_[i] + pre_r0_[d][i], D.h_y + off, pre_nr_[d][i] * sizeof(float));
      off += pre_nr_[d][i];
    }
  }
  return true;
}

// Replicated allocation, row-split decode matvec — two decisions, both deliberate. Decode's logits
// go to the host for top-k either way, so a row split needs no exchange and each card writes its own
// half rather than leaving one idle. Prefill's top-k runs on device over all the logits at once and
// needs the whole gate in one place, and the gate is small enough to replicate. So `router_rows` is
// a compute split, not an allocation one.

namespace {
inline bool router_rank0_only_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("AFF_ROUTER_RANK0_ONLY");
    return !(v && *v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0));
  }();
  return on;
}
inline void router_band(size_t rank, size_t R, uint32_t n_expert, bool r0_only, size_t owner,
                        uint64_t* r0, uint64_t* nr) {
  if (r0_only) {
    *r0 = (rank == owner) ? 0u : n_expert;
    *nr = (rank == owner) ? n_expert : 0u;
    return;
  }
  const uint64_t per = ((uint64_t)n_expert + R - 1u) / R;
  *r0 = std::min<uint64_t>((uint64_t)rank * per, n_expert);
  *nr = std::min<uint64_t>(per, (uint64_t)n_expert - *r0);
}
}  // namespace

int32_t DenseGpu::reg_router(const uint16_t* w, const float* bias, uint32_t n_expert,
                             uint64_t n_embd, bool replicated) {
  if (!impl_ || !w || impl_->dev.empty()) return -1;
  (void)bias;
  const size_t R = impl_->dev.size();
  const int32_t h = (int32_t)n_router_;
  const bool rep_here = replicated;
  const bool r0_only = rep_here ? false : router_rank0_only_enabled();
  const size_t owner = impl_->router_owner_for(h);
  if (r0_only && n_router_ == 0 && R >= 2u) {
    uint64_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
    (void)hip_free_vram_checked(impl_->dev[0].id, &f0, &t0);
    (void)hip_free_vram_checked(impl_->dev[owner].id, &f1, &t1);
    if (impl_->router_split) {
      aff::ui::err("dense-gpu: router split 50/50 across %zu ranks (AFF_ROUTER_RANK=split)\n", R);
    } else {
      aff::ui::err("dense-gpu: router owner rank %zu (rank 0 free %.0f MiB, owner free %.0f MiB)\n",
                   owner, f0 / 1048576.0, f1 / 1048576.0);
    }
  }
  if (n_expert > r_max_expert_) r_max_expert_ = n_expert;
  auto rollback_router = [&](size_t count) {
    for (size_t k = 0; k < count; ++k) {
      Impl::Dev& KD = impl_->dev[k];
      if (KD.router.size() > (size_t)h) {
        if (KD.router.back() && !weight_slab_owns(KD, KD.router.back())) {
          (void)aff_set_device_force(KD.id);
          (void)hipFree(KD.router.back());
        }
        KD.router.pop_back();
      }
    }
  };
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    uint64_t r0 = 0, nr = 0;
    router_band(d, R, n_expert, r0_only, owner, &r0, &nr);
    if (r0_only && d != owner) {
      D.router.push_back(nullptr);
      D.router_row0 = r0;
      continue;
    }
    const uint64_t nbytes = (uint64_t)n_expert * n_embd * sizeof(uint16_t);  // bf16, half of f32
    // Refuse rather than displace experts if the card is tight. The host path is correct and only
    // slower, so a silent CPU fallback here is a degradation, not a failure.
    size_t freeb = 0, totalb = 0;
    AFF_HIP_CHECK(hipMemGetInfo(&freeb, &totalb));
    if (!weight_slab_can_fit(D, nbytes) && freeb < nbytes + kAllocHeadroom) {
      rollback_router(d);
      return -1;
    }
    uint16_t* p = nullptr;
    if (nbytes && !dense_weight_alloc(D, d, nbytes, freeb, kAllocHeadroom, &p)) {
      rollback_router(d);
      return -1;
    }
    if (nbytes) AFF_HIP_CHECK(hipMemcpy(p, w, nbytes, hipMemcpyHostToDevice));
    if (!D.d_rlog || n_expert > D.d_rlog_cap) {
      if (D.d_rlog) { (void)hipFree(D.d_rlog); D.d_rlog = nullptr; D.d_rlog_cap = 0; }
      if (hipMalloc(&D.d_rlog, (size_t)n_expert * sizeof(float)) != hipSuccess) {
        if (!weight_slab_owns(D, p)) (void)hipFree(p);
        rollback_router(d);
        return -1;
      }
      D.d_rlog_cap = n_expert;
    }
    D.router.push_back(p);
    D.router_row0 = r0;
    st_.bytes += nbytes;
  }
  impl_->router_owners.push_back(owner);
  impl_->router_replicated.push_back(rep_here ? 1u : 0u);
  {
    Impl::RegisteredRouterBias rb{};
    rb.src = bias;
    rb.n_expert = n_expert;
    rb.replicated = rep_here;
    rb.owner = owner;
    if (bias && n_expert) rb.host_copy.assign(bias, bias + n_expert);
    impl_->reg_bias.push_back(std::move(rb));
  }
  ++st_.tensors;
  return (int32_t)(n_router_++);
}

bool DenseGpu::ensure_router_biases_uploaded() {
  if (!impl_) return false;
  const size_t R = impl_->dev.size();
  for (size_t h = 0; h < impl_->reg_bias.size() && h < n_router_; ++h) {
    const auto& rb = impl_->reg_bias[h];
    if (!rb.src || rb.host_copy.empty()) continue;
    auto upload_rank = [&](size_t d) {
      Impl::Dev& D = impl_->dev[d];
      if (!D.router[h] || !D.b_rbias || rb.n_expert > D.r_bias_stride || h >= D.rbias_src.size())
        return;
      if (D.rbias_src[h] != rb.src) {
        AFF_HIP_CHECK(aff_set_device_force(D.id));
        AFF_HIP_CHECK(hipMemcpyAsync(D.b_rbias + h * D.r_bias_stride, rb.host_copy.data(),
                                     rb.n_expert * sizeof(float), hipMemcpyHostToDevice, D.stream));
        D.rbias_src[h] = rb.src;
      }
    };
    if (rb.replicated) {
      for (size_t d = 0; d < R; ++d) upload_rank(d);
    } else {
      upload_rank(rb.owner < R ? rb.owner : 0u);
    }
  }
  return true;
}

bool DenseGpu::router(int32_t h, const float* x, uint32_t n_expert, uint64_t n_embd,
                      float* logits) {
  AFF_TRACE(12);
  if (h < 0 || (size_t)h >= n_router_ || !logits) return false;
  aff_invalidate_tls_device();
  const size_t R = impl_->dev.size();
  const bool r0_only = router_rank0_only_enabled();
  const size_t owner = impl_->router_owner_for(h);
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    uint64_t r0 = 0, nr = 0;
    router_band(d, R, n_expert, r0_only, owner, &r0, &nr);
    if (!D.router[h] || !D.d_rlog || !nr) continue;
    if (!ensure_single_arena(*impl_, d)) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    // x == null: the norm is already in VRAM from hc_pre, so nothing crosses the bus on the way in
    // and only 512 B of logits comes back from each card.
    const float* xin = x ? D.d_x : D.d_norm;
    if (x) AFF_STAGE_UP(D, kStgMv, D.d_x, x, n_embd, D.stream);
    matvec_bf16_hip(D.router[h] + r0 * n_embd, xin, (uint32_t)nr, (uint32_t)n_embd,
                    D.d_rlog, D.stream);
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_rlog, nr * sizeof(float),
                                 hipMemcpyDeviceToHost, D.stream));
  }
  // This drain exists because the host cannot dispatch routed experts until it knows which six won.
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    uint64_t r0 = 0, nr = 0;
    router_band(d, R, n_expert, r0_only, owner, &r0, &nr);
    if (!D.router[h] || !D.d_rlog || !nr) continue;
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_DRAIN(D);
    std::memcpy(logits + r0, D.h_y, nr * sizeof(float));
  }
  ++st_.calls;
  return true;
}

// The device router need not use the drained path's matvec kernel, only its arithmetic to within a
// rounding. It computes every row and the drained path computes half of them, so the two land on
// different row-splitting kernels and reduce in different orders. The selected SET agrees; only the
// renormalised weight differs by an ulp or two, from sqrtsoftplus going through the GPU's expf and
// log1pf rather than libm. Forcing the two onto one kernel costs more than that gap is worth.

namespace {

// ---- hyper-connections -------------------------------------------------------------------------
//
// The arithmetic here is trivial; the point is location. The 4-lane residual state IS the model's
// hidden state, and while it lived on the host every layer dragged it back across the bus. Moving it
// to the device is what lets a whole sublayer stay device-resident.

// The gates are computed one lane per matrix element and with no barriers, which needs the lane
// layout to be a power-of-two square inside one wave: comb[l] with l = src + dst * n_hc puts the src
// bits low and the dst bits directly above, so a sum over either axis is a butterfly over a
// contiguous bit field. The alternative runs the Sinkhorn sweeps on one thread while the rest of the
// block waits.
__device__ __host__ inline bool hc_gates_wave_ok(uint32_t n_hc) {
  return n_hc >= 1 && (n_hc & (n_hc - 1)) == 0 && n_hc * n_hc <= 32;
}
// Block width for every hc kernel. 256 is what makes the split-K arithmetic below exact.
constexpr uint32_t kHcThreads = 256;
// Split-K factor for hc_mixgram_kernel: 24 rows x 8 = 192 blocks, and 16384/8 = 2048 columns a
// block is exactly one uint4 a lane at 256 threads.
constexpr uint32_t kHcSplit = 8;

// Upper triangle of the symmetric n_hc x n_hc Gram, enumerated (a,b) with a<=b. NT floats is the
// entire dependency everything downstream has on the whole of hc.
template <uint32_t NH>
static constexpr uint32_t kHcTri = NH * (NH + 1) / 2;

// The gates split in two: neither half reads the other, since the sweeps produce `comb` alone and
// the map (cur, norm) needs only `pre` and the RMS scalar. Running them together parks the whole
// grid on one wave computing a value hc_post does not read until a sublayer later.
template <uint32_t NH>
__device__ inline void hc_gates_pre(const float* __restrict__ mix, float mix_scale,
                                    const float* __restrict__ scale,
                                    const float* __restrict__ base, float* pre, float* post,
                                    float hc_eps, uint32_t lane) {
  if (lane < NH) {
    const float z = mix[lane] * mix_scale * scale[0] + base[lane];
    pre[lane] = 1.0f / (1.0f + __expf(-z)) + hc_eps;
    const uint32_t o = NH + lane;
    const float z2 = mix[o] * mix_scale * scale[1] + base[o];
    post[lane] = 2.0f / (1.0f + __expf(-z2));
  }
}

// The Sinkhorn's shuffles go through DPP row_xmask rather than ds_bpermute. `__shfl_xor` lowers to
// ds_bpermute_b32 — an LDS round trip with a full wait after it — and this is ONE wave with nothing
// to interleave, so all of that is dependent latency.
//
// BIT-IDENTICAL, not an approximation: DPP16's xor is over a row of 16 lanes and the reduction is
// over lanes 0-15, exactly one row, so every lane reads the same source lane and merely skips LDS.
// Replacing the two IEEE divides with v_rcp_f32 would be shorter still, but it is about an ulp off,
// and a perturbation that size walks into a repetition loop a few tokens later.
template <int CTRL>
__device__ inline float hc_dpp_xor(float x) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), CTRL, 0xf, 0xf, true));
}

// DPP's control field is an immediate, so the mask must reach it as a compile-time constant. The
// sweeps below unroll fully over a template NH, so `m` is constant in each copy and this folds to
// one instruction. A switch rather than a template parameter so the loop form survives.
__device__ inline float hc_sk_xor(float v, uint32_t m) {
  switch (m) {
    case 1: return hc_dpp_xor<0x161>(v);
    case 2: return hc_dpp_xor<0x162>(v);
    case 4: return hc_dpp_xor<0x164>(v);
    case 8: return hc_dpp_xor<0x168>(v);
    default: return __shfl_xor(v, (int)m);           // >16 lanes apart: not a DPP16 row
  }
}

// The Sinkhorn alone, writing wherever it is told — LDS when a later __syncthreads publishes it,
// global when nothing in the block waits. Every lane must reach the shuffles, including those past
// NH*NH: a shuffle is wave-wide and guarding it is undefined. Those lanes carry -1e30 and never
// contribute, because an xor within the low 2*log2(NH) bits keeps a valid lane's partner valid.
template <uint32_t NH>
__device__ inline void hc_sinkhorn_only(const float* __restrict__ mix, float mix_scale,
                                        const float* __restrict__ scale,
                                        const float* __restrict__ base, float* comb,
                                        uint32_t iters, float hc_eps, uint32_t lane) {
  constexpr uint32_t nn = NH * NH;
  // row_xmask is DPP16 — equivalent to __shfl_xor only while the mask stays inside a 16-lane row.
  static_assert(nn <= 16, "DPP row_xmask is a 16-lane row; NH*NH must fit in one");
  float c = lane < nn ? mix[2 * NH + lane] * mix_scale * scale[2] + base[2 * NH + lane] : -1e30f;
  // Softmax over src per dst, then columns once. Not the loop body: starting with a column sweep
  // converges somewhere else.
  float m = c;
#pragma unroll
  for (uint32_t o = 1; o < NH; o <<= 1) m = fmaxf(m, hc_sk_xor(m, o));
  c = __expf(c - m);
  float s = c;
#pragma unroll
  for (uint32_t o = 1; o < NH; o <<= 1) s += hc_sk_xor(s, o);
  c = c / s + hc_eps;
  s = c;
#pragma unroll
  for (uint32_t o = NH; o < nn; o <<= 1) s += hc_sk_xor(s, o);
  c *= 1.0f / (s + hc_eps);
  for (uint32_t it = 1; it < iters; ++it) {
    s = c;
#pragma unroll
    for (uint32_t o = 1; o < NH; o <<= 1) s += hc_sk_xor(s, o);
    c *= 1.0f / (s + hc_eps);
    s = c;
#pragma unroll
    for (uint32_t o = NH; o < nn; o <<= 1) s += hc_sk_xor(s, o);
    c *= 1.0f / (s + hc_eps);
  }
  if (lane < nn) comb[lane] = c;
}

// hc_pre's larger half: the hc_*_fn matvec and the Gram, in one launch. Two things shape it:
//
//   * `fn` is read one uint4 a lane, so a wave-pass covers a whole cacheline. A narrower load
//     discards most of every line it fetches and runs at a fraction of the coalesced ceiling.
//   * there are only a couple of dozen output rows, far too few blocks to fill the card. The
//     parallelism is in the long REDUCTION, not the outputs, so the grid is (rows x SPLIT) and pass
//     two sums the partials.
//
// The Gram rides on the first KM blocks, which is what makes this one launch instead of two — it is
// small beside the matvec and reads the same `hc`.
//
// WHICH BLOCKS CARRY THE GRAM MUST NOT CHANGE gpart's DECOMPOSITION: pass two's summation order
// follows it, and a perturbation of a few ulp flips an argmax that becomes the next input. A version
// that keyed the Gram to a swept parameter passed every accuracy check against a double reference
// and still walked into a repetition loop ten tokens later.
template <uint32_t NH, uint32_t SPLIT>
__global__ __launch_bounds__(kHcThreads) void hc_mixgram_kernel(const float* __restrict__ hc,
                                                                const uint16_t* __restrict__ fn,
                                                                float* __restrict__ mpart,
                                                                float* __restrict__ gpart,
                                                                uint32_t n_embd) {
  constexpr uint32_t KM = 2 * NH + NH * NH, NT = kHcTri<NH>;
  const uint32_t flat = n_embd * NH;
  const uint32_t r = blockIdx.x / SPLIT, s = blockIdx.x % SPLIT;
  const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t nwarp = blockDim.x >> 5;
  __shared__ float red[kHcThreads / 32];

  const uint32_t per = flat / SPLIT;
  const uint32_t c0 = s * per;
  float acc = 0.0f;
  for (uint32_t c = c0 + tid * 8u; c < c0 + per; c += blockDim.x * 8u) {
    const uint4 wv = *(const uint4*)(fn + (size_t)r * flat + c);
    const float4 x0 = *(const float4*)(hc + c);
    const float4 x1 = *(const float4*)(hc + c + 4);
    const uint16_t* wh = (const uint16_t*)&wv;
#define AFF_HCW(i) __uint_as_float((uint32_t)wh[i] << 16)
    acc += AFF_HCW(0) * x0.x + AFF_HCW(1) * x0.y + AFF_HCW(2) * x0.z + AFF_HCW(3) * x0.w;
    acc += AFF_HCW(4) * x1.x + AFF_HCW(5) * x1.y + AFF_HCW(6) * x1.z + AFF_HCW(7) * x1.w;
#undef AFF_HCW
  }
  acc = aff::wave_reduce_add_dpp(acc);
  if (lane == 0) red[warp] = acc;
  aff::lds_barrier();
  if (tid == 0) {
    float t = 0.0f;
    for (uint32_t w = 0; w < nwarp; ++w) t += red[w];
    mpart[(size_t)s * KM + r] = t;
  }

  if (blockIdx.x >= KM) return;                          // the first KM blocks carry the Gram
  const uint32_t gg = blockIdx.x;
  __shared__ float redg[NT][kHcThreads / 32];
  float gacc[NT];
#pragma unroll
  for (uint32_t i = 0; i < NT; ++i) gacc[i] = 0.0f;
  for (uint32_t d = gg * blockDim.x + tid; d < n_embd; d += KM * blockDim.x) {
    float v[NH];
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h) v[h] = hc[(size_t)h * n_embd + d];
    uint32_t k = 0;
#pragma unroll
    for (uint32_t a = 0; a < NH; ++a)
#pragma unroll
      for (uint32_t b = a; b < NH; ++b) gacc[k++] += v[a] * v[b];
  }
#pragma unroll
  for (uint32_t i = 0; i < NT; ++i) {
    float t = aff::wave_reduce_add_dpp(gacc[i]);
    if (lane == 0) redg[i][warp] = t;
  }
  aff::lds_barrier();
  if (tid < NT) {
    float t = 0.0f;
    for (uint32_t w = 0; w < nwarp; ++w) t += redg[tid][w];
    gpart[(size_t)gg * NT + tid] = t;
  }
}

// Pass two. Most of this pair's cost is the two launch boundaries and the Sinkhorn — a dependent
// chain on one wave that the whole grid waits behind — rather than pass one's traffic. So the fixes
// live here:
//
//   * NBG and NBM are template parameters. As runtime arguments each gather becomes a chain of
//     dependent global loads the compiler cannot unroll.
//   * The Sinkhorn gets a block of its own, which computes nothing else and maps nothing, so the
//     kernel costs max(map, Sinkhorn) rather than Sinkhorn then map. Running it on block 0 without
//     that overlap buys nothing.
//   * That block skips the gates and the fp64 quadratic form, which are dead on it and sit ahead of
//     the Sinkhorn on the same wave; and the map's loads hoist above the first barrier, since
//     nothing in the warp-0 chain feeds their addresses.
//
// All of it is bit-identical by construction: same values, same summation order, work removed only
// where its result was never read.
template <uint32_t NH, uint32_t NBG, uint32_t NBM>
__global__ __launch_bounds__(kHcThreads) void hc_apply_mg2_kernel(
    const float* __restrict__ hc, const float* __restrict__ gpart,
    const float* __restrict__ mpart,
    const float* __restrict__ scale, const float* __restrict__ base, const float* __restrict__ nw,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    float* __restrict__ cur, float* __restrict__ norm, const float* __restrict__ pre_in,
    uint32_t n_embd, uint32_t iters, float hc_eps, float rms_eps) {
  constexpr uint32_t KM = 2 * NH + NH * NH, NT = kHcTri<NH>;
  // s_pre holds the mix this collapse USES; s_pre_new the one this sublayer COMPUTED. They are the
  // same on V4. On V4.1 the block collapses with what the previous sublayer computed (`pre_in`) and
  // hands its own forward — see the shift in the reference's Block.forward.
  __shared__ float s_g[NH * NH], s_pre[NH], s_pre_new[NH], s_post[NH], s_inv, s_mix[KM];
  const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // The last block runs the Sinkhorn and maps nothing. `blockIdx.x != 0` guards a one-block grid,
  // where block 0 would be `last` and skipping the gates would drop the pre/post publish.
  const bool last = blockIdx.x == gridDim.x - 1;
  const bool dead = last && blockIdx.x != 0;

  // Issued FIRST, before the gathers: these are the map's loads and the map is the last thing in
  // the kernel, but nothing in the warp-0 chain feeds their ADDRESSES — only the s_pre[h] they are
  // multiplied by. The deployed geometry is n_embd=4096 over 16 mapping blocks of 256, exactly one
  // iteration a thread, so this prefetches the whole map; the loop keeps its general form.
  const uint32_t d0 = blockIdx.x * blockDim.x + tid;
  const bool pf = !dead && d0 < n_embd;
  float pv[NH], pw = 1.0f;
  if (pf) {
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h) pv[h] = hc[(size_t)h * n_embd + d0];
    pw = nw ? nw[d0] : 1.0f;
  }

  if (tid < NT) {
    float s = 0.0f;
#pragma unroll
    for (uint32_t b = 0; b < NBG; ++b) s += gpart[(size_t)b * NT + tid];
    uint32_t a = 0, bb = 0, k = 0;                   // (a,b) from the triangle index
#pragma unroll
    for (uint32_t i = 0; i < NH; ++i)
#pragma unroll
      for (uint32_t j = i; j < NH; ++j) { if (k == tid) { a = i; bb = j; } ++k; }
    s_g[a * NH + bb] = s;
    s_g[bb * NH + a] = s;
  }
  if (tid < KM) {
    float s = 0.0f;
#pragma unroll
    for (uint32_t b = 0; b < NBM; ++b) s += mpart[(size_t)b * KM + tid];
    s_mix[tid] = s;
  }
  lds_barrier();

  if (warp == 0) {
    float tr = 0.0f;
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h) tr += s_g[h * NH + h];
    const float mix_scale = rsqrtf(tr / (float)(n_embd * NH) + rms_eps);
    if (!dead) {
      hc_gates_pre<NH>(s_mix, mix_scale, scale, base, s_pre, s_post, hc_eps, lane);
      // Same wave, so the LDS write below is visible to lane 0's read that follows — the pattern
      // hc_gates_pre itself relies on.
      if (lane < NH) {
        s_pre_new[lane] = s_pre[lane];
        if (pre_in) s_pre[lane] = pre_in[lane];
      }
      if (lane == 0) {
        // Double, because pre^T G pre is algebraically a sum of squares but not numerically: G's
        // off-diagonals are signed, and an f32 contraction of the form can cancel several digits for
        // anti-correlated lanes. f32 measures identical on random hc — which is exactly the input
        // that cannot show the failure — so this stays until an anti-correlated case says otherwise.
        double q = 0.0;
#pragma unroll
        for (uint32_t a = 0; a < NH; ++a)
#pragma unroll
          for (uint32_t b = 0; b < NH; ++b)
            q += (double)s_pre[a] * (double)s_pre[b] * (double)s_g[a * NH + b];
        s_inv = rsqrtf((float)(q / (double)n_embd) + rms_eps);
      }
    }
    // Nothing in this block waits on `comb`, so it goes straight to global and skips the LDS.
    if (last) hc_sinkhorn_only<NH>(s_mix, mix_scale, scale, base, comb_out, iters, hc_eps, lane);
  }
  lds_barrier();

  if (blockIdx.x == 0 && tid < NH) {
    pre_out[tid] = pre_in ? s_pre_new[tid] : s_pre[tid];
    post_out[tid] = s_post[tid];
  }
  if (last) return;                                  // the extra block maps nothing
  const float inv = s_inv;
  const uint32_t nmap = gridDim.x - 1u;
  bool first = true;
  for (uint32_t d = d0; d < n_embd; d += nmap * blockDim.x) {
    const bool have = pf && first;                   // already prefetched above
    float a2 = 0.0f;
#pragma unroll
    for (uint32_t h = 0; h < NH; ++h)
      a2 += (have ? pv[h] : hc[(size_t)h * n_embd + d]) * s_pre[h];
    cur[d] = a2;
    norm[d] = a2 * inv * (have ? pw : (nw ? nw[d] : 1.0f));
    first = false;
  }
}

// The expand arithmetic, factored out so the plain kernel and the fused one cannot drift apart. `b`
// is the block value for this `d`, however obtained: read from global by the kernel below, or still
// in a register from the exchange by the one after it.
//
// NH is a template parameter and everything is loaded once into registers because the loops only
// unroll if the compiler can see the trip count — otherwise `hc[src * n_embd + d]` sits in the
// inner loop (16 loads of 4 values at NH=4) and `post`/`comb` are re-read every iteration.
template <uint32_t NH>
__device__ inline void hc_expand_body(float* __restrict__ out_hc, float b,
                                      const float* __restrict__ hc, const float* __restrict__ post,
                                      const float* __restrict__ comb, uint32_t n_embd, uint32_t d) {
  float v[NH], p[NH], c[NH * NH];
#pragma unroll
  for (uint32_t src = 0; src < NH; ++src) v[src] = hc[(size_t)src * n_embd + d];
#pragma unroll
  for (uint32_t i = 0; i < NH; ++i) p[i] = post[i];
#pragma unroll
  for (uint32_t i = 0; i < NH * NH; ++i) c[i] = comb[i];
#pragma unroll
  for (uint32_t dst = 0; dst < NH; ++dst) {
    float acc = b * p[dst];
#pragma unroll
    for (uint32_t src = 0; src < NH; ++src) acc += c[dst + src * NH] * v[src];
    out_hc[(size_t)dst * n_embd + d] = acc;
  }
}

// Every consumer leaves the block ZEROED. The FFN sublayer accumulates into `d_block` from two
// independent sources, so the block must be zero before either runs — otherwise a hipMemsetAsync per
// layer per rank, which is a blit kernel and a launch boundary for 16 KiB. hc_post is the last
// reader in every sublayer and its grid partitions the same elements the same way, so it stores the
// zero on its way out. The attention sublayer never needed one: `attn_out`'s wo_b matvec stores
// rather than accumulates.
//
// Safe against the shared expert, the one writer not on this stream, because its launches are held
// until shexp_collect() releases them, which is after hc_post.
template <uint32_t NH>
__global__ __launch_bounds__(256) void hc_expand_reg_kernel(float* __restrict__ out_hc,
                                                            float* __restrict__ block,
                                                            const float* __restrict__ hc,
                                                            const float* __restrict__ post,
                                                            const float* __restrict__ comb,
                                                            uint32_t n_embd) {
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= n_embd) return;
  hc_expand_body<NH>(out_hc, block[d], hc, post, comb, n_embd, d);
  block[d] = 0.0f;
}

// The plain residual path, for layers without a hyper-connection control. ZB says whether `block`
// is the sublayer's accumulator, which this call drains and must leave zero, or a staging buffer
// somebody else owns — `block_add_host` passes the host tier's partial here and zeroing THAT would
// throw the contribution away on the next call that read it.
template <bool ZB>
__global__ __launch_bounds__(256) void hc_add_kernel(float* __restrict__ hc,
                                                     float* __restrict__ block,
                                                     uint32_t n_embd) {
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d < n_embd) {
    hc[d] += block[d];
    if (ZB) block[d] = 0.0f;
  }
}

// ---- the sublayer's all-reduce, folded into the kernel that consumes its result ----------------
//
// `block_reduce` and `hc_post` are adjacent at every call site, and in decode every reduce the
// engine issues is one of that pair — two a layer, 86 a token. So the exchange wrote 16 KiB into
// `d_block` and the very next kernel read it straight back out, a whole launch to move a value that
// could have stayed in a register.
//
// Exact because the expand is elementwise in `d`: block b of the expand owns the chunk block b of
// the exchange would have owned, so the grids line up block for block and no cross-block
// communication is added. The sum is the same f32 add in the same operand order as tp_ar_kernel's
// (mine first, peer second), so this is bit-identical to reduce-then-expand.
//
// It does NOT remove the handshake — both cards still pay the fabric round trip and the late one
// still waits. The `reduce` slot vanishes INTO `hc_post`; read the token rate, not the table.
__device__ inline void hc_ar_store_rel(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline void hc_ar_store_relaxed(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline unsigned int hc_ar_load_relaxed(const unsigned int* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline void hc_ar_fence_acq() {
#ifdef __HIP_DEVICE_COMPILE__
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
  std::atomic_thread_fence(std::memory_order_acquire);
#endif
}

// Push this block's chunk, release it, wait for the peer's, and return mine + the peer's for `d`.
// EVERY thread of the block must reach this — it contains two __syncthreads, so the usual
// `if (d >= n) return;` prologue has to move BELOW it or a partial block wedges the grid.
__device__ inline float hc_ar_exchange(const float* __restrict__ block, uint32_t d, bool live,
                                       float* peer_scratch, const float* __restrict__ my_scratch,
                                       unsigned int* peer_flags, unsigned int* my_flags,
                                       unsigned int* seq, uint32_t slot_stride) {
  __shared__ unsigned int s_seq;
  if (blockIdx.x == 0 && threadIdx.x == 0) hc_ar_store_relaxed(&peer_flags[kTpMaxBlocks], 1u);
  if (threadIdx.x == 0) s_seq = atomicAdd(&seq[blockIdx.x], 1u) + 1u;
  lds_barrier();
  const unsigned int s = s_seq;
  float* ps = peer_scratch + (size_t)(s & 1u) * slot_stride;
  const float* ms = my_scratch + (size_t)(s & 1u) * slot_stride;
  const float mine = live ? block[d] : 0.0f;
  if (live) ps[d] = mine;
  // Drain posted writes with no L2 invalidate, not __threadfence_system — see tp_allreduce.hip for
  // why the invalidate is waste on memory that was never cached. PCIe keeps posted writes to one
  // peer ordered, so the release below cannot overtake the data.
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  lds_barrier();
  if (threadIdx.x == 0) {
    hc_ar_store_rel(&peer_flags[blockIdx.x], s);
    unsigned long long z = 0;
    // Same generous bound as tp_ar_kernel: a lost peer degrades to a wrong answer, not a hung GPU.
    do {
#ifdef __HIP_DEVICE_COMPILE__
      __builtin_amdgcn_s_sleep(1);
#endif
      if (hc_ar_load_relaxed(&my_flags[blockIdx.x]) >= s) break;
    } while (++z <= kTpSpinMax);
  }
  lds_barrier();
  hc_ar_fence_acq();
  return live ? mine + ms[d] : 0.0f;
}

// The zero is safe under the exchange too: the peer never reads MY block, it reads what I pushed
// into ITS scratch, and that push happens inside hc_ar_exchange before this store.
template <uint32_t NH>
__global__ __launch_bounds__(256) void hc_expand_ar_kernel(float* __restrict__ out_hc,
                                                           float* __restrict__ block,
                                                           const float* __restrict__ hc,
                                                           const float* __restrict__ post,
                                                           const float* __restrict__ comb,
                                                           uint32_t n_embd, float* peer_scratch,
                                                           const float* __restrict__ my_scratch,
                                                           unsigned int* peer_flags,
                                                           unsigned int* my_flags,
                                                           unsigned int* seq,
                                                           uint32_t slot_stride) {
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  const bool live = d < n_embd;
  const float b = hc_ar_exchange(block, d, live, peer_scratch, my_scratch, peer_flags, my_flags,
                                 seq, slot_stride);
  if (!live) return;
  hc_expand_body<NH>(out_hc, b, hc, post, comb, n_embd, d);
  block[d] = 0.0f;
}

// The same fold for the layers without a hyper-connection control.
__global__ __launch_bounds__(256) void hc_add_ar_kernel(float* __restrict__ hc,
                                                        float* __restrict__ block,
                                                        uint32_t n_embd, float* peer_scratch,
                                                        const float* __restrict__ my_scratch,
                                                        unsigned int* peer_flags,
                                                        unsigned int* my_flags,
                                                        unsigned int* seq, uint32_t slot_stride) {
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  const bool live = d < n_embd;
  const float b = hc_ar_exchange(block, d, live, peer_scratch, my_scratch, peer_flags, my_flags,
                                 seq, slot_stride);
  if (live) { hc[d] += b; block[d] = 0.0f; }
}

template <uint32_t NH>
__global__ __launch_bounds__(1024) void hc_expand_ar_vec_kernel(float* __restrict__ out_hc,
                                                                float* __restrict__ block,
                                                                const float* __restrict__ hc,
                                                                const float* __restrict__ post,
                                                                const float* __restrict__ comb,
                                                                uint32_t n_embd,
                                                                float* peer_scratch,
                                                                const float* __restrict__ my_scratch,
                                                                unsigned int* peer_flags,
                                                                unsigned int* my_flags,
                                                                unsigned int* seq,
                                                                uint32_t slot_stride,
                                                                uint32_t per_blk4) {
  __shared__ unsigned int s_seq;
  if (blockIdx.x == 0u && threadIdx.x == 0u) hc_ar_store_relaxed(&peer_flags[kTpMaxBlocks], 1u);
  if (threadIdx.x == 0u) s_seq = atomicAdd(&seq[blockIdx.x], 1u) + 1u;
  lds_barrier();
  const unsigned int s = s_seq;

  const uint32_t n4 = n_embd >> 2;
  const uint32_t b_start = blockIdx.x * per_blk4;
  const uint32_t b_end = min(n4, b_start + per_blk4);
  const float4* __restrict__ blk4 = reinterpret_cast<const float4*>(block);
  float4* __restrict__ ps4 = reinterpret_cast<float4*>(peer_scratch + (size_t)(s & 1u) * slot_stride);
  const float4* __restrict__ ms4 =
      reinterpret_cast<const float4*>(my_scratch + (size_t)(s & 1u) * slot_stride);

  // per_blk4 <= kTpWordsPerBlock (1400) and blockDim.x up to 1024 -> at most 2 vec4s/thread.
  const uint32_t idx0 = b_start + threadIdx.x;
  const uint32_t idx1 = idx0 + blockDim.x;
  const bool has0 = idx0 < b_end;
  const bool has1 = idx1 < b_end;
  const float4 m0 = has0 ? blk4[idx0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 m1 = has1 ? blk4[idx1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (has0) ps4[idx0] = m0;
  if (has1) ps4[idx1] = m1;
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  lds_barrier();

  if (threadIdx.x == 0u) hc_ar_store_rel(&peer_flags[blockIdx.x], s);

  float p[NH], c[NH * NH];
#pragma unroll
  for (uint32_t i = 0u; i < NH; ++i) p[i] = post[i];
#pragma unroll
  for (uint32_t i = 0u; i < NH * NH; ++i) c[i] = comb[i];
  float4 hv0[NH];
  if (has0) {
#pragma unroll
    for (uint32_t src = 0u; src < NH; ++src)
      hv0[src] = reinterpret_cast<const float4*>(hc + (size_t)src * n_embd)[idx0];
  }

  if (threadIdx.x == 0u) {
    unsigned long long z = 0;
    do {
#ifdef __HIP_DEVICE_COMPILE__
      __builtin_amdgcn_s_sleep(1);
#endif
      if (hc_ar_load_relaxed(&my_flags[blockIdx.x]) >= s) break;
    } while (++z <= kTpSpinMax);
  }
  lds_barrier();
  hc_ar_fence_acq();

  float4* __restrict__ blk_out4 = reinterpret_cast<float4*>(block);
  auto finish = [&](uint32_t idx4, const float4& m4, const float4* pre_hv) {
    const float4 peer = ms4[idx4];
    const float4 b = make_float4(m4.x + peer.x, m4.y + peer.y, m4.z + peer.z, m4.w + peer.w);
    float4 hv[NH];
#pragma unroll
    for (uint32_t src = 0u; src < NH; ++src) {
      hv[src] = pre_hv ? pre_hv[src]
                       : reinterpret_cast<const float4*>(hc + (size_t)src * n_embd)[idx4];
    }
#pragma unroll
    for (uint32_t dst = 0u; dst < NH; ++dst) {
      const float pd = p[dst];
      float4 acc = make_float4(b.x * pd, b.y * pd, b.z * pd, b.w * pd);
#pragma unroll
      for (uint32_t src = 0u; src < NH; ++src) {
        const float cs = c[dst + src * NH];
        acc.x += cs * hv[src].x;
        acc.y += cs * hv[src].y;
        acc.z += cs * hv[src].z;
        acc.w += cs * hv[src].w;
      }
      reinterpret_cast<float4*>(out_hc + (size_t)dst * n_embd)[idx4] = acc;
    }
    blk_out4[idx4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  };
  if (has0) finish(idx0, m0, hv0);
  if (has1) finish(idx1, m1, nullptr);
}

__global__ __launch_bounds__(1024) void hc_add_ar_vec_kernel(float* __restrict__ hc,
                                                            float* __restrict__ block,
                                                            uint32_t n_embd, float* peer_scratch,
                                                            const float* __restrict__ my_scratch,
                                                            unsigned int* peer_flags,
                                                            unsigned int* my_flags,
                                                            unsigned int* seq,
                                                            uint32_t slot_stride,
                                                            uint32_t per_blk4) {
  __shared__ unsigned int s_seq;
  if (blockIdx.x == 0u && threadIdx.x == 0u) hc_ar_store_relaxed(&peer_flags[kTpMaxBlocks], 1u);
  if (threadIdx.x == 0u) s_seq = atomicAdd(&seq[blockIdx.x], 1u) + 1u;
  lds_barrier();
  const unsigned int s = s_seq;

  const uint32_t n4 = n_embd >> 2;
  const uint32_t b_start = blockIdx.x * per_blk4;
  const uint32_t b_end = min(n4, b_start + per_blk4);
  float4* __restrict__ blk4 = reinterpret_cast<float4*>(block);
  float4* __restrict__ ps4 = reinterpret_cast<float4*>(peer_scratch + (size_t)(s & 1u) * slot_stride);
  const float4* __restrict__ ms4 =
      reinterpret_cast<const float4*>(my_scratch + (size_t)(s & 1u) * slot_stride);
  float4* __restrict__ hc4 = reinterpret_cast<float4*>(hc);

  const uint32_t idx0 = b_start + threadIdx.x;
  const uint32_t idx1 = idx0 + blockDim.x;
  const bool has0 = idx0 < b_end;
  const bool has1 = idx1 < b_end;
  const float4 m0 = has0 ? blk4[idx0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 m1 = has1 ? blk4[idx1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (has0) ps4[idx0] = m0;
  if (has1) ps4[idx1] = m1;
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  lds_barrier();

  if (threadIdx.x == 0u) hc_ar_store_rel(&peer_flags[blockIdx.x], s);
  const float4 hv0 = has0 ? hc4[idx0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if (threadIdx.x == 0u) {
    unsigned long long z = 0;
    do {
#ifdef __HIP_DEVICE_COMPILE__
      __builtin_amdgcn_s_sleep(1);
#endif
      if (hc_ar_load_relaxed(&my_flags[blockIdx.x]) >= s) break;
    } while (++z <= kTpSpinMax);
  }
  lds_barrier();
  hc_ar_fence_acq();

  if (has0) {
    const float4 p = ms4[idx0];
    hc4[idx0] = make_float4(hv0.x + m0.x + p.x, hv0.y + m0.y + p.y,
                            hv0.z + m0.z + p.z, hv0.w + m0.w + p.w);
    blk4[idx0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (has1) {
    const float4 h = hc4[idx1];
    const float4 p = ms4[idx1];
    hc4[idx1] = make_float4(h.x + m1.x + p.x, h.y + m1.y + p.y,
                            h.z + m1.z + p.z, h.w + m1.w + p.w);
    blk4[idx1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

__global__ __launch_bounds__(256) void pack_route_wt_kernel(uint32_t* __restrict__ sel,
                                                            const float* __restrict__ wt,
                                                            uint32_t nk) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i < nk) reinterpret_cast<float*>(sel + nk)[i] = wt[i];
}

__global__ __launch_bounds__(256) void head_pack_tm_kernel(const float* __restrict__ src,
                                                           float* __restrict__ dst, uint32_t nr,
                                                           uint32_t ld_src) {
  const uint32_t r = blockIdx.x * 256u + threadIdx.x;
  const uint32_t pos = blockIdx.y;
  if (r < nr) dst[(size_t)pos * nr + r] = src[(size_t)r * ld_src + pos];
}

__global__ __launch_bounds__(256) void head_unpack_tm_kernel(const float* __restrict__ src,
                                                             float* __restrict__ dst, uint32_t nr,
                                                             uint32_t ld_src, uint32_t r0,
                                                             uint32_t vocab) {
  const uint32_t r = blockIdx.x * 256u + threadIdx.x;
  const uint32_t pos = blockIdx.y;
  if (r >= nr) return;
  const float v = (ld_src == 1u) ? src[(size_t)pos * nr + r] : src[(size_t)r * ld_src + pos];
  dst[(size_t)pos * vocab + (r0 + r)] = v;
}

__global__ __launch_bounds__(256) void head_pack_tm_bf16_kernel(const float* __restrict__ src,
                                                                uint16_t* __restrict__ dst,
                                                                uint32_t nr, uint32_t ld_src) {
  const uint32_t r = blockIdx.x * 256u + threadIdx.x;
  const uint32_t pos = blockIdx.y;
  if (r < nr) dst[(size_t)pos * nr + r] = wmma::f32_to_bf16(src[(size_t)r * ld_src + pos]);
}

__global__ __launch_bounds__(256) void head_unpack_tm_bf16_kernel(const uint16_t* __restrict__ src,
                                                                  float* __restrict__ dst,
                                                                  uint32_t nr, uint32_t r0,
                                                                  uint32_t vocab) {
  const uint32_t r = blockIdx.x * 256u + threadIdx.x;
  const uint32_t pos = blockIdx.y;
  if (r < nr) dst[(size_t)pos * vocab + (r0 + r)] = wmma::bf16_to_f32(src[(size_t)pos * nr + r]);
}

__global__ __launch_bounds__(256) void draft_transpose_pad_kernel(const float* __restrict__ src,
                                                                  float* __restrict__ dst,
                                                                  uint32_t n_live,
                                                                  uint32_t nb_out, uint32_t cols,
                                                                  uint32_t src_col0 = 0u,
                                                                  uint32_t src_ld = 0u) {
  __shared__ float tile[32][33];
  const uint32_t tid = threadIdx.x;
  const uint32_t tx = tid & 31u, ty = tid >> 5;
  const uint32_t c0 = blockIdx.x * 32u, r0 = blockIdx.y * 32u;
  const uint32_t c = c0 + tx;
  const uint32_t sld = src_ld ? src_ld : cols;
#pragma unroll
  for (uint32_t k = 0u; k < 32u; k += 8u) {
    const uint32_t r = r0 + ty + k;
    tile[ty + k][tx] = (r < n_live && c < cols) ? src[(size_t)r * sld + src_col0 + c] : 0.0f;
  }
  lds_barrier();
  const uint32_t r_out = r0 + tx;
  if (r_out < nb_out) {
#pragma unroll
    for (uint32_t k = 0u; k < 32u; k += 8u) {
      const uint32_t c_out = c0 + ty + k;
      if (c_out < cols) dst[(size_t)c_out * nb_out + r_out] = tile[tx][ty + k];
    }
  }
}

// The norm weight ships f32 for these tensors, so this takes it as f32 and keeps the inner loop free
// of a widening branch per element.
__global__ __launch_bounds__(256) void rms_norm_f32_kernel(const float* __restrict__ x,
                                                           const float* __restrict__ w,
                                                           float* __restrict__ out, uint32_t n,
                                                           float eps) {
  __shared__ float red[32];
  const uint32_t tid = threadIdx.x, nt = blockDim.x;
  float acc = 0.0f;
  for (uint32_t i = tid; i < n; i += nt) { const float v = x[i]; acc += v * v; }
  const uint32_t lane = tid & 31, warp = tid >> 5;
  acc = aff::wave_reduce_add_dpp(acc);
  if (lane == 0) red[warp] = acc;
  lds_barrier();
  if (tid == 0) {
    float t = 0.0f;
    for (uint32_t k = 0; k < (nt + 31) / 32; ++k) t += red[k];
    red[0] = rsqrtf(t / (float)n + eps);
  }
  lds_barrier();
  const float inv = red[0];
  for (uint32_t i = tid; i < n; i += nt) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

__global__ __launch_bounds__(256) void draft_pack_f4_kernel(const float* __restrict__ src,
                                                            float* __restrict__ dst,
                                                            uint32_t n_vec4, uint32_t row_vec4,
                                                            uint32_t src_ld4) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i >= n_vec4) return;
  const uint32_t row = i / row_vec4;
  const uint32_t col4 = i - row * row_vec4;
  reinterpret_cast<float4*>(dst)[i] =
      reinterpret_cast<const float4*>(src)[(size_t)row * src_ld4 + col4];
}

__global__ __launch_bounds__(256) void draft_scatter_f4_kernel(const float* __restrict__ src,
                                                               float* __restrict__ dst,
                                                               uint32_t n_vec4, uint32_t row_vec4,
                                                               uint32_t dst_ld4) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i >= n_vec4) return;
  const uint32_t row = i / row_vec4;
  const uint32_t col4 = i - row * row_vec4;
  reinterpret_cast<float4*>(dst)[(size_t)row * dst_ld4 + col4] =
      reinterpret_cast<const float4*>(src)[i];
}
}

// Attention is head-parallel, which is why this sublayer needs one exchange rather than one per
// step: wq_a is replicated so both cards produce the same q_lora vector and normalise it, and wq_b
// is row-split at a head boundary, so card r owns heads [r*32, r*32+32) through RoPE, the attention
// and wo_a's groups. Nothing crosses until wo_b.
bool DenseGpu::attn_q(int32_t qa, int32_t qb, int32_t qn, const float* x, uint64_t hidden,
                      uint64_t qr, uint32_t n_head, uint32_t width, uint32_t n_rot, uint32_t pos,
                      RopeDerived rope, float eps, float* q_out, float* qrnorm_out) {
  AFF_TRACE(3);
  if (qa < 0 || qb < 0 || qn < 0) return false;
  if ((size_t)qa >= ent_.size() || (size_t)qb >= ent_.size() || (size_t)qn >= n_vec_) return false;
  const Entry& A = ent_[qa]; const Entry& B = ent_[qb];
  if (A.split != Split::Rep || B.split != Split::Row) return false;
  const size_t R = impl_->dev.size();
  for (size_t d = 0; d < R; ++d) {
    // A shard that ends mid-head would hand this rank a partial head to normalise and rotate.
    if (B.sh[d].row0 % width || B.sh[d].nrows % width) return false;
    if (B.sh[d].nrows > impl_->dev[d].cap_mid || qr > impl_->dev[d].cap_mid) return false;
  }

  for (size_t d = 0; d < R; ++d) {
    if (!ensure_single_arena(*impl_, d)) return false;
    Impl::Dev& D = impl_->dev[d];
    const uint64_t nq = B.sh[d].nrows;                // this card's heads, in floats
    const uint32_t nh = (uint32_t)(nq / width);
    AFF_HIP_CHECK(aff_set_device(D.id));
    const float* xin = x ? D.d_x : D.d_norm;
    if (x) AFF_STAGE_UP(D, kStgQ, D.d_x, x, hidden, D.stream);
    // wq_a may already be done: attn_pre puts it in the layer's one batched launch and leaves the
    // result at the head of d_y — on both cards, because wq_a is replicated. The flag is cleared
    // here so a second chain cannot read a buffer the first one's successor has overwritten.
    const float* qa_out = D.d_g;
    if (pre_q_ && !x && pre_qr_ == qr)
      qa_out = D.d_y;
    else
      launch_mv({A.sh[d].data, A.sh[d].scales, A.quant, A.sh[d].ps}, xin, (uint32_t)qr,
                (uint32_t)hidden, D.d_g, D.stream);
    // q goes straight into this card's attention input buffer, which holds ITS heads at offset 0; a
    // device-to-device copy from d_a instead is a large fraction of the matvec it would follow.
    // attend() runs on this stream ordered behind the rope, so there is no window in which a_q holds
    // a half-written q.
    const bool to_aq = attn_ok_ && nq <= (uint64_t)a_hpr_ * a_width_ && ensure_single_attn(d);
    float* const qdst = to_aq ? D.a_q : D.d_a;
    // The RMSNorm between wq_a and wq_b is a single-block launch on its own — one CU reducing a few
    // KB. wq_b reads exactly what it wrote, hundreds of blocks over, so it does the reduction itself;
    // bit-identical, see matvec_fp8_rn_kernel. d_u is only materialised for readers that want it.
    const bool want_u = (qrnorm_out && d == 0) || idx_want_qrn_;
    if (B.quant == AFF_FP8_E4M3 && D.vec[qn]) {
      no_ps(B.sh[d].ps, "the fused wq_b matvec+rmsnorm");
      matvec_fp8_rmsnorm_hip((const uint8_t*)B.sh[d].data, B.sh[d].scales, qa_out, D.vec[qn], eps,
                             (uint32_t)nq, (uint32_t)qr, qdst, want_u ? D.d_u : nullptr, D.stream);
    } else {
      hipLaunchKernelGGL(rms_norm_f32_kernel, dim3(1), dim3(256), 0, D.stream,
                         qa_out, D.vec[qn], D.d_u, (uint32_t)qr, eps);
      AFF_HIP_LAUNCH_CHECK();
      launch_mv({B.sh[d].data, B.sh[d].scales, B.quant, B.sh[d].ps}, D.d_u, (uint32_t)nq,
                (uint32_t)qr, qdst, D.stream);
    }
    // Per-head norm and the RoPE tail in one launch: a block owns a head, and the rotation only
    // touches the head that block just normalised.
    hipLaunchKernelGGL(head_rms_rope_kernel, dim3(nh), dim3(128), 0, D.stream,
                       qdst, width, eps, n_rot, pos, rope.freq_scale, rope.theta_scale,
                       rope.ext_factor, rope.lo, rope.hi, 1.0f, no_qrms_ ? 0 : 1);
    AFF_HIP_LAUNCH_CHECK();
    bool need_sync = false;
    if (!to_aq && q_out) {
      AFF_HIP_CHECK(hipMemcpyAsync(q_out + B.sh[d].row0, qdst, nq * sizeof(float),
                                   hipMemcpyDeviceToHost, D.stream));
      need_sync = true;
    }
    // qr_norm comes back only when the lightning indexer will read it, which needs index_topk
    // (512) below n_comp = pos/4 — so not until ~2048 positions. Rank 0 only: wq_a is replicated,
    // so the two are identical.
    if (qrnorm_out && d == 0) {
      AFF_HIP_CHECK(hipMemcpyAsync(qrnorm_out, D.d_u, qr * sizeof(float), hipMemcpyDeviceToHost,
                                   D.stream));
      need_sync = true;
    }
    // Kept on device for the indexer instead, when the caller asked for that. d_u is scratch and
    // attn_kv is the very next chain to write it, so the copy has to happen here or not at all.
    if (idx_want_qrn_) {
      if (D.d_qrn_cap < qr) {
        if (D.d_qrn) (void)hipFree(D.d_qrn);
        if (hipMalloc(&D.d_qrn, (size_t)qr * sizeof(float)) != hipSuccess) return false;
        D.d_qrn_cap = (uint32_t)qr;
      }
      AFF_HIP_CHECK(hipMemcpyAsync(D.d_qrn, D.d_u, qr * sizeof(float), hipMemcpyDeviceToDevice,
                                   D.stream));
    }
    if (need_sync) AFF_DRAIN(D);
  }
  pre_q_ = false;
  ++st_.calls;
  return true;
}

// Replicated end to end: wkv is small, and the KV cache it feeds lives on both cards because every
// card attends over all of it (MQA — one KV head). Splitting its outputs would buy less reading than
// the exchange costs, twice per layer.
bool DenseGpu::attn_kv(int32_t kv, int32_t kvn, const float* x, uint64_t hidden, uint32_t width,
                       uint32_t n_rot, uint32_t pos, RopeDerived rope, float eps, float* out) {
  AFF_TRACE(4);
  if (kv < 0 || kvn < 0) return false;
  if ((size_t)kv >= ent_.size() || (size_t)kvn >= n_vec_) return false;
  const Entry& K = ent_[kv];
  if (K.split != Split::Rep) return false;
  // Every condition kv_commit is about to test, tested here, plus the caller's own signal that it
  // is going to call it at all.
  const bool defer_kvn = !out && attn_ok_ && a_ring_ && width == a_width_ &&
                         n_rot == a_rot_;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    const float* xin = x ? D.d_x : D.d_norm;
    if (x) AFF_STAGE_UP(D, kStgKv, D.d_x, x, hidden, D.stream);
    // Same handoff as attn_q: wkv's rows sit at d_y + qr when attn_pre ran.
    const float* kv_out = D.d_g;
    if (pre_kv_ && !x && pre_width_ == width) kv_out = D.d_y + pre_qr_;
    else
      launch_mv({K.sh[d].data, K.sh[d].scales, K.quant, K.sh[d].ps}, xin, width, (uint32_t)hidden, D.d_g,
                D.stream);
    // No dispatch at all when it can be deferred: there is one KV head, so this step is 512 floats,
    // and kv_commit is the next thing to touch the latent and already reads every element, so it
    // does the norm and the rotation on the way in. `defer` is only true when THIS call has checked
    // the shape kv_commit will demand, so the latent cannot end up normalised by nobody.
    if (defer_kvn) {
      kvn_src_[d] = kv_out;
      kvn_w_[d] = D.vec[kvn];
    } else {
      hipLaunchKernelGGL(rms_norm_rope_kernel, dim3(1), dim3(256), 0, D.stream,
                         kv_out, D.vec[kvn], D.d_u, width, eps, n_rot, pos, rope.freq_scale,
                         rope.theta_scale, rope.ext_factor, rope.lo, rope.hi, 1.0f);
      AFF_HIP_LAUNCH_CHECK();
    }
    // No sync when the latent stays on device: kv_commit and attend run on this same stream and are
    // already ordered behind it. Syncing here was 43 stalls a token for nothing.
    if (out && d == 0) {
      AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_u, width * sizeof(float), hipMemcpyDeviceToHost,
                                   D.stream));
      AFF_DRAIN(D);
      std::memcpy(out, D.h_y, width * sizeof(float));
    }
  }
  pre_kv_ = false;
  kvn_pending_ = defer_kvn;
  kvn_eps_ = eps;
  kvn_pos_ = pos;
  kvn_rope_ = rope;
  ++st_.calls;
  return true;
}

bool DenseGpu::kv_commit(uint32_t layer, uint32_t pos, uint32_t width, uint32_t n_rot) {
  AFF_TRACE(11);
  // A refusal here has to clear the deferral too. attn_kv already tested everything below except
  // the layer bound, but a pending flag surviving a refusal would hand the NEXT kv_commit a
  // kvn_src_ from the wrong layer — a stale pointer that still dereferences.
  if (!attn_ok_ || layer >= impl_->dev[0].a_raw_s[slot_].size() || !a_ring_) { kvn_pending_ = false; return false; }
  // The cache was sized from a_rot_ at init; committing against a different tail would write rows
  // the attend kernel then reads with the wrong stride.
  if (width != a_width_ || n_rot != a_rot_) { kvn_pending_ = false; return false; }

  // Main stream, always: this is a dispatch plus one block's dependent chain, and a side stream
  // overlaps execution rather than dispatch, so the event round trip would cost what the overlap
  // saved.
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    if (!ensure_single_arena(*impl_, d)) { kvn_pending_ = false; return false; }
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    hipStream_t kst = D.stream;
    // The same fused kernel the batched path uses, at n = 1 — d_u is one token's contiguous [width]
    // latent, which IS the dim-major [width][nb] layout at nb = 1, b0 = 0.
    //
    // When attn_kv deferred, the latent arriving here is the RAW wkv output and the norm and the
    // rotation happen in this kernel's prologue. Norm is a template parameter on the one kernel,
    // not a second kernel that has to be kept in step.
    bool done = false;
    if (kvn_pending_ && kvn_src_[d])
      done = kv_norm_commit_hip(a_dt_, kvn_src_[d], kvn_w_[d], kvn_eps_, D.a_raw_s[slot_][layer], pos,
                                a_ring_, width, n_rot, kvn_rope_.freq_scale, kvn_rope_.theta_scale,
                                kvn_rope_.ext_factor, kvn_rope_.lo, kvn_rope_.hi, kst);
    if (!done) {
      // The prologue declined, so its half has to happen here before the commit reads the latent.
      if (kvn_pending_ && kvn_src_[d]) {
        hipLaunchKernelGGL(rms_norm_rope_kernel, dim3(1), dim3(256), 0, D.stream, kvn_src_[d],
                           kvn_w_[d], D.d_u, width, kvn_eps_, n_rot, kvn_pos_,
                           kvn_rope_.freq_scale, kvn_rope_.theta_scale, kvn_rope_.ext_factor,
                           kvn_rope_.lo, kvn_rope_.hi, 1.0f);
        AFF_HIP_LAUNCH_CHECK();
      }
      kv_commit_batch_hip(a_dt_, D.d_u, 1, 0, 1, D.a_raw_s[slot_][layer], pos, a_ring_, width, n_rot,
                          D.stream);
    }
  }
  kvn_pending_ = false;                               // consumed exactly once, like pre_kv_
  return true;                                        // no sync: attend() will order behind this
}

// The canonical Megatron FFN: gate and up are Row so each card owns half the intermediate, SwiGLU
// is elementwise and therefore local, and `down` is Col so each card's partial covers the whole
// hidden dimension. The partials are left in the two blocks and the sublayer's one all-reduce at
// the end completes them — which is also what folds in the routed experts, since those deposit
// their partials into the very same blocks.
bool DenseGpu::shexp(int32_t hg, int32_t hu, int32_t hd, const float* x, uint64_t hidden,
                     uint64_t inter, float limit, float* out, bool defer) {
  AFF_TRACE(2);
  if (hg < 0 || hu < 0 || hd < 0) return false;
  if ((size_t)hg >= ent_.size() || (size_t)hu >= ent_.size() || (size_t)hd >= ent_.size())
    return false;
  const Entry& G = ent_[hg]; const Entry& U = ent_[hu]; const Entry& W = ent_[hd];
  if (G.split != Split::Row || U.split != Split::Row || W.split != Split::Col) return false;
  const size_t R = impl_->dev.size();
  for (size_t d = 0; d < R; ++d) {
    // gate's row band and down's column band are the same slice of the intermediate. They are cut
    // by independent arithmetic in reg(), so check rather than assume: a mismatch would multiply
    // one card's activations by the other card's weights and still produce finite text.
    if (G.sh[d].nrows != U.sh[d].nrows || G.sh[d].nrows != W.sh[d].ncols) return false;
    if (G.sh[d].row0 != W.sh[d].col0) return false;
    if (G.sh[d].nrows > impl_->dev[d].cap_mid) return false;
  }

  // When the result stays on device (out == nullptr) the launches are HELD rather than issued, and
  // shexp_collect() releases them onto the side stream after the routed dispatch has gone out. That
  // is where the overlap has to land: releasing as soon as d_norm is ready overlaps shexp with the
  // router instead, which is dispatch-bound rather than bandwidth-bound, so the two contend and the
  // routed FFN — the one thing worth hiding behind — barely moves.
  //
  // `defer` is the caller's promise that shexp_collect() will run. The model has a second,
  // non-deferred call site for when this one refuses; deferring there would leave the shared expert
  // out of the block entirely.
  const bool hold = !out && defer;

  float* in[kMaxRanks]; float* outp[kMaxRanks];
  for (size_t d = 0; d < R; ++d) {
    if (!ensure_single_arena(*impl_, d)) return false;
    Impl::Dev& D = impl_->dev[d];
    const uint32_t li = (uint32_t)G.sh[d].nrows;      // this card's share of the intermediate
    AFF_HIP_CHECK(aff_set_device(D.id));
    const float* xin = x ? D.d_x : D.d_norm;
    if (x) AFF_STAGE_UP(D, kStgShexp, D.d_x, x, hidden, D.stream);
    if (hold) {
      // Remembered, not launched. shexp_collect() flushes it — a shared expert that silently did
      // not run is the one failure this whole sublayer cannot detect.
      D.sx_g = &G.sh[d]; D.sx_u = &U.sh[d]; D.sx_w = &W.sh[d];
      D.sx_qg = G.quant; D.sx_qu = U.quant; D.sx_qw = W.quant;
      D.sx_x = xin; D.sx_li = li; D.sx_hidden = (uint32_t)hidden; D.sx_limit = limit;
      D.shexp_side = true; D.sx_ev = false;
      in[d] = D.d_p; outp[d] = D.d_p;
      continue;
    }

    // Gate and up are independent and read the same activation AND the same row index, so one wave
    // takes both dots and applies the SwiGLU on the spot: one launch, not two plus a round trip
    // through VRAM. The bytes were never the problem — at these sizes a matvec is a few microseconds
    // of bandwidth under a fixed per-launch cost several times that, and each launch's ramp and
    // drain serialises behind the last.
    no_ps(G.sh[d].ps || U.sh[d].ps, "the fused single-token gate/up matvec");
    mv_gate_up_swiglu_hip(G.sh[d].data, G.sh[d].scales, G.quant,
                          U.sh[d].data, U.sh[d].scales, U.quant,
                          xin, D.d_a, li, (uint32_t)hidden, limit, D.stream);
    launch_mv({W.sh[d].data, W.sh[d].scales, W.quant, W.sh[d].ps}, D.d_a, (uint32_t)hidden, li,
              D.d_p, D.stream);
    in[d] = D.d_p; outp[d] = D.d_p;
    D.shexp_side = false;
    D.sx_ev = false;
    if (!out) {
      // ACCUMULATE the partial into this card's block for the sublayer's reduce to finish — the
      // routed experts write there too, so a plain overwrite would drop them.
      const uint32_t thr = 256, blk = (uint32_t)((hidden + thr - 1) / thr);
      // ZB=false: `D.d_p` is the shared expert's own output, not the sublayer accumulator.
      hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_add_kernel<false>), dim3(blk), dim3(thr), 0, D.stream,
                         D.d_block, D.d_p, (uint32_t)hidden);
      AFF_HIP_LAUNCH_CHECK();
    }
  }
  ++st_.calls;
  if (!out) return true;

  // The host wants the whole vector, so the partials are summed here rather than at the end of the
  // sublayer — but the chain is left in flight and the caller gets a collect(). Synchronising here
  // would spend the one window in the sublayer where the cards and the host have independent work.
  reduce(in, outp, hidden);
  Impl::Dev& D = impl_->dev[0];
  AFF_HIP_CHECK(aff_set_device(D.id));
  AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_p, hidden * sizeof(float), hipMemcpyDeviceToHost,
                               D.stream));
  if (defer) return true;                    // caller collects
  AFF_DRAIN(D);
  std::memcpy(out, D.h_y, hidden * sizeof(float));
  return true;
}

// Issue what shexp() held back. See shexp() for why the launches do not simply go out where they
// were computed.
void DenseGpu::shexp_release(size_t d) {
  Impl::Dev& D = impl_->dev[d];
  if (!D.sx_g) return;
  if (!ensure_shexp_stream(d)) return;
  AFF_HIP_CHECK(aff_set_device(D.id));
  // Recorded HERE, so the side stream starts behind everything the main stream has been given since
  // shexp() ran — the router's two kernels and the routed dispatch.
  AFF_HIP_CHECK(hipEventRecord(D.ev_sx, D.stream));
  AFF_HIP_CHECK(hipStreamWaitEvent(D.sstream, D.ev_sx, 0));
  mv_gate_up_swiglu_hip(D.sx_g->data, D.sx_g->scales, D.sx_qg,
                        D.sx_u->data, D.sx_u->scales, D.sx_qu,
                        D.sx_x, D.d_a, D.sx_li, D.sx_hidden, D.sx_limit, D.sstream);
  launch_mv({D.sx_w->data, D.sx_w->scales, D.sx_qw, D.sx_w->ps}, D.d_a, D.sx_hidden, D.sx_li, D.d_p,
            D.sstream);
  AFF_HIP_CHECK(hipEventRecord(D.ev_sd, D.sstream));
  D.sx_g = nullptr; D.sx_u = nullptr; D.sx_w = nullptr;
  D.sx_ev = true;
}

// Finish a deferred shexp: wait for the chain and copy the result out of the pinned landing buffer.
bool DenseGpu::shexp_collect(float* out, uint64_t hidden) {
  AFF_TRACE(2);
  if (!impl_ || impl_->dev.empty()) return false;
  // The deferred fold. The caller arrives having already issued the routed dispatch, so the two
  // chains have been in flight together; this is where the block stops being two partials. Still
  // asynchronous — the wait is a stream dependency, not a drain.
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!D.shexp_side) continue;
    D.shexp_side = false;
    shexp_release(d);                              // no-op unless shexp() held the launches back
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (D.sx_ev) AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, D.ev_sd, 0));
    D.sx_ev = false;
    const uint32_t thr = 256, blk = (uint32_t)((hidden + thr - 1) / thr);
    // ZB=false: `D.d_p` is the shared expert's own output, not the sublayer accumulator.
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_add_kernel<false>), dim3(blk), dim3(thr), 0, D.stream,
                       D.d_block, D.d_p, (uint32_t)hidden);
    AFF_HIP_LAUNCH_CHECK();
  }
  // Nothing to collect when the result stayed on device: it was accumulated into the blocks, and
  // block_reduce / hc_post run on these same streams already ordered behind it.
  if (!out) return true;
  Impl::Dev& D = impl_->dev[0];
  AFF_HIP_CHECK(aff_set_device(D.id));
  AFF_DRAIN(D);
  std::memcpy(out, D.h_y, hidden * sizeof(float));
  return true;
}


// Replicated: the 4-lane state is 64 KiB, so a split would be pure communication. Both cards run
// the identical control kernel over identical data and arrive at identical `norm` and `cur`, which
// is what lets every downstream chain read `D.d_norm` on its own card with no exchange first.
bool DenseGpu::hc_init(uint32_t n_embd, uint32_t n_hc, std::string* err) {
  if (!impl_ || impl_->dev.empty()) { if (err) *err = "no device"; return false; }
  const uint64_t hc_dim = (uint64_t)n_embd * n_hc;
  const uint32_t n_out = 2 * n_hc + n_hc * n_hc;
  // Sized for the largest triangle hc_pre will accept (n_hc <= 8 -> 36), so the buffer does not
  // depend on which n_hc the wide path ends up taking.
  const uint32_t nblk = (n_embd + kHcThreads - 1) / kHcThreads;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    const RuntimeAllocItem items[] = {
      {reinterpret_cast<void**>(&D.d_hc), (size_t)hc_dim * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_hc_next), (size_t)hc_dim * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_mix), (size_t)n_out * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_pre), (size_t)n_hc * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_pre_prev), (size_t)n_hc * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_post), (size_t)n_hc * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_comb), (size_t)n_hc * n_hc * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_cur), (size_t)n_embd * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_norm), (size_t)n_embd * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_block), (size_t)n_embd * sizeof(float), false},
      {reinterpret_cast<void**>(&D.d_gpart), (size_t)nblk * 36 * sizeof(float), false},
      // SPLIT x KM at the largest n_hc this kernel serves. Generous and allocated once.
      {reinterpret_cast<void**>(&D.d_mpart), (size_t)kHcSplit * 72 * sizeof(float), false},
    };
    if (!runtime_slab_alloc(D, items, 12, "hc runtime slab", err)) return false;
  }
  hc_ok_ = true;
  return true;
}

// The mix a V4.1 sublayer collapses with, for the FIRST sublayer of a sequence: the reference's
// `make_identity_pre_mix`, one-hot on lane 0. Lanes are laid out [h][tok], so lane 0's row is the
// leading `n` floats and the rest are zero.
void DenseGpu::seed_pre_identity(float* pre, uint32_t n_hc, uint32_t n, void* stream) {
  if (!pre || !n_hc || !n) return;
  if (aff_fast_memset_p2p_enabled()) {
    const uint32_t total = n_hc * n;
    const uint32_t thr = (total <= 32u) ? 32u : ((total <= 64u) ? 64u : 256u);
    const uint32_t blk = std::min<uint32_t>(256u, (total + thr - 1u) / thr);
    hipLaunchKernelGGL(seed_pre_identity_kernel, dim3(blk), dim3(thr), 0, (hipStream_t)stream, pre,
                       n_hc, n);
    AFF_HIP_LAUNCH_CHECK();
    return;
  }
  const float one = 1.0f;
  uint32_t bits;
  std::memcpy(&bits, &one, 4);
  AFF_HIP_CHECK(hipMemsetAsync(pre, 0, (size_t)n_hc * n * sizeof(float), (hipStream_t)stream));
  AFF_HIP_CHECK(hipMemsetD32Async((hipDeviceptr_t)pre, bits, n, (hipStream_t)stream));
}

void DenseGpu::hc_seed(const float* embed, uint32_t n_embd, uint32_t n_hc) {
  // A new token: a_allow/a_adm/a_admn hold the PREVIOUS token's admissions. indexer_one re-arms
  // this per layer when the indexer engages; without it a stale layer match reads old admissions.
  a_idx_layer_[slot_] = -1;
  // ...and the same for the candidate blocks, which are per token for exactly the same reason.
  a_cand_src_[slot_] = -1;
  a_cand_bypassed_[slot_] = false;
  if (!hc_ok_) return;
  aff_invalidate_tls_device();
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    for (uint32_t h = 0; h < n_hc; ++h)
      AFF_HIP_CHECK(hipMemcpyAsync(D.d_hc + (size_t)h * n_embd, embed, n_embd * sizeof(float),
                                   hipMemcpyHostToDevice, D.stream));
    if (shift_pre_) seed_pre_identity(D.d_pre_prev, n_hc, 1, D.stream);
  }
}

bool DenseGpu::embed_host_init(uint64_t vocab, uint64_t n_embd, const void* host_src, std::string* err) {
  if (!impl_ || !host_src || !vocab || !n_embd) {
    if (err) *err = "embed_host_init: invalid arguments";
    return false;
  }
  const size_t nbytes = (size_t)vocab * n_embd * sizeof(uint16_t);
  impl_->embed_bytes = nbytes;
  impl_->embed_n_embd = (uint32_t)n_embd;

  hipError_t aerr = hipHostMalloc((void**)&impl_->h_embed_pinned, nbytes,
                                  hipHostMallocMapped | hipHostMallocPortable);
  if (aerr != hipSuccess || !impl_->h_embed_pinned) {
    if (err) *err = "hipHostMalloc mapped failed for embed_tokens (" + std::to_string(nbytes / 1048576) + " MiB)";
    return false;
  }
  std::memcpy(impl_->h_embed_pinned, host_src, nbytes);

  void* d_ptr = nullptr;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    AFF_HIP_CHECK(aff_set_device_force(impl_->dev[d].id));
    void* dev_p = nullptr;
    hipError_t gerr = hipHostGetDevicePointer(&dev_p, impl_->h_embed_pinned, 0);
    if (gerr != hipSuccess || !dev_p) {
      if (err) *err = "hipHostGetDevicePointer failed on device " + std::to_string(impl_->dev[d].id);
      (void)hipHostFree(impl_->h_embed_pinned);
      impl_->h_embed_pinned = nullptr;
      return false;
    }
    if (d == 0) d_ptr = dev_p;
  }
  impl_->d_embed_uva = (uint16_t*)d_ptr;
  aff::ui::err("dense-gpu: host-pinned embed_tokens (%.1f MiB, UVA dev ptr %p) active on %zu ranks\n",
               nbytes / 1048576.0, impl_->d_embed_uva, impl_->dev.size());
  return true;
}

const uint16_t* DenseGpu::embed_dev_ptr() const {
  return impl_ ? impl_->d_embed_uva : nullptr;
}

void DenseGpu::hc_read(float* dst, uint32_t n_embd, uint32_t n_hc) {
  if (!hc_ok_) return;
  Impl::Dev& D = impl_->dev[0];                       // the two are identical
  AFF_HIP_CHECK(aff_set_device(D.id));
  AFF_HIP_CHECK(hipMemcpyAsync(dst, D.d_hc, (uint64_t)n_embd * n_hc * sizeof(float),
                               hipMemcpyDeviceToHost, D.stream));
  AFF_DRAIN(D);
}

bool DenseGpu::hc_pre(int32_t fn, int32_t scale_v, int32_t base_v, int32_t norm_w,
                      uint32_t n_embd, uint32_t n_hc, uint32_t iters, float hc_eps, float rms_eps,
                      float* norm_host, bool defer) {
  AFF_TRACE(7);
  if (!hc_ok_) return false;
  const uint64_t hc_dim = (uint64_t)n_embd * n_hc;

  // ONE path, two launches: hc_mixgram_kernel does the 24-row matvec AND the Gram together, split
  // kHcSplit ways over the flat n_hc*n_embd state, and hc_apply_mg2_kernel reduces those partials,
  // runs the Sinkhorn on a block of its own and maps the result.
  //
  // Every precondition is a property of the container, so this is decided once a call and never
  // varies per device. bf16 ONLY — the uint4 path decodes the weight itself and would read an fp8
  // plane as bf16 pairs, which is finite, wrong and fluent.
  //
  // A refusal is the caller's cue to ABORT (model.cpp does), not to fall back: every slower variant
  // is gone, so reaching this with a container these conditions reject means the placement is wrong
  // and a silent slow path would hide it.
  if (fn < 0 || (size_t)fn >= ent_.size() || scale_v < 0 || base_v < 0) return false;
  if (ent_[fn].split != Split::Rep || ent_[fn].quant != AFF_BF16) return false;
  if (!hc_gates_wave_ok(n_hc) || n_hc > 4) return false;
  // 8 bf16 a lane over 256 lanes is 2048 columns a block, and the loop is not tail-guarded.
  if (hc_dim % ((uint64_t)kHcSplit * kHcThreads * 8u) != 0) return false;
  for (size_t d = 0; d < impl_->dev.size(); ++d)
    if (!ent_[fn].sh[d].data || !impl_->dev[d].d_mpart) return false;

  const Entry& F = ent_[fn];
  const uint32_t nblk = (n_embd + kHcThreads - 1) / kHcThreads;
  const uint32_t KM = 2 * n_hc + n_hc * n_hc;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    const float* nw = (norm_w >= 0 && (size_t)norm_w < n_vec_) ? D.vec[norm_w] : nullptr;
    // The apply's grid is nblk + 1: the extra block runs the Sinkhorn and maps nothing.
#define AFF_HC_LAUNCH(NH)                                                                        \
  do {                                                                                           \
    constexpr uint32_t KMR = 2 * (NH) + (NH) * (NH);                                             \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mixgram_kernel<NH, kHcSplit>),                         \
                       dim3(KM * kHcSplit), dim3(kHcThreads), 0, D.stream, D.d_hc,               \
                       (const uint16_t*)F.sh[d].data, D.d_mpart, D.d_gpart, n_embd);             \
    AFF_HIP_LAUNCH_CHECK();                                                                      \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_apply_mg2_kernel<NH, KMR, kHcSplit>),                   \
                       dim3(nblk + 1), dim3(kHcThreads), 0, D.stream, D.d_hc, D.d_gpart,         \
                       D.d_mpart, D.vec[scale_v], D.vec[base_v], nw, D.d_pre, D.d_post,          \
                       D.d_comb, D.d_cur, D.d_norm, shift_pre_ ? D.d_pre_prev : nullptr,         \
                       n_embd, iters, hc_eps, rms_eps);                                          \
    AFF_HIP_LAUNCH_CHECK();                                                                      \
  } while (0)
    if (n_hc == 1)      AFF_HC_LAUNCH(1);
    else if (n_hc == 2) AFF_HC_LAUNCH(2);
    else                AFF_HC_LAUNCH(4);
#undef AFF_HC_LAUNCH
    // What this sublayer computed is what the NEXT one collapses with (V4.1). Done after the
    // launch, not before, so the identity seeded at the start of a token survives to the first.
    if (shift_pre_) {
      if (aff_fast_memset_p2p_enabled()) {
        std::swap(D.d_pre, D.d_pre_prev);
      } else {
        AFF_HIP_CHECK(hipMemcpyAsync(D.d_pre_prev, D.d_pre, n_hc * sizeof(float),
                                     hipMemcpyDeviceToDevice, D.stream));
      }
    }
  }
  {
    // The pinned landing buffer exists whether or not this call wants the copy, because
    // norm_collect can issue one on demand — see there.
    Impl::Dev& D = impl_->dev[0];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (norm_cap_ < n_embd) {
      if (D.h_norm) AFF_HIP_CHECK(hipHostFree(D.h_norm));
      AFF_HIP_CHECK(hipHostMalloc(&D.h_norm, (size_t)n_embd * sizeof(float),
                                  hipHostMallocDefault));
      norm_cap_ = n_embd;
    }
    if (norm_host) {
      // Rank 0's copy — the two are bit-identical, both cards having run the same kernel on the
      // same input.
      AFF_HIP_CHECK(hipMemcpyAsync(D.h_norm, D.d_norm, n_embd * sizeof(float),
                                   hipMemcpyDeviceToHost, D.stream));
      norm_pending_ = n_embd;
      // Which drain the copy waits behind. Anything that fully synchronises this stream afterwards
      // lands it as a side effect, and on the common path the device router does exactly that.
      norm_epoch_ = D.drained;
      if (!defer) (void)norm_collect(norm_host, n_embd);
    }
  }
  return true;
}

bool DenseGpu::norm_collect(float* norm_host, uint32_t n_embd) {
  AFF_TRACE(13);
  if (!norm_host) return false;
  Impl::Dev& D = impl_->dev[0];
  if (!norm_pending_) {
    // hc_pre was told nobody wanted `norm` this sublayer, and somebody does. Issue the copy now and
    // pay the drain — this is what lets the caller's predicate be WRONG WITHOUT BEING UNSAFE. The
    // copy is a blit and a launch boundary, dozens of times a token, and on the all-resident
    // device-routed path the host never reads it; skipping it on a guess without this fallback would
    // hand out a stale activation, which reads as fluent text. A mis-guess costs a stall instead.
    if (!hc_ok_ || !D.d_norm || !D.h_norm || norm_cap_ < n_embd) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_norm, D.d_norm, n_embd * sizeof(float),
                                 hipMemcpyDeviceToHost, D.stream));
    AFF_DRAIN(D);
    std::memcpy(norm_host, D.h_norm, (size_t)n_embd * sizeof(float));
    return true;
  }
  // Only synchronise if NOTHING has drained the stream since the copy was enqueued: a drain waits
  // for everything queued before it, so a later one has already landed this copy. On a non-hash
  // layer the device router drains between the two and this skips; on the hash-routed layers there
  // is no device router and the wait is real, and large.
  if (D.drained == norm_epoch_) {
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_DRAIN(D);
  }
  std::memcpy(norm_host, D.h_norm,
              (n_embd < norm_pending_ ? n_embd : norm_pending_) * sizeof(float));
  norm_pending_ = 0;
  return true;
}

// The routed experts that ran on the CPU, added to rank 0's block ONLY: a host contribution is
// already whole rather than a partial, so adding it to both would have the sublayer's all-reduce
// count it twice.
bool DenseGpu::block_add_host(const float* src, uint32_t n_embd) {
  if (!hc_ok_) return false;
  if (!ensure_single_arena(*impl_, 0)) return false;
  Impl::Dev& D = impl_->dev[0];
  AFF_HIP_CHECK(aff_set_device(D.id));
  AFF_STAGE_UP(D, kStgShexp, D.d_x, src, n_embd, D.stream);
  const uint32_t thr = 256, blk = (n_embd + thr - 1) / thr;
  // ZB=false: `D.d_x` is the staging buffer this partial arrived in, not the sublayer accumulator.
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_add_kernel<false>), dim3(blk), dim3(thr), 0, D.stream,
                     D.d_block, D.d_x, n_embd);
  AFF_HIP_LAUNCH_CHECK();
  return true;
}

// The sublayer's one exchange. Every Col matrix — wo_b, shexp_down, every resident expert's down —
// has left a PARTIAL in its own card's block; this is where the two become the one value both cards
// need before hc_post folds it into the replicated hidden state.
bool DenseGpu::block_reduce(uint32_t n_embd) {
  if (!hc_ok_) return false;
  // Defer rather than issue: hc_post runs next at every call site, visits exactly the elements this
  // would have written, and partitions them the same way. Nothing may run in between — and nothing
  // does — so the only state carried is "the next hc_post owes an exchange". If hc_post finds it
  // set for a different length it falls back rather than guessing.
  //
  // The fold is a TWO-RANK path — the kernel that carries it knows one peer — so tp_fold_prepare
  // declines at any other rank count and this falls through to the standalone collective, which
  // costs the launch the fold exists to save and is otherwise identical.
  if (impl_ && impl_->tp.ready && impl_->dev.size() == 2) {
    std::string err;
    const bool fold_ok = tp_fold_prepare(&impl_->tp, n_embd, &err);
    aff_invalidate_tls_device();
    if (fold_ok) {
      ar_pending_ = n_embd;
      return true;
    }
    static bool warned = false;
    if (!warned) {
      aff::ui::err("dense-gpu: the fold buffers would not allocate (%s) — using the "
                   "separate exchange\n", err.c_str());
      warned = true;
    }
  }
  float* p[kMaxRanks];
  for (size_t d = 0; d < impl_->dev.size(); ++d) p[d] = impl_->dev[d].d_block;
  reduce(p, p, n_embd);
  return true;
}

int DenseGpu::device(size_t r) const {
  return (impl_ && r < impl_->dev.size()) ? impl_->dev[r].id : -1;
}
void* DenseGpu::stream(size_t r) const {
  return (impl_ && r < impl_->dev.size()) ? (void*)impl_->dev[r].stream : nullptr;
}
float* DenseGpu::batch_norm_dev(size_t r) const {
  return (impl_ && r < impl_->dev.size()) ? impl_->dev[r].b_norm : nullptr;
}
float* DenseGpu::batch_block_dev(size_t r) const {
  return (impl_ && r < impl_->dev.size()) ? impl_->dev[r].b_block : nullptr;
}
void* DenseGpu::batch_shexp_event(size_t r) const {
  if (!impl_ || r >= impl_->dev.size()) return nullptr;
  return impl_->dev[r].b_shexp_ev ? (void*)impl_->dev[r].ev_sd : nullptr;
}
void DenseGpu::clear_batch_shexp_event(size_t r) {
  if (impl_ && r < impl_->dev.size()) impl_->dev[r].b_shexp_ev = false;
}
void DenseGpu::batch_shexp_join(size_t r) {
  if (!impl_ || r >= impl_->dev.size()) return;
  Impl::Dev& D = impl_->dev[r];
  if (!D.b_shexp_ev) return;
  AFF_HIP_CHECK(aff_set_device(D.id));
  AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, D.ev_sd, 0));
  D.b_shexp_ev = false;
}

bool DenseGpu::hc_post(bool has_control, uint32_t n_embd, uint32_t n_hc) {
  AFF_TRACE(8);
  if (!hc_ok_) return false;
  const uint32_t thr = 256, blk = (n_embd + thr - 1) / thr;
  // An exchange block_reduce deferred to this call, and whether its shape can carry it: the
  // deferred length must be the one about to be mapped, the grid must fit the per-block flag array
  // (block b uses flag b), and the control path needs a compile-time n_hc. Anything else issues the
  // exchange here and falls through to the pair below — a silently dropped deferral would leave the
  // block half-summed, which is a plausible-looking output rather than a crash.
  const bool ar_fits = ar_pending_ == n_embd && blk <= (uint32_t)kTpMaxBlocks &&
                       (!has_control || n_hc == 1 || n_hc == 2 || n_hc == 4 || n_hc == 8);
  const bool ar = ar_pending_ != 0 && ar_fits;
  if (ar_pending_ && !ar_fits) {
    float* p[kMaxRanks];
    for (size_t r = 0; r < impl_->dev.size(); ++r) p[r] = impl_->dev[r].d_block;
    reduce(p, p, ar_pending_);
  }
  ar_pending_ = 0;                                    // cleared on EVERY path out of here
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    keepalive_notify_active(D.id);
    // The peer's index. `ar` is only ever set at TWO ranks — block_reduce checks the count before
    // arming it and tp_fold_prepare refuses otherwise — so `1 - d` is in range exactly when it is
    // read. The fold's buffers are per rank as tp_all_reduce's are, and the kernel writes the PEER's
    // scratch and reads its OWN.
    const size_t pr = ar ? 1 - d : 0;
    float* const f_peer = ar ? impl_->tp.fscratch[pr] : nullptr;
    const float* const f_mine = ar ? impl_->tp.fscratch[d] : nullptr;
    unsigned* const fl_peer = ar ? impl_->tp.fflags[pr] : nullptr;
    unsigned* const fl_mine = ar ? impl_->tp.fflags[d] : nullptr;
    unsigned* const f_seq = ar ? impl_->tp.fseq[d] : nullptr;
    const uint32_t f_stride = ar ? (uint32_t)impl_->tp.fold_floats : 0;
    const bool vec4 = ar && ((n_embd & 3u) == 0u) && ((f_stride & 3u) == 0u) &&
                      (((reinterpret_cast<uintptr_t>(D.d_block) |
                         reinterpret_cast<uintptr_t>(f_peer) |
                         reinterpret_cast<uintptr_t>(f_mine) |
                         reinterpret_cast<uintptr_t>(D.d_hc)) & 15u) == 0u) &&
                      (!has_control || (reinterpret_cast<uintptr_t>(D.d_hc_next) & 15u) == 0u);
    if (has_control && ar && vec4) {
      const uint32_t n4 = n_embd >> 2;
      const uint32_t blk4 = std::max<uint32_t>(
          1u, std::min<uint32_t>(kTpMaxBlocks, (n4 + kTpWordsPerBlock - 1u) / kTpWordsPerBlock));
      const uint32_t per_blk4 = (n4 + blk4 - 1u) / blk4;
      const uint32_t thr4 = std::min<uint32_t>(1024u, ((per_blk4 + 31u) & ~31u));
      switch (n_hc) {
        case 1: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_vec_kernel<1>), dim3(blk4), dim3(thr4),
                  0, D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride, per_blk4); break;
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_vec_kernel<2>), dim3(blk4), dim3(thr4),
                  0, D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride, per_blk4); break;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_vec_kernel<8>), dim3(blk4), dim3(thr4),
                  0, D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride, per_blk4); break;
        default: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_vec_kernel<4>), dim3(blk4), dim3(thr4),
                  0, D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride, per_blk4); break;
      }
      AFF_HIP_LAUNCH_CHECK();
      std::swap(D.d_hc, D.d_hc_next);
    } else if (has_control && ar) {
      // Bit-identical to the reduce-then-expand pair below.
      switch (n_hc) {
        case 1: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_kernel<1>), dim3(blk), dim3(thr), 0,
                  D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride); break;
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_kernel<2>), dim3(blk), dim3(thr), 0,
                  D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride); break;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_kernel<8>), dim3(blk), dim3(thr), 0,
                  D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride); break;
        default: hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_ar_kernel<4>), dim3(blk), dim3(thr),
                  0, D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd, f_peer,
                  f_mine, fl_peer, fl_mine, f_seq, f_stride); break;
      }
      AFF_HIP_LAUNCH_CHECK();
      std::swap(D.d_hc, D.d_hc_next);
    } else if (ar && vec4) {
      const uint32_t n4 = n_embd >> 2;
      const uint32_t blk4 = std::max<uint32_t>(
          1u, std::min<uint32_t>(kTpMaxBlocks, (n4 + kTpWordsPerBlock - 1u) / kTpWordsPerBlock));
      const uint32_t per_blk4 = (n4 + blk4 - 1u) / blk4;
      const uint32_t thr4 = std::min<uint32_t>(1024u, ((per_blk4 + 31u) & ~31u));
      hipLaunchKernelGGL(hc_add_ar_vec_kernel, dim3(blk4), dim3(thr4), 0, D.stream, D.d_hc, D.d_block,
                         n_embd, f_peer, f_mine, fl_peer, fl_mine, f_seq, f_stride, per_blk4);
      AFF_HIP_LAUNCH_CHECK();
    } else if (ar) {
      hipLaunchKernelGGL(hc_add_ar_kernel, dim3(blk), dim3(thr), 0, D.stream, D.d_hc, D.d_block,
                         n_embd, f_peer, f_mine, fl_peer, fl_mine, f_seq, f_stride);
      AFF_HIP_LAUNCH_CHECK();
    } else if (has_control) {
      // n_hc is a TEMPLATE argument here, not a runtime one: the runtime-n_hc kernel it replaced
      // re-read hc once per destination and could not unroll either loop. Bit-identical, so the
      // switch below is the whole difference.
#define AFF_HC_XP_LAUNCH(NH)                                                                     \
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_expand_reg_kernel<NH>), dim3(blk), dim3(thr), 0,         \
                     D.stream, D.d_hc_next, D.d_block, D.d_hc, D.d_post, D.d_comb, n_embd)
      if (n_hc == 1)      { AFF_HC_XP_LAUNCH(1); }
      else if (n_hc == 2) { AFF_HC_XP_LAUNCH(2); }
      else if (n_hc == 8) { AFF_HC_XP_LAUNCH(8); }
      else                { AFF_HC_XP_LAUNCH(4); }
      AFF_HIP_LAUNCH_CHECK();
#undef AFF_HC_XP_LAUNCH
      std::swap(D.d_hc, D.d_hc_next);
    } else {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_add_kernel<true>), dim3(blk), dim3(thr), 0, D.stream,
                         D.d_hc, D.d_block, n_embd);
      AFF_HIP_LAUNCH_CHECK();
    }
  }
  return true;
}

// Rows layer `l` needs to hold `pos` positions. a_comp_rows_[l] was computed by the caller as
// max_pos/ratio + 2, so the ratio is recoverable from the pair rather than passed again — and the
// +2 slack rides along, which is what the compressor's cross-chunk state needs.
uint32_t DenseGpu::comp_rows_for(uint32_t l, uint64_t pos) const {
  const uint32_t full = a_comp_rows_[l];
  if (!full || !a_max_pos_ || pos >= a_max_pos_) return full;
  const uint64_t r = (uint64_t)full * pos / a_max_pos_ + 2;
  return r >= full ? full : (uint32_t)r;
}

bool DenseGpu::kv_commit_positions(uint64_t positions, std::string* err) {
  if (!impl_ || !attn_ok_) { if (err) *err = "kv_commit_positions before attn_init"; return false; }
  // RESTORE THE CALLER'S DEVICE. This runs mid-run from two threads: the grower, where the device
  // is this thread's own business, and the prefill path, where it is the DISPATCH thread's. Leaving
  // it pointed at the last card sends the next launch to a stream that does not belong to it, which
  // surfaces as "invalid resource handle" from a batched GEMM and nothing that names this function.
  HipDeviceGuard restore;
  if (positions > a_max_pos_) {
    if (err) *err = "context " + std::to_string(positions) + " exceeds --kv-size " +
                    std::to_string(a_max_pos_);
    return false;
  }
  const uint64_t rb = kv_row_bytes(a_dt_, a_width_, a_rot_);
  for (Impl::Dev& D : impl_->dev) {
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    for (size_t l = 0; l < D.a_comp_span_s[slot_].size(); ++l) {
      if (D.a_comp_span_s[slot_][l].reserved()) {
        const size_t was = D.a_comp_span_s[slot_][l].committed();
        if (!D.a_comp_span_s[slot_][l].commit_to((uint64_t)comp_rows_for((uint32_t)l, positions) * rb,
                                                 D.stream, err))
          return false;
        st_.kv_bytes += D.a_comp_span_s[slot_][l].committed() - was;
      }
      if (l < a_comp_rows_.size()) {
        const uint64_t idx_rows =
            std::min<uint64_t>(comp_rows_for((uint32_t)l, positions), a_comp_rows_[l]);
        if (l < D.a_idx8_span_s[slot_].size() && D.a_idx8_span_s[slot_][l].reserved()) {
          const size_t was8 = D.a_idx8_span_s[slot_][l].committed();
          if (!D.a_idx8_span_s[slot_][l].commit_to(idx_rows * kIdxDim, D.stream, err))
            return false;
          st_.kv_bytes += D.a_idx8_span_s[slot_][l].committed() - was8;
        }
        if (l < D.a_idxs_span_s[slot_].size() && D.a_idxs_span_s[slot_][l].reserved()) {
          const size_t wass = D.a_idxs_span_s[slot_][l].committed();
          if (!D.a_idxs_span_s[slot_][l].commit_to(idx_rows * sizeof(float), D.stream, err))
            return false;
          st_.kv_bytes += D.a_idxs_span_s[slot_][l].committed() - wass;
        }
      }
    }
  }
  return true;
}

void DenseGpu::kv_autogrow_start(uint64_t margin) {
  if (kv_grow_run_.load(std::memory_order_relaxed)) return;
  kv_margin_.store(margin, std::memory_order_relaxed);
  kv_backed_.store(a_backed_init_ ? a_backed_init_ : a_init_pos_, std::memory_order_release);
  kv_grow_run_.store(true, std::memory_order_release);
  kv_grow_ = std::thread([this] {
    // The target a commit last FAILED to reach. Without it a target the card cannot hold is retried
    // every ~520 ms for as long as the sequence sits in that margin: `want` is quantised and capped
    // at --kv-size, so it does not move, and each retry is 86 driver calls into a card with no free
    // VRAM, contending with the dispatch thread. Measured on V4.1 (amdnas, 2026-09-22): a 63,850-token
    // prompt against 65,536 backed of 69,632 reserved wanted 69,632 it could never get, and decode
    // fell 21.0 -> 14.7 tok/s while the sequence it was serving needed only 63,914. Retry only a
    // LARGER target; the dispatch already refuses to write past kv_backed_positions().
    // A position that moves BACKWARDS is a new sequence, which gets a fresh attempt.
    uint64_t failed = 0, last_pos = 0;
    while (kv_grow_run_.load(std::memory_order_acquire)) {
      const uint64_t pos = kv_pos_.load(std::memory_order_relaxed);
      if (pos < last_pos) failed = 0;
      last_pos = pos;
      const uint64_t m = kv_margin_.load(std::memory_order_relaxed);
      // Quantised to whole margins, so growth fires ONCE every `m` positions in one jump rather
      // than mapping a few pages on every tick as the sequence creeps forward. Each growth is 86
      // driver calls (43 layers, 2 cards) and they are only cheap because they are rare.
      const uint64_t want = std::min(((pos + m) / m + 1) * m, a_max_pos_);
      if (want > kv_backed_.load(std::memory_order_relaxed) && want > failed) {
        std::string err;
        if (kv_commit_positions(want, &err)) {
          kv_backed_.store(want, std::memory_order_release);
        } else {
          failed = want;
          // Out of VRAM to grow into. Say so once and stop trying: the dispatch checks
          // kv_backed_positions() before it writes, so this surfaces as a refusal to continue the
          // sequence rather than as a fault in an attention kernel.
          if (kv_grow_err_.empty()) {
            kv_grow_err_ = err;
            ui::err("kv cache: cannot grow past %llu positions: %s\n",
                    (unsigned long long)kv_backed_.load(std::memory_order_relaxed), err.c_str());
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  });
}

void DenseGpu::kv_autogrow_stop() {
  if (!kv_grow_run_.exchange(false, std::memory_order_acq_rel)) return;
  if (kv_grow_.joinable()) kv_grow_.join();
}

bool DenseGpu::attn_init(uint32_t n_layer, uint32_t n_head, uint32_t width, uint32_t n_rot,
                         uint32_t sliding, const uint32_t* comp_rows, KvDtype dt,
                         uint64_t max_pos, uint64_t init_pos, std::string* err) {
  if (!impl_ || impl_->dev.empty()) { if (err) *err = "no device"; return false; }
  if (!comp_rows) { if (err) *err = "no per-layer row counts"; return false; }
  const size_t R = impl_->dev.size();
  // Attention is head-parallel, so the rank count has to divide the head count. There is no partial
  // head: a rank holding three and a half of them would need the KV rows split mid-row as well.
  // 64 heads means 1, 2, 4, 8, 16, 32 or 64 ranks; --gpus is how to land on one of those with an
  // awkward number of cards installed.
  if (n_head % R) {
    std::string ok;
    for (uint32_t c = 1; c <= n_head; ++c)
      if (n_head % c == 0 && c <= (uint32_t)kMaxRanks) ok += (ok.empty() ? "" : ", ") +
                                                            std::to_string(c);
    if (err) *err = std::to_string(n_head) + " attention heads do not split " + std::to_string(R) +
                    " ways. Usable rank counts here: " + ok + " — set --gpus.";
    return false;
  }
  a_head_ = n_head; a_hpr_ = n_head / (uint32_t)R;
  // The flash kernel wants whole 16-head tiles. Past that it still runs, on the general MQA path,
  // which is correct and slower — worth saying once rather than leaving as an unexplained drop.
  if (a_hpr_ % 16u)
    aff::ui::err("attention: %u heads a card does not fill a 16-head tile, so the flash kernel is "
                 "off and the general path runs instead. Fewer ranks would keep it.\n", a_hpr_);
  a_width_ = width; a_rot_ = n_rot;
  a_sliding_ = sliding; a_dt_ = dt;
  // Per layer, sized by THAT layer's compress ratio: 21 of 43 layers are ratio 4, 20 are ratio 128
  // and need a thirty-second as much, 2 are ratio 0 and need none. Handing every layer the ratio-4
  // count was 5.55 GiB a card at a 1M cache where 2.80 is enough.
  //
  // `a_maxcomp_` is the MAXIMUM over them, because the per-token scratch that is not the cache —
  // the admission mask plane, the indexer's score plane, its key cache — is sized for the widest
  // layer any token will meet rather than for a particular one.
  a_max_pos_ = max_pos ? max_pos : 1;
  a_init_pos_ = init_pos > a_max_pos_ ? a_max_pos_ : init_pos;
  a_backed_init_ = a_init_pos_;
  a_comp_rows_.assign(comp_rows, comp_rows + n_layer);
  a_maxcomp_ = 0;
  for (uint32_t l = 0; l < n_layer; ++l) a_maxcomp_ = std::max(a_maxcomp_, comp_rows[l]);
  a_ring_ = attn_ring_slots(sliding);
  const uint64_t rb = kv_row_bytes(dt, width, n_rot);
  // sliding + kAttnBatch - 1 slots, not `sliding` — that is what lets a whole sub-batch commit
  // before any of it attends. ~7 MB a card across 43 layers at kAttnBatch 256.
  const uint64_t raw_b = (uint64_t)a_ring_ * rb;
  const uint64_t raw_slice = align256((size_t)raw_b);
  const uint64_t raw_slab_b = raw_slice * (uint64_t)n_slots_ * (uint64_t)n_layer;
  uint64_t comp_total = 0;
  for (uint32_t l = 0; l < n_layer; ++l) comp_total += (uint64_t)a_comp_rows_[l] * rb;
  // The CACHE is replicated and the HEADS are split, so a card holds the whole cache and half the
  // query/output buffers — which is what keeps the sublayer free of exchanges. MQA, so a row is
  // 2 KiB and the duplicate costs about one expert of VRAM.
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    if (!D.weight_slabs.empty()) {
      size_t sl_used = 0, sl_cap = 0;
      for (const auto& sl : D.weight_slabs) { sl_used += sl.used; sl_cap += sl.cap; }
      aff::ui::err("dense-gpu: weight slabs card %zu: %zu chunks, %.1f / %.1f MiB used\n",
                   d, D.weight_slabs.size(), sl_used / 1048576.0, sl_cap / 1048576.0);
    }
    size_t freeb = 0, totalb = 0;
    AFF_HIP_CHECK(hipMemGetInfo(&freeb, &totalb));
    size_t gran = 0u;
    if (kv_align_commit_enabled()) (void)VirtualSpan::granularity_for(D.id, &gran, nullptr);
    auto init_commit_bytes = [&](uint32_t l) -> uint64_t {
      const uint32_t need_rows = comp_rows_for(l, a_init_pos_);
      uint64_t commit_b = (uint64_t)need_rows * rb;
      if (kv_align_commit_enabled() && a_init_pos_ > 0u && a_init_pos_ < a_max_pos_ && gran > 0u &&
          rb > 0u && commit_b > gran && a_comp_rows_[l] > 2u) {
        const uint64_t aligned_b = (commit_b / gran) * gran;
        const uint32_t aligned_rows = (uint32_t)(aligned_b / rb);
        if (aligned_rows > 2u && need_rows > aligned_rows && (need_rows - aligned_rows) <= 4u) {
          commit_b = (uint64_t)aligned_rows * rb;
          const uint64_t safe_pos = ((uint64_t)(aligned_rows - 2u) * a_max_pos_) / a_comp_rows_[l];
          a_backed_init_ = std::min(a_backed_init_, safe_pos);
        }
      }
      return commit_b;
    };
    // Only what is COMMITTED counts against free VRAM. The rest of the compressed cache is address
    // space, and address space is what placement is allowed to take: this is the whole point of the
    // change, since placement measures free VRAM after this call and the difference is 962 expert
    // slots at the shipped --kv-size.
    uint64_t comp_now = 0;
    for (uint32_t l = 0; l < n_layer; ++l) comp_now += init_commit_bytes(l);
    const uint64_t need = raw_slab_b + comp_now * n_slots_ +
                          (uint64_t)a_hpr_ * width * 2 * sizeof(float);
    if (freeb < need + kKvAllocHeadroom) {
      if (err) *err = "KV cache needs " + std::to_string(need >> 20) + " MiB on card " +
                      std::to_string(d) + ", only " + std::to_string(freeb >> 20) + " free";
      return false;
    }
    D.a_sink.assign(n_layer, nullptr);            // shared model state, not per-sequence
    // The slot dimension is sized HERE, not at device creation: --slots is parsed after the
    // devices exist, so init()'s sizing ran while n_slots_ was still 1.
    for (float* p : D.b_tap_s) if (p) (void)hipFree(p);
    D.b_tap_s.assign(n_slots_, nullptr); D.tap_bytes_s.assign(n_slots_, 0);
    D.a_raw_s.resize(n_slots_);   D.a_comp_s.resize(n_slots_);
    D.a_comp_span_s.resize(n_slots_);
    D.a_idx8_s.resize(n_slots_);  D.a_idxs_s.resize(n_slots_);
    D.a_idx8_span_s.resize(n_slots_); D.a_idxs_span_s.resize(n_slots_);
    D.c_hkv_s.resize(n_slots_);   D.c_hsc_s.resize(n_slots_);
    D.ci_hkv_s.resize(n_slots_);  D.ci_hsc_s.resize(n_slots_);
    for (uint32_t sl = 0; sl < n_slots_; ++sl) {
      D.a_raw_s[sl].assign(n_layer, nullptr);
      D.a_comp_s[sl].assign(n_layer, nullptr);
      D.a_comp_span_s[sl].clear();
      D.a_comp_span_s[sl].resize(n_layer);
      D.a_idx8_span_s[sl].clear();
      D.a_idx8_span_s[sl].resize(n_layer);
      D.a_idxs_span_s[sl].clear();
      D.a_idxs_span_s[sl].resize(n_layer);
    }
    if (raw_slab_b) {
      if (!hip_try(hipMalloc(&D.a_raw_slab, raw_slab_b), "KV raw slab", err)) return false;
      AFF_HIP_CHECK(hipMemset(D.a_raw_slab, 0, raw_slab_b));
    }
    uint64_t comp_committed = 0;
    for (uint32_t sl = 0; sl < n_slots_; ++sl)
    for (uint32_t l = 0; l < n_layer; ++l) {
      if (D.a_raw_slab) {
        const size_t idx = (size_t)sl * n_layer + l;
        D.a_raw_s[sl][l] = D.a_raw_slab + idx * raw_slice;
      }
      const uint64_t cb = (uint64_t)a_comp_rows_[l] * rb;
      if (cb) {
        std::string verr;
        if (!D.a_comp_span_s[sl][l].reserve(D.id, cb, &verr) ||
            !D.a_comp_span_s[sl][l].commit_to(init_commit_bytes(l), D.stream, &verr)) {
          if (err) *err = "KV layer " + std::to_string(l) + " on card " + std::to_string(d) +
                          " slot " + std::to_string(sl) + ": " + verr;
          return false;
        }
        D.a_comp_s[sl][l] = static_cast<uint8_t*>(D.a_comp_span_s[sl][l].ptr());
        comp_committed += D.a_comp_span_s[sl][l].committed();
      }
    }
    if (!skip_single_arena_enabled()) {
      const size_t q_bytes = (size_t)a_hpr_ * width * sizeof(float);
      const size_t allow_bytes = a_maxcomp_ ? a_maxcomp_ : 1u;
      const RuntimeAllocItem items[] = {
        {reinterpret_cast<void**>(&D.a_q), q_bytes, false},
        {reinterpret_cast<void**>(&D.a_out), q_bytes, false},
        {reinterpret_cast<void**>(&D.a_allow), allow_bytes, false},
      };
      if (!runtime_slab_alloc(D, items, 3, "single attn slab", err)) return false;
    }
    // What is BACKED, not what is reserved: the reservation is address space and the whole point
    // of it is that it costs no VRAM. A ledger that counted the reservation would report 4.3 GiB a
    // card that placement is in fact using for experts.
    st_.kv_bytes += raw_slab_b + comp_committed;
  }
  kv_backed_.store(a_backed_init_, std::memory_order_release);
  attn_ok_ = true;
  // Everything the loader handed over before this point, now that there is somewhere to put it.
  for (uint32_t l = 0; l < n_layer; ++l) upload_sink(l);
  return true;
}

// Held on the host until attn_init, which runs after Model::load() because it needs the layer
// count, while the loader binds sinks DURING that walk. Guarding this on attn_ok_ instead dropped
// every sink and still produced fluent text: the sink seeds the max and adds exp(sink - m) to the
// denominator without contributing a value vector, so without it every attention output in every
// layer is scaled up. Against tools/ref_forward.py that was rel L2 1.192e-01 rather than 4.016e-05.
void DenseGpu::attn_set_sinks(uint32_t layer, const float* sinks, uint32_t n) {
  if (!sinks || !n) return;
  if (a_sink_host_.size() <= layer) a_sink_host_.resize(layer + 1);
  a_sink_host_[layer].assign(sinks, sinks + n);
  if (attn_ok_) upload_sink(layer);
}

void DenseGpu::upload_sink(uint32_t layer) {
  if (layer >= a_sink_host_.size()) return;
  const std::vector<float>& h = a_sink_host_[layer];
  if (h.empty()) return;
  // One sink per head, so each card takes the slice belonging to the heads it owns — the attend
  // kernel indexes them from zero against the heads it was given.
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (layer >= D.a_sink.size()) continue;
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    const size_t off = std::min(h.size(), (size_t)d * a_hpr_);
    const size_t n = std::min((size_t)a_hpr_, h.size() - off);
    if (!n) continue;
    if (!D.a_sink[layer]) {
      const size_t nbytes = n * sizeof(float);
      size_t freeb = 0, totalb = 0;
      if (!weight_slab_can_fit(D, nbytes)) (void)hipMemGetInfo(&freeb, &totalb);
      if (!dense_weight_alloc(D, d, nbytes, freeb, kAllocHeadroom, &D.a_sink[layer]))
        AFF_HIP_CHECK(hipMalloc(&D.a_sink[layer], nbytes));
    }
    AFF_HIP_CHECK(hipMemcpy(D.a_sink[layer], h.data() + off, n * sizeof(float),
                            hipMemcpyHostToDevice));
  }
}

// ---- checkpointing the attention state ----------------------------------------------------------

bool DenseGpu::kv_part_bufs(KvPart part, uint32_t layer, size_t rank, uint64_t* row_bytes,
                            uint64_t* rows_each, void* bufs[2], uint32_t* n_buf) const {
  if (!impl_ || !attn_ok_ || rank >= impl_->dev.size()) return false;
  Impl::Dev& D = impl_->dev[rank];
  if (layer >= D.a_raw_s[slot_].size()) return false;
  const uint64_t rb = kv_row_bytes(a_dt_, a_width_, a_rot_);
  // reserve_runtime only grows the compressor where the layer compresses, so c_ratio is both the
  // ratio and the "is there one at all" flag — a ratio-0 layer and a draft stage both read 0.
  const uint32_t ratio = layer < D.c_ratio.size() ? D.c_ratio[layer] : 0u;
  bufs[0] = bufs[1] = nullptr;
  *n_buf = 1;
  switch (part) {
    case KvPart::Raw:
      bufs[0] = D.a_raw_s[slot_][layer];  *row_bytes = rb;  *rows_each = a_ring_;
      break;
    case KvPart::Comp:
      bufs[0] = D.a_comp_s[slot_][layer]; *row_bytes = rb;  *rows_each = a_comp_rows_[layer];
      break;
    case KvPart::Idx8:
      if (layer >= D.a_idx8_s[slot_].size()) return false;
      bufs[0] = D.a_idx8_s[slot_][layer]; *row_bytes = kIdxDim;
      *rows_each = idx_compact_alloc_enabled() ? a_comp_rows_[layer] : a_maxcomp_;
      break;
    case KvPart::IdxScale:
      if (layer >= D.a_idxs_s[slot_].size()) return false;
      bufs[0] = D.a_idxs_s[slot_][layer]; *row_bytes = sizeof(float);
      *rows_each = idx_compact_alloc_enabled() ? a_comp_rows_[layer] : a_maxcomp_;
      break;
    case KvPart::Hist:
      if (!ratio) return false;
      bufs[0] = D.c_hkv_s[slot_][layer];  bufs[1] = D.c_hsc_s[slot_][layer];
      *row_bytes = (uint64_t)comp_width(ratio, a_width_) * sizeof(float);
      *rows_each = comp_hist(ratio);
      *n_buf = 2;
      break;
    case KvPart::IdxHist:
      // The index compressor exists on the ratio-4 layers alone, which is the rule compress_grow
      // applies when it decides whether to allocate one.
      if (ratio != 4u) return false;
      bufs[0] = D.ci_hkv_s[slot_][layer]; bufs[1] = D.ci_hsc_s[slot_][layer];
      *row_bytes = (uint64_t)comp_width(ratio, kIdxDim) * sizeof(float);
      *rows_each = comp_hist(ratio);
      *n_buf = 2;
      break;
  }
  if (!bufs[0] || (*n_buf == 2 && !bufs[1])) return false;
  return *row_bytes != 0 && *rows_each != 0;
}

namespace {
// Cuts [row0, row0+nrows) across the equal-length buffers a part spans, handing each piece to `f`
// as (offset into the caller's host block, device address, bytes). At most two calls, and the
// second only for the rings, whose two halves are separate allocations.
template <class F>
bool kv_walk(void* const bufs[2], uint32_t n_buf, uint64_t row_bytes, uint64_t rows_each,
             uint64_t row0, uint64_t nrows, F&& f) {
  if (row0 + nrows > rows_each * (uint64_t)n_buf) return false;
  uint64_t done = 0;
  for (uint32_t i = 0; i < n_buf && done < nrows; ++i) {
    const uint64_t lo = (uint64_t)i * rows_each;
    if (row0 + done >= lo + rows_each) continue;
    const uint64_t first = row0 + done - lo;
    const uint64_t take = std::min(nrows - done, rows_each - first);
    f(done * row_bytes, (uint8_t*)bufs[i] + first * row_bytes, take * row_bytes);
    done += take;
  }
  return done == nrows;
}
}  // namespace

bool DenseGpu::kv_part_geometry(KvPart part, uint32_t layer, uint64_t* row_bytes,
                                uint64_t* rows) const {
  void* b[2]; uint32_t nb = 0; uint64_t re = 0, rbz = 0;
  const bool ok = kv_part_bufs(part, layer, 0, &rbz, &re, b, &nb);
  if (row_bytes) *row_bytes = ok ? rbz : 0;
  if (rows) *rows = ok ? re * nb : 0;
  return ok;
}

bool DenseGpu::kv_part_save_async(KvPart part, uint32_t layer, uint32_t rank, uint64_t row0,
                                  uint64_t nrows, void* dst) const {
  if (!dst || !nrows || !impl_ || rank >= impl_->dev.size()) return false;
  void* b[2]; uint32_t nb = 0; uint64_t re = 0, rb = 0;
  if (!kv_part_bufs(part, layer, rank, &rb, &re, b, &nb)) return false;
  // Issued on the rank's own stream so the copy is ordered behind the kernels that wrote the rows,
  // and the caller's next launch behind the copy.
  Impl::Dev& D = impl_->dev[rank];
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  hipError_t e = hipSuccess;
  const bool ok = kv_walk(b, nb, rb, re, row0, nrows,
                          [&](uint64_t off, void* src, uint64_t bytes) {
    if (e == hipSuccess)
      e = hip_memcpy_d2h_pinchunk_async((uint8_t*)dst + off, src, bytes, D.stream);
  });
  AFF_HIP_CHECK(e);
  return ok;
}

bool DenseGpu::kv_part_load_async(KvPart part, uint32_t layer, uint32_t rank, uint64_t row0,
                                  uint64_t nrows, const void* src) {
  if (!src || !nrows || !impl_ || rank >= impl_->dev.size()) return false;
  void* b[2]; uint32_t nb = 0; uint64_t re = 0, rb = 0;
  if (!kv_part_bufs(part, layer, rank, &rb, &re, b, &nb)) return false;
  Impl::Dev& D = impl_->dev[rank];
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  hipError_t e = hipSuccess;
  const bool ok = kv_walk(b, nb, rb, re, row0, nrows,
                          [&](uint64_t off, void* dst, uint64_t bytes) {
    if (e == hipSuccess)
      e = hip_memcpy_h2d_pinchunk_async(dst, (const uint8_t*)src + off, bytes, D.stream);
  });
  AFF_HIP_CHECK(e);
  return ok;
}

bool DenseGpu::kv_sync_rank(uint32_t rank) const {
  if (!impl_ || rank >= impl_->dev.size()) return false;
  Impl::Dev& D = impl_->dev[rank];
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  AFF_HIP_CHECK(hipStreamSynchronize(D.stream));
  return true;
}

bool DenseGpu::kv_sync_all() const {
  if (!impl_) return false;
  for (size_t rk = 0; rk < impl_->dev.size(); ++rk) {
    Impl::Dev& D = impl_->dev[rk];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    AFF_HIP_CHECK(hipStreamSynchronize(D.stream));
  }
  return true;
}

namespace {
std::mutex g_pin_mu;
std::unordered_map<void*, std::vector<void*>> g_pin_chunks;
}  // namespace

bool DenseGpu::pin_host(void* ptr, size_t bytes) {
  if (!ptr || !bytes) return false;
  constexpr size_t kPinChunk = kHipPinChunkBytes;
  std::vector<void*> chunks;
  uint8_t* const base = static_cast<uint8_t*>(ptr);
  for (size_t off = 0; off < bytes; ) {
    uint8_t* const cptr = base + off;
    const size_t to_gib = kPinChunk - ((uintptr_t)cptr & (kPinChunk - 1u));
    const size_t cur = std::min(bytes - off, to_gib);
    const hipError_t e = hipHostRegister(cptr, cur, hipHostRegisterDefault);
    if (e != hipSuccess) {
      (void)hipGetLastError();
      for (void* c : chunks) {
        if (hipHostUnregister(c) != hipSuccess) (void)hipGetLastError();
      }
      aff::ui::err("prefix cache: hipHostRegister(%zu bytes, chunk@%zu MiB=%zu MiB) declined (%s); "
                   "using pageable host memory\n",
                   bytes, off >> 20, cur >> 20, hipGetErrorString(e));
      return false;
    }
    chunks.push_back(cptr);
    off += cur;
  }
  if (chunks.size() > 1u) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    g_pin_chunks[ptr] = std::move(chunks);
  }
  return true;
}

void DenseGpu::unpin_host(void* ptr) {
  if (!ptr) return;
  std::vector<void*> chunks;
  {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    auto it = g_pin_chunks.find(ptr);
    if (it != g_pin_chunks.end()) {
      chunks = std::move(it->second);
      g_pin_chunks.erase(it);
    }
  }
  if (!chunks.empty()) {
    for (void* c : chunks) {
      if (hipHostUnregister(c) != hipSuccess) (void)hipGetLastError();
    }
    return;
  }
  const hipError_t e = hipHostUnregister(ptr);
  if (e != hipSuccess) (void)hipGetLastError();
}

bool DenseGpu::kv_part_save(KvPart part, uint32_t layer, uint32_t rank, uint64_t row0,
                            uint64_t nrows, void* dst) const {
  return kv_part_save_async(part, layer, rank, row0, nrows, dst) && kv_sync_rank(rank);
}

bool DenseGpu::kv_part_load(KvPart part, uint32_t layer, uint32_t rank, uint64_t row0,
                            uint64_t nrows, const void* src) {
  return kv_part_load_async(part, layer, rank, row0, nrows, src) && kv_sync_rank(rank);
}

bool DenseGpu::kv_part_hash(KvPart part, uint32_t layer, uint64_t row0, uint64_t nrows, size_t rank,
                            uint64_t* h) const {
  if (!h || !nrows) return false;
  void* b[2]; uint32_t nb = 0; uint64_t re = 0, rb = 0;
  if (!kv_part_bufs(part, layer, rank, &rb, &re, b, &nb)) return false;
  Impl::Dev& D = impl_->dev[rank];
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  // Staged a few MiB at a time: a_comp is 138 MB a layer at a 1M cache, and a diagnostic that has
  // to allocate that much to run is one that stops being run.
  std::vector<uint8_t> stage;
  uint64_t acc = *h;
  hipError_t e = hipSuccess;
  const bool ok = kv_walk(b, nb, rb, re, row0, nrows, [&](uint64_t, void* src, uint64_t bytes) {
    constexpr uint64_t kChunk = 4u << 20;
    for (uint64_t off = 0; off < bytes && e == hipSuccess; off += kChunk) {
      const uint64_t n = std::min(kChunk, bytes - off);
      stage.resize((size_t)n);
      e = hipMemcpy(stage.data(), (uint8_t*)src + off, (size_t)n, hipMemcpyDeviceToHost);
      if (e != hipSuccess) return;
      for (uint64_t i = 0; i < n; ++i) acc = (acc ^ stage[(size_t)i]) * 0x100000001b3ull;
    }
  });
  AFF_HIP_CHECK(e);
  *h = acc;
  return ok;
}

bool DenseGpu::attn_run(uint32_t layer, const float* q, const uint8_t* allowed, uint32_t pos,
                        uint32_t n_comp, float scale, float* heads_out) {
  AFF_TRACE(5);
  if (!attn_ok_ || layer >= impl_->dev[0].a_raw_s[slot_].size() || !a_ring_) return false;
  // This layer's own allocation; the caller falls back rather than truncating.
  if (n_comp > a_comp_rows_[kvl(layer)]) return false;
  // The window is a function of the position and nothing else — the same rule the batched kernel
  // derives per block, so decode and prefill cannot disagree about which rows a token may see.
  const uint32_t n_raw = std::min(pos + 1u, a_sliding_);
  const uint32_t raw0 = (pos + 1u - n_raw) % a_ring_;
  // A sink that was handed over but never reached the card is a silently wrong softmax, which is
  // exactly what this cost once. Refuse instead.
  if (layer < a_sink_host_.size() && !a_sink_host_[layer].empty() && !impl_->dev[0].a_sink[layer]) {
    aff::ui::fatal("fatal: layer %u has attention sinks that never reached the device\n",
                 layer);
    std::abort();
  }
  const uint64_t nq = (uint64_t)a_hpr_ * a_width_;    // this card's heads
  bool need_sync[kMaxRanks] = {};
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    if (!ensure_single_attn(d)) return false;
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    // Every host buffer touched below is a caller local that dies at the end of the layer, so an
    // async copy out of one obliges this call to synchronise before returning. When nothing crosses
    // the bus — q already in a_q, no indexer mask, heads staying for attn_out — there is nothing to
    // wait for, and attn_out runs on this same stream already ordered behind the kernel.
    if (q) {
      AFF_HIP_CHECK(hipMemcpyAsync(D.a_q, q + (size_t)d * nq, nq * sizeof(float),
                                   hipMemcpyHostToDevice, D.stream));
      need_sync[d] = true;
    }
    // The indexer writes a_allow for its OWN layer only. Keyed by layer rather than a bare flag: a
    // stale one would hand attention the previous layer's admissions, which is not a crash — it is
    // a model that quietly attends to the wrong rows.
    const bool dev_mask = a_idx_layer_[slot_] == (int64_t)idxl(layer) && n_comp;
    if (!dev_mask && allowed && n_comp) {
      // The compressed-row mask is per TOKEN, not per head, so both cards get all of it.
      AFF_HIP_CHECK(hipMemcpyAsync(D.a_allow, allowed, n_comp, hipMemcpyHostToDevice, D.stream));
      need_sync[d] = true;
    }
    // The same fp8 WMMA kernel the batched path uses, at n = 1. The VALU kernel below it walks keys
    // one at a time — a serial chain of one dependent byte load per key — so its cost is linear in
    // context where flash's is not, and the gap widens as the cache grows. At one token the tiled
    // dimension is HEADS, which is what makes this work: MQA means many query heads share one key
    // row, and flash wants whole 16-head tiles.
    const uint8_t* mask = (dev_mask || (allowed && n_comp)) ? D.a_allow : nullptr;
    const bool flash = a_dt_ == KvDtype::FP8R && a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u;
    if (flash) {
      // The count goes in as a kernel argument, not a device word: as an upload it is a blit kernel
      // and a launch boundary per layer per rank, to store one integer.
      //
      // nb = 1 and b0 = 0: a_q and a_out are one token's [n_head][width], which IS the token-major
      // layout flash wants at a single token. The window comes from `pos` exactly as in the batched
      // kernel, so decode and prefill cannot disagree about which rows are visible.
      //
      // GATHERED when the indexer left a list for this layer: attention walks the sliding window
      // plus at most index_topk admitted rows rather than every compressed row in the cache. At
      // 123K context that is 640 key rows against 30848.
      const bool gather = dev_mask && a_idx_gather_[slot_];
      const uint32_t hint_comp = gather ? std::min(a_idx_topk_[slot_], n_comp) : 0u;
      if (D.fsplit.o && a_hpr_ && D.fsplit.slots && D.fsplit.tok_cap) {
        D.check_by_loan_write("attn_run(fsplit.o)", d, D.fsplit.o,
                              flash_split_bytes(D.fsplit.tok_cap, a_hpr_, D.fsplit.slots, nullptr));
      }
      mqa_attend_flash_hip(D.a_q, D.a_raw_s[slot_][layer], D.a_comp_s[slot_][kvl(layer)], gather ? nullptr : mask,
                           gather ? D.a_admn : nullptr, gather ? 0u : n_comp,
                           D.a_sink[layer],
                           D.a_out, 0, 1, 1, pos, a_sliding_, a_ring_, a_maxcomp_, a_hpr_, scale,
                           D.stream, /*q_bf16=*/false, &D.fsplit, hint_comp,
                           gather ? D.a_adm : nullptr, kAdmCap);
    } else {
      mqa_attend_hip(a_dt_, D.a_q, D.a_raw_s[slot_][layer], D.a_comp_s[slot_][kvl(layer)], mask, D.a_sink[layer], D.a_out,
                     a_hpr_, raw0, n_raw, a_ring_, n_comp, a_width_, a_rot_, scale, D.stream);
    }
    // heads_out is null when the caller will run attn_out() next and the heads should stay put.
    if (heads_out) {
      AFF_HIP_CHECK(hipMemcpyAsync(heads_out + (size_t)d * nq, D.a_out, nq * sizeof(float),
                                   hipMemcpyDeviceToHost, D.stream));
      need_sync[d] = true;
    }
  }
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    if (!need_sync[d]) continue;
    AFF_HIP_CHECK(aff_set_device(impl_->dev[d].id));
    AFF_DRAIN(impl_->dev[d]);
  }
  ++st_.calls;
  return true;
}

// The end of the attention sublayer and its ONE exchange. wo_a is Row and its groups follow the
// heads — 4 of the 8 groups on each card, because a group is 8 heads and a card owns 32 — so its
// output is this card's half of the concatenated [n_groups*rank] vector. wo_b is Col over exactly
// that half, which makes each card's result a partial over the whole hidden dimension, and the
// partials are left in the blocks for block_reduce.
bool DenseGpu::attn_out(int32_t hwa, int32_t hwb, uint32_t n_head, uint32_t width, uint32_t n_rot,
                        uint32_t pos, RopeDerived rope, uint32_t n_groups, uint64_t rank,
                        uint64_t hidden, float* block_out) {
  AFF_TRACE(6);
  if (!attn_ok_ || hwa < 0 || hwb < 0) return false;
  if ((size_t)hwa >= ent_.size() || (size_t)hwb >= ent_.size()) return false;
  const Entry& A = ent_[hwa]; const Entry& B = ent_[hwb];
  if (A.split != Split::Row || B.split != Split::Col) return false;
  // The one-launch grouped path needs each group to start on a scale-tile row.
  if (A.quant != AFF_FP8_E4M3 || (rank % 128)) return false;
  const size_t R = impl_->dev.size();
  const uint64_t group_dim = (uint64_t)(n_head / n_groups) * width;
  for (size_t d = 0; d < R; ++d) {
    // wo_a's row band has to be a whole number of groups, and it has to be the same band of the
    // concatenation that wo_b's column band consumes. Both are cut independently in reg().
    if (A.sh[d].row0 % rank || A.sh[d].nrows % rank) return false;
    if (A.sh[d].nrows != B.sh[d].ncols || A.sh[d].row0 != B.sh[d].col0) return false;
  }

  float* in[kMaxRanks]; float* outp[kMaxRanks];
  for (size_t d = 0; d < R; ++d) {
    if (!ensure_single_arena(*impl_, d)) return false;
    Impl::Dev& D = impl_->dev[d];
    const uint32_t ng = (uint32_t)(A.sh[d].nrows / rank);   // groups on this card
    AFF_HIP_CHECK(aff_set_device(D.id));
    // V carried the rotated tail, so the rotation has to be undone on the heads attention produced.
    // wo_a is the only thing that reads them again, so it undoes it on the way in rather than paying
    // a tiny launch of its own to do it in place first.
    const bool o_qdq_on = o_fp8_qdq_enabled();
    const bool do_qdq = o_qdq_on && ((a_hpr_ * width) % 32u) == 0u;
    const size_t nq = (size_t)ng * group_dim;
    const size_t aq_bytes = (size_t)a_hpr_ * width * sizeof(float);
    const size_t sc_off = (nq + 255u) & ~size_t(255);
    const size_t sc_bytes = nq / 32u;
    if ((A.sh[d].ps || (attn_out_a_fp8_enabled() && do_qdq)) && do_qdq &&
        A.quant == AFF_FP8_E4M3 && A.sh[d].scales != nullptr && (group_dim % 128u) == 0u &&
        (rank % 16u) == 0u && nq == (size_t)a_hpr_ * width && D.a_q &&
        aq_bytes >= sc_off + sc_bytes) {
      uint8_t* const q8_tmp = reinterpret_cast<uint8_t*>(D.a_q);
      uint8_t* const sc_tmp = q8_tmp + sc_off;
      if (!batch_attn_out_prep_fp8_hip(D.a_out, q8_tmp, sc_tmp, ng, (uint32_t)group_dim, width,
                                       n_rot, pos, rope, -1.0f, /*nb=*/1u, D.stream))
        return false;
      batch_gemm_fp8_grouped_b32_hip((const uint8_t*)A.sh[d].data,
                                     (const uint8_t*)A.sh[d].scales, q8_tmp, sc_tmp, D.d_g, ng,
                                     (uint32_t)rank, (uint32_t)group_dim, /*nb=*/1u, D.stream,
                                     A.sh[d].ps);
    } else {
      no_ps(A.sh[d].ps, "the grouped wo_a matvec");
      if (o_qdq_on || !matvec_fp8_grouped_rope_hip(
              (const uint8_t*)A.sh[d].data, A.sh[d].scales, D.a_out, ng, (uint32_t)group_dim,
              (uint32_t)rank, width, n_rot, pos, rope.freq_scale, rope.theta_scale, rope.ext_factor,
              rope.lo, rope.hi, D.d_g, D.stream)) {
        const uint32_t pairs = n_rot / 2, thr = 256;
        const uint32_t blk = (a_hpr_ * pairs + thr - 1) / thr;
        hipLaunchKernelGGL(rope_tail_kernel, dim3(blk), dim3(thr), 0, D.stream, D.a_out, a_hpr_,
                           width, n_rot, pos, rope.freq_scale, rope.theta_scale, rope.ext_factor,
                           rope.lo, rope.hi, -1.0f);     // sine negated: this is the INVERSE
        AFF_HIP_LAUNCH_CHECK();
        if (do_qdq) {
          o_fp8_qdq_f32_hip(D.a_out, (a_hpr_ * width) / 32u, D.stream);
        }
        matvec_fp8_grouped_hip((const uint8_t*)A.sh[d].data, A.sh[d].scales, D.a_out, ng,
                               (uint32_t)group_dim, (uint32_t)rank, D.d_g, D.stream);
      }
    }
    launch_mv({B.sh[d].data, B.sh[d].scales, B.quant, B.sh[d].ps}, D.d_g, (uint32_t)hidden,
              (uint32_t)B.sh[d].ncols, block_out ? D.d_p : D.d_block, D.stream);
    in[d] = block_out ? D.d_p : D.d_block;
    outp[d] = in[d];
  }
  if (block_out) {
    // The host wants the whole vector rather than a partial, so reduce here instead of leaving it
    // to the sublayer's block_reduce.
    reduce(in, outp, hidden);
    Impl::Dev& D = impl_->dev[0];
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_p, hidden * sizeof(float), hipMemcpyDeviceToHost,
                                 D.stream));
    AFF_DRAIN(D);
    std::memcpy(block_out, D.h_y, hidden * sizeof(float));
  }
  ++st_.calls;
  return true;
}

void DenseGpu::mv(int32_t h, const float* x, uint64_t rows, uint64_t cols, float* y) {
  AFF_TRACE(0);
  if (h < 0 || (size_t)h >= ent_.size()) return;
  aff_invalidate_tls_device();
  const Entry& e = ent_[h];
  Impl& I = *impl_;

  // Col and Rep do not partition the OUTPUT, so the host-facing concatenation below does not apply
  // to them. This is the unfused fallback — the chains that own those tensors keep them on device
  // — so it is written for correctness rather than for speed: reduce, then take rank 0's copy.
  if (e.split != Split::Row) {
    float* in[kMaxRanks]; float* out[kMaxRanks];
    const bool lmhead_int4 = lmhead_int4_enabled();
    for (size_t d = 0; d < I.dev.size(); ++d) {
      if (!ensure_single_arena(I, d)) return;
      const Shard& s = e.sh[d];
      AFF_HIP_CHECK(aff_set_device(I.dev[d].id));
      AFF_STAGE_UP(I.dev[d], kStgMv, I.dev[d].d_x, x + s.col0, s.ncols, I.dev[d].stream);
      if (!s.data && s.b12_sm && (s.ncols % 256) == 0)
        matvec_bf16x12_multix_hip(s.b12_sm, s.b12_exp4, s.b12_mexp, s.b12_esc_off,
                                  s.b12_esc_col, s.b12_esc_val, I.dev[d].d_x, I.dev[d].d_y,
                                  (uint32_t)rows, (uint32_t)s.ncols, 1u, (uint32_t)rows,
                                  /*out_token_major=*/1, I.dev[d].stream);
      else if (!lmhead_int4 && !s.data && s.fp8_data && s.fp8_scales && (s.ncols % 256) == 0)
        launch_fp8_g128_head(static_cast<const uint8_t*>(s.fp8_data), s.fp8_scales,
                             I.dev[d].d_x, I.dev[d].d_y, (uint32_t)rows, (uint32_t)s.ncols,
                             1u, (uint32_t)rows, /*out_token_major=*/1, I.dev[d].stream,
                             /*out_bf16=*/false, s.fp8_ps, /*is_draft=*/false);
      else if (!s.data && s.w4_data && s.w4_scales && (s.ncols % 256) == 0)
        matvec_w4_multix_hip(s.w4_data, s.w4_scales, I.dev[d].d_x, I.dev[d].d_y, (uint32_t)rows,
                             (uint32_t)s.ncols, 1u, (uint32_t)rows, /*out_token_major=*/1,
                             I.dev[d].stream);
      else
        launch_mv({s.data, s.scales, e.quant, s.ps}, I.dev[d].d_x, (uint32_t)rows,
                  (uint32_t)s.ncols, I.dev[d].d_y, I.dev[d].stream);
      in[d] = I.dev[d].d_y; out[d] = I.dev[d].d_y;
    }
    if (e.split == Split::Col) reduce(in, out, rows);
    AFF_HIP_CHECK(aff_set_device(I.dev[0].id));
    AFF_HIP_CHECK(hipMemcpyAsync(I.dev[0].h_y, I.dev[0].d_y, rows * sizeof(float),
                                 hipMemcpyDeviceToHost, I.dev[0].stream));
    AFF_DRAIN(I.dev[0]);
    std::memcpy(y, I.dev[0].h_y, rows * sizeof(float));
    ++st_.calls;
    return;
  }

  // Issue every rank before synchronising any of them, so the two cards overlap. Synchronising
  // inside the loop would serialise them and give back exactly the parallelism this is for.
  const bool lmhead_int4 = lmhead_int4_enabled();
  for (size_t d = 0; d < I.dev.size(); ++d) {
    const Shard& s = e.sh[d];
    if (!s.nrows || s.row0 >= rows) continue;
    if (!ensure_single_arena(I, d)) return;
    const uint64_t n = std::min(s.nrows, rows - s.row0);
    AFF_HIP_CHECK(aff_set_device(I.dev[d].id));
    AFF_STAGE_UP(I.dev[d], kStgMv, I.dev[d].d_x, x, cols, I.dev[d].stream);
    no_ps(s.ps, "mv");
    if (!s.data && s.b12_sm && (cols % 256) == 0)
      matvec_bf16x12_multix_hip(s.b12_sm, s.b12_exp4, s.b12_mexp, s.b12_esc_off, s.b12_esc_col,
                                s.b12_esc_val, I.dev[d].d_x, I.dev[d].d_y, (uint32_t)n,
                                (uint32_t)cols, 1u, (uint32_t)n, /*out_token_major=*/1,
                                I.dev[d].stream);
    else if (!lmhead_int4 && !s.data && s.fp8_data && s.fp8_scales && (cols % 256) == 0)
      launch_fp8_g128_head(static_cast<const uint8_t*>(s.fp8_data), s.fp8_scales,
                           I.dev[d].d_x, I.dev[d].d_y, (uint32_t)n, (uint32_t)cols, 1u,
                           (uint32_t)n, /*out_token_major=*/1, I.dev[d].stream,
                           /*out_bf16=*/false, s.fp8_ps, /*is_draft=*/false);
    else if (!s.data && s.w4_data && s.w4_scales && (cols % 256) == 0)
      matvec_w4_multix_hip(s.w4_data, s.w4_scales, I.dev[d].d_x, I.dev[d].d_y, (uint32_t)n,
                           (uint32_t)cols, 1u, (uint32_t)n, /*out_token_major=*/1,
                           I.dev[d].stream);
    else if (e.quant == AFF_FP8_E4M3)
      matvec_fp8_hip((const uint8_t*)s.data, s.scales, I.dev[d].d_x, (uint32_t)n, (uint32_t)cols,
                     I.dev[d].d_y, I.dev[d].stream);
    else
      matvec_bf16_hip((const uint16_t*)s.data, I.dev[d].d_x, (uint32_t)n, (uint32_t)cols,
                      I.dev[d].d_y, I.dev[d].stream);
    AFF_HIP_CHECK(hipMemcpyAsync(I.dev[d].h_y, I.dev[d].d_y, n * sizeof(float),
                                 hipMemcpyDeviceToHost, I.dev[d].stream));
  }
  for (size_t d = 0; d < I.dev.size(); ++d) {
    const Shard& s = e.sh[d];
    if (!s.nrows || s.row0 >= rows) continue;
    AFF_HIP_CHECK(aff_set_device(I.dev[d].id));
    AFF_DRAIN(I.dev[d]);
    std::memcpy(y + s.row0, I.dev[d].h_y, std::min(s.nrows, rows - s.row0) * sizeof(float));
  }
  ++st_.calls;
}

void DenseGpu::mvg(int32_t h, const float* x, uint32_t n_groups, uint64_t group_dim, uint64_t rank,
                   float* y) {
  AFF_TRACE(0);
  if (h < 0 || (size_t)h >= ent_.size()) return;
  aff_invalidate_tls_device();
  const Entry& e = ent_[h];
  Impl& I = *impl_;
  const uint64_t sc_cols = (group_dim + 127) / 128;

  // The groups are contiguous row blocks, so the row split already IS a group split as long as a
  // shard boundary lands on one. rank is 1024 here and the shard boundary is 4096, so rank 0 owns
  // groups 0-3 and rank 1 owns 4-7. The guard below refuses rather than reading across a boundary.
  for (size_t d = 0; d < I.dev.size(); ++d) {
    const Shard& s = e.sh[d];
    if (!s.nrows) continue;
    if (s.row0 % rank || s.nrows % rank) {
      static bool warned = false;
      if (!warned) {
        aff::ui::err("dense-gpu: grouped shard is not group-aligned (row0 %llu, rows %llu,"
                     " rank %llu) — leaving this tensor on the CPU\n",
                     (unsigned long long)s.row0, (unsigned long long)s.nrows,
                     (unsigned long long)rank);
        warned = true;
      }
      return;
    }
    if (!ensure_single_arena(I, d)) return;
    AFF_HIP_CHECK(aff_set_device(I.dev[d].id));
    const uint32_t g0 = (uint32_t)(s.row0 / rank), gn = (uint32_t)(s.nrows / rank);
    // The WHOLE input, staged once. Per-group staging would race: the host memcpy for group g+1 is
    // not ordered against group g's in-flight H2D out of the same buffer, and nothing on the stream
    // says otherwise. One buffer, distinct offsets, no ordering question.
    const bool ps_fp8 = s.ps && e.quant == AFF_FP8_E4M3 && s.scales != nullptr &&
                        (group_dim % 128u) == 0u && (rank % 128u) == 0u;
    if (s.ps && !ps_fp8) no_ps(s.ps, "mvg");
    uint8_t* eq8 = nullptr;
    float* eqs = nullptr;
    bool ps_tmp_alloc = false;
    if (ps_fp8) {
      const size_t qs_off = ((size_t)group_dim + 15u) & ~size_t(15);
      const size_t need_bytes = qs_off + (size_t)(group_dim / 128u) * sizeof(float);
      if (I.dev[d].d_a && I.dev[d].cap_mid * sizeof(float) >= need_bytes) {
        eq8 = reinterpret_cast<uint8_t*>(I.dev[d].d_a);
      } else {
        if (hipMalloc(&eq8, need_bytes) != hipSuccess) return;
        ps_tmp_alloc = true;
      }
      eqs = reinterpret_cast<float*>(eq8 + qs_off);
    }
    float* const pin = I.dev[d].stg[kStgMvg].h;
    AFF_HIP_CHECK(hipEventSynchronize(I.dev[d].stg[kStgMvg].ev));
    std::memcpy(pin, x, (size_t)n_groups * group_dim * sizeof(float));
    for (uint32_t g = g0; g < g0 + gn && g < n_groups; ++g) {
      const uint64_t local = (uint64_t)(g - g0) * rank;          // row offset inside this shard
      AFF_HIP_CHECK(hipMemcpyAsync(I.dev[d].d_x, pin + (uint64_t)g * group_dim,
                                   group_dim * sizeof(float), hipMemcpyHostToDevice,
                                   I.dev[d].stream));
      if (ps_fp8) {
        batch_quant_tm_fp8_hip(I.dev[d].d_x, eq8, eqs, (uint32_t)group_dim, 1u, I.dev[d].stream);
        batch_gemm_fp8_hip((const uint8_t*)s.data, s.scales, eq8, eqs, I.dev[d].d_y,
                           (uint32_t)rank, (uint32_t)group_dim, 1u, 0u, (uint32_t)local,
                           I.dev[d].stream, /*preshuffled=*/true);
      } else if (e.quant == AFF_FP8_E4M3) {
        matvec_fp8_hip((const uint8_t*)s.data + local * group_dim,
                       s.scales + (local / 128) * sc_cols, I.dev[d].d_x,
                       (uint32_t)rank, (uint32_t)group_dim, I.dev[d].d_y, I.dev[d].stream);
      } else {
        matvec_bf16_hip((const uint16_t*)s.data + local * group_dim, I.dev[d].d_x,
                        (uint32_t)rank, (uint32_t)group_dim, I.dev[d].d_y, I.dev[d].stream);
      }
      AFF_HIP_CHECK(hipMemcpyAsync(I.dev[d].h_y + (uint64_t)g * rank, I.dev[d].d_y,
                                   rank * sizeof(float), hipMemcpyDeviceToHost, I.dev[d].stream));
    }
    AFF_HIP_CHECK(hipEventRecord(I.dev[d].stg[kStgMvg].ev, I.dev[d].stream));
    if (ps_tmp_alloc) {
      AFF_HIP_CHECK(hipStreamSynchronize(I.dev[d].stream));
      (void)hipFree(eq8);
    }
  }
  for (size_t d = 0; d < I.dev.size(); ++d) {
    const Shard& s = e.sh[d];
    if (!s.nrows) continue;
    AFF_HIP_CHECK(aff_set_device(I.dev[d].id));
    AFF_DRAIN(I.dev[d]);
    const uint32_t g0 = (uint32_t)(s.row0 / rank), gn = (uint32_t)(s.nrows / rank);
    const uint32_t g1 = std::min<uint32_t>(g0 + gn, n_groups);
    if (g1 > g0)
      std::memcpy(y + (uint64_t)g0 * rank, I.dev[d].h_y + (uint64_t)g0 * rank,
                  (size_t)(g1 - g0) * rank * sizeof(float));
  }
  ++st_.calls;
}


// ==================================================================================================
// Batched prefill
// ==================================================================================================
//
// Same weights, same KV cache, same arithmetic; a chunk of tokens instead of one. The buffers here
// are a SECOND arena — nothing touches d_hc, d_norm or d_block — so a decode step issued after a
// batched prefill runs byte for byte the code it always did.
//
// The tensor-parallel shape is identical to the single-token path above and for the same reasons.
// What differs is only the size of the exchange — [n_embd][nb] instead of [n_embd] — which is large
// enough that the FP8 crossing pays. tp_all_reduce picks that on its own.
//
// Every entry point here is a plural of one above it; where a comment there explains why a step
// exists, it is not repeated.

static size_t indexer_score_budget_bytes() {
  const char* v = std::getenv("AFF_INDEXER_SCORE_BUDGET_MB");
  uint32_t mb = 36; // Default 36 MiB keeping total scratch <= 48-64 MiB per card
  if (v && *v) {
    int val = std::atoi(v);
    if (val > 0) mb = (uint32_t)val;
  }
  if (mb > 64) mb = 64; // Strict cap at 64 MiB to guarantee >= 200 MiB free VRAM headroom
  return (size_t)mb << 20;
}

bool DenseGpu::batch_init(uint32_t max_tokens, uint32_t n_embd, uint32_t n_hc, uint32_t n_head,
                          uint32_t width, uint32_t max_mid, uint32_t vocab, uint32_t index_topk,
                          std::string* err) {
  if (!impl_ || impl_->dev.empty() || !max_tokens) return false;
  invalidate_draft_graphs();
  const size_t R = impl_->dev.size();
  if (n_head % R) { if (err) *err = "n_head does not split across ranks"; return false; }
  // Round to the GEMM's token tile: a chunk that is not a multiple of it pays for a whole extra
  // pass over the weights to compute padding columns. `batch_round` is the one place that decides
  // this, and `batch_begin` calls the same function -- see the note there.
  const uint32_t nb = batch_round(max_tokens);
  const uint32_t mid_tp =
      (uint32_t)std::min<uint64_t>(max_mid, std::max<uint64_t>(n_embd, (max_mid + R - 1u) / R));
  const bool alias_on = dense_arena_alias_enabled();
  const bool v2_alias = alias_on && dense_arena_alias_v2_enabled();
  const bool hc_inplace = hc_inplace_enabled();
  const bool emb_aliases_y = alias_on && (mid_tp >= n_embd);
  const bool cur_narrow = v2_alias;
  b_qr_cap_ = mid_tp;
  b_g_cap_ = mid_tp;
  const bool qr_in_g = v2_alias && b_g_cap_ >= 2048u + 1536u;
  if (qr_in_g) b_qr_cap_ = b_g_cap_ - 2048u;
  b_u_cap_ =
      std::min<uint32_t>(mid_tp, (uint32_t)std::max<uint64_t>(width, (uint64_t)(n_embd / R) + 512u));
  b_y_cap_ = mid_tp;
  b_tm_cap_ = alias_on ? 0u : mid_tp;

  // Only this card's heads, which is what halves the two largest buffers in the arena.
  const uint64_t nq  = (uint64_t)(n_head / R) * width;
  const uint64_t hcd = (uint64_t)n_embd * n_hc;
  const uint64_t nout = 2ull * n_hc + (uint64_t)n_hc * n_hc;
  const size_t u_bytes =
      alias_on ? (std::max<size_t>((size_t)b_u_cap_ * nb, (size_t)vocab * kNarrowTok) *
                  sizeof(float))
               : ((size_t)b_u_cap_ * nb * sizeof(float));
  const size_t qtm_bytes = (size_t)nq * nb * sizeof(uint16_t);
  const bool u_in_qtm = v2_alias && qtm_bytes >= u_bytes;
  const bool lazy_bkv = lazy_b_kv_enabled();
  const bool g_aliases_block = alias_bg_enabled() && v2_alias && mid_tp >= 5120u && b_y_cap_ >= 5120u;
  b_kv_width_ = lazy_bkv ? 0u : (uint32_t)width;
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    struct Alloc { float** p; size_t bytes; uint64_t rows; const char* name; bool small_rt; };
    const size_t cur_bytes = cur_narrow ? ((size_t)n_embd * kNarrowTok * sizeof(float))
                                        : ((size_t)n_embd * nb * sizeof(float));
    const bool cur_in_slab = cur_narrow || cur_bytes <= (2u << 20);
    const Alloc as[] = {
      {&D.b_mix, (size_t)nout * nb * sizeof(float), nout, "mix", true},
      {&D.b_pre, (size_t)n_hc * nb * sizeof(float), n_hc, "pre", true},
      {&D.b_pre_prev, (size_t)n_hc * nb * sizeof(float), n_hc, "pre prev", true},
      {&D.b_post, (size_t)n_hc * nb * sizeof(float), n_hc, "post", true},
      {&D.b_comb, (size_t)n_hc * n_hc * nb * sizeof(float), (uint64_t)n_hc * n_hc, "comb", true},
      {&D.b_cur, cur_bytes, cur_narrow ? 0ull : n_embd, "cur", cur_in_slab},
      {&D.b_norm, (size_t)n_embd * nb * sizeof(float), n_embd, "norm", false},
      {&D.b_block, (size_t)n_embd * nb * sizeof(float), n_embd, "block", false},
      // Rows, not tokens: TWO [kHcnChunks][nb] planes and the loop below multiplies by nb. Two,
      // because the expand kernel reads one to re-derive the gates and writes the other.
      {&D.b_hcp, (size_t)2u * kHcnChunks * nb * sizeof(float), 2 * kHcnChunks, "hc partials", true},
      // Disjoint activation alias: b_emb is only read at batch_begin/block_add/head* while b_y dead.
      {&D.b_emb, emb_aliases_y ? 0u : ((size_t)n_embd * nb * sizeof(float)),
       emb_aliases_y ? 0ull : n_embd, "emb", false},
      {&D.b_q, (size_t)nq * nb * sizeof(float), nq, "q", false},
      {&D.b_kv, lazy_bkv ? 0u : ((size_t)width * nb * sizeof(float)), lazy_bkv ? 0ull : width, "kv", false},
      // One float a head a token: the per-head RMS scale; omitted when no_qrms_ (V4.1).
      {&D.b_hinv, no_qrms_ ? 0u : ((size_t)(nq / width) * nb * sizeof(float)),
       no_qrms_ ? 0ull : (nq / width), "hinv", true},
      {&D.b_qr, qr_in_g ? 0u : ((size_t)b_qr_cap_ * nb * sizeof(float)),
       qr_in_g ? 0ull : b_qr_cap_, "qr", false},
      {&D.b_g, g_aliases_block ? 0u : ((size_t)b_g_cap_ * nb * sizeof(float)),
       g_aliases_block ? 0ull : b_g_cap_, "g", false},
      // Under AFF_DENSE_ARENA_ALIAS[_V2] b_u backs b_head and aliases b_qtm.
      {&D.b_u, u_in_qtm ? 0u : u_bytes, u_in_qtm ? 0ull : b_u_cap_, "u", false},
      {&D.b_y, (size_t)b_y_cap_ * nb * sizeof(float), b_y_cap_, "y", false},
      {&D.b_tm, b_tm_cap_ ? ((size_t)b_tm_cap_ * nb * sizeof(float)) : 0u, b_tm_cap_, "tm", false},
    };
    uint64_t arena_rows = 0;
    size_t arena_f32_bytes = 0;
    std::vector<RuntimeAllocItem> small_items;
    small_items.reserve(18);
    for (const Alloc& a : as) {
      if (!a.bytes) continue;
      if (a.small_rt) {
        small_items.push_back({reinterpret_cast<void**>(a.p), a.bytes, true});
      } else {
        if (!hip_try(hipMalloc(a.p, a.bytes), "hipMalloc batch", err))
          return false;
        AFF_HIP_CHECK(hipMemset(*a.p, 0, a.bytes));
      }
      arena_rows += a.rows;
      arena_f32_bytes += a.bytes;
    }
    small_items.push_back({reinterpret_cast<void**>(&D.b_ncomp), (size_t)nb * sizeof(uint32_t), false});
    small_items.push_back({reinterpret_cast<void**>(&D.b_amx), 2u * kNarrowTok * sizeof(float), false});
    small_items.push_back({reinterpret_cast<void**>(&D.b_apeer),
                           (kMaxRanks - 1) * 2u * kNarrowTok * sizeof(float), false});
    small_items.push_back({reinterpret_cast<void**>(&D.b_hids),
                           (size_t)kNarrowTok * sizeof(uint32_t), false});
    small_items.push_back({reinterpret_cast<void**>(&D.b_pen),
                           (size_t)(2u * kPenaltyCap) * sizeof(uint32_t), false});
    if (R > 1u) {
      const size_t flag_bytes = (size_t)kMaxRanks * Impl::Dev::kRouteSlots * sizeof(unsigned long long);
      if (!D.route_prod_seq) {
        small_items.push_back({reinterpret_cast<void**>(&D.route_prod_seq), flag_bytes, true});
      }
      if (!D.route_cons_seq) {
        small_items.push_back({reinterpret_cast<void**>(&D.route_cons_seq), flag_bytes, true});
      }
    }
    if (!runtime_slab_alloc(D, small_items.data(), small_items.size(), "batch runtime slab", err))
      return false;
    if (emb_aliases_y) D.b_emb = D.b_y;
    if (g_aliases_block) D.b_g = D.b_block;
    if (qr_in_g) D.b_qr = D.b_g + (size_t)2048u * nb;
    D.b_pre_base = D.b_pre;
    D.b_norm_bytes = (size_t)n_embd * nb * sizeof(float);
    D.b_block_bytes = (size_t)n_embd * nb * sizeof(float);
    D.b_y_bytes = (size_t)b_y_cap_ * nb * sizeof(float);
    D.b_q_floats = (size_t)nq * nb;
    D.b_q_c_end = 0u;
    D.b_q_i_tail_off = 0u;
    D.b_q_loan_lo = 0u;
    D.b_q_loan_hi = 0u;
    D.b_qtm_loan_lo = 0u;
    D.b_qtm_loan_hi = 0u;
    D.b_y_loan_lo = 0u;
    D.b_y_loan_hi = 0u;
    D.q8_loan_lo = 0u;
    D.q8_loan_hi = 0u;
    D.m_ring_loan_lo = 0u;
    D.m_ring_loan_hi = 0u;
    D.b_adm_loan_lo = 0u;
    D.b_adm_loan_hi = 0u;
    D.b_cand_ids_loan_lo = 0u;
    D.b_cand_ids_loan_hi = 0u;
    D.b_q_reclaimed_hi = 0u;
    D.b_qtm_reclaimed_hi = 0u;
    D.b_y_reclaimed_hi = 0u;
    D.q8_reclaimed_hi = 0u;
    D.m_ring_reclaimed_hi = 0u;
    D.b_adm_reclaimed_hi = 0u;
    D.b_cand_ids_reclaimed_hi = 0u;
    // The hyper-connection lanes, in bf16 and therefore not in the f32 list above. Two of them,
    // hcd = n_embd * n_hc rows each (1 in-place under AFF_HC_INPLACE).
    struct BAlloc { uint16_t** p; uint64_t rows; };
    const BAlloc bs[] = {{&D.b_hc, hcd}, {&D.b_hc_next, hc_inplace ? 0ull : hcd}, {&D.b_qtm, nq}};
    uint64_t brows = 0;
    for (const BAlloc& a : bs) {
      if (!a.rows) continue;
      if (!hip_try(hipMalloc(a.p, a.rows * nb * sizeof(uint16_t)), "hipMalloc batch bf16", err))
        return false;
      AFF_HIP_CHECK(hipMemset(*a.p, 0, a.rows * nb * sizeof(uint16_t)));
      brows += a.rows;
    }
    D.b_hc_alloc = D.b_hc;
    D.b_hc_bytes = (size_t)hcd * nb * sizeof(uint16_t);
    D.b_hc_next_alloc = D.b_hc_next;
    D.b_hc_next_bytes = hc_inplace ? 0u : (size_t)hcd * nb * sizeof(uint16_t);
    D.b_qtm_bytes = qtm_bytes;
    if (u_in_qtm) D.b_u = reinterpret_cast<float*>(D.b_qtm);
    const uint64_t arena_bytes = arena_f32_bytes + brows * nb * sizeof(uint16_t);
    // ---- two aliases, and why they are safe ----------------------------------------------------
    //
    // The four head-sized buffers are 4 * nq f32 rows a token, a large share of the arena, and the
    // arena caps the prefill chunk — which decides how many times a layer's 2.875-bpw expert
    // weights are staged and dequantised over one prompt. Two of the four are never live at the
    // same time as their partner. A layer runs qkv -> attend -> attn_out on one stream:
    //
    //   b_q     written by wq_b, roped, then READ as the source of the transpose to b_qtm.
    //           Dead from that transpose onward.
    //   b_htm   first WRITTEN by mqa_attend, which runs after that transpose.   -> alias b_q
    //   b_qtm   written by that transpose, READ by mqa_attend. Dead after it.
    //   b_heads first WRITTEN by the transpose in attn_out, which runs after.   -> alias b_qtm
    //
    // Neither transpose has the same buffer on both sides: attn_out reads b_htm (== b_q) and writes
    // b_heads (== b_qtm), qkv reads b_q and writes b_qtm. Across layers the next qkv writes b_q
    // only after this attn_out has finished with b_heads. Verified against a separately-allocated
    // pair, with both allocated in both arms so every subsequent address stayed identical, and the
    // emitted text was unchanged.
    //
    // The generated text DOES move when the arena's size changes at all, and that is not a bug:
    // free VRAM decides which experts the static placement holds, a resident expert is computed by
    // the 2.875-bpw GPU kernel and a non-resident one by the host kernel, and the two round
    // differently. Only an A/B that holds the allocations fixed says anything about a change here.
    D.b_htm   = D.b_q;
    D.b_heads = D.b_qtm;
    // The chunk is the biggest lever on the routed-expert GEMM and is capped by this number, so it
    // belongs in the log next to the free VRAM it competes with. Rows-per-token too, because that
    // is what a shrink has to move.
    if (d == 0) {
      size_t freeb = 0, totb = 0;
      (void)hipMemGetInfo(&freeb, &totb);
      aff::ui::err("prefill arena: %.2f GiB/card at %u tokens (%llu f32 + %llu bf16 rows a token, "
                   "%.0f KiB), %.2f GiB free after\n",
                   (double)arena_bytes / 1073741824.0, nb,
                   (unsigned long long)arena_rows, (unsigned long long)brows,
                   (double)arena_bytes / (double)nb / 1024.0, (double)freeb / 1073741824.0);
    }
    if (b_tm_cap_ &&
        !hip_try(hipHostMalloc(&D.h_tm, (size_t)b_tm_cap_ * nb * sizeof(float), hipHostMallocDefault),
                 "hipHostMalloc batch staging", err))
      return false;
    // One mask slot per token in the chunk, device only: `batch_indexer` writes this in place on
    // the same stream, so the mask never crosses the bus. When attention will read the compacted
    // gather list (flash kernel + index_topk <= kAdmCap, both fixed for V4.1) the byte mask is
    // consumed INSIDE idx_topk_mask by compact_row and never read again, so under
    // AFF_DENSE_ARENA_ALIAS=1 the dense mask allocation is skipped altogether. Otherwise it stays
    // the full plane.
    const bool flash_ok = a_dt_ == KvDtype::FP8R && a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u;
    b_allow_dense_ = !(flash_ok && index_topk && index_topk <= kAdmCap);
    if (a_maxcomp_ && (!alias_on || b_allow_dense_)) {
      const size_t row = (size_t)a_maxcomp_ * sizeof(float);
      const size_t budget = indexer_score_budget_bytes();
      const uint32_t tile = b_allow_dense_ ? nb
                          : (uint32_t)std::min<uint64_t>(nb, std::max<uint64_t>(1, budget / row));
      if (!hip_try(hipMalloc(&D.b_allow, (size_t)tile * a_maxcomp_), "hipMalloc batch masks", err))
        return false;
      D.b_allow_rows = tile;
    }
    if (alias_on) {
      D.b_head = D.b_u;
    } else {
      if (!hip_try(hipMalloc(&D.b_head, (size_t)vocab * kNarrowTok * sizeof(float)), "block head",
                   err))
        return false;
      AFF_HIP_CHECK(hipMemset(D.b_head, 0, (size_t)vocab * kNarrowTok * sizeof(float)));
    }
    if (!hip_try(hipHostMalloc(&D.h_hids, (size_t)kNarrowTok * sizeof(uint32_t),
                               hipHostMallocDefault), "block ids staging", err))
      return false;
    if (!hip_try(hipHostMalloc(&D.h_pen, (size_t)(2u * kPenaltyCap) * sizeof(uint32_t),
                               hipHostMallocDefault), "block pen staging", err))
      return false;
    if (!hip_try(hipEventCreateWithFlags(&D.ev_amx, hipEventDisableTiming), "argmax event", err))
      return false;
  }
  // The chunk's block is the largest thing that ever crosses between the cards.
  const bool tp_grew = tp_grow(&impl_->tp, (size_t)n_embd * nb, err);
  aff_invalidate_tls_device();
  if (!tp_grew) return false;
  b_cap_ = nb;
  b_mid_ = mid_tp;
  b_embd_ = n_embd;
  b_hc_ = n_hc;
  b_nq_ = (size_t)nq;
  b_vocab_ = vocab;
  if (alias_on) {
    for (size_t d = 0; d < R; ++d) {
      AFF_HIP_CHECK(aff_set_device_force(impl_->dev[d].id));
      if (!q_slot(d, 6144u)) {
        if (err) *err = "hipMalloc q_slot";
        return false;
      }
    }
  }
  return true;
}

static size_t compute_qtm_narrow_guard(size_t nq, uint32_t u_cap, uint32_t vocab, bool u_in_qtm) {
  const size_t qtm_bf16 = align256(nq * kNarrowTok * sizeof(uint16_t));
  const size_t qtm_q8 =
      align256(nq * kNarrowTok) + align256((nq / 32u) * kNarrowTok * sizeof(float));
  const size_t qtm_live = std::max(qtm_bf16, qtm_q8);
  const size_t u_part = u_in_qtm
      ? std::max<size_t>((size_t)u_cap * kNarrowTok * sizeof(float),
                         (size_t)vocab * kNarrowTok * sizeof(float))
      : 0u;
  return align256(std::max(qtm_live, u_part));
}

void DenseGpu::moe_ext_arenas(size_t rank, void** bydn_ptr, size_t* bydn_bytes, void** ba8_ptr,
                              size_t* ba8_bytes, void** ba8_narrow_ptr,
                              size_t* ba8_narrow_bytes) const {
  if (bydn_ptr) *bydn_ptr = nullptr;
  if (bydn_bytes) *bydn_bytes = 0;
  if (ba8_ptr) *ba8_ptr = nullptr;
  if (ba8_bytes) *ba8_bytes = 0;
  if (ba8_narrow_ptr) *ba8_narrow_ptr = nullptr;
  if (ba8_narrow_bytes) *ba8_narrow_bytes = 0;
  if (!moe_cross_alias_enabled() || !impl_ || rank >= impl_->dev.size() || !b_cap_) return;
  const Impl::Dev& D = impl_->dev[rank];
  const size_t bq_bytes = D.b_q_floats * sizeof(float);
  constexpr size_t kShexpKeep = 4u << 20;
  if (D.b_q && bq_bytes > kShexpKeep) {
    if (bydn_ptr) *bydn_ptr = reinterpret_cast<uint8_t*>(D.b_q) + kShexpKeep;
    if (bydn_bytes) *bydn_bytes = bq_bytes - kShexpKeep;
  }
  const size_t u_res = align256(std::max<size_t>((size_t)b_u_cap_ * b_cap_ * sizeof(float),
                                                 (size_t)b_vocab_ * kNarrowTok * sizeof(float)));
  if (D.b_qtm && D.b_qtm_bytes > u_res) {
    if (ba8_ptr) *ba8_ptr = reinterpret_cast<uint8_t*>(D.b_qtm) + u_res;
    if (ba8_bytes) *ba8_bytes = D.b_qtm_bytes - u_res;
  }
  const size_t u_narrow = compute_qtm_narrow_guard(
      b_nq_, b_u_cap_, b_vocab_, D.b_u == reinterpret_cast<float*>(D.b_qtm));
  if (D.b_qtm && D.b_qtm_bytes > u_narrow) {
    if (ba8_narrow_ptr) *ba8_narrow_ptr = reinterpret_cast<uint8_t*>(D.b_qtm) + u_narrow;
    if (ba8_narrow_bytes) *ba8_narrow_bytes = std::min<size_t>(D.b_qtm_bytes - u_narrow, 4u << 20);
  }
}

void DenseGpu::moe_pref_arena(size_t rank, void** ptr, size_t* bytes) const {
  if (ptr) *ptr = nullptr;
  if (bytes) *bytes = 0;
  if (!impl_ || rank >= impl_->dev.size() || !b_cap_) return;
  const Impl::Dev& D = impl_->dev[rank];
  if (b_live_ > kNarrowTok && D.b_y && D.b_y_bytes &&
      (vram_loan_by_reclaimed_ || loan_range_clear(D.b_y_loan_lo, D.b_y_loan_hi, D.b_y_reclaimed_hi)) &&
      (overlap_shexp_mode() != 1u)) {
    if (ptr) *ptr = D.b_y;
    if (bytes) *bytes = D.b_y_bytes;
  }
}

void DenseGpu::vit_scratch_view(void** ptr, size_t* bytes, size_t min_bytes) {
  if (ptr) *ptr = nullptr;
  if (bytes) *bytes = 0;
  if (!impl_ || impl_->dev.empty() || !b_cap_ || !b_nq_) return;
  Impl::Dev& D = impl_->dev[0];
  if (!D.b_q) return;
  const size_t full_bq = (size_t)b_nq_ * b_cap_ * sizeof(float);
  if (!vram_loan_reclaimed_) {
    if (prefill_reclaim_range_cb_) {
      const size_t usable_bq = D.b_q_floats ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u))
                                            : (full_bq & ~size_t(255u));
      const size_t req = (min_bytes > 0u) ? min_bytes : full_bq;
      const size_t span =
          (req >= usable_bq) ? usable_bq : std::min(usable_bq, align256(req + loan_tail_pad()));
      if (D.b_q_loan_hi > D.b_q_loan_lo && span > D.b_q_loan_lo && span > D.b_q_reclaimed_hi) {
        const VramLoanRange range0 = {D.b_q, span};
        const VramLoanRange* const ptr0 = &range0;
        const size_t cnt0 = 1u;
        prefill_reclaim_range_cb_(prefill_reclaim_range_ctx_, 1u, &ptr0, &cnt0);
        D.b_q_reclaimed_hi = std::max(D.b_q_reclaimed_hi, span);
        if (D.is_bq_alias(D.i_q8) &&
            span > (size_t)(reinterpret_cast<const uint8_t*>(D.i_q8) -
                            reinterpret_cast<const uint8_t*>(D.b_q))) {
          D.i_tok_view = 0u;
          if (!D.i_dec_mode) D.b_q_i_tail_off = 0u;
        }
      }
    } else {
      reclaim_vram_loan_for_prefill();
    }
  }
  sync_devices();
  if (ptr) *ptr = D.b_q;
  if (bytes) *bytes = full_bq;
}

// Everything the DSpark draft allocates, in one place and once, after batch_init and before static
// placement — the same rule every other dense allocation here follows, because placement decides
// how many expert shards fit by asking the driver what is free.
//
// Nothing here scales with the prefill chunk. A draft is `block` tokens and a verify pass is
// `block + 1`, both under kNarrowTok, so every plane is kNarrowTok columns wide: the vocabulary
// head's would be 634 MB a card at a prompt chunk's width and is 8.3 MB at this one.
bool DenseGpu::draft_init(uint32_t n_embd, uint32_t tap_in, uint32_t vocab, uint32_t markov_rank,
                          std::string* err) {
  if (!impl_ || impl_->dev.empty()) { if (err) *err = "no device"; return false; }
  if (!b_cap_) { if (err) *err = "batch_init must run first"; return false; }
  if (!vocab || !tap_in || !n_embd) { if (err) *err = "draft shapes are zero"; return false; }
  invalidate_draft_graphs();
  (void)markov_rank;
  const bool dx_alias_bq = alias_bdx_enabled() && dense_arena_alias_v2_enabled();
  const size_t R = impl_->dev.size();
  const size_t chunk = ((vocab + R - 1u) / R + kRowAlign - 1u) / kRowAlign * kRowAlign;
  const size_t max_nr = std::min<size_t>(vocab, chunk);
  uint64_t bytes = 0;
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    std::vector<RuntimeAllocItem> items;
    if (dx_alias_bq && D.b_q && D.b_q_floats >= (size_t)tap_in * kNarrowTok) {
      D.b_dx = D.b_q;
    } else {
      const size_t dx_b = (size_t)tap_in * kNarrowTok * sizeof(float);
      items.push_back({reinterpret_cast<void**>(&D.b_dx), dx_b, true});
      bytes += dx_b;
    }
    const size_t dm_b = (size_t)n_embd * kNarrowTok * sizeof(float);
    items.push_back({reinterpret_cast<void**>(&D.b_dm), dm_b, true});
    bytes += dm_b;
    items.push_back({reinterpret_cast<void**>(&D.b_mbest), (size_t)kNarrowTok * sizeof(uint64_t), true});
    items.push_back({reinterpret_cast<void**>(&D.b_mpeer), (kMaxRanks - 1) * sizeof(uint64_t), false});
    items.push_back({reinterpret_cast<void**>(&D.b_ids),
                     (size_t)(2u * kNarrowTok + 4u) * sizeof(uint32_t), false});
    const uint32_t mw1_cap = std::max<uint32_t>(markov_rank, 1024u);
    items.push_back({reinterpret_cast<void**>(&D.b_noise_bf16),
                     (size_t)n_embd * sizeof(uint16_t), false});
    items.push_back({reinterpret_cast<void**>(&D.b_mw1_row),
                     (size_t)mw1_cap * sizeof(uint16_t), false});
    if (max_nr) {
      items.push_back({reinterpret_cast<void**>(&D.mk_w2_norm), max_nr * sizeof(float), false});
    }
    if (!runtime_slab_alloc(D, items.data(), items.size(), "draft runtime slab", err))
      return false;
    D.b_noise_embd = n_embd;
    D.b_noise_tok = 0xFFFFFFFFu;
    D.b_mw1_cap = mw1_cap;
    D.mk_w2_src = nullptr;
    D.mk_w2_rows = 0;
    D.mk_w2_rank = 0;
    D.mk_w2_norm_cap = (uint32_t)max_nr;
    if (R > 1u) {
      const bool p2p_fg_ok = aff_fast_memset_p2p_enabled() && all_ranks_p2p_ok(impl_->dev);
      if (!p2p_fg_slab_alloc_dev(D, d == 0u, /*need_mk=*/true, p2p_fg_ok, p2p_fg_ok,
                                 p2p_fg_ok ? nullptr : err)) {
        if (!p2p_fg_ok) return false;
        (void)hipGetLastError();
        if (!p2p_fg_slab_alloc_dev(D, d == 0u, /*need_mk=*/true, false, false, err)) return false;
      }
    }
    if (!hip_try(hipHostMalloc(&D.h_ids, (size_t)(2u * kNarrowTok + 4u) * sizeof(uint32_t),
                               hipHostMallocDefault), "markov ids readback", err))
      return false;
    D.b_conf = reinterpret_cast<float*>(D.b_ids + kNarrowTok + 4u);
    D.h_conf = reinterpret_cast<float*>(D.h_ids + kNarrowTok + 4u);
    for (hipEvent_t& e : D.ev_mk)
      if (!hip_try(hipEventCreateWithFlags(&e, hipEventDisableTiming), "markov event", err))
        return false;
    // Four bytes a slot, so the depth is the ring's maximum whatever the budget says.
    if (!D.tok.fit(sizeof(uint32_t), kRingCountBudget, D.id)) {
      if (err) *err = "markov token ring";
      return false;
    }
  }
  // b_head, b_amx and b_vocab_ are batch_init's — the draft writes the target's plane.
  if (vocab > b_vocab_) { if (err) *err = "draft vocab exceeds the block head"; return false; }
  b_tapin_ = tap_in;
  aff::ui::err("draft arena: %.1f MiB/card\n", (double)bytes / 1048576.0);
  return true;
}

// Everything the compressor and the indexer would otherwise allocate on FIRST USE, taken here at
// final size. Not only to keep allocations out of the middle of a token: `StaticPlacement` decides
// how many expert shards fit from `hipMemGetInfo` and a fixed reserve, so anything allocated after
// it is invisible to that decision. At an 8K cache the stragglers fit inside the reserve; at 1M the
// indexer's key cache and score plane alone are 2.56 GiB and the run dies with an out-of-memory
// surfacing at whatever kernel calls hipGetLastError first, nowhere near the allocation.
//
// Every helper below is capacity-guarded and idempotent, so calling them here with the widest
// arguments the run can present makes every later call a no-op rather than a resize.
namespace {
struct HistResetJob {
  uint32_t slot = 0;
  uint32_t layer = 0;
  uint32_t width = 0;
  uint32_t idx_width = 0;
};
}  // namespace

bool DenseGpu::ensure_by(uint32_t need_rows, std::string* err) {
  HipDeviceGuard dev_guard;
  const uint32_t nb = b_cap_ ? b_cap_ : b_nb_;
  if (!nb) return false;
  if (need_rows <= b_y_cap_) return true;
  for (const Impl::Dev& D : impl_->dev) {
    if (D.b_y_loan_hi > D.b_y_loan_lo) {
      if (err) *err = "cannot reallocate b_y while vram_loan range is active";
      return false;
    }
  }
  reclaim_vram_loan_for_prefill();
  if (!impl_->draft_graphs.empty() || impl_->capture_active) invalidate_draft_graphs();
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    AFF_BLOCK_AT(aff::BlockSite::ArenaGrow, AFF_HIP_CHECK(hipStreamSynchronize(D.stream)));
    float* p = nullptr;
    if (!hip_try(hipMalloc(&p, (size_t)need_rows * nb * sizeof(float)), "hipMalloc batch y", err))
      return false;
    const bool emb_was_y = (D.b_emb && D.b_emb == D.b_y);
    const bool fsplit_was_y = (D.fsplit.o && D.fsplit.o == D.b_y);
    const bool ibsc_was_y = (D.i_bsc && D.i_bsc == D.b_y);
    if (D.b_y) (void)hipFree(D.b_y);
    D.b_y = p;
    D.b_y_bytes = (size_t)need_rows * nb * sizeof(float);
    if (emb_was_y) D.b_emb = p;
    if (fsplit_was_y) D.fsplit.o = p;
    if (ibsc_was_y) {
      D.i_bsc = p;
      const size_t bc = cand_blocks_cap_ ? cand_blocks_cap_ : 1u;
      D.i_bsc_rows = (uint32_t)std::min<size_t>(nb, ((size_t)need_rows * nb) / bc);
    }
  }
  b_y_cap_ = need_rows;
  return true;
}

bool DenseGpu::ensure_b_kv(uint32_t width, std::string* err) {
  HipDeviceGuard dev_guard;
  const uint32_t nb = b_cap_ ? b_cap_ : b_nb_;
  if (!nb || !width) return false;
  if (width <= b_kv_width_ &&
      std::all_of(impl_->dev.begin(), impl_->dev.end(), [](const Impl::Dev& D) { return D.b_kv != nullptr; }))
    return true;
  if (!impl_->draft_graphs.empty() || impl_->capture_active) invalidate_draft_graphs();
  const uint32_t new_w = std::max(width, b_kv_width_);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (D.b_kv && width <= b_kv_width_) continue;
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    if (D.b_kv) {
      AFF_HIP_CHECK(hipDeviceSynchronize());
      (void)hipFree(D.b_kv);
      D.b_kv = nullptr;
    }
    if (!hip_try(hipMalloc(&D.b_kv, (size_t)new_w * nb * sizeof(float)), "hipMalloc batch kv", err))
      return false;
    AFF_HIP_CHECK(hipMemset(D.b_kv, 0, (size_t)new_w * nb * sizeof(float)));
  }
  b_kv_width_ = new_w;
  return true;
}

bool DenseGpu::ensure_btm(uint32_t need_rows, std::string* err) {
  HipDeviceGuard dev_guard;
  const uint32_t nb = b_cap_ ? b_cap_ : b_nb_;
  if (!nb) return false;
  if (!need_rows || need_rows <= b_tm_cap_) return true;
  if (!impl_->draft_graphs.empty() || impl_->capture_active) invalidate_draft_graphs();
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    AFF_BLOCK_AT(aff::BlockSite::ArenaGrow, AFF_HIP_CHECK(hipStreamSynchronize(D.stream)));
    float* dp = nullptr;
    if (!hip_try(hipMalloc(&dp, (size_t)need_rows * nb * sizeof(float)), "hipMalloc batch tm", err))
      return false;
    float* hp = nullptr;
    if (!hip_try(hipHostMalloc(&hp, (size_t)need_rows * nb * sizeof(float), hipHostMallocDefault),
                 "hipHostMalloc batch staging", err)) {
      (void)hipFree(dp);
      return false;
    }
    if (D.b_tm) (void)hipFree(D.b_tm);
    if (D.h_tm) (void)hipHostFree(D.h_tm);
    D.b_tm = dp;
    D.h_tm = hp;
  }
  b_tm_cap_ = need_rows;
  return true;
}

bool DenseGpu::reserve_runtime(uint32_t n_layer, const uint32_t* ratios, uint32_t width,
                               uint32_t idx_dim, uint32_t idx_heads, std::string* err,
                               const uint8_t* key_layers, uint32_t cand_block,
                               uint32_t cand_topk_blocks) {
  if (!impl_ || impl_->dev.empty()) { if (err) *err = "no device"; return false; }
  if (!attn_ok_) { if (err) *err = "attn_init must run first"; return false; }
  if (!ratios) { if (err) *err = "no per-layer ratios"; return false; }
  const bool v41 = (key_layers != nullptr);
  bool need_csc = !v41;
  if (v41) {
    for (uint32_t l = 0; l < n_layer; ++l)
      if (key_layers[l] && ratios[l] > 1u) { need_csc = true; break; }
  }
  if (b_cap_) {
    uint32_t need_y = b_y_cap_;
    if (idx_heads) need_y = std::max(need_y, idx_heads * idx_dim);
    for (uint32_t l = 0; l < n_layer; ++l) {
      const uint32_t r = ratios[l];
      if (!r || (v41 && !key_layers[l])) continue;
      const uint32_t cw = comp_width(r, width);
      const uint32_t iw = (!v41 && r == 4u) ? comp_width(r, idx_dim) : 0u;
      const uint32_t cmult = (!v41 || r > 1u) ? 2u : 1u;
      need_y = std::max(need_y, cmult * cw + (iw ? 2u * iw : 0u));
    }
    if (!ensure_by(need_y, err)) return false;
  }
  // b_cap_ is 0 when prefill batching is off; cover the widest compressor group too so decode
  // compress_one never frees and reallocates c_kv/c_sc/ci_kv/ci_sc/c_lat/ci_ky mid-run.
  uint32_t max_ratio = 1u;
  for (uint32_t l = 0; l < n_layer; ++l)
    if (!v41 || key_layers[l]) max_ratio = std::max(max_ratio, ratios[l]);
  const uint32_t cap = std::max<uint32_t>(b_cap_ ? b_cap_ : 1u, max_ratio);
  struct SlotGuard {
    uint32_t& s;
    uint32_t saved;
    ~SlotGuard() { s = saved; }
  } slot_guard{slot_, slot_};
  const size_t R = impl_->dev.size();
  const bool p2p_fg_ok =
      (R > 1u) && aff_fast_memset_p2p_enabled() && all_ranks_p2p_ok(impl_->dev);
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    std::vector<RuntimeAllocItem> rt_items;
    std::vector<HistResetJob> hist_resets;
    for (uint32_t s = 0; s < n_slots_; ++s) {
      slot_ = s;
      for (uint32_t l = 0; l < n_layer; ++l) {
        const uint32_t r = ratios[l];
        if (!r) continue;                       // ratio 0 compresses nothing and allocates nothing
        if (v41 && !key_layers[l]) continue;    // V4.1 non-kv-source layers never compress
        // The index COMPRESSOR exists on the ratio-4 layers alone — the same rule batch_compress
        // applies when it derives `has_idx` from whether the caller bound idx_comp_wkv/wgate. The
        // KEY CACHE is a separate question on V4.1, where `key_layers` names the kv sources; without
        // it those layers would take the early return below on their first real call and never get
        // one. Null means V4, where owning a ring and owning keys are the same thing.
        const bool keys = v41 ? (key_layers[l] != 0) : false;
        const uint32_t iw = (!v41 && r == 4u) ? comp_width(r, idx_dim) : 0u;
        if (!compress_grow(&D, l, r, comp_width(r, width), iw, keys, &rt_items, &hist_resets)) {
          if (err) *err = "compressor state for layer " + std::to_string(l);
          return false;
        }
        if (s == 0u) {
          if (!D.c_norm[l])
            rt_items.push_back({reinterpret_cast<void**>(&D.c_norm[l]),
                                (size_t)width * sizeof(float), false});
          if ((keys || iw) && !D.ci_norm[l])
            rt_items.push_back({reinterpret_cast<void**>(&D.ci_norm[l]),
                                (size_t)idx_dim * sizeof(float), false});
        }
      }
    }
    slot_ = slot_guard.saved;
    // The compressor's per-chunk projection arena. batch_compress sizes this from b_nb_, THIS
    // chunk's token count, which is never more than b_cap_.
    if (!ensure_comp_scratch(D, cap, width, idx_dim, need_csc, !v41, 0u, err)) return false;
    if (idx_heads && !idx_grow(&D, cap, idx_heads, idx_dim, &rt_items)) {
      if (err) *err = "indexer query and score planes";
      return false;
    }
    // ---- V4.1's candidate blocks ---------------------------------------------------------------
    //
    // Sized here for the same reason everything else in this function is: it is a function of the
    // cache CAPACITY, and anything allocated after StaticPlacement is invisible to the decision it
    // makes about how many expert shards fit. One byte a block a token — at the shipped block of 8
    // that is an eighth of what the admission mask beside it costs.
    const bool v2_alias = dense_arena_alias_enabled() && dense_arena_alias_v2_enabled();
    const size_t by_bytes = (b_cap_ && D.b_y) ? ((size_t)b_y_cap_ * b_cap_ * sizeof(float)) : 0u;
    const size_t by_avail =
        (D.b_y_loan_hi > D.b_y_loan_lo) ? std::min(by_bytes, D.b_y_loan_lo) : by_bytes;
    if (cand_block) {
      cand_block_ = cand_block;
      cand_blocks_cap_ = (a_maxcomp_ + cand_block - 1u) / cand_block;
      const size_t bc = cand_blocks_cap_ ? cand_blocks_cap_ : 1u;
      const bool use_gather_cand = idx_cand_gather_enabled() && cand_topk_blocks > 0u &&
                                   idx_cand_blocks_fit_u16(cand_blocks_cap_) &&
                                   (uint64_t)cand_topk_blocks * cand_block <= a_maxcomp_;
      cand_topk_cap_ = use_gather_cand ? cand_topk_blocks : 0u;
      const size_t bsc_min_bytes = (size_t)i_tile_ * bc * sizeof(float);
      if (v2_alias && D.b_y && by_avail >= bsc_min_bytes) {
        D.i_bsc = D.b_y;
        D.i_bsc_rows = (uint32_t)std::min<size_t>(b_cap_, by_avail / (bc * sizeof(float)));
      } else {
        rt_items.push_back({reinterpret_cast<void**>(&D.i_bsc), bsc_min_bytes, false});
        D.i_bsc_rows = i_tile_;
      }
      if (use_gather_cand) {
        rt_items.push_back({reinterpret_cast<void**>(&D.a_cand_ids),
                            (size_t)cand_topk_cap_ * sizeof(uint16_t), false});
        rt_items.push_back({reinterpret_cast<void**>(&D.a_cand_n), sizeof(uint32_t), false});
        if (b_cap_) {
          const size_t cand_ids_b = (size_t)b_cap_ * cand_topk_cap_ * sizeof(uint16_t);
          rt_items.push_back({reinterpret_cast<void**>(&D.b_cand_ids), cand_ids_b, false});
          D.b_cand_ids_bytes = cand_ids_b;
          rt_items.push_back({reinterpret_cast<void**>(&D.b_cand_n),
                              (size_t)b_cap_ * sizeof(uint32_t), false});
        }
      } else {
        rt_items.push_back({reinterpret_cast<void**>(&D.a_cand), bc, false});
        if (b_cap_)
          rt_items.push_back({reinterpret_cast<void**>(&D.b_cand), (size_t)b_cap_ * bc, false});
      }
    }
    // The flash key split. kSplitTok is the launch size above which the natural grid already fills
    // the device, so the arena never has to hold a prefill chunk.
    if (a_width_ == kFlashWidth && !D.fsplit.o) {
      const uint32_t kSplitTok = (flash_tok_cap16_enabled() || flash_split_v2_enabled()) ? 16u : 8u;
      constexpr uint32_t kSplitSlots = 32;
      uint64_t mlb = 0;
      const uint64_t ob = flash_split_bytes(kSplitTok, a_hpr_, kSplitSlots, &mlb);
      if (v2_alias && D.b_y && by_avail >= ob) {
        D.fsplit.o = D.b_y;
      } else {
        rt_items.push_back({reinterpret_cast<void**>(&D.fsplit.o), ob, false});
      }
      rt_items.push_back({reinterpret_cast<void**>(&D.fsplit.ml), mlb, false});
      D.fsplit.tok_cap = kSplitTok;
      D.fsplit.slots = kSplitSlots;
    }
    if (!D.topk.hist) {
      const uint32_t kTopkTok = idx_topk_v2_enabled() ? 16u : 8u;
      uint64_t sb = 0, tb = 0;
      const uint64_t hb = idx_topk_scratch_bytes(kTopkTok, &sb, &tb);
      rt_items.push_back({reinterpret_cast<void**>(&D.topk.hist), hb, true});
      rt_items.push_back({reinterpret_cast<void**>(&D.topk.state), sb, true});
      rt_items.push_back({reinterpret_cast<void**>(&D.topk.tie), tb, true});
      D.topk.tok_cap = kTopkTok;
    }
    // The admitted-row lists. kAdmCap is the largest index_topk this path will serve; above it the
    // top-k keeps the mask and attention keeps walking every row, which is correct and slow rather
    // than wrong. 512 is what this model asks for.
    if (!D.a_adm) {
      const size_t badm_b = (size_t)cap * kAdmCap * sizeof(uint32_t);
      rt_items.push_back({reinterpret_cast<void**>(&D.a_adm),
                          (size_t)kAdmCap * sizeof(uint32_t), false});
      rt_items.push_back({reinterpret_cast<void**>(&D.a_admn), sizeof(uint32_t), true});
      rt_items.push_back({reinterpret_cast<void**>(&D.b_adm), badm_b, false});
      D.b_adm_bytes = badm_b;
      rt_items.push_back({reinterpret_cast<void**>(&D.b_admn),
                          (size_t)cap * sizeof(uint32_t), true});
    }
    if (impl_->dev.size() >= 2u && b_cap_ > 0u && n_router_ > 0u && vram_loan_enabled() &&
        loan_extra_ranges_enabled() && !D.m_ring) {
      bool need_mirror = false;
      for (uint32_t rh = 0u; rh < n_router_; ++rh) {
        const size_t owner = router_rank0_only_enabled() ? impl_->router_owner_for((int32_t)rh) : 0u;
        if (d != owner) { need_mirror = true; break; }
      }
      if (need_mirror) {
        const size_t need_stride =
            std::max(impl_->route_slot_stride, router_back_bytes(b_cap_, 8u));
        const size_t ring_bytes = need_stride * Impl::Dev::kRouteSlots;
        if (!hip_try(hipMalloc(&D.m_ring, ring_bytes), "route mirror ring", err)) return false;
        D.m_ring_bytes = ring_bytes;
        if (!D.m_ring_dec) {
          const size_t dec_bytes = Impl::Dev::kRouteDecSlotStride * Impl::Dev::kRouteSlots;
          if (!hip_try(hipMalloc(&D.m_ring_dec, dec_bytes), "route decode mirror ring", err))
            return false;
        }
        impl_->route_slot_stride = need_stride;
      }
    }
    if (p2p_fg_ok) {
      const size_t flag_bytes =
          (size_t)kMaxRanks * Impl::Dev::kRouteSlots * sizeof(unsigned long long);
      if (!D.route_prod_seq) {
        rt_items.push_back({reinterpret_cast<void**>(&D.route_prod_seq), flag_bytes, true});
      }
      if (!D.route_cons_seq) {
        rt_items.push_back({reinterpret_cast<void**>(&D.route_cons_seq), flag_bytes, true});
      }
      if (!p2p_fg_slab_alloc_dev(D, d == 0u, /*need_mk=*/false, /*need_route=*/true,
                                 /*need_head=*/true, nullptr)) {
        (void)hipGetLastError();
      }
    }
    if (!runtime_slab_alloc(D, rt_items.data(), rt_items.size(), "runtime slab", err))
      return false;
    for (const HistResetJob& hj : hist_resets) {
      const uint32_t hist = comp_hist(D.c_ratio[hj.layer]);
      compressor_hist_reset_hip(D.c_hkv_s[hj.slot][hj.layer], D.c_hsc_s[hj.slot][hj.layer],
                                hj.width, hist, D.stream);
      if (hj.idx_width) {
        compressor_hist_reset_hip(D.ci_hkv_s[hj.slot][hj.layer], D.ci_hsc_s[hj.slot][hj.layer],
                                  hj.idx_width, hist, D.stream);
      }
    }
  }
  return true;
}

// The routed-expert dispatch runs on BOTH cards and leaves whichever it touched last current, so
// every batch entry point makes its own card current before it launches. A kernel issued on a
// stream that belongs to a different device than the current one fails with "invalid resource
// handle" at the launch — which reads like a corrupt pointer and is not one.
void DenseGpu::batch_gemm_ent(size_t r, int32_t h, const float* x, float* y, uint64_t rows,
                              uint64_t cols, const char* aff_file, uint32_t aff_line) {
  const Entry& e = ent_[h];
  // The bf16 kernel, which dequants E4M3 through an LDS LUT and therefore reads ROWS. For an
  // allowlisted tensor this is only reachable when `q8_ok` refuses — cols % 128, which none of them
  // has — so it is a guard rather than a path.
  if (e.sh[r].ps) {
    aff::ui::fatal("dense-gpu: the bf16 batched GEMM got preshuffled %llux%llu (shard %llux%llu"
                 ", quant %u, nb %u)\n", (unsigned long long)e.rows, (unsigned long long)e.cols,
                 (unsigned long long)e.sh[r].nrows, (unsigned long long)e.sh[r].ncols, e.quant,
                 b_nb_);
    std::abort();
  }
  batch_gemm_hip(e.quant, e.sh[r].data, e.sh[r].scales, x, y, (uint32_t)rows, (uint32_t)cols,
                 b_nb_, impl_->dev[r].stream, aff_file, aff_line);
}

// ---- W8A8 for the dense prefill GEMMs ----------------------------------------------------------
//
// The bf16 path reads the E4M3 weight and converts it through an LDS lookup table before
// multiplying, so it runs the matrix core at bf16 rate on operands that are already fp8. Feeding the
// core fp8 directly is worth roughly a factor of two on every dense GEMM here.
//
// The activation costs one pass — [dim][nb] f32 -> [nb][dim] E4M3, a scale per (token, 128 columns)
// — which is small against a GEMM and is paid ONCE per activation rather than once per GEMM. That is
// why the caller places this call instead of the GEMM wrapper doing it for itself.
//
// `dim % 128` is a precondition, not a preference: the scale block is 128 wide and the GEMM's fold
// at the end of its K loop assumes a whole one.
bool DenseGpu::q_slot(size_t r, uint32_t dim) {
  Impl::Dev& D = impl_->dev[r];
  if (dim % 128u) return false;
  if (D.q_cap < dim) {
    if (D.q8_loan_hi > D.q8_loan_lo && !vram_loan_reclaimed_) {
      if (b_nb_ <= kNarrowTok) return false;
      reclaim_vram_loan_for_prefill();
    }
    if (!impl_->draft_graphs.empty()) invalidate_draft_graphs();
    norm_q8_invalidate(D.id, D.b_norm);
    D.q8_src = nullptr;
    D.clear_q8_tail();
    for (void** p : {(void**)&D.q8, (void**)&D.qs}) if (*p) { (void)hipFree(*p); *p = nullptr; }
    D.q8_bytes = 0u;
    D.q8_loan_lo = 0u;
    D.q8_loan_hi = 0u;
    D.q8_reclaimed_hi = 0u;
    const size_t q8_b = (size_t)b_cap_ * dim;
    if (hipMalloc(&D.q8, q8_b) != hipSuccess) return false;
    if (hipMalloc(&D.qs, (size_t)b_cap_ * (dim / 128u) * sizeof(float)) != hipSuccess) return false;
    D.q_cap = dim;
    D.q8_bytes = q8_b;
  }
  D.q_dim = dim;
  return true;
}

bool DenseGpu::quant_act_tail(size_t r, uint32_t dim, uint32_t col_stride, uint8_t** q8_out,
                              float** qs_out) {
  if (!q8_out || !qs_out || !dim || (dim % 128u) != 0u) return false;
  Impl::Dev& D = impl_->dev[r];
  if (!D.q8 || !D.qs || !b_norm_rows_ || (b_norm_rows_ % 128u) != 0u) return false;
  if (D.q8_src != D.b_norm || D.q_dim != b_norm_rows_) return false;
  const size_t q8_off = (size_t)b_nb_ * b_norm_rows_;
  const size_t qs_off = (size_t)b_nb_ * (b_norm_rows_ / 128u);
  if (q8_off + (size_t)col_stride * dim > (size_t)b_cap_ * D.q_cap) return false;
  if (qs_off + (size_t)col_stride * (dim / 128u) > (size_t)b_cap_ * (D.q_cap / 128u))
    return false;
  if (!loan_range_clear(D.q8_loan_lo, D.q8_loan_hi, D.q8_reclaimed_hi,
                        q8_off + (size_t)col_stride * dim))
    return false;
  D.clear_q8_tail();
  *q8_out = D.q8 + q8_off;
  *qs_out = D.qs + qs_off;
  return true;
}

bool DenseGpu::q_slot_sw(size_t r, uint32_t dim) {
  Impl::Dev& D = impl_->dev[r];
  if (dim % 128u) return false;
  if (D.q_sw_cap < dim) {
    if (!impl_->draft_graphs.empty()) invalidate_draft_graphs();
    for (void** p : {(void**)&D.q8_sw, (void**)&D.qs_sw}) if (*p) { (void)hipFree(*p); *p = nullptr; }
    if (hipMalloc(&D.q8_sw, (size_t)kNarrowTok * dim) != hipSuccess) return false;
    if (hipMalloc(&D.qs_sw, (size_t)kNarrowTok * (dim / 128u) * sizeof(float)) != hipSuccess)
      return false;
    D.q_sw_cap = dim;
  }
  return true;
}

bool DenseGpu::quant_act(size_t r, const float* src, uint32_t dim) {
  if (!q_slot(r, dim)) return false;
  Impl::Dev& D = impl_->dev[r];
  // Already there: hc_pre quantises `norm` in the kernel that writes it. `q8_src` is cleared by
  // every other path that overwrites the slot, so this can only match the plane actually in it.
  if (D.q8_src == src && D.q_dim == dim) {
    D.q8_act = D.q8; D.qs_act = D.qs; D.q_active_dim = dim;
    return true;
  }
  if (b_nb_ <= kNarrowTok) D.check_q8_loan_write("quant_act(q8)", r, D.q8, (size_t)b_nb_ * dim);
  // Note: b_nb_ (not b_live_) is required here because batch_quant_fp8_hip uses nb as the row
  // stride of dim-major `src`, and downstream gemm/norm_q8_lookup consume full nb-strided rows.
  D.clear_q8_tail();
  batch_quant_fp8_hip(src, D.q8, D.qs, dim, b_nb_, 0, D.stream);
  D.q8_src = src;
  D.q8_act = D.q8; D.qs_act = D.qs; D.q_active_dim = dim;
  if (src == D.b_norm) norm_q8_publish(D.id, D.b_norm, D.q8, D.qs, dim, b_nb_);
  else                 norm_q8_invalidate(D.id, D.b_norm);
  return true;
}

bool DenseGpu::quant_act_swiglu(size_t r, const float* g, const float* u, uint32_t dim,
                                float limit) {
  Impl::Dev& D = impl_->dev[r];
  if (b_nb_ <= kNarrowTok && q_slot_sw(r, dim)) {
    batch_swiglu_quant_fp8_hip(g, u, D.q8_sw, D.qs_sw, dim, b_nb_, limit, D.stream);
    D.q8_act = D.q8_sw; D.qs_act = D.qs_sw; D.q_active_dim = dim;
    return true;
  }
  if ((dim % 128u) == 0u && D.b_q && D.b_q_floats) {
    const size_t q8_bytes = (size_t)b_nb_ * dim;
    const size_t qs_off = (q8_bytes + 15u) & ~size_t(15);
    const size_t need_bytes = qs_off + (size_t)b_nb_ * (dim / 128u) * sizeof(float);
    if (D.b_q_floats * sizeof(float) >= need_bytes && !D.overlaps_bq_loan(D.b_q, need_bytes)) {
      uint8_t* const q8_ptr = reinterpret_cast<uint8_t*>(D.b_q);
      float* const qs_ptr = reinterpret_cast<float*>(q8_ptr + qs_off);
      batch_swiglu_quant_fp8_hip(g, u, q8_ptr, qs_ptr, dim, b_nb_, limit, D.stream);
      D.q8_act = q8_ptr; D.qs_act = qs_ptr; D.q_active_dim = dim;
      return true;
    }
  }
  if (!q_slot(r, dim)) return false;
  if (b_nb_ <= kNarrowTok) {
    D.check_q8_loan_write("quant_act_swiglu(q8)", r, D.q8, (size_t)b_nb_ * dim);
  }
  batch_swiglu_quant_fp8_hip(g, u, D.q8, D.qs, dim, b_nb_, limit, D.stream);
  D.q8_src = nullptr;
  D.clear_q8_tail();
  norm_q8_invalidate(D.id, D.b_norm);
  D.q8_act = D.q8; D.qs_act = D.qs; D.q_active_dim = dim;
  return true;
}

// A GEMM against whatever quant_act() last put in the slot. `x_off` is a column window into it, for
// the grouped output projection; the row stride is the slot's own dim, not this GEMM's `cols`.
void DenseGpu::batch_gemm_ent_q8(size_t r, int32_t h, float* y, uint64_t rows, uint64_t cols,
                                 uint32_t x_off, uint32_t w_row_off, bool accum,
                                 const char* aff_file, uint32_t aff_line) {
  const Entry& e = ent_[h];
  Impl::Dev& D = impl_->dev[r];
  const uint8_t* const x8 = D.q8_act ? D.q8_act : D.q8;
  const float* const xs = D.qs_act ? D.qs_act : D.qs;
  const uint32_t xld = D.q_active_dim ? D.q_active_dim : D.q_dim;
  // w_row_off is nonzero only for the grouped output projection, whose eight groups share one
  // shard: the kernel needs it to reach both the weight rows and the right row of the scale plane.
  batch_gemm_fp8_hip((const uint8_t*)e.sh[r].data, e.sh[r].scales, x8, xs, y, (uint32_t)rows,
                     (uint32_t)cols, b_nb_, x_off, w_row_off, D.stream, e.sh[r].ps,
                     xld, xld / 128u, accum, 0u, aff_file, aff_line);
}

// True when this entry can go through the W8A8 path at all: E4M3 weights, and a K that is a whole
// number of scale blocks. Everything else keeps the bf16 kernel.
bool DenseGpu::q8_ok(int32_t h, uint64_t cols) const {
  return h >= 0 && (size_t)h < ent_.size() && ent_[h].quant == AFF_FP8_E4M3 && (cols % 128) == 0;
}

void DenseGpu::batch_stage_out(size_t r, const float* src_dm, uint32_t n, uint32_t off) {
  Impl::Dev& D = impl_->dev[r];
  AFF_HIP_CHECK(aff_set_device(D.id));
  batch_transpose_hip(src_dm, D.b_tm + (size_t)off * b_nb_, n, b_nb_, 1, D.stream);
  AFF_HIP_CHECK(hipMemcpyAsync(D.h_tm + (size_t)off * b_nb_, D.b_tm + (size_t)off * b_nb_,
                               (size_t)b_live_ * n * sizeof(float), hipMemcpyDeviceToHost,
                               D.stream));
}

bool DenseGpu::batch_begin(uint32_t n_live, uint32_t pos0, const float* emb, uint32_t n_embd,
                           uint32_t n_hc) {
  AFF_TRACE(20);
  if (!b_cap_ || !n_live || !emb) return false;
  aff_invalidate_tls_device();
  // A new chunk: whatever admissions the b_* buffers hold were written for a previous chunk's
  // token count and are garbage past it. batch_indexer re-arms this for its own layer.
  b_idx_layer_[slot_] = -1;
  b_cand_src_[slot_] = -1;
  b_cand_bypassed_[slot_] = false;
  b_kvn_pending_ = false;
  b_kvn_nb_ = 0;
  draft_seed_dm_in_by_ = false;
  b_idx_q_split_ = false;
  b_idx_q_live_ = 0;
  // The SAME function batch_init sized the arena with, deliberately. As a second copy of the
  // expression it drifted: a chunk asked for a stride larger than its own arena, was refused here,
  // and the caller quietly fell back to one token at a time — so prefill reported decode's rate,
  // because it WAS decode.
  const uint32_t nb = batch_round(n_live);
  if (nb > b_cap_) {
    // The arena was sized by the same function on a cap this chunk cannot exceed, so this is a bug
    // in one of the two rather than a configuration the caller can reach. The failure mode would be
    // a plausible-looking number rather than a crash, so say so.
    aff::ui::fatal("batch_begin: %u live -> stride %u exceeds the %u-token arena\n", n_live,
                 nb, b_cap_);
    std::abort();
  }
  if (nb > kNarrowTok) reclaim_vram_loan_for_prefill_n(nb);
  else release_vram_loan_for_decode();
  b_nb_ = nb; b_live_ = n_live; b_pos0_ = pos0;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  b_ar_pending_ = 0;
  pending_pf0_ = -1;
  pending_pf1_ = -1;
  const size_t live_bytes = (size_t)n_live * n_embd * sizeof(float);
  const size_t fit_bytes =
      (nb <= kNarrowTok) ? ((size_t)kNarrowTok * n_embd * sizeof(float)) : live_bytes;
  // Split SharedStageRing by phase (emb_dec_shared for decode/narrow <= kNarrowTok, emb_shared
  // for prefill) so one portable pinned copy serves all ranks without duplicate host memcpy.
  SharedStageRing& ring = (nb <= kNarrowTok) ? impl_->emb_dec_shared : impl_->emb_shared;
  if (!ring.fit(fit_bytes, kRingPlaneBudget, impl_->dev)) return false;
  uint32_t es = 0;
  uint8_t* const pin = ring.claim(&es);
  AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(ring.wait(es)));
  std::memcpy(pin, emb, live_bytes);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_shexp_ev = false;
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
    AFF_HIP_CHECK(aff_set_device(D.id));
    keepalive_notify_active(D.id);
    if (nb <= kNarrowTok) {
      D.check_by_loan_write("batch_begin(b_emb)", d, D.b_emb, (size_t)nb * n_embd * sizeof(float));
    }
    // The padding columns run through every kernel; zeroing the [n_live, nb) tail is what keeps
    // them finite without re-zeroing [0, n_live) before the H2D overwrite.
    AFF_HIP_CHECK(hipMemcpyAsync(D.b_emb, pin, live_bytes, hipMemcpyHostToDevice, D.stream));
    if (nb > n_live)
      AFF_HIP_CHECK(hipMemsetAsync(D.b_emb + (size_t)n_live * n_embd, 0,
                                   (size_t)(nb - n_live) * n_embd * sizeof(float), D.stream));
    AFF_HIP_CHECK(ring.done(es, d, D.stream));
    batch_hc_seed_hip(D.b_emb, D.b_hc, n_embd, n_hc, nb, D.stream);
    // Every token in the chunk starts its stack with the reference's one-hot mix.
    if (shift_pre_) seed_pre_identity(D.b_pre_prev, n_hc, nb, D.stream);
    D.q8_src = nullptr;
    D.clear_q8_tail();
    norm_q8_invalidate(D.id, D.b_norm);
  }
  return true;
}

bool DenseGpu::batch_begin_bf16(uint32_t n_live, uint32_t pos0, const uint16_t* emb_bf16,
                                uint32_t n_embd, uint32_t n_hc) {
  AFF_TRACE(20);
  if (!b_cap_ || !n_live || !emb_bf16) return false;
  aff_invalidate_tls_device();
  b_idx_layer_[slot_] = -1;
  b_cand_src_[slot_] = -1;
  b_cand_bypassed_[slot_] = false;
  b_kvn_pending_ = false;
  b_kvn_nb_ = 0;
  draft_seed_dm_in_by_ = false;
  b_idx_q_split_ = false;
  b_idx_q_live_ = 0;
  const uint32_t nb = batch_round(n_live);
  if (nb > b_cap_) {
    aff::ui::fatal("batch_begin_bf16: %u live -> stride %u exceeds the %u-token arena\n", n_live,
                   nb, b_cap_);
    std::abort();
  }
  if (nb > kNarrowTok) reclaim_vram_loan_for_prefill_n(nb);
  else release_vram_loan_for_decode();
  b_nb_ = nb; b_live_ = n_live; b_pos0_ = pos0;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  b_ar_pending_ = 0;
  pending_pf0_ = -1;
  pending_pf1_ = -1;
  const size_t live_bytes = (size_t)n_live * n_embd * sizeof(uint16_t);
  const size_t fit_bytes =
      (nb <= kNarrowTok) ? ((size_t)kNarrowTok * n_embd * sizeof(uint16_t)) : live_bytes;
  SharedStageRing& ring = (nb <= kNarrowTok) ? impl_->emb_dec_shared : impl_->emb_shared;
  if (!ring.fit(fit_bytes, kRingPlaneBudget, impl_->dev)) return false;
  uint32_t es = 0;
  uint8_t* const pin = ring.claim(&es);
  AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(ring.wait(es)));
  std::memcpy(pin, emb_bf16, live_bytes);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_shexp_ev = false;
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
    AFF_HIP_CHECK(aff_set_device(D.id));
    keepalive_notify_active(D.id);
    if (nb <= kNarrowTok) {
      D.check_by_loan_write("batch_begin_bf16(b_emb)", d, D.b_emb,
                            (size_t)n_live * n_embd * sizeof(uint16_t));
    }
    uint16_t* const dst_bf16 = reinterpret_cast<uint16_t*>(D.b_emb);
    AFF_HIP_CHECK(hipMemcpyAsync(dst_bf16, pin, live_bytes, hipMemcpyHostToDevice, D.stream));
    AFF_HIP_CHECK(ring.done(es, d, D.stream));
    batch_hc_seed_bf16_hip(dst_bf16, D.b_hc, n_embd, n_hc, n_live, nb, D.stream);
    if (shift_pre_) seed_pre_identity(D.b_pre_prev, n_hc, nb, D.stream);
    D.q8_src = nullptr;
    D.clear_q8_tail();
    norm_q8_invalidate(D.id, D.b_norm);
  }
  return true;
}

bool DenseGpu::batch_begin_draft_bf16(uint32_t n_live, uint32_t pos0, const uint16_t* row0_bf16,
                                      const uint16_t* noise_bf16, uint32_t noise_tok,
                                      uint32_t n_embd, uint32_t n_hc) {
  AFF_TRACE(20);
  if (!b_cap_ || !n_live || !row0_bf16 || !noise_bf16) return false;
  aff_invalidate_tls_device();
  b_idx_layer_[slot_] = -1;
  b_cand_src_[slot_] = -1;
  b_cand_bypassed_[slot_] = false;
  b_kvn_pending_ = false;
  b_kvn_nb_ = 0;
  draft_seed_dm_in_by_ = false;
  b_idx_q_split_ = false;
  b_idx_q_live_ = 0;
  const uint32_t nb = batch_round(n_live);
  if (nb > b_cap_) {
    aff::ui::fatal("batch_begin_draft_bf16: %u live -> stride %u exceeds the %u-token arena\n",
                   n_live, nb, b_cap_);
    std::abort();
  }
  if (nb > kNarrowTok) reclaim_vram_loan_for_prefill_n(nb);
  else release_vram_loan_for_decode();
  b_nb_ = nb; b_live_ = n_live; b_pos0_ = pos0;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  b_ar_pending_ = 0;
  pending_pf0_ = -1;
  pending_pf1_ = -1;
  impl_->draft_dyn_pos_staged = false;
  const size_t row0_bytes = (size_t)n_embd * sizeof(uint16_t);
  const bool use_mapped_stage =
      dspark_mapped_input_enabled() && nb <= kNarrowTok && n_embd <= 8192u &&
      impl_->h_draft_stage[0] != nullptr && impl_->h_draft_stage[1] != nullptr &&
      std::all_of(impl_->dev.begin(), impl_->dev.end(), [](const Impl::Dev& d) {
        return d.d_draft_stage[0] != nullptr && d.d_draft_stage[1] != nullptr;
      });
  if (use_mapped_stage) {
    const uint32_t stg_idx = impl_->draft_stage_parity;
    impl_->draft_stage_parity ^= 1u;
    DraftMappedStagePod* const stg = impl_->h_draft_stage[stg_idx];
    const uint32_t flat_win = (a_sliding_ > 0u) ? (a_sliding_ + n_live) : 0u;
    const uint32_t flat_raw0 =
        (a_sliding_ > 0u && a_ring_ > 0u && pos0 >= a_sliding_) ? ((pos0 - a_sliding_) % a_ring_)
                                                                : 0u;
    stg->pos0 = (int32_t)pos0;
    stg->flat_win = (int32_t)flat_win;
    stg->flat_raw0 = (int32_t)flat_raw0;
    stg->pad = 0;
    std::memcpy(stg->row0_bf16, row0_bf16, row0_bytes);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    bool all_dyn = (a_sliding_ > 0u && a_ring_ > 0u && pos0 >= a_sliding_);
    for (size_t d = 0; d < impl_->dev.size(); ++d) {
      Impl::Dev& D = impl_->dev[d];
      D.b_shexp_ev = false;
      D.b_ar_precollapsed = false;
      D.b_ar_npart = 0;
      AFF_HIP_CHECK(aff_set_device(D.id));
      keepalive_notify_active(D.id);
      if (!D.b_noise_bf16 || D.b_noise_embd != n_embd || D.b_noise_tok != noise_tok) {
        if (D.b_noise_bf16 && D.b_noise_embd != n_embd) {
          if (!runtime_slab_owns(D, D.b_noise_bf16)) (void)hipFree(D.b_noise_bf16);
          D.b_noise_bf16 = nullptr;
        }
        if (!D.b_noise_bf16) {
          if (hipMalloc(&D.b_noise_bf16, row0_bytes) != hipSuccess) return false;
          D.b_noise_embd = n_embd;
        }
        AFF_HIP_CHECK(hipMemcpyAsync(D.b_noise_bf16, noise_bf16, row0_bytes, hipMemcpyHostToDevice,
                                     D.stream));
        D.b_noise_tok = noise_tok;
      }
      if (!D.b_draft_dyn_pos) all_dyn = false;
      batch_hc_seed_draft_mapped_hip(D.d_draft_stage[stg_idx], D.b_noise_bf16, D.b_hc,
                                     shift_pre_ ? D.b_pre_prev : nullptr,
                                     reinterpret_cast<int32_t*>(D.b_draft_dyn_pos), n_embd, n_hc,
                                     n_live, nb, D.stream);
      D.q8_src = nullptr;
      D.clear_q8_tail();
      norm_q8_invalidate(D.id, D.b_norm);
    }
    impl_->draft_dyn_pos_staged = all_dyn;
    impl_->draft_dyn_pos_p = pos0;
    impl_->draft_dyn_pos_b = n_live;
    return true;
  }
  const size_t fit_bytes =
      (nb <= kNarrowTok) ? ((size_t)kNarrowTok * n_embd * sizeof(uint16_t)) : row0_bytes;
  SharedStageRing& ring = (nb <= kNarrowTok) ? impl_->emb_dec_shared : impl_->emb_shared;
  if (!ring.fit(fit_bytes, kRingPlaneBudget, impl_->dev)) return false;
  uint32_t es = 0;
  uint8_t* const pin = ring.claim(&es);
  AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(ring.wait(es)));
  std::memcpy(pin, row0_bf16, row0_bytes);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_shexp_ev = false;
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
    AFF_HIP_CHECK(aff_set_device(D.id));
    keepalive_notify_active(D.id);
    if (!D.b_noise_bf16 || D.b_noise_embd != n_embd || D.b_noise_tok != noise_tok) {
      if (D.b_noise_bf16 && D.b_noise_embd != n_embd) {
        if (!runtime_slab_owns(D, D.b_noise_bf16)) (void)hipFree(D.b_noise_bf16);
        D.b_noise_bf16 = nullptr;
      }
      if (!D.b_noise_bf16) {
        if (hipMalloc(&D.b_noise_bf16, row0_bytes) != hipSuccess) return false;
        D.b_noise_embd = n_embd;
      }
      AFF_HIP_CHECK(hipMemcpyAsync(D.b_noise_bf16, noise_bf16, row0_bytes, hipMemcpyHostToDevice,
                                   D.stream));
      D.b_noise_tok = noise_tok;
    }
    if (nb <= kNarrowTok) {
      D.check_by_loan_write("batch_begin_draft_bf16(b_emb)", d, D.b_emb, row0_bytes);
    }
    uint16_t* const dst_bf16 = reinterpret_cast<uint16_t*>(D.b_emb);
    AFF_HIP_CHECK(hipMemcpyAsync(dst_bf16, pin, row0_bytes, hipMemcpyHostToDevice, D.stream));
    AFF_HIP_CHECK(ring.done(es, d, D.stream));
    batch_hc_seed_draft_bf16_hip(dst_bf16, D.b_noise_bf16, D.b_hc,
                                 shift_pre_ ? D.b_pre_prev : nullptr, n_embd, n_hc, n_live, nb,
                                 D.stream);
    D.q8_src = nullptr;
    D.clear_q8_tail();
    norm_q8_invalidate(D.id, D.b_norm);
  }
  return true;
}

bool DenseGpu::batch_begin_ids_uva(uint32_t n_live, uint32_t pos0, const uint32_t* ids,
                                   uint32_t n_embd, uint32_t n_hc) {
  AFF_TRACE(20);
  if (!b_cap_ || !n_live || !ids || !impl_ || !impl_->d_embed_uva ||
      n_embd != impl_->embed_n_embd || (n_embd & 1u) != 0u || n_live > 65535u) {
    return false;
  }
  aff_invalidate_tls_device();
  for (const Impl::Dev& D : impl_->dev) {
    if (!D.b_ncomp) return false;
  }
  b_idx_layer_[slot_] = -1;
  b_cand_src_[slot_] = -1;
  b_cand_bypassed_[slot_] = false;
  b_kvn_pending_ = false;
  b_kvn_nb_ = 0;
  draft_seed_dm_in_by_ = false;
  b_idx_q_split_ = false;
  b_idx_q_live_ = 0;
  const uint32_t nb = batch_round(n_live);
  if (nb > b_cap_) {
    aff::ui::fatal("batch_begin_ids_uva: %u live -> stride %u exceeds the %u-token arena\n",
                   n_live, nb, b_cap_);
    std::abort();
  }
  if (nb > kNarrowTok) reclaim_vram_loan_for_prefill_n(nb);
  else release_vram_loan_for_decode();
  b_nb_ = nb; b_live_ = n_live; b_pos0_ = pos0;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  b_ar_pending_ = 0;
  pending_pf0_ = -1;
  pending_pf1_ = -1;
  const size_t ids_bytes = (size_t)n_live * sizeof(uint32_t);
  const size_t fit_bytes =
      (nb <= kNarrowTok) ? ((size_t)kNarrowTok * sizeof(uint32_t)) : ids_bytes;
  SharedStageRing& ring = (nb <= kNarrowTok) ? impl_->emb_dec_shared : impl_->emb_shared;
  if (!ring.fit(fit_bytes, kRingPlaneBudget, impl_->dev)) return false;
  uint32_t es = 0;
  uint8_t* const pin = ring.claim(&es);
  AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(ring.wait(es)));
  std::memcpy(pin, ids, ids_bytes);
  const uint64_t embed_elems = (uint64_t)impl_->embed_bytes / sizeof(uint16_t);
  const uint32_t pairs = n_embd >> 1;
  const dim3 gx((pairs + 255u) / 256u, n_live);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_shexp_ev = false;
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
    AFF_HIP_CHECK(aff_set_device(D.id));
    keepalive_notify_active(D.id);
    if (nb <= kNarrowTok) {
      D.check_by_loan_write("batch_begin_ids_uva(b_emb)", d, D.b_emb,
                            (size_t)n_live * n_embd * sizeof(uint16_t));
    }
    AFF_HIP_CHECK(hipMemcpyAsync(D.b_ncomp, pin, ids_bytes, hipMemcpyHostToDevice, D.stream));
    AFF_HIP_CHECK(ring.done(es, d, D.stream));
    uint16_t* const dst_bf16 = reinterpret_cast<uint16_t*>(D.b_emb);
    hipLaunchKernelGGL(batch_gather_embed_bf16_kernel, gx, dim3(256), 0, D.stream,
                       impl_->d_embed_uva, embed_elems, D.b_ncomp, dst_bf16, n_live, n_embd);
    AFF_HIP_LAUNCH_CHECK();
    batch_hc_seed_bf16_hip(dst_bf16, D.b_hc, n_embd, n_hc, n_live, nb, D.stream);
    if (shift_pre_) seed_pre_identity(D.b_pre_prev, n_hc, nb, D.stream);
    D.q8_src = nullptr;
    D.clear_q8_tail();
    norm_q8_invalidate(D.id, D.b_norm);
  }
  return true;
}

bool DenseGpu::batch_hc_pre(int32_t fn, int32_t sv, int32_t bv, int32_t nw, uint32_t n_embd,
                            uint32_t n_hc, uint32_t iters, float hc_eps, float rms_eps,
                            float* norm_host) {
  if (!b_nb_ || n_hc > 8) return false;
  AFF_TRACE(21);
  const bool ctl = fn >= 0 && (size_t)fn < ent_.size() && sv >= 0 && bv >= 0;
  if (ctl && ent_[fn].split != Split::Rep) return false;
  const bool v41_hc_fused_ok = AFF_CACHED_ENV_BOOL(v41_hc_fused_ok, []() {
    const char* v41_env = std::getenv("AFF_V41_HC_FUSED");
    return !(v41_env && *v41_env && std::strcmp(v41_env, "0") == 0);
  }());
  const bool all_precollapsed =
      (b_nb_ == kNarrowTok) && ctl && shift_pre_ && v41_hc_fused_ok &&
      std::all_of(impl_->dev.begin(), impl_->dev.end(), [](const Impl::Dev& D) {
        return D.b_ar_precollapsed && D.b_ar_npart > 0u;
      });
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    keepalive_notify_active(D.id);
    if (ctl) {
      AFF_TRACE(37);
      // b_hc is bf16, so this is the bf16-activation entry rather than batch_gemm_ent: the same
      // operand at the matrix core — the f32 form truncated it in LDS staging — and half the bytes.
      const Entry& F = ent_[fn];
      if (!batch_gemm_bf16x_live_hip(F.quant, F.sh[d].data, F.sh[d].scales, D.b_hc, D.b_mix,
                                     (uint32_t)(2ull * n_hc + (uint64_t)n_hc * n_hc),
                                     (uint32_t)((uint64_t)n_embd * n_hc), b_nb_, b_live_, D.stream))
        return false;
    }
    const float* nwp = (nw >= 0 && (size_t)nw < n_vec_) ? D.vec[nw] : nullptr;
    {
      AFF_TRACE(38);
    // A speculative block takes the narrow form. The wide kernel's grid is a function of the token
    // count, so at b_nb_ = kNarrowTok it is two workgroups; this one's is a function of n_embd.
    if (b_nb_ <= kNarrowTok) {
      // Quantise `norm` inside the kernel that writes it, when the slot can be sized for it: every
      // W8A8 consumer of norm calls batch_quant_fp8_hip on it as its very next act.
      const bool fold = (n_embd % kHcnThreads) == 0 && q_slot(d, (uint32_t)n_embd);
      if (fold) D.check_q8_loan_write("batch_hc_pre(q8)", d, D.q8, (size_t)b_nb_ * n_embd);
      if (all_precollapsed) {
        batch_hc_norm_v41_only_hip(D.b_cur, D.b_mix, D.vec[sv], D.vec[bv], nwp, D.b_pre, D.b_post,
                                   D.b_comb, D.b_norm, D.b_hcp, fold ? D.q8 : nullptr,
                                   fold ? D.qs : nullptr, n_embd, n_hc, b_nb_, D.b_ar_npart, iters,
                                   hc_eps, rms_eps, D.stream, b_live_);
      } else {
        batch_hc_fused_narrow_hip(D.b_hc, D.b_mix, ctl ? D.vec[sv] : nullptr,
                                  ctl ? D.vec[bv] : nullptr, nwp, D.b_pre, D.b_post, D.b_comb,
                                  D.b_cur, D.b_norm, D.b_hcp, fold ? D.q8 : nullptr,
                                  fold ? D.qs : nullptr, n_embd, n_hc, b_nb_, iters, hc_eps,
                                  rms_eps, ctl ? 1 : 0, D.stream,
                                  shift_pre_ ? D.b_pre_prev : nullptr, b_live_);
      }
      D.b_ar_precollapsed = false;
      D.b_ar_npart = 0;
      D.q8_src = fold ? D.b_norm : nullptr;
      D.clear_q8_tail();
      if (fold) {
        D.q8_act = D.q8; D.qs_act = D.qs; D.q_active_dim = n_embd;
        norm_q8_publish(D.id, D.b_norm, D.q8, D.qs, n_embd, b_nb_);
      } else {
        norm_q8_invalidate(D.id, D.b_norm);
      }
    } else {
      const bool v2_alias = dense_arena_alias_enabled() && dense_arena_alias_v2_enabled();
      float* const cur_dst = v2_alias ? nullptr : D.b_cur;
      const bool fold = prefill_fuse_hc_q8_enabled() && ((n_embd & 127u) == 0u) &&
                        q_slot(d, (uint32_t)n_embd);
      batch_hc_fused_hip(D.b_hc, D.b_mix, ctl ? D.vec[sv] : nullptr, ctl ? D.vec[bv] : nullptr,
                         nwp, D.b_pre, D.b_post, D.b_comb, cur_dst, D.b_norm, n_embd, n_hc, b_nb_,
                         iters, hc_eps, rms_eps, ctl ? 1 : 0, D.stream,
                         shift_pre_ ? D.b_pre_prev : nullptr, fold ? D.q8 : nullptr,
                         fold ? D.qs : nullptr);
      D.b_ar_precollapsed = false;
      D.b_ar_npart = 0;
      D.q8_src = fold ? D.b_norm : nullptr;
      D.clear_q8_tail();
      if (fold) {
        D.q8_act = D.q8; D.qs_act = D.qs; D.q_active_dim = n_embd;
        norm_q8_publish(D.id, D.b_norm, D.q8, D.qs, n_embd, b_nb_);
      } else {
        norm_q8_invalidate(D.id, D.b_norm);
      }
    }
    // Ping-pong b_pre and b_pre_prev on host instead of issuing D2D hipMemcpyAsync blits.
    if (shift_pre_ && ctl) std::swap(D.b_pre, D.b_pre_prev);
    }
    // ---- the one place both cards are supposed to hold the same bytes -----------------------------
    //
    // `b_norm` is derived from `b_hc`, which every crossing leaves replicated, so the two cards
    // agreeing here is what makes the whole sublayer below one computation rather than two similar
    // ones. Nothing checked it. Sampled, never waited on, and fatal on a mismatch — see digest.h for
    // why a reference check could not see the failure this is for.
    if (!impl_->draft_graph_capturing) {
      xrank_check((uint32_t)d, (uint32_t)impl_->dev.size(), D.b_norm,
                  (size_t)n_embd * b_nb_ * sizeof(float), D.stream);
      xrank_trace((uint32_t)d, "nrm", D.b_norm, (size_t)n_embd * b_nb_ * sizeof(float), D.stream);
    }
  }
  b_norm_rows_ = n_embd;
  if (norm_host) {
    if (!ensure_btm(n_embd)) return false;
    Impl::Dev& D = impl_->dev[0];                     // replicated: the two are identical
    batch_stage_out(0, D.b_norm, n_embd, 0);
    AFF_DRAIN_AT(D, aff::BlockSite::HcPre);
    std::memcpy(norm_host, D.h_tm, (size_t)b_live_ * n_embd * sizeof(float));
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_attn_q_norm_proj(size_t d, int32_t qb, int32_t qnorm, uint64_t qr,
                                      float eps, bool q8) {
  Impl::Dev& D = impl_->dev[d];
  const uint64_t nq = ent_[qb].sh[d].nrows;
  bool qr_q8 = false;
  uint8_t* tail_q8 = nullptr;
  float* tail_qs = nullptr;
  D.clear_q8_tail();
  if (q8 && quant_act_tail(d, (uint32_t)qr, b_nb_, &tail_q8, &tail_qs)) {
    if (b_nb_ <= kNarrowTok) D.check_q8_loan_write("batch_attn_qkv(q8_tail)", d, tail_q8, (size_t)b_nb_ * qr);
    qr_q8 = batch_rms_norm_q8_hip(D.b_g, D.vec[qnorm], nullptr, D.b_qr, tail_q8, tail_qs,
                                  (uint32_t)qr, b_nb_, eps, D.stream);
    if (!qr_q8) {
      batch_rms_norm_hip(D.b_g, D.vec[qnorm], nullptr, D.b_qr, (uint32_t)qr, b_nb_, eps, D.stream);
      batch_quant_fp8_hip(D.b_qr, tail_q8, tail_qs, (uint32_t)qr, b_nb_, 0u, D.stream);
      qr_q8 = true;
    }
    D.q8_act = tail_q8; D.qs_act = tail_qs; D.q_active_dim = (uint32_t)qr;
    D.q8_tail_src = D.b_qr;
    D.q8_tail_dim = (uint32_t)qr;
    D.q8_tail_nb = b_nb_;
    D.q8_tail_ptr = tail_q8;
    D.qs_tail_ptr = tail_qs;
  } else {
    if (q8 && q_slot(d, (uint32_t)qr)) {
      if (b_nb_ <= kNarrowTok) D.check_q8_loan_write("batch_attn_qkv(q8)", d, D.q8, (size_t)b_nb_ * qr);
      qr_q8 = batch_rms_norm_q8_hip(D.b_g, D.vec[qnorm], nullptr, D.b_qr, D.q8, D.qs,
                                    (uint32_t)qr, b_nb_, eps, D.stream);
    }
    if (qr_q8) {
      D.q8_src = D.b_qr;
      D.q8_act = D.q8; D.qs_act = D.qs; D.q_active_dim = (uint32_t)qr;
      norm_q8_invalidate(D.id, D.b_norm);
    } else {
      batch_rms_norm_hip(D.b_g, D.vec[qnorm], nullptr, D.b_qr, (uint32_t)qr, b_nb_, eps,
                         D.stream);
    }
  }
  if (b_nb_ <= kNarrowTok) D.check_bq_loan_write("batch_attn_qkv(b_q)", d, D.b_q, (size_t)nq * b_nb_ * sizeof(float));
  if (q8 && (qr_q8 || quant_act(d, D.b_qr, (uint32_t)qr)))
    batch_gemm_ent_q8(d, qb, D.b_q, nq, qr);
  else
    batch_gemm_ent(d, qb, D.b_qr, D.b_q, nq, qr);
  return true;
}

bool DenseGpu::batch_attn_q_rope_tr(size_t d, uint32_t nh, uint32_t width, uint32_t n_rot,
                                    RopeDerived rope, float eps, bool use_q_e4m3,
                                    const char* caller) {
  Impl::Dev& D = impl_->dev[d];
  const size_t q8_aligned = (((size_t)nh * width * b_nb_) + 15u) & ~size_t(15u);
  const size_t q8_need = q8_aligned + (size_t)nh * b_nb_ * sizeof(float);
  const bool q_as_e4m3 = use_q_e4m3 && q8_need <= D.b_q_floats * sizeof(uint16_t);
  if (b_nb_ <= kNarrowTok) {
    D.check_qtm_loan_write(caller, d, D.b_qtm,
                           q_as_e4m3 ? q8_need : ((size_t)nh * width * b_nb_ * sizeof(uint16_t)));
  }
  const uint32_t* const pos_dev =
      (impl_->draft_graph_capturing && impl_->draft_graph_full_stage) ? D.b_draft_dyn_pos : nullptr;
  if (q_as_e4m3 &&
      batch_head_rope_q8_tr_hip(D.b_q, reinterpret_cast<uint8_t*>(D.b_qtm),
                                b_qtm_qscales(D.b_qtm, nh, width, b_nb_), nh, width, n_rot,
                                b_pos0_, rope, b_nb_, D.stream, pos_dev)) {
    D.b_qtm_e4m3 = true;
  } else if (!batch_head_rms_rope_tr_hip(D.b_q, D.b_qtm, D.b_hinv, nh, width, n_rot, b_pos0_,
                                         rope, eps, b_nb_, D.stream, !no_qrms_, pos_dev)) {
    return false;
  }
  return true;
}

bool DenseGpu::batch_attn_qkv(int32_t qa, int32_t qb, int32_t qnorm, int32_t kv, int32_t kvnorm,
                              uint64_t hidden, uint64_t qr, uint32_t n_head, uint32_t width,
                              uint32_t n_rot, RopeDerived rope, float eps, float* qrnorm_host,
                              bool allow_q_e4m3) {
  if (!b_nb_) return false;
  AFF_TRACE(22);
  if (qa < 0 || qb < 0 || kv < 0 || qnorm < 0 || kvnorm < 0) return false;
  if (qr > b_qr_cap_ || qr > b_g_cap_ || width > b_u_cap_) return false;
  const Entry& A = ent_[qa]; const Entry& B = ent_[qb]; const Entry& K = ent_[kv];
  if (A.split != Split::Rep || K.split != Split::Rep || B.split != Split::Row) return false;
  for (size_t d = 0; d < impl_->dev.size(); ++d)
    if (B.sh[d].row0 % width || B.sh[d].nrows % width) return false;

  const bool use_q_e4m3 = allow_q_e4m3 && attn_ok_ && no_qrms_ && a_dt_ == KvDtype::FP8R &&
                          a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u &&
                          width == kFlashWidth && (n_rot % 64u) == 0u &&
                          flash_q_e4m3_enabled();
  const bool defer_bkvn = kv_fuse_batch_norm_enabled() && attn_ok_ && a_ring_ &&
                          (b_nb_ <= kNarrowTok || kv_fuse_batch_norm_prefill_enabled()) &&
                          width == a_width_ && n_rot == a_rot_ &&
                          width >= 256u && width <= 1024u && (width % 64u) == 0u &&
                          (n_rot % 2u) == 0u && n_rot <= width;
  if (!defer_bkvn && !ensure_b_kv(width)) { b_kvn_pending_ = false; return false; }

  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_qtm_e4m3 = false;
    if (D.b_g == D.b_block) {
      D.b_qr = D.b_block + (size_t)2048u * b_nb_;
      D.clear_q8_tail();
    }
    const uint64_t nq = B.sh[d].nrows;
    const uint32_t nh = (uint32_t)(nq / width);
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (!no_qrms_ && !D.b_hinv) {
      if (hipMalloc(&D.b_hinv, (size_t)nh * b_cap_ * sizeof(float)) != hipSuccess) return false;
    }
    // wq_a and wkv both read `norm`, so they are issued together against ONE quantisation of it —
    // and wkv is hoisted above the q chain to make that possible, which is free because nothing in
    // the q chain feeds it.
    bool q8;
    const uint64_t g_lim =
        (D.b_g && D.b_qr > D.b_g && D.b_qr < D.b_g + (size_t)b_g_cap_ * b_cap_)
            ? 2048ull
            : (uint64_t)b_g_cap_;
    float* const kv_dst =
        ((uint64_t)qr + width <= g_lim) ? (D.b_g + (size_t)qr * b_nb_) : D.b_u;
    float* ykv = kv_dst;                // where wkv landed: in b_g when room remains, else b_u
    {
      AFF_TRACE(39);
      q8 = q8_ok(qa, hidden) && q8_ok(kv, hidden) && q8_ok(qb, qr) &&
           quant_act(d, D.b_norm, (uint32_t)hidden);
      if (q8) {
        // Same fusion as shexp: one activation, two weights, one launch. wkv lands after wq_a.
        const BatchGemmJob bj[2] = {{A.sh[d].data, A.sh[d].scales, D.b_g, (uint32_t)qr},
                                    {K.sh[d].data, K.sh[d].scales, nullptr, width}};
        // One layout flag for the group. Both are fp8 with the same K, so the load-time preshuffle
        // took both or neither; a mixed group would silently read one in the wrong order, so it
        // refuses the fusion and each goes on its own.
        if (A.sh[d].ps == K.sh[d].ps &&
            (uint64_t)qr + width <= g_lim &&
            batch_gemm_fp8_multi_hip(bj, 2, D.q8, D.qs, (uint32_t)hidden, b_nb_, D.q_dim,
                                     D.q_dim / 128u, D.stream, A.sh[d].ps)) {
          ykv = D.b_g + (size_t)qr * b_nb_;
        } else {
          batch_gemm_ent_q8(d, qa, D.b_g, qr, hidden);
          batch_gemm_ent_q8(d, kv, kv_dst, width, hidden);
        }
      } else {
        batch_gemm_ent(d, qa, D.b_norm, D.b_g, qr, hidden);
        batch_gemm_ent(d, kv, D.b_norm, kv_dst, width, hidden);
      }
    }
    {
      AFF_TRACE(40);
      if (!batch_attn_q_norm_proj(d, qb, qnorm, qr, eps, q8)) {
        b_kvn_pending_ = false;
        return false;
      }
    }
    {
      AFF_TRACE(41);
      // If ykv sits inside D.b_u == D.b_qtm (unfused fallback), normalize+rope it into D.b_kv
      // BEFORE batch_head_*_tr_hip overwrites D.b_qtm.
      const bool ykv_in_qtm =
          (ykv == D.b_u && D.b_u == reinterpret_cast<float*>(D.b_qtm));
      if (ykv_in_qtm) {
        if (!ensure_b_kv(width)) { b_kvn_pending_ = false; return false; }
        batch_rms_norm_rope_hip(ykv, D.vec[kvnorm], D.b_kv, width, n_rot, b_pos0_, rope, eps, b_nb_,
                                D.stream);
      }
      // Per-head RMS, the rope tail and the dim-major -> token-major transpose attention needs, in
      // two passes over b_q rather than five. b_q is left unscaled: this transpose was its only
      // reader, and b_q is b_htm, which mqa_attend overwrites next.
      if (b_nb_ <= kNarrowTok && ykv == D.b_u) {
        D.check_qtm_loan_write("batch_attn_qkv(b_u)", d, D.b_u,
                               (size_t)width * b_nb_ * sizeof(float));
      }
      if (!batch_attn_q_rope_tr(d, nh, width, n_rot, rope, eps, use_q_e4m3,
                                "batch_attn_qkv(b_qtm)")) {
        b_kvn_pending_ = false;
        return false;
      }
      if (defer_bkvn) {
        b_kvn_src_[d] = ykv_in_qtm ? nullptr : ykv;
        b_kvn_w_[d] = D.vec[kvnorm];
      } else if (!ykv_in_qtm) {
        batch_rms_norm_rope_hip(ykv, D.vec[kvnorm], D.b_kv, width, n_rot, b_pos0_, rope, eps, b_nb_,
                                D.stream);
      }
    }
  }
  b_kvn_pending_ = defer_bkvn;
  b_kvn_eps_ = eps;
  b_kvn_pos0_ = b_pos0_;
  b_kvn_nb_ = b_nb_;
  b_kvn_rope_ = rope;
  if (qrnorm_host) {
    if (!ensure_btm((uint32_t)qr)) return false;
    Impl::Dev& D = impl_->dev[0];                     // wq_a is replicated
    batch_stage_out(0, D.b_qr, (uint32_t)qr, 0);
    AFF_DRAIN(D);
    std::memcpy(qrnorm_host, D.h_tm, (size_t)b_live_ * qr * sizeof(float));
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_attn_kv_tail(int32_t kv, int32_t kvnorm, uint32_t tok_start,
                                  uint32_t tok_count, uint64_t hidden, uint32_t width,
                                  uint32_t n_rot, RopeDerived rope, float eps) {
  if (!b_nb_ || !tok_count || tok_start + tok_count > b_live_) return false;
  if (kv < 0 || (size_t)kv >= ent_.size() || kvnorm < 0 || (size_t)kvnorm >= n_vec_) return false;
  if (width > b_u_cap_) return false;
  const Entry& K = ent_[kv];
  if (K.split != Split::Rep || !q8_ok(kv, hidden)) return false;
  const uint32_t nb_tail = batch_round(tok_count);
  if (tok_start + nb_tail > b_nb_ || tok_start + nb_tail > b_cap_) return false;
  const bool defer_bkvn = kv_fuse_batch_norm_enabled() && attn_ok_ && a_ring_ &&
                          (nb_tail <= kNarrowTok || kv_fuse_batch_norm_prefill_enabled()) &&
                          width == a_width_ && n_rot == a_rot_ &&
                          width >= 256u && width <= 1024u && (width % 64u) == 0u &&
                          (n_rot % 2u) == 0u && n_rot <= width;
  if (!defer_bkvn && !ensure_b_kv(width)) { b_kvn_pending_ = false; return false; }
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    const Impl::Dev& D = impl_->dev[d];
    if (!D.b_u || !D.vec[kvnorm]) { b_kvn_pending_ = false; return false; }
    if (b_nb_ <= kNarrowTok && D.b_u == reinterpret_cast<float*>(D.b_qtm)) {
      D.check_qtm_loan_write("batch_attn_kv_tail(b_u)", d, D.b_u,
                             (size_t)width * nb_tail * sizeof(float));
    }
  }
  AFF_TRACE(22);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (!(D.q8_src == D.b_norm && D.q_dim == (uint32_t)hidden)) {
      if (!quant_act(d, D.b_norm, (uint32_t)hidden)) {
        b_kvn_pending_ = false;
        return false;
      }
    }
    batch_gemm_fp8_hip((const uint8_t*)K.sh[d].data, K.sh[d].scales,
                       D.q8 + (size_t)tok_start * hidden,
                       D.qs + (size_t)tok_start * (hidden / 128u),
                       D.b_u, width, (uint32_t)hidden, nb_tail, 0u, 0u, D.stream,
                       K.sh[d].ps, (uint32_t)hidden, (uint32_t)(hidden / 128u));
    if (defer_bkvn) {
      b_kvn_src_[d] = D.b_u;
      b_kvn_w_[d] = D.vec[kvnorm];
    } else {
      batch_rms_norm_rope_hip(D.b_u, D.vec[kvnorm], D.b_kv, width, n_rot, b_pos0_ + tok_start,
                              rope, eps, nb_tail, D.stream);
    }
  }
  b_kvn_pending_ = defer_bkvn;
  b_kvn_eps_ = eps;
  b_kvn_pos0_ = b_pos0_ + tok_start;
  b_kvn_nb_ = nb_tail;
  b_kvn_rope_ = rope;
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_attn_q_only(int32_t qa, int32_t qb, int32_t qnorm, uint64_t hidden,
                                 uint64_t qr, uint32_t n_head, uint32_t width, uint32_t n_rot,
                                 RopeDerived rope, float eps, bool allow_q_e4m3) {
  (void)n_head;
  if (!b_nb_) return false;
  AFF_TRACE(22);
  if (qa < 0 || qb < 0 || qnorm < 0) return false;
  if ((size_t)qa >= ent_.size() || (size_t)qb >= ent_.size() || (size_t)qnorm >= n_vec_)
    return false;
  if (qr > b_qr_cap_ || qr > b_g_cap_) return false;
  const Entry& A = ent_[qa]; const Entry& B = ent_[qb];
  if (A.split != Split::Rep || B.split != Split::Row) return false;
  for (size_t d = 0; d < impl_->dev.size(); ++d)
    if (B.sh[d].row0 % width || B.sh[d].nrows % width) return false;

  const bool use_q_e4m3 = allow_q_e4m3 && attn_ok_ && no_qrms_ && a_dt_ == KvDtype::FP8R &&
                          a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u &&
                          width == kFlashWidth && (n_rot % 64u) == 0u &&
                          flash_q_e4m3_enabled();

  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_qtm_e4m3 = false;
    if (D.b_g == D.b_block) {
      D.b_qr = D.b_block + (size_t)2048u * b_nb_;
      D.clear_q8_tail();
    }
    const uint64_t nq = B.sh[d].nrows;
    const uint32_t nh = (uint32_t)(nq / width);
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (!no_qrms_ && !D.b_hinv) {
      if (hipMalloc(&D.b_hinv, (size_t)nh * b_cap_ * sizeof(float)) != hipSuccess) return false;
    }
    const bool q8 = q8_ok(qa, hidden) && q8_ok(qb, qr) &&
                    quant_act(d, D.b_norm, (uint32_t)hidden);
    if (q8)
      batch_gemm_ent_q8(d, qa, D.b_g, qr, hidden);
    else
      batch_gemm_ent(d, qa, D.b_norm, D.b_g, qr, hidden);
    if (!batch_attn_q_norm_proj(d, qb, qnorm, qr, eps, q8)) return false;
    if (!batch_attn_q_rope_tr(d, nh, width, n_rot, rope, eps, use_q_e4m3,
                              "batch_attn_q_only(b_qtm)")) {
      return false;
    }
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_mv_host(int src, const int32_t* h, const uint64_t* rows, uint64_t cols,
                             uint32_t n, float* const* y) {
  if (!b_nb_ || !n || n > kMvBatchMax) return false;
  AFF_TRACE(23);
  const size_t R = impl_->dev.size();
  for (uint32_t j = 0; j < n; ++j) {
    if (h[j] < 0 || (size_t)h[j] >= ent_.size()) return false;
    if (ent_[h[j]].split == Split::Col) return false;
  }
  uint64_t r0[kMaxRanks][kMvBatchMax], nr[kMaxRanks][kMvBatchMax], total[kMaxRanks] = {0};
  uint64_t max_total = 0;
  for (size_t d = 0; d < R; ++d) {
    for (uint32_t j = 0; j < n; ++j) {
      row_band(ent_[h[j]].sh[d], rows[j], &r0[d][j], &nr[d][j]);
      total[d] += nr[d][j];
    }
    if (total[d] > max_total) max_total = total[d];
  }
  if (max_total && (!ensure_by((uint32_t)max_total) || !ensure_btm((uint32_t)max_total)))
    return false;

  // All the GEMMs first, then all the transposes and copies, then ONE wait. Issued job by job this
  // was a synchronise per matrix, which is exactly the shape the batched path exists to delete.
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!total[d]) continue;
    AFF_HIP_CHECK(aff_set_device(D.id));
    const float* x = (src == 0) ? D.b_norm : D.b_qr;
    uint64_t off = 0;
    // One launch when the group agrees on a format and fits — see the compressor above.
    BatchGemmJob bj[kMvBatchMax];
    uint32_t nj = 0;
    bool one = b_nb_ <= kNarrowTok && n <= kGemmJobsMax;
    for (uint32_t j = 0; j < n && one; ++j) {
      if (!nr[d][j]) continue;
      const Entry& e = ent_[h[j]];
      const uint64_t local = r0[d][j] - e.sh[d].row0;
      one = e.quant == ent_[h[0]].quant && e.quant != AFF_F32;
      bj[nj++] = {shard_rows(e.sh[d], e.quant, local), shard_scales(e.sh[d], local),
                  D.b_y + off * b_nb_, (uint32_t)nr[d][j]};
      off += nr[d][j];
    }
    if (one && nj)
      one = batch_gemm_multi_hip(ent_[h[0]].quant, bj, nj, x, (uint32_t)cols, b_nb_, false,
                                 D.stream);
    if (!one) {
      off = 0;
      for (uint32_t j = 0; j < n; ++j) {
        if (!nr[d][j]) continue;
        const Entry& e = ent_[h[j]];
        const uint64_t local = r0[d][j] - e.sh[d].row0;
        batch_gemm_hip(e.quant, shard_rows(e.sh[d], e.quant, local), shard_scales(e.sh[d], local),
                       x, D.b_y + off * b_nb_, (uint32_t)nr[d][j], (uint32_t)cols, b_nb_, D.stream);
        off += nr[d][j];
      }
    }
    off = 0;
    for (uint32_t j = 0; j < n; ++j) {
      if (!nr[d][j]) continue;
      batch_stage_out(d, D.b_y + off * b_nb_, (uint32_t)nr[d][j], (uint32_t)off);
      off += nr[d][j];
    }
  }
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!total[d]) continue;
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_DRAIN(D);
    uint64_t off = 0;
    for (uint32_t j = 0; j < n; ++j) {
      if (!nr[d][j]) continue;
      // Token-major on the host, so this rank's row band is a stride-`rows[j]` window in each
      // token's slot rather than one contiguous run.
      for (uint32_t b = 0; b < b_live_; ++b)
        std::memcpy(y[j] + (size_t)b * rows[j] + r0[d][j], D.h_tm + off * b_nb_ + (size_t)b * nr[d][j],
                    nr[d][j] * sizeof(float));
      off += nr[d][j];
    }
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_kv_commit(uint32_t layer, uint32_t b0, uint32_t n, uint32_t pos0,
                               uint32_t width, uint32_t n_rot) {
  if (!attn_ok_ || layer >= impl_->dev[0].a_raw_s[slot_].size() || !a_ring_ || !n) {
    b_kvn_pending_ = false;
    return false;
  }
  AFF_TRACE(24);
  if (width != a_width_ || n_rot != a_rot_ || n > a_ring_) {
    b_kvn_pending_ = false;
    return false;                      // a sub-batch may not lap its own ring
  }
  bool any_fallback = false;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    bool done = false;
    const bool dyn_pos =
        impl_->draft_graph_capturing && impl_->draft_graph_full_stage && D.b_draft_dyn_pos != nullptr;
    if (b_kvn_pending_ && b_kvn_src_[d] && b_kvn_nb_) {
      if (dyn_pos) {
        done = kv_norm_commit_batch_dynpos_hip(
            a_dt_, b_kvn_src_[d], b_kvn_w_[d], b_kvn_eps_, b_kvn_nb_, b0, n,
            D.a_raw_s[slot_][layer], D.b_draft_dyn_pos, a_ring_, width, n_rot,
            b_kvn_rope_.freq_scale, b_kvn_rope_.theta_scale, b_kvn_rope_.ext_factor,
            b_kvn_rope_.lo, b_kvn_rope_.hi, D.stream);
      } else {
        done = kv_norm_commit_batch_hip(a_dt_, b_kvn_src_[d], b_kvn_w_[d], b_kvn_eps_, b_kvn_nb_,
                                        b0, n, D.a_raw_s[slot_][layer], pos0, a_ring_, width, n_rot,
                                        b_kvn_rope_.freq_scale, b_kvn_rope_.theta_scale,
                                        b_kvn_rope_.ext_factor, b_kvn_rope_.lo, b_kvn_rope_.hi,
                                        D.stream);
      }
    }
    if (!done) {
      if (dyn_pos) {
        b_kvn_pending_ = false;
        return false;
      }
      if (!ensure_b_kv(width)) { b_kvn_pending_ = false; return false; }
      if (b_kvn_pending_ && b_kvn_src_[d] && b_kvn_nb_) {
        any_fallback = true;
        batch_rms_norm_rope_hip(b_kvn_src_[d], b_kvn_w_[d], D.b_kv, width, n_rot, b_kvn_pos0_,
                                b_kvn_rope_, b_kvn_eps_, b_kvn_nb_, D.stream);
      }
      kv_commit_batch_hip(a_dt_, D.b_kv, b_kvn_nb_ ? b_kvn_nb_ : b_nb_, b0, n,
                          D.a_raw_s[slot_][layer], pos0, a_ring_, width, n_rot, D.stream);
    }
  }
  if (any_fallback) b_kvn_pending_ = false;
  return true;
}

// The lightning indexer for a whole chunk, in five launches a layer a card. The per-token HOST loop
// it replaces — score every compressed row against 64 heads, then partial_sort — was 8.3 s of a
// 12.3 s long-prompt prefill with the GPU idle. See `indexer_gpu.h`. The mask is produced straight
// into `b_allow` where `batch_attend` already reads it, so it never crosses the bus.
//
// Grows the indexer's per-token arenas; both entry points call it, since the query projection lands
// in i_q before batch_indexer runs and whichever comes first must have allocated them.
bool DenseGpu::idx_grow(void* devp, uint32_t n, uint32_t n_head, uint32_t dim,
                        void* rt_items_v) {
  Impl::Dev& D = *(Impl::Dev*)devp;
  if (D.i_cap_tok >= n && D.i_tok_view >= n && (!D.i_dec_mode || n <= kNarrowTok)) return true;
  const bool need_counts = (D.i_cap_tok < n);
  const size_t kScoreBudget = indexer_score_budget_bytes();
  const size_t row = (size_t)a_maxcomp_ * sizeof(float);
  const size_t usable_bq =
      (D.b_q && D.b_q_floats) ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u)) : 0u;
  const size_t c_used =
      D.is_bq_alias(D.c_kv)
          ? std::max(D.b_q_c_end,
                     D.is_bq_alias(D.c_py) ? (D.b_q_c_end + align256((size_t)D.c_py_cap * sizeof(float)))
                                           : 0u)
          : 0u;
  if (!need_counts && D.is_bq_alias(D.i_q8) && D.i_head_cap == n_head && D.i_dim_cap == dim) {
    const size_t full_tail = idx_tail_layout_bytes(D.i_cap_tok, n_head, dim);
    const size_t full_tile_b = align256(
        std::min<size_t>(D.i_cap_tok, std::max<size_t>(1, row ? kScoreBudget / row : D.i_cap_tok)) *
        row);
    const size_t full_bot = std::max(align256((size_t)D.i_cap_tok * n_head * dim * sizeof(float)),
                                     full_tile_b);
    const bool loan_clear_top =
        vram_loan_reclaimed_ || D.b_q_loan_hi <= D.b_q_loan_lo || D.b_q_reclaimed_hi >= D.b_q_loan_hi;
    if (loan_clear_top && dense_arena_alias_enabled() && full_tail <= usable_bq &&
        std::max(full_bot, c_used) <= usable_bq - full_tail &&
        idx_apply_bq_view(&D, D.i_cap_tok, 0u, false, true)) {
      return true;
    }
    const size_t n_tile_b = align256(
        std::min<size_t>(n, std::max<size_t>(1, row ? kScoreBudget / row : n)) * row);
    const size_t n_bot = std::max(align256((size_t)n * n_head * dim * sizeof(float)), n_tile_b);
    const size_t floor_n = std::max(n_bot, c_used);
    const size_t tail_n = idx_tail_layout_bytes(n, n_head, dim);
    const size_t bq_avail =
        (!vram_loan_reclaimed_ && D.b_q_loan_hi > D.b_q_loan_lo && D.b_q_reclaimed_hi < D.b_q_loan_hi)
            ? std::min(usable_bq, std::max(D.b_q_loan_lo, D.b_q_reclaimed_hi))
            : usable_bq;
    if (dense_arena_alias_enabled() && align256(floor_n) + tail_n <= bq_avail &&
        idx_apply_bq_view(&D, n, floor_n, n <= kNarrowTok, false)) {
      return true;
    }
  }
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  const uint32_t cap = std::max(n, D.i_cap_tok);
  for (void** p : {(void**)&D.i_q, (void**)&D.i_q8, (void**)&D.i_qs, (void**)&D.i_w,
                   (void**)&D.i_sc}) {
    if (*p && !D.is_bq_alias(*p) && !runtime_slab_owns(D, *p)) (void)hipFree(*p);
    *p = nullptr;
  }
  if (need_counts) {
    for (void** p : {(void**)&D.i_nc, (void**)&D.i_ncb}) {
      if (*p && !runtime_slab_owns(D, *p)) (void)hipFree(*p);
      *p = nullptr;
    }
    D.ncomp_idx.free();
    D.ncomp_idxb.free();
    D.i_cap_tok = 0u;
  }
  D.i_q8_bytes = 0;
  D.b_q_i_tail_off = 0u;
  D.i_tok_view = 0u;
  D.i_dec_mode = false;
  D.i_head_cap = n_head;
  D.i_dim_cap = dim;
  // The score plane is the only buffer here that scales with CONTEXT as well as the chunk —
  // [tokens][every candidate compressed row] — so it is capped rather than sized. Below the budget
  // nothing changes (one tile, one pass of batch_indexer's loop); above it the chunk is tiled.
  // 36 MiB keeps per-card scratch strictly <= 64 MiB and preserves >= 200 MiB free VRAM headroom
  // on production cards at 128K-262K context.
  i_tile_ = (uint32_t)std::min<size_t>(cap, std::max<size_t>(1, row ? kScoreBudget / row : cap));
  const size_t q_bytes = align256((size_t)cap * n_head * dim * sizeof(float));
  size_t q8_bytes = 0u, qs_bytes = 0u, w_bytes = 0u;
  const size_t tail_bytes = idx_tail_layout_bytes(cap, n_head, dim, &q8_bytes, &qs_bytes, &w_bytes);
  const size_t sc_bytes = align256((size_t)i_tile_ * row);
  const size_t bot_bytes = std::max(q_bytes, sc_bytes);
  const size_t head_floor = std::max(bot_bytes, c_used);
  const bool loan_clear_top =
      vram_loan_reclaimed_ || D.b_q_loan_hi <= D.b_q_loan_lo || D.b_q_reclaimed_hi >= D.b_q_loan_hi;
  const size_t bq_avail =
      loan_clear_top ? usable_bq : std::min(usable_bq, std::max(D.b_q_loan_lo, D.b_q_reclaimed_hi));
  const size_t n_tile_b = align256(
      std::min<size_t>(n, std::max<size_t>(1, row ? kScoreBudget / row : n)) * row);
  const size_t n_floor = std::max({align256((size_t)n * n_head * dim * sizeof(float)), n_tile_b, c_used});
  const size_t n_tail = idx_tail_layout_bytes(n, n_head, dim);
  // Persistent tail [i_q8, i_qs, i_w] sits at the top of b_q when the loan tail is clear, or
  // safely inside [0, bq_avail) below any un-reclaimed loan tail.
  if (dense_arena_alias_enabled() && D.b_q && loan_clear_top && tail_bytes <= usable_bq &&
      head_floor <= usable_bq - tail_bytes && idx_apply_bq_view(&D, cap, 0u, false, true)) {
  } else if (dense_arena_alias_enabled() && D.b_q && !loan_clear_top &&
             align256(n_floor) + n_tail <= bq_avail &&
             idx_apply_bq_view(&D, n, n_floor, n <= kNarrowTok, false)) {
  } else {
    if (hipMalloc(&D.i_q, (size_t)cap * n_head * dim * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc(&D.i_q8, (size_t)cap * n_head * dim) != hipSuccess) return false;
    D.i_q8_bytes = (size_t)cap * n_head * dim;
    if (hipMalloc(&D.i_qs, (size_t)cap * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc(&D.i_w, (size_t)cap * n_head * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc(&D.i_sc, (size_t)i_tile_ * row) != hipSuccess) return false;
    D.i_sc_bytes = sc_bytes;
    D.i_tok_view = cap;
  }
  if (need_counts) {
    auto* rt_items = static_cast<std::vector<RuntimeAllocItem>*>(rt_items_v);
    if (rt_items) {
      rt_items->push_back({reinterpret_cast<void**>(&D.i_nc), (size_t)cap * sizeof(uint32_t), false});
      rt_items->push_back({reinterpret_cast<void**>(&D.i_ncb), (size_t)cap * sizeof(uint32_t), false});
    } else {
      if (hipMalloc(&D.i_nc, (size_t)cap * sizeof(uint32_t)) != hipSuccess) return false;
      if (hipMalloc(&D.i_ncb, (size_t)cap * sizeof(uint32_t)) != hipSuccess) return false;
    }
    if (!D.ncomp_idx.fit((size_t)cap * sizeof(uint32_t), kRingCountBudget, D.id)) return false;
    // The same counts in BLOCKS, for the candidate pre-filter's select. Allocated whether or not the
    // model has one: two arrays of `cap` uint32 against branching this function on a config value.
    if (!D.ncomp_idxb.fit((size_t)cap * sizeof(uint32_t), kRingCountBudget, D.id)) return false;
    D.i_cap_tok = cap;
  }
  D.i_q_row_elems = n_head * dim;
  return true;
}

// The indexer's query projection, left ON DEVICE in i_q. Same GEMM batch_mv_host would run, minus
// the drain and the copy back — `idx_wq_b` is replicated, so this rank's shard is the whole matrix.
bool DenseGpu::batch_indexer_q(int32_t h, uint64_t rows, uint64_t cols, uint32_t n_head,
                               uint32_t dim, int32_t h_proj, uint64_t n_embd, float scale) {
  if (!b_nb_ || h < 0 || (size_t)h >= ent_.size()) return false;
  AFF_TRACE(23);
  const Entry& e = ent_[h];
  if (e.split != Split::Rep || rows != (uint64_t)n_head * dim) return false;
  // V4.1's head weights. On V4 the compressor issued them and this is -1; here they have to run on
  // the index-SOURCE layers, which are not the kv-source layers, so this hook is the only one that
  // sees all of them. Same Rep/shape contract the compressor applies on V4.
  if (h_proj >= 0) {
    if ((size_t)h_proj >= ent_.size()) return false;
    const Entry& ep = ent_[h_proj];
    if (ep.split != Split::Rep || ep.cols != n_embd || ep.rows < n_head) return false;
  }
  if (!ensure_by((uint32_t)std::max<uint64_t>(rows, n_head))) return false;
  const size_t R = impl_->dev.size();
  const bool flash_ok = a_dt_ == KvDtype::FP8R && a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u;
  const bool cand_ok = !cand_block_ || (idx_cand_gather_enabled() && cand_topk_cap_ > 0u && R == 2u &&
                                        impl_->dev[0].b_cand_ids && impl_->dev[0].b_cand_n &&
                                        impl_->dev[1].b_cand_ids && impl_->dev[1].b_cand_n);
  const bool tp_split_q = R == 2u && idx_tp_split_enabled() && b_live_ >= 64u &&
                          !b_allow_dense_ && flash_ok && cand_ok;
  b_idx_q_split_ = tp_split_q;
  b_idx_q_live_ = tp_split_q ? b_live_ : 0u;
  const uint32_t half = b_live_ >> 1;
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (!idx_grow(&D, b_live_, n_head, dim)) return false;
    const uint32_t rank_t0 = tp_split_q ? ((d == 0u) ? 0u : half) : 0u;
    const uint32_t rank_n = tp_split_q ? ((d == 0u) ? half : (b_live_ - half)) : b_nb_;
    bool qr_q8 = false;
    if (idx_wqb_fp8_enabled() && q8_ok(h, cols)) {
      uint8_t* tq8 = nullptr;
      float* tqs = nullptr;
      if (D.b_qr && D.q8_tail_src == D.b_qr && D.q8_tail_dim == (uint32_t)cols &&
          D.q8_tail_nb == b_nb_ && D.q8_tail_ptr && D.qs_tail_ptr) {
        D.q8_act = D.q8_tail_ptr; D.qs_act = D.qs_tail_ptr; D.q_active_dim = (uint32_t)cols;
        qr_q8 = true;
      } else if (quant_act_tail(d, (uint32_t)cols, b_nb_, &tq8, &tqs)) {
        if (b_nb_ <= kNarrowTok) {
          D.check_q8_loan_write("batch_indexer_q(q8_tail)", d, tq8, (size_t)b_nb_ * cols);
        }
        batch_quant_fp8_hip(D.b_qr, tq8, tqs, (uint32_t)cols, b_nb_, 0u, D.stream);
        D.q8_act = tq8; D.qs_act = tqs; D.q_active_dim = (uint32_t)cols;
        D.q8_tail_src = D.b_qr;
        D.q8_tail_dim = (uint32_t)cols;
        D.q8_tail_nb = b_nb_;
        D.q8_tail_ptr = tq8;
        D.qs_tail_ptr = tqs;
        qr_q8 = true;
      } else if (quant_act(d, D.b_qr, (uint32_t)cols)) {
        qr_q8 = true;
      }
    }
    if (qr_q8) {
      if (tp_split_q) {
        const uint8_t* const x8 = D.q8_act ? D.q8_act : D.q8;
        const float* const xs = D.qs_act ? D.qs_act : D.qs;
        const uint32_t xld = D.q_active_dim ? D.q_active_dim : D.q_dim;
        const uint32_t sxld = xld / 128u;
        batch_gemm_fp8_hip((const uint8_t*)e.sh[d].data, e.sh[d].scales,
                           x8 + (size_t)rank_t0 * xld, xs + (size_t)rank_t0 * sxld, D.b_y,
                           (uint32_t)rows, (uint32_t)cols, rank_n, 0u, 0u, D.stream, e.sh[d].ps,
                           xld, sxld);
        // Dim-major [rows][rank_n] out of the GEMM; transpose directly into token-major D.i_q[rank_t0..].
        batch_transpose_hip(D.b_y, D.i_q + (size_t)rank_t0 * rows, (uint32_t)rows, rank_n, 1,
                            D.stream);
      } else {
        batch_gemm_ent_q8(d, h, D.b_y, rows, cols);
        batch_transpose_hip(D.b_y, D.i_q, (uint32_t)rows, b_nb_, 1, D.stream);
      }
    } else {
      batch_gemm_ent(d, h, D.b_qr, D.b_y, rows, cols);
      // Dim-major [rows][nb] out of the GEMM; the indexer wants token-major [nb][rows].
      batch_transpose_hip(D.b_y, D.i_q, (uint32_t)rows, b_nb_, 1, D.stream);
    }
    if (h_proj >= 0) {
      // Reads `norm`, not qr — a different activation, hence a second GEMM — and the
      // 1/sqrt(dim*heads) folds into the transpose's store, exactly as batch_compress does it.
      const Entry& ep = ent_[h_proj];
      if (comp_idx_w8a8_enabled() && q8_ok(h_proj, n_embd) && quant_act(d, D.b_norm, (uint32_t)n_embd)) {
        if (tp_split_q) {
          const uint8_t* const x8 = D.q8_act ? D.q8_act : D.q8;
          const float* const xs = D.qs_act ? D.qs_act : D.qs;
          const uint32_t xld = D.q_active_dim ? D.q_active_dim : D.q_dim;
          const uint32_t sxld = xld / 128u;
          batch_gemm_fp8_hip((const uint8_t*)ep.sh[d].data, ep.sh[d].scales,
                             x8 + (size_t)rank_t0 * xld, xs + (size_t)rank_t0 * sxld, D.b_y,
                             n_head, (uint32_t)n_embd, rank_n, 0u, 0u, D.stream, ep.sh[d].ps,
                             xld, sxld);
          batch_scale_transpose_hip(D.b_y, D.i_w + (size_t)rank_t0 * n_head, n_head, rank_n, 1,
                                    scale, D.stream);
        } else {
          batch_gemm_ent_q8(d, h_proj, D.b_y, n_head, n_embd);
          batch_scale_transpose_hip(D.b_y, D.i_w, n_head, b_nb_, 1, scale, D.stream);
        }
      } else {
        batch_gemm_hip(ep.quant, shard_rows(ep.sh[d], ep.quant, 0), shard_scales(ep.sh[d], 0),
                       D.b_norm, D.b_y, n_head, (uint32_t)n_embd, b_nb_, D.stream);
        batch_scale_transpose_hip(D.b_y, D.i_w, n_head, b_nb_, 1, scale, D.stream);
      }
    }
  }
  return true;
}

// ---- the compressors, both of them, for a whole chunk -------------------------------------------
//
// Nine launches a layer: five GEMMs, four transposes, two compressors, two ring updates. The rows
// land in their final cache form and nothing crosses the bus in either direction. The per-token
// HOST walk this replaces was a quarter of the wall, most of it the device idling in a drain.
// See gpu/compressor_gpu.h for why the pooling was never sequential.
bool DenseGpu::compress_grow(void* devp, uint32_t layer, uint32_t ratio, uint32_t width,
                             uint32_t idx_width, bool idx_keys, void* rt_items_v,
                             void* hist_resets_v) {
  Impl::Dev& D = *(Impl::Dev*)devp;
  const uint32_t nl = (uint32_t)D.a_comp_s[slot_].size();
  if (layer >= nl) return false;
  // Shared per-layer state: sized ONCE. Re-running this when a second slot first touches the
  // layer would null pointers slot 0 already allocated.
  if (D.c_ratio.empty()) {
    D.c_ape.assign(nl, nullptr);  D.c_norm.assign(nl, nullptr);
    D.ci_ape.assign(nl, nullptr); D.ci_norm.assign(nl, nullptr);
    D.c_norm_uploaded.assign(nl, 0u);
    D.c_ratio.assign(nl, 0u);
  }
  // Per-sequence state: sized once PER SLOT, lazily, on that slot's first touch.
  if (D.c_hkv_s[slot_].empty()) {
    D.c_hkv_s[slot_].assign(nl, nullptr);  D.c_hsc_s[slot_].assign(nl, nullptr);
    D.ci_hkv_s[slot_].assign(nl, nullptr); D.ci_hsc_s[slot_].assign(nl, nullptr);
    D.a_idx8_s[slot_].assign(nl, nullptr); D.a_idxs_s[slot_].assign(nl, nullptr);
  }
  if (D.c_hkv_s[slot_][layer]) return true;
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  auto* rt_items = static_cast<std::vector<RuntimeAllocItem>*>(rt_items_v);
  auto* hist_resets = static_cast<std::vector<HistResetJob>*>(hist_resets_v);
  const uint32_t hist = comp_hist(ratio);
  const size_t hb = (size_t)hist * width * sizeof(float);
  if (rt_items && hist_resets) {
    rt_items->push_back({reinterpret_cast<void**>(&D.c_hkv_s[slot_][layer]), hb, false});
    rt_items->push_back({reinterpret_cast<void**>(&D.c_hsc_s[slot_][layer]), hb, false});
    if (idx_width) {
      const size_t ihb = (size_t)hist * idx_width * sizeof(float);
      rt_items->push_back({reinterpret_cast<void**>(&D.ci_hkv_s[slot_][layer]), ihb, false});
      rt_items->push_back({reinterpret_cast<void**>(&D.ci_hsc_s[slot_][layer]), ihb, false});
    }
    hist_resets->push_back(HistResetJob{slot_, layer, width, idx_width});
  } else {
    if (hipMalloc(&D.c_hkv_s[slot_][layer], hb) != hipSuccess) return false;
    if (hipMalloc(&D.c_hsc_s[slot_][layer], hb) != hipSuccess) return false;
    compressor_hist_reset_hip(D.c_hkv_s[slot_][layer], D.c_hsc_s[slot_][layer], width, hist,
                              D.stream);
    if (idx_width) {
      const size_t ihb = (size_t)hist * idx_width * sizeof(float);
      if (hipMalloc(&D.ci_hkv_s[slot_][layer], ihb) != hipSuccess) return false;
      if (hipMalloc(&D.ci_hsc_s[slot_][layer], ihb) != hipSuccess) return false;
      compressor_hist_reset_hip(D.ci_hkv_s[slot_][layer], D.ci_hsc_s[slot_][layer], idx_width,
                                hist, D.stream);
    }
  }
  if (idx_keys || idx_width) {
    const uint32_t irows = idx_compact_alloc_enabled() ? a_comp_rows_[layer] : a_maxcomp_;
    const size_t b8 = (size_t)irows * kIdxDim;
    const size_t bs = (size_t)irows * sizeof(float);
    size_t gran = 0u;
    const bool use_vmem = idx_vmem_enabled() && D.stream &&
                          VirtualSpan::granularity_for(D.id, &gran, nullptr) && gran > 0u;
    uint32_t init_rows =
        std::max<uint32_t>(1u, std::min<uint32_t>(irows, comp_rows_for(layer, a_init_pos_ ? a_init_pos_ : 1u)));
    if (kv_align_commit_enabled() && a_init_pos_ > 0u && a_init_pos_ < a_max_pos_ && use_vmem &&
        gran > 0u) {
      const uint32_t aligned = (uint32_t)(((size_t)init_rows * kIdxDim / gran) * (gran / kIdxDim));
      if (aligned > 0u && init_rows > aligned && (init_rows - aligned) <= 4u) init_rows = aligned;
    }
    bool synced_zero = false;
    if (use_vmem && b8 > gran && slot_ < D.a_idx8_span_s.size() &&
        layer < D.a_idx8_span_s[slot_].size()) {
      std::string verr;
      if (!D.a_idx8_span_s[slot_][layer].reserve(D.id, b8, &verr) ||
          !D.a_idx8_span_s[slot_][layer].commit_to((size_t)init_rows * kIdxDim, D.stream, &verr))
        return false;
      D.a_idx8_s[slot_][layer] = static_cast<uint8_t*>(D.a_idx8_span_s[slot_][layer].ptr());
      st_.kv_bytes += D.a_idx8_span_s[slot_][layer].committed();
      synced_zero = true;
    } else if (rt_items) {
      rt_items->push_back({reinterpret_cast<void**>(&D.a_idx8_s[slot_][layer]), b8, true});
    } else {
      if (hipMalloc(&D.a_idx8_s[slot_][layer], b8) != hipSuccess) return false;
    }
    if (use_vmem && bs > gran && slot_ < D.a_idxs_span_s.size() &&
        layer < D.a_idxs_span_s[slot_].size()) {
      std::string verr;
      if (!D.a_idxs_span_s[slot_][layer].reserve(D.id, bs, &verr) ||
          !D.a_idxs_span_s[slot_][layer].commit_to((size_t)init_rows * sizeof(float), D.stream, &verr))
        return false;
      D.a_idxs_s[slot_][layer] = static_cast<float*>(D.a_idxs_span_s[slot_][layer].ptr());
      st_.kv_bytes += D.a_idxs_span_s[slot_][layer].committed();
      synced_zero = true;
    } else if (rt_items) {
      rt_items->push_back({reinterpret_cast<void**>(&D.a_idxs_s[slot_][layer]), bs, true});
    } else {
      if (hipMalloc(&D.a_idxs_s[slot_][layer], bs) != hipSuccess) return false;
    }
    if (synced_zero) AFF_HIP_CHECK(hipStreamSynchronize(D.stream));
  }
  D.c_ratio[layer] = ratio;
  return true;
}

bool DenseGpu::upload_comp_norms(void* devp, const Model::CompressArgs& a, uint32_t cw,
                                 uint32_t iw, bool has_idx, void* stream) {
  Impl::Dev& D = *(Impl::Dev*)devp;
  hipStream_t st = (hipStream_t)stream;
  if (D.c_norm_uploaded.size() <= a.layer)
    D.c_norm_uploaded.resize(D.a_comp_s[slot_].size(), 0u);
  if (D.c_norm_uploaded[a.layer]) return true;
  if (!D.c_norm[a.layer] &&
      hipMalloc(&D.c_norm[a.layer], (size_t)a.width * sizeof(float)) != hipSuccess)
    return false;
  AFF_HIP_CHECK(hipMemcpyAsync(D.c_norm[a.layer], a.norm, (size_t)a.width * sizeof(float),
                               hipMemcpyHostToDevice, st));
  if (a.ape) {
    const size_t ab = (size_t)a.ratio * cw * sizeof(float);
    if (!D.c_ape[a.layer] && hipMalloc(&D.c_ape[a.layer], ab) != hipSuccess) return false;
    AFF_HIP_CHECK(hipMemcpyAsync(D.c_ape[a.layer], a.ape, ab, hipMemcpyHostToDevice, st));
  }
  if (a.h_idx_wk >= 0) {
    if (!D.ci_norm[a.layer] &&
        hipMalloc(&D.ci_norm[a.layer], (size_t)a.idx_dim * sizeof(float)) != hipSuccess)
      return false;
    AFF_HIP_CHECK(hipMemcpyAsync(D.ci_norm[a.layer], a.idx_k_norm,
                                 (size_t)a.idx_dim * sizeof(float), hipMemcpyHostToDevice, st));
  }
  if (has_idx) {
    if (!D.ci_norm[a.layer] &&
        hipMalloc(&D.ci_norm[a.layer], (size_t)a.idx_dim * sizeof(float)) != hipSuccess)
      return false;
    AFF_HIP_CHECK(hipMemcpyAsync(D.ci_norm[a.layer], a.inorm,
                                 (size_t)a.idx_dim * sizeof(float), hipMemcpyHostToDevice, st));
    if (a.iape) {
      const size_t iab = (size_t)a.ratio * iw * sizeof(float);
      if (!D.ci_ape[a.layer] && hipMalloc(&D.ci_ape[a.layer], iab) != hipSuccess) return false;
      AFF_HIP_CHECK(hipMemcpyAsync(D.ci_ape[a.layer], a.iape, iab, hipMemcpyHostToDevice, st));
    }
  }
  D.c_norm_uploaded[a.layer] = 1u;
  return true;
}

void DenseGpu::set_kv_owner(const uint32_t* owner, uint32_t n) {
  kv_owner_.assign(owner, owner + n);
}

void DenseGpu::set_idx_owner(const uint32_t* owner, uint32_t n) {
  idx_owner_.assign(owner, owner + n);
}

// ---- V4.1's index keys --------------------------------------------------------------------------
//
// V4 gave every indexed layer a second compressor and the key row fell out of it. V4.1 has none:
// the indexer projects the KV compressor's own pre-RoPE latent with `wk`, norms it, rotates it at
// the group's position and fp4s it. So the key build is two steps behind the pool rather than
// beside it, and it runs on the kv-SOURCE layers only — the index sources that own no cache score
// these same rows with their own queries.
//
// `wk` is the one compressor-adjacent matrix whose input is NOT `norm`: it reads the pooled latent,
// so its column count is the attention head width. Checked here rather than in the n_embd loop that
// covers the others, which would reject it for having the wrong shape when the shape is right.
bool DenseGpu::v41_idx_ok(const Model::CompressArgs& a) const {
  if (a.h_idx_wk < 0) return true;                 // V4, or a V4.1 layer that owns no keys
  if (!a.idx_k_norm) return false;                 // the norm is not optional; see idx_key_kernel
  if ((size_t)a.h_idx_wk >= ent_.size()) return false;
  const Entry& e = ent_[a.h_idx_wk];
  // Replicated for the same reason the rest of the compressor is: the key cache is whole rows and
  // every card scores against all of them, so a Row split would be half a key per card.
  return e.split == Split::Rep && e.cols == a.width && e.rows >= a.idx_dim;
}

void DenseGpu::build_v41_keys(void* devp, size_t rank, const Model::CompressArgs& a,
                              uint32_t n_out, void* stream) {
  if (!n_out || a.h_idx_wk < 0) return;
  Impl::Dev& D = *(Impl::Dev*)devp;
  hipStream_t st = (hipStream_t)stream;
  const Entry& e = ent_[a.h_idx_wk];
  // Dim-major [width][n_out] in, dim-major [idx_dim][n_out] out — compress_kernel wrote the latent
  // in the layout this reads precisely so that no transpose sits between them.
  if (comp_idx_w8a8_enabled() && n_out > 1u && b_cap_ >= n_out && q8_ok(a.h_idx_wk, a.width)) {
    uint8_t* tq8 = nullptr;
    float* tqs = nullptr;
    if (quant_act_tail(rank, a.width, n_out, &tq8, &tqs)) {
      batch_quant_fp8_hip(D.c_lat, tq8, tqs, a.width, n_out, 0u, st);
      batch_gemm_fp8_hip((const uint8_t*)e.sh[rank].data, e.sh[rank].scales, tq8, tqs, D.ci_ky,
                         a.idx_dim, a.width, n_out, 0u, 0u, st, e.sh[rank].ps, a.width,
                         a.width / 128u);
    } else if (q_slot(rank, a.width)) {
      if (b_nb_ <= kNarrowTok && D.q8_loan_hi > D.q8_loan_lo && !vram_loan_reclaimed_) {
        D.check_q8_loan_write("build_v41_keys(q8)", rank, D.q8, (size_t)n_out * a.width);
      }
      D.q8_src = nullptr;
      D.clear_q8_tail();
      norm_q8_invalidate(D.id, D.b_norm);
      batch_quant_fp8_hip(D.c_lat, D.q8, D.qs, a.width, n_out, 0u, st);
      batch_gemm_fp8_hip((const uint8_t*)e.sh[rank].data, e.sh[rank].scales, D.q8, D.qs, D.ci_ky,
                         a.idx_dim, a.width, n_out, 0u, 0u, st, e.sh[rank].ps, a.width,
                         a.width / 128u);
    } else {
      batch_gemm_hip(e.quant, shard_rows(e.sh[rank], e.quant, 0), shard_scales(e.sh[rank], 0),
                     D.c_lat, D.ci_ky, a.idx_dim, a.width, n_out, st);
    }
  } else {
    batch_gemm_hip(e.quant, shard_rows(e.sh[rank], e.quant, 0), shard_scales(e.sh[rank], 0),
                   D.c_lat, D.ci_ky, a.idx_dim, a.width, n_out, st);
  }
  // Into the SAME key cache and scale plane V4's mode-1 compressor writes, in the same format, so
  // indexer_scores_hip cannot tell the two apart — which is the point.
  idx_key_rows_hip(D.ci_ky, D.ci_norm[a.layer], D.a_idx8_s[slot_][a.layer],
                   D.a_idxs_s[slot_][a.layer], a.idx_dim, a.idx_slot0, n_out, a.idx_dim, a.ratio,
                   a.n_rot, a.rope, a.eps, st);
}

bool DenseGpu::batch_compress(const Model::CompressArgs& a) {
  if (!b_nb_ || !a.n || !a.ratio || (a.ratio & (a.ratio - 1u)) || !attn_ok_) return false;
  if (a.h_kv < 0) return false;
  // V4.1's ratio-1 layers have no gate projection: one position a group, so the pool IS the
  // projection. Everything below that touches the score half is conditioned on this.
  const bool gated = a.h_sc >= 0;
  const bool has_idx = a.h_ikv >= 0 && a.h_isc >= 0;      // ratio 4 only
  if (has_idx && a.idx_dim != kIdxDim) return false;
  if (a.layer >= impl_->dev[0].a_comp_s[slot_].size()) return false;
  // This layer's own allocation for the KV half; the indexer half exists only on ratio-4 layers and
  // those are the widest, so a_maxcomp_ is exactly right for it.
  if (a.slot0 + a.n_out > a_comp_rows_[a.layer]) return false;
  // V4.1 emits one key per compressed row off `wk`, so its bound is the same one — stated
  // explicitly rather than left to the fact that idx_slot0 tracks slot0 on that path.
  if ((has_idx || a.h_idx_wk >= 0) && a.idx_slot0 + a.n_out > a_maxcomp_) return false;
  AFF_TRACE(32);
  const uint32_t cw = comp_width(a.ratio, a.width);
  const uint32_t iw = has_idx ? comp_width(a.ratio, a.idx_dim) : 0u;
  // Replicated on purpose: the pool needs whole rows and both cards must reach the same compressed
  // cache, so a row split would mean an exchange per layer to reassemble what neither card can use
  // half of. Checked rather than assumed — a Row split here is silently half a key.
  const int32_t hs[5] = {a.h_kv, a.h_sc, a.h_ikv, a.h_isc, a.h_iproj};
  const uint64_t rws[5] = {cw, cw, iw, iw, a.idx_heads};
  for (int i = 0; i < 5; ++i) {
    if (hs[i] < 0) continue;
    if ((size_t)hs[i] >= ent_.size() || ent_[hs[i]].split != Split::Rep) return false;
    if (ent_[hs[i]].cols != a.n_embd || ent_[hs[i]].rows < rws[i]) return false;
  }
  // V4.1's `wk` is checked apart because it is the one compressor-adjacent matrix that does NOT
  // read `norm`: its input is the pooled latent, so its column count is the head width and not
  // n_embd. Replicated for the same reason as the rest — every card needs the whole key row.
  if (!v41_idx_ok(a)) return false;
  const uint32_t need_y =
      std::max<uint32_t>(a.idx_heads, (gated ? 2u : 1u) * cw + (has_idx ? 2u * iw : 0u));
  if (!ensure_by(need_y)) return false;

  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    hipStream_t st = D.stream;
    if (!compress_grow(&D, a.layer, a.ratio, cw, iw, a.h_idx_wk >= 0)) return false;
    // One arena for every layer, sized from the widest: the ratio-4 layers carry both halves of the
    // projection in one row and the ratio-128 layers half of that.
    if (!ensure_comp_scratch(D, b_nb_, a_width_, kIdxDim, gated, has_idx, 0u, nullptr)) return false;
    if (!upload_comp_norms(&D, a, cw, iw, has_idx, st)) return false;

    // GEMMs into one dim-major staging block, then transposes: the pool indexes by POSITION, so it
    // wants token-major, and the transpose is the same one batch_indexer_q uses.
    struct Job { int32_t h; uint32_t rows; float* dst; };
    // The gate half is skipped entirely when the layer has none (V4.1 ratio 1), so the list is
    // built rather than indexed: an empty slot in the middle would shift every later offset.
    Job job[4];
    int nj = 0;
    job[nj++] = {a.h_kv, cw, D.c_kv};
    if (gated) job[nj++] = {a.h_sc, cw, D.c_sc};
    if (has_idx) { job[nj++] = {a.h_ikv, iw, D.ci_kv}; job[nj++] = {a.h_isc, iw, D.ci_sc}; }
    // ONE launch when they agree on a format, which they do — all four are the same container's
    // compressor tensors. Four small GEMMs against one activation is exactly the shape that reads
    // well under its streaming rate apart and at the ceiling fused.
    uint64_t off = 0;
    BatchGemmJob bj[4];
    bool one = b_nb_ <= kNarrowTok;
    for (int i = 0; i < nj && one; ++i) {
      const Entry& e = ent_[job[i].h];
      one = e.quant == ent_[job[0].h].quant && e.quant != AFF_F32;
      bj[i] = {shard_rows(e.sh[d], e.quant, 0), shard_scales(e.sh[d], 0), D.b_y + off * b_nb_,
               job[i].rows};
      off += job[i].rows;
    }
    if (!one || !batch_gemm_multi_hip(ent_[job[0].h].quant, bj, (uint32_t)nj, D.b_norm,
                                      (uint32_t)a.n_embd, b_nb_, false, st)) {
      const bool w8a8_try = comp_idx_w8a8_enabled();
      bool have_norm_q8 = false;
      off = 0;
      for (int i = 0; i < nj; ++i) {
        const Entry& e = ent_[job[i].h];
        if (w8a8_try && q8_ok(job[i].h, a.n_embd) &&
            (have_norm_q8 || (have_norm_q8 = quant_act(d, D.b_norm, (uint32_t)a.n_embd)))) {
          batch_gemm_ent_q8(d, job[i].h, D.b_y + off * b_nb_, job[i].rows, a.n_embd);
        } else {
          batch_gemm_hip(e.quant, shard_rows(e.sh[d], e.quant, 0), shard_scales(e.sh[d], 0),
                         D.b_norm, D.b_y + off * b_nb_, job[i].rows, (uint32_t)a.n_embd, b_nb_,
                         st);
        }
        off += job[i].rows;
      }
    }
    off = 0;
    {
      const float* tsrc[4]; float* tdst[4]; uint32_t tn[4];
      for (int i = 0; i < nj; ++i) {
        tsrc[i] = D.b_y + off * b_nb_; tdst[i] = job[i].dst; tn[i] = job[i].rows;
        off += job[i].rows;
      }
      batch_transpose_multi_hip(tsrc, tdst, tn, (uint32_t)nj, b_nb_, st);
    }
    // The indexer's per-token head weights, with its 1/sqrt(dim*heads) folded in here rather than
    // in a host loop over 64 floats a token.
    if (a.h_iproj >= 0 && a.idx_heads) {
      if (!idx_grow(&D, b_live_, a.idx_heads, a.idx_dim)) return false;
      const Entry& e = ent_[a.h_iproj];
      if (comp_idx_w8a8_enabled() && q8_ok(a.h_iproj, a.n_embd) &&
          quant_act(d, D.b_norm, (uint32_t)a.n_embd)) {
        batch_gemm_ent_q8(d, a.h_iproj, D.b_y, a.idx_heads, a.n_embd);
      } else {
        batch_gemm_hip(e.quant, shard_rows(e.sh[d], e.quant, 0), shard_scales(e.sh[d], 0), D.b_norm,
                       D.b_y, a.idx_heads, (uint32_t)a.n_embd, b_nb_, st);
      }
      batch_scale_transpose_hip(D.b_y, D.i_w, a.idx_heads, b_nb_, 1, a.iscale, st);
    }

    if (a.n_out) {
      CompressJob c{};
      c.kv = D.c_kv; c.sc = gated ? D.c_sc : nullptr;   // null sc = weight every candidate equally
      c.hist_kv = D.c_hkv_s[slot_][a.layer]; c.hist_sc = D.c_hsc_s[slot_][a.layer];
      c.ape = D.c_ape[a.layer]; c.norm = D.c_norm[a.layer];
      c.out = D.a_comp_s[slot_][a.layer];
      c.out_stride = kv_row_bytes(a_dt_, a_width_, a_rot_);
      c.slot0 = a.slot0; c.head_dim = a.width;
      // V4.1: publish the pre-RoPE latent so `wk` can run over it below.
      c.lat = (a.h_idx_wk >= 0) ? D.c_lat : nullptr;
      compressor_rows_hip(0, c, a.n, a.pos0, a.ratio, a.n_out, a.n_rot, a.rope, a.eps, st);
      if (a.h_idx_wk >= 0) build_v41_keys(&D, d, a, a.n_out, st);

      if (has_idx) {
        CompressJob i{};
        i.kv = D.ci_kv; i.sc = D.ci_sc;
        i.hist_kv = D.ci_hkv_s[slot_][a.layer]; i.hist_sc = D.ci_hsc_s[slot_][a.layer];
        i.ape = D.ci_ape[a.layer]; i.norm = D.ci_norm[a.layer];
        i.out = D.a_idx8_s[slot_][a.layer]; i.out_scale = D.a_idxs_s[slot_][a.layer];
        i.out_stride = a.idx_dim;
        i.slot0 = a.idx_slot0; i.head_dim = a.idx_dim;
        compressor_rows_hip(1, i, a.n, a.pos0, a.ratio, a.n_out, a.n_rot, a.rope, a.eps, st);
      }
    }
    // AFTER the compressors, on the same stream: the window they read is the window this
    // overwrites, and stream order is the whole reason that is safe.
    const uint32_t hist = comp_hist(a.ratio);
    compressor_hist2_hip(D.c_kv, gated ? D.c_sc : nullptr, D.c_hkv_s[slot_][a.layer],
                         D.c_hsc_s[slot_][a.layer], cw,
                         has_idx ? D.ci_kv : nullptr, has_idx ? D.ci_sc : nullptr,
                         has_idx ? D.ci_hkv_s[slot_][a.layer] : nullptr,
                         has_idx ? D.ci_hsc_s[slot_][a.layer] : nullptr, iw, a.n, a.pos0, hist, st);
  }
  ++st_.calls;
  return true;
}

// The same two compressors for ONE token, on the decode path. It has to be the same implementation
// rather than an equivalent one: the cross-chunk window lives in VRAM, so a decode walking a
// host-side copy would pool over a state prefill stopped updating — a plausible continuation from
// the wrong eight positions, not a crash.
//
// At n = 1 a dim-major GEMM result IS token-major, so the four projections go straight from d_y
// into the kernel with no transpose.
// ---- Engram -------------------------------------------------------------------------------------
//
// The n-gram lookup, projected and written into the hidden state. What arrives from the host is the
// dequantised table rows -- `n_cols * head_dim` floats a token, 24 KiB here -- and everything after
// that stays on device: one GEMM against `engram_wkv` and one gate kernel over the state.
//
// ⚠️ The GEMM is the reason prefill must batch. `engram_wkv` is 25,600 x 6,144 FP8 = 157 MiB, and a
// per-token matvec re-reads all of it every token: at 1,408 tokens that is 221 GiB a layer a chunk,
// which is a quarter of a second of pure weight traffic where the batched form reads it once. So
// the tile below is a real tile, not a convenience.
static constexpr uint32_t kEngramTileMax = 512u;

static void engram_buf_bytes(uint32_t tile, uint32_t in_dim, uint32_t out_dim, bool raw_mxfp8,
                             size_t* raw_in, size_t* raw_out, size_t* raw_stg,
                             bool allow_native_b32 = true) {
  if (raw_mxfp8) {
    if (allow_native_b32 && engram_native_b32_enabled() && (in_dim % 512u) == 0u) {
      *raw_in = 0u;
    } else {
      const size_t qs_off = ((size_t)tile * in_dim + 15u) & ~size_t(15u);
      *raw_in = qs_off + (size_t)tile * ((size_t)in_dim / 128u) * sizeof(float);
    }
    *raw_stg = (size_t)tile * ((size_t)in_dim + (size_t)(in_dim / 32u));
  } else {
    *raw_in = (size_t)in_dim * tile * sizeof(float);
    *raw_stg = (size_t)in_dim * tile * sizeof(float);
  }
  *raw_out = (size_t)out_dim * tile * sizeof(float);
}

bool DenseGpu::engram_grow(void* devp, uint32_t tile, uint32_t in_dim, uint32_t out_dim,
                           bool raw_mxfp8, bool allow_native_b32) {
  Impl::Dev& D = *(Impl::Dev*)devp;
  if (!D.ev_eng || !D.ev_eng_done) {
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    if (!D.ev_eng) AFF_HIP_CHECK(hipEventCreateWithFlags(&D.ev_eng, hipEventDisableTiming));
    if (!D.ev_eng_done) AFF_HIP_CHECK(hipEventCreateWithFlags(&D.ev_eng_done, hipEventDisableTiming));
  }
  if (engram_64wg_enabled() && impl_->dev.size() == 2u && !impl_->draft_graph_capturing &&
      (!D.eng_fg_rx || !D.eng_fg_flag || !D.eng_fg_done_flag || !D.eng_seq)) {
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    if (!D.eng_fg_rx || !D.eng_fg_flag || !D.eng_fg_done_flag) {
      (void)p2p_fg_slab_alloc_dev(D, false, false, false, false, nullptr, /*need_eng=*/true);
    }
    if (!D.eng_seq) {
      RuntimeAllocItem eng_items[1] = {
          {reinterpret_cast<void**>(&D.eng_seq), 4u * sizeof(unsigned long long), true},
      };
      (void)runtime_slab_alloc(D, eng_items, 1u, "engram p2p seq", nullptr, false);
    }
  }
  const bool want_narrow = (tile <= kNarrowTok);
  const uint32_t eff_tile = want_narrow ? kNarrowTok : tile;
  size_t raw_in = 0, raw_out = 0, raw_stg = 0;
  // Decode (tile <= kNarrowTok) packs compactly inside b_q below any loaned decode slots and stays
  // valid for both f32 and raw_mxfp8 paths without relayout (~2.3 MiB <= 64 MiB guard).
  engram_buf_bytes(eff_tile, in_dim, out_dim, want_narrow ? false : raw_mxfp8, &raw_in, &raw_out,
                   &raw_stg, allow_native_b32);
  const bool alias_bq = (D.e_in && D.is_bq_alias(D.e_in)) ||
                        (D.e_out && D.is_bq_alias(D.e_out)) ||
                        (D.e_stage_buf[0] && D.is_bq_alias(D.e_stage_buf[0])) ||
                        (D.e_stage_buf[1] && D.is_bq_alias(D.e_stage_buf[1]));
  const bool mode_ok = (!alias_bq || D.e_narrow == want_narrow);
  if (mode_ok && D.e_tile >= eff_tile && (raw_in == 0u || D.e_in) && D.e_out &&
      D.e_stage_buf[0] && D.e_stage_buf[1] &&
      D.e_in_bytes >= raw_in && D.e_out_bytes >= raw_out && D.e_stg_bytes >= raw_stg)
    return true;
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  if (D.e_stage_buf[1] && D.e_stage_buf[1] != D.e_stage_buf[0] && !D.is_bq_alias(D.e_stage_buf[1])) {
    (void)hipFree(D.e_stage_buf[1]);
  }
  D.e_stage_buf[1] = nullptr;
  if (D.e_stage_buf[0] && !D.is_bq_alias(D.e_stage_buf[0])) (void)hipFree(D.e_stage_buf[0]);
  D.e_stage_buf[0] = nullptr;
  D.e_stage = nullptr;
  D.e_stage_idx = 0u;
  for (void** p : {(void**)&D.e_in, (void**)&D.e_out}) {
    if (*p && !D.is_bq_alias(*p)) (void)hipFree(*p);
    *p = nullptr;
  }
  D.e_tile = 0u;
  D.e_in_bytes = D.e_out_bytes = D.e_stg_bytes = 0u;
  D.e_narrow = false;
  const size_t b_in = align256(raw_in);
  const size_t b_out = align256(raw_out);
  const size_t b_stg = align256(raw_stg);
  const size_t usable_bq =
      (D.b_q && D.b_q_floats) ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u)) : 0u;
  const size_t bq_limit =
      (want_narrow && D.b_q_loan_hi > D.b_q_loan_lo) ? std::min(usable_bq, D.b_q_loan_lo)
                                                     : usable_bq;
  // Engram runs before hc_pre/attn_qkv/compress/indexer, so all other b_q sub-allocations are dead.
  if (dense_arena_alias_enabled() && D.b_q && b_in + b_out + 2u * b_stg <= bq_limit) {
    uint8_t* const base = reinterpret_cast<uint8_t*>(D.b_q);
    D.e_in = b_in ? reinterpret_cast<float*>(base) : nullptr;
    D.e_out = reinterpret_cast<float*>(base + b_in);
    D.e_stage_buf[0] = reinterpret_cast<float*>(base + b_in + b_out);
    D.e_stage_buf[1] = reinterpret_cast<float*>(base + b_in + b_out + b_stg);
    D.e_stage = D.e_stage_buf[0];
    D.e_narrow = want_narrow;
  } else if (dense_arena_alias_enabled() && D.b_q && b_in + b_out + b_stg <= bq_limit) {
    uint8_t* const base = reinterpret_cast<uint8_t*>(D.b_q);
    D.e_in = b_in ? reinterpret_cast<float*>(base) : nullptr;
    D.e_out = reinterpret_cast<float*>(base + b_in);
    D.e_stage_buf[0] = reinterpret_cast<float*>(base + b_in + b_out);
    D.e_stage_buf[1] = D.e_stage_buf[0];
    D.e_stage = D.e_stage_buf[0];
    D.e_narrow = want_narrow;
  } else {
    if (raw_in > 0u && hipMalloc(&D.e_in, raw_in) != hipSuccess) return false;
    if (hipMalloc(&D.e_out, raw_out) != hipSuccess) return false;
    // Token-major staging, because that is how the host gathers rows; a transpose lands it dim-major
    // for the GEMM. At one token the two layouts are the same and the transpose is skipped.
    if (hipMalloc(&D.e_stage_buf[0], raw_stg) != hipSuccess) return false;
    if (!want_narrow && hipMalloc(&D.e_stage_buf[1], raw_stg) == hipSuccess) {
      // Double-buffered H2D staging across tiles.
    } else {
      D.e_stage_buf[1] = D.e_stage_buf[0];
    }
    D.e_stage = D.e_stage_buf[0];
  }
  D.e_tile = eff_tile;
  D.e_in_bytes = raw_in;
  D.e_out_bytes = raw_out;
  D.e_stg_bytes = raw_stg;
  return true;
}

bool DenseGpu::engram_reserve(uint32_t tile, uint32_t in_dim, uint32_t out_dim) {
  if (!impl_ || !tile || !in_dim || !out_dim) return false;
  tile = std::min(tile, kEngramTileMax);
  e_in_dim_ = in_dim;
  e_out_dim_ = out_dim;
  e_raw_mxfp8_ = true;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    AFF_HIP_CHECK(aff_set_device_force(impl_->dev[d].id));
    if (!engram_grow(&impl_->dev[d], tile, in_dim, out_dim, true)) return false;
  }
  return true;
}

void* DenseGpu::engram_stage_claim(size_t bytes, size_t layer_slot) {
  (void)layer_slot;
  if (!impl_ || !bytes || impl_->dev.empty()) return nullptr;
  const bool narrow = (bytes <= (256u << 10));
  SharedStageRing& ring = narrow ? impl_->eng_dec : impl_->eng;
  const size_t fit_bytes = narrow ? std::max<size_t>(bytes, 256u << 10) : bytes;
  const size_t budget = narrow ? kRingPlaneBudget : kEngRingBudget;
  uint32_t eng_es = 0;
  uint8_t* pin = nullptr;
  {
    std::lock_guard<std::mutex> lk(ring.mu);
    if (!ring.fit(fit_bytes, budget, impl_->dev)) return nullptr;
    pin = ring.claim(&eng_es);
  }
  if (!pin) return nullptr;
  AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(ring.wait(eng_es)));
  return pin;
}

bool DenseGpu::engram_impl(int32_t h_wkv, int32_t qk_vec, const void* rows, bool raw_mxfp8,
                           uint32_t n, uint32_t in_dim, uint32_t n_embd, uint32_t n_hc, float eps,
                           bool batched) {
  if (!attn_ok_ || h_wkv < 0 || (size_t)h_wkv >= ent_.size() || !n || !in_dim || !rows)
    return false;
  if (qk_vec < 0 || (size_t)qk_vec >= n_vec_) return false;
  AFF_TRACE(33);
  const Entry& e = ent_[h_wkv];
  const uint64_t out_dim = (uint64_t)(n_hc + 1u) * n_embd;
  if ((e.split != Split::Rep && e.split != Split::Row) || e.cols != in_dim || e.rows < out_dim)
    return false;
  if (raw_mxfp8 && (!engram_fp8_enabled() || !engram_raw_h2d_enabled() ||
                    e.quant != AFF_FP8_E4M3 || (in_dim % 128u) != 0u))
    return false;
  if (!batched) aff_invalidate_tls_device();
  e_in_dim_ = in_dim;
  e_out_dim_ = (uint32_t)out_dim;
  e_raw_mxfp8_ = raw_mxfp8;
  const size_t R = impl_->dev.size();
  const bool row_sharded = (e.split == Split::Row) && (R > 1u);
  uint64_t r0[kMaxRanks] = {}, nr[kMaxRanks] = {};
  bool all_rel_r_aligned = true;
  for (size_t d = 0; d < R; ++d) {
    if (e.split == Split::Row) {
      row_band(e.sh[d], out_dim, &r0[d], &nr[d]);
      if (nr[d] && ((r0[d] - e.sh[d].row0) % 128u) != 0u) all_rel_r_aligned = false;
    } else {
      r0[d] = 0u;
      nr[d] = out_dim;
    }
  }
  const bool native_b32 = raw_mxfp8 && engram_fp8_enabled() && engram_raw_h2d_enabled() &&
                          (e.quant == AFF_FP8_E4M3) && engram_native_b32_enabled() &&
                          ((in_dim % 512u) == 0u) && all_rel_r_aligned;
  uint32_t tile = std::min(n, kEngramTileMax);
  if (raw_mxfp8) {
    const uint32_t cand_tile = std::min(n, engram_tile_max_cfg());
    if (cand_tile > tile && dense_arena_alias_enabled()) {
      size_t ri = 0, ro = 0, rs = 0;
      engram_buf_bytes(cand_tile, in_dim, (uint32_t)out_dim, true, &ri, &ro, &rs,
                       all_rel_r_aligned);
      const size_t need = align256(ri) + align256(ro) + 2u * align256(rs);
      bool all_fit = true;
      for (size_t d = 0; d < R; ++d) {
        const Impl::Dev& D = impl_->dev[d];
        const size_t usable_bq =
            (D.b_q && D.b_q_floats) ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u)) : 0u;
        if (!D.b_q || need > usable_bq) {
          all_fit = false;
          break;
        }
      }
      if (all_fit) tile = cand_tile;
    }
  }
  const uint32_t hc_stride = batched ? b_nb_ : n;
  const size_t token_bytes = raw_mxfp8 ? ((size_t)in_dim + (size_t)(in_dim / 32u))
                                       : (size_t)in_dim * sizeof(float);
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (!engram_grow(&D, tile, in_dim, (uint32_t)out_dim, raw_mxfp8, all_rel_r_aligned))
      return false;
    if (tile <= kNarrowTok &&
        (D.overlaps_bq_loan(D.e_in, D.e_in_bytes) || D.overlaps_bq_loan(D.e_out, D.e_out_bytes) ||
         D.overlaps_bq_loan(D.e_stage_buf[0], D.e_stg_bytes) ||
         D.overlaps_bq_loan(D.e_stage_buf[1], D.e_stg_bytes))) {
      aff::ui::fatal("fatal: decode engram buffers overlap vram_loan range on dev %zu "
                     "(tile=%u loan=[0x%zx, 0x%zx))\n",
                     d, tile, D.b_q_loan_lo, D.b_q_loan_hi);
      std::abort();
    }
    if (!(batched ? (void*)D.b_hc : (void*)D.d_hc)) return false;
    if (batched) {
      D.b_ar_precollapsed = false;
      D.b_ar_npart = 0;
    }
  }
  if (tile > kNarrowTok) {
    reclaim_vram_loan_for_engram();
  }
  const uint64_t vband = (uint64_t)n_hc * n_embd;
  const uint64_t part_rows = 3ull * n_hc;
  uint64_t part_loc_off[kMaxRanks] = {}, part_peer_off[kMaxRanks] = {};
  bool split_gate = row_sharded && engram_split_gate_enabled() && R == 2u &&
                    nr[0] > 0u && nr[1] > 0u && n_hc <= 8u &&
                    ((r0[0] + nr[0] <= r0[1]) || (r0[1] + nr[1] <= r0[0]));
  if (split_gate) {
    for (size_t d = 0; d < 2u; ++d) {
      const size_t p = 1u - d;
      const uint64_t pk_lo = r0[p];
      const uint64_t pk_hi = std::min<uint64_t>(r0[p] + nr[p], vband);
      if (pk_hi <= pk_lo || (pk_hi - pk_lo) < 2ull * part_rows) {
        split_gate = false;
        break;
      }
      part_loc_off[d] = pk_lo;
      part_peer_off[d] = pk_lo + part_rows;
    }
  }
  const uint64_t v_rows = n_embd;
  size_t v_owner = R;
  if (split_gate) {
    for (size_t d = 0; d < 2u; ++d) {
      if (r0[d] <= vband && r0[d] + nr[d] >= out_dim) {
        v_owner = d;
        break;
      }
    }
  }
  const size_t v_peer = (v_owner < 2u) ? (1u - v_owner) : 0u;
  const bool bf16_p2p_ok =
      engram_bf16_p2p_enabled() && split_gate && batched && v_owner < 2u &&
      (part_peer_off[v_owner] + part_rows <= r0[v_owner]) &&
      (r0[v_owner] - (part_peer_off[v_owner] + part_rows) >= (v_rows + 1u) / 2u);
  const uint32_t max_tile_nt = std::min(tile, n);
  const size_t max_part_rx = align256((size_t)part_rows * max_tile_nt * sizeof(float));
  const size_t max_v_rx = std::max<size_t>(
      (bf16_p2p_ok && max_tile_nt >= 2u) ? ((size_t)v_rows * max_tile_nt * sizeof(uint16_t))
                                         : ((size_t)v_rows * max_tile_nt * sizeof(float)),
      (size_t)v_rows * sizeof(float));
  const bool use_bar_p2p =
      row_sharded && split_gate && R == 2u && v_owner < 2u && nr[0] > 0u && nr[1] > 0u &&
      engram_64wg_enabled() && ((v_rows & 1u) == 0u) &&
      (max_part_rx + max_v_rx <= Impl::Dev::kEngFgRxBytes) &&
      p2p_peer_access_ok(impl_->dev[0].id, impl_->dev[1].id) &&
      p2p_peer_access_ok(impl_->dev[1].id, impl_->dev[0].id) &&
      impl_->dev[0].eng_fg_rx && impl_->dev[0].eng_fg_flag && impl_->dev[0].eng_fg_done_flag &&
      impl_->dev[0].eng_seq &&
      impl_->dev[1].eng_fg_rx && impl_->dev[1].eng_fg_flag && impl_->dev[1].eng_fg_done_flag &&
      impl_->dev[1].eng_seq;
  for (uint32_t off = 0, tile_idx = 0; off < n; off += tile, ++tile_idx) {
    const uint32_t nt = std::min(tile, n - off);
    const bool use_bf16_p2p = bf16_p2p_ok && (nt >= 2u);
    const size_t part_rx_off = align256((size_t)part_rows * nt * sizeof(float));
    uint16_t* const v_bf16_owner =
        use_bf16_p2p
            ? reinterpret_cast<uint16_t*>(impl_->dev[v_owner].e_out +
                                          (size_t)(part_peer_off[v_owner] + part_rows) * nt)
            : nullptr;
    uint16_t* const v_bf16_peer =
        use_bf16_p2p
            ? (use_bar_p2p ? reinterpret_cast<uint16_t*>(impl_->dev[v_peer].eng_fg_rx + part_rx_off)
                           : reinterpret_cast<uint16_t*>(impl_->dev[v_peer].e_out +
                                                         (size_t)vband * nt))
            : nullptr;
    if (use_bar_p2p) {
      // Announce our receive regions in e_out are free before the GEMM runs so peer BAR pushes
      // can overlap with compute and stay 100% hipGraphExec_t-safe across tiles and layers.
      for (size_t d = 0; d < 2u; ++d) {
        Impl::Dev& D = impl_->dev[d];
        Impl::Dev& P = impl_->dev[1u - d];
        AFF_HIP_CHECK(aff_set_device(D.id));
        hipLaunchKernelGGL(p2p_push_bytes_flag_kernel, dim3(1), dim3(1), 0, D.stream,
                           (const uint32_t*)nullptr, (uint32_t*)nullptr, 0u, P.eng_fg_done_flag,
                           D.eng_seq + 2, 0ull);
        AFF_HIP_LAUNCH_CHECK();
      }
    }
    const void* const slice_rows = static_cast<const uint8_t*>(rows) + (size_t)off * token_bytes;
    const size_t row_bytes = token_bytes * nt;
    const uint8_t* const slice_u8 = static_cast<const uint8_t*>(slice_rows);
    auto match_ring = [&](SharedStageRing& ring, uint32_t* out_slot) -> bool {
      if (!ring.ready() || !ring.stride) return false;
      const uintptr_t base = reinterpret_cast<uintptr_t>(ring.host);
      const uintptr_t end = base + (size_t)ring.slots * ring.stride;
      const uintptr_t ptr = reinterpret_cast<uintptr_t>(slice_u8);
      if (ptr < base || ptr >= end) return false;
      const size_t rel = (size_t)(ptr - base);
      const size_t s_idx = rel / ring.stride;
      const size_t s_off = rel % ring.stride;
      if (s_idx >= ring.slots || s_off + row_bytes > ring.stride) return false;
      *out_slot = (uint32_t)s_idx;
      return true;
    };
    SharedStageRing* eng_ring = nullptr;
    uint32_t eng_es = 0;
    uint8_t* eng_pin = nullptr;
    if (match_ring(impl_->eng, &eng_es)) {
      eng_ring = &impl_->eng;
      eng_pin = const_cast<uint8_t*>(slice_u8);
    } else if (match_ring(impl_->eng_dec, &eng_es)) {
      eng_ring = &impl_->eng_dec;
      eng_pin = const_cast<uint8_t*>(slice_u8);
    } else {
      eng_ring = (nt <= kNarrowTok) ? &impl_->eng_dec : &impl_->eng;
      const size_t eng_fit_bytes =
          (nt <= kNarrowTok) ? ((size_t)kNarrowTok * token_bytes) : ((size_t)tile * token_bytes);
      bool fitted = false;
      {
        std::lock_guard<std::mutex> lk(eng_ring->mu);
        if (eng_ring->fit(eng_fit_bytes, kEngRingBudget, impl_->dev)) {
          eng_pin = eng_ring->claim(&eng_es);
          fitted = true;
        }
      }
      if (fitted && eng_pin) {
        AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(eng_ring->wait(eng_es)));
        std::memcpy(eng_pin, slice_rows, row_bytes);
      }
    }
    for (size_t d = 0; d < R; ++d) {
      Impl::Dev& D = impl_->dev[d];
      AFF_HIP_CHECK(aff_set_device(D.id));
      hipStream_t st = D.stream;
      const uint32_t stg_idx = tile_idx & 1u;
      D.e_stage_idx = stg_idx;
      float* const e_stage = D.e_stage_buf[stg_idx] ? D.e_stage_buf[stg_idx] : D.e_stage;
      if (eng_pin) {
        AFF_HIP_CHECK(hipMemcpyAsync(e_stage, eng_pin, row_bytes, hipMemcpyHostToDevice, st));
        AFF_HIP_CHECK(eng_ring->done(eng_es, d, st));
      } else {
        AFF_HIP_CHECK(hipMemcpyAsync(e_stage, slice_rows, row_bytes, hipMemcpyHostToDevice, st));
      }
      if (nr[d]) {
        float* const e_out_d = D.e_out + (size_t)r0[d] * nt;
        const uint64_t rel_r = (e.split == Split::Row) ? (r0[d] - e.sh[d].row0) : 0ull;
        auto wait_peer_eng_done = [&]() {
          if (row_sharded && !use_bar_p2p && off > 0u) {
            for (size_t p = 0; p < R; ++p) {
              if (p != d) AFF_HIP_CHECK(hipStreamWaitEvent(st, impl_->dev[p].ev_eng_done, 0));
            }
          }
        };
        const int eng_cm = engram_wkv_nt_enabled() ? 1 : -1;
        if (raw_mxfp8) {
          if (native_b32 && (rel_r % 128u) == 0u) {
            const uint8_t* const x_raw = reinterpret_cast<const uint8_t*>(e_stage);
            const uint8_t* const sx_raw = x_raw + in_dim;
            const uint32_t raw_stride = in_dim + (in_dim >> 5);
            wait_peer_eng_done();
            batch_gemm_fp8_b32_hip((const uint8_t*)e.sh[d].data, e.sh[d].scales, x_raw, sx_raw,
                                   e_out_d, (uint32_t)nr[d], in_dim, nt, (uint32_t)rel_r,
                                   raw_stride, raw_stride, st, e.sh[d].ps, eng_cm);
          } else {
            uint8_t* const eq8 = reinterpret_cast<uint8_t*>(D.e_in);
            const size_t qs_off = ((size_t)nt * in_dim + 15u) & ~size_t(15);
            float* const eqs = reinterpret_cast<float*>(eq8 + qs_off);
            if (!engram_mxfp8_requant_fp8_hip(reinterpret_cast<const uint8_t*>(e_stage), eq8, eqs,
                                              nt, in_dim, st))
              return false;
            wait_peer_eng_done();
            batch_gemm_fp8_hip((const uint8_t*)e.sh[d].data, e.sh[d].scales, eq8, eqs, e_out_d,
                               (uint32_t)nr[d], in_dim, nt, 0u, (uint32_t)rel_r, st, e.sh[d].ps,
                               0u, 0u, false, 0u, nullptr, 0u, eng_cm);
          }
        } else if (engram_fp8_enabled() && e.quant == AFF_FP8_E4M3 && (in_dim % 128u) == 0u) {
          // e_stage is already token-major [nt][in_dim]: quantize directly into D.e_in (holding
          // [nt][in_dim] E4M3 + scales) and run W8A8 batch_gemm_fp8_hip without any transpose.
          uint8_t* const eq8 = reinterpret_cast<uint8_t*>(D.e_in);
          const size_t qs_off = ((size_t)nt * in_dim + 15u) & ~size_t(15);
          float* const eqs = reinterpret_cast<float*>(eq8 + qs_off);
          batch_quant_tm_fp8_hip(e_stage, eq8, eqs, in_dim, nt, st);
          wait_peer_eng_done();
          batch_gemm_fp8_hip((const uint8_t*)e.sh[d].data, e.sh[d].scales, eq8, eqs, e_out_d,
                             (uint32_t)nr[d], in_dim, nt, 0u, (uint32_t)rel_r, st, e.sh[d].ps,
                             0u, 0u, false, 0u, nullptr, 0u, eng_cm);
        } else {
          const float* x = e_stage;
          if (nt > 1u) {                     // token-major -> dim-major; the identity at one token
            batch_transpose_hip(e_stage, D.e_in, nt, in_dim, 1, st);
            x = D.e_in;
          }
          wait_peer_eng_done();
          batch_gemm_hip(e.quant, shard_rows(e.sh[d], e.quant, rel_r), shard_scales(e.sh[d], rel_r),
                         x, e_out_d, (uint32_t)nr[d], in_dim, nt, st);
        }
        if (split_gate) {
          const void* const hc = batched ? (const void*)((const uint16_t*)D.b_hc + off)
                                         : (const void*)((const float*)D.d_hc + off);
          engram_gate_partial_hip(hc, batched, D.e_out, D.vec[qk_vec],
                                  D.e_out + (size_t)part_loc_off[d] * nt, n_embd, n_hc, nt,
                                  hc_stride, (uint32_t)r0[d], (uint32_t)(r0[d] + nr[d]), st);
          if (use_bf16_p2p && d == v_owner) {
            engram_pack_f32_to_bf16_hip(D.e_out + (size_t)vband * nt, v_bf16_owner,
                                        (uint64_t)v_rows * nt, st);
          }
        }
      }
      if (row_sharded && !use_bar_p2p && nr[d]) AFF_HIP_CHECK(hipEventRecord(D.ev_eng, st));
    }
    if (row_sharded) {
      if (use_bar_p2p) {
        // Track 610C (C4): Fixed-address finegrained P2P BAR store + monotonic flag (graph-safe).
        for (size_t d = 0; d < 2u; ++d) {
          const size_t p = 1u - d;
          Impl::Dev& D = impl_->dev[d];
          Impl::Dev& P = impl_->dev[p];
          AFF_HIP_CHECK(aff_set_device(D.id));
          hipLaunchKernelGGL(p2p_wait_flags_kernel, dim3(1), dim3(1), 0, D.stream,
                             D.eng_fg_done_flag, 1u, D.eng_seq + 3, 0ull);
          AFF_HIP_LAUNCH_CHECK();
          const uint32_t* const src1 =
              reinterpret_cast<const uint32_t*>(D.e_out + (size_t)part_loc_off[d] * nt);
          uint32_t* const dst1 = reinterpret_cast<uint32_t*>(P.eng_fg_rx);
          const uint32_t n1_u32 = (uint32_t)(part_rows * nt);
          const uint32_t* src2 = nullptr;
          uint32_t* dst2 = nullptr;
          uint32_t n2_u32 = 0u;
          if (d == v_owner) {
            if (use_bf16_p2p) {
              src2 = reinterpret_cast<const uint32_t*>(v_bf16_owner);
              dst2 = reinterpret_cast<uint32_t*>(v_bf16_peer);
              n2_u32 = (uint32_t)((v_rows * nt) >> 1);
            } else {
              src2 = reinterpret_cast<const uint32_t*>(D.e_out + (size_t)vband * nt);
              dst2 = reinterpret_cast<uint32_t*>(P.eng_fg_rx + part_rx_off);
              n2_u32 = (uint32_t)(v_rows * nt);
            }
          }
          hipLaunchKernelGGL(p2p_push_2buf_flag_kernel, dim3(1), dim3(256), 0, D.stream,
                             src1, dst1, n1_u32, src2, dst2, n2_u32, P.eng_fg_flag, D.eng_seq + 0);
          AFF_HIP_LAUNCH_CHECK();
        }
        for (size_t d = 0; d < 2u; ++d) {
          Impl::Dev& D = impl_->dev[d];
          AFF_HIP_CHECK(aff_set_device(D.id));
          hipLaunchKernelGGL(p2p_wait_flags_kernel, dim3(1), dim3(1), 0, D.stream, D.eng_fg_flag, 1u,
                             D.eng_seq + 1, 0ull);
          AFF_HIP_LAUNCH_CHECK();
          if (!use_bf16_p2p && d == v_peer) {
            hipLaunchKernelGGL(copy_u32_local_kernel, dim3(1), dim3(256), 0, D.stream,
                               reinterpret_cast<const uint32_t*>(D.eng_fg_rx + part_rx_off),
                               reinterpret_cast<uint32_t*>(D.e_out + (size_t)vband * nt),
                               (uint32_t)(v_rows * nt));
            AFF_HIP_LAUNCH_CHECK();
          }
        }
      } else {
        for (size_t d = 0; d < R; ++d) {
          Impl::Dev& D = impl_->dev[d];
          AFF_HIP_CHECK(aff_set_device(D.id));
          for (size_t p = 0; p < R; ++p) {
            if (p == d || !nr[p]) continue;
            Impl::Dev& P = impl_->dev[p];
            AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, P.ev_eng, 0));
            if (split_gate) {
              AFF_HIP_CHECK(hipMemcpyPeerAsync(D.e_out + (size_t)part_peer_off[d] * nt, D.id,
                                               P.e_out + (size_t)part_loc_off[p] * nt, P.id,
                                               (size_t)part_rows * nt * sizeof(float), D.stream));
              if (use_bf16_p2p && p == v_owner && d == v_peer) {
                AFF_HIP_CHECK(hipMemcpyPeerAsync(v_bf16_peer, D.id, v_bf16_owner, P.id,
                                                 (size_t)v_rows * nt * sizeof(uint16_t), D.stream));
              } else {
                const uint64_t v_lo = std::max<uint64_t>(r0[p], vband);
                const uint64_t v_hi = std::min<uint64_t>(r0[p] + nr[p], out_dim);
                if (v_hi > v_lo) {
                  AFF_HIP_CHECK(hipMemcpyPeerAsync(D.e_out + (size_t)v_lo * nt, D.id,
                                                   P.e_out + (size_t)v_lo * nt, P.id,
                                                   (size_t)(v_hi - v_lo) * nt * sizeof(float),
                                                   D.stream));
                }
              }
            } else {
              AFF_HIP_CHECK(hipMemcpyPeerAsync(D.e_out + (size_t)r0[p] * nt, D.id,
                                               P.e_out + (size_t)r0[p] * nt, P.id,
                                               (size_t)nr[p] * nt * sizeof(float), D.stream));
            }
          }
          AFF_HIP_CHECK(hipEventRecord(D.ev_eng_done, D.stream));
        }
      }
    }
    for (size_t d = 0; d < R; ++d) {
      Impl::Dev& D = impl_->dev[d];
      AFF_HIP_CHECK(aff_set_device(D.id));
      void* const hc = batched ? (void*)((uint16_t*)D.b_hc + off)
                               : (void*)((float*)D.d_hc + off);
      // `e_out` is [out_dim][nt]; the state is [n_hc*n_embd][hc_stride], so shifting by `off`
      // selects slice tokens [off, off+nt) without changing the column stride.
      if (split_gate) {
        const uint16_t* const v_bf16 =
            use_bf16_p2p ? ((d == v_owner) ? v_bf16_owner : v_bf16_peer) : nullptr;
        const float* const part_peer_ptr =
            use_bar_p2p ? reinterpret_cast<const float*>(D.eng_fg_rx)
                        : (D.e_out + (size_t)part_peer_off[d] * nt);
        engram_gate_apply_hip(hc, batched, D.e_out, D.e_out + (size_t)part_loc_off[d] * nt,
                              part_peer_ptr, n_embd, n_hc, nt, hc_stride, eps, D.stream, v_bf16);
      } else {
        engram_gate_hip(hc, batched, D.e_out, D.vec[qk_vec], n_embd, n_hc, nt, hc_stride, eps,
                        D.stream);
      }
    }
  }
  if (row_sharded && !use_bar_p2p) {
    for (size_t d = 0; d < R; ++d) {
      if (!nr[d]) continue;
      Impl::Dev& D = impl_->dev[d];
      AFF_HIP_CHECK(aff_set_device(D.id));
      for (size_t p = 0; p < R; ++p) {
        if (p != d) AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, impl_->dev[p].ev_eng_done, 0));
      }
    }
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::engram(int32_t h_wkv, int32_t qk_vec, const float* rows, uint32_t n,
                      uint32_t in_dim, uint32_t n_embd, uint32_t n_hc, float eps, bool batched) {
  return engram_impl(h_wkv, qk_vec, rows, false, n, in_dim, n_embd, n_hc, eps, batched);
}

bool DenseGpu::engram_mxfp8(int32_t h_wkv, int32_t qk_vec, const uint8_t* raw_rows, uint32_t n,
                            uint32_t in_dim, uint32_t n_embd, uint32_t n_hc, float eps,
                            bool batched) {
  return engram_impl(h_wkv, qk_vec, raw_rows, true, n, in_dim, n_embd, n_hc, eps, batched);
}

bool DenseGpu::compress_one(const Model::CompressArgs& a) {
  if (!a.ratio || (a.ratio & (a.ratio - 1u)) || !attn_ok_ || a.n != 1u) return false;
  if (a.h_kv < 0) return false;
  const bool gated = a.h_sc >= 0;       // V4.1 ratio 1 has no gate — see batch_compress
  const bool has_idx = a.h_ikv >= 0 && a.h_isc >= 0;
  if (has_idx && a.idx_dim != kIdxDim) return false;
  if (a.layer >= impl_->dev[0].a_comp_s[slot_].size()) return false;
  if (a.slot0 + a.n_out > a_comp_rows_[a.layer]) return false;
  // V4.1 emits one key per compressed row off `wk`, so its bound is the same one — stated
  // explicitly rather than left to the fact that idx_slot0 tracks slot0 on that path.
  if ((has_idx || a.h_idx_wk >= 0) && a.idx_slot0 + a.n_out > a_maxcomp_) return false;
  AFF_TRACE(32);
  aff_invalidate_tls_device();
  const uint32_t cw = comp_width(a.ratio, a.width);
  const uint32_t iw = has_idx ? comp_width(a.ratio, a.idx_dim) : 0u;
  const int32_t hs[5] = {a.h_kv, a.h_sc, a.h_ikv, a.h_isc, a.h_iproj};
  const uint64_t rws[5] = {cw, cw, iw, iw, a.idx_heads};
  for (int i = 0; i < 5; ++i) {
    if (hs[i] < 0) continue;
    if ((size_t)hs[i] >= ent_.size() || ent_[hs[i]].split != Split::Rep) return false;
    if (ent_[hs[i]].cols != a.n_embd || ent_[hs[i]].rows < rws[i]) return false;
  }
  if (!v41_idx_ok(a)) return false;                // see batch_compress
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    hipStream_t st = D.stream;
    if (!compress_grow(&D, a.layer, a.ratio, cw, iw, a.h_idx_wk >= 0)) return false;
    if (2u * (uint64_t)(cw + iw) + a.idx_heads > D.cap_mid) return false;
    if (!upload_comp_norms(&D, a, cw, iw, has_idx, st)) return false;
    // ---- buffer `norm`, project the whole group at the pool -------------------------------------
    //
    // The four compressor projections are read by exactly one thing, the pool, which runs every
    // `ratio` positions. Between pools they go into a ring hist2_kernel fills by ABSOLUTE position
    // — a copy with no accumulation and no order dependence — so replaying the group as one batched
    // GEMM before the pool lands on exactly the same ring contents. Window::at() already reads
    // current-batch-or-history by absolute position and compress_kernel derives its emitting
    // positions from pos0, so a ragged first group after prefill needs no special case.
    //
    // What this buys is the weight read: those four are bf16 and Split::Rep, so undeferred each card
    // re-reads all of them every token. Deferring divides that by the layer's `ratio`.
    //
    // idx_proj is the exception and is issued further down: its rows are the indexer's per-token head
    // weights and the indexer scores every token, so it cannot be deferred. It is also much the
    // smallest of the five.
    if (D.c_pend.empty()) {
      const size_t nl = D.a_comp_s[slot_].size();
      D.c_pend.assign(nl, nullptr); D.c_np.assign(nl, 0u);
      D.c_ppos0.assign(nl, 0u);     D.c_pcap.assign(nl, 0u);
    }
    const uint32_t cap = a.ratio;                     // one flush a pool, never per token
    // A group small enough for matvec_multix_hip is staged TOKEN-major, because that is the layout
    // its `x` wants and it makes the per-token staging a contiguous 16 KiB store instead of a
    // scatter at stride `cap`. A larger one is staged dim-major for batch_gemm_hip. The ratio-4
    // layers take the first branch and the ratio-128 layers the second, which is exactly where each
    // kernel is the right one: four tokens through a kWN=128 GEMM would compute 124 dead columns,
    // and 128 tokens will not fit in the multix register file.
    const bool tmaj = cap <= kMvMultiXMax;
    if (!D.c_pend[a.layer]) {
      const size_t pb = (size_t)a.n_embd * cap * sizeof(float);
      if (hipMalloc(&D.c_pend[a.layer], pb) != hipSuccess) return false;
      // Zeroed because a RAGGED group still runs the GEMM over all `cap` columns — see the flush.
      AFF_HIP_CHECK(hipMemset(D.c_pend[a.layer], 0, pb));
      D.c_pcap[a.layer] = cap;
      D.c_ppos0[a.layer] = a.pos0;
    }
    // The projections land token-major in the same buffers the batched path uses, so they hold
    // a single flush group (`cap = a.ratio <= 128`). Prefill batch_compress grows to `b_nb_`.
    const uint32_t need_tok = cap;
    const uint32_t aw = 2u * a_width_, aiw = 2u * kIdxDim;
    const uint32_t py_need = (aw + aw + aiw + aiw) * cap;
    if (!ensure_comp_scratch(D, need_tok, a_width_, kIdxDim, gated, has_idx, py_need, nullptr))
      return false;

    // A buffered group is only meaningful for the positions that follow it. If the caller jumps —
    // a new sequence, a rewind — the columns held belong to a stream nothing will ask about again,
    // and flushing them would write the ring at positions this one is about to claim. Drop them.
    if (D.c_np[a.layer] && a.pos0 != D.c_ppos0[a.layer] + D.c_np[a.layer]) D.c_np[a.layer] = 0;
    if (D.c_np[a.layer] == 0) D.c_ppos0[a.layer] = a.pos0;

    // Where this token's `norm` goes. Token-major puts it at a contiguous offset; dim-major
    // scatters it down a column at stride `cap`. One `dst[i*stride] = src[i]` covers both.
    MvStage sg{};
    sg.src = D.d_norm;
    sg.n = (uint32_t)a.n_embd;
    if (tmaj) {
      sg.dst = D.c_pend[a.layer] + (size_t)D.c_np[a.layer] * a.n_embd;
      sg.stride = 1;
    } else {
      sg.dst = D.c_pend[a.layer] + D.c_np[a.layer];
      sg.stride = cap;
    }

    // idx_proj, with the staging column riding on its launch. When the layer has no indexer there
    // is no matvec to ride on and the copy pays for its own launch, as it always did.
    if (a.h_iproj >= 0 && a.idx_heads) {
      if (!idx_grow(&D, 1, a.idx_heads, a.idx_dim)) return false;
      const Entry& e = ent_[a.h_iproj];
      // Straight into i_w with the scale folded into the store. At one token the transpose that
      // used to follow was the identity — a whole launch, 21 a token, to multiply 64 floats by a
      // constant and copy them. The batched path above still needs its transpose, where nb > 1
      // makes it a real one.
      MvJob j{e.sh[d].data, e.sh[d].scales, e.quant, (uint32_t)a.idx_heads, D.i_w, a.iscale};
      matvec_batch_hip(&j, 1, D.d_norm, (uint32_t)a.n_embd, st, &sg);
    } else {
      batch_stage_col_hip(D.d_norm, tmaj ? sg.dst : D.c_pend[a.layer], (uint32_t)a.n_embd,
                          tmaj ? 1u : cap, tmaj ? 0u : D.c_np[a.layer], st);
    }
    ++D.c_np[a.layer];

    // Flush at the pool, or when the group is full without one — n_out can be suppressed by a full
    // compressed cache, and a buffer that never drains would run off the end of its columns.
    if (a.n_out || D.c_np[a.layer] >= cap) {
      const uint32_t nb = D.c_np[a.layer], pos0 = D.c_ppos0[a.layer];
      struct Job { int32_t h; uint32_t rows; float* dst; };
      // Built, not indexed — see the batched path: a layer with no gate has no score projection and
      // a hole in the middle would shift every later offset into the staging block.
      Job job[4];
      int nj = 0;
      job[nj++] = {a.h_kv, cw, D.c_kv};
      if (gated) job[nj++] = {a.h_sc, cw, D.c_sc};
      if (has_idx) { job[nj++] = {a.h_ikv, iw, D.ci_kv}; job[nj++] = {a.h_isc, iw, D.ci_sc}; }
      bool done = false;
      if (tmaj) {
        // One launch for the whole flush, writing the pool's layout directly: no GEMM, no
        // transposes, and the live count is a kernel parameter so a ragged group costs nothing.
        MvJob mj[4];
        for (int i = 0; i < nj; ++i) {
          const Entry& e = ent_[job[i].h];
          mj[i] = MvJob{e.sh[d].data, e.sh[d].scales, e.quant, job[i].rows, job[i].dst};
        }
        done = matvec_multix_hip(mj, (uint32_t)nj, D.c_pend[a.layer], (uint32_t)a.n_embd, nb,
                                 (uint32_t)a.n_embd, st);
      }
      if (!done) {
        // The GEMM runs over all `cap` columns even when only `nb` are live, because `nb` is the
        // STRIDE of X as well as its count and the staging block's stride is fixed at `cap`. A
        // group is ragged only where a pool arrives before the buffer fills — the first one after
        // prefill — and the dead columns are zeros, whose output no one reads. The transpose
        // therefore also runs at `cap`, and only the pool and the ring are told the live count.
        uint64_t goff = 0;
        for (int i = 0; i < nj; ++i) {
          const Entry& e = ent_[job[i].h];
          batch_gemm_hip(e.quant, shard_rows(e.sh[d], e.quant, 0), shard_scales(e.sh[d], 0),
                         D.c_pend[a.layer], D.c_py + goff * cap, job[i].rows, (uint32_t)a.n_embd,
                         cap, st);
          goff += job[i].rows;
        }
        goff = 0;
        for (int i = 0; i < nj; ++i) {
          // Token-major: row t of the result is token t's whole projection, so the live prefix is a
          // prefix of the rows and the pool can read it with no further arithmetic.
          batch_transpose_hip(D.c_py + goff * cap, job[i].dst, job[i].rows, cap, 1, st);
          goff += job[i].rows;
        }
      }

      if (a.n_out) {
        CompressJob c{};
        c.kv = D.c_kv; c.sc = gated ? D.c_sc : nullptr;
        c.hist_kv = D.c_hkv_s[slot_][a.layer]; c.hist_sc = D.c_hsc_s[slot_][a.layer];
        c.ape = D.c_ape[a.layer]; c.norm = D.c_norm[a.layer];
        c.out = D.a_comp_s[slot_][a.layer];
        c.out_stride = kv_row_bytes(a_dt_, a_width_, a_rot_);
        c.slot0 = a.slot0; c.head_dim = a.width;
        c.lat = (a.h_idx_wk >= 0) ? D.c_lat : nullptr;
      compressor_rows_hip(0, c, nb, pos0, a.ratio, a.n_out, a.n_rot, a.rope, a.eps, st);
      if (a.h_idx_wk >= 0) build_v41_keys(&D, d, a, a.n_out, st);

        if (has_idx) {
          CompressJob i{};
          i.kv = D.ci_kv; i.sc = D.ci_sc;
          i.hist_kv = D.ci_hkv_s[slot_][a.layer]; i.hist_sc = D.ci_hsc_s[slot_][a.layer];
          i.ape = D.ci_ape[a.layer]; i.norm = D.ci_norm[a.layer];
          i.out = D.a_idx8_s[slot_][a.layer]; i.out_scale = D.a_idxs_s[slot_][a.layer];
          i.out_stride = a.idx_dim;
          i.slot0 = a.idx_slot0; i.head_dim = a.idx_dim;
          compressor_rows_hip(1, i, nb, pos0, a.ratio, a.n_out, a.n_rot, a.rope, a.eps, st);
        }
      }
      // AFTER the pool, on the same stream: the window it reads is the window this overwrites.
      const uint32_t hist = comp_hist(a.ratio);
      compressor_hist2_hip(D.c_kv, gated ? D.c_sc : nullptr, D.c_hkv_s[slot_][a.layer],
                           D.c_hsc_s[slot_][a.layer], cw,
                           has_idx ? D.ci_kv : nullptr, has_idx ? D.ci_sc : nullptr,
                           has_idx ? D.ci_hkv_s[slot_][a.layer] : nullptr,
                           has_idx ? D.ci_hsc_s[slot_][a.layer] : nullptr, iw, nb, pos0, hist, st);
      D.c_np[a.layer] = 0;
    }
  }
  ++st_.calls;
  return true;
}

// The lightning indexer for one token. Same five kernels the batched path runs, with n = 1 and the
// mask landing in `a_allow`, which is where attn_run reads it — so nothing crosses the bus and the
// host never sees a score.
// Says ONCE, on stderr, that the candidate pre-filter has started doing something. It is a no-op
// below `candidate_topk_blocks * candidate_block_size` positions — every block is kept — and that
// threshold is 16,384 here, well past where anything else in this engine changes behaviour. Without
// a line to point at, "the filter is live" and "the filter is configured but idle" look the same
// from outside, and the difference is the whole question when a long-context answer moves.
void DenseGpu::cand_note(uint32_t layer, uint32_t keys, uint32_t nblk, uint32_t topk_blocks) {
  if (cand_noted_ || nblk <= topk_blocks) return;         // idle: the select keeps every block
  cand_noted_ = true;
  aff::ui::err("candidate pre-filter: ACTIVE from layer %u — %u compressed rows in %u blocks, "
               "keeping %u (%.1f%%)\n", layer, keys, nblk, topk_blocks,
               100.0 * (double)topk_blocks / (double)nblk);
}

bool DenseGpu::indexer_one(const Model::IndexArgs& a) {
  const uint32_t layer = a.layer, n_head = a.n_head, topk = a.topk;
  if (!attn_ok_ || a.h_wq_b < 0 || (size_t)a.h_wq_b >= ent_.size() || a.dim != kIdxDim ||
      !a.n_keys)
    return false;
  AFF_TRACE(28);
  const Entry& e = ent_[a.h_wq_b];
  if (e.split != Split::Rep || e.rows < (uint64_t)n_head * a.dim || a.n_keys > a_maxcomp_)
    return false;
  // V4.1's head weights, built here. Checked against the same Rep/shape contract the compressor
  // applies to them on V4 — a Row-split `weights_proj` would be half a weight per card, silently.
  if (a.h_proj >= 0) {
    if ((size_t)a.h_proj >= ent_.size()) return false;
    const Entry& ep = ent_[a.h_proj];
    if (ep.split != Split::Rep || ep.cols != a.n_embd || ep.rows < n_head) return false;
  }
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    if (!ensure_single_attn(d)) return false;
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    hipStream_t st = D.stream;
    // The KEYS come from this layer's kv owner — on V4 that is the layer itself.
    const uint32_t kl = kvl(layer);
    if (!D.d_qrn || layer >= D.a_idx8_s[slot_].size() || !D.a_idx8_s[slot_][kl]) return false;
    if (!idx_grow(&D, 1, n_head, a.dim)) return false;
    if (!D.i_w) return false;                // idx_grow owns it; the projection below writes it
    if (a.h_proj >= 0) {
      // Straight into i_w with the 1/sqrt(dim*heads) folded into the store, exactly as the V4
      // compressor does it — see compress_one. At one token the transpose that would follow is
      // the identity, so there is none.
      const Entry& ep = ent_[a.h_proj];
      MvJob j{ep.sh[d].data, ep.sh[d].scales, ep.quant, n_head, D.i_w, a.scale};
      matvec_batch_hip(&j, 1, D.d_norm, (uint32_t)a.n_embd, st, nullptr);
    }
    const size_t i_qs_off = ((size_t)a.qr + 15u) & ~size_t(15);
    const size_t need_i_q8 = i_qs_off + (size_t)(a.qr / 128u) * sizeof(float);
    if ((e.sh[d].ps || idx_wqb_fp8_enabled()) && e.quant == AFF_FP8_E4M3 &&
        e.sh[d].scales != nullptr && (a.qr % 128u) == 0u && D.i_q8 &&
        D.i_q8_bytes >= need_i_q8) {
      uint8_t* const eq8 = D.i_q8;
      float* const eqs = reinterpret_cast<float*>(eq8 + i_qs_off);
      batch_quant_tm_fp8_hip(D.d_qrn, eq8, eqs, (uint32_t)a.qr, 1u, st);
      batch_gemm_fp8_hip((const uint8_t*)e.sh[d].data, e.sh[d].scales, eq8, eqs, D.i_q,
                         (uint32_t)(n_head * a.dim), (uint32_t)a.qr, 1u, 0u, 0u, st, e.sh[d].ps);
    } else {
      launch_mv({e.sh[d].data, e.sh[d].scales, e.quant, e.sh[d].ps}, D.d_qrn,
                (uint32_t)(n_head * a.dim), (uint32_t)a.qr, D.i_q, st);
    }
    if (!fuse_idx_q_enabled() ||
        !idx_rope_qat_quant_hip(D.i_q, D.i_q8, D.i_qs, 1, n_head, a.n_rot, a.pos0,
                                a.rope.freq_scale, a.rope.theta_scale, a.rope.ext_factor, a.rope.lo,
                                a.rope.hi, st, a.hadamard)) {
      idx_rope_qat_hip(D.i_q, 1, n_head, a.n_rot, a.pos0, a.rope.freq_scale, a.rope.theta_scale,
                       a.rope.ext_factor, a.rope.lo, a.rope.hi, st, a.hadamard);
      idx_quant_rows_hip(D.i_q, D.i_q8, D.i_qs, 1, n_head * a.dim, st);
    }
    const bool gather = topk <= kAdmCap;
    const bool flash_ok = a_dt_ == KvDtype::FP8R && a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u;
    const uint32_t mlen = a.n_mask > a_maxcomp_ ? a_maxcomp_ : a.n_mask;
    const uint32_t nblk = cand_block_ ? (a.n_keys + cand_block_ - 1u) / cand_block_ : 0u;
    if (cand_block_ && a.cand_source >= 0 && (int64_t)layer > (int64_t)a.cand_source &&
        a_cand_src_[slot_] != (int64_t)a.cand_source)
      return false;
    const bool bypass_cand =
        idx_dec_v2_enabled() && cand_block_ && a.cand_source >= 0 && a.cand_topk_blocks > 0u &&
        nblk <= a.cand_topk_blocks &&
        ((layer == (uint32_t)a.cand_source) ||
         ((int64_t)layer > (int64_t)a.cand_source && a_cand_bypassed_[slot_]));
    if (cand_block_ && a.cand_source >= 0 && (int64_t)layer > (int64_t)a.cand_source &&
        a_cand_bypassed_[slot_] && !bypass_cand)
      return false;
    const bool use_gather_cand = idx_cand_gather_enabled() && cand_block_ && cand_topk_cap_ &&
                                 a.cand_source >= 0 && D.a_cand_ids && D.a_cand_n &&
                                 a.cand_topk_blocks <= cand_topk_cap_ &&
                                 (uint64_t)a.cand_topk_blocks * cand_block_ <= a_maxcomp_;
    if (use_gather_cand && !bypass_cand && (int64_t)layer > (int64_t)a.cand_source) {
      if (nblk > cand_blocks_cap_ || !idx_cand_blocks_fit_u16(nblk)) return false;
      const uint32_t cand_keys_stride = a.cand_topk_blocks * cand_block_;
      indexer_scores_cand_hip(D.i_q8, D.i_qs, D.a_idx8_s[slot_][kl], D.a_idxs_s[slot_][kl], D.i_w,
                              D.a_cand_ids, D.a_cand_n, nullptr, D.i_sc, 1, a.n_keys, n_head,
                              cand_topk_cap_, cand_block_, a.cand_topk_blocks, cand_keys_stride, st);
      idx_topk_mask_cand_hip(D.i_sc, (gather && flash_ok) ? nullptr : D.a_allow, D.a_cand_ids,
                             D.a_cand_n, 1, cand_keys_stride, cand_topk_cap_, cand_block_,
                             a.cand_topk_blocks, a_maxcomp_, mlen, topk, st, &D.topk,
                             gather ? D.a_adm : nullptr, gather ? D.a_admn : nullptr, kAdmCap);
    } else {
      indexer_scores_hip(D.i_q8, D.i_qs, D.a_idx8_s[slot_][kl], D.a_idxs_s[slot_][kl], D.i_w,
                         D.i_sc, 1, a.n_keys, n_head, st);
      // ---- the candidate pre-filter, both levels -----------------------------------------------
      //
      // The SOURCE publishes from its own unmasked scores and then takes its own top-k over those
      // same unmasked scores — the reference's `if is_candidate_source: ... elif uses_candidates:`,
      // which is an either/or and never both. A layer BEFORE the source does neither.
      if (cand_block_ && a.cand_source >= 0 && !bypass_cand) {
        if (nblk > cand_blocks_cap_) return false;
        if (layer == (uint32_t)a.cand_source) {
          D.check_by_loan_write("indexer_one(i_bsc)", d, D.i_bsc,
                                (size_t)cand_blocks_cap_ * sizeof(float));
        }
        if (use_gather_cand && layer == (uint32_t)a.cand_source) {
          if (!idx_cand_blocks_fit_u16(nblk)) return false;
          cand_note(layer, a.n_keys, nblk, a.cand_topk_blocks);
          idx_block_max_hip(D.i_sc, D.i_bsc, nullptr, 1, a.n_keys, cand_blocks_cap_, nblk,
                            cand_block_, a.n_keys, st);
          if (!idx_topk_mask_cand_emit_hip(D.i_bsc, nullptr, nullptr, 1, cand_blocks_cap_,
                                           cand_blocks_cap_, nblk, a.cand_topk_blocks, D.a_cand_ids,
                                           D.a_cand_n, cand_topk_cap_, st, &D.topk))
            return false;
        } else if (D.a_cand) {
          if ((int64_t)layer > (int64_t)a.cand_source) {
            if (a_cand_src_[slot_] != (int64_t)a.cand_source) return false;
            idx_apply_cand_hip(D.i_sc, D.a_cand, nullptr, 1, a.n_keys, cand_blocks_cap_, a.n_keys,
                               cand_block_, a.n_keys, st);
          } else if (layer == (uint32_t)a.cand_source) {
            cand_note(layer, a.n_keys, nblk, a.cand_topk_blocks);
            idx_block_max_hip(D.i_sc, D.i_bsc, nullptr, 1, a.n_keys, cand_blocks_cap_, nblk,
                              cand_block_, a.n_keys, st);
            idx_topk_mask_hip(D.i_bsc, D.a_cand, nullptr, 1, cand_blocks_cap_, cand_blocks_cap_,
                              nblk, a.cand_topk_blocks, st);
          }
        }
      }
      // Null counts: at one token the score row IS its own prefix. The clear is over `n_mask`, the
      // attention's own row count for this token, and NOT over the plane's pitch: the pitch comes
      // from the cache's capacity, so at a 1M cache it is 262146 bytes however short the context is.
      idx_topk_mask_hip(D.i_sc, (gather && flash_ok) ? nullptr : D.a_allow, nullptr, 1, a.n_keys,
                        a_maxcomp_, mlen, topk, st, &D.topk,
                        gather ? D.a_adm : nullptr, gather ? D.a_admn : nullptr, kAdmCap);
    }
  }
  if (cand_block_ && a.cand_source >= 0 && layer == (uint32_t)a.cand_source) {
    a_cand_src_[slot_] = (int64_t)a.cand_source;
    a_cand_bypassed_[slot_] =
        idx_dec_v2_enabled() && a.cand_topk_blocks > 0u &&
        ((a.n_keys + cand_block_ - 1u) / cand_block_) <= a.cand_topk_blocks;
  }
  // Stamped with the layer that OWNS these admissions, which on V4.1 is the index source and on
  // V4 is `layer` itself — attend() asks idxl(), so the layers between sources match too.
  a_idx_layer_[slot_] = (int64_t)idxl(layer);
  a_idx_gather_[slot_] = topk <= kAdmCap;
  a_idx_topk_[slot_] = topk;
  ++st_.calls;
  return true;
}

bool DenseGpu::compress_reset() {
  if (!impl_) return false;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (D.c_hkv_s[slot_].empty()) continue;
    AFF_HIP_CHECK(aff_set_device_force(D.id));
    for (size_t l = 0; l < D.c_hkv_s[slot_].size(); ++l) {
      if (!D.c_hkv_s[slot_][l]) continue;
      const uint32_t r = D.c_ratio[l], hist = comp_hist(r);
      compressor_hist_reset_hip(D.c_hkv_s[slot_][l], D.c_hsc_s[slot_][l], comp_width(r, a_width_), hist, D.stream);
      if (D.ci_hkv_s[slot_][l])
        compressor_hist_reset_hip(D.ci_hkv_s[slot_][l], D.ci_hsc_s[slot_][l], comp_width(r, kIdxDim), hist, D.stream);
    }
  }
  return true;
}

bool DenseGpu::batch_indexer(const Model::IndexArgs& a) {
  const uint32_t layer = a.layer, n = a.n, n_keys = a.n_keys, n_head = a.n_head, topk = a.topk;
  const uint32_t* n_comp = a.n_comp;
  if (!b_nb_ || !n || !n_keys || a.dim != kIdxDim || !n_comp) return false;
  AFF_TRACE(28);
  if (n > b_nb_ || n_keys > a_maxcomp_) return false;
  // What the ATTENTION will read of each mask row, which is its own compressed-row count and not
  // the indexer's key count — the two compressors have separate capacities. The last token of the
  // chunk holds the largest, since n_comp only grows.
  uint32_t n_mask = n_keys;
  for (uint32_t t = 0; t < n; ++t) n_mask = std::max(n_mask, n_comp[t]);
  if (n_mask > a_maxcomp_) return false;
  const size_t R = impl_->dev.size();
  const bool gather = topk <= kAdmCap;
  const bool flash_ok = a_dt_ == KvDtype::FP8R && a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u;
  const uint32_t nblk = cand_block_ ? (n_keys + cand_block_ - 1u) / cand_block_ : 0u;
  if (cand_block_ && a.cand_source >= 0 && (int64_t)layer > (int64_t)a.cand_source &&
      b_cand_src_[slot_] != (int64_t)a.cand_source)
    return false;
  const bool bypass_cand =
      idx_dec_v2_enabled() && cand_block_ && a.cand_source >= 0 && a.cand_topk_blocks > 0u &&
      nblk <= a.cand_topk_blocks &&
      ((layer == (uint32_t)a.cand_source) ||
       ((int64_t)layer > (int64_t)a.cand_source && b_cand_bypassed_[slot_]));
  if (cand_block_ && a.cand_source >= 0 && (int64_t)layer > (int64_t)a.cand_source &&
      b_cand_bypassed_[slot_] && !bypass_cand)
    return false;
  bool use_gather_cand = idx_cand_gather_enabled() && cand_block_ && cand_topk_cap_ &&
                         a.cand_source >= 0 && a.cand_topk_blocks <= cand_topk_cap_ &&
                         (uint64_t)a.cand_topk_blocks * cand_block_ <= a_maxcomp_;
  for (size_t d = 0; d < R && use_gather_cand; ++d) {
    if (!impl_->dev[d].b_cand_ids || !impl_->dev[d].b_cand_n) use_gather_cand = false;
  }
  if (use_gather_cand && !bypass_cand) {
    if (nblk > cand_blocks_cap_ || !idx_cand_blocks_fit_u16(nblk)) return false;
  }
  const bool tp_split = idx_tp_split_enabled() && R == 2u && n >= 64u && gather && flash_ok &&
                        (!cand_block_ || a.cand_source < 0 || use_gather_cand);
  if (b_idx_q_split_ && (!tp_split || n != b_idx_q_live_)) return false;
  const uint32_t half = n >> 1;
  if (b_idx_tp_read_pending_) {
    for (size_t d = 0; d < R; ++d) {
      Impl::Dev& D = impl_->dev[d];
      AFF_HIP_CHECK(aff_set_device(D.id));
      if (R == 2u && impl_->dev[1u - d].ev_idx_read)
        AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, impl_->dev[1u - d].ev_idx_read, 0));
    }
    b_idx_tp_read_pending_ = false;
  }
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    hipStream_t st = D.stream;
    if (tp_split && (!D.ev_idx || !D.ev_idx_read)) {
      AFF_HIP_CHECK(aff_set_device_force(D.id));
      if (!D.ev_idx) AFF_HIP_CHECK(hipEventCreateWithFlags(&D.ev_idx, hipEventDisableTiming));
      if (!D.ev_idx_read)
        AFF_HIP_CHECK(hipEventCreateWithFlags(&D.ev_idx_read, hipEventDisableTiming));
    }
    if (!idx_grow(&D, n, n_head, a.dim)) return false;
    // The keys are ALREADY on device, in the form this wants: batch_compress wrote them as E4M3
    // rows with one f32 scale each when it emitted them. They used to arrive as host f32 — a
    // n_keys x 128 upload and a quantise pass, per layer per chunk, of rows that had not changed
    // since the chunk that produced them.
    const uint32_t kl = kvl(layer);          // the keys live under this layer's kv owner
    if (layer >= D.a_idx8_s[slot_].size() || !D.a_idx8_s[slot_][kl]) return false;
    {
      if (!D.ncomp_idx.fit((size_t)n * sizeof(uint32_t), kRingCountBudget, D.id)) return false;
      uint32_t is = 0;
      uint32_t* const pin = reinterpret_cast<uint32_t*>(D.ncomp_idx.claim(&is));
      AFF_BLOCK_AT(aff::BlockSite::NcompRing, AFF_HIP_CHECK(D.ncomp_idx.wait(is)));
      std::memcpy(pin, n_comp, (size_t)n * sizeof(uint32_t));
      AFF_HIP_CHECK(hipMemcpyAsync(D.i_nc, pin, (size_t)n * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, st));
      AFF_HIP_CHECK(D.ncomp_idx.done(is, st));
    }
    // The same prefix in BLOCKS, which is what the candidate select's per-token count has to be:
    // ceil, so the partly-filled block holding a token's newest position is INSIDE its own count —
    // that block is the one the reference pins, and a floor here would put it out of reach.
    if (cand_block_ && a.cand_source >= 0 && layer == (uint32_t)a.cand_source && !bypass_cand) {
      if (!D.ncomp_idxb.fit((size_t)n * sizeof(uint32_t), kRingCountBudget, D.id)) return false;
      uint32_t bs = 0;
      uint32_t* const pinb = reinterpret_cast<uint32_t*>(D.ncomp_idxb.claim(&bs));
      AFF_BLOCK_AT(aff::BlockSite::NcompRing, AFF_HIP_CHECK(D.ncomp_idxb.wait(bs)));
      for (uint32_t t = 0; t < n; ++t)
        pinb[t] = (n_comp[t] + cand_block_ - 1u) / cand_block_;
      AFF_HIP_CHECK(hipMemcpyAsync(D.i_ncb, pinb, (size_t)n * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, st));
      AFF_HIP_CHECK(D.ncomp_idxb.done(bs, st));
    }
    const uint32_t rank_t0 = tp_split ? ((d == 0u) ? 0u : half) : 0u;
    const uint32_t rank_n = tp_split ? ((d == 0u) ? half : (n - half)) : n;
    // RoPE, QAT, and E4M3 quantization here: i_q holds the projection's RAW output, and i_w the head
    // weights — batch_indexer_q and batch_compress wrote both, on device.
    float* const q_ptr = D.i_q + (size_t)rank_t0 * n_head * a.dim;
    uint8_t* const q8_ptr = D.i_q8 + (size_t)rank_t0 * n_head * a.dim;
    float* const qs_ptr = D.i_qs + rank_t0;
    const uint32_t rank_pos0 = a.pos0 + rank_t0;
    if ((!idx_dec_v2_enabled() && rank_n < 64u) || !fuse_idx_q_enabled() ||
        !idx_rope_qat_quant_hip(q_ptr, q8_ptr, qs_ptr, rank_n, n_head, a.n_rot, rank_pos0,
                                a.rope.freq_scale, a.rope.theta_scale, a.rope.ext_factor, a.rope.lo,
                                a.rope.hi, st, a.hadamard)) {
      idx_rope_qat_hip(q_ptr, rank_n, n_head, a.n_rot, rank_pos0, a.rope.freq_scale,
                       a.rope.theta_scale, a.rope.ext_factor, a.rope.lo, a.rope.hi, st,
                       a.hadamard);
      // One scale a token over all 64 heads; the keys' own scales came with them.
      idx_quant_rows_hip(q_ptr, q8_ptr, qs_ptr, rank_n, n_head * a.dim, st);
    }
    // Scores in TILES of `i_tile_` tokens, because the score plane is [tokens][every candidate row]
    // and the candidate count is the context. Holding a whole 1536-token chunk of it costs 1.50 GiB
    // a card at a 1M cache, to carry values that idx_topk_mask consumes immediately and never reads
    // again. i_tile_ comes from a fixed BYTE budget (see idx_grow), so at every context short enough
    // for the plane to fit the tile is the whole chunk and this loop runs exactly once — same
    // launches, same arithmetic, same answer as before.
    //
    // Each token's row is independent, so tiling cannot move a score or a tie.
    if (!(gather && flash_ok) && !D.b_allow) return false;
    const bool use_cand_gather_step =
        use_gather_cand && !bypass_cand && (int64_t)layer > (int64_t)a.cand_source;
    const bool use_cand_emit_step =
        cand_block_ && a.cand_source >= 0 && !bypass_cand && layer == (uint32_t)a.cand_source;
    uint32_t eff_tile = i_tile_;
    if (idx_dyn_tile_enabled() && D.i_sc_bytes) {
      const uint32_t eff_row_elems =
          use_cand_gather_step ? (a.cand_topk_blocks * cand_block_) : n_keys;
      const size_t row_b = (size_t)std::max<uint32_t>(1u, eff_row_elems) * sizeof(float);
      eff_tile = (uint32_t)std::min<size_t>(rank_n, std::max<size_t>(1u, D.i_sc_bytes / row_b));
      if (use_cand_emit_step) {
        const uint32_t bsc_cap = D.i_bsc_rows ? D.i_bsc_rows : i_tile_;
        eff_tile = std::min(eff_tile, bsc_cap);
      }
      if (!(gather && flash_ok) && !b_allow_dense_ && D.b_allow_rows)
        eff_tile = std::min(eff_tile, D.b_allow_rows);
      if (idx_full_bq_enabled(b_cap_) && eff_tile < rank_n && eff_tile >= kIdxTokTile) {
        eff_tile &= ~(kIdxTokTile - 1u);
      }
    }
    for (uint32_t rel = 0; rel < rank_n; rel += eff_tile) {
      const uint32_t t0 = rank_t0 + rel;
      const uint32_t nt = std::min(eff_tile, rank_n - rel);
      const TopkScratch* const sp = (nt <= D.topk.tok_cap && D.topk.ready()) ? &D.topk : nullptr;
      uint8_t* const mrow = (gather && flash_ok)
                                ? nullptr
                                : (D.b_allow ? (b_allow_dense_ ? D.b_allow + (size_t)t0 * a_maxcomp_
                                                               : D.b_allow)
                                             : nullptr);
      if (b_nb_ <= kNarrowTok && gather) {
        D.check_badm_loan_write("batch_indexer(b_adm)", d, D.b_adm + (size_t)t0 * kAdmCap,
                                (size_t)nt * kAdmCap * sizeof(uint32_t));
      }
      if (use_cand_gather_step) {
        const uint32_t cand_keys_stride = a.cand_topk_blocks * cand_block_;
        const uint16_t* cids = D.b_cand_ids + (size_t)t0 * cand_topk_cap_;
        const uint32_t* cn = D.b_cand_n + t0;
        indexer_scores_cand_hip(D.i_q8 + (size_t)t0 * n_head * a.dim, D.i_qs + t0,
                                D.a_idx8_s[slot_][kl], D.a_idxs_s[slot_][kl],
                                D.i_w + (size_t)t0 * n_head, cids, cn, D.i_nc + t0, D.i_sc, nt,
                                n_keys, n_head, cand_topk_cap_, cand_block_, a.cand_topk_blocks,
                                cand_keys_stride, st);
        idx_topk_mask_cand_hip(D.i_sc, mrow, cids, cn, nt, cand_keys_stride, cand_topk_cap_,
                               cand_block_, a.cand_topk_blocks, a_maxcomp_, n_mask, topk, st, sp,
                               gather ? D.b_adm + (size_t)t0 * kAdmCap : nullptr,
                               gather ? D.b_admn + t0 : nullptr, kAdmCap);
      } else {
        indexer_scores_hip(D.i_q8 + (size_t)t0 * n_head * a.dim, D.i_qs + t0,
                           D.a_idx8_s[slot_][kl], D.a_idxs_s[slot_][kl],
                           D.i_w + (size_t)t0 * n_head, D.i_sc, nt, n_keys, n_head, st,
                           D.i_nc + t0);
        // The candidate pre-filter, per tile.
        if (cand_block_ && a.cand_source >= 0 && !bypass_cand) {
          if (nblk > cand_blocks_cap_) return false;
          if (b_nb_ <= kNarrowTok && layer == (uint32_t)a.cand_source) {
            D.check_by_loan_write("batch_indexer(i_bsc)", d, D.i_bsc,
                                  (size_t)nt * cand_blocks_cap_ * sizeof(float));
          }
          if (use_gather_cand && layer == (uint32_t)a.cand_source) {
            if (b_nb_ <= kNarrowTok) {
              D.check_bcand_loan_write("batch_indexer(b_cand_ids)", d,
                                       D.b_cand_ids + (size_t)t0 * cand_topk_cap_,
                                       (size_t)nt * cand_topk_cap_ * sizeof(uint16_t));
            }
            cand_note(layer, n_keys, nblk, a.cand_topk_blocks);
            idx_block_max_hip(D.i_sc, D.i_bsc, D.i_nc + t0, nt, n_keys, cand_blocks_cap_, nblk,
                              cand_block_, n_keys, st);
            if (!idx_topk_mask_cand_emit_hip(D.i_bsc, nullptr, D.i_ncb + t0, nt, cand_blocks_cap_,
                                             cand_blocks_cap_, nblk, a.cand_topk_blocks,
                                             D.b_cand_ids + (size_t)t0 * cand_topk_cap_,
                                             D.b_cand_n + t0, cand_topk_cap_, st, sp))
              return false;
          } else if (D.b_cand) {
            uint8_t* cand = D.b_cand + (size_t)t0 * cand_blocks_cap_;
            if ((int64_t)layer > (int64_t)a.cand_source) {
              if (b_cand_src_[slot_] != (int64_t)a.cand_source) return false;
              idx_apply_cand_hip(D.i_sc, cand, D.i_nc + t0, nt, n_keys, cand_blocks_cap_, n_keys,
                                 cand_block_, n_keys, st);
            } else if (layer == (uint32_t)a.cand_source) {
              cand_note(layer, n_keys, nblk, a.cand_topk_blocks);
              idx_block_max_hip(D.i_sc, D.i_bsc, D.i_nc + t0, nt, n_keys, cand_blocks_cap_, nblk,
                                cand_block_, n_keys, st);
              idx_topk_mask_hip(D.i_bsc, cand, D.i_ncb + t0, nt, cand_blocks_cap_, cand_blocks_cap_,
                                nblk, a.cand_topk_blocks, st);
            }
          }
        }
        // Straight into b_allow at the CHUNK's own token indexing; batch_attend then offsets by its
        // sub-batch. The mask never leaves the card.
        idx_topk_mask_hip(D.i_sc, mrow, D.i_nc + t0, nt, n_keys,
                          a_maxcomp_, n_mask, topk, st, sp,
                          gather ? D.b_adm + (size_t)t0 * kAdmCap : nullptr,
                          gather ? D.b_admn + t0 : nullptr, kAdmCap);
      }
    }
    if (tp_split) AFF_HIP_CHECK(hipEventRecord(D.ev_idx, st));
  }
  if (tp_split) {
    for (size_t d = 0; d < 2u; ++d) {
      const size_t p = 1u - d;
      Impl::Dev& D = impl_->dev[d];
      Impl::Dev& P = impl_->dev[p];
      const uint32_t p_t0 = (p == 0u) ? 0u : half;
      const uint32_t p_n = (p == 0u) ? half : (n - half);
      AFF_HIP_CHECK(aff_set_device(D.id));
      AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, P.ev_idx, 0));
      AFF_HIP_CHECK(hipMemcpyPeerAsync(D.b_adm + (size_t)p_t0 * kAdmCap, D.id,
                                       P.b_adm + (size_t)p_t0 * kAdmCap, P.id,
                                       (size_t)p_n * kAdmCap * sizeof(uint32_t), D.stream));
      AFF_HIP_CHECK(hipMemcpyPeerAsync(D.b_admn + p_t0, D.id, P.b_admn + p_t0, P.id,
                                       (size_t)p_n * sizeof(uint32_t), D.stream));
      if (use_gather_cand && !bypass_cand && layer == (uint32_t)a.cand_source) {
        AFF_HIP_CHECK(hipMemcpyPeerAsync(D.b_cand_ids + (size_t)p_t0 * cand_topk_cap_, D.id,
                                         P.b_cand_ids + (size_t)p_t0 * cand_topk_cap_, P.id,
                                         (size_t)p_n * cand_topk_cap_ * sizeof(uint16_t), D.stream));
        AFF_HIP_CHECK(hipMemcpyPeerAsync(D.b_cand_n + p_t0, D.id, P.b_cand_n + p_t0, P.id,
                                         (size_t)p_n * sizeof(uint32_t), D.stream));
      }
      AFF_HIP_CHECK(hipEventRecord(D.ev_idx_read, D.stream));
    }
    b_idx_tp_read_pending_ = true;
  }
  if (cand_block_ && a.cand_source >= 0 && layer == (uint32_t)a.cand_source) {
    b_cand_src_[slot_] = (int64_t)a.cand_source;
    b_cand_bypassed_[slot_] = bypass_cand;
  }
  // The index source that OWNS these admissions — see indexer_one for why the stamp is the owner
  // and not the caller.
  b_idx_layer_[slot_] = (int64_t)idxl(layer);
  a_idx_gather_[slot_] = topk <= kAdmCap;
  a_idx_topk_[slot_] = topk;
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_attend(uint32_t layer, uint32_t b0, uint32_t n, uint32_t pos0,
                            const uint8_t* allowed, uint32_t mask_stride, const uint32_t* n_comp,
                            float scale, uint32_t raw_floor) {
  if (!attn_ok_ || layer >= impl_->dev[0].a_raw_s[slot_].size() || !b_nb_ || !n || !a_ring_) return false;
  AFF_TRACE(25);
  if (b0 + n > b_nb_) return false;
  // The indexer writes b_allow for its OWN layer only. Keyed by layer rather than a bare flag: a
  // stale one would hand attention the previous layer's admissions, which is not a crash — it is a
  // model that quietly attends to the wrong rows.
  const bool dev_mask = b_idx_layer_[slot_] == (int64_t)idxl(layer);
  uint32_t n_comp_max = 0;
  if (n_comp) for (uint32_t t = 0; t < n; ++t) n_comp_max = std::max(n_comp_max, n_comp[t]);
  if (n_comp_max > a_maxcomp_) return false;          // caller falls back rather than truncating
  const bool flash = a_dt_ == KvDtype::FP8R && a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u;
  const bool gather = dev_mask && a_idx_gather_[slot_];
  const bool use_dense = !gather && (dev_mask || (allowed && n_comp_max));
  if (!b_allow_dense_ && use_dense) return false;
  const bool skip_ncomp =
      kv_skip_dead_ncomp_enabled() && flash && (gather || n_comp_max == 0u);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (!skip_ncomp) {
      if (!D.b_ncomp || !D.ncomp.fit((size_t)b_nb_ * sizeof(uint32_t), kRingCountBudget, D.id)) return false;
      // The ring slot, and the wait that says its last transfer is done. Only binds when the host is a
      // whole ring of layers ahead of the card, where it is not the thing holding anything up.
      uint32_t ns = 0;
      uint32_t* const pin = (uint32_t*)D.ncomp.claim(&ns);
      AFF_BLOCK_AT(aff::BlockSite::NcompRing, AFF_HIP_CHECK(D.ncomp.wait(ns)));
      if (n_comp) std::memcpy(pin, n_comp, n * sizeof(uint32_t));
      else        std::memset(pin, 0, n * sizeof(uint32_t));
      AFF_HIP_CHECK(hipMemcpyAsync(D.b_ncomp, pin, n * sizeof(uint32_t), hipMemcpyHostToDevice,
                                   D.stream));
      AFF_HIP_CHECK(D.ncomp.done(ns, D.stream));
    }
    // b_allow is already correct for this layer: batch_indexer wrote it in place on this stream.
    // A caller arriving with a host-side mask instead has nowhere to put it, and proceeding would
    // hand attention the previous layer's admissions — not a crash, a model that quietly attends to
    // the wrong rows. So this refuses.
    if (!dev_mask && allowed && n_comp_max) {
      aff::ui::err("batch_attend: layer %u wants a host-supplied indexer mask, and the pinned "
                   "staging for one no longer exists. The device indexer covers every ratio-4 "
                   "layer; a layer outside that set must attend unmasked.\n", layer);
      return false;
    }
    // The flash kernel is the fp8 WMMA one; it reads FP8R and only FP8R, because a per-64 scale
    // cannot be folded out of the PV matrix multiply (see attention_gpu.h). It is compiled for a
    // 512-wide head and needs whole 16-head tiles, so anything else falls through to the kernel that
    // walks keys on the VALU. In isolation that is two orders of magnitude at short context, and the
    // difference between running and not at long context.
    // With the tile-sized mask (batch_init) attention MUST read the compacted gather list; a path
    // that dereferences the chunk-indexed full plane would read a tile row as if it were the
    // chunk's. That is exactly `use_dense` below. When it is false attention is handed nullptr and
    // attends every compressed row (a short prompt whose indexer never ran), which is unchanged.
    static const bool kv_split_live = [] {
      const char* v = std::getenv("AFF_KV_SPLIT_LIVE");
      return v && *v && std::strcmp(v, "0") != 0;
    }();
    const uint32_t kl = kvl(layer);
    const uint32_t full_r = (kl < a_comp_rows_.size()) ? a_comp_rows_[kl] : 0u;
    uint32_t comp_split_hint = gather ? a_idx_topk_[slot_] : n_comp_max;
    if (kv_split_live && gather && full_r && a_max_pos_) {
      const uint64_t live_r = ((uint64_t)(pos0 + n) * full_r + a_max_pos_ - 1ull) / a_max_pos_;
      const uint32_t max_live_comp = (uint32_t)std::min<uint64_t>(full_r, live_r);
      if (max_live_comp < comp_split_hint) comp_split_hint = max_live_comp;
    }
    if (flash) {
      if (b_nb_ <= kNarrowTok && D.fsplit.o && a_hpr_ && D.fsplit.slots && D.fsplit.tok_cap) {
        D.check_by_loan_write("batch_attend(fsplit.o)", d, D.fsplit.o,
                              flash_split_bytes(D.fsplit.tok_cap, a_hpr_, D.fsplit.slots, nullptr));
      }
      const float* q_sc = D.b_qtm_e4m3 ? b_qtm_qscales(D.b_qtm, a_hpr_, a_width_, b_nb_) : nullptr;
      const uint32_t* const flash_ncv =
          gather ? (D.b_admn + b0) : (skip_ncomp ? nullptr : D.b_ncomp);
      mqa_attend_flash_hip(D.b_qtm, D.a_raw_s[slot_][layer], D.a_comp_s[slot_][kvl(layer)],
                           gather ? nullptr
                                  : (dev_mask ? D.b_allow + (size_t)b0 * a_maxcomp_
                                              : ((allowed && n_comp_max) ? D.b_allow : nullptr)),
                           flash_ncv, /*n_comp1=*/0u, D.a_sink[layer],
                           D.b_htm, b0, n, b_nb_, pos0,
                           a_sliding_, a_ring_, a_maxcomp_, a_hpr_, scale, D.stream,
                           /*q_bf16=*/!D.b_qtm_e4m3, &D.fsplit, comp_split_hint,
                           gather ? D.b_adm + (size_t)b0 * kAdmCap : nullptr, kAdmCap, raw_floor,
                           q_sc);
      const uint32_t nraw_est =
          std::min<uint32_t>((pos0 + n > raw_floor) ? (pos0 + n - raw_floor) : 0u, a_sliding_);
      const uint32_t n_kv_est = nraw_est + comp_split_hint;
      if (n <= 16u && !impl_->draft_graph_capturing && n_kv_est >= 4096u) {
        aff::aff_launch_cp_bridge(D.stream);
      }
    } else
      mqa_attend_batch_hip(a_dt_, D.b_qtm, D.a_raw_s[slot_][layer], D.a_comp_s[slot_][kvl(layer)],
                           dev_mask ? D.b_allow + (size_t)b0 * a_maxcomp_
                                    : ((allowed && n_comp_max) ? D.b_allow : nullptr),
                           D.b_ncomp, D.a_sink[layer], D.b_htm, b0, n, b_nb_, pos0, a_sliding_,
                           a_ring_, n_comp_max, a_maxcomp_, a_hpr_, a_width_, a_rot_, scale,
                           D.stream, /*q_bf16=*/true, 0u, 0u, raw_floor);
  }
  ++st_.calls;
  return true;                                        // no sync: every source was pinned
}

bool DenseGpu::batch_attn_out(int32_t hwa, int32_t hwb, uint32_t n_head, uint32_t width,
                              uint32_t n_rot, RopeDerived rope, uint32_t n_groups, uint64_t rank,
                              uint64_t hidden) {
  if (!b_nb_ || hwa < 0 || hwb < 0) return false;
  b_kvn_pending_ = false;
  AFF_TRACE(26);
  if ((size_t)hwa >= ent_.size() || (size_t)hwb >= ent_.size()) return false;
  const Entry& A = ent_[hwa]; const Entry& B = ent_[hwb];
  if (A.split != Split::Row || B.split != Split::Col) return false;
  if (A.quant == AFF_FP8_E4M3 && (rank % 128)) return false;
  const size_t R = impl_->dev.size();
  const uint32_t group_dim = (n_head / n_groups) * width;
  const bool g_is_blk = impl_->dev[0].b_g && (impl_->dev[0].b_g == impl_->dev[0].b_block);
  uint64_t max_woa_rows = 0;
  for (size_t d = 0; d < R; ++d) {
    if (A.sh[d].row0 % rank || A.sh[d].nrows % rank) return false;
    if (A.sh[d].nrows != B.sh[d].ncols || A.sh[d].row0 != B.sh[d].col0) return false;
    if (A.sh[d].nrows > b_g_cap_) return false;
    max_woa_rows = std::max<uint64_t>(max_woa_rows, A.sh[d].nrows);
  }
  if (g_is_blk && max_woa_rows && !ensure_by((uint32_t)max_woa_rows)) return false;
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    float* const woa_buf = (D.b_g == D.b_block) ? D.b_y : D.b_g;
    const uint32_t ng = (uint32_t)(A.sh[d].nrows / rank);
    AFF_HIP_CHECK(aff_set_device(D.id));
    // Both sides of the flash kernel, taken here because here is where both are still live and the
    // shapes are in scope. b_heads aliases b_qtm and at this point still holds the transposed q the
    // kernel READ; b_htm aliases b_q and holds what it WROTE. See the alias note in batch_init.
    const bool o_qdq_on = o_fp8_qdq_enabled();
    static const bool fused_prep_on = [] {
      const char* v = std::getenv("AFF_FUSED_ATTN_OUT_PREP");
      return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    const bool do_qdq = o_qdq_on && ((a_hpr_ * width) % 32u) == 0u;
    const uint64_t nq = (uint64_t)ng * group_dim;
    const size_t q8_bytes = (size_t)nq * b_nb_;
    const size_t sc_off = (q8_bytes + 255u) & ~size_t(255);
    const size_t sc_bytes = (size_t)(nq / 32u) * b_nb_;
    const size_t qtm_bytes = D.b_q_floats * sizeof(uint16_t);
    const bool use_fp8_woa =
        (A.sh[d].ps || (attn_out_a_fp8_enabled() && do_qdq)) && do_qdq &&
        A.quant == AFF_FP8_E4M3 && A.sh[d].scales != nullptr && (group_dim % 128u) == 0u &&
        (rank % 16u) == 0u && nq == (uint64_t)a_hpr_ * width && D.b_heads &&
        qtm_bytes >= sc_off + sc_bytes;
    if (b_nb_ <= kNarrowTok) {
      D.check_qtm_loan_write(
          "batch_attn_out(b_heads)", d, D.b_heads,
          use_fp8_woa ? (sc_off + sc_bytes) : ((size_t)nq * b_nb_ * sizeof(uint16_t)));
      if (woa_buf == D.b_y) {
        D.check_by_loan_write("batch_attn_out(b_y)", d, woa_buf,
                              (size_t)A.sh[d].nrows * b_nb_ * sizeof(float));
      }
    }
    const uint32_t* const pos_dev =
        (impl_->draft_graph_capturing && impl_->draft_graph_full_stage) ? D.b_draft_dyn_pos
                                                                        : nullptr;
    bool did_fused_woa_q8 = false;
    if (use_fp8_woa) {
      uint8_t* const q8 = reinterpret_cast<uint8_t*>(D.b_heads);
      uint8_t* const sc = q8 + sc_off;
      {
        AFF_TRACE(42);
        if (!batch_attn_out_prep_fp8_hip(D.b_htm, q8, sc, ng, group_dim, width, n_rot, b_pos0_,
                                         rope, -1.0f, b_nb_, D.stream, pos_dev))
          return false;
      }
      if (fuse_woa_q8_enabled() && q8_ok(hwb, B.sh[d].ncols) &&
          B.sh[d].ncols == (uint64_t)ng * rank && !xrank_trace_enabled() &&
          q_slot(d, (uint32_t)B.sh[d].ncols)) {
        if (b_nb_ <= kNarrowTok) {
          D.check_q8_loan_write("batch_attn_out(q8)", d, D.q8, (size_t)b_nb_ * B.sh[d].ncols);
        }
        D.clear_q8_tail();
        AFF_TRACE(43);
        did_fused_woa_q8 = batch_gemm_fp8_grouped_b32_q8_hip(
            (const uint8_t*)A.sh[d].data, (const uint8_t*)A.sh[d].scales, q8, sc, D.q8, D.qs, ng,
            (uint32_t)rank, group_dim, b_nb_, D.stream, A.sh[d].ps);
      }
      if (!did_fused_woa_q8) {
        AFF_TRACE(43);
        batch_gemm_fp8_grouped_b32_hip((const uint8_t*)A.sh[d].data,
                                       (const uint8_t*)A.sh[d].scales, q8, sc, woa_buf, ng,
                                       (uint32_t)rank, group_dim, b_nb_, D.stream, A.sh[d].ps);
      }
    } else {
      {
        AFF_TRACE(42);
        if (!fused_prep_on ||
            !batch_attn_out_prep_hip(D.b_htm, D.b_heads, a_hpr_, width, n_rot, b_pos0_, rope,
                                     -1.0f, b_nb_, do_qdq, D.stream, pos_dev)) {
          if (pos_dev) return false;
          batch_transpose_bf16_hip(D.b_htm, D.b_heads, (uint32_t)((uint64_t)a_hpr_ * width), b_nb_, 0,
                                   D.stream);
          // V carried the rotated tail, so undo the rotation. Sine negated: this is the INVERSE.
          batch_rope_tail_bf16_hip(D.b_heads, a_hpr_, width, n_rot, b_pos0_, rope, -1.0f, b_nb_,
                                   D.stream);
          if (do_qdq) {
            batch_o_fp8_qdq_bf16_hip(D.b_heads, (a_hpr_ * width) / 32u, b_nb_, D.stream);
          }
        }
      }
      // wo_a stays on the bf16 kernel and only wo_b goes W8A8. The grouped projection is the one shape
      // where W8A8 LOSES, because of the activation stride: its operand is the heads buffer, 16384
      // wide per card, and each group reads a 4096-wide window, so a token's row is 16 KiB from the
      // next and the fp8 kernel stages 128 scattered 32-byte pieces per step where the bf16 kernel
      // reads 32 consecutive floats a wave. On top of that, one quantise pass over [16384][nb] is
      // 67 MB of reads for four small GEMMs. Quantising each window compactly would fix both, at four
      // passes rather than one.
      {
        AFF_TRACE(43);
        batch_gemm_grouped_hip(A.quant, A.sh[d].data, A.sh[d].scales, D.b_heads, woa_buf, ng,
                               group_dim, (uint32_t)rank, b_nb_, D.stream, /*x_bf16=*/true);
      }
    }
    // Row-split, so no single card's value is comparable between two rank counts — but the SUM over
    // cards is, because it is the same 64 heads either way, only dealt differently.
    if (!did_fused_woa_q8)
      xrank_trace((uint32_t)d, "woa", woa_buf, (size_t)ng * rank * b_nb_ * sizeof(float), D.stream);
    // Straight into the block: the attention sublayer's block is written, not accumulated, and
    // what lands here is this card's PARTIAL for block_reduce to finish.
    {
      AFF_TRACE(44);
      if (did_fused_woa_q8) {
        D.q8_src = nullptr;
        D.clear_q8_tail();
        D.q8_act = D.q8;
        D.qs_act = D.qs;
        D.q_active_dim = (uint32_t)B.sh[d].ncols;
        norm_q8_invalidate(D.id, D.b_norm);
        batch_gemm_ent_q8(d, hwb, D.b_block, hidden, B.sh[d].ncols);
      } else if (q8_ok(hwb, B.sh[d].ncols) && quant_act(d, woa_buf, (uint32_t)B.sh[d].ncols)) {
        batch_gemm_ent_q8(d, hwb, D.b_block, hidden, B.sh[d].ncols);
      } else {
        batch_gemm_ent(d, hwb, woa_buf, D.b_block, hidden, B.sh[d].ncols);
      }
    }
    // This card's partial, BEFORE the crossing. With `attn_red` it brackets the all-reduce, which is
    // the only thing between two sublayers that both cards touch. See gpu/digest.h.
  }
  ++st_.calls;
  return true;
}

template <typename EntryT>
inline void resolve_pf_entry(const std::vector<EntryT>& ent, int32_t h,
                             const void* ptr[kTpMaxRanks], size_t& bytes) {
  ptr[0] = ptr[1] = nullptr;
  bytes = 0u;
  if (h < 0 || (size_t)h >= ent.size()) return;
  const EntryT& e = ent[h];
  // Never prefetch >16 MiB streaming tensors (e.g. 75 MiB engram_wkv or 320 MiB head) into MALL.
  if (e.is_engram && engram_wkv_nt_enabled()) return;
  size_t b = 0u;
  for (size_t d = 0; d < 2; ++d) {
    const auto& s = e.sh[d];
    ptr[d] = s.data ? s.data : (const void*)s.b12_sm;
    const size_t sb = s.data ? (size_t)s.data_bytes
                             : (s.b12_sm ? (size_t)s.nrows * s.ncols : 0u);
    if (d == 0 || (sb > 0u && (b == 0u || sb < b))) b = sb;
  }
  if (ptr[0] && ptr[1] && b > 0u && b <= (size_t)(16u << 20)) bytes = b;
  else { ptr[0] = ptr[1] = nullptr; bytes = 0u; }
}

void DenseGpu::batch_prefetch_hint(int32_t h0, int32_t h1) {
  pending_pf0_ = h0;
  pending_pf1_ = h1;
}

bool DenseGpu::try_tp_ar_fp8_hc_expand(bool has_control, uint32_t n_embd, uint32_t n_hc) {
  if (b_ar_pending_ != n_embd || b_nb_ <= kNarrowTok || (b_nb_ & 3u) != 0u || !impl_->tp.ready ||
      impl_->dev.size() != 2 || xrank_trace_enabled() ||
      (has_control && n_hc != 1u && n_hc != 2u && n_hc != 4u && n_hc != 8u)) {
    return false;
  }
  uint16_t* out_p[kTpMaxRanks] = {};
  float* blk_p[kTpMaxRanks] = {};
  const uint16_t* hc_p[kTpMaxRanks] = {};
  const float* post_p[kTpMaxRanks] = {};
  const float* comb_p[kTpMaxRanks] = {};
  for (size_t d = 0; d < 2; ++d) {
    Impl::Dev& D = impl_->dev[d];
    keepalive_notify_active(D.id);
    out_p[d] = has_control ? (D.b_hc_next ? D.b_hc_next : D.b_hc) : D.b_hc;
    blk_p[d] = D.b_block;
    hc_p[d] = D.b_hc;
    post_p[d] = D.b_post;
    comb_p[d] = D.b_comb;
  }
  const bool tp_fp8_ok = tp_ar_fp8_batch_hc_expand_live(
      impl_->tp, out_p, blk_p, hc_p, post_p, comb_p, n_embd, n_hc, b_nb_, b_live_, has_control,
      /*zb=*/1);
  aff_invalidate_tls_device();
  if (!tp_fp8_ok) {
    return false;
  }
  b_ar_pending_ = 0;
  for (size_t d = 0; d < 2; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (has_control && D.b_hc_next) std::swap(D.b_hc, D.b_hc_next);
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
  }
  if (!impl_->draft_graph_capturing && (++tp_calls_ & 511u) == 0u) tp_check(impl_->tp);
  return true;
}

bool DenseGpu::batch_hc_post(bool has_control, uint32_t n_embd, uint32_t n_hc) {
  const int32_t pf0 = pending_pf0_;
  const int32_t pf1 = pending_pf1_;
  pending_pf0_ = -1;
  pending_pf1_ = -1;
  if (!b_nb_) return false;
  AFF_TRACE(27);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    batch_shexp_join(d);
    if (!impl_->draft_graph_capturing && D.route_cons_pending &&
        D.ev_route_cons[D.route_cons_slot]) {
      AFF_HIP_CHECK(aff_set_device(D.id));
      const uint32_t rslot = D.route_cons_slot;
      AFF_HIP_CHECK(hipEventRecord((hipEvent_t)D.ev_route_cons[rslot], D.stream));
      D.route_cons_recorded[rslot] = true;
      D.route_cons_pending = false;
    }
  }
  const bool ar_fits = b_ar_pending_ == n_embd && impl_->tp.ready && impl_->dev.size() == 2 &&
                       b_nb_ <= kNarrowTok && b_live_ > 0 && b_live_ <= b_nb_ &&
                       !xrank_trace_enabled() &&
                       ((size_t)n_embd * b_live_ * sizeof(float) <= impl_->tp.scratch_peer_bytes) &&
                       (!has_control || n_hc == 1 || n_hc == 2 || n_hc == 4 || n_hc == 8);
  const bool ar = b_ar_pending_ != 0 && ar_fits;
  if (!ar_fits && try_tp_ar_fp8_hc_expand(has_control, n_embd, n_hc)) {
    return true;
  }
  if (b_ar_pending_ && !ar_fits) {
    float* p[kMaxRanks];
    for (size_t d = 0; d < impl_->dev.size(); ++d) p[d] = impl_->dev[d].b_block;
    reduce(p, p, (uint64_t)b_ar_pending_ * b_nb_);
    if (!impl_->draft_graph_capturing) {
      for (size_t d = 0; d < impl_->dev.size(); ++d) {
        AFF_HIP_CHECK(aff_set_device(impl_->dev[d].id));
        xrank_trace((uint32_t)d, "blk", impl_->dev[d].b_block,
                    (size_t)b_ar_pending_ * b_nb_ * sizeof(float), impl_->dev[d].stream);
      }
      if ((++tp_calls_ & 511u) == 0u) tp_check(impl_->tp);
    }
  }
  b_ar_pending_ = 0;
  if (ar) {
    const bool next_is_engram = (pf0 >= 0 && (size_t)pf0 < ent_.size() && ent_[pf0].is_engram);
    const bool fuse_pre = fuse_ar_rmsnorm_enabled() && has_control && shift_pre_ &&
                          (b_nb_ == kNarrowTok) &&
                          impl_->dev[0].b_pre_prev && impl_->dev[1].b_pre_prev &&
                          impl_->dev[0].b_cur && impl_->dev[1].b_cur &&
                          impl_->dev[0].b_hcp && impl_->dev[1].b_hcp && !next_is_engram;
    uint16_t* out_p[kTpMaxRanks] = {};
    float* blk_p[kTpMaxRanks] = {};
    const uint16_t* hc_p[kTpMaxRanks] = {};
    const float* post_p[kTpMaxRanks] = {};
    const float* comb_p[kTpMaxRanks] = {};
    const float* pre_p[kTpMaxRanks] = {};
    float* cur_p[kTpMaxRanks] = {};
    float* part_p[kTpMaxRanks] = {};
    for (size_t d = 0; d < 2; ++d) {
      Impl::Dev& D = impl_->dev[d];
      keepalive_notify_active(D.id);
      out_p[d] = has_control ? (D.b_hc_next ? D.b_hc_next : D.b_hc) : D.b_hc;
      blk_p[d] = D.b_block;
      hc_p[d] = D.b_hc;
      post_p[d] = D.b_post;
      comb_p[d] = D.b_comb;
      pre_p[d] = fuse_pre ? D.b_pre_prev : nullptr;
      cur_p[d] = fuse_pre ? D.b_cur : nullptr;
      part_p[d] = fuse_pre ? D.b_hcp : nullptr;
      D.b_ar_precollapsed = false;
      D.b_ar_npart = 0;
    }
    const void* pf_p0[kTpMaxRanks] = {};
    const void* pf_p1[kTpMaxRanks] = {};
    size_t pf_b0 = 0u, pf_b1 = 0u;
    uint32_t pf_blocks = 0u;
    if (prefetch_beside_enabled() && b_nb_ <= kNarrowTok && !impl_->capture_active) {
      resolve_pf_entry(ent_, pf0, pf_p0, pf_b0);
      resolve_pf_entry(ent_, pf1, pf_p1, pf_b1);
      if (pf_b0 > 0u || pf_b1 > 0u) pf_blocks = prefetch_blocks_cfg();
    }
    uint32_t npart = 0u;
    const bool tp_hc_ok = tp_ar_batch_hc_expand(
        impl_->tp, out_p, blk_p, hc_p, post_p, comb_p, n_embd, n_hc, b_nb_, b_live_, has_control,
        /*zb=*/1, nullptr, 0u, 0u, 0u, 0u, 0u, 0u, pre_p, cur_p, part_p, &npart, pf_p0, pf_b0,
        pf_p1, pf_b1, pf_blocks);
    aff_invalidate_tls_device();
    if (!tp_hc_ok)
      return false;
    for (size_t d = 0; d < 2; ++d) {
      Impl::Dev& D = impl_->dev[d];
      if (has_control && D.b_hc_next) std::swap(D.b_hc, D.b_hc_next);
      D.b_ar_precollapsed = (fuse_pre && npart > 0u);
      D.b_ar_npart = D.b_ar_precollapsed ? npart : 0u;
    }
    if (!impl_->draft_graph_capturing && (++tp_calls_ & 511u) == 0u) tp_check(impl_->tp);
    return true;
  }
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (has_control) {
      // `zb`: this pass visits every element of the sublayer accumulator, so it leaves it zeroed
      // and the next sublayer needs no memset. See batch_hc_expand_reg_kernel.
      uint16_t* const out_hc = D.b_hc_next ? D.b_hc_next : D.b_hc;
      batch_hc_expand_hip(out_hc, D.b_block, D.b_hc, D.b_post, D.b_comb, n_embd, n_hc, b_nb_,
                          /*zb=*/1, D.stream);
      if (D.b_hc_next) std::swap(D.b_hc, D.b_hc_next);
    } else {
      // Lane 0 only, exactly as the host and single-token paths do it for a layer with no control.
      batch_hc_add_bf16_hip(D.b_hc, D.b_block, (uint64_t)n_embd * b_nb_, /*zb=*/1, D.stream);
    }
  }
  return true;
}

bool DenseGpu::batch_router(int32_t h, uint32_t n_expert, uint64_t n_embd, float* logits) {
  AFF_TRACE(28);
  if (h < 0 || (size_t)h >= n_router_ || !b_nb_) return false;
  if (!ensure_by(n_expert) || !ensure_btm(n_expert)) return false;
  const size_t R = impl_->dev.size();
  const bool r0_only = router_rank0_only_enabled();
  const size_t owner = impl_->router_owner_for(h);
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    uint64_t r0 = 0, nr = 0;
    router_band(d, R, n_expert, r0_only, owner, &r0, &nr);
    if (!D.router[h] || !nr) continue;
    AFF_HIP_CHECK(aff_set_device(D.id));
    batch_gemm_hip(AFF_BF16, D.router[h] + r0 * n_embd, nullptr, D.b_norm, D.b_y,
                   (uint32_t)nr, (uint32_t)n_embd, b_nb_, D.stream);
    batch_stage_out(d, D.b_y, (uint32_t)nr, 0);
  }
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    uint64_t r0 = 0, nr = 0;
    router_band(d, R, n_expert, r0_only, owner, &r0, &nr);
    if (!D.router[h] || !nr) continue;
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_DRAIN_AT(D, aff::BlockSite::Router);
    for (uint32_t b = 0; b < b_live_; ++b)
      std::memcpy(logits + (size_t)b * n_expert + r0,
                  D.h_tm + (size_t)b * nr, nr * sizeof(float));
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_norm_fetch(float* norm_host) {
  if (!b_nb_ || !norm_host || !b_norm_rows_) return false;
  AFF_TRACE(30);
  if (!ensure_btm(b_norm_rows_)) return false;
  Impl::Dev& D = impl_->dev[0];                       // replicated: the two are identical
  AFF_HIP_CHECK(aff_set_device(D.id));
  batch_stage_out(0, D.b_norm, b_norm_rows_, 0);
  AFF_DRAIN_AT(D, aff::BlockSite::NormFetch);
  std::memcpy(norm_host, D.h_tm, (size_t)b_live_ * b_norm_rows_ * sizeof(float));
  ++st_.calls;
  return true;
}

bool DenseGpu::router_scratch(size_t rank, uint32_t n_expert, uint32_t k) {
  if (rank >= impl_->dev.size() || !b_cap_ || !n_expert || !k) return false;
  Impl::Dev& D = impl_->dev[rank];
  const uint32_t bias_stride = std::max(std::max(r_max_expert_, n_expert), D.r_bias_stride);
  if (D.h_rn && k <= D.r_k_cap && n_expert <= D.r_bias_stride &&
      D.rbias_src.size() >= n_router_)
    return true;
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  const bool first_alloc = !D.h_rn;
  if (!first_alloc) AFF_HIP_CHECK(hipStreamSynchronize(D.stream));
  const uint32_t k_alloc = std::max(D.r_k_cap, k);
  // b_cap_, NOT b_nb_. b_nb_ is THIS chunk's rounded token count, and the first chunk of a run can
  // be a short prompt; sizing from it and then meeting a full chunk overruns the allocation, which
  // surfaces as "invalid argument" on the copy rather than as a bad answer. h_rn is assigned last
  // and is the guard, so a partial failure retries rather than leaving half-null pointers behind a
  // satisfied test.
  const size_t nk = (size_t)b_cap_ * k_alloc;
  // sel, wt and n in ONE allocation, device and pinned alike, in that order: the three come back
  // together every layer, and as three allocations that is three D2H copies — each of which ROCm
  // runs as a copyBuffer kernel carrying a full dispatch gap. Contiguous, it is one copy.
  const size_t o_wt = nk * sizeof(uint32_t), o_n = o_wt + nk * sizeof(float);
  const size_t back = o_n + (size_t)b_cap_ * sizeof(uint32_t);
  // The UPWARD staging is a ring of the same block, because a hash layer hands the card a selection
  // the host looked up and then goes straight on to the next layer. `hb` below stays a single block:
  // it is the D2H direction, where the host is the consumer and the copy has already landed by the
  // time anything reads it. Only the H2D direction can be overwritten under a pending DMA.
  if (!D.rsel.fit(back, kRingCountBudget, D.id)) return false;
  void* hb_raw = nullptr;
  if (hipHostMalloc(&hb_raw, back, hipHostMallocDefault) != hipSuccess) return false;
  void* b_rsel_new = nullptr;
  void* b_rbias_new = nullptr;
  void* b_rres_new = nullptr;
  void* b_rarrive_new = nullptr;
  const bool need_bias = first_alloc || bias_stride > D.r_bias_stride ||
                         D.rbias_src.size() < n_router_;
  const bool need_arrive = (D.b_rarrive == nullptr);
  // One slice per router handle with uniform bias_stride (max n_expert across target
  // and draft stages), so draft stages (n_expert=128) never alias target layers' slots.
  const size_t bias_bytes = (size_t)n_router_ * bias_stride * sizeof(float);
  const size_t res_bytes = (size_t)bias_stride;
  if (first_alloc) {
    const RuntimeAllocItem items[] = {
      {&b_rsel_new, back, false},
      {&b_rbias_new, bias_bytes, false},
      {&b_rres_new, res_bytes, false},
      {&b_rarrive_new, sizeof(uint32_t), false},
    };
    if (!runtime_slab_alloc(D, items, 4, "router scratch slab", nullptr)) {
      (void)hipHostFree(hb_raw);
      return false;
    }
  } else {
    bool ok = hipMalloc(&b_rsel_new, back) == hipSuccess;
    if (ok && need_bias) {
      ok = hipMalloc(&b_rbias_new, bias_bytes) == hipSuccess &&
           hipMalloc(&b_rres_new, res_bytes) == hipSuccess;
    }
    if (ok && need_arrive) {
      ok = hipMalloc(&b_rarrive_new, sizeof(uint32_t)) == hipSuccess;
    }
    if (!ok) {
      if (b_rsel_new) (void)hipFree(b_rsel_new);
      if (b_rbias_new) (void)hipFree(b_rbias_new);
      if (b_rres_new) (void)hipFree(b_rres_new);
      if (b_rarrive_new) (void)hipFree(b_rarrive_new);
      (void)hipHostFree(hb_raw);
      return false;
    }
    if (!first_alloc && !impl_->draft_graphs.empty()) invalidate_draft_graphs();
    if (D.h_rsel) (void)hipHostFree(D.h_rsel);
    if (D.b_rsel && !runtime_slab_owns(D, D.b_rsel)) (void)hipFree(D.b_rsel);
    if (need_bias) {
      if (D.b_rbias && !runtime_slab_owns(D, D.b_rbias)) (void)hipFree(D.b_rbias);
      if (D.b_rres && !runtime_slab_owns(D, D.b_rres)) (void)hipFree(D.b_rres);
    }
  }
  uint8_t* const db = (uint8_t*)b_rsel_new;
  uint8_t* const hb = (uint8_t*)hb_raw;
  D.b_rsel = (uint32_t*)db; D.b_rwt = (float*)(db + o_wt); D.b_rn = (uint32_t*)(db + o_n);
  if (need_bias) {
    D.b_rbias = (float*)b_rbias_new; D.b_rres = (uint8_t*)b_rres_new;
    D.rbias_src.assign(n_router_, nullptr);
    D.r_bias_stride = bias_stride;
  }
  if (need_arrive) {
    D.b_rarrive = (uint32_t*)b_rarrive_new;
    AFF_HIP_CHECK(hipMemsetAsync(D.b_rarrive, 0, sizeof(uint32_t), D.stream));
  }
  D.r_back = back; D.r_woff = o_wt; D.r_noff = o_n;
  D.r_k = k;
  D.r_k_cap = k_alloc;
  D.h_rsel = (uint32_t*)hb; D.h_rwt = (float*)(hb + o_wt);
  D.b_rsel_m = D.b_rsel; D.b_rwt_m = D.b_rwt;        // owner reads its own block
  D.h_rn = (uint32_t*)(hb + o_n);                    // last: it is the guard above
  return true;
}

// ---- the selection, pushed to every other card ---------------------------------------------------
//
// One allocation per rank laid out identically across owners, so the push is a single peer copy of
// the whole sel/wt/n block rather than three, and `route_dev` hands every rank the same shape.
bool DenseGpu::route_mirror(size_t owner, uint32_t n_expert, uint32_t k) {
  const size_t R = impl_->dev.size();
  if (R < 2) return true;
  if (owner >= R) return false;
  Impl::Dev& Downer = impl_->dev[owner];
  if (!Downer.r_back) return false;
  const size_t need_stride = std::max(impl_->route_slot_stride, Downer.r_back);
  if (need_stride > impl_->route_slot_stride && impl_->route_slot_stride > 0) {
    for (size_t rr = 0; rr < R; ++rr) {
      Impl::Dev& Dsync = impl_->dev[rr];
      bool any_ev = false;
      for (uint32_t s = 0; s < Impl::Dev::kRouteSlots; ++s) {
        if (Dsync.ev_route[s] || Dsync.ev_route_cons[s]) { any_ev = true; break; }
      }
      if (!any_ev) continue;
      AFF_HIP_CHECK(aff_set_device_force(Dsync.id));
      for (uint32_t s = 0; s < Impl::Dev::kRouteSlots; ++s) {
        if (Dsync.ev_route[s]) AFF_HIP_CHECK(hipEventSynchronize((hipEvent_t)Dsync.ev_route[s]));
        if (Dsync.ev_route_cons[s])
          AFF_HIP_CHECK(hipEventSynchronize((hipEvent_t)Dsync.ev_route_cons[s]));
      }
    }
    for (size_t r = 0; r < R; ++r) {
      Impl::Dev& Dr = impl_->dev[r];
      if (Dr.m_ring_loan_hi > Dr.m_ring_loan_lo && !vram_loan_reclaimed_) {
        reclaim_vram_loan_for_prefill();
      }
      if (!impl_->draft_graphs.empty() || impl_->capture_active) invalidate_draft_graphs();
      if (Dr.m_ring && !runtime_slab_owns(Dr, Dr.m_ring)) (void)hipFree(Dr.m_ring);
      Dr.m_ring = nullptr;
      Dr.m_ring_bytes = 0u;
      Dr.m_ring_loan_lo = 0u;
      Dr.m_ring_loan_hi = 0u;
      Dr.m_ring_reclaimed_hi = 0u;
      Dr.route_cons_pending = false;
      Dr.route_cons_slot = 0u;
      for (uint32_t s = 0; s < Impl::Dev::kRouteSlots; ++s) Dr.route_cons_recorded[s] = false;
    }
    for (uint32_t s = 0; s < Impl::Dev::kRouteSlots; ++s) {
      impl_->route_dec_slot[s] = false;
      impl_->route_has_ev_slot[s] = false;
    }
    for (size_t rr = 0; rr < kMaxRanks; ++rr) impl_->route_ready_owner[rr] = 0;
  }
  for (size_t r = 0; r < R; ++r) {
    if (r == owner) continue;
    Impl::Dev& D = impl_->dev[r];
    if (!D.m_ring) {
      AFF_HIP_CHECK(aff_set_device_force(D.id));
      void* p = nullptr;
      const size_t ring_bytes = need_stride * Impl::Dev::kRouteSlots;
      if (hipMalloc(&p, ring_bytes) != hipSuccess) return false;
      D.m_ring = p;
      D.m_ring_bytes = ring_bytes;
    }
    if (loan_extra_ranges_enabled() && !D.m_ring_dec) {
      AFF_HIP_CHECK(aff_set_device_force(D.id));
      void* pdec = nullptr;
      if (hipMalloc(&pdec, Impl::Dev::kRouteDecSlotStride * Impl::Dev::kRouteSlots) != hipSuccess)
        return false;
      D.m_ring_dec = pdec;
    }
  }
  if (aff_fast_memset_p2p_enabled() && impl_->tp.ready && all_ranks_p2p_ok(impl_->dev)) {
    const size_t flag_bytes =
        (size_t)kMaxRanks * Impl::Dev::kRouteSlots * sizeof(unsigned long long);
    for (size_t r = 0; r < R; ++r) {
      Impl::Dev& Dr = impl_->dev[r];
      if (!Dr.m_route_fg || !Dr.route_fg_eager_flag || !Dr.route_fg_graph_flag) {
        AFF_HIP_CHECK(aff_set_device_force(Dr.id));
        if (!p2p_fg_slab_alloc_dev(Dr, r == 0u, /*need_mk=*/false, /*need_route=*/true,
                                   /*need_head=*/(r == 0u), nullptr)) {
          (void)hipGetLastError();
        }
      }
      if (!Dr.route_prod_seq || !Dr.route_cons_seq) {
        AFF_HIP_CHECK(aff_set_device_force(Dr.id));
        std::vector<RuntimeAllocItem> seq_items;
        if (!Dr.route_prod_seq) {
          seq_items.push_back({reinterpret_cast<void**>(&Dr.route_prod_seq), flag_bytes, true});
        }
        if (!Dr.route_cons_seq) {
          seq_items.push_back({reinterpret_cast<void**>(&Dr.route_cons_seq), flag_bytes, true});
        }
        if (!runtime_slab_alloc(Dr, seq_items.data(), seq_items.size(), "route p2p seq slab",
                                nullptr)) {
          (void)hipGetLastError();
        }
      }
    }
  }
  if (impl_->route_slot_stride < need_stride) impl_->route_slot_stride = need_stride;
  for (size_t r = 0; r < R; ++r) {
    Impl::Dev& Dr = impl_->dev[r];
    if (!Dr.ev_route_cons[0]) {
      AFF_HIP_CHECK(aff_set_device_force(Dr.id));
      for (uint32_t s = 0; s < Impl::Dev::kRouteSlots; ++s) {
        if (!Dr.ev_route_cons[s] &&
            hipEventCreateWithFlags((hipEvent_t*)&Dr.ev_route_cons[s], hipEventDisableTiming) !=
                hipSuccess) {
          return false;
        }
      }
    }
  }
  AFF_HIP_CHECK(aff_set_device_force(Downer.id));
  for (uint32_t s = 0; s < Impl::Dev::kRouteSlots; ++s)
    if (!Downer.ev_route[s] &&
        hipEventCreateWithFlags((hipEvent_t*)&Downer.ev_route[s], hipEventDisableTiming) != hipSuccess)
      return false;
  (void)n_expert; (void)k;
  return true;
}

// Send router owner rank's selection to every other card and record the event the readers wait on.
//
// Called from BOTH router paths, and that is the whole point of it being a function. The top-k path
// computes the selection on the card; the HASH path uploads one the host already has. Pushing from
// only the first left every hash layer's mirror holding whatever the previous routed layer put
// there — a selection that is in range, plausible, and for the wrong tokens. It cost three
// different `ids-md5` values from three runs of the same binary before the differential check named
// the layer.
void DenseGpu::route_publish(size_t owner) {
  const size_t R = impl_->dev.size();
  if (R < 2 || owner >= R || impl_->route_ready_owner[owner] != 1) return;
  Impl::Dev& D = impl_->dev[owner];
  const uint32_t slot = (uint32_t)(route_seq_ % Impl::Dev::kRouteSlots);
  const bool async_ring = route_async_ring_enabled();
  // Reusing a slot means reusing its ring slot and event across possibly different layer owners, so
  // the record from the previous cycle's owner on that slot has to be done first.
  if (route_seq_ >= Impl::Dev::kRouteSlots && !impl_->draft_graph_capturing) {
    const size_t prev_owner = impl_->route_owner_slot[slot];
    Impl::Dev& Dprev = impl_->dev[prev_owner < R ? prev_owner : 0u];
    if (impl_->route_has_ev_slot[slot] && Dprev.ev_route[slot]) {
      if (async_ring) {
        if (prev_owner < R && prev_owner != owner) {
          AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, (hipEvent_t)Dprev.ev_route[slot], 0));
        }
      } else {
        if (Dprev.id != D.id) AFF_HIP_CHECK(aff_set_device(Dprev.id));
        AFF_BLOCK_AT(aff::BlockSite::RouteRing,
                     AFF_HIP_CHECK(hipEventSynchronize((hipEvent_t)Dprev.ev_route[slot])));
        if (Dprev.id != D.id) AFF_HIP_CHECK(aff_set_device(D.id));
      }
    }
  }
  const size_t live_nk = (size_t)b_live_ * D.r_k;
  const bool pack_live = b_live_ > 0 && D.r_k > 0 &&
                         (D.route_wt_packed ? ((size_t)b_live_ <= b_cap_)
                                            : (2u * (size_t)b_live_ <= b_cap_)) &&
                         (live_nk <= UINT32_MAX);
  size_t copy_bytes = D.r_back;
  size_t peer_woff = D.r_woff;
  if (pack_live) {
    const uint32_t nk = (uint32_t)live_nk;
    if (!D.route_wt_packed) {
      hipLaunchKernelGGL(pack_route_wt_kernel, dim3((nk + 255u) / 256u), dim3(256), 0, D.stream,
                         D.b_rsel, D.b_rwt, nk);
      AFF_HIP_LAUNCH_CHECK();
    }
    peer_woff = live_nk * sizeof(uint32_t);
    copy_bytes = live_nk * (sizeof(uint32_t) + sizeof(float));
  }
  const size_t stride = impl_->route_slot_stride ? impl_->route_slot_stride : D.r_back;
  bool use_p2p_fg =
      aff_fast_memset_p2p_enabled() && impl_->tp.ready &&
      (async_ring || impl_->draft_graph_capturing) &&
      copy_bytes <= Impl::Dev::kRouteFgSlotStride && (copy_bytes % sizeof(uint32_t)) == 0u;
  if (use_p2p_fg) {
    for (size_t r = 0; r < R; ++r) {
      if (r == owner) continue;
      const Impl::Dev& Dr = impl_->dev[r];
      if (!Dr.m_route_fg || !Dr.route_fg_eager_flag || !Dr.route_fg_graph_flag ||
          !D.route_prod_seq || !Dr.route_cons_seq || !p2p_peer_access_ok(D.id, Dr.id)) {
        use_p2p_fg = false;
        break;
      }
    }
  }
  bool use_dec_ring =
      !use_p2p_fg && loan_extra_ranges_enabled() && b_nb_ <= kNarrowTok &&
      copy_bytes <= Impl::Dev::kRouteDecSlotStride;
  if (use_dec_ring) {
    for (size_t r = 0; r < R; ++r) {
      if (r != owner && !impl_->dev[r].m_ring_dec) {
        use_dec_ring = false;
        break;
      }
    }
  }
  for (size_t r = 0; r < R; ++r) {
    if (r == owner) continue;
    Impl::Dev& Dr = impl_->dev[r];
    if (!use_p2p_fg && (use_dec_ring ? !Dr.m_ring_dec : !Dr.m_ring)) continue;
    if (!impl_->draft_graph_capturing && async_ring) {
      if (Dr.route_cons_pending && Dr.route_cons_slot == slot && Dr.ev_route_cons[slot]) {
        AFF_HIP_CHECK(aff_set_device(Dr.id));
        AFF_HIP_CHECK(hipEventRecord((hipEvent_t)Dr.ev_route_cons[slot], Dr.stream));
        Dr.route_cons_recorded[slot] = true;
        Dr.route_cons_pending = false;
        AFF_HIP_CHECK(aff_set_device(D.id));
      }
      if (Dr.route_cons_recorded[slot] && Dr.ev_route_cons[slot]) {
        AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, (hipEvent_t)Dr.ev_route_cons[slot], 0));
        Dr.route_cons_recorded[slot] = false;
      }
    }
    if (use_p2p_fg) {
      const uint32_t n_u32 = (uint32_t)(copy_bytes / sizeof(uint32_t));
      uint32_t* const dst_peer = reinterpret_cast<uint32_t*>(
          (uint8_t*)Dr.m_route_fg + (size_t)slot * Impl::Dev::kRouteFgSlotStride);
      if (impl_->draft_graph_capturing) {
        unsigned long long* const pflag =
            Dr.route_fg_graph_flag + (size_t)owner * Impl::Dev::kRouteSlots + slot;
        unsigned long long* const lseq =
            D.route_prod_seq + (size_t)r * Impl::Dev::kRouteSlots + slot;
        hipLaunchKernelGGL(p2p_push_bytes_flag_kernel, dim3(1), dim3(64), 0, D.stream,
                           reinterpret_cast<const uint32_t*>(D.b_rsel), dst_peer, n_u32,
                           pflag, lseq, 0ull);
        AFF_HIP_LAUNCH_CHECK();
      } else {
        const uint64_t eager_tag = ++impl_->route_fg_eager_seq[owner][r][slot];
        unsigned long long* const pflag =
            Dr.route_fg_eager_flag + (size_t)owner * Impl::Dev::kRouteSlots + slot;
        hipLaunchKernelGGL(p2p_push_bytes_flag_kernel, dim3(1), dim3(64), 0, D.stream,
                           reinterpret_cast<const uint32_t*>(D.b_rsel), dst_peer, n_u32,
                           pflag, nullptr, static_cast<unsigned long long>(eager_tag));
        AFF_HIP_LAUNCH_CHECK();
        impl_->route_p2p_tag_slot[slot][r] = eager_tag;
      }
    } else if (use_dec_ring) {
      AFF_HIP_CHECK(hipMemcpyPeerAsync(
          (uint8_t*)Dr.m_ring_dec + (size_t)slot * Impl::Dev::kRouteDecSlotStride, Dr.id,
          D.b_rsel, D.id, copy_bytes, D.stream));
    } else {
      uint8_t* const dst = (uint8_t*)Dr.m_ring + (size_t)slot * stride;
      if (b_nb_ <= kNarrowTok) Dr.check_mring_loan_write("route_publish(m_ring)", r, dst, copy_bytes);
      AFF_HIP_CHECK(hipMemcpyPeerAsync(dst, Dr.id, D.b_rsel, D.id, copy_bytes, D.stream));
    }
  }
  impl_->route_owner_slot[slot] = owner;
  impl_->route_woff_slot[slot] = peer_woff;
  impl_->route_dec_slot[slot] = use_dec_ring;
  impl_->route_p2p_slot[slot] = use_p2p_fg;
  impl_->route_p2p_graph_slot[slot] = use_p2p_fg && impl_->draft_graph_capturing;
  impl_->last_route_owner = owner;
  if (!use_p2p_fg) {
    AFF_HIP_CHECK(hipEventRecord((hipEvent_t)D.ev_route[slot], D.stream));
    impl_->route_has_ev_slot[slot] = !impl_->draft_graph_capturing;
  } else {
    impl_->route_has_ev_slot[slot] = false;
  }
  ++route_seq_;
}

DenseGpu::RouteDev DenseGpu::route_dev(size_t r) const {
  RouteDev R{};
  if (!impl_ || r >= impl_->dev.size()) return R;
  if (impl_->last_route_replicated) {
    const Impl::Dev& D = impl_->dev[r];
    if (!D.b_rsel_m || !D.b_rwt_m) return R;
    R.sel = D.b_rsel_m;
    R.wt = D.b_rwt_m;
    R.ready = nullptr;
    return R;
  }
  // A refused mirror hands back nulls rather than the owner's pointers, which on another card would be
  // in-bounds, wrong, and silent.
  const size_t n_dev = impl_->dev.size();
  if (!route_seq_) return R;                   // nothing published yet
  const size_t owner = impl_->last_route_owner < n_dev ? impl_->last_route_owner : 0u;
  if (n_dev > 1 && impl_->route_ready_owner[owner] != 1) return R;
  const Impl::Dev& Downer = impl_->dev[owner];
  const Impl::Dev& D = impl_->dev[r];
  // The slot the LAST publish used, which is the selection the caller is about to dispatch on.
  const uint32_t slot = (uint32_t)((route_seq_ - 1) % Impl::Dev::kRouteSlots);
  if (impl_->route_p2p_slot[slot]) {
    if (r == owner) {
      R.sel = D.b_rsel_m;
      R.wt = D.b_rwt_m;
      R.ready = p2p_route_done_token();
      return R;
    }
    const uint8_t* const base =
        (const uint8_t*)D.m_route_fg + (size_t)slot * Impl::Dev::kRouteFgSlotStride;
    R.sel = (const uint32_t*)base;
    R.wt = (const float*)(base + impl_->route_woff_slot[slot]);
    if (D.route_cons_waited_seq != route_seq_) {
      HipDeviceGuard dev_guard(D.id);
      if (route_async_ring_enabled() && !impl_->route_p2p_graph_slot[slot] &&
          D.route_cons_pending && D.route_cons_slot != slot && !impl_->draft_graph_capturing &&
          D.ev_route_cons[D.route_cons_slot]) {
        const uint32_t ps = D.route_cons_slot;
        AFF_HIP_CHECK(hipEventRecord((hipEvent_t)D.ev_route_cons[ps], D.stream));
        D.route_cons_recorded[ps] = true;
        D.route_cons_pending = false;
      }
      if (impl_->route_p2p_graph_slot[slot]) {
        const unsigned long long* const pflag =
            D.route_fg_graph_flag + (size_t)owner * Impl::Dev::kRouteSlots + slot;
        unsigned long long* const cseq =
            D.route_cons_seq + (size_t)owner * Impl::Dev::kRouteSlots + slot;
        hipLaunchKernelGGL(p2p_wait_flags_kernel, dim3(1), dim3(1), 0, D.stream, pflag, 1u, cseq,
                           0ull);
      } else {
        const unsigned long long* const pflag =
            D.route_fg_eager_flag + (size_t)owner * Impl::Dev::kRouteSlots + slot;
        const unsigned long long eager_tag =
            static_cast<unsigned long long>(impl_->route_p2p_tag_slot[slot][r]);
        hipLaunchKernelGGL(p2p_wait_flags_kernel, dim3(1), dim3(1), 0, D.stream, pflag, 1u,
                           nullptr, eager_tag);
      }
      AFF_HIP_LAUNCH_CHECK();
      D.route_cons_waited_seq = route_seq_;
    }
    if (route_async_ring_enabled()) {
      D.route_cons_slot = slot;
      D.route_cons_pending = true;
    }
    R.ready = p2p_route_done_token();
    return R;
  }
  if (r == owner) {
    // Owner rank's producer is the top-k kernel and its consumer is the plan kernel, both on
    // owner's compute stream, so same-stream ordering is the whole guarantee and no ring is needed.
    R.sel = D.b_rsel_m; R.wt = D.b_rwt_m;
  } else {
    const size_t stride = impl_->route_slot_stride ? impl_->route_slot_stride : Downer.r_back;
    uint8_t* const base = (loan_extra_ranges_enabled() && impl_->route_dec_slot[slot] && D.m_ring_dec)
                              ? ((uint8_t*)D.m_ring_dec + (size_t)slot * Impl::Dev::kRouteDecSlotStride)
                              : ((uint8_t*)D.m_ring + (size_t)slot * stride);
    R.sel = (const uint32_t*)base;
    R.wt = (const float*)(base + impl_->route_woff_slot[slot]);
    if (route_async_ring_enabled()) {
      if (D.route_cons_pending && D.route_cons_slot != slot && !impl_->draft_graph_capturing &&
          D.ev_route_cons[D.route_cons_slot]) {
        HipDeviceGuard dev_guard(D.id);
        const uint32_t ps = D.route_cons_slot;
        AFF_HIP_CHECK(hipEventRecord((hipEvent_t)D.ev_route_cons[ps], D.stream));
        D.route_cons_recorded[ps] = true;
        D.route_cons_pending = false;
      }
      D.route_cons_slot = slot;
      D.route_cons_pending = true;
    }
  }
  // The event is owner rank's whatever rank is asking: it marks the instant the selection exists AND
  // has been pushed, which is the one thing every rank waits for.
  R.ready = Downer.ev_route[slot];
  return R;
}

// The gate GEMM plus a gather, for the layers whose selection is already known.
//
// Everything here is batch_router_topk's, minus the top-k and plus an upload of the selection. The
// gate is the SAME [n_expert, n_embd] replica read the same way, so a hash layer's logits and a
// routed layer's logits are computed by one code path rather than two — which matters, because the
// host loop this replaces computed them a third way and the three would have had to be kept in
// agreement by hand.
bool DenseGpu::batch_router_hash(int32_t h, uint32_t n_expert, uint64_t n_embd, uint32_t k,
                                 const uint32_t* sel, const uint32_t* nsel, int norm_topk_prob,
                                 float routed_scaling, float* wt) {
  AFF_TRACE(31);
  if (h < 0 || (size_t)h >= n_router_ || !b_nb_ || !k || !ensure_by(n_expert)) return false;
  // ---- A NULL `wt` MEANS "DO NOT BRING IT BACK" -------------------------------------------------
  //
  // The same contract batch_router_topk's null `sel` carries, for the same reason. The weights are
  // read by exactly one thing — the host's per-token expert arm — and under a device-built dispatch
  // that arm is unreachable, so the D2H below fed nothing and the drain behind it waited for the
  // whole previous layer to hand the host a number it would not look at.
  if (!sel || !nsel) return false;
  const size_t owner = router_rank0_only_enabled() ? impl_->router_owner_for(h) : 0u;
  Impl::Dev& D = impl_->dev[owner];
  if (!D.router[h]) return false;
  impl_->last_route_replicated = false;
  AFF_HIP_CHECK(aff_set_device(D.id));
  if (!router_scratch(owner, n_expert, k)) return false;
  D.r_k = k;
  // The mirror is latched by whichever router path runs first, and on this model that is a HASH
  // layer — layer 0. Latching it only in the top-k path left the first routed layers pushing
  // nothing at all.
  if (owner < kMaxRanks &&
      (!impl_->route_ready_owner[owner] || impl_->route_slot_stride < D.r_back)) {
    impl_->route_ready_owner[owner] = route_mirror(owner, n_expert, k) ? 1 : 2;
    route_ready_ = impl_->route_ready_owner[owner];
  }
  if (b_live_ > b_cap_) return false;

  // Up through a RING of the pinned block, not the single slot the results come back through.
  // `sel` is a caller local and the copy is asynchronous, so the DMA reads the staging after this
  // returns; one slot was safe only while the drain at the end of this function guaranteed it had.
  // `batch_attend` had exactly this shape without a drain to save it, and the result was an
  // attention output that differed from an identical q, non-deterministically.
  const size_t nk = (size_t)b_live_ * k;
  const bool pack_alias = route_wt_alias_enabled() && b_live_ > 0 && (nk <= UINT32_MAX);
  float* const wt_dst = pack_alias ? reinterpret_cast<float*>(D.b_rsel + nk) : D.b_rwt;
  if (!D.rsel.ready()) return false;
  uint32_t rs = 0;
  uint8_t* const pin = D.rsel.claim(&rs);
  AFF_BLOCK_AT(aff::BlockSite::RouterHash, AFF_HIP_CHECK(D.rsel.wait(rs)));
  std::memcpy(pin, sel, nk * sizeof(uint32_t));
  std::memcpy(pin + D.r_noff, nsel, (size_t)b_live_ * sizeof(uint32_t));
  // Preserve D.r_woff / D.r_noff layout in D.b_rsel while transferring only the live slices
  // [0, nk) and [0, b_live_) instead of trailing gaps when b_live_ < b_cap_.
  if (b_live_ == b_cap_) {
    std::memset(pin + D.r_woff, 0, nk * sizeof(float));
    AFF_HIP_CHECK(hipMemcpyAsync(D.b_rsel, pin, D.r_back, hipMemcpyHostToDevice, D.stream));
  } else if (pack_alias) {
    std::memset(pin + nk * sizeof(uint32_t), 0, nk * sizeof(float));
    AFF_HIP_CHECK(hipMemcpyAsync(D.b_rsel, pin, nk * (sizeof(uint32_t) + sizeof(float)),
                                 hipMemcpyHostToDevice, D.stream));
    AFF_HIP_CHECK(hipMemcpyAsync(D.b_rn, pin + D.r_noff, (size_t)b_live_ * sizeof(uint32_t),
                                 hipMemcpyHostToDevice, D.stream));
  } else {
    AFF_HIP_CHECK(hipMemcpyAsync(D.b_rsel, pin, nk * sizeof(uint32_t), hipMemcpyHostToDevice,
                                 D.stream));
    AFF_HIP_CHECK(hipMemsetAsync(wt_dst, 0, nk * sizeof(float), D.stream));
    AFF_HIP_CHECK(hipMemcpyAsync(D.b_rn, pin + D.r_noff, (size_t)b_live_ * sizeof(uint32_t),
                                 hipMemcpyHostToDevice, D.stream));
  }
  AFF_HIP_CHECK(D.rsel.done(rs, D.stream));

  { AFF_TRACE(33);
    batch_gemm_live_hip(AFF_BF16, D.router[h], nullptr, D.b_norm, D.b_y, n_expert,
                        (uint32_t)n_embd, b_nb_, b_live_, D.stream); }
  { AFF_TRACE(34);
    router_hash_wt_hip(D.b_y, D.b_rsel, D.b_rn, wt_dst, b_nb_, b_live_, k, norm_topk_prob,
                       routed_scaling, D.stream); }
  D.b_rwt_m = wt_dst;
  D.route_wt_packed = pack_alias;
  // The mirror, before the readback and for the same reason: a hash layer's dispatch is device-built
  // too, and its selection came from the host rather than from the top-k.
  route_publish(owner);
  if (wt) {
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_rwt, wt_dst, nk * sizeof(float), hipMemcpyDeviceToHost,
                                 D.stream));
    AFF_DRAIN_AT(D, aff::BlockSite::RouterHash);
    std::memcpy(wt, D.h_rwt, nk * sizeof(float));  // NOLINT: h_rwt is a slice of the pinned block
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_router_topk(int32_t h, uint32_t n_expert, uint64_t n_embd, uint32_t k,
                                 const float* bias, const uint8_t* resident, int norm_topk_prob,
                                 float routed_scaling, uint32_t* sel, float* wt, uint32_t* nsel) {
  AFF_TRACE(31);
  if (h < 0 || (size_t)h >= n_router_ || !b_nb_ || !k || !ensure_by(n_expert)) return false;
  // ---- A NULL `sel` MEANS "DO NOT BRING IT BACK" -------------------------------------------------
  //
  // The caller passes null when the dispatch will be built on the device and nothing else in the
  // layer wants the host copy. That deletes the D2H AND the drain behind it, which is the whole
  // point: the drain is a hipStreamSynchronize on the owner compute stream, so it waits for the
  // entire previous layer including the hybrid tier's PCIe reads, 43 times a block.
  //
  // Spelled as a null out-parameter rather than a flag because the two cannot then drift: there is
  // no way to ask for the readback and not get it, or to skip it and still read `sel`.
  const bool back = sel != nullptr;
  if (back && (!wt || !nsel)) return false;
  const bool is_rep = (size_t)h < impl_->router_replicated.size() && impl_->router_replicated[h] != 0u;
  static const float kResBias = [] {
    const char* v = std::getenv("AFF_RESIDENT_BIAS");
    return (v && *v) ? (float)std::strtod(v, nullptr) : 0.0f;
  }();
  if (is_rep && !back) {
    if (b_live_ > b_cap_) return false;
    impl_->last_route_replicated = true;
    const size_t nk = (size_t)b_live_ * k;
    const bool pack_alias = route_wt_alias_enabled() && b_live_ > 0 && (nk <= UINT32_MAX);
    for (size_t d = 0; d < impl_->dev.size(); ++d) {
      Impl::Dev& D = impl_->dev[d];
      if (!D.router[h]) return false;
      AFF_HIP_CHECK(aff_set_device(D.id));
      if (!router_scratch(d, n_expert, k)) return false;
      D.r_k = k;
      const float* dbias = nullptr;
      if (bias) {
        if (n_expert > D.r_bias_stride) return false;
        float* const slot = D.b_rbias + (size_t)h * D.r_bias_stride;
        if (D.rbias_src[(size_t)h] != bias) {
          if (impl_->draft_graph_capturing) return false;
          AFF_HIP_CHECK(hipMemcpyAsync(slot, bias, n_expert * sizeof(float), hipMemcpyHostToDevice,
                                       D.stream));
          D.rbias_src[(size_t)h] = bias;
        }
        dbias = slot;
      }
      if (resident) {
        if (impl_->draft_graph_capturing || n_expert > D.r_bias_stride) return false;
        if (D.rres.fit(n_expert, kRingCountBudget, D.id)) {
          uint32_t rs = 0;
          uint8_t* const pin = D.rres.claim(&rs);
          AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(D.rres.wait(rs)));
          std::memcpy(pin, resident, n_expert);
          AFF_HIP_CHECK(hipMemcpyAsync(D.b_rres, pin, n_expert, hipMemcpyHostToDevice, D.stream));
          AFF_HIP_CHECK(D.rres.done(rs, D.stream));
        } else {
          AFF_HIP_CHECK(hipMemcpyAsync(D.b_rres, resident, n_expert, hipMemcpyHostToDevice,
                                       D.stream));
        }
      }
      float* const wt_dst = pack_alias ? reinterpret_cast<float*>(D.b_rsel + nk) : D.b_rwt;
      bool fused_done = false;
      if (router_preload_mt_enabled() && b_live_ >= 1u && b_live_ <= 16u &&
          ((n_embd & 255u) == 0u)) {
        AFF_TRACE(33);
        fused_done = router_bf16_fused_topk_hip(
            D.router[h], D.b_norm, D.b_y, dbias, resident ? D.b_rres : nullptr,
            D.b_rsel, wt_dst, D.b_rn, D.b_rarrive, n_expert, (uint32_t)n_embd,
            b_nb_, b_live_, k, norm_topk_prob, routed_scaling, D.stream, kResBias);
      }
      if (!fused_done) {
        { AFF_TRACE(33);
          if (!(router_preload_mt_enabled() &&
                b_live_ >= (router_preload_v2_enabled() ? 1u : 2u) && b_live_ <= 16u &&
                ((n_embd & 255u) == 0u) &&
                router_bf16_preload_logits_hip(D.router[h], D.b_norm, D.b_y, n_expert,
                                               (uint32_t)n_embd, b_nb_, b_live_, D.stream))) {
            batch_gemm_live_hip(AFF_BF16, D.router[h], nullptr, D.b_norm, D.b_y, n_expert,
                                (uint32_t)n_embd, b_nb_, b_live_, D.stream);
          } }
        { AFF_TRACE(34);
          router_topk_hip(D.b_y, dbias, resident ? D.b_rres : nullptr, D.b_rsel,
                          wt_dst, D.b_rn, n_expert, b_nb_, b_live_, k, norm_topk_prob, routed_scaling,
                          D.stream, kResBias); }
      }
      D.b_rsel_m = D.b_rsel;
      D.b_rwt_m = wt_dst;
      D.route_wt_packed = pack_alias;
    }
    ++st_.calls;
    return true;
  }
  impl_->last_route_replicated = false;
  // Router owner rank holds the gate and runs top-k over all logits on device here.
  const size_t owner = router_rank0_only_enabled() ? impl_->router_owner_for(h) : 0u;
  Impl::Dev& D = impl_->dev[owner];
  if (!D.router[h]) return false;
  impl_->last_route_replicated = false;
  AFF_HIP_CHECK(aff_set_device(D.id));

  if (!router_scratch(owner, n_expert, k)) return false;
  D.r_k = k;
  if (owner < kMaxRanks &&
      (!impl_->route_ready_owner[owner] || impl_->route_slot_stride < D.r_back)) {
    impl_->route_ready_owner[owner] = route_mirror(owner, n_expert, k) ? 1 : 2;
    route_ready_ = impl_->route_ready_owner[owner];
  }
  if (b_live_ > b_cap_) return false;
  // ---- the bias is per LAYER and never changes; the residency mask is per CALL -------------------
  //
  // Uploading them together, per call, on the argument that 1.25 KB a layer is cheaper than the
  // bookkeeping to keep a device copy in sync with placement, is true of the mask and false of the
  // bias — and the two are not separable while they share a buffer.
  //
  // The bias is `w.router_b`, a slice of the mmap'd container: one value per expert per layer, fixed
  // for the life of the process. 43 layers x 256 floats is 44 KB for the WHOLE MODEL, so it is
  // uploaded once per router handle into its own slice and never touched again.
  //
  // What that removes is not the kilobyte. The source is mmap'd model memory, which is PAGEABLE, so
  // the driver stages the copy through its own bounce buffer and the call is host-synchronous at
  // this size — an invisible stall, on the per-layer path, immediately before the drain below. It
  // does not appear in any profile as a copy; it appears as the drain being slightly longer.
  const float* dbias = nullptr;
  if (bias) {
    if (n_expert > D.r_bias_stride) return false;
    float* const slot = D.b_rbias + (size_t)h * D.r_bias_stride;
    if (D.rbias_src[(size_t)h] != bias) {
      if (impl_->draft_graph_capturing) return false;
      AFF_HIP_CHECK(hipMemcpyAsync(slot, bias, n_expert * sizeof(float), hipMemcpyHostToDevice,
                                   D.stream));
      D.rbias_src[(size_t)h] = bias;             // ordered on D.stream against the top-k below
    }
    dbias = slot;
  }
  if (resident) {
    if (impl_->draft_graph_capturing || n_expert > D.r_bias_stride) return false;
    if (D.rres.fit(n_expert, kRingCountBudget, D.id)) {
      uint32_t rs = 0;
      uint8_t* const pin = D.rres.claim(&rs);
      AFF_BLOCK_AT(aff::BlockSite::Begin, AFF_HIP_CHECK(D.rres.wait(rs)));
      std::memcpy(pin, resident, n_expert);
      AFF_HIP_CHECK(hipMemcpyAsync(D.b_rres, pin, n_expert, hipMemcpyHostToDevice, D.stream));
      AFF_HIP_CHECK(D.rres.done(rs, D.stream));
    } else {
      AFF_HIP_CHECK(hipMemcpyAsync(D.b_rres, resident, n_expert, hipMemcpyHostToDevice, D.stream));
    }
  }

  const size_t nk = (size_t)b_live_ * k;
  const bool pack_alias = route_wt_alias_enabled() && b_live_ > 0 && (nk <= UINT32_MAX);
  float* const wt_dst = pack_alias ? reinterpret_cast<float*>(D.b_rsel + nk) : D.b_rwt;
  bool fused_done = false;
  if (router_preload_mt_enabled() && b_live_ >= 1u && b_live_ <= 16u &&
      ((n_embd & 255u) == 0u)) {
    AFF_TRACE(33);
    fused_done = router_bf16_fused_topk_hip(
        D.router[h], D.b_norm, D.b_y, dbias, resident ? D.b_rres : nullptr,
        D.b_rsel, wt_dst, D.b_rn, D.b_rarrive, n_expert, (uint32_t)n_embd,
        b_nb_, b_live_, k, norm_topk_prob, routed_scaling, D.stream, kResBias);
  }
  if (!fused_done) {
    { AFF_TRACE(33);
      if (!(router_preload_mt_enabled() &&
            b_live_ >= (router_preload_v2_enabled() ? 1u : 2u) && b_live_ <= 16u &&
            ((n_embd & 255u) == 0u) &&
            router_bf16_preload_logits_hip(D.router[h], D.b_norm, D.b_y, n_expert,
                                           (uint32_t)n_embd, b_nb_, b_live_, D.stream))) {
        batch_gemm_live_hip(AFF_BF16, D.router[h], nullptr, D.b_norm, D.b_y, n_expert,
                            (uint32_t)n_embd, b_nb_, b_live_, D.stream);
      } }
    { AFF_TRACE(34);
      router_topk_hip(D.b_y, dbias, resident ? D.b_rres : nullptr, D.b_rsel,
                      wt_dst, D.b_rn, n_expert, b_nb_, b_live_, k, norm_topk_prob, routed_scaling,
                      D.stream, kResBias); }
  }
  D.b_rwt_m = wt_dst;
  D.route_wt_packed = pack_alias;
  // ---- the push, before the readback -------------------------------------------------------------
  //
  // Every other card's dispatch reads the selection off its own memory rather than off a host copy,
  // so rank 0 sends it over the peer link and records one event the readers wait on. Issued BEFORE
  // the D2H because the D2H is the thing that is going away: the push is on the critical path and
  // the readback is not.
  //
  // The whole block, `sel` and `wt` and `n` together, for the reason router_scratch gives — three
  // copies is three dispatches, and at 43 layers a block that is the cost of the thing itself.
  route_publish(owner);
  if (back) {
    // One copy of the whole sel/wt/n block, padding included — see router_scratch.
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_rsel, D.b_rsel, D.r_back, hipMemcpyDeviceToHost, D.stream));
    AFF_DRAIN_AT(D, aff::BlockSite::RouterTopk);
    std::memcpy(sel, D.h_rsel, nk * sizeof(uint32_t));
    const float* const h_wt = D.route_wt_packed ? reinterpret_cast<const float*>(D.h_rsel + nk)
                                                : D.h_rwt;
    std::memcpy(wt, h_wt, nk * sizeof(float));
    std::memcpy(nsel, D.h_rn, (size_t)b_live_ * sizeof(uint32_t));
  }
  // ---- the gate line: what the router thought of the 250 experts it did NOT pick -----------------
  //
  // ON THE --route-trace PATH ONLY, which already forces the host build and already drains here, so
  // this costs a 16 KiB readback on a path whose tok/s is not the shipping rate anyway.
  //
  // Recomputed on the host from the raw logits rather than read out of the kernel, because what
  // matters is the value the top-k ORDERS BY — sqrt(softplus(x)) + bias — and the kernel keeps only
  // the six it chose. `b_y` is [n_expert][b_nb_]; only the first b_live_ columns are real.
  if (route_trace().on() && back) {
    std::vector<float> hy((size_t)n_expert * b_nb_);
    std::vector<float> sc(n_expert);
    std::vector<uint32_t> q(n_expert);
    AFF_HIP_CHECK(hipMemcpyAsync(hy.data(), D.b_y, hy.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, D.stream));
    AFF_HIP_CHECK(hipStreamSynchronize(D.stream));
    float lo = 3.0e38f, hi = -3.0e38f;
    for (uint32_t e = 0; e < n_expert; ++e) {
      double acc = 0.0;
      for (uint32_t b = 0; b < b_live_; ++b) {
        const float x = hy[(size_t)e * b_nb_ + b];
        const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
        acc += (double)std::sqrt(sp);
      }
      sc[e] = (float)acc + (bias ? bias[e] * (float)b_live_ : 0.0f);
      if (sc[e] < lo) lo = sc[e];
      if (sc[e] > hi) hi = sc[e];
    }
    // Quantised against the LINE'S OWN range, not a global one: the absolute scale of a gate value
    // means nothing across layers, the ordering and the spacing within a dispatch are the signal.
    const float span = hi > lo ? hi - lo : 1.0f;
    for (uint32_t e = 0; e < n_expert; ++e)
      q[e] = (uint32_t)(1000.0f * (sc[e] - lo) / span + 0.5f);
    route_trace().gate((uint32_t)h, q.data(), n_expert);
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_shexp(int32_t hg, int32_t hu, int32_t hd, uint64_t hidden, uint64_t inter,
                           float limit) {
  if (!b_nb_ || hg < 0 || hu < 0 || hd < 0) return false;
  (void)inter;
  AFF_TRACE(29);
  const Entry& G = ent_[hg]; const Entry& U = ent_[hu]; const Entry& W = ent_[hd];
  if (G.split != Split::Row || U.split != Split::Row || W.split != Split::Col) return false;
  const bool g_is_blk = impl_->dev[0].b_g && (impl_->dev[0].b_g == impl_->dev[0].b_block);
  const uint32_t shexp_off = g_is_blk ? std::max<uint32_t>(512u, r_max_expert_) : 0u;
  uint64_t max_li = 0;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    if (G.sh[d].nrows != U.sh[d].nrows || G.sh[d].nrows != W.sh[d].ncols) return false;
    if (G.sh[d].row0 != W.sh[d].col0) return false;
    if (G.sh[d].nrows > b_g_cap_) return false;
    max_li = std::max<uint64_t>(max_li, G.sh[d].nrows);
  }
  if (g_is_blk && !ensure_by((uint32_t)(shexp_off + 2ull * max_li))) return false;
  const uint32_t ov_mode = overlap_shexp_mode();
  const bool overlap_shexp = (ov_mode == 1u) || (ov_mode == 2u && b_nb_ <= kNarrowTok);
  const bool preserve_q8 = shexp_preserve_q8_enabled();
  const bool want_overlap =
      overlap_shexp && (!impl_->draft_graph_capturing || dspark_hip_graph_v2_enabled());

  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    const uint32_t li = (uint32_t)G.sh[d].nrows;
    float* const shexp_g = g_is_blk ? (D.b_y + (size_t)shexp_off * b_nb_) : D.b_g;
    const uint64_t shexp_cap = g_is_blk ? (b_y_cap_ - shexp_off) : b_g_cap_;
    if (b_nb_ <= kNarrowTok) {
      if (g_is_blk) {
        D.check_by_loan_write("batch_shexp(shexp_g)", d, shexp_g,
                              (size_t)2u * li * b_nb_ * sizeof(float));
      }
      if (D.b_u == reinterpret_cast<float*>(D.b_qtm)) {
        D.check_qtm_loan_write("batch_shexp(b_u)", d, D.b_u,
                               (size_t)li * b_nb_ * sizeof(float));
      }
    }
    AFF_HIP_CHECK(aff_set_device(D.id));
    batch_shexp_join(d);

    auto pick_sw_scratch = [&](bool for_overlap, uint8_t** out_q8, float** out_qs) -> bool {
      *out_q8 = nullptr;
      *out_qs = nullptr;
      if (b_nb_ <= kNarrowTok && q_slot_sw(d, li)) {
        *out_q8 = D.q8_sw;
        *out_qs = D.qs_sw;
        return true;
      }
      if ((li % 128u) == 0u && D.b_q && D.b_q_floats) {
        const size_t q8_bytes = (size_t)b_nb_ * li;
        const size_t qs_off = (q8_bytes + 15u) & ~size_t(15);
        const size_t need_bytes = qs_off + (size_t)b_nb_ * (li / 128u) * sizeof(float);
        const size_t full_bytes = D.b_q_floats * sizeof(float);
        const size_t max_sw_bytes =
            (for_overlap && moe_cross_alias_enabled())
                ? std::min<size_t>(full_bytes, 4u << 20)
                : full_bytes;
        if (max_sw_bytes >= need_bytes &&
            (b_nb_ > kNarrowTok || !D.overlaps_bq_loan(D.b_q, need_bytes))) {
          *out_q8 = reinterpret_cast<uint8_t*>(D.b_q);
          *out_qs = reinterpret_cast<float*>(*out_q8 + qs_off);
          return true;
        }
      }
      return false;
    };

    // Overlap W8A8 shexp on D.sstream with router_topk + moe_plan + h_gu/h_down on D.stream.
    // D.q8/D.qs must already be published on D.stream and NEVER mutated on D.sstream; SwiGLU quant
    // must land in D.q8_sw (decode/verify) or D.b_q (prefill, dead during FFN) rather than D.q8.
    uint8_t* sw_q8 = nullptr;
    float* sw_qs = nullptr;
    const uint8_t* in_q8 = nullptr;
    const float* in_qs = nullptr;
    bool can_async = false;
    if (want_overlap && (D.sstream || ensure_shexp_stream(d)) && q8_ok(hg, hidden) &&
        q8_ok(hu, hidden) && q8_ok(hd, li) && quant_act(d, D.b_norm, (uint32_t)hidden) &&
        norm_q8_lookup(D.id, D.b_norm, (uint32_t)hidden, b_nb_, &in_q8, &in_qs)) {
      can_async = pick_sw_scratch(true, &sw_q8, &sw_qs);
    }

    if (can_async) {
      const bool fused_gu = G.sh[d].ps == U.sh[d].ps && (uint64_t)2 * li <= shexp_cap;
      if (!fused_gu && li > b_u_cap_) return false;
      AFF_HIP_CHECK(hipEventRecord(D.ev_sx, D.stream));
      AFF_HIP_CHECK(hipStreamWaitEvent(D.sstream, D.ev_sx, 0));
      const uint32_t xld = (uint32_t)hidden;
      const uint32_t sxld = xld / 128u;
      const bool fused_gu_swiglu =
          fused_gu && shexp_fuse_gu_swiglu_enabled() && b_nb_ <= wmma::kN &&
          batch_gemm_fp8_gu_swiglu_quant_hip(G.sh[d].data, G.sh[d].scales, U.sh[d].data,
                                             U.sh[d].scales, in_q8, in_qs, sw_q8, sw_qs, li,
                                             (uint32_t)hidden, b_nb_, limit, xld, sxld, D.sstream,
                                             G.sh[d].ps);
      if (!fused_gu_swiglu) {
        float* yu = D.b_u;
        if (fused_gu) {
          const BatchGemmJob bj[2] = {{G.sh[d].data, G.sh[d].scales, shexp_g, (uint32_t)li},
                                      {U.sh[d].data, U.sh[d].scales, nullptr, (uint32_t)li}};
          if (batch_gemm_fp8_multi_hip(bj, 2, in_q8, in_qs, (uint32_t)hidden, b_nb_, xld, sxld,
                                       D.sstream, G.sh[d].ps)) {
            yu = shexp_g + (size_t)li * b_nb_;
          } else {
            if (li > b_u_cap_) return false;
            batch_gemm_fp8_hip((const uint8_t*)G.sh[d].data, G.sh[d].scales, in_q8, in_qs, shexp_g,
                               li, (uint32_t)hidden, b_nb_, 0u, 0u, D.sstream, G.sh[d].ps, xld,
                               sxld);
            batch_gemm_fp8_hip((const uint8_t*)U.sh[d].data, U.sh[d].scales, in_q8, in_qs, D.b_u,
                               li, (uint32_t)hidden, b_nb_, 0u, 0u, D.sstream, U.sh[d].ps, xld,
                               sxld);
          }
        } else {
          batch_gemm_fp8_hip((const uint8_t*)G.sh[d].data, G.sh[d].scales, in_q8, in_qs, shexp_g,
                             li, (uint32_t)hidden, b_nb_, 0u, 0u, D.sstream, G.sh[d].ps, xld,
                             sxld);
          batch_gemm_fp8_hip((const uint8_t*)U.sh[d].data, U.sh[d].scales, in_q8, in_qs, D.b_u, li,
                             (uint32_t)hidden, b_nb_, 0u, 0u, D.sstream, U.sh[d].ps, xld, sxld);
        }
        batch_swiglu_quant_fp8_hip(shexp_g, yu, sw_q8, sw_qs, li, b_nb_, limit, D.sstream);
      }
      batch_gemm_fp8_hip((const uint8_t*)W.sh[d].data, W.sh[d].scales, sw_q8, sw_qs, D.b_block,
                         (uint32_t)hidden, li, b_nb_, 0u, 0u, D.sstream, W.sh[d].ps, li, li / 128u,
                         /*accum=*/true);
      AFF_HIP_CHECK(hipEventRecord(D.ev_sd, D.sstream));
      D.b_shexp_ev = true;
      continue;
    }

    const bool q8 = q8_ok(hg, hidden) && q8_ok(hu, hidden) && quant_act(d, D.b_norm, (uint32_t)hidden);
    // Straight into the block, which hc_post left zeroed and the routed experts also add to.
    uint8_t* sync_sw_q8 = nullptr;
    float* sync_sw_qs = nullptr;
    const bool sync_sw_avail =
        q8 && q8_ok(hd, li) && preserve_q8 && pick_sw_scratch(false, &sync_sw_q8, &sync_sw_qs);
    if (sync_sw_avail && shexp_fuse_gu_swiglu_enabled() && G.sh[d].ps == U.sh[d].ps &&
        b_nb_ <= wmma::kN &&
        batch_gemm_fp8_gu_swiglu_quant_hip(G.sh[d].data, G.sh[d].scales, U.sh[d].data,
                                           U.sh[d].scales, D.q8, D.qs, sync_sw_q8, sync_sw_qs, li,
                                           (uint32_t)hidden, b_nb_, limit, D.q_dim, D.q_dim / 128u,
                                           D.stream, G.sh[d].ps)) {
      batch_gemm_fp8_hip((const uint8_t*)W.sh[d].data, W.sh[d].scales, sync_sw_q8, sync_sw_qs,
                         D.b_block, (uint32_t)hidden, li, b_nb_, 0u, 0u, D.stream, W.sh[d].ps, li,
                         li / 128u, /*accum=*/true);
      continue;
    }
    // gate and up read the SAME activation and differ only in the weight, so fusing them lifts the
    // pair onto the streaming ceiling. Fused, `up` lands immediately after `gate` in shexp_g and `yu` is
    // where the SwiGLU reads it.
    float* yu = D.b_u;
    if (q8) {
      const BatchGemmJob bj[2] = {{G.sh[d].data, G.sh[d].scales, shexp_g, (uint32_t)li},
                                  {U.sh[d].data, U.sh[d].scales, nullptr, (uint32_t)li}};
      if (G.sh[d].ps == U.sh[d].ps &&                             // see attn_qkv: one flag a group
          (uint64_t)2 * li <= shexp_cap &&
          batch_gemm_fp8_multi_hip(bj, 2, D.q8, D.qs, (uint32_t)hidden, b_nb_, D.q_dim,
                                   D.q_dim / 128u, D.stream, G.sh[d].ps)) {
        yu = shexp_g + (size_t)li * b_nb_;
      } else {
        if (li > b_u_cap_) return false;
        batch_gemm_ent_q8(d, hg, shexp_g, li, hidden);
        batch_gemm_ent_q8(d, hu, D.b_u, li, hidden);
      }
    } else {
      if (li > b_u_cap_) return false;
      batch_gemm_ent(d, hg, D.b_norm, shexp_g, li, hidden);
      batch_gemm_ent(d, hu, D.b_norm, D.b_u, li, hidden);
    }
    if (sync_sw_avail) {
      batch_swiglu_quant_fp8_hip(shexp_g, yu, sync_sw_q8, sync_sw_qs, li, b_nb_, limit, D.stream);
      batch_gemm_fp8_hip((const uint8_t*)W.sh[d].data, W.sh[d].scales, sync_sw_q8, sync_sw_qs,
                         D.b_block, (uint32_t)hidden, li, b_nb_, 0u, 0u, D.stream, W.sh[d].ps, li,
                         li / 128u, /*accum=*/true);
    } else if (q8_ok(hd, li) && quant_act_swiglu(d, shexp_g, yu, li, limit)) {
      batch_gemm_ent_q8(d, hd, D.b_block, hidden, li, 0, 0, /*accum=*/true);
    } else if (g_is_blk) {
      if (!D.b_q || ((size_t)li + hidden) * b_nb_ > D.b_q_floats) return false;
      float* const sw_out = D.b_q;
      float* const tmp = D.b_q + (size_t)li * b_nb_;
      batch_swiglu_hip(shexp_g, yu, sw_out, li, b_nb_, limit, D.stream);
      batch_gemm_ent(d, hd, sw_out, tmp, hidden, li);
      batch_hc_add_hip(D.b_block, tmp, hidden * b_nb_, D.stream);
    } else {
      if (!ensure_by(li)) return false;
      float* const tmp = (hidden <= b_qr_cap_) ? D.b_qr :
                         ((hidden <= b_g_cap_) ? D.b_g : D.b_q);
      if (!tmp) return false;
      if (tmp == D.b_qr) D.clear_q8_tail();
      if (tmp == D.b_q && (size_t)hidden * b_nb_ > D.b_q_floats) return false;
      batch_swiglu_hip(shexp_g, yu, D.b_y, li, b_nb_, limit, D.stream);
      batch_gemm_ent(d, hd, D.b_y, tmp, hidden, li);
      batch_hc_add_hip(D.b_block, tmp, hidden * b_nb_, D.stream);
    }
  }
  ++st_.calls;
  return true;
}

// The host tier's contribution, added to rank 0 only. See block_add_host: it is already whole
// rather than a partial, so adding it on both cards would have block_reduce double it.
bool DenseGpu::batch_block_add(const float* src, uint32_t n_embd) {
  if (!b_nb_) return false;
  Impl::Dev& D = impl_->dev[0];
  float* const tmp = (D.b_g == D.b_block) ? D.b_q :
                     ((n_embd <= b_qr_cap_) ? D.b_qr :
                      ((n_embd <= b_g_cap_) ? D.b_g : D.b_q));
  if (!tmp) return false;
  if (tmp == D.b_qr) D.clear_q8_tail();
  if (tmp == D.b_q && (size_t)n_embd * b_nb_ > D.b_q_floats) return false;
  batch_shexp_join(0);
  if (b_nb_ <= kNarrowTok) {
    D.check_by_loan_write("batch_block_add(b_emb)", 0, D.b_emb,
                          (size_t)b_nb_ * n_embd * sizeof(float));
  }
  AFF_HIP_CHECK(aff_set_device(D.id));
  AFF_HIP_CHECK(hipMemsetAsync(D.b_emb, 0, (size_t)b_nb_ * n_embd * sizeof(float), D.stream));
  AFF_HIP_CHECK(hipMemcpyAsync(D.b_emb, src, (size_t)b_live_ * n_embd * sizeof(float),
                               hipMemcpyHostToDevice, D.stream));
  batch_transpose_hip(D.b_emb, tmp, n_embd, b_nb_, 0, D.stream);
  batch_hc_add_hip(D.b_block, tmp, (uint64_t)n_embd * b_nb_, D.stream);
  AFF_DRAIN_AT(D, aff::BlockSite::BlockAdd);                                       // `src` is a caller local
  return true;
}

bool DenseGpu::batch_block_reduce(uint32_t n_embd) {
  if (!b_nb_) return false;
  AFF_TRACE(30);
  if (b_ar_pending_) {
    float* prev[kMaxRanks];
    for (size_t d = 0; d < impl_->dev.size(); ++d) {
      batch_shexp_join(d);
      prev[d] = impl_->dev[d].b_block;
    }
    reduce(prev, prev, (uint64_t)b_ar_pending_ * b_nb_);
    b_ar_pending_ = 0;
  }
  const bool fuse_batch_ar_hc = AFF_CACHED_ENV_BOOL(fuse_batch_ar_hc, []() {
    const char* v = std::getenv("AFF_FUSE_BATCH_AR_HC");
    return !(v && *v && std::strcmp(v, "0") == 0);
  }());
  const bool tp_ar_prefill_fp8_mode = AFF_CACHED_ENV_BOOL(tp_ar_prefill_fp8_mode, []() {
    const char* m = std::getenv("AFF_TP_AR_MODE");
    if (m && *m) return std::strcmp(m, "fp8") == 0;
    const char* c = std::getenv("AFF_TP_AR_CODED");
    return !(c && *c && std::strcmp(c, "0") != 0);
  }());
  auto prefill_fuse_ar_ready = [&]() -> bool {
    if (!prefill_fuse_ar_hc_enabled() || !tp_scratch_fp8_enabled()) return false;
    if (!impl_->tp.ready || impl_->dev.size() != 2) return false;
    if (b_nb_ <= kNarrowTok || (b_nb_ & 3u) != 0u || b_live_ == 0 || b_live_ > b_nb_) return false;
    if (xrank_trace_enabled()) return false;
    if (!tp_ar_prefill_fp8_mode) return false;
    const uint32_t align_mask =
        (b_nb_ >= (uint32_t)kTpFp8Group) ? ((uint32_t)kTpFp8Group - 1u) : 3u;
    const uint32_t live_nb =
        (prefill_ar_live_clamp_enabled() && b_live_ > 0u && b_live_ < b_nb_)
            ? std::min(b_nb_, (b_live_ + align_mask) & ~align_mask)
            : b_nb_;
    const size_t n_total = (size_t)n_embd * live_nb;
    const size_t need = ((n_total + 15u) & ~size_t(15u)) +
                        ((n_total + kTpFp8Group - 1u) / kTpFp8Group) * sizeof(float);
    return n_total <= (size_t)INT32_MAX && n_total * sizeof(float) >= kTpFp8MinBytes &&
           need <= impl_->tp.scratch_peer_bytes;
  };
  if ((fuse_batch_ar_hc && impl_->tp.ready && impl_->dev.size() == 2 &&
       b_nb_ <= kNarrowTok && b_live_ > 0 && b_live_ <= b_nb_ && !xrank_trace_enabled() &&
       ((size_t)n_embd * b_live_ * sizeof(float) <= impl_->tp.scratch_peer_bytes)) ||
      prefill_fuse_ar_ready()) {
    b_ar_pending_ = n_embd;
    return true;
  }
  float* p[kMaxRanks];
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    batch_shexp_join(d);
    p[d] = impl_->dev[d].b_block;
  }
  reduce(p, p, (uint64_t)n_embd * b_nb_);
  // Post-reduce, so it is the one value every card holds and therefore the one thing comparable
  // between two RANK COUNTS. The partials before it are each a different share and always differ.
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    AFF_HIP_CHECK(aff_set_device(impl_->dev[d].id));   // reduce() left the last rank's device current
    if (!impl_->draft_graph_capturing) {
      xrank_trace((uint32_t)d, "blk", impl_->dev[d].b_block,
                  (size_t)n_embd * b_nb_ * sizeof(float), impl_->dev[d].stream);
    }
  }
  // Did a rank ever give up waiting for its peer? A plain load of pinned memory — no copy and no
  // synchronise — but it is an uncached PCIe read, so not every call. Whatever has landed by the
  // 512th is what gets seen; the point is that the process stops rather than emitting a whole run
  // of wrong text, not that it stops on the exact collective.
  if (!impl_->draft_graph_capturing && (++tp_calls_ & 511u) == 0u) tp_check(impl_->tp);
  return true;
}

bool DenseGpu::batch_hc_read(uint32_t b, float* dst, uint32_t n_embd, uint32_t n_hc) {
  if (!b_nb_) return false;
  if (!ensure_single_arena(*impl_, 0)) return false;
  Impl::Dev& D = impl_->dev[0];                       // replicated
  AFF_HIP_CHECK(aff_set_device(D.id));
  const uint32_t n = n_embd * n_hc;
  batch_column_bf16_hip(D.b_hc, D.d_g, n, b_nb_, b, D.stream);
  AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_g, (size_t)n * sizeof(float), hipMemcpyDeviceToHost,
                               D.stream));
  AFF_DRAIN_AT(D, aff::BlockSite::HcRead);
  std::memcpy(dst, D.h_y, (size_t)n * sizeof(float));
  return true;
}

bool DenseGpu::batch_hc_read_pre(uint32_t b, float* dst, uint32_t n_hc) {
  if (!b_nb_ || !dst || !n_hc || b >= b_nb_) return false;
  if (!ensure_single_arena(*impl_, 0)) return false;
  Impl::Dev& D = impl_->dev[0];
  const float* const pre_last = shift_pre_ ? D.b_pre_prev : D.b_pre;
  if (!pre_last) return false;
  AFF_HIP_CHECK(aff_set_device(D.id));
  batch_column_f32_hip(pre_last, D.d_g, n_hc, b_nb_, b, D.stream);
  AFF_HIP_CHECK(hipMemcpyAsync(D.h_y, D.d_g, (size_t)n_hc * sizeof(float), hipMemcpyDeviceToHost,
                               D.stream));
  AFF_DRAIN_AT(D, aff::BlockSite::HcRead);
  std::memcpy(dst, D.h_y, (size_t)n_hc * sizeof(float));
  return true;
}

// ---- the DSpark tap, and why it has no host side at all ------------------------------------------
//
// `h.mean(dim=2)` — the activation DSpark conditions its draft on — for one tap layer of one chunk.
//
// Routing it through the host means: mean into a dim-major scratch, transpose, D2H, DRAIN because
// the host wants the bytes, memcpy into a host plane, and later an H2D of that plane back onto both
// cards so draft_proj can read it. That drain was the single most expensive site in the decode
// blocking table, and every byte of the round trip was a value the card had just computed and would
// want again a few calls later.
//
// So the plane lives in VRAM on both cards and neither direction happens. `tap_rows` is at most
// `sliding` (128 here) and the plane is [rows][taps * n_embd], so it is 6 MiB a card — well under
// what one resident expert is worth in decode time.
//
// Both cards, not rank 0 and a push: the hc lanes are replicated, so each card recomputes the
// identical mean from identical inputs. That is one small kernel against a peer copy plus the event
// pair that would have to order it.
bool DenseGpu::batch_hc_tap(uint32_t slot, uint32_t n_taps, uint32_t b_lo, uint32_t n_keep,
                            uint32_t row0, uint32_t rows_cap, uint32_t n_embd, uint32_t n_hc) {
  if (!b_nb_ || n_embd > b_mid_ || !n_taps || slot >= n_taps) return false;
  if (b_lo + n_keep > b_live_) return false;
  const size_t stride = (size_t)n_taps * n_embd;
  const size_t want = (size_t)rows_cap * stride * sizeof(float);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    // Grown, never shrunk: `rows_cap` is `sliding` for the prompt's tail and B+1 for every block
    // after it, so one allocation on the first chunk serves the whole run.
    if (!D.ensure_tap_slot(slot_, n_slots_, want)) return false;
    batch_hc_tap_hip(D.b_hc, D.b_tap_s[slot_], n_embd, n_hc, b_nb_, b_lo, n_keep, row0, rows_cap,
                     (uint32_t)stride, slot * n_embd, D.stream);
  }
  return true;
}

bool DenseGpu::batch_hc_post_tap(bool has_control, uint32_t slot, uint32_t n_taps, uint32_t b_lo,
                                 uint32_t n_keep, uint32_t row0, uint32_t rows_cap,
                                 uint32_t n_embd, uint32_t n_hc) {
  if (!b_nb_ || n_embd > b_mid_ || !n_taps || slot >= n_taps || b_lo + n_keep > b_live_) {
    pending_pf0_ = -1;
    pending_pf1_ = -1;
    return false;
  }
  if (!has_control) {
    return batch_hc_post(false, n_embd, n_hc) &&
           batch_hc_tap(slot, n_taps, b_lo, n_keep, row0, rows_cap, n_embd, n_hc);
  }
  const int32_t pf0 = pending_pf0_;
  const int32_t pf1 = pending_pf1_;
  pending_pf0_ = -1;
  pending_pf1_ = -1;
  AFF_TRACE(27);
  const size_t stride = (size_t)n_taps * n_embd;
  const size_t want = (size_t)rows_cap * stride * sizeof(float);
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    batch_shexp_join(d);
    if (!impl_->draft_graph_capturing && D.route_cons_pending &&
        D.ev_route_cons[D.route_cons_slot]) {
      const uint32_t rslot = D.route_cons_slot;
      AFF_HIP_CHECK(hipEventRecord((hipEvent_t)D.ev_route_cons[rslot], D.stream));
      D.route_cons_recorded[rslot] = true;
      D.route_cons_pending = false;
    }
    if (!D.ensure_tap_slot(slot_, n_slots_, want)) return false;
  }
  const bool ar_fits = b_ar_pending_ == n_embd && impl_->tp.ready && impl_->dev.size() == 2 &&
                       b_nb_ <= kNarrowTok && b_live_ > 0 && b_live_ <= b_nb_ &&
                       !xrank_trace_enabled() &&
                       ((size_t)n_embd * b_live_ * sizeof(float) <= impl_->tp.scratch_peer_bytes) &&
                       (n_hc == 1 || n_hc == 2 || n_hc == 4 || n_hc == 8);
  const bool ar = b_ar_pending_ != 0 && ar_fits;
  if (!ar_fits && try_tp_ar_fp8_hc_expand(/*has_control=*/true, n_embd, n_hc)) {
    for (size_t d = 0; d < 2; ++d) {
      Impl::Dev& D = impl_->dev[d];
      AFF_HIP_CHECK(aff_set_device(D.id));
      batch_hc_tap_hip(D.b_hc, D.b_tap_s[slot_], n_embd, n_hc, b_nb_, b_lo, n_keep, row0,
                       rows_cap, (uint32_t)stride, slot * n_embd, D.stream);
    }
    return true;
  }
  if (b_ar_pending_ && !ar_fits) {
    float* p[kMaxRanks];
    for (size_t d = 0; d < impl_->dev.size(); ++d) p[d] = impl_->dev[d].b_block;
    reduce(p, p, (uint64_t)b_ar_pending_ * b_nb_);
    for (size_t d = 0; d < impl_->dev.size(); ++d) {
      AFF_HIP_CHECK(aff_set_device(impl_->dev[d].id));
      if (!impl_->draft_graph_capturing) {
        xrank_trace((uint32_t)d, "blk", impl_->dev[d].b_block,
                    (size_t)b_ar_pending_ * b_nb_ * sizeof(float), impl_->dev[d].stream);
      }
    }
    if (!impl_->draft_graph_capturing && (++tp_calls_ & 511u) == 0u) tp_check(impl_->tp);
  }
  b_ar_pending_ = 0;
  if (ar) {
    const bool next_is_engram = (pf0 >= 0 && (size_t)pf0 < ent_.size() && ent_[pf0].is_engram);
    const bool fuse_pre = fuse_ar_rmsnorm_enabled() && shift_pre_ && (b_nb_ == kNarrowTok) &&
                          impl_->dev[0].b_pre_prev && impl_->dev[1].b_pre_prev &&
                          impl_->dev[0].b_cur && impl_->dev[1].b_cur &&
                          impl_->dev[0].b_hcp && impl_->dev[1].b_hcp && !next_is_engram;
    uint16_t* out_p[kTpMaxRanks] = {};
    float* blk_p[kTpMaxRanks] = {};
    const uint16_t* hc_p[kTpMaxRanks] = {};
    const float* post_p[kTpMaxRanks] = {};
    const float* comb_p[kTpMaxRanks] = {};
    float* tap_p[kTpMaxRanks] = {};
    const float* pre_p[kTpMaxRanks] = {};
    float* cur_p[kTpMaxRanks] = {};
    float* part_p[kTpMaxRanks] = {};
    for (size_t d = 0; d < 2; ++d) {
      Impl::Dev& D = impl_->dev[d];
      keepalive_notify_active(D.id);
      out_p[d] = D.b_hc_next ? D.b_hc_next : D.b_hc;
      blk_p[d] = D.b_block;
      hc_p[d] = D.b_hc;
      post_p[d] = D.b_post;
      comb_p[d] = D.b_comb;
      tap_p[d] = D.b_tap_s[slot_];
      pre_p[d] = fuse_pre ? D.b_pre_prev : nullptr;
      cur_p[d] = fuse_pre ? D.b_cur : nullptr;
      part_p[d] = fuse_pre ? D.b_hcp : nullptr;
      D.b_ar_precollapsed = false;
      D.b_ar_npart = 0;
    }
    const void* pf_p0[kTpMaxRanks] = {};
    const void* pf_p1[kTpMaxRanks] = {};
    size_t pf_b0 = 0u, pf_b1 = 0u;
    uint32_t pf_blocks = 0u;
    if (prefetch_beside_enabled() && b_nb_ <= kNarrowTok && !impl_->capture_active) {
      resolve_pf_entry(ent_, pf0, pf_p0, pf_b0);
      resolve_pf_entry(ent_, pf1, pf_p1, pf_b1);
      if (pf_b0 > 0u || pf_b1 > 0u) pf_blocks = prefetch_blocks_cfg();
    }
    uint32_t npart = 0u;
    const bool tp_hc_ok = tp_ar_batch_hc_expand(
        impl_->tp, out_p, blk_p, hc_p, post_p, comb_p, n_embd, n_hc, b_nb_, b_live_,
        /*has_control=*/true, /*zb=*/1, tap_p, b_lo, n_keep, row0, rows_cap, (uint32_t)stride,
        slot * n_embd, pre_p, cur_p, part_p, &npart, pf_p0, pf_b0, pf_p1, pf_b1, pf_blocks);
    aff_invalidate_tls_device();
    if (!tp_hc_ok)
      return false;
    for (size_t d = 0; d < 2; ++d) {
      Impl::Dev& D = impl_->dev[d];
      if (D.b_hc_next) std::swap(D.b_hc, D.b_hc_next);
      D.b_ar_precollapsed = (fuse_pre && npart > 0u);
      D.b_ar_npart = D.b_ar_precollapsed ? npart : 0u;
    }
    if (!impl_->draft_graph_capturing && (++tp_calls_ & 511u) == 0u) tp_check(impl_->tp);
    return true;
  }
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
    AFF_HIP_CHECK(aff_set_device(D.id));
    uint16_t* const out_hc = D.b_hc_next ? D.b_hc_next : D.b_hc;
    batch_hc_expand_hip(out_hc, D.b_block, D.b_hc, D.b_post, D.b_comb, n_embd, n_hc, b_nb_,
                        /*zb=*/1, D.stream, D.b_tap_s[slot_], b_lo, n_keep, row0, rows_cap,
                        (uint32_t)stride, slot * n_embd);
    if (D.b_hc_next) std::swap(D.b_hc, D.b_hc_next);
  }
  return true;
}

// The vocabulary head for EVERY token of the block, and only the winner comes back.
//
// Prefill runs the head once, for the last token, through DenseOps::mv. A speculative block needs
// every position — position j's argmax is what the draft's token j+1 is checked against — and the
// head is the largest weight on the card. One matvec per position reads it once per position; one
// GEMM over those columns reads it once, which is the same reason the batched prefill exists at all.
//
// `x` is the collapsed, normed hidden state, token-major, because that is the shape the host
// hc_head leaves it in. It is transposed on the card rather than by the caller.
// ---- the head, sampled --------------------------------------------------------------------------
//
// Same GEMM as batch_head; what differs is the reduction. An argmax can be taken per card and
// combined from two (value, id) pairs, because the largest of two maxima is the maximum. A DRAW
// cannot: temperature, a nucleus and a renormalisation are all properties of the whole distribution,
// and half of one is not a distribution.
//
// So the peer's band is gathered first. `b_head` is already allocated at full vocabulary on every
// card — only the card's own band is written by the GEMM — so the gather is a peer copy into the
// hole rather than a new allocation. It is ~1.5 MiB for a verify block, tens of microseconds, and it
// buys a sampler that needs no cross-card step at all afterwards.
bool DenseGpu::batch_head_local_argmax(int32_t h, uint64_t vocab, uint64_t n_embd, uint32_t n,
                                       const float* x, const uint32_t* pen_all, uint32_t n_pen,
                                       float repeat_penalty, const uint32_t* dry_all,
                                       uint32_t n_dry, float dry_delta, bool require_full_vocab,
                                       bool head_sample_site, uint32_t* ids) {
  if (!b_nb_ || !n || !ids || h < 0 || (size_t)h >= ent_.size()) return false;
  if (n > b_live_ || b_nb_ > kNarrowTok || vocab > b_vocab_) return false;
  aff_invalidate_tls_device();
  const Entry& e = ent_[h];
  if (e.split == Split::Col || e.cols != n_embd) return false;
  const size_t R = impl_->dev.size();
  const bool tm_fast_bf16 = head_tm_fast_enabled() && n <= 6u;
  const bool tm_fast_fp8 = head_tm_fast_enabled() && n <= kNarrowTok;
  const uint32_t bf16_mx_max = tm_fast_bf16 ? 6u : kMvMultiXFast;
  const bool bf16_mx = e.quant == AFF_BF16 && n <= bf16_mx_max;
  uint64_t r0_band[kMaxRanks] = {};
  uint64_t band[kMaxRanks] = {};
  uint64_t covered = 0;
  for (size_t d = 0; d < R; ++d) {
    row_band(e.sh[d], vocab, &r0_band[d], &band[d]);
    covered += band[d];
  }
  if (require_full_vocab && covered != vocab) return false;
  uint32_t staged = 0;
  uint32_t peer_slot[kMaxRanks] = {};
  for (size_t d = 1; d < R; ++d) {
    if (band[d]) peer_slot[d] = staged++;
  }
  const size_t plane = 2u * (size_t)b_nb_;
  const size_t fg_bytes =
      std::max<size_t>(4096u, (kMaxRanks - 1u) * 2u * kNarrowTok * sizeof(float));
  bool use_p2p_head =
      (R > 1u) && (staged > 0u) && (b_nb_ <= kNarrowTok) &&
      ((size_t)staged * plane * sizeof(float) <= fg_bytes) &&
      aff_fast_memset_p2p_enabled() && impl_->tp.ready &&
      !impl_->draft_graph_capturing;
  for (size_t d = 1; d < R && use_p2p_head; ++d) {
    if (band[d] && !p2p_peer_access_ok(impl_->dev[d].id, impl_->dev[0].id)) use_p2p_head = false;
  }
  if (use_p2p_head) {
    Impl::Dev& D0 = impl_->dev[0];
    if (!D0.b_apeer_fg || !D0.b_amx_fg_flag) {
      AFF_HIP_CHECK(aff_set_device_force(D0.id));
      if (!p2p_fg_slab_alloc_dev(D0, /*is_rank0=*/true, /*need_mk=*/false, /*need_route=*/false,
                                 /*need_head=*/true, nullptr) ||
          !D0.b_apeer_fg || !D0.b_amx_fg_flag) {
        (void)hipGetLastError();
        use_p2p_head = false;
      }
    }
  }
  const uint64_t head_tag = use_p2p_head ? ++impl_->head_p2p_seq : 0ull;
  const bool has_rep = pen_all && n_pen && (repeat_penalty > 0.0f) && (repeat_penalty != 1.0f);
  const bool has_dry = dry_all && n_dry && (dry_delta > 0.0f);
  static auto launch_w4_head = [](const uint8_t* w4, const uint16_t* sc, const float* x_tm,
                                  float* y, uint32_t nr_rows, uint32_t cols, uint32_t nt,
                                  uint32_t out_ld, int out_tm, hipStream_t st) -> bool {
    if (!w4 || !sc || (cols % 256) != 0 || !nt) return false;
    for (uint32_t t0 = 0; t0 < nt; t0 += 8u) {
      const uint32_t chunk = std::min<uint32_t>(8u, nt - t0);
      float* dst = out_tm ? (y + (size_t)t0 * out_ld) : (y + t0);
      if (!matvec_w4_multix_hip(w4, sc, x_tm + (size_t)t0 * cols, dst, nr_rows, cols, chunk,
                                out_ld, out_tm, st))
        return false;
    }
    return true;
  };
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!D.b_head || !D.b_amx || !D.b_apeer || !D.b_hids || !D.h_hids || !D.ev_amx) return false;
    if ((has_rep || has_dry) && (!D.b_pen || !D.h_pen)) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    const bool lmhead_int4 = lmhead_int4_enabled();
    const bool use_fp8 = !lmhead_int4 && !e.sh[d].data && e.sh[d].fp8_data &&
                         e.sh[d].fp8_scales && (n_embd % 256) == 0;
    const bool use_w4 =
        (lmhead_int4 || (!e.sh[d].data && !e.sh[d].b12_sm && !e.sh[d].fp8_data)) &&
        e.sh[d].w4_data && e.sh[d].w4_scales && (n_embd % 256) == 0;
    const bool use_b12 = !use_w4 && !use_fp8 && !e.sh[d].data && e.sh[d].b12_sm &&
                         (n_embd % 256) == 0;
    // Under AFF_HEAD_TM_FAST=1, extend direct token-major output (skipping memset+transpose) up to
    // n <= kNarrowTok for W4/FP8 heads and n <= 6 for BF16x12/multix; batch_argmax consumes matching layout.
    const bool mx = bf16_mx || (tm_fast_fp8 && (use_w4 || use_fp8)) || (tm_fast_bf16 && use_b12);
    // The padding columns go through the transpose and the GEMM like any other, so the source of
    // them has to be finite; b_emb is the arena's upload slot and nothing else reads it here.
    if (x) {
      if (b_nb_ <= kNarrowTok) {
        D.check_by_loan_write("batch_head_local_argmax(b_emb)", d, D.b_emb,
                              (size_t)n_embd * b_nb_ * sizeof(float));
      }
      if (!mx && !use_w4 && !use_fp8) {
        AFF_HIP_CHECK(hipMemsetAsync(D.b_emb, 0, (size_t)n_embd * b_nb_ * sizeof(float),
                                     D.stream));
      }
      AFF_HIP_CHECK(hipMemcpyAsync(D.b_emb, x, (size_t)n * n_embd * sizeof(float),
                                   hipMemcpyHostToDevice, D.stream));
      if (!mx && !use_w4 && !use_fp8)
        batch_transpose_hip(D.b_emb, D.b_norm, (uint32_t)n_embd, b_nb_, 0, D.stream);
    }
    const uint64_t r0 = r0_band[d], nr = band[d];
    if (!nr) continue;
    if (b_nb_ <= kNarrowTok) {
      D.check_qtm_loan_write("batch_head_local_argmax(b_head)", d, D.b_head,
                             (size_t)nr * b_nb_ * sizeof(float));
    }
    if (mx) {
      if (use_w4) {
        const uint64_t off = r0 - e.sh[d].row0;
        if (!launch_w4_head(e.sh[d].w4_data + off * (n_embd / 2),
                            e.sh[d].w4_scales + off * (n_embd / 128), D.b_emb, D.b_head,
                            (uint32_t)nr, (uint32_t)n_embd, n, (uint32_t)nr,
                            /*out_token_major=*/1, D.stream))
          return false;
      } else if (use_fp8) {
        const uint64_t off = r0 - e.sh[d].row0;
        if (!launch_fp8_g128_head(static_cast<const uint8_t*>(e.sh[d].fp8_data) + off * n_embd,
                                  e.sh[d].fp8_scales + off * (n_embd / 128), D.b_emb, D.b_head,
                                  (uint32_t)nr, (uint32_t)n_embd, n, (uint32_t)nr,
                                  /*out_token_major=*/1, D.stream, /*out_bf16=*/false,
                                  e.sh[d].fp8_ps, /*is_draft=*/false))
          return false;
      } else if (use_b12) {
        const uint64_t off = r0 - e.sh[d].row0;
        if (!matvec_bf16x12_multix_hip(
                e.sh[d].b12_sm + off * n_embd,
                e.sh[d].b12_exp4 + off * (n_embd / 2),
                e.sh[d].b12_mexp + off * (n_embd / 32),
                e.sh[d].b12_esc_off ? (e.sh[d].b12_esc_off + off) : nullptr,
                e.sh[d].b12_esc_col, e.sh[d].b12_esc_val, D.b_emb, D.b_head, (uint32_t)nr,
                (uint32_t)n_embd, n, (uint32_t)nr, /*out_token_major=*/1, D.stream))
          return false;
      } else {
        const MvJob j{shard_rows(e.sh[d], e.quant, r0 - e.sh[d].row0), nullptr, e.quant,
                      (uint32_t)nr, D.b_head, 1.0f};
        if (!matvec_multix_hip(&j, 1, D.b_emb, (uint32_t)n_embd, n, (uint32_t)n_embd, D.stream))
          return false;
      }
    } else {
      if (use_w4) {
        const uint64_t off = r0 - e.sh[d].row0;
        if (!launch_w4_head(e.sh[d].w4_data + off * (n_embd / 2),
                            e.sh[d].w4_scales + off * (n_embd / 128), D.b_emb, D.b_head,
                            (uint32_t)nr, (uint32_t)n_embd, n, b_nb_, /*out_token_major=*/0,
                            D.stream))
          return false;
      } else if (use_fp8) {
        const uint64_t off = r0 - e.sh[d].row0;
        if (!launch_fp8_g128_head(static_cast<const uint8_t*>(e.sh[d].fp8_data) + off * n_embd,
                                  e.sh[d].fp8_scales + off * (n_embd / 128), D.b_emb, D.b_head,
                                  (uint32_t)nr, (uint32_t)n_embd, n, b_nb_,
                                  /*out_token_major=*/0, D.stream, /*out_bf16=*/false,
                                  e.sh[d].fp8_ps, /*is_draft=*/false))
          return false;
      } else if (use_b12) {
        const uint64_t off = r0 - e.sh[d].row0;
        batch_gemm_bf16x12_hip(e.sh[d].b12_sm, e.sh[d].b12_exp4, e.sh[d].b12_mexp,
                               e.sh[d].b12_esc_off, e.sh[d].b12_esc_col, e.sh[d].b12_esc_val,
                               D.b_norm, D.b_head, (uint32_t)nr, (uint32_t)n_embd, b_nb_,
                               (uint32_t)off, D.stream);
      } else {
        batch_gemm_hip(e.quant, shard_rows(e.sh[d], e.quant, r0 - e.sh[d].row0),
                       shard_scales(e.sh[d], r0 - e.sh[d].row0), D.b_norm, D.b_head, (uint32_t)nr,
                       (uint32_t)n_embd, b_nb_, D.stream);
      }
    }
    if (n <= 16u && !impl_->draft_graph_capturing) {
      aff::aff_launch_cp_bridge(D.stream);
    }
    if (has_rep || has_dry) {
      uint32_t d_n_pen = 0;
      uint32_t d_n_dry = 0;
      if (has_rep) {
        for (uint32_t i = 0; i < n_pen; ++i) {
          const uint32_t id = pen_all[i];
          if (id >= r0 && id < r0 + nr) D.h_pen[d_n_pen++] = (uint32_t)(id - r0);
        }
      }
      if (has_dry) {
        for (uint32_t i = 0; i < n_dry; ++i) {
          const uint32_t id = dry_all[i];
          if (id >= r0 && id < r0 + nr) D.h_pen[d_n_pen + d_n_dry++] = (uint32_t)(id - r0);
        }
      }
      if (d_n_pen || d_n_dry) {
        AFF_HIP_CHECK(hipMemcpyAsync(D.b_pen, D.h_pen,
                                     (size_t)(d_n_pen + d_n_dry) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, D.stream));
        const uint32_t rs = mx ? 1u : b_nb_;
        const uint32_t cs = mx ? (uint32_t)nr : 1u;
        if (!apply_penalties_hip(D.b_head, (uint32_t)nr, n, rs, cs,
                                 d_n_pen ? D.b_pen : nullptr, d_n_pen, repeat_penalty,
                                 d_n_dry ? (D.b_pen + d_n_pen) : nullptr, d_n_dry, dry_delta,
                                 D.stream))
          return false;
      }
    }
    batch_argmax_hip(D.b_head, D.b_amx, (uint32_t)nr, b_nb_, n, (uint32_t)r0, D.stream,
                     mx ? 1 : 0);
    // The instant this card's plane exists. Rank 0 waits either on P2P finegrained flag or peer event.
    if (use_p2p_head) {
      if (d > 0u) {
        Impl::Dev& D0 = impl_->dev[0];
        uint32_t* const dst_peer =
            reinterpret_cast<uint32_t*>(D0.b_apeer_fg + peer_slot[d] * plane);
        unsigned long long* const pflag = D0.b_amx_fg_flag + peer_slot[d];
        hipLaunchKernelGGL(p2p_push_bytes_flag_kernel, dim3(1), dim3(64), 0, D.stream,
                           reinterpret_cast<const uint32_t*>(D.b_amx), dst_peer, (uint32_t)plane,
                           pflag, nullptr, static_cast<unsigned long long>(head_tag));
        AFF_HIP_LAUNCH_CHECK();
      }
    } else {
      AFF_HIP_CHECK(hipEventRecord(D.ev_amx, D.stream));
    }
  }
  // ---- THE CROSS-CARD COMBINE, ON THE CARD -----------------------------------------------------
  {
    size_t nband = 0;
    for (size_t d = 0; d < R; ++d) nband += band[d] ? 1 : 0;
    if (!nband) return false;                             // no card owns any of the vocabulary
    Impl::Dev& D = impl_->dev[0];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (use_p2p_head) {
      hipLaunchKernelGGL(p2p_wait_flags_kernel, dim3(1), dim3(1), 0, D.stream, D.b_amx_fg_flag,
                         staged, nullptr, static_cast<unsigned long long>(head_tag));
      AFF_HIP_LAUNCH_CHECK();
      const float* const own = band[0] ? D.b_amx : D.b_apeer_fg;
      const float* const peers = band[0] ? D.b_apeer_fg : (D.b_apeer_fg + plane);
      const uint32_t npeer = band[0] ? staged : (staged - 1u);
      batch_head_combine_hip(own, peers, npeer, D.b_hids, n, b_nb_, D.stream);
    } else {
      uint32_t cp_staged = 0;
      for (size_t d = 1; d < R; ++d) {
        if (!band[d]) continue;
        Impl::Dev& P = impl_->dev[d];
        AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, P.ev_amx, 0));
        AFF_HIP_CHECK(hipMemcpyPeerAsync(D.b_apeer + cp_staged * plane, D.id, P.b_amx, P.id,
                                         plane * sizeof(float), D.stream));
        ++cp_staged;
      }
      const float* const own = band[0] ? D.b_amx : D.b_apeer;
      const float* const peers = band[0] ? D.b_apeer : D.b_apeer + plane;
      const uint32_t npeer = band[0] ? cp_staged : cp_staged - 1;
      batch_head_combine_hip(own, peers, npeer, D.b_hids, n, b_nb_, D.stream);
    }
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_hids, D.b_hids, (size_t)n * sizeof(uint32_t),
                                 hipMemcpyDeviceToHost, D.stream));
    if (head_sample_site) {
      AFF_DRAIN_AT(D, aff::BlockSite::HeadSample);
    } else {
      AFF_DRAIN_AT(D, aff::BlockSite::Head);
    }
    std::memcpy(ids, D.h_hids, (size_t)n * sizeof(uint32_t));
  }
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_head_sample(int32_t h, uint64_t vocab, uint64_t n_embd, uint32_t n,
                                 const float* x, const uint32_t* query, const float* u,
                                 float temperature, float top_p, uint32_t top_k, float min_p,
                                 const uint32_t* penalty_ids, uint32_t n_penalty_ids,
                                 float repeat_penalty, const uint32_t* dry_ids, uint32_t n_dry_ids,
                                 float dry_delta, Model::PosDraw* out) {
  // Named refusals, not bare ones. The only caller aborts the run on a false return, and "the
  // verify block refused" with no reason costs a build-and-bisect to answer a question the failing
  // condition already knew.
  auto no = [&](const char* why) {
    aff::ui::err("batch_head_sample: %s (nb %u live %u n %u vocab %llu of %llu)\n", why, b_nb_,
                 b_live_, n, (unsigned long long)vocab, (unsigned long long)b_vocab_);
    return false;
  };
  if (!b_nb_ || !n || !out || h < 0 || (size_t)h >= ent_.size()) return no("no block, or a bad handle");
  if (n > b_live_) return no("more positions than the block is live for");
  if (b_nb_ > kNarrowTok) return no("the block is wider than the narrow head");
  if (vocab > b_vocab_) return no("vocabulary wider than the block head plane");
  const Entry& e = ent_[h];
  if (e.split == Split::Col) return no("the head is Col-split; it must be Row or Rep");
  if (e.cols != n_embd) return no("the head's column count is not n_embd");
  aff_invalidate_tls_device();
  const size_t R = impl_->dev.size();

  // Deduplicate repetition window once across [0, vocab) so greedy local and full sampling apply
  // identical penalties.
  uint32_t pen_all[kPenaltyCap];
  uint32_t n_pen = 0;
  if (repeat_penalty > 0.0f && repeat_penalty != 1.0f && penalty_ids && n_penalty_ids) {
    if (pen_seen_.size() < vocab) pen_seen_.assign((size_t)vocab, 0u);
    if (++pen_epoch_ == 0u) {
      std::fill(pen_seen_.begin(), pen_seen_.end(), 0u);
      pen_epoch_ = 1u;
    }
    const uint32_t first = n_penalty_ids > kPenaltyCap ? n_penalty_ids - kPenaltyCap : 0;
    for (uint32_t i = first; i < n_penalty_ids; ++i) {
      const uint32_t id = penalty_ids[i];
      if (id >= vocab) continue;
      if (pen_seen_[id] == pen_epoch_) continue;
      pen_seen_[id] = pen_epoch_;
      pen_all[n_pen++] = id;
    }
  }
  uint32_t n_dry = 0;
  const uint32_t* dry_src = nullptr;
  if (dry_delta > 0.0f && dry_ids && n_dry_ids) {
    n_dry = n_dry_ids > kPenaltyCap ? kPenaltyCap : n_dry_ids;
    dry_src = dry_ids;
  }

  if (head_greedy_local_enabled() && !(temperature > 0.0f)) {
    uint32_t greedy_ids[kNarrowTok];
    if (!batch_head_local_argmax(h, vocab, n_embd, n, x, pen_all, n_pen, repeat_penalty, dry_src,
                                 n_dry, dry_delta, /*require_full_vocab=*/true,
                                 /*head_sample_site=*/true, greedy_ids)) {
      return no("local greedy argmax failed");
    }
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t tok = greedy_ids[i];
      const uint32_t q = query ? query[i] : 0xFFFFFFFFu;
      out[i] = Model::PosDraw{tok, tok, (q == tok) ? 1.0f : 0.0f};
    }
    return true;
  }

  // ---- THE BANDS MUST TILE THE VOCABULARY --------------------------------------------------
  //
  // Every row of the plane is written by exactly one card and read by the sampler. A row no card
  // owns keeps whatever was there — zero at allocation — and a zero logit is not an absent token,
  // it is a MID-RANKED one, so the nucleus keeps it and the draw can land on it. The symptom is a
  // narrow, repetitive vocabulary rather than an error, which is why this is asserted rather than
  // assumed: the row split rounds its chunk up to kRowAlign, so whether the last band reaches the
  // end is a property of the rank count and the vocabulary size together.
  uint64_t covered = 0;
  // The GEMM, not the multi-x matvec: sampling reads the plane with a row stride, and the matvec's
  // token-major output would need a different one. The verify block is past kMvMultiXFast anyway,
  // so this is the path it would have taken.
  static auto launch_w4_head = [](const uint8_t* w4, const uint16_t* sc, const float* x_tm,
                                  float* y, uint32_t nr_rows, uint32_t cols, uint32_t nt,
                                  uint32_t out_ld, int out_tm, hipStream_t st) -> bool {
    if (!w4 || !sc || (cols % 256) != 0 || !nt) return false;
    for (uint32_t t0 = 0; t0 < nt; t0 += 8u) {
      const uint32_t chunk = std::min<uint32_t>(8u, nt - t0);
      float* dst = out_tm ? (y + (size_t)t0 * out_ld) : (y + t0);
      if (!matvec_w4_multix_hip(w4, sc, x_tm + (size_t)t0 * cols, dst, nr_rows, cols, chunk,
                                out_ld, out_tm, st))
        return false;
    }
    return true;
  };
  Impl::Dev& D0 = impl_->dev[0];
  const size_t d0_bq_avail = (b_nb_ <= kNarrowTok && D0.b_q_loan_lo > 0u)
                                 ? std::min(D0.b_q_floats, D0.b_q_loan_lo / sizeof(float))
                                 : D0.b_q_floats;
  bool pack_tm = (R > 1u) && (n < b_nb_) && D0.b_q && (d0_bq_avail >= (size_t)vocab * n);
  uint64_t r0_band[kMaxRanks] = {};
  uint64_t nr_band[kMaxRanks] = {};
  float* peer_src[kMaxRanks] = {};
  for (size_t d = 0; d < R; ++d) {
    row_band(e.sh[d], vocab, &r0_band[d], &nr_band[d]);
    if (d > 0 && nr_band[d]) {
      Impl::Dev& D = impl_->dev[d];
      const size_t packed_elems = (size_t)nr_band[d] * n;
      const size_t d_bq_avail = (b_nb_ <= kNarrowTok && D.b_q_loan_lo > 0u)
                                    ? std::min(D.b_q_floats, D.b_q_loan_lo / sizeof(float))
                                    : D.b_q_floats;
      if (D.b_q && d_bq_avail >= packed_elems) peer_src[d] = D.b_q;
      else if ((size_t)r0_band[d] * b_nb_ >= packed_elems) peer_src[d] = D.b_head;
      else pack_tm = false;
    }
  }
  const bool hs_bf16 = pack_tm && head_sample_bf16_enabled();
  bool r0_tm_direct = false;
  bool r_tm_direct[kMaxRanks] = {};
  bool r_tm_bf16[kMaxRanks] = {};
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!D.b_head) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    const bool lmhead_int4 = lmhead_int4_enabled();
    const bool use_fp8 = !lmhead_int4 && !e.sh[d].data && e.sh[d].fp8_data &&
                         e.sh[d].fp8_scales && (n_embd % 256) == 0;
    const bool use_w4 =
        (lmhead_int4 || (!e.sh[d].data && !e.sh[d].b12_sm && !e.sh[d].fp8_data)) &&
        e.sh[d].w4_data && e.sh[d].w4_scales && (n_embd % 256) == 0;
    const bool use_b12 = !use_w4 && !use_fp8 && !e.sh[d].data && e.sh[d].b12_sm &&
                         (n_embd % 256) == 0;
    if (x) {
      if (b_nb_ <= kNarrowTok) {
        D.check_by_loan_write("batch_head_sample(b_emb)", d, D.b_emb,
                              (size_t)n_embd * b_nb_ * sizeof(float));
      }
      if (!use_w4 && !use_fp8)
        AFF_HIP_CHECK(hipMemsetAsync(D.b_emb, 0, (size_t)n_embd * b_nb_ * sizeof(float), D.stream));
      AFF_HIP_CHECK(hipMemcpyAsync(D.b_emb, x, (size_t)n * n_embd * sizeof(float),
                                   hipMemcpyHostToDevice, D.stream));
      if (!use_w4 && !use_fp8)
        batch_transpose_hip(D.b_emb, D.b_norm, (uint32_t)n_embd, b_nb_, 0, D.stream);
    }
    const uint64_t r0 = r0_band[d], nr = nr_band[d];
    covered += nr;
    if (!nr) continue;
    // When pack_tm is active, fp8/w4 matvec kernels can write token-major directly on all ranks:
    // rank 0 lands straight in D0.b_q at stride `vocab`, while peers write token-major [n][nr]
    // directly into peer_src[d] (as bf16 when hs_bf16 is enabled on FP8) and skip head_pack_tm.
    const bool peer_direct_bf16 = hs_bf16 && (d > 0u) && use_fp8;
    const bool tm_direct = pack_tm && (use_fp8 || (use_w4 && (!hs_bf16 || d == 0u)));
    r_tm_direct[d] = tm_direct;
    r_tm_bf16[d] = peer_direct_bf16;
    if (d == 0u) r0_tm_direct = tm_direct;
    float* const band_dst =
        tm_direct ? (d == 0u ? (D0.b_q + r0) : peer_src[d]) : (D.b_head + (size_t)r0 * b_nb_);
    if (b_nb_ <= kNarrowTok && !tm_direct) {
      D.check_qtm_loan_write("batch_head_sample(b_head)", d, band_dst,
                             (size_t)nr * b_nb_ * sizeof(float));
    } else if (b_nb_ <= kNarrowTok && tm_direct && d > 0u && peer_src[d] == D.b_head) {
      D.check_qtm_loan_write("batch_head_sample(peer_src b_head)", d, peer_src[d],
                             (size_t)nr * n * (peer_direct_bf16 ? sizeof(uint16_t) : sizeof(float)));
    }
    const uint32_t band_ld = tm_direct ? (d == 0u ? (uint32_t)vocab : (uint32_t)nr) : b_nb_;
    const int band_tm = tm_direct ? 1 : 0;
    if (use_w4) {
      const uint64_t off = r0 - e.sh[d].row0;
      if (!launch_w4_head(e.sh[d].w4_data + off * (n_embd / 2),
                          e.sh[d].w4_scales + off * (n_embd / 128), D.b_emb,
                          band_dst, (uint32_t)nr, (uint32_t)n_embd, n,
                          band_ld, band_tm, D.stream))
        return no("int4 head kernel failed");
    } else if (use_fp8) {
      const uint64_t off = r0 - e.sh[d].row0;
      if (!launch_fp8_g128_head(static_cast<const uint8_t*>(e.sh[d].fp8_data) + off * n_embd,
                                e.sh[d].fp8_scales + off * (n_embd / 128), D.b_emb,
                                band_dst, (uint32_t)nr, (uint32_t)n_embd, n,
                                band_ld, band_tm, D.stream, peer_direct_bf16,
                                e.sh[d].fp8_ps, /*is_draft=*/false))
        return no("fp8 g128 head kernel failed");
    } else if (use_b12) {
      const uint64_t off = r0 - e.sh[d].row0;
      batch_gemm_bf16x12_hip(e.sh[d].b12_sm, e.sh[d].b12_exp4, e.sh[d].b12_mexp,
                             e.sh[d].b12_esc_off, e.sh[d].b12_esc_col, e.sh[d].b12_esc_val,
                             D.b_norm, D.b_head + (size_t)r0 * b_nb_, (uint32_t)nr,
                             (uint32_t)n_embd, b_nb_, (uint32_t)off, D.stream);
    } else {
      batch_gemm_hip(e.quant, shard_rows(e.sh[d], e.quant, r0 - e.sh[d].row0),
                     shard_scales(e.sh[d], r0 - e.sh[d].row0), D.b_norm,
                     D.b_head + (size_t)r0 * b_nb_, (uint32_t)nr, (uint32_t)n_embd, b_nb_,
                     D.stream);
    }
    if (n <= 16u && !impl_->draft_graph_capturing) {
      aff::aff_launch_cp_bridge(D.stream);
    }
    if (pack_tm && !tm_direct && d > 0) {
      if (hs_bf16) {
        hipLaunchKernelGGL(head_pack_tm_bf16_kernel,
                           dim3(((uint32_t)nr + 255u) / 256u, n), dim3(256), 0, D.stream,
                           D.b_head + (size_t)r0 * b_nb_, reinterpret_cast<uint16_t*>(peer_src[d]),
                           (uint32_t)nr, b_nb_);
      } else {
        hipLaunchKernelGGL(head_pack_tm_kernel,
                           dim3(((uint32_t)nr + 255u) / 256u, n), dim3(256), 0, D.stream,
                           D.b_head + (size_t)r0 * b_nb_, peer_src[d], (uint32_t)nr, b_nb_);
      }
      AFF_HIP_LAUNCH_CHECK();
    }
    if (d > 0 && D.ev_amx) AFF_HIP_CHECK(hipEventRecord(D.ev_amx, D.stream));
  }
  if (covered != vocab)
    return no("the cards' bands do not tile the vocabulary");

  // Gather every other card's band onto card 0 asynchronously, ordered by each peer's ev_amx.
  AFF_HIP_CHECK(aff_set_device(D0.id));
  if (pack_tm && !r0_tm_direct && nr_band[0]) {
    hipLaunchKernelGGL(head_unpack_tm_kernel,
                       dim3(((uint32_t)nr_band[0] + 255u) / 256u, n), dim3(256), 0, D0.stream,
                       D0.b_head + (size_t)r0_band[0] * b_nb_, D0.b_q, (uint32_t)nr_band[0], b_nb_,
                       (uint32_t)r0_band[0], (uint32_t)vocab);
    AFF_HIP_LAUNCH_CHECK();
  }
  for (size_t d = 1; d < R; ++d) {
    const uint64_t r0 = r0_band[d], nr = nr_band[d];
    if (!nr) continue;
    Impl::Dev& Pd = impl_->dev[d];
    if (Pd.ev_amx) AFF_HIP_CHECK(hipStreamWaitEvent(D0.stream, Pd.ev_amx, 0));
    const bool peer_bf16 = hs_bf16 && (r_tm_bf16[d] || !r_tm_direct[d]);
    const size_t c_bytes = peer_bf16 ? ((size_t)nr * n * sizeof(uint16_t))
                                     : (pack_tm ? ((size_t)nr * n * sizeof(float))
                                                : ((size_t)nr * b_nb_ * sizeof(float)));
    const void* c_src = pack_tm ? (const void*)peer_src[d]
                                : (const void*)(Pd.b_head + (size_t)r0 * b_nb_);
    if (b_nb_ <= kNarrowTok) {
      D0.check_qtm_loan_write("batch_head_sample(peer_gather)", 0,
                              D0.b_head + (size_t)r0 * b_nb_, c_bytes);
    }
    AFF_HIP_CHECK(hipMemcpyPeerAsync(D0.b_head + (size_t)r0 * b_nb_, D0.id, c_src, Pd.id,
                                     c_bytes, D0.stream));
    if (pack_tm) {
      if (peer_bf16) {
        hipLaunchKernelGGL(head_unpack_tm_bf16_kernel,
                           dim3(((uint32_t)nr + 255u) / 256u, n), dim3(256), 0, D0.stream,
                           reinterpret_cast<const uint16_t*>(D0.b_head + (size_t)r0 * b_nb_),
                           D0.b_q, (uint32_t)nr, (uint32_t)r0, (uint32_t)vocab);
      } else {
        hipLaunchKernelGGL(head_unpack_tm_kernel,
                           dim3(((uint32_t)nr + 255u) / 256u, n), dim3(256), 0, D0.stream,
                           D0.b_head + (size_t)r0 * b_nb_, D0.b_q, (uint32_t)nr, 1u,
                           (uint32_t)r0, (uint32_t)vocab);
      }
      AFF_HIP_LAUNCH_CHECK();
    }
  }
  float* const logits_plane = pack_tm ? D0.b_q : D0.b_head;
  const uint32_t smp_row_stride = pack_tm ? 1u : b_nb_;
  const uint32_t smp_col_stride = pack_tm ? (uint32_t)vocab : 1u;

  const bool want_uva_smp = aff_direct_signal_drain_enabled() && !impl_->draft_graph_capturing;
  if (!smp_cap_ || smp_cap_ < n || smp_uva_mapped_ != want_uva_smp) {
    AFF_HIP_CHECK(aff_set_device_force(D0.id));
    release_sampler_staging();
    const size_t ctrl_b = align_up_sz(sizeof(SmpCtrlBuf), 256u);
    const size_t out_b = (size_t)kNarrowTok * sizeof(SpecDraw);
    bool uva_ok = false;
    if (want_uva_smp) {
      if (impl_->coherent_host_ctrl && impl_->coherent_dev_ctrl &&
          impl_->coherent_host_out && impl_->coherent_dev_out) {
        smp_h_ctrl_ = impl_->coherent_host_ctrl;
        smp_ctrl_ = impl_->coherent_dev_ctrl;
        smp_h_out_ = impl_->coherent_host_out;
        smp_out_ = impl_->coherent_dev_out;
        smp_uva_mapped_ = true;
        smp_uva_owns_alloc_ = false;
        uva_ok = true;
      } else {
        const size_t total_uva = align_up_sz(ctrl_b + out_b, 4096u);
        void* h_base = nullptr;
        void* d_base = nullptr;
        const unsigned flags = hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable;
        if (hipHostMalloc(&h_base, total_uva, flags) == hipSuccess && h_base &&
            hipHostGetDevicePointer(&d_base, h_base, 0) == hipSuccess && d_base) {
          smp_h_ctrl_ = h_base;
          smp_h_out_ = static_cast<uint8_t*>(h_base) + ctrl_b;
          smp_ctrl_ = d_base;
          smp_out_ = static_cast<uint8_t*>(d_base) + ctrl_b;
          smp_uva_mapped_ = true;
          smp_uva_owns_alloc_ = true;
          uva_ok = true;
        } else {
          (void)hipGetLastError();
          if (h_base) (void)hipHostFree(h_base);
        }
      }
    }
    if (!uva_ok) {
      if (hipMalloc(&smp_slab_, ctrl_b + out_b) != hipSuccess) return false;
      smp_ctrl_ = smp_slab_;
      smp_out_ = static_cast<uint8_t*>(smp_slab_) + ctrl_b;
      if (hipHostMalloc(&smp_h_ctrl_, sizeof(SmpCtrlBuf), hipHostMallocDefault) != hipSuccess ||
          hipHostMalloc(&smp_h_out_, out_b, hipHostMallocDefault) != hipSuccess) {
        release_sampler_staging();
        return false;
      }
    }
    smp_cap_ = kNarrowTok;
  }
  auto* const h_ctrl = reinterpret_cast<SmpCtrlBuf*>(smp_h_ctrl_);
  auto* const d_ctrl = reinterpret_cast<SmpCtrlBuf*>(smp_ctrl_);
  std::memcpy(h_ctrl->query, query, (size_t)n * sizeof(uint32_t));
  std::memcpy(h_ctrl->u, u, (size_t)2u * n * sizeof(float));
  if (n_pen) std::memcpy(h_ctrl->tail, pen_all, (size_t)n_pen * sizeof(uint32_t));
  if (n_dry) std::memcpy(h_ctrl->tail + n_pen, dry_src, (size_t)n_dry * sizeof(uint32_t));
  if (!smp_uva_mapped_) {
    const size_t tail_off = (size_t)((const uint8_t*)h_ctrl->tail - (const uint8_t*)h_ctrl);
    const size_t ctrl_bytes = tail_off + (size_t)(n_pen + n_dry) * sizeof(uint32_t);
    AFF_HIP_CHECK(hipMemcpyAsync(smp_ctrl_, smp_h_ctrl_, ctrl_bytes, hipMemcpyHostToDevice,
                                 D0.stream));
  } else {
    std::atomic_thread_fence(std::memory_order_release);
  }
  if (n_pen || n_dry) {
    if (!apply_penalties_hip(logits_plane, (uint32_t)vocab, n, smp_row_stride, smp_col_stride,
                             d_ctrl->tail, n_pen, repeat_penalty, d_ctrl->tail + n_pen, n_dry,
                             dry_delta, D0.stream))
      return no("the penalties kernel refused the plane");
  }
  SampleParams sp;
  sp.temperature = temperature; sp.top_p = top_p; sp.top_k = top_k; sp.min_p = min_p;
  if (!batch_sample_hip(logits_plane, (uint32_t)vocab, n, smp_row_stride, smp_col_stride,
                        d_ctrl->query, d_ctrl->u, sp, (SpecDraw*)smp_out_, D0.stream))
    return no("batch_sample_hip refused the plane");
  if (!smp_uva_mapped_) {
    AFF_HIP_CHECK(hipMemcpyAsync(smp_h_out_, smp_out_, (size_t)n * sizeof(SpecDraw),
                                 hipMemcpyDeviceToHost, D0.stream));
  }
  AFF_DRAIN_AT(D0, aff::BlockSite::HeadSample);
  const SpecDraw* host = (const SpecDraw*)smp_h_out_;
  for (uint32_t i = 0; i < n; ++i)
    out[i] = Model::PosDraw{host[i].tok, host[i].tok_excl, host[i].p_query};
  ++st_.calls;
  return true;
}

// `x == nullptr` means `collapse` has already left the normed activation on the card, in both
// layouts — b_norm dim-major and b_emb token-major — and there is nothing to stage. That is the
// block path; a host pointer is prefill's, and the reference epilogue is what it was checked
// against. Same contract draft_head carries, for the same reason.
bool DenseGpu::batch_head(int32_t h, uint64_t vocab, uint64_t n_embd, uint32_t n, const float* x,
                          uint32_t* ids) {
  return batch_head_local_argmax(h, vocab, n_embd, n, x, nullptr, 0u, 1.0f, nullptr, 0u, 0.0f,
                                 /*require_full_vocab=*/false, /*head_sample_site=*/false, ids);
}

bool DenseGpu::batch_last_tok_head(int32_t head, int32_t nw, int32_t fn, int32_t sv, int32_t bv,
                                   uint32_t tok_idx, uint64_t vocab, uint64_t n_embd,
                                   uint32_t n_hc, float hc_eps, float rms_eps,
                                   float* logits_out) {
  if (!impl_ || !b_nb_ || tok_idx >= b_live_ || !logits_out) return false;
  aff_invalidate_tls_device();
  if (head < 0 || (size_t)head >= ent_.size()) return false;
  if (nw < 0 || (size_t)nw >= n_vec_) return false;
  if (!n_hc || n_hc > 8u || !n_embd || !vocab) return false;
  const Entry& H = ent_[head];
  if (H.split == Split::Col || H.cols != n_embd) return false;
  if (!shift_pre_) {
    if (fn < 0 || (size_t)fn >= ent_.size() || sv < 0 || (size_t)sv >= n_vec_ ||
        bv < 0 || (size_t)bv >= n_vec_) {
      return false;
    }
    const Entry& F = ent_[fn];
    if (F.split != Split::Rep || F.rows != n_hc || F.cols != (uint64_t)n_embd * n_hc)
      return false;
    if ((size_t)b_embd_ * b_cap_ < (size_t)n_embd * n_hc) return false;
  }
  const size_t R = impl_->dev.size();
  const size_t n_run = (H.split == Split::Rep) ? 1u : R;
  uint64_t r0[kMaxRanks] = {};
  uint64_t nr[kMaxRanks] = {};
  uint64_t covered = 0;
  for (size_t d = 0; d < n_run; ++d) {
    row_band(H.sh[d], vocab, &r0[d], &nr[d]);
    covered += nr[d];
  }
  if (covered != vocab) return false;

  const bool lmhead_int4 = lmhead_int4_enabled();
  float* head_dsts[kMaxRanks] = {};
  for (size_t d = 0; d < n_run; ++d) {
    if (!nr[d]) continue;
    Impl::Dev& D = impl_->dev[d];
    if (!D.b_hc || !D.b_emb || !D.vec[nw]) return false;
    if (shift_pre_) {
      if (!D.b_pre_prev) return false;
    } else {
      const Entry& F = ent_[fn];
      if (F.sh[d].ps || (F.quant != AFF_FP8_E4M3 && F.quant != AFF_BF16)) return false;
      if (!D.b_norm || !D.b_mix || !D.vec[sv] || !D.vec[bv]) return false;
    }
    const bool use_fp8 = !lmhead_int4 && !H.sh[d].data && H.sh[d].fp8_data &&
                         H.sh[d].fp8_scales && (n_embd % 256u) == 0u;
    const bool use_w4 =
        (lmhead_int4 || (!H.sh[d].data && !H.sh[d].b12_sm && !H.sh[d].fp8_data)) &&
        H.sh[d].w4_data && H.sh[d].w4_scales && (n_embd % 256u) == 0u;
    const bool use_b12 = !use_w4 && !use_fp8 && !H.sh[d].data && H.sh[d].b12_sm &&
                         (n_embd % 256u) == 0u;
    if (!use_w4 && !use_fp8 && !use_b12) {
      if (!H.sh[d].data || H.sh[d].ps || (H.quant != AFF_FP8_E4M3 && H.quant != AFF_BF16)) {
        return false;
      }
    }
    const size_t u_cap_floats =
        (D.b_u == reinterpret_cast<float*>(D.b_qtm))
            ? (D.b_qtm_bytes / sizeof(float))
            : (dense_arena_alias_enabled()
                   ? std::max<size_t>((size_t)b_u_cap_ * b_cap_, (size_t)b_vocab_ * kNarrowTok)
                   : ((size_t)b_u_cap_ * b_cap_));
    float* const dst =
        (D.b_u && u_cap_floats >= nr[d])
            ? D.b_u
            : ((D.b_head && vocab <= b_vocab_) ? D.b_head : nullptr);
    if (!dst) return false;
    head_dsts[d] = dst;
    if (D.h_last_head_cap < nr[d]) {
      AFF_HIP_CHECK(aff_set_device(D.id));
      if (D.h_last_head) {
        (void)hipHostFree(D.h_last_head);
        D.h_last_head = nullptr;
        D.h_last_head_cap = 0;
      }
      if (hipHostMalloc(&D.h_last_head, (size_t)nr[d] * sizeof(float), hipHostMallocDefault) !=
          hipSuccess) {
        return false;
      }
      D.h_last_head_cap = nr[d];
    }
  }

  for (size_t d = 0; d < n_run; ++d) {
    if (!nr[d]) continue;
    Impl::Dev& D = impl_->dev[d];
    float* const head_dst = head_dsts[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (b_nb_ <= kNarrowTok) {
      D.check_by_loan_write("batch_last_tok_head(b_emb)", d, D.b_emb,
                            (size_t)n_embd * sizeof(float));
      if (head_dst == reinterpret_cast<float*>(D.b_qtm) || head_dst == D.b_head) {
        D.check_qtm_loan_write("batch_last_tok_head(head_dst)", d, head_dst,
                               (size_t)nr[d] * sizeof(float));
      }
    }
    if (!shift_pre_) {
      const Entry& F = ent_[fn];
      batch_column_bf16_hip(D.b_hc, D.b_norm, (uint32_t)(n_hc * n_embd), b_nb_, tok_idx,
                            D.stream);
      launch_mv({F.sh[d].data, F.sh[d].scales, F.quant, F.sh[d].ps}, D.b_norm, n_hc,
                (uint32_t)(n_hc * n_embd), D.b_mix, D.stream);
      D.q8_src = nullptr;
      D.clear_q8_tail();
      norm_q8_invalidate(D.id, D.b_norm);
    }
    hipLaunchKernelGGL(last_tok_collapse_kernel, dim3(1), dim3(256), 0, D.stream, D.b_hc,
                       shift_pre_ ? D.b_pre_prev : nullptr, shift_pre_ ? nullptr : D.b_mix,
                       shift_pre_ ? nullptr : D.vec[sv], shift_pre_ ? nullptr : D.vec[bv],
                       D.vec[nw], D.b_emb, (uint32_t)n_embd, n_hc, b_nb_, tok_idx, hc_eps,
                       rms_eps);
    AFF_HIP_LAUNCH_CHECK();

    const uint64_t off = r0[d] - H.sh[d].row0;
    const bool use_fp8 = !lmhead_int4 && !H.sh[d].data && H.sh[d].fp8_data &&
                         H.sh[d].fp8_scales && (n_embd % 256u) == 0u;
    const bool use_w4 =
        (lmhead_int4 || (!H.sh[d].data && !H.sh[d].b12_sm && !H.sh[d].fp8_data)) &&
        H.sh[d].w4_data && H.sh[d].w4_scales && (n_embd % 256u) == 0u;
    const bool use_b12 = !use_w4 && !use_fp8 && !H.sh[d].data && H.sh[d].b12_sm &&
                         (n_embd % 256u) == 0u;
    if (use_w4) {
      if (!matvec_w4_multix_hip(H.sh[d].w4_data + off * (n_embd / 2),
                                H.sh[d].w4_scales + off * (n_embd / 128), D.b_emb, head_dst,
                                (uint32_t)nr[d], (uint32_t)n_embd, 1u, (uint32_t)nr[d],
                                /*out_token_major=*/1, D.stream))
        return false;
    } else if (use_fp8) {
      if (!launch_fp8_g128_head(static_cast<const uint8_t*>(H.sh[d].fp8_data) + off * n_embd,
                                H.sh[d].fp8_scales + off * (n_embd / 128), D.b_emb, head_dst,
                                (uint32_t)nr[d], (uint32_t)n_embd, 1u, (uint32_t)nr[d],
                                /*out_token_major=*/1, D.stream, /*out_bf16=*/false,
                                H.sh[d].fp8_ps, /*is_draft=*/false))
        return false;
    } else if (use_b12) {
      if (!matvec_bf16x12_multix_hip(
              H.sh[d].b12_sm + off * n_embd,
              H.sh[d].b12_exp4 + off * (n_embd / 2),
              H.sh[d].b12_mexp + off * (n_embd / 32),
              H.sh[d].b12_esc_off ? (H.sh[d].b12_esc_off + off) : nullptr,
              H.sh[d].b12_esc_col, H.sh[d].b12_esc_val, D.b_emb, head_dst, (uint32_t)nr[d],
              (uint32_t)n_embd, 1u, (uint32_t)nr[d], /*out_token_major=*/1, D.stream))
        return false;
    } else if (H.quant == AFF_FP8_E4M3) {
      matvec_fp8_hip((const uint8_t*)shard_rows(H.sh[d], H.quant, off),
                     shard_scales(H.sh[d], off), D.b_emb, (uint32_t)nr[d], (uint32_t)n_embd,
                     head_dst, D.stream);
    } else {
      matvec_bf16_hip((const uint16_t*)shard_rows(H.sh[d], H.quant, off), D.b_emb, (uint32_t)nr[d],
                      (uint32_t)n_embd, head_dst, D.stream);
    }
    AFF_HIP_CHECK(hipMemcpyAsync(D.h_last_head, head_dst, (size_t)nr[d] * sizeof(float),
                                 hipMemcpyDeviceToHost, D.stream));
  }
  for (size_t d = 0; d < n_run; ++d) {
    if (!nr[d]) continue;
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    AFF_DRAIN_AT(D, aff::BlockSite::Head);
    std::memcpy(logits_out + r0[d], D.h_last_head, (size_t)nr[d] * sizeof(float));
  }
  ++st_.calls;
  return true;
}

// ==================================================================================================
// The DSpark draft
// ==================================================================================================
//
// Four entry points, and everything else the draft needs is the batched path's, unchanged: the
// stages are structurally ordinary ratio-0 layers, so hc_pre, attn_qkv, attn_out, hc_post, the
// router and the shared expert are called exactly as prefill calls them, with the stage's handles
// and the layer index n_layer + stage.
//
// What is NOT shared is here:
//   draft_proj    main_norm(main_proj(tap)) — the one activation the draft sees of the target.
//   draft_kv      that activation as each stage's KV row, at its own position in the ring.
//   draft_attend  the flat, non-causal window a jointly-predicted block wants.
//   draft_head    the vocabulary head, then the serial Markov correction.

// main_norm(main_proj(tap)) for `n` positions, left in b_dm (or b_y when n > kNarrowTok) for the stages to read.
bool DenseGpu::draft_proj(int32_t h, int32_t norm_w, uint64_t rows, uint64_t cols, uint32_t n,
                          uint32_t tap_row0, float eps) {
  if (!n || n > 128u || h < 0 || (size_t)h >= ent_.size() || norm_w < 0) return false;
  if (cols > b_tapin_) return false;
  const bool wide = (n > kNarrowTok);
  const uint32_t nb = wide ? batch_round(n) : kNarrowTok;
  if (wide && b_cap_ < 128u) return false;
  const Entry& e = ent_[h];
  const size_t R = impl_->dev.size();
  // `Rep` keeps every rank independent; `Col` shards the wide tap GEMM across ranks and
  // all-reduces `b_dm` before normalizing so both cards keep identical draft projections while
  // halving per-card weight VRAM (`mtp_proj_tp_shard_enabled()`).
  if ((e.split != Split::Rep && e.split != Split::Col) || e.rows != rows || e.cols != cols) {
    return false;
  }
  if (e.split == Split::Col && R > 1 && !impl_->tp.ready) return false;
  for (size_t d = 0; d < R; ++d) {
    const Impl::Dev& D = impl_->dev[d];
    if (slot_ >= D.b_tap_s.size() || !D.b_tap_s[slot_] || !D.vec[norm_w]) return false;
    if ((size_t)(tap_row0 + n) * cols * sizeof(float) > D.tap_bytes_s[slot_]) return false;
    if (e.split == Split::Col && (size_t)e.sh[d].col0 + e.sh[d].ncols > cols) return false;
    if (wide) {
      if (!D.b_y || b_y_cap_ < rows || !D.b_q ||
          D.b_q_floats * sizeof(float) < (size_t)cols * 128u * sizeof(float) || !D.b_u) {
        return false;
      }
    } else {
      if (!D.b_dx || !D.b_dm) return false;
    }
  }
  if (wide) {
    reclaim_vram_loan_for_draft_wide(cols, rows);
    const size_t by_write = (size_t)rows * nb * sizeof(float);
    const size_t bq_write = (size_t)cols * 128u * sizeof(float);
    for (size_t d = 0; d < R; ++d) {
      const Impl::Dev& D = impl_->dev[d];
      const size_t qtm_write =
          (D.b_u == reinterpret_cast<float*>(D.b_qtm)) ? ((size_t)b_u_cap_ * 128u * sizeof(float))
                                                       : 0u;
      if (!loan_range_clear(D.b_y_loan_lo, D.b_y_loan_hi, D.b_y_reclaimed_hi, by_write) ||
          !loan_range_clear(D.b_q_loan_lo, D.b_q_loan_hi, D.b_q_reclaimed_hi, bq_write) ||
          !loan_range_clear(D.b_qtm_loan_lo, D.b_qtm_loan_hi, D.b_qtm_reclaimed_hi, qtm_write)) {
        return false;
      }
    }
  }
  b_nb_ = nb; b_live_ = n;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  draft_seed_dm_in_by_ = wide;
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    float* const dx_buf = wide ? D.b_q : D.b_dx;
    float* const dm_buf = wide ? D.b_y : D.b_dm;
    const float* const tap_src = D.b_tap_s[slot_] + (size_t)tap_row0 * cols;
    const uint32_t scols = (e.split == Split::Col) ? (uint32_t)e.sh[d].ncols : (uint32_t)cols;
    const uint32_t col0 = (e.split == Split::Col) ? (uint32_t)e.sh[d].col0 : 0u;
    if ((e.sh[d].ps || mtp_proj_fp8_enabled()) && e.quant == AFF_FP8_E4M3 &&
        e.sh[d].scales != nullptr && (scols % 128u) == 0u) {
      uint8_t* const eq8 = reinterpret_cast<uint8_t*>(dx_buf);
      const size_t qs_off = ((size_t)nb * scols + 15u) & ~size_t(15);
      float* const eqs = reinterpret_cast<float*>(eq8 + qs_off);
      batch_quant_tm_fp8_hip(tap_src, eq8, eqs, scols, nb, D.stream, n, col0,
                             (uint32_t)cols);
      batch_gemm_fp8_hip((const uint8_t*)e.sh[d].data, e.sh[d].scales, eq8, eqs, dm_buf,
                         (uint32_t)rows, scols, nb, 0u, 0u, D.stream,
                         e.sh[d].ps);
    } else {
      hipLaunchKernelGGL(draft_transpose_pad_kernel,
                         dim3((scols + 31u) / 32u, (nb + 31u) / 32u), dim3(256),
                         0, D.stream, tap_src, dx_buf, n, nb, scols, col0,
                         (uint32_t)cols);
      AFF_HIP_LAUNCH_CHECK();
      batch_gemm_ent(d, h, dx_buf, dm_buf, rows, scols);
    }
  }
  if (e.split == Split::Col && R > 1) {
    const uint32_t n_ar = (n + 3u) & ~3u;
    if (n_ar < nb && (wide || rows <= b_tapin_)) {
      const uint32_t row_vec4 = n_ar >> 2;
      const uint32_t n_vec4 = (uint32_t)rows * row_vec4;
      float* dx_p[kMaxRanks]{};
      for (size_t d = 0; d < R; ++d) {
        Impl::Dev& D = impl_->dev[d];
        float* const dx_buf = wide ? D.b_q : D.b_dx;
        float* const dm_buf = wide ? D.b_y : D.b_dm;
        AFF_HIP_CHECK(aff_set_device(D.id));
        hipLaunchKernelGGL(draft_pack_f4_kernel, dim3((n_vec4 + 255u) / 256u), dim3(256), 0,
                           D.stream, dm_buf, dx_buf, n_vec4, row_vec4, nb >> 2);
        AFF_HIP_LAUNCH_CHECK();
        dx_p[d] = dx_buf;
      }
      tp_all_reduce(impl_->tp, dx_p, dx_p, (size_t)rows * n_ar, TpReduce::Exact);
      aff_invalidate_tls_device();
      for (size_t d = 0; d < R; ++d) {
        Impl::Dev& D = impl_->dev[d];
        float* const dx_buf = wide ? D.b_q : D.b_dx;
        float* const dm_buf = wide ? D.b_y : D.b_dm;
        AFF_HIP_CHECK(aff_set_device(D.id));
        hipLaunchKernelGGL(draft_scatter_f4_kernel, dim3((n_vec4 + 255u) / 256u), dim3(256), 0,
                           D.stream, dx_buf, dm_buf, n_vec4, row_vec4, nb >> 2);
        AFF_HIP_LAUNCH_CHECK();
      }
    } else {
      float* dm_p[kMaxRanks]{};
      for (size_t d = 0; d < R; ++d) dm_p[d] = wide ? impl_->dev[d].b_y : impl_->dev[d].b_dm;
      tp_all_reduce(impl_->tp, dm_p, dm_p, (size_t)rows * nb, TpReduce::Exact);
      aff_invalidate_tls_device();
    }
  }
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    float* const dm_buf = wide ? D.b_y : D.b_dm;
    AFF_HIP_CHECK(aff_set_device(D.id));
    batch_rms_norm_hip(dm_buf, D.vec[norm_w], nullptr, dm_buf, (uint32_t)rows, nb, eps,
                       D.stream);
  }
  ++st_.calls;
  return true;
}

// `kv_norm(wkv(main_x))`, roped at each position, into the stage's ring — one row per position that
// has just become real. This is the ONLY way the target reaches the draft: the draft's residual
// stream starts from the noise token's embedding and knows nothing else.
uint32_t DenseGpu::kv_layers_debug() const {
  if (!impl_ || impl_->dev.empty() || slot_ >= impl_->dev[0].a_raw_s.size()) return 0;
  return (uint32_t)impl_->dev[0].a_raw_s[slot_].size();
}

uint64_t DenseGpu::kv_hash_debug(uint32_t layer) {
  if (!impl_ || impl_->dev.empty()) return 0;
  Impl::Dev& D = impl_->dev[0];
  if (slot_ >= D.a_raw_s.size() || layer >= D.a_raw_s[slot_].size() || !D.a_raw_s[slot_][layer])
    return 0;
  const size_t n = std::min<size_t>((size_t)a_ring_ * kv_row_bytes(a_dt_, a_width_, a_rot_), 4u*1024u*1024u);
  std::vector<uint8_t> h(n);
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  AFF_HIP_CHECK(hipMemcpy(h.data(), D.a_raw_s[slot_][layer], n, hipMemcpyDeviceToHost));
  uint64_t v = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) { v ^= h[i]; v *= 1099511628211ull; }
  return v;
}

void DenseGpu::tp_reset_seq() {
  if (impl_ && impl_->tp.ready) {
    aff::tp_reset_seq(impl_->tp);
    aff_invalidate_tls_device();
  }
}

void DenseGpu::sync_devices() {
  if (!impl_) return;
  for (auto& D : impl_->dev) { AFF_HIP_CHECK(aff_set_device_force(D.id)); AFF_HIP_CHECK(hipDeviceSynchronize()); }
}

bool DenseGpu::set_slot(uint32_t s) {
  if (s >= n_slots_) return false;
  // TpContext holds a single monotonic seq/parity per rank executing in strict lockstep FIFO
  // order on D.stream across all slots, and every slot's auxiliary sstream work (batch_shexp)
  // joins D.stream via ev_sd before buffer reuse, so cross-slot switches need no device sync.
  slot_ = s;
  last_slot_ = s;
  return true;
}

uint64_t DenseGpu::tap_hash_debug() {
  if (!impl_ || impl_->dev.empty()) return 0;
  Impl::Dev& D = impl_->dev[0];
  if (slot_ >= D.b_tap_s.size() || !D.b_tap_s[slot_] || !D.tap_bytes_s[slot_]) return 0;
  const size_t n = std::min<size_t>(D.tap_bytes_s[slot_], 4u*1024u*1024u);
  std::vector<uint8_t> h(n);
  AFF_HIP_CHECK(aff_set_device_force(D.id));
  AFF_HIP_CHECK(hipMemcpy(h.data(), D.b_tap_s[slot_], n, hipMemcpyDeviceToHost));
  uint64_t v = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) { v ^= h[i]; v *= 1099511628211ull; }
  return v;
}

bool DenseGpu::draft_kv(uint32_t layer, int32_t kv, int32_t kvnorm, uint32_t n, uint32_t pos0,
                        uint64_t hidden, uint32_t width, uint32_t n_rot, RopeDerived rope,
                        float eps) {
  if (!n || n > 128u || kv < 0 || (size_t)kv >= ent_.size() || kvnorm < 0) return false;
  if (!attn_ok_ || layer >= impl_->dev[0].a_raw_s[slot_].size()) return false;
  const bool wide = (n > kNarrowTok);
  if (wide && (!draft_seed_dm_in_by_ || b_cap_ < 128u)) return false;
  const uint32_t nb = wide ? batch_round(n) : kNarrowTok;
  if (width > b_u_cap_) return false;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    const Impl::Dev& D = impl_->dev[d];
    if (!D.vec[kvnorm] || !D.b_u) return false;
    if (wide) {
      const size_t by_write = (size_t)hidden * nb * sizeof(float);
      const size_t qtm_write =
          (D.b_u == reinterpret_cast<float*>(D.b_qtm)) ? ((size_t)width * nb * sizeof(float)) : 0u;
      if (!D.b_y || b_y_cap_ < hidden ||
          !loan_range_clear(D.b_y_loan_lo, D.b_y_loan_hi, D.b_y_reclaimed_hi, by_write) ||
          !loan_range_clear(D.b_qtm_loan_lo, D.b_qtm_loan_hi, D.b_qtm_reclaimed_hi, qtm_write)) {
        return false;
      }
    } else {
      if (!D.b_dm) return false;
      if (D.b_u == reinterpret_cast<float*>(D.b_qtm)) {
        D.check_qtm_loan_write("draft_kv(b_u)", d, D.b_u, (size_t)width * nb * sizeof(float));
      }
    }
  }
  b_nb_ = nb; b_live_ = n;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  const bool defer_bkvn = kv_fuse_batch_norm_enabled() && a_ring_ && width == a_width_ &&
                          n_rot == a_rot_ && width >= 256u && width <= 1024u &&
                          (width % 64u) == 0u && (n_rot % 2u) == 0u && n_rot <= width;
  if (!defer_bkvn && !ensure_b_kv(width)) { b_kvn_pending_ = false; return false; }
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    float* const dm_buf = wide ? D.b_y : D.b_dm;
    AFF_HIP_CHECK(aff_set_device(D.id));
    // Still the bf16 kernel, which dequants this E4M3 weight through an LDS LUT and so runs the
    // matrix core at half rate on operands that are already fp8. W8A8 here is flat on ms a cycle and
    // it MOVES THE EMITTED TEXT — acceptance rose sharply but the speculative output stopped
    // matching the non-speculative one, which it had matched exactly. A draft that changes what the
    // target emits is not drafting. Kept opt-in via AFF_DRAFT_KV_FP8_WMMA=1 for A/B testing.
    bool used_q8 = false;
    if (draft_kv_fp8_wmma_enabled() && q8_ok(kv, hidden)) {
      // PITFALL: dm_buf is overwritten per draft stage; clear D.q8_src so quant_act never reuses a stale stage's E4M3.
      D.q8_src = nullptr;
      D.clear_q8_tail();
      if (quant_act(d, dm_buf, (uint32_t)hidden)) {
        batch_gemm_ent_q8(d, kv, D.b_u, width, hidden);
        D.q8_src = nullptr;
        D.clear_q8_tail();
        used_q8 = true;
      }
    }
    if (!used_q8) batch_gemm_ent(d, kv, dm_buf, D.b_u, width, hidden);
    if (defer_bkvn) {
      b_kvn_src_[d] = D.b_u;
      b_kvn_w_[d] = D.vec[kvnorm];
    } else {
      batch_rms_norm_rope_hip(D.b_u, D.vec[kvnorm], D.b_kv, width, n_rot, pos0, rope, eps,
                              nb, D.stream);
    }
  }
  b_kvn_pending_ = defer_bkvn;
  b_kvn_eps_ = eps;
  b_kvn_pos0_ = pos0;
  b_kvn_nb_ = nb;
  b_kvn_rope_ = rope;
  return batch_kv_commit(layer, 0, n, pos0, width, n_rot);
}

// The draft's attention. Every query sees the same key set — see mqa_attend_batch_hip's header —
// so the window is computed once, on the host, out of positions rather than out of each query's.
bool DenseGpu::draft_attend(uint32_t layer, uint32_t n, uint32_t pos0, uint32_t win_lo,
                            float scale) {
  if (!attn_ok_ || layer >= impl_->dev[0].a_raw_s[slot_].size() || !b_nb_ || !n) return false;
  const uint32_t hi = pos0 + n - 1;
  if (win_lo > hi) return false;
  const uint32_t win = hi - win_lo + 1u;
  if (win > a_ring_) return false;                // the window may not lap its own ring
  static const bool draft_flash = [] {
    const char* df_env = std::getenv("AFF_DRAFT_FLASH");
    return !df_env || !*df_env || std::strcmp(df_env, "0") != 0;
  }();
  const bool use_flash =
      draft_flash && a_dt_ == KvDtype::FP8R && a_width_ == kFlashWidth && (a_hpr_ % 16u) == 0u;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (use_flash) {
      if (b_nb_ <= kNarrowTok && D.fsplit.o && a_hpr_ && D.fsplit.slots && D.fsplit.tok_cap) {
        D.check_by_loan_write("draft_attend(fsplit.o)", d, D.fsplit.o,
                              flash_split_bytes(D.fsplit.tok_cap, a_hpr_, D.fsplit.slots, nullptr));
      }
      const float* const q_sc =
          D.b_qtm_e4m3 ? b_qtm_qscales(D.b_qtm, a_hpr_, a_width_, b_nb_) : nullptr;
      const FlashSplit* const draft_sp =
          (D.fsplit.o && D.fsplit.ml && D.fsplit.slots >= 2u && n <= D.fsplit.tok_cap)
              ? &D.fsplit
              : nullptr;
      const uint32_t* const dyn_draft =
          (impl_->draft_graph_capturing && impl_->draft_graph_full_stage) ? D.b_draft_dyn_pos
                                                                          : nullptr;
      if (dyn_draft) {
        mqa_attend_flash_dynpos_hip(D.b_qtm, D.a_raw_s[slot_][layer], nullptr, nullptr, nullptr, 0u,
                                    D.a_sink[layer], D.b_htm, 0u, n, b_nb_, pos0, a_sliding_,
                                    a_ring_, a_maxcomp_, a_hpr_, scale, D.stream,
                                    /*q_bf16=*/!D.b_qtm_e4m3, draft_sp, 0u, nullptr, 0u, 0u, q_sc,
                                    win, win_lo % a_ring_, dyn_draft);
      } else {
        mqa_attend_flash_hip(D.b_qtm, D.a_raw_s[slot_][layer], nullptr, nullptr, nullptr, 0u,
                             D.a_sink[layer], D.b_htm, 0u, n, b_nb_, pos0, a_sliding_, a_ring_,
                             a_maxcomp_, a_hpr_, scale, D.stream, /*q_bf16=*/!D.b_qtm_e4m3,
                             draft_sp, 0u, nullptr, 0u, 0u, q_sc, win, win_lo % a_ring_);
      }
    } else {
      if (impl_->draft_graph_capturing && impl_->draft_graph_full_stage) return false;
      mqa_attend_batch_hip(a_dt_, D.b_qtm, D.a_raw_s[slot_][layer], nullptr, nullptr, nullptr,
                           D.a_sink[layer], D.b_htm, 0, n, b_nb_, pos0, a_sliding_, a_ring_, 0,
                           a_maxcomp_, a_hpr_, a_width_, a_rot_, scale, D.stream,
                           /*q_bf16=*/true, win, win_lo % a_ring_);
    }
  }
  ++st_.calls;
  return true;
}

// The draft's head epilogue: structurally hc_pre with the expansion deleted — see
// batch_hc_head_narrow_hip. `fn` is the [n_hc, n_hc*n_embd] head gate, Rep-split so both cards
// derive the same four gates. As host code this was five round trips and 640 KB across the bus in
// both directions per block, for three kernels over data that never had to leave.
// V4.1's head: no mixer, no GEMM. `b_pre` still holds what the last layer's FFN computed — nothing
// between that hc_pre and here writes it — so the epilogue reuses it and is otherwise the same
// kernel, in the same order, as the V4 path above.
bool DenseGpu::collapse_pre(int32_t nw, uint32_t n_embd, uint32_t n_hc, float hc_eps,
                            float rms_eps) {
  if (!b_nb_ || b_nb_ != kNarrowTok || n_hc > 8) return false;
  if (nw < 0 || (size_t)nw >= n_vec_) return false;
  const bool all_precollapsed =
      (b_nb_ == kNarrowTok) && shift_pre_ &&
      std::all_of(impl_->dev.begin(), impl_->dev.end(), [](const Impl::Dev& D) {
        return D.b_ar_precollapsed && D.b_ar_npart > 0u;
      });
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    const float* const pre_last = shift_pre_ ? D.b_pre_prev : D.b_pre;
    if (!D.b_hc || !pre_last || !D.b_cur || !D.b_norm || !D.b_hcp || !D.b_emb) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (all_precollapsed) {
      batch_hc_head_norm_only_hip(D.b_cur, D.vec[nw], D.b_norm, D.b_emb, D.b_hcp, n_embd, b_nb_,
                                  D.b_ar_npart, rms_eps, D.stream);
    } else {
      batch_hc_head_narrow_hip(D.b_hc, nullptr, nullptr, nullptr, D.vec[nw], D.b_cur, D.b_norm,
                               D.b_emb, D.b_hcp, n_embd, n_hc, b_nb_, hc_eps, rms_eps, D.stream,
                               pre_last);
    }
    D.b_ar_precollapsed = false;
    D.b_ar_npart = 0;
    D.q8_src = nullptr;
    D.clear_q8_tail();
    norm_q8_invalidate(D.id, D.b_norm);
  }
  b_norm_rows_ = n_embd;
  ++st_.calls;
  return true;
}

bool DenseGpu::draft_collapse(int32_t fn, int32_t sv, int32_t bv, int32_t nw, uint32_t n_embd,
                              uint32_t n_hc, float hc_eps, float rms_eps) {
  if (!b_nb_ || b_nb_ != kNarrowTok || n_hc > 8) return false;
  if (fn < 0 || (size_t)fn >= ent_.size() || sv < 0 || bv < 0 || nw < 0) return false;
  if ((size_t)sv >= n_vec_ || (size_t)bv >= n_vec_ || (size_t)nw >= n_vec_) return false;
  const Entry& F = ent_[fn];
  if (F.split != Split::Rep || F.rows != n_hc || F.cols != (uint64_t)n_embd * n_hc) return false;
  for (size_t d = 0; d < impl_->dev.size(); ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!D.b_hc || !D.b_mix || !D.b_cur || !D.b_norm || !D.b_hcp) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (!batch_gemm_bf16x_live_hip(F.quant, F.sh[d].data, F.sh[d].scales, D.b_hc, D.b_mix, n_hc,
                                   (uint32_t)((uint64_t)n_embd * n_hc), b_nb_, b_live_, D.stream))
      return false;
    // Both layouts, because the head takes whichever of its two kernels the shard allows: b_norm
    // dim-major for the WMMA GEMM, b_emb token-major for the multi-x matvec. The second is a store,
    // not a pass — see the note on hcn_norm_kernel.
    batch_hc_head_narrow_hip(D.b_hc, D.b_mix, D.vec[sv], D.vec[bv], D.vec[nw], D.b_cur, D.b_norm,
                             D.b_emb, D.b_hcp, n_embd, n_hc, b_nb_, hc_eps, rms_eps, D.stream,
                             nullptr);
    D.q8_src = nullptr;                               // b_norm is a different vector now
    D.clear_q8_tail();
    norm_q8_invalidate(D.id, D.b_norm);
  }
  b_norm_rows_ = n_embd;
  ++st_.calls;
  return true;
}

// The vocabulary head for the block, then the Markov correction, then the block's ids.
//
// The correction is what makes the block autoregressive without running the three stages again:
// token i's embedding biases position i's logits, and the argmax of that IS token i+1. So the five
// steps are serial by construction and each one needs its predecessor's winner back on the host —
// the vocabulary is split across the cards and only the host sees both bands.
bool DenseGpu::draft_head(int32_t h_head, uint64_t vocab, uint64_t n_embd, uint32_t n,
                          const float* x, int32_t h_w1, int32_t h_w2, uint32_t rank,
                          uint32_t first_id, uint32_t* ids, int32_t conf_cw, float* conf_out,
                          bool* conf_ok) {
  // x == nullptr means draft_collapse has already left the activation in b_norm, transposed, and
  // there is nothing to stage. That is the live path; the host form is kept because the reference
  // epilogue is what this was checked against.
  if (!n || n > kNarrowTok || !ids) return false;
  if (h_head < 0 || h_w1 < 0 || h_w2 < 0) return false;
  if ((size_t)h_head >= ent_.size() || (size_t)h_w1 >= ent_.size() ||
      (size_t)h_w2 >= ent_.size())
    return false;
  if (vocab > b_vocab_) return false;
  const Entry& H = ent_[h_head];
  const Entry& W1 = ent_[h_w1];
  const Entry& W2 = ent_[h_w2];
  if (H.split == Split::Col || H.cols != n_embd) return false;
  if (W1.split != Split::Rep || (W2.split != Split::Row && W2.split != Split::Rep)) return false;
  if (W1.cols != rank || W2.cols != rank || W1.quant != AFF_BF16 || W2.quant != AFF_BF16)
    return false;
  if (x) aff_invalidate_tls_device();
  const size_t R = impl_->dev.size();
  b_nb_ = kNarrowTok; b_live_ = n;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  uint64_t r0[kMaxRanks] = {0}, nr[kMaxRanks] = {0};
  // The multi-x matvec is bf16-only, needs the token-major activation draft_collapse leaves in
  // b_emb — so not when the caller staged its own — and is only the faster of the two kernels up to
  // kMvMultiXFast columns. The draft's block is B = 5, which is exactly the last width where it is.
  const bool mx = !x && H.quant == AFF_BF16 && n <= kMvMultiXFast;
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!D.b_head || !D.b_amx || !D.b_mbest) return false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (x) {
      AFF_HIP_CHECK(hipMemsetAsync(D.b_emb, 0, (size_t)n_embd * kNarrowTok * sizeof(float),
                                   D.stream));
      AFF_HIP_CHECK(hipMemcpyAsync(D.b_emb, x, (size_t)n * n_embd * sizeof(float),
                                   hipMemcpyHostToDevice, D.stream));
      batch_transpose_hip(D.b_emb, D.b_norm, (uint32_t)n_embd, kNarrowTok, 0, D.stream);
    }
    row_band(H.sh[d], vocab, &r0[d], &nr[d]);
    if (!nr[d]) continue;
    // THE MATVEC AND NOT THE GEMM, at this width and no wider. This is the largest single kernel in
    // the draft either way. The WMMA GEMM is held below the streaming ceiling by the LDS round trip
    // between the weight load and the accumulator, where the multi-x matvec reaches it — but only
    // while the activations it re-reads still fit in cache. kMvMultiXFast is where that stops, and
    // past it the matvec is much the worse of the two, so this does not generalise upward.
    //
    // `x` is token-major here, which is why draft_collapse writes both layouts, and so is `out`,
    // which is why markov_step and batch_argmax are told so.
    if (mx) {
      if (H.sh[d].w4_data && H.sh[d].w4_scales && (n_embd % 256) == 0) {
        const uint64_t off = r0[d] - H.sh[d].row0;
        if (!matvec_w4_multix_hip(H.sh[d].w4_data + off * (n_embd / 2),
                                  H.sh[d].w4_scales + off * (n_embd / 128), D.b_emb, D.b_head,
                                  (uint32_t)nr[d], (uint32_t)n_embd, n, (uint32_t)nr[d],
                                  /*out_token_major=*/1, D.stream))
          return false;
      } else if (!H.sh[d].data && H.sh[d].fp8_data && H.sh[d].fp8_scales && (n_embd % 256) == 0) {
        const uint64_t off = r0[d] - H.sh[d].row0;
        if (!launch_fp8_g128_head(static_cast<const uint8_t*>(H.sh[d].fp8_data) + off * n_embd,
                                  H.sh[d].fp8_scales + off * (n_embd / 128), D.b_emb, D.b_head,
                                  (uint32_t)nr[d], (uint32_t)n_embd, n, (uint32_t)nr[d],
                                  /*out_token_major=*/1, D.stream, /*out_bf16=*/false,
                                  H.sh[d].fp8_ps, /*is_draft=*/true))
          return false;
      } else if (!H.sh[d].data && H.sh[d].b12_sm && (n_embd % 256) == 0) {
        const uint64_t off = r0[d] - H.sh[d].row0;
        if (!matvec_bf16x12_multix_hip(
                H.sh[d].b12_sm + off * n_embd,
                H.sh[d].b12_exp4 + off * (n_embd / 2),
                H.sh[d].b12_mexp + off * (n_embd / 32),
                H.sh[d].b12_esc_off ? (H.sh[d].b12_esc_off + off) : nullptr,
                H.sh[d].b12_esc_col, H.sh[d].b12_esc_val, D.b_emb, D.b_head, (uint32_t)nr[d],
                (uint32_t)n_embd, n, (uint32_t)nr[d], /*out_token_major=*/1, D.stream))
          return false;
      } else {
        const MvJob j{shard_rows(H.sh[d], H.quant, r0[d] - H.sh[d].row0), nullptr, H.quant,
                      (uint32_t)nr[d], D.b_head, 1.0f};
        if (!matvec_multix_hip(&j, 1, D.b_emb, (uint32_t)n_embd, n, (uint32_t)n_embd, D.stream))
          return false;
      }
    } else if (!H.sh[d].data && H.sh[d].w4_data && H.sh[d].w4_scales && (n_embd % 256) == 0) {
      const uint64_t off = r0[d] - H.sh[d].row0;
      for (uint32_t t0 = 0; t0 < n; t0 += 8u) {
        const uint32_t chunk = std::min<uint32_t>(8u, n - t0);
        if (!matvec_w4_multix_hip(H.sh[d].w4_data + off * (n_embd / 2),
                                  H.sh[d].w4_scales + off * (n_embd / 128),
                                  D.b_emb + (size_t)t0 * n_embd, D.b_head + t0,
                                  (uint32_t)nr[d], (uint32_t)n_embd, chunk, kNarrowTok,
                                  /*out_token_major=*/0, D.stream))
          return false;
      }
    } else if (!H.sh[d].data && H.sh[d].fp8_data && H.sh[d].fp8_scales && (n_embd % 256) == 0) {
      const uint64_t off = r0[d] - H.sh[d].row0;
      if (!launch_fp8_g128_head(static_cast<const uint8_t*>(H.sh[d].fp8_data) + off * n_embd,
                                H.sh[d].fp8_scales + off * (n_embd / 128), D.b_emb, D.b_head,
                                (uint32_t)nr[d], (uint32_t)n_embd, n, kNarrowTok,
                                /*out_token_major=*/0, D.stream, /*out_bf16=*/false,
                                H.sh[d].fp8_ps, /*is_draft=*/true))
        return false;
    } else if (!H.sh[d].data && H.sh[d].b12_sm) {
      const uint64_t off = r0[d] - H.sh[d].row0;
      batch_gemm_bf16x12_hip(H.sh[d].b12_sm, H.sh[d].b12_exp4, H.sh[d].b12_mexp,
                             H.sh[d].b12_esc_off, H.sh[d].b12_esc_col, H.sh[d].b12_esc_val,
                             D.b_norm, D.b_head, (uint32_t)nr[d], (uint32_t)n_embd, kNarrowTok,
                             (uint32_t)off, D.stream);
    } else {
      batch_gemm_hip(H.quant, shard_rows(H.sh[d], H.quant, r0[d] - H.sh[d].row0),
                     shard_scales(H.sh[d], r0[d] - H.sh[d].row0), D.b_norm, D.b_head,
                     (uint32_t)nr[d], (uint32_t)n_embd, kNarrowTok, D.stream);
    }
  }
  // ---- THE CHAIN, ON THE CARDS -----------------------------------------------------------------
  //
  // Step i's winner is step i+1's input, so the five steps are serial. They used to be serial
  // THROUGH THE HOST — two stream drains a step, ten a block — because the winner was a launch
  // argument and a launch argument has to be a host value. It is now a device word, and the whole
  // chain is issued without the host learning any of it.
  //
  // The cross-card exchange is eight bytes a peer. Each card's step leaves its band's packed (value,
  // absolute row) maximum in `b_mbest`; each card then copies every OTHER card's key over the peer
  // link and takes the largest, which is the same "higher value, then lower id" comparison the host
  // used to run. Every card does it, on its own copy, so none is the authority and no second
  // crossing is needed to tell the losers what won — and `max` is associative, so the fold lands on
  // the same winner whatever order a card visits its peers in.
  //
  // Ordering is events, not waits: a card records after its step and the others' streams wait on
  // that record. `hipStreamWaitEvent` blocks the STREAM, never the thread issuing it.
  // Note (AFF_DSPARK_LOCAL_MARKOV): `output` (H) and `mtp_markov_w2` (W2) are both Split::Row
  // across ranks, and `draft_head` runs outside `draft_graphs` capture; running Markov locally on
  // GPU0 alone would require replicating `mtp_markov_w2` (+33-66 MiB/card, displacing resident
  // experts) and P2P-gathering ~2.5 MiB of `b_head` logits while halving W2 read bandwidth, whereas
  // `markov_combine_p2p_hip` exchanges only 8 bytes per step in parallel across both GPUs.
  size_t active_ranks[kMaxRanks] = {};
  size_t n_active = 0;
  for (size_t d = 0; d < R; ++d) {
    if (!nr[d]) continue;
    if (W2.split == Split::Row &&
        (r0[d] < W2.sh[d].row0 || r0[d] + nr[d] > W2.sh[d].row0 + W2.sh[d].nrows))
      return false;
    active_ranks[n_active++] = d;
  }
  bool have_p2p_fg = (n_active > 1u) && markov_p2p_spin_enabled();
  for (size_t ai = 0; ai < n_active && have_p2p_fg; ++ai) {
    const Impl::Dev& D = impl_->dev[active_ranks[ai]];
    if (!D.b_mk_fg || !D.b_mk_flag) have_p2p_fg = false;
  }
  const bool want_prune = markov_exact_prune_enabled() && rank <= 1024u;
  bool use_prune[kMaxRanks] = {};
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (!D.b_ids || !D.b_mpeer) return false;
    if (want_prune && nr[d]) {
      AFF_HIP_CHECK(aff_set_device(D.id));
      const uint64_t w2_rel_row = (W2.split == Split::Row) ? (r0[d] - W2.sh[d].row0) : r0[d];
      const bool fp8_w2 = !W2.sh[d].data && W2.sh[d].fp8_data && W2.sh[d].fp8_scales;
      const bool shape_ok = fp8_w2 ? ((rank % 128u) == 0u) : ((rank % 256u) == 0u);
      const void* const w2_src =
          fp8_w2 ? (const void*)(static_cast<const uint8_t*>(W2.sh[d].fp8_data) + w2_rel_row * rank)
                 : (const void*)((const uint16_t*)W2.sh[d].data + w2_rel_row * rank);
      if (shape_ok && w2_src) {
        if (!D.mk_w2_norm || D.mk_w2_src != w2_src || D.mk_w2_rows != (uint32_t)nr[d] ||
            D.mk_w2_rank != rank) {
          const bool need_alloc = !D.mk_w2_norm || (uint32_t)nr[d] > D.mk_w2_norm_cap;
          if (need_alloc) {
            if (D.mk_w2_norm && !runtime_slab_owns(D, D.mk_w2_norm)) (void)hipFree(D.mk_w2_norm);
            D.mk_w2_norm = nullptr;
            D.mk_w2_norm_cap = 0;
            if (hipMalloc(&D.mk_w2_norm, (size_t)nr[d] * sizeof(float)) == hipSuccess) {
              D.mk_w2_norm_cap = (uint32_t)nr[d];
            } else {
              D.mk_w2_norm = nullptr;
            }
          }
          if (D.mk_w2_norm) {
            if (fp8_w2) {
              markov_w2_norm_fp8_g128_hip(static_cast<const uint8_t*>(w2_src),
                                          W2.sh[d].fp8_scales + w2_rel_row * (rank / 128u),
                                          D.mk_w2_norm, (uint32_t)nr[d], rank, D.stream);
            } else {
              markov_w2_norm_bf16_hip(static_cast<const uint16_t*>(w2_src), D.mk_w2_norm,
                                      (uint32_t)nr[d], rank, D.stream);
            }
            D.mk_w2_src = w2_src;
            D.mk_w2_rows = (uint32_t)nr[d];
            D.mk_w2_rank = rank;
          } else {
            D.mk_w2_src = nullptr;
            D.mk_w2_rows = 0;
            D.mk_w2_rank = 0;
          }
        }
        if (D.mk_w2_norm) {
          batch_argmax_hip(D.b_head, D.b_amx, (uint32_t)nr[d], kNarrowTok, n, (uint32_t)r0[d],
                           D.stream, mx ? 1 : 0);
          use_prune[d] = true;
        }
      }
    }
  }
  const bool stage_w1 = markov_w1_stage_enabled() && W1.uva_host != nullptr && rank <= 1024u;
  bool dev_stage_ok = stage_w1;
  for (size_t ai = 0; ai < n_active && dev_stage_ok; ++ai) {
    const Impl::Dev& D = impl_->dev[active_ranks[ai]];
    if (!D.b_mw1_row || rank > D.b_mw1_cap) dev_stage_ok = false;
  }
  const bool markov_zero_fused = AFF_CACHED_ENV_BOOL(markov_zero_fused, []() {
    const char* s = std::getenv("AFF_MARKOV_ZERO_FUSED");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
  const bool fuse_zero_1c = !have_p2p_fg && (n_active == 1u) && markov_zero_fused;
  for (uint32_t i = 0; i < n; ++i) {
    const int use_first_id = (i == 0u) ? 1 : 0;
    for (size_t ai = 0; ai < n_active; ++ai) {
      const size_t d = active_ranks[ai];
      Impl::Dev& D = impl_->dev[d];
      AFF_HIP_CHECK(aff_set_device(D.id));
      if (dev_stage_ok && (i == 0u || !have_p2p_fg)) {
        markov_stage_w1_row_hip((const uint16_t*)W1.sh[d].data, D.b_ids, D.b_mw1_row, rank, i,
                                first_id, use_first_id, D.stream);
      }
      const uint16_t* const w1_ptr = dev_stage_ok ? D.b_mw1_row : (const uint16_t*)W1.sh[d].data;
      const uint32_t step_first_id = dev_stage_ok ? 0u : first_id;
      const int step_use_first = dev_stage_ok ? 1 : use_first_id;
      uint64_t* const best_ptr = have_p2p_fg ? (D.b_mbest + i) : D.b_mbest;
      const bool reset_best = !have_p2p_fg && !fuse_zero_1c;
      const uint64_t w2_rel_row = (W2.split == Split::Row) ? (r0[d] - W2.sh[d].row0) : r0[d];
      if (!W2.sh[d].data && W2.sh[d].fp8_data && W2.sh[d].fp8_scales) {
        if (use_prune[d]) {
          markov_step_pruned_fp8_g128_first_hip(
              w1_ptr,
              static_cast<const uint8_t*>(W2.sh[d].fp8_data) + w2_rel_row * rank,
              W2.sh[d].fp8_scales + w2_rel_row * (rank / 128u), D.mk_w2_norm, D.b_ids, D.b_head,
              D.b_amx, best_ptr, (uint32_t)nr[d], (uint32_t)r0[d], rank, kNarrowTok, i,
              step_first_id, step_use_first, D.stream, mx ? 1 : 0, reset_best);
        } else {
          markov_step_fp8_g128_first_hip(
              w1_ptr,
              static_cast<const uint8_t*>(W2.sh[d].fp8_data) + w2_rel_row * rank,
              W2.sh[d].fp8_scales + w2_rel_row * (rank / 128u), D.b_ids, D.b_head, best_ptr,
              (uint32_t)nr[d], (uint32_t)r0[d], rank, kNarrowTok, i, step_first_id,
              step_use_first, D.stream, mx ? 1 : 0, reset_best);
        }
      } else {
        if (use_prune[d]) {
          markov_step_pruned_first_hip(w1_ptr,
                                       (const uint16_t*)W2.sh[d].data + w2_rel_row * rank,
                                       D.mk_w2_norm, D.b_ids, D.b_head, D.b_amx, best_ptr,
                                       (uint32_t)nr[d], (uint32_t)r0[d], rank, kNarrowTok, i,
                                       step_first_id, step_use_first, D.stream, mx ? 1 : 0,
                                       reset_best);
        } else {
          markov_step_first_hip(w1_ptr,
                                (const uint16_t*)W2.sh[d].data + w2_rel_row * rank, D.b_ids,
                                D.b_head, best_ptr, (uint32_t)nr[d], (uint32_t)r0[d], rank,
                                kNarrowTok, i, step_first_id, step_use_first, D.stream,
                                mx ? 1 : 0, reset_best, /*w2_sharded=*/1);
        }
      }
      if (!have_p2p_fg && n_active > 1u) AFF_HIP_CHECK(hipEventRecord(D.ev_mk[i], D.stream));
    }
    if (have_p2p_fg) {
      const uint32_t tag = ++impl_->mk_seq;
      const uint32_t slot = tag % (2u * kNarrowTok);
      const size_t peer_stride = kMaxRanks - 1u;
      for (size_t ai = n_active; ai-- > 0;) {
        const size_t d = active_ranks[ai];
        Impl::Dev& D = impl_->dev[d];
        AFF_HIP_CHECK(aff_set_device(D.id));
        const bool last_step = (i + 1u == n);
        const bool is_head_rank = (ai == 0u);
        MarkovP2PTargets targets{};
        uint32_t push_n = 0u;
        if (!last_step || !is_head_rank) {
          for (size_t ao = 0; ao < n_active; ++ao) {
            if (ao == ai) continue;
            if (last_step && ao != 0u) continue;
            const size_t o = active_ranks[ao];
            Impl::Dev& P = impl_->dev[o];
            const size_t peer_slot_in_o = (ai < ao) ? ai : (ai - 1u);
            targets.fg[push_n] = P.b_mk_fg + (size_t)slot * peer_stride + peer_slot_in_o;
            targets.flag[push_n] = P.b_mk_flag + (size_t)slot * peer_stride + peer_slot_in_o;
            ++push_n;
          }
        }
        const bool skip_wait = last_step && !is_head_rank;
        const uint32_t wait_n = skip_wait ? 0u : (uint32_t)(n_active - 1u);
        const uint16_t* const next_w1 =
            (dev_stage_ok && !last_step) ? (const uint16_t*)W1.sh[d].data : nullptr;
        uint16_t* const next_w1_stage = (dev_stage_ok && !last_step) ? D.b_mw1_row : nullptr;
        const uint32_t next_w1_rank = (dev_stage_ok && !last_step) ? rank : 0u;
        markov_combine_p2p_first_hip(
            D.b_mbest + i, targets, D.b_mk_fg + (size_t)slot * peer_stride,
            D.b_mk_flag + (size_t)slot * peer_stride, D.b_ids, i, tag, push_n, wait_n, !skip_wait,
            /*clear_own=*/true, first_id, /*write_first=*/(!skip_wait && i == 0u), D.stream,
            next_w1, next_w1_stage, next_w1_rank);
      }
    } else {
      for (size_t ai = n_active; ai-- > 0;) {
        if (i + 1u == n && ai != 0u) continue;
        const size_t d = active_ranks[ai];
        Impl::Dev& D = impl_->dev[d];
        AFF_HIP_CHECK(aff_set_device(D.id));
        uint32_t staged = 0;
        for (size_t ao = 0; ao < n_active; ++ao) {
          if (ao == ai) continue;
          Impl::Dev& P = impl_->dev[active_ranks[ao]];
          AFF_HIP_CHECK(hipStreamWaitEvent(D.stream, P.ev_mk[i], 0));
          AFF_HIP_CHECK(hipMemcpyPeerAsync(D.b_mpeer + staged, D.id, P.b_mbest, P.id,
                                           sizeof(uint64_t), D.stream));
          ++staged;
        }
        markov_combine_first_hip(D.b_mbest, D.b_mpeer, staged, D.b_ids, i, first_id,
                                 /*write_first=*/(i == 0u), D.stream, /*clear_own=*/fuse_zero_1c);
      }
    }
  }
  // ONE readback for the whole block (ids + optional DSpark confidence together in 1 D2H blit).
  // `b_ids[0]` is the input token, so the block's proposals are the n words after it.
  const size_t head_r = n_active ? active_ranks[0] : 0u;
  bool do_conf = conf_out != nullptr && conf_cw >= 0 && (size_t)conf_cw < n_vec_ &&
                 W1.quant == AFF_BF16 && W1.cols == rank;
  {
    Impl::Dev& D = impl_->dev[head_r];
    if (do_conf && (!D.b_conf || !D.b_cur || !D.b_ids || !D.h_conf)) do_conf = false;
    AFF_HIP_CHECK(aff_set_device(D.id));
    if (do_conf) {
      dspark_confidence_hip(D.vec[conf_cw], (const uint16_t*)W1.sh[head_r].data, D.b_cur, D.b_ids,
                            D.b_conf, n, (uint32_t)n_embd, rank, kNarrowTok, D.stream);
      AFF_HIP_CHECK(hipMemcpyAsync(D.h_ids + 1u, D.b_ids + 1u,
                                   (size_t)(kNarrowTok + 3u + n) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, D.stream));
    } else {
      AFF_HIP_CHECK(hipMemcpyAsync(D.h_ids + 1u, D.b_ids + 1u, (size_t)n * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, D.stream));
    }
    AFF_DRAIN_AT(D, aff::BlockSite::DraftHead);
    std::memcpy(ids, D.h_ids + 1u, (size_t)n * sizeof(uint32_t));
    if (do_conf) std::memcpy(conf_out, D.h_conf, (size_t)n * sizeof(float));
  }
  if (conf_ok) *conf_ok = do_conf;
  ++st_.calls;
  return true;
}

bool DenseGpu::draft_confidence(int32_t cw, int32_t h_w1, uint32_t n_embd, uint32_t rank,
                                uint32_t n, float* out_host) {
  if (!out_host || !n || n > kNarrowTok) return false;
  if (cw < 0 || (size_t)cw >= n_vec_) return false;
  if (h_w1 < 0 || (size_t)h_w1 >= ent_.size()) return false;
  const Entry& W1 = ent_[h_w1];
  if (W1.split != Split::Rep || W1.quant != AFF_BF16 || W1.cols != rank) return false;
  // One card computes the whole block: the collapsed hidden and the Markov table are both
  // replicated, so the score does not depend on which card runs it. Card 0 because it owns the
  // single readback the head already uses.
  Impl::Dev& D = impl_->dev[0];
  if (!D.b_conf || !D.b_cur || !D.b_ids || !D.h_conf) return false;
  AFF_HIP_CHECK(aff_set_device(D.id));
  dspark_confidence_hip(D.vec[cw], (const uint16_t*)W1.sh[0].data, D.b_cur, D.b_ids, D.b_conf,
                        n, n_embd, rank, kNarrowTok, D.stream);
  AFF_HIP_CHECK(hipMemcpyAsync(D.h_conf, D.b_conf, (size_t)n * sizeof(float),
                               hipMemcpyDeviceToHost, D.stream));
  AFF_DRAIN_AT(D, aff::BlockSite::DraftHead);
  std::memcpy(out_host, D.h_conf, (size_t)n * sizeof(float));
  ++st_.calls;
  return true;
}

bool DenseGpu::batch_slice_tail(uint32_t off, uint32_t keep, uint32_t n_embd, uint32_t n_hc,
                                uint32_t n_head, uint32_t width, uint32_t qr_dim, bool skip_q) {
  if (!impl_ || !b_nb_ || !keep || off + keep > b_live_) return false;
  const uint32_t old_nb = b_nb_;
  const uint32_t new_nb = batch_round(keep);
  if (new_nb > old_nb || new_nb > b_cap_) return false;
  const size_t R = impl_->dev.size();
  const uint32_t nh_r = (n_head && R) ? (n_head / (uint32_t)R) : 0u;
  const uint32_t band_rows = std::max<uint32_t>(1u, b_y_cap_);
  if (!ensure_by(std::min<uint32_t>(std::max<uint32_t>(n_embd, 1u), band_rows))) return false;
  const size_t stg_bytes = (size_t)b_y_cap_ * b_cap_ * sizeof(float);

  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    AFF_HIP_CHECK(aff_set_device(D.id));
    hipStream_t st = D.stream;
    auto pack_rows_to = [&](auto* src_buf, auto* dst_buf, uint32_t total_rows) {
      using T = std::remove_pointer_t<decltype(src_buf)>;
      if (!src_buf || !dst_buf || !total_rows) return;
      T* const stg = reinterpret_cast<T*>(D.b_y);
      const dim3 block(256);
      const uint32_t gx = (new_nb + 255u) / 256u;
      for (uint32_t r0 = 0; r0 < total_rows; r0 += band_rows) {
        const uint32_t cnt = std::min(band_rows, total_rows - r0);
        hipLaunchKernelGGL((slice_tail_pack_kernel<T>), dim3(gx, cnt), block, 0, st,
                           src_buf + (size_t)r0 * old_nb, stg, cnt, old_nb, new_nb, off, keep);
        AFF_HIP_LAUNCH_CHECK();
        AFF_HIP_CHECK(hipMemcpyAsync(dst_buf + (size_t)r0 * new_nb, stg,
                                     (size_t)cnt * new_nb * sizeof(T), hipMemcpyDeviceToDevice, st));
      }
    };
    pack_rows_to(D.b_hc, D.b_hc, n_hc * n_embd);
    pack_rows_to(D.b_pre_prev, D.b_pre_prev, n_hc);
    pack_rows_to(D.b_pre, D.b_pre, n_hc);
    pack_rows_to(D.b_post, D.b_post, n_hc);
    pack_rows_to(D.b_comb, D.b_comb, n_hc * n_hc);
    pack_rows_to(D.b_norm, D.b_norm, n_embd);
    if (!skip_q) {
      if (D.b_qr && qr_dim) {
        const uint32_t qr_rows = std::min(qr_dim, b_qr_cap_);
        const bool qr_in_blk =
            D.b_g && D.b_g == D.b_block && D.b_qr == D.b_block + (size_t)2048u * old_nb;
        float* const qr_dst = qr_in_blk ? (D.b_block + (size_t)2048u * new_nb) : D.b_qr;
        pack_rows_to(D.b_qr, qr_dst, qr_rows);
        D.b_qr = qr_dst;
      }
      pack_rows_to(D.b_q, D.b_q, nh_r * width);
      pack_rows_to(D.b_hinv, D.b_hinv, nh_r);
      if (D.b_qtm && nh_r && width) {
        const size_t nq_r = (size_t)nh_r * width;
        const size_t elem_b = D.b_qtm_e4m3 ? sizeof(uint8_t) : sizeof(uint16_t);
        const size_t live_b = (size_t)keep * nq_r * elem_b;
        uint8_t* const qtm8 = reinterpret_cast<uint8_t*>(D.b_qtm);
        if (off > 0u) {
          const size_t src_off = (size_t)off * nq_r * elem_b;
          for (size_t done = 0; done < live_b; done += stg_bytes) {
            const size_t chunk = std::min(stg_bytes, live_b - done);
            AFF_HIP_CHECK(hipMemcpyAsync(D.b_y, qtm8 + src_off + done, chunk,
                                         hipMemcpyDeviceToDevice, st));
            AFF_HIP_CHECK(hipMemcpyAsync(qtm8 + done, D.b_y, chunk, hipMemcpyDeviceToDevice, st));
          }
        }
        if (new_nb > keep) {
          AFF_HIP_CHECK(
              hipMemsetAsync(qtm8 + live_b, 0, (size_t)(new_nb - keep) * nq_r * elem_b, st));
        }
        if (D.b_qtm_e4m3) {
          // dst_qs is token-major [nb, nh_r] floats (batch_head_rope_q8_tr_kernel: wtok * n_head + h).
          const uint8_t* const sc_src =
              reinterpret_cast<const uint8_t*>(b_qtm_qscales(D.b_qtm, nh_r, width, old_nb));
          uint8_t* const sc_dst =
              reinterpret_cast<uint8_t*>(b_qtm_qscales(D.b_qtm, nh_r, width, new_nb));
          const size_t qs_live_b = (size_t)keep * nh_r * sizeof(float);
          const size_t qs_src_off = (size_t)off * nh_r * sizeof(float);
          if (sc_dst != sc_src || qs_src_off != 0u) {
            for (size_t done = 0; done < qs_live_b; done += stg_bytes) {
              const size_t chunk = std::min(stg_bytes, qs_live_b - done);
              AFF_HIP_CHECK(hipMemcpyAsync(D.b_y, sc_src + qs_src_off + done, chunk,
                                           hipMemcpyDeviceToDevice, st));
              AFF_HIP_CHECK(
                  hipMemcpyAsync(sc_dst + done, D.b_y, chunk, hipMemcpyDeviceToDevice, st));
            }
          }
          if (new_nb > keep) {
            AFF_HIP_CHECK(hipMemsetAsync(sc_dst + qs_live_b, 0,
                                         (size_t)(new_nb - keep) * nh_r * sizeof(float), st));
          }
        }
      }
    } else {
      D.b_qtm_e4m3 = false;
    }
    D.q8_src = nullptr;
    D.clear_q8_tail();
    norm_q8_invalidate(D.id, D.b_norm);
  }
  b_live_ = keep;
  b_nb_ = new_nb;
  for (auto& D : impl_->dev) D.hot_sync = (b_live_ <= 16u && b_nb_ <= 16u);
  b_pos0_ += off;
  b_kvn_pending_ = false;
  b_kvn_nb_ = 0;
  draft_seed_dm_in_by_ = false;
  b_ar_pending_ = 0;
  pending_pf0_ = -1;
  pending_pf1_ = -1;
  b_idx_layer_[slot_] = -1;
  b_cand_src_[slot_] = -1;
  b_cand_bypassed_[slot_] = false;
  return true;
}

bool DenseGpu::slice_tail_cb(void* ctx, uint32_t off, uint32_t keep, uint32_t n_embd,
                             uint32_t n_hc, uint32_t n_head, uint32_t width, uint32_t qr_dim) {
  return static_cast<DenseGpu*>(ctx)->batch_slice_tail(off, keep, n_embd, n_hc, n_head, width,
                                                       qr_dim);
}

Model::BatchOps DenseGpu::batch_ops() {
  Model::BatchOps o;
  o.ctx = this;
  o.cap = [](void* c) { return static_cast<DenseGpu*>(c)->b_cap_; };
  o.begin = [](void* c, uint32_t nl, uint32_t p0, const float* e, uint32_t ne, uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_begin(nl, p0, e, ne, nh);
  };
  o.begin_bf16 = [](void* c, uint32_t nl, uint32_t p0, const uint16_t* e, uint32_t ne,
                    uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_begin_bf16(nl, p0, e, ne, nh);
  };
  o.begin_draft_bf16 = [](void* c, uint32_t nl, uint32_t p0, const uint16_t* r0,
                          const uint16_t* nw, uint32_t nt, uint32_t ne, uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_begin_draft_bf16(nl, p0, r0, nw, nt, ne, nh);
  };
  o.hc_pre = [](void* c, int32_t fn, int32_t sv, int32_t bv, int32_t nw, uint32_t ne, uint32_t nh,
                uint32_t it, float he, float re, float* n) {
    return static_cast<DenseGpu*>(c)->batch_hc_pre(fn, sv, bv, nw, ne, nh, it, he, re, n);
  };
  o.attn_qkv = [](void* c, int32_t qa, int32_t qb, int32_t qn, int32_t kv, int32_t kvn,
                  uint64_t hid, uint64_t qr, uint32_t nh, uint32_t w, uint32_t nr, RopeDerived rp,
                  float eps, float* qo, bool allow_q_e4m3) {
    return static_cast<DenseGpu*>(c)->batch_attn_qkv(qa, qb, qn, kv, kvn, hid, qr, nh, w, nr, rp,
                                                     eps, qo, allow_q_e4m3);
  };
  o.mv_host = [](void* c, int src, const int32_t* h, const uint64_t* r, uint64_t cols, uint32_t n,
                 float* const* y) {
    return static_cast<DenseGpu*>(c)->batch_mv_host(src, h, r, cols, n, y);
  };
  o.head_sample = [](void* c, int32_t h, uint64_t vocab, uint64_t ne, uint32_t n, const float* x,
                     const uint32_t* q, const float* u, float t, float tp, uint32_t tk, float mp,
                     const uint32_t* pen, uint32_t n_pen, float rp, const uint32_t* dry,
                     uint32_t n_dry, float dry_delta, Model::PosDraw* out) {
    return static_cast<DenseGpu*>(c)->batch_head_sample(h, vocab, ne, n, x, q, u, t, tp, tk, mp,
                                                        pen, n_pen, rp, dry, n_dry, dry_delta, out);
  };
  o.hc_tap = [](void* c, uint32_t slot, uint32_t nt, uint32_t blo, uint32_t nk, uint32_t r0,
                uint32_t rc, uint32_t ne, uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_hc_tap(slot, nt, blo, nk, r0, rc, ne, nh);
  };
  o.hc_post_tap = [](void* c, bool hc, uint32_t slot, uint32_t nt, uint32_t blo, uint32_t nk,
                     uint32_t r0, uint32_t rc, uint32_t ne, uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_hc_post_tap(hc, slot, nt, blo, nk, r0, rc, ne, nh);
  };
  o.head = [](void* c, int32_t h, uint64_t v, uint64_t ne, uint32_t n, const float* x,
              uint32_t* ids) {
    return static_cast<DenseGpu*>(c)->batch_head(h, v, ne, n, x, ids);
  };
  o.draft_proj = [](void* c, int32_t h, int32_t nw, uint64_t r, uint64_t co, uint32_t n,
                    uint32_t row0, float eps) {
    return static_cast<DenseGpu*>(c)->draft_proj(h, nw, r, co, n, row0, eps);
  };
  o.draft_kv = [](void* c, uint32_t l, int32_t kv, int32_t kvn, uint32_t n, uint32_t p0,
                  uint64_t hid, uint32_t w, uint32_t nr, RopeDerived rp, float eps) {
    return static_cast<DenseGpu*>(c)->draft_kv(l, kv, kvn, n, p0, hid, w, nr, rp, eps);
  };
  o.draft_attend = [](void* c, uint32_t l, uint32_t n, uint32_t p0, uint32_t lo, float sc) {
    return static_cast<DenseGpu*>(c)->draft_attend(l, n, p0, lo, sc);
  };
  // The target's block epilogue IS the draft's: same three kernels, different handles.
  o.collapse = [](void* c, int32_t fn, int32_t sv, int32_t bv, int32_t nw, uint32_t ne,
                  uint32_t nh, float he, float re) {
    return static_cast<DenseGpu*>(c)->draft_collapse(fn, sv, bv, nw, ne, nh, he, re);
  };
  o.collapse_pre = [](void* c, int32_t nw, uint32_t ne, uint32_t nh, float he, float re) {
    return static_cast<DenseGpu*>(c)->collapse_pre(nw, ne, nh, he, re);
  };
  o.draft_collapse = [](void* c, int32_t fn, int32_t sv, int32_t bv, int32_t nw, uint32_t ne,
                        uint32_t nh, float he, float re) {
    return static_cast<DenseGpu*>(c)->draft_collapse(fn, sv, bv, nw, ne, nh, he, re);
  };
  o.draft_head = [](void* c, int32_t h, uint64_t v, uint64_t ne, uint32_t n, const float* x,
                    int32_t w1, int32_t w2, uint32_t rk, uint32_t fid, uint32_t* ids) {
    return static_cast<DenseGpu*>(c)->draft_head(h, v, ne, n, x, w1, w2, rk, fid, ids);
  };
  o.draft_head_conf = [](void* c, int32_t h, uint64_t v, uint64_t ne, uint32_t n, const float* x,
                         int32_t w1, int32_t w2, uint32_t rk, uint32_t fid, uint32_t* ids,
                         int32_t ccw, float* cout, bool* cok) {
    return static_cast<DenseGpu*>(c)->draft_head(h, v, ne, n, x, w1, w2, rk, fid, ids, ccw, cout,
                                                 cok);
  };
  o.draft_confidence = [](void* c, int32_t cw, int32_t w1, uint32_t ne, uint32_t rk, uint32_t n,
                          float* out) {
    return static_cast<DenseGpu*>(c)->draft_confidence(cw, w1, ne, rk, n, out);
  };
  o.kv_commit = [](void* c, uint32_t l, uint32_t b0, uint32_t n, uint32_t p0, uint32_t w,
                   uint32_t nr) {
    return static_cast<DenseGpu*>(c)->batch_kv_commit(l, b0, n, p0, w, nr);
  };
  o.compress = [](void* c, const Model::CompressArgs& a) {
    return static_cast<DenseGpu*>(c)->batch_compress(a);
  };
  o.compress_reset = [](void* c) { return static_cast<DenseGpu*>(c)->compress_reset(); };
  o.indexer_q = [](void* c, int32_t h, uint64_t r, uint64_t cols, uint32_t nh, uint32_t dim,
                   int32_t hp, uint64_t ne, float sc) {
    return static_cast<DenseGpu*>(c)->batch_indexer_q(h, r, cols, nh, dim, hp, ne, sc);
  };
  o.indexer = [](void* c, const Model::IndexArgs& a) {
    return static_cast<DenseGpu*>(c)->batch_indexer(a);
  };
  o.engram = [](void* c, int32_t w, int32_t qk, const float* r, uint32_t n, uint32_t in,
                uint32_t ne, uint32_t nh, float eps) {
    return static_cast<DenseGpu*>(c)->engram(w, qk, r, n, in, ne, nh, eps, /*batched=*/true);
  };
  o.engram_mxfp8 = [](void* c, int32_t w, int32_t qk, const uint8_t* r, uint32_t n, uint32_t in,
                      uint32_t ne, uint32_t nh, float eps) {
    return static_cast<DenseGpu*>(c)->engram_mxfp8(w, qk, r, n, in, ne, nh, eps,
                                                   /*batched=*/true);
  };
  o.attend = [](void* c, uint32_t l, uint32_t b0, uint32_t n, uint32_t p0, const uint8_t* a,
                uint32_t ms, const uint32_t* nc, float s, uint32_t rf) {
    return static_cast<DenseGpu*>(c)->batch_attend(l, b0, n, p0, a, ms, nc, s, rf);
  };
  o.norm_fetch = [](void* c, float* n) { return static_cast<DenseGpu*>(c)->batch_norm_fetch(n); };
  o.router_topk = [](void* c, int32_t h, uint32_t ne, uint64_t nd, uint32_t k, const float* bias,
                     const uint8_t* res, int np, float rs, uint32_t* sel, float* wt, uint32_t* n) {
    return static_cast<DenseGpu*>(c)->batch_router_topk(h, ne, nd, k, bias, res, np, rs, sel, wt, n);
  };
  o.attn_out = [](void* c, int32_t wa, int32_t wb, uint32_t nh, uint32_t w, uint32_t nr,
                  RopeDerived rp, uint32_t ng, uint64_t rk, uint64_t hid) {
    return static_cast<DenseGpu*>(c)->batch_attn_out(wa, wb, nh, w, nr, rp, ng, rk, hid);
  };
  o.prefetch_hint = [](void* c, int32_t h0, int32_t h1) {
    static_cast<DenseGpu*>(c)->batch_prefetch_hint(h0, h1);
  };
  o.hc_post = [](void* c, bool hc, uint32_t ne, uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_hc_post(hc, ne, nh);
  };
  o.router = [](void* c, int32_t h, uint32_t nx, uint64_t ne, float* lg) {
    return static_cast<DenseGpu*>(c)->batch_router(h, nx, ne, lg);
  };
  o.shexp = [](void* c, int32_t g, int32_t u, int32_t d, uint64_t hid, uint64_t it, float lim) {
    return static_cast<DenseGpu*>(c)->batch_shexp(g, u, d, hid, it, lim);
  };
  o.block_add = [](void* c, const float* s, uint32_t ne) {
    return static_cast<DenseGpu*>(c)->batch_block_add(s, ne);
  };
  o.block_reduce = [](void* c, uint32_t ne) {
    return static_cast<DenseGpu*>(c)->batch_block_reduce(ne);
  };
  o.hc_read = [](void* c, uint32_t b, float* d, uint32_t ne, uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_hc_read(b, d, ne, nh);
  };
  o.hc_read_pre = [](void* c, uint32_t b, float* d, uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_hc_read_pre(b, d, nh);
  };
  o.router_hash = [](void* c, int32_t h, uint32_t ne, uint64_t nd, uint32_t k, const uint32_t* sel,
                     const uint32_t* nsel, int np, float rs, float* wt) {
    return static_cast<DenseGpu*>(c)->batch_router_hash(h, ne, nd, k, sel, nsel, np, rs, wt);
  };
  o.slice_tail = slice_tail_cb;
  o.draft_graph_begin = [](void* c, uint32_t B, uint32_t stage, bool with_collapse) {
    return static_cast<DenseGpu*>(c)->draft_graph_begin(B, stage, with_collapse);
  };
  o.draft_graph_end = [](void* c, uint32_t B, uint32_t stage, bool with_collapse, bool body_ok) {
    return static_cast<DenseGpu*>(c)->draft_graph_end(B, stage, with_collapse, body_ok);
  };
  o.begin_ids_uva = [](void* c, uint32_t nl, uint32_t p0, const uint32_t* ids, uint32_t ne,
                       uint32_t nh) {
    return static_cast<DenseGpu*>(c)->batch_begin_ids_uva(nl, p0, ids, ne, nh);
  };
  o.attn_kv_tail = [](void* c, int32_t kv, int32_t kvn, uint32_t ts, uint32_t tc, uint64_t hid,
                      uint32_t w, uint32_t nr, RopeDerived rp, float eps) {
    return static_cast<DenseGpu*>(c)->batch_attn_kv_tail(kv, kvn, ts, tc, hid, w, nr, rp, eps);
  };
  o.attn_q_only = [](void* c, int32_t qa, int32_t qb, int32_t qn, uint64_t hid, uint64_t qr,
                     uint32_t nh, uint32_t w, uint32_t nr, RopeDerived rp, float eps,
                     bool allow_q_e4m3) {
    return static_cast<DenseGpu*>(c)->batch_attn_q_only(qa, qb, qn, hid, qr, nh, w, nr, rp, eps,
                                                        allow_q_e4m3);
  };
  o.slice_tail_ex = [](void* c, uint32_t off, uint32_t keep, uint32_t ne, uint32_t nh,
                       uint32_t nhead, uint32_t w, uint32_t qr, bool skip_q) {
    return static_cast<DenseGpu*>(c)->batch_slice_tail(off, keep, ne, nh, nhead, w, qr, skip_q);
  };
  o.last_tok_head = [](void* c, int32_t head, int32_t nw, int32_t fn, int32_t sv, int32_t bv,
                       uint32_t tok_idx, uint64_t vocab, uint64_t ne, uint32_t nh, float he,
                       float re, float* logits_out) {
    return static_cast<DenseGpu*>(c)->batch_last_tok_head(head, nw, fn, sv, bv, tok_idx, vocab,
                                                          ne, nh, he, re, logits_out);
  };
  o.engram_stage_claim = [](void* c, size_t bytes, size_t layer_slot) {
    return static_cast<uint8_t*>(static_cast<DenseGpu*>(c)->engram_stage_claim(bytes, layer_slot));
  };
  return o;
}

void DenseGpu::set_prefill_reclaim_cb(void (*pre_cb)(void*), void (*post_cb)(void*), void* ctx) {
  vram_loan_reclaimed_ = false;
  vram_loan_by_reclaimed_ = false;
  reset_vram_loan_reclaimed_hw();
  prefill_reclaim_pre_cb_ = pre_cb;
  prefill_reclaim_post_cb_ = post_cb;
  prefill_reclaim_ctx_ = ctx;
}

void DenseGpu::set_prefill_reclaim_range_cb(
    void (*cb)(void*, size_t, const VramLoanRange* const*, const size_t*), void* ctx) {
  prefill_reclaim_range_cb_ = cb;
  prefill_reclaim_range_ctx_ = ctx;
}

namespace {
template <typename DevT>
size_t bq_reclaim_hi_bound(const DevT& D) {
  if (!D.b_q || !D.b_q_floats) return 0u;
  const size_t usable_bq = (D.b_q_floats * sizeof(float)) & ~size_t(255u);
  return (D.b_q_i_tail_off > 0u) ? std::min(usable_bq, D.b_q_i_tail_off) : usable_bq;
}

template <typename DevT>
size_t bq_engram_alias_end(const DevT& D) {
  if (!D.b_q || !D.b_q_floats) return 0u;
  size_t eng_end = 0u;
  auto bump = [&](const void* p, size_t bytes) {
    if (!p || !bytes || !D.is_bq_alias(p)) return;
    const size_t off = (size_t)(reinterpret_cast<const uint8_t*>(p) -
                                reinterpret_cast<const uint8_t*>(D.b_q));
    eng_end = std::max(eng_end, off + align256(bytes));
  };
  bump(D.e_in, D.e_in_bytes);
  bump(D.e_out, D.e_out_bytes);
  bump(D.e_stage_buf[0], D.e_stg_bytes);
  bump(D.e_stage_buf[1], D.e_stg_bytes);
  return eng_end;
}

template <typename DevT>
size_t qtm_need_for_nb(const DevT& D, uint32_t nb, size_t b_nq, uint32_t a_width,
                       uint32_t b_u_cap, uint32_t b_vocab) {
  const size_t qtm_bf16 = b_nq * nb * sizeof(uint16_t);
  const size_t qtm_q8 =
      align256(b_nq * nb) +
      std::max<size_t>((b_nq / 32u) * nb,
                       a_width ? ((b_nq / a_width) * nb * sizeof(float)) : 0u);
  const size_t qtm_u =
      (D.b_u == reinterpret_cast<float*>(D.b_qtm)) ? ((size_t)b_u_cap * nb * sizeof(float)) : 0u;
  const size_t qtm_head =
      (D.b_head == reinterpret_cast<float*>(D.b_qtm))
          ? ((size_t)b_vocab * kNarrowTok * sizeof(float))
          : 0u;
  return std::max({qtm_bf16, qtm_q8, qtm_u, qtm_head}) + loan_tail_pad();
}
}  // namespace

size_t DenseGpu::bq_decode_layout_guard(const void* devp, size_t* out_iq_off,
                                        size_t* out_tail_bytes) const {
  const Impl::Dev& D = *(const Impl::Dev*)devp;
  const uint32_t dec_tok = std::min<uint32_t>(kNarrowTok, b_cap_ ? b_cap_ : kNarrowTok);
  const size_t c_used =
      D.is_bq_alias(D.c_kv)
          ? std::max(D.b_q_c_end,
                     D.is_bq_alias(D.c_py) ? (D.b_q_c_end + align256((size_t)D.c_py_cap * sizeof(float)))
                                           : 0u)
          : 0u;
  const size_t ext_end = moe_cross_alias_enabled() ? (12u << 20) : 0u;
  const size_t bq_dec = align256((size_t)b_nq_ * dec_tok * sizeof(float));
  const size_t dx_dec = b_tapin_ ? align256((size_t)b_tapin_ * dec_tok * sizeof(float)) : 0u;
  size_t eng_dec = bq_engram_alias_end(D);
  if (e_in_dim_ > 0u && e_out_dim_ > 0u) {
    size_t ri = 0, ro = 0, rs = 0;
    const uint32_t eng_tile = std::min<uint32_t>(dec_tok, kEngramTileMax);
    engram_buf_bytes(eng_tile, e_in_dim_, e_out_dim_, e_raw_mxfp8_, &ri, &ro, &rs);
    eng_dec = std::max(eng_dec, align256(ri) + align256(ro) + 2u * align256(rs));
  }
  const size_t iq_dec = (D.is_bq_alias(D.i_q) && D.i_head_cap && D.i_dim_cap)
                            ? align256((size_t)dec_tok * D.i_head_cap * D.i_dim_cap * sizeof(float))
                            : 0u;
  const size_t sc_budget = std::max<size_t>(
      align256(indexer_score_budget_bytes()),
      a_maxcomp_ ? align256((size_t)a_maxcomp_ * sizeof(float)) : 0u);
  const size_t isc_dec =
      (D.is_bq_alias(D.i_sc) && a_maxcomp_)
          ? std::min<size_t>(sc_budget, align256((size_t)dec_tok * a_maxcomp_ * sizeof(float)))
          : 0u;
  const size_t iq_off = align256(std::max({ext_end, c_used, bq_dec, dx_dec, eng_dec, iq_dec, isc_dec}));
  const size_t tail_bytes = (D.is_bq_alias(D.i_q8) && D.i_head_cap && D.i_dim_cap)
                                ? idx_tail_layout_bytes(dec_tok, D.i_head_cap, D.i_dim_cap)
                                : 0u;
  if (out_iq_off) *out_iq_off = iq_off;
  if (out_tail_bytes) *out_tail_bytes = tail_bytes;
  return align256(iq_off + tail_bytes) + loan_tail_pad();
}

bool DenseGpu::idx_apply_bq_view(void* devp, uint32_t tok_cap, size_t floor_off, bool is_dec,
                                 bool at_top) const {
  Impl::Dev& D = *(Impl::Dev*)devp;
  const size_t usable_bq =
      (D.b_q && D.b_q_floats) ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u)) : 0u;
  if (!D.b_q || !usable_bq || !D.i_head_cap || !D.i_dim_cap || !tok_cap) return false;
  size_t q8_b = 0u, qs_b = 0u, w_b = 0u;
  const size_t tail_bytes = idx_tail_layout_bytes(tok_cap, D.i_head_cap, D.i_dim_cap, &q8_b, &qs_b, &w_b);
  if (tail_bytes > usable_bq) return false;
  size_t tail_off = at_top ? (usable_bq - tail_bytes) : align256(floor_off);
  if (!at_top && tail_off + tail_bytes > usable_bq) tail_off = usable_bq - tail_bytes;
  if (at_top && floor_off > tail_off) return false;
  uint8_t* const base = reinterpret_cast<uint8_t*>(D.b_q);
  D.i_q = reinterpret_cast<float*>(base);
  D.i_sc = reinterpret_cast<float*>(base);
  D.i_q8 = base + tail_off;
  D.i_qs = reinterpret_cast<float*>(base + tail_off + q8_b);
  D.i_w = reinterpret_cast<float*>(base + tail_off + q8_b + qs_b);
  D.i_q8_bytes = (size_t)tok_cap * D.i_head_cap * D.i_dim_cap;
  if (is_dec) {
    D.i_sc_bytes = tail_off;
    D.b_q_i_tail_off = 0u;
  } else {
    const size_t row = (size_t)a_maxcomp_ * sizeof(float);
    const size_t sc_budget = indexer_score_budget_bytes();
    const uint32_t tile = (uint32_t)std::min<size_t>(
        tok_cap, std::max<size_t>(1, row ? sc_budget / row : tok_cap));
    const size_t bot = std::max(align256((size_t)tok_cap * D.i_head_cap * D.i_dim_cap * sizeof(float)),
                                align256((size_t)tile * row));
    D.i_sc_bytes =
        at_top ? (idx_full_bq_enabled(b_cap_) ? tail_off : std::min(tail_off, bot)) : tail_off;
    D.b_q_i_tail_off = tail_off;
  }
  D.i_tok_view = tok_cap;
  D.i_dec_mode = is_dec;
  return true;
}

void DenseGpu::reset_vram_loan_reclaimed_hw() {
  if (!impl_) return;
  for (Impl::Dev& D : impl_->dev) {
    D.b_q_reclaimed_hi = 0u;
    D.b_qtm_reclaimed_hi = 0u;
    D.b_y_reclaimed_hi = 0u;
    D.q8_reclaimed_hi = 0u;
    D.m_ring_reclaimed_hi = 0u;
    D.b_adm_reclaimed_hi = 0u;
    D.b_cand_ids_reclaimed_hi = 0u;
  }
}

void DenseGpu::mark_all_vram_loan_reclaimed_hw() {
  if (!impl_) return;
  for (Impl::Dev& D : impl_->dev) {
    D.b_q_reclaimed_hi = std::max(D.b_q_reclaimed_hi, D.b_q_loan_hi);
    D.b_qtm_reclaimed_hi = std::max(D.b_qtm_reclaimed_hi, D.b_qtm_loan_hi);
    D.b_y_reclaimed_hi = std::max(D.b_y_reclaimed_hi, D.b_y_loan_hi);
    D.q8_reclaimed_hi = std::max(D.q8_reclaimed_hi, D.q8_loan_hi);
    D.m_ring_reclaimed_hi = std::max(D.m_ring_reclaimed_hi, D.m_ring_loan_hi);
    D.b_adm_reclaimed_hi = std::max(D.b_adm_reclaimed_hi, D.b_adm_loan_hi);
    D.b_cand_ids_reclaimed_hi = std::max(D.b_cand_ids_reclaimed_hi, D.b_cand_ids_loan_hi);
    if (D.i_dec_mode && D.is_bq_alias(D.i_q8)) {
      const uint32_t full_tok = std::max(D.i_cap_tok, b_cap_);
      if (!idx_apply_bq_view(&D, full_tok, 0u, false, true)) D.i_tok_view = 0u;
    }
  }
}

void DenseGpu::reclaim_vram_loan_for_engram() {
  if (vram_loan_reclaimed_ || !impl_) return;
  const size_t R = impl_->dev.size();
  if (R == 0u || R > kMaxRanks) {
    reclaim_vram_loan_for_prefill();
    return;
  }
  bool need_any = false;
  VramLoanRange ranges[kMaxRanks][1] = {};
  const VramLoanRange* ptrs[kMaxRanks] = {};
  size_t counts[kMaxRanks] = {};
  size_t span_clamped[kMaxRanks] = {};
  const size_t tail_pad = loan_tail_pad();
  for (size_t d = 0; d < R; ++d) {
    const Impl::Dev& D = impl_->dev[d];
    const size_t usable_bq =
        (D.b_q && D.b_q_floats) ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u)) : 0u;
    const size_t eng_end = bq_engram_alias_end(D);
    size_t clamped =
        (eng_end > 0u && usable_bq > 0u) ? std::min(usable_bq, align256(eng_end + tail_pad)) : 0u;
    if (D.b_q_i_tail_off > 0u && clamped > D.b_q_i_tail_off && D.b_q_loan_hi > D.b_q_reclaimed_hi) {
      // Lazy Engram expanded past an active prefill intermediate idx tail; clear to full usable_bq
      // so the next idx_grow relocates cleanly without re-aliasing the loaned top.
      clamped = usable_bq;
    }
    span_clamped[d] = clamped;
    if (D.b_q_loan_hi > D.b_q_loan_lo && clamped > D.b_q_loan_lo && clamped > D.b_q_reclaimed_hi) {
      need_any = true;
    }
    if (clamped > 0u) {
      ranges[d][0] = {D.b_q, clamped};
      counts[d] = 1u;
    }
    ptrs[d] = ranges[d];
  }
  if (!need_any) return;
  if (!prefill_reclaim_range_cb_) {
    reclaim_vram_loan_for_prefill();
    return;
  }
  prefill_reclaim_range_cb_(prefill_reclaim_range_ctx_, R, ptrs, counts);
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_q_reclaimed_hi = std::max(D.b_q_reclaimed_hi, span_clamped[d]);
    if (D.is_bq_alias(D.i_q8) &&
        span_clamped[d] > (size_t)(reinterpret_cast<const uint8_t*>(D.i_q8) -
                                   reinterpret_cast<const uint8_t*>(D.b_q))) {
      D.i_tok_view = 0u;
      if (!D.i_dec_mode) D.b_q_i_tail_off = 0u;
    }
  }
}

void DenseGpu::reclaim_vram_loan_for_draft_wide(uint64_t cols, uint64_t rows) {
  if (vram_loan_reclaimed_ || !impl_) return;
  const size_t R = impl_->dev.size();
  if (R == 0u || R > kMaxRanks) {
    reclaim_vram_loan_for_prefill();
    return;
  }
  bool need_any = false;
  VramLoanRange ranges[kMaxRanks][4] = {};
  const VramLoanRange* ptrs[kMaxRanks] = {};
  size_t counts[kMaxRanks] = {};
  size_t q_clamped[kMaxRanks] = {}, qtm_clamped[kMaxRanks] = {}, y_clamped[kMaxRanks] = {},
         q8_clamped[kMaxRanks] = {};
  const size_t tail_pad = loan_tail_pad();
  for (size_t d = 0; d < R; ++d) {
    const Impl::Dev& D = impl_->dev[d];
    size_t n = 0u;
    auto push_span = [&](void* ptr, size_t total, size_t need, size_t* out_clamped) {
      if (!ptr || !total || !need || n >= 4u) return;
      const size_t clamped = std::min(total, align256(need));
      if (clamped > 0u) {
        ranges[d][n++] = {ptr, clamped};
        *out_clamped = clamped;
      }
    };
    const size_t bq_hi = bq_reclaim_hi_bound(D);
    const size_t bq_128 = (size_t)cols * 128u * sizeof(float) + tail_pad;
    push_span(D.b_q, bq_hi, bq_128, &q_clamped[d]);
    const size_t qtm_128 = qtm_need_for_nb(D, 128u, b_nq_, a_width_, b_u_cap_, b_vocab_);
    push_span(D.b_qtm, D.b_qtm_bytes, qtm_128, &qtm_clamped[d]);
    const size_t by_rows = std::max<size_t>(b_y_cap_, rows);
    const size_t by_128 = by_rows * 128u * sizeof(float) + tail_pad;
    push_span(D.b_y, D.b_y_bytes, by_128, &y_clamped[d]);
    if (loan_extra_ranges_enabled() && draft_kv_fp8_wmma_enabled() && D.q8 && D.q8_bytes) {
      const size_t q8_128 = 128u * std::max<size_t>(D.q_cap, b_embd_) + tail_pad;
      push_span(D.q8, D.q8_bytes, q8_128, &q8_clamped[d]);
    }
    if ((D.b_q_loan_hi > D.b_q_loan_lo && q_clamped[d] > D.b_q_loan_lo &&
         q_clamped[d] > D.b_q_reclaimed_hi) ||
        (D.b_qtm_loan_hi > D.b_qtm_loan_lo && qtm_clamped[d] > D.b_qtm_loan_lo &&
         qtm_clamped[d] > D.b_qtm_reclaimed_hi) ||
        (D.b_y_loan_hi > D.b_y_loan_lo && y_clamped[d] > D.b_y_loan_lo &&
         y_clamped[d] > D.b_y_reclaimed_hi) ||
        (D.q8_loan_hi > D.q8_loan_lo && q8_clamped[d] > D.q8_loan_lo &&
         q8_clamped[d] > D.q8_reclaimed_hi)) {
      need_any = true;
    }
    ptrs[d] = ranges[d];
    counts[d] = n;
  }
  if (!need_any) return;
  if (!prefill_reclaim_range_cb_) {
    reclaim_vram_loan_for_prefill();
    return;
  }
  prefill_reclaim_range_cb_(prefill_reclaim_range_ctx_, R, ptrs, counts);
  for (size_t d = 0; d < R; ++d) {
    const Impl::Dev& D = impl_->dev[d];
    D.b_q_reclaimed_hi = std::max(D.b_q_reclaimed_hi, q_clamped[d]);
    D.b_qtm_reclaimed_hi = std::max(D.b_qtm_reclaimed_hi, qtm_clamped[d]);
    D.b_y_reclaimed_hi = std::max(D.b_y_reclaimed_hi, y_clamped[d]);
    D.q8_reclaimed_hi = std::max(D.q8_reclaimed_hi, q8_clamped[d]);
  }
}

static inline bool pref_by_stage_env_enabled() {
  return AFF_CACHED_ENV_BOOL(dg_pref_by_stage, []() {
    const char* s = std::getenv("AFF_PREF_BY_STAGE");
    return !s || !*s || std::strcmp(s, "0") != 0;
  }());
}

static inline uint32_t pref_by_min_tok_env() {
  return AFF_CACHED_ENV_U32(dg_pref_by_min_tok, []() -> uint32_t {
    const char* s = std::getenv("AFF_PREF_BY_MIN_TOK");
    if (!s || !*s) return 129u;
    const long v = std::strtol(s, nullptr, 10);
    return v <= 0 ? 0u : (uint32_t)v;
  }());
}

void DenseGpu::shrink_comp_scratch_for_decode() {
  if (!impl_) return;
  for (Impl::Dev& D : impl_->dev) {
    shrink_comp_scratch_dev(D, a_width_);
  }
}

void DenseGpu::release_vram_loan_for_decode() {
  if (impl_) {
    const uint32_t qr_tok = std::min<uint32_t>(kNarrowTok, b_cap_ ? b_cap_ : kNarrowTok);
    const bool extra = loan_extra_ranges_enabled() && vram_loan_enabled();
    for (Impl::Dev& D : impl_->dev) {
      if (D.b_g && D.b_g == D.b_block && D.b_qr >= D.b_block &&
          reinterpret_cast<uintptr_t>(D.b_qr) <
              reinterpret_cast<uintptr_t>(D.b_block) + D.b_block_bytes) {
        D.b_qr = D.b_g + (size_t)2048u * qr_tok;
        D.clear_q8_tail();
      }
      shrink_comp_scratch_dev(D, a_width_);
      if (extra && D.b_q && D.b_q_floats && D.is_bq_alias(D.i_q8) && D.i_head_cap && D.i_dim_cap) {
        const size_t usable_bq = (D.b_q_floats * sizeof(float)) & ~size_t(255u);
        size_t iq_off = 0u, dec_tail = 0u;
        (void)bq_decode_layout_guard(&D, &iq_off, &dec_tail);
        if (iq_off + dec_tail <= usable_bq) {
          idx_apply_bq_view(&D, qr_tok, iq_off, true, false);
        }
      }
    }
  }
  if (prefill_reclaim_post_cb_) {
    vram_loan_reclaimed_ = false;
    vram_loan_by_reclaimed_ = false;
    reset_vram_loan_reclaimed_hw();
    prefill_reclaim_post_cb_(prefill_reclaim_ctx_);
  }
}

void DenseGpu::reclaim_vram_loan_for_prefill_n(uint32_t nb) {
  if (vram_loan_reclaimed_) return;
  if (!prefill_reclaim_range_cb_ || !impl_ || !b_cap_ || nb >= b_cap_) {
    reclaim_vram_loan_for_prefill();
    return;
  }
  const size_t R = impl_->dev.size();
  if (R == 0u || R > kMaxRanks) {
    reclaim_vram_loan_for_prefill();
    return;
  }
  const size_t kTailPad = loan_tail_pad();
  const bool extra = loan_extra_ranges_enabled();
  const bool reclaim_full_by = pref_by_stage_env_enabled() && nb >= pref_by_min_tok_env();
  struct BqRelayout {
    bool active = false;
    uint32_t tok = 0u;
    size_t floor_off = 0u;
    bool at_top = false;
  };
  BqRelayout bq_relayout[kMaxRanks] = {};
  VramLoanRange ranges[kMaxRanks][16] = {};
  const VramLoanRange* ptrs[kMaxRanks] = {};
  size_t counts[kMaxRanks] = {};
  size_t q_clamped[kMaxRanks] = {}, qtm_clamped[kMaxRanks] = {}, y_clamped[kMaxRanks] = {},
         q8_clamped[kMaxRanks] = {}, mring_clamped[kMaxRanks] = {}, badm_clamped[kMaxRanks] = {},
         bcand_clamped[kMaxRanks] = {};
  for (size_t d = 0; d < R; ++d) {
    const Impl::Dev& D = impl_->dev[d];
    size_t n = 0;
    auto push_span = [&](void* ptr, size_t total, size_t need, size_t* hw_out = nullptr) {
      if (!ptr || !total || !need || n >= 16u) return;
      const size_t clamped = std::min(total, align256(need));
      if (clamped > 0u) {
        ranges[d][n++] = {ptr, clamped};
        if (hw_out) *hw_out = clamped;
      }
    };
    const size_t hc_need =
        align256((size_t)b_embd_ * b_hc_ * nb * sizeof(uint16_t)) + kTailPad;
    push_span(D.b_hc_alloc, D.b_hc_bytes, hc_need);
    push_span(D.b_hc_next_alloc, D.b_hc_next_bytes, hc_need);

    if (D.b_q && D.b_q_floats) {
      const size_t usable_bq = (D.b_q_floats * sizeof(float)) & ~size_t(255u);
      const bool reloc_idx =
          extra && D.is_bq_alias(D.i_q8) && D.i_head_cap && D.i_dim_cap &&
          (D.i_dec_mode || D.i_tok_view < nb);
      const size_t bq_hi = reloc_idx ? usable_bq : bq_reclaim_hi_bound(D);
      const size_t bq_q = (size_t)b_nq_ * nb * sizeof(float);
      const size_t bq_shexp = ((size_t)b_mid_ + b_embd_) * nb * sizeof(float);
      const uint32_t iq_elems =
          D.i_q_row_elems ? D.i_q_row_elems : (D.i_head_cap * D.i_dim_cap);
      const size_t bq_iq =
          ((D.i_q == D.b_q || reloc_idx) && iq_elems) ? ((size_t)nb * iq_elems * sizeof(float)) : 0u;
      const uint32_t full_tok = std::max(D.i_cap_tok, b_cap_);
      const size_t full_tail = (reloc_idx && D.i_head_cap && D.i_dim_cap)
                                   ? idx_tail_layout_bytes(full_tok, D.i_head_cap, D.i_dim_cap)
                                   : 0u;
      const size_t sc_avail = (usable_bq > full_tail) ? (usable_bq - full_tail) : usable_bq;
      const size_t max_sc_pref =
          reloc_idx ? (idx_full_bq_enabled(b_cap_) ? sc_avail
                                                   : std::min(sc_avail, indexer_score_budget_bytes()))
                    : D.i_sc_bytes;
      const size_t bq_isc =
          (D.i_sc == D.b_q && max_sc_pref && a_maxcomp_)
              ? std::min(max_sc_pref, (size_t)nb * a_maxcomp_ * sizeof(float))
              : 0u;
      size_t bq_c = 0u;
      if (D.is_bq_alias(D.c_kv)) {
        const size_t bq_c_cur =
            std::max(D.b_q_c_end,
                     D.is_bq_alias(D.c_py)
                         ? (D.b_q_c_end + align256((size_t)D.c_py_cap * sizeof(float)))
                         : 0u);
        const uint32_t w = a_width_ ? a_width_ : kFlashWidth;
        const uint32_t aw = 2u * w, aiw = 2u * kIdxDim;
        const size_t bq_c_nb =
            align256((size_t)nb * aw * sizeof(float)) +
            (D.c_sc ? align256((size_t)nb * aw * sizeof(float)) : 0u) +
            (D.ci_kv ? 2u * align256((size_t)nb * aiw * sizeof(float)) : 0u) +
            align256((size_t)nb * w * sizeof(float)) +
            align256((size_t)nb * kIdxDim * sizeof(float));
        bq_c = std::max(bq_c_cur, (bq_c_nb <= bq_hi) ? bq_c_nb : 0u);
      }
      size_t bq_eng = bq_engram_alias_end(D);
      if (e_in_dim_ > 0u && e_out_dim_ > 0u) {
        size_t ri = 0, ro = 0, rs = 0;
        const uint32_t eng_tile = std::min(nb, kEngramTileMax);
        engram_buf_bytes(eng_tile, e_in_dim_, e_out_dim_, e_raw_mxfp8_, &ri, &ro, &rs);
        const size_t eng2 = align256(ri) + align256(ro) + 2u * align256(rs);
        const size_t eng1 = align256(ri) + align256(ro) + align256(rs);
        if (eng2 <= bq_hi) bq_eng = std::max(bq_eng, eng2);
        else if (eng1 <= bq_hi) bq_eng = std::max(bq_eng, eng1);
      }
      const size_t head_floor = std::max({bq_q, bq_shexp, bq_iq, bq_isc, bq_c, bq_eng});
      size_t bq_need = head_floor + kTailPad;
      if (reloc_idx) {
        const size_t tail_nb = idx_tail_layout_bytes(nb, D.i_head_cap, D.i_dim_cap);
        const bool want_top = (idx_full_bq_enabled(b_cap_) && max_sc_pref > 0u &&
                               bq_isc >= max_sc_pref) ||
                              (align256(head_floor) + tail_nb + full_tail > usable_bq);
        if (want_top) {
          bq_need = usable_bq;
          bq_relayout[d] = {true, full_tok, 0u, true};
        } else {
          bq_need = align256(head_floor) + tail_nb + kTailPad;
          bq_relayout[d] = {true, nb, head_floor, false};
        }
      }
      push_span(D.b_q, bq_hi, bq_need, &q_clamped[d]);
    }

    if (D.b_qtm && D.b_qtm_bytes) {
      const size_t qtm_need = qtm_need_for_nb(D, nb, b_nq_, a_width_, b_u_cap_, b_vocab_);
      push_span(D.b_qtm, D.b_qtm_bytes, qtm_need, &qtm_clamped[d]);
    }

    if (D.b_norm && D.b_norm_bytes) {
      const size_t norm_need = (size_t)b_embd_ * nb * sizeof(float) + kTailPad;
      push_span(D.b_norm, D.b_norm_bytes, norm_need);
    }

    if (D.b_block && D.b_block_bytes) {
      const bool g_is_blk = D.b_g && D.b_g == D.b_block;
      const bool qr_in_blk =
          g_is_blk && D.b_qr >= D.b_block &&
          reinterpret_cast<uintptr_t>(D.b_qr) <
              reinterpret_cast<uintptr_t>(D.b_block) + D.b_block_bytes;
      size_t blk_rows = g_is_blk ? std::max<size_t>(b_embd_, b_g_cap_) : (size_t)b_embd_;
      if (qr_in_blk) {
        blk_rows = std::max(blk_rows, (size_t)2048u + b_qr_cap_);
      }
      size_t blk_need = blk_rows * nb * sizeof(float) + kTailPad;
      if (qr_in_blk) {
        const size_t cur_qr_off = (size_t)(D.b_qr - D.b_block) * sizeof(float);
        blk_need = std::max(blk_need, cur_qr_off + (size_t)b_qr_cap_ * nb * sizeof(float) + kTailPad);
      }
      push_span(D.b_block, D.b_block_bytes, blk_need);
    }

    if (D.b_y && D.b_y_bytes) {
      if (reclaim_full_by) {
        push_span(D.b_y, D.b_y_bytes, D.b_y_bytes, &y_clamped[d]);
      } else {
        const size_t by_act =
            (size_t)std::max<uint32_t>(b_y_cap_, b_embd_) * nb * sizeof(float);
        const size_t by_fsplit =
            (D.fsplit.o && D.fsplit.o == D.b_y && a_hpr_ && D.fsplit.slots && D.fsplit.tok_cap)
                ? align256(flash_split_bytes(D.fsplit.tok_cap, a_hpr_, D.fsplit.slots, nullptr))
                : 0u;
        const size_t by_ibsc =
            (D.i_bsc && D.i_bsc == D.b_y && cand_blocks_cap_)
                ? ((size_t)std::min<uint32_t>(nb, D.i_bsc_rows ? D.i_bsc_rows : nb) *
                   cand_blocks_cap_ * sizeof(float))
                : 0u;
        const size_t by_need = std::max({by_act, by_fsplit, by_ibsc}) + kTailPad;
        push_span(D.b_y, D.b_y_bytes, by_need, &y_clamped[d]);
      }
    }

    if (extra) {
      if (D.q8 && D.q8_bytes) {
        const size_t q8_dims = std::max<size_t>(D.q_cap, (size_t)b_embd_ + b_qr_cap_);
        const size_t q8_need = (size_t)nb * q8_dims + kTailPad;
        push_span(D.q8, D.q8_bytes, q8_need, &q8_clamped[d]);
      }
      if (D.m_ring && D.m_ring_bytes && D.m_ring_loan_hi > D.m_ring_loan_lo) {
        push_span(D.m_ring, D.m_ring_bytes, D.m_ring_bytes, &mring_clamped[d]);
      }
      if (D.b_adm && D.b_adm_bytes) {
        const size_t badm_need = (size_t)nb * kAdmCap * sizeof(uint32_t) + kTailPad;
        push_span(D.b_adm, D.b_adm_bytes, badm_need, &badm_clamped[d]);
      }
      if (D.b_cand_ids && D.b_cand_ids_bytes && cand_topk_cap_) {
        const size_t bcand_need = (size_t)nb * cand_topk_cap_ * sizeof(uint16_t) + kTailPad;
        push_span(D.b_cand_ids, D.b_cand_ids_bytes, bcand_need, &bcand_clamped[d]);
      }
    }

    ptrs[d] = ranges[d];
    counts[d] = n;
  }
  prefill_reclaim_range_cb_(prefill_reclaim_range_ctx_, R, ptrs, counts);
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    D.b_q_reclaimed_hi = std::max(D.b_q_reclaimed_hi, q_clamped[d]);
    D.b_qtm_reclaimed_hi = std::max(D.b_qtm_reclaimed_hi, qtm_clamped[d]);
    D.b_y_reclaimed_hi = std::max(D.b_y_reclaimed_hi, y_clamped[d]);
    D.q8_reclaimed_hi = std::max(D.q8_reclaimed_hi, q8_clamped[d]);
    D.m_ring_reclaimed_hi = std::max(D.m_ring_reclaimed_hi, mring_clamped[d]);
    D.b_adm_reclaimed_hi = std::max(D.b_adm_reclaimed_hi, badm_clamped[d]);
    D.b_cand_ids_reclaimed_hi = std::max(D.b_cand_ids_reclaimed_hi, bcand_clamped[d]);
    if (bq_relayout[d].active) {
      if (!idx_apply_bq_view(&D, bq_relayout[d].tok, bq_relayout[d].floor_off, false,
                             bq_relayout[d].at_top)) {
        D.i_tok_view = 0u;
      }
    }
  }
  vram_loan_by_reclaimed_ = reclaim_full_by;
}

void DenseGpu::vram_loan_ranges(size_t rank, std::vector<VramLoanRange>* out) const {
  if (!out) return;
  out->clear();
  if (!impl_ || rank >= impl_->dev.size()) return;
  const Impl::Dev& D = impl_->dev[rank];
  D.b_q_loan_lo = 0u;
  D.b_q_loan_hi = 0u;
  D.b_qtm_loan_lo = 0u;
  D.b_qtm_loan_hi = 0u;
  D.b_y_loan_lo = 0u;
  D.b_y_loan_hi = 0u;
  D.q8_loan_lo = 0u;
  D.q8_loan_hi = 0u;
  D.m_ring_loan_lo = 0u;
  D.m_ring_loan_hi = 0u;
  D.b_adm_loan_lo = 0u;
  D.b_adm_loan_hi = 0u;
  D.b_cand_ids_loan_lo = 0u;
  D.b_cand_ids_loan_hi = 0u;
  if (!vram_loan_enabled() || !b_cap_) return;
  const bool extra = loan_extra_ranges_enabled();
  const size_t kTailPad = loan_tail_pad();
  const uint32_t dec_tok = std::min<uint32_t>(kNarrowTok, b_cap_ ? b_cap_ : kNarrowTok);
  auto push_tail = [&](void* base, size_t total, size_t guard_off,
                       size_t* out_lo = nullptr, size_t* out_hi = nullptr) {
    if (!base || total <= guard_off) return;
    const size_t off = align256(guard_off);
    if (total <= off) return;
    uint8_t* const lo = reinterpret_cast<uint8_t*>(base) + off;
    const uintptr_t la = reinterpret_cast<uintptr_t>(lo);
    const uintptr_t lb = reinterpret_cast<uintptr_t>(base) + total;
    for (const VramLoanRange& ex : *out) {
      const uintptr_t ea = reinterpret_cast<uintptr_t>(ex.ptr);
      const uintptr_t eb = ea + ex.bytes;
      if (la < eb && lb > ea) return;
    }
    const size_t avail = (total - off) & ~size_t(255u);
    if (avail > 0) {
      out->push_back({lo, avail});
      if (out_lo) *out_lo = off;
      if (out_hi) *out_hi = off + avail;
    }
  };
  const size_t hc_guard =
      align256((size_t)b_embd_ * b_hc_ * kNarrowTok * sizeof(uint16_t)) + kTailPad;
  push_tail(D.b_hc_alloc, D.b_hc_bytes, hc_guard);
  push_tail(D.b_hc_next_alloc, D.b_hc_next_bytes, hc_guard);
  {
    shrink_comp_scratch_dev(const_cast<Impl::Dev&>(D), a_width_);
    const size_t usable_bq =
        (D.b_q && D.b_q_floats) ? ((D.b_q_floats * sizeof(float)) & ~size_t(255u)) : 0u;
    if (extra) {
      size_t iq_off = 0u, dec_tail = 0u;
      const size_t dec_guard = bq_decode_layout_guard(&D, &iq_off, &dec_tail);
      if (D.is_bq_alias(D.i_q8) && D.i_head_cap && D.i_dim_cap && iq_off + dec_tail <= usable_bq) {
        idx_apply_bq_view(&const_cast<Impl::Dev&>(D), dec_tok, iq_off, true, false);
      }
      const size_t bq_hi = bq_reclaim_hi_bound(D);
      push_tail(D.b_q, bq_hi, dec_guard, &D.b_q_loan_lo, &D.b_q_loan_hi);
    } else {
      constexpr size_t kLegacyGuard = 64u << 20;
      const size_t bq_hi = bq_reclaim_hi_bound(D);
      size_t bq_guard = kLegacyGuard;
      if (D.is_bq_alias(D.c_kv)) bq_guard = std::max(bq_guard, align256(D.b_q_c_end) + kTailPad);
      if (D.i_sc == D.b_q && a_maxcomp_)
        bq_guard = std::max(bq_guard, align256((size_t)kNarrowTok * a_maxcomp_ * sizeof(float)));
      push_tail(D.b_q, bq_hi, bq_guard, &D.b_q_loan_lo, &D.b_q_loan_hi);
    }
  }
  {
    const size_t u_narrow = compute_qtm_narrow_guard(
        b_nq_, b_u_cap_, b_vocab_, D.b_u == reinterpret_cast<float*>(D.b_qtm));
    // Reserve [0, u_narrow) for decode b_qtm/b_heads/b_u/b_head and [u_narrow, qtm_guard) for
    // StaticPlacement's decode-mode ext_ba8_narrow_ slice (4 MiB).
    const size_t qtm_pad = moe_cross_alias_enabled() ? std::max<size_t>(kTailPad, 4u << 20) : kTailPad;
    const size_t qtm_guard = align256(u_narrow) + qtm_pad;
    push_tail(D.b_qtm, D.b_qtm_bytes, qtm_guard, &D.b_qtm_loan_lo, &D.b_qtm_loan_hi);
  }
  {
    const size_t norm_guard =
        align256((size_t)b_embd_ * kNarrowTok * sizeof(float)) + kTailPad;
    push_tail(D.b_norm, D.b_norm_bytes, norm_guard);
  }
  {
    const bool qr_in_blk =
        D.b_g && D.b_g == D.b_block && D.b_qr >= D.b_block &&
        reinterpret_cast<uintptr_t>(D.b_qr) <
            reinterpret_cast<uintptr_t>(D.b_block) + D.b_block_bytes;
    if (qr_in_blk) {
      D.b_qr = D.b_g + (size_t)2048u * dec_tok;
      D.clear_q8_tail();
    }
    size_t blk_guard =
        align256((size_t)std::max<uint32_t>(b_embd_, b_g_cap_) * kNarrowTok * sizeof(float)) +
        kTailPad;
    if (qr_in_blk) {
      const size_t qr_off = (size_t)(D.b_qr - D.b_block) * sizeof(float);
      blk_guard = std::max(
          blk_guard,
          align256(qr_off + (size_t)b_qr_cap_ * kNarrowTok * sizeof(float)) + kTailPad);
    }
    push_tail(D.b_block, D.b_block_bytes, blk_guard);
  }
  {
    const size_t by_act_narrow =
        align256((size_t)std::max<uint32_t>(b_y_cap_, b_embd_) * kNarrowTok * sizeof(float));
    const size_t by_fsplit_narrow =
        (D.fsplit.o && D.fsplit.o == D.b_y && a_hpr_ && D.fsplit.slots && D.fsplit.tok_cap)
            ? align256(flash_split_bytes(D.fsplit.tok_cap, a_hpr_, D.fsplit.slots, nullptr))
            : 0u;
    const size_t by_ibsc_narrow =
        (D.i_bsc && D.i_bsc == D.b_y && cand_blocks_cap_)
            ? align256((size_t)dec_tok * cand_blocks_cap_ * sizeof(float))
            : 0u;
    const size_t by_guard =
        align256(std::max({by_act_narrow, by_fsplit_narrow, by_ibsc_narrow}) + kTailPad);
    push_tail(D.b_y, D.b_y_bytes, by_guard, &D.b_y_loan_lo, &D.b_y_loan_hi);
  }
  if (extra) {
    if (D.q8 && D.q8_bytes) {
      const size_t q8_dec_dims = std::max<size_t>(2u * D.q_cap, (size_t)b_embd_ + b_qr_cap_);
      const size_t q8_guard = align256((size_t)dec_tok * q8_dec_dims) + kTailPad;
      push_tail(D.q8, D.q8_bytes, q8_guard, &D.q8_loan_lo, &D.q8_loan_hi);
    }
    if (D.m_ring && D.m_ring_bytes && D.m_ring_dec) {
      push_tail(D.m_ring, D.m_ring_bytes, 0u, &D.m_ring_loan_lo, &D.m_ring_loan_hi);
    }
    if (D.b_adm && D.b_adm_bytes) {
      const size_t badm_guard =
          align256((size_t)dec_tok * kAdmCap * sizeof(uint32_t)) + kTailPad;
      push_tail(D.b_adm, D.b_adm_bytes, badm_guard, &D.b_adm_loan_lo, &D.b_adm_loan_hi);
    }
    if (D.b_cand_ids && D.b_cand_ids_bytes && cand_topk_cap_) {
      const size_t bcand_guard =
          align256((size_t)dec_tok * cand_topk_cap_ * sizeof(uint16_t)) + kTailPad;
      push_tail(D.b_cand_ids, D.b_cand_ids_bytes, bcand_guard, &D.b_cand_ids_loan_lo,
                &D.b_cand_ids_loan_hi);
    }
  }
}

void DenseGpu::invalidate_draft_graphs() {
  if (!impl_) return;
  HipDeviceGuard dev_guard;
  if (impl_->capture_active) {
    for (size_t d = 0; d < impl_->dev.size(); ++d) {
      Impl::Dev& D = impl_->dev[d];
      if (!D.stream) continue;
      (void)aff_set_device_force(D.id);
      if (D.b_shexp_ev && D.ev_sd) {
        (void)hipStreamWaitEvent(D.stream, D.ev_sd, 0);
        D.b_shexp_ev = false;
      }
      hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(D.stream, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone) {
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(D.stream, &g) == hipSuccess && g) (void)hipGraphDestroy(g);
      }
      if (D.sstream) {
        hipStreamCaptureStatus scs = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(D.sstream, &scs) == hipSuccess &&
            scs != hipStreamCaptureStatusNone) {
          hipGraph_t sg = nullptr;
          if (hipStreamEndCapture(D.sstream, &sg) == hipSuccess && sg) (void)hipGraphDestroy(sg);
        }
      }
    }
    (void)hipGetLastError();
    aff::trace::g_capturing = false;
    impl_->draft_graph_capturing = false;
    impl_->draft_graph_full_stage = false;
    impl_->capture_active = false;
  }
  for (auto& e : impl_->draft_graphs) {
    for (size_t d = 0; d < impl_->dev.size() && d < kMaxRanks; ++d) {
      if (e.exec[d]) {
        (void)aff_set_device_force(impl_->dev[d].id);
        (void)hipGraphExecDestroy(e.exec[d]);
        e.exec[d] = nullptr;
      }
    }
  }
  impl_->draft_graphs.clear();
  impl_->draft_warms.clear();
}

bool DenseGpu::draft_graph_begin(uint32_t B, uint32_t stage, bool with_collapse) {
  const bool graph_on = dspark_hip_graph_enabled() || dspark_hip_graph_v2_enabled();
  if (!impl_ || impl_->dev.empty() || !b_nb_ || b_nb_ != kNarrowTok || !B || !b_live_ ||
      !graph_on || route_trace().on() || xrank_trace_enabled())
    return false;
  const size_t R = impl_->dev.size();
  if (R > kMaxRanks || (R > 1u && !dg_tp_ar_parity_enabled())) return false;
  if (impl_->capture_active) return false;
  const bool is_full_stage = (stage & 0x2000u) != 0u;
  if (is_full_stage) {
    if (!dspark_hip_graph_v2_enabled() || !attn_ok_ || !a_sliding_ || !a_ring_ ||
        b_pos0_ < a_sliding_ || a_sliding_ + B > a_ring_ || a_dt_ != KvDtype::FP8R ||
        a_width_ != kFlashWidth || a_rot_ != 64u || (a_hpr_ % 16u) != 0u ||
        !kv_fuse_batch_norm_enabled()) {
      return false;
    }
    static const bool draft_flash = [] {
      const char* df_env = std::getenv("AFF_DRAFT_FLASH");
      return !df_env || !*df_env || std::strcmp(df_env, "0") != 0;
    }();
    if (!draft_flash) return false;
  }
  const uint64_t sk_ep = batch_splitk_epoch_hip();
  const uint64_t sp_ep = aff::aff_sp_scratch_epoch();
  if (!impl_->draft_graphs.empty() &&
      (sk_ep != impl_->draft_graphs_splitk_epoch || sp_ep != impl_->draft_graphs_sp_epoch)) {
    invalidate_draft_graphs();
  }
  for (size_t d = 0; d < R; ++d) {
    if (impl_->dev[d].b_shexp_ev) return false;
  }
  if (is_full_stage) {
    for (size_t d = 0; d < R; ++d) {
      Impl::Dev& D = impl_->dev[d];
      if (!D.b_draft_dyn_pos) {
        AFF_HIP_CHECK(aff_set_device_force(D.id));
        RuntimeAllocItem dp_item{reinterpret_cast<void**>(&D.b_draft_dyn_pos),
                                 4u * sizeof(uint32_t), true};
        if (!runtime_slab_alloc(D, &dp_item, 1u, "draft dyn pos", nullptr, false) ||
            !D.b_draft_dyn_pos) {
          return false;
        }
      }
    }
  }
  auto update_draft_dyn_pos = [&]() {
    if (!is_full_stage) return;
    if (impl_->draft_dyn_pos_staged && impl_->draft_dyn_pos_p == b_pos0_ &&
        impl_->draft_dyn_pos_b == B) {
      return;
    }
    const uint32_t flat_win = a_sliding_ + B;
    const uint32_t flat_raw0 = (b_pos0_ - a_sliding_) % a_ring_;
    for (size_t d = 0; d < R; ++d) {
      Impl::Dev& D = impl_->dev[d];
      AFF_HIP_CHECK(aff_set_device(D.id));
      hipLaunchKernelGGL(set_draft_dyn_pos_kernel, dim3(1), dim3(1), 0, D.stream, D.b_draft_dyn_pos,
                         b_pos0_, flat_win, flat_raw0);
      AFF_HIP_LAUNCH_CHECK();
    }
    impl_->draft_dyn_pos_staged = true;
    impl_->draft_dyn_pos_p = b_pos0_;
    impl_->draft_dyn_pos_b = B;
  };
  const Impl::Dev& D0 = impl_->dev[0];
  Impl::DraftGraphKey key{};
  key.slot = slot_;
  key.B = B;
  key.stage = stage;
  key.b_nb = b_nb_;
  key.b_live = b_live_;
  key.norm_rows_in = b_norm_rows_;
  key.ar_pending_in = b_ar_pending_;
  key.with_collapse = with_collapse ? 1u : 0u;
  key.hc_parity = (D0.b_hc != D0.b_hc_alloc) ? 1u : 0u;
  key.pre_parity = (D0.b_pre != D0.b_pre_base) ? 1u : 0u;
  key.precollapsed_in = D0.b_ar_precollapsed ? 1u : 0u;

  for (const auto& e : impl_->draft_graphs) {
    if (!(e.key == key)) continue;
    if (e.failed) return false;
    if (!e.ready) continue;
    update_draft_dyn_pos();
    for (size_t d = 0; d < R; ++d) {
      Impl::Dev& D = impl_->dev[d];
      const uint8_t cur_hc = (D.b_hc != D.b_hc_alloc) ? 1u : 0u;
      if (cur_hc != e.exit_hc_parity && D.b_hc_next) std::swap(D.b_hc, D.b_hc_next);
      const uint8_t cur_pre = (D.b_pre != D.b_pre_base) ? 1u : 0u;
      if (cur_pre != e.exit_pre_parity && D.b_pre_prev) std::swap(D.b_pre, D.b_pre_prev);
      D.b_ar_precollapsed = (e.exit_precollapsed != 0u);
      D.b_ar_npart = e.exit_ar_npart[d];
      D.q8_src = nullptr;
      D.clear_q8_tail();
      norm_q8_invalidate(D.id, D.b_norm);
      D.b_shexp_ev = false;
      if (is_full_stage) D.b_qtm_e4m3 = false;
    }
    b_ar_pending_ = e.exit_ar_pending;
    b_norm_rows_ = e.exit_b_norm_rows;
    if (is_full_stage) b_kvn_pending_ = false;
    pending_pf0_ = -1;
    pending_pf1_ = -1;
    for (size_t d = 0; d < R; ++d) {
      AFF_HIP_CHECK(aff_set_device(impl_->dev[d].id));
      AFF_HIP_CHECK(hipGraphLaunch(e.exec[d], impl_->dev[d].stream));
    }
    ++st_.calls;
    return true;
  }

  bool warmed = false;
  for (const auto& w : impl_->draft_warms) {
    if (w.slot == slot_ && w.B == B && w.stage == stage) { warmed = true; break; }
  }
  if (!warmed) return false;

  (void)ensure_router_biases_uploaded();
  if (dspark_hip_graph_v2_enabled() && (overlap_shexp_mode() != 0u)) {
    for (size_t d = 0; d < R; ++d) {
      (void)ensure_shexp_stream(d);
    }
  }
  update_draft_dyn_pos();

  impl_->capture_key = key;
  for (size_t d = 0; d < R; ++d) impl_->capture_entry_ar_npart[d] = impl_->dev[d].b_ar_npart;
  impl_->capture_entry_b_ar_pending = b_ar_pending_;
  impl_->capture_entry_b_norm_rows = b_norm_rows_;

  size_t started = 0;
  bool cap_ok = true;
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (aff_set_device_force(D.id) != hipSuccess ||
        hipStreamBeginCapture(D.stream, hipStreamCaptureModeRelaxed) != hipSuccess) {
      cap_ok = false;
      break;
    }
    ++started;
  }
  if (!cap_ok) {
    for (size_t d = 0; d < started; ++d) {
      (void)aff_set_device_force(impl_->dev[d].id);
      hipGraph_t g = nullptr;
      if (hipStreamEndCapture(impl_->dev[d].stream, &g) == hipSuccess && g) (void)hipGraphDestroy(g);
    }
    (void)hipGetLastError();
    Impl::DraftGraphEntry fail_e{};
    fail_e.key = key;
    fail_e.failed = true;
    impl_->draft_graphs.push_back(fail_e);
    return false;
  }
  impl_->capture_active = true;
  impl_->draft_graph_capturing = true;
  impl_->draft_graph_full_stage = is_full_stage;
  aff::trace::g_capturing = true;
  return false;
}

bool DenseGpu::draft_graph_end(uint32_t B, uint32_t stage, bool with_collapse, bool body_ok) {
  (void)with_collapse;
  if (!impl_) return false;
  const bool graph_on = dspark_hip_graph_enabled() || dspark_hip_graph_v2_enabled();
  if (!impl_->capture_active) {
    if (body_ok && b_nb_ == kNarrowTok && B && graph_on) {
      bool found = false;
      for (const auto& w : impl_->draft_warms)
        if (w.slot == slot_ && w.B == B && w.stage == stage) { found = true; break; }
      if (!found) impl_->draft_warms.push_back({slot_, B, stage});
    }
    return true;
  }
  const size_t R = impl_->dev.size();
  const bool was_full_stage = impl_->draft_graph_full_stage;
  aff::trace::g_capturing = false;
  impl_->draft_graph_capturing = false;
  impl_->draft_graph_full_stage = false;
  impl_->capture_active = false;

  hipGraph_t graphs[kMaxRanks] = {};
  hipGraphExec_t execs[kMaxRanks] = {};
  bool ok = body_ok && (R <= kMaxRanks);
  for (size_t d = 0; d < R; ++d) {
    Impl::Dev& D = impl_->dev[d];
    if (aff_set_device_force(D.id) != hipSuccess) {
      ok = false;
      continue;
    }
    if (D.b_shexp_ev && D.ev_sd) {
      if (hipStreamWaitEvent(D.stream, D.ev_sd, 0) != hipSuccess) ok = false;
      D.b_shexp_ev = false;
    }
    if (hipStreamEndCapture(D.stream, &graphs[d]) != hipSuccess || !graphs[d]) {
      ok = false;
    }
    if (D.sstream) {
      hipStreamCaptureStatus scs = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(D.sstream, &scs) == hipSuccess &&
          scs != hipStreamCaptureStatusNone) {
        hipGraph_t sg = nullptr;
        if (hipStreamEndCapture(D.sstream, &sg) == hipSuccess && sg) (void)hipGraphDestroy(sg);
        ok = false;
      }
    }
  }
  if (ok) {
    for (size_t d = 0; d < R; ++d) {
      if (aff_set_device_force(impl_->dev[d].id) != hipSuccess ||
          hipGraphInstantiate(&execs[d], graphs[d], nullptr, nullptr, 0) != hipSuccess ||
          !execs[d]) {
        ok = false;
        break;
      }
    }
  }
  for (size_t d = 0; d < R; ++d) {
    if (graphs[d]) {
      (void)aff_set_device_force(impl_->dev[d].id);
      (void)hipGraphDestroy(graphs[d]);
    }
  }
  if (!ok) {
    for (size_t d = 0; d < R; ++d) {
      if (execs[d]) {
        (void)aff_set_device_force(impl_->dev[d].id);
        (void)hipGraphExecDestroy(execs[d]);
      }
    }
    (void)hipGetLastError();
    for (size_t d = 0; d < R; ++d) {
      Impl::Dev& D = impl_->dev[d];
      const uint8_t cur_hc = (D.b_hc != D.b_hc_alloc) ? 1u : 0u;
      if (cur_hc != impl_->capture_key.hc_parity && D.b_hc_next) std::swap(D.b_hc, D.b_hc_next);
      const uint8_t cur_pre = (D.b_pre != D.b_pre_base) ? 1u : 0u;
      if (cur_pre != impl_->capture_key.pre_parity && D.b_pre_prev) std::swap(D.b_pre, D.b_pre_prev);
      D.b_ar_precollapsed = (impl_->capture_key.precollapsed_in != 0u);
      D.b_ar_npart = impl_->capture_entry_ar_npart[d];
      D.q8_src = nullptr;
      D.clear_q8_tail();
      norm_q8_invalidate(D.id, D.b_norm);
      D.b_shexp_ev = false;
      if (was_full_stage) D.b_qtm_e4m3 = false;
    }
    b_ar_pending_ = impl_->capture_entry_b_ar_pending;
    b_norm_rows_ = impl_->capture_entry_b_norm_rows;
    if (was_full_stage) b_kvn_pending_ = false;
    pending_pf0_ = -1;
    pending_pf1_ = -1;
    Impl::DraftGraphEntry fail_e{};
    fail_e.key = impl_->capture_key;
    fail_e.failed = true;
    impl_->draft_graphs.push_back(fail_e);
    return false;
  }

  Impl::DraftGraphEntry e{};
  e.key = impl_->capture_key;
  e.ready = true;
  const Impl::Dev& D0 = impl_->dev[0];
  e.exit_hc_parity = (D0.b_hc != D0.b_hc_alloc) ? 1u : 0u;
  e.exit_pre_parity = (D0.b_pre != D0.b_pre_base) ? 1u : 0u;
  e.exit_precollapsed = D0.b_ar_precollapsed ? 1u : 0u;
  e.exit_ar_pending = b_ar_pending_;
  e.exit_b_norm_rows = b_norm_rows_;
  for (size_t d = 0; d < R; ++d) {
    e.exit_ar_npart[d] = impl_->dev[d].b_ar_npart;
    e.exec[d] = execs[d];
  }
  impl_->draft_graphs.push_back(e);
  impl_->draft_graphs_splitk_epoch = batch_splitk_epoch_hip();
  impl_->draft_graphs_sp_epoch = aff::aff_sp_scratch_epoch();
  for (size_t d = 0; d < R; ++d) {
    AFF_HIP_CHECK(aff_set_device(impl_->dev[d].id));
    AFF_HIP_CHECK(hipGraphLaunch(e.exec[d], impl_->dev[d].stream));
  }
  ++st_.calls;
  return true;
}

std::vector<VramSample> vram_sample() {
  std::vector<VramSample> out;
  if (aff_get_device_cached() < 0) return out;
  HipDeviceGuard dev_guard;
  for (int d : gfx12_devices()) {
    size_t freeb = 0, totb = 0;
    if (aff_set_device_force(d) != hipSuccess || hipMemGetInfo(&freeb, &totb) != hipSuccess) continue;
    out.push_back({(double)(totb - freeb) / 1073741824.0, (double)totb / 1073741824.0});
  }
  // Restoring is not tidiness: the caller is mid-load with a current device, and every allocation
  // after this would land on whichever card the loop finished on.
  return out;
}

std::vector<GpuDeviceDesc> gpu_devices() {
  std::vector<GpuDeviceDesc> out;
  for (int d : gfx12_devices()) {
    hipDeviceProp_t pr{};
    if (hipGetDeviceProperties(&pr, d) != hipSuccess) continue;
    GpuDeviceDesc g;
    g.name = pr.name;
    // gcnArchName carries feature suffixes (":sramecc+:xnack-"); only the base name is the arch.
    g.arch = std::string(pr.gcnArchName).substr(0, std::string(pr.gcnArchName).find(':'));
    char bus[32] = {};
    if (hipDeviceGetPCIBusId(bus, (int)sizeof bus, d) == hipSuccess) g.bus_id = bus;
    g.cus = (int)device_cus(d);
    g.vram_total_gib = (double)pr.totalGlobalMem / 1073741824.0;
    out.push_back(std::move(g));
  }
  return out;
}

} // namespace aff

// ---- amdnas-fixes weight-verify -------------------------------------------------------------------------------------
namespace {
uint64_t aff_wv_hash(const uint8_t* p, size_t n, uint64_t h) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w; std::memcpy(&w, p + i, 8);
    h ^= w; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29;
  }
  for (; i < n; ++i) { h ^= p[i]; h *= 0x100000001B3ull; }
  return h;
}
uint64_t aff_wv_digest_dev(const void* dptr, uint64_t bytes, std::vector<uint8_t>& stage) {
  uint64_t h = 0xCBF29CE484222325ull;
  const size_t chunk = 64u << 20;
  if (stage.size() < chunk) stage.resize(chunk);
  for (uint64_t off = 0; off < bytes; off += chunk) {
    const size_t n = (size_t)std::min<uint64_t>(chunk, bytes - off);
    if (hipMemcpy(stage.data(), (const uint8_t*)dptr + off, n, hipMemcpyDeviceToHost) != hipSuccess) return 0xDEADull;
    h = aff_wv_hash(stage.data(), n, h);
  }
  return h;
}
}  // namespace

uint64_t aff::DenseGpu::digest_weights(std::vector<std::pair<std::string, uint64_t>>* out) const {
  if (!impl_) return 0;
  aff::HipDeviceGuard dev_guard;
  static std::vector<uint8_t> stage;
  uint64_t total = 0;
  for (size_t i = 0; i < ent_.size(); ++i) {
    const Entry& e = ent_[i];
    for (size_t d = 0; d < impl_->dev.size() && d < kMaxRanks; ++d) {
      const Shard& sh = e.sh[d];
      if (!sh.data && sh.b12_sm) {
        (void)aff::aff_set_device_force(impl_->dev[d].id);
        const uint64_t sm_b = sh.nrows * sh.ncols;
        const uint64_t e4_b = sh.nrows * (sh.ncols / 2);
        const uint64_t me_b = sh.nrows * (sh.ncols / 32);
        const uint64_t eo_b = (sh.nrows + 1) * sizeof(uint32_t);
        out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " b12_sm",
                          aff_wv_digest_dev(sh.b12_sm, sm_b, stage));
        total += sm_b;
        out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " b12_exp4",
                          aff_wv_digest_dev(sh.b12_exp4, e4_b, stage));
        total += e4_b;
        out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " b12_mexp",
                          aff_wv_digest_dev(sh.b12_mexp, me_b, stage));
        total += me_b;
        if (sh.b12_esc_off) {
          out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " b12_esc_off",
                            aff_wv_digest_dev(sh.b12_esc_off, eo_b, stage));
          total += eo_b;
        }
        if (sh.b12_esc_col && sh.b12_n_esc) {
          const uint64_t ec_b = (uint64_t)sh.b12_n_esc * sizeof(uint16_t);
          out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " b12_esc_col",
                            aff_wv_digest_dev(sh.b12_esc_col, ec_b, stage));
          total += ec_b;
        }
        if (sh.b12_esc_val && sh.b12_n_esc) {
          const uint64_t ev_b = (uint64_t)sh.b12_n_esc * sizeof(uint16_t);
          out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " b12_esc_val",
                            aff_wv_digest_dev(sh.b12_esc_val, ev_b, stage));
          total += ev_b;
        }
        continue;
      }
      if (!sh.data && sh.fp8_data && sh.fp8_scales) {
        (void)aff::aff_set_device_force(impl_->dev[d].id);
        const uint64_t fp8_b = sh.nrows * sh.ncols;
        const uint64_t sc_b = sh.nrows * (sh.ncols / 128) * sizeof(uint16_t);
        out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " fp8_data",
                          aff_wv_digest_dev(sh.fp8_data, fp8_b, stage));
        total += fp8_b;
        out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " fp8_scales",
                          aff_wv_digest_dev(sh.fp8_scales, sc_b, stage));
        total += sc_b;
        continue;
      }
      if (!sh.data || !sh.data_bytes) continue;
      (void)aff::aff_set_device_force(impl_->dev[d].id);
      out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " data",
                        aff_wv_digest_dev(sh.data, sh.data_bytes, stage));
      total += sh.data_bytes;
      if (sh.scales && sh.scales_bytes) {
        out->emplace_back("ent" + std::to_string(i) + " rank" + std::to_string(d) + " scales",
                          aff_wv_digest_dev(sh.scales, sh.scales_bytes, stage));
        total += sh.scales_bytes;
      }
    }
  }
  return total;
}
