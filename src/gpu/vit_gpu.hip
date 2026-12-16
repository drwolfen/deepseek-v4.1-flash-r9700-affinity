#include "gpu/vit_gpu.h"
#include "gpu/hip_common.h"
#include "gpu/wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

using namespace aff;

constexpr uint32_t kVitE = AFF_VIT_E;               // 1024
constexpr uint32_t kVitF = AFF_VIT_F;               // 2816
constexpr uint32_t kVitH = AFF_VIT_HEADS;           // 16
constexpr uint32_t kVitD = AFF_VIT_HEAD_DIM;        // 64
constexpr uint32_t kVitQkv = AFF_VIT_QKV;           // 3072
constexpr uint32_t kVitInDim = AFF_VIT_IN_DIM;      // 9216
constexpr uint32_t kVitLlmDim = AFF_VIT_LLM_DIM;    // 5120
constexpr uint32_t kVitPatchK = AFF_VIT_PATCH_K;    // 588
constexpr uint32_t kVitBlocks = AFF_VIT_BLOCKS;     // 32
constexpr uint32_t kVitMlpChunk = 2048u;
constexpr uint32_t kVitAlignShards = 4u;
constexpr uint32_t kVitAlignShardRows = kVitLlmDim / kVitAlignShards;  // 1280

constexpr size_t kSlotBytes = 25u * 1024u * 1024u;  // 25 MiB per staging slot (> 24.51 MiB block)
constexpr size_t kMiscBytes = 256u * 1024u;         // 256 KiB for biases + norms + special tokens

constexpr float kRmsEps = 1e-6f;
constexpr float kInvSqrt2 = 0.7071067811865475244f;
constexpr float kAttnScale = 0.125f;                // 1 / sqrt(64)

static inline size_t align_up(size_t v, size_t a) {
  return (v + a - 1u) & ~(a - 1u);
}

static void set_err(char* err, size_t cap, const char* fmt, ...) {
  if (!err || cap == 0u) return;
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(err, cap, fmt, ap);
  va_end(ap);
}

static bool hip_ok(hipError_t e, const char* what, char* err, size_t err_cap) {
  if (e == hipSuccess) return true;
  set_err(err, err_cap, "%s: %s", what, hipGetErrorString(e));
  return false;
}

// Local device guard that uses HIP runtime directly so vit_gpu.hip links cleanly both inside
// libaff_gpu.a and in standalone HIP tests without pulling in vmem.hip TLS symbols.
struct VitDevGuard {
  int prev = -1;
  bool restore = false;
  explicit VitDevGuard(int dev) {
    if (hipGetDevice(&prev) == hipSuccess && prev >= 0 && prev != dev) {
      if (hipSetDevice(dev) == hipSuccess) restore = true;
    } else if (dev >= 0) {
      (void)hipSetDevice(dev);
    }
  }
  ~VitDevGuard() {
    if (restore && prev >= 0) (void)hipSetDevice(prev);
  }
  VitDevGuard(const VitDevGuard&) = delete;
  VitDevGuard& operator=(const VitDevGuard&) = delete;
};

struct VitRopeTheta {
  float t[16];
};

// Scratch layout shared between `vit_gpu_min_scratch_bytes` and `vit_gpu_forward_bf16`.
struct VitScratchLayout {
  size_t off_slot0;
  size_t off_slot1;
  size_t off_misc;
  size_t off_x;
  size_t off_x_norm;
  size_t off_union;
  // Phase 1a: patch embed
  size_t off_pixels;
  size_t off_patch_in;
  // Phase 1b: attention Q, K, V [H, N, 64]
  size_t off_q;
  size_t off_k;
  size_t off_v;
  // Phase 1c: MLP chunk [chunk, 5632] FP32 + [chunk, 2816] BF16
  size_t off_gu;
  size_t off_h_buf;
  // Phase 2: pixel unshuffle + aligner + packaged output
  size_t off_x_down;
  size_t off_a1;
  size_t off_out_dev;
  size_t total_bytes;
};

static VitScratchLayout compute_vit_layout(uint32_t hp, uint32_t wp) {
  VitScratchLayout L{};
  const size_t n = (size_t)hp * wp;
  const size_t hd = ((size_t)hp + 2u) / 3u;
  const size_t wd = ((size_t)wp + 2u) / 3u;
  const size_t m_grid = hd * wd;
  const size_t total_tokens = 1u + hd * (wd + 1u) + 1u;
  const size_t chunk_m = std::min<size_t>(n, kVitMlpChunk);

  L.off_slot0 = 0u;
  L.off_slot1 = kSlotBytes;
  L.off_misc = 2u * kSlotBytes;
  L.off_x = align_up(L.off_misc + kMiscBytes, 256u);
  L.off_x_norm = align_up(L.off_x + n * kVitE * sizeof(float), 256u);
  L.off_union = align_up(L.off_x_norm + n * kVitE * sizeof(uint16_t), 256u);

  // Union 1: Patch embed
  L.off_pixels = L.off_union;
  L.off_patch_in = align_up(L.off_pixels + n * kVitPatchK * sizeof(float), 256u);
  const size_t end_patch = align_up(L.off_patch_in + n * kVitPatchK * sizeof(uint16_t), 256u);

  // Union 2: Attention
  L.off_q = L.off_union;
  L.off_k = align_up(L.off_q + n * kVitE * sizeof(uint16_t), 256u);
  L.off_v = align_up(L.off_k + n * kVitE * sizeof(uint16_t), 256u);
  const size_t end_attn = align_up(L.off_v + n * kVitE * sizeof(uint16_t), 256u);

  // Union 3: MLP
  L.off_gu = L.off_union;
  L.off_h_buf = align_up(L.off_gu + chunk_m * (2u * kVitF) * sizeof(float), 256u);
  const size_t end_mlp = align_up(L.off_h_buf + chunk_m * kVitF * sizeof(uint16_t), 256u);

  // Union 4: Unshuffle + Aligner + Out
  L.off_x_down = L.off_union;
  L.off_a1 = align_up(L.off_x_down + m_grid * kVitInDim * sizeof(uint16_t), 256u);
  L.off_out_dev = align_up(L.off_a1 + m_grid * kVitLlmDim * sizeof(uint16_t), 256u);
  const size_t end_align = align_up(L.off_out_dev + total_tokens * kVitLlmDim * sizeof(float), 256u);

  L.total_bytes = std::max(std::max(end_patch, end_attn), std::max(end_mlp, end_align));
  return L;
}

// Per-device host-pinned staging + async streams/events (ZERO permanent VRAM).
struct VitDeviceCtx {
  std::mutex mu;
  bool init = false;
  hipStream_t compute_stream = nullptr;
  hipStream_t copy_stream = nullptr;
  hipEvent_t copy_done[2] = {nullptr, nullptr};
  hipEvent_t compute_done[2] = {nullptr, nullptr};
  uint8_t* host_slot[2] = {nullptr, nullptr};
};

VitDeviceCtx g_dev_ctx[kMaxGpuDevices];

static bool ensure_dev_ctx(int dev, VitDeviceCtx** out_ctx, char* err, size_t err_cap) {
  if (dev < 0 || dev >= kMaxGpuDevices) {
    set_err(err, err_cap, "vit_gpu: invalid device_id %d", dev);
    return false;
  }
  VitDeviceCtx& ctx = g_dev_ctx[dev];
  if (ctx.init) {
    *out_ctx = &ctx;
    return true;
  }
  if (!hip_ok(hipStreamCreateWithFlags(&ctx.compute_stream, hipStreamNonBlocking),
              "hipStreamCreateWithFlags(compute)", err, err_cap)) {
    return false;
  }
  if (!hip_ok(hipStreamCreateWithFlags(&ctx.copy_stream, hipStreamNonBlocking),
              "hipStreamCreateWithFlags(copy)", err, err_cap)) {
    return false;
  }
  for (int i = 0; i < 2; ++i) {
    if (!hip_ok(hipEventCreateWithFlags(&ctx.copy_done[i], hipEventDisableTiming),
                "hipEventCreateWithFlags(copy_done)", err, err_cap) ||
        !hip_ok(hipEventCreateWithFlags(&ctx.compute_done[i], hipEventDisableTiming),
                "hipEventCreateWithFlags(compute_done)", err, err_cap) ||
        !hip_ok(hipHostMalloc((void**)&ctx.host_slot[i], kSlotBytes, hipHostMallocDefault),
                "hipHostMalloc(host_slot)", err, err_cap)) {
      return false;
    }
  }
  ctx.init = true;
  *out_ctx = &ctx;
  return true;
}

// ---- Device helpers & kernels -----------------------------------------------------------------

__device__ __forceinline__ wmma::s8v load_frag_64(const uint16_t* __restrict__ lds,
                                                  uint32_t row0, uint32_t k0, uint32_t lane) {
  const uint32_t row = row0 + wmma::frag_c(lane);
  const uint32_t k = k0 + wmma::frag_k0(lane);
  const uint16_t* p = lds + row * 64u + ((((k >> 3) ^ (row & 7u))) << 3);
  const uint4 v = *(const uint4*)p;
  wmma::s8v f;
  f[0] = (short)(v.x & 0xffffu);
  f[1] = (short)(v.x >> 16);
  f[2] = (short)(v.y & 0xffffu);
  f[3] = (short)(v.y >> 16);
  f[4] = (short)(v.z & 0xffffu);
  f[5] = (short)(v.z >> 16);
  f[6] = (short)(v.w & 0xffffu);
  f[7] = (short)(v.w >> 16);
  return f;
}

__device__ __forceinline__ float gelu_erff(float x) {
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// Extract [H_px, W_px, 3] RGB FP32 into [N, 588] channel-major 14x14 patches in BF16.
__global__ __launch_bounds__(256) void vit_patch_extract_bf16_kernel(
    const float* __restrict__ pixels_f32, uint16_t* __restrict__ patch_in, uint32_t wp,
    uint32_t img_w, uint32_t n_patches) {
  const uint32_t total = n_patches * kVitPatchK;
  for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += gridDim.x * blockDim.x) {
    const uint32_t p = idx / kVitPatchK;
    const uint32_t k = idx - p * kVitPatchK;
    const uint32_t pr = p / wp;
    const uint32_t pc = p - pr * wp;
    const uint32_t c = k / 196u;
    const uint32_t rem = k - c * 196u;
    const uint32_t kh = rem / 14u;
    const uint32_t kw = rem - kh * 14u;
    const uint32_t y = pr * 14u + kh;
    const uint32_t x = pc * 14u + kw;
    patch_in[idx] = wmma::f32_to_bf16(pixels_f32[((size_t)y * img_w + x) * 3u + c]);
  }
}

enum VitGemmEpilogue {
  EPILOGUE_STORE_F32 = 0,
  EPILOGUE_ADD_RESIDUAL_F32 = 1,
  EPILOGUE_QKV_SPLIT_BF16 = 2,
  EPILOGUE_GELU_BF16 = 3,
  EPILOGUE_ALIGN_W2_F32 = 4,
};

// Computes Y[M_tok, N_out] = X[M_tok, K] @ W[N_out, K]^T (+ bias[N_out]) using 64x64x64 Wave32
// WMMA tiles. Both X and W are row-major BF16.
// Grid: x = ceil_div(N_out, 64), y = ceil_div(M_tok, 64). Block: 128 threads (4 Wave32 waves).
template <bool AlignedK, int Epilogue>
__global__ __launch_bounds__(128) void vit_gemm_bf16_kernel(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ bias, float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ out_q,
    uint16_t* __restrict__ out_k, uint16_t* __restrict__ out_v, uint32_t M_tok, uint32_t N_out,
    uint32_t K, uint32_t ld_out, uint32_t out_col_off, uint32_t wd) {
  __shared__ uint16_t s_a[64u * 64u];
  __shared__ uint16_t s_b[64u * 64u];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = tid >> 5;
  const uint32_t n0 = blockIdx.x * 64u;
  const uint32_t m0 = blockIdx.y * 64u;

  const uint32_t wm_wave = (wave >> 1) * 32u;
  const uint32_t wn_wave = (wave & 1u) * 32u;

  wmma::f8v acc[2][2];
#pragma unroll
  for (uint32_t i = 0; i < 2u; ++i)
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) acc[i][j] = wmma::acc_zero();

  const uint32_t row = tid >> 1;
  const uint32_t k_base = (tid & 1u) * 32u;
  const uint32_t grow_a = n0 + row;
  const uint32_t grow_b = m0 + row;
  const bool full_m = (m0 + 64u <= M_tok);
  const bool full_n = (n0 + 64u <= N_out);
  const bool full_k_64 = AlignedK && ((K & 63u) == 0u);

  for (uint32_t c0 = 0u; c0 < K; c0 += 64u) {
    const bool k_vec = AlignedK && (c0 + k_base + 32u <= K);

    // Stage W tile into s_a
    if ((full_n || grow_a < N_out) && (full_k_64 || k_vec)) {
      const uint4* src = (const uint4*)(W + (size_t)grow_a * K + c0 + k_base);
      uint16_t* dst = s_a + row * 64u;
#pragma unroll
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t k = k_base + g * 8u;
        *(uint4*)(dst + ((((k >> 3) ^ (row & 7u))) << 3)) = src[g];
      }
    } else {
      uint16_t* dst = s_a + row * 64u;
      const bool row_ok = grow_a < N_out;
      const uint16_t* w_row = row_ok ? (W + (size_t)grow_a * K + c0) : nullptr;
#pragma unroll 1
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t k = k_base + g * 8u;
        uint32_t d[4];
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
          const uint32_t kk = k + q * 2u;
          const uint16_t h0 = (row_ok && (c0 + kk) < K) ? w_row[kk] : (uint16_t)0;
          const uint16_t h1 = (row_ok && (c0 + kk + 1u) < K) ? w_row[kk + 1u] : (uint16_t)0;
          d[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
        }
        *(uint4*)(dst + ((((k >> 3) ^ (row & 7u))) << 3)) = make_uint4(d[0], d[1], d[2], d[3]);
      }
    }

    // Stage X tile into s_b
    if ((full_m || grow_b < M_tok) && (full_k_64 || k_vec)) {
      const uint4* src = (const uint4*)(X + (size_t)grow_b * K + c0 + k_base);
      uint16_t* dst = s_b + row * 64u;
#pragma unroll
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t k = k_base + g * 8u;
        *(uint4*)(dst + ((((k >> 3) ^ (row & 7u))) << 3)) = src[g];
      }
    } else {
      uint16_t* dst = s_b + row * 64u;
      const bool row_ok = grow_b < M_tok;
      const uint16_t* x_row = row_ok ? (X + (size_t)grow_b * K + c0) : nullptr;
#pragma unroll 1
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t k = k_base + g * 8u;
        uint32_t d[4];
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
          const uint32_t kk = k + q * 2u;
          const uint16_t h0 = (row_ok && (c0 + kk) < K) ? x_row[kk] : (uint16_t)0;
          const uint16_t h1 = (row_ok && (c0 + kk + 1u) < K) ? x_row[kk + 1u] : (uint16_t)0;
          d[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
        }
        *(uint4*)(dst + ((((k >> 3) ^ (row & 7u))) << 3)) = make_uint4(d[0], d[1], d[2], d[3]);
      }
    }

    lds_barrier();

#pragma unroll
    for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
      wmma::s8v af[2], bf[2];
#pragma unroll
      for (uint32_t i = 0; i < 2u; ++i) af[i] = load_frag_64(s_a, wm_wave + i * 16u, ks, lane);
#pragma unroll
      for (uint32_t j = 0; j < 2u; ++j) bf[j] = load_frag_64(s_b, wn_wave + j * 16u, ks, lane);
#pragma unroll
      for (uint32_t i = 0; i < 2u; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) acc[i][j] = wmma::mma_bf16(af[i], bf[j], acc[i][j]);
    }

    lds_barrier();
  }

  const uint32_t c = wmma::frag_c(lane);
#pragma unroll
  for (uint32_t i = 0; i < 2u; ++i) {
    const uint32_t feat_base = n0 + wm_wave + i * 16u;
#pragma unroll
    for (uint32_t t = 0; t < 8u; ++t) {
      const uint32_t feat = feat_base + wmma::acc_row(lane, t);
      if (feat >= N_out) continue;
      const float bval = bias ? wmma::bf16_to_f32(bias[feat]) : 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t tok = m0 + wn_wave + j * 16u + c;
        if (tok >= M_tok) continue;
        const float val = acc[i][j][t] + bval;
        if constexpr (Epilogue == EPILOGUE_STORE_F32) {
          out_f32[(size_t)tok * ld_out + out_col_off + feat] = val;
        } else if constexpr (Epilogue == EPILOGUE_ADD_RESIDUAL_F32) {
          out_f32[(size_t)tok * ld_out + out_col_off + feat] += val;
        } else if constexpr (Epilogue == EPILOGUE_QKV_SPLIT_BF16) {
          const uint32_t sec = feat >> 10;
          const uint32_t head = (feat >> 6) & 15u;
          const uint32_t dim = feat & 63u;
          uint16_t* dst = (sec == 0u) ? out_q : ((sec == 1u) ? out_k : out_v);
          dst[((size_t)head * M_tok + tok) * kVitD + dim] = wmma::f32_to_bf16(val);
        } else if constexpr (Epilogue == EPILOGUE_GELU_BF16) {
          out_bf16[(size_t)tok * ld_out + out_col_off + feat] =
              wmma::f32_to_bf16(gelu_erff(val));
        } else if constexpr (Epilogue == EPILOGUE_ALIGN_W2_F32) {
          const uint32_t r = tok / wd;
          const uint32_t col_rc = tok - r * wd;
          const uint32_t out_tok = 1u + r * (wd + 1u) + col_rc;
          out_f32[(size_t)out_tok * kVitLlmDim + out_col_off + feat] = val;
        }
      }
    }
  }
}

// RMSNorm over [N, 1024] FP32 -> BF16 (OutF32=false) or in-place FP32 (OutF32=true).
// Grid: N blocks, 256 threads/block (8 Wave32 waves).
template <bool OutF32>
__global__ __launch_bounds__(256) void vit_rmsnorm_kernel(
    float* __restrict__ x, uint16_t* __restrict__ out_bf16, const uint16_t* __restrict__ w) {
  __shared__ float s_red[8];
  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5;
  const uint32_t lane = tid & 31u;

  const float* x_row = x + (size_t)tok * kVitE;
  float v0 = x_row[tid];
  float v1 = x_row[tid + 256u];
  float v2 = x_row[tid + 512u];
  float v3 = x_row[tid + 768u];

  float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  sq = wave_reduce_add_dpp(sq);
  if (lane == 0u) s_red[wave] = sq;
  lds_barrier();

  if (wave == 0u) {
    float p = (lane < 8u) ? s_red[lane] : 0.0f;
    p = wave_reduce_add_dpp(p);
    if (lane == 0u) s_red[0] = rsqrtf(p * (1.0f / (float)kVitE) + kRmsEps);
  }
  lds_barrier();
  const float inv = s_red[0];

  const float o0 = v0 * inv * wmma::bf16_to_f32(w[tid]);
  const float o1 = v1 * inv * wmma::bf16_to_f32(w[tid + 256u]);
  const float o2 = v2 * inv * wmma::bf16_to_f32(w[tid + 512u]);
  const float o3 = v3 * inv * wmma::bf16_to_f32(w[tid + 768u]);

  if constexpr (OutF32) {
    float* dst = x + (size_t)tok * kVitE;
    dst[tid] = o0;
    dst[tid + 256u] = o1;
    dst[tid + 512u] = o2;
    dst[tid + 768u] = o3;
  } else {
    uint16_t* dst = out_bf16 + (size_t)tok * kVitE;
    dst[tid] = wmma::f32_to_bf16(o0);
    dst[tid + 256u] = wmma::f32_to_bf16(o1);
    dst[tid + 512u] = wmma::f32_to_bf16(o2);
    dst[tid + 768u] = wmma::f32_to_bf16(o3);
  }
}

// In-place 2D RoPE on head-major Q, K [16, N, 64] BF16.
// Split-half rotation: (kk, kk+32), kk=0..15 uses row pr, kk=16..31 uses col pc.
// Grid: ceil_div(N * 16, 4) blocks, 128 threads/block (4 waves = 4 (tok, head) pairs).
__global__ __launch_bounds__(128) void vit_rope_2d_inplace_bf16_kernel(
    uint16_t* __restrict__ Q, uint16_t* __restrict__ K, uint32_t N, uint32_t wp,
    VitRopeTheta theta) {
  const uint32_t wave_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t kk = threadIdx.x & 31u;
  const uint32_t total_pairs = N * kVitH;
  if (wave_global >= total_pairs) return;

  const uint32_t tok = wave_global / kVitH;
  const uint32_t h = wave_global - tok * kVitH;
  const uint32_t pr = tok / wp;
  const uint32_t pc = tok - pr * wp;

  const uint32_t pos = (kk < 16u) ? pr : pc;
  const float ang = (float)pos * theta.t[kk & 15u];
  float sn, cs;
  sincosf(ang, &sn, &cs);

  const size_t base = ((size_t)h * N + tok) * kVitD;
  const float q1 = wmma::bf16_to_f32(Q[base + kk]);
  const float q2 = wmma::bf16_to_f32(Q[base + 32u + kk]);
  Q[base + kk] = wmma::f32_to_bf16(q1 * cs - q2 * sn);
  Q[base + 32u + kk] = wmma::f32_to_bf16(q2 * cs + q1 * sn);

  const float k1 = wmma::bf16_to_f32(K[base + kk]);
  const float k2 = wmma::bf16_to_f32(K[base + 32u + kk]);
  K[base + kk] = wmma::f32_to_bf16(k1 * cs - k2 * sn);
  K[base + 32u + kk] = wmma::f32_to_bf16(k2 * cs + k1 * sn);
}

// Online-softmax FlashAttention for full bidirectional 16-head SDPA (D=64).
// Q, K, V are [16, N, 64] BF16; attn_out is [N, 1024] BF16.
// Grid: x = ceil_div(N, 64), y = 16. Block: 128 threads (4 Wave32 waves, 16 Q rows/wave).
__global__ __launch_bounds__(128) void vit_sdpa_flash_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V, uint16_t* __restrict__ attn_out, uint32_t N) {
  __shared__ uint16_t s_q[64u * 64u];
  __shared__ uint16_t s_kv[64u * 64u];
  __shared__ uint16_t s_p[64u * 64u];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = tid >> 5;
  const uint32_t q0 = blockIdx.x * 64u;
  const uint32_t h = blockIdx.y;

  const uint16_t* const q_head = Q + (size_t)h * N * kVitD;
  const uint16_t* const k_head = K + (size_t)h * N * kVitD;
  const uint16_t* const v_head = V + (size_t)h * N * kVitD;

  // Prologue: load Q[q0..q0+63][0..63] into s_q (XOR-swizzled).
  {
    const uint32_t row = tid >> 1;
    const uint32_t d_base = (tid & 1u) * 32u;
    uint16_t* dst = s_q + row * 64u;
    if (q0 + row < N) {
      const uint4* src = (const uint4*)(q_head + (size_t)(q0 + row) * kVitD + d_base);
#pragma unroll
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t d = d_base + g * 8u;
        *(uint4*)(dst + ((((d >> 3) ^ (row & 7u))) << 3)) = src[g];
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t d = d_base + g * 8u;
        *(uint4*)(dst + ((((d >> 3) ^ (row & 7u))) << 3)) = z;
      }
    }
  }
  lds_barrier();

  float m_state[8];
  float l_state[8];
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) {
    m_state[i] = -1e30f;
    l_state[i] = 0.0f;
  }
  wmma::f8v o_acc[4];
#pragma unroll
  for (uint32_t dt = 0; dt < 4u; ++dt) o_acc[dt] = wmma::acc_zero();

  const uint32_t c = wmma::frag_c(lane);
  const uint32_t hlf = lane >> 4;
  const uint32_t kv_row = tid >> 1;
  const uint32_t kv_dbase = (tid & 1u) * 32u;
  const uint32_t v_kloc = (tid & 31u) + ((tid >> 6) * 32u);
  const uint32_t v_dbase = ((tid >> 5) & 1u) * 32u;

  for (uint32_t kv0 = 0u; kv0 < N; kv0 += 64u) {
    // Load K[kv0..kv0+63][0..63] into s_kv.
    {
      uint16_t* dst = s_kv + kv_row * 64u;
      if (kv0 + kv_row < N) {
        const uint4* src = (const uint4*)(k_head + (size_t)(kv0 + kv_row) * kVitD + kv_dbase);
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) {
          const uint32_t d = kv_dbase + g * 8u;
          *(uint4*)(dst + ((((d >> 3) ^ (kv_row & 7u))) << 3)) = src[g];
        }
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) {
          const uint32_t d = kv_dbase + g * 8u;
          *(uint4*)(dst + ((((d >> 3) ^ (kv_row & 7u))) << 3)) = z;
        }
      }
    }
    lds_barrier();

    // S = Q @ K^T (16x64 per wave = 4 16x16 tiles).
    wmma::f8v s_acc[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) s_acc[j] = wmma::acc_zero();
#pragma unroll
    for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
      const wmma::s8v qf = load_frag_64(s_q, wave * 16u, ks, lane);
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const wmma::s8v kf = load_frag_64(s_kv, j * 16u, ks, lane);
        s_acc[j] = wmma::mma_bf16(qf, kf, s_acc[j]);
      }
    }

    // Online softmax update & write P to s_p (before overwriting s_kv with V^T).
    {
      const uint32_t c_lo = c & 7u;
      const uint32_t c_hi = c >> 3;
#pragma unroll 1
      for (uint32_t idx = 0; idx < 8u; ++idx) {
        const float s0 = (kv0 + 0u + c < N) ? (s_acc[0][idx] * kAttnScale) : -1e30f;
        const float s1 = (kv0 + 16u + c < N) ? (s_acc[1][idx] * kAttnScale) : -1e30f;
        const float s2 = (kv0 + 32u + c < N) ? (s_acc[2][idx] * kAttnScale) : -1e30f;
        const float s3 = (kv0 + 48u + c < N) ? (s_acc[3][idx] * kAttnScale) : -1e30f;

        float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        mx = fmaxf(mx, dpp_xor_lane<8u>(mx));
        mx = fmaxf(mx, dpp_xor_lane<4u>(mx));
        mx = fmaxf(mx, dpp_xor_lane<2u>(mx));
        mx = fmaxf(mx, dpp_xor_lane<1u>(mx));

        const float m_old = m_state[idx];
        const float m_new = (kv0 == 0u) ? mx : fmaxf(m_old, mx);
        const float alpha = (kv0 == 0u) ? 0.0f : expf(m_old - m_new);
#pragma unroll
        for (uint32_t dt = 0; dt < 4u; ++dt) o_acc[dt][idx] *= alpha;

        const float p0 = (kv0 + 0u + c < N) ? expf(s0 - m_new) : 0.0f;
        const float p1 = (kv0 + 16u + c < N) ? expf(s1 - m_new) : 0.0f;
        const float p2 = (kv0 + 32u + c < N) ? expf(s2 - m_new) : 0.0f;
        const float p3 = (kv0 + 48u + c < N) ? expf(s3 - m_new) : 0.0f;

        float ps = p0 + p1 + p2 + p3;
        ps += dpp_xor_lane<8u>(ps);
        ps += dpp_xor_lane<4u>(ps);
        ps += dpp_xor_lane<2u>(ps);
        ps += dpp_xor_lane<1u>(ps);

        l_state[idx] = l_state[idx] * alpha + ps;
        m_state[idx] = m_new;

        const uint32_t prow = wave * 16u + hlf * 8u + idx;
        const uint32_t row_sw = prow & 7u;
        uint16_t* const sp_row = s_p + prow * 64u;
        sp_row[(((0u + c_hi) ^ row_sw) << 3) | c_lo] = wmma::f32_to_bf16(p0);
        sp_row[(((2u + c_hi) ^ row_sw) << 3) | c_lo] = wmma::f32_to_bf16(p1);
        sp_row[(((4u + c_hi) ^ row_sw) << 3) | c_lo] = wmma::f32_to_bf16(p2);
        sp_row[(((6u + c_hi) ^ row_sw) << 3) | c_lo] = wmma::f32_to_bf16(p3);
      }
    }

    lds_barrier();

    // Load V from global and store transposed V^T[d][k] into s_kv.
    {
      uint4 v_regs[4];
      if (kv0 + v_kloc < N) {
        const uint4* vsrc = (const uint4*)(v_head + (size_t)(kv0 + v_kloc) * kVitD + v_dbase);
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) v_regs[g] = vsrc[g];
      } else {
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) v_regs[g] = make_uint4(0u, 0u, 0u, 0u);
      }
      const uint32_t k_lo = v_kloc & 7u;
      const uint32_t k_hi = v_kloc >> 3;
#pragma unroll
      for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t words[4] = {v_regs[g].x, v_regs[g].y, v_regs[g].z, v_regs[g].w};
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
          const uint32_t d0 = v_dbase + g * 8u + q * 2u;
          const uint32_t d1 = d0 + 1u;
          s_kv[d0 * 64u + (((k_hi ^ (d0 & 7u)) << 3) | k_lo)] = (uint16_t)(words[q] & 0xffffu);
          s_kv[d1 * 64u + (((k_hi ^ (d1 & 7u)) << 3) | k_lo)] = (uint16_t)(words[q] >> 16);
        }
      }
    }

    lds_barrier();

    // O += P @ V
#pragma unroll
    for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
      const wmma::s8v pf = load_frag_64(s_p, wave * 16u, ks, lane);
#pragma unroll
      for (uint32_t dt = 0; dt < 4u; ++dt) {
        const wmma::s8v vf = load_frag_64(s_kv, dt * 16u, ks, lane);
        o_acc[dt] = wmma::mma_bf16(pf, vf, o_acc[dt]);
      }
    }

    lds_barrier();
  }

#pragma unroll
  for (uint32_t idx = 0; idx < 8u; ++idx) {
    const uint32_t q_row = q0 + wave * 16u + wmma::acc_row(lane, idx);
    if (q_row < N) {
      const float inv_l = (l_state[idx] > 0.0f) ? (1.0f / l_state[idx]) : 0.0f;
      uint16_t* const out_row = attn_out + (size_t)q_row * kVitE + h * kVitD;
#pragma unroll
      for (uint32_t dt = 0; dt < 4u; ++dt) {
        out_row[dt * 16u + c] = wmma::f32_to_bf16(o_acc[dt][idx] * inv_l);
      }
    }
  }
}

// SwiGLU activation: gu[chunk_m, 5632] FP32 -> h_buf[chunk_m, 2816] BF16.
__global__ __launch_bounds__(256) void vit_swiglu_bf16_kernel(
    const float* __restrict__ gu, uint16_t* __restrict__ h_buf, uint32_t chunk_m) {
  const uint32_t total = chunk_m * kVitF;
  for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += gridDim.x * blockDim.x) {
    const uint32_t row = idx / kVitF;
    const uint32_t d = idx - row * kVitF;
    const float gate = gu[(size_t)row * (2u * kVitF) + d];
    const float up = gu[(size_t)row * (2u * kVitF) + kVitF + d];
    const float silu = gate / (1.0f + expf(-gate));
    h_buf[idx] = wmma::f32_to_bf16(silu * up);
  }
}

// 3x3 channel-major pixel unshuffle: x_final[hp*wp, 1024] FP32 -> x_down[hd*wd, 9216] BF16.
// Grid: (9216/256 = 36, hd * wd), Block: 256.
__global__ __launch_bounds__(256) void vit_unshuffle_3x3_bf16_kernel(
    const float* __restrict__ x_final, uint16_t* __restrict__ x_down, uint32_t hp, uint32_t wp,
    uint32_t wd) {
  const uint32_t rc = blockIdx.y;
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= kVitInDim) return;

  const uint32_t r = rc / wd;
  const uint32_t c = rc - r * wd;
  const uint32_t ch = col / 9u;
  const uint32_t sub = col - ch * 9u;
  const uint32_t dr = sub / 3u;
  const uint32_t dc = sub - dr * 3u;
  const uint32_t pr = r * 3u + dr;
  const uint32_t pc = c * 3u + dc;

  const float val = (pr < hp && pc < wp) ? x_final[((size_t)pr * wp + pc) * kVitE + ch] : 0.0f;
  x_down[(size_t)rc * kVitInDim + col] = wmma::f32_to_bf16(val);
}

// Package image_start, image_nl (per row), and image_end BF16 -> FP32 into out_dev.
// Grid: x = 5120 / 256 = 20, y = 2 + hd (row 0=start, 1..hd=newline rows, hd+1=end).
__global__ __launch_bounds__(256) void vit_package_special_tokens_kernel(
    float* __restrict__ out_dev, const uint16_t* __restrict__ img_start,
    const uint16_t* __restrict__ img_end, const uint16_t* __restrict__ img_nl, uint32_t hd,
    uint32_t wd) {
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t which = blockIdx.y;
  if (d >= kVitLlmDim) return;

  if (which == 0u) {
    out_dev[d] = wmma::bf16_to_f32(img_start[d]);
  } else if (which <= hd) {
    const uint32_t r = which - 1u;
    const uint32_t tok = 1u + r * (wd + 1u) + wd;
    out_dev[(size_t)tok * kVitLlmDim + d] = wmma::bf16_to_f32(img_nl[d]);
  } else {
    const uint32_t tok = 1u + hd * (wd + 1u);
    out_dev[(size_t)tok * kVitLlmDim + d] = wmma::bf16_to_f32(img_end[d]);
  }
}

// ---- Host packing & dispatch helpers ----------------------------------------------------------

struct BlockSlotPtrs {
  const uint16_t* norm1_w;
  const uint16_t* wqkv_w;
  const uint16_t* wqkv_b;
  const uint16_t* wo_w;
  const uint16_t* wo_b;
  const uint16_t* norm2_w;
  const uint16_t* mlp_w1_w;
  const uint16_t* mlp_w2_w;
  size_t total_bytes;
};

static BlockSlotPtrs block_slot_layout(uint8_t* dev_base) {
  BlockSlotPtrs p{};
  size_t off = 0u;
  auto take = [&](size_t elems) -> const uint16_t* {
    const uint16_t* ptr = reinterpret_cast<const uint16_t*>(dev_base + off);
    off += elems * sizeof(uint16_t);
    return ptr;
  };
  p.norm1_w = take(kVitE);
  p.wqkv_w = take((size_t)kVitQkv * kVitE);
  p.wqkv_b = take(kVitQkv);
  p.wo_w = take((size_t)kVitE * kVitE);
  p.wo_b = take(kVitE);
  p.norm2_w = take(kVitE);
  p.mlp_w1_w = take((size_t)(2u * kVitF) * kVitE);
  p.mlp_w2_w = take((size_t)kVitE * kVitF);
  p.total_bytes = off;
  return p;
}

static size_t pack_block_to_host(const VitGpuBlockWeights& bw, uint8_t* dst) {
  size_t off = 0u;
  auto push = [&](const uint16_t* src, size_t elems) {
    const size_t bytes = elems * sizeof(uint16_t);
    std::memcpy(dst + off, src, bytes);
    off += bytes;
  };
  push(bw.norm1_w, kVitE);
  push(bw.wqkv_w, (size_t)kVitQkv * kVitE);
  push(bw.wqkv_b, kVitQkv);
  push(bw.wo_w, (size_t)kVitE * kVitE);
  push(bw.wo_b, kVitE);
  push(bw.norm2_w, kVitE);
  push(bw.mlp_w1_w, (size_t)(2u * kVitF) * kVitE);
  push(bw.mlp_w2_w, (size_t)kVitE * kVitF);
  return off;
}

struct MiscWeightPtrs {
  const uint16_t* patch_b;
  const uint16_t* post_norm_w;
  const uint16_t* align_w1_b;
  const uint16_t* align_w2_b;
  const uint16_t* image_start;
  const uint16_t* image_end;
  const uint16_t* image_nl;
  size_t total_bytes;
};

static MiscWeightPtrs misc_weight_layout(uint8_t* dev_base) {
  MiscWeightPtrs p{};
  size_t off = 0u;
  auto take = [&](size_t elems) -> const uint16_t* {
    const uint16_t* ptr = reinterpret_cast<const uint16_t*>(dev_base + off);
    off += elems * sizeof(uint16_t);
    return ptr;
  };
  p.patch_b = take(kVitE);
  p.post_norm_w = take(kVitE);
  p.align_w1_b = take(kVitLlmDim);
  p.align_w2_b = take(kVitLlmDim);
  p.image_start = take(kVitLlmDim);
  p.image_end = take(kVitLlmDim);
  p.image_nl = take(kVitLlmDim);
  p.total_bytes = off;
  return p;
}

static size_t pack_misc_to_host(const VitGpuWeights& w, uint8_t* dst) {
  size_t off = 0u;
  auto push = [&](const uint16_t* src, size_t elems) {
    const size_t bytes = elems * sizeof(uint16_t);
    std::memcpy(dst + off, src, bytes);
    off += bytes;
  };
  push(w.patch_b, kVitE);
  push(w.post_norm_w, kVitE);
  push(w.align_w1_b, kVitLlmDim);
  push(w.align_w2_b, kVitLlmDim);
  push(w.image_start, kVitLlmDim);
  push(w.image_end, kVitLlmDim);
  push(w.image_nl, kVitLlmDim);
  return off;
}

static bool validate_weights(const VitGpuWeights* w, char* err, size_t err_cap) {
  if (!w) {
    set_err(err, err_cap, "vit_gpu: VitGpuWeights is null");
    return false;
  }
  if (!w->patch_w || !w->patch_b || !w->post_norm_w || !w->align_w1_w || !w->align_w1_b ||
      !w->align_w2_w || !w->align_w2_b || !w->image_start || !w->image_end || !w->image_nl) {
    set_err(err, err_cap, "vit_gpu: top-level weight pointer is null");
    return false;
  }
  for (uint32_t i = 0; i < kVitBlocks; ++i) {
    const VitGpuBlockWeights& b = w->blocks[i];
    if (!b.norm1_w || !b.wqkv_w || !b.wqkv_b || !b.wo_w || !b.wo_b || !b.norm2_w ||
        !b.mlp_w1_w || !b.mlp_w2_w) {
      set_err(err, err_cap, "vit_gpu: block %u has null weight pointer", i);
      return false;
    }
  }
  return true;
}

}  // namespace

extern "C" size_t vit_gpu_min_scratch_bytes(uint32_t hp, uint32_t wp) {
  if (hp == 0u || wp == 0u) return 0u;
  return compute_vit_layout(hp, wp).total_bytes;
}

extern "C" bool vit_gpu_warmup(int device_id, char* err, size_t err_cap) {
  hipDeviceProp_t prop{};
  if (!hip_ok(hipGetDeviceProperties(&prop, device_id), "hipGetDeviceProperties", err, err_cap)) {
    return false;
  }
  const size_t arch_len = std::strlen(AFF_GPU_ARCH);
  if (std::strncmp(prop.gcnArchName, AFF_GPU_ARCH, arch_len) != 0 ||
      (prop.gcnArchName[arch_len] != '\0' && prop.gcnArchName[arch_len] != ':')) {
    set_err(err, err_cap, "vit_gpu: device %d (%s) is not %s",
            device_id, prop.gcnArchName, AFF_GPU_ARCH);
    return false;
  }
  if (prop.warpSize != kWave) {
    set_err(err, err_cap, "vit_gpu: device %d warpSize=%d (expected %d)",
            device_id, prop.warpSize, kWave);
    return false;
  }
  VitDevGuard dev_guard(device_id);
  VitDeviceCtx* ctx = nullptr;
  if (!ensure_dev_ctx(device_id, &ctx, err, err_cap)) return false;
  std::lock_guard<std::mutex> lock(ctx->mu);
  return true;
}

extern "C" bool vit_gpu_forward_bf16(int device_id, const VitGpuWeights* w,
                                     const float* pixels_f32, uint32_t width, uint32_t height,
                                     float* out_f32, uint32_t* out_ntok,
                                     void* gpu_scratch, size_t gpu_scratch_bytes,
                                     char* err, size_t err_cap) {
  using Clock = std::chrono::steady_clock;
  const char* prof_env = std::getenv("AFF_VIT_PROFILE");
  const bool prof = prof_env && *prof_env && std::strcmp(prof_env, "0") != 0;
  const auto t_start = prof ? Clock::now() : Clock::time_point{};
  if (!validate_weights(w, err, err_cap)) return false;
  if (!pixels_f32 || !out_f32 || !out_ntok) {
    set_err(err, err_cap, "vit_gpu: null input/output pointer");
    return false;
  }
  if (width == 0u || height == 0u || (width % 14u) != 0u || (height % 14u) != 0u) {
    set_err(err, err_cap, "vit_gpu: invalid dimensions %ux%u (must be positive multiples of 14)",
            width, height);
    return false;
  }

  const uint32_t hp = height / 14u;
  const uint32_t wp = width / 14u;
  const uint32_t N = hp * wp;
  const uint32_t hd = (hp + 2u) / 3u;
  const uint32_t wd = (wp + 2u) / 3u;
  const uint32_t m_grid = hd * wd;
  const uint32_t total_tokens = 1u + hd * (wd + 1u) + 1u;

  const VitScratchLayout L = compute_vit_layout(hp, wp);
  if (gpu_scratch && gpu_scratch_bytes < L.total_bytes) {
    set_err(err, err_cap, "vit_gpu: scratch buffer too small (%zu < %zu bytes)",
            gpu_scratch_bytes, L.total_bytes);
    return false;
  }

  hipDeviceProp_t prop{};
  if (!hip_ok(hipGetDeviceProperties(&prop, device_id), "hipGetDeviceProperties", err, err_cap)) {
    return false;
  }
  const size_t arch_len = std::strlen(AFF_GPU_ARCH);
  if (std::strncmp(prop.gcnArchName, AFF_GPU_ARCH, arch_len) != 0 ||
      (prop.gcnArchName[arch_len] != '\0' && prop.gcnArchName[arch_len] != ':')) {
    set_err(err, err_cap, "vit_gpu: device %d (%s) is not %s",
            device_id, prop.gcnArchName, AFF_GPU_ARCH);
    return false;
  }
  if (prop.warpSize != kWave) {
    set_err(err, err_cap, "vit_gpu: device %d warpSize=%d (expected %d)",
            device_id, prop.warpSize, kWave);
    return false;
  }

  VitDevGuard dev_guard(device_id);
  VitDeviceCtx* ctx = nullptr;
  if (!ensure_dev_ctx(device_id, &ctx, err, err_cap)) return false;
  std::lock_guard<std::mutex> lock(ctx->mu);
  const auto t_ctx = prof ? Clock::now() : Clock::time_point{};

  uint8_t* owned_scratch = nullptr;
  if (!gpu_scratch) {
    if (!hip_ok(hipMalloc(&owned_scratch, L.total_bytes), "hipMalloc(vit_scratch)", err, err_cap)) {
      return false;
    }
  }
  hipStream_t compute_st = ctx->compute_stream;
  hipStream_t copy_st = ctx->copy_stream;
  struct ScratchGuard {
    uint8_t* ptr;
    hipStream_t st_a;
    hipStream_t st_b;
    ~ScratchGuard() {
      if (ptr) {
        (void)hipStreamSynchronize(st_a);
        (void)hipStreamSynchronize(st_b);
        (void)hipFree(ptr);
      }
    }
  } scratch_guard{owned_scratch, compute_st, copy_st};

  uint8_t* const base = gpu_scratch ? static_cast<uint8_t*>(gpu_scratch) : owned_scratch;
  uint8_t* const dev_slot[2] = {base + L.off_slot0, base + L.off_slot1};
  uint8_t* const dev_misc = base + L.off_misc;
  float* const d_x = reinterpret_cast<float*>(base + L.off_x);
  uint16_t* const d_x_norm = reinterpret_cast<uint16_t*>(base + L.off_x_norm);
  float* const d_pixels = reinterpret_cast<float*>(base + L.off_pixels);
  uint16_t* const d_patch_in = reinterpret_cast<uint16_t*>(base + L.off_patch_in);
  uint16_t* const d_q = reinterpret_cast<uint16_t*>(base + L.off_q);
  uint16_t* const d_k = reinterpret_cast<uint16_t*>(base + L.off_k);
  uint16_t* const d_v = reinterpret_cast<uint16_t*>(base + L.off_v);
  float* const d_gu = reinterpret_cast<float*>(base + L.off_gu);
  uint16_t* const d_h_buf = reinterpret_cast<uint16_t*>(base + L.off_h_buf);
  uint16_t* const d_x_down = reinterpret_cast<uint16_t*>(base + L.off_x_down);
  uint16_t* const d_a1 = reinterpret_cast<uint16_t*>(base + L.off_a1);
  float* const d_out = reinterpret_cast<float*>(base + L.off_out_dev);

  // 1. Upload misc small weights + pixels + patch_w.
  const MiscWeightPtrs misc = misc_weight_layout(dev_misc);
  const size_t misc_bytes = pack_misc_to_host(*w, ctx->host_slot[0]);
  if (!hip_ok(hipMemcpyAsync(dev_misc, ctx->host_slot[0], misc_bytes, hipMemcpyHostToDevice,
                             copy_st),
              "H2D(misc)", err, err_cap)) {
    return false;
  }
  if (!hip_ok(hipMemcpyAsync(d_pixels, pixels_f32, (size_t)width * height * 3u * sizeof(float),
                             hipMemcpyHostToDevice, copy_st),
              "H2D(pixels)", err, err_cap)) {
    return false;
  }
  if (!hip_ok(hipEventRecord(ctx->copy_done[0], copy_st), "hipEventRecord(misc_pixels)", err,
              err_cap)) {
    return false;
  }
  if (!hip_ok(hipStreamWaitEvent(compute_st, ctx->copy_done[0], 0), "wait(misc_pixels)", err,
              err_cap)) {
    return false;
  }

  // Extract 14x14x3 patches on compute_stream while patch_w H2D runs on copy_stream into slot 1.
  const uint32_t patch_elems = N * kVitPatchK;
  const uint32_t patch_blocks = std::min<uint32_t>((patch_elems + 255u) / 256u, 4096u);
  hipLaunchKernelGGL(vit_patch_extract_bf16_kernel, dim3(patch_blocks), dim3(256u), 0, compute_st,
                     d_pixels, d_patch_in, wp, width, N);

  const size_t patch_w_bytes = (size_t)kVitE * kVitPatchK * sizeof(uint16_t);
  std::memcpy(ctx->host_slot[1], w->patch_w, patch_w_bytes);
  if (!hip_ok(hipMemcpyAsync(dev_slot[1], ctx->host_slot[1], patch_w_bytes, hipMemcpyHostToDevice,
                             copy_st),
              "H2D(patch_w)", err, err_cap) ||
      !hip_ok(hipEventRecord(ctx->copy_done[1], copy_st), "event(patch_w)", err, err_cap) ||
      !hip_ok(hipStreamWaitEvent(compute_st, ctx->copy_done[1], 0), "wait(patch_w)", err,
              err_cap)) {
    return false;
  }

  // Wait for misc DMA from host_slot[0] before packing block 0 into host_slot[0].
  if (!hip_ok(hipEventSynchronize(ctx->copy_done[0]), "sync(misc_host_slot)", err, err_cap)) {
    return false;
  }
  const size_t blk0_bytes = pack_block_to_host(w->blocks[0], ctx->host_slot[0]);
  if (!hip_ok(hipMemcpyAsync(dev_slot[0], ctx->host_slot[0], blk0_bytes, hipMemcpyHostToDevice,
                             copy_st),
              "H2D(block0)", err, err_cap) ||
      !hip_ok(hipEventRecord(ctx->copy_done[0], copy_st), "event(block0)", err, err_cap)) {
    return false;
  }

  // Patch projection GEMM: [N, 588] x [1024, 588]^T + patch_b -> d_x [N, 1024] FP32.
  {
    const dim3 grid((kVitE + 63u) / 64u, (N + 63u) / 64u);
    hipLaunchKernelGGL((vit_gemm_bf16_kernel<false, EPILOGUE_STORE_F32>), grid, dim3(128u), 0,
                       compute_st, reinterpret_cast<const uint16_t*>(dev_slot[1]), d_patch_in,
                       misc.patch_b, d_x, nullptr, nullptr, nullptr, nullptr, N, kVitE, kVitPatchK,
                       kVitE, 0u, 0u);
  }
  if (!hip_ok(hipEventRecord(ctx->compute_done[1], compute_st), "event(patch_done)", err,
              err_cap)) {
    return false;
  }

  // Wait for patch_w DMA from host_slot[1] before packing block 1 into host_slot[1].
  if (!hip_ok(hipEventSynchronize(ctx->copy_done[1]), "sync(patch_w_host_slot)", err, err_cap)) {
    return false;
  }
  const size_t blk1_bytes = pack_block_to_host(w->blocks[1], ctx->host_slot[1]);
  if (!hip_ok(hipStreamWaitEvent(copy_st, ctx->compute_done[1], 0), "wait(patch_done)", err,
              err_cap) ||
      !hip_ok(hipMemcpyAsync(dev_slot[1], ctx->host_slot[1], blk1_bytes, hipMemcpyHostToDevice,
                             copy_st),
              "H2D(block1)", err, err_cap) ||
      !hip_ok(hipEventRecord(ctx->copy_done[1], copy_st), "event(block1)", err, err_cap)) {
    return false;
  }

  VitRopeTheta rope_theta{};
  for (uint32_t j = 0; j < 16u; ++j) {
    rope_theta.t[j] = std::pow(10000.0f, -2.0f * (float)j / 32.0f);
  }

  // 2. 32 ViT blocks with double-buffered overlapped H2D streaming.
  for (uint32_t blk = 0u; blk < kVitBlocks; ++blk) {
    const int slot = (int)(blk & 1u);
    const BlockSlotPtrs bw = block_slot_layout(dev_slot[slot]);

    if (!hip_ok(hipStreamWaitEvent(compute_st, ctx->copy_done[slot], 0), "wait(block_copy)", err,
                err_cap)) {
      return false;
    }

    // a. Pre-norm 1 -> d_x_norm [N, 1024] BF16
    hipLaunchKernelGGL((vit_rmsnorm_kernel<false>), dim3(N), dim3(256u), 0, compute_st, d_x,
                       d_x_norm, bw.norm1_w);

    // b. QKV projection + bias -> head-major Q, K, V [16, N, 64] BF16
    {
      const dim3 grid((kVitQkv + 63u) / 64u, (N + 63u) / 64u);
      hipLaunchKernelGGL((vit_gemm_bf16_kernel<true, EPILOGUE_QKV_SPLIT_BF16>), grid, dim3(128u), 0,
                         compute_st, bw.wqkv_w, d_x_norm, bw.wqkv_b, nullptr, nullptr, d_q, d_k,
                         d_v, N, kVitQkv, kVitE, 0u, 0u, 0u);
    }

    // c. 2D RoPE in-place on Q, K
    {
      const uint32_t rope_blocks = (N * kVitH + 3u) / 4u;
      hipLaunchKernelGGL(vit_rope_2d_inplace_bf16_kernel, dim3(rope_blocks), dim3(128u), 0,
                         compute_st, d_q, d_k, N, wp, rope_theta);
    }

    // d. Online-softmax FlashAttention -> reuse d_x_norm as attn_out [N, 1024] BF16
    {
      const dim3 grid((N + 63u) / 64u, kVitH);
      hipLaunchKernelGGL(vit_sdpa_flash_kernel, grid, dim3(128u), 0, compute_st, d_q, d_k, d_v,
                         d_x_norm, N);
    }

    // e. Attention output projection + bias + residual -> d_x += attn_out @ wo_w^T + wo_b
    {
      const dim3 grid((kVitE + 63u) / 64u, (N + 63u) / 64u);
      hipLaunchKernelGGL((vit_gemm_bf16_kernel<true, EPILOGUE_ADD_RESIDUAL_F32>), grid, dim3(128u),
                         0, compute_st, bw.wo_w, d_x_norm, bw.wo_b, d_x, nullptr, nullptr, nullptr,
                         nullptr, N, kVitE, kVitE, kVitE, 0u, 0u);
    }

    // f. Pre-norm 2 -> d_x_norm [N, 1024] BF16
    hipLaunchKernelGGL((vit_rmsnorm_kernel<false>), dim3(N), dim3(256u), 0, compute_st, d_x,
                       d_x_norm, bw.norm2_w);

    // g. SwiGLU MLP (chunked over M <= 2048 so peak scratch stays <= 165 MiB)
    for (uint32_t row0 = 0u; row0 < N; row0 += kVitMlpChunk) {
      const uint32_t chunk_m = std::min<uint32_t>(kVitMlpChunk, N - row0);
      const uint16_t* x_chunk = d_x_norm + (size_t)row0 * kVitE;
      float* x_out_chunk = d_x + (size_t)row0 * kVitE;

      {
        const dim3 grid((2u * kVitF + 63u) / 64u, (chunk_m + 63u) / 64u);
        hipLaunchKernelGGL((vit_gemm_bf16_kernel<true, EPILOGUE_STORE_F32>), grid, dim3(128u), 0,
                           compute_st, bw.mlp_w1_w, x_chunk, nullptr, d_gu, nullptr, nullptr,
                           nullptr, nullptr, chunk_m, 2u * kVitF, kVitE, 2u * kVitF, 0u, 0u);
      }
      {
        const uint32_t sw_elems = chunk_m * kVitF;
        const uint32_t sw_blocks = std::min<uint32_t>((sw_elems + 255u) / 256u, 4096u);
        hipLaunchKernelGGL(vit_swiglu_bf16_kernel, dim3(sw_blocks), dim3(256u), 0, compute_st,
                           d_gu, d_h_buf, chunk_m);
      }
      {
        const dim3 grid((kVitE + 63u) / 64u, (chunk_m + 63u) / 64u);
        hipLaunchKernelGGL((vit_gemm_bf16_kernel<true, EPILOGUE_ADD_RESIDUAL_F32>), grid,
                           dim3(128u), 0, compute_st, bw.mlp_w2_w, d_h_buf, nullptr, x_out_chunk,
                           nullptr, nullptr, nullptr, nullptr, chunk_m, kVitE, kVitF, kVitE, 0u,
                           0u);
      }
    }

    if (!hip_ok(hipEventRecord(ctx->compute_done[slot], compute_st), "event(block_compute)", err,
                err_cap)) {
      return false;
    }

    // Overlap pack + H2D for block (blk + 2) into this same slot.
    if (blk + 2u < kVitBlocks) {
      if (!hip_ok(hipEventSynchronize(ctx->copy_done[slot]), "sync(copy_slot_reuse)", err,
                  err_cap)) {
        return false;
      }
      const size_t nxt_bytes = pack_block_to_host(w->blocks[blk + 2u], ctx->host_slot[slot]);
      if (!hip_ok(hipStreamWaitEvent(copy_st, ctx->compute_done[slot], 0), "wait(slot_free)", err,
                  err_cap) ||
          !hip_ok(hipMemcpyAsync(dev_slot[slot], ctx->host_slot[slot], nxt_bytes,
                                 hipMemcpyHostToDevice, copy_st),
                  "H2D(next_block)", err, err_cap) ||
          !hip_ok(hipEventRecord(ctx->copy_done[slot], copy_st), "event(next_block)", err,
                  err_cap)) {
        return false;
      }
    }
  }

  // 3. Final RMSNorm (in-place on d_x FP32) + 3x3 pixel unshuffle -> d_x_down [M_grid, 9216] BF16.
  hipLaunchKernelGGL((vit_rmsnorm_kernel<true>), dim3(N), dim3(256u), 0, compute_st, d_x, nullptr,
                     misc.post_norm_w);
  hipLaunchKernelGGL(vit_unshuffle_3x3_bf16_kernel, dim3(kVitInDim / 256u, m_grid), dim3(256u), 0,
                     compute_st, d_x, d_x_down, hp, wp, wd);

  // 4 & 5. Aligner W1 + W2 (8 x 1280-row shards, double-buffered H2D overlapped with compute).
  const size_t w1_shard_elems = (size_t)kVitAlignShardRows * kVitInDim;
  const size_t w1_shard_bytes = w1_shard_elems * sizeof(uint16_t);
  const size_t w2_shard_elems = (size_t)kVitAlignShardRows * kVitLlmDim;
  const size_t w2_shard_bytes = w2_shard_elems * sizeof(uint16_t);
  constexpr uint32_t kTotalAlignShards = 2u * kVitAlignShards;

  auto stage_align_shard = [&](uint32_t idx, int slot) -> bool {
    const bool is_w1 = (idx < kVitAlignShards);
    const uint32_t s = is_w1 ? idx : (idx - kVitAlignShards);
    const uint16_t* src = is_w1 ? (w->align_w1_w + (size_t)s * w1_shard_elems)
                                : (w->align_w2_w + (size_t)s * w2_shard_elems);
    const size_t bytes = is_w1 ? w1_shard_bytes : w2_shard_bytes;
    if (!hip_ok(hipEventSynchronize(ctx->copy_done[slot]), "sync(align_host_slot)", err, err_cap) ||
        !hip_ok(hipStreamWaitEvent(copy_st, ctx->compute_done[slot], 0), "wait(align_dev_slot)",
                err, err_cap)) {
      return false;
    }
    std::memcpy(ctx->host_slot[slot], src, bytes);
    return hip_ok(hipMemcpyAsync(dev_slot[slot], ctx->host_slot[slot], bytes,
                                 hipMemcpyHostToDevice, copy_st),
                  "H2D(align_shard)", err, err_cap) &&
           hip_ok(hipEventRecord(ctx->copy_done[slot], copy_st), "event(align_shard)", err,
                  err_cap);
  };

  if (!stage_align_shard(0u, 0) || !stage_align_shard(1u, 1)) return false;

  for (uint32_t idx = 0u; idx < kTotalAlignShards; ++idx) {
    const int slot = (int)(idx & 1u);
    if (!hip_ok(hipStreamWaitEvent(compute_st, ctx->copy_done[slot], 0), "wait(align_copy)", err,
                err_cap)) {
      return false;
    }
    const bool is_w1 = (idx < kVitAlignShards);
    const uint32_t s = is_w1 ? idx : (idx - kVitAlignShards);
    const uint32_t col_off = s * kVitAlignShardRows;
    const dim3 grid((kVitAlignShardRows + 63u) / 64u, (m_grid + 63u) / 64u);
    if (is_w1) {
      hipLaunchKernelGGL((vit_gemm_bf16_kernel<true, EPILOGUE_GELU_BF16>), grid, dim3(128u), 0,
                         compute_st, reinterpret_cast<const uint16_t*>(dev_slot[slot]), d_x_down,
                         misc.align_w1_b + col_off, nullptr, d_a1, nullptr, nullptr, nullptr,
                         m_grid, kVitAlignShardRows, kVitInDim, kVitLlmDim, col_off, 0u);
    } else {
      hipLaunchKernelGGL((vit_gemm_bf16_kernel<true, EPILOGUE_ALIGN_W2_F32>), grid, dim3(128u), 0,
                         compute_st, reinterpret_cast<const uint16_t*>(dev_slot[slot]), d_a1,
                         misc.align_w2_b + col_off, d_out, nullptr, nullptr, nullptr, nullptr,
                         m_grid, kVitAlignShardRows, kVitLlmDim, kVitLlmDim, col_off, wd);
    }
    if (!hip_ok(hipEventRecord(ctx->compute_done[slot], compute_st), "event(align_compute)", err,
                err_cap)) {
      return false;
    }
    if (idx + 2u < kTotalAlignShards) {
      if (!stage_align_shard(idx + 2u, slot)) return false;
    }
  }

  // 6. Package image_start, image_nl rows, image_end & copy final embeddings to host.
  hipLaunchKernelGGL(vit_package_special_tokens_kernel, dim3(kVitLlmDim / 256u, 2u + hd),
                     dim3(256u), 0, compute_st, d_out, misc.image_start, misc.image_end,
                     misc.image_nl, hd, wd);

  const size_t out_bytes = (size_t)total_tokens * kVitLlmDim * sizeof(float);
  if (!hip_ok(hipMemcpyAsync(out_f32, d_out, out_bytes, hipMemcpyDeviceToHost, compute_st),
              "D2H(out_f32)", err, err_cap) ||
      !hip_ok(hipStreamSynchronize(compute_st), "hipStreamSynchronize(compute)", err, err_cap)) {
    return false;
  }
  if (prof) {
    const auto t_end = Clock::now();
    const double ctx_ms = std::chrono::duration<double, std::milli>(t_ctx - t_start).count();
    const double run_ms = std::chrono::duration<double, std::milli>(t_end - t_ctx).count();
    std::fprintf(stderr,
                 "[vit_gpu_profile] %ux%u (hp=%u wp=%u N=%u ntok=%u ext=%d): ctx=%.2f ms run=%.2f ms total=%.2f ms\n",
                 width, height, hp, wp, N, total_tokens, gpu_scratch ? 1 : 0, ctx_ms, run_ms,
                 ctx_ms + run_ms);
  }

  *out_ntok = total_tokens;
  return true;
}
