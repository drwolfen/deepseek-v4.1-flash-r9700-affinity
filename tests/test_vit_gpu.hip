#include "gpu/vit_gpu.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

static uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Rng {
  uint64_t state;
  explicit Rng(uint64_t seed) : state(seed) {}
  uint32_t next_u32() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(state >> 32);
  }
  float next_sym(float scale) {
    // Asymmetric range [-0.85*scale, +1.15*scale] to catch transpose bugs.
    const float u = (float)(next_u32() & 0x00ffffffu) / (float)0x01000000u;
    return (u * 2.0f - 0.85f) * scale;
  }
};

static void fill_bf16(std::vector<uint16_t>& dst, size_t n, Rng& rng, float scale) {
  dst.resize(n);
  for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(rng.next_sym(scale));
}

static void fill_bf16_pos(std::vector<uint16_t>& dst, size_t n, Rng& rng, float base, float amp) {
  dst.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const float u = (float)(rng.next_u32() & 0x00ffffffu) / (float)0x01000000u;
    dst[i] = f32_to_bf16(base + (u - 0.45f) * amp);
  }
}

// Multi-threaded CPU FP32 GEMM matching crates/aff-vision/src/vit.rs (`out = X @ W^T + bias`).
static void cpu_gemm_nt(const uint16_t* w, const float* x, const uint16_t* bias, uint32_t m,
                        uint32_t n_out, uint32_t k, float* out, bool accum) {
  const uint32_t n_threads =
      std::max<uint32_t>(1u, std::min<uint32_t>(m, std::thread::hardware_concurrency()));
  std::vector<std::thread> threads;
  threads.reserve(n_threads);
  for (uint32_t t = 0; t < n_threads; ++t) {
    const uint32_t m0 = (m * t) / n_threads;
    const uint32_t m1 = (m * (t + 1u)) / n_threads;
    threads.emplace_back([=]() {
      for (uint32_t r = m0; r < m1; ++r) {
        const float* xr = x + (size_t)r * k;
        float* orow = out + (size_t)r * n_out;
        for (uint32_t c = 0; c < n_out; ++c) {
          const uint16_t* wc = w + (size_t)c * k;
          float sum = bias ? bf16_to_f32(bias[c]) : 0.0f;
          for (uint32_t kk = 0; kk < k; ++kk) {
            sum += bf16_to_f32(wc[kk]) * xr[kk];
          }
          if (accum) {
            orow[c] += sum;
          } else {
            orow[c] = sum;
          }
        }
      }
    });
  }
  for (auto& th : threads) th.join();
}

static void cpu_rmsnorm(const float* x, const uint16_t* w, uint32_t n, float* out) {
  constexpr uint32_t D = AFF_VIT_E;
  for (uint32_t i = 0; i < n; ++i) {
    const float* xi = x + (size_t)i * D;
    float* xo = out + (size_t)i * D;
    float sq = 0.0f;
    for (uint32_t d = 0; d < D; ++d) sq += xi[d] * xi[d];
    const float inv = 1.0f / std::sqrt(sq / (float)D + 1e-6f);
    for (uint32_t d = 0; d < D; ++d) xo[d] = xi[d] * inv * bf16_to_f32(w[d]);
  }
}

static void cpu_vit_forward_ref(const VitGpuWeights& w, const float* pixels_f32, uint32_t width,
                                uint32_t height, std::vector<float>& out, uint32_t* out_ntok) {
  const uint32_t hp = height / 14u;
  const uint32_t wp = width / 14u;
  const uint32_t n = hp * wp;
  const uint32_t hd = (hp + 2u) / 3u;
  const uint32_t wd = (wp + 2u) / 3u;
  const uint32_t m_grid = hd * wd;
  const uint32_t total_tokens = 1u + hd * (wd + 1u) + 1u;
  constexpr uint32_t E = AFF_VIT_E;
  constexpr uint32_t H = AFF_VIT_HEADS;
  constexpr uint32_t D = AFF_VIT_HEAD_DIM;
  constexpr uint32_t F = AFF_VIT_F;
  constexpr uint32_t IN_DIM = AFF_VIT_IN_DIM;
  constexpr uint32_t LLM_DIM = AFF_VIT_LLM_DIM;

  // 1. Patch embedding
  std::vector<float> patch_in((size_t)n * AFF_VIT_PATCH_K);
  for (uint32_t p = 0; p < n; ++p) {
    const uint32_t pr = p / wp;
    const uint32_t pc = p % wp;
    float* dst = patch_in.data() + (size_t)p * AFF_VIT_PATCH_K;
    for (uint32_t c = 0; c < 3u; ++c) {
      for (uint32_t kh = 0; kh < 14u; ++kh) {
        const uint32_t y = pr * 14u + kh;
        for (uint32_t kw = 0; kw < 14u; ++kw) {
          const uint32_t x = pc * 14u + kw;
          dst[c * 196u + kh * 14u + kw] = pixels_f32[((size_t)y * width + x) * 3u + c];
        }
      }
    }
  }

  std::vector<float> x((size_t)n * E);
  cpu_gemm_nt(w.patch_w, patch_in.data(), w.patch_b, n, E, AFF_VIT_PATCH_K, x.data(), false);

  // 2D RoPE tables
  float theta[16];
  for (uint32_t j = 0; j < 16u; ++j) theta[j] = std::pow(10000.0f, -2.0f * (float)j / 32.0f);

  std::vector<float> x_norm((size_t)n * E);
  std::vector<float> qkv((size_t)n * AFF_VIT_QKV);
  std::vector<float> q((size_t)n * E);
  std::vector<float> k((size_t)n * E);
  std::vector<float> v((size_t)n * E);
  std::vector<float> attn_out((size_t)n * E);
  std::vector<float> gu((size_t)n * (2u * F));
  std::vector<float> h_buf((size_t)n * F);

  // 2. 32 blocks
  for (uint32_t blk = 0; blk < AFF_VIT_BLOCKS; ++blk) {
    const VitGpuBlockWeights& bw = w.blocks[blk];
    cpu_rmsnorm(x.data(), bw.norm1_w, n, x_norm.data());
    cpu_gemm_nt(bw.wqkv_w, x_norm.data(), bw.wqkv_b, n, AFF_VIT_QKV, E, qkv.data(), false);

    for (uint32_t i = 0; i < n; ++i) {
      const float* qkvi = qkv.data() + (size_t)i * AFF_VIT_QKV;
      float* qi = q.data() + (size_t)i * E;
      float* ki = k.data() + (size_t)i * E;
      float* vi = v.data() + (size_t)i * E;
      std::memcpy(qi, qkvi, E * sizeof(float));
      std::memcpy(ki, qkvi + E, E * sizeof(float));
      std::memcpy(vi, qkvi + 2u * E, E * sizeof(float));

      const uint32_t pr = i / wp;
      const uint32_t pc = i % wp;
      float cos32[32], sin32[32];
      for (uint32_t j = 0; j < 16u; ++j) {
        cos32[j] = std::cos((float)pr * theta[j]);
        sin32[j] = std::sin((float)pr * theta[j]);
        cos32[16u + j] = std::cos((float)pc * theta[j]);
        sin32[16u + j] = std::sin((float)pc * theta[j]);
      }
      for (uint32_t h = 0; h < H; ++h) {
        float* qh = qi + h * D;
        float* kh = ki + h * D;
        for (uint32_t kk = 0; kk < 32u; ++kk) {
          const float q1 = qh[kk], q2 = qh[32u + kk];
          qh[kk] = q1 * cos32[kk] - q2 * sin32[kk];
          qh[32u + kk] = q2 * cos32[kk] + q1 * sin32[kk];
          const float k1 = kh[kk], k2 = kh[32u + kk];
          kh[kk] = k1 * cos32[kk] - k2 * sin32[kk];
          kh[32u + kk] = k2 * cos32[kk] + k1 * sin32[kk];
        }
      }
    }

    // Scaled dot-product attention
    std::vector<float> scores(n);
    for (uint32_t h = 0; h < H; ++h) {
      const uint32_t hoff = h * D;
      for (uint32_t qi_idx = 0; qi_idx < n; ++qi_idx) {
        const float* qr = q.data() + (size_t)qi_idx * E + hoff;
        float mx = -1e30f;
        for (uint32_t kj_idx = 0; kj_idx < n; ++kj_idx) {
          const float* kj = k.data() + (size_t)kj_idx * E + hoff;
          float dot = 0.0f;
          for (uint32_t d = 0; d < D; ++d) dot += qr[d] * kj[d];
          scores[kj_idx] = dot * 0.125f;
          mx = std::max(mx, scores[kj_idx]);
        }
        float sum = 0.0f;
        for (uint32_t kj_idx = 0; kj_idx < n; ++kj_idx) {
          scores[kj_idx] = std::exp(scores[kj_idx] - mx);
          sum += scores[kj_idx];
        }
        const float inv_sum = 1.0f / sum;
        float* ao = attn_out.data() + (size_t)qi_idx * E + hoff;
        std::memset(ao, 0, D * sizeof(float));
        for (uint32_t kj_idx = 0; kj_idx < n; ++kj_idx) {
          const float p = scores[kj_idx] * inv_sum;
          const float* vj = v.data() + (size_t)kj_idx * E + hoff;
          for (uint32_t d = 0; d < D; ++d) ao[d] += p * vj[d];
        }
      }
    }

    cpu_gemm_nt(bw.wo_w, attn_out.data(), bw.wo_b, n, E, E, x.data(), true);
    cpu_rmsnorm(x.data(), bw.norm2_w, n, x_norm.data());
    cpu_gemm_nt(bw.mlp_w1_w, x_norm.data(), nullptr, n, 2u * F, E, gu.data(), false);
    for (uint32_t i = 0; i < n; ++i) {
      const float* gui = gu.data() + (size_t)i * (2u * F);
      float* hi = h_buf.data() + (size_t)i * F;
      for (uint32_t d = 0; d < F; ++d) {
        const float g = gui[d];
        hi[d] = (g / (1.0f + std::exp(-g))) * gui[F + d];
      }
    }
    cpu_gemm_nt(bw.mlp_w2_w, h_buf.data(), nullptr, n, E, F, x.data(), true);
  }

  // 3. Final RMSNorm
  std::vector<float> x_final((size_t)n * E);
  cpu_rmsnorm(x.data(), w.post_norm_w, n, x_final.data());

  // 4. 3x3 pixel unshuffle
  std::vector<float> x_down((size_t)m_grid * IN_DIM, 0.0f);
  for (uint32_t rc = 0; rc < m_grid; ++rc) {
    const uint32_t r = rc / wd;
    const uint32_t c = rc % wd;
    float* dst = x_down.data() + (size_t)rc * IN_DIM;
    for (uint32_t dr = 0; dr < 3u; ++dr) {
      for (uint32_t dc = 0; dc < 3u; ++dc) {
        const uint32_t pr = r * 3u + dr;
        const uint32_t pc = c * 3u + dc;
        if (pr >= hp || pc >= wp) continue;
        const float* src = x_final.data() + ((size_t)pr * wp + pc) * E;
        const uint32_t sub = dr * 3u + dc;
        for (uint32_t ch = 0; ch < E; ++ch) dst[ch * 9u + sub] = src[ch];
      }
    }
  }

  // 5. Aligner MLP
  std::vector<float> a1((size_t)m_grid * LLM_DIM);
  cpu_gemm_nt(w.align_w1_w, x_down.data(), w.align_w1_b, m_grid, LLM_DIM, IN_DIM, a1.data(),
              false);
  for (float& val : a1) {
    val = 0.5f * val * (1.0f + std::erff(val * 0.7071067811865475244f));
  }
  std::vector<float> aligned((size_t)m_grid * LLM_DIM);
  cpu_gemm_nt(w.align_w2_w, a1.data(), w.align_w2_b, m_grid, LLM_DIM, LLM_DIM, aligned.data(),
              false);

  // 6. Token packaging
  out.resize((size_t)total_tokens * LLM_DIM);
  for (uint32_t d = 0; d < LLM_DIM; ++d) out[d] = bf16_to_f32(w.image_start[d]);
  for (uint32_t r = 0; r < hd; ++r) {
    float* row_dst = out.data() + (size_t)(1u + r * (wd + 1u)) * LLM_DIM;
    std::memcpy(row_dst, aligned.data() + (size_t)r * wd * LLM_DIM,
                (size_t)wd * LLM_DIM * sizeof(float));
    float* nl_dst = row_dst + (size_t)wd * LLM_DIM;
    for (uint32_t d = 0; d < LLM_DIM; ++d) nl_dst[d] = bf16_to_f32(w.image_nl[d]);
  }
  float* end_dst = out.data() + (size_t)(1u + hd * (wd + 1u)) * LLM_DIM;
  for (uint32_t d = 0; d < LLM_DIM; ++d) end_dst[d] = bf16_to_f32(w.image_end[d]);
  *out_ntok = total_tokens;
}

struct SyntheticWeights {
  std::vector<uint16_t> patch_w, patch_b;
  struct BlockBuf {
    std::vector<uint16_t> norm1_w, wqkv_w, wqkv_b, wo_w, wo_b, norm2_w, mlp_w1_w, mlp_w2_w;
  };
  std::vector<BlockBuf> block_pool;
  std::vector<uint16_t> post_norm_w;
  std::vector<uint16_t> align_w1_w, align_w1_b, align_w2_w, align_w2_b;
  std::vector<uint16_t> image_start, image_end, image_nl;
  VitGpuWeights view{};

  void init(uint64_t seed) {
    Rng rng(seed);
    fill_bf16(patch_w, (size_t)AFF_VIT_E * AFF_VIT_PATCH_K, rng, 0.04f);
    fill_bf16(patch_b, AFF_VIT_E, rng, 0.05f);

    // 4 distinct asymmetric block weight sets cycled across 32 blocks.
    block_pool.resize(4);
    for (size_t b = 0; b < block_pool.size(); ++b) {
      auto& bk = block_pool[b];
      fill_bf16_pos(bk.norm1_w, AFF_VIT_E, rng, 1.0f, 0.1f);
      fill_bf16(bk.wqkv_w, (size_t)AFF_VIT_QKV * AFF_VIT_E, rng, 0.02f);
      fill_bf16(bk.wqkv_b, AFF_VIT_QKV, rng, 0.02f);
      fill_bf16(bk.wo_w, (size_t)AFF_VIT_E * AFF_VIT_E, rng, 0.015f);
      fill_bf16(bk.wo_b, AFF_VIT_E, rng, 0.01f);
      fill_bf16_pos(bk.norm2_w, AFF_VIT_E, rng, 1.0f, 0.1f);
      fill_bf16(bk.mlp_w1_w, (size_t)(2u * AFF_VIT_F) * AFF_VIT_E, rng, 0.02f);
      fill_bf16(bk.mlp_w2_w, (size_t)AFF_VIT_E * AFF_VIT_F, rng, 0.015f);
    }

    fill_bf16_pos(post_norm_w, AFF_VIT_E, rng, 1.0f, 0.1f);
    fill_bf16(align_w1_w, (size_t)AFF_VIT_LLM_DIM * AFF_VIT_IN_DIM, rng, 0.012f);
    fill_bf16(align_w1_b, AFF_VIT_LLM_DIM, rng, 0.02f);
    fill_bf16(align_w2_w, (size_t)AFF_VIT_LLM_DIM * AFF_VIT_LLM_DIM, rng, 0.015f);
    fill_bf16(align_w2_b, AFF_VIT_LLM_DIM, rng, 0.02f);
    fill_bf16(image_start, AFF_VIT_LLM_DIM, rng, 0.5f);
    fill_bf16(image_end, AFF_VIT_LLM_DIM, rng, 0.5f);
    fill_bf16(image_nl, AFF_VIT_LLM_DIM, rng, 0.5f);

    view.patch_w = patch_w.data();
    view.patch_b = patch_b.data();
    for (uint32_t i = 0; i < AFF_VIT_BLOCKS; ++i) {
      const auto& bk = block_pool[i % block_pool.size()];
      view.blocks[i] = VitGpuBlockWeights{
          bk.norm1_w.data(), bk.wqkv_w.data(), bk.wqkv_b.data(), bk.wo_w.data(),
          bk.wo_b.data(),    bk.norm2_w.data(), bk.mlp_w1_w.data(), bk.mlp_w2_w.data(),
      };
    }
    view.post_norm_w = post_norm_w.data();
    view.align_w1_w = align_w1_w.data();
    view.align_w1_b = align_w1_b.data();
    view.align_w2_w = align_w2_w.data();
    view.align_w2_b = align_w2_b.data();
    view.image_start = image_start.data();
    view.image_end = image_end.data();
    view.image_nl = image_nl.data();
  }
};

static int find_gfx1201_device() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess) return -1;
  for (int i = 0; i < n; ++i) {
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, i) != hipSuccess) continue;
    if (std::strncmp(p.gcnArchName, "gfx1201", 7) == 0 && p.warpSize == 32) return i;
  }
  return -1;
}

static bool check_finite_and_l2(const std::vector<float>& gpu, const std::vector<float>& cpu,
                                const char* label) {
  if (gpu.size() != cpu.size()) {
    std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", label, gpu.size(), cpu.size());
    return false;
  }
  double diff_sq = 0.0, ref_sq = 0.0;
  size_t bad = 0;
  for (size_t i = 0; i < gpu.size(); ++i) {
    if (!std::isfinite(gpu[i])) ++bad;
    const double d = (double)gpu[i] - (double)cpu[i];
    diff_sq += d * d;
    ref_sq += (double)cpu[i] * (double)cpu[i];
  }
  const double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
  std::printf("[vit_gpu_test] %-28s n=%zu rel_l2=%.6g nonfinite=%zu\n", label, gpu.size(), rel_l2,
              bad);
  if (bad != 0 || rel_l2 >= 2e-3) {
    std::fprintf(stderr, "FAIL %s: bad=%zu rel_l2=%.6g\n", label, bad, rel_l2);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  // 1. Scratch bound checks (CPU-only, always runs).
  if (vit_gpu_min_scratch_bytes(0u, 6u) != 0u) {
    std::fprintf(stderr, "FAIL: expected 0 scratch for 0 hp\n");
    return 1;
  }
  const size_t max_scratch = vit_gpu_min_scratch_bytes(96u, 96u);
  std::printf("[vit_gpu_test] max_scratch(96x96) = %.2f MiB\n",
              (double)max_scratch / (1024.0 * 1024.0));
  if (max_scratch > 220u * 1024u * 1024u) {
    std::fprintf(stderr, "FAIL: max scratch %zu > 220 MiB\n", max_scratch);
    return 1;
  }

  const int dev = find_gfx1201_device();
  if (dev < 0) {
    std::printf("[vit_gpu_test] no gfx1201 device found, skipping GPU execution checks\n");
    return 0;
  }

  SyntheticWeights sw;
  sw.init(0x5170041ULL);
  char err[512] = {0};

  // Validation error check: invalid width (not multiple of 14).
  {
    std::vector<float> dummy_px(15u * 14u * 3u, 0.0f);
    std::vector<float> dummy_out(4u * AFF_VIT_LLM_DIM, 0.0f);
    uint32_t ntok = 0;
    if (vit_gpu_forward_bf16(dev, &sw.view, dummy_px.data(), 15u, 14u, dummy_out.data(), &ntok,
                             nullptr, 0u, err, sizeof(err))) {
      std::fprintf(stderr, "FAIL: expected error for non-14-multiple width\n");
      return 1;
    }
  }

  // 2. Case A: 84x84 (hp=6, wp=6, N=36, hd=2, wd=2, ntok=8), gpu_scratch == nullptr.
  {
    const uint32_t W = 84u, H = 84u;
    Rng rng(101ULL);
    std::vector<float> pixels((size_t)W * H * 3u);
    for (float& p : pixels) p = rng.next_sym(0.8f);

    std::vector<float> cpu_out;
    uint32_t cpu_ntok = 0;
    cpu_vit_forward_ref(sw.view, pixels.data(), W, H, cpu_out, &cpu_ntok);

    std::vector<float> gpu_out(cpu_out.size(), 0.0f);
    uint32_t gpu_ntok = 0;
    if (!vit_gpu_forward_bf16(dev, &sw.view, pixels.data(), W, H, gpu_out.data(), &gpu_ntok,
                              nullptr, 0u, err, sizeof(err))) {
      std::fprintf(stderr, "FAIL 84x84: %s\n", err);
      return 1;
    }
    if (gpu_ntok != cpu_ntok || !check_finite_and_l2(gpu_out, cpu_out, "84x84 (owned scratch)")) {
      return 1;
    }
  }

  // 3. Case B: 112x98 (hp=7, wp=8, N=56, hd=3, wd=3, ntok=13), non-divisible by 42, external scratch.
  {
    const uint32_t W = 112u, H = 98u;
    Rng rng(202ULL);
    std::vector<float> pixels((size_t)W * H * 3u);
    for (float& p : pixels) p = rng.next_sym(0.9f);

    std::vector<float> cpu_out;
    uint32_t cpu_ntok = 0;
    cpu_vit_forward_ref(sw.view, pixels.data(), W, H, cpu_out, &cpu_ntok);

    const size_t sb = vit_gpu_min_scratch_bytes(H / 14u, W / 14u);
    void* d_scratch = nullptr;
    if (hipSetDevice(dev) != hipSuccess || hipMalloc(&d_scratch, sb) != hipSuccess) {
      std::fprintf(stderr, "FAIL: hipMalloc external scratch\n");
      return 1;
    }
    std::vector<float> gpu_out(cpu_out.size(), 0.0f);
    uint32_t gpu_ntok = 0;
    const bool ok = vit_gpu_forward_bf16(dev, &sw.view, pixels.data(), W, H, gpu_out.data(),
                                         &gpu_ntok, d_scratch, sb, err, sizeof(err));
    (void)hipFree(d_scratch);
    if (!ok) {
      std::fprintf(stderr, "FAIL 112x98: %s\n", err);
      return 1;
    }
    if (gpu_ntok != cpu_ntok || !check_finite_and_l2(gpu_out, cpu_out, "112x98 (ext scratch)")) {
      return 1;
    }
  }

  // 4. Case C: 546x546 (hp=39, wp=39, N=1521, hd=13, wd=13, ntok=184), owned vs external determinism.
  //    Plus 560x518 (hp=37, wp=40, non-divisible-by-42 aspect ratio).
  for (auto [W, H] : std::vector<std::pair<uint32_t, uint32_t>>{{546u, 546u}, {560u, 518u}}) {
    const uint32_t hp = H / 14u, wp = W / 14u;
    const uint32_t hd = (hp + 2u) / 3u, wd = (wp + 2u) / 3u;
    const uint32_t expect_ntok = 1u + hd * (wd + 1u) + 1u;
    Rng rng(303ULL + W);
    std::vector<float> pixels((size_t)W * H * 3u);
    for (float& p : pixels) p = rng.next_sym(0.75f);

    std::vector<float> out_owned((size_t)expect_ntok * AFF_VIT_LLM_DIM, 0.0f);
    std::vector<float> out_ext((size_t)expect_ntok * AFF_VIT_LLM_DIM, 0.0f);
    uint32_t ntok_owned = 0, ntok_ext = 0;

    if (!vit_gpu_forward_bf16(dev, &sw.view, pixels.data(), W, H, out_owned.data(), &ntok_owned,
                              nullptr, 0u, err, sizeof(err))) {
      std::fprintf(stderr, "FAIL %ux%u owned: %s\n", W, H, err);
      return 1;
    }

    const size_t sb = vit_gpu_min_scratch_bytes(hp, wp);
    void* d_scratch = nullptr;
    if (hipMalloc(&d_scratch, sb) != hipSuccess) {
      std::fprintf(stderr, "FAIL: hipMalloc %ux%u\n", W, H);
      return 1;
    }
    const bool ok_ext = vit_gpu_forward_bf16(dev, &sw.view, pixels.data(), W, H, out_ext.data(),
                                             &ntok_ext, d_scratch, sb, err, sizeof(err));
    (void)hipFree(d_scratch);
    if (!ok_ext) {
      std::fprintf(stderr, "FAIL %ux%u ext: %s\n", W, H, err);
      return 1;
    }
    if (ntok_owned != expect_ntok || ntok_ext != expect_ntok) {
      std::fprintf(stderr, "FAIL %ux%u ntok: %u / %u vs %u\n", W, H, ntok_owned, ntok_ext,
                   expect_ntok);
      return 1;
    }

    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "%ux%u determinism", W, H);
    if (!check_finite_and_l2(out_ext, out_owned, lbl)) return 1;

    // Verify special tokens match exact BF16->FP32 conversion.
    for (uint32_t d = 0; d < AFF_VIT_LLM_DIM; ++d) {
      if (out_owned[d] != bf16_to_f32(sw.image_start[d]) ||
          out_owned[(size_t)(expect_ntok - 1u) * AFF_VIT_LLM_DIM + d] !=
              bf16_to_f32(sw.image_end[d])) {
        std::fprintf(stderr, "FAIL %ux%u special token mismatch at d=%u\n", W, H, d);
        return 1;
      }
    }
  }

  std::printf("[vit_gpu_test] ALL PASS\n");
  return 0;
}
