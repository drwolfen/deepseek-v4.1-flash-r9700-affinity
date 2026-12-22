#include "format/aff_format.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/hip_common.h"
#include "gpu/wmma.h"
#include "quant/source_dtypes.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__);              \
      std::fprintf(stderr, __VA_ARGS__);                                       \
      std::fprintf(stderr, "\n");                                              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CHECK_HIP(expr)                                                        \
  do {                                                                         \
    const hipError_t err_ = (expr);                                            \
    if (err_ != hipSuccess) {                                                  \
      std::fprintf(stderr, "FAIL (%s:%d): HIP error %s in %s\n", __FILE__,     \
                   __LINE__, hipGetErrorString(err_), #expr);                  \
      return 1;                                                                \
    }                                                                          \
  } while (0)

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float bf16_to_f32_cpu(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float e5m2_to_f32_cpu(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t ex = (b >> 2) & 0x1Fu;
  const uint32_t mn = b & 0x03u;
  if (ex == 31u) return mn ? NAN : (sign ? -INFINITY : INFINITY);
  if (ex == 0u) {
    const float mag = std::ldexp(static_cast<float>(mn), -16);
    return sign ? -mag : mag;
  }
  const uint32_t u = sign | ((ex + 112u) << 23) | (mn << 21);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float e4m3_to_f32_cpu(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t ex = (b >> 3) & 0x0Fu;
  const uint32_t mn = b & 0x07u;
  if (ex == 15u && mn == 7u) return 0.0f;
  if (ex == 0u) {
    const float mag = static_cast<float>(mn) * (1.0f / 512.0f);
    return sign ? -mag : mag;
  }
  const uint32_t u = sign | ((ex + 120u) << 23) | (mn << 20);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

__device__ __forceinline__ void bf8_unpack_8_dev(uint32_t w, uint32_t e,
                                                 uint32_t& q0, uint32_t& q1) {
  const uint32_t delta4 = ((e - 106u) << 2) * 0x01010101u;
  const uint32_t sel_lo = w & 0x07070707u;
  const uint32_t sgn_lo = (w & 0x08080808u) << 4;
  const uint32_t b0 = __builtin_amdgcn_perm(0x12100E0Cu, 0x0A080400u, sel_lo);
  uint32_t m0 = (b0 + 0x7F7F7F7Fu) & 0x80808080u;
  m0 -= (m0 >> 7);
  q0 = (b0 + (delta4 & m0)) | sgn_lo;
  const uint32_t sel_hi = (w >> 4) & 0x07070707u;
  const uint32_t sgn_hi = w & 0x80808080u;
  const uint32_t b1 = __builtin_amdgcn_perm(0x12100E0Cu, 0x0A080400u, sel_hi);
  uint32_t m1 = (b1 + 0x7F7F7F7Fu) & 0x80808080u;
  m1 -= (m1 >> 7);
  q1 = (b1 + (delta4 & m1)) | sgn_hi;
}

__global__ void unpack_bf8_test_kernel(const uint32_t* exps, uint32_t n_exp,
                                       uint32_t* out_q0, uint32_t* out_q1) {
  const uint32_t ei = blockIdx.x;
  const uint32_t pair = threadIdx.x;  // 0..15
  if (ei >= n_exp || pair >= 16u) return;
  // Pack 4 low nibbles = pair (n_k) and 4 high nibbles = (pair + 7) & 15 (n_{k+4}) asymmetrically.
  uint32_t w = 0u;
  for (uint32_t k = 0; k < 4u; ++k) {
    const uint32_t lo = (pair + k) & 0xFu;
    const uint32_t hi = (pair + 7u + k) & 0xFu;
    w |= (lo | (hi << 4)) << (k * 8u);
  }
  uint32_t q0 = 0u, q1 = 0u;
  bf8_unpack_8_dev(w, exps[ei], q0, q1);
  out_q0[ei * 16u + pair] = q0;
  out_q1[ei * 16u + pair] = q1;
}

int test_unpack_exact() {
  const std::vector<uint32_t> exps = {0u, 105u, 106u, 117u, 120u, 121u, 126u, 132u, 133u, 254u};
  const uint32_t n_exp = static_cast<uint32_t>(exps.size());
  uint32_t* d_exp = nullptr;
  uint32_t* d_q0 = nullptr;
  uint32_t* d_q1 = nullptr;
  CHECK_HIP(hipMalloc(&d_exp, n_exp * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_q0, n_exp * 16u * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_q1, n_exp * 16u * sizeof(uint32_t)));
  CHECK_HIP(hipMemcpy(d_exp, exps.data(), n_exp * sizeof(uint32_t), hipMemcpyHostToDevice));
  hipLaunchKernelGGL(unpack_bf8_test_kernel, dim3(n_exp), dim3(16u), 0, nullptr,
                     d_exp, n_exp, d_q0, d_q1);
  CHECK_HIP(hipGetLastError());
  CHECK_HIP(hipDeviceSynchronize());

  std::vector<uint32_t> q0(n_exp * 16u), q1(n_exp * 16u);
  CHECK_HIP(hipMemcpy(q0.data(), d_q0, q0.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(q1.data(), d_q1, q1.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
  CHECK_HIP(hipFree(d_exp));
  CHECK_HIP(hipFree(d_q0));
  CHECK_HIP(hipFree(d_q1));

  for (uint32_t ei = 0; ei < n_exp; ++ei) {
    const uint32_t e = exps[ei];
    const bool in_range = ((e - 106u) <= 26u);
    CHECK(in_range == (e >= 106u && e <= 132u), "range check mismatch for e=%u", e);
    if (!in_range) continue;
    const float sc = std::ldexp(1.0f, static_cast<int>(e) - 127 + 8);
    for (uint32_t pair = 0; pair < 16u; ++pair) {
      const uint32_t w0 = q0[ei * 16u + pair];
      const uint32_t w1 = q1[ei * 16u + pair];
      for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t lo = (pair + k) & 0xFu;
        const uint32_t hi = (pair + 7u + k) & 0xFu;
        const uint8_t b0 = static_cast<uint8_t>((w0 >> (k * 8u)) & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>((w1 >> (k * 8u)) & 0xFFu);
        const float got0 = e5m2_to_f32_cpu(b0);
        const float got1 = e5m2_to_f32_cpu(b1);
        const float exp0 = kE2M1Lut[lo] * sc;
        const float exp1 = kE2M1Lut[hi] * sc;
        CHECK(std::memcmp(&got0, &exp0, sizeof(float)) == 0,
              "q0 bit mismatch e=%u lo=%u got=0x%02x (%g) exp=%g", e, lo, b0, got0, exp0);
        CHECK(std::memcmp(&got1, &exp1, sizeof(float)) == 0,
              "q1 bit mismatch e=%u hi=%u got=0x%02x (%g) exp=%g", e, hi, b1, got1, exp1);
        if ((lo & 7u) == 0u) {
          CHECK(b0 == (lo ? 0x80u : 0x00u), "signed zero mismatch lo=%u got=0x%02x", lo, b0);
        }
        if ((hi & 7u) == 0u) {
          CHECK(b1 == (hi ? 0x80u : 0x00u), "signed zero mismatch hi=%u got=0x%02x", hi, b1);
        }
      }
    }
  }
  return 0;
}

void fill_asym_mxfp4(uint32_t rows, uint32_t cols, uint32_t seed, bool with_oob_scales,
                     uint8_t* packed_out, uint8_t* scales_out) {
  static constexpr uint8_t kExpsIn[] = {106u, 117u, 120u, 121u, 126u, 132u};
  static constexpr uint8_t kExpsMix[] = {0u, 105u, 106u, 117u, 120u, 121u, 126u, 132u, 133u, 254u};
  const uint32_t nblk = cols / 32u;
  const uint32_t packed_row = cols / 2u;
  for (uint32_t r = 0; r < rows; ++r) {
    uint8_t* pr = packed_out + static_cast<size_t>(r) * packed_row;
    uint8_t* sr = scales_out + static_cast<size_t>(r) * nblk;
    for (uint32_t b = 0; b < nblk; ++b) {
      if (with_oob_scales) {
        sr[b] = kExpsMix[(r * 3u + b * 7u + seed) % (sizeof(kExpsMix) / sizeof(kExpsMix[0]))];
      } else {
        sr[b] = kExpsIn[(r * 5u + b * 3u + seed) % (sizeof(kExpsIn) / sizeof(kExpsIn[0]))];
      }
      // Keep finite FP32 scale for extreme 254 in mixed case so outputs remain comparable.
      if (sr[b] == 254u && ((r + b) & 1u) != 0u) sr[b] = 133u;
      uint8_t* pb = pr + static_cast<size_t>(b) * 16u;
      for (uint32_t i = 0; i < 16u; ++i) {
        const uint8_t lo = static_cast<uint8_t>((r * 13u + b * 17u + i * 3u + seed) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((r * 7u + b * 19u + i * 5u + seed + 3u) & 0x0Fu);
        pb[i] = static_cast<uint8_t>(lo | (hi << 4));
      }
    }
  }
}

void fill_asym_x8(uint32_t nt, uint32_t cols, uint32_t seed,
                  std::vector<uint8_t>& x8, std::vector<float>& xs) {
  const uint32_t sc_cols = cols / 128u;
  x8.resize(static_cast<size_t>(nt) * cols);
  xs.resize(static_cast<size_t>(nt) * sc_cols);
  for (uint32_t t = 0; t < nt; ++t) {
    for (uint32_t kb = 0; kb < sc_cols; ++kb) {
      xs[static_cast<size_t>(t) * sc_cols + kb] = 0.005f + 0.002f * ((t + kb * 3u + seed) % 7u);
    }
    for (uint32_t c = 0; c < cols; ++c) {
      const uint8_t mag = static_cast<uint8_t>(16u + ((t * 17u + c * 9u + seed) % 88u));
      const uint8_t sgn = static_cast<uint8_t>(((t * 3u + c * 5u + seed) & 1u) ? 0x80u : 0x00u);
      x8[static_cast<size_t>(t) * cols + c] = static_cast<uint8_t>(mag | sgn);
    }
  }
}

int run_gemm_case(uint32_t rows, uint32_t cols, uint32_t nt, bool with_oob_scales) {
  aff::expert_set_mxfp4_preshuffle(1);
  const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
  aff::AffLayerDesc L{};
  L.layer = 0;
  L.n_experts = 1;
  L.base_off = 0;
  L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
  CHECK(L.stride > 0u, "compute_expert_layout failed");

  std::vector<uint8_t> raw(L.stride, 0u);
  fill_asym_mxfp4(rows, cols, 11u + (with_oob_scales ? 3u : 0u), with_oob_scales,
                  raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
  std::memset(raw.data() + L.up.scale_off, 120, L.up.scale_size);
  std::memset(raw.data() + L.down.scale_off, 120, L.down.scale_size);
  std::vector<uint8_t> scratch;
  std::vector<uint8_t> tr = raw;
  aff::expert_mxfp4_reset_oor_flag();
  aff::expert_transpose_planes_host(tr.data(), L, scratch, 1u);
  CHECK(aff::expert_mxfp4_oor_seen() == with_oob_scales,
        "OOR flag mismatch rows=%u cols=%u nt=%u oob=%d got=%d",
        rows, cols, nt, with_oob_scales ? 1 : 0, aff::expert_mxfp4_oor_seen() ? 1 : 0);

  std::vector<uint8_t> x8;
  std::vector<float> xs;
  fill_asym_x8(nt, cols, 23u + nt, x8, xs);

  uint8_t* d_w = nullptr;
  uint8_t* d_x8 = nullptr;
  float* d_xs = nullptr;
  uint16_t* d_y0 = nullptr;
  uint16_t* d_y1 = nullptr;
  aff::ExpertTile* d_t0 = nullptr;
  aff::ExpertTile* d_t1 = nullptr;
  uint32_t* d_tok = nullptr;

  std::vector<uint32_t> tok(nt);
  for (uint32_t i = 0; i < nt; ++i) tok[i] = i;

  CHECK_HIP(hipMalloc(&d_w, tr.size()));
  CHECK_HIP(hipMalloc(&d_x8, x8.size()));
  CHECK_HIP(hipMalloc(&d_xs, xs.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_y0, static_cast<size_t>(rows) * nt * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_y1, static_cast<size_t>(rows) * nt * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_t0, sizeof(aff::ExpertTile)));
  CHECK_HIP(hipMalloc(&d_t1, sizeof(aff::ExpertTile)));
  CHECK_HIP(hipMalloc(&d_tok, nt * sizeof(uint32_t)));

  CHECK_HIP(hipMemcpy(d_w, tr.data(), tr.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_x8, x8.data(), x8.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_xs, xs.data(), xs.size() * sizeof(float), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_tok, tok.data(), nt * sizeof(uint32_t), hipMemcpyHostToDevice));

  aff::ExpertTile ht0{};
  ht0.data = d_w + L.gate.data_off;
  ht0.fields = d_w + L.gate.scale_off;
  ht0.tok = d_tok;
  ht0.y = d_y0;
  ht0.nt = nt;
  ht0.ld = nt;
  aff::ExpertTile ht1 = ht0;
  ht1.y = d_y1;
  CHECK_HIP(hipMemcpy(d_t0, &ht0, sizeof(ht0), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_t1, &ht1, sizeof(ht1), hipMemcpyHostToDevice));

  const bool prev_frozen = aff::env_cache_frozen();
  aff::set_env_cache_frozen(false);
  ::setenv("AFF_MXFP4_PS_V2", "1", 1);
  ::setenv("AFF_MXFP4_DEINTERLEAVE", "1", 1);
  ::setenv("AFF_MXFP4_BF8_SCALE_FOLD", "0", 1);
  aff::expert_gemm_wmma_hip(d_t0, 1u, nt, d_x8, d_xs, nullptr, rows, cols, 1.0f, nullptr, true,
                            false, nullptr, aff::AFF_MXFP4);
  ::setenv("AFF_MXFP4_BF8_SCALE_FOLD", "1", 1);
  aff::expert_gemm_wmma_hip(d_t1, 1u, nt, d_x8, d_xs, nullptr, rows, cols, 1.0f, nullptr, true,
                            false, nullptr, aff::AFF_MXFP4);
  ::unsetenv("AFF_MXFP4_BF8_SCALE_FOLD");
  aff::set_env_cache_frozen(prev_frozen);
  CHECK_HIP(hipDeviceSynchronize());

  std::vector<uint16_t> y0(static_cast<size_t>(rows) * nt);
  std::vector<uint16_t> y1(static_cast<size_t>(rows) * nt);
  CHECK_HIP(hipMemcpy(y0.data(), d_y0, y0.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(y1.data(), d_y1, y1.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

  CHECK_HIP(hipFree(d_w));
  CHECK_HIP(hipFree(d_x8));
  CHECK_HIP(hipFree(d_xs));
  CHECK_HIP(hipFree(d_y0));
  CHECK_HIP(hipFree(d_y1));
  CHECK_HIP(hipFree(d_t0));
  CHECK_HIP(hipFree(d_t1));
  CHECK_HIP(hipFree(d_tok));

  double max_abs = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < y0.size(); ++i) {
    const double a = bf16_to_f32_cpu(y0[i]);
    const double b = bf16_to_f32_cpu(y1[i]);
    CHECK(std::isfinite(a) && std::isfinite(b),
          "non-finite output rows=%u cols=%u nt=%u oob=%d idx=%zu a=%g b=%g",
          rows, cols, nt, with_oob_scales ? 1 : 0, i, a, b);
    max_abs = std::max(max_abs, std::fabs(a - b));
    max_ref = std::max(max_ref, std::fabs(a));
  }
  const double rel = max_ref > 0.0 ? (max_abs / max_ref) : max_abs;
  CHECK(rel <= 2e-2 || max_abs <= 1e-4,
        "BF8 fold GEMM mismatch rows=%u cols=%u nt=%u oob=%d max_abs=%g max_ref=%g rel=%g",
        rows, cols, nt, with_oob_scales ? 1 : 0, max_abs, max_ref, rel);
  return 0;
}

int run_gu_case(uint32_t rows, uint32_t cols, uint32_t nt, bool with_oob_scales) {
  aff::expert_set_mxfp4_preshuffle(1);
  const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
  aff::AffLayerDesc L{};
  L.layer = 0;
  L.n_experts = 1;
  L.base_off = 0;
  L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
  CHECK(L.stride > 0u, "compute_expert_layout failed");

  std::vector<uint8_t> raw(L.stride, 0u);
  fill_asym_mxfp4(rows, cols, 31u, false, raw.data() + L.gate.data_off,
                  raw.data() + L.gate.scale_off);
  fill_asym_mxfp4(rows, cols, 47u, with_oob_scales, raw.data() + L.up.data_off,
                  raw.data() + L.up.scale_off);
  std::memset(raw.data() + L.down.scale_off, 120, L.down.scale_size);
  std::vector<uint8_t> scratch;
  std::vector<uint8_t> tr = raw;
  aff::expert_mxfp4_reset_oor_flag();
  aff::expert_transpose_planes_host(tr.data(), L, scratch, 1u);
  CHECK(aff::expert_mxfp4_oor_seen() == with_oob_scales,
        "GU OOR flag mismatch nt=%u oob=%d got=%d",
        nt, with_oob_scales ? 1 : 0, aff::expert_mxfp4_oor_seen() ? 1 : 0);

  std::vector<uint8_t> x8;
  std::vector<float> xs;
  fill_asym_x8(nt, cols, 71u + nt, x8, xs);
  std::vector<uint32_t> tok(nt);
  std::vector<float> sw(nt);
  for (uint32_t i = 0; i < nt; ++i) {
    tok[i] = i;
    sw[i] = 0.5f + 0.05f * static_cast<float>(i % 9u);
  }

  uint8_t* d_w = nullptr;
  uint8_t* d_x8 = nullptr;
  float* d_xs = nullptr;
  uint32_t* d_tok = nullptr;
  float* d_sw = nullptr;
  uint8_t* d_q0 = nullptr;
  uint8_t* d_q1 = nullptr;
  float* d_s0 = nullptr;
  float* d_s1 = nullptr;
  aff::ExpertTile* d_tg = nullptr;
  aff::ExpertTile* d_tu = nullptr;

  const size_t q_bytes = static_cast<size_t>(nt) * rows;
  const size_t s_elems = static_cast<size_t>(nt) * (rows / 128u);
  CHECK_HIP(hipMalloc(&d_w, tr.size()));
  CHECK_HIP(hipMalloc(&d_x8, x8.size()));
  CHECK_HIP(hipMalloc(&d_xs, xs.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tok, nt * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_sw, nt * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_q0, q_bytes));
  CHECK_HIP(hipMalloc(&d_q1, q_bytes));
  CHECK_HIP(hipMalloc(&d_s0, s_elems * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_s1, s_elems * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tg, sizeof(aff::ExpertTile)));
  CHECK_HIP(hipMalloc(&d_tu, sizeof(aff::ExpertTile)));

  CHECK_HIP(hipMemcpy(d_w, tr.data(), tr.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_x8, x8.data(), x8.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_xs, xs.data(), xs.size() * sizeof(float), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_tok, tok.data(), nt * sizeof(uint32_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_sw, sw.data(), nt * sizeof(float), hipMemcpyHostToDevice));

  aff::ExpertTile htg{}, htu{};
  htg.data = d_w + L.gate.data_off;
  htg.fields = d_w + L.gate.scale_off;
  htg.tok = d_tok;
  htg.nt = nt;
  htg.ld = nt;
  htu.data = d_w + L.up.data_off;
  htu.fields = d_w + L.up.scale_off;
  htu.tok = d_tok;
  htu.nt = nt;
  htu.ld = nt;
  CHECK_HIP(hipMemcpy(d_tg, &htg, sizeof(htg), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_tu, &htu, sizeof(htu), hipMemcpyHostToDevice));

  const bool prev_frozen = aff::env_cache_frozen();
  aff::set_env_cache_frozen(false);
  ::setenv("AFF_MXFP4_DEINTERLEAVE", "1", 1);
  if (nt > 16u) ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "2", 1);
  ::setenv("AFF_MXFP4_BF8_SCALE_FOLD", "0", 1);
  CHECK(aff::expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 1u, nt, d_x8, d_xs, nullptr, d_tok, d_sw,
                                          d_q0, d_s0, rows, cols, 1.0f, 10.0f, nullptr,
                                          aff::AFF_MXFP4, false, false),
        "GU baseline returned false");
  ::setenv("AFF_MXFP4_BF8_SCALE_FOLD", "1", 1);
  CHECK(aff::expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 1u, nt, d_x8, d_xs, nullptr, d_tok, d_sw,
                                          d_q1, d_s1, rows, cols, 1.0f, 10.0f, nullptr,
                                          aff::AFF_MXFP4, false, false),
        "GU bf8 fold returned false");
  ::unsetenv("AFF_MXFP4_BF8_SCALE_FOLD");
  if (nt > 16u) ::unsetenv("AFF_MOE_FUSE_GU_SWIGLU");
  aff::set_env_cache_frozen(prev_frozen);
  CHECK_HIP(hipDeviceSynchronize());

  std::vector<uint8_t> q0(q_bytes), q1(q_bytes);
  std::vector<float> s0(s_elems), s1(s_elems);
  CHECK_HIP(hipMemcpy(q0.data(), d_q0, q_bytes, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(q1.data(), d_q1, q_bytes, hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(s0.data(), d_s0, s_elems * sizeof(float), hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(s1.data(), d_s1, s_elems * sizeof(float), hipMemcpyDeviceToHost));

  CHECK_HIP(hipFree(d_w));
  CHECK_HIP(hipFree(d_x8));
  CHECK_HIP(hipFree(d_xs));
  CHECK_HIP(hipFree(d_tok));
  CHECK_HIP(hipFree(d_sw));
  CHECK_HIP(hipFree(d_q0));
  CHECK_HIP(hipFree(d_q1));
  CHECK_HIP(hipFree(d_s0));
  CHECK_HIP(hipFree(d_s1));
  CHECK_HIP(hipFree(d_tg));
  CHECK_HIP(hipFree(d_tu));

  const uint32_t nkb = rows / 128u;
  double max_abs = 0.0, max_ref = 0.0;
  for (uint32_t t = 0; t < nt; ++t) {
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t kb = r / 128u;
      const double a = e4m3_to_f32_cpu(q0[static_cast<size_t>(t) * rows + r]) *
                       s0[static_cast<size_t>(t) * nkb + kb];
      const double b = e4m3_to_f32_cpu(q1[static_cast<size_t>(t) * rows + r]) *
                       s1[static_cast<size_t>(t) * nkb + kb];
      CHECK(std::isfinite(a) && std::isfinite(b),
            "non-finite GU output nt=%u t=%u r=%u a=%g b=%g", nt, t, r, a, b);
      max_abs = std::max(max_abs, std::fabs(a - b));
      max_ref = std::max(max_ref, std::fabs(a));
    }
  }
  const double rel = max_ref > 0.0 ? (max_abs / max_ref) : max_abs;
  CHECK(rel <= 2e-2 || max_abs <= 1e-4,
        "BF8 fold GU mismatch rows=%u cols=%u nt=%u max_abs=%g max_ref=%g rel=%g",
        rows, cols, nt, max_abs, max_ref, rel);
  return 0;
}

}  // namespace

int main() {
  if (!aff::hip_select_device(0)) {
    std::printf("SKIP: no gfx12 device\n");
    return 0;
  }
  CHECK(test_unpack_exact() == 0, "test_unpack_exact failed");
  for (uint32_t nt : {1u, 2u, 16u, 19u, 32u, 50u, 64u, 97u, 128u}) {
    CHECK(run_gemm_case(256u, 512u, nt, false) == 0, "gemm in-range nt=%u failed", nt);
    CHECK(run_gemm_case(256u, 512u, nt, true) == 0, "gemm oob-fallback nt=%u failed", nt);
  }
  for (uint32_t nt : {1u, 2u, 16u, 25u, 64u}) {
    CHECK(run_gu_case(256u, 512u, nt, false) == 0, "gu in-range nt=%u failed", nt);
    CHECK(run_gu_case(256u, 512u, nt, true) == 0, "gu oob-fallback nt=%u failed", nt);
  }
  std::printf("PASS: test_mxfp4_bf8_fold\n");
  return 0;
}
