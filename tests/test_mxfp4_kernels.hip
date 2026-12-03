#include "format/aff_format.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/hip_common.h"
#include "gpu/moe_plan.h"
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

float bf16_to_f32_cpu(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint16_t f32_to_bf16_cpu(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) {
    return static_cast<uint16_t>((u >> 16) | 0x40u);
  }
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float e4m3_to_f32_cpu(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t ex = (b >> 3) & 0x0Fu;
  const uint32_t mn = b & 0x07u;
  if (ex == 15u && mn == 7u) return 0.0f;
  if (ex == 0u) {
    const float mag = static_cast<float>(mn) * (1.0f / 512.0f);
    return (b & 0x80u) ? -mag : mag;
  }
  const uint32_t u = sign | ((ex + 120u) << 23) | (mn << 20);
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Pack synthetic [rows, cols] MXFP4 weights:
// - E2M1 nibbles in LowFirst order (low nibble = even col, high nibble = odd col)
// - E8M0 scale per 32-col block, covering normal exponents [120..132] and edge subnormal 0 (2^-127).
// - Row (rows - 1) has all blocks set to e8m0 == 0 to verify subnormal-scale behavior in isolation.
void pack_synthetic_mxfp4(uint32_t rows, uint32_t cols, uint32_t seed,
                          uint8_t* packed_out, uint8_t* scales_out) {
  const uint32_t nblk = cols / 32u;
  const uint32_t packed_row = cols / 2u;
  for (uint32_t r = 0; r < rows; ++r) {
    uint8_t* pr = packed_out + static_cast<size_t>(r) * packed_row;
    uint8_t* sr = scales_out + static_cast<size_t>(r) * nblk;
    for (uint32_t b = 0; b < nblk; ++b) {
      if (r + 1u == rows || ((r + b + seed) % 19u) == 0u) {
        sr[b] = 0u;  // edge subnormal E8M0 (2^-127)
      } else {
        sr[b] = static_cast<uint8_t>(120u + ((r * 7u + b * 5u + seed) % 13u));  // 120..132
      }
      uint8_t* pb = pr + static_cast<size_t>(b) * 16u;
      for (uint32_t i = 0; i < 16u; ++i) {
        const uint8_t lo = static_cast<uint8_t>((r * 13u + b * 17u + i * 3u + seed) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((r * 11u + b * 23u + i * 7u + seed + 5u) & 0x0Fu);
        pb[i] = static_cast<uint8_t>(lo | (hi << 4));
      }
    }
  }
}

void dequant_mxfp4_cpu(const uint8_t* packed, const uint8_t* scales,
                       uint32_t rows, uint32_t cols, float* out) {
  const uint32_t nblk = cols / 32u;
  const uint32_t packed_row = cols / 2u;
  for (uint32_t r = 0; r < rows; ++r) {
    const uint8_t* pr = packed + static_cast<size_t>(r) * packed_row;
    const uint8_t* sr = scales + static_cast<size_t>(r) * nblk;
    float* orow = out + static_cast<size_t>(r) * cols;
    for (uint32_t b = 0; b < nblk; ++b) {
      const uint8_t e = sr[b];
      const float s = (e == 0xFFu) ? std::numeric_limits<float>::quiet_NaN()
                                   : std::ldexp(1.0f, static_cast<int>(e) - 127);
      const uint8_t* pb = pr + static_cast<size_t>(b) * 16u;
      float* ob = orow + static_cast<size_t>(b) * 32u;
      for (uint32_t i = 0; i < 16u; ++i) {
        const uint8_t byte = pb[i];
        ob[2u * i + 0u] = kE2M1Lut[byte & 0x0Fu] * s;
        ob[2u * i + 1u] = kE2M1Lut[(byte >> 4) & 0x0Fu] * s;
      }
    }
  }
}

void fill_q2p875_bytes(uint8_t* buf, const aff::AffMatrixDesc& m, uint8_t tag) {
  for (size_t i = 0; i < m.data_size; ++i) {
    buf[m.data_off + i] = static_cast<uint8_t>((i * 37u + tag) & 0xFFu);
  }
  for (size_t i = 0; i < m.scale_size; ++i) {
    buf[m.scale_off + i] = static_cast<uint8_t>((i * 53u + tag + 1u) & 0xFFu);
  }
  uint16_t* rs = reinterpret_cast<uint16_t*>(buf + m.rscale_off);
  const size_t n_rs = m.rscale_size / sizeof(uint16_t);
  for (size_t i = 0; i < n_rs; ++i) {
    const float v = 0.25f + 0.01f * static_cast<float>((i + tag) % 23u);
    rs[i] = f32_to_bf16_cpu((i & 1u) ? -v : v);
  }
}

// ------------------------------------------------------------------------------------------------
// Test 1: Mixed Q2P875_Q4 (gate/up) + MXFP4 (down) transpose and TP=2 sharding
// ------------------------------------------------------------------------------------------------
int test_mxfp4_transpose_and_shard() {
  struct ShapeCase {
    uint64_t hidden;
    uint64_t inter;
  };
  // Covers down shapes 5120x2304 (hidden=5120, inter=2304) and 2304x5120 (hidden=2304, inter=5120).
  const ShapeCase cases[] = {
      {5120u, 2304u},
      {2304u, 5120u},
  };

  std::vector<uint8_t> scratch;
  for (const ShapeCase& sc : cases) {
    const aff::ExpertGeometry geom{
        sc.hidden, sc.inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_MXFP4};
    aff::AffLayerDesc L{};
    L.layer = 0;
    L.n_experts = 1;
    L.base_off = 0;
    L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
    CHECK(L.stride > 0u, "compute_expert_layout failed for %llu x %llu",
          static_cast<unsigned long long>(sc.hidden),
          static_cast<unsigned long long>(sc.inter));
    CHECK(L.down.rscale_size == 0u, "MXFP4 down should have rscale_size == 0");

    std::vector<uint8_t> raw(L.stride, 0u);
    fill_q2p875_bytes(raw.data(), L.gate, 17u);
    fill_q2p875_bytes(raw.data(), L.up, 43u);
    pack_synthetic_mxfp4(static_cast<uint32_t>(L.down.rows),
                         static_cast<uint32_t>(L.down.cols),
                         7u,
                         raw.data() + L.down.data_off,
                         raw.data() + L.down.scale_off);

    // Cross-check CPU dequant helper against aff::mxfp4_dequant on a small slice or full matrix.
    {
      const uint32_t check_rows = 4u;
      const uint32_t down_cols = static_cast<uint32_t>(L.down.cols);
      std::vector<float> ref_cpu(static_cast<size_t>(check_rows) * down_cols);
      std::vector<float> ref_lib(static_cast<size_t>(check_rows) * down_cols);
      dequant_mxfp4_cpu(raw.data() + L.down.data_off, raw.data() + L.down.scale_off,
                        check_rows, down_cols, ref_cpu.data());
      CHECK(aff::mxfp4_dequant(raw.data() + L.down.data_off, raw.data() + L.down.scale_off,
                               check_rows, down_cols, ref_lib.data(),
                               aff::NibbleOrder::LowFirst),
            "aff::mxfp4_dequant failed");
      for (size_t i = 0; i < ref_cpu.size(); ++i) {
        CHECK(std::memcmp(&ref_cpu[i], &ref_lib[i], sizeof(float)) == 0,
              "CPU MXFP4 dequant diverged from aff::mxfp4_dequant at %zu", i);
      }
    }

    std::vector<uint8_t> tr = raw;
    aff::expert_transpose_planes_host(tr.data(), L, scratch);

    aff::ExpertShardLayout S{};
    CHECK(aff::expert_shard_layout(L, 2u, &S),
          "expert_shard_layout(parts=2) failed for down=%llux%llu",
          static_cast<unsigned long long>(L.down.rows),
          static_cast<unsigned long long>(L.down.cols));
    CHECK(S.quant[0] == aff::AFF_Q2P875_Q4 && S.quant[1] == aff::AFF_Q2P875_Q4 &&
              S.quant[2] == aff::AFF_MXFP4,
          "ExpertShardLayout quant mismatch: %u %u %u",
          S.quant[0], S.quant[1], S.quant[2]);
    CHECK(S.rows[2] == L.down.rows && S.cols[2] == L.down.cols / 2u,
          "down shard shape mismatch: %ux%u", S.rows[2], S.cols[2]);

    std::vector<uint8_t> shard(S.stride, 0xCCu);
    for (uint32_t part = 0; part < 2u; ++part) {
      std::fill(shard.begin(), shard.end(), 0xCCu);
      aff::expert_shard_host(tr.data(), L, S, 2u, part, shard.data());
      const size_t bad = aff::expert_shard_check_host(raw.data(), L, S, 2u, part, shard.data());
      CHECK(bad == 0u,
            "expert_shard_check_host found %zu mismatching spans (down=%llux%llu part=%u)",
            bad, static_cast<unsigned long long>(L.down.rows),
            static_cast<unsigned long long>(L.down.cols), part);
    }
  }

  std::printf("PASS: mxfp4_transpose_and_shard (5120x2304 & 2304x5120, parts=2, bad=0)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 2: expert_gemm_wmma_hip(..., quant=AFF_MXFP4) accuracy, pooling, and fused tiles2
// ------------------------------------------------------------------------------------------------
int test_mxfp4_wmma_accuracy(int dev) {
  CHECK_HIP(hipSetDevice(dev));

  const bool prev_colgroup = aff::expert_planes_are_colgroup_major();
  const uint32_t prev_recon = aff::expert_recon_tiles();
  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_recon_tiles(0u);

  const uint32_t cols_list[] = {512u, 1152u};
  const uint32_t nt_list[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
  const uint32_t rows = 256u;
  const uint32_t max_nt = 128u;
  const float wscale = 0.75f;

  double worst_f32_rel = 0.0;
  double worst_bf16_rel = 0.0;

  for (uint32_t cols : cols_list) {
    const uint32_t sc_cols = cols / 128u;

    // Use ExpertGeometry{hidden=cols, intermediate=rows, AFF_MXFP4, AFF_MXFP4, AFF_MXFP4}
    // so gate & up are [rows, cols] MXFP4 matrices in a single contiguous slab.
    const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
    aff::AffLayerDesc L{};
    L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
    CHECK(L.stride > 0u, "compute_expert_layout failed for %ux%u", rows, cols);

    std::vector<uint8_t> raw(L.stride, 0u);
    pack_synthetic_mxfp4(rows, cols, 11u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
    pack_synthetic_mxfp4(rows, cols, 29u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
    pack_synthetic_mxfp4(cols, rows, 47u, raw.data() + L.down.data_off, raw.data() + L.down.scale_off);

    std::vector<float> h_wg_f32(static_cast<size_t>(rows) * cols);
    std::vector<float> h_wu_f32(static_cast<size_t>(rows) * cols);
    dequant_mxfp4_cpu(raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off,
                      rows, cols, h_wg_f32.data());
    dequant_mxfp4_cpu(raw.data() + L.up.data_off, raw.data() + L.up.scale_off,
                      rows, cols, h_wu_f32.data());

    std::vector<uint8_t> tr = raw;
    std::vector<uint8_t> scratch;
    aff::expert_transpose_planes_host(tr.data(), L, scratch);

    std::vector<uint8_t> h_x8(static_cast<size_t>(max_nt) * cols);
    std::vector<float> h_xs(static_cast<size_t>(max_nt) * sc_cols);
    for (uint32_t t = 0; t < max_nt; ++t) {
      for (uint32_t c = 0; c < cols; ++c) {
        const uint32_t sign = ((t + c * 3u) & 1u) << 7;
        const uint32_t ex = 4u + ((t * 3u + c * 5u) % 7u);  // 4..10 (valid finite normal E4M3)
        const uint32_t mn = (t * 7u + c * 5u) & 7u;
        h_x8[static_cast<size_t>(t) * cols + c] = static_cast<uint8_t>(sign | (ex << 3) | mn);
      }
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        h_xs[static_cast<size_t>(t) * sc_cols + kb] =
            0.25f + 0.125f * static_cast<float>((t * 3u + kb) % 7u);
      }
    }

    // Precompute FP32 CPU reference [rows][max_nt] for gate and up.
    std::vector<float> x_dec(static_cast<size_t>(max_nt) * cols);
    for (uint32_t t = 0; t < max_nt; ++t) {
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        const float xs = h_xs[static_cast<size_t>(t) * sc_cols + kb];
        for (uint32_t c = kb * 128u; c < (kb + 1u) * 128u; ++c) {
          x_dec[static_cast<size_t>(t) * cols + c] =
              e4m3_to_f32_cpu(h_x8[static_cast<size_t>(t) * cols + c]) * xs;
        }
      }
    }

    std::vector<float> ref_g(static_cast<size_t>(rows) * max_nt);
    std::vector<float> ref_u(static_cast<size_t>(rows) * max_nt);
    std::vector<float> l1_g(static_cast<size_t>(rows) * max_nt);
    std::vector<float> l1_u(static_cast<size_t>(rows) * max_nt);
    for (uint32_t r = 0; r < rows; ++r) {
      const float* wg = h_wg_f32.data() + static_cast<size_t>(r) * cols;
      const float* wu = h_wu_f32.data() + static_cast<size_t>(r) * cols;
      for (uint32_t t = 0; t < max_nt; ++t) {
        const float* xt = x_dec.data() + static_cast<size_t>(t) * cols;
        double acc_g = 0.0, acc_u = 0.0;
        double abs_g = 0.0, abs_u = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
          const double x = static_cast<double>(xt[c]);
          const double vg = static_cast<double>(wg[c]) * x;
          const double vu = static_cast<double>(wu[c]) * x;
          acc_g += vg;
          acc_u += vu;
          abs_g += std::fabs(vg);
          abs_u += std::fabs(vu);
        }
        ref_g[static_cast<size_t>(r) * max_nt + t] = static_cast<float>(acc_g * wscale);
        ref_u[static_cast<size_t>(r) * max_nt + t] = static_cast<float>(acc_u * wscale);
        l1_g[static_cast<size_t>(r) * max_nt + t] = static_cast<float>(abs_g * wscale);
        l1_u[static_cast<size_t>(r) * max_nt + t] = static_cast<float>(abs_u * wscale);
      }
    }

    uint8_t *d_slab = nullptr, *d_x8 = nullptr;
    float *d_xs = nullptr, *d_yg = nullptr, *d_yu = nullptr;
    aff::ExpertTile *d_tg = nullptr, *d_tu = nullptr;
    const size_t y_bytes_max = static_cast<size_t>(rows) * max_nt * sizeof(float);

    CHECK_HIP(hipMalloc(&d_slab, tr.size()));
    CHECK_HIP(hipMalloc(&d_x8, h_x8.size()));
    CHECK_HIP(hipMalloc(&d_xs, h_xs.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_yg, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_yu, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_tg, sizeof(aff::ExpertTile)));
    CHECK_HIP(hipMalloc(&d_tu, sizeof(aff::ExpertTile)));

    CHECK_HIP(hipMemcpy(d_slab, tr.data(), tr.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));

    const uint8_t* d_g_data = d_slab + L.gate.data_off;
    const uint8_t* d_g_sc = d_slab + L.gate.scale_off;
    const uint8_t* d_u_data = d_slab + L.up.data_off;
    const uint8_t* d_u_sc = d_slab + L.up.scale_off;

    std::vector<uint8_t> got_buf(y_bytes_max);
    std::vector<uint8_t> got_buf_u(y_bytes_max);

    auto check_output = [&](const char* tag, uint32_t nt, bool y_bf16,
                            const uint8_t* raw_y, const std::vector<float>& ref,
                            const std::vector<float>& l1) -> int {
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t t = 0; t < nt; ++t) {
          float got = 0.0f;
          const size_t idx = static_cast<size_t>(r) * nt + t;
          if (y_bf16) {
            uint16_t h = 0;
            std::memcpy(&h, raw_y + idx * sizeof(uint16_t), sizeof(uint16_t));
            got = bf16_to_f32_cpu(h);
          } else {
            std::memcpy(&got, raw_y + idx * sizeof(float), sizeof(float));
          }
          CHECK(std::isfinite(got), "%s cols=%u nt=%u bf16=%d non-finite at (%u,%u)",
                tag, cols, nt, y_bf16 ? 1 : 0, r, t);

          const float rv = ref[static_cast<size_t>(r) * max_nt + t];
          const float av = l1[static_cast<size_t>(r) * max_nt + t];
          const float err = std::fabs(got - rv);
          if (r + 1u == rows) {
            // All blocks in this row have e8m0 == 0 (2^-127).
            CHECK(err < 1e-10f,
                  "%s cols=%u nt=%u bf16=%d subnormal row (%u,%u) got=%.3e ref=%.3e err=%.3e",
                  tag, cols, nt, y_bf16 ? 1 : 0, r, t, got, rv, err);
          } else {
            const float tol = y_bf16
                                  ? (1e-4f + 1e-2f * std::fabs(rv) + 2e-4f * av)
                                  : (1e-5f + 2e-3f * std::fabs(rv) + 1e-4f * av);
            CHECK(err <= tol,
                  "%s cols=%u nt=%u bf16=%d (%u,%u) got=%.6f ref=%.6f l1=%.6f err=%.3e > tol=%.3e",
                  tag, cols, nt, y_bf16 ? 1 : 0, r, t, got, rv, av, err, tol);
            if (std::fabs(rv) > 1e-2f) {
              const double rel = static_cast<double>(err) / static_cast<double>(std::fabs(rv));
              if (y_bf16) worst_bf16_rel = std::max(worst_bf16_rel, rel);
              else worst_f32_rel = std::max(worst_f32_rel, rel);
            }
          }
        }
      }
      return 0;
    };

    for (uint32_t nt : nt_list) {
      for (bool y_bf16 : {false, true}) {
        const size_t y_bytes = static_cast<size_t>(rows) * nt * (y_bf16 ? sizeof(uint16_t) : sizeof(float));

        // Normal (ld = nt) and pooled (ld = nt | kExpertTileCachePooledBit)
        for (bool pooled : {false, true}) {
          aff::ExpertTile hg{};
          hg.data = d_g_data;
          hg.fields = d_g_sc;
          hg.rscales = nullptr;
          hg.tok = nullptr;
          hg.y = d_yg;
          hg.nt = nt;
          hg.ld = pooled ? (nt | aff::kExpertTileCachePooledBit) : nt;

          CHECK_HIP(hipMemset(d_yg, 0xA5, y_bytes));
          CHECK_HIP(hipMemcpy(d_tg, &hg, sizeof(hg), hipMemcpyHostToDevice));
          aff::expert_gemm_wmma_hip(d_tg, 1u, nt, d_x8, d_xs, nullptr, rows, cols, wscale,
                                    nullptr, y_bf16, false, nullptr, aff::AFF_MXFP4);
          CHECK_HIP(hipDeviceSynchronize());
          CHECK_HIP(hipGetLastError());
          CHECK_HIP(hipMemcpy(got_buf.data(), d_yg, y_bytes, hipMemcpyDeviceToHost));
          if (check_output(pooled ? "single_pooled" : "single_normal", nt, y_bf16,
                           got_buf.data(), ref_g, l1_g) != 0) {
            return 1;
          }
        }

        // Fused tiles2 (gate + up together)
        {
          aff::ExpertTile hg{};
          hg.data = d_g_data;
          hg.fields = d_g_sc;
          hg.rscales = nullptr;
          hg.tok = nullptr;
          hg.y = d_yg;
          hg.nt = nt;
          hg.ld = nt;

          aff::ExpertTile hu{};
          hu.data = d_u_data;
          hu.fields = d_u_sc;
          hu.rscales = nullptr;
          hu.tok = nullptr;
          hu.y = d_yu;
          hu.nt = nt;
          hu.ld = nt;

          CHECK_HIP(hipMemset(d_yg, 0xA5, y_bytes));
          CHECK_HIP(hipMemset(d_yu, 0x5A, y_bytes));
          CHECK_HIP(hipMemcpy(d_tg, &hg, sizeof(hg), hipMemcpyHostToDevice));
          CHECK_HIP(hipMemcpy(d_tu, &hu, sizeof(hu), hipMemcpyHostToDevice));

          aff::expert_gemm_wmma_hip(d_tg, 1u, nt, d_x8, d_xs, nullptr, rows, cols, wscale,
                                    nullptr, y_bf16, false, d_tu, aff::AFF_MXFP4);
          CHECK_HIP(hipDeviceSynchronize());
          CHECK_HIP(hipGetLastError());
          CHECK_HIP(hipMemcpy(got_buf.data(), d_yg, y_bytes, hipMemcpyDeviceToHost));
          CHECK_HIP(hipMemcpy(got_buf_u.data(), d_yu, y_bytes, hipMemcpyDeviceToHost));
          if (check_output("fused_gate", nt, y_bf16, got_buf.data(), ref_g, l1_g) != 0) {
            return 1;
          }
          if (check_output("fused_up", nt, y_bf16, got_buf_u.data(), ref_u, l1_u) != 0) {
            return 1;
          }
        }
      }
    }

    void* to_free[] = {d_slab, d_x8, d_xs, d_yg, d_yu, d_tg, d_tu};
    for (void* p : to_free) {
      (void)hipFree(p);
    }
  }

  aff::expert_set_plane_layout_colgroup(prev_colgroup);
  aff::expert_set_recon_tiles(prev_recon);
  std::printf("PASS: mxfp4_wmma_accuracy (cols=512,1152 nt=1..128 f32+bf16 pooled+tiles2 "
              "worst_f32_rel=%.3e worst_bf16_rel=%.3e)\n",
              worst_f32_rel, worst_bf16_rel);
  return 0;
}

}  // namespace

int main() {
  if (test_mxfp4_transpose_and_shard() != 0) return 1;

  int n_dev = 0;
  if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev == 0) {
    (void)hipGetLastError();
    std::printf("SKIP: mxfp4_wmma_accuracy (hipGetDeviceCount == 0)\n");
    return 0;
  }
  const auto devs = aff::gfx12_devices();
  if (devs.empty()) {
    std::printf("SKIP: mxfp4_wmma_accuracy (no matching %s devices)\n", AFF_GPU_ARCH);
    return 0;
  }

  if (test_mxfp4_wmma_accuracy(devs[0]) != 0) return 1;
  std::printf("PASS: test_mxfp4_kernels\n");
  return 0;
}
