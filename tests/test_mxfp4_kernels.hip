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
  const int prev_ps = aff::expert_mxfp4_preshuffle_enabled() ? 1 : 0;
  for (int ps_mode : {0, 1}) {
    aff::expert_set_mxfp4_preshuffle(ps_mode);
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

      if (ps_mode == 0) {
        // Cross-check CPU dequant helper against aff::mxfp4_dequant on a small slice.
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
      aff::expert_transpose_planes_host(tr.data(), L, scratch, 2u);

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
      CHECK(aff::expert_mxfp4_plane_preshuffled(S.rows[2], S.cols[2], S.quant[2], 1u) ==
                (ps_mode != 0),
            "preshuffle eligibility mismatch for down shard");

      std::vector<uint8_t> shard(S.stride, 0xCCu);
      for (uint32_t part = 0; part < 2u; ++part) {
        std::fill(shard.begin(), shard.end(), 0xCCu);
        aff::expert_shard_host(tr.data(), L, S, 2u, part, shard.data());
        const size_t bad = aff::expert_shard_check_host(raw.data(), L, S, 2u, part, shard.data());
        CHECK(bad == 0u,
              "expert_shard_check_host found %zu mismatching spans (ps=%d down=%llux%llu part=%u)",
              bad, ps_mode, static_cast<unsigned long long>(L.down.rows),
              static_cast<unsigned long long>(L.down.cols), part);
      }
    }

    // Unaligned row/shard guard checks:
    CHECK(!aff::expert_mxfp4_plane_preshuffled(24u, 512u, aff::AFF_MXFP4, 1u),
          "rows=24 must fall back to unshuffled");
    CHECK(!aff::expert_mxfp4_plane_preshuffled(16u, 512u, aff::AFF_MXFP4, 2u),
          "rows=16 tp_parts=2 (shard_rows=8) must fall back to unshuffled");
    CHECK(!aff::expert_mxfp4_plane_preshuffled(256u, 96u, aff::AFF_MXFP4, 1u),
          "cols=96 (%%64 != 0) must fall back to unshuffled");

    // All-MXFP4 TP=2 shape where gate/up shard_rows=128 and down shard_cols=128.
    {
      const uint64_t inter_v = 256ull;
      const uint32_t tp_parts = 2u;
      const aff::ExpertGeometry geom{512u, inter_v, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
      aff::AffLayerDesc L{};
      L.layer = 0;
      L.n_experts = 1;
      L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
      CHECK(L.stride > 0u, "compute_expert_layout failed for inter=%llu",
            static_cast<unsigned long long>(inter_v));
      std::vector<uint8_t> raw(L.stride, 0u);
      pack_synthetic_mxfp4(static_cast<uint32_t>(L.gate.rows), static_cast<uint32_t>(L.gate.cols),
                           13u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
      pack_synthetic_mxfp4(static_cast<uint32_t>(L.up.rows), static_cast<uint32_t>(L.up.cols),
                           31u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
      pack_synthetic_mxfp4(static_cast<uint32_t>(L.down.rows), static_cast<uint32_t>(L.down.cols),
                           53u, raw.data() + L.down.data_off, raw.data() + L.down.scale_off);

      const bool expect_gu_ps = (ps_mode != 0);
      CHECK(aff::expert_mxfp4_plane_preshuffled(L.gate.rows, L.gate.cols, L.gate.quant, tp_parts) ==
                expect_gu_ps,
            "unexpected gate preshuffle eligibility for inter=%llu ps=%d",
            static_cast<unsigned long long>(inter_v), ps_mode);

      std::vector<uint8_t> tr = raw;
      aff::expert_transpose_planes_host(tr.data(), L, scratch, tp_parts);
      aff::ExpertShardLayout S{};
      CHECK(aff::expert_shard_layout(L, tp_parts, &S), "expert_shard_layout(parts=%u) failed",
            tp_parts);
      std::vector<uint8_t> shard(S.stride, 0xCCu);
      for (uint32_t part = 0; part < tp_parts; ++part) {
        std::fill(shard.begin(), shard.end(), 0xCCu);
        aff::expert_shard_host(tr.data(), L, S, tp_parts, part, shard.data());
        const size_t bad =
            aff::expert_shard_check_host(raw.data(), L, S, tp_parts, part, shard.data());
        CHECK(bad == 0u, "all-MXFP4 shard check failed (inter=%llu ps=%d part=%u bad=%zu)",
              static_cast<unsigned long long>(inter_v), ps_mode, part, bad);
      }
    }
  }
  aff::expert_set_mxfp4_preshuffle(-1);
  (void)prev_ps;

  std::printf("PASS: mxfp4_transpose_and_shard (5120x2304 & 2304x5120, ps=0/1, parts=2, bad=0)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 2: expert_gemm_wmma_hip(..., quant=AFF_MXFP4) accuracy across all (NT, MT, TR) shapes
// ------------------------------------------------------------------------------------------------
int test_mxfp4_wmma_accuracy(int dev) {
  CHECK_HIP(hipSetDevice(dev));

  const bool prev_colgroup = aff::expert_planes_are_colgroup_major();
  const uint32_t prev_recon = aff::expert_recon_tiles();
  aff::expert_set_recon_tiles(0u);

  const uint32_t cols_list[] = {512u, 1152u};
  const uint32_t nt_list[] = {1u, 2u, 4u, 5u, 6u, 8u, 16u, 17u, 32u, 33u, 64u, 65u, 128u};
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

    CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));

    const uint8_t* d_g_data = d_slab + L.gate.data_off;
    const uint8_t* d_g_sc = d_slab + L.gate.scale_off;
    const uint8_t* d_u_data = d_slab + L.up.data_off;
    const uint8_t* d_u_sc = d_slab + L.up.scale_off;

    std::vector<uint8_t> got_buf(y_bytes_max);
    std::vector<uint8_t> got_buf_u(y_bytes_max);

    for (bool tr_layout : {true, false}) {
      aff::expert_set_plane_layout_colgroup(tr_layout);
      const std::vector<uint8_t>& slab_host = tr_layout ? tr : raw;
      CHECK_HIP(hipMemcpy(d_slab, slab_host.data(), slab_host.size(), hipMemcpyHostToDevice));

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
            CHECK(std::isfinite(got), "%s tr=%d cols=%u nt=%u bf16=%d non-finite at (%u,%u)",
                  tag, tr_layout ? 1 : 0, cols, nt, y_bf16 ? 1 : 0, r, t);

            const float rv = ref[static_cast<size_t>(r) * max_nt + t];
            const float av = l1[static_cast<size_t>(r) * max_nt + t];
            const float err = std::fabs(got - rv);
            if (r + 1u == rows) {
              // All blocks in this row have e8m0 == 0 (2^-127).
              CHECK(err < 1e-10f,
                    "%s tr=%d cols=%u nt=%u bf16=%d subnormal row (%u,%u) got=%.3e ref=%.3e err=%.3e",
                    tag, tr_layout ? 1 : 0, cols, nt, y_bf16 ? 1 : 0, r, t, got, rv, err);
            } else {
              const float tol = y_bf16
                                    ? (1e-4f + 1e-2f * std::fabs(rv) + 2e-4f * av)
                                    : (1e-5f + 2e-3f * std::fabs(rv) + 1e-4f * av);
              CHECK(err <= tol,
                    "%s tr=%d cols=%u nt=%u bf16=%d (%u,%u) got=%.6f ref=%.6f l1=%.6f err=%.3e > tol=%.3e",
                    tag, tr_layout ? 1 : 0, cols, nt, y_bf16 ? 1 : 0, r, t, got, rv, av, err, tol);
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
    }

    void* to_free[] = {d_slab, d_x8, d_xs, d_yg, d_yu, d_tg, d_tu};
    for (void* p : to_free) {
      (void)hipFree(p);
    }
  }

  aff::expert_set_plane_layout_colgroup(prev_colgroup);
  aff::expert_set_recon_tiles(prev_recon);
  std::printf("PASS: mxfp4_wmma_accuracy (cols=512,1152 tr=0/1 nt=1..128 f32+bf16 pooled+tiles2 "
              "worst_f32_rel=%.3e worst_bf16_rel=%.3e)\n",
              worst_f32_rel, worst_bf16_rel);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 3: Multi-tile MXFP4 (nt=130, 300), AFF_RES_MALL_MULTI, AFF_PREF_BY_MIN_HITS, allow_hadamard
// ------------------------------------------------------------------------------------------------
int test_mxfp4_moe_plan_and_multitile(int dev) {
  CHECK_HIP(hipSetDevice(dev));
  const bool prev_colgroup = aff::expert_planes_are_colgroup_major();
  const uint32_t prev_recon = aff::expert_recon_tiles();
  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_recon_tiles(0u);

  constexpr uint32_t rows = 256u, cols = 512u, sc_cols = cols / 128u;
  constexpr uint32_t n_expert = 6u, k = 1u;
  constexpr uint32_t nb_512 = 512u, nb_130 = 130u;
  const float wscale = 0.5f;

  const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
  aff::AffLayerDesc L{};
  L.layer = 0u;
  L.n_experts = n_expert;
  L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
  CHECK(L.stride > 0u, "compute_expert_layout failed");

  aff::ExpertShardLayout S{};
  CHECK(aff::expert_shard_layout(L, 1u, &S), "expert_shard_layout(1) failed");

  std::vector<uint8_t> exp_raw(L.stride, 0u);
  pack_synthetic_mxfp4(rows, cols, 19u, exp_raw.data() + L.gate.data_off,
                       exp_raw.data() + L.gate.scale_off);
  pack_synthetic_mxfp4(rows, cols, 37u, exp_raw.data() + L.up.data_off,
                       exp_raw.data() + L.up.scale_off);
  pack_synthetic_mxfp4(cols, rows, 59u, exp_raw.data() + L.down.data_off,
                       exp_raw.data() + L.down.scale_off);

  std::vector<float> h_wg_f32(static_cast<size_t>(rows) * cols);
  dequant_mxfp4_cpu(exp_raw.data() + L.gate.data_off, exp_raw.data() + L.gate.scale_off,
                    rows, cols, h_wg_f32.data());

  std::vector<uint8_t> exp_tr = exp_raw;
  std::vector<uint8_t> tr_scratch;
  aff::expert_transpose_planes_host(exp_tr.data(), L, tr_scratch);

  std::vector<uint8_t> h_shard(S.stride, 0u);
  aff::expert_shard_host(exp_tr.data(), L, S, 1u, 0u, h_shard.data());

  // Device expert shards [0..n_expert) + pref_slab [n_expert] + activations for 512 tokens.
  uint8_t *d_shards = nullptr, *d_pref_slab = nullptr, *d_x8 = nullptr, *d_q8 = nullptr;
  float *d_xs = nullptr, *d_qs = nullptr, *d_wt = nullptr, *d_wt_out = nullptr;
  uint16_t *d_bg = nullptr, *d_bu = nullptr, *d_bydn = nullptr;
  uint32_t *d_sel = nullptr, *d_tok = nullptr, *d_ord = nullptr, *d_run = nullptr, *d_slot_col = nullptr;
  uint32_t *d_counts = nullptr;
  uint64_t *d_plc = nullptr;
  const uint8_t** d_pref_src = nullptr;
  aff::ExpertTile* d_tiles = nullptr;
  aff::MoePlanStatus* d_status = nullptr;

  const uint32_t tile_cap = aff::moe_plan_tile_cap(nb_512, k, n_expert);
  const size_t n_tiles_total = 3ull * 8ull * tile_cap;
  CHECK_HIP(hipMalloc(&d_shards, static_cast<size_t>(n_expert) * S.stride));
  CHECK_HIP(hipMalloc(&d_pref_slab, static_cast<size_t>(n_expert) * S.stride));
  CHECK_HIP(hipMalloc(&d_pref_src, n_expert * sizeof(uint8_t*)));
  CHECK_HIP(hipMalloc(&d_x8, static_cast<size_t>(nb_512) * cols));
  CHECK_HIP(hipMalloc(&d_xs, static_cast<size_t>(nb_512) * sc_cols * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_sel, nb_512 * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_wt, nb_512 * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tok, 2u * nb_512 * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_wt_out, nb_512 * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_ord, nb_512 * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_run, (nb_512 + 1u) * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_slot_col, nb_512 * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_bg, static_cast<size_t>(rows) * nb_512 * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_bu, static_cast<size_t>(rows) * nb_512 * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_bydn, static_cast<size_t>(cols) * nb_512 * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_q8, static_cast<size_t>(nb_512) * rows));
  CHECK_HIP(hipMalloc(&d_qs, static_cast<size_t>(nb_512) * (rows / 128u) * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tiles, n_tiles_total * sizeof(aff::ExpertTile)));
  CHECK_HIP(hipMalloc(&d_counts, 8u * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_status, sizeof(aff::MoePlanStatus)));
  CHECK_HIP(hipMalloc(&d_plc, n_expert * sizeof(uint64_t)));

  for (uint32_t e = 0; e < n_expert; ++e) {
    CHECK_HIP(hipMemcpy(d_shards + static_cast<size_t>(e) * S.stride, h_shard.data(),
                        S.stride, hipMemcpyHostToDevice));
  }

  // Placement: experts 0, 1 resident (bit 0 = 1); experts 2, 3, 4, 5 pooled (bit 0 = 0).
  std::vector<uint64_t> h_plc(n_expert, 0ull);
  for (uint32_t e = 0; e < n_expert; ++e) {
    const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
        d_shards + static_cast<size_t>(e) * S.stride));
    h_plc[e] = addr | (e < 2u ? 1ull : 0ull);
  }
  CHECK_HIP(hipMemcpy(d_plc, h_plc.data(), n_expert * sizeof(uint64_t), hipMemcpyHostToDevice));

  std::vector<uint8_t> h_x8(static_cast<size_t>(nb_512) * cols);
  std::vector<float> h_xs(static_cast<size_t>(nb_512) * sc_cols);
  for (uint32_t t = 0; t < nb_512; ++t) {
    for (uint32_t c = 0; c < cols; ++c) {
      const uint32_t sign = ((t * 5u + c) & 1u) << 7;
      const uint32_t ex = 4u + ((t + c * 3u) % 6u);
      const uint32_t mn = (t * 3u + c * 7u) & 7u;
      h_x8[static_cast<size_t>(t) * cols + c] = static_cast<uint8_t>(sign | (ex << 3) | mn);
    }
    for (uint32_t kb = 0; kb < sc_cols; ++kb) {
      h_xs[static_cast<size_t>(t) * sc_cols + kb] =
          0.25f + 0.125f * static_cast<float>((t + kb) % 5u);
    }
  }
  CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));

  // Expert hit counts for nb_512: e0=300 (res), e1=74 (res), e2=130 (pool), e3=4 (pool), e4=3 (pool), e5=1 (pool).
  std::vector<uint32_t> h_sel512(nb_512);
  const uint32_t target_cnts[n_expert] = {300u, 74u, 130u, 4u, 3u, 1u};
  {
    uint32_t idx = 0u;
    for (uint32_t e = 0; e < n_expert; ++e) {
      for (uint32_t c = 0; c < target_cnts[e]; ++c) h_sel512[idx++] = e;
    }
    CHECK(idx == nb_512, "bad sel512 sum");
  }
  std::vector<float> h_wt512(nb_512, 1.0f);
  CHECK_HIP(hipMemcpy(d_sel, h_sel512.data(), nb_512 * sizeof(uint32_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_wt, h_wt512.data(), nb_512 * sizeof(float), hipMemcpyHostToDevice));

  const char* env_res_mall = std::getenv("AFF_RES_MALL_MULTI");
  const bool env_res_mall_on = !env_res_mall || !*env_res_mall || std::strcmp(env_res_mall, "0") != 0;
  const char* env_min_hits_s = std::getenv("AFF_PREF_BY_MIN_HITS");
  const int env_min_hits = (env_min_hits_s && *env_min_hits_s) ? std::max(0, std::atoi(env_min_hits_s)) : -1;

  auto run_plan = [&](uint32_t nb_tok, bool res_mall, uint32_t pref_min_hits, bool res_tile128,
                      uint32_t pref_cap, std::vector<aff::ExpertTile>& out_tiles,
                      aff::MoePlanStatus& out_st, std::vector<uint32_t>& out_cnts) -> int {
    CHECK_HIP(hipMemset(d_status, 0, sizeof(aff::MoePlanStatus)));
    CHECK_HIP(hipMemset(d_pref_src, 0, n_expert * sizeof(uint8_t*)));
    aff::MoePlanArgs a{};
    a.sel = d_sel;
    a.wt = d_wt;
    a.plc = d_plc;
    a.layer = 0u;
    a.nb_tok = nb_tok;
    a.k = k;
    a.n_expert = n_expert;
    a.tok = d_tok;
    a.wt_out = d_wt_out;
    a.ord = d_ord;
    a.run = d_run;
    a.slot_col = d_slot_col;
    a.tiles = d_tiles;
    a.counts = d_counts;
    a.status = d_status;
    a.shard = S;
    a.bg = d_bg;
    a.bu = d_bu;
    a.bydn = d_bydn;
    a.tile_cap = tile_cap;
    a.pref_slab = pref_cap ? d_pref_slab : nullptr;
    a.pref_src = pref_cap ? d_pref_src : nullptr;
    a.pref_cap = pref_cap;
    a.res_tile128 = res_tile128;
    a.hybrid_tile128 = res_tile128;
    a.res_mall_multi = res_mall;
    a.pref_min_hits = pref_min_hits;

    CHECK(aff::moe_plan_hip(a, nullptr), "moe_plan_hip returned false");
    if (pref_cap > 0u) {
      aff::moe_prefetch_pack_hip(d_pref_slab, d_pref_src, d_status, S.stride, pref_cap, nullptr);
    }
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipGetLastError());

    out_tiles.resize(n_tiles_total);
    out_cnts.resize(8u);
    CHECK_HIP(hipMemcpy(&out_st, d_status, sizeof(aff::MoePlanStatus), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(out_cnts.data(), d_counts, 8u * sizeof(uint32_t), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(out_tiles.data(), d_tiles, n_tiles_total * sizeof(aff::ExpertTile),
                        hipMemcpyDeviceToHost));
    CHECK(out_st.bad == 0u && out_st.over == 0u, "moe_plan_hip bad=%u over=%u", out_st.bad, out_st.over);
    return 0;
  };

  // Case A: nb_512 default pref_min_hits (4 when env unset) and res_mall_multi=true
  {
    std::vector<aff::ExpertTile> tiles;
    std::vector<uint32_t> cnts;
    aff::MoePlanStatus st{};
    if (run_plan(nb_512, true, 0u, true, n_expert, tiles, st, cnts) != 0) return 1;

    const uint32_t exp_min_512 = (env_min_hits >= 0) ? static_cast<uint32_t>(env_min_hits) : 4u;
    uint32_t expected_npref = 0u;
    for (uint32_t e = 2u; e < n_expert; ++e) {
      if (target_cnts[e] >= exp_min_512) ++expected_npref;
    }
    CHECK(st.n_pref == expected_npref,
          "nb=512 n_pref=%u expected=%u (min_hits=%u)", st.n_pref, expected_npref, exp_min_512);

    // Check MALL cache bit & staging addresses on gate plane (pl = 0).
    for (uint32_t grp = 0u; grp < 8u; ++grp) {
      for (uint32_t s = 0u; s < cnts[grp]; ++s) {
        const aff::ExpertTile& T = tiles[grp * tile_cap + s];
        const bool is_pooled_grp = (grp >= 4u);
        const bool cached = (T.ld & aff::kExpertTileCachePooledBit) != 0u;
        const uintptr_t data_addr = reinterpret_cast<uintptr_t>(T.data);
        const uintptr_t pref_lo = reinterpret_cast<uintptr_t>(d_pref_slab);
        const uintptr_t pref_hi = pref_lo + static_cast<size_t>(n_expert) * S.stride;
        const bool staged = (data_addr >= pref_lo && data_addr < pref_hi);
        if (!is_pooled_grp) {
          // Resident group: e0 has 300 (>128, tiles nt=128,128,44), e1 has 74 (<=128, tile nt=74)
          if (T.nt == 128u || T.nt == 44u) {
            CHECK(cached == env_res_mall_on,
                  "resident e0(nt=%u) cached=%d expected=%d", T.nt, cached ? 1 : 0, env_res_mall_on ? 1 : 0);
          } else if (T.nt == 74u) {
            CHECK(!cached, "resident e1(nt=74 <= 128) should not set cache bit");
          }
        } else {
          // Pooled group: e2 has 130 (tiles 128, 2), e3=4, e4=3, e5=1
          if (T.nt == 128u || T.nt == 2u) {
            CHECK(staged == (target_cnts[2] >= exp_min_512),
                  "pooled e2(nt=%u) staged=%d", T.nt, staged ? 1 : 0);
            const bool expect_cache = staged ? env_res_mall_on : true;
            CHECK(cached == expect_cache,
                  "pooled e2(nt=%u, staged=%d) cached=%d expected=%d",
                  T.nt, staged ? 1 : 0, cached ? 1 : 0, expect_cache ? 1 : 0);
          } else if (T.nt == 4u) {
            CHECK(staged == (4u >= exp_min_512), "pooled e3(nt=4) staged=%d", staged ? 1 : 0);
            CHECK(!cached, "pooled e3(nt=4 <= 128) should not set cache bit");
          } else if (T.nt == 3u) {
            CHECK(staged == (3u >= exp_min_512), "pooled e4(nt=3) staged=%d", staged ? 1 : 0);
            CHECK(!cached, "pooled e4(nt=3 <= 128) should not set cache bit");
          } else if (T.nt == 1u) {
            CHECK(staged == (1u >= exp_min_512), "pooled e5(nt=1) staged=%d", staged ? 1 : 0);
            CHECK(!cached, "pooled e5(nt=1 <= 128) should not set cache bit");
          }
        }
      }
    }

    // Execute all emitted gate tiles (including nt=300 and nt=130 multi-tile experts!) and verify bf16 output.
    CHECK_HIP(hipMemset(d_bg, 0, static_cast<size_t>(rows) * nb_512 * sizeof(uint16_t)));
    for (uint32_t grp = 0u; grp < 8u; ++grp) {
      if (!cnts[grp]) continue;
      aff::expert_gemm_wmma_hip(d_tiles + grp * tile_cap, cnts[grp],
                                aff::moe_plan_group_max_nt(grp), d_x8, d_xs, nullptr,
                                rows, cols, wscale, nullptr, true, false, nullptr, aff::AFF_MXFP4);
    }
    // Also exercise allow_hadamard=false on both SwiGLU quant entrypoints.
    aff::expert_swiglu_quant_hip(d_bg, d_bg, d_wt_out, d_q8, d_qs, rows, nb_512, 7.0f, nullptr, false);
    aff::moe_swiglu_quant_split_hip(d_bg, d_bg, d_wt_out, d_q8, d_qs, rows, d_status, 0u, 7.0f, nullptr,
                                    nb_512, false);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipGetLastError());

    std::vector<uint32_t> h_tok(nb_512);
    std::vector<uint16_t> h_bg(static_cast<size_t>(rows) * nb_512);
    CHECK_HIP(hipMemcpy(h_tok.data(), d_tok, nb_512 * sizeof(uint32_t), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_bg.data(), d_bg, h_bg.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    for (uint32_t r = 0; r < rows; ++r) {
      const float* wg = h_wg_f32.data() + static_cast<size_t>(r) * cols;
      for (uint32_t col_s : {0u, 127u, 128u, 299u, 374u, 503u, 504u, 511u}) {
        const uint32_t tok_id = h_tok[col_s];
        double acc = 0.0, abss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
          const uint32_t kb = c >> 7;
          const float xv = e4m3_to_f32_cpu(h_x8[static_cast<size_t>(tok_id) * cols + c]) *
                           h_xs[static_cast<size_t>(tok_id) * sc_cols + kb];
          const double prod = static_cast<double>(wg[c]) * static_cast<double>(xv);
          acc += prod;
          abss += std::fabs(prod);
        }
        const float rv = static_cast<float>(acc * wscale);
        const float av = static_cast<float>(abss * wscale);
        const float got = bf16_to_f32_cpu(h_bg[static_cast<size_t>(r) * nb_512 + col_s]);
        const float err = std::fabs(got - rv);
        const float tol = (r + 1u == rows) ? 1e-10f : (1e-4f + 1e-2f * std::fabs(rv) + 2e-4f * av);
        CHECK(err <= tol, "multitile moe_plan (%u, slot=%u tok=%u) got=%.5f ref=%.5f err=%.3e > tol=%.3e",
              r, col_s, tok_id, got, rv, err, tol);
      }
    }
  }

  // Case B: res_mall_multi=false disables resident & staged MALL bits while direct pooled (pref_cap=0) keeps MALL bit.
  {
    std::vector<aff::ExpertTile> tiles;
    std::vector<uint32_t> cnts;
    aff::MoePlanStatus st{};
    if (run_plan(nb_512, false, 0u, false, n_expert, tiles, st, cnts) != 0) return 1;
    for (uint32_t grp = 0u; grp < 8u; ++grp) {
      for (uint32_t s = 0u; s < cnts[grp]; ++s) {
        const aff::ExpertTile& T = tiles[grp * tile_cap + s];
        CHECK((T.ld & aff::kExpertTileCachePooledBit) == 0u,
              "res_mall_multi=false should clear cache bit when pooled hot expert is staged (grp=%u)", grp);
      }
    }

    if (run_plan(nb_512, false, 0u, false, 0u, tiles, st, cnts) != 0) return 1;
    CHECK(st.n_pref == 0u, "pref_cap=0 should report n_pref=0");
    bool saw_unstaged_pooled_cached = false;
    for (uint32_t grp = 0u; grp < 8u; ++grp) {
      for (uint32_t s = 0u; s < cnts[grp]; ++s) {
        const aff::ExpertTile& T = tiles[grp * tile_cap + s];
        const bool cached = (T.ld & aff::kExpertTileCachePooledBit) != 0u;
        if (grp < 4u) {
          CHECK(!cached, "res_mall_multi=false should not cache resident tiles");
        } else if (T.nt == 64u || T.nt == 2u) {
          // e2 (c=130 > 128) un-staged -> direct pooled keeps MALL cache bit.
          CHECK(cached, "un-staged pooled e2 (c=130 > 128) should keep cache bit");
          saw_unstaged_pooled_cached = true;
        }
      }
    }
    CHECK(saw_unstaged_pooled_cached, "expected un-staged pooled e2 tiles");
  }

  // Case C: nb_130 threshold (default 2 when env unset) & explicit pref_min_hits=1 override.
  {
    std::vector<uint32_t> h_sel130(nb_130);
    for (uint32_t i = 0u; i < 127u; ++i) h_sel130[i] = 2u;  // pooled e2: 127 hits
    h_sel130[127] = 3u; h_sel130[128] = 3u;                // pooled e3: 2 hits
    h_sel130[129] = 4u;                                    // pooled e4: 1 hit
    CHECK_HIP(hipMemcpy(d_sel, h_sel130.data(), nb_130 * sizeof(uint32_t), hipMemcpyHostToDevice));

    std::vector<aff::ExpertTile> tiles;
    std::vector<uint32_t> cnts;
    aff::MoePlanStatus st{};
    if (run_plan(nb_130, true, 0u, false, n_expert, tiles, st, cnts) != 0) return 1;
    const uint32_t exp_min_130 = (env_min_hits >= 0) ? static_cast<uint32_t>(env_min_hits) : 2u;
    const uint32_t exp_npref_130 = (127u >= exp_min_130 ? 1u : 0u) +
                                   (2u >= exp_min_130 ? 1u : 0u) +
                                   (1u >= exp_min_130 ? 1u : 0u);
    CHECK(st.n_pref == exp_npref_130, "nb=130 n_pref=%u expected=%u", st.n_pref, exp_npref_130);

    if (env_min_hits < 0) {
      if (run_plan(nb_130, true, 1u, false, n_expert, tiles, st, cnts) != 0) return 1;
      CHECK(st.n_pref == 3u, "nb=130 pref_min_hits=1 expected n_pref=3 got %u", st.n_pref);
    }
  }

  void* to_free[] = {d_shards, d_pref_slab, d_pref_src, d_x8, d_xs, d_sel, d_wt,
                     d_tok, d_wt_out, d_ord, d_run, d_slot_col, d_bg, d_bu, d_bydn,
                     d_q8, d_qs, d_tiles, d_counts, d_status, d_plc};
  for (void* p : to_free) (void)hipFree(p);

  aff::expert_set_plane_layout_colgroup(prev_colgroup);
  aff::expert_set_recon_tiles(prev_recon);
  std::printf("PASS: mxfp4_moe_plan_and_multitile (nt=130,300 res_mall_multi pref_by_min_hits allow_hadamard)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 4: Bit-exact (memcmp == 0) verification of preshuffled vs unshuffled MXFP4 across
// NT={1,2,4,8}, y_bf16={0,1}, BUF_V2={0,1}, allow_cache_pooled={0,1}, cols=1152/5120, and TP=2.
// ------------------------------------------------------------------------------------------------
int test_mxfp4_preshuffle_bit_exact(int dev) {
  CHECK_HIP(hipSetDevice(dev));

  const bool prev_colgroup = aff::expert_planes_are_colgroup_major();
  const uint32_t prev_recon = aff::expert_recon_tiles();
  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
  };
  const auto prev_v2 = save_env("AFF_EXPERT_DECODE_V2");
  const auto prev_ch = save_env("AFF_GFX12_CACHE_HINTS");
  const auto prev_pm = save_env("AFF_POOLED_MALL_MULTI");
  struct EnvGuard {
    bool prev_cg;
    uint32_t prev_rc;
    std::pair<bool, std::string> v2, ch, pm;
    ~EnvGuard() {
      aff::expert_set_plane_layout_colgroup(prev_cg);
      aff::expert_set_recon_tiles(prev_rc);
      aff::expert_set_mxfp4_preshuffle(-1);
      auto put = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) ::setenv(k, s.second.c_str(), 1);
        else ::unsetenv(k);
      };
      put("AFF_EXPERT_DECODE_V2", v2);
      put("AFF_GFX12_CACHE_HINTS", ch);
      put("AFF_POOLED_MALL_MULTI", pm);
    }
  } guard{prev_colgroup, prev_recon, prev_v2, prev_ch, prev_pm};

  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_recon_tiles(0u);

  // Also cover non-128-multiple rows (144) alongside 256, and both cols=1152 (18 groups) and 5120.
  struct Shape {
    uint32_t rows;
    uint32_t cols;
  };
  const Shape shapes[] = {
      {144u, 1152u},
      {256u, 1152u},
      {256u, 5120u},
  };
  // Covers NT={1,2,4,8} buckets including non-aligned nt, tok permutation, and strided ld.
  const uint32_t nt_list[] = {1u, 13u, 17u, 32u, 45u, 64u, 79u, 128u};
  constexpr uint32_t max_nt = 128u;
  constexpr uint32_t chunk_tok = 160u;
  const float wscale = 0.625f;

  for (const Shape& sh : shapes) {
    const uint32_t rows = sh.rows;
    const uint32_t cols = sh.cols;
    const uint32_t sc_cols = cols / 128u;
    const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
    aff::AffLayerDesc L{};
    L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
    CHECK(L.stride > 0u, "compute_expert_layout failed for %ux%u", rows, cols);

    std::vector<uint8_t> raw(L.stride, 0u);
    pack_synthetic_mxfp4(rows, cols, 17u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
    pack_synthetic_mxfp4(rows, cols, 41u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
    pack_synthetic_mxfp4(cols, rows, 73u, raw.data() + L.down.data_off, raw.data() + L.down.scale_off);

    std::vector<uint8_t> scratch;
    aff::expert_set_mxfp4_preshuffle(0);
    std::vector<uint8_t> tr_un = raw;
    aff::expert_transpose_planes_host(tr_un.data(), L, scratch, 1u);

    aff::expert_set_mxfp4_preshuffle(1);
    std::vector<uint8_t> tr_ps = raw;
    aff::expert_transpose_planes_host(tr_ps.data(), L, scratch, 1u);

    std::vector<uint8_t> h_x8(static_cast<size_t>(chunk_tok) * cols);
    std::vector<float> h_xs(static_cast<size_t>(chunk_tok) * sc_cols);
    for (uint32_t t = 0; t < chunk_tok; ++t) {
      for (uint32_t c = 0; c < cols; ++c) {
        const uint32_t sign = ((t * 7u + c * 3u) & 1u) << 7;
        const uint32_t ex = 3u + ((t * 5u + c * 7u) % 8u);
        const uint32_t mn = (t * 11u + c * 3u) & 7u;
        h_x8[static_cast<size_t>(t) * cols + c] = static_cast<uint8_t>(sign | (ex << 3) | mn);
      }
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        h_xs[static_cast<size_t>(t) * sc_cols + kb] =
            0.25f + 0.125f * static_cast<float>((t * 3u + kb * 5u) % 9u);
      }
    }
    std::vector<uint32_t> h_tok(max_nt);
    for (uint32_t i = 0; i < max_nt; ++i) {
      h_tok[i] = (i * 17u + 5u) % chunk_tok;
    }

    uint8_t *d_slab_un = nullptr, *d_slab_ps = nullptr, *d_x8 = nullptr;
    float *d_xs = nullptr, *d_yg = nullptr, *d_yu = nullptr;
    uint32_t* d_tok = nullptr;
    aff::ExpertTile *d_tg = nullptr, *d_tu = nullptr;
    const size_t y_bytes_max = static_cast<size_t>(rows) * max_nt * sizeof(float);

    CHECK_HIP(hipMalloc(&d_slab_un, tr_un.size()));
    CHECK_HIP(hipMalloc(&d_slab_ps, tr_ps.size()));
    CHECK_HIP(hipMalloc(&d_x8, h_x8.size()));
    CHECK_HIP(hipMalloc(&d_xs, h_xs.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_yg, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_yu, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_tg, sizeof(aff::ExpertTile)));
    CHECK_HIP(hipMalloc(&d_tu, sizeof(aff::ExpertTile)));

    CHECK_HIP(hipMemcpy(d_slab_un, tr_un.data(), tr_un.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_slab_ps, tr_ps.data(), tr_ps.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    std::vector<uint8_t> ref_g(y_bytes_max), ref_u(y_bytes_max);
    std::vector<uint8_t> got_g(y_bytes_max), got_u(y_bytes_max);

    for (int buf_v2 : {0, 1}) {
      ::setenv("AFF_EXPERT_DECODE_V2", buf_v2 ? "1" : "0", 1);
      ::setenv("AFF_GFX12_CACHE_HINTS", buf_v2 ? "1" : "0", 1);
      for (int allow_cp : {0, 1}) {
        ::setenv("AFF_POOLED_MALL_MULTI", allow_cp ? "1" : "0", 1);
        for (uint32_t nt : nt_list) {
          for (bool y_bf16 : {false, true}) {
            const size_t y_bytes =
                static_cast<size_t>(rows) * max_nt * (y_bf16 ? sizeof(uint16_t) : sizeof(float));
            for (bool pooled : {false, true}) {
              const uint32_t ld = max_nt | (pooled ? aff::kExpertTileCachePooledBit : 0u);
              auto run_pair = [&](const uint8_t* slab, std::vector<uint8_t>& og,
                                  std::vector<uint8_t>& ou, int ps_mode) -> int {
                aff::expert_set_mxfp4_preshuffle(ps_mode);
                aff::ExpertTile hg{};
                hg.data = slab + L.gate.data_off;
                hg.fields = slab + L.gate.scale_off;
                hg.tok = d_tok;
                hg.y = d_yg;
                hg.nt = nt;
                hg.ld = ld;

                aff::ExpertTile hu{};
                hu.data = slab + L.up.data_off;
                hu.fields = slab + L.up.scale_off;
                hu.tok = d_tok;
                hu.y = d_yu;
                hu.nt = nt;
                hu.ld = ld;

                CHECK_HIP(hipMemset(d_yg, 0x3C, y_bytes));
                CHECK_HIP(hipMemset(d_yu, 0xC3, y_bytes));
                CHECK_HIP(hipMemcpy(d_tg, &hg, sizeof(hg), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_tu, &hu, sizeof(hu), hipMemcpyHostToDevice));
                aff::expert_gemm_wmma_hip(d_tg, 1u, nt, d_x8, d_xs, nullptr, rows, cols, wscale,
                                          nullptr, y_bf16, false, d_tu, aff::AFF_MXFP4);
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipGetLastError());
                CHECK_HIP(hipMemcpy(og.data(), d_yg, y_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(ou.data(), d_yu, y_bytes, hipMemcpyDeviceToHost));
                return 0;
              };

              if (run_pair(d_slab_un, ref_g, ref_u, 0) != 0) return 1;
              if (run_pair(d_slab_ps, got_g, got_u, 1) != 0) return 1;
              CHECK(std::memcmp(ref_g.data(), got_g.data(), y_bytes) == 0,
                    "preshuffle gate bit mismatch rows=%u cols=%u nt=%u bf16=%d v2=%d cp=%d pooled=%d",
                    rows, cols, nt, y_bf16 ? 1 : 0, buf_v2, allow_cp, pooled ? 1 : 0);
              CHECK(std::memcmp(ref_u.data(), got_u.data(), y_bytes) == 0,
                    "preshuffle up bit mismatch rows=%u cols=%u nt=%u bf16=%d v2=%d cp=%d pooled=%d",
                    rows, cols, nt, y_bf16 ? 1 : 0, buf_v2, allow_cp, pooled ? 1 : 0);
            }
          }
        }
      }
    }

    void* to_free[] = {d_slab_un, d_slab_ps, d_x8, d_xs, d_tok, d_yg, d_yu, d_tg, d_tu};
    for (void* p : to_free) (void)hipFree(p);
  }

  // End-to-end TP=2 shard preshuffle vs unshuffled bit-exact check (down shard cols=1152, gate shard rows=1152).
  {
    constexpr uint32_t hidden = 512u, inter = 2304u, nt = 37u;
    constexpr uint32_t max_cols = (hidden > inter) ? hidden : inter;
    const aff::ExpertGeometry geom{hidden, inter, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
    aff::AffLayerDesc L{};
    L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
    CHECK(L.stride > 0u, "TP2 compute_expert_layout failed");

    aff::ExpertShardLayout S{};
    CHECK(aff::expert_shard_layout(L, 2u, &S), "TP2 expert_shard_layout failed");
    CHECK(S.rows[0] == 1152u && S.cols[0] == 512u && S.rows[2] == 512u && S.cols[2] == 1152u,
          "unexpected TP2 shard dims");

    std::vector<uint8_t> raw(L.stride, 0u), scratch;
    pack_synthetic_mxfp4(inter, hidden, 19u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
    pack_synthetic_mxfp4(inter, hidden, 37u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
    pack_synthetic_mxfp4(hidden, inter, 59u, raw.data() + L.down.data_off, raw.data() + L.down.scale_off);

    std::vector<uint8_t> h_x8(static_cast<size_t>(nt) * max_cols);
    std::vector<float> h_xs(static_cast<size_t>(nt) * (max_cols / 128u));
    for (size_t i = 0; i < h_x8.size(); ++i) {
      h_x8[i] = static_cast<uint8_t>(((i & 1u) << 7) | ((4u + (i % 6u)) << 3) | (i & 7u));
    }
    for (size_t i = 0; i < h_xs.size(); ++i) h_xs[i] = 0.5f + 0.125f * static_cast<float>(i % 7u);

    uint8_t *d_sh_un = nullptr, *d_sh_ps = nullptr, *d_x8 = nullptr;
    float* d_xs = nullptr;
    uint16_t* d_y = nullptr;
    aff::ExpertTile* d_t = nullptr;
    const size_t y_bytes = static_cast<size_t>(std::max(S.rows[0], S.rows[2])) * nt * sizeof(uint16_t);
    CHECK_HIP(hipMalloc(&d_sh_un, S.stride));
    CHECK_HIP(hipMalloc(&d_sh_ps, S.stride));
    CHECK_HIP(hipMalloc(&d_x8, h_x8.size()));
    CHECK_HIP(hipMalloc(&d_xs, h_xs.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y, y_bytes));
    CHECK_HIP(hipMalloc(&d_t, sizeof(aff::ExpertTile)));
    CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));

    ::setenv("AFF_EXPERT_DECODE_V2", "1", 1);
    ::setenv("AFF_GFX12_CACHE_HINTS", "1", 1);
    ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);

    for (uint32_t part = 0; part < 2u; ++part) {
      std::vector<uint8_t> tr_un = raw, tr_ps = raw, sh_un(S.stride), sh_ps(S.stride);
      aff::expert_set_mxfp4_preshuffle(0);
      aff::expert_transpose_planes_host(tr_un.data(), L, scratch, 2u);
      aff::expert_shard_host(tr_un.data(), L, S, 2u, part, sh_un.data());
      CHECK(aff::expert_shard_check_host(raw.data(), L, S, 2u, part, sh_un.data()) == 0u,
            "TP2 unshuffled shard check failed");

      aff::expert_set_mxfp4_preshuffle(1);
      aff::expert_transpose_planes_host(tr_ps.data(), L, scratch, 2u);
      aff::expert_shard_host(tr_ps.data(), L, S, 2u, part, sh_ps.data());
      CHECK(aff::expert_shard_check_host(raw.data(), L, S, 2u, part, sh_ps.data()) == 0u,
            "TP2 preshuffled shard check failed");

      CHECK_HIP(hipMemcpy(d_sh_un, sh_un.data(), S.stride, hipMemcpyHostToDevice));
      CHECK_HIP(hipMemcpy(d_sh_ps, sh_ps.data(), S.stride, hipMemcpyHostToDevice));

      for (int pl : {0, 2}) {
        const size_t pl_y = static_cast<size_t>(S.rows[pl]) * nt * sizeof(uint16_t);
        std::vector<uint8_t> y_un(pl_y), y_ps(pl_y);
        auto run_sh = [&](const uint8_t* sh, int ps_mode, std::vector<uint8_t>& out) -> int {
          aff::expert_set_mxfp4_preshuffle(ps_mode);
          aff::ExpertTile t{};
          t.data = sh + S.data_off[pl];
          t.fields = sh + S.scale_off[pl];
          t.y = d_y;
          t.nt = nt;
          t.ld = nt | aff::kExpertTileCachePooledBit;
          CHECK_HIP(hipMemset(d_y, 0, pl_y));
          CHECK_HIP(hipMemcpy(d_t, &t, sizeof(t), hipMemcpyHostToDevice));
          aff::expert_gemm_wmma_hip(d_t, 1u, nt, d_x8, d_xs, nullptr, S.rows[pl], S.cols[pl],
                                    wscale, nullptr, true, false, nullptr, aff::AFF_MXFP4);
          CHECK_HIP(hipDeviceSynchronize());
          CHECK_HIP(hipGetLastError());
          CHECK_HIP(hipMemcpy(out.data(), d_y, pl_y, hipMemcpyDeviceToHost));
          return 0;
        };
        if (run_sh(d_sh_un, 0, y_un) != 0) return 1;
        if (run_sh(d_sh_ps, 1, y_ps) != 0) return 1;
        CHECK(std::memcmp(y_un.data(), y_ps.data(), pl_y) == 0,
              "TP2 shard bit mismatch part=%u pl=%d", part, pl);
      }
    }

    void* to_free[] = {d_sh_un, d_sh_ps, d_x8, d_xs, d_y, d_t};
    for (void* p : to_free) (void)hipFree(p);
  }

  std::printf("PASS: mxfp4_preshuffle_bit_exact (memcmp==0 across NT=1,2,4,8 bf16/f32 V2/CP cols=1152/5120 TP=2)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 5: Track 68B AFF_MXFP4_PS_DIRECT_B=1 vs 0 and AFF_MOE_GU_Z_OUTER=1 vs 0 (memcmp == 0)
// ------------------------------------------------------------------------------------------------
int test_mxfp4_ps_direct_b_and_z_outer_env_offline() {
  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
  };
  const char* keys[] = {
      "AFF_MXFP4_PS_DIRECT_B",
      "AFF_Q2_DIRECT_B",
      "AFF_MOE_GU_Z_OUTER",
      "AFF_SWIGLU_NARROW_TOK",
  };
  std::vector<std::pair<bool, std::string>> saved;
  for (const char* k : keys) saved.push_back(save_env(k));
  struct Restore {
    const char* const* keys;
    std::vector<std::pair<bool, std::string>> saved;
    ~Restore() {
      for (size_t i = 0; i < saved.size(); ++i) {
        if (saved[i].first) ::setenv(keys[i], saved[i].second.c_str(), 1);
        else ::unsetenv(keys[i]);
      }
    }
  } guard{keys, saved};

  for (const char* k : keys) ::unsetenv(k);
  CHECK(!aff::expert_mxfp4_ps_direct_b_enabled(), "AFF_MXFP4_PS_DIRECT_B must default OFF");
  CHECK(!aff::expert_q2_direct_b_enabled(), "AFF_Q2_DIRECT_B must default OFF");
  CHECK(!aff::moe_gu_z_outer_enabled(), "AFF_MOE_GU_Z_OUTER must default OFF");
  CHECK(aff::swiglu_narrow_tok_enabled(), "AFF_SWIGLU_NARROW_TOK must default ON");

  for (const char* k : keys) ::setenv(k, "0", 1);
  CHECK(!aff::expert_mxfp4_ps_direct_b_enabled(), "AFF_MXFP4_PS_DIRECT_B=0 must disable");
  CHECK(!aff::expert_q2_direct_b_enabled(), "AFF_Q2_DIRECT_B=0 must disable");
  CHECK(!aff::moe_gu_z_outer_enabled(), "AFF_MOE_GU_Z_OUTER=0 must disable");
  CHECK(!aff::swiglu_narrow_tok_enabled(), "AFF_SWIGLU_NARROW_TOK=0 must disable");

  for (const char* k : keys) ::setenv(k, "1", 1);
  CHECK(aff::expert_mxfp4_ps_direct_b_enabled(), "AFF_MXFP4_PS_DIRECT_B=1 must enable");
  CHECK(aff::expert_q2_direct_b_enabled(), "AFF_Q2_DIRECT_B=1 must enable");
  CHECK(aff::moe_gu_z_outer_enabled(), "AFF_MOE_GU_Z_OUTER=1 must enable");
  CHECK(aff::swiglu_narrow_tok_enabled(), "AFF_SWIGLU_NARROW_TOK=1 must enable");

  std::printf("PASS: track68b_env_defaults (PS_DIRECT_B, Q2_DIRECT_B, GU_Z_OUTER, SWIGLU_NARROW_TOK)\n");
  return 0;
}

int test_mxfp4_ps_direct_b_and_z_outer(int dev) {
  CHECK_HIP(hipSetDevice(dev));

  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
  };
  struct EnvGuard {
    bool prev_cg;
    uint32_t prev_rc;
    std::pair<bool, std::string> db, zo, v2, ch, pm;
    ~EnvGuard() {
      aff::expert_set_plane_layout_colgroup(prev_cg);
      aff::expert_set_recon_tiles(prev_rc);
      aff::expert_set_mxfp4_preshuffle(-1);
      auto put = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) ::setenv(k, s.second.c_str(), 1);
        else ::unsetenv(k);
      };
      put("AFF_MXFP4_PS_DIRECT_B", db);
      put("AFF_MOE_GU_Z_OUTER", zo);
      put("AFF_EXPERT_DECODE_V2", v2);
      put("AFF_GFX12_CACHE_HINTS", ch);
      put("AFF_POOLED_MALL_MULTI", pm);
    }
  } guard{
      aff::expert_planes_are_colgroup_major(),
      aff::expert_recon_tiles(),
      save_env("AFF_MXFP4_PS_DIRECT_B"),
      save_env("AFF_MOE_GU_Z_OUTER"),
      save_env("AFF_EXPERT_DECODE_V2"),
      save_env("AFF_GFX12_CACHE_HINTS"),
      save_env("AFF_POOLED_MALL_MULTI"),
  };

  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_mxfp4_preshuffle(1);
  aff::expert_set_recon_tiles(0u);
  ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);

  struct Shape {
    uint32_t rows;
    uint32_t cols;
  };
  const Shape shapes[] = {
      {144u, 1024u},
      {128u, 2048u},
      {144u, 5120u},
  };
  const uint32_t nt_list[] = {1u, 5u, 8u, 15u, 16u};
  constexpr uint32_t max_nt = 32u;
  constexpr uint32_t chunk_tok = 64u;
  const float wscale = 0.75f;

  for (const Shape& sh : shapes) {
    const uint32_t rows = sh.rows;
    const uint32_t cols = sh.cols;
    const uint32_t sc_cols = cols / 128u;

    const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
    aff::AffLayerDesc L{};
    L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
    CHECK(L.stride > 0u, "compute_expert_layout failed for %ux%u", rows, cols);

    std::vector<uint8_t> raw(L.stride, 0u);
    pack_synthetic_mxfp4(rows, cols, 23u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
    pack_synthetic_mxfp4(rows, cols, 61u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
    pack_synthetic_mxfp4(cols, rows, 97u, raw.data() + L.down.data_off, raw.data() + L.down.scale_off);

    std::vector<uint8_t> tr_ps = raw, scratch;
    aff::expert_transpose_planes_host(tr_ps.data(), L, scratch, 1u);

    std::vector<uint8_t> h_x8(static_cast<size_t>(chunk_tok) * cols);
    std::vector<float> h_xs(static_cast<size_t>(chunk_tok) * sc_cols);
    for (uint32_t t = 0; t < chunk_tok; ++t) {
      for (uint32_t c = 0; c < cols; ++c) {
        const uint32_t sign = ((t * 5u + c * 7u) & 1u) << 7;
        const uint32_t ex = 4u + ((t * 3u + c * 5u) % 7u);
        const uint32_t mn = (t * 9u + c * 3u) & 7u;
        h_x8[static_cast<size_t>(t) * cols + c] = static_cast<uint8_t>(sign | (ex << 3) | mn);
      }
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        h_xs[static_cast<size_t>(t) * sc_cols + kb] =
            0.25f + 0.125f * static_cast<float>((t * 5u + kb * 3u) % 7u);
      }
    }
    std::vector<uint32_t> h_tok(max_nt);
    for (uint32_t i = 0; i < max_nt; ++i) h_tok[i] = (i * 11u + 3u) % chunk_tok;

    uint8_t *d_slab = nullptr, *d_x8 = nullptr;
    float *d_xs = nullptr, *d_yg_ref = nullptr, *d_yu_ref = nullptr, *d_yg_got = nullptr,
          *d_yu_got = nullptr;
    uint32_t* d_tok = nullptr;
    aff::ExpertTile *d_tg = nullptr, *d_tu = nullptr;
    const size_t y_bytes_max = static_cast<size_t>(rows) * max_nt * sizeof(float);

    CHECK_HIP(hipMalloc(&d_slab, tr_ps.size()));
    CHECK_HIP(hipMalloc(&d_x8, h_x8.size()));
    CHECK_HIP(hipMalloc(&d_xs, h_xs.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_yg_ref, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_yu_ref, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_yg_got, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_yu_got, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_tg, 4u * sizeof(aff::ExpertTile)));
    CHECK_HIP(hipMalloc(&d_tu, 4u * sizeof(aff::ExpertTile)));

    CHECK_HIP(hipMemcpy(d_slab, tr_ps.data(), tr_ps.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    std::vector<uint8_t> ref_g(y_bytes_max), ref_u(y_bytes_max), got_g(y_bytes_max),
        got_u(y_bytes_max);

    for (int buf_v2 : {0, 1}) {
      ::setenv("AFF_EXPERT_DECODE_V2", buf_v2 ? "1" : "0", 1);
      ::setenv("AFF_GFX12_CACHE_HINTS", buf_v2 ? "1" : "0", 1);

      for (uint32_t nt : nt_list) {
        for (bool use_tok : {false, true}) {
          for (bool y_bf16 : {false, true}) {
            const uint32_t ld_base = use_tok ? 16u : nt;
            const size_t y_bytes =
                static_cast<size_t>(rows) * ld_base * (y_bf16 ? sizeof(uint16_t) : sizeof(float));
            const uint32_t ld =
                ld_base | ((nt == 5u || nt == 16u) ? aff::kExpertTileCachePooledBit : 0u);
            for (bool use_tiles2 : {false, true}) {
              auto run_cfg = [&](int direct_b, int z_outer, void* yg, void* yu,
                                 std::vector<uint8_t>& out_g, std::vector<uint8_t>& out_u) -> int {
                ::setenv("AFF_MXFP4_PS_DIRECT_B", direct_b ? "1" : "0", 1);
                ::setenv("AFF_MOE_GU_Z_OUTER", z_outer ? "1" : "0", 1);

                aff::ExpertTile hg{};
                hg.data = d_slab + L.gate.data_off;
                hg.fields = d_slab + L.gate.scale_off;
                hg.tok = use_tok ? d_tok : nullptr;
                hg.y = yg;
                hg.nt = nt;
                hg.ld = ld;

                aff::ExpertTile hu{};
                hu.data = d_slab + L.up.data_off;
                hu.fields = d_slab + L.up.scale_off;
                hu.tok = use_tok ? d_tok : nullptr;
                hu.y = yu;
                hu.nt = nt;
                hu.ld = ld;

                CHECK_HIP(hipMemset(yg, 0x2A, y_bytes));
                CHECK_HIP(hipMemcpy(d_tg, &hg, sizeof(hg), hipMemcpyHostToDevice));
                if (use_tiles2) {
                  CHECK_HIP(hipMemset(yu, 0x55, y_bytes));
                  CHECK_HIP(hipMemcpy(d_tu, &hu, sizeof(hu), hipMemcpyHostToDevice));
                }
                aff::expert_gemm_wmma_hip(d_tg, 1u, nt, d_x8, d_xs, nullptr, rows, cols, wscale,
                                          nullptr, y_bf16, false, use_tiles2 ? d_tu : nullptr,
                                          aff::AFF_MXFP4);
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipGetLastError());
                CHECK_HIP(hipMemcpy(out_g.data(), yg, y_bytes, hipMemcpyDeviceToHost));
                if (use_tiles2) {
                  CHECK_HIP(hipMemcpy(out_u.data(), yu, y_bytes, hipMemcpyDeviceToHost));
                }
                return 0;
              };

              if (run_cfg(0, 0, d_yg_ref, d_yu_ref, ref_g, ref_u) != 0) return 1;
              if (run_cfg(1, 0, d_yg_got, d_yu_got, got_g, got_u) != 0) return 1;
              CHECK(std::memcmp(ref_g.data(), got_g.data(), y_bytes) == 0,
                    "PS_DIRECT_B=1 vs 0 gate mismatch rows=%u cols=%u nt=%u tok=%d bf16=%d v2=%d t2=%d",
                    rows, cols, nt, use_tok ? 1 : 0, y_bf16 ? 1 : 0, buf_v2, use_tiles2 ? 1 : 0);
              if (use_tiles2) {
                CHECK(std::memcmp(ref_u.data(), got_u.data(), y_bytes) == 0,
                      "PS_DIRECT_B=1 vs 0 up mismatch rows=%u cols=%u nt=%u tok=%d bf16=%d v2=%d",
                      rows, cols, nt, use_tok ? 1 : 0, y_bf16 ? 1 : 0, buf_v2);
                if (run_cfg(1, 1, d_yg_got, d_yu_got, got_g, got_u) != 0) return 1;
                CHECK(std::memcmp(ref_g.data(), got_g.data(), y_bytes) == 0,
                      "PS_DIRECT_B=1+Z_OUTER=1 gate mismatch rows=%u cols=%u nt=%u tok=%d bf16=%d v2=%d",
                      rows, cols, nt, use_tok ? 1 : 0, y_bf16 ? 1 : 0, buf_v2);
                CHECK(std::memcmp(ref_u.data(), got_u.data(), y_bytes) == 0,
                      "PS_DIRECT_B=1+Z_OUTER=1 up mismatch rows=%u cols=%u nt=%u tok=%d bf16=%d v2=%d",
                      rows, cols, nt, use_tok ? 1 : 0, y_bf16 ? 1 : 0, buf_v2);
              }
            }
          }
        }
      }

      // Multi-tile with nt=0 empty pad tiles + tiles2 (both nt<=16 DIRECT_B and nt=20 NT=2).
      for (uint32_t nt_b : {15u, 20u}) {
        const uint32_t nt_a = 5u;
        const uint32_t ld_tot = nt_a + nt_b;
        const size_t y_bytes = static_cast<size_t>(rows) * ld_tot * sizeof(uint16_t);
        auto run_multi = [&](int direct_b, int z_outer, void* yg, void* yu,
                             std::vector<uint8_t>& out_g, std::vector<uint8_t>& out_u) -> int {
          ::setenv("AFF_MXFP4_PS_DIRECT_B", direct_b ? "1" : "0", 1);
          ::setenv("AFF_MOE_GU_Z_OUTER", z_outer ? "1" : "0", 1);
          aff::ExpertTile hg[4]{};
          aff::ExpertTile hu[4]{};
          hg[0] = {d_slab + L.gate.data_off, d_slab + L.gate.scale_off, nullptr, d_tok, yg, nt_a,
                   ld_tot | aff::kExpertTileCachePooledBit};
          hg[2] = {d_slab + L.gate.data_off, d_slab + L.gate.scale_off, nullptr, d_tok + nt_a,
                   static_cast<uint16_t*>(yg) + nt_a, nt_b, ld_tot};
          hu[0] = {d_slab + L.up.data_off, d_slab + L.up.scale_off, nullptr, d_tok, yu, nt_a,
                   ld_tot | aff::kExpertTileCachePooledBit};
          hu[2] = {d_slab + L.up.data_off, d_slab + L.up.scale_off, nullptr, d_tok + nt_a,
                   static_cast<uint16_t*>(yu) + nt_a, nt_b, ld_tot};
          CHECK_HIP(hipMemset(yg, 0x11, y_bytes));
          CHECK_HIP(hipMemset(yu, 0x22, y_bytes));
          CHECK_HIP(hipMemcpy(d_tg, hg, sizeof(hg), hipMemcpyHostToDevice));
          CHECK_HIP(hipMemcpy(d_tu, hu, sizeof(hu), hipMemcpyHostToDevice));
          aff::expert_gemm_wmma_hip(d_tg, 4u, std::max(nt_a, nt_b), d_x8, d_xs, nullptr, rows,
                                    cols, wscale, nullptr, true, false, d_tu, aff::AFF_MXFP4);
          CHECK_HIP(hipDeviceSynchronize());
          CHECK_HIP(hipGetLastError());
          CHECK_HIP(hipMemcpy(out_g.data(), yg, y_bytes, hipMemcpyDeviceToHost));
          CHECK_HIP(hipMemcpy(out_u.data(), yu, y_bytes, hipMemcpyDeviceToHost));
          return 0;
        };
        if (run_multi(0, 0, d_yg_ref, d_yu_ref, ref_g, ref_u) != 0) return 1;
        if (run_multi(1, 1, d_yg_got, d_yu_got, got_g, got_u) != 0) return 1;
        CHECK(std::memcmp(ref_g.data(), got_g.data(), y_bytes) == 0,
              "MXFP4 multi-tile padded Z_OUTER gate mismatch rows=%u cols=%u nt_b=%u v2=%d",
              rows, cols, nt_b, buf_v2);
        CHECK(std::memcmp(ref_u.data(), got_u.data(), y_bytes) == 0,
              "MXFP4 multi-tile padded Z_OUTER up mismatch rows=%u cols=%u nt_b=%u v2=%d",
              rows, cols, nt_b, buf_v2);
      }
    }

    void* to_free[] = {d_slab, d_x8, d_xs, d_tok, d_yg_ref, d_yu_ref, d_yg_got, d_yu_got, d_tg, d_tu};
    for (void* p : to_free) (void)hipFree(p);
  }

  std::printf("PASS: mxfp4_ps_direct_b_and_z_outer (memcmp==0 cols=1024/2048/5120 nt=1,5,8,15,16,20 tiles2+padded)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 6: AFF_MXFP4_DEINTERLEAVE=1 vs 0 bit-exact parity (NT={1,2,4,8}, BF16/F32, TP=2 shard)
// ------------------------------------------------------------------------------------------------
int test_mxfp4_deinterleave_parity(int dev) {
  CHECK_HIP(hipSetDevice(dev));

  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
  };
  struct EnvGuard {
    bool prev_cg;
    uint32_t prev_rc;
    std::pair<bool, std::string> di, db, zo, v2, ch, pm;
    ~EnvGuard() {
      aff::expert_set_plane_layout_colgroup(prev_cg);
      aff::expert_set_recon_tiles(prev_rc);
      aff::expert_set_mxfp4_preshuffle(-1);
      auto put = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) ::setenv(k, s.second.c_str(), 1);
        else ::unsetenv(k);
      };
      put("AFF_MXFP4_DEINTERLEAVE", di);
      put("AFF_MXFP4_PS_DIRECT_B", db);
      put("AFF_MOE_GU_Z_OUTER", zo);
      put("AFF_EXPERT_DECODE_V2", v2);
      put("AFF_GFX12_CACHE_HINTS", ch);
      put("AFF_POOLED_MALL_MULTI", pm);
    }
  } guard{
      aff::expert_planes_are_colgroup_major(),
      aff::expert_recon_tiles(),
      save_env("AFF_MXFP4_DEINTERLEAVE"),
      save_env("AFF_MXFP4_PS_DIRECT_B"),
      save_env("AFF_MOE_GU_Z_OUTER"),
      save_env("AFF_EXPERT_DECODE_V2"),
      save_env("AFF_GFX12_CACHE_HINTS"),
      save_env("AFF_POOLED_MALL_MULTI"),
  };

  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_mxfp4_preshuffle(1);
  aff::expert_set_recon_tiles(0u);
  ::setenv("AFF_EXPERT_DECODE_V2", "1", 1);
  ::setenv("AFF_GFX12_CACHE_HINTS", "1", 1);
  ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);

  struct Shape { uint32_t rows, cols; };
  const Shape shapes[] = {{144u, 1152u}, {256u, 5120u}};
  const uint32_t nt_list[] = {1u, 5u, 17u, 65u};  // NT=1, 2, 4, 8 buckets
  constexpr uint32_t max_nt = 80u;
  constexpr uint32_t chunk_tok = 96u;
  const float wscale = 0.625f;

  for (const Shape& sh : shapes) {
    const uint32_t rows = sh.rows, cols = sh.cols, sc_cols = cols / 128u;
    const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
    aff::AffLayerDesc L{};
    L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
    CHECK(L.stride > 0u, "compute_expert_layout failed for %ux%u", rows, cols);

    std::vector<uint8_t> raw(L.stride, 0u);
    pack_synthetic_mxfp4(rows, cols, 31u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
    pack_synthetic_mxfp4(rows, cols, 67u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
    pack_synthetic_mxfp4(cols, rows, 89u, raw.data() + L.down.data_off, raw.data() + L.down.scale_off);

    std::vector<uint8_t> scratch, tr_def = raw, tr_on = raw, tr_off = raw;
    ::unsetenv("AFF_MXFP4_DEINTERLEAVE");
    aff::expert_transpose_planes_host(tr_def.data(), L, scratch, 1u);
    ::setenv("AFF_MXFP4_DEINTERLEAVE", "1", 1);
    aff::expert_transpose_planes_host(tr_on.data(), L, scratch, 1u);
    ::setenv("AFF_MXFP4_DEINTERLEAVE", "0", 1);
    aff::expert_transpose_planes_host(tr_off.data(), L, scratch, 1u);
    CHECK(std::memcmp(tr_def.data(), tr_on.data(), L.stride) == 0,
          "AFF_MXFP4_DEINTERLEAVE default must match =1");
    CHECK(std::memcmp(tr_on.data(), tr_off.data(), L.stride) != 0,
          "AFF_MXFP4_DEINTERLEAVE=1 must transform preshuffled nibbles");

    std::vector<uint8_t> h_x8((size_t)chunk_tok * cols);
    std::vector<float> h_xs((size_t)chunk_tok * sc_cols);
    for (uint32_t t = 0; t < chunk_tok; ++t) {
      for (uint32_t c = 0; c < cols; ++c) {
        const uint32_t sign = ((t * 5u + c * 11u) & 1u) << 7;
        const uint32_t ex = 3u + ((t * 7u + c * 3u) % 8u);
        const uint32_t mn = (t * 3u + c * 5u) & 7u;
        h_x8[(size_t)t * cols + c] = static_cast<uint8_t>(sign | (ex << 3) | mn);
      }
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        h_xs[(size_t)t * sc_cols + kb] = 0.25f + 0.125f * static_cast<float>((t * 3u + kb * 7u) % 8u);
      }
    }
    std::vector<uint32_t> h_tok(max_nt);
    for (uint32_t i = 0; i < max_nt; ++i) h_tok[i] = (i * 13u + 1u) % chunk_tok;

    uint8_t *d_slab_off = nullptr, *d_slab_on = nullptr, *d_x8 = nullptr;
    float *d_xs = nullptr, *d_yg = nullptr, *d_yu = nullptr;
    uint32_t* d_tok = nullptr;
    aff::ExpertTile *d_tg = nullptr, *d_tu = nullptr;
    const size_t y_bytes_max = (size_t)rows * max_nt * sizeof(float);
    CHECK_HIP(hipMalloc(&d_slab_off, L.stride));
    CHECK_HIP(hipMalloc(&d_slab_on, L.stride));
    CHECK_HIP(hipMalloc(&d_x8, h_x8.size()));
    CHECK_HIP(hipMalloc(&d_xs, h_xs.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_yg, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_yu, y_bytes_max));
    CHECK_HIP(hipMalloc(&d_tg, sizeof(aff::ExpertTile)));
    CHECK_HIP(hipMalloc(&d_tu, sizeof(aff::ExpertTile)));
    CHECK_HIP(hipMemcpy(d_slab_off, tr_off.data(), L.stride, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_slab_on, tr_on.data(), L.stride, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    std::vector<uint8_t> ref_g(y_bytes_max), ref_u(y_bytes_max), got_g(y_bytes_max), got_u(y_bytes_max);
    for (uint32_t nt : nt_list) {
      for (bool y_bf16 : {false, true}) {
        const size_t y_bytes = (size_t)rows * nt * (y_bf16 ? sizeof(uint16_t) : sizeof(float));
        for (int db : {0, 1}) {
          if (db && nt > 16u) continue;
          ::setenv("AFF_MXFP4_PS_DIRECT_B", db ? "1" : "0", 1);
          ::setenv("AFF_MOE_GU_Z_OUTER", db ? "1" : "0", 1);
          auto run_mode = [&](int deint, const uint8_t* slab, std::vector<uint8_t>& og,
                              std::vector<uint8_t>& ou) -> int {
            ::setenv("AFF_MXFP4_DEINTERLEAVE", deint ? "1" : "0", 1);
            aff::ExpertTile hg{slab + L.gate.data_off, slab + L.gate.scale_off, nullptr, d_tok,
                               d_yg, nt, nt};
            aff::ExpertTile hu{slab + L.up.data_off, slab + L.up.scale_off, nullptr, d_tok,
                               d_yu, nt, nt};
            CHECK_HIP(hipMemset(d_yg, 0x3C, y_bytes));
            CHECK_HIP(hipMemset(d_yu, 0xC3, y_bytes));
            CHECK_HIP(hipMemcpy(d_tg, &hg, sizeof(hg), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_tu, &hu, sizeof(hu), hipMemcpyHostToDevice));
            aff::expert_gemm_wmma_hip(d_tg, 1u, nt, d_x8, d_xs, nullptr, rows, cols, wscale,
                                      nullptr, y_bf16, false, d_tu, aff::AFF_MXFP4);
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipGetLastError());
            CHECK_HIP(hipMemcpy(og.data(), d_yg, y_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(ou.data(), d_yu, y_bytes, hipMemcpyDeviceToHost));
            return 0;
          };
          if (run_mode(0, d_slab_off, ref_g, ref_u) != 0) return 1;
          if (run_mode(1, d_slab_on, got_g, got_u) != 0) return 1;
          CHECK(std::memcmp(ref_g.data(), got_g.data(), y_bytes) == 0,
                "DEINTERLEAVE=1 vs 0 gate mismatch rows=%u cols=%u nt=%u bf16=%d db=%d",
                rows, cols, nt, y_bf16 ? 1 : 0, db);
          CHECK(std::memcmp(ref_u.data(), got_u.data(), y_bytes) == 0,
                "DEINTERLEAVE=1 vs 0 up mismatch rows=%u cols=%u nt=%u bf16=%d db=%d",
                rows, cols, nt, y_bf16 ? 1 : 0, db);
        }
      }
    }

    for (void* p : {(void*)d_slab_off, (void*)d_slab_on, (void*)d_x8, (void*)d_xs, (void*)d_tok,
                    (void*)d_yg, (void*)d_yu, (void*)d_tg, (void*)d_tu})
      (void)hipFree(p);
  }

  // Also verify expert_shard_check_host under both AFF_MXFP4_DEINTERLEAVE=0 and =1.
  {
    constexpr uint32_t hidden = 512u, inter = 2304u;
    const aff::ExpertGeometry geom{hidden, inter, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
    aff::AffLayerDesc L{};
    L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
    aff::ExpertShardLayout S{};
    CHECK(aff::expert_shard_layout(L, 2u, &S), "TP2 shard layout failed");
    std::vector<uint8_t> raw(L.stride, 0u), scratch;
    pack_synthetic_mxfp4(inter, hidden, 11u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
    pack_synthetic_mxfp4(inter, hidden, 29u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
    pack_synthetic_mxfp4(hidden, inter, 47u, raw.data() + L.down.data_off, raw.data() + L.down.scale_off);
    for (int deint : {0, 1}) {
      ::setenv("AFF_MXFP4_DEINTERLEAVE", deint ? "1" : "0", 1);
      std::vector<uint8_t> tr = raw, sh(S.stride);
      aff::expert_transpose_planes_host(tr.data(), L, scratch, 2u);
      for (uint32_t part = 0; part < 2u; ++part) {
        aff::expert_shard_host(tr.data(), L, S, 2u, part, sh.data());
        CHECK(aff::expert_shard_check_host(raw.data(), L, S, 2u, part, sh.data()) == 0u,
              "expert_shard_check_host failed deint=%d part=%u", deint, part);
      }
    }
  }

  std::printf("PASS: mxfp4_deinterleave_parity (NT=1,2,4,8 bf16/f32 direct_b memcmp==0 + TP2 shard check)\n");
  return 0;
}

}  // namespace

int main() {
  if (test_mxfp4_ps_direct_b_and_z_outer_env_offline() != 0) return 1;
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
  if (test_mxfp4_moe_plan_and_multitile(devs[0]) != 0) return 1;
  if (test_mxfp4_preshuffle_bit_exact(devs[0]) != 0) return 1;
  if (test_mxfp4_ps_direct_b_and_z_outer(devs[0]) != 0) return 1;
  if (test_mxfp4_deinterleave_parity(devs[0]) != 0) return 1;
  std::printf("PASS: test_mxfp4_kernels\n");
  return 0;
}
