#include "format/aff_format.h"
#include "gpu/batch_kernels.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/hip_common.h"
#include "quant/source_dtypes.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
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

uint16_t f32_to_bf16_cpu(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) {
    return static_cast<uint16_t>((u >> 16) | 0x40u);
  }
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32_cpu(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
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

struct ScopedEnv {
  std::string key;
  bool had = false;
  std::string val;

  explicit ScopedEnv(const char* k) : key(k) {
    const char* v = std::getenv(k);
    if (v) {
      had = true;
      val = v;
    }
  }
  ~ScopedEnv() {
    if (had) ::setenv(key.c_str(), val.c_str(), 1);
    else ::unsetenv(key.c_str());
  }
};

struct ScopedEnvUnfreeze {
  bool prev = false;
  ScopedEnvUnfreeze() : prev(aff::env_cache_frozen()) {
    aff::set_env_cache_frozen(false);
  }
  ~ScopedEnvUnfreeze() { aff::set_env_cache_frozen(prev); }
};

void fill_asym_mxfp4(uint32_t rows, uint32_t cols, uint32_t seed,
                     uint8_t* packed_out, uint8_t* scales_out) {
  static constexpr uint8_t kExps[] = {108u, 117u, 120u, 121u, 126u, 130u};
  const uint32_t nblk = cols / 32u;
  const uint32_t packed_row = cols / 2u;
  for (uint32_t r = 0u; r < rows; ++r) {
    uint8_t* pr = packed_out + static_cast<size_t>(r) * packed_row;
    uint8_t* sr = scales_out + static_cast<size_t>(r) * nblk;
    for (uint32_t b = 0u; b < nblk; ++b) {
      sr[b] = kExps[(r * 5u + b * 3u + seed) % (sizeof(kExps) / sizeof(kExps[0]))];
      uint8_t* pb = pr + static_cast<size_t>(b) * 16u;
      for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t lo = static_cast<uint8_t>((r * 13u + b * 17u + i * 3u + seed) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((r * 7u + b * 19u + i * 5u + seed + 3u) & 0x0Fu);
        pb[i] = static_cast<uint8_t>(lo | (hi << 4));
      }
    }
  }
}

void fill_asym_x8(uint32_t n_tok, uint32_t cols, uint32_t seed,
                  std::vector<uint8_t>& x8, std::vector<float>& xs) {
  const uint32_t sc_cols = cols / 128u;
  x8.resize(static_cast<size_t>(n_tok) * cols);
  xs.resize(static_cast<size_t>(n_tok) * sc_cols);
  for (uint32_t t = 0u; t < n_tok; ++t) {
    for (uint32_t kb = 0u; kb < sc_cols; ++kb) {
      xs[static_cast<size_t>(t) * sc_cols + kb] =
          0.01f + 0.004f * static_cast<float>((t * 3u + kb * 5u + seed) % 7u);
    }
    for (uint32_t c = 0u; c < cols; ++c) {
      const uint8_t mag = static_cast<uint8_t>(16u + ((t * 17u + c * 9u + seed) % 88u));
      const uint8_t sgn = static_cast<uint8_t>(((t * 3u + c * 5u + seed) & 1u) ? 0x80u : 0x00u);
      x8[static_cast<size_t>(t) * cols + c] = static_cast<uint8_t>(mag | sgn);
    }
  }
}

double dequant_gu_rel_l2(const std::vector<uint8_t>& q_ref, const std::vector<float>& s_ref,
                         const std::vector<uint8_t>& q_got, const std::vector<float>& s_got,
                         uint32_t nt, uint32_t rows) {
  const uint32_t nkb = rows / 128u;
  double num = 0.0;
  double den = 0.0;
  for (uint32_t t = 0u; t < nt; ++t) {
    for (uint32_t r = 0u; r < rows; ++r) {
      const uint32_t kb = r / 128u;
      const double a = e4m3_to_f32_cpu(q_ref[static_cast<size_t>(t) * rows + r]) *
                       s_ref[static_cast<size_t>(t) * nkb + kb];
      const double b = e4m3_to_f32_cpu(q_got[static_cast<size_t>(t) * rows + r]) *
                       s_got[static_cast<size_t>(t) * nkb + kb];
      const double d = a - b;
      num += d * d;
      den += a * a;
    }
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

int test_gu_direct_b_mxfp4() {
  ScopedEnvUnfreeze unfreeze;
  ScopedEnv g_fuse("AFF_MOE_FUSE_GU_SWIGLU");
  ScopedEnv g_sk("AFF_MOE_LOWM_SPLITK");
  ScopedEnv g_db("AFF_MOE_GU_DIRECT_B");
  ScopedEnv g_deint("AFF_MXFP4_DEINTERLEAVE");
  ScopedEnv g_bf8("AFF_MXFP4_BF8_SCALE_FOLD");
  ScopedEnv g_buf("AFF_EXPERT_BUF_V2");

  const bool prev_cg = aff::expert_planes_are_colgroup_major();
  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_mxfp4_preshuffle(1);
  ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "1", 1);
  ::setenv("AFF_MOE_LOWM_SPLITK", "0", 1);
  ::setenv("AFF_MXFP4_DEINTERLEAVE", "1", 1);
  ::setenv("AFF_MXFP4_BF8_SCALE_FOLD", "0", 1);
  ::setenv("AFF_EXPERT_BUF_V2", "1", 1);

  constexpr uint32_t rows = 256u;
  constexpr uint32_t cols = 512u;
  constexpr uint32_t n_pool = 32u;
  constexpr uint32_t max_nt = 16u;
  constexpr uint32_t nkb = rows / 128u;

  const aff::ExpertGeometry geom{cols, rows, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4};
  aff::AffLayerDesc L{};
  L.layer = 0;
  L.n_experts = 1;
  L.base_off = 0;
  L.stride = aff::compute_expert_layout(geom, L.gate, L.up, L.down);
  CHECK(L.stride > 0u, "MXFP4 compute_expert_layout failed");

  std::vector<uint8_t> raw(L.stride, 0u);
  fill_asym_mxfp4(rows, cols, 17u, raw.data() + L.gate.data_off, raw.data() + L.gate.scale_off);
  fill_asym_mxfp4(rows, cols, 41u, raw.data() + L.up.data_off, raw.data() + L.up.scale_off);
  std::memset(raw.data() + L.down.scale_off, 120, L.down.scale_size);
  std::vector<uint8_t> scratch;
  std::vector<uint8_t> tr = raw;
  aff::expert_transpose_planes_host(tr.data(), L, scratch, 1u);

  std::vector<uint8_t> h_x8;
  std::vector<float> h_xs;
  fill_asym_x8(n_pool, cols, 83u, h_x8, h_xs);

  std::vector<uint32_t> h_tok(max_nt);
  std::vector<float> h_sw(max_nt);
  for (uint32_t i = 0u; i < max_nt; ++i) {
    h_tok[i] = (i * 7u + 3u) % n_pool;
    h_sw[i] = 0.35f + 0.07f * static_cast<float>(i % 5u);
  }

  uint8_t* d_w = nullptr;
  uint8_t* d_x8 = nullptr;
  float* d_xs = nullptr;
  uint32_t* d_tok = nullptr;
  float* d_sw = nullptr;
  uint8_t* d_q = nullptr;
  float* d_s = nullptr;
  aff::ExpertTile* d_tg = nullptr;
  aff::ExpertTile* d_tu = nullptr;

  CHECK_HIP(hipMalloc(&d_w, tr.size()));
  CHECK_HIP(hipMalloc(&d_x8, h_x8.size()));
  CHECK_HIP(hipMalloc(&d_xs, h_xs.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_sw, h_sw.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_q, static_cast<size_t>(max_nt) * rows));
  CHECK_HIP(hipMalloc(&d_s, static_cast<size_t>(max_nt) * nkb * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tg, sizeof(aff::ExpertTile)));
  CHECK_HIP(hipMalloc(&d_tu, sizeof(aff::ExpertTile)));

  CHECK_HIP(hipMemcpy(d_w, tr.data(), tr.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(float), hipMemcpyHostToDevice));

  const uint32_t nt_list[] = {1u, 2u, 5u, 13u, 16u};
  for (uint32_t nt : nt_list) {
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

    const size_t q_bytes = static_cast<size_t>(nt) * rows;
    const size_t s_elems = static_cast<size_t>(nt) * nkb;
    std::vector<uint8_t> q0(q_bytes), q1(q_bytes), q2(q_bytes), qdef(q_bytes);
    std::vector<float> s0(s_elems), s1(s_elems), s2(s_elems), sdef(s_elems);

    auto run_mode = [&](const char* mode_val, std::vector<uint8_t>& q_out,
                        std::vector<float>& s_out) -> int {
      if (mode_val) ::setenv("AFF_MOE_GU_DIRECT_B", mode_val, 1);
      else ::unsetenv("AFF_MOE_GU_DIRECT_B");
      CHECK_HIP(hipMemset(d_q, 0x5A, q_bytes));
      CHECK_HIP(hipMemset(d_s, 0x00, s_elems * sizeof(float)));
      CHECK(aff::expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 1u, nt, d_x8, d_xs, nullptr, d_tok,
                                              d_sw, d_q, d_s, rows, cols, 1.0f, 10.0f, nullptr,
                                              aff::AFF_MXFP4, false, false),
            "MXFP4 GU returned false nt=%u mode=%s", nt, mode_val ? mode_val : "<unset>");
      CHECK_HIP(hipDeviceSynchronize());
      CHECK_HIP(hipMemcpy(q_out.data(), d_q, q_bytes, hipMemcpyDeviceToHost));
      CHECK_HIP(hipMemcpy(s_out.data(), d_s, s_elems * sizeof(float), hipMemcpyDeviceToHost));
      return 0;
    };

    CHECK(run_mode("0", q0, s0) == 0, "MXFP4 mode=0 failed nt=%u", nt);
    CHECK(run_mode("1", q1, s1) == 0, "MXFP4 mode=1 failed nt=%u", nt);
    CHECK(run_mode("2", q2, s2) == 0, "MXFP4 mode=2 failed nt=%u", nt);
    CHECK(run_mode(nullptr, qdef, sdef) == 0, "MXFP4 default failed nt=%u", nt);

    const double rel1 = dequant_gu_rel_l2(q0, s0, q1, s1, nt, rows);
    const double rel2 = dequant_gu_rel_l2(q0, s0, q2, s2, nt, rows);
    CHECK(rel1 < 1e-6 && std::memcmp(q0.data(), q1.data(), q_bytes) == 0 &&
              std::memcmp(s0.data(), s1.data(), s_elems * sizeof(float)) == 0,
          "MXFP4 GU direct_b=1 mismatch nt=%u rel_l2=%.3e", nt, rel1);
    CHECK(rel2 < 1e-6 && std::memcmp(q0.data(), q2.data(), q_bytes) == 0 &&
              std::memcmp(s0.data(), s2.data(), s_elems * sizeof(float)) == 0,
          "MXFP4 GU direct_b=2 mismatch nt=%u rel_l2=%.3e", nt, rel2);
    CHECK(std::memcmp(q0.data(), qdef.data(), q_bytes) == 0 &&
              std::memcmp(s0.data(), sdef.data(), s_elems * sizeof(float)) == 0,
          "MXFP4 GU default != mode=0 nt=%u", nt);
  }

  CHECK_HIP(hipFree(d_w));
  CHECK_HIP(hipFree(d_x8));
  CHECK_HIP(hipFree(d_xs));
  CHECK_HIP(hipFree(d_tok));
  CHECK_HIP(hipFree(d_sw));
  CHECK_HIP(hipFree(d_q));
  CHECK_HIP(hipFree(d_s));
  CHECK_HIP(hipFree(d_tg));
  CHECK_HIP(hipFree(d_tu));

  aff::expert_set_mxfp4_preshuffle(-1);
  aff::expert_set_plane_layout_colgroup(prev_cg);
  std::printf("PASS: test_gu_direct_b_mxfp4 (nt=1,2,5,13,16; mode 0==1==2 bit-exact)\n");
  return 0;
}

int test_gu_direct_b_q2() {
  ScopedEnvUnfreeze unfreeze;
  ScopedEnv g_fuse("AFF_MOE_FUSE_GU_SWIGLU");
  ScopedEnv g_sk("AFF_MOE_LOWM_SPLITK");
  ScopedEnv g_db("AFF_MOE_GU_DIRECT_B");
  ScopedEnv g_ht("AFF_EXPERT_HALFTR_DEDUP");
  ScopedEnv g_buf("AFF_EXPERT_BUF_V2");

  const bool prev_cg = aff::expert_planes_are_colgroup_major();
  const uint32_t prev_fmt = aff::expert_wire_format();
  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_wire_format(6u);  // kFmtQuad2S
  aff::expert_set_q2_preshuffle(0);
  ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "1", 1);
  ::setenv("AFF_MOE_LOWM_SPLITK", "0", 1);
  ::setenv("AFF_EXPERT_HALFTR_DEDUP", "1", 1);
  ::setenv("AFF_EXPERT_BUF_V2", "1", 1);

  constexpr uint32_t rows = 256u;
  constexpr uint32_t cols = 512u;
  constexpr uint32_t n_pool = 32u;
  constexpr uint32_t max_nt = 16u;
  constexpr uint32_t nkb = rows / 128u;
  constexpr float wscale = 0.5f;

  std::vector<uint32_t> h_cb(2u * 1024u);
  for (uint32_t idx = 0u; idx < 2u * 1024u; ++idx) {
    uint32_t q = 0u;
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t sign = ((idx * 3u + p) & 1u) << 7;
      const uint32_t ex = 1u + ((idx + p * 2u) % 3u);
      const uint32_t mn = (idx * 5u + p * 3u) & 7u;
      q |= (sign | (ex << 3) | mn) << (8u * p);
    }
    h_cb[idx] = q;
  }

  const size_t code_bytes = static_cast<size_t>(rows) * (cols / 2u * 5u / 8u);
  const size_t field_bytes = static_cast<size_t>(rows) * (cols / 16u * 6u / 8u);
  std::vector<uint8_t> h_cg_rm(code_bytes), h_fg_rm(field_bytes);
  std::vector<uint8_t> h_cu_rm(code_bytes), h_fu_rm(field_bytes);
  for (size_t i = 0u; i < code_bytes; ++i) {
    h_cg_rm[i] = static_cast<uint8_t>((i * 71u + 17u) & 0xFFu);
    h_cu_rm[i] = static_cast<uint8_t>((i * 59u + 37u) & 0xFFu);
  }
  for (size_t i = 0u; i < field_bytes; ++i) {
    h_fg_rm[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
    h_fu_rm[i] = static_cast<uint8_t>((i * 37u + 19u) & 0xFFu);
  }
  std::vector<uint8_t> h_cg_tr(code_bytes), h_fg_tr(field_bytes);
  std::vector<uint8_t> h_cu_tr(code_bytes), h_fu_tr(field_bytes);
  aff::expert_transpose_plane_host(h_cg_rm.data(), h_fg_rm.data(), h_cg_tr.data(), h_fg_tr.data(),
                                   rows, cols, aff::AFF_Q2P875_Q4);
  aff::expert_transpose_plane_host(h_cu_rm.data(), h_fu_rm.data(), h_cu_tr.data(), h_fu_tr.data(),
                                   rows, cols, aff::AFF_Q2P875_Q4);

  std::vector<uint16_t> h_rsg(rows), h_rsu(rows);
  for (uint32_t r = 0u; r < rows; ++r) {
    h_rsg[r] = f32_to_bf16_cpu(((r & 1u) ? -1.0f : 1.0f) * (0.35f + 0.01f * (r % 23u)));
    h_rsu[r] = f32_to_bf16_cpu(((r & 1u) ? 1.0f : -1.0f) * (0.40f + 0.01f * (r % 19u)));
  }

  std::vector<uint8_t> h_x8;
  std::vector<float> h_xs;
  fill_asym_x8(n_pool, cols, 127u, h_x8, h_xs);

  std::vector<uint32_t> h_tok(max_nt);
  std::vector<float> h_sw(max_nt);
  for (uint32_t i = 0u; i < max_nt; ++i) {
    h_tok[i] = (i * 11u + 5u) % n_pool;
    h_sw[i] = 0.25f + 0.125f * static_cast<float>(i % 7u);
  }

  uint8_t *d_cg = nullptr, *d_fg = nullptr, *d_cu = nullptr, *d_fu = nullptr;
  uint16_t *d_rsg = nullptr, *d_rsu = nullptr;
  float *d_cb = nullptr, *d_xs = nullptr, *d_sw = nullptr, *d_s = nullptr;
  uint8_t *d_x8 = nullptr, *d_q = nullptr;
  uint32_t* d_tok = nullptr;
  aff::ExpertTile *d_tg = nullptr, *d_tu = nullptr;

  CHECK_HIP(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_cg, code_bytes));
  CHECK_HIP(hipMalloc(&d_fg, field_bytes));
  CHECK_HIP(hipMalloc(&d_cu, code_bytes));
  CHECK_HIP(hipMalloc(&d_fu, field_bytes));
  CHECK_HIP(hipMalloc(&d_rsg, rows * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_rsu, rows * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_x8, h_x8.size()));
  CHECK_HIP(hipMalloc(&d_xs, h_xs.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)));
  CHECK_HIP(hipMalloc(&d_sw, h_sw.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_q, static_cast<size_t>(max_nt) * rows));
  CHECK_HIP(hipMalloc(&d_s, static_cast<size_t>(max_nt) * nkb * sizeof(float)));
  CHECK_HIP(hipMalloc(&d_tg, sizeof(aff::ExpertTile)));
  CHECK_HIP(hipMalloc(&d_tu, sizeof(aff::ExpertTile)));

  CHECK_HIP(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_cg, h_cg_tr.data(), code_bytes, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_fg, h_fg_tr.data(), field_bytes, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_cu, h_cu_tr.data(), code_bytes, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_fu, h_fu_tr.data(), field_bytes, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_rsg, h_rsg.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_rsu, h_rsu.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(float), hipMemcpyHostToDevice));

  const uint32_t nt_list[] = {1u, 2u, 5u, 13u, 16u};
  for (uint32_t nt : nt_list) {
    aff::ExpertTile htg{d_cg, d_fg, d_rsg, d_tok, nullptr, nt, nt};
    aff::ExpertTile htu{d_cu, d_fu, d_rsu, d_tok, nullptr, nt, nt};
    CHECK_HIP(hipMemcpy(d_tg, &htg, sizeof(htg), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_tu, &htu, sizeof(htu), hipMemcpyHostToDevice));

    const size_t q_bytes = static_cast<size_t>(nt) * rows;
    const size_t s_elems = static_cast<size_t>(nt) * nkb;
    std::vector<uint8_t> q0(q_bytes), q1(q_bytes), q2(q_bytes), qdef(q_bytes);
    std::vector<float> s0(s_elems), s1(s_elems), s2(s_elems), sdef(s_elems);

    auto run_mode = [&](const char* mode_val, std::vector<uint8_t>& q_out,
                        std::vector<float>& s_out) -> int {
      if (mode_val) ::setenv("AFF_MOE_GU_DIRECT_B", mode_val, 1);
      else ::unsetenv("AFF_MOE_GU_DIRECT_B");
      CHECK_HIP(hipMemset(d_q, 0x5A, q_bytes));
      CHECK_HIP(hipMemset(d_s, 0x00, s_elems * sizeof(float)));
      CHECK(aff::expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 1u, nt, d_x8, d_xs, d_cb, d_tok,
                                              d_sw, d_q, d_s, rows, cols, wscale, 10.0f, nullptr,
                                              aff::AFF_Q2P875_Q4, false, false),
            "Q2 GU returned false nt=%u mode=%s", nt, mode_val ? mode_val : "<unset>");
      CHECK_HIP(hipDeviceSynchronize());
      CHECK_HIP(hipMemcpy(q_out.data(), d_q, q_bytes, hipMemcpyDeviceToHost));
      CHECK_HIP(hipMemcpy(s_out.data(), d_s, s_elems * sizeof(float), hipMemcpyDeviceToHost));
      return 0;
    };

    CHECK(run_mode("0", q0, s0) == 0, "Q2 mode=0 failed nt=%u", nt);
    CHECK(run_mode("1", q1, s1) == 0, "Q2 mode=1 failed nt=%u", nt);
    CHECK(run_mode("2", q2, s2) == 0, "Q2 mode=2 failed nt=%u", nt);
    CHECK(run_mode(nullptr, qdef, sdef) == 0, "Q2 default failed nt=%u", nt);

    const double rel1 = dequant_gu_rel_l2(q0, s0, q1, s1, nt, rows);
    const double rel2 = dequant_gu_rel_l2(q0, s0, q2, s2, nt, rows);
    CHECK(rel1 < 1e-6 && std::memcmp(q0.data(), q1.data(), q_bytes) == 0 &&
              std::memcmp(s0.data(), s1.data(), s_elems * sizeof(float)) == 0,
          "Q2 GU direct_b=1 mismatch nt=%u rel_l2=%.3e", nt, rel1);
    CHECK(rel2 < 1e-6 && std::memcmp(q0.data(), q2.data(), q_bytes) == 0 &&
              std::memcmp(s0.data(), s2.data(), s_elems * sizeof(float)) == 0,
          "Q2 GU direct_b=2 mismatch nt=%u rel_l2=%.3e", nt, rel2);
    CHECK(std::memcmp(q0.data(), qdef.data(), q_bytes) == 0 &&
              std::memcmp(s0.data(), sdef.data(), s_elems * sizeof(float)) == 0,
          "Q2 GU default != mode=0 nt=%u", nt);
  }

  CHECK_HIP(hipFree(d_cb));
  CHECK_HIP(hipFree(d_cg));
  CHECK_HIP(hipFree(d_fg));
  CHECK_HIP(hipFree(d_cu));
  CHECK_HIP(hipFree(d_fu));
  CHECK_HIP(hipFree(d_rsg));
  CHECK_HIP(hipFree(d_rsu));
  CHECK_HIP(hipFree(d_x8));
  CHECK_HIP(hipFree(d_xs));
  CHECK_HIP(hipFree(d_tok));
  CHECK_HIP(hipFree(d_sw));
  CHECK_HIP(hipFree(d_q));
  CHECK_HIP(hipFree(d_s));
  CHECK_HIP(hipFree(d_tg));
  CHECK_HIP(hipFree(d_tu));

  aff::expert_set_q2_preshuffle(-1);
  aff::expert_set_wire_format(prev_fmt);
  aff::expert_set_plane_layout_colgroup(prev_cg);
  std::printf("PASS: test_gu_direct_b_q2 (nt=1,2,5,13,16; mode 0==1==2 bit-exact)\n");
  return 0;
}

int test_router_preload_v2() {
  ScopedEnvUnfreeze unfreeze;
  ScopedEnv g_v2("AFF_ROUTER_PRELOAD_V2");

  ::unsetenv("AFF_ROUTER_PRELOAD_V2");
  CHECK(!aff::router_preload_v2_enabled(), "AFF_ROUTER_PRELOAD_V2 must default OFF");
  ::setenv("AFF_ROUTER_PRELOAD_V2", "0", 1);
  CHECK(!aff::router_preload_v2_enabled(), "AFF_ROUTER_PRELOAD_V2=0 must disable");
  ::setenv("AFF_ROUTER_PRELOAD_V2", "1", 1);
  CHECK(aff::router_preload_v2_enabled(), "AFF_ROUTER_PRELOAD_V2=1 must enable");

  struct Case {
    uint32_t n_expert;
    uint32_t n_embd;
    uint32_t nb;
  };
  const Case cases[] = {
      {192u, 5120u, 16u},
      {384u, 5120u, 16u},
      {193u, 512u, 16u},  // odd n_expert: verifies barrier safety on partial final CTA
      {192u, 512u, 6u},   // non-multiple-of-4 nb: verifies scalar staging fallback
  };
  const uint32_t live_list[] = {1u, 2u, 6u, 16u};

  for (const Case& cs : cases) {
    const uint32_t n_expert = cs.n_expert;
    const uint32_t n_embd = cs.n_embd;
    const uint32_t nb = cs.nb;

    std::vector<uint16_t> h_w(static_cast<size_t>(n_expert) * n_embd);
    for (uint32_t e = 0u; e < n_expert; ++e) {
      for (uint32_t c = 0u; c < n_embd; ++c) {
        const float v =
            0.12f * std::sin(static_cast<float>((e * 29u + c * 7u) % 257u) * 0.05f) -
            0.04f * std::cos(static_cast<float>((e * 13u + c * 3u) % 191u) * 0.03f);
        h_w[static_cast<size_t>(e) * n_embd + c] = f32_to_bf16_cpu(v);
      }
    }
    std::vector<float> h_x(static_cast<size_t>(n_embd) * nb);
    for (uint32_t c = 0u; c < n_embd; ++c) {
      for (uint32_t t = 0u; t < nb; ++t) {
        h_x[static_cast<size_t>(c) * nb + t] =
            0.20f * std::cos(static_cast<float>((c * 11u + t * 23u) % 211u) * 0.04f) +
            0.03f * static_cast<float>((t & 1u) ? -1 : 1);
      }
    }

    uint16_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y_v2 = nullptr;
    float* d_y_v1 = nullptr;
    CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_v2, static_cast<size_t>(n_expert) * nb * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_v1, static_cast<size_t>(n_expert) * nb * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    // Precompute FP64 CPU reference for all columns [0..nb).
    std::vector<double> h_ref(static_cast<size_t>(n_expert) * nb, 0.0);
    for (uint32_t e = 0u; e < n_expert; ++e) {
      const uint16_t* wr = h_w.data() + static_cast<size_t>(e) * n_embd;
      for (uint32_t c = 0u; c < n_embd; ++c) {
        const double wv = static_cast<double>(bf16_to_f32_cpu(wr[c]));
        const float* xr = h_x.data() + static_cast<size_t>(c) * nb;
        for (uint32_t t = 0u; t < nb; ++t) {
          h_ref[static_cast<size_t>(e) * nb + t] += wv * static_cast<double>(xr[t]);
        }
      }
    }

    std::vector<float> h_y_v2(static_cast<size_t>(n_expert) * nb);
    std::vector<float> h_y_v1(static_cast<size_t>(n_expert) * nb);

    for (uint32_t live : live_list) {
      if (live > nb) continue;
      ::setenv("AFF_ROUTER_PRELOAD_V2", "1", 1);
      CHECK_HIP(hipMemset(d_y_v2, 0x00, h_y_v2.size() * sizeof(float)));
      CHECK(aff::router_bf16_preload_logits_hip(d_w, d_x, d_y_v2, n_expert, n_embd, nb, live,
                                                nullptr),
            "router V2 returned false e=%u k=%u nb=%u live=%u", n_expert, n_embd, nb, live);
      CHECK_HIP(hipDeviceSynchronize());
      CHECK_HIP(hipMemcpy(h_y_v2.data(), d_y_v2, h_y_v2.size() * sizeof(float),
                          hipMemcpyDeviceToHost));

      double max_abs = 0.0;
      double err_sq = 0.0;
      double ref_sq = 0.0;
      for (uint32_t e = 0u; e < n_expert; ++e) {
        for (uint32_t t = 0u; t < live; ++t) {
          const size_t idx = static_cast<size_t>(e) * nb + t;
          const double got = static_cast<double>(h_y_v2[idx]);
          const double ref = h_ref[idx];
          CHECK(std::isfinite(got), "non-finite router V2 output e=%u t=%u", e, t);
          const double d = std::fabs(got - ref);
          max_abs = std::max(max_abs, d);
          err_sq += d * d;
          ref_sq += ref * ref;
        }
      }
      const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
      CHECK(max_abs < 1e-4 && rel_l2 < 1e-6,
            "router V2 accuracy fail e=%u k=%u nb=%u live=%u max_abs=%.3e rel_l2=%.3e",
            n_expert, n_embd, nb, live, max_abs, rel_l2);

      ::setenv("AFF_ROUTER_PRELOAD_V2", "0", 1);
      if (live == 1u) {
        CHECK(!aff::router_bf16_preload_logits_hip(d_w, d_x, d_y_v1, n_expert, n_embd, nb, live,
                                                   nullptr),
              "router V1 must reject live=1");
      } else {
        CHECK_HIP(hipMemset(d_y_v1, 0x00, h_y_v1.size() * sizeof(float)));
        CHECK(aff::router_bf16_preload_logits_hip(d_w, d_x, d_y_v1, n_expert, n_embd, nb, live,
                                                  nullptr),
              "router V1 returned false e=%u k=%u nb=%u live=%u", n_expert, n_embd, nb, live);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(h_y_v1.data(), d_y_v1, h_y_v1.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
        for (uint32_t e = 0u; e < n_expert; ++e) {
          for (uint32_t t = 0u; t < live; ++t) {
            const size_t idx = static_cast<size_t>(e) * nb + t;
            CHECK(std::memcmp(&h_y_v2[idx], &h_y_v1[idx], sizeof(float)) == 0,
                  "router V2 != V1 bit-exact e=%u k=%u nb=%u live=%u at (%u,%u) v2=%.8g v1=%.8g",
                  n_expert, n_embd, nb, live, e, t, h_y_v2[idx], h_y_v1[idx]);
          }
        }
      }
    }

    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_y_v2));
    CHECK_HIP(hipFree(d_y_v1));
  }

  std::printf("PASS: test_router_preload_v2 (e=192/384/193, live=1,2,6,16; V2==V1 bit-exact)\n");
  return 0;
}

int test_small_m_bf16x_live() {
  ScopedEnvUnfreeze unfreeze;
  ScopedEnv g_dot2("AFF_SMALL_M_DOT2");
  ScopedEnv g_sm("AFF_SMALL_M_BF16_GEMM");
  ScopedEnv g_live("AFF_SMALL_M_LIVE");

  ::setenv("AFF_SMALL_M_BF16_GEMM", "1", 1);
  ::setenv("AFF_SMALL_M_LIVE", "1", 1);

  constexpr uint32_t rows = 24u;
  constexpr uint32_t cols = 5120u;
  constexpr uint32_t nb = 16u;

  std::vector<uint16_t> h_w(static_cast<size_t>(rows) * cols);
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t c = 0u; c < cols; ++c) {
      const float v = 0.14f * std::sin(static_cast<float>((r * 31u + c * 5u) % 251u) * 0.06f);
      h_w[static_cast<size_t>(r) * cols + c] = f32_to_bf16_cpu(v);
    }
  }
  std::vector<uint16_t> h_x(static_cast<size_t>(cols) * nb);
  for (uint32_t c = 0u; c < cols; ++c) {
    for (uint32_t t = 0u; t < nb; ++t) {
      const float v = 0.22f * std::cos(static_cast<float>((c * 13u + t * 17u) % 197u) * 0.05f);
      h_x[static_cast<size_t>(c) * nb + t] = f32_to_bf16_cpu(v);
    }
  }

  std::vector<double> h_ref(static_cast<size_t>(rows) * nb, 0.0);
  for (uint32_t r = 0u; r < rows; ++r) {
    const uint16_t* wr = h_w.data() + static_cast<size_t>(r) * cols;
    for (uint32_t c = 0u; c < cols; ++c) {
      const double wv = static_cast<double>(bf16_to_f32_cpu(wr[c]));
      const uint16_t* xr = h_x.data() + static_cast<size_t>(c) * nb;
      for (uint32_t t = 0u; t < nb; ++t) {
        h_ref[static_cast<size_t>(r) * nb + t] += wv * static_cast<double>(bf16_to_f32_cpu(xr[t]));
      }
    }
  }

  uint16_t* d_w = nullptr;
  uint16_t* d_x = nullptr;
  float* d_y = nullptr;
  const size_t y_elems = static_cast<size_t>(rows) * nb;
  CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(uint16_t)));
  CHECK_HIP(hipMalloc(&d_y, y_elems * sizeof(float)));
  CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

  std::vector<float> y_def(y_elems), y_0(y_elems), y_1(y_elems);
  const uint32_t live_list[] = {1u, 6u, 16u};
  for (uint32_t live : live_list) {
    auto run_dot2 = [&](const char* val, std::vector<float>& out) -> int {
      if (val) ::setenv("AFF_SMALL_M_DOT2", val, 1);
      else ::unsetenv("AFF_SMALL_M_DOT2");
      CHECK_HIP(hipMemset(d_y, 0x55, y_elems * sizeof(float)));
      CHECK(aff::batch_gemm_bf16x_live_hip(aff::AFF_BF16, d_w, nullptr, d_x, d_y, rows, cols, nb,
                                           live, nullptr),
            "batch_gemm_bf16x_live_hip returned false live=%u dot2=%s", live,
            val ? val : "<unset>");
      CHECK_HIP(hipDeviceSynchronize());
      CHECK_HIP(hipMemcpy(out.data(), d_y, y_elems * sizeof(float), hipMemcpyDeviceToHost));
      return 0;
    };

    CHECK(run_dot2(nullptr, y_def) == 0, "small_m default failed live=%u", live);
    CHECK(run_dot2("0", y_0) == 0, "small_m dot2=0 failed live=%u", live);
    CHECK(run_dot2("1", y_1) == 0, "small_m dot2=1 failed live=%u", live);

    CHECK(std::memcmp(y_def.data(), y_1.data(), y_elems * sizeof(float)) == 0,
          "AFF_SMALL_M_DOT2 default must equal 1 (DOT2) live=%u", live);

    auto check_vs_ref = [&](const std::vector<float>& got, const char* tag) -> int {
      double err_sq = 0.0;
      double ref_sq = 0.0;
      for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t t = 0u; t < nb; ++t) {
          const float v = got[static_cast<size_t>(r) * nb + t];
          CHECK(std::isfinite(v), "non-finite %s output r=%u t=%u live=%u", tag, r, t, live);
          if (t >= live) {
            CHECK(v == 0.0f, "trailing col not zeroed %s r=%u t=%u live=%u got=%g", tag, r, t,
                  live, v);
          } else {
            const double ref = h_ref[static_cast<size_t>(r) * nb + t];
            const double d = static_cast<double>(v) - ref;
            err_sq += d * d;
            ref_sq += ref * ref;
          }
        }
      }
      const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
      CHECK(rel_l2 < 1e-5, "small_m %s rel_l2=%.3e >= 1e-5 live=%u", tag, rel_l2, live);
      return 0;
    };

    CHECK(check_vs_ref(y_def, "default(dot2=1)") == 0, "default ref check failed live=%u", live);
    CHECK(check_vs_ref(y_0, "dot2=0") == 0, "dot2=0 ref check failed live=%u", live);
  }

  CHECK_HIP(hipFree(d_w));
  CHECK_HIP(hipFree(d_x));
  CHECK_HIP(hipFree(d_y));

  std::printf("PASS: test_small_m_bf16x_live (rows=24, cols=5120, nb=16, live=1,6,16; default==1)\n");
  return 0;
}

int test_router_fused_topk() {
  ScopedEnvUnfreeze unfreeze;
  ScopedEnv g_fused("AFF_ROUTER_FUSED_TOPK");
  ScopedEnv g_v2("AFF_ROUTER_PRELOAD_V2");
  ScopedEnv g_tk("AFF_ROUTER_TOPK_V2");

  ::unsetenv("AFF_ROUTER_FUSED_TOPK");
  CHECK(aff::router_fused_topk_enabled(), "AFF_ROUTER_FUSED_TOPK must default ON");
  ::setenv("AFF_ROUTER_FUSED_TOPK", "0", 1);
  CHECK(!aff::router_fused_topk_enabled(), "AFF_ROUTER_FUSED_TOPK=0 must disable");
  ::setenv("AFF_ROUTER_FUSED_TOPK", "1", 1);
  CHECK(aff::router_fused_topk_enabled(), "AFF_ROUTER_FUSED_TOPK=1 must enable");
  ::setenv("AFF_ROUTER_TOPK_V2", "1", 1);

  const uint32_t ne_list[] = {128u, 193u, 256u, 384u};
  const uint32_t live_list[] = {1u, 2u, 6u, 16u};
  const float res_bias_list[] = {0.0f, 0.008f};
  constexpr uint32_t n_embd = 512u;
  constexpr uint32_t nb = 16u;
  constexpr uint32_t k = 6u;
  constexpr float routed_scaling = 2.5f;

  uint32_t* d_arrive = nullptr;
  CHECK_HIP(hipMalloc(&d_arrive, sizeof(uint32_t)));
  CHECK_HIP(hipMemset(d_arrive, 0, sizeof(uint32_t)));

  for (uint32_t n_expert : ne_list) {
    std::vector<uint16_t> h_w(static_cast<size_t>(n_expert) * n_embd);
    for (uint32_t e = 0u; e < n_expert; ++e) {
      for (uint32_t c = 0u; c < n_embd; ++c) {
        const float v =
            0.14f * std::sin(static_cast<float>((e * 29u + c * 7u) % 257u) * 0.05f) -
            0.05f * std::cos(static_cast<float>((e * 13u + c * 3u) % 191u) * 0.03f);
        h_w[static_cast<size_t>(e) * n_embd + c] = f32_to_bf16_cpu(v);
      }
    }
    std::vector<float> h_x(static_cast<size_t>(n_embd) * nb);
    for (uint32_t c = 0u; c < n_embd; ++c) {
      for (uint32_t t = 0u; t < nb; ++t) {
        h_x[static_cast<size_t>(c) * nb + t] =
            0.21f * std::cos(static_cast<float>((c * 11u + t * 23u) % 211u) * 0.04f) +
            0.04f * static_cast<float>((t & 1u) ? -1 : 1);
      }
    }
    std::vector<float> h_bias(n_expert);
    std::vector<uint8_t> h_res(n_expert);
    for (uint32_t e = 0u; e < n_expert; ++e) {
      h_bias[e] = 0.02f * std::sin(static_cast<float>(e) * 0.17f);
      // Mix non-resident (0), resident (1), and protected resident (3 = bit0 | bit1).
      h_res[e] = (e % 11u == 0u) ? 3u : ((e % 3u == 0u) ? 1u : 0u);
    }

    uint16_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_bias = nullptr;
    uint8_t* d_res = nullptr;
    float* d_y_ref = nullptr;
    float* d_y_f = nullptr;
    uint32_t* d_sel_ref = nullptr;
    uint32_t* d_sel_f = nullptr;
    float* d_wt_ref = nullptr;
    float* d_wt_f = nullptr;
    uint32_t* d_n_ref = nullptr;
    uint32_t* d_n_f = nullptr;

    const size_t y_elems = static_cast<size_t>(n_expert) * nb;
    const size_t nk_max = static_cast<size_t>(nb) * k;
    CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_bias, n_expert * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_res, n_expert));
    CHECK_HIP(hipMalloc(&d_y_ref, y_elems * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y_f, y_elems * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_sel_ref, nk_max * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_sel_f, nk_max * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_wt_ref, nk_max * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_wt_f, nk_max * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_n_ref, nb * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_n_f, nb * sizeof(uint32_t)));

    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_bias, h_bias.data(), n_expert * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_res, h_res.data(), n_expert, hipMemcpyHostToDevice));

    std::vector<float> hy_ref(y_elems), hy_f(y_elems);
    std::vector<uint32_t> hsel_ref(nk_max), hsel_f(nk_max);
    std::vector<float> hwt_ref(nk_max), hwt_f(nk_max);
    std::vector<uint32_t> hn_ref(nb), hn_f(nb);

    for (uint32_t live : live_list) {
      for (float res_bias : res_bias_list) {
        const size_t nk = static_cast<size_t>(live) * k;

        // Reference: 2-launch (V1 for live>=2, V2 for live==1 since V1 rejects live==1).
        ::setenv("AFF_ROUTER_PRELOAD_V2", (live == 1u) ? "1" : "0", 1);
        CHECK_HIP(hipMemset(d_y_ref, 0x00, y_elems * sizeof(float)));
        CHECK_HIP(hipMemset(d_sel_ref, 0xEE, nk_max * sizeof(uint32_t)));
        CHECK_HIP(hipMemset(d_wt_ref, 0x00, nk_max * sizeof(float)));
        CHECK_HIP(hipMemset(d_n_ref, 0x00, nb * sizeof(uint32_t)));
        CHECK(aff::router_bf16_preload_logits_hip(d_w, d_x, d_y_ref, n_expert, n_embd, nb, live,
                                                  nullptr),
              "ref preload failed e=%u live=%u", n_expert, live);
        aff::router_topk_hip(d_y_ref, d_bias, d_res, d_sel_ref, d_wt_ref, d_n_ref, n_expert, nb,
                             live, k, 1, routed_scaling, nullptr, res_bias);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(hy_ref.data(), d_y_ref, y_elems * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hsel_ref.data(), d_sel_ref, nk * sizeof(uint32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hwt_ref.data(), d_wt_ref, nk * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hn_ref.data(), d_n_ref, live * sizeof(uint32_t), hipMemcpyDeviceToHost));

        // Fused: default (unset/1) must reject live==1 (100% kl-eval parity with v6.17);
        // mode "2" enables live==1. For live>=2, default runs bit-exact vs preload V1 + topk.
        if (live == 1u) {
          ::unsetenv("AFF_ROUTER_FUSED_TOPK");
          CHECK(!aff::router_bf16_fused_topk_hip(d_w, d_x, d_y_f, d_bias, d_res, d_sel_f, d_wt_f,
                                                 d_n_f, d_arrive, n_expert, n_embd, nb, live, k, 1,
                                                 routed_scaling, nullptr, res_bias),
                "fused router default must reject live==1 (e=%u rb=%.3f)", n_expert, res_bias);
          ::setenv("AFF_ROUTER_FUSED_TOPK", "2", 1);
        } else {
          ::unsetenv("AFF_ROUTER_FUSED_TOPK");
        }
        for (int rep = 0; rep < 3; ++rep) {
          CHECK_HIP(hipMemset(d_y_f, 0x00, y_elems * sizeof(float)));
          CHECK_HIP(hipMemset(d_sel_f, 0xAA, nk_max * sizeof(uint32_t)));
          CHECK_HIP(hipMemset(d_wt_f, 0x00, nk_max * sizeof(float)));
          CHECK_HIP(hipMemset(d_n_f, 0x00, nb * sizeof(uint32_t)));
          CHECK(aff::router_bf16_fused_topk_hip(d_w, d_x, d_y_f, d_bias, d_res, d_sel_f, d_wt_f,
                                                d_n_f, d_arrive, n_expert, n_embd, nb, live, k, 1,
                                                routed_scaling, nullptr, res_bias),
                "fused router returned false e=%u live=%u rb=%.3f rep=%d", n_expert, live,
                res_bias, rep);
          CHECK_HIP(hipDeviceSynchronize());

          uint32_t h_arr = 999u;
          CHECK_HIP(hipMemcpy(&h_arr, d_arrive, sizeof(uint32_t), hipMemcpyDeviceToHost));
          CHECK(h_arr == 0u, "arrive counter not reset to 0: got %u (e=%u live=%u rep=%d)", h_arr,
                n_expert, live, rep);

          CHECK_HIP(hipMemcpy(hy_f.data(), d_y_f, y_elems * sizeof(float), hipMemcpyDeviceToHost));
          CHECK_HIP(hipMemcpy(hsel_f.data(), d_sel_f, nk * sizeof(uint32_t), hipMemcpyDeviceToHost));
          CHECK_HIP(hipMemcpy(hwt_f.data(), d_wt_f, nk * sizeof(float), hipMemcpyDeviceToHost));
          CHECK_HIP(hipMemcpy(hn_f.data(), d_n_f, live * sizeof(uint32_t), hipMemcpyDeviceToHost));

          CHECK(std::memcmp(hsel_ref.data(), hsel_f.data(), nk * sizeof(uint32_t)) == 0,
                "fused sel mismatch e=%u live=%u rb=%.3f rep=%d", n_expert, live, res_bias, rep);
          CHECK(std::memcmp(hn_ref.data(), hn_f.data(), live * sizeof(uint32_t)) == 0,
                "fused nsel mismatch e=%u live=%u rb=%.3f rep=%d", n_expert, live, res_bias, rep);
          if (live >= 2u) {
            CHECK(std::memcmp(hy_ref.data(), hy_f.data(), y_elems * sizeof(float)) == 0,
                  "fused Y mismatch e=%u live=%u rb=%.3f rep=%d", n_expert, live, res_bias, rep);
            CHECK(std::memcmp(hwt_ref.data(), hwt_f.data(), nk * sizeof(float)) == 0,
                  "fused wt mismatch e=%u live=%u rb=%.3f rep=%d", n_expert, live, res_bias, rep);
          } else {
            double err_sq = 0.0, ref_sq = 0.0;
            for (size_t i = 0u; i < nk; ++i) {
              const double d = static_cast<double>(hwt_f[i]) - static_cast<double>(hwt_ref[i]);
              err_sq += d * d;
              ref_sq += static_cast<double>(hwt_ref[i]) * static_cast<double>(hwt_ref[i]);
            }
            const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
            CHECK(rel_l2 < 1e-6, "fused live=1 wt rel_l2=%.3e >= 1e-6 e=%u rb=%.3f rep=%d",
                  rel_l2, n_expert, res_bias, rep);
          }
        }
      }
    }

    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_bias));
    CHECK_HIP(hipFree(d_res));
    CHECK_HIP(hipFree(d_y_ref));
    CHECK_HIP(hipFree(d_y_f));
    CHECK_HIP(hipFree(d_sel_ref));
    CHECK_HIP(hipFree(d_sel_f));
    CHECK_HIP(hipFree(d_wt_ref));
    CHECK_HIP(hipFree(d_wt_f));
    CHECK_HIP(hipFree(d_n_ref));
    CHECK_HIP(hipFree(d_n_f));
  }

  CHECK_HIP(hipFree(d_arrive));
  std::printf("PASS: test_router_fused_topk (e=128/193/256/384, live=1,2,6,16, rb=0/0.008, 3x reuse)\n");
  return 0;
}

}  // namespace

int main() {
  if (!aff::hip_select_device(0)) {
    std::printf("SKIP: no gfx12 device\n");
    return 0;
  }
  CHECK(test_gu_direct_b_mxfp4() == 0, "test_gu_direct_b_mxfp4 failed");
  CHECK(test_gu_direct_b_q2() == 0, "test_gu_direct_b_q2 failed");
  CHECK(test_router_preload_v2() == 0, "test_router_preload_v2 failed");
  CHECK(test_router_fused_topk() == 0, "test_router_fused_topk failed");
  CHECK(test_small_m_bf16x_live() == 0, "test_small_m_bf16x_live failed");
  std::printf("PASS: test_v618_kernels\n");
  return 0;
}
