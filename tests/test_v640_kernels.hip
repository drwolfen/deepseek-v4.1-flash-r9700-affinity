#include "engine/host_pool.h"
#include "format/aff_format.h"
#include "format/aff_reader.h"
#include "format/aff_writer.h"
#include "gpu/batch_kernels.h"
#include "gpu/dense_gpu.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/hip_common.h"
#include "gpu/indexer_gpu.h"
#include "gpu/moe_plan.h"
#include "gpu/sampler_gpu.h"
#include "gpu/static_placement.h"
#include "gpu/tp_allreduce.h"

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_bf16_cpu(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32_cpu(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float e4m3_to_f32_cpu(uint8_t b) {
  const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
  const uint32_t ex = (b >> 3) & 0x0Fu;
  const uint32_t mn = b & 0x07u;
  if (ex == 15u && mn == 7u) return 0.0f;
  if (ex == 0u) {
    const float mag = (float)mn * (1.0f / 512.0f);
    return (b & 0x80u) ? -mag : mag;
  }
  const uint32_t u = sign | ((ex + 120u) << 23) | (mn << 20);
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

struct TempFileGuard {
  std::string path;
  ~TempFileGuard() {
    if (!path.empty()) ::unlink(path.c_str());
  }
};

void write_synthetic_aff(const std::string& path, uint32_t n_layer, uint32_t n_expert,
                         uint64_t hidden, uint64_t inter) {
  const uint64_t n_total = (uint64_t)n_layer * n_expert;
  const aff::ExpertGeometry geom{hidden, inter, aff::AFF_Q2P875, aff::AFF_Q2P875, aff::AFF_Q2P875};
  aff::AffMatrixDesc mg{}, mu{}, md{};
  const uint64_t raw_stride = aff::compute_expert_layout(geom, mg, mu, md);
  assert(raw_stride > 0u);

  std::vector<uint8_t> g_data(mg.data_size), g_sc(mg.scale_size), g_rs(mg.rscale_size);
  std::vector<uint8_t> u_data(mu.data_size), u_sc(mu.scale_size), u_rs(mu.rscale_size);
  std::vector<uint8_t> d_data(md.data_size), d_sc(md.scale_size), d_rs(md.rscale_size);
  auto fill_pat = [](std::vector<uint8_t>& v, uint8_t tag) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t)((i * 37u + tag) & 0xffu);
  };
  std::vector<float> prof(n_total);
  for (uint64_t i = 0; i < n_total; ++i) prof[i] = (float)(n_total - i);

  aff::AffWriter wr;
  std::string werr;
  std::vector<aff::LayerDecl> ldecls(n_layer, aff::LayerDecl{n_expert, geom});
  assert(wr.begin(path, R"({"test":"v640_loan"})", ldecls, {}, &werr));
  for (uint32_t l = 0; l < n_layer; ++l) {
    for (uint32_t e = 0; e < n_expert; ++e) {
      const uint8_t tag = (uint8_t)(l * 131u + e + 1u);
      fill_pat(g_data, tag);
      fill_pat(g_sc, (uint8_t)(tag + 1u));
      fill_pat(g_rs, (uint8_t)(tag + 2u));
      fill_pat(u_data, (uint8_t)(tag + 3u));
      fill_pat(u_sc, (uint8_t)(tag + 4u));
      fill_pat(u_rs, (uint8_t)(tag + 5u));
      fill_pat(d_data, (uint8_t)(tag + 6u));
      fill_pat(d_sc, (uint8_t)(tag + 7u));
      fill_pat(d_rs, (uint8_t)(tag + 8u));
      aff::ExpertData ed{
          {g_data.data(), mg.data_size, g_sc.data(), mg.scale_size, g_rs.data(), mg.rscale_size},
          {u_data.data(), mu.data_size, u_sc.data(), mu.scale_size, u_rs.data(), mu.rscale_size},
          {d_data.data(), md.data_size, d_sc.data(), md.scale_size, d_rs.data(), md.rscale_size},
      };
      assert(wr.write_expert(l, e, ed, &werr));
    }
  }
  assert(wr.write_profile(prof.data(), n_total, &werr));
  assert(wr.finalize(&werr));
}

// ------------------------------------------------------------------------------------------------
// Test 1: moe_plan n_res_slots + moe_swiglu_quant_split_hip bit-for-bit parity vs
//         expert_swiglu_quant_hip(..., taken).
// ------------------------------------------------------------------------------------------------
int check_moe_plan_nres_slots_and_swiglu_split_parity() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  const char* prev_sj = std::getenv("AFF_MOE_SINGLE_JOIN");
  const std::string saved_sj = prev_sj ? prev_sj : "";
  ::setenv("AFF_MOE_SINGLE_JOIN", "1", 1);

  hipStream_t st0 = nullptr, st1 = nullptr;
  assert(hipStreamCreateWithFlags(&st0, hipStreamNonBlocking) == hipSuccess);
  assert(hipStreamCreateWithFlags(&st1, hipStreamNonBlocking) == hipSuccess);

  struct Case {
    uint32_t nb;
    uint32_t k;
    uint32_t ne;
    int plc_mode;  // 0 = mixed (non-32-aligned n_res_slots), 1 = all resident, 2 = all pooled
  };
  const Case cases[] = {
      {12u, 6u, 256u, 0},
      {128u, 6u, 256u, 0},
      {12u, 6u, 256u, 1},
      {12u, 6u, 256u, 2},
  };
  const uint32_t inter = 1024u;
  const uint32_t nkb = inter >> 7;
  const float limit = 7.0f;

  for (const Case& tc : cases) {
    const uint32_t total = tc.nb * tc.k;
    const uint32_t cap = aff::moe_plan_tile_cap(tc.nb, tc.k, tc.ne);
    std::vector<uint64_t> h_plc(tc.ne);
    for (uint32_t e = 0; e < tc.ne; ++e) {
      const uint64_t base = 0x200000ull + (uint64_t)e * 4096ull;
      const bool res = (tc.plc_mode == 1) ? true : (tc.plc_mode == 2) ? false : ((e % 2u) == 0u);
      h_plc[e] = res ? (base | 1ull) : base;
    }

    aff::ExpertShardLayout sh{};
    sh.stride = 4096u;
    for (int pl = 0; pl < 3; ++pl) {
      sh.data_off[pl] = 256u * (uint32_t)(pl + 1);
      sh.scale_off[pl] = 1024u + 256u * (uint32_t)pl;
      sh.rscale_off[pl] = 2048u + 256u * (uint32_t)pl;
    }

    std::vector<uint32_t> h_sel(total);
    std::vector<float> h_wt(total);
    std::vector<uint32_t> counts_e(tc.ne, 0u);
    for (uint32_t t = 0; t < tc.nb; ++t) {
      for (uint32_t s = 0; s < tc.k; ++s) {
        const uint32_t e = (t * 17u + s * 31u + (tc.plc_mode == 0 && t == 0 ? 1u : 0u)) % tc.ne;
        h_sel[t * tc.k + s] = e;
        h_wt[t * tc.k + s] = 0.15f + 0.07f * (float)s + 0.001f * (float)(t & 31u);
        counts_e[e]++;
      }
    }
    uint32_t ref_res_slots = 0u;
    for (uint32_t e = 0; e < tc.ne; ++e) {
      if (h_plc[e] & 1ull) ref_res_slots += counts_e[e];
    }
    if (tc.plc_mode == 0 && tc.nb == 12u) {
      assert(ref_res_slots > 0u && ref_res_slots < total);
    }

    std::vector<uint16_t> h_g((size_t)inter * total), h_u((size_t)inter * total);
    for (size_t i = 0; i < h_g.size(); ++i) {
      h_g[i] = f32_to_bf16_cpu(std::sin((float)(i % 331u) * 0.043f) * 4.5f);
      h_u[i] = f32_to_bf16_cpu(std::cos((float)(i % 277u) * 0.037f) * 3.5f);
    }

    uint32_t *d_sel = nullptr, *d_tok = nullptr, *d_ord = nullptr, *d_run = nullptr,
             *d_col = nullptr, *d_cnt = nullptr;
    uint64_t* d_plc = nullptr;
    float *d_wt = nullptr, *d_wto = nullptr;
    uint16_t *d_bg = nullptr, *d_bu = nullptr, *d_bydn = nullptr;
    uint8_t *d_q8_ref = nullptr, *d_q8_split = nullptr;
    float *d_qs_ref = nullptr, *d_qs_split = nullptr;
    aff::ExpertTile* d_tiles = nullptr;
    aff::MoePlanStatus* d_st = nullptr;

    const size_t q8_bytes = (size_t)total * inter;
    const size_t qs_bytes = (size_t)total * nkb * sizeof(float);

    assert(hipMalloc(&d_sel, total * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_wt, total * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_plc, tc.ne * sizeof(uint64_t)) == hipSuccess);
    assert(hipMalloc(&d_tok, 2u * total * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_wto, total * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_ord, total * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_run, (tc.nb + 1u) * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_col, total * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_tiles, (size_t)3u * 8u * cap * sizeof(aff::ExpertTile)) == hipSuccess);
    assert(hipMalloc(&d_cnt, 8u * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_st, sizeof(aff::MoePlanStatus)) == hipSuccess);
    assert(hipMalloc(&d_bg, (size_t)inter * total * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_bu, (size_t)inter * total * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_bydn, 64u) == hipSuccess);
    assert(hipMalloc(&d_q8_ref, q8_bytes) == hipSuccess);
    assert(hipMalloc(&d_q8_split, q8_bytes) == hipSuccess);
    assert(hipMalloc(&d_qs_ref, qs_bytes) == hipSuccess);
    assert(hipMalloc(&d_qs_split, qs_bytes) == hipSuccess);

    assert(hipMemset(d_st, 0, sizeof(aff::MoePlanStatus)) == hipSuccess);
    assert(hipMemcpy(d_sel, h_sel.data(), total * sizeof(uint32_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_wt, h_wt.data(), total * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_plc, h_plc.data(), tc.ne * sizeof(uint64_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_bg, h_g.data(), h_g.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_bu, h_u.data(), h_u.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemset(d_q8_ref, 0x55, q8_bytes) == hipSuccess);
    assert(hipMemset(d_q8_split, 0xAA, q8_bytes) == hipSuccess);
    assert(hipMemset(d_qs_ref, 0x55, qs_bytes) == hipSuccess);
    assert(hipMemset(d_qs_split, 0xAA, qs_bytes) == hipSuccess);

    aff::MoePlanArgs A{};
    A.sel = d_sel;
    A.wt = d_wt;
    A.plc = d_plc;
    A.layer = 0u;
    A.nb_tok = tc.nb;
    A.k = tc.k;
    A.n_expert = tc.ne;
    A.tok = d_tok;
    A.wt_out = d_wto;
    A.ord = d_ord;
    A.run = d_run;
    A.slot_col = d_col;
    A.tiles = d_tiles;
    A.counts = d_cnt;
    A.status = d_st;
    A.shard = sh;
    A.bg = d_bg;
    A.bu = d_bu;
    A.bydn = d_bydn;
    A.tile_cap = cap;

    assert(aff::moe_plan_hip(A, nullptr));
    assert(hipDeviceSynchronize() == hipSuccess);

    aff::MoePlanStatus st{};
    assert(hipMemcpy(&st, d_st, sizeof(st), hipMemcpyDeviceToHost) == hipSuccess);
    assert(st.taken == total && st.bad == 0u && st.over == 0u);
    assert(st.n_res_slots == ref_res_slots);

    aff::expert_swiglu_quant_hip(d_bg, d_bu, d_wto, d_q8_ref, d_qs_ref, inter, total, limit,
                                 nullptr);
    assert(hipDeviceSynchronize() == hipSuccess);

    // Run part=0 [0, n_res_slots) on st0 and part=1 [n_res_slots, taken) on st1 concurrently.
    aff::moe_swiglu_quant_split_hip(d_bg, d_bu, d_wto, d_q8_split, d_qs_split, inter, d_st, 0u,
                                    limit, st0, total);
    aff::moe_swiglu_quant_split_hip(d_bg, d_bu, d_wto, d_q8_split, d_qs_split, inter, d_st, 1u,
                                    limit, st1, total);
    assert(hipStreamSynchronize(st0) == hipSuccess);
    assert(hipStreamSynchronize(st1) == hipSuccess);
    assert(hipGetLastError() == hipSuccess);

    std::vector<uint8_t> h_q8_ref(q8_bytes), h_q8_split(q8_bytes);
    std::vector<float> h_qs_ref((size_t)total * nkb), h_qs_split((size_t)total * nkb);
    assert(hipMemcpy(h_q8_ref.data(), d_q8_ref, q8_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(h_q8_split.data(), d_q8_split, q8_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(h_qs_ref.data(), d_qs_ref, qs_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(h_qs_split.data(), d_qs_split, qs_bytes, hipMemcpyDeviceToHost) == hipSuccess);

    assert(std::memcmp(h_q8_ref.data(), h_q8_split.data(), q8_bytes) == 0);
    assert(std::memcmp(h_qs_ref.data(), h_qs_split.data(), qs_bytes) == 0);

    for (void* p : {(void*)d_sel, (void*)d_wt, (void*)d_plc, (void*)d_tok, (void*)d_wto,
                    (void*)d_ord, (void*)d_run, (void*)d_col, (void*)d_tiles, (void*)d_cnt,
                    (void*)d_st, (void*)d_bg, (void*)d_bu, (void*)d_bydn, (void*)d_q8_ref,
                    (void*)d_q8_split, (void*)d_qs_ref, (void*)d_qs_split}) {
      (void)hipFree(p);
    }
  }

  (void)hipStreamDestroy(st0);
  (void)hipStreamDestroy(st1);
  if (prev_sj) ::setenv("AFF_MOE_SINGLE_JOIN", saved_sj.c_str(), 1);
  else ::unsetenv("AFF_MOE_SINGLE_JOIN");

  std::printf("PASS: check_moe_plan_nres_slots_and_swiglu_split_parity (nb=12,128 mixed/res/pool, memcmp==0)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 2: expert_kernel NT=8 af_all (nb=128) + NT=1 (nb=6) + kHalfTR g32[2] shuffle dedup
//         with buffer_load (BUF_V2=true) vs row-major reference & CPU dequant+matmul, including
//         non-multiple-of-32 rows.
// ------------------------------------------------------------------------------------------------
int check_expert_nt8_khalf_tr_dedup_parity() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  const bool prev_tr = aff::expert_planes_are_colgroup_major();
  const uint32_t prev_fmt = aff::expert_wire_format();
  const uint32_t prev_recon = aff::expert_recon_tiles();
  const char* prev_v2 = std::getenv("AFF_EXPERT_DECODE_V2");
  const std::string saved_v2 = prev_v2 ? prev_v2 : "";
  const char* prev_ch = std::getenv("AFF_GFX12_CACHE_HINTS");
  const std::string saved_ch = prev_ch ? prev_ch : "";

  auto restore_state = [&]() {
    aff::expert_set_plane_layout_colgroup(prev_tr);
    aff::expert_set_wire_format(prev_fmt);
    aff::expert_set_recon_tiles(prev_recon);
    if (prev_v2) ::setenv("AFF_EXPERT_DECODE_V2", saved_v2.c_str(), 1);
    else ::unsetenv("AFF_EXPERT_DECODE_V2");
    if (prev_ch) ::setenv("AFF_GFX12_CACHE_HINTS", saved_ch.c_str(), 1);
    else ::unsetenv("AFF_GFX12_CACHE_HINTS");
  };

  // Enable buffer_load (BUF_V2=true) so TR=1 exercises kHalfTR + kHalfTrDedup + buf_load_u32x3/x2.
  ::setenv("AFF_EXPERT_DECODE_V2", "1", 1);
  ::setenv("AFF_GFX12_CACHE_HINTS", "1", 1);
  aff::expert_set_wire_format(6u);  // kFmtQuad2S
  aff::expert_set_recon_tiles(0u);

  const uint32_t cols = 512u, sc_cols = cols / 128u;
  const float wscale = 0.75f;

  std::vector<uint32_t> h_cb(2u * 1024u);
  for (uint32_t idx = 0; idx < 2u * 1024u; ++idx) {
    uint32_t q = 0;
    for (uint32_t p = 0; p < 4u; ++p) {
      const uint32_t sign = ((idx * 3u + p) & 1u) << 7;
      const uint32_t ex = 1u + ((idx + p * 2u) % 3u);
      const uint32_t mn = (idx * 5u + p * 3u) & 7u;
      q |= (sign | (ex << 3) | mn) << (8u * p);
    }
    h_cb[idx] = q;
  }

  const uint32_t max_chunk_tok = 160u;
  std::vector<uint8_t> h_x8((size_t)max_chunk_tok * cols);
  std::vector<float> h_xs((size_t)max_chunk_tok * sc_cols);
  for (uint32_t t = 0; t < max_chunk_tok; ++t) {
    for (uint32_t c = 0; c < cols; ++c) {
      const uint32_t sign = ((t + c) & 1u) << 7;
      const uint32_t ex = 4u + ((t * 3u + c) % 4u);
      const uint32_t mn = (t * 7u + c * 5u) & 7u;
      h_x8[(size_t)t * cols + c] = (uint8_t)(sign | (ex << 3) | mn);
    }
    for (uint32_t kb = 0; kb < sc_cols; ++kb) {
      h_xs[(size_t)t * sc_cols + kb] = 0.25f + 0.125f * (float)((t + kb) % 5u);
    }
  }

  float* d_cb = nullptr;
  uint8_t* d_x8 = nullptr;
  float* d_xs = nullptr;
  uint32_t* d_tok = nullptr;
  aff::ExpertTile* d_tiles = nullptr;
  assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
  assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_tok, 128u * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_tiles, 2u * sizeof(aff::ExpertTile)) == hipSuccess);
  assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) ==
         hipSuccess);

  float worst_ref_err = 0.0f;
  // Test both 128 rows and non-multiple-of-32 rows (101).
  for (uint32_t rows : {128u, 101u}) {
    const size_t code_bytes = (size_t)rows * (cols / 2u * 5u / 8u);
    const size_t field_bytes = (size_t)rows * (cols / 16u * 6u / 8u);
    std::vector<uint8_t> h_codes(code_bytes), h_fields(field_bytes);
    for (size_t i = 0; i < code_bytes; ++i) h_codes[i] = (uint8_t)((i * 73u + rows + 19u) & 0xFFu);
    for (size_t i = 0; i < field_bytes; ++i) h_fields[i] = (uint8_t)((i * 41u + rows + 7u) & 0xFFu);

    std::vector<uint8_t> tr_codes(code_bytes), tr_fields(field_bytes);
    aff::expert_transpose_plane_host(h_codes.data(), h_fields.data(), tr_codes.data(),
                                     tr_fields.data(), rows, cols);

    std::vector<uint16_t> h_rscales(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      const float rs = 0.5f + 0.01f * (float)(r % 37u);
      h_rscales[r] = f32_to_bf16_cpu((r & 1u) ? -rs : rs);
    }

    // CPU dequantize reference
    const uint32_t cbr = cols / 2u * 5u / 8u;
    const uint32_t fbr = cols / 16u * 6u / 8u;
    std::vector<float> h_w_ref((size_t)rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint8_t* crow = h_codes.data() + (size_t)r * cbr;
      const uint8_t* frow = h_fields.data() + (size_t)r * fbr;
      for (uint32_t b = 0; b < cols / 16u; ++b) {
        const uint32_t fb = b * 6u, fi = fb >> 3;
        const uint32_t fw = (uint32_t)frow[fi] |
                            ((fb & 7u) > 2u ? ((uint32_t)frow[fi + 1] << 8) : 0u);
        const uint32_t field = (fw >> (fb & 7u)) & 63u;
        const uint32_t add = (field & 7u) * 0x08080808u;
        const uint32_t neg = (field & 8u) * 0x10101010u;
        const uint32_t rsh = (field & 16u) ? 16u : 0u;
        const uint32_t var = (field >> 5) & 1u;
        uint64_t win = 0;
        for (uint32_t i = 0; i < 5u; ++i) win |= (uint64_t)crow[(size_t)b * 5u + i] << (8u * i);
        for (uint32_t i = 0; i < 4u; ++i) {
          const uint32_t code = (uint32_t)((win >> (10u * i)) & 1023u);
          uint32_t q = (h_cb[var * 1024u + code] + add) ^ neg;
          if (rsh) q = (q >> 16) | (q << 16);
          for (uint32_t p = 0; p < 4u; ++p) {
            h_w_ref[(size_t)r * cols + b * 16u + i * 4u + p] =
                e4m3_to_f32_cpu((uint8_t)((q >> (8u * p)) & 0xFFu));
          }
        }
      }
    }

    uint8_t *d_codes_rm = nullptr, *d_fields_rm = nullptr;
    uint8_t *d_codes_tr = nullptr, *d_fields_tr = nullptr;
    uint16_t* d_rscales = nullptr;
    float *d_y_rm = nullptr, *d_y_tr = nullptr;
    assert(hipMalloc(&d_codes_rm, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_fields_rm, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_codes_tr, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_fields_tr, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_rscales, rows * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_y_rm, (size_t)rows * 256u * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_y_tr, (size_t)rows * 256u * sizeof(float)) == hipSuccess);

    assert(hipMemcpy(d_codes_rm, h_codes.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_fields_rm, h_fields.data(), field_bytes, hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_codes_tr, tr_codes.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_fields_tr, tr_fields.data(), field_bytes, hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_rscales, h_rscales.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) ==
           hipSuccess);

    // NT=1 narrow decode (nb=6) and NT=8 wide prefill (nb=128, af_all path)
    for (uint32_t nt : {6u, 128u}) {
      std::vector<uint32_t> h_tok(nt);
      for (uint32_t t = 0; t < nt; ++t) h_tok[t] = (t * 7u + 13u) % max_chunk_tok;
      assert(hipMemcpy(d_tok, h_tok.data(), nt * sizeof(uint32_t), hipMemcpyHostToDevice) ==
             hipSuccess);

      const uint32_t ld = 2u * nt;
      std::vector<aff::ExpertTile> h_tiles(2);
      for (uint32_t ti = 0; ti < 2u; ++ti) {
        h_tiles[ti].data = d_codes_rm;
        h_tiles[ti].fields = d_fields_rm;
        h_tiles[ti].rscales = d_rscales;
        h_tiles[ti].tok = (ti == 0u) ? d_tok : nullptr;
        h_tiles[ti].y = d_y_rm + (size_t)ti * nt;
        h_tiles[ti].nt = nt;
        h_tiles[ti].ld = ld;
      }
      aff::expert_set_plane_layout_colgroup(false);
      assert(hipMemcpy(d_tiles, h_tiles.data(), 2u * sizeof(aff::ExpertTile),
                       hipMemcpyHostToDevice) == hipSuccess);
      aff::expert_gemm_wmma_hip(d_tiles, 2u, nt, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                                /*y_bf16=*/false, /*allow_recon=*/false, nullptr);

      for (uint32_t ti = 0; ti < 2u; ++ti) {
        h_tiles[ti].data = d_codes_tr;
        h_tiles[ti].fields = d_fields_tr;
        h_tiles[ti].y = d_y_tr + (size_t)ti * nt;
      }
      aff::expert_set_plane_layout_colgroup(true);
      assert(hipMemcpy(d_tiles, h_tiles.data(), 2u * sizeof(aff::ExpertTile),
                       hipMemcpyHostToDevice) == hipSuccess);
      aff::expert_gemm_wmma_hip(d_tiles, 2u, nt, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                                /*y_bf16=*/false, /*allow_recon=*/false, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipGetLastError() == hipSuccess);

      std::vector<float> y_rm((size_t)rows * ld), y_tr((size_t)rows * ld);
      assert(hipMemcpy(y_rm.data(), d_y_rm, y_rm.size() * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);
      assert(hipMemcpy(y_tr.data(), d_y_tr, y_tr.size() * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);

      // TR=1 (buffer_load + kHalfTR g32[2] shuffle dedup) must be bit-exact with TR=0 row-major.
      assert(std::memcmp(y_rm.data(), y_tr.data(), y_rm.size() * sizeof(float)) == 0);

      float max_ref_err = 0.0f;
      for (uint32_t ti = 0; ti < 2u; ++ti) {
        for (uint32_t r = 0; r < rows; ++r) {
          const float rs = bf16_to_f32_cpu(h_rscales[r]) * wscale;
          for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t tid = (ti == 0u) ? h_tok[t] : t;
            double acc = 0.0;
            for (uint32_t kb = 0; kb < sc_cols; ++kb) {
              double blk = 0.0;
              for (uint32_t c = kb * 128u; c < (kb + 1u) * 128u; ++c) {
                blk += (double)h_w_ref[(size_t)r * cols + c] *
                       (double)e4m3_to_f32_cpu(h_x8[(size_t)tid * cols + c]);
              }
              acc += blk * (double)h_xs[(size_t)tid * sc_cols + kb];
            }
            const float ref = (float)(acc * (double)rs);
            const float got = y_tr[(size_t)r * ld + ti * nt + t];
            assert(std::isfinite(got));
            max_ref_err = std::max(max_ref_err, std::fabs(got - ref));
          }
        }
      }
      assert(max_ref_err < 1e-2f);
      worst_ref_err = std::max(worst_ref_err, max_ref_err);
    }

    for (void* p : {(void*)d_codes_rm, (void*)d_fields_rm, (void*)d_codes_tr, (void*)d_fields_tr,
                    (void*)d_rscales, (void*)d_y_rm, (void*)d_y_tr}) {
      (void)hipFree(p);
    }
  }

  for (void* p : {(void*)d_cb, (void*)d_x8, (void*)d_xs, (void*)d_tok, (void*)d_tiles}) {
    (void)hipFree(p);
  }
  restore_state();
  std::printf("PASS: check_expert_nt8_khalf_tr_dedup_parity (rows=128,101 nt=6,128 memcmp==0 max_ref_err=%.3e)\n",
              worst_ref_err);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 3: sampler_gpu logit-space top_k + LDS compaction + 1024-thread bitonic sort parity
// ------------------------------------------------------------------------------------------------
int check_sampler_gpu_logit_topk_bitonic_parity() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  auto cpu_sample_ref = [](const float* logits, uint32_t vocab, uint32_t query, float u0,
                           float u1, aff::SampleParams p) -> aff::SpecDraw {
    if (!(p.temperature > 0.0f)) {
      float bv = -INFINITY;
      uint32_t bi = 0xFFFFFFFFu;
      for (uint32_t v = 0; v < vocab; ++v) {
        const float x = logits[v];
        if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
      }
      return {bi, bi, (query == bi) ? 1.0f : 0.0f};
    }

    float m = -INFINITY;
    for (uint32_t v = 0; v < vocab; ++v) m = std::fmax(m, logits[v]);
    double z = 0.0;
    const float inv_t = 1.0f / p.temperature;
    for (uint32_t v = 0; v < vocab; ++v) z += (double)std::exp((logits[v] - m) * inv_t);
    if (!std::isfinite(m) || !std::isfinite((float)z) || !(z > 0.0)) {
      return {0u, 0u, 0.0f};
    }

    struct Cand { uint32_t id; float logit; float prob; };
    std::vector<Cand> cands;
    cands.reserve(vocab);
    for (uint32_t v = 0; v < vocab; ++v) {
      const float pr = (float)(std::exp((logits[v] - m) * inv_t) / z);
      cands.push_back({v, logits[v], pr});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
      if (a.prob != b.prob) return a.prob > b.prob;
      if (a.logit != b.logit) return a.logit > b.logit;
      return a.id < b.id;
    });

    size_t keep = cands.size();
    if (p.top_k > 0u && p.top_k < vocab) {
      const float kth_logit = cands[p.top_k - 1u].logit;
      size_t k_end = p.top_k;
      while (k_end < keep && cands[k_end].logit == kth_logit) ++k_end;
      keep = k_end;
    }
    if (p.top_p < 1.0f && keep > 0u) {
      double acc = 0.0;
      size_t p_end = keep;
      for (size_t i = 0; i < keep; ++i) {
        acc += cands[i].prob;
        if ((float)acc >= p.top_p) {
          const float thresh = cands[i].prob;
          p_end = i + 1u;
          while (p_end < keep && cands[p_end].prob == thresh) ++p_end;
          break;
        }
      }
      keep = p_end;
    }
    if (p.min_p > 0.0f && keep > 0u) {
      const float floor_p = (float)(p.min_p / z);
      size_t m_end = 0u;
      while (m_end < keep && !(cands[m_end].prob < floor_p)) ++m_end;
      keep = m_end;
    }
    double kt = 0.0, ke = 0.0, pq = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      if (cands[i].prob <= 0.0f) continue;
      kt += cands[i].prob;
      if (cands[i].id == query) pq += cands[i].prob;
      else ke += cands[i].prob;
    }
    auto draw = [&](float u, double total, uint32_t excl) -> uint32_t {
      if (!(total > 0.0) || keep == 0u) return 0u;
      const double want = (double)u * total;
      double acc = 0.0;
      uint32_t last = 0u;
      for (size_t i = 0; i < keep; ++i) {
        if (cands[i].prob <= 0.0f || cands[i].id == excl) continue;
        last = cands[i].id;
        acc += cands[i].prob;
        if (acc >= want) return cands[i].id;
      }
      return last;
    };
    return {
        draw(u0, kt, 0xFFFFFFFFu),
        draw(u1, ke, query),
        kt > 0.0 ? (float)(pq / kt) : 0.0f,
    };
  };

  constexpr uint32_t vocab = 4099u;
  constexpr uint32_t n = 4u;
  float* d_logits = nullptr;
  uint32_t* d_q = nullptr;
  float* d_u = nullptr;
  aff::SpecDraw* d_out = nullptr;
  assert(hipMalloc(&d_logits, (size_t)n * vocab * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_q, n * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_u, 2u * n * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_out, n * sizeof(aff::SpecDraw)) == hipSuccess);

  auto run_batch = [&](const std::vector<float>& h_logits, const std::vector<uint32_t>& h_q,
                       const std::vector<float>& h_u, aff::SampleParams sp,
                       std::vector<aff::SpecDraw>& got) {
    assert(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(aff::batch_sample_hip(d_logits, vocab, n, 1u, vocab, d_q, d_u, sp, d_out, nullptr));
    assert(hipDeviceSynchronize() == hipSuccess);
    got.resize(n);
    assert(hipMemcpy(got.data(), d_out, n * sizeof(aff::SpecDraw), hipMemcpyDeviceToHost) ==
           hipSuccess);
  };

  // Case A: Exact logit ties -> verify ascending token_id order from bitonic sort,
  //         top_k = 1 & top_k = 50 & -inf exclusion, temp = 2.0.
  {
    std::vector<float> h_logits((size_t)n * vocab, -20.0f);
    // Pos 0: 8 exact ties at 10.0f in scrambled order + 42 distinct logits [9.5 .. 5.4] + some -inf
    const uint32_t ties0[8] = {3900u, 12u, 2048u, 7u, 1500u, 333u, 999u, 41u};
    for (uint32_t id : ties0) h_logits[id] = 10.0f;
    for (uint32_t i = 0; i < 42u; ++i) {
      const uint32_t id = 400u + i * 7u;
      h_logits[id] = 9.5f - 0.1f * (float)i;
    }
    for (uint32_t i = 0; i < 100u; ++i) h_logits[100u + i] = -INFINITY;

    // Pos 1: 4 exact ties at 10.0f with top_k = 50 -> test multiple u slices in bitonic tie order
    const uint32_t ties1[4] = {3000u, 100u, 2500u, 50u};
    for (uint32_t id : ties1) h_logits[vocab + id] = 10.0f;

    // Pos 2: -inf everywhere except 3 tied finite logits {500, 100, 200}
    std::fill(h_logits.begin() + 2 * vocab, h_logits.begin() + 3 * vocab, -INFINITY);
    h_logits[2 * vocab + 500u] = 6.0f;
    h_logits[2 * vocab + 100u] = 6.0f;
    h_logits[2 * vocab + 200u] = 6.0f;

    // Pos 3: distinct top-50 descending logits with gap
    for (uint32_t i = 0; i < 60u; ++i) h_logits[3 * vocab + (4000u - i * 29u)] = 12.0f - 0.1f * i;

    const std::vector<uint32_t> h_q = {7u, 100u, 200u, 4000u};
    const std::vector<float> h_u = {0.02f, 0.02f, 0.35f, 0.50f, 0.40f, 0.70f, 0.25f, 0.60f};

    std::vector<aff::SpecDraw> got;
    aff::SampleParams sp{};
    sp.temperature = 2.0f;
    sp.top_k = 50u;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    run_batch(h_logits, h_q, h_u, sp, got);

    for (uint32_t pos = 0; pos < n; ++pos) {
      const aff::SpecDraw ref = cpu_sample_ref(h_logits.data() + (size_t)pos * vocab, vocab,
                                               h_q[pos], h_u[2 * pos], h_u[2 * pos + 1], sp);
      assert(got[pos].tok == ref.tok);
      assert(got[pos].tok_excl == ref.tok_excl);
      assert(std::fabs(got[pos].p_query - ref.p_query) < 1e-4f);
    }
    // Verify ascending tie-break explicitly on Pos 1 ({50, 100, 2500, 3000}):
    // u0=0.35 -> 2nd tie (100), query=100, u1=0.50 -> 2nd remaining tie (2500).
    assert(got[1].tok == 100u && got[1].tok_excl == 2500u);
    assert(got[2].tok == 200u && got[2].tok_excl == 500u);

    // Also test top_k = 1 on unique max & tied max
    sp.top_k = 1u;
    h_logits[vocab + 50u] = 15.0f;
    run_batch(h_logits, h_q, h_u, sp, got);
    assert(got[1].tok == 50u);
    assert(got[3].tok == 4000u && got[3].p_query == 1.0f);
  }

  // Case B: top_k = 2048 (full kCandCap LDS compaction + 1024-thread bitonic sort)
  //         across top_p = 1.0, top_p = 0.9, min_p = 0.05, temp = 2.0.
  {
    std::vector<float> h_logits((size_t)n * vocab, -30.0f);
    for (uint32_t pos = 0; pos < n; ++pos) {
      // Top 2048 tokens with clear separation above token 2049, including exact ties.
      for (uint32_t r = 0; r < 2048u; ++r) {
        const uint32_t id = (r * 257u + pos * 131u) % vocab;
        // Ensure unique indices when vocab=4099 (prime! gcd(257, 4099) == 1)
        const uint32_t bucket = r / 4u;
        h_logits[(size_t)pos * vocab + id] = 10.0f - 0.015f * (float)bucket;
      }
    }
    const std::vector<uint32_t> h_q = {0u, 131u, 262u, 393u};
    const std::vector<float> h_u = {0.15f, 0.45f, 0.62f, 0.88f, 0.05f, 0.33f, 0.77f, 0.91f};

    const aff::SampleParams configs[] = {
        {2.0f, 1.0f, 2048u, 0.0f, 1.0f, 0u},
        {2.0f, 0.9f, 2048u, 0.0f, 1.0f, 0u},
        {2.0f, 1.0f, 2048u, 0.05f, 1.0f, 0u},
        {2.0f, 0.9f, 50u, 0.05f, 1.0f, 0u},
    };
    std::vector<aff::SpecDraw> got;
    for (const aff::SampleParams& sp : configs) {
      run_batch(h_logits, h_q, h_u, sp, got);
      for (uint32_t pos = 0; pos < n; ++pos) {
        const aff::SpecDraw ref = cpu_sample_ref(h_logits.data() + (size_t)pos * vocab, vocab,
                                                 h_q[pos], h_u[2 * pos], h_u[2 * pos + 1], sp);
        assert(got[pos].tok < vocab && got[pos].tok_excl < vocab);
        assert(got[pos].tok == ref.tok);
        assert(got[pos].tok_excl == ref.tok_excl);
        assert(std::fabs(got[pos].p_query - ref.p_query) < 1e-4f);
      }
    }
  }

  // Case C: +inf, -inf, NaN edge cases (both greedy temp=0 and stochastic temp=2.0).
  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)n * vocab, -1.0f);
    // Pos 0: +inf tie at {2000, 50}
    h_logits[2000u] = INFINITY;
    h_logits[50u] = INFINITY;
    // Pos 1: NaN + -inf + finite max at 321
    h_logits[vocab + 10u] = qnan;
    h_logits[vocab + 11u] = -INFINITY;
    h_logits[vocab + 321u] = 9.0f;
    // Pos 2: all -inf
    std::fill(h_logits.begin() + 2 * vocab, h_logits.begin() + 3 * vocab, -INFINITY);
    // Pos 3: finite + -inf (logit_order_ok == true)
    std::fill(h_logits.begin() + 3 * vocab, h_logits.begin() + 4 * vocab, -INFINITY);
    h_logits[3 * vocab + 888u] = 5.0f;
    h_logits[3 * vocab + 77u] = 5.0f;

    const std::vector<uint32_t> h_q = {50u, 321u, 0u, 77u};
    const std::vector<float> h_u = {0.2f, 0.8f, 0.3f, 0.7f, 0.4f, 0.6f, 0.1f, 0.9f};
    std::vector<aff::SpecDraw> got;

    // Greedy (temp=0): +inf tie picks lowest id 50; NaN ignored and picks 321; all -inf picks 0.
    aff::SampleParams sp_greedy{};
    sp_greedy.temperature = 0.0f;
    sp_greedy.top_p = 1.0f;
    run_batch(h_logits, h_q, h_u, sp_greedy, got);
    assert(got[0].tok == 50u && got[0].p_query == 1.0f);
    assert(got[1].tok == 321u && got[1].p_query == 1.0f);
    assert(got[2].tok == 0u);
    assert(got[3].tok == 77u && got[3].p_query == 1.0f);

    // Stochastic (temp=2.0, top_k=50, top_p=0.9, min_p=0.05):
    // Pos 0 (+inf), Pos 1 (NaN), Pos 2 (all -inf) must not hang or write OOB/NaN;
    // Pos 3 (finite + -inf) must match CPU reference {77, 888}.
    aff::SampleParams sp_st{};
    sp_st.temperature = 2.0f;
    sp_st.top_k = 50u;
    sp_st.top_p = 0.9f;
    sp_st.min_p = 0.05f;
    run_batch(h_logits, h_q, h_u, sp_st, got);
    for (uint32_t pos = 0; pos < 3u; ++pos) {
      assert(got[pos].tok < vocab && got[pos].tok_excl < vocab);
      assert(std::isfinite(got[pos].p_query));
    }
    assert(got[3].tok == 77u && got[3].tok_excl == 888u &&
           std::fabs(got[3].p_query - 0.5f) < 1e-4f);
  }

  for (void* p : {(void*)d_logits, (void*)d_q, (void*)d_u, (void*)d_out}) (void)hipFree(p);
  std::printf("PASS: check_sampler_gpu_logit_topk_bitonic_parity (ties, +-inf/NaN, top_k=1/50/2048, temp=2.0)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 4: tp_allreduce narrow AFF_TP_AR_NARROW_BLK mixed grid-width lockstep (2+ GPUs)
// ------------------------------------------------------------------------------------------------
int check_tp_allreduce_narrow_mixed_grid_lockstep() {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    std::printf("SKIP: check_tp_allreduce_narrow_mixed_grid_lockstep (need 2+ GPUs)\n");
    return 0;
  }
  int can01 = 0, can10 = 0;
  if (hipDeviceCanAccessPeer(&can01, devs[0], devs[1]) != hipSuccess || !can01 ||
      hipDeviceCanAccessPeer(&can10, devs[1], devs[0]) != hipSuccess || !can10) {
    std::printf("SKIP: check_tp_allreduce_narrow_mixed_grid_lockstep (P2P disabled)\n");
    return 0;
  }

  const char* env_narrow = std::getenv("AFF_TP_AR_NARROW_BLK");
  int expected_narrow_blk = 4;
  if (env_narrow && *env_narrow) {
    expected_narrow_blk = std::max(1, std::min((int)aff::kTpHcnMaxBlocks, std::atoi(env_narrow)));
  } else {
    ::setenv("AFF_TP_AR_NARROW_BLK", "4", 1);
  }

  constexpr uint32_t E = 5120u, NH = 4u;
  constexpr uint32_t nb_narrow = 6u, nb_pre = 16u, live = 6u, nb_wide = 512u;
  constexpr uint32_t kIters = 32u;
  const size_t wide_n = (size_t)E * nb_wide;
  const size_t narrow_blk_elems = (size_t)E * nb_pre;
  const size_t hc_elems = (size_t)NH * E * nb_pre;
  const size_t part_elems = (size_t)2u * aff::kHcnChunks * nb_pre;

  aff::TpContext ctx;
  std::string err;
  int dev_ids[2] = {devs[0], devs[1]};
  assert(aff::tp_init(&ctx, wide_n, &err, nullptr, 2u, dev_ids));

  // Per-iteration narrow buffers so all 32 back-to-back rounds execute with zero host syncs
  // between rounds and every single round's output is verified bit-exact at the end.
  std::vector<uint16_t*> d_hc_in[2], d_hc_out[2];
  std::vector<float*> d_blk_narrow[2];
  float *d_post[2] = {}, *d_comb[2] = {}, *d_pre[2] = {}, *d_cur[2] = {}, *d_part[2] = {};
  float *d_wide_in[2][2] = {}, *d_wide_out[2][2] = {};

  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
    d_hc_in[r].resize(kIters);
    d_hc_out[r].resize(kIters);
    d_blk_narrow[r].resize(kIters);
    for (uint32_t it = 0; it < kIters; ++it) {
      assert(hipMalloc(&d_hc_in[r][it], hc_elems * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_hc_out[r][it], hc_elems * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_blk_narrow[r][it], narrow_blk_elems * sizeof(float)) == hipSuccess);
    }
    assert(hipMalloc(&d_post[r], (size_t)NH * nb_pre * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_comb[r], (size_t)NH * NH * nb_pre * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_pre[r], (size_t)NH * nb_pre * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_cur[r], narrow_blk_elems * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_part[r], part_elems * sizeof(float)) == hipSuccess);
    for (int p = 0; p < 2; ++p) {
      assert(hipMalloc(&d_wide_in[r][p], wide_n * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_wide_out[r][p], wide_n * sizeof(float)) == hipSuccess);
    }
  }

  std::vector<uint16_t> h_hc(hc_elems);
  std::vector<float> h_post(NH * nb_pre), h_comb(NH * NH * nb_pre), h_pre(NH * nb_pre);
  for (size_t i = 0; i < hc_elems; ++i)
    h_hc[i] = f32_to_bf16_cpu(0.03f * (float)((int)(i % 29u) - 14));
  for (size_t i = 0; i < h_post.size(); ++i) {
    h_post[i] = 0.25f + 0.02f * (float)(i % 7u);
    h_pre[i] = 0.1f + 0.04f * (float)(i % 5u);
  }
  for (size_t i = 0; i < h_comb.size(); ++i)
    h_comb[i] = 0.015f * (float)((int)(i % 11u) - 5);

  std::vector<std::vector<float>> h_nb0(kIters, std::vector<float>(narrow_blk_elems));
  std::vector<std::vector<float>> h_nb1(kIters, std::vector<float>(narrow_blk_elems));
  for (uint32_t it = 0; it < kIters; ++it) {
    for (size_t i = 0; i < narrow_blk_elems; ++i) {
      h_nb0[it][i] = std::sin((float)((i + it * 17u) % 509u) * 0.013f);
      h_nb1[it][i] = std::cos((float)((i + it * 23u) % 499u) * 0.019f);
    }
  }

  std::vector<float> h_w0[2], h_w1[2];
  for (int p = 0; p < 2; ++p) {
    h_w0[p].resize(wide_n);
    h_w1[p].resize(wide_n);
    for (size_t i = 0; i < wide_n; ++i) {
      h_w0[p][i] = std::sin((float)((i + (size_t)p * 37u) % 613u) * 0.011f);
      h_w1[p][i] = std::cos((float)((i + (size_t)p * 41u) % 599u) * 0.017f);
    }
  }

  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
    assert(hipMemcpy(d_post[r], h_post.data(), h_post.size() * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_comb[r], h_comb.data(), h_comb.size() * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_pre[r], h_pre.data(), h_pre.size() * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemset(d_part[r], 0, part_elems * sizeof(float)) == hipSuccess);
    for (uint32_t it = 0; it < kIters; ++it) {
      assert(hipMemcpy(d_hc_in[r][it], h_hc.data(), hc_elems * sizeof(uint16_t),
                       hipMemcpyHostToDevice) == hipSuccess);
      const auto& src = (r == 0) ? h_nb0[it] : h_nb1[it];
      assert(hipMemcpy(d_blk_narrow[r][it], src.data(), narrow_blk_elems * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
    }
    for (int p = 0; p < 2; ++p) {
      const auto& ws = (r == 0) ? h_w0[p] : h_w1[p];
      assert(hipMemcpy(d_wide_in[r][p], ws.data(), wide_n * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemset(d_wide_out[r][p], 0, wide_n * sizeof(float)) == hipSuccess);
    }
    assert(hipDeviceSynchronize() == hipSuccess);
  }

  // Launch 32 back-to-back alternating (narrow nb=6/16 + wide nb=512) collectives with zero syncs.
  for (uint32_t it = 0; it < kIters; ++it) {
    const bool with_pre = ((it & 1u) == 0u);
    const uint32_t nb_n = with_pre ? nb_pre : nb_narrow;
    uint16_t* const out_hc[aff::kTpMaxRanks] = {d_hc_out[0][it], d_hc_out[1][it]};
    float* const blk_n[aff::kTpMaxRanks] = {d_blk_narrow[0][it], d_blk_narrow[1][it]};
    const uint16_t* const hc_in[aff::kTpMaxRanks] = {d_hc_in[0][it], d_hc_in[1][it]};
    const float* const post_p[aff::kTpMaxRanks] = {d_post[0], d_post[1]};
    const float* const comb_p[aff::kTpMaxRanks] = {d_comb[0], d_comb[1]};
    const float* const pre_p[aff::kTpMaxRanks] = {d_pre[0], d_pre[1]};
    float* const cur_p[aff::kTpMaxRanks] = {d_cur[0], d_cur[1]};
    float* const part_p[aff::kTpMaxRanks] = {d_part[0], d_part[1]};
    uint32_t npart = 0u;

    assert(aff::tp_ar_batch_hc_expand(
        ctx, out_hc, blk_n, hc_in, post_p, comb_p, E, NH, nb_n, live, true, 1, nullptr, 0u, 0u,
        0u, nb_n, E, 0u, with_pre ? pre_p : nullptr, with_pre ? cur_p : nullptr,
        with_pre ? part_p : nullptr, with_pre ? &npart : nullptr));
    if (with_pre) assert(npart == (uint32_t)expected_narrow_blk);

    float* const w_in[aff::kTpMaxRanks] = {d_wide_in[0][it & 1u], d_wide_in[1][it & 1u]};
    float* const w_out[aff::kTpMaxRanks] = {d_wide_out[0][it & 1u], d_wide_out[1][it & 1u]};
    aff::tp_all_reduce(ctx, w_in, w_out, wide_n, aff::TpReduce::Exact);
  }

  aff::tp_sync(ctx);
  aff::tp_check(ctx);

  // Verify CPU reference bit-exactness across all 32 narrow rounds + both wide buffers.
  std::vector<uint16_t> got_hc0(hc_elems), got_hc1(hc_elems);
  for (uint32_t it = 0; it < kIters; ++it) {
    const uint32_t nb_n = ((it & 1u) == 0u) ? nb_pre : nb_narrow;
    assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
    assert(hipMemcpy(got_hc0.data(), d_hc_out[0][it], hc_elems * sizeof(uint16_t),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipSetDevice(ctx.dev[1]) == hipSuccess);
    assert(hipMemcpy(got_hc1.data(), d_hc_out[1][it], hc_elems * sizeof(uint16_t),
                     hipMemcpyDeviceToHost) == hipSuccess);

    for (uint32_t h = 0; h < NH; ++h) {
      for (uint32_t d = 0; d < E; ++d) {
        for (uint32_t b = 0; b < live; ++b) {
          const size_t h_idx = ((size_t)h * E + d) * nb_n + b;
          const size_t b_idx = (size_t)d * nb_n + b;
          const float reduced = h_nb0[it][b_idx] + h_nb1[it][b_idx];
          float acc = reduced * h_post[(size_t)h * nb_n + b];
          for (uint32_t j = 0; j < NH; ++j) {
            const float c = h_comb[((size_t)j * NH + h) * nb_n + b];
            const float hv = bf16_to_f32_cpu(h_hc[((size_t)j * E + d) * nb_n + b]);
            acc += c * hv;
          }
          const uint16_t ref_bf16 = f32_to_bf16_cpu(acc);
          assert(got_hc0[h_idx] == got_hc1[h_idx]);
          assert(std::fabs(bf16_to_f32_cpu(got_hc0[h_idx]) - bf16_to_f32_cpu(ref_bf16)) <= 1e-2f);
        }
      }
    }
  }

  std::vector<float> got_w0(wide_n), got_w1(wide_n);
  for (int p = 0; p < 2; ++p) {
    assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
    assert(hipMemcpy(got_w0.data(), d_wide_out[0][p], wide_n * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipSetDevice(ctx.dev[1]) == hipSuccess);
    assert(hipMemcpy(got_w1.data(), d_wide_out[1][p], wide_n * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(std::memcmp(got_w0.data(), got_w1.data(), wide_n * sizeof(float)) == 0);
    for (size_t i = 0; i < wide_n; ++i) {
      const float ref = h_w0[p][i] + h_w1[p][i];
      assert(got_w0[i] == ref);
    }
  }

  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
    for (uint32_t it = 0; it < kIters; ++it) {
      (void)hipFree(d_hc_in[r][it]);
      (void)hipFree(d_hc_out[r][it]);
      (void)hipFree(d_blk_narrow[r][it]);
    }
    for (void* p : {(void*)d_post[r], (void*)d_comb[r], (void*)d_pre[r], (void*)d_cur[r],
                    (void*)d_part[r], (void*)d_wide_in[r][0], (void*)d_wide_in[r][1],
                    (void*)d_wide_out[r][0], (void*)d_wide_out[r][1]}) {
      (void)hipFree(p);
    }
  }
  aff::tp_free(&ctx);

  std::printf("PASS: check_tp_allreduce_narrow_mixed_grid_lockstep (%u iters, narrow_blk=%d vs 32, bit-exact)\n",
              kIters, expected_narrow_blk);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 5: vram_loan reclaim_vram_loan_used partial reclaim & burst refill +
//         DenseGpu batch_attn_q_norm_proj + batch_indexer_q D.q8_tail_src reuse parity.
// ------------------------------------------------------------------------------------------------
int check_vram_loan_partial_reclaim_and_tail_quant_reuse() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  // Part A: StaticPlacement::reclaim_vram_loan_used partial reclaim & burst refill (TP=2)
  if (devs.size() >= 2u) {
    const char* prev_vl = std::getenv("AFF_VRAM_LOAN");
    const std::string saved_vl = prev_vl ? prev_vl : "";
    ::setenv("AFF_VRAM_LOAN", "1", 1);

    TempFileGuard tmp;
    tmp.path = "/tmp/aff_v640_loan_test_" + std::to_string((long)::getpid()) + ".aff";
    const uint32_t n_layer = 1u, n_expert = 16u;
    const uint64_t hidden = 512u, inter = 1024u;
    write_synthetic_aff(tmp.path, n_layer, n_expert, hidden, inter);

    aff::AffReader rd;
    std::string err;
    assert(rd.open(tmp.path, &err));

    aff::Codebook cb;
    cb.pair = 2;
    cb.v.assign(128u, 0.5f);

    aff::StaticPlacement sp;
    const int dev_ids[2] = {devs[0], devs[1]};
    sp.set_rank_plan(dev_ids, 2u);
    sp.set_driver_headroom_mib(64.0);
    // Tiny budget (0.001 GiB ~= 1 MiB) so only a handful of experts are VRAM-resident and >= 8 are pooled.
    assert(sp.init(&rd, cb, /*budget_gib=*/0.001, n_layer, n_expert, 0u, 0u, &err));

    hipStream_t cst[2] = {};
    void* cst_ptrs[2] = {};
    for (int d = 0; d < 2; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipStreamCreateWithFlags(&cst[d], hipStreamNonBlocking) == hipSuccess);
      cst_ptrs[d] = (void*)cst[d];
    }
    sp.set_compute_streams(cst_ptrs, 2u);

    aff::HostExpertPool pool;
    assert(pool.init(&rd, /*budget_bytes=*/(64ull << 20),
                     [](void*, uint32_t, uint32_t) { return true; }, nullptr, n_layer, n_expert,
                     &err, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0u, 0u));
    assert(sp.set_host_pool(&pool));
    assert(sp.pool_full());

    std::vector<uint32_t> pooled;
    for (uint32_t e = 0; e < n_expert; ++e) {
      if (!sp.resident(0u, e)) pooled.push_back(e);
    }
    assert(pooled.size() >= 6u);

    const size_t ss = ((sp.pool_out_stride() / 2u) + 255ull) & ~255ull;
    assert(ss > 0u);
    void *buf_a[2] = {}, *buf_b[2] = {};
    for (int d = 0; d < 2; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipMalloc(&buf_a[d], 2u * ss) == hipSuccess);
      assert(hipMalloc(&buf_b[d], 2u * ss) == hipSuccess);
      const aff::StaticPlacement::LoanRange ranges[2] = {
          {buf_a[d], 2u * ss},
          {buf_b[d], 2u * ss},
      };
      assert(sp.set_vram_loan_ranges((size_t)d, ranges, 2u));
      assert(sp.loan_slot_count((size_t)d) == 4u);
    }

    sp.mark_vram_loan_eligible(true);
    assert(sp.vram_loan_eligible());

    // Admit 3 pooled experts into slots 0, 1 (buf_a) and slot 2 (buf_b), then retire copies to
    // published via a tiny resident-only run_batch_device dispatch (which triggers loan_tick_admit).
    assert(sp.loan_admit_slot(0u, 0u, pooled[0], cst[0]));
    assert(sp.loan_admit_slot(0u, 0u, pooled[1], cst[0]));
    assert(sp.loan_admit_slot(0u, 0u, pooled[2], cst[0]));
    assert(hipSetDevice(dev_ids[0]) == hipSuccess);
    assert(hipStreamSynchronize(cst[0]) == hipSuccess);

    const bool prev_colgroup = aff::expert_planes_are_colgroup_major();
    const uint32_t prev_fmt = aff::expert_wire_format();
    aff::expert_set_plane_layout_colgroup(true);
    aff::expert_set_wire_format(aff::expert_wire_format_for_quant(aff::AFF_Q2P875));
    assert(sp.resident(0u, 0u));
    float *d_dx[2] = {}, *d_dblock[2] = {};
    for (int d = 0; d < 2; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipMalloc(&d_dx[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_dblock[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMemset(d_dx[d], 0, hidden * sizeof(float)) == hipSuccess);
      assert(hipMemset(d_dblock[d], 0, hidden * sizeof(float)) == hipSuccess);
    }
    const uint32_t sel0 = 0u;
    const float w0 = 1.0f;
    uint8_t handled0 = 0u;
    const float* dx_arr[2] = {d_dx[0], d_dx[1]};
    float* dbl_arr[2] = {d_dblock[0], d_dblock[1]};
    assert(sp.run_batch_device(0u, &sel0, &w0, 1u, 1u, dx_arr, dbl_arr, 1u, (uint32_t)hidden,
                               (uint32_t)inter, 0.0f, cst_ptrs, &handled0) == 2u);
    assert(handled0 == 1u);
    for (int d = 0; d < 2; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipStreamSynchronize(cst[d]) == hipSuccess);
      (void)hipFree(d_dx[d]);
      (void)hipFree(d_dblock[d]);
    }
    aff::expert_set_plane_layout_colgroup(prev_colgroup);
    aff::expert_set_wire_format(prev_fmt);

    // Admit a 4th expert (in-flight / copying state in slot 3 on buf_b).
    assert(sp.loan_admit_slot(0u, 0u, pooled[3], cst[0]));
    assert(sp.loan_active_count(0u) == 4u);

    // Verify published slot 0 points inside buf_a[0] [0, ss) with kPlcResident (bit 0) set.
    const uint64_t w0_loaned = sp.plc_at(0u, 0u, pooled[0]);
    assert((w0_loaned & 1ull) == 1ull);
    const uint64_t w0_addr = w0_loaned & ~1ull;
    assert(w0_addr >= (uint64_t)(uintptr_t)buf_a[0] &&
           w0_addr < (uint64_t)(uintptr_t)buf_a[0] + ss);

    // Partial reclaim 1: reclaim ONLY [buf_a[0], buf_a[0] + ss) -> slot 0 reclaimed, slots 1, 2, 3 intact!
    const aff::StaticPlacement::LoanRange used1[1] = {{buf_a[0], ss}};
    const aff::StaticPlacement::LoanRange* uptr1[2] = {used1, nullptr};
    const size_t ucnt1[2] = {1u, 0u};
    sp.reclaim_vram_loan_used(2u, uptr1, ucnt1);
    assert(sp.loan_active_count(0u) == 3u);
    assert(sp.plc_at(0u, 0u, pooled[0]) ==
           (uint64_t)(uintptr_t)sp.pool_shard_dev(0u, pooled[0], 0u));
    assert(sp.plc_at(0u, 0u, pooled[1]) == (((uint64_t)(uintptr_t)buf_a[0] + ss) | 1ull));
    assert(sp.plc_at(0u, 0u, pooled[2]) == ((uint64_t)(uintptr_t)buf_b[0] | 1ull));

    // Partial reclaim 2: reclaim buf_b[0] -> slots 2 and 3 reclaimed, slot 1 still active!
    const aff::StaticPlacement::LoanRange used2[1] = {{buf_b[0], 2u * ss}};
    const aff::StaticPlacement::LoanRange* uptr2[2] = {used2, nullptr};
    const size_t ucnt2[2] = {1u, 0u};
    sp.reclaim_vram_loan_used(2u, uptr2, ucnt2);
    assert(sp.loan_active_count(0u) == 1u);
    assert(sp.plc_at(0u, 0u, pooled[1]) == (((uint64_t)(uintptr_t)buf_a[0] + ss) | 1ull));
    assert(sp.plc_at(0u, 0u, pooled[2]) ==
           (uint64_t)(uintptr_t)sp.pool_shard_dev(0u, pooled[2], 0u));

    // Burst refill after partial reclaim: re-enable eligibility & admit into freed slots.
    sp.mark_vram_loan_eligible(true);
    assert(sp.loan_admit_slot(0u, 0u, pooled[4], cst[0]));
    assert(sp.loan_admit_slot(0u, 0u, pooled[5], cst[0]));
    assert(hipSetDevice(dev_ids[0]) == hipSuccess);
    assert(hipStreamSynchronize(cst[0]) == hipSuccess);
    assert(sp.loan_active_count(0u) == 3u);

    sp.reclaim_vram_loan();
    assert(sp.loan_active_count(0u) == 0u);
    for (int d = 0; d < 2; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipStreamDestroy(cst[d]) == hipSuccess);
      (void)hipFree(buf_a[d]);
      (void)hipFree(buf_b[d]);
    }

    if (prev_vl) ::setenv("AFF_VRAM_LOAN", saved_vl.c_str(), 1);
    else ::unsetenv("AFF_VRAM_LOAN");
  }

  // Part B: DenseGpu batch_attn_q_norm_proj + batch_indexer_q D.q8_tail_src reuse parity
  {
    const uint32_t n_embd = 512u, n_hc = 4u, n_head = 32u, width = 512u, n_rot = 64u;
    const uint32_t qr_dim = 256u, rank_wo = 128u, idx_head = 32u, idx_dim = aff::kIdxDim;
    const uint32_t topk = 64u, vocab = 256u, max_mid = 4096u;
    const uint32_t seed_n = 16u, test_n = 32u;

    auto make_fp8 = [&](uint64_t rows, uint64_t cols, float phase, std::vector<uint8_t>& w,
                        std::vector<uint8_t>& sc) {
      w.resize((size_t)rows * cols);
      sc.assign((size_t)((rows + 127u) / 128u) * ((cols + 127u) / 128u), 0x7fu);
      for (size_t i = 0; i < w.size(); ++i) {
        const uint8_t mag = (uint8_t)((i * 7u + (uint32_t)(phase * 13.0f)) % 0x38u);
        w[i] = (uint8_t)((i & 1u) ? (0x80u | mag) : mag);
      }
    };
    auto make_bf16 = [&](uint64_t rows, uint64_t cols, float amp, std::vector<uint16_t>& w) {
      w.resize((size_t)rows * cols);
      for (size_t i = 0; i < w.size(); ++i)
        w[i] = f32_to_bf16_cpu(amp * std::sin((float)((i % 211u) + 1u) * 0.13f));
    };

    std::vector<uint8_t> w_qa, s_qa, w_qb, s_qb, w_kv, s_kv, w_iqb, s_iqb, w_ip, s_ip, w_ob, s_ob;
    std::vector<uint16_t> w_fn, w_ckv, w_csc, w_iwk, w_oa;
    make_fp8(qr_dim, n_embd, 1.0f, w_qa, s_qa);
    make_fp8((uint64_t)n_head * width, qr_dim, 2.0f, w_qb, s_qb);
    make_fp8(width, n_embd, 3.0f, w_kv, s_kv);
    make_fp8((uint64_t)idx_head * idx_dim, qr_dim, 4.0f, w_iqb, s_iqb);
    make_fp8(idx_head, n_embd, 5.0f, w_ip, s_ip);
    make_fp8(n_embd, (uint64_t)n_head * rank_wo, 6.0f, w_ob, s_ob);
    make_bf16(n_hc * 2u + n_hc * n_hc, (uint64_t)n_embd * n_hc, 0.02f, w_fn);
    make_bf16(width, n_embd, 0.03f, w_ckv);
    make_bf16(width, n_embd, 0.03f, w_csc);
    make_bf16(idx_dim, width, 0.04f, w_iwk);
    make_bf16((uint64_t)n_head * rank_wo, width, 0.03f, w_oa);

    std::vector<float> v_sv(n_hc * 2u + n_hc * n_hc, 0.0f);
    std::vector<float> v_bv(n_hc * 2u + n_hc * n_hc, 0.0f);
    for (uint32_t i = 0; i < n_hc; ++i) {
      v_bv[i] = 1.0f;
      v_bv[n_hc + i] = 0.25f;
      v_bv[2u * n_hc + i * n_hc + i] = 1.0f;
    }
    std::vector<float> v_nw(n_embd, 1.0f), v_qn(qr_dim, 1.0f), v_kn(width, 1.0f),
        v_ikn(idx_dim, 1.0f), v_cnorm(width, 1.0f);

    auto run_tail_pass = [&](uint32_t cap, std::vector<float>& hc_out) {
      aff::DenseGpu dg;
      std::string err;
      assert(dg.init(max_mid, n_embd, &err, 1u));
      assert(dg.hc_init(n_embd, n_hc, &err));
      const uint32_t comp_rows[1] = {seed_n + test_n};
      assert(dg.attn_init(1u, n_head, width, n_rot, 512u, comp_rows, aff::KvDtype::FP8R, 512u,
                          512u, &err));
      assert(dg.batch_init(cap, n_embd, n_hc, n_head, width, max_mid, vocab, topk, &err));
      const uint32_t ratios[1] = {1u};
      const uint8_t key_layers[1] = {1u};
      assert(dg.reserve_runtime(1u, ratios, width, idx_dim, idx_head, &err, key_layers));

      const auto dops = dg.ops();
      const auto bops = dg.batch_ops();
      dops.set_no_qrms(dops.ctx, true);
      dops.set_shift_pre(dops.ctx, true);
      const uint32_t owner[1] = {0u};
      dops.set_kv_owner(dops.ctx, owner, 1u);
      dops.set_idx_owner(dops.ctx, owner, 1u);

      const int32_t h_fn = dops.reg(dops.ctx, "blk.0.hc_fn", w_fn.data(), nullptr, aff::AFF_BF16,
                                    n_hc * 2u + n_hc * n_hc, (uint64_t)n_embd * n_hc);
      const int32_t h_sv = dops.reg_vec(dops.ctx, v_sv.data(), v_sv.size());
      const int32_t h_bv = dops.reg_vec(dops.ctx, v_bv.data(), v_bv.size());
      const int32_t h_nw = dops.reg_vec(dops.ctx, v_nw.data(), v_nw.size());
      const int32_t h_qa = dops.reg(dops.ctx, "blk.0.attn_q_a", w_qa.data(), s_qa.data(),
                                    aff::AFF_FP8_E4M3, qr_dim, n_embd);
      const int32_t h_qb = dops.reg(dops.ctx, "blk.0.attn_q_b", w_qb.data(), s_qb.data(),
                                    aff::AFF_FP8_E4M3, (uint64_t)n_head * width, qr_dim);
      const int32_t h_kv = dops.reg(dops.ctx, "blk.0.attn_kv", w_kv.data(), s_kv.data(),
                                    aff::AFF_FP8_E4M3, width, n_embd);
      const int32_t h_qn = dops.reg_vec(dops.ctx, v_qn.data(), v_qn.size());
      const int32_t h_kn = dops.reg_vec(dops.ctx, v_kn.data(), v_kn.size());
      const int32_t h_ckv = dops.reg(dops.ctx, "blk.0.comp_wkv", w_ckv.data(), nullptr,
                                     aff::AFF_BF16, width, n_embd);
      const int32_t h_csc = dops.reg(dops.ctx, "blk.0.comp_wgate", w_csc.data(), nullptr,
                                     aff::AFF_BF16, width, n_embd);
      const int32_t h_iwk = dops.reg(dops.ctx, "blk.0.idx_wk", w_iwk.data(), nullptr,
                                     aff::AFF_BF16, idx_dim, width);
      const int32_t h_iqb = dops.reg(dops.ctx, "blk.0.idx_wq_b", w_iqb.data(), s_iqb.data(),
                                     aff::AFF_FP8_E4M3, (uint64_t)idx_head * idx_dim, qr_dim);
      const int32_t h_ip = dops.reg(dops.ctx, "blk.0.idx_proj", w_ip.data(), s_ip.data(),
                                    aff::AFF_FP8_E4M3, idx_head, n_embd);
      const int32_t h_oa = dops.reg(dops.ctx, "blk.0.attn_out_a", w_oa.data(), nullptr,
                                    aff::AFF_BF16, (uint64_t)n_head * rank_wo, width);
      const int32_t h_ob = dops.reg(dops.ctx, "blk.0.attn_out_b", w_ob.data(), s_ob.data(),
                                    aff::AFF_FP8_E4M3, n_embd, (uint64_t)n_head * rank_wo);
      assert(h_fn >= 0 && h_sv >= 0 && h_bv >= 0 && h_nw >= 0 && h_qa >= 0 && h_qb >= 0 &&
             h_kv >= 0 && h_qn >= 0 && h_kn >= 0 && h_ckv >= 0 && h_csc >= 0 && h_iwk >= 0 &&
             h_iqb >= 0 && h_ip >= 0 && h_oa >= 0 && h_ob >= 0);

      const aff::RopeDerived rope{1.0f, 1.0f, 1.0f, 0.0f, 1.0f};
      auto run_chunk = [&](uint32_t n_tok, uint32_t pos0, uint32_t n_keys,
                           const std::vector<uint32_t>& n_comp_v) {
        std::vector<float> emb((size_t)n_tok * n_embd);
        for (size_t i = 0; i < emb.size(); ++i)
          emb[i] = 0.2f * std::sin((float)((i + pos0 * 17u) % 313u) * 0.07f);
        assert(bops.begin(bops.ctx, n_tok, pos0, emb.data(), n_embd, n_hc));
        assert(bops.hc_pre(bops.ctx, h_fn, h_sv, h_bv, h_nw, n_embd, n_hc, 2u, 1e-6f, 1e-6f,
                           nullptr));
        assert(bops.attn_qkv(bops.ctx, h_qa, h_qb, h_qn, h_kv, h_kn, n_embd, qr_dim, n_head,
                             width, n_rot, rope, 1e-6f, nullptr, true));
        std::vector<float> ape((size_t)n_tok * width, 0.01f);
        aff::Model::CompressArgs ca{};
        ca.layer = 0u;
        ca.n = n_tok;
        ca.pos0 = pos0;
        ca.ratio = 1u;
        ca.n_out = n_tok;
        ca.h_kv = h_ckv;
        ca.h_sc = h_csc;
        ca.ape = ape.data();
        ca.norm = v_cnorm.data();
        ca.width = width;
        ca.idx_dim = idx_dim;
        ca.n_rot = n_rot;
        ca.n_embd = n_embd;
        ca.slot0 = pos0;
        ca.idx_slot0 = pos0;
        ca.rope = rope;
        ca.eps = 1e-6f;
        ca.h_idx_wk = h_iwk;
        ca.idx_k_norm = v_ikn.data();
        assert(bops.compress(bops.ctx, ca));
        assert(bops.kv_commit(bops.ctx, 0u, 0u, n_tok, pos0, width, n_rot));
        if (n_keys > 0u) {
          assert(bops.indexer_q(bops.ctx, h_iqb, (uint64_t)idx_head * idx_dim, qr_dim, idx_head,
                                idx_dim, h_ip, n_embd, 0.015625f));
          aff::Model::IndexArgs ia{};
          ia.layer = 0u;
          ia.n = n_tok;
          ia.h_wq_b = h_iqb;
          ia.qr = qr_dim;
          ia.n_head = idx_head;
          ia.dim = idx_dim;
          ia.n_keys = n_keys;
          ia.n_mask = n_keys;
          ia.topk = topk;
          ia.pos0 = pos0;
          ia.n_rot = n_rot;
          ia.rope = rope;
          ia.n_comp = n_comp_v.data();
          ia.h_proj = h_ip;
          ia.n_embd = n_embd;
          ia.scale = 0.015625f;
          ia.hadamard = false;
          assert(bops.indexer(bops.ctx, ia));
          assert(bops.attend(bops.ctx, 0u, 0u, n_tok, pos0, nullptr, 0u, n_comp_v.data(),
                             1.0f / std::sqrt((float)width), 0u));
          assert(bops.attn_out(bops.ctx, h_oa, h_ob, n_head, width, n_rot, rope, n_head, rank_wo,
                               n_embd));
          assert(bops.block_reduce(bops.ctx, n_embd));
          assert(bops.hc_post(bops.ctx, true, n_embd, n_hc));
        }
      };

      run_chunk(seed_n, 0u, 0u, {});
      std::vector<uint32_t> n_comp(test_n);
      for (uint32_t t = 0; t < test_n; ++t) n_comp[t] = seed_n + t + 1u;
      run_chunk(test_n, seed_n, seed_n + test_n, n_comp);

      hc_out.resize((size_t)test_n * n_hc * n_embd);
      for (uint32_t t = 0; t < test_n; ++t) {
        assert(bops.hc_read(bops.ctx, t, hc_out.data() + (size_t)t * n_hc * n_embd, n_embd, n_hc));
      }
    };

    // cap=32 -> q_off + 32*256 > 32*512 -> quant_act_tail returns false (D.q8_tail_src == nullptr)
    // cap=128 -> quant_act_tail succeeds -> batch_attn_q_norm_proj sets D.q8_tail_src = D.b_qr
    //            and batch_indexer_q reuses it!
    std::vector<float> hc_no_tail, hc_tail_reuse;
    run_tail_pass(32u, hc_no_tail);
    run_tail_pass(128u, hc_tail_reuse);
    assert(hc_no_tail.size() == hc_tail_reuse.size() && !hc_no_tail.empty());
    assert(std::memcmp(hc_no_tail.data(), hc_tail_reuse.data(),
                       hc_no_tail.size() * sizeof(float)) == 0);
  }

  std::printf("PASS: check_vram_loan_partial_reclaim_and_tail_quant_reuse (partial reclaim + refill + q8_tail_src memcmp==0)\n");
  return 0;
}

}  // namespace

int main() {
  int n_dev = 0;
  if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev < 1) {
    std::fprintf(stderr, "No HIP devices available\n");
    return 1;
  }
  if (check_moe_plan_nres_slots_and_swiglu_split_parity() != 0) return 1;
  if (check_expert_nt8_khalf_tr_dedup_parity() != 0) return 1;
  if (check_sampler_gpu_logit_topk_bitonic_parity() != 0) return 1;
  if (check_tp_allreduce_narrow_mixed_grid_lockstep() != 0) return 1;
  if (check_vram_loan_partial_reclaim_and_tail_quant_reuse() != 0) return 1;
  std::printf("PASS: test_v640_kernels\n");
  return 0;
}
