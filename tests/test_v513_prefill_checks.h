#pragma once

#include "gpu/batch_kernels.h"
#include "gpu/dense_gpu.h"
#include "gpu/hip_common.h"
#include "gpu/moe_plan.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace aff_v513_prefill_checks_detail {

inline uint8_t make_e4m3(size_t i) {
  static constexpr uint8_t kTable[16] = {
      0x28u, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x42u, 0x44u,
      0xA8u, 0xB0u, 0xB4u, 0xB8u, 0xBCu, 0xC0u, 0xC2u, 0xC4u,
  };
  return kTable[(i * 7u + (i >> 5)) & 15u];
}

inline uint8_t make_ue8m0(size_t i) {
  static constexpr uint8_t kExp[4] = {126u, 127u, 128u, 129u};
  return kExp[(i * 3u + (i >> 3)) & 3u];
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline bool check_batch_gemm_fp8_multi_wide_parity(int dev) {
  if (hipSetDevice(dev) != hipSuccess) return false;

  struct CaseSpec {
    uint32_t r0, r1, cols, nb;
    bool ps;
  };
  const CaseSpec cases[] = {
      {256u, 256u, 256u, 128u, false},
      {256u, 256u, 256u, 128u, true},
      {192u, 320u, 256u, 256u, false},
      {192u, 320u, 256u, 256u, true},
  };

  for (const CaseSpec& cs : cases) {
    const uint32_t total_r = cs.r0 + cs.r1;
    const uint32_t sc_cols = cs.cols / 128u;
    const uint32_t sr0 = (cs.r0 + 127u) / 128u;
    const uint32_t sr1 = (cs.r1 + 127u) / 128u;

    std::vector<uint8_t> h_w0((size_t)cs.r0 * cs.cols), h_w1((size_t)cs.r1 * cs.cols);
    std::vector<uint8_t> h_sw0((size_t)sr0 * sc_cols), h_sw1((size_t)sr1 * sc_cols);
    std::vector<uint8_t> h_x((size_t)cs.nb * cs.cols);
    std::vector<float> h_sx((size_t)cs.nb * sc_cols);
    for (size_t i = 0; i < h_w0.size(); ++i) h_w0[i] = make_e4m3(i + 17u);
    for (size_t i = 0; i < h_w1.size(); ++i) h_w1[i] = make_e4m3(i + 9911u);
    for (size_t i = 0; i < h_sw0.size(); ++i) h_sw0[i] = make_ue8m0(i + 1u);
    for (size_t i = 0; i < h_sw1.size(); ++i) h_sw1[i] = make_ue8m0(i + 5u);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = make_e4m3(i + 40009u);
    for (uint32_t b = 0; b < cs.nb; ++b) {
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        h_sx[(size_t)b * sc_cols + kb] = 0.25f * (float)(1u + ((b + kb) % 5u));
      }
    }

    uint8_t *d_w0 = nullptr, *d_w1 = nullptr, *d_ps0 = nullptr, *d_ps1 = nullptr;
    uint8_t *d_sw0 = nullptr, *d_sw1 = nullptr, *d_x = nullptr;
    float *d_sx = nullptr, *d_y_multi = nullptr, *d_y_ref = nullptr;
    bool ok = hipMalloc(&d_w0, h_w0.size()) == hipSuccess &&
              hipMalloc(&d_w1, h_w1.size()) == hipSuccess &&
              hipMalloc(&d_sw0, h_sw0.size()) == hipSuccess &&
              hipMalloc(&d_sw1, h_sw1.size()) == hipSuccess &&
              hipMalloc(&d_x, h_x.size()) == hipSuccess &&
              hipMalloc(&d_sx, h_sx.size() * sizeof(float)) == hipSuccess &&
              hipMalloc(&d_y_multi, (size_t)total_r * cs.nb * sizeof(float)) == hipSuccess &&
              hipMalloc(&d_y_ref, (size_t)total_r * cs.nb * sizeof(float)) == hipSuccess;
    if (ok) {
      ok = hipMemcpy(d_w0, h_w0.data(), h_w0.size(), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(d_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(d_sw0, h_sw0.data(), h_sw0.size(), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(d_sw1, h_sw1.data(), h_sw1.size(), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(d_x, h_x.data(), h_x.size(), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(d_sx, h_sx.data(), h_sx.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess;
    }
    if (ok && cs.ps) {
      ok = hipMalloc(&d_ps0, h_w0.size()) == hipSuccess &&
           hipMalloc(&d_ps1, h_w1.size()) == hipSuccess;
      if (ok) {
        aff::preshuffle_fp8_hip(d_w0, d_ps0, cs.r0, cs.cols, nullptr);
        aff::preshuffle_fp8_hip(d_w1, d_ps1, cs.r1, cs.cols, nullptr);
      }
    }

    if (ok) {
      const uint8_t* w0 = cs.ps ? d_ps0 : d_w0;
      const uint8_t* w1 = cs.ps ? d_ps1 : d_w1;
      aff::BatchGemmJob jobs[2] = {
          {w0, d_sw0, d_y_multi, cs.r0, 0u, 0u},
          {w1, d_sw1, d_y_multi + (size_t)cs.r0 * cs.nb, cs.r1, 0u, 0u},
      };
      ok = aff::batch_gemm_fp8_multi_hip(jobs, 2u, d_x, d_sx, cs.cols, cs.nb, 0u, 0u, nullptr,
                                         cs.ps);
      if (ok) {
        aff::batch_gemm_fp8_hip(w0, d_sw0, d_x, d_sx, d_y_ref, cs.r0, cs.cols, cs.nb, 0u, 0u,
                                nullptr, cs.ps);
        aff::batch_gemm_fp8_hip(w1, d_sw1, d_x, d_sx, d_y_ref + (size_t)cs.r0 * cs.nb, cs.r1,
                                cs.cols, cs.nb, 0u, 0u, nullptr, cs.ps);
        ok = hipDeviceSynchronize() == hipSuccess;
      }
    }

    std::vector<float> h_multi((size_t)total_r * cs.nb), h_ref((size_t)total_r * cs.nb);
    if (ok) {
      ok = hipMemcpy(h_multi.data(), d_y_multi, h_multi.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess &&
           hipMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess;
    }

    for (void* p : {(void*)d_w0, (void*)d_w1, (void*)d_ps0, (void*)d_ps1, (void*)d_sw0,
                    (void*)d_sw1, (void*)d_x, (void*)d_sx, (void*)d_y_multi, (void*)d_y_ref}) {
      if (p) (void)hipFree(p);
    }
    if (!ok) {
      std::fprintf(stderr, "FAIL: wide fp8 multi case (%u+%u, %u, nb=%u, ps=%d) launch/copy\n",
                   cs.r0, cs.r1, cs.cols, cs.nb, (int)cs.ps);
      return false;
    }

    double max_diff = 0.0, max_mag = 0.0;
    for (size_t i = 0; i < h_multi.size(); ++i) {
      if (!std::isfinite(h_multi[i]) || !std::isfinite(h_ref[i])) {
        std::fprintf(stderr, "FAIL: non-finite output in wide fp8 multi parity\n");
        return false;
      }
      max_mag = std::max(max_mag, std::fabs((double)h_ref[i]));
      max_diff = std::max(max_diff, std::fabs((double)h_multi[i] - (double)h_ref[i]));
    }
    if (max_mag < 1e-2 || max_diff > 1e-4) {
      std::fprintf(stderr,
                   "FAIL: wide fp8 multi (%u+%u, %u, nb=%u, ps=%d) max_mag=%.3e max_diff=%.3e\n",
                   cs.r0, cs.r1, cs.cols, cs.nb, (int)cs.ps, max_mag, max_diff);
      return false;
    }
  }
  std::printf("PASS: wide batch_gemm_fp8_multi_hip vs single parity\n");
  return true;
}

inline bool check_moe_plan_overflow_ranking(int dev) {
  if (hipSetDevice(dev) != hipSuccess) return false;

  constexpr uint32_t n_expert = 16u, k = 1u, nb_tok = 256u, taken = nb_tok * k;
  const uint32_t cap = aff::moe_plan_tile_cap(nb_tok, k, n_expert);
  constexpr uint32_t max_pref_cap = 8u;
  constexpr uint64_t kSlabStride = 1024u;

  std::vector<uint32_t> h_sel(taken);
  std::vector<float> h_wt(taken, 1.0f);
  uint32_t idx = 0u;
  auto push_exp = [&](uint32_t e, uint32_t count) {
    for (uint32_t c = 0; c < count; ++c) h_sel[idx++] = e;
  };
  push_exp(0u, 16u);   // resident
  push_exp(1u, 4u);    // pooled count=4
  push_exp(2u, 132u);  // pooled count=132 (c > 128, multi-tile)
  push_exp(3u, 16u);   // pooled count=16
  push_exp(4u, 72u);   // pooled count=72
  push_exp(5u, 16u);   // pooled count=16 (tie with 3 -> e=3 wins)
  if (idx != nb_tok) return false;

  std::vector<uint64_t> h_plc(n_expert, 0ull);
  h_plc[0] = 0x10000000ull | 1ull;  // resident (bit 0 set)
  for (uint32_t e = 1u; e < n_expert; ++e) {
    h_plc[e] = 0x20000000ull + (uint64_t)e * 0x100000ull;  // pooled (bit 0 clear)
  }

  uint32_t *d_sel = nullptr, *d_tok = nullptr, *d_ord = nullptr, *d_run = nullptr;
  uint32_t *d_slot_col = nullptr, *d_counts = nullptr;
  float* d_wt = nullptr;
  float* d_wt_out = nullptr;
  uint64_t* d_plc = nullptr;
  aff::ExpertTile* d_tiles = nullptr;
  aff::MoePlanStatus* d_status = nullptr;
  uint16_t *d_bg = nullptr, *d_bu = nullptr, *d_bydn = nullptr;
  uint8_t* d_pref_slab = nullptr;
  const uint8_t** d_pref_src = nullptr;

  bool ok = hipMalloc(&d_sel, h_sel.size() * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_wt, h_wt.size() * sizeof(float)) == hipSuccess &&
            hipMalloc(&d_plc, h_plc.size() * sizeof(uint64_t)) == hipSuccess &&
            hipMalloc(&d_tok, 2u * taken * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_wt_out, taken * sizeof(float)) == hipSuccess &&
            hipMalloc(&d_ord, taken * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_run, (nb_tok + 1u) * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_slot_col, taken * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_tiles, 3u * 8u * cap * sizeof(aff::ExpertTile)) == hipSuccess &&
            hipMalloc(&d_counts, 8u * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_status, sizeof(aff::MoePlanStatus)) == hipSuccess &&
            hipMalloc(&d_bg, 64u) == hipSuccess &&
            hipMalloc(&d_bu, 64u) == hipSuccess &&
            hipMalloc(&d_bydn, 64u) == hipSuccess &&
            hipMalloc(&d_pref_slab, max_pref_cap * kSlabStride) == hipSuccess &&
            hipMalloc(&d_pref_src, max_pref_cap * sizeof(uint8_t*)) == hipSuccess;
  if (ok) {
    ok = hipMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
             hipSuccess &&
         hipMemcpy(d_wt, h_wt.data(), h_wt.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess &&
         hipMemcpy(d_plc, h_plc.data(), h_plc.size() * sizeof(uint64_t), hipMemcpyHostToDevice) ==
             hipSuccess;
  }

  auto cleanup = [&]() {
    for (void* p : {(void*)d_sel, (void*)d_wt, (void*)d_plc, (void*)d_tok, (void*)d_wt_out,
                    (void*)d_ord, (void*)d_run, (void*)d_slot_col, (void*)d_tiles,
                    (void*)d_counts, (void*)d_status, (void*)d_bg, (void*)d_bu, (void*)d_bydn,
                    (void*)d_pref_slab, (void*)d_pref_src}) {
      if (p) (void)hipFree(p);
    }
  };
  if (!ok) { cleanup(); return false; }

  aff::MoePlanArgs A{};
  A.sel = d_sel;
  A.wt = d_wt;
  A.plc = d_plc;
  A.layer = 0u;
  A.nb_tok = nb_tok;
  A.k = k;
  A.n_expert = n_expert;
  A.tok = d_tok;
  A.wt_out = d_wt_out;
  A.ord = d_ord;
  A.run = d_run;
  A.slot_col = d_slot_col;
  A.tiles = d_tiles;
  A.counts = d_counts;
  A.status = d_status;
  A.shard.stride = kSlabStride;
  A.shard.data_off[0] = 64u;
  A.bg = d_bg;
  A.bu = d_bu;
  A.bydn = d_bydn;
  A.tile_cap = cap;
  A.pref_slab = d_pref_slab;
  A.pref_src = d_pref_src;
  A.hybrid_tile128 = true;

  // Case A: overflow (5 pooled misses > pref_cap=3) -> must rank descending by counts[e].
  A.pref_cap = 3u;
  if (hipMemset(d_status, 0, sizeof(aff::MoePlanStatus)) != hipSuccess ||
      hipMemset(d_counts, 0, 8u * sizeof(uint32_t)) != hipSuccess ||
      hipMemset(d_pref_src, 0, max_pref_cap * sizeof(uint8_t*)) != hipSuccess ||
      !aff::moe_plan_hip(A, nullptr) || hipDeviceSynchronize() != hipSuccess) {
    cleanup();
    return false;
  }
  aff::MoePlanStatus st{};
  uint32_t counts[8] = {};
  std::vector<const uint8_t*> h_pref(max_pref_cap, nullptr);
  std::vector<aff::ExpertTile> h_tiles(3u * 8u * cap);
  if (hipMemcpy(&st, d_status, sizeof(st), hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(counts, d_counts, sizeof(counts), hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(h_pref.data(), d_pref_src, max_pref_cap * sizeof(uint8_t*),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(h_tiles.data(), d_tiles, h_tiles.size() * sizeof(aff::ExpertTile),
                hipMemcpyDeviceToHost) != hipSuccess) {
    cleanup();
    return false;
  }
  if (st.bad != 0u || st.over != 0u || st.n_res != 1u || st.n_uniq != 6u) {
    std::fprintf(stderr, "FAIL: moe_plan overflow status bad=%u over=%u n_res=%u n_uniq=%u\n",
                 st.bad, st.over, st.n_res, st.n_uniq);
    cleanup();
    return false;
  }
  const uint64_t expect_over[3] = {
      0x20000000ull + 2ull * 0x100000ull,  // e=2 (132)
      0x20000000ull + 4ull * 0x100000ull,  // e=4 (72)
      0x20000000ull + 3ull * 0x100000ull,  // e=3 (16, smallest tie index)
  };
  for (uint32_t i = 0u; i < 3u; ++i) {
    if ((uint64_t)(uintptr_t)h_pref[i] != expect_over[i]) {
      std::fprintf(stderr, "FAIL: moe_plan overflow rank[%u]=0x%llx expected 0x%llx\n", i,
                   (unsigned long long)(uintptr_t)h_pref[i], (unsigned long long)expect_over[i]);
      cleanup();
      return false;
    }
  }
  if (h_pref[3] != nullptr) { cleanup(); return false; }
  // Pooled bucket 3 (grp=7) holds e=2 (nt=128 -> pref_slab[0]) and e=4 (nt=72 -> pref_slab[1]).
  if (counts[7] != 2u ||
      h_tiles[7u * cap].data != d_pref_slab + A.shard.data_off[0] ||
      h_tiles[7u * cap + 1u].data != d_pref_slab + kSlabStride + A.shard.data_off[0]) {
    std::fprintf(stderr,
                 "FAIL: moe_plan multi-tile counts[7]=%u slot0=%p slot1=%p (slab=%p)\n",
                 counts[7], (const void*)h_tiles[7u * cap].data,
                 (const void*)h_tiles[7u * cap + 1u].data, (const void*)d_pref_slab);
    cleanup();
    return false;
  }

  // Case B: within capacity (5 pooled misses <= pref_cap=8) -> preserve ascending expert order.
  A.pref_cap = 8u;
  if (hipMemset(d_status, 0, sizeof(aff::MoePlanStatus)) != hipSuccess ||
      hipMemset(d_counts, 0, 8u * sizeof(uint32_t)) != hipSuccess ||
      hipMemset(d_pref_src, 0, max_pref_cap * sizeof(uint8_t*)) != hipSuccess ||
      !aff::moe_plan_hip(A, nullptr) || hipDeviceSynchronize() != hipSuccess ||
      hipMemcpy(&st, d_status, sizeof(st), hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(h_pref.data(), d_pref_src, max_pref_cap * sizeof(uint8_t*),
                hipMemcpyDeviceToHost) != hipSuccess) {
    cleanup();
    return false;
  }
  if (st.bad != 0u || st.over != 0u || st.n_res != 1u || st.n_uniq != 6u) {
    std::fprintf(stderr, "FAIL: moe_plan within-cap status bad=%u over=%u n_res=%u n_uniq=%u\n",
                 st.bad, st.over, st.n_res, st.n_uniq);
    cleanup();
    return false;
  }
  for (uint32_t i = 0u; i < 5u; ++i) {
    const uint64_t exp_addr = 0x20000000ull + (uint64_t)(i + 1u) * 0x100000ull;
    if ((uint64_t)(uintptr_t)h_pref[i] != exp_addr) {
      std::fprintf(stderr, "FAIL: moe_plan within-cap order[%u]=0x%llx expected 0x%llx\n", i,
                   (unsigned long long)(uintptr_t)h_pref[i], (unsigned long long)exp_addr);
      cleanup();
      return false;
    }
  }
  for (uint32_t i = 5u; i < max_pref_cap; ++i) {
    if (h_pref[i] != nullptr) { cleanup(); return false; }
  }

  cleanup();
  std::printf("PASS: moe_plan_kernel overflow L.counts ranking + within-cap order\n");
  return true;
}

inline bool check_batch_hc_post_tap_fp8_ar(const std::vector<int>& devs) {
  if (devs.size() < 2u) {
    std::printf("SKIP: batch_hc_post_tap FP8 AR expand check requires 2 GPUs\n");
    return true;
  }
  const uint32_t tp = 2u;
  const uint32_t n_embd = 512u, n_hc = 4u, n_head = 16u, width = 128u;
  const uint32_t max_mid = 2048u, vocab = 256u, idx_topk = 16u, shexp_inter = 512u;
  const uint32_t nb = 128u;  // 512 * 128 * 4 = 262144 >= kTpFp8MinBytes
  const size_t hc_len = (size_t)n_embd * n_hc;

  aff::DenseGpu dg;
  std::string err;
  if (!dg.init(max_mid, n_embd, &err, tp) ||
      !dg.hc_init(n_embd, n_hc, &err) ||
      !dg.batch_init(nb, n_embd, n_hc, n_head, width, max_mid, vocab, idx_topk, &err)) {
    std::fprintf(stderr, "FAIL: batch_hc_post_tap init error: %s\n", err.c_str());
    return false;
  }

  std::vector<uint16_t> w_fn((n_hc * 2u + n_hc * n_hc) * (n_embd * n_hc));
  std::vector<uint16_t> w_sg((size_t)shexp_inter * n_embd);
  std::vector<uint16_t> w_su((size_t)shexp_inter * n_embd);
  std::vector<uint16_t> w_sd((size_t)n_embd * shexp_inter);
  for (size_t i = 0; i < w_fn.size(); ++i) w_fn[i] = f32_to_bf16(0.01f * std::sin((float)((i % 199u) + 1u) * 0.19f));
  for (size_t i = 0; i < w_sg.size(); ++i) w_sg[i] = f32_to_bf16(0.03f * std::sin((float)((i % 251u) + 1u) * 0.13f));
  for (size_t i = 0; i < w_su.size(); ++i) w_su[i] = f32_to_bf16(0.03f * std::cos((float)((i % 257u) + 1u) * 0.17f));
  for (size_t i = 0; i < w_sd.size(); ++i) w_sd[i] = f32_to_bf16(0.03f * std::sin((float)((i % 263u) + 1u) * 0.11f));
  std::vector<float> v_sv(n_hc * 2u + n_hc * n_hc, 0.0f);
  std::vector<float> v_bv(n_hc * 2u + n_hc * n_hc, 0.0f);
  for (uint32_t i = 0; i < n_hc; ++i) {
    v_bv[i] = 1.0f;
    v_bv[n_hc + i] = 0.25f;
    v_bv[2u * n_hc + i * n_hc + i] = 1.0f;
  }
  std::vector<float> v_nw(n_embd, 1.0f);

  const auto dops = dg.ops();
  const auto bops = dg.batch_ops();
  const int32_t h_fn = dops.reg(dops.ctx, "blk.0.hc_fn", w_fn.data(), nullptr, aff::AFF_BF16,
                                n_hc * 2u + n_hc * n_hc, n_embd * n_hc);
  const int32_t h_sv = dops.reg_vec(dops.ctx, v_sv.data(), v_sv.size());
  const int32_t h_bv = dops.reg_vec(dops.ctx, v_bv.data(), v_bv.size());
  const int32_t h_nw = dops.reg_vec(dops.ctx, v_nw.data(), v_nw.size());
  const int32_t h_sg = dops.reg(dops.ctx, "blk.0.shexp_gate", w_sg.data(), nullptr, aff::AFF_BF16,
                                shexp_inter, n_embd);
  const int32_t h_su = dops.reg(dops.ctx, "blk.0.shexp_up", w_su.data(), nullptr, aff::AFF_BF16,
                                shexp_inter, n_embd);
  const int32_t h_sd = dops.reg(dops.ctx, "blk.0.shexp_down", w_sd.data(), nullptr, aff::AFF_BF16,
                                n_embd, shexp_inter);
  if (h_fn < 0 || h_sv < 0 || h_bv < 0 || h_nw < 0 || h_sg < 0 || h_su < 0 || h_sd < 0) {
    return false;
  }

  std::vector<float> emb((size_t)nb * n_embd);
  for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.1f + 0.05f * std::sin((float)(i % 97u));

  const char* prev_fuse = std::getenv("AFF_PREFILL_FUSE_AR_HC");
  const std::string saved_fuse = prev_fuse ? prev_fuse : "";
  const char* prev_mode = std::getenv("AFF_TP_AR_MODE");
  const std::string saved_mode = prev_mode ? prev_mode : "";
  auto restore_env = [&]() {
    if (prev_fuse) ::setenv("AFF_PREFILL_FUSE_AR_HC", saved_fuse.c_str(), 1);
    else           ::unsetenv("AFF_PREFILL_FUSE_AR_HC");
    if (prev_mode) ::setenv("AFF_TP_AR_MODE", saved_mode.c_str(), 1);
    else           ::unsetenv("AFF_TP_AR_MODE");
  };

  ::setenv("AFF_PREFILL_FUSE_AR_HC", "1", 1);
  ::setenv("AFF_TP_AR_MODE", "fp8", 1);

  auto run_pre_shexp = [&]() -> bool {
    return bops.begin(bops.ctx, nb, 0u, emb.data(), n_embd, n_hc) &&
           bops.hc_pre(bops.ctx, h_fn, h_sv, h_bv, h_nw, n_embd, n_hc, 1u, 1e-6f, 1e-6f, nullptr) &&
           bops.shexp(bops.ctx, h_sg, h_su, h_sd, n_embd, shexp_inter, 0.0f);
  };

  // Ensure D.b_block starts zeroed via zb=1 before the first shexp(accum=true) pass.
  if (!bops.begin(bops.ctx, nb, 0u, emb.data(), n_embd, n_hc) ||
      !bops.hc_post(bops.ctx, false, n_embd, n_hc)) {
    restore_env();
    return false;
  }

  // Pass 1: fused batch_hc_post_tap (uses try_tp_ar_fp8_hc_expand + post-swap batch_hc_tap_hip).
  std::vector<float> hc_fused0(hc_len), hc_fused_last(hc_len);
  if (!run_pre_shexp() ||
      !bops.hc_post_tap(bops.ctx, true, 0u, 2u, 0u, nb, 0u, nb, n_embd, n_hc)) {
    restore_env();
    return false;
  }
  dg.sync_devices();
  const uint64_t tap_h_fused = dg.tap_hash_debug();
  if (!bops.hc_read(bops.ctx, 0u, hc_fused0.data(), n_embd, n_hc) ||
      !bops.hc_read(bops.ctx, nb - 1u, hc_fused_last.data(), n_embd, n_hc)) {
    restore_env();
    return false;
  }

  // Pass 2: separate hc_post + hc_tap under identical FP8 AR path -> bit-identical tap + hc_read.
  std::vector<float> hc_split0(hc_len), hc_split_last(hc_len);
  if (!run_pre_shexp() ||
      !bops.hc_post(bops.ctx, true, n_embd, n_hc) ||
      !bops.hc_tap(bops.ctx, 0u, 2u, 0u, nb, 0u, nb, n_embd, n_hc)) {
    restore_env();
    return false;
  }
  dg.sync_devices();
  const uint64_t tap_h_split = dg.tap_hash_debug();
  if (!bops.hc_read(bops.ctx, 0u, hc_split0.data(), n_embd, n_hc) ||
      !bops.hc_read(bops.ctx, nb - 1u, hc_split_last.data(), n_embd, n_hc)) {
    restore_env();
    return false;
  }

  // Pass 3: exact FP32 all-reduce baseline (AFF_PREFILL_FUSE_AR_HC=0) -> close agreement.
  ::setenv("AFF_PREFILL_FUSE_AR_HC", "0", 1);
  std::vector<float> hc_exact0(hc_len), hc_exact_last(hc_len);
  if (!run_pre_shexp() ||
      !bops.hc_post_tap(bops.ctx, true, 0u, 2u, 0u, nb, 0u, nb, n_embd, n_hc)) {
    restore_env();
    return false;
  }
  dg.sync_devices();
  if (!bops.hc_read(bops.ctx, 0u, hc_exact0.data(), n_embd, n_hc) ||
      !bops.hc_read(bops.ctx, nb - 1u, hc_exact_last.data(), n_embd, n_hc)) {
    restore_env();
    return false;
  }
  restore_env();

  if (tap_h_fused == 0u || tap_h_fused != tap_h_split) {
    std::fprintf(stderr, "FAIL: batch_hc_post_tap tap hash mismatch fused=0x%llx split=0x%llx\n",
                 (unsigned long long)tap_h_fused, (unsigned long long)tap_h_split);
    return false;
  }
  for (size_t i = 0; i < hc_len; ++i) {
    if (hc_fused0[i] != hc_split0[i] || hc_fused_last[i] != hc_split_last[i]) {
      std::fprintf(stderr, "FAIL: batch_hc_post_tap hc_read mismatch at i=%zu\n", i);
      return false;
    }
    if (!std::isfinite(hc_fused0[i]) || !std::isfinite(hc_fused_last[i])) return false;
  }
  double max_fp8_err = 0.0, max_mag = 0.0, max_tok_diff = 0.0;
  for (size_t i = 0; i < hc_len; ++i) {
    max_fp8_err = std::max(max_fp8_err, std::fabs((double)hc_fused0[i] - (double)hc_exact0[i]));
    max_fp8_err =
        std::max(max_fp8_err, std::fabs((double)hc_fused_last[i] - (double)hc_exact_last[i]));
    max_mag = std::max(max_mag, std::fabs((double)hc_fused0[i]));
    max_tok_diff = std::max(max_tok_diff, std::fabs((double)hc_fused0[i] - (double)hc_fused_last[i]));
  }
  if (max_mag < 5e-2 || max_tok_diff < 1e-4 || max_fp8_err > 0.05) {
    std::fprintf(stderr, "FAIL: batch_hc_post_tap FP8 AR error=%.4f mag=%.4f tok_diff=%.4f\n",
                 max_fp8_err, max_mag, max_tok_diff);
    return false;
  }
  std::printf("PASS: batch_hc_post_tap try_tp_ar_fp8_hc_expand (tap=0x%llx err=%.4e)\n",
              (unsigned long long)tap_h_fused, max_fp8_err);
  return true;
}

}  // namespace aff_v513_prefill_checks_detail

static bool run_v513_prefill_checks() {
  const auto devs = aff::gfx12_devices();
  if (devs.empty()) return false;
  return aff_v513_prefill_checks_detail::check_batch_gemm_fp8_multi_wide_parity(devs[0]) &&
         aff_v513_prefill_checks_detail::check_moe_plan_overflow_ranking(devs[0]) &&
         aff_v513_prefill_checks_detail::check_batch_hc_post_tap_fp8_ar(devs);
}
