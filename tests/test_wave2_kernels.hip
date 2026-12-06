#include "gpu/attn_flash.h"
#include "gpu/batch_kernels.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/moe_plan.h"
#include "gpu/tp_allreduce.h"
#include <hip/hip_runtime.h>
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
#include <vector>

static uint16_t f32_to_bf16_cpu(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static void check_moe_wide_slot_major_parity() {
  using namespace aff;
  assert(hipSetDevice(0) == hipSuccess);

  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
  };
  struct SlotMajorEnvGuard {
    bool prev_cg;
    uint32_t prev_fmt, prev_rc;
    std::pair<bool, std::string> q2ps, q2db, mxps, mxdb, wsm, pn, pf, v2, bv2, ch, pm;
    ~SlotMajorEnvGuard() {
      expert_set_plane_layout_colgroup(prev_cg);
      expert_set_wire_format(prev_fmt);
      expert_set_recon_tiles(prev_rc);
      expert_set_q2_preshuffle(-1);
      expert_set_mxfp4_preshuffle(-1);
      auto put = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) ::setenv(k, s.second.c_str(), 1);
        else ::unsetenv(k);
      };
      put("AFF_Q2_PRESHUFFLE", q2ps);
      put("AFF_Q2_DIRECT_B", q2db);
      put("AFF_MXFP4_PRESHUFFLE", mxps);
      put("AFF_MXFP4_PS_DIRECT_B", mxdb);
      put("AFF_MOE_WIDE_SLOT_MAJOR", wsm);
      put("AFF_MOE_PLAN_NARROW", pn);
      put("AFF_MOE_PLAN_FAST", pf);
      put("AFF_EXPERT_DECODE_V2", v2);
      put("AFF_EXPERT_BUF_V2", bv2);
      put("AFF_GFX12_CACHE_HINTS", ch);
      put("AFF_POOLED_MALL_MULTI", pm);
    }
  } guard{
      expert_planes_are_colgroup_major(),
      expert_wire_format(),
      expert_recon_tiles(),
      save_env("AFF_Q2_PRESHUFFLE"),
      save_env("AFF_Q2_DIRECT_B"),
      save_env("AFF_MXFP4_PRESHUFFLE"),
      save_env("AFF_MXFP4_PS_DIRECT_B"),
      save_env("AFF_MOE_WIDE_SLOT_MAJOR"),
      save_env("AFF_MOE_PLAN_NARROW"),
      save_env("AFF_MOE_PLAN_FAST"),
      save_env("AFF_EXPERT_DECODE_V2"),
      save_env("AFF_EXPERT_BUF_V2"),
      save_env("AFF_GFX12_CACHE_HINTS"),
      save_env("AFF_POOLED_MALL_MULTI"),
  };

  expert_set_plane_layout_colgroup(true);
  ::setenv("AFF_EXPERT_DECODE_V2", "1", 1);
  ::setenv("AFF_EXPERT_BUF_V2", "1", 1);
  ::setenv("AFF_GFX12_CACHE_HINTS", "1", 1);
  ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);
  ::setenv("AFF_MOE_PLAN_NARROW", "1", 1);
  ::setenv("AFF_MOE_PLAN_FAST", "1", 1);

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
  float* d_cb = nullptr;
  assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
  assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
         hipSuccess);

  constexpr uint32_t kNE = 64u;
  constexpr uint32_t kK = 6u;
  constexpr uint32_t kCols = 256u;
  constexpr uint32_t kScCols = kCols >> 7;
  constexpr uint32_t kNumWeights = 4u;
  const float wscale = 0.75f;

  struct ModeCfg {
    uint32_t quant;
    int ps_mode;
    int direct_b;
    bool allow_recon;
  };
  const ModeCfg modes[] = {
      {AFF_Q2P875_Q4, 0, 0, false},
      {AFF_Q2P875_Q4, 1, 1, true},
      {AFF_MXFP4, 0, 0, false},
      {AFF_MXFP4, 1, 1, true},
  };

  for (uint32_t dim : {256u, 320u}) {
    for (uint32_t nb_tok : {33u, 64u, 257u}) {
      const uint32_t nb_stride = nb_tok + 7u;
      const uint32_t total = nb_tok * kK;
      const uint32_t cap = moe_plan_tile_cap(nb_tok, kK, kNE);

      std::vector<uint32_t> h_sel(total);
      std::vector<float> h_wt(total);
      for (uint32_t t = 0u; t < nb_tok; ++t) {
        if (t + 2u == nb_tok) {
          // Exercise empty-slot token path (`a == b` in run) inside slot-major scatter.
          for (uint32_t s = 0u; s < kK; ++s) {
            h_sel[t * kK + s] = kNE;
            h_wt[t * kK + s] = 0.0f;
          }
          continue;
        }
        // Disjoint expert pools across k=0..5 ensure distinct experts per token and populate
        // NT=1 (direct_b), NT=2, NT=4, NT=8 buckets across both resident (<31) and pooled (>=31).
        h_sel[t * kK + 0u] = 0u;
        h_sel[t * kK + 1u] = (t < 20u) ? 1u : (2u + (t % 4u));
        h_sel[t * kK + 2u] = ((t % 3u) == 0u) ? 6u : (7u + (t % 4u));
        h_sel[t * kK + 3u] = 11u + (t % 20u);
        h_sel[t * kK + 4u] = 31u + (t % 5u);
        h_sel[t * kK + 5u] = 36u + (t < 150u ? (t % 8u) : (8u + (t % 12u)));
        for (uint32_t s = 0u; s < kK; ++s) {
          h_wt[t * kK + s] = 0.25f + 0.125f * (float)s;
        }
      }

      std::vector<uint8_t> h_x8((size_t)total * kCols);
      std::vector<float> h_xs((size_t)total * kScCols);
      for (uint32_t sl = 0u; sl < total; ++sl) {
        for (uint32_t c = 0u; c < kCols; ++c) {
          const uint32_t sign = ((sl + c * 3u) & 1u) << 7;
          const uint32_t ex = 4u + ((sl * 3u + c) % 4u);
          const uint32_t mn = (sl * 7u + c * 5u) & 7u;
          h_x8[(size_t)sl * kCols + c] = (uint8_t)(sign | (ex << 3) | mn);
        }
        for (uint32_t kb = 0u; kb < kScCols; ++kb) {
          h_xs[(size_t)sl * kScCols + kb] = 0.25f + 0.125f * (float)((sl + kb) % 5u);
        }
      }

      std::vector<float> h_block_init((size_t)dim * nb_stride);
      for (size_t i = 0u; i < h_block_init.size(); ++i) {
        h_block_init[i] = ((float)((int)(i % 37u) - 18)) * 0.25f;
      }

      uint32_t *d_sel = nullptr, *d_tok = nullptr, *d_ord = nullptr, *d_run = nullptr,
               *d_col = nullptr, *d_cnt = nullptr;
      uint64_t* d_plc = nullptr;
      float *d_wt = nullptr, *d_wto = nullptr, *d_xs = nullptr;
      float *d_block_ref = nullptr, *d_block_slot = nullptr;
      uint8_t* d_x8 = nullptr;
      uint16_t *d_bg = nullptr, *d_bu = nullptr, *d_bydn_ref = nullptr, *d_bydn_slot = nullptr;
      ExpertTile* d_tiles = nullptr;
      MoePlanStatus* d_st = nullptr;

      assert(hipMalloc(&d_sel, total * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_wt, total * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_plc, kNE * sizeof(uint64_t)) == hipSuccess);
      assert(hipMalloc(&d_tok, 2u * total * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_wto, total * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_ord, total * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_run, (nb_tok + 1u) * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_col, total * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_tiles, (size_t)3u * 8u * cap * sizeof(ExpertTile)) == hipSuccess);
      assert(hipMalloc(&d_cnt, 8u * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_st, sizeof(MoePlanStatus)) == hipSuccess);
      assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
      assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_bg, 64u) == hipSuccess);
      assert(hipMalloc(&d_bu, 64u) == hipSuccess);
      assert(hipMalloc(&d_bydn_ref, (size_t)dim * total * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_bydn_slot, (size_t)dim * total * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_block_ref, h_block_init.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_block_slot, h_block_init.size() * sizeof(float)) == hipSuccess);

      assert(hipMemcpy(d_sel, h_sel.data(), total * sizeof(uint32_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_wt, h_wt.data(), total * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);

      for (const ModeCfg& m : modes) {
        const ExpertGeometry geom{dim, kCols, static_cast<AffQuant>(m.quant),
                                  static_cast<AffQuant>(m.quant),
                                  static_cast<AffQuant>(m.quant)};
        AffLayerDesc L{};
        L.stride = compute_expert_layout(geom, L.gate, L.up, L.down);
        assert(L.stride > 0u);
        ExpertShardLayout S{};
        assert(expert_shard_layout(L, 1u, &S));
        assert(S.rows[2] == dim && S.cols[2] == kCols);

        expert_set_wire_format(expert_wire_format_for_quant(m.quant));
        if (m.quant == AFF_Q2P875_Q4) {
          expert_set_q2_preshuffle(m.ps_mode);
          ::setenv("AFF_Q2_PRESHUFFLE", m.ps_mode ? "1" : "0", 1);
          ::setenv("AFF_Q2_DIRECT_B", m.direct_b ? "1" : "0", 1);
        } else {
          expert_set_mxfp4_preshuffle(m.ps_mode);
          ::setenv("AFF_MXFP4_PRESHUFFLE", m.ps_mode ? "1" : "0", 1);
          ::setenv("AFF_MXFP4_PS_DIRECT_B", m.direct_b ? "1" : "0", 1);
        }
        expert_set_recon_tiles(m.allow_recon ? 2u : 0u);

        const size_t code_bytes = (m.quant == AFF_MXFP4)
            ? (size_t)dim * (kCols / 2u)
            : (size_t)dim * (kCols / 2u * 5u / 8u);
        const size_t field_bytes = (m.quant == AFF_MXFP4)
            ? (size_t)dim * (kCols / 32u)
            : (size_t)dim * (kCols / 16u * 6u / 8u);

        uint8_t* d_slabs[kNumWeights] = {};
        std::vector<uint64_t> h_plc(kNE);
        for (uint32_t w = 0u; w < kNumWeights; ++w) {
          std::vector<uint8_t> h_slab(S.stride, 0u);
          std::vector<uint8_t> c_rm(code_bytes), f_rm(field_bytes);
          if (m.quant == AFF_MXFP4) {
            const uint32_t nblk = kCols / 32u;
            for (uint32_t r = 0u; r < dim; ++r) {
              for (uint32_t b = 0u; b < nblk; ++b) {
                f_rm[(size_t)r * nblk + b] =
                    (uint8_t)(121u + ((r * 5u + b * 7u + w * 3u) % 11u));
                for (uint32_t i = 0u; i < 16u; ++i) {
                  const uint8_t lo = (uint8_t)((r * 13u + b * 17u + i * 3u + w) & 0x0Fu);
                  const uint8_t hi = (uint8_t)((r * 11u + b * 23u + i * 7u + w + 3u) & 0x0Fu);
                  c_rm[((size_t)r * (kCols / 2u)) + (size_t)b * 16u + i] =
                      (uint8_t)(lo | (hi << 4));
                }
              }
            }
          } else {
            for (size_t i = 0u; i < code_bytes; ++i)
              c_rm[i] = (uint8_t)((i * 73u + w * 29u + dim + 19u) & 0xFFu);
            for (size_t i = 0u; i < field_bytes; ++i)
              f_rm[i] = (uint8_t)((i * 41u + w * 17u + dim + 7u) & 0xFFu);
            uint16_t* rs = reinterpret_cast<uint16_t*>(h_slab.data() + S.rscale_off[2]);
            for (uint32_t r = 0u; r < dim; ++r) {
              const float rv = 0.4f + 0.01f * (float)((r + w * 7u) % 29u);
              rs[r] = f32_to_bf16_cpu(((r + w) & 1u) ? -rv : rv);
            }
          }
          expert_transpose_plane_host(c_rm.data(), f_rm.data(),
                                      h_slab.data() + S.data_off[2],
                                      h_slab.data() + S.scale_off[2], dim, kCols, m.quant);
          assert(hipMalloc(&d_slabs[w], S.stride) == hipSuccess);
          assert(hipMemcpy(d_slabs[w], h_slab.data(), S.stride, hipMemcpyHostToDevice) ==
                 hipSuccess);
        }
        for (uint32_t e = 0u; e < kNE; ++e) {
          const uint64_t addr = (uint64_t)(uintptr_t)d_slabs[e % kNumWeights];
          h_plc[e] = (e < 31u) ? (addr | 1ull) : addr;
        }
        assert(hipMemcpy(d_plc, h_plc.data(), kNE * sizeof(uint64_t), hipMemcpyHostToDevice) ==
               hipSuccess);

        const size_t bydn_bytes = (size_t)dim * total * sizeof(uint16_t);
        const size_t block_bytes = h_block_init.size() * sizeof(float);

        auto run_arm = [&](bool slot_major, uint16_t* d_bydn, float* d_block, uint32_t& out_taken,
                           std::vector<uint16_t>& out_bydn, std::vector<float>& out_block) {
          assert(hipMemset(d_st, 0, sizeof(MoePlanStatus)) == hipSuccess);
          assert(hipMemset(d_cnt, 0, 8u * sizeof(uint32_t)) == hipSuccess);
          assert(hipMemset(d_bydn, 0x3C, bydn_bytes) == hipSuccess);
          assert(hipMemcpy(d_block, h_block_init.data(), block_bytes, hipMemcpyHostToDevice) ==
                 hipSuccess);

          MoePlanArgs A{};
          A.sel = d_sel;
          A.wt = d_wt;
          A.plc = d_plc;
          A.layer = 0u;
          A.nb_tok = nb_tok;
          A.k = kK;
          A.n_expert = kNE;
          A.tok = d_tok;
          A.wt_out = d_wto;
          A.ord = d_ord;
          A.run = d_run;
          A.slot_col = d_col;
          A.tiles = d_tiles;
          A.counts = d_cnt;
          A.status = d_st;
          A.shard = S;
          A.bg = d_bg;
          A.bu = d_bu;
          A.bydn = d_bydn;
          A.tile_cap = cap;
          A.hybrid_tile128 = (nb_tok > 64u);
          A.res_tile128 = (nb_tok > 64u);
          A.dn_slot_major_dim = slot_major ? dim : 0u;
          assert(moe_plan_hip(A, nullptr));

          MoePlanStatus st{};
          uint32_t cnt[8] = {};
          assert(hipDeviceSynchronize() == hipSuccess);
          assert(hipMemcpy(&st, d_st, sizeof(st), hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(cnt, d_cnt, sizeof(cnt), hipMemcpyDeviceToHost) == hipSuccess);
          assert(st.bad == 0u && st.over == 0u && st.taken == (nb_tok - 1u) * kK);
          assert(cnt[0] + cnt[4] > 0u);  // Must exercise NT=1 direct_b bucket.
          out_taken = st.taken;

          const uint32_t last_b = (nb_tok > 64u) ? 3u : moe_plan_last_group(nb_tok);
          for (uint32_t cls = 0u; cls < 2u; ++cls) {
            for (uint32_t b = 0u; b <= last_b; ++b) {
              const uint32_t g = cls * 4u + b;
              if (!cnt[g]) continue;
              const uint32_t n_launch = std::min(cap, cnt[g] + 1u);
              const ExpertTile* base = d_tiles + (size_t)2u * 8u * cap + (size_t)g * cap;
              expert_gemm_wmma_hip(base, n_launch, moe_plan_group_max_nt(g), d_x8, d_xs, d_cb,
                                   dim, kCols, wscale, nullptr, /*y_bf16=*/true,
                                   /*allow_recon=*/m.allow_recon, nullptr, m.quant, slot_major);
            }
          }

          expert_scatter_slots_hip(d_bydn, d_block, d_ord, d_run, dim, nb_tok, nb_stride,
                                   st.taken, nullptr, slot_major);
          assert(hipDeviceSynchronize() == hipSuccess);
          assert(hipGetLastError() == hipSuccess);

          out_bydn.resize((size_t)dim * st.taken);
          out_block.resize(h_block_init.size());
          assert(hipMemcpy(out_bydn.data(), d_bydn, (size_t)dim * st.taken * sizeof(uint16_t),
                           hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(out_block.data(), d_block, block_bytes, hipMemcpyDeviceToHost) ==
                 hipSuccess);
        };

        uint32_t taken_ref = 0u, taken_slot = 0u;
        std::vector<uint16_t> bydn_ref, bydn_slot;
        std::vector<float> block_ref, block_slot;
        run_arm(false, d_bydn_ref, d_block_ref, taken_ref, bydn_ref, block_ref);
        run_arm(true, d_bydn_slot, d_block_slot, taken_slot, bydn_slot, block_slot);
        assert(taken_ref == taken_slot);

        // 1. Exact bit-identical FP32 output in d_block.
        assert(std::memcmp(block_ref.data(), block_slot.data(), block_bytes) == 0);

        // 2. Exact [taken][dim] layout and bit-identical BF16 values in bydn.
        for (uint32_t sl = 0u; sl < taken_slot; ++sl) {
          for (uint32_t d = 0u; d < dim; ++d) {
            assert(bydn_slot[(size_t)sl * dim + d] == bydn_ref[(size_t)d * taken_ref + sl]);
          }
        }

        for (uint32_t w = 0u; w < kNumWeights; ++w) (void)hipFree(d_slabs[w]);
      }

      for (void* p : {(void*)d_sel, (void*)d_wt, (void*)d_plc, (void*)d_tok, (void*)d_wto,
                      (void*)d_ord, (void*)d_run, (void*)d_col, (void*)d_tiles, (void*)d_cnt,
                      (void*)d_st, (void*)d_x8, (void*)d_xs, (void*)d_bg, (void*)d_bu,
                      (void*)d_bydn_ref, (void*)d_bydn_slot, (void*)d_block_ref,
                      (void*)d_block_slot})
        (void)hipFree(p);
    }
  }

  (void)hipFree(d_cb);
  std::printf("PASS: AFF_MOE_WIDE_SLOT_MAJOR=1 vs 0 (Q2/MXFP4 PS=0/1, direct_b, recon_tiles, nb_tok=33/64/257, dim=256/320 memcmp==0)\n");
}

static float bf16_to_f32_cpu(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static float e4m3_to_f32_cpu(uint8_t b) {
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

static float ue8m0_to_f32_cpu(uint8_t e) {
  if (e == 0u) return 0.0f;
  const uint32_t u = (uint32_t)e << 23;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

// Track 610B B1: Q2P875_Q4 AFF_EXPERT_HALFTR_DEDUP=1 vs 0 and decoupled AFF_EXPERT_BUF_V2=1 vs 0
// bit-exact parity (memcmp == 0) with global AFF_GFX12_CACHE_HINTS=0.
static void check_q2_halftr_dedup_and_buf_v2_parity() {
  using namespace aff;
  assert(hipSetDevice(0) == hipSuccess);

  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
  };
  struct B1EnvGuard {
    bool prev_cg;
    uint32_t prev_fmt, prev_rc;
    std::pair<bool, std::string> hd, bv2, dv2, ch, pm, sk, q2ps, q2db, zo;
    ~B1EnvGuard() {
      expert_set_plane_layout_colgroup(prev_cg);
      expert_set_wire_format(prev_fmt);
      expert_set_recon_tiles(prev_rc);
      expert_set_q2_preshuffle(-1);
      auto put = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) ::setenv(k, s.second.c_str(), 1);
        else ::unsetenv(k);
      };
      put("AFF_EXPERT_HALFTR_DEDUP", hd);
      put("AFF_EXPERT_BUF_V2", bv2);
      put("AFF_EXPERT_DECODE_V2", dv2);
      put("AFF_GFX12_CACHE_HINTS", ch);
      put("AFF_POOLED_MALL_MULTI", pm);
      put("AFF_MOE_LOWM_SPLITK", sk);
      put("AFF_Q2_PRESHUFFLE", q2ps);
      put("AFF_Q2_DIRECT_B", q2db);
      put("AFF_MOE_GU_Z_OUTER", zo);
    }
  } guard{
      expert_planes_are_colgroup_major(),
      expert_wire_format(),
      expert_recon_tiles(),
      save_env("AFF_EXPERT_HALFTR_DEDUP"),
      save_env("AFF_EXPERT_BUF_V2"),
      save_env("AFF_EXPERT_DECODE_V2"),
      save_env("AFF_GFX12_CACHE_HINTS"),
      save_env("AFF_POOLED_MALL_MULTI"),
      save_env("AFF_MOE_LOWM_SPLITK"),
      save_env("AFF_Q2_PRESHUFFLE"),
      save_env("AFF_Q2_DIRECT_B"),
      save_env("AFF_MOE_GU_Z_OUTER"),
  };

  expert_set_plane_layout_colgroup(true);
  expert_set_wire_format(6u);  // kFmtQuad2S
  expert_set_recon_tiles(0u);
  expert_set_q2_preshuffle(0);
  ::setenv("AFF_GFX12_CACHE_HINTS", "0", 1);  // Verify BUF_V2 decoupled from global CACHE_HINTS!
  ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);
  ::setenv("AFF_MOE_LOWM_SPLITK", "0", 1);
  ::setenv("AFF_Q2_DIRECT_B", "0", 1);
  ::setenv("AFF_MOE_GU_Z_OUTER", "0", 1);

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
  float* d_cb = nullptr;
  assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
  assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
         hipSuccess);

  struct Shape { uint32_t rows, cols; };
  const Shape shapes[] = {{128u, 512u}, {192u, 512u}};
  const uint32_t nt_list[] = {1u, 2u, 6u, 16u, 20u, 64u};  // kHalfTR (NT=1) + kWide (NT=2,4)
  constexpr uint32_t max_nt = 64u;
  constexpr uint32_t chunk_tok = 96u;
  const float wscale = 0.625f;

  for (const Shape& sh : shapes) {
    const uint32_t rows = sh.rows, cols = sh.cols, sc_cols = cols >> 7;
    const size_t code_bytes = (size_t)rows * (cols / 2u * 5u / 8u);
    const size_t field_bytes = (size_t)rows * (cols / 16u * 6u / 8u);
    std::vector<uint8_t> h_cg_rm(code_bytes), h_fg_rm(field_bytes);
    std::vector<uint8_t> h_cu_rm(code_bytes), h_fu_rm(field_bytes);
    for (size_t i = 0; i < code_bytes; ++i) {
      h_cg_rm[i] = (uint8_t)((i * 67u + rows + 13u) & 0xFFu);
      h_cu_rm[i] = (uint8_t)((i * 53u + rows + 29u) & 0xFFu);
    }
    for (size_t i = 0; i < field_bytes; ++i) {
      h_fg_rm[i] = (uint8_t)((i * 31u + rows + 5u) & 0xFFu);
      h_fu_rm[i] = (uint8_t)((i * 43u + rows + 11u) & 0xFFu);
    }
    std::vector<uint8_t> h_cg_tr(code_bytes), h_fg_tr(field_bytes);
    std::vector<uint8_t> h_cu_tr(code_bytes), h_fu_tr(field_bytes);
    expert_transpose_plane_host(h_cg_rm.data(), h_fg_rm.data(), h_cg_tr.data(), h_fg_tr.data(),
                                rows, cols, AFF_Q2P875_Q4);
    expert_transpose_plane_host(h_cu_rm.data(), h_fu_rm.data(), h_cu_tr.data(), h_fu_tr.data(),
                                rows, cols, AFF_Q2P875_Q4);
    std::vector<uint16_t> h_rsg(rows), h_rsu(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      h_rsg[r] = f32_to_bf16_cpu(((r & 1u) ? -1.0f : 1.0f) * (0.4f + 0.01f * (float)(r % 23u)));
      h_rsu[r] = f32_to_bf16_cpu(((r & 1u) ? 1.0f : -1.0f) * (0.5f + 0.01f * (float)(r % 19u)));
    }
    std::vector<uint8_t> h_x8((size_t)chunk_tok * cols);
    std::vector<float> h_xs((size_t)chunk_tok * sc_cols);
    for (uint32_t t = 0; t < chunk_tok; ++t) {
      for (uint32_t c = 0; c < cols; ++c) {
        h_x8[(size_t)t * cols + c] =
            (uint8_t)((((t + c * 3u) & 1u) << 7) | ((4u + ((t * 3u + c) % 4u)) << 3) | ((t * 5u + c) & 7u));
      }
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        h_xs[(size_t)t * sc_cols + kb] = 0.25f + 0.125f * (float)((t + kb) % 5u);
      }
    }
    std::vector<uint32_t> h_tok(max_nt);
    for (uint32_t i = 0; i < max_nt; ++i) h_tok[i] = (i * 11u + 3u) % chunk_tok;

    uint8_t *d_cg = nullptr, *d_fg = nullptr, *d_cu = nullptr, *d_fu = nullptr, *d_x8 = nullptr;
    uint16_t *d_rsg = nullptr, *d_rsu = nullptr;
    float* d_xs = nullptr;
    uint32_t* d_tok = nullptr;
    void *d_yg = nullptr, *d_yu = nullptr;
    ExpertTile *d_tg = nullptr, *d_tu = nullptr;
    const size_t y_bytes_max = (size_t)rows * max_nt * sizeof(float);

    assert(hipMalloc(&d_cg, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_fg, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_cu, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_fu, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_rsg, rows * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_rsu, rows * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
    assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_yg, y_bytes_max) == hipSuccess);
    assert(hipMalloc(&d_yu, y_bytes_max) == hipSuccess);
    assert(hipMalloc(&d_tg, sizeof(ExpertTile)) == hipSuccess);
    assert(hipMalloc(&d_tu, sizeof(ExpertTile)) == hipSuccess);

    assert(hipMemcpy(d_cg, h_cg_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_fg, h_fg_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_cu, h_cu_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_fu, h_fu_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_rsg, h_rsg.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_rsu, h_rsu.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);

    std::vector<uint8_t> ref_g(y_bytes_max), ref_u(y_bytes_max), got_g(y_bytes_max), got_u(y_bytes_max);

    for (uint32_t nt : nt_list) {
      for (bool y_bf16 : {false, true}) {
        const size_t yb = (size_t)rows * nt * (y_bf16 ? sizeof(uint16_t) : sizeof(float));
        for (bool pooled : {false, true}) {
          const uint32_t ld = nt | (pooled ? kExpertTileCachePooledBit : 0u);
          auto run_cfg = [&](int dedup, int buf_v2, std::vector<uint8_t>& og, std::vector<uint8_t>& ou) {
            ::setenv("AFF_EXPERT_HALFTR_DEDUP", dedup ? "1" : "0", 1);
            ::setenv("AFF_EXPERT_BUF_V2", buf_v2 ? "1" : "0", 1);
            ExpertTile hg{d_cg, d_fg, d_rsg, d_tok, d_yg, nt, ld};
            ExpertTile hu{d_cu, d_fu, d_rsu, d_tok, d_yu, nt, ld};
            assert(hipMemset(d_yg, 0x3A, yb) == hipSuccess);
            assert(hipMemset(d_yu, 0xA3, yb) == hipSuccess);
            assert(hipMemcpy(d_tg, &hg, sizeof(hg), hipMemcpyHostToDevice) == hipSuccess);
            assert(hipMemcpy(d_tu, &hu, sizeof(hu), hipMemcpyHostToDevice) == hipSuccess);
            expert_gemm_wmma_hip(d_tg, 1u, nt, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                                 y_bf16, false, d_tu, AFF_Q2P875_Q4);
            assert(hipDeviceSynchronize() == hipSuccess);
            assert(hipGetLastError() == hipSuccess);
            assert(hipMemcpy(og.data(), d_yg, yb, hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(ou.data(), d_yu, yb, hipMemcpyDeviceToHost) == hipSuccess);
          };

          run_cfg(0, 0, ref_g, ref_u);
          for (int dedup : {0, 1}) {
            for (int buf_v2 : {0, 1}) {
              if (dedup == 0 && buf_v2 == 0) continue;
              run_cfg(dedup, buf_v2, got_g, got_u);
              assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
              assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);
            }
          }
        }
      }
    }

    for (void* p : {(void*)d_cg, (void*)d_fg, (void*)d_cu, (void*)d_fu, (void*)d_rsg, (void*)d_rsu,
                    (void*)d_x8, (void*)d_xs, (void*)d_tok, d_yg, d_yu, (void*)d_tg, (void*)d_tu})
      (void)hipFree(p);
  }
  (void)hipFree(d_cb);
  std::printf("PASS: Q2P875_Q4 Track 610B B1 HALFTR_DEDUP + decoupled BUF_V2 (memcmp==0, CACHE_HINTS=0, kHalfTR+kWide)\n");
}

// Track 610B B3+B4: Q2P875_Q4 single-pass fused Gate+Up+SwiGLU+E4M3 (`AFF_MOE_FUSE_GU_SWIGLU`) +
// low-M wave-broadcast & Split-K=4 (`AFF_MOE_LOWM_SPLITK`) parity across M=1,2,4,6,16,64,256 and
// all 4 (FUSE, SPLITK) combinations + 2-stream concurrent Split-K=4.
static void check_q2_fused_gu_swiglu_and_splitk_parity() {
  using namespace aff;
  assert(hipSetDevice(0) == hipSuccess);

  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
  };
  struct B3B4EnvGuard {
    bool prev_cg;
    uint32_t prev_fmt, prev_rc;
    std::pair<bool, std::string> fuse, sk, hd, bv2, ch, pm, q2ps, q2db, zo;
    ~B3B4EnvGuard() {
      expert_set_plane_layout_colgroup(prev_cg);
      expert_set_wire_format(prev_fmt);
      expert_set_recon_tiles(prev_rc);
      expert_set_q2_preshuffle(-1);
      auto put = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) ::setenv(k, s.second.c_str(), 1);
        else ::unsetenv(k);
      };
      put("AFF_MOE_FUSE_GU_SWIGLU", fuse);
      put("AFF_MOE_LOWM_SPLITK", sk);
      put("AFF_EXPERT_HALFTR_DEDUP", hd);
      put("AFF_EXPERT_BUF_V2", bv2);
      put("AFF_GFX12_CACHE_HINTS", ch);
      put("AFF_POOLED_MALL_MULTI", pm);
      put("AFF_Q2_PRESHUFFLE", q2ps);
      put("AFF_Q2_DIRECT_B", q2db);
      put("AFF_MOE_GU_Z_OUTER", zo);
    }
  } guard{
      expert_planes_are_colgroup_major(),
      expert_wire_format(),
      expert_recon_tiles(),
      save_env("AFF_MOE_FUSE_GU_SWIGLU"),
      save_env("AFF_MOE_LOWM_SPLITK"),
      save_env("AFF_EXPERT_HALFTR_DEDUP"),
      save_env("AFF_EXPERT_BUF_V2"),
      save_env("AFF_GFX12_CACHE_HINTS"),
      save_env("AFF_POOLED_MALL_MULTI"),
      save_env("AFF_Q2_PRESHUFFLE"),
      save_env("AFF_Q2_DIRECT_B"),
      save_env("AFF_MOE_GU_Z_OUTER"),
  };

  expert_set_plane_layout_colgroup(true);
  expert_set_wire_format(6u);  // kFmtQuad2S
  expert_set_recon_tiles(0u);
  expert_set_q2_preshuffle(0);
  ::setenv("AFF_EXPERT_HALFTR_DEDUP", "1", 1);
  ::setenv("AFF_EXPERT_BUF_V2", "1", 1);
  ::setenv("AFF_GFX12_CACHE_HINTS", "0", 1);
  ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);
  ::setenv("AFF_Q2_DIRECT_B", "0", 1);
  ::setenv("AFF_MOE_GU_Z_OUTER", "0", 1);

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
  float* d_cb = nullptr;
  assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
  assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
         hipSuccess);

  auto swiglu_cpu = [](float gv, float uv, float wv, float limit) -> float {
    if (limit > 0.0f) {
      gv = std::fmin(gv, limit);
      uv = std::fmin(limit, std::fmax(-limit, uv));
    }
    return (gv / (1.0f + std::exp(-gv))) * uv * wv;
  };

  struct Shape { uint32_t rows, cols; };
  // cols=512 tests SK=1 + m_eff<=2 wave-broadcast (memcmp==0); cols=2560 tests Split-K=4!
  const Shape shapes[] = {{256u, 512u}, {256u, 2560u}};
  const uint32_t m_list[] = {1u, 2u, 4u, 6u, 16u, 64u, 256u};
  constexpr uint32_t max_m = 256u;
  constexpr uint32_t chunk_tok = 288u;
  const float wscale = 0.5f;

  for (const Shape& sh : shapes) {
    const uint32_t rows = sh.rows, cols = sh.cols, sc_cols = cols >> 7, nkb = rows >> 7;
    const size_t code_bytes = (size_t)rows * (cols / 2u * 5u / 8u);
    const size_t field_bytes = (size_t)rows * (cols / 16u * 6u / 8u);

    std::vector<uint8_t> h_cg_rm(code_bytes), h_fg_rm(field_bytes);
    std::vector<uint8_t> h_cu_rm(code_bytes), h_fu_rm(field_bytes);
    for (size_t i = 0; i < code_bytes; ++i) {
      h_cg_rm[i] = (uint8_t)((i * 71u + rows + 17u) & 0xFFu);
      h_cu_rm[i] = (uint8_t)((i * 59u + rows + 37u) & 0xFFu);
    }
    for (size_t i = 0; i < field_bytes; ++i) {
      h_fg_rm[i] = (uint8_t)((i * 41u + rows + 7u) & 0xFFu);
      h_fu_rm[i] = (uint8_t)((i * 37u + rows + 19u) & 0xFFu);
    }
    std::vector<uint8_t> h_cg_tr(code_bytes), h_fg_tr(field_bytes);
    std::vector<uint8_t> h_cu_tr(code_bytes), h_fu_tr(field_bytes);
    expert_transpose_plane_host(h_cg_rm.data(), h_fg_rm.data(), h_cg_tr.data(), h_fg_tr.data(),
                                rows, cols, AFF_Q2P875_Q4);
    expert_transpose_plane_host(h_cu_rm.data(), h_fu_rm.data(), h_cu_tr.data(), h_fu_tr.data(),
                                rows, cols, AFF_Q2P875_Q4);
    std::vector<uint16_t> h_rsg(rows), h_rsu(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      h_rsg[r] = f32_to_bf16_cpu(((r & 1u) ? -1.0f : 1.0f) * (0.35f + 0.01f * (float)(r % 23u)));
      h_rsu[r] = f32_to_bf16_cpu(((r & 1u) ? 1.0f : -1.0f) * (0.40f + 0.01f * (float)(r % 19u)));
    }
    std::vector<uint8_t> h_x8((size_t)chunk_tok * cols);
    std::vector<float> h_xs((size_t)chunk_tok * sc_cols);
    for (uint32_t t = 0; t < chunk_tok; ++t) {
      for (uint32_t c = 0; c < cols; ++c) {
        h_x8[(size_t)t * cols + c] =
            (uint8_t)((((t * 5u + c * 3u) & 1u) << 7) | ((3u + ((t * 3u + c) % 5u)) << 3) | ((t * 7u + c) & 7u));
      }
      for (uint32_t kb = 0; kb < sc_cols; ++kb) {
        h_xs[(size_t)t * sc_cols + kb] = 0.0625f + 0.03125f * (float)((t + kb * 3u) % 5u);
      }
    }
    std::vector<uint32_t> h_tok(max_m);
    std::vector<float> h_sw(max_m);
    for (uint32_t i = 0; i < max_m; ++i) {
      h_tok[i] = (i * 19u + 7u) % chunk_tok;
      h_sw[i] = 0.25f + 0.125f * (float)(i % 7u);
    }

    uint8_t *d_cg = nullptr, *d_fg = nullptr, *d_cu = nullptr, *d_fu = nullptr, *d_x8 = nullptr;
    uint8_t *d_q8_ref = nullptr, *d_q8_got = nullptr;
    uint16_t *d_rsg = nullptr, *d_rsu = nullptr, *d_yg_bf = nullptr, *d_yu_bf = nullptr;
    float *d_xs = nullptr, *d_sw = nullptr, *d_sc_ref = nullptr, *d_sc_got = nullptr;
    float *d_yg_f32 = nullptr, *d_yu_f32 = nullptr, *d_yg_f32_sk = nullptr, *d_yu_f32_sk = nullptr;
    uint32_t* d_tok = nullptr;
    ExpertTile *d_tg = nullptr, *d_tu = nullptr;
    const size_t y_f32_bytes = (size_t)rows * max_m * sizeof(float);
    const size_t y_bf_bytes = (size_t)rows * max_m * sizeof(uint16_t);
    const size_t q8_bytes = (size_t)max_m * rows;
    const size_t sc_bytes = (size_t)max_m * nkb * sizeof(float);

    assert(hipMalloc(&d_cg, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_fg, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_cu, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_fu, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_rsg, rows * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_rsu, rows * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
    assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_sw, h_sw.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_yg_f32, y_f32_bytes) == hipSuccess);
    assert(hipMalloc(&d_yu_f32, y_f32_bytes) == hipSuccess);
    assert(hipMalloc(&d_yg_f32_sk, y_f32_bytes) == hipSuccess);
    assert(hipMalloc(&d_yu_f32_sk, y_f32_bytes) == hipSuccess);
    assert(hipMalloc(&d_yg_bf, y_bf_bytes) == hipSuccess);
    assert(hipMalloc(&d_yu_bf, y_bf_bytes) == hipSuccess);
    assert(hipMalloc(&d_q8_ref, q8_bytes) == hipSuccess);
    assert(hipMalloc(&d_q8_got, q8_bytes) == hipSuccess);
    assert(hipMalloc(&d_sc_ref, sc_bytes) == hipSuccess);
    assert(hipMalloc(&d_sc_got, sc_bytes) == hipSuccess);
    assert(hipMalloc(&d_tg, 4u * sizeof(ExpertTile)) == hipSuccess);
    assert(hipMalloc(&d_tu, 4u * sizeof(ExpertTile)) == hipSuccess);

    assert(hipMemcpy(d_cg, h_cg_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_fg, h_fg_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_cu, h_cu_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_fu, h_fu_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_rsg, h_rsg.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_rsu, h_rsu.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

    // Fallback guard checks on first shape.
    if (cols == 512u) {
      ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "1", 1);
      assert(!expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 1u, 4u, d_x8, d_xs, d_cb, d_tok, d_sw,
                                           d_q8_got, d_sc_got, rows, cols, wscale, 10.0f, nullptr,
                                           AFF_Q2P875_Q4, /*hadamard=*/true));
      expert_set_q2_preshuffle(1);
      assert(!expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 1u, 4u, d_x8, d_xs, d_cb, d_tok, d_sw,
                                           d_q8_got, d_sc_got, rows, cols, wscale, 10.0f, nullptr,
                                           AFF_Q2P875_Q4, false));
      expert_set_q2_preshuffle(0);
      ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "0", 1);
      assert(!expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 1u, 4u, d_x8, d_xs, d_cb, d_tok, d_sw,
                                           d_q8_got, d_sc_got, rows, cols, wscale, 10.0f, nullptr,
                                           AFF_Q2P875_Q4, false));
      ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "1", 1);
    }

    std::vector<float> h_yg0((size_t)rows * max_m), h_yu0((size_t)rows * max_m);
    std::vector<float> h_yg1((size_t)rows * max_m), h_yu1((size_t)rows * max_m);
    std::vector<uint8_t> h_q8_unfused(q8_bytes), h_q8_fused(q8_bytes);
    std::vector<float> h_sc_unfused((size_t)max_m * nkb), h_sc_fused((size_t)max_m * nkb);

    for (uint32_t M : m_list) {
      const float limit = (M == 4u) ? 0.0f : 10.0f;
      const bool use_sw = (M != 2u);
      const size_t cur_f32_bytes = (size_t)rows * M * sizeof(float);
      const size_t cur_q8_bytes = (size_t)M * rows;
      const size_t cur_sc_bytes = (size_t)M * nkb * sizeof(float);

      const uint32_t n_ref_tiles = (M + 127u) / 128u;
      const uint32_t ref_max_nt = std::min<uint32_t>(128u, M);
      ExpertTile hg_ref_f32[4]{}, hu_ref_f32[4]{};
      ExpertTile hg_ref_bf[4]{}, hu_ref_bf[4]{};
      for (uint32_t ti = 0; ti < n_ref_tiles; ++ti) {
        const uint32_t off = ti * 128u;
        const uint32_t tnt = std::min<uint32_t>(128u, M - off);
        hg_ref_f32[ti] = {d_cg, d_fg, d_rsg, d_tok + off, d_yg_f32 + off, tnt,
                          M | kExpertTileCachePooledBit};
        hu_ref_f32[ti] = {d_cu, d_fu, d_rsu, d_tok + off, d_yu_f32 + off, tnt,
                          M | kExpertTileCachePooledBit};
        hg_ref_bf[ti] = hg_ref_f32[ti]; hg_ref_bf[ti].y = d_yg_bf + off;
        hu_ref_bf[ti] = hu_ref_f32[ti]; hu_ref_bf[ti].y = d_yu_bf + off;
      }

      // (FUSE=0, SPLITK=0): baseline F32 + unfused BF16 SwiGLU+quant.
      ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "0", 1);
      ::setenv("AFF_MOE_LOWM_SPLITK", "0", 1);
      assert(hipMemcpy(d_tg, hg_ref_f32, n_ref_tiles * sizeof(ExpertTile), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_tu, hu_ref_f32, n_ref_tiles * sizeof(ExpertTile), hipMemcpyHostToDevice) == hipSuccess);
      expert_gemm_wmma_hip(d_tg, n_ref_tiles, ref_max_nt, d_x8, d_xs, d_cb, rows, cols, wscale,
                           nullptr, false, false, d_tu, AFF_Q2P875_Q4);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipGetLastError() == hipSuccess);
      assert(hipMemcpy(h_yg0.data(), d_yg_f32, cur_f32_bytes, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_yu0.data(), d_yu_f32, cur_f32_bytes, hipMemcpyDeviceToHost) == hipSuccess);

      assert(hipMemcpy(d_tg, hg_ref_bf, n_ref_tiles * sizeof(ExpertTile), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_tu, hu_ref_bf, n_ref_tiles * sizeof(ExpertTile), hipMemcpyHostToDevice) == hipSuccess);
      expert_gemm_wmma_hip(d_tg, n_ref_tiles, ref_max_nt, d_x8, d_xs, d_cb, rows, cols, wscale,
                           nullptr, true, false, d_tu, AFF_Q2P875_Q4);
      expert_swiglu_quant_hip(d_yg_bf, d_yu_bf, use_sw ? d_sw : nullptr, d_q8_ref, d_sc_ref,
                              rows, M, limit, nullptr, /*allow_hadamard=*/false);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipGetLastError() == hipSuccess);
      assert(hipMemcpy(h_q8_unfused.data(), d_q8_ref, cur_q8_bytes, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_sc_unfused.data(), d_sc_ref, cur_sc_bytes, hipMemcpyDeviceToHost) == hipSuccess);

      // (FUSE=0, SPLITK=1): unfused B4 low-M wave-broadcast (cols=512) & Split-K=4 (cols=2560).
      if (M <= 16u) {
        ::setenv("AFF_MOE_LOWM_SPLITK", "1", 1);
        ExpertTile hg_sk = hg_ref_f32[0]; hg_sk.y = d_yg_f32_sk;
        ExpertTile hu_sk = hu_ref_f32[0]; hu_sk.y = d_yu_f32_sk;
        assert(hipMemcpy(d_tg, &hg_sk, sizeof(hg_sk), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_tu, &hu_sk, sizeof(hu_sk), hipMemcpyHostToDevice) == hipSuccess);
        expert_gemm_wmma_hip(d_tg, 1u, M, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                             false, false, d_tu, AFF_Q2P875_Q4);
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipGetLastError() == hipSuccess);
        assert(hipMemcpy(h_yg1.data(), d_yg_f32_sk, cur_f32_bytes, hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(h_yu1.data(), d_yu_f32_sk, cur_f32_bytes, hipMemcpyDeviceToHost) == hipSuccess);
        if (cols < 2560u) {
          assert(std::memcmp(h_yg0.data(), h_yg1.data(), cur_f32_bytes) == 0);
          assert(std::memcmp(h_yu0.data(), h_yu1.data(), cur_f32_bytes) == 0);
        } else {
          float max_g_rel = 0.0f, max_u_rel = 0.0f;
          for (size_t i = 0; i < (size_t)rows * M; ++i) {
            max_g_rel = std::max(max_g_rel, std::fabs(h_yg1[i] - h_yg0[i]) /
                                                std::max(1e-3f, std::fabs(h_yg0[i])));
            max_u_rel = std::max(max_u_rel, std::fabs(h_yu1[i] - h_yu0[i]) /
                                                std::max(1e-3f, std::fabs(h_yu0[i])));
          }
          assert(max_g_rel < 2e-4f && max_u_rel < 2e-4f);
        }
      }

      // Check BOTH (FUSE=1, SPLITK=0) and (FUSE=1, SPLITK=1).
      ExpertTile hg_one{d_cg, d_fg, d_rsg, d_tok, nullptr, M, M | kExpertTileCachePooledBit};
      ExpertTile hu_one{d_cu, d_fu, d_rsu, d_tok, nullptr, M, M | kExpertTileCachePooledBit};
      for (int splitk : {0, 1}) {
        ::setenv("AFF_MOE_FUSE_GU_SWIGLU", (M > 16u) ? "2" : "1", 1);
        ::setenv("AFF_MOE_LOWM_SPLITK", splitk ? "1" : "0", 1);
        assert(hipMemset(d_q8_got, 0x5A, cur_q8_bytes) == hipSuccess);
        assert(hipMemset(d_sc_got, 0x00, cur_sc_bytes) == hipSuccess);
        assert(hipMemcpy(d_tg, &hg_one, sizeof(hg_one), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_tu, &hu_one, sizeof(hu_one), hipMemcpyHostToDevice) == hipSuccess);
        const bool ok = expert_gemm_gu_swiglu_q8_hip(
            d_tg, d_tu, 1u, M, d_x8, d_xs, d_cb, d_tok, use_sw ? d_sw : nullptr,
            d_q8_got, d_sc_got, rows, cols, wscale, limit, nullptr, AFF_Q2P875_Q4, false, false);
        assert(ok);
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipGetLastError() == hipSuccess);
        assert(hipMemcpy(h_q8_fused.data(), d_q8_got, cur_q8_bytes, hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(h_sc_fused.data(), d_sc_got, cur_sc_bytes, hipMemcpyDeviceToHost) == hipSuccess);

        if (M == 256u && splitk == 1) {
          assert(hipMemset(d_q8_got, 0xA5, cur_q8_bytes) == hipSuccess);
          assert(hipMemset(d_sc_got, 0x00, cur_sc_bytes) == hipSuccess);
          assert(hipMemcpy(d_tg, hg_ref_f32, n_ref_tiles * sizeof(ExpertTile), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_tu, hu_ref_f32, n_ref_tiles * sizeof(ExpertTile), hipMemcpyHostToDevice) == hipSuccess);
          assert(expert_gemm_gu_swiglu_q8_hip(
              d_tg, d_tu, n_ref_tiles, ref_max_nt, d_x8, d_xs, d_cb, d_tok,
              use_sw ? d_sw : nullptr, d_q8_got, d_sc_got, rows, cols, wscale, limit,
              nullptr, AFF_Q2P875_Q4, false, false));
          assert(hipDeviceSynchronize() == hipSuccess);
          std::vector<uint8_t> h_q8_2t(cur_q8_bytes);
          std::vector<float> h_sc_2t((size_t)M * nkb);
          assert(hipMemcpy(h_q8_2t.data(), d_q8_got, cur_q8_bytes, hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(h_sc_2t.data(), d_sc_got, cur_sc_bytes, hipMemcpyDeviceToHost) == hipSuccess);
          assert(std::memcmp(h_q8_fused.data(), h_q8_2t.data(), cur_q8_bytes) == 0);
          assert(std::memcmp(h_sc_fused.data(), h_sc_2t.data(), cur_sc_bytes) == 0);
        }

        double dot_f32 = 0.0, n_ref = 0.0, n_got = 0.0, dot_unf = 0.0, n_unf = 0.0;
        for (uint32_t s = 0; s < M; ++s) {
          const float wv = use_sw ? h_sw[s] : 1.0f;
          for (uint32_t kb = 0; kb < nkb; ++kb) {
            float amax = 0.0f;
            float vref[128];
            for (uint32_t r = 0; r < 128u; ++r) {
              const uint32_t row = kb * 128u + r;
              vref[r] = swiglu_cpu(h_yg0[(size_t)row * M + s], h_yu0[(size_t)row * M + s], wv, limit);
              amax = std::max(amax, std::fabs(vref[r]));
            }
            const float sc_ref = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            const float sc_got = h_sc_fused[(size_t)s * nkb + kb];
            const float sc_tol = (splitk && cols >= 2560u && M <= 16u) ? 2e-4f : 2e-5f;
            assert(std::fabs(sc_got - sc_ref) / std::max(1e-6f, sc_ref) < sc_tol);
            const float sc_unf = h_sc_unfused[(size_t)s * nkb + kb];
            assert(std::fabs(sc_got - sc_unf) / std::max(1e-5f, sc_unf) < 2e-2f);
            for (uint32_t r = 0; r < 128u; ++r) {
              const size_t idx = (size_t)s * rows + kb * 128u + r;
              const float dq_got = e4m3_to_f32_cpu(h_q8_fused[idx]) * sc_got;
              const float dq_unf = e4m3_to_f32_cpu(h_q8_unfused[idx]) * sc_unf;
              const float bound = 0.08f * std::max(std::fabs(vref[r]), 0.02f * amax) + 1e-4f;
              assert(std::fabs(dq_got - vref[r]) <= bound);
              dot_f32 += (double)dq_got * (double)vref[r];
              n_ref += (double)vref[r] * (double)vref[r];
              n_got += (double)dq_got * (double)dq_got;
              dot_unf += (double)dq_got * (double)dq_unf;
              n_unf += (double)dq_unf * (double)dq_unf;
            }
          }
        }
        assert(dot_f32 / (std::sqrt(n_ref * n_got) + 1e-18) > 0.999);
        assert(dot_unf / (std::sqrt(n_unf * n_got) + 1e-18) > 0.9985);
      }
    }

    // Multi-tile padded + 2-stream concurrent Split-K=4 check on cols=2560.
    if (cols == 2560u) {
      constexpr uint32_t nt0 = 2u, nt1 = 5u, nt2 = 1u;
      constexpr uint32_t tot = nt0 + nt1 + nt2;
      ExpertTile hg[4]{}, hu[4]{};
      hg[0] = {d_cg, d_fg, d_rsg, d_tok + 0u, d_yg_bf + 0u, nt0, tot | kExpertTileCachePooledBit};
      hg[1].nt = 0u;
      hg[2] = {d_cg, d_fg, d_rsg, d_tok + nt0, d_yg_bf + nt0, nt1, tot};
      hg[3] = {d_cg, d_fg, d_rsg, d_tok + nt0 + nt1, d_yg_bf + nt0 + nt1, nt2, tot | kExpertTileCachePooledBit};
      for (int i = 0; i < 4; ++i) {
        hu[i] = hg[i];
        hu[i].data = d_cu; hu[i].fields = d_fu; hu[i].rscales = d_rsu;
        if (hu[i].nt) hu[i].y = d_yu_bf + (hu[i].tok - d_tok);
      }
      assert(hipMemcpy(d_tg, hg, sizeof(hg), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_tu, hu, sizeof(hu), hipMemcpyHostToDevice) == hipSuccess);

      ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "0", 1);
      ::setenv("AFF_MOE_LOWM_SPLITK", "0", 1);
      expert_gemm_wmma_hip(d_tg, 4u, nt1, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                           true, false, d_tu, AFF_Q2P875_Q4);
      expert_swiglu_quant_hip(d_yg_bf, d_yu_bf, d_sw, d_q8_ref, d_sc_ref, rows, tot, 10.0f,
                              nullptr, false);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(h_q8_unfused.data(), d_q8_ref, (size_t)tot * rows, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_sc_unfused.data(), d_sc_ref, (size_t)tot * nkb * sizeof(float),
                       hipMemcpyDeviceToHost) == hipSuccess);

      ::setenv("AFF_MOE_FUSE_GU_SWIGLU", "1", 1);
      ::setenv("AFF_MOE_LOWM_SPLITK", "1", 1);
      hipStream_t s1 = nullptr, s2 = nullptr;
      assert(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking) == hipSuccess);
      assert(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking) == hipSuccess);
      uint8_t* d_q8_s2 = nullptr;
      float* d_sc_s2 = nullptr;
      assert(hipMalloc(&d_q8_s2, (size_t)tot * rows) == hipSuccess);
      assert(hipMalloc(&d_sc_s2, (size_t)tot * nkb * sizeof(float)) == hipSuccess);
      assert(hipMemsetAsync(d_q8_got, 0, (size_t)tot * rows, s1) == hipSuccess);
      assert(hipMemsetAsync(d_q8_s2, 0, (size_t)tot * rows, s2) == hipSuccess);

      assert(expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 4u, nt1, d_x8, d_xs, d_cb, d_tok, d_sw,
                                          d_q8_got, d_sc_got, rows, cols, wscale, 10.0f, s1,
                                          AFF_Q2P875_Q4, false, false));
      assert(expert_gemm_gu_swiglu_q8_hip(d_tg, d_tu, 4u, nt1, d_x8, d_xs, d_cb, d_tok, d_sw,
                                          d_q8_s2, d_sc_s2, rows, cols, wscale, 10.0f, s2,
                                          AFF_Q2P875_Q4, false, false));
      assert(hipStreamSynchronize(s1) == hipSuccess);
      assert(hipStreamSynchronize(s2) == hipSuccess);
      assert(hipGetLastError() == hipSuccess);

      std::vector<uint8_t> h_q8_s1((size_t)tot * rows), h_q8_s2((size_t)tot * rows);
      std::vector<float> h_sc_s1((size_t)tot * nkb), h_sc_s2((size_t)tot * nkb);
      assert(hipMemcpy(h_q8_s1.data(), d_q8_got, h_q8_s1.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_q8_s2.data(), d_q8_s2, h_q8_s2.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_sc_s1.data(), d_sc_got, h_sc_s1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_sc_s2.data(), d_sc_s2, h_sc_s2.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      assert(std::memcmp(h_q8_s1.data(), h_q8_s2.data(), h_q8_s1.size()) == 0);
      assert(std::memcmp(h_sc_s1.data(), h_sc_s2.data(), h_sc_s1.size() * sizeof(float)) == 0);

      double dot = 0.0, nr = 0.0, ng = 0.0;
      for (uint32_t s = 0; s < tot; ++s) {
        for (uint32_t kb = 0; kb < nkb; ++kb) {
          const float sc_g = h_sc_s1[(size_t)s * nkb + kb];
          const float sc_u = h_sc_unfused[(size_t)s * nkb + kb];
          assert(std::fabs(sc_g - sc_u) / std::max(1e-5f, sc_u) < 2e-2f);
          for (uint32_t r = 0; r < 128u; ++r) {
            const size_t idx = (size_t)s * rows + kb * 128u + r;
            const double vg = (double)e4m3_to_f32_cpu(h_q8_s1[idx]) * sc_g;
            const double vu = (double)e4m3_to_f32_cpu(h_q8_unfused[idx]) * sc_u;
            dot += vg * vu; nr += vu * vu; ng += vg * vg;
          }
        }
      }
      assert(dot / (std::sqrt(nr * ng) + 1e-18) > 0.9985);
      (void)hipFree(d_q8_s2);
      (void)hipFree(d_sc_s2);
      (void)hipStreamDestroy(s1);
      (void)hipStreamDestroy(s2);
    }

    for (void* p : {(void*)d_cg, (void*)d_fg, (void*)d_cu, (void*)d_fu, (void*)d_rsg, (void*)d_rsu,
                    (void*)d_x8, (void*)d_xs, (void*)d_tok, (void*)d_sw, (void*)d_yg_f32,
                    (void*)d_yu_f32, (void*)d_yg_f32_sk, (void*)d_yu_f32_sk, (void*)d_yg_bf,
                    (void*)d_yu_bf, (void*)d_q8_ref, (void*)d_q8_got, (void*)d_sc_ref,
                    (void*)d_sc_got, (void*)d_tg, (void*)d_tu})
      (void)hipFree(p);
  }
  (void)hipFree(d_cb);
  std::printf("PASS: Q2P875_Q4 Track 610B B3+B4 fused GU+SwiGLU+E4M3 + low-M/Split-K=4 (M=1..256, all 4 combos + 2-stream)\n");
}

int main() {
  using namespace aff;

  // 1. Verify Tail Skip bounds across token counts (Avalon 9e4f26f)
  {
    const uint32_t test_nt[] = {1, 4, 16, 24, 64};
    for (uint32_t nt : test_nt) {
      bool ts = moe_tail_skip_enabled(nt);
      if (nt <= 16) {
        assert(ts == true);
      } else {
        assert(ts == false); // Enforce Avalon 9e4f26f: disable TAIL_SKIP whenever n_tokens > 16
      }
    }
    std::printf("PASS: moe_tail_skip_enabled bounds <=16 and >16\n");
  }

  // 1b. Offline FP8 reference codec + narrow wave selector checks (no GPU required).
  {
    assert(e4m3_to_f32_cpu(0x38u) == 1.0f);
    assert(e4m3_to_f32_cpu(0xB8u) == -1.0f);
    assert(e4m3_to_f32_cpu(0x01u) == 1.0f / 512.0f);
    assert(e4m3_to_f32_cpu(0x7Eu) == 448.0f);
    assert(ue8m0_to_f32_cpu(127u) == 1.0f);
    assert(ue8m0_to_f32_cpu(128u) == 2.0f);
    assert(ue8m0_to_f32_cpu(126u) == 0.5f);
    assert(fp8_narrow_mw(5120u) >= 1u);
    assert(fp8_narrow_mw(1024u) >= 1u);
    // Track 68B + Round 3 env toggles (default ON, toggleable via AFF_*=0/1)
    {
      const char* keys[] = {
          "AFF_MXFP4_PS_DIRECT_B",
          "AFF_Q2_DIRECT_B",
          "AFF_MOE_GU_Z_OUTER",
          "AFF_SWIGLU_NARROW_TOK",
          "AFF_MOE_WIDE_SLOT_MAJOR",
      };
      std::pair<bool, std::string> prev[5];
      for (int i = 0; i < 5; ++i) {
        const char* v = std::getenv(keys[i]);
        prev[i] = v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
        ::unsetenv(keys[i]);
      }
      assert(!expert_mxfp4_ps_direct_b_enabled());
      assert(!expert_q2_direct_b_enabled());
      assert(!moe_gu_z_outer_enabled());
      assert(swiglu_narrow_tok_enabled());
      assert(moe_wide_slot_major_enabled());
      for (int i = 0; i < 5; ++i) ::setenv(keys[i], "0", 1);
      assert(!expert_mxfp4_ps_direct_b_enabled());
      assert(!expert_q2_direct_b_enabled());
      assert(!moe_gu_z_outer_enabled());
      assert(!swiglu_narrow_tok_enabled());
      assert(!moe_wide_slot_major_enabled());
      for (int i = 0; i < 5; ++i) ::setenv(keys[i], "1", 1);
      assert(expert_mxfp4_ps_direct_b_enabled());
      assert(expert_q2_direct_b_enabled());
      assert(moe_gu_z_outer_enabled());
      assert(swiglu_narrow_tok_enabled());
      assert(moe_wide_slot_major_enabled());
      for (int i = 0; i < 5; ++i) {
        if (prev[i].first) ::setenv(keys[i], prev[i].second.c_str(), 1);
        else ::unsetenv(keys[i]);
      }
    }
    std::printf("PASS: Offline FP8 E4M3/UE8M0 reference codec + fp8_narrow_mw + Track 68B env check\n");
  }

  // 1c. Offline Q2P875_Q4 preshuffle toggle, alignment guards, quant=0 guard & TP=2 shard check
  {
    const char* prev_env_p = std::getenv("AFF_Q2_PRESHUFFLE");
    const std::pair<bool, std::string> prev_env =
        prev_env_p ? std::make_pair(true, std::string(prev_env_p))
                   : std::make_pair(false, std::string{});
    const bool prev_cg = expert_planes_are_colgroup_major();
    struct Q2PsOfflineGuard {
      std::pair<bool, std::string> env;
      bool cg;
      ~Q2PsOfflineGuard() {
        expert_set_q2_preshuffle(-1);
        expert_set_plane_layout_colgroup(cg);
        if (env.first) ::setenv("AFF_Q2_PRESHUFFLE", env.second.c_str(), 1);
        else ::unsetenv("AFF_Q2_PRESHUFFLE");
      }
    } guard{prev_env, prev_cg};

    expert_set_plane_layout_colgroup(true);
    expert_set_q2_preshuffle(-1);
    ::unsetenv("AFF_Q2_PRESHUFFLE");
    assert(!expert_q2_preshuffle_enabled());
    ::setenv("AFF_Q2_PRESHUFFLE", "0", 1);
    assert(!expert_q2_preshuffle_enabled());
    ::setenv("AFF_Q2_PRESHUFFLE", "1", 1);
    assert(expert_q2_preshuffle_enabled());

    expert_set_q2_preshuffle(0);
    assert(!expert_q2_preshuffle_enabled());
    assert(!expert_q2_plane_preshuffled(256u, 256u, AFF_Q2P875_Q4, 1u, 1u));
    expert_set_q2_preshuffle(1);
    assert(expert_q2_preshuffle_enabled());

    // Strict quant, colgroup, row/col alignment guards
    assert(!expert_q2_plane_preshuffled(256u, 256u, 0u, 1u, 1u));
    assert(!expert_q2_plane_preshuffled(256u, 256u, AFF_Q2P875, 1u, 1u));
    assert(!expert_q2_plane_preshuffled(256u, 256u, AFF_MXFP4, 1u, 1u));
    assert(!expert_q2_plane_preshuffled(48u, 256u, AFF_Q2P875_Q4, 1u, 1u));
    assert(!expert_q2_plane_preshuffled(64u, 192u, AFF_Q2P875_Q4, 1u, 1u));
    assert(!expert_q2_plane_preshuffled(64u, 256u, AFF_Q2P875_Q4, 2u, 1u));
    assert(!expert_q2_plane_preshuffled(128u, 128u, AFF_Q2P875_Q4, 1u, 2u));
    assert(expert_q2_plane_preshuffled(256u, 256u, AFF_Q2P875_Q4, 1u, 1u));
    assert(expert_q2_plane_preshuffled(512u, 256u, AFF_Q2P875_Q4, 2u, 1u));
    assert(expert_q2_plane_preshuffled(2048u, 256u, AFF_Q2P875_Q4, 1u, 2u));
    assert(expert_q2_plane_preshuffled(512u, 2304u, AFF_Q2P875_Q4, 1u, 2u));
    expert_set_plane_layout_colgroup(false);
    assert(!expert_q2_plane_preshuffled(256u, 256u, AFF_Q2P875_Q4, 1u, 1u));
    expert_set_plane_layout_colgroup(true);

    // quant=0 callers (like tools/aff_gpucheck.cpp) MUST stay non-preshuffled colgroup-major.
    {
      const uint32_t r = 256u, c = 256u;
      const size_t cb = (size_t)r * (c / 2u * 5u / 8u);
      const size_t fb = (size_t)r * (c / 16u * 6u / 8u);
      std::vector<uint8_t> sc(cb), sf(fb), c_q0(cb), f_q0(fb), c_off(cb), f_off(fb), c_ps(cb),
          f_ps(fb);
      for (size_t i = 0; i < cb; ++i) sc[i] = (uint8_t)((i * 67u + 11u) & 0xFFu);
      for (size_t i = 0; i < fb; ++i) sf[i] = (uint8_t)((i * 31u + 5u) & 0xFFu);
      expert_set_q2_preshuffle(1);
      expert_transpose_plane_host(sc.data(), sf.data(), c_q0.data(), f_q0.data(), r, c, 0u);
      expert_transpose_plane_host(sc.data(), sf.data(), c_ps.data(), f_ps.data(), r, c,
                                  AFF_Q2P875_Q4);
      expert_set_q2_preshuffle(0);
      expert_transpose_plane_host(sc.data(), sf.data(), c_off.data(), f_off.data(), r, c,
                                  AFF_Q2P875_Q4);
      assert(std::memcmp(c_q0.data(), c_off.data(), cb) == 0);
      assert(std::memcmp(f_q0.data(), f_off.data(), fb) == 0);
      assert(std::memcmp(c_ps.data(), c_off.data(), cb) != 0);
      assert(std::memcmp(f_ps.data(), f_off.data(), fb) != 0);
    }

    // Host expert_transpose_planes_host + expert_shard_host + expert_shard_check_host for TP=1,2.
    for (uint32_t tp : {1u, 2u}) {
      const uint32_t hidden = 512u, inter = 2304u;
      const ExpertGeometry geom{hidden, inter, AFF_Q2P875_Q4, AFF_Q2P875_Q4, AFF_Q2P875_Q4};
      AffLayerDesc L{};
      L.stride = compute_expert_layout(geom, L.gate, L.up, L.down);
      assert(L.stride > 0u);
      ExpertShardLayout S{};
      assert(expert_shard_layout(L, tp, &S));
      std::vector<uint8_t> raw(L.stride), scratch;
      for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);

      for (int ps_mode : {0, 1}) {
        expert_set_q2_preshuffle(ps_mode);
        std::vector<uint8_t> tr = raw;
        expert_transpose_planes_host(tr.data(), L, scratch, tp);
        assert(tr.size() == L.stride);
        for (uint32_t part = 0u; part < tp; ++part) {
          std::vector<uint8_t> sh(S.stride);
          expert_shard_host(tr.data(), L, S, tp, part, sh.data());
          assert(expert_shard_check_host(raw.data(), L, S, tp, part, sh.data()) == 0u);
        }
      }
    }
    std::printf("PASS: Offline AFF_Q2_PRESHUFFLE guards + quant=0 safety + TP=1/2 host shard check\n");
  }

  // Check GPU device count
  int dev_count = 0;
  hipError_t err_cnt = hipGetDeviceCount(&dev_count);
  if (err_cnt != hipSuccess || dev_count <= 0) {
    std::printf("PASS: test_wave2_kernels offline checks (0 GPU devices available in ephemeral environment)\n");
    return 0;
  }

  std::printf("Found %d HIP device(s), proceeding with GPU kernel tests on RDNA4 gfx1201\n", dev_count);

  // 2. Dual-GPU portable mapped host embed_tokens gather vs device VRAM gather
  {
    const uint32_t vocab = 1024, n_embd = 512, nt = 16;
    const size_t nbytes = (size_t)vocab * n_embd * sizeof(uint16_t);

    uint16_t* h_pinned = nullptr;
    assert(hipHostMalloc((void**)&h_pinned, nbytes, hipHostMallocMapped | hipHostMallocPortable) == hipSuccess);
    for (size_t i = 0; i < (size_t)vocab * n_embd; ++i) {
      h_pinned[i] = f32_to_bf16_cpu(std::sin((float)i * 0.013f) * 2.0f);
    }

    std::vector<uint32_t> h_tok(nt);
    for (uint32_t t = 0; t < nt; ++t) h_tok[t] = (t * 61 + 17) % vocab;

    const int gpus_to_test = std::min(dev_count, 2);
    for (int dev = 0; dev < gpus_to_test; ++dev) {
      assert(hipSetDevice(dev) == hipSuccess);

      void* d_uva_ptr = nullptr;
      assert(hipHostGetDevicePointer(&d_uva_ptr, h_pinned, 0) == hipSuccess);
      assert(d_uva_ptr != nullptr);

      uint16_t* d_vram = nullptr;
      assert(hipMalloc(&d_vram, nbytes) == hipSuccess);
      assert(hipMemcpy(d_vram, h_pinned, nbytes, hipMemcpyHostToDevice) == hipSuccess);

      uint32_t* d_tok = nullptr;
      assert(hipMalloc(&d_tok, nt * sizeof(uint32_t)) == hipSuccess);
      assert(hipMemcpy(d_tok, h_tok.data(), nt * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);

      float *d_out_uva = nullptr, *d_out_vram = nullptr;
      assert(hipMalloc(&d_out_uva, (size_t)nt * n_embd * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_out_vram, (size_t)nt * n_embd * sizeof(float)) == hipSuccess);

      embed_tokens_gather_hip((const uint16_t*)d_uva_ptr, d_tok, d_out_uva, nt, n_embd, nullptr);
      embed_tokens_gather_hip(d_vram, d_tok, d_out_vram, nt, n_embd, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<float> h_out_uva((size_t)nt * n_embd), h_out_vram((size_t)nt * n_embd);
      assert(hipMemcpy(h_out_uva.data(), d_out_uva, h_out_uva.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_out_vram.data(), d_out_vram, h_out_vram.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

      float max_abs_err = 0.0f;
      for (size_t i = 0; i < h_out_uva.size(); ++i) {
        float err = std::fabs(h_out_uva[i] - h_out_vram[i]);
        if (err > max_abs_err) max_abs_err = err;
      }
      assert(max_abs_err == 0.0f); // Bit-exact parity required

      (void)hipFree(d_vram);
      (void)hipFree(d_tok);
      (void)hipFree(d_out_uva);
      (void)hipFree(d_out_vram);
    }
    (void)hipHostFree(h_pinned);
    std::printf("PASS: embed_tokens UVA gather vs VRAM gather on %d GPU(s) (max_abs_err == 0)\n", gpus_to_test);
  }

  // 3. Hyper-Connection refresh: fused v2 and chained decode vs CPU reference
  {
    assert(hipSetDevice(0) == hipSuccess);
    const long test_rows[] = {1, 4, 8, 16};
    const long n = 2560;
    const int hc = 4;

    for (long rows : test_rows) {
      const long total_h = rows * hc * n;
      std::vector<uint16_t> h_in(total_h);
      std::vector<float> w_in(n);
      for (long i = 0; i < total_h; ++i) h_in[i] = f32_to_bf16_cpu(std::sin((float)i * 0.003f) * 1.5f);
      for (long i = 0; i < n; ++i) w_in[i] = 1.0f + 0.1f * std::cos((float)i * 0.01f);

      std::vector<float> ref_norm(rows * n);
      for (long r = 0; r < rows; ++r) {
        for (long i = 0; i < n; ++i) {
          float sum = 0.0f;
          for (int c = 0; c < hc; ++c) {
            sum += bf16_to_f32_cpu(h_in[r * hc * n + c * n + i]);
          }
          sum *= (1.0f / (float)hc);
          sum *= w_in[i];
          ref_norm[r * n + i] = sum;
        }
      }

      uint16_t* d_h = nullptr;
      float* d_w = nullptr;
      float* d_out_norm_v2 = nullptr;
      float* d_out_norm_ch = nullptr;
      unsigned short* d_out_v2 = nullptr;
      unsigned short* d_out_ch = nullptr;
      uint32_t* d_sync = nullptr;

      assert(hipMalloc(&d_h, total_h * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_w, n * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_out_norm_v2, rows * n * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_out_norm_ch, rows * n * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_out_v2, rows * n * sizeof(unsigned short)) == hipSuccess);
      assert(hipMalloc(&d_out_ch, rows * n * sizeof(unsigned short)) == hipSuccess);
      assert(hipMalloc(&d_sync, 16 * sizeof(uint32_t)) == hipSuccess);
      assert(hipMemset(d_sync, 0, 16 * sizeof(uint32_t)) == hipSuccess);

      assert(hipMemcpy(d_h, h_in.data(), total_h * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_w, w_in.data(), n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

      batch_hc_read_fused_v2_hip(d_h, d_w, nullptr, 0, nullptr, d_out_v2, nullptr, nullptr, nullptr, 0,
                                 nullptr, d_out_norm_v2, rows, n, hc, 0, hc * n, 0.0f, nullptr, d_sync);
      assert(hipDeviceSynchronize() == hipSuccess);

      assert(hipMemset(d_sync, 0, 16 * sizeof(uint32_t)) == hipSuccess);
      batch_hc_chained_decode_hip(d_h, d_w, nullptr, 0, nullptr, 0, d_out_ch, d_out_norm_ch,
                                  rows, n, hc, 0, nullptr, d_sync, /*force_chained=*/true);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<float> got_v2(rows * n), got_ch(rows * n);
      assert(hipMemcpy(got_v2.data(), d_out_norm_v2, rows * n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(got_ch.data(), d_out_norm_ch, rows * n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

      auto check_sim = [&](const std::vector<float>& got, const char* name) {
        double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
        float max_abs_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
          double a = ref_norm[i], b = got[i];
          dot_ab += a * b;
          norm_a += a * a;
          norm_b += b * b;
          float diff = std::fabs(got[i] - ref_norm[i]);
          if (diff > max_abs_err) max_abs_err = diff;
        }
        double cos_sim = dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b));
        std::printf("HC %s (rows=%ld): cos_sim=%f, max_abs_err=%e\n", name, rows, cos_sim, max_abs_err);
        assert(cos_sim > 0.99999);
        assert(max_abs_err < 1e-4f);
      };

      check_sim(got_v2, "Fused V2");
      check_sim(got_ch, "Chained");

      // Verify dispatched path as well
      assert(hipMemset(d_sync, 0, 16 * sizeof(uint32_t)) == hipSuccess);
      batch_hc_chained_decode_hip(d_h, d_w, nullptr, 0, nullptr, 0, d_out_ch, d_out_norm_ch,
                                  rows, n, hc, 0, nullptr, d_sync, /*force_chained=*/false);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(got_ch.data(), d_out_norm_ch, rows * n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      check_sim(got_ch, "Dispatched");

      (void)hipFree(d_h);
      (void)hipFree(d_w);
      (void)hipFree(d_out_norm_v2);
      (void)hipFree(d_out_norm_ch);
      (void)hipFree(d_out_v2);
      (void)hipFree(d_out_ch);
      (void)hipFree(d_sync);
    }
    std::printf("PASS: Hyper-Connection fused V2 & chained decode kernels across n_rows={1, 4, 8, 16}\n");
  }

  // 4. Summed MoE Down GEMM across n_tokens = {1, 4, 16, 24, 64}
  {
    assert(hipSetDevice(0) == hipSuccess);
    const uint32_t dim = 512;
    const uint32_t test_nt[] = {1, 4, 16, 24, 64};

    for (uint32_t nt : test_nt) {
      const uint32_t nb = nt;
      const uint32_t nb_stride = nb;
      const uint32_t total = nt * 4; // 4 slots per token

      std::vector<uint16_t> h_y((size_t)dim * total);
      for (size_t i = 0; i < h_y.size(); ++i) h_y[i] = f32_to_bf16_cpu(std::sin((float)i * 0.021f) * 1.2f);

      std::vector<uint32_t> h_ord(total);
      for (uint32_t i = 0; i < total; ++i) h_ord[i] = i;

      std::vector<uint32_t> h_run(nt + 1);
      for (uint32_t t = 0; t <= nt; ++t) h_run[t] = t * 4;

      std::vector<float> ref_block((size_t)dim * nb, 0.0f);
      for (uint32_t d = 0; d < dim; ++d) {
        for (uint32_t t = 0; t < nt; ++t) {
          float acc = 0.0f;
          for (uint32_t i = h_run[t]; i < h_run[t + 1]; ++i) {
            acc += bf16_to_f32_cpu(h_y[(size_t)d * total + h_ord[i]]);
          }
          ref_block[(size_t)d * nb_stride + t] = acc;
        }
      }

      uint16_t* d_y = nullptr;
      float* d_block = nullptr;
      uint32_t *d_ord = nullptr, *d_run = nullptr;

      assert(hipMalloc(&d_y, h_y.size() * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_block, (size_t)dim * nb_stride * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_ord, total * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_run, (nt + 1) * sizeof(uint32_t)) == hipSuccess);

      // Fill d_block with poison values to verify first_pass writes directly without memset
      std::vector<float> poison((size_t)dim * nb_stride, -9999.0f);
      assert(hipMemcpy(d_block, poison.data(), poison.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_ord, h_ord.data(), total * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_run, h_run.data(), (nt + 1) * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);

      expert_scatter_slots_summed_hip(d_y, d_block, d_ord, d_run, dim, nt, nb_stride, total,
                                      /*first_pass=*/true, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<float> got((size_t)dim * nb_stride);
      assert(hipMemcpy(got.data(), d_block, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

      double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
      for (size_t i = 0; i < ref_block.size(); ++i) {
        double a = ref_block[i], b = got[i];
        dot_ab += a * b;
        norm_a += a * a;
        norm_b += b * b;
      }
      double cos_sim = dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b));
      assert(cos_sim > 0.99999);

      (void)hipFree(d_y);
      (void)hipFree(d_block);
      (void)hipFree(d_ord);
      (void)hipFree(d_run);
    }
    std::printf("PASS: Summed MoE Down GEMM across n_tokens = {1, 4, 16, 24, 64}\n");
  }

  // ---- Wave B1 + B2: FP8 prefill 4x2 + narrow inline split-K parity checks ------------------
  {
    assert(hipSetDevice(0) == hipSuccess);
      auto make_e4m3 = [](uint64_t idx) -> uint8_t {
        const uint32_t h = (uint32_t)(idx * 2654435761ull ^ (idx >> 13));
        const uint32_t ex = 4u + ((h >> 3) & 3u);
        const uint32_t mn = h & 7u;
        const uint8_t sign = (uint8_t)(h & 0x80u);
        return (uint8_t)(sign | (ex << 3) | mn);
      };
      auto make_ue8m0 = [](uint64_t idx) -> uint8_t {
        return (uint8_t)(126u + ((idx * 17u + 3u) % 3u));
      };
      auto run_fp8_case = [&](uint32_t rows, uint32_t cols, uint32_t nb, bool preshuffled,
                              bool accum, bool repeat_same_stream) {
        const uint32_t sc_rows = (rows + 127u) / 128u;
        const uint32_t sc_cols = cols / 128u;
        std::vector<uint8_t> h_w((size_t)rows * cols);
        std::vector<uint8_t> h_sw((size_t)sc_rows * sc_cols);
        std::vector<uint8_t> h_x((size_t)nb * cols);
        std::vector<float> h_sx((size_t)nb * sc_cols);
        std::vector<float> h_y_init((size_t)rows * nb, 0.0f);
        std::vector<float> h_y_gpu((size_t)rows * nb, 0.0f);

        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = make_e4m3(i + 17u);
        for (size_t i = 0; i < h_sw.size(); ++i) h_sw[i] = make_ue8m0(i + 5u);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = make_e4m3(i + 1000003u);
        for (uint32_t b = 0; b < nb; ++b) {
          for (uint32_t kb = 0; kb < sc_cols; ++kb) {
            h_sx[(size_t)b * sc_cols + kb] = 0.25f * (float)(1u + ((b * 7u + kb * 3u) % 5u));
          }
        }
        if (accum) {
          for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
              h_y_init[(size_t)r * nb + b] = 0.125f * (float)((int)((r * 13u + b * 5u) % 19u) - 9);
            }
          }
        }

        uint8_t* d_w = nullptr;
        uint8_t* d_w_ps = nullptr;
        uint8_t* d_sw = nullptr;
        uint8_t* d_x = nullptr;
        float* d_sx = nullptr;
        float* d_y = nullptr;
        assert(hipMalloc(&d_w, h_w.size()) == hipSuccess);
        assert(hipMalloc(&d_sw, h_sw.size()) == hipSuccess);
        assert(hipMalloc(&d_x, h_x.size()) == hipSuccess);
        assert(hipMalloc(&d_sx, h_sx.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_y, h_y_init.size() * sizeof(float)) == hipSuccess);
        assert(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sw, h_sw.data(), h_sw.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_x, h_x.data(), h_x.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sx, h_sx.data(), h_sx.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_y, h_y_init.data(), h_y_init.size() * sizeof(float),
                         hipMemcpyHostToDevice) == hipSuccess);

        const uint8_t* w_arg = d_w;
        if (preshuffled) {
          assert(hipMalloc(&d_w_ps, h_w.size()) == hipSuccess);
          aff::preshuffle_fp8_hip(d_w, d_w_ps, rows, cols, nullptr);
          w_arg = d_w_ps;
        }

        aff::batch_gemm_fp8_hip(w_arg, d_sw, d_x, d_sx, d_y, rows, cols, nb, 0u, 0u, nullptr,
                                preshuffled, 0u, 0u, accum, 0u);
        if (repeat_same_stream) {
          assert(hipMemcpy(d_y, h_y_init.data(), h_y_init.size() * sizeof(float),
                           hipMemcpyHostToDevice) == hipSuccess);
          aff::batch_gemm_fp8_hip(w_arg, d_sw, d_x, d_sx, d_y, rows, cols, nb, 0u, 0u, nullptr,
                                  preshuffled, 0u, 0u, accum, 0u);
        }
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipMemcpy(h_y_gpu.data(), d_y, h_y_gpu.size() * sizeof(float),
                         hipMemcpyDeviceToHost) == hipSuccess);

        std::vector<uint32_t> check_rows;
        if (rows <= 1536u || nb <= 16u) {
          check_rows.resize(rows);
          for (uint32_t r = 0; r < rows; ++r) check_rows[r] = r;
        } else {
          for (uint32_t r = 0; r < rows; r += 17u) check_rows.push_back(r);
          const uint32_t extra[] = {127u, 128u, 255u, 256u, rows - 1u};
          for (uint32_t er : extra) {
            if (er < rows) check_rows.push_back(er);
          }
        }

        double max_abs_err = 0.0;
        double dot = 0.0, norm_ref = 0.0, norm_gpu = 0.0;
        for (uint32_t r : check_rows) {
          const uint32_t sr = r >> 7;
          for (uint32_t b = 0; b < nb; ++b) {
            float ref = accum ? h_y_init[(size_t)r * nb + b] : 0.0f;
            for (uint32_t kb = 0; kb < sc_cols; ++kb) {
              float blk = 0.0f;
              for (uint32_t k = 0; k < 128u; ++k) {
                const float wf = e4m3_to_f32_cpu(h_w[(size_t)r * cols + kb * 128u + k]);
                const float xf = e4m3_to_f32_cpu(h_x[(size_t)b * cols + kb * 128u + k]);
                blk += wf * xf;
              }
              const float ws = ue8m0_to_f32_cpu(h_sw[(size_t)sr * sc_cols + kb]);
              const float xs = h_sx[(size_t)b * sc_cols + kb];
              ref += blk * (ws * xs);
            }
            const double g = (double)h_y_gpu[(size_t)r * nb + b];
            const double rf = (double)ref;
            const double err = std::fabs(g - rf);
            if (err > max_abs_err) max_abs_err = err;
            dot += g * rf;
            norm_ref += rf * rf;
            norm_gpu += g * g;
          }
        }
        const double cos_sim = dot / (std::sqrt(norm_ref) * std::sqrt(norm_gpu) + 1e-12);
        std::printf("  fp8(%u,%u,%u ps=%d acc=%d rep=%d): max_abs_err=%.6e cos=%.9f\n", rows,
                    cols, nb, (int)preshuffled, (int)accum, (int)repeat_same_stream, max_abs_err,
                    cos_sim);
        assert(max_abs_err <= 2e-3);
        assert(cos_sim > 0.999999);

        (void)hipFree(d_w);
        if (d_w_ps) (void)hipFree(d_w_ps);
        (void)hipFree(d_sw);
        (void)hipFree(d_x);
        (void)hipFree(d_sx);
        (void)hipFree(d_y);
      };

      // B1 prefill large-N checks (Full and tail N, row-major and preshuffled).
      run_fp8_case(5120u, 1536u, 256u, false, false, false);
      run_fp8_case(5120u, 1536u, 256u, true, false, false);
      run_fp8_case(5120u, 1536u, 512u, true, false, false);
      run_fp8_case(5120u, 1536u, 260u, false, false, false);
      run_fp8_case(5120u, 1536u, 260u, true, false, false);

      // B2 narrow decode + split-K (accum=false and accum=true + consecutive counter reset).
      run_fp8_case(5120u, 1152u, 1u, false, false, false);
      run_fp8_case(5120u, 1152u, 6u, false, true, false);
      run_fp8_case(1024u, 1152u, 1u, false, false, true);
      run_fp8_case(1024u, 1152u, 6u, false, true, true);
      run_fp8_case(1024u, 1152u, 6u, true, true, true);
      run_fp8_case(1536u, 1152u, 4u, false, true, true);
      run_fp8_case(1024u, 1536u, 5u, false, true, true);

      // B2 grouped multi-job narrow + split-K + counter reset check.
      for (int ps_mode = 0; ps_mode <= 1; ++ps_mode) {
        const bool preshuffled = (ps_mode != 0);
        const uint32_t jrows[2] = {512u, 512u};
        const uint32_t cols = 1152u, nb = 4u, total = jrows[0] + jrows[1];
        const uint32_t sc_cols = cols / 128u;
        std::vector<uint8_t> h_w0((size_t)jrows[0] * cols), h_w1((size_t)jrows[1] * cols);
        std::vector<uint8_t> h_sw0((size_t)(jrows[0] / 128u) * sc_cols),
            h_sw1((size_t)(jrows[1] / 128u) * sc_cols);
        std::vector<uint8_t> h_x((size_t)nb * cols);
        std::vector<float> h_sx((size_t)nb * sc_cols);
        std::vector<float> h_y_gpu((size_t)total * nb, 0.0f);
        for (size_t i = 0; i < h_w0.size(); ++i) h_w0[i] = make_e4m3(i + 31u);
        for (size_t i = 0; i < h_w1.size(); ++i) h_w1[i] = make_e4m3(i + 99991u);
        for (size_t i = 0; i < h_sw0.size(); ++i) h_sw0[i] = make_ue8m0(i + 1u);
        for (size_t i = 0; i < h_sw1.size(); ++i) h_sw1[i] = make_ue8m0(i + 7u);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = make_e4m3(i + 500009u);
        for (uint32_t b = 0; b < nb; ++b)
          for (uint32_t kb = 0; kb < sc_cols; ++kb)
            h_sx[(size_t)b * sc_cols + kb] = 0.5f * (float)(1u + ((b + kb) % 3u));

        uint8_t *d_w0 = nullptr, *d_w1 = nullptr, *d_ps0 = nullptr, *d_ps1 = nullptr;
        uint8_t *d_sw0 = nullptr, *d_sw1 = nullptr, *d_x = nullptr;
        float *d_sx = nullptr, *d_y = nullptr;
        assert(hipMalloc(&d_w0, h_w0.size()) == hipSuccess);
        assert(hipMalloc(&d_w1, h_w1.size()) == hipSuccess);
        assert(hipMalloc(&d_sw0, h_sw0.size()) == hipSuccess);
        assert(hipMalloc(&d_sw1, h_sw1.size()) == hipSuccess);
        assert(hipMalloc(&d_x, h_x.size()) == hipSuccess);
        assert(hipMalloc(&d_sx, h_sx.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_y, h_y_gpu.size() * sizeof(float)) == hipSuccess);
        assert(hipMemcpy(d_w0, h_w0.data(), h_w0.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sw0, h_sw0.data(), h_sw0.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sw1, h_sw1.data(), h_sw1.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_x, h_x.data(), h_x.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sx, h_sx.data(), h_sx.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemset(d_y, 0, h_y_gpu.size() * sizeof(float)) == hipSuccess);
        if (preshuffled) {
          assert(hipMalloc(&d_ps0, h_w0.size()) == hipSuccess);
          assert(hipMalloc(&d_ps1, h_w1.size()) == hipSuccess);
          aff::preshuffle_fp8_hip(d_w0, d_ps0, jrows[0], cols, nullptr);
          aff::preshuffle_fp8_hip(d_w1, d_ps1, jrows[1], cols, nullptr);
        }

        aff::BatchGemmJob jobs[2] = {
            {preshuffled ? d_ps0 : d_w0, d_sw0, d_y, jrows[0], 0u, 0u},
            {preshuffled ? d_ps1 : d_w1, d_sw1, d_y + (size_t)jrows[0] * nb, jrows[1], 0u, 0u},
        };
        assert(aff::batch_gemm_fp8_multi_hip(jobs, 2u, d_x, d_sx, cols, nb, 0u, 0u, nullptr,
                                             preshuffled));
        assert(aff::batch_gemm_fp8_multi_hip(jobs, 2u, d_x, d_sx, cols, nb, 0u, 0u, nullptr,
                                             preshuffled));
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipMemcpy(h_y_gpu.data(), d_y, h_y_gpu.size() * sizeof(float),
                         hipMemcpyDeviceToHost) == hipSuccess);

        double max_abs_err = 0.0;
        for (uint32_t ji = 0; ji < 2u; ++ji) {
          const auto& hw = (ji == 0u) ? h_w0 : h_w1;
          const auto& hsw = (ji == 0u) ? h_sw0 : h_sw1;
          const size_t y_off = (ji == 0u) ? 0u : (size_t)jrows[0] * nb;
          for (uint32_t r = 0; r < jrows[ji]; ++r) {
            const uint32_t sr = r >> 7;
            for (uint32_t b = 0; b < nb; ++b) {
              float ref = 0.0f;
              for (uint32_t kb = 0; kb < sc_cols; ++kb) {
                float blk = 0.0f;
                for (uint32_t k = 0; k < 128u; ++k) {
                  blk += e4m3_to_f32_cpu(hw[(size_t)r * cols + kb * 128u + k]) *
                         e4m3_to_f32_cpu(h_x[(size_t)b * cols + kb * 128u + k]);
                }
                ref += blk * (ue8m0_to_f32_cpu(hsw[(size_t)sr * sc_cols + kb]) *
                              h_sx[(size_t)b * sc_cols + kb]);
              }
              const double err = std::fabs((double)h_y_gpu[y_off + (size_t)r * nb + b] - (double)ref);
              if (err > max_abs_err) max_abs_err = err;
            }
          }
        }
        std::printf("  fp8_multi(512+512, 1152, 4, ps=%d): max_abs_err=%.6e\n", (int)preshuffled,
                    max_abs_err);
        assert(max_abs_err <= 2e-3);

        (void)hipFree(d_w0);
        (void)hipFree(d_w1);
        if (d_ps0) (void)hipFree(d_ps0);
        if (d_ps1) (void)hipFree(d_ps1);
        (void)hipFree(d_sw0);
        (void)hipFree(d_sw1);
        (void)hipFree(d_x);
        (void)hipFree(d_sx);
        (void)hipFree(d_y);
      }

      std::printf("PASS: FP8 prefill 4x2 (B1) + inline split-K parity (B2)\n");

      // Regression: contiguous-band multi-GEMM with jobs[1].y == nullptr (dense_gpu.hip pattern)
      // Covers (a) batch_gemm_fp8_multi_hip ksplit==1 (Layer 0 attn_qkv "hi" shape: 1536+576, 5120, 16)
      // and (b) batch_gemm_fp8_multi_hip ksplit>1 (256+256, 5120, 16) with inline split-K fence.
      auto run_fp8_multi_null_band = [&](uint32_t r0, uint32_t r1, uint32_t cols, uint32_t nb,
                                         bool preshuffled) {
        const uint32_t jrows[2] = {r0, r1};
        const uint32_t total = r0 + r1;
        const uint32_t sc_cols = cols / 128u;
        std::vector<uint8_t> h_w0((size_t)r0 * cols), h_w1((size_t)r1 * cols);
        std::vector<uint8_t> h_sw0((size_t)((r0 + 127u) / 128u) * sc_cols),
            h_sw1((size_t)((r1 + 127u) / 128u) * sc_cols);
        std::vector<uint8_t> h_x((size_t)nb * cols);
        std::vector<float> h_sx((size_t)nb * sc_cols);
        std::vector<float> h_y_gpu((size_t)total * nb, 0.0f);

        for (size_t i = 0; i < h_w0.size(); ++i) h_w0[i] = make_e4m3(i + 41u);
        for (size_t i = 0; i < h_w1.size(); ++i) h_w1[i] = make_e4m3(i + 131071u);
        for (size_t i = 0; i < h_sw0.size(); ++i) h_sw0[i] = make_ue8m0(i + 3u);
        for (size_t i = 0; i < h_sw1.size(); ++i) h_sw1[i] = make_ue8m0(i + 11u);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = make_e4m3(i + 700001u);
        for (uint32_t b = 0; b < nb; ++b)
          for (uint32_t kb = 0; kb < sc_cols; ++kb)
            h_sx[(size_t)b * sc_cols + kb] = 0.5f * (float)(1u + ((b * 3u + kb) % 3u));

        uint8_t *d_w0 = nullptr, *d_w1 = nullptr, *d_ps0 = nullptr, *d_ps1 = nullptr;
        uint8_t *d_sw0 = nullptr, *d_sw1 = nullptr, *d_x = nullptr;
        float *d_sx = nullptr, *d_y = nullptr;
        assert(hipMalloc(&d_w0, h_w0.size()) == hipSuccess);
        assert(hipMalloc(&d_w1, h_w1.size()) == hipSuccess);
        assert(hipMalloc(&d_sw0, h_sw0.size()) == hipSuccess);
        assert(hipMalloc(&d_sw1, h_sw1.size()) == hipSuccess);
        assert(hipMalloc(&d_x, h_x.size()) == hipSuccess);
        assert(hipMalloc(&d_sx, h_sx.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_y, h_y_gpu.size() * sizeof(float)) == hipSuccess);
        assert(hipMemcpy(d_w0, h_w0.data(), h_w0.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sw0, h_sw0.data(), h_sw0.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sw1, h_sw1.data(), h_sw1.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_x, h_x.data(), h_x.size(), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sx, h_sx.data(), h_sx.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemset(d_y, 0, h_y_gpu.size() * sizeof(float)) == hipSuccess);
        if (preshuffled) {
          assert(hipMalloc(&d_ps0, h_w0.size()) == hipSuccess);
          assert(hipMalloc(&d_ps1, h_w1.size()) == hipSuccess);
          aff::preshuffle_fp8_hip(d_w0, d_ps0, r0, cols, nullptr);
          aff::preshuffle_fp8_hip(d_w1, d_ps1, r1, cols, nullptr);
        }

        aff::BatchGemmJob jobs[2] = {
            {preshuffled ? d_ps0 : d_w0, d_sw0, d_y, r0, 0u, 0u},
            {preshuffled ? d_ps1 : d_w1, d_sw1, nullptr, r1, 0u, 0u},
        };
        assert(aff::batch_gemm_fp8_multi_hip(jobs, 2u, d_x, d_sx, cols, nb, 0u, 0u, nullptr,
                                             preshuffled));
        assert(hipGetLastError() == hipSuccess);
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipMemcpy(h_y_gpu.data(), d_y, h_y_gpu.size() * sizeof(float),
                         hipMemcpyDeviceToHost) == hipSuccess);

        double max_abs_err = 0.0;
        for (uint32_t ji = 0; ji < 2u; ++ji) {
          const auto& hw = (ji == 0u) ? h_w0 : h_w1;
          const auto& hsw = (ji == 0u) ? h_sw0 : h_sw1;
          const size_t y_off = (ji == 0u) ? 0u : (size_t)r0 * nb;
          for (uint32_t r = 0; r < jrows[ji]; ++r) {
            const uint32_t sr = r >> 7;
            for (uint32_t b = 0; b < nb; ++b) {
              float ref = 0.0f;
              for (uint32_t kb = 0; kb < sc_cols; ++kb) {
                float blk = 0.0f;
                for (uint32_t k = 0; k < 128u; ++k) {
                  blk += e4m3_to_f32_cpu(hw[(size_t)r * cols + kb * 128u + k]) *
                         e4m3_to_f32_cpu(h_x[(size_t)b * cols + kb * 128u + k]);
                }
                ref += blk * (ue8m0_to_f32_cpu(hsw[(size_t)sr * sc_cols + kb]) *
                              h_sx[(size_t)b * sc_cols + kb]);
              }
              const double err =
                  std::fabs((double)h_y_gpu[y_off + (size_t)r * nb + b] - (double)ref);
              if (err > max_abs_err) max_abs_err = err;
            }
          }
        }
        std::printf("  fp8_multi_null_band(%u+%u, %u, %u, ps=%d): max_abs_err=%.6e\n", r0, r1,
                    cols, nb, (int)preshuffled, max_abs_err);
        assert(max_abs_err <= 2e-3);

        (void)hipFree(d_w0);
        (void)hipFree(d_w1);
        if (d_ps0) (void)hipFree(d_ps0);
        if (d_ps1) (void)hipFree(d_ps1);
        (void)hipFree(d_sw0);
        (void)hipFree(d_sw1);
        (void)hipFree(d_x);
        (void)hipFree(d_sx);
        (void)hipFree(d_y);
      };

      for (int ps_mode = 0; ps_mode <= 1; ++ps_mode) {
        const bool ps = (ps_mode != 0);
        run_fp8_multi_null_band(1536u, 576u, 5120u, 16u, ps); // ksplit == 1
        run_fp8_multi_null_band(256u, 256u, 5120u, 16u, ps);  // ksplit > 1
      }

      // (c) batch_gemm_multi_hip (BF16, non-inline split-K, ksplit == 1, jobs[1].y == nullptr).
      {
        const uint32_t jrows[2] = {256u, 128u};
        const uint32_t cols = 256u, nb = 16u, total = jrows[0] + jrows[1];
        std::vector<uint16_t> h_w0((size_t)jrows[0] * cols), h_w1((size_t)jrows[1] * cols);
        std::vector<uint16_t> h_x((size_t)cols * nb); // dim-major [cols][nb]
        std::vector<float> h_y_gpu((size_t)total * nb, 0.0f);
        for (size_t i = 0; i < h_w0.size(); ++i)
          h_w0[i] = f32_to_bf16_cpu(0.125f * (float)((int)(i % 13u) - 6));
        for (size_t i = 0; i < h_w1.size(); ++i)
          h_w1[i] = f32_to_bf16_cpu(0.125f * (float)((int)((i * 3u) % 11u) - 5));
        for (size_t i = 0; i < h_x.size(); ++i)
          h_x[i] = f32_to_bf16_cpu(0.25f * (float)((int)((i * 7u) % 9u) - 4));

        uint16_t *d_w0 = nullptr, *d_w1 = nullptr, *d_x = nullptr;
        float* d_y = nullptr;
        assert(hipMalloc(&d_w0, h_w0.size() * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_w1, h_w1.size() * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_x, h_x.size() * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_y, h_y_gpu.size() * sizeof(float)) == hipSuccess);
        assert(hipMemcpy(d_w0, h_w0.data(), h_w0.size() * sizeof(uint16_t),
                         hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_w1, h_w1.data(), h_w1.size() * sizeof(uint16_t),
                         hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t),
                         hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemset(d_y, 0, h_y_gpu.size() * sizeof(float)) == hipSuccess);

        aff::BatchGemmJob jobs[2] = {
            {d_w0, nullptr, d_y, jrows[0], 0u, 0u},
            {d_w1, nullptr, nullptr, jrows[1], 0u, 0u},
        };
        assert(aff::batch_gemm_multi_hip(AFF_BF16, jobs, 2u, d_x, cols, nb, true, nullptr));
        assert(hipGetLastError() == hipSuccess);
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipMemcpy(h_y_gpu.data(), d_y, h_y_gpu.size() * sizeof(float),
                         hipMemcpyDeviceToHost) == hipSuccess);

        double max_abs_err = 0.0;
        for (uint32_t ji = 0; ji < 2u; ++ji) {
          const auto& hw = (ji == 0u) ? h_w0 : h_w1;
          const size_t y_off = (ji == 0u) ? 0u : (size_t)jrows[0] * nb;
          for (uint32_t r = 0; r < jrows[ji]; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
              float ref = 0.0f;
              for (uint32_t c = 0; c < cols; ++c) {
                ref += bf16_to_f32_cpu(hw[(size_t)r * cols + c]) *
                       bf16_to_f32_cpu(h_x[(size_t)c * nb + b]);
              }
              const double err =
                  std::fabs((double)h_y_gpu[y_off + (size_t)r * nb + b] - (double)ref);
              if (err > max_abs_err) max_abs_err = err;
            }
          }
        }
        std::printf("  bf16_multi_null_band(256+128, 256, 16): max_abs_err=%.6e\n", max_abs_err);
        assert(max_abs_err <= 2e-3);

        (void)hipFree(d_w0);
        (void)hipFree(d_w1);
        (void)hipFree(d_x);
        (void)hipFree(d_y);
      }

      std::printf("PASS: Multi-GEMM contiguous null-band regressions\n");
  }

  // Test 7: Live-only tp_ar_batch_hc_expand parity vs unfused tp_all_reduce + batch_hc_expand_hip
  {
    int ndev = 0, can01 = 0, can10 = 0;
    if (hipGetDeviceCount(&ndev) == hipSuccess && ndev >= 1) {
      const bool p2p = ndev >= 2 &&
                       hipDeviceCanAccessPeer(&can01, 0, 1) == hipSuccess && can01 &&
                       hipDeviceCanAccessPeer(&can10, 1, 0) == hipSuccess && can10;
      const int devs[2] = {0, p2p ? 1 : 0};
      const uint32_t E = 256u, nb = 16u, max_nh = 8u;
      const size_t max_blk = (size_t)E * nb;
      aff::TpContext ctx;
      std::string err;
      assert(aff::tp_init(&ctx, max_blk, &err, nullptr, 2, devs));

      // Also verify Split-K reserve within <= 4 MiB/card succeeds on rank 0 streams.
      assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
      assert(aff::batch_splitk_reserve_hip(524224u, ctx.stream[0]));

      struct FuseCase { uint32_t live; uint32_t nh; bool ctl; bool tap; uint32_t b_lo; uint32_t keep; };
      const FuseCase fcases[] = {
          {1u, 8u, true, false, 0u, 0u},
          {4u, 8u, true, true, 1u, 2u},
          {5u, 8u, true, true, 1u, 3u},
          {6u, 8u, true, true, 0u, 6u},
          {16u, 4u, true, true, 2u, 8u},
          {6u, 8u, false, false, 0u, 0u},
      };

      const size_t hc_elems = (size_t)max_nh * E * nb;
      const size_t comb_elems = (size_t)max_nh * max_nh * nb;
      const size_t post_elems = (size_t)max_nh * nb;
      const size_t tap_elems = (size_t)nb * E;

      uint16_t *d_hc[2] = {}, *d_out_ref[2] = {}, *d_out_fuse[2] = {};
      float *d_blk_ref[2] = {}, *d_blk_fuse[2] = {}, *d_post[2] = {}, *d_comb[2] = {},
            *d_tap_ref[2] = {}, *d_tap_fuse[2] = {};
      float *d_pre_in[2] = {}, *d_cur_ref[2] = {}, *d_cur_fuse[2] = {},
            *d_part_ref[2] = {}, *d_part_fuse[2] = {};
      float *d_mix[2] = {}, *d_scale[2] = {}, *d_base[2] = {}, *d_nw[2] = {};
      float *d_pre_ref[2] = {}, *d_pre_fuse[2] = {}, *d_post_ref[2] = {}, *d_post_fuse[2] = {},
            *d_comb_ref[2] = {}, *d_comb_fuse[2] = {}, *d_norm_ref[2] = {}, *d_norm_fuse[2] = {};
      float *d_qs_ref[2] = {}, *d_qs_fuse[2] = {};
      uint8_t *d_q8_ref[2] = {}, *d_q8_fuse[2] = {};
      float *d_hcur_ref[2] = {}, *d_hpart_ref[2] = {}, *d_hnorm_ref[2] = {}, *d_hnorm_fuse[2] = {},
            *d_hnorm_tm_ref[2] = {}, *d_hnorm_tm_fuse[2] = {};
      const size_t mix_elems = (size_t)(2u * max_nh + max_nh * max_nh) * nb;
      const size_t base_elems = (size_t)(2u * max_nh + max_nh * max_nh);
      const size_t part_elems = (size_t)2u * kHcnChunks * nb;
      for (int r = 0; r < 2; ++r) {
        assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
        assert(hipMalloc(&d_hc[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_out_ref[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_out_fuse[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_blk_ref[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_blk_fuse[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_post[r], post_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_comb[r], comb_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_tap_ref[r], tap_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_tap_fuse[r], tap_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_pre_in[r], post_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_cur_ref[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_cur_fuse[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_part_ref[r], part_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_part_fuse[r], part_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_mix[r], mix_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_scale[r], 3u * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_base[r], base_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_nw[r], E * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_pre_ref[r], post_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_pre_fuse[r], post_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_post_ref[r], post_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_post_fuse[r], post_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_comb_ref[r], comb_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_comb_fuse[r], comb_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_norm_ref[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_norm_fuse[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_q8_ref[r], (size_t)nb * E) == hipSuccess);
        assert(hipMalloc(&d_q8_fuse[r], (size_t)nb * E) == hipSuccess);
        assert(hipMalloc(&d_qs_ref[r], (size_t)nb * (E / 128u) * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_qs_fuse[r], (size_t)nb * (E / 128u) * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_hcur_ref[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_hpart_ref[r], part_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_hnorm_ref[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_hnorm_fuse[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_hnorm_tm_ref[r], max_blk * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_hnorm_tm_fuse[r], max_blk * sizeof(float)) == hipSuccess);
      }

      const char* prev_v41 = std::getenv("AFF_V41_HC_FUSED");
      std::string prev_v41_val = prev_v41 ? prev_v41 : "";
      const char* prev_bf16 = std::getenv("AFF_AR_HC_BF16");
      std::string prev_bf16_val = prev_bf16 ? prev_bf16 : "";
      setenv("AFF_V41_HC_FUSED", "1", 1);
      setenv("AFF_AR_HC_BF16", "0", 1);

      for (const FuseCase& fc : fcases) {
        const size_t nh_hc = (size_t)fc.nh * E * nb;
        const size_t nh_mix = (size_t)(2u * fc.nh + fc.nh * fc.nh) * nb;
        std::vector<uint16_t> h_hc(nh_hc), h_poison(nh_hc, 0x7FC0u);
        std::vector<float> h_blk0(max_blk), h_blk1(max_blk), h_post((size_t)fc.nh * nb),
            h_comb((size_t)fc.nh * fc.nh * nb), h_pre_in((size_t)fc.nh * nb),
            h_mix(nh_mix), h_scale{0.7f, 0.8f, 0.9f}, h_base(2u * fc.nh + fc.nh * fc.nh), h_nw(E);
        for (size_t i = 0; i < nh_hc; ++i)
          h_hc[i] = f32_to_bf16_cpu(0.05f * (float)((int)(i % 37u) - 18));
        for (uint32_t d = 0; d < E; ++d) {
          for (uint32_t b = 0; b < nb; ++b) {
            const float p0 = std::sin((float)(d * nb + b) * 0.03f);
            const float p1 = std::cos((float)(d * nb + b) * 0.05f);
            h_blk0[(size_t)d * nb + b] = (b < fc.live) ? p0 : 123.0f;
            h_blk1[(size_t)d * nb + b] = (b < fc.live) ? p1 : -456.0f;
          }
          h_nw[d] = 0.85f + 0.3f * std::sin((float)d * 0.07f);
        }
        for (size_t i = 0; i < h_post.size(); ++i) {
          h_post[i] = 0.25f + 0.05f * (float)(i % 9u);
          h_pre_in[i] = 0.15f + 0.07f * (float)((i * 3u) % 11u);
        }
        for (size_t i = 0; i < h_comb.size(); ++i)
          h_comb[i] = 0.02f * (float)((int)(i % 13u) - 6);
        for (size_t i = 0; i < h_mix.size(); ++i)
          h_mix[i] = std::sin((float)i * 0.09f) * 0.5f;
        for (size_t i = 0; i < h_base.size(); ++i)
          h_base[i] = 0.1f * (float)((int)(i % 5u) - 2);

        for (int r = 0; r < 2; ++r) {
          assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
          const auto& hb = (r == 0) ? h_blk0 : h_blk1;
          assert(hipMemcpy(d_hc[r], h_hc.data(), nh_hc * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_out_ref[r], h_hc.data(), nh_hc * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
          const uint16_t* const fuse_init = fc.ctl ? h_poison.data() : h_hc.data();
          assert(hipMemcpy(d_out_fuse[r], fuse_init, nh_hc * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_blk_ref[r], hb.data(), max_blk * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_blk_fuse[r], hb.data(), max_blk * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_post[r], h_post.data(), h_post.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_comb[r], h_comb.data(), h_comb.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemset(d_tap_ref[r], 0, tap_elems * sizeof(float)) == hipSuccess);
          assert(hipMemset(d_tap_fuse[r], 0, tap_elems * sizeof(float)) == hipSuccess);
          assert(hipMemcpy(d_pre_in[r], h_pre_in.data(), h_pre_in.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_mix[r], h_mix.data(), h_mix.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_scale[r], h_scale.data(), h_scale.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_base[r], h_base.data(), h_base.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemcpy(d_nw[r], h_nw.data(), h_nw.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
          assert(hipMemset(d_part_ref[r], 0, part_elems * sizeof(float)) == hipSuccess);
          assert(hipMemset(d_part_fuse[r], 0, part_elems * sizeof(float)) == hipSuccess);
          assert(hipMemset(d_hpart_ref[r], 0, part_elems * sizeof(float)) == hipSuccess);
        }

        // Reference: standalone exact tp_all_reduce + batch_hc_expand_hip / add
        aff::tp_all_reduce(ctx, d_blk_ref, d_blk_ref, max_blk, aff::TpReduce::Exact);
        for (int r = 0; r < 2; ++r) {
          assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
          if (fc.ctl) {
            aff::batch_hc_expand_hip(d_out_ref[r], d_blk_ref[r], d_hc[r], d_post[r], d_comb[r], E,
                                     fc.nh, nb, /*zb=*/1, ctx.stream[r],
                                     fc.tap ? d_tap_ref[r] : nullptr, fc.b_lo, fc.keep, 0u, nb, E, 0u);
          } else {
            aff::batch_hc_add_bf16_hip(d_out_ref[r], d_blk_ref[r], max_blk, /*zb=*/1, ctx.stream[r]);
          }
        }
        aff::tp_sync(ctx);

        // Fused live-only AR + HC expand/add (+ R4 HasPreCollapse when fc.ctl)
        uint16_t* const out_f[aff::kTpMaxRanks] = {d_out_fuse[0], d_out_fuse[1]};
        float* const blk_f[aff::kTpMaxRanks] = {d_blk_fuse[0], d_blk_fuse[1]};
        const uint16_t* const hc_f[aff::kTpMaxRanks] = {d_hc[0], d_hc[1]};
        const float* const post_f[aff::kTpMaxRanks] = {d_post[0], d_post[1]};
        const float* const comb_f[aff::kTpMaxRanks] = {d_comb[0], d_comb[1]};
        float* const tap_f[aff::kTpMaxRanks] = {fc.tap ? d_tap_fuse[0] : nullptr,
                                                fc.tap ? d_tap_fuse[1] : nullptr};
        const float* const pre_f[aff::kTpMaxRanks] = {fc.ctl ? d_pre_in[0] : nullptr,
                                                      fc.ctl ? d_pre_in[1] : nullptr};
        float* const cur_f[aff::kTpMaxRanks] = {fc.ctl ? d_cur_fuse[0] : nullptr,
                                                fc.ctl ? d_cur_fuse[1] : nullptr};
        float* const part_f[aff::kTpMaxRanks] = {fc.ctl ? d_part_fuse[0] : nullptr,
                                                 fc.ctl ? d_part_fuse[1] : nullptr};
        uint32_t npart = 0u;
        assert(aff::tp_ar_batch_hc_expand(ctx, out_f, blk_f, hc_f, post_f, comb_f, E, fc.nh, nb,
                                          fc.live, fc.ctl, /*zb=*/1, fc.tap ? tap_f : nullptr,
                                          fc.b_lo, fc.keep, 0u, nb, E, 0u,
                                          fc.ctl ? pre_f : nullptr, fc.ctl ? cur_f : nullptr,
                                          fc.ctl ? part_f : nullptr, &npart));
        if (fc.ctl) {
          assert(npart > 0u && npart <= aff::kHcnChunks);
          for (int r = 0; r < 2; ++r) {
            assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
            // Reference V4.1 collapse+sq+norm (hcn_v41_collapse_sq_kernel + hcn_norm_v41_kernel)
            aff::batch_hc_fused_narrow_hip(d_out_fuse[r], d_mix[r], d_scale[r], d_base[r], d_nw[r],
                                           d_pre_ref[r], d_post_ref[r], d_comb_ref[r], d_cur_ref[r],
                                           d_norm_ref[r], d_part_ref[r], d_q8_ref[r], d_qs_ref[r],
                                           E, fc.nh, nb, 20u, 1e-6f, 1e-6f, 1, ctx.stream[r],
                                           d_pre_in[r]);
            aff::batch_hc_head_narrow_hip(d_out_fuse[r], nullptr, nullptr, nullptr, d_nw[r],
                                          d_hcur_ref[r], d_hnorm_ref[r], d_hnorm_tm_ref[r],
                                          d_hpart_ref[r], E, fc.nh, nb, 1e-6f, 1e-6f, ctx.stream[r],
                                          d_pre_in[r]);
            // Fused R4 norm-only consumers
            aff::batch_hc_norm_v41_only_hip(d_cur_fuse[r], d_mix[r], d_scale[r], d_base[r], d_nw[r],
                                            d_pre_fuse[r], d_post_fuse[r], d_comb_fuse[r],
                                            d_norm_fuse[r], d_part_fuse[r], d_q8_fuse[r],
                                            d_qs_fuse[r], E, fc.nh, nb, npart, 20u, 1e-6f, 1e-6f,
                                            ctx.stream[r]);
            aff::batch_hc_head_norm_only_hip(d_cur_fuse[r], d_nw[r], d_hnorm_fuse[r],
                                             d_hnorm_tm_fuse[r], d_part_fuse[r], E, nb, npart,
                                             1e-6f, ctx.stream[r]);
          }
        } else {
          assert(npart == 0u);
        }
        aff::tp_sync(ctx);
        aff::tp_check(ctx);

        for (int r = 0; r < 2; ++r) {
          assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
          std::vector<uint16_t> href(nh_hc), hfuse(nh_hc);
          std::vector<float> bzero(max_blk), tref(tap_elems), tfuse(tap_elems);
          assert(hipMemcpy(href.data(), d_out_ref[r], nh_hc * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(hfuse.data(), d_out_fuse[r], nh_hc * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(bzero.data(), d_blk_fuse[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
          for (float v : bzero) assert(v == 0.0f);
          if (fc.ctl) {
            for (uint32_t h = 0; h < fc.nh; ++h)
              for (uint32_t d = 0; d < E; ++d) {
                for (uint32_t b = 0; b < fc.live; ++b)
                  assert(href[((size_t)h * E + d) * nb + b] == hfuse[((size_t)h * E + d) * nb + b]);
                for (uint32_t b = fc.live; b < nb; ++b)
                  assert(hfuse[((size_t)h * E + d) * nb + b] == 0u);
              }
          } else {
            for (uint32_t d = 0; d < E; ++d) {
              for (uint32_t b = 0; b < fc.live; ++b)
                assert(href[(size_t)d * nb + b] == hfuse[(size_t)d * nb + b]);
              for (uint32_t b = fc.live; b < nb; ++b)
                assert(hfuse[(size_t)d * nb + b] == 0u);
            }
          }
          if (fc.tap) {
            assert(hipMemcpy(tref.data(), d_tap_ref[r], tap_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(tfuse.data(), d_tap_fuse[r], tap_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(std::memcmp(tref.data(), tfuse.data(), fc.keep * E * sizeof(float)) == 0);
          }
          if (fc.ctl) {
            std::vector<float> cr(max_blk), cf(max_blk), nr(max_blk), nf(max_blk),
                pr((size_t)fc.nh * nb), pf((size_t)fc.nh * nb), por((size_t)fc.nh * nb),
                pof((size_t)fc.nh * nb), cbr((size_t)fc.nh * fc.nh * nb),
                cbf((size_t)fc.nh * fc.nh * nb), qsr((size_t)nb * (E / 128u)),
                qsf((size_t)nb * (E / 128u)), hnr(max_blk), hnf(max_blk), htmr(max_blk),
                htmf(max_blk);
            std::vector<uint8_t> q8r((size_t)nb * E), q8f((size_t)nb * E);
            assert(hipMemcpy(cr.data(), d_cur_ref[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(cf.data(), d_cur_fuse[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(nr.data(), d_norm_ref[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(nf.data(), d_norm_fuse[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(pr.data(), d_pre_ref[r], pr.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(pf.data(), d_pre_fuse[r], pf.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(por.data(), d_post_ref[r], por.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(pof.data(), d_post_fuse[r], pof.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(cbr.data(), d_comb_ref[r], cbr.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(cbf.data(), d_comb_fuse[r], cbf.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(q8r.data(), d_q8_ref[r], q8r.size(), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(q8f.data(), d_q8_fuse[r], q8f.size(), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(qsr.data(), d_qs_ref[r], qsr.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(qsf.data(), d_qs_fuse[r], qsf.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(hnr.data(), d_hnorm_ref[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(hnf.data(), d_hnorm_fuse[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(htmr.data(), d_hnorm_tm_ref[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(htmf.data(), d_hnorm_tm_fuse[r], max_blk * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

            assert(std::memcmp(cr.data(), cf.data(), max_blk * sizeof(float)) == 0);
            for (size_t i = 0; i < max_blk; ++i) {
              assert(std::fabs(nr[i] - nf[i]) <= 1e-6f);
              assert(std::fabs(hnr[i] - hnf[i]) <= 1e-6f);
              assert(std::fabs(htmr[i] - htmf[i]) <= 1e-6f);
            }
            for (size_t i = 0; i < pr.size(); ++i) {
              assert(std::fabs(pr[i] - pf[i]) <= 1e-6f);
              assert(std::fabs(por[i] - pof[i]) <= 1e-6f);
            }
            for (size_t i = 0; i < cbr.size(); ++i)
              assert(std::fabs(cbr[i] - cbf[i]) <= 1e-6f);
            for (size_t i = 0; i < qsr.size(); ++i)
              assert(std::fabs(qsr[i] - qsf[i]) <= 1e-6f);
            for (size_t i = 0; i < q8r.size(); ++i)
              assert(std::abs((int)q8r[i] - (int)q8f[i]) <= 1);
          }
        }
        if (fc.ctl) {
          auto cmp_ranks = [&](const char* tag, float* const ptr[2], size_t nbytes) {
            std::vector<uint8_t> a(nbytes), b(nbytes);
            assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
            assert(hipMemcpy(a.data(), ptr[0], nbytes, hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipSetDevice(ctx.dev[1]) == hipSuccess);
            assert(hipMemcpy(b.data(), ptr[1], nbytes, hipMemcpyDeviceToHost) == hipSuccess);
            if (std::memcmp(a.data(), b.data(), nbytes) != 0) {
              const float* fa = reinterpret_cast<const float*>(a.data());
              const float* fb = reinterpret_cast<const float*>(b.data());
              const size_t nf = nbytes / sizeof(float);
              for (size_t k = 0; k < nf; ++k) {
                uint32_t ua = 0, ub = 0;
                std::memcpy(&ua, fa + k, 4);
                std::memcpy(&ub, fb + k, 4);
                if (ua != ub) {
                  std::fprintf(stderr,
                               "Test7 cmp_ranks FAIL %s live=%u nh=%u npart=%u idx=%zu: r0=%g(0x%08x) r1=%g(0x%08x)\n",
                               tag, fc.live, fc.nh, npart, k, fa[k], ua, fb[k], ub);
                  break;
                }
              }
              assert(false && "cmp_ranks mismatch");
            }
          };
          cmp_ranks("cur_fuse", d_cur_fuse, max_blk * sizeof(float));
          cmp_ranks("norm_fuse", d_norm_fuse, max_blk * sizeof(float));
          cmp_ranks("pre_fuse", d_pre_fuse, (size_t)fc.nh * nb * sizeof(float));
          cmp_ranks("post_fuse", d_post_fuse, (size_t)fc.nh * nb * sizeof(float));
          cmp_ranks("comb_fuse", d_comb_fuse, (size_t)fc.nh * fc.nh * nb * sizeof(float));
          cmp_ranks("qs_fuse", d_qs_fuse, (size_t)nb * (E / 128u) * sizeof(float));
          cmp_ranks("hnorm_fuse", d_hnorm_fuse, max_blk * sizeof(float));
          cmp_ranks("hnorm_tm_fuse", d_hnorm_tm_fuse, max_blk * sizeof(float));
          std::vector<uint8_t> q0((size_t)nb * E), q1((size_t)nb * E);
          assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
          assert(hipMemcpy(q0.data(), d_q8_fuse[0], q0.size(), hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipSetDevice(ctx.dev[1]) == hipSuccess);
          assert(hipMemcpy(q1.data(), d_q8_fuse[1], q1.size(), hipMemcpyDeviceToHost) == hipSuccess);
          assert(std::memcmp(q0.data(), q1.data(), q0.size()) == 0);
        }
      }

      if (prev_v41) setenv("AFF_V41_HC_FUSED", prev_v41_val.c_str(), 1);
      else unsetenv("AFF_V41_HC_FUSED");
      if (prev_bf16) setenv("AFF_AR_HC_BF16", prev_bf16_val.c_str(), 1);
      else unsetenv("AFF_AR_HC_BF16");

      for (int r = 0; r < 2; ++r) {
        assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
        for (void* p : {(void*)d_hc[r], (void*)d_out_ref[r], (void*)d_out_fuse[r],
                        (void*)d_blk_ref[r], (void*)d_blk_fuse[r], (void*)d_post[r],
                        (void*)d_comb[r], (void*)d_tap_ref[r], (void*)d_tap_fuse[r],
                        (void*)d_pre_in[r], (void*)d_cur_ref[r], (void*)d_cur_fuse[r],
                        (void*)d_part_ref[r], (void*)d_part_fuse[r], (void*)d_mix[r],
                        (void*)d_scale[r], (void*)d_base[r], (void*)d_nw[r],
                        (void*)d_pre_ref[r], (void*)d_pre_fuse[r], (void*)d_post_ref[r],
                        (void*)d_post_fuse[r], (void*)d_comb_ref[r], (void*)d_comb_fuse[r],
                        (void*)d_norm_ref[r], (void*)d_norm_fuse[r], (void*)d_q8_ref[r],
                        (void*)d_q8_fuse[r], (void*)d_qs_ref[r], (void*)d_qs_fuse[r],
                        (void*)d_hcur_ref[r], (void*)d_hpart_ref[r], (void*)d_hnorm_ref[r],
                        (void*)d_hnorm_fuse[r], (void*)d_hnorm_tm_ref[r], (void*)d_hnorm_tm_fuse[r]})
          (void)hipFree(p);
      }
      aff::batch_splitk_release_hip(ctx.stream[0]);
      aff::tp_free(&ctx);
      assert(hipSetDevice(0) == hipSuccess);
      std::printf("PASS: tp_ar_batch_hc_expand live-only parity\n");
    }
  }

  // Test 8: Exhaustive 65,536-BF16-value parity for HW vs SW o_fp8_qdq_wave32 (AFF_HW_OQDQ=1 vs =0)
  {
    const char* prev_hw = std::getenv("AFF_HW_OQDQ");
    std::string prev_hw_val = prev_hw ? prev_hw : "";

    // Pass A: all 65,536 BF16 values packed in 2048 Wave32 blocks (nb=1).
    {
      const uint32_t nb32 = 2048u;
      std::vector<uint16_t> h_in(65536u), h_hw(65536u), h_sw(65536u);
      for (uint32_t i = 0; i < 65536u; ++i) h_in[i] = (uint16_t)i;
      uint16_t* d_buf = nullptr;
      assert(hipMalloc(&d_buf, h_in.size() * sizeof(uint16_t)) == hipSuccess);

      setenv("AFF_HW_OQDQ", "0", 1);
      assert(hipMemcpy(d_buf, h_in.data(), h_in.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
      aff::batch_o_fp8_qdq_bf16_hip(d_buf, nb32, 1u, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(h_sw.data(), d_buf, h_sw.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);

      setenv("AFF_HW_OQDQ", "1", 1);
      assert(hipMemcpy(d_buf, h_in.data(), h_in.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
      aff::batch_o_fp8_qdq_bf16_hip(d_buf, nb32, 1u, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(h_hw.data(), d_buf, h_hw.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);

      for (uint32_t i = 0; i < 65536u; ++i) assert(h_hw[i] == h_sw[i]);
      (void)hipFree(d_buf);
    }

    // Pass B: every one of all 65,536 BF16 values tested in fixed-scale Wave32 context (lanes 1..31 = 1.0f),
    // exercising normal, subnormal (<2^-6), signed-zero, clamping (+-448), Inf, and NaN paths.
    {
      const uint32_t nb32 = 65536u;
      const size_t total = (size_t)nb32 * 32u;
      std::vector<uint16_t> h_in(total, f32_to_bf16_cpu(1.0f)), h_hw(total), h_sw(total);
      for (uint32_t v = 0; v < 65536u; ++v) h_in[(size_t)v * 32u] = (uint16_t)v;
      uint16_t* d_buf = nullptr;
      assert(hipMalloc(&d_buf, total * sizeof(uint16_t)) == hipSuccess);

      setenv("AFF_HW_OQDQ", "0", 1);
      assert(hipMemcpy(d_buf, h_in.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
      aff::batch_o_fp8_qdq_bf16_hip(d_buf, nb32, 1u, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(h_sw.data(), d_buf, total * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);

      setenv("AFF_HW_OQDQ", "1", 1);
      assert(hipMemcpy(d_buf, h_in.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
      aff::batch_o_fp8_qdq_bf16_hip(d_buf, nb32, 1u, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(h_hw.data(), d_buf, total * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);

      for (size_t i = 0; i < total; ++i) assert(h_hw[i] == h_sw[i]);
      (void)hipFree(d_buf);
    }

    if (prev_hw) setenv("AFF_HW_OQDQ", prev_hw_val.c_str(), 1);
    else unsetenv("AFF_HW_OQDQ");
    std::printf("PASS: Exhaustive 65,536-BF16 HW vs SW o_fp8_qdq_wave32 parity\n");
  }

  // Test 9: Direct token-major quant (batch_quant_tm_fp8_hip) + W8A8 GEMM & narrow RoPE parity
  {
    const uint32_t dim = 256u, rows = 128u;
    for (uint32_t nt : {1u, 6u, 32u}) {
      std::vector<float> h_src((size_t)nt * dim), h_y((size_t)rows * nt, 0.0f);
      std::vector<uint8_t> h_w((size_t)rows * dim, 0x38u), h_sw((rows / 128u) * (dim / 128u), 127u);
      for (size_t i = 0; i < h_src.size(); ++i)
        h_src[i] = std::sin((float)(i + nt) * 0.11f) * 2.0f;
      for (size_t i = 0; i < h_w.size(); ++i)
        h_w[i] = (uint8_t)((i % 7u) | ((i % 2u) ? 0x30u : 0xb0u));

      float *d_src = nullptr, *d_qs = nullptr, *d_y = nullptr;
      uint8_t *d_q8 = nullptr, *d_w = nullptr, *d_ps = nullptr, *d_sw = nullptr;
      assert(hipMalloc(&d_src, h_src.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_q8, h_src.size()) == hipSuccess);
      assert(hipMalloc(&d_qs, (size_t)nt * (dim / 128u) * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_w, h_w.size()) == hipSuccess);
      assert(hipMalloc(&d_ps, h_w.size()) == hipSuccess);
      assert(hipMalloc(&d_sw, h_sw.size()) == hipSuccess);
      assert(hipMalloc(&d_y, h_y.size() * sizeof(float)) == hipSuccess);

      assert(hipMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_sw, h_sw.data(), h_sw.size(), hipMemcpyHostToDevice) == hipSuccess);
      aff::preshuffle_fp8_hip(d_w, d_ps, rows, dim, nullptr);
      aff::batch_quant_tm_fp8_hip(d_src, d_q8, d_qs, dim, nt, nullptr);
      aff::batch_gemm_fp8_hip(d_ps, d_sw, d_q8, d_qs, d_y, rows, dim, nt, 0u, 0u, nullptr, true);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<uint8_t> g_q8(h_src.size());
      std::vector<float> g_qs((size_t)nt * (dim / 128u));
      assert(hipMemcpy(g_q8.data(), d_q8, g_q8.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(g_qs.data(), d_qs, g_qs.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

      double max_err = 0.0;
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nt; ++b) {
          float ref = 0.0f;
          for (uint32_t kb = 0; kb < dim / 128u; ++kb) {
            float blk = 0.0f;
            for (uint32_t k = 0; k < 128u; ++k) {
              blk += e4m3_to_f32_cpu(h_w[(size_t)r * dim + kb * 128u + k]) *
                     e4m3_to_f32_cpu(g_q8[(size_t)b * dim + kb * 128u + k]);
            }
            ref += blk * g_qs[(size_t)b * (dim / 128u) + kb];
          }
          max_err = std::max(max_err, std::fabs((double)h_y[(size_t)r * nt + b] - (double)ref));
        }
      }
      assert(max_err <= 2e-3);
      for (void* p : {(void*)d_src, (void*)d_q8, (void*)d_qs, (void*)d_w, (void*)d_ps, (void*)d_sw, (void*)d_y})
        (void)hipFree(p);
    }

    // Narrow RoPE specialization parity (nb = {1, 6, 16} vs wide nb=32 for leading columns)
    aff::RopeDerived rope{1.0f, 1.0f / std::pow(10000.0f, 2.0f / 64.0f), 0.0f, 0.0f, 0.0f};
    const uint32_t nh = 4u, hd = 64u, rot = 64u, n = nh * hd;
    std::vector<float> h_x((size_t)n * 32u), h_inv((size_t)nh * 32u, 1.0f), h_rn((size_t)512u * 32u);
    std::vector<uint16_t> h_ref((size_t)32u * n);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin((float)i * 0.07f);
    for (size_t i = 0; i < h_rn.size(); ++i) h_rn[i] = std::cos((float)i * 0.03f);
    {
      float *dx = nullptr, *dinv = nullptr, *drn = nullptr, *drno = nullptr;
      uint16_t* ddst = nullptr;
      assert(hipMalloc(&dx, h_x.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&dinv, h_inv.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&ddst, h_ref.size() * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&drn, h_rn.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&drno, h_rn.size() * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(dinv, h_inv.data(), h_inv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(drn, h_rn.data(), h_rn.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(aff::batch_head_rms_rope_tr_hip(dx, ddst, dinv, nh, hd, rot, 17u, rope, 1e-6f, 32u, nullptr, false));
      aff::batch_rms_norm_rope_hip(drn, nullptr, drno, 512u, rot, 17u, rope, 1e-6f, 32u, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(h_ref.data(), ddst, h_ref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
      std::vector<float> h_rno_ref(h_rn.size());
      assert(hipMemcpy(h_rno_ref.data(), drno, h_rno_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

      for (uint32_t nb : {1u, 6u, 16u}) {
        std::vector<float> sub_x((size_t)n * nb), sub_rn((size_t)512u * nb), sub_rno((size_t)512u * nb);
        std::vector<uint16_t> sub_dst((size_t)nb * n);
        for (uint32_t d = 0; d < n; ++d)
          for (uint32_t b = 0; b < nb; ++b) sub_x[(size_t)d * nb + b] = h_x[(size_t)d * 32u + b];
        for (uint32_t d = 0; d < 512u; ++d)
          for (uint32_t b = 0; b < nb; ++b) sub_rn[(size_t)d * nb + b] = h_rn[(size_t)d * 32u + b];
        assert(hipMemcpy(dx, sub_x.data(), sub_x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(drn, sub_rn.data(), sub_rn.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        assert(aff::batch_head_rms_rope_tr_hip(dx, ddst, dinv, nh, hd, rot, 17u, rope, 1e-6f, nb, nullptr, false));
        aff::batch_rms_norm_rope_hip(drn, nullptr, drno, 512u, rot, 17u, rope, 1e-6f, nb, nullptr);
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipMemcpy(sub_dst.data(), ddst, sub_dst.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(sub_rno.data(), drno, sub_rno.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        assert(std::memcmp(sub_dst.data(), h_ref.data(), (size_t)nb * n * sizeof(uint16_t)) == 0);
        for (uint32_t d = 0; d < 512u; ++d)
          for (uint32_t b = 0; b < nb; ++b)
            assert(sub_rno[(size_t)d * nb + b] == h_rno_ref[(size_t)d * 32u + b]);
      }
      for (void* p : {(void*)dx, (void*)dinv, (void*)ddst, (void*)drn, (void*)drno}) (void)hipFree(p);
    }
    std::printf("PASS: batch_quant_tm_fp8_hip + narrow head/rms RoPE bit-identical parity\n");
  }

  // Test 10: Lossless bf16x12 pack + matvec_bf16x12_multix_hip + batch_gemm_bf16x12_hip bit-exactness
  {
    const uint32_t rows = 256u, cols = 5120u;
    std::vector<uint16_t> h_w((size_t)rows * cols);
    for (size_t i = 0; i < h_w.size(); ++i)
      h_w[i] = f32_to_bf16_cpu(std::sin((float)(i % 613u) * 0.037f) * 1.5f);

    // Inject +-0.0, subnormals, +-Inf, and wide-span escape columns in both row halves [0,128) and [128,256)
    for (uint32_t base_r : {0u, 128u}) {
      h_w[(size_t)(base_r + 0u) * cols + 3u] = 0x0000u;     // +0.0
      h_w[(size_t)(base_r + 0u) * cols + 7u] = 0x8000u;     // -0.0
      h_w[(size_t)(base_r + 1u) * cols + 5u] = 0x0001u;     // +subnormal
      h_w[(size_t)(base_r + 1u) * cols + 11u] = 0x8042u;    // -subnormal
      h_w[(size_t)(base_r + 2u) * cols + 13u] = 0x7F80u;    // +Inf
      h_w[(size_t)(base_r + 3u) * cols + 19u] = 0xFF80u;    // -Inf
      // Wide exponent span > 14 within same 32-column block
      h_w[(size_t)(base_r + 4u) * cols + 32u] = f32_to_bf16_cpu(1.0f);
      h_w[(size_t)(base_r + 4u) * cols + 33u] = f32_to_bf16_cpu(std::ldexp(1.0f, -20));
      h_w[(size_t)(base_r + 4u) * cols + 63u] = f32_to_bf16_cpu(std::ldexp(1.0f, -24));
    }

    std::vector<uint32_t> esc_off;
    std::vector<uint16_t> esc_col, esc_val;
    build_bf16x12_esc_host(h_w.data(), rows, cols, esc_off, esc_col, esc_val);
    assert(!esc_col.empty());

    uint16_t *d_w = nullptr, *d_esc_col = nullptr, *d_esc_val = nullptr;
    uint8_t *d_sm = nullptr, *d_e4 = nullptr, *d_me = nullptr;
    uint32_t *d_esc_off = nullptr;
    assert(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_sm, (size_t)rows * cols) == hipSuccess);
    assert(hipMalloc(&d_e4, (size_t)rows * (cols / 2u)) == hipSuccess);
    assert(hipMalloc(&d_me, (size_t)rows * (cols / 32u)) == hipSuccess);
    assert(hipMalloc(&d_esc_off, esc_off.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_esc_col, esc_col.size() * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_esc_val, esc_val.size() * sizeof(uint16_t)) == hipSuccess);
    assert(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_esc_off, esc_off.data(), esc_off.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_esc_col, esc_col.data(), esc_col.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_esc_val, esc_val.data(), esc_val.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);

    pack_bf16x12_hip(d_w, d_sm, d_e4, d_me, rows, cols, nullptr);
    assert(hipDeviceSynchronize() == hipSuccess);

    const uint32_t offsets[2] = {0u, 128u};
    for (uint32_t w_row_off : offsets) {
      const uint32_t sub_rows = (w_row_off == 0u) ? rows : (rows - w_row_off);

      // (a) matvec_bf16x12_multix_hip vs matvec_multix_hip for nb = 1, 5
      for (uint32_t nb : {1u, 5u}) {
        std::vector<float> h_xtm((size_t)nb * cols);
        for (size_t i = 0; i < h_xtm.size(); ++i) {
          const float v = std::cos((float)(i % 401u) * 0.031f);
          h_xtm[i] = (std::fabs(v) < 0.1f) ? 0.5f : v;
        }
        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_b12 = nullptr;
        assert(hipMalloc(&d_x, h_xtm.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_y_ref, (size_t)nb * sub_rows * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_y_b12, (size_t)nb * sub_rows * sizeof(float)) == hipSuccess);
        assert(hipMemcpy(d_x, h_xtm.data(), h_xtm.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

        const MvJob job{d_w + (size_t)w_row_off * cols, nullptr, AFF_BF16, sub_rows, d_y_ref, 1.0f};
        assert(matvec_multix_hip(&job, 1u, d_x, cols, nb, cols, nullptr));
        assert(matvec_bf16x12_multix_hip(
            d_sm + (size_t)w_row_off * cols,
            d_e4 + (size_t)w_row_off * (cols / 2u),
            d_me + (size_t)w_row_off * (cols / 32u),
            d_esc_off + w_row_off, d_esc_col, d_esc_val,
            d_x, d_y_b12, sub_rows, cols, nb, sub_rows, /*out_token_major=*/1, nullptr));
        assert(hipDeviceSynchronize() == hipSuccess);

        std::vector<float> y_ref((size_t)nb * sub_rows), y_b12((size_t)nb * sub_rows);
        assert(hipMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(y_b12.data(), d_y_b12, y_b12.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
          assert(std::memcmp(&y_ref[i], &y_b12[i], sizeof(float)) == 0);
          if (std::isfinite(y_ref[i])) max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_b12[i]));
        }
        assert(max_diff == 0.0f);
        (void)hipFree(d_x); (void)hipFree(d_y_ref); (void)hipFree(d_y_b12);
      }

      // (b) batch_gemm_bf16x12_hip vs batch_gemm_hip<AFF_BF16> for nb = 6, 16
      for (uint32_t nb : {6u, 16u}) {
        std::vector<float> h_xdm((size_t)cols * nb);
        for (size_t i = 0; i < h_xdm.size(); ++i) {
          const float v = std::sin((float)(i % 457u) * 0.029f);
          h_xdm[i] = (std::fabs(v) < 0.1f) ? 0.5f : v;
        }
        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_b12 = nullptr;
        assert(hipMalloc(&d_x, h_xdm.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_y_ref, (size_t)sub_rows * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_y_b12, (size_t)sub_rows * nb * sizeof(float)) == hipSuccess);
        assert(hipMemcpy(d_x, h_xdm.data(), h_xdm.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

        batch_gemm_hip(AFF_BF16, d_w + (size_t)w_row_off * cols, nullptr, d_x, d_y_ref,
                       sub_rows, cols, nb, nullptr);
        batch_gemm_bf16x12_hip(d_sm, d_e4, d_me, d_esc_off, d_esc_col, d_esc_val,
                               d_x, d_y_b12, sub_rows, cols, nb, w_row_off, nullptr);
        assert(hipDeviceSynchronize() == hipSuccess);

        std::vector<float> y_ref((size_t)sub_rows * nb), y_b12((size_t)sub_rows * nb);
        assert(hipMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(y_b12.data(), d_y_b12, y_b12.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
          assert(std::memcmp(&y_ref[i], &y_b12[i], sizeof(float)) == 0);
          if (std::isfinite(y_ref[i])) max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_b12[i]));
        }
        assert(max_diff == 0.0f);
        (void)hipFree(d_x); (void)hipFree(d_y_ref); (void)hipFree(d_y_b12);
      }
    }

    for (void* p : {(void*)d_w, (void*)d_sm, (void*)d_e4, (void*)d_me,
                    (void*)d_esc_off, (void*)d_esc_col, (void*)d_esc_val})
      (void)hipFree(p);
    std::printf("PASS: bf16x12 pack + matvec_bf16x12_multix + batch_gemm_bf16x12 bit-exactness\n");
  }

  // Test 11 (F2): batch_attn_out_prep_fp8_hip + batch_gemm_fp8_grouped_b32_hip parity + canary check
  {
    const uint32_t ng = 4u, group_dim = 4096u, rank = 1024u, head_dim = 512u, rope_dim = 64u;
    const uint32_t n_head = (ng * group_dim) / head_dim;  // 32
    const uint32_t nq = ng * group_dim;                   // 16384
    const uint32_t w_rows = ng * rank;                    // 4096
    const uint32_t ws_cols = group_dim / 128u;
    const RopeDerived rope{1.0f, 0.93f, 0.0f, 0.0f, 1.0f};
    const uint32_t pos0 = 17u;

    std::vector<uint8_t> h_w((size_t)w_rows * group_dim);
    std::vector<uint8_t> h_ws((size_t)(w_rows / 128u) * ws_cols);
    for (size_t i = 0; i < h_w.size(); ++i) {
      uint8_t b = (uint8_t)((i * 73u + 19u) & 0xFFu);
      if ((b & 0x7Fu) == 0x7Fu) b = (uint8_t)(b ^ 0x01u);
      h_w[i] = b;
    }
    for (size_t i = 0; i < h_ws.size(); ++i) h_ws[i] = (uint8_t)(0x7Cu + (i % 5u));

    uint8_t *d_w_raw = nullptr, *d_w_ps = nullptr, *d_ws = nullptr;
    assert(hipMalloc(&d_w_raw, h_w.size()) == hipSuccess);
    assert(hipMalloc(&d_w_ps, h_w.size()) == hipSuccess);
    assert(hipMalloc(&d_ws, h_ws.size()) == hipSuccess);
    assert(hipMemcpy(d_w_raw, h_w.data(), h_w.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_ws, h_ws.data(), h_ws.size(), hipMemcpyHostToDevice) == hipSuccess);
    preshuffle_fp8_hip(d_w_raw, d_w_ps, w_rows, group_dim, nullptr);

    for (uint32_t nb : {1u, 6u, 16u, 128u, 260u}) {
      std::vector<float> h_src((size_t)nb * nq);
      for (size_t i = 0; i < h_src.size(); ++i) {
        h_src[i] = std::sin((float)(i % 389u) * 0.037f) * 3.1f +
                   std::cos((float)(i % 173u) * 0.019f) * 1.4f;
      }
      float *d_src = nullptr, *d_y_ref = nullptr;
      uint16_t* d_bf16_ref = nullptr;
      assert(hipMalloc(&d_src, h_src.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_bf16_ref, h_src.size() * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_y_ref, (size_t)w_rows * nb * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);

      assert(batch_attn_out_prep_hip(d_src, d_bf16_ref, n_head, head_dim, rope_dim, pos0, rope,
                                     -1.0f, nb, /*o_qdq=*/true, nullptr));
      batch_gemm_grouped_hip(AFF_FP8_E4M3, d_w_raw, d_ws, d_bf16_ref, d_y_ref, ng, group_dim, rank,
                             nb, nullptr, /*x_bf16=*/true);

      const size_t kGuard = 4096u;
      const size_t q8_bytes = (size_t)nq * nb;
      const size_t sc_off = (q8_bytes + 255u) & ~size_t(255);
      const size_t sc_bytes = (size_t)(nq / 32u) * nb;
      const size_t alias_total = kGuard + sc_off + sc_bytes + kGuard;
      uint8_t* d_alias = nullptr;
      assert(hipMalloc(&d_alias, alias_total) == hipSuccess);
      assert(hipMemset(d_alias, 0xA5, alias_total) == hipSuccess);
      uint8_t* const d_q8 = d_alias + kGuard;
      uint8_t* const d_sc = d_q8 + sc_off;

      const size_t y_guard_elems = 1024u;
      float* d_y_buf = nullptr;
      assert(hipMalloc(&d_y_buf, ((size_t)w_rows * nb + 2u * y_guard_elems) * sizeof(float)) ==
             hipSuccess);
      assert(hipMemset(d_y_buf, 0x5A, ((size_t)w_rows * nb + 2u * y_guard_elems) * sizeof(float)) ==
             hipSuccess);
      float* const d_y_got = d_y_buf + y_guard_elems;

      assert(batch_attn_out_prep_fp8_hip(d_src, d_q8, d_sc, ng, group_dim, head_dim, rope_dim,
                                         pos0, rope, -1.0f, nb, nullptr));

      std::vector<float> y_ref((size_t)w_rows * nb), y_got((size_t)w_rows * nb);
      assert(hipMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);
      std::vector<uint8_t> alias_host(alias_total);
      assert(hipMemcpy(alias_host.data(), d_alias, alias_total, hipMemcpyDeviceToHost) ==
             hipSuccess);
      for (size_t i = 0; i < kGuard; ++i) assert(alias_host[i] == 0xA5u);
      for (size_t i = kGuard + q8_bytes; i < kGuard + sc_off; ++i) assert(alias_host[i] == 0xA5u);
      for (size_t i = kGuard + sc_off + sc_bytes; i < alias_total; ++i)
        assert(alias_host[i] == 0xA5u);

      for (bool ps : {false, true}) {
        batch_gemm_fp8_grouped_b32_hip(ps ? d_w_ps : d_w_raw, d_ws, d_q8, d_sc, d_y_got, ng, rank,
                                       group_dim, nb, nullptr, ps);
        assert(hipDeviceSynchronize() == hipSuccess);
        std::vector<uint8_t> y_chk(((size_t)w_rows * nb + 2u * y_guard_elems) * sizeof(float));
        assert(hipMemcpy(y_chk.data(), d_y_buf, y_chk.size(), hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < y_guard_elems * sizeof(float); ++i) assert(y_chk[i] == 0x5Au);
        const size_t y_tail0 = (y_guard_elems + (size_t)w_rows * nb) * sizeof(float);
        for (size_t i = y_tail0; i < y_chk.size(); ++i) assert(y_chk[i] == 0x5Au);

        std::memcpy(y_got.data(), y_chk.data() + y_guard_elems * sizeof(float),
                    y_got.size() * sizeof(float));
        double dot = 0.0, n_ref = 0.0, n_got = 0.0, diff2 = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
          const double r = y_ref[i], g = y_got[i];
          const double d = g - r;
          dot += g * r;
          n_ref += r * r;
          n_got += g * g;
          diff2 += d * d;
        }
        const double rel_l2 = std::sqrt(diff2 / std::max(n_ref, 1e-12));
        const double cos = dot / std::sqrt(std::max(n_ref * n_got, 1e-12));
        assert(rel_l2 < 1e-4);
        assert(cos > 0.99999);
      }

      (void)hipFree(d_src);
      (void)hipFree(d_bf16_ref);
      (void)hipFree(d_y_ref);
      (void)hipFree(d_alias);
      (void)hipFree(d_y_buf);
    }

    (void)hipFree(d_w_raw);
    (void)hipFree(d_w_ps);
    (void)hipFree(d_ws);
    std::printf("PASS: F2 batch_attn_out_prep_fp8 + batch_gemm_fp8_grouped_b32 parity & canary\n");
  }

  // Test 12 (F3): batch_quant_tm_fp8_hip(..., n_live) + batch_gemm_fp8_hip(ps=true) vs transpose_pad + GEMM
  {
    const uint32_t rows = 512u, cols = 15360u, nb = 16u;
    const uint32_t ws_cols = cols / 128u;
    std::vector<uint8_t> h_w((size_t)rows * cols);
    std::vector<uint8_t> h_ws((size_t)(rows / 128u) * ws_cols);
    for (size_t i = 0; i < h_w.size(); ++i) {
      uint8_t b = (uint8_t)((i * 59u + 17u) & 0xFFu);
      if ((b & 0x7Fu) == 0x7Fu) b = (uint8_t)(b ^ 0x01u);
      h_w[i] = b;
    }
    for (size_t i = 0; i < h_ws.size(); ++i) h_ws[i] = (uint8_t)(0x7Du + (i % 4u));

    uint8_t *d_w_raw = nullptr, *d_w_ps = nullptr, *d_ws = nullptr;
    assert(hipMalloc(&d_w_raw, h_w.size()) == hipSuccess);
    assert(hipMalloc(&d_w_ps, h_w.size()) == hipSuccess);
    assert(hipMalloc(&d_ws, h_ws.size()) == hipSuccess);
    assert(hipMemcpy(d_w_raw, h_w.data(), h_w.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_ws, h_ws.data(), h_ws.size(), hipMemcpyHostToDevice) == hipSuccess);
    preshuffle_fp8_hip(d_w_raw, d_w_ps, rows, cols, nullptr);

    for (uint32_t n_live : {1u, 5u, 6u, 16u}) {
      std::vector<float> h_tap((size_t)n_live * cols);
      std::vector<float> h_dm((size_t)cols * nb, 0.0f);
      for (uint32_t t = 0; t < n_live; ++t) {
        for (uint32_t c = 0; c < cols; ++c) {
          const float v = std::sin((float)(t * 31u + c) * 0.023f) * 2.5f;
          h_tap[(size_t)t * cols + c] = v;
          h_dm[(size_t)c * nb + t] = v;
        }
      }
      float *d_tap = nullptr, *d_dx = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr, *d_qs = nullptr;
      uint8_t* d_q8 = nullptr;
      assert(hipMalloc(&d_tap, h_tap.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_dx, h_dm.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_y_ref, (size_t)rows * nb * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_y_got, (size_t)rows * nb * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_q8, (size_t)nb * cols) == hipSuccess);
      assert(hipMalloc(&d_qs, (size_t)nb * ws_cols * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_tap, h_tap.data(), h_tap.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_dx, h_dm.data(), h_dm.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);

      batch_gemm_hip(AFF_FP8_E4M3, d_w_raw, d_ws, d_dx, d_y_ref, rows, cols, nb, nullptr);
      batch_quant_tm_fp8_hip(d_tap, d_q8, d_qs, cols, nb, nullptr, n_live);
      batch_gemm_fp8_hip(d_w_ps, d_ws, d_q8, d_qs, d_y_got, rows, cols, nb, 0u, 0u, nullptr,
                         /*preshuffled=*/true);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<uint8_t> h_q8((size_t)nb * cols);
      std::vector<float> h_qs((size_t)nb * ws_cols), y_ref((size_t)rows * nb), y_got((size_t)rows * nb);
      assert(hipMemcpy(h_q8.data(), d_q8, h_q8.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_qs.data(), d_qs, h_qs.size() * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);
      assert(hipMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);
      assert(hipMemcpy(y_got.data(), d_y_got, y_got.size() * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);

      for (uint32_t t = n_live; t < nb; ++t) {
        for (uint32_t c = 0; c < cols; ++c) assert(h_q8[(size_t)t * cols + c] == 0x00u);
        for (uint32_t b = 0; b < ws_cols; ++b) assert(h_qs[(size_t)t * ws_cols + b] == 1.0f);
        for (uint32_t r = 0; r < rows; ++r) assert(y_got[(size_t)r * nb + t] == 0.0f);
      }
      double dot = 0.0, n_ref = 0.0, n_got = 0.0;
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t t = 0; t < n_live; ++t) {
          const double rv = y_ref[(size_t)r * nb + t], gv = y_got[(size_t)r * nb + t];
          dot += rv * gv;
          n_ref += rv * rv;
          n_got += gv * gv;
        }
      }
      const double cos = dot / std::sqrt(std::max(n_ref * n_got, 1e-12));
      assert(cos > 0.999);

      for (void* p : {(void*)d_tap, (void*)d_dx, (void*)d_y_ref, (void*)d_y_got, (void*)d_q8, (void*)d_qs})
        (void)hipFree(p);
    }

    (void)hipFree(d_w_raw);
    (void)hipFree(d_w_ps);
    (void)hipFree(d_ws);
    std::printf("PASS: F3 batch_quant_tm_fp8_hip(..., n_live) + batch_gemm_fp8_hip(ps=true)\n");
  }

  // Test 13 (F6): quantize_bf16_to_fp8_g128_hip + matvec_fp8_g128_multix_hip (T=1..8, out_tm={0,1})
  {
    const uint32_t rows = 1024u, cols = 5120u;
    const uint32_t sc_cols = cols / 128u;
    std::vector<uint16_t> h_w((size_t)rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        const float grp_scale = 0.25f + 0.5f * (float)((r + (c / 128u)) % 5u);
        const float v = std::sin((float)(r * 19u + c * 7u) * 0.017f) * grp_scale;
        h_w[(size_t)r * cols + c] = f32_to_bf16_cpu(v);
      }
    }
    uint16_t *d_w_chunk = nullptr, *d_fp8_sc = nullptr;
    uint8_t* d_fp8 = nullptr;
    assert(hipMalloc(&d_w_chunk, (size_t)512u * cols * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_fp8, (size_t)rows * cols) == hipSuccess);
    assert(hipMalloc(&d_fp8_sc, (size_t)rows * sc_cols * sizeof(uint16_t)) == hipSuccess);
    for (uint32_t off = 0; off < rows; off += 512u) {
      assert(hipMemcpy(d_w_chunk, h_w.data() + (size_t)off * cols,
                       (size_t)512u * cols * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
      quantize_bf16_to_fp8_g128_hip(d_w_chunk, d_fp8, d_fp8_sc, 512u, cols, off, nullptr);
    }
    assert(hipDeviceSynchronize() == hipSuccess);

    for (uint32_t T = 1u; T <= 8u; ++T) {
      std::vector<float> h_x((size_t)T * cols);
      for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = std::cos((float)(i % 317u) * 0.029f) * 1.7f;
      std::vector<double> ref_tm((size_t)T * rows, 0.0);
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t r = 0; r < rows; ++r) {
          double acc = 0.0;
          const uint16_t* wr = h_w.data() + (size_t)r * cols;
          const float* xt = h_x.data() + (size_t)t * cols;
          for (uint32_t c = 0; c < cols; ++c) acc += (double)bf16_to_f32_cpu(wr[c]) * (double)xt[c];
          ref_tm[(size_t)t * rows + r] = acc;
        }
      }

      float* d_x = nullptr;
      assert(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);

      for (int out_tm : {0, 1}) {
        const uint32_t ld = out_tm ? rows : 16u;
        const size_t y_elems = out_tm ? (size_t)T * ld : (size_t)rows * ld;
        float* d_y = nullptr;
        assert(hipMalloc(&d_y, y_elems * sizeof(float)) == hipSuccess);
        assert(hipMemset(d_y, 0, y_elems * sizeof(float)) == hipSuccess);
        assert(matvec_fp8_g128_multix_hip(d_fp8, d_fp8_sc, d_x, d_y, rows, cols, T, ld, out_tm,
                                          nullptr));
        assert(hipDeviceSynchronize() == hipSuccess);
        std::vector<float> h_y(y_elems);
        assert(hipMemcpy(h_y.data(), d_y, y_elems * sizeof(float), hipMemcpyDeviceToHost) ==
               hipSuccess);
        for (uint32_t t = 0; t < T; ++t) {
          double dot = 0.0, n_ref = 0.0, n_got = 0.0;
          for (uint32_t r = 0; r < rows; ++r) {
            const double rv = ref_tm[(size_t)t * rows + r];
            const double gv = out_tm ? h_y[(size_t)t * ld + r] : h_y[(size_t)r * ld + t];
            dot += rv * gv;
            n_ref += rv * rv;
            n_got += gv * gv;
          }
          const double cos = dot / std::sqrt(std::max(n_ref * n_got, 1e-12));
          assert(cos > 0.9995);
        }
        if (!out_tm) {
          for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t t = T; t < ld; ++t) assert(h_y[(size_t)r * ld + t] == 0.0f);
        }
        (void)hipFree(d_y);
      }
      (void)hipFree(d_x);
    }
    (void)hipFree(d_w_chunk);
    (void)hipFree(d_fp8);
    (void)hipFree(d_fp8_sc);
    std::printf("PASS: F6 quantize_bf16_to_fp8_g128 + matvec_fp8_g128_multix (T=1..8, out_tm={0,1})\n");
  }

  // Test 14 (F8): 2-wide batch_rms_norm_q8_hip, hcn_norm_kernel, hcn_norm_v41_kernel parity
  {
    const uint32_t nb = 16u;
    const uint32_t n_hc = 4u;
    const float eps = 1e-6f;
    for (uint32_t n : {128u, 1024u, 1536u, 4096u, 5120u}) {
      // (a) batch_rms_norm_q8_hip vs batch_rms_norm_hip + batch_quant_fp8_hip
      {
        const uint32_t nkb = n >> 7;
        std::vector<float> h_x((size_t)n * nb), h_w(n);
        std::vector<uint16_t> h_wbf16(n);
        for (size_t i = 0; i < h_x.size(); ++i)
          h_x[i] = std::sin((float)(i % 419u) * 0.031f) * 2.4f;
        for (uint32_t d = 0; d < n; ++d) {
          const float w = 0.7f + 0.5f * std::cos((float)d * 0.07f);
          h_w[d] = w;
          h_wbf16[d] = f32_to_bf16_cpu(w);
        }
        float *d_x = nullptr, *d_w = nullptr, *d_out_ref = nullptr, *d_out_got = nullptr;
        float *d_qs_ref = nullptr, *d_qs_got = nullptr;
        uint16_t* d_wbf16 = nullptr;
        uint8_t *d_q8_ref = nullptr, *d_q8_got = nullptr;
        assert(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_w, (size_t)n * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_wbf16, (size_t)n * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_out_ref, h_x.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_out_got, h_x.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_q8_ref, (size_t)nb * n) == hipSuccess);
        assert(hipMalloc(&d_q8_got, (size_t)nb * n) == hipSuccess);
        assert(hipMalloc(&d_qs_ref, (size_t)nb * nkb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_qs_got, (size_t)nb * nkb * sizeof(float)) == hipSuccess);
        assert(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_w, h_w.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_wbf16, h_wbf16.data(), (size_t)n * sizeof(uint16_t),
                         hipMemcpyHostToDevice) == hipSuccess);

        for (bool use_bf16_w : {false, true}) {
          const float* w32 = use_bf16_w ? nullptr : d_w;
          const uint16_t* w16 = use_bf16_w ? d_wbf16 : nullptr;
          batch_rms_norm_hip(d_x, w32, w16, d_out_ref, n, nb, eps, nullptr);
          batch_quant_fp8_hip(d_out_ref, d_q8_ref, d_qs_ref, n, nb, 0u, nullptr);
          assert(batch_rms_norm_q8_hip(d_x, w32, w16, d_out_got, d_q8_got, d_qs_got, n, nb, eps,
                                       nullptr));
          assert(hipDeviceSynchronize() == hipSuccess);

          std::vector<float> out_ref(h_x.size()), out_got(h_x.size());
          std::vector<uint8_t> q8_ref((size_t)nb * n), q8_got((size_t)nb * n);
          std::vector<float> qs_ref((size_t)nb * nkb), qs_got((size_t)nb * nkb);
          assert(hipMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(out_got.data(), d_out_got, out_got.size() * sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(q8_ref.data(), d_q8_ref, q8_ref.size(), hipMemcpyDeviceToHost) ==
                 hipSuccess);
          assert(hipMemcpy(q8_got.data(), d_q8_got, q8_got.size(), hipMemcpyDeviceToHost) ==
                 hipSuccess);
          assert(hipMemcpy(qs_ref.data(), d_qs_ref, qs_ref.size() * sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(qs_got.data(), d_qs_got, qs_got.size() * sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess);
          assert(std::memcmp(out_got.data(), out_ref.data(), out_ref.size() * sizeof(float)) == 0);
          assert(std::memcmp(q8_got.data(), q8_ref.data(), q8_ref.size()) == 0);
          assert(std::memcmp(qs_got.data(), qs_ref.data(), qs_ref.size() * sizeof(float)) == 0);
        }
        for (void* p : {(void*)d_x, (void*)d_w, (void*)d_wbf16, (void*)d_out_ref, (void*)d_out_got,
                        (void*)d_q8_ref, (void*)d_q8_got, (void*)d_qs_ref, (void*)d_qs_got})
          (void)hipFree(p);
      }

      // (b) hcn_norm_kernel (pre_in == nullptr) & (c) hcn_norm_v41_kernel (pre_in != nullptr)
      {
        const uint32_t m_rows = 2u * n_hc + n_hc * n_hc;  // 24
        std::vector<uint16_t> h_hc((size_t)n_hc * n * nb);
        std::vector<float> h_mix((size_t)m_rows * nb), h_sc(m_rows), h_bs(m_rows), h_nw(n),
            h_pre_in((size_t)n_hc * nb);
        for (size_t i = 0; i < h_hc.size(); ++i)
          h_hc[i] = f32_to_bf16_cpu(std::sin((float)(i % 353u) * 0.041f) * 1.8f);
        for (size_t i = 0; i < h_mix.size(); ++i)
          h_mix[i] = std::cos((float)(i % 197u) * 0.053f) * 0.5f;
        for (uint32_t i = 0; i < m_rows; ++i) {
          h_sc[i] = 0.8f + 0.02f * (float)i;
          h_bs[i] = 0.05f * std::sin((float)i);
        }
        for (uint32_t d = 0; d < n; ++d) h_nw[d] = 0.75f + 0.35f * std::sin((float)d * 0.09f);
        for (size_t i = 0; i < h_pre_in.size(); ++i)
          h_pre_in[i] = 0.25f + 0.1f * std::cos((float)i * 0.3f);

        uint16_t* d_hc = nullptr;
        float *d_mix = nullptr, *d_sc = nullptr, *d_bs = nullptr, *d_nw = nullptr, *d_pre_in = nullptr;
        float *d_pre = nullptr, *d_post = nullptr, *d_comb = nullptr, *d_cur = nullptr, *d_part = nullptr;
        float *d_norm_ref = nullptr, *d_norm_got = nullptr, *d_qs_ref = nullptr, *d_qs_got = nullptr;
        uint8_t *d_q8_ref = nullptr, *d_q8_got = nullptr;
        const uint32_t nkb = std::max<uint32_t>(1u, n >> 7);

        assert(hipMalloc(&d_hc, h_hc.size() * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_mix, h_mix.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_sc, h_sc.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_bs, h_bs.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_nw, h_nw.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_pre_in, h_pre_in.size() * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_pre, (size_t)n_hc * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_post, (size_t)n_hc * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_comb, (size_t)n_hc * n_hc * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_cur, (size_t)n * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_part, (size_t)2u * kHcnChunks * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_norm_ref, (size_t)n * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_norm_got, (size_t)n * nb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_q8_ref, (size_t)nb * n) == hipSuccess);
        assert(hipMalloc(&d_q8_got, (size_t)nb * n) == hipSuccess);
        assert(hipMalloc(&d_qs_ref, (size_t)nb * nkb * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_qs_got, (size_t)nb * nkb * sizeof(float)) == hipSuccess);

        assert(hipMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_mix, h_mix.data(), h_mix.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_bs, h_bs.data(), h_bs.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_pre_in, h_pre_in.data(), h_pre_in.size() * sizeof(float),
                         hipMemcpyHostToDevice) == hipSuccess);

        for (bool use_v41 : {false, true}) {
          const float* pin = use_v41 ? d_pre_in : nullptr;
          assert(hipMemset(d_part, 0, (size_t)2u * kHcnChunks * nb * sizeof(float)) == hipSuccess);
          batch_hc_fused_narrow_hip(d_hc, d_mix, d_sc, d_bs, d_nw, d_pre, d_post, d_comb, d_cur,
                                    d_norm_ref, d_part, nullptr, nullptr, n, n_hc, nb, 4u, eps,
                                    eps, 1, nullptr, pin);
          if ((n % 256u) == 0u) {
            batch_quant_fp8_hip(d_norm_ref, d_q8_ref, d_qs_ref, n, nb, 0u, nullptr);
          }

          assert(hipMemset(d_part, 0, (size_t)2u * kHcnChunks * nb * sizeof(float)) == hipSuccess);
          uint8_t* const q8_arg = ((n % 256u) == 0u) ? d_q8_got : nullptr;
          float* const qs_arg = ((n % 256u) == 0u) ? d_qs_got : nullptr;
          batch_hc_fused_narrow_hip(d_hc, d_mix, d_sc, d_bs, d_nw, d_pre, d_post, d_comb, d_cur,
                                    d_norm_got, d_part, q8_arg, qs_arg, n, n_hc, nb, 4u, eps, eps,
                                    1, nullptr, pin);
          assert(hipDeviceSynchronize() == hipSuccess);

          std::vector<float> n_ref((size_t)n * nb), n_got((size_t)n * nb);
          assert(hipMemcpy(n_ref.data(), d_norm_ref, n_ref.size() * sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(n_got.data(), d_norm_got, n_got.size() * sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess);
          assert(std::memcmp(n_got.data(), n_ref.data(), n_ref.size() * sizeof(float)) == 0);
          if ((n % 256u) == 0u) {
            std::vector<uint8_t> q8_ref((size_t)nb * n), q8_got((size_t)nb * n);
            std::vector<float> qs_ref((size_t)nb * nkb), qs_got((size_t)nb * nkb);
            assert(hipMemcpy(q8_ref.data(), d_q8_ref, q8_ref.size(), hipMemcpyDeviceToHost) ==
                   hipSuccess);
            assert(hipMemcpy(q8_got.data(), d_q8_got, q8_got.size(), hipMemcpyDeviceToHost) ==
                   hipSuccess);
            assert(hipMemcpy(qs_ref.data(), d_qs_ref, qs_ref.size() * sizeof(float),
                             hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(qs_got.data(), d_qs_got, qs_got.size() * sizeof(float),
                             hipMemcpyDeviceToHost) == hipSuccess);
            assert(std::memcmp(q8_got.data(), q8_ref.data(), q8_ref.size()) == 0);
            assert(std::memcmp(qs_got.data(), qs_ref.data(), qs_ref.size() * sizeof(float)) == 0);
          }
        }

        for (void* p : {(void*)d_hc, (void*)d_mix, (void*)d_sc, (void*)d_bs, (void*)d_nw,
                        (void*)d_pre_in, (void*)d_pre, (void*)d_post, (void*)d_comb, (void*)d_cur,
                        (void*)d_part, (void*)d_norm_ref, (void*)d_norm_got, (void*)d_q8_ref,
                        (void*)d_q8_got, (void*)d_qs_ref, (void*)d_qs_got})
          (void)hipFree(p);
      }
    }
    std::printf("PASS: F8 2-wide batch_rms_norm_q8 + hcn_norm_kernel + hcn_norm_v41_kernel parity\n");
  }

  // 15. W2-1: markov_step_fp8_g128_hip + w2_sharded + reset_best parity
  {
    const uint32_t rows = 2048u, rank = 256u, nb = 16u, row0 = 1024u, vocab_sub = 4096u;
    std::vector<uint16_t> h_w1((size_t)vocab_sub * rank);
    std::vector<uint16_t> h_w2((size_t)rows * rank);
    std::vector<float> h_logits_dm((size_t)rows * nb);
    std::vector<float> h_logits_tm((size_t)nb * rows);
    for (size_t i = 0; i < h_w1.size(); ++i)
      h_w1[i] = f32_to_bf16_cpu(0.35f * std::sin((float)(i % 199u) * 0.031f));
    for (size_t i = 0; i < h_w2.size(); ++i)
      h_w2[i] = f32_to_bf16_cpu(0.45f * std::cos((float)(i % 251u) * 0.027f));
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < nb; ++c) {
        const float v = std::sin((float)r * 0.017f + (float)c * 0.41f) * 2.5f;
        h_logits_dm[(size_t)r * nb + c] = v;
        h_logits_tm[(size_t)c * rows + r] = v;
      }
    }
    uint16_t *d_w1 = nullptr, *d_w2 = nullptr, *d_w2_sc = nullptr;
    uint8_t* d_w2_fp8 = nullptr;
    float *d_ldm = nullptr, *d_ltm = nullptr;
    uint32_t* d_ids = nullptr;
    uint64_t *d_best_bf = nullptr, *d_best_fp8 = nullptr;
    assert(hipMalloc(&d_w1, h_w1.size() * 2u) == hipSuccess);
    assert(hipMalloc(&d_w2, h_w2.size() * 2u) == hipSuccess);
    assert(hipMalloc(&d_w2_fp8, (size_t)rows * rank) == hipSuccess);
    assert(hipMalloc(&d_w2_sc, (size_t)rows * (rank >> 7) * 2u) == hipSuccess);
    assert(hipMalloc(&d_ldm, h_logits_dm.size() * 4u) == hipSuccess);
    assert(hipMalloc(&d_ltm, h_logits_tm.size() * 4u) == hipSuccess);
    assert(hipMalloc(&d_ids, nb * 4u) == hipSuccess);
    assert(hipMalloc(&d_best_bf, 8u) == hipSuccess);
    assert(hipMalloc(&d_best_fp8, 8u) == hipSuccess);

    assert(hipMemcpy(d_w1, h_w1.data(), h_w1.size() * 2u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_w2, h_w2.data(), h_w2.size() * 2u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_ldm, h_logits_dm.data(), h_logits_dm.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_ltm, h_logits_tm.data(), h_logits_tm.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
    std::vector<uint32_t> h_ids(nb, 123u);
    h_ids[1] = 777u;
    assert(hipMemcpy(d_ids, h_ids.data(), nb * 4u, hipMemcpyHostToDevice) == hipSuccess);

    quantize_bf16_to_fp8_g128_hip(d_w2, d_w2_fp8, d_w2_sc, rows, rank, 0u, nullptr);
    assert(hipDeviceSynchronize() == hipSuccess);

    std::vector<uint8_t> h_fp8((size_t)rows * rank);
    std::vector<uint16_t> h_sc((size_t)rows * (rank >> 7));
    assert(hipMemcpy(h_fp8.data(), d_w2_fp8, h_fp8.size(), hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(h_sc.data(), d_w2_sc, h_sc.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess);

    for (int tm : {0, 1}) {
      const float* lg = tm ? d_ltm : d_ldm;
      const uint32_t col = (uint32_t)tm;
      markov_step_hip(d_w1, d_w2, d_ids, lg, d_best_bf, rows, row0, rank, nb, col, nullptr, tm,
                      true, 1);
      markov_step_fp8_g128_hip(d_w1, d_w2_fp8, d_w2_sc, d_ids, lg, d_best_fp8, rows, row0, rank,
                               nb, col, nullptr, tm, true);
      assert(hipDeviceSynchronize() == hipSuccess);
      uint64_t b_bf = 0, b_fp8 = 0;
      assert(hipMemcpy(&b_bf, d_best_bf, 8u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(&b_fp8, d_best_fp8, 8u, hipMemcpyDeviceToHost) == hipSuccess);
      const uint32_t id_bf = ~(uint32_t)(b_bf & 0xffffffffu);
      const uint32_t id_fp8 = ~(uint32_t)(b_fp8 & 0xffffffffu);
      assert(id_bf >= row0 && id_bf < row0 + rows);
      assert(id_fp8 >= row0 && id_fp8 < row0 + rows);

      // Verify FP8 winner against CPU quantized dot + logits
      const uint32_t tok = h_ids[col];
      float best_v = -1e30f;
      uint32_t best_r = 0u;
      for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < rank; ++c) {
          const float s = bf16_to_f32_cpu(h_sc[(size_t)r * (rank >> 7) + (c >> 7)]);
          acc += (double)bf16_to_f32_cpu(h_w1[(size_t)tok * rank + c]) *
                 (double)(e4m3_to_f32_cpu(h_fp8[(size_t)r * rank + c]) * s);
        }
        const float tot = h_logits_dm[(size_t)r * nb + col] + (float)acc;
        if (tot > best_v) { best_v = tot; best_r = row0 + r; }
      }
      assert(id_fp8 == best_r);

      // Verify reset_best = false preserves existing higher key after pre-clearing to 0
      assert(hipMemset(d_best_fp8, 0, 8u) == hipSuccess);
      markov_step_fp8_g128_hip(d_w1, d_w2_fp8, d_w2_sc, d_ids, lg, d_best_fp8, rows, row0, rank,
                               nb, col, nullptr, tm, false);
      assert(hipDeviceSynchronize() == hipSuccess);
      uint64_t b_fp8_noclear = 0;
      assert(hipMemcpy(&b_fp8_noclear, d_best_fp8, 8u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(b_fp8_noclear == b_fp8);
    }

    // Verify single-block (m_grid.x == 1) reset_best=true overwrites stale high bits without memset.
    {
      const uint32_t rows_sb = 256u, col_sb = 0u;
      assert(hipMemset(d_best_bf, 0xFF, 8u) == hipSuccess);
      assert(hipMemset(d_best_fp8, 0xFF, 8u) == hipSuccess);
      markov_step_hip(d_w1, d_w2, d_ids, d_ltm, d_best_bf, rows_sb, row0, rank, nb, col_sb,
                      nullptr, 1, true, 1);
      markov_step_fp8_g128_hip(d_w1, d_w2_fp8, d_w2_sc, d_ids, d_ltm, d_best_fp8, rows_sb, row0,
                               rank, nb, col_sb, nullptr, 1, true);
      assert(hipDeviceSynchronize() == hipSuccess);
      uint64_t b_bf_sb = 0, b_fp8_sb = 0;
      assert(hipMemcpy(&b_bf_sb, d_best_bf, 8u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(&b_fp8_sb, d_best_fp8, 8u, hipMemcpyDeviceToHost) == hipSuccess);
      const uint32_t id_bf_sb = ~(uint32_t)(b_bf_sb & 0xffffffffu);
      const uint32_t id_fp8_sb = ~(uint32_t)(b_fp8_sb & 0xffffffffu);
      assert(id_bf_sb >= row0 && id_bf_sb < row0 + rows_sb);
      const uint32_t tok_sb = h_ids[col_sb];
      float best_v_sb = -1e30f;
      uint32_t best_r_sb = 0u;
      for (uint32_t r = 0; r < rows_sb; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < rank; ++c) {
          const float s = bf16_to_f32_cpu(h_sc[(size_t)r * (rank >> 7) + (c >> 7)]);
          acc += (double)bf16_to_f32_cpu(h_w1[(size_t)tok_sb * rank + c]) *
                 (double)(e4m3_to_f32_cpu(h_fp8[(size_t)r * rank + c]) * s);
        }
        const float tot = h_logits_dm[(size_t)r * nb + col_sb] + (float)acc;
        if (tot > best_v_sb) { best_v_sb = tot; best_r_sb = row0 + r; }
      }
      assert(id_fp8_sb == best_r_sb);
    }

    for (void* p : {(void*)d_w1, (void*)d_w2, (void*)d_w2_fp8, (void*)d_w2_sc, (void*)d_ldm,
                    (void*)d_ltm, (void*)d_ids, (void*)d_best_bf, (void*)d_best_fp8})
      (void)hipFree(p);
    std::printf("PASS: W2-1 markov_step_fp8_g128_hip + w2_sharded + reset_best parity\n");
  }

  // 16. W2-4: matvec_fp8_g128_multix_hip T=9, 13, 16 scalar parity (MIN_T=0) + BF16 WMMA (MIN_T=4)
  {
    const char* prev_min_t = std::getenv("AFF_LMHEAD_BF16_WMMA_MIN_T");
    struct MinTEnvGuard {
      bool had;
      std::string val;
      ~MinTEnvGuard() {
        if (had) ::setenv("AFF_LMHEAD_BF16_WMMA_MIN_T", val.c_str(), 1);
        else ::unsetenv("AFF_LMHEAD_BF16_WMMA_MIN_T");
      }
    } min_t_guard{prev_min_t != nullptr, prev_min_t ? std::string(prev_min_t) : std::string{}};

    const uint32_t rows = 512u, cols = 512u;
    const size_t out_cap = (size_t)(rows + 32u) * 16u;
    std::vector<uint16_t> h_wbf16((size_t)rows * cols);
    for (size_t i = 0; i < h_wbf16.size(); ++i)
      h_wbf16[i] = f32_to_bf16_cpu(std::sin((float)(i % 389u) * 0.043f) * 1.9f);
    uint16_t* d_wbf16 = nullptr;
    uint8_t* d_fp8 = nullptr;
    uint16_t *d_sc = nullptr, *d_y_bf16 = nullptr;
    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
    assert(hipMalloc(&d_wbf16, h_wbf16.size() * 2u) == hipSuccess);
    assert(hipMalloc(&d_fp8, (size_t)rows * cols) == hipSuccess);
    assert(hipMalloc(&d_sc, (size_t)rows * (cols >> 7) * 2u) == hipSuccess);
    assert(hipMalloc(&d_x, (size_t)16u * cols * 4u) == hipSuccess);
    assert(hipMalloc(&d_y_ref, out_cap * 4u) == hipSuccess);
    assert(hipMalloc(&d_y_got, out_cap * 4u) == hipSuccess);
    assert(hipMalloc(&d_y_bf16, out_cap * 2u) == hipSuccess);
    assert(hipMemcpy(d_wbf16, h_wbf16.data(), h_wbf16.size() * 2u, hipMemcpyHostToDevice) == hipSuccess);
    quantize_bf16_to_fp8_g128_hip(d_wbf16, d_fp8, d_sc, rows, cols, 0u, nullptr);

    std::vector<float> h_x((size_t)16u * cols);
    for (size_t i = 0; i < h_x.size(); ++i)
      h_x[i] = std::cos((float)(i % 277u) * 0.029f) * 1.4f;
    assert(hipMemcpy(d_x, h_x.data(), h_x.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);

    ::setenv("AFF_LMHEAD_BF16_WMMA_MIN_T", "0", 1);
    for (uint32_t T : {9u, 13u, 16u}) {
      for (int tm : {0, 1}) {
        const uint32_t out_ld = tm ? rows : 16u;
        assert(matvec_fp8_g128_multix_hip(d_fp8, d_sc, d_x, d_y_ref, rows, cols, 8u, out_ld, tm, nullptr));
        float* dst2 = tm ? (d_y_ref + (size_t)8u * out_ld) : (d_y_ref + 8u);
        assert(matvec_fp8_g128_multix_hip(d_fp8, d_sc, d_x + (size_t)8u * cols, dst2, rows, cols,
                                          T - 8u, out_ld, tm, nullptr));
        assert(matvec_fp8_g128_multix_hip(d_fp8, d_sc, d_x, d_y_got, rows, cols, T, out_ld, tm, nullptr));
        assert(hipDeviceSynchronize() == hipSuccess);

        std::vector<float> y_ref((size_t)rows * 16u), y_got((size_t)rows * 16u);
        assert(hipMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(y_got.data(), d_y_got, y_got.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
        float max_diff = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
          for (uint32_t r = 0; r < rows; ++r) {
            const size_t idx = tm ? ((size_t)t * rows + r) : ((size_t)r * out_ld + t);
            max_diff = std::max(max_diff, std::fabs(y_got[idx] - y_ref[idx]));
          }
        }
        assert(max_diff < 1e-5f);
      }
    }

    // Verify AFF_LMHEAD_BF16_WMMA_MIN_T=4 default vs scalar ref across T={1,2,3,4,6,9,13,16}, F32+BF16.
    for (uint32_t rows_sub : {300u, rows}) {
      for (uint32_t T : {1u, 2u, 3u, 4u, 6u, 9u, 13u, 16u}) {
        for (int tm : {0, 1}) {
          const uint32_t out_ld = tm ? (rows_sub + 32u) : 16u;
          const size_t active_elems = tm ? ((size_t)T * out_ld) : ((size_t)rows_sub * out_ld);
          ::setenv("AFF_LMHEAD_BF16_WMMA_MIN_T", "0", 1);
          assert(hipMemset(d_y_ref, 0x5A, active_elems * 4u) == hipSuccess);
          assert(matvec_fp8_g128_multix_hip(d_fp8, d_sc, d_x, d_y_ref, rows_sub, cols, T, out_ld, tm, nullptr));

          ::unsetenv("AFF_LMHEAD_BF16_WMMA_MIN_T");
          assert(hipMemset(d_y_got, 0x5A, active_elems * 4u) == hipSuccess);
          assert(hipMemset(d_y_bf16, 0x5A, active_elems * 2u) == hipSuccess);
          assert(matvec_fp8_g128_multix_hip(d_fp8, d_sc, d_x, d_y_got, rows_sub, cols, T, out_ld, tm, nullptr));
          assert(matvec_fp8_g128_multix_bf16_hip(d_fp8, d_sc, d_x, d_y_bf16, rows_sub, cols, T, out_ld, tm, nullptr));
          assert(hipDeviceSynchronize() == hipSuccess);

          std::vector<float> y_ref(active_elems), y_got(active_elems);
          std::vector<uint16_t> y_bf(active_elems);
          assert(hipMemcpy(y_ref.data(), d_y_ref, active_elems * 4u, hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(y_got.data(), d_y_got, active_elems * 4u, hipMemcpyDeviceToHost) == hipSuccess);
          assert(hipMemcpy(y_bf.data(), d_y_bf16, active_elems * 2u, hipMemcpyDeviceToHost) == hipSuccess);

          if (T < 4u) {
            assert(std::memcmp(y_ref.data(), y_got.data(), active_elems * 4u) == 0);
            for (uint32_t t = 0; t < T; ++t) {
              for (uint32_t r = 0; r < rows_sub; ++r) {
                const size_t idx = tm ? ((size_t)t * out_ld + r) : ((size_t)r * out_ld + t);
                const float rf = bf16_to_f32_cpu(f32_to_bf16_cpu(y_ref[idx]));
                const float bf = bf16_to_f32_cpu(y_bf[idx]);
                assert(std::fabs(bf - rf) <= 1e-3f + 1.5e-2f * std::fabs(rf));
              }
            }
          } else {
            for (uint32_t t = 0; t < T; ++t) {
              double dot = 0.0, nr = 0.0, ng = 0.0, e2_f = 0.0, e2_b = 0.0, nb2 = 0.0;
              for (uint32_t r = 0; r < rows_sub; ++r) {
                const size_t idx = tm ? ((size_t)t * out_ld + r) : ((size_t)r * out_ld + t);
                const double rv = y_ref[idx];
                const double gv = y_got[idx];
                const double bv = bf16_to_f32_cpu(y_bf[idx]);
                assert(std::isfinite(gv) && std::isfinite(bv));
                dot += rv * gv;
                nr += rv * rv;
                ng += gv * gv;
                nb2 += bv * bv;
                e2_f += (gv - rv) * (gv - rv);
                e2_b += (bv - rv) * (bv - rv);
              }
              const double cos_f = dot / std::sqrt(nr * ng + 1e-30);
              const double rel_f = std::sqrt(e2_f / (nr + 1e-30));
              const double rel_b = std::sqrt(e2_b / (nr + 1e-30));
              assert(cos_f >= 0.9999 && rel_f <= 0.01 && rel_b <= 0.015 && nb2 > 0.0);
            }
          }
          // Check padded slots were not overwritten by WMMA tiles.
          if (tm) {
            for (uint32_t t = 0; t < T; ++t) {
              for (uint32_t r = rows_sub; r < out_ld; ++r) {
                uint32_t sentinel32 = 0;
                std::memcpy(&sentinel32, &y_got[(size_t)t * out_ld + r], 4u);
                assert(sentinel32 == 0x5A5A5A5Au);
                assert(y_bf[(size_t)t * out_ld + r] == 0x5A5Au);
              }
            }
          } else {
            for (uint32_t r = 0; r < rows_sub; ++r) {
              for (uint32_t t = T; t < out_ld; ++t) {
                uint32_t sentinel32 = 0;
                std::memcpy(&sentinel32, &y_got[(size_t)r * out_ld + t], 4u);
                assert(sentinel32 == 0x5A5A5A5Au);
                assert(y_bf[(size_t)r * out_ld + t] == 0x5A5Au);
              }
            }
          }
        }
      }
    }

    for (void* p : {(void*)d_wbf16, (void*)d_fp8, (void*)d_sc, (void*)d_x, (void*)d_y_ref,
                    (void*)d_y_got, (void*)d_y_bf16})
      (void)hipFree(p);
    std::printf("PASS: W2-4 matvec_fp8_g128_multix_hip scalar MIN_T=0 + BF16 WMMA MIN_T=4 parity\n");
  }

  // 17. W2-9: batch_head_rope_q8_tr_hip + flash_kernel direct E4M3 Q path vs BF16 Q path
  {
    const uint32_t n_head = 32u, head_dim = kFlashWidth, n_rot = 64u, sliding = 64u, ring = 64u;
    const RopeDerived rope{1.0f, 0.9f, 0.0f, 0.0f, 0.0f};
    const float scale = 1.0f / std::sqrt((float)head_dim);
    std::vector<uint8_t> h_raw((size_t)ring * kFlashRowBytes);
    std::vector<float> k_row(head_dim);
    for (uint32_t p = 0; p < ring; ++p) {
      for (uint32_t d = 0; d < head_dim; ++d)
        k_row[d] = std::sin((float)(p * 17u + d) * 0.023f) * 1.5f;
      kv_encode_fp8r_row(k_row.data(), h_raw.data() + (size_t)p * kFlashRowBytes);
    }
    std::vector<float> h_sinks(n_head);
    for (uint32_t h = 0; h < n_head; ++h) h_sinks[h] = -0.2f + 0.05f * (float)h;
    uint8_t* d_raw = nullptr;
    float* d_sinks = nullptr;
    assert(hipMalloc(&d_raw, h_raw.size()) == hipSuccess);
    assert(hipMalloc(&d_sinks, h_sinks.size() * 4u) == hipSuccess);
    assert(hipMemcpy(d_raw, h_raw.data(), h_raw.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);

    for (uint32_t nb : {6u, 32u}) {
      const uint32_t n = n_head * head_dim;
      std::vector<float> h_q((size_t)n * nb), h_q_f32_tm((size_t)nb * n);
      for (size_t i = 0; i < h_q.size(); ++i)
        h_q[i] = std::cos((float)(i % 499u) * 0.019f) * 2.2f;
      for (uint32_t d = 0; d < n; ++d)
        for (uint32_t t = 0; t < nb; ++t)
          h_q_f32_tm[(size_t)t * n + d] = h_q[(size_t)d * nb + t];

      float *d_q = nullptr, *d_q_f32_tm = nullptr, *d_qs = nullptr, *d_o_ref = nullptr,
            *d_o_got = nullptr;
      uint16_t* d_qtm = nullptr;
      uint8_t* d_q8 = nullptr;
      assert(hipMalloc(&d_q, h_q.size() * 4u) == hipSuccess);
      assert(hipMalloc(&d_q_f32_tm, h_q_f32_tm.size() * 4u) == hipSuccess);
      assert(hipMalloc(&d_qtm, (size_t)nb * n * 2u) == hipSuccess);
      assert(hipMalloc(&d_q8, (size_t)nb * n) == hipSuccess);
      assert(hipMalloc(&d_qs, (size_t)nb * n_head * 4u) == hipSuccess);
      assert(hipMalloc(&d_o_ref, (size_t)nb * n * 4u) == hipSuccess);
      assert(hipMalloc(&d_o_got, (size_t)nb * n * 4u) == hipSuccess);
      assert(hipMemcpy(d_q, h_q.data(), h_q.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_q_f32_tm, h_q_f32_tm.data(), h_q_f32_tm.size() * 4u,
                       hipMemcpyHostToDevice) == hipSuccess);

      std::vector<float> o_ref((size_t)nb * n), o_got((size_t)nb * n);

      // 17a: n_rot=0 bit-exact parity against direct F32 flash_kernel
      mqa_attend_flash_hip(d_q_f32_tm, d_raw, nullptr, nullptr, nullptr, 0u, d_sinks, d_o_ref, 0u,
                           nb, nb, 32u, sliding, ring, 0u, n_head, scale, nullptr,
                           /*q_bf16=*/false, nullptr, 0u, nullptr, 0u, 0u, nullptr);
      assert(batch_head_rope_q8_tr_hip(d_q, d_q8, d_qs, n_head, head_dim, /*n_rot=*/0u, 32u, rope,
                                       nb, nullptr));
      mqa_attend_flash_hip(d_q8, d_raw, nullptr, nullptr, nullptr, 0u, d_sinks, d_o_got, 0u, nb,
                           nb, 32u, sliding, ring, 0u, n_head, scale, nullptr, /*q_bf16=*/false,
                           nullptr, 0u, nullptr, 0u, 0u, d_qs);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(o_got.data(), d_o_got, o_got.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(std::memcmp(o_got.data(), o_ref.data(), o_ref.size() * 4u) == 0);

      // 17b & 17c: n_rot=64 element-wise Q RoPE+E4M3 parity & end-to-end flash consistency vs BF16 Q
      assert(batch_head_rms_rope_tr_hip(d_q, d_qtm, nullptr, n_head, head_dim, n_rot, 32u, rope,
                                        1e-6f, nb, nullptr, /*qrms=*/false));
      mqa_attend_flash_hip(d_qtm, d_raw, nullptr, nullptr, nullptr, 0u, d_sinks, d_o_ref, 0u, nb,
                           nb, 32u, sliding, ring, 0u, n_head, scale, nullptr, /*q_bf16=*/true,
                           nullptr, 0u, nullptr, 0u, 0u, nullptr);

      assert(batch_head_rope_q8_tr_hip(d_q, d_q8, d_qs, n_head, head_dim, n_rot, 32u, rope, nb,
                                       nullptr));
      mqa_attend_flash_hip(d_q8, d_raw, nullptr, nullptr, nullptr, 0u, d_sinks, d_o_got, 0u, nb,
                           nb, 32u, sliding, ring, 0u, n_head, scale, nullptr, /*q_bf16=*/false,
                           nullptr, 0u, nullptr, 0u, 0u, d_qs);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<uint16_t> h_qtm((size_t)nb * n);
      std::vector<uint8_t> h_q8((size_t)nb * n);
      std::vector<float> h_qs((size_t)nb * n_head);
      assert(hipMemcpy(h_qtm.data(), d_qtm, h_qtm.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_q8.data(), d_q8, h_q8.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_qs.data(), d_qs, h_qs.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(o_got.data(), d_o_got, o_got.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);

      for (uint32_t t = 0; t < nb; ++t) {
        for (uint32_t h = 0; h < n_head; ++h) {
          float amax_bf16 = 0.0f;
          for (uint32_t d = 0; d < head_dim; ++d) {
            const float rv = bf16_to_f32_cpu(h_qtm[((size_t)t * n_head + h) * head_dim + d]);
            amax_bf16 = std::max(amax_bf16, std::fabs(rv));
          }
          const float sc = h_qs[(size_t)t * n_head + h];
          const float exp_sc = amax_bf16 * (1.0f / 448.0f);
          assert(std::fabs(sc - exp_sc) <= 0.01f * exp_sc + 1e-6f);
          for (uint32_t d = 0; d < head_dim; ++d) {
            const size_t idx = ((size_t)t * n_head + h) * head_dim + d;
            const float ref_v = bf16_to_f32_cpu(h_qtm[idx]);
            const float got_v = e4m3_to_f32_cpu(h_q8[idx]) * sc;
            assert(std::fabs(got_v - ref_v) <= 0.08f * std::fabs(ref_v) + 0.02f * amax_bf16);
          }
        }
      }

      float max_diff = 0.0f;
      for (size_t i = 0; i < o_ref.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(o_got[i] - o_ref[i]));
      assert(max_diff < 1e-1f);

      for (void* p : {(void*)d_q, (void*)d_q_f32_tm, (void*)d_qtm, (void*)d_q8, (void*)d_qs,
                      (void*)d_o_ref, (void*)d_o_got})
        (void)hipFree(p);
    }
    (void)hipFree(d_raw);
    (void)hipFree(d_sinks);
    std::printf("PASS: W2-9 batch_head_rope_q8_tr_hip + flash_kernel E4M3 Q parity\n");
  }

  // 18. W2-8: Narrow batch_rms_norm_hip + fused MoE gate+up expert_gemm_wmma_hip tiles2
  {
    const uint32_t dim = 5120u;
    std::vector<float> h_w32(dim);
    std::vector<uint16_t> h_wbf16(dim);
    for (uint32_t i = 0; i < dim; ++i) {
      h_w32[i] = 0.7f + 0.4f * std::sin((float)i * 0.011f);
      h_wbf16[i] = f32_to_bf16_cpu(h_w32[i]);
    }
    float* d_w32 = nullptr;
    uint16_t* d_wbf16 = nullptr;
    assert(hipMalloc(&d_w32, (size_t)dim * 4u) == hipSuccess);
    assert(hipMalloc(&d_wbf16, (size_t)dim * 2u) == hipSuccess);
    assert(hipMemcpy(d_w32, h_w32.data(), (size_t)dim * 4u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_wbf16, h_wbf16.data(), (size_t)dim * 2u, hipMemcpyHostToDevice) == hipSuccess);

    for (uint32_t nb : {1u, 5u, 6u, 16u}) {
      std::vector<float> h_x((size_t)dim * nb);
      for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = std::cos((float)(i % 613u) * 0.037f) * 2.0f;
      float *d_x = nullptr, *d_out = nullptr;
      assert(hipMalloc(&d_x, h_x.size() * 4u) == hipSuccess);
      assert(hipMalloc(&d_out, h_x.size() * 4u) == hipSuccess);
      assert(hipMemcpy(d_x, h_x.data(), h_x.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);

      for (int use_bf16 : {0, 1}) {
        batch_rms_norm_hip(d_x, use_bf16 ? nullptr : d_w32, use_bf16 ? d_wbf16 : nullptr, d_out,
                           dim, nb, 1e-6f, nullptr);
        assert(hipDeviceSynchronize() == hipSuccess);
        std::vector<float> h_got(h_x.size());
        assert(hipMemcpy(h_got.data(), d_out, h_got.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess);
        float max_diff = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
          double ss = 0.0;
          for (uint32_t d = 0; d < dim; ++d) {
            const float v = h_x[(size_t)d * nb + b];
            ss += (double)v * (double)v;
          }
          const float inv = (float)(1.0 / std::sqrt(ss / (double)dim + 1e-6));
          for (uint32_t d = 0; d < dim; ++d) {
            const float wv = use_bf16 ? bf16_to_f32_cpu(h_wbf16[d]) : h_w32[d];
            const float ref = h_x[(size_t)d * nb + b] * inv * wv;
            max_diff = std::max(max_diff, std::fabs(h_got[(size_t)d * nb + b] - ref));
          }
        }
        assert(max_diff < 1e-5f);
      }
      (void)hipFree(d_x);
      (void)hipFree(d_out);
    }
    (void)hipFree(d_w32);
    (void)hipFree(d_wbf16);

    // Fused gate+up expert_gemm_wmma_hip tiles2 bit-identical parity
    expert_set_plane_layout_colgroup(true);
    expert_set_wire_format(6u);
    expert_set_recon_tiles(0u);
    const uint32_t rows = 128u, cols = 256u, nt = 6u;
    const size_t code_bytes = (size_t)rows * (cols / 2u * 5u / 8u);
    const size_t field_bytes = (size_t)rows * (cols / 16u * 6u / 8u);
    std::vector<uint8_t> h_code0(code_bytes, 0x3Au), h_code1(code_bytes, 0x51u);
    std::vector<uint8_t> h_fld0(field_bytes, 0x12u), h_fld1(field_bytes, 0x24u);
    std::vector<uint16_t> h_rs0(rows), h_rs1(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      h_rs0[r] = f32_to_bf16_cpu(0.5f + 0.005f * (float)r);
      h_rs1[r] = f32_to_bf16_cpu(0.4f + 0.004f * (float)(rows - 1u - r));
    }
    std::vector<uint8_t> h_x8((size_t)nt * cols);
    for (size_t i = 0; i < h_x8.size(); ++i) h_x8[i] = (uint8_t)(0x30u + (i % 7u));
    std::vector<float> h_xs((size_t)nt * (cols >> 7), 0.25f);
    std::vector<uint32_t> h_cb(2048u, 0x38383838u);  // 4x E4M3 1.0f

    uint8_t *d_c0 = nullptr, *d_c1 = nullptr, *d_f0 = nullptr, *d_f1 = nullptr, *d_x8 = nullptr;
    uint16_t *d_r0 = nullptr, *d_r1 = nullptr;
    float *d_xs = nullptr, *d_cb = nullptr;
    void *d_yg_ref = nullptr, *d_yu_ref = nullptr, *d_yg_got = nullptr, *d_yu_got = nullptr;
    ExpertTile *d_t0 = nullptr, *d_t1 = nullptr;
    assert(hipMalloc(&d_c0, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_c1, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_f0, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_f1, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_r0, rows * 2u) == hipSuccess);
    assert(hipMalloc(&d_r1, rows * 2u) == hipSuccess);
    assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
    assert(hipMalloc(&d_xs, h_xs.size() * 4u) == hipSuccess);
    assert(hipMalloc(&d_cb, h_cb.size() * 4u) == hipSuccess);
    assert(hipMalloc(&d_yg_ref, (size_t)rows * nt * 4u) == hipSuccess);
    assert(hipMalloc(&d_yu_ref, (size_t)rows * nt * 4u) == hipSuccess);
    assert(hipMalloc(&d_yg_got, (size_t)rows * nt * 4u) == hipSuccess);
    assert(hipMalloc(&d_yu_got, (size_t)rows * nt * 4u) == hipSuccess);
    assert(hipMalloc(&d_t0, 2u * sizeof(ExpertTile)) == hipSuccess);
    assert(hipMalloc(&d_t1, 2u * sizeof(ExpertTile)) == hipSuccess);

    assert(hipMemcpy(d_c0, h_code0.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_c1, h_code1.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_f0, h_fld0.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_f1, h_fld1.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_r0, h_rs0.data(), rows * 2u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_r1, h_rs1.data(), rows * 2u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * 4u, hipMemcpyHostToDevice) == hipSuccess);

    for (bool y_bf16 : {false, true}) {
      ExpertTile ht0[2]{};
      ExpertTile ht1[2]{};
      ht0[0] = {d_c0, d_f0, d_r0, nullptr, d_yg_ref, nt, nt};
      ht0[1].nt = 0u;
      ht1[0] = {d_c1, d_f1, d_r1, nullptr, d_yu_ref, nt, nt};
      ht1[1].nt = 0u;
      assert(hipMemcpy(d_t0, ht0, sizeof(ht0), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_t1, ht1, sizeof(ht1), hipMemcpyHostToDevice) == hipSuccess);
      expert_gemm_wmma_hip(d_t0, 2u, nt, d_x8, d_xs, d_cb, rows, cols, 1.0f, nullptr, y_bf16, false);
      expert_gemm_wmma_hip(d_t1, 2u, nt, d_x8, d_xs, d_cb, rows, cols, 1.0f, nullptr, y_bf16, false);

      ht0[0].y = d_yg_got;
      ht1[0].y = d_yu_got;
      assert(hipMemcpy(d_t0, ht0, sizeof(ht0), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_t1, ht1, sizeof(ht1), hipMemcpyHostToDevice) == hipSuccess);
      expert_gemm_wmma_hip(d_t0, 2u, nt, d_x8, d_xs, d_cb, rows, cols, 1.0f, nullptr, y_bf16,
                           false, d_t1);
      assert(hipDeviceSynchronize() == hipSuccess);

      const size_t yb = (size_t)rows * nt * (y_bf16 ? 2u : 4u);
      std::vector<uint8_t> g_r(yb), u_r(yb), g_g(yb), u_g(yb);
      assert(hipMemcpy(g_r.data(), d_yg_ref, yb, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(u_r.data(), d_yu_ref, yb, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(g_g.data(), d_yg_got, yb, hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(u_g.data(), d_yu_got, yb, hipMemcpyDeviceToHost) == hipSuccess);
      assert(std::memcmp(g_r.data(), g_g.data(), yb) == 0);
      assert(std::memcmp(u_r.data(), u_g.data(), yb) == 0);
    }
    for (void* p : {(void*)d_c0, (void*)d_c1, (void*)d_f0, (void*)d_f1, (void*)d_r0, (void*)d_r1,
                    (void*)d_x8, (void*)d_xs, (void*)d_cb, d_yg_ref, d_yu_ref, d_yg_got, d_yu_got,
                    (void*)d_t0, (void*)d_t1})
      (void)hipFree(p);
    std::printf("PASS: W2-8 narrow batch_rms_norm_hip + fused MoE gate+up parity\n");
  }

  // 19. Track 68B: Q2P875_Q4 64B XOR swizzle + AFF_Q2_DIRECT_B=1 vs 0 + AFF_MOE_GU_Z_OUTER=1 vs 0
  {
    assert(hipSetDevice(0) == hipSuccess);
    auto save_env = [](const char* k) -> std::pair<bool, std::string> {
      const char* v = std::getenv(k);
      return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
    };
    struct EnvGuard {
      bool prev_cg;
      uint32_t prev_fmt, prev_rc;
      std::pair<bool, std::string> q2ps, q2db, zo, v2, bv2, ch, pm;
      ~EnvGuard() {
        expert_set_plane_layout_colgroup(prev_cg);
        expert_set_wire_format(prev_fmt);
        expert_set_recon_tiles(prev_rc);
        expert_set_q2_preshuffle(-1);
        auto put = [](const char* k, const std::pair<bool, std::string>& s) {
          if (s.first) ::setenv(k, s.second.c_str(), 1);
          else ::unsetenv(k);
        };
        put("AFF_Q2_PRESHUFFLE", q2ps);
        put("AFF_Q2_DIRECT_B", q2db);
        put("AFF_MOE_GU_Z_OUTER", zo);
        put("AFF_EXPERT_DECODE_V2", v2);
        put("AFF_EXPERT_BUF_V2", bv2);
        put("AFF_GFX12_CACHE_HINTS", ch);
        put("AFF_POOLED_MALL_MULTI", pm);
      }
    } guard{
        expert_planes_are_colgroup_major(),
        expert_wire_format(),
        expert_recon_tiles(),
        save_env("AFF_Q2_PRESHUFFLE"),
        save_env("AFF_Q2_DIRECT_B"),
        save_env("AFF_MOE_GU_Z_OUTER"),
        save_env("AFF_EXPERT_DECODE_V2"),
        save_env("AFF_EXPERT_BUF_V2"),
        save_env("AFF_GFX12_CACHE_HINTS"),
        save_env("AFF_POOLED_MALL_MULTI"),
    };

    // Test 19 intentionally exercises non-preshuffled colgroup TR=1 vs row-major TR=0.
    expert_set_q2_preshuffle(0);
    expert_set_wire_format(6u);  // kFmtQuad2S (AFF_Q2P875_Q4)
    expert_set_recon_tiles(0u);
    ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);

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
    float* d_cb = nullptr;
    assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
           hipSuccess);

    constexpr uint32_t max_nt = 128u;
    constexpr uint32_t chunk_tok = 160u;
    const float wscale = 0.625f;
    struct Q2Shape {
      uint32_t rows;
      uint32_t cols;
    };
    const Q2Shape shapes[] = {
        {144u, 512u},
        {128u, 1024u},
    };
    const uint32_t nt_list[] = {1u, 5u, 16u, 32u, 64u, 128u};

    for (const Q2Shape& sh : shapes) {
      const uint32_t rows = sh.rows, cols = sh.cols, sc_cols = cols >> 7;
      const size_t code_bytes = (size_t)rows * (cols / 2u * 5u / 8u);
      const size_t field_bytes = (size_t)rows * (cols / 16u * 6u / 8u);

      std::vector<uint8_t> h_cg_rm(code_bytes), h_fg_rm(field_bytes);
      std::vector<uint8_t> h_cu_rm(code_bytes), h_fu_rm(field_bytes);
      for (size_t i = 0; i < code_bytes; ++i) {
        h_cg_rm[i] = (uint8_t)((i * 73u + rows + 19u) & 0xFFu);
        h_cu_rm[i] = (uint8_t)((i * 59u + rows + 41u) & 0xFFu);
      }
      for (size_t i = 0; i < field_bytes; ++i) {
        h_fg_rm[i] = (uint8_t)((i * 41u + rows + 7u) & 0xFFu);
        h_fu_rm[i] = (uint8_t)((i * 37u + rows + 13u) & 0xFFu);
      }
      std::vector<uint8_t> h_cg_tr(code_bytes), h_fg_tr(field_bytes);
      std::vector<uint8_t> h_cu_tr(code_bytes), h_fu_tr(field_bytes);
      expert_transpose_plane_host(h_cg_rm.data(), h_fg_rm.data(), h_cg_tr.data(), h_fg_tr.data(),
                                  rows, cols);
      expert_transpose_plane_host(h_cu_rm.data(), h_fu_rm.data(), h_cu_tr.data(), h_fu_tr.data(),
                                  rows, cols);

      std::vector<uint16_t> h_rsg(rows), h_rsu(rows);
      for (uint32_t r = 0; r < rows; ++r) {
        const float vg = 0.5f + 0.01f * (float)(r % 29u);
        const float vu = 0.4f + 0.01f * (float)((rows - 1u - r) % 31u);
        h_rsg[r] = f32_to_bf16_cpu((r & 1u) ? -vg : vg);
        h_rsu[r] = f32_to_bf16_cpu((r & 1u) ? vu : -vu);
      }

      // CPU dequantize weights for gate and up
      auto dequant_q2 = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& fields,
                            std::vector<float>& out_w) {
        const uint32_t cbr = cols / 2u * 5u / 8u;
        const uint32_t fbr = cols / 16u * 6u / 8u;
        out_w.resize((size_t)rows * cols);
        for (uint32_t r = 0; r < rows; ++r) {
          const uint8_t* crow = codes.data() + (size_t)r * cbr;
          const uint8_t* frow = fields.data() + (size_t)r * fbr;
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
                out_w[(size_t)r * cols + b * 16u + i * 4u + p] =
                    e4m3_to_f32_cpu((uint8_t)((q >> (8u * p)) & 0xFFu));
              }
            }
          }
        }
      };
      std::vector<float> h_wg_f32, h_wu_f32;
      dequant_q2(h_cg_rm, h_fg_rm, h_wg_f32);
      dequant_q2(h_cu_rm, h_fu_rm, h_wu_f32);

      std::vector<uint8_t> h_x8((size_t)chunk_tok * cols);
      std::vector<float> h_xs((size_t)chunk_tok * sc_cols);
      for (uint32_t t = 0; t < chunk_tok; ++t) {
        for (uint32_t c = 0; c < cols; ++c) {
          const uint32_t sign = ((t + c * 3u) & 1u) << 7;
          const uint32_t ex = 4u + ((t * 3u + c) % 4u);
          const uint32_t mn = (t * 7u + c * 5u) & 7u;
          h_x8[(size_t)t * cols + c] = (uint8_t)(sign | (ex << 3) | mn);
        }
        for (uint32_t kb = 0; kb < sc_cols; ++kb) {
          h_xs[(size_t)t * sc_cols + kb] = 0.25f + 0.125f * (float)((t + kb) % 5u);
        }
      }
      std::vector<uint32_t> h_tok(max_nt);
      for (uint32_t i = 0; i < max_nt; ++i) h_tok[i] = (i * 13u + 7u) % chunk_tok;

      uint8_t *d_cg_rm = nullptr, *d_fg_rm = nullptr, *d_cu_rm = nullptr, *d_fu_rm = nullptr;
      uint8_t *d_cg_tr = nullptr, *d_fg_tr = nullptr, *d_cu_tr = nullptr, *d_fu_tr = nullptr;
      uint8_t* d_x8 = nullptr;
      uint16_t *d_rsg = nullptr, *d_rsu = nullptr;
      float* d_xs = nullptr;
      uint32_t* d_tok = nullptr;
      void *d_yg_ref = nullptr, *d_yu_ref = nullptr, *d_yg_got = nullptr, *d_yu_got = nullptr;
      ExpertTile *d_tg = nullptr, *d_tu = nullptr;
      const size_t y_bytes_max = (size_t)rows * max_nt * sizeof(float);

      assert(hipMalloc(&d_cg_rm, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fg_rm, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_cu_rm, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fu_rm, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_cg_tr, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fg_tr, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_cu_tr, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fu_tr, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_rsg, rows * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_rsu, rows * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
      assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_yg_ref, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_yu_ref, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_yg_got, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_yu_got, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_tg, 4u * sizeof(ExpertTile)) == hipSuccess);
      assert(hipMalloc(&d_tu, 4u * sizeof(ExpertTile)) == hipSuccess);

      assert(hipMemcpy(d_cg_rm, h_cg_rm.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fg_rm, h_fg_rm.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_cu_rm, h_cu_rm.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fu_rm, h_fu_rm.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_cg_tr, h_cg_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fg_tr, h_fg_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_cu_tr, h_cu_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fu_tr, h_fu_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_rsg, h_rsg.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_rsu, h_rsu.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t),
                       hipMemcpyHostToDevice) == hipSuccess);

      std::vector<uint8_t> ref_g(y_bytes_max), ref_u(y_bytes_max), got_g(y_bytes_max),
          got_u(y_bytes_max);

      for (int buf_v2 : {0, 1}) {
        ::setenv("AFF_EXPERT_DECODE_V2", buf_v2 ? "1" : "0", 1);
        ::setenv("AFF_EXPERT_BUF_V2", buf_v2 ? "1" : "0", 1);
        ::setenv("AFF_GFX12_CACHE_HINTS", buf_v2 ? "1" : "0", 1);
        for (uint32_t nt : nt_list) {
          for (bool y_bf16 : {false, true}) {
            const size_t yb = (size_t)rows * nt * (y_bf16 ? sizeof(uint16_t) : sizeof(float));
            for (bool use_tiles2 : {false, true}) {
              auto run_q2 = [&](bool tr_layout, int direct_b, int z_outer, bool use_tok, void* yg,
                                void* yu, std::vector<uint8_t>& og, std::vector<uint8_t>& ou) {
                expert_set_plane_layout_colgroup(tr_layout);
                ::setenv("AFF_Q2_DIRECT_B", direct_b ? "1" : "0", 1);
                ::setenv("AFF_MOE_GU_Z_OUTER", z_outer ? "1" : "0", 1);
                const uint32_t ld = nt | kExpertTileCachePooledBit;
                ExpertTile hg[2]{};
                ExpertTile hu[2]{};
                hg[0] = {tr_layout ? d_cg_tr : d_cg_rm, tr_layout ? d_fg_tr : d_fg_rm, d_rsg,
                         use_tok ? d_tok : nullptr, yg, nt, ld};
                hg[1].nt = 0u;
                hu[0] = {tr_layout ? d_cu_tr : d_cu_rm, tr_layout ? d_fu_tr : d_fu_rm, d_rsu,
                         use_tok ? d_tok : nullptr, yu, nt, ld};
                hu[1].nt = 0u;
                assert(hipMemset(yg, 0x33, yb) == hipSuccess);
                assert(hipMemcpy(d_tg, hg, sizeof(hg), hipMemcpyHostToDevice) == hipSuccess);
                if (use_tiles2) {
                  assert(hipMemset(yu, 0x77, yb) == hipSuccess);
                  assert(hipMemcpy(d_tu, hu, sizeof(hu), hipMemcpyHostToDevice) == hipSuccess);
                }
                expert_gemm_wmma_hip(d_tg, 2u, nt, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                                     y_bf16, false, use_tiles2 ? d_tu : nullptr, AFF_Q2P875_Q4);
                assert(hipDeviceSynchronize() == hipSuccess);
                assert(hipGetLastError() == hipSuccess);
                assert(hipMemcpy(og.data(), yg, yb, hipMemcpyDeviceToHost) == hipSuccess);
                if (use_tiles2) {
                  assert(hipMemcpy(ou.data(), yu, yb, hipMemcpyDeviceToHost) == hipSuccess);
                }
              };

              for (bool use_tok : {false, true}) {
                // Baseline: TR=0, DIRECT_B=0, Z_OUTER=0
                run_q2(false, 0, 0, use_tok, d_yg_ref, d_yu_ref, ref_g, ref_u);
                // TR=1, DIRECT_B=0, Z_OUTER=0 (tests 64B XOR swizzle across all NTs vs TR=0)
                run_q2(true, 0, 0, use_tok, d_yg_got, d_yu_got, got_g, got_u);
                assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
                if (use_tiles2) assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);

                // TR=1, DIRECT_B=1, Z_OUTER=0 (tests Q2_DIRECT_B independently of Z_OUTER)
                run_q2(true, 1, 0, use_tok, d_yg_got, d_yu_got, got_g, got_u);
                assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
                if (use_tiles2) assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);

                // TR=1, DIRECT_B=1, Z_OUTER=1 (tests Q2_DIRECT_B + Z_OUTER + 64B XOR swizzle)
                run_q2(true, 1, 1, use_tok, d_yg_got, d_yu_got, got_g, got_u);
                assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
                if (use_tiles2) assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);

                // TR=0, DIRECT_B=1, Z_OUTER=1 (tests Q2_DIRECT_B on row-major too)
                run_q2(false, 1, 1, use_tok, d_yg_got, d_yu_got, got_g, got_u);
                assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
                if (use_tiles2) assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);
              }

              // Check final got_g (from use_tok=true, y_bf16=false) against CPU reference once
              if (!y_bf16 && buf_v2 == 1 && !use_tiles2) {
                const float* g_ptr = reinterpret_cast<const float*>(got_g.data());
                for (uint32_t r : {0u, 17u, rows - 1u}) {
                  const float rs = bf16_to_f32_cpu(h_rsg[r]) * wscale;
                  for (uint32_t t = 0; t < nt; t += (nt > 8u ? 11u : 1u)) {
                    const uint32_t tid = h_tok[t];
                    double acc = 0.0;
                    for (uint32_t kb = 0; kb < sc_cols; ++kb) {
                      double blk = 0.0;
                      for (uint32_t c = kb * 128u; c < (kb + 1u) * 128u; ++c) {
                        blk += (double)h_wg_f32[(size_t)r * cols + c] *
                               (double)e4m3_to_f32_cpu(h_x8[(size_t)tid * cols + c]);
                      }
                      acc += blk * (double)h_xs[(size_t)tid * sc_cols + kb];
                    }
                    const float ref = (float)(acc * (double)rs);
                    assert(std::fabs(g_ptr[(size_t)r * nt + t] - ref) < 2e-2f);
                  }
                }
              }
            }
          }
        }

        // Multi-tile 4-slot Q2 padded tiles2 check (blockIdx.z > 0 active + nt=0 pads)
        for (uint32_t nt_b : {16u, 32u}) {
          const uint32_t nt_a = 5u;
          const uint32_t ld_tot = nt_a + nt_b;
          const size_t yb = (size_t)rows * ld_tot * sizeof(uint16_t);
          auto run_q2_multi = [&](int direct_b, int z_outer, void* yg, void* yu,
                                  std::vector<uint8_t>& og, std::vector<uint8_t>& ou) {
            expert_set_plane_layout_colgroup(true);
            ::setenv("AFF_Q2_DIRECT_B", direct_b ? "1" : "0", 1);
            ::setenv("AFF_MOE_GU_Z_OUTER", z_outer ? "1" : "0", 1);
            ExpertTile hg[4]{};
            ExpertTile hu[4]{};
            hg[0] = {d_cg_tr, d_fg_tr, d_rsg, d_tok, yg, nt_a, ld_tot | kExpertTileCachePooledBit};
            hg[2] = {d_cg_tr, d_fg_tr, d_rsg, d_tok + nt_a,
                     static_cast<uint16_t*>(yg) + nt_a, nt_b, ld_tot};
            hu[0] = {d_cu_tr, d_fu_tr, d_rsu, d_tok, yu, nt_a, ld_tot | kExpertTileCachePooledBit};
            hu[2] = {d_cu_tr, d_fu_tr, d_rsu, d_tok + nt_a,
                     static_cast<uint16_t*>(yu) + nt_a, nt_b, ld_tot};
            assert(hipMemset(yg, 0x22, yb) == hipSuccess);
            assert(hipMemset(yu, 0x44, yb) == hipSuccess);
            assert(hipMemcpy(d_tg, hg, sizeof(hg), hipMemcpyHostToDevice) == hipSuccess);
            assert(hipMemcpy(d_tu, hu, sizeof(hu), hipMemcpyHostToDevice) == hipSuccess);
            expert_gemm_wmma_hip(d_tg, 4u, std::max(nt_a, nt_b), d_x8, d_xs, d_cb, rows, cols,
                                 wscale, nullptr, true, false, d_tu, AFF_Q2P875_Q4);
            assert(hipDeviceSynchronize() == hipSuccess);
            assert(hipGetLastError() == hipSuccess);
            assert(hipMemcpy(og.data(), yg, yb, hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(ou.data(), yu, yb, hipMemcpyDeviceToHost) == hipSuccess);
          };
          run_q2_multi(0, 0, d_yg_ref, d_yu_ref, ref_g, ref_u);
          run_q2_multi(1, 1, d_yg_got, d_yu_got, got_g, got_u);
          assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
          assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);
        }
      }

      for (void* p : {(void*)d_cg_rm, (void*)d_fg_rm, (void*)d_cu_rm, (void*)d_fu_rm,
                      (void*)d_cg_tr, (void*)d_fg_tr, (void*)d_cu_tr, (void*)d_fu_tr,
                      (void*)d_rsg, (void*)d_rsu, (void*)d_x8, (void*)d_xs, (void*)d_tok,
                      d_yg_ref, d_yu_ref, d_yg_got, d_yu_got, (void*)d_tg, (void*)d_tu})
        (void)hipFree(p);
    }
    (void)hipFree(d_cb);
    std::printf("PASS: Q2P875_Q4 64B XOR swizzle + AFF_Q2_DIRECT_B=1 vs 0 + AFF_MOE_GU_Z_OUTER=1 vs 0 (memcmp==0, nt=1..128)\n");
  }

  // 20. Track 68B: AFF_SWIGLU_NARROW_TOK=1 vs 0 (memcmp == 0 on out and scales)
  {
    assert(hipSetDevice(0) == hipSuccess);
    auto save_env = [](const char* k) -> std::pair<bool, std::string> {
      const char* v = std::getenv(k);
      return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
    };
    struct EnvGuard {
      std::pair<bool, std::string> sn, had, dpp;
      ~EnvGuard() {
        auto put = [](const char* k, const std::pair<bool, std::string>& s) {
          if (s.first) ::setenv(k, s.second.c_str(), 1);
          else ::unsetenv(k);
        };
        put("AFF_SWIGLU_NARROW_TOK", sn);
        put("AFF_HADAMARD_ROT", had);
        put("AFF_EXPERT_HAD32_DPP", dpp);
      }
    } guard{
        save_env("AFF_SWIGLU_NARROW_TOK"),
        save_env("AFF_HADAMARD_ROT"),
        save_env("AFF_EXPERT_HAD32_DPP"),
    };
    ::setenv("AFF_HADAMARD_ROT", "0", 1);

    for (uint32_t dim : {512u, 1152u, 2048u}) {
      const uint32_t nkb = dim >> 7;
      for (uint32_t total : {1u, 6u, 8u, 13u, 36u, 48u, 64u}) {
        const size_t gu_elems = (size_t)dim * total;
        const size_t out_bytes = (size_t)total * dim;
        const size_t sc_elems = (size_t)total * nkb;
        std::vector<uint16_t> h_g(gu_elems), h_u(gu_elems);
        std::vector<float> h_w(total);
        for (uint32_t k = 0; k < dim; ++k) {
          for (uint32_t sl = 0; sl < total; ++sl) {
            const size_t idx = (size_t)k * total + sl;
            if ((k >> 7) == 0u && sl == 0u && total > 1u) {
              // Exercise zero-band -> scale == 1.0f branch on slot 0 band 0.
              h_g[idx] = 0u;
              h_u[idx] = 0u;
            } else {
              h_g[idx] = f32_to_bf16_cpu(std::sin((float)(idx % 311u) * 0.047f) * 8.5f);
              h_u[idx] = f32_to_bf16_cpu(std::cos((float)(idx % 257u) * 0.053f) * 8.5f);
            }
          }
        }
        for (uint32_t sl = 0; sl < total; ++sl) {
          h_w[sl] = 0.25f + 0.125f * (float)(sl % 7u);
        }

        uint16_t *d_g = nullptr, *d_u = nullptr;
        float *d_w = nullptr, *d_s_ref = nullptr, *d_s_got = nullptr;
        uint8_t *d_o_ref = nullptr, *d_o_got = nullptr;
        assert(hipMalloc(&d_g, gu_elems * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_u, gu_elems * sizeof(uint16_t)) == hipSuccess);
        assert(hipMalloc(&d_w, total * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_o_ref, out_bytes) == hipSuccess);
        assert(hipMalloc(&d_o_got, out_bytes) == hipSuccess);
        assert(hipMalloc(&d_s_ref, sc_elems * sizeof(float)) == hipSuccess);
        assert(hipMalloc(&d_s_got, sc_elems * sizeof(float)) == hipSuccess);

        assert(hipMemcpy(d_g, h_g.data(), gu_elems * sizeof(uint16_t), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_u, h_u.data(), gu_elems * sizeof(uint16_t), hipMemcpyHostToDevice) ==
               hipSuccess);
        assert(hipMemcpy(d_w, h_w.data(), total * sizeof(float), hipMemcpyHostToDevice) ==
               hipSuccess);

        for (bool use_w : {false, true}) {
          for (float limit : {0.0f, 7.0f}) {
            assert(hipMemset(d_o_ref, 0xAA, out_bytes) == hipSuccess);
            assert(hipMemset(d_o_got, 0x55, out_bytes) == hipSuccess);
            assert(hipMemset(d_s_ref, 0, sc_elems * sizeof(float)) == hipSuccess);
            assert(hipMemset(d_s_got, 0, sc_elems * sizeof(float)) == hipSuccess);

            ::setenv("AFF_SWIGLU_NARROW_TOK", "0", 1);
            expert_swiglu_quant_hip(d_g, d_u, use_w ? d_w : nullptr, d_o_ref, d_s_ref, dim,
                                    total, limit, nullptr, false);
            ::setenv("AFF_SWIGLU_NARROW_TOK", "1", 1);
            expert_swiglu_quant_hip(d_g, d_u, use_w ? d_w : nullptr, d_o_got, d_s_got, dim,
                                    total, limit, nullptr, false);
            assert(hipDeviceSynchronize() == hipSuccess);
            assert(hipGetLastError() == hipSuccess);

            std::vector<uint8_t> o_ref(out_bytes), o_got(out_bytes);
            std::vector<float> s_ref(sc_elems), s_got(sc_elems);
            assert(hipMemcpy(o_ref.data(), d_o_ref, out_bytes, hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(o_got.data(), d_o_got, out_bytes, hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(s_ref.data(), d_s_ref, sc_elems * sizeof(float),
                             hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(s_got.data(), d_s_got, sc_elems * sizeof(float),
                             hipMemcpyDeviceToHost) == hipSuccess);
            assert(std::memcmp(o_ref.data(), o_got.data(), out_bytes) == 0);
            assert(std::memcmp(s_ref.data(), s_got.data(), sc_elems * sizeof(float)) == 0);
          }
        }

        for (void* p : {(void*)d_g, (void*)d_u, (void*)d_w, (void*)d_o_ref, (void*)d_o_got,
                        (void*)d_s_ref, (void*)d_s_got})
          (void)hipFree(p);
      }
    }
    std::printf("PASS: AFF_SWIGLU_NARROW_TOK=1 vs 0 (memcmp==0, dim=512/1152/2048, total=1..64)\n");
  }

  // 21. Round 2A: Q2P875_Q4 load-time WMMA-lane preshuffle (AFF_Q2_PRESHUFFLE=1 vs 0)
  // Bit-identical (memcmp == 0) across NT=1(DIRECT_B 0/1),2,4,8, bf16/f32, BUF_V2, cache_pooled,
  // tok!=null/null, partial MT=2 rows (192), padded multi-tile + recon_tiles, and TP=2 shards.
  {
    assert(hipSetDevice(0) == hipSuccess);
    auto save_env = [](const char* k) -> std::pair<bool, std::string> {
      const char* v = std::getenv(k);
      return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
    };
    struct Q2PsEnvGuard {
      bool prev_cg;
      uint32_t prev_fmt, prev_rc;
      std::pair<bool, std::string> q2ps, q2db, zo, v2, bv2, ch, pm;
      ~Q2PsEnvGuard() {
        expert_set_plane_layout_colgroup(prev_cg);
        expert_set_wire_format(prev_fmt);
        expert_set_recon_tiles(prev_rc);
        expert_set_q2_preshuffle(-1);
        auto put = [](const char* k, const std::pair<bool, std::string>& s) {
          if (s.first) ::setenv(k, s.second.c_str(), 1);
          else ::unsetenv(k);
        };
        put("AFF_Q2_PRESHUFFLE", q2ps);
        put("AFF_Q2_DIRECT_B", q2db);
        put("AFF_MOE_GU_Z_OUTER", zo);
        put("AFF_EXPERT_DECODE_V2", v2);
        put("AFF_EXPERT_BUF_V2", bv2);
        put("AFF_GFX12_CACHE_HINTS", ch);
        put("AFF_POOLED_MALL_MULTI", pm);
      }
    } guard{
        expert_planes_are_colgroup_major(),
        expert_wire_format(),
        expert_recon_tiles(),
        save_env("AFF_Q2_PRESHUFFLE"),
        save_env("AFF_Q2_DIRECT_B"),
        save_env("AFF_MOE_GU_Z_OUTER"),
        save_env("AFF_EXPERT_DECODE_V2"),
        save_env("AFF_EXPERT_BUF_V2"),
        save_env("AFF_GFX12_CACHE_HINTS"),
        save_env("AFF_POOLED_MALL_MULTI"),
    };

    expert_set_plane_layout_colgroup(true);
    expert_set_wire_format(6u);  // kFmtQuad2S (AFF_Q2P875_Q4)
    expert_set_recon_tiles(0u);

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
    float* d_cb = nullptr;
    assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
           hipSuccess);

    constexpr uint32_t max_nt = 130u;
    constexpr uint32_t chunk_tok = 160u;
    const float wscale = 0.625f;
    struct Q2PsShape {
      uint32_t rows;
      uint32_t cols;
    };
    const Q2PsShape shapes[] = {
        {256u, 256u},
        {256u, 512u},
        {192u, 256u},
    };
    const uint32_t nt_list[] = {1u, 2u, 5u, 8u, 16u, 33u, 64u, 130u};

    for (const Q2PsShape& sh : shapes) {
      const uint32_t rows = sh.rows, cols = sh.cols, sc_cols = cols >> 7;
      const size_t code_bytes = (size_t)rows * (cols / 2u * 5u / 8u);
      const size_t field_bytes = (size_t)rows * (cols / 16u * 6u / 8u);

      std::vector<uint8_t> h_cg_rm(code_bytes), h_fg_rm(field_bytes);
      std::vector<uint8_t> h_cu_rm(code_bytes), h_fu_rm(field_bytes);
      for (size_t i = 0; i < code_bytes; ++i) {
        h_cg_rm[i] = (uint8_t)((i * 73u + rows + 19u) & 0xFFu);
        h_cu_rm[i] = (uint8_t)((i * 59u + rows + 41u) & 0xFFu);
      }
      for (size_t i = 0; i < field_bytes; ++i) {
        h_fg_rm[i] = (uint8_t)((i * 41u + rows + 7u) & 0xFFu);
        h_fu_rm[i] = (uint8_t)((i * 37u + rows + 13u) & 0xFFu);
      }

      std::vector<uint8_t> h_cg_tr(code_bytes), h_fg_tr(field_bytes);
      std::vector<uint8_t> h_cu_tr(code_bytes), h_fu_tr(field_bytes);
      std::vector<uint8_t> h_cg_ps(code_bytes), h_fg_ps(field_bytes);
      std::vector<uint8_t> h_cu_ps(code_bytes), h_fu_ps(field_bytes);

      expert_set_q2_preshuffle(0);
      expert_transpose_plane_host(h_cg_rm.data(), h_fg_rm.data(), h_cg_tr.data(), h_fg_tr.data(),
                                  rows, cols, AFF_Q2P875_Q4);
      expert_transpose_plane_host(h_cu_rm.data(), h_fu_rm.data(), h_cu_tr.data(), h_fu_tr.data(),
                                  rows, cols, AFF_Q2P875_Q4);
      expert_set_q2_preshuffle(1);
      expert_transpose_plane_host(h_cg_rm.data(), h_fg_rm.data(), h_cg_ps.data(), h_fg_ps.data(),
                                  rows, cols, AFF_Q2P875_Q4);
      expert_transpose_plane_host(h_cu_rm.data(), h_fu_rm.data(), h_cu_ps.data(), h_fu_ps.data(),
                                  rows, cols, AFF_Q2P875_Q4);

      std::vector<uint16_t> h_rsg(rows), h_rsu(rows);
      for (uint32_t r = 0; r < rows; ++r) {
        const float vg = 0.5f + 0.01f * (float)(r % 29u);
        const float vu = 0.4f + 0.01f * (float)((rows - 1u - r) % 31u);
        h_rsg[r] = f32_to_bf16_cpu((r & 1u) ? -vg : vg);
        h_rsu[r] = f32_to_bf16_cpu((r & 1u) ? vu : -vu);
      }

      auto dequant_q2 = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& fields,
                            std::vector<float>& out_w) {
        const uint32_t cbr = cols / 2u * 5u / 8u;
        const uint32_t fbr = cols / 16u * 6u / 8u;
        out_w.resize((size_t)rows * cols);
        for (uint32_t r = 0; r < rows; ++r) {
          const uint8_t* crow = codes.data() + (size_t)r * cbr;
          const uint8_t* frow = fields.data() + (size_t)r * fbr;
          for (uint32_t b = 0; b < cols / 16u; ++b) {
            const uint32_t fb = b * 6u, fi = fb >> 3;
            const uint32_t fw = (uint32_t)frow[fi] |
                                ((fb & 7u) > 2u ? ((uint32_t)frow[fi + 1] << 8) : 0u);
            const uint32_t field = (fw >> (fb & 7u)) & 63u;
            const uint32_t add = (field & 7u) * 0x08080808u;
            const uint32_t neg = (field & 8u) * 0x10101010u;
            const uint32_t rsh = (field & 16u) ? 16u : 0u;
            const uint32_t var = (field >> 5) & 1u;
            uint64_t win = 0ull;
            for (uint32_t i = 0; i < 5u; ++i) {
              win |= (uint64_t)crow[(size_t)b * 5u + i] << (8u * i);
            }
            for (uint32_t i = 0; i < 4u; ++i) {
              const uint32_t code = (uint32_t)((win >> (10u * i)) & 1023u);
              uint32_t q = (h_cb[var * 1024u + code] + add) ^ neg;
              if (rsh) q = (q >> 16) | (q << 16);
              for (uint32_t p = 0; p < 4u; ++p) {
                out_w[(size_t)r * cols + b * 16u + i * 4u + p] =
                    e4m3_to_f32_cpu((uint8_t)((q >> (8u * p)) & 0xFFu));
              }
            }
          }
        }
      };
      std::vector<float> h_wg_f32;
      dequant_q2(h_cg_rm, h_fg_rm, h_wg_f32);

      std::vector<uint8_t> h_x8((size_t)chunk_tok * cols);
      std::vector<float> h_xs((size_t)chunk_tok * sc_cols);
      for (uint32_t t = 0; t < chunk_tok; ++t) {
        for (uint32_t c = 0; c < cols; ++c) {
          const uint32_t sign = ((t + c * 3u) & 1u) << 7;
          const uint32_t ex = 4u + ((t * 3u + c) % 4u);
          const uint32_t mn = (t * 7u + c * 5u) & 7u;
          h_x8[(size_t)t * cols + c] = (uint8_t)(sign | (ex << 3) | mn);
        }
        for (uint32_t kb = 0; kb < sc_cols; ++kb) {
          h_xs[(size_t)t * sc_cols + kb] = 0.25f + 0.125f * (float)((t + kb) % 5u);
        }
      }
      std::vector<uint32_t> h_tok(max_nt);
      for (uint32_t i = 0; i < max_nt; ++i) h_tok[i] = (i * 13u + 7u) % chunk_tok;

      uint8_t *d_cg_tr = nullptr, *d_fg_tr = nullptr, *d_cu_tr = nullptr, *d_fu_tr = nullptr;
      uint8_t *d_cg_ps = nullptr, *d_fg_ps = nullptr, *d_cu_ps = nullptr, *d_fu_ps = nullptr;
      uint8_t* d_x8 = nullptr;
      uint16_t *d_rsg = nullptr, *d_rsu = nullptr;
      float* d_xs = nullptr;
      uint32_t* d_tok = nullptr;
      void *d_yg_ref = nullptr, *d_yu_ref = nullptr, *d_yg_got = nullptr, *d_yu_got = nullptr;
      ExpertTile *d_tg = nullptr, *d_tu = nullptr;
      const size_t y_bytes_max = (size_t)rows * max_nt * sizeof(float);

      assert(hipMalloc(&d_cg_tr, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fg_tr, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_cu_tr, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fu_tr, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_cg_ps, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fg_ps, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_cu_ps, code_bytes) == hipSuccess);
      assert(hipMalloc(&d_fu_ps, field_bytes) == hipSuccess);
      assert(hipMalloc(&d_rsg, rows * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_rsu, rows * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
      assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_tok, h_tok.size() * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_yg_ref, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_yu_ref, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_yg_got, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_yu_got, y_bytes_max) == hipSuccess);
      assert(hipMalloc(&d_tg, 4u * sizeof(ExpertTile)) == hipSuccess);
      assert(hipMalloc(&d_tu, 4u * sizeof(ExpertTile)) == hipSuccess);

      assert(hipMemcpy(d_cg_tr, h_cg_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fg_tr, h_fg_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_cu_tr, h_cu_tr.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fu_tr, h_fu_tr.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_cg_ps, h_cg_ps.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fg_ps, h_fg_ps.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_cu_ps, h_cu_ps.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_fu_ps, h_fu_ps.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_rsg, h_rsg.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_rsu, h_rsu.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(uint32_t),
                       hipMemcpyHostToDevice) == hipSuccess);

      std::vector<uint8_t> ref_g(y_bytes_max), ref_u(y_bytes_max), got_g(y_bytes_max),
          got_u(y_bytes_max);

      for (int buf_v2 : {0, 1}) {
        ::setenv("AFF_EXPERT_DECODE_V2", buf_v2 ? "1" : "0", 1);
        ::setenv("AFF_EXPERT_BUF_V2", buf_v2 ? "1" : "0", 1);
        ::setenv("AFF_GFX12_CACHE_HINTS", buf_v2 ? "1" : "0", 1);
        for (int allow_cp : {0, 1}) {
          ::setenv("AFF_POOLED_MALL_MULTI", allow_cp ? "1" : "0", 1);
          for (uint32_t nt : nt_list) {
            for (bool y_bf16 : {false, true}) {
              const size_t yb = (size_t)rows * nt * (y_bf16 ? sizeof(uint16_t) : sizeof(float));
              for (bool use_tiles2 : {false, true}) {
                for (bool use_tok : {false, true}) {
                  for (bool pooled : {false, true}) {
                    if (!allow_cp && pooled) continue;
                    const uint32_t ld = nt | (pooled ? kExpertTileCachePooledBit : 0u);
                    auto run_q2_ps = [&](int ps_mode, int direct_b, int z_outer, void* yg,
                                         void* yu, std::vector<uint8_t>& og,
                                         std::vector<uint8_t>& ou) {
                      expert_set_q2_preshuffle(ps_mode);
                      ::setenv("AFF_Q2_DIRECT_B", direct_b ? "1" : "0", 1);
                      ::setenv("AFF_MOE_GU_Z_OUTER", z_outer ? "1" : "0", 1);
                      ExpertTile hg[2]{};
                      ExpertTile hu[2]{};
                      hg[0] = {ps_mode ? d_cg_ps : d_cg_tr, ps_mode ? d_fg_ps : d_fg_tr, d_rsg,
                               use_tok ? d_tok : nullptr, yg, nt, ld};
                      hg[1].nt = 0u;
                      hu[0] = {ps_mode ? d_cu_ps : d_cu_tr, ps_mode ? d_fu_ps : d_fu_tr, d_rsu,
                               use_tok ? d_tok : nullptr, yu, nt, ld};
                      hu[1].nt = 0u;
                      assert(hipMemset(yg, 0x33, yb) == hipSuccess);
                      assert(hipMemcpy(d_tg, hg, sizeof(hg), hipMemcpyHostToDevice) == hipSuccess);
                      if (use_tiles2) {
                        assert(hipMemset(yu, 0x77, yb) == hipSuccess);
                        assert(hipMemcpy(d_tu, hu, sizeof(hu), hipMemcpyHostToDevice) == hipSuccess);
                      }
                      expert_gemm_wmma_hip(d_tg, 2u, nt, d_x8, d_xs, d_cb, rows, cols, wscale,
                                           nullptr, y_bf16, false,
                                           use_tiles2 ? d_tu : nullptr, AFF_Q2P875_Q4);
                      assert(hipDeviceSynchronize() == hipSuccess);
                      assert(hipGetLastError() == hipSuccess);
                      assert(hipMemcpy(og.data(), yg, yb, hipMemcpyDeviceToHost) == hipSuccess);
                      if (use_tiles2) {
                        assert(hipMemcpy(ou.data(), yu, yb, hipMemcpyDeviceToHost) == hipSuccess);
                      }
                    };

                    run_q2_ps(0, 0, 0, d_yg_ref, d_yu_ref, ref_g, ref_u);
                    // Test Q2_PS=1 with DIRECT_B=0 and Z_OUTER=0
                    run_q2_ps(1, 0, 0, d_yg_got, d_yu_got, got_g, got_u);
                    assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
                    if (use_tiles2) assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);

                    // Test Q2_PS=1 with DIRECT_B=1 and Z_OUTER=1 (covers NT=1 DIRECT_B=1 and prefill Z_OUTER=1)
                    run_q2_ps(1, 1, 1, d_yg_got, d_yu_got, got_g, got_u);
                    assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
                    if (use_tiles2) assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);

                    // CPU reference accuracy verification on f32 nt=33 pass
                    if (!y_bf16 && buf_v2 == 1 && allow_cp == 1 && !use_tiles2 && use_tok &&
                        !pooled && nt == 33u) {
                      const float* g_ptr = reinterpret_cast<const float*>(got_g.data());
                      for (uint32_t r : {0u, 17u, rows - 1u}) {
                        const float rs = bf16_to_f32_cpu(h_rsg[r]) * wscale;
                        for (uint32_t t = 0; t < nt; t += 8u) {
                          const uint32_t tid = h_tok[t];
                          double acc = 0.0;
                          for (uint32_t kb = 0; kb < sc_cols; ++kb) {
                            double blk = 0.0;
                            for (uint32_t c = kb * 128u; c < (kb + 1u) * 128u; ++c) {
                              blk += (double)h_wg_f32[(size_t)r * cols + c] *
                                     (double)e4m3_to_f32_cpu(h_x8[(size_t)tid * cols + c]);
                            }
                            acc += blk * (double)h_xs[(size_t)tid * sc_cols + kb];
                          }
                          const float ref = (float)(acc * (double)rs);
                          assert(std::fabs(g_ptr[(size_t)r * nt + t] - ref) < 2e-2f);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }

        // Multi-tile 4-slot Q2_PS padded tiles2 + expert_recon_tiles check
        for (bool allow_recon : {false, true}) {
          expert_set_recon_tiles(allow_recon ? 2u : 0u);
          for (uint32_t nt_b : {16u, 37u}) {
            const uint32_t nt_a = 5u;
            const uint32_t ld_tot = nt_a + nt_b;
            const size_t yb = (size_t)rows * ld_tot * sizeof(uint16_t);
            auto run_multi = [&](int ps_mode, int direct_b, int z_outer, void* yg, void* yu,
                                 std::vector<uint8_t>& og, std::vector<uint8_t>& ou) {
              expert_set_q2_preshuffle(ps_mode);
              ::setenv("AFF_Q2_DIRECT_B", direct_b ? "1" : "0", 1);
              ::setenv("AFF_MOE_GU_Z_OUTER", z_outer ? "1" : "0", 1);
              ExpertTile hg[4]{};
              ExpertTile hu[4]{};
              hg[0] = {ps_mode ? d_cg_ps : d_cg_tr, ps_mode ? d_fg_ps : d_fg_tr, d_rsg, d_tok,
                       yg, nt_a, ld_tot | kExpertTileCachePooledBit};
              hg[2] = {ps_mode ? d_cg_ps : d_cg_tr, ps_mode ? d_fg_ps : d_fg_tr, d_rsg,
                       d_tok + nt_a, static_cast<uint16_t*>(yg) + nt_a, nt_b, ld_tot};
              hu[0] = {ps_mode ? d_cu_ps : d_cu_tr, ps_mode ? d_fu_ps : d_fu_tr, d_rsu, d_tok,
                       yu, nt_a, ld_tot | kExpertTileCachePooledBit};
              hu[2] = {ps_mode ? d_cu_ps : d_cu_tr, ps_mode ? d_fu_ps : d_fu_tr, d_rsu,
                       d_tok + nt_a, static_cast<uint16_t*>(yu) + nt_a, nt_b, ld_tot};
              assert(hipMemset(yg, 0x22, yb) == hipSuccess);
              assert(hipMemset(yu, 0x44, yb) == hipSuccess);
              assert(hipMemcpy(d_tg, hg, sizeof(hg), hipMemcpyHostToDevice) == hipSuccess);
              assert(hipMemcpy(d_tu, hu, sizeof(hu), hipMemcpyHostToDevice) == hipSuccess);
              expert_gemm_wmma_hip(d_tg, 4u, std::max(nt_a, nt_b), d_x8, d_xs, d_cb, rows, cols,
                                   wscale, nullptr, true, allow_recon, d_tu, AFF_Q2P875_Q4);
              assert(hipDeviceSynchronize() == hipSuccess);
              assert(hipGetLastError() == hipSuccess);
              assert(hipMemcpy(og.data(), yg, yb, hipMemcpyDeviceToHost) == hipSuccess);
              assert(hipMemcpy(ou.data(), yu, yb, hipMemcpyDeviceToHost) == hipSuccess);
            };
            run_multi(0, 0, 0, d_yg_ref, d_yu_ref, ref_g, ref_u);
            run_multi(1, 1, 1, d_yg_got, d_yu_got, got_g, got_u);
            assert(std::memcmp(ref_g.data(), got_g.data(), yb) == 0);
            assert(std::memcmp(ref_u.data(), got_u.data(), yb) == 0);
          }
          expert_set_recon_tiles(0u);
        }
      }

      for (void* p : {(void*)d_cg_tr, (void*)d_fg_tr, (void*)d_cu_tr, (void*)d_fu_tr,
                      (void*)d_cg_ps, (void*)d_fg_ps, (void*)d_cu_ps, (void*)d_fu_ps,
                      (void*)d_rsg, (void*)d_rsu, (void*)d_x8, (void*)d_xs, (void*)d_tok,
                      d_yg_ref, d_yu_ref, d_yg_got, d_yu_got, (void*)d_tg, (void*)d_tu})
        (void)hipFree(p);
    }

    // End-to-end TP=2 shard parity: gate/up sharded by rows (1152x512), down sharded by cols (512x1152).
    {
      constexpr uint32_t hidden = 512u, inter = 2304u;
      constexpr uint32_t max_cols = inter;
      const ExpertGeometry geom{hidden, inter, AFF_Q2P875_Q4, AFF_Q2P875_Q4, AFF_Q2P875_Q4};
      AffLayerDesc L{};
      L.stride = compute_expert_layout(geom, L.gate, L.up, L.down);
      assert(L.stride > 0u);
      ExpertShardLayout S{};
      assert(expert_shard_layout(L, 2u, &S));
      assert(S.rows[0] == 1152u && S.cols[0] == 512u &&
             S.rows[2] == 512u && S.cols[2] == 1152u);

      std::vector<uint8_t> raw(L.stride), scratch;
      for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t)((i * 97u + 29u) & 0xFFu);
      const AffMatrixDesc* ms[3] = {&L.gate, &L.up, &L.down};
      for (int i = 0; i < 3; ++i) {
        uint16_t* rs = reinterpret_cast<uint16_t*>(raw.data() + ms[i]->rscale_off);
        for (uint64_t r = 0; r < ms[i]->rows; ++r) {
          rs[r] = f32_to_bf16_cpu(((r & 1u) ? -1.0f : 1.0f) * (0.4f + 0.01f * (float)(r % 23u)));
        }
      }

      constexpr uint32_t max_shard_nt = 37u;
      std::vector<uint8_t> h_x8((size_t)max_shard_nt * max_cols);
      std::vector<float> h_xs((size_t)max_shard_nt * (max_cols / 128u));
      for (size_t i = 0; i < h_x8.size(); ++i) {
        h_x8[i] = (uint8_t)(((i & 1u) << 7) | ((4u + (i % 4u)) << 3) | (i & 7u));
      }
      for (size_t i = 0; i < h_xs.size(); ++i) {
        h_xs[i] = 0.25f + 0.125f * (float)(i % 6u);
      }

      uint8_t *d_sh_tr = nullptr, *d_sh_ps = nullptr, *d_x8 = nullptr;
      float* d_xs = nullptr;
      uint16_t* d_y = nullptr;
      ExpertTile* d_t = nullptr;
      const size_t y_bytes_sh = (size_t)std::max(S.rows[0], S.rows[2]) * max_shard_nt * sizeof(uint16_t);
      assert(hipMalloc(&d_sh_tr, S.stride) == hipSuccess);
      assert(hipMalloc(&d_sh_ps, S.stride) == hipSuccess);
      assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
      assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_y, y_bytes_sh) == hipSuccess);
      assert(hipMalloc(&d_t, sizeof(ExpertTile)) == hipSuccess);
      assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);

      ::setenv("AFF_EXPERT_DECODE_V2", "1", 1);
      ::setenv("AFF_EXPERT_BUF_V2", "1", 1);
      ::setenv("AFF_GFX12_CACHE_HINTS", "1", 1);
      ::setenv("AFF_POOLED_MALL_MULTI", "1", 1);

      for (uint32_t part = 0u; part < 2u; ++part) {
        std::vector<uint8_t> tr_un = raw, tr_ps = raw, sh_un(S.stride), sh_ps(S.stride);
        expert_set_q2_preshuffle(0);
        expert_transpose_planes_host(tr_un.data(), L, scratch, 2u);
        expert_shard_host(tr_un.data(), L, S, 2u, part, sh_un.data());
        assert(expert_shard_check_host(raw.data(), L, S, 2u, part, sh_un.data()) == 0u);

        expert_set_q2_preshuffle(1);
        expert_transpose_planes_host(tr_ps.data(), L, scratch, 2u);
        expert_shard_host(tr_ps.data(), L, S, 2u, part, sh_ps.data());
        assert(expert_shard_check_host(raw.data(), L, S, 2u, part, sh_ps.data()) == 0u);

        assert(hipMemcpy(d_sh_tr, sh_un.data(), S.stride, hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sh_ps, sh_ps.data(), S.stride, hipMemcpyHostToDevice) == hipSuccess);

        for (int pl : {0, 1, 2}) {
          for (uint32_t nt : {1u, 37u}) {
            const size_t pl_y = (size_t)S.rows[pl] * nt * sizeof(uint16_t);
            std::vector<uint8_t> y_un(pl_y), y_ps(pl_y);
            auto run_sh = [&](const uint8_t* sh, int ps_mode, int direct_b,
                              std::vector<uint8_t>& out) {
              expert_set_q2_preshuffle(ps_mode);
              ::setenv("AFF_Q2_DIRECT_B", direct_b ? "1" : "0", 1);
              ::setenv("AFF_MOE_GU_Z_OUTER", "1", 1);
              ExpertTile t{};
              t.data = sh + S.data_off[pl];
              t.fields = sh + S.scale_off[pl];
              t.rscales = reinterpret_cast<const uint16_t*>(sh + S.rscale_off[pl]);
              t.y = d_y;
              t.nt = nt;
              t.ld = nt | kExpertTileCachePooledBit;
              assert(hipMemset(d_y, 0x19, pl_y) == hipSuccess);
              assert(hipMemcpy(d_t, &t, sizeof(t), hipMemcpyHostToDevice) == hipSuccess);
              expert_gemm_wmma_hip(d_t, 1u, nt, d_x8, d_xs, d_cb, S.rows[pl], S.cols[pl], wscale,
                                   nullptr, true, false, nullptr, AFF_Q2P875_Q4);
              assert(hipDeviceSynchronize() == hipSuccess);
              assert(hipGetLastError() == hipSuccess);
              assert(hipMemcpy(out.data(), d_y, pl_y, hipMemcpyDeviceToHost) == hipSuccess);
            };
            run_sh(d_sh_tr, 0, 0, y_un);
            run_sh(d_sh_ps, 1, 1, y_ps);
            assert(std::memcmp(y_un.data(), y_ps.data(), pl_y) == 0);
          }
        }
      }

      for (void* p : {(void*)d_sh_tr, (void*)d_sh_ps, (void*)d_x8, (void*)d_xs,
                      (void*)d_y, (void*)d_t})
        (void)hipFree(p);
    }

    (void)hipFree(d_cb);
    std::printf("PASS: Q2P875_Q4 WMMA-lane preshuffle (AFF_Q2_PRESHUFFLE=1 vs 0 memcmp==0, nt=1..130, MT=2 partial, recon_tiles, TP=2 shards)\n");
  }

  // 22. Round 3: AFF_MOE_WIDE_SLOT_MAJOR=1 vs 0 end-to-end Phase-3 Down + scatter parity
  check_moe_wide_slot_major_parity();

  // 23. Track 610B (v6.10.0) B1: Q2 HALFTR_DEDUP + decoupled BUF_V2 bit-exact parity
  check_q2_halftr_dedup_and_buf_v2_parity();

  // 24. Track 610B (v6.10.0) B3+B4: Q2 fused Gate+Up+SwiGLU+E4M3 + low-M wave-bcast + Split-K=4
  check_q2_fused_gu_swiglu_and_splitk_parity();

  std::printf("ALL WAVE 2 PHASE 2B KERNEL TESTS PASSED.\n");
  return 0;
}
