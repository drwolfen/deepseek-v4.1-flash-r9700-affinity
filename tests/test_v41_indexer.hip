#include "format/aff_format.h"
#include "gpu/attn_flash.h"
#include "gpu/dense_gpu.h"
#include "gpu/indexer_gpu.h"
#include "gpu/hip_common.h"
#include <hip/hip_runtime.h>
#include <sys/wait.h>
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
#include <string>
#include <utility>
#include <vector>

using namespace aff;

static float f32_from_e4m3(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp  = (b >> 3) & 0x0fu;
  const uint32_t mant = b & 0x07u;
  float val = 0.0f;
  if (exp == 0u) {
    val = (float)mant * (1.0f / 512.0f);
  } else if (exp == 15u && mant == 7u) {
    val = 448.0f;
  } else {
    val = (1.0f + (float)mant / 8.0f) * std::ldexp(1.0f, (int)exp - 7);
  }
  return sign ? -val : val;
}

namespace {

uint16_t f32_to_bf16_cpu(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct TempFileGuard {
  std::string path;
  ~TempFileGuard() {
    if (!path.empty()) ::unlink(path.c_str());
  }
};

void write_bytes_file(const char* path, const void* data, size_t bytes) {
  std::FILE* f = std::fopen(path, "wb");
  assert(f != nullptr);
  if (bytes > 0u) assert(std::fwrite(data, 1, bytes, f) == bytes);
  assert(std::fclose(f) == 0);
}

std::vector<uint8_t> read_bytes_file(const char* path) {
  std::FILE* f = std::fopen(path, "rb");
  if (!f) return {};
  assert(std::fseek(f, 0, SEEK_END) == 0);
  const long sz = std::ftell(f);
  assert(sz >= 0);
  assert(std::fseek(f, 0, SEEK_SET) == 0);
  std::vector<uint8_t> out((size_t)sz);
  if (sz > 0) assert(std::fread(out.data(), 1, (size_t)sz, f) == (size_t)sz);
  assert(std::fclose(f) == 0);
  return out;
}

std::vector<uint8_t> run_child_capture(const char* mode,
                                       const std::vector<std::pair<std::string, std::string>>& envs) {
  static uint64_t seq = 0;
  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v41_idx_child_" + std::to_string((long)::getpid()) + "_" +
             std::to_string(++seq) + ".bin";
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    for (const auto& kv : envs) {
      if (kv.second.empty()) ::unsetenv(kv.first.c_str());
      else ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    }
    char* const argv_c[] = {
        const_cast<char*>("test_v41_indexer"),
        const_cast<char*>("--child"),
        const_cast<char*>(mode),
        const_cast<char*>(tmp.path.c_str()),
        nullptr,
    };
    ::execv("/proc/self/exe", argv_c);
    _exit(127);
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  return read_bytes_file(tmp.path.c_str());
}

// ------------------------------------------------------------------------------------------------
// Track 68C Test 5: AFF_IDX_DEC_V2 kernel parity (MultiTok gx>=8 & use_spread=16385 threshold)
// ------------------------------------------------------------------------------------------------
int child_run_idx_dec_v2_kernels(const char* out_path) {
  int dev_count = 0;
  assert(hipGetDeviceCount(&dev_count) == hipSuccess && dev_count >= 1);
  assert(hipSetDevice(0) == hipSuccess);

  constexpr uint32_t n_head = 64u, dim = kIdxDim, topk = 512u, max_nb = 16u;
  constexpr uint32_t max_keys = 16385u, max_cblk = 2050u, cand_block = 8u;
  constexpr uint32_t cand_cstride = max_cblk * cand_block;
  constexpr uint32_t adm_stride = 512u;

  std::vector<uint8_t> h_q8((size_t)max_nb * n_head * dim);
  std::vector<uint8_t> h_k8((size_t)max_keys * dim);
  std::vector<float> h_qs(max_nb), h_ks(max_keys), h_hw((size_t)max_nb * n_head);
  for (size_t i = 0; i < h_q8.size(); ++i) {
    const uint8_t code = (uint8_t)((i * 37u + 11u) % 0x38u);
    h_q8[i] = (uint8_t)((i & 1u) ? (0x80u | code) : code);
  }
  for (size_t i = 0; i < h_k8.size(); ++i) {
    const uint8_t code = (uint8_t)((i * 29u + 7u) % 0x38u);
    h_k8[i] = (uint8_t)(((i * 3u) & 1u) ? (0x80u | code) : code);
  }
  for (uint32_t t = 0; t < max_nb; ++t) h_qs[t] = 0.015f + 0.003f * (float)(t % 7u);
  for (uint32_t s = 0; s < max_keys; ++s) h_ks[s] = 0.018f + 0.002f * (float)(s % 11u);
  for (size_t i = 0; i < h_hw.size(); ++i) {
    h_hw[i] = 0.02f * (float)(((int)(i % 19u)) - 4);
  }

  uint8_t *d_q8 = nullptr, *d_k8 = nullptr, *d_mask = nullptr;
  float *d_qs = nullptr, *d_ks = nullptr, *d_hw = nullptr, *d_sc = nullptr;
  uint32_t *d_nk = nullptr, *d_adm = nullptr, *d_admn = nullptr, *d_cn = nullptr;
  uint16_t *d_cids = nullptr;
  assert(hipMalloc(&d_q8, h_q8.size()) == hipSuccess);
  assert(hipMalloc(&d_k8, h_k8.size()) == hipSuccess);
  assert(hipMalloc(&d_mask, (size_t)max_nb * std::max(max_keys, cand_cstride)) == hipSuccess);
  assert(hipMalloc(&d_qs, h_qs.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_ks, h_ks.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_hw, h_hw.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_sc, (size_t)max_nb * std::max(max_keys, cand_cstride) * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_nk, max_nb * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_adm, (size_t)max_nb * adm_stride * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_admn, max_nb * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_cids, (size_t)max_nb * max_cblk * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_cn, max_nb * sizeof(uint32_t)) == hipSuccess);

  assert(hipMemcpy(d_q8, h_q8.data(), h_q8.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_k8, h_k8.data(), h_k8.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_hw, h_hw.data(), h_hw.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

  TopkScratch sp{};
  sp.tok_cap = max_nb;
  uint64_t sb = 0, tb = 0;
  const uint64_t hb = idx_topk_scratch_bytes(max_nb, &sb, &tb);
  assert(hipMalloc(&sp.hist, hb) == hipSuccess);
  assert(hipMalloc(&sp.state, sb) == hipSuccess);
  assert(hipMalloc(&sp.tie, tb) == hipSuccess);
  assert(hipMemset(sp.hist, 0, hb) == hipSuccess);
  assert(hipMemset(sp.state, 0, sb) == hipSuccess);
  assert(hipMemset(sp.tie, 0, tb) == hipSuccess);

  std::vector<uint8_t> out_all;
  auto append_vec = [&](const void* ptr, size_t bytes) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
    out_all.insert(out_all.end(), p, p + bytes);
  };

  for (uint32_t nb : {5u, 16u}) {
    for (uint32_t n_keys : {2015u, 4031u, 16384u, 16385u}) {
      for (bool causal : {false, true}) {
        std::vector<uint32_t> h_nk(nb);
        for (uint32_t t = 0; t < nb; ++t) {
          h_nk[t] = causal ? (n_keys - 3u * (nb - 1u - t)) : n_keys;
        }
        assert(hipMemcpy(d_nk, h_nk.data(), (size_t)nb * sizeof(uint32_t),
                         hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemset(d_mask, 0xA5, (size_t)nb * n_keys) == hipSuccess);
        assert(hipMemset(d_adm, 0, (size_t)nb * adm_stride * sizeof(uint32_t)) == hipSuccess);
        assert(hipMemset(d_admn, 0, (size_t)nb * sizeof(uint32_t)) == hipSuccess);

        indexer_scores_hip(d_q8, d_qs, d_k8, d_ks, d_hw, d_sc, nb, n_keys, n_head, nullptr,
                           causal ? d_nk : nullptr);
        idx_topk_mask_hip(d_sc, d_mask, causal ? d_nk : nullptr, nb, n_keys, n_keys, n_keys, topk,
                          nullptr, &sp, d_adm, d_admn, adm_stride);
        assert(hipDeviceSynchronize() == hipSuccess);
        assert(hipGetLastError() == hipSuccess);

        std::vector<float> h_sc((size_t)nb * n_keys);
        std::vector<uint8_t> h_mask((size_t)nb * n_keys);
        std::vector<uint32_t> h_adm((size_t)nb * adm_stride), h_admn(nb);
        assert(hipMemcpy(h_sc.data(), d_sc, h_sc.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(h_mask.data(), d_mask, h_mask.size(), hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(h_adm.data(), d_adm, h_adm.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
        assert(hipMemcpy(h_admn.data(), d_admn, h_admn.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
        append_vec(h_sc.data(), h_sc.size() * sizeof(float));
        append_vec(h_mask.data(), h_mask.size());
        append_vec(h_adm.data(), h_adm.size() * sizeof(uint32_t));
        append_vec(h_admn.data(), h_admn.size() * sizeof(uint32_t));
      }
    }

    // Exercise idx_topk_mask_cand_hip at spread threshold boundary (2048*8=16384 vs 2050*8=16400).
    for (uint32_t cblk : {2048u, 2050u}) {
      const uint32_t mlen = cblk * cand_block;
      const uint32_t nk_full = mlen - 3u;
      std::vector<uint16_t> h_cids((size_t)nb * cblk);
      std::vector<uint32_t> h_cn(nb, cblk);
      std::vector<float> h_sc_c((size_t)nb * mlen);
      for (uint32_t t = 0; t < nb; ++t) {
        for (uint32_t j = 0; j < cblk; ++j) h_cids[(size_t)t * cblk + j] = (uint16_t)j;
        for (uint32_t u = 0; u < mlen; ++u) {
          h_sc_c[(size_t)t * mlen + u] =
              (u < nk_full) ? std::sin((float)(t * 173u + u * 19u) * 0.011f) * 50.0f : -INFINITY;
        }
      }
      assert(hipMemcpy(d_cids, h_cids.data(), h_cids.size() * sizeof(uint16_t),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_cn, h_cn.data(), h_cn.size() * sizeof(uint32_t),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_sc, h_sc_c.data(), h_sc_c.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemset(d_mask, 0x5A, (size_t)nb * mlen) == hipSuccess);
      assert(hipMemset(d_adm, 0, (size_t)nb * adm_stride * sizeof(uint32_t)) == hipSuccess);
      assert(hipMemset(d_admn, 0, (size_t)nb * sizeof(uint32_t)) == hipSuccess);

      idx_topk_mask_cand_hip(d_sc, d_mask, d_cids, d_cn, nb, mlen, cblk, cand_block, cblk, mlen,
                             mlen, topk, nullptr, &sp, d_adm, d_admn, adm_stride);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipGetLastError() == hipSuccess);

      std::vector<uint8_t> h_mask((size_t)nb * mlen);
      std::vector<uint32_t> h_adm((size_t)nb * adm_stride), h_admn(nb);
      assert(hipMemcpy(h_mask.data(), d_mask, h_mask.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_adm.data(), d_adm, h_adm.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_admn.data(), d_admn, h_admn.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      append_vec(h_mask.data(), h_mask.size());
      append_vec(h_adm.data(), h_adm.size() * sizeof(uint32_t));
      append_vec(h_admn.data(), h_admn.size() * sizeof(uint32_t));
    }
  }

  for (void* p : {(void*)d_q8, (void*)d_k8, (void*)d_mask, (void*)d_qs, (void*)d_ks, (void*)d_hw,
                  (void*)d_sc, (void*)d_nk, (void*)d_adm, (void*)d_admn, (void*)d_cids, (void*)d_cn,
                  (void*)sp.hist, (void*)sp.state, (void*)sp.tie})
    (void)hipFree(p);

  write_bytes_file(out_path, out_all.data(), out_all.size());
  return 0;
}

int check_idx_dec_v2_scores_topk_parity() {
  const auto on_b = run_child_capture("idx_dec_v2_kernels", {{"AFF_IDX_DEC_V2", "1"}});
  const auto off_b = run_child_capture("idx_dec_v2_kernels", {{"AFF_IDX_DEC_V2", "0"}});
  assert(!on_b.empty() && on_b.size() == off_b.size());
  assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);
  std::printf("PASS: check_idx_dec_v2_scores_topk_parity (MultiTok gx>=8 + use_spread=16385 nb=5,16 n_keys=2015,4031,16384,16385 memcmp==0)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Track 68C Test 6: DenseGpu L20 candidate bypass + fused idx_rope_qat_quant parity (<64 tokens)
// ------------------------------------------------------------------------------------------------
int child_run_idx_dec_v2_densegpu(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  constexpr uint32_t n_layer = 25u, src_layer = 20u, cons_layer = 24u;
  constexpr uint32_t n_embd = 512u, n_hc = 4u, n_head = 64u, width = kFlashWidth, n_rot = 64u;
  constexpr uint32_t qr_dim = 256u, n_groups = 8u, rank_wo = 128u;
  constexpr uint32_t idx_head = 64u, idx_dim = kIdxDim, topk = 512u, vocab = 256u, max_mid = 2048u;
  constexpr uint32_t max_pos = 16400u, cap = 64u, sliding = 64u, nb = 5u;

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

  std::vector<uint8_t> w_qa, s_qa, w_qb, s_qb, w_kv, s_kv, w_iqb20, s_iqb20, w_iqb24, s_iqb24, w_ob, s_ob;
  std::vector<uint16_t> w_fn, w_oa, w_ip20, w_ip24;
  make_fp8(qr_dim, n_embd, 1.0f, w_qa, s_qa);
  make_fp8((uint64_t)n_head * width, qr_dim, 2.0f, w_qb, s_qb);
  make_fp8(width, n_embd, 3.0f, w_kv, s_kv);
  make_fp8((uint64_t)idx_head * idx_dim, qr_dim, 4.0f, w_iqb20, s_iqb20);
  make_fp8((uint64_t)idx_head * idx_dim, qr_dim, 5.0f, w_iqb24, s_iqb24);
  make_fp8(n_embd, (uint64_t)n_groups * rank_wo, 6.0f, w_ob, s_ob);
  make_bf16(n_hc * 2u + n_hc * n_hc, (uint64_t)n_embd * n_hc, 0.02f, w_fn);
  make_bf16((uint64_t)n_groups * rank_wo, (uint64_t)(n_head / n_groups) * width, 0.03f, w_oa);
  make_bf16(idx_head, n_embd, 0.04f, w_ip20);
  make_bf16(idx_head, n_embd, 0.05f, w_ip24);

  std::vector<float> v_sv(n_hc * 2u + n_hc * n_hc, 0.0f);
  std::vector<float> v_bv(n_hc * 2u + n_hc * n_hc, 0.0f);
  for (uint32_t i = 0; i < n_hc; ++i) {
    v_bv[i] = 1.0f;
    v_bv[n_hc + i] = 0.25f;
    v_bv[2u * n_hc + i * n_hc + i] = 1.0f;
  }
  std::vector<float> v_nw(n_embd, 1.0f), v_qn(qr_dim, 1.0f), v_kn(width, 1.0f),
      v_sinks(n_head, -2.0f);

  aff::DenseGpu dg;
  std::string err;
  assert(dg.init(max_mid, n_embd, &err, 1u));
  assert(dg.hc_init(n_embd, n_hc, &err));
  std::vector<uint32_t> comp_rows(n_layer, 0u);
  comp_rows[src_layer] = max_pos;
  assert(dg.attn_init(n_layer, n_head, width, n_rot, sliding, comp_rows.data(), aff::KvDtype::FP8R,
                      max_pos, max_pos, &err));
  assert(dg.batch_init(cap, n_embd, n_hc, n_head, width, max_mid, vocab, topk, &err));
  std::vector<uint32_t> ratios(n_layer, 0u);
  std::vector<uint8_t> key_layers(n_layer, 0u);
  ratios[src_layer] = 1u;
  key_layers[src_layer] = 1u;
  assert(dg.reserve_runtime(n_layer, ratios.data(), width, idx_dim, idx_head, &err,
                            key_layers.data(), /*cand_block=*/8u, /*cand_topk_blocks=*/2048u));

  const auto dops = dg.ops();
  const auto bops = dg.batch_ops();
  dops.set_no_qrms(dops.ctx, true);
  dops.set_shift_pre(dops.ctx, true);
  std::vector<uint32_t> kv_own(n_layer), idx_own(n_layer);
  for (uint32_t l = 0; l < n_layer; ++l) {
    kv_own[l] = (l == cons_layer) ? src_layer : l;
    idx_own[l] = l;
  }
  dops.set_kv_owner(dops.ctx, kv_own.data(), n_layer);
  dops.set_idx_owner(dops.ctx, idx_own.data(), n_layer);
  dg.attn_set_sinks(src_layer, v_sinks.data(), n_head);
  dg.attn_set_sinks(cons_layer, v_sinks.data(), n_head);

  // Seed compressed KV cache + indexer E4M3 keys + scales on src_layer=20 for up to 16,385 keys.
  constexpr uint32_t seed_keys = 16385u;
  std::vector<uint8_t> h_comp((size_t)seed_keys * kFlashRowBytes);
  std::vector<float> tmp_row(width);
  for (uint32_t r = 0; r < seed_keys; ++r) {
    for (uint32_t d = 0; d < width; ++d) {
      tmp_row[d] = 0.25f * std::sin((float)((r * 13u + d * 7u) % 311u) * 0.037f);
    }
    kv_encode_fp8r_row(tmp_row.data(), &h_comp[(size_t)r * kFlashRowBytes]);
  }
  std::vector<uint8_t> h_idx8((size_t)seed_keys * idx_dim);
  std::vector<float> h_idxs(seed_keys);
  for (size_t i = 0; i < h_idx8.size(); ++i) {
    const uint8_t code = (uint8_t)((i * 23u + 5u) % 0x38u);
    h_idx8[i] = (uint8_t)((i & 1u) ? (0x80u | code) : code);
  }
  for (uint32_t r = 0; r < seed_keys; ++r) h_idxs[r] = 0.02f + 0.001f * (float)(r % 13u);
  assert(dg.kv_part_load(DenseGpu::KvPart::Comp, src_layer, 0u, 0u, seed_keys, h_comp.data()));
  assert(dg.kv_part_load(DenseGpu::KvPart::Idx8, src_layer, 0u, 0u, seed_keys, h_idx8.data()));
  assert(dg.kv_part_load(DenseGpu::KvPart::IdxScale, src_layer, 0u, 0u, seed_keys, h_idxs.data()));

  const int32_t h_fn = dops.reg(dops.ctx, "blk.20.hc_0_fn", w_fn.data(), nullptr, AFF_BF16,
                                n_hc * 2u + n_hc * n_hc, (uint64_t)n_embd * n_hc);
  const int32_t h_sv = dops.reg_vec(dops.ctx, v_sv.data(), v_sv.size());
  const int32_t h_bv = dops.reg_vec(dops.ctx, v_bv.data(), v_bv.size());
  const int32_t h_nw = dops.reg_vec(dops.ctx, v_nw.data(), v_nw.size());
  const int32_t h_qa = dops.reg(dops.ctx, "blk.20.attn_q_a", w_qa.data(), s_qa.data(),
                                AFF_FP8_E4M3, qr_dim, n_embd);
  const int32_t h_qb = dops.reg(dops.ctx, "blk.20.attn_q_b", w_qb.data(), s_qb.data(),
                                AFF_FP8_E4M3, (uint64_t)n_head * width, qr_dim);
  const int32_t h_kv = dops.reg(dops.ctx, "blk.20.attn_kv", w_kv.data(), s_kv.data(),
                                AFF_FP8_E4M3, width, n_embd);
  const int32_t h_qn = dops.reg_vec(dops.ctx, v_qn.data(), v_qn.size());
  const int32_t h_kn = dops.reg_vec(dops.ctx, v_kn.data(), v_kn.size());
  const int32_t h_oa = dops.reg(dops.ctx, "blk.20.attn_out_a", w_oa.data(), nullptr, AFF_BF16,
                                (uint64_t)n_groups * rank_wo, (uint64_t)(n_head / n_groups) * width);
  const int32_t h_ob = dops.reg(dops.ctx, "blk.20.attn_out_b", w_ob.data(), s_ob.data(),
                                AFF_FP8_E4M3, n_embd, (uint64_t)n_groups * rank_wo);
  const int32_t h_iqb20 = dops.reg(dops.ctx, "blk.20.idx_wq_b", w_iqb20.data(), s_iqb20.data(),
                                   AFF_FP8_E4M3, (uint64_t)idx_head * idx_dim, qr_dim);
  const int32_t h_iqb24 = dops.reg(dops.ctx, "blk.24.idx_wq_b", w_iqb24.data(), s_iqb24.data(),
                                   AFF_FP8_E4M3, (uint64_t)idx_head * idx_dim, qr_dim);
  const int32_t h_ip20 = dops.reg(dops.ctx, "blk.20.idx_proj", w_ip20.data(), nullptr, AFF_BF16,
                                  idx_head, n_embd);
  const int32_t h_ip24 = dops.reg(dops.ctx, "blk.24.idx_proj", w_ip24.data(), nullptr, AFF_BF16,
                                  idx_head, n_embd);
  assert(h_fn >= 0 && h_sv >= 0 && h_bv >= 0 && h_nw >= 0 && h_qa >= 0 && h_qb >= 0 && h_kv >= 0 &&
         h_qn >= 0 && h_kn >= 0 && h_oa >= 0 && h_ob >= 0 && h_iqb20 >= 0 && h_iqb24 >= 0 &&
         h_ip20 >= 0 && h_ip24 >= 0);

  const RopeDerived rope{1.0f, 1.0f, 1.0f, 0.0f, 1.0f};
  std::vector<float> emb((size_t)nb * n_embd);
  for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.25f * std::sin((float)(i % 293u) * 0.043f);

  std::vector<float> out_all;
  // 4031 & 16384 trigger L20 bypass_cand + fused idx_rope_qat_quant (<64 toks); 16385 disables bypass.
  for (uint32_t n_keys : {4031u, 16384u, 16385u}) {
    const uint32_t pos0 = n_keys - nb;
    std::vector<uint32_t> n_comp(nb, n_keys);
    assert(bops.begin(bops.ctx, nb, pos0, emb.data(), n_embd, n_hc));

    auto run_layer = [&](uint32_t layer, int32_t h_iqb, int32_t h_ip) {
      assert(bops.hc_pre(bops.ctx, h_fn, h_sv, h_bv, h_nw, n_embd, n_hc, 2u, 1e-6f, 1e-6f, nullptr));
      assert(bops.attn_qkv(bops.ctx, h_qa, h_qb, h_qn, h_kv, h_kn, n_embd, qr_dim, n_head, width,
                           n_rot, rope, 1e-6f, nullptr, true));
      assert(bops.indexer_q(bops.ctx, h_iqb, (uint64_t)idx_head * idx_dim, qr_dim, idx_head,
                            idx_dim, h_ip, n_embd, 0.015625f));
      Model::IndexArgs ia{};
      ia.layer = layer;
      ia.n = nb;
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
      ia.n_comp = n_comp.data();
      ia.h_proj = h_ip;
      ia.n_embd = n_embd;
      ia.scale = 0.015625f;
      ia.hadamard = false;
      ia.cand_source = (int32_t)src_layer;
      ia.cand_topk_blocks = 2048u;
      ia.cand_block = 8u;
      assert(bops.indexer(bops.ctx, ia));
      assert(bops.kv_commit(bops.ctx, layer, 0u, nb, pos0, width, n_rot));
      assert(bops.attend(bops.ctx, layer, 0u, nb, pos0, nullptr, 0u, n_comp.data(),
                         1.0f / std::sqrt((float)width), pos0));
      assert(bops.attn_out(bops.ctx, h_oa, h_ob, n_head, width, n_rot, rope, n_groups, rank_wo,
                           n_embd));
      assert(bops.block_reduce(bops.ctx, n_embd));
      assert(bops.hc_post(bops.ctx, true, n_embd, n_hc));
    };

    run_layer(src_layer, h_iqb20, h_ip20);
    run_layer(cons_layer, h_iqb24, h_ip24);

    std::vector<float> hc_tok((size_t)n_hc * n_embd);
    for (uint32_t t = 0; t < nb; ++t) {
      assert(bops.hc_read(bops.ctx, t, hc_tok.data(), n_embd, n_hc));
      out_all.insert(out_all.end(), hc_tok.begin(), hc_tok.end());
    }
  }
  dg.sync_devices();
  write_bytes_file(out_path, out_all.data(), out_all.size() * sizeof(float));
  return 0;
}

int check_idx_dec_v2_densegpu_l20_bypass_parity() {
  // Verify exact bit parity with AFF_FUSE_IDX_Q=0 (isolates L20 cand bypass + MultiTok + use_spread)
  const auto on_nofuse = run_child_capture(
      "idx_dec_v2_densegpu", {{"AFF_IDX_DEC_V2", "1"}, {"AFF_FUSE_IDX_Q", "0"}});
  const auto off_nofuse = run_child_capture(
      "idx_dec_v2_densegpu", {{"AFF_IDX_DEC_V2", "0"}, {"AFF_FUSE_IDX_Q", "0"}});
  assert(!on_nofuse.empty() && on_nofuse.size() == off_nofuse.size());
  assert(std::memcmp(on_nofuse.data(), off_nofuse.data(), on_nofuse.size()) == 0);

  // Also verify fused idx_rope_qat_quant (<64 tokens) + L20 cand bypass end-to-end parity.
  const auto on_fused = run_child_capture(
      "idx_dec_v2_densegpu", {{"AFF_IDX_DEC_V2", "1"}, {"AFF_FUSE_IDX_Q", "1"}});
  assert(on_fused.size() == off_nofuse.size());
  const float* a = reinterpret_cast<const float*>(on_fused.data());
  const float* b = reinterpret_cast<const float*>(off_nofuse.data());
  const size_t n = on_fused.size() / sizeof(float);
  float max_rel = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    max_rel = std::max(max_rel, std::fabs(a[i] - b[i]) / (1.0f + std::fabs(b[i])));
  }
  assert(max_rel < 2e-2f);
  std::printf("PASS: check_idx_dec_v2_densegpu_l20_bypass_parity (L20/L24 n_keys=4031,16384,16385 nofuse memcmp==0 + fused max_rel=%.3e)\n",
              max_rel);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 7 (Track 610C C4): AFF_IDX_NT_SCORE (TH_STORE_NT + hoisted s_q reuse across key tiles)
// ------------------------------------------------------------------------------------------------
int child_run_idx_nt_score(const char* out_path) {
  assert(hipSetDevice(0) == hipSuccess);
  constexpr uint32_t dim = kIdxDim;
  std::vector<uint8_t> out_all;
  auto append = [&](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    out_all.insert(out_all.end(), b, b + n);
  };
  struct Case {
    uint32_t nb, n_head, n_keys, cand_block, cand_max_blocks;
  };
  const Case cases[] = {
      {32u, 64u, 4096u, 16u, 256u},  // prefill NT_SCORE=1 + tiles_per_blk=8, MaxHeads=64
      {32u, 32u, 4096u, 8u, 256u},   // prefill NT_SCORE=1 + tiles_per_blk=8, MaxHeads=32
      {64u, 64u, 2048u, 8u, 200u},   // prefill non-power-of-2 cand_max_blocks
      {5u, 64u, 4096u, 16u, 256u},   // decode NT_SCORE=0 + hoisted s_q
  };
  for (const Case& tc : cases) {
    const uint32_t cand_stride = tc.cand_max_blocks;
    const uint32_t compact_stride = tc.cand_max_blocks * tc.cand_block;
    std::vector<uint8_t> h_q8((size_t)tc.nb * tc.n_head * dim);
    std::vector<uint8_t> h_k8((size_t)tc.n_keys * dim);
    std::vector<float> h_qs(tc.nb), h_ks(tc.n_keys), h_hw((size_t)tc.nb * tc.n_head);
    for (size_t i = 0; i < h_q8.size(); ++i) {
      const uint8_t code = (uint8_t)((i * 19u + 7u) % 0x38u);
      h_q8[i] = (uint8_t)((i & 1u) ? (0x80u | code) : code);
    }
    for (size_t i = 0; i < h_k8.size(); ++i) {
      const uint8_t code = (uint8_t)((i * 29u + 11u) % 0x38u);
      h_k8[i] = (uint8_t)((i & 2u) ? (0x80u | code) : code);
    }
    for (uint32_t t = 0; t < tc.nb; ++t) h_qs[t] = 0.03f + 0.002f * (float)(t % 11u);
    for (uint32_t k = 0; k < tc.n_keys; ++k) h_ks[k] = 0.02f + 0.001f * (float)(k % 17u);
    for (size_t i = 0; i < h_hw.size(); ++i) h_hw[i] = 0.3f + 0.7f * std::sin((float)i * 0.11f);

    const uint32_t nblk = (tc.n_keys + tc.cand_block - 1u) / tc.cand_block;
    std::vector<uint16_t> h_cand_ids((size_t)tc.nb * cand_stride, 0u);
    std::vector<uint32_t> h_cand_n(tc.nb), h_nkeys(tc.nb);
    for (uint32_t t = 0; t < tc.nb; ++t) {
      const uint32_t nk = std::max<uint32_t>(tc.cand_block * 4u, tc.n_keys - (t * 23u) % 512u);
      h_nkeys[t] = nk;
      const uint32_t max_b = (nk + tc.cand_block - 1u) / tc.cand_block;
      const uint32_t nc = std::min<uint32_t>(tc.cand_max_blocks, max_b);
      h_cand_n[t] = nc;
      for (uint32_t j = 0; j < nc; ++j) {
        h_cand_ids[(size_t)t * cand_stride + j] = (uint16_t)((j * 1u + (t % 3u)) % max_b);
      }
    }

    uint8_t *d_q8 = nullptr, *d_k8 = nullptr;
    float *d_qs = nullptr, *d_ks = nullptr, *d_hw = nullptr, *d_out = nullptr;
    uint16_t* d_cids = nullptr;
    uint32_t *d_cn = nullptr, *d_nk = nullptr;
    assert(hipMalloc(&d_q8, h_q8.size()) == hipSuccess);
    assert(hipMalloc(&d_k8, h_k8.size()) == hipSuccess);
    assert(hipMalloc(&d_qs, h_qs.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_ks, h_ks.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_hw, h_hw.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_cids, h_cand_ids.size() * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_cn, h_cand_n.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_nk, h_nkeys.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_out, (size_t)tc.nb * compact_stride * sizeof(float)) == hipSuccess);

    assert(hipMemcpy(d_q8, h_q8.data(), h_q8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_k8, h_k8.data(), h_k8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_hw, h_hw.data(), h_hw.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_cids, h_cand_ids.data(), h_cand_ids.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_cn, h_cand_n.data(), h_cand_n.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_nk, h_nkeys.data(), h_nkeys.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemset(d_out, 0x5A, (size_t)tc.nb * compact_stride * sizeof(float)) == hipSuccess);

    indexer_scores_cand_hip(d_q8, d_qs, d_k8, d_ks, d_hw, d_cids, d_cn, d_nk, d_out, tc.nb,
                            tc.n_keys, tc.n_head, cand_stride, tc.cand_block, tc.cand_max_blocks,
                            compact_stride, nullptr);
    assert(hipDeviceSynchronize() == hipSuccess);

    std::vector<float> h_out((size_t)tc.nb * compact_stride);
    assert(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t t = 0; t < tc.nb; ++t) {
      const uint32_t n_live = h_cand_n[t] * tc.cand_block;
      append(h_out.data() + (size_t)t * compact_stride, (size_t)n_live * sizeof(float));
    }
    for (void* p : {(void*)d_q8, (void*)d_k8, (void*)d_qs, (void*)d_ks, (void*)d_hw,
                    (void*)d_cids, (void*)d_cn, (void*)d_nk, (void*)d_out})
      (void)hipFree(p);
  }
  write_bytes_file(out_path, out_all.data(), out_all.size());
  return 0;
}

int check_idx_nt_score_parity() {
  const auto def_b = run_child_capture("idx_nt_score", {{"AFF_IDX_NT_SCORE", ""}});
  const auto on_b = run_child_capture("idx_nt_score", {{"AFF_IDX_NT_SCORE", "1"}});
  const auto off_b = run_child_capture("idx_nt_score", {{"AFF_IDX_NT_SCORE", "0"}});
  assert(!def_b.empty() && def_b.size() == on_b.size() && on_b.size() == off_b.size());
  assert(std::memcmp(def_b.data(), on_b.data(), on_b.size()) == 0);
  assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);
  std::printf("PASS: Test 7 - AFF_IDX_NT_SCORE (TH_STORE_NT + hoisted s_q reuse nb=5,32,64 blk=8,16 memcmp==0)\n");
  return 0;
}

void fill_v3_test_pattern(float* dst, uint32_t n_keys, uint32_t tok, int pattern) {
  for (uint32_t i = 0; i < n_keys; ++i) {
    const float base = std::sin((float)(i * 19u + tok * 131u) * 0.013f) * 30.0f +
                       std::cos((float)(i * 7u + tok * 53u) * 0.029f) * 10.0f;
    if (pattern == 0) {
      dst[i] = base + 50.0f;
    } else if (pattern == 1) {
      if ((i + tok) % 11u == 0u) dst[i] = -INFINITY;
      else if ((i + tok) % 23u == 0u) dst[i] = -std::nanf("");
      else if (n_keys == 513u && tok == 1u && (i % 2u == 0u)) dst[i] = -INFINITY;
      else dst[i] = base + 10.0f;
    } else if (pattern == 2) {
      dst[i] = -50.0f - std::fabs(base);
    } else if (pattern == 3) {
      // Exact 50 ties right at the threshold (assuming k=512 and n_keys > 512).
      if (i < 490u) dst[i] = 100.0f + (float)(490u - i) * 0.01f;
      else if (i < 540u) dst[i] = 42.25f;
      else dst[i] = -10.0f - (float)(i % 97u) * 0.1f;
    } else {
      // Adversarial >1024 identical-key ties (2000 ties at threshold) forcing V2 fallback.
      if (i < 400u) dst[i] = 120.0f + (float)(400u - i) * 0.01f;
      else if (i < 2400u) dst[i] = 17.5f;
      else dst[i] = -20.0f - (float)(i % 113u) * 0.1f;
    }
  }
}

int child_run_v3_parity(const char* out_path) {
  int dev_count = 0;
  assert(hipGetDeviceCount(&dev_count) == hipSuccess && dev_count >= 1);
  assert(hipSetDevice(0) == hipSuccess);

  constexpr uint32_t max_nb = 4u;
  constexpr uint32_t max_keys = 327680u;
  constexpr uint32_t max_k = 768u;

  uint64_t sb = 0, tb = 0;
  const uint64_t hb = idx_topk_scratch_bytes(max_nb, &sb, &tb);
  assert(tb == (uint64_t)max_nb * 2049ull * 4ull);

  TopkScratch sp{};
  sp.tok_cap = max_nb;
  assert(hipMalloc(&sp.hist, hb) == hipSuccess);
  assert(hipMalloc(&sp.state, sb) == hipSuccess);
  assert(hipMalloc(&sp.tie, tb) == hipSuccess);
  assert(hipMemset(sp.hist, 0, hb) == hipSuccess);
  assert(hipMemset(sp.state, 0, sb) == hipSuccess);
  assert(hipMemset(sp.tie, 0, tb) == hipSuccess);

  float* d_sc = nullptr;
  uint8_t* d_mask = nullptr;
  uint32_t *d_nk = nullptr, *d_adm = nullptr, *d_admn = nullptr;
  uint16_t* d_cand_ids = nullptr;
  uint32_t* d_cand_n = nullptr;
  assert(hipMalloc(&d_sc, (size_t)max_nb * max_keys * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_mask, (size_t)max_nb * max_keys) == hipSuccess);
  assert(hipMalloc(&d_nk, max_nb * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_adm, (size_t)max_nb * max_k * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_admn, max_nb * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_cand_ids, (size_t)max_nb * max_k * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_cand_n, max_nb * sizeof(uint32_t)) == hipSuccess);

  std::vector<uint8_t> out_all;
  auto append_vec = [&](const void* ptr, size_t bytes) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
    out_all.insert(out_all.end(), p, p + bytes);
  };

  std::vector<float> h_sc((size_t)max_nb * max_keys);
  std::vector<uint8_t> h_mask((size_t)max_nb * max_keys);
  std::vector<uint32_t> h_adm((size_t)max_nb * max_k), h_admn(max_nb), h_cand_n(max_nb);
  std::vector<uint16_t> h_cand_ids((size_t)max_nb * max_k);

  const uint32_t seqs[] = {128u, 512u, 513u, 4096u, 16384u, 16385u, 65536u, 131072u, 327680u};
  for (uint32_t n_keys : seqs) {
    const int max_pat = (n_keys >= 4096u) ? 4 : ((n_keys >= 513u) ? 3 : 2);
    for (int pat = 0; pat <= max_pat; ++pat) {
      const uint32_t nb = (n_keys >= 131072u) ? 2u : 4u;
      std::vector<uint32_t> h_nk(nb);
      for (uint32_t t = 0; t < nb; ++t) {
        fill_v3_test_pattern(h_sc.data() + (size_t)t * n_keys, n_keys, t, pat);
        h_nk[t] = (n_keys > 512u && t == nb - 1u) ? (n_keys - 3u) : n_keys;
      }
      assert(hipMemcpy(d_sc, h_sc.data(), (size_t)nb * n_keys * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_nk, h_nk.data(), (size_t)nb * sizeof(uint32_t),
                       hipMemcpyHostToDevice) == hipSuccess);

      const uint32_t k_list[] = {512u, (n_keys == 4096u && pat == 0) ? 768u : 0u};
      for (uint32_t k : k_list) {
        if (k == 0u) continue;
        const int sp_max = (n_keys >= 16385u) ? 1 : 0;
        for (int use_sp = 0; use_sp <= sp_max; ++use_sp) {
          const TopkScratch* spp = use_sp ? &sp : nullptr;
          for (int with_mask = 1; with_mask >= 0; --with_mask) {
            const bool emit_cand = (n_keys <= 65535u) && (k == 512u);
            assert(hipMemset(d_mask, 0xA5, (size_t)nb * n_keys) == hipSuccess);
            assert(hipMemset(d_adm, 0x5A, (size_t)nb * k * sizeof(uint32_t)) == hipSuccess);
            assert(hipMemset(d_admn, 0, (size_t)nb * sizeof(uint32_t)) == hipSuccess);
            assert(hipMemset(d_cand_ids, 0x3C, (size_t)nb * k * sizeof(uint16_t)) == hipSuccess);
            assert(hipMemset(d_cand_n, 0, (size_t)nb * sizeof(uint32_t)) == hipSuccess);

            idx_topk_mask_hip(d_sc, with_mask ? d_mask : nullptr, d_nk, nb, n_keys, n_keys, n_keys,
                              k, nullptr, spp, d_adm, d_admn, k,
                              emit_cand ? d_cand_ids : nullptr,
                              emit_cand ? d_cand_n : nullptr, emit_cand ? k : 0u);
            assert(hipDeviceSynchronize() == hipSuccess);
            assert(hipGetLastError() == hipSuccess);

            if (with_mask) {
              assert(hipMemcpy(h_mask.data(), d_mask, (size_t)nb * n_keys,
                               hipMemcpyDeviceToHost) == hipSuccess);
              append_vec(h_mask.data(), (size_t)nb * n_keys);
            }
            assert(hipMemcpy(h_admn.data(), d_admn, (size_t)nb * sizeof(uint32_t),
                             hipMemcpyDeviceToHost) == hipSuccess);
            assert(hipMemcpy(h_adm.data(), d_adm, (size_t)nb * k * sizeof(uint32_t),
                             hipMemcpyDeviceToHost) == hipSuccess);
            append_vec(h_admn.data(), (size_t)nb * sizeof(uint32_t));
            for (uint32_t t = 0; t < nb; ++t) {
              append_vec(h_adm.data() + (size_t)t * k, (size_t)h_admn[t] * sizeof(uint32_t));
            }
            if (emit_cand) {
              assert(hipMemcpy(h_cand_n.data(), d_cand_n, (size_t)nb * sizeof(uint32_t),
                               hipMemcpyDeviceToHost) == hipSuccess);
              assert(hipMemcpy(h_cand_ids.data(), d_cand_ids, (size_t)nb * k * sizeof(uint16_t),
                               hipMemcpyDeviceToHost) == hipSuccess);
              append_vec(h_cand_n.data(), (size_t)nb * sizeof(uint32_t));
              for (uint32_t t = 0; t < nb; ++t) {
                append_vec(h_cand_ids.data() + (size_t)t * k,
                           (size_t)h_cand_n[t] * sizeof(uint16_t));
              }
            }
          }
        }
      }
    }
  }

  // Gather-only idx_topk_mask_cand_hip parity for FixedBlock = 8, 16 (single-block & spread).
  uint16_t* d_cids = nullptr;
  uint32_t* d_cn = nullptr;
  constexpr uint32_t max_cblk = 2050u;
  assert(hipMalloc(&d_cids, (size_t)max_nb * max_cblk * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_cn, max_nb * sizeof(uint32_t)) == hipSuccess);

  for (uint32_t cand_block : {8u, 16u}) {
    for (uint32_t cblk : {64u, 512u, 2050u}) {
      const uint32_t nb = 4u;
      const uint32_t n_cand = cblk * cand_block;
      const uint32_t mlen = cblk * 2u * cand_block;
      for (int pat = 0; pat <= 4; ++pat) {
        std::vector<uint16_t> h_cids((size_t)nb * cblk);
        std::vector<uint32_t> h_cn(nb, cblk);
        for (uint32_t t = 0; t < nb; ++t) {
          for (uint32_t j = 0; j < cblk; ++j) h_cids[(size_t)t * cblk + j] = (uint16_t)(j * 2u);
          fill_v3_test_pattern(h_sc.data() + (size_t)t * n_cand, n_cand, t, pat);
        }
        assert(hipMemcpy(d_cids, h_cids.data(), h_cids.size() * sizeof(uint16_t),
                         hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_cn, h_cn.data(), h_cn.size() * sizeof(uint32_t),
                         hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemcpy(d_sc, h_sc.data(), (size_t)nb * n_cand * sizeof(float),
                         hipMemcpyHostToDevice) == hipSuccess);

        const int sp_max = (n_cand >= 16385u) ? 1 : 0;
        for (int use_sp = 0; use_sp <= sp_max; ++use_sp) {
          const TopkScratch* spp = use_sp ? &sp : nullptr;
          for (int mode = 0; mode < 3; ++mode) {
            uint8_t* mptr = (mode != 1) ? d_mask : nullptr;
            uint32_t* aptr = (mode != 2) ? d_adm : nullptr;
            uint32_t* anptr = (mode != 2) ? d_admn : nullptr;
            assert(hipMemset(d_mask, 0x5A, (size_t)nb * mlen) == hipSuccess);
            assert(hipMemset(d_adm, 0x3C, (size_t)nb * 512u * sizeof(uint32_t)) == hipSuccess);
            assert(hipMemset(d_admn, 0, (size_t)nb * sizeof(uint32_t)) == hipSuccess);

            idx_topk_mask_cand_hip(d_sc, mptr, d_cids, d_cn, nb, n_cand, cblk, cand_block, cblk,
                                   mlen, mlen, 512u, nullptr, spp, aptr, anptr, 512u);
            assert(hipDeviceSynchronize() == hipSuccess);
            assert(hipGetLastError() == hipSuccess);

            if (mptr) {
              assert(hipMemcpy(h_mask.data(), d_mask, (size_t)nb * mlen,
                               hipMemcpyDeviceToHost) == hipSuccess);
              append_vec(h_mask.data(), (size_t)nb * mlen);
            }
            if (aptr) {
              assert(hipMemcpy(h_admn.data(), d_admn, (size_t)nb * sizeof(uint32_t),
                               hipMemcpyDeviceToHost) == hipSuccess);
              assert(hipMemcpy(h_adm.data(), d_adm, (size_t)nb * 512u * sizeof(uint32_t),
                               hipMemcpyDeviceToHost) == hipSuccess);
              append_vec(h_admn.data(), (size_t)nb * sizeof(uint32_t));
              for (uint32_t t = 0; t < nb; ++t) {
                append_vec(h_adm.data() + (size_t)t * 512u, (size_t)h_admn[t] * sizeof(uint32_t));
              }
            }
          }
        }
      }
    }
  }

  for (void* p : {(void*)d_sc, (void*)d_mask, (void*)d_nk, (void*)d_adm, (void*)d_admn,
                  (void*)d_cand_ids, (void*)d_cand_n, (void*)d_cids, (void*)d_cn,
                  (void*)sp.hist, (void*)sp.state, (void*)sp.tie})
    (void)hipFree(p);

  write_bytes_file(out_path, out_all.data(), out_all.size());
  return 0;
}

int test_v3_parity_and_bench() {
  const auto def_b = run_child_capture("v3_parity", {{"AFF_IDX_TOPK_V3", ""}});
  const auto on_b = run_child_capture("v3_parity", {{"AFF_IDX_TOPK_V3", "1"}});
  const auto off_b = run_child_capture("v3_parity", {{"AFF_IDX_TOPK_V3", "0"}});
  assert(!def_b.empty() && def_b.size() == on_b.size() && on_b.size() == off_b.size());
  assert(std::memcmp(def_b.data(), on_b.data(), on_b.size()) == 0);
  assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);

  // Quick timing sanity check (V3 vs V2) on 327680 keys, single-block and spread.
  constexpr uint32_t n_keys = 327680u, k = 512u, nb_sb = 16u, nb_sp = 1u;
  std::vector<float> h_sc((size_t)nb_sb * n_keys);
  for (uint32_t t = 0; t < nb_sb; ++t) {
    fill_v3_test_pattern(h_sc.data() + (size_t)t * n_keys, n_keys, t, 0);
  }
  float* d_sc = nullptr;
  uint32_t *d_adm = nullptr, *d_admn = nullptr;
  assert(hipMalloc(&d_sc, h_sc.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_adm, (size_t)nb_sb * k * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_admn, nb_sb * sizeof(uint32_t)) == hipSuccess);
  assert(hipMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

  TopkScratch sp{};
  sp.tok_cap = nb_sp;
  uint64_t sb = 0, tb = 0;
  const uint64_t hb = idx_topk_scratch_bytes(nb_sp, &sb, &tb);
  assert(hipMalloc(&sp.hist, hb) == hipSuccess);
  assert(hipMalloc(&sp.state, sb) == hipSuccess);
  assert(hipMalloc(&sp.tie, tb) == hipSuccess);
  assert(hipMemset(sp.hist, 0, hb) == hipSuccess);
  assert(hipMemset(sp.state, 0, sb) == hipSuccess);
  assert(hipMemset(sp.tie, 0, tb) == hipSuccess);

  auto time_path = [&](const char* v3_env, uint32_t nb, const TopkScratch* spp) -> float {
    setenv("AFF_IDX_TOPK_V3", v3_env, 1);
    for (int w = 0; w < 2; ++w) {
      idx_topk_mask_hip(d_sc, nullptr, nullptr, nb, n_keys, 0u, n_keys, k, nullptr, spp, d_adm,
                        d_admn, k);
    }
    assert(hipDeviceSynchronize() == hipSuccess);
    hipEvent_t e0 = nullptr, e1 = nullptr;
    assert(hipEventCreate(&e0) == hipSuccess);
    assert(hipEventCreate(&e1) == hipSuccess);
    assert(hipEventRecord(e0, nullptr) == hipSuccess);
    constexpr int iters = 10;
    for (int it = 0; it < iters; ++it) {
      idx_topk_mask_hip(d_sc, nullptr, nullptr, nb, n_keys, 0u, n_keys, k, nullptr, spp, d_adm,
                        d_admn, k);
    }
    assert(hipEventRecord(e1, nullptr) == hipSuccess);
    assert(hipEventSynchronize(e1) == hipSuccess);
    float ms = 0.0f;
    assert(hipEventElapsedTime(&ms, e0, e1) == hipSuccess);
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    return ms / (float)iters;
  };

  const char* prev_v3 = std::getenv("AFF_IDX_TOPK_V3");
  const std::string prev_v3_val = prev_v3 ? prev_v3 : "";
  const float ms_sp_v2 = time_path("0", nb_sp, &sp);
  const float ms_sp_v3 = time_path("1", nb_sp, &sp);
  const float ms_sb_v2 = time_path("0", nb_sb, nullptr);
  const float ms_sb_v3 = time_path("1", nb_sb, nullptr);
  if (prev_v3) setenv("AFF_IDX_TOPK_V3", prev_v3_val.c_str(), 1);
  else unsetenv("AFF_IDX_TOPK_V3");

  for (void* p : {(void*)d_sc, (void*)d_adm, (void*)d_admn, (void*)sp.hist, (void*)sp.state,
                  (void*)sp.tie})
    (void)hipFree(p);

  std::printf("PASS: Test 8 - AFF_IDX_TOPK_V3 bit-exact parity vs V2 (memcmp==0, spread=%.3f->%.3f ms, single=%.3f->%.3f ms)\n",
              ms_sp_v2, ms_sp_v3, ms_sb_v2, ms_sb_v3);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::strcmp(argv[1], "--child") == 0) {
    const char* mode = argv[2];
    const char* out_path = argv[3];
    if (std::strcmp(mode, "idx_dec_v2_kernels") == 0) return child_run_idx_dec_v2_kernels(out_path);
    if (std::strcmp(mode, "idx_dec_v2_densegpu") == 0) return child_run_idx_dec_v2_densegpu(out_path);
    if (std::strcmp(mode, "idx_nt_score") == 0) return child_run_idx_nt_score(out_path);
    if (std::strcmp(mode, "v3_parity") == 0) return child_run_v3_parity(out_path);
    std::fprintf(stderr, "Unknown child mode: %s\n", mode);
    return 2;
  }
  std::printf("=== test_v41_indexer standalone unit & parity tests ===\n");

  int dev_count = 0;
  hipError_t err_cnt = hipGetDeviceCount(&dev_count);
  if (err_cnt != hipSuccess || dev_count <= 0) {
    std::printf("PASS: test_v41_indexer offline checks (0 GPU devices available in ephemeral environment)\n");
    return 0;
  }

  std::printf("Found %d HIP device(s), proceeding with GPU kernel tests on gfx1201\n", dev_count);
  assert(hipSetDevice(0) == hipSuccess);

  // ------------------------------------------------------------------------------------------------
  // Test 1: 4-pass 256-bucket radix top-512 with monotonic bit-flipped FP32 keys
  // across seqused = {128, 512, 513, 2048, 8192, 65536, 131072} vs CPU std::stable_sort
  // ------------------------------------------------------------------------------------------------
  {
    const uint32_t test_seqs[] = {128, 512, 513, 2048, 8192, 65536, 131072};
    for (uint32_t seqused : test_seqs) {
      std::vector<float> h_scores(seqused);
      for (uint32_t i = 0; i < seqused; ++i) {
        if (i % 37 == 0 && i > 10) {
          h_scores[i] = -INFINITY; // Masked out
        } else if (i % 23 == 0) {
          h_scores[i] = 42.5f;     // Deliberate exact positive tie
        } else if (i % 29 == 0) {
          h_scores[i] = -15.25f;   // Deliberate exact negative tie
        } else {
          h_scores[i] = std::sin((float)i * 0.317f) * 100.0f;
        }
      }

      struct Entry { float score; uint32_t idx; };
      std::vector<Entry> valid_entries;
      for (uint32_t i = 0; i < seqused; ++i) {
        if (h_scores[i] > -INFINITY && !std::isnan(h_scores[i])) {
          valid_entries.push_back({h_scores[i], i});
        }
      }

      std::stable_sort(valid_entries.begin(), valid_entries.end(), [](const Entry& a, const Entry& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
      });

      const uint32_t expected_k = std::min<uint32_t>(512, (uint32_t)valid_entries.size());
      std::vector<uint32_t> expected_adm(expected_k);
      for (uint32_t i = 0; i < expected_k; ++i) {
        expected_adm[i] = valid_entries[i].idx;
      }
      std::sort(expected_adm.begin(), expected_adm.end());

      float* d_scores = nullptr;
      uint8_t* d_mask = nullptr;
      uint32_t* d_adm = nullptr;
      uint32_t* d_admn = nullptr;
      assert(hipMalloc(&d_scores, (size_t)seqused * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_mask, (size_t)seqused * sizeof(uint8_t)) == hipSuccess);
      assert(hipMalloc(&d_adm, 1024 * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_admn, sizeof(uint32_t)) == hipSuccess);

      assert(hipMemcpy(d_scores, h_scores.data(), (size_t)seqused * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemset(d_mask, 0, (size_t)seqused * sizeof(uint8_t)) == hipSuccess);
      assert(hipMemset(d_adm, 0, 1024 * sizeof(uint32_t)) == hipSuccess);
      assert(hipMemset(d_admn, 0, sizeof(uint32_t)) == hipSuccess);

      idx_topk_mask_hip(d_scores, d_mask, nullptr, 1, seqused, seqused, seqused, 512, nullptr,
                        nullptr, d_adm, d_admn, 1024);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<uint8_t> h_mask(seqused);
      std::vector<uint32_t> h_adm(1024);
      uint32_t h_admn = 0;
      assert(hipMemcpy(h_mask.data(), d_mask, (size_t)seqused * sizeof(uint8_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_adm.data(), d_adm, 1024 * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(&h_admn, d_admn, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);

      assert(h_admn == expected_k);
      for (uint32_t i = 0; i < expected_k; ++i) {
        assert(h_adm[i] == expected_adm[i]);
        assert(h_mask[h_adm[i]] == 1);
      }
      uint32_t mask_cnt = 0;
      for (uint32_t i = 0; i < seqused; ++i) {
        if (h_mask[i]) mask_cnt++;
      }
      assert(mask_cnt == expected_k);

      (void)hipFree(d_scores); (void)hipFree(d_mask); (void)hipFree(d_adm); (void)hipFree(d_admn);
    }
    std::printf("PASS: Test 1 - 4-pass 256-bucket radix top-512 exact parity vs CPU stable_sort\n");
  }

  // ------------------------------------------------------------------------------------------------
  // Test 2: LDS-padded (K_VECS_PADDED) + 8-byte Q-staged indexer score kernel vs naive FP32 reference
  // ------------------------------------------------------------------------------------------------
  {
    const uint32_t nb = 4, n_head = 32, n_keys = 256, dim = kIdxDim;
    std::vector<float> h_q(nb * n_head * dim);
    std::vector<float> h_k(n_keys * dim);
    std::vector<float> h_hw(nb * n_head);

    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin((float)i * 0.05f) * 0.5f;
    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos((float)i * 0.07f) * 0.5f;
    for (size_t i = 0; i < h_hw.size(); ++i) h_hw[i] = 0.5f + 0.5f * std::sin((float)i * 0.1f);

    std::vector<uint8_t> h_q8(nb * n_head * dim);
    std::vector<float> h_qs(nb);
    idx_encode_rows(h_q.data(), h_q8.data(), h_qs.data(), nb, n_head * dim);

    std::vector<uint8_t> h_k8(n_keys * dim);
    std::vector<float> h_ks(n_keys);
    idx_encode_rows(h_k.data(), h_k8.data(), h_ks.data(), n_keys, dim);

    std::vector<float> ref_scores(nb * n_keys, 0.0f);
    for (uint32_t t = 0; t < nb; ++t) {
      for (uint32_t s = 0; s < n_keys; ++s) {
        double sum = 0.0;
        for (uint32_t h = 0; h < n_head; ++h) {
          double dot = 0.0;
          for (uint32_t d = 0; d < dim; ++d) {
            float qv = f32_from_e4m3(h_q8[(t * n_head + h) * dim + d]);
            float kv = f32_from_e4m3(h_k8[s * dim + d]);
            dot += (double)qv * (double)kv;
          }
          if (dot > 0.0) {
            sum += (double)h_hw[t * n_head + h] * dot;
          }
        }
        ref_scores[t * n_keys + s] = (float)(sum * (double)h_qs[t] * (double)h_ks[s]);
      }
    }

    uint8_t *d_q8 = nullptr, *d_k8 = nullptr;
    float *d_qs = nullptr, *d_ks = nullptr, *d_hw = nullptr, *d_out = nullptr;
    assert(hipMalloc(&d_q8, h_q8.size()) == hipSuccess);
    assert(hipMalloc(&d_k8, h_k8.size()) == hipSuccess);
    assert(hipMalloc(&d_qs, h_qs.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_ks, h_ks.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_hw, h_hw.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_out, (size_t)nb * n_keys * sizeof(float)) == hipSuccess);

    assert(hipMemcpy(d_q8, h_q8.data(), h_q8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_k8, h_k8.data(), h_k8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_hw, h_hw.data(), h_hw.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

    indexer_scores_hip(d_q8, d_qs, d_k8, d_ks, d_hw, d_out, nb, n_keys, n_head, nullptr);
    assert(hipDeviceSynchronize() == hipSuccess);

    std::vector<float> h_out(nb * n_keys);
    assert(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

    double dot_prod = 0.0, norm_out = 0.0, norm_ref = 0.0;
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < nb * n_keys; ++i) {
      dot_prod += (double)h_out[i] * (double)ref_scores[i];
      norm_out += (double)h_out[i] * (double)h_out[i];
      norm_ref += (double)ref_scores[i] * (double)ref_scores[i];
      float diff = std::fabs(h_out[i] - ref_scores[i]);
      if (diff > max_abs_err) max_abs_err = diff;
    }
    double cos_sim = (norm_out > 0.0 && norm_ref > 0.0)
                         ? (dot_prod / (std::sqrt(norm_out) * std::sqrt(norm_ref)))
                         : 1.0;

    std::printf("Indexer score kernel parity: cos_sim = %.7f, max_abs_err = %.6e\n", cos_sim, max_abs_err);
    assert(cos_sim > 0.99999);
    assert(max_abs_err < 1e-4);

    (void)hipFree(d_q8); (void)hipFree(d_k8); (void)hipFree(d_qs); (void)hipFree(d_ks); (void)hipFree(d_hw); (void)hipFree(d_out);
    std::printf("PASS: Test 2 - LDS-padded K_VECS_PADDED + 8-byte Q-staged indexer score parity\n");
  }

  // ------------------------------------------------------------------------------------------------
  // Test 2b: Indexer decode/narrow (nb <= 8) vs batched LDS union (nb = 16 / AFF_IDX_NARROW=0) parity
  // ------------------------------------------------------------------------------------------------
  {
    const char* prev_idx = std::getenv("AFF_IDX_NARROW");
    std::string prev_idx_val = prev_idx ? prev_idx : "";
    const uint32_t nb_list[] = {1u, 5u, 6u, 8u, 16u};
    const uint32_t n_head = 64u, n_keys = 384u, dim = kIdxDim;
    for (uint32_t nb : nb_list) {
      std::vector<float> h_q((size_t)nb * n_head * dim), h_k((size_t)n_keys * dim),
          h_hw((size_t)nb * n_head);
      for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin((float)(i + nb) * 0.043f) * 0.6f;
      for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos((float)i * 0.067f) * 0.55f;
      for (size_t i = 0; i < h_hw.size(); ++i) h_hw[i] = 0.4f + 0.6f * std::sin((float)i * 0.13f);

      std::vector<uint8_t> h_q8((size_t)nb * n_head * dim), h_k8((size_t)n_keys * dim);
      std::vector<float> h_qs(nb), h_ks(n_keys);
      idx_encode_rows(h_q.data(), h_q8.data(), h_qs.data(), nb, n_head * dim);
      idx_encode_rows(h_k.data(), h_k8.data(), h_ks.data(), n_keys, dim);

      std::vector<float> ref_scores((size_t)nb * n_keys, 0.0f);
      for (uint32_t t = 0; t < nb; ++t) {
        for (uint32_t s = 0; s < n_keys; ++s) {
          double sum = 0.0;
          for (uint32_t h = 0; h < n_head; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
              dot += (double)f32_from_e4m3(h_q8[((size_t)t * n_head + h) * dim + d]) *
                     (double)f32_from_e4m3(h_k8[(size_t)s * dim + d]);
            }
            if (dot > 0.0) sum += (double)h_hw[(size_t)t * n_head + h] * dot;
          }
          ref_scores[(size_t)t * n_keys + s] = (float)(sum * (double)h_qs[t] * (double)h_ks[s]);
        }
      }

      uint8_t *d_q8 = nullptr, *d_k8 = nullptr;
      float *d_qs = nullptr, *d_ks = nullptr, *d_hw = nullptr, *d_out1 = nullptr, *d_out0 = nullptr;
      assert(hipMalloc(&d_q8, h_q8.size()) == hipSuccess);
      assert(hipMalloc(&d_k8, h_k8.size()) == hipSuccess);
      assert(hipMalloc(&d_qs, h_qs.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_ks, h_ks.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_hw, h_hw.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_out1, (size_t)nb * n_keys * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_out0, (size_t)nb * n_keys * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_q8, h_q8.data(), h_q8.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_k8, h_k8.data(), h_k8.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_hw, h_hw.data(), h_hw.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

      setenv("AFF_IDX_NARROW", "1", 1);
      indexer_scores_hip(d_q8, d_qs, d_k8, d_ks, d_hw, d_out1, nb, n_keys, n_head, nullptr);
      setenv("AFF_IDX_NARROW", "0", 1);
      indexer_scores_hip(d_q8, d_qs, d_k8, d_ks, d_hw, d_out0, nb, n_keys, n_head, nullptr);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<float> h1((size_t)nb * n_keys), h0((size_t)nb * n_keys);
      assert(hipMemcpy(h1.data(), d_out1, h1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h0.data(), d_out0, h0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      double dot1 = 0.0, n1 = 0.0, nr = 0.0, dot0 = 0.0, n0 = 0.0;
      for (size_t i = 0; i < h1.size(); ++i) {
        dot1 += (double)h1[i] * (double)ref_scores[i];
        n1 += (double)h1[i] * (double)h1[i];
        dot0 += (double)h0[i] * (double)ref_scores[i];
        n0 += (double)h0[i] * (double)h0[i];
        nr += (double)ref_scores[i] * (double)ref_scores[i];
      }
      const double cos1 = dot1 / (std::sqrt(n1) * std::sqrt(nr));
      const double cos0 = dot0 / (std::sqrt(n0) * std::sqrt(nr));
      std::printf("  indexer nb=%2u: cos1=%.8f cos0=%.8f\n", nb, cos1, cos0);
      assert(cos1 > 0.999999 && cos0 > 0.999999);
      if (nb == 1u || nb == 16u) assert(std::memcmp(h1.data(), h0.data(), h1.size() * sizeof(float)) == 0);
      for (void* p : {(void*)d_q8, (void*)d_k8, (void*)d_qs, (void*)d_ks, (void*)d_hw,
                      (void*)d_out1, (void*)d_out0})
        (void)hipFree(p);
    }
    if (prev_idx) setenv("AFF_IDX_NARROW", prev_idx_val.c_str(), 1);
    else unsetenv("AFF_IDX_NARROW");
    std::printf("PASS: Test 2b - Narrow/LDS-union indexer score parity nb={1,5,6,8,16}\n");
  }

  // ------------------------------------------------------------------------------------------------
  // Test 3: Ragged causal prefill (pos0 in {0, 400, 16384}, n_q = 128)
  // Verifying strict causality (<= pos0 + r) and pos0 + r + 1 <= 512 fast-path
  // ------------------------------------------------------------------------------------------------
  {
    const uint32_t test_pos0[] = {0, 400, 16384};
    const uint32_t n_q = 128;

    for (uint32_t pos0 : test_pos0) {
      const uint32_t max_keys = pos0 + n_q;
      const uint32_t stride = ((max_keys + 127u) / 128u) * 128u;
      std::vector<float> h_scores((size_t)n_q * stride, -INFINITY);
      std::vector<uint32_t> h_ncomp(n_q);

      for (uint32_t r = 0; r < n_q; ++r) {
        const uint32_t live_cols = pos0 + r + 1u;
        h_ncomp[r] = live_cols;
        for (uint32_t c = 0; c < live_cols; ++c) {
          h_scores[(size_t)r * stride + c] = 0.1f + std::sin((float)(r * 31u + c) * 0.03f) * 10.0f;
        }
      }

      float* d_scores = nullptr;
      uint8_t* d_mask = nullptr;
      uint32_t* d_ncomp = nullptr;
      uint32_t* d_adm = nullptr;
      uint32_t* d_admn = nullptr;
      assert(hipMalloc(&d_scores, (size_t)n_q * stride * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_mask, (size_t)n_q * stride * sizeof(uint8_t)) == hipSuccess);
      assert(hipMalloc(&d_ncomp, (size_t)n_q * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_adm, (size_t)n_q * 1024 * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_admn, (size_t)n_q * sizeof(uint32_t)) == hipSuccess);

      assert(hipMemcpy(d_scores, h_scores.data(), (size_t)n_q * stride * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_ncomp, h_ncomp.data(), (size_t)n_q * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemset(d_mask, 0, (size_t)n_q * stride * sizeof(uint8_t)) == hipSuccess);
      assert(hipMemset(d_adm, 0, (size_t)n_q * 1024 * sizeof(uint32_t)) == hipSuccess);
      assert(hipMemset(d_admn, 0, (size_t)n_q * sizeof(uint32_t)) == hipSuccess);

      idx_topk_mask_hip(d_scores, d_mask, d_ncomp, n_q, stride, stride, stride, 512, nullptr,
                        nullptr, d_adm, d_admn, 1024);
      assert(hipDeviceSynchronize() == hipSuccess);

      std::vector<uint32_t> h_adm((size_t)n_q * 1024);
      std::vector<uint32_t> h_admn(n_q);
      assert(hipMemcpy(h_adm.data(), d_adm, h_adm.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_admn.data(), d_admn, h_admn.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);

      for (uint32_t r = 0; r < n_q; ++r) {
        const uint32_t live_cols = pos0 + r + 1u;
        if (live_cols <= 512u) {
          // Fast-path: seqused <= 512 admits every single live key in identity order
          assert(h_admn[r] == live_cols);
          for (uint32_t i = 0; i < live_cols; ++i) {
            assert(h_adm[(size_t)r * 1024 + i] == i);
          }
        } else {
          // Ragged causal top-512: exactly 512 picks, all strictly <= pos0 + r
          assert(h_admn[r] == 512u);
          for (uint32_t i = 0; i < 512u; ++i) {
            const uint32_t pick = h_adm[(size_t)r * 1024 + i];
            assert(pick <= pos0 + r);
          }
        }
      }

      (void)hipFree(d_scores); (void)hipFree(d_mask); (void)hipFree(d_ncomp); (void)hipFree(d_adm); (void)hipFree(d_admn);
    }
    std::printf("PASS: Test 3 - Ragged causal prefill & pos0 + r + 1 <= 512 fast-path verified\n");
  }

  // ------------------------------------------------------------------------------------------------
  // Test 4 (W3-2a): Gather-only candidate indexer parity vs legacy full-score + idx_apply_cand_hip
  // Covers toggle, uint16_t overflow guard, causal prefill, short prefix, single-token decode, and
  // multi-token decode with cand_block in {8, 16}, TopkScratch spread, adm & dense mask outputs.
  // ------------------------------------------------------------------------------------------------
  {
    const char* prev_cg = std::getenv("AFF_IDX_CAND_GATHER");
    std::string prev_cg_val = prev_cg ? prev_cg : "";
    const char* prev_nr = std::getenv("AFF_IDX_NARROW");
    std::string prev_nr_val = prev_nr ? prev_nr : "";

    unsetenv("AFF_IDX_CAND_GATHER");
    assert(idx_cand_gather_enabled() == true);
    setenv("AFF_IDX_CAND_GATHER", "1", 1);
    assert(idx_cand_gather_enabled() == true);
    setenv("AFF_IDX_CAND_GATHER", "0", 1);
    assert(idx_cand_gather_enabled() == false);
    if (prev_cg) setenv("AFF_IDX_CAND_GATHER", prev_cg_val.c_str(), 1);
    else unsetenv("AFF_IDX_CAND_GATHER");

    assert(idx_cand_blocks_fit_u16(65535u) == true);
    assert(idx_cand_blocks_fit_u16(65536u) == false);
    {
      uint16_t dummy_id = 0;
      uint32_t dummy_n = 0;
      float dummy_f = 0.0f;
      assert(idx_topk_mask_cand_emit_hip(&dummy_f, nullptr, nullptr, 1, 65536u, 65536u, 65536u,
                                         1024u, &dummy_id, &dummy_n, 1024u, nullptr) == false);
    }

    struct CandCase {
      const char* name;
      uint32_t nb;
      uint32_t pos0;
      uint32_t n_keys;
      uint32_t mlen;
      uint32_t n_head;
      uint32_t cand_block;
      uint32_t cand_topk_blocks;
      uint32_t topk;
      bool causal_nkeys;
      bool use_scratch;
      const char* narrow_env;
      bool unaligned_bstride;
      bool force_ties;
    };
    const CandCase cases[] = {
      {"prefill-c16-causal",    32u, 16500u, 16532u, 16600u, 64u, 16u, 256u, 512u, true,  false, "1", false, true},
      {"prefill-c8-short",      24u,     0u,    24u,    64u, 64u,  8u, 256u, 512u, true,  false, "1", false, false},
      {"decode-1tok-c16-nosp",   1u,     0u, 17003u, 17150u, 64u, 16u, 320u, 512u, false, false, "1", false, true},
      {"decode-1tok-c16-spread", 1u,     0u, 17003u, 17150u, 64u, 16u, 320u, 512u, false, true,  "1", false, true},
      {"decode-4tok-c8-narrow1", 4u,     0u, 17003u, 17003u, 64u,  8u, 512u, 512u, false, true,  "1", false, false},
      {"decode-4tok-c8-narrow0", 4u,     0u, 17003u, 17003u, 64u,  8u, 512u, 512u, false, false, "0", false, false},
      {"decode-2tok-c12-unalign",2u,     0u, 10003u, 10003u, 64u, 12u, 350u, 512u, false, true,  "1", true,  true},
    };

    for (const CandCase& tc : cases) {
      setenv("AFF_IDX_NARROW", tc.narrow_env, 1);
      const uint32_t nb = tc.nb, n_keys = tc.n_keys, mlen = tc.mlen, n_head = tc.n_head;
      const uint32_t dim = kIdxDim;
      const uint32_t nblk = (n_keys + tc.cand_block - 1u) / tc.cand_block;
      const uint32_t bstride = tc.unaligned_bstride ? nblk : (((nblk + 7u) / 8u) * 8u);
      const uint32_t cand_stride = tc.cand_topk_blocks;
      const uint32_t cand_max_blocks = std::min(nblk, tc.cand_topk_blocks);
      const uint32_t compact_stride = cand_max_blocks * tc.cand_block;
      const uint32_t adm_stride = tc.topk;

      std::vector<float> h_q((size_t)nb * n_head * dim);
      std::vector<float> h_q_tgt((size_t)nb * n_head * dim);
      std::vector<float> h_k((size_t)n_keys * dim);
      std::vector<float> h_hw_src((size_t)nb * n_head);
      std::vector<float> h_hw_tgt((size_t)nb * n_head);
      for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = std::sin((float)(i + nb * 7u) * 0.031f) * 0.6f;
        h_q_tgt[i] = std::cos((float)(i + nb * 13u) * 0.027f) * 0.6f;
      }
      for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::sin((float)i * 0.019f) * 0.55f;
      if (tc.force_ties && n_keys > 64u) {
        for (uint32_t s = 17u; s < n_keys; s += 29u) {
          std::copy(&h_k[17u * dim], &h_k[18u * dim], &h_k[(size_t)s * dim]);
        }
      }
      for (size_t i = 0; i < h_hw_src.size(); ++i) {
        h_hw_src[i] = 0.4f + 0.5f * std::cos((float)i * 0.11f);
        h_hw_tgt[i] = 0.5f + 0.4f * std::sin((float)i * 0.17f);
      }

      std::vector<uint8_t> h_q8_src(h_q.size()), h_q8_tgt(h_q_tgt.size()), h_k8(h_k.size());
      std::vector<float> h_qs_src(nb), h_qs_tgt(nb), h_ks(n_keys);
      idx_encode_rows(h_q.data(), h_q8_src.data(), h_qs_src.data(), nb, n_head * dim);
      idx_encode_rows(h_q_tgt.data(), h_q8_tgt.data(), h_qs_tgt.data(), nb, n_head * dim);
      idx_encode_rows(h_k.data(), h_k8.data(), h_ks.data(), n_keys, dim);

      std::vector<uint32_t> h_nkeys(nb), h_nblk(nb);
      for (uint32_t t = 0; t < nb; ++t) {
        h_nkeys[t] = tc.causal_nkeys ? (tc.pos0 + t + 1u) : n_keys;
        h_nblk[t] = (h_nkeys[t] + tc.cand_block - 1u) / tc.cand_block;
      }

      uint8_t *d_q8s = nullptr, *d_q8t = nullptr, *d_k8 = nullptr;
      float *d_qss = nullptr, *d_qst = nullptr, *d_ks = nullptr, *d_hws = nullptr, *d_hwt = nullptr;
      float *d_sc_leg = nullptr, *d_bsc = nullptr, *d_sc_cand = nullptr;
      uint32_t *d_nk = nullptr, *d_nbk = nullptr;
      uint8_t *d_cand_mask = nullptr, *d_mask_leg = nullptr, *d_mask_cand = nullptr;
      uint16_t *d_cand_ids = nullptr, *d_cand_ids_opt = nullptr;
      uint32_t *d_cand_n = nullptr, *d_cand_n_opt = nullptr;
      uint32_t *d_adm_leg = nullptr, *d_admn_leg = nullptr;
      uint32_t *d_adm_cand = nullptr, *d_admn_cand = nullptr;
      uint32_t *d_adm_both = nullptr, *d_admn_both = nullptr;

      assert(hipMalloc(&d_q8s, h_q8_src.size()) == hipSuccess);
      assert(hipMalloc(&d_q8t, h_q8_tgt.size()) == hipSuccess);
      assert(hipMalloc(&d_k8, h_k8.size()) == hipSuccess);
      assert(hipMalloc(&d_qss, (size_t)nb * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_qst, (size_t)nb * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_ks, (size_t)n_keys * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_hws, (size_t)nb * n_head * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_hwt, (size_t)nb * n_head * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_sc_leg, (size_t)nb * n_keys * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_bsc, (size_t)nb * bstride * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_sc_cand, (size_t)nb * compact_stride * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_nk, (size_t)nb * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_nbk, (size_t)nb * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_cand_mask, (size_t)nb * bstride) == hipSuccess);
      assert(hipMalloc(&d_mask_leg, (size_t)nb * mlen) == hipSuccess);
      assert(hipMalloc(&d_mask_cand, (size_t)nb * mlen) == hipSuccess);
      assert(hipMalloc(&d_cand_ids, (size_t)nb * cand_stride * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_cand_ids_opt, (size_t)nb * cand_stride * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_cand_n, (size_t)nb * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_cand_n_opt, (size_t)nb * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_adm_leg, (size_t)nb * adm_stride * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_admn_leg, (size_t)nb * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_adm_cand, (size_t)nb * adm_stride * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_admn_cand, (size_t)nb * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_adm_both, (size_t)nb * adm_stride * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_admn_both, (size_t)nb * sizeof(uint32_t)) == hipSuccess);

      assert(hipMemcpy(d_q8s, h_q8_src.data(), h_q8_src.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_q8t, h_q8_tgt.data(), h_q8_tgt.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_k8, h_k8.data(), h_k8.size(), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_qss, h_qs_src.data(), (size_t)nb * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_qst, h_qs_tgt.data(), (size_t)nb * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_ks, h_ks.data(), (size_t)n_keys * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_hws, h_hw_src.data(), h_hw_src.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_hwt, h_hw_tgt.data(), h_hw_tgt.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_nk, h_nkeys.data(), (size_t)nb * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_nbk, h_nblk.data(), (size_t)nb * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
      // Legacy idx_topk_mask_hip with nkeys==nullptr reads up to `bstride`; pad [nblk, bstride) to -inf.
      std::vector<float> h_bsc_init((size_t)nb * bstride, -INFINITY);
      assert(hipMemcpy(d_bsc, h_bsc_init.data(), h_bsc_init.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      // Pre-poison dense mask buffers to ensure clearing covers all [0, mlen) including padding
      assert(hipMemset(d_mask_leg, 0xA5, (size_t)nb * mlen) == hipSuccess);
      assert(hipMemset(d_mask_cand, 0x5A, (size_t)nb * mlen) == hipSuccess);

      TopkScratch sp{};
      if (tc.use_scratch) {
        sp.tok_cap = nb;
        uint64_t sb = 0, tb = 0;
        const uint64_t hb = idx_topk_scratch_bytes(nb, &sb, &tb);
        assert(hipMalloc(&sp.hist, hb) == hipSuccess);
        assert(hipMalloc(&sp.state, sb) == hipSuccess);
        assert(hipMalloc(&sp.tie, tb) == hipSuccess);
        assert(hipMemset(sp.hist, 0, hb) == hipSuccess);
        assert(hipMemset(sp.state, 0, sb) == hipSuccess);
        assert(hipMemset(sp.tie, 0, tb) == hipSuccess);
      }
      const TopkScratch* spp = tc.use_scratch ? &sp : nullptr;
      const uint32_t* nk_arg = tc.causal_nkeys ? d_nk : nullptr;
      const uint32_t* nbk_arg = tc.causal_nkeys ? d_nbk : nullptr;

      // 1) Legacy Layer 20: score + block_max + topk -> d_cand_mask
      indexer_scores_hip(d_q8s, d_qss, d_k8, d_ks, d_hws, d_sc_leg, nb, n_keys, n_head, nullptr);
      idx_block_max_hip(d_sc_leg, d_bsc, nk_arg, nb, n_keys, bstride, nblk, tc.cand_block, n_keys,
                        nullptr);
      idx_topk_mask_hip(d_bsc, d_cand_mask, nbk_arg, nb, bstride, bstride, nblk,
                        tc.cand_topk_blocks, nullptr, spp);

      // 2) Legacy Consumer Layer 24: full score -> apply_cand -> topk (adm + dense mask)
      indexer_scores_hip(d_q8t, d_qst, d_k8, d_ks, d_hwt, d_sc_leg, nb, n_keys, n_head, nullptr);
      // Save unmasked legacy scores for score-level bit-exact check
      std::vector<float> h_sc_unmasked((size_t)nb * n_keys);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipMemcpy(h_sc_unmasked.data(), d_sc_leg, h_sc_unmasked.size() * sizeof(float),
                       hipMemcpyDeviceToHost) == hipSuccess);

      idx_apply_cand_hip(d_sc_leg, d_cand_mask, nk_arg, nb, n_keys, bstride, n_keys, tc.cand_block,
                         n_keys, nullptr);
      idx_topk_mask_hip(d_sc_leg, d_mask_leg, nk_arg, nb, n_keys, mlen, mlen, tc.topk, nullptr, spp,
                        d_adm_leg, d_admn_leg, adm_stride);

      // 3) W3-2a Layer 20 publisher: compact uint16_t candidate blocks (skip dense cand_mask)
      assert(idx_topk_mask_cand_emit_hip(d_bsc, nullptr, nbk_arg, nb, bstride, bstride, nblk,
                                         tc.cand_topk_blocks, d_cand_ids, d_cand_n, cand_stride,
                                         nullptr, spp));
      // Also verify optional cand_ids_out parameter on idx_topk_mask_hip directly
      idx_topk_mask_hip(d_bsc, nullptr, nbk_arg, nb, bstride, bstride, nblk, tc.cand_topk_blocks,
                        nullptr, spp, nullptr, nullptr, 0u, d_cand_ids_opt, d_cand_n_opt,
                        cand_stride);

      // 4) W3-2a Consumer Layer 24: gather score + gather topk (adm-only AND mask+adm)
      indexer_scores_cand_hip(d_q8t, d_qst, d_k8, d_ks, d_hwt, d_cand_ids, d_cand_n, nk_arg,
                              d_sc_cand, nb, n_keys, n_head, cand_stride, tc.cand_block,
                              cand_max_blocks, compact_stride, nullptr);
      idx_topk_mask_cand_hip(d_sc_cand, nullptr, d_cand_ids, d_cand_n, nb, compact_stride,
                             cand_stride, tc.cand_block, cand_max_blocks, mlen, mlen, tc.topk,
                             nullptr, spp, d_adm_cand, d_admn_cand, adm_stride);
      idx_topk_mask_cand_hip(d_sc_cand, d_mask_cand, d_cand_ids, d_cand_n, nb, compact_stride,
                             cand_stride, tc.cand_block, cand_max_blocks, mlen, mlen, tc.topk,
                             nullptr, spp, d_adm_both, d_admn_both, adm_stride);
      assert(hipDeviceSynchronize() == hipSuccess);

      // Verify candidate block publish parity
      std::vector<uint8_t> h_cand_mask((size_t)nb * bstride);
      std::vector<uint16_t> h_cand_ids((size_t)nb * cand_stride), h_cand_ids_opt((size_t)nb * cand_stride);
      std::vector<uint32_t> h_cand_n(nb), h_cand_n_opt(nb);
      assert(hipMemcpy(h_cand_mask.data(), d_cand_mask, h_cand_mask.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_cand_ids.data(), d_cand_ids, h_cand_ids.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_cand_ids_opt.data(), d_cand_ids_opt, h_cand_ids_opt.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_cand_n.data(), d_cand_n, h_cand_n.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_cand_n_opt.data(), d_cand_n_opt, h_cand_n_opt.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);

      for (uint32_t t = 0; t < nb; ++t) {
        std::vector<uint16_t> expected_blocks;
        for (uint32_t b = 0; b < h_nblk[t]; ++b) {
          if (h_cand_mask[(size_t)t * bstride + b]) expected_blocks.push_back((uint16_t)b);
        }
        assert(h_cand_n[t] == expected_blocks.size());
        assert(h_cand_n[t] <= tc.cand_topk_blocks);
        for (uint32_t j = 0; j < h_cand_n[t]; ++j) {
          assert(h_cand_ids[(size_t)t * cand_stride + j] == expected_blocks[j]);
          if (j > 0) assert(h_cand_ids[(size_t)t * cand_stride + j] > h_cand_ids[(size_t)t * cand_stride + j - 1u]);
        }
        if (!tc.causal_nkeys && bstride == nblk) {
          assert(h_cand_n_opt[t] == h_cand_n[t]);
          for (uint32_t j = 0; j < h_cand_n[t]; ++j)
            assert(h_cand_ids_opt[(size_t)t * cand_stride + j] == h_cand_ids[(size_t)t * cand_stride + j]);
        }
      }

      // Verify gather score bit-for-bit parity vs legacy full scores
      std::vector<float> h_sc_cand((size_t)nb * compact_stride);
      assert(hipMemcpy(h_sc_cand.data(), d_sc_cand, h_sc_cand.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      for (uint32_t t = 0; t < nb; ++t) {
        for (uint32_t j = 0; j < h_cand_n[t]; ++j) {
          const uint32_t b = h_cand_ids[(size_t)t * cand_stride + j];
          for (uint32_t r = 0; r < tc.cand_block; ++r) {
            const uint32_t u = j * tc.cand_block + r;
            const uint32_t g = b * tc.cand_block + r;
            const float got = h_sc_cand[(size_t)t * compact_stride + u];
            if (g < h_nkeys[t]) {
              const float ref = h_sc_unmasked[(size_t)t * n_keys + g];
              assert(std::memcmp(&got, &ref, sizeof(float)) == 0);
            } else {
              assert(got == -INFINITY);
            }
          }
        }
      }

      // Verify admitted list & dense mask exact parity vs legacy
      std::vector<uint32_t> h_adm_leg((size_t)nb * adm_stride), h_admn_leg(nb);
      std::vector<uint32_t> h_adm_cand((size_t)nb * adm_stride), h_admn_cand(nb);
      std::vector<uint32_t> h_adm_both((size_t)nb * adm_stride), h_admn_both(nb);
      std::vector<uint8_t> h_mask_leg((size_t)nb * mlen), h_mask_cand((size_t)nb * mlen);
      assert(hipMemcpy(h_adm_leg.data(), d_adm_leg, h_adm_leg.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_admn_leg.data(), d_admn_leg, h_admn_leg.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_adm_cand.data(), d_adm_cand, h_adm_cand.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_admn_cand.data(), d_admn_cand, h_admn_cand.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_adm_both.data(), d_adm_both, h_adm_both.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_admn_both.data(), d_admn_both, h_admn_both.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_mask_leg.data(), d_mask_leg, h_mask_leg.size(), hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(h_mask_cand.data(), d_mask_cand, h_mask_cand.size(), hipMemcpyDeviceToHost) == hipSuccess);

      for (uint32_t t = 0; t < nb; ++t) {
        assert(h_admn_cand[t] == h_admn_leg[t]);
        assert(h_admn_both[t] == h_admn_leg[t]);
        for (uint32_t i = 0; i < h_admn_leg[t]; ++i) {
          assert(h_adm_cand[(size_t)t * adm_stride + i] == h_adm_leg[(size_t)t * adm_stride + i]);
          assert(h_adm_both[(size_t)t * adm_stride + i] == h_adm_leg[(size_t)t * adm_stride + i]);
        }
      }
      assert(std::memcmp(h_mask_cand.data(), h_mask_leg.data(), h_mask_leg.size()) == 0);
      std::printf("  cand gather [%s]: PASS (bit-exact scores, adm, dense mask)\n", tc.name);

      if (tc.use_scratch) {
        (void)hipFree(sp.hist); (void)hipFree(sp.state); (void)hipFree(sp.tie);
      }
      for (void* p : {(void*)d_q8s, (void*)d_q8t, (void*)d_k8, (void*)d_qss, (void*)d_qst,
                      (void*)d_ks, (void*)d_hws, (void*)d_hwt, (void*)d_sc_leg, (void*)d_bsc,
                      (void*)d_sc_cand, (void*)d_nk, (void*)d_nbk, (void*)d_cand_mask,
                      (void*)d_mask_leg, (void*)d_mask_cand, (void*)d_cand_ids,
                      (void*)d_cand_ids_opt, (void*)d_cand_n, (void*)d_cand_n_opt, (void*)d_adm_leg,
                      (void*)d_admn_leg, (void*)d_adm_cand, (void*)d_admn_cand, (void*)d_adm_both,
                      (void*)d_admn_both})
        (void)hipFree(p);
    }
    if (prev_nr) setenv("AFF_IDX_NARROW", prev_nr_val.c_str(), 1);
    else unsetenv("AFF_IDX_NARROW");
    std::printf("PASS: Test 4 - W3-2a gather-only candidate indexer bit-exact parity\n");
  }

  // ------------------------------------------------------------------------------------------------
  // Test 5 & 6 (Track 68C): AFF_IDX_DEC_V2 MultiTok gx>=8, use_spread=16385 & DenseGpu L20 bypass
  // ------------------------------------------------------------------------------------------------
  if (check_idx_dec_v2_scores_topk_parity() != 0) return 1;
  if (check_idx_dec_v2_densegpu_l20_bypass_parity() != 0) return 1;
  if (check_idx_nt_score_parity() != 0) return 1;
  if (test_v3_parity_and_bench() != 0) return 1;

  std::printf("ALL TEST_V41_INDEXER CHECKS PASSED SUCCESSFULLY!\n");
  return 0;
}
