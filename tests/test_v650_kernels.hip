#include "engine/host_pool.h"
#include "format/aff_format.h"
#include "format/aff_reader.h"
#include "format/aff_writer.h"
#include "gpu/attention_gpu.h"
#include "gpu/attn_flash.h"
#include "gpu/batch_kernels.h"
#include "gpu/dense_gpu.h"
#include "gpu/engram_gpu.h"
#include "gpu/expert_kernel_hip.h"
#include "gpu/hip_common.h"
#include "gpu/indexer_gpu.h"
#include "gpu/moe_plan.h"
#include "gpu/sampler_gpu.h"
#include "gpu/static_placement.h"
#include "gpu/tp_allreduce.h"

namespace aff {
bool tp_ar_fp8_batch_hc_expand_live(TpContext& ctx, uint16_t* const out_hc[kTpMaxRanks],
                                    float* const block[kTpMaxRanks],
                                    const uint16_t* const hc[kTpMaxRanks],
                                    const float* const post[kTpMaxRanks],
                                    const float* const comb[kTpMaxRanks], uint32_t n_embd,
                                    uint32_t n_hc, uint32_t nb, uint32_t n_live,
                                    bool has_control, int zb);
}  // namespace aff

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
#include <limits>
#include <string>
#include <utility>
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

void decode_fp8r_row_cpu(const uint8_t* row, float* dst, uint32_t width) {
  float scale = 0.0f;
  std::memcpy(&scale, row + width, sizeof(float));
  for (uint32_t d = 0; d < width; ++d) {
    dst[d] = e4m3_to_f32_cpu(row[d]) * scale;
  }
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
  if (bytes > 0u) {
    assert(std::fwrite(data, 1, bytes, f) == bytes);
  }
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
  if (sz > 0) {
    assert(std::fread(out.data(), 1, (size_t)sz, f) == (size_t)sz);
  }
  assert(std::fclose(f) == 0);
  return out;
}

// Execute a clean child process of this test binary so `static`-cached env vars in `src/gpu/`
// are freshly evaluated for both A and B arms.
std::vector<uint8_t> run_child_capture(const char* mode,
                                       const std::vector<std::pair<std::string, std::string>>& envs) {
  static uint64_t seq = 0;
  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v650_child_" + std::to_string((long)::getpid()) + "_" +
             std::to_string(++seq) + ".bin";

  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    for (const auto& kv : envs) {
      if (kv.second.empty()) ::unsetenv(kv.first.c_str());
      else ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    }
    char* const argv_c[] = {
        const_cast<char*>("test_v650_kernels"),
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

void write_synthetic_aff(const std::string& path, uint32_t n_layer, uint32_t n_expert,
                         uint64_t hidden, uint64_t inter, aff::AffQuant quant) {
  const uint64_t n_total = (uint64_t)n_layer * n_expert;
  const aff::ExpertGeometry geom{hidden, inter, quant, quant, quant};
  aff::AffMatrixDesc mg{}, mu{}, md{};
  const uint64_t raw_stride = aff::compute_expert_layout(geom, mg, mu, md);
  assert(raw_stride > 0u);

  std::vector<uint8_t> g_data(mg.data_size), g_sc(mg.scale_size), g_rs(mg.rscale_size);
  std::vector<uint8_t> u_data(mu.data_size), u_sc(mu.scale_size), u_rs(mu.rscale_size);
  std::vector<uint8_t> d_data(md.data_size), d_sc(md.scale_size), d_rs(md.rscale_size);
  auto fill_pat = [](std::vector<uint8_t>& v, uint8_t tag) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t)((i * 37u + tag) & 0xffu);
  };
  auto fill_rscales = [](std::vector<uint8_t>& v, uint8_t tag) {
    const size_t n = v.size() / sizeof(uint16_t);
    uint16_t* p = reinterpret_cast<uint16_t*>(v.data());
    for (size_t i = 0; i < n; ++i) {
      const float rs = 0.25f + 0.01f * (float)((i + tag) % 23u);
      p[i] = f32_to_bf16_cpu((i & 1u) ? -rs : rs);
    }
  };
  std::vector<float> prof(n_total);
  for (uint64_t i = 0; i < n_total; ++i) prof[i] = (float)(n_total - i);

  aff::AffWriter wr;
  std::string werr;
  std::vector<aff::LayerDecl> ldecls(n_layer, aff::LayerDecl{n_expert, geom});
  assert(wr.begin(path, R"({"test":"v650_kernels"})", ldecls, {}, &werr));
  for (uint32_t l = 0; l < n_layer; ++l) {
    for (uint32_t e = 0; e < n_expert; ++e) {
      const uint8_t tag = (uint8_t)(l * 131u + e + 1u);
      fill_pat(g_data, tag);
      fill_pat(g_sc, (uint8_t)(tag + 1u));
      fill_rscales(g_rs, (uint8_t)(tag + 2u));
      fill_pat(u_data, (uint8_t)(tag + 3u));
      fill_pat(u_sc, (uint8_t)(tag + 4u));
      fill_rscales(u_rs, (uint8_t)(tag + 5u));
      fill_pat(d_data, (uint8_t)(tag + 6u));
      fill_pat(d_sc, (uint8_t)(tag + 7u));
      fill_rscales(d_rs, (uint8_t)(tag + 8u));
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

aff::Codebook make_synthetic_q2p875_q4_codebook() {
  aff::Codebook cb;
  cb.pair = 4u;
  cb.variants = 2u;
  cb.k = 1024u;
  cb.v.resize((size_t)cb.variants * cb.k * cb.pair);
  for (size_t i = 0; i < cb.v.size(); ++i) {
    const uint32_t mag = 1u + ((i * 5u + 3u) % 7u);
    const float sgn = ((i * 3u) & 1u) ? -1.0f : 1.0f;
    cb.v[i] = sgn * (0.0625f * (float)mag);
  }
  return cb;
}

// ------------------------------------------------------------------------------------------------
// Child worker for Test 1A & 1B: StaticPlacement::run_batch_device mixed resident+pooled experts
// ------------------------------------------------------------------------------------------------
int child_run_moe_batch(const char* out_path, bool also_verify_fp4_gemm) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  const size_t R = devs.size() >= 2u ? 2u : 1u;
  std::vector<int> dev_ids(devs.begin(), devs.begin() + R);

  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v650_moe_" + std::to_string((long)::getpid()) + ".aff";
  const uint32_t n_layer = 1u, n_expert = 16u;
  const uint64_t hidden = 512u, inter = 1024u;
  write_synthetic_aff(tmp.path, n_layer, n_expert, hidden, inter, aff::AFF_Q2P875_Q4);

  aff::AffReader rd;
  std::string err;
  assert(rd.open(tmp.path, &err));
  const aff::Codebook cb = make_synthetic_q2p875_q4_codebook();

  const uint32_t max_nb = 32u, k = 6u;
  aff::StaticPlacement sp;
  sp.set_rank_plan(dev_ids.data(), R);
  sp.set_driver_headroom_mib(64.0);
  // Tiny budget (~1 MiB) leaves resident experts + pooled experts for mixed-tier dispatch.
  assert(sp.init(&rd, cb, /*budget_gib=*/0.001, n_layer, n_expert, max_nb, k, &err));

  std::vector<hipStream_t> cst(R, nullptr);
  std::vector<void*> cst_ptrs(R, nullptr);
  for (size_t d = 0; d < R; ++d) {
    assert(hipSetDevice(dev_ids[d]) == hipSuccess);
    assert(hipStreamCreateWithFlags(&cst[d], hipStreamNonBlocking) == hipSuccess);
    cst_ptrs[d] = (void*)cst[d];
  }
  sp.set_compute_streams(cst_ptrs.data(), R);

  aff::HostExpertPool pool;
  assert(pool.init(&rd, /*budget_bytes=*/(64ull << 20),
                   [](void*, uint32_t, uint32_t) { return true; }, nullptr, n_layer, n_expert,
                   &err, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0u, 0u));
  assert(sp.set_host_pool(&pool));
  assert(sp.pool_full());

  const bool prev_colgroup = aff::expert_planes_are_colgroup_major();
  const uint32_t prev_fmt = aff::expert_wire_format();
  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_wire_format(aff::expert_wire_format_for_quant(aff::AFF_Q2P875_Q4));

  std::vector<uint32_t> res_exps, pool_exps;
  for (uint32_t e = 0; e < n_expert; ++e) {
    if (sp.resident(0u, e)) res_exps.push_back(e);
    else pool_exps.push_back(e);
  }
  assert(!pool_exps.empty());

  std::vector<float> all_out;
  for (uint32_t nb : {6u, 32u}) {
    std::vector<float> h_x((size_t)hidden * nb);
    for (size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = 0.25f * std::sin((float)((i + nb * 7u) % 251u) * 0.053f);
    }
    std::vector<uint32_t> h_sel((size_t)nb * k);
    std::vector<float> h_wt((size_t)nb * k);
    for (uint32_t t = 0; t < nb; ++t) {
      for (uint32_t s = 0; s < k; ++s) {
        if (also_verify_fp4_gemm) {
          h_sel[t * k + s] = pool_exps[(t * 3u + s) % pool_exps.size()];
        } else if (!res_exps.empty() && (s % 2u == 0u)) {
          h_sel[t * k + s] = res_exps[(t + s) % res_exps.size()];
        } else {
          h_sel[t * k + s] = pool_exps[(t + s) % pool_exps.size()];
        }
        h_wt[t * k + s] = 0.12f + 0.04f * (float)s;
      }
    }

    std::vector<float*> d_x(R, nullptr), d_block(R, nullptr), d_wt(R, nullptr);
    std::vector<uint32_t*> d_sel(R, nullptr);
    std::vector<const float*> dx_ro(R, nullptr);
    std::vector<aff::StaticPlacement::RouteDev> routes(R);
    for (size_t d = 0; d < R; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipMalloc(&d_x[d], h_x.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_block[d], h_x.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_sel[d], h_sel.size() * sizeof(uint32_t)) == hipSuccess);
      assert(hipMalloc(&d_wt[d], h_wt.size() * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_x[d], h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemset(d_block[d], 0, h_x.size() * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_sel[d], h_sel.data(), h_sel.size() * sizeof(uint32_t),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_wt[d], h_wt.data(), h_wt.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      dx_ro[d] = d_x[d];
      routes[d] = aff::StaticPlacement::RouteDev{d_sel[d], d_wt[d], nullptr};
    }

    std::vector<uint8_t> handled((size_t)nb * k, 0u);
    const uint32_t taken =
        sp.run_batch_device(0u, h_sel.data(), h_wt.data(), nb, k, dx_ro.data(), d_block.data(), nb,
                            (uint32_t)hidden, (uint32_t)inter, 7.0f, cst_ptrs.data(),
                            handled.data(), routes.data());
    assert(taken == (uint32_t)(R * nb * k));
    for (uint8_t h : handled) assert(h == 1u);

    for (size_t d = 0; d < R; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipStreamSynchronize(cst[d]) == hipSuccess);
      assert(hipGetLastError() == hipSuccess);
    }

    std::vector<float> h_out(h_x.size());
    assert(hipSetDevice(dev_ids[0]) == hipSuccess);
    assert(hipMemcpy(h_out.data(), d_block[0], h_out.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    for (float v : h_out) assert(std::isfinite(v));
    all_out.insert(all_out.end(), h_out.begin(), h_out.end());

    for (size_t d = 0; d < R; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      (void)hipFree(d_x[d]);
      (void)hipFree(d_block[d]);
      (void)hipFree(d_sel[d]);
      (void)hipFree(d_wt[d]);
    }
  }

  // Also verify expert_gemm_wmma_hip against CPU dequant+matmul reference under current HALFTR_DEDUP.
  if (also_verify_fp4_gemm) {
    assert(hipSetDevice(dev_ids[0]) == hipSuccess);
    const uint32_t rows = 128u, cols = 512u, sc_cols = cols / 128u;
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

    const size_t code_bytes = (size_t)rows * (cols / 2u * 5u / 8u);
    const size_t field_bytes = (size_t)rows * (cols / 16u * 6u / 8u);
    std::vector<uint8_t> h_codes(code_bytes), h_fields(field_bytes);
    for (size_t i = 0; i < code_bytes; ++i) h_codes[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
    for (size_t i = 0; i < field_bytes; ++i) h_fields[i] = (uint8_t)((i * 41u + 7u) & 0xFFu);
    std::vector<uint8_t> tr_codes(code_bytes), tr_fields(field_bytes);
    aff::expert_transpose_plane_host(h_codes.data(), h_fields.data(), tr_codes.data(),
                                     tr_fields.data(), rows, cols);
    std::vector<uint16_t> h_rscales(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      const float rs = 0.5f + 0.01f * (float)(r % 37u);
      h_rscales[r] = f32_to_bf16_cpu((r & 1u) ? -rs : rs);
    }

    const uint32_t nt = 16u;
    std::vector<uint8_t> h_x8((size_t)nt * cols);
    std::vector<float> h_xs((size_t)nt * sc_cols);
    for (uint32_t t = 0; t < nt; ++t) {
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

    float *d_cb = nullptr, *d_xs = nullptr, *d_y = nullptr;
    uint8_t *d_x8 = nullptr, *d_codes = nullptr, *d_fields = nullptr;
    uint16_t* d_rs = nullptr;
    aff::ExpertTile* d_tiles = nullptr;
    assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
    assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_codes, code_bytes) == hipSuccess);
    assert(hipMalloc(&d_fields, field_bytes) == hipSuccess);
    assert(hipMalloc(&d_rs, rows * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_y, (size_t)rows * nt * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_tiles, sizeof(aff::ExpertTile)) == hipSuccess);

    assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_codes, tr_codes.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_fields, tr_fields.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_rs, h_rscales.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) ==
           hipSuccess);

    aff::ExpertTile tile{};
    tile.data = d_codes;
    tile.fields = d_fields;
    tile.rscales = d_rs;
    tile.y = d_y;
    tile.nt = nt;
    tile.ld = nt;
    assert(hipMemcpy(d_tiles, &tile, sizeof(tile), hipMemcpyHostToDevice) == hipSuccess);

    aff::expert_gemm_wmma_hip(d_tiles, 1u, nt, d_x8, d_xs, d_cb, rows, cols, wscale, cst[0],
                              /*y_bf16=*/false, /*allow_recon=*/false, nullptr);
    assert(hipStreamSynchronize(cst[0]) == hipSuccess);
    assert(hipGetLastError() == hipSuccess);

    std::vector<float> got_y((size_t)rows * nt);
    assert(hipMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), hipMemcpyDeviceToHost) ==
           hipSuccess);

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
    for (uint32_t r = 0; r < rows; ++r) {
      const float rs = bf16_to_f32_cpu(h_rscales[r]) * wscale;
      for (uint32_t t = 0; t < nt; ++t) {
        double acc = 0.0;
        for (uint32_t kb = 0; kb < sc_cols; ++kb) {
          double blk = 0.0;
          for (uint32_t c = kb * 128u; c < (kb + 1u) * 128u; ++c) {
            blk += (double)h_w_ref[(size_t)r * cols + c] *
                   (double)e4m3_to_f32_cpu(h_x8[(size_t)t * cols + c]);
          }
          acc += blk * (double)h_xs[(size_t)t * sc_cols + kb];
        }
        const float ref = (float)(acc * (double)rs);
        assert(std::fabs(got_y[(size_t)r * nt + t] - ref) < 1e-2f);
      }
    }

    for (void* p : {(void*)d_cb, (void*)d_x8, (void*)d_xs, (void*)d_codes, (void*)d_fields,
                    (void*)d_rs, (void*)d_y, (void*)d_tiles}) {
      (void)hipFree(p);
    }
  }

  aff::expert_set_plane_layout_colgroup(prev_colgroup);
  aff::expert_set_wire_format(prev_fmt);
  for (size_t d = 0; d < R; ++d) {
    assert(hipSetDevice(dev_ids[d]) == hipSuccess);
    assert(hipStreamDestroy(cst[d]) == hipSuccess);
  }
  write_bytes_file(out_path, all_out.data(), all_out.size() * sizeof(float));
  return 0;
}

int check_moe_unified_stream_and_pooled_mall_parity() {
  const std::vector<uint8_t> out_unified =
      run_child_capture("moe_stream", {{"AFF_MOE_UNIFIED_STREAM", "1"}, {"AFF_MOE_SINGLE_JOIN", "1"}});
  const std::vector<uint8_t> out_dual =
      run_child_capture("moe_stream", {{"AFF_MOE_UNIFIED_STREAM", "0"}, {"AFF_MOE_SINGLE_JOIN", "1"}});
  assert(!out_unified.empty() && out_unified.size() == out_dual.size());
  assert(std::memcmp(out_unified.data(), out_dual.data(), out_unified.size()) == 0);

  const std::vector<uint8_t> out_mall_on = run_child_capture(
      "pooled_mall",
      {{"AFF_POOLED_MALL_MULTI", "1"}, {"AFF_EXPERT_HALFTR_DEDUP", "0"}, {"HALFTR_DEDUP", "0"}});
  const std::vector<uint8_t> out_mall_off = run_child_capture(
      "pooled_mall",
      {{"AFF_POOLED_MALL_MULTI", "0"}, {"AFF_EXPERT_HALFTR_DEDUP", "0"}, {"HALFTR_DEDUP", "0"}});
  assert(!out_mall_on.empty() && out_mall_on.size() == out_mall_off.size());
  assert(std::memcmp(out_mall_on.data(), out_mall_off.data(), out_mall_on.size()) == 0);

  std::printf("PASS: check_moe_unified_stream_and_pooled_mall_parity (unified vs dual memcmp==0, pooled_mall + FP4 ref parity)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Child worker & Test 2: tp_ar_fp8_hc_expand uint4 vec4 parity + narrow 32-blk use_reg_form
// ------------------------------------------------------------------------------------------------
int child_run_tp_ar_fp8_vec4(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) return 0;
  int can01 = 0, can10 = 0;
  if (hipDeviceCanAccessPeer(&can01, devs[0], devs[1]) != hipSuccess || !can01 ||
      hipDeviceCanAccessPeer(&can10, devs[1], devs[0]) != hipSuccess || !can10) {
    return 0;
  }

  constexpr uint32_t E = 5120u, NH = 4u;
  const std::vector<uint32_t> nbs = {16u, 28u, 32u, 36u, 128u};
  const uint32_t max_nb = 128u;
  const size_t max_blk = (size_t)E * max_nb;
  const size_t max_hc = (size_t)NH * E * max_nb;

  aff::TpContext ctx;
  std::string err;
  int dev_ids[2] = {devs[0], devs[1]};
  assert(aff::tp_init(&ctx, max_blk, &err, nullptr, 2u, dev_ids));

  uint16_t *d_hc_in[2] = {}, *d_hc_out[2] = {};
  float *d_blk[2] = {}, *d_post[2] = {}, *d_comb[2] = {};
  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
    assert(hipMalloc(&d_hc_in[r], max_hc * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_hc_out[r], max_hc * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_blk[r], max_blk * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_post[r], (size_t)NH * max_nb * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_comb[r], (size_t)NH * NH * max_nb * sizeof(float)) == hipSuccess);
  }

  std::vector<uint16_t> results;
  for (uint32_t nb : nbs) {
    const size_t blk_n = (size_t)E * nb;
    const size_t hc_n = (size_t)NH * E * nb;
    std::vector<uint16_t> h_hc(hc_n);
    std::vector<float> h_b0(blk_n), h_b1(blk_n), h_post(NH * nb), h_comb(NH * NH * nb);
    for (size_t i = 0; i < hc_n; ++i)
      h_hc[i] = f32_to_bf16_cpu(0.03f * (float)((int)((i + nb) % 29u) - 14));
    for (size_t i = 0; i < blk_n; ++i) {
      h_b0[i] = std::sin((float)((i + nb * 5u) % 509u) * 0.013f);
      h_b1[i] = std::cos((float)((i + nb * 7u) % 499u) * 0.019f);
    }
    for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = 0.25f + 0.02f * (float)(i % 7u);
    for (size_t i = 0; i < h_comb.size(); ++i)
      h_comb[i] = 0.015f * (float)((int)(i % 11u) - 5);

    for (int r = 0; r < 2; ++r) {
      assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
      const auto& src = (r == 0) ? h_b0 : h_b1;
      assert(hipMemcpy(d_hc_in[r], h_hc.data(), hc_n * sizeof(uint16_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_blk[r], src.data(), blk_n * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_post[r], h_post.data(), h_post.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_comb[r], h_comb.data(), h_comb.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }

    uint16_t* const out_p[aff::kTpMaxRanks] = {d_hc_out[0], d_hc_out[1]};
    float* const blk_p[aff::kTpMaxRanks] = {d_blk[0], d_blk[1]};
    const uint16_t* const hc_p[aff::kTpMaxRanks] = {d_hc_in[0], d_hc_in[1]};
    const float* const post_p[aff::kTpMaxRanks] = {d_post[0], d_post[1]};
    const float* const comb_p[aff::kTpMaxRanks] = {d_comb[0], d_comb[1]};
    assert(aff::tp_ar_fp8_batch_hc_expand(ctx, out_p, blk_p, hc_p, post_p, comb_p, E, NH, nb,
                                           true, 1));
    aff::tp_sync(ctx);
    aff::tp_check(ctx);

    std::vector<uint16_t> got0(hc_n), got1(hc_n);
    assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
    assert(hipMemcpy(got0.data(), d_hc_out[0], hc_n * sizeof(uint16_t), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipSetDevice(ctx.dev[1]) == hipSuccess);
    assert(hipMemcpy(got1.data(), d_hc_out[1], hc_n * sizeof(uint16_t), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(std::memcmp(got0.data(), got1.data(), hc_n * sizeof(uint16_t)) == 0);
    results.insert(results.end(), got0.begin(), got0.end());
  }

  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
    for (void* p : {(void*)d_hc_in[r], (void*)d_hc_out[r], (void*)d_blk[r], (void*)d_post[r],
                    (void*)d_comb[r]}) {
      (void)hipFree(p);
    }
  }
  aff::tp_free(&ctx);
  write_bytes_file(out_path, results.data(), results.size() * sizeof(uint16_t));
  return 0;
}

int child_run_tp_ar_narrow_regform(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) return 0;
  int can01 = 0, can10 = 0;
  if (hipDeviceCanAccessPeer(&can01, devs[0], devs[1]) != hipSuccess || !can01 ||
      hipDeviceCanAccessPeer(&can10, devs[1], devs[0]) != hipSuccess || !can10) {
    return 0;
  }

  constexpr uint32_t E = 5120u, NH = 4u, nb = 16u;
  const size_t blk_elems = (size_t)E * nb;
  const size_t hc_elems = (size_t)NH * E * nb;
  const size_t part_elems = (size_t)2u * aff::kHcnChunks * nb;

  aff::TpContext ctx;
  std::string err;
  int dev_ids[2] = {devs[0], devs[1]};
  assert(aff::tp_init(&ctx, blk_elems, &err, nullptr, 2u, dev_ids));

  uint16_t *d_hc_in[2] = {}, *d_hc_out[2] = {};
  float *d_blk[2] = {}, *d_post[2] = {}, *d_comb[2] = {}, *d_pre[2] = {}, *d_cur[2] = {},
        *d_part[2] = {};
  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
    assert(hipMalloc(&d_hc_in[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_hc_out[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_blk[r], blk_elems * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_post[r], (size_t)NH * nb * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_comb[r], (size_t)NH * NH * nb * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_pre[r], (size_t)NH * nb * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_cur[r], blk_elems * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_part[r], part_elems * sizeof(float)) == hipSuccess);
  }

  std::vector<uint16_t> out_all;
  for (uint32_t live : {6u, 12u, 16u}) {
    std::vector<uint16_t> h_hc(hc_elems);
    std::vector<float> h_b0(blk_elems), h_b1(blk_elems), h_post(NH * nb), h_comb(NH * NH * nb),
        h_pre(NH * nb);
    for (size_t i = 0; i < hc_elems; ++i)
      h_hc[i] = f32_to_bf16_cpu(0.03f * (float)((int)((i + live) % 29u) - 14));
    for (size_t i = 0; i < blk_elems; ++i) {
      h_b0[i] = std::sin((float)((i + live * 13u) % 509u) * 0.013f);
      h_b1[i] = std::cos((float)((i + live * 17u) % 499u) * 0.019f);
    }
    for (size_t i = 0; i < h_post.size(); ++i) {
      h_post[i] = 0.25f + 0.02f * (float)(i % 7u);
      h_pre[i] = 0.1f + 0.04f * (float)(i % 5u);
    }
    for (size_t i = 0; i < h_comb.size(); ++i)
      h_comb[i] = 0.015f * (float)((int)(i % 11u) - 5);

    for (int r = 0; r < 2; ++r) {
      assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
      const auto& src = (r == 0) ? h_b0 : h_b1;
      assert(hipMemcpy(d_hc_in[r], h_hc.data(), hc_elems * sizeof(uint16_t),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_blk[r], src.data(), blk_elems * sizeof(float), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_post[r], h_post.data(), h_post.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_comb[r], h_comb.data(), h_comb.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_pre[r], h_pre.data(), h_pre.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemset(d_part[r], 0, part_elems * sizeof(float)) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }

    uint16_t* const out_p[aff::kTpMaxRanks] = {d_hc_out[0], d_hc_out[1]};
    float* const blk_p[aff::kTpMaxRanks] = {d_blk[0], d_blk[1]};
    const uint16_t* const hc_p[aff::kTpMaxRanks] = {d_hc_in[0], d_hc_in[1]};
    const float* const post_p[aff::kTpMaxRanks] = {d_post[0], d_post[1]};
    const float* const comb_p[aff::kTpMaxRanks] = {d_comb[0], d_comb[1]};
    const float* const pre_p[aff::kTpMaxRanks] = {d_pre[0], d_pre[1]};
    float* const cur_p[aff::kTpMaxRanks] = {d_cur[0], d_cur[1]};
    float* const part_p[aff::kTpMaxRanks] = {d_part[0], d_part[1]};
    uint32_t npart = 0u;

    assert(aff::tp_ar_batch_hc_expand(ctx, out_p, blk_p, hc_p, post_p, comb_p, E, NH, nb, live,
                                      true, 1, nullptr, 0u, 0u, 0u, nb, E, 0u, pre_p, cur_p,
                                      part_p, &npart));
    const char* reg_env = std::getenv("AFF_AR_REG_FORM");
    if (!reg_env || std::strcmp(reg_env, "0") != 0) {
      assert(npart == 32u);
    } else {
      assert(npart >= 1u && npart <= 32u);
    }
    aff::tp_sync(ctx);
    aff::tp_check(ctx);

    std::vector<uint16_t> got0(hc_elems), got1(hc_elems);
    assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
    assert(hipMemcpy(got0.data(), d_hc_out[0], hc_elems * sizeof(uint16_t),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipSetDevice(ctx.dev[1]) == hipSuccess);
    assert(hipMemcpy(got1.data(), d_hc_out[1], hc_elems * sizeof(uint16_t),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(std::memcmp(got0.data(), got1.data(), hc_elems * sizeof(uint16_t)) == 0);

    for (uint32_t h = 0; h < NH; ++h) {
      for (uint32_t d = 0; d < E; ++d) {
        for (uint32_t b = 0; b < live; ++b) {
          const size_t h_idx = ((size_t)h * E + d) * nb + b;
          const size_t b_idx = (size_t)d * nb + b;
          const float reduced = h_b0[b_idx] + h_b1[b_idx];
          float acc = reduced * h_post[(size_t)h * nb + b];
          for (uint32_t j = 0; j < NH; ++j) {
            const float c = h_comb[((size_t)j * NH + h) * nb + b];
            const float hv = bf16_to_f32_cpu(h_hc[((size_t)j * E + d) * nb + b]);
            acc += c * hv;
          }
          const uint16_t ref_bf16 = f32_to_bf16_cpu(acc);
          assert(std::fabs(bf16_to_f32_cpu(got0[h_idx]) - bf16_to_f32_cpu(ref_bf16)) <= 1e-2f);
          out_all.push_back(got0[h_idx]);
        }
      }
    }
  }

  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
    for (void* p : {(void*)d_hc_in[r], (void*)d_hc_out[r], (void*)d_blk[r], (void*)d_post[r],
                    (void*)d_comb[r], (void*)d_pre[r], (void*)d_cur[r], (void*)d_part[r]}) {
      (void)hipFree(p);
    }
  }
  aff::tp_free(&ctx);
  write_bytes_file(out_path, out_all.data(), out_all.size() * sizeof(uint16_t));
  return 0;
}

int check_tp_ar_fp8_vec4_and_narrow_regform_parity() {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    std::printf("SKIP: check_tp_ar_fp8_vec4_and_narrow_regform_parity (need 2+ GPUs)\n");
    return 0;
  }
  int can01 = 0, can10 = 0;
  if (hipDeviceCanAccessPeer(&can01, devs[0], devs[1]) != hipSuccess || !can01 ||
      hipDeviceCanAccessPeer(&can10, devs[1], devs[0]) != hipSuccess || !can10) {
    std::printf("SKIP: check_tp_ar_fp8_vec4_and_narrow_regform_parity (P2P disabled)\n");
    return 0;
  }

  const std::vector<uint8_t> fp8_vec4 = run_child_capture(
      "tp_ar_fp8_vec4",
      {{"AFF_TP_AR_FP8_VEC4", "1"}, {"AFF_PREFILL_FUSE_AR_HC", "1"}, {"AFF_TP_AR_MODE", "fp8"}});
  const std::vector<uint8_t> fp8_scalar = run_child_capture(
      "tp_ar_fp8_vec4",
      {{"AFF_TP_AR_FP8_VEC4", "0"}, {"AFF_PREFILL_FUSE_AR_HC", "1"}, {"AFF_TP_AR_MODE", "fp8"}});
  assert(!fp8_vec4.empty() && fp8_vec4.size() == fp8_scalar.size());
  assert(std::memcmp(fp8_vec4.data(), fp8_scalar.data(), fp8_vec4.size()) == 0);

  const std::vector<uint8_t> reg_on = run_child_capture(
      "tp_ar_narrow_reg",
      {{"AFF_AR_REG_FORM", "1"}, {"AFF_AR_HC_BF16", "0"}});
  const std::vector<uint8_t> reg_off = run_child_capture(
      "tp_ar_narrow_reg",
      {{"AFF_AR_REG_FORM", "0"}, {"AFF_AR_HC_BF16", "0"}});
  assert(!reg_on.empty() && reg_on.size() == reg_off.size());
  assert(std::memcmp(reg_on.data(), reg_off.data(), reg_on.size()) == 0);

  std::printf("PASS: check_tp_ar_fp8_vec4_and_narrow_regform_parity (nb=16,28,32,36,128 memcmp==0; narrow_blk=32 live=6,12,16 memcmp==0)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Child worker & Test 3: batch_head_sample peer_bf16 on FP8 LM head vs AFF_HEAD_SAMPLE_BF16=0
// ------------------------------------------------------------------------------------------------
int child_run_head_sample_fp8(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  const uint32_t n_embd = 512u, n_hc = 4u, n_head = 32u, width = 512u;
  const uint32_t vocab = 2048u, topk = 64u, max_mid = 1024u;
  const uint32_t n = 5u;

  std::vector<uint16_t> w_out((size_t)vocab * n_embd);
  // Give each token t in [0..n) an unambiguous top-1 row inside GPU1's BF16 P2P band [1024..2048)
  // and a clearly separated top-2 row (alternating GPU1 and GPU0 across t) via orthogonal 16-dim
  // feature blocks in [0..160), so top-1 (p > 0.85) and top-2 (p_excl > 0.70) never flip on BF16
  // ULP rounding while still exercising peer_direct_bf16, head_unpack_tm_bf16_kernel, GPU1
  // query[i], tok, tok_excl, and p_query.
  for (uint32_t r = 0; r < vocab; ++r) {
    for (uint32_t c = 0; c < n_embd; ++c) {
      w_out[(size_t)r * n_embd + c] =
          f32_to_bf16_cpu(0.02f * std::sin((float)(((size_t)r * 17u + c * 31u) % 389u + 1u) * 0.11f));
    }
  }
  for (uint32_t t = 0; t < n; ++t) {
    const uint32_t r_peak = (vocab / 2u) + 37u + 111u * t;
    const uint32_t r_sec = (t % 2u == 0u) ? ((vocab / 2u) + 601u + 73u * t) : (53u + 89u * t);
    const uint32_t col_peak = t * 16u;
    const uint32_t col_sec = (n + t) * 16u;
    for (uint32_t c = 0; c < 16u; ++c) {
      w_out[(size_t)r_peak * n_embd + col_peak + c] = f32_to_bf16_cpu(0.85f);
      w_out[(size_t)r_sec * n_embd + col_sec + c] = f32_to_bf16_cpu(0.55f);
    }
  }

  aff::DenseGpu dg;
  std::string err;
  assert(dg.init(vocab, n_embd, &err));
  assert(dg.hc_init(n_embd, n_hc, &err));
  assert(dg.batch_init(16u, n_embd, n_hc, n_head, width, max_mid, vocab, topk, &err));

  const auto dops = dg.ops();
  const auto bops = dg.batch_ops();
  const int32_t h_out = dops.reg(dops.ctx, "output", w_out.data(), nullptr, aff::AFF_BF16, vocab,
                                 n_embd);
  assert(h_out >= 0);

  std::vector<float> emb((size_t)n * n_embd);
  for (uint32_t t = 0; t < n; ++t) {
    const uint32_t col_peak = t * 16u;
    const uint32_t col_sec = (n + t) * 16u;
    for (uint32_t c = 0; c < n_embd; ++c) {
      float v = 0.05f * std::cos((float)(((size_t)t * 43u + c * 13u) % 271u + 1u) * 0.09f);
      if (c >= col_peak && c < col_peak + 16u) v = 1.0f;
      else if (c >= col_sec && c < col_sec + 16u) v = 1.0f;
      emb[(size_t)t * n_embd + c] = v;
    }
  }
  assert(bops.begin(bops.ctx, n, 0u, emb.data(), n_embd, n_hc));

  std::vector<uint32_t> query(n);
  std::vector<float> u(2u * n);
  for (uint32_t i = 0; i < n; ++i) {
    // Include queries inside GPU1's BF16 P2P band [1024..2048).
    query[i] = (vocab / 2u) + ((i * 97u + 12u) % (vocab / 2u));
    u[2u * i] = 0.41f + 0.03f * (float)i;
    u[2u * i + 1u] = 0.47f + 0.03f * (float)i;
  }

  std::vector<aff::Model::PosDraw> draws(n);
  assert(bops.head_sample(bops.ctx, h_out, vocab, n_embd, n, emb.data(), query.data(), u.data(),
                          0.8f, 0.9f, 50u, 0.05f, nullptr, 0u, 1.0f, nullptr, 0u, 0.0f,
                          draws.data()));
  for (const auto& d : draws) {
    assert(d.tok < vocab && d.tok_excl < vocab);
    assert(std::isfinite(d.p_query));
  }
  write_bytes_file(out_path, draws.data(), draws.size() * sizeof(aff::Model::PosDraw));
  return 0;
}

int check_head_sample_fp8_peer_bf16_parity() {
  const std::vector<uint8_t> bf16_on = run_child_capture(
      "head_sample_fp8",
      {{"AFF_LMHEAD_FP8", "1"}, {"AFF_LMHEAD_INT4", "0"}, {"AFF_HEAD_SAMPLE_BF16", "1"},
       {"AFF_HEAD_GREEDY_LOCAL", "0"}});
  const std::vector<uint8_t> bf16_off = run_child_capture(
      "head_sample_fp8",
      {{"AFF_LMHEAD_FP8", "1"}, {"AFF_LMHEAD_INT4", "0"}, {"AFF_HEAD_SAMPLE_BF16", "0"},
       {"AFF_HEAD_GREEDY_LOCAL", "0"}});
  assert(!bf16_on.empty() && bf16_on.size() == bf16_off.size());

  const size_t n = bf16_on.size() / sizeof(aff::Model::PosDraw);
  const auto* a = reinterpret_cast<const aff::Model::PosDraw*>(bf16_on.data());
  const auto* b = reinterpret_cast<const aff::Model::PosDraw*>(bf16_off.data());
  for (size_t i = 0; i < n; ++i) {
    if (a[i].tok != b[i].tok || a[i].tok_excl != b[i].tok_excl ||
        std::fabs(a[i].p_query - b[i].p_query) > 1e-2f) {
      std::fprintf(stderr,
                   "head_sample_fp8 mismatch i=%zu: a=(%u, %u, %.6f) b=(%u, %u, %.6f)\n",
                   i, a[i].tok, a[i].tok_excl, a[i].p_query,
                   b[i].tok, b[i].tok_excl, b[i].p_query);
    }
    assert(a[i].tok == b[i].tok);
    assert(a[i].tok_excl == b[i].tok_excl);
    assert(std::fabs(a[i].p_query - b[i].p_query) <= 1e-2f);
  }
  std::printf("PASS: check_head_sample_fp8_peer_bf16_parity (n=%zu FP8 LM head peer_bf16 vs fp32)\n",
              n);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 4: markov_step parity across steps i=0..4 (tensor-backed first token vs CPU reference)
// ------------------------------------------------------------------------------------------------
int check_markov_step_chain_parity() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  constexpr uint32_t vocab = 1024u, rank = 256u, nb = 16u, steps = 5u;
  constexpr uint32_t first_id = 42u;
  std::vector<uint16_t> h_w1((size_t)vocab * rank), h_w2((size_t)vocab * rank);
  std::vector<float> h_logits((size_t)vocab * nb);
  for (size_t i = 0; i < h_w1.size(); ++i) {
    h_w1[i] = f32_to_bf16_cpu(0.25f * std::sin((float)((i % 293u) + 1u) * 0.07f));
    h_w2[i] = f32_to_bf16_cpu(0.25f * std::cos((float)((i % 307u) + 1u) * 0.09f));
  }
  for (uint32_t r = 0; r < vocab; ++r) {
    for (uint32_t c = 0; c < nb; ++c) {
      h_logits[(size_t)r * nb + c] = 0.5f * std::sin((float)((r * 13u + c * 7u) % 401u) * 0.03f);
    }
  }

  std::vector<uint32_t> cpu_ids(steps + 1u, 0u);
  cpu_ids[0] = first_id;
  for (uint32_t col = 0; col < steps; ++col) {
    const uint32_t prev_id = cpu_ids[col];
    float best_v = -INFINITY;
    uint32_t best_r = vocab;
    for (uint32_t r = 0; r < vocab; ++r) {
      float dot = 0.0f;
      for (uint32_t k = 0; k < rank; ++k) {
        dot += bf16_to_f32_cpu(h_w1[(size_t)prev_id * rank + k]) *
               bf16_to_f32_cpu(h_w2[(size_t)r * rank + k]);
      }
      const float score = h_logits[(size_t)r * nb + col] + dot;
      if (score > best_v || (score == best_v && r < best_r)) {
        best_v = score;
        best_r = r;
      }
    }
    cpu_ids[col + 1u] = best_r;
  }

  uint16_t *d_w1 = nullptr, *d_w2 = nullptr;
  float* d_logits = nullptr;
  uint32_t* d_ids = nullptr;
  uint64_t* d_best = nullptr;
  assert(hipMalloc(&d_w1, h_w1.size() * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_w2, h_w2.size() * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_logits, h_logits.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_ids, (steps + 1u) * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_best, sizeof(uint64_t)) == hipSuccess);

  assert(hipMemcpy(d_w1, h_w1.data(), h_w1.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_w2, h_w2.data(), h_w2.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                   hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemset(d_ids, 0, (steps + 1u) * sizeof(uint32_t)) == hipSuccess);
  assert(hipMemcpy(d_ids, &first_id, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);

  for (uint32_t col = 0; col < steps; ++col) {
    aff::markov_step_hip(d_w1, d_w2, d_ids, d_logits, d_best, vocab, 0u, rank, nb, col, nullptr,
                         /*logits_token_major=*/0, /*reset_best=*/true, /*w2_sharded=*/0);
    aff::markov_combine_hip(d_best, nullptr, 0u, d_ids, col, nullptr);
  }
  assert(hipDeviceSynchronize() == hipSuccess);
  assert(hipGetLastError() == hipSuccess);

  std::vector<uint32_t> gpu_ids(steps + 1u, 0u);
  assert(hipMemcpy(gpu_ids.data(), d_ids, (steps + 1u) * sizeof(uint32_t),
                   hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t i = 0; i <= steps; ++i) {
    assert(gpu_ids[i] == cpu_ids[i]);
  }

  for (void* p : {(void*)d_w1, (void*)d_w2, (void*)d_logits, (void*)d_ids, (void*)d_best}) {
    (void)hipFree(p);
  }
  std::printf("PASS: check_markov_step_chain_parity (steps i=0..4 exact token chain match)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Child worker & Test 5: draft_attend (nt=1, nsp=2, AFF_DRAFT_ATTN_SPLIT=1) vs (nt=2, nsp=1, =0)
// ------------------------------------------------------------------------------------------------
int child_run_draft_attend(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  constexpr uint32_t n_head = 32u, width = aff::kFlashWidth, n = 5u, ring = 256u;
  const float scale = 1.0f / std::sqrt((float)width);
  const std::vector<uint32_t> wins = {96u, 100u, 128u, 129u, 133u};

  std::vector<float> h_raw_f((size_t)ring * width);
  std::vector<uint8_t> h_raw((size_t)ring * aff::kFlashRowBytes);
  for (uint32_t r = 0; r < ring; ++r) {
    for (uint32_t d = 0; d < width; ++d) {
      h_raw_f[(size_t)r * width + d] =
          0.35f * std::sin((float)((r * 19u + d * 7u) % 317u) * 0.041f);
    }
    aff::kv_encode_fp8r_row(&h_raw_f[(size_t)r * width], &h_raw[(size_t)r * aff::kFlashRowBytes]);
  }

  std::vector<float> h_q((size_t)n * n_head * width);
  std::vector<uint16_t> h_qb((size_t)n * n_head * width);
  std::vector<float> h_sinks(n_head, -4.0f);
  for (size_t i = 0; i < h_q.size(); ++i) {
    h_q[i] = 0.25f * std::cos((float)(i % 293u) * 0.053f);
    h_qb[i] = f32_to_bf16_cpu(h_q[i]);
  }

  uint8_t* d_raw = nullptr;
  uint16_t* d_qb = nullptr;
  float *d_sinks = nullptr, *d_out = nullptr;
  assert(hipMalloc(&d_raw, h_raw.size()) == hipSuccess);
  assert(hipMalloc(&d_qb, h_qb.size() * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_sinks, h_sinks.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_out, h_q.size() * sizeof(float)) == hipSuccess);
  assert(hipMemcpy(d_raw, h_raw.data(), h_raw.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float),
                   hipMemcpyHostToDevice) == hipSuccess);

  aff::FlashSplit fsp{};
  uint64_t ml_bytes = 0;
  const uint64_t o_bytes = aff::flash_split_bytes(n, n_head, 16u, &ml_bytes);
  fsp.tok_cap = n;
  fsp.slots = 16u;
  assert(hipMalloc(&fsp.o, o_bytes) == hipSuccess);
  assert(hipMalloc(&fsp.ml, ml_bytes) == hipSuccess);

  std::vector<float> all_out;
  for (uint32_t win : wins) {
    const uint32_t pos0 = 140u;
    const uint32_t win_lo = pos0 + n - win;
    assert(hipMemset(d_out, 0, h_q.size() * sizeof(float)) == hipSuccess);
    aff::mqa_attend_flash_hip(d_qb, d_raw, nullptr, nullptr, nullptr, 0u, d_sinks, d_out, 0u, n,
                              n, pos0, ring, ring, 0u, n_head, scale, nullptr, /*q_bf16=*/true,
                              &fsp, 0u, nullptr, 0u, 0u, nullptr, win, win_lo % ring);
    assert(hipDeviceSynchronize() == hipSuccess);
    assert(hipGetLastError() == hipSuccess);

    std::vector<float> got(h_q.size());
    assert(hipMemcpy(got.data(), d_out, got.size() * sizeof(float), hipMemcpyDeviceToHost) ==
           hipSuccess);

    // Check against CPU FP8R attention reference for every (token, head, dim).
    std::vector<float> kv_dec((size_t)win * width);
    for (uint32_t j = 0; j < win; ++j) {
      const uint32_t slot = ((win_lo % ring) + j) % ring;
      decode_fp8r_row_cpu(h_raw.data() + (size_t)slot * aff::kFlashRowBytes,
                          kv_dec.data() + (size_t)j * width, width);
    }
    for (uint32_t t = 0; t < n; ++t) {
      for (uint32_t h = 0; h < n_head; ++h) {
        const uint16_t* qb = h_qb.data() + ((size_t)t * n_head + h) * width;
        std::vector<float> scores(win);
        float mx = h_sinks[h];
        for (uint32_t j = 0; j < win; ++j) {
          double dot = 0.0;
          const float* kv = kv_dec.data() + (size_t)j * width;
          for (uint32_t d = 0; d < width; ++d) {
            dot += (double)bf16_to_f32_cpu(qb[d]) * (double)kv[d];
          }
          scores[j] = (float)dot * scale;
          mx = std::max(mx, scores[j]);
        }
        double den = std::exp((double)h_sinks[h] - (double)mx);
        std::vector<double> wv(win);
        for (uint32_t j = 0; j < win; ++j) {
          wv[j] = std::exp((double)scores[j] - (double)mx);
          den += wv[j];
        }
        for (uint32_t d = 0; d < width; ++d) {
          double acc = 0.0;
          for (uint32_t j = 0; j < win; ++j) acc += wv[j] * (double)kv_dec[(size_t)j * width + d];
          const float ref_v = (float)(acc / den);
          const float g = got[((size_t)t * n_head + h) * width + d];
          assert(std::isfinite(g));
          assert(std::fabs(g - ref_v) < 2e-2f);
        }
      }
    }
    all_out.insert(all_out.end(), got.begin(), got.end());
  }

  for (void* p : {(void*)d_raw, (void*)d_qb, (void*)d_sinks, (void*)d_out, (void*)fsp.o,
                  (void*)fsp.ml}) {
    (void)hipFree(p);
  }
  write_bytes_file(out_path, all_out.data(), all_out.size() * sizeof(float));
  return 0;
}

int check_draft_attend_split_parity() {
  const std::vector<uint8_t> split_on =
      run_child_capture("draft_attend", {{"AFF_DRAFT_ATTN_SPLIT", "1"}});
  const std::vector<uint8_t> split_off =
      run_child_capture("draft_attend", {{"AFF_DRAFT_ATTN_SPLIT", "0"}});
  assert(!split_on.empty() && split_on.size() == split_off.size());

  const size_t n = split_on.size() / sizeof(float);
  const float* a = reinterpret_cast<const float*>(split_on.data());
  const float* b = reinterpret_cast<const float*>(split_off.data());
  float max_diff = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  }
  assert(max_diff < 5e-3f);
  std::printf("PASS: check_draft_attend_split_parity (win=96,100,128,129,133 max_diff=%.3e)\n",
              max_diff);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Child workers & Tests 6-9: small-M BF16 GEMM, TP AR live clamp, Flash masked tile skip, shexp q8
// ------------------------------------------------------------------------------------------------
int child_run_small_m_bf16_gemm(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  struct Shape { uint32_t rows, cols, nb; bool x_bf16; };
  const Shape shapes[] = {
      {24u, 20480u, 6u, true},
      {24u, 20480u, 16u, true},
      {25u, 384u, 5u, true},
      {192u, 5120u, 6u, true},
      {384u, 5120u, 16u, true},
      {16u, 300u, 1u, true},
  };
  const char* sm_env = std::getenv("AFF_SMALL_M_BF16_GEMM");
  const bool sm_on = !sm_env || std::strcmp(sm_env, "0") != 0;

  std::vector<float> out_all;
  for (const Shape& s : shapes) {
    std::vector<uint16_t> h_w((size_t)s.rows * s.cols);
    std::vector<uint16_t> h_xb((size_t)s.cols * s.nb);
    std::vector<float> h_xf((size_t)s.cols * s.nb);
    for (size_t i = 0; i < h_w.size(); ++i) {
      h_w[i] = f32_to_bf16_cpu(0.15f * std::sin((float)((i * 7u + s.rows) % 389u) * 0.023f));
    }
    for (size_t i = 0; i < h_xf.size(); ++i) {
      const float v = 0.25f * std::cos((float)((i * 11u + s.nb) % 353u) * 0.019f);
      h_xb[i] = f32_to_bf16_cpu(v);
      h_xf[i] = s.x_bf16 ? bf16_to_f32_cpu(h_xb[i]) : v;
    }

    uint16_t *d_w = nullptr, *d_xb = nullptr;
    float *d_xf = nullptr, *d_y = nullptr;
    assert(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_xb, h_xb.size() * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_xf, h_xf.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_y, (size_t)s.rows * s.nb * sizeof(float)) == hipSuccess);
    assert(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_xb, h_xb.data(), h_xb.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemset(d_y, 0, (size_t)s.rows * s.nb * sizeof(float)) == hipSuccess);

    if (s.x_bf16) {
      assert(aff::batch_gemm_bf16x_hip(aff::AFF_BF16, d_w, nullptr, d_xb, d_y, s.rows, s.cols,
                                       s.nb, nullptr));
    } else {
      aff::batch_gemm_hip(aff::AFF_BF16, d_w, nullptr, d_xf, d_y, s.rows, s.cols, s.nb, nullptr);
    }
    assert(hipDeviceSynchronize() == hipSuccess);
    assert(hipGetLastError() == hipSuccess);

    std::vector<float> got((size_t)s.rows * s.nb);
    assert(hipMemcpy(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost) ==
           hipSuccess);

    if (sm_on) {
      for (uint32_t r = 0; r < s.rows; ++r) {
        for (uint32_t t = 0; t < s.nb; ++t) {
          double acc = 0.0;
          for (uint32_t c = 0; c < s.cols; ++c) {
            const float wv = bf16_to_f32_cpu(h_w[(size_t)r * s.cols + c]);
            const float xv = s.x_bf16 ? bf16_to_f32_cpu(h_xb[(size_t)c * s.nb + t])
                                      : h_xf[(size_t)c * s.nb + t];
            acc += (double)wv * (double)xv;
          }
          const float g = got[(size_t)r * s.nb + t];
          assert(std::isfinite(g));
          assert(std::fabs(g - (float)acc) < 2e-3f);
        }
      }
    }
    out_all.insert(out_all.end(), got.begin(), got.end());
    for (void* p : {(void*)d_w, (void*)d_xb, (void*)d_xf, (void*)d_y}) (void)hipFree(p);
  }
  write_bytes_file(out_path, out_all.data(), out_all.size() * sizeof(float));
  return 0;
}

int check_small_m_bf16_gemm_parity() {
  const std::vector<uint8_t> on_bytes =
      run_child_capture("small_m_bf16_gemm", {{"AFF_SMALL_M_BF16_GEMM", "1"}});
  const std::vector<uint8_t> off_bytes =
      run_child_capture("small_m_bf16_gemm", {{"AFF_SMALL_M_BF16_GEMM", "0"}});
  assert(!on_bytes.empty() && on_bytes.size() == off_bytes.size());
  const size_t n = on_bytes.size() / sizeof(float);
  const float* a = reinterpret_cast<const float*>(on_bytes.data());
  const float* b = reinterpret_cast<const float*>(off_bytes.data());
  float max_diff = 0.0f;
  for (size_t i = 0; i < n; ++i) max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  assert(max_diff < 5e-2f);
  std::printf("PASS: check_small_m_bf16_gemm_parity (hc 24x20480 + router 192/384x5120 + odd tails, cpu<=2e-3 wmma_diff=%.3e)\n",
              max_diff);
  return 0;
}

int child_run_tp_ar_fp8_live_clamp(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    write_bytes_file(out_path, "SKIP", 4u);
    return 0;
  }
  int can01 = 0, can10 = 0;
  if (hipDeviceCanAccessPeer(&can01, devs[0], devs[1]) != hipSuccess || !can01 ||
      hipDeviceCanAccessPeer(&can10, devs[1], devs[0]) != hipSuccess || !can10) {
    write_bytes_file(out_path, "SKIP", 4u);
    return 0;
  }

  constexpr uint32_t E = 512u, NH = 4u, nb = 512u, n_live = 130u;
  constexpr uint32_t live_nb = (n_live + 127u) & ~127u;
  const size_t blk_elems = (size_t)E * nb;
  const size_t hc_elems = (size_t)NH * E * nb;
  aff::TpContext ctx{};
  std::string err;
  int devs2[2] = {devs[0], devs[1]};
  assert(aff::tp_init(&ctx, blk_elems, &err, nullptr, 2u, devs2));
  const char* cl_env = std::getenv("AFF_PREFILL_AR_LIVE_CLAMP");
  const bool clamp_on = !cl_env || std::strcmp(cl_env, "0") != 0;

  std::vector<uint8_t> out_all;
  for (bool has_ctrl : {true, false}) {
    std::vector<uint16_t> h_hc(hc_elems);
    std::vector<float> h_b0(blk_elems), h_b1(blk_elems), h_post((size_t)NH * nb),
        h_comb((size_t)NH * NH * nb);
    for (size_t i = 0; i < hc_elems; ++i)
      h_hc[i] = f32_to_bf16_cpu(0.05f * std::sin((float)(i % 251u) * 0.03f));
    for (size_t i = 0; i < blk_elems; ++i) {
      h_b0[i] = 0.25f * std::sin((float)(i % 383u) * 0.017f);
      h_b1[i] = 0.25f * std::cos((float)(i % 379u) * 0.021f);
    }
    for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = 0.5f + 0.03f * (float)(i % 7u);
    for (size_t i = 0; i < h_comb.size(); ++i) h_comb[i] = 0.02f * (float)((int)(i % 9u) - 4);

    uint16_t *d_hcin[2]{}, *d_hcout[2]{};
    float *d_blk[2]{}, *d_post[2]{}, *d_comb[2]{};
    for (int r = 0; r < 2; ++r) {
      assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
      assert(hipMalloc(&d_hcin[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_hcout[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
      assert(hipMalloc(&d_blk[r], blk_elems * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_post[r], h_post.size() * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_comb[r], h_comb.size() * sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_hcin[r], h_hc.data(), hc_elems * sizeof(uint16_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_hcout[r], h_hc.data(), hc_elems * sizeof(uint16_t), hipMemcpyHostToDevice) ==
             hipSuccess);
      assert(hipMemcpy(d_blk[r], (r == 0 ? h_b0 : h_b1).data(), blk_elems * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_post[r], h_post.data(), h_post.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemcpy(d_comb[r], h_comb.data(), h_comb.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }

    uint16_t* const out_p[aff::kTpMaxRanks] = {d_hcout[0], d_hcout[1]};
    float* const blk_p[aff::kTpMaxRanks] = {d_blk[0], d_blk[1]};
    const uint16_t* const hc_p[aff::kTpMaxRanks] = {d_hcin[0], d_hcin[1]};
    const float* const post_p[aff::kTpMaxRanks] = {d_post[0], d_post[1]};
    const float* const comb_p[aff::kTpMaxRanks] = {d_comb[0], d_comb[1]};
    assert(aff::tp_ar_fp8_batch_hc_expand_live(ctx, out_p, blk_p, hc_p, post_p, comb_p, E, NH,
                                                nb, n_live, has_ctrl, /*zb=*/1));
    aff::tp_sync(ctx);
    aff::tp_check(ctx);

    std::vector<uint16_t> got0(hc_elems), got1(hc_elems);
    std::vector<float> blk0(blk_elems);
    assert(hipSetDevice(ctx.dev[0]) == hipSuccess);
    assert(hipMemcpy(got0.data(), d_hcout[0], hc_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipMemcpy(blk0.data(), d_blk[0], blk_elems * sizeof(float), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipSetDevice(ctx.dev[1]) == hipSuccess);
    assert(hipMemcpy(got1.data(), d_hcout[1], hc_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(std::memcmp(got0.data(), got1.data(), hc_elems * sizeof(uint16_t)) == 0);

    const uint32_t lanes = has_ctrl ? NH : 1u;
    for (uint32_t h = 0; h < lanes; ++h) {
      for (uint32_t d = 0; d < E; ++d) {
        for (uint32_t b = 0; b < n_live; ++b) {
          const uint16_t v = got0[((size_t)h * E + d) * nb + b];
          out_all.push_back((uint8_t)(v & 0xFFu));
          out_all.push_back((uint8_t)(v >> 8));
        }
        if (clamp_on) {
          for (uint32_t b = live_nb; b < nb; ++b) {
            assert(got0[((size_t)h * E + d) * nb + b] == 0u);
          }
        }
      }
    }
    if (clamp_on) {
      for (size_t i = 0; i < blk_elems; ++i) assert(blk0[i] == 0.0f);
    }

    for (int r = 0; r < 2; ++r) {
      assert(hipSetDevice(ctx.dev[r]) == hipSuccess);
      for (void* p : {(void*)d_hcin[r], (void*)d_hcout[r], (void*)d_blk[r], (void*)d_post[r],
                      (void*)d_comb[r]})
        (void)hipFree(p);
    }
  }
  aff::tp_free(&ctx);
  write_bytes_file(out_path, out_all.data(), out_all.size());
  return 0;
}

int check_tp_ar_fp8_live_clamp_parity() {
  const auto on_b = run_child_capture(
      "tp_ar_live_clamp", {{"AFF_PREFILL_AR_LIVE_CLAMP", "1"}, {"AFF_PREFILL_FUSE_AR_HC", "1"},
                           {"AFF_TP_AR_MODE", "fp8"}});
  const auto off_b = run_child_capture(
      "tp_ar_live_clamp", {{"AFF_PREFILL_AR_LIVE_CLAMP", "0"}, {"AFF_PREFILL_FUSE_AR_HC", "1"},
                           {"AFF_TP_AR_MODE", "fp8"}});
  if (on_b.size() == 4u && std::memcmp(on_b.data(), "SKIP", 4u) == 0) {
    std::printf("SKIP: check_tp_ar_fp8_live_clamp_parity (need 2+ P2P GPUs)\n");
    return 0;
  }
  assert(!on_b.empty() && on_b.size() == off_b.size());
  assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);
  std::printf("PASS: check_tp_ar_fp8_live_clamp_parity (nb=256 n_live=130 memcmp==0 + zeroed tail)\n");
  return 0;
}

int child_run_flash_skip_masked(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  constexpr uint32_t n = 4u, n_head = 32u, width = aff::kFlashWidth, max_comp = 192u;
  const float scale = 1.0f / std::sqrt((float)width);
  std::vector<float> h_comp_f((size_t)max_comp * width);
  std::vector<uint8_t> h_comp((size_t)max_comp * aff::kFlashRowBytes);
  for (uint32_t r = 0; r < max_comp; ++r) {
    for (uint32_t d = 0; d < width; ++d)
      h_comp_f[(size_t)r * width + d] = 0.3f * std::sin((float)((r * 13u + d * 5u) % 311u) * 0.04f);
    aff::kv_encode_fp8r_row(&h_comp_f[(size_t)r * width], &h_comp[(size_t)r * aff::kFlashRowBytes]);
  }
  std::vector<uint16_t> h_qb((size_t)n * n_head * width);
  for (size_t i = 0; i < h_qb.size(); ++i)
    h_qb[i] = f32_to_bf16_cpu(0.2f * std::cos((float)(i % 257u) * 0.03f));
  std::vector<float> h_sinks(n_head, -2.5f);
  std::vector<uint8_t> h_allow((size_t)n * max_comp, 0u);
  // tk=0: tiles [0..64) & [64..128) all masked, [128..192) live
  for (uint32_t j = 135u; j < 192u; ++j) h_allow[(size_t)0u * max_comp + j] = 1u;
  // tk=1: ALL tiles [0..192) masked
  // tk=2: all unmasked
  std::memset(h_allow.data() + (size_t)2u * max_comp, 1, max_comp);
  // tk=3: middle tile [64..128) live, prefix/suffix masked
  for (uint32_t j = 72u; j < 110u; ++j) h_allow[(size_t)3u * max_comp + j] = 1u;
  uint32_t h_nc[n] = {max_comp, max_comp, max_comp, max_comp};

  uint8_t *d_raw = nullptr, *d_comp = nullptr, *d_allow = nullptr;
  uint16_t* d_qb = nullptr;
  uint32_t* d_nc = nullptr;
  float *d_sinks = nullptr, *d_out = nullptr;
  assert(hipMalloc(&d_raw, (size_t)64u * aff::kFlashRowBytes) == hipSuccess);
  assert(hipMemset(d_raw, 0, (size_t)64u * aff::kFlashRowBytes) == hipSuccess);
  assert(hipMalloc(&d_comp, h_comp.size()) == hipSuccess);
  assert(hipMalloc(&d_allow, h_allow.size()) == hipSuccess);
  assert(hipMalloc(&d_qb, h_qb.size() * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_nc, sizeof(h_nc)) == hipSuccess);
  assert(hipMalloc(&d_sinks, h_sinks.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_out, (size_t)n * n_head * width * sizeof(float)) == hipSuccess);
  assert(hipMemcpy(d_comp, h_comp.data(), h_comp.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_allow, h_allow.data(), h_allow.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(uint16_t), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_nc, h_nc, sizeof(h_nc), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), hipMemcpyHostToDevice) ==
         hipSuccess);

  std::vector<float> all_out;
  for (uint32_t nh_run : {16u, 32u}) {
    assert(hipMemset(d_out, 0, (size_t)n * n_head * width * sizeof(float)) == hipSuccess);
    aff::mqa_attend_flash_hip(d_qb, d_raw, d_comp, d_allow, d_nc, max_comp, d_sinks, d_out, 0u, n,
                              n, /*pos0=*/0u, /*sliding=*/0u, /*ring=*/64u, max_comp, nh_run, scale,
                              nullptr, /*q_bf16=*/true, nullptr, max_comp, nullptr, 0u, 1000u);
    assert(hipDeviceSynchronize() == hipSuccess);
    assert(hipGetLastError() == hipSuccess);
    std::vector<float> got((size_t)n * nh_run * width);
    assert(hipMemcpy(got.data(), d_out, got.size() * sizeof(float), hipMemcpyDeviceToHost) ==
           hipSuccess);
    all_out.insert(all_out.end(), got.begin(), got.end());
  }
  for (void* p : {(void*)d_raw, (void*)d_comp, (void*)d_allow, (void*)d_qb, (void*)d_nc,
                  (void*)d_sinks, (void*)d_out})
    (void)hipFree(p);
  write_bytes_file(out_path, all_out.data(), all_out.size() * sizeof(float));
  return 0;
}

int check_flash_skip_masked_parity() {
  for (const char* kl : {"0", "1"}) {
    const auto on_b = run_child_capture("flash_skip_masked",
                                        {{"AFF_FLASH_SKIP_MASKED", "1"}, {"AFF_FLASH_KLATE", kl}});
    const auto off_b = run_child_capture("flash_skip_masked",
                                         {{"AFF_FLASH_SKIP_MASKED", "0"}, {"AFF_FLASH_KLATE", kl}});
    assert(!on_b.empty() && on_b.size() == off_b.size());
    assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);
  }
  std::printf("PASS: check_flash_skip_masked_parity (klate=0/1 nt=1/2 bit-identical memcmp==0)\n");
  return 0;
}

int child_run_shexp_preserve_q8(const char* out_path) {
  const uint32_t nb_emb = 256u, n_embd = 512u, n_hc = 4u, n_head = 16u, width = 128u,
                 inter = 256u, vocab = 256u, idx_topk = 32u;
  std::vector<uint8_t> wg((size_t)inter * n_embd, 0x38u), wu((size_t)inter * n_embd, 0x34u),
      wd((size_t)n_embd * inter, 0x38u);
  std::vector<uint8_t> sg((size_t)(inter / 128u) * (n_embd / 128u), 0x7fu),
      su((size_t)(inter / 128u) * (n_embd / 128u), 0x7fu),
      sd((size_t)(n_embd / 128u) * (inter / 128u), 0x7fu);
  std::vector<float> emb((size_t)nb_emb * n_embd);
  for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.25f * std::sin((float)(i % 199u) * 0.031f);

  aff::DenseGpu dg;
  std::string err;
  assert(dg.init(n_embd * n_hc, n_embd * n_hc, &err, 1u));
  assert(dg.hc_init(n_embd, n_hc, &err));
  assert(dg.batch_init(nb_emb, n_embd, n_hc, n_head, width, 1024u, vocab, idx_topk, &err));
  const auto dops = dg.ops();
  const auto bops = dg.batch_ops();
  const int32_t hg = dops.reg(dops.ctx, "blk.0.shexp_gate", wg.data(), sg.data(),
                              aff::AFF_FP8_E4M3, inter, n_embd);
  const int32_t hu = dops.reg(dops.ctx, "blk.0.shexp_up", wu.data(), su.data(),
                              aff::AFF_FP8_E4M3, inter, n_embd);
  const int32_t hd = dops.reg(dops.ctx, "blk.0.shexp_down", wd.data(), sd.data(),
                              aff::AFF_FP8_E4M3, n_embd, inter);
  assert(hg >= 0 && hu >= 0 && hd >= 0);

  std::vector<float> out_all;
  for (uint32_t live : {6u, nb_emb}) {
    assert(bops.begin(bops.ctx, live, 0u, emb.data(), n_embd, n_hc));
    assert(bops.hc_pre(bops.ctx, -1, -1, -1, -1, n_embd, n_hc, 1u, 1e-6f, 1e-6f, nullptr));
    assert(bops.shexp(bops.ctx, hg, hu, hd, n_embd, inter, 7.0f));
    assert(bops.block_reduce(bops.ctx, n_embd));
    assert(bops.hc_post(bops.ctx, false, n_embd, n_hc));
    std::vector<float> out((size_t)n_embd * n_hc);
    assert(bops.hc_read(bops.ctx, 0u, out.data(), n_embd, n_hc));
    out_all.insert(out_all.end(), out.begin(), out.end());
  }
  write_bytes_file(out_path, out_all.data(), out_all.size() * sizeof(float));
  return 0;
}

int check_shexp_preserve_q8_parity() {
  const auto on_b = run_child_capture("shexp_preserve_q8",
                                      {{"AFF_OVERLAP_SHEXP", "0"}, {"AFF_SHEXP_PRESERVE_Q8", "1"}});
  const auto off_b = run_child_capture("shexp_preserve_q8",
                                       {{"AFF_OVERLAP_SHEXP", "0"}, {"AFF_SHEXP_PRESERVE_Q8", "0"}});
  assert(!on_b.empty() && on_b.size() == off_b.size());
  assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);
  std::printf("PASS: check_shexp_preserve_q8_parity (nb=6,256 bit-identical memcmp==0)\n");
  return 0;
}

float e8m0_act_to_f32_cpu(uint8_t sx) {
  if (sx == 0xFFu) return 0.0f;
  const uint32_t u = (sx == 0u) ? 0x00400000u : ((uint32_t)sx << 23);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float e8m0_wt_to_f32_cpu(uint8_t ew) {
  const uint32_t u = (uint32_t)ew << 23;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint8_t finite_e4m3_code(size_t idx) {
  static constexpr uint8_t kTable[16] = {0x30u, 0x38u, 0x3Cu, 0x40u, 0x44u, 0xB0u, 0xB8u, 0xBCu,
                                         0xC0u, 0x28u, 0x34u, 0x42u, 0xA8u, 0xB4u, 0xC2u, 0x32u};
  return kTable[idx & 15u];
}

// ------------------------------------------------------------------------------------------------
// Test 10: batch_gemm_fp8_b32_hip (E8M0_MXFP8, 0xFF/0x00 guards, strided raw_stride=6336) & E2E
// ------------------------------------------------------------------------------------------------
int check_engram_b32_gemm_direct() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  constexpr uint32_t total_rows = 256u;
  constexpr uint32_t cols = 6144u;
  constexpr uint32_t sx_cols = cols >> 5;
  constexpr uint32_t raw_stride = cols + sx_cols;  // 6336 (both 16B & 8B aligned)
  constexpr uint32_t sc_cols = cols / 128u;        // 48

  std::vector<uint8_t> h_w((size_t)total_rows * cols);
  std::vector<uint8_t> h_s((size_t)(total_rows / 128u) * sc_cols);
  for (uint32_t r = 0; r < total_rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      // Sub-block k=128..255 uses constant 4.0f (0x48) on row-tile 1 to make 0x00 subnormal test crisp.
      h_w[(size_t)r * cols + c] =
          ((r >= 128u) && (c >= 128u && c < 256u)) ? 0x48u : finite_e4m3_code((size_t)r * 17u + c * 5u);
    }
  }
  for (uint32_t sr = 0; sr < total_rows / 128u; ++sr) {
    for (uint32_t sc = 0; sc < sc_cols; ++sc) {
      // Pair 0xF0 (2^113) with sx=0x00 (2^-126) on sr=1, sc=1 -> 2^-13 product (vs 0.0 if broken).
      h_s[(size_t)sr * sc_cols + sc] =
          (sr == 1u && sc == 1u) ? 0xF0u : (uint8_t)(0x7Du + ((sr * 3u + sc) & 3u));
    }
  }

  uint8_t *d_w_rm = nullptr, *d_w_ps = nullptr, *d_s = nullptr;
  assert(hipMalloc(&d_w_rm, h_w.size()) == hipSuccess);
  assert(hipMalloc(&d_w_ps, h_w.size()) == hipSuccess);
  assert(hipMalloc(&d_s, h_s.size()) == hipSuccess);
  assert(hipMemcpy(d_w_rm, h_w.data(), h_w.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_s, h_s.data(), h_s.size(), hipMemcpyHostToDevice) == hipSuccess);
  aff::preshuffle_fp8_hip(d_w_rm, d_w_ps, total_rows, cols, nullptr);
  assert(hipDeviceSynchronize() == hipSuccess);

  const uint32_t nbs[] = {1u, 6u, 16u, 128u, 300u};
  for (uint32_t nb : nbs) {
    std::vector<uint8_t> h_raw((size_t)nb * raw_stride, 0u);
    for (uint32_t t = 0; t < nb; ++t) {
      uint8_t* x_t = h_raw.data() + (size_t)t * raw_stride;
      uint8_t* sx_t = x_t + cols;
      if (t == 0u) {
        // Token 0: BOS / dead token with 0x00 payload + 0xFF E8M0 scale -> exact 0.0f.
        std::memset(x_t, 0x00, cols);
        std::memset(sx_t, 0xFF, sx_cols);
      } else if (nb > 1u && t == nb - 1u) {
        // Last token: nonzero E4M3 payload + 0xFF E8M0 sentinel -> must still yield exact 0.0f.
        std::memset(x_t, 0x38, cols);
        std::memset(sx_t, 0xFF, sx_cols);
      } else {
        for (uint32_t c = 0; c < cols; ++c) {
          x_t[c] = (c >= 128u && c < 256u) ? 0x48u : finite_e4m3_code((size_t)t * 13u + c * 7u);
        }
        for (uint32_t kb = 0; kb < sx_cols; ++kb) {
          if (kb >= 4u && kb < 8u) {
            sx_t[kb] = 0x00u;  // Tests E8M0_MXFP8 subnormal 2^-126 (0x00400000) vs 0.0f.
          } else {
            sx_t[kb] = (uint8_t)(0x7Cu + ((t + kb * 5u) & 3u));
          }
        }
      }
    }

    uint8_t* d_raw = nullptr;
    float* d_y = nullptr;
    assert(hipMalloc(&d_raw, h_raw.size()) == hipSuccess);
    assert(hipMalloc(&d_y, (size_t)total_rows * nb * sizeof(float)) == hipSuccess);
    assert(hipMemcpy(d_raw, h_raw.data(), h_raw.size(), hipMemcpyHostToDevice) == hipSuccess);

    struct Cfg { bool ps; uint32_t rows; uint32_t w_row_off; };
    const Cfg cfgs[] = {
        {false, total_rows, 0u},
        {true, total_rows, 0u},
        {true, 128u, 128u},
    };
    for (const Cfg& cfg : cfgs) {
      assert(hipMemset(d_y, 0xA5, (size_t)cfg.rows * nb * sizeof(float)) == hipSuccess);
      aff::batch_gemm_fp8_b32_hip(cfg.ps ? d_w_ps : d_w_rm, d_s, d_raw, d_raw + cols, d_y,
                                  cfg.rows, cols, nb, cfg.w_row_off, raw_stride, raw_stride,
                                  nullptr, cfg.ps);
      assert(hipDeviceSynchronize() == hipSuccess);
      assert(hipGetLastError() == hipSuccess);

      std::vector<float> got((size_t)cfg.rows * nb);
      assert(hipMemcpy(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);

      for (uint32_t lr = 0; lr < cfg.rows; ++lr) {
        const uint32_t r = cfg.w_row_off + lr;
        const uint32_t sr = r >> 7;
        for (uint32_t t = 0; t < nb; ++t) {
          const float g = got[(size_t)lr * nb + t];
          assert(std::isfinite(g));
          const uint8_t* x_t = h_raw.data() + (size_t)t * raw_stride;
          const uint8_t* sx_t = x_t + cols;
          if (t == 0u || (nb > 1u && t == nb - 1u)) {
            assert(g == 0.0f);
            continue;
          }
          double ref = 0.0;
          for (uint32_t kb = 0; kb < sx_cols; ++kb) {
            const uint32_t sc = kb >> 2;
            const float ws = e8m0_wt_to_f32_cpu(h_s[(size_t)sr * sc_cols + sc]);
            const float sx = e8m0_act_to_f32_cpu(sx_t[kb]);
            float blk_acc = 0.0f;
            for (uint32_t k = 0; k < 32u; ++k) {
              const uint32_t c = kb * 32u + k;
              blk_acc += e4m3_to_f32_cpu(h_w[(size_t)r * cols + c]) * e4m3_to_f32_cpu(x_t[c]);
            }
            ref += (double)(ws * sx) * (double)blk_acc;
          }
          const double tol = 2e-3 * (1.0 + std::fabs(ref));
          assert(std::fabs((double)g - ref) <= tol);
        }
      }
    }
    (void)hipFree(d_raw);
    (void)hipFree(d_y);
  }

  for (void* p : {(void*)d_w_rm, (void*)d_w_ps, (void*)d_s}) (void)hipFree(p);
  std::printf("PASS: check_engram_b32_gemm_direct (nb=1,6,16,128,300 0xFF->0 0x00->2^-126 ps=0/1 w_row_off=0/128)\n");
  return 0;
}

int child_run_engram_native_b32(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  const uint32_t cap = 2048u, n_pre = 1408u, n_dec = 5u, n_embd = 2048u, n_hc = 4u, n_head = 32u,
                 width = 512u, max_mid = 4096u, vocab = 256u, idx_topk = 32u, in_dim = 6144u;
  const uint32_t out_dim = (n_hc + 1u) * n_embd;  // 10240 -> b_q=128MiB, e_out+2*e_stg=72MiB (>64MiB)

  aff::DenseGpu dg;
  std::string err;
  assert(dg.init(n_embd * n_hc, n_embd * n_hc, &err, 1u));
  assert(dg.hc_init(n_embd, n_hc, &err));
  uint32_t comp_rows[2] = {64u, 64u};
  assert(dg.attn_init(2u, n_head, width, 64u, 512u, comp_rows, aff::KvDtype::FP8R,
                      8192u, 8192u, &err));
  assert(dg.batch_init(cap, n_embd, n_hc, n_head, width, max_mid, vocab, idx_topk, &err));
  const uint32_t ratios[2] = {1u, 1u};
  const uint8_t key_layers[2] = {1u, 0u};
  assert(dg.reserve_runtime(2u, ratios, width, aff::kIdxDim, n_head, &err, key_layers));

  std::vector<aff::DenseGpu::VramLoanRange> loan_ranges;
  dg.vram_loan_ranges(0u, &loan_ranges);
  assert(!loan_ranges.empty());

  struct RangeCbState {
    int calls = 0;
    int post_calls = 0;
    size_t last_bytes = 0;
  } rcbs{};
  dg.set_prefill_reclaim_cb(nullptr,
      [](void* ctx) { ++static_cast<RangeCbState*>(ctx)->post_calls; }, &rcbs);
  dg.set_prefill_reclaim_range_cb(
      [](void* ctx, size_t n_ranks, const aff::DenseGpu::VramLoanRange* const* ptrs,
         const size_t* counts) {
        RangeCbState* st = static_cast<RangeCbState*>(ctx);
        ++st->calls;
        st->last_bytes = 0u;
        for (size_t r = 0; r < n_ranks; ++r) {
          for (size_t i = 0; i < counts[r]; ++i) st->last_bytes = std::max(st->last_bytes, ptrs[r][i].bytes);
        }
      },
      &rcbs);

  const auto dops = dg.ops();
  const auto bops = dg.batch_ops();
  std::vector<uint8_t> w_fp8((size_t)out_dim * in_dim);
  std::vector<uint8_t> w_sc((size_t)(out_dim / 128u) * (in_dim / 128u));
  for (size_t i = 0; i < w_fp8.size(); ++i) w_fp8[i] = finite_e4m3_code(i * 11u + 3u);
  for (size_t i = 0; i < w_sc.size(); ++i) w_sc[i] = (uint8_t)(0x7Du + (i & 3u));
  std::vector<float> qk_vec((size_t)n_hc * n_embd);
  for (size_t i = 0; i < qk_vec.size(); ++i) qk_vec[i] = 0.25f + 0.05f * std::sin((float)i * 0.07f);

  const int32_t h_wkv =
      dops.reg(dops.ctx, "blk.1.engram_wkv", w_fp8.data(), w_sc.data(), aff::AFF_FP8_E4M3,
               out_dim, in_dim);
  const int32_t h_qk = dops.reg_vec(dops.ctx, qk_vec.data(), qk_vec.size());
  assert(h_wkv >= 0 && h_qk >= 0);

  const size_t raw_stride = (size_t)in_dim + (size_t)(in_dim >> 5);
  std::vector<uint8_t> raw_pre((size_t)n_pre * raw_stride);
  for (uint32_t t = 0; t < n_pre; ++t) {
    uint8_t* x_t = raw_pre.data() + (size_t)t * raw_stride;
    uint8_t* sx_t = x_t + in_dim;
    if (t == 0u) {
      std::memset(x_t, 0x00, in_dim);
      std::memset(sx_t, 0xFF, in_dim >> 5);
    } else {
      for (uint32_t c = 0; c < in_dim; ++c) x_t[c] = finite_e4m3_code((size_t)t * 17u + c);
      for (uint32_t kb = 0; kb < (in_dim >> 5); ++kb) {
        sx_t[kb] = (uint8_t)(0x7Cu + ((t + (kb >> 2)) & 3u));
      }
    }
  }
  std::vector<float> emb_pre((size_t)n_pre * n_embd);
  for (size_t i = 0; i < emb_pre.size(); ++i) emb_pre[i] = 0.2f * std::sin((float)(i % 257u) * 0.02f);

  std::vector<float> out_all;
  // 1. Batched prefill chunk n_pre=1408 (native_b32 keeps D.e_in == nullptr when env=1).
  assert(bops.begin(bops.ctx, n_pre, 0u, emb_pre.data(), n_embd, n_hc));
  assert(rcbs.calls >= 1);
  assert(bops.engram_mxfp8(bops.ctx, h_wkv, h_qk, raw_pre.data(), n_pre, in_dim, n_embd, n_hc, 1e-6f));
  for (uint32_t tok : {0u, 1u, 511u, n_pre - 1u}) {
    std::vector<float> hc_tok((size_t)n_embd * n_hc);
    assert(bops.hc_read(bops.ctx, tok, hc_tok.data(), n_embd, n_hc));
    out_all.insert(out_all.end(), hc_tok.begin(), hc_tok.begin() + 256u);
  }

  // 2. Narrow batched decode n_dec=5 and unbatched single-token decode (releases loan, exercises n=1/5).
  assert(bops.begin(bops.ctx, n_dec, n_pre, emb_pre.data(), n_embd, n_hc));
  assert(rcbs.post_calls == 1);
  assert(bops.engram_mxfp8(bops.ctx, h_wkv, h_qk, raw_pre.data(), n_dec, in_dim, n_embd, n_hc, 1e-6f));
  std::vector<float> hc_dec((size_t)n_embd * n_hc);
  assert(bops.hc_read(bops.ctx, 1u, hc_dec.data(), n_embd, n_hc));
  out_all.insert(out_all.end(), hc_dec.begin(), hc_dec.begin() + 256u);
  dops.hc_seed(dops.ctx, emb_pre.data() + n_embd, n_embd, n_hc);
  assert(dops.engram_mxfp8(dops.ctx, h_wkv, h_qk, raw_pre.data() + raw_stride, in_dim, n_embd, n_hc,
                           1e-6f));
  dops.hc_read(dops.ctx, hc_dec.data(), n_embd, n_hc);
  out_all.insert(out_all.end(), hc_dec.begin(), hc_dec.begin() + 256u);

  // 3. Direct wide engram_mxfp8 after decode must fire reclaim_range_cb even when D.e_in == nullptr!
  const int calls_before = rcbs.calls;
  rcbs.last_bytes = 0u;
  assert(bops.engram_mxfp8(bops.ctx, h_wkv, h_qk, raw_pre.data(), n_pre, in_dim, n_embd, n_hc, 1e-6f));
  assert(rcbs.calls == calls_before + 1);
  assert(rcbs.last_bytes >= (size_t)72u << 20);
  dg.sync_devices();

  write_bytes_file(out_path, out_all.data(), out_all.size() * sizeof(float));
  return 0;
}

int check_engram_b32_gemm_and_native_e2e() {
  if (check_engram_b32_gemm_direct() != 0) return 1;
  const auto on_b = run_child_capture(
      "engram_native_b32",
      {{"AFF_ENGRAM_NATIVE_B32", "1"}, {"AFF_VRAM_LOAN", "1"}, {"AFF_DENSE_ARENA_ALIAS", "1"},
       {"AFF_ENGRAM_FP8", "1"}, {"AFF_ENGRAM_RAW_H2D", "1"}, {"AFF_ENGRAM_TILE_MAX", "2048"}});
  const auto off_b = run_child_capture(
      "engram_native_b32",
      {{"AFF_ENGRAM_NATIVE_B32", "0"}, {"AFF_VRAM_LOAN", "1"}, {"AFF_DENSE_ARENA_ALIAS", "1"},
       {"AFF_ENGRAM_FP8", "1"}, {"AFF_ENGRAM_RAW_H2D", "1"}, {"AFF_ENGRAM_TILE_MAX", "2048"}});
  assert(!on_b.empty() && on_b.size() == off_b.size());
  const size_t n = on_b.size() / sizeof(float);
  const float* a = reinterpret_cast<const float*>(on_b.data());
  const float* b = reinterpret_cast<const float*>(off_b.data());
  float max_rel = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    max_rel = std::max(max_rel, std::fabs(a[i] - b[i]) / (1.0f + std::fabs(b[i])));
  }
  assert(max_rel < 5e-2f);
  std::printf("PASS: check_engram_b32_gemm_and_native_e2e (n=1408/5 vram_loan range reclaim ok, max_rel=%.3e)\n",
              max_rel);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 11: AFF_ENGRAM_BF16_P2P=1 vs 0 end-to-end TP=2 DenseGpu parity
// ------------------------------------------------------------------------------------------------
int child_run_engram_bf16_p2p(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    write_bytes_file(out_path, "SKIP", 4u);
    return 0;
  }
  int can01 = 0, can10 = 0;
  if (hipDeviceCanAccessPeer(&can01, devs[0], devs[1]) != hipSuccess || !can01 ||
      hipDeviceCanAccessPeer(&can10, devs[1], devs[0]) != hipSuccess || !can10) {
    write_bytes_file(out_path, "SKIP", 4u);
    return 0;
  }

  const uint32_t cap = 320u, n_embd = 512u, n_hc = 4u, n_head = 16u, width = 512u, max_mid = 1024u,
                 vocab = 256u, idx_topk = 32u, in_dim = 6144u;
  const uint32_t out_dim = (n_hc + 1u) * n_embd;  // 2560 -> split r0=[0,1280], vband=2048

  aff::DenseGpu dg;
  std::string err;
  assert(dg.init(n_embd * n_hc, n_embd * n_hc, &err, 2u));
  assert(dg.hc_init(n_embd, n_hc, &err));
  uint32_t comp_rows[2] = {64u, 64u};
  assert(dg.attn_init(2u, n_head, width, 64u, 512u, comp_rows, aff::KvDtype::FP8R,
                      2048u, 2048u, &err));
  assert(dg.batch_init(cap, n_embd, n_hc, n_head, width, max_mid, vocab, idx_topk, &err));

  const auto dops = dg.ops();
  const auto bops = dg.batch_ops();
  std::vector<uint8_t> w_fp8((size_t)out_dim * in_dim);
  std::vector<uint8_t> w_sc((size_t)(out_dim / 128u) * (in_dim / 128u));
  for (size_t i = 0; i < w_fp8.size(); ++i) w_fp8[i] = finite_e4m3_code(i * 7u + 1u);
  for (size_t i = 0; i < w_sc.size(); ++i) w_sc[i] = (uint8_t)(0x7Eu + (i & 3u));
  std::vector<float> qk_vec((size_t)n_hc * n_embd);
  for (size_t i = 0; i < qk_vec.size(); ++i) qk_vec[i] = 0.3f + 0.1f * std::cos((float)i * 0.05f);

  const int32_t h_wkv =
      dops.reg(dops.ctx, "blk.1.engram_wkv", w_fp8.data(), w_sc.data(), aff::AFF_FP8_E4M3,
               out_dim, in_dim);
  const int32_t h_qk = dops.reg_vec(dops.ctx, qk_vec.data(), qk_vec.size());
  assert(h_wkv >= 0 && h_qk >= 0);

  const size_t raw_stride = (size_t)in_dim + (size_t)(in_dim >> 5);
  std::vector<float> out_all;
  for (uint32_t nt : {16u, 64u, 300u}) {
    std::vector<float> emb((size_t)nt * n_embd);
    for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.2f * std::sin((float)(i % 311u) * 0.03f);
    std::vector<uint8_t> raw((size_t)nt * raw_stride);
    for (uint32_t t = 0; t < nt; ++t) {
      uint8_t* x_t = raw.data() + (size_t)t * raw_stride;
      uint8_t* sx_t = x_t + in_dim;
      if (t == 0u) {
        std::memset(x_t, 0x00, in_dim);
        std::memset(sx_t, 0xFF, in_dim >> 5);
      } else {
        for (uint32_t c = 0; c < in_dim; ++c) x_t[c] = finite_e4m3_code((size_t)t * 23u + c);
        for (uint32_t kb = 0; kb < (in_dim >> 5); ++kb) sx_t[kb] = (uint8_t)(0x7Du + ((t + kb) & 3u));
      }
    }
    assert(bops.begin(bops.ctx, nt, 0u, emb.data(), n_embd, n_hc));
    assert(bops.engram_mxfp8(bops.ctx, h_wkv, h_qk, raw.data(), nt, in_dim, n_embd, n_hc, 1e-6f));
    for (uint32_t tok = 0u; tok < nt; ++tok) {
      std::vector<float> hc_tok((size_t)n_embd * n_hc);
      assert(bops.hc_read(bops.ctx, tok, hc_tok.data(), n_embd, n_hc));
      out_all.insert(out_all.end(), hc_tok.begin(), hc_tok.end());
    }
  }
  dg.sync_devices();
  write_bytes_file(out_path, out_all.data(), out_all.size() * sizeof(float));
  return 0;
}

int check_engram_bf16_p2p_parity() {
  const auto on_b = run_child_capture(
      "engram_bf16_p2p",
      {{"AFF_ENGRAM_BF16_P2P", "1"}, {"AFF_ENGRAM_SPLIT_GATE", "1"}, {"AFF_ENGRAM_TP_SHARD", "1"},
       {"AFF_ENGRAM_FP8", "1"}, {"AFF_ENGRAM_RAW_H2D", "1"}});
  const auto off_b = run_child_capture(
      "engram_bf16_p2p",
      {{"AFF_ENGRAM_BF16_P2P", "0"}, {"AFF_ENGRAM_SPLIT_GATE", "1"}, {"AFF_ENGRAM_TP_SHARD", "1"},
       {"AFF_ENGRAM_FP8", "1"}, {"AFF_ENGRAM_RAW_H2D", "1"}});
  if (on_b.size() == 4u && std::memcmp(on_b.data(), "SKIP", 4u) == 0) {
    std::printf("SKIP: check_engram_bf16_p2p_parity (need 2+ P2P GPUs)\n");
    return 0;
  }
  assert(!on_b.empty() && on_b.size() == off_b.size());
  const size_t n = on_b.size() / sizeof(float);
  const float* a = reinterpret_cast<const float*>(on_b.data());
  const float* b = reinterpret_cast<const float*>(off_b.data());
  float max_rel = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    max_rel = std::max(max_rel, std::fabs(a[i] - b[i]) / (1.0f + std::fabs(b[i])));
  }
  assert(max_rel < 1.5e-2f);
  std::printf("PASS: check_engram_bf16_p2p_parity (TP=2 split_gate nt=16,64,300 max_rel=%.3e)\n",
              max_rel);
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 12: kv_norm_commit_fp8r_coalesced_kernel for n=1,2,3 (nb=16) bit-exact parity
// ------------------------------------------------------------------------------------------------
int child_run_kv_norm_commit_narrow(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  constexpr uint32_t nb = 16u, b0 = 2u, ring = 64u, width = 512u, n_rot = 64u;
  const uint64_t rb = aff::kv_row_bytes(aff::KvDtype::FP8R, width, n_rot);
  std::vector<float> h_lat((size_t)width * nb), h_nw(width);
  for (size_t i = 0; i < h_lat.size(); ++i) h_lat[i] = 0.35f * std::sin((float)(i % 331u) * 0.037f);
  for (uint32_t d = 0; d < width; ++d) h_nw[d] = 0.75f + 0.01f * (float)(d % 31u);

  float *d_lat = nullptr, *d_nw = nullptr;
  uint8_t* d_raw = nullptr;
  assert(hipMalloc(&d_lat, h_lat.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_nw, h_nw.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_raw, (size_t)ring * rb) == hipSuccess);
  assert(hipMemcpy(d_lat, h_lat.data(), h_lat.size() * sizeof(float), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), hipMemcpyHostToDevice) ==
         hipSuccess);

  std::vector<uint8_t> all_raw;
  for (uint32_t n : {1u, 2u, 3u}) {
    assert(hipMemset(d_raw, 0, (size_t)ring * rb) == hipSuccess);
    assert(aff::kv_norm_commit_batch_hip(aff::KvDtype::FP8R, d_lat, d_nw, 1e-6f, nb, b0, n, d_raw,
                                         /*pos0=*/61u, ring, width, n_rot, 1.0f, 10000.0f, 0.0f,
                                         0.0f, 1.0f, nullptr));
    assert(hipDeviceSynchronize() == hipSuccess);
    assert(hipGetLastError() == hipSuccess);
    std::vector<uint8_t> got((size_t)ring * rb);
    assert(hipMemcpy(got.data(), d_raw, got.size(), hipMemcpyDeviceToHost) == hipSuccess);
    all_raw.insert(all_raw.end(), got.begin(), got.end());
  }

  for (void* p : {(void*)d_lat, (void*)d_nw, (void*)d_raw}) (void)hipFree(p);
  write_bytes_file(out_path, all_raw.data(), all_raw.size());
  return 0;
}

int check_kv_norm_commit_coalesced_narrow_parity() {
  const auto on_b =
      run_child_capture("kv_norm_commit_narrow", {{"AFF_KV_COMMIT_COALESCED", "1"}});
  const auto off_b =
      run_child_capture("kv_norm_commit_narrow", {{"AFF_KV_COMMIT_COALESCED", "0"}});
  assert(!on_b.empty() && on_b.size() == off_b.size());
  assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);
  std::printf("PASS: check_kv_norm_commit_coalesced_narrow_parity (FP8R nb=16 n=1,2,3 memcmp==0)\n");
  return 0;
}

// ------------------------------------------------------------------------------------------------
// Test 13: AFF_MARKOV_W1_UVA=1 + AFF_MARKOV_W1_STAGE=1 vs 0 draft_head parity
// ------------------------------------------------------------------------------------------------
int child_run_markov_w1_stage(const char* out_path) {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  const size_t tp = (devs.size() >= 2u) ? 2u : 1u;
  constexpr uint32_t n_embd = 512u, n_hc = 4u, n_head = 16u, width = 128u, vocab = 512u,
                     rank = 256u, n = 5u;

  aff::DenseGpu dg;
  std::string err;
  assert(dg.init(n_embd * n_hc, n_embd * n_hc, &err, tp));
  assert(dg.hc_init(n_embd, n_hc, &err));
  assert(dg.batch_init(16u, n_embd, n_hc, n_head, width, 512u, vocab, 16u, &err));
  assert(dg.draft_init(n_embd, n_embd, vocab, rank, &err));

  const auto dops = dg.ops();
  const auto bops = dg.batch_ops();
  std::vector<uint16_t> h_head((size_t)vocab * n_embd), h_w1((size_t)vocab * rank),
      h_w2((size_t)vocab * rank);
  for (size_t i = 0; i < h_head.size(); ++i)
    h_head[i] = f32_to_bf16_cpu(0.2f * std::sin((float)(i % 389u) * 0.041f));
  for (size_t i = 0; i < h_w1.size(); ++i)
    h_w1[i] = f32_to_bf16_cpu(0.25f * std::sin((float)(i % 293u) * 0.07f));
  for (size_t i = 0; i < h_w2.size(); ++i)
    h_w2[i] = f32_to_bf16_cpu(0.25f * std::cos((float)(i % 307u) * 0.09f));

  const int32_t hh = dops.reg(dops.ctx, "blk.0.mtp_head", h_head.data(), nullptr, aff::AFF_BF16,
                              vocab, n_embd);
  const int32_t hw1 = dops.reg(dops.ctx, "blk.0.mtp_markov_w1", h_w1.data(), nullptr, aff::AFF_BF16,
                               vocab, rank);
  const int32_t hw2 = dops.reg(dops.ctx, "blk.0.mtp_markov_w2", h_w2.data(), nullptr, aff::AFF_BF16,
                               vocab, rank);
  assert(hh >= 0 && hw1 >= 0 && hw2 >= 0);

  std::vector<float> h_x((size_t)n * n_embd);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.3f * std::cos((float)(i % 199u) * 0.031f);

  std::vector<uint32_t> ids_all;
  for (uint32_t first_id : {0u, 42u, 255u}) {
    std::vector<uint32_t> ids(n, 0u);
    assert(bops.draft_head(bops.ctx, hh, vocab, n_embd, n, h_x.data(), hw1, hw2, rank, first_id,
                           ids.data()));
    ids_all.insert(ids_all.end(), ids.begin(), ids.end());
  }
  dg.sync_devices();
  write_bytes_file(out_path, ids_all.data(), ids_all.size() * sizeof(uint32_t));
  return 0;
}

int check_markov_w1_stage_parity() {
  for (const char* prune : {"1", "0"}) {
    const auto on_b = run_child_capture(
        "markov_w1_stage",
        {{"AFF_MARKOV_W1_UVA", "1"}, {"AFF_MARKOV_W1_STAGE", "1"}, {"AFF_MARKOV_EXACT_PRUNE", prune}});
    const auto off_b = run_child_capture(
        "markov_w1_stage",
        {{"AFF_MARKOV_W1_UVA", "1"}, {"AFF_MARKOV_W1_STAGE", "0"}, {"AFF_MARKOV_EXACT_PRUNE", prune}});
    assert(!on_b.empty() && on_b.size() == off_b.size());
    assert(std::memcmp(on_b.data(), off_b.data(), on_b.size()) == 0);
  }
  std::printf("PASS: check_markov_w1_stage_parity (UVA w1 stage=1 vs 0, prune=1/0 memcmp==0)\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::strcmp(argv[1], "--child") == 0) {
    const char* mode = argv[2];
    const char* out_path = argv[3];
    if (std::strcmp(mode, "moe_stream") == 0) return child_run_moe_batch(out_path, false);
    if (std::strcmp(mode, "pooled_mall") == 0) return child_run_moe_batch(out_path, true);
    if (std::strcmp(mode, "tp_ar_fp8_vec4") == 0) return child_run_tp_ar_fp8_vec4(out_path);
    if (std::strcmp(mode, "tp_ar_narrow_reg") == 0) return child_run_tp_ar_narrow_regform(out_path);
    if (std::strcmp(mode, "head_sample_fp8") == 0) return child_run_head_sample_fp8(out_path);
    if (std::strcmp(mode, "draft_attend") == 0) return child_run_draft_attend(out_path);
    if (std::strcmp(mode, "small_m_bf16_gemm") == 0) return child_run_small_m_bf16_gemm(out_path);
    if (std::strcmp(mode, "tp_ar_live_clamp") == 0) return child_run_tp_ar_fp8_live_clamp(out_path);
    if (std::strcmp(mode, "flash_skip_masked") == 0) return child_run_flash_skip_masked(out_path);
    if (std::strcmp(mode, "shexp_preserve_q8") == 0) return child_run_shexp_preserve_q8(out_path);
    if (std::strcmp(mode, "engram_native_b32") == 0) return child_run_engram_native_b32(out_path);
    if (std::strcmp(mode, "engram_bf16_p2p") == 0) return child_run_engram_bf16_p2p(out_path);
    if (std::strcmp(mode, "kv_norm_commit_narrow") == 0) return child_run_kv_norm_commit_narrow(out_path);
    if (std::strcmp(mode, "markov_w1_stage") == 0) return child_run_markov_w1_stage(out_path);
    std::fprintf(stderr, "Unknown child mode: %s\n", mode);
    return 2;
  }

  int n_dev = 0;
  if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev < 1) {
    std::fprintf(stderr, "No HIP devices available\n");
    return 1;
  }
  if (check_moe_unified_stream_and_pooled_mall_parity() != 0) return 1;
  if (check_tp_ar_fp8_vec4_and_narrow_regform_parity() != 0) return 1;
  if (check_head_sample_fp8_peer_bf16_parity() != 0) return 1;
  if (check_markov_step_chain_parity() != 0) return 1;
  if (check_draft_attend_split_parity() != 0) return 1;
  if (check_small_m_bf16_gemm_parity() != 0) return 1;
  if (check_tp_ar_fp8_live_clamp_parity() != 0) return 1;
  if (check_flash_skip_masked_parity() != 0) return 1;
  if (check_shexp_preserve_q8_parity() != 0) return 1;
  if (check_engram_b32_gemm_and_native_e2e() != 0) return 1;
  if (check_engram_bf16_p2p_parity() != 0) return 1;
  if (check_kv_norm_commit_coalesced_narrow_parity() != 0) return 1;
  if (check_markov_w1_stage_parity() != 0) return 1;
  std::printf("PASS: test_v650_kernels\n");
  return 0;
}
