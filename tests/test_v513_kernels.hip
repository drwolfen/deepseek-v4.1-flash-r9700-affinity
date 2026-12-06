#include "engine/expert_kernel.h"
#include "engine/host_pool.h"
#include "format/aff_format.h"
#include "format/aff_reader.h"
#include "format/aff_writer.h"
#include "gpu/batch_kernels.h"
#include "gpu/dense_gpu.h"
#include "gpu/hip_common.h"
#include "gpu/indexer_gpu.h"
#include "gpu/static_placement.h"
#include "gpu/tp_allreduce.h"
#include "gpu/vmem.h"

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if __has_include("test_v513_prefill_checks.h")
#include "test_v513_prefill_checks.h"
#endif

namespace {

uint16_t f32_to_bf16_cpu(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// SFINAE probe so check_vram_loan_expanded_isolation compiles both against the pre-merge 5-arg
// DenseGpu::moe_ext_arenas and the post-merge 7-arg signature with ba8_narrow_ptr.
template <typename Dg>
auto query_moe_ext_arenas_impl(const Dg& dg, size_t rank, void** bydn, size_t* bydn_b,
                               void** ba8, size_t* ba8_b, void** ba8_narrow,
                               size_t* ba8_narrow_b, int)
    -> decltype(dg.moe_ext_arenas(rank, bydn, bydn_b, ba8, ba8_b, ba8_narrow, ba8_narrow_b),
                bool{}) {
  dg.moe_ext_arenas(rank, bydn, bydn_b, ba8, ba8_b, ba8_narrow, ba8_narrow_b);
  return true;
}

template <typename Dg>
bool query_moe_ext_arenas_impl(const Dg& dg, size_t rank, void** bydn, size_t* bydn_b,
                               void** ba8, size_t* ba8_b, void** ba8_narrow,
                               size_t* ba8_narrow_b, long) {
  dg.moe_ext_arenas(rank, bydn, bydn_b, ba8, ba8_b);
  if (ba8_narrow) *ba8_narrow = nullptr;
  if (ba8_narrow_b) *ba8_narrow_b = 0;
  return false;
}

struct TempFileGuard {
  std::string path;
  ~TempFileGuard() {
    if (!path.empty()) ::unlink(path.c_str());
  }
};

void write_elastic_test_aff_geoms(const std::string& path,
                                  const std::vector<aff::ExpertGeometry>& geoms,
                                  uint32_t n_expert, std::vector<float>* prof_out,
                                  bool interleave_profile = false) {
  const uint32_t n_layer = (uint32_t)geoms.size();
  const uint64_t n_total = (uint64_t)n_layer * n_expert;
  prof_out->resize(n_total);
  for (uint32_t l = 0; l < n_layer; ++l) {
    for (uint32_t e = 0; e < n_expert; ++e) {
      const uint64_t i = (uint64_t)l * n_expert + e;
      (*prof_out)[i] = interleave_profile ? (float)(n_expert - e) : (float)(n_total - i);
    }
  }

  aff::AffWriter wr;
  std::string werr;
  std::vector<aff::LayerDecl> ldecls;
  ldecls.reserve(n_layer);
  for (uint32_t l = 0; l < n_layer; ++l) ldecls.push_back(aff::LayerDecl{n_expert, geoms[l]});
  assert(wr.begin(path, R"({"test":"v513_elastic"})", ldecls, {}, &werr));

  auto fill_pat = [](std::vector<uint8_t>& v, uint8_t tag) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t)((i * 37u + tag) & 0xffu);
  };
  std::vector<uint8_t> g_data, g_sc, g_rs, u_data, u_sc, u_rs, d_data, d_sc, d_rs;
  for (uint32_t l = 0; l < n_layer; ++l) {
    aff::AffMatrixDesc mg{}, mu{}, md{};
    const uint64_t raw_stride = aff::compute_expert_layout(geoms[l], mg, mu, md);
    assert(raw_stride > 0u);
    g_data.resize(mg.data_size); g_sc.resize(mg.scale_size); g_rs.resize(mg.rscale_size);
    u_data.resize(mu.data_size); u_sc.resize(mu.scale_size); u_rs.resize(mu.rscale_size);
    d_data.resize(md.data_size); d_sc.resize(md.scale_size); d_rs.resize(md.rscale_size);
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
  assert(wr.write_profile(prof_out->data(), n_total, &werr));
  assert(wr.finalize(&werr));
}

void write_elastic_test_aff(const std::string& path, uint32_t n_layer, uint32_t n_expert,
                            uint64_t hidden, uint64_t inter, std::vector<float>* prof_out) {
  std::vector<aff::ExpertGeometry> geoms(
      n_layer, aff::ExpertGeometry{hidden, inter, aff::AFF_Q2P875, aff::AFF_Q2P875, aff::AFF_Q2P875});
  write_elastic_test_aff_geoms(path, geoms, n_expert, prof_out);
}

void assert_unique_resident_slots(const aff::StaticPlacement& sp, size_t dv, uint32_t n_layer,
                                  uint32_t n_expert) {
  std::unordered_set<uint64_t> seen;
  uint32_t count = 0;
  for (uint32_t l = 0; l < n_layer; ++l) {
    for (uint32_t e = 0; e < n_expert; ++e) {
      const uint64_t w = sp.plc_at(dv, l, e);
      if ((w & 1ull) == 0ull) continue;
      ++count;
      assert(seen.insert(w & ~1ull).second);
    }
  }
  assert(seen.size() == count);
}

uint64_t sample_free_vram_best(int dev) {
  uint64_t fb = 0, tb = 0;
  if (aff::hip_free_vram_checked(dev, &fb, &tb)) return fb;
  size_t hfb = 0, htb = 0;
  (void)hipSetDevice(dev);
  assert(hipMemGetInfo(&hfb, &htb) == hipSuccess);
  return (uint64_t)hfb;
}

uint64_t wait_sys_vram_settled(int dev) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
  uint64_t last_fb = sample_free_vram_best(dev);
  int stable_polls = 0;
  for (;;) {
    size_t hfb = 0, htb = 0;
    (void)hipSetDevice(dev);
    (void)hipMemGetInfo(&hfb, &htb);
    const uint64_t fb = sample_free_vram_best(dev);
    if (fb >= (uint64_t)hfb) return fb;
    if (fb == last_fb) ++stable_polls;
    else { last_fb = fb; stable_polls = 0; }
    if (stable_polls >= 6 || std::chrono::steady_clock::now() >= deadline) return fb;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

int check_vram_elastic_shrink_grow() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  // 1. Validate VirtualSpan::commit_segments, incremental decommit_to, base pointer stability,
  //    4096 B tail preservation on retained prefix, and zeroed/non-zeroed commits.
  for (size_t di = 0; di < devs.size(); ++di) {
    const int dev = devs[di];
    assert(hipSetDevice(dev) == hipSuccess);
    std::string err;

    size_t gran = 0;
    assert(aff::VirtualSpan::granularity_for(dev, &gran, &err));
    assert(gran > 0u);

    aff::VirtualSpan span;
    constexpr size_t kFullBytes = 256u << 20;
    constexpr size_t kSegBytes = 64u << 20;
    constexpr size_t kKeepBytes = 128u << 20;
    assert(span.reserve(dev, kFullBytes, &err));
    void* const orig_ptr = span.ptr();
    assert(orig_ptr != nullptr);
    assert(span.reserved() >= kFullBytes);
    assert(span.committed() == 0u);

    const uint64_t free_before_commit = sample_free_vram_best(dev);
    assert(span.commit_segments(kFullBytes, kSegBytes, nullptr, &err));
    assert(span.ptr() == orig_ptr);
    assert(span.committed() >= kFullBytes);
    assert(span.segment_count() == 4u);
    size_t chunk_sum = 0;
    for (const auto& ch : span.chunks()) chunk_sum += ch.second;
    assert(chunk_sum == span.committed());

    // Stamp lower prefix + last 4096 B of kept range before shrink.
    std::vector<uint8_t> stamp(4096u, 0x5Cu);
    for (size_t i = 0; i < stamp.size(); ++i) stamp[i] = (uint8_t)((i * 19u + 7u) ^ di);
    uint8_t* const d_base = static_cast<uint8_t*>(span.ptr());
    assert(hipMemcpy(d_base, stamp.data(), stamp.size(), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_base + kKeepBytes - 4096u, stamp.data(), stamp.size(),
                     hipMemcpyHostToDevice) == hipSuccess);
    assert(hipDeviceSynchronize() == hipSuccess);

    const uint64_t free_full = sample_free_vram_best(dev);
    assert(free_before_commit > free_full);

    // Shrink upper 128 MiB back to KFD while preserving lower 128 MiB prefix.
    assert(span.decommit_to(kKeepBytes, &err));
    assert(span.ptr() == orig_ptr);
    assert(span.committed() == kKeepBytes);
    assert(span.segment_count() == 2u);
    assert(hipDeviceSynchronize() == hipSuccess);

    const uint64_t free_shrunk = [&] {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
      uint64_t f = sample_free_vram_best(dev);
      while (f <= free_full + (96u << 20) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        f = sample_free_vram_best(dev);
      }
      return f;
    }();
    assert(free_shrunk > free_full + (96u << 20));

    std::vector<uint8_t> rd_lo(4096u), rd_pad(4096u);
    assert(hipMemcpy(rd_lo.data(), d_base, rd_lo.size(), hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(rd_pad.data(), d_base + kKeepBytes - 4096u, rd_pad.size(),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(std::memcmp(rd_lo.data(), stamp.data(), 4096u) == 0);
    assert(std::memcmp(rd_pad.data(), stamp.data(), 4096u) == 0);

    // Recommit back to 256 MiB and ensure base address stays pinned.
    hipStream_t st = nullptr;
    assert(hipStreamCreateWithFlags(&st, hipStreamNonBlocking) == hipSuccess);
    assert(span.commit_segments(kFullBytes, kSegBytes, st, &err));
    assert(span.ptr() == orig_ptr);
    assert(span.committed() >= kFullBytes);
    assert(span.segment_count() == 4u);
    assert(hipStreamDestroy(st) == hipSuccess);
    span.release();
    assert(span.committed() == 0u);
    assert(span.ptr() == nullptr);

    // Odd-sized target creates remainder tail chunk.
    aff::VirtualSpan tail_span;
    constexpr size_t kOddBytes = 150u << 20;
    assert(tail_span.reserve(dev, kOddBytes, &err));
    assert(tail_span.commit_segments(kOddBytes, kSegBytes, nullptr, &err));
    assert(tail_span.segment_count() == 3u);
    assert(tail_span.chunks()[0].second == kSegBytes);
    assert(tail_span.chunks()[1].second == kSegBytes);
    assert(tail_span.chunks()[2].second <= kSegBytes);
    assert(tail_span.decommit_to(kSegBytes, &err));
    assert(tail_span.segment_count() == 1u);
    tail_span.release();
  }

  // 2. Uninitialized/disabled guards + StaticPlacement end-to-end shrink/grow with HostExpertPool.
  {
    aff::StaticPlacement sp_uninit;
    assert(!sp_uninit.vram_elastic_enabled());
    assert(!sp_uninit.vram_elastic_ready());
    sp_uninit.set_vram_elastic(true, 32u);  // clamps to min 64 MiB
    assert(sp_uninit.vram_elastic_enabled());
    assert(sp_uninit.vram_segment_bytes() == (size_t{64} << 20));
    aff::VramElasticStatus dummy_st{};
    std::string rerr;
    assert(!sp_uninit.vram_elastic_resize(1024, -1, &dummy_st, &rerr));
    assert(!rerr.empty());
  }

  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v513_elastic_test_" + std::to_string((long)::getpid()) + ".aff";

  const uint32_t n_layer = 2u, n_expert = 112u;
  const uint64_t n_total = (uint64_t)n_layer * n_expert;  // 224 experts
  const uint64_t hidden = 1024u, inter = 2048u;
  std::vector<float> prof;
  write_elastic_test_aff(tmp.path, n_layer, n_expert, hidden, inter, &prof);

  aff::AffReader rd;
  std::string rderr;
  assert(rd.open(tmp.path, &rderr));

  aff::Codebook cb;
  cb.pair = 2;
  cb.v.assign(128u, 0.5f);

  aff::StaticPlacement sp;
  sp.set_rank_plan(devs.data(), devs.size());
  sp.set_vram_elastic(true, 64u);
  sp.reserve_shadow_slots(4u);
  sp.set_driver_headroom_mib(64.0);
  std::string sperr;
  assert(sp.init(&rd, cb, /*budget_gib=*/8.0, n_layer, n_expert, /*batch_tok=*/0, /*k=*/0,
                 &sperr));
  assert(sp.enabled());
  assert(sp.vram_elastic_enabled());
  assert(!sp.vram_elastic_ready());  // host pool not attached yet
  // Resident placement table must be populated immediately by init() even without set_host_pool().
  for (size_t d = 0; d < devs.size(); ++d) {
    assert((sp.plc_at(d, 0u, 0u) & 1ull) == 1ull);
    assert((sp.plc_at(d, 1u, n_expert - 1u) & 1ull) == 1ull);
  }

  std::vector<hipStream_t> comp_st(devs.size(), nullptr);
  std::vector<void*> comp_ptrs(devs.size(), nullptr);
  for (size_t d = 0; d < devs.size(); ++d) {
    assert(hipSetDevice(devs[d]) == hipSuccess);
    assert(hipStreamCreateWithFlags(&comp_st[d], hipStreamNonBlocking) == hipSuccess);
    comp_ptrs[d] = (void*)comp_st[d];
  }
  sp.set_compute_streams(comp_ptrs.data(), comp_ptrs.size());

  aff::HostExpertPool pool;
  std::string perr;
  assert(pool.init(&rd, /*budget_bytes=*/(640ull << 20),
                   [](void*, uint32_t, uint32_t) { return true; }, nullptr, n_layer, n_expert,
                   &perr, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0, 0));
  assert(sp.set_host_pool(&pool));
  assert(sp.pool_full());
  assert(sp.vram_elastic_ready());

  const aff::VramElasticStatus st_full = sp.vram_elastic_status();
  assert(st_full.enabled);
  assert(st_full.expert_slots == n_total);
  assert(st_full.expert_slots_full == n_total);
  assert(st_full.per_device.size() == devs.size());
  assert(sp.resident(1u, n_expert - 1u));
  assert((sp.plc_at(0u, 1u, n_expert - 1u) & 1ull) == 1ull);

  // Sample free VRAM after full load and request >= 128 MiB additional free VRAM on all devices.
  uint64_t max_free_full_mib = 0;
  for (size_t d = 0; d < devs.size(); ++d) {
    max_free_full_mib = std::max(max_free_full_mib, wait_sys_vram_settled(devs[d]) >> 20);
  }
  aff::VramElasticStatus st_shrunk{};
  assert(sp.vram_elastic_resize((int64_t)max_free_full_mib + 128ll, -1, &st_shrunk, &sperr));
  assert(st_shrunk.expert_slots < st_full.expert_slots);
  assert(st_shrunk.expert_cache_mib < st_full.expert_cache_mib);
  assert(sp.stats().resident_experts == st_shrunk.expert_slots);
  for (size_t d = 0; d < devs.size(); ++d) {
    assert(st_shrunk.per_device[d].mapped_mib < st_full.per_device[d].mapped_mib);
    assert(st_shrunk.per_device[d].slots < st_full.per_device[d].slots);
  }
  // Hottest low-profile expert (0, 0) remains resident; coldest (1, n_expert - 1) is evicted to pool.
  assert(sp.resident(0u, 0u));
  assert((sp.plc_at(0u, 0u, 0u) & 1ull) == 1ull);
  assert(!sp.resident(1u, n_expert - 1u));
  assert((sp.plc_at(0u, 1u, n_expert - 1u) & 1ull) == 0ull);
  assert(sp.plc_at(0u, 1u, n_expert - 1u) ==
         (uint64_t)(uintptr_t)sp.pool_shard_dev(1u, n_expert - 1u, 0u));

  // Verify slab invariants & trailing 4096 B pad remain mapped and hashable while shrunk.
  std::vector<std::pair<std::string, uint64_t>> digests;
  assert(sp.digest_invariants(&digests) > 0u);

  // Clamp at minimum floor (`min_slots = shadow_slots_ + 64`) and verify saturating large reserve_mib
  // (`INT64_MAX`, >= 2^44 MiB) does not shift-overflow.
  aff::VramElasticStatus st_floor{};
  assert(sp.vram_elastic_resize(INT64_MAX, -1, &st_floor, &sperr));
  assert(st_floor.expert_slots >= 64u);
  assert(sp.stats().resident_experts == st_floor.expert_slots);
  assert(!st_floor.note.empty());
  assert(sp.digest_invariants(&digests) > 0u);

  // Grow back via null reserve (`reserve_mib = -1`) -> restores full slots + refills evicted bytes.
  aff::VramElasticStatus st_regrown{};
  assert(sp.vram_elastic_resize(-1, -1, &st_regrown, &sperr));
  assert(st_regrown.expert_slots == st_full.expert_slots);
  assert(st_regrown.expert_cache_mib == st_full.expert_cache_mib);
  assert(sp.stats().resident_experts == n_total);
  assert(sp.resident(1u, n_expert - 1u));
  const uint64_t regrown_word = sp.plc_at(0u, 1u, n_expert - 1u);
  assert((regrown_word & 1ull) == 1ull);

  // Byte-for-byte check of refilled evicted expert in VRAM against HostExpertPool shards.
  const uint8_t* const pool_ptr = pool.resident(1u, n_expert - 1u);
  assert(pool_ptr != nullptr);
  const bool multi_shard =
      (devs.size() > 1u && sp.pool_shard_dev(1u, n_expert - 1u, 1u) !=
                               sp.pool_shard_dev(1u, n_expert - 1u, 0u));
  const uint64_t card_shard_bytes =
      multi_shard ? (sp.pool_out_stride() / devs.size()) : sp.pool_out_stride();
  assert(card_shard_bytes > 0u);
  std::vector<uint8_t> vram_rb(card_shard_bytes);
  for (size_t d = 0; d < devs.size(); ++d) {
    const uint64_t w = sp.plc_at(d, 1u, n_expert - 1u);
    if ((w & 1ull) == 0ull) continue;
    const uint64_t pool_off = multi_shard ? (d * card_shard_bytes) : 0ull;
    assert(hipSetDevice(devs[d]) == hipSuccess);
    assert(hipMemcpy(vram_rb.data(), reinterpret_cast<const void*>(w & ~1ull), card_shard_bytes,
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(std::memcmp(vram_rb.data(), pool_ptr + pool_off, card_shard_bytes) == 0);
  }

  // Multi-GPU single-device resize invariant (`device = 0`): shrinks only card 0 while peer stays resident.
  if (devs.size() >= 2) {
    const uint64_t free0_mib = wait_sys_vram_settled(devs[0]) >> 20;
    aff::VramElasticStatus st_dev0{};
    assert(sp.vram_elastic_resize((int64_t)free0_mib + 128ll, 0, &st_dev0, &sperr));
    assert(st_dev0.device == 0);
    assert(st_dev0.per_device[0].mapped_mib < st_full.per_device[0].mapped_mib);
    assert(st_dev0.per_device[1].mapped_mib == st_full.per_device[1].mapped_mib);
    assert((sp.plc_at(0u, 1u, n_expert - 1u) & 1ull) == 0ull);  // shrunk on card 0 -> pool
    assert((sp.plc_at(1u, 1u, n_expert - 1u) & 1ull) == 1ull);  // peer card 1 stays in VRAM

    // Restore card 0 back to full -> repairs split-card slots cleanly.
    aff::VramElasticStatus st_repaired{};
    assert(sp.vram_elastic_resize(-1, -1, &st_repaired, &sperr));
    assert(st_repaired.expert_slots == st_full.expert_slots);
    assert(st_repaired.per_device[0].mapped_mib == st_full.per_device[0].mapped_mib);
    assert((sp.plc_at(0u, 1u, n_expert - 1u) & 1ull) == 1ull);
    const uint64_t repaired_w = sp.plc_at(0u, 1u, n_expert - 1u);
    assert(hipSetDevice(devs[0]) == hipSuccess);
    assert(hipMemcpy(vram_rb.data(), reinterpret_cast<const void*>(repaired_w & ~1ull),
                     card_shard_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    assert(std::memcmp(vram_rb.data(), pool_ptr, card_shard_bytes) == 0);
  }

  for (size_t d = 0; d < devs.size(); ++d) {
    (void)hipSetDevice(devs[d]);
    if (comp_st[d]) (void)hipStreamDestroy(comp_st[d]);
  }
  rd.close();
  std::printf("PASS: check_vram_elastic_shrink_grow (%zu GPU(s), segments + StaticPlacement + pool refill)\n",
              devs.size());
  return 0;
}

int check_vram_elastic_with_mover() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  ::unsetenv("AFF_FORCE_RESIDENT");
  ::setenv("AFF_DSPARK_PRELOAD_MAX", "4", 1);

  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v513_mover_test_" + std::to_string((long)::getpid()) + ".aff";

  const uint32_t n_layer = 2u, n_expert = 112u;
  const uint64_t n_total = (uint64_t)n_layer * n_expert;  // 224 experts
  std::vector<float> prof;
  write_elastic_test_aff(tmp.path, n_layer, n_expert, 1024u, 2048u, &prof);

  aff::AffReader rd;
  std::string rderr;
  assert(rd.open(tmp.path, &rderr));

  aff::Codebook cb;
  cb.pair = 2;
  cb.v.assign(128u, 0.5f);

  // Exercise both single-GPU (tp_parts_ == 1) and full-GPU (tp_parts_ == 2 when 2+ GPUs exist).
  std::vector<std::vector<int>> rank_plans;
  rank_plans.push_back({devs[0]});
  if (devs.size() >= 2) rank_plans.push_back(devs);

  for (const auto& plan : rank_plans) {
    aff::StaticPlacement sp;
    sp.set_rank_plan(plan.data(), plan.size());
    sp.set_vram_elastic(true, 64u);
    sp.reserve_shadow_slots(4u);
    sp.set_driver_headroom_mib(64.0);
    std::string err;
    assert(sp.init(&rd, cb, /*budget_gib=*/8.0, n_layer, n_expert, /*batch_tok=*/0, /*k=*/0,
                   &err));

    std::vector<hipStream_t> comp_st(plan.size(), nullptr);
    std::vector<void*> comp_ptrs(plan.size(), nullptr);
    for (size_t d = 0; d < plan.size(); ++d) {
      assert(hipSetDevice(plan[d]) == hipSuccess);
      assert(hipStreamCreateWithFlags(&comp_st[d], hipStreamNonBlocking) == hipSuccess);
      comp_ptrs[d] = (void*)comp_st[d];
    }
    sp.set_compute_streams(comp_ptrs.data(), comp_ptrs.size());

    aff::HostExpertPool pool;
    assert(pool.init(&rd, /*budget_bytes=*/(640ull << 20),
                     [](void*, uint32_t, uint32_t) { return true; }, nullptr, n_layer, n_expert,
                     &err, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0, 0));
    assert(sp.set_host_pool(&pool));

    aff::PlacementEngineConfig ecfg;
    ecfg.strategy = aff::PlacementEngineConfig::Strategy::Heat;
    ecfg.moves_per_tick = 4u;
    assert(sp.placement_engine_init(&pool, ecfg, &err));
    assert(sp.engine_running());
    sp.seed_heat(prof.data(), n_total);

    const aff::VramElasticStatus st_full = sp.vram_elastic_status();
    assert(st_full.expert_slots == n_total);
    assert_unique_resident_slots(sp, 0u, n_layer, n_expert);

    // 1. Shrink while engine_on_ -> verify shadow slots preserved and snapshot_plane tiers match.
    uint64_t max_free_mib = 0;
    for (int dev : plan) max_free_mib = std::max(max_free_mib, wait_sys_vram_settled(dev) >> 20);
    aff::VramElasticStatus st_shrunk{};
    assert(sp.vram_elastic_resize((int64_t)max_free_mib + 128ll, -1, &st_shrunk, &err));
    assert(st_shrunk.expert_slots < st_full.expert_slots);
    assert_unique_resident_slots(sp, 0u, n_layer, n_expert);

    std::vector<float> heat;
    std::vector<uint8_t> tier;
    std::vector<uint32_t> per_layer;
    sp.snapshot_plane(&heat, &tier, &per_layer);
    const uint32_t ev_e = n_expert - 1u;
    const uint32_t ev_idx = 1u * n_expert + ev_e;
    assert(!sp.resident(1u, ev_e));
    assert(tier[ev_idx] == (uint8_t)aff::ExpertTier::Pool);
    assert(sp.resident(0u, 0u));
    assert(tier[0] == (uint8_t)aff::ExpertTier::Vram);

    // Verify shadow_slots_ survived in free_slab: hint_preload promotes ev_e cleanly without
    // colliding with any live resident expert.
    const uint64_t preload_before = sp.engine_stats().preload_issued;
    sp.hint_preload(1u, &ev_e, 1u, comp_ptrs.data());
    assert(sp.engine_stats().preload_issued > preload_before);
    for (int dev : plan) {
      assert(hipSetDevice(dev) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }
    aff::VramElasticStatus st_mid{};
    assert(sp.vram_elastic_resize(st_shrunk.reserve_mib, -1, &st_mid, &err));
    sp.snapshot_plane(&heat, &tier, &per_layer);
    assert(sp.resident(1u, ev_e));
    assert(tier[ev_idx] == (uint8_t)aff::ExpertTier::Vram);
    assert_unique_resident_slots(sp, 0u, n_layer, n_expert);

    // 2. Full regrow -> verify every expert returns to ExpertTier::Vram with unique slot addresses
    //    and exact HostExpertPool bytes (catches tp_parts_ <= 1 shadow-slot collision / tier bugs).
    aff::VramElasticStatus st_regrown{};
    assert(sp.vram_elastic_resize(-1, -1, &st_regrown, &err));
    assert(st_regrown.expert_slots == st_full.expert_slots);
    assert_unique_resident_slots(sp, 0u, n_layer, n_expert);
    sp.snapshot_plane(&heat, &tier, &per_layer);
    for (uint32_t l = 0; l < n_layer; ++l) {
      for (uint32_t e = 0; e < n_expert; ++e) {
        const uint32_t idx = l * n_expert + e;
        assert(sp.resident(l, e));
        assert(tier[idx] == (uint8_t)aff::ExpertTier::Vram);
        assert((sp.plc_at(0u, l, e) & 1ull) == 1ull);
      }
    }

    const bool multi_shard =
        (plan.size() > 1u && sp.pool_shard_dev(1u, 0u, 1u) != sp.pool_shard_dev(1u, 0u, 0u));
    const uint64_t card_shard_bytes =
        multi_shard ? (sp.pool_out_stride() / plan.size()) : sp.pool_out_stride();
    assert(card_shard_bytes > 0u);
    std::vector<uint8_t> rb(card_shard_bytes);
    for (uint32_t chk_e : {0u, n_expert - 2u, n_expert - 1u}) {
      const uint8_t* p = pool.resident(1u, chk_e);
      assert(p != nullptr);
      for (size_t d = 0; d < plan.size(); ++d) {
        const uint64_t w = sp.plc_at(d, 1u, chk_e);
        if ((w & 1ull) == 0ull) continue;
        const uint64_t pool_off = multi_shard ? (d * card_shard_bytes) : 0ull;
        assert(hipSetDevice(plan[d]) == hipSuccess);
        assert(hipMemcpy(rb.data(), reinterpret_cast<const void*>(w & ~1ull), card_shard_bytes,
                         hipMemcpyDeviceToHost) == hipSuccess);
        assert(std::memcmp(rb.data(), p + pool_off, card_shard_bytes) == 0);
      }
    }

    // 3. Partial shrink after full regrow + second preload promotion proves free_slab remained valid
    //    and disjoint after Pass 2 refill.
    aff::VramElasticStatus st_re2{};
    assert(sp.vram_elastic_resize((int64_t)max_free_mib + 128ll, -1, &st_re2, &err));
    uint32_t ev2 = UINT32_MAX;
    for (uint32_t e = n_expert; e-- > 0;) {
      if (!sp.resident(1u, e)) { ev2 = e; break; }
    }
    assert(ev2 != UINT32_MAX);
    const uint64_t pre2 = sp.engine_stats().preload_issued;
    sp.hint_preload(1u, &ev2, 1u, comp_ptrs.data());
    assert(sp.engine_stats().preload_issued > pre2);
    for (int dev : plan) {
      assert(hipSetDevice(dev) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }
    assert(sp.vram_elastic_resize(st_re2.reserve_mib, -1, &st_mid, &err));
    assert(sp.resident(1u, ev2));
    assert_unique_resident_slots(sp, 0u, n_layer, n_expert);
    const uint64_t w2 = sp.plc_at(0u, 1u, ev2);
    assert(hipSetDevice(plan[0]) == hipSuccess);
    assert(hipMemcpy(rb.data(), reinterpret_cast<const void*>(w2 & ~1ull), card_shard_bytes,
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(std::memcmp(rb.data(), pool.resident(1u, ev2), card_shard_bytes) == 0);

    for (size_t d = 0; d < plan.size(); ++d) {
      (void)hipSetDevice(plan[d]);
      if (comp_st[d]) (void)hipStreamDestroy(comp_st[d]);
    }
  }

  ::unsetenv("AFF_DSPARK_PRELOAD_MAX");
  rd.close();
  std::printf("PASS: check_vram_elastic_with_mover (1-GPU + %zu-GPU engine_on shrink/grow + preload)\n",
              devs.size());
  return 0;
}

int check_heterogeneous_mxfp4_demand_and_elastic() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v513_hetero_mxfp4_" + std::to_string((long)::getpid()) + ".aff";

  const uint32_t n_layer = 3u, n_expert = 192u, k = 1u;
  const uint64_t hidden = 2048u, inter = 1024u;
  const std::vector<aff::ExpertGeometry> geoms = {
      {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
      {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_MXFP4},
      {hidden, inter, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4},
  };
  std::vector<float> prof;
  write_elastic_test_aff_geoms(tmp.path, geoms, n_expert, &prof, /*interleave_profile=*/true);

  aff::AffReader rd;
  std::string rderr;
  assert(rd.open(tmp.path, &rderr));

  aff::Codebook cb;
  cb.pair = 4u;
  cb.variants = 2u;
  cb.k = 1024u;
  cb.v.assign((size_t)cb.variants * cb.k * cb.pair, 0.5f);

  auto save_env = [](const char* name) -> std::pair<bool, std::string> {
    const char* v = std::getenv(name);
    return {v != nullptr, v ? std::string(v) : std::string()};
  };
  const auto prev_loan = save_env("AFF_VRAM_LOAN");
  const auto prev_multi = save_env("AFF_LOAN_MULTI_CLASS");
  const auto prev_skip = save_env("AFF_MOVER_SKIP_LOANED");
  const auto prev_scale = save_env("AFF_PLC_CLASS_GAIN_SCALE");
  const auto prev_cd = save_env("AFF_PLC_COOLDOWN_STEPS");
  const auto prev_refill = save_env("AFF_LOAN_REFILL_STRIDE");
  const auto prev_cold_burst = save_env("AFF_LOAN_COLD_BURST");
  auto restore_envs = [&]() {
    auto put = [](const char* name, const std::pair<bool, std::string>& s) {
      if (s.first) ::setenv(name, s.second.c_str(), 1);
      else ::unsetenv(name);
    };
    put("AFF_VRAM_LOAN", prev_loan);
    put("AFF_LOAN_MULTI_CLASS", prev_multi);
    put("AFF_MOVER_SKIP_LOANED", prev_skip);
    put("AFF_PLC_CLASS_GAIN_SCALE", prev_scale);
    put("AFF_PLC_COOLDOWN_STEPS", prev_cd);
    put("AFF_LOAN_REFILL_STRIDE", prev_refill);
    put("AFF_LOAN_COLD_BURST", prev_cold_burst);
  };
  ::setenv("AFF_VRAM_LOAN", "1", 1);
  ::setenv("AFF_LOAN_MULTI_CLASS", "1", 1);
  ::setenv("AFF_MOVER_SKIP_LOANED", "1", 1);
  ::setenv("AFF_PLC_CLASS_GAIN_SCALE", "1", 1);
  ::unsetenv("AFF_PLC_COOLDOWN_STEPS");
  ::setenv("AFF_LOAN_REFILL_STRIDE", "1000000", 1);
  ::setenv("AFF_LOAN_COLD_BURST", "0", 1);

  const size_t R = devs.size();
  struct LoanBufGuard {
    std::vector<int> devs;
    std::vector<void*> ext_buf, loan_buf1, loan_buf2;
    ~LoanBufGuard() {
      for (size_t d = 0; d < devs.size(); ++d) {
        (void)hipSetDevice(devs[d]);
        if (d < ext_buf.size() && ext_buf[d]) (void)hipFree(ext_buf[d]);
        if (d < loan_buf1.size() && loan_buf1[d]) (void)hipFree(loan_buf1[d]);
        if (d < loan_buf2.size() && loan_buf2[d]) (void)hipFree(loan_buf2[d]);
      }
    }
  } loan_bufs{devs, std::vector<void*>(R, nullptr), std::vector<void*>(R, nullptr),
              std::vector<void*>(R, nullptr)};
  constexpr size_t kExtBufBytes = 24u << 20;
  constexpr size_t kLoanBuf1Bytes = 12u << 20;
  constexpr size_t kLoanBuf2AllocBytes = 8u << 20;
  for (size_t d = 0; d < R; ++d) {
    assert(hipSetDevice(devs[d]) == hipSuccess);
    assert(hipMalloc(&loan_bufs.ext_buf[d], kExtBufBytes) == hipSuccess);
    assert(hipMalloc(&loan_bufs.loan_buf1[d], kLoanBuf1Bytes) == hipSuccess);
    assert(hipMalloc(&loan_bufs.loan_buf2[d], kLoanBuf2AllocBytes) == hipSuccess);
  }

  aff::StaticPlacement sp;
  sp.set_rank_plan(devs.data(), devs.size());
  sp.set_vram_elastic(true, 64u);
  sp.reserve_shadow_slots(18u);
  sp.set_driver_headroom_mib(64.0);
  std::string err;
  // Budget picks a balanced mix across all 3 size classes while leaving pooled experts in each,
  // and ensures class 0 exceeds the shrink floor so classes 1 and 2 collapse to 0 slots on shrink.
  if (!sp.init(&rd, cb, /*budget_gib=*/0.45, n_layer, n_expert, /*batch_tok=*/2, k, &err)) {
    std::fprintf(stderr, "check_heterogeneous_mxfp4 sp.init failed: %s\n", err.c_str());
    restore_envs();
    return 1;
  }

  std::vector<hipStream_t> comp_st(R, nullptr);
  std::vector<void*> comp_ptrs(R, nullptr);
  std::vector<float*> d_x(R, nullptr), d_block(R, nullptr);
  std::vector<const float*> dx_ro(R, nullptr);
  for (size_t d = 0; d < R; ++d) {
    assert(hipSetDevice(devs[d]) == hipSuccess);
    assert(hipStreamCreateWithFlags(&comp_st[d], hipStreamNonBlocking) == hipSuccess);
    comp_ptrs[d] = (void*)comp_st[d];
    assert(hipMalloc(&d_x[d], hidden * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_block[d], hidden * sizeof(float)) == hipSuccess);
    assert(hipMemset(d_x[d], 0, hidden * sizeof(float)) == hipSuccess);
    dx_ro[d] = d_x[d];
  }
  sp.set_compute_streams(comp_ptrs.data(), R);

  std::vector<uint64_t> lstrides(n_layer, 0ull);
  for (uint32_t l = 0; l < n_layer; ++l) lstrides[l] = sp.pool_out_stride(l);
  aff::HostExpertPool pool;
  assert(pool.init(&rd, /*budget_bytes=*/(2560ull << 20),
                   [](void*, uint32_t, uint32_t) { return true; }, nullptr, n_layer, n_expert,
                   &err, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0u, 0u,
                   lstrides.data()));
  assert(sp.set_host_pool(&pool));
  assert(sp.vram_elastic_ready());

  aff::PlacementEngineConfig ecfg;
  ecfg.strategy = aff::PlacementEngineConfig::Strategy::Demand;
  ecfg.heat.hysteresis = 1.6f;
  ecfg.heat.min_gain = 3.0f;
  ecfg.moves_per_tick = 4u;
  assert(sp.placement_engine_init(&pool, ecfg, &err));

  // Seed uniform low baseline heat (1.0f) so a 1-hit cold miss must be refused by hysteresis guard.
  const uint32_t n_total = n_layer * n_expert;
  std::vector<float> seed(n_total, 1.0f);
  sp.seed_heat(seed.data(), n_total);

  uint32_t cold_c1 = UINT32_MAX, hot_c1 = UINT32_MAX, res_c0 = UINT32_MAX;
  for (uint32_t e = 0; e < n_expert; ++e) {
    if (res_c0 == UINT32_MAX && sp.resident(0u, e)) res_c0 = e;
    if (!sp.resident(1u, e)) {
      if (cold_c1 == UINT32_MAX) cold_c1 = e;
      else if (hot_c1 == UINT32_MAX) hot_c1 = e;
    }
  }
  assert(res_c0 != UINT32_MAX && cold_c1 != UINT32_MAX && hot_c1 != UINT32_MAX);

  auto dispatch_one = [&](uint32_t layer, uint32_t e) {
    const float w = 1.0f;
    uint8_t handled = 0u;
    const uint32_t taken = sp.run_batch_device(layer, &e, &w, 1u, 1u, dx_ro.data(), d_block.data(),
                                               1u, (uint32_t)hidden, (uint32_t)inter, 7.0f,
                                               comp_ptrs.data(), &handled, nullptr);
    assert(taken == (uint32_t)R && handled == 1u);
    for (size_t d = 0; d < R; ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }
  };

  // Warm heat and verify cold 1-hit miss on class 1 is refused by Demand hysteresis guard.
  dispatch_one(0u, res_c0);
  dispatch_one(1u, cold_c1);
  assert(sp.engine_stats().promotions == 0u);
  assert(sp.engine_stats().refused > 0u);
  assert(!sp.resident(1u, cold_c1));

  // Verify hot class-1 miss promotes within class 1 and keeps resident count invariant.
  const uint64_t res_init = sp.stats().resident_experts;
  const uint64_t bonus_init = sp.bonus_shards();
  seed[(size_t)1u * n_expert + hot_c1] = 20.0f;
  sp.seed_heat(seed.data(), n_total);
  dispatch_one(1u, hot_c1);
  dispatch_one(1u, hot_c1);
  dispatch_one(1u, hot_c1);
  assert(sp.engine_stats().promotions >= 1u);
  assert(sp.engine_stats().promotions == sp.engine_stats().demotions);
  assert(sp.resident(1u, hot_c1));
  assert(sp.stats().resident_experts == res_init);

  // Shrink hard so classes 1 and 2 collapse while class 0 stays partial, then grow back and verify
  // exact total and per-class resident counts across all 3 size classes.
  uint32_t res_by_cls_before[3] = {};
  for (uint32_t l = 0; l < n_layer; ++l)
    for (uint32_t e = 0; e < n_expert; ++e)
      if (sp.resident(l, e)) ++res_by_cls_before[l];
  const aff::VramElasticStatus st_full = sp.vram_elastic_status();
  uint64_t max_free_mib = 0;
  for (int dev : devs) max_free_mib = std::max(max_free_mib, wait_sys_vram_settled(dev) >> 20);
  aff::VramElasticStatus st_shrunk{};
  assert(sp.vram_elastic_resize(
      (int64_t)max_free_mib + (int64_t)((st_full.expert_cache_full_mib / R) * 2u / 3u) + 16ll,
      -1, &st_shrunk, &err));
  assert(st_shrunk.expert_slots < st_full.expert_slots);
  dispatch_one(0u, res_c0);
  aff::VramElasticStatus st_regrown{};
  assert(sp.vram_elastic_resize(-1, -1, &st_regrown, &err));
  assert(st_regrown.expert_slots == st_full.expert_slots);
  assert(sp.stats().resident_experts == res_init);
  assert(sp.bonus_shards() == bonus_init);
  for (uint32_t l = 0; l < n_layer; ++l) {
    uint32_t cnt_after = 0u;
    for (uint32_t e = 0; e < n_expert; ++e)
      if (sp.resident(l, e)) ++cnt_after;
    assert(cnt_after == res_by_cls_before[l]);
  }
  for (size_t d = 0; d < R; ++d) assert_unique_resident_slots(sp, d, n_layer, n_expert);

  // (a) Multi-class vram_loan packing: significantly more slots than uniform max_slot_stride_,
  // greedy remainder packing into < max_slot_stride_ range, 0 arena overlap, and exact
  // range-selective reclaim_vram_loan_used.
  const uint64_t s0 = (sp.pool_out_stride(0u) / R + 255ull) & ~255ull;
  const uint64_t s1 = (sp.pool_out_stride(1u) / R + 255ull) & ~255ull;
  const uint64_t s2 = (sp.pool_out_stride(2u) / R + 255ull) & ~255ull;
  assert(s0 > 0ull && s0 < s1 && s1 < s2);
  const size_t rem_range_bytes = (size_t)std::min<uint64_t>(s0 + 4096ull, s2 - 4096ull);
  assert(rem_range_bytes >= s0 && rem_range_bytes < s2);

  for (size_t d = 0; d < R; ++d) {
    sp.set_ext_batch_arenas(d, loan_bufs.ext_buf[d], kExtBufBytes, nullptr, 0u);
  }
  std::vector<std::vector<aff::StaticPlacement::LoanRange>> loan_ranges(
      R, std::vector<aff::StaticPlacement::LoanRange>(3));
  for (size_t d = 0; d < R; ++d) {
    loan_ranges[d][0] = {loan_bufs.ext_buf[d], kExtBufBytes};
    loan_ranges[d][1] = {loan_bufs.loan_buf1[d], kLoanBuf1Bytes};
    loan_ranges[d][2] = {loan_bufs.loan_buf2[d], rem_range_bytes};
  }

  ::setenv("AFF_LOAN_MULTI_CLASS", "0", 1);
  for (size_t d = 0; d < R; ++d) {
    assert(sp.set_vram_loan_ranges(d, &loan_ranges[d][2], 1u));
    assert(sp.loan_slot_count(d) == 0u);
    assert(sp.set_vram_loan_ranges(d, loan_ranges[d].data(), 3u));
  }
  const size_t uniform_slots = sp.loan_slot_count(0u);
  assert(uniform_slots > 0u);

  ::setenv("AFF_LOAN_MULTI_CLASS", "1", 1);
  for (size_t d = 0; d < R; ++d) {
    assert(sp.set_vram_loan_ranges(d, &loan_ranges[d][2], 1u));
    assert(sp.loan_slot_count(d) == 1u);
    assert(sp.set_vram_loan_ranges(d, loan_ranges[d].data(), 3u));
  }
  const size_t multi_slots = sp.loan_slot_count(0u);
  assert(multi_slots > uniform_slots);
  assert(multi_slots * 10u >= uniform_slots * 12u);

  // Fill every carved loan slot across all 3 classes and verify 0 overlap + exact reclaim.
  sp.mark_vram_loan_eligible(true);
  std::vector<uint32_t> cls_pool_cursor(n_layer, 0u);
  std::vector<std::pair<uint32_t, uint32_t>> admitted_loan;
  for (uint32_t pass = 0; pass < n_expert && admitted_loan.size() < multi_slots; ++pass) {
    for (uint32_t l = 0; l < n_layer && admitted_loan.size() < multi_slots; ++l) {
      while (cls_pool_cursor[l] < n_expert && sp.resident(l, cls_pool_cursor[l])) {
        ++cls_pool_cursor[l];
      }
      if (cls_pool_cursor[l] >= n_expert) continue;
      const uint32_t e = cls_pool_cursor[l]++;
      bool ok_all = true;
      for (size_t d = 0; d < R; ++d) {
        if (!sp.loan_admit_slot(d, l, e, nullptr)) { ok_all = false; break; }
      }
      if (ok_all) admitted_loan.emplace_back(l, e);
    }
  }
  assert(admitted_loan.size() >= multi_slots - 2u);
  for (size_t d = 0; d < R; ++d) {
    assert(hipSetDevice(devs[d]) == hipSuccess);
    assert(hipDeviceSynchronize() == hipSuccess);
  }
  dispatch_one(0u, res_c0);

  for (size_t d = 0; d < R; ++d) {
    const uintptr_t excl_lo = reinterpret_cast<uintptr_t>(loan_bufs.ext_buf[d]);
    const uintptr_t excl_hi = excl_lo + (8u << 20);
    const uintptr_t r2_lo = reinterpret_cast<uintptr_t>(loan_bufs.loan_buf2[d]);
    const uintptr_t r2_hi = r2_lo + rem_range_bytes;
    struct Span { uintptr_t a, b; uint32_t l, e; };
    std::vector<Span> spans;
    bool hit_r2 = false;
    for (const auto& le : admitted_loan) {
      const uint64_t pw = sp.plc_at(d, le.first, le.second);
      assert((pw & 1ull) == 1ull);
      const uintptr_t la = static_cast<uintptr_t>(pw & ~1ull);
      const uint64_t lss = sp.pool_out_stride(le.first) / R;
      const uintptr_t lb = la + lss;
      assert(!(la < excl_hi && lb > excl_lo));
      if (la >= r2_lo && lb <= r2_hi) hit_r2 = true;
      for (const Span& spn : spans) assert(!(la < spn.b && lb > spn.a));
      spans.push_back({la, lb, le.first, le.second});
    }
    assert(hit_r2);
  }

  // Selective reclaim of Range 0 only: Range 0 slots revert to pool, Range 1+2 stay active.
  std::vector<aff::StaticPlacement::LoanRange> used0(R);
  std::vector<const aff::StaticPlacement::LoanRange*> used_ptrs(R);
  std::vector<size_t> used_cnts(R, 1u);
  for (size_t d = 0; d < R; ++d) {
    used0[d] = {loan_bufs.ext_buf[d], kExtBufBytes};
    used_ptrs[d] = &used0[d];
  }
  sp.reclaim_vram_loan_used(R, used_ptrs.data(), used_cnts.data());
  assert(sp.loan_active_count(0u) > 0u);
  uint32_t c0_r1_e = UINT32_MAX;
  uint64_t c0_r1_addr = 0ull;
  for (const auto& le : admitted_loan) {
    const uintptr_t r0_lo = reinterpret_cast<uintptr_t>(loan_bufs.ext_buf[0]);
    const uintptr_t r0_hi = r0_lo + kExtBufBytes;
    const uintptr_t r1_lo = reinterpret_cast<uintptr_t>(loan_bufs.loan_buf1[0]);
    const uintptr_t r1_hi = r1_lo + kLoanBuf1Bytes;
    const uint64_t pw = sp.plc_at(0u, le.first, le.second);
    const uintptr_t a = static_cast<uintptr_t>(pw & ~1ull);
    if ((pw & 1ull) == 1ull) {
      assert(!(a >= r0_lo && a < r0_hi));
      if (le.first == 0u && c0_r1_e == UINT32_MAX && a >= r1_lo && a + s0 + 4096ull <= r1_hi) {
        c0_r1_e = le.second;
        c0_r1_addr = a;
      }
    }
  }
  // Verify ls.bytes (not max_slot_stride_) is used by reclaim_vram_loan_used: touching
  // [c0_r1_addr + s0, c0_r1_addr + s0 + 4096) must NOT reclaim the Class 0 slot at c0_r1_addr.
  if (c0_r1_e != UINT32_MAX) {
    std::vector<aff::StaticPlacement::LoanRange> used_after_c0(R);
    for (size_t d = 0; d < R; ++d) {
      const uint64_t pw_d = sp.plc_at(d, 0u, c0_r1_e);
      const uintptr_t ad = static_cast<uintptr_t>(pw_d & ~1ull);
      used_after_c0[d] = {reinterpret_cast<void*>(ad + s0), 4096u};
      used_ptrs[d] = &used_after_c0[d];
    }
    sp.reclaim_vram_loan_used(R, used_ptrs.data(), used_cnts.data());
    for (size_t d = 0; d < R; ++d) {
      assert((sp.plc_at(d, 0u, c0_r1_e) & 1ull) == 1ull);
    }
  }

  // (b) Hits on vram_loan-resident experts must NOT trigger duplicate primary-slab demand
  // promotions under AFF_MOVER_SKIP_LOANED=1, while genuine misses promote and =0 toggles legacy.
  sp.reclaim_vram_loan();
  assert(sp.loan_active_count(0u) == 0u);
  sp.mark_vram_loan_eligible(true);

  uint32_t loan_e = UINT32_MAX, loan_e2 = UINT32_MAX, miss_e = UINT32_MAX;
  for (uint32_t e = 0; e < n_expert; ++e) {
    if (sp.resident(1u, e)) continue;
    if (loan_e == UINT32_MAX) loan_e = e;
    else if (loan_e2 == UINT32_MAX) loan_e2 = e;
    else if (miss_e == UINT32_MAX) { miss_e = e; break; }
  }
  assert(loan_e != UINT32_MAX && loan_e2 != UINT32_MAX && miss_e != UINT32_MAX);

  std::fill(seed.begin(), seed.end(), 0.0f);
  seed[(size_t)1u * n_expert + loan_e] = 50.0f;
  seed[(size_t)1u * n_expert + loan_e2] = 50.0f;
  sp.seed_heat(seed.data(), n_total);
  for (size_t d = 0; d < R; ++d) {
    assert(sp.loan_admit_slot(d, 1u, loan_e, nullptr));
    assert(sp.loan_admit_slot(d, 1u, loan_e2, nullptr));
    assert(hipSetDevice(devs[d]) == hipSuccess);
    assert(hipDeviceSynchronize() == hipSuccess);
  }
  dispatch_one(0u, res_c0);
  for (size_t d = 0; d < R; ++d) {
    assert((sp.plc_at(d, 1u, loan_e) & 1ull) == 1ull);
    assert((sp.plc_at(d, 1u, loan_e2) & 1ull) == 1ull);
  }
  assert(!sp.resident(1u, loan_e));
  assert(!sp.resident(1u, loan_e2));

  const uint64_t prom_before_loan = sp.engine_stats().promotions;
  const uint64_t h2d_before_loan = sp.engine_stats().h2d_bytes;
  for (int rep = 0; rep < 4; ++rep) dispatch_one(1u, loan_e);
  assert(sp.engine_stats().promotions == prom_before_loan);
  assert(sp.engine_stats().h2d_bytes == h2d_before_loan);
  assert(!sp.resident(1u, loan_e));
  assert((sp.plc_at(0u, 1u, loan_e) & 1ull) == 1ull);

  // Genuine unloaned miss still promotes cleanly.
  assert(!sp.resident(1u, miss_e) && (sp.plc_at(0u, 1u, miss_e) & 1ull) == 0ull);
  seed[(size_t)1u * n_expert + miss_e] = 50.0f;
  sp.seed_heat(seed.data(), n_total);
  dispatch_one(1u, miss_e);
  dispatch_one(1u, miss_e);
  assert(sp.engine_stats().promotions > prom_before_loan);
  assert(sp.resident(1u, miss_e));

  // Toggling AFF_MOVER_SKIP_LOANED=0 restores legacy primary promotion of loaned experts.
  ::setenv("AFF_MOVER_SKIP_LOANED", "0", 1);
  const uint64_t prom_skip0 = sp.engine_stats().promotions;
  assert(!sp.resident(1u, loan_e2) && (sp.plc_at(0u, 1u, loan_e2) & 1ull) == 1ull);
  dispatch_one(1u, loan_e2);
  dispatch_one(1u, loan_e2);
  assert(sp.engine_stats().promotions > prom_skip0);
  assert(sp.resident(1u, loan_e2));

  for (size_t d = 0; d < R; ++d) {
    (void)hipSetDevice(devs[d]);
    if (comp_st[d]) (void)hipStreamDestroy(comp_st[d]);
    (void)hipFree(d_x[d]);
    (void)hipFree(d_block[d]);
  }
  rd.close();

  // (d) Asymmetric 8-layer {5, 1, 2} check: proportional cls_shadow_, byte-scaled min_gain,
  // and default multi-class cooldown_steps=8.
  {
    TempFileGuard tmp_asym;
    tmp_asym.path = "/tmp/aff_v513_hetero_asym_" + std::to_string((long)::getpid()) + ".aff";
    const uint32_t asym_nl = 8u, asym_ne = 64u;
    const std::vector<aff::ExpertGeometry> asym_geoms = {
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_MXFP4},
        {hidden, inter, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4},
        {hidden, inter, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4},
    };
    std::vector<float> asym_prof;
    write_elastic_test_aff_geoms(tmp_asym.path, asym_geoms, asym_ne, &asym_prof,
                                 /*interleave_profile=*/true);

    aff::AffReader rd_a;
    std::string rerr_a;
    assert(rd_a.open(tmp_asym.path, &rerr_a));
    aff::StaticPlacement sp_a;
    sp_a.set_rank_plan(devs.data(), R);
    sp_a.reserve_shadow_slots(16u);
    sp_a.set_driver_headroom_mib(64.0);
    const double asym_budget = (R > 1u) ? 0.35 : 0.70;
    assert(sp_a.init(&rd_a, cb, asym_budget, asym_nl, asym_ne, /*batch_tok=*/2, k, &err));

    std::vector<hipStream_t> cs_a(R, nullptr);
    std::vector<void*> cp_a(R, nullptr);
    std::vector<float*> ax_a(R, nullptr), ab_a(R, nullptr);
    std::vector<const float*> axr_a(R, nullptr);
    for (size_t d = 0; d < R; ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipStreamCreateWithFlags(&cs_a[d], hipStreamNonBlocking) == hipSuccess);
      cp_a[d] = (void*)cs_a[d];
      assert(hipMalloc(&ax_a[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&ab_a[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMemset(ax_a[d], 0, hidden * sizeof(float)) == hipSuccess);
      axr_a[d] = ax_a[d];
    }
    sp_a.set_compute_streams(cp_a.data(), R);

    std::vector<uint64_t> ls_a(asym_nl, 0ull);
    for (uint32_t l = 0; l < asym_nl; ++l) ls_a[l] = sp_a.pool_out_stride(l);
    aff::HostExpertPool pool_a;
    assert(pool_a.init(&rd_a, (2560ull << 20),
                       [](void*, uint32_t, uint32_t) { return true; }, nullptr, asym_nl, asym_ne,
                       &err, &aff::StaticPlacement::pool_tf, &sp_a, sp_a.pool_out_stride(), 0u, 0u,
                       ls_a.data()));
    assert(sp_a.set_host_pool(&pool_a));

    ::setenv("AFF_PLC_CLASS_GAIN_SCALE", "1", 1);
    ::unsetenv("AFF_PLC_COOLDOWN_STEPS");
    aff::PlacementEngineConfig cfg_a;
    cfg_a.strategy = aff::PlacementEngineConfig::Strategy::Demand;
    cfg_a.heat.hysteresis = 1.0f;
    cfg_a.heat.min_gain = 2.0f;
    cfg_a.moves_per_tick = 1u;
    assert(sp_a.placement_engine_init(&pool_a, cfg_a, &err));

    const uint32_t a_tot = asym_nl * asym_ne;
    uint32_t res_a0 = UINT32_MAX, cand_c0 = UINT32_MAX, cand_c2 = UINT32_MAX;
    for (uint32_t e = 0; e < asym_ne; ++e) {
      if (res_a0 == UINT32_MAX && sp_a.resident(0u, e)) res_a0 = e;
      if (cand_c0 == UINT32_MAX && !sp_a.resident(0u, e)) cand_c0 = e;
      if (cand_c2 == UINT32_MAX && !sp_a.resident(7u, e)) cand_c2 = e;
    }
    assert(res_a0 != UINT32_MAX && cand_c0 != UINT32_MAX && cand_c2 != UINT32_MAX);
    const double ratio = (double)sp_a.pool_out_stride(7u) / (double)sp_a.pool_out_stride(0u);
    assert(ratio > 1.25);
    const float scale_c2 = (float)std::sqrt(ratio);
    const float mid_heat = 2.0f * (1.0f + 0.5f * (scale_c2 - 1.0f));
    const float seed_mid = (mid_heat - 1.0f) / 0.98f;
    std::vector<float> a_seed(a_tot, 0.0f);
    a_seed[(size_t)0u * asym_ne + cand_c0] = seed_mid;
    a_seed[(size_t)7u * asym_ne + cand_c2] = seed_mid;
    sp_a.seed_heat(a_seed.data(), a_tot);

    auto disp_a = [&](uint32_t layer, uint32_t e) {
      const float w = 1.0f;
      uint8_t hnd = 0u;
      const uint32_t tk = sp_a.run_batch_device(layer, &e, &w, 1u, 1u, axr_a.data(), ab_a.data(),
                                                1u, (uint32_t)hidden, (uint32_t)inter, 7.0f,
                                                cp_a.data(), &hnd, nullptr);
      assert(tk == (uint32_t)R && hnd == 1u);
      for (size_t d = 0; d < R; ++d) {
        assert(hipSetDevice(devs[d]) == hipSuccess);
        assert(hipDeviceSynchronize() == hipSuccess);
      }
    };

    // With AFF_PLC_CLASS_GAIN_SCALE=1: mid_heat passes Class 0 min_gain (2.0) but fails Class 2 (2.0*ratio).
    const uint64_t prom_a0 = sp_a.engine_stats().promotions;
    disp_a(7u, cand_c2);
    disp_a(0u, res_a0);
    assert(sp_a.engine_stats().promotions == prom_a0);
    assert(!sp_a.resident(7u, cand_c2));

    std::vector<uint8_t> was_res_c0((size_t)5u * asym_ne, 0u);
    for (uint32_t l = 0; l < 5u; ++l)
      for (uint32_t e = 0; e < asym_ne; ++e)
        was_res_c0[(size_t)l * asym_ne + e] = sp_a.resident(l, e) ? 1u : 0u;

    disp_a(0u, cand_c0);
    disp_a(0u, res_a0);
    assert(sp_a.engine_stats().promotions == prom_a0 + 1u);
    assert(sp_a.resident(0u, cand_c0));

    // Find the exact demoted Class 0 expert and verify default cooldown_steps=4 blocks immediate re-promote.
    uint32_t dem_c0 = UINT32_MAX;
    for (uint32_t l = 0; l < 5u && dem_c0 == UINT32_MAX; ++l) {
      for (uint32_t e = 0; e < asym_ne; ++e) {
        if (was_res_c0[(size_t)l * asym_ne + e] && !sp_a.resident(l, e)) {
          dem_c0 = l * asym_ne + e;
          break;
        }
      }
    }
    assert(dem_c0 != UINT32_MAX);
    {
      const uint64_t prom_cd = sp_a.engine_stats().promotions;
      a_seed[dem_c0] = 100.0f;
      sp_a.seed_heat(a_seed.data(), a_tot);
      disp_a(dem_c0 / asym_ne, dem_c0 % asym_ne);
      disp_a(0u, res_a0);
      assert(sp_a.engine_stats().promotions == prom_cd);
      assert(!sp_a.resident(dem_c0 / asym_ne, dem_c0 % asym_ne));
    }

    // With AFF_PLC_CLASS_GAIN_SCALE=0: same mid_heat now promotes cand_c2.
    ::setenv("AFF_PLC_CLASS_GAIN_SCALE", "0", 1);
    const uint64_t prom_s0 = sp_a.engine_stats().promotions;
    std::fill(a_seed.begin(), a_seed.end(), 0.0f);
    a_seed[(size_t)7u * asym_ne + cand_c2] = seed_mid;
    sp_a.seed_heat(a_seed.data(), a_tot);
    disp_a(7u, cand_c2);
    disp_a(0u, res_a0);
    assert(sp_a.engine_stats().promotions == prom_s0 + 1u);
    assert(sp_a.resident(7u, cand_c2));

    for (size_t d = 0; d < R; ++d) {
      (void)hipSetDevice(devs[d]);
      if (cs_a[d]) (void)hipStreamDestroy(cs_a[d]);
      (void)hipFree(ax_a[d]);
      (void)hipFree(ab_a[d]);
    }
    rd_a.close();
  }

  restore_envs();
  std::printf("PASS: check_heterogeneous_mxfp4_demand_and_elastic (R=%zu n_cls=3 Demand guard + elastic + loan multi-cls=%zu vs %zu)\n",
              R, multi_slots, uniform_slots);
  return 0;
}

int check_static_placement_no_host_pool() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v513_nopool_test_" + std::to_string((long)::getpid()) + ".aff";

  const uint32_t n_layer = 2u, n_expert = 32u;
  const uint64_t hidden = 1024u, inter = 2048u;
  std::vector<float> prof;
  write_elastic_test_aff(tmp.path, n_layer, n_expert, hidden, inter, &prof);

  aff::AffReader rd;
  std::string rderr;
  assert(rd.open(tmp.path, &rderr));

  aff::Codebook cb;
  cb.pair = 2;
  cb.v.assign(128u, 0.5f);

  // Mimic DSpark draft placement: all-resident StaticPlacement::init() without set_host_pool().
  aff::StaticPlacement sp;
  sp.set_rank_plan(devs.data(), devs.size());
  sp.set_driver_headroom_mib(64.0);
  std::string sperr;
  assert(sp.init(&rd, cb, /*budget_gib=*/8.0, n_layer, n_expert, /*batch_tok=*/16u, /*k=*/1u,
                 &sperr));
  assert(sp.enabled());
  assert(!sp.hybrid_ready());

  for (uint32_t l = 0; l < n_layer; ++l) {
    for (uint32_t e = 0; e < n_expert; ++e) {
      assert(sp.resident(l, e));
      for (size_t d = 0; d < devs.size(); ++d) {
        const uint64_t w = sp.plc_at(d, l, e);
        assert((w & 1ull) == 1ull);
      }
    }
  }

  // On multi-GPU TP=2, verify first run_batch_device latches plan_ready_ and device_dispatch(0) == true.
  if (devs.size() >= 2) {
    const uint32_t nb_tok = 1u, k = 1u, nb_stride = 16u;
    std::vector<hipStream_t> comp_st(devs.size(), nullptr);
    std::vector<void*> comp_ptrs(devs.size(), nullptr);
    std::vector<const float*> d_x(devs.size(), nullptr);
    std::vector<float*> d_blk(devs.size(), nullptr);
    std::vector<uint32_t*> d_sel(devs.size(), nullptr);
    std::vector<float*> d_wt(devs.size(), nullptr);
    std::vector<aff::StaticPlacement::RouteDev> routes(devs.size());
    const uint32_t h_sel = 0u;
    const float h_wt = 1.0f;
    for (size_t d = 0; d < devs.size(); ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipStreamCreateWithFlags(&comp_st[d], hipStreamNonBlocking) == hipSuccess);
      comp_ptrs[d] = (void*)comp_st[d];
      float* x_ptr = nullptr;
      assert(hipMalloc(&x_ptr, (size_t)hidden * nb_stride * sizeof(float)) == hipSuccess);
      assert(hipMemset(x_ptr, 0, (size_t)hidden * nb_stride * sizeof(float)) == hipSuccess);
      d_x[d] = x_ptr;
      assert(hipMalloc(&d_blk[d], (size_t)hidden * nb_stride * sizeof(float)) == hipSuccess);
      assert(hipMemset(d_blk[d], 0, (size_t)hidden * nb_stride * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_sel[d], sizeof(uint32_t)) == hipSuccess);
      assert(hipMemcpy(d_sel[d], &h_sel, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMalloc(&d_wt[d], sizeof(float)) == hipSuccess);
      assert(hipMemcpy(d_wt[d], &h_wt, sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      routes[d] = aff::StaticPlacement::RouteDev{d_sel[d], d_wt[d], nullptr};
    }

    uint8_t handled = 0u;
    const uint32_t taken =
        sp.run_batch_device(0u, &h_sel, &h_wt, nb_tok, k, d_x.data(), d_blk.data(), nb_stride,
                            (uint32_t)hidden, (uint32_t)inter, 0.0f, comp_ptrs.data(), &handled,
                            routes.data());
    assert(taken == devs.size() * nb_tok * k);
    assert(handled == 1u);
    assert(sp.device_dispatch(0u));
    assert(sp.device_dispatch(1u));
    for (size_t d = 0; d < devs.size(); ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipStreamSynchronize(comp_st[d]) == hipSuccess);
      assert(hipGetLastError() == hipSuccess);
      (void)hipFree(const_cast<float*>(d_x[d]));
      (void)hipFree(d_blk[d]);
      (void)hipFree(d_sel[d]);
      (void)hipFree(d_wt[d]);
      (void)hipStreamDestroy(comp_st[d]);
    }
  }

  rd.close();
  std::printf("PASS: check_static_placement_no_host_pool (DSpark plc_at + device_dispatch)\n");
  return 0;
}

int check_vram_loan_expanded_isolation() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  ::setenv("AFF_VRAM_LOAN", "1", 1);

  const uint32_t n_embd = 5120u, n_hc = 4u, n_head = 64u, width = 512u;
  const uint32_t max_mid = 8192u, vocab = 129280u, idx_topk = 64u;
  const uint32_t qr_dim = 1536u, n_rot = 64u, n_groups = 8u, rank_out = 512u, shexp_inter = 2048u;

  bool has_ba8_narrow = false;
  uint64_t loan_sum_4k = 0;

  // 1. Check V4.1 geometry loan ranges + external arena disjointness for nb=4096 and nb=8192.
  for (uint32_t cap : {4096u, 8192u}) {
    aff::DenseGpu dg;
    std::string err;
    assert(dg.init(max_mid, n_embd, &err, 1u));
    assert(dg.hc_init(n_embd, n_hc, &err));
    uint32_t comp_rows[2] = {16u, 16u};
    assert(dg.attn_init(2u, 64u, width, n_head, n_head, comp_rows, aff::KvDtype::FP8R,
                        aff::kIdxDim, 16u, &err));
    assert(dg.batch_init(cap, n_embd, n_hc, n_head, width, max_mid, vocab, idx_topk, &err));
    const uint32_t ratios[2] = {1u, 1u};
    const uint8_t key_layers[2] = {1u, 0u};
    assert(dg.reserve_runtime(2u, ratios, width, aff::kIdxDim, n_head, &err, key_layers));

    void *bydn = nullptr, *ba8 = nullptr, *ba8_narrow = nullptr;
    size_t bydn_b = 0, ba8_b = 0, ba8_narrow_b = 0;
    has_ba8_narrow = query_moe_ext_arenas_impl(dg, 0u, &bydn, &bydn_b, &ba8, &ba8_b, &ba8_narrow,
                                               &ba8_narrow_b, 0);
    assert(bydn != nullptr && bydn_b > 0u);
    assert(ba8 != nullptr && ba8_b > 0u);

    std::vector<aff::DenseGpu::VramLoanRange> ranges;
    dg.vram_loan_ranges(0u, &ranges);
    assert(!ranges.empty());

    uint64_t total_loan = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
      assert(ranges[i].ptr != nullptr && ranges[i].bytes > 0u);
      assert((reinterpret_cast<uintptr_t>(ranges[i].ptr) & 255u) == 0u);
      total_loan += ranges[i].bytes;
      const uintptr_t ia = reinterpret_cast<uintptr_t>(ranges[i].ptr);
      const uintptr_t ib = ia + ranges[i].bytes;
      for (size_t j = i + 1u; j < ranges.size(); ++j) {
        const uintptr_t ja = reinterpret_cast<uintptr_t>(ranges[j].ptr);
        const uintptr_t jb = ja + ranges[j].bytes;
        assert(!(ia < jb && ib > ja));
      }
    }

    if (has_ba8_narrow) {
      assert(ba8_narrow != nullptr && ba8_narrow_b > 0u && ba8_narrow_b <= (4u << 20));
      const uintptr_t narrow_a = reinterpret_cast<uintptr_t>(ba8_narrow);
      const uintptr_t narrow_e = narrow_a + ba8_narrow_b;
      const uintptr_t bydn_a = reinterpret_cast<uintptr_t>(bydn);
      const uintptr_t bydn_e = bydn_a + std::min<size_t>(bydn_b, 8u << 20);
      for (const auto& lr : ranges) {
        const uintptr_t la = reinterpret_cast<uintptr_t>(lr.ptr);
        const uintptr_t lb = la + lr.bytes;
        assert(!(narrow_a < lb && narrow_e > la));
        assert(!(bydn_a < lb && bydn_e > la));
      }
      // Expanded ranges must include b_y tail alongside b_hc, b_norm, b_block, b_q, b_qtm (>= 6).
      assert(ranges.size() >= 6u);
      if (cap == 4096u) {
        loan_sum_4k = total_loan;
        // Conservative upper bound for legacy kGuard=64 MiB at nb=4096 (<= 768 MiB w/ hc_inplace,
        // <= 864 MiB otherwise); expanded narrow guards recover >= 240 MiB/card additional.
        const uint64_t old_kguard_bound = (ranges.size() >= 7u) ? (864ull << 20) : (768ull << 20);
        assert(loan_sum_4k >= old_kguard_bound + (240ull << 20));
      }
    } else if (cap == 4096u) {
      loan_sum_4k = total_loan;
    }

    // Check StaticPlacement narrow exclusion contract accepts these ranges without error.
    aff::StaticPlacement sp_chk;
    sp_chk.set_ext_batch_arenas(0u, bydn, bydn_b, ba8, ba8_b);
    sp_chk.set_ext_ba8_narrow(0u, ba8_narrow, ba8_narrow_b);
  }

  // 2. Poison loaned ranges and run full narrow decode pipeline on tp=1 (and tp=2 if 2+ GPUs).
  std::vector<uint16_t> w_fn((n_hc * 2u + n_hc * n_hc) * (n_embd * n_hc), f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_qa((size_t)qr_dim * n_embd, f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_qb((size_t)n_head * width * qr_dim, f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_kv((size_t)width * n_embd, f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_woa((size_t)n_groups * rank_out * ((n_head / n_groups) * width),
                              f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_wob((size_t)n_embd * (n_groups * rank_out), f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_sg((size_t)shexp_inter * n_embd, f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_su((size_t)shexp_inter * n_embd, f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_sd((size_t)n_embd * shexp_inter, f32_to_bf16_cpu(0.01f));
  std::vector<uint16_t> w_out((size_t)vocab * n_embd, f32_to_bf16_cpu(0.005f));

  std::vector<float> v_sv(n_hc * 2u + n_hc * n_hc, 0.0f);
  std::vector<float> v_bv(n_hc * 2u + n_hc * n_hc, 0.0f);
  for (uint32_t i = 0; i < n_hc; ++i) {
    v_bv[i] = 1.0f;
    v_bv[n_hc + i] = 0.25f;
    v_bv[2u * n_hc + i * n_hc + i] = 1.0f;
  }
  std::vector<float> v_nw(n_embd, 1.0f);
  std::vector<float> v_qn(qr_dim, 1.0f);
  std::vector<float> v_kvn(width, 1.0f);

  std::vector<uint32_t> tp_modes = {1u};
  if (devs.size() >= 2) tp_modes.push_back(2u);

  for (uint32_t tp : tp_modes) {
    aff::DenseGpu dg;
    std::string err;
    assert(dg.init(max_mid, n_embd, &err, tp));
    assert(dg.hc_init(n_embd, n_hc, &err));
    uint32_t comp_rows[2] = {16u, 16u};
    assert(dg.attn_init(2u, 64u, width, n_head, n_head, comp_rows, aff::KvDtype::FP8R,
                        aff::kIdxDim, 16u, &err));
    assert(dg.batch_init(4096u, n_embd, n_hc, n_head, width, max_mid, vocab, idx_topk, &err));
    const uint32_t ratios[2] = {1u, 1u};
    const uint8_t key_layers[2] = {1u, 0u};
    assert(dg.reserve_runtime(2u, ratios, width, aff::kIdxDim, n_head, &err, key_layers));

    const auto dops = dg.ops();
    const auto bops = dg.batch_ops();
    const int32_t h_fn = dops.reg(dops.ctx, "blk.0.hc_fn", w_fn.data(), nullptr, aff::AFF_BF16,
                                  n_hc * 2u + n_hc * n_hc, n_embd * n_hc);
    const int32_t h_sv = dops.reg_vec(dops.ctx, v_sv.data(), v_sv.size());
    const int32_t h_bv = dops.reg_vec(dops.ctx, v_bv.data(), v_bv.size());
    const int32_t h_nw = dops.reg_vec(dops.ctx, v_nw.data(), v_nw.size());
    const int32_t h_qa = dops.reg(dops.ctx, "blk.0.attn_q_a", w_qa.data(), nullptr, aff::AFF_BF16,
                                  qr_dim, n_embd);
    const int32_t h_qb = dops.reg(dops.ctx, "blk.0.attn_q_b", w_qb.data(), nullptr, aff::AFF_BF16,
                                  n_head * width, qr_dim);
    const int32_t h_qn = dops.reg_vec(dops.ctx, v_qn.data(), v_qn.size());
    const int32_t h_kv =
        dops.reg(dops.ctx, "blk.0.attn_kv", w_kv.data(), nullptr, aff::AFF_BF16, width, n_embd);
    const int32_t h_kvn = dops.reg_vec(dops.ctx, v_kvn.data(), v_kvn.size());
    const int32_t h_woa =
        dops.reg(dops.ctx, "blk.0.attn_out_a", w_woa.data(), nullptr, aff::AFF_BF16,
                 (uint64_t)n_groups * rank_out, (uint64_t)(n_head / n_groups) * width);
    const int32_t h_wob = dops.reg(dops.ctx, "blk.0.attn_out_b", w_wob.data(), nullptr,
                                   aff::AFF_BF16, n_embd, (uint64_t)n_groups * rank_out);
    const int32_t h_sg = dops.reg(dops.ctx, "blk.0.shexp_gate", w_sg.data(), nullptr, aff::AFF_BF16,
                                  shexp_inter, n_embd);
    const int32_t h_su = dops.reg(dops.ctx, "blk.0.shexp_up", w_su.data(), nullptr, aff::AFF_BF16,
                                  shexp_inter, n_embd);
    const int32_t h_sd = dops.reg(dops.ctx, "blk.0.shexp_down", w_sd.data(), nullptr, aff::AFF_BF16,
                                  n_embd, shexp_inter);
    const int32_t h_out =
        dops.reg(dops.ctx, "output", w_out.data(), nullptr, aff::AFF_BF16, vocab, n_embd);
    assert(h_fn >= 0 && h_sv >= 0 && h_bv >= 0 && h_nw >= 0 && h_qa >= 0 && h_qb >= 0 &&
           h_qn >= 0 && h_kv >= 0 && h_kvn >= 0 && h_woa >= 0 && h_wob >= 0 && h_sg >= 0 &&
           h_su >= 0 && h_sd >= 0 && h_out >= 0);

    // Poison every loaned range on every active rank with a distinct byte canary.
    std::vector<std::vector<aff::DenseGpu::VramLoanRange>> rank_ranges(dg.ranks());
    constexpr uint8_t kPoisonByte = 0xA5u;
    for (size_t r = 0; r < dg.ranks(); ++r) {
      dg.vram_loan_ranges(r, &rank_ranges[r]);
      assert(!rank_ranges[r].empty());
      assert(hipSetDevice(devs[r]) == hipSuccess);
      for (const auto& lr : rank_ranges[r]) {
        assert(hipMemset(lr.ptr, kPoisonByte, lr.bytes) == hipSuccess);
      }
      assert(hipDeviceSynchronize() == hipSuccess);
    }

    struct CbState { int pre = 0, post = 0; } cbs{};
    dg.set_prefill_reclaim_cb(
        [](void* ctx) { ++static_cast<CbState*>(ctx)->pre; },
        [](void* ctx) { ++static_cast<CbState*>(ctx)->post; }, &cbs);

    // Narrow decode pass (nb <= 16).
    const uint32_t n_dec = 5u;
    std::vector<float> emb_dec((size_t)n_dec * n_embd, 0.1f);
    assert(bops.begin(bops.ctx, n_dec, 0u, emb_dec.data(), n_embd, n_hc));
    assert(cbs.pre == 0 && cbs.post == 1);

    const aff::RopeDerived rope{1.0f, 1.0f, 1.0f, 0.0f, 0.0f};
    assert(bops.hc_pre(bops.ctx, h_fn, h_sv, h_bv, h_nw, n_embd, n_hc, 1u, 1e-6f, 1e-6f, nullptr));
    assert(bops.attn_qkv(bops.ctx, h_qa, h_qb, h_qn, h_kv, h_kvn, n_embd, qr_dim, n_head, width,
                         n_rot, rope, 1e-6f, nullptr, false));
    assert(bops.kv_commit(bops.ctx, 0u, 0u, n_dec, 0u, width, n_rot));
    std::vector<uint32_t> n_comp(n_dec, 1u);
    assert(bops.attend(bops.ctx, 0u, 0u, n_dec, 0u, nullptr, 0u, n_comp.data(),
                       1.0f / std::sqrt((float)width), 0u));
    assert(bops.attn_out(bops.ctx, h_woa, h_wob, n_head, width, n_rot, rope, n_groups, rank_out,
                         n_embd));
    assert(bops.hc_post(bops.ctx, true, n_embd, n_hc));

    assert(bops.hc_pre(bops.ctx, h_fn, h_sv, h_bv, h_nw, n_embd, n_hc, 1u, 1e-6f, 1e-6f, nullptr));
    assert(bops.shexp(bops.ctx, h_sg, h_su, h_sd, n_embd, shexp_inter, 0.0f));
    assert(bops.hc_post(bops.ctx, true, n_embd, n_hc));

    std::vector<float> x_head((size_t)n_dec * n_embd, 0.1f);
    std::vector<uint32_t> ids(n_dec, 0u);
    assert(bops.head(bops.ctx, h_out, vocab, n_embd, n_dec, x_head.data(), ids.data()));
    dg.sync_devices();
    assert(hipGetLastError() == hipSuccess);
    assert(cbs.pre == 0);

    // Check every loaned byte across every rank remained untouched.
    std::vector<uint8_t> check_buf;
    for (size_t r = 0; r < dg.ranks(); ++r) {
      assert(hipSetDevice(devs[r]) == hipSuccess);
      for (const auto& lr : rank_ranges[r]) {
        check_buf.resize(lr.bytes);
        assert(hipMemcpy(check_buf.data(), lr.ptr, lr.bytes, hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t bi = 0; bi < lr.bytes; ++bi) {
          if (check_buf[bi] != kPoisonByte) {
            std::fprintf(stderr,
                         "FAIL: vram_loan canary corrupted on tp=%u rank=%zu ptr=%p off=%zu got=0x%02x\n",
                         tp, r, lr.ptr, bi, check_buf[bi]);
            return 1;
          }
        }
      }
    }

    // Trigger wide prefill (nb > 16) -> reclaim callback must fire BEFORE writes.
    std::vector<float> emb_wide((size_t)64u * n_embd, 0.1f);
    assert(bops.begin(bops.ctx, 64u, n_dec, emb_wide.data(), n_embd, n_hc));
    assert(cbs.pre == 1);
    dg.sync_devices();
    assert(hipGetLastError() == hipSuccess);
  }

  ::unsetenv("AFF_VRAM_LOAN");
  std::printf("PASS: check_vram_loan_expanded_isolation (ba8_narrow=%s, loan_4k=%.1f MiB, tp=1%s)\n",
              has_ba8_narrow ? "present" : "pre-merge-skip", (double)loan_sum_4k / 1048576.0,
              devs.size() >= 2 ? "+tp=2" : "");
  return 0;
}

int check_router_topk_v2_prefill_parity() {
  struct Case {
    uint32_t ne;
    uint32_t nb;
    uint32_t live;
    uint32_t k;
    float res_bias;
  };
  const Case cases[] = {
      {256u, 1u, 1u, 6u, 0.0f},
      {256u, 5u, 5u, 6u, 0.25f},
      {256u, 32u, 29u, 6u, 0.0f},
      {384u, 64u, 64u, 8u, 0.25f},
      {256u, 4096u, 4093u, 6u, 0.0f},
      {384u, 8192u, 8192u, 8u, 0.25f},
  };
  const char* prev_v2 = std::getenv("AFF_ROUTER_TOPK_V2");
  const bool had_v2 = (prev_v2 != nullptr);
  const std::string saved_v2 = prev_v2 ? prev_v2 : "";

  for (const Case& c : cases) {
    std::vector<float> logits((size_t)c.ne * c.nb);
    std::vector<float> bias(c.ne);
    std::vector<uint8_t> res(c.ne);
    uint32_t rng = 0x9e3779b9u ^ c.nb ^ (c.ne << 8);
    for (uint32_t e = 0; e < c.ne; ++e) {
      rng = rng * 1664525u + 1013904223u;
      bias[e] = ((float)(int32_t)(rng >> 16) / 32768.0f - 1.0f) * 0.25f;
      res[e] = (e % 7u == 0u) ? 2u : ((e % 3u == 0u) ? 1u : 0u);
    }
    for (size_t i = 0; i < logits.size(); ++i) {
      rng = rng * 1664525u + 1013904223u;
      logits[i] = ((float)(int32_t)(rng >> 16) / 32768.0f - 1.0f) * 4.0f;
    }
    if (c.live > 0u && c.ne > 20u) {
      logits[(size_t)12u * c.nb + 0u] = 25.0f;
      logits[(size_t)19u * c.nb + (c.live - 1u)] = -0.0f;
    }

    float *d_log = nullptr, *d_bias = nullptr, *d_wt0 = nullptr, *d_wt1 = nullptr;
    uint8_t* d_res = nullptr;
    uint32_t *d_sel0 = nullptr, *d_sel1 = nullptr, *d_ns0 = nullptr, *d_ns1 = nullptr;
    assert(hipMalloc(&d_log, logits.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_bias, bias.size() * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_res, res.size()) == hipSuccess);
    assert(hipMalloc(&d_sel0, (size_t)c.live * c.k * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_sel1, (size_t)c.live * c.k * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_wt0, (size_t)c.live * c.k * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_wt1, (size_t)c.live * c.k * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_ns0, c.live * sizeof(uint32_t)) == hipSuccess);
    assert(hipMalloc(&d_ns1, c.live * sizeof(uint32_t)) == hipSuccess);
    assert(hipMemcpy(d_log, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMemcpy(d_res, res.data(), res.size(), hipMemcpyHostToDevice) == hipSuccess);

    ::setenv("AFF_ROUTER_TOPK_V2", "0", 1);
    aff::router_topk_hip(d_log, d_bias, c.res_bias > 0.0f ? d_res : nullptr, d_sel0, d_wt0, d_ns0,
                         c.ne, c.nb, c.live, c.k, 1, 2.5f, nullptr, c.res_bias);
    ::setenv("AFF_ROUTER_TOPK_V2", "1", 1);
    aff::router_topk_hip(d_log, d_bias, c.res_bias > 0.0f ? d_res : nullptr, d_sel1, d_wt1, d_ns1,
                         c.ne, c.nb, c.live, c.k, 1, 2.5f, nullptr, c.res_bias);
    assert(hipDeviceSynchronize() == hipSuccess);

    std::vector<uint32_t> s0((size_t)c.live * c.k), s1((size_t)c.live * c.k), ns0(c.live),
        ns1(c.live);
    std::vector<float> w0((size_t)c.live * c.k), w1((size_t)c.live * c.k);
    assert(hipMemcpy(s0.data(), d_sel0, s0.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipMemcpy(s1.data(), d_sel1, s1.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipMemcpy(w0.data(), d_wt0, w0.size() * sizeof(float), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipMemcpy(w1.data(), d_wt1, w1.size() * sizeof(float), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipMemcpy(ns0.data(), d_ns0, ns0.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) ==
           hipSuccess);
    assert(hipMemcpy(ns1.data(), d_ns1, ns1.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) ==
           hipSuccess);

    for (void* p : {(void*)d_log, (void*)d_bias, (void*)d_res, (void*)d_sel0, (void*)d_sel1,
                    (void*)d_wt0, (void*)d_wt1, (void*)d_ns0, (void*)d_ns1})
      (void)hipFree(p);

    assert(ns0 == ns1);
    for (uint32_t b = 0; b < c.live; ++b) {
      for (uint32_t i = 0; i < ns0[b]; ++i) {
        const size_t idx = (size_t)b * c.k + i;
        assert(s0[idx] == s1[idx]);
        assert(std::memcmp(&w0[idx], &w1[idx], sizeof(float)) == 0);
      }
    }
  }
  if (had_v2) ::setenv("AFF_ROUTER_TOPK_V2", saved_v2.c_str(), 1);
  else ::unsetenv("AFF_ROUTER_TOPK_V2");

  std::printf("PASS: check_router_topk_v2_prefill_parity (nb=1,5,32,64,4096,8192 bitwise)\n");
  return 0;
}

int check_tp_ar_fp8_hc_expand_nb8192_parity() {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    std::printf("SKIP: check_tp_ar_fp8_hc_expand_nb8192_parity (need 2+ GPUs)\n");
    return 0;
  }
  const char* prev_mode = std::getenv("AFF_TP_AR_MODE");
  const std::string saved_mode = prev_mode ? prev_mode : "";
  const char* prev_cache = std::getenv("AFF_TP_AR_STAGED_CACHE");
  const std::string saved_cache = prev_cache ? prev_cache : "";
  auto restore_env = [&]() {
    if (prev_mode) ::setenv("AFF_TP_AR_MODE", saved_mode.c_str(), 1);
    else           ::unsetenv("AFF_TP_AR_MODE");
    if (prev_cache) ::setenv("AFF_TP_AR_STAGED_CACHE", saved_cache.c_str(), 1);
    else            ::unsetenv("AFF_TP_AR_STAGED_CACHE");
  };
  ::setenv("AFF_TP_AR_MODE", "fp8", 1);

  constexpr uint32_t nb = 8192u, n_embd = 5120u, n_hc = 4u;
  constexpr size_t blk_elems = (size_t)n_embd * nb;
  constexpr size_t hc_elems = (size_t)n_hc * n_embd * nb;
  constexpr size_t post_elems = (size_t)n_hc * nb;
  constexpr size_t comb_elems = (size_t)n_hc * n_hc * nb;

  aff::TpContext tp{};
  std::string err;
  int dev_ids[2] = {devs[0], devs[1]};
  assert(aff::tp_init(&tp, blk_elems, &err, nullptr, 2, dev_ids));

  std::vector<float> h_blk0(blk_elems), h_blk1(blk_elems);
  for (size_t i = 0; i < blk_elems; ++i) {
    h_blk0[i] = 0.25f * std::sin((float)(i % 997u) * 0.031f);
    h_blk1[i] = 0.25f * std::cos((float)(i % 991u) * 0.029f);
  }
  std::vector<uint16_t> h_hc0(hc_elems), h_hc1(hc_elems);
  for (size_t i = 0; i < hc_elems; ++i) {
    h_hc0[i] = f32_to_bf16_cpu(0.5f * std::sin((float)(i % 389u) * 0.017f));
    h_hc1[i] = f32_to_bf16_cpu(0.5f * std::cos((float)(i % 397u) * 0.019f));
  }
  std::vector<float> h_post0(post_elems), h_post1(post_elems);
  for (size_t i = 0; i < post_elems; ++i) {
    h_post0[i] = 0.7f + 0.1f * std::sin((float)(i % 131u));
    h_post1[i] = 0.7f + 0.1f * std::sin((float)(i % 131u));
  }
  std::vector<float> h_comb0(comb_elems), h_comb1(comb_elems);
  for (size_t i = 0; i < comb_elems; ++i) {
    const float v = ((i / nb) / n_hc == (i / nb) % n_hc) ? 0.9f : 0.02f;
    h_comb0[i] = v;
    h_comb1[i] = v;
  }

  uint16_t* d_out[aff::kTpMaxRanks]{};
  float* d_blk[aff::kTpMaxRanks]{};
  const uint16_t* d_hc[aff::kTpMaxRanks]{};
  const float* d_post[aff::kTpMaxRanks]{};
  const float* d_comb[aff::kTpMaxRanks]{};
  uint16_t* d_hc_rw[2]{};
  float* d_post_rw[2]{};
  float* d_comb_rw[2]{};

  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(devs[r]) == hipSuccess);
    assert(hipMalloc(&d_out[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_blk[r], blk_elems * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_hc_rw[r], hc_elems * sizeof(uint16_t)) == hipSuccess);
    assert(hipMalloc(&d_post_rw[r], post_elems * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_comb_rw[r], comb_elems * sizeof(float)) == hipSuccess);
    assert(hipMemcpy(d_hc_rw[r], r == 0 ? h_hc0.data() : h_hc1.data(),
                     hc_elems * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_post_rw[r], r == 0 ? h_post0.data() : h_post1.data(),
                     post_elems * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_comb_rw[r], r == 0 ? h_comb0.data() : h_comb1.data(),
                     comb_elems * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    d_hc[r] = d_hc_rw[r];
    d_post[r] = d_post_rw[r];
    d_comb[r] = d_comb_rw[r];
  }

  auto run_mode = [&](const char* staged_val, std::vector<uint16_t>& o0,
                      std::vector<uint16_t>& o1) {
    for (int r = 0; r < 2; ++r) {
      assert(hipSetDevice(devs[r]) == hipSuccess);
      assert(hipMemcpy(d_blk[r], r == 0 ? h_blk0.data() : h_blk1.data(),
                       blk_elems * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
      assert(hipMemset(d_out[r], 0, hc_elems * sizeof(uint16_t)) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }
    ::setenv("AFF_TP_AR_STAGED_CACHE", staged_val, 1);
    assert(aff::tp_ar_fp8_batch_hc_expand(tp, d_out, d_blk, d_hc, d_post, d_comb, n_embd, n_hc, nb,
                                          true, 1));
    aff::tp_sync(tp);
    aff::tp_check(tp);
    o0.resize(hc_elems);
    o1.resize(hc_elems);
    std::vector<float> zblk(nb, 1.0f);
    for (int r = 0; r < 2; ++r) {
      assert(hipSetDevice(devs[r]) == hipSuccess);
      assert(hipMemcpy(r == 0 ? o0.data() : o1.data(), d_out[r], hc_elems * sizeof(uint16_t),
                       hipMemcpyDeviceToHost) == hipSuccess);
      assert(hipMemcpy(zblk.data(), d_blk[r], nb * sizeof(float), hipMemcpyDeviceToHost) ==
             hipSuccess);
      for (float v : zblk) assert(v == 0.0f);
    }
  };

  std::vector<uint16_t> out0_ref, out1_ref, out0_opt, out1_opt;
  run_mode("0", out0_ref, out1_ref);
  run_mode("1", out0_opt, out1_opt);

  assert(std::memcmp(out0_ref.data(), out0_opt.data(), hc_elems * sizeof(uint16_t)) == 0);
  assert(std::memcmp(out1_ref.data(), out1_opt.data(), hc_elems * sizeof(uint16_t)) == 0);

  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(devs[r]) == hipSuccess);
    (void)hipFree(d_out[r]);
    (void)hipFree(d_blk[r]);
    (void)hipFree(d_hc_rw[r]);
    (void)hipFree(d_post_rw[r]);
    (void)hipFree(d_comb_rw[r]);
  }
  aff::tp_free(&tp);
  restore_env();
  std::printf("PASS: check_tp_ar_fp8_hc_expand_nb8192_parity (max_diff=0.0f, bitwise)\n");
  return 0;
}

int check_indexer_q_tp_split_parity() {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    std::printf("SKIP: check_indexer_q_tp_split_parity (need 2+ GPUs)\n");
    return 0;
  }
  const char* prev_split = std::getenv("AFF_IDX_TP_SPLIT");
  const std::string saved_split = prev_split ? prev_split : "";
  auto restore_env = [&]() {
    if (prev_split) ::setenv("AFF_IDX_TP_SPLIT", saved_split.c_str(), 1);
    else            ::unsetenv("AFF_IDX_TP_SPLIT");
  };

  const uint32_t tp = 2u;
  const uint32_t n_embd = 512u, n_hc = 4u, n_head = 32u, width = 512u, n_rot = 64u;
  const uint32_t qr_dim = 256u, rank_wo = 128u, idx_head = 32u, idx_dim = aff::kIdxDim;
  const uint32_t topk = 64u, vocab = 256u, max_mid = 4096u, cap = 256u;
  const uint32_t seed_n = 128u, test_n = 197u;

  auto run_pass = [&](const char* split_val, std::vector<float>& hc_out) {
    ::setenv("AFF_IDX_TP_SPLIT", split_val, 1);
    aff::DenseGpu dg;
    std::string err;
    assert(dg.init(max_mid, n_embd, &err, tp));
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
    const uint32_t kv_owner[1] = {0u};
    const uint32_t idx_owner[1] = {0u};
    dops.set_kv_owner(dops.ctx, kv_owner, 1u);
    dops.set_idx_owner(dops.ctx, idx_owner, 1u);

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
      for (size_t i = 0; i < w.size(); ++i) {
        w[i] = f32_to_bf16_cpu(amp * std::sin((float)((i % 211u) + 1u) * 0.13f));
      }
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
    std::vector<float> v_nw(n_embd, 1.0f), v_qn(qr_dim, 1.0f), v_kn(width, 1.0f);
    std::vector<float> v_ikn(idx_dim, 1.0f);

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

    aff::RopeDerived rope{};
    rope.freq_scale = 1.0f;
    rope.theta_scale = 1.0f;
    rope.ext_factor = 0.0f;
    rope.lo = 0.0f;
    rope.hi = 1.0f;

    auto run_chunk = [&](uint32_t n_tok, uint32_t pos0, uint32_t n_keys,
                         const std::vector<uint32_t>& n_comp_v) {
      std::vector<float> emb((size_t)n_tok * n_embd);
      for (size_t i = 0; i < emb.size(); ++i)
        emb[i] = 0.2f * std::sin((float)((i + pos0 * 17u) % 313u) * 0.07f);
      assert(bops.begin(bops.ctx, n_tok, pos0, emb.data(), n_embd, n_hc));
      assert(bops.hc_pre(bops.ctx, h_fn, h_sv, h_bv, h_nw, n_embd, n_hc, 2u, 1e-6f, 1e-6f,
                         nullptr));
      assert(bops.attn_qkv(bops.ctx, h_qa, h_qb, h_qn, h_kv, h_kn, n_embd, qr_dim, n_head, width,
                           n_rot, rope, 1e-6f, nullptr, true));
      std::vector<float> ape((size_t)n_tok * width, 0.01f);
      std::vector<float> v_cnorm(width, 1.0f);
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

    std::vector<uint32_t> empty_nc;
    run_chunk(seed_n, 0u, 0u, empty_nc);
    std::vector<uint32_t> n_comp(test_n);
    for (uint32_t t = 0; t < test_n; ++t) n_comp[t] = seed_n + t + 1u;
    run_chunk(test_n, seed_n, seed_n + test_n, n_comp);

    hc_out.resize((size_t)test_n * n_hc * n_embd);
    for (uint32_t t = 0; t < test_n; ++t) {
      assert(bops.hc_read(bops.ctx, t, hc_out.data() + (size_t)t * n_hc * n_embd, n_embd, n_hc));
    }
  };

  std::vector<float> hc_ref, hc_split;
  run_pass("0", hc_ref);
  run_pass("1", hc_split);

  float max_diff = 0.0f;
  for (size_t i = 0; i < hc_ref.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(hc_ref[i] - hc_split[i]));
  }
  assert(max_diff == 0.0f);

  restore_env();
  std::printf("PASS: check_indexer_q_tp_split_parity (n=%u, max_diff=%.6f)\n", test_n, max_diff);
  return 0;
}

int check_tp_ar_fp8_staged_inplace_nb8192_parity() {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    std::printf("SKIP: check_tp_ar_fp8_staged_inplace_nb8192_parity (need 2+ GPUs)\n");
    return 0;
  }
  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return {v != nullptr, v ? std::string(v) : std::string()};
  };
  const auto prev_mode = save_env("AFF_TP_AR_MODE");
  const auto prev_staged = save_env("AFF_TP_AR_STAGED");
  const auto prev_cache = save_env("AFF_TP_AR_STAGED_CACHE");
  const auto prev_stages = save_env("AFF_TP_AR_STAGES");
  auto restore_env = [&]() {
    auto put = [](const char* k, const std::pair<bool, std::string>& s) {
      if (s.first) ::setenv(k, s.second.c_str(), 1);
      else ::unsetenv(k);
    };
    put("AFF_TP_AR_MODE", prev_mode);
    put("AFF_TP_AR_STAGED", prev_staged);
    put("AFF_TP_AR_STAGED_CACHE", prev_cache);
    put("AFF_TP_AR_STAGES", prev_stages);
  };
  ::setenv("AFF_TP_AR_MODE", "fp8", 1);
  ::setenv("AFF_TP_AR_STAGED", "1", 1);
  ::setenv("AFF_TP_AR_STAGED_CACHE", "1", 1);
  ::setenv("AFF_TP_AR_STAGES", "8", 1);

  constexpr uint32_t nb = 8192u, n_embd = 5120u;
  constexpr size_t n = (size_t)nb * n_embd;

  aff::TpContext tp{};
  std::string err;
  int dev_ids[2] = {devs[0], devs[1]};
  assert(aff::tp_init(&tp, n, &err, nullptr, 2, dev_ids));

  std::vector<float> h_in0(n), h_in1(n);
  for (size_t i = 0; i < n; ++i) {
    h_in0[i] = 0.25f * std::sin((float)(i % 997u) * 0.031f);
    h_in1[i] = 0.25f * std::cos((float)(i % 991u) * 0.029f);
  }

  float* d_in[aff::kTpMaxRanks]{};
  float* d_out_oop[aff::kTpMaxRanks]{};
  float* d_buf_inp[aff::kTpMaxRanks]{};
  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(devs[r]) == hipSuccess);
    assert(hipMalloc(&d_in[r], n * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_out_oop[r], n * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_buf_inp[r], n * sizeof(float)) == hipSuccess);
    const float* src = (r == 0) ? h_in0.data() : h_in1.data();
    assert(hipMemcpy(d_in[r], src, n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemset(d_out_oop[r], 0, n * sizeof(float)) == hipSuccess);
    assert(hipMemcpy(d_buf_inp[r], src, n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipDeviceSynchronize() == hipSuccess);
  }

  aff::tp_all_reduce(tp, d_in, d_out_oop, n, aff::TpReduce::Fp8);
  aff::tp_sync(tp);
  aff::tp_check(tp);

  aff::tp_all_reduce(tp, d_buf_inp, d_buf_inp, n, aff::TpReduce::Fp8);
  aff::tp_sync(tp);
  aff::tp_check(tp);

  std::vector<float> h_oop0(n), h_oop1(n), h_inp0(n), h_inp1(n);
  for (int r = 0; r < 2; ++r) {
    assert(hipSetDevice(devs[r]) == hipSuccess);
    assert(hipMemcpy(r == 0 ? h_oop0.data() : h_oop1.data(), d_out_oop[r], n * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(r == 0 ? h_inp0.data() : h_inp1.data(), d_buf_inp[r], n * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    (void)hipFree(d_in[r]);
    (void)hipFree(d_out_oop[r]);
    (void)hipFree(d_buf_inp[r]);
  }
  aff::tp_free(&tp);
  restore_env();

  float max_diff = 0.0f;
  bool any_nonzero = false;
  for (size_t i = 0; i < n; ++i) {
    assert(std::isfinite(h_oop0[i]) && std::isfinite(h_inp0[i]));
    assert(std::isfinite(h_oop1[i]) && std::isfinite(h_inp1[i]));
    if (h_oop0[i] != 0.0f) any_nonzero = true;
    max_diff = std::max(max_diff, std::fabs(h_oop0[i] - h_inp0[i]));
    max_diff = std::max(max_diff, std::fabs(h_oop1[i] - h_inp1[i]));
  }
  assert(any_nonzero);
  assert(max_diff == 0.0f);
  assert(std::memcmp(h_oop0.data(), h_inp0.data(), n * sizeof(float)) == 0);
  assert(std::memcmp(h_oop1.data(), h_inp1.data(), n * sizeof(float)) == 0);
  assert(std::memcmp(h_inp0.data(), h_inp1.data(), n * sizeof(float)) == 0);

  std::printf("PASS: check_tp_ar_fp8_staged_inplace_nb8192_parity (nb=%u, n_embd=%u, max_diff=0.0f, bitwise)\n",
              nb, n_embd);
  return 0;
}

int check_khalf_tr_dpp_parity() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());
  assert(hipSetDevice(devs[0]) == hipSuccess);

  auto bf16_to_f32 = [](uint16_t h) -> float {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  auto e4m3_to_f32 = [](uint8_t b) -> float {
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
  };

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

  // Force BUF_V2=false so kHalfTR executes the dpp_xor_lane<1u> exchange path.
  ::setenv("AFF_EXPERT_DECODE_V2", "0", 1);
  ::setenv("AFF_GFX12_CACHE_HINTS", "0", 1);
  aff::expert_set_plane_layout_colgroup(true);
  aff::expert_set_wire_format(6u);  // kFmtQuad2S
  aff::expert_set_recon_tiles(0u);

  const uint32_t rows = 128u, cols = 512u, sc_cols = cols / 128u;
  const float wscale = 0.75f;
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
              e4m3_to_f32((uint8_t)((q >> (8u * p)) & 0xFFu));
        }
      }
    }
  }

  uint8_t *d_codes = nullptr, *d_fields = nullptr, *d_x8 = nullptr;
  uint16_t* d_rscales = nullptr;
  uint32_t* d_tok = nullptr;
  float *d_xs = nullptr, *d_cb = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
  aff::ExpertTile* d_tiles = nullptr;
  assert(hipMalloc(&d_codes, code_bytes) == hipSuccess);
  assert(hipMalloc(&d_fields, field_bytes) == hipSuccess);
  assert(hipMalloc(&d_rscales, rows * sizeof(uint16_t)) == hipSuccess);
  assert(hipMalloc(&d_x8, h_x8.size()) == hipSuccess);
  assert(hipMalloc(&d_xs, h_xs.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_cb, h_cb.size() * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_tok, 128u * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc(&d_y0, (size_t)rows * 256u * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_y1, (size_t)rows * 256u * sizeof(float)) == hipSuccess);
  assert(hipMalloc(&d_tiles, 2u * sizeof(aff::ExpertTile)) == hipSuccess);

  assert(hipMemcpy(d_codes, tr_codes.data(), code_bytes, hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_fields, tr_fields.data(), field_bytes, hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_rscales, h_rscales.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_x8, h_x8.data(), h_x8.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), hipMemcpyHostToDevice) ==
         hipSuccess);
  assert(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(uint32_t), hipMemcpyHostToDevice) ==
         hipSuccess);

  float worst_ref_err = 0.0f;
  for (uint32_t nt : {1u, 128u}) {
    std::vector<uint32_t> h_tok(nt);
    for (uint32_t t = 0; t < nt; ++t) h_tok[t] = (t * 7u + 13u) % max_chunk_tok;
    assert(hipMemcpy(d_tok, h_tok.data(), nt * sizeof(uint32_t), hipMemcpyHostToDevice) ==
           hipSuccess);

    const uint32_t ld = 2u * nt;
    std::vector<aff::ExpertTile> h_tiles(2);
    for (uint32_t ti = 0; ti < 2u; ++ti) {
      h_tiles[ti].data = d_codes;
      h_tiles[ti].fields = d_fields;
      h_tiles[ti].rscales = d_rscales;
      h_tiles[ti].tok = (ti == 0u) ? d_tok : nullptr;
      h_tiles[ti].y = d_y0 + (size_t)ti * nt;
      h_tiles[ti].nt = nt;
      h_tiles[ti].ld = ld;
    }
    assert(hipMemcpy(d_tiles, h_tiles.data(), 2u * sizeof(aff::ExpertTile),
                     hipMemcpyHostToDevice) == hipSuccess);
    aff::expert_gemm_wmma_hip(d_tiles, 2u, nt, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                              /*y_bf16=*/false, /*allow_recon=*/false, nullptr);

    for (uint32_t ti = 0; ti < 2u; ++ti) h_tiles[ti].y = d_y1 + (size_t)ti * nt;
    assert(hipMemcpy(d_tiles, h_tiles.data(), 2u * sizeof(aff::ExpertTile),
                     hipMemcpyHostToDevice) == hipSuccess);
    aff::expert_gemm_wmma_hip(d_tiles, 2u, nt, d_x8, d_xs, d_cb, rows, cols, wscale, nullptr,
                              /*y_bf16=*/false, /*allow_recon=*/false, nullptr);
    assert(hipDeviceSynchronize() == hipSuccess);
    assert(hipGetLastError() == hipSuccess);

    std::vector<float> y_nopref((size_t)rows * ld), y_skippref((size_t)rows * ld);
    assert(hipMemcpy(y_nopref.data(), d_y0, y_nopref.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(y_skippref.data(), d_y1, y_skippref.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);

    float pref_diff = 0.0f;
    for (size_t i = 0; i < y_nopref.size(); ++i) {
      assert(std::isfinite(y_nopref[i]) && std::isfinite(y_skippref[i]));
      pref_diff = std::max(pref_diff, std::fabs(y_nopref[i] - y_skippref[i]));
    }
    assert(pref_diff == 0.0f);
    assert(std::memcmp(y_nopref.data(), y_skippref.data(), y_nopref.size() * sizeof(float)) == 0);

    float max_ref_err = 0.0f;
    for (uint32_t ti = 0; ti < 2u; ++ti) {
      for (uint32_t r = 0; r < rows; ++r) {
        const float rs = bf16_to_f32(h_rscales[r]) * wscale;
        for (uint32_t t = 0; t < nt; ++t) {
          const uint32_t tid = (ti == 0u) ? h_tok[t] : t;
          double acc = 0.0;
          for (uint32_t kb = 0; kb < sc_cols; ++kb) {
            double blk = 0.0;
            for (uint32_t c = kb * 128u; c < (kb + 1u) * 128u; ++c) {
              blk += (double)h_w_ref[(size_t)r * cols + c] *
                     (double)e4m3_to_f32(h_x8[(size_t)tid * cols + c]);
            }
            acc += blk * (double)h_xs[(size_t)tid * sc_cols + kb];
          }
          const float ref = (float)(acc * (double)rs);
          const float got = y_nopref[(size_t)r * ld + ti * nt + t];
          max_ref_err = std::max(max_ref_err, std::fabs(got - ref));
        }
      }
    }
    assert(max_ref_err < 1e-2f);
    worst_ref_err = std::max(worst_ref_err, max_ref_err);
  }

  for (void* p : {(void*)d_codes, (void*)d_fields, (void*)d_rscales, (void*)d_x8, (void*)d_xs,
                  (void*)d_cb, (void*)d_tok, (void*)d_y0, (void*)d_y1, (void*)d_tiles}) {
    (void)hipFree(p);
  }
  restore_state();
  std::printf("PASS: check_khalf_tr_dpp_parity (nt=1,128, pref_diff=0.0f, max_ref_err=%.3e)\n",
              worst_ref_err);
  return 0;
}

int check_pref_by_stage_parity() {
  const auto devs = aff::gfx12_devices();
  if (devs.size() < 2u) {
    std::printf("SKIP: check_pref_by_stage_parity (need 2+ GPUs)\n");
    return 0;
  }

  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return {v != nullptr, v ? std::string(v) : std::string()};
  };
  const auto prev_stage = save_env("AFF_PREF_BY_STAGE");
  const auto prev_min_tok = save_env("AFF_PREF_BY_MIN_TOK");
  const auto prev_ring = save_env("AFF_PREFETCH_RING");
  const auto prev_force = save_env("AFF_FORCE_RESIDENT");
  auto restore_env = [&]() {
    auto put = [](const char* k, const std::pair<bool, std::string>& s) {
      if (s.first) ::setenv(k, s.second.c_str(), 1);
      else ::unsetenv(k);
    };
    put("AFF_PREF_BY_STAGE", prev_stage);
    put("AFF_PREF_BY_MIN_TOK", prev_min_tok);
    put("AFF_PREFETCH_RING", prev_ring);
    put("AFF_FORCE_RESIDENT", prev_force);
  };
  ::unsetenv("AFF_PREFETCH_RING");
  ::unsetenv("AFF_FORCE_RESIDENT");
  ::unsetenv("AFF_PREF_BY_MIN_TOK");

  TempFileGuard tmp;
  tmp.path = "/tmp/aff_v513_pref_by_stage_" + std::to_string((long)::getpid()) + ".aff";

  const uint32_t n_layer = 1u, n_expert = 4u;
  const uint64_t hidden = 1024u, inter = 2048u;
  const uint64_t n_total = (uint64_t)n_layer * n_expert;
  const aff::ExpertGeometry geom{hidden, inter, aff::AFF_Q2P875, aff::AFF_Q2P875, aff::AFF_Q2P875};
  aff::AffMatrixDesc mg{}, mu{}, md{};
  assert(aff::compute_expert_layout(geom, mg, mu, md) > 0u);

  std::vector<uint8_t> g_data(mg.data_size), g_sc(mg.scale_size), g_rs(mg.rscale_size);
  std::vector<uint8_t> u_data(mu.data_size), u_sc(mu.scale_size), u_rs(mu.rscale_size);
  std::vector<uint8_t> d_data(md.data_size), d_sc(md.scale_size), d_rs(md.rscale_size);
  auto fill_pat = [](std::vector<uint8_t>& v, uint8_t tag) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t)((i * 37u + tag) & 0xffu);
  };
  auto fill_rs = [](std::vector<uint8_t>& v, float val) {
    const uint16_t h = f32_to_bf16_cpu(val);
    for (size_t i = 0; i + 1u < v.size(); i += 2u) {
      v[i] = (uint8_t)(h & 0xffu);
      v[i + 1u] = (uint8_t)(h >> 8);
    }
  };
  std::vector<float> prof(n_total);
  for (uint64_t i = 0; i < n_total; ++i) prof[i] = (float)(n_total - i);

  {
    aff::AffWriter wr;
    std::string werr;
    std::vector<aff::LayerDecl> ldecls(n_layer, aff::LayerDecl{n_expert, geom});
    assert(wr.begin(tmp.path, R"({"test":"v513_pref_by_stage"})", ldecls, {}, &werr));
    for (uint32_t e = 0; e < n_expert; ++e) {
      const uint8_t tag = (uint8_t)(e + 1u);
      fill_pat(g_data, tag);
      fill_pat(g_sc, (uint8_t)(tag + 1u));
      fill_rs(g_rs, 0.25f + 0.05f * (float)e);
      fill_pat(u_data, (uint8_t)(tag + 3u));
      fill_pat(u_sc, (uint8_t)(tag + 4u));
      fill_rs(u_rs, 0.25f + 0.05f * (float)e);
      fill_pat(d_data, (uint8_t)(tag + 6u));
      fill_pat(d_sc, (uint8_t)(tag + 7u));
      fill_rs(d_rs, 0.25f + 0.05f * (float)e);
      aff::ExpertData ed{
          {g_data.data(), mg.data_size, g_sc.data(), mg.scale_size, g_rs.data(), mg.rscale_size},
          {u_data.data(), mu.data_size, u_sc.data(), mu.scale_size, u_rs.data(), mu.rscale_size},
          {d_data.data(), md.data_size, d_sc.data(), md.scale_size, d_rs.data(), md.rscale_size},
      };
      assert(wr.write_expert(0u, e, ed, &werr));
    }
    assert(wr.write_profile(prof.data(), n_total, &werr));
    assert(wr.finalize(&werr));
  }

  aff::AffReader rd;
  std::string rderr;
  assert(rd.open(tmp.path, &rderr));
  aff::ExpertShardLayout sh{};
  assert(aff::expert_shard_layout(rd.layer(0u), (uint32_t)devs.size(), &sh));

  aff::Codebook cb;
  cb.pair = 2;
  cb.v.assign(128u, 0.5f);

  const uint32_t nb_tok = 256u, k = 1u, nb_stride = 256u;
  const uint32_t pooled_e = n_expert - 1u;

  aff::StaticPlacement sp;
  sp.set_rank_plan(devs.data(), devs.size());
  sp.set_driver_headroom_mib(64.0);
  // Size VRAM budget to hold 1 resident slot (expert 0), leaving pooled_e in HostExpertPool.
  const double budget_gib = (double)(sh.stride * 2u - 1024u) / 1073741824.0;
  std::string sperr;
  assert(sp.init(&rd, cb, budget_gib, n_layer, n_expert, nb_tok, k, &sperr));
  assert(sp.resident(0u, 0u));
  assert(!sp.resident(0u, pooled_e));

  aff::HostExpertPool pool;
  assert(pool.init(
      &rd, (64ull << 20),
      [](void* ctx, uint32_t l, uint32_t e) {
        return !static_cast<aff::StaticPlacement*>(ctx)->resident(l, e);
      },
      &sp, n_layer, n_expert, &sperr, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0,
      0));
  assert(sp.set_host_pool(&pool));
  assert(sp.hybrid_ready());
  assert(sp.pool_shard_dev(0u, pooled_e, 0u) != nullptr);

  const size_t x_elems = (size_t)hidden * nb_stride;
  std::vector<float> h_x(x_elems);
  for (size_t i = 0; i < x_elems; ++i) {
    h_x[i] = 0.25f * std::sin((float)(i % 389u) * 0.043f);
  }
  std::vector<uint32_t> h_sel(nb_tok, pooled_e);
  std::vector<float> h_wt(nb_tok, 1.0f);
  std::vector<uint8_t> handled(nb_tok * k, 0u);

  const size_t pref_by_bytes = std::max<size_t>((size_t)sh.stride * 2u, 4u << 20);
  std::vector<hipStream_t> comp_st(devs.size(), nullptr);
  std::vector<void*> comp_ptrs(devs.size(), nullptr);
  std::vector<const float*> d_x(devs.size(), nullptr);
  std::vector<float*> d_blk(devs.size(), nullptr);
  std::vector<uint32_t*> d_sel(devs.size(), nullptr);
  std::vector<float*> d_wt(devs.size(), nullptr);
  std::vector<void*> d_pref_by(devs.size(), nullptr);
  std::vector<aff::StaticPlacement::RouteDev> routes(devs.size());

  for (size_t d = 0; d < devs.size(); ++d) {
    assert(hipSetDevice(devs[d]) == hipSuccess);
    assert(hipStreamCreateWithFlags(&comp_st[d], hipStreamNonBlocking) == hipSuccess);
    comp_ptrs[d] = (void*)comp_st[d];
    float* x_ptr = nullptr;
    assert(hipMalloc(&x_ptr, x_elems * sizeof(float)) == hipSuccess);
    assert(hipMemcpy(x_ptr, h_x.data(), x_elems * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess);
    d_x[d] = x_ptr;
    assert(hipMalloc(&d_blk[d], x_elems * sizeof(float)) == hipSuccess);
    assert(hipMalloc(&d_sel[d], h_sel.size() * sizeof(uint32_t)) == hipSuccess);
    assert(hipMemcpy(d_sel[d], h_sel.data(), h_sel.size() * sizeof(uint32_t),
                     hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMalloc(&d_wt[d], h_wt.size() * sizeof(float)) == hipSuccess);
    assert(hipMemcpy(d_wt[d], h_wt.data(), h_wt.size() * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess);
    assert(hipMalloc(&d_pref_by[d], pref_by_bytes) == hipSuccess);
    sp.set_pref_by_arena(d, d_pref_by[d], pref_by_bytes);
    routes[d] = aff::StaticPlacement::RouteDev{d_sel[d], d_wt[d], nullptr};
  }

  auto run_stage = [&](const char* stage_val, std::vector<std::vector<float>>& out_per_dev) {
    ::setenv("AFF_PREF_BY_STAGE", stage_val, 1);
    for (size_t d = 0; d < devs.size(); ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipMemset(d_blk[d], 0, x_elems * sizeof(float)) == hipSuccess);
      assert(hipDeviceSynchronize() == hipSuccess);
    }
    std::fill(handled.begin(), handled.end(), 0u);
    const uint32_t taken =
        sp.run_batch_device(0u, h_sel.data(), h_wt.data(), nb_tok, k, d_x.data(), d_blk.data(),
                            nb_stride, (uint32_t)hidden, (uint32_t)inter, 0.0f, comp_ptrs.data(),
                            handled.data(), routes.data());
    assert(taken == devs.size() * nb_tok * k);
    assert(sp.device_dispatch(0u));
    out_per_dev.resize(devs.size());
    for (size_t d = 0; d < devs.size(); ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipStreamSynchronize(comp_st[d]) == hipSuccess);
      assert(hipGetLastError() == hipSuccess);
      out_per_dev[d].resize(x_elems);
      assert(hipMemcpy(out_per_dev[d].data(), d_blk[d], x_elems * sizeof(float),
                       hipMemcpyDeviceToHost) == hipSuccess);
    }
  };

  std::vector<std::vector<float>> out_off, out_on;
  run_stage("0", out_off);
  run_stage("1", out_on);

  float max_diff = 0.0f;
  bool any_nonzero = false;
  for (size_t d = 0; d < devs.size(); ++d) {
    for (size_t i = 0; i < x_elems; ++i) {
      assert(std::isfinite(out_off[d][i]) && std::isfinite(out_on[d][i]));
      if (out_off[d][i] != 0.0f) any_nonzero = true;
      max_diff = std::max(max_diff, std::fabs(out_off[d][i] - out_on[d][i]));
    }
    assert(std::memcmp(out_off[d].data(), out_on[d].data(), x_elems * sizeof(float)) == 0);
  }
  assert(any_nonzero);
  assert(max_diff == 0.0f);

  for (size_t d = 0; d < devs.size(); ++d) {
    assert(hipSetDevice(devs[d]) == hipSuccess);
    (void)hipFree(const_cast<float*>(d_x[d]));
    (void)hipFree(d_blk[d]);
    (void)hipFree(d_sel[d]);
    (void)hipFree(d_wt[d]);
    (void)hipFree(d_pref_by[d]);
    (void)hipStreamDestroy(comp_st[d]);
  }
  rd.close();
  restore_env();
  std::printf("PASS: check_pref_by_stage_parity (c=%u, max_diff=0.0f, bitwise)\n", nb_tok);
  return 0;
}

int check_l20_split_kv_tail_q_only_parity() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  const uint32_t n_embd = 512u, n_hc = 4u, n_head = 32u, width = 512u, n_rot = 64u;
  const uint32_t qr_dim = 256u, rank_wo = 128u, vocab = 256u, max_mid = 4096u, cap = 384u;
  const uint32_t live_orig = 320u, tail_off = 192u, tail_keep = 128u, sliding = 128u;
  const uint32_t pos0_orig = 0u;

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
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = f32_to_bf16_cpu(amp * std::sin((float)((i % 211u) + 1u) * 0.13f));
    }
  };

  std::vector<uint8_t> w_qa, s_qa, w_qb, s_qb, w_kv, s_kv, w_ob, s_ob;
  std::vector<uint16_t> w_fn, w_oa;
  make_fp8(qr_dim, n_embd, 1.0f, w_qa, s_qa);
  make_fp8((uint64_t)n_head * width, qr_dim, 2.0f, w_qb, s_qb);
  make_fp8(width, n_embd, 3.0f, w_kv, s_kv);
  make_fp8(n_embd, (uint64_t)n_head * rank_wo, 6.0f, w_ob, s_ob);
  make_bf16(n_hc * 2u + n_hc * n_hc, (uint64_t)n_embd * n_hc, 0.02f, w_fn);
  make_bf16((uint64_t)n_head * rank_wo, width, 0.03f, w_oa);

  std::vector<float> v_sv(n_hc * 2u + n_hc * n_hc, 0.0f);
  std::vector<float> v_bv(n_hc * 2u + n_hc * n_hc, 0.0f);
  for (uint32_t i = 0; i < n_hc; ++i) {
    v_bv[i] = 1.0f;
    v_bv[n_hc + i] = 0.25f;
    v_bv[2u * n_hc + i * n_hc + i] = 1.0f;
  }
  std::vector<float> v_nw(n_embd, 1.0f), v_qn(qr_dim, 1.0f), v_kvn(width, 1.0f);
  std::vector<float> emb((size_t)live_orig * n_embd);
  for (size_t i = 0; i < emb.size(); ++i) {
    emb[i] = 0.2f * std::sin((float)(i % 313u) * 0.07f);
  }

  auto run_pass = [&](bool split_mode, uint64_t& raw_hash_out, std::vector<float>& attn_out,
                      std::vector<float>& hc_out) {
    aff::DenseGpu dg;
    std::string err;
    assert(dg.init(max_mid, n_embd, &err, 1u));
    assert(dg.hc_init(n_embd, n_hc, &err));
    const uint32_t comp_rows[1] = {16u};
    assert(dg.attn_init(1u, n_head, width, n_rot, sliding, comp_rows, aff::KvDtype::FP8R, 512u,
                        512u, &err));
    assert(dg.batch_init(cap, n_embd, n_hc, n_head, width, max_mid, vocab, 64u, &err));

    const auto dops = dg.ops();
    const auto bops = dg.batch_ops();
    dops.set_no_qrms(dops.ctx, true);
    dops.set_shift_pre(dops.ctx, true);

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
    const int32_t h_kvn = dops.reg_vec(dops.ctx, v_kvn.data(), v_kvn.size());
    const int32_t h_oa = dops.reg(dops.ctx, "blk.0.attn_out_a", w_oa.data(), nullptr,
                                  aff::AFF_BF16, (uint64_t)n_head * rank_wo, width);
    const int32_t h_ob = dops.reg(dops.ctx, "blk.0.attn_out_b", w_ob.data(), s_ob.data(),
                                  aff::AFF_FP8_E4M3, n_embd, (uint64_t)n_head * rank_wo);
    assert(h_fn >= 0 && h_sv >= 0 && h_bv >= 0 && h_nw >= 0 && h_qa >= 0 && h_qb >= 0 &&
           h_kv >= 0 && h_qn >= 0 && h_kvn >= 0 && h_oa >= 0 && h_ob >= 0);

    const aff::RopeDerived rope{1.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    assert(bops.begin(bops.ctx, live_orig, pos0_orig, emb.data(), n_embd, n_hc));
    assert(bops.hc_pre(bops.ctx, h_fn, h_sv, h_bv, h_nw, n_embd, n_hc, 2u, 1e-6f, 1e-6f, nullptr));

    if (!split_mode) {
      assert(bops.attn_qkv(bops.ctx, h_qa, h_qb, h_qn, h_kv, h_kvn, n_embd, qr_dim, n_head, width,
                           n_rot, rope, 1e-6f, nullptr, true));
      for (uint32_t b0 = 0u; b0 < live_orig; b0 += sliding) {
        const uint32_t n_sub = std::min(sliding, live_orig - b0);
        assert(bops.kv_commit(bops.ctx, 0u, b0, n_sub, pos0_orig + b0, width, n_rot));
      }
      assert(bops.slice_tail(bops.ctx, tail_off, tail_keep, n_embd, n_hc, n_head, width, qr_dim));
      assert(dg.batch_nb() == tail_keep);
      assert(bops.attn_qkv(bops.ctx, h_qa, h_qb, h_qn, h_kv, h_kvn, n_embd, qr_dim, n_head, width,
                           n_rot, rope, 1e-6f, nullptr, true));
    } else {
      assert(bops.attn_kv_tail(bops.ctx, h_kv, h_kvn, tail_off, tail_keep, n_embd, width, n_rot,
                               rope, 1e-6f));
      assert(bops.kv_commit(bops.ctx, 0u, 0u, tail_keep, pos0_orig + tail_off, width, n_rot));
      assert(bops.slice_tail_ex(bops.ctx, tail_off, tail_keep, n_embd, n_hc, n_head, width, qr_dim,
                                /*skip_q=*/true));
      assert(dg.batch_nb() == tail_keep);
      assert(bops.attn_q_only(bops.ctx, h_qa, h_qb, h_qn, n_embd, qr_dim, n_head, width, n_rot,
                              rope, 1e-6f, true));
    }

    raw_hash_out = 0ull;
    assert(dg.kv_part_hash(aff::DenseGpu::KvPart::Raw, 0u, tail_off, tail_keep, 0u, &raw_hash_out));

    assert(bops.attend(bops.ctx, 0u, 0u, tail_keep, pos0_orig + tail_off, nullptr, 0u, nullptr,
                       1.0f / std::sqrt((float)width), pos0_orig + tail_off));
    assert(bops.attn_out(bops.ctx, h_oa, h_ob, n_head, width, n_rot, rope, n_head, rank_wo,
                         n_embd));
    assert(bops.block_reduce(bops.ctx, n_embd));
    dg.sync_devices();

    attn_out.resize((size_t)n_embd * tail_keep);
    assert(hipSetDevice(devs[0]) == hipSuccess);
    assert(hipMemcpy(attn_out.data(), dg.batch_block_dev(0u), attn_out.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);

    assert(bops.hc_post(bops.ctx, true, n_embd, n_hc));
    hc_out.resize((size_t)tail_keep * n_hc * n_embd);
    for (uint32_t t = 0; t < tail_keep; ++t) {
      assert(bops.hc_read(bops.ctx, t, hc_out.data() + (size_t)t * n_hc * n_embd, n_embd, n_hc));
    }
  };

  uint64_t raw_hash_legacy = 0ull, raw_hash_split = 0ull;
  std::vector<float> attn_legacy, attn_split, hc_legacy, hc_split;
  run_pass(false, raw_hash_legacy, attn_legacy, hc_legacy);
  run_pass(true, raw_hash_split, attn_split, hc_split);

  assert(raw_hash_legacy != 0ull);
  assert(raw_hash_legacy == raw_hash_split);

  float max_attn_diff = 0.0f, max_hc_diff = 0.0f;
  bool any_nonzero = false;
  for (size_t i = 0; i < attn_legacy.size(); ++i) {
    assert(std::isfinite(attn_legacy[i]) && std::isfinite(attn_split[i]));
    if (attn_legacy[i] != 0.0f) any_nonzero = true;
    max_attn_diff = std::max(max_attn_diff, std::fabs(attn_legacy[i] - attn_split[i]));
  }
  for (size_t i = 0; i < hc_legacy.size(); ++i) {
    assert(std::isfinite(hc_legacy[i]) && std::isfinite(hc_split[i]));
    max_hc_diff = std::max(max_hc_diff, std::fabs(hc_legacy[i] - hc_split[i]));
  }
  assert(any_nonzero);
  assert(max_attn_diff == 0.0f);
  assert(max_hc_diff == 0.0f);
  assert(std::memcmp(attn_legacy.data(), attn_split.data(), attn_legacy.size() * sizeof(float)) == 0);
  assert(std::memcmp(hc_legacy.data(), hc_split.data(), hc_legacy.size() * sizeof(float)) == 0);

  std::printf("PASS: check_l20_split_kv_tail_q_only_parity (raw_hash=0x%016llx, max_diff=0.0f, bitwise)\n",
              (unsigned long long)raw_hash_split);
  return 0;
}

int check_v680_loan_cold_burst_per_class_and_tp2_pairing() {
  const auto devs = aff::gfx12_devices();
  assert(!devs.empty());

  auto save_env = [](const char* name) -> std::pair<bool, std::string> {
    const char* v = std::getenv(name);
    return {v != nullptr, v ? std::string(v) : std::string()};
  };
  const char* kEnvNames[] = {
      "AFF_VRAM_LOAN",
      "AFF_LOAN_MULTI_CLASS",
      "AFF_LOAN_YIELD_PRIMARY",
      "AFF_LOAN_COLD_BURST",
      "AFF_LOAN_COLD_STRIDE",
      "AFF_LOAN_COLD_BURST_ADMIT",
      "AFF_LOAN_COLD_MAX_MIB_PER_PASS",
      "AFF_LOAN_PER_CLASS_CAND",
      "AFF_LOAN_PAIR_SYMMETRIC",
      "AFF_MOVER_SKIP_LOANED",
      "AFF_PLC_CLASS_GAIN_SCALE",
      "AFF_BONUS_SLAB",
  };
  std::vector<std::pair<bool, std::string>> saved_envs;
  for (const char* name : kEnvNames) saved_envs.push_back(save_env(name));
  auto restore_envs = [&]() {
    for (size_t i = 0; i < saved_envs.size(); ++i) {
      if (saved_envs[i].first) ::setenv(kEnvNames[i], saved_envs[i].second.c_str(), 1);
      else ::unsetenv(kEnvNames[i]);
    }
  };

  // Part 1 & 2: Multi-class cold burst (stride=2, burst=2, !yield_primary, MiB/pass window cap),
  // per-class cand cache (> 256 global experts), and per-class evict_tick while another class
  // still has free slots.
  {
    TempFileGuard tmp;
    tmp.path = "/tmp/aff_v680_loan_mc_" + std::to_string((long)::getpid()) + ".aff";

    const uint32_t n_layer = 4u, n_expert = 116u, k = 1u;
    const uint64_t hidden = 4096u, inter = 1024u;
    const std::vector<aff::ExpertGeometry> geoms = {
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4},
        {hidden, inter, aff::AFF_Q2P875_Q4, aff::AFF_Q2P875_Q4, aff::AFF_MXFP4},
        {hidden, inter, aff::AFF_MXFP4, aff::AFF_MXFP4, aff::AFF_MXFP4},
    };
    std::vector<float> prof;
    write_elastic_test_aff_geoms(tmp.path, geoms, n_expert, &prof, /*interleave_profile=*/true);

    aff::AffReader rd;
    std::string err;
    assert(rd.open(tmp.path, &err));

    aff::Codebook cb;
    cb.pair = 4u;
    cb.variants = 2u;
    cb.k = 1024u;
    cb.v.assign((size_t)cb.variants * cb.k * cb.pair, 0.5f);

    ::setenv("AFF_VRAM_LOAN", "1", 1);
    ::setenv("AFF_LOAN_MULTI_CLASS", "1", 1);
    ::setenv("AFF_LOAN_YIELD_PRIMARY", "1", 1);
    ::setenv("AFF_LOAN_COLD_BURST", "1", 1);
    ::setenv("AFF_LOAN_COLD_STRIDE", "2", 1);
    ::setenv("AFF_LOAN_COLD_BURST_ADMIT", "2", 1);
    ::setenv("AFF_LOAN_PER_CLASS_CAND", "1", 1);
    ::setenv("AFF_LOAN_PAIR_SYMMETRIC", "1", 1);
    ::setenv("AFF_MOVER_SKIP_LOANED", "1", 1);
    ::setenv("AFF_PLC_CLASS_GAIN_SCALE", "0", 1);
    ::setenv("AFF_BONUS_SLAB", "0", 1);

    const size_t R = devs.size();
    aff::StaticPlacement sp;
    sp.set_rank_plan(devs.data(), R);
    sp.reserve_shadow_slots(16u);
    sp.set_driver_headroom_mib(64.0);
    const double mc_budget = (R > 1u) ? 0.08 : 0.16;
    assert(sp.init(&rd, cb, mc_budget, n_layer, n_expert, /*batch_tok=*/2u, k, &err));

    std::vector<hipStream_t> comp_st(R, nullptr);
    std::vector<void*> comp_ptrs(R, nullptr);
    std::vector<float*> d_x(R, nullptr), d_block(R, nullptr);
    std::vector<const float*> dx_ro(R, nullptr);
    for (size_t d = 0; d < R; ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipStreamCreateWithFlags(&comp_st[d], hipStreamNonBlocking) == hipSuccess);
      comp_ptrs[d] = (void*)comp_st[d];
      assert(hipMalloc(&d_x[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_block[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMemset(d_x[d], 0, hidden * sizeof(float)) == hipSuccess);
      dx_ro[d] = d_x[d];
    }
    sp.set_compute_streams(comp_ptrs.data(), R);

    std::vector<uint64_t> lstrides(n_layer, 0ull);
    for (uint32_t l = 0; l < n_layer; ++l) lstrides[l] = sp.pool_out_stride(l);
    aff::HostExpertPool pool;
    assert(pool.init(&rd, /*budget_bytes=*/(2816ull << 20),
                     [](void*, uint32_t, uint32_t) { return true; }, nullptr, n_layer, n_expert,
                     &err, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0u, 0u,
                     lstrides.data()));
    assert(sp.set_host_pool(&pool));
    assert(sp.pool_full());

    aff::PlacementEngineConfig ecfg;
    ecfg.strategy = aff::PlacementEngineConfig::Strategy::Demand;
    ecfg.heat.hysteresis = 1.6f;
    ecfg.heat.min_gain = 3.0f;
    ecfg.moves_per_tick = 2u;
    assert(sp.placement_engine_init(&pool, ecfg, &err));

    const uint64_t s0 = (sp.pool_out_stride(0u) / R + 255ull) & ~255ull;
    const uint64_t s2 = (sp.pool_out_stride(3u) / R + 255ull) & ~255ull;
    assert(s0 > 0ull && s0 < s2);

    // Carve 6 exact class-0 slots and 1 class-2 slot per card using separate gapped slices.
    constexpr size_t kNumRanges = 7u;
    const size_t range_lens[kNumRanges] = {
        (size_t)(s0 + 512ull), (size_t)(s0 + 512ull), (size_t)(s2 + 512ull),
        (size_t)(s0 + 512ull), (size_t)(s0 + 512ull), (size_t)(s0 + 512ull),
        (size_t)(s0 + 512ull),
    };
    const size_t gap = 1024u;
    size_t buf_bytes = 0u;
    for (size_t rl : range_lens) buf_bytes += rl + gap;
    std::vector<void*> loan_buf(R, nullptr);
    for (size_t d = 0; d < R; ++d) {
      assert(hipSetDevice(devs[d]) == hipSuccess);
      assert(hipMalloc(&loan_buf[d], buf_bytes) == hipSuccess);
      std::vector<aff::StaticPlacement::LoanRange> lr(kNumRanges);
      uintptr_t p = reinterpret_cast<uintptr_t>(loan_buf[d]);
      for (size_t ri = 0; ri < kNumRanges; ++ri) {
        p = (p + 255u) & ~uintptr_t(255u);
        lr[ri] = {reinterpret_cast<void*>(p), range_lens[ri]};
        p += range_lens[ri] + gap;
      }
      assert(sp.set_vram_loan_ranges(d, lr.data(), lr.size()));
    }
    const size_t c0_slots = sp.loan_cls_free_count(0u, 0u);
    const size_t c2_slots = sp.loan_cls_free_count(0u, 2u);
    assert(c0_slots >= 4u && c2_slots >= 1u);
    sp.mark_vram_loan_eligible(true);

    // Cap each n_layer=4 window to 2 * s0 bytes so cold burst admits <= 2 slots/pass.
    const uint64_t cap_mib = std::max<uint64_t>(1ull, (2ull * s0 + (1ull << 20) - 1ull) >> 20);
    assert(s0 > (1ull << 20));
    assert((cap_mib << 20) >= 2ull * s0 && (cap_mib << 20) < 3ull * s0);
    const std::string cap_mib_str = std::to_string(cap_mib);
    ::setenv("AFF_LOAN_COLD_MAX_MIB_PER_PASS", cap_mib_str.c_str(), 1);

    uint32_t res_c0 = UINT32_MAX, prim_e1 = UINT32_MAX, prim_e2 = UINT32_MAX;
    std::vector<uint32_t> pool_c0, pool_c1, pool_c2;
    for (uint32_t e = 0; e < n_expert; ++e) {
      if (sp.resident(0u, e)) {
        if (res_c0 == UINT32_MAX) res_c0 = e;
      } else {
        if (prim_e1 == UINT32_MAX) prim_e1 = e;
        else if (prim_e2 == UINT32_MAX) prim_e2 = e;
        else pool_c0.push_back(e);
      }
      if (!sp.resident(1u, e)) pool_c0.push_back(n_expert + e);
      if (!sp.resident(2u, e)) pool_c1.push_back(2u * n_expert + e);
      if (!sp.resident(3u, e)) pool_c2.push_back(3u * n_expert + e);
    }
    assert(res_c0 != UINT32_MAX && prim_e1 != UINT32_MAX && prim_e2 != UINT32_MAX);
    assert(pool_c0.size() > 200u && pool_c1.size() > 100u && pool_c2.size() > 10u);
    assert(pool_c0.size() + pool_c1.size() > 260u);

    const uint32_t n_total = n_layer * n_expert;
    std::vector<float> seed(n_total, 0.0f);
    // Keep prim_e1/2 above hysteresis min_gain (3.0) for Demand promotion, but below initial
    // pooled loan candidates (20.0) so prim_e2 is not temporarily loaned and reclaimed mid-window.
    seed[prim_e1] = 10.0f;
    seed[prim_e2] = 10.0f;
    for (size_t i = 0; i < 8u; ++i) seed[pool_c0[i]] = 20.0f;
    sp.seed_heat(seed.data(), n_total);

    auto dispatch_one = [&](uint32_t layer, uint32_t e) {
      const float w = 1.0f;
      uint8_t handled = 0u;
      const uint32_t taken = sp.run_batch_device(layer, &e, &w, 1u, 1u, dx_ro.data(),
                                                 d_block.data(), 1u, (uint32_t)hidden,
                                                 (uint32_t)inter, 7.0f, comp_ptrs.data(),
                                                 &handled, nullptr);
      assert(taken == (uint32_t)R && handled == 1u);
      for (size_t d = 0; d < R; ++d) {
        assert(hipSetDevice(devs[d]) == hipSuccess);
        assert(hipDeviceSynchronize() == hipSuccess);
      }
    };

    // Tick 1 (odd): starts primary copy of prim_e1; loan_tick_admit skips on cold stride 2.
    dispatch_one(0u, prim_e1);
    assert(sp.loan_active_count(0u) == 0u);
    // Tick 2 (even): starts primary copy of prim_e2 (primary_copying=true during loan_tick_admit);
    // AFF_LOAN_COLD_BURST=1 must still cold-fill 2 slots despite AFF_LOAN_YIELD_PRIMARY=1.
    dispatch_one(0u, prim_e2);
    assert(sp.loan_active_count(0u) == 2u);
    assert(sp.loan_cold_window_bytes(0u) == 2ull * s0);
    // Ticks 3..4 (same n_layer=4 window): byte cap blocks further cold-fill in window 1.
    dispatch_one(0u, res_c0);
    dispatch_one(0u, res_c0);
    assert(sp.loan_active_count(0u) == 2u);
    // Ticks 5..6 (window 2): admits 2 more class-0 slots.
    dispatch_one(0u, res_c0);
    dispatch_one(0u, res_c0);
    assert(sp.loan_active_count(0u) == 4u);

    // Raise cap and finish filling all class-0 slots while keeping class-2 empty (heat==0).
    ::setenv("AFF_LOAN_COLD_MAX_MIB_PER_PASS", "96", 1);
    for (int t = 0; t < 10 && sp.loan_cls_free_count(0u, 0u) > 0u; ++t) {
      dispatch_one(0u, res_c0);
    }
    assert(sp.loan_cls_free_count(0u, 0u) == 0u);
    assert(sp.loan_cls_free_count(0u, 2u) == c2_slots);

    // Per-class evict_tick must fire for full class 0 even though class 2 still has free slots.
    const uint32_t hot_c0 = pool_c0[10u];
    seed[hot_c0] = 200.0f;
    sp.seed_heat(seed.data(), n_total);
    const uint64_t ev_before = sp.engine_stats().loan_evicts;
    for (int t = 0; t < 68 && sp.engine_stats().loan_evicts == ev_before; ++t) {
      dispatch_one(0u, res_c0);
    }
    assert(sp.engine_stats().loan_evicts > ev_before);
    dispatch_one(0u, res_c0);
    assert((sp.plc_at(0u, hot_c0 / n_expert, hot_c0 % n_expert) & 1ull) == 1ull);
    assert(sp.loan_cls_free_count(0u, 2u) == c2_slots);

    // Per-class cand cache: >256 hotter class-0/1 experts must NOT starve class-2 admission.
    for (uint32_t idx : pool_c0) {
      if (idx != prim_e1 && idx != prim_e2 && seed[idx] == 0.0f) seed[idx] = 200.0f;
    }
    for (uint32_t idx : pool_c1) seed[idx] = 150.0f;
    for (uint32_t idx : pool_c2) seed[idx] = 10.0f;
    const uint32_t hot_c2 = pool_c2[0u];
    seed[hot_c2] = 25.0f;
    sp.seed_heat(seed.data(), n_total);
    for (int t = 0; t < 72 && sp.loan_cls_free_count(0u, 2u) > 0u; ++t) {
      dispatch_one(0u, res_c0);
    }
    dispatch_one(0u, res_c0);
    assert(sp.loan_cls_free_count(0u, 2u) == 0u);
    assert((sp.plc_at(0u, 3u, hot_c2 % n_expert) & 1ull) == 1ull);

    sp.reclaim_vram_loan();
    for (size_t d = 0; d < R; ++d) {
      (void)hipSetDevice(devs[d]);
      if (comp_st[d]) (void)hipStreamDestroy(comp_st[d]);
      (void)hipFree(d_x[d]);
      (void)hipFree(d_block[d]);
      (void)hipFree(loan_buf[d]);
    }
    rd.close();
  }

  // Part 3: Symmetric TP=2 bonus_slab + loan_slots pairing when Card 0 holds extra bonus_slab[0].
  size_t tp2_paired = 0u;
  if (devs.size() >= 2u) {
    TempFileGuard tmp;
    tmp.path = "/tmp/aff_v680_tp2_pair_" + std::to_string((long)::getpid()) + ".aff";

    const uint32_t n_layer = 1u, n_expert = 48u, k = 1u;
    const uint64_t hidden = 1024u, inter = 2048u;
    std::vector<float> prof;
    write_elastic_test_aff(tmp.path, n_layer, n_expert, hidden, inter, &prof);

    aff::AffReader rd;
    std::string err;
    assert(rd.open(tmp.path, &err));
    aff::ExpertShardLayout sh{};
    assert(aff::expert_shard_layout(rd.layer(0u), 2u, &sh));

    aff::Codebook cb;
    cb.pair = 2u;
    cb.v.assign(128u, 0.5f);

    ::setenv("AFF_VRAM_LOAN", "1", 1);
    ::setenv("AFF_LOAN_COLD_BURST", "1", 1);
    ::setenv("AFF_LOAN_COLD_STRIDE", "1", 1);
    ::setenv("AFF_LOAN_COLD_BURST_ADMIT", "2", 1);
    ::setenv("AFF_LOAN_COLD_MAX_MIB_PER_PASS", "96", 1);
    ::setenv("AFF_LOAN_PER_CLASS_CAND", "1", 1);
    ::setenv("AFF_LOAN_PAIR_SYMMETRIC", "1", 1);
    ::setenv("AFF_BONUS_SLAB", "1", 1);
    // Test legacy single-shard bonus_slab[0] mirroring explicitly (EP-full is tested in test_gpu_ports).
    ::setenv("AFF_BONUS_EP_FULL", "0", 1);

    const int dev_ids[2] = {devs[0], devs[1]};
    aff::StaticPlacement sp;
    sp.set_rank_plan(dev_ids, 2u);
    sp.reserve_shadow_slots(4u);
    sp.set_driver_headroom_mib(64.0);
    // Card 0 fits 8 shards (4 shared + 4 asymmetric bonus_slab[0]); Card 1 fits 4 shared (0 bonus).
    const double cap0_gib = (double)(8ull * sh.stride + 1024ull) / 1073741824.0;
    const double cap1_gib = (double)(4ull * sh.stride + 1024ull) / 1073741824.0;
    sp.set_card_cap_gib(1u, cap1_gib);
    assert(sp.init(&rd, cb, cap0_gib, n_layer, n_expert, /*batch_tok=*/2u, k, &err));
    assert(sp.stats().resident_experts == 4u);
    assert(sp.bonus_shards() == 4u);
    for (uint32_t e = 4u; e < 8u; ++e) {
      assert(!sp.resident(0u, e));
      assert((sp.plc_at(0u, 0u, e) & 1ull) == 1ull);
      assert((sp.plc_at(1u, 0u, e) & 1ull) == 0ull);
    }

    hipStream_t cst[2] = {};
    void* cst_ptrs[2] = {};
    float *d_x[2] = {}, *d_blk[2] = {};
    const float* dx_ro[2] = {};
    for (size_t d = 0; d < 2u; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipStreamCreateWithFlags(&cst[d], hipStreamNonBlocking) == hipSuccess);
      cst_ptrs[d] = (void*)cst[d];
      assert(hipMalloc(&d_x[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMalloc(&d_blk[d], hidden * sizeof(float)) == hipSuccess);
      assert(hipMemset(d_x[d], 0, hidden * sizeof(float)) == hipSuccess);
      dx_ro[d] = d_x[d];
    }
    sp.set_compute_streams(cst_ptrs, 2u);

    aff::HostExpertPool pool;
    assert(pool.init(&rd, /*budget_bytes=*/(512ull << 20),
                     [](void*, uint32_t, uint32_t) { return true; }, nullptr, n_layer, n_expert,
                     &err, &aff::StaticPlacement::pool_tf, &sp, sp.pool_out_stride(), 0u, 0u));
    assert(sp.set_host_pool(&pool));
    assert(sp.pool_full());

    aff::PlacementEngineConfig ecfg;
    ecfg.strategy = aff::PlacementEngineConfig::Strategy::Heat;
    ecfg.heat.hysteresis = 5.0f;
    ecfg.heat.min_gain = 100.0f;
    ecfg.moves_per_tick = 1u;
    assert(sp.placement_engine_init(&pool, ecfg, &err));

    // Card 0 gets 10 loan slots; Card 1 gets 8 loan slots.
    const uint64_t ss = (sp.pool_out_stride(0u) / 2u + 255ull) & ~255ull;
    void* loan_buf[2] = {};
    const size_t n_loan[2] = {10u, 8u};
    for (size_t d = 0; d < 2u; ++d) {
      assert(hipSetDevice(dev_ids[d]) == hipSuccess);
      assert(hipMalloc(&loan_buf[d], n_loan[d] * ss + 512u) == hipSuccess);
      const aff::StaticPlacement::LoanRange rng{loan_buf[d], n_loan[d] * ss + 512u};
      assert(sp.set_vram_loan_ranges(d, &rng, 1u));
      assert(sp.loan_slot_count(d) == n_loan[d]);
    }
    sp.mark_vram_loan_eligible(true);

    // Give bonus_slab[0] experts (4..7) heat 3.0, pooled experts 8..11 heat 5.0, and 12..19 heat 2.0:
    // Card 1 (8 slots) must lockstep-pair 8..11 (5.0) and mirror bonus_slab[0] 4..7 (3.0) ahead of 12..19 (2.0).
    std::vector<float> seed(n_expert, 0.0f);
    for (uint32_t e = 4u; e < 8u; ++e) seed[e] = 3.0f;
    for (uint32_t e = 8u; e < 12u; ++e) seed[e] = 5.0f;
    for (uint32_t e = 12u; e < 20u; ++e) seed[e] = 2.0f;
    sp.seed_heat(seed.data(), n_expert);

    for (int t = 0; t < 12; ++t) {
      const uint32_t e0 = 0u;
      const float w = 1.0f;
      uint8_t handled = 0u;
      const uint32_t taken = sp.run_batch_device(0u, &e0, &w, 1u, 1u, dx_ro, d_blk, 1u,
                                                 (uint32_t)hidden, (uint32_t)inter, 7.0f,
                                                 cst_ptrs, &handled, nullptr);
      assert(taken == 2u && handled == 1u);
      for (size_t d = 0; d < 2u; ++d) {
        assert(hipSetDevice(dev_ids[d]) == hipSuccess);
        assert(hipDeviceSynchronize() == hipSuccess);
      }
    }

    assert(sp.loan_active_count(0u) == 10u);
    assert(sp.loan_active_count(1u) == 8u);
    for (uint32_t e = 4u; e < 12u; ++e) {
      assert((sp.plc_at(0u, 0u, e) & 1ull) == 1ull);
      assert((sp.plc_at(1u, 0u, e) & 1ull) == 1ull);
    }
    tp2_paired = sp.loan_paired_count();
    assert(tp2_paired == 8u);

    sp.reclaim_vram_loan();
    for (size_t d = 0; d < 2u; ++d) {
      (void)hipSetDevice(dev_ids[d]);
      if (cst[d]) (void)hipStreamDestroy(cst[d]);
      (void)hipFree(d_x[d]);
      (void)hipFree(d_blk[d]);
      (void)hipFree(loan_buf[d]);
    }
    rd.close();
  }

  restore_envs();
  std::printf("PASS: check_v680_loan_cold_burst_per_class_and_tp2_pairing (R=%zu, tp2_paired=%zu)\n",
              devs.size(), tp2_paired);
  return 0;
}

}  // namespace

int main() {
  int n_dev = 0;
  if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev < 1) {
    std::fprintf(stderr, "No HIP devices available\n");
    return 1;
  }
  if (check_vram_elastic_shrink_grow() != 0) return 1;
  if (check_vram_elastic_with_mover() != 0) return 1;
  if (check_heterogeneous_mxfp4_demand_and_elastic() != 0) return 1;
  if (check_static_placement_no_host_pool() != 0) return 1;
  if (check_vram_loan_expanded_isolation() != 0) return 1;
  if (check_router_topk_v2_prefill_parity() != 0) return 1;
  if (check_tp_ar_fp8_hc_expand_nb8192_parity() != 0) return 1;
  if (check_indexer_q_tp_split_parity() != 0) return 1;
  if (check_tp_ar_fp8_staged_inplace_nb8192_parity() != 0) return 1;
  if (check_khalf_tr_dpp_parity() != 0) return 1;
  if (check_pref_by_stage_parity() != 0) return 1;
  if (check_l20_split_kv_tail_q_only_parity() != 0) return 1;
  if (check_v680_loan_cold_burst_per_class_and_tp2_pairing() != 0) return 1;
#if __has_include("test_v513_prefill_checks.h")
  if (!run_v513_prefill_checks()) return 1;
#endif
  std::printf("PASS: test_v513_kernels\n");
  return 0;
}
