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

void write_elastic_test_aff(const std::string& path, uint32_t n_layer, uint32_t n_expert,
                            uint64_t hidden, uint64_t inter, std::vector<float>* prof_out) {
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
  prof_out->resize(n_total);
  for (uint64_t i = 0; i < n_total; ++i) (*prof_out)[i] = (float)(n_total - i);

  aff::AffWriter wr;
  std::string werr;
  std::vector<aff::LayerDecl> ldecls(n_layer, aff::LayerDecl{n_expert, geom});
  assert(wr.begin(path, R"({"test":"v513_elastic"})", ldecls, {}, &werr));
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
  assert(wr.write_profile(prof_out->data(), n_total, &werr));
  assert(wr.finalize(&werr));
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

}  // namespace

int main() {
  int n_dev = 0;
  if (hipGetDeviceCount(&n_dev) != hipSuccess || n_dev < 1) {
    std::fprintf(stderr, "No HIP devices available\n");
    return 1;
  }
  if (check_vram_elastic_shrink_grow() != 0) return 1;
  if (check_vram_elastic_with_mover() != 0) return 1;
  if (check_static_placement_no_host_pool() != 0) return 1;
  if (check_vram_loan_expanded_isolation() != 0) return 1;
  if (check_router_topk_v2_prefill_parity() != 0) return 1;
  if (check_tp_ar_fp8_hc_expand_nb8192_parity() != 0) return 1;
  if (check_indexer_q_tp_split_parity() != 0) return 1;
#if __has_include("test_v513_prefill_checks.h")
  if (!run_v513_prefill_checks()) return 1;
#endif
  std::printf("PASS: test_v513_kernels\n");
  return 0;
}
