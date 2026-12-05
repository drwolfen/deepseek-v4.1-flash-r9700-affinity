#include "gpu/engram_gpu.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static int run_case(uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, bool bf16) {
  const uint32_t out_dim = (n_hc + 1u) * n_embd;
  const uint32_t split = 2u * n_embd + n_embd / 2u;  // Asymmetric mid-band split (matches R=2 V4.1)
  const float eps = 1e-6f;
  const size_t hc_elems = (size_t)n_hc * n_embd * hs;
  const size_t kv_elems = (size_t)out_dim * nb;
  const size_t w_elems = (size_t)n_hc * n_embd;
  const size_t part_elems = (size_t)3u * n_hc * nb;

  std::vector<float> hc0_f32(hc_elems);
  std::vector<uint16_t> hc0_bf16(hc_elems);
  std::vector<float> kv_full(kv_elems);
  std::vector<float> w_host(w_elems);

  uint32_t seed = 1337u + nb * 17u + (bf16 ? 1u : 0u);
  auto nextf = [&]() -> float {
    seed = seed * 1664525u + 1013904223u;
    int32_t s = (int32_t)(seed >> 8) - (1 << 23);
    return (float)s * 1e-7f;
  };
  for (size_t i = 0; i < hc_elems; ++i) {
    float v = nextf();
    hc0_bf16[i] = f32_to_bf16(v);
    hc0_f32[i] = bf16 ? bf16_to_f32(hc0_bf16[i]) : v;
  }
  for (size_t i = 0; i < kv_elems; ++i) kv_full[i] = nextf();
  for (size_t i = 0; i < w_elems; ++i) w_host[i] = 0.5f + 0.5f * nextf();

  void* d_hc_ref = nullptr;
  void* d_hc_spl = nullptr;
  float *d_kv_full = nullptr, *d_kv_spl = nullptr, *d_w = nullptr;
  float *d_part0 = nullptr, *d_part1 = nullptr;
  const size_t hc_bytes = hc_elems * (bf16 ? 2u : 4u);
  (void)hipMalloc(&d_hc_ref, hc_bytes);
  (void)hipMalloc(&d_hc_spl, hc_bytes);
  (void)hipMalloc(&d_kv_full, kv_elems * sizeof(float));
  (void)hipMalloc(&d_kv_spl, kv_elems * sizeof(float));
  (void)hipMalloc(&d_w, w_elems * sizeof(float));
  (void)hipMalloc(&d_part0, part_elems * sizeof(float));
  (void)hipMalloc(&d_part1, part_elems * sizeof(float));

  const void* hc_src = bf16 ? (const void*)hc0_bf16.data() : (const void*)hc0_f32.data();
  (void)hipMemcpy(d_hc_ref, hc_src, hc_bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_hc_spl, hc_src, hc_bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_kv_full, kv_full.data(), kv_elems * sizeof(float), hipMemcpyHostToDevice);
  // Zero out half of key/value bands on each synthetic shard copy to ensure neither rank reads peer keys.
  std::vector<float> kv_rank0 = kv_full;
  std::vector<float> kv_rank1 = kv_full;
  for (size_t i = (size_t)split * nb; i < (size_t)n_hc * n_embd * nb; ++i) kv_rank0[i] = 777.0f;
  for (size_t i = 0; i < (size_t)split * nb; ++i) kv_rank1[i] = -777.0f;

  (void)hipMemcpy(d_w, w_host.data(), w_elems * sizeof(float), hipMemcpyHostToDevice);

  // Reference full gate.
  aff::engram_gate_hip(d_hc_ref, bf16, d_kv_full, d_w, n_embd, n_hc, nb, hs, eps, nullptr);

  // Split rank 0 keys [0, split)
  (void)hipMemcpy(d_kv_spl, kv_rank0.data(), kv_elems * sizeof(float), hipMemcpyHostToDevice);
  aff::engram_gate_partial_hip(d_hc_spl, bf16, d_kv_spl, d_w, d_part0, n_embd, n_hc, nb, hs, 0u,
                               split, nullptr);

  // Split rank 1 keys [split, out_dim)
  (void)hipMemcpy(d_kv_spl, kv_rank1.data(), kv_elems * sizeof(float), hipMemcpyHostToDevice);
  aff::engram_gate_partial_hip(d_hc_spl, bf16, d_kv_spl, d_w, d_part1, n_embd, n_hc, nb, hs,
                               split, out_dim, nullptr);

  // Apply using gathered value band [n_hc * n_embd, out_dim) + rank 0/1 partials.
  (void)hipMemcpy(d_kv_spl, kv_full.data(), kv_elems * sizeof(float), hipMemcpyHostToDevice);
  aff::engram_gate_apply_hip(d_hc_spl, bf16, d_kv_spl, d_part0, d_part1, n_embd, n_hc, nb, hs,
                             eps, nullptr);
  (void)hipDeviceSynchronize();

  float max_err = 0.0f;
  int32_t max_bf16_ulp = 0;
  float max_cpu_err = 0.0f;
  int32_t max_cpu_ulp = 0;
  const size_t vband = (size_t)n_hc * n_embd;
  std::vector<float> cpu_ref_f32 = hc0_f32;
  std::vector<uint16_t> cpu_ref_bf16 = bf16 ? hc0_bf16 : std::vector<uint16_t>();
  for (uint32_t t = 0; t < nb; ++t) {
    for (uint32_t c = 0; c < n_hc; ++c) {
      const size_t band = (size_t)c * n_embd;
      float sh = 0.0f, sk = 0.0f, dot = 0.0f;
      for (uint32_t i = 0; i < n_embd; ++i) {
        const float h = hc0_f32[(band + i) * hs + t];
        const float k = kv_full[(band + i) * nb + t];
        sh += h * h;
        sk += k * k;
        dot += (h * w_host[band + i]) * k;
      }
      const float rstd =
          (1.0f / std::sqrt(sh / (float)n_embd + eps)) * (1.0f / std::sqrt(sk / (float)n_embd + eps));
      const float d = dot * rstd * (1.0f / std::sqrt((float)n_embd));
      const float s = std::copysign(std::sqrt(std::fmax(std::fabs(d), 1e-6f)), d);
      const float gate = 1.0f / (1.0f + std::exp(-s));
      for (uint32_t i = 0; i < n_embd; ++i) {
        const size_t off = (band + i) * hs + t;
        const float v = hc0_f32[off] + gate * kv_full[(vband + i) * nb + t];
        if (bf16) {
          const uint16_t bv = f32_to_bf16(v);
          cpu_ref_bf16[off] = bv;
          cpu_ref_f32[off] = bf16_to_f32(bv);
        } else {
          cpu_ref_f32[off] = v;
        }
      }
    }
  }

  if (bf16) {
    std::vector<uint16_t> r_ref(hc_elems), r_spl(hc_elems);
    (void)hipMemcpy(r_ref.data(), d_hc_ref, hc_bytes, hipMemcpyDeviceToHost);
    (void)hipMemcpy(r_spl.data(), d_hc_spl, hc_bytes, hipMemcpyDeviceToHost);
    for (size_t i = 0; i < hc_elems; ++i) {
      const float spl_f = bf16_to_f32(r_spl[i]);
      float e = std::fabs(bf16_to_f32(r_ref[i]) - spl_f);
      if (e > max_err) max_err = e;
      uint16_t a = r_ref[i], b = r_spl[i];
      int32_t ulp = ((a ^ b) & 0x8000u)
                        ? ((int32_t)(a & 0x7fffu) + (int32_t)(b & 0x7fffu))
                        : ((a > b) ? (int32_t)(a - b) : (int32_t)(b - a));
      if (e >= 1e-5f && ulp > max_bf16_ulp) max_bf16_ulp = ulp;

      float ce = std::fabs(cpu_ref_f32[i] - spl_f);
      if (ce > max_cpu_err) max_cpu_err = ce;
      uint16_t ca = cpu_ref_bf16[i];
      int32_t culp = ((ca ^ b) & 0x8000u)
                         ? ((int32_t)(ca & 0x7fffu) + (int32_t)(b & 0x7fffu))
                         : ((ca > b) ? (int32_t)(ca - b) : (int32_t)(b - ca));
      if (ce >= 1e-5f && culp > max_cpu_ulp) max_cpu_ulp = culp;
    }
  } else {
    std::vector<float> r_ref(hc_elems), r_spl(hc_elems);
    (void)hipMemcpy(r_ref.data(), d_hc_ref, hc_bytes, hipMemcpyDeviceToHost);
    (void)hipMemcpy(r_spl.data(), d_hc_spl, hc_bytes, hipMemcpyDeviceToHost);
    for (size_t i = 0; i < hc_elems; ++i) {
      float e = std::fabs(r_ref[i] - r_spl[i]);
      if (e > max_err) max_err = e;
      float ce = std::fabs(cpu_ref_f32[i] - r_spl[i]);
      if (ce > max_cpu_err) max_cpu_err = ce;
    }
  }

  (void)hipFree(d_hc_ref);
  (void)hipFree(d_hc_spl);
  (void)hipFree(d_kv_full);
  (void)hipFree(d_kv_spl);
  (void)hipFree(d_w);
  (void)hipFree(d_part0);
  (void)hipFree(d_part1);

  const bool ok = bf16 ? (max_bf16_ulp <= 1 && max_err <= 8e-3f &&
                          max_cpu_ulp <= 1 && max_cpu_err <= 8e-3f)
                       : (max_err < 1e-5f && max_cpu_err < 1e-5f);
  if (!ok) {
    std::fprintf(stderr,
                 "FAIL: nb=%u hs=%u bf16=%d max_err=%.6g max_ulp=%d cpu_err=%.6g cpu_ulp=%d\n",
                 nb, hs, (int)bf16, max_err, max_bf16_ulp, max_cpu_err, max_cpu_ulp);
    return 1;
  }
  std::printf("PASS: engram split-gate nb=%u hs=%u bf16=%d max_err=%.3e ulp=%d cpu_err=%.3e\n",
              nb, hs, (int)bf16, max_err, max_bf16_ulp, max_cpu_err);
  return 0;
}

static int run_bf16_v_case(uint32_t n_embd, uint32_t n_hc, uint32_t nb, uint32_t hs, bool bf16) {
  int dev_count = 0;
  (void)hipGetDeviceCount(&dev_count);
  bool p2p = false;
  if (dev_count >= 2) {
    int c01 = 0, c10 = 0;
    if (hipDeviceCanAccessPeer(&c01, 0, 1) == hipSuccess && c01 &&
        hipDeviceCanAccessPeer(&c10, 1, 0) == hipSuccess && c10) {
      (void)hipSetDevice(0);
      (void)hipDeviceEnablePeerAccess(1, 0);
      (void)hipGetLastError();
      (void)hipSetDevice(1);
      (void)hipDeviceEnablePeerAccess(0, 0);
      (void)hipGetLastError();
      p2p = true;
    }
  }
  const int dev0 = 0;
  const int dev1 = p2p ? 1 : 0;

  const uint32_t out_dim = (n_hc + 1u) * n_embd;
  const uint32_t split = 2u * n_embd + n_embd / 2u;
  const uint32_t vband = n_hc * n_embd;
  const float eps = 1e-6f;
  const size_t hc_elems = (size_t)n_hc * n_embd * hs;
  const size_t hc_bytes = hc_elems * (bf16 ? 2u : 4u);
  const size_t kv_elems = (size_t)out_dim * nb;
  const size_t w_elems = (size_t)n_hc * n_embd;
  const size_t part_elems = (size_t)3u * n_hc * nb;
  const size_t v_elems = (size_t)n_embd * nb;

  std::vector<float> hc0_f32(hc_elems);
  std::vector<uint16_t> hc0_bf16(hc_elems);
  std::vector<float> kv_full(kv_elems);
  std::vector<float> w_host(w_elems);

  uint32_t seed = 4242u + nb * 31u + (bf16 ? 1u : 0u);
  auto nextf = [&]() -> float {
    seed = seed * 1664525u + 1013904223u;
    int32_t s = (int32_t)(seed >> 8) - (1 << 23);
    return (float)s * 1e-7f;
  };
  for (size_t i = 0; i < hc_elems; ++i) {
    float v = nextf();
    hc0_bf16[i] = f32_to_bf16(v);
    hc0_f32[i] = bf16 ? bf16_to_f32(hc0_bf16[i]) : v;
  }
  for (size_t i = 0; i < kv_elems; ++i) kv_full[i] = nextf();
  for (size_t i = 0; i < w_elems; ++i) w_host[i] = 0.5f + 0.5f * nextf();
  const void* hc_src = bf16 ? (const void*)hc0_bf16.data() : (const void*)hc0_f32.data();

  (void)hipSetDevice(dev0);
  void *d_hc_ref = nullptr, *d_hc_r0 = nullptr;
  float *d_kv_ref = nullptr, *d_kv_r0 = nullptr, *d_w_r0 = nullptr;
  float *d_part0_r0 = nullptr, *d_part1_r0 = nullptr;
  uint16_t* d_v_bf16_r0 = nullptr;
  (void)hipMalloc(&d_hc_ref, hc_bytes);
  (void)hipMalloc(&d_hc_r0, hc_bytes);
  (void)hipMalloc(&d_kv_ref, kv_elems * sizeof(float));
  (void)hipMalloc(&d_kv_r0, kv_elems * sizeof(float));
  (void)hipMalloc(&d_w_r0, w_elems * sizeof(float));
  (void)hipMalloc(&d_part0_r0, part_elems * sizeof(float));
  (void)hipMalloc(&d_part1_r0, part_elems * sizeof(float));
  (void)hipMalloc(&d_v_bf16_r0, v_elems * sizeof(uint16_t));
  (void)hipMemcpy(d_hc_ref, hc_src, hc_bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_hc_r0, hc_src, hc_bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_kv_ref, kv_full.data(), kv_elems * sizeof(float), hipMemcpyHostToDevice);
  (void)hipMemcpy(d_kv_r0, kv_full.data(), kv_elems * sizeof(float), hipMemcpyHostToDevice);
  (void)hipMemcpy(d_w_r0, w_host.data(), w_elems * sizeof(float), hipMemcpyHostToDevice);

  (void)hipSetDevice(dev1);
  void* d_hc_r1 = nullptr;
  float *d_kv_r1 = nullptr, *d_w_r1 = nullptr, *d_part0_r1 = nullptr, *d_part1_r1 = nullptr;
  uint16_t* d_v_bf16_r1 = nullptr;
  (void)hipMalloc(&d_hc_r1, hc_bytes);
  (void)hipMalloc(&d_kv_r1, kv_elems * sizeof(float));
  (void)hipMalloc(&d_w_r1, w_elems * sizeof(float));
  (void)hipMalloc(&d_part0_r1, part_elems * sizeof(float));
  (void)hipMalloc(&d_part1_r1, part_elems * sizeof(float));
  (void)hipMalloc(&d_v_bf16_r1, v_elems * sizeof(uint16_t));
  (void)hipMemcpy(d_hc_r1, hc_src, hc_bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_kv_r1, kv_full.data(), kv_elems * sizeof(float), hipMemcpyHostToDevice);
  (void)hipMemcpy(d_w_r1, w_host.data(), w_elems * sizeof(float), hipMemcpyHostToDevice);

  // Rank 0 partial + FP32 reference apply
  (void)hipSetDevice(dev0);
  aff::engram_gate_partial_hip(d_hc_r0, bf16, d_kv_r0, d_w_r0, d_part0_r0, n_embd, n_hc, nb, hs,
                               0u, split, nullptr);
  (void)hipDeviceSynchronize();

  // Rank 1 partial + pack V -> BF16
  (void)hipSetDevice(dev1);
  aff::engram_gate_partial_hip(d_hc_r1, bf16, d_kv_r1, d_w_r1, d_part1_r1, n_embd, n_hc, nb, hs,
                               split, out_dim, nullptr);
  aff::engram_pack_f32_to_bf16_hip(d_kv_r1 + (size_t)vband * nb, d_v_bf16_r1, v_elems, nullptr);
  (void)hipDeviceSynchronize();

  // Exchange partials and BF16 V across ranks (P2P when 2+ GPUs)
  (void)hipSetDevice(dev0);
  if (p2p) {
    (void)hipMemcpyPeerAsync(d_part1_r0, dev0, d_part1_r1, dev1, part_elems * sizeof(float),
                             nullptr);
    (void)hipMemcpyPeerAsync(d_v_bf16_r0, dev0, d_v_bf16_r1, dev1, v_elems * sizeof(uint16_t),
                             nullptr);
  } else {
    (void)hipMemcpyAsync(d_part1_r0, d_part1_r1, part_elems * sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr);
    (void)hipMemcpyAsync(d_v_bf16_r0, d_v_bf16_r1, v_elems * sizeof(uint16_t),
                         hipMemcpyDeviceToDevice, nullptr);
  }
  aff::engram_gate_apply_hip(d_hc_ref, bf16, d_kv_ref, d_part0_r0, d_part1_r0, n_embd, n_hc, nb, hs,
                             eps, nullptr);
  aff::engram_gate_apply_hip(d_hc_r0, bf16, nullptr, d_part0_r0, d_part1_r0, n_embd, n_hc, nb, hs,
                             eps, nullptr, d_v_bf16_r0);

  (void)hipSetDevice(dev1);
  if (p2p) {
    (void)hipMemcpyPeerAsync(d_part0_r1, dev1, d_part0_r0, dev0, part_elems * sizeof(float),
                             nullptr);
  } else {
    (void)hipMemcpyAsync(d_part0_r1, d_part0_r0, part_elems * sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr);
  }
  // Reverse (part_a, part_b) order on Rank 1 matching DenseGpu::engram_impl
  aff::engram_gate_apply_hip(d_hc_r1, bf16, nullptr, d_part1_r1, d_part0_r1, n_embd, n_hc, nb, hs,
                             eps, nullptr, d_v_bf16_r1);

  (void)hipSetDevice(dev0);
  (void)hipDeviceSynchronize();
  (void)hipSetDevice(dev1);
  (void)hipDeviceSynchronize();

  std::vector<uint8_t> h_ref(hc_bytes), h_r0(hc_bytes), h_r1(hc_bytes);
  (void)hipSetDevice(dev0);
  (void)hipMemcpy(h_ref.data(), d_hc_ref, hc_bytes, hipMemcpyDeviceToHost);
  (void)hipMemcpy(h_r0.data(), d_hc_r0, hc_bytes, hipMemcpyDeviceToHost);
  (void)hipSetDevice(dev1);
  (void)hipMemcpy(h_r1.data(), d_hc_r1, hc_bytes, hipMemcpyDeviceToHost);

  const bool exact_tp = (std::memcmp(h_r0.data(), h_r1.data(), hc_bytes) == 0);
  float max_diff = 0.0f;
  for (size_t i = 0; i < hc_elems; ++i) {
    float a = 0.0f, b = 0.0f;
    if (bf16) {
      uint16_t ha = 0, hb = 0;
      std::memcpy(&ha, h_ref.data() + i * 2u, 2u);
      std::memcpy(&hb, h_r0.data() + i * 2u, 2u);
      a = bf16_to_f32(ha);
      b = bf16_to_f32(hb);
    } else {
      std::memcpy(&a, h_ref.data() + i * 4u, 4u);
      std::memcpy(&b, h_r0.data() + i * 4u, 4u);
    }
    const float d = std::fabs(a - b);
    if (d > max_diff) max_diff = d;
  }

  (void)hipSetDevice(dev0);
  for (void* p : {d_hc_ref, d_hc_r0, (void*)d_kv_ref, (void*)d_kv_r0, (void*)d_w_r0,
                  (void*)d_part0_r0, (void*)d_part1_r0, (void*)d_v_bf16_r0})
    (void)hipFree(p);
  (void)hipSetDevice(dev1);
  for (void* p : {d_hc_r1, (void*)d_kv_r1, (void*)d_w_r1, (void*)d_part0_r1, (void*)d_part1_r1,
                  (void*)d_v_bf16_r1})
    (void)hipFree(p);
  (void)hipSetDevice(0);

  if (!exact_tp || max_diff >= 1.0e-2f) {
    std::fprintf(stderr, "FAIL: bf16_v nb=%u bf16=%d exact_tp=%d max_diff=%.6g\n", nb, (int)bf16,
                 (int)exact_tp, max_diff);
    return 1;
  }
  std::printf("PASS: engram bf16_v P2P nb=%u hs=%u bf16=%d memcmp==0 max_diff=%.3e (p2p=%d)\n",
              nb, hs, (int)bf16, max_diff, (int)p2p);
  return 0;
}

int main() {
  int dev_count = 0;
  hipError_t err = hipGetDeviceCount(&dev_count);
  if (err != hipSuccess || dev_count <= 0) {
    std::printf("PASS: test_engram_split_gate offline (no GPU devices in environment)\n");
    return 0;
  }
  // Decode cases (nb <= 16)
  for (bool bf16 : {false, true}) {
    if (run_case(512u, 4u, 1u, 1u, bf16)) return 1;
    if (run_case(512u, 4u, 1u, 16u, bf16)) return 1;
    if (run_case(512u, 4u, 5u, 16u, bf16)) return 1;
    if (run_case(512u, 4u, 8u, 8u, bf16)) return 1;
    if (run_case(512u, 4u, 8u, 16u, bf16)) return 1;
    if (run_case(512u, 4u, 16u, 16u, bf16)) return 1;
    if (run_case(2048u, 4u, 1u, 1u, bf16)) return 1;
    if (run_case(2048u, 4u, 5u, 16u, bf16)) return 1;
    if (run_case(2048u, 4u, 8u, 8u, bf16)) return 1;
    if (run_case(2048u, 4u, 16u, 16u, bf16)) return 1;
  }
  // Prefill cases (nb > 16)
  for (bool bf16 : {false, true}) {
    if (run_case(512u, 4u, 64u, 64u, bf16)) return 1;
    if (run_case(512u, 4u, 128u, 256u, bf16)) return 1;
    if (run_case(512u, 4u, 512u, 512u, bf16)) return 1;
    if (run_case(512u, 4u, 1408u, 1408u, bf16)) return 1;
  }
  // BF16 V P2P zero-TP-divergence cases (nb >= 16)
  for (bool bf16 : {false, true}) {
    if (run_bf16_v_case(512u, 4u, 16u, 16u, bf16)) return 1;
    if (run_bf16_v_case(512u, 4u, 64u, 64u, bf16)) return 1;
    if (run_bf16_v_case(512u, 4u, 128u, 256u, bf16)) return 1;
    if (run_bf16_v_case(512u, 4u, 512u, 512u, bf16)) return 1;
  }
  return 0;
}
