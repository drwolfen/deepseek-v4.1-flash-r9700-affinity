#include "gpu/keepalive.h"
#include "gpu/hip_common.h"

#include <atomic>
#include <chrono>
#include <ctime>
#include <mutex>
#include <thread>

namespace aff {

namespace {
// Pure arithmetic: no loads, no stores on the taken path. A memory-touching keepalive would work
// equally well but would compete for the bandwidth decode is entirely made of.
//
// The store is unreachable — `a` starts non-negative and only grows — but the compiler cannot prove
// it, so the loop survives optimisation. `kIters` sets its duration.
__global__ void keepalive_kernel(float* __restrict__ sink, uint32_t iters) {
  float a = (float)threadIdx.x;
  for (uint32_t i = 0; i < iters; ++i) a = fmaf(a, 1.0000001f, 1.0f);
  if (a < 0.0f) sink[0] = a;
}

constexpr uint32_t kIters = 8000;

std::atomic<uint32_t> g_keepalive_active{0};
std::atomic<int64_t> g_last_active_ns[kMaxGpuDevices]{};

// nanosleep rather than a spin: the CPU is doing expert arithmetic on every core during exactly the
// window this covers, and taking a core from it to save a few microseconds of GPU dispatch would be
// a straight loss. Overshoot is fine: the interval is set below the threshold with margin.
void sleep_us(double us) {
  if (us <= 0) return;
  timespec ts{};
  ts.tv_sec = 0;
  ts.tv_nsec = (long)(us * 1000.0);
  nanosleep(&ts, nullptr);
}
} // namespace

struct GpuKeepalive::Impl {
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
};

void keepalive_notify_active(int dev) {
  if (!g_keepalive_active.load(std::memory_order_relaxed)) return;
  if (dev < 0) dev = aff_get_device_cached();
  if (dev < 0 || dev >= (int)kMaxGpuDevices) return;
  const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
  g_last_active_ns[dev].store(now_ns, std::memory_order_relaxed);
}

bool keepalive_ping_device(int dev) {
  if (dev < 0 || dev >= (int)kMaxGpuDevices) return false;
  struct PingState {
    std::mutex mu;
    hipStream_t stream = nullptr;
    float* sink = nullptr;
    ~PingState() {
      if (sink) (void)hipFree(sink);
      if (stream) (void)hipStreamDestroy(stream);
    }
  };
  static PingState slots[kMaxGpuDevices];
  PingState& s = slots[dev];
  std::lock_guard<std::mutex> lk(s.mu);
  if (aff_set_device_force(dev) != hipSuccess) return false;
  if (!s.stream) {
    int lo = 0, hi = 0;
    (void)hipDeviceGetStreamPriorityRange(&lo, &hi);
    if (hipStreamCreateWithPriority(&s.stream, hipStreamNonBlocking, lo) != hipSuccess) {
      s.stream = nullptr;
      return false;
    }
  }
  if (!s.sink) {
    if (hipMalloc(&s.sink, sizeof(float)) != hipSuccess) {
      s.sink = nullptr;
      return false;
    }
  }
  hipLaunchKernelGGL(keepalive_kernel, dim3(1), dim3(256), 0, s.stream, s.sink, kIters);
  return hipStreamSynchronize(s.stream) == hipSuccess;
}

GpuKeepalive::~GpuKeepalive() { stop(); }

bool GpuKeepalive::start(const std::vector<int>& devices, double interval_us) {
  if (running_ || devices.empty()) return false;
  g_keepalive_active.fetch_add(1u, std::memory_order_relaxed);
  impl_ = new Impl();
  const int64_t interval_ns = interval_us > 0.0 ? (int64_t)(interval_us * 1000.0) : 0;
  for (int dev : devices) {
    impl_->th.emplace_back([this, dev, interval_us, interval_ns] {
      if (aff_set_device_force(dev) != hipSuccess) return;
      // Lowest priority the driver offers, so the heartbeat can never take a turn ahead of real
      // work. It exists to fill idle time, not to compete for the device.
      int lo = 0, hi = 0;
      (void)hipDeviceGetStreamPriorityRange(&lo, &hi);
      hipStream_t st;
      if (hipStreamCreateWithPriority(&st, hipStreamNonBlocking, lo) != hipSuccess) return;
      float* sink = nullptr;
      if (hipMalloc(&sink, sizeof(float)) != hipSuccess) { (void)hipStreamDestroy(st); return; }
      // Sleep for the interval MINUS what the launch and synchronise already cost. Sleeping the
      // full interval on top of the round trip would drift past the threshold on a loaded machine,
      // which is the one failure mode that makes this useless.
      while (!impl_->stop.load(std::memory_order_relaxed)) {
        const auto t0 = std::chrono::steady_clock::now();
        if (interval_ns > 0 && dev >= 0 && dev < (int)kMaxGpuDevices) {
          const int64_t now_ns = t0.time_since_epoch().count();
          const int64_t last_ns = g_last_active_ns[dev].load(std::memory_order_relaxed);
          if (last_ns > 0 && (now_ns - last_ns) < interval_ns) {
            sleep_us((double)(interval_ns - (now_ns - last_ns)) * 1e-3);
            continue;
          }
        }
        hipLaunchKernelGGL(keepalive_kernel, dim3(1), dim3(256), 0, st, sink, kIters);
        if (hipStreamSynchronize(st) != hipSuccess) break;
        const double spent =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6;
        sleep_us(interval_us - spent);
      }
      (void)hipFree(sink);
      (void)hipStreamDestroy(st);
    });
  }
  running_ = true;
  return true;
}

void GpuKeepalive::stop() {
  if (!impl_) return;
  impl_->stop.store(true, std::memory_order_relaxed);
  for (auto& t : impl_->th) if (t.joinable()) t.join();
  delete impl_;
  impl_ = nullptr;
  running_ = false;
  g_keepalive_active.fetch_sub(1u, std::memory_order_relaxed);
}

} // namespace aff
