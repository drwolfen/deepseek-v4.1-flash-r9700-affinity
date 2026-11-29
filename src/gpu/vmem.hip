#include "gpu/vmem.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace aff {
namespace {

hipMemAllocationProp device_prop(int dev) {
  hipMemAllocationProp p = {};
  p.type = hipMemAllocationTypePinned;
  p.location.type = hipMemLocationTypeDevice;
  p.location.id = dev;
  return p;
}

std::string hip_err(const std::string& what, hipError_t e) {
  return what + ": " + hipGetErrorString(e);
}

struct DevGuard {
  int prev = -1;
  bool restore = false;
  explicit DevGuard(int dev) {
    if (dev >= 0 && hipGetDevice(&prev) == hipSuccess && prev != dev) {
      if (hipSetDevice(dev) == hipSuccess) restore = true;
    }
  }
  ~DevGuard() {
    if (restore) (void)hipSetDevice(prev);
  }
  DevGuard(const DevGuard&) = delete;
  DevGuard& operator=(const DevGuard&) = delete;
};

size_t align_up_gran(size_t bytes, size_t gran, size_t cap) {
  if (!gran) return std::min(bytes, cap);
  if (bytes > std::numeric_limits<size_t>::max() - (gran - 1)) return cap;
  return std::min(cap, (bytes + gran - 1) / gran * gran);
}

// Allocate and immediately free one 4 KiB pinned host page on the active card so KFD settles
// deferred VM unmap / page-table invalidations before physical backing is freed or remapped.
void dev_settle_maps(int dev) {
  DevGuard dg(dev);
  void* p = nullptr;
  if (hipHostMalloc(&p, 4096, hipHostMallocDefault) == hipSuccess && p) (void)hipHostFree(p);
}

}  // namespace

bool VirtualSpan::granularity_for(int dev, size_t* out, std::string* err) {
  const hipMemAllocationProp p = device_prop(dev);
  const hipError_t e =
      hipMemGetAllocationGranularity(out, &p, hipMemAllocationGranularityRecommended);
  if (e != hipSuccess) {
    if (err) *err = hip_err("hipMemGetAllocationGranularity", e);
    return false;
  }
  if (!*out) {
    if (err) *err = "hipMemGetAllocationGranularity returned 0";
    return false;
  }
  return true;
}

VirtualSpan::VirtualSpan(VirtualSpan&& o) noexcept { *this = std::move(o); }

VirtualSpan& VirtualSpan::operator=(VirtualSpan&& o) noexcept {
  if (this != &o) {
    release();
    dev_ = o.dev_; base_ = o.base_; reserved_ = o.reserved_;
    committed_ = o.committed_; gran_ = o.gran_; chunks_ = std::move(o.chunks_);
    o.dev_ = -1; o.base_ = nullptr; o.reserved_ = o.committed_ = o.gran_ = 0;
    o.chunks_.clear();
  }
  return *this;
}

VirtualSpan::~VirtualSpan() { release(); }

bool VirtualSpan::reserve(int dev, size_t bytes, std::string* err) {
  release();
  if (!granularity_for(dev, &gran_, err)) return false;
  DevGuard dg(dev);
  reserved_ = align_up_gran(bytes, gran_, std::numeric_limits<size_t>::max() / gran_ * gran_);
  if (!reserved_) reserved_ = gran_;
  void* p = nullptr;
  // Address 0 and flags 0: let the driver place it. A fixed hint buys nothing here and fails on a
  // busy address space for no reason.
  const hipError_t e = hipMemAddressReserve(&p, reserved_, 0, nullptr, 0);
  if (e != hipSuccess) {
    if (err) *err = hip_err("hipMemAddressReserve of " + std::to_string(reserved_ >> 20) + " MiB", e);
    reserved_ = 0;
    gran_ = 0;
    return false;
  }
  dev_ = dev;
  base_ = static_cast<char*>(p);
  committed_ = 0;
  return true;
}

bool VirtualSpan::commit_chunk(size_t add, hipStream_t zero_on, std::string* err) {
  const hipMemAllocationProp prop = device_prop(dev_);
  hipMemAccessDesc access = {};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;

  const size_t off = committed_;
  const size_t want = off + add;
  hipMemGenericAllocationHandle_t h{};
  hipError_t e = hipMemCreate(&h, add, &prop, 0);
  if (e != hipSuccess) {
    if (err) *err = hip_err("hipMemCreate of " + std::to_string(add >> 20) + " MiB", e) +
                    " with " + std::to_string(off >> 20) + " MiB already backed";
    return false;
  }
  e = hipMemMap(base_ + off, add, 0, h, 0);
  if (e != hipSuccess) {
    (void)hipMemRelease(h);
    if (err) *err = hip_err("hipMemMap", e);
    return false;
  }
  // OVER THE WHOLE MAPPED PREFIX, not just the new part. This driver refuses hipMemSetAccess on a
  // second range inside a reservation — every growth of an already-mapped span returns "invalid
  // argument", at any offset and any alignment (measured). Restating access for the whole
  // contiguous prefix is what it accepts, and it is one call per growth rather than per page.
  e = hipMemSetAccess(base_, want, &access, 1);
  if (e != hipSuccess) {
    (void)hipMemUnmap(base_ + off, add);
    dev_settle_maps(dev_);
    (void)hipMemRelease(h);
    if (err) *err = hip_err("hipMemSetAccess", e);
    return false;
  }
  // Zeroed on arrival when requested, because buffers like KV are read before they are fully
  // written — whereas expert slabs are overwritten by H2D DMA before publish and pass zero_on ==
  // nullptr to skip hipMemsetAsync.
  if (zero_on != nullptr) {
    if (((reinterpret_cast<uintptr_t>(base_ + off) & 3u) == 0u) && ((add & 3u) == 0u))
      e = hipMemsetAsync(base_ + off, 0, add, zero_on);
    else
      e = hipMemsetD8Async(reinterpret_cast<hipDeviceptr_t>(base_ + off), 0, add, zero_on);
    if (e == hipSuccess) e = hipStreamSynchronize(zero_on);
    if (e != hipSuccess) {
      (void)hipMemUnmap(base_ + off, add);
      dev_settle_maps(dev_);
      (void)hipMemRelease(h);
      if (err) *err = hip_err("hipMemsetAsync", e);
      return false;
    }
  }
  chunks_.push_back({h, add});
  committed_ = want;
  return true;
}

bool VirtualSpan::commit_to(size_t bytes, hipStream_t zero_on, std::string* err) {
  if (!base_) { if (err) *err = "commit_to on an unreserved span"; return false; }
  const size_t want = align_up_gran(bytes, gran_, reserved_);
  if (want <= committed_) return true;

  // THE WHOLE GROWTH IN ONE MAPPING, not one per granularity unit. hipMemMap and hipMemSetAccess
  // rebuild page tables over the range, so a loop that adds one unit at a time is quadratic in the
  // unit count: at 65536 positions that is ~135 units and unnoticeable, at 1M it is thousands and
  // the process sits at 100% of one core for a quarter of an hour with the cards idle. hipMemCreate
  // takes any multiple of the granularity, so there is no reason to subdivide.
  DevGuard dg(dev_);
  return commit_chunk(want - committed_, zero_on, err);
}

bool VirtualSpan::commit_segments(size_t target_bytes, size_t seg_bytes, hipStream_t zero_on,
                                  std::string* err) {
  if (!base_) { if (err) *err = "commit_segments on an unreserved span"; return false; }
  const size_t want = align_up_gran(target_bytes, gran_, reserved_);
  if (want <= committed_) return true;

  const size_t raw_seg = seg_bytes ? seg_bytes : (size_t{512} << 20);
  size_t seg = align_up_gran(raw_seg, gran_, std::numeric_limits<size_t>::max() / gran_ * gran_);
  if (!seg) seg = gran_;

  DevGuard dg(dev_);
  while (committed_ < want) {
    const size_t add = std::min(seg, want - committed_);
    if (!commit_chunk(add, zero_on, err)) return false;
  }
  return true;
}

bool VirtualSpan::decommit_to(size_t bytes, std::string* err) {
  if (!base_) return true;
  DevGuard dg(dev_);
  // Whole mappings only: a chunk is released when the target falls below its base, never split.
  // The caller asking for a size inside a chunk keeps that chunk, so this is conservative — it
  // never unmaps memory the caller might still be reading.
  const size_t want = align_up_gran(bytes, gran_, reserved_);
  while (!chunks_.empty() && committed_ - chunks_.back().second >= want) {
    const size_t sz = chunks_.back().second;
    const size_t off = committed_ - sz;
    const hipError_t e = hipMemUnmap(base_ + off, sz);
    if (e != hipSuccess) { if (err) *err = hip_err("hipMemUnmap", e); return false; }
    dev_settle_maps(dev_);
    (void)hipMemRelease(chunks_.back().first);
    chunks_.pop_back();
    committed_ = off;
  }
  return true;
}

void VirtualSpan::release() {
  if (base_) {
    std::string ignored;
    (void)decommit_to(0, &ignored);
    (void)hipMemAddressFree(base_, reserved_);
  }
  dev_ = -1;
  base_ = nullptr;
  reserved_ = committed_ = gran_ = 0;
  chunks_.clear();
}

}  // namespace aff
