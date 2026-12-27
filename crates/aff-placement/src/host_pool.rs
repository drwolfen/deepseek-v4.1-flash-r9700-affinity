//! Explicitly owned anonymous RAM pool for host-tier routed experts (`HostExpertPool`).
//!
//! Improvements over C++ `src/engine/host_pool.cpp`:
//! - Scalable parallel NUMA0 hugepage pre-touch: `min(cores / 2, 16)` threads (instead of 4),
//!   pinned to NUMA0 via `aff_core::pin_thread_numa0()`.
//! - Rayon/worker parallel `pread` + transform + shard straight into the anonymous mapping.
//! - Parallel `posix_fadvise(DONTNEED)` across loaded experts to release duplicate page cache.

use aff_core::{
    detect_gpu_numa_node, mbind_preferred_node, numa::parse_cpulist, pin_thread_numa0,
    pin_thread_numa1, K_POOL_ALIGN,
};
use aff_format::AffReader;
use rayon::prelude::*;
use std::collections::HashSet;
use std::ffi::c_void;
use std::fs;
use std::os::unix::io::RawFd;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Barrier;
use std::thread;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HostPoolError {
    #[error("{0}")]
    Message(String),
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HostPoolStats {
    pub pooled: u64,
    pub ssd: u64,
    pub bytes: u64,
    pub ssd_reads: u64,
    pub thp_bytes: u64,
    pub load_seconds: f64,
    pub load_gbps: f64,
}

#[inline]
fn should_warn_compact_unevictable(val: &str) -> bool {
    val.trim() == "1"
}

#[inline]
fn fast_startup_enabled() -> bool {
    match std::env::var("AFF_FAST_STARTUP") {
        Ok(v) if !v.trim().is_empty() => v.trim() != "0",
        _ => true,
    }
}

/// Returns the count of CPUs on NUMA node 0 from sysfs, or 0 if unavailable.
pub fn numa0_cpu_count() -> usize {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string("/sys/devices/system/node/node0/cpulist")
            .ok()
            .and_then(|t| parse_cpulist(&t))
            .map_or(0, |cpus| cpus.len())
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Returns the count of unique physical cores on NUMA node 0 from sysfs,
/// falling back to `(numa0_cpu_count() / 2).max(1)` when logical CPUs are known, or `0`.
pub fn numa0_phys_core_count() -> usize {
    #[cfg(target_os = "linux")]
    {
        let mut cores = HashSet::<u32>::new();
        if let Ok(entries) = fs::read_dir("/sys/devices/system/node/node0") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(s) = name.to_str() else {
                    continue;
                };
                let Some(rest) = s.strip_prefix("cpu") else {
                    continue;
                };
                if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                    continue;
                }
                let core_id_path = entry.path().join("topology/core_id");
                if let Ok(text) = fs::read_to_string(core_id_path) {
                    if let Ok(id) = text.trim().parse::<u32>() {
                        cores.insert(id);
                    }
                }
            }
        }
        if !cores.is_empty() {
            return cores.len();
        }
        let n0 = numa0_cpu_count();
        if n0 > 0 {
            (n0 / 2).max(1)
        } else {
            0
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Scalable NUMA0 pre-touch thread count: honors `AFF_POOL_PRETOUCH_THREADS` when set to a
/// positive integer (clamped to `[1, 64]`), otherwise `min(cores / 2, cap)` clamped to
/// `[1, n_pages]`, where `cap` is `numa0_phys_core_count().clamp(4, 16)` under `AFF_FAST_STARTUP=1`
/// (default) or `16` when off. Capping to physical cores avoids `mmap_lock` / SMT convoys during
/// parallel `MADV_POPULATE_WRITE`.
#[inline]
pub fn pretouch_thread_count(cores: usize, n_pages: u64) -> usize {
    if let Ok(v) = std::env::var("AFF_POOL_PRETOUCH_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n > 0 {
                return (n.clamp(1, 64) as u64).min(n_pages).max(1) as usize;
            }
        }
    }
    if n_pages == 0 {
        return 1;
    }
    let cap = if fast_startup_enabled() {
        let phys = numa0_phys_core_count();
        if phys > 0 { phys.clamp(4, 16) } else { 16 }
    } else {
        16
    };
    let half = (cores / 2).clamp(1, cap);
    (half as u64).min(n_pages).max(1) as usize
}

/// Reads a named field (e.g. `"MemAvailable:"`) from `/proc/meminfo` in bytes; 0 on failure.
pub fn meminfo_bytes(key: &str) -> u64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kb) = tok.parse::<u64>() {
                    return kb.saturating_mul(1024);
                }
            }
            break;
        }
    }
    0
}

/// Parses `/proc/self/smaps` to report `AnonHugePages` bytes for the VMA starting at `base`.
pub fn thp_bytes_of(base: *const u8) -> u64 {
    if base.is_null() {
        return 0;
    }
    let Ok(text) = fs::read_to_string("/proc/self/smaps") else {
        return 0;
    };
    let target = base as usize;
    let mut in_vma = false;
    for line in text.lines() {
        if let Some((range, _)) = line.split_once(' ') {
            if let Some((lo_hex, _hi_hex)) = range.split_once('-') {
                if let Ok(lo) = usize::from_str_radix(lo_hex, 16) {
                    if in_vma {
                        break;
                    }
                    in_vma = lo == target;
                    continue;
                }
            }
        }
        if in_vma {
            if let Some(rest) = line.strip_prefix("AnonHugePages:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(kb) = tok.parse::<u64>() {
                        return kb << 10;
                    }
                }
                break;
            }
        }
    }
    0
}

fn pread_exact(fd: RawFd, mut dst: *mut u8, mut len: usize, mut off: u64) -> bool {
    while len > 0 {
        let rc = unsafe { libc::pread(fd, dst as *mut c_void, len, off as libc::off_t) };
        if rc <= 0 {
            if rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return false;
        }
        let n = rc as usize;
        dst = unsafe { dst.add(n) };
        len -= n;
        off += n as u64;
    }
    true
}

pub struct HostExpertPool {
    fd: RawFd,
    layer_base_off: Vec<u64>,
    layer_stride: Vec<u64>,
    layer_out_stride: Vec<u64>,
    expert_pool_off: u64,
    base: *mut u8,
    alloc_bytes: u64,
    stride: u64,
    out_stride: u64,
    n_layer: u32,
    n_expert: u32,
    n_stage: u64,
    stage0: u64,
    tight_packed: bool,
    slot: Vec<i64>,
    byte_off: Vec<u64>,
    ssd_reads: AtomicU64,
    stats: HostPoolStats,
}

// SAFETY: `base` points to an exclusively-owned anonymous mmap freed in Drop;
// concurrent reads and disjoint-slot writes follow the same thread contract as C++ HostExpertPool.
unsafe impl Send for HostExpertPool {}
unsafe impl Sync for HostExpertPool {}

impl Default for HostExpertPool {
    fn default() -> Self {
        Self::new()
    }
}

impl HostExpertPool {
    pub fn new() -> Self {
        Self {
            fd: -1,
            layer_base_off: Vec::new(),
            layer_stride: Vec::new(),
            layer_out_stride: Vec::new(),
            expert_pool_off: 0,
            base: ptr::null_mut(),
            alloc_bytes: 0,
            stride: 0,
            out_stride: 0,
            n_layer: 0,
            n_expert: 0,
            n_stage: 0,
            stage0: 0,
            tight_packed: false,
            slot: Vec::new(),
            byte_off: Vec::new(),
            ssd_reads: AtomicU64::new(0),
            stats: HostPoolStats::default(),
        }
    }

    fn unmap(&mut self) {
        if !self.base.is_null() && self.alloc_bytes > 0 {
            unsafe {
                let _ = libc::munmap(self.base as *mut c_void, self.alloc_bytes as usize);
            }
        }
        self.base = ptr::null_mut();
        self.alloc_bytes = 0;
    }

    /// Initializes the RAM pool from `aff`, admitting `wanted(layer, expert)` experts hottest-first
    /// up to `budget_bytes` (clamped by `MemAvailable - reserve_bytes` when `reserve_bytes > 0`).
    ///
    /// Optional `transform(layer, src, dst)` permutes/shards container bytes into device slab layout
    /// on parallel reader threads.
    #[allow(clippy::too_many_arguments)]
    pub fn init<W, T>(
        &mut self,
        aff: &AffReader,
        budget_bytes: u64,
        wanted: W,
        n_layer: u32,
        n_expert: u32,
        transform: Option<T>,
        out_stride: u64,
        n_stage: u64,
        reserve_bytes: u64,
    ) -> Result<(), HostPoolError>
    where
        W: FnMut(u32, u32) -> bool,
        T: Fn(u32, &[u8], &mut [u8]) + Sync,
    {
        self.init_with_layer_strides(
            aff,
            budget_bytes,
            wanted,
            n_layer,
            n_expert,
            transform,
            None,
            out_stride,
            n_stage,
            reserve_bytes,
        )
    }

    /// Initializes the RAM pool with per-layer transformed RAM strides (`layer_out_strides`).
    ///
    /// When `n_stage == 0` and all `n_layer * n_expert` experts are wanted and fit inside
    /// `budget_bytes`, experts are packed tightly using `byte_off` with 0 wasted RAM. Partial/LRU
    /// pools allocate `max(layer_out_stride)` slots so free slots remain layer-interchangeable.
    #[allow(clippy::too_many_arguments)]
    pub fn init_with_layer_strides<W, T>(
        &mut self,
        aff: &AffReader,
        mut budget_bytes: u64,
        mut wanted: W,
        n_layer: u32,
        n_expert: u32,
        transform: Option<T>,
        layer_out_strides: Option<&[u64]>,
        fallback_out_stride: u64,
        n_stage: u64,
        reserve_bytes: u64,
    ) -> Result<(), HostPoolError>
    where
        W: FnMut(u32, u32) -> bool,
        T: Fn(u32, &[u8], &mut [u8]) + Sync,
    {
        self.unmap();
        if n_layer == 0 || n_expert == 0 || (n_layer as u64) > aff.layer_count() {
            return Err(HostPoolError::Message(
                "invalid layer/expert dimensions for host pool".into(),
            ));
        }
        if let Some(los) = layer_out_strides {
            if los.len() < n_layer as usize {
                return Err(HostPoolError::Message(
                    "layer_out_strides shorter than n_layer".into(),
                ));
            }
        }
        self.fd = aff.raw_fd();
        self.expert_pool_off = aff.header().expert_pool_off;
        self.layer_base_off = (0..n_layer as usize)
            .map(|l| aff.layer(l).base_off)
            .collect();
        self.layer_stride = (0..n_layer as usize)
            .map(|l| aff.layer(l).stride)
            .collect();
        self.n_layer = n_layer;
        self.n_expert = n_expert;
        let total = (n_layer as usize).saturating_mul(n_expert as usize);
        self.slot = vec![-1i64; total];
        self.byte_off = vec![u64::MAX; total];
        self.tight_packed = false;
        self.stride = self.layer_stride.iter().copied().max().unwrap_or(0);
        if self.stride == 0 || self.layer_stride.contains(&0) {
            return Err(HostPoolError::Message(
                "container reports a zero expert stride".into(),
            ));
        }

        self.layer_out_stride = if transform.is_some() {
            if let Some(los) = layer_out_strides {
                (0..n_layer as usize)
                    .map(|l| {
                        if los[l] != 0 {
                            los[l]
                        } else {
                            self.layer_stride[l]
                        }
                    })
                    .collect()
            } else if fallback_out_stride != 0 {
                vec![fallback_out_stride; n_layer as usize]
            } else {
                self.layer_stride.clone()
            }
        } else {
            self.layer_stride.clone()
        };
        self.out_stride = self.layer_out_stride.iter().copied().max().unwrap_or(0);
        self.stats = HostPoolStats::default();
        self.ssd_reads.store(0, Ordering::Relaxed);

        if self.out_stride == 0 || self.layer_out_stride.contains(&0) {
            return Err(HostPoolError::Message(
                "transform declares a zero output stride".into(),
            ));
        }

        let mut want: Vec<u32> = Vec::with_capacity(total);
        for l in 0..n_layer {
            for e in 0..n_expert {
                if wanted(l, e) {
                    want.push(l * n_expert + e);
                }
            }
        }
        if want.is_empty() {
            return Err(HostPoolError::Message("nothing to pool".into()));
        }

        if let Some(prof) = aff.profile() {
            if prof.len() >= total {
                want.sort_by(|&a, &b| {
                    let pa = prof[a as usize];
                    let pb = prof[b as usize];
                    pb.total_cmp(&pa)
                });
            }
        }

        if reserve_bytes > 0 {
            let avail = meminfo_bytes("MemAvailable:");
            let ceiling = avail.saturating_sub(reserve_bytes);
            if ceiling > 0 && budget_bytes > ceiling {
                aff_ui::log::err(&format!(
                    "host pool: asked for {:.1} GiB, capping at {:.1} GiB — {:.1} GiB available, keeping {:.1} GiB free.\n",
                    (budget_bytes as f64) / 1_073_741_824.0,
                    (ceiling as f64) / 1_073_741_824.0,
                    (avail as f64) / 1_073_741_824.0,
                    (reserve_bytes as f64) / 1_073_741_824.0,
                ));
                budget_bytes = ceiling;
            }
        }

        let total_want_bytes: u64 = want
            .iter()
            .map(|&idx| self.layer_out_stride[(idx / n_expert) as usize])
            .fold(0u64, u64::saturating_add);
        let tight_full =
            n_stage == 0 && want.len() == total && budget_bytes >= total_want_bytes;

        let n_pool: u64;
        let plan_offsets: Vec<u64>;
        if tight_full {
            self.tight_packed = true;
            self.n_stage = 0;
            n_pool = want.len() as u64;
            self.stage0 = n_pool;
            self.stats.ssd = 0;
            let mut offs = Vec::with_capacity(want.len());
            let mut cur = 0u64;
            for &idx in &want {
                offs.push(cur);
                cur = cur.saturating_add(self.layer_out_stride[(idx / n_expert) as usize]);
            }
            self.alloc_bytes = cur;
            plan_offsets = offs;
        } else {
            let fit = budget_bytes / self.out_stride;
            self.n_stage = 0;
            if n_stage > 0 {
                for _pass in 0..2 {
                    let pooled =
                        (fit.saturating_sub(self.n_stage)).min(want.len() as u64) as usize;
                    let mut per_layer = vec![0u32; n_layer as usize];
                    for &idx in &want[pooled..] {
                        per_layer[(idx / n_expert) as usize] += 1;
                    }
                    let worst = per_layer.into_iter().max().unwrap_or(0);
                    let need = n_stage.min(worst as u64 + (worst / 4) as u64 + 4);
                    if need <= self.n_stage {
                        break;
                    }
                    self.n_stage = need;
                }
            }
            if self.n_stage > fit {
                self.n_stage = 0;
            }
            n_pool = (fit.saturating_sub(self.n_stage)).min(want.len() as u64);
            if n_pool == 0 {
                return Err(HostPoolError::Message(format!(
                    "budget holds no experts ({} MiB, {} MiB each)",
                    budget_bytes >> 20,
                    self.out_stride >> 20
                )));
            }
            self.stats.ssd = (want.len() as u64).saturating_sub(n_pool);
            self.alloc_bytes = (n_pool + self.n_stage) * self.out_stride;
            self.stage0 = n_pool;
            plan_offsets = (0..n_pool as usize)
                .map(|k| (k as u64) * self.out_stride)
                .collect();
        }

        let thp_first = match std::env::var("AFF_POOL_THP") {
            Ok(v) if v.starts_with('0') => false,
            _ => true,
        };
        let map_flags = libc::MAP_PRIVATE
            | libc::MAP_ANONYMOUS
            | if thp_first { 0 } else { libc::MAP_POPULATE };
        const K_ALIGN: usize = K_POOL_ALIGN as usize;
        let Some(reserve_len) = usize::try_from(self.alloc_bytes)
            .ok()
            .and_then(|n| n.checked_add(K_ALIGN))
        else {
            let mib = self.alloc_bytes >> 20;
            self.alloc_bytes = 0;
            self.stats.ssd = want.len() as u64;
            return Err(HostPoolError::Message(format!(
                "could not reserve {mib} MiB for the pool"
            )));
        };
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                reserve_len,
                libc::PROT_READ | libc::PROT_WRITE,
                map_flags,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            let mib = self.alloc_bytes >> 20;
            self.alloc_bytes = 0;
            self.stats.ssd = want.len() as u64;
            return Err(HostPoolError::Message(format!(
                "could not reserve {mib} MiB for the pool"
            )));
        }
        let raw_addr = p as usize;
        let aligned_addr = (raw_addr + K_ALIGN - 1) & !(K_ALIGN - 1);
        let prefix = aligned_addr - raw_addr;
        let suffix = K_ALIGN - prefix;
        let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let tail_off = ((self.alloc_bytes as usize) + page_sz - 1) & !(page_sz - 1);
        unsafe {
            if prefix > 0 {
                let _ = libc::munmap(raw_addr as *mut c_void, prefix);
            }
            if suffix > 0 {
                let _ = libc::munmap((aligned_addr + tail_off) as *mut c_void, suffix);
            }
        }
        self.base = aligned_addr as *mut u8;

        #[cfg(not(target_os = "linux"))]
        let pretouch_numa_node = 0i32;
        #[cfg(target_os = "linux")]
        let pretouch_numa_node: i32;
        #[cfg(target_os = "linux")]
        {
            static NUMA_LOGGED: AtomicBool = AtomicBool::new(false);
            let (numa_node, numa_src) = match std::env::var("AFF_POOL_NUMA_NODE") {
                Ok(v) if !v.is_empty() => {
                    (v.trim().parse::<i32>().unwrap_or(0), "AFF_POOL_NUMA_NODE")
                }
                _ => (detect_gpu_numa_node(), "sysfs"),
            };
            pretouch_numa_node = numa_node;
            if (0..63).contains(&numa_node) {
                let res = unsafe {
                    mbind_preferred_node(self.base as *mut c_void, self.alloc_bytes as usize, numa_node)
                };
                if !NUMA_LOGGED.swap(true, Ordering::Relaxed) {
                    match res {
                        Ok(()) => aff_ui::log::err(&format!(
                            "host pool: NUMA policy MPOL_PREFERRED -> node {numa_node} ({numa_src})\n"
                        )),
                        Err(e) => aff_ui::log::err(&format!(
                            "host pool: NUMA mbind(node {numa_node}, {numa_src}) skipped (errno={e})\n"
                        )),
                    }
                }
            }
            unsafe {
                let _ = libc::madvise(
                    self.base as *mut c_void,
                    self.alloc_bytes as usize,
                    libc::MADV_HUGEPAGE,
                );
            }
            let mlock_on = match std::env::var("AFF_POOL_MLOCK") {
                Ok(v) if !v.trim().is_empty() && v.trim() != "0" => true,
                _ => false,
            };
            if mlock_on {
                const K_MIN_MLOCK_HEADROOM_BYTES: u64 = 64u64 << 30;
                let mem_avail_ok = std::fs::read_to_string("/proc/meminfo")
                    .ok()
                    .and_then(|s| {
                        s.lines().find_map(|ln| {
                            let rest = ln.strip_prefix("MemAvailable:")?;
                            rest.split_whitespace()
                                .next()
                                .and_then(|k| k.parse::<u64>().ok())
                                .map(|kb| kb.saturating_mul(1024))
                        })
                    })
                    .is_some_and(|avail| {
                        avail >= self.alloc_bytes.saturating_add(K_MIN_MLOCK_HEADROOM_BYTES)
                    });
                if !mem_avail_ok {
                    aff_ui::log::err(&format!(
                        "host pool: skipping mlock2(ONFAULT) for {:.1} GiB (need >= 64 GiB MemAvailable headroom) — continuing unlocked\n",
                        (self.alloc_bytes as f64) / 1_073_741_824.0
                    ));
                } else {
                    static COMPACT_WARNED: AtomicBool = AtomicBool::new(false);
                    if !COMPACT_WARNED.swap(true, Ordering::Relaxed)
                        && std::fs::read_to_string("/proc/sys/vm/compact_unevictable_allowed")
                            .is_ok_and(|s| should_warn_compact_unevictable(&s))
                    {
                        aff_ui::log::err(
                            "host pool: vm.compact_unevictable_allowed=1; set 0 to avoid compaction stalls\n",
                        );
                    }
                    static MLOCK_WARNED: AtomicBool = AtomicBool::new(false);
                    const MLOCK_ONFAULT: libc::c_uint = 0x01;
                    let rc = unsafe {
                        libc::syscall(
                            libc::SYS_mlock2,
                            self.base as *const c_void,
                            self.alloc_bytes as usize,
                            MLOCK_ONFAULT,
                        )
                    };
                    if rc == 0 {
                        aff_ui::log::out(&format!(
                            "host pool: mlock2(ONFAULT) locked {:.1} GiB\n",
                            (self.alloc_bytes as f64) / 1_073_741_824.0
                        ));
                    } else if !MLOCK_WARNED.swap(true, Ordering::Relaxed) {
                        let err = std::io::Error::last_os_error();
                        aff_ui::log::err(&format!(
                            "host pool: mlock2(ONFAULT) failed for {:.1} GiB ({err}) — continuing unlocked\n",
                            (self.alloc_bytes as f64) / 1_073_741_824.0
                        ));
                    }
                }
            }
        }

        // Scalable parallel NUMA hugepage pre-touch: capped to physical cores (<= 16 by default)
        // with a launch barrier so all pthread stack mmap/mprotect calls complete before any
        // thread enters MADV_POPULATE_WRITE, avoiding mm->mmap_lock convoys.
        if thp_first {
            let tp0 = Instant::now();
            const K_TOUCH_STRIDE: u64 = 2u64 << 20;
            const K_POPULATE_CHUNK: u64 = 64u64 << 20;
            const MADV_POPULATE_WRITE: libc::c_int = 23;
            let n_pages = self.alloc_bytes.div_ceil(K_TOUCH_STRIDE);
            let n_chunks = self.alloc_bytes.div_ceil(K_POPULATE_CHUNK);
            if n_chunks > 0 {
                let cores = thread::available_parallelism().map_or(1, |n| n.get());
                let eff_cores = if fast_startup_enabled() {
                    let phys = numa0_phys_core_count();
                    if phys > 0 { cores.max(phys.saturating_mul(2)) } else { cores }
                } else {
                    cores
                };
                let nt = pretouch_thread_count(eff_cores, n_pages)
                    .min(n_chunks as usize)
                    .max(1);
                let base_addr = self.base as usize;
                let alloc_bytes = self.alloc_bytes;
                let start_barrier = Barrier::new(nt);
                let next_chunk = AtomicU64::new(0);

                thread::scope(|scope| {
                    let barrier_ref = &start_barrier;
                    let next_ref = &next_chunk;
                    for _ in 0..nt {
                        scope.spawn(move || {
                            let _ = match pretouch_numa_node {
                                0 => pin_thread_numa0(),
                                1 => pin_thread_numa1(),
                                _ => false,
                            };
                            barrier_ref.wait();
                            loop {
                                let cidx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if cidx >= n_chunks {
                                    break;
                                }
                                let lo = cidx * K_POPULATE_CHUNK;
                                let hi = (lo + K_POPULATE_CHUNK).min(alloc_bytes);
                                if lo >= hi {
                                    continue;
                                }
                                let ptr = (base_addr + lo as usize) as *mut u8;
                                let len = (hi - lo) as usize;
                                let rc = unsafe {
                                    libc::madvise(ptr as *mut c_void, len, MADV_POPULATE_WRITE)
                                };
                                if rc != 0 {
                                    let mut off = 0usize;
                                    while off < len {
                                        unsafe {
                                            ptr::write_volatile(ptr.add(off), 0u8);
                                        }
                                        off += K_TOUCH_STRIDE as usize;
                                    }
                                }
                            }
                        });
                    }
                });
                aff_ui::log::err(&format!(
                    "host pool: hugepage-first chunked populate of {:.1} GiB on {nt} NUMA{pretouch_numa_node} threads in {:.2} s\n",
                    (self.alloc_bytes as f64) / 1_073_741_824.0,
                    tp0.elapsed().as_secs_f64()
                ));
            }
        }

        // Parallel pread + optional transform/shard across workers.
        let t0 = Instant::now();
        let fd = self.fd;
        let max_stride = self.stride as usize;
        let base_addr = self.base as usize;
        let n_pool_usize = n_pool as usize;
        let want_slice = &want[..n_pool_usize];
        let layer_stride_ref = &self.layer_stride;
        let layer_out_stride_ref = &self.layer_out_stride;
        let plan_off_ref = &plan_offsets;

        let results: Vec<(u32, i64, u64)> = want_slice
            .par_iter()
            .enumerate()
            .map_init(
                || {
                    if transform.is_some() {
                        vec![0u8; max_stride]
                    } else {
                        Vec::new()
                    }
                },
                |stage, (k, &idx)| {
                    let layer = idx / n_expert;
                    let expert = idx % n_expert;
                    let lstride = layer_stride_ref[layer as usize] as usize;
                    let lostride = layer_out_stride_ref[layer as usize] as usize;
                    let off = aff.expert_file_offset(layer, expert);
                    let dst_off = plan_off_ref[k];
                    let dst = (base_addr + dst_off as usize) as *mut u8;
                    if let Some(ref tf) = transform {
                        if !pread_exact(fd, stage.as_mut_ptr(), lstride, off) {
                            return (idx, -1i64, u64::MAX);
                        }
                        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst, lostride) };
                        tf(layer, &stage[..lstride], dst_slice);
                        (idx, k as i64, dst_off)
                    } else {
                        if !pread_exact(fd, dst, lstride, off) {
                            return (idx, -1i64, u64::MAX);
                        }
                        (idx, k as i64, dst_off)
                    }
                },
            )
            .collect();

        let mut pooled_count = 0u64;
        for (idx, s, boff) in results {
            self.slot[idx as usize] = s;
            self.byte_off[idx as usize] = boff;
            if s >= 0 {
                pooled_count += 1;
            }
        }

        let load_seconds = t0.elapsed().as_secs_f64();
        self.stats.load_seconds = load_seconds;
        self.stats.load_gbps = if load_seconds > 0.0 {
            (self.alloc_bytes as f64) / load_seconds / 1e9
        } else {
            0.0
        };
        self.stats.pooled = pooled_count;
        self.stats.ssd = (want.len() as u64).saturating_sub(pooled_count);
        self.stats.bytes = self.alloc_bytes;
        self.stats.thp_bytes = thp_bytes_of(self.base);

        // Parallel posix_fadvise(DONTNEED) over loaded experts to release container page cache.
        let slot_ref = &self.slot;
        (0..total).into_par_iter().for_each(|idx| {
            if slot_ref[idx] >= 0 {
                let l = (idx as u32) / n_expert;
                let e = (idx as u32) % n_expert;
                aff.advise_expert(l, e, false);
            }
        });

        Ok(())
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        !self.base.is_null()
    }

    #[inline]
    pub fn stride(&self) -> u64 {
        self.stride
    }

    #[inline]
    pub fn layer_stride(&self, layer: u32) -> u64 {
        self.layer_stride
            .get(layer as usize)
            .copied()
            .unwrap_or(self.stride)
    }

    #[inline]
    pub fn out_stride(&self) -> u64 {
        self.out_stride
    }

    #[inline]
    pub fn layer_out_stride(&self, layer: u32) -> u64 {
        self.layer_out_stride
            .get(layer as usize)
            .copied()
            .unwrap_or(self.out_stride)
    }

    #[inline]
    pub fn tight_packed(&self) -> bool {
        self.tight_packed
    }

    #[inline]
    pub fn n_layer(&self) -> u32 {
        self.n_layer
    }

    #[inline]
    pub fn n_expert(&self) -> u32 {
        self.n_expert
    }

    #[inline]
    pub fn slots(&self) -> u64 {
        if self.tight_packed {
            self.stage0
        } else if self.out_stride == 0 {
            0
        } else {
            self.alloc_bytes / self.out_stride
        }
    }

    #[inline]
    pub fn slot_of(&self, layer: u32, expert: u32) -> i64 {
        if self.base.is_null() || layer >= self.n_layer || expert >= self.n_expert {
            return -1;
        }
        self.slot[(layer as usize) * (self.n_expert as usize) + (expert as usize)]
    }

    #[inline]
    pub fn resident(&self, layer: u32, expert: u32) -> *const u8 {
        if self.base.is_null() || layer >= self.n_layer || expert >= self.n_expert {
            return ptr::null();
        }
        let idx = (layer as usize) * (self.n_expert as usize) + (expert as usize);
        if !self.byte_off.is_empty() {
            let off = self.byte_off[idx];
            return if off == u64::MAX {
                ptr::null()
            } else {
                unsafe { self.base.add(off as usize) }
            };
        }
        let s = self.slot[idx];
        if s < 0 {
            ptr::null()
        } else {
            unsafe { self.base.add((s as usize) * (self.out_stride as usize)) }
        }
    }

    #[inline]
    pub fn slot_base(&self, slot: i64) -> *mut u8 {
        if self.base.is_null() || self.tight_packed || slot < 0 || (slot as u64) >= self.slots() {
            ptr::null_mut()
        } else {
            unsafe { self.base.add((slot as usize) * (self.out_stride as usize)) }
        }
    }

    #[inline]
    pub fn bind(&mut self, layer: u32, expert: u32, slot: i64) {
        if !self.base.is_null() && layer < self.n_layer && expert < self.n_expert {
            let idx = (layer as usize) * (self.n_expert as usize) + (expert as usize);
            self.slot[idx] = slot;
            if !self.tight_packed && !self.byte_off.is_empty() {
                self.byte_off[idx] = if slot < 0 {
                    u64::MAX
                } else {
                    (slot as u64) * self.out_stride
                };
            }
        }
    }

    #[inline]
    pub fn stage_slots(&self) -> u64 {
        self.n_stage
    }

    #[inline]
    pub fn stage_base(&self, i: u64) -> *mut u8 {
        if self.base.is_null() || i >= self.n_stage {
            ptr::null_mut()
        } else {
            unsafe {
                self.base
                    .add(((self.stage0 + i) as usize) * (self.out_stride as usize))
            }
        }
    }

    #[inline]
    pub fn base(&self) -> *const u8 {
        self.base
    }

    #[inline]
    pub fn base_mut(&mut self) -> *mut u8 {
        self.base
    }

    #[inline]
    pub fn bytes(&self) -> u64 {
        self.alloc_bytes
    }

    #[inline]
    pub fn stage0(&self) -> u64 {
        self.stage0
    }

    #[inline]
    pub fn slots_ptr(&self) -> *const i64 {
        if self.slot.is_empty() {
            ptr::null()
        } else {
            self.slot.as_ptr()
        }
    }

    #[inline]
    pub fn layer_out_strides_ptr(&self) -> *const u64 {
        if self.layer_out_stride.is_empty() {
            ptr::null()
        } else {
            self.layer_out_stride.as_ptr()
        }
    }

    #[inline]
    pub fn byte_off_ptr(&self) -> *const u64 {
        if self.byte_off.is_empty() {
            ptr::null()
        } else {
            self.byte_off.as_ptr()
        }
    }

    /// Synchronous SSD-tier expert pread into `dst` (must be at least `layer_stride(layer)` bytes).
    pub fn fetch(&self, layer: u32, expert: u32, dst: &mut [u8]) -> bool {
        if self.fd < 0
            || (layer as usize) >= self.layer_base_off.len()
            || (layer as usize) >= self.layer_stride.len()
            || expert >= self.n_expert
        {
            return false;
        }
        let lstride = self.layer_stride[layer as usize];
        if lstride == 0 || (dst.len() as u64) < lstride {
            return false;
        }
        let off = self.expert_pool_off
            + self.layer_base_off[layer as usize]
            + (expert as u64) * lstride;
        if !pread_exact(self.fd, dst.as_mut_ptr(), lstride as usize, off) {
            return false;
        }
        self.ssd_reads.fetch_add(1, Ordering::Relaxed);
        true
    }

    pub fn stats(&self) -> HostPoolStats {
        let mut s = self.stats;
        s.ssd_reads = self.ssd_reads.load(Ordering::Relaxed);
        s
    }
}

impl Drop for HostExpertPool {
    fn drop(&mut self) {
        self.unmap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aff_core::{compute_expert_layout, AffMatrixDesc, AffQuant, ExpertGeometry};
    use aff_format::{AffWriter, ExpertData, LayerDecl, MatrixData};

    static PRETOUCH_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn numa0_phys_core_count_bounded_by_logical_cpus() {
        let logical = numa0_cpu_count();
        let phys = numa0_phys_core_count();
        if logical > 0 {
            assert!(phys > 0);
            assert!(phys <= logical);
        } else {
            assert_eq!(phys, 0);
        }
    }

    #[test]
    fn pretouch_threads_scale_up_to_cap() {
        let _guard = PRETOUCH_ENV_LOCK.lock().unwrap();
        let prev = std::env::var_os("AFF_POOL_PRETOUCH_THREADS");
        std::env::remove_var("AFF_POOL_PRETOUCH_THREADS");

        let cap = if fast_startup_enabled() {
            let phys = numa0_phys_core_count();
            if phys > 0 { phys.clamp(4, 16) } else { 16 }
        } else {
            16
        };
        assert!(cap <= 16);
        assert_eq!(pretouch_thread_count(1, 100), 1);
        assert_eq!(pretouch_thread_count(8, 100), 4.min(cap).max(1));
        assert_eq!(pretouch_thread_count(32, 100), 16.min(cap).max(1));
        assert_eq!(pretouch_thread_count(128, 100), cap);
        assert_eq!(pretouch_thread_count(64, 5), 5.min(cap).max(1));
        assert_eq!(pretouch_thread_count(64, 0), 1);

        match prev {
            Some(v) => std::env::set_var("AFF_POOL_PRETOUCH_THREADS", v),
            None => std::env::remove_var("AFF_POOL_PRETOUCH_THREADS"),
        }
    }

    #[test]
    fn pretouch_threads_respect_env_override() {
        let _guard = PRETOUCH_ENV_LOCK.lock().unwrap();
        let prev = std::env::var_os("AFF_POOL_PRETOUCH_THREADS");

        std::env::set_var("AFF_POOL_PRETOUCH_THREADS", "8");
        assert_eq!(pretouch_thread_count(128, 100), 8);
        assert_eq!(pretouch_thread_count(128, 3), 3);
        assert_eq!(pretouch_thread_count(128, 0), 1);

        std::env::set_var("AFF_POOL_PRETOUCH_THREADS", "32");
        assert_eq!(pretouch_thread_count(128, 100), 32);

        std::env::set_var("AFF_POOL_PRETOUCH_THREADS", "128");
        assert_eq!(pretouch_thread_count(128, 100), 64);

        let default_cap = if fast_startup_enabled() {
            let phys = numa0_phys_core_count();
            if phys > 0 { phys.clamp(4, 16) } else { 16 }
        } else {
            16
        };
        std::env::set_var("AFF_POOL_PRETOUCH_THREADS", "0");
        assert_eq!(pretouch_thread_count(128, 100), default_cap);
        std::env::set_var("AFF_POOL_PRETOUCH_THREADS", "not-a-number");
        assert_eq!(pretouch_thread_count(128, 100), default_cap);

        match prev {
            Some(v) => std::env::set_var("AFF_POOL_PRETOUCH_THREADS", v),
            None => std::env::remove_var("AFF_POOL_PRETOUCH_THREADS"),
        }
    }

    #[test]
    fn host_pool_loads_transforms_and_fetches_from_synthetic_aff() {
        let path = std::env::temp_dir().join(format!(
            "aff_host_pool_test_{}.aff",
            std::process::id()
        ));
        let geom = ExpertGeometry {
            hidden: 64,
            intermediate: 32,
            gate_q: AffQuant::F16,
            up_q: AffQuant::F16,
            down_q: AffQuant::F16,
        };
        let mut gd = AffMatrixDesc::default();
        let mut ud = AffMatrixDesc::default();
        let mut dd = AffMatrixDesc::default();
        let stride = compute_expert_layout(&geom, &mut gd, &mut ud, &mut dd) as usize;

        let mut w = AffWriter::begin(
            &path,
            r#"{"n_layer":2,"n_expert":4}"#,
            &[
                LayerDecl { n_experts: 4, geom },
                LayerDecl { n_experts: 4, geom },
            ],
            &[],
        )
        .unwrap();
        for l in 0..2u32 {
            for e in 0..4u32 {
                let fill = ((l * 16 + e + 1) & 0xFF) as u8;
                let g_data = vec![fill; gd.data_size as usize];
                let u_data = vec![fill; ud.data_size as usize];
                let d_data = vec![fill; dd.data_size as usize];
                w.write_expert(
                    l,
                    e,
                    &ExpertData {
                        gate: MatrixData { data: &g_data, scales: &[], rscales: &[] },
                        up: MatrixData { data: &u_data, scales: &[], rscales: &[] },
                        down: MatrixData { data: &d_data, scales: &[], rscales: &[] },
                    },
                )
                .unwrap();
            }
        }
        w.write_profile(&[1.0, 8.0, 2.0, 7.0, 3.0, 6.0, 4.0, 5.0])
            .unwrap();
        w.finalize().unwrap();

        let reader = AffReader::open(&path).unwrap();
        let mut pool = HostExpertPool::new();
        // Admit 6 of 8 experts (budget = 6 * stride), transforming by XOR 0x5A.
        pool.init(
            &reader,
            (6 * stride) as u64,
            |_l, _e| true,
            2,
            4,
            Some(|_layer: u32, src: &[u8], dst: &mut [u8]| {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s ^ 0x5A;
                }
            }),
            stride as u64,
            0,
            0,
        )
        .unwrap();

        assert!(pool.enabled());
        assert_eq!((pool.base() as usize) % (2 * 1024 * 1024), 0);
        let st = pool.stats();
        assert_eq!(st.pooled, 6);
        assert_eq!(st.ssd, 2);
        assert_eq!(st.bytes, (6 * stride) as u64);

        // Hottest expert (layer 0, expert 1, profile 8.0) must be in slot 0.
        assert_eq!(pool.slot_of(0, 1), 0);
        let p01 = pool.resident(0, 1);
        assert!(!p01.is_null());
        unsafe {
            assert_eq!(*p01, ((0 * 16 + 1 + 1) as u8) ^ 0x5A);
        }

        // Coldest expert (layer 0, expert 0, profile 1.0) spilled to SSD; fetch() reads verbatim.
        assert_eq!(pool.slot_of(0, 0), -1);
        let mut raw = vec![0u8; stride];
        assert!(pool.fetch(0, 0, &mut raw));
        assert_eq!(raw[0], 1);
        assert_eq!(pool.stats().ssd_reads, 1);

        // Bind seam: move (0, 0) into slot 0.
        pool.bind(0, 0, 0);
        assert_eq!(pool.slot_of(0, 0), 0);

        drop(pool);
        drop(reader);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn host_pool_mmap_is_2mib_aligned() {
        let path = std::env::temp_dir().join(format!(
            "aff_host_pool_align_{}.aff",
            std::process::id()
        ));
        let geom = ExpertGeometry {
            hidden: 64,
            intermediate: 32,
            gate_q: AffQuant::F16,
            up_q: AffQuant::F16,
            down_q: AffQuant::F16,
        };
        let mut gd = AffMatrixDesc::default();
        let mut ud = AffMatrixDesc::default();
        let mut dd = AffMatrixDesc::default();
        let stride = compute_expert_layout(&geom, &mut gd, &mut ud, &mut dd) as usize;

        let mut w = AffWriter::begin(
            &path,
            r#"{"n_layer":1,"n_expert":2}"#,
            &[LayerDecl { n_experts: 2, geom }],
            &[],
        )
        .unwrap();
        for e in 0..2u32 {
            let fill = (e + 1) as u8;
            let g_data = vec![fill; gd.data_size as usize];
            let u_data = vec![fill; ud.data_size as usize];
            let d_data = vec![fill; dd.data_size as usize];
            w.write_expert(
                0,
                e,
                &ExpertData {
                    gate: MatrixData { data: &g_data, scales: &[], rscales: &[] },
                    up: MatrixData { data: &u_data, scales: &[], rscales: &[] },
                    down: MatrixData { data: &d_data, scales: &[], rscales: &[] },
                },
            )
            .unwrap();
        }
        w.finalize().unwrap();

        let reader = AffReader::open(&path).unwrap();
        for _ in 0..4 {
            let mut pool = HostExpertPool::new();
            pool.init(
                &reader,
                (2 * stride) as u64,
                |_l, _e| true,
                1,
                2,
                None::<fn(u32, &[u8], &mut [u8])>,
                stride as u64,
                0,
                0,
            )
            .unwrap();
            let ptr = pool.base();
            assert!(!ptr.is_null());
            assert_eq!(ptr as usize % (2 * 1024 * 1024), 0);
            assert_eq!(pool.slot_base(0) as usize % (2 * 1024 * 1024), 0);
        }

        drop(reader);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn host_pool_heterogeneous_tight_full_and_partial_fetch() {
        let path = std::env::temp_dir().join(format!(
            "aff_host_pool_hetero_{}.aff",
            std::process::id()
        ));
        let g0 = ExpertGeometry {
            hidden: 256,
            intermediate: 64,
            gate_q: AffQuant::Q2P875Q4,
            up_q: AffQuant::Q2P875Q4,
            down_q: AffQuant::Q2P875Q4,
        };
        let g1 = ExpertGeometry {
            hidden: 256,
            intermediate: 64,
            gate_q: AffQuant::MxFp4,
            up_q: AffQuant::MxFp4,
            down_q: AffQuant::MxFp4,
        };
        let mut gd0 = AffMatrixDesc::default();
        let mut ud0 = AffMatrixDesc::default();
        let mut dd0 = AffMatrixDesc::default();
        let s0 = compute_expert_layout(&g0, &mut gd0, &mut ud0, &mut dd0) as usize;

        let mut gd1 = AffMatrixDesc::default();
        let mut ud1 = AffMatrixDesc::default();
        let mut dd1 = AffMatrixDesc::default();
        let s1 = compute_expert_layout(&g1, &mut gd1, &mut ud1, &mut dd1) as usize;
        assert_ne!(s0, s1);

        let mut w = AffWriter::begin(
            &path,
            r#"{"n_layer":2,"n_expert":3}"#,
            &[
                LayerDecl { n_experts: 3, geom: g0 },
                LayerDecl { n_experts: 3, geom: g1 },
            ],
            &[],
        )
        .unwrap();
        for e in 0..3u32 {
            let f0 = (0x10 + e) as u8;
            let gd = vec![f0; gd0.data_size as usize];
            let gs = vec![f0; gd0.scale_size as usize];
            let gr = vec![f0; gd0.rscale_size as usize];
            let ud = vec![f0; ud0.data_size as usize];
            let us = vec![f0; ud0.scale_size as usize];
            let ur = vec![f0; ud0.rscale_size as usize];
            let dd = vec![f0; dd0.data_size as usize];
            let ds = vec![f0; dd0.scale_size as usize];
            let dr = vec![f0; dd0.rscale_size as usize];
            w.write_expert(
                0,
                e,
                &ExpertData {
                    gate: MatrixData { data: &gd, scales: &gs, rscales: &gr },
                    up: MatrixData { data: &ud, scales: &us, rscales: &ur },
                    down: MatrixData { data: &dd, scales: &ds, rscales: &dr },
                },
            )
            .unwrap();

            let f1 = (0x40 + e) as u8;
            let gd = vec![f1; gd1.data_size as usize];
            let gs = vec![f1; gd1.scale_size as usize];
            let ud = vec![f1; ud1.data_size as usize];
            let us = vec![f1; ud1.scale_size as usize];
            let dd = vec![f1; dd1.data_size as usize];
            let ds = vec![f1; dd1.scale_size as usize];
            w.write_expert(
                1,
                e,
                &ExpertData {
                    gate: MatrixData { data: &gd, scales: &gs, rscales: &[] },
                    up: MatrixData { data: &ud, scales: &us, rscales: &[] },
                    down: MatrixData { data: &dd, scales: &ds, rscales: &[] },
                },
            )
            .unwrap();
        }
        w.write_profile(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        w.finalize().unwrap();

        let reader = AffReader::open(&path).unwrap();
        let out_s0 = (s0 - 1024) as u64;
        let out_s1 = (s1 - 512) as u64;
        let tight_bytes = 3 * out_s0 + 3 * out_s1;
        let mut full_pool = HostExpertPool::new();
        full_pool
            .init_with_layer_strides(
                &reader,
                tight_bytes,
                |_l, _e| true,
                2,
                3,
                Some(|layer: u32, src: &[u8], dst: &mut [u8]| {
                    let expected_src = if layer == 0 { s0 } else { s1 };
                    assert_eq!(src.len(), expected_src);
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s ^ 0x33;
                    }
                }),
                Some(&[out_s0, out_s1]),
                out_s0.max(out_s1),
                0,
                0,
            )
            .unwrap();
        assert!(full_pool.tight_packed());
        assert_eq!(full_pool.bytes(), tight_bytes);
        assert_eq!(full_pool.layer_stride(0), s0 as u64);
        assert_eq!(full_pool.layer_stride(1), s1 as u64);
        assert_eq!(full_pool.layer_out_stride(0), out_s0);
        assert_eq!(full_pool.layer_out_stride(1), out_s1);
        assert_eq!(full_pool.stats().pooled, 6);
        assert_eq!(full_pool.stats().ssd, 0);
        unsafe {
            assert_eq!(*full_pool.resident(0, 2), (0x12u8) ^ 0x33);
            assert_eq!(*full_pool.resident(1, 0), (0x40u8) ^ 0x33);
        }

        // Partial pool with max_out_stride slots and per-layer fetch().
        let max_out = out_s0.max(out_s1);
        let mut partial = HostExpertPool::new();
        partial
            .init_with_layer_strides(
                &reader,
                4 * max_out,
                |_l, _e| true,
                2,
                3,
                Some(|_layer: u32, src: &[u8], dst: &mut [u8]| {
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s;
                    }
                }),
                Some(&[out_s0, out_s1]),
                max_out,
                0,
                0,
            )
            .unwrap();
        assert!(!partial.tight_packed());
        assert_eq!(partial.stats().pooled, 4);
        assert_eq!(partial.stats().ssd, 2);
        // Layer 0 experts 0 and 1 (coldest) spilled to SSD; fetch() reads exact layer 0 stride.
        let mut raw0 = vec![0u8; s0];
        assert!(partial.fetch(0, 0, &mut raw0));
        assert_eq!(raw0[0], 0x10);

        drop(partial);
        drop(full_pool);
        drop(reader);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn compact_unevictable_advisory_matches_one_only() {
        assert!(should_warn_compact_unevictable("1"));
        assert!(should_warn_compact_unevictable("1\n"));
        assert!(!should_warn_compact_unevictable("0"));
        assert!(!should_warn_compact_unevictable("0\n"));
        assert!(!should_warn_compact_unevictable(""));
    }
}
