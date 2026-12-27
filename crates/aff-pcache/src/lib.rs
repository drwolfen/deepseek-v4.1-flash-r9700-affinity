//! SSD-backed KV prefix cache with 100% binary on-disk compatibility with `prefix_cache.cpp`.

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use parking_lot::{Condvar, Mutex};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::ffi::{c_void, CString};
use std::mem::{offset_of, size_of};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use thiserror::Error;

pub const K_NO_SLOT: u32 = 0xFFFF_FFFF;
pub const K_ALIGN: u64 = 4096;
pub const K_BLOCK_MAGIC: u32 = 0x5242_4C4B; // "RBLK"
pub const K_CKPT_MAGIC: u32 = 0x5243_4B50; // "RCKP"
pub const K_INDEX_MAGIC: u32 = 0x5249_4458; // "RIDX"
pub const K_CKPT_FLAG_DELTA: u32 = 1;
const K_RESTORE_ARENA_BYTES: u64 = 64 << 20;
const K_SAVED_RANKS: u32 = 1;
const K_ROOT: [u8; 32] = [0u8; 32];
const K_DEFAULT_WRITERS: usize = 4;

#[derive(Debug, Error)]
pub enum PcacheError {
    #[error("{0}")]
    Msg(String),
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvRegion {
    pub part: u8,
    pub layer: u32,
    pub row_bytes: u64,
    pub rows: u64,
    pub ratio: u32,
}

pub type KvSaveFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    part: u8,
    layer: u32,
    rank: u32,
    row0: u64,
    nrows: u64,
    dst: *mut c_void,
) -> bool;

pub type KvLoadFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    part: u8,
    layer: u32,
    rank: u32,
    row0: u64,
    nrows: u64,
    src: *const c_void,
) -> bool;

pub type KvSyncAllFn = unsafe extern "C" fn(ctx: *mut c_void) -> bool;
pub type KvPinHostFn = unsafe extern "C" fn(ctx: *mut c_void, ptr: *mut c_void, bytes: u64) -> bool;
pub type KvUnpinHostFn = unsafe extern "C" fn(ctx: *mut c_void, ptr: *mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvIo {
    pub save: Option<KvSaveFn>,
    pub load: Option<KvLoadFn>,
    pub ctx: *mut c_void,
    pub save_async: Option<KvSaveFn>,
    pub load_async: Option<KvLoadFn>,
    pub sync_all: Option<KvSyncAllFn>,
    pub pin_host: Option<KvPinHostFn>,
    pub unpin_host: Option<KvUnpinHostFn>,
}

impl Default for KvIo {
    fn default() -> Self {
        Self {
            save: None,
            load: None,
            ctx: std::ptr::null_mut(),
            save_async: None,
            load_async: None,
            sync_all: None,
            pin_host: None,
            unpin_host: None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub lookups: u64,
    pub hits: u64,
    pub tokens_restored: u64,
    pub tokens_prefilled: u64,
    pub blocks_written: u64,
    pub blocks_evicted: u64,
    pub ckpts_written: u64,
    pub delta_ckpts_written: u64,
    pub delta_ckpts_restored: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub verify_misses: u64,
}

#[derive(Clone, Debug)]
pub struct PrefixCacheOptions {
    pub dir: String,
    pub budget_bytes: u64,
    pub block_tokens: u32,
    pub persistent: bool,
    pub queue_depth: u32,
    pub ckpt_percent: u32,
    pub ranks: u32,
    pub delta: bool,
}

impl Default for PrefixCacheOptions {
    fn default() -> Self {
        Self {
            dir: String::new(),
            budget_bytes: 0,
            block_tokens: 512,
            persistent: false,
            queue_depth: 4,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        }
    }
}

/// POD slot entry matching `aff::PrefixCache::Slot` in `prefix_cache.h` byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub key: [u8; 32],
    pub parent: [u8; 32],
    pub prev: u32,
    pub next: u32,
    pub hnext: u32,
    pub n_tokens: u32,
    pub pos: u32,
    pub used: u8,
    pub state_only: u8,
    pub pad: [u8; 2],
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            key: [0u8; 32],
            parent: [0u8; 32],
            prev: K_NO_SLOT,
            next: K_NO_SLOT,
            hnext: K_NO_SLOT,
            n_tokens: 0,
            pos: 0,
            used: 0,
            state_only: 0,
            pad: [0u8; 2],
        }
    }
}

/// POD slot header matching `SlotHeader` in `prefix_cache.cpp` byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SlotHeader {
    pub magic: u32,
    pub n_tokens: u32,
    pub fingerprint: u64,
    pub payload_bytes: u64,
    pub pos: u32,
    pub flags: u32,
    pub key: [u8; 32],
    pub parent: [u8; 32],
}

/// POD index header matching `IndexHeader` in `prefix_cache.cpp` byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IndexHeader {
    pub magic: u32,
    pub block_tokens: u32,
    pub n_blk: u32,
    pub n_ck: u32,
    pub fp: u64,
    pub blk_slot: u64,
    pub ck_slot: u64,
    pub blk_head: u32,
    pub blk_tail: u32,
    pub ck_head: u32,
    pub ck_tail: u32,
}

const _: () = {
    assert!(size_of::<Slot>() == 88);
    assert!(offset_of!(Slot, key) == 0);
    assert!(offset_of!(Slot, parent) == 32);
    assert!(offset_of!(Slot, prev) == 64);
    assert!(offset_of!(Slot, next) == 68);
    assert!(offset_of!(Slot, hnext) == 72);
    assert!(offset_of!(Slot, n_tokens) == 76);
    assert!(offset_of!(Slot, pos) == 80);
    assert!(offset_of!(Slot, used) == 84);
    assert!(offset_of!(Slot, state_only) == 85);
    assert!(offset_of!(Slot, pad) == 86);

    assert!(size_of::<SlotHeader>() == 96);
    assert!(offset_of!(SlotHeader, magic) == 0);
    assert!(offset_of!(SlotHeader, n_tokens) == 4);
    assert!(offset_of!(SlotHeader, fingerprint) == 8);
    assert!(offset_of!(SlotHeader, payload_bytes) == 16);
    assert!(offset_of!(SlotHeader, pos) == 24);
    assert!(offset_of!(SlotHeader, flags) == 28);
    assert!(offset_of!(SlotHeader, key) == 32);
    assert!(offset_of!(SlotHeader, parent) == 64);

    assert!(size_of::<IndexHeader>() == 56);
    assert!(offset_of!(IndexHeader, fp) == 16);
    assert!(offset_of!(IndexHeader, blk_head) == 40);
};

#[inline]
const fn round_up(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

#[inline]
fn next_pow2(v: u32) -> u32 {
    let mut p = 1u32;
    while p < v {
        p <<= 1;
    }
    p
}

/// Computes a raw SHA-256 digest of `data`.
#[inline]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

#[inline]
pub fn block_key(fp: u64, parent: Option<&[u8; 32]>, ids: &[u32]) -> [u8; 32] {
    let mut s = Sha256::new();
    s.update(fp.to_le_bytes());
    s.update(parent.unwrap_or(&K_ROOT));
    #[cfg(target_endian = "little")]
    {
        let raw = unsafe {
            std::slice::from_raw_parts(ids.as_ptr() as *const u8, std::mem::size_of_val(ids))
        };
        s.update(raw);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &id in ids {
            s.update(id.to_le_bytes());
        }
    }
    s.finalize().into()
}

#[inline]
fn pp_bucket_idx(parent: &[u8; 32], pos: u32, mask: u32) -> u32 {
    let mut h = 1469598103934665603u64;
    let p0 = u64::from_le_bytes(parent[..8].try_into().unwrap());
    h ^= p0;
    h = h.wrapping_mul(1099511628211u64);
    h ^= pos as u64;
    h = h.wrapping_mul(1099511628211u64);
    ((h ^ (h >> 32)) as u32) & mask
}

fn read_exact_pread(fd: libc::c_int, dst: *mut u8, bytes: u64, off: u64) -> Result<(), i32> {
    let mut done = 0u64;
    while done < bytes {
        let r = unsafe {
            libc::pread(
                fd,
                dst.add(done as usize) as *mut c_void,
                (bytes - done) as usize,
                (off + done) as libc::off_t,
            )
        };
        if r < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO);
            if err == libc::EINTR {
                continue;
            }
            return Err(err);
        }
        if r == 0 {
            return Err(libc::EIO);
        }
        done += r as u64;
    }
    Ok(())
}

fn write_exact_pwrite(fd: libc::c_int, src: *const u8, bytes: u64, off: u64) -> Result<u64, i32> {
    let mut done = 0u64;
    while done < bytes {
        let w = unsafe {
            libc::pwrite(
                fd,
                src.add(done as usize) as *const c_void,
                (bytes - done) as usize,
                (off + done) as libc::off_t,
            )
        };
        if w < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO);
            if err == libc::EINTR {
                continue;
            }
            return Err(err);
        }
        if w == 0 {
            break;
        }
        done += w as u64;
    }
    Ok(done)
}

fn writev_all(fd: libc::c_int, mut slices: [&[u8]; 3]) -> bool {
    let mut idx = 0usize;
    let mut off = 0usize;
    while idx < slices.len() {
        let mut iovs = [libc::iovec {
            iov_base: std::ptr::null_mut(),
            iov_len: 0,
        }; 3];
        let mut niov = 0usize;
        for (i, s) in slices.iter().enumerate().skip(idx) {
            let start = if i == idx { off } else { 0 };
            if start < s.len() {
                iovs[niov] = libc::iovec {
                    iov_base: unsafe { s.as_ptr().add(start) as *mut c_void },
                    iov_len: s.len() - start,
                };
                niov += 1;
            }
        }
        if niov == 0 {
            break;
        }
        let w = unsafe { libc::writev(fd, iovs.as_ptr(), niov as libc::c_int) };
        if w < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::EINTR {
                continue;
            }
            return false;
        }
        if w == 0 {
            return false;
        }
        let mut rem = w as usize;
        while idx < slices.len() && rem > 0 {
            let avail = slices[idx].len() - off;
            if rem >= avail {
                rem -= avail;
                idx += 1;
                off = 0;
            } else {
                off += rem;
                rem = 0;
            }
        }
        let _ = &mut slices;
    }
    true
}

fn readv_exact(fd: libc::c_int, slices: [&mut [u8]; 2]) -> bool {
    let mut ptrs: [(*mut u8, usize); 2] = [
        (slices[0].as_mut_ptr(), slices[0].len()),
        (slices[1].as_mut_ptr(), slices[1].len()),
    ];
    let mut idx = 0usize;
    let mut off = 0usize;
    while idx < ptrs.len() {
        let mut iovs = [libc::iovec {
            iov_base: std::ptr::null_mut(),
            iov_len: 0,
        }; 2];
        let mut niov = 0usize;
        for (i, &(p, len)) in ptrs.iter().enumerate().skip(idx) {
            let start = if i == idx { off } else { 0 };
            if start < len {
                iovs[niov] = libc::iovec {
                    iov_base: unsafe { p.add(start) as *mut c_void },
                    iov_len: len - start,
                };
                niov += 1;
            }
        }
        if niov == 0 {
            break;
        }
        let r = unsafe { libc::readv(fd, iovs.as_ptr(), niov as libc::c_int) };
        if r < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::EINTR {
                continue;
            }
            return false;
        }
        if r == 0 {
            return false;
        }
        let mut rem = r as usize;
        while idx < ptrs.len() && rem > 0 {
            let avail = ptrs[idx].1 - off;
            if rem >= avail {
                rem -= avail;
                idx += 1;
                off = 0;
            } else {
                off += rem;
                rem = 0;
            }
        }
        let _ = &mut ptrs;
    }
    true
}

struct AlignedBuf {
    ptr: *mut u8,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> Option<Self> {
        let alloc_len = len.max(K_ALIGN as usize);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut ptr, K_ALIGN as usize, alloc_len) };
        if rc != 0 || ptr.is_null() {
            return None;
        }
        unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, alloc_len) };
        Some(Self { ptr: ptr as *mut u8 })
    }

    fn new_uninit(len: usize) -> Option<Self> {
        let alloc_len = len.max(K_ALIGN as usize);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut ptr, K_ALIGN as usize, alloc_len) };
        if rc != 0 || ptr.is_null() {
            return None;
        }
        Some(Self { ptr: ptr as *mut u8 })
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { libc::free(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

struct WriterJob {
    ckpt: bool,
    slot: u32,
    buf_idx: usize,
}

struct WriteTracker {
    in_flight_fast: AtomicUsize,
    mu: Mutex<TrackerState>,
    cv: Condvar,
}

struct TrackerState {
    in_flight: usize,
    active_slots: Vec<(bool, u32)>,
}

impl WriteTracker {
    fn new() -> Self {
        Self {
            in_flight_fast: AtomicUsize::new(0),
            mu: Mutex::new(TrackerState {
                in_flight: 0,
                active_slots: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn inc_in_flight(&self) {
        let mut st = self.mu.lock();
        st.in_flight += 1;
        self.in_flight_fast.store(st.in_flight, Ordering::Release);
    }

    fn dec_in_flight(&self) {
        let mut st = self.mu.lock();
        st.in_flight -= 1;
        self.in_flight_fast.store(st.in_flight, Ordering::Release);
        if st.in_flight == 0 {
            self.cv.notify_all();
        }
    }

    fn wait_slot_clear_and_mark(&self, ckpt: bool, slot: u32) {
        let mut st = self.mu.lock();
        while st.active_slots.iter().any(|&(c, s)| c == ckpt && s == slot) {
            self.cv.wait(&mut st);
        }
        st.active_slots.push((ckpt, slot));
    }

    fn finish_slot(&self, ckpt: bool, slot: u32) {
        let mut st = self.mu.lock();
        if let Some(pos) = st.active_slots.iter().position(|&(c, s)| c == ckpt && s == slot) {
            st.active_slots.swap_remove(pos);
        }
        st.in_flight -= 1;
        self.in_flight_fast.store(st.in_flight, Ordering::Release);
        self.cv.notify_all();
    }

    #[inline]
    fn has_active_work(&self) -> bool {
        self.in_flight_fast.load(Ordering::Acquire) > 0
    }

    fn drain(&self) {
        if self.in_flight_fast.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut st = self.mu.lock();
        while st.in_flight > 0 {
            self.cv.wait(&mut st);
        }
    }
}

struct WriterShared {
    blk_fd: libc::c_int,
    ck_fd: libc::c_int,
    blk_slot: u64,
    ck_slot: u64,
    hdr_bytes: u64,
    stage: Vec<AlignedBuf>,
    free_stage_tx: Sender<usize>,
    tracker: WriteTracker,
    bytes_written: AtomicU64,
}

struct ImplState {
    blk_bucket: Vec<u32>,
    ck_bucket: Vec<u32>,
    blk_mask: u32,
    ck_mask: u32,
    blk_pp_bucket: Vec<u32>,
    blk_pp_next: Vec<u32>,
    blk_pp_mask: u32,
    blk_head: u32,
    blk_tail: u32,
    ck_head: u32,
    ck_tail: u32,

    shared: Arc<WriterShared>,
    free_stage_rx: Receiver<usize>,
    job_tx: Option<Sender<WriterJob>>,
    writers: Vec<JoinHandle<()>>,

    rbuf: Vec<AlignedBuf>,
    gather: [Option<AlignedBuf>; 2],
    gblocks: u32,
    ckbuf: AlignedBuf,
    hdr_buf: AlignedBuf,
    hdr_bytes: u64,
    use_async_save: bool,
    use_async_load: bool,
    roll_pool: Arc<Mutex<Option<RollBuf>>>,
    pinned_ptrs: Vec<*mut c_void>,
    unpin_host: Option<KvUnpinHostFn>,
    unpin_ctx: *mut c_void,
}

impl ImplState {
    fn unpin_all(&mut self) {
        if let Some(unpin) = self.unpin_host {
            for &p in &self.pinned_ptrs {
                unsafe { unpin(self.unpin_ctx, p) };
            }
        }
        self.pinned_ptrs.clear();
    }
}

impl Drop for ImplState {
    fn drop(&mut self) {
        self.unpin_all();
        if self.shared.blk_fd >= 0 {
            unsafe { libc::close(self.shared.blk_fd) };
        }
        if self.shared.ck_fd >= 0 {
            unsafe { libc::close(self.shared.ck_fd) };
        }
    }
}

fn region_span(
    regs: &[KvRegion],
    ranks: u32,
    t0: u32,
    t1: u32,
    idx: usize,
) -> (u64, u64, u64) {
    let mut o = 0u64;
    for r in &regs[..idx] {
        let ratio = r.ratio as u64;
        o += (ranks as u64) * ((t1 as u64) / ratio - (t0 as u64) / ratio) * r.row_bytes;
    }
    let r = &regs[idx];
    let ratio = r.ratio as u64;
    let row0 = (t0 as u64) / ratio;
    let nrows = (t1 as u64) / ratio - row0;
    (o, row0, nrows)
}

fn env_flag_enabled(name: &str, default_val: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => v != "0",
        _ => default_val,
    }
}

fn writer_count() -> usize {
    std::env::var("AFF_PCACHE_WRITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|n| n.clamp(1, 16))
        .unwrap_or(K_DEFAULT_WRITERS)
}

struct RollBuf {
    buf: AlignedBuf,
    len: usize,
}

impl RollBuf {
    fn new_uninit(len: usize) -> Option<Self> {
        let alloc_len = round_up(len as u64, K_ALIGN) as usize;
        let buf = AlignedBuf::new_uninit(alloc_len)?;
        Some(Self { buf, len })
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr()
    }
}

/// Saved device-to-host snapshot of rolling KV buffers (`self.roll`) captured before decode mutates them.
pub struct DeferredRollSnapshot {
    buf: Option<RollBuf>,
    pool: Weak<Mutex<Option<RollBuf>>>,
    roll_payload: u64,
    fp: u64,
}

impl DeferredRollSnapshot {
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.roll_payload
    }

    #[cfg(test)]
    #[inline]
    fn buf_ptr(&self) -> *const u8 {
        self.buf.as_ref().map_or(std::ptr::null(), |rb| rb.as_ptr())
    }
}

impl Drop for DeferredRollSnapshot {
    fn drop(&mut self) {
        if let Some(rb) = self.buf.take() {
            if let Some(pool) = self.pool.upgrade() {
                let mut slot = pool.lock();
                if slot.is_none() {
                    *slot = Some(rb);
                }
            }
        }
    }
}

pub struct PrefixCache {
    opt: PrefixCacheOptions,
    io: KvIo,
    app: Vec<KvRegion>,
    roll: Vec<KvRegion>,
    fp: u64,
    blk_payload: u64,
    ck_payload: u64,
    roll_payload: u64,
    blk_slot: u64,
    ck_slot: u64,
    ready: bool,
    stats: PrefixCacheStats,
    blk: Vec<Slot>,
    ck: Vec<Slot>,
    imp: Option<ImplState>,
}

// SAFETY: `PrefixCache` owns its C `KvIo` handles and raw staging arenas, matching C++ `PrefixCache`.
unsafe impl Send for PrefixCache {}

impl Default for PrefixCache {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PrefixCache {
    fn drop(&mut self) {
        self.close();
    }
}

impl PrefixCache {
    pub fn new() -> Self {
        Self {
            opt: PrefixCacheOptions::default(),
            io: KvIo::default(),
            app: Vec::new(),
            roll: Vec::new(),
            fp: 0,
            blk_payload: 0,
            ck_payload: 0,
            roll_payload: 0,
            blk_slot: 0,
            ck_slot: 0,
            ready: false,
            stats: PrefixCacheStats::default(),
            blk: Vec::new(),
            ck: Vec::new(),
            imp: None,
        }
    }

    #[inline]
    pub fn ready(&self) -> bool {
        self.ready
    }

    #[inline]
    pub fn delta_enabled(&self) -> bool {
        self.opt.delta
    }

    #[inline]
    pub fn block_tokens(&self) -> u32 {
        self.opt.block_tokens
    }

    #[inline]
    pub fn block_bytes(&self) -> u64 {
        self.blk_slot
    }

    #[inline]
    pub fn ckpt_bytes(&self) -> u64 {
        self.ck_slot
    }

    #[inline]
    pub fn block_slots(&self) -> u32 {
        self.blk.len() as u32
    }

    #[inline]
    pub fn ckpt_slots(&self) -> u32 {
        self.ck.len() as u32
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let mut st = self.stats;
        if let Some(imp) = &self.imp {
            st.bytes_written = imp.shared.bytes_written.load(Ordering::Relaxed);
        }
        st
    }

    fn build_layout(&mut self) -> Result<(), PcacheError> {
        let b = self.opt.block_tokens;
        let mut app = 0u64;
        for r in &self.app {
            if r.ratio == 0 || !b.is_multiple_of(r.ratio) {
                return Err(PcacheError::Msg(format!(
                    "block_tokens {} is not a multiple of compress ratio {}",
                    b, r.ratio
                )));
            }
            app += (K_SAVED_RANKS as u64) * ((b / r.ratio) as u64) * r.row_bytes;
        }
        let mut roll = 0u64;
        for r in &self.roll {
            roll += (K_SAVED_RANKS as u64) * r.rows * r.row_bytes;
        }
        if app == 0 || roll == 0 {
            return Err(PcacheError::Msg("no regions to cache".into()));
        }
        self.roll_payload = roll;
        self.blk_payload = app;
        self.ck_payload = roll + app;
        let hdr_sz = round_up(
            size_of::<SlotHeader>() as u64 + (b as u64) * (size_of::<u32>() as u64),
            K_ALIGN,
        );
        self.blk_slot = hdr_sz + round_up(self.blk_payload, K_ALIGN);
        self.ck_slot = hdr_sz + round_up(self.ck_payload, K_ALIGN);
        Ok(())
    }

    pub fn open(
        &mut self,
        o: PrefixCacheOptions,
        regions: &[KvRegion],
        io: KvIo,
        fingerprint: u64,
    ) -> Result<(), PcacheError> {
        self.close();
        if o.dir.is_empty() {
            return Ok(());
        }
        if io.save.is_none() || io.load.is_none() {
            return Err(PcacheError::Msg("no KV transfer callbacks".into()));
        }
        if o.block_tokens == 0 {
            return Err(PcacheError::Msg("block_tokens must be positive".into()));
        }

        self.opt = o.clone();
        self.io = io;
        self.fp = fingerprint;
        if self.opt.ranks == 0 {
            self.opt.ranks = 1;
        }
        self.opt.delta = env_flag_enabled("AFF_PCACHE_DELTA", true) && o.delta;
        self.stats = PrefixCacheStats::default();

        for &r in regions {
            if r.row_bytes == 0 || r.rows == 0 {
                continue;
            }
            if r.ratio != 0 {
                self.app.push(r);
            } else {
                self.roll.push(r);
            }
        }
        if let Err(e) = self.build_layout() {
            self.close();
            return Err(e);
        }

        self.fp = self.fp.wrapping_mul(1099511628211u64) ^ self.blk_payload;
        self.fp = self.fp.wrapping_mul(1099511628211u64) ^ self.ck_payload;

        if let Err(e) = std::fs::create_dir_all(&o.dir) {
            self.close();
            return Err(PcacheError::Msg(format!("cannot create {}: {}", o.dir, e)));
        }
        let _ = unsafe {
            let cdir = CString::new(o.dir.as_str()).unwrap_or_default();
            libc::chmod(cdir.as_ptr(), 0o700)
        };

        let pc = o.ckpt_percent.min(90) as u64;
        let ck_bytes = o.budget_bytes / 100 * pc;
        let n_ck = ((ck_bytes / self.ck_slot).min(1u64 << 20)).max(2) as u32;
        let ck_reserved = (n_ck as u64) * self.ck_slot;
        let blk_bytes = o.budget_bytes.saturating_sub(ck_reserved);
        let n_blk = (blk_bytes / self.blk_slot).min(1u64 << 22) as u32;
        if n_blk < 8 {
            let msg = format!(
                "prefix cache budget {} MiB holds only {} blocks of {} MiB; raise --prefix-cache-gib",
                o.budget_bytes >> 20,
                n_blk,
                self.blk_slot >> 20
            );
            self.close();
            return Err(PcacheError::Msg(msg));
        }

        self.blk = vec![Slot::default(); n_blk as usize];
        self.ck = vec![Slot::default(); n_ck as usize];

        let (blk_fd, ck_fd) = match self.open_files(n_blk, n_ck) {
            Ok(fds) => fds,
            Err(e) => {
                self.close();
                return Err(e);
            }
        };

        let qd = o.queue_depth.max(1) as usize;
        let mut stage = Vec::with_capacity(qd);
        for _ in 0..qd {
            let Some(buf) = AlignedBuf::new(self.ck_slot as usize) else {
                unsafe {
                    libc::close(blk_fd);
                    libc::close(ck_fd);
                }
                self.close();
                return Err(PcacheError::Msg(
                    "cannot allocate the prefix cache staging arena".into(),
                ));
            };
            stage.push(buf);
        }

        let gblocks = (K_RESTORE_ARENA_BYTES / self.blk_slot).max(1) as u32;
        let mut rbuf = Vec::with_capacity(gblocks as usize);
        for _ in 0..gblocks {
            let Some(buf) = AlignedBuf::new(self.blk_slot as usize) else {
                unsafe {
                    libc::close(blk_fd);
                    libc::close(ck_fd);
                }
                self.close();
                return Err(PcacheError::Msg(
                    "cannot allocate the prefix cache restore arena".into(),
                ));
            };
            rbuf.push(buf);
        }

        let gather_bytes = round_up((gblocks as u64) * self.blk_payload, K_ALIGN);
        let hdr_bytes = round_up(
            size_of::<SlotHeader>() as u64 + (o.block_tokens as u64) * (size_of::<u32>() as u64),
            K_ALIGN,
        );
        let (Some(gather0), Some(ckbuf), Some(hdr_buf)) = (
            AlignedBuf::new(gather_bytes as usize),
            AlignedBuf::new(self.ck_slot as usize),
            AlignedBuf::new(hdr_bytes as usize),
        ) else {
            unsafe {
                libc::close(blk_fd);
                libc::close(ck_fd);
            }
            self.close();
            return Err(PcacheError::Msg(
                "cannot allocate the prefix cache gather arena".into(),
            ));
        };

        let batch_env = env_flag_enabled("AFF_PCACHE_BATCH_IO", true);
        let use_async_save = batch_env && io.save_async.is_some() && io.sync_all.is_some();
        let use_async_load = batch_env && io.load_async.is_some() && io.sync_all.is_some();
        let pipe_on = env_flag_enabled("AFF_PCACHE_PIPELINE", true) && use_async_load;
        let gather1 = if pipe_on && gather_bytes > 0 {
            AlignedBuf::new(gather_bytes as usize)
        } else {
            None
        };

        let (free_stage_tx, free_stage_rx) = bounded::<usize>(qd);
        for i in 0..qd {
            let _ = free_stage_tx.send(i);
        }

        let shared = Arc::new(WriterShared {
            blk_fd,
            ck_fd,
            blk_slot: self.blk_slot,
            ck_slot: self.ck_slot,
            hdr_bytes,
            stage,
            free_stage_tx,
            tracker: WriteTracker::new(),
            bytes_written: AtomicU64::new(0),
        });

        let pinned_roll = env_flag_enabled("AFF_PCACHE_PINNED_ROLL", true);
        let mut init_roll_buf = if self.roll_payload > 0 {
            RollBuf::new_uninit(self.roll_payload as usize)
        } else {
            None
        };
        let mut pinned_ptrs = Vec::new();
        let mut unpin_host = None;
        let mut unpin_ctx = std::ptr::null_mut();
        if batch_env {
            if let Some(pin) = io.pin_host {
                unpin_host = io.unpin_host;
                unpin_ctx = io.ctx;
                let mut try_pin = |p: *mut u8, bytes: u64| {
                    if !p.is_null() && bytes > 0 && unsafe { pin(io.ctx, p as *mut c_void, bytes) } {
                        pinned_ptrs.push(p as *mut c_void);
                    }
                };
                for sb in &shared.stage {
                    try_pin(sb.ptr, self.ck_slot);
                }
                try_pin(gather0.ptr, gather_bytes);
                if let Some(ref g1) = gather1 {
                    try_pin(g1.ptr, gather_bytes);
                }
                try_pin(ckbuf.ptr, self.ck_slot);
                if !rbuf.is_empty() {
                    try_pin(rbuf[0].ptr, self.blk_slot);
                }
                if pinned_roll {
                    if let Some(ref rb) = init_roll_buf {
                        let roll_alloc_bytes = round_up(self.roll_payload, K_ALIGN);
                        try_pin(rb.buf.ptr, roll_alloc_bytes);
                    }
                }
            }
        }
        let roll_pool = Arc::new(Mutex::new(init_roll_buf.take()));

        let blk_bucket_len = next_pow2(n_blk * 2) as usize;
        let ck_bucket_len = next_pow2(n_ck * 2) as usize;
        let blk_pp_len = next_pow2(n_blk * 2) as usize;

        let (job_tx, job_rx) = unbounded::<WriterJob>();
        let n_writers = writer_count();
        let mut writers = Vec::with_capacity(n_writers);
        for wi in 0..n_writers {
            let sh = shared.clone();
            let rx = job_rx.clone();
            let jh = std::thread::Builder::new()
                .name(format!("pcache-w{wi}"))
                .spawn(move || writer_loop(sh, rx))
                .expect("spawn pcache writer");
            writers.push(jh);
        }

        let mut imp = ImplState {
            blk_bucket: vec![K_NO_SLOT; blk_bucket_len],
            ck_bucket: vec![K_NO_SLOT; ck_bucket_len],
            blk_mask: (blk_bucket_len - 1) as u32,
            ck_mask: (ck_bucket_len - 1) as u32,
            blk_pp_bucket: vec![K_NO_SLOT; blk_pp_len],
            blk_pp_next: vec![K_NO_SLOT; n_blk as usize],
            blk_pp_mask: (blk_pp_len - 1) as u32,
            blk_head: K_NO_SLOT,
            blk_tail: K_NO_SLOT,
            ck_head: K_NO_SLOT,
            ck_tail: K_NO_SLOT,
            shared,
            free_stage_rx,
            job_tx: Some(job_tx),
            writers,
            rbuf,
            gather: [Some(gather0), gather1],
            gblocks,
            ckbuf,
            hdr_buf,
            hdr_bytes,
            use_async_save,
            use_async_load,
            roll_pool,
            pinned_ptrs,
            unpin_host,
            unpin_ctx,
        };
        Self::thread_free_lists_into(&mut self.blk, &mut self.ck, &mut imp);
        self.imp = Some(imp);
        if self.opt.persistent {
            let _ = self.load_index();
        }
        self.ready = true;
        Ok(())
    }

    fn open_files(&self, n_blk: u32, n_ck: u32) -> Result<(libc::c_int, libc::c_int), PcacheError> {
        let bp = Path::new(&self.opt.dir).join("blocks.bin");
        let cp = Path::new(&self.opt.dir).join("ckpts.bin");
        let c_bp = CString::new(bp.as_os_str().as_bytes()).unwrap();
        let c_cp = CString::new(cp.as_os_str().as_bytes()).unwrap();
        let flags = libc::O_RDWR | libc::O_CREAT | libc::O_DIRECT;
        let blk_fd = unsafe { libc::open(c_bp.as_ptr(), flags, 0o600) };
        let ck_fd = unsafe { libc::open(c_cp.as_ptr(), flags, 0o600) };
        if blk_fd < 0 || ck_fd < 0 {
            let err = std::io::Error::last_os_error();
            if blk_fd >= 0 {
                unsafe { libc::close(blk_fd) };
            }
            if ck_fd >= 0 {
                unsafe { libc::close(ck_fd) };
            }
            return Err(PcacheError::Msg(format!(
                "cannot open {} with O_DIRECT: {} (the cache directory must be on a filesystem that supports it)",
                bp.display(),
                err
            )));
        }
        let bb = (n_blk as u64) * self.blk_slot;
        let cb = (n_ck as u64) * self.ck_slot;
        let r1 = unsafe { libc::fallocate(blk_fd, 0, 0, bb as libc::off_t) };
        let r2 = unsafe { libc::fallocate(ck_fd, 0, 0, cb as libc::off_t) };
        if r1 != 0 || r2 != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(blk_fd);
                libc::close(ck_fd);
            }
            return Err(PcacheError::Msg(format!(
                "cannot reserve {} MiB in {}: {}",
                (bb + cb) >> 20,
                self.opt.dir,
                err
            )));
        }
        if !self.opt.persistent {
            unsafe {
                libc::unlink(c_bp.as_ptr());
                libc::unlink(c_cp.as_ptr());
            }
        }
        Ok((blk_fd, ck_fd))
    }

    fn thread_free_lists_into(blk: &mut [Slot], ck: &mut [Slot], imp: &mut ImplState) {
        let nb = blk.len() as u32;
        let nc = ck.len() as u32;
        for (i, s) in blk.iter_mut().enumerate() {
            let iu = i as u32;
            s.prev = if iu > 0 { iu - 1 } else { K_NO_SLOT };
            s.next = if iu + 1 < nb { iu + 1 } else { K_NO_SLOT };
        }
        imp.blk_head = if nb > 0 { 0 } else { K_NO_SLOT };
        imp.blk_tail = if nb > 0 { nb - 1 } else { K_NO_SLOT };
        for (i, s) in ck.iter_mut().enumerate() {
            let iu = i as u32;
            s.prev = if iu > 0 { iu - 1 } else { K_NO_SLOT };
            s.next = if iu + 1 < nc { iu + 1 } else { K_NO_SLOT };
        }
        imp.ck_head = if nc > 0 { 0 } else { K_NO_SLOT };
        imp.ck_tail = if nc > 0 { nc - 1 } else { K_NO_SLOT };
    }

    pub fn close(&mut self) {
        if let Some(mut imp) = self.imp.take() {
            imp.job_tx.take();
            for jh in imp.writers.drain(..) {
                let _ = jh.join();
            }
            if imp.shared.tracker.has_active_work() {
                eprintln!("fatal: prefix cache closed with staged writes still in flight");
                std::process::abort();
            }
            self.stats.bytes_written = imp.shared.bytes_written.load(Ordering::Relaxed);
            if self.opt.persistent && self.ready {
                let _ = self.save_index_with(&imp);
            }
            imp.unpin_all();
            drop(imp);
        }
        self.blk.clear();
        self.ck.clear();
        self.app.clear();
        self.roll.clear();
        self.ready = false;
    }

    fn touch(&mut self, slot: u32, ckpt: bool) {
        let imp = self.imp.as_mut().unwrap();
        let (t, head, tail) = if ckpt {
            (&mut self.ck, &mut imp.ck_head, &mut imp.ck_tail)
        } else {
            (&mut self.blk, &mut imp.blk_head, &mut imp.blk_tail)
        };
        if *tail == slot {
            return;
        }
        let s_prev = t[slot as usize].prev;
        let s_next = t[slot as usize].next;
        if s_prev != K_NO_SLOT {
            t[s_prev as usize].next = s_next;
        } else {
            *head = s_next;
        }
        if s_next != K_NO_SLOT {
            t[s_next as usize].prev = s_prev;
        }
        t[slot as usize].prev = *tail;
        t[slot as usize].next = K_NO_SLOT;
        if *tail != K_NO_SLOT {
            t[*tail as usize].next = slot;
        } else {
            *head = slot;
        }
        *tail = slot;
    }

    fn unlink_from_hash(
        t: &mut [Slot],
        bucket: &mut [u32],
        mask: u32,
        ckpt: bool,
        imp_pp_bucket: &mut [u32],
        imp_pp_next: &mut [u32],
        pp_mask: u32,
        i: u32,
    ) {
        let s = t[i as usize];
        if s.used == 0 {
            return;
        }
        let key_bytes = if ckpt { &s.parent } else { &s.key };
        let b = (u32::from_le_bytes(key_bytes[..4].try_into().unwrap())) & mask;
        let mut cur = bucket[b as usize];
        let mut prev_slot = K_NO_SLOT;
        while cur != K_NO_SLOT && cur != i {
            prev_slot = cur;
            cur = t[cur as usize].hnext;
        }
        if cur == i {
            if prev_slot == K_NO_SLOT {
                bucket[b as usize] = s.hnext;
            } else {
                t[prev_slot as usize].hnext = s.hnext;
            }
        }
        if !ckpt {
            let pb = pp_bucket_idx(&s.parent, s.pos, pp_mask);
            let mut pcur = imp_pp_bucket[pb as usize];
            let mut pprev = K_NO_SLOT;
            while pcur != K_NO_SLOT && pcur != i {
                pprev = pcur;
                pcur = imp_pp_next[pcur as usize];
            }
            if pcur == i {
                if pprev == K_NO_SLOT {
                    imp_pp_bucket[pb as usize] = imp_pp_next[i as usize];
                } else {
                    imp_pp_next[pprev as usize] = imp_pp_next[i as usize];
                }
            }
            imp_pp_next[i as usize] = K_NO_SLOT;
        }
    }

    fn drop_slot(&mut self, slot: u32, ckpt: bool) {
        let imp = self.imp.as_mut().unwrap();
        let (t, bucket, mask, head, tail) = if ckpt {
            (
                &mut self.ck,
                &mut imp.ck_bucket,
                imp.ck_mask,
                &mut imp.ck_head,
                &mut imp.ck_tail,
            )
        } else {
            (
                &mut self.blk,
                &mut imp.blk_bucket,
                imp.blk_mask,
                &mut imp.blk_head,
                &mut imp.blk_tail,
            )
        };
        Self::unlink_from_hash(
            t,
            bucket,
            mask,
            ckpt,
            &mut imp.blk_pp_bucket,
            &mut imp.blk_pp_next,
            imp.blk_pp_mask,
            slot,
        );
        let s = &mut t[slot as usize];
        s.hnext = K_NO_SLOT;
        s.used = 0;
        s.state_only = 0;
        s.key = [0u8; 32];
        s.parent = [0u8; 32];
        s.n_tokens = 0;
        s.pos = 0;

        if *head == slot {
            return;
        }
        let s_prev = s.prev;
        let s_next = s.next;
        if s_prev != K_NO_SLOT {
            t[s_prev as usize].next = s_next;
        }
        if s_next != K_NO_SLOT {
            t[s_next as usize].prev = s_prev;
        } else {
            *tail = s_prev;
        }
        t[slot as usize].prev = K_NO_SLOT;
        t[slot as usize].next = *head;
        if *head != K_NO_SLOT {
            t[*head as usize].prev = slot;
        }
        *head = slot;
        if *tail == K_NO_SLOT {
            *tail = slot;
        }
    }

    fn claim(&mut self, ckpt: bool) -> Option<u32> {
        let imp = self.imp.as_mut().unwrap();
        let (t, bucket, mask, head) = if ckpt {
            (&mut self.ck, &mut imp.ck_bucket, imp.ck_mask, imp.ck_head)
        } else {
            (&mut self.blk, &mut imp.blk_bucket, imp.blk_mask, imp.blk_head)
        };
        if head == K_NO_SLOT {
            return None;
        }
        let i = head;
        let was_used = t[i as usize].used != 0;
        if was_used {
            Self::unlink_from_hash(
                t,
                bucket,
                mask,
                ckpt,
                &mut imp.blk_pp_bucket,
                &mut imp.blk_pp_next,
                imp.blk_pp_mask,
                i,
            );
            self.stats.blocks_evicted += 1;
        }
        t[i as usize].hnext = K_NO_SLOT;
        t[i as usize].used = 1;
        Some(i)
    }

    fn find(&self, key: &[u8; 32]) -> Option<u32> {
        let imp = self.imp.as_ref()?;
        let b = u32::from_le_bytes(key[..4].try_into().unwrap()) & imp.blk_mask;
        let mut i = imp.blk_bucket[b as usize];
        while i != K_NO_SLOT {
            let sl = &self.blk[i as usize];
            if sl.used != 0 && &sl.key == key {
                return Some(i);
            }
            i = sl.hnext;
        }
        None
    }

    fn find_ckpt(&self, parent: &[u8; 32], ids: &[u32], avail: u32) -> Option<(u32, u32)> {
        let imp = self.imp.as_ref()?;
        let b = u32::from_le_bytes(parent[..4].try_into().unwrap()) & imp.ck_mask;
        let mut best: Option<(u32, u32)> = None;
        let mut i = imp.ck_bucket[b as usize];
        while i != K_NO_SLOT {
            let cur = i;
            let s = &self.ck[cur as usize];
            i = s.hnext;
            if s.used == 0 || &s.parent != parent {
                continue;
            }
            if s.n_tokens > avail {
                continue;
            }
            if let Some((_, best_tail)) = best {
                if s.n_tokens <= best_tail {
                    continue;
                }
            }
            let probe = block_key(self.fp, Some(parent), &ids[..s.n_tokens as usize]);
            if probe != s.key {
                continue;
            }
            best = Some((cur, s.n_tokens));
        }
        best
    }

    fn find_base_block(
        &mut self,
        parent: &[u8; 32],
        pos: u32,
        tail_ids: &[u32],
    ) -> Option<u32> {
        if tail_ids.is_empty() {
            return None;
        }
        let imp = self.imp.as_mut()?;
        let mut drained = false;
        let pb = pp_bucket_idx(parent, pos, imp.blk_pp_mask);
        let mut s = imp.blk_pp_bucket[pb as usize];
        while s != K_NO_SLOT {
            let next_s = imp.blk_pp_next[s as usize];
            if self.blk[s as usize].used == 0
                || self.blk[s as usize].pos != pos
                || &self.blk[s as usize].parent != parent
            {
                s = next_s;
                continue;
            }
            if imp.shared.blk_fd < 0 {
                return Some(s);
            }
            if !drained {
                if imp.shared.tracker.has_active_work() {
                    imp.shared.tracker.drain();
                }
                drained = true;
                if self.blk[s as usize].used == 0
                    || self.blk[s as usize].pos != pos
                    || &self.blk[s as usize].parent != parent
                {
                    s = next_s;
                    continue;
                }
            }
            if read_exact_pread(
                imp.shared.blk_fd,
                imp.hdr_buf.as_mut_ptr(),
                imp.hdr_bytes,
                (s as u64) * self.blk_slot,
            )
            .is_err()
            {
                s = next_s;
                continue;
            }
            let bh = unsafe { &*(imp.hdr_buf.as_ptr() as *const SlotHeader) };
            let btok = unsafe {
                std::slice::from_raw_parts(
                    imp.hdr_buf.as_ptr().add(size_of::<SlotHeader>()) as *const u32,
                    tail_ids.len(),
                )
            };
            if bh.magic == K_BLOCK_MAGIC
                && bh.fingerprint == self.fp
                && bh.n_tokens >= tail_ids.len() as u32
                && btok == tail_ids
            {
                return Some(s);
            }
            s = next_s;
        }
        None
    }

    fn chain(&self, ids: &[u32]) -> Vec<[u8; 32]> {
        let b = self.opt.block_tokens as usize;
        let nb = ids.len() / b;
        let mut keys = Vec::with_capacity(nb);
        for i in 0..nb {
            let parent = if i > 0 { Some(&keys[i - 1]) } else { None };
            keys.push(block_key(self.fp, parent, &ids[i * b..(i + 1) * b]));
        }
        keys
    }

    pub fn lookup(&self, ids: &[u32], blocks_matched: Option<&mut u32>) -> u32 {
        if !self.ready || ids.is_empty() {
            if let Some(out) = blocks_matched {
                *out = 0;
            }
            return 0;
        }
        let b = self.opt.block_tokens as usize;
        let keys = self.chain(ids);
        let nb = keys.len();
        let mut have = 0usize;
        while have < nb && self.find(&keys[have]).is_some() {
            have += 1;
        }
        if let Some(out) = blocks_matched {
            *out = have as u32;
        }
        for k in (0..=have).rev() {
            let parent = if k > 0 { &keys[k - 1] } else { &K_ROOT };
            if let Some((_, tail)) = self.find_ckpt(parent, &ids[k * b..], (ids.len() - k * b) as u32)
            {
                return (k * b) as u32 + tail;
            }
        }
        0
    }

    pub fn restore(&mut self, ids: &[u32], n_restore: u32) -> Result<(), PcacheError> {
        if !self.ready || n_restore == 0 {
            return Err(PcacheError::Msg("prefix cache not ready".into()));
        }
        let n_res = n_restore as usize;
        if ids.len() < n_res {
            return Err(PcacheError::Msg("ids shorter than n_restore".into()));
        }
        self.drain();

        let b = self.opt.block_tokens as usize;
        let nfull = n_res / b;
        let tail = n_res % b;
        let keys = self.chain(&ids[..n_res]);

        self.stats.lookups += 1;
        let par_restore = env_flag_enabled("AFF_PCACHE_PAR_RESTORE", true);
        let hdr = round_up(
            size_of::<SlotHeader>() as u64 + (b as u64) * (size_of::<u32>() as u64),
            K_ALIGN,
        ) as usize;

        struct RegionGatherMeta {
            off: usize,
            rpb: u64,
            seg: usize,
        }
        let mut reg_meta = Vec::with_capacity(self.app.len());
        {
            let mut o = 0usize;
            for r in &self.app {
                let rpb = (b as u64) / (r.ratio as u64);
                let seg = (rpb * r.row_bytes) as usize;
                reg_meta.push(RegionGatherMeta { off: o, rpb, seg });
                o += (K_SAVED_RANKS as usize) * seg;
            }
        }

        let mut used = vec![K_NO_SLOT; nfull];
        let dbl_buf = {
            let imp = self.imp.as_ref().unwrap();
            imp.gather[1].is_some() && imp.use_async_load
        };
        let mut slot_in_flight = [false, false];

        let sync_all_fn = self.io.sync_all;
        let io_ctx = self.io.ctx;
        let sync_in_flight = |flags: &mut [bool; 2]| -> bool {
            if !flags[0] && !flags[1] {
                return true;
            }
            *flags = [false, false];
            unsafe { sync_all_fn.unwrap()(io_ctx) }
        };

        let gblocks = self.imp.as_ref().unwrap().gblocks as usize;
        let mut b0 = 0usize;
        let mut bi = 0usize;
        while b0 < nfull {
            let g = gblocks.min(nfull - b0);
            if par_restore && g >= 2 {
                #[derive(Clone, Copy)]
                enum ReadStatus {
                    Ok,
                    Vanished,
                    ReadErr(i32),
                    VerifyErr,
                }
                #[derive(Clone, Copy)]
                struct BlockReadRes {
                    status: ReadStatus,
                    slot: u32,
                }

                // Lookup slots first (fast in-memory) so workers only touch disjoint rbuf[i] + pread.
                let mut found_slots = [K_NO_SLOT; 64];
                let mut found_vec;
                let slots_slice: &mut [u32] = if g <= found_slots.len() {
                    &mut found_slots[..g]
                } else {
                    found_vec = vec![K_NO_SLOT; g];
                    &mut found_vec
                };
                for i in 0..g {
                    if let Some(s) = self.find(&keys[b0 + i]) {
                        slots_slice[i] = s;
                    }
                }

                let blk_fd = self.imp.as_ref().unwrap().shared.blk_fd;
                let blk_slot = self.blk_slot;
                let fp = self.fp;
                let b_u32 = b as u32;
                let mut res = vec![
                    BlockReadRes {
                        status: ReadStatus::Ok,
                        slot: K_NO_SLOT,
                    };
                    g
                ];

                let rbuf = &mut self.imp.as_mut().unwrap().rbuf[..g];
                rbuf.par_iter_mut()
                    .zip(res.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (buf, r))| {
                        let s = slots_slice[i];
                        if s == K_NO_SLOT {
                            *r = BlockReadRes {
                                status: ReadStatus::Vanished,
                                slot: K_NO_SLOT,
                            };
                            return;
                        }
                        if let Err(err_no) = read_exact_pread(
                            blk_fd,
                            buf.as_mut_ptr(),
                            blk_slot,
                            (s as u64) * blk_slot,
                        ) {
                            *r = BlockReadRes {
                                status: ReadStatus::ReadErr(err_no),
                                slot: s,
                            };
                            return;
                        }
                        let h = unsafe { &*(buf.as_ptr() as *const SlotHeader) };
                        let tok = unsafe {
                            std::slice::from_raw_parts(
                                buf.as_ptr().add(size_of::<SlotHeader>()) as *const u32,
                                b,
                            )
                        };
                        if h.magic != K_BLOCK_MAGIC
                            || h.fingerprint != fp
                            || h.n_tokens != b_u32
                            || tok != &ids[(b0 + i) * b..(b0 + i + 1) * b]
                        {
                            *r = BlockReadRes {
                                status: ReadStatus::VerifyErr,
                                slot: s,
                            };
                            return;
                        }
                        *r = BlockReadRes {
                            status: ReadStatus::Ok,
                            slot: s,
                        };
                    });

                for (i, r) in res.into_iter().enumerate() {
                    match r.status {
                        ReadStatus::Vanished => {
                            let _ = sync_in_flight(&mut slot_in_flight);
                            return Err(PcacheError::Msg(
                                "prefix cache: a block vanished between lookup and restore".into(),
                            ));
                        }
                        ReadStatus::ReadErr(err_no) => {
                            let _ = sync_in_flight(&mut slot_in_flight);
                            return Err(PcacheError::Msg(format!(
                                "prefix cache: block read failed: {}",
                                std::io::Error::from_raw_os_error(err_no)
                            )));
                        }
                        ReadStatus::VerifyErr => {
                            let _ = sync_in_flight(&mut slot_in_flight);
                            self.stats.verify_misses += 1;
                            self.drop_slot(r.slot, false);
                            return Err(PcacheError::Msg(
                                "prefix cache: a block failed verification".into(),
                            ));
                        }
                        ReadStatus::Ok => {
                            self.stats.bytes_read += blk_slot;
                            used[b0 + i] = r.slot;
                        }
                    }
                }
            } else {
                for i in 0..g {
                    let Some(s) = self.find(&keys[b0 + i]) else {
                        let _ = sync_in_flight(&mut slot_in_flight);
                        return Err(PcacheError::Msg(
                            "prefix cache: a block vanished between lookup and restore".into(),
                        ));
                    };
                    let blk_fd = self.imp.as_ref().unwrap().shared.blk_fd;
                    let rbuf_ptr = self.imp.as_mut().unwrap().rbuf[i].as_mut_ptr();
                    if let Err(err_no) = read_exact_pread(
                        blk_fd,
                        rbuf_ptr,
                        self.blk_slot,
                        (s as u64) * self.blk_slot,
                    ) {
                        let _ = sync_in_flight(&mut slot_in_flight);
                        return Err(PcacheError::Msg(format!(
                            "prefix cache: block read failed: {}",
                            std::io::Error::from_raw_os_error(err_no)
                        )));
                    }
                    let h = unsafe { &*(rbuf_ptr as *const SlotHeader) };
                    let tok = unsafe {
                        std::slice::from_raw_parts(
                            rbuf_ptr.add(size_of::<SlotHeader>()) as *const u32,
                            b,
                        )
                    };
                    if h.magic != K_BLOCK_MAGIC
                        || h.fingerprint != self.fp
                        || h.n_tokens != b as u32
                        || tok != &ids[(b0 + i) * b..(b0 + i + 1) * b]
                    {
                        let _ = sync_in_flight(&mut slot_in_flight);
                        self.stats.verify_misses += 1;
                        self.drop_slot(s, false);
                        return Err(PcacheError::Msg(
                            "prefix cache: a block failed verification".into(),
                        ));
                    }
                    self.stats.bytes_read += self.blk_slot;
                    used[b0 + i] = s;
                }
            }

            let buf_idx = if dbl_buf { bi & 1 } else { 0 };
            if slot_in_flight[buf_idx] && !sync_in_flight(&mut slot_in_flight) {
                return Err(PcacheError::Msg(
                    "prefix cache: async restore sync failed".into(),
                ));
            }

            let total_copies = self.app.len() * (K_SAVED_RANKS as usize) * g;
            {
                let imp = self.imp.as_mut().unwrap();
                let gbuf_ptr = imp.gather[buf_idx].as_mut().unwrap().as_mut_ptr();
                if par_restore && (g as u64) * self.blk_payload >= (256 << 10) && total_copies >= 2
                {
                    #[derive(Clone, Copy)]
                    struct SendMutPtr(*mut u8);
                    unsafe impl Send for SendMutPtr {}
                    unsafe impl Sync for SendMutPtr {}
                    let gp = SendMutPtr(gbuf_ptr);
                    let rbuf_ref = &imp.rbuf[..g];
                    let reg_ref = &reg_meta;
                    (0..total_copies).into_par_iter().for_each(|job| {
                        let _keep = &gp;
                        let ri = job / ((K_SAVED_RANKS as usize) * g);
                        let rem = job % ((K_SAVED_RANKS as usize) * g);
                        let src_rk = rem / g;
                        let i = rem % g;
                        let m = &reg_ref[ri];
                        unsafe {
                            let dst = gp
                                .0
                                .add(g * m.off + src_rk * g * m.seg + i * m.seg);
                            let src = rbuf_ref[i]
                                .as_ptr()
                                .add(hdr + m.off + src_rk * m.seg);
                            std::ptr::copy_nonoverlapping(src, dst, m.seg);
                        }
                    });
                } else {
                    for (ri, m) in reg_meta.iter().enumerate() {
                        let _ = ri;
                        let dst_ri = unsafe { gbuf_ptr.add(g * m.off) };
                        for src_rk in 0..(K_SAVED_RANKS as usize) {
                            let dst_rk = unsafe { dst_ri.add(src_rk * g * m.seg) };
                            for i in 0..g {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        imp.rbuf[i]
                                            .as_ptr()
                                            .add(hdr + m.off + src_rk * m.seg),
                                        dst_rk.add(i * m.seg),
                                        m.seg,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            let use_async_load = self.imp.as_ref().unwrap().use_async_load;
            let gbuf_ptr = self.imp.as_ref().unwrap().gather[buf_idx].as_ref().unwrap().as_ptr();
            let mut batch_async_queued = false;
            for (ri, r) in self.app.iter().enumerate() {
                let m = &reg_meta[ri];
                let dst_ri = unsafe { gbuf_ptr.add(g * m.off) };
                for rk in 0..self.opt.ranks {
                    let src_rk = if rk < K_SAVED_RANKS { rk as usize } else { 0 };
                    let src_ptr = unsafe { dst_ri.add(src_rk * g * m.seg) };
                    let ok = unsafe {
                        if use_async_load {
                            self.io.load_async.unwrap()(
                                self.io.ctx,
                                r.part,
                                r.layer,
                                rk,
                                (b0 as u64) * m.rpb,
                                (g as u64) * m.rpb,
                                src_ptr as *const c_void,
                            )
                        } else {
                            self.io.load.unwrap()(
                                self.io.ctx,
                                r.part,
                                r.layer,
                                rk,
                                (b0 as u64) * m.rpb,
                                (g as u64) * m.rpb,
                                src_ptr as *const c_void,
                            )
                        }
                    };
                    if !ok {
                        if batch_async_queued || slot_in_flight[0] || slot_in_flight[1] {
                            let _ = unsafe { self.io.sync_all.unwrap()(self.io.ctx) };
                        }
                        return Err(PcacheError::Msg(
                            "prefix cache: the engine refused a restored block".into(),
                        ));
                    }
                    if use_async_load {
                        batch_async_queued = true;
                    }
                }
            }

            if dbl_buf {
                if batch_async_queued {
                    slot_in_flight[buf_idx] = true;
                }
            } else if batch_async_queued && !unsafe { self.io.sync_all.unwrap()(self.io.ctx) } {
                return Err(PcacheError::Msg(
                    "prefix cache: async restore sync failed".into(),
                ));
            }

            b0 += g;
            bi += 1;
        }
        if !sync_in_flight(&mut slot_in_flight) {
            return Err(PcacheError::Msg(
                "prefix cache: async restore sync failed".into(),
            ));
        }

        // ---- checkpoint ----
        let parent = if nfull > 0 { &keys[nfull - 1] } else { &K_ROOT };
        let Some((cs, got)) = self.find_ckpt(parent, &ids[nfull * b..], tail as u32) else {
            return Err(PcacheError::Msg(
                "prefix cache: the checkpoint vanished between lookup and restore".into(),
            ));
        };
        if got as usize != tail {
            return Err(PcacheError::Msg(
                "prefix cache: the checkpoint vanished between lookup and restore".into(),
            ));
        }
        {
            let imp = self.imp.as_mut().unwrap();
            if let Err(err_no) = read_exact_pread(
                imp.shared.ck_fd,
                imp.ckbuf.as_mut_ptr(),
                imp.hdr_bytes,
                (cs as u64) * self.ck_slot,
            ) {
                return Err(PcacheError::Msg(format!(
                    "prefix cache: checkpoint read failed: {}",
                    std::io::Error::from_raw_os_error(err_no)
                )));
            }
        }
        let (h_magic, h_fp, h_pos, h_payload_bytes, h_flags, tok_match) = {
            let imp = self.imp.as_ref().unwrap();
            let h = unsafe { &*(imp.ckbuf.as_ptr() as *const SlotHeader) };
            let tok = unsafe {
                std::slice::from_raw_parts(
                    imp.ckbuf.as_ptr().add(size_of::<SlotHeader>()) as *const u32,
                    tail,
                )
            };
            (
                h.magic,
                h.fingerprint,
                h.pos,
                h.payload_bytes,
                h.flags,
                tail == 0 || tok == &ids[nfull * b..nfull * b + tail],
            )
        };
        if h_magic != K_CKPT_MAGIC || h_fp != self.fp || h_pos != n_restore || !tok_match {
            self.stats.verify_misses += 1;
            self.drop_slot(cs, true);
            return Err(PcacheError::Msg(
                "prefix cache: the checkpoint failed verification".into(),
            ));
        }

        let hdr_bytes = self.imp.as_ref().unwrap().hdr_bytes;
        let payload_rd = if h_payload_bytes > 0 {
            (self.ck_slot - hdr_bytes).min(round_up(h_payload_bytes, K_ALIGN))
        } else {
            self.ck_slot - hdr_bytes
        };
        if payload_rd > 0 {
            let imp = self.imp.as_mut().unwrap();
            if let Err(err_no) = read_exact_pread(
                imp.shared.ck_fd,
                unsafe { imp.ckbuf.as_mut_ptr().add(hdr_bytes as usize) },
                payload_rd,
                (cs as u64) * self.ck_slot + hdr_bytes,
            ) {
                return Err(PcacheError::Msg(format!(
                    "prefix cache: checkpoint read failed: {}",
                    std::io::Error::from_raw_os_error(err_no)
                )));
            }
        }
        self.stats.bytes_read += hdr_bytes + payload_rd;

        let use_async_load = self.imp.as_ref().unwrap().use_async_load;
        let io_copy = self.io;
        let mut ckpt_async_queued = false;
        let load_ckpt = move |queued: &mut bool,
                              r: &KvRegion,
                              rk: u32,
                              row0: u64,
                              nrows: u64,
                              src: *const u8,
                              err_msg: &str|
              -> Result<(), PcacheError> {
            let ok = unsafe {
                if use_async_load {
                    io_copy.load_async.unwrap()(
                        io_copy.ctx,
                        r.part,
                        r.layer,
                        rk,
                        row0,
                        nrows,
                        src as *const c_void,
                    )
                } else {
                    io_copy.load.unwrap()(
                        io_copy.ctx,
                        r.part,
                        r.layer,
                        rk,
                        row0,
                        nrows,
                        src as *const c_void,
                    )
                }
            };
            if !ok {
                if *queued {
                    let _ = unsafe { io_copy.sync_all.unwrap()(io_copy.ctx) };
                }
                return Err(PcacheError::Msg(err_msg.into()));
            }
            if use_async_load {
                *queued = true;
            }
            Ok(())
        };

        let mut off = hdr as u64;
        let ckbuf_ptr = self.imp.as_ref().unwrap().ckbuf.as_ptr();
        for r in &self.roll {
            for rk in 0..self.opt.ranks {
                let src_rk = if rk < K_SAVED_RANKS { rk as u64 } else { 0 };
                load_ckpt(
                    &mut ckpt_async_queued,
                    r,
                    rk,
                    0,
                    r.rows,
                    unsafe { ckbuf_ptr.add((off + src_rk * r.rows * r.row_bytes) as usize) },
                    "prefix cache: the engine refused a restored ring",
                )?;
            }
            off += (K_SAVED_RANKS as u64) * r.rows * r.row_bytes;
        }

        if tail > 0 {
            let mut restored_delta = false;
            let try_delta = ((h_flags & K_CKPT_FLAG_DELTA) != 0) || self.ck[cs as usize].state_only != 0;
            if try_delta {
                let tail_ids = &ids[nfull * b..nfull * b + tail];
                let base_opt = self.find_base_block(parent, ((nfull + 1) * b) as u32, tail_ids);
                match base_opt {
                    None => {
                        if (h_flags & K_CKPT_FLAG_DELTA) != 0 {
                            if ckpt_async_queued {
                                let _ = unsafe { self.io.sync_all.unwrap()(self.io.ctx) };
                            }
                            self.stats.verify_misses += 1;
                            self.drop_slot(cs, true);
                            return Err(PcacheError::Msg(
                                "prefix cache: state-only checkpoint missing base block in store"
                                    .into(),
                            ));
                        }
                        self.ck[cs as usize].state_only = 0;
                    }
                    Some(bs) => {
                        {
                            let imp = self.imp.as_mut().unwrap();
                            if let Err(err_no) = read_exact_pread(
                                imp.shared.blk_fd,
                                imp.rbuf[0].as_mut_ptr(),
                                self.blk_slot,
                                (bs as u64) * self.blk_slot,
                            ) {
                                if ckpt_async_queued {
                                    let _ = unsafe { self.io.sync_all.unwrap()(self.io.ctx) };
                                }
                                return Err(PcacheError::Msg(format!(
                                    "prefix cache: base block read failed: {}",
                                    std::io::Error::from_raw_os_error(err_no)
                                )));
                            }
                        }
                        let rbuf0_ptr = self.imp.as_ref().unwrap().rbuf[0].as_ptr();
                        let bh = unsafe { &*(rbuf0_ptr as *const SlotHeader) };
                        let btok = unsafe {
                            std::slice::from_raw_parts(
                                rbuf0_ptr.add(size_of::<SlotHeader>()) as *const u32,
                                tail,
                            )
                        };
                        if bh.magic != K_BLOCK_MAGIC || bh.fingerprint != self.fp || btok != tail_ids {
                            self.stats.verify_misses += 1;
                            self.drop_slot(bs, false);
                            if (h_flags & K_CKPT_FLAG_DELTA) != 0 {
                                if ckpt_async_queued {
                                    let _ = unsafe { self.io.sync_all.unwrap()(self.io.ctx) };
                                }
                                self.drop_slot(cs, true);
                                return Err(PcacheError::Msg(
                                    "prefix cache: base block failed verification".into(),
                                ));
                            }
                            self.ck[cs as usize].state_only = 0;
                        } else {
                            self.stats.bytes_read += self.blk_slot;
                            for ri in 0..self.app.len() {
                                let (base_off, _base_row0, base_nrows) =
                                    region_span(&self.app, K_SAVED_RANKS, 0, b as u32, ri);
                                let nrows = (tail as u64) / (self.app[ri].ratio as u64);
                                if nrows == 0 {
                                    continue;
                                }
                                let base_row0 = (nfull as u64) * base_nrows;
                                for rk in 0..self.opt.ranks {
                                    let src_rk = if rk < K_SAVED_RANKS { rk as u64 } else { 0 };
                                    load_ckpt(
                                        &mut ckpt_async_queued,
                                        &self.app[ri],
                                        rk,
                                        base_row0,
                                        nrows,
                                        unsafe {
                                            rbuf0_ptr.add(
                                                (hdr as u64
                                                    + base_off
                                                    + src_rk * base_nrows * self.app[ri].row_bytes)
                                                    as usize,
                                            )
                                        },
                                        "prefix cache: the engine refused a restored delta partial block",
                                    )?;
                                }
                            }
                            self.stats.delta_ckpts_restored += 1;
                            restored_delta = true;
                        }
                    }
                }
            }
            if !restored_delta {
                let t0 = (nfull * b) as u32;
                let ckbuf_ptr = self.imp.as_ref().unwrap().ckbuf.as_ptr();
                for ri in 0..self.app.len() {
                    let (o, row0, nrows) =
                        region_span(&self.app, K_SAVED_RANKS, t0, t0 + tail as u32, ri);
                    if nrows == 0 {
                        continue;
                    }
                    for rk in 0..self.opt.ranks {
                        let src_rk = if rk < K_SAVED_RANKS { rk as u64 } else { 0 };
                        load_ckpt(
                            &mut ckpt_async_queued,
                            &self.app[ri],
                            rk,
                            row0,
                            nrows,
                            unsafe {
                                ckbuf_ptr.add(
                                    (off + o + src_rk * nrows * self.app[ri].row_bytes) as usize,
                                )
                            },
                            "prefix cache: the engine refused a restored partial block",
                        )?;
                    }
                }
            }
        }

        if ckpt_async_queued && !unsafe { self.io.sync_all.unwrap()(self.io.ctx) } {
            return Err(PcacheError::Msg(
                "prefix cache: async checkpoint restore sync failed".into(),
            ));
        }

        self.touch(cs, true);
        for &u in used.iter().rev() {
            if u != K_NO_SLOT {
                self.touch(u, false);
            }
        }
        self.stats.hits += 1;
        self.stats.tokens_restored += n_restore as u64;
        Ok(())
    }

    fn acquire_stage(&self) -> usize {
        let imp = self.imp.as_ref().unwrap();
        let bi = imp.free_stage_rx.recv().expect("stage pool closed");
        imp.shared.tracker.inc_in_flight();
        bi
    }

    fn release_stage(&self, bi: usize) {
        let imp = self.imp.as_ref().unwrap();
        imp.shared.tracker.dec_in_flight();
        let _ = imp.shared.free_stage_tx.send(bi);
    }

    fn enqueue_write(&self, ckpt: bool, slot: u32, buf_idx: usize) {
        let imp = self.imp.as_ref().unwrap();
        imp.shared.tracker.wait_slot_clear_and_mark(ckpt, slot);
        if let Some(ref tx) = imp.job_tx {
            let _ = tx.send(WriterJob {
                ckpt,
                slot,
                buf_idx,
            });
        }
    }

    fn commit_published_block(
        &mut self,
        blk_idx: usize,
        slot: u32,
        stage_idx: usize,
        b: usize,
        keys: &[[u8; 32]],
        ids: &[u32],
    ) {
        let blk_parent = if blk_idx > 0 { keys[blk_idx - 1] } else { K_ROOT };
        {
            let imp = self.imp.as_mut().unwrap();
            let sl = &mut self.blk[slot as usize];
            sl.key = keys[blk_idx];
            sl.parent = blk_parent;
            sl.n_tokens = b as u32;
            sl.pos = ((blk_idx + 1) * b) as u32;
            let bucket_idx =
                (u32::from_le_bytes(sl.key[..4].try_into().unwrap()) & imp.blk_mask) as usize;
            sl.hnext = imp.blk_bucket[bucket_idx];
            imp.blk_bucket[bucket_idx] = slot;
            let pb_idx = pp_bucket_idx(&sl.parent, sl.pos, imp.blk_pp_mask) as usize;
            imp.blk_pp_next[slot as usize] = imp.blk_pp_bucket[pb_idx];
            imp.blk_pp_bucket[pb_idx] = slot;
        }
        self.touch(slot, false);
        self.stats.blocks_written += 1;
        self.enqueue_write(false, slot, stage_idx);

        if self.opt.delta {
            let imp = self.imp.as_ref().unwrap();
            let pb = (u32::from_le_bytes(blk_parent[..4].try_into().unwrap()) & imp.ck_mask) as usize;
            let mut cs_idx = imp.ck_bucket[pb];
            while cs_idx != K_NO_SLOT {
                let cslot = &mut self.ck[cs_idx as usize];
                let next_idx = cslot.hnext;
                if cslot.used != 0
                    && cslot.parent == blk_parent
                    && cslot.pos > (blk_idx * b) as u32
                    && cslot.pos < ((blk_idx + 1) * b) as u32
                    && cslot.n_tokens > 0
                {
                    let probe = block_key(
                        self.fp,
                        Some(&blk_parent),
                        &ids[blk_idx * b..blk_idx * b + cslot.n_tokens as usize],
                    );
                    if probe == cslot.key {
                        cslot.state_only = 1;
                    }
                }
                cs_idx = next_idx;
            }
        }
    }

    /// Captures only `self.roll` (`Raw`, `Hist`, `IdxHist`) before decode mutates position `n_pre`.
    pub fn snapshot_roll(&self) -> Result<Option<DeferredRollSnapshot>, PcacheError> {
        if !self.ready {
            return Ok(None);
        }
        let (use_async_save, pool) = {
            let imp = self.imp.as_ref().unwrap();
            (imp.use_async_save, Arc::clone(&imp.roll_pool))
        };
        let need_len = self.roll_payload as usize;
        let rb = {
            let mut slot = pool.lock();
            slot.take().filter(|b| b.len == need_len)
        }
        .or_else(|| RollBuf::new_uninit(need_len))
        .ok_or_else(|| PcacheError::Msg("prefix cache: cannot allocate roll snapshot buffer".into()))?;
        let mut snap = DeferredRollSnapshot {
            buf: Some(rb),
            pool: Arc::downgrade(&pool),
            roll_payload: self.roll_payload,
            fp: self.fp,
        };
        let dst_base = snap.buf.as_mut().unwrap().as_mut_ptr();
        let mut off = 0usize;
        let mut queued = false;
        for r in &self.roll {
            let bytes = (r.rows * r.row_bytes) as usize;
            for rk in 0..K_SAVED_RANKS {
                let dst_ptr = unsafe { dst_base.add(off + (rk as usize) * bytes) };
                let ok = unsafe {
                    if use_async_save {
                        self.io.save_async.unwrap()(
                            self.io.ctx,
                            r.part,
                            r.layer,
                            rk,
                            0,
                            r.rows,
                            dst_ptr as *mut c_void,
                        )
                    } else {
                        self.io.save.unwrap()(
                            self.io.ctx,
                            r.part,
                            r.layer,
                            rk,
                            0,
                            r.rows,
                            dst_ptr as *mut c_void,
                        )
                    }
                };
                if !ok {
                    if queued {
                        let _ = unsafe { self.io.sync_all.unwrap()(self.io.ctx) };
                    }
                    return Err(PcacheError::Msg(
                        "prefix cache: the engine refused to hand over a ring".into(),
                    ));
                }
                if use_async_save {
                    queued = true;
                }
            }
            off += (K_SAVED_RANKS as usize) * bytes;
        }
        debug_assert_eq!(off, need_len);
        if queued && !unsafe { self.io.sync_all.unwrap()(self.io.ctx) } {
            return Err(PcacheError::Msg(
                "prefix cache: async roll snapshot sync failed".into(),
            ));
        }
        Ok(Some(snap))
    }

    /// Commits a deferred `ids[..n_pre]` publish using a pre-decode `DeferredRollSnapshot` for `self.roll`
    /// and reading only any uncached `self.app` blocks/tail from device.
    pub fn commit_deferred(
        &mut self,
        snap: DeferredRollSnapshot,
        ids: &[u32],
    ) -> Result<(), PcacheError> {
        if !self.ready || ids.is_empty() {
            return Ok(());
        }
        if snap.fp != self.fp
            || snap.roll_payload != self.roll_payload
            || snap.buf.as_ref().is_none_or(|rb| rb.len as u64 != self.roll_payload)
        {
            return Err(PcacheError::Msg(
                "prefix cache: deferred roll snapshot does not match active cache layout".into(),
            ));
        }
        self.publish_impl(ids, Some(&snap))
    }

    pub fn publish(&mut self, ids: &[u32]) -> Result<(), PcacheError> {
        self.publish_impl(ids, None)
    }

    fn publish_impl(
        &mut self,
        ids: &[u32],
        roll_snap: Option<&DeferredRollSnapshot>,
    ) -> Result<(), PcacheError> {
        if !self.ready || ids.is_empty() {
            return Ok(());
        }
        let b = self.opt.block_tokens as usize;
        let n = ids.len();
        let nfull = n / b;
        let tail = n % b;
        let keys = self.chain(ids);
        let hdr = round_up(
            size_of::<SlotHeader>() as u64 + (b as u64) * (size_of::<u32>() as u64),
            K_ALIGN,
        ) as usize;

        struct PendingBlock {
            blk_idx: usize,
            slot: u32,
            stage_idx: usize,
        }

        let (use_async_save, stage_count) = {
            let imp = self.imp.as_ref().unwrap();
            (imp.use_async_save, imp.shared.stage.len())
        };
        let queue_depth = stage_count.clamp(1, self.blk.len().max(1));
        let flush_batch = (queue_depth / 2).max(1);
        let mut pending: Vec<PendingBlock> = Vec::with_capacity(flush_batch);
        let mut async_in_batch = false;
        let mut queued = 0usize;

        let flush_pending = |cache: &mut Self,
                             pending: &mut Vec<PendingBlock>,
                             async_in_batch: &mut bool|
         -> Result<(), PcacheError> {
            if pending.is_empty() {
                *async_in_batch = false;
                return Ok(());
            }
            if *async_in_batch && !unsafe { cache.io.sync_all.unwrap()(cache.io.ctx) } {
                *async_in_batch = false;
                for pb in pending.drain(..) {
                    cache.drop_slot(pb.slot, false);
                    cache.release_stage(pb.stage_idx);
                }
                return Err(PcacheError::Msg(
                    "prefix cache: async block save sync failed".into(),
                ));
            }
            *async_in_batch = false;
            for pb in pending.drain(..) {
                cache.commit_published_block(pb.blk_idx, pb.slot, pb.stage_idx, b, &keys, ids);
            }
            Ok(())
        };

        for i in 0..nfull {
            if self.find(&keys[i]).is_some() {
                continue;
            }
            let Some(s) = self.claim(false) else {
                break;
            };
            // Move claimed slot to LRU tail so up to `queue_depth` concurrent staged blocks get distinct slots.
            self.touch(s, false);
            let bi = self.acquire_stage();
            let buf_ptr = self.imp.as_ref().unwrap().shared.stage[bi].ptr;
            unsafe {
                let h = &mut *(buf_ptr as *mut SlotHeader);
                *h = SlotHeader {
                    magic: K_BLOCK_MAGIC,
                    n_tokens: b as u32,
                    fingerprint: self.fp,
                    payload_bytes: self.blk_payload,
                    pos: ((i + 1) * b) as u32,
                    flags: 0,
                    key: keys[i],
                    parent: [0u8; 32],
                };
                std::ptr::copy_nonoverlapping(
                    ids[i * b..].as_ptr(),
                    buf_ptr.add(size_of::<SlotHeader>()) as *mut u32,
                    b,
                );
            }

            for ri in 0..self.app.len() {
                let (off, row0, nrows) =
                    region_span(&self.app, K_SAVED_RANKS, (i * b) as u32, ((i + 1) * b) as u32, ri);
                for rk in 0..K_SAVED_RANKS {
                    let dst_ptr = unsafe {
                        buf_ptr.add(hdr + off as usize + (rk as u64 * nrows * self.app[ri].row_bytes) as usize)
                    };
                    let ok = unsafe {
                        if use_async_save {
                            self.io.save_async.unwrap()(
                                self.io.ctx,
                                self.app[ri].part,
                                self.app[ri].layer,
                                rk,
                                row0,
                                nrows,
                                dst_ptr as *mut c_void,
                            )
                        } else {
                            self.io.save.unwrap()(
                                self.io.ctx,
                                self.app[ri].part,
                                self.app[ri].layer,
                                rk,
                                row0,
                                nrows,
                                dst_ptr as *mut c_void,
                            )
                        }
                    };
                    if !ok {
                        if async_in_batch || use_async_save {
                            let _ = unsafe { self.io.sync_all.unwrap()(self.io.ctx) };
                        }
                        self.drop_slot(s, false);
                        self.release_stage(bi);
                        for pb in pending.drain(..) {
                            self.drop_slot(pb.slot, false);
                            self.release_stage(pb.stage_idx);
                        }
                        return Err(PcacheError::Msg(
                            "prefix cache: the engine refused to hand over a block".into(),
                        ));
                    }
                    if use_async_save {
                        async_in_batch = true;
                    }
                }
            }

            if use_async_save {
                pending.push(PendingBlock {
                    blk_idx: i,
                    slot: s,
                    stage_idx: bi,
                });
                queued += 1;
                if queued % flush_batch == 0 {
                    flush_pending(self, &mut pending, &mut async_in_batch)?;
                }
            } else {
                self.commit_published_block(i, s, bi, b, &keys, ids);
            }
        }
        flush_pending(self, &mut pending, &mut async_in_batch)?;

        for i in (0..nfull).rev() {
            if let Some(s) = self.find(&keys[i]) {
                self.touch(s, false);
            }
        }

        let parent = if nfull > 0 { keys[nfull - 1] } else { K_ROOT };
        let Some(cs) = self.claim(true) else {
            return Ok(());
        };
        let mut is_delta = false;
        if self.opt.delta && tail > 0 {
            let tail_ids = &ids[nfull * b..nfull * b + tail];
            if self
                .find_base_block(&parent, ((nfull + 1) * b) as u32, tail_ids)
                .is_some()
            {
                is_delta = true;
            }
        }

        let bi = self.acquire_stage();
        let (use_async_save, buf_ptr) = {
            let imp = self.imp.as_ref().unwrap();
            (imp.use_async_save, imp.shared.stage[bi].ptr)
        };
        let ck_key = block_key(self.fp, Some(&parent), &ids[nfull * b..nfull * b + tail]);
        unsafe {
            let h = &mut *(buf_ptr as *mut SlotHeader);
            *h = SlotHeader {
                magic: K_CKPT_MAGIC,
                n_tokens: tail as u32,
                fingerprint: self.fp,
                payload_bytes: if is_delta { self.roll_payload } else { self.ck_payload },
                pos: n as u32,
                flags: if is_delta { K_CKPT_FLAG_DELTA } else { 0 },
                key: ck_key,
                parent,
            };
            if tail > 0 {
                std::ptr::copy_nonoverlapping(
                    ids[nfull * b..].as_ptr(),
                    buf_ptr.add(size_of::<SlotHeader>()) as *mut u32,
                    tail,
                );
            }
        }

        let mut ck_async_queued = false;
        let save_ckpt = |queued: &mut bool,
                         r: &KvRegion,
                         rk: u32,
                         row0: u64,
                         nrows: u64,
                         dst_ptr: *mut u8,
                         err_msg: &str|
         -> Result<(), PcacheError> {
            let ok = unsafe {
                if use_async_save {
                    self.io.save_async.unwrap()(
                        self.io.ctx,
                        r.part,
                        r.layer,
                        rk,
                        row0,
                        nrows,
                        dst_ptr as *mut c_void,
                    )
                } else {
                    self.io.save.unwrap()(
                        self.io.ctx,
                        r.part,
                        r.layer,
                        rk,
                        row0,
                        nrows,
                        dst_ptr as *mut c_void,
                    )
                }
            };
            if !ok {
                if *queued {
                    let _ = unsafe { self.io.sync_all.unwrap()(self.io.ctx) };
                }
                self.release_stage(bi);
                return Err(PcacheError::Msg(err_msg.into()));
            }
            if use_async_save {
                *queued = true;
            }
            Ok(())
        };

        let mut off = hdr as u64;
        if let Some(snap) = roll_snap {
            let rb = snap.buf.as_ref().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(rb.as_ptr(), buf_ptr.add(off as usize), rb.len);
            }
            off += snap.roll_payload;
        } else {
            for r in &self.roll {
                for rk in 0..K_SAVED_RANKS {
                    save_ckpt(
                        &mut ck_async_queued,
                        r,
                        rk,
                        0,
                        r.rows,
                        unsafe { buf_ptr.add((off + (rk as u64) * r.rows * r.row_bytes) as usize) },
                        "prefix cache: the engine refused to hand over a ring",
                    )?;
                }
                off += (K_SAVED_RANKS as u64) * r.rows * r.row_bytes;
            }
        }
        if !is_delta && tail > 0 {
            let t0 = (nfull * b) as u32;
            for ri in 0..self.app.len() {
                let (o, row0, nrows) =
                    region_span(&self.app, K_SAVED_RANKS, t0, t0 + tail as u32, ri);
                if nrows == 0 {
                    continue;
                }
                for rk in 0..K_SAVED_RANKS {
                    save_ckpt(
                        &mut ck_async_queued,
                        &self.app[ri],
                        rk,
                        row0,
                        nrows,
                        unsafe {
                            buf_ptr.add(
                                (off + o + (rk as u64) * nrows * self.app[ri].row_bytes) as usize,
                            )
                        },
                        "prefix cache: the engine refused to hand over a partial block",
                    )?;
                }
            }
        }
        if ck_async_queued && !unsafe { self.io.sync_all.unwrap()(self.io.ctx) } {
            self.release_stage(bi);
            return Err(PcacheError::Msg(
                "prefix cache: async checkpoint save sync failed".into(),
            ));
        }

        {
            let imp = self.imp.as_mut().unwrap();
            let sl = &mut self.ck[cs as usize];
            sl.key = ck_key;
            sl.parent = parent;
            sl.n_tokens = tail as u32;
            sl.pos = n as u32;
            sl.state_only = if is_delta { 1 } else { 0 };
            let b_idx = (u32::from_le_bytes(sl.parent[..4].try_into().unwrap()) & imp.ck_mask) as usize;
            sl.hnext = imp.ck_bucket[b_idx];
            imp.ck_bucket[b_idx] = cs;
        }
        self.touch(cs, true);
        self.stats.ckpts_written += 1;
        if is_delta {
            self.stats.delta_ckpts_written += 1;
        }
        self.enqueue_write(true, cs, bi);
        Ok(())
    }

    pub fn drain(&self) {
        if let Some(imp) = &self.imp {
            imp.shared.tracker.drain();
        }
    }

    fn has_populated_entries(&self) -> bool {
        self.blk.iter().any(|s| s.used != 0) || self.ck.iter().any(|s| s.used != 0)
    }

    fn save_index_with(&self, imp: &ImplState) -> bool {
        self.save_index_impl(imp, true)
    }

    fn save_index_impl(&self, imp: &ImplState, rotate_bak: bool) -> bool {
        let p = Path::new(&self.opt.dir).join("index.bin");
        let bak = Path::new(&self.opt.dir).join("index.bin.bak");
        let tmp = Path::new(&self.opt.dir).join("index.bin.tmp");

        if !self.has_populated_entries() {
            if let Ok(meta) = std::fs::metadata(&p) {
                if meta.len() > size_of::<IndexHeader>() as u64 {
                    eprintln!(
                        "prefix cache: skipping empty index.bin save (preserving existing {} byte index)",
                        meta.len()
                    );
                    return true;
                }
            }
        }

        let c_p = CString::new(p.as_os_str().as_bytes()).unwrap();
        let c_tmp = CString::new(tmp.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            libc::open(
                c_tmp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
                0o644,
            )
        };
        if fd < 0 {
            return false;
        }
        let hd = IndexHeader {
            magic: K_INDEX_MAGIC,
            block_tokens: self.opt.block_tokens,
            n_blk: self.blk.len() as u32,
            n_ck: self.ck.len() as u32,
            fp: self.fp,
            blk_slot: self.blk_slot,
            ck_slot: self.ck_slot,
            blk_head: imp.blk_head,
            blk_tail: imp.blk_tail,
            ck_head: imp.ck_head,
            ck_tail: imp.ck_tail,
        };
        let hd_bytes = unsafe {
            std::slice::from_raw_parts(&hd as *const IndexHeader as *const u8, size_of::<IndexHeader>())
        };
        let blk_bytes = unsafe {
            std::slice::from_raw_parts(
                self.blk.as_ptr() as *const u8,
                std::mem::size_of_val(self.blk.as_slice()),
            )
        };
        let ck_bytes = unsafe {
            std::slice::from_raw_parts(
                self.ck.as_ptr() as *const u8,
                std::mem::size_of_val(self.ck.as_slice()),
            )
        };
        let mut ok = writev_all(fd, [hd_bytes, blk_bytes, ck_bytes]);
        if ok && unsafe { libc::fsync(fd) } != 0 {
            ok = false;
        }
        if unsafe { libc::close(fd) } != 0 {
            ok = false;
        }
        if !ok {
            unsafe { libc::unlink(c_tmp.as_ptr()) };
            return false;
        }
        if rotate_bak
            && std::fs::metadata(&p).is_ok_and(|m| m.len() >= size_of::<IndexHeader>() as u64)
        {
            let c_bak = CString::new(bak.as_os_str().as_bytes()).unwrap();
            unsafe { libc::unlink(c_bak.as_ptr()) };
            let rc = unsafe { libc::link(c_p.as_ptr(), c_bak.as_ptr()) };
            if rc != 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EXDEV || err == libc::EPERM {
                    if let Err(e) = std::fs::copy(&p, &bak) {
                        eprintln!("prefix cache: backup copy to index.bin.bak failed: {e}");
                    }
                }
            }
        }
        if unsafe { libc::rename(c_tmp.as_ptr(), c_p.as_ptr()) } != 0 {
            unsafe { libc::unlink(c_tmp.as_ptr()) };
            return false;
        }
        if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            if let Ok(c_dir) = CString::new(dir.as_os_str().as_bytes()) {
                let dfd =
                    unsafe { libc::open(c_dir.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY) };
                if dfd >= 0 {
                    unsafe {
                        let _ = libc::fsync(dfd);
                        let _ = libc::close(dfd);
                    }
                }
            }
        }
        true
    }

    fn load_index(&mut self) -> bool {
        let p = Path::new(&self.opt.dir).join("index.bin");
        if self.load_index_from(&p) {
            return true;
        }
        let bak = Path::new(&self.opt.dir).join("index.bin.bak");
        if self.load_index_from(&bak) {
            eprintln!("prefix cache: primary index.bin missing/corrupt; recovered from index.bin.bak\n");
            if let Some(imp) = self.imp.as_ref() {
                let _ = self.save_index_impl(imp, false);
            }
            return true;
        }
        false
    }

    fn load_index_from(&mut self, path: &Path) -> bool {
        let c_p = CString::new(path.as_os_str().as_bytes()).unwrap();
        let fd = unsafe { libc::open(c_p.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            return false;
        }
        let mut hd = IndexHeader::default();
        let hd_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                &mut hd as *mut IndexHeader as *mut u8,
                size_of::<IndexHeader>(),
            )
        };
        let mut read_hd = 0usize;
        while read_hd < hd_bytes.len() {
            let r = unsafe {
                libc::read(
                    fd,
                    hd_bytes.as_mut_ptr().add(read_hd) as *mut c_void,
                    hd_bytes.len() - read_hd,
                )
            };
            if r < 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EINTR {
                    continue;
                }
                unsafe { libc::close(fd) };
                return false;
            }
            if r == 0 {
                unsafe { libc::close(fd) };
                return false;
            }
            read_hd += r as usize;
        }

        let n_blk = self.blk.len() as u32;
        let n_ck = self.ck.len() as u32;
        let valid_ptr = |idx: u32, len: u32| idx == K_NO_SLOT || idx < len;
        if hd.magic != K_INDEX_MAGIC
            || hd.fp != self.fp
            || hd.block_tokens != self.opt.block_tokens
            || hd.n_blk != n_blk
            || hd.n_ck != n_ck
            || hd.blk_slot != self.blk_slot
            || hd.ck_slot != self.ck_slot
            || !valid_ptr(hd.blk_head, n_blk)
            || !valid_ptr(hd.blk_tail, n_blk)
            || !valid_ptr(hd.ck_head, n_ck)
            || !valid_ptr(hd.ck_tail, n_ck)
        {
            unsafe { libc::close(fd) };
            return false;
        }

        let mut tmp_blk = vec![Slot::default(); self.blk.len()];
        let mut tmp_ck = vec![Slot::default(); self.ck.len()];
        let blk_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                tmp_blk.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(tmp_blk.as_slice()),
            )
        };
        let ck_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                tmp_ck.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(tmp_ck.as_slice()),
            )
        };
        let ok = readv_exact(fd, [blk_bytes, ck_bytes]);
        unsafe { libc::close(fd) };
        if !ok {
            return false;
        }

        self.blk = tmp_blk;
        self.ck = tmp_ck;

        let imp = self.imp.as_mut().unwrap();
        imp.blk_head = hd.blk_head;
        imp.blk_tail = hd.blk_tail;
        imp.ck_head = hd.ck_head;
        imp.ck_tail = hd.ck_tail;

        imp.blk_bucket.fill(K_NO_SLOT);
        imp.ck_bucket.fill(K_NO_SLOT);
        imp.blk_pp_bucket.fill(K_NO_SLOT);
        imp.blk_pp_next.fill(K_NO_SLOT);

        for (i, sl) in self.blk.iter_mut().enumerate() {
            let iu = i as u32;
            sl.hnext = K_NO_SLOT;
            if sl.used == 0 {
                continue;
            }
            let b = (u32::from_le_bytes(sl.key[..4].try_into().unwrap()) & imp.blk_mask) as usize;
            sl.hnext = imp.blk_bucket[b];
            imp.blk_bucket[b] = iu;
            let pb = pp_bucket_idx(&sl.parent, sl.pos, imp.blk_pp_mask) as usize;
            imp.blk_pp_next[i] = imp.blk_pp_bucket[pb];
            imp.blk_pp_bucket[pb] = iu;
        }
        for (i, sl) in self.ck.iter_mut().enumerate() {
            let iu = i as u32;
            sl.hnext = K_NO_SLOT;
            if sl.used == 0 {
                continue;
            }
            let b =
                (u32::from_le_bytes(sl.parent[..4].try_into().unwrap()) & imp.ck_mask) as usize;
            sl.hnext = imp.ck_bucket[b];
            imp.ck_bucket[b] = iu;
        }
        true
    }
}

fn writer_loop(shared: Arc<WriterShared>, rx: Receiver<WriterJob>) {
    while let Ok(j) = rx.recv() {
        let slot_bytes = if j.ckpt {
            shared.ck_slot
        } else {
            shared.blk_slot
        };
        let fd = if j.ckpt { shared.ck_fd } else { shared.blk_fd };
        let src = shared.stage[j.buf_idx].ptr;
        let base = (j.slot as u64) * slot_bytes;
        let hdr_p = unsafe { &*(src as *const SlotHeader) };
        let hbytes = shared.hdr_bytes;
        let write_bytes = if j.ckpt {
            slot_bytes.min(hbytes + round_up(hdr_p.payload_bytes, K_ALIGN))
        } else {
            slot_bytes
        };

        let mut done = match write_exact_pwrite(
            fd,
            unsafe { src.add(hbytes as usize) },
            write_bytes - hbytes,
            base + hbytes,
        ) {
            Ok(n) => n,
            Err(err_no) => {
                eprintln!(
                    "prefix cache: write failed at slot {}+{}: {}",
                    j.slot,
                    hbytes,
                    std::io::Error::from_raw_os_error(err_no)
                );
                0
            }
        };
        if done == write_bytes - hbytes {
            match write_exact_pwrite(fd, src, hbytes, base) {
                Ok(n) => done += n,
                Err(err_no) => {
                    eprintln!(
                        "prefix cache: header write failed at slot {}: {}",
                        j.slot,
                        std::io::Error::from_raw_os_error(err_no)
                    );
                }
            }
        }
        shared.bytes_written.fetch_add(done, Ordering::Relaxed);
        shared.tracker.finish_slot(j.ckpt, j.slot);
        let _ = shared.free_stage_tx.send(j.buf_idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SimCtx {
        ring: Vec<u8>,
        app: Vec<u8>,
        ring_row_bytes: u64,
        app_row_bytes: u64,
    }

    unsafe extern "C" fn sim_save(
        ctx: *mut c_void,
        part: u8,
        _layer: u32,
        _rank: u32,
        row0: u64,
        nrows: u64,
        dst: *mut c_void,
    ) -> bool {
        let c = &*(ctx as *const SimCtx);
        if part == 0 {
            if row0 + nrows > 1 {
                return false;
            }
            let off = (row0 * c.ring_row_bytes) as usize;
            let len = (nrows * c.ring_row_bytes) as usize;
            std::ptr::copy_nonoverlapping(c.ring.as_ptr().add(off), dst as *mut u8, len);
        } else {
            let end = ((row0 + nrows) * c.app_row_bytes) as usize;
            if end > c.app.len() {
                return false;
            }
            let off = (row0 * c.app_row_bytes) as usize;
            let len = (nrows * c.app_row_bytes) as usize;
            std::ptr::copy_nonoverlapping(c.app.as_ptr().add(off), dst as *mut u8, len);
        }
        true
    }

    unsafe extern "C" fn sim_load(
        ctx: *mut c_void,
        part: u8,
        _layer: u32,
        _rank: u32,
        row0: u64,
        nrows: u64,
        src: *const c_void,
    ) -> bool {
        let c = &mut *(ctx as *mut SimCtx);
        if part == 0 {
            if row0 + nrows > 1 {
                return false;
            }
            let off = (row0 * c.ring_row_bytes) as usize;
            let len = (nrows * c.ring_row_bytes) as usize;
            std::ptr::copy_nonoverlapping(src as *const u8, c.ring.as_mut_ptr().add(off), len);
        } else {
            let end = ((row0 + nrows) * c.app_row_bytes) as usize;
            if end > c.app.len() {
                return false;
            }
            let off = (row0 * c.app_row_bytes) as usize;
            let len = (nrows * c.app_row_bytes) as usize;
            std::ptr::copy_nonoverlapping(src as *const u8, c.app.as_mut_ptr().add(off), len);
        }
        true
    }

    #[test]
    fn delta_and_persistence_and_multiwriter_roundtrip() {
        let dir = std::env::temp_dir().join(format!("aff_pcache_rust_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sim = Box::new(SimCtx {
            ring: vec![0x5Au8; 4096],
            app: (0..1024 * 1024)
                .map(|i| ((i * 31 + 7) & 0xFF) as u8)
                .collect(),
            ring_row_bytes: 4096,
            app_row_bytes: 1024,
        });
        let regions = [
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 1024,
                rows: 1024,
                ratio: 1,
            },
        ];
        let io = KvIo {
            save: Some(sim_save),
            load: Some(sim_load),
            ctx: &mut *sim as *mut SimCtx as *mut c_void,
            ..KvIo::default()
        };
        let opt = PrefixCacheOptions {
            dir: dir.to_string_lossy().into_owned(),
            budget_bytes: 128 << 20,
            block_tokens: 64,
            persistent: true,
            queue_depth: 4,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let fp = 0x733d_e762_fee5_43e6u64;
        let mut cache = PrefixCache::new();
        cache.open(opt.clone(), &regions, io, fp).unwrap();
        assert!(cache.ready());

        let ids: Vec<u32> = (0..512).map(|i| 1000 + i * 3).collect();
        cache.publish(&ids[..74]).unwrap();
        cache.drain();
        assert_eq!(cache.stats().blocks_written, 1);
        assert_eq!(cache.stats().ckpts_written, 1);
        assert_eq!(cache.stats().delta_ckpts_written, 0);

        sim.ring.fill(0);
        sim.app.fill(0);
        let mut matched = 0;
        assert_eq!(cache.lookup(&ids[..74], Some(&mut matched)), 74);
        assert_eq!(matched, 1);
        cache.restore(&ids[..74], 74).unwrap();
        assert!(sim.ring.iter().all(|&b| b == 0x5A));
        for i in 0..74 * 1024 {
            assert_eq!(sim.app[i], ((i * 31 + 7) & 0xFF) as u8);
        }

        // Publish multi-block batch concurrently across 4 writers.
        for (i, b) in sim.app.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        cache.publish(&ids[..512]).unwrap();
        cache.drain();
        assert_eq!(cache.stats().blocks_written, 8);

        // Publish delta checkpoint at 84 (base block 1 exists).
        cache.publish(&ids[..84]).unwrap();
        cache.drain();
        assert_eq!(cache.stats().delta_ckpts_written, 1);

        sim.ring.fill(0);
        sim.app.fill(0);
        cache.restore(&ids[..84], 84).unwrap();
        assert_eq!(cache.stats().delta_ckpts_restored, 1);
        for i in 0..84 * 1024 {
            assert_eq!(sim.app[i], ((i * 31 + 7) & 0xFF) as u8);
        }

        cache.close();
        assert!(dir.join("index.bin").exists());
        assert!(!dir.join("index.bin.tmp").exists());

        let mut cache2 = PrefixCache::new();
        cache2.open(opt, &regions, io, fp).unwrap();
        sim.ring.fill(0);
        sim.app.fill(0);
        assert_eq!(cache2.lookup(&ids[..512], None), 512);
        cache2.restore(&ids[..512], 512).unwrap();
        for i in 0..512 * 1024 {
            assert_eq!(sim.app[i], ((i * 31 + 7) & 0xFF) as u8);
        }
        cache2.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipelined_publish_matches_sync_blocks_and_roundtrips() {
        struct AsyncSimCtx {
            base: SimCtx,
            pending_saves: Vec<(usize, *mut u8, usize)>,
            sync_calls: usize,
            sync_batch_sizes: Vec<usize>,
        }

        unsafe extern "C" fn sim_save_async(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            dst: *mut c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut AsyncSimCtx);
            if part == 0 {
                if row0 + nrows > 1 {
                    return false;
                }
                let off = (row0 * c.base.ring_row_bytes) as usize;
                let len = (nrows * c.base.ring_row_bytes) as usize;
                c.pending_saves.push((usize::MAX, dst as *mut u8, len));
                let _ = off;
            } else {
                let end = ((row0 + nrows) * c.base.app_row_bytes) as usize;
                if end > c.base.app.len() {
                    return false;
                }
                let off = (row0 * c.base.app_row_bytes) as usize;
                let len = (nrows * c.base.app_row_bytes) as usize;
                c.pending_saves.push((off, dst as *mut u8, len));
            }
            true
        }

        unsafe extern "C" fn sim_load_async(
            ctx: *mut c_void,
            part: u8,
            layer: u32,
            rank: u32,
            row0: u64,
            nrows: u64,
            src: *const c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut AsyncSimCtx);
            sim_load(&mut c.base as *mut SimCtx as *mut c_void, part, layer, rank, row0, nrows, src)
        }

        unsafe extern "C" fn sim_sync_all(ctx: *mut c_void) -> bool {
            let c = &mut *(ctx as *mut AsyncSimCtx);
            c.sync_calls += 1;
            c.sync_batch_sizes.push(c.pending_saves.len());
            for (off, dst, len) in c.pending_saves.drain(..) {
                if off == usize::MAX {
                    std::ptr::copy_nonoverlapping(c.base.ring.as_ptr(), dst, len);
                } else {
                    std::ptr::copy_nonoverlapping(c.base.app.as_ptr().add(off), dst, len);
                }
            }
            true
        }

        let dir_sync = std::env::temp_dir().join(format!("aff_pcache_sync_{}", std::process::id()));
        let dir_pipe = std::env::temp_dir().join(format!("aff_pcache_pipe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_sync);
        let _ = std::fs::remove_dir_all(&dir_pipe);

        let app_data: Vec<u8> = (0..1024 * 1024)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let mut sim_sync = Box::new(SimCtx {
            ring: vec![0x5Au8; 4096],
            app: app_data.clone(),
            ring_row_bytes: 4096,
            app_row_bytes: 1024,
        });
        let mut sim_pipe = Box::new(AsyncSimCtx {
            base: SimCtx {
                ring: vec![0x5Au8; 4096],
                app: app_data,
                ring_row_bytes: 4096,
                app_row_bytes: 1024,
            },
            pending_saves: Vec::new(),
            sync_calls: 0,
            sync_batch_sizes: Vec::new(),
        });

        let regions = [
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 1024,
                rows: 1024,
                ratio: 1,
            },
        ];
        let fp = 0x733d_e762_fee5_43e6u64;
        let ids: Vec<u32> = (0..588).map(|i| 1000 + i * 3).collect(); // 9 * 64 + 12 tail

        let mut cache_sync = PrefixCache::new();
        let opt_sync = PrefixCacheOptions {
            dir: dir_sync.to_string_lossy().into_owned(),
            budget_bytes: 128 << 20,
            block_tokens: 64,
            persistent: true,
            queue_depth: 4,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let io_sync = KvIo {
            save: Some(sim_save),
            load: Some(sim_load),
            ctx: &mut *sim_sync as *mut SimCtx as *mut c_void,
            ..KvIo::default()
        };
        cache_sync.open(opt_sync, &regions, io_sync, fp).unwrap();
        cache_sync.publish(&ids).unwrap();
        cache_sync.drain();
        assert_eq!(cache_sync.stats().blocks_written, 9);
        cache_sync.close();

        let mut cache_pipe = PrefixCache::new();
        let opt_pipe = PrefixCacheOptions {
            dir: dir_pipe.to_string_lossy().into_owned(),
            budget_bytes: 128 << 20,
            block_tokens: 64,
            persistent: true,
            queue_depth: 4,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let io_pipe = KvIo {
            save: Some(sim_save),
            load: Some(sim_load),
            save_async: Some(sim_save_async),
            load_async: Some(sim_load_async),
            sync_all: Some(sim_sync_all),
            ctx: &mut *sim_pipe as *mut AsyncSimCtx as *mut c_void,
            ..KvIo::default()
        };
        cache_pipe.open(opt_pipe.clone(), &regions, io_pipe, fp).unwrap();
        cache_pipe.publish(&ids).unwrap();
        cache_pipe.drain();
        assert_eq!(cache_pipe.stats().blocks_written, 9);
        // 9 full blocks flushed every (queue_depth / 2).max(1) = 2 blocks:
        // 4 batches of 2 + 1 remainder block + 1 checkpoint sync = 6 sync_all calls.
        assert_eq!(sim_pipe.sync_calls, 6);
        assert_eq!(sim_pipe.sync_batch_sizes, vec![2, 2, 2, 2, 1, 2]);
        assert!(sim_pipe.pending_saves.is_empty());
        cache_pipe.close();

        // Verify identical blocks.bin bytes & index.bin fingerprint/mode 0o644.
        let blk_sync_bytes = std::fs::read(dir_sync.join("blocks.bin")).unwrap();
        let blk_pipe_bytes = std::fs::read(dir_pipe.join("blocks.bin")).unwrap();
        assert_eq!(blk_sync_bytes, blk_pipe_bytes);

        {
            use std::os::unix::fs::PermissionsExt;
            let idx_mode = std::fs::metadata(dir_pipe.join("index.bin"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(idx_mode, 0o644);
        }

        let idx_bytes = std::fs::read(dir_pipe.join("index.bin")).unwrap();
        let idx_hdr = unsafe { &*(idx_bytes.as_ptr() as *const IndexHeader) };
        assert_eq!(idx_hdr.magic, K_INDEX_MAGIC);
        // Effective fingerprint derives from fp=0x733de762fee543e6; verify identical header fp across both runs.
        let idx_sync_bytes = std::fs::read(dir_sync.join("index.bin")).unwrap();
        let idx_sync_hdr = unsafe { &*(idx_sync_bytes.as_ptr() as *const IndexHeader) };
        assert_eq!(idx_hdr.fp, idx_sync_hdr.fp);
        let expected_fp = fp
            .wrapping_mul(1099511628211u64)
            .wrapping_sub(0)
            ^ cache_pipe.blk_payload;
        let expected_fp = expected_fp.wrapping_mul(1099511628211u64) ^ cache_pipe.ck_payload;
        assert_eq!(idx_hdr.fp, expected_fp);

        // Round-trip restore from reopened pipelined cache.
        let mut cache_reopen = PrefixCache::new();
        cache_reopen.open(opt_pipe, &regions, io_pipe, fp).unwrap();
        sim_pipe.base.ring.fill(0);
        sim_pipe.base.app.fill(0);
        assert_eq!(cache_reopen.lookup(&ids, None), ids.len() as u32);
        cache_reopen.restore(&ids, ids.len() as u32).unwrap();
        assert!(sim_pipe.base.ring.iter().all(|&b| b == 0x5A));
        for i in 0..ids.len() * 1024 {
            assert_eq!(sim_pipe.base.app[i], ((i * 31 + 7) & 0xFF) as u8);
        }
        cache_reopen.close();

        let _ = std::fs::remove_dir_all(&dir_sync);
        let _ = std::fs::remove_dir_all(&dir_pipe);
    }

    #[test]
    fn multiturn_prefill_checkpoint_aligned_and_unaligned_restore_hit() {
        let dir = std::env::temp_dir().join(format!("aff_pcache_mt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sim = Box::new(SimCtx {
            ring: vec![0x3Cu8; 4096],
            app: (0..1024 * 1024)
                .map(|i| ((i * 19 + 5) & 0xFF) as u8)
                .collect(),
            ring_row_bytes: 4096,
            app_row_bytes: 1024,
        });
        let regions = [
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 1024,
                rows: 1024,
                ratio: 1,
            },
        ];
        let io = KvIo {
            save: Some(sim_save),
            load: Some(sim_load),
            ctx: &mut *sim as *mut SimCtx as *mut c_void,
            ..KvIo::default()
        };
        let opt = PrefixCacheOptions {
            dir: dir.to_string_lossy().into_owned(),
            budget_bytes: 128 << 20,
            block_tokens: 64,
            persistent: false,
            queue_depth: 4,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let fp = 0x51a0_0001_2345_6789u64;
        let mut cache = PrefixCache::new();
        cache.open(opt, &regions, io, fp).unwrap();

        // Turn 1 (block_tokens-aligned n_pre = 128): prefill checkpoint publishes at n_pre.
        let ids_aligned: Vec<u32> = (0..192).map(|i| 500 + i).collect();
        cache.publish(&ids_aligned[..128]).unwrap();
        cache.drain();
        let mut matched = 0u32;
        assert_eq!(cache.lookup(&ids_aligned[..192], Some(&mut matched)), 128);
        assert_eq!(matched, 2);
        sim.ring.fill(0);
        sim.app.fill(0);
        cache.restore(&ids_aligned[..192], 128).unwrap();
        assert!(sim.ring.iter().all(|&b| b == 0x3C));
        for i in 0..128 * 1024 {
            assert_eq!(sim.app[i], ((i * 19 + 5) & 0xFF) as u8);
        }

        // Turn 1 (non-aligned n_pre = 100 = 64 + 36 tail): prefill checkpoint publishes at n_pre.
        let ids_unaligned: Vec<u32> = (0..160).map(|i| 9000 + i).collect();
        for (i, b) in sim.app.iter_mut().enumerate() {
            *b = ((i * 19 + 5) & 0xFF) as u8;
        }
        cache.publish(&ids_unaligned[..100]).unwrap();
        cache.drain();

        // Turn 2 extending Turn 1 hits exact n_pre = 100 (1 full block + 36-token checkpoint).
        matched = 0;
        assert_eq!(cache.lookup(&ids_unaligned[..160], Some(&mut matched)), 100);
        assert_eq!(matched, 1);
        sim.ring.fill(0);
        sim.app.fill(0);
        cache.restore(&ids_unaligned[..160], 100).unwrap();
        assert!(sim.ring.iter().all(|&b| b == 0x3C));
        for i in 0..100 * 1024 {
            assert_eq!(sim.app[i], ((i * 19 + 5) & 0xFF) as u8);
        }

        // Diverging Turn 2 inside tail [64..100) misses checkpoint while matching full block 0 (64).
        let mut ids_diverged = ids_unaligned.clone();
        ids_diverged[95] ^= 0xFF;
        assert_eq!(cache.lookup(&ids_diverged[..160], Some(&mut matched)), 0);
        assert_eq!(matched, 1);

        // Diverging Turn 2 after aligned checkpoint at 128 still hits exact checkpoint 128.
        let mut ids_aligned_div = ids_aligned.clone();
        ids_aligned_div[140] ^= 0xFF;
        assert_eq!(cache.lookup(&ids_aligned_div[..192], Some(&mut matched)), 128);
        assert_eq!(matched, 2);

        cache.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deferred_roll_snapshot_matches_sync_publish_byte_for_byte() {
        struct AsyncSimCtx {
            ring: Vec<u8>,
            app: Vec<u8>,
            ring_row_bytes: u64,
            app_row_bytes: u64,
            pending_saves: Vec<(usize, *mut u8, usize)>,
            app_save_calls: usize,
            roll_save_calls: usize,
        }

        unsafe extern "C" fn sim_save_async(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            dst: *mut c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut AsyncSimCtx);
            if part == 0 {
                if row0 + nrows > 1 {
                    return false;
                }
                let len = (nrows * c.ring_row_bytes) as usize;
                c.roll_save_calls += 1;
                c.pending_saves.push((usize::MAX, dst as *mut u8, len));
            } else {
                let end = ((row0 + nrows) * c.app_row_bytes) as usize;
                if end > c.app.len() {
                    return false;
                }
                let off = (row0 * c.app_row_bytes) as usize;
                let len = (nrows * c.app_row_bytes) as usize;
                c.app_save_calls += 1;
                c.pending_saves.push((off, dst as *mut u8, len));
            }
            true
        }

        unsafe extern "C" fn sim_load(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            src: *const c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut AsyncSimCtx);
            if part == 0 {
                if row0 + nrows > 1 {
                    return false;
                }
                let len = (nrows * c.ring_row_bytes) as usize;
                std::ptr::copy_nonoverlapping(src as *const u8, c.ring.as_mut_ptr(), len);
            } else {
                let end = ((row0 + nrows) * c.app_row_bytes) as usize;
                if end > c.app.len() {
                    return false;
                }
                let off = (row0 * c.app_row_bytes) as usize;
                let len = (nrows * c.app_row_bytes) as usize;
                std::ptr::copy_nonoverlapping(src as *const u8, c.app.as_mut_ptr().add(off), len);
            }
            true
        }

        unsafe extern "C" fn sim_sync_all(ctx: *mut c_void) -> bool {
            let c = &mut *(ctx as *mut AsyncSimCtx);
            for (off, dst, len) in c.pending_saves.drain(..) {
                if off == usize::MAX {
                    std::ptr::copy_nonoverlapping(c.ring.as_ptr(), dst, len);
                } else {
                    std::ptr::copy_nonoverlapping(c.app.as_ptr().add(off), dst, len);
                }
            }
            true
        }

        let regions = [
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 256,
                rows: 512,
                ratio: 1,
            },
        ];
        let fp = 0x51a0_0001_9988_7766u64;
        let ids: Vec<u32> = (0..256).map(|i| 4000 + i).collect();
        let pre_ring: Vec<u8> = (0..4096).map(|i| ((i * 13 + 9) & 0xFF) as u8).collect();
        let pre_app: Vec<u8> = (0..512 * 256).map(|i| ((i * 29 + 5) & 0xFF) as u8).collect();

        // 1. Byte-for-byte parity between sync publish(&ids[..n_pre]) and two-stage snapshot_roll +
        //    commit_deferred after decode mutates roll and appends [n_pre..upto) to app.
        for &(n_pre, upto) in &[(128usize, 150usize), (100usize, 118usize)] {
            let dir_sync = std::env::temp_dir()
                .join(format!("aff_pcache_def_sync_{}_{}", n_pre, std::process::id()));
            let dir_def = std::env::temp_dir()
                .join(format!("aff_pcache_def_two_{}_{}", n_pre, std::process::id()));
            let _ = std::fs::remove_dir_all(&dir_sync);
            let _ = std::fs::remove_dir_all(&dir_def);

            let mut sim_sync = Box::new(SimCtx {
                ring: pre_ring.clone(),
                app: pre_app.clone(),
                ring_row_bytes: 4096,
                app_row_bytes: 256,
            });
            let mut sim_def = Box::new(AsyncSimCtx {
                ring: pre_ring.clone(),
                app: pre_app.clone(),
                ring_row_bytes: 4096,
                app_row_bytes: 256,
                pending_saves: Vec::new(),
                app_save_calls: 0,
                roll_save_calls: 0,
            });

            let mut opt_sync = PrefixCacheOptions {
                dir: dir_sync.to_string_lossy().into_owned(),
                budget_bytes: 64 << 20,
                block_tokens: 64,
                persistent: true,
                queue_depth: 4,
                ckpt_percent: 25,
                ranks: 1,
                delta: true,
            };
            let io_sync = KvIo {
                save: Some(sim_save),
                load: Some(sim_load),
                ctx: &mut *sim_sync as *mut SimCtx as *mut c_void,
                ..KvIo::default()
            };
            let mut cache_sync = PrefixCache::new();
            cache_sync.open(opt_sync.clone(), &regions, io_sync, fp).unwrap();
            cache_sync.publish(&ids[..n_pre]).unwrap();
            cache_sync.drain();
            cache_sync.close();

            opt_sync.dir = dir_def.to_string_lossy().into_owned();
            let io_def = KvIo {
                save: Some(sim_save),
                load: Some(sim_load),
                save_async: Some(sim_save_async),
                load_async: Some(sim_load),
                sync_all: Some(sim_sync_all),
                ctx: &mut *sim_def as *mut AsyncSimCtx as *mut c_void,
                ..KvIo::default()
            };
            let mut cache_def = PrefixCache::new();
            cache_def.open(opt_sync, &regions, io_def, fp).unwrap();
            let snap = cache_def.snapshot_roll().unwrap().unwrap();
            assert_eq!(sim_def.app_save_calls, 0);
            assert_eq!(sim_def.roll_save_calls, 1);

            // Simulate decode mutating rolling buffers and appending [n_pre..upto) to append-only app.
            sim_def.ring.fill(0xEE);
            for b in &mut sim_def.app[n_pre * 256..upto * 256] {
                *b ^= 0xA5;
            }

            cache_def.commit_deferred(snap, &ids[..n_pre]).unwrap();
            cache_def.drain();
            assert_eq!(sim_def.roll_save_calls, 1);
            cache_def.close();

            assert_eq!(
                std::fs::read(dir_sync.join("blocks.bin")).unwrap(),
                std::fs::read(dir_def.join("blocks.bin")).unwrap()
            );
            assert_eq!(
                std::fs::read(dir_sync.join("ckpts.bin")).unwrap(),
                std::fs::read(dir_def.join("ckpts.bin")).unwrap()
            );
            let _ = std::fs::remove_dir_all(&dir_sync);
            let _ = std::fs::remove_dir_all(&dir_def);
        }

        // 2. Verify combined post-SSE flow: publish(&ids[..upto]) followed by commit_deferred(snap,
        //    &ids[..n_pre]) avoids duplicating full blocks [0..floor(n_pre/b)*b) and converts the
        //    unaligned n_pre tail into a delta checkpoint when upto crosses the block boundary.
        let dir_post = std::env::temp_dir().join(format!("aff_pcache_def_post_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_post);
        let mut sim_post = Box::new(AsyncSimCtx {
            ring: pre_ring.clone(),
            app: pre_app.clone(),
            ring_row_bytes: 4096,
            app_row_bytes: 256,
            pending_saves: Vec::new(),
            app_save_calls: 0,
            roll_save_calls: 0,
        });
        let post_ring: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        let opt_post = PrefixCacheOptions {
            dir: dir_post.to_string_lossy().into_owned(),
            budget_bytes: 64 << 20,
            block_tokens: 64,
            persistent: true,
            queue_depth: 4,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let io_post = KvIo {
            save: Some(sim_save),
            load: Some(sim_load),
            save_async: Some(sim_save_async),
            load_async: Some(sim_load),
            sync_all: Some(sim_sync_all),
            ctx: &mut *sim_post as *mut AsyncSimCtx as *mut c_void,
            ..KvIo::default()
        };
        let mut cache_post = PrefixCache::new();
        cache_post.open(opt_post, &regions, io_post, fp).unwrap();

        let n_pre = 100usize;
        let upto = 192usize; // 3 full blocks; block 1 covers n_pre's [64..128) tail.
        let snap = cache_post.snapshot_roll().unwrap().unwrap();
        assert_eq!(sim_post.app_save_calls, 0);
        sim_post.ring.copy_from_slice(&post_ring);
        for b in &mut sim_post.app[n_pre * 256..upto * 256] {
            *b ^= 0x55;
        }
        let expected_app_upto = sim_post.app.clone();

        cache_post.publish(&ids[..upto]).unwrap();
        let saves_after_upto = sim_post.app_save_calls;
        assert_eq!(saves_after_upto, 3);
        cache_post.commit_deferred(snap, &ids[..n_pre]).unwrap();
        // Full block 0 skipped + n_pre tail is delta against block 1 -> zero extra app D2H saves!
        assert_eq!(sim_post.app_save_calls, saves_after_upto);
        assert_eq!(cache_post.stats().delta_ckpts_written, 1);
        cache_post.drain();

        // Turn 2 diverging at n_pre restores exact pre-decode roll & app[..n_pre].
        let mut div_ids = ids[..150].to_vec();
        div_ids[120] ^= 0xFF;
        assert_eq!(cache_post.lookup(&div_ids, None), n_pre as u32);
        sim_post.ring.fill(0);
        sim_post.app.fill(0);
        cache_post.restore(&div_ids, n_pre as u32).unwrap();
        assert_eq!(sim_post.ring, pre_ring);
        assert_eq!(sim_post.app[..n_pre * 256], pre_app[..n_pre * 256]);

        // Turn 2 extending upto restores exact post-decode roll & app[..upto].
        assert_eq!(cache_post.lookup(&ids[..upto], None), upto as u32);
        sim_post.ring.fill(0);
        sim_post.app.fill(0);
        cache_post.restore(&ids[..upto], upto as u32).unwrap();
        assert_eq!(sim_post.ring, post_ring);
        assert_eq!(sim_post.app[..upto * 256], expected_app_upto[..upto * 256]);

        cache_post.close();
        let _ = std::fs::remove_dir_all(&dir_post);
    }

    #[test]
    fn snapshot_roll_reuses_buffer_with_byte_exact_parity_across_cycles() {
        struct RollSimCtx {
            ring: Vec<u8>,
            app: Vec<u8>,
            ring_row_bytes: u64,
            app_row_bytes: u64,
            pending_saves: Vec<(usize, *mut u8, usize)>,
            pin_calls: Vec<(*mut c_void, u64)>,
            unpin_calls: Vec<*mut c_void>,
        }

        unsafe extern "C" fn roll_save_sync(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            dst: *mut c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut RollSimCtx);
            if part == 0 {
                let len = (nrows * c.ring_row_bytes) as usize;
                std::ptr::copy_nonoverlapping(c.ring.as_ptr(), dst as *mut u8, len);
            } else {
                let off = (row0 * c.app_row_bytes) as usize;
                let len = (nrows * c.app_row_bytes) as usize;
                std::ptr::copy_nonoverlapping(c.app.as_ptr().add(off), dst as *mut u8, len);
            }
            true
        }

        unsafe extern "C" fn roll_save_async(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            dst: *mut c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut RollSimCtx);
            if part == 0 {
                let len = (nrows * c.ring_row_bytes) as usize;
                c.pending_saves.push((usize::MAX, dst as *mut u8, len));
            } else {
                let off = (row0 * c.app_row_bytes) as usize;
                let len = (nrows * c.app_row_bytes) as usize;
                c.pending_saves.push((off, dst as *mut u8, len));
            }
            true
        }

        unsafe extern "C" fn roll_load(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            src: *const c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut RollSimCtx);
            if part == 0 {
                let len = (nrows * c.ring_row_bytes) as usize;
                std::ptr::copy_nonoverlapping(src as *const u8, c.ring.as_mut_ptr(), len);
            } else {
                let off = (row0 * c.app_row_bytes) as usize;
                let len = (nrows * c.app_row_bytes) as usize;
                std::ptr::copy_nonoverlapping(src as *const u8, c.app.as_mut_ptr().add(off), len);
            }
            true
        }

        unsafe extern "C" fn roll_sync_all(ctx: *mut c_void) -> bool {
            let c = &mut *(ctx as *mut RollSimCtx);
            for (off, dst, len) in c.pending_saves.drain(..) {
                if off == usize::MAX {
                    std::ptr::copy_nonoverlapping(c.ring.as_ptr(), dst, len);
                } else {
                    std::ptr::copy_nonoverlapping(c.app.as_ptr().add(off), dst, len);
                }
            }
            true
        }

        unsafe extern "C" fn roll_pin_host(ctx: *mut c_void, ptr: *mut c_void, bytes: u64) -> bool {
            let c = &mut *(ctx as *mut RollSimCtx);
            c.pin_calls.push((ptr, bytes));
            true
        }

        unsafe extern "C" fn roll_unpin_host(ctx: *mut c_void, ptr: *mut c_void) {
            let c = &mut *(ctx as *mut RollSimCtx);
            c.unpin_calls.push(ptr);
        }

        let regions = vec![
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 256,
                rows: 512,
                ratio: 1,
            },
        ];
        let fp = 0x51a0_0002_1122_3344u64;
        let ids: Vec<u32> = (0..128).map(|i| 9000 + i).collect();
        let ring1: Vec<u8> = (0..4096).map(|i| ((i * 17 + 1) & 0xFF) as u8).collect();
        let ring2: Vec<u8> = (0..4096).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let app: Vec<u8> = (0..512 * 256).map(|i| ((i * 23 + 3) & 0xFF) as u8).collect();

        let dir = std::env::temp_dir().join(format!("aff_pcache_roll_reuse_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sim = Box::new(RollSimCtx {
            ring: ring1.clone(),
            app: app.clone(),
            ring_row_bytes: 4096,
            app_row_bytes: 256,
            pending_saves: Vec::new(),
            pin_calls: Vec::new(),
            unpin_calls: Vec::new(),
        });
        let opt = PrefixCacheOptions {
            dir: dir.to_string_lossy().into_owned(),
            budget_bytes: 64 << 20,
            block_tokens: 64,
            persistent: false,
            queue_depth: 2,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let io = KvIo {
            save: Some(roll_save_sync),
            load: Some(roll_load),
            save_async: Some(roll_save_async),
            load_async: Some(roll_load),
            sync_all: Some(roll_sync_all),
            pin_host: Some(roll_pin_host),
            unpin_host: Some(roll_unpin_host),
            ctx: &mut *sim as *mut RollSimCtx as *mut c_void,
        };
        let mut cache = PrefixCache::new();
        cache.open(opt, &regions, io, fp).unwrap();

        // Cycle 1: snapshot -> drop returns buffer to pool.
        let snap1 = cache.snapshot_roll().unwrap().unwrap();
        let ptr1 = snap1.buf_ptr();
        assert!(!ptr1.is_null());
        if env_flag_enabled("AFF_PCACHE_PINNED_ROLL", true) {
            assert!(
                sim.pin_calls.iter().any(|&(p, b)| p == ptr1 as *mut c_void && b == 4096),
                "roll snapshot buffer should be pinned on open"
            );
        }
        drop(snap1);

        // Cycle 2: reuses exact same buffer, mutates ring in between, commits and restores byte-exact.
        sim.ring.copy_from_slice(&ring2);
        let snap2 = cache.snapshot_roll().unwrap().unwrap();
        let ptr2 = snap2.buf_ptr();
        assert_eq!(ptr1, ptr2, "roll snapshot buffer must be reused across cycles");
        sim.ring.fill(0xAA);
        cache.commit_deferred(snap2, &ids[..96]).unwrap();
        cache.drain();

        // Cycle 3: commit_deferred dropped snap2 returning buffer back to pool -> still exact same ptr.
        let snap3 = cache.snapshot_roll().unwrap().unwrap();
        assert_eq!(ptr1, snap3.buf_ptr(), "commit_deferred must return buffer to pool");
        drop(snap3);

        // Verify ring2 restored byte-for-byte.
        sim.ring.fill(0);
        sim.app.fill(0);
        cache.restore(&ids[..96], 96).unwrap();
        assert_eq!(sim.ring, ring2);
        assert_eq!(sim.app[..96 * 256], app[..96 * 256]);

        cache.close();
        if env_flag_enabled("AFF_PCACHE_PINNED_ROLL", true) {
            assert!(
                sim.unpin_calls.contains(&(ptr1 as *mut c_void)),
                "roll snapshot buffer should be unpinned on close"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_bak_rotation_recovery_and_empty_save_guard() {
        let dir = std::env::temp_dir().join(format!("aff_pcache_bak_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let regions = vec![
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 1024,
                rows: 512,
                ratio: 1,
            },
        ];
        let mut sim = Box::new(SimCtx {
            ring: vec![0x5Au8; 4096],
            app: (0..512 * 1024).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect(),
            ring_row_bytes: 4096,
            app_row_bytes: 1024,
        });
        let io = KvIo {
            save: Some(sim_save),
            load: Some(sim_load),
            ctx: &mut *sim as *mut SimCtx as *mut c_void,
            ..KvIo::default()
        };
        let opt = PrefixCacheOptions {
            dir: dir.to_string_lossy().into_owned(),
            budget_bytes: 64 << 20,
            block_tokens: 64,
            persistent: true,
            queue_depth: 4,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let fp = 0xba1c_0001_2233_4455u64;
        let ids: Vec<u32> = (0..256).map(|i| 4000 + i).collect();

        // (a) First save creates index.bin (no .bak yet).
        let mut c1 = PrefixCache::new();
        c1.open(opt.clone(), &regions, io, fp).unwrap();
        c1.publish(&ids[..74]).unwrap();
        c1.drain();
        c1.close();
        let idx1 = std::fs::read(dir.join("index.bin")).unwrap();
        assert!(!dir.join("index.bin.bak").exists());
        assert!(!dir.join("index.bin.tmp").exists());

        // Second save rotates previous valid index.bin into index.bin.bak.
        let mut c2 = PrefixCache::new();
        c2.open(opt.clone(), &regions, io, fp).unwrap();
        assert_eq!(c2.lookup(&ids[..74], None), 74);
        c2.publish(&ids[..140]).unwrap();
        c2.drain();
        c2.close();
        let idx2 = std::fs::read(dir.join("index.bin")).unwrap();
        let bak2 = std::fs::read(dir.join("index.bin.bak")).unwrap();
        assert_eq!(bak2, idx1, "second save must rotate first index.bin to index.bin.bak");
        assert_ne!(idx2, idx1);
        assert!(!dir.join("index.bin.tmp").exists());

        // (b) Truncating/corrupting index.bin recovers transparently from index.bin.bak
        //     and re-saves primary index.bin atomically without clobbering index.bin.bak.
        std::fs::write(dir.join("index.bin"), &idx2[..size_of::<IndexHeader>() + 16]).unwrap();
        let mut c3 = PrefixCache::new();
        c3.open(opt.clone(), &regions, io, fp).unwrap();
        assert_eq!(c3.lookup(&ids[..74], None), 74);
        assert_eq!(
            std::fs::read(dir.join("index.bin")).unwrap(),
            idx1,
            "recovery must re-save primary index.bin from index.bin.bak"
        );
        assert_eq!(
            std::fs::read(dir.join("index.bin.bak")).unwrap(),
            idx1,
            "recovery must not overwrite good index.bin.bak with truncated primary"
        );
        sim.ring.fill(0);
        sim.app.fill(0);
        c3.restore(&ids[..74], 74).unwrap();
        assert!(sim.ring.iter().all(|&b| b == 0x5A));
        for i in 0..74 * 1024 {
            assert_eq!(sim.app[i], ((i * 19 + 5) & 0xFF) as u8);
        }
        c3.close();

        // Also verify full-length corrupt magic header falls back to .bak without clobbering .bak.
        let mut bad_magic = idx2.clone();
        bad_magic[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        std::fs::write(dir.join("index.bin"), &bad_magic).unwrap();
        let mut c3b = PrefixCache::new();
        c3b.open(opt.clone(), &regions, io, fp).unwrap();
        assert_eq!(c3b.lookup(&ids[..74], None), 74);
        assert_eq!(std::fs::read(dir.join("index.bin")).unwrap(), idx1);
        assert_eq!(std::fs::read(dir.join("index.bin.bak")).unwrap(), idx1);
        c3b.close();

        // (c) Opening a fresh empty PrefixCache (e.g., mismatched fp) or saving with 0 populated
        //     entries does NOT clobber an existing populated index.bin.
        let mut c4 = PrefixCache::new();
        c4.open(opt.clone(), &regions, io, fp ^ 1).unwrap();
        assert!(!c4.has_populated_entries());
        c4.close();
        assert_eq!(
            std::fs::read(dir.join("index.bin")).unwrap(),
            idx1,
            "empty save must preserve existing populated index.bin"
        );
        assert_eq!(std::fs::read(dir.join("index.bin.bak")).unwrap(), idx1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
