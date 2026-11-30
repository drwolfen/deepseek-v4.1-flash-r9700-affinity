//! Lock-free triple-buffered `Snapshot` telemetry bus.
//!
//! Zero `try_lock` copies on the hot path: the producer writes directly into its owned slot
//! and publishes it with a single atomic CAS on the shared `ready` index.

use std::borrow::Cow;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const K_MAX_SPEC_POS: usize = 16;

pub const K_TIER_VRAM: u8 = 0;
pub const K_TIER_POOL: u8 = 1;
pub const K_TIER_SSD: u8 = 2;
pub const K_TIER_UNKNOWN: u8 = 3;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Init = 0,
    LoadDense = 1,
    LoadExperts = 2,
    LoadDraft = 3,
    LoadPool = 4,
    Ready = 5,
    Prefill = 6,
    Decode = 7,
    Serve = 8,
    Done = 9,
}

pub const fn stage_name(s: Stage) -> &'static str {
    match s {
        Stage::Init => "starting",
        Stage::LoadDense => "loading dense weights",
        Stage::LoadExperts => "placing experts",
        Stage::LoadDraft => "loading draft",
        Stage::LoadPool => "filling host pool",
        Stage::Ready => "ready",
        Stage::Prefill => "prefill",
        Stage::Decode => "decode",
        Stage::Serve => "serving",
        Stage::Done => "done",
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseRow {
    pub name: Cow<'static, str>,
    pub ms: f64,
    pub wait_frac: f64,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    // Identity
    pub model: String,
    pub quant: String,
    pub n_layer: u32,
    pub n_expert: u32,
    pub top_k: u32,
    pub n_embd: u32,
    pub vocab: u32,
    pub spec_width: u32,
    pub ranks: u32,

    // Stage
    pub stage: Stage,
    pub detail: String,
    pub stage_frac: f64,

    // Throughput
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub ms_per_block: f64,
    pub prompt_tokens: u64,
    pub generated: u64,
    pub target: u64,
    pub pos: u64,
    pub kv_capacity: u64,
    pub elapsed_s: f64,

    // Speculation
    pub blocks: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub pos_rate: [f64; K_MAX_SPEC_POS],
    pub pos_valid: u32,

    // Placement
    pub resident: u64,
    pub experts_total: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub readmits: u64,
    pub ssd_staged: u64,
    pub refused: u64,
    pub starved_slab: u64,
    pub starved_pool: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub resident_per_layer: Vec<u32>,

    // Heat plane
    pub heat: Vec<f32>,
    pub tier: Vec<u8>,

    // Phases
    pub phases: Vec<PhaseRow>,
    pub blocked_ms_per_token: f64,
    pub drain_count: u64,
    pub drain_max_ms: f64,

    // Host
    pub rss_gib: f64,
    pub pool_gib: f64,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            model: String::new(),
            quant: String::new(),
            n_layer: 0,
            n_expert: 0,
            top_k: 0,
            n_embd: 0,
            vocab: 0,
            spec_width: 0,
            ranks: 0,
            stage: Stage::Init,
            detail: String::new(),
            stage_frac: -1.0,
            prefill_tok_s: 0.0,
            decode_tok_s: 0.0,
            ms_per_block: 0.0,
            prompt_tokens: 0,
            generated: 0,
            target: 0,
            pos: 0,
            kv_capacity: 0,
            elapsed_s: 0.0,
            blocks: 0,
            drafted: 0,
            accepted: 0,
            pos_rate: [0.0; K_MAX_SPEC_POS],
            pos_valid: 0,
            resident: 0,
            experts_total: 0,
            promotions: 0,
            demotions: 0,
            readmits: 0,
            ssd_staged: 0,
            refused: 0,
            starved_slab: 0,
            starved_pool: 0,
            h2d_bytes: 0,
            d2h_bytes: 0,
            resident_per_layer: Vec::new(),
            heat: Vec::new(),
            tier: Vec::new(),
            phases: Vec::new(),
            blocked_ms_per_token: 0.0,
            drain_count: 0,
            drain_max_ms: 0.0,
            rss_gib: 0.0,
            pool_gib: 0.0,
        }
    }
}

/// Lock-free triple-buffered `Snapshot` handoff between producer (dispatch) and consumer (UI).
///
/// `shared` packs `(seq << 3) | (has_new << 2) | ready_idx`, where `{write_idx, ready_idx, read_idx}`
/// is always a permutation of `{0, 1, 2}`.
pub struct Bus {
    slots: [UnsafeCell<Snapshot>; 3],
    write_idx: UnsafeCell<u8>,
    read_idx: UnsafeCell<u8>,
    shared: AtomicU64,
    writing: AtomicBool,
    reading: AtomicBool,
}

unsafe impl Send for Bus {}
unsafe impl Sync for Bus {}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    pub fn new() -> Self {
        Self {
            slots: [
                UnsafeCell::new(Snapshot::default()),
                UnsafeCell::new(Snapshot::default()),
                UnsafeCell::new(Snapshot::default()),
            ],
            write_idx: UnsafeCell::new(0),
            read_idx: UnsafeCell::new(2),
            shared: AtomicU64::new(1), // seq=0, has_new=0, ready_idx=1
            writing: AtomicBool::new(false),
            reading: AtomicBool::new(false),
        }
    }

    /// Non-blocking publish on the hot path. Returns `false` only if another writer is mid-update.
    pub fn publish<F>(&self, fill: F) -> bool
    where
        F: FnOnce(&mut Snapshot),
    {
        if self
            .writing
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        self.publish_inner(fill);
        self.writing.store(false, Ordering::Release);
        true
    }

    /// Unconditional publish for stage transitions and shutdown.
    pub fn publish_sync<F>(&self, fill: F)
    where
        F: FnOnce(&mut Snapshot),
    {
        while self
            .writing
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::yield_now();
        }
        self.publish_inner(fill);
        self.writing.store(false, Ordering::Release);
    }

    fn publish_inner<F>(&self, fill: F)
    where
        F: FnOnce(&mut Snapshot),
    {
        // SAFETY: `self.writing` guarantees exclusive writer access to `write_idx` and `slots[w]`.
        let w = unsafe { *self.write_idx.get() } as u64;
        let slot = unsafe { &mut *self.slots[w as usize].get() };
        fill(slot);

        let mut cur = self.shared.load(Ordering::Acquire);
        loop {
            let old_ready = cur & 3;
            let next_seq = (cur >> 3) + 1;
            let next = (next_seq << 3) | (1 << 2) | w;
            match self.shared.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    unsafe { *self.write_idx.get() = old_ready as u8 };
                    break;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Swaps in the newest published snapshot if one arrived since the last read, and passes `&Snapshot`
    /// and its monotonic sequence number to `visitor` with zero copies.
    pub fn read_with<R>(&self, visitor: impl FnOnce(&Snapshot, u64) -> R) -> R {
        while self
            .reading
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::yield_now();
        }
        let r = unsafe { *self.read_idx.get() } as u64;
        let mut cur = self.shared.load(Ordering::Acquire);
        let mut active_idx = r as usize;
        let mut seq = cur >> 3;

        if (cur & 4) != 0 {
            loop {
                if (cur & 4) == 0 {
                    seq = cur >> 3;
                    break;
                }
                let old_ready = cur & 3;
                let next = (cur & !7) | r; // clear has_new, place old read_idx into ready
                match self.shared.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        unsafe { *self.read_idx.get() = old_ready as u8 };
                        active_idx = old_ready as usize;
                        seq = cur >> 3;
                        break;
                    }
                    Err(actual) => cur = actual,
                }
            }
        }

        // SAFETY: `self.reading` holds exclusive ownership of `slots[active_idx]`.
        let res = visitor(unsafe { &*self.slots[active_idx].get() }, seq);
        self.reading.store(false, Ordering::Release);
        res
    }

    pub fn read(&self, dst: &mut Snapshot, seq_out: &mut u64) -> bool {
        let mut updated = false;
        self.read_with(|snap, seq| {
            if seq != *seq_out {
                dst.clone_from(snap);
                *seq_out = seq;
                updated = true;
            }
        });
        updated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn triple_buffer_never_blocks_and_sees_latest() {
        let bus = Arc::new(Bus::new());
        let b2 = Arc::clone(&bus);

        let writer = std::thread::spawn(move || {
            for i in 1..=2000u64 {
                b2.publish_sync(|s| {
                    s.generated = i;
                    s.decode_tok_s = i as f64;
                });
            }
        });

        let mut last = 0u64;
        let mut dst = Snapshot::default();
        let mut seq = 0u64;
        while last < 2000 {
            if bus.read(&mut dst, &mut seq) {
                assert!(dst.generated >= last);
                last = dst.generated;
            } else {
                std::thread::yield_now();
            }
        }
        writer.join().unwrap();
        assert_eq!(last, 2000);
        assert!(seq >= 1);
    }
}
