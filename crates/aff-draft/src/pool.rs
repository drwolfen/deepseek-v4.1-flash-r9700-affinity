//! 8-entry LRU LCP suffix session pool with persistent background worker + SuffixGate.

use crate::sam::{AffSam, AffSamProposal, DigitVocabTable};
use crossbeam_channel::{bounded, Sender};
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;

pub const POOL_CAPACITY: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SuffixPoolStats {
    pub hits: u64,
    pub exact_hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct PoolEntry {
    sam: AffSam,
    owner: u64,
    last_use: u64,
    in_use: bool,
}

impl PoolEntry {
    fn new() -> Self {
        Self {
            sam: AffSam::new(),
            owner: 0,
            last_use: 0,
            in_use: false,
        }
    }
}

struct PoolState {
    entries: [PoolEntry; POOL_CAPACITY],
    count: usize,
    tick: u64,
    stats: SuffixPoolStats,
    digit_vocab: Option<Arc<DigitVocabTable>>,
}

impl PoolState {
    fn new() -> Self {
        Self {
            entries: std::array::from_fn(|_| PoolEntry::new()),
            count: 0,
            tick: 0,
            stats: SuffixPoolStats::default(),
            digit_vocab: None,
        }
    }
}

struct WorkerTask {
    pool: Arc<SuffixSessionPool>,
    seq: Arc<[u32]>,
    owner: u64,
    result_slot: Arc<AsyncSlot>,
}

struct AsyncSlot {
    ready: AtomicBool,
    mu: Mutex<Option<SuffixLease>>,
    cv: Condvar,
}

impl AsyncSlot {
    fn new() -> Self {
        Self {
            ready: AtomicBool::new(false),
            mu: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn publish(&self, lease: SuffixLease) {
        let mut g = self.mu.lock();
        *g = Some(lease);
        self.ready.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

pub struct SuffixAcquireHandle {
    slot: Arc<AsyncSlot>,
}

impl SuffixAcquireHandle {
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.slot.ready.load(Ordering::Acquire)
    }

    pub fn try_take(&self) -> Option<SuffixLease> {
        if !self.is_ready() {
            return None;
        }
        self.slot.mu.lock().take()
    }

    pub fn wait(self) -> SuffixLease {
        let mut g = self.slot.mu.lock();
        while g.is_none() {
            self.slot.cv.wait(&mut g);
        }
        g.take().expect("lease populated before notify")
    }
}

pub struct SuffixSessionPool {
    state: Mutex<PoolState>,
    worker_tx: OnceLock<Sender<WorkerTask>>,
}

pub struct SuffixLease {
    pool: Option<Arc<SuffixSessionPool>>,
    slot: Option<usize>,
    lcp: usize,
    sam: Option<AffSam>,
}

impl SuffixLease {
    #[inline]
    pub fn lcp(&self) -> usize {
        self.lcp
    }

    #[inline]
    pub fn slot(&self) -> Option<usize> {
        self.slot
    }

    #[inline]
    pub fn sam(&self) -> &AffSam {
        self.sam.as_ref().expect("lease sam present")
    }

    #[inline]
    pub fn sam_mut(&mut self) -> &mut AffSam {
        self.sam.as_mut().expect("lease sam present")
    }

    pub fn release(mut self, final_seq: &[u32]) {
        if let (Some(pool), Some(slot), Some(mut sam)) =
            (self.pool.take(), self.slot.take(), self.sam.take())
        {
            if final_seq.len() < sam.len() {
                sam.rollback_to(final_seq.len());
            } else if final_seq.len() > sam.len() {
                sam.push_slice(&final_seq[sam.len()..]);
            }
            pool.finish_release(slot, sam, Some(final_seq.len()));
        }
    }
}

impl Drop for SuffixLease {
    fn drop(&mut self) {
        if let (Some(pool), Some(slot), Some(sam)) =
            (self.pool.take(), self.slot.take(), self.sam.take())
        {
            pool.finish_release(slot, sam, None);
        }
    }
}

#[inline]
fn common_prefix_len_u32(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        if a[i..i + 8] != b[i..i + 8] {
            break;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

impl SuffixSessionPool {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(PoolState::new()),
            worker_tx: OnceLock::new(),
        })
    }

    pub fn set_digit_vocab(&self, table: Arc<DigitVocabTable>) {
        let mut st = self.state.lock();
        st.digit_vocab = Some(Arc::clone(&table));
        for e in &mut st.entries {
            if !e.in_use {
                e.sam.set_digit_vocab(Some(Arc::clone(&table)));
            }
        }
    }

    pub fn has_digit_vocab(&self) -> bool {
        self.state.lock().digit_vocab.is_some()
    }

    fn ensure_worker(&self) -> &Sender<WorkerTask> {
        self.worker_tx.get_or_init(|| {
            let (tx, rx) = bounded::<WorkerTask>(64);
            let _ = thread::Builder::new()
                .name("aff-suffix-pool".into())
                .spawn(move || {
                    while let Ok(task) = rx.recv() {
                        let lease = task.pool.acquire(&task.seq, task.owner);
                        task.result_slot.publish(lease);
                    }
                });
            tx
        })
    }

    /// Acquire a leased `AffSam` synchronously using LCP prefix reuse and zero-copy slice check.
    pub fn acquire(self: &Arc<Self>, seq: &[u32], owner: u64) -> SuffixLease {
        let mut chosen: Option<usize> = None;
        let mut best_lcp = 0usize;
        let mut need_reset = false;
        let mut taken_sam: Option<AffSam> = None;
        let mut prev_filled = 0usize;
        let pool_digit_vocab: Option<Arc<DigitVocabTable>>;

        {
            let mut st = self.state.lock();
            pool_digit_vocab = st.digit_vocab.clone();
            let mut best_lru_use = 0u64;
            let mut lru_idx: Option<usize> = None;
            let mut min_use = u64::MAX;

            for i in 0..st.count {
                let e = &st.entries[i];
                if e.in_use {
                    continue;
                }
                if e.last_use < min_use {
                    min_use = e.last_use;
                    lru_idx = Some(i);
                }
                let lcp = common_prefix_len_u32(e.sam.tokens(), seq);
                if lcp > best_lcp || (lcp > 0 && lcp == best_lcp && e.last_use > best_lru_use) {
                    best_lcp = lcp;
                    best_lru_use = e.last_use;
                    chosen = Some(i);
                }
            }

            if best_lcp == 0 {
                if st.count < POOL_CAPACITY {
                    chosen = Some(st.count);
                    st.count += 1;
                } else {
                    chosen = lru_idx;
                }
            }

            if let Some(idx) = chosen {
                st.tick += 1;
                let tick = st.tick;
                let e_owner = st.entries[idx].owner;
                let e_len = st.entries[idx].sam.len();
                st.entries[idx].in_use = true;
                st.entries[idx].last_use = tick;
                st.entries[idx].owner = owner;
                prev_filled = e_len;
                if best_lcp > 0 && e_owner == owner {
                    best_lcp = best_lcp.min(prev_filled);
                    st.stats.hits += 1;
                    if best_lcp == seq.len() && best_lcp == prev_filled {
                        st.stats.exact_hits += 1;
                    }
                } else {
                    if prev_filled > 0 {
                        st.stats.evictions += 1;
                    }
                    st.stats.misses += 1;
                    best_lcp = 0;
                    need_reset = true;
                }
                taken_sam = Some(std::mem::take(&mut st.entries[idx].sam));
            } else {
                st.stats.misses += 1;
            }
        }

        let Some(slot) = chosen else {
            let mut eph = AffSam::new();
            eph.set_digit_vocab(pool_digit_vocab);
            eph.push_slice(seq);
            return SuffixLease {
                pool: None,
                slot: None,
                lcp: 0,
                sam: Some(eph),
            };
        };

        let mut sam = taken_sam.unwrap_or_default();
        if pool_digit_vocab.is_some() && !sam.has_digit_vocab() {
            sam.set_digit_vocab(pool_digit_vocab);
        }
        if need_reset || best_lcp == 0 {
            sam.clear();
            sam.push_slice(seq);
        } else {
            if best_lcp < prev_filled {
                sam.rollback_to(best_lcp);
            }
            if seq.len() > sam.len() {
                sam.push_slice(&seq[sam.len()..]);
            }
        }

        SuffixLease {
            pool: Some(Arc::clone(self)),
            slot: Some(slot),
            lcp: best_lcp,
            sam: Some(sam),
        }
    }

    /// Schedule acquisition on the pool's persistent background worker without `std::async` or per-turn thread spawns.
    pub fn acquire_async(self: &Arc<Self>, seq: Arc<[u32]>, owner: u64) -> SuffixAcquireHandle {
        let slot = Arc::new(AsyncSlot::new());
        let task = WorkerTask {
            pool: Arc::clone(self),
            seq,
            owner,
            result_slot: Arc::clone(&slot),
        };
        if let Err(err) = self.ensure_worker().send(task) {
            let t = err.into_inner();
            let lease = t.pool.acquire(&t.seq, t.owner);
            t.result_slot.publish(lease);
        }
        SuffixAcquireHandle { slot }
    }

    fn finish_release(&self, slot: usize, mut sam: AffSam, target_len: Option<usize>) {
        if let Some(len) = target_len {
            if sam.len() > len {
                sam.rollback_to(len);
            }
        }
        let mut st = self.state.lock();
        st.tick += 1;
        let tick = st.tick;
        st.entries[slot].sam = sam;
        st.entries[slot].last_use = tick;
        st.entries[slot].in_use = false;
    }

    pub fn stats(&self) -> SuffixPoolStats {
        self.state.lock().stats
    }

    pub fn size(&self) -> usize {
        self.state.lock().count
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SuffixGate {
    pub acc_ema: f32,
    pub miss_streak: u32,
    pub cooldown: u32,
    pub steps: u32,
    pub good_steps: u32,
    pub last_rejected: bool,
    v2: bool,
}

impl Default for SuffixGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixGate {
    pub fn new() -> Self {
        let v2 = match std::env::var_os("AFF_SUFFIX_GATE_V2") {
            Some(v) => v != "0" && !v.is_empty(),
            None => true,
        };
        Self {
            acc_ema: 0.90,
            miss_streak: 0,
            cooldown: 0,
            steps: 0,
            good_steps: 0,
            last_rejected: false,
            v2,
        }
    }

    pub fn reset(&mut self) {
        self.acc_ema = 0.90;
        self.miss_streak = 0;
        self.cooldown = 0;
        self.steps = 0;
        self.good_steps = 0;
        self.last_rejected = false;
    }

    pub fn observe_dspark(&mut self) {
        self.last_rejected = false;
    }

    pub fn should_preempt(
        &mut self,
        prop: AffSamProposal,
        min_match: usize,
        min_expect: f32,
        dspark_active: bool,
        dspark_exp_acc: f32,
        dspark_cost_ms: f32,
        sfx_cost_ms: f32,
        min_gain: f32,
    ) -> bool {
        if prop.len < min_match || prop.expect < min_expect {
            return false;
        }
        if dspark_active {
            let mut req_match = if self.steps > 0 && self.miss_streak == 0 && self.acc_ema >= 0.80 {
                min_match + 1
            } else {
                min_match + 2
            };
            if self.v2 && self.last_rejected {
                req_match = req_match.max(min_match + 3);
            }
            if prop.match_len < req_match {
                if self.cooldown > 0 {
                    self.cooldown -= 1;
                }
                return false;
            }
        }
        let proven_verbatim_relock =
            self.v2 && self.good_steps >= 2 && prop.match_len >= 12 && prop.len >= 8 && prop.expect >= 8.0;
        if self.cooldown > 0 {
            if proven_verbatim_relock
                || (prop.match_len >= min_match + 2
                    && prop.len >= min_match + 2
                    && self.acc_ema >= 0.65)
            {
                self.cooldown = 0;
            } else {
                self.cooldown -= 1;
                return false;
            }
        }
        let eff_acc = if proven_verbatim_relock {
            self.acc_ema.max(0.85)
        } else {
            self.acc_ema
        };
        let eff_expect = prop.expect * eff_acc;
        if eff_expect < min_expect {
            return false;
        }
        if !dspark_active {
            return true;
        }
        if eff_expect <= dspark_exp_acc {
            return false;
        }
        let sfx_u = (1.0 + eff_expect) / sfx_cost_ms.max(1.0);
        let dsp_u = (1.0 + dspark_exp_acc.max(0.0)) / dspark_cost_ms.max(1.0);
        sfx_u >= dsp_u * min_gain
    }

    pub fn observe(&mut self, nd: u32, k: u32) {
        if nd == 0 {
            return;
        }
        let rate = k as f32 / nd as f32;
        let alpha = if self.v2 && self.good_steps >= 3 && self.miss_streak == 0 {
            0.25
        } else {
            0.45
        };
        self.acc_ema = (1.0 - alpha) * self.acc_ema + alpha * rate;
        self.steps += 1;
        self.last_rejected = k == 0 || (k < nd && (nd - k) >= 4 && k * 2 >= nd);
        if k >= 4 && k * 2 >= nd {
            self.good_steps += 1;
        }
        if k < 2 || k * 2 < nd {
            self.miss_streak += 1;
            self.cooldown = 16u32.min(2u32 << (self.miss_streak - 1).min(3));
        } else {
            self.miss_streak = 0;
            self.cooldown = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_lru_lcp_and_async_worker() {
        let pool = SuffixSessionPool::new();
        let mut turn1: Vec<u32> = (0..65536).map(|i| 1000 + (i % 50000)).collect();
        for j in 0..16 {
            turn1[1024 + j] = 800_000 + j as u32;
        }
        for j in 0..8 {
            turn1[1040 + j] = 810_000 + j as u32;
        }
        {
            let l1 = pool.acquire(&turn1, 1);
            assert_eq!(l1.lcp(), 0);
            for j in 0..128 {
                turn1.push(900_000 + j);
            }
            l1.release(&turn1);
        }
        assert_eq!(pool.size(), 1);
        assert_eq!(pool.stats().misses, 1);

        let mut turn2 = turn1.clone();
        for j in 0..1008 {
            turn2.push(910_000 + j);
        }
        for j in 0..16 {
            turn2.push(800_000 + j);
        }

        // Async persistent worker handoff with Arc<[u32]> snapshot.
        let handle = pool.acquire_async(Arc::from(turn2.as_slice()), 1);
        let l2 = handle.wait();
        assert_eq!(l2.lcp(), turn1.len());
        let mut out = [0u32; 8];
        let prop = l2.sam().propose_impl(&turn2, 8, 4, 0.5, &mut out);
        assert_eq!(prop.len, 8);
        assert_eq!(prop.match_len, 16);
        assert_eq!(out, [810_000, 810_001, 810_002, 810_003, 810_004, 810_005, 810_006, 810_007]);
        l2.release(&turn2);
        assert_eq!(pool.stats().hits, 1);

        // Fill all 8 slots + 9th ephemeral fallback.
        for s in 1..8 {
            let v = vec![300_000 + s as u32 * 1000; 128];
            pool.acquire(&v, 1).release(&v);
        }
        assert_eq!(pool.size(), POOL_CAPACITY);
        let mut held = Vec::new();
        for s in 0..9 {
            let v = vec![500_000 + s as u32 * 100; 64];
            let l = pool.acquire(&v, 1);
            assert_eq!(l.sam().len(), 64);
            held.push(l);
        }
        drop(held);
    }

    #[test]
    fn test_pool_propagates_digit_vocab_to_leased_and_ephemeral_sam() {
        let pool = SuffixSessionPool::new();
        assert!(!pool.has_digit_vocab());
        let l0 = pool.acquire(&[1, 2, 3, 4], 1);
        assert!(!l0.sam().has_digit_vocab());
        l0.release(&[1, 2, 3, 4]);

        let dv = Arc::new(DigitVocabTable::from_vocab(
            32,
            |id| match id {
                18..=27 => (id - 18).to_string().into_bytes(),
                _ => Vec::new(),
            },
            |s| {
                if s.len() == 1 {
                    vec![18 + (s.as_bytes()[0] - b'0') as u32]
                } else {
                    Vec::new()
                }
            },
        ));
        pool.set_digit_vocab(dv);
        assert!(pool.has_digit_vocab());

        let mut held = Vec::new();
        for s in 0..=POOL_CAPACITY {
            let v = vec![19, 14, 20, 14, 21, 14 + s as u32];
            let l = pool.acquire(&v, 1);
            assert!(l.sam().has_digit_vocab());
            held.push(l);
        }
        drop(held);
    }
}
