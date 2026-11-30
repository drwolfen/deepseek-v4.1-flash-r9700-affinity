//! Per-site blocking and stream-drain instrumentation counters.
//!
//! Matches `src/engine/instrument.h` and `src/engine/instrument.cpp` (with unused `HcMean` omitted).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

static DRAIN_NS: AtomicU64 = AtomicU64::new(0);
static DRAIN_COUNT: AtomicU64 = AtomicU64::new(0);
static DRAIN_MAX_NS: AtomicU64 = AtomicU64::new(0);
static DRAIN_SLOW: AtomicU64 = AtomicU64::new(0);
static DRAIN_MAX_AT: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn drain_ns() -> &'static AtomicU64 {
    &DRAIN_NS
}

#[inline]
pub fn drain_count() -> &'static AtomicU64 {
    &DRAIN_COUNT
}

#[inline]
pub fn drain_max_ns() -> &'static AtomicU64 {
    &DRAIN_MAX_NS
}

#[inline]
pub fn drain_slow() -> &'static AtomicU64 {
    &DRAIN_SLOW
}

#[inline]
pub fn drain_max_at() -> &'static AtomicU64 {
    &DRAIN_MAX_AT
}

#[inline]
pub fn drain_ns_now() -> u64 {
    DRAIN_NS.load(Ordering::Relaxed)
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockSite {
    RouterTopk = 0,
    RouterHash,
    Router,
    NormFetch,
    HcPre,
    HcRead,
    Begin,
    BlockAdd,
    Head,
    HeadSample,
    DraftProj,
    DraftHead,
    PinRing,
    SsdRing,
    SsdRead,
    MoverRetire,
    RouteRing,
    NcompRing,
    ArenaGrow,
    PageableH2D,
    BlockingMemcpy,
    DeviceSync,
    LaunchStall,
    Other,
}

impl BlockSite {
    pub const COUNT: usize = Self::Other as usize + 1;
}

#[derive(Default)]
pub struct BlockStat {
    pub ns: AtomicU64,
    pub count: AtomicU64,
    pub max_ns: AtomicU64,
    pub max_at: AtomicU64,
}

impl BlockStat {
    const fn new() -> Self {
        Self {
            ns: AtomicU64::new(0),
            count: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
            max_at: AtomicU64::new(0),
        }
    }
}

static BLOCK_STATS: [BlockStat; BlockSite::COUNT] = {
    const INIT: BlockStat = BlockStat::new();
    [INIT; BlockSite::COUNT]
};

#[inline]
pub fn block_stats() -> &'static [BlockStat; BlockSite::COUNT] {
    &BLOCK_STATS
}

pub const fn block_site_name(s: BlockSite) -> &'static str {
    match s {
        BlockSite::RouterTopk => "router_topk       (stream sync)",
        BlockSite::RouterHash => "router_hash       (stream sync)",
        BlockSite::Router => "router            (stream sync)",
        BlockSite::NormFetch => "norm_fetch        (stream sync)",
        BlockSite::HcPre => "hc_pre norm_host  (stream sync)",
        BlockSite::HcRead => "hc_read           (stream sync)",
        BlockSite::Begin => "begin             (stream sync)",
        BlockSite::BlockAdd => "block_add         (stream sync)",
        BlockSite::Head => "head              (stream sync)",
        BlockSite::HeadSample => "head_sample       (stream sync)",
        BlockSite::DraftProj => "draft_proj        (stream sync)",
        BlockSite::DraftHead => "draft_head markov (stream sync)",
        BlockSite::PinRing => "pinned tile ring  (event sync)",
        BlockSite::SsdRing => "ssd staging ring  (event sync)",
        BlockSite::SsdRead => "ssd pread+shard   (host i/o)",
        BlockSite::MoverRetire => "engine_retire     (event sync)",
        BlockSite::RouteRing => "route_ring        (event sync)",
        BlockSite::NcompRing => "ncomp_ring        (event sync)",
        BlockSite::ArenaGrow => "routed arena grow (device sync)",
        BlockSite::PageableH2D => "pageable h2d      (driver staging)",
        BlockSite::BlockingMemcpy => "blocking memcpy   (sync copy)",
        BlockSite::DeviceSync => "device sync       (device sync)",
        BlockSite::LaunchStall => "launch            (aql ring full)",
        BlockSite::Other => "other             (unattributed)",
    }
}

pub fn block_record(site: BlockSite, ns: u64) {
    let idx = (site as usize).min(BlockSite::Other as usize);
    let b = &BLOCK_STATS[idx];
    b.ns.fetch_add(ns, Ordering::Relaxed);
    let n = b.count.fetch_add(1, Ordering::Relaxed) + 1;
    let mut m = b.max_ns.load(Ordering::Relaxed);
    while ns > m {
        match b
            .max_ns
            .compare_exchange_weak(m, ns, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => {
                b.max_at.store(n, Ordering::Relaxed);
                break;
            }
            Err(cur) => m = cur,
        }
    }

    DRAIN_NS.fetch_add(ns, Ordering::Relaxed);
    let g = DRAIN_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if ns > 10_000_000 {
        DRAIN_SLOW.fetch_add(1, Ordering::Relaxed);
    }
    let mut gm = DRAIN_MAX_NS.load(Ordering::Relaxed);
    while ns > gm {
        match DRAIN_MAX_NS.compare_exchange_weak(gm, ns, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                DRAIN_MAX_AT.store(g, Ordering::Relaxed);
                break;
            }
            Err(cur) => gm = cur,
        }
    }
}

pub fn block_timed() -> bool {
    static TIMED: OnceLock<bool> = OnceLock::new();
    *TIMED.get_or_init(|| {
        ["AFF_BLOCK", "AFF_PROFILE"].iter().any(|name| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| !v.is_empty() && !v.starts_with('0'))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_record_updates_site_and_aggregates() {
        let before_count = drain_count().load(Ordering::Relaxed);
        let before_ns = drain_ns_now();
        block_record(BlockSite::PinRing, 123_456);
        assert_eq!(drain_count().load(Ordering::Relaxed), before_count + 1);
        assert_eq!(drain_ns_now(), before_ns + 123_456);
        assert!(block_stats()[BlockSite::PinRing as usize]
            .count
            .load(Ordering::Relaxed)
            >= 1);
        assert_eq!(
            block_site_name(BlockSite::PinRing),
            "pinned tile ring  (event sync)"
        );
    }
}
