//! Hoisted host-side VRAM & placement policies extracted from `static_placement.hip`
//! and `dense_gpu.hip`:
//!
//! 1. Elastic VRAM shrink/grow planner (`plan_elastic_shrink_device`, `plan_elastic_grow_device`,
//!    `sort_evicted_coldest_first`, `ElasticRefillQueue`, `VramElasticStatus` builder).
//! 2. TTM `/sys/bus/pci/devices/<bus>/mem_info_vram_used` settle poller (10 ms steps, 500 ms cap).
//! 3. `vram_loan` tail carving, slot partitioning, and decode admission/eviction policy.
//! 4. Startup VRAM/slab budget calculator and `HostExpertPool` full-vs-partial budget decision.

use crate::expert_heat::is_v41_massive_expert;
use aff_core::{
    align_up, quant_data_bytes, quant_row_scale_bytes, quant_scale_bytes, AffLayerDesc, AffQuant,
    VramElasticDeviceStatus, VramElasticStatus,
};
use std::fs;
use std::thread;
use std::time::{Duration, Instant};

pub const K_DRIVER_HEADROOM_FRAC: f64 = 0.008;
pub const K_TTM_SETTLE_SLACK_BYTES: u64 = 16u64 << 20;
pub const K_TTM_SETTLE_STEP_MS: u64 = 10;
pub const K_TTM_SETTLE_CAP_MS: u64 = 500;
pub const K_LOAN_GUARD: usize = 64usize << 20;
pub const K_LOAN_TAIL_PAD: usize = 4usize << 20;

#[inline]
const fn align256(v: usize) -> usize {
    (v + 255) & !255
}

// ================================================================================================
// 1. TTM sysfs VRAM reader & settle poller
// ================================================================================================

fn read_sysfs_u64(path: &str) -> Option<u64> {
    fs::read_to_string(path)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

/// Reads `(free_bytes, total_bytes)` from `/sys/bus/pci/devices/<bus_id>/mem_info_vram_{total,used}`.
pub fn read_sysfs_vram(pci_bus_id: &str) -> Option<(u64, u64)> {
    if pci_bus_id.is_empty() {
        return None;
    }
    let bus = pci_bus_id.to_ascii_lowercase();
    let base = format!("/sys/bus/pci/devices/{bus}");
    let total = read_sysfs_u64(&format!("{base}/mem_info_vram_total"))?;
    let used = read_sysfs_u64(&format!("{base}/mem_info_vram_used"))?;
    if used > total {
        return None;
    }
    Some((total - used, total))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TtmSettleConfig {
    pub slack_bytes: u64,
    pub step_ms: u64,
    pub cap_ms: u64,
}

impl Default for TtmSettleConfig {
    fn default() -> Self {
        Self {
            slack_bytes: K_TTM_SETTLE_SLACK_BYTES,
            step_ms: K_TTM_SETTLE_STEP_MS,
            cap_ms: K_TTM_SETTLE_CAP_MS,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TtmSettleOutcome {
    pub settled: bool,
    pub final_free_bytes: u64,
    pub goal_bytes: u64,
    pub polls: u32,
    pub elapsed_ms: u64,
}

/// Polls until amdgpu TTM delayed-destroy reflects `freed_bytes` (within `slack_bytes`) or
/// `cap_ms` expires, sleeping `step_ms` between probes.
///
/// `probe` returns `(checked_free_bytes, optional_hip_free_bytes)` — mirroring
/// `wait_vram_freed_settled` in `src/gpu/static_placement.hip`.
pub fn wait_vram_freed_settled<F>(
    free_before: u64,
    freed_bytes: u64,
    cfg: TtmSettleConfig,
    mut probe: F,
) -> TtmSettleOutcome
where
    F: FnMut() -> (u64, Option<u64>),
{
    if freed_bytes == 0 {
        return TtmSettleOutcome {
            settled: true,
            final_free_bytes: free_before,
            goal_bytes: free_before,
            polls: 0,
            elapsed_ms: 0,
        };
    }
    let min_gain = freed_bytes.saturating_sub(cfg.slack_bytes);
    let target = free_before.saturating_add(min_gain);
    let start = Instant::now();
    let deadline = start + Duration::from_millis(cfg.cap_ms);
    let step = Duration::from_millis(cfg.step_ms);
    let mut polls = 0u32;

    loop {
        polls += 1;
        let (fb, hip_fb) = probe();
        let goal = match hip_fb {
            Some(h) => h.min(target),
            None => target,
        };
        if fb >= goal {
            return TtmSettleOutcome {
                settled: true,
                final_free_bytes: fb,
                goal_bytes: goal,
                polls,
                elapsed_ms: start.elapsed().as_millis() as u64,
            };
        }
        if Instant::now() >= deadline {
            return TtmSettleOutcome {
                settled: false,
                final_free_bytes: fb,
                goal_bytes: goal,
                polls,
                elapsed_ms: start.elapsed().as_millis() as u64,
            };
        }
        if !step.is_zero() {
            thread::sleep(step);
        }
    }
}

// ================================================================================================
// 2. Elastic VRAM shrink / grow planner & lazy fallback refill queue
// ================================================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticShrinkDecision {
    pub drop_bonus: bool,
    pub target_bytes: u64,
    pub freed_slab_bytes: u64,
    pub keep_slots: u64,
    pub new_active_slots: u64,
    pub hit_floor: bool,
    pub shrunk: bool,
}

/// Plans Pass-1 shrink for a single device given its current committed segments (in address order).
/// Mirrors Pass 1 of `StaticPlacement::vram_elastic_resize`.
#[allow(clippy::too_many_arguments)]
pub fn plan_elastic_shrink_device(
    free_bytes: u64,
    target_reserve: u64,
    bonus_committed: u64,
    slab_chunks: &[u64],
    cur_slab_bytes: u64,
    full_slots: u64,
    active_slots: u64,
    shadow_slots: u32,
    slot_stride: u64,
) -> ElasticShrinkDecision {
    if free_bytes >= target_reserve || slot_stride == 0 {
        return ElasticShrinkDecision {
            drop_bonus: false,
            target_bytes: cur_slab_bytes,
            freed_slab_bytes: 0,
            keep_slots: active_slots,
            new_active_slots: active_slots,
            hit_floor: false,
            shrunk: false,
        };
    }

    let drop_bonus = bonus_committed > 0;
    let free_after_bonus = free_bytes.saturating_add(bonus_committed);
    if free_after_bonus >= target_reserve {
        return ElasticShrinkDecision {
            drop_bonus,
            target_bytes: cur_slab_bytes,
            freed_slab_bytes: 0,
            keep_slots: active_slots,
            new_active_slots: active_slots,
            hit_floor: false,
            shrunk: drop_bonus,
        };
    }

    let rem_shortfall = target_reserve - free_after_bonus;
    let min_slots = full_slots.min((shadow_slots as u64) + 64);
    let min_bytes = min_slots.saturating_mul(slot_stride).saturating_add(4096);
    let mut target_bytes = cur_slab_bytes;
    let mut freed = 0u64;
    for &chunk_sz in slab_chunks.iter().rev() {
        if freed >= rem_shortfall {
            break;
        }
        if target_bytes < chunk_sz {
            break;
        }
        let next_b = target_bytes - chunk_sz;
        if next_b < min_bytes {
            break;
        }
        target_bytes = next_b;
        freed += chunk_sz;
    }
    let hit_floor = freed < rem_shortfall;
    let keep_slots = min_slots.max(target_bytes.saturating_sub(4096) / slot_stride);
    let new_active_slots = active_slots.min(keep_slots);
    let shrunk = drop_bonus || target_bytes < cur_slab_bytes;

    ElasticShrinkDecision {
        drop_bonus,
        target_bytes,
        freed_slab_bytes: freed,
        keep_slots,
        new_active_slots,
        hit_floor,
        shrunk,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElasticGrowDecision {
    pub should_grow: bool,
    pub cand_bytes: u64,
    pub cand_slots: u64,
}

/// Plans Pass-2 grow for a single device, skipping devices shrunk in Pass 1 (`shrunk_dev[d]`).
/// Mirrors Pass 2 of `StaticPlacement::vram_elastic_resize`.
#[allow(clippy::too_many_arguments)]
pub fn plan_elastic_grow_device(
    shrunk_in_pass1: bool,
    cur_slab_bytes: u64,
    want_full_bytes: u64,
    free_bytes: u64,
    target_reserve: u64,
    granularity: u64,
    full_slots: u64,
    active_slots: u64,
    slot_stride: u64,
) -> ElasticGrowDecision {
    if shrunk_in_pass1
        || cur_slab_bytes >= want_full_bytes
        || free_bytes <= target_reserve
        || slot_stride == 0
    {
        return ElasticGrowDecision {
            should_grow: false,
            cand_bytes: cur_slab_bytes,
            cand_slots: active_slots,
        };
    }
    let avail = free_bytes - target_reserve;
    let gran = granularity.max(1);
    let add_gran = (avail / gran) * gran;
    if add_gran == 0 {
        return ElasticGrowDecision {
            should_grow: false,
            cand_bytes: cur_slab_bytes,
            cand_slots: active_slots,
        };
    }
    let cand_bytes = want_full_bytes.min(cur_slab_bytes.saturating_add(add_gran));
    let cand_slots = full_slots.min(cand_bytes.saturating_sub(4096) / slot_stride);
    if cand_slots <= active_slots && cand_bytes < want_full_bytes {
        return ElasticGrowDecision {
            should_grow: false,
            cand_bytes: cur_slab_bytes,
            cand_slots: active_slots,
        };
    }
    ElasticGrowDecision {
        should_grow: true,
        cand_bytes,
        cand_slots,
    }
}

/// Sorts `(expert_idx, slot)` pairs coldest-first, hottest-last so `.pop()` pops the hottest
/// previously-evicted expert first (matching `push_evicted_sorted` in `static_placement.hip`).
pub fn sort_evicted_coldest_first(
    evs: &mut [(u32, u64)],
    n_layer: u32,
    n_expert: u32,
    heat: Option<&[f32]>,
) {
    evs.sort_by(|a, b| {
        let ma = is_v41_massive_expert(n_layer, n_expert, a.0);
        let mb = is_v41_massive_expert(n_layer, n_expert, b.0);
        ma.cmp(&mb)
            .then_with(|| {
                if let Some(h) = heat {
                    let ha = h.get(a.0 as usize).copied().unwrap_or(0.0);
                    let hb = h.get(b.0 as usize).copied().unwrap_or(0.0);
                    ha.total_cmp(&hb)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.0.cmp(&a.0))
    });
}

/// Lazy pooled refill queue for Pass-2 elastic regrowth: drains `evicted` (LIFO hottest-first)
/// and lazily builds `fallback_cands` only once `evicted` is exhausted.
#[derive(Clone, Debug, Default)]
pub struct ElasticRefillQueue {
    evicted: Vec<u32>,
    fallback_built: bool,
    fallback_cands: Vec<u32>,
}

impl ElasticRefillQueue {
    pub fn new(evicted: Vec<u32>) -> Self {
        Self {
            evicted,
            fallback_built: false,
            fallback_cands: Vec::new(),
        }
    }

    pub fn into_evicted(self) -> Vec<u32> {
        self.evicted
    }

    pub fn fallback_was_built(&self) -> bool {
        self.fallback_built
    }

    /// Pops the next eligible pooled non-resident expert index.
    /// `is_eligible(idx)` must return true iff `idx < n_total && !resident(idx) && in_pool(idx)`.
    pub fn pop_next<F>(
        &mut self,
        n_layer: u32,
        n_expert: u32,
        heat: Option<&[f32]>,
        mut is_eligible: F,
    ) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        let n_total = (n_layer as usize).saturating_mul(n_expert as usize) as u32;
        while let Some(cand) = self.evicted.pop() {
            if cand < n_total && is_eligible(cand) {
                return Some(cand);
            }
        }
        if !self.fallback_built {
            self.fallback_built = true;
            self.fallback_cands.clear();
            for idx in 0..n_total {
                if is_eligible(idx) {
                    self.fallback_cands.push(idx);
                }
            }
            self.fallback_cands.sort_by(|&a, &b| {
                let ma = is_v41_massive_expert(n_layer, n_expert, a);
                let mb = is_v41_massive_expert(n_layer, n_expert, b);
                ma.cmp(&mb)
                    .then_with(|| {
                        if let Some(h) = heat {
                            let ha = h.get(a as usize).copied().unwrap_or(0.0);
                            let hb = h.get(b as usize).copied().unwrap_or(0.0);
                            ha.total_cmp(&hb)
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    })
                    .then_with(|| b.cmp(&a))
            });
        }
        while let Some(cand) = self.fallback_cands.pop() {
            if cand < n_total && is_eligible(cand) {
                return Some(cand);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ElasticDeviceSnapshot {
    pub device: i32,
    pub mapped_bytes: u64,
    pub full_bytes: u64,
    pub free_bytes: u64,
    pub active_slots: u64,
    pub full_slots: u64,
}

/// Builds `aff_core::VramElasticStatus` matching `StaticPlacement::build_vram_elastic_status_locked`.
pub fn build_elastic_status(
    enabled: bool,
    reserve_mib: i64,
    device: i32,
    tp_parts: u32,
    shadow_slots: u32,
    devices: &[ElasticDeviceSnapshot],
    note: &str,
) -> VramElasticStatus {
    let mut st = VramElasticStatus {
        enabled,
        reserve_mib,
        device,
        note: note.to_owned(),
        ..VramElasticStatus::default()
    };
    if devices.is_empty() {
        return st;
    }

    let sh = shadow_slots as u64;
    let mut cache_bytes = 0u64;
    let mut cache_full_bytes = 0u64;
    let mut min_usable = u64::MAX;
    let mut sum_usable = 0u64;
    let mut min_full = u64::MAX;
    let mut sum_full = 0u64;
    let mut min_free_mib = u64::MAX;

    st.per_device.reserve(devices.len());
    for d in devices {
        let usable_act = if d.active_slots > sh {
            d.active_slots - sh
        } else if sh > 0 {
            0
        } else {
            d.active_slots
        };
        let usable_full = if d.full_slots > sh {
            d.full_slots - sh
        } else if sh > 0 {
            0
        } else {
            d.full_slots
        };
        let ds = VramElasticDeviceStatus {
            device: d.device,
            mapped_mib: d.mapped_bytes >> 20,
            full_mib: d.full_bytes >> 20,
            free_mib: d.free_bytes >> 20,
            slots: usable_act,
            slots_full: usable_full,
        };
        cache_bytes = cache_bytes.saturating_add(d.mapped_bytes);
        cache_full_bytes = cache_full_bytes.saturating_add(d.full_bytes);
        min_usable = min_usable.min(usable_act);
        sum_usable = sum_usable.saturating_add(usable_act);
        min_full = min_full.min(usable_full);
        sum_full = sum_full.saturating_add(usable_full);
        min_free_mib = min_free_mib.min(ds.free_mib);
        st.per_device.push(ds);
    }

    st.expert_cache_mib = cache_bytes >> 20;
    st.expert_cache_full_mib = cache_full_bytes >> 20;
    st.expert_slots = if tp_parts > 1 { min_usable } else { sum_usable };
    st.expert_slots_full = if tp_parts > 1 { min_full } else { sum_full };
    st.vram_free_mib = min_free_mib;
    if device >= 0 && (device as usize) < st.per_device.len() {
        st.vram_free_on_device_mib = st.per_device[device as usize].free_mib;
    }
    st
}

// ================================================================================================
// 3. `vram_loan` tail carving, slot partitioning, and decode admission policy
// ================================================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoanBand {
    pub addr: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoanTailSpec {
    pub base_addr: usize,
    pub total_bytes: usize,
    pub guard_bytes: usize,
}

/// Computes non-overlapping 256-byte-aligned idle prefill tail bands above each arena's decode
/// guard (matching `DenseGpu::vram_loan_ranges`).
pub fn compute_loan_tail_ranges(specs: &[LoanTailSpec]) -> Vec<LoanBand> {
    let mut out: Vec<LoanBand> = Vec::with_capacity(specs.len());
    for s in specs {
        if s.base_addr == 0 || s.total_bytes <= s.guard_bytes {
            continue;
        }
        let off = align256(s.guard_bytes);
        if s.total_bytes <= off {
            continue;
        }
        let la = s.base_addr.saturating_add(off);
        let lb = s.base_addr.saturating_add(s.total_bytes);
        let overlaps = out
            .iter()
            .any(|ex| la < ex.addr.saturating_add(ex.bytes) && lb > ex.addr);
        if overlaps {
            continue;
        }
        let avail = (s.total_bytes - off) & !255usize;
        if avail > 0 {
            out.push(LoanBand {
                addr: la,
                bytes: avail,
            });
        }
    }
    out
}

/// Carves 256-byte-aligned loan slots of size `slot_stride` from `ranges`, skipping any
/// decode-active `exclusions` bands (matching `StaticPlacement::set_vram_loan_ranges`).
pub fn partition_loan_slots(
    ranges: &[LoanBand],
    exclusions: &[LoanBand],
    slot_stride: usize,
) -> Vec<usize> {
    if slot_stride == 0 {
        return Vec::new();
    }
    let ss = align256(slot_stride);
    let mut excl: Vec<(usize, usize)> = exclusions
        .iter()
        .filter(|e| e.addr != 0 && e.bytes > 0)
        .map(|e| (e.addr, e.addr.saturating_add(e.bytes)))
        .collect();
    excl.sort_unstable_by_key(|e| e.0);

    let mut slots = Vec::new();
    for r in ranges {
        if r.addr == 0 || r.bytes < ss {
            continue;
        }
        let mut cur = align256(r.addr);
        let end = r.addr.saturating_add(r.bytes) & !255usize;
        while cur.saturating_add(ss) <= end {
            let mut skipped = false;
            for &(elo, ehi) in &excl {
                if cur < ehi && cur.saturating_add(ss) > elo {
                    cur = align256(ehi);
                    skipped = true;
                    break;
                }
            }
            if skipped {
                continue;
            }
            slots.push(cur);
            cur = cur.saturating_add(ss);
        }
    }
    slots
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoanSlotState {
    pub owner: u32,
    pub published: bool,
    pub copying: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct LoanAdmissionInput {
    pub tick: u64,
    pub primary_copying: bool,
    pub free_slab_len: usize,
    pub shadow_slots: u32,
    pub hysteresis: f32,
    pub min_gain: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoanAdmissionDecision {
    Skip,
    AdmitFree { expert_idx: u32 },
    EvictAndAdmit { slot_index: usize, old_expert: u32, new_expert: u32 },
}

/// Hoisted `vram_loan` decode admission & eviction policy (mirrors `StaticPlacement::loan_tick_admit`).
pub fn decide_loan_admission<F>(
    input: LoanAdmissionInput,
    slots: &[LoanSlotState],
    heat: &[f32],
    mut is_candidate: F,
) -> LoanAdmissionDecision
where
    F: FnMut(u32) -> bool,
{
    let min_free_slab = (input.shadow_slots as usize / 2).max(2);
    if input.primary_copying || input.free_slab_len < min_free_slab || slots.is_empty() {
        return LoanAdmissionDecision::Skip;
    }

    let n_free = slots
        .iter()
        .filter(|s| !s.copying && !s.published)
        .count();
    if n_free > 0 {
        if (input.tick & 7) != 0 {
            return LoanAdmissionDecision::Skip;
        }
        let mut best_idx = u32::MAX;
        let mut best_h = 0.0f32;
        for (idx, &h) in heat.iter().enumerate() {
            if h <= 0.0 || !is_candidate(idx as u32) {
                continue;
            }
            if best_idx == u32::MAX || h > best_h {
                best_idx = idx as u32;
                best_h = h;
            }
        }
        if best_idx != u32::MAX {
            LoanAdmissionDecision::AdmitFree {
                expert_idx: best_idx,
            }
        } else {
            LoanAdmissionDecision::Skip
        }
    } else {
        if (input.tick & 31) != 0 {
            return LoanAdmissionDecision::Skip;
        }
        let mut cold_slot: Option<(usize, u32, f32)> = None;
        for (si, ls) in slots.iter().enumerate() {
            if !ls.published || (ls.owner as usize) >= heat.len() {
                continue;
            }
            let h = heat[ls.owner as usize];
            if cold_slot.is_none_or(|(_, _, ch)| h < ch) {
                cold_slot = Some((si, ls.owner, h));
            }
        }
        let Some((slot_index, old_expert, cold_h)) = cold_slot else {
            return LoanAdmissionDecision::Skip;
        };
        let mut hot_idx = u32::MAX;
        let mut hot_h = cold_h * input.hysteresis + input.min_gain;
        for (idx, &h) in heat.iter().enumerate() {
            if h <= 0.0 || !is_candidate(idx as u32) {
                continue;
            }
            if h > hot_h {
                hot_h = h;
                hot_idx = idx as u32;
            }
        }
        if hot_idx != u32::MAX {
            LoanAdmissionDecision::EvictAndAdmit {
                slot_index,
                old_expert,
                new_expert: hot_idx,
            }
        } else {
            LoanAdmissionDecision::Skip
        }
    }
}

// ================================================================================================
// 4. Startup VRAM / slab budget calculator & host pool full-vs-partial policy
// ================================================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartupDeviceVram {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartupBudgetInput {
    pub budget_gib_per_gpu: f64,
    pub headroom_mib: f64,
    pub slot_stride: u64,
    pub shadow_slots: u32,
    pub prefill_stage_slots: u32,
    pub codebook_bytes: u64,
    pub tp_parts: u32,
    pub total_experts: u64,
    pub bonus_slab_enabled: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartupSlabBudget {
    pub reserve_bytes: Vec<u64>,
    pub raw_per_gpu: Vec<u64>,
    pub per_gpu_slots: Vec<u64>,
    pub bonus_slots: Vec<u64>,
    pub total_resident_slots: u64,
    pub engine_after_bytes: u64,
}

/// Computes startup per-GPU slab sizes, driver reserve bytes, and asymmetric bonus slab slots
/// matching `StaticPlacement::init` in `src/gpu/static_placement.hip`.
pub fn compute_startup_slab_budget(
    devices: &[StartupDeviceVram],
    inp: StartupBudgetInput,
) -> StartupSlabBudget {
    let n_dev = devices.len();
    if n_dev == 0 || inp.slot_stride == 0 {
        return StartupSlabBudget {
            reserve_bytes: vec![0; n_dev],
            raw_per_gpu: vec![0; n_dev],
            per_gpu_slots: vec![0; n_dev],
            bonus_slots: vec![0; n_dev],
            total_resident_slots: 0,
            engine_after_bytes: 0,
        };
    }

    let want = (inp.budget_gib_per_gpu.max(0.0) * 1_073_741_824.0) as u64;
    let engine_after = ((inp.shadow_slots as u64) + (inp.prefill_stage_slots as u64))
        .saturating_mul(inp.slot_stride)
        .saturating_add(inp.codebook_bytes)
        .saturating_add(4096);

    let mut reserve_bytes = Vec::with_capacity(n_dev);
    let mut raw_per_gpu = Vec::with_capacity(n_dev);
    let mut total_slots = 0u64;

    for (i, d) in devices.iter().enumerate() {
        let keep = if inp.headroom_mib > 0.0 {
            (inp.headroom_mib * 1_048_576.0) as u64
        } else {
            ((d.total_bytes as f64) * K_DRIVER_HEADROOM_FRAC) as u64
        };
        reserve_bytes.push(keep);
        let avail = d.free_bytes.saturating_sub(keep.saturating_add(engine_after));
        let cap = want.min(avail);
        let slots = cap / inp.slot_stride;
        raw_per_gpu.push(slots);
        if inp.tp_parts > 1 {
            total_slots = if i == 0 { slots } else { total_slots.min(slots) };
        } else {
            total_slots = total_slots.saturating_add(slots);
        }
    }

    let mut per_gpu_slots = raw_per_gpu.clone();
    if inp.tp_parts > 1 {
        total_slots = total_slots.min(inp.total_experts);
        for s in &mut per_gpu_slots {
            *s = total_slots;
        }
    } else if n_dev == 1 {
        total_slots = total_slots.min(inp.total_experts);
        per_gpu_slots[0] = total_slots;
    }

    let n_resident = total_slots.min(inp.total_experts);
    let mut bonus_slots = vec![0u64; n_dev];
    if inp.bonus_slab_enabled && inp.tp_parts > 1 && n_resident < inp.total_experts {
        let missing = inp.total_experts - n_resident;
        for (i, &raw) in raw_per_gpu.iter().enumerate() {
            if raw > total_slots {
                bonus_slots[i] = (raw - total_slots).min(missing);
            }
        }
    }

    StartupSlabBudget {
        reserve_bytes,
        raw_per_gpu,
        per_gpu_slots,
        bonus_slots,
        total_resident_slots: n_resident,
        engine_after_bytes: engine_after,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostPoolBudgetDecision {
    pub budget_bytes: u64,
    pub effective_budget_bytes: u64,
    pub want_full_pool: bool,
    pub n_stage_slots: u64,
}

/// Computes the byte stride of one TP shard for `layer` under a `parts`-way split,
/// matching `expert_shard_layout` in `src/gpu/expert_kernel.hip` and `AFF_MXFP4` geometry.
/// Returns `None` if `parts < 1`, dimensions do not divide, or a matrix quant is unknown.
pub fn compute_layer_shard_stride(layer: &AffLayerDesc, parts: u32) -> Option<u64> {
    if parts < 1 {
        return None;
    }
    const K_EK: u64 = 64;
    let p = parts as u64;
    let ms = [&layer.gate, &layer.up, &layer.down];
    let mut off = 0u64;
    for (i, m) in ms.iter().enumerate() {
        let rows = m.rows;
        let cols = m.cols;
        let (rs, cs) = if i == 2 {
            if cols % (K_EK * p) != 0 {
                return None;
            }
            let cs = cols / p;
            if cs % K_EK != 0 {
                return None;
            }
            (rows, cs)
        } else {
            if rows % p != 0 {
                return None;
            }
            (rows / p, cols)
        };
        let q = AffQuant::from_u32(m.quant)?;
        let n = rs.checked_mul(cs)?;
        let data_bytes = quant_data_bytes(q, n);
        let scale_bytes = quant_scale_bytes(q, n);
        let rscale_bytes = quant_row_scale_bytes(q, rs);
        off = align_up(off + data_bytes, 256);
        off = align_up(off + scale_bytes, 256);
        off = align_up(off + rscale_bytes, 256);
    }
    Some(off)
}

/// Computes per-layer host-pool RAM stride (`tp_parts * shard_stride` when all layers can be
/// TP-sharded across `tp_parts > 1` devices, or `layer.stride` otherwise).
pub fn compute_layer_out_strides(layers: &[AffLayerDesc], tp_parts: u32) -> Vec<u64> {
    if tp_parts > 1 {
        let mut sharded = Vec::with_capacity(layers.len());
        let mut ok = true;
        for l in layers {
            if let Some(s) = compute_layer_shard_stride(l, tp_parts) {
                sharded.push(s.saturating_mul(tp_parts as u64));
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return sharded;
        }
    }
    layers.iter().map(|l| l.stride).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabClassSpec {
    pub base_bytes: u64,
    pub slot_stride: u64,
    pub full_slots: u64,
    pub active_slots: u64,
    pub shadow_slots: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticClassShrinkDecision {
    pub drop_bonus: bool,
    pub target_bytes: u64,
    pub freed_slab_bytes: u64,
    pub keep_slots: Vec<u64>,
    pub new_active_slots: Vec<u64>,
    pub hit_floor: bool,
    pub shrunk: bool,
}

/// Plans Pass-1 tail shrink across `K` contiguous size classes in a single `VirtualSpan`.
/// When `classes.len() == 1`, matches `plan_elastic_shrink_device` identically.
#[allow(clippy::too_many_arguments)]
pub fn plan_elastic_shrink_device_classes(
    free_bytes: u64,
    target_reserve: u64,
    bonus_committed: u64,
    slab_chunks: &[u64],
    cur_slab_bytes: u64,
    classes: &[SlabClassSpec],
) -> ElasticClassShrinkDecision {
    let keep_cur: Vec<u64> = classes.iter().map(|c| c.active_slots).collect();
    if classes.is_empty() {
        return ElasticClassShrinkDecision {
            drop_bonus: false,
            target_bytes: cur_slab_bytes,
            freed_slab_bytes: 0,
            keep_slots: Vec::new(),
            new_active_slots: Vec::new(),
            hit_floor: false,
            shrunk: false,
        };
    }
    if classes.len() == 1 {
        let c = classes[0];
        let d = plan_elastic_shrink_device(
            free_bytes,
            target_reserve,
            bonus_committed,
            slab_chunks,
            cur_slab_bytes,
            c.full_slots,
            c.active_slots,
            c.shadow_slots,
            c.slot_stride,
        );
        return ElasticClassShrinkDecision {
            drop_bonus: d.drop_bonus,
            target_bytes: d.target_bytes,
            freed_slab_bytes: d.freed_slab_bytes,
            keep_slots: vec![d.keep_slots],
            new_active_slots: vec![d.new_active_slots],
            hit_floor: d.hit_floor,
            shrunk: d.shrunk,
        };
    }

    if free_bytes >= target_reserve || classes.iter().any(|c| c.slot_stride == 0) {
        return ElasticClassShrinkDecision {
            drop_bonus: false,
            target_bytes: cur_slab_bytes,
            freed_slab_bytes: 0,
            keep_slots: keep_cur.clone(),
            new_active_slots: keep_cur,
            hit_floor: false,
            shrunk: false,
        };
    }

    let drop_bonus = bonus_committed > 0;
    let free_after_bonus = free_bytes.saturating_add(bonus_committed);
    if free_after_bonus >= target_reserve {
        return ElasticClassShrinkDecision {
            drop_bonus,
            target_bytes: cur_slab_bytes,
            freed_slab_bytes: 0,
            keep_slots: keep_cur.clone(),
            new_active_slots: keep_cur,
            hit_floor: false,
            shrunk: drop_bonus,
        };
    }

    let rem_shortfall = target_reserve - free_after_bonus;
    let c0 = classes[0];
    let min_slots0 = c0.full_slots.min((c0.shadow_slots as u64) + 64);
    let min_bytes = c0
        .base_bytes
        .saturating_add(min_slots0.saturating_mul(c0.slot_stride))
        .saturating_add(4096)
        .min(cur_slab_bytes);
    let mut target_bytes = cur_slab_bytes;
    let mut freed = 0u64;
    for &chunk_sz in slab_chunks.iter().rev() {
        if freed >= rem_shortfall || target_bytes < chunk_sz {
            break;
        }
        let next_b = target_bytes - chunk_sz;
        if next_b < min_bytes {
            break;
        }
        target_bytes = next_b;
        freed += chunk_sz;
    }
    let hit_floor = freed < rem_shortfall;
    let usable_end = target_bytes.saturating_sub(4096);
    let mut keep_slots = Vec::with_capacity(classes.len());
    let mut new_active_slots = Vec::with_capacity(classes.len());
    for (ci, c) in classes.iter().enumerate() {
        let mut k = if usable_end <= c.base_bytes {
            0
        } else {
            c.full_slots
                .min((usable_end - c.base_bytes) / c.slot_stride)
        };
        if ci == 0 {
            k = k.max(min_slots0.min(c.full_slots));
        }
        keep_slots.push(k);
        new_active_slots.push(c.active_slots.min(k));
    }
    let shrunk = drop_bonus || target_bytes < cur_slab_bytes;

    ElasticClassShrinkDecision {
        drop_bonus,
        target_bytes,
        freed_slab_bytes: freed,
        keep_slots,
        new_active_slots,
        hit_floor,
        shrunk,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticClassGrowDecision {
    pub should_grow: bool,
    pub cand_bytes: u64,
    pub cand_slots: Vec<u64>,
}

/// Plans Pass-2 grow across `K` contiguous size classes in a single `VirtualSpan`.
#[allow(clippy::too_many_arguments)]
pub fn plan_elastic_grow_device_classes(
    shrunk_in_pass1: bool,
    cur_slab_bytes: u64,
    want_full_bytes: u64,
    free_bytes: u64,
    target_reserve: u64,
    granularity: u64,
    classes: &[SlabClassSpec],
) -> ElasticClassGrowDecision {
    let cur_slots: Vec<u64> = classes.iter().map(|c| c.active_slots).collect();
    if shrunk_in_pass1
        || cur_slab_bytes >= want_full_bytes
        || free_bytes <= target_reserve
        || classes.is_empty()
        || classes.iter().any(|c| c.slot_stride == 0)
    {
        return ElasticClassGrowDecision {
            should_grow: false,
            cand_bytes: cur_slab_bytes,
            cand_slots: cur_slots,
        };
    }
    let avail = free_bytes - target_reserve;
    let gran = granularity.max(1);
    let add_gran = (avail / gran) * gran;
    if add_gran == 0 {
        return ElasticClassGrowDecision {
            should_grow: false,
            cand_bytes: cur_slab_bytes,
            cand_slots: cur_slots,
        };
    }
    let cand_bytes = want_full_bytes.min(cur_slab_bytes.saturating_add(add_gran));
    let usable_end = cand_bytes.saturating_sub(4096);
    let cand_slots: Vec<u64> = classes
        .iter()
        .map(|c| {
            if usable_end <= c.base_bytes {
                0
            } else {
                c.full_slots
                    .min((usable_end - c.base_bytes) / c.slot_stride)
            }
        })
        .collect();
    let any_new = cand_slots
        .iter()
        .zip(cur_slots.iter())
        .any(|(&n, &o)| n > o);
    if !any_new && cand_bytes < want_full_bytes {
        return ElasticClassGrowDecision {
            should_grow: false,
            cand_bytes: cur_slab_bytes,
            cand_slots: cur_slots,
        };
    }
    ElasticClassGrowDecision {
        should_grow: true,
        cand_bytes,
        cand_slots,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartupClassBudget {
    pub cls_strides: Vec<u64>,
    pub layer_cls: Vec<usize>,
    pub cls_shadow_slots: Vec<u32>,
    pub cls_resident_slots: Vec<u64>,
    pub cls_base_bytes: Vec<u64>,
    pub reserve_bytes: Vec<u64>,
    pub total_resident_slots: u64,
    pub total_slab_bytes: u64,
    pub engine_after_bytes: u64,
}

/// Popularity-first greedy startup sizing across `K` size classes (`1 <= K`).
#[allow(clippy::too_many_arguments)]
pub fn compute_startup_slab_budget_classes(
    devices: &[StartupDeviceVram],
    layer_slot_strides: &[u64],
    order: &[u32],
    n_expert: u32,
    budget_gib_per_gpu: f64,
    headroom_mib: f64,
    shadow_slots: u32,
    prefill_stage_slots: u32,
    codebook_bytes: u64,
    tp_parts: u32,
) -> StartupClassBudget {
    let n_dev = devices.len();
    let n_layer = layer_slot_strides.len();
    if n_dev == 0 || n_layer == 0 || n_expert == 0 || layer_slot_strides.contains(&0) {
        return StartupClassBudget {
            cls_strides: Vec::new(),
            layer_cls: Vec::new(),
            cls_shadow_slots: Vec::new(),
            cls_resident_slots: Vec::new(),
            cls_base_bytes: Vec::new(),
            reserve_bytes: vec![0; n_dev],
            total_resident_slots: 0,
            total_slab_bytes: 0,
            engine_after_bytes: 0,
        };
    }

    let mut cls_strides: Vec<u64> = Vec::new();
    let mut layer_cls = vec![0usize; n_layer];
    for (l, &s) in layer_slot_strides.iter().enumerate() {
        if let Some(pos) = cls_strides.iter().position(|&x| x == s) {
            layer_cls[l] = pos;
        } else {
            layer_cls[l] = cls_strides.len();
            cls_strides.push(s);
        }
    }
    let k_cls = cls_strides.len();
    let max_slot_stride = cls_strides.iter().copied().max().unwrap_or(0);
    let min_slot_stride = cls_strides.iter().copied().min().unwrap_or(0);
    let cls_shadow_slots: Vec<u32> = if shadow_slots == 0 {
        vec![0; k_cls]
    } else if k_cls == 1 {
        vec![shadow_slots]
    } else {
        let per = (shadow_slots / k_cls as u32).max(2).min(shadow_slots);
        vec![per; k_cls]
    };
    let shadow_bytes: u64 = cls_shadow_slots
        .iter()
        .zip(cls_strides.iter())
        .map(|(&sh, &st)| (sh as u64).saturating_mul(st))
        .fold(0u64, u64::saturating_add);
    let engine_after = shadow_bytes
        .saturating_add((prefill_stage_slots as u64).saturating_mul(max_slot_stride))
        .saturating_add(codebook_bytes)
        .saturating_add(4096);

    let want = (budget_gib_per_gpu.max(0.0) * 1_073_741_824.0) as u64;
    let mut reserve_bytes = Vec::with_capacity(n_dev);
    let mut card_avail = Vec::with_capacity(n_dev);
    for d in devices {
        let keep = if headroom_mib > 0.0 {
            (headroom_mib * 1_048_576.0) as u64
        } else {
            ((d.total_bytes as f64) * K_DRIVER_HEADROOM_FRAC) as u64
        };
        reserve_bytes.push(keep);
        let avail = d.free_bytes.saturating_sub(keep.saturating_add(engine_after));
        card_avail.push(want.min(avail));
    }

    let mut cls_resident_slots = vec![0u64; k_cls];
    let mut total_resident_slots = 0u64;
    if tp_parts > 1 || n_dev == 1 {
        let shared_budget = if tp_parts > 1 {
            card_avail.iter().copied().min().unwrap_or(0)
        } else {
            card_avail[0]
        };
        let mut used = 0u64;
        for &idx in order {
            let l = (idx / n_expert) as usize;
            if l >= n_layer {
                continue;
            }
            let c = layer_cls[l];
            let cost = cls_strides[c];
            if used.saturating_add(cost) <= shared_budget {
                used += cost;
                cls_resident_slots[c] += 1;
                total_resident_slots += 1;
            } else if used.saturating_add(min_slot_stride) > shared_budget {
                break;
            }
        }
    } else {
        let mut used = vec![0u64; n_dev];
        let mut rr = 0usize;
        for &idx in order {
            let l = (idx / n_expert) as usize;
            if l >= n_layer {
                continue;
            }
            let c = layer_cls[l];
            let cost = cls_strides[c];
            let mut placed = false;
            for _ in 0..n_dev {
                if used[rr].saturating_add(cost) <= card_avail[rr] {
                    used[rr] += cost;
                    cls_resident_slots[c] += 1;
                    total_resident_slots += 1;
                    rr = (rr + 1) % n_dev;
                    placed = true;
                    break;
                }
                rr = (rr + 1) % n_dev;
            }
            if !placed
                && used
                    .iter()
                    .zip(card_avail.iter())
                    .all(|(&u, &a)| u.saturating_add(min_slot_stride) > a)
            {
                break;
            }
        }
    }

    let mut cls_base_bytes = Vec::with_capacity(k_cls);
    let mut cur = 0u64;
    for c in 0..k_cls {
        cls_base_bytes.push(cur);
        let slots = cls_resident_slots[c] + (cls_shadow_slots[c] as u64);
        cur = cur.saturating_add(slots.saturating_mul(cls_strides[c]));
    }
    let total_slab_bytes = cur.saturating_add(4096);

    StartupClassBudget {
        cls_strides,
        layer_cls,
        cls_shadow_slots,
        cls_resident_slots,
        cls_base_bytes,
        reserve_bytes,
        total_resident_slots,
        total_slab_bytes,
        engine_after_bytes: engine_after,
    }
}

/// Computes host pool byte budget and whether immutable full-pool mode (`AFF_POOL_FULL` /
/// `--vram-elastic`) is satisfied for heterogeneous per-layer `layer_out_strides`.
#[allow(clippy::too_many_arguments)]
pub fn decide_host_pool_budget_layered(
    avail_bytes: u64,
    reserve_bytes: u64,
    explicit_mib: f64,
    pool_full_env: bool,
    vram_elastic: bool,
    resident_experts: u64,
    total_experts: u64,
    n_expert: u32,
    layer_out_strides: &[u64],
) -> HostPoolBudgetDecision {
    let ceiling = avail_bytes.saturating_sub(reserve_bytes);
    let budget_bytes = if explicit_mib > 0.0 {
        (explicit_mib * 1_048_576.0) as u64
    } else {
        ceiling
    };
    let effective_budget_bytes = if reserve_bytes > 0 && ceiling > 0 && budget_bytes > ceiling {
        ceiling
    } else {
        budget_bytes
    };
    let full_need: u64 = layer_out_strides
        .iter()
        .map(|&s| (n_expert as u64).saturating_mul(s))
        .fold(0u64, u64::saturating_add);
    let want_full_pool = (pool_full_env || vram_elastic)
        && (vram_elastic || resident_experts < total_experts)
        && effective_budget_bytes >= full_need;
    let n_stage_slots = if want_full_pool { 0 } else { n_expert as u64 };
    HostPoolBudgetDecision {
        budget_bytes,
        effective_budget_bytes,
        want_full_pool,
        n_stage_slots,
    }
}

/// Computes host pool byte budget and whether immutable full-pool mode (`AFF_POOL_FULL` /
/// `--vram-elastic`) is satisfied, matching `tools/affinity.cpp`.
#[allow(clippy::too_many_arguments)]
pub fn decide_host_pool_budget(
    avail_bytes: u64,
    reserve_bytes: u64,
    explicit_mib: f64,
    pool_full_env: bool,
    vram_elastic: bool,
    resident_experts: u64,
    total_experts: u64,
    n_expert: u32,
    pool_out_stride: u64,
) -> HostPoolBudgetDecision {
    let ceiling = avail_bytes.saturating_sub(reserve_bytes);
    let budget_bytes = if explicit_mib > 0.0 {
        (explicit_mib * 1_048_576.0) as u64
    } else {
        ceiling
    };
    let effective_budget_bytes = if reserve_bytes > 0 && ceiling > 0 && budget_bytes > ceiling {
        ceiling
    } else {
        budget_bytes
    };
    let full_need = total_experts.saturating_mul(pool_out_stride);
    let want_full_pool = (pool_full_env || vram_elastic)
        && (vram_elastic || resident_experts < total_experts)
        && effective_budget_bytes >= full_need;
    let n_stage_slots = if want_full_pool { 0 } else { n_expert as u64 };
    HostPoolBudgetDecision {
        budget_bytes,
        effective_budget_bytes,
        want_full_pool,
        n_stage_slots,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttm_settle_poller_handles_delayed_free_and_timeout() {
        let mut step = 0u64;
        let out = wait_vram_freed_settled(
            1000 << 20,
            512 << 20,
            TtmSettleConfig {
                slack_bytes: 16 << 20,
                step_ms: 0,
                cap_ms: 200,
            },
            || {
                step += 1;
                let fb = if step < 3 {
                    1100 << 20
                } else {
                    1500 << 20
                };
                (fb, Some(1512 << 20))
            },
        );
        assert!(out.settled);
        assert_eq!(out.polls, 3);
        assert_eq!(out.final_free_bytes, 1500 << 20);

        let timed_out = wait_vram_freed_settled(
            1000 << 20,
            512 << 20,
            TtmSettleConfig {
                slack_bytes: 16 << 20,
                step_ms: 1,
                cap_ms: 5,
            },
            || (1050 << 20, Some(1512 << 20)),
        );
        assert!(!timed_out.settled);
        assert!(timed_out.polls >= 1);
    }

    #[test]
    fn elastic_shrink_grow_and_shrunk_dev_skip() {
        let ss = 4u64 << 20;
        let chunks = vec![512 << 20; 4]; // 2048 MiB
        let cur_bytes = 2048 << 20;
        let full_slots = (cur_bytes - 4096) / ss;

        let s = plan_elastic_shrink_device(
            200 << 20,
            1000 << 20,
            0,
            &chunks,
            cur_bytes,
            full_slots,
            full_slots,
            16,
            ss,
        );
        assert!(s.shrunk);
        assert!(!s.hit_floor);
        assert_eq!(s.freed_slab_bytes, 1024 << 20);
        assert_eq!(s.target_bytes, 1024 << 20);

        // Pass 2 must skip device when shrunk_in_pass1 == true.
        let g_skip = plan_elastic_grow_device(
            true,
            s.target_bytes,
            cur_bytes,
            1500 << 20,
            1000 << 20,
            2 << 20,
            full_slots,
            s.new_active_slots,
            ss,
        );
        assert!(!g_skip.should_grow);

        // When not shrunk in Pass 1 and headroom exists, grow commits aligned delta.
        let g_ok = plan_elastic_grow_device(
            false,
            s.target_bytes,
            cur_bytes,
            1600 << 20,
            1000 << 20,
            2 << 20,
            full_slots,
            s.new_active_slots,
            ss,
        );
        assert!(g_ok.should_grow);
        assert_eq!(g_ok.cand_bytes, (1024 + 600) << 20);
    }

    #[test]
    fn elastic_refill_queue_drains_evicted_then_lazily_builds_fallback() {
        let mut evs = vec![(1u32, 10u64), (2, 11), (3, 12)];
        let heat = [0.0f32, 5.0, 1.0, 9.0, 12.0, 3.0];
        sort_evicted_coldest_first(&mut evs, 1, 6, Some(&heat));
        let evicted_ids: Vec<u32> = evs.iter().map(|x| x.0).collect();
        let mut q = ElasticRefillQueue::new(evicted_ids);

        assert!(!q.fallback_was_built());
        assert_eq!(q.pop_next(1, 6, Some(&heat), |_| true), Some(3));
        assert!(!q.fallback_was_built());
        assert_eq!(q.pop_next(1, 6, Some(&heat), |_| true), Some(1));
        assert_eq!(q.pop_next(1, 6, Some(&heat), |_| true), Some(2));
        // Evicted exhausted -> lazily builds fallback_cands sorted hottest-last.
        let next = q.pop_next(1, 6, Some(&heat), |idx| idx == 4 || idx == 5);
        assert!(q.fallback_was_built());
        assert_eq!(next, Some(4));
        assert_eq!(
            q.pop_next(1, 6, Some(&heat), |idx| idx == 4 || idx == 5),
            Some(5)
        );
        assert_eq!(
            q.pop_next(1, 6, Some(&heat), |idx| idx == 4 || idx == 5),
            None
        );
    }

    #[test]
    fn vram_loan_tail_partition_and_admission() {
        let tails = compute_loan_tail_ranges(&[
            LoanTailSpec {
                base_addr: 0x1000_0000,
                total_bytes: 128 << 20,
                guard_bytes: K_LOAN_GUARD,
            },
            // Overlapping range is rejected.
            LoanTailSpec {
                base_addr: 0x1400_0000,
                total_bytes: 32 << 20,
                guard_bytes: 0,
            },
        ]);
        assert_eq!(tails.len(), 1);
        assert_eq!(tails[0].bytes, 64 << 20);

        let excl = [LoanBand {
            addr: tails[0].addr + (8 << 20),
            bytes: 4 << 20,
        }];
        let slots = partition_loan_slots(&tails, &excl, 4 << 20);
        // 64 MiB minus 4 MiB excluded at [8..12) MiB -> 15 slots of 4 MiB.
        assert_eq!(slots.len(), 15);
        assert!(slots.iter().all(|&a| a % 256 == 0));

        // Admission yields when primary mover is copying or free_slab < shadow/2.
        let slot_states = [
            LoanSlotState {
                owner: u32::MAX,
                published: false,
                copying: false,
            },
            LoanSlotState {
                owner: 1,
                published: true,
                copying: false,
            },
        ];
        let heat = [0.0f32, 1.0, 5.0, 8.0];
        let skip = decide_loan_admission(
            LoanAdmissionInput {
                tick: 8,
                primary_copying: true,
                free_slab_len: 8,
                shadow_slots: 8,
                hysteresis: 1.25,
                min_gain: 1.5,
            },
            &slot_states,
            &heat,
            |_| true,
        );
        assert_eq!(skip, LoanAdmissionDecision::Skip);

        let admit = decide_loan_admission(
            LoanAdmissionInput {
                tick: 8,
                primary_copying: false,
                free_slab_len: 8,
                shadow_slots: 8,
                hysteresis: 1.25,
                min_gain: 1.5,
            },
            &slot_states,
            &heat,
            |idx| idx != 1,
        );
        assert_eq!(admit, LoanAdmissionDecision::AdmitFree { expert_idx: 3 });

        let full_slots = [LoanSlotState {
            owner: 1,
            published: true,
            copying: false,
        }];
        let evict = decide_loan_admission(
            LoanAdmissionInput {
                tick: 32,
                primary_copying: false,
                free_slab_len: 8,
                shadow_slots: 8,
                hysteresis: 1.25,
                min_gain: 1.5,
            },
            &full_slots,
            &heat,
            |idx| idx != 1,
        );
        assert_eq!(
            evict,
            LoanAdmissionDecision::EvictAndAdmit {
                slot_index: 0,
                old_expert: 1,
                new_expert: 3
            }
        );
    }

    #[test]
    fn startup_slab_budget_and_host_pool_decision() {
        let devs = [
            StartupDeviceVram {
                free_bytes: 20 << 30,
                total_bytes: 32 << 30,
            },
            StartupDeviceVram {
                free_bytes: 22 << 30,
                total_bytes: 32 << 30,
            },
        ];
        let b = compute_startup_slab_budget(
            &devs,
            StartupBudgetInput {
                budget_gib_per_gpu: 30.0,
                headroom_mib: 0.0,
                slot_stride: 4 << 20,
                shadow_slots: 16,
                prefill_stage_slots: 0,
                codebook_bytes: 8192,
                tp_parts: 2,
                total_experts: 11008,
                bonus_slab_enabled: true,
            },
        );
        assert_eq!(b.per_gpu_slots[0], b.per_gpu_slots[1]);
        assert_eq!(b.bonus_slots[0], 0);
        assert!(b.bonus_slots[1] > 0);
        assert!(b.total_resident_slots > 4000);

        let hpd = decide_host_pool_budget(
            128 << 30,
            16 << 30,
            0.0,
            true,
            true,
            b.total_resident_slots,
            11008,
            256,
            8 << 20,
        );
        assert!(hpd.want_full_pool);
        assert_eq!(hpd.n_stage_slots, 0);
    }

    #[test]
    fn elastic_status_builder_aggregates_tp_cards() {
        let st = build_elastic_status(
            true,
            2048,
            0,
            2,
            16,
            &[
                ElasticDeviceSnapshot {
                    device: 0,
                    mapped_bytes: 4096 << 20,
                    full_bytes: 8192 << 20,
                    free_bytes: 2100 << 20,
                    active_slots: 1016,
                    full_slots: 2016,
                },
                ElasticDeviceSnapshot {
                    device: 1,
                    mapped_bytes: 8192 << 20,
                    full_bytes: 8192 << 20,
                    free_bytes: 1000 << 20,
                    active_slots: 2016,
                    full_slots: 2016,
                },
            ],
            "",
        );
        assert!(st.enabled);
        assert_eq!(st.expert_slots, 1000);
        assert_eq!(st.expert_slots_full, 2000);
        assert_eq!(st.expert_cache_mib, 12288);
        assert_eq!(st.vram_free_mib, 1000);
        assert_eq!(st.vram_free_on_device_mib, 2100);
        assert_eq!(st.per_device.len(), 2);
    }

    #[test]
    fn heterogeneous_classes_budget_and_elastic_shrink_grow() {
        use aff_core::{compute_expert_layout, AffMatrixDesc, ExpertGeometry};
        let mut g0 = AffMatrixDesc::default();
        let mut u0 = AffMatrixDesc::default();
        let mut d0 = AffMatrixDesc::default();
        let s0 = compute_expert_layout(
            &ExpertGeometry {
                hidden: 2048,
                intermediate: 1024,
                gate_q: AffQuant::Q2P875Q4,
                up_q: AffQuant::Q2P875Q4,
                down_q: AffQuant::Q2P875Q4,
            },
            &mut g0,
            &mut u0,
            &mut d0,
        );
        let mut g1 = AffMatrixDesc::default();
        let mut u1 = AffMatrixDesc::default();
        let mut d1 = AffMatrixDesc::default();
        let s1 = compute_expert_layout(
            &ExpertGeometry {
                hidden: 2048,
                intermediate: 1024,
                gate_q: AffQuant::MxFp4,
                up_q: AffQuant::MxFp4,
                down_q: AffQuant::MxFp4,
            },
            &mut g1,
            &mut u1,
            &mut d1,
        );
        let layers = [
            AffLayerDesc { layer: 0, n_experts: 4, base_off: 0, stride: s0, gate: g0, up: u0, down: d0 },
            AffLayerDesc { layer: 1, n_experts: 4, base_off: 0, stride: s1, gate: g1, up: u1, down: d1 },
        ];
        let out_strides = compute_layer_out_strides(&layers, 2);
        assert_eq!(out_strides.len(), 2);
        assert!(out_strides[1] > out_strides[0]);

        let shard_strides: Vec<u64> = out_strides.iter().map(|&s| s / 2).collect();
        let order: Vec<u32> = vec![4, 5, 0, 1, 6, 2, 7, 3];
        let devs = [
            StartupDeviceVram { free_bytes: 16 << 20, total_bytes: 1 << 30 },
            StartupDeviceVram { free_bytes: 16 << 20, total_bytes: 1 << 30 },
        ];
        let sb = compute_startup_slab_budget_classes(
            &devs,
            &shard_strides,
            &order,
            4,
            1.0,
            1.0,
            2,
            0,
            4096,
            2,
        );
        assert_eq!(sb.cls_strides.len(), 2);
        assert_eq!(sb.layer_cls, vec![0, 1]);
        assert!(sb.total_resident_slots > 0);

        // Elastic shrink across 2 classes from tail.
        let classes = [
            SlabClassSpec {
                base_bytes: 0,
                slot_stride: 4 << 20,
                full_slots: 256,
                active_slots: 256,
                shadow_slots: 8,
            },
            SlabClassSpec {
                base_bytes: 1024 << 20,
                slot_stride: 8 << 20,
                full_slots: 128,
                active_slots: 128,
                shadow_slots: 8,
            },
        ];
        let chunks = vec![512 << 20; 4]; // 2048 MiB
        let cur_bytes = 2048 << 20;
        let dec = plan_elastic_shrink_device_classes(
            200 << 20,
            1000 << 20,
            0,
            &chunks,
            cur_bytes,
            &classes,
        );
        assert!(dec.shrunk);
        assert_eq!(dec.target_bytes, 1024 << 20);
        // Class 1 completely evicted (base == 1024 MiB, usable_end == 1024 MiB - 4096).
        assert_eq!(dec.new_active_slots[1], 0);
        assert_eq!(dec.new_active_slots[0], 255);

        let shrunk_classes = [
            SlabClassSpec { active_slots: dec.new_active_slots[0], ..classes[0] },
            SlabClassSpec { active_slots: dec.new_active_slots[1], ..classes[1] },
        ];
        let grow = plan_elastic_grow_device_classes(
            false,
            dec.target_bytes,
            cur_bytes,
            1600 << 20,
            1000 << 20,
            2 << 20,
            &shrunk_classes,
        );
        assert!(grow.should_grow);
        assert!(grow.cand_slots[1] > 0);

        let hpd = decide_host_pool_budget_layered(
            64 << 20,
            4 << 20,
            0.0,
            true,
            false,
            2,
            8,
            4,
            &out_strides,
        );
        let exact_need: u64 = out_strides.iter().map(|&s| 4 * s).sum();
        assert_eq!(hpd.want_full_pool, hpd.effective_budget_bytes >= exact_need);
    }
}
