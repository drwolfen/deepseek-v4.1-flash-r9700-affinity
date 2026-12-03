//! C ABI FFI shims for Wave 4 (`aff-placement`, `aff-gpu`, instrument, and route_trace callbacks).

use aff_core::instrument::{
    block_record, block_site_name, block_timed, drain_count, drain_max_at, drain_max_ns,
    drain_ns_now, drain_slow, BlockSite,
};
use aff_core::route_trace::RouteTrace;
use aff_gpu::{keepalive_notify_active, GpuKeepalive, KeepalivePingFn};
use aff_placement::policy::{
    decide_host_pool_budget_layered, plan_elastic_grow_device_classes,
    plan_elastic_shrink_device_classes, SlabClassSpec,
};
use aff_placement::{
    compute_startup_slab_budget, is_v41_massive_expert, meminfo_bytes, partition_loan_slots,
    plan_elastic_grow_device, plan_elastic_shrink_device, pretouch_thread_count, ExpertHeat,
    ExpertTier, HeatParams, LoanBand, StartupBudgetInput, StartupDeviceVram,
};
use std::ffi::{c_char, CStr};
use std::slice;
use std::sync::atomic::Ordering;

// ================================================================================================
// 1. ExpertHeat C ABI (100% parity with C++ aff::ExpertHeat / tests/test_expert_heat.cpp)
// ================================================================================================

#[no_mangle]
pub extern "C" fn aff_rust_expert_heat_new() -> *mut ExpertHeat {
    Box::into_raw(Box::new(ExpertHeat::new()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_free(eh: *mut ExpertHeat) {
    if !eh.is_null() {
        drop(Box::from_raw(eh));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_init(
    eh: *mut ExpertHeat,
    n_layer: u32,
    n_expert: u32,
    params: *const HeatParams,
) {
    if eh.is_null() {
        return;
    }
    let p = if params.is_null() {
        HeatParams::default()
    } else {
        *params
    };
    (*eh).init(n_layer, n_expert, p);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_ready(eh: *const ExpertHeat) -> bool {
    !eh.is_null() && (*eh).ready()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_set_tier(
    eh: *mut ExpertHeat,
    idx: u32,
    tier: u8,
) {
    if eh.is_null() {
        return;
    }
    if let Some(t) = ExpertTier::from_u8(tier) {
        (*eh).set_tier(idx, t);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_tier(eh: *const ExpertHeat, idx: u32) -> u8 {
    if eh.is_null() {
        return ExpertTier::Ssd as u8;
    }
    (*eh).tier(idx) as u8
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_set_busy(
    eh: *mut ExpertHeat,
    idx: u32,
    busy: bool,
) {
    if !eh.is_null() {
        (*eh).set_busy(idx, busy);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_set_protected(
    eh: *mut ExpertHeat,
    idx: u32,
    protected: bool,
) {
    if !eh.is_null() {
        (*eh).set_protected(idx, protected);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_is_protected(
    eh: *const ExpertHeat,
    idx: u32,
) -> bool {
    !eh.is_null() && (*eh).is_protected(idx)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_observe(
    eh: *mut ExpertHeat,
    layer: u32,
    experts: *const u32,
    n: u32,
    counts: *const u32,
) {
    if eh.is_null() {
        return;
    }
    let exp_s = if experts.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(experts, n as usize)
    };
    let cnt_s = if counts.is_null() || n == 0 {
        None
    } else {
        Some(slice::from_raw_parts(counts, n as usize))
    };
    (*eh).observe(layer, exp_s, cnt_s);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_ticks(eh: *const ExpertHeat) -> u64 {
    if eh.is_null() {
        0
    } else {
        (*eh).ticks()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_warm(eh: *const ExpertHeat) -> bool {
    !eh.is_null() && (*eh).warm()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_heat(eh: *const ExpertHeat, idx: u32) -> f32 {
    if eh.is_null() {
        0.0
    } else {
        (*eh).heat(idx)
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_pick(
    eh: *const ExpertHeat,
    promote: *mut u32,
    demote: *mut u32,
) -> bool {
    if eh.is_null() || promote.is_null() || demote.is_null() {
        return false;
    }
    match (*eh).pick() {
        Some((p, d)) => {
            *promote = p;
            *demote = d;
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_clear_demand(eh: *mut ExpertHeat) {
    if !eh.is_null() {
        (*eh).clear_demand();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_note_missing(
    eh: *mut ExpertHeat,
    layer: u32,
    experts: *const u32,
    n: u32,
    append: bool,
) {
    if eh.is_null() {
        return;
    }
    let exp_s = if experts.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(experts, n as usize)
    };
    (*eh).note_missing(layer, exp_s, append);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_pick_demand(
    eh: *mut ExpertHeat,
    promote: *mut u32,
    demote: *mut u32,
) -> bool {
    if eh.is_null() || promote.is_null() || demote.is_null() {
        return false;
    }
    match (*eh).pick_demand() {
        Some((p, d)) => {
            *promote = p;
            *demote = d;
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_pick_hint(
    eh: *const ExpertHeat,
    idx: u32,
    demote: *mut u32,
    protect_list: *const u32,
    n_protect: u32,
) -> bool {
    if eh.is_null() || demote.is_null() {
        return false;
    }
    let prot = if protect_list.is_null() || n_protect == 0 {
        &[]
    } else {
        slice::from_raw_parts(protect_list, n_protect as usize)
    };
    match (*eh).pick_hint(idx, prot) {
        Some(d) => {
            *demote = d;
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_seed(
    eh: *mut ExpertHeat,
    values: *const f32,
    n: usize,
) {
    if eh.is_null() || values.is_null() {
        return;
    }
    (*eh).seed(slice::from_raw_parts(values, n));
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_snapshot(
    eh: *const ExpertHeat,
    out: *mut f32,
    cap: usize,
) -> usize {
    if eh.is_null() {
        return 0;
    }
    let h = (*eh).heat_slice();
    if !out.is_null() && cap > 0 {
        let take = cap.min(h.len());
        std::ptr::copy_nonoverlapping(h.as_ptr(), out, take);
    }
    h.len()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_resident_per_layer(
    eh: *const ExpertHeat,
    out: *mut u32,
    cap: usize,
) -> usize {
    if eh.is_null() {
        return 0;
    }
    let v = (*eh).resident_per_layer();
    if !out.is_null() && cap > 0 {
        let take = cap.min(v.len());
        std::ptr::copy_nonoverlapping(v.as_ptr(), out, take);
    }
    v.len()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_expert_heat_save_profile(
    eh: *const ExpertHeat,
    path: *const c_char,
) -> bool {
    if eh.is_null() || path.is_null() {
        return false;
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return false;
    };
    (*eh).save_heat_profile(p).is_ok()
}

#[no_mangle]
pub extern "C" fn aff_rust_is_v41_massive_expert(n_layer: u32, n_expert: u32, idx: u32) -> bool {
    is_v41_massive_expert(n_layer, n_expert, idx)
}

// ================================================================================================
// 2. HostPool & Policy C ABI helpers
// ================================================================================================

#[no_mangle]
pub extern "C" fn aff_rust_pretouch_thread_count(cores: usize, n_pages: u64) -> usize {
    pretouch_thread_count(cores, n_pages)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_meminfo_bytes(key: *const c_char) -> u64 {
    if key.is_null() {
        return 0;
    }
    CStr::from_ptr(key)
        .to_str()
        .map_or(0, meminfo_bytes)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AffRustElasticShrinkOut {
    pub drop_bonus: bool,
    pub hit_floor: bool,
    pub shrunk: bool,
    pub target_bytes: u64,
    pub freed_slab_bytes: u64,
    pub keep_slots: u64,
    pub new_active_slots: u64,
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_elastic_shrink_plan(
    free_bytes: u64,
    target_reserve: u64,
    bonus_committed: u64,
    slab_chunks: *const u64,
    n_chunks: usize,
    cur_slab_bytes: u64,
    full_slots: u64,
    active_slots: u64,
    shadow_slots: u32,
    slot_stride: u64,
    out: *mut AffRustElasticShrinkOut,
) -> bool {
    if out.is_null() {
        return false;
    }
    let chunks = if slab_chunks.is_null() || n_chunks == 0 {
        &[]
    } else {
        slice::from_raw_parts(slab_chunks, n_chunks)
    };
    let dec = plan_elastic_shrink_device(
        free_bytes,
        target_reserve,
        bonus_committed,
        chunks,
        cur_slab_bytes,
        full_slots,
        active_slots,
        shadow_slots,
        slot_stride,
    );
    *out = AffRustElasticShrinkOut {
        drop_bonus: dec.drop_bonus,
        hit_floor: dec.hit_floor,
        shrunk: dec.shrunk,
        target_bytes: dec.target_bytes,
        freed_slab_bytes: dec.freed_slab_bytes,
        keep_slots: dec.keep_slots,
        new_active_slots: dec.new_active_slots,
    };
    true
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AffRustElasticGrowOut {
    pub should_grow: bool,
    pub cand_bytes: u64,
    pub cand_slots: u64,
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_elastic_grow_plan(
    shrunk_in_pass1: bool,
    cur_slab_bytes: u64,
    want_full_bytes: u64,
    free_bytes: u64,
    target_reserve: u64,
    granularity: u64,
    full_slots: u64,
    active_slots: u64,
    slot_stride: u64,
    out: *mut AffRustElasticGrowOut,
) -> bool {
    if out.is_null() {
        return false;
    }
    let dec = plan_elastic_grow_device(
        shrunk_in_pass1,
        cur_slab_bytes,
        want_full_bytes,
        free_bytes,
        target_reserve,
        granularity,
        full_slots,
        active_slots,
        slot_stride,
    );
    *out = AffRustElasticGrowOut {
        should_grow: dec.should_grow,
        cand_bytes: dec.cand_bytes,
        cand_slots: dec.cand_slots,
    };
    true
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_startup_slab_budget(
    devices: *const StartupDeviceVram,
    n_devices: usize,
    budget_gib_per_gpu: f64,
    headroom_mib: f64,
    slot_stride: u64,
    shadow_slots: u32,
    prefill_stage_slots: u32,
    codebook_bytes: u64,
    tp_parts: u32,
    total_experts: u64,
    bonus_slab_enabled: bool,
    per_gpu_slots_out: *mut u64,
    bonus_slots_out: *mut u64,
    reserve_bytes_out: *mut u64,
) -> u64 {
    if devices.is_null() || n_devices == 0 {
        return 0;
    }
    let devs = slice::from_raw_parts(devices, n_devices);
    let b = compute_startup_slab_budget(
        devs,
        StartupBudgetInput {
            budget_gib_per_gpu,
            headroom_mib,
            slot_stride,
            shadow_slots,
            prefill_stage_slots,
            codebook_bytes,
            tp_parts,
            total_experts,
            bonus_slab_enabled,
        },
    );
    if !per_gpu_slots_out.is_null() {
        std::ptr::copy_nonoverlapping(b.per_gpu_slots.as_ptr(), per_gpu_slots_out, n_devices);
    }
    if !bonus_slots_out.is_null() {
        std::ptr::copy_nonoverlapping(b.bonus_slots.as_ptr(), bonus_slots_out, n_devices);
    }
    if !reserve_bytes_out.is_null() {
        std::ptr::copy_nonoverlapping(b.reserve_bytes.as_ptr(), reserve_bytes_out, n_devices);
    }
    b.total_resident_slots
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_loan_partition_slots(
    ranges: *const LoanBand,
    n_ranges: usize,
    exclusions: *const LoanBand,
    n_exclusions: usize,
    slot_stride: usize,
    out_addrs: *mut usize,
    out_cap: usize,
) -> usize {
    let r = if ranges.is_null() || n_ranges == 0 {
        &[]
    } else {
        slice::from_raw_parts(ranges, n_ranges)
    };
    let e = if exclusions.is_null() || n_exclusions == 0 {
        &[]
    } else {
        slice::from_raw_parts(exclusions, n_exclusions)
    };
    let slots = partition_loan_slots(r, e, slot_stride);
    if !out_addrs.is_null() && out_cap > 0 {
        let take = out_cap.min(slots.len());
        std::ptr::copy_nonoverlapping(slots.as_ptr(), out_addrs, take);
    }
    slots.len()
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AffRustSlabClassSpec {
    pub base_bytes: u64,
    pub slot_stride: u64,
    pub full_slots: u64,
    pub active_slots: u64,
    pub shadow_slots: u32,
    pub _pad: u32,
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_elastic_shrink_plan_classes(
    free_bytes: u64,
    target_reserve: u64,
    bonus_committed: u64,
    slab_chunks: *const u64,
    n_chunks: usize,
    cur_slab_bytes: u64,
    classes: *const AffRustSlabClassSpec,
    n_classes: usize,
    keep_slots_out: *mut u64,
    new_active_slots_out: *mut u64,
    out: *mut AffRustElasticShrinkOut,
) -> bool {
    if out.is_null() || classes.is_null() || n_classes == 0 {
        return false;
    }
    let chunks = if slab_chunks.is_null() || n_chunks == 0 {
        &[]
    } else {
        slice::from_raw_parts(slab_chunks, n_chunks)
    };
    let raw_cls = slice::from_raw_parts(classes, n_classes);
    let specs: Vec<SlabClassSpec> = raw_cls
        .iter()
        .map(|c| SlabClassSpec {
            base_bytes: c.base_bytes,
            slot_stride: c.slot_stride,
            full_slots: c.full_slots,
            active_slots: c.active_slots,
            shadow_slots: c.shadow_slots,
        })
        .collect();
    let dec = plan_elastic_shrink_device_classes(
        free_bytes,
        target_reserve,
        bonus_committed,
        chunks,
        cur_slab_bytes,
        &specs,
    );
    if !keep_slots_out.is_null() {
        std::ptr::copy_nonoverlapping(dec.keep_slots.as_ptr(), keep_slots_out, n_classes);
    }
    if !new_active_slots_out.is_null() {
        std::ptr::copy_nonoverlapping(
            dec.new_active_slots.as_ptr(),
            new_active_slots_out,
            n_classes,
        );
    }
    *out = AffRustElasticShrinkOut {
        drop_bonus: dec.drop_bonus,
        hit_floor: dec.hit_floor,
        shrunk: dec.shrunk,
        target_bytes: dec.target_bytes,
        freed_slab_bytes: dec.freed_slab_bytes,
        keep_slots: dec.keep_slots.iter().sum(),
        new_active_slots: dec.new_active_slots.iter().sum(),
    };
    true
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_elastic_grow_plan_classes(
    shrunk_in_pass1: bool,
    cur_slab_bytes: u64,
    want_full_bytes: u64,
    free_bytes: u64,
    target_reserve: u64,
    granularity: u64,
    classes: *const AffRustSlabClassSpec,
    n_classes: usize,
    cand_slots_out: *mut u64,
    out: *mut AffRustElasticGrowOut,
) -> bool {
    if out.is_null() || classes.is_null() || n_classes == 0 {
        return false;
    }
    let raw_cls = slice::from_raw_parts(classes, n_classes);
    let specs: Vec<SlabClassSpec> = raw_cls
        .iter()
        .map(|c| SlabClassSpec {
            base_bytes: c.base_bytes,
            slot_stride: c.slot_stride,
            full_slots: c.full_slots,
            active_slots: c.active_slots,
            shadow_slots: c.shadow_slots,
        })
        .collect();
    let dec = plan_elastic_grow_device_classes(
        shrunk_in_pass1,
        cur_slab_bytes,
        want_full_bytes,
        free_bytes,
        target_reserve,
        granularity,
        &specs,
    );
    if !cand_slots_out.is_null() {
        std::ptr::copy_nonoverlapping(dec.cand_slots.as_ptr(), cand_slots_out, n_classes);
    }
    *out = AffRustElasticGrowOut {
        should_grow: dec.should_grow,
        cand_bytes: dec.cand_bytes,
        cand_slots: dec.cand_slots.iter().sum(),
    };
    true
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_decide_host_pool_budget_layered(
    avail_bytes: u64,
    reserve_bytes: u64,
    explicit_mib: f64,
    pool_full_env: bool,
    vram_elastic: bool,
    resident_experts: u64,
    total_experts: u64,
    n_expert: u32,
    layer_out_strides: *const u64,
    n_layer: usize,
    want_full_pool_out: *mut bool,
    n_stage_slots_out: *mut u64,
) -> u64 {
    let strides = if layer_out_strides.is_null() || n_layer == 0 {
        &[]
    } else {
        slice::from_raw_parts(layer_out_strides, n_layer)
    };
    let d = decide_host_pool_budget_layered(
        avail_bytes,
        reserve_bytes,
        explicit_mib,
        pool_full_env,
        vram_elastic,
        resident_experts,
        total_experts,
        n_expert,
        strides,
    );
    if !want_full_pool_out.is_null() {
        *want_full_pool_out = d.want_full_pool;
    }
    if !n_stage_slots_out.is_null() {
        *n_stage_slots_out = d.n_stage_slots;
    }
    d.effective_budget_bytes
}

// ================================================================================================
// 3. Instrumentation & RouteTrace callbacks
// ================================================================================================

#[inline]
fn decode_block_site(site: u8) -> BlockSite {
    match site {
        0 => BlockSite::RouterTopk,
        1 => BlockSite::RouterHash,
        2 => BlockSite::Router,
        3 => BlockSite::NormFetch,
        4 => BlockSite::HcPre,
        5 => BlockSite::HcRead,
        6 => BlockSite::Begin,
        7 => BlockSite::BlockAdd,
        8 => BlockSite::Head,
        9 => BlockSite::HeadSample,
        10 => BlockSite::DraftProj,
        11 => BlockSite::DraftHead,
        12 => BlockSite::PinRing,
        13 => BlockSite::SsdRing,
        14 => BlockSite::SsdRead,
        15 => BlockSite::MoverRetire,
        16 => BlockSite::RouteRing,
        17 => BlockSite::NcompRing,
        18 => BlockSite::ArenaGrow,
        19 => BlockSite::PageableH2D,
        20 => BlockSite::BlockingMemcpy,
        21 => BlockSite::DeviceSync,
        22 => BlockSite::LaunchStall,
        _ => BlockSite::Other,
    }
}

#[no_mangle]
pub extern "C" fn aff_rust_block_record(site: u8, ns: u64) {
    block_record(decode_block_site(site), ns);
}

#[no_mangle]
pub extern "C" fn aff_rust_block_timed() -> bool {
    block_timed()
}

#[no_mangle]
pub extern "C" fn aff_rust_drain_ns_now() -> u64 {
    drain_ns_now()
}

#[no_mangle]
pub extern "C" fn aff_rust_drain_count() -> u64 {
    drain_count().load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn aff_rust_drain_max_ns() -> u64 {
    drain_max_ns().load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn aff_rust_drain_slow() -> u64 {
    drain_slow().load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn aff_rust_drain_max_at() -> u64 {
    drain_max_at().load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn aff_rust_block_site_name_len(site: u8) -> usize {
    block_site_name(decode_block_site(site)).len()
}

#[no_mangle]
pub extern "C" fn aff_rust_route_trace_new() -> *mut RouteTrace {
    Box::into_raw(Box::new(RouteTrace::new()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_free(rt: *mut RouteTrace) {
    if !rt.is_null() {
        drop(Box::from_raw(rt));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_open(
    rt: *mut RouteTrace,
    path: *const c_char,
    n_layer: u32,
    n_expert: u32,
    k: u32,
) -> bool {
    if rt.is_null() || path.is_null() {
        return false;
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return false;
    };
    (*rt).open(p, n_layer, n_expert, k).is_ok()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_on(rt: *const RouteTrace) -> bool {
    !rt.is_null() && (*rt).on()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_records(rt: *const RouteTrace) -> u64 {
    if rt.is_null() {
        0
    } else {
        (*rt).records()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_resident(
    rt: *mut RouteTrace,
    layer: u32,
    experts: *const u32,
    n: u32,
) {
    if rt.is_null() {
        return;
    }
    let s = if experts.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(experts, n as usize)
    };
    (*rt).resident(layer, s);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_gate(
    rt: *mut RouteTrace,
    handle: u32,
    q: *const u32,
    n: u32,
) {
    if rt.is_null() {
        return;
    }
    let s = if q.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(q, n as usize)
    };
    (*rt).gate(handle, s);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_dispatch(
    rt: *mut RouteTrace,
    tag: c_char,
    layer: u32,
    nb_tok: u32,
    sel: *const u32,
    n_sel: u32,
    miss: *const u32,
    n_miss: u32,
) {
    if rt.is_null() {
        return;
    }
    let sel_s = if sel.is_null() || n_sel == 0 {
        &[]
    } else {
        slice::from_raw_parts(sel, n_sel as usize)
    };
    let miss_s = if miss.is_null() || n_miss == 0 {
        &[]
    } else {
        slice::from_raw_parts(miss, n_miss as usize)
    };
    (*rt).dispatch(tag as u8, layer, nb_tok, sel_s, miss_s);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_flush(rt: *mut RouteTrace) -> bool {
    !rt.is_null() && (*rt).flush().is_ok()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_trace_close(rt: *mut RouteTrace) -> bool {
    !rt.is_null() && (*rt).close().is_ok()
}

// ================================================================================================
// 4. Rust GpuKeepalive C ABI (caller passes aff_gpu_keepalive_ping callback)
// ================================================================================================

#[no_mangle]
pub extern "C" fn aff_rust_keepalive_new() -> *mut GpuKeepalive {
    Box::into_raw(Box::new(GpuKeepalive::new()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_keepalive_free(ka: *mut GpuKeepalive) {
    if !ka.is_null() {
        drop(Box::from_raw(ka));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_keepalive_start(
    ka: *mut GpuKeepalive,
    devices: *const i32,
    n_devices: usize,
    interval_us: f64,
    ping_cb: Option<KeepalivePingFn>,
) -> bool {
    if ka.is_null() || devices.is_null() || n_devices == 0 {
        return false;
    }
    let Some(ping) = ping_cb else {
        return false;
    };
    let devs = slice::from_raw_parts(devices, n_devices);
    (*ka).start_with_ping(devs, interval_us, ping)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_keepalive_stop(ka: *mut GpuKeepalive) {
    if !ka.is_null() {
        (*ka).stop();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_keepalive_running(ka: *const GpuKeepalive) -> bool {
    !ka.is_null() && (*ka).running()
}

#[no_mangle]
pub extern "C" fn aff_rust_keepalive_notify_active(dev: i32) {
    keepalive_notify_active(dev);
}
