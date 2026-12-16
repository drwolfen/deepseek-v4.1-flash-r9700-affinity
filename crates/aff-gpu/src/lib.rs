//! Safe Rust RAII wrappers over `src/gpu/aff_gpu_capi.{h,hip}` + Rust `GpuKeepalive`.

pub mod bridge;
pub mod dense;
pub mod device;
pub mod keepalive;
pub mod placement;
pub mod sys;
pub mod vspan;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("GPU C ABI backend not linked or registered")]
    NotLinked,
    #[error("null GPU handle returned")]
    NullHandle,
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("{0}")]
    Api(String),
}

pub use bridge::{
    block_site_count, block_site_read, block_timed, drain_count, drain_max_at, drain_max_ns,
    drain_ns_now, drain_reset_peaks, drain_slow, env_cache_freeze, ops_layout_sizes,
    route_trace_open, route_trace_resident, ui_set_bridge, xrank_compared, CppCodebookHandle,
    CppHostPoolHandle, CppReaderHandle, OpsLayoutSizes,
};
pub use dense::{DenseGpuHandle, DigestItem, MoeExtArenas};
pub use device::{
    free_vram_checked, gfx12_devices, pci_bus_id, pin_host, unpin_host, vram_sample, HipDeviceInfo,
    VramSample,
};
pub use keepalive::{keepalive_notify_active, GpuKeepalive, KeepalivePingFn};
pub use placement::{PlacementHandle, PlaneSnapshot};
pub use sys::{
    global_api, register_global_api, AffCppCodebook, AffCppHostPool, AffCppReader, AffDenseGpu,
    AffDenseGpuStats, AffDigestItem, AffGpuDeviceInfo, AffHeatParams, AffHostPoolStats,
    AffHostPoolView, AffKvDtype, AffKvPart, AffPlacement, AffPlacementBatchPtrs,
    AffPlacementEngineConfig, AffPlacementEngineStats, AffPlacementStats, AffPlacementStrategy,
    AffReaderView, AffRouteDev, AffUiSinkFn, AffUiTeardownFn, AffVirtualSpan,
    AffVitBlockWeights, AffVitWeights, AffVramElasticDeviceStatus, AffVramElasticStatus,
    AffVramLoanRange, AffVramSample, GpuApi, AFF_GPU_MAX_DEVICES,
};
pub use vspan::VirtualSpanHandle;

/// Eagerly initialize GPU ViT staging streams/events and pinned host slots (0 permanent VRAM).
pub fn vit_warmup(dense: Option<&mut DenseGpuHandle>) -> Result<(), GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    let mut err = [0 as std::ffi::c_char; 512];
    let dense_ptr = dense.map_or(std::ptr::null_mut(), |d| d.as_mut_ptr());
    let ok = unsafe { (api.vit_warmup)(dense_ptr, err.as_mut_ptr(), err.len()) };
    if ok {
        Ok(())
    } else {
        Err(GpuError::Api(sys::cbuf_to_string(&err)))
    }
}

/// Execute 32-layer BF16 ViT + 3x3 unshuffle + aligner forward on GPU via `aff_gpu_vit_forward_bf16`.
pub fn vit_forward_bf16(
    dense: Option<&mut DenseGpuHandle>,
    weights: &AffVitWeights,
    pixels_f32: &[f32],
    width: u32,
    height: u32,
) -> Result<(Vec<f32>, u32), GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    vit_forward_bf16_with(api, dense, weights, pixels_f32, width, height)
}

/// Same as [`vit_forward_bf16`] using an explicit [`GpuApi`] table (e.g. unit-test mocks).
pub fn vit_forward_bf16_with(
    api: &'static GpuApi,
    dense: Option<&mut DenseGpuHandle>,
    weights: &AffVitWeights,
    pixels_f32: &[f32],
    width: u32,
    height: u32,
) -> Result<(Vec<f32>, u32), GpuError> {
    const LLM_DIM: usize = 5120;
    if width == 0 || height == 0 || (width % 14) != 0 || (height % 14) != 0 {
        return Err(GpuError::InvalidArg(format!(
            "width ({width}) and height ({height}) must be positive multiples of 14"
        )));
    }
    let hp = height / 14;
    let wp = width / 14;
    let expected_pixels = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| GpuError::InvalidArg("image dimensions overflow".into()))?;
    if pixels_f32.len() != expected_pixels {
        return Err(GpuError::InvalidArg(format!(
            "pixels_f32 length {} != expected {expected_pixels}",
            pixels_f32.len()
        )));
    }
    let hd = hp.div_ceil(3);
    let wd = wp.div_ceil(3);
    let total_tokens = (1 + hd * (wd + 1) + 1) as usize;
    let mut out = vec![0.0f32; total_tokens * LLM_DIM];
    let mut out_ntok = 0u32;
    let mut err = [0 as std::ffi::c_char; 512];
    let dense_ptr = dense.map_or(std::ptr::null_mut(), |d| d.as_mut_ptr());
    let ok = unsafe {
        (api.vit_forward_bf16)(
            dense_ptr,
            weights as *const AffVitWeights,
            pixels_f32.as_ptr(),
            width,
            height,
            out.as_mut_ptr(),
            &mut out_ntok,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if !ok {
        return Err(GpuError::Api(sys::cbuf_to_string(&err)));
    }
    if out_ntok as usize != total_tokens {
        return Err(GpuError::Api(format!(
            "vit_forward_bf16 token count mismatch: got {out_ntok}, expected {total_tokens}"
        )));
    }
    Ok((out, out_ntok))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{c_char, c_void};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DENSE_DROPS: AtomicUsize = AtomicUsize::new(0);
    static PLACEMENT_DROPS: AtomicUsize = AtomicUsize::new(0);
    static VSPAN_DROPS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn m_dense_new() -> *mut AffDenseGpu {
        Box::into_raw(Box::new(0u64)) as *mut AffDenseGpu
    }
    unsafe extern "C" fn m_dense_free(g: *mut AffDenseGpu) {
        if !g.is_null() {
            drop(Box::from_raw(g as *mut u64));
            DENSE_DROPS.fetch_add(1, Ordering::Relaxed);
        }
    }
    unsafe extern "C" fn m_dense_init(_: *mut AffDenseGpu, _: u64, _: u64, _: usize, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_hc_init(_: *mut AffDenseGpu, _: u32, _: u32, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_set_n_slots(_: *mut AffDenseGpu, n: u32) -> bool { n <= 16 }
    unsafe extern "C" fn m_dense_n_slots(_: *const AffDenseGpu) -> u32 { 4 }
    unsafe extern "C" fn m_dense_attn_init(_: *mut AffDenseGpu, _: u32, _: u32, _: u32, _: u32, _: u32, _: *const u32, _: u8, _: u64, _: u64, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_kv_autogrow_start(_: *mut AffDenseGpu, _: u64) {}
    unsafe extern "C" fn m_dense_kv_autogrow_stop(_: *mut AffDenseGpu) {}
    unsafe extern "C" fn m_dense_batch_init(_: *mut AffDenseGpu, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_draft_init(_: *mut AffDenseGpu, _: u32, _: u32, _: u32, _: u32, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_reserve_runtime(_: *mut AffDenseGpu, _: u32, _: *const u32, _: u32, _: u32, _: u32, _: *const u8, _: u32, _: u32, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_engram_reserve(_: *mut AffDenseGpu, _: u32, _: u32, _: u32) -> bool { true }
    unsafe extern "C" fn m_dense_set_reclaim(_: *mut AffDenseGpu, _: Option<unsafe extern "C" fn(*mut c_void)>, _: Option<unsafe extern "C" fn(*mut c_void)>, _: *mut c_void) {}
    unsafe extern "C" fn m_dense_set_reclaim_range(_: *mut AffDenseGpu, _: Option<unsafe extern "C" fn(*mut c_void, usize, *const *const AffVramLoanRange, *const usize)>, _: *mut c_void) {}
    unsafe extern "C" fn m_dense_get_ops(_: *mut AffDenseGpu, _: *mut c_void, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_get_route(_: *const AffDenseGpu, _: usize, _: *mut AffRouteDev) -> bool { false }
    unsafe extern "C" fn m_dense_ext_arenas(_: *const AffDenseGpu, _: usize, _: *mut *mut c_void, _: *mut usize, _: *mut *mut c_void, _: *mut usize, _: *mut *mut c_void, _: *mut usize) {}
    unsafe extern "C" fn m_dense_loan_ranges(_: *const AffDenseGpu, _: usize, _: *mut AffVramLoanRange, _: usize) -> usize { 0 }
    unsafe extern "C" fn m_dense_set_slot(_: *mut AffDenseGpu, _: u32) -> bool { true }
    unsafe extern "C" fn m_dense_slot(_: *const AffDenseGpu) -> u32 { 0 }
    unsafe extern "C" fn m_dense_kv_commit(_: *mut AffDenseGpu, _: u64, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_dense_kv_note(_: *mut AffDenseGpu, _: u64) {}
    unsafe extern "C" fn m_dense_kv_backed(_: *const AffDenseGpu) -> u64 { 16384 }
    unsafe extern "C" fn m_dense_void(_: *mut AffDenseGpu) {}
    unsafe extern "C" fn m_dense_kv_geom(_: *const AffDenseGpu, _: u8, _: u32, rb: *mut u64, rows: *mut u64) -> bool { *rb = 528; *rows = 128; true }
    unsafe extern "C" fn m_dense_kv_save(_: *const AffDenseGpu, _: u8, _: u32, _: u32, _: u64, _: u64, _: *mut c_void) -> bool { true }
    unsafe extern "C" fn m_dense_kv_load(_: *mut AffDenseGpu, _: u8, _: u32, _: u32, _: u64, _: u64, _: *const c_void) -> bool { true }
    unsafe extern "C" fn m_dense_kv_hash(_: *const AffDenseGpu, _: u8, _: u32, _: u64, _: u64, _: usize, h: *mut u64) -> bool { *h ^= 0x1234; true }
    unsafe extern "C" fn m_dense_kv_sync_rank(_: *const AffDenseGpu, _: u32) -> bool { true }
    unsafe extern "C" fn m_dense_kv_sync_all(_: *const AffDenseGpu) -> bool { true }
    unsafe extern "C" fn m_dense_digest(_: *const AffDenseGpu, _: *mut AffDigestItem, _: usize, n: *mut usize) -> u64 { *n = 0; 0 }
    unsafe extern "C" fn m_dense_kv_layers(_: *const AffDenseGpu) -> u32 { 43 }
    unsafe extern "C" fn m_dense_tap_hash(_: *mut AffDenseGpu) -> u64 { 0xCAFE }
    unsafe extern "C" fn m_dense_kv_hash_dbg(_: *mut AffDenseGpu, _: u32) -> u64 { 0xBEEF }
    unsafe extern "C" fn m_dense_stats(_: *const AffDenseGpu, out: *mut AffDenseGpuStats) -> bool { (*out).ranks = 2; true }
    unsafe extern "C" fn m_dense_u32(_: *const AffDenseGpu) -> u32 { 256 }
    unsafe extern "C" fn m_dense_ranks(_: *const AffDenseGpu) -> usize { 2 }
    unsafe extern "C" fn m_dense_dev(_: *const AffDenseGpu, r: usize) -> i32 { r as i32 }
    unsafe extern "C" fn m_dense_ptr(_: *const AffDenseGpu, _: usize) -> *mut c_void { ptr::null_mut() }
    unsafe extern "C" fn m_dense_fptr(_: *const AffDenseGpu, _: usize) -> *mut f32 { ptr::null_mut() }
    unsafe extern "C" fn m_dense_clear_ev(_: *mut AffDenseGpu, _: usize) {}

    unsafe extern "C" fn m_plc_new() -> *mut AffPlacement {
        Box::into_raw(Box::new(0u64)) as *mut AffPlacement
    }
    unsafe extern "C" fn m_plc_free(p: *mut AffPlacement) {
        if !p.is_null() {
            drop(Box::from_raw(p as *mut u64));
            PLACEMENT_DROPS.fetch_add(1, Ordering::Relaxed);
        }
    }
    unsafe extern "C" fn m_plc_init(_: *mut AffPlacement, _: *const c_void, _: *const c_void, _: f64, _: u32, _: u32, _: u32, _: u32, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_init_views(_: *mut AffPlacement, _: *const AffReaderView, _: u32, _: u32, _: u32, _: *const f32, _: usize, _: f64, _: u32, _: u32, _: u32, _: u32, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_rank_plan(_: *mut AffPlacement, _: *const i32, _: usize) {}
    unsafe extern "C" fn m_plc_tag(_: *mut AffPlacement, _: c_char) {}
    unsafe extern "C" fn m_plc_shadow(_: *mut AffPlacement, _: u32) {}
    unsafe extern "C" fn m_plc_headroom(_: *mut AffPlacement, _: f64) {}
    unsafe extern "C" fn m_plc_elastic(_: *mut AffPlacement, _: bool, _: usize) {}
    unsafe extern "C" fn m_plc_ext_arenas(_: *mut AffPlacement, _: usize, _: *mut c_void, _: usize, _: *mut c_void, _: usize) {}
    unsafe extern "C" fn m_plc_ext_narrow(_: *mut AffPlacement, _: usize, _: *mut c_void, _: usize) {}
    unsafe extern "C" fn m_plc_host_pool(_: *mut AffPlacement, _: *const c_void) -> bool { true }
    unsafe extern "C" fn m_plc_host_pool_view(_: *mut AffPlacement, _: *const AffHostPoolView) -> bool { true }
    unsafe extern "C" fn m_plc_engine_init(_: *mut AffPlacement, _: *mut c_void, _: *const AffPlacementEngineConfig, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_engine_init_view(_: *mut AffPlacement, _: *const AffHostPoolView, _: *const AffPlacementEngineConfig, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_run_from_dense(_: *mut AffPlacement, _: *mut AffDenseGpu, _: u32, _: *const u32, _: *const f32, nb: u32, k: u32, _: u32, _: u32, _: f32, _: *mut u8) -> u32 { nb * k }
    unsafe extern "C" fn m_env_freeze(_: bool) {}
    unsafe extern "C" fn m_plc_seed_heat(_: *mut AffPlacement, _: *const f32, _: usize) {}
    unsafe extern "C" fn m_plc_streams(_: *mut AffPlacement, _: *const *mut c_void, _: usize) {}
    unsafe extern "C" fn m_plc_loan(_: *mut AffPlacement, _: usize, _: *const AffVramLoanRange, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_run_batch(_: *mut AffPlacement, _: u32, _: *const u32, _: *const f32, _: u32, _: u32, _: *const *const f32, _: *const *mut f32, _: u32, _: u32, _: u32, _: f32, _: *const *mut c_void, _: *mut u8, _: *const AffRouteDev, _: *const *mut c_void, _: *mut u8) -> u32 { 0 }
    unsafe extern "C" fn m_plc_bool(_: *const AffPlacement) -> bool { true }
    unsafe extern "C" fn m_plc_resident(_: *const AffPlacement, l: u32, e: u32) -> bool { l == 0 && e == 0 }
    unsafe extern "C" fn m_plc_dev_disp(_: *const AffPlacement, _: u32) -> bool { true }
    unsafe extern "C" fn m_plc_preload(_: *mut AffPlacement, _: u32, _: *const u32, _: u32, _: *const *mut c_void) {}
    unsafe extern "C" fn m_plc_tf(_: *mut c_void, _: u32, _: *const u8, _: *mut u8) {}
    unsafe extern "C" fn m_plc_u64(_: *const AffPlacement) -> u64 { 4096 }
    unsafe extern "C" fn m_plc_void(_: *mut AffPlacement) {}
    unsafe extern "C" fn m_plc_reclaim_used(_: *mut AffPlacement, _: usize, _: *const *const AffVramLoanRange, _: *const usize) {}
    unsafe extern "C" fn m_plc_cvoid(_: *const AffPlacement) {}
    unsafe extern "C" fn m_plc_loan_elig(_: *mut AffPlacement, _: bool) {}
    unsafe extern "C" fn m_plc_stats(_: *const AffPlacement, out: *mut AffPlacementStats) -> bool { (*out).resident_experts = 100; (*out).total_experts = 256; true }
    unsafe extern "C" fn m_plc_estats(_: *const AffPlacement, out: *mut AffPlacementEngineStats) -> bool { (*out).ticks = 42; true }
    unsafe extern "C" fn m_plc_snap(_: *const AffPlacement, _: *mut f32, hl: *mut usize, _: *mut u8, tl: *mut usize, _: *mut u32, pl: *mut usize) { *hl = 0; *tl = 0; *pl = 0; }
    unsafe extern "C" fn m_plc_save_prof(_: *const AffPlacement, _: *const c_char, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_digest(_: *const AffPlacement, _: *mut AffDigestItem, _: usize, n: *mut usize) -> u64 { *n = 0; 0 }
    unsafe extern "C" fn m_plc_eresize(_: *mut AffPlacement, rm: i64, dev: i32, out: *mut AffVramElasticStatus, _: *mut c_char, _: usize) -> bool {
        (*out).enabled = true;
        (*out).reserve_mib = rm;
        (*out).device = dev;
        (*out).expert_slots = 512;
        true
    }
    unsafe extern "C" fn m_plc_estatus(_: *const AffPlacement, out: *mut AffVramElasticStatus) -> bool {
        (*out).enabled = true;
        (*out).expert_slots = 512;
        true
    }
    unsafe extern "C" fn m_plc_imat_init(_: *mut AffPlacement, _: u32, _: u32, _: *const c_char, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_imat_save(_: *const AffPlacement, _: *const c_char, _: *const c_char, _: u32, _: u32, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_plc_u32(_: *const AffPlacement) -> u32 { 43 }
    unsafe extern "C" fn m_plc_pub(_: *mut AffPlacement, _: usize, _: usize) {}
    unsafe extern "C" fn m_plc_at(_: *const AffPlacement, _: usize, _: u32, _: u32) -> u64 { 0x1001 }
    unsafe extern "C" fn m_plc_devs(_: *const AffPlacement, out: *mut i32, cap: usize) -> usize {
        if !out.is_null() && cap >= 2 {
            *out = 0;
            *out.add(1) = 1;
        }
        2
    }
    unsafe extern "C" fn m_plc_batch_ptrs(_: *const AffDenseGpu, rank: usize) -> AffPlacementBatchPtrs {
        AffPlacementBatchPtrs {
            d_x: (0x1000usize + rank * 0x100) as *const f32,
            d_block: (0x2000usize + rank * 0x100) as *mut f32,
            stream: (0x3000usize + rank * 0x100) as *mut c_void,
            route: AffRouteDev {
                sel: (0x4000usize + rank * 0x100) as *const u32,
                wt: (0x5000usize + rank * 0x100) as *const f32,
                ready: (0x6000usize + rank * 0x100) as *mut c_void,
            },
            block_wait_ev: (0x7000usize + rank * 0x100) as *mut c_void,
            has_route: true,
        }
    }

    unsafe extern "C" fn m_vs_new() -> *mut AffVirtualSpan {
        Box::into_raw(Box::new(0usize)) as *mut AffVirtualSpan
    }
    unsafe extern "C" fn m_vs_free(s: *mut AffVirtualSpan) {
        if !s.is_null() {
            drop(Box::from_raw(s as *mut usize));
            VSPAN_DROPS.fetch_add(1, Ordering::Relaxed);
        }
    }
    unsafe extern "C" fn m_vs_gran(_: i32, out: *mut usize, _: *mut c_char, _: usize) -> bool { *out = 2 << 20; true }
    unsafe extern "C" fn m_vs_reserve(s: *mut AffVirtualSpan, _: i32, bytes: usize, _: *mut c_char, _: usize) -> bool { *(s as *mut usize) = bytes; true }
    unsafe extern "C" fn m_vs_commit(_: *mut AffVirtualSpan, _: usize, _: *mut c_void, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_vs_commit_seg(_: *mut AffVirtualSpan, _: usize, _: usize, _: *mut c_void, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_vs_decommit(_: *mut AffVirtualSpan, _: usize, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_vs_ptr(_: *const AffVirtualSpan) -> *mut c_void { ptr::null_mut() }
    unsafe extern "C" fn m_vs_res(s: *const AffVirtualSpan) -> usize { *(s as *const usize) }
    unsafe extern "C" fn m_vs_zero(_: *const AffVirtualSpan) -> usize { 0 }
    unsafe extern "C" fn m_vs_rel(_: *mut AffVirtualSpan) {}

    unsafe extern "C" fn m_ping(_: i32) -> bool { true }
    unsafe extern "C" fn m_notify(_: i32) {}
    unsafe extern "C" fn m_gfx12(out: *mut i32, cap: usize) -> usize {
        if !out.is_null() && cap >= 2 {
            *out = 0;
            *out.add(1) = 1;
        }
        2
    }
    unsafe extern "C" fn m_dev_info(dev: i32, out: *mut AffGpuDeviceInfo, _: *mut c_char, _: usize) -> bool {
        (*out).index = dev;
        (*out).cus = 64;
        (*out).vram_total = 32u64 << 30;
        (*out).vram_free = 28u64 << 30;
        for (i, &b) in b"gfx1201\0".iter().enumerate() {
            (*out).arch[i] = b as c_char;
        }
        true
    }
    unsafe extern "C" fn m_free_vram(_: i32, f: *mut u64, t: *mut u64) -> bool {
        *f = 24u64 << 30;
        *t = 32u64 << 30;
        true
    }
    unsafe extern "C" fn m_pci(_: i32, buf: *mut c_char, cap: usize) -> bool {
        let s = b"0000:03:00.0\0";
        if cap < s.len() { return false; }
        for (i, &b) in s.iter().enumerate() { *buf.add(i) = b as c_char; }
        true
    }
    unsafe extern "C" fn m_vram_sample(out: *mut AffVramSample, cap: usize) -> usize {
        if !out.is_null() && cap >= 1 {
            (*out).used_gib = 8.0;
            (*out).total_gib = 32.0;
        }
        1
    }
    unsafe extern "C" fn m_pin(_: *mut c_void, _: usize) -> bool { true }
    unsafe extern "C" fn m_unpin(_: *mut c_void) {}
    unsafe extern "C" fn m_layout(_: *mut usize, _: *mut usize, _: *mut usize, _: *mut usize, _: *mut usize) {}
    unsafe extern "C" fn m_xrank() -> u64 { 0 }
    unsafe extern "C" fn m_embed_init(_: *mut AffDenseGpu, _: u64, _: u64, _: *const c_void, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_embed_ptr(_: *const AffDenseGpu) -> *const u16 { ptr::null() }
    unsafe extern "C" fn m_r_open(_: *const c_char, _: *mut c_char, _: usize) -> *mut AffCppReader { ptr::null_mut() }
    unsafe extern "C" fn m_r_free(_: *mut AffCppReader) {}
    unsafe extern "C" fn m_r_prof(_: *mut AffCppReader, _: *const f32, _: u64, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_r_rel(_: *const AffCppReader) -> u64 { 0 }
    unsafe extern "C" fn m_r_cpp(_: *const AffCppReader) -> *const c_void { ptr::null() }
    unsafe extern "C" fn m_cb_new(_: u32, _: u32, _: u32, _: *const f32, _: usize) -> *mut AffCppCodebook { ptr::null_mut() }
    unsafe extern "C" fn m_cb_free(_: *mut AffCppCodebook) {}
    unsafe extern "C" fn m_cb_cpp(_: *const AffCppCodebook) -> *const c_void { ptr::null() }
    unsafe extern "C" fn m_hp_new() -> *mut AffCppHostPool { ptr::null_mut() }
    unsafe extern "C" fn m_hp_free(_: *mut AffCppHostPool) {}
    unsafe extern "C" fn m_hp_init(_: *mut AffCppHostPool, _: *const AffCppReader, _: u64, _: Option<unsafe extern "C" fn(*mut c_void, u32, u32) -> bool>, _: *mut c_void, _: u32, _: u32, _: Option<unsafe extern "C" fn(*mut c_void, u32, *const u8, *mut u8)>, _: *mut c_void, _: u64, _: u64, _: u64, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_hp_en(_: *const AffCppHostPool) -> bool { false }
    unsafe extern "C" fn m_hp_st(_: *const AffCppHostPool, _: *mut AffHostPoolStats) -> bool { true }
    unsafe extern "C" fn m_hp_cpp(_: *const AffCppHostPool) -> *const c_void { ptr::null() }
    unsafe extern "C" fn m_hp_cpp_m(_: *mut AffCppHostPool) -> *mut c_void { ptr::null_mut() }
    unsafe extern "C" fn m_bt() -> bool { false }
    unsafe extern "C" fn m_u64_0() -> u64 { 0 }
    unsafe extern "C" fn m_void_0() {}
    unsafe extern "C" fn m_usize_0() -> usize { 0 }
    unsafe extern "C" fn m_site_r(_: usize, _: *mut u64, _: *mut u64, _: *mut u64, _: bool) -> *const c_char { ptr::null() }
    unsafe extern "C" fn m_rt_open(_: *const c_char, _: u32, _: u32, _: u32) -> bool { true }
    unsafe extern "C" fn m_rt_res(_: u32, _: *const u32, _: u32) {}
    unsafe extern "C" fn m_vit_warmup(_: *mut AffDenseGpu, _: *mut c_char, _: usize) -> bool { true }
    unsafe extern "C" fn m_vit_forward(
        dense: *mut AffDenseGpu,
        _w: *const AffVitWeights,
        _px: *const f32,
        w: u32,
        h: u32,
        out: *mut f32,
        out_ntok: *mut u32,
        err: *mut c_char,
        err_cap: usize,
    ) -> bool {
        if w == 0 || h == 0 || (w % 14) != 0 || (h % 14) != 0 {
            let msg = b"invalid dims\0";
            let n = msg.len().min(err_cap);
            for i in 0..n {
                *err.add(i) = msg[i] as c_char;
            }
            return false;
        }
        if !dense.is_null() && *(dense as *const u64) == 0xDEAD_BEEFu64 {
            let msg = b"mock gpu vit error\0";
            let n = msg.len().min(err_cap);
            for i in 0..n {
                *err.add(i) = msg[i] as c_char;
            }
            return false;
        }
        let hd = (h / 14).div_ceil(3);
        let wd = (w / 14).div_ceil(3);
        let ntok = 1 + hd * (wd + 1) + 1;
        *out_ntok = ntok;
        if !out.is_null() {
            *out = 1.25;
        }
        true
    }
    unsafe extern "C" fn m_ui_b(_: Option<AffUiSinkFn>, _: Option<AffUiTeardownFn>) {}

    static MOCK_API: GpuApi = GpuApi {
        dense_new: m_dense_new,
        dense_free: m_dense_free,
        dense_init: m_dense_init,
        dense_hc_init: m_dense_hc_init,
        dense_set_n_slots: m_dense_set_n_slots,
        dense_n_slots: m_dense_n_slots,
        dense_attn_init: m_dense_attn_init,
        dense_kv_autogrow_start: m_dense_kv_autogrow_start,
        dense_kv_autogrow_stop: m_dense_kv_autogrow_stop,
        dense_batch_init: m_dense_batch_init,
        dense_draft_init: m_dense_draft_init,
        dense_reserve_runtime: m_dense_reserve_runtime,
        dense_engram_reserve: m_dense_engram_reserve,
        dense_set_prefill_reclaim_cb: m_dense_set_reclaim,
        dense_set_prefill_reclaim_range_cb: m_dense_set_reclaim_range,
        dense_get_dense_ops: m_dense_get_ops,
        dense_get_batch_ops: m_dense_get_ops,
        dense_get_route_dev: m_dense_get_route,
        dense_moe_ext_arenas: m_dense_ext_arenas,
        dense_vram_loan_ranges: m_dense_loan_ranges,
        dense_set_slot: m_dense_set_slot,
        dense_slot: m_dense_slot,
        dense_kv_commit_positions: m_dense_kv_commit,
        dense_kv_note_position: m_dense_kv_note,
        dense_kv_backed_positions: m_dense_kv_backed,
        dense_sync_devices: m_dense_void,
        dense_tp_reset_seq: m_dense_void,
        dense_kv_part_geometry: m_dense_kv_geom,
        dense_kv_part_save: m_dense_kv_save,
        dense_kv_part_load: m_dense_kv_load,
        dense_kv_part_save_async: m_dense_kv_save,
        dense_kv_part_load_async: m_dense_kv_load,
        dense_kv_part_hash: m_dense_kv_hash,
        dense_kv_sync_rank: m_dense_kv_sync_rank,
        dense_kv_sync_all: m_dense_kv_sync_all,
        dense_digest_weights: m_dense_digest,
        dense_kv_layers_debug: m_dense_kv_layers,
        dense_tap_hash_debug: m_dense_tap_hash,
        dense_kv_hash_debug: m_dense_kv_hash_dbg,
        dense_stats: m_dense_stats,
        dense_batch_cap: m_dense_u32,
        dense_batch_nb: m_dense_u32,
        dense_ranks: m_dense_ranks,
        dense_device: m_dense_dev,
        dense_stream: m_dense_ptr,
        dense_batch_norm_dev: m_dense_fptr,
        dense_batch_block_dev: m_dense_fptr,
        dense_batch_shexp_event: m_dense_ptr,
        dense_clear_batch_shexp_event: m_dense_clear_ev,
        placement_batch_ptrs: m_plc_batch_ptrs,
        placement_new: m_plc_new,
        placement_free: m_plc_free,
        placement_init: m_plc_init,
        placement_init_with_views: m_plc_init_views,
        placement_set_rank_plan: m_plc_rank_plan,
        placement_set_route_trace_tag: m_plc_tag,
        placement_reserve_shadow_slots: m_plc_shadow,
        placement_set_driver_headroom_mib: m_plc_headroom,
        placement_set_vram_elastic: m_plc_elastic,
        placement_set_ext_batch_arenas: m_plc_ext_arenas,
        placement_set_ext_ba8_narrow: m_plc_ext_narrow,
        placement_set_host_pool: m_plc_host_pool,
        placement_set_host_pool_view: m_plc_host_pool_view,
        placement_engine_init: m_plc_engine_init,
        placement_engine_init_view: m_plc_engine_init_view,
        placement_run_batch_from_dense: m_plc_run_from_dense,
        env_cache_freeze: m_env_freeze,
        placement_seed_heat: m_plc_seed_heat,
        placement_set_compute_streams: m_plc_streams,
        placement_set_vram_loan_ranges: m_plc_loan,
        placement_run_batch_device: m_plc_run_batch,
        placement_enabled: m_plc_bool,
        placement_resident: m_plc_resident,
        placement_device_dispatch: m_plc_dev_disp,
        placement_preload_experts: m_plc_preload,
        placement_pool_tf: m_plc_tf,
        placement_pool_out_stride: m_plc_u64,
        placement_reclaim_vram_loan: m_plc_void,
        placement_reclaim_vram_loan_used: m_plc_reclaim_used,
        placement_mark_vram_loan_eligible: m_plc_loan_elig,
        placement_stats: m_plc_stats,
        placement_bonus_shards: m_plc_u64,
        placement_engine_stats: m_plc_estats,
        placement_engine_running: m_plc_bool,
        placement_engine_report: m_plc_cvoid,
        placement_snapshot_plane: m_plc_snap,
        placement_save_heat_profile: m_plc_save_prof,
        placement_digest_invariants: m_plc_digest,
        placement_vram_elastic_enabled: m_plc_bool,
        placement_vram_elastic_resize: m_plc_eresize,
        placement_vram_elastic_status: m_plc_estatus,
        placement_imatrix_init: m_plc_imat_init,
        placement_imatrix_flush_chunk: m_plc_void,
        placement_imatrix_save_gguf: m_plc_imat_save,
        placement_imatrix_loaded_chunks: m_plc_u32,
        placement_publish_base_card: m_plc_pub,
        placement_plc_at: m_plc_at,
        placement_n_layer: m_plc_u32,
        placement_n_expert: m_plc_u32,
        placement_devices: m_plc_devs,
        vspan_new: m_vs_new,
        vspan_free: m_vs_free,
        vspan_granularity: m_vs_gran,
        vspan_reserve: m_vs_reserve,
        vspan_commit_to: m_vs_commit,
        vspan_commit_segments: m_vs_commit_seg,
        vspan_decommit_to: m_vs_decommit,
        vspan_ptr: m_vs_ptr,
        vspan_reserved: m_vs_res,
        vspan_committed: m_vs_zero,
        vspan_granularity_bytes: m_vs_zero,
        vspan_segment_count: m_vs_zero,
        vspan_release: m_vs_rel,
        keepalive_ping: m_ping,
        keepalive_notify_active: m_notify,
        gfx12_devices: m_gfx12,
        device_info: m_dev_info,
        free_vram_checked: m_free_vram,
        pci_bus_id: m_pci,
        vram_sample: m_vram_sample,
        pin_host: m_pin,
        unpin_host: m_unpin,
        ops_layout_sizes: m_layout,
        xrank_compared: m_xrank,
        dense_embed_init: m_embed_init,
        dense_embed_uva_ptr: m_embed_ptr,
        reader_open: m_r_open,
        reader_free: m_r_free,
        reader_set_profile_override: m_r_prof,
        reader_release_cache: m_r_rel,
        reader_as_cpp: m_r_cpp,
        codebook_new: m_cb_new,
        codebook_free: m_cb_free,
        codebook_as_cpp: m_cb_cpp,
        host_pool_new: m_hp_new,
        host_pool_free: m_hp_free,
        host_pool_init: m_hp_init,
        host_pool_enabled: m_hp_en,
        host_pool_stats: m_hp_st,
        host_pool_as_cpp: m_hp_cpp,
        host_pool_as_cpp_mut: m_hp_cpp_m,
        block_timed: m_bt,
        drain_ns_now: m_u64_0,
        drain_count: m_u64_0,
        drain_max_ns: m_u64_0,
        drain_slow: m_u64_0,
        drain_max_at: m_u64_0,
        drain_reset_peaks: m_void_0,
        block_site_count: m_usize_0,
        block_site_read: m_site_r,
        route_trace_open: m_rt_open,
        route_trace_resident: m_rt_res,
        vit_warmup: m_vit_warmup,
        vit_forward_bf16: m_vit_forward,
        ui_set_bridge: m_ui_b,
    };

    #[test]
    fn raii_handles_and_device_queries_work_over_capi_vtable() {
        let d0 = DENSE_DROPS.load(Ordering::Relaxed);
        let p0 = PLACEMENT_DROPS.load(Ordering::Relaxed);
        let v0 = VSPAN_DROPS.load(Ordering::Relaxed);

        {
            let mut dg = DenseGpuHandle::new_with_api(&MOCK_API).unwrap();
            dg.init(4096, 4096, 2).unwrap();
            assert_eq!(dg.ranks(), 2);
            assert_eq!(dg.n_slots(), 4);
            assert_eq!(dg.kv_backed_positions(), 16384);
            assert_eq!(dg.kv_part_geometry(AffKvPart::Raw, 0), Some((528, 128)));
            assert_eq!(dg.kv_part_hash(AffKvPart::Raw, 0, 0, 1, 0, 0), Some(0x1234));
            assert_eq!(dg.stats().ranks, 2);

            let mut plc = PlacementHandle::new_with_api(&MOCK_API).unwrap();
            plc.set_rank_plan(&[0, 1]);
            assert!(plc.resident(0, 0));
            assert!(!plc.resident(0, 1));
            assert_eq!(plc.devices(), vec![0, 1]);
            let st = plc.vram_elastic_resize(2048, 0).unwrap();
            assert!(st.enabled);
            assert_eq!(st.reserve_mib, 2048);
            assert_eq!(st.expert_slots, 512);
            assert_eq!(plc.plc_at(0, 0, 0), 0x1001);
            let bp = plc.batch_ptrs(&dg, 1);
            assert!(bp.has_route);
            assert_eq!(bp.d_x as usize, 0x1100);
            assert_eq!(bp.d_block as usize, 0x2100);
            assert_eq!(bp.stream as usize, 0x3100);
            assert_eq!(bp.route.sel as usize, 0x4100);
            assert_eq!(bp.block_wait_ev as usize, 0x7100);
            let rv = AffReaderView::default();
            let pv = AffHostPoolView::default();
            unsafe {
                plc.init_with_views(&rv, 2, 4, 4, &[1.0], 8.0, 43, 384, 256, 6).unwrap();
                assert!(plc.set_host_pool_view(&pv));
                plc.engine_init_view(Some(&pv), &AffPlacementEngineConfig::default()).unwrap();
                assert_eq!(plc.run_batch_from_dense(&mut dg, 0, ptr::null(), ptr::null(), 4, 6, 4096, 2048, 0.0, ptr::null_mut()), 24);
            }
            env_cache_freeze(true);

            let mut vs = VirtualSpanHandle::new_with_api(&MOCK_API).unwrap();
            assert_eq!(VirtualSpanHandle::granularity_for_with(&MOCK_API, 0).unwrap(), 2 << 20);
            vs.reserve(0, 64 << 20).unwrap();
            assert_eq!(vs.reserved(), 64 << 20);
        }

        assert_eq!(DENSE_DROPS.load(Ordering::Relaxed), d0 + 1);
        assert_eq!(PLACEMENT_DROPS.load(Ordering::Relaxed), p0 + 1);
        assert_eq!(VSPAN_DROPS.load(Ordering::Relaxed), v0 + 1);

        assert_eq!(device::gfx12_devices_with(&MOCK_API), vec![0, 1]);
        let info = HipDeviceInfo::query_with(&MOCK_API, 0).unwrap();
        assert_eq!(info.cus, 64);
        assert_eq!(info.arch, "gfx1201");
        assert_eq!(device::free_vram_checked_with(&MOCK_API, 0).unwrap(), (24 << 30, 32 << 30));
        assert_eq!(device::pci_bus_id_with(&MOCK_API, 0).unwrap(), "0000:03:00.0");
        assert_eq!(device::vram_sample_with(&MOCK_API).len(), 1);
    }

    #[test]
    fn vit_forward_bf16_validates_sizes_and_propagates_errors() {
        let blk = AffVitBlockWeights {
            norm1_w: ptr::null(),
            wqkv_w: ptr::null(),
            wqkv_b: ptr::null(),
            wo_w: ptr::null(),
            wo_b: ptr::null(),
            norm2_w: ptr::null(),
            mlp_w1_w: ptr::null(),
            mlp_w2_w: ptr::null(),
        };
        let w = AffVitWeights {
            patch_w: ptr::null(),
            patch_b: ptr::null(),
            blocks: [blk; 32],
            post_norm_w: ptr::null(),
            align_w1_w: ptr::null(),
            align_w1_b: ptr::null(),
            align_w2_w: ptr::null(),
            align_w2_b: ptr::null(),
            image_start: ptr::null(),
            image_end: ptr::null(),
            image_nl: ptr::null(),
        };
        let px = vec![0.0f32; 84 * 84 * 3];
        let (out, ntok) = vit_forward_bf16_with(&MOCK_API, None, &w, &px, 84, 84).unwrap();
        assert_eq!(ntok, 1 + 2 * (2 + 1) + 1);
        assert_eq!(out.len(), (ntok as usize) * 5120);
        assert_eq!(out[0], 1.25);

        // Non-divisible-by-3 patch grids (e.g. 560x518 -> 40x37 -> hd=13, wd=14 -> 197 tokens).
        let px_560 = vec![0.0f32; 560 * 518 * 3];
        let (out_560, ntok_560) =
            vit_forward_bf16_with(&MOCK_API, None, &w, &px_560, 560, 518).unwrap();
        assert_eq!(ntok_560, 1 + 13 * (14 + 1) + 1);
        assert_eq!(out_560.len(), 197 * 5120);

        let px_112 = vec![0.0f32; 112 * 98 * 3];
        let (_, ntok_112) =
            vit_forward_bf16_with(&MOCK_API, None, &w, &px_112, 112, 98).unwrap();
        assert_eq!(ntok_112, 1 + 3 * (3 + 1) + 1);

        assert!(vit_forward_bf16_with(&MOCK_API, None, &w, &px[..10], 84, 84).is_err());
        assert!(vit_forward_bf16_with(&MOCK_API, None, &w, &px, 85, 84).is_err());

        let mut dg = DenseGpuHandle::new_with_api(&MOCK_API).unwrap();
        unsafe {
            *(dg.as_mut_ptr() as *mut u64) = 0xDEAD_BEEFu64;
        }
        let err = vit_forward_bf16_with(&MOCK_API, Some(&mut dg), &w, &px, 84, 84).unwrap_err();
        assert!(err.to_string().contains("mock gpu vit error"));
    }
}
