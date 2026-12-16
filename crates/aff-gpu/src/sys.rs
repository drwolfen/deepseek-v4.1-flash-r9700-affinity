//! Raw `#[repr(C)]` FFI types and function-pointer table matching `src/gpu/aff_gpu_capi.h`.

use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

pub const AFF_GPU_MAX_DEVICES: usize = 8;

#[repr(C)]
pub struct AffDenseGpu {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AffPlacement {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AffVirtualSpan {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AffCppReader {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AffCppCodebook {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AffCppHostPool {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AffHostPoolStats {
    pub pooled: u64,
    pub ssd: u64,
    pub bytes: u64,
    pub ssd_reads: u64,
    pub thp_bytes: u64,
    pub load_seconds: f64,
    pub load_gbps: f64,
}

pub type AffUiSinkFn = unsafe extern "C" fn(u8, *const c_char, usize);
pub type AffUiTeardownFn = unsafe extern "C" fn();

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffKvDtype {
    F32 = 0,
    Fp8 = 2,
    Mixed = 3,
    Fp8R = 4,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffKvPart {
    Raw = 0,
    Comp = 1,
    Idx8 = 2,
    IdxScale = 3,
    Hist = 4,
    IdxHist = 5,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffPlacementStrategy {
    Static = 0,
    Heat = 1,
    Demand = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AffDenseGpuStats {
    pub tensors: u64,
    pub bytes: u64,
    pub calls: u64,
    pub ranks: usize,
    pub upload_seconds: f64,
    pub kv_bytes: u64,
    pub cpu_fallbacks: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffRouteDev {
    pub sel: *const u32,
    pub wt: *const f32,
    pub ready: *mut c_void,
}

impl Default for AffRouteDev {
    fn default() -> Self {
        Self {
            sel: std::ptr::null(),
            wt: std::ptr::null(),
            ready: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffPlacementBatchPtrs {
    pub d_x: *const f32,
    pub d_block: *mut f32,
    pub stream: *mut c_void,
    pub route: AffRouteDev,
    pub block_wait_ev: *mut c_void,
    pub has_route: bool,
}

impl Default for AffPlacementBatchPtrs {
    fn default() -> Self {
        Self {
            d_x: std::ptr::null(),
            d_block: std::ptr::null_mut(),
            stream: std::ptr::null_mut(),
            route: AffRouteDev::default(),
            block_wait_ev: std::ptr::null_mut(),
            has_route: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffVramLoanRange {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl Default for AffVramLoanRange {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffHeatParams {
    pub decay: f32,
    pub hysteresis: f32,
    pub min_gain: f32,
    pub warmup_ticks: u32,
    pub max_block_credit: u32,
    pub cooldown_steps: u32,
}

impl Default for AffHeatParams {
    fn default() -> Self {
        Self {
            decay: 0.98,
            hysteresis: 1.25,
            min_gain: 1.5,
            warmup_ticks: 0,
            max_block_credit: 0,
            cooldown_steps: 0,
        }
    }
}

impl From<aff_placement::HeatParams> for AffHeatParams {
    fn from(h: aff_placement::HeatParams) -> Self {
        Self {
            decay: h.decay,
            hysteresis: h.hysteresis,
            min_gain: h.min_gain,
            warmup_ticks: h.warmup_ticks,
            max_block_credit: h.max_block_credit,
            cooldown_steps: h.cooldown_steps,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffPlacementEngineConfig {
    pub strategy: u8,
    pub heat: AffHeatParams,
    pub moves_per_tick: u32,
    pub max_lead_blocks: u32,
}

impl Default for AffPlacementEngineConfig {
    fn default() -> Self {
        Self {
            strategy: AffPlacementStrategy::Static as u8,
            heat: AffHeatParams::default(),
            moves_per_tick: 8,
            max_lead_blocks: 2,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AffPlacementStats {
    pub resident_experts: u64,
    pub total_experts: u64,
    pub vram_used_gib: f64,
    pub load_seconds: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AffPlacementEngineStats {
    pub ticks: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub refused: u64,
    pub starved_slab: u64,
    pub starved_pool: u64,
    pub no_slot: u64,
    pub dry: u64,
    pub rounds_total: u64,
    pub no_supply: u64,
    pub distinct_promoted: u64,
    pub readmits: u64,
    pub ssd_staged: u64,
    pub bonus_d2d_promotes: u64,
    pub bonus_d2d_demotes: u64,
    pub bonus_d2d_bytes: u64,
    pub preload_hints: u64,
    pub preload_issued: u64,
    pub loan_promotes: u64,
    pub loan_evicts: u64,
    pub loan_reclaims: u64,
    pub loan_bytes: u64,
    pub prefill_stage_hits: u64,
    pub prefill_stage_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AffVramElasticDeviceStatus {
    pub device: i32,
    pub mapped_mib: u64,
    pub full_mib: u64,
    pub free_mib: u64,
    pub slots: u64,
    pub slots_full: u64,
}

impl From<AffVramElasticDeviceStatus> for aff_core::VramElasticDeviceStatus {
    fn from(d: AffVramElasticDeviceStatus) -> Self {
        Self {
            device: d.device,
            mapped_mib: d.mapped_mib,
            full_mib: d.full_mib,
            free_mib: d.free_mib,
            slots: d.slots,
            slots_full: d.slots_full,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AffVramElasticStatus {
    pub enabled: bool,
    pub reserve_mib: i64,
    pub device: i32,
    pub expert_slots: u64,
    pub expert_slots_full: u64,
    pub expert_cache_mib: u64,
    pub expert_cache_full_mib: u64,
    pub vram_free_mib: u64,
    pub vram_free_on_device_mib: u64,
    pub per_device_count: u32,
    pub per_device: [AffVramElasticDeviceStatus; AFF_GPU_MAX_DEVICES],
    pub note: [c_char; 256],
}

impl Default for AffVramElasticStatus {
    fn default() -> Self {
        Self {
            enabled: false,
            reserve_mib: 0,
            device: -1,
            expert_slots: 0,
            expert_slots_full: 0,
            expert_cache_mib: 0,
            expert_cache_full_mib: 0,
            vram_free_mib: 0,
            vram_free_on_device_mib: 0,
            per_device_count: 0,
            per_device: [AffVramElasticDeviceStatus::default(); AFF_GPU_MAX_DEVICES],
            note: [0; 256],
        }
    }
}

impl AffVramElasticStatus {
    pub fn into_core(self) -> aff_core::VramElasticStatus {
        let n = (self.per_device_count as usize).min(AFF_GPU_MAX_DEVICES);
        aff_core::VramElasticStatus {
            enabled: self.enabled,
            reserve_mib: self.reserve_mib,
            device: self.device,
            expert_slots: self.expert_slots,
            expert_slots_full: self.expert_slots_full,
            expert_cache_mib: self.expert_cache_mib,
            expert_cache_full_mib: self.expert_cache_full_mib,
            vram_free_mib: self.vram_free_mib,
            vram_free_on_device_mib: self.vram_free_on_device_mib,
            per_device: self.per_device[..n]
                .iter()
                .copied()
                .map(aff_core::VramElasticDeviceStatus::from)
                .collect(),
            note: cbuf_to_string(&self.note),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AffGpuDeviceInfo {
    pub index: i32,
    pub cus: i32,
    pub lds_per_block: i32,
    pub vram_total: u64,
    pub vram_free: u64,
    pub name: [c_char; 128],
    pub bus_id: [c_char; 32],
    pub arch: [c_char; 64],
}

impl Default for AffGpuDeviceInfo {
    fn default() -> Self {
        Self {
            index: 0,
            cus: 0,
            lds_per_block: 0,
            vram_total: 0,
            vram_free: 0,
            name: [0; 128],
            bus_id: [0; 32],
            arch: [0; 64],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AffVramSample {
    pub used_gib: f64,
    pub total_gib: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AffDigestItem {
    pub name: [c_char; 96],
    pub hash: u64,
}

impl Default for AffDigestItem {
    fn default() -> Self {
        Self {
            name: [0; 96],
            hash: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AffReaderView {
    pub ctx: *const c_void,
    pub fd: i32,
    pub n_layer: u32,
    pub layers: *const c_void,
    pub profile: *const f32,
    pub expert_offset: Option<unsafe extern "C" fn(*const c_void, u32, u32) -> u64>,
    pub advise_expert: Option<unsafe extern "C" fn(*const c_void, u32, u32, bool)>,
}

impl Default for AffReaderView {
    fn default() -> Self {
        Self {
            ctx: std::ptr::null(),
            fd: -1,
            n_layer: 0,
            layers: std::ptr::null(),
            profile: std::ptr::null(),
            expert_offset: None,
            advise_expert: None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AffHostPoolView {
    pub ctx: *mut c_void,
    pub base: *mut u8,
    pub bytes: u64,
    pub stride: u64,
    pub out_stride: u64,
    pub slots: u64,
    pub stage0: u64,
    pub n_stage: u64,
    pub n_layer: u32,
    pub n_expert: u32,
    pub slots_ro: *const i64,
    pub fetch: Option<unsafe extern "C" fn(*const c_void, u32, u32, *mut u8, usize) -> bool>,
    pub bind: Option<unsafe extern "C" fn(*mut c_void, u32, u32, i64)>,
    pub layer_out_stride_ro: *const u64,
    pub byte_off_ro: *const u64,
}

impl Default for AffHostPoolView {
    fn default() -> Self {
        Self {
            ctx: std::ptr::null_mut(),
            base: std::ptr::null_mut(),
            bytes: 0,
            stride: 0,
            out_stride: 0,
            slots: 0,
            stage0: 0,
            n_stage: 0,
            n_layer: 0,
            n_expert: 0,
            slots_ro: std::ptr::null(),
            fetch: None,
            bind: None,
            layer_out_stride_ro: std::ptr::null(),
            byte_off_ro: std::ptr::null(),
        }
    }
}

pub(crate) fn cbuf_to_string(buf: &[c_char]) -> String {
    let nul = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    if nul == 0 {
        return String::new();
    }
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AffVitBlockWeights {
    pub norm1_w: *const u16,
    pub wqkv_w: *const u16,
    pub wqkv_b: *const u16,
    pub wo_w: *const u16,
    pub wo_b: *const u16,
    pub norm2_w: *const u16,
    pub mlp_w1_w: *const u16,
    pub mlp_w2_w: *const u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AffVitWeights {
    pub patch_w: *const u16,
    pub patch_b: *const u16,
    pub blocks: [AffVitBlockWeights; 32],
    pub post_norm_w: *const u16,
    pub align_w1_w: *const u16,
    pub align_w1_b: *const u16,
    pub align_w2_w: *const u16,
    pub align_w2_b: *const u16,
    pub image_start: *const u16,
    pub image_end: *const u16,
    pub image_nl: *const u16,
}

/// Complete C ABI function-pointer table matching `src/gpu/aff_gpu_capi.h`.
///
/// Using an explicit function table keeps CPU-only workspace builds and unit tests free of
/// link-time dependencies on `libaff_gpu.a` / `libamdhip64.so`, while `feature = "hip-link"`
/// populates it directly from the linked `aff_gpu_*` symbols.
#[derive(Clone, Copy)]
pub struct GpuApi {
    // DenseGpu
    pub dense_new: unsafe extern "C" fn() -> *mut AffDenseGpu,
    pub dense_free: unsafe extern "C" fn(*mut AffDenseGpu),
    pub dense_init: unsafe extern "C" fn(*mut AffDenseGpu, u64, u64, usize, *mut c_char, usize) -> bool,
    pub dense_hc_init: unsafe extern "C" fn(*mut AffDenseGpu, u32, u32, *mut c_char, usize) -> bool,
    pub dense_set_n_slots: unsafe extern "C" fn(*mut AffDenseGpu, u32) -> bool,
    pub dense_n_slots: unsafe extern "C" fn(*const AffDenseGpu) -> u32,
    pub dense_attn_init: unsafe extern "C" fn(
        *mut AffDenseGpu,
        u32,
        u32,
        u32,
        u32,
        u32,
        *const u32,
        u8,
        u64,
        u64,
        *mut c_char,
        usize,
    ) -> bool,
    pub dense_kv_autogrow_start: unsafe extern "C" fn(*mut AffDenseGpu, u64),
    pub dense_kv_autogrow_stop: unsafe extern "C" fn(*mut AffDenseGpu),
    pub dense_batch_init: unsafe extern "C" fn(
        *mut AffDenseGpu,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> bool,
    pub dense_draft_init:
        unsafe extern "C" fn(*mut AffDenseGpu, u32, u32, u32, u32, *mut c_char, usize) -> bool,
    pub dense_reserve_runtime: unsafe extern "C" fn(
        *mut AffDenseGpu,
        u32,
        *const u32,
        u32,
        u32,
        u32,
        *const u8,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> bool,
    pub dense_engram_reserve: unsafe extern "C" fn(*mut AffDenseGpu, u32, u32, u32) -> bool,
    pub dense_set_prefill_reclaim_cb: unsafe extern "C" fn(
        *mut AffDenseGpu,
        Option<unsafe extern "C" fn(*mut c_void)>,
        Option<unsafe extern "C" fn(*mut c_void)>,
        *mut c_void,
    ),
    pub dense_set_prefill_reclaim_range_cb: unsafe extern "C" fn(
        *mut AffDenseGpu,
        Option<
            unsafe extern "C" fn(
                *mut c_void,
                usize,
                *const *const AffVramLoanRange,
                *const usize,
            ),
        >,
        *mut c_void,
    ),
    pub dense_get_dense_ops: unsafe extern "C" fn(*mut AffDenseGpu, *mut c_void, usize) -> bool,
    pub dense_get_batch_ops: unsafe extern "C" fn(*mut AffDenseGpu, *mut c_void, usize) -> bool,
    pub dense_get_route_dev: unsafe extern "C" fn(*const AffDenseGpu, usize, *mut AffRouteDev) -> bool,
    pub dense_moe_ext_arenas: unsafe extern "C" fn(
        *const AffDenseGpu,
        usize,
        *mut *mut c_void,
        *mut usize,
        *mut *mut c_void,
        *mut usize,
        *mut *mut c_void,
        *mut usize,
    ),
    pub dense_vram_loan_ranges:
        unsafe extern "C" fn(*const AffDenseGpu, usize, *mut AffVramLoanRange, usize) -> usize,
    pub dense_set_slot: unsafe extern "C" fn(*mut AffDenseGpu, u32) -> bool,
    pub dense_slot: unsafe extern "C" fn(*const AffDenseGpu) -> u32,
    pub dense_kv_commit_positions:
        unsafe extern "C" fn(*mut AffDenseGpu, u64, *mut c_char, usize) -> bool,
    pub dense_kv_note_position: unsafe extern "C" fn(*mut AffDenseGpu, u64),
    pub dense_kv_backed_positions: unsafe extern "C" fn(*const AffDenseGpu) -> u64,
    pub dense_sync_devices: unsafe extern "C" fn(*mut AffDenseGpu),
    pub dense_tp_reset_seq: unsafe extern "C" fn(*mut AffDenseGpu),
    pub dense_kv_part_geometry:
        unsafe extern "C" fn(*const AffDenseGpu, u8, u32, *mut u64, *mut u64) -> bool,
    pub dense_kv_part_save:
        unsafe extern "C" fn(*const AffDenseGpu, u8, u32, u32, u64, u64, *mut c_void) -> bool,
    pub dense_kv_part_load:
        unsafe extern "C" fn(*mut AffDenseGpu, u8, u32, u32, u64, u64, *const c_void) -> bool,
    pub dense_kv_part_save_async:
        unsafe extern "C" fn(*const AffDenseGpu, u8, u32, u32, u64, u64, *mut c_void) -> bool,
    pub dense_kv_part_load_async:
        unsafe extern "C" fn(*mut AffDenseGpu, u8, u32, u32, u64, u64, *const c_void) -> bool,
    pub dense_kv_part_hash:
        unsafe extern "C" fn(*const AffDenseGpu, u8, u32, u64, u64, usize, *mut u64) -> bool,
    pub dense_kv_sync_rank: unsafe extern "C" fn(*const AffDenseGpu, u32) -> bool,
    pub dense_kv_sync_all: unsafe extern "C" fn(*const AffDenseGpu) -> bool,
    pub dense_digest_weights:
        unsafe extern "C" fn(*const AffDenseGpu, *mut AffDigestItem, usize, *mut usize) -> u64,
    pub dense_kv_layers_debug: unsafe extern "C" fn(*const AffDenseGpu) -> u32,
    pub dense_tap_hash_debug: unsafe extern "C" fn(*mut AffDenseGpu) -> u64,
    pub dense_kv_hash_debug: unsafe extern "C" fn(*mut AffDenseGpu, u32) -> u64,
    pub dense_stats: unsafe extern "C" fn(*const AffDenseGpu, *mut AffDenseGpuStats) -> bool,
    pub dense_batch_cap: unsafe extern "C" fn(*const AffDenseGpu) -> u32,
    pub dense_batch_nb: unsafe extern "C" fn(*const AffDenseGpu) -> u32,
    pub dense_ranks: unsafe extern "C" fn(*const AffDenseGpu) -> usize,
    pub dense_device: unsafe extern "C" fn(*const AffDenseGpu, usize) -> i32,
    pub dense_stream: unsafe extern "C" fn(*const AffDenseGpu, usize) -> *mut c_void,
    pub dense_batch_norm_dev: unsafe extern "C" fn(*const AffDenseGpu, usize) -> *mut f32,
    pub dense_batch_block_dev: unsafe extern "C" fn(*const AffDenseGpu, usize) -> *mut f32,
    pub dense_batch_shexp_event: unsafe extern "C" fn(*const AffDenseGpu, usize) -> *mut c_void,
    pub dense_clear_batch_shexp_event: unsafe extern "C" fn(*mut AffDenseGpu, usize),
    pub placement_batch_ptrs:
        unsafe extern "C" fn(*const AffDenseGpu, usize) -> AffPlacementBatchPtrs,

    // StaticPlacement
    pub placement_new: unsafe extern "C" fn() -> *mut AffPlacement,
    pub placement_free: unsafe extern "C" fn(*mut AffPlacement),
    pub placement_init: unsafe extern "C" fn(
        *mut AffPlacement,
        *const c_void,
        *const c_void,
        f64,
        u32,
        u32,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> bool,
    pub placement_init_with_views: unsafe extern "C" fn(
        *mut AffPlacement,
        *const AffReaderView,
        u32,
        u32,
        u32,
        *const f32,
        usize,
        f64,
        u32,
        u32,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> bool,
    pub placement_set_rank_plan: unsafe extern "C" fn(*mut AffPlacement, *const i32, usize),
    pub placement_set_route_trace_tag: unsafe extern "C" fn(*mut AffPlacement, c_char),
    pub placement_reserve_shadow_slots: unsafe extern "C" fn(*mut AffPlacement, u32),
    pub placement_set_driver_headroom_mib: unsafe extern "C" fn(*mut AffPlacement, f64),
    pub placement_set_vram_elastic: unsafe extern "C" fn(*mut AffPlacement, bool, usize),
    pub placement_set_ext_batch_arenas:
        unsafe extern "C" fn(*mut AffPlacement, usize, *mut c_void, usize, *mut c_void, usize),
    pub placement_set_ext_ba8_narrow:
        unsafe extern "C" fn(*mut AffPlacement, usize, *mut c_void, usize),
    pub placement_set_host_pool: unsafe extern "C" fn(*mut AffPlacement, *const c_void) -> bool,
    pub placement_set_host_pool_view:
        unsafe extern "C" fn(*mut AffPlacement, *const AffHostPoolView) -> bool,
    pub placement_engine_init: unsafe extern "C" fn(
        *mut AffPlacement,
        *mut c_void,
        *const AffPlacementEngineConfig,
        *mut c_char,
        usize,
    ) -> bool,
    pub placement_engine_init_view: unsafe extern "C" fn(
        *mut AffPlacement,
        *const AffHostPoolView,
        *const AffPlacementEngineConfig,
        *mut c_char,
        usize,
    ) -> bool,
    pub placement_run_batch_from_dense: unsafe extern "C" fn(
        *mut AffPlacement,
        *mut AffDenseGpu,
        u32,
        *const u32,
        *const f32,
        u32,
        u32,
        u32,
        u32,
        f32,
        *mut u8,
    ) -> u32,
    pub env_cache_freeze: unsafe extern "C" fn(bool),
    pub placement_seed_heat: unsafe extern "C" fn(*mut AffPlacement, *const f32, usize),
    pub placement_set_compute_streams:
        unsafe extern "C" fn(*mut AffPlacement, *const *mut c_void, usize),
    pub placement_set_vram_loan_ranges:
        unsafe extern "C" fn(*mut AffPlacement, usize, *const AffVramLoanRange, usize) -> bool,
    pub placement_run_batch_device: unsafe extern "C" fn(
        *mut AffPlacement,
        u32,
        *const u32,
        *const f32,
        u32,
        u32,
        *const *const f32,
        *const *mut f32,
        u32,
        u32,
        u32,
        f32,
        *const *mut c_void,
        *mut u8,
        *const AffRouteDev,
        *const *mut c_void,
        *mut u8,
    ) -> u32,
    pub placement_enabled: unsafe extern "C" fn(*const AffPlacement) -> bool,
    pub placement_resident: unsafe extern "C" fn(*const AffPlacement, u32, u32) -> bool,
    pub placement_device_dispatch: unsafe extern "C" fn(*const AffPlacement, u32) -> bool,
    pub placement_preload_experts:
        unsafe extern "C" fn(*mut AffPlacement, u32, *const u32, u32, *const *mut c_void),
    pub placement_pool_tf: unsafe extern "C" fn(*mut c_void, u32, *const u8, *mut u8),
    pub placement_pool_out_stride: unsafe extern "C" fn(*const AffPlacement) -> u64,
    pub placement_reclaim_vram_loan: unsafe extern "C" fn(*mut AffPlacement),
    pub placement_reclaim_vram_loan_used: unsafe extern "C" fn(
        *mut AffPlacement,
        usize,
        *const *const AffVramLoanRange,
        *const usize,
    ),
    pub placement_mark_vram_loan_eligible: unsafe extern "C" fn(*mut AffPlacement, bool),
    pub placement_stats: unsafe extern "C" fn(*const AffPlacement, *mut AffPlacementStats) -> bool,
    pub placement_bonus_shards: unsafe extern "C" fn(*const AffPlacement) -> u64,
    pub placement_engine_stats:
        unsafe extern "C" fn(*const AffPlacement, *mut AffPlacementEngineStats) -> bool,
    pub placement_engine_running: unsafe extern "C" fn(*const AffPlacement) -> bool,
    pub placement_engine_report: unsafe extern "C" fn(*const AffPlacement),
    pub placement_snapshot_plane: unsafe extern "C" fn(
        *const AffPlacement,
        *mut f32,
        *mut usize,
        *mut u8,
        *mut usize,
        *mut u32,
        *mut usize,
    ),
    pub placement_save_heat_profile:
        unsafe extern "C" fn(*const AffPlacement, *const c_char, *mut c_char, usize) -> bool,
    pub placement_digest_invariants:
        unsafe extern "C" fn(*const AffPlacement, *mut AffDigestItem, usize, *mut usize) -> u64,
    pub placement_vram_elastic_enabled: unsafe extern "C" fn(*const AffPlacement) -> bool,
    pub placement_vram_elastic_resize: unsafe extern "C" fn(
        *mut AffPlacement,
        i64,
        i32,
        *mut AffVramElasticStatus,
        *mut c_char,
        usize,
    ) -> bool,
    pub placement_vram_elastic_status:
        unsafe extern "C" fn(*const AffPlacement, *mut AffVramElasticStatus) -> bool,
    pub placement_imatrix_init: unsafe extern "C" fn(
        *mut AffPlacement,
        u32,
        u32,
        *const c_char,
        *mut c_char,
        usize,
    ) -> bool,
    pub placement_imatrix_flush_chunk: unsafe extern "C" fn(*mut AffPlacement),
    pub placement_imatrix_save_gguf: unsafe extern "C" fn(
        *const AffPlacement,
        *const c_char,
        *const c_char,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> bool,
    pub placement_imatrix_loaded_chunks: unsafe extern "C" fn(*const AffPlacement) -> u32,
    pub placement_publish_base_card: unsafe extern "C" fn(*mut AffPlacement, usize, usize),
    pub placement_plc_at: unsafe extern "C" fn(*const AffPlacement, usize, u32, u32) -> u64,
    pub placement_n_layer: unsafe extern "C" fn(*const AffPlacement) -> u32,
    pub placement_n_expert: unsafe extern "C" fn(*const AffPlacement) -> u32,
    pub placement_devices: unsafe extern "C" fn(*const AffPlacement, *mut i32, usize) -> usize,

    // VirtualSpan
    pub vspan_new: unsafe extern "C" fn() -> *mut AffVirtualSpan,
    pub vspan_free: unsafe extern "C" fn(*mut AffVirtualSpan),
    pub vspan_granularity: unsafe extern "C" fn(i32, *mut usize, *mut c_char, usize) -> bool,
    pub vspan_reserve:
        unsafe extern "C" fn(*mut AffVirtualSpan, i32, usize, *mut c_char, usize) -> bool,
    pub vspan_commit_to: unsafe extern "C" fn(
        *mut AffVirtualSpan,
        usize,
        *mut c_void,
        *mut c_char,
        usize,
    ) -> bool,
    pub vspan_commit_segments: unsafe extern "C" fn(
        *mut AffVirtualSpan,
        usize,
        usize,
        *mut c_void,
        *mut c_char,
        usize,
    ) -> bool,
    pub vspan_decommit_to:
        unsafe extern "C" fn(*mut AffVirtualSpan, usize, *mut c_char, usize) -> bool,
    pub vspan_ptr: unsafe extern "C" fn(*const AffVirtualSpan) -> *mut c_void,
    pub vspan_reserved: unsafe extern "C" fn(*const AffVirtualSpan) -> usize,
    pub vspan_committed: unsafe extern "C" fn(*const AffVirtualSpan) -> usize,
    pub vspan_granularity_bytes: unsafe extern "C" fn(*const AffVirtualSpan) -> usize,
    pub vspan_segment_count: unsafe extern "C" fn(*const AffVirtualSpan) -> usize,
    pub vspan_release: unsafe extern "C" fn(*mut AffVirtualSpan),

    // Keepalive & HIP device utilities
    pub keepalive_ping: unsafe extern "C" fn(i32) -> bool,
    pub keepalive_notify_active: unsafe extern "C" fn(i32),
    pub gfx12_devices: unsafe extern "C" fn(*mut i32, usize) -> usize,
    pub device_info:
        unsafe extern "C" fn(i32, *mut AffGpuDeviceInfo, *mut c_char, usize) -> bool,
    pub free_vram_checked: unsafe extern "C" fn(i32, *mut u64, *mut u64) -> bool,
    pub pci_bus_id: unsafe extern "C" fn(i32, *mut c_char, usize) -> bool,
    pub vram_sample: unsafe extern "C" fn(*mut AffVramSample, usize) -> usize,
    pub pin_host: unsafe extern "C" fn(*mut c_void, usize) -> bool,
    pub unpin_host: unsafe extern "C" fn(*mut c_void),

    // Wave 5 bridge shims
    pub ops_layout_sizes:
        unsafe extern "C" fn(*mut usize, *mut usize, *mut usize, *mut usize, *mut usize),
    pub xrank_compared: unsafe extern "C" fn() -> u64,
    pub dense_embed_init:
        unsafe extern "C" fn(*mut AffDenseGpu, u64, u64, *const c_void, *mut c_char, usize) -> bool,
    pub dense_embed_uva_ptr: unsafe extern "C" fn(*const AffDenseGpu) -> *const u16,
    pub reader_open: unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> *mut AffCppReader,
    pub reader_free: unsafe extern "C" fn(*mut AffCppReader),
    pub reader_set_profile_override:
        unsafe extern "C" fn(*mut AffCppReader, *const f32, u64, *mut c_char, usize) -> bool,
    pub reader_release_cache: unsafe extern "C" fn(*const AffCppReader) -> u64,
    pub reader_as_cpp: unsafe extern "C" fn(*const AffCppReader) -> *const c_void,
    pub codebook_new:
        unsafe extern "C" fn(u32, u32, u32, *const f32, usize) -> *mut AffCppCodebook,
    pub codebook_free: unsafe extern "C" fn(*mut AffCppCodebook),
    pub codebook_as_cpp: unsafe extern "C" fn(*const AffCppCodebook) -> *const c_void,
    pub host_pool_new: unsafe extern "C" fn() -> *mut AffCppHostPool,
    pub host_pool_free: unsafe extern "C" fn(*mut AffCppHostPool),
    pub host_pool_init: unsafe extern "C" fn(
        *mut AffCppHostPool,
        *const AffCppReader,
        u64,
        Option<unsafe extern "C" fn(*mut c_void, u32, u32) -> bool>,
        *mut c_void,
        u32,
        u32,
        Option<unsafe extern "C" fn(*mut c_void, u32, *const u8, *mut u8)>,
        *mut c_void,
        u64,
        u64,
        u64,
        *mut c_char,
        usize,
    ) -> bool,
    pub host_pool_enabled: unsafe extern "C" fn(*const AffCppHostPool) -> bool,
    pub host_pool_stats: unsafe extern "C" fn(*const AffCppHostPool, *mut AffHostPoolStats) -> bool,
    pub host_pool_as_cpp: unsafe extern "C" fn(*const AffCppHostPool) -> *const c_void,
    pub host_pool_as_cpp_mut: unsafe extern "C" fn(*mut AffCppHostPool) -> *mut c_void,
    pub block_timed: unsafe extern "C" fn() -> bool,
    pub drain_ns_now: unsafe extern "C" fn() -> u64,
    pub drain_count: unsafe extern "C" fn() -> u64,
    pub drain_max_ns: unsafe extern "C" fn() -> u64,
    pub drain_slow: unsafe extern "C" fn() -> u64,
    pub drain_max_at: unsafe extern "C" fn() -> u64,
    pub drain_reset_peaks: unsafe extern "C" fn(),
    pub block_site_count: unsafe extern "C" fn() -> usize,
    pub block_site_read:
        unsafe extern "C" fn(usize, *mut u64, *mut u64, *mut u64, bool) -> *const c_char,
    pub route_trace_open: unsafe extern "C" fn(*const c_char, u32, u32, u32) -> bool,
    pub route_trace_resident: unsafe extern "C" fn(u32, *const u32, u32),
    pub vit_warmup: unsafe extern "C" fn(*mut AffDenseGpu, *mut c_char, usize) -> bool,
    pub vit_forward_bf16: unsafe extern "C" fn(
        *mut AffDenseGpu,
        *const AffVitWeights,
        *const f32,
        u32,
        u32,
        *mut f32,
        *mut u32,
        *mut c_char,
        usize,
    ) -> bool,
    pub ui_set_bridge: unsafe extern "C" fn(Option<AffUiSinkFn>, Option<AffUiTeardownFn>),
}

static GLOBAL_API: OnceLock<&'static GpuApi> = OnceLock::new();

pub fn register_global_api(api: &'static GpuApi) -> bool {
    GLOBAL_API.set(api).is_ok()
}

pub fn global_api() -> Option<&'static GpuApi> {
    #[cfg(feature = "hip-link")]
    {
        Some(GLOBAL_API.get_or_init(|| linked_api()))
    }
    #[cfg(not(feature = "hip-link"))]
    {
        GLOBAL_API.get().copied()
    }
}

#[cfg(feature = "hip-link")]
mod linked {
    use super::*;

    extern "C" {
        fn aff_gpu_dense_new() -> *mut AffDenseGpu;
        fn aff_gpu_dense_free(g: *mut AffDenseGpu);
        fn aff_gpu_dense_init(g: *mut AffDenseGpu, max_rows: u64, max_cols: u64, want_ranks: usize, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_hc_init(g: *mut AffDenseGpu, n_embd: u32, n_hc: u32, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_set_n_slots(g: *mut AffDenseGpu, n: u32) -> bool;
        fn aff_gpu_dense_n_slots(g: *const AffDenseGpu) -> u32;
        fn aff_gpu_dense_attn_init(g: *mut AffDenseGpu, n_layer: u32, n_head: u32, width: u32, n_rot: u32, sliding: u32, comp_rows: *const u32, kv_dtype: u8, max_pos: u64, init_pos: u64, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_kv_autogrow_start(g: *mut AffDenseGpu, margin: u64);
        fn aff_gpu_dense_kv_autogrow_stop(g: *mut AffDenseGpu);
        fn aff_gpu_dense_batch_init(g: *mut AffDenseGpu, max_tokens: u32, n_embd: u32, n_hc: u32, n_head: u32, width: u32, max_mid: u32, vocab: u32, index_topk: u32, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_draft_init(g: *mut AffDenseGpu, n_embd: u32, tap_in: u32, vocab: u32, markov_rank: u32, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_reserve_runtime(g: *mut AffDenseGpu, n_layer: u32, ratios: *const u32, width: u32, idx_dim: u32, idx_heads: u32, key_layers: *const u8, cand_block: u32, cand_topk_blocks: u32, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_engram_reserve(g: *mut AffDenseGpu, tile: u32, in_dim: u32, out_dim: u32) -> bool;
        fn aff_gpu_dense_set_prefill_reclaim_cb(g: *mut AffDenseGpu, pre_cb: Option<unsafe extern "C" fn(*mut c_void)>, post_cb: Option<unsafe extern "C" fn(*mut c_void)>, ctx: *mut c_void);
        fn aff_gpu_dense_set_prefill_reclaim_range_cb(g: *mut AffDenseGpu, cb: Option<unsafe extern "C" fn(*mut c_void, usize, *const *const AffVramLoanRange, *const usize)>, ctx: *mut c_void);
        fn aff_gpu_dense_get_dense_ops(g: *mut AffDenseGpu, out_dense_ops: *mut c_void, sizeof_dense_ops: usize) -> bool;
        fn aff_gpu_dense_get_batch_ops(g: *mut AffDenseGpu, out_batch_ops: *mut c_void, sizeof_batch_ops: usize) -> bool;
        fn aff_gpu_dense_get_route_dev(g: *const AffDenseGpu, rank: usize, out: *mut AffRouteDev) -> bool;
        fn aff_gpu_dense_moe_ext_arenas(g: *const AffDenseGpu, rank: usize, bydn_ptr: *mut *mut c_void, bydn_bytes: *mut usize, ba8_ptr: *mut *mut c_void, ba8_bytes: *mut usize, ba8_narrow_ptr: *mut *mut c_void, ba8_narrow_bytes: *mut usize);
        fn aff_gpu_dense_vram_loan_ranges(g: *const AffDenseGpu, rank: usize, out: *mut AffVramLoanRange, cap: usize) -> usize;
        fn aff_gpu_dense_set_slot(g: *mut AffDenseGpu, slot: u32) -> bool;
        fn aff_gpu_dense_slot(g: *const AffDenseGpu) -> u32;
        fn aff_gpu_dense_kv_commit_positions(g: *mut AffDenseGpu, positions: u64, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_kv_note_position(g: *mut AffDenseGpu, pos: u64);
        fn aff_gpu_dense_kv_backed_positions(g: *const AffDenseGpu) -> u64;
        fn aff_gpu_dense_sync_devices(g: *mut AffDenseGpu);
        fn aff_gpu_dense_tp_reset_seq(g: *mut AffDenseGpu);
        fn aff_gpu_dense_kv_part_geometry(g: *const AffDenseGpu, part: u8, layer: u32, row_bytes: *mut u64, rows: *mut u64) -> bool;
        fn aff_gpu_dense_kv_part_save(g: *const AffDenseGpu, part: u8, layer: u32, rank: u32, row0: u64, nrows: u64, dst: *mut c_void) -> bool;
        fn aff_gpu_dense_kv_part_load(g: *mut AffDenseGpu, part: u8, layer: u32, rank: u32, row0: u64, nrows: u64, src: *const c_void) -> bool;
        fn aff_gpu_dense_kv_part_save_async(g: *const AffDenseGpu, part: u8, layer: u32, rank: u32, row0: u64, nrows: u64, dst: *mut c_void) -> bool;
        fn aff_gpu_dense_kv_part_load_async(g: *mut AffDenseGpu, part: u8, layer: u32, rank: u32, row0: u64, nrows: u64, src: *const c_void) -> bool;
        fn aff_gpu_dense_kv_part_hash(g: *const AffDenseGpu, part: u8, layer: u32, row0: u64, nrows: u64, rank: usize, h: *mut u64) -> bool;
        fn aff_gpu_dense_kv_sync_rank(g: *const AffDenseGpu, rank: u32) -> bool;
        fn aff_gpu_dense_kv_sync_all(g: *const AffDenseGpu) -> bool;
        fn aff_gpu_dense_digest_weights(g: *const AffDenseGpu, out: *mut AffDigestItem, cap: usize, out_count: *mut usize) -> u64;
        fn aff_gpu_dense_kv_layers_debug(g: *const AffDenseGpu) -> u32;
        fn aff_gpu_dense_tap_hash_debug(g: *mut AffDenseGpu) -> u64;
        fn aff_gpu_dense_kv_hash_debug(g: *mut AffDenseGpu, layer: u32) -> u64;
        fn aff_gpu_dense_stats(g: *const AffDenseGpu, out: *mut AffDenseGpuStats) -> bool;
        fn aff_gpu_dense_batch_cap(g: *const AffDenseGpu) -> u32;
        fn aff_gpu_dense_batch_nb(g: *const AffDenseGpu) -> u32;
        fn aff_gpu_dense_ranks(g: *const AffDenseGpu) -> usize;
        fn aff_gpu_dense_device(g: *const AffDenseGpu, rank: usize) -> i32;
        fn aff_gpu_dense_stream(g: *const AffDenseGpu, rank: usize) -> *mut c_void;
        fn aff_gpu_dense_batch_norm_dev(g: *const AffDenseGpu, rank: usize) -> *mut f32;
        fn aff_gpu_dense_batch_block_dev(g: *const AffDenseGpu, rank: usize) -> *mut f32;
        fn aff_gpu_dense_batch_shexp_event(g: *const AffDenseGpu, rank: usize) -> *mut c_void;
        fn aff_gpu_dense_clear_batch_shexp_event(g: *mut AffDenseGpu, rank: usize);
        fn aff_gpu_placement_batch_ptrs(g: *const AffDenseGpu, rank: usize) -> AffPlacementBatchPtrs;

        fn aff_gpu_placement_new() -> *mut AffPlacement;
        fn aff_gpu_placement_free(p: *mut AffPlacement);
        fn aff_gpu_placement_init(p: *mut AffPlacement, aff_reader: *const c_void, codebook: *const c_void, vram_budget_gib_per_gpu: f64, n_layer: u32, n_expert: u32, batch_tok: u32, k: u32, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_init_with_views(p: *mut AffPlacement, aff_view: *const AffReaderView, cb_variants: u32, cb_k: u32, cb_pair: u32, cb_values: *const f32, cb_values_len: usize, vram_budget_gib_per_gpu: f64, n_layer: u32, n_expert: u32, batch_tok: u32, k: u32, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_set_rank_plan(p: *mut AffPlacement, devs: *const i32, n: usize);
        fn aff_gpu_placement_set_route_trace_tag(p: *mut AffPlacement, tag: c_char);
        fn aff_gpu_placement_reserve_shadow_slots(p: *mut AffPlacement, n: u32);
        fn aff_gpu_placement_set_driver_headroom_mib(p: *mut AffPlacement, m: f64);
        fn aff_gpu_placement_set_vram_elastic(p: *mut AffPlacement, on: bool, seg_mib: usize);
        fn aff_gpu_placement_set_ext_batch_arenas(p: *mut AffPlacement, dv: usize, bydn: *mut c_void, bydn_bytes: usize, ba8: *mut c_void, ba8_bytes: usize);
        fn aff_gpu_placement_set_ext_ba8_narrow(p: *mut AffPlacement, dv: usize, ba8_narrow: *mut c_void, bytes: usize);
        fn aff_gpu_placement_set_host_pool(p: *mut AffPlacement, host_pool: *const c_void) -> bool;
        fn aff_gpu_placement_set_host_pool_view(p: *mut AffPlacement, pool_view: *const AffHostPoolView) -> bool;
        fn aff_gpu_placement_engine_init(p: *mut AffPlacement, host_pool_mut: *mut c_void, cfg: *const AffPlacementEngineConfig, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_engine_init_view(p: *mut AffPlacement, pool_view: *const AffHostPoolView, cfg: *const AffPlacementEngineConfig, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_run_batch_from_dense(p: *mut AffPlacement, g: *mut AffDenseGpu, layer: u32, sel: *const u32, w: *const f32, nb_tok: u32, k: u32, hidden: u32, inter: u32, limit: f32, handled: *mut u8) -> u32;
        fn aff_gpu_env_cache_freeze(on: bool);
        fn aff_gpu_placement_seed_heat(p: *mut AffPlacement, heat: *const f32, n: usize);
        fn aff_gpu_placement_set_compute_streams(p: *mut AffPlacement, streams: *const *mut c_void, n: usize);
        fn aff_gpu_placement_set_vram_loan_ranges(p: *mut AffPlacement, dv: usize, ranges: *const AffVramLoanRange, n: usize) -> bool;
        fn aff_gpu_placement_run_batch_device(p: *mut AffPlacement, layer: u32, sel: *const u32, w: *const f32, nb_tok: u32, k: u32, d_x: *const *const f32, d_block: *const *mut f32, nb_stride: u32, hidden: u32, inter: u32, limit: f32, streams: *const *mut c_void, handled: *mut u8, route: *const AffRouteDev, block_wait_ev: *const *mut c_void, block_wait_done: *mut u8) -> u32;
        fn aff_gpu_placement_enabled(p: *const AffPlacement) -> bool;
        fn aff_gpu_placement_resident(p: *const AffPlacement, layer: u32, expert: u32) -> bool;
        fn aff_gpu_placement_device_dispatch(p: *const AffPlacement, layer: u32) -> bool;
        fn aff_gpu_placement_preload_experts(p: *mut AffPlacement, layer: u32, experts: *const u32, n: u32, streams: *const *mut c_void);
        fn aff_gpu_placement_pool_tf(placement_ctx: *mut c_void, layer: u32, src: *const u8, dst: *mut u8);
        fn aff_gpu_placement_pool_out_stride(p: *const AffPlacement) -> u64;
        fn aff_gpu_placement_reclaim_vram_loan(p: *mut AffPlacement);
        fn aff_gpu_placement_reclaim_vram_loan_used(p: *mut AffPlacement, n_ranks: usize, used_per_rank: *const *const AffVramLoanRange, counts: *const usize);
        fn aff_gpu_placement_mark_vram_loan_eligible(p: *mut AffPlacement, on: bool);
        fn aff_gpu_placement_stats(p: *const AffPlacement, out: *mut AffPlacementStats) -> bool;
        fn aff_gpu_placement_bonus_shards(p: *const AffPlacement) -> u64;
        fn aff_gpu_placement_engine_stats(p: *const AffPlacement, out: *mut AffPlacementEngineStats) -> bool;
        fn aff_gpu_placement_engine_running(p: *const AffPlacement) -> bool;
        fn aff_gpu_placement_engine_report(p: *const AffPlacement);
        fn aff_gpu_placement_snapshot_plane(p: *const AffPlacement, heat_out: *mut f32, heat_len: *mut usize, tier_out: *mut u8, tier_len: *mut usize, per_layer_out: *mut u32, per_layer_len: *mut usize);
        fn aff_gpu_placement_save_heat_profile(p: *const AffPlacement, path: *const c_char, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_digest_invariants(p: *const AffPlacement, out: *mut AffDigestItem, cap: usize, out_count: *mut usize) -> u64;
        fn aff_gpu_placement_vram_elastic_enabled(p: *const AffPlacement) -> bool;
        fn aff_gpu_placement_vram_elastic_resize(p: *mut AffPlacement, reserve_mib: i64, device: i32, out: *mut AffVramElasticStatus, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_vram_elastic_status(p: *const AffPlacement, out: *mut AffVramElasticStatus) -> bool;
        fn aff_gpu_placement_imatrix_init(p: *mut AffPlacement, hidden: u32, inter_full: u32, in_path: *const c_char, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_imatrix_flush_chunk(p: *mut AffPlacement);
        fn aff_gpu_placement_imatrix_save_gguf(p: *const AffPlacement, path: *const c_char, dataset: *const c_char, chunk_count: u32, chunk_size: u32, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_placement_imatrix_loaded_chunks(p: *const AffPlacement) -> u32;
        fn aff_gpu_placement_publish_base_card(p: *mut AffPlacement, dv: usize, idx: usize);
        fn aff_gpu_placement_plc_at(p: *const AffPlacement, dv: usize, layer: u32, e: u32) -> u64;
        fn aff_gpu_placement_n_layer(p: *const AffPlacement) -> u32;
        fn aff_gpu_placement_n_expert(p: *const AffPlacement) -> u32;
        fn aff_gpu_placement_devices(p: *const AffPlacement, out: *mut i32, cap: usize) -> usize;

        fn aff_gpu_vspan_new() -> *mut AffVirtualSpan;
        fn aff_gpu_vspan_free(s: *mut AffVirtualSpan);
        fn aff_gpu_vspan_granularity(dev: i32, out: *mut usize, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_vspan_reserve(s: *mut AffVirtualSpan, dev: i32, bytes: usize, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_vspan_commit_to(s: *mut AffVirtualSpan, bytes: usize, zero_stream: *mut c_void, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_vspan_commit_segments(s: *mut AffVirtualSpan, target_bytes: usize, seg_bytes: usize, zero_stream: *mut c_void, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_vspan_decommit_to(s: *mut AffVirtualSpan, bytes: usize, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_vspan_ptr(s: *const AffVirtualSpan) -> *mut c_void;
        fn aff_gpu_vspan_reserved(s: *const AffVirtualSpan) -> usize;
        fn aff_gpu_vspan_committed(s: *const AffVirtualSpan) -> usize;
        fn aff_gpu_vspan_granularity_bytes(s: *const AffVirtualSpan) -> usize;
        fn aff_gpu_vspan_segment_count(s: *const AffVirtualSpan) -> usize;
        fn aff_gpu_vspan_release(s: *mut AffVirtualSpan);

        fn aff_gpu_keepalive_ping(dev: i32) -> bool;
        fn aff_gpu_keepalive_notify_active(dev: i32);
        fn aff_gpu_gfx12_devices(out: *mut i32, cap: usize) -> usize;
        fn aff_gpu_device_info(dev: i32, out: *mut AffGpuDeviceInfo, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_free_vram_checked(dev: i32, free_bytes: *mut u64, total_bytes: *mut u64) -> bool;
        fn aff_gpu_pci_bus_id(dev: i32, buf: *mut c_char, cap: usize) -> bool;
        fn aff_gpu_vram_sample(out: *mut AffVramSample, cap: usize) -> usize;
        fn aff_gpu_pin_host(ptr: *mut c_void, bytes: usize) -> bool;
        fn aff_gpu_unpin_host(ptr: *mut c_void);

        fn aff_gpu_ops_layout_sizes(dense_ops_sz: *mut usize, batch_ops_sz: *mut usize, compress_args_sz: *mut usize, index_args_sz: *mut usize, pos_draw_sz: *mut usize);
        fn aff_gpu_xrank_compared() -> u64;
        fn aff_gpu_dense_embed_init(g: *mut AffDenseGpu, vocab: u64, n_embd: u64, src: *const c_void, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_dense_embed_uva_ptr(g: *const AffDenseGpu) -> *const u16;
        fn aff_gpu_reader_open(path: *const c_char, err: *mut c_char, err_cap: usize) -> *mut AffCppReader;
        fn aff_gpu_reader_free(r: *mut AffCppReader);
        fn aff_gpu_reader_set_profile_override(r: *mut AffCppReader, prof: *const f32, count: u64, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_reader_release_cache(r: *const AffCppReader) -> u64;
        fn aff_gpu_reader_as_cpp(r: *const AffCppReader) -> *const c_void;
        fn aff_gpu_codebook_new(variants: u32, k: u32, pair: u32, values: *const f32, n: usize) -> *mut AffCppCodebook;
        fn aff_gpu_codebook_free(cb: *mut AffCppCodebook);
        fn aff_gpu_codebook_as_cpp(cb: *const AffCppCodebook) -> *const c_void;
        fn aff_gpu_host_pool_new() -> *mut AffCppHostPool;
        fn aff_gpu_host_pool_free(p: *mut AffCppHostPool);
        fn aff_gpu_host_pool_init(p: *mut AffCppHostPool, reader: *const AffCppReader, budget_bytes: u64, wanted: Option<unsafe extern "C" fn(*mut c_void, u32, u32) -> bool>, wanted_ctx: *mut c_void, n_layer: u32, n_expert: u32, tf: Option<unsafe extern "C" fn(*mut c_void, u32, *const u8, *mut u8)>, tf_ctx: *mut c_void, out_stride: u64, n_stage: u64, reserve_bytes: u64, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_host_pool_enabled(p: *const AffCppHostPool) -> bool;
        fn aff_gpu_host_pool_stats(p: *const AffCppHostPool, out: *mut AffHostPoolStats) -> bool;
        fn aff_gpu_host_pool_as_cpp(p: *const AffCppHostPool) -> *const c_void;
        fn aff_gpu_host_pool_as_cpp_mut(p: *mut AffCppHostPool) -> *mut c_void;
        fn aff_gpu_block_timed() -> bool;
        fn aff_gpu_drain_ns_now() -> u64;
        fn aff_gpu_drain_count() -> u64;
        fn aff_gpu_drain_max_ns() -> u64;
        fn aff_gpu_drain_slow() -> u64;
        fn aff_gpu_drain_max_at() -> u64;
        fn aff_gpu_drain_reset_peaks();
        fn aff_gpu_block_site_count() -> usize;
        fn aff_gpu_block_site_read(idx: usize, count_out: *mut u64, ns_out: *mut u64, max_ns_out: *mut u64, reset_max: bool) -> *const c_char;
        fn aff_gpu_route_trace_open(path: *const c_char, n_layer: u32, n_expert: u32, k: u32) -> bool;
        fn aff_gpu_route_trace_resident(layer: u32, experts: *const u32, n: u32);
        fn aff_gpu_vit_warmup(dense: *mut AffDenseGpu, err: *mut c_char, err_cap: usize) -> bool;
        fn aff_gpu_vit_forward_bf16(
            dense: *mut AffDenseGpu,
            weights: *const AffVitWeights,
            pixels_f32: *const f32,
            width: u32,
            height: u32,
            out_f32: *mut f32,
            out_ntok: *mut u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> bool;
        fn aff_gpu_ui_set_bridge(sink: Option<AffUiSinkFn>, teardown: Option<AffUiTeardownFn>);
    }

    pub static LINKED_API: GpuApi = GpuApi {
        dense_new: aff_gpu_dense_new,
        dense_free: aff_gpu_dense_free,
        dense_init: aff_gpu_dense_init,
        dense_hc_init: aff_gpu_dense_hc_init,
        dense_set_n_slots: aff_gpu_dense_set_n_slots,
        dense_n_slots: aff_gpu_dense_n_slots,
        dense_attn_init: aff_gpu_dense_attn_init,
        dense_kv_autogrow_start: aff_gpu_dense_kv_autogrow_start,
        dense_kv_autogrow_stop: aff_gpu_dense_kv_autogrow_stop,
        dense_batch_init: aff_gpu_dense_batch_init,
        dense_draft_init: aff_gpu_dense_draft_init,
        dense_reserve_runtime: aff_gpu_dense_reserve_runtime,
        dense_engram_reserve: aff_gpu_dense_engram_reserve,
        dense_set_prefill_reclaim_cb: aff_gpu_dense_set_prefill_reclaim_cb,
        dense_set_prefill_reclaim_range_cb: aff_gpu_dense_set_prefill_reclaim_range_cb,
        dense_get_dense_ops: aff_gpu_dense_get_dense_ops,
        dense_get_batch_ops: aff_gpu_dense_get_batch_ops,
        dense_get_route_dev: aff_gpu_dense_get_route_dev,
        dense_moe_ext_arenas: aff_gpu_dense_moe_ext_arenas,
        dense_vram_loan_ranges: aff_gpu_dense_vram_loan_ranges,
        dense_set_slot: aff_gpu_dense_set_slot,
        dense_slot: aff_gpu_dense_slot,
        dense_kv_commit_positions: aff_gpu_dense_kv_commit_positions,
        dense_kv_note_position: aff_gpu_dense_kv_note_position,
        dense_kv_backed_positions: aff_gpu_dense_kv_backed_positions,
        dense_sync_devices: aff_gpu_dense_sync_devices,
        dense_tp_reset_seq: aff_gpu_dense_tp_reset_seq,
        dense_kv_part_geometry: aff_gpu_dense_kv_part_geometry,
        dense_kv_part_save: aff_gpu_dense_kv_part_save,
        dense_kv_part_load: aff_gpu_dense_kv_part_load,
        dense_kv_part_save_async: aff_gpu_dense_kv_part_save_async,
        dense_kv_part_load_async: aff_gpu_dense_kv_part_load_async,
        dense_kv_part_hash: aff_gpu_dense_kv_part_hash,
        dense_kv_sync_rank: aff_gpu_dense_kv_sync_rank,
        dense_kv_sync_all: aff_gpu_dense_kv_sync_all,
        dense_digest_weights: aff_gpu_dense_digest_weights,
        dense_kv_layers_debug: aff_gpu_dense_kv_layers_debug,
        dense_tap_hash_debug: aff_gpu_dense_tap_hash_debug,
        dense_kv_hash_debug: aff_gpu_dense_kv_hash_debug,
        dense_stats: aff_gpu_dense_stats,
        dense_batch_cap: aff_gpu_dense_batch_cap,
        dense_batch_nb: aff_gpu_dense_batch_nb,
        dense_ranks: aff_gpu_dense_ranks,
        dense_device: aff_gpu_dense_device,
        dense_stream: aff_gpu_dense_stream,
        dense_batch_norm_dev: aff_gpu_dense_batch_norm_dev,
        dense_batch_block_dev: aff_gpu_dense_batch_block_dev,
        dense_batch_shexp_event: aff_gpu_dense_batch_shexp_event,
        dense_clear_batch_shexp_event: aff_gpu_dense_clear_batch_shexp_event,
        placement_batch_ptrs: aff_gpu_placement_batch_ptrs,

        placement_new: aff_gpu_placement_new,
        placement_free: aff_gpu_placement_free,
        placement_init: aff_gpu_placement_init,
        placement_init_with_views: aff_gpu_placement_init_with_views,
        placement_set_rank_plan: aff_gpu_placement_set_rank_plan,
        placement_set_route_trace_tag: aff_gpu_placement_set_route_trace_tag,
        placement_reserve_shadow_slots: aff_gpu_placement_reserve_shadow_slots,
        placement_set_driver_headroom_mib: aff_gpu_placement_set_driver_headroom_mib,
        placement_set_vram_elastic: aff_gpu_placement_set_vram_elastic,
        placement_set_ext_batch_arenas: aff_gpu_placement_set_ext_batch_arenas,
        placement_set_ext_ba8_narrow: aff_gpu_placement_set_ext_ba8_narrow,
        placement_set_host_pool: aff_gpu_placement_set_host_pool,
        placement_set_host_pool_view: aff_gpu_placement_set_host_pool_view,
        placement_engine_init: aff_gpu_placement_engine_init,
        placement_engine_init_view: aff_gpu_placement_engine_init_view,
        placement_run_batch_from_dense: aff_gpu_placement_run_batch_from_dense,
        env_cache_freeze: aff_gpu_env_cache_freeze,
        placement_seed_heat: aff_gpu_placement_seed_heat,
        placement_set_compute_streams: aff_gpu_placement_set_compute_streams,
        placement_set_vram_loan_ranges: aff_gpu_placement_set_vram_loan_ranges,
        placement_run_batch_device: aff_gpu_placement_run_batch_device,
        placement_enabled: aff_gpu_placement_enabled,
        placement_resident: aff_gpu_placement_resident,
        placement_device_dispatch: aff_gpu_placement_device_dispatch,
        placement_preload_experts: aff_gpu_placement_preload_experts,
        placement_pool_tf: aff_gpu_placement_pool_tf,
        placement_pool_out_stride: aff_gpu_placement_pool_out_stride,
        placement_reclaim_vram_loan: aff_gpu_placement_reclaim_vram_loan,
        placement_reclaim_vram_loan_used: aff_gpu_placement_reclaim_vram_loan_used,
        placement_mark_vram_loan_eligible: aff_gpu_placement_mark_vram_loan_eligible,
        placement_stats: aff_gpu_placement_stats,
        placement_bonus_shards: aff_gpu_placement_bonus_shards,
        placement_engine_stats: aff_gpu_placement_engine_stats,
        placement_engine_running: aff_gpu_placement_engine_running,
        placement_engine_report: aff_gpu_placement_engine_report,
        placement_snapshot_plane: aff_gpu_placement_snapshot_plane,
        placement_save_heat_profile: aff_gpu_placement_save_heat_profile,
        placement_digest_invariants: aff_gpu_placement_digest_invariants,
        placement_vram_elastic_enabled: aff_gpu_placement_vram_elastic_enabled,
        placement_vram_elastic_resize: aff_gpu_placement_vram_elastic_resize,
        placement_vram_elastic_status: aff_gpu_placement_vram_elastic_status,
        placement_imatrix_init: aff_gpu_placement_imatrix_init,
        placement_imatrix_flush_chunk: aff_gpu_placement_imatrix_flush_chunk,
        placement_imatrix_save_gguf: aff_gpu_placement_imatrix_save_gguf,
        placement_imatrix_loaded_chunks: aff_gpu_placement_imatrix_loaded_chunks,
        placement_publish_base_card: aff_gpu_placement_publish_base_card,
        placement_plc_at: aff_gpu_placement_plc_at,
        placement_n_layer: aff_gpu_placement_n_layer,
        placement_n_expert: aff_gpu_placement_n_expert,
        placement_devices: aff_gpu_placement_devices,

        vspan_new: aff_gpu_vspan_new,
        vspan_free: aff_gpu_vspan_free,
        vspan_granularity: aff_gpu_vspan_granularity,
        vspan_reserve: aff_gpu_vspan_reserve,
        vspan_commit_to: aff_gpu_vspan_commit_to,
        vspan_commit_segments: aff_gpu_vspan_commit_segments,
        vspan_decommit_to: aff_gpu_vspan_decommit_to,
        vspan_ptr: aff_gpu_vspan_ptr,
        vspan_reserved: aff_gpu_vspan_reserved,
        vspan_committed: aff_gpu_vspan_committed,
        vspan_granularity_bytes: aff_gpu_vspan_granularity_bytes,
        vspan_segment_count: aff_gpu_vspan_segment_count,
        vspan_release: aff_gpu_vspan_release,

        keepalive_ping: aff_gpu_keepalive_ping,
        keepalive_notify_active: aff_gpu_keepalive_notify_active,
        gfx12_devices: aff_gpu_gfx12_devices,
        device_info: aff_gpu_device_info,
        free_vram_checked: aff_gpu_free_vram_checked,
        pci_bus_id: aff_gpu_pci_bus_id,
        vram_sample: aff_gpu_vram_sample,
        pin_host: aff_gpu_pin_host,
        unpin_host: aff_gpu_unpin_host,

        ops_layout_sizes: aff_gpu_ops_layout_sizes,
        xrank_compared: aff_gpu_xrank_compared,
        dense_embed_init: aff_gpu_dense_embed_init,
        dense_embed_uva_ptr: aff_gpu_dense_embed_uva_ptr,
        reader_open: aff_gpu_reader_open,
        reader_free: aff_gpu_reader_free,
        reader_set_profile_override: aff_gpu_reader_set_profile_override,
        reader_release_cache: aff_gpu_reader_release_cache,
        reader_as_cpp: aff_gpu_reader_as_cpp,
        codebook_new: aff_gpu_codebook_new,
        codebook_free: aff_gpu_codebook_free,
        codebook_as_cpp: aff_gpu_codebook_as_cpp,
        host_pool_new: aff_gpu_host_pool_new,
        host_pool_free: aff_gpu_host_pool_free,
        host_pool_init: aff_gpu_host_pool_init,
        host_pool_enabled: aff_gpu_host_pool_enabled,
        host_pool_stats: aff_gpu_host_pool_stats,
        host_pool_as_cpp: aff_gpu_host_pool_as_cpp,
        host_pool_as_cpp_mut: aff_gpu_host_pool_as_cpp_mut,
        block_timed: aff_gpu_block_timed,
        drain_ns_now: aff_gpu_drain_ns_now,
        drain_count: aff_gpu_drain_count,
        drain_max_ns: aff_gpu_drain_max_ns,
        drain_slow: aff_gpu_drain_slow,
        drain_max_at: aff_gpu_drain_max_at,
        drain_reset_peaks: aff_gpu_drain_reset_peaks,
        block_site_count: aff_gpu_block_site_count,
        block_site_read: aff_gpu_block_site_read,
        route_trace_open: aff_gpu_route_trace_open,
        route_trace_resident: aff_gpu_route_trace_resident,
        vit_warmup: aff_gpu_vit_warmup,
        vit_forward_bf16: aff_gpu_vit_forward_bf16,
        ui_set_bridge: aff_gpu_ui_set_bridge,
    };
}

#[cfg(feature = "hip-link")]
pub fn linked_api() -> &'static GpuApi {
    &linked::LINKED_API
}
