//! Safe RAII wrapper for `AffPlacement*` (`PlacementHandle`).

use crate::dense::{DenseGpuHandle, DigestItem};
use crate::sys::{
    cbuf_to_string, global_api, AffDigestItem, AffHostPoolView, AffPlacement,
    AffPlacementBatchPtrs, AffPlacementEngineConfig, AffPlacementEngineStats, AffPlacementStats,
    AffReaderView, AffRouteDev, AffVramElasticStatus, AffVramLoanRange, GpuApi,
    AFF_GPU_MAX_DEVICES,
};
use crate::GpuError;
use aff_core::VramElasticStatus;
use std::ffi::{c_char, c_void, CString};
use std::ptr::{self, NonNull};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlaneSnapshot {
    pub heat: Vec<f32>,
    pub tier: Vec<u8>,
    pub per_layer: Vec<u32>,
}

pub struct PlacementHandle {
    ptr: NonNull<AffPlacement>,
    api: &'static GpuApi,
}

// SAFETY: `AffPlacement` is exclusively owned by this handle; mutating methods require `&mut self`.
unsafe impl Send for PlacementHandle {}

impl PlacementHandle {
    pub fn new() -> Result<Self, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        Self::new_with_api(api)
    }

    pub fn new_with_api(api: &'static GpuApi) -> Result<Self, GpuError> {
        let raw = unsafe { (api.placement_new)() };
        let ptr = NonNull::new(raw).ok_or(GpuError::NullHandle)?;
        Ok(Self { ptr, api })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const AffPlacement {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut AffPlacement {
        self.ptr.as_ptr()
    }

    /// # Safety
    /// `aff_reader` and `codebook` must point to valid `aff::AffReader` and `aff::Codebook`
    /// objects that outlive the placement instance.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn init(
        &mut self,
        aff_reader: *const c_void,
        codebook: *const c_void,
        vram_budget_gib_per_gpu: f64,
        n_layer: u32,
        n_expert: u32,
        batch_tok: u32,
        k: u32,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = (self.api.placement_init)(
            self.ptr.as_ptr(),
            aff_reader,
            codebook,
            vram_budget_gib_per_gpu,
            n_layer,
            n_expert,
            batch_tok,
            k,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    /// # Safety
    /// `aff_view` pointers must remain valid for the duration of `init_with_views`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn init_with_views(
        &mut self,
        aff_view: &AffReaderView,
        cb_variants: u32,
        cb_k: u32,
        cb_pair: u32,
        cb_values: &[f32],
        vram_budget_gib_per_gpu: f64,
        n_layer: u32,
        n_expert: u32,
        batch_tok: u32,
        k: u32,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = (self.api.placement_init_with_views)(
            self.ptr.as_ptr(),
            aff_view,
            cb_variants,
            cb_k,
            cb_pair,
            cb_values.as_ptr(),
            cb_values.len(),
            vram_budget_gib_per_gpu,
            n_layer,
            n_expert,
            batch_tok,
            k,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn set_rank_plan(&mut self, devs: &[i32]) {
        unsafe { (self.api.placement_set_rank_plan)(self.ptr.as_ptr(), devs.as_ptr(), devs.len()) }
    }

    pub fn set_route_trace_tag(&mut self, tag: u8) {
        unsafe { (self.api.placement_set_route_trace_tag)(self.ptr.as_ptr(), tag as c_char) }
    }

    pub fn reserve_shadow_slots(&mut self, n: u32) {
        unsafe { (self.api.placement_reserve_shadow_slots)(self.ptr.as_ptr(), n) }
    }

    pub fn set_driver_headroom_mib(&mut self, m: f64) {
        unsafe { (self.api.placement_set_driver_headroom_mib)(self.ptr.as_ptr(), m) }
    }

    pub fn set_vram_elastic(&mut self, on: bool, seg_mib: usize) {
        unsafe { (self.api.placement_set_vram_elastic)(self.ptr.as_ptr(), on, seg_mib) }
    }

    /// # Safety
    /// Device pointers must remain valid for the lifetime of placement use.
    pub unsafe fn set_ext_batch_arenas(
        &mut self,
        dv: usize,
        bydn: *mut c_void,
        bydn_bytes: usize,
        ba8: *mut c_void,
        ba8_bytes: usize,
    ) {
        (self.api.placement_set_ext_batch_arenas)(
            self.ptr.as_ptr(),
            dv,
            bydn,
            bydn_bytes,
            ba8,
            ba8_bytes,
        );
    }

    /// # Safety
    /// `ba8_narrow` must remain valid for the lifetime of placement use.
    pub unsafe fn set_ext_ba8_narrow(&mut self, dv: usize, ba8_narrow: *mut c_void, bytes: usize) {
        (self.api.placement_set_ext_ba8_narrow)(self.ptr.as_ptr(), dv, ba8_narrow, bytes);
    }

    /// # Safety
    /// `host_pool` must point to a valid `aff::HostExpertPool` outliving this placement.
    pub unsafe fn set_host_pool(&mut self, host_pool: *const c_void) -> bool {
        (self.api.placement_set_host_pool)(self.ptr.as_ptr(), host_pool)
    }

    /// # Safety
    /// Pointers inside `pool_view` must remain valid while this placement uses the pool.
    pub unsafe fn set_host_pool_view(&mut self, pool_view: &AffHostPoolView) -> bool {
        (self.api.placement_set_host_pool_view)(self.ptr.as_ptr(), pool_view)
    }

    /// # Safety
    /// `host_pool_mut` must point to a valid mutable `aff::HostExpertPool` outliving this placement.
    pub unsafe fn engine_init(
        &mut self,
        host_pool_mut: *mut c_void,
        cfg: &AffPlacementEngineConfig,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = (self.api.placement_engine_init)(
            self.ptr.as_ptr(),
            host_pool_mut,
            cfg,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    /// # Safety
    /// Pointers inside `pool_view` must outlive placement engine usage.
    pub unsafe fn engine_init_view(
        &mut self,
        pool_view: Option<&AffHostPoolView>,
        cfg: &AffPlacementEngineConfig,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = (self.api.placement_engine_init_view)(
            self.ptr.as_ptr(),
            pool_view.map_or(ptr::null(), |v| v as *const AffHostPoolView),
            cfg,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn seed_heat(&mut self, heat: &[f32]) {
        unsafe { (self.api.placement_seed_heat)(self.ptr.as_ptr(), heat.as_ptr(), heat.len()) }
    }

    /// # Safety
    /// Stream pointers must be valid HIP streams for the configured ranks.
    pub unsafe fn set_compute_streams(&mut self, streams: &[*mut c_void]) {
        (self.api.placement_set_compute_streams)(
            self.ptr.as_ptr(),
            streams.as_ptr(),
            streams.len(),
        );
    }

    pub fn set_vram_loan_ranges(&mut self, dv: usize, ranges: &[AffVramLoanRange]) -> bool {
        unsafe {
            (self.api.placement_set_vram_loan_ranges)(
                self.ptr.as_ptr(),
                dv,
                ranges.as_ptr(),
                ranges.len(),
            )
        }
    }

    /// # Safety
    /// All device buffer pointers, streams, and event pointers must be valid for the dispatch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_batch_device(
        &mut self,
        layer: u32,
        sel: *const u32,
        w: *const f32,
        nb_tok: u32,
        k: u32,
        d_x: &[*const f32],
        d_block: &[*mut f32],
        nb_stride: u32,
        hidden: u32,
        inter: u32,
        limit: f32,
        streams: &[*mut c_void],
        handled: *mut u8,
        route: Option<&[AffRouteDev]>,
        block_wait_ev: Option<&[*mut c_void]>,
        block_wait_done: *mut u8,
    ) -> u32 {
        (self.api.placement_run_batch_device)(
            self.ptr.as_ptr(),
            layer,
            sel,
            w,
            nb_tok,
            k,
            d_x.as_ptr(),
            d_block.as_ptr(),
            nb_stride,
            hidden,
            inter,
            limit,
            streams.as_ptr(),
            handled,
            route.map_or(ptr::null(), |r| r.as_ptr()),
            block_wait_ev.map_or(ptr::null(), |e| e.as_ptr()),
            block_wait_done,
        )
    }

    /// Single-FFI-call dispatch fetching per-rank device pointers from `dense`.
    ///
    /// # Safety
    /// Pointers (`sel`, `w`, `handled`) and device state must remain valid for the dispatch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_batch_from_dense(
        &mut self,
        dense: &mut DenseGpuHandle,
        layer: u32,
        sel: *const u32,
        w: *const f32,
        nb_tok: u32,
        k: u32,
        hidden: u32,
        inter: u32,
        limit: f32,
        handled: *mut u8,
    ) -> u32 {
        (self.api.placement_run_batch_from_dense)(
            self.ptr.as_ptr(),
            dense.as_mut_ptr(),
            layer,
            sel,
            w,
            nb_tok,
            k,
            hidden,
            inter,
            limit,
            handled,
        )
    }

    pub fn enabled(&self) -> bool {
        unsafe { (self.api.placement_enabled)(self.ptr.as_ptr()) }
    }

    pub fn resident(&self, layer: u32, expert: u32) -> bool {
        unsafe { (self.api.placement_resident)(self.ptr.as_ptr(), layer, expert) }
    }

    pub fn device_dispatch(&self, layer: u32) -> bool {
        unsafe { (self.api.placement_device_dispatch)(self.ptr.as_ptr(), layer) }
    }

    /// # Safety
    /// `streams` must contain valid compute streams for all active devices.
    pub unsafe fn preload_experts(&mut self, layer: u32, experts: &[u32], streams: &[*mut c_void]) {
        (self.api.placement_preload_experts)(
            self.ptr.as_ptr(),
            layer,
            experts.as_ptr(),
            experts.len() as u32,
            streams.as_ptr(),
        );
    }

    pub fn pool_tf(&mut self, layer: u32, src: &[u8], dst: &mut [u8]) {
        unsafe {
            (self.api.placement_pool_tf)(
                self.ptr.as_ptr() as *mut c_void,
                layer,
                src.as_ptr(),
                dst.as_mut_ptr(),
            );
        }
    }

    pub fn pool_out_stride(&self) -> u64 {
        unsafe { (self.api.placement_pool_out_stride)(self.ptr.as_ptr()) }
    }

    pub fn reclaim_vram_loan(&mut self) {
        unsafe { (self.api.placement_reclaim_vram_loan)(self.ptr.as_ptr()) }
    }

    /// # Safety
    /// `used_per_rank` must point to `n_ranks` slice pointers matching `counts[..n_ranks]`.
    pub unsafe fn reclaim_vram_loan_used(
        &mut self,
        n_ranks: usize,
        used_per_rank: *const *const AffVramLoanRange,
        counts: *const usize,
    ) {
        (self.api.placement_reclaim_vram_loan_used)(
            self.ptr.as_ptr(),
            n_ranks,
            used_per_rank,
            counts,
        );
    }

    pub fn mark_vram_loan_eligible(&mut self, on: bool) {
        unsafe { (self.api.placement_mark_vram_loan_eligible)(self.ptr.as_ptr(), on) }
    }

    pub fn stats(&self) -> AffPlacementStats {
        let mut out = AffPlacementStats::default();
        unsafe {
            let _ = (self.api.placement_stats)(self.ptr.as_ptr(), &mut out);
        }
        out
    }

    pub fn bonus_shards(&self) -> u64 {
        unsafe { (self.api.placement_bonus_shards)(self.ptr.as_ptr()) }
    }

    pub fn engine_stats(&self) -> AffPlacementEngineStats {
        let mut out = AffPlacementEngineStats::default();
        unsafe {
            let _ = (self.api.placement_engine_stats)(self.ptr.as_ptr(), &mut out);
        }
        out
    }

    pub fn engine_running(&self) -> bool {
        unsafe { (self.api.placement_engine_running)(self.ptr.as_ptr()) }
    }

    pub fn engine_report(&self) {
        unsafe { (self.api.placement_engine_report)(self.ptr.as_ptr()) }
    }

    pub fn snapshot_plane(&self) -> PlaneSnapshot {
        let mut hlen = 0usize;
        let mut tlen = 0usize;
        let mut plen = 0usize;
        unsafe {
            (self.api.placement_snapshot_plane)(
                self.ptr.as_ptr(),
                ptr::null_mut(),
                &mut hlen,
                ptr::null_mut(),
                &mut tlen,
                ptr::null_mut(),
                &mut plen,
            );
        }
        let mut heat = vec![0.0f32; hlen];
        let mut tier = vec![0u8; tlen];
        let mut per_layer = vec![0u32; plen];
        unsafe {
            (self.api.placement_snapshot_plane)(
                self.ptr.as_ptr(),
                heat.as_mut_ptr(),
                &mut hlen,
                tier.as_mut_ptr(),
                &mut tlen,
                per_layer.as_mut_ptr(),
                &mut plen,
            );
        }
        heat.truncate(hlen);
        tier.truncate(tlen);
        per_layer.truncate(plen);
        PlaneSnapshot {
            heat,
            tier,
            per_layer,
        }
    }

    pub fn save_heat_profile(&self, path: &str) -> Result<(), GpuError> {
        let cpath = CString::new(path).map_err(|_| GpuError::InvalidArg("nul in path".into()))?;
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.placement_save_heat_profile)(
                self.ptr.as_ptr(),
                cpath.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn digest_invariants(&self) -> (u64, Vec<DigestItem>) {
        let mut count = 0usize;
        let mut raw = vec![AffDigestItem::default(); 32];
        let mut bytes = unsafe {
            (self.api.placement_digest_invariants)(
                self.ptr.as_ptr(),
                raw.as_mut_ptr(),
                raw.len(),
                &mut count,
            )
        };
        if count > raw.len() {
            raw.resize(count, AffDigestItem::default());
            bytes = unsafe {
                (self.api.placement_digest_invariants)(
                    self.ptr.as_ptr(),
                    raw.as_mut_ptr(),
                    raw.len(),
                    &mut count,
                )
            };
        }
        let items = raw[..count.min(raw.len())]
            .iter()
            .map(|it| DigestItem {
                name: cbuf_to_string(&it.name),
                hash: it.hash,
            })
            .collect();
        (bytes, items)
    }

    pub fn vram_elastic_enabled(&self) -> bool {
        unsafe { (self.api.placement_vram_elastic_enabled)(self.ptr.as_ptr()) }
    }

    pub fn vram_elastic_resize(
        &mut self,
        reserve_mib: i64,
        device: i32,
    ) -> Result<VramElasticStatus, GpuError> {
        let mut raw = AffVramElasticStatus::default();
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.placement_vram_elastic_resize)(
                self.ptr.as_ptr(),
                reserve_mib,
                device,
                &mut raw,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ok {
            Ok(raw.into_core())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn vram_elastic_status(&self) -> VramElasticStatus {
        let mut raw = AffVramElasticStatus::default();
        unsafe {
            let _ = (self.api.placement_vram_elastic_status)(self.ptr.as_ptr(), &mut raw);
        }
        raw.into_core()
    }

    pub fn imatrix_init(
        &mut self,
        hidden: u32,
        inter_full: u32,
        in_path: &str,
    ) -> Result<(), GpuError> {
        let cin = CString::new(in_path).map_err(|_| GpuError::InvalidArg("nul in path".into()))?;
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.placement_imatrix_init)(
                self.ptr.as_ptr(),
                hidden,
                inter_full,
                cin.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn imatrix_flush_chunk(&mut self) {
        unsafe { (self.api.placement_imatrix_flush_chunk)(self.ptr.as_ptr()) }
    }

    pub fn imatrix_save_gguf(
        &self,
        path: &str,
        dataset: &str,
        chunk_count: u32,
        chunk_size: u32,
    ) -> Result<(), GpuError> {
        let cpath = CString::new(path).map_err(|_| GpuError::InvalidArg("nul in path".into()))?;
        let cds =
            CString::new(dataset).map_err(|_| GpuError::InvalidArg("nul in dataset".into()))?;
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.placement_imatrix_save_gguf)(
                self.ptr.as_ptr(),
                cpath.as_ptr(),
                cds.as_ptr(),
                chunk_count,
                chunk_size,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn imatrix_loaded_chunks(&self) -> u32 {
        unsafe { (self.api.placement_imatrix_loaded_chunks)(self.ptr.as_ptr()) }
    }

    pub fn publish_base_card(&mut self, dv: usize, idx: usize) {
        unsafe { (self.api.placement_publish_base_card)(self.ptr.as_ptr(), dv, idx) }
    }

    pub fn plc_at(&self, dv: usize, layer: u32, expert: u32) -> u64 {
        unsafe { (self.api.placement_plc_at)(self.ptr.as_ptr(), dv, layer, expert) }
    }

    pub fn n_layer(&self) -> u32 {
        unsafe { (self.api.placement_n_layer)(self.ptr.as_ptr()) }
    }

    pub fn n_expert(&self) -> u32 {
        unsafe { (self.api.placement_n_expert)(self.ptr.as_ptr()) }
    }

    pub fn devices(&self) -> Vec<i32> {
        let mut buf = [0i32; AFF_GPU_MAX_DEVICES];
        let n = unsafe { (self.api.placement_devices)(self.ptr.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        buf[..n.min(buf.len())].to_vec()
    }

    /// Fetches all per-rank device dispatch pointers for `rank` in one C ABI call.
    pub fn batch_ptrs(&self, dense: &DenseGpuHandle, rank: usize) -> AffPlacementBatchPtrs {
        unsafe { (self.api.placement_batch_ptrs)(dense.as_ptr(), rank) }
    }
}

impl Drop for PlacementHandle {
    fn drop(&mut self) {
        unsafe {
            (self.api.placement_free)(self.ptr.as_ptr());
        }
    }
}
