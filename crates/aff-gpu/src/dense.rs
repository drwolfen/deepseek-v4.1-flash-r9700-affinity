//! Safe RAII wrapper for `AffDenseGpu*` (`DenseGpuHandle`).

use crate::sys::{
    cbuf_to_string, global_api, AffDenseGpu, AffDenseGpuStats, AffDigestItem, AffKvDtype,
    AffKvPart, AffRouteDev, AffVramLoanRange, GpuApi,
};
use crate::GpuError;
use std::ffi::{c_char, c_void};
use std::ptr::{self, NonNull};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DigestItem {
    pub name: String,
    pub hash: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeExtArenas {
    pub bydn_ptr: *mut c_void,
    pub bydn_bytes: usize,
    pub ba8_ptr: *mut c_void,
    pub ba8_bytes: usize,
    pub ba8_narrow_ptr: *mut c_void,
    pub ba8_narrow_bytes: usize,
}

impl Default for MoeExtArenas {
    fn default() -> Self {
        Self {
            bydn_ptr: ptr::null_mut(),
            bydn_bytes: 0,
            ba8_ptr: ptr::null_mut(),
            ba8_bytes: 0,
            ba8_narrow_ptr: ptr::null_mut(),
            ba8_narrow_bytes: 0,
        }
    }
}

pub struct DenseGpuHandle {
    ptr: NonNull<AffDenseGpu>,
    api: &'static GpuApi,
}

// SAFETY: `AffDenseGpu` is owned exclusively by this handle; mutating methods require `&mut self`.
unsafe impl Send for DenseGpuHandle {}

impl DenseGpuHandle {
    pub fn new() -> Result<Self, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        Self::new_with_api(api)
    }

    pub fn new_with_api(api: &'static GpuApi) -> Result<Self, GpuError> {
        let raw = unsafe { (api.dense_new)() };
        let ptr = NonNull::new(raw).ok_or(GpuError::NullHandle)?;
        Ok(Self { ptr, api })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const AffDenseGpu {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut AffDenseGpu {
        self.ptr.as_ptr()
    }

    pub fn init(&mut self, max_rows: u64, max_cols: u64, want_ranks: usize) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.dense_init)(
                self.ptr.as_ptr(),
                max_rows,
                max_cols,
                want_ranks,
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

    pub fn hc_init(&mut self, n_embd: u32, n_hc: u32) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.dense_hc_init)(self.ptr.as_ptr(), n_embd, n_hc, err.as_mut_ptr(), err.len())
        };
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn set_n_slots(&mut self, n: u32) -> bool {
        unsafe { (self.api.dense_set_n_slots)(self.ptr.as_ptr(), n) }
    }

    pub fn n_slots(&self) -> u32 {
        unsafe { (self.api.dense_n_slots)(self.ptr.as_ptr()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_init(
        &mut self,
        n_layer: u32,
        n_head: u32,
        width: u32,
        n_rot: u32,
        sliding: u32,
        comp_rows: &[u32],
        kv_dtype: AffKvDtype,
        max_pos: u64,
        init_pos: u64,
    ) -> Result<(), GpuError> {
        if comp_rows.len() < n_layer as usize {
            return Err(GpuError::InvalidArg(
                "comp_rows length smaller than n_layer".into(),
            ));
        }
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.dense_attn_init)(
                self.ptr.as_ptr(),
                n_layer,
                n_head,
                width,
                n_rot,
                sliding,
                comp_rows.as_ptr(),
                kv_dtype as u8,
                max_pos,
                init_pos,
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

    pub fn kv_autogrow_start(&mut self, margin: u64) {
        unsafe { (self.api.dense_kv_autogrow_start)(self.ptr.as_ptr(), margin) }
    }

    pub fn kv_autogrow_stop(&mut self) {
        unsafe { (self.api.dense_kv_autogrow_stop)(self.ptr.as_ptr()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_init(
        &mut self,
        max_tokens: u32,
        n_embd: u32,
        n_hc: u32,
        n_head: u32,
        width: u32,
        max_mid: u32,
        vocab: u32,
        index_topk: u32,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.dense_batch_init)(
                self.ptr.as_ptr(),
                max_tokens,
                n_embd,
                n_hc,
                n_head,
                width,
                max_mid,
                vocab,
                index_topk,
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

    pub fn draft_init(
        &mut self,
        n_embd: u32,
        tap_in: u32,
        vocab: u32,
        markov_rank: u32,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.dense_draft_init)(
                self.ptr.as_ptr(),
                n_embd,
                tap_in,
                vocab,
                markov_rank,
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

    #[allow(clippy::too_many_arguments)]
    pub fn reserve_runtime(
        &mut self,
        ratios: &[u32],
        width: u32,
        idx_dim: u32,
        idx_heads: u32,
        key_layers: Option<&[u8]>,
        cand_block: u32,
        cand_topk_blocks: u32,
    ) -> Result<(), GpuError> {
        let n_layer = ratios.len() as u32;
        let kl_ptr = match key_layers {
            Some(kl) if kl.len() >= ratios.len() => kl.as_ptr(),
            Some(_) => {
                return Err(GpuError::InvalidArg(
                    "key_layers length smaller than ratios".into(),
                ))
            }
            None => ptr::null(),
        };
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.dense_reserve_runtime)(
                self.ptr.as_ptr(),
                n_layer,
                ratios.as_ptr(),
                width,
                idx_dim,
                idx_heads,
                kl_ptr,
                cand_block,
                cand_topk_blocks,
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

    pub fn engram_reserve(&mut self, tile: u32, in_dim: u32, out_dim: u32) -> bool {
        unsafe { (self.api.dense_engram_reserve)(self.ptr.as_ptr(), tile, in_dim, out_dim) }
    }

    /// # Safety
    /// Callbacks and `ctx` must remain valid for the lifetime of the registration.
    pub unsafe fn set_prefill_reclaim_cb(
        &mut self,
        pre_cb: Option<unsafe extern "C" fn(*mut c_void)>,
        post_cb: Option<unsafe extern "C" fn(*mut c_void)>,
        ctx: *mut c_void,
    ) {
        (self.api.dense_set_prefill_reclaim_cb)(self.ptr.as_ptr(), pre_cb, post_cb, ctx);
    }

    /// # Safety
    /// Callback and `ctx` must remain valid for the lifetime of the registration.
    pub unsafe fn set_prefill_reclaim_range_cb(
        &mut self,
        cb: Option<
            unsafe extern "C" fn(*mut c_void, usize, *const *const AffVramLoanRange, *const usize),
        >,
        ctx: *mut c_void,
    ) {
        (self.api.dense_set_prefill_reclaim_range_cb)(self.ptr.as_ptr(), cb, ctx);
    }

    /// # Safety
    /// `out_dense_ops` must point to writable storage matching `sizeof(aff::Model::DenseOps)`.
    pub unsafe fn get_dense_ops(&mut self, out_dense_ops: *mut c_void, size: usize) -> bool {
        (self.api.dense_get_dense_ops)(self.ptr.as_ptr(), out_dense_ops, size)
    }

    /// # Safety
    /// `out_batch_ops` must point to writable storage matching `sizeof(aff::Model::BatchOps)`.
    pub unsafe fn get_batch_ops(&mut self, out_batch_ops: *mut c_void, size: usize) -> bool {
        (self.api.dense_get_batch_ops)(self.ptr.as_ptr(), out_batch_ops, size)
    }

    pub fn route_dev(&self, rank: usize) -> Option<AffRouteDev> {
        let mut out = AffRouteDev::default();
        if unsafe { (self.api.dense_get_route_dev)(self.ptr.as_ptr(), rank, &mut out) } {
            Some(out)
        } else {
            None
        }
    }

    pub fn moe_ext_arenas(&self, rank: usize) -> MoeExtArenas {
        let mut out = MoeExtArenas::default();
        unsafe {
            (self.api.dense_moe_ext_arenas)(
                self.ptr.as_ptr(),
                rank,
                &mut out.bydn_ptr,
                &mut out.bydn_bytes,
                &mut out.ba8_ptr,
                &mut out.ba8_bytes,
                &mut out.ba8_narrow_ptr,
                &mut out.ba8_narrow_bytes,
            );
        }
        out
    }

    pub fn vram_loan_ranges(&self, rank: usize) -> Vec<AffVramLoanRange> {
        let mut buf = [AffVramLoanRange::default(); 16];
        let n = unsafe {
            (self.api.dense_vram_loan_ranges)(self.ptr.as_ptr(), rank, buf.as_mut_ptr(), buf.len())
        };
        if n <= buf.len() {
            buf[..n].to_vec()
        } else {
            let mut big = vec![AffVramLoanRange::default(); n];
            let got = unsafe {
                (self.api.dense_vram_loan_ranges)(
                    self.ptr.as_ptr(),
                    rank,
                    big.as_mut_ptr(),
                    big.len(),
                )
            };
            big.truncate(got);
            big
        }
    }

    pub fn set_slot(&mut self, slot: u32) -> bool {
        unsafe { (self.api.dense_set_slot)(self.ptr.as_ptr(), slot) }
    }

    pub fn slot(&self) -> u32 {
        unsafe { (self.api.dense_slot)(self.ptr.as_ptr()) }
    }

    pub fn kv_commit_positions(&mut self, positions: u64) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.dense_kv_commit_positions)(
                self.ptr.as_ptr(),
                positions,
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

    pub fn kv_note_position(&mut self, pos: u64) {
        unsafe { (self.api.dense_kv_note_position)(self.ptr.as_ptr(), pos) }
    }

    pub fn kv_backed_positions(&self) -> u64 {
        unsafe { (self.api.dense_kv_backed_positions)(self.ptr.as_ptr()) }
    }

    pub fn sync_devices(&mut self) {
        unsafe { (self.api.dense_sync_devices)(self.ptr.as_ptr()) }
    }

    pub fn tp_reset_seq(&mut self) {
        unsafe { (self.api.dense_tp_reset_seq)(self.ptr.as_ptr()) }
    }

    pub fn kv_part_geometry(&self, part: AffKvPart, layer: u32) -> Option<(u64, u64)> {
        let mut row_bytes = 0u64;
        let mut rows = 0u64;
        let ok = unsafe {
            (self.api.dense_kv_part_geometry)(
                self.ptr.as_ptr(),
                part as u8,
                layer,
                &mut row_bytes,
                &mut rows,
            )
        };
        if ok {
            Some((row_bytes, rows))
        } else {
            None
        }
    }

    /// # Safety
    /// `dst` must hold at least `nrows * row_bytes` bytes.
    pub unsafe fn kv_part_save(
        &self,
        part: AffKvPart,
        layer: u32,
        rank: u32,
        row0: u64,
        nrows: u64,
        dst: *mut c_void,
    ) -> bool {
        (self.api.dense_kv_part_save)(self.ptr.as_ptr(), part as u8, layer, rank, row0, nrows, dst)
    }

    /// # Safety
    /// `src` must hold at least `nrows * row_bytes` bytes.
    pub unsafe fn kv_part_load(
        &mut self,
        part: AffKvPart,
        layer: u32,
        rank: u32,
        row0: u64,
        nrows: u64,
        src: *const c_void,
    ) -> bool {
        (self.api.dense_kv_part_load)(self.ptr.as_ptr(), part as u8, layer, rank, row0, nrows, src)
    }

    /// # Safety
    /// `dst` must remain valid until `kv_sync_rank` / `kv_sync_all`.
    pub unsafe fn kv_part_save_async(
        &self,
        part: AffKvPart,
        layer: u32,
        rank: u32,
        row0: u64,
        nrows: u64,
        dst: *mut c_void,
    ) -> bool {
        (self.api.dense_kv_part_save_async)(
            self.ptr.as_ptr(),
            part as u8,
            layer,
            rank,
            row0,
            nrows,
            dst,
        )
    }

    /// # Safety
    /// `src` must remain valid until `kv_sync_rank` / `kv_sync_all`.
    pub unsafe fn kv_part_load_async(
        &mut self,
        part: AffKvPart,
        layer: u32,
        rank: u32,
        row0: u64,
        nrows: u64,
        src: *const c_void,
    ) -> bool {
        (self.api.dense_kv_part_load_async)(
            self.ptr.as_ptr(),
            part as u8,
            layer,
            rank,
            row0,
            nrows,
            src,
        )
    }

    pub fn kv_part_hash(
        &self,
        part: AffKvPart,
        layer: u32,
        row0: u64,
        nrows: u64,
        rank: usize,
        seed: u64,
    ) -> Option<u64> {
        let mut h = seed;
        let ok = unsafe {
            (self.api.dense_kv_part_hash)(
                self.ptr.as_ptr(),
                part as u8,
                layer,
                row0,
                nrows,
                rank,
                &mut h,
            )
        };
        if ok {
            Some(h)
        } else {
            None
        }
    }

    pub fn kv_sync_rank(&self, rank: u32) -> bool {
        unsafe { (self.api.dense_kv_sync_rank)(self.ptr.as_ptr(), rank) }
    }

    pub fn kv_sync_all(&self) -> bool {
        unsafe { (self.api.dense_kv_sync_all)(self.ptr.as_ptr()) }
    }

    pub fn digest_weights(&self) -> (u64, Vec<DigestItem>) {
        let mut count = 0usize;
        let mut raw = vec![AffDigestItem::default(); 256];
        let mut bytes = unsafe {
            (self.api.dense_digest_weights)(
                self.ptr.as_ptr(),
                raw.as_mut_ptr(),
                raw.len(),
                &mut count,
            )
        };
        if count > raw.len() {
            raw.resize(count, AffDigestItem::default());
            bytes = unsafe {
                (self.api.dense_digest_weights)(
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

    pub fn kv_layers_debug(&self) -> u32 {
        unsafe { (self.api.dense_kv_layers_debug)(self.ptr.as_ptr()) }
    }

    pub fn tap_hash_debug(&mut self) -> u64 {
        unsafe { (self.api.dense_tap_hash_debug)(self.ptr.as_ptr()) }
    }

    pub fn kv_hash_debug(&mut self, layer: u32) -> u64 {
        unsafe { (self.api.dense_kv_hash_debug)(self.ptr.as_ptr(), layer) }
    }

    pub fn stats(&self) -> AffDenseGpuStats {
        let mut out = AffDenseGpuStats::default();
        unsafe {
            let _ = (self.api.dense_stats)(self.ptr.as_ptr(), &mut out);
        }
        out
    }

    pub fn batch_cap(&self) -> u32 {
        unsafe { (self.api.dense_batch_cap)(self.ptr.as_ptr()) }
    }

    pub fn batch_nb(&self) -> u32 {
        unsafe { (self.api.dense_batch_nb)(self.ptr.as_ptr()) }
    }

    pub fn ranks(&self) -> usize {
        unsafe { (self.api.dense_ranks)(self.ptr.as_ptr()) }
    }

    pub fn device(&self, rank: usize) -> i32 {
        unsafe { (self.api.dense_device)(self.ptr.as_ptr(), rank) }
    }

    pub fn stream(&self, rank: usize) -> *mut c_void {
        unsafe { (self.api.dense_stream)(self.ptr.as_ptr(), rank) }
    }

    pub fn batch_norm_dev(&self, rank: usize) -> *mut f32 {
        unsafe { (self.api.dense_batch_norm_dev)(self.ptr.as_ptr(), rank) }
    }

    pub fn batch_block_dev(&self, rank: usize) -> *mut f32 {
        unsafe { (self.api.dense_batch_block_dev)(self.ptr.as_ptr(), rank) }
    }

    pub fn batch_shexp_event(&self, rank: usize) -> *mut c_void {
        unsafe { (self.api.dense_batch_shexp_event)(self.ptr.as_ptr(), rank) }
    }

    pub fn clear_batch_shexp_event(&mut self, rank: usize) {
        unsafe { (self.api.dense_clear_batch_shexp_event)(self.ptr.as_ptr(), rank) }
    }

    /// # Safety
    /// `src` must point to `vocab * n_embd` bf16 values.
    pub unsafe fn embed_init(
        &mut self,
        vocab: u64,
        n_embd: u64,
        src: *const c_void,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = (self.api.dense_embed_init)(
            self.ptr.as_ptr(),
            vocab,
            n_embd,
            src,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn embed_uva_ptr(&self) -> *const u16 {
        unsafe { (self.api.dense_embed_uva_ptr)(self.ptr.as_ptr()) }
    }
}

impl Drop for DenseGpuHandle {
    fn drop(&mut self) {
        unsafe {
            (self.api.dense_free)(self.ptr.as_ptr());
        }
    }
}
