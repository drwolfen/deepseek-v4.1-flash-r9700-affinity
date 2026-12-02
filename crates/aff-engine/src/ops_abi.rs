//! Exact `#[repr(C)]` ABI matching `aff::Model::{DenseOps, BatchOps, CompressArgs, IndexArgs, PosDraw}`.

use aff_core::RopeDerived;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CompressArgs {
    pub layer: u32,
    pub n: u32,
    pub pos0: u32,
    pub ratio: u32,
    pub n_out: u32,
    pub h_kv: i32,
    pub h_sc: i32,
    pub h_ikv: i32,
    pub h_isc: i32,
    pub h_iproj: i32,
    pub ape: *const f32,
    pub norm: *const f32,
    pub iape: *const f32,
    pub inorm: *const f32,
    pub width: u32,
    pub idx_dim: u32,
    pub n_rot: u32,
    pub n_embd: u32,
    pub slot0: u32,
    pub idx_slot0: u32,
    pub idx_heads: u32,
    pub iscale: f32,
    pub rope: RopeDerived,
    pub eps: f32,
    pub h_idx_wk: i32,
    pub idx_k_norm: *const f32,
}

impl Default for CompressArgs {
    fn default() -> Self {
        Self {
            layer: 0,
            n: 0,
            pos0: 0,
            ratio: 0,
            n_out: 0,
            h_kv: -1,
            h_sc: -1,
            h_ikv: -1,
            h_isc: -1,
            h_iproj: -1,
            ape: ptr::null(),
            norm: ptr::null(),
            iape: ptr::null(),
            inorm: ptr::null(),
            width: 0,
            idx_dim: 0,
            n_rot: 0,
            n_embd: 0,
            slot0: 0,
            idx_slot0: 0,
            idx_heads: 0,
            iscale: 0.0,
            rope: RopeDerived::default(),
            eps: 0.0,
            h_idx_wk: -1,
            idx_k_norm: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndexArgs {
    pub layer: u32,
    pub n: u32,
    pub h_wq_b: i32,
    pub qr: u64,
    pub n_head: u32,
    pub dim: u32,
    pub n_keys: u32,
    pub n_mask: u32,
    pub topk: u32,
    pub pos0: u32,
    pub n_rot: u32,
    pub rope: RopeDerived,
    pub n_comp: *const u32,
    pub h_proj: i32,
    pub n_embd: u64,
    pub scale: f32,
    pub hadamard: bool,
    pub cand_source: i32,
    pub cand_topk_blocks: u32,
    pub cand_block: u32,
}

impl Default for IndexArgs {
    fn default() -> Self {
        Self {
            layer: 0,
            n: 1,
            h_wq_b: -1,
            qr: 0,
            n_head: 0,
            dim: 0,
            n_keys: 0,
            n_mask: 0,
            topk: 0,
            pos0: 0,
            n_rot: 0,
            rope: RopeDerived::default(),
            n_comp: ptr::null(),
            h_proj: -1,
            n_embd: 0,
            scale: 0.0,
            hadamard: true,
            cand_source: -1,
            cand_topk_blocks: 0,
            cand_block: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PosDraw {
    pub tok: u32,
    pub tok_excl: u32,
    pub p_query: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DenseOps {
    pub reg: Option<
        unsafe extern "C" fn(*mut c_void, *const c_char, *const c_void, *const u8, u32, u64, u64) -> i32,
    >,
    pub mv: Option<unsafe extern "C" fn(*mut c_void, i32, *const f32, u64, u64, *mut f32)>,
    pub mvg: Option<unsafe extern "C" fn(*mut c_void, i32, *const f32, u32, u64, u64, *mut f32)>,
    pub mv_multi: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const i32,
            *const u64,
            u64,
            u32,
            *const f32,
            *const *mut f32,
        ) -> bool,
    >,
    pub attn_pre: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            u64,
            u32,
            *const i32,
            *const u64,
            u64,
            u32,
            *const *mut f32,
        ) -> bool,
    >,
    pub comp_collect: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
    pub shexp: Option<
        unsafe extern "C" fn(*mut c_void, i32, i32, i32, *const f32, u64, u64, f32, *mut f32, bool) -> bool,
    >,
    pub shexp_collect: Option<unsafe extern "C" fn(*mut c_void, *mut f32, u64) -> bool>,
    pub reg_vec: Option<unsafe extern "C" fn(*mut c_void, *const f32, u64) -> i32>,
    pub reg_router:
        Option<unsafe extern "C" fn(*mut c_void, *const u16, *const f32, u32, u64) -> i32>,
    pub reg_router_rep:
        Option<unsafe extern "C" fn(*mut c_void, *const u16, *const f32, u32, u64, bool) -> i32>,
    pub router: Option<unsafe extern "C" fn(*mut c_void, i32, *const f32, u32, u64, *mut f32) -> bool>,
    pub attn_q: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            i32,
            *const f32,
            u64,
            u64,
            u32,
            u32,
            u32,
            u32,
            RopeDerived,
            f32,
            *mut f32,
            *mut f32,
        ) -> bool,
    >,
    pub attn_kv: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            *const f32,
            u64,
            u32,
            u32,
            u32,
            RopeDerived,
            f32,
            *mut f32,
        ) -> bool,
    >,
    pub kv_sinks: Option<unsafe extern "C" fn(*mut c_void, u32, *const f32, u32)>,
    pub kv_commit: Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32) -> bool>,
    pub compress_one: Option<unsafe extern "C" fn(*mut c_void, *const CompressArgs) -> bool>,
    pub set_kv_owner: Option<unsafe extern "C" fn(*mut c_void, *const u32, u32)>,
    pub set_shift_pre: Option<unsafe extern "C" fn(*mut c_void, bool)>,
    pub set_no_qrms: Option<unsafe extern "C" fn(*mut c_void, bool)>,
    pub set_idx_owner: Option<unsafe extern "C" fn(*mut c_void, *const u32, u32)>,
    pub indexer_one: Option<unsafe extern "C" fn(*mut c_void, *const IndexArgs) -> bool>,
    pub engram: Option<
        unsafe extern "C" fn(*mut c_void, i32, i32, *const f32, u32, u32, u32, f32) -> bool,
    >,
    pub engram_mxfp8: Option<
        unsafe extern "C" fn(*mut c_void, i32, i32, *const u8, u32, u32, u32, f32) -> bool,
    >,
    pub want_qrn_dev: Option<unsafe extern "C" fn(*mut c_void, bool)>,
    pub attend: Option<
        unsafe extern "C" fn(*mut c_void, u32, *const f32, *const u8, u32, u32, f32, *mut f32) -> bool,
    >,
    pub attn_out: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            u32,
            u32,
            u32,
            u32,
            RopeDerived,
            u32,
            u64,
            u64,
            *mut f32,
        ) -> bool,
    >,
    pub fused_ok: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
    pub hc_ready: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
    pub hc_seed: Option<unsafe extern "C" fn(*mut c_void, *const f32, u32, u32)>,
    pub hc_pre: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            u32,
            u32,
            u32,
            f32,
            f32,
            *mut f32,
            bool,
        ) -> bool,
    >,
    pub norm_collect: Option<unsafe extern "C" fn(*mut c_void, *mut f32, u32) -> bool>,
    pub hc_post: Option<unsafe extern "C" fn(*mut c_void, bool, u32, u32) -> bool>,
    pub block_add: Option<unsafe extern "C" fn(*mut c_void, *const f32, u32) -> bool>,
    pub block_reduce: Option<unsafe extern "C" fn(*mut c_void, u32) -> bool>,
    pub hc_read: Option<unsafe extern "C" fn(*mut c_void, *mut f32, u32, u32)>,
    pub embed_init: Option<unsafe extern "C" fn(*mut c_void, u64, u64, *const c_void, *mut c_void) -> bool>,
    pub embed_uva_ptr: Option<unsafe extern "C" fn(*mut c_void) -> *const u16>,
    pub ctx: *mut c_void,
}

unsafe impl Send for DenseOps {}
unsafe impl Sync for DenseOps {}

impl Default for DenseOps {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BatchOps {
    pub cap: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub begin: Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const f32, u32, u32) -> bool>,
    pub begin_bf16:
        Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const u16, u32, u32) -> bool>,
    pub begin_draft_bf16: Option<
        unsafe extern "C" fn(*mut c_void, u32, u32, *const u16, *const u16, u32, u32, u32) -> bool,
    >,
    pub hc_pre: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            u32,
            u32,
            u32,
            f32,
            f32,
            *mut f32,
        ) -> bool,
    >,
    pub attn_qkv: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            i32,
            u64,
            u64,
            u32,
            u32,
            u32,
            RopeDerived,
            f32,
            *mut f32,
            bool,
        ) -> bool,
    >,
    pub mv_host: Option<
        unsafe extern "C" fn(*mut c_void, c_int, *const i32, *const u64, u64, u32, *const *mut f32) -> bool,
    >,
    pub compress: Option<unsafe extern "C" fn(*mut c_void, *const CompressArgs) -> bool>,
    pub compress_reset: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
    pub kv_commit: Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32) -> bool>,
    pub attend: Option<
        unsafe extern "C" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            *const u8,
            u32,
            *const u32,
            f32,
            u32,
        ) -> bool,
    >,
    pub indexer_q: Option<
        unsafe extern "C" fn(*mut c_void, i32, u64, u64, u32, u32, i32, u64, f32) -> bool,
    >,
    pub indexer: Option<unsafe extern "C" fn(*mut c_void, *const IndexArgs) -> bool>,
    pub engram: Option<
        unsafe extern "C" fn(*mut c_void, i32, i32, *const f32, u32, u32, u32, u32, f32) -> bool,
    >,
    pub engram_mxfp8: Option<
        unsafe extern "C" fn(*mut c_void, i32, i32, *const u8, u32, u32, u32, u32, f32) -> bool,
    >,
    pub attn_out: Option<
        unsafe extern "C" fn(*mut c_void, i32, i32, u32, u32, u32, RopeDerived, u32, u64, u64) -> bool,
    >,
    pub hc_post: Option<unsafe extern "C" fn(*mut c_void, bool, u32, u32) -> bool>,
    pub norm_fetch: Option<unsafe extern "C" fn(*mut c_void, *mut f32) -> bool>,
    pub router_topk: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            u32,
            u64,
            u32,
            *const f32,
            *const u8,
            c_int,
            f32,
            *mut u32,
            *mut f32,
            *mut u32,
        ) -> bool,
    >,
    pub router_hash: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            u32,
            u64,
            u32,
            *const u32,
            *const u32,
            c_int,
            f32,
            *mut f32,
        ) -> bool,
    >,
    pub router: Option<unsafe extern "C" fn(*mut c_void, i32, u32, u64, *mut f32) -> bool>,
    pub shexp: Option<unsafe extern "C" fn(*mut c_void, i32, i32, i32, u64, u64, f32) -> bool>,
    pub block_add: Option<unsafe extern "C" fn(*mut c_void, *const f32, u32) -> bool>,
    pub block_reduce: Option<unsafe extern "C" fn(*mut c_void, u32) -> bool>,
    pub hc_read: Option<unsafe extern "C" fn(*mut c_void, u32, *mut f32, u32, u32) -> bool>,
    pub hc_read_pre: Option<unsafe extern "C" fn(*mut c_void, u32, *mut f32, u32) -> bool>,
    pub collapse:
        Option<unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32, u32, u32, f32, f32) -> bool>,
    pub collapse_pre: Option<unsafe extern "C" fn(*mut c_void, i32, u32, u32, f32, f32) -> bool>,
    pub hc_tap:
        Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, u32) -> bool>,
    pub hc_post_tap: Option<
        unsafe extern "C" fn(*mut c_void, bool, u32, u32, u32, u32, u32, u32, u32, u32) -> bool,
    >,
    pub head:
        Option<unsafe extern "C" fn(*mut c_void, i32, u64, u64, u32, *const f32, *mut u32) -> bool>,
    pub head_sample: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            u64,
            u64,
            u32,
            *const f32,
            *const u32,
            *const f32,
            f32,
            f32,
            u32,
            f32,
            *const u32,
            u32,
            f32,
            *const u32,
            u32,
            f32,
            *mut PosDraw,
        ) -> bool,
    >,
    pub draft_proj:
        Option<unsafe extern "C" fn(*mut c_void, i32, i32, u64, u64, u32, u32, f32) -> bool>,
    pub draft_kv: Option<
        unsafe extern "C" fn(*mut c_void, u32, i32, i32, u32, u32, u64, u32, u32, RopeDerived, f32) -> bool,
    >,
    pub draft_attend: Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, f32) -> bool>,
    pub draft_collapse:
        Option<unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32, u32, u32, f32, f32) -> bool>,
    pub draft_head: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            u64,
            u64,
            u32,
            *const f32,
            i32,
            i32,
            u32,
            u32,
            *mut u32,
        ) -> bool,
    >,
    pub draft_head_conf: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            u64,
            u64,
            u32,
            *const f32,
            i32,
            i32,
            u32,
            u32,
            *mut u32,
            i32,
            *mut f32,
            *mut bool,
        ) -> bool,
    >,
    pub draft_confidence:
        Option<unsafe extern "C" fn(*mut c_void, i32, i32, u32, u32, u32, *mut f32) -> bool>,
    pub prefetch_hint: Option<unsafe extern "C" fn(*mut c_void, i32, i32)>,
    pub slice_tail:
        Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32) -> bool>,
    pub draft_graph_begin: Option<unsafe extern "C" fn(*mut c_void, u32, u32, bool) -> bool>,
    pub draft_graph_end: Option<unsafe extern "C" fn(*mut c_void, u32, u32, bool, bool) -> bool>,
    pub begin_ids_uva:
        Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const u32, u32, u32) -> bool>,
    pub attn_kv_tail: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            u32,
            u32,
            u64,
            u32,
            u32,
            RopeDerived,
            f32,
        ) -> bool,
    >,
    pub attn_q_only: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            i32,
            u64,
            u64,
            u32,
            u32,
            u32,
            RopeDerived,
            f32,
            bool,
        ) -> bool,
    >,
    pub slice_tail_ex: Option<
        unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, bool) -> bool,
    >,
    pub last_tok_head: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            i32,
            u32,
            u64,
            u64,
            u32,
            f32,
            f32,
            *mut f32,
        ) -> bool,
    >,
    pub engram_stage_claim: Option<unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut u8>,
    pub ctx: *mut c_void,
}

unsafe impl Send for BatchOps {}
unsafe impl Sync for BatchOps {}

impl Default for BatchOps {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[derive(Clone, Copy)]
pub struct DraftOps {
    pub ffn_batch: Option<
        unsafe extern "C" fn(*mut c_void, u32, *const u32, *const f32, u32, u32, *mut u8) -> u32,
    >,
    pub dev_plan: Option<unsafe extern "C" fn(*mut c_void, u32) -> bool>,
    pub ctx: *mut c_void,
}

unsafe impl Send for DraftOps {}
unsafe impl Sync for DraftOps {}

impl Default for DraftOps {
    fn default() -> Self {
        Self {
            ffn_batch: None,
            dev_plan: None,
            ctx: ptr::null_mut(),
        }
    }
}

pub type ExpertFfnBatchFn =
    unsafe extern "C" fn(*mut c_void, u32, *const u32, *const f32, u32, u32, *mut u8) -> u32;
pub type ResidentPredFn = unsafe extern "C" fn(*mut c_void, u32, u32) -> bool;
pub type DeviceDispatchPredFn = unsafe extern "C" fn(*mut c_void, u32) -> bool;
pub type ExpertPreloadHintFn = unsafe extern "C" fn(*mut c_void, u32, *const u32, u32);
pub type PrefillProgressFn = unsafe extern "C" fn(*mut c_void, u32, u32);
pub type PrefillAliveFn = unsafe extern "C" fn(*mut c_void) -> bool;

/// Verifies Rust `#[repr(C)]` struct sizes against the linked C++ `libaff_gpu.a` sizes.
pub fn verify_gpu_ops_layout() -> Result<(), String> {
    let Ok(sz) = aff_gpu::ops_layout_sizes() else {
        return Ok(());
    };
    if sz.dense_ops == 0 {
        return Ok(());
    }
    let checks = [
        ("DenseOps", std::mem::size_of::<DenseOps>(), sz.dense_ops),
        ("BatchOps", std::mem::size_of::<BatchOps>(), sz.batch_ops),
        ("CompressArgs", std::mem::size_of::<CompressArgs>(), sz.compress_args),
        ("IndexArgs", std::mem::size_of::<IndexArgs>(), sz.index_args),
        ("PosDraw", std::mem::size_of::<PosDraw>(), sz.pos_draw),
    ];
    for (name, rust_sz, cpp_sz) in checks {
        if rust_sz != cpp_sz {
            return Err(format!(
                "ABI mismatch for {name}: Rust={rust_sz} bytes != C++={cpp_sz} bytes"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn abi_struct_sizes_match_x86_64_cpp() {
        assert_eq!(size_of::<PosDraw>(), 12);
        assert_eq!(size_of::<CompressArgs>(), 144);
        assert_eq!(size_of::<IndexArgs>(), 120);
        assert_eq!(size_of::<DenseOps>(), 39 * size_of::<*const ()>());
        assert_eq!(size_of::<BatchOps>(), 50 * size_of::<*const ()>());
    }
}
