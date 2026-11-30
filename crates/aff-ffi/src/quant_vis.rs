//! C ABI FFI shims for Wave 2A (`aff-quant`, `aff-vision`, `aff-cpu-ops`).

use aff_core::RopeParams;
use aff_cpu_ops::{
    expert_gemv_scaled, head_rms_norm_inplace, indexer_short_seq_skip, matvec_bf16,
    matvec_bf16_mt, matvec_fp8, o_fp8_qdq_block32, quantize_bf16_to_w4_g128, rms_norm,
    rms_norm_noweight, rope_tail, route_topk, sqrtsoftplus, swiglu, view_of, RouterOut,
};
use aff_quant::{
    bf16_to_float, build_codebook_search, collect_normalized_samples, dequantize_matrix,
    e8m0_to_float, expert_quant_spec, fit_codebook, float_to_bf16, fp4_e2m1_to_float,
    fp8_block_dequant, fp8_e4m3_to_float, incoherence_stats, mxfp4_dequant, quantize_matrix,
    randomized_hadamard_block32_rows, IncoherenceStats, NibbleOrder,
};
use aff_vision::{base64_decode, decode_image_bytes};
use std::slice;

#[no_mangle]
pub unsafe extern "C" fn aff_rust_randomized_hadamard_block32_rows(
    x: *mut f32,
    rows: u64,
    cols: u64,
    sign_mask: u32,
) {
    if x.is_null() || rows == 0 || cols == 0 {
        return;
    }
    let len = (rows as usize).saturating_mul(cols as usize);
    let buf = slice::from_raw_parts_mut(x, len);
    randomized_hadamard_block32_rows(buf, rows, cols, sign_mask);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_incoherence_stats(
    x: *const f32,
    n: u64,
    block: u64,
    out: *mut IncoherenceStats,
) -> bool {
    if x.is_null() || out.is_null() {
        return false;
    }
    let buf = slice::from_raw_parts(x, n as usize);
    *out = incoherence_stats(buf, block);
    true
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_o_fp8_qdq_block32(x: *mut u16, dim: u32, nb: u32) {
    if x.is_null() || dim == 0 || nb == 0 {
        return;
    }
    let len = (dim as usize).saturating_mul(nb as usize);
    let buf = slice::from_raw_parts_mut(x, len);
    o_fp8_qdq_block32(buf, dim, nb);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_quantize_bf16_to_w4_g128(
    src: *const u16,
    w4: *mut u8,
    scales: *mut u16,
    rows: u32,
    cols: u32,
) {
    if src.is_null() || w4.is_null() || scales.is_null() || rows == 0 || cols == 0 || cols % 128 != 0
    {
        return;
    }
    let n = (rows as usize) * (cols as usize);
    let src_s = slice::from_raw_parts(src, n);
    let w4_s = slice::from_raw_parts_mut(w4, n / 2);
    let sc_s = slice::from_raw_parts_mut(scales, n / 128);
    quantize_bf16_to_w4_g128(src_s, w4_s, sc_s, rows, cols);
}

#[no_mangle]
pub extern "C" fn aff_rust_e8m0_to_float(e: u8) -> f32 {
    e8m0_to_float(e)
}

#[no_mangle]
pub extern "C" fn aff_rust_fp8_e4m3_to_float(v: u8) -> f32 {
    fp8_e4m3_to_float(v)
}

#[no_mangle]
pub extern "C" fn aff_rust_fp4_e2m1_to_float(nibble: u8) -> f32 {
    fp4_e2m1_to_float(nibble)
}

#[no_mangle]
pub extern "C" fn aff_rust_bf16_to_float(v: u16) -> f32 {
    bf16_to_float(v)
}

#[no_mangle]
pub extern "C" fn aff_rust_float_to_bf16(f: f32) -> u16 {
    float_to_bf16(f)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_mxfp4_dequant(
    packed: *const u8,
    scales: *const u8,
    rows: u64,
    cols: u64,
    out: *mut f32,
    high_first: bool,
) -> bool {
    if packed.is_null() || scales.is_null() || out.is_null() || cols % 32 != 0 {
        return false;
    }
    let p_len = (rows * (cols / 2)) as usize;
    let s_len = (rows * (cols / 32)) as usize;
    let o_len = (rows * cols) as usize;
    let order = if high_first {
        NibbleOrder::HighFirst
    } else {
        NibbleOrder::LowFirst
    };
    mxfp4_dequant(
        slice::from_raw_parts(packed, p_len),
        slice::from_raw_parts(scales, s_len),
        rows,
        cols,
        slice::from_raw_parts_mut(out, o_len),
        order,
    )
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_fp8_block_dequant(
    weight: *const u8,
    scales: *const u8,
    rows: u64,
    cols: u64,
    block_rows: u64,
    block_cols: u64,
    out: *mut f32,
) -> bool {
    if weight.is_null() || scales.is_null() || out.is_null() || block_rows == 0 || block_cols == 0
    {
        return false;
    }
    let total = (rows * cols) as usize;
    let sc_len = (rows.div_ceil(block_rows) * cols.div_ceil(block_cols)) as usize;
    fp8_block_dequant(
        slice::from_raw_parts(weight, total),
        slice::from_raw_parts(scales, sc_len),
        rows,
        cols,
        block_rows,
        block_cols,
        slice::from_raw_parts_mut(out, total),
    )
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_matvec_bf16(
    w: *const u16,
    x: *const f32,
    rows: u64,
    cols: u64,
    out: *mut f32,
) {
    if w.is_null() || x.is_null() || out.is_null() || rows == 0 || cols == 0 {
        return;
    }
    matvec_bf16(
        slice::from_raw_parts(w, (rows * cols) as usize),
        slice::from_raw_parts(x, cols as usize),
        rows,
        cols,
        slice::from_raw_parts_mut(out, rows as usize),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_matvec_bf16_mt(
    w: *const u16,
    x: *const f32,
    rows: u64,
    cols: u64,
    out: *mut f32,
) {
    if w.is_null() || x.is_null() || out.is_null() || rows == 0 || cols == 0 {
        return;
    }
    matvec_bf16_mt(
        slice::from_raw_parts(w, (rows * cols) as usize),
        slice::from_raw_parts(x, cols as usize),
        rows,
        cols,
        slice::from_raw_parts_mut(out, rows as usize),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_matvec_fp8(
    w: *const u8,
    s: *const u8,
    row0: u64,
    nrows: u64,
    cols: u64,
    x: *const f32,
    out: *mut f32,
) {
    if w.is_null() || s.is_null() || x.is_null() || out.is_null() || nrows == 0 || cols == 0 {
        return;
    }
    let total_rows = (row0 + nrows) as usize;
    let sc_rows = total_rows.div_ceil(128);
    let sc_cols = (cols as usize).div_ceil(128);
    matvec_fp8(
        slice::from_raw_parts(w, total_rows * (cols as usize)),
        slice::from_raw_parts(s, sc_rows * sc_cols),
        row0,
        nrows,
        cols,
        slice::from_raw_parts(x, cols as usize),
        slice::from_raw_parts_mut(out, nrows as usize),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_rms_norm(
    x: *const f32,
    weight: *const f32,
    n: u64,
    eps: f32,
    out: *mut f32,
) {
    if x.is_null() || out.is_null() || n == 0 {
        return;
    }
    let ns = n as usize;
    let w = if weight.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(weight, ns))
    };
    rms_norm(
        slice::from_raw_parts(x, ns),
        w,
        eps,
        slice::from_raw_parts_mut(out, ns),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_rms_norm_noweight(
    x: *const f32,
    n: u64,
    eps: f32,
    out: *mut f32,
) {
    if x.is_null() || out.is_null() || n == 0 {
        return;
    }
    let ns = n as usize;
    rms_norm_noweight(
        slice::from_raw_parts(x, ns),
        eps,
        slice::from_raw_parts_mut(out, ns),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_head_rms_norm_inplace(
    x: *mut f32,
    n_head: u32,
    head_dim: u32,
    eps: f32,
) {
    if x.is_null() || n_head == 0 || head_dim == 0 {
        return;
    }
    let len = (n_head as usize) * (head_dim as usize);
    head_rms_norm_inplace(slice::from_raw_parts_mut(x, len), n_head, head_dim, eps);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_rope_tail(
    x: *mut f32,
    n_head: u32,
    head_dim: u32,
    n_rot: u32,
    pos: u32,
    p: *const RopeParams,
    inverse: bool,
) {
    if x.is_null() || p.is_null() || n_head == 0 || head_dim < n_rot {
        return;
    }
    let len = (n_head as usize) * (head_dim as usize);
    rope_tail(
        slice::from_raw_parts_mut(x, len),
        n_head,
        head_dim,
        n_rot,
        pos,
        &*p,
        inverse,
    );
}

#[no_mangle]
pub extern "C" fn aff_rust_sqrtsoftplus(x: f32) -> f32 {
    sqrtsoftplus(x)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_swiglu(
    gate: *const f32,
    up: *const f32,
    n: u64,
    limit: f32,
    out: *mut f32,
) {
    if gate.is_null() || up.is_null() || out.is_null() || n == 0 {
        return;
    }
    let ns = n as usize;
    swiglu(
        slice::from_raw_parts(gate, ns),
        slice::from_raw_parts(up, ns),
        limit,
        slice::from_raw_parts_mut(out, ns),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_route_topk(
    logits: *const f32,
    bias: *const f32,
    n_expert: u32,
    top_k: u32,
    norm_topk_prob: bool,
    routed_scaling: f32,
    out: *mut RouterOut,
) -> bool {
    if logits.is_null() || out.is_null() || n_expert == 0 {
        return false;
    }
    let ne = n_expert as usize;
    let b = if bias.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(bias, ne))
    };
    match route_topk(
        slice::from_raw_parts(logits, ne),
        b,
        n_expert,
        top_k,
        norm_topk_prob,
        routed_scaling,
    ) {
        Ok(res) => {
            *out = res;
            true
        }
        Err(_) => false,
    }
}

#[no_mangle]
pub extern "C" fn aff_rust_indexer_short_seq_skip(seqused: u32, topk: u32) -> bool {
    indexer_short_seq_skip(seqused, topk)
}

/// Smoke shim ensuring `aff-quant`, `aff-cpu-ops`, and `aff-vision` symbols link into `libaff_rust.a`.
#[no_mangle]
pub extern "C" fn aff_rust_quant_vis_smoke() -> bool {
    let spec = expert_quant_spec(32);
    let w = vec![0.1f32; 4 * 32];
    let (samples, _) = collect_normalized_samples(&w, 4, 32, &spec, 128, None);
    let cb = fit_codebook(&samples, &spec, None, 2, 1);
    let Ok(qm) = quantize_matrix(&w, 4, 32, &spec, &cb, None, None) else {
        return false;
    };
    let mut deq = vec![0.0f32; w.len()];
    if dequantize_matrix(&qm, &cb, &mut deq).is_err() {
        return false;
    }
    let x = vec![1.0f32; 32];
    let mut y = vec![0.0f32; 4];
    expert_gemv_scaled(&view_of(&qm), &cb, &x, 1.0, &mut y);
    let _ = build_codebook_search(&cb);
    let _ = base64_decode("SGVsbG8=");
    let _ = decode_image_bytes(&[], 1024);
    true
}
