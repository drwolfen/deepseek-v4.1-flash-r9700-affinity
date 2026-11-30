#![allow(non_camel_case_types)]

pub use aff_chat;
pub use aff_core;
pub use aff_cpu_ops;
pub use aff_draft;
pub use aff_format;
pub use aff_gpu;
pub use aff_placement;
pub use aff_quant;
pub use aff_safetensors;
pub use aff_tokenizer;
pub use aff_ui;
pub use aff_vision;
pub use aff_engram;
pub use aff_pcache;
pub use aff_server;

pub mod gpu_placement;
pub use gpu_placement::*;

pub mod quant_vis;
pub use quant_vis::*;

pub mod text_draft;
pub use text_draft::*;

pub mod io_net;
pub use io_net::*;

// Re-export `aff_ui` C ABI log callbacks so they are guaranteed linked into `libaff_rust.a`.
pub use aff_ui::{
    aff_rust_log_dashboard_active, aff_rust_log_err, aff_rust_log_fatal, aff_rust_log_out,
    aff_rust_log_tok,
};

use aff_core::{
    active_cpu_isa, block_site_name, compute_expert_layout, hw_max_cpu_isa, pin_thread_numa0,
    quant_bpw, quant_data_bytes, quant_row_scale_bytes, quant_scale_bytes, rope_derive,
    set_cpu_isa_override, AffMatrixDesc, AffQuant, BlockSite, CpuIsa, ExpertGeometry, RopeDerived,
    RopeParams, K_ATTN_BATCH, K_SPEC_TOK, K_VERSION,
};
use aff_ui::{Bus, Snapshot, Stage};
use std::ffi::c_char;

#[no_mangle]
pub extern "C" fn aff_rust_cpu_isa_hw_max() -> u8 {
    hw_max_cpu_isa() as u8
}

#[no_mangle]
pub extern "C" fn aff_rust_cpu_isa_active() -> u8 {
    active_cpu_isa() as u8
}

#[no_mangle]
pub extern "C" fn aff_rust_cpu_isa_set_override(isa_or_neg1: i32) {
    set_cpu_isa_override(isa_or_neg1);
}

#[no_mangle]
pub extern "C" fn aff_rust_cpu_isa_name(isa: u8) -> *const c_char {
    let s: &'static [u8] = match isa {
        0 => b"scalar\0",
        1 => b"avx1\0",
        2 => b"avx2\0",
        3 => b"avx512\0",
        4 => b"avx512vbmi\0",
        _ => b"unknown\0",
    };
    s.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn aff_rust_format_version() -> u32 {
    K_VERSION
}

#[no_mangle]
pub extern "C" fn aff_rust_spec_tok() -> u32 {
    K_SPEC_TOK
}

#[no_mangle]
pub extern "C" fn aff_rust_attn_batch() -> u32 {
    K_ATTN_BATCH
}

#[no_mangle]
pub extern "C" fn aff_rust_quant_data_bytes(quant: u32, n: u64) -> u64 {
    AffQuant::from_u32(quant).map_or(0, |q| quant_data_bytes(q, n))
}

#[no_mangle]
pub extern "C" fn aff_rust_quant_scale_bytes(quant: u32, n: u64) -> u64 {
    AffQuant::from_u32(quant).map_or(0, |q| quant_scale_bytes(q, n))
}

#[no_mangle]
pub extern "C" fn aff_rust_quant_row_scale_bytes(quant: u32, rows: u64) -> u64 {
    AffQuant::from_u32(quant).map_or(0, |q| quant_row_scale_bytes(q, rows))
}

#[no_mangle]
pub extern "C" fn aff_rust_quant_bpw(quant: u32, rows: u64, cols: u64) -> f64 {
    AffQuant::from_u32(quant).map_or(0.0, |q| quant_bpw(q, rows, cols))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_compute_expert_layout(
    hidden: u64,
    intermediate: u64,
    gate_q: u32,
    up_q: u32,
    down_q: u32,
    gate: *mut AffMatrixDesc,
    up: *mut AffMatrixDesc,
    down: *mut AffMatrixDesc,
) -> u64 {
    if gate.is_null() || up.is_null() || down.is_null() {
        return 0;
    }
    let (Some(gq), Some(uq), Some(dq)) = (
        AffQuant::from_u32(gate_q),
        AffQuant::from_u32(up_q),
        AffQuant::from_u32(down_q),
    ) else {
        return 0;
    };
    let geom = ExpertGeometry {
        hidden,
        intermediate,
        gate_q: gq,
        up_q: uq,
        down_q: dq,
    };
    compute_expert_layout(&geom, &mut *gate, &mut *up, &mut *down)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_rope_derive(
    p: *const RopeParams,
    n_rot: u32,
    out: *mut RopeDerived,
) -> bool {
    if p.is_null() || out.is_null() || n_rot == 0 {
        return false;
    }
    *out = rope_derive(&*p, n_rot);
    true
}

#[no_mangle]
pub extern "C" fn aff_rust_pin_thread_numa0() -> bool {
    pin_thread_numa0()
}

#[no_mangle]
pub extern "C" fn aff_rust_ui_bus_smoke() -> bool {
    let bus = Bus::new();
    let ok = bus.publish(|s| {
        s.stage = Stage::Decode;
        s.generated = 42;
        s.decode_tok_s = 123.5;
    });
    if !ok {
        return false;
    }
    let mut dst = Snapshot::default();
    let mut seq = 0u64;
    bus.read(&mut dst, &mut seq)
        && seq == 1
        && dst.stage == Stage::Decode
        && dst.generated == 42
        && (dst.decode_tok_s - 123.5).abs() < 1e-9
}

#[no_mangle]
pub extern "C" fn aff_rust_block_site_valid(site: u8) -> bool {
    (site as usize) < BlockSite::COUNT
}

#[allow(dead_code)]
fn _check_imports() {
    let _ = CpuIsa::Scalar;
    let _ = block_site_name(BlockSite::Other);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_shims_sanity() {
        assert_eq!(aff_rust_format_version(), 1);
        assert_eq!(aff_rust_spec_tok(), 16);
        assert_eq!(aff_rust_attn_batch(), 256);
        assert!(aff_rust_ui_bus_smoke());

        let hw = aff_rust_cpu_isa_hw_max();
        aff_rust_cpu_isa_set_override(0);
        assert_eq!(aff_rust_cpu_isa_active(), 0);
        aff_rust_cpu_isa_set_override(-1);
        assert!(aff_rust_cpu_isa_active() <= hw);

        let mut g = AffMatrixDesc::default();
        let mut u = AffMatrixDesc::default();
        let mut d = AffMatrixDesc::default();
        let stride = unsafe {
            aff_rust_compute_expert_layout(4096, 2048, 33, 33, 33, &mut g, &mut u, &mut d)
        };
        assert!(stride > 0 && stride % 4096 == 0);
        assert!(aff_rust_quant_vis_smoke());
        assert_eq!(aff_rust_e8m0_to_float(127), 1.0);
        assert_eq!(aff_rust_fp8_e4m3_to_float(0x38), 1.0);
        assert!(aff_rust_indexer_short_seq_skip(512, 512));
        assert!(!aff_rust_indexer_short_seq_skip(513, 512));
    }

    #[test]
    fn text_draft_ffi_shims_sanity() {
        let h = aff_rust_cactus_threshold(0.5, 0, 0.5, 0.5, 4096, 16384);
        assert!((h - 0.75).abs() < 1e-12);
        let a = aff_rust_cactus_accept_prob(0.6, 1.0, 0, 1.0, 0.0, 4096, 16384, 0.25);
        assert!((a - 0.90).abs() < 1e-12);
        assert_eq!(aff_rust_think_reply_reserve_within(4096, 64), 32);

        let sam = aff_sam_new();
        assert!(!sam.is_null());
        let seq = [10u32, 11, 12, 13, 99, 10, 11, 12, 13, 99, 10, 11, 12, 13];
        unsafe {
            aff_sam_push_slice(sam, seq.as_ptr(), seq.len());
            assert_eq!(aff_sam_len(sam), seq.len());
            let mut out_len = 0usize;
            let dry = aff_rust_dry_scan_window(sam, seq.as_ptr(), seq.len(), 4, 64, 2, &mut out_len);
            assert_eq!(out_len, 1);
            assert_eq!(*dry, 99);
            aff_rust_u32_free(dry, out_len);
            aff_sam_free(sam);
        }

        let sample = "ok</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n\
            <｜DSML｜ parameter name=\"k\" string=\"true\">v</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>";
        unsafe {
            let pm = aff_rust_chat_parse_completion(sample.as_ptr(), sample.len(), 1);
            assert!(aff_rust_chat_parsed_ok(pm));
            assert_eq!(aff_rust_chat_parsed_tool_calls_len(pm), 1);
            aff_rust_chat_parsed_free(pm);
        }
    }

    #[test]
    fn gpu_placement_ffi_shims_sanity() {
        assert_eq!(aff_rust_pretouch_thread_count(32, 100), 16);
        assert!(aff_rust_is_v41_massive_expert(40, 384, 79));
        assert!(!aff_rust_is_v41_massive_expert(40, 384, 0));

        unsafe {
            let eh = aff_rust_expert_heat_new();
            assert!(!eh.is_null());
            let params = aff_placement::HeatParams::default();
            aff_rust_expert_heat_init(eh, 2, 4, &params);
            assert!(aff_rust_expert_heat_ready(eh));
            aff_rust_expert_heat_set_tier(eh, 0, 0);
            aff_rust_expert_heat_set_tier(eh, 1, 0);
            aff_rust_expert_heat_set_tier(eh, 2, 0);
            aff_rust_expert_heat_set_tier(eh, 4, 0);
            aff_rust_expert_heat_set_tier(eh, 5, 1);
            let e = [1u32];
            let c = [2u32];
            aff_rust_expert_heat_observe(eh, 1, e.as_ptr(), 1, c.as_ptr());
            let mut prom = 0u32;
            let mut dem = 0u32;
            assert!(aff_rust_expert_heat_pick(eh, &mut prom, &mut dem));
            assert_eq!(prom, 5);
            assert!(dem < 4);
            aff_rust_expert_heat_free(eh);

            let before = aff_rust_drain_count();
            aff_rust_block_record(12, 50_000);
            assert!(aff_rust_drain_count() >= before + 1);
            assert!(aff_rust_block_site_name_len(12) > 0);
        }
    }
}
