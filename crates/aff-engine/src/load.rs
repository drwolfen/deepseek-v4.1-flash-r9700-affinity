//! Model and DSpark container loading, weight binding, and parallel host prep.

use crate::model::{env_bool_default_off, DenseWeight, DsparkWeights, LayerWeights, Model};
use crate::ops_abi::DenseOps;
use aff_core::{quant_info_u32, AffQuant, ModelConfig};
use aff_engram::{EngramConsts, EngramTables};
use aff_format::AffReader;
use aff_quant::{
    bf16_dequant, bf16_to_float, expert_quant_spec, float_to_bf16, unpack_codebook_e4m3_quads,
    Codebook,
};
use rayon::prelude::*;
use std::ffi::CString;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

struct Binder<'a> {
    r: &'a AffReader,
    dops: &'a DenseOps,
}

impl<'a> Binder<'a> {
    fn f32(&self, name: &str) -> *const f32 {
        let Some(e) = self.r.find_tensor(name) else {
            return ptr::null();
        };
        if e.desc.quant != AffQuant::F32 as u32 {
            let qn = quant_info_u32(e.desc.quant).map_or("unknown", |q| q.name);
            aff_ui::log::fatal(&format!(
                "fatal: tensor {name} is {qn}, not f32 — engine and container disagree\n",
            ));
            std::process::abort();
        }
        self.r.tensor_data(e).as_ptr() as *const f32
    }

    fn bf16(&self, name: &str) -> *const u16 {
        let Some(e) = self.r.find_tensor(name) else {
            return ptr::null();
        };
        if e.desc.quant != AffQuant::Bf16 as u32 {
            let qn = quant_info_u32(e.desc.quant).map_or("unknown", |q| q.name);
            aff_ui::log::fatal(&format!(
                "fatal: tensor {name} is {qn}, not bf16 — engine and container disagree\n",
            ));
            std::process::abort();
        }
        self.r.tensor_data(e).as_ptr() as *const u16
    }

    fn dense(&self, name: &str) -> DenseWeight {
        let mut w = DenseWeight::default();
        let Some(e) = self.r.find_tensor(name) else {
            return w;
        };
        let data = self.r.tensor_data(e);
        w.data = data.as_ptr();
        w.data_bytes = data.len();
        w.quant = e.desc.quant;
        if w.quant == AffQuant::Fp8E4M3 as u32 {
            if let Some(sc) = self.r.tensor_scales(e) {
                w.scales = sc.as_ptr();
                w.scales_bytes = sc.len();
            }
        } else if w.quant != AffQuant::Bf16 as u32 {
            let qn = quant_info_u32(e.desc.quant).map_or("unknown", |q| q.name);
            aff_ui::log::fatal(&format!(
                "fatal: tensor {name} has quant {qn}, which no dense kernel decodes\n",
            ));
            std::process::abort();
        }
        if let Some(reg) = self.dops.reg {
            let cname = CString::new(name).unwrap_or_else(|_| CString::new("").unwrap());
            w.gpu = unsafe {
                reg(
                    self.dops.ctx,
                    cname.as_ptr(),
                    w.data as *const std::ffi::c_void,
                    w.scales,
                    w.quant,
                    e.desc.rows,
                    e.desc.cols,
                )
            };
        }
        w
    }
}

fn bind_layer_common(
    b: &Binder<'_>,
    cfg: &ModelConfig,
    dops: &DenseOps,
    r: &AffReader,
    p: &str,
    w: &mut LayerWeights,
    router_bf16: &mut Vec<Vec<u16>>,
) -> Option<&'static str> {
    w.attn_norm = b.f32(&format!("{p}attn_norm"));
    w.ffn_norm = b.f32(&format!("{p}ffn_norm"));
    w.attn_sinks = b.f32(&format!("{p}attn_sinks"));

    let rg_name = format!("{p}ffn_gate_inp");
    let rg = r.find_tensor(&rg_name);
    let ne = rg
        .and_then(|e| if e.desc.rows != 0 { Some(e.desc.rows as u32) } else { None })
        .unwrap_or(cfg.n_expert);
    if let Some(e) = rg {
        if e.desc.quant == AffQuant::F32 as u32 {
            let src = unsafe {
                std::slice::from_raw_parts(
                    r.tensor_data(e).as_ptr() as *const f32,
                    (ne as usize) * (cfg.n_embd as usize),
                )
            };
            let dst: Vec<u16> = if src.len() >= 4096 {
                src.par_iter().map(|&v| float_to_bf16(v)).collect()
            } else {
                src.iter().map(|&v| float_to_bf16(v)).collect()
            };
            w.router_w = dst.as_ptr();
            router_bf16.push(dst);
        } else {
            w.router_w = b.bf16(&rg_name);
        }
    } else {
        w.router_w = ptr::null();
    }

    w.router_b = b.f32(&format!("{p}ffn_gate_bias"));
    w.wq_a = b.dense(&format!("{p}attn_q_a"));
    w.wq_b = b.dense(&format!("{p}attn_q_b"));
    w.wkv = b.dense(&format!("{p}attn_kv"));
    w.wo_a = b.dense(&format!("{p}attn_out_a"));
    w.wo_b = b.dense(&format!("{p}attn_out_b"));
    w.q_norm = b.f32(&format!("{p}attn_q_norm"));
    w.kv_norm = b.f32(&format!("{p}attn_kv_norm"));
    w.shexp_gate = b.dense(&format!("{p}shexp_gate"));
    w.shexp_up = b.dense(&format!("{p}shexp_up"));
    w.shexp_down = b.dense(&format!("{p}shexp_down"));
    w.hc_attn_fn = b.dense(&format!("{p}hc_attn_fn"));
    w.hc_attn_base = b.f32(&format!("{p}hc_attn_base"));
    w.hc_attn_scale = b.f32(&format!("{p}hc_attn_scale"));
    w.hc_ffn_fn = b.dense(&format!("{p}hc_ffn_fn"));
    w.hc_ffn_base = b.f32(&format!("{p}hc_ffn_base"));
    w.hc_ffn_scale = b.f32(&format!("{p}hc_ffn_scale"));

    let required: [(*const u8, &'static str); 20] = [
        (w.attn_norm as *const u8, "attn_norm"),
        (w.ffn_norm as *const u8, "ffn_norm"),
        (w.attn_sinks as *const u8, "attn_sinks"),
        (w.wq_a.data, "attn_q_a"),
        (w.wq_b.data, "attn_q_b"),
        (w.wkv.data, "attn_kv"),
        (w.wo_a.data, "attn_out_a"),
        (w.wo_b.data, "attn_out_b"),
        (w.q_norm as *const u8, "attn_q_norm"),
        (w.kv_norm as *const u8, "attn_kv_norm"),
        (w.router_w as *const u8, "ffn_gate_inp"),
        (w.shexp_gate.data, "shexp_gate"),
        (w.shexp_up.data, "shexp_up"),
        (w.shexp_down.data, "shexp_down"),
        (w.hc_attn_fn.data, "hc_attn_fn"),
        (w.hc_attn_base as *const u8, "hc_attn_base"),
        (w.hc_attn_scale as *const u8, "hc_attn_scale"),
        (w.hc_ffn_fn.data, "hc_ffn_fn"),
        (w.hc_ffn_base as *const u8, "hc_ffn_base"),
        (w.hc_ffn_scale as *const u8, "hc_ffn_scale"),
    ];
    for (ptr, name) in required {
        if ptr.is_null() {
            return Some(name);
        }
    }

    if let Some(reg_vec) = dops.reg_vec {
        let hcn = cfg.hc_mult as u64;
        let nc = 2 * hcn + hcn * hcn;
        unsafe {
            w.q_norm_gpu = reg_vec(dops.ctx, w.q_norm, cfg.q_lora_rank as u64);
            w.kv_norm_gpu = reg_vec(dops.ctx, w.kv_norm, cfg.head_dim as u64);
            w.attn_norm_gpu = reg_vec(dops.ctx, w.attn_norm, cfg.n_embd as u64);
            w.ffn_norm_gpu = reg_vec(dops.ctx, w.ffn_norm, cfg.n_embd as u64);
            w.hc_attn_scale_gpu = reg_vec(dops.ctx, w.hc_attn_scale, 3);
            w.hc_attn_base_gpu = reg_vec(dops.ctx, w.hc_attn_base, nc);
            w.hc_ffn_scale_gpu = reg_vec(dops.ctx, w.hc_ffn_scale, 3);
            w.hc_ffn_base_gpu = reg_vec(dops.ctx, w.hc_ffn_base, nc);
        }
    }

    let is_dspark = p.starts_with("mtp.");
    if let Some(reg_router_rep) = dops.reg_router_rep {
        w.router_gpu = unsafe {
            reg_router_rep(
                dops.ctx,
                w.router_w,
                w.router_b,
                ne,
                cfg.n_embd as u64,
                is_dspark,
            )
        };
    } else if let Some(reg_router) = dops.reg_router {
        w.router_gpu = unsafe { reg_router(dops.ctx, w.router_w, w.router_b, ne, cfg.n_embd as u64) };
    }
    None
}

impl Model {
    pub fn set_engram<P1: AsRef<Path>, P2: AsRef<Path>>(
        &mut self,
        file: P1,
        dir: P2,
    ) -> Result<(), String> {
        let c = Arc::new(EngramConsts::load(file).map_err(|e| e.to_string())?);
        let t = Arc::new(EngramTables::open(Arc::clone(&c), dir).map_err(|e| e.to_string())?);
        self.eng_c = Some(c);
        self.eng_t = Some(t);
        self.eng_on = true;
        Ok(())
    }

    fn read_q2_codebook(aff: &AffReader) -> Result<Option<Codebook>, String> {
        let q2_quant = (0..aff.layer_count() as usize).find_map(|l| {
            let d = aff.layer(l);
            [d.gate.quant, d.up.quant, d.down.quant]
                .into_iter()
                .find(|&q| q == AffQuant::Q2P875 as u32 || q == AffQuant::Q2P875Q4 as u32)
        });
        let Some(q) = q2_quant else {
            return Ok(None);
        };
        let e = aff
            .find_tensor("__codebook")
            .ok_or_else(|| "container has no __codebook tensor".to_string())?;
        let raw = aff.tensor_data(e);
        let n = e.desc.rows * e.desc.cols;
        let spec = expert_quant_spec(q);
        if spec.pair == 4 {
            let want = (spec.variants() as u64) * (spec.lut_size() as u64);
            if n != want {
                return Err(format!(
                    "__codebook is {n} dwords, expected {want} for a 4-wide codebook"
                ));
            }
            let packed =
                unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u32, n as usize) };
            Ok(Some(unpack_codebook_e4m3_quads(
                packed,
                spec.variants(),
                spec.lut_size(),
            )))
        } else {
            let floats =
                unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, n as usize) };
            Ok(Some(Codebook {
                variants: 4,
                k: 32,
                pair: 2,
                v: floats.to_vec(),
            }))
        }
    }

    pub fn load<P: AsRef<Path>>(&mut self, aff_path: P) -> Result<(), String> {
        let aff = AffReader::open(aff_path).map_err(|e| e.to_string())?;
        let meta = aff.meta().map_err(|e| e.to_string())?;
        let mut cfg = ModelConfig::from_json(meta).map_err(|e| e.to_string())?;

        // Load __codebook tensor if any layer uses Q2P875 / Q2P875Q4.
        self.cb = Self::read_q2_codebook(&aff)?.unwrap_or_default();
        self.dspark_cb = None;

        let dops = self.dops;
        let b = Binder { r: &aff, dops: &dops };
        self.embed = b.bf16("token_embd");

        if env_bool_default_off("AFF_EMBED_HOST") && !self.embed.is_null() {
            if let Some(embed_init) = dops.embed_init {
                let ok = unsafe {
                    embed_init(
                        dops.ctx,
                        cfg.vocab as u64,
                        cfg.n_embd as u64,
                        self.embed as *const std::ffi::c_void,
                        ptr::null_mut(),
                    )
                };
                if ok {
                    if let Some(uva_fn) = dops.embed_uva_ptr {
                        self.embed_uva = unsafe { uva_fn(dops.ctx) };
                    }
                } else {
                    aff_ui::log::err("model: AFF_EMBED_HOST init failed; keeping default\n");
                }
            }
        }

        self.head = b.dense("output");
        self.out_norm = b.f32("output_norm");
        self.hc_head_fn = b.dense("hc_head_fn");
        self.hc_head_base = b.f32("hc_head_base");
        self.hc_head_scale = b.f32("hc_head_scale");

        let req: [(*const u8, &'static str); 6] = [
            (self.embed as *const u8, "token_embd"),
            (self.head.data, "output"),
            (self.out_norm as *const u8, "output_norm"),
            (
                if cfg.v41 { 1 as *const u8 } else { self.hc_head_fn.data },
                "hc_head_fn",
            ),
            (
                if cfg.v41 {
                    1 as *const u8
                } else {
                    self.hc_head_base as *const u8
                },
                "hc_head_base",
            ),
            (
                if cfg.v41 {
                    1 as *const u8
                } else {
                    self.hc_head_scale as *const u8
                },
                "hc_head_scale",
            ),
        ];
        for (ptr, name) in req {
            if ptr.is_null() {
                return Err(format!("container is missing {name}"));
            }
        }

        if let Some(reg_vec) = dops.reg_vec {
            unsafe {
                self.out_norm_gpu = reg_vec(dops.ctx, self.out_norm, cfg.n_embd as u64);
                if !self.hc_head_base.is_null() {
                    self.hc_head_base_gpu = reg_vec(dops.ctx, self.hc_head_base, cfg.hc_mult as u64);
                }
                if !self.hc_head_scale.is_null() {
                    self.hc_head_scale_gpu = reg_vec(dops.ctx, self.hc_head_scale, 1);
                }
            }
        }

        cfg.n_layer = (cfg.n_layer as u64).min(aff.layer_count()) as u32;
        if self.max_layers != 0 {
            cfg.n_layer = cfg.n_layer.min(self.max_layers);
        }
        if self.index_topk_override != 0 {
            cfg.index_topk = self.index_topk_override;
        }
        if self.cand_topk_override != 0 {
            cfg.candidate_topk_blocks = self.cand_topk_override;
        }

        let mut layers = vec![LayerWeights::default(); cfg.n_layer as usize];
        self.router_bf16.clear();

        for l in 0..cfg.n_layer {
            let w = &mut layers[l as usize];
            let p = format!("blk.{l}.");
            w.experts = aff.layer(l as usize) as *const aff_core::AffLayerDesc;
            w.ratio = cfg.ratio_for(l);
            if let Some(miss) =
                bind_layer_common(&b, &cfg, &dops, &aff, &p, w, &mut self.router_bf16)
            {
                return Err(format!("layer {l} is missing {miss}"));
            }
            if let Some(kv_sinks) = dops.kv_sinks {
                if !w.attn_sinks.is_null() {
                    unsafe { kv_sinks(dops.ctx, l, w.attn_sinks, cfg.n_head) };
                }
            }
            w.comp_wkv = b.dense(&format!("{p}comp_wkv"));
            w.comp_wgate = b.dense(&format!("{p}comp_wgate"));
            w.comp_ape = b.f32(&format!("{p}comp_ape"));
            w.comp_norm = b.f32(&format!("{p}comp_norm"));
            w.idx_wq_b = b.dense(&format!("{p}idx_wq_b"));
            w.idx_proj = b.dense(&format!("{p}idx_proj"));
            w.idx_comp_wkv = b.dense(&format!("{p}idx_comp_wkv"));
            w.idx_comp_wgate = b.dense(&format!("{p}idx_comp_wgate"));
            w.idx_comp_ape = b.f32(&format!("{p}idx_comp_ape"));
            w.idx_comp_norm = b.f32(&format!("{p}idx_comp_norm"));

            if w.ratio != 0 {
                w.rope.freq_base = cfg.compress_rope_theta;
                w.rope.freq_scale = if cfg.rope_factor > 0.0 {
                    1.0 / cfg.rope_factor
                } else {
                    1.0
                };
                w.rope.ext_factor = if cfg.rope_factor > 1.0 { 1.0 } else { 0.0 };
                w.rope.orig_ctx = cfg.rope_orig_ctx;
                w.rope.beta_fast = cfg.rope_beta_fast;
                w.rope.beta_slow = cfg.rope_beta_slow;
            } else {
                w.rope.freq_base = cfg.rope_theta;
            }

            if cfg.v41 {
                w.idx_wk = b.dense(&format!("{p}idx_wk"));
                w.idx_k_norm = b.f32(&format!("{p}idx_k_norm"));
                w.router_b_vl = b.f32(&format!("{p}ffn_gate_bias_vl"));
                w.engram_wkv = b.dense(&format!("{p}engram_wkv"));
                w.engram_q = b.bf16(&format!("{p}engram_q"));
                w.engram_k = b.bf16(&format!("{p}engram_k"));

                if cfg.is_kv_source(l)
                    && (!w.comp_wkv.is_present()
                        || w.comp_norm.is_null()
                        || !w.idx_wk.is_present()
                        || w.idx_k_norm.is_null())
                {
                    return Err(format!(
                        "layer {l} is a kv-source layer with no compressor / indexer keys"
                    ));
                }
                if cfg.is_index_source(l) && (!w.idx_wq_b.is_present() || !w.idx_proj.is_present()) {
                    return Err(format!(
                        "layer {l} is an index-source layer with no indexer queries"
                    ));
                }
                if cfg.is_engram_layer(l)
                    && (!w.engram_wkv.is_present() || w.engram_q.is_null() || w.engram_k.is_null())
                {
                    return Err(format!(
                        "layer {l} is an engram layer with no engram weights"
                    ));
                }
                if w.router_b.is_null() {
                    return Err(format!("layer {l} is missing ffn_gate_bias"));
                }
                if w.router_b_vl.is_null() {
                    return Err(format!("layer {l} is missing ffn_gate_bias_vl"));
                }
            } else {
                if w.ratio != 0
                    && (!w.comp_wkv.is_present()
                        || !w.comp_wgate.is_present()
                        || w.comp_ape.is_null()
                        || w.comp_norm.is_null())
                {
                    return Err(format!(
                        "layer {l} has ratio {} but no compressor weights",
                        w.ratio
                    ));
                }
                if w.ratio == 4
                    && (!w.idx_wq_b.is_present()
                        || !w.idx_proj.is_present()
                        || !w.idx_comp_wkv.is_present()
                        || !w.idx_comp_wgate.is_present()
                        || w.idx_comp_ape.is_null()
                        || w.idx_comp_norm.is_null())
                {
                    return Err(format!("layer {l} is a CSA layer with no indexer weights"));
                }
                if !cfg.uses_hash_routing(l) && w.router_b.is_null() {
                    return Err(format!("layer {l} is missing ffn_gate_bias"));
                }
            }

            if cfg.uses_hash_routing(l) {
                let e = aff
                    .find_tensor(&format!("{p}ffn_gate_hash"))
                    .ok_or_else(|| format!("layer {l} is a hash layer with no ffn_gate_hash"))?;
                let n = (e.desc.rows * e.desc.cols) as usize;
                let src = unsafe {
                    std::slice::from_raw_parts(aff.tensor_data(e).as_ptr() as *const f32, n)
                };
                w.hash_table = if n >= 4096 {
                    src.par_iter().map(|&v| v as i32).collect()
                } else {
                    src.iter().map(|&v| v as i32).collect()
                };
            }
        }

        // KV owner map.
        let mut kv_owner = vec![0u32; cfg.n_layer as usize];
        for l in 0..cfg.n_layer {
            let mut owner = l;
            if cfg.v41 && cfg.ratio_for(l) != 0 && !cfg.is_kv_source(l) {
                let mut found = None;
                for k in (0..=l).rev() {
                    if cfg.is_kv_source(k) && cfg.ratio_for(k) == cfg.ratio_for(l) {
                        found = Some(k);
                        break;
                    }
                }
                owner = found.ok_or_else(|| {
                    format!("layer {l} compresses but no kv-source precedes it")
                })?;
            }
            kv_owner[l as usize] = owner;
            layers[l as usize].kv_owner = owner;
        }
        if let Some(set_kv_owner) = dops.set_kv_owner {
            unsafe { set_kv_owner(dops.ctx, kv_owner.as_ptr(), kv_owner.len() as u32) };
        }

        // Indexer owner map.
        let mut idx_owner = vec![0u32; cfg.n_layer as usize];
        for l in 0..cfg.n_layer {
            let mut owner = l;
            if cfg.v41 && cfg.ratio_for(l) != 0 && !cfg.is_index_source(l) {
                let mut found = None;
                for k in (0..=l).rev() {
                    if cfg.is_index_source(k) && cfg.ratio_for(k) == cfg.ratio_for(l) {
                        found = Some(k);
                        break;
                    }
                }
                owner = found.ok_or_else(|| {
                    format!("layer {l} compresses but no index-source precedes it")
                })?;
            }
            idx_owner[l as usize] = owner;
        }
        if let Some(set_idx_owner) = dops.set_idx_owner {
            unsafe { set_idx_owner(dops.ctx, idx_owner.as_ptr(), idx_owner.len() as u32) };
        }
        if let Some(set_shift_pre) = dops.set_shift_pre {
            unsafe { set_shift_pre(dops.ctx, cfg.v41) };
        }
        if let Some(set_no_qrms) = dops.set_no_qrms {
            unsafe { set_no_qrms(dops.ctx, cfg.v41) };
        }

        // Engram q*k product registration (parallel bf16 -> f32 multiply).
        let mut eng_qk = vec![-1i32; cfg.n_layer as usize];
        let mut eng_slot = vec![-1i32; cfg.n_layer as usize];
        if self.eng_on {
            let eng_c = self
                .eng_c
                .as_ref()
                .ok_or_else(|| "engram enabled without constants".to_string())?;
            if eng_c.n_layer as usize != cfg.engram_layers.len() {
                return Err(
                    "the engram file and the container disagree on how many engram layers exist"
                        .into(),
                );
            }
            if eng_c.head_dim * eng_c.n_cols == 0 {
                return Err("degenerate engram geometry".into());
            }
            if !eng_c.head_dim.is_multiple_of(32) {
                return Err(format!(
                    "engram head_dim {} is not divisible by 32",
                    eng_c.head_dim
                ));
            }
            if eng_c.vocab < cfg.vocab {
                return Err(format!(
                    "engram vocab {} is smaller than model vocab {}",
                    eng_c.vocab, cfg.vocab
                ));
            }
            let eng_in_dim = (eng_c.n_cols as u64) * (eng_c.head_dim as u64);
            let qk_len = (cfg.hc_mult as usize) * (cfg.n_embd as usize);
            for i in 0..eng_c.n_layer as usize {
                let l = cfg.engram_layers[i] as u32;
                if l >= cfg.n_layer {
                    return Err("engram layer id outside the model".into());
                }
                let w = &layers[l as usize];
                if w.engram_q.is_null() || w.engram_k.is_null() || !w.engram_wkv.is_present() {
                    return Err(format!(
                        "layer {l} is an engram layer with no engram weights"
                    ));
                }
                if let Some(ew_entry) = aff.find_tensor(&format!("blk.{l}.engram_wkv")) {
                    if ew_entry.desc.cols != eng_in_dim {
                        return Err(format!(
                            "layer {l} engram_wkv cols {} disagree with engram n_cols * head_dim ({eng_in_dim})",
                            ew_entry.desc.cols
                        ));
                    }
                }
                let q_sl = unsafe { std::slice::from_raw_parts(w.engram_q, qk_len) };
                let k_sl = unsafe { std::slice::from_raw_parts(w.engram_k, qk_len) };
                let qk: Vec<f32> = (0..qk_len)
                    .into_par_iter()
                    .map(|j| bf16_to_float(q_sl[j]) * bf16_to_float(k_sl[j]))
                    .collect();
                let h = if let Some(reg_vec) = dops.reg_vec {
                    unsafe { reg_vec(dops.ctx, qk.as_ptr(), qk.len() as u64) }
                } else {
                    -1
                };
                if h < 0 {
                    return Err("could not register the engram q*k product".into());
                }
                eng_qk[l as usize] = h;
                eng_slot[l as usize] = i as i32;
            }
        }

        self.aff = Some(aff);
        self.cfg = cfg;
        self.layers = layers;
        self.kv_owner = kv_owner;
        self.idx_owner = idx_owner;
        self.eng_qk = eng_qk;
        self.eng_slot = eng_slot;
        Ok(())
    }

    pub fn load_dspark<P: AsRef<Path>>(&mut self, path: P) -> Result<(), String> {
        self.dspark = DsparkWeights::default();
        if self.cfg.dspark_block == 0 {
            return Err("config has no dspark_block_size".into());
        }
        if self.cfg.dspark_taps.is_empty() {
            return Err("config has no dspark_target_layer_ids".into());
        }
        for &t in &self.cfg.dspark_taps {
            if t < 0 || (t as u32) >= self.cfg.n_layer {
                return Err(format!(
                    "dspark_target_layer_ids names layer {t}, which is outside the model's {}",
                    self.cfg.n_layer
                ));
            }
        }

        let main_aff = self
            .aff
            .as_ref()
            .ok_or_else(|| "model must be loaded before load_dspark".to_string())?;
        let dspark_aff = AffReader::open(path).map_err(|e| e.to_string())?;

        // Verify identical __codebook bytes when main container uses Q2; otherwise load DSpark's own Q2 codebook.
        if !self.cb.v.is_empty() {
            let a = main_aff
                .find_tensor("__codebook")
                .ok_or_else(|| "one of the containers has no __codebook".to_string())?;
            let c = dspark_aff
                .find_tensor("__codebook")
                .ok_or_else(|| "one of the containers has no __codebook".to_string())?;
            let n = a.desc.rows * a.desc.cols;
            let a_bytes = main_aff.tensor_data(a);
            let c_bytes = dspark_aff.tensor_data(c);
            let need = (n as usize) * 4;
            if c.desc.rows * c.desc.cols != n
                || a_bytes.len() < need
                || c_bytes.len() < need
                || a_bytes[..need] != c_bytes[..need]
            {
                return Err(
                    "the draft container's __codebook differs from the model's; re-run aff-quantize --dspark --codebook <the model .aff>"
                        .into(),
                );
            }
            self.dspark_cb = None;
        } else {
            self.dspark_cb = Self::read_q2_codebook(&dspark_aff)?;
        }

        let n_stage = dspark_aff.layer_count() as u32;
        if n_stage == 0 {
            return Err("draft container has no stages".into());
        }

        let dops = self.dops;
        let b = Binder {
            r: &dspark_aff,
            dops: &dops,
        };
        let mut d = DsparkWeights {
            stage: vec![LayerWeights::default(); n_stage as usize],
            ..DsparkWeights::default()
        };

        for s in 0..n_stage {
            let w = &mut d.stage[s as usize];
            let p = format!("mtp.{s}.");
            w.experts = dspark_aff.layer(s as usize) as *const aff_core::AffLayerDesc;
            w.ratio = 0;
            if let Some(miss) =
                bind_layer_common(&b, &self.cfg, &dops, &dspark_aff, &p, w, &mut self.router_bf16)
            {
                return Err(format!("draft stage {s} is missing {miss}"));
            }
            if let Some(kv_sinks) = dops.kv_sinks {
                if !w.attn_sinks.is_null() {
                    unsafe { kv_sinks(dops.ctx, self.cfg.n_layer + s, w.attn_sinks, self.cfg.n_head) };
                }
            }
            w.rope.freq_base = self.cfg.rope_theta;
            if w.router_b.is_null() {
                return Err(format!("draft stage {s} is missing ffn_gate_bias"));
            }
        }

        d.main_proj = b.dense("mtp_main_proj");
        d.main_norm = b.f32("mtp_main_norm");
        if !d.main_norm.is_null() {
            if let Some(reg_vec) = dops.reg_vec {
                d.main_norm_gpu = unsafe { reg_vec(dops.ctx, d.main_norm, self.cfg.n_embd as u64) };
            }
        }
        d.norm = b.f32("mtp_norm");
        d.hc_head_fn = b.dense("mtp_hc_head_fn");
        d.hc_head_base = b.f32("mtp_hc_head_base");
        d.hc_head_scale = b.f32("mtp_hc_head_scale");
        if let Some(reg_vec) = dops.reg_vec {
            unsafe {
                if !d.norm.is_null() {
                    d.norm_gpu = reg_vec(dops.ctx, d.norm, self.cfg.n_embd as u64);
                }
                if !d.hc_head_base.is_null() {
                    d.hc_head_base_gpu = reg_vec(dops.ctx, d.hc_head_base, self.cfg.hc_mult as u64);
                }
                if !d.hc_head_scale.is_null() {
                    d.hc_head_scale_gpu = reg_vec(dops.ctx, d.hc_head_scale, 1);
                }
            }
        }
        d.markov_w1 = b.dense("mtp_markov_w1");
        d.markov_w2 = b.dense("mtp_markov_w2");
        d.confidence = b.bf16("mtp_confidence");

        let required: [(*const u8, &'static str); 9] = [
            (d.main_proj.data, "mtp_main_proj"),
            (d.main_norm as *const u8, "mtp_main_norm"),
            (d.norm as *const u8, "mtp_norm"),
            (
                if self.cfg.v41 { 1 as *const u8 } else { d.hc_head_fn.data },
                "mtp_hc_head_fn",
            ),
            (
                if self.cfg.v41 {
                    1 as *const u8
                } else {
                    d.hc_head_base as *const u8
                },
                "mtp_hc_head_base",
            ),
            (
                if self.cfg.v41 {
                    1 as *const u8
                } else {
                    d.hc_head_scale as *const u8
                },
                "mtp_hc_head_scale",
            ),
            (d.markov_w1.data, "mtp_markov_w1"),
            (d.markov_w2.data, "mtp_markov_w2"),
            (d.confidence as *const u8, "mtp_confidence"),
        ];
        for (ptr, name) in required {
            if ptr.is_null() {
                return Err(format!("draft container is missing {name}"));
            }
        }

        d.confidence_n = self.cfg.n_embd + self.cfg.dspark_markov_rank;
        if let Some(reg_vec) = dops.reg_vec {
            if !d.confidence.is_null() {
                let mut cw = vec![0.0f32; d.confidence_n as usize];
                let src = unsafe { std::slice::from_raw_parts(d.confidence, d.confidence_n as usize) };
                bf16_dequant(src, &mut cw);
                d.confidence_gpu = unsafe { reg_vec(dops.ctx, cw.as_ptr(), d.confidence_n as u64) };
            }
        }

        if let Some(e) = dspark_aff.find_tensor("mtp_main_proj") {
            let want = (self.cfg.n_embd as u64) * (self.cfg.dspark_taps.len() as u64);
            if e.desc.cols != want {
                return Err(format!(
                    "mtp_main_proj is {} wide, but {} taps x {} is {want}",
                    e.desc.cols,
                    self.cfg.dspark_taps.len(),
                    self.cfg.n_embd
                ));
            }
        }

        self.dspark_aff = Some(dspark_aff);
        self.dspark = d;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aff_core::format::{compute_expert_layout, AffMatrixDesc, ExpertGeometry};
    use aff_format::{AffWriter, ExpertData, LayerDecl, MatrixData, TensorDecl};
    use aff_quant::pack_codebook_e4m3_quads;

    fn write_minimal_v41_container(
        path: &Path,
        geoms: &[ExpertGeometry],
        include_codebook: bool,
    ) {
        let meta = format!(
            r#"{{
              "model_type": "deepseek_v41",
              "text_config": {{
                "num_hidden_layers": {},
                "hidden_size": 128,
                "num_attention_heads": 4,
                "head_dim": 128,
                "qk_rope_head_dim": 32,
                "n_routed_experts": 1,
                "num_experts_per_tok": 1,
                "n_shared_experts": 1,
                "moe_intermediate_size": 128,
                "vocab_size": 16,
                "q_lora_rank": 128,
                "o_lora_rank": 128,
                "o_groups": 1,
                "hc_mult": 2,
                "index_head_dim": 128,
                "index_n_heads": 2,
                "index_topk": 16,
                "compress_ratios": [0, 1],
                "kv_source_layer_ids": [1],
                "index_source_layer_ids": [1],
                "candidate_source_layer_id": 1,
                "engram_layer_ids": []
              }}
            }}"#,
            geoms.len()
        );
        let layers: Vec<LayerDecl> = geoms
            .iter()
            .map(|&geom| LayerDecl { n_experts: 1, geom })
            .collect();

        let mut td = vec![
            TensorDecl { name: "token_embd".into(), rows: 16, cols: 128, quant: AffQuant::Bf16 },
            TensorDecl { name: "output".into(), rows: 16, cols: 128, quant: AffQuant::Bf16 },
            TensorDecl { name: "output_norm".into(), rows: 1, cols: 128, quant: AffQuant::F32 },
        ];
        if include_codebook {
            td.push(TensorDecl { name: "__codebook".into(), rows: 1, cols: 2048, quant: AffQuant::F32 });
        }
        for l in 0..geoms.len() {
            let p = format!("blk.{l}.");
            td.extend([
                TensorDecl { name: format!("{p}attn_norm"), rows: 1, cols: 128, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}ffn_norm"), rows: 1, cols: 128, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}attn_sinks"), rows: 1, cols: 4, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}attn_q_a"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}attn_q_b"), rows: 512, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}attn_kv"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}attn_out_a"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}attn_out_b"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}attn_q_norm"), rows: 1, cols: 128, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}attn_kv_norm"), rows: 1, cols: 128, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}ffn_gate_inp"), rows: 1, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}ffn_gate_bias"), rows: 1, cols: 1, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}ffn_gate_bias_vl"), rows: 1, cols: 1, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}shexp_gate"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}shexp_up"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}shexp_down"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}hc_attn_fn"), rows: 8, cols: 256, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}hc_attn_base"), rows: 1, cols: 8, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}hc_attn_scale"), rows: 1, cols: 3, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}hc_ffn_fn"), rows: 8, cols: 256, quant: AffQuant::Bf16 },
                TensorDecl { name: format!("{p}hc_ffn_base"), rows: 1, cols: 8, quant: AffQuant::F32 },
                TensorDecl { name: format!("{p}hc_ffn_scale"), rows: 1, cols: 3, quant: AffQuant::F32 },
            ]);
            if l == 1 {
                td.extend([
                    TensorDecl { name: format!("{p}comp_wkv"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                    TensorDecl { name: format!("{p}comp_norm"), rows: 1, cols: 128, quant: AffQuant::F32 },
                    TensorDecl { name: format!("{p}idx_wk"), rows: 128, cols: 128, quant: AffQuant::Bf16 },
                    TensorDecl { name: format!("{p}idx_k_norm"), rows: 1, cols: 128, quant: AffQuant::F32 },
                    TensorDecl { name: format!("{p}idx_wq_b"), rows: 256, cols: 128, quant: AffQuant::Bf16 },
                    TensorDecl { name: format!("{p}idx_proj"), rows: 2, cols: 128, quant: AffQuant::Bf16 },
                ]);
            }
        }

        let mut writer = AffWriter::begin(path, &meta, &layers, &td).unwrap();
        for t in &td {
            if t.name == "__codebook" {
                let cb = Codebook {
                    variants: 2,
                    k: 1024,
                    pair: 4,
                    v: vec![0.125f32; 2 * 1024 * 4],
                };
                let packed = pack_codebook_e4m3_quads(&cb);
                let mut bytes = Vec::with_capacity(packed.len() * 4);
                for w in packed {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                writer
                    .write_tensor(&t.name, &MatrixData { data: &bytes, scales: &[], rscales: &[] })
                    .unwrap();
            } else {
                let bpe = if t.quant == AffQuant::F32 { 4 } else { 2 };
                let zeros = vec![0u8; (t.rows * t.cols) as usize * bpe];
                writer
                    .write_tensor(&t.name, &MatrixData { data: &zeros, scales: &[], rscales: &[] })
                    .unwrap();
            }
        }
        for (l, geom) in geoms.iter().enumerate() {
            let mut gd = AffMatrixDesc::default();
            let mut ud = AffMatrixDesc::default();
            let mut dd = AffMatrixDesc::default();
            compute_expert_layout(geom, &mut gd, &mut ud, &mut dd);
            let gz = vec![0u8; gd.data_size as usize];
            let gs = vec![0u8; gd.scale_size as usize];
            let gr = vec![0u8; gd.rscale_size as usize];
            let uz = vec![0u8; ud.data_size as usize];
            let us = vec![0u8; ud.scale_size as usize];
            let ur = vec![0u8; ud.rscale_size as usize];
            let dz = vec![0u8; dd.data_size as usize];
            let ds = vec![0u8; dd.scale_size as usize];
            let dr = vec![0u8; dd.rscale_size as usize];
            writer
                .write_expert(
                    l as u32,
                    0,
                    &ExpertData {
                        gate: MatrixData { data: &gz, scales: &gs, rscales: &gr },
                        up: MatrixData { data: &uz, scales: &us, rscales: &ur },
                        down: MatrixData { data: &dz, scales: &ds, rscales: &dr },
                    },
                )
                .unwrap();
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn load_handles_all_mxfp4_and_heterogeneous_q2_layers() {
        let dir = std::env::temp_dir().join(format!("aff_engine_load_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let mxfp4_geom = ExpertGeometry {
            hidden: 128,
            intermediate: 128,
            gate_q: AffQuant::MxFp4,
            up_q: AffQuant::MxFp4,
            down_q: AffQuant::MxFp4,
        };
        let mixed_geom = ExpertGeometry {
            hidden: 128,
            intermediate: 128,
            gate_q: AffQuant::MxFp4,
            up_q: AffQuant::MxFp4,
            down_q: AffQuant::Q2P875Q4,
        };

        // 1. All-MXFP4 without __codebook.
        let p1 = dir.join("all_mxfp4_nocb.aff");
        write_minimal_v41_container(&p1, &[mxfp4_geom, mxfp4_geom], false);
        let mut m1 = Model::new();
        m1.load(&p1).unwrap();
        assert!(m1.cb.v.is_empty());
        assert_eq!(m1.cb.variants, 0);
        assert_eq!(m1.cb.k, 0);
        assert_eq!(m1.cb.pair, 0);
        assert_eq!(m1.expert_view(0, 0, 0).quant, AffQuant::MxFp4);

        // 2. All-MXFP4 with __codebook still present.
        let p2 = dir.join("all_mxfp4_cb.aff");
        write_minimal_v41_container(&p2, &[mxfp4_geom, mxfp4_geom], true);
        let mut m2 = Model::new();
        m2.load(&p2).unwrap();
        assert!(m2.cb.v.is_empty());

        // 3. Layer 0 all-MXFP4, layer 1 down=Q2P875Q4 -> scans all layers & matrices, unpacks __codebook.
        let p3 = dir.join("heterogeneous.aff");
        write_minimal_v41_container(&p3, &[mxfp4_geom, mixed_geom], true);
        let mut m3 = Model::new();
        m3.load(&p3).unwrap();
        assert_eq!(m3.cb.v.len(), 2 * 1024 * 4);
        assert_eq!(m3.expert_view(0, 0, 0).quant, AffQuant::MxFp4);
        assert_eq!(m3.expert_view(1, 0, 0).quant, AffQuant::MxFp4);
        assert_eq!(m3.expert_view(1, 0, 2).quant, AffQuant::Q2P875Q4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
