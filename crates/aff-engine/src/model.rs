//! Core model types, state, phase profiling, and shared helpers for `aff-engine`.

use crate::ops_abi::{
    BatchOps, DenseOps, DeviceDispatchPredFn, DraftOps, ExpertFfnBatchFn, ExpertPreloadHintFn,
    PosDraw, PrefillAliveFn, PrefillProgressFn, ResidentPredFn,
};
use aff_core::{AffLayerDesc, AffQuant, ModelConfig, RopeParams, K_SPEC_TOK};
use aff_cpu_ops::{matvec_dense_grouped_mt, matvec_dense_mt, sqrtsoftplus, DenseW, ExpertMatrixView};
use aff_engram::{EngramConsts, EngramHash, EngramTables};
use aff_format::AffReader;
use aff_quant::{expert_quant_spec, Codebook};
use parking_lot::Mutex;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use thiserror::Error;

pub const K_COMPRESSOR_ROT: u32 = 64;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("{0}")]
    Msg(String),
}

#[derive(Clone, Copy, Debug)]
pub struct DenseWeight {
    pub data: *const u8,
    pub data_bytes: usize,
    pub scales: *const u8,
    pub scales_bytes: usize,
    pub quant: u32,
    pub gpu: i32,
}

unsafe impl Send for DenseWeight {}
unsafe impl Sync for DenseWeight {}

impl Default for DenseWeight {
    fn default() -> Self {
        Self {
            data: ptr::null(),
            data_bytes: 0,
            scales: ptr::null(),
            scales_bytes: 0,
            quant: 0,
            gpu: -1,
        }
    }
}

impl DenseWeight {
    #[inline]
    pub fn is_present(&self) -> bool {
        !self.data.is_null()
    }

    /// # Safety
    /// Underlying `AffReader` mmap must remain alive for `'a`.
    pub unsafe fn as_cpu_dense_w<'a>(&self) -> Option<DenseW<'a>> {
        if self.data.is_null() {
            return None;
        }
        if self.quant == AffQuant::Fp8E4M3 as u32 {
            let data = std::slice::from_raw_parts(self.data, self.data_bytes);
            let scales = if self.scales.is_null() {
                &[][..]
            } else {
                std::slice::from_raw_parts(self.scales, self.scales_bytes)
            };
            Some(DenseW::Fp8 { data, scales })
        } else if self.quant == AffQuant::Bf16 as u32 {
            let data = std::slice::from_raw_parts(self.data as *const u16, self.data_bytes / 2);
            Some(DenseW::Bf16(data))
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub experts: *const AffLayerDesc,
    pub attn_norm: *const f32,
    pub ffn_norm: *const f32,
    pub attn_sinks: *const f32,
    pub router_w: *const u16,
    pub router_gpu: i32,
    pub router_b: *const f32,
    pub hash_table: Vec<i32>,

    pub wq_a: DenseWeight,
    pub wq_b: DenseWeight,
    pub wkv: DenseWeight,
    pub wo_a: DenseWeight,
    pub wo_b: DenseWeight,
    pub q_norm_gpu: i32,
    pub attn_norm_gpu: i32,
    pub ffn_norm_gpu: i32,
    pub hc_attn_scale_gpu: i32,
    pub hc_attn_base_gpu: i32,
    pub hc_ffn_scale_gpu: i32,
    pub hc_ffn_base_gpu: i32,
    pub kv_norm_gpu: i32,
    pub q_norm: *const f32,
    pub kv_norm: *const f32,

    pub comp_wkv: DenseWeight,
    pub comp_wgate: DenseWeight,
    pub comp_ape: *const f32,
    pub comp_norm: *const f32,
    pub idx_wq_b: DenseWeight,
    pub idx_proj: DenseWeight,
    pub idx_comp_wkv: DenseWeight,
    pub idx_comp_wgate: DenseWeight,
    pub idx_comp_ape: *const f32,
    pub idx_comp_norm: *const f32,

    pub idx_wk: DenseWeight,
    pub idx_k_norm: *const f32,
    pub router_b_vl: *const f32,

    pub engram_wkv: DenseWeight,
    pub engram_q: *const u16,
    pub engram_k: *const u16,

    pub shexp_gate: DenseWeight,
    pub shexp_up: DenseWeight,
    pub shexp_down: DenseWeight,

    pub hc_attn_fn: DenseWeight,
    pub hc_attn_base: *const f32,
    pub hc_attn_scale: *const f32,
    pub hc_ffn_fn: DenseWeight,
    pub hc_ffn_base: *const f32,
    pub hc_ffn_scale: *const f32,

    pub rope: RopeParams,
    pub ratio: u32,
    pub kv_owner: u32,
}

unsafe impl Send for LayerWeights {}
unsafe impl Sync for LayerWeights {}

impl Default for LayerWeights {
    fn default() -> Self {
        Self {
            experts: ptr::null(),
            attn_norm: ptr::null(),
            ffn_norm: ptr::null(),
            attn_sinks: ptr::null(),
            router_w: ptr::null(),
            router_gpu: -1,
            router_b: ptr::null(),
            hash_table: Vec::new(),
            wq_a: DenseWeight::default(),
            wq_b: DenseWeight::default(),
            wkv: DenseWeight::default(),
            wo_a: DenseWeight::default(),
            wo_b: DenseWeight::default(),
            q_norm_gpu: -1,
            attn_norm_gpu: -1,
            ffn_norm_gpu: -1,
            hc_attn_scale_gpu: -1,
            hc_attn_base_gpu: -1,
            hc_ffn_scale_gpu: -1,
            hc_ffn_base_gpu: -1,
            kv_norm_gpu: -1,
            q_norm: ptr::null(),
            kv_norm: ptr::null(),
            comp_wkv: DenseWeight::default(),
            comp_wgate: DenseWeight::default(),
            comp_ape: ptr::null(),
            comp_norm: ptr::null(),
            idx_wq_b: DenseWeight::default(),
            idx_proj: DenseWeight::default(),
            idx_comp_wkv: DenseWeight::default(),
            idx_comp_wgate: DenseWeight::default(),
            idx_comp_ape: ptr::null(),
            idx_comp_norm: ptr::null(),
            idx_wk: DenseWeight::default(),
            idx_k_norm: ptr::null(),
            router_b_vl: ptr::null(),
            engram_wkv: DenseWeight::default(),
            engram_q: ptr::null(),
            engram_k: ptr::null(),
            shexp_gate: DenseWeight::default(),
            shexp_up: DenseWeight::default(),
            shexp_down: DenseWeight::default(),
            hc_attn_fn: DenseWeight::default(),
            hc_attn_base: ptr::null(),
            hc_attn_scale: ptr::null(),
            hc_ffn_fn: DenseWeight::default(),
            hc_ffn_base: ptr::null(),
            hc_ffn_scale: ptr::null(),
            rope: RopeParams::default(),
            ratio: 0,
            kv_owner: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LayerState {
    pub n_raw: u32,
    pub raw_head: u32,
    pub comp_rows: u64,
    pub n_comp: u32,
    pub n_idx_comp: u32,
}

#[derive(Clone, Debug)]
pub struct SeqState {
    pub layer: Vec<LayerState>,
    pub hc: Vec<f32>,
    pub pos: u32,
    pub hc_host: bool,
    pub last_ffn_pre: [f32; 8],
    pub last_ffn_pre_valid: bool,
    pub eng_h: EngramHash,
}

impl Default for SeqState {
    fn default() -> Self {
        Self {
            layer: Vec::new(),
            hc: Vec::new(),
            pos: 0,
            hc_host: true,
            last_ffn_pre: [0.0; 8],
            last_ffn_pre_valid: false,
            eng_h: EngramHash::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DsparkWeights {
    pub stage: Vec<LayerWeights>,
    pub main_proj: DenseWeight,
    pub main_norm: *const f32,
    pub main_norm_gpu: i32,
    pub norm: *const f32,
    pub norm_gpu: i32,
    pub hc_head_fn: DenseWeight,
    pub hc_head_base: *const f32,
    pub hc_head_scale: *const f32,
    pub hc_head_base_gpu: i32,
    pub hc_head_scale_gpu: i32,
    pub markov_w1: DenseWeight,
    pub markov_w2: DenseWeight,
    pub confidence: *const u16,
    pub confidence_gpu: i32,
    pub confidence_n: u32,
}

unsafe impl Send for DsparkWeights {}
unsafe impl Sync for DsparkWeights {}

impl Default for DsparkWeights {
    fn default() -> Self {
        Self {
            stage: Vec::new(),
            main_proj: DenseWeight::default(),
            main_norm: ptr::null(),
            main_norm_gpu: -1,
            norm: ptr::null(),
            norm_gpu: -1,
            hc_head_fn: DenseWeight::default(),
            hc_head_base: ptr::null(),
            hc_head_scale: ptr::null(),
            hc_head_base_gpu: -1,
            hc_head_scale_gpu: -1,
            markov_w1: DenseWeight::default(),
            markov_w2: DenseWeight::default(),
            confidence: ptr::null(),
            confidence_gpu: -1,
            confidence_n: 0,
        }
    }
}

impl DsparkWeights {
    #[inline]
    pub fn ready(&self) -> bool {
        !self.stage.is_empty()
            && self.main_proj.is_present()
            && self.markov_w1.is_present()
            && self.markov_w2.is_present()
            && self.main_norm_gpu >= 0
            && !self.norm.is_null()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PhasePh {
    pub t: f64,
    pub wait: f64,
}

impl PhasePh {
    #[inline]
    pub fn wait_frac(&self) -> f64 {
        if self.t > 0.0 {
            self.wait / self.t
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PhaseProfile {
    pub attn_proj: PhasePh,
    pub compressor: PhasePh,
    pub indexer: PhasePh,
    pub attention: PhasePh,
    pub ffn_dense: PhasePh,
    pub ffn_routed: PhasePh,
    pub hyper: PhasePh,
    pub head: PhasePh,
    pub embed: PhasePh,
    pub attn_out: PhasePh,
    pub router: PhasePh,
    pub route: PhasePh,
    pub dispatch: PhasePh,
    pub draft_kv: PhasePh,
    pub draft_attn: PhasePh,
    pub draft_ffn: PhasePh,
    pub draft_head: PhasePh,
    pub draft_seed: PhasePh,
    pub draft_route: PhasePh,
    pub draft_ep: PhasePh,
    pub tokens: u64,
    pub blocks: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub pos_hit: [u64; K_SPEC_TOK as usize],
    pub pos_n: [u64; K_SPEC_TOK as usize],
}

impl Default for PhaseProfile {
    fn default() -> Self {
        Self {
            attn_proj: PhasePh::default(),
            compressor: PhasePh::default(),
            indexer: PhasePh::default(),
            attention: PhasePh::default(),
            ffn_dense: PhasePh::default(),
            ffn_routed: PhasePh::default(),
            hyper: PhasePh::default(),
            head: PhasePh::default(),
            embed: PhasePh::default(),
            attn_out: PhasePh::default(),
            router: PhasePh::default(),
            route: PhasePh::default(),
            dispatch: PhasePh::default(),
            draft_kv: PhasePh::default(),
            draft_attn: PhasePh::default(),
            draft_ffn: PhasePh::default(),
            draft_head: PhasePh::default(),
            draft_seed: PhasePh::default(),
            draft_route: PhasePh::default(),
            draft_ep: PhasePh::default(),
            tokens: 0,
            blocks: 0,
            drafted: 0,
            accepted: 0,
            pos_hit: [0; K_SPEC_TOK as usize],
            pos_n: [0; K_SPEC_TOK as usize],
        }
    }
}

impl PhaseProfile {
    pub fn total(&self) -> f64 {
        self.attn_proj.t
            + self.compressor.t
            + self.indexer.t
            + self.attention.t
            + self.ffn_dense.t
            + self.ffn_routed.t
            + self.hyper.t
            + self.head.t
            + self.embed.t
            + self.attn_out.t
            + self.router.t
            + self.route.t
            + self.dispatch.t
            + self.draft_kv.t
            + self.draft_attn.t
            + self.draft_ffn.t
            + self.draft_head.t
            + self.draft_seed.t
            + self.draft_route.t
            + self.draft_ep.t
    }

    pub fn total_wait(&self) -> f64 {
        self.attn_proj.wait
            + self.compressor.wait
            + self.indexer.wait
            + self.attention.wait
            + self.ffn_dense.wait
            + self.ffn_routed.wait
            + self.hyper.wait
            + self.head.wait
            + self.embed.wait
            + self.attn_out.wait
            + self.router.wait
            + self.route.wait
            + self.dispatch.wait
            + self.draft_kv.wait
            + self.draft_attn.wait
            + self.draft_ffn.wait
            + self.draft_head.wait
            + self.draft_seed.wait
            + self.draft_route.wait
            + self.draft_ep.wait
    }
}

pub fn phase_rows(p: &PhaseProfile) -> Vec<(&'static str, PhasePh)> {
    vec![
        ("embed+hyper-conn", p.hyper),
        ("attn projections", p.attn_proj),
        ("compressor", p.compressor),
        ("lightning indexer", p.indexer),
        ("attention (softmax+AV)", p.attention),
        ("attn out (inv rope, wo_a/b, hc)", p.attn_out),
        ("router (gate matvec+topk)", p.router),
        ("ffn dense (shared expert)", p.ffn_dense),
        ("route + drain (waits for layer)", p.route),
        ("expert dispatch (device)", p.dispatch),
        ("ffn routed experts", p.ffn_routed),
        ("head (vocab)", p.head),
        ("dspark main_x + draft kv", p.draft_kv),
        ("dspark attn (3 stages)", p.draft_attn),
        ("dspark ffn (3 stages)", p.draft_ffn),
        ("dspark head + markov", p.draft_head),
        ("dspark block seed (emb h2d)", p.draft_seed),
        ("dspark router drain (3x d2h)", p.draft_route),
        ("dspark head epilogue (host)", p.draft_ep),
    ]
}

#[derive(Clone, Debug)]
pub struct BlockOut {
    pub per_position_head: bool,
    pub tap_keep: u32,
    pub greedy: Vec<u32>,
    pub sample: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub query: Vec<u32>,
    pub uniforms: Vec<f32>,
    pub draws: Vec<PosDraw>,
    pub repeat_penalty: f32,
    pub penalty_ids: Vec<u32>,
    pub dry_ids: Vec<u32>,
    pub dry_delta: f32,
    pub tap_pos0: u32,
    pub tap_rows: u32,
}

impl Default for BlockOut {
    fn default() -> Self {
        Self {
            per_position_head: true,
            tap_keep: 0,
            greedy: Vec::new(),
            sample: false,
            temperature: 1.0,
            top_p: 0.95,
            min_p: 0.0,
            top_k: 0,
            query: Vec::new(),
            uniforms: Vec::new(),
            draws: Vec::new(),
            repeat_penalty: 1.0,
            penalty_ids: Vec::new(),
            dry_ids: Vec::new(),
            dry_delta: 0.0,
            tap_pos0: 0,
            tap_rows: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrefillVision<'a> {
    pub embeddings: &'a [f32],
    pub start: u32,
    pub count: u32,
}

#[derive(Default)]
pub struct HybridCensus {
    pub calls: u64,
    pub tokens: u64,
    pub hits: [u64; 16],
    pub slots: u64,
    pub slots_miss: u64,
    pub distinct: u64,
    pub distinct_miss: u64,
    pub worst_miss: u64,
}

impl HybridCensus {
    pub fn report(&self) {
        if self.calls == 0 {
            return;
        }
        aff_ui::log::out(&format!(
            "\nhybrid census: {} layer-dispatches, {:.2} tokens each\n",
            self.calls,
            self.tokens as f64 / self.calls as f64
        ));
        aff_ui::log::out(&format!(
            "  slots {:.1} a layer, {:.1} of them missing ({:.1}%)\n",
            self.slots as f64 / self.calls as f64,
            self.slots_miss as f64 / self.calls as f64,
            100.0 * self.slots_miss as f64 / self.slots.max(1) as f64
        ));
        aff_ui::log::out(&format!(
            "  DISTINCT experts {:.1} a layer, {:.1} of them missing ({:.1}%), worst {}\n",
            self.distinct as f64 / self.calls as f64,
            self.distinct_miss as f64 / self.calls as f64,
            100.0 * self.distinct_miss as f64 / self.distinct.max(1) as f64,
            self.worst_miss
        ));
        let mut s = String::from("  H-index (per token, resident of k):");
        for h in 0..8usize {
            if self.hits[h] != 0 {
                s.push_str(&format!(
                    "  H{h} {:.1}%",
                    100.0 * self.hits[h] as f64 / self.tokens.max(1) as f64
                ));
            }
        }
        s.push('\n');
        aff_ui::log::out(&s);
    }
}

pub fn env_bool_default_on(key: &str) -> bool {
    match std::env::var(key) {
        Ok(v) if !v.is_empty() && v == "0" => false,
        _ => true,
    }
}

pub fn env_bool_default_off(key: &str) -> bool {
    match std::env::var(key) {
        Ok(v) if !v.is_empty() && v != "0" => true,
        _ => false,
    }
}

pub(crate) fn profiling() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AFF_PROFILE").is_some())
}

pub(crate) fn sparse_indexer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("AFF_SPARSE_INDEXER") {
        Ok(v) if !v.is_empty() => v != "0" && v != "off" && v != "false",
        _ => true,
    })
}

pub(crate) fn begin_bf16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_BEGIN_BF16"))
}

pub(crate) fn engram_raw_h2d_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_ENGRAM_FP8") && env_bool_default_on("AFF_ENGRAM_RAW_H2D"))
}

pub(crate) fn engram_async_dec_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_ENGRAM_ASYNC_DEC"))
}

pub(crate) fn dspark_engram_overlap_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_DSPARK_ENGRAM_OVERLAP"))
}

#[derive(Default)]
pub(crate) struct EngramRow0Prestage {
    pub valid: bool,
    pub token_id: u32,
    pub pos0: u32,
    pub prev_hash: u64,
    pub use_raw: bool,
    pub nl: usize,
    pub nc: usize,
    pub rstride: usize,
    pub idim: usize,
    pub ids: Vec<i64>,
    pub raw: Vec<u8>,
    pub rows: Vec<f32>,
}

pub(crate) struct PhaseTimer {
    pub on: bool,
    pub t: Instant,
    pub w: u64,
}

impl PhaseTimer {
    #[inline]
    pub fn begin(on: bool) -> Self {
        Self {
            on,
            t: Instant::now(),
            w: if on { aff_gpu::drain_ns_now() } else { 0 },
        }
    }

    #[inline]
    pub fn record(&mut self, ph: &mut PhasePh) {
        if !self.on {
            return;
        }
        let now = Instant::now();
        let w = aff_gpu::drain_ns_now();
        ph.t += now.duration_since(self.t).as_secs_f64();
        ph.wait += (w.saturating_sub(self.w) as f64) * 1e-9;
        self.t = now;
        self.w = w;
    }
}

#[derive(Default)]
pub(crate) struct ModelScratch {
    pub emb: Vec<f32>,
    pub emb_bf16: Vec<u16>,
    pub normb: Vec<f32>,
    pub blockh: Vec<f32>,
    pub rlogb: Vec<f32>,
    pub iqb: Vec<f32>,
    pub swb: Vec<f32>,
    pub sw: Vec<f32>,
    pub hg: Vec<f32>,
    pub hu: Vec<f32>,
    pub ha: Vec<f32>,
    pub embd: Vec<f32>,
    pub norm: Vec<f32>,
    pub flat: Vec<f32>,
    pub pre: Vec<f32>,
    pub selb: Vec<u32>,
    pub nselb: Vec<u32>,
    pub ncompb: Vec<u32>,
    pub sel: Vec<u32>,
    pub handled: Vec<u8>,
    pub residentb: Vec<u8>,
    pub eng_alive: Vec<u8>,
    pub tap_at: Vec<i32>,
    pub draft_selb: Vec<u32>,
    pub draft_nselb: Vec<u32>,
    pub draft_swb: Vec<f32>,
    pub draft_handled: Vec<u8>,
    pub dspark_emb: Vec<f32>,
    pub dspark_emb_bf16: Vec<u16>,
    pub dspark_conf: Vec<f32>,
    pub eng_ids: Vec<i64>,
    pub eng_rows: Vec<f32>,
    pub eng_raw: Vec<u8>,
    pub next_eng_ids: Vec<i64>,
    pub next_eng_rows: Vec<f32>,
    pub next_eng_raw: Vec<u8>,
    pub census_seen: Vec<u8>,
    pub census_seenm: Vec<u8>,
}

pub struct Model {
    pub(crate) aff: Option<AffReader>,
    pub(crate) dspark_aff: Option<AffReader>,
    pub(crate) dspark: DsparkWeights,
    pub(crate) cfg: ModelConfig,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) embed: *const u16,
    pub(crate) embed_uva: *const u16,
    pub(crate) head: DenseWeight,
    pub(crate) out_norm: *const f32,
    pub(crate) hc_head_fn: DenseWeight,
    pub(crate) hc_head_base: *const f32,
    pub(crate) hc_head_scale: *const f32,
    pub(crate) out_norm_gpu: i32,
    pub(crate) hc_head_base_gpu: i32,
    pub(crate) hc_head_scale_gpu: i32,
    pub(crate) cb: Codebook,
    pub(crate) dspark_cb: Option<Codebook>,
    pub(crate) router_bf16: Vec<Vec<u16>>,

    pub(crate) ffnb: Option<ExpertFfnBatchFn>,
    pub(crate) ffnb_ctx: *mut c_void,
    pub(crate) ddp: Option<DeviceDispatchPredFn>,
    pub(crate) ddp_ctx: *mut c_void,
    pub(crate) res: Option<ResidentPredFn>,
    pub(crate) res_ctx: *mut c_void,
    pub(crate) preload_hint: Option<ExpertPreloadHintFn>,
    pub(crate) preload_ctx: *mut c_void,
    pub(crate) dops: DenseOps,
    pub(crate) bops: BatchOps,
    pub(crate) drops: DraftOps,

    pub(crate) pp: Mutex<(Option<PrefillProgressFn>, *mut c_void)>,
    pub(crate) pa: Mutex<(Option<PrefillAliveFn>, *mut c_void)>,
    pub(crate) prof: Mutex<PhaseProfile>,
    pub(crate) census: Mutex<HybridCensus>,
    pub(crate) scratch: Mutex<ModelScratch>,

    pub(crate) dspark_conf_on: bool,
    pub(crate) kv_owner: Vec<u32>,
    pub(crate) idx_owner: Vec<u32>,
    pub(crate) index_topk_override: u32,
    pub(crate) cand_topk_override: u32,
    pub(crate) max_layers: u32,

    pub(crate) eng_c: Option<Arc<EngramConsts>>,
    pub(crate) eng_t: Option<Arc<EngramTables>>,
    pub(crate) eng_on: bool,
    pub(crate) eng_qk: Vec<i32>,
    pub(crate) eng_slot: Vec<i32>,
    pub(crate) eng_bg: OnceLock<crate::prefill::EngramBgWorker>,
    pub(crate) eng_row0: Arc<Mutex<EngramRow0Prestage>>,
}

// SAFETY: Immutable weight pointers reference owned `AffReader` mmaps; mutable state is protected by Mutexes.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model {
    pub fn new() -> Self {
        Self {
            aff: None,
            dspark_aff: None,
            dspark: DsparkWeights::default(),
            cfg: ModelConfig::default(),
            layers: Vec::new(),
            embed: ptr::null(),
            embed_uva: ptr::null(),
            head: DenseWeight::default(),
            out_norm: ptr::null(),
            hc_head_fn: DenseWeight::default(),
            hc_head_base: ptr::null(),
            hc_head_scale: ptr::null(),
            out_norm_gpu: -1,
            hc_head_base_gpu: -1,
            hc_head_scale_gpu: -1,
            cb: Codebook::default(),
            dspark_cb: None,
            router_bf16: Vec::new(),
            ffnb: None,
            ffnb_ctx: ptr::null_mut(),
            ddp: None,
            ddp_ctx: ptr::null_mut(),
            res: None,
            res_ctx: ptr::null_mut(),
            preload_hint: None,
            preload_ctx: ptr::null_mut(),
            dops: DenseOps::default(),
            bops: BatchOps::default(),
            drops: DraftOps::default(),
            pp: Mutex::new((None, ptr::null_mut())),
            pa: Mutex::new((None, ptr::null_mut())),
            prof: Mutex::new(PhaseProfile::default()),
            census: Mutex::new(HybridCensus::default()),
            scratch: Mutex::new(ModelScratch::default()),
            dspark_conf_on: false,
            kv_owner: Vec::new(),
            idx_owner: Vec::new(),
            index_topk_override: 0,
            cand_topk_override: 0,
            max_layers: 0,
            eng_c: None,
            eng_t: None,
            eng_on: false,
            eng_qk: Vec::new(),
            eng_slot: Vec::new(),
            eng_bg: OnceLock::new(),
            eng_row0: Arc::new(Mutex::new(EngramRow0Prestage::default())),
        }
    }

    /// Launches a background NUMA-1 gather for row 0 `(first_id, s.pos)` into `self.eng_row0`
    /// while the GPU executes queued DSpark draft stages + head (`AFF_DSPARK_ENGRAM_OVERLAP=1`).
    pub(crate) fn prepare_engram_row0(&self, first_id: u32, s: &SeqState) {
        if !dspark_engram_overlap_enabled() || !self.eng_on || !s.eng_h.ready() {
            return;
        }
        let (Some(eng_c), Some(eng_t)) = (self.eng_c.as_ref(), self.eng_t.as_ref()) else {
            return;
        };
        let nl = eng_c.n_layer as usize;
        let nc = eng_c.n_cols as usize;
        let idim = (nc * (eng_c.head_dim as usize)) as usize;
        if nl == 0 || nc == 0 || idim == 0 {
            return;
        }
        let rstride = eng_t.raw_mxfp8_stride() as usize;
        let mut use_raw = self.bops.engram_mxfp8.is_some()
            && engram_raw_h2d_enabled()
            && rstride > 0
            && idim.is_multiple_of(128);
        if use_raw {
            for i in 0..nl {
                let el = *self.cfg.engram_layers.get(i).unwrap_or(&0) as u32;
                if !eng_t.has_mxfp8(i as u32)
                    || el >= self.cfg.n_layer
                    || self.layers[el as usize].engram_wkv.quant != AffQuant::Fp8E4M3 as u32
                {
                    use_raw = false;
                    break;
                }
            }
        }
        let pos0 = s.pos;
        if let Some(bg) = self.eng_bg.get() {
            bg.wait();
        }
        let (mut ids_buf, mut raw, mut rows) = {
            let mut slot = self.eng_row0.lock();
            slot.valid = false;
            (
                std::mem::take(&mut slot.ids),
                std::mem::take(&mut slot.raw),
                std::mem::take(&mut slot.rows),
            )
        };
        ids_buf.resize(nl * nc, 0);
        let Some(prev_hash) = s.eng_h.peek_single(first_id, pos0 as u64, &mut ids_buf) else {
            let mut slot = self.eng_row0.lock();
            slot.ids = ids_buf;
            slot.raw = raw;
            slot.rows = rows;
            return;
        };
        let eng_t_arc = Arc::clone(eng_t);
        let slot_arc = Arc::clone(&self.eng_row0);
        let bg = self.eng_bg.get_or_init(crate::prefill::EngramBgWorker::new);
        bg.launch(move |_pool| {
            if use_raw {
                raw.resize(nl * rstride, 0);
                for si in 0..nl {
                    eng_t_arc.gather_mxfp8_strided(
                        &ids_buf[si * nc..(si + 1) * nc],
                        nc,
                        si,
                        1,
                        &mut raw[si * rstride..(si + 1) * rstride],
                    );
                }
            } else {
                rows.resize(nl * idim, 0.0);
                for si in 0..nl {
                    eng_t_arc.gather(
                        si as u32,
                        &ids_buf[si * nc..(si + 1) * nc],
                        &mut rows[si * idim..(si + 1) * idim],
                    );
                }
            }
            let mut slot = slot_arc.lock();
            slot.valid = true;
            slot.token_id = first_id;
            slot.pos0 = pos0;
            slot.prev_hash = prev_hash;
            slot.use_raw = use_raw;
            slot.nl = nl;
            slot.nc = nc;
            slot.rstride = rstride;
            slot.idim = idim;
            slot.ids = ids_buf;
            slot.raw = raw;
            slot.rows = rows;
        });
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn reader(&self) -> Option<&AffReader> {
        self.aff.as_ref()
    }

    pub fn reader_mut(&mut self) -> Option<&mut AffReader> {
        self.aff.as_mut()
    }

    pub fn dspark(&self) -> &DsparkWeights {
        &self.dspark
    }

    pub fn dspark_reader(&self) -> Option<&AffReader> {
        self.dspark_aff.as_ref()
    }

    pub fn dspark_bytes(&self) -> u64 {
        if self.dspark.stage.is_empty() {
            0
        } else {
            self.dspark_aff.as_ref().map_or(0, |r| r.header().file_size)
        }
    }

    pub fn codebook(&self) -> &Codebook {
        &self.cb
    }

    pub fn dspark_codebook(&self) -> &Codebook {
        self.dspark_cb.as_ref().unwrap_or(&self.cb)
    }

    pub fn set_index_topk(&mut self, k: u32) {
        self.index_topk_override = k;
    }

    pub fn set_candidate_topk_blocks(&mut self, b: u32) {
        self.cand_topk_override = b;
    }

    pub fn set_max_layers(&mut self, n: u32) {
        self.max_layers = n;
    }

    pub fn engram_on(&self) -> bool {
        self.eng_on
    }

    pub fn engram_in_dim(&self) -> u32 {
        if self.eng_on {
            self.eng_c
                .as_ref()
                .map_or(0, |c| c.n_cols * c.head_dim)
        } else {
            0
        }
    }

    pub fn engram_bytes(&self) -> u64 {
        self.eng_t.as_ref().map_or(0, |t| t.bytes())
    }

    pub fn start_engram_warm_numa1(&self) {
        if let Some(t) = &self.eng_t {
            t.start_background_warm_numa1();
        }
    }

    pub fn set_dense_ops(&mut self, d: DenseOps) {
        self.dops = d;
    }

    pub fn set_batch_ops(&mut self, b: BatchOps) {
        self.bops = b;
    }

    pub fn set_draft_ops(&mut self, d: DraftOps) {
        self.drops = d;
    }

    pub fn set_embed_uva(&mut self, ptr: *const u16) {
        self.embed_uva = ptr;
    }

    pub fn embed_ptr(&self) -> *const u16 {
        self.embed
    }

    /// # Safety
    /// `ctx` must remain valid while callbacks are installed.
    pub unsafe fn set_expert_ffn_batch(&mut self, f: Option<ExpertFfnBatchFn>, ctx: *mut c_void) {
        self.ffnb = f;
        self.ffnb_ctx = ctx;
    }

    /// # Safety
    /// `ctx` must remain valid while callbacks are installed.
    pub unsafe fn set_resident_pred(&mut self, f: Option<ResidentPredFn>, ctx: *mut c_void) {
        self.res = f;
        self.res_ctx = ctx;
    }

    /// # Safety
    /// `ctx` must remain valid while callbacks are installed.
    pub unsafe fn set_device_dispatch_pred(
        &mut self,
        f: Option<DeviceDispatchPredFn>,
        ctx: *mut c_void,
    ) {
        self.ddp = f;
        self.ddp_ctx = ctx;
    }

    /// # Safety
    /// `ctx` must remain valid while callbacks are installed.
    pub unsafe fn set_expert_preload_hint(
        &mut self,
        f: Option<ExpertPreloadHintFn>,
        ctx: *mut c_void,
    ) {
        self.preload_hint = f;
        self.preload_ctx = ctx;
    }

    /// # Safety
    /// `ctx` must remain valid while callback is installed.
    pub unsafe fn set_prefill_progress(&self, f: Option<PrefillProgressFn>, ctx: *mut c_void) {
        *self.pp.lock() = (f, ctx);
    }

    /// # Safety
    /// `ctx` must remain valid while callback is installed.
    pub unsafe fn set_prefill_alive(&self, f: Option<PrefillAliveFn>, ctx: *mut c_void) {
        *self.pa.lock() = (f, ctx);
    }

    pub fn set_dspark_confidence_enabled(&mut self, on: bool) {
        self.dspark_conf_on = on;
    }

    pub fn dspark_confidence(&self) -> Vec<f32> {
        self.scratch.lock().dspark_conf.clone()
    }

    /// Borrows the current DSpark confidence slice directly from scratch without cloning.
    pub fn dspark_confidence_slice(&self) -> parking_lot::MappedMutexGuard<'_, [f32]> {
        parking_lot::MutexGuard::map(self.scratch.lock(), |sc| sc.dspark_conf.as_mut_slice())
    }

    pub fn profile(&self) -> PhaseProfile {
        *self.prof.lock()
    }

    pub fn reset_profile(&self) {
        *self.prof.lock() = PhaseProfile::default();
    }

    pub fn report_hybrid_census(&self) {
        self.census.lock().report();
    }

    pub fn note_block(&self, drafted: u32, accepted: u32, matched: &[u8]) {
        let mut p = self.prof.lock();
        p.blocks += 1;
        p.drafted += drafted as u64;
        p.accepted += accepted as u64;
        let lim = (drafted as usize).min(K_SPEC_TOK as usize).min(matched.len());
        for j in 0..lim {
            p.pos_n[j] += 1;
            if matched[j] != 0 {
                p.pos_hit[j] += 1;
            }
        }
    }

    pub fn force_resident_routing() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| env_bool_default_off("AFF_FORCE_RESIDENT"))
    }

    pub fn init_state(&self, s: &mut SeqState, max_pos: u64) {
        s.layer = vec![LayerState::default(); self.cfg.n_layer as usize];
        s.hc = vec![0.0f32; (self.cfg.hc_mult as usize) * (self.cfg.n_embd as usize)];
        s.pos = 0;
        s.hc_host = true;
        s.last_ffn_pre = [0.0; 8];
        s.last_ffn_pre_valid = false;
        if self.eng_on {
            if let Some(eng_c) = &self.eng_c {
                s.eng_h.init(Arc::clone(eng_c), max_pos.min(4096));
            }
        }
        if let Some(reset) = self.bops.compress_reset {
            if !self.bops.ctx.is_null() {
                unsafe {
                    let _ = reset(self.bops.ctx);
                }
            }
        }
        for l in 0..self.cfg.n_layer {
            let ratio = self.cfg.ratio_for(l);
            if ratio != 0 {
                s.layer[l as usize].comp_rows = max_pos / (ratio as u64) + 2;
            }
        }
    }

    pub fn rollback(&self, s: &mut SeqState, keep: u32) {
        if keep > s.pos {
            return;
        }
        s.eng_h.truncate_to(keep as u64);
        for l in 0..self.cfg.n_layer {
            let st = &mut s.layer[l as usize];
            let ratio = self.cfg.ratio_for(l);
            st.n_raw = keep.min(self.cfg.sliding);
            st.raw_head = if self.cfg.sliding != 0 {
                keep % self.cfg.sliding
            } else {
                0
            };
            if ratio != 0 {
                st.n_comp = st.n_comp.min(keep / ratio);
                if ratio == 4 || self.cfg.v41 {
                    st.n_idx_comp = st.n_idx_comp.min(keep / ratio);
                }
            }
        }
        s.pos = keep;
    }

    pub fn restore_state(&self, s: &mut SeqState, pos: u32, ids: Option<&[u32]>) {
        if s.layer.len() < self.cfg.n_layer as usize {
            return;
        }
        if self.eng_on {
            if let (Some(ids_sl), Some(eng_c)) = (ids, &self.eng_c) {
                if !s.eng_h.ready() {
                    s.eng_h.init(Arc::clone(eng_c), (pos as u64).min(4096));
                } else {
                    s.eng_h.truncate_to(pos as u64);
                }
                if pos > 0 {
                    let k = pos.min(s.eng_h.lookback()) as usize;
                    let start = (pos as usize).saturating_sub(k);
                    if start + k <= ids_sl.len() {
                        s.eng_h.seed(&ids_sl[start..start + k], start as u64);
                    }
                }
            }
        }
        for l in 0..self.cfg.n_layer {
            let st = &mut s.layer[l as usize];
            let ratio = self.cfg.ratio_for(l);
            st.n_raw = pos.min(self.cfg.sliding);
            st.raw_head = if self.cfg.sliding != 0 {
                pos % self.cfg.sliding
            } else {
                0
            };
            if ratio != 0 {
                st.n_comp = pos / ratio;
                if ratio == 4 || self.cfg.v41 {
                    st.n_idx_comp = pos / ratio;
                }
            }
        }
        s.pos = pos;
    }

    pub(crate) fn expert_view(&self, layer: u32, expert: u32, which: usize) -> ExpertMatrixView<'_> {
        let aff = self.aff.as_ref().expect("model loaded");
        let desc = aff.layer(layer as usize);
        let ev = aff.expert(layer, expert);
        let (m, d) = match which {
            0 => (ev.gate, desc.gate),
            1 => (ev.up, desc.up),
            _ => (ev.down, desc.down),
        };
        ExpertMatrixView {
            data: m.data,
            scales: m.scales.unwrap_or(&[]),
            rscales: m.rscales.unwrap_or(&[]),
            rows: d.rows,
            cols: d.cols,
            spec: expert_quant_spec(d.quant),
            quant: AffQuant::from_u32(d.quant).expect("unsupported expert quant"),
        }
    }

    pub(crate) fn dense_mv(&self, w: &DenseWeight, x: &[f32], rows: u64, cols: u64, y: &mut [f32]) {
        if let Some(mv) = self.dops.mv {
            if w.gpu >= 0 {
                unsafe { mv(self.dops.ctx, w.gpu, x.as_ptr(), rows, cols, y.as_mut_ptr()) };
                return;
            }
        }
        if let Some(cw) = unsafe { w.as_cpu_dense_w() } {
            matvec_dense_mt(&cw, x, rows, cols, y);
        }
    }

    pub(crate) fn dense_mvg(
        &self,
        w: &DenseWeight,
        x: &[f32],
        n_groups: u32,
        group_dim: u64,
        rank: u64,
        y: &mut [f32],
    ) {
        if let Some(mvg) = self.dops.mvg {
            if w.gpu >= 0 {
                unsafe {
                    mvg(
                        self.dops.ctx,
                        w.gpu,
                        x.as_ptr(),
                        n_groups,
                        group_dim,
                        rank,
                        y.as_mut_ptr(),
                    );
                }
                return;
            }
        }
        if let Some(cw) = unsafe { w.as_cpu_dense_w() } {
            matvec_dense_grouped_mt(&cw, x, n_groups, group_dim, rank, y);
        }
    }

    pub(crate) fn force_resident(
        &self,
        layer: u32,
        logits: Option<&[f32]>,
        sel: &mut [u32],
        w: &mut [f32],
        n: &mut u32,
    ) {
        let Some(res_fn) = self.res else {
            return;
        };
        if *n == 0 || !Self::force_resident_routing() {
            return;
        }
        let nn = *n as usize;
        if (0..nn).all(|k| unsafe { res_fn(self.res_ctx, layer, sel[k]) }) {
            return;
        }

        if let Some(logits) = logits {
            let bias_ptr = self.layers[layer as usize].router_b;
            let k = 8u32.min(self.cfg.n_expert_used.min(self.cfg.n_expert)) as usize;
            let mut best = [0u32; 8];
            let mut bsel = [0.0f32; 8];
            let mut got = 0usize;
            for e in 0..self.cfg.n_expert {
                if !unsafe { res_fn(self.res_ctx, layer, e) } {
                    continue;
                }
                let b_val = if bias_ptr.is_null() {
                    0.0
                } else {
                    unsafe { *bias_ptr.add(e as usize) }
                };
                let sv = sqrtsoftplus(logits[e as usize]) + b_val;
                if got == k && sv <= bsel[got - 1] {
                    continue;
                }
                let mut at = if got < k { got } else { k - 1 };
                while at > 0 && sv > bsel[at - 1] {
                    bsel[at] = bsel[at - 1];
                    best[at] = best[at - 1];
                    at -= 1;
                }
                bsel[at] = sv;
                best[at] = e;
                if got < k {
                    got += 1;
                }
            }
            if got == k {
                let mut sum = 0.0f64;
                let mut score = [0.0f32; 8];
                for i in 0..k {
                    score[i] = sqrtsoftplus(logits[best[i] as usize]);
                    sum += score[i] as f64;
                }
                if sum < 6.103515625e-5 {
                    sum = 6.103515625e-5;
                }
                let inv = if self.cfg.norm_topk_prob {
                    1.0 / sum
                } else {
                    1.0
                };
                for i in 0..k {
                    sel[i] = best[i];
                    w[i] = (score[i] as f64 * inv * (self.cfg.routed_scaling as f64)) as f32;
                }
                *n = k as u32;
                return;
            }
        }

        for k in 0..nn {
            if unsafe { res_fn(self.res_ctx, layer, sel[k]) } {
                continue;
            }
            for step in 1..=self.cfg.n_expert {
                let cand = (sel[k] + step) % self.cfg.n_expert;
                if !unsafe { res_fn(self.res_ctx, layer, cand) } {
                    continue;
                }
                let taken = (0..nn).any(|j| j != k && sel[j] == cand);
                if taken {
                    continue;
                }
                sel[k] = cand;
                break;
            }
        }
    }
}

#[inline]
pub(crate) fn sigmoid_f32(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

#[inline]
pub(crate) fn is_v41_protected_expert(n_layer: u32, n_expert: u32, l: u32, e: u32) -> bool {
    aff_placement::is_v41_massive_expert(n_layer, n_expert, l * n_expert + e)
}

#[inline]
pub(crate) fn ensure_vec_len<T: Clone + Default>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}
