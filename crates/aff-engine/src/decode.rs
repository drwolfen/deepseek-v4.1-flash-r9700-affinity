//! Single-token forward pass (`Model::forward_token`).

use crate::model::{
    engram_async_dec_enabled, engram_raw_h2d_enabled, profiling, sigmoid_f32,
    sparse_indexer_enabled, Model, PhaseTimer, SeqState, K_COMPRESSOR_ROT,
};
use crate::ops_abi::{CompressArgs, IndexArgs};
use crate::prefill::{
    launch_engram_layer, EngramBgWorker, EngramWaitGuard, SendConstPtr, SendPtr,
};
use aff_core::{rope_derive, AffQuant};
use aff_cpu_ops::{
    expert_gemv_scaled_mt, hc_control, hc_expand, hc_reduce, head_rms_norm_inplace,
    indexer_short_seq_skip, matvec_bf16, rms_norm, rms_norm_noweight, rope_tail, route_topk,
    sqrtsoftplus, swiglu, ExpertMatrixView, HcControl,
};
use aff_quant::{bf16_dequant, bf16_to_float};
use rayon::prelude::*;
use std::ptr;
use std::sync::Arc;

impl Model {
    /// Convenience wrapper around `forward_token` when no custom expert fetcher is supplied.
    pub fn forward_token_simple<'a>(
        &'a self,
        token_id: u32,
        s: &mut SeqState,
        logits: &mut Vec<f32>,
        routed_experts: bool,
    ) {
        self.forward_token::<fn(u32, u32, usize) -> ExpertMatrixView<'a>>(
            token_id,
            s,
            None,
            logits,
            routed_experts,
        );
    }

    /// Runs a single-token decode forward pass, writing vocabulary logits into `logits`.
    pub fn forward_token<'a, F>(
        &'a self,
        token_id: u32,
        s: &mut SeqState,
        fetch: Option<&F>,
        logits: &mut Vec<f32>,
        routed_experts: bool,
    ) where
        F: Fn(u32, u32, usize) -> ExpertMatrixView<'a>,
    {
        let prof_on = profiling();
        let dev_hc = self
            .dops
            .hc_ready
            .is_some_and(|f| unsafe { f(self.dops.ctx) })
            && self.dops.hc_pre.is_some()
            && self.dops.hc_post.is_some();
        let mut pt = PhaseTimer::begin(prof_on);

        if !s.hc_host {
            aff_ui::log::fatal(
                "fatal: forward_token on a sequence whose hidden state a BLOCK left in VRAM. The host lanes are stale — and after a partial acceptance they belong to a position the sequence has rewound past. Run one path or the other.\n",
            );
            std::process::abort();
        }

        let e = self.cfg.n_embd;
        let nh = self.cfg.n_head;
        let hc = self.cfg.hc_mult;
        let ac = self.cfg.attn();
        let w_qk = ac.qk_width();
        let rot = self.cfg.rope_dim;
        let qr = self.cfg.q_lora_rank;
        let or = self.cfg.o_lora_rank;
        let ihd = self.cfg.index_head_dim;
        let inh = self.cfg.index_n_heads;
        let pos = s.pos;

        if !self.embed.is_null() {
            let src_emb = if !self.embed_uva.is_null() {
                self.embed_uva
            } else {
                self.embed
            };
            let mut emb_v = vec![0.0f32; e as usize];
            let src_row = unsafe {
                std::slice::from_raw_parts(src_emb.add((token_id as usize) * (e as usize)), e as usize)
            };
            bf16_dequant(src_row, &mut emb_v);
            for h in 0..hc as usize {
                s.hc[h * (e as usize)..(h + 1) * (e as usize)].copy_from_slice(&emb_v);
            }
            if dev_hc {
                if let Some(hc_seed) = self.dops.hc_seed {
                    unsafe { hc_seed(self.dops.ctx, emb_v.as_ptr(), e, hc) };
                }
            }
        }

        let eng_n_layer = self.eng_c.as_ref().map_or(0, |c| c.n_layer);
        let eng_n_cols = self.eng_c.as_ref().map_or(0, |c| c.n_cols);
        let eng_head_dim = self.eng_c.as_ref().map_or(0, |c| c.head_dim);
        let eng_in_dim = eng_n_cols * eng_head_dim;
        let eng_raw_stride = self.eng_t.as_ref().map_or(0, |t| t.raw_mxfp8_stride());
        let mut use_raw_eng = self.eng_on
            && eng_n_layer > 0
            && self.eng_t.is_some()
            && self.dops.engram_mxfp8.is_some()
            && engram_raw_h2d_enabled()
            && eng_raw_stride > 0
            && eng_in_dim.is_multiple_of(128);
        if use_raw_eng {
            let eng_t = self.eng_t.as_ref().unwrap();
            for i in 0..eng_n_layer as usize {
                let el = self.cfg.engram_layers[i] as u32;
                if !eng_t.has_mxfp8(i as u32)
                    || el >= self.cfg.n_layer
                    || self.layers[el as usize].engram_wkv.quant != AffQuant::Fp8E4M3 as u32
                {
                    use_raw_eng = false;
                    break;
                }
            }
        }
        let async_eng = self.eng_on
            && eng_n_layer > 0
            && self.eng_t.is_some()
            && self.dops.engram.is_some()
            && engram_async_dec_enabled();

        let mut sc_eng_guard = if self.eng_on && eng_n_layer > 0 {
            Some(self.scratch.lock())
        } else {
            None
        };
        let mut eng_wait = EngramWaitGuard::new();
        let mut pin_layer_raw: [*mut u8; 8] = [ptr::null_mut(); 8];
        let claim_dec_raw_slot = |slot_idx: usize,
                                  eng_raw: &mut Vec<u8>,
                                  pin_slots: &mut [*mut u8; 8]|
         -> *mut u8 {
            let claimed = if slot_idx < pin_slots.len() && !self.bops.ctx.is_null() {
                self.bops
                    .engram_stage_claim
                    .map(|f| unsafe { f(self.bops.ctx, eng_raw_stride as usize, slot_idx) })
                    .unwrap_or(ptr::null_mut())
            } else {
                ptr::null_mut()
            };
            if !claimed.is_null() {
                pin_slots[slot_idx] = claimed;
                claimed
            } else {
                eng_raw.resize((eng_n_layer as usize) * (eng_raw_stride as usize), 0);
                unsafe { eng_raw.as_mut_ptr().add(slot_idx * (eng_raw_stride as usize)) }
            }
        };

        if let (Some(eng_c), Some(sc)) = (&self.eng_c, sc_eng_guard.as_deref_mut()) {
            if !s.eng_h.ready() {
                s.eng_h.init(Arc::clone(eng_c), 0);
            }
            let ids_len = (eng_n_layer as usize) * (eng_n_cols as usize);
            sc.eng_ids.resize(ids_len, 0);
            let mut raw0_ptr = ptr::null_mut();
            if use_raw_eng {
                if async_eng {
                    raw0_ptr = claim_dec_raw_slot(0, &mut sc.eng_raw, &mut pin_layer_raw);
                } else {
                    sc.eng_raw
                        .resize((eng_n_layer as usize) * (eng_raw_stride as usize), 0);
                    raw0_ptr = sc.eng_raw.as_mut_ptr();
                }
            } else {
                sc.eng_rows
                    .resize((eng_n_layer as usize) * (eng_in_dim as usize), 0.0);
            }
            s.eng_h.push(&[token_id], pos as u64, &mut sc.eng_ids, None);

            if async_eng {
                let bg = self.eng_bg.get_or_init(EngramBgWorker::new);
                let raw_l0_ptr = if use_raw_eng {
                    raw0_ptr
                } else {
                    ptr::null_mut()
                };
                launch_engram_layer(
                    bg,
                    Arc::clone(self.eng_t.as_ref().unwrap()),
                    SendConstPtr(sc.eng_ids.as_ptr()),
                    SendPtr(raw_l0_ptr),
                    SendPtr(sc.eng_rows.as_mut_ptr()),
                    0,
                    eng_n_layer as usize,
                    eng_n_cols as usize,
                    1,
                    eng_raw_stride as usize,
                    eng_in_dim as usize,
                    use_raw_eng,
                );
                eng_wait.arm(bg);
            }
        }

        let mut cur = vec![0.0f32; e as usize];
        let mut norm = vec![0.0f32; e as usize];
        let mut qa = vec![0.0f32; qr as usize];
        let mut qr_norm = vec![0.0f32; qr as usize];
        let mut q = vec![0.0f32; (nh as usize) * (w_qk as usize)];
        let mut kv = vec![0.0f32; w_qk as usize];
        let mut raw = vec![0.0f32; w_qk as usize];
        let mut comp_kv = vec![0.0f32; 2 * (w_qk as usize)];
        let mut comp_sc = vec![0.0f32; 2 * (w_qk as usize)];
        let mut idx_kv = vec![0.0f32; 2 * (ihd as usize)];
        let mut idx_sc = vec![0.0f32; 2 * (ihd as usize)];
        let mut heads = vec![0.0f32; (nh as usize) * (w_qk as usize)];
        let mut low = vec![0.0f32; 8 * (or as usize)];
        let mut block = vec![0.0f32; e as usize];
        let mut hc_next = vec![0.0f32; s.hc.len()];
        let mut gate = vec![0.0f32; self.cfg.moe_inter as usize];
        let mut up = vec![0.0f32; self.cfg.moe_inter as usize];
        let mut act = vec![0.0f32; self.cfg.moe_inter as usize];
        let mut sh = vec![0.0f32; e as usize];
        let mut sel = vec![0u32; self.cfg.n_expert_used as usize];
        let mut sw = vec![0.0f32; self.cfg.n_expert_used as usize];
        let mut rlog = vec![0.0f32; self.cfg.n_expert as usize];

        let sparse_indexer_on = sparse_indexer_enabled();

        for l in 0..self.cfg.n_layer {
            let w = &self.layers[l as usize];
            let mut hcc = HcControl::default();

            // Engram before block.
            if self.eng_on && self.eng_slot[l as usize] >= 0 && self.dops.engram.is_some() {
                let i = self.eng_slot[l as usize] as u32;
                let sc = sc_eng_guard.as_deref_mut().unwrap();
                if async_eng {
                    eng_wait.sync();
                } else {
                    let eng_t = self.eng_t.as_ref().unwrap();
                    let id_off = (i as usize) * (eng_n_cols as usize);
                    let ids_slice = &sc.eng_ids[id_off..id_off + (eng_n_cols as usize)];
                    if use_raw_eng {
                        let dst_off = (i as usize) * (eng_raw_stride as usize);
                        eng_t.gather_mxfp8(
                            i,
                            ids_slice,
                            &mut sc.eng_raw[dst_off..dst_off + (eng_raw_stride as usize)],
                        );
                    } else {
                        let dst_off = (i as usize) * (eng_in_dim as usize);
                        eng_t.gather(
                            i,
                            ids_slice,
                            &mut sc.eng_rows[dst_off..dst_off + (eng_in_dim as usize)],
                        );
                    }
                }
                let eng_ok = if use_raw_eng {
                    let ptr_raw = if (i as usize) < pin_layer_raw.len()
                        && !pin_layer_raw[i as usize].is_null()
                    {
                        pin_layer_raw[i as usize] as *const u8
                    } else {
                        unsafe {
                            sc.eng_raw
                                .as_ptr()
                                .add((i as usize) * (eng_raw_stride as usize))
                        }
                    };
                    unsafe {
                        self.dops.engram_mxfp8.unwrap()(
                            self.dops.ctx,
                            w.engram_wkv.gpu,
                            self.eng_qk[l as usize],
                            ptr_raw,
                            eng_in_dim,
                            e,
                            hc,
                            self.cfg.rms_eps,
                        )
                    }
                } else {
                    let ptr_rows = unsafe {
                        sc.eng_rows
                            .as_ptr()
                            .add((i as usize) * (eng_in_dim as usize))
                    };
                    unsafe {
                        self.dops.engram.unwrap()(
                            self.dops.ctx,
                            w.engram_wkv.gpu,
                            self.eng_qk[l as usize],
                            ptr_rows,
                            eng_in_dim,
                            e,
                            hc,
                            self.cfg.rms_eps,
                        )
                    }
                };
                if !eng_ok {
                    aff_ui::log::fatal(&format!(
                        "fatal: engram refused at layer {l} — the hidden state lives in VRAM and this write is part of the model\n"
                    ));
                    std::process::abort();
                }
                if async_eng && i + 1 < eng_n_layer {
                    let bg = self.eng_bg.get_or_init(EngramBgWorker::new);
                    let next_si = (i + 1) as usize;
                    let raw_next_ptr = if use_raw_eng {
                        claim_dec_raw_slot(next_si, &mut sc.eng_raw, &mut pin_layer_raw)
                    } else {
                        ptr::null_mut()
                    };
                    launch_engram_layer(
                        bg,
                        Arc::clone(self.eng_t.as_ref().unwrap()),
                        SendConstPtr(sc.eng_ids.as_ptr()),
                        SendPtr(raw_next_ptr),
                        SendPtr(sc.eng_rows.as_mut_ptr()),
                        next_si,
                        eng_n_layer as usize,
                        eng_n_cols as usize,
                        1,
                        eng_raw_stride as usize,
                        eng_in_dim as usize,
                        use_raw_eng,
                    );
                    eng_wait.arm(bg);
                }
            }

            if prof_on {
                pt.record(&mut self.prof.lock().hyper);
            }

            let norm_ready = |norm_buf: &mut [f32]| {
                if dev_hc {
                    if let Some(nc) = self.dops.norm_collect {
                        unsafe { nc(self.dops.ctx, norm_buf.as_mut_ptr(), e) };
                    }
                }
            };

            let st_n_comp = s.layer[l as usize].n_comp;
            let skip_short_seq =
                sparse_indexer_on && indexer_short_seq_skip(pos, self.cfg.index_topk);
            let idx_may_run = !skip_short_seq
                && self.cfg.is_index_source(l)
                && w.idx_wq_b.is_present()
                && self.cfg.index_topk < st_n_comp + 1;
            let host_norm = !dev_hc || idx_may_run;

            if dev_hc {
                let ok = unsafe {
                    self.dops.hc_pre.unwrap()(
                        self.dops.ctx,
                        w.hc_attn_fn.gpu,
                        w.hc_attn_scale_gpu,
                        w.hc_attn_base_gpu,
                        w.attn_norm_gpu,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                        if host_norm {
                            norm.as_mut_ptr()
                        } else {
                            ptr::null_mut()
                        },
                        self.dops.norm_collect.is_some(),
                    )
                };
                if !ok {
                    aff_ui::log::fatal(&format!(
                        "fatal: device hidden state is active but hc_pre refused at layer {l} — `norm` would be stale\n"
                    ));
                    std::process::abort();
                }
            } else {
                if w.hc_attn_fn.is_present() {
                    let nc = (2 * hc + hc * hc) as usize;
                    let fn_sl = unsafe {
                        std::slice::from_raw_parts(
                            w.hc_attn_fn.data as *const u16,
                            w.hc_attn_fn.data_bytes / 2,
                        )
                    };
                    let sc_sl = unsafe { std::slice::from_raw_parts(w.hc_attn_scale, 3) };
                    let bs_sl = unsafe { std::slice::from_raw_parts(w.hc_attn_base, nc) };
                    hcc = hc_control(
                        fn_sl,
                        sc_sl,
                        bs_sl,
                        &s.hc,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                    );
                    hc_reduce(&s.hc, &hcc.pre, e, hc, &mut cur);
                } else {
                    cur.copy_from_slice(&s.hc[..e as usize]);
                }
                let attn_norm_sl = unsafe { std::slice::from_raw_parts(w.attn_norm, e as usize) };
                rms_norm(&cur, Some(attn_norm_sl), self.cfg.rms_eps, &mut norm);
            }

            let rd = rope_derive(&w.rope, rot);
            let mut q_fused = false;
            let mut kv_fused = false;
            let want_qrnorm = idx_may_run;
            let has_idx = if self.cfg.v41 {
                self.cfg.is_kv_source(l) && w.idx_wk.is_present() && !w.idx_k_norm.is_null()
            } else {
                w.ratio == 4
                    && w.idx_comp_wkv.is_present()
                    && w.idx_comp_wgate.is_present()
                    && w.idx_proj.is_present()
            };
            let dev_comp = self.dops.compress_one.is_some()
                && self.dops.indexer_one.is_some()
                && w.ratio != 0
                && w.comp_wkv.is_present()
                && (w.comp_wgate.is_present() || self.cfg.v41)
                && dev_hc
                && self.cfg.is_kv_source(l);
            let dev_index = want_qrnorm
                && st_n_comp != 0
                && dev_hc
                && self.dops.indexer_one.is_some()
                && (self.cfg.v41 || (dev_comp && has_idx));
            if let Some(want_qrn) = self.dops.want_qrn_dev {
                unsafe { want_qrn(self.dops.ctx, dev_index) };
            }

            let cw = (if w.ratio == 4 { 2u32 } else { 1u32 }) * w_qk;
            let iw = 2 * ihd;
            let mut ch = [0i32; 4];
            let mut crows = [0u64; 4];
            let mut cy = [ptr::null_mut::<f32>(); 4];
            let mut cn = 0u32;
            if !dev_comp && w.ratio != 0 && w.comp_wkv.is_present() {
                ch[cn as usize] = w.comp_wkv.gpu;
                crows[cn as usize] = cw as u64;
                cy[cn as usize] = comp_kv.as_mut_ptr();
                cn += 1;
                ch[cn as usize] = w.comp_wgate.gpu;
                crows[cn as usize] = cw as u64;
                cy[cn as usize] = comp_sc.as_mut_ptr();
                cn += 1;
                if w.ratio == 4 && w.idx_comp_wkv.is_present() {
                    ch[cn as usize] = w.idx_comp_wkv.gpu;
                    crows[cn as usize] = iw as u64;
                    cy[cn as usize] = idx_kv.as_mut_ptr();
                    cn += 1;
                    ch[cn as usize] = w.idx_comp_wgate.gpu;
                    crows[cn as usize] = iw as u64;
                    cy[cn as usize] = idx_sc.as_mut_ptr();
                    cn += 1;
                }
            }

            let pre_cn = if dev_comp { 0 } else { cn };
            let mut pre_fused = false;
            if dev_hc
                && w.wq_a.is_present()
                && w.wq_b.is_present()
                && w.wkv.is_present()
                && self.dops.attn_q.is_some()
                && self.dops.attn_kv.is_some()
            {
                if let Some(attn_pre) = self.dops.attn_pre {
                    pre_fused = unsafe {
                        attn_pre(
                            self.dops.ctx,
                            w.wq_a.gpu,
                            w.wkv.gpu,
                            qr as u64,
                            w_qk,
                            ch.as_ptr(),
                            crows.as_ptr(),
                            e as u64,
                            pre_cn,
                            cy.as_ptr(),
                        )
                    };
                }
            }

            if w.wq_a.is_present() && w.wq_b.is_present() {
                if let Some(attn_q) = self.dops.attn_q {
                    q_fused = unsafe {
                        attn_q(
                            self.dops.ctx,
                            w.wq_a.gpu,
                            w.wq_b.gpu,
                            w.q_norm_gpu,
                            if dev_hc { ptr::null() } else { norm.as_ptr() },
                            e as u64,
                            qr as u64,
                            nh,
                            w_qk,
                            rot,
                            pos,
                            rd,
                            self.cfg.rms_eps,
                            q.as_mut_ptr(),
                            if want_qrnorm && !dev_index {
                                qr_norm.as_mut_ptr()
                            } else {
                                ptr::null_mut()
                            },
                        )
                    };
                }
            }

            let kv_on_device = self.dops.kv_commit.is_some() && self.dops.attend.is_some();
            if w.wkv.is_present() {
                if let Some(attn_kv) = self.dops.attn_kv {
                    kv_fused = unsafe {
                        attn_kv(
                            self.dops.ctx,
                            w.wkv.gpu,
                            w.kv_norm_gpu,
                            if dev_hc { ptr::null() } else { norm.as_ptr() },
                            e as u64,
                            w_qk,
                            rot,
                            pos,
                            rd,
                            self.cfg.rms_eps,
                            if kv_on_device {
                                ptr::null_mut()
                            } else {
                                kv.as_mut_ptr()
                            },
                        )
                    };
                }
            }

            if !q_fused && w.wq_a.is_present() && w.wq_b.is_present() {
                norm_ready(&mut norm);
                self.dense_mv(&w.wq_a, &norm, qr as u64, e as u64, &mut qa);
                let qn_sl = unsafe { std::slice::from_raw_parts(w.q_norm, qr as usize) };
                rms_norm(&qa, Some(qn_sl), self.cfg.rms_eps, &mut qr_norm);
                self.dense_mv(
                    &w.wq_b,
                    &qr_norm,
                    (nh as u64) * (w_qk as u64),
                    qr as u64,
                    &mut q,
                );
                if !self.cfg.v41 {
                    head_rms_norm_inplace(&mut q, nh, w_qk, self.cfg.rms_eps);
                }
            }
            if !kv_fused && w.wkv.is_present() {
                norm_ready(&mut norm);
                self.dense_mv(&w.wkv, &norm, w_qk as u64, e as u64, &mut raw);
                let kvn_sl = unsafe { std::slice::from_raw_parts(w.kv_norm, w_qk as usize) };
                rms_norm(&raw, Some(kvn_sl), self.cfg.rms_eps, &mut kv);
            }
            if !q_fused {
                rope_tail(&mut q, nh, w_qk, rot, pos, &w.rope, false);
            }
            if !kv_fused {
                rope_tail(&mut kv, 1, w_qk, rot, pos, &w.rope, false);
            }
            if !(kv_fused && kv_on_device) {
                aff_ui::log::fatal(&format!(
                    "fatal: layer {l} did not commit its latent to the device KV cache (fused={} on_device={})\n",
                    kv_fused as i32, kv_on_device as i32
                ));
                std::process::abort();
            }
            unsafe {
                self.dops.kv_commit.unwrap()(self.dops.ctx, l, pos, w_qk, rot);
            }
            {
                let st = &mut s.layer[l as usize];
                st.raw_head = (st.raw_head + 1) % self.cfg.sliding;
                if st.n_raw < self.cfg.sliding {
                    st.n_raw += 1;
                }
            }

            if prof_on {
                pt.record(&mut self.prof.lock().attn_proj);
            }

            let mut comp_fused = false;
            if pre_fused {
                if let Some(cc) = self.dops.comp_collect {
                    comp_fused = unsafe { cc(self.dops.ctx) } && pre_cn > 0;
                }
            }
            if !comp_fused && cn != 0 {
                if let Some(mv_multi) = self.dops.mv_multi {
                    comp_fused = unsafe {
                        mv_multi(
                            self.dops.ctx,
                            ch.as_ptr(),
                            crows.as_ptr(),
                            e as u64,
                            cn,
                            if dev_hc { ptr::null() } else { norm.as_ptr() },
                            cy.as_ptr(),
                        )
                    };
                }
            }
            if !host_norm
                && (!q_fused
                    || !kv_fused
                    || (!dev_comp && w.ratio != 0 && w.comp_wkv.is_present() && !comp_fused))
            {
                aff_ui::log::fatal(&format!(
                    "fatal: layer {l} fell back to a host matvec while `norm` lives only in VRAM (q={} kv={} comp={})\n",
                    q_fused as i32, kv_fused as i32, comp_fused as i32
                ));
                std::process::abort();
            }

            if dev_comp {
                let st_comp_rows = s.layer[l as usize].comp_rows;
                let st_n_comp_cur = s.layer[l as usize].n_comp;
                let st_n_idx_cur = s.layer[l as usize].n_idx_comp;
                let n_out = if (pos + 1).is_multiple_of(w.ratio)
                    && (st_n_comp_cur as u64) + 1 <= st_comp_rows
                {
                    1u32
                } else {
                    0u32
                };
                let mut ca = CompressArgs {
                    layer: l,
                    n: 1,
                    pos0: pos,
                    ratio: w.ratio,
                    n_out,
                    h_kv: w.comp_wkv.gpu,
                    h_sc: w.comp_wgate.gpu,
                    ape: w.comp_ape,
                    norm: w.comp_norm,
                    iape: w.idx_comp_ape,
                    inorm: w.idx_comp_norm,
                    width: w_qk,
                    idx_dim: ihd,
                    n_embd: e,
                    n_rot: K_COMPRESSOR_ROT,
                    rope: rope_derive(&w.rope, K_COMPRESSOR_ROT),
                    slot0: st_n_comp_cur,
                    idx_slot0: st_n_idx_cur,
                    iscale: 1.0 / ((ihd * inh) as f32).sqrt(),
                    eps: self.cfg.rms_eps,
                    ..CompressArgs::default()
                };
                if has_idx && self.cfg.v41 {
                    ca.h_idx_wk = w.idx_wk.gpu;
                    ca.idx_k_norm = w.idx_k_norm;
                } else if has_idx {
                    ca.h_ikv = w.idx_comp_wkv.gpu;
                    ca.h_isc = w.idx_comp_wgate.gpu;
                    ca.h_iproj = w.idx_proj.gpu;
                    ca.idx_heads = inh;
                }
                if !unsafe { self.dops.compress_one.unwrap()(self.dops.ctx, &ca) } {
                    aff_ui::log::fatal(&format!(
                        "fatal: layer {l} could not run the device compressor, and the host copy of its pooling window has not been updated since prefill\n"
                    ));
                    std::process::abort();
                }
                s.layer[l as usize].n_comp += n_out;
                if has_idx {
                    s.layer[l as usize].n_idx_comp += n_out;
                }
                let new_comp = s.layer[l as usize].n_comp;
                let new_idx_comp = s.layer[l as usize].n_idx_comp;
                let mut c = l + 1;
                while c < self.cfg.n_layer && self.kv_owner[c as usize] == l {
                    s.layer[c as usize].n_comp = new_comp;
                    s.layer[c as usize].n_idx_comp = new_idx_comp;
                    c += 1;
                }
            }

            if prof_on {
                pt.record(&mut self.prof.lock().compressor);
            }

            let cur_n_comp = s.layer[l as usize].n_comp;
            let cur_n_idx_comp = s.layer[l as usize].n_idx_comp;
            let run_idx = idx_may_run
                && cur_n_comp != 0
                && self.cfg.index_topk < cur_n_comp
                && (self.cfg.v41 || (dev_comp && has_idx));
            if run_idx {
                let mut ia = IndexArgs {
                    layer: l,
                    n: 1,
                    h_wq_b: w.idx_wq_b.gpu,
                    qr: qr as u64,
                    n_head: inh,
                    dim: ihd,
                    n_keys: cur_n_idx_comp.min(cur_n_comp),
                    n_mask: cur_n_comp,
                    topk: self.cfg.index_topk,
                    pos0: pos,
                    n_rot: rot,
                    rope: rope_derive(&w.rope, rot),
                    ..IndexArgs::default()
                };
                if self.cfg.v41 {
                    ia.h_proj = w.idx_proj.gpu;
                    ia.n_embd = e as u64;
                    ia.scale = 1.0 / ((ihd * inh) as f32).sqrt();
                    ia.hadamard = false;
                    ia.cand_source = self.cfg.candidate_source_layer;
                    ia.cand_topk_blocks = self.cfg.candidate_topk_blocks;
                    ia.cand_block = self.cfg.candidate_block;
                }
                if !unsafe { self.dops.indexer_one.unwrap()(self.dops.ctx, &ia) } {
                    return;
                }
            }

            if prof_on {
                pt.record(&mut self.prof.lock().indexer);
            }

            let kq = 1.0 / (w_qk as f32).sqrt();
            let mut attn_done = false;
            let tail_fused = self.dops.attn_out.is_some()
                && self.dops.fused_ok.is_some_and(|f| unsafe { f(self.dops.ctx) })
                && w.wo_a.is_present()
                && w.wo_b.is_present()
                && w.wo_a.gpu >= 0
                && w.wo_b.gpu >= 0;
            if !w.attn_sinks.is_null() {
                if let Some(attend) = self.dops.attend {
                    attn_done = unsafe {
                        attend(
                            self.dops.ctx,
                            l,
                            if q_fused { ptr::null() } else { q.as_ptr() },
                            ptr::null(),
                            pos,
                            cur_n_comp,
                            kq,
                            if tail_fused {
                                ptr::null_mut()
                            } else {
                                heads.as_mut_ptr()
                            },
                        )
                    };
                }
                if !attn_done {
                    aff_ui::log::fatal(&format!(
                        "fatal: attention did not run on layer {l} — the keys live only in VRAM\n"
                    ));
                    std::process::abort();
                }
            }

            if prof_on {
                pt.record(&mut self.prof.lock().attention);
            }

            block.fill(0.0);
            let mut out_done = false;
            if attn_done && tail_fused {
                out_done = unsafe {
                    self.dops.attn_out.unwrap()(
                        self.dops.ctx,
                        w.wo_a.gpu,
                        w.wo_b.gpu,
                        nh,
                        w_qk,
                        rot,
                        pos,
                        rope_derive(&w.rope, rot),
                        8,
                        or as u64,
                        e as u64,
                        if dev_hc {
                            ptr::null_mut()
                        } else {
                            block.as_mut_ptr()
                        },
                    )
                };
            }
            if !out_done {
                rope_tail(&mut heads, nh, w_qk, rot, pos, &w.rope, true);
                if w.wo_a.is_present() && w.wo_b.is_present() {
                    self.dense_mvg(
                        &w.wo_a,
                        &heads,
                        8,
                        ((nh / 8) as u64) * (w_qk as u64),
                        or as u64,
                        &mut low,
                    );
                    self.dense_mv(&w.wo_b, &low, e as u64, 8 * (or as u64), &mut block);
                }
            }

            if dev_hc && out_done {
                if let Some(br) = self.dops.block_reduce {
                    unsafe { br(self.dops.ctx, e) };
                }
                unsafe {
                    self.dops.hc_post.unwrap()(self.dops.ctx, w.hc_attn_fn.is_present(), e, hc);
                }
            } else if w.hc_attn_fn.is_present() {
                hc_expand(&mut hc_next, &block, &s.hc, &hcc.post, &hcc.comb, e, hc);
                std::mem::swap(&mut s.hc, &mut hc_next);
            } else {
                for d in 0..e as usize {
                    s.hc[d] += block[d];
                }
            }

            if prof_on {
                pt.record(&mut self.prof.lock().attn_out);
            }

            // FFN sublayer.
            let host_norm_ffn = !dev_hc || self.res.is_none() || self.cfg.uses_hash_routing(l);
            if dev_hc {
                let ok = unsafe {
                    self.dops.hc_pre.unwrap()(
                        self.dops.ctx,
                        w.hc_ffn_fn.gpu,
                        w.hc_ffn_scale_gpu,
                        w.hc_ffn_base_gpu,
                        w.ffn_norm_gpu,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                        if host_norm_ffn {
                            norm.as_mut_ptr()
                        } else {
                            ptr::null_mut()
                        },
                        self.dops.norm_collect.is_some(),
                    )
                };
                if !ok {
                    aff_ui::log::fatal(&format!(
                        "fatal: device hidden state is active but hc_pre refused at layer {l} — `norm` would be stale\n"
                    ));
                    std::process::abort();
                }
            } else {
                if w.hc_ffn_fn.is_present() {
                    let nc = (2 * hc + hc * hc) as usize;
                    let fn_sl = unsafe {
                        std::slice::from_raw_parts(
                            w.hc_ffn_fn.data as *const u16,
                            w.hc_ffn_fn.data_bytes / 2,
                        )
                    };
                    let sc_sl = unsafe { std::slice::from_raw_parts(w.hc_ffn_scale, 3) };
                    let bs_sl = unsafe { std::slice::from_raw_parts(w.hc_ffn_base, nc) };
                    hcc = hc_control(
                        fn_sl,
                        sc_sl,
                        bs_sl,
                        &s.hc,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                    );
                    hc_reduce(&s.hc, &hcc.pre, e, hc, &mut cur);
                    if self.cfg.v41 && l + 1 == self.cfg.n_layer {
                        s.last_ffn_pre = hcc.pre;
                        s.last_ffn_pre_valid = true;
                    }
                } else {
                    cur.copy_from_slice(&s.hc[..e as usize]);
                }
                let ffn_norm_sl = unsafe { std::slice::from_raw_parts(w.ffn_norm, e as usize) };
                rms_norm(&cur, Some(ffn_norm_sl), self.cfg.rms_eps, &mut norm);
            }

            let mut n_sel = 0u32;
            if self.cfg.uses_hash_routing(l) && !w.hash_table.is_empty() {
                let row_off = (token_id as usize) * (self.cfg.n_expert_used as usize);
                for k in 0..self.cfg.n_expert_used as usize {
                    sel[k] = w.hash_table[row_off + k] as u32;
                    sw[k] = 1.0;
                }
                n_sel = self.cfg.n_expert_used;
                self.force_resident(l, None, &mut sel, &mut sw, &mut n_sel);
                if !w.router_w.is_null() {
                    norm_ready(&mut norm);
                    let mut sum = 0.0f32;
                    for k in 0..n_sel as usize {
                        let rw = unsafe {
                            std::slice::from_raw_parts(
                                w.router_w.add((sel[k] as usize) * (e as usize)),
                                e as usize,
                            )
                        };
                        let mut acc = 0.0f32;
                        for d in 0..e as usize {
                            acc += bf16_to_float(rw[d]) * norm[d];
                        }
                        sw[k] = sqrtsoftplus(acc);
                        sum += sw[k];
                    }
                    if sum < 6.103515625e-5 {
                        sum = 6.103515625e-5;
                    }
                    if self.cfg.norm_topk_prob {
                        for k in 0..n_sel as usize {
                            sw[k] /= sum;
                        }
                    }
                    for k in 0..n_sel as usize {
                        sw[k] *= self.cfg.routed_scaling;
                    }
                }
            } else if !w.router_w.is_null() {
                let gpu = self.dops.router.is_some_and(|rf| {
                    w.router_gpu >= 0
                        && unsafe {
                            rf(
                                self.dops.ctx,
                                w.router_gpu,
                                if dev_hc { ptr::null() } else { norm.as_ptr() },
                                self.cfg.n_expert,
                                e as u64,
                                rlog.as_mut_ptr(),
                            )
                        }
                });
                if !gpu {
                    norm_ready(&mut norm);
                    let rw_ptr = w.router_w as usize;
                    let eu = e as usize;
                    rlog.par_iter_mut().enumerate().for_each(|(exp_i, out_v)| {
                        let rw = unsafe {
                            std::slice::from_raw_parts((rw_ptr as *const u16).add(exp_i * eu), eu)
                        };
                        let mut acc = 0.0f32;
                        for d in 0..eu {
                            acc += bf16_to_float(rw[d]) * norm[d];
                        }
                        *out_v = acc;
                    });
                }
                let bias_opt = if w.router_b.is_null() {
                    None
                } else {
                    Some(unsafe { std::slice::from_raw_parts(w.router_b, self.cfg.n_expert as usize) })
                };
                if let Ok(ro) = route_topk(
                    &rlog,
                    bias_opt,
                    self.cfg.n_expert,
                    self.cfg.n_expert_used,
                    self.cfg.norm_topk_prob,
                    self.cfg.routed_scaling,
                ) {
                    n_sel = ro.n;
                    for k in 0..n_sel as usize {
                        sel[k] = ro.expert[k];
                        sw[k] = ro.weight[k];
                    }
                    self.force_resident(l, Some(&rlog), &mut sel, &mut sw, &mut n_sel);
                }
            }

            let mut host_wants_norm = !dev_hc || self.res.is_none();
            if !host_wants_norm {
                if let Some(res_fn) = self.res {
                    for k in 0..n_sel as usize {
                        if !unsafe { res_fn(self.res_ctx, l, sel[k]) } {
                            host_wants_norm = true;
                            break;
                        }
                    }
                }
            }
            if host_wants_norm {
                norm_ready(&mut norm);
            }

            if prof_on {
                pt.record(&mut self.prof.lock().router);
            }

            block.fill(0.0);

            let mut shexp_fused = false;
            let mut shexp_deferred = false;
            if w.shexp_gate.is_present()
                && self.dops.shexp.is_some()
                && self.dops.shexp_collect.is_some()
            {
                shexp_fused = unsafe {
                    self.dops.shexp.unwrap()(
                        self.dops.ctx,
                        w.shexp_gate.gpu,
                        w.shexp_up.gpu,
                        w.shexp_down.gpu,
                        if dev_hc { ptr::null() } else { norm.as_ptr() },
                        e as u64,
                        self.cfg.moe_inter as u64,
                        self.cfg.swiglu_limit,
                        if dev_hc {
                            ptr::null_mut()
                        } else {
                            sh.as_mut_ptr()
                        },
                        true,
                    )
                };
                shexp_deferred = shexp_fused;
            }

            let n_routed = if routed_experts { n_sel } else { 0 };
            for k in 0..n_routed as usize {
                let exp = sel[k];
                let mg = fetch.map_or_else(|| self.expert_view(l, exp, 0), |f| f(l, exp, 0));
                let mu = fetch.map_or_else(|| self.expert_view(l, exp, 1), |f| f(l, exp, 1));
                let md = fetch.map_or_else(|| self.expert_view(l, exp, 2), |f| f(l, exp, 2));
                gate.fill(0.0);
                up.fill(0.0);
                expert_gemv_scaled_mt(&mg, &self.cb, &norm, 1.0, &mut gate);
                expert_gemv_scaled_mt(&mu, &self.cb, &norm, 1.0, &mut up);
                swiglu(&gate, &up, self.cfg.swiglu_limit, &mut act);
                expert_gemv_scaled_mt(&md, &self.cb, &act, sw[k], &mut block);
            }

            if prof_on {
                pt.record(&mut self.prof.lock().ffn_routed);
            }

            if w.shexp_gate.is_present() {
                if shexp_deferred {
                    unsafe {
                        self.dops.shexp_collect.unwrap()(
                            self.dops.ctx,
                            if dev_hc {
                                ptr::null_mut()
                            } else {
                                sh.as_mut_ptr()
                            },
                            e as u64,
                        );
                    }
                } else {
                    shexp_fused = self.dops.shexp.is_some_and(|sf| unsafe {
                        sf(
                            self.dops.ctx,
                            w.shexp_gate.gpu,
                            w.shexp_up.gpu,
                            w.shexp_down.gpu,
                            if dev_hc { ptr::null() } else { norm.as_ptr() },
                            e as u64,
                            self.cfg.moe_inter as u64,
                            self.cfg.swiglu_limit,
                            if dev_hc {
                                ptr::null_mut()
                            } else {
                                sh.as_mut_ptr()
                            },
                            false,
                        )
                    });
                    if !shexp_fused {
                        norm_ready(&mut norm);
                        self.dense_mv(
                            &w.shexp_gate,
                            &norm,
                            self.cfg.moe_inter as u64,
                            e as u64,
                            &mut gate,
                        );
                        self.dense_mv(
                            &w.shexp_up,
                            &norm,
                            self.cfg.moe_inter as u64,
                            e as u64,
                            &mut up,
                        );
                        swiglu(&gate, &up, self.cfg.swiglu_limit, &mut act);
                        self.dense_mv(
                            &w.shexp_down,
                            &act,
                            e as u64,
                            self.cfg.moe_inter as u64,
                            &mut sh,
                        );
                    }
                }
                if !(dev_hc && shexp_fused) {
                    for d in 0..e as usize {
                        block[d] += sh[d];
                    }
                }
            }
            if dev_hc {
                if let Some(ba) = self.dops.block_add {
                    unsafe { ba(self.dops.ctx, block.as_ptr(), e) };
                }
            }
            if prof_on {
                pt.record(&mut self.prof.lock().ffn_dense);
            }

            if dev_hc {
                if let Some(br) = self.dops.block_reduce {
                    unsafe { br(self.dops.ctx, e) };
                }
                unsafe {
                    self.dops.hc_post.unwrap()(self.dops.ctx, w.hc_ffn_fn.is_present(), e, hc);
                }
            } else if w.hc_ffn_fn.is_present() {
                hc_expand(&mut hc_next, &block, &s.hc, &hcc.post, &hcc.comb, e, hc);
                std::mem::swap(&mut s.hc, &mut hc_next);
            } else {
                for d in 0..e as usize {
                    s.hc[d] += block[d];
                }
            }
            if prof_on {
                pt.record(&mut self.prof.lock().hyper);
            }
        }

        drop(eng_wait);
        drop(sc_eng_guard);

        s.pos += 1;

        if dev_hc {
            if let Some(hc_read) = self.dops.hc_read {
                unsafe { hc_read(self.dops.ctx, s.hc.as_mut_ptr(), e, hc) };
            }
        }

        let mut embd = vec![0.0f32; e as usize];
        if self.cfg.v41 {
            if !s.last_ffn_pre_valid {
                aff_ui::log::fatal(
                    "fatal: v4.1 head has no lane mix — the last layer's FFN did not run on the host path. The device epilogue is not ported yet.\n",
                );
                std::process::abort();
            }
            hc_reduce(&s.hc, &s.last_ffn_pre, e, hc, &mut embd);
        } else if self.hc_head_fn.is_present()
            && !self.hc_head_scale.is_null()
            && !self.hc_head_base.is_null()
        {
            let mut flat = vec![0.0f32; (hc as usize) * (e as usize)];
            let mut pre = vec![0.0f32; hc as usize];
            rms_norm_noweight(&s.hc, self.cfg.rms_eps, &mut flat);
            let fn_sl = unsafe {
                std::slice::from_raw_parts(
                    self.hc_head_fn.data as *const u16,
                    self.hc_head_fn.data_bytes / 2,
                )
            };
            matvec_bf16(fn_sl, &flat, hc as u64, (hc as u64) * (e as u64), &mut pre);
            let sc0 = unsafe { *self.hc_head_scale };
            let bs = unsafe { std::slice::from_raw_parts(self.hc_head_base, hc as usize) };
            for i in 0..hc as usize {
                pre[i] = sigmoid_f32(pre[i] * sc0 + bs[i]) + self.cfg.hc_eps;
            }
            hc_reduce(&s.hc, &pre, e, hc, &mut embd);
        } else {
            embd.copy_from_slice(&s.hc[..e as usize]);
        }

        let out_norm_sl = unsafe { std::slice::from_raw_parts(self.out_norm, e as usize) };
        rms_norm(&embd, Some(out_norm_sl), self.cfg.rms_eps, &mut norm);

        logits.clear();
        logits.resize(self.cfg.vocab as usize, 0.0);
        if self.head.is_present() {
            self.dense_mv(&self.head, &norm, self.cfg.vocab as u64, e as u64, logits);
        }
        if prof_on {
            let mut p = self.prof.lock();
            pt.record(&mut p.head);
            p.tokens += 1;
        }
    }
}
