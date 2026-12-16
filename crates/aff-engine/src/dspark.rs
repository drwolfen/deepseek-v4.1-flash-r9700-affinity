//! DSpark speculative drafter runtime (`dspark_seed` and `dspark_draft`).

use crate::model::{
    begin_bf16_enabled, ensure_vec_len, env_bool_default_off, env_bool_default_on, profiling,
    Model, PhaseTimer, SeqState,
};
use aff_core::{rope_derive, K_SPEC_TOK};
use aff_quant::bf16_dequant;
use std::ptr;
use std::sync::OnceLock;

fn slot_debug_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AFF_SLOT_DEBUG").is_some())
}

fn draft_noise_cache_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_DRAFT_NOISE_CACHE"))
}

fn dspark_preload_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_off("AFF_DSPARK_PRELOAD"))
}

fn dspark_q_e4m3_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        env_bool_default_on("AFF_DSPARK_Q_E4M3") && env_bool_default_on("AFF_DRAFT_FLASH")
    })
}

fn dspark_hip_graph_v2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_DSPARK_HIP_GRAPH_V2"))
}

fn draft_conf_stop_enabled_str(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim) else {
        return false;
    };
    if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
    {
        return false;
    }
    if let Ok(v) = s.parse::<f32>() {
        return v > 0.0;
    }
    true
}

fn draft_conf_stop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let val = std::env::var("AFF_DRAFT_CONF_STOP").ok();
        draft_conf_stop_enabled_str(val.as_deref())
    })
}

impl Model {
    pub fn dspark_seed(&self, n: u32, pos0: u32) -> bool {
        let d = &self.dspark;
        if !d.ready() || n == 0 {
            return false;
        }
        let (Some(draft_proj), Some(draft_kv)) = (self.bops.draft_proj, self.bops.draft_kv) else {
            return false;
        };
        let e = self.cfg.n_embd;
        let w_qk = self.cfg.attn().qk_width();
        let rot = self.cfg.rope_dim;
        let nt = self.cfg.dspark_taps.len() as u32;
        let ns = d.stage.len() as u32;
        let prof_on = profiling();
        let mut pt = PhaseTimer::begin(prof_on);

        let mut step = 128u32;
        let mut o = 0u32;
        while o < n {
            let nn = step.min(n - o);
            if !unsafe {
                draft_proj(
                    self.bops.ctx,
                    d.main_proj.gpu,
                    d.main_norm_gpu,
                    e as u64,
                    (e as u64) * (nt as u64),
                    nn,
                    o,
                    self.cfg.rms_eps,
                )
            } {
                if nn > K_SPEC_TOK {
                    step = K_SPEC_TOK;
                    continue;
                }
                return false;
            }
            let mut kv_ok = true;
            for st in 0..ns {
                let w = &d.stage[st as usize];
                if !unsafe {
                    draft_kv(
                        self.bops.ctx,
                        self.cfg.n_layer + st,
                        w.wkv.gpu,
                        w.kv_norm_gpu,
                        nn,
                        pos0 + o,
                        e as u64,
                        w_qk,
                        rot,
                        rope_derive(&w.rope, rot),
                        self.cfg.rms_eps,
                    )
                } {
                    kv_ok = false;
                    break;
                }
            }
            if !kv_ok {
                if nn > K_SPEC_TOK {
                    step = K_SPEC_TOK;
                    continue;
                }
                return false;
            }
            o += nn;
        }
        if prof_on {
            pt.record(&mut self.prof.lock().draft_kv);
        }
        true
    }

    pub fn dspark_draft(&self, first_id: u32, s: &SeqState, out: &mut [u32]) -> bool {
        let d = &self.dspark;
        if !d.ready() || self.embed.is_null() {
            return false;
        }
        if self.bops.begin.is_none()
            || self.bops.draft_attend.is_none()
            || self.bops.draft_head.is_none()
            || self.bops.draft_collapse.is_none()
            || self.drops.ffn_batch.is_none()
        {
            return false;
        }
        let e = self.cfg.n_embd;
        let nh = self.cfg.n_head;
        let hc = self.cfg.hc_mult;
        let w_qk = self.cfg.attn().qk_width();
        let rot = self.cfg.rope_dim;
        let qr = self.cfg.q_lora_rank;
        let or = self.cfg.o_lora_rank;
        let ne = if self.cfg.dspark_n_expert != 0 {
            self.cfg.dspark_n_expert
        } else {
            self.cfg.n_expert
        };
        let ks = if self.cfg.dspark_n_expert_used != 0 {
            self.cfg.dspark_n_expert_used
        } else {
            self.cfg.n_expert_used
        };
        let ns = d.stage.len() as u32;
        let b_sz = self.cfg.dspark_block;
        let p_pos = s.pos;
        if p_pos == 0 || b_sz == 0 || out.len() < b_sz as usize {
            return false;
        }
        let prof_on = profiling();
        let mut pt = PhaseTimer::begin(prof_on);

        let slot_debug = slot_debug_enabled();
        let src_emb = if !self.embed_uva.is_null() {
            self.embed_uva
        } else {
            self.embed
        };

        let mut sc = self.scratch.lock();
        if draft_noise_cache_enabled()
            && self.bops.begin_draft_bf16.is_some()
            && begin_bf16_enabled()
            && !slot_debug
        {
            let ok = unsafe {
                self.bops.begin_draft_bf16.unwrap()(
                    self.bops.ctx,
                    b_sz,
                    p_pos,
                    src_emb.add((first_id as usize) * (e as usize)),
                    src_emb.add((self.cfg.dspark_noise_token as usize) * (e as usize)),
                    self.cfg.dspark_noise_token,
                    e,
                    hc,
                )
            };
            if !ok {
                return false;
            }
        } else if self.bops.begin_bf16.is_some() && begin_bf16_enabled() {
            let need = (b_sz as usize) * (e as usize);
            if sc.dspark_emb_bf16.len() != need {
                sc.dspark_emb_bf16.resize(need, 0);
                let noise = unsafe {
                    std::slice::from_raw_parts(
                        src_emb.add((self.cfg.dspark_noise_token as usize) * (e as usize)),
                        e as usize,
                    )
                };
                for b in 1..b_sz as usize {
                    sc.dspark_emb_bf16[b * (e as usize)..(b + 1) * (e as usize)]
                        .copy_from_slice(noise);
                }
            }
            let first = unsafe {
                std::slice::from_raw_parts(
                    src_emb.add((first_id as usize) * (e as usize)),
                    e as usize,
                )
            };
            sc.dspark_emb_bf16[..e as usize].copy_from_slice(first);
            if slot_debug {
                let mut v = 1469598103934665603u64;
                for &w16 in &sc.dspark_emb_bf16[..e as usize] {
                    let bits = (w16 as u32) << 16;
                    v ^= bits as u64;
                    v = v.wrapping_mul(1099511628211u64);
                }
                aff_ui::log::err(&format!(
                    "slot-hash dspark_emb row0 first_id={first_id} P={p_pos} hash={v:016x}\n"
                ));
            }
            if !unsafe {
                self.bops.begin_bf16.unwrap()(
                    self.bops.ctx,
                    b_sz,
                    p_pos,
                    sc.dspark_emb_bf16.as_ptr(),
                    e,
                    hc,
                )
            } {
                return false;
            }
        } else {
            let need = (b_sz as usize) * (e as usize);
            if sc.dspark_emb.len() != need {
                sc.dspark_emb.clear();
                sc.dspark_emb.resize(need, 0.0);
                let noise = unsafe {
                    std::slice::from_raw_parts(
                        src_emb.add((self.cfg.dspark_noise_token as usize) * (e as usize)),
                        e as usize,
                    )
                };
                for b in 1..b_sz as usize {
                    bf16_dequant(
                        noise,
                        &mut sc.dspark_emb[b * (e as usize)..(b + 1) * (e as usize)],
                    );
                }
            }
            let first = unsafe {
                std::slice::from_raw_parts(
                    src_emb.add((first_id as usize) * (e as usize)),
                    e as usize,
                )
            };
            bf16_dequant(first, &mut sc.dspark_emb[..e as usize]);
            if slot_debug {
                let mut v = 1469598103934665603u64;
                for &fv in &sc.dspark_emb[..e as usize] {
                    v ^= fv.to_bits() as u64;
                    v = v.wrapping_mul(1099511628211u64);
                }
                aff_ui::log::err(&format!(
                    "slot-hash dspark_emb row0 first_id={first_id} P={p_pos} hash={v:016x}\n"
                ));
            }
            if !unsafe {
                self.bops.begin.unwrap()(
                    self.bops.ctx,
                    b_sz,
                    p_pos,
                    sc.dspark_emb.as_ptr(),
                    e,
                    hc,
                )
            } {
                return false;
            }
        }
        if prof_on {
            pt.record(&mut self.prof.lock().draft_seed);
        }

        let hist = self.cfg.sliding.min(p_pos);
        let win_lo = p_pos - hist;
        let kq = 1.0 / (w_qk as f32).sqrt();

        let bks = (b_sz as usize) * (ks as usize);
        ensure_vec_len(&mut sc.draft_selb, bks);
        ensure_vec_len(&mut sc.draft_nselb, b_sz as usize);
        ensure_vec_len(&mut sc.draft_swb, bks);
        ensure_vec_len(&mut sc.draft_handled, bks);

        let allow_q_e4m3 = dspark_q_e4m3_enabled();
        let full_stage_v2 = dspark_hip_graph_v2_enabled()
            && self.cfg.sliding > 0
            && p_pos >= self.cfg.sliding;

        for st in 0..ns {
            let w = &d.stage[st as usize];
            let layer = self.cfg.n_layer + st;
            let rd = rope_derive(&w.rope, rot);

            let run_stage_attn = |pt: &mut PhaseTimer| -> bool {
                if !unsafe {
                    self.bops.hc_pre.unwrap()(
                        self.bops.ctx,
                        w.hc_attn_fn.gpu,
                        w.hc_attn_scale_gpu,
                        w.hc_attn_base_gpu,
                        w.attn_norm_gpu,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                        ptr::null_mut(),
                    )
                } {
                    return false;
                }
                if !unsafe {
                    self.bops.attn_qkv.unwrap()(
                        self.bops.ctx,
                        w.wq_a.gpu,
                        w.wq_b.gpu,
                        w.q_norm_gpu,
                        w.wkv.gpu,
                        w.kv_norm_gpu,
                        e as u64,
                        qr as u64,
                        nh,
                        w_qk,
                        rot,
                        rd,
                        self.cfg.rms_eps,
                        ptr::null_mut(),
                        allow_q_e4m3,
                    )
                } {
                    return false;
                }
                if !unsafe {
                    self.bops.kv_commit.unwrap()(self.bops.ctx, layer, 0, b_sz, p_pos, w_qk, rot)
                } {
                    return false;
                }
                if !unsafe {
                    self.bops.draft_attend.unwrap()(self.bops.ctx, layer, b_sz, p_pos, win_lo, kq)
                } {
                    return false;
                }
                if !unsafe {
                    self.bops.attn_out.unwrap()(
                        self.bops.ctx,
                        w.wo_a.gpu,
                        w.wo_b.gpu,
                        nh,
                        w_qk,
                        rot,
                        rd,
                        8,
                        or as u64,
                        e as u64,
                    )
                } {
                    return false;
                }
                if let Some(br) = self.bops.block_reduce {
                    if !unsafe { br(self.bops.ctx, e) } {
                        return false;
                    }
                }
                if let Some(ph) = self.bops.prefetch_hint {
                    unsafe { ph(self.bops.ctx, w.shexp_gate.gpu, w.shexp_up.gpu) };
                }
                if !unsafe {
                    self.bops.hc_post.unwrap()(self.bops.ctx, w.hc_attn_fn.is_present(), e, hc)
                } {
                    return false;
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().draft_attn);
                }
                true
            };

            let with_collapse = st + 1 == ns;
            let run_stage_ffn = |sc: &mut crate::model::ModelScratch, pt: &mut PhaseTimer| -> bool {
                if !unsafe {
                    self.bops.hc_pre.unwrap()(
                        self.bops.ctx,
                        w.hc_ffn_fn.gpu,
                        w.hc_ffn_scale_gpu,
                        w.hc_ffn_base_gpu,
                        w.ffn_norm_gpu,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                        ptr::null_mut(),
                    )
                } {
                    return false;
                }
                if w.shexp_gate.is_present()
                    && !unsafe {
                        self.bops.shexp.unwrap()(
                            self.bops.ctx,
                            w.shexp_gate.gpu,
                            w.shexp_up.gpu,
                            w.shexp_down.gpu,
                            e as u64,
                            self.cfg.moe_inter as u64,
                            self.cfg.swiglu_limit,
                        )
                    }
                {
                    return false;
                }

                let dev_plan = self
                    .drops
                    .dev_plan
                    .is_some_and(|dp| unsafe { dp(self.drops.ctx, st) });
                if !unsafe {
                    self.bops.router_topk.unwrap()(
                        self.bops.ctx,
                        w.router_gpu,
                        ne,
                        e as u64,
                        ks,
                        w.router_b,
                        ptr::null(),
                        if self.cfg.norm_topk_prob { 1 } else { 0 },
                        self.cfg.routed_scaling,
                        if dev_plan {
                            ptr::null_mut()
                        } else {
                            sc.draft_selb.as_mut_ptr()
                        },
                        if dev_plan {
                            ptr::null_mut()
                        } else {
                            sc.draft_swb.as_mut_ptr()
                        },
                        if dev_plan {
                            ptr::null_mut()
                        } else {
                            sc.draft_nselb.as_mut_ptr()
                        },
                    )
                } {
                    return false;
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().draft_route);
                }

                if !dev_plan {
                    sc.draft_handled[..bks].fill(0);
                }
                unsafe {
                    self.drops.ffn_batch.unwrap()(
                        self.drops.ctx,
                        st,
                        sc.draft_selb.as_ptr(),
                        sc.draft_swb.as_ptr(),
                        b_sz,
                        ks,
                        sc.draft_handled.as_mut_ptr(),
                    );
                }
                if !dev_plan {
                    for b in 0..b_sz as usize {
                        for j in 0..sc.draft_nselb[b] as usize {
                            let idx = b * (ks as usize) + j;
                            if sc.draft_handled[idx] == 0 {
                                aff_ui::log::fatal(&format!(
                                    "fatal: draft stage {st} expert {} for token {b} is not resident\n",
                                    sc.draft_selb[idx]
                                ));
                                std::process::abort();
                            }
                        }
                    }
                }
                if let Some(br) = self.bops.block_reduce {
                    if !unsafe { br(self.bops.ctx, e) } {
                        return false;
                    }
                }
                if let Some(ph) = self.bops.prefetch_hint {
                    if st + 1 < ns {
                        unsafe {
                            ph(
                                self.bops.ctx,
                                d.stage[(st + 1) as usize].wq_a.gpu,
                                d.stage[(st + 1) as usize].wkv.gpu,
                            );
                        }
                    } else {
                        unsafe { ph(self.bops.ctx, self.head.gpu, -1) };
                    }
                }
                if !unsafe { self.bops.hc_post.unwrap()(self.bops.ctx, w.hc_ffn_fn.is_present(), e, hc) } {
                    return false;
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().draft_ffn);
                }
                if with_collapse {
                    if self.cfg.v41 {
                        if self.bops.collapse_pre.is_none() || d.norm_gpu < 0 {
                            aff_ui::log::fatal(&format!(
                                "fatal: the v4.1 draft head needs collapse_pre and its norm on the device (norm handle {})\n",
                                d.norm_gpu
                            ));
                            std::process::abort();
                        }
                        if !unsafe {
                            self.bops.collapse_pre.unwrap()(
                                self.bops.ctx,
                                d.norm_gpu,
                                e,
                                hc,
                                self.cfg.hc_eps,
                                self.cfg.rms_eps,
                            )
                        } {
                            return false;
                        }
                    } else {
                        if self.bops.draft_collapse.is_none()
                            || d.hc_head_fn.gpu < 0
                            || d.hc_head_scale_gpu < 0
                            || d.hc_head_base_gpu < 0
                            || d.norm_gpu < 0
                        {
                            aff_ui::log::fatal(
                                "fatal: the draft's head collapse is not bound on the device\n",
                            );
                            std::process::abort();
                        }
                        if !unsafe {
                            self.bops.draft_collapse.unwrap()(
                                self.bops.ctx,
                                d.hc_head_fn.gpu,
                                d.hc_head_scale_gpu,
                                d.hc_head_base_gpu,
                                d.norm_gpu,
                                e,
                                hc,
                                self.cfg.hc_eps,
                                self.cfg.rms_eps,
                            )
                        } {
                            return false;
                        }
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().draft_ep);
                    }
                }
                true
            };

            let dev_plan_here = self
                .drops
                .dev_plan
                .is_some_and(|dp| unsafe { dp(self.drops.ctx, st) });
            let graph_hook = dev_plan_here
                && self.bops.draft_graph_begin.is_some()
                && self.bops.draft_graph_end.is_some();
            if graph_hook && full_stage_v2 {
                let full_st = st | 0x2000;
                if !unsafe {
                    self.bops.draft_graph_begin.unwrap()(self.bops.ctx, b_sz, full_st, with_collapse)
                } {
                    let body_ok = run_stage_attn(&mut pt) && run_stage_ffn(&mut sc, &mut pt);
                    if !unsafe {
                        self.bops.draft_graph_end.unwrap()(
                            self.bops.ctx,
                            b_sz,
                            full_st,
                            with_collapse,
                            body_ok,
                        )
                    } {
                        if !(run_stage_attn(&mut pt) && run_stage_ffn(&mut sc, &mut pt)) {
                            return false;
                        }
                    } else if !body_ok {
                        return false;
                    }
                }
            } else {
                if !run_stage_attn(&mut pt) {
                    return false;
                }
                if graph_hook {
                    if !unsafe {
                        self.bops.draft_graph_begin.unwrap()(self.bops.ctx, b_sz, st, with_collapse)
                    } {
                        let body_ok = run_stage_ffn(&mut sc, &mut pt);
                        if !unsafe {
                            self.bops.draft_graph_end.unwrap()(
                                self.bops.ctx,
                                b_sz,
                                st,
                                with_collapse,
                                body_ok,
                            )
                        } {
                            if !run_stage_ffn(&mut sc, &mut pt) {
                                return false;
                            }
                        } else if !body_ok {
                            return false;
                        }
                    }
                } else if !run_stage_ffn(&mut sc, &mut pt) {
                    return false;
                }
            }
        }

        // Stages 0..ns-1 are now queued asynchronously on D.stream. Pre-gather row 0's Engram
        // embedding for the upcoming verify block on NUMA-1 while GPU executes DSpark + draft_head.
        self.prepare_engram_row0(first_id, s);

        let want_conf = self.dspark_conf_on || draft_conf_stop_enabled();
        if want_conf && d.confidence_gpu >= 0 && self.bops.draft_head_conf.is_some() {
            sc.dspark_conf.clear();
            sc.dspark_conf.resize(b_sz as usize, 0.0);
            let mut conf_ok = false;
            if !unsafe {
                self.bops.draft_head_conf.unwrap()(
                    self.bops.ctx,
                    self.head.gpu,
                    self.cfg.vocab as u64,
                    e as u64,
                    b_sz,
                    ptr::null(),
                    d.markov_w1.gpu,
                    d.markov_w2.gpu,
                    self.cfg.dspark_markov_rank,
                    first_id,
                    out.as_mut_ptr(),
                    d.confidence_gpu,
                    sc.dspark_conf.as_mut_ptr(),
                    &mut conf_ok,
                )
            } {
                return false;
            }
            if !conf_ok {
                sc.dspark_conf.clear();
            }
            if prof_on {
                pt.record(&mut self.prof.lock().draft_head);
            }
        } else {
            if !unsafe {
                self.bops.draft_head.unwrap()(
                    self.bops.ctx,
                    self.head.gpu,
                    self.cfg.vocab as u64,
                    e as u64,
                    b_sz,
                    ptr::null(),
                    d.markov_w1.gpu,
                    d.markov_w2.gpu,
                    self.cfg.dspark_markov_rank,
                    first_id,
                    out.as_mut_ptr(),
                )
            } {
                return false;
            }
            if prof_on {
                pt.record(&mut self.prof.lock().draft_head);
            }
            if want_conf && d.confidence_gpu >= 0 && self.bops.draft_confidence.is_some()
            {
                sc.dspark_conf.clear();
                sc.dspark_conf.resize(b_sz as usize, 0.0);
                if !unsafe {
                    self.bops.draft_confidence.unwrap()(
                        self.bops.ctx,
                        d.confidence_gpu,
                        d.markov_w1.gpu,
                        e,
                        self.cfg.dspark_markov_rank,
                        b_sz,
                        sc.dspark_conf.as_mut_ptr(),
                    )
                } {
                    sc.dspark_conf.clear();
                }
            } else {
                sc.dspark_conf.clear();
            }
        }
        drop(sc);

        if dspark_preload_enabled() {
            if let Some(preload_hint) = self.preload_hint {
                let n_hl = self.cfg.n_hash_layer.min(self.layers.len() as u32);
                let tgt_k = self.cfg.n_expert_used as usize;
                if n_hl > 0 && tgt_k > 0 {
                    let mut preload_exps = Vec::with_capacity((b_sz as usize + 1) * tgt_k);
                    for l in 0..n_hl {
                        let ht = &self.layers[l as usize].hash_table;
                        if ht.is_empty() {
                            continue;
                        }
                        preload_exps.clear();
                        let mut push_tok = |tid: u32| {
                            let end = ((tid as usize) + 1) * tgt_k;
                            if end > ht.len() {
                                return;
                            }
                            for k in 0..tgt_k {
                                let eid = ht[(tid as usize) * tgt_k + k];
                                if eid >= 0 {
                                    preload_exps.push(eid as u32);
                                }
                            }
                        };
                        push_tok(first_id);
                        for &tok in &out[..b_sz as usize] {
                            push_tok(tok);
                        }
                        if !preload_exps.is_empty() {
                            unsafe {
                                preload_hint(
                                    self.preload_ctx,
                                    l,
                                    preload_exps.as_ptr(),
                                    preload_exps.len() as u32,
                                );
                            }
                        }
                    }
                }
            }
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_conf_stop_env_parsing_defaults_off() {
        if std::env::var_os("AFF_DRAFT_CONF_STOP").is_none() {
            assert!(!draft_conf_stop_enabled());
        }
        assert!(!draft_conf_stop_enabled_str(None));
        assert!(!draft_conf_stop_enabled_str(Some("")));
        assert!(!draft_conf_stop_enabled_str(Some("0")));
        assert!(!draft_conf_stop_enabled_str(Some("0.0")));
        assert!(!draft_conf_stop_enabled_str(Some("false")));
        assert!(draft_conf_stop_enabled_str(Some("1")));
        assert!(draft_conf_stop_enabled_str(Some("0.06")));
    }
}
