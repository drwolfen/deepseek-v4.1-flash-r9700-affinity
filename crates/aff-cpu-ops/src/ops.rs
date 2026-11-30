//! Core DeepSeek-V4-Flash CPU operators, RoPE, routing, hyper-connections,
//! FP8 QDQ (`o_fp8_qdq`), and W4 head quantisation (`w4_head`).

use crate::matvec::matvec_bf16;
use aff_core::{yarn_corr_dim, yarn_ramp, RopeParams, K_MAX_TOP_K};
use aff_quant::{bf16_to_float, float_to_bf16};
use rayon::prelude::*;
use std::sync::OnceLock;

#[inline]
pub fn rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len().min(out.len());
    if n == 0 {
        return;
    }
    let mut ss = 0.0f64;
    for &v in &x[..n] {
        let d = v as f64;
        ss += d * d;
    }
    let inv = (1.0 / (ss / (n as f64) + eps as f64).sqrt()) as f32;
    match weight {
        Some(w) => {
            for i in 0..n {
                out[i] = x[i] * inv * w[i];
            }
        }
        None => {
            for i in 0..n {
                out[i] = x[i] * inv;
            }
        }
    }
}

#[inline]
pub fn rms_norm_noweight(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(out.len());
    if n == 0 {
        return;
    }
    let mut ss = 0.0f64;
    for &v in &x[..n] {
        let d = v as f64;
        ss += d * d;
    }
    let inv = 1.0f32 / (((ss / (n as f64)) as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv;
    }
}

pub fn head_rms_norm_inplace(x: &mut [f32], n_head: u32, head_dim: u32, eps: f32) {
    let hd = head_dim as usize;
    let nh = n_head as usize;
    if hd == 0 || x.len() < nh * hd {
        return;
    }
    for h in 0..nh {
        let p = &mut x[h * hd..(h + 1) * hd];
        let mut ss = 0.0f64;
        for &v in p.iter() {
            let d = v as f64;
            ss += d * d;
        }
        let inv = 1.0f32 / (((ss / (hd as f64)) as f32) + eps).sqrt();
        for v in p.iter_mut() {
            *v *= inv;
        }
    }
}

#[inline]
pub fn sqrtsoftplus(x: f32) -> f32 {
    let sp = if x > 20.0f32 { x } else { x.exp().ln_1p() };
    sp.sqrt()
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut m = x[0];
    for &v in &x[1..] {
        if v > m {
            m = v;
        }
    }
    let mut s = 0.0f64;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v as f64;
    }
    let inv = (1.0 / if s > 0.0 { s } else { 1.0 }) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn swiglu(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    for i in 0..n {
        let mut g = gate[i];
        let mut u = up[i];
        if limit > 0.0f32 {
            g = g.min(limit);
            u = u.clamp(-limit, limit);
        }
        out[i] = (g / (1.0f32 + (-g).exp())) * u;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RouterOut {
    pub expert: [u32; K_MAX_TOP_K as usize],
    pub weight: [f32; K_MAX_TOP_K as usize],
    pub n: u32,
}

pub fn route_topk(
    logits: &[f32],
    bias: Option<&[f32]>,
    n_expert: u32,
    top_k: u32,
    norm_topk_prob: bool,
    routed_scaling: f32,
) -> Result<RouterOut, String> {
    if top_k > K_MAX_TOP_K {
        return Err(format!(
            "route_topk asked for {top_k} experts; RouterOut carries {K_MAX_TOP_K}"
        ));
    }
    let ne = (n_expert as usize).min(logits.len());
    let mut score = vec![0.0f32; ne];
    let mut sel = vec![0.0f32; ne];
    for e in 0..ne {
        score[e] = sqrtsoftplus(logits[e]);
        sel[e] = score[e] + bias.map_or(0.0f32, |b| b[e]);
    }
    let k = (top_k as usize).min(ne);
    let mut idx: Vec<usize> = (0..ne).collect();
    if k > 0 && k < ne {
        idx.select_nth_unstable_by(k - 1, |&a, &b| {
            sel[b].total_cmp(&sel[a]).then_with(|| a.cmp(&b))
        });
        idx[..k].sort_unstable_by(|&a, &b| sel[b].total_cmp(&sel[a]).then_with(|| a.cmp(&b)));
    } else if k == ne {
        idx.sort_unstable_by(|&a, &b| sel[b].total_cmp(&sel[a]).then_with(|| a.cmp(&b)));
    }

    let mut sum = 0.0f64;
    for &i in &idx[..k] {
        sum += score[i] as f64;
    }
    if sum < 6.103_515_625e-5 {
        sum = 6.103_515_625e-5;
    }
    let inv = if norm_topk_prob { 1.0 / sum } else { 1.0 };
    let mut out = RouterOut::default();
    out.n = k as u32;
    for (i, &eidx) in idx[..k].iter().enumerate() {
        out.expert[i] = eidx as u32;
        out.weight[i] = ((score[eidx] as f64) * inv * (routed_scaling as f64)) as f32;
    }
    Ok(out)
}

pub fn route_hash(
    table: &[i32],
    vocab: u32,
    top_k: u32,
    token_id: u32,
) -> Result<RouterOut, String> {
    if top_k > K_MAX_TOP_K {
        return Err(format!(
            "route_hash asked for {top_k} experts; RouterOut carries {K_MAX_TOP_K}"
        ));
    }
    let mut out = RouterOut::default();
    if token_id >= vocab {
        return Ok(out);
    }
    for i in 0..top_k {
        out.expert[i as usize] = table[(i as usize) * (vocab as usize) + (token_id as usize)] as u32;
        out.weight[i as usize] = 1.0f32 / (top_k as f32);
        out.n = i + 1;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct CompressorConfig {
    pub width: u32,
    pub ratio: u32,
    pub overlap: bool,
}

impl Default for CompressorConfig {
    fn default() -> Self {
        Self {
            width: 576,
            ratio: 4,
            overlap: true,
        }
    }
}

pub fn compress_pool(
    c: &CompressorConfig,
    raw: &[f32],
    n_raw: u64,
    score_w: &[f32],
    ape: Option<&[f32]>,
    out: &mut [f32],
) -> u64 {
    let w = c.width as usize;
    let m = c.ratio as u64;
    if m == 0 || w == 0 {
        return 0;
    }
    let nc = n_raw.div_ceil(m);
    let span = if c.overlap && m > 1 {
        (m * 2) as usize
    } else {
        m as usize
    };
    let mut logit = vec![0.0f32; span];

    for b in 0..nc as usize {
        let start = (b as u64) * m;
        let lo = if c.overlap && start >= m {
            start - m
        } else {
            start
        };
        let hi = (start + m).min(n_raw);
        let cnt = (hi - lo) as usize;
        let o = &mut out[b * w..(b + 1) * w];
        o.fill(0.0);
        if cnt == 0 {
            continue;
        }
        for i in 0..cnt {
            let r = &raw[((lo as usize) + i) * w..((lo as usize) + i + 1) * w];
            let mut s = 0.0f64;
            for d in 0..w {
                s += (score_w[d] as f64) * (r[d] as f64);
            }
            logit[i] = (s as f32) + ape.map_or(0.0f32, |a| a[i.min(span - 1)]);
        }
        softmax_inplace(&mut logit[..cnt]);
        for i in 0..cnt {
            let r = &raw[((lo as usize) + i) * w..((lo as usize) + i + 1) * w];
            let wgt = logit[i];
            for d in 0..w {
                o[d] += wgt * r[d];
            }
        }
    }
    nc
}

#[derive(Clone, Copy, Debug)]
pub struct IndexerConfig {
    pub n_head: u32,
    pub head_dim: u32,
    pub topk: u32,
}

impl Default for IndexerConfig {
    fn default() -> Self {
        Self {
            n_head: 64,
            head_dim: 128,
            topk: 512,
        }
    }
}

pub fn indexer_scores(
    c: &IndexerConfig,
    q: &[f32],
    w: &[f32],
    keys: &[f32],
    n_keys: u64,
    scores: &mut [f32],
) {
    let nh = c.n_head as usize;
    let hd = c.head_dim as usize;
    for s in 0..n_keys as usize {
        let k = &keys[s * hd..(s + 1) * hd];
        let mut acc = 0.0f64;
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qh[d] * k[d];
            }
            acc += (w[h] as f64) * (if dot > 0.0f32 { dot } else { 0.0f32 } as f64);
        }
        scores[s] = acc as f32;
    }
}

pub fn top_k_select(scores: &[f32], k: u32, out_idx: &mut [u64]) -> u64 {
    let n = scores.len();
    let kk = (k as usize).min(n).min(out_idx.len());
    if kk == 0 {
        return 0;
    }
    let mut idx: Vec<usize> = (0..n).collect();
    if kk < n {
        idx.select_nth_unstable_by(kk - 1, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
        });
    }
    idx[..kk].sort_unstable();
    for (i, &v) in idx[..kk].iter().enumerate() {
        out_idx[i] = v as u64;
    }
    kk as u64
}

pub fn rope_tail(
    x: &mut [f32],
    n_head: u32,
    head_dim: u32,
    n_rot: u32,
    pos: u32,
    p: &RopeParams,
    inverse: bool,
) {
    let hd = head_dim as usize;
    let nr = n_rot as usize;
    let n_nope = hd - nr;
    let theta_scale = p.freq_base.powf(-2.0f32 / (n_rot as f32));
    let sin_sign = if inverse { -1.0f32 } else { 1.0f32 };
    let (lo, hi) = if p.ext_factor != 0.0f32 {
        (
            yarn_corr_dim(n_rot as i32, p.orig_ctx, p.beta_fast, p.freq_base)
                .floor()
                .max(0.0),
            yarn_corr_dim(n_rot as i32, p.orig_ctx, p.beta_slow, p.freq_base)
                .ceil()
                .min((n_rot.saturating_sub(1)) as f32),
        )
    } else {
        (0.0f32, 0.0f32)
    };

    for h in 0..n_head as usize {
        let t = &mut x[h * hd + n_nope..h * hd + hd];
        let mut theta_extrap = pos as f32;
        for i in (0..nr).step_by(2) {
            let mut theta = p.freq_scale * theta_extrap;
            if p.ext_factor != 0.0f32 {
                let mix = yarn_ramp(lo, hi, i as i32) * p.ext_factor;
                theta = theta * (1.0f32 - mix) + theta_extrap * mix;
            }
            let c = theta.cos();
            let sn = sin_sign * theta.sin();
            let x0 = t[i];
            let x1 = t[i + 1];
            t[i] = x0 * c - x1 * sn;
            t[i + 1] = x0 * sn + x1 * c;
            theta_extrap *= theta_scale;
        }
    }
}

fn e4m3_values() -> &'static Vec<f32> {
    static V: OnceLock<Vec<f32>> = OnceLock::new();
    V.get_or_init(|| {
        let mut t = Vec::with_capacity(127);
        for c in 0..128u32 {
            let e = (c >> 3) & 0xF;
            let m = c & 0x7;
            if e == 0xF && m == 0x7 {
                continue;
            }
            let v = if e == 0 {
                (m as f32) * 2.0f32.powi(-9)
            } else {
                (1.0f32 + (m as f32) / 8.0f32) * 2.0f32.powi((e as i32) - 7)
            };
            t.push(v);
        }
        t.sort_unstable_by(|a, b| a.total_cmp(b));
        t
    })
}

fn e4m3_round(x: f32) -> f32 {
    let sign = if x < 0.0f32 { -1.0f32 } else { 1.0f32 };
    let a = x.abs();
    let t = e4m3_values();
    let pos = t.partition_point(|&v| v < a);
    if pos >= t.len() {
        return sign * t[t.len() - 1];
    }
    if pos == 0 {
        return sign * t[0];
    }
    let hi = t[pos];
    let lo = t[pos - 1];
    sign * if (a - lo) <= (hi - a) { lo } else { hi }
}

pub fn fp8_kv_qat(x: &mut [f32], head_dim: u32, n_rot: u32) {
    let n_nope = (head_dim - n_rot) as usize;
    let mut off = 0usize;
    while off + 64 <= n_nope {
        let mut amax = 0.0f32;
        for i in 0..64 {
            let a = x[off + i].abs();
            if a > amax {
                amax = a;
            }
        }
        if amax < 1e-4f32 {
            amax = 1e-4f32;
        }
        let scale = (amax / 448.0f32).log2().ceil() as i32;
        let scale_f = 2.0f32.powi(scale);
        for i in 0..64 {
            let v = (x[off + i] / scale_f).clamp(-448.0f32, 448.0f32);
            x[off + i] = e4m3_round(v) * scale_f;
        }
        off += 64;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HcControl {
    pub pre: [f32; 8],
    pub post: [f32; 8],
    pub comb: [f32; 64],
}

impl Default for HcControl {
    fn default() -> Self {
        Self {
            pre: [0.0; 8],
            post: [0.0; 8],
            comb: [0.0; 64],
        }
    }
}

pub fn hc_control(
    fn_w: &[u16],
    scale: &[f32],
    base: &[f32],
    residual_hc: &[f32],
    n_embd: u32,
    n_hc: u32,
    iters: u32,
    hc_eps: f32,
    rms_eps: f32,
) -> HcControl {
    let hc_dim = (n_embd as usize) * (n_hc as usize);
    let nhc = n_hc as usize;
    let n_out = 2 * nhc + nhc * nhc;
    let mut flat = vec![0.0f32; hc_dim];
    let mut mix = vec![0.0f32; n_out];
    rms_norm_noweight(&residual_hc[..hc_dim], rms_eps, &mut flat);
    matvec_bf16(fn_w, &flat, n_out as u64, hc_dim as u64, &mut mix);

    let mut out = HcControl::default();
    for i in 0..nhc {
        let z = mix[i] * scale[0] + base[i];
        out.pre[i] = 1.0f32 / (1.0f32 + (-z).exp()) + hc_eps;
    }
    for i in 0..nhc {
        let o = nhc + i;
        let z = mix[o] * scale[1] + base[o];
        out.post[i] = 2.0f32 / (1.0f32 + (-z).exp());
    }

    let c = &mut out.comb;
    for dst in 0..nhc {
        let mut rmax = -1e30f32;
        for src in 0..nhc {
            let idx = src + dst * nhc;
            c[idx] = mix[2 * nhc + idx] * scale[2] + base[2 * nhc + idx];
            if c[idx] > rmax {
                rmax = c[idx];
            }
        }
        let mut rsum = 0.0f32;
        for src in 0..nhc {
            let idx = src + dst * nhc;
            c[idx] = (c[idx] - rmax).exp();
            rsum += c[idx];
        }
        for src in 0..nhc {
            c[src + dst * nhc] = c[src + dst * nhc] / rsum + hc_eps;
        }
    }
    for src in 0..nhc {
        let mut sum = 0.0f32;
        for dst in 0..nhc {
            sum += c[src + dst * nhc];
        }
        let inv = 1.0f32 / (sum + hc_eps);
        for dst in 0..nhc {
            c[src + dst * nhc] *= inv;
        }
    }
    for _ in 1..iters {
        for dst in 0..nhc {
            let mut sum = 0.0f32;
            for src in 0..nhc {
                sum += c[src + dst * nhc];
            }
            let inv = 1.0f32 / (sum + hc_eps);
            for src in 0..nhc {
                c[src + dst * nhc] *= inv;
            }
        }
        for src in 0..nhc {
            let mut sum = 0.0f32;
            for dst in 0..nhc {
                sum += c[src + dst * nhc];
            }
            let inv = 1.0f32 / (sum + hc_eps);
            for dst in 0..nhc {
                c[src + dst * nhc] *= inv;
            }
        }
    }
    out
}

pub fn hc_reduce(residual_hc: &[f32], pre: &[f32], n_embd: u32, n_hc: u32, out: &mut [f32]) {
    let ne = n_embd as usize;
    let nhc = n_hc as usize;
    for d in 0..ne {
        let mut acc = 0.0f32;
        for h in 0..nhc {
            acc += residual_hc[h * ne + d] * pre[h];
        }
        out[d] = acc;
    }
}

pub fn hc_expand(
    out_hc: &mut [f32],
    block_out: &[f32],
    residual_hc: &[f32],
    post: &[f32],
    comb: &[f32],
    n_embd: u32,
    n_hc: u32,
) {
    let ne = n_embd as usize;
    let nhc = n_hc as usize;
    for dst in 0..nhc {
        let o = &mut out_hc[dst * ne..(dst + 1) * ne];
        let g = post[dst];
        for d in 0..ne {
            o[d] = block_out[d] * g;
        }
        for src in 0..nhc {
            let w = comb[dst + src * nhc];
            let r = &residual_hc[src * ne..(src + 1) * ne];
            for d in 0..ne {
                o[d] += w * r[d];
            }
        }
    }
}

/// Reference E4M3 round used by `o_fp8_qdq_block32`.
#[inline]
fn e4m3_round_ref(v: f32) -> f32 {
    let a = v.abs();
    if a == 0.0f32 {
        return v;
    }
    let bits = a.to_bits();
    let ea = (((bits >> 23) & 0xFF) as i32 - 127).max(-6);
    let ulp_bits = ((ea - 3 + 127) as u32) << 23;
    let ulp = f32::from_bits(ulp_bits);
    let r = ((a / ulp) + 12_582_912.0f32) - 12_582_912.0f32;
    let q = r * ulp;
    if v.is_sign_negative() { -q } else { q }
}

/// Block-32 UE8M0 + FP8-E4M3 QDQ on BF16 tensor `[dim, nb]` (matches `o_fp8_qdq_block32_ref`).
pub fn o_fp8_qdq_block32(x: &mut [u16], dim: u32, nb: u32) {
    let d_sz = dim as usize;
    let nb_sz = nb as usize;
    if d_sz == 0 || nb_sz == 0 || x.len() < d_sz * nb_sz {
        return;
    }
    for b in 0..nb_sz {
        let mut d0 = 0usize;
        while d0 < d_sz {
            let end = (d0 + 32).min(d_sz);
            let mut amax = 1e-4f32;
            for d in d0..end {
                let a = bf16_to_float(x[d * nb_sz + b]).abs();
                if a > amax {
                    amax = a;
                }
            }
            let t = amax * (1.0f32 / 448.0f32);
            let tbits = t.to_bits();
            let e = ((tbits >> 23) & 0xFF) as i32 - 127 + if (tbits & 0x7F_FFFF) != 0 { 1 } else { 0 };
            let sbits = ((e + 127) as u32) << 23;
            let s = f32::from_bits(sbits);
            for d in d0..end {
                let idx = d * nb_sz + b;
                let v = (bf16_to_float(x[idx]) / s).clamp(-448.0f32, 448.0f32);
                x[idx] = float_to_bf16(e4m3_round_ref(v) * s);
            }
            d0 += 32;
        }
    }
}

/// Quantizes BF16 `[rows, cols]` (`cols % 128 == 0`) to W4 group-128 packed nibbles + BF16 scales
/// (matches `quantize_bf16_to_w4_g128_cpu`).
pub fn quantize_bf16_to_w4_g128(
    src: &[u16],
    w4: &mut [u8],
    scales: &mut [u16],
    rows: u32,
    cols: u32,
) {
    let groups_per_row = (cols as usize) / 128;
    let total_groups = (rows as usize) * groups_per_row;
    if cols % 128 != 0
        || src.len() < (rows as usize) * (cols as usize)
        || w4.len() < total_groups * 64
        || scales.len() < total_groups
    {
        return;
    }

    let quant_group = |blk: usize, sc_out: &mut u16, w4_blk: &mut [u8]| {
        let gptr = &src[blk * 128..(blk + 1) * 128];
        let mut amax = 0.0f32;
        for &h in gptr {
            let a = bf16_to_float(h).abs();
            if a > amax {
                amax = a;
            }
        }
        let mut best_s = 0.0f32;
        let mut best_err = 1e30f32;
        if amax > 0.0f32 {
            for step in 0..=8 {
                let alpha = 0.80f32 + 0.025f32 * (step as f32);
                let s_cand = bf16_to_float(float_to_bf16((amax * alpha) / 7.0f32));
                if s_cand <= 0.0f32 {
                    continue;
                }
                let inv_s = 1.0f32 / s_cand;
                let mut err = 0.0f32;
                for &h in gptr {
                    let f = bf16_to_float(h);
                    let q = (f * inv_s).round_ties_even().clamp(-7.0f32, 7.0f32);
                    let d = f - q * s_cand;
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best_s = s_cand;
                }
            }
        }
        *sc_out = float_to_bf16(best_s);
        let inv_best = if best_s > 0.0f32 { 1.0f32 / best_s } else { 0.0f32 };
        for lane in 0..32usize {
            let mut q = [0u32; 4];
            for k in 0..4usize {
                let f = bf16_to_float(gptr[lane * 4 + k]);
                let qi = if best_s > 0.0f32 {
                    (f * inv_best).round_ties_even().clamp(-7.0f32, 7.0f32) as i32
                } else {
                    0
                };
                q[k] = (qi + 8) as u32;
            }
            let packed2 = (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12)) as u16;
            w4_blk[lane * 2..lane * 2 + 2].copy_from_slice(&packed2.to_le_bytes());
        }
    };

    if total_groups >= 64 {
        scales[..total_groups]
            .par_iter_mut()
            .zip(w4[..total_groups * 64].par_chunks_exact_mut(64))
            .enumerate()
            .for_each(|(blk, (sc, wb))| quant_group(blk, sc, wb));
    } else {
        for blk in 0..total_groups {
            quant_group(blk, &mut scales[blk], &mut w4[blk * 64..(blk + 1) * 64]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn o_fp8_qdq_is_idempotent_and_quantizes() {
        let mut buf: Vec<u16> = (0..(64 * 2))
            .map(|i| float_to_bf16(((i as i32 - 30) as f32) * 0.137f32))
            .collect();
        let orig = buf.clone();
        o_fp8_qdq_block32(&mut buf, 64, 2);
        assert_ne!(buf, orig);
        let once = buf.clone();
        o_fp8_qdq_block32(&mut buf, 64, 2);
        assert_eq!(buf, once);
    }

    #[test]
    fn w4_head_high_cosine_similarity() {
        let rows = 64u32;
        let cols = 512u32;
        let w_bf16: Vec<u16> = (0..(rows * cols) as usize)
            .map(|i| {
                let v = (i as f32 * 0.0173).sin() * 0.08 + (i as f32 * 0.113).cos() * 0.03;
                float_to_bf16(v)
            })
            .collect();
        let x: Vec<f32> = (0..cols as usize).map(|i| (i as f32 * 0.031).sin()).collect();

        let mut w4 = vec![0u8; (rows as usize) * (cols as usize / 2)];
        let mut scales = vec![0u16; (rows as usize) * (cols as usize / 128)];
        quantize_bf16_to_w4_g128(&w_bf16, &mut w4, &mut scales, rows, cols);

        let mut dot_ab = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for r in 0..rows as usize {
            let mut ref_v = 0.0f32;
            let mut got_v = 0.0f32;
            for c in 0..cols as usize {
                ref_v += bf16_to_float(w_bf16[r * cols as usize + c]) * x[c];
                let byte = w4[r * (cols as usize / 2) + c / 2];
                let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                let s = bf16_to_float(scales[r * (cols as usize / 128) + c / 128]);
                got_v += ((nib as f32) - 8.0) * s * x[c];
            }
            dot_ab += (ref_v as f64) * (got_v as f64);
            na += (ref_v as f64) * (ref_v as f64);
            nb += (got_v as f64) * (got_v as f64);
        }
        let cos_sim = dot_ab / (na.sqrt() * nb.sqrt());
        assert!(cos_sim > 0.996, "cos_sim={cos_sim}");
    }

    #[test]
    fn route_topk_bias_selection_and_swiglu_asymmetric_clamp() {
        let logits = [0.1f32, 0.5, 0.2, 0.9];
        let bias = [2.0f32, 0.0, 0.0, 0.0];
        let r = route_topk(&logits, Some(&bias), 4, 2, true, 1.5).unwrap();
        assert_eq!(r.n, 2);
        assert_eq!(r.expert[0], 0);
        assert_eq!(r.expert[1], 3);
        // Weight comes from unbiased scores, normalized and scaled by 1.5
        assert!((r.weight[0] + r.weight[1] - 1.5).abs() < 1e-5);
        assert!(r.weight[1] > r.weight[0]);

        let gate = [-10.0f32, 10.0];
        let up = [-10.0f32, 10.0];
        let mut out = [0.0f32; 2];
        swiglu(&gate, &up, 2.0, &mut out);
        // gate[0] = -10 is NOT lower-clamped, up[0] = -10 IS clamped to -2
        assert!(out[0].abs() < 1e-3);
        // gate[1] = 10 is upper-clamped to 2, up[1] = 10 is clamped to 2
        let expected1 = (2.0f32 / (1.0f32 + (-2.0f32).exp())) * 2.0f32;
        assert!((out[1] - expected1).abs() < 1e-6);
    }
}
