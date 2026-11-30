//! Generic non-uniform block quantiser — the write side of the `.aff` pipeline.

use crate::source_dtypes::{bf16_to_float, float_to_bf16, E4M3_LUT};
use aff_core::{active_cpu_isa, AffQuant, CpuIsa};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

static G_USE_SIMD: AtomicBool = AtomicBool::new(true);

pub fn blockquant_use_simd(on: bool) {
    G_USE_SIMD.store(on, Ordering::Relaxed);
}

pub fn blockquant_use_simd_enabled() -> bool {
    G_USE_SIMD.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    pub block: u32,
    pub code_bits: u32,
    pub scale_bits: u32,
    pub pair: u32,
    pub variant_bits: u32,
    pub row_scale_f32: bool,
    pub pow2_block_scale: bool,
    pub scale_mant_bits: u32,
    pub sign_bits: u32,
    pub rot_bits: u32,
}

impl Default for QuantSpec {
    fn default() -> Self {
        Self {
            block: 32,
            code_bits: 4,
            scale_bits: 7,
            pair: 1,
            variant_bits: 0,
            row_scale_f32: true,
            pow2_block_scale: false,
            scale_mant_bits: 0,
            sign_bits: 0,
            rot_bits: 0,
        }
    }
}

impl QuantSpec {
    #[inline]
    pub const fn lut_size(&self) -> u32 {
        1u32 << self.code_bits
    }

    #[inline]
    pub const fn variants(&self) -> u32 {
        1u32 << self.variant_bits
    }

    #[inline]
    pub const fn transforms(&self) -> u32 {
        1u32 << (self.sign_bits + self.rot_bits)
    }

    #[inline]
    pub const fn block_field_bits(&self) -> u32 {
        self.scale_bits + self.sign_bits + self.rot_bits + self.variant_bits
    }

    #[inline]
    pub fn bpw(&self) -> f64 {
        (self.code_bits as f64) / (self.pair as f64)
            + (self.block_field_bits() as f64) / (self.block as f64)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Codebook {
    pub v: Vec<f32>,
    pub pair: u32,
    pub variants: u32,
    pub k: u32,
}

impl Codebook {
    #[inline]
    pub fn entry(&self, var: u32, code: u32) -> &[f32] {
        let idx = ((var as usize) * (self.k as usize) + (code as usize)) * (self.pair as usize);
        &self.v[idx..idx + (self.pair as usize)]
    }

    #[inline]
    pub fn size(&self) -> u32 {
        self.k
    }
}

#[inline]
pub fn expert_quant_spec(aff_quant: u32) -> QuantSpec {
    if aff_quant == AffQuant::Q2P875Q4 as u32 {
        QuantSpec {
            block: 16,
            code_bits: 10,
            scale_bits: 3,
            pair: 4,
            variant_bits: 1,
            row_scale_f32: false,
            pow2_block_scale: true,
            scale_mant_bits: 0,
            sign_bits: 1,
            rot_bits: 1,
        }
    } else {
        QuantSpec {
            block: 16,
            code_bits: 5,
            scale_bits: 4,
            pair: 2,
            variant_bits: 2,
            row_scale_f32: false,
            pow2_block_scale: false,
            scale_mant_bits: 0,
            sign_bits: 0,
            rot_bits: 0,
        }
    }
}

#[inline]
pub fn block_scale_from_code(s: u32, sp: &QuantSpec) -> f32 {
    if !sp.pow2_block_scale {
        return s as f32;
    }
    let mb = sp.scale_mant_bits;
    let m = s & ((1u32 << mb) - 1);
    let e = s >> mb;
    let v = 1.0f32 + (m as f32) / ((1u32 << mb) as f32);
    v * ((1u64 << e) as f32)
}

#[inline]
pub fn block_scale_bias(sp: &QuantSpec) -> i32 {
    if sp.pow2_block_scale {
        ((1u32 << (sp.scale_bits - sp.scale_mant_bits)) - 1) as i32
    } else {
        0
    }
}

#[inline]
fn splitmix(z: &mut u64) -> u64 {
    *z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn pack_bits(dst: &mut [u8], index: u64, bits: u32, mut value: u32) {
    let bitpos = index * (bits as u64);
    let mut byte = (bitpos >> 3) as usize;
    let mut off = (bitpos & 7) as u32;
    let mut remaining = bits;
    while remaining > 0 {
        let take = remaining.min(8 - off);
        let mask = (1u32 << take) - 1;
        dst[byte] = ((dst[byte] as u32 & !(mask << off)) | ((value & mask) << off)) as u8;
        value >>= take;
        remaining -= take;
        byte += 1;
        off = 0;
    }
}

#[inline]
fn unpack_bits(src: &[u8], index: u64, bits: u32) -> u32 {
    let bitpos = index * (bits as u64);
    let mut byte = (bitpos >> 3) as usize;
    let mut off = (bitpos & 7) as u32;
    let mut remaining = bits;
    let mut shift = 0u32;
    let mut out = 0u32;
    while remaining > 0 {
        let take = remaining.min(8 - off);
        let mask = (1u32 << take) - 1;
        out |= (((src[byte] as u32) >> off) & mask) << shift;
        shift += take;
        remaining -= take;
        byte += 1;
        off = 0;
    }
    out
}

const K_MAX_PAIR: usize = 8;

#[inline]
fn code_dist(x: &[f32], e: &[f32], pair: u32, wa: f64, wb: f64) -> f64 {
    if pair == 1 {
        let d = x[0] as f64 - e[0] as f64;
        return wa * d * d;
    }
    if pair == 2 {
        let dx = x[0] as f64 - e[0] as f64;
        let dy = x[1] as f64 - e[1] as f64;
        return wa * dx * dx + wb * dy * dy;
    }
    let mut s = 0.0f64;
    for p in 0..pair as usize {
        let d = x[p] as f64 - e[p] as f64;
        s += d * d;
    }
    wa * s
}

#[repr(align(64))]
#[derive(Clone, Copy)]
struct CbPlanesData {
    lo: [f32; 32],
    hi: [f32; 32],
}

fn build_planes_data(cb: &Codebook) -> Vec<CbPlanesData> {
    let mut out = Vec::with_capacity(cb.variants as usize);
    for v in 0..cb.variants {
        let mut p = CbPlanesData {
            lo: [0.0; 32],
            hi: [0.0; 32],
        };
        for j in 0..32u32 {
            let e = cb.entry(v, j);
            p.lo[j as usize] = e[0];
            p.hi[j as usize] = e[1];
        }
        out.push(p);
    }
    out
}

fn score_block_x32_scalar(
    p: &CbPlanesData,
    blk: &[f32],
    block_sz: u32,
    b: u64,
    sg: f32,
    col_imp: Option<&[f32]>,
) -> f32 {
    let mut acc = 0.0f64;
    for i in 0..8usize {
        let t0 = blk[i * 2] * sg;
        let t1 = blk[i * 2 + 1] * sg;
        let c0 = (b as usize) * (block_sz as usize) + i * 2;
        let (wa, wb) = match col_imp {
            Some(imp) => (imp[c0], imp[c0 + 1]),
            None => (1.0f32, 1.0f32),
        };
        let mut best = 1e30f32;
        for j in 0..32usize {
            let d = p.lo[j] - t0;
            let e = p.hi[j] - t1;
            let s = wa * d * d + wb * e * e;
            if s < best {
                best = s;
            }
        }
        acc += best as f64;
    }
    acc as f32
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn score_block_x32_avx1(
    p: &CbPlanesData,
    blk: &[f32],
    block_sz: u32,
    b: u64,
    sg: f32,
    col_imp: Option<&[f32]>,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let lo0 = _mm256_load_ps(p.lo.as_ptr());
    let lo1 = _mm256_load_ps(p.lo.as_ptr().add(8));
    let lo2 = _mm256_load_ps(p.lo.as_ptr().add(16));
    let lo3 = _mm256_load_ps(p.lo.as_ptr().add(24));
    let hi0 = _mm256_load_ps(p.hi.as_ptr());
    let hi1 = _mm256_load_ps(p.hi.as_ptr().add(8));
    let hi2 = _mm256_load_ps(p.hi.as_ptr().add(16));
    let hi3 = _mm256_load_ps(p.hi.as_ptr().add(24));

    let mut acc = 0.0f32;
    for i in 0..8usize {
        let t0 = *blk.get_unchecked(i * 2) * sg;
        let t1 = *blk.get_unchecked(i * 2 + 1) * sg;
        let c0 = (b as usize) * (block_sz as usize) + i * 2;
        let (wa, wb) = match col_imp {
            Some(imp) => (*imp.get_unchecked(c0), *imp.get_unchecked(c0 + 1)),
            None => (1.0f32, 1.0f32),
        };
        let v0 = _mm256_set1_ps(t0);
        let v1 = _mm256_set1_ps(t1);
        let va = _mm256_set1_ps(wa);
        let vb = _mm256_set1_ps(wb);

        let d0 = _mm256_sub_ps(lo0, v0);
        let e0 = _mm256_sub_ps(hi0, v1);
        let d1 = _mm256_sub_ps(lo1, v0);
        let e1 = _mm256_sub_ps(hi1, v1);
        let d2 = _mm256_sub_ps(lo2, v0);
        let e2 = _mm256_sub_ps(hi2, v1);
        let d3 = _mm256_sub_ps(lo3, v0);
        let e3 = _mm256_sub_ps(hi3, v1);

        let s0 = _mm256_add_ps(
            _mm256_mul_ps(_mm256_mul_ps(d0, d0), va),
            _mm256_mul_ps(_mm256_mul_ps(e0, e0), vb),
        );
        let s1 = _mm256_add_ps(
            _mm256_mul_ps(_mm256_mul_ps(d1, d1), va),
            _mm256_mul_ps(_mm256_mul_ps(e1, e1), vb),
        );
        let s2 = _mm256_add_ps(
            _mm256_mul_ps(_mm256_mul_ps(d2, d2), va),
            _mm256_mul_ps(_mm256_mul_ps(e2, e2), vb),
        );
        let s3 = _mm256_add_ps(
            _mm256_mul_ps(_mm256_mul_ps(d3, d3), va),
            _mm256_mul_ps(_mm256_mul_ps(e3, e3), vb),
        );
        let m8 = _mm256_min_ps(_mm256_min_ps(s0, s1), _mm256_min_ps(s2, s3));
        let m4 = _mm_min_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        acc += _mm_cvtss_f32(m1);
    }
    acc
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn score_block_x32_avx2(
    p: &CbPlanesData,
    blk: &[f32],
    block_sz: u32,
    b: u64,
    sg: f32,
    col_imp: Option<&[f32]>,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let lo0 = _mm256_load_ps(p.lo.as_ptr());
    let lo1 = _mm256_load_ps(p.lo.as_ptr().add(8));
    let lo2 = _mm256_load_ps(p.lo.as_ptr().add(16));
    let lo3 = _mm256_load_ps(p.lo.as_ptr().add(24));
    let hi0 = _mm256_load_ps(p.hi.as_ptr());
    let hi1 = _mm256_load_ps(p.hi.as_ptr().add(8));
    let hi2 = _mm256_load_ps(p.hi.as_ptr().add(16));
    let hi3 = _mm256_load_ps(p.hi.as_ptr().add(24));

    let mut acc = 0.0f32;
    for i in 0..8usize {
        let t0 = *blk.get_unchecked(i * 2) * sg;
        let t1 = *blk.get_unchecked(i * 2 + 1) * sg;
        let c0 = (b as usize) * (block_sz as usize) + i * 2;
        let (wa, wb) = match col_imp {
            Some(imp) => (*imp.get_unchecked(c0), *imp.get_unchecked(c0 + 1)),
            None => (1.0f32, 1.0f32),
        };
        let v0 = _mm256_set1_ps(t0);
        let v1 = _mm256_set1_ps(t1);
        let va = _mm256_set1_ps(wa);
        let vb = _mm256_set1_ps(wb);

        let d0 = _mm256_sub_ps(lo0, v0);
        let e0 = _mm256_sub_ps(hi0, v1);
        let d1 = _mm256_sub_ps(lo1, v0);
        let e1 = _mm256_sub_ps(hi1, v1);
        let d2 = _mm256_sub_ps(lo2, v0);
        let e2 = _mm256_sub_ps(hi2, v1);
        let d3 = _mm256_sub_ps(lo3, v0);
        let e3 = _mm256_sub_ps(hi3, v1);

        let s0 = _mm256_fmadd_ps(
            _mm256_mul_ps(d0, d0),
            va,
            _mm256_mul_ps(_mm256_mul_ps(e0, e0), vb),
        );
        let s1 = _mm256_fmadd_ps(
            _mm256_mul_ps(d1, d1),
            va,
            _mm256_mul_ps(_mm256_mul_ps(e1, e1), vb),
        );
        let s2 = _mm256_fmadd_ps(
            _mm256_mul_ps(d2, d2),
            va,
            _mm256_mul_ps(_mm256_mul_ps(e2, e2), vb),
        );
        let s3 = _mm256_fmadd_ps(
            _mm256_mul_ps(d3, d3),
            va,
            _mm256_mul_ps(_mm256_mul_ps(e3, e3), vb),
        );
        let m8 = _mm256_min_ps(_mm256_min_ps(s0, s1), _mm256_min_ps(s2, s3));
        let m4 = _mm_min_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        acc += _mm_cvtss_f32(m1);
    }
    acc
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn score_block_x32_avx512(
    p: &CbPlanesData,
    blk: &[f32],
    block_sz: u32,
    b: u64,
    sg: f32,
    col_imp: Option<&[f32]>,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let lo0 = _mm512_load_ps(p.lo.as_ptr());
    let lo1 = _mm512_load_ps(p.lo.as_ptr().add(16));
    let hi0 = _mm512_load_ps(p.hi.as_ptr());
    let hi1 = _mm512_load_ps(p.hi.as_ptr().add(16));

    let mut acc = 0.0f32;
    for i in 0..8usize {
        let t0 = *blk.get_unchecked(i * 2) * sg;
        let t1 = *blk.get_unchecked(i * 2 + 1) * sg;
        let c0 = (b as usize) * (block_sz as usize) + i * 2;
        let (wa, wb) = match col_imp {
            Some(imp) => (*imp.get_unchecked(c0), *imp.get_unchecked(c0 + 1)),
            None => (1.0f32, 1.0f32),
        };
        let v0 = _mm512_set1_ps(t0);
        let v1 = _mm512_set1_ps(t1);
        let va = _mm512_set1_ps(wa);
        let vb = _mm512_set1_ps(wb);

        let d0 = _mm512_sub_ps(lo0, v0);
        let d1 = _mm512_sub_ps(lo1, v0);
        let e0 = _mm512_sub_ps(hi0, v1);
        let e1 = _mm512_sub_ps(hi1, v1);

        let s0 = _mm512_fmadd_ps(
            _mm512_mul_ps(d0, d0),
            va,
            _mm512_mul_ps(_mm512_mul_ps(e0, e0), vb),
        );
        let s1 = _mm512_fmadd_ps(
            _mm512_mul_ps(d1, d1),
            va,
            _mm512_mul_ps(_mm512_mul_ps(e1, e1), vb),
        );
        acc += _mm512_reduce_min_ps(_mm512_min_ps(s0, s1));
    }
    acc
}

type ScoreBlockFn = fn(&CbPlanesData, &[f32], u32, u64, f32, Option<&[f32]>) -> f32;

#[inline]
fn pick_score_block_x32() -> ScoreBlockFn {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        let isa = active_cpu_isa();
        if isa >= CpuIsa::Avx512 {
            return |p, blk, bs, b, sg, ci| unsafe { score_block_x32_avx512(p, blk, bs, b, sg, ci) };
        }
        if isa == CpuIsa::Avx2 {
            return |p, blk, bs, b, sg, ci| unsafe { score_block_x32_avx2(p, blk, bs, b, sg, ci) };
        }
        if isa == CpuIsa::Avx1 {
            return |p, blk, bs, b, sg, ci| unsafe { score_block_x32_avx1(p, blk, bs, b, sg, ci) };
        }
    }
    score_block_x32_scalar
}

#[inline]
fn wide_argmin(soa: &[f32], k: u32, pair: u32, x: &[f32]) -> (u32, f32) {
    let ku = k as usize;
    let pu = pair as usize;
    let mut bd = f32::MAX;
    let mut best = 0u32;
    for c in 0..ku {
        let mut s = 0.0f32;
        for p in 0..pu {
            let d = soa[p * ku + c] - x[p];
            s += d * d;
        }
        if s < bd {
            bd = s;
            best = c as u32;
        }
    }
    (best, bd)
}

#[inline]
fn wide_argmin_list(soa: &[f32], k: u32, pair: u32, x: &[f32], cand: &[u16]) -> (u32, f32) {
    let ku = k as usize;
    let pu = pair as usize;
    let mut bd = f32::MAX;
    let mut best = 0u32;
    for &c16 in cand {
        let c = c16 as usize;
        let mut s = 0.0f32;
        for p in 0..pu {
            let d = soa[p * ku + c] - x[p];
            s += d * d;
        }
        if s < bd {
            bd = s;
            best = c as u32;
        }
    }
    (best, bd)
}

fn wide_planes(cb: &Codebook, var: u32) -> Vec<f32> {
    let k = cb.k as usize;
    let pair = cb.pair as usize;
    let mut out = vec![0.0f32; pair * k];
    for c in 0..cb.k {
        let ent = cb.entry(var, c);
        for p in 0..pair {
            out[p * k + (c as usize)] = ent[p];
        }
    }
    out
}

#[inline]
fn best_code(x: &[f32], cb: &Codebook, var: u32, wa: f64, wb: f64) -> (u32, f64) {
    let mut best = 0u32;
    let mut bd = f64::MAX;
    for j in 0..cb.k {
        let d = code_dist(x, cb.entry(var, j), cb.pair, wa, wb);
        if d < bd {
            bd = d;
            best = j;
        }
    }
    (best, bd)
}

fn refit_variant(
    cb: &mut Codebook,
    var: u32,
    samples: &[f32],
    weights: Option<&[f32]>,
    blocks: &[u32],
    items_per_block: u64,
    pair: u32,
    iters: u32,
) {
    let k = cb.k as usize;
    let pu = pair as usize;
    let ipb = items_per_block as usize;
    let chunk_blocks = (blocks.len() / rayon::current_num_threads().max(1)).clamp(64, 4096);

    for _ in 0..iters {
        let soa = if pair >= 4 {
            wide_planes(cb, var)
        } else {
            Vec::new()
        };

        let partials: Vec<(Vec<f64>, Vec<f64>)> = blocks
            .par_chunks(chunk_blocks)
            .map(|bchunk| {
                let mut acc = vec![0.0f64; k * pu];
                let mut cnt = vec![0.0f64; k];
                for &b in bchunk {
                    let base = (b as usize) * ipb;
                    for i in 0..ipb {
                        let item = base + i;
                        let x = &samples[item * pu..(item + 1) * pu];
                        let wt = weights.map_or(1.0f64, |w| w[item] as f64);
                        let c = if pair >= 4 {
                            wide_argmin(&soa, cb.k, pair, x).0 as usize
                        } else {
                            best_code(x, cb, var, wt, wt).0 as usize
                        };
                        for p in 0..pu {
                            acc[c * pu + p] += (x[p] as f64) * wt;
                        }
                        cnt[c] += wt;
                    }
                }
                (acc, cnt)
            })
            .collect();

        let mut acc = vec![0.0f64; k * pu];
        let mut cnt = vec![0.0f64; k];
        for (pa, pc) in &partials {
            for i in 0..acc.len() {
                acc[i] += pa[i];
            }
            for i in 0..k {
                cnt[i] += pc[i];
            }
        }

        let voff = (var as usize) * k * pu;
        let cent = &mut cb.v[voff..voff + k * pu];
        let mut shift = 0.0f64;
        for c in 0..k {
            if cnt[c] <= 0.0 {
                continue;
            }
            for p in 0..pu {
                let nv = (acc[c * pu + p] / cnt[c]) as f32;
                shift += (nv - cent[c * pu + p]).abs() as f64;
                cent[c * pu + p] = nv;
            }
        }
        if shift < 1e-7 {
            break;
        }
    }
}

/// Fits `spec.variants()` codebooks jointly via k-means++ initialization and Rayon-parallel EM.
pub fn fit_codebook(
    samples: &[f32],
    spec: &QuantSpec,
    weights: Option<&[f32]>,
    iters: u32,
    seed: u64,
) -> Codebook {
    let pair = spec.pair;
    let pu = pair as usize;
    let k = spec.lut_size();
    let nvar = spec.variants();
    let items_per_block = (spec.block / pair) as u64;
    let n_samples = samples.len() as u64;
    let n_items = n_samples / (pair as u64);

    let mut cb = Codebook {
        v: vec![0.0f32; (nvar as usize) * (k as usize) * pu],
        pair,
        variants: nvar,
        k,
    };
    if n_items == 0 || k == 0 || items_per_block == 0 {
        return cb;
    }

    if pair == 1 {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable_by(|a, b| a.total_cmp(b));
        for i in 0..k as usize {
            let idx = ((((i as f64) + 0.5) / (k as f64)) * (n_samples as f64)) as usize;
            cb.v[i] = sorted[idx.min(sorted.len() - 1)];
        }
    } else {
        let mut z = seed;
        cb.v[..pu].copy_from_slice(&samples[..pu]);
        let ni = n_items as usize;
        let mut d2 = vec![f64::MAX; ni];
        let chunk_sz = (ni / rayon::current_num_threads().max(1)).clamp(1024, 32768);

        for c in 1..k as usize {
            let last = cb.entry(0, (c - 1) as u32).to_vec();
            let chunk_sums: Vec<f64> = d2
                .par_chunks_mut(chunk_sz)
                .enumerate()
                .map(|(ci, dchunk)| {
                    let base = ci * chunk_sz;
                    let mut s = 0.0f64;
                    for (j, d2_j) in dchunk.iter_mut().enumerate() {
                        let idx = (base + j) * pu;
                        let d = code_dist(&samples[idx..idx + pu], &last, pair, 1.0, 1.0);
                        if d < *d2_j {
                            *d2_j = d;
                        }
                        s += *d2_j;
                    }
                    s
                })
                .collect();
            let tot: f64 = chunk_sums.into_iter().sum();
            let target = ((splitmix(&mut z) % 1_000_000) as f64) / 1e6 * tot;
            let mut cum = 0.0f64;
            let mut pick = ni - 1;
            for (i, &v) in d2.iter().enumerate() {
                cum += v;
                if cum >= target {
                    pick = i;
                    break;
                }
            }
            cb.v[c * pu..(c + 1) * pu].copy_from_slice(&samples[pick * pu..(pick + 1) * pu]);
        }
    }

    let n_blocks = n_items / items_per_block;
    if n_blocks == 0 {
        return cb;
    }
    let all: Vec<u32> = (0..n_blocks as u32).collect();
    refit_variant(&mut cb, 0, samples, weights, &all, items_per_block, pair, iters);
    if pair == 1 {
        cb.v[..k as usize].sort_unstable_by(|a, b| a.total_cmp(b));
    }
    if nvar == 1 {
        return cb;
    }

    let gap = if pair == 1 && k > 1 {
        let mut g = 0.0f64;
        for i in 1..k as usize {
            g += (cb.v[i] - cb.v[i - 1]) as f64;
        }
        g / ((k - 1) as f64)
    } else {
        let mut sd = 0.0f64;
        for &s in samples {
            sd += (s as f64) * (s as f64);
        }
        (sd / (n_samples as f64)).sqrt() / (k as f64).sqrt()
    };

    let seed_variant = |cb: &mut Codebook, v: u32, mult: f64| {
        let ku = cb.k as usize;
        for c in 0..ku {
            for p in 0..pu {
                let base_val = cb.v[c * pu + p];
                let delta = (gap * mult * if p == 0 { 1.0 } else { -1.0 }) as f32;
                cb.v[((v as usize) * ku + c) * pu + p] = base_val + delta;
            }
        }
    };
    let seed_octave = |cb: &mut Codebook, v: u32| {
        let ku = cb.k as usize;
        let m = ((v as f64) / (nvar as f64)).exp2() as f32;
        for c in 0..ku {
            for p in 0..pu {
                let base_val = cb.v[c * pu + p];
                cb.v[((v as usize) * ku + c) * pu + p] = base_val * m;
            }
        }
    };
    for v in 1..nvar {
        if spec.pow2_block_scale {
            seed_octave(&mut cb, v);
        } else {
            seed_variant(&mut cb, v, 0.5 * (v as f64));
        }
    }

    let ipb = items_per_block as usize;
    let nb = n_blocks as usize;
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); nvar as usize];
    let mut prev: Vec<usize> = vec![usize::MAX; nvar as usize];
    let em_rounds = 12u32;

    for _ in 0..em_rounds {
        for m in &mut members {
            m.clear();
        }
        let soas: Vec<Vec<f32>> = if pair >= 4 {
            (0..nvar).map(|v| wide_planes(&cb, v)).collect()
        } else {
            Vec::new()
        };

        let assignments: Vec<u32> = (0..nb)
            .into_par_iter()
            .map(|b| {
                let base = b * ipb;
                let mut best_v = 0u32;
                let mut best_e = f64::MAX;
                for v in 0..nvar {
                    let mut e = 0.0f64;
                    for i in 0..ipb {
                        let item = base + i;
                        let wt = weights.map_or(1.0f64, |w| w[item] as f64);
                        let x = &samples[item * pu..(item + 1) * pu];
                        if pair >= 4 {
                            let (_, d) = wide_argmin(&soas[v as usize], k, pair, x);
                            e += (d as f64) * wt;
                        } else {
                            let (_, d) = best_code(x, &cb, v, wt, wt);
                            e += d;
                        }
                    }
                    if e < best_e {
                        best_e = e;
                        best_v = v;
                    }
                }
                best_v
            })
            .collect();

        for (b, &v) in assignments.iter().enumerate() {
            members[v as usize].push(b as u32);
        }

        for v in 0..nvar {
            if members[v as usize].is_empty() {
                seed_variant(&mut cb, v, 0.25 * ((v + 1) as f64));
            } else {
                refit_variant(
                    &mut cb,
                    v,
                    samples,
                    weights,
                    &members[v as usize],
                    items_per_block,
                    pair,
                    6,
                );
            }
        }
        let now: Vec<usize> = members.iter().map(|m| m.len()).collect();
        if now == prev {
            break;
        }
        prev = now;
    }

    if pair == 1 {
        for v in 0..nvar as usize {
            let s = v * (k as usize);
            cb.v[s..s + (k as usize)].sort_unstable_by(|a, b| a.total_cmp(b));
        }
    }
    cb
}

/// Gathers per-block-normalised samples (and optional importance weights) from `[rows, cols]` matrix `w`.
pub fn collect_normalized_samples(
    w: &[f32],
    rows: u64,
    cols: u64,
    spec: &QuantSpec,
    max_samples: u64,
    col_importance: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let blk_sz = spec.block as usize;
    if blk_sz == 0 || cols == 0 || rows == 0 {
        return (Vec::new(), Vec::new());
    }
    let nblk_row = (cols as usize) / blk_sz;
    let total = rows * cols;
    let stride_rows = (total / max_samples.max(1)).max(1) as usize;
    let row_indices: Vec<usize> = (0..rows as usize).step_by(stride_rows).collect();
    let cs = cols as usize;
    let want_weights = col_importance.is_some();
    let pair = spec.pair as usize;

    let per_row: Vec<(Vec<f32>, Vec<f32>)> = row_indices
        .into_par_iter()
        .map(|r| {
            let row = &w[r * cs..(r + 1) * cs];
            let mut rmax = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > rmax {
                    rmax = a;
                }
            }
            if rmax <= 0.0 {
                return (Vec::new(), Vec::new());
            }
            let mut rout = Vec::with_capacity(nblk_row * blk_sz);
            let mut rwts = if want_weights {
                Vec::with_capacity(nblk_row * (blk_sz / pair))
            } else {
                Vec::new()
            };
            for b in 0..nblk_row {
                let blk = &row[b * blk_sz..(b + 1) * blk_sz];
                let mut bmax = 0.0f32;
                for &v in blk {
                    let a = v.abs();
                    if a > bmax {
                        bmax = a;
                    }
                }
                if bmax <= 0.0 {
                    continue;
                }
                for &v in blk {
                    rout.push(v / bmax);
                }
                if let Some(imp) = col_importance {
                    if pair == 1 {
                        for i in 0..blk_sz {
                            rwts.push(imp[b * blk_sz + i]);
                        }
                    } else {
                        for i in (0..blk_sz).step_by(pair) {
                            let mut s = 0.0f32;
                            for p in 0..pair {
                                s += imp[b * blk_sz + i + p];
                            }
                            rwts.push(s / (pair as f32));
                        }
                    }
                }
            }
            (rout, rwts)
        })
        .collect();

    let total_samples: usize = per_row.iter().map(|(s, _)| s.len()).sum();
    let total_wts: usize = per_row.iter().map(|(_, wt)| wt.len()).sum();
    let mut out = Vec::with_capacity(total_samples);
    let mut out_wts = Vec::with_capacity(total_wts);
    for (s, wt) in per_row {
        out.extend_from_slice(&s);
        out_wts.extend_from_slice(&wt);
    }
    (out, out_wts)
}

fn e4m3_nearest(x: f32, pow2_scale: bool) -> u8 {
    let mut best = 0u8;
    let mut bd = f32::MAX;
    for i in 0..256usize {
        if (i & 0x7F) == 0x7F {
            continue;
        }
        if pow2_scale {
            let e = (i >> 3) & 0xF;
            if e == 0 || e > 7 {
                continue;
            }
        }
        let d = (E4M3_LUT[i] - x).abs();
        if d < bd {
            bd = d;
            best = i as u8;
        }
    }
    best
}

pub fn project_codebook_e4m3(cb: &mut Codebook, pow2_scale: bool) {
    for f in &mut cb.v {
        *f = E4M3_LUT[e4m3_nearest(*f, pow2_scale) as usize];
    }
}

pub fn pack_codebook_e4m3_quads(cb: &Codebook) -> Vec<u32> {
    if cb.pair != 4 {
        return Vec::new();
    }
    let mut out = vec![0u32; (cb.variants as usize) * (cb.k as usize)];
    for v in 0..cb.variants {
        for c in 0..cb.k {
            let e = cb.entry(v, c);
            let mut w = 0u32;
            for p in 0..4 {
                w |= (e4m3_nearest(e[p], true) as u32) << (8 * p);
            }
            out[(v as usize) * (cb.k as usize) + (c as usize)] = w;
        }
    }
    out
}

pub fn unpack_codebook_e4m3_quads(packed: &[u32], variants: u32, k: u32) -> Codebook {
    let mut out = Codebook {
        v: vec![0.0f32; (variants as usize) * (k as usize) * 4],
        pair: 4,
        variants,
        k,
    };
    for v in 0..variants as usize {
        for c in 0..k as usize {
            let w = packed[v * (k as usize) + c];
            for p in 0..4 {
                out.v[(v * (k as usize) + c) * 4 + p] = E4M3_LUT[((w >> (8 * p)) & 0xFF) as usize];
            }
        }
    }
    out
}

#[derive(Clone, Debug, Default)]
pub struct CodebookSearch {
    pub pair: u32,
    pub k: u32,
    pub variants: u32,
    pub ent: Vec<f32>,
    pub start: Vec<u32>,
    pub cand: Vec<u16>,
}

impl CodebookSearch {
    pub const K_RANGE: f32 = 2.5f32;
    pub const K_CELLS: usize = 25;

    #[inline]
    pub fn ready(&self) -> bool {
        self.pair == 4 && !self.cand.is_empty()
    }
}

/// Builds exact 4D cell-list nearest-neighbor acceleration (`25^4 = 390,625` cells per variant),
/// parallelized over `(variant, i0, i1)` via Rayon.
pub fn build_codebook_search(cb: &Codebook) -> CodebookSearch {
    if cb.pair != 4 || cb.k == 0 || cb.k > 65535 || cb.variants == 0 {
        return CodebookSearch::default();
    }
    const G: usize = CodebookSearch::K_CELLS;
    let k = cb.k as usize;
    let v_cnt = cb.variants as usize;
    let w = 2.0f32 * CodebookSearch::K_RANGE / (G as f32);

    let mut ent = vec![0.0f32; v_cnt * 4 * k];
    for v in 0..cb.variants {
        for c in 0..cb.k {
            let e = cb.entry(v, c);
            for d in 0..4 {
                ent[((v as usize) * 4 + d) * k + (c as usize)] = e[d];
            }
        }
    }

    let ncell = G * G * G * G;

    // Precompute per-(variant, dim, cell_1d, entry) min/max squared distances.
    let per_variant_tables: Vec<(Vec<f32>, Vec<f32>)> = (0..v_cnt)
        .map(|v| {
            let mut dmin = vec![0.0f32; 4 * G * k];
            let mut dmax = vec![0.0f32; 4 * G * k];
            for d in 0..4 {
                for i in 0..G {
                    let a = -CodebookSearch::K_RANGE + (i as f32) * w;
                    let b = a + w;
                    for c in 0..k {
                        let e = ent[(v * 4 + d) * k + c];
                        let lo = if e < a {
                            a - e
                        } else if e > b {
                            e - b
                        } else {
                            0.0f32
                        };
                        let hi = (e - a).abs().max((e - b).abs());
                        dmin[(d * G + i) * k + c] = lo * lo;
                        dmax[(d * G + i) * k + c] = hi * hi;
                    }
                }
            }
            (dmin, dmax)
        })
        .collect();

    // Parallel over (v, i0, i1) -> v_cnt * 625 tasks, each producing 625 cell counts + candidates.
    let total_slices = v_cnt * G * G;
    let slice_results: Vec<(Vec<u32>, Vec<u16>)> = (0..total_slices)
        .into_par_iter()
        .map(|idx| {
            let v = idx / (G * G);
            let rem = idx % (G * G);
            let i0 = rem / G;
            let i1 = rem % G;
            let (ref dmin, ref dmax) = per_variant_tables[v];

            let n0 = &dmin[(0 * G + i0) * k..(0 * G + i0 + 1) * k];
            let x0 = &dmax[(0 * G + i0) * k..(0 * G + i0 + 1) * k];
            let n1 = &dmin[(G + i1) * k..(G + i1 + 1) * k];
            let x1 = &dmax[(G + i1) * k..(G + i1 + 1) * k];

            let mut amin = vec![0.0f32; k];
            let mut amax = vec![0.0f32; k];
            let mut bmin = vec![0.0f32; k];
            let mut bmax = vec![0.0f32; k];
            for c in 0..k {
                amin[c] = n0[c] + n1[c];
                amax[c] = x0[c] + x1[c];
            }

            let mut counts = Vec::with_capacity(G * G);
            let mut local_cand = Vec::with_capacity(G * G * 4);
            for i2 in 0..G {
                let n2 = &dmin[(2 * G + i2) * k..(2 * G + i2 + 1) * k];
                let x2 = &dmax[(2 * G + i2) * k..(2 * G + i2 + 1) * k];
                for c in 0..k {
                    bmin[c] = amin[c] + n2[c];
                    bmax[c] = amax[c] + x2[c];
                }
                for i3 in 0..G {
                    let n3 = &dmin[(3 * G + i3) * k..(3 * G + i3 + 1) * k];
                    let x3 = &dmax[(3 * G + i3) * k..(3 * G + i3 + 1) * k];
                    let mut r = f32::MAX;
                    for c in 0..k {
                        let d = bmax[c] + x3[c];
                        if d < r {
                            r = d;
                        }
                    }
                    let before = local_cand.len();
                    for c in 0..k {
                        if bmin[c] + n3[c] <= r {
                            local_cand.push(c as u16);
                        }
                    }
                    counts.push((local_cand.len() - before) as u32);
                }
            }
            (counts, local_cand)
        })
        .collect();

    let total_cand: usize = slice_results.iter().map(|(_, lc)| lc.len()).sum();
    if total_cand > 0xF000_0000usize {
        return CodebookSearch::default();
    }

    let mut start = vec![0u32; v_cnt * (ncell + 1)];
    let mut cand = Vec::with_capacity(total_cand);

    for v in 0..v_cnt {
        let st_off = v * (ncell + 1);
        let mut cell = 0usize;
        for i0 in 0..G {
            for i1 in 0..G {
                let sidx = (v * G + i0) * G + i1;
                let (ref counts, ref lc) = slice_results[sidx];
                let mut pos = cand.len();
                for &cnt in counts {
                    start[st_off + cell] = pos as u32;
                    pos += cnt as usize;
                    cell += 1;
                }
                cand.extend_from_slice(lc);
            }
        }
        start[st_off + ncell] = cand.len() as u32;
    }

    CodebookSearch {
        pair: 4,
        k: cb.k,
        variants: cb.variants,
        ent,
        start,
        cand,
    }
}

#[inline]
fn quad_nn(s: &CodebookSearch, var: u32, x: &[f32]) -> (u32, f32) {
    const G: usize = CodebookSearch::K_CELLS;
    let inv = (G as f32) / (2.0f32 * CodebookSearch::K_RANGE);
    let k = s.k as usize;
    let soa = &s.ent[(var as usize) * 4 * k..((var as usize) + 1) * 4 * k];
    let mut idx = [0usize; 4];
    for d in 0..4 {
        let i = ((x[d] + CodebookSearch::K_RANGE) * inv) as isize;
        if i < 0 || i >= (G as isize) {
            return wide_argmin(soa, s.k, 4, x);
        }
        idx[d] = i as usize;
    }
    let ncell = G * G * G * G;
    let st = &s.start[(var as usize) * (ncell + 1)..];
    let cell = (((idx[0] * G + idx[1]) * G + idx[2]) * G) + idx[3];
    let a = st[cell] as usize;
    let b = st[cell + 1] as usize;
    wide_argmin_list(soa, s.k, 4, x, &s.cand[a..b])
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct QuantizedMatrix {
    pub data: Vec<u8>,
    pub scales: Vec<u8>,
    pub rscales: Vec<u8>,
    pub rows: u64,
    pub cols: u64,
    pub spec: QuantSpec,
    pub variant_split: f64,
}

pub fn quantize_matrix(
    w: &[f32],
    rows: u64,
    cols: u64,
    spec: &QuantSpec,
    cb: &Codebook,
    col_importance: Option<&[f32]>,
    search: Option<&CodebookSearch>,
) -> Result<QuantizedMatrix, String> {
    if spec.block == 0 || cols % (spec.block as u64) != 0 {
        return Err("cols must be a multiple of block".into());
    }
    if spec.pair != cb.pair {
        return Err("codebook pair-ness does not match spec".into());
    }
    if spec.pair == 0 || spec.block % spec.pair != 0 {
        return Err("block must be a multiple of pair".into());
    }
    if cb.k != spec.lut_size() {
        return Err("codebook size != 2^code_bits".into());
    }
    if cb.variants != spec.variants() {
        return Err("codebook variants != 2^variant_bits".into());
    }
    if spec.scale_mant_bits != 0 && !spec.pow2_block_scale {
        return Err("scale_mant_bits needs pow2".into());
    }
    if spec.scale_mant_bits >= spec.scale_bits {
        return Err("scale_mant_bits >= scale_bits".into());
    }
    if spec.sign_bits > 1 {
        return Err("sign_bits must be 0 or 1".into());
    }
    if spec.rot_bits > 1 {
        return Err("rot_bits must be 0 or 1".into());
    }
    if spec.rot_bits != 0 && spec.pair != 4 {
        return Err("rot_bits is only implemented at pair 4".into());
    }
    let expected_w = (rows * cols) as usize;
    if w.len() < expected_w {
        return Err("weight buffer smaller than rows*cols".into());
    }
    if let Some(imp) = col_importance {
        if imp.len() < cols as usize {
            return Err("col_importance shorter than cols".into());
        }
    }

    let pair = spec.pair;
    let pu = pair as usize;
    let nblk_row = cols / (spec.block as u64);
    let codes_row = cols / (pair as u64);
    let items_per_block = (spec.block / pair) as u64;
    let smax = (1u32 << spec.scale_bits) - 1;
    let fbits = spec.block_field_bits();
    let vshift = spec.scale_bits + spec.sign_bits + spec.rot_bits;
    let ngrp = spec.transforms();

    let indexed = pair >= 4
        && search.is_some_and(|s| s.ready() && s.k == cb.k && s.variants == cb.variants);
    let soa: Vec<Vec<f32>> = if pair >= 4 && !indexed {
        (0..cb.variants).map(|v| wide_planes(cb, v)).collect()
    } else {
        Vec::new()
    };

    let data_len = ((rows * codes_row * (spec.code_bits as u64) + 7) / 8) as usize;
    let scales_len = ((rows * nblk_row * (fbits as u64) + 7) / 8) as usize;
    let rscale_stride = if spec.row_scale_f32 { 4usize } else { 2usize };
    let rscales_len = (rows as usize) * rscale_stride;

    let mut data = vec![0u8; data_len];
    let mut scales = vec![0u8; scales_len];
    let mut rscales = vec![0u8; rscales_len];

    let simd = blockquant_use_simd_enabled()
        && active_cpu_isa() >= CpuIsa::Avx1
        && pair == 2
        && cb.k == 32
        && items_per_block == 8;
    let planes = if simd { build_planes_data(cb) } else { Vec::new() };
    let score_blk = pick_score_block_x32();

    // Find smallest row grouping (1, 2, 4, or 8) where both `data` and `scales` start on exact byte boundaries.
    let row_data_bits = codes_row * (spec.code_bits as u64);
    let row_scale_bits = nblk_row * (fbits as u64);
    let align_rows: usize = [1usize, 2, 4, 8]
        .into_iter()
        .find(|&k| {
            (row_data_bits * (k as u64)) % 8 == 0 && (row_scale_bits * (k as u64)) % 8 == 0
        })
        .unwrap_or(8);

    let chunk_data_bytes = ((align_rows as u64) * row_data_bits / 8) as usize;
    let chunk_scale_bytes = ((align_rows as u64) * row_scale_bits / 8) as usize;
    let chunk_rscale_bytes = align_rows * rscale_stride;
    let cs = cols as usize;
    let pbias = block_scale_bias(spec);

    let quantize_chunk = |row_chunk: &[f32],
                          d_out: &mut [u8],
                          s_out: &mut [u8],
                          r_out: &mut [u8]|
     -> u64 {
        let nrows_c = row_chunk.len() / cs;
        let mut alt = 0u64;
        for r in 0..nrows_c {
            let row = &row_chunk[r * cs..(r + 1) * cs];
            let mut rmax = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > rmax {
                    rmax = a;
                }
            }
            let mut rscale = if rmax > 0.0 {
                if spec.pow2_block_scale {
                    rmax * (2.0f32).powi(-pbias)
                } else {
                    rmax / (smax as f32)
                }
            } else {
                0.0f32
            };
            if spec.row_scale_f32 {
                r_out[r * 4..(r + 1) * 4].copy_from_slice(&rscale.to_le_bytes());
            } else {
                let h = float_to_bf16(rscale);
                r_out[r * 2..(r + 1) * 2].copy_from_slice(&h.to_le_bytes());
                rscale = bf16_to_float(h);
            }

            for b in 0..nblk_row {
                let blk = &row[(b as usize) * (spec.block as usize)
                    ..((b as usize) + 1) * (spec.block as usize)];
                let mut bmax = 0.0f32;
                for &v in blk {
                    let a = v.abs();
                    if a > bmax {
                        bmax = a;
                    }
                }
                let mut best_s = 0u32;
                let mut best_v = 0u32;
                let mut best_g = 0u32;
                let mut best_err = f64::MAX;

                if bmax > 0.0 && rscale > 0.0 {
                    let ideal = (bmax as f64) / (rscale as f64);
                    let win = (ideal * 0.06).max(4.0);
                    let mut lo = if spec.pow2_block_scale {
                        0i32
                    } else {
                        ((ideal - win).floor() as i32).max(1)
                    };
                    let mut hi = if spec.pow2_block_scale {
                        smax as i32
                    } else {
                        (smax as i32).min((ideal + win).ceil() as i32)
                    };
                    if spec.pow2_block_scale {
                        let mut mid = 0u32;
                        let mut bd = f64::MAX;
                        for s in 0..=smax {
                            let d = (block_scale_from_code(s, spec) as f64 - ideal).abs();
                            if d < bd {
                                bd = d;
                                mid = s;
                            }
                        }
                        let step = 1i32 << spec.scale_mant_bits;
                        lo = 0.max((mid as i32) - step);
                        hi = (smax as i32).min((mid as i32) + step);
                    }

                    for v in 0..cb.variants {
                        for s in lo..=hi {
                            let bs = rscale * block_scale_from_code(s as u32, spec);
                            if bs <= 0.0 {
                                continue;
                            }
                            let inv = 1.0f32 / bs;
                            for g in 0..ngrp {
                                let sg = if (g & 1) != 0 { -inv } else { inv };
                                let rh = if (g & 2) != 0 { pu / 2 } else { 0 };
                                let e: f64 = if simd {
                                    let acc = score_blk(
                                        &planes[v as usize],
                                        blk,
                                        spec.block,
                                        b,
                                        sg,
                                        col_importance,
                                    );
                                    (acc as f64) * (bs as f64) * (bs as f64)
                                } else if pair >= 4 {
                                    let mut acc = 0.0f32;
                                    for i in 0..items_per_block as usize {
                                        let mut t = [0.0f32; K_MAX_PAIR];
                                        for p in 0..pu {
                                            t[p] = blk[i * pu + (p + rh) % pu] * sg;
                                        }
                                        let wt = match col_importance {
                                            Some(imp) => {
                                                let c0 = (b as usize) * (spec.block as usize) + i * pu;
                                                let mut sum = 0.0f32;
                                                for p in 0..pu {
                                                    sum += imp[c0 + p];
                                                }
                                                sum / (pair as f32)
                                            }
                                            None => 1.0f32,
                                        };
                                        let d = if indexed {
                                            quad_nn(search.unwrap(), v, &t[..4]).1
                                        } else {
                                            wide_argmin(&soa[v as usize], cb.k, pair, &t[..pu]).1
                                        };
                                        acc += d * wt;
                                    }
                                    (acc as f64) * (bs as f64) * (bs as f64)
                                } else {
                                    let mut acc = 0.0f64;
                                    for i in 0..items_per_block as usize {
                                        let mut t = [0.0f32; K_MAX_PAIR];
                                        for p in 0..pu {
                                            t[p] = blk[i * pu + (p + rh) % pu] * sg;
                                        }
                                        let c0 = (b as usize) * (spec.block as usize) + i * pu;
                                        let wa = col_importance.map_or(1.0f64, |imp| imp[c0] as f64);
                                        let wb = if pair == 2 {
                                            col_importance.map_or(wa, |imp| imp[c0 + 1] as f64)
                                        } else {
                                            wa
                                        };
                                        let (_, d) = best_code(&t[..pu], cb, v, wa, wb);
                                        acc += d * (bs as f64) * (bs as f64);
                                    }
                                    acc
                                };
                                if e < best_err {
                                    best_err = e;
                                    best_s = s as u32;
                                    best_v = v;
                                    best_g = g;
                                }
                            }
                        }
                    }
                }

                if best_v != 0 {
                    alt += 1;
                }
                pack_bits(
                    s_out,
                    (r as u64) * nblk_row + b,
                    fbits,
                    (best_v << vshift) | (best_g << spec.scale_bits) | best_s,
                );

                let mag = rscale * block_scale_from_code(best_s, spec);
                let bs = if (best_g & 1) != 0 { -mag } else { mag };
                let best_rh = if (best_g & 2) != 0 { pu / 2 } else { 0 };
                let code_base = (r as u64) * codes_row + b * items_per_block;

                if mag <= 0.0 {
                    for i in 0..items_per_block {
                        pack_bits(d_out, code_base + i, spec.code_bits, 0);
                    }
                    continue;
                }
                for i in 0..items_per_block as usize {
                    let mut t = [0.0f32; K_MAX_PAIR];
                    for p in 0..pu {
                        t[p] = blk[i * pu + (p + best_rh) % pu] / bs;
                    }
                    let c0 = (b as usize) * (spec.block as usize) + i * pu;
                    let wa = col_importance.map_or(1.0f64, |imp| imp[c0] as f64);
                    let wb = if pair == 2 {
                        col_importance.map_or(wa, |imp| imp[c0 + 1] as f64)
                    } else {
                        wa
                    };
                    let code = if pair >= 4 {
                        if indexed {
                            quad_nn(search.unwrap(), best_v, &t[..4]).0
                        } else {
                            wide_argmin(&soa[best_v as usize], cb.k, pair, &t[..pu]).0
                        }
                    } else {
                        best_code(&t[..pu], cb, best_v, wa, wb).0
                    };
                    pack_bits(d_out, code_base + (i as u64), spec.code_bits, code);
                }
            }
        }
        alt
    };

    let n_full_chunks = (rows as usize) / align_rows;
    let rem_rows = (rows as usize) % align_rows;
    let full_w_end = n_full_chunks * align_rows * cs;
    let full_d_end = n_full_chunks * chunk_data_bytes;
    let full_s_end = n_full_chunks * chunk_scale_bytes;
    let full_r_end = n_full_chunks * chunk_rscale_bytes;

    let (w_full, w_tail) = w[..expected_w].split_at(full_w_end);
    let (d_full, d_tail) = data.split_at_mut(full_d_end);
    let (s_full, s_tail) = scales.split_at_mut(full_s_end);
    let (r_full, r_tail) = rscales.split_at_mut(full_r_end);

    let mut used_alt = if n_full_chunks > 0 {
        w_full
            .par_chunks_exact(align_rows * cs)
            .zip(d_full.par_chunks_exact_mut(chunk_data_bytes))
            .zip(s_full.par_chunks_exact_mut(chunk_scale_bytes))
            .zip(r_full.par_chunks_exact_mut(chunk_rscale_bytes))
            .map(|(((wc, dc), sc), rc)| quantize_chunk(wc, dc, sc, rc))
            .sum()
    } else {
        0
    };

    if rem_rows > 0 {
        used_alt += quantize_chunk(w_tail, d_tail, s_tail, r_tail);
    }

    let nblocks_total = rows * nblk_row;
    let variant_split = if nblocks_total > 0 {
        (used_alt as f64) / (nblocks_total as f64)
    } else {
        0.0
    };

    Ok(QuantizedMatrix {
        data,
        scales,
        rscales,
        rows,
        cols,
        spec: *spec,
        variant_split,
    })
}

pub fn dequantize_matrix(
    q: &QuantizedMatrix,
    cb: &Codebook,
    out: &mut [f32],
) -> Result<(), String> {
    let spec = &q.spec;
    if cb.k != spec.lut_size() {
        return Err("codebook size mismatch".into());
    }
    if cb.variants != spec.variants() {
        return Err("codebook variant mismatch".into());
    }
    let expected = (q.rows * q.cols) as usize;
    if out.len() < expected {
        return Err("output buffer too small".into());
    }
    if expected == 0 {
        return Ok(());
    }

    let pair = spec.pair;
    let pu = pair as usize;
    let nblk_row = q.cols / (spec.block as u64);
    let codes_row = q.cols / (pair as u64);
    let items_per_block = (spec.block / pair) as u64;
    let fbits = spec.block_field_bits();
    let smask = (1u32 << spec.scale_bits) - 1;
    let cs = q.cols as usize;

    out[..expected]
        .par_chunks_exact_mut(cs)
        .enumerate()
        .for_each(|(r, orow)| {
            let ru = r as u64;
            let rscale = if spec.row_scale_f32 {
                f32::from_le_bytes(q.rscales[r * 4..(r + 1) * 4].try_into().unwrap())
            } else {
                let h = u16::from_le_bytes(q.rscales[r * 2..(r + 1) * 2].try_into().unwrap());
                bf16_to_float(h)
            };
            for b in 0..nblk_row {
                let field = unpack_bits(&q.scales, ru * nblk_row + b, fbits);
                let s = field & smask;
                let g = (field >> spec.scale_bits) & (spec.transforms() - 1);
                let v = (field >> (spec.scale_bits + spec.sign_bits + spec.rot_bits))
                    .min(cb.variants - 1);
                let bs = rscale
                    * block_scale_from_code(s, spec)
                    * if (g & 1) != 0 { -1.0f32 } else { 1.0f32 };
                let rh = if (g & 2) != 0 { pu / 2 } else { 0 };
                let code_base = ru * codes_row + b * items_per_block;
                let ob = &mut orow[(b as usize) * (spec.block as usize)
                    ..((b as usize) + 1) * (spec.block as usize)];
                for i in 0..items_per_block as usize {
                    let c = unpack_bits(&q.data, code_base + (i as u64), spec.code_bits);
                    let e = cb.entry(v, c);
                    for p in 0..pu {
                        ob[i * pu + p] = bs * e[(p + rh) % pu];
                    }
                }
            }
        });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_e4m3_quads_and_quantize_pair2() {
        let spec = expert_quant_spec(AffQuant::Q2P875 as u32);
        let mut cb = Codebook {
            pair: 2,
            variants: 4,
            k: 32,
            v: vec![0.0; 4 * 32 * 2],
        };
        for v in 0..4u32 {
            for c in 0..32u32 {
                let idx = ((v * 32 + c) * 2) as usize;
                cb.v[idx] = (c as f32 - 15.5) * (0.04 + 0.01 * (v as f32));
                cb.v[idx + 1] = (15.5 - c as f32) * (0.03 + 0.01 * (v as f32));
            }
        }
        let rows = 8u64;
        let cols = 64u64;
        let w: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (i as f32 * 0.41).cos())
            .collect();

        blockquant_use_simd(false);
        let q_ref = quantize_matrix(&w, rows, cols, &spec, &cb, None, None).unwrap();
        blockquant_use_simd(true);

        let hw = aff_core::hw_max_cpu_isa();
        for tier in 0..=(hw as i32) {
            aff_core::set_cpu_isa_override(tier);
            let q_got = quantize_matrix(&w, rows, cols, &spec, &cb, None, None).unwrap();
            assert_eq!(q_got.data, q_ref.data);
            assert_eq!(q_got.scales, q_ref.scales);
            assert_eq!(q_got.rscales, q_ref.rscales);
        }
        aff_core::set_cpu_isa_override(-1);

        let mut deq = vec![0.0f32; w.len()];
        dequantize_matrix(&q_ref, &cb, &mut deq).unwrap();
        assert!(deq.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fit_codebook_and_q4_search_parity() {
        let spec = expert_quant_spec(AffQuant::Q2P875Q4 as u32);
        let rows = 32u64;
        let cols = 64u64;
        let w: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let (samples, _) = collect_normalized_samples(&w, rows, cols, &spec, 4096, None);
        assert!(!samples.is_empty());

        let mut small_spec = spec;
        small_spec.code_bits = 5; // k = 32 for fast unit test
        let mut cb = fit_codebook(&samples, &small_spec, None, 10, 1);
        project_codebook_e4m3(&mut cb, true);
        let packed = pack_codebook_e4m3_quads(&cb);
        let unpacked = unpack_codebook_e4m3_quads(&packed, cb.variants, cb.k);
        assert_eq!(cb.v, unpacked.v);

        let search = build_codebook_search(&cb);
        assert!(search.ready());

        let q_brute = quantize_matrix(&w, rows, cols, &small_spec, &cb, None, None).unwrap();
        let q_idx = quantize_matrix(&w, rows, cols, &small_spec, &cb, None, Some(&search)).unwrap();
        assert_eq!(q_brute.data, q_idx.data);
        assert_eq!(q_brute.scales, q_idx.scales);
        assert_eq!(q_brute.rscales, q_idx.rscales);
    }
}
