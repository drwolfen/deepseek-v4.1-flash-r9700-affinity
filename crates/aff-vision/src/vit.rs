//! 32-layer DeepSeek ViT encoder with parallel SafeTensors shard loading,
//! K-tiled Rayon-parallel BF16 GEMM, zero-alloc 32-layer loop scratch, and
//! Rayon-parallel 3x3 pixel unshuffle & token packaging.

use crate::image_decode::{base64_decode, decode_image_bytes, DecodedImage, ImageDecodeError};
use aff_core::{active_cpu_isa, CpuIsa};
use aff_quant::bf16_to_float;
use aff_safetensors::{load_safetensors_index, SafeTensorsFile, StDType, StError, StTensor};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VisionError {
    #[error("safetensors error: {0}")]
    Safetensors(#[from] StError),
    #[error("image decode error: {0}")]
    Decode(#[from] ImageDecodeError),
    #[error("{0}")]
    Invalid(String),
}

#[inline]
fn bf16_at(bytes: &[u8], idx: usize) -> f32 {
    let p = idx * 2;
    bf16_to_float(u16::from_le_bytes([bytes[p], bytes[p + 1]]))
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Standard normal CDF approximation using `erff` parity (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
fn gelu(x: f32) -> f32 {
    // Abramowitz & Stegun / libm erf via pure Rust polynomial or libm?
    // Use high-accuracy rational erf approximation (< 1.5e-7 error, matches std::erff to ~1e-7).
    0.5f32 * x * (1.0f32 + erff_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn erff_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    (sign * y) as f32
}

fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn dot_f32_avx1(a: *const f32, b: *const f32, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
        i += 8;
    }
    let h4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
    let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
    let mut s = _mm_cvtss_f32(h1);
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let h4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
    let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
    let mut s = _mm_cvtss_f32(h1);
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn dot_f32_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va = _mm512_loadu_ps(a.add(i));
        let vb = _mm512_loadu_ps(b.add(i));
        acc = _mm512_fmadd_ps(va, vb, acc);
        i += 16;
    }
    let mut s = _mm512_reduce_add_ps(acc);
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

#[inline]
fn dot_f32_dispatch(isa: CpuIsa, a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        if isa >= CpuIsa::Avx512 {
            return dot_f32_avx512(a.as_ptr(), b.as_ptr(), n);
        }
        if isa == CpuIsa::Avx2 {
            return dot_f32_avx2(a.as_ptr(), b.as_ptr(), n);
        }
        if isa == CpuIsa::Avx1 {
            return dot_f32_avx1(a.as_ptr(), b.as_ptr(), n);
        }
    }
    let _ = isa;
    dot_f32_scalar(&a[..n], &b[..n])
}

fn weighted_v_accum_scalar(
    row: &[f32],
    inv_sum: f32,
    v_base: &[f32],
    d_stride: usize,
    n: usize,
    hd: usize,
    ao: &mut [f32],
) {
    for j in 0..n {
        let p = row[j] * inv_sum;
        let vj = &v_base[j * d_stride..j * d_stride + hd];
        for c in 0..hd {
            ao[c] += p * vj[c];
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn weighted_v_accum_avx1(
    row: *const f32,
    inv_sum: f32,
    v_base: *const f32,
    d_stride: usize,
    n: usize,
    hd: usize,
    ao: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    for j in 0..n {
        let ps = *row.add(j) * inv_sum;
        let pv = _mm256_set1_ps(ps);
        let vj = v_base.add(j * d_stride);
        let mut c = 0usize;
        while c + 8 <= hd {
            let a = _mm256_add_ps(_mm256_loadu_ps(ao.add(c)), _mm256_mul_ps(pv, _mm256_loadu_ps(vj.add(c))));
            _mm256_storeu_ps(ao.add(c), a);
            c += 8;
        }
        while c < hd {
            *ao.add(c) += ps * *vj.add(c);
            c += 1;
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weighted_v_accum_avx2(
    row: *const f32,
    inv_sum: f32,
    v_base: *const f32,
    d_stride: usize,
    n: usize,
    hd: usize,
    ao: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    for j in 0..n {
        let ps = *row.add(j) * inv_sum;
        let pv = _mm256_set1_ps(ps);
        let vj = v_base.add(j * d_stride);
        let mut c = 0usize;
        while c + 8 <= hd {
            let a = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(c)), _mm256_loadu_ps(ao.add(c)));
            _mm256_storeu_ps(ao.add(c), a);
            c += 8;
        }
        while c < hd {
            *ao.add(c) += ps * *vj.add(c);
            c += 1;
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn weighted_v_accum_avx512(
    row: *const f32,
    inv_sum: f32,
    v_base: *const f32,
    d_stride: usize,
    n: usize,
    hd: usize,
    ao: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    for j in 0..n {
        let ps = *row.add(j) * inv_sum;
        let pv = _mm512_set1_ps(ps);
        let vj = v_base.add(j * d_stride);
        let mut c = 0usize;
        while c + 16 <= hd {
            let a = _mm512_fmadd_ps(pv, _mm512_loadu_ps(vj.add(c)), _mm512_loadu_ps(ao.add(c)));
            _mm512_storeu_ps(ao.add(c), a);
            c += 16;
        }
        while c < hd {
            *ao.add(c) += ps * *vj.add(c);
            c += 1;
        }
    }
}

#[inline]
fn weighted_v_accum_dispatch(
    isa: CpuIsa,
    row: &[f32],
    inv_sum: f32,
    v_base: &[f32],
    d_stride: usize,
    n: usize,
    hd: usize,
    ao: &mut [f32],
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        if isa >= CpuIsa::Avx512 {
            weighted_v_accum_avx512(row.as_ptr(), inv_sum, v_base.as_ptr(), d_stride, n, hd, ao.as_mut_ptr());
            return;
        }
        if isa == CpuIsa::Avx2 {
            weighted_v_accum_avx2(row.as_ptr(), inv_sum, v_base.as_ptr(), d_stride, n, hd, ao.as_mut_ptr());
            return;
        }
        if isa == CpuIsa::Avx1 {
            weighted_v_accum_avx1(row.as_ptr(), inv_sum, v_base.as_ptr(), d_stride, n, hd, ao.as_mut_ptr());
            return;
        }
    }
    let _ = isa;
    weighted_v_accum_scalar(row, inv_sum, v_base, d_stride, n, hd, ao);
}

const GEMM_RB: usize = 8;
const GEMM_KC: usize = 256;
const GEMM_NB: usize = 16;

fn gemm_nt_tile_scalar(
    w_bytes: &[u8],
    x: &[f32],
    k0: usize,
    kn: usize,
    r0: usize,
    nr: usize,
    c_total: usize,
    r_total: usize,
    out_tile: &mut [f32],
) {
    for kk in 0..kn {
        let xk = &x[(k0 + kk) * c_total..(k0 + kk + 1) * c_total];
        let ok = &mut out_tile[kk * r_total + r0..kk * r_total + r0 + nr];
        for v in ok.iter_mut() {
            *v = 0.0;
        }
        let mut c0 = 0usize;
        while c0 < c_total {
            let c1 = (c0 + GEMM_KC).min(c_total);
            for r in 0..nr {
                let wr_off = (r0 + r) * c_total;
                let mut acc = 0.0f32;
                for c in c0..c1 {
                    acc += bf16_at(w_bytes, wr_off + c) * xk[c];
                }
                ok[r] += acc;
            }
            c0 = c1;
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn gemm_nt_tile_avx1(
    w_bytes: *const u8,
    x: *const f32,
    k0: usize,
    kn: usize,
    r0: usize,
    nr: usize,
    c_total: usize,
    r_total: usize,
    out_tile: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let zero = _mm_setzero_si128();
    let mut c0 = 0usize;
    while c0 < c_total {
        let c1 = (c0 + GEMM_KC).min(c_total);
        let first_k = c0 == 0;
        for kk in 0..kn {
            let xk = x.add((k0 + kk) * c_total);
            let mut acc = [_mm256_setzero_ps(); GEMM_RB];
            let mut c = c0;
            while c + 8 <= c1 {
                let xv = _mm256_loadu_ps(xk.add(c));
                for r in 0..nr {
                    let wr = w_bytes.add(((r0 + r) * c_total + c) * 2) as *const __m128i;
                    let h = _mm_loadu_si128(wr);
                    let lo = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, h));
                    let hi = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, h));
                    let wv = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
                    acc[r] = _mm256_add_ps(acc[r], _mm256_mul_ps(wv, xv));
                }
                c += 8;
            }
            let ok = out_tile.add(kk * r_total + r0);
            for r in 0..nr {
                let h4 = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));
                let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
                let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
                let mut s = _mm_cvtss_f32(h1);
                let wr_base = (r0 + r) * c_total;
                let mut cc = c;
                while cc < c1 {
                    let b = *w_bytes.add((wr_base + cc) * 2) as u16
                        | ((*w_bytes.add((wr_base + cc) * 2 + 1) as u16) << 8);
                    s += f32::from_bits((b as u32) << 16) * *xk.add(cc);
                    cc += 1;
                }
                if first_k {
                    *ok.add(r) = s;
                } else {
                    *ok.add(r) += s;
                }
            }
        }
        c0 = c1;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_nt_tile_avx2(
    w_bytes: *const u8,
    x: *const f32,
    k0: usize,
    kn: usize,
    r0: usize,
    nr: usize,
    c_total: usize,
    r_total: usize,
    out_tile: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let mut c0 = 0usize;
    while c0 < c_total {
        let c1 = (c0 + GEMM_KC).min(c_total);
        let first_k = c0 == 0;
        for kk in 0..kn {
            let xk = x.add((k0 + kk) * c_total);
            let mut acc = [_mm256_setzero_ps(); GEMM_RB];
            let mut c = c0;
            while c + 8 <= c1 {
                let xv = _mm256_loadu_ps(xk.add(c));
                for r in 0..nr {
                    let wr = w_bytes.add(((r0 + r) * c_total + c) * 2) as *const __m128i;
                    let h = _mm_loadu_si128(wr);
                    let wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                    acc[r] = _mm256_fmadd_ps(wv, xv, acc[r]);
                }
                c += 8;
            }
            let ok = out_tile.add(kk * r_total + r0);
            for r in 0..nr {
                let h4 = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));
                let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
                let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
                let mut s = _mm_cvtss_f32(h1);
                let wr_base = (r0 + r) * c_total;
                let mut cc = c;
                while cc < c1 {
                    let b = *w_bytes.add((wr_base + cc) * 2) as u16
                        | ((*w_bytes.add((wr_base + cc) * 2 + 1) as u16) << 8);
                    s += f32::from_bits((b as u32) << 16) * *xk.add(cc);
                    cc += 1;
                }
                if first_k {
                    *ok.add(r) = s;
                } else {
                    *ok.add(r) += s;
                }
            }
        }
        c0 = c1;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn gemm_nt_tile_avx512(
    w_bytes: *const u8,
    x: *const f32,
    k0: usize,
    kn: usize,
    r0: usize,
    nr: usize,
    c_total: usize,
    r_total: usize,
    out_tile: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let mut c0 = 0usize;
    while c0 < c_total {
        let c1 = (c0 + GEMM_KC).min(c_total);
        let first_k = c0 == 0;
        for kk in 0..kn {
            let xk = x.add((k0 + kk) * c_total);
            let mut acc = [_mm512_setzero_ps(); GEMM_RB];
            let mut c = c0;
            while c + 16 <= c1 {
                let xv = _mm512_loadu_ps(xk.add(c));
                for r in 0..nr {
                    let wr = w_bytes.add(((r0 + r) * c_total + c) * 2) as *const __m256i;
                    let h = _mm256_loadu_si256(wr);
                    let wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
                    acc[r] = _mm512_fmadd_ps(wv, xv, acc[r]);
                }
                c += 16;
            }
            let ok = out_tile.add(kk * r_total + r0);
            for r in 0..nr {
                let mut s = _mm512_reduce_add_ps(acc[r]);
                let wr_base = (r0 + r) * c_total;
                let mut cc = c;
                while cc < c1 {
                    let b = *w_bytes.add((wr_base + cc) * 2) as u16
                        | ((*w_bytes.add((wr_base + cc) * 2 + 1) as u16) << 8);
                    s += f32::from_bits((b as u32) << 16) * *xk.add(cc);
                    cc += 1;
                }
                if first_k {
                    *ok.add(r) = s;
                } else {
                    *ok.add(r) += s;
                }
            }
        }
        c0 = c1;
    }
}

/// K-tiled Rayon-parallel `out[k * R + r] = dot(W[r, :], X[k, :])`.
/// `W` is `[R, C]` BF16 bytes, `X` is `[N, C]` f32, `out` is `[N, R]` f32.
fn gemm_nt(w_bytes: &[u8], x: &[f32], n: usize, r_total: usize, c_total: usize, out: &mut [f32]) {
    if n == 0 || r_total == 0 || c_total == 0 {
        return;
    }
    let isa = active_cpu_isa();
    let nrb = r_total.div_ceil(GEMM_RB);
    // Parallelize over N-blocks (each chunk of GEMM_NB rows of X -> disjoint out rows!).
    out[..n * r_total]
        .par_chunks_mut(GEMM_NB * r_total)
        .enumerate()
        .for_each(|(kb, out_chunk)| {
            let k0 = kb * GEMM_NB;
            let kn = out_chunk.len() / r_total;
            for rb in 0..nrb {
                let r0 = rb * GEMM_RB;
                let nr = (r_total - r0).min(GEMM_RB);
                #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
                unsafe {
                    if isa >= CpuIsa::Avx512 {
                        gemm_nt_tile_avx512(
                            w_bytes.as_ptr(),
                            x.as_ptr(),
                            k0,
                            kn,
                            r0,
                            nr,
                            c_total,
                            r_total,
                            out_chunk.as_mut_ptr(),
                        );
                        continue;
                    }
                    if isa == CpuIsa::Avx2 {
                        gemm_nt_tile_avx2(
                            w_bytes.as_ptr(),
                            x.as_ptr(),
                            k0,
                            kn,
                            r0,
                            nr,
                            c_total,
                            r_total,
                            out_chunk.as_mut_ptr(),
                        );
                        continue;
                    }
                    if isa == CpuIsa::Avx1 {
                        gemm_nt_tile_avx1(
                            w_bytes.as_ptr(),
                            x.as_ptr(),
                            k0,
                            kn,
                            r0,
                            nr,
                            c_total,
                            r_total,
                            out_chunk.as_mut_ptr(),
                        );
                        continue;
                    }
                }
                let _ = isa;
                gemm_nt_tile_scalar(w_bytes, x, k0, kn, r0, nr, c_total, r_total, out_chunk);
            }
        });
}

#[derive(Clone)]
struct LocatedTensor {
    shard_idx: usize,
    tensor: StTensor,
}

#[derive(Clone)]
struct ViTBlockWeights {
    norm1_w: LocatedTensor,
    attn_wqkv_w: LocatedTensor,
    attn_wqkv_b: LocatedTensor,
    attn_wo_w: LocatedTensor,
    attn_wo_b: LocatedTensor,
    norm2_w: LocatedTensor,
    mlp_w1_w: LocatedTensor,
    mlp_w2_w: LocatedTensor,
}

struct ViTWeights {
    patch_proj_w: LocatedTensor,
    patch_proj_b: LocatedTensor,
    blocks: Vec<ViTBlockWeights>,
    final_norm_w: LocatedTensor,
    aligner_w1_w: LocatedTensor,
    aligner_w1_b: LocatedTensor,
    aligner_w2_w: LocatedTensor,
    aligner_w2_b: LocatedTensor,
    image_start: LocatedTensor,
    image_end: LocatedTensor,
    image_newline: LocatedTensor,
}

struct AttnScratch {
    s: Vec<f32>,
    acc: Vec<f32>,
}

/// Raw pointer and BF16 element count for a single mmapped ViT weight tensor.
///
/// # Safety
/// The pointer remains valid only as long as the parent [`ViT`] is alive.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ViTTensorView {
    pub ptr: *const u16,
    pub elems: usize,
}

/// Raw BF16 weight views for one ViT transformer block.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ViTBlockWeightsView {
    pub norm1_w: ViTTensorView,
    pub wqkv_w: ViTTensorView,
    pub wqkv_b: ViTTensorView,
    pub wo_w: ViTTensorView,
    pub wo_b: ViTTensorView,
    pub norm2_w: ViTTensorView,
    pub mlp_w1_w: ViTTensorView,
    pub mlp_w2_w: ViTTensorView,
}

/// Raw BF16 weight views for all 266 mmapped DeepSeek ViT tensors.
///
/// # Safety
/// All pointers borrow from the parent [`ViT`]'s mmapped SafeTensors shards and
/// must not outlive it.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct ViTWeightsView {
    pub patch_w: ViTTensorView,
    pub patch_b: ViTTensorView,
    pub blocks: [ViTBlockWeightsView; 32],
    pub post_norm_w: ViTTensorView,
    pub align_w1_w: ViTTensorView,
    pub align_w1_b: ViTTensorView,
    pub align_w2_w: ViTTensorView,
    pub align_w2_b: ViTTensorView,
    pub image_start: ViTTensorView,
    pub image_end: ViTTensorView,
    pub image_nl: ViTTensorView,
}

/// 32-layer DeepSeek ViT visual encoder.
pub struct ViT {
    shards: Vec<SafeTensorsFile>,
    weights: ViTWeights,
}

struct TensorSpec {
    name: String,
    min_elems: usize,
}

fn required_vit_tensor_specs() -> Vec<TensorSpec> {
    let mut specs = Vec::with_capacity(266);
    let mut push = |name: String, min_elems: usize| {
        specs.push(TensorSpec { name, min_elems });
    };
    push("vision.patch_embed.proj.weight".into(), 1024 * 588);
    push("vision.patch_embed.proj.bias".into(), 1024);
    for i in 0..32usize {
        let p = format!("vision.blocks.{i}.");
        push(format!("{p}norm1.weight"), 1024);
        push(format!("{p}attn.wqkv.weight"), 3072 * 1024);
        push(format!("{p}attn.wqkv.bias"), 3072);
        push(format!("{p}attn.wo.weight"), 1024 * 1024);
        push(format!("{p}attn.wo.bias"), 1024);
        push(format!("{p}norm2.weight"), 1024);
        push(format!("{p}mlp.w1.weight"), 5632 * 1024);
        push(format!("{p}mlp.w2.weight"), 1024 * 2816);
    }
    push("vision.norm.weight".into(), 1024);
    push("aligner.w1.weight".into(), 5120 * 9216);
    push("aligner.w1.bias".into(), 5120);
    push("aligner.w2.weight".into(), 5120 * 5120);
    push("aligner.w2.bias".into(), 5120);
    push("image_start".into(), 5120);
    push("image_end".into(), 5120);
    push("image_newline".into(), 5120);
    specs
}

fn validate_bf16_tensor(st: &SafeTensorsFile, name: &str, min_elems: usize) -> Result<StTensor, VisionError> {
    let t = st
        .find(name)
        .ok_or_else(|| VisionError::Invalid(format!("missing tensor {name}")))?;
    if t.dtype != StDType::BF16 || (t.nbytes as usize) < min_elems * 2 {
        return Err(VisionError::Invalid(format!(
            "tensor {name} has unexpected dtype/size"
        )));
    }
    Ok(t.clone())
}

fn open_legacy_two_shards(dir: &Path) -> Result<Vec<SafeTensorsFile>, VisionError> {
    let s1_path = dir.join("model-00001-of-00048.safetensors");
    let s2_path = dir.join("model-00002-of-00048.safetensors");
    let (r1, r2) = rayon::join(
        || SafeTensorsFile::open(&s1_path),
        || SafeTensorsFile::open(&s2_path),
    );
    Ok(vec![r1?, r2?])
}

fn open_vit_shards(dir: &Path, specs: &[TensorSpec]) -> Result<(Vec<SafeTensorsFile>, Option<Vec<usize>>), VisionError> {
    let standalone = dir.join("vision.safetensors");
    if standalone.is_file() {
        let st = SafeTensorsFile::open(&standalone)?;
        let has_image_tokens = st.find("image_start").is_some()
            && st.find("image_end").is_some()
            && st.find("image_newline").is_some();
        if has_image_tokens {
            return Ok((vec![st], None));
        }
        let s2_path = dir.join("model-00002-of-00048.safetensors");
        if s2_path.is_file() {
            let s2 = SafeTensorsFile::open(&s2_path)?;
            return Ok((vec![st, s2], None));
        }
        return Ok((vec![st], None));
    }

    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let weight_map = load_safetensors_index(&idx_path)?;
        let mut unique_shards = BTreeSet::new();
        let mut spec_shards = Vec::with_capacity(specs.len());
        let mut index_complete = true;

        for spec in specs {
            if let Some(rel) = weight_map.get(&spec.name) {
                if dir.join(rel).is_file() {
                    unique_shards.insert(rel.clone());
                    spec_shards.push(rel.clone());
                } else {
                    index_complete = false;
                    break;
                }
            } else {
                index_complete = false;
                break;
            }
        }

        if index_complete {
            let shard_list: Vec<String> = unique_shards.into_iter().collect();
            let shard_idx_map: HashMap<&str, usize> = shard_list
                .iter()
                .enumerate()
                .map(|(i, rel)| (rel.as_str(), i))
                .collect();
            let shards = shard_list
                .par_iter()
                .map(|rel| SafeTensorsFile::open(dir.join(rel)))
                .collect::<Result<Vec<_>, _>>()?;
            let mapped_indices: Vec<usize> = spec_shards
                .iter()
                .map(|rel| shard_idx_map[rel.as_str()])
                .collect();
            return Ok((shards, Some(mapped_indices)));
        }

        // Fall back to canonical 2-shard layout if present alongside a partial checkpoint dir.
        let s1 = dir.join("model-00001-of-00048.safetensors");
        let s2 = dir.join("model-00002-of-00048.safetensors");
        if s1.is_file() && s2.is_file() {
            return Ok((open_legacy_two_shards(dir)?, None));
        }
    }

    Ok((open_legacy_two_shards(dir)?, None))
}

impl ViT {
    /// Returns the number of SafeTensors shard files opened for this ViT instance.
    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    fn tensor_bytes(&self, lt: &LocatedTensor) -> &[u8] {
        self.shards[lt.shard_idx].tensor_bytes(&lt.tensor)
    }

    #[inline]
    fn tensor_view(&self, lt: &LocatedTensor) -> ViTTensorView {
        let bytes = self.tensor_bytes(lt);
        ViTTensorView {
            ptr: bytes.as_ptr() as *const u16,
            elems: bytes.len() / 2,
        }
    }

    /// Returns raw BF16 pointers and element counts for all 266 mmapped ViT tensors.
    pub fn weights_view(&self) -> ViTWeightsView {
        let empty = ViTTensorView {
            ptr: std::ptr::null(),
            elems: 0,
        };
        let mut blocks = [ViTBlockWeightsView {
            norm1_w: empty,
            wqkv_w: empty,
            wqkv_b: empty,
            wo_w: empty,
            wo_b: empty,
            norm2_w: empty,
            mlp_w1_w: empty,
            mlp_w2_w: empty,
        }; 32];
        for (dst, src) in blocks.iter_mut().zip(self.weights.blocks.iter()) {
            *dst = ViTBlockWeightsView {
                norm1_w: self.tensor_view(&src.norm1_w),
                wqkv_w: self.tensor_view(&src.attn_wqkv_w),
                wqkv_b: self.tensor_view(&src.attn_wqkv_b),
                wo_w: self.tensor_view(&src.attn_wo_w),
                wo_b: self.tensor_view(&src.attn_wo_b),
                norm2_w: self.tensor_view(&src.norm2_w),
                mlp_w1_w: self.tensor_view(&src.mlp_w1_w),
                mlp_w2_w: self.tensor_view(&src.mlp_w2_w),
            };
        }
        ViTWeightsView {
            patch_w: self.tensor_view(&self.weights.patch_proj_w),
            patch_b: self.tensor_view(&self.weights.patch_proj_b),
            blocks,
            post_norm_w: self.tensor_view(&self.weights.final_norm_w),
            align_w1_w: self.tensor_view(&self.weights.aligner_w1_w),
            align_w1_b: self.tensor_view(&self.weights.aligner_w1_b),
            align_w2_w: self.tensor_view(&self.weights.aligner_w2_w),
            align_w2_b: self.tensor_view(&self.weights.aligner_w2_b),
            image_start: self.tensor_view(&self.weights.image_start),
            image_end: self.tensor_view(&self.weights.image_end),
            image_nl: self.tensor_view(&self.weights.image_newline),
        }
    }

    /// Loads ViT weights from `vision.safetensors`, `model.safetensors.index.json`,
    /// or the legacy `model-00001`/`00002-of-00048.safetensors` two-shard layout.
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<Self, VisionError> {
        let dir = model_dir.as_ref();
        let specs = required_vit_tensor_specs();
        let (shards, mapped_indices) = open_vit_shards(dir, &specs)?;
        if shards.len() <= 2 {
            for s in &shards {
                s.advise_willneed();
            }
        }

        let mut located = Vec::with_capacity(specs.len());
        for (i, spec) in specs.iter().enumerate() {
            let shard_idx = if let Some(ref map) = mapped_indices {
                map[i]
            } else {
                shards
                    .iter()
                    .position(|st| st.find(&spec.name).is_some())
                    .ok_or_else(|| VisionError::Invalid(format!("missing tensor {}", spec.name)))?
            };
            let tensor = validate_bf16_tensor(&shards[shard_idx], &spec.name, spec.min_elems)?;
            located.push(LocatedTensor { shard_idx, tensor });
        }

        let mut it = located.into_iter();
        let patch_proj_w = it.next().unwrap();
        let patch_proj_b = it.next().unwrap();

        let mut blocks = Vec::with_capacity(32);
        for _ in 0..32usize {
            blocks.push(ViTBlockWeights {
                norm1_w: it.next().unwrap(),
                attn_wqkv_w: it.next().unwrap(),
                attn_wqkv_b: it.next().unwrap(),
                attn_wo_w: it.next().unwrap(),
                attn_wo_b: it.next().unwrap(),
                norm2_w: it.next().unwrap(),
                mlp_w1_w: it.next().unwrap(),
                mlp_w2_w: it.next().unwrap(),
            });
        }

        let final_norm_w = it.next().unwrap();
        let aligner_w1_w = it.next().unwrap();
        let aligner_w1_b = it.next().unwrap();
        let aligner_w2_w = it.next().unwrap();
        let aligner_w2_b = it.next().unwrap();
        let image_start = it.next().unwrap();
        let image_end = it.next().unwrap();
        let image_newline = it.next().unwrap();

        Ok(Self {
            shards,
            weights: ViTWeights {
                patch_proj_w,
                patch_proj_b,
                blocks,
                final_norm_w,
                aligner_w1_w,
                aligner_w1_b,
                aligner_w2_w,
                aligner_w2_b,
                image_start,
                image_end,
                image_newline,
            },
        })
    }

    pub fn forward(&self, img: &DecodedImage) -> Result<(Vec<f32>, u32), VisionError> {
        if img.width <= 0
            || img.height <= 0
            || img.width % 14 != 0
            || img.height % 14 != 0
            || img.data.is_empty()
        {
            return Err(VisionError::Invalid(
                "invalid image dimensions: must be multiples of 14".into(),
            ));
        }

        let hp = img.h_patches as usize;
        let wp = img.w_patches as usize;
        let n = hp * wp;
        const D: usize = 1024;
        const NH: usize = 16;
        const HD: usize = 64;

        // 1. Patch embedding
        let mut patch_in = vec![0.0f32; n * 588];
        let img_w = img.width as usize;
        patch_in
            .par_chunks_exact_mut(588)
            .enumerate()
            .for_each(|(p, dst)| {
                let pr = p / wp;
                let pc = p % wp;
                for c in 0..3usize {
                    for kh in 0..14usize {
                        let y = pr * 14 + kh;
                        for kw in 0..14usize {
                            let x = pc * 14 + kw;
                            dst[c * 196 + kh * 14 + kw] = img.data[(y * img_w + x) * 3 + c];
                        }
                    }
                }
            });

        let mut x = vec![0.0f32; n * D];
        gemm_nt(
            self.tensor_bytes(&self.weights.patch_proj_w),
            &patch_in,
            n,
            D,
            588,
            &mut x,
        );
        let patch_b = self.tensor_bytes(&self.weights.patch_proj_b);
        x.par_chunks_exact_mut(D).for_each(|row| {
            for d in 0..D {
                row[d] += bf16_at(patch_b, d);
            }
        });

        // Precompute 2D RoPE cos/sin tables
        let mut theta = [0.0f32; 16];
        for j in 0..16usize {
            theta[j] = 10000.0f32.powf(-2.0f32 * (j as f32) / 32.0f32);
        }
        let mut cos_r = vec![0.0f32; hp * 16];
        let mut sin_r = vec![0.0f32; hp * 16];
        for r in 0..hp {
            for j in 0..16 {
                let ang = (r as f32) * theta[j];
                cos_r[r * 16 + j] = ang.cos();
                sin_r[r * 16 + j] = ang.sin();
            }
        }
        let mut cos_c = vec![0.0f32; wp * 16];
        let mut sin_c = vec![0.0f32; wp * 16];
        for c in 0..wp {
            for j in 0..16 {
                let ang = (c as f32) * theta[j];
                cos_c[c * 16 + j] = ang.cos();
                sin_c[c * 16 + j] = ang.sin();
            }
        }

        // Preallocate ALL intermediate buffers and per-worker attention scratch BEFORE the 32-layer loop!
        let mut x_norm = vec![0.0f32; n * D];
        let mut qkv = vec![0.0f32; n * 3072];
        let mut q = vec![0.0f32; n * D];
        let mut k = vec![0.0f32; n * D];
        let mut v = vec![0.0f32; n * D];
        let mut attn_out = vec![0.0f32; n * D];
        let mut gu = vec![0.0f32; n * 5632];
        let mut h_buf = vec![0.0f32; n * 2816];
        let mut tmp = vec![0.0f32; n * D];

        const BQ: usize = 32;
        let n_block = n.div_ceil(BQ);
        let n_tasks = n_block * NH;
        let n_workers = rayon::current_num_threads().max(1).min(n_tasks.max(1));
        let mut attn_scratches: Vec<AttnScratch> = (0..n_workers)
            .map(|_| AttnScratch {
                s: vec![0.0f32; BQ * n],
                acc: vec![0.0f32; BQ * HD],
            })
            .collect();
        let isa = active_cpu_isa();
        let attn_scale = 1.0f32 / (HD as f32).sqrt();

        // 2. 32 ViT blocks — ZERO allocations inside this loop
        for blk in 0..32usize {
            let bw = &self.weights.blocks[blk];

            // a. Pre-norm 1 (RMSNorm)
            let norm1_w = self.tensor_bytes(&bw.norm1_w);
            x_norm
                .par_chunks_exact_mut(D)
                .enumerate()
                .for_each(|(i, x_out)| {
                    let x_in = &x[i * D..(i + 1) * D];
                    let mut sum_sq = 0.0f32;
                    for &val in x_in {
                        sum_sq += val * val;
                    }
                    let inv = 1.0f32 / (sum_sq / (D as f32) + 1e-6f32).sqrt();
                    for d in 0..D {
                        x_out[d] = x_in[d] * inv * bf16_at(norm1_w, d);
                    }
                });

            // b. QKV projection + bias + 2D RoPE
            gemm_nt(
                self.tensor_bytes(&bw.attn_wqkv_w),
                &x_norm,
                n,
                3072,
                D,
                &mut qkv,
            );
            let wqkv_b = self.tensor_bytes(&bw.attn_wqkv_b);
            q.par_chunks_exact_mut(D)
                .zip(k.par_chunks_exact_mut(D))
                .zip(v.par_chunks_exact_mut(D))
                .enumerate()
                .for_each(|(i, ((qi, ki), vi))| {
                    let qkvi = &qkv[i * 3072..(i + 1) * 3072];
                    for d in 0..D {
                        qi[d] = qkvi[d] + bf16_at(wqkv_b, d);
                        ki[d] = qkvi[D + d] + bf16_at(wqkv_b, D + d);
                        vi[d] = qkvi[2 * D + d] + bf16_at(wqkv_b, 2 * D + d);
                    }
                    let pr = i / wp;
                    let pc = i % wp;
                    let cr = &cos_r[pr * 16..(pr + 1) * 16];
                    let sr = &sin_r[pr * 16..(pr + 1) * 16];
                    let cc = &cos_c[pc * 16..(pc + 1) * 16];
                    let sc = &sin_c[pc * 16..(pc + 1) * 16];
                    let mut cos32 = [0.0f32; 32];
                    let mut sin32 = [0.0f32; 32];
                    cos32[..16].copy_from_slice(cr);
                    cos32[16..].copy_from_slice(cc);
                    sin32[..16].copy_from_slice(sr);
                    sin32[16..].copy_from_slice(sc);

                    for h in 0..NH {
                        let qh = &mut qi[h * HD..(h + 1) * HD];
                        let kh = &mut ki[h * HD..(h + 1) * HD];
                        for kk in 0..32usize {
                            let q1 = qh[kk];
                            let q2 = qh[32 + kk];
                            qh[kk] = q1 * cos32[kk] - q2 * sin32[kk];
                            qh[32 + kk] = q2 * cos32[kk] + q1 * sin32[kk];
                            let k1 = kh[kk];
                            let k2 = kh[32 + kk];
                            kh[kk] = k1 * cos32[kk] - k2 * sin32[kk];
                            kh[32 + kk] = k2 * cos32[kk] + k1 * sin32[kk];
                        }
                    }
                });

            // c. Blocked scaled dot-product self-attention using preallocated scratch per worker.
            // Note: Each (qb, h) task writes disjoint `[qb..qb+qn, h*HD..(h+1)*HD]` in `attn_out`.
            // To avoid unsafe aliasing, write into `attn_out` per query-block or split by task!
            // Actually splitting `attn_out` per `n_block` (`par_chunks_mut(BQ * D)`) across blocks
            // or writing into `attn_out` safely:
            // If we group tasks by `qb`? No, `n_block` alone can be small (e.g. 23 blocks at 729 patches).
            // So we run `(n_block, NH)` tasks in parallel using `attn_scratches` and write disjoint
            // `[qb+r][h*HD..(h+1)*HD]` via raw pointer wrapper (`SendSyncPtr`), which is guaranteed
            // disjoint because `(qb, h)` is unique per `t in 0..n_tasks`!
            let attn_ptr = SendPtr(attn_out.as_mut_ptr());
            let q_ref = &q;
            let k_ref = &k;
            let v_ref = &v;
            attn_scratches
                .par_iter_mut()
                .enumerate()
                .for_each(|(tid, scratch)| {
                    let t0 = (tid * n_tasks) / n_workers;
                    let t1 = ((tid + 1) * n_tasks) / n_workers;
                    let ap = attn_ptr;
                    for t in t0..t1 {
                        let qb = (t / NH) * BQ;
                        let h = t % NH;
                        let qn = BQ.min(n - qb);
                        let hoff = h * HD;

                        for j in 0..n {
                            let kj = &k_ref[j * D + hoff..j * D + hoff + HD];
                            for r in 0..qn {
                                let qr = &q_ref[(qb + r) * D + hoff..(qb + r) * D + hoff + HD];
                                scratch.s[r * n + j] = dot_f32_dispatch(isa, qr, kj) * attn_scale;
                            }
                        }

                        for r in 0..qn {
                            let row = &mut scratch.s[r * n..(r + 1) * n];
                            let mut m = -1e30f32;
                            for &sv in row.iter() {
                                if sv > m {
                                    m = sv;
                                }
                            }
                            let mut sum = 0.0f32;
                            for sv in row.iter_mut() {
                                *sv = (*sv - m).exp();
                                sum += *sv;
                            }
                            let inv_sum = 1.0f32 / sum;
                            let ao = &mut scratch.acc[r * HD..(r + 1) * HD];
                            ao.fill(0.0);
                            weighted_v_accum_dispatch(
                                isa,
                                row,
                                inv_sum,
                                &v_ref[hoff..],
                                D,
                                n,
                                HD,
                                ao,
                            );
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    ao.as_ptr(),
                                    ap.ptr().add((qb + r) * D + hoff),
                                    HD,
                                );
                            }
                        }
                    }
                });

            // d. Attention out projection + bias + residual
            gemm_nt(
                self.tensor_bytes(&bw.attn_wo_w),
                &attn_out,
                n,
                D,
                D,
                &mut tmp,
            );
            let wo_b = self.tensor_bytes(&bw.attn_wo_b);
            x.par_chunks_exact_mut(D)
                .enumerate()
                .for_each(|(i, xi)| {
                    let ti = &tmp[i * D..(i + 1) * D];
                    for d in 0..D {
                        xi[d] += bf16_at(wo_b, d) + ti[d];
                    }
                });

            // e. Pre-norm 2
            let norm2_w = self.tensor_bytes(&bw.norm2_w);
            x_norm
                .par_chunks_exact_mut(D)
                .enumerate()
                .for_each(|(i, x_out)| {
                    let x_in = &x[i * D..(i + 1) * D];
                    let mut sum_sq = 0.0f32;
                    for &val in x_in {
                        sum_sq += val * val;
                    }
                    let inv = 1.0f32 / (sum_sq / (D as f32) + 1e-6f32).sqrt();
                    for d in 0..D {
                        x_out[d] = x_in[d] * inv * bf16_at(norm2_w, d);
                    }
                });

            // f. SwiGLU MLP + residual
            gemm_nt(
                self.tensor_bytes(&bw.mlp_w1_w),
                &x_norm,
                n,
                5632,
                D,
                &mut gu,
            );
            h_buf
                .par_chunks_exact_mut(2816)
                .enumerate()
                .for_each(|(i, hi)| {
                    let gui = &gu[i * 5632..(i + 1) * 5632];
                    for d in 0..2816 {
                        hi[d] = silu(gui[d]) * gui[2816 + d];
                    }
                });
            gemm_nt(
                self.tensor_bytes(&bw.mlp_w2_w),
                &h_buf,
                n,
                D,
                2816,
                &mut tmp,
            );
            x.par_chunks_exact_mut(D)
                .enumerate()
                .for_each(|(i, xi)| {
                    let ti = &tmp[i * D..(i + 1) * D];
                    for d in 0..D {
                        xi[d] += ti[d];
                    }
                });
        }

        // 3. Final RMSNorm
        let final_norm_w = self.tensor_bytes(&self.weights.final_norm_w);
        let mut x_final = vec![0.0f32; n * D];
        x_final
            .par_chunks_exact_mut(D)
            .enumerate()
            .for_each(|(i, x_out)| {
                let x_in = &x[i * D..(i + 1) * D];
                let mut sum_sq = 0.0f32;
                for &val in x_in {
                    sum_sq += val * val;
                }
                let inv = 1.0f32 / (sum_sq / (D as f32) + 1e-6f32).sqrt();
                for d in 0..D {
                    x_out[d] = x_in[d] * inv * bf16_at(final_norm_w, d);
                }
            });

        // 4. Rayon-parallel 3x3 pixel unshuffle
        let hd = img.h_down as usize;
        let wd = img.w_down as usize;
        let m = hd * wd;
        const IN_DIM: usize = 9216;
        const LLM_DIM: usize = 5120;

        let mut x_down = vec![0.0f32; m * IN_DIM];
        x_down
            .par_chunks_exact_mut(IN_DIM)
            .enumerate()
            .for_each(|(rc, dst_tok)| {
                let r = rc / wd;
                let c = rc % wd;
                for dr in 0..3usize {
                    for dc in 0..3usize {
                        let pr = r * 3 + dr;
                        let pc = c * 3 + dc;
                        if pr >= hp || pc >= wp {
                            continue;
                        }
                        let src_tok = &x_final[(pr * wp + pc) * D..(pr * wp + pc + 1) * D];
                        let sub = dr * 3 + dc;
                        for ch in 0..D {
                            dst_tok[ch * 9 + sub] = src_tok[ch];
                        }
                    }
                }
            });

        // 5. Aligner MLP
        let mut a1 = vec![0.0f32; m * LLM_DIM];
        gemm_nt(
            self.tensor_bytes(&self.weights.aligner_w1_w),
            &x_down,
            m,
            LLM_DIM,
            IN_DIM,
            &mut a1,
        );
        let aw1_b = self.tensor_bytes(&self.weights.aligner_w1_b);
        a1.par_chunks_exact_mut(LLM_DIM).for_each(|row| {
            for d in 0..LLM_DIM {
                row[d] = gelu(row[d] + bf16_at(aw1_b, d));
            }
        });

        let mut aligned = vec![0.0f32; m * LLM_DIM];
        gemm_nt(
            self.tensor_bytes(&self.weights.aligner_w2_w),
            &a1,
            m,
            LLM_DIM,
            LLM_DIM,
            &mut aligned,
        );
        let aw2_b = self.tensor_bytes(&self.weights.aligner_w2_b);
        aligned.par_chunks_exact_mut(LLM_DIM).for_each(|row| {
            for d in 0..LLM_DIM {
                row[d] += bf16_at(aw2_b, d);
            }
        });

        // 6. Rayon-parallel BF16 special token dequant & packaging
        let total_tokens = 1 + hd * (wd + 1) + 1;
        let mut out_embeddings = vec![0.0f32; total_tokens * LLM_DIM];
        let img_start_b = self.tensor_bytes(&self.weights.image_start);
        let img_newline_b = self.tensor_bytes(&self.weights.image_newline);
        let img_end_b = self.tensor_bytes(&self.weights.image_end);

        for d in 0..LLM_DIM {
            out_embeddings[d] = bf16_at(img_start_b, d);
        }
        let body_end = (1 + hd * (wd + 1)) * LLM_DIM;
        let row_elems = (wd + 1) * LLM_DIM;
        out_embeddings[LLM_DIM..body_end]
            .par_chunks_exact_mut(row_elems)
            .enumerate()
            .for_each(|(r, dst_row)| {
                let src_row = &aligned[r * wd * LLM_DIM..(r + 1) * wd * LLM_DIM];
                dst_row[..wd * LLM_DIM].copy_from_slice(src_row);
                let nl_dst = &mut dst_row[wd * LLM_DIM..];
                for d in 0..LLM_DIM {
                    nl_dst[d] = bf16_at(img_newline_b, d);
                }
            });
        for d in 0..LLM_DIM {
            out_embeddings[body_end + d] = bf16_at(img_end_b, d);
        }

        Ok((out_embeddings, total_tokens as u32))
    }

    pub fn process_base64_image(&self, b64_str: &str) -> Result<(Vec<f32>, u32), VisionError> {
        let raw = base64_decode(b64_str)?;
        let img = decode_image_bytes(&raw, 576)?;
        self.forward(&img)
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aff_quant::float_to_bf16;
    use std::fs::{self, File};
    use std::io::Write;

    fn write_bf16_safetensors(path: &Path, specs: &[(&str, &[usize], u16)]) {
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        let mut offset = 0usize;
        for &(name, shape, fill_val) in specs {
            let numel: usize = shape.iter().product();
            let bytes = numel * 2;
            let end = offset + bytes;
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{end}]}}"
            ));
            let b = fill_val.to_le_bytes();
            for _ in 0..numel {
                payload.extend_from_slice(&b);
            }
            offset = end;
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let hdr_bytes = header_json.as_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn vit_parallel_shard_load_and_forward_synthetic() {
        let dir = std::env::temp_dir().join(format!("aff_vit_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let small = float_to_bf16(0.01f32);
        let one = float_to_bf16(1.0f32);
        let zero = float_to_bf16(0.0f32);

        let mut s1_specs: Vec<(String, Vec<usize>, u16)> = vec![
            ("vision.patch_embed.proj.weight".into(), vec![1024, 588], small),
            ("vision.patch_embed.proj.bias".into(), vec![1024], zero),
            ("vision.norm.weight".into(), vec![1024], one),
            ("aligner.w1.weight".into(), vec![5120, 9216], small),
            ("aligner.w1.bias".into(), vec![5120], zero),
            ("aligner.w2.weight".into(), vec![5120, 5120], small),
            ("aligner.w2.bias".into(), vec![5120], zero),
        ];
        for i in 0..32usize {
            let p = format!("vision.blocks.{i}.");
            s1_specs.push((format!("{p}norm1.weight"), vec![1024], one));
            s1_specs.push((format!("{p}attn.wqkv.weight"), vec![3072, 1024], small));
            s1_specs.push((format!("{p}attn.wqkv.bias"), vec![3072], zero));
            s1_specs.push((format!("{p}attn.wo.weight"), vec![1024, 1024], small));
            s1_specs.push((format!("{p}attn.wo.bias"), vec![1024], zero));
            s1_specs.push((format!("{p}norm2.weight"), vec![1024], one));
            s1_specs.push((format!("{p}mlp.w1.weight"), vec![5632, 1024], small));
            s1_specs.push((format!("{p}mlp.w2.weight"), vec![1024, 2816], small));
        }

        let s1_ref: Vec<(&str, &[usize], u16)> = s1_specs
            .iter()
            .map(|(n, sh, v)| (n.as_str(), sh.as_slice(), *v))
            .collect();
        write_bf16_safetensors(&dir.join("model-00001-of-00048.safetensors"), &s1_ref);
        write_bf16_safetensors(
            &dir.join("model-00002-of-00048.safetensors"),
            &[
                ("image_start", &[5120], one),
                ("image_end", &[5120], one),
                ("image_newline", &[5120], one),
            ],
        );

        let vit = ViT::load(&dir).unwrap();
        let wv = vit.weights_view();
        assert!(!wv.patch_w.ptr.is_null());
        assert_eq!(wv.patch_w.elems, 1024 * 588);
        assert_eq!(wv.patch_b.elems, 1024);
        assert_eq!(wv.post_norm_w.elems, 1024);
        assert_eq!(wv.align_w1_w.elems, 5120 * 9216);
        assert_eq!(wv.align_w1_b.elems, 5120);
        assert_eq!(wv.align_w2_w.elems, 5120 * 5120);
        assert_eq!(wv.align_w2_b.elems, 5120);
        assert_eq!(wv.image_start.elems, 5120);
        assert_eq!(wv.image_end.elems, 5120);
        assert_eq!(wv.image_nl.elems, 5120);
        for b in &wv.blocks {
            assert!(!b.norm1_w.ptr.is_null() && b.norm1_w.elems == 1024);
            assert!(!b.wqkv_w.ptr.is_null() && b.wqkv_w.elems == 3072 * 1024);
            assert!(!b.wqkv_b.ptr.is_null() && b.wqkv_b.elems == 3072);
            assert!(!b.wo_w.ptr.is_null() && b.wo_w.elems == 1024 * 1024);
            assert!(!b.wo_b.ptr.is_null() && b.wo_b.elems == 1024);
            assert!(!b.norm2_w.ptr.is_null() && b.norm2_w.elems == 1024);
            assert!(!b.mlp_w1_w.ptr.is_null() && b.mlp_w1_w.elems == 5632 * 1024);
            assert!(!b.mlp_w2_w.ptr.is_null() && b.mlp_w2_w.elems == 1024 * 2816);
        }

        let img = DecodedImage {
            width: 84,
            height: 84,
            h_patches: 6,
            w_patches: 6,
            h_down: 2,
            w_down: 2,
            data: vec![0.1f32; 84 * 84 * 3],
        };
        let (emb, n_tok) = vit.forward(&img).unwrap();
        assert_eq!(n_tok, 1 + 2 * (2 + 1) + 1);
        assert_eq!(emb.len(), (n_tok as usize) * 5120);
        assert!(emb.iter().all(|v| v.is_finite()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vit_sharded_index_load_and_forward_synthetic() {
        let dir = std::env::temp_dir().join(format!("aff_vit_idx_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let small = float_to_bf16(0.01f32);
        let one = float_to_bf16(1.0f32);
        let zero = float_to_bf16(0.0f32);

        let s1_specs: Vec<(String, Vec<usize>, u16)> = vec![
            ("vision.patch_embed.proj.weight".into(), vec![1024, 588], small),
            ("vision.patch_embed.proj.bias".into(), vec![1024], zero),
            ("vision.norm.weight".into(), vec![1024], one),
            ("aligner.w1.weight".into(), vec![5120, 9216], small),
            ("aligner.w1.bias".into(), vec![5120], zero),
            ("aligner.w2.weight".into(), vec![5120, 5120], small),
            ("aligner.w2.bias".into(), vec![5120], zero),
        ];
        let s2_specs: Vec<(String, Vec<usize>, u16)> = vec![
            ("image_start".into(), vec![5120], one),
            ("image_end".into(), vec![5120], one),
            ("image_newline".into(), vec![5120], one),
        ];

        let mut weight_map_entries = Vec::new();
        let write_specs = |fname: &str, specs: &[(String, Vec<usize>, u16)], wm: &mut Vec<String>| {
            let refs: Vec<(&str, &[usize], u16)> = specs
                .iter()
                .map(|(n, sh, v)| {
                    wm.push(format!("\"{n}\":\"{fname}\""));
                    (n.as_str(), sh.as_slice(), *v)
                })
                .collect();
            write_bf16_safetensors(&dir.join(fname), &refs);
        };

        write_specs("model-00001-of-00048.safetensors", &s1_specs, &mut weight_map_entries);
        write_specs("model-00002-of-00048.safetensors", &s2_specs, &mut weight_map_entries);

        for i in 0..32usize {
            let p = format!("vision.blocks.{i}.");
            let bspecs = vec![
                (format!("{p}norm1.weight"), vec![1024], one),
                (format!("{p}attn.wqkv.weight"), vec![3072, 1024], small),
                (format!("{p}attn.wqkv.bias"), vec![3072], zero),
                (format!("{p}attn.wo.weight"), vec![1024, 1024], small),
                (format!("{p}attn.wo.bias"), vec![1024], zero),
                (format!("{p}norm2.weight"), vec![1024], one),
                (format!("{p}mlp.w1.weight"), vec![5632, 1024], small),
                (format!("{p}mlp.w2.weight"), vec![1024, 2816], small),
            ];
            let fname = format!("model-{:05}-of-00048.safetensors", i + 3);
            write_specs(&fname, &bspecs, &mut weight_map_entries);
        }
        // Unreferenced Engram shard should never be opened by ViT::load.
        weight_map_entries.push("\"layers.1.engram.weight\":\"model-00047-of-00048.safetensors\"".into());

        let index_json = format!("{{\"weight_map\":{{{}}}}}", weight_map_entries.join(","));
        fs::write(dir.join("model.safetensors.index.json"), index_json).unwrap();

        let vit = ViT::load(&dir).unwrap();
        assert_eq!(vit.shard_count(), 34);
        let img = DecodedImage {
            width: 84,
            height: 84,
            h_patches: 6,
            w_patches: 6,
            h_down: 2,
            w_down: 2,
            data: vec![0.1f32; 84 * 84 * 3],
        };
        let (emb, n_tok) = vit.forward(&img).unwrap();
        assert_eq!(n_tok, 1 + 2 * (2 + 1) + 1);
        assert_eq!(emb.len(), (n_tok as usize) * 5120);
        assert!(emb.iter().all(|v| v.is_finite()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vit_standalone_safetensors_load() {
        let dir = std::env::temp_dir().join(format!("aff_vit_standalone_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let small = float_to_bf16(0.01f32);
        let one = float_to_bf16(1.0f32);
        let zero = float_to_bf16(0.0f32);

        let mut all_specs: Vec<(String, Vec<usize>, u16)> = vec![
            ("vision.patch_embed.proj.weight".into(), vec![1024, 588], small),
            ("vision.patch_embed.proj.bias".into(), vec![1024], zero),
            ("vision.norm.weight".into(), vec![1024], one),
            ("aligner.w1.weight".into(), vec![5120, 9216], small),
            ("aligner.w1.bias".into(), vec![5120], zero),
            ("aligner.w2.weight".into(), vec![5120, 5120], small),
            ("aligner.w2.bias".into(), vec![5120], zero),
            ("image_start".into(), vec![5120], one),
            ("image_end".into(), vec![5120], one),
            ("image_newline".into(), vec![5120], one),
        ];
        for i in 0..32usize {
            let p = format!("vision.blocks.{i}.");
            all_specs.push((format!("{p}norm1.weight"), vec![1024], one));
            all_specs.push((format!("{p}attn.wqkv.weight"), vec![3072, 1024], small));
            all_specs.push((format!("{p}attn.wqkv.bias"), vec![3072], zero));
            all_specs.push((format!("{p}attn.wo.weight"), vec![1024, 1024], small));
            all_specs.push((format!("{p}attn.wo.bias"), vec![1024], zero));
            all_specs.push((format!("{p}norm2.weight"), vec![1024], one));
            all_specs.push((format!("{p}mlp.w1.weight"), vec![5632, 1024], small));
            all_specs.push((format!("{p}mlp.w2.weight"), vec![1024, 2816], small));
        }
        let refs: Vec<(&str, &[usize], u16)> = all_specs
            .iter()
            .map(|(n, sh, v)| (n.as_str(), sh.as_slice(), *v))
            .collect();
        write_bf16_safetensors(&dir.join("vision.safetensors"), &refs);

        let vit = ViT::load(&dir).unwrap();
        assert_eq!(vit.shard_count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
