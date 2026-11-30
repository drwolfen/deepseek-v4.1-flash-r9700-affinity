//! Runtime-dispatched BF16 and FP8-E4M3 dense matrix-vector kernels.

use aff_core::{active_cpu_isa, AffQuant, CpuIsa};
use aff_quant::{bf16_to_float, e8m0_to_float, E4M3_LUT};
use rayon::prelude::*;
use std::sync::atomic::{AtomicI32, Ordering};

static G_MV_VARIANT: AtomicI32 = AtomicI32::new(2);

pub fn matvec_bf16_variant(v: i32) {
    G_MV_VARIANT.store(v, Ordering::Relaxed);
}

pub fn matvec_bf16_variant_get() -> i32 {
    G_MV_VARIANT.load(Ordering::Relaxed)
}

const K_MT_ROW_THRESHOLD: usize = 512;

fn matvec_bf16_v1_scalar(w: &[u16], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += bf16_to_float(wr[c]) * x[c];
        }
        out[r] = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn matvec_bf16_v1_avx1(w: *const u16, x: *const f32, rows: usize, cols: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let zero = _mm_setzero_si128();
    for r in 0..rows {
        let wr = w.add(r * cols);
        let mut a = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= cols {
            let h = _mm_loadu_si128(wr.add(c) as *const __m128i);
            let lo = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, h));
            let hi = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, h));
            let wv = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
            a = _mm256_add_ps(a, _mm256_mul_ps(wv, _mm256_loadu_ps(x.add(c))));
            c += 8;
        }
        let h4 = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
        let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
        let mut acc = _mm_cvtss_f32(h1);
        while c < cols {
            acc += f32::from_bits((*wr.add(c) as u32) << 16) * *x.add(c);
            c += 1;
        }
        *out.add(r) = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_bf16_v1_avx2(w: *const u16, x: *const f32, rows: usize, cols: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    for r in 0..rows {
        let wr = w.add(r * cols);
        let mut a = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= cols {
            let h = _mm_loadu_si128(wr.add(c) as *const __m128i);
            let wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            a = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x.add(c)), a);
            c += 8;
        }
        let h4 = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
        let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
        let mut acc = _mm_cvtss_f32(h1);
        while c < cols {
            acc += f32::from_bits((*wr.add(c) as u32) << 16) * *x.add(c);
            c += 1;
        }
        *out.add(r) = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn matvec_bf16_v1_avx512(w: *const u16, x: *const f32, rows: usize, cols: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    for r in 0..rows {
        let wr = w.add(r * cols);
        let mut a = _mm512_setzero_ps();
        let mut c = 0usize;
        while c + 16 <= cols {
            let h = _mm256_loadu_si256(wr.add(c) as *const __m256i);
            let wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
            a = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x.add(c)), a);
            c += 16;
        }
        let mut acc = _mm512_reduce_add_ps(a);
        while c < cols {
            acc += f32::from_bits((*wr.add(c) as u32) << 16) * *x.add(c);
            c += 1;
        }
        *out.add(r) = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn matvec_bf16_v2_avx1(w: *const u16, x: *const f32, rows: usize, cols: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let zero = _mm_setzero_si128();
    for r in 0..rows {
        let wr = w.add(r * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 32 <= cols {
            let h0 = _mm_loadu_si128(wr.add(c) as *const __m128i);
            let h1 = _mm_loadu_si128(wr.add(c + 8) as *const __m128i);
            let h2 = _mm_loadu_si128(wr.add(c + 16) as *const __m128i);
            let h3 = _mm_loadu_si128(wr.add(c + 24) as *const __m128i);
            let w0 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, h0))),
                _mm_castsi128_ps(_mm_unpackhi_epi16(zero, h0)),
                1,
            );
            let w1 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, h1))),
                _mm_castsi128_ps(_mm_unpackhi_epi16(zero, h1)),
                1,
            );
            let w2 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, h2))),
                _mm_castsi128_ps(_mm_unpackhi_epi16(zero, h2)),
                1,
            );
            let w3 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, h3))),
                _mm_castsi128_ps(_mm_unpackhi_epi16(zero, h3)),
                1,
            );
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(w0, _mm256_loadu_ps(x.add(c))));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(w1, _mm256_loadu_ps(x.add(c + 8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(w2, _mm256_loadu_ps(x.add(c + 16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(w3, _mm256_loadu_ps(x.add(c + 24))));
            c += 32;
        }
        while c + 8 <= cols {
            let h = _mm_loadu_si128(wr.add(c) as *const __m128i);
            let wv = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, h))),
                _mm_castsi128_ps(_mm_unpackhi_epi16(zero, h)),
                1,
            );
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(wv, _mm256_loadu_ps(x.add(c))));
            c += 8;
        }
        let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        let h4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
        let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
        let mut acc = _mm_cvtss_f32(h1);
        while c < cols {
            acc += f32::from_bits((*wr.add(c) as u32) << 16) * *x.add(c);
            c += 1;
        }
        *out.add(r) = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_bf16_v2_avx2(w: *const u16, x: *const f32, rows: usize, cols: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    for r in 0..rows {
        let wr = w.add(r * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 32 <= cols {
            let h0 = _mm_loadu_si128(wr.add(c) as *const __m128i);
            let h1 = _mm_loadu_si128(wr.add(c + 8) as *const __m128i);
            let h2 = _mm_loadu_si128(wr.add(c + 16) as *const __m128i);
            let h3 = _mm_loadu_si128(wr.add(c + 24) as *const __m128i);
            a0 = _mm256_fmadd_ps(
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16)),
                _mm256_loadu_ps(x.add(c)),
                a0,
            );
            a1 = _mm256_fmadd_ps(
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16)),
                _mm256_loadu_ps(x.add(c + 8)),
                a1,
            );
            a2 = _mm256_fmadd_ps(
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h2), 16)),
                _mm256_loadu_ps(x.add(c + 16)),
                a2,
            );
            a3 = _mm256_fmadd_ps(
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h3), 16)),
                _mm256_loadu_ps(x.add(c + 24)),
                a3,
            );
            c += 32;
        }
        while c + 8 <= cols {
            let h = _mm_loadu_si128(wr.add(c) as *const __m128i);
            a0 = _mm256_fmadd_ps(
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)),
                _mm256_loadu_ps(x.add(c)),
                a0,
            );
            c += 8;
        }
        let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        let h4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
        let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
        let mut acc = _mm_cvtss_f32(h1);
        while c < cols {
            acc += f32::from_bits((*wr.add(c) as u32) << 16) * *x.add(c);
            c += 1;
        }
        *out.add(r) = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn matvec_bf16_v2_avx512(w: *const u16, x: *const f32, rows: usize, cols: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    for r in 0..rows {
        let wr = w.add(r * cols);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut c = 0usize;
        while c + 64 <= cols {
            let h0 = _mm256_loadu_si256(wr.add(c) as *const __m256i);
            let h1 = _mm256_loadu_si256(wr.add(c + 16) as *const __m256i);
            let h2 = _mm256_loadu_si256(wr.add(c + 32) as *const __m256i);
            let h3 = _mm256_loadu_si256(wr.add(c + 48) as *const __m256i);
            a0 = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0), 16)),
                _mm512_loadu_ps(x.add(c)),
                a0,
            );
            a1 = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h1), 16)),
                _mm512_loadu_ps(x.add(c + 16)),
                a1,
            );
            a2 = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h2), 16)),
                _mm512_loadu_ps(x.add(c + 32)),
                a2,
            );
            a3 = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h3), 16)),
                _mm512_loadu_ps(x.add(c + 48)),
                a3,
            );
            c += 64;
        }
        while c + 16 <= cols {
            let h = _mm256_loadu_si256(wr.add(c) as *const __m256i);
            a0 = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16)),
                _mm512_loadu_ps(x.add(c)),
                a0,
            );
            c += 16;
        }
        let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(
            _mm512_add_ps(a0, a1),
            _mm512_add_ps(a2, a3),
        ));
        while c < cols {
            acc += f32::from_bits((*wr.add(c) as u32) << 16) * *x.add(c);
            c += 1;
        }
        *out.add(r) = acc;
    }
}

#[inline]
fn matvec_bf16_dispatch(w: &[u16], x: &[f32], rows: usize, cols: usize, out: &mut [f32], isa: CpuIsa, var: i32) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        if var == 1 {
            if isa >= CpuIsa::Avx512 {
                matvec_bf16_v1_avx512(w.as_ptr(), x.as_ptr(), rows, cols, out.as_mut_ptr());
                return;
            }
            if isa == CpuIsa::Avx2 {
                matvec_bf16_v1_avx2(w.as_ptr(), x.as_ptr(), rows, cols, out.as_mut_ptr());
                return;
            }
            if isa == CpuIsa::Avx1 {
                matvec_bf16_v1_avx1(w.as_ptr(), x.as_ptr(), rows, cols, out.as_mut_ptr());
                return;
            }
        } else {
            if isa >= CpuIsa::Avx512 {
                matvec_bf16_v2_avx512(w.as_ptr(), x.as_ptr(), rows, cols, out.as_mut_ptr());
                return;
            }
            if isa == CpuIsa::Avx2 {
                matvec_bf16_v2_avx2(w.as_ptr(), x.as_ptr(), rows, cols, out.as_mut_ptr());
                return;
            }
            if isa == CpuIsa::Avx1 {
                matvec_bf16_v2_avx1(w.as_ptr(), x.as_ptr(), rows, cols, out.as_mut_ptr());
                return;
            }
        }
    }
    let _ = (isa, var);
    matvec_bf16_v1_scalar(w, x, rows, cols, out);
}

pub fn matvec_bf16(w: &[u16], x: &[f32], rows: u64, cols: u64, out: &mut [f32]) {
    let rs = rows as usize;
    let cs = cols as usize;
    if rs == 0 || cs == 0 {
        return;
    }
    matvec_bf16_dispatch(w, x, rs, cs, out, active_cpu_isa(), matvec_bf16_variant_get());
}

pub fn matvec_bf16_mt(w: &[u16], x: &[f32], rows: u64, cols: u64, out: &mut [f32]) {
    let rs = rows as usize;
    let cs = cols as usize;
    if rs == 0 || cs == 0 {
        return;
    }
    let isa = active_cpu_isa();
    let var = matvec_bf16_variant_get();
    if rs < K_MT_ROW_THRESHOLD {
        matvec_bf16_dispatch(w, x, rs, cs, out, isa, var);
        return;
    }
    let chunk_rows = (rs / rayon::current_num_threads().max(1)).clamp(64, K_MT_ROW_THRESHOLD);
    out[..rs]
        .par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(ci, ochunk)| {
            let r0 = ci * chunk_rows;
            let nr = ochunk.len();
            matvec_bf16_dispatch(&w[r0 * cs..(r0 + nr) * cs], x, nr, cs, ochunk, isa, var);
        });
}

pub fn matvec_bf16_grouped_mt(
    w: &[u16],
    x: &[f32],
    n_groups: u32,
    group_dim: u64,
    rank: u64,
    out: &mut [f32],
) {
    let total = (n_groups as usize) * (rank as usize);
    let gdim = group_dim as usize;
    let rk = rank as usize;
    if total == 0 || gdim == 0 || rk == 0 {
        return;
    }
    let isa = active_cpu_isa();
    let var = matvec_bf16_variant_get();
    if total < K_MT_ROW_THRESHOLD {
        for i in 0..total {
            let g = i / rk;
            let r = i % rk;
            matvec_bf16_dispatch(
                &w[(g * rk + r) * gdim..(g * rk + r + 1) * gdim],
                &x[g * gdim..(g + 1) * gdim],
                1,
                gdim,
                &mut out[i..i + 1],
                isa,
                var,
            );
        }
        return;
    }
    out[..total]
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, o)| {
            let g = i / rk;
            let r = i % rk;
            let mut tmp = [0.0f32; 1];
            matvec_bf16_dispatch(
                &w[(g * rk + r) * gdim..(g * rk + r + 1) * gdim],
                &x[g * gdim..(g + 1) * gdim],
                1,
                gdim,
                &mut tmp,
                isa,
                var,
            );
            *o = tmp[0];
        });
}

fn matvec_fp8_rows_scalar(
    w: &[u8],
    s: &[u8],
    row0: usize,
    nrows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let sc_cols = cols.div_ceil(128);
    for r in 0..nrows {
        let wr = &w[(row0 + r) * cols..(row0 + r + 1) * cols];
        let srow = &s[((row0 + r) >> 7) * sc_cols..(((row0 + r) >> 7) + 1) * sc_cols];
        let mut acc = 0.0f32;
        for t in 0..sc_cols {
            let c0 = t * 128;
            let c1 = (c0 + 128).min(cols);
            let scale = e8m0_to_float(srow[t]);
            let mut sub = 0.0f32;
            for c in c0..c1 {
                sub += E4M3_LUT[wr[c] as usize] * x[c];
            }
            acc += sub * scale;
        }
        out[r] = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn matvec_fp8_rows_avx1(
    w: *const u8,
    s: *const u8,
    row0: usize,
    nrows: usize,
    cols: usize,
    x: *const f32,
    out: *mut f32,
    lut: *const f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let sc_cols = cols.div_ceil(128);
    let zero = _mm_setzero_si128();
    let k_sign = _mm_set1_epi32(0x80);
    let k_exp = _mm_set1_epi32(0x78);
    let k_man = _mm_set1_epi32(0x07);
    let k_120 = _mm_set1_epi32(120);
    let k_sub = _mm_set1_ps(1.0f32 / 512.0f32);

    for r in 0..nrows {
        let wr = w.add((row0 + r) * cols);
        let srow = s.add(((row0 + r) >> 7) * sc_cols);
        let mut acc = 0.0f32;
        for t in 0..sc_cols {
            let c0 = t * 128;
            let c1 = (c0 + 128).min(cols);
            let scale = e8m0_to_float(*srow.add(t));
            let mut a = _mm256_setzero_ps();
            let mut c = c0;
            while c + 8 <= c1 {
                let u0 = std::ptr::read_unaligned(wr.add(c) as *const i32);
                let u1 = std::ptr::read_unaligned(wr.add(c + 4) as *const i32);
                let b0 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(u0), zero), zero);
                let b1 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(u1), zero), zero);

                let s0 = _mm_slli_epi32(_mm_and_si128(b0, k_sign), 24);
                let e0 = _mm_srli_epi32(_mm_and_si128(b0, k_exp), 3);
                let m0 = _mm_and_si128(b0, k_man);
                let nrm0 = _mm_or_si128(_mm_slli_epi32(_mm_add_epi32(e0, k_120), 23), _mm_slli_epi32(m0, 20));
                let sbn0 = _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(m0), k_sub));
                let sub0 = _mm_cmpeq_epi32(e0, zero);
                let wlo = _mm_castsi128_ps(_mm_or_si128(
                    _mm_or_si128(_mm_and_si128(sub0, sbn0), _mm_andnot_si128(sub0, nrm0)),
                    s0,
                ));

                let s1 = _mm_slli_epi32(_mm_and_si128(b1, k_sign), 24);
                let e1 = _mm_srli_epi32(_mm_and_si128(b1, k_exp), 3);
                let m1 = _mm_and_si128(b1, k_man);
                let nrm1 = _mm_or_si128(_mm_slli_epi32(_mm_add_epi32(e1, k_120), 23), _mm_slli_epi32(m1, 20));
                let sbn1 = _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(m1), k_sub));
                let sub1 = _mm_cmpeq_epi32(e1, zero);
                let whi = _mm_castsi128_ps(_mm_or_si128(
                    _mm_or_si128(_mm_and_si128(sub1, sbn1), _mm_andnot_si128(sub1, nrm1)),
                    s1,
                ));

                let wv = _mm256_insertf128_ps(_mm256_castps128_ps256(wlo), whi, 1);
                a = _mm256_add_ps(a, _mm256_mul_ps(wv, _mm256_loadu_ps(x.add(c))));
                c += 8;
            }
            let h4 = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
            let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
            let mut sub = _mm_cvtss_f32(h1);
            while c < c1 {
                sub += *lut.add(*wr.add(c) as usize) * *x.add(c);
                c += 1;
            }
            acc += sub * scale;
        }
        *out.add(r) = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_fp8_rows_avx2(
    w: *const u8,
    s: *const u8,
    row0: usize,
    nrows: usize,
    cols: usize,
    x: *const f32,
    out: *mut f32,
    lut: *const f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let sc_cols = cols.div_ceil(128);
    let zero = _mm256_setzero_si256();
    let k_sign = _mm256_set1_epi32(0x80);
    let k_exp = _mm256_set1_epi32(0x78);
    let k_man = _mm256_set1_epi32(0x07);
    let k_120 = _mm256_set1_epi32(120);
    let k_sub = _mm256_set1_ps(1.0f32 / 512.0f32);

    for r in 0..nrows {
        let wr = w.add((row0 + r) * cols);
        let srow = s.add(((row0 + r) >> 7) * sc_cols);
        let mut acc = 0.0f32;
        for t in 0..sc_cols {
            let c0 = t * 128;
            let c1 = (c0 + 128).min(cols);
            let scale = e8m0_to_float(*srow.add(t));
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut c = c0;
            while c + 16 <= c1 {
                for h in 0..2 {
                    let raw = _mm_loadl_epi64(wr.add(c + h * 8) as *const __m128i);
                    let b = _mm256_cvtepu8_epi32(raw);
                    let sign = _mm256_slli_epi32(_mm256_and_si256(b, k_sign), 24);
                    let ex = _mm256_srli_epi32(_mm256_and_si256(b, k_exp), 3);
                    let mn = _mm256_and_si256(b, k_man);
                    let nrm = _mm256_or_si256(
                        _mm256_slli_epi32(_mm256_add_epi32(ex, k_120), 23),
                        _mm256_slli_epi32(mn, 20),
                    );
                    let sbn = _mm256_mul_ps(_mm256_cvtepi32_ps(mn), k_sub);
                    let is_sub = _mm256_castsi256_ps(_mm256_cmpeq_epi32(ex, zero));
                    let mag = _mm256_blendv_ps(_mm256_castsi256_ps(nrm), sbn, is_sub);
                    let wv = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(mag), sign));
                    if h == 0 {
                        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x.add(c)), a0);
                    } else {
                        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x.add(c + 8)), a1);
                    }
                }
                c += 16;
            }
            while c + 8 <= c1 {
                let raw = _mm_loadl_epi64(wr.add(c) as *const __m128i);
                let b = _mm256_cvtepu8_epi32(raw);
                let sign = _mm256_slli_epi32(_mm256_and_si256(b, k_sign), 24);
                let ex = _mm256_srli_epi32(_mm256_and_si256(b, k_exp), 3);
                let mn = _mm256_and_si256(b, k_man);
                let nrm = _mm256_or_si256(
                    _mm256_slli_epi32(_mm256_add_epi32(ex, k_120), 23),
                    _mm256_slli_epi32(mn, 20),
                );
                let sbn = _mm256_mul_ps(_mm256_cvtepi32_ps(mn), k_sub);
                let is_sub = _mm256_castsi256_ps(_mm256_cmpeq_epi32(ex, zero));
                let mag = _mm256_blendv_ps(_mm256_castsi256_ps(nrm), sbn, is_sub);
                let wv = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(mag), sign));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x.add(c)), a0);
                c += 8;
            }
            let s_vec = _mm256_add_ps(a0, a1);
            let h4 = _mm_add_ps(_mm256_castps256_ps128(s_vec), _mm256_extractf128_ps(s_vec, 1));
            let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
            let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
            let mut sub = _mm_cvtss_f32(h1);
            while c < c1 {
                sub += *lut.add(*wr.add(c) as usize) * *x.add(c);
                c += 1;
            }
            acc += sub * scale;
        }
        *out.add(r) = acc;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn matvec_fp8_rows_avx512(
    w: *const u8,
    s: *const u8,
    row0: usize,
    nrows: usize,
    cols: usize,
    x: *const f32,
    out: *mut f32,
    lut: *const f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let sc_cols = cols.div_ceil(128);
    let k_sign = _mm512_set1_epi32(0x80);
    let k_exp = _mm512_set1_epi32(0x78);
    let k_man = _mm512_set1_epi32(0x07);
    let k_120 = _mm512_set1_epi32(120);
    let k_sub = _mm512_set1_ps(1.0f32 / 512.0f32);
    let zero = _mm512_setzero_si512();

    for r in 0..nrows {
        let wr = w.add((row0 + r) * cols);
        let srow = s.add(((row0 + r) >> 7) * sc_cols);
        let mut acc = 0.0f32;
        for t in 0..sc_cols {
            let c0 = t * 128;
            let c1 = (c0 + 128).min(cols);
            let scale = e8m0_to_float(*srow.add(t));
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut c = c0;
            while c + 32 <= c1 {
                for h in 0..2 {
                    let raw = _mm_loadu_si128(wr.add(c + h * 16) as *const __m128i);
                    let b = _mm512_cvtepu8_epi32(raw);
                    let sign = _mm512_slli_epi32(_mm512_and_si512(b, k_sign), 24);
                    let ex = _mm512_srli_epi32(_mm512_and_si512(b, k_exp), 3);
                    let mn = _mm512_and_si512(b, k_man);
                    let nrm = _mm512_or_si512(
                        _mm512_slli_epi32(_mm512_add_epi32(ex, k_120), 23),
                        _mm512_slli_epi32(mn, 20),
                    );
                    let sbn = _mm512_mul_ps(_mm512_cvtepi32_ps(mn), k_sub);
                    let is_sub = _mm512_cmpeq_epi32_mask(ex, zero);
                    let mag = _mm512_mask_blend_ps(is_sub, _mm512_castsi512_ps(nrm), sbn);
                    let wv = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), sign));
                    if h == 0 {
                        a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x.add(c)), a0);
                    } else {
                        a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x.add(c + 16)), a1);
                    }
                }
                c += 32;
            }
            let mut sub = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
            while c < c1 {
                sub += *lut.add(*wr.add(c) as usize) * *x.add(c);
                c += 1;
            }
            acc += sub * scale;
        }
        *out.add(r) = acc;
    }
}

#[inline]
fn matvec_fp8_dispatch(
    w: &[u8],
    s: &[u8],
    row0: usize,
    nrows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    isa: CpuIsa,
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        if isa >= CpuIsa::Avx512 {
            matvec_fp8_rows_avx512(
                w.as_ptr(),
                s.as_ptr(),
                row0,
                nrows,
                cols,
                x.as_ptr(),
                out.as_mut_ptr(),
                E4M3_LUT.as_ptr(),
            );
            return;
        }
        if isa == CpuIsa::Avx2 {
            matvec_fp8_rows_avx2(
                w.as_ptr(),
                s.as_ptr(),
                row0,
                nrows,
                cols,
                x.as_ptr(),
                out.as_mut_ptr(),
                E4M3_LUT.as_ptr(),
            );
            return;
        }
        if isa == CpuIsa::Avx1 {
            matvec_fp8_rows_avx1(
                w.as_ptr(),
                s.as_ptr(),
                row0,
                nrows,
                cols,
                x.as_ptr(),
                out.as_mut_ptr(),
                E4M3_LUT.as_ptr(),
            );
            return;
        }
    }
    let _ = isa;
    matvec_fp8_rows_scalar(w, s, row0, nrows, cols, x, out);
}

pub fn matvec_fp8(
    w: &[u8],
    s: &[u8],
    row0: u64,
    nrows: u64,
    cols: u64,
    x: &[f32],
    out: &mut [f32],
) {
    if nrows == 0 || cols == 0 {
        return;
    }
    matvec_fp8_dispatch(
        w,
        s,
        row0 as usize,
        nrows as usize,
        cols as usize,
        x,
        out,
        active_cpu_isa(),
    );
}

pub enum DenseW<'a> {
    Bf16(&'a [u16]),
    Fp8 { data: &'a [u8], scales: &'a [u8] },
}

impl<'a> DenseW<'a> {
    pub fn quant(&self) -> u32 {
        match self {
            DenseW::Bf16(_) => AffQuant::Bf16 as u32,
            DenseW::Fp8 { .. } => AffQuant::Fp8E4M3 as u32,
        }
    }
}

pub fn matvec_dense(w: &DenseW<'_>, x: &[f32], rows: u64, cols: u64, out: &mut [f32]) {
    match w {
        DenseW::Bf16(buf) => matvec_bf16(buf, x, rows, cols, out),
        DenseW::Fp8 { data, scales } => matvec_fp8(data, scales, 0, rows, cols, x, out),
    }
}

pub fn matvec_dense_mt(w: &DenseW<'_>, x: &[f32], rows: u64, cols: u64, out: &mut [f32]) {
    match w {
        DenseW::Bf16(buf) => matvec_bf16_mt(buf, x, rows, cols, out),
        DenseW::Fp8 { data, scales } => {
            let rs = rows as usize;
            let cs = cols as usize;
            if rs == 0 || cs == 0 {
                return;
            }
            let isa = active_cpu_isa();
            if rs < K_MT_ROW_THRESHOLD {
                matvec_fp8_dispatch(data, scales, 0, rs, cs, x, out, isa);
                return;
            }
            let chunk_rows = (rs / rayon::current_num_threads().max(1)).clamp(64, K_MT_ROW_THRESHOLD);
            out[..rs]
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(ci, ochunk)| {
                    let r0 = ci * chunk_rows;
                    let nr = ochunk.len();
                    matvec_fp8_dispatch(data, scales, r0, nr, cs, x, ochunk, isa);
                });
        }
    }
}

pub fn matvec_dense_grouped_mt(
    w: &DenseW<'_>,
    x: &[f32],
    n_groups: u32,
    group_dim: u64,
    rank: u64,
    out: &mut [f32],
) {
    match w {
        DenseW::Bf16(buf) => matvec_bf16_grouped_mt(buf, x, n_groups, group_dim, rank, out),
        DenseW::Fp8 { data, scales } => {
            let total = (n_groups as usize) * (rank as usize);
            let gdim = group_dim as usize;
            let rk = rank as usize;
            if total == 0 || gdim == 0 || rk == 0 {
                return;
            }
            let isa = active_cpu_isa();
            if total < K_MT_ROW_THRESHOLD {
                for i in 0..total {
                    let g = i / rk;
                    matvec_fp8_dispatch(
                        data,
                        scales,
                        i,
                        1,
                        gdim,
                        &x[g * gdim..(g + 1) * gdim],
                        &mut out[i..i + 1],
                        isa,
                    );
                }
                return;
            }
            out[..total]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, o)| {
                    let g = i / rk;
                    let mut tmp = [0.0f32; 1];
                    matvec_fp8_dispatch(
                        data,
                        scales,
                        i,
                        1,
                        gdim,
                        &x[g * gdim..(g + 1) * gdim],
                        &mut tmp,
                        isa,
                    );
                    *o = tmp[0];
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aff_core::{hw_max_cpu_isa, set_cpu_isa_override};
    use aff_quant::float_to_bf16;

    #[test]
    fn bf16_and_fp8_all_isa_tiers_match_scalar() {
        let hw = hw_max_cpu_isa();
        let rows = 16u64;
        let cols = 160u64;
        let mut w_bf16 = vec![0u16; (rows * cols) as usize];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                w_bf16[r * cols as usize + c] = float_to_bf16(((r * 17 + c) as f32 * 0.13).sin());
            }
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.21).cos()).collect();
        let dw_bf16 = DenseW::Bf16(&w_bf16);

        let saved_mv = matvec_bf16_variant_get();
        for v in [1, 2] {
            matvec_bf16_variant(v);
            set_cpu_isa_override(0);
            let mut y_ref = vec![0.0f32; rows as usize];
            matvec_dense(&dw_bf16, &x, rows, cols, &mut y_ref);
            for isa in 1..=(hw as i32) {
                set_cpu_isa_override(isa);
                let mut y_got = vec![0.0f32; rows as usize];
                matvec_dense(&dw_bf16, &x, rows, cols, &mut y_got);
                for r in 0..rows as usize {
                    assert!((y_got[r] - y_ref[r]).abs() < 1e-3);
                }
            }
        }
        matvec_bf16_variant(saved_mv);

        // FP8
        let frows = 8u64;
        let fcols = 300u64;
        let sc_cols = fcols.div_ceil(128);
        let w_fp8: Vec<u8> = (0..(frows * fcols) as usize)
            .map(|i| {
                let code = ((i * 29 + 3) & 0xFF) as u8;
                if (code & 0x7F) == 0x7F { 0x05 } else { code }
            })
            .collect();
        let s_fp8: Vec<u8> = (0..(frows.div_ceil(128) * sc_cols) as usize)
            .map(|i| 125 + (i % 5) as u8)
            .collect();
        let fx: Vec<f32> = (0..fcols).map(|c| ((c as f32) * 0.07).sin()).collect();
        let dw_fp8 = DenseW::Fp8 {
            data: &w_fp8,
            scales: &s_fp8,
        };

        set_cpu_isa_override(0);
        let mut fy_ref = vec![0.0f32; frows as usize];
        matvec_dense(&dw_fp8, &fx, frows, fcols, &mut fy_ref);
        for isa in 1..=(hw as i32) {
            set_cpu_isa_override(isa);
            let mut fy_got = vec![0.0f32; frows as usize];
            matvec_dense(&dw_fp8, &fx, frows, fcols, &mut fy_got);
            for r in 0..frows as usize {
                assert!((fy_got[r] - fy_ref[r]).abs() < 1e-3);
            }
        }
        set_cpu_isa_override(-1);
    }
}
