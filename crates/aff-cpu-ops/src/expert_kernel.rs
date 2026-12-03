//! Runtime-dispatched AFF_Q2P875 / AFF_Q2P875Q4 CPU expert GEMV kernels.

use aff_core::{active_cpu_isa, AffQuant, CpuIsa};
use aff_quant::{
    bf16_to_float, block_scale_from_code, Codebook, QuantSpec, QuantizedMatrix,
};
use rayon::prelude::*;
use std::sync::atomic::{AtomicI32, Ordering};

static G_CPU_VARIANT: AtomicI32 = AtomicI32::new(-1);

pub fn cpu_kernel_variant(v: i32) {
    G_CPU_VARIANT.store(v, Ordering::Relaxed);
}

pub fn cpu_kernel_variant_get() -> i32 {
    let v = G_CPU_VARIANT.load(Ordering::Relaxed);
    if v >= 0 {
        v
    } else if active_cpu_isa() >= CpuIsa::Avx512Vbmi {
        4
    } else {
        2
    }
}

#[derive(Clone, Copy)]
pub struct ExpertMatrixView<'a> {
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub rscales: &'a [u8],
    pub rows: u64,
    pub cols: u64,
    pub spec: QuantSpec,
    pub quant: AffQuant,
}

#[inline]
pub fn view_of(q: &QuantizedMatrix) -> ExpertMatrixView<'_> {
    let quant = if q.spec.pair == 4 {
        AffQuant::Q2P875Q4
    } else {
        AffQuant::Q2P875
    };
    ExpertMatrixView {
        data: &q.data,
        scales: &q.scales,
        rscales: &q.rscales,
        rows: q.rows,
        cols: q.cols,
        spec: q.spec,
        quant,
    }
}

#[inline]
pub fn expert_stream_bytes(m: &ExpertMatrixView<'_>) -> u64 {
    if m.quant == AffQuant::MxFp4 {
        return m.rows * (m.cols / 2) + m.rows * (m.cols / 32);
    }
    let s = &m.spec;
    let codes = m.rows * (m.cols / (s.pair as u64)) * (s.code_bits as u64);
    let blocks = m.rows * (m.cols / (s.block as u64)) * (s.block_field_bits() as u64);
    codes.div_ceil(8) + blocks.div_ceil(8) + m.rows * if s.row_scale_f32 { 4 } else { 2 }
}

#[inline]
pub fn expert_row_slice<'a>(m: &ExpertMatrixView<'a>, lo: u64, hi: u64) -> ExpertMatrixView<'a> {
    if m.quant == AffQuant::MxFp4 {
        let data_off = (lo * (m.cols / 2)) as usize;
        let scale_off = (lo * (m.cols / 32)) as usize;
        return ExpertMatrixView {
            data: &m.data[data_off..],
            scales: &m.scales[scale_off..],
            rscales: &[],
            rows: hi - lo,
            cols: m.cols,
            spec: m.spec,
            quant: m.quant,
        };
    }
    let rs_stride = if m.spec.row_scale_f32 { 4usize } else { 2usize };
    let codes_row_bits = (m.cols / (m.spec.pair as u64)) * (m.spec.code_bits as u64);
    let field_row_bits = (m.cols / (m.spec.block as u64)) * (m.spec.block_field_bits() as u64);
    let data_off = (lo * codes_row_bits / 8) as usize;
    let scale_off = (lo * field_row_bits / 8) as usize;
    ExpertMatrixView {
        data: &m.data[data_off..],
        scales: &m.scales[scale_off..],
        rscales: &m.rscales[(lo as usize) * rs_stride..],
        rows: hi - lo,
        cols: m.cols,
        spec: m.spec,
        quant: m.quant,
    }
}

#[inline(always)]
fn read_u64_safe(slice: &[u8], byte_off: usize) -> u64 {
    if byte_off + 8 <= slice.len() {
        u64::from_le_bytes(slice[byte_off..byte_off + 8].try_into().unwrap())
    } else if byte_off < slice.len() {
        let mut buf = [0u8; 8];
        let rem = slice.len() - byte_off;
        buf[..rem].copy_from_slice(&slice[byte_off..]);
        u64::from_le_bytes(buf)
    } else {
        0
    }
}

#[inline(always)]
fn load_bits(slice: &[u8], bitpos: u64) -> u64 {
    let byte_off = (bitpos >> 3) as usize;
    let v = read_u64_safe(slice, byte_off);
    v >> (bitpos & 7)
}

#[inline(always)]
unsafe fn load_bits_raw(p: *const u8, len: usize, bitpos: u64) -> u64 {
    let byte_off = (bitpos >> 3) as usize;
    if byte_off + 8 <= len {
        let v = std::ptr::read_unaligned(p.add(byte_off) as *const u64);
        v.to_le() >> (bitpos & 7)
    } else if byte_off < len {
        let mut buf = [0u8; 8];
        let rem = len - byte_off;
        std::ptr::copy_nonoverlapping(p.add(byte_off), buf.as_mut_ptr(), rem);
        u64::from_le_bytes(buf) >> (bitpos & 7)
    } else {
        0
    }
}

#[inline(always)]
unsafe fn read_u64_raw(p: *const u8, len: usize, byte_off: usize) -> u64 {
    if byte_off + 8 <= len {
        std::ptr::read_unaligned(p.add(byte_off) as *const u64).to_le()
    } else if byte_off < len {
        let mut buf = [0u8; 8];
        let rem = len - byte_off;
        std::ptr::copy_nonoverlapping(p.add(byte_off), buf.as_mut_ptr(), rem);
        u64::from_le_bytes(buf)
    } else {
        0
    }
}

#[inline(always)]
fn rscale_of(rscales: &[u8], row: u64, f32_flag: bool) -> f32 {
    let r = row as usize;
    if f32_flag {
        f32::from_le_bytes(rscales[r * 4..(r + 1) * 4].try_into().unwrap())
    } else {
        bf16_to_float(u16::from_le_bytes(
            rscales[r * 2..(r + 1) * 2].try_into().unwrap(),
        ))
    }
}

#[inline(always)]
unsafe fn rscale_of_raw(rscales: *const u8, row: u64, f32_flag: bool) -> f32 {
    let r = row as usize;
    if f32_flag {
        let v = std::ptr::read_unaligned(rscales.add(r * 4) as *const u32).to_le();
        f32::from_bits(v)
    } else {
        let h = std::ptr::read_unaligned(rscales.add(r * 2) as *const u16).to_le();
        f32::from_bits((h as u32) << 16)
    }
}

pub fn expert_gemv_reference(
    m: &ExpertMatrixView<'_>,
    cb: &Codebook,
    x: &[f32],
    y: &mut [f32],
) {
    let s = &m.spec;
    let nblk = m.cols / (s.block as u64);
    let ipb = (s.block / s.pair) as u64;
    let smask = (1u32 << s.scale_bits) - 1;
    let fmask = (1u32 << s.block_field_bits()) - 1;
    let cmask = (1u32 << s.code_bits) - 1;
    let codes_row = m.cols / (s.pair as u64);
    let pair = s.pair as usize;

    for r in 0..m.rows {
        let rs = rscale_of(m.rscales, r, s.row_scale_f32);
        let mut acc = 0.0f64;
        for b in 0..nblk {
            let fbit = (r * nblk + b) * (s.block_field_bits() as u64);
            let field = (load_bits(m.scales, fbit) as u32) & fmask;
            let g = (field >> s.scale_bits) & (s.transforms() - 1);
            let var = field >> (s.scale_bits + s.sign_bits + s.rot_bits);
            let bs = rs
                * block_scale_from_code(field & smask, s)
                * if (g & 1) != 0 { -1.0f32 } else { 1.0f32 };
            let rh = if (g & 2) != 0 { pair / 2 } else { 0 };
            let v_clamped = var.min(cb.variants - 1);
            for i in 0..ipb {
                let cbit = (r * codes_row + b * ipb + i) * (s.code_bits as u64);
                let code = (load_bits(m.data, cbit) as u32) & cmask;
                let e = cb.entry(v_clamped, code);
                let c0 = (b * (s.block as u64) + i * (s.pair as u64)) as usize;
                for p in 0..pair {
                    acc += ((bs * e[(p + rh) % pair]) as f64) * (x[c0 + p] as f64);
                }
            }
        }
        y[r as usize] += acc as f32;
    }
}

#[repr(align(64))]
struct AlignedLut([[f32; 32]; 4]);

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn expert_gemv_run_avx1(
    data: *const u8,
    data_len: usize,
    scales: *const u8,
    scales_len: usize,
    rscales: *const u8,
    rows: u64,
    nblk: u64,
    codes_row: u64,
    fbits: u64,
    scale_bits: u32,
    smask: u32,
    fmask: u32,
    row_scale_f32: bool,
    lp_tbl: &[[f32; 32]; 4],
    hp_tbl: &[[f32; 32]; 4],
    xe_p: *const f32,
    xo_p: *const f32,
    w: f32,
    y: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    #[repr(align(32))]
    struct Tmp8([f32; 8]);

    for r in 0..rows {
        let rs = rscale_of_raw(rscales, r, row_scale_f32) * w;
        let cbase = r * codes_row * 5;
        let fbase = r * nblk * fbits;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut b = 0u64;
        while b + 1 < nblk {
            let fw = load_bits_raw(scales, scales_len, fbase + b * fbits);
            let f0 = (fw as u32) & fmask;
            let f1 = ((fw >> fbits) as u32) & fmask;
            let bs0 = rs * ((f0 & smask) as f32);
            let bs1 = rs * ((f1 & smask) as f32);
            if bs0 != 0.0f32 {
                let va = f0 >> scale_bits;
                let v0 = if va < 4 { va as usize } else { 0 };
                let w0 = load_bits_raw(data, data_len, cbase + b * 40);
                let mut vl = Tmp8([0.0; 8]);
                let mut vh = Tmp8([0.0; 8]);
                let lp = &lp_tbl[v0];
                let hp = &hp_tbl[v0];
                for i in 0..8usize {
                    let c = ((w0 >> (5 * i)) & 31) as usize;
                    vl.0[i] = lp[c];
                    vh.0[i] = hp[c];
                }
                let boff = (b as usize) * 8;
                let part = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_load_ps(vl.0.as_ptr()), _mm256_loadu_ps(xe_p.add(boff))),
                    _mm256_mul_ps(_mm256_load_ps(vh.0.as_ptr()), _mm256_loadu_ps(xo_p.add(boff))),
                );
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_set1_ps(bs0), part));
            }
            if bs1 != 0.0f32 {
                let vb = f1 >> scale_bits;
                let v1 = if vb < 4 { vb as usize } else { 0 };
                let w1 = load_bits_raw(data, data_len, cbase + (b + 1) * 40);
                let mut vl = Tmp8([0.0; 8]);
                let mut vh = Tmp8([0.0; 8]);
                let lp = &lp_tbl[v1];
                let hp = &hp_tbl[v1];
                for i in 0..8usize {
                    let c = ((w1 >> (5 * i)) & 31) as usize;
                    vl.0[i] = lp[c];
                    vh.0[i] = hp[c];
                }
                let boff = ((b + 1) as usize) * 8;
                let part = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_load_ps(vl.0.as_ptr()), _mm256_loadu_ps(xe_p.add(boff))),
                    _mm256_mul_ps(_mm256_load_ps(vh.0.as_ptr()), _mm256_loadu_ps(xo_p.add(boff))),
                );
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_set1_ps(bs1), part));
            }
            b += 2;
        }
        let sum = _mm256_add_ps(acc0, acc1);
        let h4 = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
        let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
        *y.add(r as usize) += _mm_cvtss_f32(h1);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn expert_gemv_run_avx2(
    data: *const u8,
    data_len: usize,
    scales: *const u8,
    scales_len: usize,
    rscales: *const u8,
    rows: u64,
    nblk: u64,
    codes_row: u64,
    fbits: u64,
    scale_bits: u32,
    smask: u32,
    fmask: u32,
    row_scale_f32: bool,
    lp_tbl: &[[f32; 32]; 4],
    hp_tbl: &[[f32; 32]; 4],
    xe_p: *const f32,
    xo_p: *const f32,
    w: f32,
    y: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let sh4 = _mm_setr_epi32(0, 5, 10, 15);
    let m31 = _mm_set1_epi32(31);
    for r in 0..rows {
        let rs = rscale_of_raw(rscales, r, row_scale_f32) * w;
        let cbase = r * codes_row * 5;
        let fbase = r * nblk * fbits;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut b = 0u64;
        while b + 1 < nblk {
            let fw = load_bits_raw(scales, scales_len, fbase + b * fbits);
            let f0 = (fw as u32) & fmask;
            let f1 = ((fw >> fbits) as u32) & fmask;
            let bs0 = rs * ((f0 & smask) as f32);
            let bs1 = rs * ((f1 & smask) as f32);
            if bs0 != 0.0f32 {
                let va = f0 >> scale_bits;
                let v0 = if va < 4 { va as usize } else { 0 };
                let w0 = load_bits_raw(data, data_len, cbase + b * 40);
                let c_lo = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(w0 as i32), sh4), m31);
                let c_hi = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((w0 >> 20) as i32), sh4), m31);
                let vidx = _mm256_inserti128_si256(_mm256_castsi128_si256(c_lo), c_hi, 1);
                let vlo = _mm256_i32gather_ps::<4>(lp_tbl[v0].as_ptr(), vidx);
                let vhi = _mm256_i32gather_ps::<4>(hp_tbl[v0].as_ptr(), vidx);
                let boff = (b as usize) * 8;
                let part = _mm256_fmadd_ps(
                    vlo,
                    _mm256_loadu_ps(xe_p.add(boff)),
                    _mm256_mul_ps(vhi, _mm256_loadu_ps(xo_p.add(boff))),
                );
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(bs0), part, acc0);
            }
            if bs1 != 0.0f32 {
                let vb = f1 >> scale_bits;
                let v1 = if vb < 4 { vb as usize } else { 0 };
                let w1 = load_bits_raw(data, data_len, cbase + (b + 1) * 40);
                let c_lo = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(w1 as i32), sh4), m31);
                let c_hi = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((w1 >> 20) as i32), sh4), m31);
                let vidx = _mm256_inserti128_si256(_mm256_castsi128_si256(c_lo), c_hi, 1);
                let vlo = _mm256_i32gather_ps::<4>(lp_tbl[v1].as_ptr(), vidx);
                let vhi = _mm256_i32gather_ps::<4>(hp_tbl[v1].as_ptr(), vidx);
                let boff = ((b + 1) as usize) * 8;
                let part = _mm256_fmadd_ps(
                    vlo,
                    _mm256_loadu_ps(xe_p.add(boff)),
                    _mm256_mul_ps(vhi, _mm256_loadu_ps(xo_p.add(boff))),
                );
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(bs1), part, acc1);
            }
            b += 2;
        }
        let sum = _mm256_add_ps(acc0, acc1);
        let h4 = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
        let h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
        *y.add(r as usize) += _mm_cvtss_f32(h1);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn expert_gemv_run_avx512(
    data: *const u8,
    data_len: usize,
    scales: *const u8,
    scales_len: usize,
    rscales: *const u8,
    rows: u64,
    nblk: u64,
    codes_row: u64,
    fbits: u64,
    scale_bits: u32,
    smask: u32,
    fmask: u32,
    row_scale_f32: bool,
    lp_tbl: &[[f32; 32]; 4],
    hp_tbl: &[[f32; 32]; 4],
    xe_p: *const f32,
    xo_p: *const f32,
    w: f32,
    y: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let mut lo0 = [_mm512_setzero_ps(); 4];
    let mut lo1 = [_mm512_setzero_ps(); 4];
    let mut hi0 = [_mm512_setzero_ps(); 4];
    let mut hi1 = [_mm512_setzero_ps(); 4];
    for v in 0..4usize {
        lo0[v] = _mm512_load_ps(lp_tbl[v].as_ptr());
        lo1[v] = _mm512_load_ps(lp_tbl[v].as_ptr().add(16));
        hi0[v] = _mm512_load_ps(hp_tbl[v].as_ptr());
        hi1[v] = _mm512_load_ps(hp_tbl[v].as_ptr().add(16));
    }
    let vshift = _mm512_set_epi64(35, 30, 25, 20, 15, 10, 5, 0);
    let vmask = _mm512_set1_epi64(31);
    let hi_half: __mmask16 = 0xFF00;

    for r in 0..rows {
        let rs = rscale_of_raw(rscales, r, row_scale_f32) * w;
        let cbase = r * codes_row * 5;
        let fbase = r * nblk * fbits;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut b = 0u64;
        while b + 3 < nblk {
            let fw0 = load_bits_raw(scales, scales_len, fbase + b * fbits);
            let fw1 = load_bits_raw(scales, scales_len, fbase + (b + 2) * fbits);
            let f0 = (fw0 as u32) & fmask;
            let f1 = ((fw0 >> fbits) as u32) & fmask;
            let f2 = (fw1 as u32) & fmask;
            let f3 = ((fw1 >> fbits) as u32) & fmask;
            let bs0 = rs * ((f0 & smask) as f32);
            let bs1 = rs * ((f1 & smask) as f32);
            let bs2 = rs * ((f2 & smask) as f32);
            let bs3 = rs * ((f3 & smask) as f32);

            if bs0 != 0.0f32 || bs1 != 0.0f32 {
                let va = f0 >> scale_bits;
                let vb = f1 >> scale_bits;
                let v_a = if va < 4 { va as usize } else { 0 };
                let v_b = if vb < 4 { vb as usize } else { 0 };
                let w0 = load_bits_raw(data, data_len, cbase + b * 40);
                let w1 = load_bits_raw(data, data_len, cbase + (b + 1) * 40);
                let c0 = _mm512_cvtepi64_epi32(_mm512_and_si512(
                    _mm512_srlv_epi64(_mm512_set1_epi64(w0 as i64), vshift),
                    vmask,
                ));
                let c1 = _mm512_cvtepi64_epi32(_mm512_and_si512(
                    _mm512_srlv_epi64(_mm512_set1_epi64(w1 as i64), vshift),
                    vmask,
                ));
                let vidx = _mm512_inserti64x4(_mm512_castsi256_si512(c0), c1, 1);
                let vlo = _mm512_mask_blend_ps(
                    hi_half,
                    _mm512_permutex2var_ps(lo0[v_a], vidx, lo1[v_a]),
                    _mm512_permutex2var_ps(lo0[v_b], vidx, lo1[v_b]),
                );
                let vhi = _mm512_mask_blend_ps(
                    hi_half,
                    _mm512_permutex2var_ps(hi0[v_a], vidx, hi1[v_a]),
                    _mm512_permutex2var_ps(hi0[v_b], vidx, hi1[v_b]),
                );
                let vs = _mm512_mask_blend_ps(hi_half, _mm512_set1_ps(bs0), _mm512_set1_ps(bs1));
                let boff = (b as usize) * 8;
                acc0 = _mm512_fmadd_ps(
                    vs,
                    _mm512_fmadd_ps(
                        vlo,
                        _mm512_loadu_ps(xe_p.add(boff)),
                        _mm512_mul_ps(vhi, _mm512_loadu_ps(xo_p.add(boff))),
                    ),
                    acc0,
                );
            }
            if bs2 != 0.0f32 || bs3 != 0.0f32 {
                let va = f2 >> scale_bits;
                let vb = f3 >> scale_bits;
                let v_a = if va < 4 { va as usize } else { 0 };
                let v_b = if vb < 4 { vb as usize } else { 0 };
                let w0 = load_bits_raw(data, data_len, cbase + (b + 2) * 40);
                let w1 = load_bits_raw(data, data_len, cbase + (b + 3) * 40);
                let c0 = _mm512_cvtepi64_epi32(_mm512_and_si512(
                    _mm512_srlv_epi64(_mm512_set1_epi64(w0 as i64), vshift),
                    vmask,
                ));
                let c1 = _mm512_cvtepi64_epi32(_mm512_and_si512(
                    _mm512_srlv_epi64(_mm512_set1_epi64(w1 as i64), vshift),
                    vmask,
                ));
                let vidx = _mm512_inserti64x4(_mm512_castsi256_si512(c0), c1, 1);
                let vlo = _mm512_mask_blend_ps(
                    hi_half,
                    _mm512_permutex2var_ps(lo0[v_a], vidx, lo1[v_a]),
                    _mm512_permutex2var_ps(lo0[v_b], vidx, lo1[v_b]),
                );
                let vhi = _mm512_mask_blend_ps(
                    hi_half,
                    _mm512_permutex2var_ps(hi0[v_a], vidx, hi1[v_a]),
                    _mm512_permutex2var_ps(hi0[v_b], vidx, hi1[v_b]),
                );
                let vs = _mm512_mask_blend_ps(hi_half, _mm512_set1_ps(bs2), _mm512_set1_ps(bs3));
                let boff = ((b + 2) as usize) * 8;
                acc1 = _mm512_fmadd_ps(
                    vs,
                    _mm512_fmadd_ps(
                        vlo,
                        _mm512_loadu_ps(xe_p.add(boff)),
                        _mm512_mul_ps(vhi, _mm512_loadu_ps(xo_p.add(boff))),
                    ),
                    acc1,
                );
            }
            b += 4;
        }
        while b + 1 < nblk {
            let fw = load_bits_raw(scales, scales_len, fbase + b * fbits);
            let f_a = (fw as u32) & fmask;
            let f_b = ((fw >> fbits) as u32) & fmask;
            let bs_a = rs * ((f_a & smask) as f32);
            let bs_b = rs * ((f_b & smask) as f32);
            if bs_a != 0.0f32 || bs_b != 0.0f32 {
                let va = f_a >> scale_bits;
                let vb = f_b >> scale_bits;
                let v_a = if va < 4 { va as usize } else { 0 };
                let v_b = if vb < 4 { vb as usize } else { 0 };
                let w0 = load_bits_raw(data, data_len, cbase + b * 40);
                let w1 = load_bits_raw(data, data_len, cbase + (b + 1) * 40);
                let c0 = _mm512_cvtepi64_epi32(_mm512_and_si512(
                    _mm512_srlv_epi64(_mm512_set1_epi64(w0 as i64), vshift),
                    vmask,
                ));
                let c1 = _mm512_cvtepi64_epi32(_mm512_and_si512(
                    _mm512_srlv_epi64(_mm512_set1_epi64(w1 as i64), vshift),
                    vmask,
                ));
                let vidx = _mm512_inserti64x4(_mm512_castsi256_si512(c0), c1, 1);
                let vlo = _mm512_mask_blend_ps(
                    hi_half,
                    _mm512_permutex2var_ps(lo0[v_a], vidx, lo1[v_a]),
                    _mm512_permutex2var_ps(lo0[v_b], vidx, lo1[v_b]),
                );
                let vhi = _mm512_mask_blend_ps(
                    hi_half,
                    _mm512_permutex2var_ps(hi0[v_a], vidx, hi1[v_a]),
                    _mm512_permutex2var_ps(hi0[v_b], vidx, hi1[v_b]),
                );
                let vs = _mm512_mask_blend_ps(hi_half, _mm512_set1_ps(bs_a), _mm512_set1_ps(bs_b));
                let boff = (b as usize) * 8;
                acc0 = _mm512_fmadd_ps(
                    vs,
                    _mm512_fmadd_ps(
                        vlo,
                        _mm512_loadu_ps(xe_p.add(boff)),
                        _mm512_mul_ps(vhi, _mm512_loadu_ps(xo_p.add(boff))),
                    ),
                    acc0,
                );
            }
            b += 2;
        }
        *y.add(r as usize) += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,fma")]
unsafe fn expert_gemv_run_avx512vbmi(
    data: *const u8,
    data_len: usize,
    scales: *const u8,
    scales_len: usize,
    rscales: *const u8,
    rows: u64,
    nblk: u64,
    codes_row: u64,
    fbits: u64,
    scale_bits: u32,
    smask: u32,
    fmask: u32,
    row_scale_f32: bool,
    lp_tbl: &[[f32; 32]; 4],
    hp_tbl: &[[f32; 32]; 4],
    xe_p: *const f32,
    xo_p: *const f32,
    w: f32,
    y: *mut f32,
    variant: i32,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let mut lo0 = [_mm512_setzero_ps(); 4];
    let mut lo1 = [_mm512_setzero_ps(); 4];
    let mut hi0 = [_mm512_setzero_ps(); 4];
    let mut hi1 = [_mm512_setzero_ps(); 4];
    for v in 0..4usize {
        lo0[v] = _mm512_load_ps(lp_tbl[v].as_ptr());
        lo1[v] = _mm512_load_ps(lp_tbl[v].as_ptr().add(16));
        hi0[v] = _mm512_load_ps(hp_tbl[v].as_ptr());
        hi1[v] = _mm512_load_ps(hp_tbl[v].as_ptr().add(16));
    }

    let k_code_ctl = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 5, 10, 15, 20, 25, 30, 35, 0, 5, 10, 15, 20, 25, 30, 35,
    ));
    let k_field_ctl =
        _mm512_castsi128_si512(_mm_setr_epi8(0, 6, 12, 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    let k_code31 = _mm512_set1_epi32(31);
    let k_fmask = _mm512_set1_epi32(fmask as i32);
    let k_smask = _mm512_set1_epi32(smask as i32);
    let k_bcast01 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let k_bcast23 = _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    let hi_half: __mmask16 = 0xFF00;
    let k_scale_shift = _mm_cvtsi32_si128(scale_bits as i32);
    let v4 = variant == 4;
    let v5 = variant == 5;

    for r in 0..rows {
        let rs = rscale_of_raw(rscales, r, row_scale_f32) * w;
        let cbase = r * codes_row * 5;
        let fbase = r * nblk * fbits;
        let cp_off = (cbase >> 3) as usize;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut b = 0u64;
        while b + 3 < nblk {
            let mut vr = [0usize; 4];
            let vs01;
            let vs23;
            if v4 {
                let fw = read_u64_raw(scales, scales_len, ((fbase + b * fbits) >> 3) as usize);
                let f4 = _mm512_and_si512(
                    _mm512_cvtepu8_epi32(_mm512_castsi512_si128(
                        _mm512_multishift_epi64_epi8(
                            k_field_ctl,
                            _mm512_castsi128_si512(_mm_cvtsi64_si128(fw as i64)),
                        ),
                    )),
                    k_fmask,
                );
                let bs4 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_and_si512(f4, k_smask)),
                    _mm512_set1_ps(rs),
                );
                #[repr(align(16))]
                struct Vtmp([u32; 4]);
                let mut vtmp = Vtmp([0; 4]);
                _mm_store_si128(
                    vtmp.0.as_mut_ptr() as *mut __m128i,
                    _mm512_castsi512_si128(_mm512_srl_epi32(f4, k_scale_shift)),
                );
                for j in 0..4 {
                    vr[j] = if vtmp.0[j] < 4 { vtmp.0[j] as usize } else { 0 };
                }
                vs01 = _mm512_permutexvar_ps(k_bcast01, bs4);
                vs23 = _mm512_permutexvar_ps(k_bcast23, bs4);
            } else {
                let fw0 = load_bits_raw(scales, scales_len, fbase + b * fbits);
                let fw1 = load_bits_raw(scales, scales_len, fbase + (b + 2) * fbits);
                let f0 = (fw0 as u32) & fmask;
                let f1 = ((fw0 >> fbits) as u32) & fmask;
                let f2 = (fw1 as u32) & fmask;
                let f3 = ((fw1 >> fbits) as u32) & fmask;
                let b0 = rs * ((f0 & smask) as f32);
                let b1 = rs * ((f1 & smask) as f32);
                let b2 = rs * ((f2 & smask) as f32);
                let b3 = rs * ((f3 & smask) as f32);
                vr[0] = if (f0 >> scale_bits) < 4 { (f0 >> scale_bits) as usize } else { 0 };
                vr[1] = if (f1 >> scale_bits) < 4 { (f1 >> scale_bits) as usize } else { 0 };
                vr[2] = if (f2 >> scale_bits) < 4 { (f2 >> scale_bits) as usize } else { 0 };
                vr[3] = if (f3 >> scale_bits) < 4 { (f3 >> scale_bits) as usize } else { 0 };
                if b0 == 0.0f32 && b1 == 0.0f32 && b2 == 0.0f32 && b3 == 0.0f32 {
                    b += 4;
                    continue;
                }
                vs01 = _mm512_mask_blend_ps(hi_half, _mm512_set1_ps(b0), _mm512_set1_ps(b1));
                vs23 = _mm512_mask_blend_ps(hi_half, _mm512_set1_ps(b2), _mm512_set1_ps(b3));
            }
            {
                let cw0 = read_u64_raw(data, data_len, cp_off + (b as usize) * 5);
                let cw1 = read_u64_raw(data, data_len, cp_off + (b as usize) * 5 + 5);
                let cd = _mm512_castsi128_si512(_mm_set_epi64x(cw1 as i64, cw0 as i64));
                let vidx = _mm512_and_si512(
                    _mm512_cvtepu8_epi32(_mm512_castsi512_si128(
                        _mm512_multishift_epi64_epi8(k_code_ctl, cd),
                    )),
                    k_code31,
                );
                let (vlo, vhi) = if v5 && vr[0] == vr[1] {
                    (
                        _mm512_permutex2var_ps(lo0[vr[0]], vidx, lo1[vr[0]]),
                        _mm512_permutex2var_ps(hi0[vr[0]], vidx, hi1[vr[0]]),
                    )
                } else {
                    (
                        _mm512_mask_blend_ps(
                            hi_half,
                            _mm512_permutex2var_ps(lo0[vr[0]], vidx, lo1[vr[0]]),
                            _mm512_permutex2var_ps(lo0[vr[1]], vidx, lo1[vr[1]]),
                        ),
                        _mm512_mask_blend_ps(
                            hi_half,
                            _mm512_permutex2var_ps(hi0[vr[0]], vidx, hi1[vr[0]]),
                            _mm512_permutex2var_ps(hi0[vr[1]], vidx, hi1[vr[1]]),
                        ),
                    )
                };
                let boff = (b as usize) * 8;
                acc0 = _mm512_fmadd_ps(
                    vs01,
                    _mm512_fmadd_ps(
                        vlo,
                        _mm512_loadu_ps(xe_p.add(boff)),
                        _mm512_mul_ps(vhi, _mm512_loadu_ps(xo_p.add(boff))),
                    ),
                    acc0,
                );
            }
            {
                let cw0 = read_u64_raw(data, data_len, cp_off + ((b + 2) as usize) * 5);
                let cw1 = read_u64_raw(data, data_len, cp_off + ((b + 2) as usize) * 5 + 5);
                let cd = _mm512_castsi128_si512(_mm_set_epi64x(cw1 as i64, cw0 as i64));
                let vidx = _mm512_and_si512(
                    _mm512_cvtepu8_epi32(_mm512_castsi512_si128(
                        _mm512_multishift_epi64_epi8(k_code_ctl, cd),
                    )),
                    k_code31,
                );
                let (vlo, vhi) = if v5 && vr[2] == vr[3] {
                    (
                        _mm512_permutex2var_ps(lo0[vr[2]], vidx, lo1[vr[2]]),
                        _mm512_permutex2var_ps(hi0[vr[2]], vidx, hi1[vr[2]]),
                    )
                } else {
                    (
                        _mm512_mask_blend_ps(
                            hi_half,
                            _mm512_permutex2var_ps(lo0[vr[2]], vidx, lo1[vr[2]]),
                            _mm512_permutex2var_ps(lo0[vr[3]], vidx, lo1[vr[3]]),
                        ),
                        _mm512_mask_blend_ps(
                            hi_half,
                            _mm512_permutex2var_ps(hi0[vr[2]], vidx, hi1[vr[2]]),
                            _mm512_permutex2var_ps(hi0[vr[3]], vidx, hi1[vr[3]]),
                        ),
                    )
                };
                let boff = ((b + 2) as usize) * 8;
                acc1 = _mm512_fmadd_ps(
                    vs23,
                    _mm512_fmadd_ps(
                        vlo,
                        _mm512_loadu_ps(xe_p.add(boff)),
                        _mm512_mul_ps(vhi, _mm512_loadu_ps(xo_p.add(boff))),
                    ),
                    acc1,
                );
            }
            b += 4;
        }
        while b + 1 < nblk {
            let fw = load_bits_raw(scales, scales_len, fbase + b * fbits);
            let f_a = (fw as u32) & fmask;
            let f_b = ((fw >> fbits) as u32) & fmask;
            let bs_a = rs * ((f_a & smask) as f32);
            let bs_b = rs * ((f_b & smask) as f32);
            if bs_a != 0.0f32 || bs_b != 0.0f32 {
                let va = f_a >> scale_bits;
                let vb = f_b >> scale_bits;
                let v_a = if va < 4 { va as usize } else { 0 };
                let v_b = if vb < 4 { vb as usize } else { 0 };
                let vs = _mm512_mask_blend_ps(hi_half, _mm512_set1_ps(bs_a), _mm512_set1_ps(bs_b));
                let cw0 = read_u64_raw(data, data_len, cp_off + (b as usize) * 5);
                let cw1 = read_u64_raw(data, data_len, cp_off + (b as usize) * 5 + 5);
                let cd = _mm512_castsi128_si512(_mm_set_epi64x(cw1 as i64, cw0 as i64));
                let vidx = _mm512_and_si512(
                    _mm512_cvtepu8_epi32(_mm512_castsi512_si128(
                        _mm512_multishift_epi64_epi8(k_code_ctl, cd),
                    )),
                    k_code31,
                );
                let (vlo, vhi) = if v5 && v_a == v_b {
                    (
                        _mm512_permutex2var_ps(lo0[v_a], vidx, lo1[v_a]),
                        _mm512_permutex2var_ps(hi0[v_a], vidx, hi1[v_a]),
                    )
                } else {
                    (
                        _mm512_mask_blend_ps(
                            hi_half,
                            _mm512_permutex2var_ps(lo0[v_a], vidx, lo1[v_a]),
                            _mm512_permutex2var_ps(lo0[v_b], vidx, lo1[v_b]),
                        ),
                        _mm512_mask_blend_ps(
                            hi_half,
                            _mm512_permutex2var_ps(hi0[v_a], vidx, hi1[v_a]),
                            _mm512_permutex2var_ps(hi0[v_b], vidx, hi1[v_b]),
                        ),
                    )
                };
                let boff = (b as usize) * 8;
                acc0 = _mm512_fmadd_ps(
                    vs,
                    _mm512_fmadd_ps(
                        vlo,
                        _mm512_loadu_ps(xe_p.add(boff)),
                        _mm512_mul_ps(vhi, _mm512_loadu_ps(xo_p.add(boff))),
                    ),
                    acc0,
                );
            }
            b += 2;
        }
        *y.add(r as usize) += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
}

/// Row-major MXFP4 (E2M1 LowFirst nibbles + E8M0 block-32 scales, no rscales) CPU GEMV.
pub fn expert_gemv_mxfp4_scaled(
    m: &ExpertMatrixView<'_>,
    x: &[f32],
    weight_scale: f32,
    y: &mut [f32],
) {
    assert_eq!(m.cols % 32, 0, "MXFP4 cols must be a multiple of 32");
    const K_E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    #[inline(always)]
    fn e2m1(nib: u8) -> f32 {
        let mag = K_E2M1_MAG[(nib & 7) as usize];
        if (nib & 8) != 0 {
            -mag
        } else {
            mag
        }
    }
    #[inline(always)]
    fn e8m0(e: u8) -> f32 {
        if e == 0 {
            f32::from_bits(0x0040_0000)
        } else {
            f32::from_bits((e as u32) << 23)
        }
    }

    let nblk = (m.cols / 32) as usize;
    let packed_row = (m.cols / 2) as usize;
    for r in 0..m.rows as usize {
        let drow = &m.data[r * packed_row..(r + 1) * packed_row];
        let srow = &m.scales[r * nblk..(r + 1) * nblk];
        let mut acc = 0.0f32;
        for b in 0..nblk {
            let scale = e8m0(srow[b]);
            let pb = &drow[b * 16..(b + 1) * 16];
            let xb = &x[b * 32..(b + 1) * 32];
            let mut blk_acc = 0.0f32;
            for i in 0..16 {
                let byte = pb[i];
                blk_acc +=
                    e2m1(byte & 0x0F) * xb[2 * i] + e2m1((byte >> 4) & 0x0F) * xb[2 * i + 1];
            }
            acc += scale * blk_acc;
        }
        y[r] += weight_scale * acc;
    }
}

pub fn expert_gemv_scaled(
    m: &ExpertMatrixView<'_>,
    cb: &Codebook,
    x: &[f32],
    w: f32,
    y: &mut [f32],
) {
    if m.quant == AffQuant::MxFp4 {
        expert_gemv_mxfp4_scaled(m, x, w, y);
        return;
    }
    let s = &m.spec;
    let fast = s.block == 16
        && s.pair == 2
        && s.code_bits == 5
        && s.block_field_bits() <= 8
        && cb.pair == 2
        && cb.k == 32
        && (m.cols % 32) == 0;
    if !fast {
        let mut tmp = vec![0.0f32; m.rows as usize];
        expert_gemv_reference(m, cb, x, &mut tmp);
        for r in 0..m.rows as usize {
            y[r] += w * tmp[r];
        }
        return;
    }

    let nblk = m.cols / 16;
    let smask = (1u32 << s.scale_bits) - 1;
    let fmask = (1u32 << s.block_field_bits()) - 1;
    let fbits = s.block_field_bits() as u64;
    let codes_row = m.cols / 2;
    let npair = (m.cols / 2) as usize;

    let mut xe = Vec::with_capacity(npair);
    let mut xo = Vec::with_capacity(npair);
    for i in 0..npair {
        xe.push(x[2 * i]);
        xo.push(x[2 * i + 1]);
    }

    let isa = active_cpu_isa();
    let eff_var = cpu_kernel_variant_get();
    if eff_var == 1 || isa == CpuIsa::Scalar {
        for r in 0..m.rows {
            let rs = rscale_of(m.rscales, r, s.row_scale_f32) * w;
            let cbase = r * codes_row * 5;
            let fbase = r * nblk * fbits;
            let mut acc = 0.0f32;
            for b in 0..nblk {
                let field = (load_bits(m.scales, fbase + b * fbits) as u32) & fmask;
                let bs = rs * ((field & smask) as f32);
                if bs == 0.0f32 {
                    continue;
                }
                let var = field >> s.scale_bits;
                let v_idx = if var < cb.variants { var } else { 0 };
                let bits = load_bits(m.data, cbase + b * 40);
                let mut part = 0.0f32;
                for i in 0..8usize {
                    let e = cb.entry(v_idx, ((bits >> (5 * i)) & 31) as u32);
                    let idx = (b as usize) * 8 + i;
                    part += e[0] * xe[idx] + e[1] * xo[idx];
                }
                acc += bs * part;
            }
            y[r as usize] += acc;
        }
        return;
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        let mut l = AlignedLut([[0.0f32; 32]; 4]);
        let mut h = AlignedLut([[0.0f32; 32]; 4]);
        for v in 0..4u32 {
            let vv = if v < cb.variants { v } else { 0 };
            for c in 0..32u32 {
                let e = cb.entry(vv, c);
                l.0[v as usize][c as usize] = e[0];
                h.0[v as usize][c as usize] = e[1];
            }
        }
        if isa >= CpuIsa::Avx512Vbmi
            && (3..=5).contains(&eff_var)
            && (m.cols % 64) == 0
        {
            expert_gemv_run_avx512vbmi(
                m.data.as_ptr(),
                m.data.len(),
                m.scales.as_ptr(),
                m.scales.len(),
                m.rscales.as_ptr(),
                m.rows,
                nblk,
                codes_row,
                fbits,
                s.scale_bits,
                smask,
                fmask,
                s.row_scale_f32,
                &l.0,
                &h.0,
                xe.as_ptr(),
                xo.as_ptr(),
                w,
                y.as_mut_ptr(),
                eff_var,
            );
            return;
        }
        if isa >= CpuIsa::Avx512 {
            expert_gemv_run_avx512(
                m.data.as_ptr(),
                m.data.len(),
                m.scales.as_ptr(),
                m.scales.len(),
                m.rscales.as_ptr(),
                m.rows,
                nblk,
                codes_row,
                fbits,
                s.scale_bits,
                smask,
                fmask,
                s.row_scale_f32,
                &l.0,
                &h.0,
                xe.as_ptr(),
                xo.as_ptr(),
                w,
                y.as_mut_ptr(),
            );
            return;
        }
        if isa == CpuIsa::Avx2 {
            expert_gemv_run_avx2(
                m.data.as_ptr(),
                m.data.len(),
                m.scales.as_ptr(),
                m.scales.len(),
                m.rscales.as_ptr(),
                m.rows,
                nblk,
                codes_row,
                fbits,
                s.scale_bits,
                smask,
                fmask,
                s.row_scale_f32,
                &l.0,
                &h.0,
                xe.as_ptr(),
                xo.as_ptr(),
                w,
                y.as_mut_ptr(),
            );
            return;
        }
        if isa == CpuIsa::Avx1 {
            expert_gemv_run_avx1(
                m.data.as_ptr(),
                m.data.len(),
                m.scales.as_ptr(),
                m.scales.len(),
                m.rscales.as_ptr(),
                m.rows,
                nblk,
                codes_row,
                fbits,
                s.scale_bits,
                smask,
                fmask,
                s.row_scale_f32,
                &l.0,
                &h.0,
                xe.as_ptr(),
                xo.as_ptr(),
                w,
                y.as_mut_ptr(),
            );
        }
    }
}

pub fn expert_gemv_scaled_mt(
    m: &ExpertMatrixView<'_>,
    cb: &Codebook,
    x: &[f32],
    w: f32,
    y: &mut [f32],
) {
    let rs = m.rows as usize;
    if rs < 256 {
        expert_gemv_scaled(m, cb, x, w, y);
        return;
    }
    let chunk_rows = (rs / rayon::current_num_threads().max(1)).clamp(64, 256);
    y[..rs]
        .par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(ci, ychunk)| {
            let lo = (ci * chunk_rows) as u64;
            let hi = lo + (ychunk.len() as u64);
            let slice = expert_row_slice(m, lo, hi);
            expert_gemv_scaled(&slice, cb, x, w, ychunk);
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use aff_core::{hw_max_cpu_isa, set_cpu_isa_override, AffQuant};
    use aff_quant::{expert_quant_spec, quantize_matrix};

    #[test]
    fn expert_gemv_all_isa_tiers_and_variants_match_reference() {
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
                cb.v[idx] = (c as f32 - 15.5) * (0.05 + 0.01 * (v as f32));
                cb.v[idx + 1] = (15.5 - c as f32) * (0.04 + 0.015 * (v as f32));
            }
        }
        let rows = 16u64;
        let cols = 128u64;
        let mut w = vec![0.0f32; (rows * cols) as usize];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                if r == 2 && (32..64).contains(&c) {
                    continue;
                }
                w[r * cols as usize + c] = (((r * cols as usize + c) as f32) * 0.31).sin() * 1.1;
            }
        }
        let q = quantize_matrix(&w, rows, cols, &spec, &cb, None, None).unwrap();
        let view = view_of(&q);
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.19).cos()).collect();

        let hw = hw_max_cpu_isa();
        let saved_kv = G_CPU_VARIANT.load(Ordering::Relaxed);
        set_cpu_isa_override(0);
        cpu_kernel_variant(1);
        let mut y_ref = vec![0.5f32; rows as usize];
        expert_gemv_scaled(&view, &cb, &x, 0.75, &mut y_ref);

        for isa in 0..=(hw as i32) {
            set_cpu_isa_override(isa);
            for kv in [1, 2, 4] {
                cpu_kernel_variant(kv);
                let mut y_got = vec![0.5f32; rows as usize];
                expert_gemv_scaled(&view, &cb, &x, 0.75, &mut y_got);
                for r in 0..rows as usize {
                    assert!(
                        (y_got[r] - y_ref[r]).abs() < 1e-4,
                        "isa={isa} kv={kv} row={r}: got={} ref={}",
                        y_got[r],
                        y_ref[r]
                    );
                }
            }
        }
        G_CPU_VARIANT.store(saved_kv, Ordering::Relaxed);
        set_cpu_isa_override(-1);
    }

    #[test]
    fn expert_gemv_mxfp4_matches_dequant_dot() {
        use aff_quant::{mxfp4_dequant, NibbleOrder};

        let rows = 300u64;
        let cols = 128u64;
        let packed_row = (cols / 2) as usize;
        let nblk = (cols / 32) as usize;

        let mut data = vec![0u8; (rows as usize) * packed_row];
        let mut scales = vec![0u8; (rows as usize) * nblk];
        for (i, b) in data.iter_mut().enumerate() {
            let lo = ((i * 5 + 3) % 16) as u8;
            let hi = ((i * 11 + 7) % 16) as u8;
            *b = lo | (hi << 4);
        }
        for (i, s) in scales.iter_mut().enumerate() {
            *s = if i % 17 == 0 {
                0
            } else {
                122u8 + (i % 10) as u8
            };
        }

        let x: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.23 - 0.5).sin() * 1.3)
            .collect();
        let weight_scale = 0.625f32;

        let mut deq = vec![0.0f32; (rows * cols) as usize];
        assert!(mxfp4_dequant(
            &data,
            &scales,
            rows,
            cols,
            &mut deq,
            NibbleOrder::LowFirst,
        ));

        let init_y = 0.375f32;
        let mut y_ref = vec![init_y; rows as usize];
        for r in 0..rows as usize {
            let mut dot = 0.0f32;
            let wrow = &deq[r * (cols as usize)..(r + 1) * (cols as usize)];
            for c in 0..cols as usize {
                dot += wrow[c] * x[c];
            }
            y_ref[r] += weight_scale * dot;
        }

        let view = ExpertMatrixView {
            data: &data,
            scales: &scales,
            rscales: &[],
            rows,
            cols,
            spec: expert_quant_spec(AffQuant::Q2P875Q4 as u32),
            quant: AffQuant::MxFp4,
        };
        let dummy_cb = Codebook {
            variants: 2,
            k: 1024,
            pair: 4,
            v: Vec::new(),
        };

        assert_eq!(
            expert_stream_bytes(&view),
            rows * (cols / 2) + rows * (cols / 32)
        );

        let mut y_single = vec![init_y; rows as usize];
        expert_gemv_scaled(&view, &dummy_cb, &x, weight_scale, &mut y_single);

        let mut y_mt = vec![init_y; rows as usize];
        expert_gemv_scaled_mt(&view, &dummy_cb, &x, weight_scale, &mut y_mt);

        for r in 0..rows as usize {
            assert!(
                (y_single[r] - y_ref[r]).abs() < 1e-4,
                "single row={r}: got={} ref={}",
                y_single[r],
                y_ref[r]
            );
            assert!(
                (y_mt[r] - y_ref[r]).abs() < 1e-4,
                "mt row={r}: got={} ref={}",
                y_mt[r],
                y_ref[r]
            );
        }
    }
}
