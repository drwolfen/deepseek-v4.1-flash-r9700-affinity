//! Decoders and converters for DeepSeek checkpoint source dtypes: MXFP4 (E2M1 + UE8M0),
//! OCP FP8-E4M3fn (with UE8M0 block scales), and BF16.

use rayon::prelude::*;

/// Nibble packing order within a byte for MXFP4.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NibbleOrder {
    LowFirst = 0,
    HighFirst = 1,
}

const K_FP4: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const fn build_e8m0_table() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    // i = 0 -> 2^-127 (subnormal f32: mantissa bit 22 set, exponent 0)
    t[0] = f32::from_bits(0x0040_0000);
    let mut i = 1usize;
    while i < 255 {
        t[i] = f32::from_bits((i as u32) << 23);
        i += 1;
    }
    t[255] = f32::NAN;
    t
}

const fn build_e4m3_table() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let sign = ((i >> 7) & 1) as u32;
        let exp = (i >> 3) & 0xF;
        let mant = i & 0x7;
        let bits = if exp == 0 {
            if mant == 0 {
                sign << 31
            } else {
                // subnormal: mant * 2^-9
                // Normalize mant (1..7) into IEEE f32
                let shift = (mant as u32).leading_zeros() - 29; // 0..2 for 4..7, 2..3, 1
                let norm_mant = ((mant as u32) << (shift + 1)) & 0x7;
                let f32_exp = (127 - 7 - shift) as u32;
                (sign << 31) | (f32_exp << 23) | (norm_mant << 20)
            }
        } else if exp == 0xF && mant == 0x7 {
            0x7FC0_0000u32 | (sign << 31)
        } else {
            let f32_exp = (exp as u32) + 120;
            (sign << 31) | (f32_exp << 23) | ((mant as u32) << 20)
        };
        t[i] = f32::from_bits(bits);
        i += 1;
    }
    t
}

static E8M0_LUT: [f32; 256] = build_e8m0_table();
pub static E4M3_LUT: [f32; 256] = build_e4m3_table();

/// Decodes OCP E8M0 scale byte: `2^(e - 127)`, with `0xFF` as NaN.
#[inline]
pub fn e8m0_to_float(e: u8) -> f32 {
    E8M0_LUT[e as usize]
}

/// Decodes OCP FP8-E4M3fn byte (`0x7F`/`0xFF` are NaN).
#[inline]
pub fn fp8_e4m3_to_float(v: u8) -> f32 {
    E4M3_LUT[v as usize]
}

/// Decodes E2M1 4-bit nibble (`0..15`).
#[inline]
pub fn fp4_e2m1_to_float(nibble: u8) -> f32 {
    K_FP4[(nibble & 0xF) as usize]
}

#[inline]
pub fn bf16_to_float(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Round-to-nearest-even float32 -> BF16, preserving quiet NaN payloads.
#[inline]
pub fn float_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7F80_0000) == 0x7F80_0000 && (u & 0x007F_FFFF) != 0 {
        return ((u >> 16) | 0x40) as u16;
    }
    let r = u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1);
    (r >> 16) as u16
}

/// MXFP4 -> float32. `packed` has `rows * (cols/2)` bytes; `scales` has `rows * (cols/32)` E8M0 bytes.
pub fn mxfp4_dequant(
    packed: &[u8],
    scales: &[u8],
    rows: u64,
    cols: u64,
    out: &mut [f32],
    order: NibbleOrder,
) -> bool {
    const K_BLOCK: u64 = 32;
    if cols % K_BLOCK != 0 {
        return false;
    }
    let nblk = cols / K_BLOCK;
    let packed_row = cols / 2;
    let expected_packed = (rows * packed_row) as usize;
    let expected_scales = (rows * nblk) as usize;
    let expected_out = (rows * cols) as usize;
    if packed.len() < expected_packed || scales.len() < expected_scales || out.len() < expected_out {
        return false;
    }
    if rows == 0 || cols == 0 {
        return true;
    }

    let dequant_row = |pr: &[u8], sr: &[u8], orow: &mut [f32]| {
        for b in 0..nblk as usize {
            let s = E8M0_LUT[sr[b] as usize];
            let pb = &pr[b * 16..(b + 1) * 16];
            let ob = &mut orow[b * 32..(b + 1) * 32];
            for i in 0..16 {
                let byte = pb[i];
                let lo = (byte & 0x0F) as usize;
                let hi = ((byte >> 4) & 0x0F) as usize;
                match order {
                    NibbleOrder::LowFirst => {
                        ob[2 * i] = K_FP4[lo] * s;
                        ob[2 * i + 1] = K_FP4[hi] * s;
                    }
                    NibbleOrder::HighFirst => {
                        ob[2 * i] = K_FP4[hi] * s;
                        ob[2 * i + 1] = K_FP4[lo] * s;
                    }
                }
            }
        }
    };

    let pr_sz = packed_row as usize;
    let sr_sz = nblk as usize;
    let or_sz = cols as usize;
    if expected_out >= 65536 {
        out[..expected_out]
            .par_chunks_exact_mut(or_sz)
            .enumerate()
            .for_each(|(r, orow)| {
                let pr = &packed[r * pr_sz..(r + 1) * pr_sz];
                let sr = &scales[r * sr_sz..(r + 1) * sr_sz];
                dequant_row(pr, sr, orow);
            });
    } else {
        for r in 0..rows as usize {
            let pr = &packed[r * pr_sz..(r + 1) * pr_sz];
            let sr = &scales[r * sr_sz..(r + 1) * sr_sz];
            let orow = &mut out[r * or_sz..(r + 1) * or_sz];
            dequant_row(pr, sr, orow);
        }
    }
    true
}

/// FP8-E4M3 with per-(`block_rows` x `block_cols`) E8M0 block scale -> float32.
pub fn fp8_block_dequant(
    weight: &[u8],
    scales: &[u8],
    rows: u64,
    cols: u64,
    block_rows: u64,
    block_cols: u64,
    out: &mut [f32],
) -> bool {
    if block_rows == 0 || block_cols == 0 {
        return false;
    }
    let total = (rows * cols) as usize;
    let sr_n = rows.div_ceil(block_rows);
    let sc_n = cols.div_ceil(block_cols);
    if weight.len() < total || scales.len() < (sr_n * sc_n) as usize || out.len() < total {
        return false;
    }
    if rows == 0 || cols == 0 {
        return true;
    }

    let c_sz = cols as usize;
    let br = block_rows as usize;
    let bc = block_cols as usize;
    let sc_cols = sc_n as usize;

    let dequant_row = |r: usize, wr: &[u8], orow: &mut [f32]| {
        let srow = &scales[(r / br) * sc_cols..(r / br + 1) * sc_cols];
        for c in 0..c_sz {
            orow[c] = E4M3_LUT[wr[c] as usize] * E8M0_LUT[srow[c / bc] as usize];
        }
    };

    if total >= 65536 {
        out[..total]
            .par_chunks_exact_mut(c_sz)
            .enumerate()
            .for_each(|(r, orow)| {
                let wr = &weight[r * c_sz..(r + 1) * c_sz];
                dequant_row(r, wr, orow);
            });
    } else {
        for r in 0..rows as usize {
            let wr = &weight[r * c_sz..(r + 1) * c_sz];
            let orow = &mut out[r * c_sz..(r + 1) * c_sz];
            dequant_row(r, wr, orow);
        }
    }
    true
}

pub fn bf16_dequant(src: &[u16], out: &mut [f32]) {
    let n = src.len().min(out.len());
    for i in 0..n {
        out[i] = bf16_to_float(src[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_decoders_match_ocp_spec() {
        assert!((e8m0_to_float(127) - 1.0).abs() == 0.0);
        assert!((e8m0_to_float(128) - 2.0).abs() == 0.0);
        assert!((e8m0_to_float(0) - 2.0f32.powi(-127)).abs() == 0.0);
        assert!(e8m0_to_float(255).is_nan());

        assert_eq!(fp8_e4m3_to_float(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(fp8_e4m3_to_float(0x80).to_bits(), (-0.0f32).to_bits());
        assert!((fp8_e4m3_to_float(0x01) - 2.0f32.powi(-9)).abs() == 0.0);
        assert!((fp8_e4m3_to_float(0x07) - 7.0 * 2.0f32.powi(-9)).abs() == 0.0);
        assert!((fp8_e4m3_to_float(0x38) - 1.0).abs() == 0.0);
        assert!((fp8_e4m3_to_float(0x7E) - 448.0).abs() == 0.0);
        assert!((fp8_e4m3_to_float(0xFE) + 448.0).abs() == 0.0);
        assert!(fp8_e4m3_to_float(0x7F).is_nan());
        assert!(fp8_e4m3_to_float(0xFF).is_nan());

        assert_eq!(fp4_e2m1_to_float(0x07), 6.0);
        assert_eq!(fp4_e2m1_to_float(0x0F), -6.0);

        let f = 3.1415927f32;
        let b = float_to_bf16(f);
        assert!((bf16_to_float(b) - f).abs() < 0.02);
        assert_eq!(float_to_bf16(f32::NAN) & 0x7FC0, 0x7FC0);
    }

    #[test]
    fn mxfp4_and_fp8_block_dequant_roundtrip() {
        let mut packed = vec![0u8; 32];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = ((i as u8) & 0xF) | ((((i + 1) as u8) & 0xF) << 4);
        }
        let scales = vec![127u8, 128u8];
        let mut out = vec![0.0f32; 64];
        assert!(mxfp4_dequant(&packed, &scales, 2, 32, &mut out, NibbleOrder::LowFirst));
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.5);
        assert_eq!(out[32], 0.0);
        assert_eq!(out[33], 1.0);

        let w = vec![0x38u8; 4 * 4]; // 1.0 in E4M3
        let sc = vec![128u8; 4]; // 2.0
        let mut fp8_out = vec![0.0f32; 16];
        assert!(fp8_block_dequant(&w, &sc, 4, 4, 2, 2, &mut fp8_out));
        assert!(fp8_out.iter().all(|&v| v == 2.0));
    }
}
