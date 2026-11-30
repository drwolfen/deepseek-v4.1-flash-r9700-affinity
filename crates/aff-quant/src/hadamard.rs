//! Block-32 randomized Walsh-Hadamard transform and incoherence diagnostics.

use rayon::prelude::*;

/// Fixed 32-bit SplitMix64 sign mask (bit `k == 1` means `-1.0`, `0` means `+1.0`)
/// shared by CPU `aff-quantize (--hadamard)` and GPU activation quantizers (`AFF_HADAMARD_ROT=1`).
pub const K_HADAMARD_BLOCK32_MASK: u32 = 0x9669_6996u32 ^ 0xA53C_965Au32;

const K_INV_SQRT_32: f32 = 0.176_776_695_296_636_89f32;

#[inline]
fn fwht32_inplace(b: &mut [f32]) {
    debug_assert!(b.len() == 32);
    let mut len = 1usize;
    while len < 32 {
        let mut i = 0usize;
        while i < 32 {
            for j in i..(i + len) {
                let a = b[j];
                let c = b[j + len];
                b[j] = a + c;
                b[j + len] = a - c;
            }
            i += len << 1;
        }
        len <<= 1;
    }
}

/// Applies `diag(s_32)` then 32-element normalized FWHT to every 32-column block of `x` (`[rows, cols]`).
/// Requires `cols % 32 == 0`.
pub fn randomized_hadamard_block32_rows(
    x: &mut [f32],
    rows: u64,
    cols: u64,
    sign_mask: u32,
) {
    if cols == 0 || cols % 32 != 0 {
        return;
    }
    let expected = (rows * cols) as usize;
    if x.len() < expected {
        return;
    }
    let c_sz = cols as usize;

    let transform_row = |row: &mut [f32]| {
        for block in row.chunks_exact_mut(32) {
            for (i, v) in block.iter_mut().enumerate() {
                if ((sign_mask >> i) & 1) != 0 {
                    *v = -*v;
                }
            }
            fwht32_inplace(block);
            for v in block.iter_mut() {
                *v *= K_INV_SQRT_32;
            }
        }
    };

    if rows >= 64 && expected >= 8192 {
        x[..expected].par_chunks_exact_mut(c_sz).for_each(transform_row);
    } else {
        for row in x[..expected].chunks_exact_mut(c_sz) {
            transform_row(row);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IncoherenceStats {
    pub rms: f64,
    pub amax: f64,
    pub max_over_rms: f64,
    pub kurtosis: f64,
    pub mean_block_max_over_rms: f64,
}

pub fn incoherence_stats(x: &[f32], block: u64) -> IncoherenceStats {
    let mut s = IncoherenceStats::default();
    let n = x.len();
    if n == 0 {
        return s;
    }

    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut amax = 0.0f64;
    for &xv in x {
        let v = xv as f64;
        sum += v;
        sq += v * v;
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let mean = sum / (n as f64);
    s.rms = (sq / (n as f64)).sqrt();
    s.amax = amax;
    s.max_over_rms = if s.rms > 0.0 { amax / s.rms } else { 0.0 };

    let mut m2 = 0.0f64;
    let mut m4 = 0.0f64;
    for &xv in x {
        let d = (xv as f64) - mean;
        m2 += d * d;
        m4 += d * d * d * d;
    }
    m2 /= n as f64;
    m4 /= n as f64;
    s.kurtosis = if m2 > 0.0 { m4 / (m2 * m2) } else { 0.0 };

    if block > 0 {
        let blk = block as usize;
        let mut acc = 0.0f64;
        let mut nb = 0u64;
        for chunk in x.chunks_exact(blk) {
            let mut bmax = 0.0f64;
            let mut bsq = 0.0f64;
            for &xv in chunk {
                let v = xv as f64;
                bsq += v * v;
                let a = v.abs();
                if a > bmax {
                    bmax = a;
                }
            }
            let brms = (bsq / (blk as f64)).sqrt();
            if brms > 0.0 {
                acc += bmax / brms;
                nb += 1;
            }
        }
        s.mean_block_max_over_rms = if nb > 0 { acc / (nb as f64) } else { 0.0 };
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block32_preserves_dot_product_and_reduces_max_over_rms() {
        let rows = 16u64;
        let cols = 2304u64;
        let mut w = vec![0.0f32; (rows * cols) as usize];
        let mut x = vec![0.0f32; cols as usize];
        for (i, v) in w.iter_mut().enumerate() {
            *v = (i as f32 * 0.13).sin() + if i % 64 == 0 { 12.5 } else { 0.0 };
        }
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 * 0.07).cos() - if i % 96 == 0 { 8.0 } else { 0.0 };
        }

        let mut y_ref = vec![0.0f32; rows as usize];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                y_ref[r] += w[r * cols as usize + c] * x[c];
            }
        }

        let st_before = incoherence_stats(&w, 32);
        let mut w_rot = w.clone();
        let mut x_rot = x.clone();
        randomized_hadamard_block32_rows(&mut w_rot, rows, cols, K_HADAMARD_BLOCK32_MASK);
        randomized_hadamard_block32_rows(&mut x_rot, 1, cols, K_HADAMARD_BLOCK32_MASK);
        let st_after = incoherence_stats(&w_rot, 32);
        assert!(st_after.mean_block_max_over_rms < st_before.mean_block_max_over_rms);

        for r in 0..rows as usize {
            let mut acc = 0.0f32;
            for c in 0..cols as usize {
                acc += w_rot[r * cols as usize + c] * x_rot[c];
            }
            let rel = (acc - y_ref[r]).abs() / (y_ref[r].abs() + 1.0);
            assert!(rel < 1e-4, "row {r} rel {rel}");
        }
    }
}
