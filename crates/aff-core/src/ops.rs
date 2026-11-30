//! Shared operator constants, sampler config, attention config, and RoPE parameter derivation.

pub const K_SPEC_TOK: u32 = 16;
pub const K_ATTN_BATCH: u32 = 256;
pub const K_MAX_TOP_K: u32 = 8;

#[allow(non_upper_case_globals)]
pub const kSpecTok: u32 = K_SPEC_TOK;
#[allow(non_upper_case_globals)]
pub const kAttnBatch: u32 = K_ATTN_BATCH;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnConfig {
    pub n_head: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub sliding: u32,
    pub rope_theta: f32,
    pub scale: f32,
}

impl Default for AttnConfig {
    fn default() -> Self {
        Self {
            n_head: 64,
            head_dim: 512,
            rope_dim: 64,
            sliding: 128,
            rope_theta: 10000.0,
            scale: 0.0,
        }
    }
}

impl AttnConfig {
    #[inline]
    pub const fn qk_width(&self) -> u32 {
        self.head_dim + self.rope_dim
    }

    #[inline]
    pub fn eff_scale(&self) -> f32 {
        if self.scale > 0.0 {
            self.scale
        } else {
            1.0 / (self.qk_width() as f32).sqrt()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: u32,
    pub dry_delta: f32,
    pub dry_ngram: u32,
    pub dry_window: u32,
    pub dry_min_repeats: u32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            dry_delta: 0.0,
            dry_ngram: 8,
            dry_window: 512,
            dry_min_repeats: 4,
            seed: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeParams {
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub orig_ctx: u32,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            freq_base: 10000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            orig_ctx: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RopeDerived {
    pub freq_scale: f32,
    pub theta_scale: f32,
    pub ext_factor: f32,
    pub lo: f32,
    pub hi: f32,
}

#[inline]
pub fn yarn_ramp(low: f32, high: f32, i: i32) -> f32 {
    let y = ((i as f32) / 2.0 - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

#[inline]
pub fn yarn_corr_dim(n_dims: i32, n_ctx_orig: u32, n_rot_target: f32, base: f32) -> f32 {
    (n_dims as f32) * ((n_ctx_orig as f32) / (n_rot_target * 6.2831853071795864f32)).ln()
        / (2.0 * base.ln())
}

#[inline]
pub fn rope_derive(p: &RopeParams, n_rot: u32) -> RopeDerived {
    let mut d = RopeDerived {
        freq_scale: p.freq_scale,
        theta_scale: p.freq_base.powf(-2.0 / (n_rot as f32)),
        ext_factor: p.ext_factor,
        lo: 0.0,
        hi: 0.0,
    };
    if p.ext_factor != 0.0 {
        d.lo = yarn_corr_dim(n_rot as i32, p.orig_ctx, p.beta_fast, p.freq_base)
            .floor()
            .max(0.0);
        d.hi = yarn_corr_dim(n_rot as i32, p.orig_ctx, p.beta_slow, p.freq_base)
            .ceil()
            .min((n_rot.saturating_sub(1)) as f32);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_derive_yarn_bounds() {
        let p = RopeParams {
            freq_base: 160000.0,
            freq_scale: 1.0 / 32.0,
            ext_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            orig_ctx: 65536,
        };
        let d = rope_derive(&p, 64);
        assert!((d.freq_scale - 0.03125).abs() < 1e-7);
        assert!(d.theta_scale > 0.0 && d.theta_scale < 1.0);
        assert!(d.lo >= 0.0 && d.hi <= 63.0 && d.lo < d.hi);
    }
}
