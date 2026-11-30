//! Cactus speculative acceptance probability with convex escape mixture.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CactusParams {
    pub delta: f64,
    pub cap_r: f64,
    pub fade_start: u32,
    pub fade_end: u32,
    pub escape: f64,
}

impl Default for CactusParams {
    fn default() -> Self {
        Self {
            delta: 0.0,
            cap_r: 0.5,
            fade_start: 4096,
            fade_end: 16384,
            escape: 0.25,
        }
    }
}

impl CactusParams {
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Ok(s) = std::env::var("AFF_CACTUS_DELTA") {
            if let Ok(v) = s.trim().parse::<f64>() {
                p.delta = v;
            }
        }
        if let Ok(s) = std::env::var("AFF_CACTUS_CAP_R") {
            if let Ok(v) = s.trim().parse::<f64>() {
                p.cap_r = v;
            }
        }
        if let Ok(s) = std::env::var("AFF_CACTUS_FADE_START") {
            if let Ok(v) = s.trim().parse::<u32>() {
                p.fade_start = v;
            }
        }
        if let Ok(s) = std::env::var("AFF_CACTUS_FADE_END") {
            if let Ok(v) = s.trim().parse::<u32>() {
                p.fade_end = v;
            }
        }
        if let Ok(s) = std::env::var("AFF_CACTUS_ESCAPE") {
            if let Ok(v) = s.trim().parse::<f64>() {
                p.escape = v;
            }
        }
        p.escape = p.escape.clamp(0.0, 1.0);
        p
    }
}

#[inline]
pub fn cactus_threshold(
    q: f64,
    generated: u32,
    delta: f64,
    cap_r: f64,
    fade_start: u32,
    fade_end: u32,
) -> f64 {
    if delta <= 0.0 || q <= 0.0 || q >= 1.0 {
        return q;
    }
    let fade = if fade_end > fade_start {
        (((fade_end as i64 - generated as i64) as f64) / ((fade_end - fade_start) as f64))
            .clamp(0.0, 1.0)
    } else {
        1.0
    };
    let delta_eff = delta * fade;
    let h_raw = (q * (1.0 + 2.0 * delta_eff * (1.0 - q))).min(1.0);
    if cap_r > 0.0 {
        let h_cap = 1.0 - cap_r * (1.0 - q);
        return q.max(h_raw.min(h_cap));
    }
    h_raw
}

#[inline]
pub fn cactus_accept_prob(q: f64, p: f64, generated: u32, params: &CactusParams) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    let p_safe = if p > 0.0 { p } else { 1.0 };
    let a_stock = (q / p_safe).min(1.0);
    if params.delta <= 0.0 {
        return a_stock;
    }
    let h = cactus_threshold(
        q,
        generated,
        params.delta,
        params.cap_r,
        params.fade_start,
        params.fade_end,
    );
    let a_cactus = (h / p_safe).min(1.0);
    let eps = params.escape.clamp(0.0, 1.0);
    (1.0 - eps) * a_cactus + eps * a_stock
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CactusAccept {
    pub params: CactusParams,
}

impl CactusAccept {
    pub fn new(params: CactusParams) -> Self {
        Self { params }
    }

    pub fn from_env() -> Self {
        Self {
            params: CactusParams::from_env(),
        }
    }

    #[inline]
    pub fn accept_prob(&self, q: f64, p: f64, generated: u32) -> f64 {
        cactus_accept_prob(q, p, generated, &self.params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cactus_accept_parity() {
        let p0 = CactusParams {
            delta: 0.5,
            cap_r: 0.5,
            fade_start: 4096,
            fade_end: 16384,
            escape: 0.0,
        };
        assert!((cactus_threshold(0.5, 0, 0.5, 0.5, 4096, 16384) - 0.75).abs() < 1e-6);
        assert!((cactus_accept_prob(0.5, 1.0, 0, &p0) - 0.75).abs() < 1e-6);
        assert!((cactus_threshold(0.5, 16384, 0.5, 0.5, 4096, 16384) - 0.5).abs() < 1e-6);
        assert!((cactus_accept_prob(0.8, 1.0, 0, &p0) - 0.90).abs() < 1e-6);

        let mut p_esc = CactusParams {
            delta: 1.0,
            cap_r: 0.0,
            fade_start: 4096,
            fade_end: 16384,
            escape: 0.25,
        };
        assert!((cactus_threshold(0.6, 0, p_esc.delta, p_esc.cap_r, 4096, 16384) - 1.0).abs() < 1e-6);
        assert!((cactus_accept_prob(0.6, 1.0, 0, &p_esc) - 0.90).abs() < 1e-6);
        p_esc.escape = 0.0;
        assert!((cactus_accept_prob(0.6, 1.0, 0, &p_esc) - 1.0).abs() < 1e-6);
    }
}
