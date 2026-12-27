//! Speculative decode loop (`spec_decode`), `SpecEmaBucket`, and exact `Mt19937_64`.

use crate::model::{env_bool_default_off, env_bool_default_on, BlockOut, Model, SeqState};
use aff_core::{pin_thread_numa0, SamplerConfig, K_SPEC_TOK};
use aff_draft::{
    cactus_accept_prob, dry_scan_window, CactusParams, SuffixAcquireHandle, SuffixGate,
    SuffixLease, SuffixSessionPool, ThinkingBudget,
};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub const K_MAX_Q: usize = (K_SPEC_TOK as usize) + 1;
const K_MAX_MIN_MATCH: i32 = 32;
const INIT_SURV: [f32; 8] = [1.0f32, 0.75, 0.60, 0.48, 0.38, 0.30, 0.24, 0.19];
const INIT_COST: [f32; 8] = [0.0f32, 92.0, 104.0, 115.0, 126.0, 137.0, 148.0, 159.0];
const QUAD_INIT_ALPHA: f32 = 0.08;
const QUAD_INIT_GAMMA: f32 = 0.006;

fn init_spec_ema_priors_with(
    quad_init: bool,
) -> ([f32; K_MAX_Q], [f32; K_MAX_Q], [f32; K_MAX_Q], [f32; K_MAX_Q]) {
    let mut surv_ema = [0.0f32; K_MAX_Q];
    let mut conf_pred_ema = [0.75f32; K_MAX_Q];
    let mut conf_act_ema = [0.75f32; K_MAX_Q];
    let mut cost_ema = [0.0f32; K_MAX_Q];
    for q in 0..8.min(K_MAX_Q) {
        surv_ema[q] = INIT_SURV[q];
        cost_ema[q] = INIT_COST[q];
    }
    conf_pred_ema[0] = 1.0;
    conf_act_ema[0] = 1.0;
    for q in 8..K_MAX_Q {
        surv_ema[q] = if q == 8 { 0.15 } else { surv_ema[q - 1] * 0.8 };
        conf_pred_ema[q] = 0.75;
        conf_act_ema[q] = 0.75;
        cost_ema[q] = cost_ema[7] + 11.0 * ((q - 7) as f32);
    }
    if quad_init {
        let norm = 1.0 + QUAD_INIT_ALPHA + QUAD_INIT_GAMMA;
        for (q, slot) in cost_ema.iter_mut().enumerate().skip(1) {
            let qf = q as f32;
            *slot = INIT_COST[1] * (1.0 + QUAD_INIT_ALPHA * qf + QUAD_INIT_GAMMA * qf * qf) / norm;
        }
    }
    (surv_ema, conf_pred_ema, conf_act_ema, cost_ema)
}

#[cfg(test)]
fn init_spec_ema_priors() -> ([f32; K_MAX_Q], [f32; K_MAX_Q], [f32; K_MAX_Q], [f32; K_MAX_Q]) {
    init_spec_ema_priors_with(false)
}

#[inline]
fn should_calibrate_cost(
    adaptive_width_on: bool,
    forcing: bool,
    close_cut: bool,
    used_suffix: bool,
    calibrate_suffix_cost: bool,
    q_off: usize,
) -> bool {
    adaptive_width_on
        && !forcing
        && !close_cut
        && (!used_suffix || calibrate_suffix_cost)
        && q_off < K_MAX_Q
}

#[allow(clippy::too_many_arguments)]
fn update_cost_ema(
    cost_ema: &mut [f32; K_MAX_Q],
    cost_samples: &mut [u32; K_MAX_Q],
    cost_last_step: &mut [u32; K_MAX_Q],
    q_off: usize,
    step_ms: f64,
    my_blocks: u32,
    adaptive_cost_rescale_on: bool,
    cost_recovery_v2: bool,
) {
    update_cost_ema_inner(
        cost_ema,
        cost_samples,
        cost_last_step,
        q_off,
        step_ms,
        my_blocks,
        adaptive_cost_rescale_on,
        cost_recovery_v2,
        spec_plain_cost_clamp_enabled(),
    );
}

#[allow(clippy::too_many_arguments)]
fn update_cost_ema_inner(
    cost_ema: &mut [f32; K_MAX_Q],
    cost_samples: &mut [u32; K_MAX_Q],
    cost_last_step: &mut [u32; K_MAX_Q],
    q_off: usize,
    step_ms: f64,
    my_blocks: u32,
    adaptive_cost_rescale_on: bool,
    cost_recovery_v2: bool,
    plain_cost_clamp: bool,
) {
    if q_off >= K_MAX_Q {
        return;
    }
    cost_samples[q_off] += 1;
    if cost_samples[q_off] > 2 && step_ms > 1.0 {
        let old_c = cost_ema[q_off];
        let step_f = step_ms as f32;
        let (clamped_ms, alpha) = if old_c > 0.0 {
            if cost_recovery_v2 && step_f < old_c * 0.90 {
                // Fast downward recovery once warm blocks speed up after early cold misses.
                (step_f, 0.30f32)
            } else if cost_recovery_v2 && my_blocks <= 4 && step_f > old_c {
                // Clamp early cold-loan-refill spikes tighter during blocks 1..4.
                (step_f.min(old_c * 1.15), 0.10f32)
            } else {
                (step_f.min(old_c * 1.25), 0.15f32)
            }
        } else {
            (step_f, 1.0f32)
        };
        let new_c = if old_c > 0.0 {
            (1.0 - alpha) * old_c + alpha * clamped_ms
        } else {
            clamped_ms
        };
        cost_ema[q_off] = new_c;
        cost_last_step[q_off] = my_blocks;
        if adaptive_cost_rescale_on && old_c > 1.0 && new_c > 1.0 {
            let ratio = (new_c / old_c).clamp(0.85, 1.15);
            let is_stale_q = |qi: usize, cs: &[u32; K_MAX_Q], cl: &[u32; K_MAX_Q]| {
                cs[qi] <= 2 || my_blocks >= cl[qi] + 8
            };
            for qi in 1..K_MAX_Q {
                if qi == q_off || cost_ema[qi] <= 0.0 {
                    continue;
                }
                if cost_samples[qi] <= 2 {
                    // Only propagate upward increases (ratio > 1.0) to wider unvisited widths
                    // (`qi > q_off`); scaling shorter unvisited widths upward by `ratio` locks
                    // in a shallow marginal slope when wider widths pay extra PCIe misses.
                    if ratio < 1.0 || qi > q_off {
                        cost_ema[qi] *= ratio;
                    }
                } else if my_blocks >= cost_last_step[qi] + 8 {
                    let should_rescale = if cost_recovery_v2 {
                        ratio < 1.0 || qi > q_off
                    } else {
                        (ratio < 1.0 && qi < q_off) || (ratio > 1.0 && qi > q_off)
                    };
                    if should_rescale {
                        cost_ema[qi] *= 1.0 + 0.5 * (ratio - 1.0);
                    }
                }
            }
            let mut qi = q_off;
            while qi > 1 {
                qi -= 1;
                if is_stale_q(qi, cost_samples, cost_last_step)
                    && cost_ema[qi] > cost_ema[qi + 1] * 0.99
                {
                    cost_ema[qi] = cost_ema[qi + 1] * 0.99;
                }
            }
            for qi in (q_off + 1)..K_MAX_Q {
                if is_stale_q(qi, cost_samples, cost_last_step) {
                    if cost_ema[qi] < cost_ema[qi - 1] * 1.01 {
                        cost_ema[qi] = cost_ema[qi - 1] * 1.01;
                    } else if cost_recovery_v2 && cost_ema[qi] > cost_ema[qi - 1] + 35.0 {
                        cost_ema[qi] = cost_ema[qi - 1] + 35.0;
                    }
                }
            }
        }
        if plain_cost_clamp && q_off >= 2 && new_c > 1.0 && cost_ema[1] > new_c * 0.99 {
            cost_ema[1] = new_c * 0.99;
        }
    }
}

fn select_probe_neighbor(
    best_q: u32,
    min_q: u32,
    max_q: u32,
    cost_samples: &[u32; K_MAX_Q],
    probe_prefer_down: &mut bool,
) -> Option<u32> {
    let down_ok = best_q > min_q && best_q >= 2;
    let up_ok = best_q < max_q;
    let nbr = match (down_ok, up_ok) {
        (true, false) => best_q - 1,
        (false, true) => best_q + 1,
        (true, true) => {
            let ds = cost_samples[(best_q - 1) as usize];
            let us = cost_samples[(best_q + 1) as usize];
            if ds <= 2 && us > 2 {
                best_q - 1
            } else if us <= 2 && ds > 2 {
                best_q + 1
            } else {
                let down = *probe_prefer_down;
                *probe_prefer_down = !*probe_prefer_down;
                if down {
                    best_q - 1
                } else {
                    best_q + 1
                }
            }
        }
        (false, false) => return None,
    };
    if nbr != best_q && nbr >= min_q && nbr <= max_q {
        Some(nbr)
    } else {
        None
    }
}

fn apply_neighbor_probe_result(
    cost_ema: &mut [f32; K_MAX_Q],
    cost_samples: &mut [u32; K_MAX_Q],
    cost_last_step: &mut [u32; K_MAX_Q],
    anchor_q: usize,
    target_q: usize,
    med_anchor: f32,
    med_target: f32,
    my_blocks: u32,
) {
    if anchor_q == 0 || target_q == 0 || anchor_q >= K_MAX_Q || target_q >= K_MAX_Q {
        return;
    }
    if med_anchor <= 0.0 || med_target <= 0.0 || cost_ema[anchor_q] <= 0.0 {
        return;
    }
    let ratio = (med_target / med_anchor).clamp(0.65, 1.50);
    let est_tq = cost_ema[anchor_q] * ratio;
    let w_new = if cost_samples[target_q] <= 4 {
        0.80f32
    } else {
        0.50f32
    };
    cost_ema[target_q] = (1.0 - w_new) * cost_ema[target_q] + w_new * est_tq;
    cost_samples[target_q] = cost_samples[target_q].max(4);
    cost_last_step[target_q] = my_blocks;

    if target_q != anchor_q {
        let lo_q = target_q.min(anchor_q);
        let hi_q = target_q.max(anchor_q);
        let gap = (hi_q - lo_q) as f32;
        let slope = ((cost_ema[hi_q] - cost_ema[lo_q]) / gap).clamp(4.0, 45.0);
        for qi in 1..lo_q {
            if cost_samples[qi] <= 2 {
                let ext = (cost_ema[lo_q] - slope * ((lo_q - qi) as f32))
                    .max(cost_ema[lo_q] * 0.45);
                cost_ema[qi] = 0.5 * cost_ema[qi] + 0.5 * ext;
            }
        }
        for qi in (hi_q + 1)..K_MAX_Q {
            if cost_samples[qi] <= 2 {
                let ext = cost_ema[hi_q] + slope * ((qi - hi_q) as f32);
                cost_ema[qi] = 0.5 * cost_ema[qi] + 0.5 * ext;
            }
        }
        let mut qi = lo_q;
        while qi > 1 {
            qi -= 1;
            if (cost_samples[qi] <= 2 || my_blocks >= cost_last_step[qi] + 8)
                && cost_ema[qi] > cost_ema[qi + 1] * 0.99
            {
                cost_ema[qi] = cost_ema[qi + 1] * 0.99;
            }
        }
        for qi in (hi_q + 1)..K_MAX_Q {
            if (cost_samples[qi] <= 2 || my_blocks >= cost_last_step[qi] + 8)
                && cost_ema[qi] < cost_ema[qi - 1] * 1.01
            {
                cost_ema[qi] = cost_ema[qi - 1] * 1.01;
            }
        }
    }
}

#[inline]
fn should_use_cost_depth_stop(
    adaptive_width_on: bool,
    b_sz: u32,
    my_blocks: u32,
    cost_samples: &[u32; K_MAX_Q],
    surv_ema: &[f32; K_MAX_Q],
    cost_ema: &[f32; K_MAX_Q],
) -> bool {
    adaptive_width_on
        && b_sz >= 2
        && my_blocks >= 4
        && cost_samples[1] >= 4
        && cost_samples[2] >= 4
        && surv_ema[1] < 0.25
        && (1.0 + surv_ema[1]) / cost_ema[2].max(1.0) < 1.0 / cost_ema[1].max(1.0)
}

#[inline]
fn seed_end_pos(pos0: u32, len: u32) -> Option<usize> {
    if len == 0 {
        None
    } else {
        Some((pos0 as usize).saturating_add(len as usize))
    }
}

#[inline]
fn should_seed_dspark(
    draft_on: bool,
    seed_n: u32,
    seed_pos0: u32,
    seeded_next_pos: Option<usize>,
) -> bool {
    if !draft_on {
        return false;
    }
    let Some(end_pos) = seed_end_pos(seed_pos0, seed_n) else {
        return false;
    };
    seeded_next_pos != Some(end_pos)
}

/// Standard 64-bit Mersenne Twister (`std::mt19937_64`).
#[derive(Clone)]
pub struct Mt19937_64 {
    mt: [u64; 312],
    mti: usize,
}

impl Mt19937_64 {
    const NN: usize = 312;
    const MM: usize = 156;
    const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
    const UM: u64 = 0xFFFF_FFFF_8000_0000;
    const LM: u64 = 0x7FFF_FFFF;

    pub fn new(seed: u64) -> Self {
        let mut mt = [0u64; Self::NN];
        mt[0] = seed;
        for i in 1..Self::NN {
            mt[i] = 6364136223846793005u64
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 62))
                .wrapping_add(i as u64);
        }
        Self { mt, mti: Self::NN }
    }

    pub fn next_u64(&mut self) -> u64 {
        if self.mti >= Self::NN {
            for i in 0..(Self::NN - Self::MM) {
                let x = (self.mt[i] & Self::UM) | (self.mt[i + 1] & Self::LM);
                self.mt[i] = self.mt[i + Self::MM] ^ (x >> 1) ^ if (x & 1) != 0 { Self::MATRIX_A } else { 0 };
            }
            for i in (Self::NN - Self::MM)..(Self::NN - 1) {
                let x = (self.mt[i] & Self::UM) | (self.mt[i + 1] & Self::LM);
                self.mt[i] = self.mt[i + Self::MM - Self::NN] ^ (x >> 1) ^ if (x & 1) != 0 { Self::MATRIX_A } else { 0 };
            }
            let x = (self.mt[Self::NN - 1] & Self::UM) | (self.mt[0] & Self::LM);
            self.mt[Self::NN - 1] =
                self.mt[Self::MM - 1] ^ (x >> 1) ^ if (x & 1) != 0 { Self::MATRIX_A } else { 0 };
            self.mti = 0;
        }
        let mut x = self.mt[self.mti];
        self.mti += 1;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^= x >> 43;
        x
    }

    /// Uniform `f64` in `[0.0, 1.0)` matching `std::generate_canonical<double, 53>` / libstdc++.
    #[inline]
    pub fn uniform_01_f64(&mut self) -> f64 {
        let r = self.next_u64();
        let v = (r as f64) * (1.0 / 18446744073709551616.0);
        if v >= 1.0 {
            f64::from_bits(1.0f64.to_bits() - 1)
        } else {
            v
        }
    }
}

/// Context-bucketed adaptive verification EMAs (`<8K`, `8K..32K`, `32K..128K`, `>=128K`).
pub struct SpecEmaBucket {
    pub inner: Mutex<SpecEmaState>,
}

#[derive(Clone, Debug)]
pub struct SpecEmaState {
    pub initialized: bool,
    pub surv_ema: [f32; K_MAX_Q],
    pub conf_pred_ema: [f32; K_MAX_Q],
    pub conf_act_ema: [f32; K_MAX_Q],
    pub cost_ema: [f32; K_MAX_Q],
    pub cost_samples: [u32; K_MAX_Q],
}

impl Default for SpecEmaState {
    fn default() -> Self {
        Self {
            initialized: false,
            surv_ema: [0.0; K_MAX_Q],
            conf_pred_ema: [0.0; K_MAX_Q],
            conf_act_ema: [0.0; K_MAX_Q],
            cost_ema: [0.0; K_MAX_Q],
            cost_samples: [0; K_MAX_Q],
        }
    }
}

impl Default for SpecEmaBucket {
    fn default() -> Self {
        Self {
            inner: Mutex::new(SpecEmaState::default()),
        }
    }
}

impl SpecEmaBucket {
    /// Restore warm hardware verify cost, confidence-ratio calibration, and monotonic-floored
    /// survival EMAs (`max(b.surv_ema[q], init_surv[q])`) for a new request.
    /// High warm acceptance stays wide; low prior acceptance is floored to `init_surv` so a
    /// difficult request cannot prematurely choke the next request.
    pub fn restore_warm_calibration(
        &self,
        surv_ema: &mut [f32; K_MAX_Q],
        init_surv: &[f32; K_MAX_Q],
        conf_pred_ema: &mut [f32; K_MAX_Q],
        conf_act_ema: &mut [f32; K_MAX_Q],
        cost_ema: &mut [f32; K_MAX_Q],
        cost_samples: &mut [u32; K_MAX_Q],
    ) -> bool {
        self.restore_warm_calibration_with_opts(
            surv_ema,
            init_surv,
            conf_pred_ema,
            conf_act_ema,
            cost_ema,
            cost_samples,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_warm_calibration_with_opts(
        &self,
        surv_ema: &mut [f32; K_MAX_Q],
        init_surv: &[f32; K_MAX_Q],
        conf_pred_ema: &mut [f32; K_MAX_Q],
        conf_act_ema: &mut [f32; K_MAX_Q],
        cost_ema: &mut [f32; K_MAX_Q],
        cost_samples: &mut [u32; K_MAX_Q],
        clean_commit: bool,
    ) -> bool {
        let b = self.inner.lock();
        if !b.initialized {
            return false;
        }
        let sample_cap = if clean_commit { 2 } else { 256 };
        for qi in 0..K_MAX_Q {
            if b.surv_ema[qi].is_finite() && b.surv_ema[qi] > 0.0 {
                surv_ema[qi] = b.surv_ema[qi].max(init_surv[qi]).clamp(0.05, 1.0);
            }
            if b.conf_pred_ema[qi].is_finite() && b.conf_pred_ema[qi] > 0.0 {
                conf_pred_ema[qi] = b.conf_pred_ema[qi].clamp(0.05, 1.0);
            }
            if b.conf_act_ema[qi].is_finite() && b.conf_act_ema[qi] > 0.0 {
                conf_act_ema[qi] = b.conf_act_ema[qi].clamp(0.05, 1.0);
            }
            if qi > 0 && b.cost_ema[qi].is_finite() && b.cost_ema[qi] > 0.0 {
                cost_ema[qi] = b.cost_ema[qi].clamp(5.0, 500.0);
            }
            cost_samples[qi] = b.cost_samples[qi].min(sample_cap);
        }
        true
    }

    pub fn commit_warm_calibration(
        &self,
        surv_ema: &[f32; K_MAX_Q],
        conf_pred_ema: &[f32; K_MAX_Q],
        conf_act_ema: &[f32; K_MAX_Q],
        cost_ema: &[f32; K_MAX_Q],
        cost_samples: &[u32; K_MAX_Q],
    ) {
        self.commit_warm_calibration_with_opts(
            surv_ema,
            conf_pred_ema,
            conf_act_ema,
            cost_ema,
            cost_samples,
            false,
        );
    }

    pub fn commit_warm_calibration_with_opts(
        &self,
        surv_ema: &[f32; K_MAX_Q],
        conf_pred_ema: &[f32; K_MAX_Q],
        conf_act_ema: &[f32; K_MAX_Q],
        cost_ema: &[f32; K_MAX_Q],
        cost_samples: &[u32; K_MAX_Q],
        clean_commit: bool,
    ) {
        let mut b = self.inner.lock();
        let alpha = if b.initialized { 0.5f32 } else { 1.0f32 };
        let blend_clamp = |cur: f32, prev: f32, lo: f32, hi: f32, init: bool| -> f32 {
            if !cur.is_finite() {
                return prev;
            }
            let v = if init {
                (1.0 - alpha) * prev + alpha * cur
            } else {
                cur
            };
            v.clamp(lo, hi)
        };
        let init = b.initialized;
        for qi in 0..K_MAX_Q {
            b.surv_ema[qi] = blend_clamp(surv_ema[qi], b.surv_ema[qi], 0.05, 1.0, init);
            b.conf_pred_ema[qi] =
                blend_clamp(conf_pred_ema[qi], b.conf_pred_ema[qi], 0.05, 1.0, init);
            b.conf_act_ema[qi] = blend_clamp(conf_act_ema[qi], b.conf_act_ema[qi], 0.05, 1.0, init);
            if qi == 0 {
                b.cost_ema[0] = 0.0;
                if !clean_commit || cost_samples[0] > 0 {
                    b.cost_samples[0] = b.cost_samples[0].max(cost_samples[0]).min(256);
                }
            } else if clean_commit {
                let cs = cost_samples[qi];
                let has_warm = init && b.cost_samples[qi] >= 2;
                let should_update = if has_warm { cs >= 2 } else { cs > 0 };
                if should_update && cost_ema[qi].is_finite() {
                    if !init || b.cost_samples[qi] == 0 || b.cost_ema[qi] <= 0.0 {
                        b.cost_ema[qi] = cost_ema[qi].clamp(5.0, 500.0);
                    } else {
                        b.cost_ema[qi] = blend_clamp(cost_ema[qi], b.cost_ema[qi], 5.0, 500.0, true);
                    }
                }
                if cs > 0 {
                    b.cost_samples[qi] = b.cost_samples[qi].max(cs).min(256);
                }
            } else {
                b.cost_ema[qi] = blend_clamp(cost_ema[qi], b.cost_ema[qi], 5.0, 500.0, init);
                b.cost_samples[qi] = b.cost_samples[qi].max(cost_samples[qi]).min(256);
            }
        }
        b.initialized = true;
    }
}

pub type SpecEmaBuckets = [SpecEmaBucket; 4];

pub fn new_spec_ema_buckets() -> SpecEmaBuckets {
    [
        SpecEmaBucket::default(),
        SpecEmaBucket::default(),
        SpecEmaBucket::default(),
        SpecEmaBucket::default(),
    ]
}

fn spec_fine_buckets_enabled() -> bool {
    env_bool_default_on("AFF_SPEC_FINE_BUCKETS")
}

#[inline]
fn spec_ema_bucket_index(pos: u32, fine_buckets: bool) -> usize {
    if fine_buckets {
        if pos < 8192 {
            0
        } else if pos < 32768 {
            1
        } else if pos < 131072 {
            2
        } else {
            3
        }
    } else if pos < 32768 {
        1
    } else if pos < 131072 {
        2
    } else {
        3
    }
}

fn calibrate_suffix_cost_enabled() -> bool {
    env_bool_default_off("AFF_CALIBRATE_SUFFIX_COST")
}

fn suffix_gate_v2_enabled() -> bool {
    env_bool_default_on("AFF_SUFFIX_GATE_V2")
}

fn probe_neighbor_enabled() -> bool {
    env_bool_default_off("AFF_SPEC_PROBE_NEIGHBOR")
}

fn spec_cost_recovery_v2_enabled() -> bool {
    env_bool_default_on("AFF_SPEC_COST_RECOVERY_V2")
}

fn spec_plain_cost_clamp_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_off("AFF_SPEC_PLAIN_COST_CLAMP"))
}

fn spec_quad_init_enabled() -> bool {
    env_bool_default_on("AFF_SPEC_QUAD_INIT")
}

fn spec_ema_clean_commit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_off("AFF_SPEC_EMA_CLEAN_COMMIT"))
}

fn spec_ema_cross_seed_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_off("AFF_SPEC_EMA_CROSS_SEED"))
}

fn suffix_cost_prop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_off("AFF_SUFFIX_COST_PROP"))
}

#[inline]
fn cross_seed_neighbor_bucket(bucket_idx: usize, fine_buckets: bool) -> Option<usize> {
    if !fine_buckets {
        return None;
    }
    match bucket_idx {
        0 => Some(1),
        1 => Some(0),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn restore_ema_with_fallback(
    ema_buckets: &SpecEmaBuckets,
    bucket_idx: usize,
    fine_buckets: bool,
    clean_commit: bool,
    cross_seed: bool,
    surv_ema: &mut [f32; K_MAX_Q],
    init_surv: &[f32; K_MAX_Q],
    conf_pred_ema: &mut [f32; K_MAX_Q],
    conf_act_ema: &mut [f32; K_MAX_Q],
    cost_ema: &mut [f32; K_MAX_Q],
    cost_samples: &mut [u32; K_MAX_Q],
) -> bool {
    let restored = ema_buckets[bucket_idx].restore_warm_calibration_with_opts(
        surv_ema,
        init_surv,
        conf_pred_ema,
        conf_act_ema,
        cost_ema,
        cost_samples,
        clean_commit,
    );
    if !restored && cross_seed {
        if let Some(nbr_idx) = cross_seed_neighbor_bucket(bucket_idx, fine_buckets) {
            return ema_buckets[nbr_idx].restore_warm_calibration_with_opts(
                surv_ema,
                init_surv,
                conf_pred_ema,
                conf_act_ema,
                cost_ema,
                cost_samples,
                true,
            );
        }
    }
    restored
}

#[inline]
fn compute_suffix_cost_ms(raw_sfx_ms: f32, floor_c1: f32, v2_on: bool, prop_on: bool) -> f32 {
    if v2_on {
        if prop_on {
            (raw_sfx_ms * 0.80).max(floor_c1)
        } else {
            (raw_sfx_ms - 20.0).max(floor_c1)
        }
    } else {
        raw_sfx_ms
    }
}

fn parse_draft_conf_stop_tau(stop_raw: Option<&str>, tau_raw: Option<&str>) -> Option<f32> {
    let stop = stop_raw.map(str::trim)?;
    if stop.is_empty()
        || stop == "0"
        || stop.eq_ignore_ascii_case("false")
        || stop.eq_ignore_ascii_case("off")
    {
        return None;
    }
    if let Some(t) = tau_raw
        .map(str::trim)
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
    {
        return Some(t);
    }
    if let Ok(v) = stop.parse::<f32>() {
        if v <= 0.0 {
            return None;
        }
        if v < 1.0 && v.is_finite() {
            return Some(v);
        }
    }
    Some(0.06)
}

fn draft_conf_stop_tau() -> Option<f32> {
    let stop = std::env::var("AFF_DRAFT_CONF_STOP").ok();
    let tau = std::env::var("AFF_DRAFT_CONF_TAU").ok();
    parse_draft_conf_stop_tau(stop.as_deref(), tau.as_deref())
}

#[inline]
fn apply_draft_conf_stop(nd: u32, conf: &[f32], tau: f32) -> u32 {
    if nd <= 1 || !tau.is_finite() || tau <= 0.0 || conf.is_empty() {
        return nd;
    }
    let limit = (nd as usize).min(conf.len());
    let mut prod = 1.0f32;
    for (i, &c) in conf.iter().take(limit).enumerate() {
        prod *= if c.is_finite() {
            c.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if i >= 1 && prod < tau {
            return i as u32;
        }
    }
    nd
}

/// Launches async acquisition of a `SuffixLease` if suffix drafting or DRY is needed.
pub fn launch_suffix_acquire(
    pool: &Arc<SuffixSessionPool>,
    seq: &[u32],
    sc_opt: Option<&SamplerConfig>,
) -> Option<SuffixAcquireHandle> {
    let draft_sfx_on = env_bool_default_on("AFF_DRAFT_SUFFIX");
    let need = draft_sfx_on || sc_opt.is_some_and(|s| s.dry_delta > 0.0 && s.dry_ngram > 0);
    if !need || seq.len() < 256 {
        return None;
    }
    Some(pool.acquire_async(Arc::from(seq), 1))
}

/// Callbacks and environment hooks provided by the caller (`affinity` CLI/server).
pub trait SpecDecodeHost {
    fn engine_mutex(&self) -> &Mutex<()>;
    fn activate_slot(&self, slot: u32) -> bool;
    fn tap_hash_debug(&self) -> u64;
    fn kv_hash_debug(&self, layer: u32) -> u64;
    fn kv_layers_debug(&self) -> u32;
    fn kv_note_position(&self, pos: u32);
    fn kv_backed_positions(&self) -> u64;
    fn is_dry_exempt(&self, tok_id: u32) -> bool;
    fn eos_token(&self) -> i32;
    fn think_marker_ids(&self) -> &[i32];
    fn on_block_done(&self, hist_len: usize, st_pos: u32, model_blocks: u64);
    fn maybe_save_placement(&self);
    fn quit_requested(&self) -> bool;
}

#[allow(clippy::too_many_arguments)]
pub fn spec_decode<H, FEmit, FCheckThink, FThinkCkpt>(
    model: &Model,
    host: &H,
    ema_buckets: &SpecEmaBuckets,
    suffix_pool: &Arc<SuffixSessionPool>,
    dspark_on: bool,
    no_routed: bool,
    slot: u32,
    st: &mut SeqState,
    seed_blk: &BlockOut,
    first: u32,
    hist: &mut Vec<u32>,
    max_new: u32,
    ignore_eos: bool,
    emit: FEmit,
    sc: Option<&SamplerConfig>,
    force: Option<&[u32]>,
    budget: Option<&mut ThinkingBudget>,
    check_think_closed: Option<FCheckThink>,
    on_think_ckpt: Option<FThinkCkpt>,
    dry_floor: Option<&AtomicU64>,
    pre_sfx_handle: Option<SuffixAcquireHandle>,
) -> u32
where
    H: SpecDecodeHost,
    FEmit: FnMut(u32) -> bool,
    FCheckThink: FnMut() -> bool,
    FThinkCkpt: FnMut(u32),
{
    spec_decode_with_tool_flag(
        model,
        host,
        ema_buckets,
        suffix_pool,
        dspark_on,
        no_routed,
        slot,
        st,
        seed_blk,
        first,
        hist,
        max_new,
        ignore_eos,
        emit,
        sc,
        force,
        budget,
        check_think_closed,
        on_think_ckpt,
        dry_floor,
        pre_sfx_handle,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn spec_decode_with_tool_flag<H, FEmit, FCheckThink, FThinkCkpt>(
    model: &Model,
    host: &H,
    ema_buckets: &SpecEmaBuckets,
    suffix_pool: &Arc<SuffixSessionPool>,
    dspark_on: bool,
    no_routed: bool,
    slot: u32,
    st: &mut SeqState,
    seed_blk: &BlockOut,
    first: u32,
    hist: &mut Vec<u32>,
    max_new: u32,
    ignore_eos: bool,
    mut emit: FEmit,
    sc: Option<&SamplerConfig>,
    force: Option<&[u32]>,
    mut budget: Option<&mut ThinkingBudget>,
    mut check_think_closed: Option<FCheckThink>,
    mut on_think_ckpt: Option<FThinkCkpt>,
    dry_floor: Option<&AtomicU64>,
    pre_sfx_handle: Option<SuffixAcquireHandle>,
    in_tool_call: Option<&AtomicBool>,
) -> u32
where
    H: SpecDecodeHost,
    FEmit: FnMut(u32) -> bool,
    FCheckThink: FnMut() -> bool,
    FThinkCkpt: FnMut(u32),
{
    let c = model.config();
    let b_sz = if dspark_on { c.dspark_block } else { 0 };
    let draft_on = dspark_on && c.dspark_block > 0;
    let _ = pin_thread_numa0();

    let mut draft = vec![0u32; (c.dspark_block.max(1) as usize).max((K_SPEC_TOK - 1) as usize)];
    let mut fed = vec![0u32; K_SPEC_TOK as usize];
    let mut match_arr = vec![0u8; (K_SPEC_TOK - 1) as usize];
    let mut vb = BlockOut::default();

    let mut rng = Mt19937_64::new(sc.map_or(0, |s| s.seed));
    let repeat_penalty_dynamic = env_bool_default_on("AFF_REPEAT_PENALTY_DYNAMIC");
    let persist_spec_ema = env_bool_default_on("AFF_PERSIST_SPEC_EMA");

    let eos_tok = host.eos_token();
    let k_eos_token: u32 = if eos_tok >= 0 { eos_tok as u32 } else { 1 };
    let think_markers = host.think_marker_ids();

    let refresh_penalty_ids = |vb: &mut BlockOut, hist: &[u32]| {
        if let Some(s) = sc {
            if s.repeat_penalty != 1.0 && s.repeat_last_n != 0 {
                let take = hist.len().min(s.repeat_last_n as usize);
                let tail = &hist[hist.len() - take..];
                vb.penalty_ids.clear();
                vb.penalty_ids.extend(tail.iter().copied().filter(|&id| {
                    if eos_tok >= 0 && id == eos_tok as u32 {
                        return false;
                    }
                    if think_markers.iter().any(|&mid| mid >= 0 && id == mid as u32) {
                        return false;
                    }
                    !host.is_dry_exempt(id)
                }));
                return;
            }
        }
        vb.penalty_ids.clear();
    };

    if let Some(s) = sc {
        vb.sample = true;
        vb.temperature = s.temperature;
        vb.top_p = s.top_p;
        vb.top_k = s.top_k;
        vb.min_p = s.min_p;
        vb.repeat_penalty = s.repeat_penalty;
        refresh_penalty_ids(&mut vb, hist);
        vb.dry_delta = s.dry_delta;
    }

    let gen_start_pos = hist.len();
    let dry_gen_only = env_bool_default_on("AFF_DRY_GEN_ONLY");
    let dry_prompt_protect_think = env_bool_default_on("AFF_DRY_PROMPT_PROTECT_THINK");
    let dry_skip_think = env_bool_default_off("AFF_DRY_SKIP_THINK");
    let pen_skip_think = env_bool_default_off("AFF_PEN_SKIP_THINK");
    let dry_skip_tool_calls = env_bool_default_on("AFF_DRY_SKIP_TOOL_CALLS");
    let draft_suffix_on = env_bool_default_on("AFF_DRAFT_SUFFIX");
    let need_suffix_idx = draft_suffix_on || sc.is_some_and(|s| s.dry_delta > 0.0 && s.dry_ngram > 0);
    let mut sfx_lease: Option<SuffixLease> = if need_suffix_idx {
        Some(if let Some(handle) = pre_sfx_handle {
            handle.wait()
        } else {
            suffix_pool.acquire(hist, 1)
        })
    } else {
        None
    };

    let dry_dbg = std::env::var_os("AFF_DRY_DEBUG").is_some();
    let mut dry_probe_ngram: Vec<u32> = Vec::new();

    let slot_dbg = std::env::var_os("AFF_SLOT_DEBUG").is_some();
    let mut tap_hash_prev = 0u64;
    let mut kv_hash_prev = 0u64;
    let kv_layers_dbg = host.kv_layers_debug();
    let dbg_layer = if kv_layers_dbg > 0 { kv_layers_dbg - 1 } else { 0 };
    let mut my_blocks = 0u32;
    let mut my_accepted = 0u32;

    let k_backoff: u32 = std::env::var("AFF_SPEC_BACKOFF")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let k_conf_t: f32 = std::env::var("AFF_SPEC_CONF_T")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0.0);
    let conf_dbg = std::env::var_os("AFF_SPEC_CONF_DEBUG").is_some();
    let adaptive_width_on = env_bool_default_on("AFF_ADAPTIVE_WIDTH") && k_conf_t <= 0.0;
    let adaptive_q1_on = env_bool_default_off("AFF_DRAFT_ADAPTIVE_Q1");

    let sfx_min_match: i32 = std::env::var("AFF_DRAFT_SUFFIX_MIN_MATCH")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
        .map(|x| x.clamp(1, K_MAX_MIN_MATCH))
        .unwrap_or(4);
    let sfx_min_score: f32 = std::env::var("AFF_DRAFT_SUFFIX_MIN_SCORE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|x| x.is_finite())
        .map(|x| x.max(0.0))
        .unwrap_or(0.35);
    let sfx_max: u32 = std::env::var("AFF_DRAFT_SUFFIX_MAX")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map(|x| x.clamp(1, K_SPEC_TOK - 1))
        .unwrap_or(12);
    let sfx_burst_max: u32 = std::env::var("AFF_DRAFT_SUFFIX_BURST_MAX")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map(|x| x.clamp(sfx_max, K_SPEC_TOK - 1))
        .unwrap_or(sfx_max);
    let sfx_burst_hi_def = 15u32.clamp(sfx_burst_max, K_SPEC_TOK - 1);
    let sfx_burst_hi: u32 = std::env::var("AFF_DRAFT_SUFFIX_BURST_HI")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map(|x| x.clamp(sfx_burst_max, K_SPEC_TOK - 1))
        .unwrap_or(sfx_burst_hi_def);
    let sfx_min_expect: f32 = std::env::var("AFF_DRAFT_SUFFIX_MIN_EXPECT")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|x| x.is_finite())
        .map(|x| x.max(0.0))
        .unwrap_or(2.0);
    let draft_suffix_dynamic_on = env_bool_default_on("AFF_DRAFT_SUFFIX_DYNAMIC");
    let sfx_gain: f32 = std::env::var("AFF_DRAFT_SUFFIX_GAIN")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|x| x.is_finite())
        .map(|x| x.max(0.5))
        .unwrap_or(1.05);
    let draft_depth_stop_on = env_bool_default_on("AFF_DRAFT_DEPTH_STOP");

    let mut sfx_gate = SuffixGate::new();
    sfx_gate.reset();
    let mut suffix_buf = vec![0u32; K_SPEC_TOK as usize];
    let cactus_params = CactusParams::from_env();

    let (mut surv_ema, mut conf_pred_ema, mut conf_act_ema, mut cost_ema) =
        init_spec_ema_priors_with(spec_quad_init_enabled());
    let init_surv = surv_ema;

    let mut cost_samples = [0u32; K_MAX_Q];
    let mut cost_last_step = [0u32; K_MAX_Q];
    let adaptive_cost_rescale_on = env_bool_default_on("AFF_ADAPTIVE_COST_RESCALE");
    let cost_recovery_v2_on = spec_cost_recovery_v2_enabled();
    let calibrate_suffix_cost_on = calibrate_suffix_cost_enabled();
    let draft_conf_stop = draft_conf_stop_tau();
    let sam_progression_on = aff_draft::sam_progression_enabled();
    let fine_buckets = spec_fine_buckets_enabled();
    let clean_commit_on = spec_ema_clean_commit_enabled();
    let cross_seed_on = spec_ema_cross_seed_enabled();
    let suffix_cost_prop_on = suffix_cost_prop_enabled();
    let ema_bucket_idx = spec_ema_bucket_index(st.pos, fine_buckets);
    if persist_spec_ema && adaptive_width_on {
        restore_ema_with_fallback(
            ema_buckets,
            ema_bucket_idx,
            fine_buckets,
            clean_commit_on,
            cross_seed_on,
            &mut surv_ema,
            &init_surv,
            &mut conf_pred_ema,
            &mut conf_act_ema,
            &mut cost_ema,
            &mut cost_samples,
        );
    }

    let probe_neighbor_on = probe_neighbor_enabled();
    let mut probe_in_flight = false;
    let mut probe_phase = 0u32;
    let mut probe_anchor_q = 0u32;
    let mut probe_target_q = 0u32;
    let mut probe_prefer_down = true;
    let mut has_probed_once = false;
    let mut steps_since_probe = 0u32;
    let mut probe_samples_anchor: Vec<f32> = Vec::new();
    let mut probe_samples_target: Vec<f32> = Vec::new();
    let mut last_clean_accept = false;
    let mut zero_run = 0u32;
    let mut depth_stop_skips = 0u32;
    let mut seed_n = seed_blk.tap_rows;
    let mut seed_pos0 = seed_blk.tap_pos0;
    let mut seeded_next_pos: Option<usize> = None;
    let mut next = first;
    let mut generated = 0u32;
    let mut stop = false;
    let mut accept_u: Vec<f64> = Vec::with_capacity(K_SPEC_TOK as usize);

    while generated < max_new && !stop {
        if let Some(ref mut lease) = sfx_lease {
            let sam = lease.sam_mut();
            if hist.len() < sam.len() {
                sam.rollback_to(hist.len());
            } else if hist.len() > sam.len() {
                sam.push_slice(&hist[sam.len()..]);
            }
        }

        if let Some(s) = sc {
            let in_think = budget.as_ref().is_some_and(|b| !b.settled());
            let in_tool = in_tool_call.is_some_and(|f| f.load(Ordering::Relaxed));
            if pen_skip_think && in_think {
                vb.repeat_penalty = 1.0;
                vb.penalty_ids.clear();
            } else {
                vb.repeat_penalty = s.repeat_penalty;
                if repeat_penalty_dynamic
                    || (pen_skip_think
                        && vb.penalty_ids.is_empty()
                        && s.repeat_penalty != 1.0
                        && s.repeat_last_n != 0)
                {
                    refresh_penalty_ids(&mut vb, hist);
                }
            }
            // Compute DRY IDs for this block using SAM fast-path + SIMD dry_scan_window.
            vb.dry_ids.clear();
            let skip_dry = (dry_skip_think && in_think) || (dry_skip_tool_calls && in_tool);
            if !skip_dry && s.dry_delta > 0.0 && s.dry_ngram != 0 {
                let ng = s.dry_ngram as usize;
                let end = hist.len();
                if end > ng + 1 {
                    let sam_ref = sfx_lease.as_ref().map(|l| l.sam());
                    let skip_o1 = sam_ref.is_some_and(|sm| sm.match_len() < ng);
                    if !skip_o1 {
                        let mut lo = end.saturating_sub((s.dry_window as usize).saturating_add(ng));
                        if dry_gen_only {
                            let mut floor_pos = gen_start_pos;
                            if let Some(df_atom) = dry_floor {
                                let df = df_atom.load(Ordering::Relaxed) as usize;
                                if df > floor_pos {
                                    floor_pos = df;
                                }
                            }
                            lo = lo.max(floor_pos);
                        }
                        if end > lo + ng {
                            let need = (s.dry_min_repeats as usize).max(2);
                            // Narrow window passed to SIMD scanner so `lo` boundary is exact.
                            let eff_win = end - ng - lo;
                            let cand_hits = dry_scan_window(sam_ref, hist, ng, eff_win, need);
                            for nx in cand_hits {
                                if host.is_dry_exempt(nx) {
                                    continue;
                                }
                                let in_prompt = if gen_start_pos <= ng {
                                    false
                                } else if let Some(sm) = sam_ref {
                                    dry_probe_ngram.clear();
                                    dry_probe_ngram.extend_from_slice(&hist[end - ng..end]);
                                    dry_probe_ngram.push(nx);
                                    let ep = sm.first_endpos(&dry_probe_ngram);
                                    ep > 0 && ep <= gen_start_pos
                                } else {
                                    let k0 = hist[end - ng];
                                    let mut found = false;
                                    for i in 0..(gen_start_pos - ng) {
                                        if hist[i] == k0
                                            && hist[i + ng] == nx
                                            && hist[i + 1..i + ng] == hist[end - ng + 1..end]
                                        {
                                            found = true;
                                            break;
                                        }
                                    }
                                    found
                                };
                                if dry_gen_only
                                    && (!in_think || dry_prompt_protect_think)
                                    && in_prompt
                                {
                                    // Re-check count >= need * 2 for prompt-copied spans.
                                    let mut cnt = 0usize;
                                    let key = &hist[end - ng..end];
                                    for i in lo..(end - ng) {
                                        if hist[i + ng] == nx && &hist[i..i + ng] == key {
                                            cnt += 1;
                                        }
                                    }
                                    if cnt >= need * 2 {
                                        vb.dry_ids.push(nx);
                                    }
                                } else {
                                    vb.dry_ids.push(nx);
                                }
                            }
                            if dry_dbg {
                                aff_ui::log::err(&format!(
                                    "dry: hist {} ng {} kept {} delta {:.1}\n",
                                    hist.len(),
                                    ng,
                                    vb.dry_ids.len(),
                                    s.dry_delta
                                ));
                            }
                        }
                    }
                }
            }
        }

        // Acquire engine step lock for one speculative block.
        let step_guard = host.engine_mutex().lock();
        let mut step_t0 = Instant::now();
        if !host.activate_slot(slot) {
            aff_ui::log::fatal(&format!("fatal: slot {slot} out of range\n"));
            std::process::abort();
        }
        if slot_dbg && draft_on && seed_n != 0 {
            let now = host.tap_hash_debug();
            if tap_hash_prev != 0 && now != tap_hash_prev {
                aff_ui::log::err(&format!(
                    "slot {slot}: TAP CHANGED between blocks ({tap_hash_prev:016x} -> {now:016x})\n"
                ));
            } else if tap_hash_prev != 0 {
                aff_ui::log::err(&format!(
                    "slot {slot}: tap intact across the gap ({now:016x})\n"
                ));
            }
            let kvnow = host.kv_hash_debug(dbg_layer);
            if kv_hash_prev != 0 && kvnow != kv_hash_prev {
                aff_ui::log::err(&format!(
                    "slot {slot}: DRAFT KV CHANGED between blocks ({kv_hash_prev:016x} -> {kvnow:016x})\n"
                ));
            } else if kv_hash_prev != 0 {
                aff_ui::log::err(&format!("slot {slot}: draft kv intact\n"));
            }
        }
        if should_seed_dspark(draft_on, seed_n, seed_pos0, seeded_next_pos) {
            if !model.dspark_seed(seed_n, seed_pos0) {
                aff_ui::log::fatal(&format!(
                    "fatal: dspark_seed refused {seed_n} positions at {seed_pos0}\n"
                ));
                std::process::abort();
            }
            seeded_next_pos = seed_end_pos(seed_pos0, seed_n);
            if cost_recovery_v2_on {
                // Exclude Block 0's 128-token dspark_seed latency from step_ms / cost_ema.
                step_t0 = Instant::now();
            }
        }

        let rem_out = max_new - generated;
        let mut nd = 0u32;
        let mut used_suffix = false;
        let forcing = budget.as_ref().is_some_and(|b| b.injecting());
        let has_force = force.is_some_and(|f| !f.is_empty());
        let skip_draft = !forcing && k_backoff != 0 && zero_run >= k_backoff;

        if forcing {
            let pend = budget.as_ref().map_or(0, |b| b.pending_close_tokens());
            nd = pend
                .min(b_sz as usize)
                .min((rem_out - 1) as usize) as u32;
        } else if !has_force && rem_out > 1 {
            let max_nd = (K_SPEC_TOK - 1).min(rem_out - 1);
            let dspark_eligible = draft_on && st.pos != 0 && !skip_draft;
            if draft_suffix_on && sfx_lease.is_some() && max_nd >= sfx_min_match as u32 {
                let sam = sfx_lease.as_ref().unwrap().sam();
                let cur_mlen = sam.match_len();
                let exact_ready = cur_mlen >= sfx_min_match as usize;
                let prog_ready = !exact_ready && sam_progression_on && sam.has_digit_vocab();
                if exact_ready || prog_ready {
                    let v2_on = suffix_gate_v2_enabled();
                    let burst_ok = exact_ready
                        && v2_on
                        && sfx_gate.good_steps >= 2
                        && sfx_gate.miss_streak == 0
                        && sfx_gate.acc_ema >= 0.85
                        && cur_mlen >= 12;
                    let burst_hi_ok = burst_ok
                        && sfx_gate.good_steps >= 3
                        && sfx_gate.acc_ema >= 0.94
                        && cur_mlen >= 16;
                    let eff_sfx_max = if burst_hi_ok {
                        sfx_burst_hi
                    } else if burst_ok {
                        sfx_burst_max
                    } else {
                        sfx_max
                    };
                    let max_draft = eff_sfx_max.min(max_nd) as usize;
                    let prop = if exact_ready {
                        let tail_len = hist.len().min(64.max(cur_mlen + 1));
                        sam.propose_impl(
                            &hist[hist.len() - tail_len..],
                            max_draft,
                            sfx_min_match as usize,
                            sfx_min_score,
                            &mut suffix_buf[..max_draft],
                        )
                    } else {
                        let tail = &hist[hist.len().saturating_sub(24)..];
                        sam.propose_progression(
                            tail,
                            max_draft,
                            sfx_min_score,
                            &mut suffix_buf[..max_draft],
                        )
                    };
                    let accept_suffix = if draft_suffix_dynamic_on {
                        let max_d = (b_sz as usize).min(K_MAX_Q - 1);
                        let mut dspark_exp_acc = 0.0f32;
                        for d in 1..=max_d {
                            dspark_exp_acc += surv_ema[d];
                        }
                        let dspark_cost_ms = cost_ema[((b_sz + 1) as usize).min(K_MAX_Q - 1)];
                        let prop_nd = (prop.len as u32).min(max_nd);
                        let raw_sfx_ms = cost_ema[((prop_nd + 1) as usize).min(K_MAX_Q - 1)];
                        let sfx_cost_ms = compute_suffix_cost_ms(
                            raw_sfx_ms,
                            cost_ema[1],
                            v2_on,
                            suffix_cost_prop_on,
                        );
                        sfx_gate.should_preempt(
                            prop,
                            sfx_min_match as usize,
                            sfx_min_expect,
                            dspark_eligible,
                            dspark_exp_acc,
                            dspark_cost_ms,
                            sfx_cost_ms,
                            sfx_gain,
                        )
                    } else {
                        prop.len >= sfx_min_match as usize && prop.expect >= sfx_min_expect
                    };
                    if accept_suffix {
                        nd = (prop.len as u32).min(max_nd);
                        used_suffix = true;
                        for i in 0..nd as usize {
                            draft[i] = suffix_buf[i];
                        }
                    }
                }
            }

            if !used_suffix && dspark_eligible {
                sfx_gate.observe_dspark();
                let mut depth_stop = false;
                if draft_depth_stop_on && !probe_in_flight {
                    if should_use_cost_depth_stop(
                        adaptive_width_on,
                        b_sz,
                        my_blocks,
                        &cost_samples,
                        &surv_ema,
                        &cost_ema,
                    ) {
                        if (depth_stop_skips & 7) != 7 {
                            depth_stop = true;
                            depth_stop_skips += 1;
                        } else {
                            depth_stop_skips = 0;
                        }
                    } else if k_backoff == 0 && zero_run >= 2 {
                        depth_stop = true;
                    }
                }
                if !depth_stop {
                    if !model.dspark_draft(next, st, &mut draft) {
                        aff_ui::log::fatal(&format!(
                            "fatal: dspark_draft refused at position {}\n",
                            st.pos
                        ));
                        std::process::abort();
                    }
                    nd = b_sz.min(max_nd);
                    let conf = model.dspark_confidence_slice();
                    if k_conf_t > 0.0 {
                        if conf.len() >= b_sz as usize {
                            let mut n2 = 0u32;
                            while n2 < b_sz && conf[n2 as usize] >= k_conf_t {
                                n2 += 1;
                            }
                            nd = n2;
                        }
                    } else if adaptive_width_on && b_sz >= 2 {
                        let max_q = (b_sz + 1)
                            .min((K_MAX_Q - 1) as u32)
                            .min(max_nd + 1);
                        let min_q = if adaptive_q1_on { 1u32 } else { 2u32 };
                        let mut util = [0.0f32; K_MAX_Q];
                        let mut best_u = -1.0f32;
                        let mut best_q = max_q;
                        let mut survival = 1.0f32;
                        let mut exp_commits = 1.0f32;
                        if adaptive_q1_on {
                            let c1_raw = cost_ema[1].max(cost_ema[2] * 0.98);
                            util[1] = 1.0 / c1_raw.max(1.0);
                            best_u = util[1];
                            best_q = 1;
                        }
                        for q in 2..=max_q {
                            let d = (q - 1) as usize;
                            let p_cond = if d - 1 < conf.len() {
                                let scale = (conf_act_ema[d] / conf_pred_ema[d].max(0.05))
                                    .clamp(0.25, 1.50);
                                (conf[d - 1] * scale).clamp(0.0, 1.0)
                            } else {
                                let prev_s = surv_ema[d - 1].max(0.05);
                                (surv_ema[d] / prev_s).clamp(0.0, 1.0)
                            };
                            survival *= p_cond;
                            exp_commits += survival;
                            let c_ms = cost_ema[q as usize].max(1.0);
                            util[q as usize] = exp_commits / c_ms;
                            if util[q as usize] > best_u {
                                best_u = util[q as usize];
                                best_q = q;
                            }
                        }
                        if last_clean_accept
                            && best_q < max_q
                            && util[(best_q + 1) as usize] >= best_u * 0.97
                        {
                            best_q += 1;
                        }
                        if probe_neighbor_on {
                            if !probe_in_flight {
                                steps_since_probe += 1;
                                let down_uncal = best_q > min_q
                                    && cost_samples[(best_q - 1) as usize] <= 2;
                                let up_uncal = best_q < max_q
                                    && cost_samples[(best_q + 1) as usize] <= 2;
                                let probe_interval = if !has_probed_once {
                                    8u32
                                } else if down_uncal || up_uncal {
                                    16u32
                                } else {
                                    32u32
                                };
                                if (has_probed_once || cost_samples[best_q as usize] >= 4)
                                    && steps_since_probe >= probe_interval
                                {
                                    if let Some(nbr) = select_probe_neighbor(
                                        best_q,
                                        min_q,
                                        max_q,
                                        &cost_samples,
                                        &mut probe_prefer_down,
                                    ) {
                                        probe_in_flight = true;
                                        probe_phase = 0;
                                        probe_anchor_q = best_q;
                                        probe_target_q = nbr;
                                        probe_samples_anchor.clear();
                                        probe_samples_target.clear();
                                    }
                                }
                            }
                            if probe_in_flight {
                                let run_q = if probe_phase < 4 {
                                    probe_anchor_q
                                } else {
                                    probe_target_q
                                };
                                if run_q >= min_q && run_q <= max_q {
                                    nd = run_q - 1;
                                } else {
                                    probe_in_flight = false;
                                    probe_phase = 0;
                                    nd = best_q - 1;
                                }
                            } else {
                                nd = best_q - 1;
                            }
                        } else {
                            nd = best_q - 1;
                        }
                    }
                    if let Some(tau) = draft_conf_stop {
                        if !probe_in_flight {
                            nd = apply_draft_conf_stop(nd, &conf, tau);
                        }
                    }
                    if conf_dbg {
                        let cs: Vec<String> = conf.iter().map(|v| v.to_string()).collect();
                        aff_ui::log::err(&format!(
                            "spec-conf P={} nd={nd} conf=[{}]\n",
                            st.pos,
                            cs.join(",")
                        ));
                    }
                }
            }
        }

        if !forcing {
            nd = nd.min(rem_out - 1);
        }
        if skip_draft && !used_suffix {
            zero_run = 0;
        }
        let p_pos = st.pos;
        if slot_dbg && nd != 0 {
            let mut ds = String::new();
            for i in 0..nd as usize {
                let tok_v = if forcing {
                    budget.as_ref().unwrap().pending_close_token(i) as u32
                } else {
                    draft[i]
                };
                if i > 0 {
                    ds.push(',');
                }
                ds.push_str(&tok_v.to_string());
            }
            let tag = if forcing {
                " (forced)"
            } else if used_suffix {
                " (suffix)"
            } else {
                ""
            };
            aff_ui::log::err(&format!(
                "slot {slot} DRAFT P={p_pos} next={next} -> [{ds}]{tag}\n"
            ));
        }

        fed[0] = next;
        if forcing {
            let b_ref = budget.as_ref().unwrap();
            for i in 0..nd as usize {
                fed[1 + i] = b_ref.pending_close_token(i) as u32;
            }
        } else {
            for i in 0..nd as usize {
                fed[1 + i] = draft[i];
            }
        }

        if sc.is_some() {
            vb.query.clear();
            vb.query.resize((nd + 1) as usize, 0xFFFF_FFFF);
            vb.uniforms.clear();
            vb.uniforms.resize(2 * ((nd + 1) as usize), 0.0);
            accept_u.resize((nd + 1) as usize, 0.0);
            if !forcing {
                for j in 0..nd as usize {
                    vb.query[j] = fed[j + 1];
                }
            }
            for j in 0..=nd as usize {
                vb.uniforms[2 * j] = rng.uniform_01_f64() as f32;
                vb.uniforms[2 * j + 1] = rng.uniform_01_f64() as f32;
                accept_u[j] = rng.uniform_01_f64();
            }
        }

        if !model.forward_prefill_simple(
            &fed[..(nd + 1) as usize],
            st,
            None,
            !no_routed,
            Some(&mut vb),
            &[],
        ) {
            aff_ui::log::fatal(&format!(
                "fatal: the verify block refused {} tokens at {p_pos}\n",
                nd + 1
            ));
            std::process::abort();
        }

        if sc.is_some() {
            for j in 0..=(nd as usize).min(vb.draws.len().saturating_sub(1)) {
                let d = &mut vb.draws[j];
                if d.tok >= c.vocab || d.tok_excl >= c.vocab {
                    aff_ui::log::err(&format!(
                        "SAMPLER OOB: slot {slot} P={p_pos} j={j} tok={} tok_excl={} p_query={:.4} (vocab {}, temp {:.2} top_p {:.2})\n",
                        d.tok, d.tok_excl, d.p_query, c.vocab, vb.temperature, vb.top_p
                    ));
                    let safe = if j < nd as usize && fed[j + 1] < c.vocab {
                        fed[j + 1]
                    } else {
                        0
                    };
                    if d.tok >= c.vocab {
                        d.tok = safe;
                    }
                    if d.tok_excl >= c.vocab {
                        d.tok_excl = safe;
                    }
                }
            }
        }

        let mut k = 0u32;
        let mut reject_tok = 0u32;
        let mut rejected = false;
        if forcing {
            k = nd;
        } else if sc.is_none() {
            while k < nd && vb.greedy[k as usize] == fed[(k + 1) as usize] {
                k += 1;
            }
            for j in 0..nd as usize {
                match_arr[j] = u8::from(vb.greedy[j] == fed[j + 1]);
            }
        } else {
            let accept_prob = |j: usize| -> f64 {
                let q = vb.draws[j].p_query as f64;
                cactus_accept_prob(q, 1.0, generated + (j as u32), &cactus_params)
            };
            while k < nd && accept_u[k as usize] < accept_prob(k as usize) {
                k += 1;
            }
            if k < nd {
                rejected = true;
                reject_tok = vb.draws[k as usize].tok_excl;
            }
            for j in 0..nd as usize {
                match_arr[j] = u8::from(accept_u[j] < accept_prob(j));
            }
        }

        let mut tail = if sc.is_none() {
            vb.greedy[k as usize]
        } else if rejected {
            reject_tok
        } else {
            vb.draws[k as usize].tok
        };
        let mut close_cut = false;
        if let Some(ref mut b) = budget {
            for i in 0..=k {
                let cand = if i < k { fed[(i + 1) as usize] } else { tail } as i32;
                let dec = b.apply(cand);
                if dec.cut {
                    k = i;
                    tail = dec.token as u32;
                    close_cut = true;
                    break;
                }
                if i == k {
                    tail = dec.token as u32;
                }
            }
        }

        if slot_dbg && nd != 0 && !forcing {
            let mut gs = String::new();
            for i in 0..nd as usize {
                let v = if sc.is_none() {
                    vb.greedy[i]
                } else {
                    vb.draws[i].tok
                };
                if i > 0 {
                    gs.push(',');
                }
                gs.push_str(&v.to_string());
            }
            aff_ui::log::err(&format!(
                "slot {slot} VERIFY P={p_pos} k={k} target=[{gs}]\n"
            ));
        }

        if !forcing && !close_cut {
            my_blocks += 1;
            my_accepted += k;
            zero_run = if nd != 0 && k == 0 { zero_run + 1 } else { 0 };
            model.note_block(nd, k, &match_arr[..nd as usize]);
            if used_suffix && draft_suffix_dynamic_on {
                sfx_gate.observe(nd, k);
            }
        }

        model.rollback(st, p_pos + k + 1);
        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        seed_n = if vb.tap_rows != 0 {
            vb.tap_rows.min(k + 1)
        } else {
            0
        };
        seed_pos0 = p_pos;
        let will_hit_eos = !ignore_eos
            && (0..=k).any(|i| {
                let tok = if i < k { fed[(i + 1) as usize] } else { tail };
                tok == k_eos_token
            });
        let will_continue = rem_out > k + 1
            && !will_hit_eos
            && (st.pos as u64) + (K_SPEC_TOK as u64) + 1 <= host.kv_backed_positions()
            && !host.quit_requested();
        if will_continue && should_seed_dspark(draft_on, seed_n, seed_pos0, seeded_next_pos) {
            if !model.dspark_seed(seed_n, seed_pos0) {
                aff_ui::log::fatal(&format!(
                    "fatal: dspark_seed refused {seed_n} positions at {seed_pos0}\n"
                ));
                std::process::abort();
            }
            seeded_next_pos = seed_end_pos(seed_pos0, seed_n);
        }
        if slot_dbg {
            tap_hash_prev = host.tap_hash_debug();
            kv_hash_prev = host.kv_hash_debug(dbg_layer);
        }
        drop(step_guard);

        if adaptive_width_on && !forcing && !close_cut {
            let q_off = ((nd + 1) as usize).min(K_MAX_Q - 1);
            if should_calibrate_cost(
                adaptive_width_on,
                forcing,
                close_cut,
                used_suffix,
                calibrate_suffix_cost_on,
                q_off,
            ) {
                update_cost_ema(
                    &mut cost_ema,
                    &mut cost_samples,
                    &mut cost_last_step,
                    q_off,
                    step_ms,
                    my_blocks,
                    adaptive_cost_rescale_on && !used_suffix,
                    cost_recovery_v2_on,
                );
            }
            if probe_neighbor_on && probe_in_flight && !used_suffix && step_ms > 1.0 {
                let expected_q = if probe_phase < 4 {
                    probe_anchor_q
                } else {
                    probe_target_q
                } as usize;
                if q_off == expected_q {
                    if probe_phase < 4 {
                        probe_samples_anchor.push(step_ms as f32);
                    } else {
                        probe_samples_target.push(step_ms as f32);
                    }
                    probe_phase += 1;
                    if probe_phase >= 8 {
                        if probe_samples_anchor.len() >= 4 && probe_samples_target.len() >= 4 {
                            probe_samples_anchor.sort_by(|a, b| a.total_cmp(b));
                            probe_samples_target.sort_by(|a, b| a.total_cmp(b));
                            let med_anchor =
                                0.5 * (probe_samples_anchor[1] + probe_samples_anchor[2]);
                            let med_target =
                                0.5 * (probe_samples_target[1] + probe_samples_target[2]);
                            apply_neighbor_probe_result(
                                &mut cost_ema,
                                &mut cost_samples,
                                &mut cost_last_step,
                                probe_anchor_q as usize,
                                probe_target_q as usize,
                                med_anchor,
                                med_target,
                                my_blocks,
                            );
                        }
                        has_probed_once = true;
                        probe_in_flight = false;
                        steps_since_probe = 0;
                    }
                } else {
                    probe_in_flight = false;
                    probe_phase = 0;
                }
            }
            if nd > 0 && !used_suffix {
                last_clean_accept = k == nd;
                let conf = model.dspark_confidence_slice();
                for d in 1..=(nd as usize).min(K_MAX_Q - 1) {
                    let survived = if (k as usize) >= d { 1.0 } else { 0.0 };
                    surv_ema[d] = 0.80 * surv_ema[d] + 0.20 * survived;
                    if d - 1 <= k as usize && d - 1 < conf.len() {
                        let cond_hit = if (k as usize) >= d { 1.0 } else { 0.0 };
                        conf_pred_ema[d] = 0.90 * conf_pred_ema[d] + 0.10 * conf[d - 1];
                        conf_act_ema[d] = 0.90 * conf_act_ema[d] + 0.10 * cond_hit;
                    }
                }
                if k < nd {
                    for d in ((nd + 1) as usize)..=(b_sz as usize).min(K_MAX_Q - 1) {
                        surv_ema[d] *= 0.80;
                    }
                }
            }
        }

        // Teacher forcing at width 1 (`!draft_on`).
        if let Some(f_ids) = force {
            if !f_ids.is_empty() && !draft_on {
                tail = f_ids[(generated as usize) % f_ids.len()];
            }
        }

        for i in 0..=k {
            if generated >= max_new {
                break;
            }
            next = if i < k { fed[(i + 1) as usize] } else { tail };
            hist.push(next);
            generated += 1;
            if next == k_eos_token && !ignore_eos {
                stop = true;
                break;
            }
            if !emit(next) {
                stop = true;
                break;
            }
            if (!forcing || i == k)
                && check_think_closed
                    .as_mut()
                    .is_some_and(|chk| chk())
            {
                let _guard = host.engine_mutex().lock();
                host.activate_slot(slot);
                if i < k {
                    model.rollback(st, p_pos + i + 1);
                    seed_n = if vb.tap_rows != 0 {
                        vb.tap_rows.min(i + 1)
                    } else {
                        0
                    };
                    seed_pos0 = p_pos;
                    seeded_next_pos = None;
                    tail = next;
                }
                if let Some(ref mut cb) = on_think_ckpt {
                    let pub_pos = (st.pos as usize).min(hist.len()) as u32;
                    cb(pub_pos);
                }
                break;
            }
        }
        next = tail;

        host.on_block_done(hist.len(), st.pos, model.profile().blocks);
        host.maybe_save_placement();
        host.kv_note_position(st.pos);
        if (st.pos as u64) + (K_SPEC_TOK as u64) + 1 > host.kv_backed_positions() {
            aff_ui::log::err(&format!(
                "kv cache: sequence reached {} and only {} positions are backed; stopping\n",
                st.pos,
                host.kv_backed_positions()
            ));
            stop = true;
        }
        if host.quit_requested() {
            stop = true;
        }
    }

    if persist_spec_ema && adaptive_width_on && my_blocks >= 4 {
        ema_buckets[ema_bucket_idx].commit_warm_calibration_with_opts(
            &surv_ema,
            &conf_pred_ema,
            &conf_act_ema,
            &cost_ema,
            &cost_samples,
            clean_commit_on,
        );
    }

    if let Some(lease) = sfx_lease {
        lease.release(hist);
    }
    if slot_dbg {
        aff_ui::log::err(&format!(
            "LOCAL slot {slot}: {my_blocks} blocks, {my_accepted} accepted ({:.2} tok/blk), {generated} generated\n",
            if my_blocks != 0 {
                (generated as f64) / (my_blocks as f64)
            } else {
                0.0
            }
        ));
    }
    generated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_64_matches_cpp_standard_reference() {
        // Standard mt19937_64(5489) 10000th output from C++11 [rand.predef] = 9981545732273789042.
        let mut rng = Mt19937_64::new(5489);
        let mut last = 0u64;
        for _ in 0..10_000 {
            last = rng.next_u64();
        }
        assert_eq!(last, 9_981_545_732_273_789_042u64);

        let u = rng.uniform_01_f64();
        assert!((0.0..1.0).contains(&u));
    }

    #[test]
    fn spec_ema_buckets_default_layout() {
        let buckets = new_spec_ema_buckets();
        assert_eq!(buckets.len(), 4);
        assert!(!buckets[0].inner.lock().initialized);
    }

    #[test]
    fn spec_fine_buckets_mapping_and_default() {
        if std::env::var_os("AFF_SPEC_FINE_BUCKETS").is_none() {
            assert!(spec_fine_buckets_enabled());
        }
        // Fine mode separates <8K from 8K..32K.
        assert_eq!(spec_ema_bucket_index(0, true), 0);
        assert_eq!(spec_ema_bucket_index(8191, true), 0);
        assert_eq!(spec_ema_bucket_index(8192, true), 1);
        assert_eq!(spec_ema_bucket_index(32767, true), 1);
        assert_eq!(spec_ema_bucket_index(32768, true), 2);
        assert_eq!(spec_ema_bucket_index(131071, true), 2);
        assert_eq!(spec_ema_bucket_index(131072, true), 3);

        // Coarse mode preserves 3-bucket behavior by collapsing <32K into bucket 1.
        assert_eq!(spec_ema_bucket_index(0, false), 1);
        assert_eq!(spec_ema_bucket_index(8191, false), 1);
        assert_eq!(spec_ema_bucket_index(8192, false), 1);
        assert_eq!(spec_ema_bucket_index(32767, false), 1);
        assert_eq!(spec_ema_bucket_index(32768, false), 2);
        assert_eq!(spec_ema_bucket_index(131071, false), 2);
        assert_eq!(spec_ema_bucket_index(131072, false), 3);
    }

    #[test]
    fn suffix_cost_calibration_respects_flag_and_preserves_dspark_widths() {
        if std::env::var_os("AFF_CALIBRATE_SUFFIX_COST").is_none() {
            assert!(!calibrate_suffix_cost_enabled());
        }
        // Default off: suffix blocks are skipped.
        assert!(!should_calibrate_cost(true, false, false, true, false, 8));
        // Enabled: clean non-forced/non-close-cut suffix blocks calibrate when q_off < K_MAX_Q.
        assert!(should_calibrate_cost(true, false, false, true, true, 8));
        assert!(!should_calibrate_cost(true, true, false, true, true, 8));
        assert!(!should_calibrate_cost(true, false, true, true, true, 8));
        assert!(!should_calibrate_cost(false, false, false, true, true, 8));
        assert!(!should_calibrate_cost(true, false, false, true, true, K_MAX_Q));

        // Updating a suffix width with rescale disabled leaves DSpark widths untouched.
        let (surv_ema, conf_pred_ema, _, mut cost_ema) = init_spec_ema_priors();
        let init_surv = surv_ema;
        let init_conf = conf_pred_ema;
        let init_c1_to_5: [f32; 5] = [cost_ema[1], cost_ema[2], cost_ema[3], cost_ema[4], cost_ema[5]];
        let mut cost_samples = [0u32; K_MAX_Q];
        let mut cost_last_step = [0u32; K_MAX_Q];
        let sfx_q = 10.min(K_MAX_Q - 1);
        let init_sfx = cost_ema[sfx_q];
        for blk in 1..=6 {
            update_cost_ema(
                &mut cost_ema,
                &mut cost_samples,
                &mut cost_last_step,
                sfx_q,
                210.0,
                blk,
                false,
                true,
            );
        }
        assert_eq!(cost_samples[sfx_q], 6);
        assert_ne!(cost_ema[sfx_q], init_sfx);
        assert_eq!(
            [cost_ema[1], cost_ema[2], cost_ema[3], cost_ema[4], cost_ema[5]],
            init_c1_to_5
        );
        assert_eq!(surv_ema, init_surv);
        assert_eq!(conf_pred_ema, init_conf);
    }

    #[test]
    fn greedy_cost_ema_calibrates_and_activates_depth_stop() {
        let (mut surv_ema, _, _, mut cost_ema) = init_spec_ema_priors();
        assert_eq!(cost_ema[0], 0.0);
        assert_eq!(cost_ema[1], 92.0);
        assert_eq!(cost_ema[2], 104.0);
        assert_eq!(cost_ema[7], 159.0);
        if K_MAX_Q > 8 {
            assert_eq!(cost_ema[8], 170.0);
        }

        // Greedy decode (`temperature == 0.0`) and `sc = None` must both allow cost calibration.
        let greedy_sc = SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        };
        assert_eq!(greedy_sc.temperature, 0.0);
        assert!(should_calibrate_cost(true, false, false, false, false, 1));
        assert!(should_calibrate_cost(true, false, false, false, false, 2));

        let mut cost_samples = [0u32; K_MAX_Q];
        let mut cost_last_step = [0u32; K_MAX_Q];
        surv_ema[1] = 0.10; // low survival -> (1 + 0.10) / cost_ema[2] < 1 / cost_ema[1] once calibrated

        let init_c1 = cost_ema[1];
        let init_c2 = cost_ema[2];
        // Before 4 samples on both q=1 and q=2, depth-stop cost model stays inactive.
        for blk in 1..=3 {
            update_cost_ema(
                &mut cost_ema,
                &mut cost_samples,
                &mut cost_last_step,
                1,
                75.0,
                blk,
                true,
                true,
            );
            update_cost_ema(
                &mut cost_ema,
                &mut cost_samples,
                &mut cost_last_step,
                2,
                118.0,
                blk,
                true,
                true,
            );
        }
        assert_eq!(cost_samples[1], 3);
        assert_eq!(cost_samples[2], 3);
        assert_ne!(cost_ema[1], init_c1);
        assert_ne!(cost_ema[2], init_c2);
        assert!(!should_use_cost_depth_stop(
            true,
            4,
            4,
            &cost_samples,
            &surv_ema,
            &cost_ema,
        ));

        // 4th sample advances `cost_samples[1] >= 4` and `cost_samples[2] >= 4` so depth-stop activates.
        update_cost_ema(
            &mut cost_ema,
            &mut cost_samples,
            &mut cost_last_step,
            1,
            75.0,
            4,
            true,
            true,
        );
        update_cost_ema(
            &mut cost_ema,
            &mut cost_samples,
            &mut cost_last_step,
            2,
            118.0,
            4,
            true,
            true,
        );
        assert_eq!(cost_samples[1], 4);
        assert_eq!(cost_samples[2], 4);
        assert!(should_use_cost_depth_stop(
            true,
            4,
            4,
            &cost_samples,
            &surv_ema,
            &cost_ema,
        ));
    }

    #[test]
    fn seeded_next_pos_prevents_double_seeding_across_blocks() {
        let mut seeded_next_pos: Option<usize> = None;
        let mut seed_calls: Vec<(u32, u32)> = Vec::new();
        let try_seed = |draft_on: bool,
                        seed_n: u32,
                        seed_pos0: u32,
                        snp: &mut Option<usize>,
                        calls: &mut Vec<(u32, u32)>| {
            if should_seed_dspark(draft_on, seed_n, seed_pos0, *snp) {
                calls.push((seed_n, seed_pos0));
                *snp = seed_end_pos(seed_pos0, seed_n);
            }
        };

        // Initial seed from prefill at pos0=0, len=16 -> seeded_next_pos = Some(16).
        try_seed(true, 16, 0, &mut seeded_next_pos, &mut seed_calls);
        assert_eq!(seeded_next_pos, Some(16));
        assert_eq!(seed_calls, vec![(16, 0)]);

        // Re-checking same (pos0=0, len=16) must not double-seed.
        try_seed(true, 16, 0, &mut seeded_next_pos, &mut seed_calls);
        assert_eq!(seed_calls.len(), 1);

        // Block 0 finishes at p_pos=16, k=3 -> overlap dspark_seed(4, 16) right after rollback.
        try_seed(true, 4, 16, &mut seeded_next_pos, &mut seed_calls);
        assert_eq!(seeded_next_pos, Some(20));
        assert_eq!(seed_calls, vec![(16, 0), (4, 16)]);

        // Top of Block 1 checks the same (pos0=16, len=4) -> skipped via seeded_next_pos.
        try_seed(true, 4, 16, &mut seeded_next_pos, &mut seed_calls);
        assert_eq!(seed_calls.len(), 2);

        // Mid-block think-close rollback invalidates seeded_next_pos -> re-seeds shortened span.
        seeded_next_pos = None;
        try_seed(true, 2, 16, &mut seeded_next_pos, &mut seed_calls);
        assert_eq!(seeded_next_pos, Some(18));
        assert_eq!(seed_calls, vec![(16, 0), (4, 16), (2, 16)]);

        // Zero rows or draft disabled never seed.
        try_seed(true, 0, 18, &mut seeded_next_pos, &mut seed_calls);
        try_seed(false, 4, 18, &mut seeded_next_pos, &mut seed_calls);
        assert_eq!(seed_calls.len(), 3);
    }

    #[test]
    fn high_cost_at_wide_q_preserves_steeper_marginal_slope_and_neighbor_probe_calibrates() {
        let (_, _, _, mut cost_ema) = init_spec_ema_priors();
        let mut cost_samples = [0u32; K_MAX_Q];
        let mut cost_last_step = [0u32; K_MAX_Q];
        let init_c5 = cost_ema[5];

        // On mxfp4mix, extra miss latency lifts q=6 from INIT_COST[6]=148 to ~172 ms.
        // Updating unvisited q=6 must NOT drag unvisited q<6 upward proportionally.
        for blk in 1..=8 {
            update_cost_ema(
                &mut cost_ema,
                &mut cost_samples,
                &mut cost_last_step,
                6,
                172.0,
                blk,
                true,
                true,
            );
        }
        assert!(cost_ema[6] > 160.0);
        assert!(
            cost_ema[5] <= init_c5 + 1e-4,
            "unvisited shorter width q=5 must not inflate upward with q=6: {}",
            cost_ema[5]
        );
        assert!(cost_ema[6] - cost_ema[5] > 20.0);

        // Paired neighbor probe: anchor q=6 (~168 ms), target q=5 (~144 ms, +24 ms marginal slope).
        let mut prefer_down = true;
        let nbr = select_probe_neighbor(5, 2, 6, &cost_samples, &mut prefer_down);
        assert_eq!(nbr, Some(4)); // picks unvisited lower neighbor before already-sampled q=6
        let nbr2 = select_probe_neighbor(6, 2, 6, &cost_samples, &mut prefer_down);
        assert_eq!(nbr2, Some(5));

        apply_neighbor_probe_result(
            &mut cost_ema,
            &mut cost_samples,
            &mut cost_last_step,
            6,
            5,
            168.0,
            144.0,
            12,
        );
        // Should snap close to ~0.857 * cost_ema[6] and steepen unvisited q=4 downward.
        assert!(cost_ema[6] - cost_ema[5] > 18.0);
        assert!(cost_ema[4] < 126.0);
        assert!(cost_samples[5] >= 4);
    }

    #[test]
    fn cost_recovery_v2_unlocks_visited_wide_q_downward_and_damps_early_spikes() {
        // Verify early cold spike damping (my_blocks <= 4) vs fast downward recovery (< 0.90 * old_c).
        let (_, _, _, mut ema_spike) = init_spec_ema_priors();
        let mut samp_spike = [0u32; K_MAX_Q];
        let mut last_spike = [0u32; K_MAX_Q];
        samp_spike[4] = 2;
        // Cold spike on block 3: step_ms=300 > old_c=126 -> clamped at 1.15*old_c with alpha=0.10.
        update_cost_ema(
            &mut ema_spike,
            &mut samp_spike,
            &mut last_spike,
            4,
            300.0,
            3,
            false,
            true,
        );
        let expected_early = 0.90 * 126.0 + 0.10 * (126.0 * 1.15);
        assert!(
            (ema_spike[4] - expected_early).abs() < 1e-3,
            "expected {expected_early}, got {}",
            ema_spike[4]
        );

        // Warm downward step (< 0.90 * old_c): alpha=0.30 downward recovery.
        let old_warm = ema_spike[4];
        update_cost_ema(
            &mut ema_spike,
            &mut samp_spike,
            &mut last_spike,
            4,
            100.0,
            10,
            false,
            true,
        );
        let expected_fast = 0.70 * old_warm + 0.30 * 100.0;
        assert!(
            (ema_spike[4] - expected_fast).abs() < 1e-3,
            "expected {expected_fast}, got {}",
            ema_spike[4]
        );

        // Verify downward rescaling of stale VISITED wider bucket (q=6 > q_off=4) when ratio < 1.0,
        // and stale +35.0 upper slope cap vs old v1 lockout.
        let setup_poisoned = || {
            let (_, _, _, mut c) = init_spec_ema_priors();
            let mut s = [0u32; K_MAX_Q];
            let mut l = [0u32; K_MAX_Q];
            s[6] = 3;
            l[6] = 2;
            c[6] = 260.0; // Poisoned cold wide bucket
            s[7] = 1;
            c[7] = 310.0;
            s[4] = 5;
            l[4] = 11;
            c[4] = 126.0;
            (c, s, l)
        };

        let (mut c_v1, mut s_v1, mut l_v1) = setup_poisoned();
        update_cost_ema(&mut c_v1, &mut s_v1, &mut l_v1, 4, 90.0, 12, true, false);
        assert!(
            (c_v1[6] - 260.0).abs() < 1e-4,
            "legacy v1 locked out visited q=6 > q_off=4 on ratio < 1.0"
        );

        let (mut c_v2, mut s_v2, mut l_v2) = setup_poisoned();
        update_cost_ema(&mut c_v2, &mut s_v2, &mut l_v2, 4, 90.0, 12, true, true);
        assert!(
            c_v2[6] < 260.0 - 10.0,
            "v2 must rescale stale visited q=6 downward when warm q=4 speeds up: {}",
            c_v2[6]
        );
        assert!(
            c_v2[6] <= c_v2[5] + 35.0 + 1e-4,
            "stale upper slope cap must bound c_v2[6] ({}) <= c_v2[5] ({}) + 35",
            c_v2[6],
            c_v2[5]
        );
        assert!(
            c_v2[7] <= c_v2[6] + 35.0 + 1e-4,
            "stale upper slope cap must bound c_v2[7] ({}) <= c_v2[6] ({}) + 35",
            c_v2[7],
            c_v2[6]
        );
    }

    #[test]
    fn spec_cost_recovery_v2_defaults_on_when_unset() {
        if std::env::var_os("AFF_SPEC_COST_RECOVERY_V2").is_none() {
            assert!(spec_cost_recovery_v2_enabled());
        }
    }

    #[test]
    fn probe_neighbor_defaults_off_when_unset() {
        if std::env::var_os("AFF_SPEC_PROBE_NEIGHBOR").is_none() {
            assert!(!probe_neighbor_enabled());
        }
    }

    #[test]
    fn spec_quad_init_curve_and_cost_recovery_v2_takeover() {
        if std::env::var_os("AFF_SPEC_QUAD_INIT").is_none() {
            assert!(spec_quad_init_enabled());
        }
        let (_, _, _, lin_cost) = init_spec_ema_priors_with(false);
        let (_, _, _, mut quad_cost) = init_spec_ema_priors_with(true);

        assert_eq!(quad_cost[0], 0.0);
        assert!((quad_cost[1] - INIT_COST[1]).abs() < 1e-4);
        // q=1..6 stays gentle (at or below linear priors so short/mid widths aren't choked).
        for q in 2..=6 {
            assert!(quad_cost[q] > quad_cost[q - 1] * 1.01);
            assert!(quad_cost[q] <= lin_cost[q] + 1e-3);
        }
        // q >= 8 reflects super-linear MoE unique-expert growth prior to real measurements.
        assert!(quad_cost[8] > lin_cost[8]);
        assert!(quad_cost[K_MAX_Q - 1] > lin_cost[K_MAX_Q - 1] + 50.0);

        // Once real measurements arrive, cost_recovery_v2 converges smoothly to observed latency.
        let mut cost_samples = [0u32; K_MAX_Q];
        let mut cost_last_step = [0u32; K_MAX_Q];
        let before_q8 = quad_cost[8];
        for blk in 1..=12 {
            update_cost_ema(
                &mut quad_cost,
                &mut cost_samples,
                &mut cost_last_step,
                8,
                140.0,
                blk,
                true,
                true,
            );
        }
        assert!(quad_cost[8] < before_q8 - 10.0);
        assert!(quad_cost[8] < 155.0);
    }

    #[test]
    fn spec_ema_bucket_reuse_resets_sequence_state_and_preserves_cost_calibration() {
        let buckets = new_spec_ema_buckets();
        // Request 1 ends with terrible q=1 survival (0.05 < INIT_SURV[1]=0.75) and high q=2..4 survival (0.88 > INIT_SURV),
        // plus warm calibrated costs (q=1: 75ms, q=2: 118ms).
        let (mut s1, cp1, ca1, mut c1) = init_spec_ema_priors_with(true);
        s1[1] = 0.05;
        s1[2] = 0.88;
        c1[1] = 75.0;
        c1[2] = 118.0;
        let mut samp1 = [0u32; K_MAX_Q];
        samp1[1] = 12;
        samp1[2] = 12;
        buckets[0].commit_warm_calibration(&s1, &cp1, &ca1, &c1, &samp1);

        // Request 2 starts with clean priors, restores warm hardware calibration, floors low s1[1] to INIT_SURV[1],
        // and preserves high s1[2] (0.88) so wide Turn-2 sequences stay fast.
        let (mut s2, mut cp2, mut ca2, mut c2) = init_spec_ema_priors_with(true);
        let init_surv = s2;
        let mut samp2 = [0u32; K_MAX_Q];
        assert!(buckets[0].restore_warm_calibration(
            &mut s2,
            &init_surv,
            &mut cp2,
            &mut ca2,
            &mut c2,
            &mut samp2
        ));
        assert!((c2[1] - 75.0).abs() < 1e-4);
        assert!((c2[2] - 118.0).abs() < 1e-4);
        assert_eq!(samp2[1], 12);
        assert!((s2[1] - INIT_SURV[1]).abs() < 1e-6);
        assert!((s2[2] - 0.88).abs() < 1e-6);
        assert!(!should_use_cost_depth_stop(
            true,
            4,
            4,
            &samp2,
            &s2,
            &c2,
        ));
    }

    #[test]
    fn draft_conf_stop_truncates_cumulative_product_preserving_first_token() {
        if std::env::var_os("AFF_DRAFT_CONF_STOP").is_none() {
            assert!(draft_conf_stop_tau().is_none());
        }
        assert_eq!(parse_draft_conf_stop_tau(Some("0"), Some("0.06")), None);
        assert_eq!(parse_draft_conf_stop_tau(Some("1"), None), Some(0.06));
        assert_eq!(
            parse_draft_conf_stop_tau(Some("1"), Some("0.12")),
            Some(0.12)
        );
        assert_eq!(parse_draft_conf_stop_tau(Some("0.08"), None), Some(0.08));

        // High cumulative confidence keeps all draft tokens.
        assert_eq!(apply_draft_conf_stop(4, &[0.9, 0.9, 0.9, 0.9], 0.06), 4);
        // Cumulative product at i=2: 0.8 * 0.5 * 0.1 = 0.04 < 0.06 -> truncates beyond i=2 (keeps 2 tokens).
        assert_eq!(apply_draft_conf_stop(5, &[0.8, 0.5, 0.1, 0.9, 0.9], 0.06), 2);
        // Even if i=0 is below tau, i>=1 guard preserves at least 1 token unless i=1 also drops below tau.
        assert_eq!(apply_draft_conf_stop(3, &[0.02, 1.0, 1.0], 0.06), 1);
        assert_eq!(apply_draft_conf_stop(1, &[0.01], 0.06), 1);
        assert_eq!(apply_draft_conf_stop(4, &[], 0.06), 4);
    }

    #[test]
    fn spec_ema_clean_commit_preserves_unvisited_widths_and_caps_restore_samples() {
        if std::env::var_os("AFF_SPEC_EMA_CLEAN_COMMIT").is_none() {
            assert!(!spec_ema_clean_commit_enabled());
        }
        let buckets = new_spec_ema_buckets();

        // Request 1 calibrates q=1 (75ms, 10 samples) and q=4 (140ms, 8 samples); q=2,3 unvisited.
        let (s1, cp1, ca1, mut c1) = init_spec_ema_priors_with(true);
        c1[1] = 75.0;
        c1[2] = 999.0; // bogus prior/rescale on unvisited width
        c1[4] = 140.0;
        let mut samp1 = [0u32; K_MAX_Q];
        samp1[1] = 10;
        samp1[4] = 8;
        buckets[0].commit_warm_calibration_with_opts(&s1, &cp1, &ca1, &c1, &samp1, true);

        {
            let st = buckets[0].inner.lock();
            assert!((st.cost_ema[1] - 75.0).abs() < 1e-4);
            assert_eq!(st.cost_samples[1], 10);
            assert_eq!(st.cost_ema[2], 0.0);
            assert_eq!(st.cost_samples[2], 0);
            assert!((st.cost_ema[4] - 140.0).abs() < 1e-4);
            assert_eq!(st.cost_samples[4], 8);
        }

        // Request 2 visits q=1 (1 cold sample -> ignored because warm q=1 has >= 2 samples),
        // visits q=2 (3 samples -> initialized directly without blending against 0.0),
        // visits q=4 (4 samples -> blended 0.5*140 + 0.5*120 = 130).
        let (s2, cp2, ca2, mut c2) = init_spec_ema_priors_with(true);
        c2[1] = 250.0;
        c2[2] = 110.0;
        c2[4] = 120.0;
        let mut samp2 = [0u32; K_MAX_Q];
        samp2[1] = 1;
        samp2[2] = 3;
        samp2[4] = 4;
        buckets[0].commit_warm_calibration_with_opts(&s2, &cp2, &ca2, &c2, &samp2, true);

        {
            let st = buckets[0].inner.lock();
            assert!(
                (st.cost_ema[1] - 75.0).abs() < 1e-4,
                "1 cold sample must not dilute warm q=1: {}",
                st.cost_ema[1]
            );
            assert_eq!(st.cost_samples[1], 10);
            assert!(
                (st.cost_ema[2] - 110.0).abs() < 1e-4,
                "newly visited q=2 must not blend against 0.0: {}",
                st.cost_ema[2]
            );
            assert_eq!(st.cost_samples[2], 3);
            assert!(
                (st.cost_ema[4] - 130.0).abs() < 1e-4,
                "warm q=4 should blend 0.5*140 + 0.5*120: {}",
                st.cost_ema[4]
            );
            assert_eq!(st.cost_samples[4], 8);
        }

        // Restoring with clean_commit=true caps cost_samples <= 2 so cost depth-stop needs fresh blocks.
        let (mut rs, mut rcp, mut rca, mut rc) = init_spec_ema_priors_with(true);
        let init_surv = rs;
        let mut rsamp = [0u32; K_MAX_Q];
        assert!(buckets[0].restore_warm_calibration_with_opts(
            &mut rs,
            &init_surv,
            &mut rcp,
            &mut rca,
            &mut rc,
            &mut rsamp,
            true,
        ));
        assert_eq!(rsamp[1], 2);
        assert_eq!(rsamp[2], 2);
        assert_eq!(rsamp[4], 2);
        assert_eq!(rsamp[3], 0);
        assert!((rc[1] - 75.0).abs() < 1e-4);
        assert!((rc[2] - 110.0).abs() < 1e-4);
        assert!((rc[4] - 130.0).abs() < 1e-4);
        assert!(!should_use_cost_depth_stop(
            true, 4, 4, &rsamp, &rs, &rc,
        ));
    }

    #[test]
    fn spec_ema_cross_bucket_seeding_only_pairs_0_and_1() {
        if std::env::var_os("AFF_SPEC_EMA_CROSS_SEED").is_none() {
            assert!(!spec_ema_cross_seed_enabled());
        }
        assert_eq!(cross_seed_neighbor_bucket(0, true), Some(1));
        assert_eq!(cross_seed_neighbor_bucket(1, true), Some(0));
        assert_eq!(cross_seed_neighbor_bucket(2, true), None);
        assert_eq!(cross_seed_neighbor_bucket(3, true), None);
        assert_eq!(cross_seed_neighbor_bucket(0, false), None);
        assert_eq!(cross_seed_neighbor_bucket(1, false), None);

        let buckets = new_spec_ema_buckets();
        let (s0, cp0, ca0, mut c0) = init_spec_ema_priors_with(true);
        c0[1] = 82.0;
        c0[3] = 128.0;
        let mut samp0 = [0u32; K_MAX_Q];
        samp0[1] = 15;
        samp0[3] = 9;
        buckets[0].commit_warm_calibration_with_opts(&s0, &cp0, &ca0, &c0, &samp0, true);

        // Bucket 1 uninitialized -> seeds from bucket 0 with samples capped at <= 2.
        let (mut rs, mut rcp, mut rca, mut rc) = init_spec_ema_priors_with(true);
        let init_surv = rs;
        let mut rsamp = [0u32; K_MAX_Q];
        assert!(restore_ema_with_fallback(
            &buckets, 1, true, true, true, &mut rs, &init_surv, &mut rcp, &mut rca, &mut rc,
            &mut rsamp,
        ));
        assert!((rc[1] - 82.0).abs() < 1e-4);
        assert!((rc[3] - 128.0).abs() < 1e-4);
        assert_eq!(rsamp[1], 2);
        assert_eq!(rsamp[3], 2);
        // Neighbor bucket 0 untouched and bucket 1 still uninitialized.
        assert_eq!(buckets[0].inner.lock().cost_samples[1], 15);
        assert!(!buckets[1].inner.lock().initialized);

        // Reverse direction: bucket 0 empty, bucket 1 warm -> seeds 0 from 1.
        let buckets_rev = new_spec_ema_buckets();
        buckets_rev[1].commit_warm_calibration_with_opts(&s0, &cp0, &ca0, &c0, &samp0, true);
        let mut rsamp_r = [0u32; K_MAX_Q];
        let mut rc_r = init_spec_ema_priors_with(true).3;
        assert!(restore_ema_with_fallback(
            &buckets_rev, 0, true, false, true, &mut rs, &init_surv, &mut rcp, &mut rca,
            &mut rc_r, &mut rsamp_r,
        ));
        assert!((rc_r[1] - 82.0).abs() < 1e-4);
        assert_eq!(rsamp_r[1], 2);
        assert!(!buckets_rev[0].inner.lock().initialized);

        // Bucket 2 stays isolated even when bucket 1 is warm.
        let mut rsamp_2 = [0u32; K_MAX_Q];
        let mut rc_2 = init_spec_ema_priors_with(true).3;
        assert!(!restore_ema_with_fallback(
            &buckets_rev, 2, true, true, true, &mut rs, &init_surv, &mut rcp, &mut rca, &mut rc_2,
            &mut rsamp_2,
        ));
        assert_eq!(rsamp_2[1], 0);
    }

    #[test]
    fn suffix_cost_prop_scales_proportionally_and_respects_floor() {
        if std::env::var_os("AFF_SUFFIX_COST_PROP").is_none() {
            assert!(!suffix_cost_prop_enabled());
        }
        assert!((compute_suffix_cost_ms(150.0, 90.0, false, false) - 150.0).abs() < 1e-4);
        assert!((compute_suffix_cost_ms(150.0, 90.0, false, true) - 150.0).abs() < 1e-4);
        assert!((compute_suffix_cost_ms(150.0, 90.0, true, false) - 130.0).abs() < 1e-4);
        assert!((compute_suffix_cost_ms(150.0, 90.0, true, true) - 120.0).abs() < 1e-4);
        assert!((compute_suffix_cost_ms(100.0, 90.0, true, true) - 90.0).abs() < 1e-4);
        assert!((compute_suffix_cost_ms(100.0, 90.0, true, false) - 90.0).abs() < 1e-4);
    }

    #[test]
    fn plain_cost_clamp_clamps_fresh_q1_when_enabled_only() {
        if std::env::var_os("AFF_SPEC_PLAIN_COST_CLAMP").is_none() {
            assert!(!spec_plain_cost_clamp_enabled());
        }
        // q=1 is freshly sampled (samples=5, last_step=10), so +8 staleness check skips it.
        let (_, _, _, mut cost_off) = init_spec_ema_priors();
        let mut samp_off = [0u32; K_MAX_Q];
        let mut last_off = [0u32; K_MAX_Q];
        cost_off[1] = 100.0;
        samp_off[1] = 5;
        last_off[1] = 10;
        cost_off[2] = 90.0;
        samp_off[2] = 5;
        last_off[2] = 10;

        let mut cost_on = cost_off;
        let mut samp_on = samp_off;
        let mut last_on = last_off;

        update_cost_ema_inner(
            &mut cost_off,
            &mut samp_off,
            &mut last_off,
            2,
            80.0,
            11,
            true,
            true,
            false,
        );
        update_cost_ema_inner(
            &mut cost_on,
            &mut samp_on,
            &mut last_on,
            2,
            80.0,
            11,
            true,
            true,
            true,
        );

        // Disabled: fresh q=1 stays unclamped at 100.0.
        assert!((cost_off[1] - 100.0).abs() < 1e-4);
        // Enabled: q=1 clamps immediately to new_c * 0.99.
        let expected_c1 = cost_on[2] * 0.99;
        assert!((cost_on[1] - expected_c1).abs() < 1e-4);
        assert!(cost_on[1] < 90.0);
    }
}
