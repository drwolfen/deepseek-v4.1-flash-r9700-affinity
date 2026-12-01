//! Global LFU-with-decay expert placement strategy (`ExpertHeat`), matching
//! `src/engine/expert_heat.{h,cpp}` and `tests/test_expert_heat.cpp` bit-for-bit.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

pub const HEAT_PROFILE_MAGIC: [u8; 8] = *b"affprof1";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertTier {
    Vram = 0,
    Pool = 1,
    Ssd = 2,
}

impl ExpertTier {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Vram),
            1 => Some(Self::Pool),
            2 => Some(Self::Ssd),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatParams {
    pub decay: f32,
    pub hysteresis: f32,
    pub min_gain: f32,
    pub warmup_ticks: u32,
    pub max_block_credit: u32,
    pub cooldown_steps: u32,
}

impl Default for HeatParams {
    fn default() -> Self {
        Self {
            decay: 0.98,
            hysteresis: 1.25,
            min_gain: 1.5,
            warmup_ticks: 0,
            max_block_credit: 0,
            cooldown_steps: 0,
        }
    }
}

/// V4.1 (40 layers x 384 experts) protected massive/outlier experts.
/// Mirrors `is_v41_massive_expert` in `src/gpu/static_placement.hip`.
#[inline]
pub fn is_v41_massive_expert(n_layer: u32, n_expert: u32, idx: u32) -> bool {
    if n_layer != 40 || n_expert != 384 {
        return false;
    }
    const K_MASSIVE: &[(u16, u16)] = &[
        (0, 79),
        (1, 382),
        (2, 222),
        (8, 237),
        (10, 102),
        (14, 199),
        (15, 355),
        (16, 3),
        (17, 311),
        (18, 350),
        (19, 370),
        (20, 180),
        (21, 320),
        (22, 121),
        (23, 268),
        (24, 339),
        (25, 244),
        (26, 157),
        (26, 170),
        (27, 223),
        (28, 7),
        (29, 243),
        (30, 50),
        (31, 280),
        (31, 370),
        (33, 332),
        (34, 344),
        (35, 316),
        (35, 364),
        (36, 7),
        (36, 53),
        (36, 335),
        (36, 370),
        (37, 123),
        (37, 127),
        (37, 224),
        (37, 288),
        (37, 290),
        (38, 67),
        (38, 100),
        (38, 121),
        (38, 173),
        (38, 222),
        (38, 239),
        (38, 250),
        (38, 383),
        (39, 4),
        (39, 7),
        (39, 12),
        (39, 13),
        (39, 33),
        (39, 62),
        (39, 82),
        (39, 83),
        (39, 87),
        (39, 92),
        (39, 103),
        (39, 105),
        (39, 118),
        (39, 119),
        (39, 139),
        (39, 178),
        (39, 180),
        (39, 182),
        (39, 188),
        (39, 190),
        (39, 229),
        (39, 269),
        (39, 307),
        (39, 312),
        (39, 318),
        (39, 331),
        (39, 350),
        (39, 351),
        (39, 356),
        (39, 359),
        (39, 366),
        (39, 375),
        (39, 378),
        (39, 382),
    ];
    let l = (idx / 384) as u16;
    let e = (idx % 384) as u16;
    K_MASSIVE.binary_search(&(l, e)).is_ok()
}

#[derive(Clone, Debug, Default)]
pub struct ExpertHeat {
    params: HeatParams,
    n_layer: u32,
    n_expert: u32,
    ticks: u64,
    heat: Vec<f32>,
    tier: Vec<ExpertTier>,
    busy: Vec<u8>,
    protected: Vec<u8>,
    cooldown_until: Vec<u64>,
    res_count: Vec<u32>,
    demand: Vec<u32>,
    demand_seen: Vec<u8>,
}

impl ExpertHeat {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn init(&mut self, n_layer: u32, n_expert: u32, params: HeatParams) {
        self.params = params;
        self.n_layer = n_layer;
        self.n_expert = n_expert;
        self.ticks = 0;
        let n = (n_layer as usize).saturating_mul(n_expert as usize);
        self.heat.clear();
        self.heat.resize(n, 0.0);
        self.tier.clear();
        self.tier.resize(n, ExpertTier::Ssd);
        self.busy.clear();
        self.busy.resize(n, 0);
        self.protected.clear();
        self.protected.resize(n, 0);
        self.cooldown_until.clear();
        self.cooldown_until.resize(n, 0);
        self.res_count.clear();
        self.res_count.resize(n_layer as usize, 0);
        self.demand.clear();
        self.demand.reserve(n);
        self.demand_seen.clear();
        self.demand_seen.resize(n, 0);
    }

    #[inline]
    pub fn ready(&self) -> bool {
        self.n_expert != 0
    }

    #[inline]
    pub fn n_layer(&self) -> u32 {
        self.n_layer
    }

    #[inline]
    pub fn n_expert(&self) -> u32 {
        self.n_expert
    }

    #[inline]
    pub fn params(&self) -> HeatParams {
        self.params
    }

    #[inline]
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    #[inline]
    pub fn warm(&self) -> bool {
        self.ticks >= self.params.warmup_ticks as u64
    }

    pub fn set_tier(&mut self, idx: u32, t: ExpertTier) {
        let i = idx as usize;
        if i >= self.tier.len() || self.n_expert == 0 {
            return;
        }
        let l = (idx / self.n_expert) as usize;
        let prev = self.tier[i];
        if prev == ExpertTier::Vram && t != ExpertTier::Vram {
            self.res_count[l] = self.res_count[l].saturating_sub(1);
        } else if prev != ExpertTier::Vram && t == ExpertTier::Vram {
            self.res_count[l] += 1;
        }
        if self.ticks > 0 && self.params.cooldown_steps > 0 && prev != t {
            self.cooldown_until[i] =
                self.ticks + (self.params.cooldown_steps as u64) * (self.n_layer as u64);
        }
        self.tier[i] = t;
    }

    pub fn set_tier_no_cooldown(&mut self, idx: u32, t: ExpertTier) {
        let i = idx as usize;
        if i >= self.tier.len() || self.n_expert == 0 {
            return;
        }
        let l = (idx / self.n_expert) as usize;
        let prev = self.tier[i];
        if prev == ExpertTier::Vram && t != ExpertTier::Vram {
            self.res_count[l] = self.res_count[l].saturating_sub(1);
        } else if prev != ExpertTier::Vram && t == ExpertTier::Vram {
            self.res_count[l] += 1;
        }
        self.tier[i] = t;
    }

    #[inline]
    pub fn tier(&self, idx: u32) -> ExpertTier {
        self.tier[idx as usize]
    }

    #[inline]
    pub fn set_busy(&mut self, idx: u32, b: bool) {
        if let Some(slot) = self.busy.get_mut(idx as usize) {
            *slot = u8::from(b);
        }
    }

    #[inline]
    pub fn is_busy(&self, idx: u32) -> bool {
        self.busy.get(idx as usize).copied().unwrap_or(0) != 0
    }

    #[inline]
    pub fn set_protected(&mut self, idx: u32, p: bool) {
        if let Some(slot) = self.protected.get_mut(idx as usize) {
            *slot = u8::from(p);
        }
    }

    #[inline]
    pub fn is_protected(&self, idx: u32) -> bool {
        self.protected.get(idx as usize).copied().unwrap_or(0) != 0
    }

    #[inline]
    pub fn heat(&self, idx: u32) -> f32 {
        self.heat[idx as usize]
    }

    pub fn observe(&mut self, layer: u32, experts: &[u32], counts: Option<&[u32]>) {
        if layer >= self.n_layer {
            return;
        }
        let ne = self.n_expert as usize;
        let base = (layer as usize) * ne;
        let row = &mut self.heat[base..base + ne];
        for h in row.iter_mut() {
            *h *= self.params.decay;
        }
        let cap = self.params.max_block_credit;
        for (i, &e) in experts.iter().enumerate() {
            if e < self.n_expert {
                let mut credit = match counts {
                    Some(c) if i < c.len() => c[i] as f32,
                    _ => 1.0f32,
                };
                if cap > 0 && credit > cap as f32 {
                    credit = cap as f32;
                }
                row[e as usize] += credit;
            }
        }
        self.ticks += 1;
    }

    pub fn pick(&self) -> Option<(u32, u32)> {
        if !self.warm() || !self.ready() {
            return None;
        }
        let mut hot = u32::MAX;
        let mut cold = u32::MAX;
        let mut hot_h = 0.0f32;
        let mut cold_h = 0.0f32;
        let mut hot_res = 0u32;
        let mut cold_res = 0u32;

        let ne = self.n_expert as usize;
        for l in 0..self.n_layer as usize {
            let rc = self.res_count[l];
            let base = l * ne;
            for e in 0..ne {
                let i = base + e;
                if self.busy[i] != 0 || self.ticks < self.cooldown_until[i] {
                    continue;
                }
                let h = self.heat[i];
                match self.tier[i] {
                    ExpertTier::Pool => {
                        if hot == u32::MAX || h > hot_h || (h == hot_h && rc < hot_res) {
                            hot = i as u32;
                            hot_h = h;
                            hot_res = rc;
                        }
                    }
                    ExpertTier::Vram if self.protected[i] == 0 => {
                        if cold == u32::MAX || h < cold_h || (h == cold_h && rc > cold_res) {
                            cold = i as u32;
                            cold_h = h;
                            cold_res = rc;
                        }
                    }
                    _ => {}
                }
            }
        }
        if hot == u32::MAX || cold == u32::MAX {
            return None;
        }
        if hot_h < cold_h * self.params.hysteresis + self.params.min_gain {
            return None;
        }
        Some((hot, cold))
    }

    pub fn clear_demand(&mut self) {
        self.demand.clear();
        self.demand_seen.fill(0);
    }

    pub fn note_missing(&mut self, layer: u32, experts: &[u32], append: bool) {
        if !append {
            self.clear_demand();
        }
        if layer >= self.n_layer {
            return;
        }
        if self.demand_seen.len() != self.heat.len() {
            self.demand_seen.resize(self.heat.len(), 0);
        }
        let base = (layer as usize) * (self.n_expert as usize);
        for &e in experts {
            if e < self.n_expert {
                let idx = (base + e as usize) as u32;
                if self.demand_seen[idx as usize] == 0 {
                    self.demand_seen[idx as usize] = 1;
                    self.demand.push(idx);
                }
            }
        }
    }

    pub fn pick_demand(&mut self) -> Option<(u32, u32)> {
        if !self.warm() || !self.ready() || self.demand.is_empty() {
            return None;
        }
        let mut cold = u32::MAX;
        let mut cold_res = 0u32;
        let mut cold_h = 0.0f32;
        let ne = self.n_expert as usize;
        for l in 0..self.n_layer as usize {
            let rc = self.res_count[l];
            let base = l * ne;
            for e in 0..ne {
                let i = base + e;
                if self.busy[i] != 0
                    || self.protected[i] != 0
                    || self.ticks < self.cooldown_until[i]
                    || self.tier[i] != ExpertTier::Vram
                {
                    continue;
                }
                let h = self.heat[i];
                if cold == u32::MAX || h < cold_h || (h == cold_h && rc > cold_res) {
                    cold = i as u32;
                    cold_h = h;
                    cold_res = rc;
                }
            }
        }
        if cold == u32::MAX {
            return None;
        }

        let thresh = cold_h * self.params.hysteresis + self.params.min_gain;
        let mut consumed = 0usize;
        let mut found = None;
        while consumed < self.demand.len() {
            let idx = self.demand[consumed];
            consumed += 1;
            let iu = idx as usize;
            if iu < self.demand_seen.len() {
                self.demand_seen[iu] = 0;
            }
            if self.busy[iu] != 0
                || self.ticks < self.cooldown_until[iu]
                || self.tier[iu] != ExpertTier::Pool
            {
                continue;
            }
            if self.heat[iu] < thresh {
                continue;
            }
            found = Some((idx, cold));
            break;
        }
        if consumed > 0 {
            self.demand.drain(..consumed);
        }
        found
    }

    pub fn pick_hint(&self, idx: u32, protect_list: &[u32]) -> Option<u32> {
        let iu = idx as usize;
        if !self.ready() || iu >= self.heat.len() {
            return None;
        }
        if self.busy[iu] != 0
            || self.ticks < self.cooldown_until[iu]
            || self.tier[iu] != ExpertTier::Pool
        {
            return None;
        }
        let mut cold = u32::MAX;
        let mut cold_res = 0u32;
        let mut cold_h = 0.0f32;
        let ne = self.n_expert as usize;
        for l in 0..self.n_layer as usize {
            let rc = self.res_count[l];
            let base = l * ne;
            for e in 0..ne {
                let i = base + e;
                if self.busy[i] != 0
                    || self.protected[i] != 0
                    || self.ticks < self.cooldown_until[i]
                    || self.tier[i] != ExpertTier::Vram
                {
                    continue;
                }
                if protect_list.contains(&(i as u32)) {
                    continue;
                }
                let h = self.heat[i];
                if cold == u32::MAX || h < cold_h || (h == cold_h && rc > cold_res) {
                    cold = i as u32;
                    cold_h = h;
                    cold_res = rc;
                }
            }
        }
        if cold == u32::MAX {
            None
        } else {
            Some(cold)
        }
    }

    #[inline]
    pub fn snapshot(&self) -> Vec<f32> {
        self.heat.clone()
    }

    #[inline]
    pub fn heat_slice(&self) -> &[f32] {
        &self.heat
    }

    pub fn seed(&mut self, p: &[f32]) {
        if p.len() != self.heat.len() {
            return;
        }
        self.heat.copy_from_slice(p);
    }

    pub fn resident_per_layer(&self) -> Vec<u32> {
        let ne = self.n_expert as usize;
        let mut out = vec![0u32; self.n_layer as usize];
        for (l, slot) in out.iter_mut().enumerate() {
            let base = l * ne;
            let mut n = 0u32;
            for e in 0..ne {
                if self.tier[base + e] == ExpertTier::Vram {
                    n += 1;
                }
            }
            *slot = n;
        }
        out
    }

    pub fn save_heat_profile<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        if !self.ready() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "placement engine not running",
            ));
        }
        save_heat_profile(path, self.n_layer, self.n_expert, &self.heat)
    }
}

/// Atomically writes `path.tmp` and renames to `path` in the `affprof1` side-file format.
pub fn save_heat_profile<P: AsRef<Path>>(
    path: P,
    n_layer: u32,
    n_expert: u32,
    plane: &[f32],
) -> io::Result<()> {
    let want = (n_layer as usize).saturating_mul(n_expert as usize);
    if want == 0 || plane.len() != want {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "heat plane is not layer x expert",
        ));
    }
    let path = path.as_ref();
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp_path = Path::new(&tmp);

    let write_res = (|| -> io::Result<()> {
        let mut f = File::create(tmp_path)?;
        f.write_all(&HEAT_PROFILE_MAGIC)?;
        f.write_all(&n_layer.to_le_bytes())?;
        f.write_all(&n_expert.to_le_bytes())?;
        // Little-endian f32 body matching C++ fwrite on x86_64.
        let mut chunk = [0u8; 4096];
        let mut idx = 0usize;
        while idx < plane.len() {
            let take = (plane.len() - idx).min(chunk.len() / 4);
            for j in 0..take {
                chunk[j * 4..j * 4 + 4].copy_from_slice(&plane[idx + j].to_le_bytes());
            }
            f.write_all(&chunk[..take * 4])?;
            idx += take;
        }
        f.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(tmp_path);
        return Err(e);
    }
    if let Err(e) = fs::rename(tmp_path, path) {
        let _ = fs::remove_file(tmp_path);
        return Err(e);
    }
    Ok(())
}

/// Reads an `affprof1` heat profile side-file, returning `(n_layer, n_expert, values)`.
pub fn load_heat_profile<P: AsRef<Path>>(path: P) -> io::Result<(u32, u32, Vec<f32>)> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr)?;
    if hdr[..8] != HEAT_PROFILE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not an aff-profile file (bad magic)",
        ));
    }
    let n_layer = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let n_expert = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let n = (n_layer as usize).saturating_mul(n_expert as usize);
    if n == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "zero-sized profile",
        ));
    }
    let mut raw = vec![0u8; n * 4];
    f.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes(c.try_into().unwrap()));
    }
    Ok((n_layer, n_expert, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_tie_break_and_guards() {
        let mut eh = ExpertHeat::new();
        eh.init(2, 4, HeatParams::default());

        for idx in [0, 1, 2, 4] {
            eh.set_tier(idx, ExpertTier::Vram);
        }
        for idx in [3, 5, 6, 7] {
            eh.set_tier(idx, ExpertTier::Pool);
        }

        eh.observe(1, &[1], Some(&[2]));
        let (prom, dem) = eh.pick().expect("should pick swap");
        assert_eq!(prom, 5);
        assert!(dem < 4);
    }

    #[test]
    fn max_block_credit_and_demand() {
        let mut eh = ExpertHeat::new();
        let p = HeatParams {
            decay: 0.992,
            hysteresis: 1.25,
            min_gain: 3.0,
            warmup_ticks: 0,
            max_block_credit: 2,
            cooldown_steps: 0,
        };
        eh.init(1, 4, p);
        eh.set_tier(0, ExpertTier::Vram);
        eh.set_tier(1, ExpertTier::Pool);

        eh.observe(0, &[1], Some(&[6]));
        assert_eq!(eh.heat(1), 2.0);
        assert!(eh.pick().is_none());

        eh.note_missing(0, &[1], false);
        assert!(eh.pick_demand().is_none());

        eh.observe(0, &[1], Some(&[6]));
        assert_eq!(eh.pick(), Some((1, 0)));

        eh.note_missing(0, &[1], false);
        assert_eq!(eh.pick_demand(), Some((1, 0)));
    }

    #[test]
    fn cooldown_steps_parity() {
        let mut eh = ExpertHeat::new();
        let p = HeatParams {
            decay: 1.0,
            hysteresis: 1.0,
            min_gain: 1.0,
            warmup_ticks: 0,
            max_block_credit: 0,
            cooldown_steps: 16,
        };
        let n_layer = 3;
        eh.init(n_layer, 4, p);

        eh.set_tier(0, ExpertTier::Vram);
        eh.set_tier(1, ExpertTier::Vram);
        eh.set_tier(2, ExpertTier::Pool);
        eh.set_tier(3, ExpertTier::Pool);

        eh.observe(0, &[2], Some(&[5]));
        assert_eq!(eh.ticks(), 1);
        let (prom, _) = eh.pick().unwrap();
        assert_eq!(prom, 2);

        eh.set_tier(2, ExpertTier::Vram);
        eh.set_tier(0, ExpertTier::Pool);

        for _ in 0..(p.cooldown_steps * n_layer - 1) {
            eh.observe(0, &[0], Some(&[10]));
            assert!(eh.pick().is_none());
            eh.note_missing(0, &[0], false);
            assert!(eh.pick_demand().is_none());
        }

        eh.observe(0, &[0], Some(&[10]));
        assert_eq!(eh.pick(), Some((0, 1)));
        eh.note_missing(0, &[0], false);
        assert_eq!(eh.pick_demand(), Some((0, 1)));

        eh.set_tier(0, ExpertTier::Vram);
        eh.set_tier(1, ExpertTier::Pool);
        eh.set_tier(4, ExpertTier::Vram);
        eh.observe(0, &[2], Some(&[10]));
        eh.observe(0, &[3], Some(&[10]));
        assert!(eh.pick().is_none());
        eh.note_missing(0, &[3], false);
        assert!(eh.pick_demand().is_none());

        for _ in 0..(p.cooldown_steps * n_layer) {
            eh.observe(2, &[0], Some(&[5]));
        }
        assert_eq!(eh.pick(), Some((3, 4)));
    }

    #[test]
    fn demand_append_dedup_clear_and_hint() {
        let mut eh = ExpertHeat::new();
        let p = HeatParams {
            decay: 1.0,
            hysteresis: 1.25,
            min_gain: 1.5,
            ..HeatParams::default()
        };
        eh.init(3, 4, p);
        for i in [0, 1, 2, 4, 8, 9] {
            eh.set_tier(i, ExpertTier::Vram);
        }
        for i in [3, 5, 6, 7, 10, 11] {
            eh.set_tier(i, ExpertTier::Pool);
        }

        eh.observe(0, &[3], Some(&[1]));
        eh.observe(1, &[1, 3], Some(&[2, 3]));
        eh.observe(2, &[3], Some(&[4]));

        eh.clear_demand();
        eh.note_missing(0, &[3, 3], true);
        eh.note_missing(1, &[1, 3, 1], true);
        eh.note_missing(1, &[1], true);
        eh.note_missing(2, &[3, 3], true);

        let (p1, d1) = eh.pick_demand().unwrap();
        assert_eq!(p1, 5);
        assert!(d1 < 4);
        eh.set_busy(p1, true);
        eh.set_busy(d1, true);

        let (p2, d2) = eh.pick_demand().unwrap();
        assert_eq!(p2, 7);
        assert!(d2 < 4);
        eh.set_busy(p2, true);
        eh.set_busy(d2, true);

        let (p3, d3) = eh.pick_demand().unwrap();
        assert_eq!(p3, 11);
        assert!(d3 < 4);
        eh.set_busy(p3, true);
        eh.set_busy(d3, true);

        assert!(eh.pick_demand().is_none());

        for i in [5, 7, 11, 0, 1, 2] {
            eh.set_busy(i, false);
        }
        eh.note_missing(1, &[1, 3, 1], true);
        eh.clear_demand();
        assert!(eh.pick_demand().is_none());
        eh.note_missing(1, &[1, 3, 1], true);
        assert_eq!(eh.pick_demand().unwrap().0, 5);

        eh.note_missing(2, &[3, 3], false);
        assert_eq!(eh.pick_demand().unwrap().0, 11);
        assert!(eh.pick_demand().is_none());

        eh.note_missing(2, &[3], false);
        assert_eq!(eh.pick(), eh.pick_demand());

        // pick_hint skips protect_list and picks coldest in layer with most residents.
        assert_eq!(eh.pick_hint(5, &[0, 1]), Some(2));
        assert_eq!(eh.resident_per_layer(), vec![3, 1, 2]);
    }

    #[test]
    fn save_and_load_heat_profile_roundtrip() {
        let mut eh = ExpertHeat::new();
        eh.init(2, 4, HeatParams::default());
        eh.seed(&[1.0, 2.5, 0.0, 4.25, 0.5, 9.0, 3.0, 7.5]);

        let path = std::env::temp_dir().join(format!(
            "aff_heat_prof_{}_{}.bin",
            std::process::id(),
            eh.ticks()
        ));
        eh.save_heat_profile(&path).unwrap();
        let (nl, ne, vals) = load_heat_profile(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!((nl, ne), (2, 4));
        assert_eq!(vals, eh.snapshot());
    }

    #[test]
    fn massive_expert_table_is_sorted_and_matches_cpp() {
        assert!(is_v41_massive_expert(40, 384, 79));
        assert!(is_v41_massive_expert(40, 384, 39 * 384 + 382));
        assert!(is_v41_massive_expert(40, 384, 39 * 384 + 378));
        assert!(!is_v41_massive_expert(40, 384, 0));
        assert!(!is_v41_massive_expert(43, 256, 79));
    }

    #[test]
    fn set_tier_no_cooldown_updates_res_count_without_cooldown() {
        let mut eh = ExpertHeat::new();
        let p = HeatParams {
            decay: 1.0,
            hysteresis: 1.0,
            min_gain: 1.0,
            warmup_ticks: 0,
            max_block_credit: 0,
            cooldown_steps: 16,
        };
        eh.init(2, 4, p);
        eh.set_tier(0, ExpertTier::Vram);
        eh.set_tier(1, ExpertTier::Pool);
        eh.observe(0, &[1], Some(&[5]));
        assert_eq!(eh.resident_per_layer(), vec![1, 0]);

        // Bulk shrink/restore style tier updates must not trigger cooldown_until.
        eh.set_tier_no_cooldown(0, ExpertTier::Pool);
        assert_eq!(eh.resident_per_layer(), vec![0, 0]);
        eh.set_tier_no_cooldown(0, ExpertTier::Vram);
        assert_eq!(eh.resident_per_layer(), vec![1, 0]);

        // Expert 0 and 1 must still be immediately pickable (not gated by cooldown).
        assert_eq!(eh.pick(), Some((1, 0)));
    }
}
