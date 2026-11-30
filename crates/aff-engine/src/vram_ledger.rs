//! Per-card VRAM phase accounting (`VramLedger`) matching `tools/affinity.cpp`.

use aff_gpu::{vram_sample, VramSample};

#[derive(Clone, Debug, Default)]
pub struct VramLedger {
    pub rows: Vec<(String, Vec<f64>)>,
    pub last: Vec<VramSample>,
    pub first: Vec<VramSample>,
}

impl VramLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin(&mut self) {
        let s = vram_sample().unwrap_or_default();
        self.first = s.clone();
        self.last = s;
    }

    pub fn mark(&mut self, label: &str) {
        let now = vram_sample().unwrap_or_default();
        if now.len() != self.last.len() {
            self.last = now;
            return;
        }
        let mut d = vec![0.0f64; now.len()];
        for i in 0..now.len() {
            d[i] = (now[i].used_gib - self.last[i].used_gib) * 1024.0;
        }
        if d.iter().any(|&v| v > 1.0 || v < -1.0) {
            self.rows.push((label.to_string(), d));
        }
        self.last = now;
    }

    pub fn report(&self) {
        let now = vram_sample().unwrap_or_default();
        if now.is_empty() {
            return;
        }
        let line = |label: &str, mib: &[f64]| {
            let mut s = format!("  {label:<30}");
            for &v in mib {
                s.push_str(&format!("{v:10.0}"));
            }
            aff_ui::log::out(&format!("{s}\n"));
        };
        aff_ui::log::out(
            "\nVRAM per card, MiB, measured by differencing the driver's free count per phase:\n",
        );
        let mut sum = vec![0.0f64; now.len()];
        for (lbl, vals) in &self.rows {
            line(lbl, vals);
            for i in 0..vals.len().min(sum.len()) {
                sum[i] += vals[i];
            }
        }
        let mut base = vec![0.0f64; now.len()];
        let mut gap = vec![0.0f64; now.len()];
        let mut used = vec![0.0f64; now.len()];
        let mut tot = vec![0.0f64; now.len()];
        for i in 0..now.len() {
            base[i] = self.first.get(i).map_or(0.0, |s| s.used_gib) * 1024.0;
            sum[i] += base[i];
            used[i] = now[i].used_gib * 1024.0;
            gap[i] = used[i] - sum[i];
            tot[i] = now[i].total_gib * 1024.0;
        }
        line("runtime, before any phase", &base);
        line("unattributed", &gap);
        line("= in use", &used);
        line("  card total", &tot);
    }
}
