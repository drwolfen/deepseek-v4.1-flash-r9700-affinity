//! Dedicated sysfs GPU probe + `/proc` host memory probe, matching `sysprobe.cpp`.

use std::fs::File;
use std::io::Write as _;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct DeviceInfo {
    pub name: String,
    pub bus_id: String,
    pub arch: String,
    pub cus: i32,
    pub vram_total_gib: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceSample {
    pub present: bool,
    pub busy: f64,
    pub mem_busy: f64,
    pub vram_used_gib: f64,
    pub temp_c: f64,
    pub power_w: f64,
    pub sclk_mhz: f64,
    pub mclk_mhz: f64,
}

impl Default for DeviceSample {
    fn default() -> Self {
        Self {
            present: false,
            busy: -1.0,
            mem_busy: -1.0,
            vram_used_gib: -1.0,
            temp_c: -1.0,
            power_w: -1.0,
            sclk_mhz: -1.0,
            mclk_mhz: -1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HostSample {
    pub mem_total_gib: f64,
    pub mem_avail_gib: f64,
    pub rss_gib: f64,
    pub rss_peak_gib: f64,
}

struct Node {
    file: Option<File>,
    scale: f64,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            file: None,
            scale: 1.0,
        }
    }
}

struct Dev {
    info: DeviceInfo,
    sysfs: String,
    busy: Node,
    mem_busy: Node,
    vram_used: Node,
    temp: Node,
    power: Node,
    sclk: Node,
    mclk: Node,
    s_busy: f64,
    s_mem: f64,
    s_vram: f64,
    s_temp: f64,
    s_power: f64,
    s_sclk: f64,
    s_mclk: f64,
    n_busy: u32,
    n_mem: u32,
    n_vram: u32,
    n_temp: u32,
    n_power: u32,
    n_sclk: u32,
    n_mclk: u32,
}

fn open_ro(path: &str) -> Option<File> {
    File::open(path).ok()
}

fn read_num(node: &Node) -> Option<f64> {
    let f = node.file.as_ref()?;
    let mut buf = [0u8; 64];
    let n = f.read_at(&mut buf, 0).ok()?;
    if n == 0 {
        return None;
    }
    let s = std::str::from_utf8(&buf[..n]).ok()?.trim();
    s.parse::<f64>().ok()
}

fn read_starred_mhz(node: &Node) -> Option<f64> {
    let f = node.file.as_ref()?;
    let mut buf = [0u8; 512];
    let n = f.read_at(&mut buf, 0).ok()?;
    if n == 0 {
        return None;
    }
    let text = std::str::from_utf8(&buf[..n]).ok()?;
    for line in text.lines() {
        if line.contains('*') {
            if let Some((_, rest)) = line.split_once(':') {
                let num_str = rest.split_whitespace().next().unwrap_or("");
                if let Ok(v) = num_str.parse::<f64>() {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn first_subdir(dir: &str, prefix: &str) -> Option<String> {
    let entries = std::fs::read_dir(dir).ok()?;
    for ent in entries.flatten() {
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if s.starts_with(prefix) {
            return Some(s.into_owned());
        }
    }
    None
}

pub struct Probe {
    dev: Vec<Dev>,
    host: HostSample,
    host_at: Option<Instant>,
}

impl Default for Probe {
    fn default() -> Self {
        Self::new()
    }
}

impl Probe {
    pub fn new() -> Self {
        Self {
            dev: Vec::new(),
            host: HostSample::default(),
            host_at: None,
        }
    }

    pub fn add_device(&mut self, info: DeviceInfo) {
        let base = format!("/sys/bus/pci/devices/{}", info.bus_id);
        let sysfs = if Path::new(&base).exists() {
            base
        } else {
            String::new()
        };

        let mut d = Dev {
            info,
            sysfs,
            busy: Node::default(),
            mem_busy: Node::default(),
            vram_used: Node::default(),
            temp: Node::default(),
            power: Node::default(),
            sclk: Node::default(),
            mclk: Node::default(),
            s_busy: 0.0,
            s_mem: 0.0,
            s_vram: 0.0,
            s_temp: 0.0,
            s_power: 0.0,
            s_sclk: 0.0,
            s_mclk: 0.0,
            n_busy: 0,
            n_mem: 0,
            n_vram: 0,
            n_temp: 0,
            n_power: 0,
            n_sclk: 0,
            n_mclk: 0,
        };

        if !d.sysfs.is_empty() {
            d.busy.file = open_ro(&format!("{}/gpu_busy_percent", d.sysfs));
            d.mem_busy.file = open_ro(&format!("{}/mem_busy_percent", d.sysfs));
            d.vram_used.file = open_ro(&format!("{}/mem_info_vram_used", d.sysfs));
            d.sclk.file = open_ro(&format!("{}/pp_dpm_sclk", d.sysfs));
            d.mclk.file = open_ro(&format!("{}/pp_dpm_mclk", d.sysfs));
            let hdir = format!("{}/hwmon", d.sysfs);
            if let Some(h) = first_subdir(&hdir, "hwmon") {
                let hp = format!("{hdir}/{h}");
                d.temp.file = open_ro(&format!("{hp}/temp1_input"));
                d.temp.scale = 1e-3;
                d.power.file = open_ro(&format!("{hp}/power1_average"));
                d.power.scale = 1e-6;
                if d.power.file.is_none() {
                    d.power.file = open_ro(&format!("{hp}/power1_input"));
                    d.power.scale = 1e-6;
                }
            }
        }
        self.dev.push(d);
    }

    pub fn devices(&self) -> usize {
        self.dev.len()
    }

    pub fn info(&self, i: usize) -> &DeviceInfo {
        &self.dev[i].info
    }

    pub fn tick(&mut self) {
        for d in &mut self.dev {
            if let Some(v) = read_num(&d.busy) {
                d.s_busy += v;
                d.n_busy += 1;
            }
            if let Some(v) = read_num(&d.mem_busy) {
                d.s_mem += v;
                d.n_mem += 1;
            }
            if let Some(v) = read_num(&d.vram_used) {
                d.s_vram += v / 1_073_741_824.0;
                d.n_vram += 1;
            }
            if let Some(v) = read_num(&d.temp) {
                d.s_temp += v * d.temp.scale;
                d.n_temp += 1;
            }
            if let Some(v) = read_num(&d.power) {
                d.s_power += v * d.power.scale;
                d.n_power += 1;
            }
            if let Some(v) = read_starred_mhz(&d.sclk) {
                d.s_sclk += v;
                d.n_sclk += 1;
            }
            if let Some(v) = read_starred_mhz(&d.mclk) {
                d.s_mclk += v;
                d.n_mclk += 1;
            }
        }
    }

    pub fn roll(&mut self, out: &mut Vec<DeviceSample>) {
        out.resize(self.dev.len(), DeviceSample::default());
        for (i, d) in self.dev.iter_mut().enumerate() {
            let avg = |sum: f64, n: u32| if n > 0 { sum / (n as f64) } else { -1.0 };
            out[i] = DeviceSample {
                present: !d.sysfs.is_empty(),
                busy: avg(d.s_busy, d.n_busy),
                mem_busy: avg(d.s_mem, d.n_mem),
                vram_used_gib: avg(d.s_vram, d.n_vram),
                temp_c: avg(d.s_temp, d.n_temp),
                power_w: avg(d.s_power, d.n_power),
                sclk_mhz: avg(d.s_sclk, d.n_sclk),
                mclk_mhz: avg(d.s_mclk, d.n_mclk),
            };
            d.s_busy = 0.0;
            d.s_mem = 0.0;
            d.s_vram = 0.0;
            d.s_temp = 0.0;
            d.s_power = 0.0;
            d.s_sclk = 0.0;
            d.s_mclk = 0.0;
            d.n_busy = 0;
            d.n_mem = 0;
            d.n_vram = 0;
            d.n_temp = 0;
            d.n_power = 0;
            d.n_sclk = 0;
            d.n_mclk = 0;
        }
    }

    pub fn host(&mut self) -> HostSample {
        let now = Instant::now();
        if let Some(prev) = self.host_at {
            if now.duration_since(prev) < Duration::from_millis(250) {
                return self.host;
            }
        }
        self.host_at = Some(now);

        let scan = |path: &str, k0: &str, k1: &str| -> (f64, f64) {
            let Ok(text) = std::fs::read_to_string(path) else {
                return (0.0, 0.0);
            };
            let mut v0 = 0.0;
            let mut v1 = 0.0;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix(k0) {
                    v0 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.0)
                        / 1_048_576.0;
                } else if let Some(rest) = line.strip_prefix(k1) {
                    v1 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.0)
                        / 1_048_576.0;
                }
            }
            (v0, v1)
        };

        let (tot, avail) = scan("/proc/meminfo", "MemTotal:", "MemAvailable:");
        let (rss, hwm) = scan("/proc/self/status", "VmRSS:", "VmHWM:");
        self.host = HostSample {
            mem_total_gib: tot,
            mem_avail_gib: avail,
            rss_gib: rss,
            rss_peak_gib: hwm,
        };
        self.host
    }
}

/// Dedicated background sysfs probe thread sampling `Probe` at 50 Hz (20 ms) and rolling
/// samples on request without touching HIP.
pub struct SysProbeThread {
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<Probe>>,
    handle: Option<JoinHandle<()>>,
}

impl SysProbeThread {
    pub fn start(devices: Vec<DeviceInfo>) -> Self {
        let mut probe = Probe::new();
        for d in devices {
            probe.add_device(d);
        }
        let state = Arc::new(Mutex::new(probe));
        let stop = Arc::new(AtomicBool::new(false));
        let state_bg = Arc::clone(&state);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("aff-sysprobe".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    if let Ok(mut p) = state_bg.lock() {
                        p.tick();
                    }
                    thread::sleep(Duration::from_millis(20));
                }
            })
            .ok();

        Self {
            stop,
            state,
            handle,
        }
    }

    pub fn snapshot(&self, out_devs: &mut Vec<DeviceSample>) -> HostSample {
        if let Ok(mut p) = self.state.lock() {
            p.roll(out_devs);
            p.host()
        } else {
            HostSample::default()
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for SysProbeThread {
    fn drop(&mut self) {
        self.stop();
        let _ = std::io::stdout().flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_probe_reads_proc() {
        let mut p = Probe::new();
        p.add_device(DeviceInfo {
            name: "test".into(),
            bus_id: "0000:ff:00.0".into(),
            arch: "gfx1201".into(),
            cus: 64,
            vram_total_gib: 32.0,
        });
        let mut samples = Vec::new();
        p.tick();
        p.roll(&mut samples);
        assert_eq!(samples.len(), 1);
        assert!(!samples[0].present);
        let h = p.host();
        assert!(h.mem_total_gib > 0.0);
    }
}
