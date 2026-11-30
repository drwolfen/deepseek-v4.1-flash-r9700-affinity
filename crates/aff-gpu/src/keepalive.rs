//! Rust timer-thread GPU dispatch keepalive backed by `aff_gpu_keepalive_ping`.
//!
//! Mirrors `src/gpu/keepalive.{h,hip}`: one sleeping thread per device wakes at `interval_us`
//! minus launch+sync round-trip time, skips when `keepalive_notify_active(dev)` observed real
//! GPU activity inside the interval, and invokes the 1-line `aff_gpu_keepalive_ping(dev)` C ABI.

use crate::sys::{global_api, AFF_GPU_MAX_DEVICES};
use crate::GpuError;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub type KeepalivePingFn = unsafe extern "C" fn(i32) -> bool;

static ACTIVE_COUNT: AtomicU32 = AtomicU32::new(0);
static LAST_ACTIVE_NS: [AtomicI64; AFF_GPU_MAX_DEVICES] = {
    const INIT: AtomicI64 = AtomicI64::new(0);
    [INIT; AFF_GPU_MAX_DEVICES]
};
static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn monotonic_ns() -> i64 {
    let base = EPOCH.get_or_init(Instant::now);
    base.elapsed().as_nanos().min(i64::MAX as u128) as i64
}

/// Records real dispatch activity on `dev` so the keepalive thread skips redundant pings.
pub fn keepalive_notify_active(dev: i32) {
    if ACTIVE_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    if dev < 0 || (dev as usize) >= AFF_GPU_MAX_DEVICES {
        return;
    }
    LAST_ACTIVE_NS[dev as usize].store(monotonic_ns(), Ordering::Relaxed);
}

pub struct GpuKeepalive {
    stop: Option<Arc<AtomicBool>>,
    threads: Vec<JoinHandle<()>>,
    running: bool,
}

impl Default for GpuKeepalive {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuKeepalive {
    pub fn new() -> Self {
        Self {
            stop: None,
            threads: Vec::new(),
            running: false,
        }
    }

    #[inline]
    pub fn running(&self) -> bool {
        self.running
    }

    /// Starts keepalive threads using the globally registered/linked `aff_gpu_keepalive_ping`.
    pub fn start(&mut self, devices: &[i32], interval_us: f64) -> Result<bool, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        Ok(self.start_with_ping(devices, interval_us, api.keepalive_ping))
    }

    /// Starts keepalive threads with an explicit `aff_gpu_keepalive_ping`-compatible callback.
    pub fn start_with_ping(
        &mut self,
        devices: &[i32],
        interval_us: f64,
        ping: KeepalivePingFn,
    ) -> bool {
        if self.running || devices.is_empty() {
            return false;
        }
        let _ = EPOCH.get_or_init(Instant::now);
        ACTIVE_COUNT.fetch_add(1, Ordering::Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        let interval_ns = if interval_us > 0.0 {
            (interval_us * 1000.0) as i64
        } else {
            0
        };

        let mut threads = Vec::with_capacity(devices.len());
        for &dev in devices {
            let stop_c = Arc::clone(&stop);
            threads.push(thread::spawn(move || {
                while !stop_c.load(Ordering::Relaxed) {
                    let t0 = Instant::now();
                    if interval_ns > 0 && dev >= 0 && (dev as usize) < AFF_GPU_MAX_DEVICES {
                        let now_ns = monotonic_ns();
                        let last_ns = LAST_ACTIVE_NS[dev as usize].load(Ordering::Relaxed);
                        if last_ns > 0 && now_ns > last_ns && (now_ns - last_ns) < interval_ns {
                            let rem_ns = (interval_ns - (now_ns - last_ns)) as u64;
                            thread::sleep(Duration::from_nanos(rem_ns));
                            continue;
                        }
                    }
                    let ok = unsafe { ping(dev) };
                    if !ok {
                        break;
                    }
                    let spent_us = t0.elapsed().as_secs_f64() * 1e6;
                    let rem_us = interval_us - spent_us;
                    if rem_us > 0.0 {
                        thread::sleep(Duration::from_nanos((rem_us * 1000.0) as u64));
                    }
                }
            }));
        }
        self.stop = Some(stop);
        self.threads = threads;
        self.running = true;
        true
    }

    pub fn stop(&mut self) {
        if !self.running {
            return;
        }
        if let Some(flag) = self.stop.take() {
            flag.store(true, Ordering::Relaxed);
        }
        for th in self.threads.drain(..) {
            let _ = th.join();
        }
        self.running = false;
        ACTIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Drop for GpuKeepalive {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static PING_COUNT_0: AtomicU64 = AtomicU64::new(0);
    static PING_COUNT_1: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn mock_ping(dev: i32) -> bool {
        match dev {
            0 => {
                PING_COUNT_0.fetch_add(1, Ordering::Relaxed);
                true
            }
            1 => {
                PING_COUNT_1.fetch_add(1, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    #[test]
    fn keepalive_pings_devices_and_stops_cleanly() {
        PING_COUNT_0.store(0, Ordering::Relaxed);
        PING_COUNT_1.store(0, Ordering::Relaxed);

        let mut ka = GpuKeepalive::new();
        assert!(!ka.running());
        assert!(!ka.start_with_ping(&[], 500.0, mock_ping));
        assert!(ka.start_with_ping(&[0, 1], 500.0, mock_ping));
        assert!(ka.running());

        // Notify device 1 active while letting both devices ping.
        keepalive_notify_active(1);
        thread::sleep(Duration::from_millis(15));
        ka.stop();
        assert!(!ka.running());

        assert!(PING_COUNT_0.load(Ordering::Relaxed) >= 1);
        assert!(PING_COUNT_1.load(Ordering::Relaxed) >= 1);
    }
}
