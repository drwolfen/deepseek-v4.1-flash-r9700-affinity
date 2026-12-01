//! NUMA node-0 thread affinity (`sched_setaffinity`) and `SYS_mbind` (`MPOL_PREFERRED`) helpers.

use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

#[cfg(target_os = "linux")]
pub fn parse_cpulist(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let lo: usize = a.trim().parse().ok()?;
            let hi: usize = b.trim().parse().ok()?;
            if hi < lo {
                return None;
            }
            for cpu in lo..=hi {
                cpus.push(cpu);
            }
        } else {
            let cpu: usize = p.parse().ok()?;
            cpus.push(cpu);
        }
    }
    if cpus.is_empty() {
        None
    } else {
        Some(cpus)
    }
}

#[cfg(target_os = "linux")]
fn node0_mask() -> Option<&'static libc::cpu_set_t> {
    static MASK: OnceLock<Option<libc::cpu_set_t>> = OnceLock::new();
    MASK.get_or_init(|| {
        let text = fs::read_to_string("/sys/devices/system/node/node0/cpulist").ok()?;
        let cpus = parse_cpulist(&text)?;
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            let mut any = false;
            for cpu in cpus {
                if cpu < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(cpu, &mut set);
                    any = true;
                }
            }
            if any {
                Some(set)
            } else {
                None
            }
        }
    })
    .as_ref()
}

#[inline]
fn pin_numa0_enabled() -> bool {
    match std::env::var("AFF_PIN_NUMA0") {
        Ok(v) if !v.is_empty() => v != "0",
        _ => true,
    }
}

/// Pins the calling thread's CPU affinity to the intersection of its current allowed CPUs
/// and NUMA node 0. Mirrors `aff::pin_thread_numa0()` in `src/engine/threadpool.cpp`.
pub fn pin_thread_numa0() -> bool {
    #[cfg(target_os = "linux")]
    {
        if !pin_numa0_enabled() {
            return false;
        }
        let Some(node0) = node0_mask() else {
            return false;
        };
        unsafe {
            let mut cur: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut cur);
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut cur) != 0 {
                return false;
            }
            let mut target: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut target);
            for cpu in 0..(libc::CPU_SETSIZE as usize) {
                if libc::CPU_ISSET(cpu, &cur) && libc::CPU_ISSET(cpu, node0) {
                    libc::CPU_SET(cpu, &mut target);
                }
            }
            if libc::CPU_COUNT(&target) <= 0 {
                return false;
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &target) == 0
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Auto-detects the GPU's NUMA node via KFD topology / DRM sysfs, clamping `-1 -> 0`.
pub fn detect_gpu_numa_node() -> i32 {
    #[cfg(target_os = "linux")]
    {
        let kfd_nodes = Path::new("/sys/class/kfd/kfd/topology/nodes");
        if let Ok(entries) = fs::read_dir(kfd_nodes) {
            for ent in entries.flatten() {
                let prop = ent.path().join("properties");
                let Ok(text) = fs::read_to_string(&prop) else {
                    continue;
                };
                let mut simd = 0u64;
                let mut render_minor = -1i32;
                for line in text.lines() {
                    let mut it = line.split_whitespace();
                    let (Some(k), Some(v)) = (it.next(), it.next()) else {
                        continue;
                    };
                    if k == "simd_count" {
                        simd = v.parse().unwrap_or(0);
                    } else if k == "drm_render_minor" {
                        render_minor = v.parse().unwrap_or(-1);
                    }
                }
                if simd == 0 {
                    continue;
                }
                if render_minor > 0 {
                    let drm_path = format!("/sys/class/drm/renderD{render_minor}/device/numa_node");
                    if let Ok(ntext) = fs::read_to_string(drm_path) {
                        if let Ok(numa) = ntext.trim().parse::<i32>() {
                            return numa.max(0);
                        }
                    }
                }
            }
        }
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            for ent in entries.flatten() {
                let name = ent.file_name();
                let s = name.to_string_lossy();
                if !s.starts_with("card") || s.contains('-') {
                    continue;
                }
                let numa_path = ent.path().join("device/numa_node");
                if let Ok(ntext) = fs::read_to_string(numa_path) {
                    if let Ok(numa) = ntext.trim().parse::<i32>() {
                        return numa.max(0);
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Sets the calling thread's NUMA memory policy to `MPOL_PREFERRED` for `node`
/// without altering CPU affinity (`sched_setaffinity`).
pub fn set_thread_mempolicy_preferred(node: i32) -> Result<(), i32> {
    #[cfg(target_os = "linux")]
    {
        if !(0..63).contains(&node) {
            return Err(libc::EINVAL);
        }
        const MPOL_PREFERRED: libc::c_int = 1;
        let nodemask: libc::c_ulong = 1u64 << (node as u32);
        let rc = unsafe {
            libc::syscall(
                libc::SYS_set_mempolicy,
                MPOL_PREFERRED,
                &nodemask as *const libc::c_ulong,
                64usize,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(unsafe { *libc::__errno_location() })
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = node;
        Err(libc::ENOSYS)
    }
}

/// Applies `SYS_mbind(..., MPOL_PREFERRED, ...)` on `[ptr, ptr + len)` targeting `node`.
///
/// # Safety
/// `ptr` must point to a valid memory mapping covering at least `len` bytes.
pub unsafe fn mbind_preferred_node(ptr: *mut c_void, len: usize, node: i32) -> Result<(), i32> {
    #[cfg(target_os = "linux")]
    {
        if node < 0 || node >= 63 {
            return Err(libc::EINVAL);
        }
        const MPOL_PREFERRED: libc::c_int = 1;
        let nodemask: libc::c_ulong = 1u64 << (node as u32);
        let rc = libc::syscall(
            libc::SYS_mbind,
            ptr,
            len,
            MPOL_PREFERRED,
            &nodemask as *const libc::c_ulong,
            64usize,
            0u32,
        );
        if rc == 0 {
            Ok(())
        } else {
            Err(*libc::__errno_location())
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len, node);
        Err(libc::ENOSYS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpulist_ranges() {
        assert_eq!(parse_cpulist("0-3,8,10-11\n"), Some(vec![0, 1, 2, 3, 8, 10, 11]));
        assert_eq!(parse_cpulist(""), None);
        assert_eq!(parse_cpulist("5-2"), None);
    }

    #[test]
    fn mbind_anonymous_page_node0() {
        unsafe {
            let len = 4096usize;
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(ptr, libc::MAP_FAILED);
            // Ignore EPERM in restricted containers, but reject invalid node.
            assert_eq!(mbind_preferred_node(ptr, len, -1), Err(libc::EINVAL));
            let _ = mbind_preferred_node(ptr, len, 0);
            libc::munmap(ptr, len);
        }
    }

    #[test]
    fn set_thread_mempolicy_rejects_invalid_node() {
        assert_eq!(set_thread_mempolicy_preferred(-1), Err(libc::EINVAL));
        assert_eq!(set_thread_mempolicy_preferred(63), Err(libc::EINVAL));
    }
}
