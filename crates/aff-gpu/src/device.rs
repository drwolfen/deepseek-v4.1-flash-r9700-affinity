//! HIP device enumeration, PCI bus ID, checked VRAM, and host-pinning utilities.

use crate::sys::{
    cbuf_to_string, global_api, AffGpuDeviceInfo, AffVramSample, GpuApi, AFF_GPU_MAX_DEVICES,
};
use crate::GpuError;
use std::ffi::{c_char, c_void};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HipDeviceInfo {
    pub index: i32,
    pub cus: i32,
    pub lds_per_block: i32,
    pub vram_total: u64,
    pub vram_free: u64,
    pub name: String,
    pub bus_id: String,
    pub arch: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VramSample {
    pub used_gib: f64,
    pub total_gib: f64,
}

impl HipDeviceInfo {
    pub fn query(dev: i32) -> Result<Self, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        Self::query_with(api, dev)
    }

    pub fn query_with(api: &GpuApi, dev: i32) -> Result<Self, GpuError> {
        let mut raw = AffGpuDeviceInfo::default();
        let mut err = [0 as c_char; 256];
        let ok = unsafe { (api.device_info)(dev, &mut raw, err.as_mut_ptr(), err.len()) };
        if !ok {
            return Err(GpuError::Api(cbuf_to_string(&err)));
        }
        Ok(Self {
            index: raw.index,
            cus: raw.cus,
            lds_per_block: raw.lds_per_block,
            vram_total: raw.vram_total,
            vram_free: raw.vram_free,
            name: cbuf_to_string(&raw.name),
            bus_id: cbuf_to_string(&raw.bus_id),
            arch: cbuf_to_string(&raw.arch),
        })
    }
}

pub fn gfx12_devices() -> Result<Vec<i32>, GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    Ok(gfx12_devices_with(api))
}

pub fn gfx12_devices_with(api: &GpuApi) -> Vec<i32> {
    let mut buf = [0i32; AFF_GPU_MAX_DEVICES];
    let n = unsafe { (api.gfx12_devices)(buf.as_mut_ptr(), buf.len()) };
    if n <= buf.len() {
        buf[..n].to_vec()
    } else {
        let mut big = vec![0i32; n];
        let got = unsafe { (api.gfx12_devices)(big.as_mut_ptr(), big.len()) };
        big.truncate(got);
        big
    }
}

pub fn free_vram_checked(dev: i32) -> Result<(u64, u64), GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    free_vram_checked_with(api, dev)
}

pub fn free_vram_checked_with(api: &GpuApi, dev: i32) -> Result<(u64, u64), GpuError> {
    let mut free = 0u64;
    let mut total = 0u64;
    let ok = unsafe { (api.free_vram_checked)(dev, &mut free, &mut total) };
    if ok {
        Ok((free, total))
    } else {
        Err(GpuError::Api(format!(
            "aff_gpu_free_vram_checked failed for dev {dev}"
        )))
    }
}

pub fn pci_bus_id(dev: i32) -> Result<String, GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    pci_bus_id_with(api, dev)
}

pub fn pci_bus_id_with(api: &GpuApi, dev: i32) -> Result<String, GpuError> {
    let mut buf = [0 as c_char; 32];
    let ok = unsafe { (api.pci_bus_id)(dev, buf.as_mut_ptr(), buf.len()) };
    if ok {
        Ok(cbuf_to_string(&buf))
    } else {
        Err(GpuError::Api(format!(
            "aff_gpu_pci_bus_id failed for dev {dev}"
        )))
    }
}

pub fn vram_sample() -> Result<Vec<VramSample>, GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    Ok(vram_sample_with(api))
}

pub fn vram_sample_with(api: &GpuApi) -> Vec<VramSample> {
    let mut buf = [AffVramSample::default(); AFF_GPU_MAX_DEVICES];
    let n = unsafe { (api.vram_sample)(buf.as_mut_ptr(), buf.len()) };
    let take = n.min(buf.len());
    buf[..take]
        .iter()
        .map(|s| VramSample {
            used_gib: s.used_gib,
            total_gib: s.total_gib,
        })
        .collect()
}

/// # Safety
/// `ptr` must point to a valid host allocation of at least `bytes` bytes.
pub unsafe fn pin_host(ptr: *mut c_void, bytes: usize) -> Result<bool, GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    Ok((api.pin_host)(ptr, bytes))
}

/// # Safety
/// `ptr` must have been previously pinned via `pin_host`.
pub unsafe fn unpin_host(ptr: *mut c_void) -> Result<(), GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    (api.unpin_host)(ptr);
    Ok(())
}
