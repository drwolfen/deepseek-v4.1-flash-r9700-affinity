use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(C)]
pub struct VramElasticDeviceStatus {
    pub device: i32,
    pub mapped_mib: u64,
    pub full_mib: u64,
    pub free_mib: u64,
    pub slots: u64,
    pub slots_full: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramElasticStatus {
    pub enabled: bool,
    pub reserve_mib: i64,
    pub device: i32,
    pub expert_slots: u64,
    pub expert_slots_full: u64,
    pub expert_cache_mib: u64,
    pub expert_cache_full_mib: u64,
    pub vram_free_mib: u64,
    pub vram_free_on_device_mib: u64,
    pub per_device: Vec<VramElasticDeviceStatus>,
    pub note: String,
}

impl Default for VramElasticStatus {
    fn default() -> Self {
        Self {
            enabled: false,
            reserve_mib: 0,
            device: -1,
            expert_slots: 0,
            expert_slots_full: 0,
            expert_cache_mib: 0,
            expert_cache_full_mib: 0,
            vram_free_mib: 0,
            vram_free_on_device_mib: 0,
            per_device: Vec::new(),
            note: String::new(),
        }
    }
}
