//! Runtime CPU ISA detection and `AFF_CPU_ISA` / test override parity with `cpu_dispatch.cpp`.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::OnceLock;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuIsa {
    Scalar = 0,
    Avx1 = 1,
    Avx2 = 2,
    Avx512 = 3,
    Avx512Vbmi = 4,
}

impl CpuIsa {
    #[inline]
    pub const fn from_u8_clamped(v: u8) -> Self {
        match v {
            0 => Self::Scalar,
            1 => Self::Avx1,
            2 => Self::Avx2,
            3 => Self::Avx512,
            _ => Self::Avx512Vbmi,
        }
    }
}

#[inline]
pub const fn cpu_isa_name(isa: CpuIsa) -> &'static str {
    match isa {
        CpuIsa::Scalar => "scalar",
        CpuIsa::Avx1 => "avx1",
        CpuIsa::Avx2 => "avx2",
        CpuIsa::Avx512 => "avx512",
        CpuIsa::Avx512Vbmi => "avx512vbmi",
    }
}

fn detect_hw_max() -> CpuIsa {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if !std::arch::is_x86_feature_detected!("avx") {
            return CpuIsa::Scalar;
        }
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c");
        if !has_avx2 {
            return CpuIsa::Avx1;
        }
        let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl");
        if !has_avx512 {
            return CpuIsa::Avx2;
        }
        if std::arch::is_x86_feature_detected!("avx512vbmi") {
            CpuIsa::Avx512Vbmi
        } else {
            CpuIsa::Avx512
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    {
        CpuIsa::Scalar
    }
}

pub fn hw_max_cpu_isa() -> CpuIsa {
    static HW_MAX: OnceLock<CpuIsa> = OnceLock::new();
    *HW_MAX.get_or_init(detect_hw_max)
}

pub fn parse_cpu_isa_str(raw: &str, hw_max: CpuIsa) -> CpuIsa {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return hw_max;
    }
    let req = match lower.as_str() {
        "scalar" | "sse2" => CpuIsa::Scalar,
        "avx" | "avx1" => CpuIsa::Avx1,
        "avx2" => CpuIsa::Avx2,
        "avx512" | "avx-512" => CpuIsa::Avx512,
        "avx512vbmi" | "avx-512vbmi" => CpuIsa::Avx512Vbmi,
        _ => return hw_max,
    };
    if (req as u8) <= (hw_max as u8) {
        req
    } else {
        hw_max
    }
}

fn parse_isa_env(hw_max: CpuIsa) -> CpuIsa {
    match std::env::var("AFF_CPU_ISA") {
        Ok(val) if !val.is_empty() => parse_cpu_isa_str(&val, hw_max),
        _ => hw_max,
    }
}

static OVERRIDE: AtomicI32 = AtomicI32::new(-1);

pub fn active_cpu_isa() -> CpuIsa {
    let hw = hw_max_cpu_isa();
    let ov = OVERRIDE.load(Ordering::Relaxed);
    if ov >= 0 {
        let capped = (ov as u32).min(hw as u32) as u8;
        return CpuIsa::from_u8_clamped(capped);
    }
    static ENV_ISA: OnceLock<CpuIsa> = OnceLock::new();
    *ENV_ISA.get_or_init(|| parse_isa_env(hw))
}

pub fn set_cpu_isa_override(isa_or_neg1: i32) {
    if isa_or_neg1 < 0 {
        OVERRIDE.store(-1, Ordering::Relaxed);
        return;
    }
    let max_val = CpuIsa::Avx512Vbmi as i32;
    OVERRIDE.store(isa_or_neg1.min(max_val), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isa_override_and_parse_parity() {
        assert_eq!(parse_cpu_isa_str("sse2", CpuIsa::Avx512Vbmi), CpuIsa::Scalar);
        assert_eq!(parse_cpu_isa_str("AVX1", CpuIsa::Avx512Vbmi), CpuIsa::Avx1);
        assert_eq!(parse_cpu_isa_str("avx2", CpuIsa::Avx1), CpuIsa::Avx1);
        assert_eq!(parse_cpu_isa_str("avx-512", CpuIsa::Avx512Vbmi), CpuIsa::Avx512);
        assert_eq!(parse_cpu_isa_str("avx-512vbmi", CpuIsa::Avx512), CpuIsa::Avx512);
        assert_eq!(parse_cpu_isa_str("nonsense", CpuIsa::Avx2), CpuIsa::Avx2);

        let hw = hw_max_cpu_isa();
        let saved = active_cpu_isa();
        for tier in 0..=(hw as i32) {
            set_cpu_isa_override(tier);
            assert_eq!(active_cpu_isa() as i32, tier);
        }
        set_cpu_isa_override(99);
        assert_eq!(active_cpu_isa(), hw);
        set_cpu_isa_override(-1);
        assert_eq!(active_cpu_isa(), saved);
    }
}
