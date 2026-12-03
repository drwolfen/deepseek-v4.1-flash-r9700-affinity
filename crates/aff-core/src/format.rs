//! On-disk `.aff` container format geometry, descriptors, and layout helpers.
//!
//! Mirrors `src/format/aff_format.h` and `src/format/aff_format.cpp` byte-for-byte.

use std::mem::{align_of, size_of};

pub const K_MAGIC: [u8; 8] = *b"AFFINITY";
pub const K_VERSION: u32 = 1;

pub const K_POOL_ALIGN: u64 = 2u64 << 20; // 2 MiB — huge-page mappable
pub const K_EXPERT_ALIGN: u64 = 4096; // 4 KiB page
pub const K_BLOCK_ALIGN: u64 = 256; // gfx1201 cacheline (measured)

pub const K_MAX_TENSOR_NAME: usize = 128;

pub const AFF_FLAG_NONE: u32 = 0;
pub const AFF_FLAG_HAS_PROFILE: u32 = 1u32 << 0;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AffQuant {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Fp8E4M3 = 3,
    Q8_0 = 4,
    Iq2Kl = 16,
    Iq3Ks = 17,
    Iq4Ks = 18,
    Iq5Ks = 19,
    Q2P875 = 32,
    Q2P875Q4 = 33,
    MxFp4 = 34,
}

impl AffQuant {
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Bf16),
            3 => Some(Self::Fp8E4M3),
            4 => Some(Self::Q8_0),
            16 => Some(Self::Iq2Kl),
            17 => Some(Self::Iq3Ks),
            18 => Some(Self::Iq4Ks),
            19 => Some(Self::Iq5Ks),
            32 => Some(Self::Q2P875),
            33 => Some(Self::Q2P875Q4),
            34 => Some(Self::MxFp4),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffQuantInfo {
    pub id: AffQuant,
    pub name: &'static str,
    pub block: u32,
    pub data_bytes: u32,
    pub scale_bytes: u32,
    pub row_scale_bytes: u32,
}

pub const K_QUANT_TABLE: &[AffQuantInfo] = &[
    AffQuantInfo { id: AffQuant::F32,      name: "f32",      block: 1,     data_bytes: 4,     scale_bytes: 0,  row_scale_bytes: 0 },
    AffQuantInfo { id: AffQuant::F16,      name: "f16",      block: 1,     data_bytes: 2,     scale_bytes: 0,  row_scale_bytes: 0 },
    AffQuantInfo { id: AffQuant::Bf16,     name: "bf16",     block: 1,     data_bytes: 2,     scale_bytes: 0,  row_scale_bytes: 0 },
    AffQuantInfo { id: AffQuant::Fp8E4M3,  name: "fp8_e4m3", block: 16384, data_bytes: 16384, scale_bytes: 1,  row_scale_bytes: 0 },
    AffQuantInfo { id: AffQuant::Q8_0,     name: "q8_0",     block: 32,    data_bytes: 32,    scale_bytes: 2,  row_scale_bytes: 0 },
    AffQuantInfo { id: AffQuant::Iq2Kl,    name: "iq2_kl",   block: 256,   data_bytes: 80,    scale_bytes: 6,  row_scale_bytes: 2 },
    AffQuantInfo { id: AffQuant::Iq3Ks,    name: "iq3_ks",   block: 256,   data_bytes: 96,    scale_bytes: 6,  row_scale_bytes: 2 },
    AffQuantInfo { id: AffQuant::Iq4Ks,    name: "iq4_ks",   block: 256,   data_bytes: 128,   scale_bytes: 8,  row_scale_bytes: 4 },
    AffQuantInfo { id: AffQuant::Iq5Ks,    name: "iq5_ks",   block: 256,   data_bytes: 160,   scale_bytes: 8,  row_scale_bytes: 4 },
    AffQuantInfo { id: AffQuant::Q2P875,   name: "q2p875",   block: 256,   data_bytes: 80,    scale_bytes: 12, row_scale_bytes: 2 },
    AffQuantInfo { id: AffQuant::Q2P875Q4, name: "q2p875q4", block: 256,   data_bytes: 80,    scale_bytes: 12, row_scale_bytes: 2 },
    AffQuantInfo { id: AffQuant::MxFp4,    name: "mxfp4",    block: 32,    data_bytes: 16,    scale_bytes: 1,  row_scale_bytes: 0 },
];

#[allow(non_upper_case_globals)]
pub const kQuantTable: &[AffQuantInfo] = K_QUANT_TABLE;

#[inline]
pub const fn quant_info(q: AffQuant) -> Option<&'static AffQuantInfo> {
    let mut i = 0;
    while i < K_QUANT_TABLE.len() {
        if K_QUANT_TABLE[i].id as u32 == q as u32 {
            return Some(&K_QUANT_TABLE[i]);
        }
        i += 1;
    }
    None
}

#[inline]
pub const fn quant_info_u32(q: u32) -> Option<&'static AffQuantInfo> {
    match AffQuant::from_u32(q) {
        Some(q) => quant_info(q),
        None => None,
    }
}

#[inline]
pub const fn quant_name(q: AffQuant) -> &'static str {
    match quant_info(q) {
        Some(info) => info.name,
        None => "unknown",
    }
}

#[inline]
pub const fn quant_data_bytes(q: AffQuant, n: u64) -> u64 {
    match quant_info(q) {
        Some(i) => n.div_ceil(i.block as u64) * (i.data_bytes as u64),
        None => 0,
    }
}

#[inline]
pub const fn quant_scale_bytes(q: AffQuant, n: u64) -> u64 {
    match quant_info(q) {
        Some(i) if i.scale_bytes > 0 => n.div_ceil(i.block as u64) * (i.scale_bytes as u64),
        _ => 0,
    }
}

#[inline]
pub const fn quant_row_scale_bytes(q: AffQuant, rows: u64) -> u64 {
    match quant_info(q) {
        Some(i) if i.row_scale_bytes > 0 => rows * (i.row_scale_bytes as u64),
        _ => 0,
    }
}

#[inline]
pub fn quant_bpw(q: AffQuant, rows: u64, cols: u64) -> f64 {
    let n = rows.saturating_mul(cols);
    if n == 0 {
        return 0.0;
    }
    let bytes = quant_data_bytes(q, n) + quant_scale_bytes(q, n) + quant_row_scale_bytes(q, rows);
    (bytes as f64) * 8.0 / (n as f64)
}

#[inline]
pub const fn align_up(v: u64, a: u64) -> u64 {
    if a == 0 {
        return v;
    }
    v.div_ceil(a) * a
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AffMatrixDesc {
    pub rows: u64,
    pub cols: u64,
    pub quant: u32,
    pub _pad0: u32,
    pub data_off: u64,
    pub data_size: u64,
    pub scale_off: u64,
    pub scale_size: u64,
    pub rscale_off: u64,
    pub rscale_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AffLayerDesc {
    pub layer: u32,
    pub n_experts: u32,
    pub base_off: u64,
    pub stride: u64,
    pub gate: AffMatrixDesc,
    pub up: AffMatrixDesc,
    pub down: AffMatrixDesc,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffTensorEntry {
    pub name: [u8; K_MAX_TENSOR_NAME],
    pub desc: AffMatrixDesc,
    pub blob_off: u64,
}

impl Default for AffTensorEntry {
    fn default() -> Self {
        Self {
            name: [0u8; K_MAX_TENSOR_NAME],
            desc: AffMatrixDesc::default(),
            blob_off: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,

    pub meta_off: u64,
    pub meta_size: u64,

    pub tensor_dir_off: u64,
    pub tensor_count: u64,
    pub tensor_data_off: u64,
    pub tensor_data_size: u64,

    pub layer_dir_off: u64,
    pub layer_count: u64,

    pub expert_pool_off: u64,
    pub expert_pool_size: u64,

    pub profile_off: u64,
    pub profile_size: u64,

    pub file_size: u64,

    pub reserved: [u8; 72],
}

impl Default for AffHeader {
    fn default() -> Self {
        Self {
            magic: [0u8; 8],
            version: 0,
            flags: 0,
            meta_off: 0,
            meta_size: 0,
            tensor_dir_off: 0,
            tensor_count: 0,
            tensor_data_off: 0,
            tensor_data_size: 0,
            layer_dir_off: 0,
            layer_count: 0,
            expert_pool_off: 0,
            expert_pool_size: 0,
            profile_off: 0,
            profile_size: 0,
            file_size: 0,
            reserved: [0u8; 72],
        }
    }
}

const _: () = assert!(size_of::<AffMatrixDesc>() == 72);
const _: () = assert!(size_of::<AffLayerDesc>() == 240);
const _: () = assert!(size_of::<AffTensorEntry>() == 208);
const _: () = assert!(size_of::<AffHeader>() == 192);
const _: () = assert!(align_of::<AffHeader>() == 8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGeometry {
    pub hidden: u64,
    pub intermediate: u64,
    pub gate_q: AffQuant,
    pub up_q: AffQuant,
    pub down_q: AffQuant,
}

pub fn compute_expert_layout(
    g: &ExpertGeometry,
    gate: &mut AffMatrixDesc,
    up: &mut AffMatrixDesc,
    down: &mut AffMatrixDesc,
) -> u64 {
    let lay = |m: &mut AffMatrixDesc, rows: u64, cols: u64, q: AffQuant| {
        *m = AffMatrixDesc {
            rows,
            cols,
            quant: q as u32,
            _pad0: 0,
            data_off: 0,
            data_size: quant_data_bytes(q, rows * cols),
            scale_off: 0,
            scale_size: quant_scale_bytes(q, rows * cols),
            rscale_off: 0,
            rscale_size: quant_row_scale_bytes(q, rows),
        };
    };

    lay(gate, g.intermediate, g.hidden, g.gate_q);
    lay(up, g.intermediate, g.hidden, g.up_q);
    lay(down, g.hidden, g.intermediate, g.down_q);

    let mut off = 0u64;
    let mut place = |dst_off: &mut u64, size: u64| {
        *dst_off = off;
        off = align_up(off + size, K_BLOCK_ALIGN);
    };

    place(&mut gate.data_off, gate.data_size);
    place(&mut up.data_off, up.data_size);
    place(&mut down.data_off, down.data_size);

    place(&mut gate.scale_off, gate.scale_size);
    place(&mut up.scale_off, up.scale_size);
    place(&mut down.scale_off, down.scale_size);

    place(&mut gate.rscale_off, gate.rscale_size);
    place(&mut up.rscale_off, up.rscale_size);
    place(&mut down.rscale_off, down.rscale_size);

    align_up(off, K_EXPERT_ALIGN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_table_bpw_matches_cpp() {
        assert_eq!(quant_name(AffQuant::Q2P875), "q2p875");
        assert_eq!(quant_name(AffQuant::Q2P875Q4), "q2p875q4");
        assert_eq!(quant_data_bytes(AffQuant::Q2P875, 256), 80);
        assert_eq!(quant_scale_bytes(AffQuant::Q2P875, 256), 12);
        assert_eq!(quant_row_scale_bytes(AffQuant::Q2P875, 16), 32);

        // (80 + 12) * 8 / 256 = 2.875 bpw + 2 bytes/row across 2048 cols = 2.875 + 16/2048
        let bpw = quant_bpw(AffQuant::Q2P875, 64, 2048);
        assert!((bpw - (2.875 + 16.0 / 2048.0)).abs() < 1e-12);
        assert_eq!(quant_bpw(AffQuant::F16, 0, 128), 0.0);
    }

    #[test]
    fn expert_layout_matches_cpp_alignment() {
        let g = ExpertGeometry {
            hidden: 4096,
            intermediate: 2048,
            gate_q: AffQuant::Q2P875Q4,
            up_q: AffQuant::Q2P875Q4,
            down_q: AffQuant::Q2P875Q4,
        };
        let mut gate = AffMatrixDesc::default();
        let mut up = AffMatrixDesc::default();
        let mut down = AffMatrixDesc::default();
        let stride = compute_expert_layout(&g, &mut gate, &mut up, &mut down);
        assert_eq!(stride % K_EXPERT_ALIGN, 0);
        assert_eq!(gate.data_off, 0);
        assert_eq!(up.data_off % K_BLOCK_ALIGN, 0);
        assert_eq!(down.data_off % K_BLOCK_ALIGN, 0);
        assert_eq!(gate.scale_off % K_BLOCK_ALIGN, 0);
        assert_eq!(down.rscale_off % K_BLOCK_ALIGN, 0);
        assert!(down.rscale_off + down.rscale_size <= stride);
    }

    #[test]
    fn mxfp4_quant_table_and_bpw() {
        assert_eq!(AffQuant::from_u32(34), Some(AffQuant::MxFp4));
        assert_eq!(quant_name(AffQuant::MxFp4), "mxfp4");
        assert_eq!(quant_data_bytes(AffQuant::MxFp4, 32), 16);
        assert_eq!(quant_scale_bytes(AffQuant::MxFp4, 32), 1);
        assert_eq!(quant_row_scale_bytes(AffQuant::MxFp4, 16), 0);

        // (16 + 1) * 8 / 32 = 4.25 bpw exactly, zero row scales.
        let bpw = quant_bpw(AffQuant::MxFp4, 64, 2048);
        assert!((bpw - 4.25).abs() < 1e-12);
    }

    #[test]
    fn mxfp4_and_mixed_expert_layout() {
        let mxfp4 = ExpertGeometry {
            hidden: 4096,
            intermediate: 2048,
            gate_q: AffQuant::MxFp4,
            up_q: AffQuant::MxFp4,
            down_q: AffQuant::MxFp4,
        };
        let mut gate = AffMatrixDesc::default();
        let mut up = AffMatrixDesc::default();
        let mut down = AffMatrixDesc::default();
        let stride = compute_expert_layout(&mxfp4, &mut gate, &mut up, &mut down);
        assert_eq!(stride % K_EXPERT_ALIGN, 0);
        assert_eq!(gate.data_size, 2048 * 4096 / 2);
        assert_eq!(gate.scale_size, 2048 * 4096 / 32);
        assert_eq!(gate.rscale_size, 0);
        assert_eq!(up.rscale_size, 0);
        assert_eq!(down.data_size, 4096 * 2048 / 2);
        assert_eq!(down.scale_size, 4096 * 2048 / 32);
        assert_eq!(down.rscale_size, 0);
        assert!(down.scale_off + down.scale_size <= stride);

        let mixed = ExpertGeometry {
            hidden: 4096,
            intermediate: 2048,
            gate_q: AffQuant::Q2P875Q4,
            up_q: AffQuant::Q2P875Q4,
            down_q: AffQuant::MxFp4,
        };
        let mixed_stride = compute_expert_layout(&mixed, &mut gate, &mut up, &mut down);
        assert_eq!(mixed_stride % K_EXPERT_ALIGN, 0);
        assert_eq!(gate.quant, AffQuant::Q2P875Q4 as u32);
        assert!(gate.rscale_size > 0);
        assert_eq!(down.quant, AffQuant::MxFp4 as u32);
        assert_eq!(down.rscale_size, 0);
        assert!(up.rscale_off + up.rscale_size <= mixed_stride);
    }
}
