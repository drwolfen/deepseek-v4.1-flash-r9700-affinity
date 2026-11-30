//! Memory-mapped `.aff` container reader with O(1) expert addressing and page-cache control.

use crate::FormatError;
use aff_core::format::{
    AffHeader, AffLayerDesc, AffTensorEntry, AFF_FLAG_HAS_PROFILE, K_MAGIC, K_MAX_TENSOR_NAME,
    K_VERSION,
};
use memmap2::{Advice, Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::File;
use std::mem::{align_of, size_of};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::slice;

#[derive(Clone, Copy, Debug)]
pub struct MatrixView<'a> {
    pub data: &'a [u8],
    pub scales: Option<&'a [u8]>,
    pub rscales: Option<&'a [u8]>,
}

#[derive(Clone, Copy, Debug)]
pub struct ExpertView<'a> {
    pub gate: MatrixView<'a>,
    pub up: MatrixView<'a>,
    pub down: MatrixView<'a>,
    pub bytes: u64,
}

pub struct AffReader {
    file: File,
    mmap: Mmap,
    tensor_index: HashMap<String, usize>,
    prof_override: Option<Vec<f32>>,
}

#[inline]
fn in_bounds(total: usize, off: u64, size: u64) -> bool {
    let Ok(off_usize) = usize::try_from(off) else {
        return false;
    };
    let Ok(size_usize) = usize::try_from(size) else {
        return false;
    };
    off_usize <= total && size_usize <= total - off_usize
}

impl AffReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let meta_fs = file.metadata()?;
        let map_size = meta_fs.len() as usize;
        if map_size < size_of::<AffHeader>() {
            return Err(FormatError::Invalid(
                "file too small to contain a header".into(),
            ));
        }

        let mmap = unsafe { MmapOptions::new().map(&file)? };
        if mmap.len() != map_size {
            return Err(FormatError::Invalid("mmap length mismatch".into()));
        }

        let base = mmap.as_ptr();
        if !(base as usize).is_multiple_of(align_of::<AffHeader>()) {
            return Err(FormatError::Invalid("unaligned mmap base".into()));
        }

        // SAFETY: size >= sizeof(AffHeader) and aligned.
        let hdr = unsafe { &*(base as *const AffHeader) };

        if hdr.magic != K_MAGIC {
            return Err(FormatError::Invalid("bad magic — not a .aff file".into()));
        }
        if hdr.version != K_VERSION {
            return Err(FormatError::Invalid(format!(
                "unsupported .aff version {} (expected {})",
                hdr.version, K_VERSION
            )));
        }
        if hdr.file_size != map_size as u64 {
            return Err(FormatError::Invalid(format!(
                "truncated file: header says {} bytes, found {}",
                hdr.file_size, map_size
            )));
        }

        let layer_bytes = hdr
            .layer_count
            .checked_mul(size_of::<AffLayerDesc>() as u64)
            .ok_or_else(|| FormatError::Invalid("layer_count overflow".into()))?;
        let tensor_bytes = hdr
            .tensor_count
            .checked_mul(size_of::<AffTensorEntry>() as u64)
            .ok_or_else(|| FormatError::Invalid("tensor_count overflow".into()))?;

        if !in_bounds(map_size, hdr.meta_off, hdr.meta_size)
            || !in_bounds(map_size, hdr.layer_dir_off, layer_bytes)
            || !in_bounds(map_size, hdr.tensor_dir_off, tensor_bytes)
            || !in_bounds(map_size, hdr.tensor_data_off, hdr.tensor_data_size)
            || !in_bounds(map_size, hdr.expert_pool_off, hdr.expert_pool_size)
            || !in_bounds(map_size, hdr.profile_off, hdr.profile_size)
        {
            return Err(FormatError::Invalid(
                "corrupt header: a section lies outside the file".into(),
            ));
        }

        if !(hdr.layer_dir_off as usize).is_multiple_of(align_of::<AffLayerDesc>())
            || !(hdr.tensor_dir_off as usize).is_multiple_of(align_of::<AffTensorEntry>())
        {
            return Err(FormatError::Invalid(
                "corrupt header: unaligned directory offset".into(),
            ));
        }

        let layers = unsafe {
            slice::from_raw_parts(
                base.add(hdr.layer_dir_off as usize) as *const AffLayerDesc,
                hdr.layer_count as usize,
            )
        };

        for (i, l) in layers.iter().enumerate() {
            let span = (l.n_experts as u64)
                .checked_mul(l.stride)
                .and_then(|s| l.base_off.checked_add(s));
            if l.stride == 0 || span.is_none_or(|s| s > hdr.expert_pool_size) {
                return Err(FormatError::Invalid(format!(
                    "corrupt layer descriptor {i}"
                )));
            }
        }

        let tents = unsafe {
            slice::from_raw_parts(
                base.add(hdr.tensor_dir_off as usize) as *const AffTensorEntry,
                hdr.tensor_count as usize,
            )
        };
        let mut tensor_index = HashMap::with_capacity(tents.len());
        for (i, t) in tents.iter().enumerate() {
            let end = t
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(K_MAX_TENSOR_NAME);
            let name = std::str::from_utf8(&t.name[..end])
                .map_err(|_| FormatError::Invalid("non-UTF8 tensor name".into()))?;
            tensor_index.insert(name.to_owned(), i);
        }

        Ok(Self {
            file,
            mmap,
            tensor_index,
            prof_override: None,
        })
    }

    #[inline]
    pub fn header(&self) -> &AffHeader {
        unsafe { &*(self.mmap.as_ptr() as *const AffHeader) }
    }

    #[inline]
    pub fn meta_bytes(&self) -> &[u8] {
        let h = self.header();
        &self.mmap[h.meta_off as usize..(h.meta_off + h.meta_size) as usize]
    }

    #[inline]
    pub fn meta(&self) -> Result<&str, FormatError> {
        std::str::from_utf8(self.meta_bytes())
            .map_err(|_| FormatError::Invalid("non-UTF8 metadata JSON".into()))
    }

    #[inline]
    pub fn layer_count(&self) -> u64 {
        self.header().layer_count
    }

    #[inline]
    pub fn layers(&self) -> &[AffLayerDesc] {
        let h = self.header();
        unsafe {
            slice::from_raw_parts(
                self.mmap.as_ptr().add(h.layer_dir_off as usize) as *const AffLayerDesc,
                h.layer_count as usize,
            )
        }
    }

    #[inline]
    pub fn layer(&self, i: usize) -> &AffLayerDesc {
        &self.layers()[i]
    }

    #[inline]
    pub fn expert_file_offset(&self, layer: u32, expert: u32) -> u64 {
        let h = self.header();
        let l = &self.layers()[layer as usize];
        h.expert_pool_off + l.base_off + (expert as u64) * l.stride
    }

    #[inline]
    pub fn expert_ptr(&self, layer: u32, expert: u32) -> *const u8 {
        let off = self.expert_file_offset(layer, expert) as usize;
        unsafe { self.mmap.as_ptr().add(off) }
    }

    #[inline]
    pub fn expert_slice(&self, layer: u32, expert: u32) -> &[u8] {
        let l = &self.layers()[layer as usize];
        let off = self.expert_file_offset(layer, expert) as usize;
        &self.mmap[off..off + l.stride as usize]
    }

    pub fn expert(&self, layer: u32, expert: u32) -> ExpertView<'_> {
        let l = &self.layers()[layer as usize];
        let buf = self.expert_slice(layer, expert);
        let view = |m: &aff_core::format::AffMatrixDesc| -> MatrixView<'_> {
            MatrixView {
                data: if m.data_size > 0 {
                    &buf[m.data_off as usize..(m.data_off + m.data_size) as usize]
                } else {
                    &[]
                },
                scales: if m.scale_size > 0 {
                    Some(&buf[m.scale_off as usize..(m.scale_off + m.scale_size) as usize])
                } else {
                    None
                },
                rscales: if m.rscale_size > 0 {
                    Some(&buf[m.rscale_off as usize..(m.rscale_off + m.rscale_size) as usize])
                } else {
                    None
                },
            }
        };
        ExpertView {
            gate: view(&l.gate),
            up: view(&l.up),
            down: view(&l.down),
            bytes: l.stride,
        }
    }

    #[inline]
    pub fn tensor_count(&self) -> u64 {
        self.header().tensor_count
    }

    #[inline]
    pub fn tensors(&self) -> &[AffTensorEntry] {
        let h = self.header();
        unsafe {
            slice::from_raw_parts(
                self.mmap.as_ptr().add(h.tensor_dir_off as usize) as *const AffTensorEntry,
                h.tensor_count as usize,
            )
        }
    }

    #[inline]
    pub fn tensor_at(&self, i: usize) -> &AffTensorEntry {
        &self.tensors()[i]
    }

    #[inline]
    pub fn find_tensor(&self, name: &str) -> Option<&AffTensorEntry> {
        self.tensor_index.get(name).map(|&idx| &self.tensors()[idx])
    }

    #[inline]
    pub fn tensor_data(&self, e: &AffTensorEntry) -> &[u8] {
        let h = self.header();
        let start = (h.tensor_data_off + e.blob_off + e.desc.data_off) as usize;
        &self.mmap[start..start + e.desc.data_size as usize]
    }

    #[inline]
    pub fn tensor_scales(&self, e: &AffTensorEntry) -> Option<&[u8]> {
        if e.desc.scale_size == 0 {
            return None;
        }
        let h = self.header();
        let start = (h.tensor_data_off + e.blob_off + e.desc.scale_off) as usize;
        Some(&self.mmap[start..start + e.desc.scale_size as usize])
    }

    #[inline]
    pub fn tensor_rscales(&self, e: &AffTensorEntry) -> Option<&[u8]> {
        if e.desc.rscale_size == 0 {
            return None;
        }
        let h = self.header();
        let start = (h.tensor_data_off + e.blob_off + e.desc.rscale_off) as usize;
        Some(&self.mmap[start..start + e.desc.rscale_size as usize])
    }

    pub fn profile(&self) -> Option<&[f32]> {
        if let Some(ov) = self.prof_override.as_ref() {
            return Some(ov.as_slice());
        }
        let h = self.header();
        if (h.flags & AFF_FLAG_HAS_PROFILE) == 0 || h.profile_size == 0 {
            return None;
        }
        if !(h.profile_off as usize).is_multiple_of(align_of::<f32>())
            || !(h.profile_size as usize).is_multiple_of(size_of::<f32>())
        {
            return None;
        }
        Some(unsafe {
            slice::from_raw_parts(
                self.mmap.as_ptr().add(h.profile_off as usize) as *const f32,
                (h.profile_size as usize) / size_of::<f32>(),
            )
        })
    }

    pub fn set_profile_override(&mut self, p: &[f32]) -> Result<(), FormatError> {
        let h = self.header();
        let layers = self.layers();
        if layers.is_empty() || h.layer_count == 0 {
            return Err(FormatError::Invalid("container not open".into()));
        }
        let n_expert = layers[0].n_experts;
        let want = h.layer_count * (n_expert as u64);
        if p.len() as u64 != want {
            return Err(FormatError::Invalid(format!(
                "expert profile has {} entries, this container needs {} ({} layers x {} experts)",
                p.len(),
                want,
                h.layer_count,
                n_expert
            )));
        }
        self.prof_override = Some(p.to_vec());
        Ok(())
    }

    pub fn advise_expert(&self, layer: u32, expert: u32, want: bool) {
        let off = self.expert_file_offset(layer, expert);
        let stride = self.layers()[layer as usize].stride;
        let advice = if want {
            libc::POSIX_FADV_WILLNEED
        } else {
            libc::POSIX_FADV_DONTNEED
        };
        unsafe {
            let _ = libc::posix_fadvise(
                self.file.as_raw_fd(),
                off as libc::off_t,
                stride as libc::off_t,
                advice,
            );
        }
    }

    pub fn advise_pool(&self, advice: Advice) -> std::io::Result<()> {
        let h = self.header();
        if h.expert_pool_size == 0 {
            return Ok(());
        }
        self.mmap.advise_range(
            advice,
            h.expert_pool_off as usize,
            h.expert_pool_size as usize,
        )
    }

    /// Drops resident page tables (`MAP_FIXED` remap) and unmapped page cache (`POSIX_FADV_DONTNEED`).
    pub fn release_cache(&self) -> u64 {
        let len = self.mmap.len();
        if len == 0 {
            return 0;
        }
        let fd = self.file.as_raw_fd();
        unsafe {
            let m = libc::mmap(
                self.mmap.as_ptr() as *mut libc::c_void,
                len,
                libc::PROT_READ,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                0,
            );
            if m == libc::MAP_FAILED {
                eprintln!(
                    "page cache: could not remap {:.1} GiB to drop its page tables",
                    (len as f64) / 1_073_741_824.0
                );
            }
            let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        len as u64
    }

    #[inline]
    pub fn raw_fd(&self) -> std::os::unix::io::RawFd {
        self.file.as_raw_fd()
    }

    #[inline]
    pub fn expert_pool_size(&self) -> u64 {
        self.header().expert_pool_size
    }
}
