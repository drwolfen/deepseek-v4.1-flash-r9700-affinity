//! Lock-free multithreaded `.aff` container writer using `AtomicBool` tracking and `libc::pwritev`.

use crate::FormatError;
use aff_core::format::{
    align_up, compute_expert_layout, quant_data_bytes, quant_info, quant_row_scale_bytes,
    quant_scale_bytes, AffHeader, AffLayerDesc, AffMatrixDesc, AffQuant, AffTensorEntry,
    ExpertGeometry, AFF_FLAG_HAS_PROFILE, AFF_FLAG_NONE, K_BLOCK_ALIGN, K_MAGIC, K_MAX_TENSOR_NAME,
    K_POOL_ALIGN, K_VERSION,
};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::mem::size_of;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

static ZERO_PAD: [u8; K_BLOCK_ALIGN as usize] = [0u8; K_BLOCK_ALIGN as usize];

#[derive(Clone, Debug)]
pub struct TensorDecl {
    pub name: String,
    pub rows: u64,
    pub cols: u64,
    pub quant: AffQuant,
}

#[derive(Clone, Copy, Debug)]
pub struct LayerDecl {
    pub n_experts: u32,
    pub geom: ExpertGeometry,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MatrixData<'a> {
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub rscales: &'a [u8],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertData<'a> {
    pub gate: MatrixData<'a>,
    pub up: MatrixData<'a>,
    pub down: MatrixData<'a>,
}

pub struct AffWriter {
    file: Option<File>,
    meta: String,
    hdr: AffHeader,
    layers: Vec<AffLayerDesc>,
    tensors: Vec<AffTensorEntry>,
    tensor_index: HashMap<String, usize>,
    expert_written: Vec<AtomicBool>,
    layer_expert_base: Vec<u64>,
    tensor_written: Vec<AtomicBool>,
    file_size: u64,
    finalized: bool,
}

unsafe fn as_bytes<T>(v: &T) -> &[u8] {
    slice::from_raw_parts((v as *const T) as *const u8, size_of::<T>())
}

unsafe fn slice_as_bytes<T>(s: &[T]) -> &[u8] {
    slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
}

fn pwrite_all(fd: i32, mut buf: &[u8], mut off: u64) -> Result<(), FormatError> {
    while !buf.is_empty() {
        let rc = unsafe {
            libc::pwrite(
                fd,
                buf.as_ptr() as *const libc::c_void,
                buf.len(),
                off as libc::off_t,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(FormatError::Io(err));
        }
        if rc == 0 {
            return Err(FormatError::Invalid("pwrite returned 0".into()));
        }
        let n = rc as usize;
        buf = &buf[n..];
        off += n as u64;
    }
    Ok(())
}

fn pwritev_all(
    fd: i32,
    iovecs: &mut [libc::iovec],
    mut off: u64,
) -> Result<(), FormatError> {
    let mut idx = 0usize;
    while idx < iovecs.len() {
        let rc = unsafe {
            libc::pwritev(
                fd,
                iovecs[idx..].as_ptr(),
                (iovecs.len() - idx) as libc::c_int,
                off as libc::off_t,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(FormatError::Io(err));
        }
        if rc == 0 {
            return Err(FormatError::Invalid("pwritev returned 0".into()));
        }
        let mut rem = rc as usize;
        off += rem as u64;
        while idx < iovecs.len() && rem >= iovecs[idx].iov_len {
            rem -= iovecs[idx].iov_len;
            idx += 1;
        }
        if idx < iovecs.len() && rem > 0 {
            iovecs[idx].iov_base = unsafe { (iovecs[idx].iov_base as *const u8).add(rem) } as *mut libc::c_void;
            iovecs[idx].iov_len -= rem;
        }
    }
    Ok(())
}

/// Appends alignment zero padding and a data slice into a fixed-capacity stack `iovec` list.
#[inline]
fn push_aligned_part(
    iovecs: &mut [libc::iovec; 24],
    count: &mut usize,
    cur_off: &mut u64,
    target_off: u64,
    bytes: &[u8],
) {
    if bytes.is_empty() {
        return;
    }
    let mut gap = target_off.saturating_sub(*cur_off) as usize;
    while gap > 0 {
        let chunk = gap.min(ZERO_PAD.len());
        iovecs[*count] = libc::iovec {
            iov_base: ZERO_PAD.as_ptr() as *mut libc::c_void,
            iov_len: chunk,
        };
        *count += 1;
        *cur_off += chunk as u64;
        gap -= chunk;
    }
    iovecs[*count] = libc::iovec {
        iov_base: bytes.as_ptr() as *mut libc::c_void,
        iov_len: bytes.len(),
    };
    *count += 1;
    *cur_off += bytes.len() as u64;
}

impl AffWriter {
    pub fn begin<P: AsRef<Path>>(
        path: P,
        meta_json: &str,
        layers_decl: &[LayerDecl],
        tensors_decl: &[TensorDecl],
    ) -> Result<Self, FormatError> {
        if layers_decl.is_empty() {
            return Err(FormatError::Invalid("no layers declared".into()));
        }

        let mut off = size_of::<AffHeader>() as u64;
        let meta_off = off;
        off = align_up(off + meta_json.len() as u64, 8);

        let tensor_dir_off = off;
        off += (tensors_decl.len() as u64) * (size_of::<AffTensorEntry>() as u64);

        let layer_dir_off = off;
        off += (layers_decl.len() as u64) * (size_of::<AffLayerDesc>() as u64);

        let total_experts: u64 = layers_decl.iter().map(|l| l.n_experts as u64).sum();
        let profile_off = off;
        let profile_size = total_experts * (size_of::<f32>() as u64);
        off = align_up(off + profile_size, K_BLOCK_ALIGN);

        let tensor_data_off = off;
        let mut tensors = vec![AffTensorEntry::default(); tensors_decl.len()];
        let mut tensor_index = HashMap::with_capacity(tensors_decl.len());
        let mut blob = 0u64;

        for (i, t) in tensors_decl.iter().enumerate() {
            if t.name.len() >= K_MAX_TENSOR_NAME {
                return Err(FormatError::Invalid(format!(
                    "tensor name too long: {}",
                    t.name
                )));
            }
            if quant_info(t.quant).is_none() {
                return Err(FormatError::Invalid(format!(
                    "unknown quant for tensor {}",
                    t.name
                )));
            }
            let e = &mut tensors[i];
            e.name[..t.name.len()].copy_from_slice(t.name.as_bytes());
            let n = t.rows * t.cols;
            let data_size = quant_data_bytes(t.quant, n);
            let scale_size = quant_scale_bytes(t.quant, n);
            let rscale_size = quant_row_scale_bytes(t.quant, t.rows);
            let data_off = 0u64;
            let scale_off = align_up(data_size, K_BLOCK_ALIGN);
            let rscale_off = align_up(scale_off + scale_size, K_BLOCK_ALIGN);
            e.desc = AffMatrixDesc {
                rows: t.rows,
                cols: t.cols,
                quant: t.quant as u32,
                _pad0: 0,
                data_off,
                data_size,
                scale_off,
                scale_size,
                rscale_off,
                rscale_size,
            };
            e.blob_off = blob;
            blob = align_up(blob + rscale_off + rscale_size, K_BLOCK_ALIGN);
            tensor_index.insert(t.name.clone(), i);
        }
        let tensor_data_size = blob;
        off += tensor_data_size;

        off = align_up(off, K_POOL_ALIGN);
        let expert_pool_off = off;

        let mut layers = vec![AffLayerDesc::default(); layers_decl.len()];
        let mut layer_expert_base = Vec::with_capacity(layers_decl.len());
        let mut pool = 0u64;
        let mut expert_slot = 0u64;
        for (i, l) in layers_decl.iter().enumerate() {
            if l.n_experts == 0 {
                return Err(FormatError::Invalid("layer with zero experts".into()));
            }
            let d = &mut layers[i];
            d.layer = i as u32;
            d.n_experts = l.n_experts;
            d.stride = compute_expert_layout(&l.geom, &mut d.gate, &mut d.up, &mut d.down);
            if d.stride == 0 {
                return Err(FormatError::Invalid(format!(
                    "bad expert geometry in layer {i}"
                )));
            }
            d.base_off = pool;
            pool += (l.n_experts as u64) * d.stride;
            layer_expert_base.push(expert_slot);
            expert_slot += l.n_experts as u64;
        }
        let expert_pool_size = pool;
        let file_size = expert_pool_off + expert_pool_size;

        let hdr = AffHeader {
            magic: K_MAGIC,
            version: K_VERSION,
            flags: AFF_FLAG_NONE,
            meta_off,
            meta_size: meta_json.len() as u64,
            tensor_dir_off,
            tensor_count: tensors.len() as u64,
            tensor_data_off,
            tensor_data_size,
            layer_dir_off,
            layer_count: layers.len() as u64,
            expert_pool_off,
            expert_pool_size,
            profile_off,
            profile_size,
            file_size,
            reserved: [0u8; 72],
        };

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.set_len(file_size)?;
        pwrite_all(file.as_raw_fd(), unsafe { as_bytes(&hdr) }, 0)?;

        let expert_written = (0..total_experts as usize)
            .map(|_| AtomicBool::new(false))
            .collect();
        let tensor_written = (0..tensors.len())
            .map(|_| AtomicBool::new(false))
            .collect();

        Ok(Self {
            file: Some(file),
            meta: meta_json.to_owned(),
            hdr,
            layers,
            tensors,
            tensor_index,
            expert_written,
            layer_expert_base,
            tensor_written,
            file_size,
            finalized: false,
        })
    }

    pub fn write_tensor(&self, name: &str, m: &MatrixData<'_>) -> Result<(), FormatError> {
        let fd = self
            .file
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("writer not open".into()))?
            .as_raw_fd();
        let &idx = self
            .tensor_index
            .get(name)
            .ok_or_else(|| FormatError::Invalid(format!("undeclared tensor: {name}")))?;
        let e = &self.tensors[idx];

        if m.data.len() as u64 != e.desc.data_size {
            return Err(FormatError::Invalid(format!(
                "tensor {name}: data size {} != declared {}",
                m.data.len(),
                e.desc.data_size
            )));
        }
        if m.scales.len() as u64 != e.desc.scale_size {
            return Err(FormatError::Invalid(format!(
                "tensor {name}: scale size {} != declared {}",
                m.scales.len(),
                e.desc.scale_size
            )));
        }
        if m.rscales.len() as u64 != e.desc.rscale_size {
            return Err(FormatError::Invalid(format!(
                "tensor {name}: row-scale size {} != declared {}",
                m.rscales.len(),
                e.desc.rscale_size
            )));
        }

        let base = self.hdr.tensor_data_off + e.blob_off;
        let mut iovecs = [libc::iovec {
            iov_base: std::ptr::null_mut(),
            iov_len: 0,
        }; 24];
        let mut count = 0usize;
        let mut cur_off = 0u64;
        push_aligned_part(&mut iovecs, &mut count, &mut cur_off, e.desc.data_off, m.data);
        push_aligned_part(
            &mut iovecs,
            &mut count,
            &mut cur_off,
            e.desc.scale_off,
            m.scales,
        );
        push_aligned_part(
            &mut iovecs,
            &mut count,
            &mut cur_off,
            e.desc.rscale_off,
            m.rscales,
        );
        if count > 0 {
            pwritev_all(fd, &mut iovecs[..count], base)?;
        }

        self.tensor_written[idx].store(true, Ordering::Release);
        Ok(())
    }

    /// Writes one expert via a single `pwritev` syscall.
    ///
    /// Safe to call concurrently from multiple threads for disjoint `(layer, expert)` pairs.
    pub fn write_expert(
        &self,
        layer: u32,
        expert: u32,
        d: &ExpertData<'_>,
    ) -> Result<(), FormatError> {
        let fd = self
            .file
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("writer not open".into()))?
            .as_raw_fd();
        let l = self
            .layers
            .get(layer as usize)
            .ok_or_else(|| FormatError::Invalid("layer out of range".into()))?;
        if expert >= l.n_experts {
            return Err(FormatError::Invalid("expert out of range".into()));
        }

        let parts = [
            ("gate data", l.gate.data_off, l.gate.data_size, d.gate.data),
            ("up data", l.up.data_off, l.up.data_size, d.up.data),
            ("down data", l.down.data_off, l.down.data_size, d.down.data),
            (
                "gate scale",
                l.gate.scale_off,
                l.gate.scale_size,
                d.gate.scales,
            ),
            ("up scale", l.up.scale_off, l.up.scale_size, d.up.scales),
            (
                "down scale",
                l.down.scale_off,
                l.down.scale_size,
                d.down.scales,
            ),
            (
                "gate rscale",
                l.gate.rscale_off,
                l.gate.rscale_size,
                d.gate.rscales,
            ),
            (
                "up rscale",
                l.up.rscale_off,
                l.up.rscale_size,
                d.up.rscales,
            ),
            (
                "down rscale",
                l.down.rscale_off,
                l.down.rscale_size,
                d.down.rscales,
            ),
        ];

        let mut iovecs = [libc::iovec {
            iov_base: std::ptr::null_mut(),
            iov_len: 0,
        }; 24];
        let mut count = 0usize;
        let mut cur_off = 0u64;

        for (what, off, want, bytes) in parts {
            if want == 0 {
                continue;
            }
            if bytes.len() as u64 != want {
                return Err(FormatError::Invalid(format!(
                    "{what}: size {} != expected {want}",
                    bytes.len()
                )));
            }
            push_aligned_part(&mut iovecs, &mut count, &mut cur_off, off, bytes);
        }

        let base = self.hdr.expert_pool_off + l.base_off + (expert as u64) * l.stride;
        if count > 0 {
            pwritev_all(fd, &mut iovecs[..count], base)?;
        }

        let slot = self.layer_expert_base[layer as usize] as usize + expert as usize;
        self.expert_written[slot].store(true, Ordering::Release);
        Ok(())
    }

    pub fn write_profile(&mut self, popularity: &[f32]) -> Result<(), FormatError> {
        let fd = self
            .file
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("writer not open".into()))?
            .as_raw_fd();
        if std::mem::size_of_val(popularity) as u64 != self.hdr.profile_size {
            return Err(FormatError::Invalid(format!(
                "profile size mismatch: expected {} entries",
                self.hdr.profile_size / (size_of::<f32>() as u64)
            )));
        }
        pwrite_all(fd, unsafe { slice_as_bytes(popularity) }, self.hdr.profile_off)?;
        self.hdr.flags |= AFF_FLAG_HAS_PROFILE;
        Ok(())
    }

    pub fn finalize(&mut self) -> Result<(), FormatError> {
        if self.finalized {
            return Ok(());
        }
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| FormatError::Invalid("writer not open".into()))?;
        let fd = file.as_raw_fd();

        if !self.tensors.is_empty() {
            pwrite_all(
                fd,
                unsafe { slice_as_bytes(&self.tensors) },
                self.hdr.tensor_dir_off,
            )?;
        }
        pwrite_all(
            fd,
            unsafe { slice_as_bytes(&self.layers) },
            self.hdr.layer_dir_off,
        )?;
        if !self.meta.is_empty() {
            pwrite_all(fd, self.meta.as_bytes(), self.hdr.meta_off)?;
        }
        pwrite_all(fd, unsafe { as_bytes(&self.hdr) }, 0)?;
        file.sync_all()?;
        self.file = None;
        self.finalized = true;
        Ok(())
    }

    #[inline]
    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    pub fn missing_experts(&self) -> u64 {
        self.expert_written
            .iter()
            .filter(|b| !b.load(Ordering::Acquire))
            .count() as u64
    }

    pub fn missing_tensors(&self) -> u64 {
        self.tensor_written
            .iter()
            .filter(|b| !b.load(Ordering::Acquire))
            .count() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AffReader;
    use std::sync::Arc;

    #[test]
    fn roundtrip_concurrent_write_and_mmap_read() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("aff_fmt_test_{}.aff", std::process::id()));
        let geom = ExpertGeometry {
            hidden: 256,
            intermediate: 256,
            gate_q: AffQuant::Q2P875Q4,
            up_q: AffQuant::Q2P875Q4,
            down_q: AffQuant::Q2P875Q4,
        };
        let layers = vec![
            LayerDecl { n_experts: 4, geom },
            LayerDecl { n_experts: 4, geom },
        ];
        let tensors = vec![TensorDecl {
            name: "model.embed_tokens.weight".into(),
            rows: 4,
            cols: 64,
            quant: AffQuant::Bf16,
        }];
        let meta = r#"{"num_hidden_layers":2,"hidden_size":256}"#;

        let writer = AffWriter::begin(&path, meta, &layers, &tensors).unwrap();
        assert_eq!(writer.missing_experts(), 8);

        let embed_bytes = vec![0xABu8; 4 * 64 * 2];
        writer
            .write_tensor(
                "model.embed_tokens.weight",
                &MatrixData {
                    data: &embed_bytes,
                    scales: &[],
                    rscales: &[],
                },
            )
            .unwrap();
        assert_eq!(writer.missing_tensors(), 0);

        let mut gate_d = AffMatrixDesc::default();
        let mut up_d = AffMatrixDesc::default();
        let mut down_d = AffMatrixDesc::default();
        compute_expert_layout(&geom, &mut gate_d, &mut up_d, &mut down_d);

        let writer = Arc::new(writer);
        std::thread::scope(|s| {
            for l in 0..2u32 {
                let w = Arc::clone(&writer);
                s.spawn(move || {
                    for e in 0..4u32 {
                        let fill = ((l * 16 + e) as u8).wrapping_add(1);
                        let g_data = vec![fill; gate_d.data_size as usize];
                        let g_sc = vec![fill ^ 1; gate_d.scale_size as usize];
                        let g_rs = vec![fill ^ 2; gate_d.rscale_size as usize];
                        let u_data = vec![fill ^ 3; up_d.data_size as usize];
                        let u_sc = vec![fill ^ 4; up_d.scale_size as usize];
                        let u_rs = vec![fill ^ 5; up_d.rscale_size as usize];
                        let d_data = vec![fill ^ 6; down_d.data_size as usize];
                        let d_sc = vec![fill ^ 7; down_d.scale_size as usize];
                        let d_rs = vec![fill ^ 8; down_d.rscale_size as usize];

                        w.write_expert(
                            l,
                            e,
                            &ExpertData {
                                gate: MatrixData {
                                    data: &g_data,
                                    scales: &g_sc,
                                    rscales: &g_rs,
                                },
                                up: MatrixData {
                                    data: &u_data,
                                    scales: &u_sc,
                                    rscales: &u_rs,
                                },
                                down: MatrixData {
                                    data: &d_data,
                                    scales: &d_sc,
                                    rscales: &d_rs,
                                },
                            },
                        )
                        .unwrap();
                    }
                });
            }
        });

        let mut writer = Arc::try_unwrap(writer).ok().unwrap();
        assert_eq!(writer.missing_experts(), 0);
        let prof = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        writer.write_profile(&prof).unwrap();
        writer.finalize().unwrap();

        let mut reader = AffReader::open(&path).unwrap();
        assert_eq!(reader.meta().unwrap(), meta);
        assert_eq!(reader.layer_count(), 2);
        assert_eq!(reader.tensor_count(), 1);
        let t = reader.find_tensor("model.embed_tokens.weight").unwrap();
        assert_eq!(reader.tensor_data(t), embed_bytes.as_slice());

        let ev = reader.expert(1, 3);
        let fill = ((1 * 16 + 3) as u8).wrapping_add(1);
        assert_eq!(ev.gate.data[0], fill);
        assert_eq!(ev.gate.scales.unwrap()[0], fill ^ 1);
        assert_eq!(ev.down.rscales.unwrap()[0], fill ^ 8);

        assert_eq!(reader.profile().unwrap(), prof.as_slice());
        reader
            .set_profile_override(&[1.0; 8])
            .unwrap();
        assert_eq!(reader.profile().unwrap(), &[1.0; 8]);

        reader.advise_expert(0, 0, true);
        assert!(reader.release_cache() > 0);
        let _ = std::fs::remove_file(&path);
    }
}
