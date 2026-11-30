//! GGUF v3 importance-matrix reader and writer (`ImatrixFile`).

use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ImatrixError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("{0}")]
    Invalid(String),
}

// GGUF metadata value types
const GT_U8: u32 = 0;
const GT_I8: u32 = 1;
const GT_U16: u32 = 2;
const GT_I16: u32 = 3;
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_F32: u32 = 6;
const GT_BOOL: u32 = 7;
const GT_STR: u32 = 8;
const GT_ARR: u32 = 9;
const GT_U64: u32 = 10;
const GT_I64: u32 = 11;
const GT_F64: u32 = 12;

const GGML_TYPE_F32: u32 = 0;

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ImatrixError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ImatrixError::Invalid("offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(ImatrixError::Invalid("truncated GGUF".into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, ImatrixError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, ImatrixError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn str(&mut self) -> Result<String, ImatrixError> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn skip_value(&mut self, t: u32) -> Result<(), ImatrixError> {
        match t {
            GT_U8 | GT_I8 | GT_BOOL => {
                self.take(1)?;
            }
            GT_U16 | GT_I16 => {
                self.take(2)?;
            }
            GT_U32 | GT_I32 | GT_F32 => {
                self.take(4)?;
            }
            GT_U64 | GT_I64 | GT_F64 => {
                self.take(8)?;
            }
            GT_STR => {
                let _ = self.str()?;
            }
            GT_ARR => {
                let et = self.u32()?;
                let n = self.u64()?;
                for _ in 0..n {
                    self.skip_value(et)?;
                }
            }
            _ => return Err(ImatrixError::Invalid(format!("unknown GGUF value type {t}"))),
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ImatrixEntry {
    pub name: String,
    pub cols: u64,
    pub n_expert: u64,
    sum2_byte_off: Option<usize>,
    sum2_len: usize,
    counts_byte_off: Option<usize>,
    counts_len: usize,
}

impl ImatrixEntry {
    pub fn has_sum2(&self) -> bool {
        self.sum2_byte_off.is_some()
    }

    pub fn has_counts(&self) -> bool {
        self.counts_byte_off.is_some()
    }
}

/// Owned tensor descriptor for writing a GGUF imatrix file.
#[derive(Clone, Debug)]
pub struct ImatrixSaveEntry<'a> {
    pub name: &'a str,
    pub cols: u64,
    pub n_expert: u64,
    pub sum2: &'a [f32],
    pub counts: &'a [f32],
}

pub struct ImatrixFile {
    mmap: Mmap,
    dataset: String,
    chunk_count: u32,
    chunk_size: u32,
    entries: Vec<ImatrixEntry>,
    index: HashMap<String, usize>,
}

impl ImatrixFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, ImatrixError> {
        let file = File::open(path.as_ref())?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let map_size = mmap.len() as u64;
        let mut c = Cursor::new(&mmap);

        if c.take(4)? != b"GGUF" {
            return Err(ImatrixError::Invalid("not a GGUF file".into()));
        }
        let version = c.u32()?;
        let ntensor = c.u64()?;
        let nkv = c.u64()?;
        if version != 3 {
            return Err(ImatrixError::Invalid(format!(
                "unsupported GGUF version {version}"
            )));
        }

        let mut alignment = 32u32;
        let mut chunk_count = 0u32;
        let mut chunk_size = 0u32;
        let mut dataset = String::new();

        for _ in 0..nkv {
            let k = c.str()?;
            let t = c.u32()?;
            if k == "general.alignment" && t == GT_U32 {
                alignment = c.u32()?.max(1);
            } else if k == "imatrix.chunk_count" && t == GT_U32 {
                chunk_count = c.u32()?;
            } else if k == "imatrix.chunk_size" && t == GT_U32 {
                chunk_size = c.u32()?;
            } else if k == "imatrix.datasets" && t == GT_ARR {
                let et = c.u32()?;
                let n = c.u64()?;
                for j in 0..n {
                    if et == GT_STR {
                        let s = c.str()?;
                        if j == 0 {
                            dataset = s;
                        }
                    } else {
                        c.skip_value(et)?;
                    }
                }
            } else {
                c.skip_value(t)?;
            }
        }

        struct Info {
            name: String,
            dims: Vec<u64>,
            dtype: u32,
            off: u64,
        }
        let mut infos = Vec::with_capacity(ntensor.min(1_000_000) as usize);
        for _ in 0..ntensor {
            let name = c.str()?;
            let nd = c.u32()? as usize;
            let mut dims = Vec::with_capacity(nd.min(16));
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let dtype = c.u32()?;
            let off = c.u64()?;
            infos.push(Info {
                name,
                dims,
                dtype,
                off,
            });
        }

        let here = c.pos as u64;
        let align = alignment as u64;
        let data_start = here.div_ceil(align) * align;

        let mut entries: Vec<ImatrixEntry> = Vec::new();
        let mut byname: HashMap<String, usize> = HashMap::new();

        for info in infos {
            let (base, is_sum) = if let Some(b) = info.name.strip_suffix(".in_sum2") {
                if b.is_empty() {
                    continue;
                }
                (b.to_string(), true)
            } else if let Some(b) = info.name.strip_suffix(".counts") {
                if b.is_empty() {
                    continue;
                }
                (b.to_string(), false)
            } else {
                continue;
            };
            if info.dtype != GGML_TYPE_F32 {
                continue;
            }
            let n_elem: u64 = info.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(
                || ImatrixError::Invalid(format!("tensor {} dimension overflow", info.name)),
            )?;
            let byte_off = data_start
                .checked_add(info.off)
                .ok_or_else(|| ImatrixError::Invalid("tensor offset overflow".into()))?;
            let byte_len = n_elem
                .checked_mul(4)
                .ok_or_else(|| ImatrixError::Invalid("tensor byte size overflow".into()))?;
            if byte_off.checked_add(byte_len).is_none_or(|e| e > map_size) {
                return Err(ImatrixError::Invalid(format!(
                    "tensor {} out of bounds",
                    info.name
                )));
            }

            let idx = *byname.entry(base.clone()).or_insert_with(|| {
                let id = entries.len();
                entries.push(ImatrixEntry {
                    name: base,
                    cols: 0,
                    n_expert: 1,
                    sum2_byte_off: None,
                    sum2_len: 0,
                    counts_byte_off: None,
                    counts_len: 0,
                });
                id
            });
            let e = &mut entries[idx];
            if is_sum {
                e.sum2_byte_off = Some(byte_off as usize);
                e.sum2_len = n_elem as usize;
                e.cols = info.dims.first().copied().unwrap_or(0);
                e.n_expert = info.dims.get(1).copied().unwrap_or(1);
            } else {
                e.counts_byte_off = Some(byte_off as usize);
                e.counts_len = n_elem as usize;
            }
        }

        Ok(Self {
            mmap,
            dataset,
            chunk_count,
            chunk_size,
            entries,
            index: byname,
        })
    }

    #[inline]
    fn read_f32(&self, byte_off: usize, idx: usize) -> f32 {
        let p = byte_off + idx * 4;
        f32::from_le_bytes(self.mmap[p..p + 4].try_into().unwrap())
    }

    pub fn find(&self, name: &str) -> Option<&ImatrixEntry> {
        self.index.get(name).map(|&i| &self.entries[i])
    }

    pub fn entries(&self) -> &[ImatrixEntry] {
        &self.entries
    }

    pub fn dataset(&self) -> &str {
        &self.dataset
    }

    pub fn chunk_count(&self) -> u32 {
        self.chunk_count
    }

    pub fn chunk_size(&self) -> u32 {
        self.chunk_size
    }

    pub fn sum2_vec(&self, entry: &ImatrixEntry) -> Vec<f32> {
        let Some(off) = entry.sum2_byte_off else {
            return Vec::new();
        };
        (0..entry.sum2_len)
            .map(|i| self.read_f32(off, i))
            .collect()
    }

    pub fn counts_vec(&self, entry: &ImatrixEntry) -> Vec<f32> {
        let Some(off) = entry.counts_byte_off else {
            return Vec::new();
        };
        (0..entry.counts_len)
            .map(|i| self.read_f32(off, i))
            .collect()
    }

    /// Raw activation count for one expert.
    pub fn count(&self, name: &str, expert: u64) -> f64 {
        let Some(e) = self.find(name) else {
            return 0.0;
        };
        let Some(off) = e.counts_byte_off else {
            return 0.0;
        };
        if expert >= e.n_expert || (expert as usize) >= e.counts_len {
            return 0.0;
        }
        self.read_f32(off, expert as usize) as f64
    }

    /// Mean importance for one expert, normalised by its call count and rescaled to mean 1.0.
    pub fn importance(&self, name: &str, expert: u64) -> Option<Vec<f32>> {
        let e = self.find(name)?;
        let sum2_off = e.sum2_byte_off?;
        if expert >= e.n_expert || e.cols == 0 {
            return None;
        }
        let cols = e.cols as usize;
        let base = (expert as usize) * cols;
        if base + cols > e.sum2_len {
            return None;
        }

        let cnt = match e.counts_byte_off {
            Some(coff) if (expert as usize) < e.counts_len => {
                let c = self.read_f32(coff, expert as usize) as f64;
                if c > 0.0 { c } else { 1.0 }
            }
            _ => 1.0,
        };

        let mut out = vec![0.0f32; cols];
        let mut mean = 0.0f64;
        for i in 0..cols {
            let v = (self.read_f32(sum2_off, base + i) as f64) / cnt;
            out[i] = v as f32;
            mean += v;
        }
        mean /= cols as f64;
        if mean <= 0.0 {
            out.fill(1.0);
            return Some(out);
        }
        let inv = (1.0 / mean) as f32;
        for v in &mut out {
            *v *= inv;
        }
        Some(out)
    }

    /// Maps `(layer, "w1" | "w2" | "w3")` to its GGUF imatrix tensor base name.
    pub fn gguf_name_for_expert(layer: u32, which: &str) -> Option<String> {
        let g = match which {
            "w1" => "ffn_gate_exps",
            "w3" => "ffn_up_exps",
            "w2" => "ffn_down_exps",
            _ => return None,
        };
        Some(format!("blk.{layer}.{g}.weight"))
    }

    /// Saves a GGUF v3 imatrix file atomically (`.tmp` then rename), matching `StaticPlacement::imatrix_save_gguf`.
    pub fn save_gguf<P: AsRef<Path>>(
        path: P,
        dataset: &str,
        chunk_count: u32,
        chunk_size: u32,
        entries: &[ImatrixSaveEntry<'_>],
    ) -> Result<(), ImatrixError> {
        let path = path.as_ref();
        let tmp_path = path.with_extension(
            path.extension()
                .and_then(|e| e.to_str())
                .map(|e| format!("{e}.tmp"))
                .unwrap_or_else(|| "tmp".to_string()),
        );
        // Also match exact `path + ".tmp"` convention if needed; any sibling temp in same dir works atomically.
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::new(file);

        let write_str = |w: &mut BufWriter<File>, s: &str| -> io::Result<()> {
            w.write_all(&(s.len() as u64).to_le_bytes())?;
            w.write_all(s.as_bytes())
        };

        let ntensor = (entries.len() as u64) * 2;
        let nkv = 4u64;
        w.write_all(b"GGUF")?;
        w.write_all(&3u32.to_le_bytes())?;
        w.write_all(&ntensor.to_le_bytes())?;
        w.write_all(&nkv.to_le_bytes())?;

        // KV 1: general.alignment = 32
        write_str(&mut w, "general.alignment")?;
        w.write_all(&GT_U32.to_le_bytes())?;
        w.write_all(&32u32.to_le_bytes())?;

        // KV 2: imatrix.chunk_count
        write_str(&mut w, "imatrix.chunk_count")?;
        w.write_all(&GT_U32.to_le_bytes())?;
        w.write_all(&chunk_count.to_le_bytes())?;

        // KV 3: imatrix.chunk_size
        write_str(&mut w, "imatrix.chunk_size")?;
        w.write_all(&GT_U32.to_le_bytes())?;
        w.write_all(&chunk_size.to_le_bytes())?;

        // KV 4: imatrix.datasets = [dataset]
        write_str(&mut w, "imatrix.datasets")?;
        w.write_all(&GT_ARR.to_le_bytes())?;
        w.write_all(&GT_STR.to_le_bytes())?;
        w.write_all(&1u64.to_le_bytes())?;
        write_str(&mut w, dataset)?;

        struct TDesc<'a> {
            name: String,
            d0: u64,
            d1: u64,
            off: u64,
            data: &'a [f32],
        }
        let align32 = |x: u64| -> u64 { (x + 31) & !31 };
        let mut tds = Vec::with_capacity(ntensor as usize);
        let mut cur_off = 0u64;

        for e in entries {
            let need_sum = (e.cols * e.n_expert) as usize;
            let need_cnt = e.n_expert as usize;
            if e.sum2.len() < need_sum || e.counts.len() < need_cnt {
                return Err(ImatrixError::Invalid(format!(
                    "imatrix save entry {} buffer too small",
                    e.name
                )));
            }
            cur_off = align32(cur_off);
            let sum_bytes = (need_sum as u64) * 4;
            tds.push(TDesc {
                name: format!("{}.in_sum2", e.name),
                d0: e.cols,
                d1: e.n_expert,
                off: cur_off,
                data: &e.sum2[..need_sum],
            });
            cur_off += sum_bytes;

            cur_off = align32(cur_off);
            let cnt_bytes = (need_cnt as u64) * 4;
            tds.push(TDesc {
                name: format!("{}.counts", e.name),
                d0: 1,
                d1: e.n_expert,
                off: cur_off,
                data: &e.counts[..need_cnt],
            });
            cur_off += cnt_bytes;
        }

        for t in &tds {
            write_str(&mut w, &t.name)?;
            w.write_all(&2u32.to_le_bytes())?;
            w.write_all(&t.d0.to_le_bytes())?;
            w.write_all(&t.d1.to_le_bytes())?;
            w.write_all(&GGML_TYPE_F32.to_le_bytes())?;
            w.write_all(&t.off.to_le_bytes())?;
        }

        w.flush()?;
        let pos = w.get_ref().metadata()?.len();
        let data_start = align32(pos);
        let zeros = [0u8; 32];
        if data_start > pos {
            w.write_all(&zeros[..(data_start - pos) as usize])?;
        }

        let mut written = 0u64;
        for t in &tds {
            if t.off > written {
                let mut rem = (t.off - written) as usize;
                while rem > 0 {
                    let k = rem.min(zeros.len());
                    w.write_all(&zeros[..k])?;
                    rem -= k;
                }
                written = t.off;
            }
            for &v in t.data {
                w.write_all(&v.to_le_bytes())?;
            }
            written += (t.data.len() as u64) * 4;
        }
        w.flush()?;
        drop(w);
        fs::rename(&tmp_path, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_imatrix_save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("aff_imat_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.imatrix.gguf");

        let name0 = ImatrixFile::gguf_name_for_expert(7, "w1").unwrap();
        assert_eq!(name0, "blk.7.ffn_gate_exps.weight");
        assert!(ImatrixFile::gguf_name_for_expert(0, "bad").is_none());

        let sum2 = vec![2.0f32, 4.0, 6.0, 8.0, 10.0, 30.0, 50.0, 70.0]; // cols=4, n_expert=2
        let counts = vec![2.0f32, 10.0];
        ImatrixFile::save_gguf(
            &path,
            "calib_v1",
            42,
            512,
            &[ImatrixSaveEntry {
                name: &name0,
                cols: 4,
                n_expert: 2,
                sum2: &sum2,
                counts: &counts,
            }],
        )
        .unwrap();

        let im = ImatrixFile::open(&path).unwrap();
        assert_eq!(im.dataset(), "calib_v1");
        assert_eq!(im.chunk_count(), 42);
        assert_eq!(im.chunk_size(), 512);
        assert_eq!(im.entries().len(), 1);
        assert!((im.count(&name0, 0) - 2.0).abs() < 1e-6);
        assert!((im.count(&name0, 1) - 10.0).abs() < 1e-6);

        let imp1 = im.importance(&name0, 1).unwrap();
        // Raw: [1, 3, 5, 7], mean = 4.0 -> rescaled: [0.25, 0.75, 1.25, 1.75]
        assert!((imp1[0] - 0.25).abs() < 1e-6);
        assert!((imp1[1] - 0.75).abs() < 1e-6);
        assert!((imp1[2] - 1.25).abs() < 1e-6);
        assert!((imp1[3] - 1.75).abs() < 1e-6);

        let _ = fs::remove_dir_all(&dir);
    }
}
