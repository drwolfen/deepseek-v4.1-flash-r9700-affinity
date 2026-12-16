//! Zero-copy mmap SafeTensors parser and Rayon parallel multi-shard loader.

use memmap2::{Advice, Mmap, MmapOptions};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Invalid(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StDType {
    Unknown,
    BF16,
    F16,
    F32,
    F64,
    I8,
    U8,
    I16,
    I32,
    I64,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    BOOL,
}

impl StDType {
    pub fn from_str_name(s: &str) -> Self {
        match s {
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F64" => Self::F64,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "I16" => Self::I16,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            "F8_E8M0" => Self::F8E8M0,
            "BOOL" => Self::BOOL,
            _ => Self::Unknown,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::F8E8M0 => "F8_E8M0",
            Self::BOOL => "BOOL",
            Self::Unknown => "Unknown",
        }
    }

    pub const fn byte_size(self) -> u32 {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::BF16 | Self::F16 | Self::I16 => 2,
            Self::I8
            | Self::U8
            | Self::BOOL
            | Self::F8E4M3
            | Self::F8E5M2
            | Self::F8E8M0 => 1,
            Self::Unknown => 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StTensor {
    pub name: String,
    pub dtype: StDType,
    pub shape: Vec<i64>,
    pub offset: u64,
    pub nbytes: u64,
}

impl StTensor {
    pub fn numel(&self) -> u64 {
        if self.shape.is_empty() {
            return 0;
        }
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| {
                u64::try_from(d).ok().and_then(|u| acc.checked_mul(u))
            })
            .unwrap_or(0)
    }
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<i64>,
    data_offsets: [u64; 2],
}

pub struct SafeTensorsFile {
    mmap: Mmap,
    data_start: usize,
    path: PathBuf,
    metadata: Option<String>,
    tensors: Vec<StTensor>,
    index: HashMap<String, usize>,
}

impl SafeTensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, StError> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let len = file.metadata()?.len() as usize;
        if len < 8 {
            return Err(StError::Invalid("file too small".into()));
        }

        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let _ = mmap.advise(Advice::Sequential);

        let hdr_len = u64::from_le_bytes(mmap[..8].try_into().unwrap());
        if hdr_len == 0 || hdr_len > (len as u64 - 8) {
            return Err(StError::Invalid(format!(
                "invalid header length {hdr_len}"
            )));
        }

        let hdr_end = 8 + hdr_len as usize;
        let data_size = (len - hdr_end) as u64;
        let header_map: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..hdr_end])?;

        let mut metadata = None;
        let mut tensors = Vec::with_capacity(header_map.len());
        let mut index = HashMap::with_capacity(header_map.len());

        for (key, val) in header_map {
            if key == "__metadata__" {
                metadata = Some(serde_json::to_string(&val)?);
                continue;
            }
            let entry: RawTensorEntry = serde_json::from_value(val)?;
            let dtype = StDType::from_str_name(&entry.dtype);
            if dtype == StDType::Unknown {
                return Err(StError::Invalid(format!(
                    "unsupported dtype '{}' for {key}",
                    entry.dtype
                )));
            }
            let [a, b] = entry.data_offsets;
            if b < a {
                return Err(StError::Invalid(format!(
                    "bad data_offsets in {key}"
                )));
            }
            let offset = a;
            let nbytes = b - a;
            if offset.checked_add(nbytes).is_none_or(|end| end > data_size) {
                return Err(StError::Invalid(format!(
                    "tensor {key} extends past end of file"
                )));
            }
            let t = StTensor {
                name: key.clone(),
                dtype,
                shape: entry.shape,
                offset,
                nbytes,
            };
            let expect = t
                .numel()
                .checked_mul(dtype.byte_size() as u64)
                .ok_or_else(|| StError::Invalid(format!("tensor {key} byte count overflow")))?;
            if expect != t.nbytes {
                return Err(StError::Invalid(format!(
                    "tensor {key}: shape implies {expect} bytes but header says {}",
                    t.nbytes
                )));
            }
            index.insert(key, tensors.len());
            tensors.push(t);
        }

        Ok(Self {
            mmap,
            data_start: hdr_end,
            path: path_buf,
            metadata,
            tensors,
            index,
        })
    }

    #[inline]
    pub fn find(&self, name: &str) -> Option<&StTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    #[inline]
    pub fn tensors(&self) -> &[StTensor] {
        &self.tensors
    }

    #[inline]
    pub fn tensor_bytes(&self, t: &StTensor) -> &[u8] {
        let start = self.data_start + t.offset as usize;
        &self.mmap[start..start + t.nbytes as usize]
    }

    #[inline]
    pub fn tensor_bytes_by_name(&self, name: &str) -> Option<&[u8]> {
        self.find(name).map(|t| self.tensor_bytes(t))
    }

    #[inline]
    pub fn metadata(&self) -> Option<&str> {
        self.metadata.as_deref()
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn advise_willneed(&self) {
        let _ = self.mmap.advise(Advice::WillNeed);
    }
}

#[derive(Deserialize)]
struct IndexFile {
    weight_map: HashMap<String, String>,
}

pub fn load_safetensors_index<P: AsRef<Path>>(
    index_path: P,
) -> Result<HashMap<String, String>, StError> {
    let text = std::fs::read_to_string(index_path)?;
    let parsed: IndexFile = serde_json::from_str(&text)?;
    Ok(parsed.weight_map)
}

pub struct ShardedSafeTensors {
    shards: Vec<SafeTensorsFile>,
    weight_to_shard: HashMap<String, usize>,
}

impl ShardedSafeTensors {
    /// Parses `model.safetensors.index.json` and opens all referenced shard files in parallel via Rayon.
    pub fn open_index<P: AsRef<Path>>(index_path: P) -> Result<Self, StError> {
        let index_path = index_path.as_ref();
        let base_dir = index_path.parent().unwrap_or_else(|| Path::new("."));
        let weight_map = load_safetensors_index(index_path)?;

        let unique_shards: Vec<String> = weight_map
            .values()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let shard_idx_by_name: HashMap<&str, usize> = unique_shards
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();

        let shards: Vec<SafeTensorsFile> = unique_shards
            .par_iter()
            .map(|rel| SafeTensorsFile::open(base_dir.join(rel)))
            .collect::<Result<Vec<_>, _>>()?;

        let mut weight_to_shard = HashMap::with_capacity(weight_map.len());
        for (tensor_name, shard_rel) in &weight_map {
            let sidx = shard_idx_by_name[shard_rel.as_str()];
            if shards[sidx].find(tensor_name).is_none() {
                return Err(StError::Invalid(format!(
                    "index lists {tensor_name} in {shard_rel}, but shard does not contain it"
                )));
            }
            weight_to_shard.insert(tensor_name.clone(), sidx);
        }

        Ok(Self {
            shards,
            weight_to_shard,
        })
    }

    #[inline]
    pub fn find(&self, name: &str) -> Option<(&SafeTensorsFile, &StTensor)> {
        let &sidx = self.weight_to_shard.get(name)?;
        let shard = &self.shards[sidx];
        shard.find(name).map(|t| (shard, t))
    }

    #[inline]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let (shard, t) = self.find(name)?;
        Some(shard.tensor_bytes(t))
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.weight_to_shard.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_safetensors(path: &Path, header_json: &str, payload: &[u8]) {
        let mut f = File::create(path).unwrap();
        let hdr_bytes = header_json.as_bytes();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(hdr_bytes).unwrap();
        f.write_all(payload).unwrap();
    }

    #[test]
    fn parallel_sharded_mmap_load() {
        let dir = std::env::temp_dir().join(format!("aff_st_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let s1 = dir.join("model-00001-of-00002.safetensors");
        let s2 = dir.join("model-00002-of-00002.safetensors");
        let idx = dir.join("model.safetensors.index.json");

        let p1 = [1.0f32, 2.0, 3.0, 4.0];
        let p1_bytes: Vec<u8> = p1.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_test_safetensors(
            &s1,
            r#"{"__metadata__":{"format":"pt"},"w0":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#,
            &p1_bytes,
        );

        let p2_bytes = vec![0xAAu8; 8];
        write_test_safetensors(
            &s2,
            r#"{"w1":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
            &p2_bytes,
        );

        std::fs::write(
            &idx,
            r#"{"metadata":{"total_size":24},"weight_map":{"w0":"model-00001-of-00002.safetensors","w1":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let loaded = ShardedSafeTensors::open_index(&idx).unwrap();
        assert_eq!(loaded.shard_count(), 2);
        assert_eq!(loaded.tensor_count(), 2);
        assert_eq!(loaded.tensor_bytes("w0").unwrap(), p1_bytes.as_slice());
        assert_eq!(loaded.tensor_bytes("w1").unwrap(), p2_bytes.as_slice());
        assert_eq!(
            loaded.find("w0").unwrap().0.metadata().unwrap(),
            r#"{"format":"pt"}"#
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
