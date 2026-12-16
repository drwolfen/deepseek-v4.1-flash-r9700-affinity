//! Engram n-gram prime hashing and mmapped MXFP8/dequantized table lookups.

use aff_core::{active_cpu_isa, CpuIsa};
use aff_quant::{e8m0_to_float, fp8_e4m3_to_float};
use rayon::prelude::*;
use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;
use thiserror::Error;

const K_MAGIC: [u8; 8] = *b"AFFENGRM";

#[derive(Debug, Error)]
pub enum EngramError {
    #[error("cannot open {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{0}")]
    Format(String),
}

/// Precomputed 128-bit Lemire fastmod multiplier `ceil(2^128 / p)` for exact 64-bit `x % p`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramPrimeMul {
    pub lo: u64,
    pub hi: u64,
}

/// Returns `ceil(2^128 / p)` for `p >= 2`, or `{0, 0}` for `p <= 1`.
#[inline]
pub const fn make_barrett_mul(p: u64) -> EngramPrimeMul {
    if p <= 1 {
        return EngramPrimeMul { lo: 0, hi: 0 };
    }
    let m: u128 = (u128::MAX / (p as u128)).wrapping_add(1);
    EngramPrimeMul {
        lo: m as u64,
        hi: (m >> 64) as u64,
    }
}

/// Exact unsigned remainder `x % p` for all `u64` `x` and `p >= 1` using Lemire 128-bit fastmod.
#[inline]
pub const fn barrett_mod(x: u64, p: u64, m: EngramPrimeMul) -> u64 {
    let mult: u128 = ((m.hi as u128) << 64) | (m.lo as u128);
    let lowbits: u128 = mult.wrapping_mul(x as u128);
    let hi: u64 = (lowbits >> 64) as u64;
    let lo: u64 = lowbits as u64;
    let sum: u128 = (hi as u128)
        .wrapping_mul(p as u128)
        .wrapping_add(((lo as u128).wrapping_mul(p as u128)) >> 64);
    (sum >> 64) as u64
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTable {
    pub shard: String,
    pub w_off: u64,
    pub s_off: u64,
    pub w_bytes: u64,
    pub s_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct EngramConsts {
    pub n_layer: u32,
    pub max_ngram: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub n_cols: u32,
    pub vocab: u32,
    pub cvocab: u32,
    pub pad: u32,
    pub rows: Vec<u64>,
    pub mult: Vec<i64>,
    pub primes: Vec<i64>,
    pub prime_muls: Vec<EngramPrimeMul>,
    pub offsets: Vec<i64>,
    pub token_map: Vec<i32>,
    pub tables: Vec<EngramTable>,
}

impl EngramConsts {
    pub const K_DEAD: i32 = -1;

    #[inline]
    pub fn prime(&self, l: u32, ng: u32, h: u32) -> i64 {
        let idx = ((l as usize) * ((self.max_ngram - 1) as usize) + (ng as usize))
            * (self.n_heads as usize)
            + (h as usize);
        self.primes[idx]
    }

    pub fn build_prime_muls(&mut self) -> Result<(), EngramError> {
        self.prime_muls.resize(self.primes.len(), EngramPrimeMul::default());
        for (k, &pr) in self.primes.iter().enumerate() {
            if pr <= 0 {
                return Err(EngramError::Format("non-positive prime".into()));
            }
            let p = pr as u64;
            let mul = make_barrett_mul(p);
            self.prime_muls[k] = mul;

            const K_MAX_U64: u64 = u64::MAX;
            const K_MAX_I64: u64 = i64::MAX as u64;
            let edges = [
                0u64,
                1u64,
                if p > 1 { p - 1 } else { 0 },
                p,
                if p < K_MAX_U64 { p + 1 } else { K_MAX_U64 },
                if p <= K_MAX_U64 / 2 { 2 * p - 1 } else { K_MAX_U64 },
                if p <= K_MAX_U64 / 2 { 2 * p } else { K_MAX_U64 },
                K_MAX_I64 - 1,
                K_MAX_I64,
                K_MAX_I64 + 1,
                K_MAX_U64 - 1,
                K_MAX_U64,
            ];
            for x in edges {
                let got = barrett_mod(x, p, mul);
                let want = x % p;
                if got != want {
                    return Err(EngramError::Format("barrett_mod parity mismatch".into()));
                }
            }
        }
        Ok(())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, EngramError> {
        let p = path.as_ref();
        let p_str = p.to_string_lossy().into_owned();
        let mut f = File::open(p).map_err(|source| EngramError::Io {
            path: p_str.clone(),
            source,
        })?;
        let fail = |msg: &str| EngramError::Format(format!("{p_str}: {msg}"));

        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)
            .map_err(|_| fail("not an engram file"))?;
        if magic != K_MAGIC {
            return Err(fail("not an engram file"));
        }

        let mut h_bytes = [0u8; 36];
        f.read_exact(&mut h_bytes).map_err(|_| fail("short header"))?;
        let mut h = [0u32; 9];
        for (i, chunk) in h_bytes.chunks_exact(4).enumerate() {
            h[i] = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        let version = h[0];
        if version != 1 && version != 2 {
            return Err(fail("unsupported version"));
        }

        let mut c = Self {
            n_layer: h[1],
            max_ngram: h[2],
            n_heads: h[3],
            head_dim: h[4],
            n_cols: h[5],
            vocab: h[6],
            cvocab: h[7],
            pad: h[8],
            ..Self::default()
        };

        if c.n_layer == 0 || c.max_ngram < 2 || c.n_heads == 0 || c.head_dim == 0 || c.vocab == 0 {
            return Err(fail("degenerate header"));
        }
        if !c.head_dim.is_multiple_of(32) {
            return Err(fail("head_dim must be a multiple of 32"));
        }
        if c.n_cols != (c.max_ngram - 1) * c.n_heads {
            return Err(fail("n_cols disagrees with max_ngram * n_heads"));
        }

        c.rows = read_u64_vec(&mut f, c.n_layer as usize).map_err(|_| fail("short rows"))?;
        c.mult = read_i64_vec(&mut f, (c.n_layer as usize) * (c.max_ngram as usize))
            .map_err(|_| fail("short multipliers"))?;
        c.primes = read_i64_vec(
            &mut f,
            (c.n_layer as usize) * ((c.max_ngram - 1) as usize) * (c.n_heads as usize),
        )
        .map_err(|_| fail("short primes"))?;
        c.offsets = read_i64_vec(&mut f, (c.n_layer as usize) * (c.n_cols as usize))
            .map_err(|_| fail("short offsets"))?;
        c.token_map =
            read_i32_vec(&mut f, c.vocab as usize).map_err(|_| fail("short token map"))?;

        if version >= 2 {
            c.tables.reserve(c.n_layer as usize);
            for l in 0..c.n_layer as usize {
                let mut len_b = [0u8; 4];
                f.read_exact(&mut len_b)
                    .map_err(|_| fail("bad shard name"))?;
                let len = u32::from_le_bytes(len_b);
                if len == 0 || len > 4096 {
                    return Err(fail("bad shard name"));
                }
                let mut name_b = vec![0u8; len as usize];
                f.read_exact(&mut name_b)
                    .map_err(|_| fail("short shard name"))?;
                let shard = String::from_utf8(name_b).map_err(|_| fail("bad shard name"))?;
                let q = read_u64_vec(&mut f, 4).map_err(|_| fail("short table offsets"))?;
                if q[2] != c.rows[l] * (c.head_dim as u64) {
                    return Err(fail("table weight range disagrees with rows x dim"));
                }
                if q[3] != c.rows[l] * ((c.head_dim / 32) as u64) {
                    return Err(fail("table scale range disagrees"));
                }
                c.tables.push(EngramTable {
                    shard,
                    w_off: q[0],
                    s_off: q[1],
                    w_bytes: q[2],
                    s_bytes: q[3],
                });
            }
        }

        if c.pad >= c.cvocab {
            return Err(fail("pad id outside the compressed vocab"));
        }
        for &tm in &c.token_map {
            if tm < 0 || (tm as u32) >= c.cvocab {
                return Err(fail("token map out of range"));
            }
        }
        for l in 0..c.n_layer as usize {
            let row_cap = c.rows[l];
            for col in 0..c.n_cols as usize {
                let idx = l * (c.n_cols as usize) + col;
                let off = c.offsets[idx];
                let pr = c.primes[idx];
                if off < 0 || pr <= 0 {
                    return Err(fail("bucket ranges overflow the table"));
                }
                let Some(end) = off.checked_add(pr) else {
                    return Err(fail("bucket ranges overflow the table"));
                };
                if (end as u64) > row_cap {
                    return Err(fail("bucket ranges overflow the table"));
                }
            }
        }
        c.build_prime_muls()?;
        Ok(c)
    }
}

fn read_u64_vec(f: &mut File, n: usize) -> std::io::Result<Vec<u64>> {
    let mut buf = vec![0u8; n * 8];
    f.read_exact(&mut buf)?;
    Ok(buf
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn read_i64_vec(f: &mut File, n: usize) -> std::io::Result<Vec<i64>> {
    let mut buf = vec![0u8; n * 8];
    f.read_exact(&mut buf)?;
    Ok(buf
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn read_i32_vec(f: &mut File, n: usize) -> std::io::Result<Vec<i32>> {
    let mut buf = vec![0u8; n * 4];
    f.read_exact(&mut buf)?;
    Ok(buf
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Rolling per-position compressed-id cache and Rayon-parallel n-gram prime hasher.
#[derive(Clone, Debug, Default)]
pub struct EngramHash {
    consts: Option<Arc<EngramConsts>>,
    cache: Vec<i32>,
    fallback_muls: Vec<EngramPrimeMul>,
    filled: u64,
}

impl EngramHash {
    pub fn new(consts: Arc<EngramConsts>, hint: u64) -> Self {
        let mut h = Self::default();
        h.init(consts, hint);
        h
    }

    pub fn init(&mut self, consts: Arc<EngramConsts>, hint: u64) {
        let cap = (if hint > 0 { hint as usize } else { 4096 }) + 1;
        self.cache.clear();
        self.cache.resize(cap, EngramConsts::K_DEAD);
        self.fallback_muls.clear();
        if consts.prime_muls.len() != consts.primes.len() {
            self.fallback_muls = consts
                .primes
                .iter()
                .map(|&p| {
                    if p > 0 {
                        make_barrett_mul(p as u64)
                    } else {
                        EngramPrimeMul::default()
                    }
                })
                .collect();
        }
        self.consts = Some(consts);
        self.filled = 0;
    }

    #[inline]
    pub fn reset(&mut self) {
        self.filled = 0;
    }

    #[inline]
    pub fn truncate_to(&mut self, pos: u64) {
        self.filled = self.filled.min(pos);
    }

    #[inline]
    pub fn ready(&self) -> bool {
        self.consts.is_some()
    }

    #[inline]
    pub fn lookback(&self) -> u32 {
        match &self.consts {
            Some(c) if c.max_ngram > 0 => c.max_ngram - 1,
            _ => 0,
        }
    }

    #[inline]
    pub fn filled(&self) -> u64 {
        self.filled
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint of the `(max_ngram - 1)` history tokens
    /// preceding `pos0` (without mutating history), used to validate pre-staged row-0 lookups.
    pub fn peek_prev_hash(&self, pos0: u64) -> Option<u64> {
        let c = self.consts.as_ref()?;
        let ng = c.max_ngram as usize;
        let pos = pos0 as i64;
        let mut h = 0xcbf29ce484222325u64;
        h ^= pos0.wrapping_mul(0x9e3779b97f4a7c15);
        h = h.wrapping_mul(0x100000001b3);
        let mut blocked = false;
        for s in 1..ng {
            let src_pos = pos - (s as i64);
            let src = if src_pos <= 0 || (src_pos as u64) >= self.filled {
                if src_pos <= 0 {
                    0
                } else {
                    EngramConsts::K_DEAD
                }
            } else {
                self.cache
                    .get(src_pos as usize)
                    .copied()
                    .unwrap_or(EngramConsts::K_DEAD)
            };
            if pos < (s as i64) || src == EngramConsts::K_DEAD {
                blocked = true;
            }
            let val = if blocked { c.pad as i64 } else { src as i64 } as u64;
            h ^= val;
            h = h.wrapping_mul(0x100000001b3);
        }
        Some(h)
    }

    /// Non-mutating single-token hash for speculative row-0 prefetch during GPU draft execution.
    /// Writes `[n_layer][n_cols]` hash IDs into `out` and returns the matching `peek_prev_hash`.
    pub fn peek_single(&self, id: u32, pos0: u64, out: &mut [i64]) -> Option<u64> {
        let c = self.consts.as_ref()?;
        let n_layer = c.n_layer as usize;
        let n_cols = c.n_cols as usize;
        let ng = c.max_ngram as usize;
        let n_heads = c.n_heads as usize;
        if out.len() < n_layer * n_cols {
            return None;
        }
        let muls: Option<&[EngramPrimeMul]> = if c.prime_muls.len() == c.primes.len() {
            Some(&c.prime_muls)
        } else if self.fallback_muls.len() == c.primes.len() {
            Some(&self.fallback_muls)
        } else {
            None
        };
        let mut tok_stack = [0i64; 16];
        let mut tok_heap = Vec::new();
        let tok: &mut [i64] = if ng <= 16 {
            &mut tok_stack[..ng]
        } else {
            tok_heap.resize(ng, 0);
            &mut tok_heap
        };
        let tok0 = if id < c.vocab {
            c.token_map[id as usize]
        } else {
            0
        };
        let pos = pos0 as i64;
        let mut blocked = tok0 == EngramConsts::K_DEAD;
        tok[0] = if blocked { c.pad as i64 } else { tok0 as i64 };
        let mut h_prev = 0xcbf29ce484222325u64;
        h_prev ^= pos0.wrapping_mul(0x9e3779b97f4a7c15);
        h_prev = h_prev.wrapping_mul(0x100000001b3);
        let mut blocked_prev = false;
        for s in 1..ng {
            let src_pos = pos - (s as i64);
            let src = if src_pos <= 0 || (src_pos as u64) >= self.filled {
                if src_pos <= 0 {
                    0
                } else {
                    EngramConsts::K_DEAD
                }
            } else {
                self.cache
                    .get(src_pos as usize)
                    .copied()
                    .unwrap_or(EngramConsts::K_DEAD)
            };
            if pos < (s as i64) || src == EngramConsts::K_DEAD {
                blocked = true;
                blocked_prev = true;
            }
            tok[s] = if blocked { c.pad as i64 } else { src as i64 };
            let pv = if blocked_prev { c.pad as i64 } else { src as i64 } as u64;
            h_prev ^= pv;
            h_prev = h_prev.wrapping_mul(0x100000001b3);
        }
        let prime_layer_stride = (ng - 1) * n_heads;
        for l in 0..n_layer {
            let ml = &c.mult[l * ng..(l + 1) * ng];
            let pl = &c.primes[l * prime_layer_stride..(l + 1) * prime_layer_stride];
            let pm = muls.map(|m| &m[l * prime_layer_stride..(l + 1) * prime_layer_stride]);
            let ol = &c.offsets[l * n_cols..(l + 1) * n_cols];
            let mut rolling = tok[0].wrapping_mul(ml[0]);
            let orow = &mut out[l * n_cols..(l + 1) * n_cols];
            for i in 1..ng {
                rolling ^= tok[i].wrapping_mul(ml[i]);
                let base_col = (i - 1) * n_heads;
                if rolling >= 0 {
                    if let Some(pm_slice) = pm {
                        let ux = rolling as u64;
                        for h in 0..n_heads {
                            let col = base_col + h;
                            let p = pl[col] as u64;
                            orow[col] = (barrett_mod(ux, p, pm_slice[col]) as i64) + ol[col];
                        }
                        continue;
                    }
                }
                for h in 0..n_heads {
                    let col = base_col + h;
                    orow[col] = rolling.rem_euclid(pl[col]) + ol[col];
                }
            }
        }
        Some(h_prev)
    }

    fn grow(&mut self, end: u64) {
        let end = end as usize;
        if end <= self.cache.len() {
            return;
        }
        let mut want = if self.cache.is_empty() {
            4096
        } else {
            self.cache.len()
        };
        while want < end {
            want *= 2;
        }
        self.cache.resize(want, EngramConsts::K_DEAD);
    }

    pub fn seed(&mut self, ids: &[u32], pos0: u64) {
        let Some(c) = self.consts.clone() else {
            return;
        };
        if ids.is_empty() {
            return;
        }
        let n = ids.len() as u64;
        self.grow(pos0 + n);
        for (t, &id) in ids.iter().enumerate() {
            let mapped = if id < c.vocab {
                c.token_map[id as usize]
            } else {
                0
            };
            self.cache[pos0 as usize + t] = mapped;
        }
        if pos0 + n > self.filled {
            self.filled = pos0 + n;
        }
    }

    /// Appends `ids` starting at `pos0` and writes `[n][n_layer][n_cols]` hash ids into `out`.
    pub fn push(&mut self, ids: &[u32], pos0: u64, out: &mut [i64], alive: Option<&[u8]>) {
        let Some(c) = self.consts.clone() else {
            return;
        };
        let n = ids.len();
        if n == 0 {
            return;
        }
        let n_layer = c.n_layer as usize;
        let n_cols = c.n_cols as usize;
        let ng = c.max_ngram as usize;
        let n_heads = c.n_heads as usize;
        let token_stride = n_layer * n_cols;
        assert!(
            out.len() >= n * token_stride,
            "EngramHash::push: output buffer too small"
        );

        // Pass 1: causal cache update before parallel hashing.
        self.grow(pos0 + n as u64);
        let p0 = pos0 as usize;
        for t in 0..n {
            let id = ids[t];
            let m = if id < c.vocab {
                c.token_map[id as usize]
            } else {
                0
            };
            let is_alive = alive.is_none_or(|a| a.get(t).copied().unwrap_or(1) != 0);
            self.cache[p0 + t] = if is_alive { m } else { EngramConsts::K_DEAD };
        }
        self.filled = pos0 + n as u64;

        let muls: Option<&[EngramPrimeMul]> = if c.prime_muls.len() == c.primes.len() {
            Some(&c.prime_muls)
        } else if self.fallback_muls.len() == c.primes.len() {
            Some(&self.fallback_muls)
        } else {
            None
        };

        let cache = &self.cache;
        let prime_layer_stride = (ng - 1) * n_heads;

        let hash_token = |t: usize, dst: &mut [i64]| {
            let pos = (pos0 + t as u64) as i64;
            let mut tok_stack = [0i64; 16];
            let mut tok_heap = Vec::new();
            let tok: &mut [i64] = if ng <= 16 {
                &mut tok_stack[..ng]
            } else {
                tok_heap.resize(ng, 0);
                &mut tok_heap
            };
            let mut blocked = false;
            for s in 0..ng {
                let s_i = s as i64;
                let src_pos = if pos - s_i > 0 {
                    (pos - s_i) as usize
                } else {
                    0
                };
                let src = cache[src_pos];
                if pos < s_i || src == EngramConsts::K_DEAD {
                    blocked = true;
                }
                tok[s] = if blocked { c.pad as i64 } else { src as i64 };
            }
            for l in 0..n_layer {
                let ml = &c.mult[l * ng..(l + 1) * ng];
                let pl = &c.primes[l * prime_layer_stride..(l + 1) * prime_layer_stride];
                let pm = muls.map(|m| &m[l * prime_layer_stride..(l + 1) * prime_layer_stride]);
                let ol = &c.offsets[l * n_cols..(l + 1) * n_cols];
                let mut rolling = tok[0].wrapping_mul(ml[0]);
                let orow = &mut dst[l * n_cols..(l + 1) * n_cols];
                for i in 1..ng {
                    rolling ^= tok[i].wrapping_mul(ml[i]);
                    let base_col = (i - 1) * n_heads;
                    if rolling >= 0 {
                        if let Some(pm_slice) = pm {
                            let ux = rolling as u64;
                            for h in 0..n_heads {
                                let col = base_col + h;
                                let p = pl[col] as u64;
                                orow[col] = (barrett_mod(ux, p, pm_slice[col]) as i64) + ol[col];
                            }
                            continue;
                        }
                    }
                    for h in 0..n_heads {
                        let col = base_col + h;
                        orow[col] = rolling.rem_euclid(pl[col]) + ol[col];
                    }
                }
            }
        };

        // Pass 2: Rayon-parallel across token positions for batches; zero-overhead direct loop for small n.
        let out_slice = &mut out[..n * token_stride];
        if n >= 256 {
            out_slice
                .par_chunks_exact_mut(token_stride)
                .with_min_len(64)
                .enumerate()
                .for_each(|(t, dst)| hash_token(t, dst));
        } else {
            for (t, dst) in out_slice.chunks_exact_mut(token_stride).enumerate() {
                hash_token(t, dst);
            }
        }
    }
}

struct MappedLayer {
    w: *const u8,
    s: *const u8,
    wbase: *mut libc::c_void,
    sbase: *mut libc::c_void,
    wlen: usize,
    slen: usize,
    rows: u64,
}

// SAFETY: Mappings are read-only (`PROT_READ | MAP_PRIVATE`) after construction and unmapped only on drop.
unsafe impl Send for MappedLayer {}
unsafe impl Sync for MappedLayer {}

impl Drop for MappedLayer {
    fn drop(&mut self) {
        unsafe {
            if !self.wbase.is_null() {
                libc::munmap(self.wbase, self.wlen);
            }
            if !self.sbase.is_null() {
                libc::munmap(self.sbase, self.slen);
            }
        }
    }
}

struct PackedThpSlab {
    ptr: *mut u8,
    len: usize,
    rows: usize,
    row_stride: usize,
}

// SAFETY: Anonymous slab is written exclusively during single-writer construction under write lock, then read-only.
unsafe impl Send for PackedThpSlab {}
unsafe impl Sync for PackedThpSlab {}

impl Drop for PackedThpSlab {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

enum EngramBacking {
    Mmap(MappedLayer),
    PackedThp(PackedThpSlab),
}

// SAFETY: Both variants own disjoint OS virtual memory ranges and are synchronized via `RwLock`.
unsafe impl Send for EngramBacking {}
unsafe impl Sync for EngramBacking {}

#[derive(Clone)]
struct LayerSource {
    shard_path: PathBuf,
    w_off: u64,
    s_off: u64,
    w_bytes: u64,
    s_bytes: u64,
    rows: u64,
    dim: usize,
    nsc: usize,
}

/// Returns `true` only when `AFF_ENGRAM_WARM` is set, non-empty after trimming, and not `"0"`.
pub fn engram_warm_env_enabled() -> bool {
    match std::env::var("AFF_ENGRAM_WARM") {
        Ok(v) => {
            let t = v.trim();
            !t.is_empty() && t != "0"
        }
        Err(_) => false,
    }
}

/// Returns `true` unless `AFF_ENGRAM_THP_PACK` is explicitly set to `"0"`.
pub fn engram_thp_pack_env_enabled() -> bool {
    match std::env::var("AFF_ENGRAM_THP_PACK") {
        Ok(v) => v.trim() != "0",
        Err(_) => true,
    }
}

/// Returns `true` only when `AFF_ENGRAM_MLOCK` is set, non-empty after trimming, and not `"0"`.
pub fn engram_mlock_env_enabled() -> bool {
    match std::env::var("AFF_ENGRAM_MLOCK") {
        Ok(v) => {
            let t = v.trim();
            !t.is_empty() && t != "0"
        }
        Err(_) => false,
    }
}

fn proc_mem_available_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    s.lines().find_map(|ln| {
        let rest = ln.strip_prefix("MemAvailable:")?;
        rest.split_whitespace()
            .next()
            .and_then(|k| k.parse::<u64>().ok())
            .map(|kb| kb.saturating_mul(1024))
    })
}

fn mlock_engram_regions(regions: &[(usize, usize)], need_total_bytes: u64) {
    if !engram_mlock_env_enabled() || regions.is_empty() {
        return;
    }
    const K_MIN_MLOCK_HEADROOM_BYTES: u64 = 64u64 << 30;
    let mem_avail_ok = proc_mem_available_bytes()
        .is_some_and(|avail| avail >= need_total_bytes.saturating_add(K_MIN_MLOCK_HEADROOM_BYTES));
    if !mem_avail_ok {
        eprintln!(
            "engram: skipping mlock2(ONFAULT) for {:.2} GiB (need >= 64 GiB MemAvailable headroom) — continuing unlocked",
            (need_total_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
        return;
    }
    const MLOCK_ONFAULT: libc::c_uint = 0x01;
    let mut locked_bytes = 0u64;
    for &(addr, len) in regions {
        if addr == 0 || len == 0 {
            continue;
        }
        let rc = unsafe { libc::syscall(libc::SYS_mlock2, addr as *const libc::c_void, len, MLOCK_ONFAULT) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            eprintln!(
                "engram: mlock2(ONFAULT) failed for {:.2} GiB region ({err}) — continuing unlocked",
                (len as f64) / (1024.0 * 1024.0 * 1024.0)
            );
            return;
        }
        locked_bytes += len as u64;
    }
    eprintln!(
        "engram: mlock2(ONFAULT) locked {:.2} GiB ({} region(s))",
        (locked_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        regions.len()
    );
}

fn parse_node_avail_bytes(meminfo: &str) -> Option<u64> {
    let mut mem_free_kb: Option<u64> = None;
    let mut active_file_kb: Option<u64> = None;
    let mut inactive_file_kb: Option<u64> = None;
    let mut file_pages_kb: Option<u64> = None;
    for line in meminfo.lines() {
        let Some((lhs, rest)) = line.split_once(':') else {
            continue;
        };
        let key = lhs.trim();
        let Some(kb) = rest
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        if key.ends_with("MemFree") {
            mem_free_kb = Some(kb);
        } else if key.ends_with("Active(file)") {
            active_file_kb = Some(kb);
        } else if key.ends_with("Inactive(file)") {
            inactive_file_kb = Some(kb);
        } else if key.ends_with("FilePages") {
            file_pages_kb = Some(kb);
        }
    }
    let free = mem_free_kb?;
    let reclaimable = match (active_file_kb, inactive_file_kb) {
        (Some(a), Some(i)) => a.saturating_add(i),
        _ => file_pages_kb.unwrap_or(0),
    };
    free.saturating_add(reclaimable).checked_mul(1024)
}

fn node1_has_thp_pack_headroom(total_bytes: u64) -> bool {
    const K_HEADROOM: u64 = 48 * 1024 * 1024 * 1024;
    let Ok(text) = std::fs::read_to_string("/sys/devices/system/node/node1/meminfo") else {
        return false;
    };
    let Some(avail) = parse_node_avail_bytes(&text) else {
        return false;
    };
    avail >= total_bytes.saturating_add(K_HEADROOM)
}

fn alloc_packed_thp_slab(rows: usize, row_stride: usize, numa_node: Option<i32>) -> Option<PackedThpSlab> {
    const K_HUGE_2M: usize = 2 * 1024 * 1024;
    let raw_bytes = rows.checked_mul(row_stride)?;
    if raw_bytes == 0 {
        return None;
    }
    let len = (raw_bytes + K_HUGE_2M - 1) & !(K_HUGE_2M - 1);
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    let prot = libc::PROT_READ | libc::PROT_WRITE;
    let (ptr, alloc_len) = unsafe {
        let over_ptr = len
            .checked_add(K_HUGE_2M)
            .map(|l| libc::mmap(std::ptr::null_mut(), l, prot, flags, -1, 0))
            .unwrap_or(libc::MAP_FAILED);
        if over_ptr != libc::MAP_FAILED {
            let addr = over_ptr as usize;
            let aligned = (addr + K_HUGE_2M - 1) & !(K_HUGE_2M - 1);
            let prefix = aligned - addr;
            if prefix > 0 {
                libc::munmap(over_ptr, prefix);
            }
            let suffix = K_HUGE_2M - prefix;
            if suffix > 0 {
                libc::munmap((aligned + len) as *mut libc::c_void, suffix);
            }
            (aligned as *mut u8, len)
        } else {
            let base = libc::mmap(std::ptr::null_mut(), len, prot, flags, -1, 0);
            if base == libc::MAP_FAILED {
                return None;
            }
            (base as *mut u8, len)
        }
    };
    if let Some(node) = numa_node {
        unsafe {
            if aff_core::mbind_bind_node(ptr as *mut libc::c_void, alloc_len, node).is_err() {
                let _ = aff_core::mbind_preferred_node(ptr as *mut libc::c_void, alloc_len, node);
            }
        }
    }
    unsafe {
        libc::madvise(ptr as *mut libc::c_void, alloc_len, libc::MADV_HUGEPAGE);
    }
    Some(PackedThpSlab {
        ptr,
        len: alloc_len,
        rows,
        row_stride,
    })
}

fn engram_warm_thread_count() -> usize {
    if let Ok(v) = std::env::var("AFF_ENGRAM_WARM_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n > 0 {
                return n.clamp(1, 64);
            }
        }
    }
    let fast_startup = match std::env::var("AFF_FAST_STARTUP") {
        Ok(v) if !v.trim().is_empty() => v.trim() != "0",
        _ => true,
    };
    if fast_startup && aff_core::numa1_cpu_count() >= 24 {
        24
    } else {
        8
    }
}

fn pretouch_packed_thp_slab(slab: &PackedThpSlab, numa_node: Option<i32>, stop: Option<&AtomicBool>) {
    const K_TOUCH_CHUNK: usize = 64 * 1024 * 1024;
    const K_HUGE_2M: usize = 2 * 1024 * 1024;
    const MADV_POPULATE_WRITE: libc::c_int = 23;
    let n_chunks = slab.len.div_ceil(K_TOUCH_CHUNK);
    if n_chunks == 0 {
        return;
    }
    let n_workers = engram_warm_thread_count().min(n_chunks).max(1);
    let next_chunk = std::sync::atomic::AtomicUsize::new(0);
    let base_addr = slab.ptr as usize;
    let total_len = slab.len;

    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            let next_ref = &next_chunk;
            let _ = std::thread::Builder::new()
                .name("aff-engram-thp-touch".into())
                .spawn_scoped(scope, move || {
                    if numa_node == Some(1) {
                        let _ = aff_core::pin_thread_numa1();
                        let _ = aff_core::numa::set_thread_mempolicy_preferred(1);
                    }
                    loop {
                        if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                            break;
                        }
                        let cidx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if cidx >= n_chunks {
                            break;
                        }
                        let off = cidx * K_TOUCH_CHUNK;
                        let chunk_len = (total_len - off).min(K_TOUCH_CHUNK);
                        let ptr = (base_addr + off) as *mut u8;
                        let rc = unsafe {
                            libc::madvise(ptr as *mut libc::c_void, chunk_len, MADV_POPULATE_WRITE)
                        };
                        if rc != 0 {
                            let mut pos = 0usize;
                            while pos < chunk_len {
                                unsafe {
                                    std::ptr::write_volatile(ptr.add(pos), 0u8);
                                }
                                pos += K_HUGE_2M;
                            }
                        }
                    }
                });
        }
    });
}

fn pack_layer_thp(
    src: &LayerSource,
    layer_lock: &RwLock<EngramBacking>,
    stop: Option<&AtomicBool>,
    numa_node: Option<i32>,
) -> Result<(u64, usize), ()> {
    use std::sync::atomic::AtomicUsize;

    if stop.is_some_and(|s| s.load(Ordering::Acquire)) {
        return Err(());
    }
    let rows = src.rows as usize;
    let dim = src.dim;
    let nsc = src.nsc;
    let row_stride = dim + nsc;
    if rows == 0 {
        return Ok((0, 0));
    }
    if rows.checked_mul(dim) != Some(src.w_bytes as usize)
        || rows.checked_mul(nsc) != Some(src.s_bytes as usize)
    {
        return Err(());
    }

    let slab = alloc_packed_thp_slab(rows, row_stride, numa_node).ok_or(())?;
    pretouch_packed_thp_slab(&slab, numa_node, stop);
    if stop.is_some_and(|s| s.load(Ordering::Acquire)) {
        return Err(());
    }
    let c_path = CString::new(src.shard_path.as_os_str().as_bytes()).map_err(|_| ())?;
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
    if fd < 0 {
        return Err(());
    }

    struct FdGuard(libc::c_int);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.0);
            }
        }
    }
    let _fd_guard = FdGuard(fd);

    // Read scale tensor sequentially in bounded chunks, then drop file page cache behind it.
    let s_total = src.s_bytes as usize;
    let mut scale_buf = vec![0u8; s_total];
    const K_SCALE_CHUNK: usize = 16 * 1024 * 1024;
    let mut s_done = 0usize;
    while s_done < s_total {
        if stop.is_some_and(|s| s.load(Ordering::Acquire)) {
            return Err(());
        }
        let step = (s_total - s_done).min(K_SCALE_CHUNK);
        if pread_exact(
            fd,
            src.s_off + s_done as u64,
            &mut scale_buf[s_done..s_done + step],
        )
        .is_err()
        {
            return Err(());
        }
        s_done += step;
    }
    unsafe {
        libc::posix_fadvise(
            fd,
            src.s_off as libc::off_t,
            src.s_bytes as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }

    // Stream-pack weights in 64 MiB chunks across warm workers, interleaving [w[dim] | s[nsc]].
    const K_W_CHUNK: usize = 64 * 1024 * 1024;
    let chunk_rows = (K_W_CHUNK / dim).max(1);
    let n_chunks = rows.div_ceil(chunk_rows);
    let n_workers = engram_warm_thread_count().min(n_chunks).max(1);
    let next_chunk = AtomicUsize::new(0);
    let had_err = AtomicBool::new(false);
    let slab_addr = slab.ptr as usize;

    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            let next_ref = &next_chunk;
            let err_ref = &had_err;
            let scale_ref = &scale_buf;
            let _ = std::thread::Builder::new()
                .name("aff-engram-pack-w".into())
                .spawn_scoped(scope, move || {
                    if numa_node == Some(1) {
                        let _ = aff_core::pin_thread_numa1();
                        let _ = aff_core::numa::set_thread_mempolicy_preferred(1);
                    }
                    let mut w_buf = vec![0u8; chunk_rows * dim];
                    loop {
                        if err_ref.load(Ordering::Relaxed)
                            || stop.is_some_and(|s| s.load(Ordering::Relaxed))
                        {
                            break;
                        }
                        let cidx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if cidx >= n_chunks {
                            break;
                        }
                        let row0 = cidx * chunk_rows;
                        let r_cnt = (rows - row0).min(chunk_rows);
                        let chunk_off = src.w_off + (row0 * dim) as u64;
                        let chunk_len = r_cnt * dim;
                        if pread_exact(fd, chunk_off, &mut w_buf[..chunk_len]).is_err() {
                            err_ref.store(true, Ordering::Release);
                            break;
                        }
                        unsafe {
                            libc::posix_fadvise(
                                fd,
                                chunk_off as libc::off_t,
                                chunk_len as libc::off_t,
                                libc::POSIX_FADV_DONTNEED,
                            );
                        }
                        let dst_base = unsafe { (slab_addr as *mut u8).add(row0 * row_stride) };
                        for r in 0..r_cnt {
                            if (r & 4095) == 0 && stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                                return;
                            }
                            unsafe {
                                let dst_row = dst_base.add(r * row_stride);
                                std::ptr::copy_nonoverlapping(
                                    w_buf.as_ptr().add(r * dim),
                                    dst_row,
                                    dim,
                                );
                                std::ptr::copy_nonoverlapping(
                                    scale_ref.as_ptr().add((row0 + r) * nsc),
                                    dst_row.add(dim),
                                    nsc,
                                );
                            }
                        }
                    }
                });
        }
    });

    if had_err.load(Ordering::Acquire) || stop.is_some_and(|s| s.load(Ordering::Acquire)) {
        return Err(());
    }

    unsafe {
        let _ = libc::mprotect(slab.ptr as *mut libc::c_void, slab.len, libc::PROT_READ);
    }

    let packed_bytes = (rows * row_stride) as u64;
    let Ok(mut wg) = layer_lock.write() else {
        return Err(());
    };
    // Dropping the write guard releases the old EngramBacking::Mmap mapping so DONTNEED below
    // actually evicts clean file page cache pages from the shard.
    *wg = EngramBacking::PackedThp(slab);
    drop(wg);
    unsafe {
        let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    Ok((packed_bytes, n_workers))
}

fn pread_exact(fd: libc::c_int, mut off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let rc = unsafe {
            libc::pread(
                fd,
                buf[done..].as_mut_ptr() as *mut libc::c_void,
                buf.len() - done,
                off as libc::off_t,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short read",
            ));
        }
        done += rc as usize;
        off += rc as u64;
    }
    Ok(())
}

fn validate_safetensors_table(
    shard_str: &str,
    hdr_len: u64,
    hdr_bytes: &[u8],
    t: &EngramTable,
) -> Result<(), EngramError> {
    let map: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(hdr_bytes)
        .map_err(|e| {
            EngramError::Format(format!("{shard_str}: invalid safetensors JSON header: {e}"))
        })?;
    let base = 8u64 + hdr_len;
    let mut found_w = false;
    let mut found_s = false;
    for (key, val) in map {
        if key == "__metadata__" {
            continue;
        }
        let Some(obj) = val.as_object() else {
            continue;
        };
        let Some(dtype) = obj.get("dtype").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(offs) = obj.get("data_offsets").and_then(|v| v.as_array()) else {
            continue;
        };
        if offs.len() != 2 {
            continue;
        }
        let (Some(a), Some(b)) = (offs[0].as_u64(), offs[1].as_u64()) else {
            continue;
        };
        if b < a {
            continue;
        }
        let Some(abs_off) = base.checked_add(a) else {
            continue;
        };
        let len = b - a;
        if abs_off == t.w_off && len == t.w_bytes {
            if dtype != "F8_E4M3" {
                return Err(EngramError::Format(format!(
                    "{shard_str}: weight tensor {key} has dtype {dtype}, expected F8_E4M3"
                )));
            }
            found_w = true;
        }
        if abs_off == t.s_off && len == t.s_bytes {
            if dtype != "F8_E8M0" {
                return Err(EngramError::Format(format!(
                    "{shard_str}: scale tensor {key} has dtype {dtype}, expected F8_E8M0"
                )));
            }
            found_s = true;
        }
    }
    if !found_w {
        return Err(EngramError::Format(format!(
            "{shard_str}: no F8_E4M3 tensor at offset {} len {}",
            t.w_off, t.w_bytes
        )));
    }
    if !found_s {
        return Err(EngramError::Format(format!(
            "{shard_str}: no F8_E8M0 tensor at offset {} len {}",
            t.s_off, t.s_bytes
        )));
    }
    Ok(())
}

const K_PREFETCH_AHEAD: usize = 3;

/// Mmapped or NUMA-1 2 MiB THP-packed checkpoint shard tables for Engram lookups.
pub struct EngramTables {
    consts: Option<Arc<EngramConsts>>,
    layers: Vec<Arc<RwLock<EngramBacking>>>,
    sources: Vec<LayerSource>,
    bytes: u64,
    warm_stop: Arc<AtomicBool>,
    warm_active: Arc<AtomicBool>,
    warm_started: AtomicBool,
    warm_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

// SAFETY: Backing storages are immutable after construction/swap and synchronized via `RwLock`.
unsafe impl Send for EngramTables {}
unsafe impl Sync for EngramTables {}

impl Drop for EngramTables {
    fn drop(&mut self) {
        self.warm_stop.store(true, Ordering::Release);
        if let Ok(mut g) = self.warm_handle.lock() {
            if let Some(h) = g.take() {
                let _ = h.join();
            }
        }
    }
}

impl EngramTables {
    pub fn open<P: AsRef<Path>>(consts: Arc<EngramConsts>, dir: P) -> Result<Self, EngramError> {
        if consts.tables.is_empty() {
            return Err(EngramError::Format(
                "this engram file carries no table locations (re-run engram_prep.py)".into(),
            ));
        }
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            return Err(EngramError::Format("invalid system page size".into()));
        }
        let page_u64 = page as u64;
        let dir_p = dir.as_ref();
        let mut layers = Vec::with_capacity(consts.n_layer as usize);
        let mut sources = Vec::with_capacity(consts.n_layer as usize);
        let mut total_bytes = 0u64;
        let dim = consts.head_dim as usize;
        let nsc = dim / 32;

        for l in 0..consts.n_layer as usize {
            let t = &consts.tables[l];
            let shard_path = dir_p.join(&t.shard);
            let shard_str = shard_path.to_string_lossy().into_owned();
            let c_path = CString::new(shard_path.as_os_str().as_bytes())
                .map_err(|_| EngramError::Format(format!("invalid path: {shard_str}")))?;
            let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
            if fd < 0 {
                return Err(EngramError::Io {
                    path: shard_str,
                    source: std::io::Error::last_os_error(),
                });
            }
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut st) } != 0 {
                let err = std::io::Error::last_os_error();
                unsafe { libc::close(fd) };
                return Err(EngramError::Io {
                    path: shard_str,
                    source: err,
                });
            }
            let file_size = st.st_size as u64;
            let w_end = t.w_off.checked_add(t.w_bytes);
            let s_end = t.s_off.checked_add(t.s_bytes);
            if w_end.is_none_or(|e| e > file_size) || s_end.is_none_or(|e| e > file_size) {
                unsafe { libc::close(fd) };
                return Err(EngramError::Format(format!(
                    "{shard_str} is shorter than the table it is supposed to hold"
                )));
            }

            let is_st_ext = t.shard.ends_with(".safetensors");
            if is_st_ext && file_size < 9 {
                unsafe { libc::close(fd) };
                return Err(EngramError::Format(format!(
                    "{shard_str}: truncated safetensors header"
                )));
            }
            if file_size >= 9 {
                let mut prefix = [0u8; 9];
                if let Err(e) = pread_exact(fd, 0, &mut prefix) {
                    unsafe { libc::close(fd) };
                    return Err(EngramError::Io {
                        path: shard_str,
                        source: e,
                    });
                }
                let hdr_len = u64::from_le_bytes(prefix[..8].try_into().unwrap());
                const K_MAX_ST_HDR: u64 = 256 * 1024 * 1024;
                let hdr_fits = (2..=K_MAX_ST_HDR).contains(&hdr_len)
                    && 8u64.checked_add(hdr_len).is_some_and(|e| e <= file_size);
                if is_st_ext {
                    if prefix[8] != b'{' || !hdr_fits {
                        unsafe { libc::close(fd) };
                        return Err(EngramError::Format(format!(
                            "{shard_str}: invalid safetensors header"
                        )));
                    }
                    let mut hdr_buf = vec![0u8; hdr_len as usize];
                    if let Err(e) = pread_exact(fd, 8, &mut hdr_buf) {
                        unsafe { libc::close(fd) };
                        return Err(EngramError::Io {
                            path: shard_str,
                            source: e,
                        });
                    }
                    if let Err(e) = validate_safetensors_table(&shard_str, hdr_len, &hdr_buf, t) {
                        unsafe { libc::close(fd) };
                        return Err(e);
                    }
                } else if prefix[8] == b'{' && hdr_fits {
                    let mut hdr_buf = vec![0u8; hdr_len as usize];
                    if pread_exact(fd, 8, &mut hdr_buf).is_ok()
                        && serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(
                            &hdr_buf,
                        )
                        .is_ok()
                    {
                        if let Err(e) = validate_safetensors_table(&shard_str, hdr_len, &hdr_buf, t)
                        {
                            unsafe { libc::close(fd) };
                            return Err(e);
                        }
                    }
                }
            }

            let map_one = |off: u64, len: u64| -> Option<(*mut libc::c_void, usize, *const u8)> {
                let lo = off & !(page_u64 - 1);
                let blen = (off - lo + len) as usize;
                let base = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        blen,
                        libc::PROT_READ,
                        libc::MAP_PRIVATE | libc::MAP_NORESERVE,
                        fd,
                        lo as libc::off_t,
                    )
                };
                if base == libc::MAP_FAILED {
                    return None;
                }
                unsafe {
                    libc::madvise(base, blen, libc::MADV_RANDOM);
                }
                let ptr = unsafe { (base as *const u8).add((off - lo) as usize) };
                Some((base, blen, ptr))
            };

            let w_mapped = map_one(t.w_off, t.w_bytes);
            let s_mapped = map_one(t.s_off, t.s_bytes);
            unsafe { libc::close(fd) };

            match (w_mapped, s_mapped) {
                (Some((wbase, wlen, w)), Some((sbase, slen, s))) => {
                    total_bytes += t.w_bytes + t.s_bytes;
                    layers.push(Arc::new(RwLock::new(EngramBacking::Mmap(MappedLayer {
                        w,
                        s,
                        wbase,
                        sbase,
                        wlen,
                        slen,
                        rows: consts.rows[l],
                    }))));
                    sources.push(LayerSource {
                        shard_path,
                        w_off: t.w_off,
                        s_off: t.s_off,
                        w_bytes: t.w_bytes,
                        s_bytes: t.s_bytes,
                        rows: consts.rows[l],
                        dim,
                        nsc,
                    });
                }
                (w_opt, s_opt) => {
                    unsafe {
                        if let Some((b, len, _)) = w_opt {
                            libc::munmap(b, len);
                        }
                        if let Some((b, len, _)) = s_opt {
                            libc::munmap(b, len);
                        }
                    }
                    return Err(EngramError::Format(format!(
                        "cannot map the engram table in {shard_str}"
                    )));
                }
            }
        }

        Ok(Self {
            consts: Some(consts),
            layers,
            sources,
            bytes: total_bytes,
            warm_stop: Arc::new(AtomicBool::new(false)),
            warm_active: Arc::new(AtomicBool::new(false)),
            warm_started: AtomicBool::new(false),
            warm_handle: Mutex::new(None),
        })
    }

    #[cfg(test)]
    fn pack_layer_thp_for_test(&self, layer: usize) -> Result<(), ()> {
        let src = self.sources.get(layer).ok_or(())?;
        let lock = self.layers.get(layer).ok_or(())?;
        pack_layer_thp(src, lock, None, None).map(|_| ())
    }

    pub fn start_background_warm_numa1(&self) {
        if !engram_warm_env_enabled() || self.layers.is_empty() {
            return;
        }
        if !Path::new("/sys/devices/system/node/node1").exists() {
            return;
        }
        let Ok(mut guard) = self.warm_handle.lock() else {
            return;
        };
        if self.warm_started.swap(true, Ordering::AcqRel) {
            return;
        }

        let layers = self.layers.clone();
        let sources = self.sources.clone();
        let total_bytes = self.bytes;
        let stop = Arc::clone(&self.warm_stop);
        let active = Arc::clone(&self.warm_active);
        active.store(true, Ordering::Release);

        match std::thread::Builder::new()
            .name("aff-engram-warm".into())
            .spawn(move || {
                use std::sync::atomic::{AtomicU64, AtomicUsize};

                let t0 = Instant::now();
                let _ = aff_core::pin_thread_numa1();
                let _ = aff_core::numa::set_thread_mempolicy_preferred(1);

                let try_thp_pack =
                    engram_thp_pack_env_enabled() && node1_has_thp_pack_headroom(total_bytes);

                let mut packed_bytes_total = 0u64;
                let mut pack_workers = 0usize;
                let mut fallback_from = 0usize;

                if try_thp_pack {
                    let mut all_packed = true;
                    for (li, (src, layer_lock)) in sources.iter().zip(layers.iter()).enumerate() {
                        if stop.load(Ordering::Acquire) {
                            active.store(false, Ordering::Release);
                            return;
                        }
                        match pack_layer_thp(src, layer_lock, Some(&stop), Some(1)) {
                            Ok((b, nw)) => {
                                packed_bytes_total += b;
                                pack_workers = pack_workers.max(nw);
                            }
                            Err(()) => {
                                if stop.load(Ordering::Acquire) {
                                    active.store(false, Ordering::Release);
                                    return;
                                }
                                fallback_from = li;
                                all_packed = false;
                                break;
                            }
                        }
                    }
                    if all_packed {
                        let mut thp_regions: Vec<(usize, usize)> = Vec::with_capacity(layers.len());
                        for layer_lock in &layers {
                            if let Ok(rg) = layer_lock.read() {
                                if let EngramBacking::PackedThp(slab) = &*rg {
                                    thp_regions.push((slab.ptr as usize, slab.len));
                                }
                            }
                        }
                        mlock_engram_regions(&thp_regions, total_bytes);
                        active.store(false, Ordering::Release);
                        eprintln!(
                            "engram: background NUMA-1 warm complete ({:.2} GiB packed 2MiB THP in {:.2}s, {} threads)",
                            (packed_bytes_total as f64) / (1024.0 * 1024.0 * 1024.0),
                            t0.elapsed().as_secs_f64(),
                            pack_workers.max(1)
                        );
                        return;
                    }
                }

                // Fallback: MADV_WILLNEED + page-touch warm on remaining Mmap layers.
                let mut regions: Vec<(usize, usize)> = Vec::new();
                for layer_lock in layers.iter().skip(fallback_from) {
                    if let Ok(rg) = layer_lock.read() {
                        if let EngramBacking::Mmap(m) = &*rg {
                            if m.wlen > 0 {
                                regions.push((m.wbase as usize, m.wlen));
                            }
                            if m.slen > 0 {
                                regions.push((m.sbase as usize, m.slen));
                            }
                        }
                    }
                }
                if regions.is_empty() {
                    active.store(false, Ordering::Release);
                    return;
                }
                for &(addr, len) in &regions {
                    if stop.load(Ordering::Acquire) {
                        active.store(false, Ordering::Release);
                        return;
                    }
                    let _ = unsafe {
                        aff_core::mbind_preferred_node(addr as *mut libc::c_void, len, 1)
                    };
                }
                mlock_engram_regions(&regions, total_bytes);
                const K_CHUNK: usize = 64 * 1024 * 1024;
                let mut chunks: Vec<(usize, usize)> = Vec::new();
                for &(addr, len) in &regions {
                    let mut pos = 0usize;
                    while pos < len {
                        let chunk_len = (len - pos).min(K_CHUNK);
                        chunks.push((addr + pos, chunk_len));
                        pos += chunk_len;
                    }
                }
                let n_workers = engram_warm_thread_count().min(chunks.len()).max(1);
                let next_idx = AtomicUsize::new(0);
                let warmed_bytes = AtomicU64::new(0);
                let layers_ref = &layers;
                std::thread::scope(|scope| {
                    for _ in 0..n_workers {
                        let chunks_ref = &chunks;
                        let next_ref = &next_idx;
                        let warmed_ref = &warmed_bytes;
                        let stop_ref = &stop;
                        let _ = std::thread::Builder::new()
                            .name("aff-engram-warm-w".into())
                            .spawn_scoped(scope, move || {
                                let _ = aff_core::pin_thread_numa1();
                                let _ = aff_core::numa::set_thread_mempolicy_preferred(1);
                                loop {
                                    if stop_ref.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                    let Some(&(chunk_addr, chunk_len)) = chunks_ref.get(idx) else {
                                        break;
                                    };
                                    // Hold read locks briefly? Mmap regions from fallback_from.. are never swapped while here.
                                    let _ = layers_ref;
                                    let chunk_ptr = chunk_addr as *const u8;
                                    unsafe {
                                        libc::madvise(
                                            chunk_ptr as *mut libc::c_void,
                                            chunk_len,
                                            libc::MADV_WILLNEED,
                                        );
                                    }
                                    let mut off = 0usize;
                                    let mut pages = 0usize;
                                    while off < chunk_len {
                                        if pages & 1023 == 0 && stop_ref.load(Ordering::Relaxed) {
                                            return;
                                        }
                                        let _ = unsafe { std::ptr::read_volatile(chunk_ptr.add(off)) };
                                        off += 4096;
                                        pages += 1;
                                    }
                                    warmed_ref.fetch_add(chunk_len as u64, Ordering::Relaxed);
                                }
                            });
                    }
                });
                let stopped = stop.load(Ordering::Acquire);
                active.store(false, Ordering::Release);
                if !stopped {
                    let total_warmed = warmed_bytes.load(Ordering::Relaxed);
                    eprintln!(
                        "engram: background NUMA-1 warm complete ({:.2} GiB in {:.2}s, {} threads)",
                        (total_warmed as f64) / (1024.0 * 1024.0 * 1024.0),
                        t0.elapsed().as_secs_f64(),
                        n_workers
                    );
                }
            }) {
            Ok(h) => {
                *guard = Some(h);
            }
            Err(_) => {
                self.warm_active.store(false, Ordering::Release);
                self.warm_started.store(false, Ordering::Release);
            }
        }
    }

    #[inline]
    pub fn is_warm_active(&self) -> bool {
        self.warm_active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn ready(&self) -> bool {
        self.consts.is_some()
    }

    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[inline]
    pub fn has_mxfp8(&self, layer: u32) -> bool {
        let Some(c) = &self.consts else {
            return false;
        };
        let li = layer as usize;
        if li >= self.layers.len() || !c.head_dim.is_multiple_of(32) {
            return false;
        }
        let Ok(rg) = self.layers[li].read() else {
            return false;
        };
        match &*rg {
            EngramBacking::Mmap(m) => !m.w.is_null() && !m.s.is_null(),
            EngramBacking::PackedThp(p) => !p.ptr.is_null(),
        }
    }

    #[inline]
    pub fn raw_mxfp8_stride(&self) -> u32 {
        let Some(c) = &self.consts else {
            return 0;
        };
        if !c.head_dim.is_multiple_of(32) {
            return 0;
        }
        let in_dim = c.n_cols * c.head_dim;
        in_dim + in_dim / 32
    }

    /// Dequantized lookup for one position (`n_cols * head_dim` floats).
    pub fn gather(&self, layer: u32, ids: &[i64], out: &mut [f32]) {
        let Some(c) = &self.consts else {
            return;
        };
        let li = layer as usize;
        if li >= self.layers.len() {
            return;
        }
        let dim = c.head_dim as usize;
        let nsc = dim / 32;
        let n_cols = c.n_cols as usize;
        if ids.len() < n_cols || out.len() < n_cols * dim {
            return;
        }
        let Ok(rg) = self.layers[li].read() else {
            return;
        };
        for col in 0..n_cols {
            let dst = &mut out[col * dim..(col + 1) * dim];
            let id = ids[col];
            let (w, sc) = match &*rg {
                EngramBacking::Mmap(m) => {
                    if id < 0 || (id as u64) >= m.rows {
                        dst.fill(0.0);
                        continue;
                    }
                    let row = id as usize;
                    unsafe {
                        (
                            std::slice::from_raw_parts(m.w.add(row * dim), dim),
                            std::slice::from_raw_parts(m.s.add(row * nsc), nsc),
                        )
                    }
                }
                EngramBacking::PackedThp(p) => {
                    if id < 0 || (id as usize) >= p.rows {
                        dst.fill(0.0);
                        continue;
                    }
                    let row_ptr = unsafe { p.ptr.add((id as usize) * p.row_stride) };
                    unsafe {
                        (
                            std::slice::from_raw_parts(row_ptr, dim),
                            std::slice::from_raw_parts(row_ptr.add(dim), nsc),
                        )
                    }
                }
            };
            for b in 0..nsc {
                let s = if sc[b] == 0xFF {
                    0.0f32
                } else {
                    e8m0_to_float(sc[b])
                };
                for i in 0..32 {
                    dst[b * 32 + i] = fp8_e4m3_to_float(w[b * 32 + i]) * s;
                }
            }
        }
    }

    /// Raw MXFP8 lookup for one position (`raw_mxfp8_stride()` bytes).
    pub fn gather_mxfp8(&self, layer: u32, ids: &[i64], dst: &mut [u8]) {
        self.gather_mxfp8_batch(layer, ids, 1, dst);
    }

    /// Strided raw MXFP8 gather walking all `n_tokens * n_cols` lookups as one continuous prefetch stream.
    ///
    /// For token `t` in `0..n_tokens`, reads `n_cols` IDs starting at `ids[t * id_tok_stride]`,
    /// writing `[w[n_cols * head_dim] | scale[n_cols * head_dim / 32]]` per token into `out`.
    pub fn gather_mxfp8_strided(
        &self,
        ids: &[i64],
        id_tok_stride: usize,
        layer_slot: usize,
        n_tokens: usize,
        out: &mut [u8],
    ) {
        let Some(c) = &self.consts else {
            return;
        };
        if layer_slot >= self.layers.len() || !c.head_dim.is_multiple_of(32) || n_tokens == 0 {
            return;
        }
        let dim = c.head_dim as usize;
        let nsc = dim / 32;
        let n_cols = c.n_cols as usize;
        let in_dim = n_cols * dim;
        let s_total = n_cols * nsc;
        let out_tok_stride = in_dim + s_total;
        if out.len() < n_tokens * out_tok_stride {
            return;
        }
        let Ok(rg) = self.layers[layer_slot].read() else {
            return;
        };
        let ids_ok = (n_tokens - 1)
            .checked_mul(id_tok_stride)
            .and_then(|x| x.checked_add(n_cols))
            .is_some_and(|need| ids.len() >= need);

        let fill_dead = |buf: &mut [u8]| {
            for t in 0..n_tokens {
                let tok_dst = &mut buf[t * out_tok_stride..(t + 1) * out_tok_stride];
                tok_dst[..in_dim].fill(0x00);
                tok_dst[in_dim..out_tok_stride].fill(0xFF);
            }
        };

        if !ids_ok {
            fill_dead(out);
            return;
        }

        let isa = active_cpu_isa();
        match &*rg {
            EngramBacking::PackedThp(p) => {
                if p.ptr.is_null() {
                    fill_dead(out);
                    return;
                }
                dispatch_strided::<true>(
                    p.ptr,
                    std::ptr::null(),
                    p.rows as u64,
                    p.row_stride,
                    ids.as_ptr(),
                    id_tok_stride,
                    n_tokens,
                    n_cols,
                    dim,
                    nsc,
                    out.as_mut_ptr(),
                    out_tok_stride,
                    isa,
                );
            }
            EngramBacking::Mmap(m) => {
                if m.w.is_null() || m.s.is_null() {
                    fill_dead(out);
                    return;
                }
                dispatch_strided::<false>(
                    m.w,
                    m.s,
                    m.rows,
                    dim,
                    ids.as_ptr(),
                    id_tok_stride,
                    n_tokens,
                    n_cols,
                    dim,
                    nsc,
                    out.as_mut_ptr(),
                    out_tok_stride,
                    isa,
                );
            }
        }
    }

    /// Rayon-parallel `(token, col)` raw MXFP8 gather capped at AVX2 (never AVX-512).
    pub fn gather_mxfp8_batch(
        &self,
        layer: u32,
        ids: &[i64],
        n_tokens: usize,
        dst: &mut [u8],
    ) {
        let Some(c) = &self.consts else {
            return;
        };
        let li = layer as usize;
        if li >= self.layers.len() || !c.head_dim.is_multiple_of(32) || n_tokens == 0 {
            return;
        }
        let dim = c.head_dim as usize;
        let nsc = dim / 32;
        let n_cols = c.n_cols as usize;
        let in_dim = n_cols * dim;
        let s_total = n_cols * nsc;
        let stride = in_dim + s_total;
        if dst.len() < n_tokens * stride {
            return;
        }

        let total_cols = n_tokens * n_cols;
        if total_cols < 48 || rayon::current_thread_index().is_some() {
            self.gather_mxfp8_strided(ids, n_cols, li, n_tokens, dst);
            return;
        }

        let Ok(rg) = self.layers[li].read() else {
            return;
        };
        if ids.len() < n_tokens * n_cols {
            for t in 0..n_tokens {
                let tok_dst = &mut dst[t * stride..(t + 1) * stride];
                tok_dst[..in_dim].fill(0x00);
                tok_dst[in_dim..stride].fill(0xFF);
            }
            return;
        }

        let (is_packed, mw, ms, mrows, row_stride) = match &*rg {
            EngramBacking::PackedThp(p) => {
                if p.ptr.is_null() {
                    for t in 0..n_tokens {
                        let tok_dst = &mut dst[t * stride..(t + 1) * stride];
                        tok_dst[..in_dim].fill(0x00);
                        tok_dst[in_dim..stride].fill(0xFF);
                    }
                    return;
                }
                (true, p.ptr as usize, 0usize, p.rows as u64, p.row_stride)
            }
            EngramBacking::Mmap(m) => {
                if m.w.is_null() || m.s.is_null() {
                    for t in 0..n_tokens {
                        let tok_dst = &mut dst[t * stride..(t + 1) * stride];
                        tok_dst[..in_dim].fill(0x00);
                        tok_dst[in_dim..stride].fill(0xFF);
                    }
                    return;
                }
                (false, m.w as usize, m.s as usize, m.rows, dim)
            }
        };

        let isa = active_cpu_isa();

        // Parallelize across `(token, col)` chunks while keeping each chunk contiguous inside one token.
        let chunk_cols = 8usize.min(n_cols).max(1);
        let chunks_per_tok = n_cols.div_ceil(chunk_cols);
        let total_tasks = n_tokens * chunks_per_tok;

        #[derive(Clone, Copy)]
        struct SendDst(*mut u8);
        unsafe impl Send for SendDst {}
        unsafe impl Sync for SendDst {}
        let dst_ptr = SendDst(dst.as_mut_ptr());

        #[derive(Clone, Copy)]
        struct SendIds(*const i64);
        unsafe impl Send for SendIds {}
        unsafe impl Sync for SendIds {}
        let ids_ptr = SendIds(ids.as_ptr());

        (0..total_tasks).into_par_iter().for_each(|task| {
            let t = task / chunks_per_tok;
            let ci = task % chunks_per_tok;
            let col0 = ci * chunk_cols;
            let count = (n_cols - col0).min(chunk_cols);
            let _keep_ptr = &dst_ptr;
            let _keep_ids = &ids_ptr;
            unsafe {
                let tok_dst = dst_ptr.0.add(t * stride);
                let w_dst = tok_dst.add(col0 * dim);
                let s_dst = tok_dst.add(in_dim + col0 * nsc);
                let t_ids = ids_ptr.0.add(t * n_cols + col0);
                if is_packed {
                    dispatch_cols::<true>(
                        mw as *const u8,
                        std::ptr::null(),
                        mrows,
                        row_stride,
                        t_ids,
                        count,
                        dim,
                        nsc,
                        w_dst,
                        s_dst,
                        isa,
                    );
                } else {
                    dispatch_cols::<false>(
                        mw as *const u8,
                        ms as *const u8,
                        mrows,
                        dim,
                        t_ids,
                        count,
                        dim,
                        nsc,
                        w_dst,
                        s_dst,
                        isa,
                    );
                }
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_strided<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    id_tok_stride: usize,
    n_tokens: usize,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    out: *mut u8,
    out_tok_stride: usize,
    isa: CpuIsa,
) {
    unsafe {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            if isa >= CpuIsa::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
                gather_strided_avx2::<PACKED>(
                    mw,
                    ms,
                    mrows,
                    row_stride,
                    ids,
                    id_tok_stride,
                    n_tokens,
                    n_cols,
                    dim,
                    nsc,
                    out,
                    out_tok_stride,
                );
                return;
            }
            if isa >= CpuIsa::Avx1 && std::arch::is_x86_feature_detected!("avx") {
                gather_strided_avx1::<PACKED>(
                    mw,
                    ms,
                    mrows,
                    row_stride,
                    ids,
                    id_tok_stride,
                    n_tokens,
                    n_cols,
                    dim,
                    nsc,
                    out,
                    out_tok_stride,
                );
                return;
            }
        }
        let _ = isa;
        gather_strided_scalar::<PACKED>(
            mw,
            ms,
            mrows,
            row_stride,
            ids,
            id_tok_stride,
            n_tokens,
            n_cols,
            dim,
            nsc,
            out,
            out_tok_stride,
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_cols<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    w_base: *mut u8,
    s_base: *mut u8,
    isa: CpuIsa,
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if isa >= CpuIsa::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
            gather_mxfp8_avx2::<PACKED>(
                mw, ms, mrows, row_stride, ids, n_cols, dim, nsc, w_base, s_base,
            );
            return;
        }
        if isa >= CpuIsa::Avx1 && std::arch::is_x86_feature_detected!("avx") {
            gather_mxfp8_avx1::<PACKED>(
                mw, ms, mrows, row_stride, ids, n_cols, dim, nsc, w_base, s_base,
            );
            return;
        }
    }
    let _ = isa;
    gather_mxfp8_scalar::<PACKED>(
        mw, ms, mrows, row_stride, ids, n_cols, dim, nsc, w_base, s_base,
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(always)]
unsafe fn prefetch_row<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    dim: usize,
    nsc: usize,
    pid: i64,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    if pid >= 0 && (pid as u64) < mrows {
        if PACKED {
            let p = mw.add((pid as usize) * row_stride) as *const i8;
            let mut off = 0usize;
            while off < row_stride {
                _mm_prefetch(p.add(off), _MM_HINT_T0);
                off += 64;
            }
            if row_stride > 0 {
                _mm_prefetch(p.add(row_stride - 1), _MM_HINT_T0);
            }
        } else {
            let pw = mw.add((pid as usize) * dim) as *const i8;
            let mut off = 0usize;
            while off < dim {
                _mm_prefetch(pw.add(off), _MM_HINT_T0);
                off += 64;
            }
            if dim > 0 {
                _mm_prefetch(pw.add(dim - 1), _MM_HINT_T0);
            }
            let ps = ms.add((pid as usize) * nsc) as *const i8;
            let mut soff = 0usize;
            while soff < nsc {
                _mm_prefetch(ps.add(soff), _MM_HINT_T0);
                soff += 64;
            }
            if nsc > 1 {
                _mm_prefetch(ps.add(nsc - 1), _MM_HINT_T0);
            }
        }
    }
}

#[inline(always)]
unsafe fn src_ptrs<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    row_stride: usize,
    dim: usize,
    nsc: usize,
    id: i64,
) -> (*const u8, *const u8) {
    if PACKED {
        let p = mw.add((id as usize) * row_stride);
        (p, p.add(dim))
    } else {
        (mw.add((id as usize) * dim), ms.add((id as usize) * nsc))
    }
}

#[inline(always)]
unsafe fn copy_bytes_baseline(src: *const u8, dst: *mut u8, n: usize) {
    if n == 256 {
        let v = std::ptr::read_unaligned(src as *const [u64; 32]);
        std::ptr::write_unaligned(dst as *mut [u64; 32], v);
    } else if n == 8 {
        let v = std::ptr::read_unaligned(src as *const u64);
        std::ptr::write_unaligned(dst as *mut u64, v);
    } else {
        std::ptr::copy_nonoverlapping(src, dst, n);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gather_mxfp8_scalar<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    w_base: *mut u8,
    s_base: *mut u8,
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        let prime_n = K_PREFETCH_AHEAD.min(n_cols);
        for k in 0..prime_n {
            prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, *ids.add(k));
        }
        for col in 0..n_cols {
            if col + K_PREFETCH_AHEAD < n_cols {
                prefetch_row::<PACKED>(
                    mw,
                    ms,
                    mrows,
                    row_stride,
                    dim,
                    nsc,
                    *ids.add(col + K_PREFETCH_AHEAD),
                );
            }
            let w_dst = w_base.add(col * dim);
            let s_dst = s_base.add(col * nsc);
            let id = *ids.add(col);
            if id < 0 || (id as u64) >= mrows {
                std::ptr::write_bytes(w_dst, 0x00, dim);
                std::ptr::write_bytes(s_dst, 0xFF, nsc);
                continue;
            }
            let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
            copy_bytes_baseline(w_src, w_dst, dim);
            copy_bytes_baseline(s_src, s_dst, nsc);
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    for col in 0..n_cols {
        let w_dst = w_base.add(col * dim);
        let s_dst = s_base.add(col * nsc);
        let id = *ids.add(col);
        if id < 0 || (id as u64) >= mrows {
            std::ptr::write_bytes(w_dst, 0x00, dim);
            std::ptr::write_bytes(s_dst, 0xFF, nsc);
            continue;
        }
        let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
        copy_bytes_baseline(w_src, w_dst, dim);
        copy_bytes_baseline(s_src, s_dst, nsc);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gather_strided_scalar<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    id_tok_stride: usize,
    n_tokens: usize,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    out: *mut u8,
    out_tok_stride: usize,
) {
    let in_dim = n_cols * dim;
    let total = n_tokens * n_cols;
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        let prime_n = K_PREFETCH_AHEAD.min(total);
        for p in 0..prime_n {
            let pt = p / n_cols;
            let pc = p % n_cols;
            let pid = *ids.add(pt * id_tok_stride + pc);
            prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, pid);
        }
        let mut pf_t = if K_PREFETCH_AHEAD < total {
            K_PREFETCH_AHEAD / n_cols
        } else {
            n_tokens
        };
        let mut pf_col = if K_PREFETCH_AHEAD < total {
            K_PREFETCH_AHEAD % n_cols
        } else {
            0
        };
        for t in 0..n_tokens {
            let tok_ids = ids.add(t * id_tok_stride);
            let tok_w = out.add(t * out_tok_stride);
            let tok_s = tok_w.add(in_dim);
            for col in 0..n_cols {
                if pf_t < n_tokens {
                    let pid = *ids.add(pf_t * id_tok_stride + pf_col);
                    prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, pid);
                    pf_col += 1;
                    if pf_col == n_cols {
                        pf_col = 0;
                        pf_t += 1;
                    }
                }
                let w_dst = tok_w.add(col * dim);
                let s_dst = tok_s.add(col * nsc);
                let id = *tok_ids.add(col);
                if id < 0 || (id as u64) >= mrows {
                    std::ptr::write_bytes(w_dst, 0x00, dim);
                    std::ptr::write_bytes(s_dst, 0xFF, nsc);
                    continue;
                }
                let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
                copy_bytes_baseline(w_src, w_dst, dim);
                copy_bytes_baseline(s_src, s_dst, nsc);
            }
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    for t in 0..n_tokens {
        let tok_ids = ids.add(t * id_tok_stride);
        let tok_w = out.add(t * out_tok_stride);
        let tok_s = tok_w.add(in_dim);
        for col in 0..n_cols {
            let w_dst = tok_w.add(col * dim);
            let s_dst = tok_s.add(col * nsc);
            let id = *tok_ids.add(col);
            if id < 0 || (id as u64) >= mrows {
                std::ptr::write_bytes(w_dst, 0x00, dim);
                std::ptr::write_bytes(s_dst, 0xFF, nsc);
                continue;
            }
            let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
            copy_bytes_baseline(w_src, w_dst, dim);
            copy_bytes_baseline(s_src, s_dst, nsc);
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_mxfp8_avx1<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    w_base: *mut u8,
    s_base: *mut u8,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let prime_n = K_PREFETCH_AHEAD.min(n_cols);
    for k in 0..prime_n {
        prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, *ids.add(k));
    }
    let vzero = _mm256_setzero_ps();
    for col in 0..n_cols {
        if col + K_PREFETCH_AHEAD < n_cols {
            prefetch_row::<PACKED>(
                mw,
                ms,
                mrows,
                row_stride,
                dim,
                nsc,
                *ids.add(col + K_PREFETCH_AHEAD),
            );
        }
        let w_dst = w_base.add(col * dim);
        let s_dst = s_base.add(col * nsc);
        let id = *ids.add(col);
        if id < 0 || (id as u64) >= mrows {
            let mut off = 0usize;
            while off + 32 <= dim {
                _mm256_storeu_ps(w_dst.add(off) as *mut f32, vzero);
                off += 32;
            }
            if off < dim {
                std::ptr::write_bytes(w_dst.add(off), 0x00, dim - off);
            }
            std::ptr::write_bytes(s_dst, 0xFF, nsc);
            continue;
        }
        let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
        let mut off = 0usize;
        while off + 32 <= dim {
            let v = _mm256_loadu_ps(w_src.add(off) as *const f32);
            _mm256_storeu_ps(w_dst.add(off) as *mut f32, v);
            off += 32;
        }
        if off < dim {
            std::ptr::copy_nonoverlapping(w_src.add(off), w_dst.add(off), dim - off);
        }
        if nsc == 8 {
            let sv = std::ptr::read_unaligned(s_src as *const u64);
            std::ptr::write_unaligned(s_dst as *mut u64, sv);
        } else {
            std::ptr::copy_nonoverlapping(s_src, s_dst, nsc);
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_strided_avx1<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    id_tok_stride: usize,
    n_tokens: usize,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    out: *mut u8,
    out_tok_stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let in_dim = n_cols * dim;
    let total = n_tokens * n_cols;
    let prime_n = K_PREFETCH_AHEAD.min(total);
    for p in 0..prime_n {
        let pt = p / n_cols;
        let pc = p % n_cols;
        let pid = *ids.add(pt * id_tok_stride + pc);
        prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, pid);
    }
    let mut pf_t = if K_PREFETCH_AHEAD < total {
        K_PREFETCH_AHEAD / n_cols
    } else {
        n_tokens
    };
    let mut pf_col = if K_PREFETCH_AHEAD < total {
        K_PREFETCH_AHEAD % n_cols
    } else {
        0
    };
    let vzero = _mm256_setzero_ps();
    for t in 0..n_tokens {
        let tok_ids = ids.add(t * id_tok_stride);
        let tok_w = out.add(t * out_tok_stride);
        let tok_s = tok_w.add(in_dim);
        for col in 0..n_cols {
            if pf_t < n_tokens {
                let pid = *ids.add(pf_t * id_tok_stride + pf_col);
                prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, pid);
                pf_col += 1;
                if pf_col == n_cols {
                    pf_col = 0;
                    pf_t += 1;
                }
            }
            let w_dst = tok_w.add(col * dim);
            let s_dst = tok_s.add(col * nsc);
            let id = *tok_ids.add(col);
            if id < 0 || (id as u64) >= mrows {
                let mut off = 0usize;
                while off + 32 <= dim {
                    _mm256_storeu_ps(w_dst.add(off) as *mut f32, vzero);
                    off += 32;
                }
                if off < dim {
                    std::ptr::write_bytes(w_dst.add(off), 0x00, dim - off);
                }
                std::ptr::write_bytes(s_dst, 0xFF, nsc);
                continue;
            }
            let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
            let mut off = 0usize;
            while off + 32 <= dim {
                let v = _mm256_loadu_ps(w_src.add(off) as *const f32);
                _mm256_storeu_ps(w_dst.add(off) as *mut f32, v);
                off += 32;
            }
            if off < dim {
                std::ptr::copy_nonoverlapping(w_src.add(off), w_dst.add(off), dim - off);
            }
            if nsc == 8 {
                let sv = std::ptr::read_unaligned(s_src as *const u64);
                std::ptr::write_unaligned(s_dst as *mut u64, sv);
            } else {
                std::ptr::copy_nonoverlapping(s_src, s_dst, nsc);
            }
        }
    }
}

/// Strictly capped at AVX2 (never AVX-512) to prevent Skylake-SP License L2 downclocking.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_mxfp8_avx2<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    w_base: *mut u8,
    s_base: *mut u8,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let prime_n = K_PREFETCH_AHEAD.min(n_cols);
    for k in 0..prime_n {
        prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, *ids.add(k));
    }
    let vzero = _mm256_setzero_si256();
    for col in 0..n_cols {
        if col + K_PREFETCH_AHEAD < n_cols {
            prefetch_row::<PACKED>(
                mw,
                ms,
                mrows,
                row_stride,
                dim,
                nsc,
                *ids.add(col + K_PREFETCH_AHEAD),
            );
        }
        let w_dst = w_base.add(col * dim);
        let s_dst = s_base.add(col * nsc);
        let id = *ids.add(col);
        if id < 0 || (id as u64) >= mrows {
            let mut off = 0usize;
            while off + 32 <= dim {
                _mm256_storeu_si256(w_dst.add(off) as *mut __m256i, vzero);
                off += 32;
            }
            if off < dim {
                std::ptr::write_bytes(w_dst.add(off), 0x00, dim - off);
            }
            std::ptr::write_bytes(s_dst, 0xFF, nsc);
            continue;
        }
        let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
        let mut off = 0usize;
        while off + 32 <= dim {
            let v = _mm256_loadu_si256(w_src.add(off) as *const __m256i);
            _mm256_storeu_si256(w_dst.add(off) as *mut __m256i, v);
            off += 32;
        }
        if off < dim {
            std::ptr::copy_nonoverlapping(w_src.add(off), w_dst.add(off), dim - off);
        }
        if nsc == 8 {
            let sv = std::ptr::read_unaligned(s_src as *const u64);
            std::ptr::write_unaligned(s_dst as *mut u64, sv);
        } else {
            std::ptr::copy_nonoverlapping(s_src, s_dst, nsc);
        }
    }
}

/// Strictly capped at AVX2 (never AVX-512) to prevent Skylake-SP License L2 downclocking.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_strided_avx2<const PACKED: bool>(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    row_stride: usize,
    ids: *const i64,
    id_tok_stride: usize,
    n_tokens: usize,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    out: *mut u8,
    out_tok_stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let in_dim = n_cols * dim;
    let total = n_tokens * n_cols;
    let prime_n = K_PREFETCH_AHEAD.min(total);
    for p in 0..prime_n {
        let pt = p / n_cols;
        let pc = p % n_cols;
        let pid = *ids.add(pt * id_tok_stride + pc);
        prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, pid);
    }
    let mut pf_t = if K_PREFETCH_AHEAD < total {
        K_PREFETCH_AHEAD / n_cols
    } else {
        n_tokens
    };
    let mut pf_col = if K_PREFETCH_AHEAD < total {
        K_PREFETCH_AHEAD % n_cols
    } else {
        0
    };
    let vzero = _mm256_setzero_si256();
    for t in 0..n_tokens {
        let tok_ids = ids.add(t * id_tok_stride);
        let tok_w = out.add(t * out_tok_stride);
        let tok_s = tok_w.add(in_dim);
        for col in 0..n_cols {
            if pf_t < n_tokens {
                let pid = *ids.add(pf_t * id_tok_stride + pf_col);
                prefetch_row::<PACKED>(mw, ms, mrows, row_stride, dim, nsc, pid);
                pf_col += 1;
                if pf_col == n_cols {
                    pf_col = 0;
                    pf_t += 1;
                }
            }
            let w_dst = tok_w.add(col * dim);
            let s_dst = tok_s.add(col * nsc);
            let id = *tok_ids.add(col);
            if id < 0 || (id as u64) >= mrows {
                let mut off = 0usize;
                while off + 32 <= dim {
                    _mm256_storeu_si256(w_dst.add(off) as *mut __m256i, vzero);
                    off += 32;
                }
                if off < dim {
                    std::ptr::write_bytes(w_dst.add(off), 0x00, dim - off);
                }
                std::ptr::write_bytes(s_dst, 0xFF, nsc);
                continue;
            }
            let (w_src, s_src) = src_ptrs::<PACKED>(mw, ms, row_stride, dim, nsc, id);
            let mut off = 0usize;
            while off + 32 <= dim {
                let v = _mm256_loadu_si256(w_src.add(off) as *const __m256i);
                _mm256_storeu_si256(w_dst.add(off) as *mut __m256i, v);
                off += 32;
            }
            if off < dim {
                std::ptr::copy_nonoverlapping(w_src.add(off), w_dst.add(off), dim - off);
            }
            if nsc == 8 {
                let sv = std::ptr::read_unaligned(s_src as *const u64);
                std::ptr::write_unaligned(s_dst as *mut u64, sv);
            } else {
                std::ptr::copy_nonoverlapping(s_src, s_dst, nsc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aff_core::set_cpu_isa_override;
    use std::io::Write;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn write_engram_consts_file(path: &Path, c: &EngramConsts) {
        let version = if c.tables.is_empty() { 1u32 } else { 2u32 };
        let mut f = File::create(path).unwrap();
        f.write_all(&K_MAGIC).unwrap();
        for v in [
            version,
            c.n_layer,
            c.max_ngram,
            c.n_heads,
            c.head_dim,
            c.n_cols,
            c.vocab,
            c.cvocab,
            c.pad,
        ] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for &r in &c.rows {
            f.write_all(&r.to_le_bytes()).unwrap();
        }
        for &m in &c.mult {
            f.write_all(&m.to_le_bytes()).unwrap();
        }
        for &p in &c.primes {
            f.write_all(&p.to_le_bytes()).unwrap();
        }
        for &o in &c.offsets {
            f.write_all(&o.to_le_bytes()).unwrap();
        }
        for &tm in &c.token_map {
            f.write_all(&tm.to_le_bytes()).unwrap();
        }
        for t in &c.tables {
            let nb = t.shard.as_bytes();
            f.write_all(&(nb.len() as u32).to_le_bytes()).unwrap();
            f.write_all(nb).unwrap();
            for q in [t.w_off, t.s_off, t.w_bytes, t.s_bytes] {
                f.write_all(&q.to_le_bytes()).unwrap();
            }
        }
    }

    fn make_test_consts(n_layer: u32, max_ngram: u32, n_heads: u32, head_dim: u32) -> EngramConsts {
        let n_cols = (max_ngram - 1) * n_heads;
        let vocab = 16u32;
        let cvocab = 12u32;
        let pad = 2u32;
        let mut primes = Vec::new();
        let mut offsets = Vec::new();
        let mut rows = Vec::new();
        let base_primes = [7i64, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];
        for l in 0..n_layer {
            let mut off = 0i64;
            for c in 0..n_cols {
                let p = base_primes[((l * n_cols + c) as usize) % base_primes.len()];
                primes.push(p);
                offsets.push(off);
                off += p;
            }
            rows.push(off as u64);
        }
        let mut mult = Vec::new();
        for l in 0..n_layer {
            for ng in 0..max_ngram {
                mult.push(10007i64 * (l as i64 + 1) + (ng as i64 + 1) * 131);
            }
        }
        let token_map: Vec<i32> = (0..vocab).map(|i| (i % cvocab) as i32).collect();
        let mut c = EngramConsts {
            n_layer,
            max_ngram,
            n_heads,
            head_dim,
            n_cols,
            vocab,
            cvocab,
            pad,
            rows,
            mult,
            primes,
            prime_muls: Vec::new(),
            offsets,
            token_map,
            tables: Vec::new(),
        };
        c.build_prime_muls().unwrap();
        c
    }

    #[test]
    fn barrett_mod_matches_exact_u64() {
        for &p in &[1u64, 2, 3, 7, 10007, 384_000_013, u64::MAX / 3] {
            let m = make_barrett_mul(p);
            for x in [0, 1, p - 1, p, p + 1, i64::MAX as u64, u64::MAX - 1, u64::MAX] {
                assert_eq!(barrett_mod(x, p, m), x % p);
            }
        }
    }

    #[test]
    fn engram_hash_parallel_and_causal_seed() {
        let c = Arc::new(make_test_consts(2, 4, 4, 64));
        let n = 300usize;
        let ids: Vec<u32> = (0..n).map(|i| (i as u32 * 5 + 3) % 20).collect();
        let mut alive = vec![1u8; n];
        alive[10] = 0;

        let mut h_batch = EngramHash::new(c.clone(), 64);
        let stride = (c.n_layer * c.n_cols) as usize;
        let mut out_batch = vec![0i64; n * stride];
        h_batch.push(&ids, 0, &mut out_batch, Some(&alive));

        let mut h_step = EngramHash::new(c.clone(), 64);
        let mut out_step = vec![0i64; n * stride];
        for t in 0..n {
            h_step.push(
                &ids[t..t + 1],
                t as u64,
                &mut out_step[t * stride..(t + 1) * stride],
                Some(&alive[t..t + 1]),
            );
        }
        assert_eq!(out_batch, out_step);

        // Seed prefix and push suffix: must match full push.
        let mut h_resumed = EngramHash::new(c.clone(), 64);
        h_resumed.seed(&ids[..10], 0);
        // position 10 is dead -> push 10..11 with alive=0 then 11..n
        let mut out_resumed = vec![0i64; (n - 10) * stride];
        h_resumed.push(&ids[10..], 10, &mut out_resumed, Some(&alive[10..]));
        assert_eq!(out_resumed, out_batch[10 * stride..]);
    }

    #[test]
    fn load_mmap_and_gather_all_isa_tiers() {
        let _guard = TEST_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("aff_engram_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut c = make_test_consts(2, 4, 4, 64);
        let shard_name = "shard0.bin";
        let shard_path = dir.join(shard_name);

        let mut shard_bytes = vec![0xAAu8; 123]; // unaligned prefix
        let mut tables = Vec::new();
        for l in 0..c.n_layer as usize {
            let w_off = shard_bytes.len() as u64;
            let w_bytes = c.rows[l] * (c.head_dim as u64);
            for i in 0..w_bytes as usize {
                let b = ((i * 19 + l * 7 + 1) & 0xFF) as u8;
                shard_bytes.push(if (b & 0x7F) == 0x7F { 0x38 } else { b });
            }
            let s_off = shard_bytes.len() as u64;
            let s_bytes = c.rows[l] * ((c.head_dim / 32) as u64);
            for i in 0..s_bytes as usize {
                shard_bytes.push((124 + (i % 7)) as u8);
            }
            tables.push(EngramTable {
                shard: shard_name.into(),
                w_off,
                s_off,
                w_bytes,
                s_bytes,
            });
        }
        File::create(&shard_path)
            .unwrap()
            .write_all(&shard_bytes)
            .unwrap();
        c.tables = tables;

        let consts_path = dir.join("engram.bin");
        {
            let mut f = File::create(&consts_path).unwrap();
            f.write_all(&K_MAGIC).unwrap();
            for v in [
                2u32, c.n_layer, c.max_ngram, c.n_heads, c.head_dim, c.n_cols, c.vocab, c.cvocab,
                c.pad,
            ] {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
            for &r in &c.rows {
                f.write_all(&r.to_le_bytes()).unwrap();
            }
            for &m in &c.mult {
                f.write_all(&m.to_le_bytes()).unwrap();
            }
            for &p in &c.primes {
                f.write_all(&p.to_le_bytes()).unwrap();
            }
            for &o in &c.offsets {
                f.write_all(&o.to_le_bytes()).unwrap();
            }
            for &tm in &c.token_map {
                f.write_all(&tm.to_le_bytes()).unwrap();
            }
            for t in &c.tables {
                let nb = t.shard.as_bytes();
                f.write_all(&(nb.len() as u32).to_le_bytes()).unwrap();
                f.write_all(nb).unwrap();
                for q in [t.w_off, t.s_off, t.w_bytes, t.s_bytes] {
                    f.write_all(&q.to_le_bytes()).unwrap();
                }
            }
        }

        let loaded = Arc::new(EngramConsts::load(&consts_path).unwrap());
        let tbl = EngramTables::open(loaded.clone(), &dir).unwrap();
        assert!(tbl.ready());
        assert!(tbl.has_mxfp8(0));
        let stride = tbl.raw_mxfp8_stride() as usize;

        let n_tokens = 12usize;
        let n_cols = loaded.n_cols as usize;
        let mut ids = vec![0i64; n_tokens * n_cols];
        for (i, v) in ids.iter_mut().enumerate() {
            *v = if i % 7 == 0 {
                -1
            } else if i % 11 == 0 {
                999_999
            } else {
                (i as i64) % (loaded.rows[0] as i64)
            };
        }

        set_cpu_isa_override(0);
        let mut ref_buf = vec![0u8; n_tokens * stride];
        tbl.gather_mxfp8_batch(0, &ids, n_tokens, &mut ref_buf);

        for tier in [1, 2, 3, 4] {
            set_cpu_isa_override(tier);
            let mut got_buf = vec![0u8; n_tokens * stride];
            tbl.gather_mxfp8_batch(0, &ids, n_tokens, &mut got_buf);
            assert_eq!(got_buf, ref_buf);
        }
        set_cpu_isa_override(-1);

        // Verify dequantized gather matches E4M3 * E8M0
        let mut flt = vec![0.0f32; n_cols * loaded.head_dim as usize];
        tbl.gather(0, &ids[..n_cols], &mut flt);
        for c_idx in 0..n_cols {
            let dim = loaded.head_dim as usize;
            let nsc = dim / 32;
            let w_slice = &ref_buf[c_idx * dim..(c_idx + 1) * dim];
            let s_slice = &ref_buf[n_cols * dim + c_idx * nsc..n_cols * dim + (c_idx + 1) * nsc];
            for b in 0..nsc {
                let s = if s_slice[b] == 0xFF {
                    0.0
                } else {
                    e8m0_to_float(s_slice[b])
                };
                for k in 0..32 {
                    let expected = fp8_e4m3_to_float(w_slice[b * 32 + k]) * s;
                    assert_eq!(flt[c_idx * dim + b * 32 + k], expected);
                }
            }
        }

        drop(tbl);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_warm_env_parsing() {
        let _guard = TEST_LOCK.lock().unwrap();
        let prev = std::env::var_os("AFF_ENGRAM_WARM");

        std::env::remove_var("AFF_ENGRAM_WARM");
        assert!(!engram_warm_env_enabled());

        std::env::set_var("AFF_ENGRAM_WARM", "");
        assert!(!engram_warm_env_enabled());

        std::env::set_var("AFF_ENGRAM_WARM", "0");
        assert!(!engram_warm_env_enabled());

        std::env::set_var("AFF_ENGRAM_WARM", " 0 ");
        assert!(!engram_warm_env_enabled());

        std::env::set_var("AFF_ENGRAM_WARM", "1");
        assert!(engram_warm_env_enabled());

        match prev {
            Some(v) => std::env::set_var("AFF_ENGRAM_WARM", v),
            None => std::env::remove_var("AFF_ENGRAM_WARM"),
        }
    }

    #[test]
    fn safetensors_header_validation() {
        let dir = std::env::temp_dir().join(format!("aff_engram_st_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut c = make_test_consts(1, 3, 2, 64);
        let rows = c.rows[0];
        let w_bytes = rows * (c.head_dim as u64);
        let s_bytes = rows * ((c.head_dim / 32) as u64);
        let hdr_json = serde_json::json!({
            "layers.0.engram.embed.weight": {
                "dtype": "F8_E4M3",
                "shape": [rows, c.head_dim],
                "data_offsets": [0, w_bytes]
            },
            "layers.0.engram.embed.scale": {
                "dtype": "F8_E8M0",
                "shape": [rows, c.head_dim / 32],
                "data_offsets": [w_bytes, w_bytes + s_bytes]
            }
        });
        let hdr_str = serde_json::to_string(&hdr_json).unwrap();
        let hdr_len = hdr_str.len() as u64;
        let base = 8 + hdr_len;

        let shard_name = "shard0.safetensors";
        let shard_path = dir.join(shard_name);
        {
            let mut f = File::create(&shard_path).unwrap();
            f.write_all(&hdr_len.to_le_bytes()).unwrap();
            f.write_all(hdr_str.as_bytes()).unwrap();
            f.write_all(&vec![0x38u8; w_bytes as usize]).unwrap();
            f.write_all(&vec![127u8; s_bytes as usize]).unwrap();
        }

        c.tables = vec![EngramTable {
            shard: shard_name.into(),
            w_off: base,
            s_off: base + w_bytes,
            w_bytes,
            s_bytes,
        }];
        let c_arc = Arc::new(c.clone());
        let tbl = EngramTables::open(c_arc, &dir).unwrap();
        assert!(tbl.ready());
        drop(tbl);

        // Corrupted offset must be rejected.
        let mut c_bad_off = c.clone();
        c_bad_off.tables[0].w_off += 1;
        assert!(EngramTables::open(Arc::new(c_bad_off), &dir).is_err());

        // Wrong dtype in safetensors header must be rejected.
        let bad_dtype_json = serde_json::json!({
            "layers.0.engram.embed.weight": {
                "dtype": "BF16",
                "shape": [rows, c.head_dim],
                "data_offsets": [0, w_bytes]
            },
            "layers.0.engram.embed.scale": {
                "dtype": "F8_E8M0",
                "shape": [rows, c.head_dim / 32],
                "data_offsets": [w_bytes, w_bytes + s_bytes]
            }
        });
        let bad_hdr_str = serde_json::to_string(&bad_dtype_json).unwrap();
        let bad_hdr_len = bad_hdr_str.len() as u64;
        let bad_base = 8 + bad_hdr_len;
        {
            let mut f = File::create(&shard_path).unwrap();
            f.write_all(&bad_hdr_len.to_le_bytes()).unwrap();
            f.write_all(bad_hdr_str.as_bytes()).unwrap();
            f.write_all(&vec![0x38u8; w_bytes as usize]).unwrap();
            f.write_all(&vec![127u8; s_bytes as usize]).unwrap();
        }
        let mut c_bad_dtype = c;
        c_bad_dtype.tables[0].w_off = bad_base;
        c_bad_dtype.tables[0].s_off = bad_base + w_bytes;
        assert!(EngramTables::open(Arc::new(c_bad_dtype), &dir).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn barrett_fallback_negative_rolling() {
        let mut c = make_test_consts(2, 4, 3, 64);
        // Make multipliers negative and odd so `rolling` becomes negative on XOR/mul.
        for (i, m) in c.mult.iter_mut().enumerate() {
            *m = -((i as i64 + 1) * 1_000_003);
        }
        // Also clear `prime_muls` on a clone to exercise both `rolling < 0` and missing `prime_muls`.
        let mut c_no_muls = c.clone();
        c_no_muls.prime_muls.clear();

        let c_arc = Arc::new(c.clone());
        let mut h = EngramHash::new(Arc::clone(&c_arc), 32);
        let mut h2 = EngramHash::new(Arc::new(c_no_muls), 32);
        let stride = (c.n_layer * c.n_cols) as usize;
        let ids: Vec<u32> = (0..16).collect();
        let mut out1 = vec![0i64; ids.len() * stride];
        let mut out2 = vec![0i64; ids.len() * stride];
        h.push(&ids, 0, &mut out1, None);
        h2.push(&ids, 0, &mut out2, None);

        for (out, label) in [(&out1, "negative rolling"), (&out2, "missing prime_muls")] {
            for t in 0..ids.len() {
                for l in 0..c.n_layer as usize {
                    for col in 0..c.n_cols as usize {
                        let idx = l * (c.n_cols as usize) + col;
                        let ol = c.offsets[idx];
                        let p = c.primes[idx];
                        let got = out[(t * (c.n_layer as usize) + l) * (c.n_cols as usize) + col];
                        assert!(
                            got >= ol && got < ol + p,
                            "{label}: t={t} l={l} col={col} got={got} outside [{ol}, {})",
                            ol + p
                        );
                    }
                }
            }
        }

        // Verify truncate_to resets filled and allows clean re-push.
        h.truncate_to(5);
        assert_eq!(h.filled(), 5);
        let mut out_re = vec![0i64; stride];
        h.push(&ids[5..6], 5, &mut out_re, None);
        assert_eq!(out_re, out1[5 * stride..6 * stride]);
    }

    #[test]
    fn head_dim_mod32_and_col_bounds() {
        let dir = std::env::temp_dir().join(format!("aff_engram_bounds_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. head_dim not divisible by 32 must fail.
        let c_bad_dim = make_test_consts(1, 3, 2, 48);
        let p1 = dir.join("bad_dim.engram");
        write_engram_consts_file(&p1, &c_bad_dim);
        assert!(EngramConsts::load(&p1).is_err());

        // 2. Non-last column overflowing rows[l] while last column fits must fail.
        let mut c_bad_col = make_test_consts(1, 3, 2, 64);
        // Shrink col 0 offset/prime overflow while leaving last column within rows[0].
        c_bad_col.offsets[0] = (c_bad_col.rows[0] as i64) - 2;
        let p2 = dir.join("bad_col.engram");
        write_engram_consts_file(&p2, &c_bad_col);
        assert!(EngramConsts::load(&p2).is_err());

        // 3. Negative offset on non-last column must fail.
        let mut c_neg_off = make_test_consts(1, 3, 2, 64);
        c_neg_off.offsets[0] = -1;
        let p3 = dir.join("neg_off.engram");
        write_engram_consts_file(&p3, &c_neg_off);
        assert!(EngramConsts::load(&p3).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fifth_cacheline_unaligned_gather_parity() {
        let _guard = TEST_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("aff_engram_5cl_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // head_dim = 256 with w_off % 64 == 24 spans 5 cachelines per row.
        let mut c = make_test_consts(1, 4, 4, 256);
        let shard_name = "unaligned24.bin";
        let shard_path = dir.join(shard_name);

        let w_off = 24u64;
        assert_eq!(w_off % 64, 24);
        let mut shard_bytes = vec![0x5Au8; w_off as usize];
        let w_bytes = c.rows[0] * (c.head_dim as u64);
        for i in 0..w_bytes as usize {
            let b = ((i * 37 + 13) & 0xFF) as u8;
            shard_bytes.push(if (b & 0x7F) == 0x7F { 0x38 } else { b });
        }
        let s_off = shard_bytes.len() as u64;
        let s_bytes = c.rows[0] * ((c.head_dim / 32) as u64);
        for i in 0..s_bytes as usize {
            shard_bytes.push((120 + (i % 9)) as u8);
        }
        File::create(&shard_path)
            .unwrap()
            .write_all(&shard_bytes)
            .unwrap();
        c.tables = vec![EngramTable {
            shard: shard_name.into(),
            w_off,
            s_off,
            w_bytes,
            s_bytes,
        }];

        let c_arc = Arc::new(c);
        let tbl = EngramTables::open(c_arc.clone(), &dir).unwrap();
        let stride = tbl.raw_mxfp8_stride() as usize;
        let n_tokens = 6usize;
        let n_cols = c_arc.n_cols as usize;
        let ids: Vec<i64> = (0..n_tokens * n_cols)
            .map(|i| {
                if i % 9 == 0 {
                    -1
                } else {
                    (i as i64 * 3) % (c_arc.rows[0] as i64)
                }
            })
            .collect();

        set_cpu_isa_override(0);
        let mut ref_buf = vec![0u8; n_tokens * stride];
        tbl.gather_mxfp8_batch(0, &ids, n_tokens, &mut ref_buf);

        for tier in [1, 2, 3, 4] {
            set_cpu_isa_override(tier);
            let mut got_buf = vec![0u8; n_tokens * stride];
            tbl.gather_mxfp8_batch(0, &ids, n_tokens, &mut got_buf);
            assert_eq!(got_buf, ref_buf, "mismatch at ISA tier {tier}");
        }
        set_cpu_isa_override(-1);

        drop(tbl);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn thp_pack_env_and_meminfo_parsing() {
        let _guard = TEST_LOCK.lock().unwrap();
        let prev = std::env::var_os("AFF_ENGRAM_THP_PACK");

        std::env::remove_var("AFF_ENGRAM_THP_PACK");
        assert!(engram_thp_pack_env_enabled());
        std::env::set_var("AFF_ENGRAM_THP_PACK", "1");
        assert!(engram_thp_pack_env_enabled());
        std::env::set_var("AFF_ENGRAM_THP_PACK", "0");
        assert!(!engram_thp_pack_env_enabled());
        std::env::set_var("AFF_ENGRAM_THP_PACK", " 0 ");
        assert!(!engram_thp_pack_env_enabled());

        match prev {
            Some(v) => std::env::set_var("AFF_ENGRAM_THP_PACK", v),
            None => std::env::remove_var("AFF_ENGRAM_THP_PACK"),
        }

        let sample = "\
Node 1 MemTotal:       394857012 kB\n\
Node 1 MemFree:         10000000 kB\n\
Node 1 Active(file):     5000000 kB\n\
Node 1 Inactive(file):   2000000 kB\n\
Node 1 FilePages:        7500000 kB\n";
        assert_eq!(parse_node_avail_bytes(sample), Some(17_000_000 * 1024));

        let fallback = "\
Node 1 MemFree:         10000000 kB\n\
Node 1 FilePages:        7500000 kB\n";
        assert_eq!(parse_node_avail_bytes(fallback), Some(17_500_000 * 1024));
    }

    #[test]
    fn packed_thp_and_strided_gather_bit_exact_parity() {
        let _guard = TEST_LOCK.lock().unwrap();
        let dir =
            std::env::temp_dir().join(format!("aff_engram_thp_strided_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 2 layers, head_dim = 256 (row_stride = 264) to exercise 264-byte PackedThp layout.
        let mut c = make_test_consts(2, 4, 4, 256);
        let shard_name = "shard_256.bin";
        let shard_path = dir.join(shard_name);

        let mut shard_bytes = vec![0x3Cu8; 97];
        let mut tables = Vec::new();
        for l in 0..c.n_layer as usize {
            let w_off = shard_bytes.len() as u64;
            let w_bytes = c.rows[l] * (c.head_dim as u64);
            for i in 0..w_bytes as usize {
                let b = ((i * 29 + l * 17 + 3) & 0xFF) as u8;
                shard_bytes.push(if (b & 0x7F) == 0x7F { 0x38 } else { b });
            }
            let s_off = shard_bytes.len() as u64;
            let s_bytes = c.rows[l] * ((c.head_dim / 32) as u64);
            for i in 0..s_bytes as usize {
                shard_bytes.push((121 + (i % 11)) as u8);
            }
            tables.push(EngramTable {
                shard: shard_name.into(),
                w_off,
                s_off,
                w_bytes,
                s_bytes,
            });
        }
        File::create(&shard_path)
            .unwrap()
            .write_all(&shard_bytes)
            .unwrap();
        c.tables = tables;

        let c_arc = Arc::new(c);
        let tbl = EngramTables::open(c_arc.clone(), &dir).unwrap();
        let stride = tbl.raw_mxfp8_stride() as usize;
        let n_tokens = 19usize;
        let nl = c_arc.n_layer as usize;
        let nc = c_arc.n_cols as usize;

        // Build interleaved [n_tokens][nl][nc] ids and per-layer flat [n_tokens][nc] ids.
        let mut interleaved_ids = vec![0i64; n_tokens * nl * nc];
        let mut layer_ids = vec![vec![0i64; n_tokens * nc]; nl];
        for t in 0..n_tokens {
            for l in 0..nl {
                for col in 0..nc {
                    let raw = (t * 31 + l * 13 + col * 7) as i64;
                    let id = if raw % 13 == 0 {
                        -1
                    } else if raw % 17 == 0 {
                        999_999
                    } else {
                        raw % (c_arc.rows[l] as i64)
                    };
                    interleaved_ids[(t * nl + l) * nc + col] = id;
                    layer_ids[l][t * nc + col] = id;
                }
            }
        }

        // Capture Mmap reference via gather_mxfp8_batch across both layers.
        set_cpu_isa_override(0);
        let mut mmap_batch_ref = vec![vec![0u8; n_tokens * stride]; nl];
        let mut mmap_deq_ref = vec![vec![0.0f32; nc * c_arc.head_dim as usize]; nl];
        for l in 0..nl {
            tbl.gather_mxfp8_batch(l as u32, &layer_ids[l], n_tokens, &mut mmap_batch_ref[l]);
            tbl.gather(l as u32, &layer_ids[l][..nc], &mut mmap_deq_ref[l]);

            // Mmap gather_mxfp8_strided parity (both flat and interleaved stride).
            for tier in [0, 1, 2, 3, 4] {
                set_cpu_isa_override(tier);
                let mut strided_flat = vec![0u8; n_tokens * stride];
                tbl.gather_mxfp8_strided(&layer_ids[l], nc, l, n_tokens, &mut strided_flat);
                assert_eq!(strided_flat, mmap_batch_ref[l], "mmap strided flat tier {tier}");

                let mut strided_inter = vec![0u8; n_tokens * stride];
                tbl.gather_mxfp8_strided(
                    &interleaved_ids[l * nc..],
                    nl * nc,
                    l,
                    n_tokens,
                    &mut strided_inter,
                );
                assert_eq!(
                    strided_inter, mmap_batch_ref[l],
                    "mmap strided interleaved tier {tier}"
                );
            }
        }

        // Swap both layers in-place to PackedThp (row_stride = 264) and verify bit-exact parity.
        for l in 0..nl {
            tbl.pack_layer_thp_for_test(l).unwrap();
            assert!(tbl.has_mxfp8(l as u32));
        }

        for l in 0..nl {
            let mut thp_deq = vec![0.0f32; nc * c_arc.head_dim as usize];
            tbl.gather(l as u32, &layer_ids[l][..nc], &mut thp_deq);
            assert_eq!(thp_deq, mmap_deq_ref[l], "PackedThp dequantized mismatch layer {l}");

            for tier in [0, 1, 2, 3, 4] {
                set_cpu_isa_override(tier);
                let mut thp_batch = vec![0u8; n_tokens * stride];
                tbl.gather_mxfp8_batch(l as u32, &layer_ids[l], n_tokens, &mut thp_batch);
                assert_eq!(thp_batch, mmap_batch_ref[l], "PackedThp batch tier {tier} layer {l}");

                let mut thp_strided_flat = vec![0u8; n_tokens * stride];
                tbl.gather_mxfp8_strided(&layer_ids[l], nc, l, n_tokens, &mut thp_strided_flat);
                assert_eq!(
                    thp_strided_flat, mmap_batch_ref[l],
                    "PackedThp strided flat tier {tier} layer {l}"
                );

                let mut thp_strided_inter = vec![0u8; n_tokens * stride];
                tbl.gather_mxfp8_strided(
                    &interleaved_ids[l * nc..],
                    nl * nc,
                    l,
                    n_tokens,
                    &mut thp_strided_inter,
                );
                assert_eq!(
                    thp_strided_inter, mmap_batch_ref[l],
                    "PackedThp strided interleaved tier {tier} layer {l}"
                );
            }
        }
        set_cpu_isa_override(-1);

        drop(tbl);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn peek_single_matches_push_without_mutating() {
        let mut c = EngramConsts {
            n_layer: 2,
            max_ngram: 3,
            n_heads: 2,
            head_dim: 64,
            n_cols: 4,
            vocab: 256,
            cvocab: 128,
            pad: 0,
            rows: vec![1009, 1009],
            mult: vec![131, 257, 521, 137, 263, 523],
            primes: vec![101, 103, 107, 109, 113, 127, 131, 137],
            prime_muls: Vec::new(),
            offsets: vec![10, 20, 30, 40, 50, 60, 70, 80],
            token_map: (0..256).map(|i| if i % 17 == 0 { -1 } else { i / 2 }).collect(),
            tables: Vec::new(),
        };
        c.build_prime_muls().unwrap();
        let c_arc = Arc::new(c);

        let mut h = EngramHash::new(c_arc, 0);
        let mut dummy = vec![0i64; 4 * 2 * 4];
        h.push(&[11, 22, 33, 44], 0, &mut dummy, None);

        let mut peeked = vec![0i64; 2 * 4];
        let prev_h1 = h.peek_single(55, 4, &mut peeked).unwrap();
        let prev_h2 = h.peek_prev_hash(4).unwrap();
        assert_eq!(prev_h1, prev_h2);
        assert_eq!(h.filled(), 4);

        let mut pushed = vec![0i64; 2 * 2 * 4];
        h.push(&[55, 66], 4, &mut pushed, None);
        assert_eq!(peeked, pushed[..2 * 4]);
    }
}
