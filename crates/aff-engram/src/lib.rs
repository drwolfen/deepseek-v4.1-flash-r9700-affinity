//! Engram n-gram prime hashing and mmapped MXFP8/dequantized table lookups.

use aff_core::{active_cpu_isa, CpuIsa};
use aff_quant::{e8m0_to_float, fp8_e4m3_to_float};
use rayon::prelude::*;
use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::Arc;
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
        for l in 0..c.n_layer {
            let off_idx = (l as usize) * (c.n_cols as usize) + (c.n_cols as usize) - 1;
            let end = c.offsets[off_idx] + c.prime(l, c.max_ngram - 2, c.n_heads - 1);
            if end < 0 || (end as u64) > c.rows[l as usize] {
                return Err(fail("bucket ranges overflow the table"));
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
                        orow[col] = (rolling % pl[col]) + ol[col];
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

/// Mmapped checkpoint shard tables for Engram lookups.
pub struct EngramTables {
    consts: Option<Arc<EngramConsts>>,
    maps: Vec<MappedLayer>,
    bytes: u64,
}

// SAFETY: Mappings are read-only (`PROT_READ | MAP_PRIVATE`) after construction and unmapped only on drop.
unsafe impl Send for EngramTables {}
unsafe impl Sync for EngramTables {}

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
        let mut maps = Vec::with_capacity(consts.n_layer as usize);
        let mut total_bytes = 0u64;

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
            if file_size < t.w_off + t.w_bytes || file_size < t.s_off + t.s_bytes {
                unsafe { libc::close(fd) };
                return Err(EngramError::Format(format!(
                    "{shard_str} is shorter than the table it is supposed to hold"
                )));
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
                    maps.push(MappedLayer {
                        w,
                        s,
                        wbase,
                        sbase,
                        wlen,
                        slen,
                        rows: consts.rows[l],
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

        // Parallel MADV_WILLNEED across shards when AFF_ENGRAM_WARM is set.
        if std::env::var_os("AFF_ENGRAM_WARM").is_some() {
            let regions: Vec<(usize, usize)> = maps
                .iter()
                .flat_map(|m| [(m.wbase as usize, m.wlen), (m.sbase as usize, m.slen)])
                .collect();
            regions.par_iter().for_each(|&(addr, len)| unsafe {
                libc::madvise(addr as *mut libc::c_void, len, libc::MADV_WILLNEED);
            });
        }

        Ok(Self {
            consts: Some(consts),
            maps,
            bytes: total_bytes,
        })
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
        li < self.maps.len()
            && !self.maps[li].w.is_null()
            && !self.maps[li].s.is_null()
            && c.head_dim.is_multiple_of(32)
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
        if li >= self.maps.len() {
            return;
        }
        let m = &self.maps[li];
        let dim = c.head_dim as usize;
        let nsc = dim / 32;
        let n_cols = c.n_cols as usize;
        if ids.len() < n_cols || out.len() < n_cols * dim {
            return;
        }
        for col in 0..n_cols {
            let dst = &mut out[col * dim..(col + 1) * dim];
            let id = ids[col];
            if id < 0 || (id as u64) >= m.rows {
                dst.fill(0.0);
                continue;
            }
            let row = id as usize;
            let w = unsafe { std::slice::from_raw_parts(m.w.add(row * dim), dim) };
            let sc = unsafe { std::slice::from_raw_parts(m.s.add(row * nsc), nsc) };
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
        if li >= self.maps.len() || !c.head_dim.is_multiple_of(32) || n_tokens == 0 {
            return;
        }
        let m = &self.maps[li];
        let dim = c.head_dim as usize;
        let nsc = dim / 32;
        let n_cols = c.n_cols as usize;
        let in_dim = n_cols * dim;
        let s_total = n_cols * nsc;
        let stride = in_dim + s_total;
        if dst.len() < n_tokens * stride {
            return;
        }

        if m.w.is_null() || m.s.is_null() || ids.len() < n_tokens * n_cols {
            for t in 0..n_tokens {
                let tok_dst = &mut dst[t * stride..(t + 1) * stride];
                tok_dst[..in_dim].fill(0x00);
                tok_dst[in_dim..stride].fill(0xFF);
            }
            return;
        }

        let isa = active_cpu_isa();
        let mw = m.w as usize;
        let ms = m.s as usize;
        let mrows = m.rows;
        let dispatch_slice = move |t_ids: *const i64, count: usize, w_dst: *mut u8, s_dst: *mut u8| unsafe {
            let mw_p = mw as *const u8;
            let ms_p = ms as *const u8;
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            {
                if isa >= CpuIsa::Avx2 {
                    gather_mxfp8_avx2(mw_p, ms_p, mrows, t_ids, count, dim, nsc, w_dst, s_dst);
                    return;
                }
                if isa == CpuIsa::Avx1 {
                    gather_mxfp8_avx1(mw_p, ms_p, mrows, t_ids, count, dim, nsc, w_dst, s_dst);
                    return;
                }
            }
            gather_mxfp8_scalar(mw_p, ms_p, mrows, t_ids, count, dim, nsc, w_dst, s_dst);
        };

        let total_cols = n_tokens * n_cols;
        if total_cols < 48 {
            for t in 0..n_tokens {
                let tok_ptr = unsafe { dst.as_mut_ptr().add(t * stride) };
                let t_ids = unsafe { ids.as_ptr().add(t * n_cols) };
                dispatch_slice(t_ids, n_cols, tok_ptr, unsafe { tok_ptr.add(in_dim) });
            }
            return;
        }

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
                dispatch_slice(t_ids, count, w_dst, s_dst);
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gather_mxfp8_scalar(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
    ids: *const i64,
    n_cols: usize,
    dim: usize,
    nsc: usize,
    w_base: *mut u8,
    s_base: *mut u8,
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        const K_PREFETCH_AHEAD: usize = 16;
        let prefetch_col = |k: usize| {
            let pid = *ids.add(k);
            if pid >= 0 && (pid as u64) < mrows {
                let pw = mw.add((pid as usize) * dim) as *const i8;
                let mut off = 0usize;
                while off < dim {
                    _mm_prefetch(pw.add(off), _MM_HINT_T0);
                    off += 64;
                }
                let ps = ms.add((pid as usize) * nsc) as *const i8;
                let mut soff = 0usize;
                while soff < nsc {
                    _mm_prefetch(ps.add(soff), _MM_HINT_T0);
                    soff += 64;
                }
            }
        };
        let prime_n = K_PREFETCH_AHEAD.min(n_cols);
        for k in 0..prime_n {
            prefetch_col(k);
        }
        for col in 0..n_cols {
            if col + K_PREFETCH_AHEAD < n_cols {
                prefetch_col(col + K_PREFETCH_AHEAD);
            }
            let w_dst = w_base.add(col * dim);
            let s_dst = s_base.add(col * nsc);
            let id = *ids.add(col);
            if id < 0 || (id as u64) >= mrows {
                std::ptr::write_bytes(w_dst, 0x00, dim);
                std::ptr::write_bytes(s_dst, 0xFF, nsc);
                continue;
            }
            let w_src = mw.add((id as usize) * dim);
            let s_src = ms.add((id as usize) * nsc);
            std::ptr::copy_nonoverlapping(w_src, w_dst, dim);
            std::ptr::copy_nonoverlapping(s_src, s_dst, nsc);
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
        let w_src = mw.add((id as usize) * dim);
        let s_src = ms.add((id as usize) * nsc);
        std::ptr::copy_nonoverlapping(w_src, w_dst, dim);
        std::ptr::copy_nonoverlapping(s_src, s_dst, nsc);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_mxfp8_avx1(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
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

    const K_PREFETCH_AHEAD: usize = 16;
    let prefetch_col = |k: usize| {
        let pid = *ids.add(k);
        if pid >= 0 && (pid as u64) < mrows {
            let pw = mw.add((pid as usize) * dim) as *const i8;
            let mut off = 0usize;
            while off < dim {
                _mm_prefetch(pw.add(off), _MM_HINT_T0);
                off += 64;
            }
            let ps = ms.add((pid as usize) * nsc) as *const i8;
            let mut soff = 0usize;
            while soff < nsc {
                _mm_prefetch(ps.add(soff), _MM_HINT_T0);
                soff += 64;
            }
        }
    };
    let prime_n = K_PREFETCH_AHEAD.min(n_cols);
    for k in 0..prime_n {
        prefetch_col(k);
    }
    let vzero = _mm256_setzero_ps();
    for col in 0..n_cols {
        if col + K_PREFETCH_AHEAD < n_cols {
            prefetch_col(col + K_PREFETCH_AHEAD);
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
        let w_src = mw.add((id as usize) * dim);
        let s_src = ms.add((id as usize) * nsc);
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

/// Strictly capped at AVX2 (never AVX-512) to prevent Skylake-SP License L2 downclocking.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_mxfp8_avx2(
    mw: *const u8,
    ms: *const u8,
    mrows: u64,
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

    const K_PREFETCH_AHEAD: usize = 16;
    let prefetch_col = |k: usize| {
        let pid = *ids.add(k);
        if pid >= 0 && (pid as u64) < mrows {
            let pw = mw.add((pid as usize) * dim) as *const i8;
            let mut off = 0usize;
            while off < dim {
                _mm_prefetch(pw.add(off), _MM_HINT_T0);
                off += 64;
            }
            let ps = ms.add((pid as usize) * nsc) as *const i8;
            let mut soff = 0usize;
            while soff < nsc {
                _mm_prefetch(ps.add(soff), _MM_HINT_T0);
                soff += 64;
            }
        }
    };
    let prime_n = K_PREFETCH_AHEAD.min(n_cols);
    for k in 0..prime_n {
        prefetch_col(k);
    }
    let vzero = _mm256_setzero_si256();
    for col in 0..n_cols {
        if col + K_PREFETCH_AHEAD < n_cols {
            prefetch_col(col + K_PREFETCH_AHEAD);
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
        let w_src = mw.add((id as usize) * dim);
        let s_src = ms.add((id as usize) * nsc);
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

#[cfg(test)]
mod tests {
    use super::*;
    use aff_core::set_cpu_isa_override;
    use std::io::Write;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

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
}
