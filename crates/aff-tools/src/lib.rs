//! Shared CLI parsing, binary utilities, FP8 reblocking, and container helpers for `aff-tools`.

pub mod quantize;

use aff_core::format::{
    quant_name, AffQuant, AffTensorEntry, K_MAX_TENSOR_NAME, K_POOL_ALIGN,
};
use aff_core::{ModelConfig, ScoreFunc};
use aff_format::AffReader;
use aff_quant::{bf16_to_float, fp8_block_dequant};
use aff_safetensors::{load_safetensors_index, SafeTensorsFile, StDType, StError, StTensor};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const FNV64_OFFSET_BASIS: u64 = 1_469_598_103_934_665_603;
pub const FNV64_PRIME: u64 = 1_099_511_628_211;

/// Computes FNV-1a 64-bit hash with the standard offset basis.
#[inline]
pub fn fnv64(bytes: &[u8]) -> u64 {
    fnv64_with_seed(bytes, FNV64_OFFSET_BASIS)
}

/// Computes FNV-1a 64-bit hash starting from `seed`.
#[inline]
pub fn fnv64_with_seed(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV64_PRIME);
    }
    h
}

/// Formats a byte count using binary IEC units (`B`, `KiB`, `MiB`, `GiB`, `TiB`), matching C++ `aff-info`.
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0usize;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.2} {}", UNITS[i])
}

/// Extracts the NUL-terminated UTF-8 name from an `AffTensorEntry`.
#[inline]
pub fn tensor_entry_name(entry: &AffTensorEntry) -> &str {
    let end = entry
        .name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(K_MAX_TENSOR_NAME);
    std::str::from_utf8(&entry.name[..end]).unwrap_or("")
}

/// Returns the human-readable quant name for a raw `u32` quant tag.
#[inline]
pub fn quant_name_u32(q: u32) -> &'static str {
    AffQuant::from_u32(q)
        .map(quant_name)
        .unwrap_or("unknown")
}

/// Collects CLI arguments skipping `argv[0]`.
#[inline]
pub fn cli_args() -> Vec<String> {
    std::env::args().skip(1).collect()
}

/// Returns `true` if `-h` or `--help` is present in `args`.
#[inline]
pub fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "-h" || a == "--help")
}

/// Runs a tool entrypoint returning an exit code and terminates the process cleanly.
pub fn run_tool(usage: &str, f: impl FnOnce(&[String]) -> Result<(), ToolFailure>) -> ! {
    let args = cli_args();
    if has_help_flag(&args) {
        println!("{usage}");
        std::process::exit(0);
    }
    match f(&args) {
        Ok(()) => std::process::exit(0),
        Err(ToolFailure::Usage(msg)) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(ToolFailure::Fatal(msg)) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    }
}

/// Common exit-code distinction matching the C++ tools (2 = usage/CLI error, 1 = runtime error).
#[derive(Debug, Clone)]
pub enum ToolFailure {
    Usage(String),
    Fatal(String),
}

/// Cursor over CLI arguments for zero-boilerplate flag parsing.
pub struct ArgCursor<'a> {
    args: &'a [String],
    pos: usize,
}

impl<'a> ArgCursor<'a> {
    pub fn new(args: &'a [String]) -> Self {
        Self { args, pos: 0 }
    }

    pub fn next_arg(&mut self) -> Option<&'a str> {
        let s = self.args.get(self.pos).map(String::as_str);
        if s.is_some() {
            self.pos += 1;
        }
        s
    }

    pub fn next_value(&mut self) -> &'a str {
        self.next_arg().unwrap_or("")
    }

    pub fn next_usize(&mut self, default: usize) -> usize {
        self.next_arg()
            .and_then(|s| s.parse::<i64>().ok())
            .map(|v| v.max(0) as usize)
            .unwrap_or(default)
    }

    pub fn next_i32(&mut self, default: i32) -> i32 {
        self.next_arg()
            .map(atoi_i32)
            .unwrap_or(default)
    }
}

/// C-`atoi`-compatible prefix integer parser (returns 0 on invalid input).
#[inline]
pub fn atoi_i32(s: &str) -> i32 {
    let s = s.trim_start();
    let mut chars = s.chars().peekable();
    let neg = match chars.peek().copied() {
        Some('-') => {
            chars.next();
            true
        }
        Some('+') => {
            chars.next();
            false
        }
        _ => false,
    };
    let mut acc: i64 = 0;
    for ch in chars {
        if let Some(d) = ch.to_digit(10) {
            acc = acc.saturating_mul(10).saturating_add(d as i64);
        } else {
            break;
        }
    }
    if neg {
        (-acc).clamp(i32::MIN as i64, i32::MAX as i64) as i32
    } else {
        acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }
}

/// Configures the global Rayon thread pool if not already initialized.
pub fn configure_rayon_threads(n_threads: usize) {
    let n = n_threads.max(1);
    let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
}

/// Returns the block scale grid size (`128` or `32`) for a 2D FP8 weight + scale pair.
pub fn fp8_scale_grid(t: &StTensor, sc: &StTensor) -> Option<u64> {
    if t.shape.len() != 2 || sc.shape.len() != 2 {
        return None;
    }
    let tr = u64::try_from(t.shape[0]).ok()?;
    let tc = u64::try_from(t.shape[1]).ok()?;
    let sr = u64::try_from(sc.shape[0]).ok()?;
    let scols = u64::try_from(sc.shape[1]).ok()?;
    for g in [128u64, 32u64] {
        if sr.checked_mul(g) == Some(tr) && scols.checked_mul(g) == Some(tc) {
            return Some(g);
        }
    }
    None
}

/// True when a checkpoint tensor is 2D F8_E4M3 with 128-aligned dims and a scale tensor.
pub fn fp8_passthrough_ok(t: Option<&StTensor>, sc: Option<&StTensor>) -> bool {
    let (Some(t), Some(sc)) = (t, sc) else {
        return false;
    };
    if t.dtype != StDType::F8E4M3 || t.shape.len() != 2 {
        return false;
    }
    let Ok(r) = u64::try_from(t.shape[0]) else {
        return false;
    };
    let Ok(c) = u64::try_from(t.shape[1]) else {
        return false;
    };
    r % 128 == 0 && c % 128 == 0 && fp8_scale_grid(t, sc).is_some()
}

/// Refolds a 32x32-block FP8-E4M3 tensor onto the 128x128 grid in parallel via Rayon.
pub fn fp8_reblock_32_to_128(
    w: &[u8],
    sc: &[u8],
    rows: u64,
    cols: u64,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if rows % 128 != 0 || cols % 128 != 0 {
        return Err(format!(
            "fp8_reblock_32_to_128: shape {rows}x{cols} is not 128-aligned"
        ));
    }
    let sr = (rows / 32) as usize;
    let scn = (cols / 32) as usize;
    let tr = (rows / 128) as usize;
    let tc = (cols / 128) as usize;
    let n = (rows * cols) as usize;
    if w.len() < n || sc.len() < sr * scn {
        return Err("fp8_reblock_32_to_128: source buffers shorter than shape".into());
    }

    let mut osc = vec![0u8; tr * tc];
    for i in 0..tr {
        for j in 0..tc {
            let mut m = 0u8;
            for a in 0..4 {
                for b in 0..4 {
                    m = m.max(sc[(i * 4 + a) * scn + j * 4 + b]);
                }
            }
            osc[i * tc + j] = m;
        }
    }

    let mut out = vec![0u8; n];
    let cs = cols as usize;
    let reblock_row = |r: usize, orow: &mut [u8]| {
        let wrow = &w[r * cs..(r + 1) * cs];
        let tr_i = r / 128;
        let sr_i = r / 32;
        for c in 0..cs {
            let b = wrow[c];
            let d = (osc[tr_i * tc + c / 128] as i32) - (sc[sr_i * scn + c / 32] as i32);
            if d <= 0 || (b & 0x7F) == 0 || (b & 0x7F) == 0x7F {
                orow[c] = b;
                continue;
            }
            let sign = b & 0x80;
            let e = ((b >> 3) & 0xF) as i32;
            let mant = (b & 7) as u32;
            if e - d >= 1 {
                orow[c] = sign | (((e - d) as u8) << 3) | (mant as u8);
                continue;
            }
            let n_val = if e > 0 {
                (8u32 + mant) << (e - 1)
            } else {
                mant
            };
            let k = d as u32;
            let mut q = if k >= 31 { 0 } else { n_val >> k };
            let rem = if k >= 31 {
                n_val
            } else {
                n_val & ((1u32 << k) - 1)
            };
            let half = if k >= 32 { 0 } else { 1u32 << (k - 1) };
            if k < 31 && (rem > half || (rem == half && (q & 1) != 0)) {
                q += 1;
            }
            orow[c] = if q != 0 { sign | (q as u8) } else { 0 };
        }
    };

    if n >= 65536 {
        out.par_chunks_exact_mut(cs)
            .enumerate()
            .for_each(|(r, orow)| reblock_row(r, orow));
    } else {
        for (r, orow) in out.chunks_exact_mut(cs).enumerate() {
            reblock_row(r, orow);
        }
    }
    Ok((out, osc))
}

/// Lazy mmap cache for checkpoint SafeTensors shards (each mapped shard drops its fd on open).
pub struct ShardCache {
    base_dir: PathBuf,
    files: HashMap<String, Arc<SafeTensorsFile>>,
}

impl ShardCache {
    pub fn new<P: AsRef<Path>>(base_dir: P) -> Self {
        Self {
            base_dir: base_dir.as_ref().to_path_buf(),
            files: HashMap::new(),
        }
    }

    pub fn get_or_open(&mut self, shard: &str) -> Result<Arc<SafeTensorsFile>, StError> {
        if let Some(f) = self.files.get(shard) {
            return Ok(Arc::clone(f));
        }
        let opened = Arc::new(SafeTensorsFile::open(self.base_dir.join(shard))?);
        self.files.insert(shard.to_owned(), Arc::clone(&opened));
        Ok(opened)
    }

    /// Pre-opens a list of shard filenames in parallel via Rayon.
    pub fn preload_parallel<'a, I>(&mut self, shards: I) -> Result<(), StError>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut missing: Vec<String> = Vec::new();
        for s in shards {
            if !s.is_empty() && !self.files.contains_key(s) && !missing.iter().any(|x| x == s) {
                missing.push(s.to_owned());
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let base = &self.base_dir;
        let opened: Vec<(String, SafeTensorsFile)> = missing
            .into_par_iter()
            .map(|rel| SafeTensorsFile::open(base.join(&rel)).map(|f| (rel, f)))
            .collect::<Result<Vec<_>, _>>()?;
        for (rel, f) in opened {
            self.files.insert(rel, Arc::new(f));
        }
        Ok(())
    }
}

/// Resolves the scale tensor name (`<stem>.scale` or `<stem>.weight_scale_inv`) for an FP8 weight.
pub fn find_fp8_scale_in_map<'a>(
    wmap: &'a HashMap<String, String>,
    weight_name: &str,
) -> Option<(String, &'a str)> {
    let base = weight_name
        .strip_suffix(".weight")
        .unwrap_or(weight_name);
    for suffix in [".scale", ".weight_scale_inv"] {
        let sc_name = format!("{base}{suffix}");
        if let Some(shard) = wmap.get(&sc_name) {
            return Some((sc_name, shard.as_str()));
        }
    }
    None
}

/// Materializes a SafeTensors tensor into `f32` (alignment-safe, Rayon-parallel for large tensors).
pub fn load_tensor_as_f32(
    st: &SafeTensorsFile,
    t: &StTensor,
    scale: Option<(&SafeTensorsFile, &StTensor)>,
    n: u64,
) -> Option<Vec<f32>> {
    if t.numel() != n {
        return None;
    }
    let bytes = st.tensor_bytes(t);
    let nu = n as usize;
    match t.dtype {
        StDType::BF16 => {
            if bytes.len() < nu * 2 {
                return None;
            }
            let mut out = vec![0.0f32; nu];
            if nu >= 16384 {
                out.par_iter_mut()
                    .zip(bytes[..nu * 2].par_chunks_exact(2))
                    .for_each(|(dst, src)| {
                        *dst = bf16_to_float(u16::from_le_bytes([src[0], src[1]]));
                    });
            } else {
                for (dst, src) in out.iter_mut().zip(bytes[..nu * 2].chunks_exact(2)) {
                    *dst = bf16_to_float(u16::from_le_bytes([src[0], src[1]]));
                }
            }
            Some(out)
        }
        StDType::F32 => {
            if bytes.len() < nu * 4 {
                return None;
            }
            let mut out = vec![0.0f32; nu];
            for (dst, src) in out.iter_mut().zip(bytes[..nu * 4].chunks_exact(4)) {
                *dst = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            }
            Some(out)
        }
        StDType::I64 => {
            if bytes.len() < nu * 8 {
                return None;
            }
            let mut out = vec![0.0f32; nu];
            for (dst, src) in out.iter_mut().zip(bytes[..nu * 8].chunks_exact(8)) {
                let v = i64::from_le_bytes(src.try_into().unwrap());
                *dst = v as f32;
            }
            Some(out)
        }
        StDType::F8E4M3 => {
            let (sc_file, sc_t) = scale?;
            if t.shape.len() != 2 {
                return None;
            }
            let rows = u64::try_from(t.shape[0]).ok()?;
            let cols = u64::try_from(t.shape[1]).ok()?;
            let grid = fp8_scale_grid(t, sc_t).unwrap_or(128);
            let mut out = vec![0.0f32; nu];
            if fp8_block_dequant(bytes, sc_file.tensor_bytes(sc_t), rows, cols, grid, grid, &mut out) {
                Some(out)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Formats `aff-cfgcheck` output identically to `tools/aff_cfgcheck.cpp`.
pub fn format_cfgcheck(c: &ModelConfig) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "arch            {}",
        if c.v41 { "deepseek_v41" } else { "deepseek_v4" }
    );
    let _ = writeln!(
        out,
        "layers/embd     {} / {}   heads {} x {} (rope {})  o_groups {}",
        c.n_layer, c.n_embd, c.n_head, c.head_dim, c.rope_dim, c.o_groups
    );
    let _ = writeln!(
        out,
        "experts         {} routed, {} active, {} shared, inter {}",
        c.n_expert, c.n_expert_used, c.n_shared_expert, c.moe_inter
    );
    let sf = match c.score_func {
        ScoreFunc::SqrtSoftplus => "sqrtsoftplus",
        ScoreFunc::Softmax => "softmax",
        ScoreFunc::Sigmoid => "sigmoid",
    };
    let _ = writeln!(
        out,
        "router          {}, temp {:.3}, scale {:.3}, norm_topk {}, hash layers {}",
        sf, c.gate_temp, c.routed_scaling, c.norm_topk_prob as i32, c.n_hash_layer
    );
    let _ = writeln!(
        out,
        "indexer         topk {}, {} heads x {}",
        c.index_topk, c.index_n_heads, c.index_head_dim
    );
    let _ = writeln!(
        out,
        "candidate       source layer {}, {} blocks of {}",
        c.candidate_source_layer, c.candidate_topk_blocks, c.candidate_block
    );
    let _ = write!(out, "engram          layers");
    for (&layer, &rows) in c.engram_layers.iter().zip(c.engram_rows.iter()) {
        let _ = write!(out, " {layer}({rows} rows)");
    }
    let _ = writeln!(
        out,
        ", {} heads x {}, ngram<={}, vocab {}",
        c.engram_n_heads, c.engram_head_dim, c.engram_max_ngram, c.engram_vocab
    );
    let _ = write!(
        out,
        "dspark          block {}, {} experts ({} active), taps",
        c.dspark_block, c.dspark_n_expert, c.dspark_n_expert_used
    );
    for &t in &c.dspark_taps {
        let _ = write!(out, " {t}");
    }
    let _ = writeln!(
        out,
        "\n\nlayer schedule (ratio / kv-source / index-source / engram)"
    );
    for l in 0..c.n_layer {
        let kv = if c.is_kv_source(l) { "KV " } else { "   " };
        let idx = if c.is_index_source(l) { "IDX " } else { "    " };
        let eng = if c.is_engram_layer(l) { "ENGRAM" } else { "" };
        let _ = writeln!(out, "  {:2}  ratio {:<3} {kv}{idx}{eng}", l, c.ratio_for(l));
    }
    out
}

/// Computes FNV-64 hashes of every routed expert across the first `max_layers` layers using Rayon.
pub fn compute_exphash(r: &AffReader, max_layers: Option<u32>) -> Vec<(u32, u32, u64)> {
    let mut nl = r.layer_count() as u32;
    if let Some(lim) = max_layers {
        nl = nl.min(lim);
    }
    let mut tasks = Vec::new();
    for l in 0..nl {
        let ne = r.layer(l as usize).n_experts;
        for e in 0..ne {
            tasks.push((l, e));
        }
    }
    tasks
        .into_par_iter()
        .map(|(l, e)| (l, e, fnv64(r.expert_slice(l, e))))
        .collect()
}

/// Formats `aff-info` structural dump (without benchmark) identically to `tools/aff_info.cpp`.
pub fn format_aff_info(r: &AffReader, path_label: &str, show_experts: bool) -> String {
    use aff_core::format::AFF_FLAG_HAS_PROFILE;
    use std::fmt::Write;

    let h = r.header();
    let mut out = String::new();
    let _ = writeln!(out, "file            {path_label}");
    let _ = writeln!(out, "version         {}", h.version);
    let _ = writeln!(out, "size            {}", human_bytes(h.file_size));
    let _ = writeln!(
        out,
        "flags           {}",
        if (h.flags & AFF_FLAG_HAS_PROFILE) != 0 {
            "profile"
        } else {
            "none"
        }
    );
    let _ = writeln!(out, "metadata        {} bytes", h.meta_size);
    if h.meta_size > 0 && h.meta_size < 2048 {
        if let Ok(meta) = r.meta() {
            let _ = writeln!(out, "                {meta}");
        }
    }

    let _ = writeln!(out, "\nnon-expert tensors ({})", h.tensor_count);
    let _ = writeln!(
        out,
        "  {:<40} {:>12} {:>12} {:<10} {:>10} {:>14}",
        "name", "rows", "cols", "quant", "bytes", "file offset"
    );
    let mut tensor_bytes = 0u64;
    for t in r.tensors() {
        let d = &t.desc;
        let bytes = d.data_size + d.scale_size;
        tensor_bytes += bytes;
        let name = tensor_entry_name(t);
        let _ = writeln!(
            out,
            "  {:<40} {:>12} {:>12} {:<10} {:>10} {:>14}",
            name,
            d.rows,
            d.cols,
            quant_name_u32(d.quant),
            human_bytes(bytes),
            h.tensor_data_off + t.blob_off + d.data_off
        );
    }
    let _ = writeln!(out, "  total non-expert: {}", human_bytes(tensor_bytes));

    let _ = writeln!(
        out,
        "\nexpert pool: {} at offset {} ({} aligned)",
        human_bytes(h.expert_pool_size),
        h.expert_pool_off,
        if h.expert_pool_off % K_POOL_ALIGN == 0 {
            "2MiB"
        } else {
            "UNALIGNED!"
        }
    );
    let _ = writeln!(
        out,
        "  {:<6} {:>8} {:<10} {:<10} {:>14} {:>14}",
        "layer", "experts", "gate/up", "down", "stride", "layer total"
    );
    let mut total_experts = 0u64;
    for (i, l) in r.layers().iter().enumerate() {
        total_experts += l.n_experts as u64;
        let gu = if l.gate.quant == l.up.quant {
            quant_name_u32(l.gate.quant).to_string()
        } else {
            format!(
                "{}/{}",
                quant_name_u32(l.gate.quant),
                quant_name_u32(l.up.quant)
            )
        };
        let _ = writeln!(
            out,
            "  {:<6} {:>8} {:<10} {:<10} {:>14} {:>14}",
            i,
            l.n_experts,
            gu,
            quant_name_u32(l.down.quant),
            human_bytes(l.stride),
            human_bytes(l.stride * (l.n_experts as u64))
        );
    }
    let _ = writeln!(
        out,
        "  {} experts across {} layers",
        total_experts, h.layer_count
    );

    if let Some(prof) = r.profile() {
        let _ = writeln!(out, "\nexpert popularity profile: present");
        let mut off = 0usize;
        for (l, desc) in r.layers().iter().take(4).enumerate() {
            let n = desc.n_experts as usize;
            if off + n > prof.len() {
                break;
            }
            let slice = &prof[off..off + n];
            let mut sum = 0.0f64;
            let mut mx = 0.0f64;
            for &v in slice {
                let vf = v as f64;
                sum += vf;
                if vf > mx {
                    mx = vf;
                }
            }
            let ratio = if sum > 0.0 {
                mx / (sum / (n as f64))
            } else {
                0.0
            };
            let _ = writeln!(out, "  layer {l}: max/mean = {ratio:.2}x");
            off += n;
        }
    }

    if show_experts && h.layer_count > 0 {
        let layers = r.layers();
        let layout_key = |l: &aff_core::format::AffLayerDesc| {
            (
                l.gate.quant,
                l.up.quant,
                l.down.quant,
                l.stride,
                l.gate.rows,
                l.gate.cols,
                l.down.rows,
                l.down.cols,
            )
        };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        for i in 1..layers.len() {
            if layout_key(&layers[i]) != layout_key(&layers[start]) {
                ranges.push((start, i - 1));
                start = i;
            }
        }
        ranges.push((start, layers.len() - 1));

        let homogeneous = ranges.len() == 1;
        for (lo, hi) in ranges {
            let l = &layers[lo];
            if homogeneous {
                let _ = writeln!(out, "\nexpert 0 layout (layer 0)");
            } else if lo == hi {
                let _ = writeln!(out, "\nexpert 0 layout (layer {lo})");
            } else {
                let _ = writeln!(out, "\nexpert 0 layout (layers {lo}-{hi})");
            }
            for (label, m) in [("gate", &l.gate), ("up", &l.up), ("down", &l.down)] {
                let _ = writeln!(
                    out,
                    "  {:<6} [{:>5} x {:>5}] {:<8}  data@{:<9}{:>9}B  scale@{:<9}{:>7}B  rscale@{:<9}{:>6}B",
                    label,
                    m.rows,
                    m.cols,
                    quant_name_u32(m.quant),
                    m.data_off,
                    m.data_size,
                    m.scale_off,
                    m.scale_size,
                    m.rscale_off,
                    m.rscale_size
                );
            }
            let _ = writeln!(out, "  stride {} B", l.stride);
        }
    }

    out
}

#[derive(Clone, Debug)]
pub struct Fp8CheckEntry {
    pub name: String,
    pub grid: u64,
    pub rel: f64,
    pub maxabs: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Fp8CheckReport {
    pub lines: Vec<String>,
    pub entries: Vec<Fp8CheckEntry>,
    pub worst_rel: f64,
    pub bad: usize,
    pub checked: usize,
}

/// Compares every FP8 tensor in `r` against its checkpoint source in `ckpt_dir`.
pub fn verify_fp8_container<P: AsRef<Path>>(
    r: &AffReader,
    ckpt_dir: P,
) -> Result<Fp8CheckReport, ToolFailure> {
    let idx_path = ckpt_dir.as_ref().join("model.safetensors.index.json");
    let wmap = load_safetensors_index(&idx_path)
        .map_err(|e| ToolFailure::Fatal(e.to_string()))?;

    let ren = |kind: &str| -> Option<&'static str> {
        match kind {
            "attn_q_a" => Some("attn.wq_a"),
            "attn_q_b" => Some("attn.wq_b"),
            "attn_kv" => Some("attn.wkv"),
            "attn_out_a" => Some("attn.wo_a"),
            "attn_out_b" => Some("attn.wo_b"),
            "shexp_gate" => Some("ffn.shared_experts.w1"),
            "shexp_up" => Some("ffn.shared_experts.w3"),
            "shexp_down" => Some("ffn.shared_experts.w2"),
            "idx_wq_b" => Some("attn.indexer.wq_b"),
            "engram_wkv" => Some("engram.wkv"),
            _ => None,
        }
    };

    let mut cache = ShardCache::new(ckpt_dir.as_ref());
    let mut rep = Fp8CheckReport::default();

    for e in r.tensors() {
        if e.desc.quant != AffQuant::Fp8E4M3 as u32 {
            continue;
        }
        let name = tensor_entry_name(e);
        let Some(rest) = name.strip_prefix("blk.") else {
            rep.lines.push(format!("skip {name}"));
            continue;
        };
        let Some(dot) = rest.find('.') else {
            rep.lines.push(format!("skip {name}"));
            continue;
        };
        let layer_str = &rest[..dot];
        let kind = &rest[dot + 1..];
        let Some(mapped) = ren(kind) else {
            rep.lines.push(format!("skip {name} (no source rule)"));
            continue;
        };
        let sname = format!("layers.{layer_str}.{mapped}");
        let wkey = format!("{sname}.weight");
        let Some(w_shard) = wmap.get(&wkey) else {
            rep.lines.push(format!("MISSING source {sname}"));
            rep.bad += 1;
            continue;
        };
        let wf = cache
            .get_or_open(w_shard)
            .map_err(|err| ToolFailure::Fatal(err.to_string()))?;
        let Some(sw) = wf.find(&wkey) else {
            rep.lines.push(format!("MISSING source {sname}"));
            rep.bad += 1;
            continue;
        };
        let (sc_name, sc_shard) = find_fp8_scale_in_map(&wmap, &wkey).ok_or_else(|| {
            ToolFailure::Fatal(format!("missing scale for {wkey}"))
        })?;
        let sf = cache
            .get_or_open(sc_shard)
            .map_err(|err| ToolFailure::Fatal(err.to_string()))?;
        let Some(ss) = sf.find(&sc_name) else {
            return Err(ToolFailure::Fatal(format!("missing scale tensor {sc_name}")));
        };

        let rows = e.desc.rows;
        let cols = e.desc.cols;
        let n = (rows * cols) as usize;
        let g = fp8_scale_grid(sw, ss).unwrap_or(128);

        let mut a = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        let aff_sc = r.tensor_scales(e).unwrap_or(&[]);
        if !fp8_block_dequant(r.tensor_data(e), aff_sc, rows, cols, 128, 128, &mut a) {
            return Err(ToolFailure::Fatal(format!("dequant failed for {name}")));
        }
        if !fp8_block_dequant(
            wf.tensor_bytes(sw),
            sf.tensor_bytes(ss),
            rows,
            cols,
            g,
            g,
            &mut b,
        ) {
            return Err(ToolFailure::Fatal(format!(
                "source dequant failed for {wkey}"
            )));
        }

        let (e2, t2, mx) = if n >= 65536 {
            a.par_chunks(16384)
                .zip(b.par_chunks(16384))
                .map(|(ac, bc)| {
                    let mut le2 = 0.0f64;
                    let mut lt2 = 0.0f64;
                    let mut lmx = 0.0f64;
                    for (&va, &vb) in ac.iter().zip(bc.iter()) {
                        let d = (va as f64) - (vb as f64);
                        le2 += d * d;
                        lt2 += (vb as f64) * (vb as f64);
                        let ad = d.abs();
                        if ad > lmx {
                            lmx = ad;
                        }
                    }
                    (le2, lt2, lmx)
                })
                .reduce(
                    || (0.0, 0.0, 0.0),
                    |x, y| (x.0 + y.0, x.1 + y.1, x.2.max(y.2)),
                )
        } else {
            let mut e2 = 0.0f64;
            let mut t2 = 0.0f64;
            let mut mx = 0.0f64;
            for (&va, &vb) in a.iter().zip(b.iter()) {
                let d = (va as f64) - (vb as f64);
                e2 += d * d;
                t2 += (vb as f64) * (vb as f64);
                mx = mx.max(d.abs());
            }
            (e2, t2, mx)
        };

        let rel = if t2 == 0.0 {
            if e2 == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            (e2 / t2).sqrt()
        };
        rep.worst_rel = rep.worst_rel.max(rel);
        rep.checked += 1;
        let is_bad = rel > 1e-5 || !rel.is_finite();
        if is_bad {
            rep.bad += 1;
        }
        rep.lines.push(format!(
            "{name:<26} grid {g:3}  rel {rel:.2e}  maxabs {mx:.2e}{}",
            if is_bad { "  <-- BAD" } else { "" }
        ));
        rep.entries.push(Fp8CheckEntry {
            name: name.to_owned(),
            grid: g,
            rel,
            maxabs: mx,
        });
    }

    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv64_and_human_bytes_match_cpp() {
        assert_eq!(fnv64(b""), FNV64_OFFSET_BASIS);
        // Matches C++ `1469598103934665603ull` seed in aff_exphash.cpp / aff_quantize.cpp
        let mut expected = FNV64_OFFSET_BASIS;
        for &b in b"hello" {
            expected ^= b as u64;
            expected = expected.wrapping_mul(FNV64_PRIME);
        }
        assert_eq!(fnv64(b"hello"), expected);
        assert_eq!(human_bytes(512), "512.00 B");
        assert_eq!(human_bytes(2048), "2.00 KiB");
        assert_eq!(human_bytes(3 * 1024 * 1024), "3.00 MiB");
        assert_eq!(atoi_i32("  -42abc"), -42);
        assert_eq!(atoi_i32("notanint"), 0);
    }

    #[test]
    fn fp8_reblock_preserves_values_within_tolerance() {
        let rows = 128u64;
        let cols = 128u64;
        let mut w = vec![0x38u8; (rows * cols) as usize];
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((i as u8 % 16) + 0x30) | if i % 2 == 0 { 0x80 } else { 0 };
        }
        let mut sc = vec![127u8; 16];
        sc[0] = 129;
        sc[5] = 126;

        let (rb_w, rb_s) = fp8_reblock_32_to_128(&w, &sc, rows, cols).unwrap();
        assert_eq!(rb_w.len(), (rows * cols) as usize);
        assert_eq!(rb_s, vec![129]);

        let mut a = vec![0.0f32; (rows * cols) as usize];
        let mut b = vec![0.0f32; (rows * cols) as usize];
        assert!(fp8_block_dequant(&w, &sc, rows, cols, 32, 32, &mut a));
        assert!(fp8_block_dequant(&rb_w, &rb_s, rows, cols, 128, 128, &mut b));
        let mut e2 = 0.0f64;
        let mut t2 = 0.0f64;
        for (&va, &vb) in a.iter().zip(b.iter()) {
            let d = (va as f64) - (vb as f64);
            e2 += d * d;
            t2 += (va as f64) * (va as f64);
        }
        let rel = (e2 / t2).sqrt();
        assert!(rel < 1e-5, "reblock rel error {rel}");
    }

    #[test]
    fn cfgcheck_formats_v4_and_v41_schedules() {
        let json = r#"{
            "model_type": "deepseek_v41",
            "text_config": {
                "num_hidden_layers": 3,
                "hidden_size": 256,
                "kv_source_layer_ids": [1],
                "index_source_layer_ids": [1, 2],
                "engram_layer_ids": [2],
                "engram_num_embeddings": [1000],
                "compress_ratios": [0, 4, 1],
                "scoring_func": "softmax",
                "dspark_target_layer_ids": [2, 0]
            }
        }"#;
        let c = ModelConfig::from_json(json).unwrap();
        let out = format_cfgcheck(&c);
        assert!(out.contains("arch            deepseek_v41"));
        assert!(out.contains("router          softmax"));
        assert!(out.contains("engram          layers 2(1000 rows)"));
        assert!(out.contains("taps 0 2"));
        assert!(out.contains("   0  ratio 0   "));
        assert!(out.contains("   1  ratio 4   KV IDX "));
        assert!(out.contains("   2  ratio 1      IDX ENGRAM"));
    }
}
