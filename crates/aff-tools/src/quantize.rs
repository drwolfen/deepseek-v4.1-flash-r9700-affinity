//! Multithreaded `.aff` quantizer (`aff-quantize`) with full CLI parity to `tools/aff_quantize.cpp`.

use crate::{
    configure_rayon_threads, find_fp8_scale_in_map, fnv64_with_seed, fp8_passthrough_ok,
    fp8_reblock_32_to_128, fp8_scale_grid, load_tensor_as_f32, tensor_entry_name, ShardCache,
    ToolFailure, FNV64_OFFSET_BASIS,
};
use aff_core::format::{
    quant_data_bytes, quant_scale_bytes, AffQuant, ExpertGeometry,
};
use aff_core::ModelConfig;
use aff_format::{AffReader, AffWriter, ExpertData, LayerDecl, MatrixData, TensorDecl};
use aff_quant::{
    build_codebook_search, collect_normalized_samples, expert_quant_spec, fit_codebook,
    float_to_bf16, mxfp4_dequant, pack_codebook_e4m3_quads, project_codebook_e4m3,
    quantize_matrix, randomized_hadamard_block32_rows, unpack_codebook_e4m3_quads, Codebook,
    CodebookSearch, ImatrixFile, NibbleOrder, QuantSpec, QuantizedMatrix,
    K_HADAMARD_BLOCK32_MASK,
};
use aff_safetensors::{load_safetensors_index, SafeTensorsFile, StTensor};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const K_EXPERT_QUANT: AffQuant = AffQuant::Q2P875Q4;
const K_CB_MAGIC: [u8; 8] = *b"AFFCB001";
const K_EX_MAGIC: [u8; 8] = *b"AFFX0001";

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ExHeader {
    magic: [u8; 8],
    layer: u32,
    n_expert: u32,
    cb_hash: u64,
    imat_size: u64,
    reserved: [u64; 4],
}

const _: () = assert!(std::mem::size_of::<ExHeader>() == 64);

#[derive(Clone, Debug)]
pub struct QuantizeOptions {
    pub src: PathBuf,
    pub out: PathBuf,
    pub want_layers: i32,
    pub imat_path: Option<PathBuf>,
    pub nthread: usize,
    pub dspark: bool,
    pub use_hadamard: bool,
    pub cb_from: Option<PathBuf>,
    pub cb_out: Option<PathBuf>,
    pub cb_raw: Option<PathBuf>,
    pub cb_spread: bool,
    pub ex_dir: Option<PathBuf>,
    pub ex_from: Option<PathBuf>,
    pub lr_begin: i32,
    pub lr_end: i32,
    pub mxfp4_layers: Option<String>,
    pub mxfp4_down_layers: Option<String>,
    pub reuse_aff: Option<PathBuf>,
}

impl Default for QuantizeOptions {
    fn default() -> Self {
        let nthread = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            src: PathBuf::new(),
            out: PathBuf::from("model.aff"),
            want_layers: -1,
            imat_path: None,
            nthread,
            dspark: false,
            use_hadamard: false,
            cb_from: None,
            cb_out: None,
            cb_raw: None,
            cb_spread: false,
            ex_dir: None,
            ex_from: None,
            lr_begin: 0,
            lr_end: -1,
            mxfp4_layers: None,
            mxfp4_down_layers: None,
            reuse_aff: None,
        }
    }
}

/// Parses a comma/range layer specification such as `"24-30,32"` or `"0-39"`.
pub fn parse_layer_spec(spec: &str) -> Result<BTreeSet<usize>, ToolFailure> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(ToolFailure::Usage(
            "error: layer spec cannot be empty".into(),
        ));
    }
    let mut out = BTreeSet::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(ToolFailure::Usage(format!(
                "error: invalid layer spec '{spec}'"
            )));
        }
        if let Some((a_s, b_s)) = tok.split_once('-') {
            let a = a_s.trim().parse::<usize>().map_err(|_| {
                ToolFailure::Usage(format!("error: invalid layer spec '{spec}'"))
            })?;
            let b = b_s.trim().parse::<usize>().map_err(|_| {
                ToolFailure::Usage(format!("error: invalid layer spec '{spec}'"))
            })?;
            if a > b {
                return Err(ToolFailure::Usage(format!(
                    "error: inverted layer range '{tok}' in '{spec}'"
                )));
            }
            for l in a..=b {
                out.insert(l);
            }
        } else {
            let l = tok.parse::<usize>().map_err(|_| {
                ToolFailure::Usage(format!("error: invalid layer spec '{spec}'"))
            })?;
            out.insert(l);
        }
    }
    Ok(out)
}

fn extract_model_type(v: &Value) -> Option<&str> {
    v.get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|m| m.as_str())
        .or_else(|| v.get("model_type").and_then(|m| m.as_str()))
}

fn cfg_val<'a>(root: &'a Value, key: &str) -> Option<&'a Value> {
    root.get("text_config")
        .and_then(|tc| tc.get(key))
        .or_else(|| root.get(key))
}

fn cfg_int(root: &Value, key: &str, dflt: i64) -> i64 {
    cfg_val(root, key)
        .and_then(|v| v.as_i64().or_else(|| v.as_u64().map(|u| u as i64)))
        .unwrap_or(dflt)
}

fn cfg_int_array(root: &Value, key: &str) -> Vec<i32> {
    cfg_val(root, key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect()
        })
        .unwrap_or_default()
}

fn codebook_hash(cb: &Codebook) -> u64 {
    let mut dims_bytes = [0u8; 12];
    dims_bytes[0..4].copy_from_slice(&cb.pair.to_le_bytes());
    dims_bytes[4..8].copy_from_slice(&cb.variants.to_le_bytes());
    dims_bytes[8..12].copy_from_slice(&cb.k.to_le_bytes());
    let mut h = fnv64_with_seed(&dims_bytes, FNV64_OFFSET_BASIS);
    for &v in &cb.v {
        h = fnv64_with_seed(&v.to_le_bytes(), h);
    }
    h
}

fn save_codebook_raw(path: &Path, cb: &Codebook) -> Result<(), String> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let mut f = File::create(&tmp).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    f.write_all(&K_CB_MAGIC)
        .and_then(|_| f.write_all(&cb.pair.to_le_bytes()))
        .and_then(|_| f.write_all(&cb.variants.to_le_bytes()))
        .and_then(|_| f.write_all(&cb.k.to_le_bytes()))
        .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    for &v in &cb.v {
        f.write_all(&v.to_le_bytes())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    }
    f.sync_all()
        .map_err(|e| format!("sync {}: {e}", tmp.display()))?;
    drop(f);
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
}

fn load_codebook_raw(path: &Path) -> Result<Codebook, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() < 20 || bytes[..8] != K_CB_MAGIC {
        return Err(format!("{} is not a raw codebook", path.display()));
    }
    let pair = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let variants = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let k = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let n = (pair as usize)
        .checked_mul(variants as usize)
        .and_then(|x| x.checked_mul(k as usize))
        .ok_or_else(|| "codebook dimension overflow".to_string())?;
    if bytes.len() != 20 + n * 4 {
        return Err(format!("{} has wrong payload size", path.display()));
    }
    let mut v = Vec::with_capacity(n);
    for chunk in bytes[20..].chunks_exact(4) {
        v.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(Codebook {
        v,
        pair,
        variants,
        k,
    })
}

fn ex_path(dir: &Path, layer: usize) -> PathBuf {
    dir.join(format!("L{layer:03}.affx"))
}

fn ex_header_to_bytes(h: &ExHeader) -> &[u8] {
    unsafe { std::slice::from_raw_parts((h as *const ExHeader) as *const u8, 64) }
}

fn ex_header_from_bytes(b: &[u8]) -> Option<ExHeader> {
    if b.len() < 64 {
        return None;
    }
    let mut h = ExHeader::default();
    h.magic.copy_from_slice(&b[0..8]);
    h.layer = u32::from_le_bytes(b[8..12].try_into().unwrap());
    h.n_expert = u32::from_le_bytes(b[12..16].try_into().unwrap());
    h.cb_hash = u64::from_le_bytes(b[16..24].try_into().unwrap());
    h.imat_size = u64::from_le_bytes(b[24..32].try_into().unwrap());
    for i in 0..4 {
        let s = 32 + i * 8;
        h.reserved[i] = u64::from_le_bytes(b[s..s + 8].try_into().unwrap());
    }
    Some(h)
}

fn pwrite_all_fd(fd: i32, mut buf: &[u8], mut off: u64) -> Result<(), String> {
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
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("pwrite: {err}"));
        }
        if rc == 0 {
            return Err("pwrite returned 0".into());
        }
        let n = rc as usize;
        buf = &buf[n..];
        off += n as u64;
    }
    Ok(())
}

struct OutputLock {
    fd: i32,
    path: PathBuf,
}

impl OutputLock {
    fn acquire(out_path: &Path) -> Result<Self, String> {
        let lock_path = PathBuf::from(format!("{}.lock", out_path.display()));
        let c_path = CString::new(lock_path.as_os_str().as_bytes())
            .map_err(|_| format!("invalid lock path {}", lock_path.display()))?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o644) };
        if fd < 0 {
            return Err(format!("cannot create {}", lock_path.display()));
        }
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            unsafe { libc::close(fd) };
            return Err(format!(
                "error: another aff-quantize is already writing {}\n       (holding {}). Refusing to interleave.",
                out_path.display(),
                lock_path.display()
            ));
        }
        Ok(Self { fd, path: lock_path })
    }

    fn release(mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::flock(self.fd, libc::LOCK_UN);
                libc::close(self.fd);
            }
            self.fd = -1;
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Drop for OutputLock {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::flock(self.fd, libc::LOCK_UN);
                libc::close(self.fd);
            }
            self.fd = -1;
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn read_raw_mxfp4_slices<'a>(
    wfile: &'a SafeTensorsFile,
    sfile: &'a SafeTensorsFile,
    wname: &str,
    sname: &str,
    expected_rows: u64,
    expected_cols: u64,
) -> Result<(&'a [u8], &'a [u8]), String> {
    let wt = wfile.find(wname).ok_or_else(|| format!("missing {wname}"))?;
    let sc = sfile.find(sname).ok_or_else(|| format!("missing {sname}"))?;
    if wt.shape.len() != 2 || sc.shape.len() != 2 {
        return Err(format!("{wname}/{sname} must be 2D"));
    }
    let rows = wt.shape[0] as u64;
    let cols = (wt.shape[1] as u64) * 2;
    if rows != expected_rows || cols != expected_cols || cols % 32 != 0 {
        return Err(format!(
            "{wname}: shape [{rows}, {cols}] != expected [{expected_rows}, {expected_cols}]"
        ));
    }
    if sc.shape[0] as u64 != rows || (sc.shape[1] as u64) * 32 != cols {
        return Err(format!(
            "{sname}: scale shape {:?} incompatible with [{rows}, {cols}]",
            sc.shape
        ));
    }
    let data = wfile.tensor_bytes(wt);
    let scales = sfile.tensor_bytes(sc);
    let want_data = quant_data_bytes(AffQuant::MxFp4, rows * cols);
    let want_scales = quant_scale_bytes(AffQuant::MxFp4, rows * cols);
    if data.len() as u64 != want_data || scales.len() as u64 != want_scales {
        return Err(format!(
            "{wname}: byte size ({}, {}) != expected ({want_data}, {want_scales})",
            data.len(),
            scales.len()
        ));
    }
    Ok((data, scales))
}

fn encode_one_expert(
    st: &SafeTensorsFile,
    sp: &str,
    l: usize,
    e: usize,
    geom: &ExpertGeometry,
    gcb: &Codebook,
    gsearch: Option<&CodebookSearch>,
    imat: Option<&ImatrixFile>,
    use_hadamard: bool,
    deq: &mut Vec<f32>,
) -> Result<[QuantizedMatrix; 3], String> {
    let base = format!("{sp}{l}.ffn.experts.{e}.");
    let which = ["w1", "w3", "w2"];
    let quants = [geom.gate_q, geom.up_q, geom.down_q];
    let dims = [
        (geom.intermediate, geom.hidden),
        (geom.intermediate, geom.hidden),
        (geom.hidden, geom.intermediate),
    ];
    let mut out = [
        QuantizedMatrix::default(),
        QuantizedMatrix::default(),
        QuantizedMatrix::default(),
    ];
    for m in 0..3 {
        let wname = format!("{base}{}.weight", which[m]);
        let sname = format!("{base}{}.scale", which[m]);
        let (exp_rows, exp_cols) = dims[m];
        if quants[m] == AffQuant::MxFp4 {
            let (data, scales) = read_raw_mxfp4_slices(st, st, &wname, &sname, exp_rows, exp_cols)?;
            out[m] = QuantizedMatrix {
                data: data.to_vec(),
                scales: scales.to_vec(),
                rscales: Vec::new(),
                rows: exp_rows,
                cols: exp_cols,
                spec: QuantSpec::default(),
                variant_split: 0.0,
            };
            continue;
        }
        let wt = st
            .find(&wname)
            .ok_or_else(|| format!("missing {wname}"))?;
        let sc = st
            .find(&sname)
            .ok_or_else(|| format!("missing {sname}"))?;
        if wt.shape.len() != 2 {
            return Err(format!("{wname} is not 2D"));
        }
        let rows = wt.shape[0] as u64;
        let cols = (wt.shape[1] as u64) * 2;
        deq.resize((rows * cols) as usize, 0.0);
        if !mxfp4_dequant(
            st.tensor_bytes(wt),
            st.tensor_bytes(sc),
            rows,
            cols,
            deq,
            NibbleOrder::LowFirst,
        ) {
            return Err(format!("mxfp4_dequant failed on {wname}"));
        }
        if use_hadamard {
            randomized_hadamard_block32_rows(deq, rows, cols, K_HADAMARD_BLOCK32_MASK);
        }
        let imp = imat.and_then(|im| {
            let gg = ImatrixFile::gguf_name_for_expert(l as u32, which[m])?;
            let v = im.importance(&gg, e as u64)?;
            (v.len() == cols as usize).then_some(v)
        });
        let mspec = expert_quant_spec(quants[m] as u32);
        out[m] = quantize_matrix(deq, rows, cols, &mspec, gcb, imp.as_deref(), gsearch)?;
    }
    Ok(out)
}

fn run_reuse_aff(
    opts: &QuantizeOptions,
    reuse_path: &Path,
    mxfp4_set: &BTreeSet<usize>,
    mxfp4_down_set: &BTreeSet<usize>,
) -> Result<(), ToolFailure> {
    if opts.ex_dir.is_some()
        || opts.ex_from.is_some()
        || opts.cb_out.is_some()
        || opts.cb_from.is_some()
        || opts.cb_raw.is_some()
    {
        return Err(ToolFailure::Usage(
            "error: --reuse-aff cannot be combined with --experts-dir, --experts-from, or --codebook*".into(),
        ));
    }
    let same_path = match (fs::canonicalize(reuse_path), fs::canonicalize(&opts.out)) {
        (Ok(a), Ok(b)) => a == b,
        _ => reuse_path == opts.out,
    };
    if same_path {
        return Err(ToolFailure::Fatal(
            "error: --out must differ from --reuse-aff".into(),
        ));
    }

    let cfg_path = opts.src.join("config.json");
    let cfg_json = fs::read_to_string(&cfg_path)
        .map_err(|_| ToolFailure::Fatal(format!("error: no config.json in {}", opts.src.display())))?;
    let cfg_val: Value = serde_json::from_str(&cfg_json)
        .map_err(|e| ToolFailure::Fatal(format!("error: invalid config.json: {e}")))?;
    let src_cfg = ModelConfig::from_json(&cfg_json)
        .map_err(|e| ToolFailure::Fatal(format!("error: invalid checkpoint config.json: {e}")))?;

    let existing = AffReader::open(reuse_path)
        .map_err(|e| ToolFailure::Fatal(format!("error: open {}: {e}", reuse_path.display())))?;
    let existing_meta = existing
        .meta()
        .map_err(|e| ToolFailure::Fatal(format!("error: {} meta: {e}", reuse_path.display())))?;
    let existing_val: Value = serde_json::from_str(existing_meta)
        .map_err(|e| ToolFailure::Fatal(format!("error: {} invalid meta JSON: {e}", reuse_path.display())))?;
    let existing_cfg = ModelConfig::from_json(existing_meta)
        .map_err(|e| ToolFailure::Fatal(format!("error: {} invalid ModelConfig: {e}", reuse_path.display())))?;

    let src_mt = extract_model_type(&cfg_val);
    let ex_mt = extract_model_type(&existing_val);
    if !src_cfg.v41 || !existing_cfg.v41 || src_mt != ex_mt {
        return Err(ToolFailure::Fatal(format!(
            "error: --reuse-aff requires compatible deepseek_v41 model_type (src={}, existing={})",
            src_mt.unwrap_or("unknown"),
            ex_mt.unwrap_or("unknown"),
        )));
    }

    let n_expert = if opts.dspark {
        cfg_int(&cfg_val, "dspark_n_routed_experts", 128)
    } else {
        cfg_int(&cfg_val, "n_routed_experts", 256)
    } as usize;
    let hidden = cfg_int(&cfg_val, "hidden_size", 4096) as u64;
    let inter = cfg_int(&cfg_val, "moe_intermediate_size", 2048) as u64;

    let ex_layers = existing.layer_count() as usize;
    if ex_layers == 0 {
        return Err(ToolFailure::Fatal(format!(
            "error: {} has 0 layers",
            reuse_path.display()
        )));
    }
    let n_layer = if opts.want_layers > 0 {
        let wl = opts.want_layers as usize;
        if wl > ex_layers {
            return Err(ToolFailure::Fatal(format!(
                "error: --layers {wl} exceeds existing container layer count {ex_layers}"
            )));
        }
        wl
    } else {
        ex_layers
    };

    let mut ld: Vec<LayerDecl> = Vec::with_capacity(n_layer);
    let mut layer_existing_q: Vec<[AffQuant; 3]> = Vec::with_capacity(n_layer);
    for l in 0..n_layer {
        let ex_l = existing.layer(l);
        if ex_l.n_experts as usize != n_expert
            || ex_l.gate.rows != inter
            || ex_l.gate.cols != hidden
            || ex_l.up.rows != inter
            || ex_l.up.cols != hidden
            || ex_l.down.rows != hidden
            || ex_l.down.cols != inter
        {
            return Err(ToolFailure::Fatal(format!(
                "error: layer {l} geometry mismatch between {} and {}",
                reuse_path.display(),
                opts.src.display()
            )));
        }
        let ex_gq = AffQuant::from_u32(ex_l.gate.quant).ok_or_else(|| {
            ToolFailure::Fatal(format!("error: layer {l} unknown gate quant {}", ex_l.gate.quant))
        })?;
        let ex_uq = AffQuant::from_u32(ex_l.up.quant).ok_or_else(|| {
            ToolFailure::Fatal(format!("error: layer {l} unknown up quant {}", ex_l.up.quant))
        })?;
        let ex_dq = AffQuant::from_u32(ex_l.down.quant).ok_or_else(|| {
            ToolFailure::Fatal(format!("error: layer {l} unknown down quant {}", ex_l.down.quant))
        })?;
        layer_existing_q.push([ex_gq, ex_uq, ex_dq]);

        let (gate_q, up_q, down_q) = if mxfp4_set.contains(&l) {
            (AffQuant::MxFp4, AffQuant::MxFp4, AffQuant::MxFp4)
        } else if mxfp4_down_set.contains(&l) {
            (ex_gq, ex_uq, AffQuant::MxFp4)
        } else {
            (ex_gq, ex_uq, ex_dq)
        };
        ld.push(LayerDecl {
            n_experts: n_expert as u32,
            geom: ExpertGeometry {
                hidden,
                intermediate: inter,
                gate_q,
                up_q,
                down_q,
            },
        });
    }

    let need_q2 = ld.iter().any(|d| {
        d.geom.gate_q != AffQuant::MxFp4
            || d.geom.up_q != AffQuant::MxFp4
            || d.geom.down_q != AffQuant::MxFp4
    });
    if need_q2 && existing.find_tensor("__codebook").is_none() {
        return Err(ToolFailure::Fatal(format!(
            "error: Q2 layers remain, but {} has no __codebook tensor",
            reuse_path.display()
        )));
    }

    let mut td: Vec<TensorDecl> = Vec::with_capacity(existing.tensors().len());
    for t in existing.tensors() {
        let name = tensor_entry_name(t).to_owned();
        let quant = AffQuant::from_u32(t.desc.quant).ok_or_else(|| {
            ToolFailure::Fatal(format!("error: tensor {name} has unknown quant {}", t.desc.quant))
        })?;
        td.push(TensorDecl {
            name,
            rows: t.desc.rows,
            cols: t.desc.cols,
            quant,
        });
    }

    println!(
        "reuse-aff: {} -> {} ({n_layer} layers, {n_expert} experts, {} tensors)",
        reuse_path.display(),
        opts.out.display(),
        td.len()
    );

    let lock = OutputLock::acquire(&opts.out).map_err(ToolFailure::Fatal)?;
    let mut writer = AffWriter::begin(&opts.out, existing_meta, &ld, &td)
        .map_err(|e| ToolFailure::Fatal(format!("begin: {e}")))?;

    // Copy __codebook and all dense tensors verbatim.
    (0..td.len())
        .into_par_iter()
        .try_for_each(|i| -> Result<(), String> {
            let e = existing.tensor_at(i);
            let md = MatrixData {
                data: existing.tensor_data(e),
                scales: existing.tensor_scales(e).unwrap_or(&[]),
                rscales: existing.tensor_rscales(e).unwrap_or(&[]),
            };
            writer
                .write_tensor(&td[i].name, &md)
                .map_err(|err| format!("tensor {}: {err}", td[i].name))
        })
        .map_err(ToolFailure::Fatal)?;

    let need_src_any = (0..n_layer).any(|l| {
        let g = &ld[l].geom;
        let eq = &layer_existing_q[l];
        [g.gate_q, g.up_q, g.down_q]
            .into_iter()
            .enumerate()
            .any(|(m, tq)| tq == AffQuant::MxFp4 && (eq[m] != AffQuant::MxFp4 || mxfp4_set.contains(&l) || (m == 2 && mxfp4_down_set.contains(&l))))
    });

    let wmap = if need_src_any {
        load_safetensors_index(opts.src.join("model.safetensors.index.json"))
            .map_err(|e| ToolFailure::Fatal(format!("index: {e}")))?
    } else {
        HashMap::new()
    };

    let sp = if opts.dspark { "mtp." } else { "layers." };
    let which = ["w1", "w3", "w2"];
    let mut shard_cache = ShardCache::new(&opts.src);
    let t0 = Instant::now();
    let done = AtomicU64::new(0);
    let total = (n_layer * n_expert) as u64;

    for l in 0..n_layer {
        let g = &ld[l].geom;
        let eq = &layer_existing_q[l];
        let target_qs = [g.gate_q, g.up_q, g.down_q];
        let dims = [
            (g.intermediate, g.hidden),
            (g.intermediate, g.hidden),
            (g.hidden, g.intermediate),
        ];
        let from_src = [
            target_qs[0] == AffQuant::MxFp4 && (eq[0] != AffQuant::MxFp4 || mxfp4_set.contains(&l)),
            target_qs[1] == AffQuant::MxFp4 && (eq[1] != AffQuant::MxFp4 || mxfp4_set.contains(&l)),
            target_qs[2] == AffQuant::MxFp4
                && (eq[2] != AffQuant::MxFp4
                    || mxfp4_set.contains(&l)
                    || mxfp4_down_set.contains(&l)),
        ];

        for m in 0..3 {
            if !from_src[m] && target_qs[m] != eq[m] {
                return Err(ToolFailure::Fatal(format!(
                    "error: layer {l} matrix {m} cannot convert {:?} -> {:?} via --reuse-aff",
                    eq[m], target_qs[m]
                )));
            }
        }

        let mut layer_shards: HashMap<String, Arc<SafeTensorsFile>> = HashMap::new();
        if from_src.iter().any(|&b| b) {
            let mut needed: BTreeSet<&str> = BTreeSet::new();
            for e in 0..n_expert {
                for (m, &use_src) in from_src.iter().enumerate() {
                    if !use_src {
                        continue;
                    }
                    let base = format!("{sp}{l}.ffn.experts.{e}.{}.", which[m]);
                    for suf in ["weight", "scale"] {
                        let k = format!("{base}{suf}");
                        let sh = wmap.get(&k).ok_or_else(|| {
                            ToolFailure::Fatal(format!("error: missing {k} in safetensors index"))
                        })?;
                        needed.insert(sh.as_str());
                    }
                }
            }
            shard_cache
                .preload_parallel(needed.iter().copied())
                .map_err(|e| ToolFailure::Fatal(format!("shard preload: {e}")))?;
            for sh in needed {
                let f = shard_cache
                    .get_or_open(sh)
                    .map_err(|e| ToolFailure::Fatal(format!("open shard {sh}: {e}")))?;
                layer_shards.insert(sh.to_owned(), f);
            }
        }

        (0..n_expert)
            .into_par_iter()
            .try_for_each(|e| -> Result<(), String> {
                let ev = existing.expert(l as u32, e as u32);
                let ex_mats = [ev.gate, ev.up, ev.down];
                let mut mats = [MatrixData::default(); 3];
                for m in 0..3 {
                    if from_src[m] {
                        let base = format!("{sp}{l}.ffn.experts.{e}.{}.", which[m]);
                        let wname = format!("{base}weight");
                        let sname = format!("{base}scale");
                        let wsh = wmap
                            .get(&wname)
                            .ok_or_else(|| format!("missing {wname} in index"))?;
                        let ssh = wmap
                            .get(&sname)
                            .ok_or_else(|| format!("missing {sname} in index"))?;
                        let wf = layer_shards
                            .get(wsh.as_str())
                            .ok_or_else(|| format!("shard {wsh} not loaded"))?;
                        let sf = layer_shards
                            .get(ssh.as_str())
                            .ok_or_else(|| format!("shard {ssh} not loaded"))?;
                        let (data, scales) =
                            read_raw_mxfp4_slices(wf, sf, &wname, &sname, dims[m].0, dims[m].1)?;
                        mats[m] = MatrixData {
                            data,
                            scales,
                            rscales: &[],
                        };
                    } else {
                        mats[m] = MatrixData {
                            data: ex_mats[m].data,
                            scales: ex_mats[m].scales.unwrap_or(&[]),
                            rscales: ex_mats[m].rscales.unwrap_or(&[]),
                        };
                    }
                }
                let ed = ExpertData {
                    gate: mats[0],
                    up: mats[1],
                    down: mats[2],
                };
                writer
                    .write_expert(l as u32, e as u32, &ed)
                    .map_err(|err| format!("write L{l} E{e}: {err}"))?;
                done.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .map_err(ToolFailure::Fatal)?;
    }

    if let Some(prof) = existing.profile() {
        let want = n_layer * n_expert;
        if prof.len() < want {
            return Err(ToolFailure::Fatal(format!(
                "error: existing profile has {} entries, need {want}",
                prof.len()
            )));
        }
        writer
            .write_profile(&prof[..want])
            .map_err(|e| ToolFailure::Fatal(format!("profile: {e}")))?;
    }

    lock.release();

    let missing_exps = writer.missing_experts();
    if missing_exps > 0 {
        return Err(ToolFailure::Fatal(format!(
            "error: {missing_exps} experts unwritten — container is unusable"
        )));
    }
    writer
        .finalize()
        .map_err(|e| ToolFailure::Fatal(format!("finalize: {e}")))?;
    println!(
        "done     : {}/{total} experts, {:.1} GiB in {:.1} s",
        done.load(Ordering::Relaxed),
        (writer.file_size() as f64) / 1_073_741_824.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn run_quantize(opts: &QuantizeOptions) -> Result<(), ToolFailure> {
    if opts.src.as_os_str().is_empty() {
        return Err(ToolFailure::Usage("error: --src is required".into()));
    }
    let nthread = opts.nthread.max(1);
    configure_rayon_threads(nthread);

    let mxfp4_set = opts
        .mxfp4_layers
        .as_deref()
        .map(parse_layer_spec)
        .transpose()?
        .unwrap_or_default();
    let mxfp4_down_set = opts
        .mxfp4_down_layers
        .as_deref()
        .map(parse_layer_spec)
        .transpose()?
        .unwrap_or_default();

    if let Some(reuse_path) = opts.reuse_aff.as_deref() {
        return run_reuse_aff(opts, reuse_path, &mxfp4_set, &mxfp4_down_set);
    }

    if opts.ex_dir.is_some() && opts.ex_from.is_some() {
        return Err(ToolFailure::Usage(
            "error: --experts-dir and --experts-from are exclusive".into(),
        ));
    }
    if opts.dspark && opts.cb_from.is_none() && opts.cb_raw.is_none() {
        return Err(ToolFailure::Usage(
            "error: --dspark needs --codebook <the main .aff>, because both\n       containers' experts decode through one global table"
                .into(),
        ));
    }

    let cfg_path = opts.src.join("config.json");
    let cfg_json = fs::read_to_string(&cfg_path)
        .map_err(|_| ToolFailure::Fatal(format!("error: no config.json in {}", opts.src.display())))?;
    if cfg_json.is_empty() {
        return Err(ToolFailure::Fatal(format!(
            "error: no config.json in {}",
            opts.src.display()
        )));
    }
    let cfg_val: Value = serde_json::from_str(&cfg_json)
        .map_err(|e| ToolFailure::Fatal(format!("error: invalid config.json: {e}")))?;

    let v41 = cfg_json.contains("\"deepseek_v41");
    let n_expert = if opts.dspark && v41 {
        cfg_int(&cfg_val, "dspark_n_routed_experts", 128)
    } else {
        cfg_int(&cfg_val, "n_routed_experts", 256)
    } as usize;
    let hidden = cfg_int(&cfg_val, "hidden_size", 4096) as u64;
    let inter = cfg_int(&cfg_val, "moe_intermediate_size", 2048) as u64;

    let wmap = load_safetensors_index(opts.src.join("model.safetensors.index.json"))
        .map_err(|e| ToolFailure::Fatal(format!("index: {e}")))?;

    let mut n_mtp = 0usize;
    while wmap.contains_key(&format!("mtp.{n_mtp}.attn.wkv.weight")) {
        n_mtp += 1;
    }
    if opts.dspark && n_mtp == 0 {
        return Err(ToolFailure::Fatal(format!(
            "error: --dspark but no mtp.* tensors in {}",
            opts.src.display()
        )));
    }

    let sp = if opts.dspark { "mtp." } else { "layers." };
    let dp = if opts.dspark { "mtp." } else { "blk." };
    let n_layer_total = if opts.dspark {
        n_mtp
    } else {
        cfg_int(&cfg_val, "num_hidden_layers", 43) as usize
    };
    let n_layer = if opts.want_layers > 0 && (opts.want_layers as usize) < n_layer_total {
        opts.want_layers as usize
    } else {
        n_layer_total
    };

    let imat: Option<ImatrixFile> = if !opts.dspark {
        if let Some(ip) = opts.imat_path.as_deref() {
            match ImatrixFile::open(ip) {
                Ok(im) => Some(im),
                Err(e) => {
                    eprintln!("warning: imatrix: {e}");
                    None
                }
            }
        } else {
            None
        }
    } else {
        if opts.imat_path.is_some() {
            eprintln!("note   : --imatrix ignored under --dspark (it is keyed by target layer)");
        }
        None
    };
    let have_imat = imat.is_some();

    let ld: Vec<LayerDecl> = (0..n_layer)
        .map(|l| {
            let (gate_q, up_q, down_q) = if mxfp4_set.contains(&l) {
                (AffQuant::MxFp4, AffQuant::MxFp4, AffQuant::MxFp4)
            } else if mxfp4_down_set.contains(&l) {
                (K_EXPERT_QUANT, K_EXPERT_QUANT, AffQuant::MxFp4)
            } else {
                (K_EXPERT_QUANT, K_EXPERT_QUANT, K_EXPERT_QUANT)
            };
            LayerDecl {
                n_experts: n_expert as u32,
                geom: ExpertGeometry {
                    hidden,
                    intermediate: inter,
                    gate_q,
                    up_q,
                    down_q,
                },
            }
        })
        .collect();
    let need_q2 = ld.iter().any(|d| {
        d.geom.gate_q != AffQuant::MxFp4
            || d.geom.up_q != AffQuant::MxFp4
            || d.geom.down_q != AffQuant::MxFp4
    });

    if (opts.ex_dir.is_some() || opts.ex_from.is_some()) && need_q2 && opts.cb_raw.is_none() {
        return Err(ToolFailure::Usage(
            "error: --experts-dir / --experts-from need --codebook-raw".into(),
        ));
    }
    if !need_q2 && opts.cb_out.is_some() {
        return Err(ToolFailure::Usage(
            "error: --codebook-out cannot be used when all layers are mxfp4".into(),
        ));
    }

    let spec = expert_quant_spec(K_EXPERT_QUANT as u32);
    println!(
        "source   : {} ({n_layer_total} layers, {n_expert} experts, hidden {hidden}, inter {inter})",
        opts.src.display()
    );
    let q_summary = if !need_q2 {
        "4.2500 bpw (mxfp4)".to_string()
    } else if mxfp4_set.is_empty() && mxfp4_down_set.is_empty() {
        format!("{:.4} bpw", spec.bpw())
    } else {
        format!("{:.4} bpw + mxfp4", spec.bpw())
    };
    println!(
        "quantise : {n_layer} layers -> {} at {q_summary}{}",
        opts.out.display(),
        if have_imat { " (imatrix-weighted)" } else { "" }
    );

    let mut td: Vec<TensorDecl> = Vec::new();
    let mut srcs: Vec<String> = Vec::new();
    let mut add = |name: String, src: String, rows: u64, cols: u64, quant: AffQuant| {
        td.push(TensorDecl {
            name,
            rows,
            cols,
            quant,
        });
        srcs.push(src);
    };

    let vocab = cfg_int(&cfg_val, "vocab_size", 129280) as u64;
    let n_hc = cfg_int(&cfg_val, "hc_mult", 4) as u64;
    let hc_dim = n_hc * hidden;
    let qr = cfg_int(&cfg_val, "q_lora_rank", 1024) as u64;
    let orank = cfg_int(&cfg_val, "o_lora_rank", 1024) as u64;
    let hd = cfg_int(&cfg_val, "head_dim", 512) as u64;
    let nh = cfg_int(&cfg_val, "num_attention_heads", 64) as u64;
    let ihd = cfg_int(&cfg_val, "index_head_dim", 128) as u64;
    let inh = cfg_int(&cfg_val, "index_n_heads", 64) as u64;
    let n_used = cfg_int(&cfg_val, "num_experts_per_tok", 6) as u64;
    let n_hash = cfg_int(&cfg_val, "num_hash_layers", 3) as usize;
    let ratios = cfg_int_array(&cfg_val, "compress_ratios");

    if need_q2 {
        let cb_cols = (spec.variants() as u64)
            * (spec.lut_size() as u64)
            * if spec.pair == 4 { 1 } else { spec.pair as u64 };
        add("__codebook".into(), String::new(), 1, cb_cols, AffQuant::F32);
    }

    let mrank = cfg_int(&cfg_val, "dspark_markov_rank", 256) as u64;
    let taps = cfg_int_array(&cfg_val, "dspark_target_layer_ids");

    let mut shard_cache = ShardCache::new(&opts.src);

    if v41 {
        let mut needed_shards: BTreeSet<&str> = BTreeSet::new();
        for (name, shard) in &wmap {
            if !name.contains(".experts.")
                && !name.contains(".engram.embed.")
                && !name.starts_with("vision.")
                && !name.starts_with("aligner.")
                && !name.starts_with("image_")
            {
                needed_shards.insert(shard.as_str());
            }
        }
        shard_cache
            .preload_parallel(needed_shards)
            .map_err(|e| ToolFailure::Fatal(format!("shard preload: {e}")))?;

        let src_tensor = |cache: &mut ShardCache, name: &str| -> Option<StTensor> {
            let shard = wmap.get(name)?;
            let f = cache.get_or_open(shard).ok()?;
            f.find(name).cloned()
        };

        let mut mapped: HashSet<String> = HashSet::new();
        let mut map_err = false;
        let mut addv = |n: String, s: String, optional: bool| {
            let Some(t) = src_tensor(&mut shard_cache, &s) else {
                if !optional {
                    eprintln!("error: V4.1 map: {s} not in checkpoint");
                    map_err = true;
                }
                return;
            };
            mapped.insert(s.clone());
            if t.shape.len() == 1 {
                add(n, s, 1, t.shape[0] as u64, AffQuant::F32);
                return;
            }
            if t.shape.len() != 2 {
                eprintln!("error: V4.1 map: {s} is {}-D", t.shape.len());
                map_err = true;
                return;
            }
            let r = t.shape[0] as u64;
            let c = t.shape[1] as u64;
            if t.dtype == aff_safetensors::StDType::F8E4M3 {
                let sc_name = find_fp8_scale_in_map(&wmap, &s).map(|(k, _)| k);
                let sc_t = sc_name
                    .as_deref()
                    .and_then(|sn| src_tensor(&mut shard_cache, sn));
                if sc_t
                    .as_ref()
                    .and_then(|st| fp8_scale_grid(&t, st))
                    .is_none()
                {
                    eprintln!("error: V4.1 map: {s} has no 32/128 scale grid");
                    map_err = true;
                    return;
                }
                if let Some(sn) = sc_name {
                    mapped.insert(sn);
                }
                add(n, s, r, c, AffQuant::Fp8E4M3);
            } else {
                add(n, s, r, c, AffQuant::Bf16);
            }
        };

        let mtp_owner = |tail: &str| -> String {
            for s in 0..n_mtp {
                let cand = format!("mtp.{s}.{tail}");
                if wmap.contains_key(&cand) {
                    return cand;
                }
            }
            format!("mtp.?.{tail}")
        };

        if !opts.dspark {
            addv("token_embd".into(), "embed.weight".into(), false);
            addv("output".into(), "head.weight".into(), false);
            addv("output_norm".into(), "norm.weight".into(), false);
        } else {
            if taps.is_empty() {
                return Err(ToolFailure::Fatal(
                    "error: --dspark but config has no dspark_target_layer_ids".into(),
                ));
            }
            addv("mtp_main_proj".into(), mtp_owner("main_proj.weight"), false);
            addv("mtp_main_norm".into(), mtp_owner("main_norm.weight"), false);
            addv("mtp_norm".into(), mtp_owner("norm.weight"), false);
            addv(
                "mtp_markov_w1".into(),
                mtp_owner("markov_head.embed.weight"),
                false,
            );
            addv(
                "mtp_markov_w2".into(),
                mtp_owner("markov_head.head.weight"),
                false,
            );
            addv(
                "mtp_confidence".into(),
                mtp_owner("confidence_head.proj.weight"),
                false,
            );
        }

        for l in 0..n_layer {
            let p = format!("{dp}{l}.");
            let q = format!("{sp}{l}.");
            addv(format!("{p}attn_norm"), format!("{q}attn_norm.weight"), false);
            addv(format!("{p}ffn_norm"), format!("{q}ffn_norm.weight"), false);
            addv(format!("{p}attn_sinks"), format!("{q}attn.attn_sink"), false);
            addv(format!("{p}attn_q_a"), format!("{q}attn.wq_a.weight"), false);
            addv(format!("{p}attn_q_b"), format!("{q}attn.wq_b.weight"), false);
            addv(format!("{p}attn_kv"), format!("{q}attn.wkv.weight"), false);
            addv(format!("{p}attn_out_a"), format!("{q}attn.wo_a.weight"), false);
            addv(format!("{p}attn_out_b"), format!("{q}attn.wo_b.weight"), false);
            addv(format!("{p}attn_q_norm"), format!("{q}attn.q_norm.weight"), false);
            addv(format!("{p}attn_kv_norm"), format!("{q}attn.kv_norm.weight"), false);
            addv(format!("{p}ffn_gate_inp"), format!("{q}ffn.gate.weight"), false);
            addv(format!("{p}ffn_gate_bias"), format!("{q}ffn.gate.bias"), false);
            addv(
                format!("{p}ffn_gate_bias_vl"),
                format!("{q}ffn.gate.bias_vl"),
                false,
            );
            addv(
                format!("{p}shexp_gate"),
                format!("{q}ffn.shared_experts.w1.weight"),
                false,
            );
            addv(
                format!("{p}shexp_up"),
                format!("{q}ffn.shared_experts.w3.weight"),
                false,
            );
            addv(
                format!("{p}shexp_down"),
                format!("{q}ffn.shared_experts.w2.weight"),
                false,
            );
            for w in ["attn", "ffn"] {
                let b = format!("hc_{w}");
                addv(format!("{p}{b}_fn"), format!("{q}{b}_fn"), false);
                addv(format!("{p}{b}_base"), format!("{q}{b}_base"), false);
                addv(format!("{p}{b}_scale"), format!("{q}{b}_scale"), false);
            }
            addv(
                format!("{p}comp_wkv"),
                format!("{q}attn.compressor.wkv.weight"),
                true,
            );
            addv(
                format!("{p}comp_wgate"),
                format!("{q}attn.compressor.wgate.weight"),
                true,
            );
            addv(
                format!("{p}comp_norm"),
                format!("{q}attn.compressor.norm.weight"),
                true,
            );
            addv(
                format!("{p}idx_wq_b"),
                format!("{q}attn.indexer.wq_b.weight"),
                true,
            );
            addv(
                format!("{p}idx_proj"),
                format!("{q}attn.indexer.weights_proj.weight"),
                true,
            );
            addv(
                format!("{p}idx_wk"),
                format!("{q}attn.indexer.wk.weight"),
                true,
            );
            addv(
                format!("{p}idx_k_norm"),
                format!("{q}attn.indexer.k_norm.weight"),
                true,
            );
            addv(format!("{p}engram_q"), format!("{q}engram.q_weight"), true);
            addv(format!("{p}engram_k"), format!("{q}engram.k_weight"), true);
            addv(
                format!("{p}engram_wkv"),
                format!("{q}engram.wkv.weight"),
                true,
            );
        }

        let scope = if opts.dspark { "mtp." } else { "layers." };
        let mut unmapped = 0usize;
        for name in wmap.keys() {
            let dot_first = name.find('.');
            let dot_last = name.rfind('.');
            let in_scope = name.starts_with(scope)
                || (!opts.dspark
                    && dot_first.is_some()
                    && dot_first == dot_last
                    && !name.starts_with("layers.")
                    && !name.starts_with("mtp."));
            if !in_scope || mapped.contains(name) {
                continue;
            }
            if name.contains(".experts.")
                || name.contains(".engram.embed.")
                || name.starts_with("vision.")
                || name.starts_with("aligner.")
                || name.starts_with("image_")
            {
                continue;
            }
            if opts.dspark && name.starts_with("layers.") {
                continue;
            }
            if n_layer < n_layer_total {
                if let Some(rest) = name.strip_prefix(scope) {
                    if let Some(dot) = rest.find('.') {
                        if let Ok(li) = rest[..dot].parse::<usize>() {
                            if li >= n_layer {
                                continue;
                            }
                        }
                    }
                }
            }
            eprintln!("error: V4.1 map: checkpoint tensor {name} is not mapped");
            unmapped += 1;
        }
        if map_err || unmapped > 0 {
            return Err(ToolFailure::Fatal(format!(
                "error: V4.1 dense map incomplete ({unmapped} unmapped)"
            )));
        }
        println!(
            "v4.1 map : {} dense tensors declared, {} checkpoint tensors mapped",
            td.len(),
            mapped.len()
        );
    } else {
        if !opts.dspark {
            add("token_embd".into(), "embed.weight".into(), vocab, hidden, AffQuant::Bf16);
            add("output".into(), "head.weight".into(), vocab, hidden, AffQuant::Bf16);
            add("output_norm".into(), "norm.weight".into(), 1, hidden, AffQuant::F32);
            add("hc_head_fn".into(), "hc_head_fn".into(), n_hc, hc_dim, AffQuant::Bf16);
            add("hc_head_base".into(), "hc_head_base".into(), 1, n_hc, AffQuant::F32);
            add("hc_head_scale".into(), "hc_head_scale".into(), 1, 1, AffQuant::F32);
        } else {
            if taps.is_empty() {
                return Err(ToolFailure::Fatal(
                    "error: --dspark but config has no dspark_target_layer_ids".into(),
                ));
            }
            let first = format!("{sp}0.");
            let last = format!("{sp}{}.", n_mtp - 1);
            add(
                "mtp_main_proj".into(),
                format!("{first}main_proj.weight"),
                hidden,
                hidden * (taps.len() as u64),
                AffQuant::Fp8E4M3,
            );
            add(
                "mtp_main_norm".into(),
                format!("{first}main_norm.weight"),
                1,
                hidden,
                AffQuant::F32,
            );
            add(
                "mtp_norm".into(),
                format!("{last}norm.weight"),
                1,
                hidden,
                AffQuant::F32,
            );
            add(
                "mtp_hc_head_fn".into(),
                format!("{last}hc_head_fn"),
                n_hc,
                hc_dim,
                AffQuant::Bf16,
            );
            add(
                "mtp_hc_head_base".into(),
                format!("{last}hc_head_base"),
                1,
                n_hc,
                AffQuant::F32,
            );
            add(
                "mtp_hc_head_scale".into(),
                format!("{last}hc_head_scale"),
                1,
                1,
                AffQuant::F32,
            );
            add(
                "mtp_markov_w1".into(),
                format!("{last}markov_head.markov_w1.weight"),
                vocab,
                mrank,
                AffQuant::Bf16,
            );
            add(
                "mtp_markov_w2".into(),
                format!("{last}markov_head.markov_w2.weight"),
                vocab,
                mrank,
                AffQuant::Bf16,
            );
            add(
                "mtp_confidence".into(),
                format!("{last}confidence_head.proj.weight"),
                1,
                hidden + mrank,
                AffQuant::Bf16,
            );
        }

        let base_layers = cfg_int(&cfg_val, "num_hidden_layers", 43) as usize;
        for l in 0..n_layer {
            let p = format!("{dp}{l}.");
            let q = format!("{sp}{l}.");
            let ri = if opts.dspark { base_layers + l } else { l };
            let ratio = ratios.get(ri).copied().unwrap_or(0);
            if opts.dspark && ratio != 0 {
                return Err(ToolFailure::Fatal(format!(
                    "error: mtp stage {l} has compress_ratio {ratio}, expected 0"
                )));
            }
            let coff: u64 = if ratio == 4 { 2 } else { 1 };

            add(format!("{p}attn_norm"), format!("{q}attn_norm.weight"), 1, hidden, AffQuant::F32);
            add(format!("{p}ffn_norm"), format!("{q}ffn_norm.weight"), 1, hidden, AffQuant::F32);
            add(format!("{p}attn_sinks"), format!("{q}attn.attn_sink"), 1, nh, AffQuant::F32);
            add(format!("{p}attn_q_a"), format!("{q}attn.wq_a.weight"), qr, hidden, AffQuant::Fp8E4M3);
            add(format!("{p}attn_q_b"), format!("{q}attn.wq_b.weight"), nh * hd, qr, AffQuant::Fp8E4M3);
            add(format!("{p}attn_kv"), format!("{q}attn.wkv.weight"), hd, hidden, AffQuant::Fp8E4M3);
            add(format!("{p}attn_out_a"), format!("{q}attn.wo_a.weight"), 8 * orank, hidden, AffQuant::Fp8E4M3);
            add(format!("{p}attn_out_b"), format!("{q}attn.wo_b.weight"), hidden, 8 * orank, AffQuant::Fp8E4M3);
            add(format!("{p}attn_q_norm"), format!("{q}attn.q_norm.weight"), 1, qr, AffQuant::F32);
            add(format!("{p}attn_kv_norm"), format!("{q}attn.kv_norm.weight"), 1, hd, AffQuant::F32);
            add(
                format!("{p}ffn_gate_inp"),
                format!("{q}ffn.gate.weight"),
                n_expert as u64,
                hidden,
                AffQuant::Bf16,
            );
            if !opts.dspark && l < n_hash {
                add(
                    format!("{p}ffn_gate_hash"),
                    format!("{q}ffn.gate.tid2eid"),
                    vocab,
                    n_used,
                    AffQuant::F32,
                );
            } else {
                add(
                    format!("{p}ffn_gate_bias"),
                    format!("{q}ffn.gate.bias"),
                    1,
                    n_expert as u64,
                    AffQuant::F32,
                );
            }
            add(
                format!("{p}shexp_gate"),
                format!("{q}ffn.shared_experts.w1.weight"),
                inter,
                hidden,
                AffQuant::Fp8E4M3,
            );
            add(
                format!("{p}shexp_up"),
                format!("{q}ffn.shared_experts.w3.weight"),
                inter,
                hidden,
                AffQuant::Fp8E4M3,
            );
            add(
                format!("{p}shexp_down"),
                format!("{q}ffn.shared_experts.w2.weight"),
                hidden,
                inter,
                AffQuant::Fp8E4M3,
            );
            for w in ["attn", "ffn"] {
                let b = format!("hc_{w}");
                add(
                    format!("{p}{b}_fn"),
                    format!("{q}{b}_fn"),
                    2 * n_hc + n_hc * n_hc,
                    hc_dim,
                    AffQuant::Bf16,
                );
                add(
                    format!("{p}{b}_base"),
                    format!("{q}{b}_base"),
                    1,
                    2 * n_hc + n_hc * n_hc,
                    AffQuant::F32,
                );
                add(
                    format!("{p}{b}_scale"),
                    format!("{q}{b}_scale"),
                    1,
                    3,
                    AffQuant::F32,
                );
            }
            if ratio != 0 {
                add(
                    format!("{p}comp_wkv"),
                    format!("{q}attn.compressor.wkv.weight"),
                    coff * hd,
                    hidden,
                    AffQuant::Bf16,
                );
                add(
                    format!("{p}comp_wgate"),
                    format!("{q}attn.compressor.wgate.weight"),
                    coff * hd,
                    hidden,
                    AffQuant::Bf16,
                );
                add(
                    format!("{p}comp_ape"),
                    format!("{q}attn.compressor.ape"),
                    ratio as u64,
                    coff * hd,
                    AffQuant::F32,
                );
                add(
                    format!("{p}comp_norm"),
                    format!("{q}attn.compressor.norm.weight"),
                    1,
                    hd,
                    AffQuant::F32,
                );
            }
            if ratio == 4 {
                add(
                    format!("{p}idx_wq_b"),
                    format!("{q}attn.indexer.wq_b.weight"),
                    inh * ihd,
                    qr,
                    AffQuant::Fp8E4M3,
                );
                add(
                    format!("{p}idx_proj"),
                    format!("{q}attn.indexer.weights_proj.weight"),
                    inh,
                    hidden,
                    AffQuant::Bf16,
                );
                add(
                    format!("{p}idx_comp_wkv"),
                    format!("{q}attn.indexer.compressor.wkv.weight"),
                    coff * ihd,
                    hidden,
                    AffQuant::Bf16,
                );
                add(
                    format!("{p}idx_comp_wgate"),
                    format!("{q}attn.indexer.compressor.wgate.weight"),
                    coff * ihd,
                    hidden,
                    AffQuant::Bf16,
                );
                add(
                    format!("{p}idx_comp_ape"),
                    format!("{q}attn.indexer.compressor.ape"),
                    ratio as u64,
                    coff * ihd,
                    AffQuant::F32,
                );
                add(
                    format!("{p}idx_comp_norm"),
                    format!("{q}attn.indexer.compressor.norm.weight"),
                    1,
                    ihd,
                    AffQuant::F32,
                );
            }
        }
    }

    // ---- Fit or load global codebook ----
    let gcb: Codebook = if !need_q2 {
        println!("codebook : skipped (all layers are mxfp4)");
        Codebook {
            v: Vec::new(),
            pair: 4,
            variants: 2,
            k: 1024,
        }
    } else if let Some(cb_raw_path) = opts.cb_raw.as_deref() {
        let cb = load_codebook_raw(cb_raw_path).map_err(|_| {
            ToolFailure::Fatal(format!(
                "error: {} is not a raw codebook for this build",
                cb_raw_path.display()
            ))
        })?;
        if cb.pair != spec.pair || cb.variants != spec.variants() || cb.k != spec.lut_size() {
            return Err(ToolFailure::Fatal(format!(
                "error: {} is not a raw codebook for this build",
                cb_raw_path.display()
            )));
        }
        println!(
            "codebook : {} variants x {} entries read raw from {} (hash {:016x})",
            cb.variants,
            cb.k,
            cb_raw_path.display(),
            codebook_hash(&cb)
        );
        cb
    } else if let Some(cb_from_path) = opts.cb_from.as_deref() {
        let base = AffReader::open(cb_from_path)
            .map_err(|e| ToolFailure::Fatal(format!("codebook {}: {e}", cb_from_path.display())))?;
        let e = base.find_tensor("__codebook").ok_or_else(|| {
            ToolFailure::Fatal(format!("error: {} has no __codebook", cb_from_path.display()))
        })?;
        let want = (spec.variants() as u64)
            * (spec.lut_size() as u64)
            * if spec.pair == 4 { 1 } else { spec.pair as u64 };
        let got = e.desc.rows * e.desc.cols;
        if got != want {
            return Err(ToolFailure::Fatal(format!(
                "error: {} __codebook is {got} entries, this build wants {want}",
                cb_from_path.display()
            )));
        }
        let v = base.tensor_data(e);
        let cb = if spec.pair >= 4 {
            let packed: Vec<u32> = v
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            unpack_codebook_e4m3_quads(&packed, spec.variants(), spec.lut_size())
        } else {
            let mut vals = Vec::with_capacity((spec.variants() * spec.lut_size() * spec.pair) as usize);
            for c in v.chunks_exact(4) {
                vals.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
            Codebook {
                v: vals,
                pair: spec.pair,
                variants: spec.variants(),
                k: spec.lut_size(),
            }
        };
        println!(
            "codebook : {} variants x {} entries read from {}",
            cb.variants,
            cb.k,
            cb_from_path.display()
        );
        cb
    } else {
        if !wmap.contains_key("layers.0.ffn.experts.0.w1.weight") {
            return Err(ToolFailure::Fatal(
                "error: no expert tensors in index".into(),
            ));
        }
        let n_layer_all = cfg_int(&cfg_val, "num_hidden_layers", 43) as usize;
        let mut sample_prefixes: Vec<(String, String)> = Vec::with_capacity(8);
        let mut sample_shards: BTreeSet<&str> = BTreeSet::new();
        for e in 0..8usize {
            let sl = if opts.cb_spread {
                (e * n_layer_all) / 8
            } else {
                0
            };
            let lpre = format!("layers.{sl}.ffn.experts.{}.", (e * 13) % n_expert);
            if let Some(shard) = wmap.get(&format!("{lpre}w1.weight")) {
                sample_shards.insert(shard.as_str());
                sample_prefixes.push((lpre, shard.clone()));
            }
        }
        shard_cache
            .preload_parallel(sample_shards)
            .map_err(|e| ToolFailure::Fatal(e.to_string()))?;

        let sample_files: Vec<(String, Arc<SafeTensorsFile>)> = sample_prefixes
            .into_iter()
            .map(|(lpre, shard)| {
                shard_cache
                    .get_or_open(&shard)
                    .map(|f| (lpre, f))
                    .map_err(|e| ToolFailure::Fatal(e.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let budget: u64 = if spec.pair >= 4 { 1 << 19 } else { 1 << 17 };
        let use_had = opts.use_hadamard;
        // Rayon-parallel sample collection across all (expert, matrix) pairs, joined deterministically.
        let sample_tasks: Vec<(usize, &str)> = (0..sample_files.len())
            .flat_map(|ei| ["w1", "w3", "w2"].into_iter().map(move |m| (ei, m)))
            .collect();

        let per_task_samples: Vec<Vec<f32>> = sample_tasks
            .into_par_iter()
            .map(|(ei, m)| {
                let (ref lpre, ref st) = sample_files[ei];
                let base = format!("{lpre}{m}");
                let (Some(wt), Some(sc)) = (
                    st.find(&format!("{base}.weight")),
                    st.find(&format!("{base}.scale")),
                ) else {
                    return Vec::new();
                };
                if wt.shape.len() != 2 {
                    return Vec::new();
                }
                let rows = wt.shape[0] as u64;
                let cols = (wt.shape[1] as u64) * 2;
                let mut deq = vec![0.0f32; (rows * cols) as usize];
                if !mxfp4_dequant(
                    st.tensor_bytes(wt),
                    st.tensor_bytes(sc),
                    rows,
                    cols,
                    &mut deq,
                    NibbleOrder::LowFirst,
                ) {
                    return Vec::new();
                }
                if use_had {
                    randomized_hadamard_block32_rows(&mut deq, rows, cols, K_HADAMARD_BLOCK32_MASK);
                }
                let (samples, _) =
                    collect_normalized_samples(&deq, rows, cols, &spec, budget, None);
                samples
            })
            .collect();

        let total_len: usize = per_task_samples.iter().map(|s| s.len()).sum();
        let mut all = Vec::with_capacity(total_len);
        for s in per_task_samples {
            all.extend_from_slice(&s);
        }
        if all.is_empty() {
            return Err(ToolFailure::Fatal(
                "error: could not sample experts for the codebook".into(),
            ));
        }

        let t_fit = Instant::now();
        let mut cb = fit_codebook(&all, &spec, None, 50, 1);
        if spec.pair >= 4 {
            project_codebook_e4m3(&mut cb, spec.pow2_block_scale);
        }
        println!(
            "codebook : global fit over {} samples ({} variants x {} entries) in {:.0} s",
            all.len() / (spec.pair as usize),
            cb.variants,
            cb.k,
            t_fit.elapsed().as_secs_f64()
        );
        cb
    };

    let gsearch: Option<CodebookSearch> = if need_q2 && spec.pair >= 4 {
        let t_ix = Instant::now();
        let s = build_codebook_search(&gcb);
        println!(
            "index    : {} ({} candidate slots) in {:.1} s",
            if s.ready() {
                "grid built"
            } else {
                "NOT BUILT — falling back to brute force"
            },
            s.cand.len(),
            t_ix.elapsed().as_secs_f64()
        );
        Some(s)
    } else {
        None
    };

    if let Some(cb_out_path) = opts.cb_out.as_deref() {
        save_codebook_raw(cb_out_path, &gcb).map_err(ToolFailure::Fatal)?;
        println!(
            "codebook : saved raw to {} (hash {:016x})",
            cb_out_path.display(),
            codebook_hash(&gcb)
        );
        return Ok(());
    }

    let cb_hash = codebook_hash(&gcb);
    let imat_size: u64 = if have_imat {
        opts.imat_path
            .as_deref()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0)
    } else {
        0
    };

    // ---- --experts-dir: per-layer resumable blobs ----
    if let Some(ex_dir) = opts.ex_dir.as_deref() {
        fs::create_dir_all(ex_dir).map_err(|e| {
            ToolFailure::Fatal(format!("cannot create {}: {e}", ex_dir.display()))
        })?;
        let lb = opts.lr_begin.max(0) as usize;
        let le = if opts.lr_end < 0 || (opts.lr_end as usize) > n_layer {
            n_layer
        } else {
            opts.lr_end as usize
        };
        println!(
            "experts  : layers {}..{} -> {} (codebook {:016x}, imatrix {} B)",
            lb,
            le.saturating_sub(1),
            ex_dir.display(),
            cb_hash,
            imat_size
        );
        let t0 = Instant::now();
        let done = AtomicU64::new(0);
        let total = ((le.saturating_sub(lb)) * n_expert) as u64;

        for l in lb..le {
            let fin = ex_path(ex_dir, l);
            if fin.exists() {
                let mut f = File::open(&fin)
                    .map_err(|e| ToolFailure::Fatal(format!("cannot open {}: {e}", fin.display())))?;
                let mut hdr_buf = [0u8; 64];
                let ok = f.read_exact(&mut hdr_buf).is_ok()
                    && ex_header_from_bytes(&hdr_buf).is_some_and(|h| {
                        h.magic == K_EX_MAGIC
                            && h.cb_hash == cb_hash
                            && h.imat_size == imat_size
                            && h.n_expert == n_expert as u32
                    });
                if ok {
                    println!("  L{l:03} already done, skipped");
                    done.fetch_add(n_expert as u64, Ordering::Relaxed);
                    continue;
                }
                return Err(ToolFailure::Fatal(format!(
                    "error: {} exists but was built from other inputs; remove it",
                    fin.display()
                )));
            }

            let tmp = PathBuf::from(format!("{}.tmp", fin.display()));
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .map_err(|e| ToolFailure::Fatal(format!("cannot create {}: {e}", tmp.display())))?;
            let fd = f.as_raw_fd();

            let index_len = n_expert * 18;
            let state = Mutex::new((vec![0u64; index_len], 64u64 + (index_len as u64) * 8));

            let mut by_shard: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for e in 0..n_expert {
                let key = format!("{sp}{l}.ffn.experts.{e}.w1.weight");
                let shard = wmap.get(&key).ok_or_else(|| {
                    ToolFailure::Fatal(format!("error: L{l} E{e} not in the index"))
                })?;
                by_shard.entry(shard.clone()).or_default().push(e);
            }

            for (shard, experts) in by_shard {
                let st = SafeTensorsFile::open(opts.src.join(&shard)).map_err(|e| {
                    ToolFailure::Fatal(format!("shard {shard}: {e}"))
                })?;
                let res: Result<(), String> = experts.par_iter().try_for_each_init(
                    Vec::<f32>::new,
                    |deq, &e| {
                        let qm = encode_one_expert(
                            &st,
                            sp,
                            l,
                            e,
                            &ld[l].geom,
                            &gcb,
                            gsearch.as_ref(),
                            imat.as_ref(),
                            opts.use_hadamard,
                            deq,
                        )?;
                        let parts: [&[u8]; 9] = [
                            &qm[0].data,
                            &qm[0].scales,
                            &qm[0].rscales,
                            &qm[1].data,
                            &qm[1].scales,
                            &qm[1].rscales,
                            &qm[2].data,
                            &qm[2].scales,
                            &qm[2].rscales,
                        ];
                        let mut guard = state.lock().unwrap();
                        let (ref mut index, ref mut cursor) = *guard;
                        for (k, part) in parts.iter().enumerate() {
                            let off = *cursor;
                            let sz = part.len() as u64;
                            index[e * 18 + k * 2] = off;
                            index[e * 18 + k * 2 + 1] = sz;
                            pwrite_all_fd(fd, part, off)?;
                            *cursor += sz;
                        }
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if d % 64 == 0 && total > 0 {
                            let sec = t0.elapsed().as_secs_f64().max(1e-6);
                            let rate = (d as f64) / sec;
                            print!(
                                "\r  {d}/{total} experts  {:.1}%  {rate:.2}/s  eta {:.0} min   ",
                                100.0 * (d as f64) / (total as f64),
                                ((total - d) as f64) / rate / 60.0
                            );
                            let _ = std::io::stdout().flush();
                        }
                        Ok(())
                    },
                );
                if let Err(msg) = res {
                    return Err(ToolFailure::Fatal(format!(
                        "error: layer {l} failed ({msg}); {} left behind",
                        tmp.display()
                    )));
                }
            }

            let (index, final_cursor) = state.into_inner().unwrap();
            let mut idx_bytes = Vec::with_capacity(index.len() * 8);
            for val in index {
                idx_bytes.extend_from_slice(&val.to_le_bytes());
            }
            pwrite_all_fd(fd, &idx_bytes, 64).map_err(ToolFailure::Fatal)?;
            let h = ExHeader {
                magic: K_EX_MAGIC,
                layer: l as u32,
                n_expert: n_expert as u32,
                cb_hash,
                imat_size,
                reserved: [0; 4],
            };
            pwrite_all_fd(fd, ex_header_to_bytes(&h), 0).map_err(ToolFailure::Fatal)?;
            f.sync_all()
                .map_err(|e| ToolFailure::Fatal(format!("error: syncing {}: {e}", fin.display())))?;
            drop(f);
            fs::rename(&tmp, &fin).map_err(|e| {
                ToolFailure::Fatal(format!("error: finishing {}: {e}", fin.display()))
            })?;
            println!(
                "\r  L{l:03} done ({:.2} GiB){:40}",
                (final_cursor as f64) / 1_073_741_824.0,
                ""
            );
        }
        println!(
            "experts  : {} layers in {:.0} s",
            le.saturating_sub(lb),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    // ---- Container creation ----
    let lock = OutputLock::acquire(&opts.out).map_err(ToolFailure::Fatal)?;
    let mut writer = AffWriter::begin(&opts.out, &cfg_json, &ld, &td)
        .map_err(|e| ToolFailure::Fatal(format!("begin: {e}")))?;
    println!(
        "container: {:.2} GiB reserved ({} dense tensors)",
        (writer.file_size() as f64) / 1_073_741_824.0,
        td.len()
    );

    // ---- Non-expert dense tensors (Rayon-parallel across tensors + internal ops) ----
    {
        let mut dense_shards: BTreeSet<&str> = BTreeSet::new();
        for sname in &srcs {
            if sname.is_empty() {
                continue;
            }
            if let Some(sh) = wmap.get(sname) {
                dense_shards.insert(sh.as_str());
            }
            if let Some((_, sc_sh)) = find_fp8_scale_in_map(&wmap, sname) {
                dense_shards.insert(sc_sh);
            }
        }
        shard_cache
            .preload_parallel(dense_shards)
            .map_err(|e| ToolFailure::Fatal(format!("open dense shards: {e}")))?;

        let dense_files: Vec<Option<Arc<SafeTensorsFile>>> = srcs
            .iter()
            .map(|sname| {
                if sname.is_empty() {
                    None
                } else {
                    wmap.get(sname)
                        .and_then(|sh| shard_cache.get_or_open(sh).ok())
                }
            })
            .collect();

        let dense_scales: Vec<Option<(String, Arc<SafeTensorsFile>)>> = srcs
            .iter()
            .map(|sname| {
                if sname.is_empty() {
                    return None;
                }
                let (sc_name, sc_sh) = find_fp8_scale_in_map(&wmap, sname)?;
                let sf = shard_cache.get_or_open(sc_sh).ok()?;
                Some((sc_name, sf))
            })
            .collect();

        let missing = AtomicUsize::new(0);
        let dense_res: Result<(), String> = (0..td.len()).into_par_iter().try_for_each(|i| {
            let t = &td[i];
            let sname = &srcs[i];
            let n = t.rows * t.cols;
            let src_file = dense_files[i].as_deref();
            let src_t = src_file.and_then(|f| f.find(sname));
            let sc_pair = dense_scales[i]
                .as_ref()
                .and_then(|(sc_name, sf)| sf.find(sc_name).map(|st| (sf.as_ref(), st)));

            if t.quant == AffQuant::Fp8E4M3 {
                if !fp8_passthrough_ok(src_t, sc_pair.map(|(_, s)| s)) {
                    return Err(format!(
                        "error: {} was declared FP8 but its source is {}{}",
                        t.name,
                        src_t.map(|x| x.dtype.as_str()).unwrap_or("absent"),
                        if src_t.is_some() && sc_pair.is_none() {
                            " (no .scale)"
                        } else {
                            ""
                        }
                    ));
                }
                let st_w = src_t.unwrap();
                let wf = src_file.unwrap();
                let (sf, st_s) = sc_pair.unwrap();
                let grid = fp8_scale_grid(st_w, st_s).ok_or_else(|| {
                    format!("error: {}: scale grid is neither 128x128 nor 32x32", t.name)
                })?;

                let want_data = quant_data_bytes(AffQuant::Fp8E4M3, n);
                let want_scale = quant_scale_bytes(AffQuant::Fp8E4M3, n);
                if grid == 32 {
                    let (rb_w, rb_s) = fp8_reblock_32_to_128(
                        wf.tensor_bytes(st_w),
                        sf.tensor_bytes(st_s),
                        t.rows,
                        t.cols,
                    )?;
                    if rb_w.len() as u64 != want_data || rb_s.len() as u64 != want_scale {
                        return Err(format!(
                            "error: {}: refold produced {}/{} bytes, container wants {want_data}/{want_scale}",
                            t.name,
                            rb_w.len(),
                            rb_s.len()
                        ));
                    }
                    let md = MatrixData {
                        data: &rb_w,
                        scales: &rb_s,
                        rscales: &[],
                    };
                    writer
                        .write_tensor(&t.name, &md)
                        .map_err(|e| format!("tensor {}: {e}", t.name))?;
                } else {
                    let md = MatrixData {
                        data: wf.tensor_bytes(st_w),
                        scales: sf.tensor_bytes(st_s),
                        rscales: &[],
                    };
                    writer
                        .write_tensor(&t.name, &md)
                        .map_err(|e| format!("tensor {}: {e}", t.name))?;
                }
                return Ok(());
            }

            let mut f32_buf: Vec<f32>;
            let mut raw_bytes: Vec<u8> = Vec::new();
            if t.name == "__codebook" && spec.pair >= 4 {
                let packed = pack_codebook_e4m3_quads(&gcb);
                if packed.len() as u64 != n {
                    return Err(format!(
                        "error: __codebook declared {n} dwords, packed {}",
                        packed.len()
                    ));
                }
                raw_bytes.reserve(packed.len() * 4);
                for w in packed {
                    raw_bytes.extend_from_slice(&w.to_le_bytes());
                }
                let md = MatrixData {
                    data: &raw_bytes,
                    scales: &[],
                    rscales: &[],
                };
                writer
                    .write_tensor(&t.name, &md)
                    .map_err(|e| format!("tensor {}: {e}", t.name))?;
                return Ok(());
            } else if t.name == "__codebook" {
                f32_buf = gcb.v.clone();
                f32_buf.resize(n as usize, 0.0);
            } else if let (Some(wf), Some(wt)) = (src_file, src_t) {
                match load_tensor_as_f32(wf, wt, sc_pair, n) {
                    Some(v) => f32_buf = v,
                    None => {
                        missing.fetch_add(1, Ordering::Relaxed);
                        eprintln!("warning  : missing {} (source {sname})", t.name);
                        f32_buf = vec![0.0f32; n as usize];
                    }
                }
            } else {
                missing.fetch_add(1, Ordering::Relaxed);
                eprintln!("warning  : missing {} (source {sname})", t.name);
                f32_buf = vec![0.0f32; n as usize];
            }

            if t.quant == AffQuant::Bf16 {
                let nu = n as usize;
                raw_bytes.resize(nu * 2, 0);
                if nu >= 16384 {
                    raw_bytes
                        .par_chunks_exact_mut(2)
                        .zip(f32_buf.par_iter())
                        .for_each(|(dst, &val)| {
                            dst.copy_from_slice(&float_to_bf16(val).to_le_bytes());
                        });
                } else {
                    for (dst, &val) in raw_bytes.chunks_exact_mut(2).zip(f32_buf.iter()) {
                        dst.copy_from_slice(&float_to_bf16(val).to_le_bytes());
                    }
                }
            } else {
                raw_bytes.resize((n as usize) * 4, 0);
                for (dst, &val) in raw_bytes.chunks_exact_mut(4).zip(f32_buf.iter()) {
                    dst.copy_from_slice(&val.to_le_bytes());
                }
            }

            let md = MatrixData {
                data: &raw_bytes,
                scales: &[],
                rscales: &[],
            };
            writer
                .write_tensor(&t.name, &md)
                .map_err(|e| format!("tensor {}: {e}", t.name))?;
            Ok(())
        });

        dense_res.map_err(ToolFailure::Fatal)?;
        let miss = missing.load(Ordering::Relaxed);
        if miss > 0 {
            eprintln!("warning: {miss} dense tensors not found in the checkpoint");
        }
        println!("dense    : {} tensors written", td.len());
    }

    // ---- Routed experts ----
    let done = AtomicU64::new(0);
    let total = (n_layer * n_expert) as u64;
    let t0 = Instant::now();

    for l in 0..n_layer {
        if let Some(ex_from) = opts.ex_from.as_deref() {
            let fin = ex_path(ex_from, l);
            let blob = fs::read(&fin).map_err(|_| {
                ToolFailure::Fatal(format!("error: {} missing or short", fin.display()))
            })?;
            let Some(h) = ex_header_from_bytes(&blob) else {
                return Err(ToolFailure::Fatal(format!(
                    "error: {} missing or short",
                    fin.display()
                )));
            };
            if h.magic != K_EX_MAGIC
                || h.layer != l as u32
                || h.n_expert != n_expert as u32
                || h.cb_hash != cb_hash
                || h.imat_size != imat_size
            {
                return Err(ToolFailure::Fatal(format!(
                    "error: {} does not match this run (codebook/imatrix/geometry)",
                    fin.display()
                )));
            }
            let ix_need = 64 + n_expert * 18 * 8;
            if blob.len() < ix_need {
                return Err(ToolFailure::Fatal(format!(
                    "error: {} truncated index",
                    fin.display()
                )));
            }
            let mut ix = Vec::with_capacity(n_expert * 18);
            for chunk in blob[64..ix_need].chunks_exact(8) {
                ix.push(u64::from_le_bytes(chunk.try_into().unwrap()));
            }

            (0..n_expert)
                .into_par_iter()
                .try_for_each(|e| -> Result<(), String> {
                    let mut slices: [&[u8]; 9] = [&[]; 9];
                    for k in 0..9 {
                        let off = ix[e * 18 + k * 2] as usize;
                        let sz = ix[e * 18 + k * 2 + 1] as usize;
                        if sz == 0 {
                            slices[k] = &[];
                        } else {
                            if off == 0 || off.checked_add(sz).is_none_or(|end| end > blob.len()) {
                                return Err(format!("error: {} E{e} out of range", fin.display()));
                            }
                            slices[k] = &blob[off..off + sz];
                        }
                    }
                    let ed = ExpertData {
                        gate: MatrixData {
                            data: slices[0],
                            scales: slices[1],
                            rscales: slices[2],
                        },
                        up: MatrixData {
                            data: slices[3],
                            scales: slices[4],
                            rscales: slices[5],
                        },
                        down: MatrixData {
                            data: slices[6],
                            scales: slices[7],
                            rscales: slices[8],
                        },
                    };
                    writer
                        .write_expert(l as u32, e as u32, &ed)
                        .map_err(|err| format!("write L{l} E{e}: {err}"))
                })
                .map_err(ToolFailure::Fatal)?;

            done.fetch_add(n_expert as u64, Ordering::Relaxed);
            print!("\r  L{l:03} assembled from {}   ", fin.display());
            let _ = std::io::stdout().flush();
            continue;
        }

        let mut by_shard: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for e in 0..n_expert {
            let k = format!("{sp}{l}.ffn.experts.{e}.w1.weight");
            if let Some(shard) = wmap.get(&k) {
                by_shard.entry(shard.clone()).or_default().push(e);
            }
        }

        for (shard, experts) in by_shard {
            let st = SafeTensorsFile::open(opts.src.join(&shard))
                .map_err(|e| ToolFailure::Fatal(format!("shard {shard}: {e}")))?;

            experts.par_iter().for_each_init(Vec::<f32>::new, |deq, &e| {
                let Ok(qm) = encode_one_expert(
                    &st,
                    sp,
                    l,
                    e,
                    &ld[l].geom,
                    &gcb,
                    gsearch.as_ref(),
                    imat.as_ref(),
                    opts.use_hadamard,
                    deq,
                ) else {
                    return;
                };
                let ed = ExpertData {
                    gate: MatrixData {
                        data: &qm[0].data,
                        scales: &qm[0].scales,
                        rscales: &qm[0].rscales,
                    },
                    up: MatrixData {
                        data: &qm[1].data,
                        scales: &qm[1].scales,
                        rscales: &qm[1].rscales,
                    },
                    down: MatrixData {
                        data: &qm[2].data,
                        scales: &qm[2].scales,
                        rscales: &qm[2].rscales,
                    },
                };
                if let Err(err) = writer.write_expert(l as u32, e as u32, &ed) {
                    eprintln!("\nwrite L{l} E{e}: {err}");
                    return;
                }
                let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                if d % 64 == 0 && total > 0 {
                    let sec = t0.elapsed().as_secs_f64().max(1e-6);
                    let rate = (d as f64) / sec;
                    print!(
                        "\r  {d}/{total} experts  {:.1}%  {rate:.1}/s  eta {:.0} min   ",
                        100.0 * (d as f64) / (total as f64),
                        ((total - d) as f64) / rate / 60.0
                    );
                    let _ = std::io::stdout().flush();
                }
            });
        }
    }
    println!(
        "\r  {}/{total} experts  100.0%{:30}",
        done.load(Ordering::Relaxed),
        ""
    );

    if let Some(im) = imat.as_ref() {
        let mut prof = vec![0.0f32; n_layer * n_expert];
        for l in 0..n_layer {
            if let Some(gg) = ImatrixFile::gguf_name_for_expert(l as u32, "w1") {
                for e in 0..n_expert {
                    prof[l * n_expert + e] = im.count(&gg, e as u64) as f32;
                }
            }
        }
        if let Err(e) = writer.write_profile(&prof) {
            eprintln!("profile: {e}");
        } else {
            println!("profile  : expert popularity written ({n_layer} layers)");
        }
    }

    lock.release();

    let missing_exps = writer.missing_experts();
    if missing_exps > 0 {
        return Err(ToolFailure::Fatal(format!(
            "error    : {missing_exps} experts unwritten — container is unusable"
        )));
    }
    writer
        .finalize()
        .map_err(|e| ToolFailure::Fatal(format!("finalize: {e}")))?;
    println!(
        "done     : {:.1} GiB in {:.0} s",
        (writer.file_size() as f64) / 1_073_741_824.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
