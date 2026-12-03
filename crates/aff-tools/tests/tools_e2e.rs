use aff_core::format::{AffQuant, K_POOL_ALIGN};
use aff_core::ModelConfig;
use aff_engram::{EngramConsts, EngramHash};
use aff_format::{AffReader, AffWriter, ExpertData, LayerDecl, MatrixData, TensorDecl};
use aff_quant::{float_to_bf16, ImatrixFile, ImatrixSaveEntry};
use aff_tools::quantize::{run_quantize, QuantizeOptions};
use aff_tools::{
    compute_exphash, fnv64, format_aff_info, format_cfgcheck, fp8_reblock_32_to_128,
    verify_fp8_container,
};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "aff_tools_test_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct StEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn write_safetensors_shard(path: &Path, entries: &[StEntry]) {
    let mut header_parts = Vec::with_capacity(entries.len());
    let mut payload = Vec::new();
    let mut off = 0usize;
    for e in entries {
        let end = off + e.data.len();
        let shape_str = e
            .shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_parts.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            e.name, e.dtype, shape_str, off, end
        ));
        payload.extend_from_slice(&e.data);
        off = end;
    }
    let header = format!("{{{}}}", header_parts.join(","));
    let hb = header.as_bytes();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hb).unwrap();
    f.write_all(&payload).unwrap();
}

fn make_bf16_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v = (((i as u32).wrapping_add(seed) % 97) as f32 - 48.0) * 0.02;
        out.extend_from_slice(&float_to_bf16(v).to_le_bytes());
    }
    out
}

fn make_f32_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let v = (((i as u32).wrapping_add(seed) % 53) as f32 - 26.0) * 0.03 + 1.0;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_fp8_32_pair(rows: usize, cols: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
    let mut w = Vec::with_capacity(rows * cols);
    // Valid non-NaN E4M3 codes in [0x30..0x47] (e = 6..8) and negative equivalents
    for i in 0..(rows * cols) {
        let mag = 0x30u8 + (((i as u32 + seed as u32 * 7) % 24) as u8);
        let sign = if (i + seed as usize) % 3 == 0 { 0x80 } else { 0 };
        w.push(sign | mag);
    }
    let sr = rows / 32;
    let sc = cols / 32;
    let mut scales = Vec::with_capacity(sr * sc);
    for r in 0..sr {
        for c in 0..sc {
            // Exponents 126..128 (0.5 .. 2.0) to exercise 32->128 exponent shifts
            let e = 126u8 + (((r * 3 + c + seed as usize) % 3) as u8);
            scales.push(e);
        }
    }
    (w, scales)
}

fn make_mxfp4_pair(rows: usize, cols: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
    let packed_len = rows * (cols / 2);
    let scale_len = rows * (cols / 32);
    let mut w = Vec::with_capacity(packed_len);
    for i in 0..packed_len {
        let lo = ((i * 5 + seed as usize) % 16) as u8;
        let hi = ((i * 11 + seed as usize + 3) % 16) as u8;
        w.push(lo | (hi << 4));
    }
    let mut sc = Vec::with_capacity(scale_len);
    for i in 0..scale_len {
        sc.push(124u8 + ((i + seed as usize) % 6) as u8);
    }
    (w, sc)
}

fn build_synthetic_v41_checkpoint(dir: &Path) -> PathBuf {
    let hidden = 128usize;
    let inter = 128usize;
    let vocab = 128usize;
    let n_layer = 2usize;
    let n_expert = 2usize;

    let cfg = r#"{
  "model_type": "deepseek_v41",
  "text_config": {
    "num_hidden_layers": 2,
    "hidden_size": 128,
    "num_attention_heads": 4,
    "head_dim": 128,
    "qk_rope_head_dim": 32,
    "n_routed_experts": 2,
    "num_experts_per_tok": 1,
    "n_shared_experts": 1,
    "moe_intermediate_size": 128,
    "vocab_size": 128,
    "q_lora_rank": 128,
    "o_lora_rank": 128,
    "o_groups": 1,
    "hc_mult": 2,
    "index_head_dim": 128,
    "index_n_heads": 2,
    "index_topk": 16,
    "compress_ratios": [0, 1],
    "kv_source_layer_ids": [1],
    "index_source_layer_ids": [1],
    "candidate_source_layer_id": 1,
    "candidate_topk_blocks": 4,
    "candidate_block_size": 16,
    "engram_layer_ids": [1],
    "engram_num_embeddings": [64],
    "engram_max_ngram_size": 2,
    "engram_vocab_size": 128,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 64,
    "scoring_func": "sqrtsoftplus",
    "gate_temp": 1.125,
    "routed_scaling_factor": 1.5,
    "dspark_block_size": 4,
    "dspark_target_layer_ids": [1, 0],
    "dspark_n_routed_experts": 2,
    "dspark_num_experts_per_tok": 1
  }
}"#;
    fs::write(dir.join("config.json"), cfg).unwrap();

    let mut shard0 = Vec::new();
    let mut shard1 = Vec::new();
    let mut wmap: BTreeMap<String, String> = BTreeMap::new();

    fn push_entry(
        shard: &mut Vec<StEntry>,
        wmap: &mut BTreeMap<String, String>,
        shard_name: &str,
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        data: Vec<u8>,
    ) {
        wmap.insert(name.clone(), shard_name.into());
        shard.push(StEntry {
            name,
            dtype,
            shape,
            data,
        });
    }

    let s0_name = "model-00001-of-00002.safetensors";
    push_entry(&mut shard0, &mut wmap, s0_name, "embed.weight".into(), "BF16", vec![vocab, hidden], make_bf16_bytes(vocab * hidden, 1));
    push_entry(&mut shard0, &mut wmap, s0_name, "head.weight".into(), "BF16", vec![vocab, hidden], make_bf16_bytes(vocab * hidden, 2));
    push_entry(&mut shard0, &mut wmap, s0_name, "norm.weight".into(), "F32", vec![hidden], make_f32_bytes(hidden, 3));

    for l in 0..n_layer {
        let q = format!("layers.{l}.");
        let s = (l as u8) + 1;
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn_norm.weight"), "F32", vec![hidden], make_f32_bytes(hidden, 10 + l as u32));
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}ffn_norm.weight"), "F32", vec![hidden], make_f32_bytes(hidden, 20 + l as u32));
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.attn_sink"), "F32", vec![4], make_f32_bytes(4, 30));
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.q_norm.weight"), "F32", vec![128], make_f32_bytes(128, 31));
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.kv_norm.weight"), "F32", vec![128], make_f32_bytes(128, 32));
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}ffn.gate.weight"), "BF16", vec![n_expert, hidden], make_bf16_bytes(n_expert * hidden, 33));
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}ffn.gate.bias"), "F32", vec![n_expert], make_f32_bytes(n_expert, 34));
        push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}ffn.gate.bias_vl"), "F32", vec![n_expert], make_f32_bytes(n_expert, 35));

        for w in ["attn", "ffn"] {
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}hc_{w}_fn"), "BF16", vec![8, 256], make_bf16_bytes(8 * 256, 40));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}hc_{w}_base"), "F32", vec![8], make_f32_bytes(8, 41));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}hc_{w}_scale"), "F32", vec![3], make_f32_bytes(3, 42));
        }

        for (suf, rows, cols, kseed) in [
            ("attn.wq_a", 128usize, 128usize, 1u8),
            ("attn.wq_b", 512, 128, 2),
            ("attn.wkv", 128, 128, 3),
            ("attn.wo_a", 128, 128, 4),
            ("attn.wo_b", 128, 128, 5),
            ("ffn.shared_experts.w1", inter, hidden, 6),
            ("ffn.shared_experts.w3", inter, hidden, 7),
            ("ffn.shared_experts.w2", hidden, inter, 8),
        ] {
            let (w, sc) = make_fp8_32_pair(rows, cols, s * 10 + kseed);
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}{suf}.weight"), "F8_E4M3", vec![rows, cols], w);
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}{suf}.scale"), "F8_E8M0", vec![rows / 32, cols / 32], sc);
        }

        if l == 1 {
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.compressor.wkv.weight"), "BF16", vec![128, 128], make_bf16_bytes(128 * 128, 50));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.compressor.wgate.weight"), "BF16", vec![128, 128], make_bf16_bytes(128 * 128, 51));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.compressor.norm.weight"), "F32", vec![128], make_f32_bytes(128, 52));

            let (iw, isc) = make_fp8_32_pair(256, 128, 77);
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.indexer.wq_b.weight"), "F8_E4M3", vec![256, 128], iw);
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.indexer.wq_b.scale"), "F8_E8M0", vec![8, 4], isc);
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.indexer.weights_proj.weight"), "BF16", vec![2, 128], make_bf16_bytes(256, 53));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.indexer.wk.weight"), "BF16", vec![128, 128], make_bf16_bytes(128 * 128, 54));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}attn.indexer.k_norm.weight"), "F32", vec![128], make_f32_bytes(128, 55));

            let (ew, esc) = make_fp8_32_pair(128, 128, 88);
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}engram.q_weight"), "BF16", vec![128, 128], make_bf16_bytes(128 * 128, 56));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}engram.k_weight"), "BF16", vec![128, 128], make_bf16_bytes(128 * 128, 57));
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}engram.wkv.weight"), "F8_E4M3", vec![128, 128], ew);
            push_entry(&mut shard0, &mut wmap, s0_name, format!("{q}engram.wkv.scale"), "F8_E8M0", vec![4, 4], esc);
        }

        // Routed experts in shard 1
        for e in 0..n_expert {
            for (m, rows, cols, ms) in [
                ("w1", inter, hidden, 1u8),
                ("w3", inter, hidden, 2u8),
                ("w2", hidden, inter, 3u8),
            ] {
                let (w, sc) = make_mxfp4_pair(rows, cols, (l as u8) * 16 + (e as u8) * 4 + ms);
                let wn = format!("{q}ffn.experts.{e}.{m}.weight");
                let sn = format!("{q}ffn.experts.{e}.{m}.scale");
                wmap.insert(wn.clone(), "model-00002-of-00002.safetensors".into());
                wmap.insert(sn.clone(), "model-00002-of-00002.safetensors".into());
                shard1.push(StEntry {
                    name: wn,
                    dtype: "U8",
                    shape: vec![rows, cols / 2],
                    data: w,
                });
                shard1.push(StEntry {
                    name: sn,
                    dtype: "U8",
                    shape: vec![rows, cols / 32],
                    data: sc,
                });
            }
        }
    }

    write_safetensors_shard(&dir.join("model-00001-of-00002.safetensors"), &shard0);
    write_safetensors_shard(&dir.join("model-00002-of-00002.safetensors"), &shard1);
    let idx_json = serde_json::json!({ "weight_map": wmap });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&idx_json).unwrap(),
    )
    .unwrap();

    // Also build a GGUF imatrix file
    let imat_path = dir.join("test.imatrix.dat");
    let mut imat_data: Vec<(String, Vec<f32>, Vec<f32>)> = Vec::new();
    for l in 0..n_layer {
        for which in ["w1", "w3", "w2"] {
            let name = ImatrixFile::gguf_name_for_expert(l as u32, which).unwrap();
            let sum2 = vec![1.0f32; n_expert * 128];
            let counts = vec![(l as f32 + 1.0) * 10.0, (l as f32 + 1.0) * 30.0];
            imat_data.push((name, sum2, counts));
        }
    }
    let save_entries: Vec<ImatrixSaveEntry<'_>> = imat_data
        .iter()
        .map(|(name, sum2, counts)| ImatrixSaveEntry {
            name,
            cols: 128,
            n_expert: n_expert as u64,
            sum2,
            counts,
        })
        .collect();
    ImatrixFile::save_gguf(&imat_path, "synthetic", 1, 128, &save_entries).unwrap();
    imat_path
}

#[test]
fn e2e_quantize_roundtrip_info_cfgcheck_fp8check_and_distributed_exphash() {
    let tmp = TempDir::new("e2e");
    let ckpt_dir = tmp.0.join("ckpt");
    fs::create_dir_all(&ckpt_dir).unwrap();
    let imat_path = build_synthetic_v41_checkpoint(&ckpt_dir);

    let out_direct = tmp.0.join("direct.aff");
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        out: out_direct.clone(),
        imat_path: Some(imat_path.clone()),
        nthread: 2,
        ..Default::default()
    })
    .unwrap();

    // 1. AffReader + aff-info verification
    let reader = AffReader::open(&out_direct).unwrap();
    assert_eq!(reader.layer_count(), 2);
    assert_eq!(reader.header().expert_pool_off % K_POOL_ALIGN, 0);
    assert!(reader.find_tensor("__codebook").is_some());
    assert!(reader.profile().is_some());

    let info_txt = format_aff_info(&reader, "direct.aff", true);
    assert!(info_txt.contains("flags           profile"));
    assert!(info_txt.contains("2MiB aligned"));
    assert!(info_txt.contains("4 experts across 2 layers"));
    assert!(info_txt.contains("expert popularity profile: present"));
    assert!(info_txt.contains("expert 0 layout (layer 0)"));
    assert!(info_txt.contains("q2p875q4"));

    // 2. aff-cfgcheck verification
    let cfg = ModelConfig::from_json(reader.meta().unwrap()).unwrap();
    let cfg_txt = format_cfgcheck(&cfg);
    assert!(cfg_txt.contains("arch            deepseek_v41"));
    assert!(cfg_txt.contains("sqrtsoftplus, temp 1.125, scale 1.500"));
    assert!(cfg_txt.contains(" 0  ratio 0   "));
    assert!(cfg_txt.contains(" 1  ratio 1   KV IDX ENGRAM"));

    // 3. aff-fp8check verification (proves 32x32 -> 128x128 refold accuracy)
    let fp8_rep = verify_fp8_container(&reader, &ckpt_dir).unwrap();
    assert_eq!(fp8_rep.bad, 0, "fp8 errors: {:?}", fp8_rep.lines);
    assert_eq!(fp8_rep.checked, 18); // 8 tensors in L0 + 10 tensors in L1
    assert!(fp8_rep.worst_rel < 1e-5);

    // 4. Distributed mode (--codebook-out -> --experts-dir -> --experts-from) reproduces identical experts
    let cb_raw = tmp.0.join("cb.raw");
    let ex_dir = tmp.0.join("ex_blobs");
    let out_dist = tmp.0.join("dist.aff");

    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        cb_out: Some(cb_raw.clone()),
        nthread: 2,
        ..Default::default()
    })
    .unwrap();
    assert!(cb_raw.exists());

    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        imat_path: Some(imat_path.clone()),
        cb_raw: Some(cb_raw.clone()),
        ex_dir: Some(ex_dir.clone()),
        lr_begin: 0,
        lr_end: 1,
        nthread: 2,
        ..Default::default()
    })
    .unwrap();
    // Re-running layer 0..2 resumes L000 and builds L001
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        imat_path: Some(imat_path.clone()),
        cb_raw: Some(cb_raw.clone()),
        ex_dir: Some(ex_dir.clone()),
        lr_begin: 0,
        lr_end: 2,
        nthread: 2,
        ..Default::default()
    })
    .unwrap();

    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        out: out_dist.clone(),
        imat_path: Some(imat_path),
        cb_raw: Some(cb_raw),
        ex_from: Some(ex_dir),
        nthread: 2,
        ..Default::default()
    })
    .unwrap();

    let dist_reader = AffReader::open(&out_dist).unwrap();
    let h_direct = compute_exphash(&reader, None);
    let h_dist = compute_exphash(&dist_reader, None);
    assert_eq!(h_direct, h_dist);

    // Verify [layers] cap on compute_exphash
    let h_l1 = compute_exphash(&reader, Some(1));
    assert_eq!(h_l1.len(), 2);
    assert_eq!(h_l1, h_direct[..2]);
}

#[test]
fn fp8check_detects_corrupted_scale_and_reblock_roundtrip() {
    let tmp = TempDir::new("fp8bad");
    let ckpt_dir = tmp.0.join("ckpt");
    fs::create_dir_all(&ckpt_dir).unwrap();

    let (w, sc) = make_fp8_32_pair(128, 128, 5);
    let (rb_w, mut rb_s) = fp8_reblock_32_to_128(&w, &sc, 128, 128).unwrap();

    write_safetensors_shard(
        &ckpt_dir.join("s0.safetensors"),
        &[
            StEntry {
                name: "layers.0.attn.wq_a.weight".into(),
                dtype: "F8_E4M3".into(),
                shape: vec![128, 128],
                data: w,
            },
            StEntry {
                name: "layers.0.attn.wq_a.scale".into(),
                dtype: "F8_E8M0".into(),
                shape: vec![4, 4],
                data: sc,
            },
        ],
    );
    fs::write(
        ckpt_dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"layers.0.attn.wq_a.weight":"s0.safetensors","layers.0.attn.wq_a.scale":"s0.safetensors"}}"#,
    )
    .unwrap();

    // Corrupt the scale byte so fp8check must flag it as bad
    rb_s[0] = rb_s[0].wrapping_add(5);
    let aff_path = tmp.0.join("bad.aff");
    let geom = aff_core::format::ExpertGeometry {
        hidden: 256,
        intermediate: 256,
        gate_q: AffQuant::Q2P875Q4,
        up_q: AffQuant::Q2P875Q4,
        down_q: AffQuant::Q2P875Q4,
    };
    let mut writer = AffWriter::begin(
        &aff_path,
        r#"{"num_hidden_layers":1,"hidden_size":256}"#,
        &[LayerDecl { n_experts: 1, geom }],
        &[TensorDecl {
            name: "blk.0.attn_q_a".into(),
            rows: 128,
            cols: 128,
            quant: AffQuant::Fp8E4M3,
        }],
    )
    .unwrap();
    writer
        .write_tensor(
            "blk.0.attn_q_a",
            &MatrixData {
                data: &rb_w,
                scales: &rb_s,
                rscales: &[],
            },
        )
        .unwrap();
    let e_zero = vec![0u8; writer.missing_experts() as usize];
    let _ = e_zero;
    let l0 = aff_core::format::AffLayerDesc::default();
    let _ = l0;
    let mut g_d = aff_core::format::AffMatrixDesc::default();
    let mut u_d = aff_core::format::AffMatrixDesc::default();
    let mut d_d = aff_core::format::AffMatrixDesc::default();
    aff_core::format::compute_expert_layout(&geom, &mut g_d, &mut u_d, &mut d_d);
    let gd = vec![0u8; g_d.data_size as usize];
    let gs = vec![0u8; g_d.scale_size as usize];
    let gr = vec![0u8; g_d.rscale_size as usize];
    let dd = vec![0u8; d_d.data_size as usize];
    let ds = vec![0u8; d_d.scale_size as usize];
    let dr = vec![0u8; d_d.rscale_size as usize];
    writer
        .write_expert(
            0,
            0,
            &ExpertData {
                gate: MatrixData { data: &gd, scales: &gs, rscales: &gr },
                up: MatrixData { data: &gd, scales: &gs, rscales: &gr },
                down: MatrixData { data: &dd, scales: &ds, rscales: &dr },
            },
        )
        .unwrap();
    writer.finalize().unwrap();

    let r = AffReader::open(&aff_path).unwrap();
    let rep = verify_fp8_container(&r, &ckpt_dir).unwrap();
    assert_eq!(rep.checked, 1);
    assert_eq!(rep.bad, 1);

    // Also verify manual FNV64 matches compute_exphash
    let hashes = compute_exphash(&r, None);
    assert_eq!(hashes.len(), 1);
    assert_eq!(hashes[0].2, fnv64(r.expert_slice(0, 0)));
}

#[test]
fn engram_hash_decode_and_resume_parity() {
    let tmp = TempDir::new("engram");
    let eng_path = tmp.0.join("test.engram");
    let mut f = File::create(&eng_path).unwrap();
    f.write_all(b"AFFENGRM").unwrap();
    // version=1, n_layer=1, max_ngram=3, n_heads=2, head_dim=32, n_cols=4, vocab=16, cvocab=8, pad=2
    for v in [1u32, 1, 3, 2, 32, 4, 16, 8, 2] {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    f.write_all(&64u64.to_le_bytes()).unwrap(); // rows
    for m in [101i64, 203, 307] {
        f.write_all(&m.to_le_bytes()).unwrap();
    }
    for p in [13i64, 17, 19, 23] {
        f.write_all(&p.to_le_bytes()).unwrap();
    }
    for o in [0i64, 13, 30, 41] {
        f.write_all(&o.to_le_bytes()).unwrap();
    }
    for tid in 0..16i32 {
        f.write_all(&(tid % 8).to_le_bytes()).unwrap();
    }
    drop(f);

    let c = Arc::new(EngramConsts::load(&eng_path).unwrap());
    let ids = vec![1u32, 5, 7, 3, 9, 11, 4];
    let cols = (c.n_layer * c.n_cols) as usize;

    let mut h_batch = EngramHash::new(Arc::clone(&c), 32);
    let mut out_batch = vec![0i64; ids.len() * cols];
    h_batch.push(&ids, 0, &mut out_batch, None);

    let mut h_dec = EngramHash::new(Arc::clone(&c), 32);
    let mut out_dec = vec![0i64; ids.len() * cols];
    for t in 0..ids.len() {
        h_dec.push(&ids[t..t + 1], t as u64, &mut out_dec[t * cols..(t + 1) * cols], None);
    }
    assert_eq!(out_batch, out_dec);

    // Resume at K=3 with seed reproduces batch; without seed diverges
    let k_at = 3usize;
    let rev: Vec<u32> = ids.iter().copied().rev().collect();
    let mut scratch = vec![0i64; rev.len() * cols];

    let mut h_res = EngramHash::new(Arc::clone(&c), 32);
    h_res.push(&rev, 0, &mut scratch, None);
    let k = k_at.min(h_res.lookback() as usize);
    h_res.seed(&ids[k_at - k..k_at], (k_at - k) as u64);
    let mut out_res = out_batch.clone();
    h_res.push(&ids[k_at..], k_at as u64, &mut out_res[k_at * cols..], None);
    assert_eq!(out_batch, out_res);

    let mut h_noseed = EngramHash::new(Arc::clone(&c), 32);
    h_noseed.push(&rev, 0, &mut scratch, None);
    let mut out_noseed = out_batch.clone();
    h_noseed.push(&ids[k_at..], k_at as u64, &mut out_noseed[k_at * cols..], None);
    assert_ne!(out_batch, out_noseed);
}

#[test]
fn mxfp4_layers_reuse_aff_and_experts_from_roundtrip() {
    use aff_safetensors::SafeTensorsFile;

    let tmp = TempDir::new("mxfp4_reuse");
    let ckpt_dir = tmp.0.join("ckpt");
    fs::create_dir_all(&ckpt_dir).unwrap();
    let imat_path = build_synthetic_v41_checkpoint(&ckpt_dir);

    // 1. Base Q2P875Q4 container.
    let base_aff = tmp.0.join("base.aff");
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        out: base_aff.clone(),
        imat_path: Some(imat_path.clone()),
        nthread: 2,
        ..Default::default()
    })
    .unwrap();
    let base_reader = AffReader::open(&base_aff).unwrap();

    // 2. Direct mixed quantize: layer 0 has down=MxFp4 (via --mxfp4-down-layers 0),
    //    layer 1 has gate/up/down=MxFp4 (via --mxfp4-layers 1).
    let mixed_aff = tmp.0.join("mixed.aff");
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        out: mixed_aff.clone(),
        imat_path: Some(imat_path.clone()),
        nthread: 2,
        mxfp4_layers: Some("1".into()),
        mxfp4_down_layers: Some("0-1".into()),
        ..Default::default()
    })
    .unwrap();
    let mixed_reader = AffReader::open(&mixed_aff).unwrap();
    assert_eq!(mixed_reader.layer(0).gate.quant, AffQuant::Q2P875Q4 as u32);
    assert_eq!(mixed_reader.layer(0).up.quant, AffQuant::Q2P875Q4 as u32);
    assert_eq!(mixed_reader.layer(0).down.quant, AffQuant::MxFp4 as u32);
    assert_eq!(mixed_reader.layer(1).gate.quant, AffQuant::MxFp4 as u32);
    assert_eq!(mixed_reader.layer(1).up.quant, AffQuant::MxFp4 as u32);
    assert_eq!(mixed_reader.layer(1).down.quant, AffQuant::MxFp4 as u32);
    assert!(mixed_reader.find_tensor("__codebook").is_some());

    // Heterogeneous aff-info --experts lists distinct per-layer layouts.
    let mixed_info = format_aff_info(&mixed_reader, "mixed.aff", true);
    assert!(mixed_info.contains("expert 0 layout (layer 0)"));
    assert!(mixed_info.contains("expert 0 layout (layer 1)"));
    assert!(mixed_info.contains("q2p875q4"));
    assert!(mixed_info.contains("mxfp4"));

    // 3. --reuse-aff from base.aff -> reuse_mixed.aff with same layer overrides + --hadamard.
    //    Hadamard must NOT touch MxFp4 matrices; Q2 matrices, dense tensors, __codebook, profile are copied verbatim.
    let reuse_mixed_aff = tmp.0.join("reuse_mixed.aff");
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        out: reuse_mixed_aff.clone(),
        nthread: 2,
        use_hadamard: true,
        mxfp4_layers: Some("1".into()),
        mxfp4_down_layers: Some("0-1".into()),
        reuse_aff: Some(base_aff.clone()),
        ..Default::default()
    })
    .unwrap();
    let reuse_reader = AffReader::open(&reuse_mixed_aff).unwrap();
    assert_eq!(reuse_reader.profile().unwrap(), base_reader.profile().unwrap());
    assert_eq!(
        reuse_reader.tensor_data(reuse_reader.find_tensor("__codebook").unwrap()),
        base_reader.tensor_data(base_reader.find_tensor("__codebook").unwrap())
    );
    for t in base_reader.tensors() {
        let name = aff_tools::tensor_entry_name(t);
        let rt = reuse_reader.find_tensor(name).unwrap();
        assert_eq!(reuse_reader.tensor_data(rt), base_reader.tensor_data(t));
        assert_eq!(reuse_reader.tensor_scales(rt), base_reader.tensor_scales(t));
    }

    // Verify layer 0 gate/up match base.aff verbatim, while MxFp4 matrices match safetensors raw bytes.
    let shard1 = SafeTensorsFile::open(ckpt_dir.join("model-00002-of-00002.safetensors")).unwrap();
    for e in 0..2u32 {
        let base_ev = base_reader.expert(0, e);
        let reuse_ev = reuse_reader.expert(0, e);
        assert_eq!(reuse_ev.gate.data, base_ev.gate.data);
        assert_eq!(reuse_ev.gate.scales, base_ev.gate.scales);
        assert_eq!(reuse_ev.gate.rscales, base_ev.gate.rscales);
        assert_eq!(reuse_ev.up.data, base_ev.up.data);
        assert_eq!(reuse_ev.up.scales, base_ev.up.scales);
        assert_eq!(reuse_ev.up.rscales, base_ev.up.rscales);

        let w2_w = shard1.find(&format!("layers.0.ffn.experts.{e}.w2.weight")).unwrap();
        let w2_s = shard1.find(&format!("layers.0.ffn.experts.{e}.w2.scale")).unwrap();
        assert_eq!(reuse_ev.down.data, shard1.tensor_bytes(w2_w));
        assert_eq!(reuse_ev.down.scales.unwrap(), shard1.tensor_bytes(w2_s));
        assert!(reuse_ev.down.rscales.is_none());

        let l1_reuse = reuse_reader.expert(1, e);
        let l1_direct = mixed_reader.expert(1, e);
        assert_eq!(l1_reuse.gate.data, l1_direct.gate.data);
        assert_eq!(l1_reuse.gate.scales, l1_direct.gate.scales);
        assert_eq!(l1_reuse.up.data, l1_direct.up.data);
        assert_eq!(l1_reuse.down.data, l1_direct.down.data);
    }

    // 4. All-MXFP4 direct quantize (skips codebook fit & omits __codebook) + --experts-from with sz == 0 rscales.
    let all_mxfp4_aff = tmp.0.join("all_mxfp4.aff");
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        out: all_mxfp4_aff.clone(),
        imat_path: Some(imat_path.clone()),
        nthread: 2,
        mxfp4_layers: Some("0-1".into()),
        ..Default::default()
    })
    .unwrap();
    let all_reader = AffReader::open(&all_mxfp4_aff).unwrap();
    assert!(all_reader.find_tensor("__codebook").is_none());
    assert_eq!(all_reader.layer(0).gate.quant, AffQuant::MxFp4 as u32);
    assert_eq!(all_reader.layer(1).down.quant, AffQuant::MxFp4 as u32);

    let ex_dir = tmp.0.join("mxfp4_ex");
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        ex_dir: Some(ex_dir.clone()),
        mxfp4_layers: Some("0-1".into()),
        nthread: 2,
        ..Default::default()
    })
    .unwrap();
    let all_from_ex = tmp.0.join("all_mxfp4_exfrom.aff");
    run_quantize(&QuantizeOptions {
        src: ckpt_dir.clone(),
        out: all_from_ex.clone(),
        ex_from: Some(ex_dir),
        mxfp4_layers: Some("0-1".into()),
        nthread: 2,
        ..Default::default()
    })
    .unwrap();
    let ex_reader = AffReader::open(&all_from_ex).unwrap();
    assert_eq!(
        compute_exphash(&all_reader, None),
        compute_exphash(&ex_reader, None)
    );

    // 5. Error reporting: non-deepseek_v41 checkpoint rejected by --reuse-aff.
    let bad_ckpt = tmp.0.join("bad_ckpt");
    fs::create_dir_all(&bad_ckpt).unwrap();
    fs::write(
        bad_ckpt.join("config.json"),
        r#"{"model_type":"deepseek_v4","num_hidden_layers":2,"hidden_size":128,"moe_intermediate_size":128,"n_routed_experts":2}"#,
    )
    .unwrap();
    let err = run_quantize(&QuantizeOptions {
        src: bad_ckpt,
        out: tmp.0.join("bad_out.aff"),
        reuse_aff: Some(base_aff),
        mxfp4_layers: Some("0".into()),
        ..Default::default()
    })
    .unwrap_err();
    match err {
        aff_tools::ToolFailure::Fatal(msg) => assert!(msg.contains("deepseek_v41"), "msg={msg}"),
        other => panic!("expected Fatal, got {other:?}"),
    }
}
