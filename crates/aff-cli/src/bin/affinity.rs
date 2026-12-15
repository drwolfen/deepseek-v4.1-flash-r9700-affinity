//! Native Rust `affinity` binary — hybrid CPU+GPU MoE inference engine and HTTP/SSE server.
//!
//! 100% parity port of `tools/affinity.cpp`:
//! - CLI flags, env vars, help text, build stamp, and RDNA4 `GPU_MAX_HW_QUEUES` workaround
//! - GPU initialization (`DenseGpu`, `StaticPlacement`, `HostExpertPool`, `VramLedger`, `GpuKeepalive`)
//! - Model + DSpark + Engram + ViT + Tokenizer + PrefixCache (`0x733de762fee543e6`)
//! - Offline modes (`--dump-tokens`, `--dump-logits`, `--kl-eval`, `--calibrate-tokens`, `--prefill-reps`)
//! - One-shot speculative decode and HTTP/SSE server (`/health`, `/v1/models`, `POST /v1/vram`,
//!   `/v1/chat/completions`, `/v1/completions`) with TUI dashboard and clean `SIGINT`/`SIGTERM` shutdown.

use aff_cli::cli::{
    apply_gfx12_hw_queue_workaround, drop_ext, load_expert_profile, memavailable_bytes,
    meminfo_gib, parse_args, parse_u32_csv, pcache_fingerprint, peak_rss_gib, print_build_stamp,
    statvfs_free_bytes, ParseOutcome, HELP_TEXT,
};
use aff_cli::runtime::{
    anchor_ffi_symbols, cpp_ui_sink_cb, cpp_ui_teardown_cb, draft_dev_dispatch_cb,
    make_host_pool_view, make_reader_view, pc_load_async_cb, pc_load_cb, pc_pin_host_cb,
    pc_save_async_cb, pc_save_cb, pc_sync_all_cb, pc_unpin_host_cb, placement_dev_dispatch_cb,
    placement_ffn_batch_cb, placement_preload_hint_cb, placement_reclaim_post_cb,
    placement_reclaim_pre_cb, placement_reclaim_range_cb, placement_resident_cb, DispatchCtx,
    EngineRuntime, ProfileDeltas,
    RunView,
};
use aff_cli::server_mode::run_server;
use aff_core::{init_process_cpuset, pin_thread_numa0, quant_info_u32, K_SPEC_TOK};
use aff_draft::{sam_progression_enabled, DigitVocabTable, SuffixSessionPool};
use aff_engine::model::env_bool_default_on;
use aff_engine::{
    launch_suffix_acquire, new_spec_ema_buckets, spec_decode, verify_gpu_ops_layout, BatchOps,
    BlockOut, DenseOps, DraftOps, Model, SeqState, VramLedger,
};
use aff_gpu::{
    block_timed, env_cache_freeze, global_api, route_trace_open, route_trace_resident,
    ui_set_bridge, vram_sample, xrank_compared, AffHostPoolView, AffKvDtype, AffKvPart,
    AffPlacementStrategy, DenseGpuHandle, GpuKeepalive, HipDeviceInfo, PlacementHandle,
};
use aff_pcache::{KvIo, KvRegion, PrefixCache};
use aff_placement::HostExpertPool;
use aff_tokenizer::Tokenizer;
use aff_ui::{Dashboard, DeviceInfo, Stage, UiMode};
use aff_vision::ViT;
use parking_lot::Mutex;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

const K_THINK_END: &str = "</think>";

struct UiBridgeGuard;

impl Drop for UiBridgeGuard {
    fn drop(&mut self) {
        Dashboard::global().stop();
        ui_set_bridge(None, None);
    }
}

fn main() -> ExitCode {
    anchor_ffi_symbols();
    // Must precede any HIP runtime call so ROCm reads GPU_MAX_HW_QUEUES on RDNA4.
    let _ = apply_gfx12_hw_queue_workaround();
    print_build_stamp("affinity");

    let mut args = match parse_args(std::env::args()) {
        ParseOutcome::Ok(a) => a,
        ParseOutcome::Help => {
            aff_ui::log::out(HELP_TEXT);
            return ExitCode::SUCCESS;
        }
        ParseOutcome::Error(code, msg) => {
            aff_ui::log::err(&msg);
            return ExitCode::from(code as u8);
        }
    };

    let _ = init_process_cpuset();
    let _ = pin_thread_numa0();

    // Early --dump-tokens: needs only the tokenizer, not the 101 GiB container or GPUs.
    if args.dump_tokens {
        let tok = match Tokenizer::load(&args.tok_path) {
            Ok(t) => t,
            Err(e) => {
                aff_ui::log::err(&format!("tokenizer: {e}\n"));
                return ExitCode::from(1);
            }
        };
        let ids = tok.encode(&args.prompt, true);
        let csv: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        aff_ui::log::out(&format!("{}\n", csv.join(",")));
        return ExitCode::SUCCESS;
    }

    // Bridge C++ aff::ui::{out,err,fatal} in libaff_gpu.a into Rust aff_ui::log before any GPU call.
    ui_set_bridge(Some(cpp_ui_sink_cb), Some(cpp_ui_teardown_cb));
    let _ui_guard = UiBridgeGuard;

    let mut model = Model::new();
    if args.index_topk != 0 {
        model.set_index_topk(args.index_topk);
    }
    if args.cand_topk_blocks != 0 {
        model.set_candidate_topk_blocks(args.cand_topk_blocks);
    }
    if args.engram_file.is_some() || args.engram_dir.is_some() {
        match (args.engram_file.as_deref(), args.engram_dir.as_deref()) {
            (Some(ef), Some(ed)) => {
                if let Err(e) = model.set_engram(ef, ed) {
                    aff_ui::log::err(&format!("fatal: engram: {e}\n"));
                    aff_ui::log::err(
                        "hint: check host-to-container volume mounts; --engram expects the ~507 KiB .engram index file \
                         and --engram-tables expects the directory containing model-00047-of-00048.safetensors \
                         and model-00048-of-00048.safetensors\n",
                    );
                    return ExitCode::from(1);
                }
                aff_ui::log::out(&format!(
                    "engram: {ef}, tables {:.1} GiB mmapped from {ed}\n",
                    (model.engram_bytes() as f64) / 1_073_741_824.0
                ));
            }
            _ => {
                aff_ui::log::err("fatal: --engram and --engram-tables go together\n");
                return ExitCode::from(1);
            }
        }
    }
    if args.max_layers != 0 {
        model.set_max_layers(args.max_layers);
    }

    // DeepSeek ViT (vision encoder) from engram dir or tokenizer dir.
    let mut vision_dir = args.engram_dir.clone().unwrap_or_default();
    if vision_dir.is_empty() && !args.tok_path.is_empty() {
        if let Some(slash) = args.tok_path.rfind(['/', '\\']) {
            vision_dir = args.tok_path[..slash].to_string();
        }
    }
    let vit = if !vision_dir.is_empty() {
        match ViT::load(&vision_dir) {
            Ok(v) => {
                aff_ui::log::out(&format!(
                    "vision: DeepSeek ViT loaded from {vision_dir} (32 layers, BF16, {} shard(s))\n",
                    v.shard_count()
                ));
                Some(v)
            }
            Err(e) => {
                aff_ui::log::out(&format!("vision: ViT not enabled ({e})\n"));
                None
            }
        }
    } else {
        None
    };

    // Verify exact #[repr(C)] ABI layout match with libaff_gpu.a before touching ops tables.
    if let Err(e) = verify_gpu_ops_layout() {
        aff_ui::log::err(&format!("fatal: GPU C ABI layout mismatch: {e}\n"));
        return ExitCode::from(1);
    }

    let mut dense_gpu = match DenseGpuHandle::new() {
        Ok(g) => Box::new(g),
        Err(e) => {
            aff_ui::log::err(&format!("fatal: {e}\n"));
            return ExitCode::from(1);
        }
    };
    let mut vram = VramLedger::new();
    vram.begin();
    if let Err(e) = dense_gpu.init(129_280 + 4096, 32_768, args.gpu_count) {
        aff_ui::log::err(&format!("fatal: {e}\n"));
        aff_ui::log::err(
            "Check `rocminfo | grep gfx` against the architecture this binary was built for.\n",
        );
        return ExitCode::from(1);
    }
    let mut dense_ops = DenseOps::default();
    let got_ops = unsafe {
        dense_gpu.get_dense_ops(
            (&mut dense_ops as *mut DenseOps) as *mut c_void,
            std::mem::size_of::<DenseOps>(),
        )
    };
    if !got_ops {
        aff_ui::log::err("fatal: DenseGpu::get_dense_ops failed\n");
        return ExitCode::from(1);
    }
    model.set_dense_ops(dense_ops);

    let ranks = dense_gpu.ranks();
    let mut rank_plan = Vec::with_capacity(ranks);
    for r in 0..ranks {
        rank_plan.push(dense_gpu.device(r));
    }
    let allow_nrank = std::env::var("AFF_ALLOW_NRANK")
        .ok()
        .is_some_and(|v| !v.is_empty() && !v.starts_with('0'));
    if ranks > 2 && !allow_nrank {
        aff_ui::log::err(&format!(
            "fatal: {ranks} GPUs were found and this engine supports 1 or 2. The rank count is \
             a runtime value throughout, and the expert split, the collective and \
             attention are all tested past two — but the engine as a whole emits \
             degenerate text at more than two ranks and the cause is not yet known.\n\
             Use --gpus 2 (or --gpus 1), or HIP_VISIBLE_DEVICES to choose which.\n\
             AFF_ALLOW_NRANK=1 runs it anyway, for working ON the fault. The output is \
             wrong; nothing measured under it means anything.\n"
        ));
        return ExitCode::from(1);
    }
    aff_ui::log::out(&format!(
        "tensor parallel across {ranks} GPU{}\n",
        if ranks == 1 { "" } else { "s" }
    ));
    vram.mark("hip context + staging");

    // Dashboard setup: populate GPU device metadata after HIP context exists.
    let dash = Dashboard::global();
    if let Ok(devs) = aff_gpu::gfx12_devices() {
        for dev in devs {
            if let Ok(info) = HipDeviceInfo::query(dev) {
                dash.add_device(DeviceInfo {
                    name: info.name,
                    bus_id: info.bus_id,
                    arch: info.arch,
                    cus: info.cus,
                    vram_total_gib: (info.vram_total as f64) / 1_073_741_824.0,
                });
            }
        }
    }
    if !dash.start(args.ui_mode) && args.ui_mode == UiMode::Dash {
        eprintln!("error: --ui dash needs stdout to be a terminal.");
        return ExitCode::from(2);
    }

    dash.stage(Stage::LoadDense, "dense weights", -1.0);
    if let Err(e) = model.load(&args.model_path) {
        aff_ui::log::err(&format!("load: {e}\n"));
        return ExitCode::from(1);
    }
    vram.mark("dense weights");

    let c = model.config().clone();
    aff_ui::log::out(&format!(
        "model: {} layers, {} experts (top-{}), hidden {}, vocab {}\n",
        c.n_layer, c.n_expert, c.n_expert_used, c.n_embd, c.vocab
    ));
    {
        let stem = args
            .model_path
            .rsplit('/')
            .next()
            .unwrap_or(&args.model_path);
        let qname = if let Some(r) = model.reader() {
            let mut names: Vec<&'static str> = Vec::new();
            for l in 0..r.layer_count() as usize {
                let ld = r.layer(l);
                for q in [ld.gate.quant, ld.up.quant, ld.down.quant] {
                    let qn = quant_info_u32(q).map_or("unknown", |qi| qi.name);
                    if !names.contains(&qn) {
                        names.push(qn);
                    }
                }
            }
            names.join("+")
        } else {
            String::new()
        };
        let model_name = drop_ext(stem);
        dash.bus().publish_sync(|w| {
            w.model = model_name.clone();
            w.n_layer = c.n_layer;
            w.n_expert = c.n_expert;
            w.top_k = c.n_expert_used;
            w.n_embd = c.n_embd;
            w.vocab = c.vocab;
            w.spec_width = if args.dspark_on { c.dspark_block } else { 0 };
            w.experts_total = (c.n_layer as u64) * (c.n_expert as u64);
            w.quant = qname.clone();
            w.ranks = ranks as u32;
        });
    }

    // DSpark draft model load.
    if c.dspark_block != 0 && args.dspark_on {
        let dsp = if args.dspark_path.is_empty() {
            format!("{}.dspark.aff", drop_ext(&args.model_path))
        } else {
            args.dspark_path.clone()
        };
        if let Err(e) = model.load_dspark(&dsp) {
            aff_ui::log::err(&format!(
                "dspark: {e}\n       ({dsp})\n       the checkpoint declares dspark_block_size={}, so the draft is\n       required. Write it with:\n         aff-quantize --src <ckpt> --out {dsp} --dspark --codebook {}\n",
                c.dspark_block, args.model_path
            ));
            return ExitCode::from(1);
        }
        let taps: String = c.dspark_taps.iter().map(|t| format!(" {t}")).collect();
        aff_ui::log::out(&format!(
            "dspark: {} stages, block {}, taps{}, {:.2} GiB\n",
            model.dspark().stage.len(),
            c.dspark_block,
            taps,
            (model.dspark_bytes() as f64) / 1_073_741_824.0
        ));
        let adaptive_on = env_bool_default_on("AFF_ADAPTIVE_WIDTH");
        let conf_t: f64 = std::env::var("AFF_SPEC_CONF_T")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0.0);
        let want_conf =
            adaptive_on || conf_t > 0.0 || std::env::var_os("AFF_SPEC_CONF_DEBUG").is_some();
        if want_conf {
            model.set_dspark_confidence_enabled(true);
        }
        vram.mark("draft dense weights");
    }

    // Tokenizer + thinking/DRY tables.
    let tok = if !args.tok_path.is_empty() {
        match Tokenizer::load(&args.tok_path) {
            Ok(t) => Some(t),
            Err(e) => {
                aff_ui::log::err(&format!("warning: tokenizer: {e}\n"));
                None
            }
        }
    } else {
        None
    };

    let mut think_marker_ids: Vec<i32> = Vec::new();
    let mut think_close_ids: Vec<i32> = Vec::new();
    let mut think_nl_ids: Vec<i32> = Vec::new();
    let mut dry_exempt_ids: Vec<u32> = Vec::new();
    let mut dry_exempt_lut: Vec<u8> = Vec::new();
    if let Some(ref t) = tok {
        if t.vocab_size() > 0 {
            for id in t.encode(K_THINK_END, false) {
                think_marker_ids.push(id as i32);
            }
            for id in t.encode(&format!("{K_THINK_END}\n\n"), false) {
                think_close_ids.push(id as i32);
            }
            if t.eos() >= 0 {
                dry_exempt_ids.push(t.eos() as u32);
            }
            for &mid in &think_marker_ids {
                if mid >= 0 {
                    dry_exempt_ids.push(mid as u32);
                }
            }
            let vsz = t.vocab_size();
            let fullwidth_prefix = b"<\xef\xbd\x9c";
            for id in 0..vsz {
                let piece = t.decode_one(id);
                if piece.contains(&b'\n') {
                    think_nl_ids.push(id as i32);
                }
                if piece.starts_with(fullwidth_prefix)
                    || piece == b"</think>"
                    || piece == b"<think>"
                {
                    dry_exempt_ids.push(id);
                }
            }
            think_nl_ids.sort_unstable();
            dry_exempt_ids.sort_unstable();
            dry_exempt_ids.dedup();
            dry_exempt_lut.resize(vsz as usize, 0);
            for &id in &dry_exempt_ids {
                if (id as usize) < dry_exempt_lut.len() {
                    dry_exempt_lut[id as usize] = 1;
                }
            }
        }
    }

    // KV cache, prefill batch arena, draft arena, runtime reservation, engram, and prefix cache.
    let n_stage = model.dspark().stage.len() as u32;
    let kv_autogrow_started;
    let mut pcache_regions: Vec<KvRegion> = Vec::new();
    let mut prefix_cache = PrefixCache::new();
    {
        let mut comp_rows = vec![0u32; (c.n_layer + n_stage) as usize];
        let mut max_comp = 0u32;
        let mut comp_total = 0u64;
        for l in 0..c.n_layer {
            let r = c.ratio_for(l);
            comp_rows[l as usize] = if r != 0 && c.is_kv_source(l) {
                (args.max_kv_positions / (r as u64) + 2) as u32
            } else {
                0
            };
            max_comp = max_comp.max(comp_rows[l as usize]);
            comp_total += comp_rows[l as usize] as u64;
        }
        if let Err(e) = dense_gpu.hc_init(c.n_embd, c.hc_mult) {
            aff_ui::log::out(&format!("hidden state: on host ({e})\n"));
        }
        if args.slots > 1 {
            if args.kv_commit_positions != args.max_kv_positions {
                aff_ui::log::fatal(&format!(
                    "--slots {} needs --kv-commit == --kv-size ({} != {}): a slot is backed \
                     in full at load, because the KV grower tracks one sequence.\n",
                    args.slots, args.kv_commit_positions, args.max_kv_positions
                ));
                return ExitCode::from(1);
            }
            if !dense_gpu.set_n_slots(args.slots) {
                aff_ui::log::fatal(&format!("--slots {} out of range (1..16)\n", args.slots));
                return ExitCode::from(1);
            }
            aff_ui::log::out(&format!(
                "slots: {} sequences, {} positions each ({} total)\n",
                args.slots,
                args.max_kv_positions,
                args.max_kv_positions * (args.slots as u64)
            ));
        }
        match dense_gpu.attn_init(
            c.n_layer + n_stage,
            c.n_head,
            c.head_dim,
            c.rope_dim,
            c.sliding,
            &comp_rows,
            AffKvDtype::Fp8R,
            args.max_kv_positions,
            args.kv_commit_positions,
        ) {
            Ok(()) => {
                aff_ui::log::out(&format!(
                    "kv cache: {} positions reserved, {} backed with {:.2} GiB of VRAM \
                     ({} raw/layer, widest {max_comp} of {comp_total} comp rows)\n",
                    args.max_kv_positions,
                    args.kv_commit_positions,
                    (dense_gpu.stats().kv_bytes as f64) / 1_073_741_824.0,
                    c.sliding
                ));
            }
            Err(e) => {
                aff_ui::log::out(&format!("kv cache: on host ({e})\n"));
            }
        }
        dense_gpu.kv_autogrow_start(args.kv_margin_positions);
        kv_autogrow_started = true;
        vram.mark("kv cache");

        if args.prefill_chunk > 0 {
            let orig_prefill_chunk = args.prefill_chunk;
            if !args.prefill_chunk_set {
                let r_eff = ranks.max(1);
                let vs = vram_sample().unwrap_or_default();
                let mut min_free = u64::MAX;
                for s in vs.iter().take(r_eff) {
                    let free_g = (s.total_gib - s.used_gib).max(0.0);
                    min_free = min_free.min((free_g * 1_073_741_824.0) as u64);
                }
                let mut want = if min_free != u64::MAX && min_free >= (24u64 << 30) {
                    8192u32
                } else {
                    4096u32
                };
                if let Ok(ce) = std::env::var("AFF_PREFILL_CHUNK") {
                    if let Ok(v) = ce.trim().parse::<u64>() {
                        if v > 0 {
                            let r128 = ((v + 127) & !127) as u32;
                            if r128 > 8192 {
                                aff_ui::log::err(&format!(
                                    "warning: AFF_PREFILL_CHUNK={v} clamped to 8192 (64 KiB moe_plan LDS limit)\n"
                                ));
                            }
                            want = r128.clamp(128, 8192);
                        }
                    }
                }
                if want > args.prefill_chunk {
                    let nh_r = ((c.n_head as u64) / (r_eff as u64)).max(1);
                    let per_tok = (c.n_embd as u64) * ((c.hc_mult as u64) * 4 + 8)
                        + 8 * (c.o_lora_rank as u64) * 4
                        + nh_r * (c.head_dim as u64) * 6;
                    const K_HEADROOM: u64 = 1024u64 << 20;
                    let mut scaled = want;
                    if min_free != u64::MAX {
                        while scaled > args.prefill_chunk
                            && ((scaled as u64) * per_tok + K_HEADROOM > min_free)
                        {
                            scaled = if scaled > args.prefill_chunk + 128 {
                                scaled - 128
                            } else {
                                args.prefill_chunk
                            };
                        }
                    }
                    args.prefill_chunk = scaled;
                }
            }
            let mut batch_res = dense_gpu.batch_init(
                args.prefill_chunk,
                c.n_embd,
                c.hc_mult,
                c.n_head,
                c.head_dim,
                8 * c.o_lora_rank,
                c.vocab,
                c.index_topk,
            );
            if batch_res.is_err() && args.prefill_chunk > orig_prefill_chunk {
                args.prefill_chunk = orig_prefill_chunk;
                batch_res = dense_gpu.batch_init(
                    args.prefill_chunk,
                    c.n_embd,
                    c.hc_mult,
                    c.n_head,
                    c.head_dim,
                    8 * c.o_lora_rank,
                    c.vocab,
                    c.index_topk,
                );
            }
            match batch_res {
                Ok(()) => {
                    let mut bops = BatchOps::default();
                    if unsafe {
                        dense_gpu.get_batch_ops(
                            (&mut bops as *mut BatchOps) as *mut c_void,
                            std::mem::size_of::<BatchOps>(),
                        )
                    } {
                        model.set_batch_ops(bops);
                    }
                    aff_ui::log::out(&format!(
                        "prefill: batched, up to {} tokens per chunk\n",
                        dense_gpu.batch_cap()
                    ));
                }
                Err(e) => {
                    aff_ui::log::out(&format!("prefill: one token at a time ({e})\n"));
                }
            }
            vram.mark("prefill arena");
        }

        // Refuse to run degraded if any dense tensor spilled to CPU.
        let ds = dense_gpu.stats();
        if ds.cpu_fallbacks != 0 {
            let vs = vram_sample().unwrap_or_default();
            let (free_mib, total_mib) = if let Some(s) = vs.first() {
                ((s.total_gib - s.used_gib) * 1024.0, s.total_gib * 1024.0)
            } else {
                (0.0, 0.0)
            };
            aff_ui::log::err(&format!(
                "\nfatal: {} dense tensors did not fit and were left on the CPU, so this engine \
                 cannot run.\n       card 0 has {free_mib:.0} MiB free of {total_mib:.0} MiB.\n\
                 \x20      The usual cause is another affinity still holding VRAM: a process exits before\n\
                 \x20      the driver releases its memory, so a restart that only waits for the process\n\
                 \x20      comes up starved. Check with `rocm-smi --showpids` and wait for the memory to\n\
                 \x20      come back, not just for the pid to go.\n",
                ds.cpu_fallbacks
            ));
            dense_gpu.kv_autogrow_stop();
            return ExitCode::from(1);
        }

        if n_stage > 0 {
            if let Err(e) = dense_gpu.draft_init(
                c.n_embd,
                c.n_embd * (c.dspark_taps.len() as u32),
                c.vocab,
                c.dspark_markov_rank,
            ) {
                aff_ui::log::err(&format!("dspark: draft arena: {e}\n"));
                dense_gpu.kv_autogrow_stop();
                return ExitCode::from(1);
            }
            vram.mark("draft arena");
        }

        let mut ratios = vec![0u32; c.n_layer as usize];
        let mut key_layers = vec![0u8; c.n_layer as usize];
        for l in 0..c.n_layer {
            ratios[l as usize] = c.ratio_for(l);
            key_layers[l as usize] = if c.v41 && c.is_kv_source(l) { 1 } else { 0 };
        }
        let cand_block = if c.v41 && c.candidate_source_layer >= 0 {
            c.candidate_block
        } else {
            0
        };
        let cand_topk = if c.v41 && c.candidate_source_layer >= 0 {
            c.candidate_topk_blocks
        } else {
            0
        };
        if let Err(e) = dense_gpu.reserve_runtime(
            &ratios,
            c.head_dim,
            c.index_head_dim,
            c.index_n_heads,
            if c.v41 { Some(&key_layers) } else { None },
            cand_block,
            cand_topk,
        ) {
            aff_ui::log::out(&format!(
                "runtime reservation: {e} — expert placement will over-commit\n"
            ));
        }
        vram.mark("compressor + indexer");

        if model.engram_on() && args.prefill_chunk > 0 {
            let out_dim = (c.hc_mult + 1) * c.n_embd;
            if !dense_gpu.engram_reserve(args.prefill_chunk, model.engram_in_dim(), out_dim) {
                aff_ui::log::out(
                    "engram reservation failed — its buffers will come out of the free-VRAM reserve\n",
                );
            }
            vram.mark("engram");
        }

        // PrefixCache setup.
        if !args.pcache.dir.is_empty() || args.pcache_verify {
            let mut add = |part: AffKvPart, layer: u32, ratio: u32| {
                if let Some((rb, rows)) = dense_gpu.kv_part_geometry(part, layer) {
                    pcache_regions.push(KvRegion {
                        part: part as u8,
                        layer,
                        row_bytes: rb,
                        rows,
                        ratio,
                    });
                }
            };
            for l in 0..(c.n_layer + n_stage) {
                add(AffKvPart::Raw, l, 0);
            }
            for l in 0..c.n_layer {
                let r = c.ratio_for(l);
                if r == 0 {
                    continue;
                }
                add(AffKvPart::Comp, l, r);
                add(AffKvPart::Idx8, l, r);
                add(AffKvPart::IdxScale, l, r);
                add(AffKvPart::Hist, l, 0);
                add(AffKvPart::IdxHist, l, 0);
            }
            let fp = pcache_fingerprint(
                AffKvDtype::Fp8R as u64,
                c.n_layer,
                n_stage,
                c.head_dim,
                c.rope_dim,
                c.sliding,
                c.n_head,
                c.index_head_dim,
                args.max_kv_positions,
                args.pcache.block_tokens,
                model.reader().map_or(0, |r| r.header().file_size),
                &ratios,
            );
            let mut pio = KvIo {
                save: Some(pc_save_cb),
                load: Some(pc_load_cb),
                ctx: (&mut *dense_gpu as *mut DenseGpuHandle) as *mut c_void,
                ..KvIo::default()
            };
            if env_bool_default_on("AFF_PCACHE_BATCH_IO") {
                pio.save_async = Some(pc_save_async_cb);
                pio.load_async = Some(pc_load_async_cb);
                pio.sync_all = Some(pc_sync_all_cb);
                pio.pin_host = Some(pc_pin_host_cb);
                pio.unpin_host = Some(pc_unpin_host_cb);
            }
            if args.pcache.budget_bytes == 0 && !args.pcache.dir.is_empty() {
                args.pcache.budget_bytes = match statvfs_free_bytes(&args.pcache.dir) {
                    Some(freeb) => (freeb / 4).min(64u64 << 30),
                    None => 8u64 << 30,
                };
                aff_ui::log::err(&format!(
                    "prefix cache: sized to {:.1} GiB from free space on {}; set --prefix-cache-gib to choose.\n",
                    (args.pcache.budget_bytes as f64) / 1_073_741_824.0,
                    args.pcache.dir
                ));
            }
            args.pcache.ranks = ranks as u32;
            if !args.pcache.dir.is_empty() {
                if let Err(e) = prefix_cache.open(args.pcache.clone(), &pcache_regions, pio, fp) {
                    aff_ui::log::err(&format!("fatal: prefix cache: {e}\n"));
                    dense_gpu.kv_autogrow_stop();
                    return ExitCode::from(1);
                }
                aff_ui::log::out(&format!(
                    "prefix cache: {}, {:.1} GiB, {}-token blocks ({:.2} MiB each, {} slots), \
                     checkpoint {:.2} MiB ({} slots){}\n",
                    args.pcache.dir,
                    (args.pcache.budget_bytes as f64) / 1_073_741_824.0,
                    args.pcache.block_tokens,
                    (prefix_cache.block_bytes() as f64) / 1_048_576.0,
                    prefix_cache.block_slots(),
                    (prefix_cache.ckpt_bytes() as f64) / 1_048_576.0,
                    prefix_cache.ckpt_slots(),
                    if args.pcache.persistent {
                        ", persistent"
                    } else {
                        ""
                    }
                ));
            }
        }
    }

    {
        let ds = dense_gpu.stats();
        aff_ui::log::out(&format!(
            "dense on gpu: {} tensors, {:.2} GiB across {} ranks ({:.2} GiB/card) in {:.1} s\n",
            ds.tensors,
            (ds.bytes as f64) / 1_073_741_824.0,
            ds.ranks,
            (ds.bytes as f64) / 1_073_741_824.0 / (ds.ranks.max(1) as f64),
            ds.upload_seconds
        ));
    }

    // Draft expert placement (before target placement so target takes remaining VRAM).
    let mut draft_placement: Option<Box<PlacementHandle>> = None;
    let mut drctx_box: Option<Box<DispatchCtx>> = None;
    let mut draft_wants_pool = false;
    if c.dspark_block != 0 && args.dspark_on {
        let Some(d_reader) = model.dspark_reader() else {
            aff_ui::log::err("dspark: internal error: missing draft reader\n");
            dense_gpu.kv_autogrow_stop();
            return ExitCode::from(1);
        };
        let d_n_expert = if c.dspark_n_expert != 0 {
            c.dspark_n_expert
        } else {
            c.n_expert
        };
        let d_n_used = if c.dspark_n_expert_used != 0 {
            c.dspark_n_expert_used
        } else {
            c.n_expert_used
        };
        let d_stride = (0..d_reader.layer_count() as usize)
            .map(|l| d_reader.layer(l).stride)
            .max()
            .unwrap_or(0);
        let shard_gib = (d_stride as f64) / (ranks.max(1) as f64) / 1_073_741_824.0;
        let need = shard_gib * (d_n_expert as f64) * (n_stage as f64) * 1.005 + 0.01;
        const K_MIN_DRAFT_SLOTS: u32 = 8;
        let total_draft_exp = d_n_expert * n_stage;
        let partial_vram =
            args.dspark_vram_experts > 0 && args.dspark_vram_experts < total_draft_exp;
        let want = if partial_vram {
            shard_gib * (args.dspark_vram_experts.max(K_MIN_DRAFT_SLOTS) as f64) * 1.005 + 0.01
        } else if args.dspark_ram {
            shard_gib * (K_MIN_DRAFT_SLOTS as f64)
        } else {
            need
        };
        draft_wants_pool = args.dspark_ram || partial_vram;
        let mut dp = match PlacementHandle::new() {
            Ok(p) => Box::new(p),
            Err(e) => {
                aff_ui::log::err(&format!("dspark: draft placement: {e}\n"));
                dense_gpu.kv_autogrow_stop();
                return ExitCode::from(1);
            }
        };
        dp.set_rank_plan(&rank_plan);
        dp.set_route_trace_tag(b'S');
        let d_view = make_reader_view(d_reader);
        let cb = model.dspark_codebook();
        if let Err(e) = unsafe {
            dp.init_with_views(
                &d_view,
                cb.variants,
                cb.k,
                cb.pair,
                &cb.v,
                want,
                n_stage,
                d_n_expert,
                K_SPEC_TOK,
                d_n_used,
            )
        } {
            aff_ui::log::err(&format!("dspark: draft expert placement: {e}\n"));
            dense_gpu.kv_autogrow_stop();
            return ExitCode::from(1);
        }
        let dps = dp.stats();
        if !draft_wants_pool && dps.resident_experts != dps.total_experts {
            aff_ui::log::err(&format!(
                "dspark: only {} of {} draft experts fit in VRAM ({:.1} GiB taken).\n\
                 \x20       Under --dspark-placement vram the draft has no host tier, so a partial\n\
                 \x20       slab is not a slower draft, it is a different one. Free VRAM, lower\n\
                 \x20       --kv-size, or ask for the tier with --dspark-placement ram.\n",
                dps.resident_experts, dps.total_experts, dps.vram_used_gib
            ));
            dense_gpu.kv_autogrow_stop();
            return ExitCode::from(1);
        }
        vram.mark("draft expert slab");
        aff_ui::log::out(&format!(
            "dspark: {}/{} draft experts resident, {:.2} GiB VRAM in {:.1} s\n",
            dps.resident_experts, dps.total_experts, dps.vram_used_gib, dps.load_seconds
        ));
        let mut drctx = Box::new(DispatchCtx {
            placement: &mut *dp as *mut PlacementHandle,
            cfg: model.config() as *const _,
            dense_gpu: &mut *dense_gpu as *mut DenseGpuHandle,
        });
        model.set_draft_ops(DraftOps {
            ctx: (&mut *drctx as *mut DispatchCtx) as *mut c_void,
            ffn_batch: Some(placement_ffn_batch_cb),
            dev_plan: Some(draft_dev_dispatch_cb),
        });
        drctx_box = Some(drctx);
        draft_placement = Some(dp);
    }

    // Declare host_pool before placement so placement always drops (and hipHostUnregisters)
    // before host_pool unmaps on any early exit path.
    let mut host_pool: Option<Box<HostExpertPool>> = None;
    let mut host_pool_view: Option<AffHostPoolView> = None;

    // Target StaticPlacement setup.
    let mut placement = match PlacementHandle::new() {
        Ok(p) => Box::new(p),
        Err(e) => {
            aff_ui::log::err(&format!("fatal: placement: {e}\n"));
            dense_gpu.kv_autogrow_stop();
            return ExitCode::from(1);
        }
    };
    if args.pcfg.strategy != AffPlacementStrategy::Static as u8 {
        placement.reserve_shadow_slots(args.placement_shadow);
    }
    if !args.imatrix_out_path.is_empty() {
        args.gpu_headroom_mib = args.gpu_headroom_mib.max(512.0) + 420.0;
    }
    placement.set_driver_headroom_mib(args.gpu_headroom_mib);
    if args.vram_elastic {
        placement.set_vram_elastic(true, args.vram_segment_mib);
    }

    // Expert profile override (auto-loads --placement-save if present and --expert-profile not set).
    let mut learned_profile: Vec<f32> = Vec::new();
    if args.expert_profile_path.is_empty()
        && !args.placement_save_path.is_empty()
        && Path::new(&args.placement_save_path).exists()
    {
        args.expert_profile_path = args.placement_save_path.clone();
    }
    if !args.expert_profile_path.is_empty() {
        let prof = match load_expert_profile(&args.expert_profile_path) {
            Ok(p) => p,
            Err(e) => {
                aff_ui::log::err(&format!(
                    "fatal: --expert-profile {}: {e}\n",
                    args.expert_profile_path
                ));
                dense_gpu.kv_autogrow_stop();
                return ExitCode::from(1);
            }
        };
        if let Some(rm) = model.reader_mut() {
            if let Err(e) = rm.set_profile_override(&prof) {
                aff_ui::log::err(&format!(
                    "fatal: --expert-profile {}: {e}\n",
                    args.expert_profile_path
                ));
                dense_gpu.kv_autogrow_stop();
                return ExitCode::from(1);
            }
        }
        aff_ui::log::out(&format!(
            "expert profile: {} entries from {}, overriding the container's\n",
            prof.len(),
            args.expert_profile_path
        ));
        learned_profile = prof;
    }

    placement.set_rank_plan(&rank_plan);
    for d in 0..ranks {
        let ext = dense_gpu.moe_ext_arenas(d);
        unsafe {
            placement.set_ext_batch_arenas(
                d,
                ext.bydn_ptr,
                ext.bydn_bytes,
                ext.ba8_ptr,
                ext.ba8_bytes,
            );
            placement.set_ext_ba8_narrow(d, ext.ba8_narrow_ptr, ext.ba8_narrow_bytes);
        }
    }

    let pool_tf_fn = global_api().map(|a| a.placement_pool_tf);
    let fast_startup_env = env_bool_default_on("AFF_FAST_STARTUP");
    let pool_full_env = env_bool_default_on("AFF_POOL_FULL");

    // Fast single-read startup (AFF_FAST_STARTUP=1 + AFF_POOL_FULL=1):
    // prep placement layout metadata, read the immutable HostExpertPool ONCE from .aff,
    // stash its view on placement, and upload VRAM slabs via batched async dual-PCIe SDMA
    // directly from HostExpertPool (eliminating the 43.8 GiB double-read of .aff).
    if fast_startup_env && args.host_pool_mib != 0.0 && pool_tf_fn.is_some() {
        if let Some(reader) = model.reader() {
            let reserve = (args.host_pool_reserve_mib * 1_048_576.0) as u64;
            let need_pool_for_elastic = args.vram_elastic && placement.vram_elastic_enabled();
            if pool_full_env || need_pool_for_elastic {
                // Release Dense/Engram container page cache before estimating RAM headroom.
                let _ = reader.release_cache();
                if let Some(dr) = model.dspark_reader() {
                    let _ = dr.release_cache();
                }
                let avail = memavailable_bytes();
                let ceiling = avail.saturating_sub(reserve);
                let budget = if args.host_pool_mib > 0.0 {
                    (args.host_pool_mib * 1_048_576.0) as u64
                } else {
                    ceiling
                };
                let eff_budget = if reserve != 0 && ceiling != 0 && budget > ceiling {
                    ceiling
                } else {
                    budget
                };
                let tp_devs = ranks.max(1) as u32;
                let layer_descs: Vec<_> = (0..c.n_layer as usize).map(|l| *reader.layer(l)).collect();
                let layer_out_strides =
                    aff_placement::policy::compute_layer_out_strides(&layer_descs, tp_devs);
                let full_need: u64 = layer_out_strides
                    .iter()
                    .map(|&s| (c.n_expert as u64).saturating_mul(s))
                    .sum();
                if eff_budget >= full_need && full_need > 0 {
                    let rv = make_reader_view(reader);
                    let cb = model.codebook();
                    let prep_ok = unsafe {
                        placement
                            .init_with_views(
                                &rv,
                                cb.variants,
                                cb.k,
                                cb.pair,
                                &cb.v,
                                -1.0,
                                c.n_layer,
                                c.n_expert,
                                0,
                                0,
                            )
                            .is_ok()
                    };
                    if prep_ok {
                        dash.stage(
                            Stage::LoadPool,
                            "reading all experts into immutable RAM pool",
                            -1.0,
                        );
                        let mut hp = Box::new(HostExpertPool::new());
                        let stride = placement.pool_out_stride();
                        let plc_tf_addr = placement.as_mut_ptr() as usize;
                        let hp_res = hp.init_with_layer_strides(
                            reader,
                            budget,
                            |_l, _e| true,
                            c.n_layer,
                            c.n_expert,
                            pool_tf_fn.map(|tf| {
                                move |layer: u32, src: &[u8], dst: &mut [u8]| unsafe {
                                    tf(
                                        plc_tf_addr as *mut c_void,
                                        layer,
                                        src.as_ptr(),
                                        dst.as_mut_ptr(),
                                    );
                                }
                            }),
                            Some(&layer_out_strides),
                            stride,
                            0,
                            reserve,
                        );
                        match hp_res {
                            Ok(()) if hp.stats().ssd == 0 => {
                                let hst = hp.stats();
                                let thp_pct = if hst.bytes != 0 {
                                    100.0 * (hst.thp_bytes as f64) / (hst.bytes as f64)
                                } else {
                                    0.0
                                };
                                aff_ui::log::out(&format!(
                                    "host pool (fast-startup): {} experts in {:.1} GiB of RAM in {:.1} s ({:.2} GB/s), {} on the ssd tier, {thp_pct:.0}% on 2 MiB pages\n",
                                    hst.pooled,
                                    (hst.bytes as f64) / 1_073_741_824.0,
                                    hst.load_seconds,
                                    hst.load_gbps,
                                    hst.ssd
                                ));
                                let view = make_host_pool_view(&mut hp);
                                if unsafe { placement.set_host_pool_view(&view) } {
                                    host_pool_view = Some(view);
                                    host_pool = Some(hp);
                                }
                            }
                            Ok(()) => {
                                aff_ui::log::err(&format!(
                                    "host pool (fast-startup): {} experts spilled to ssd; falling back to two-pass startup\n",
                                    hp.stats().ssd
                                ));
                            }
                            Err(e) => {
                                aff_ui::log::err(&format!(
                                    "host pool (fast-startup): pre-load declined ({e}); falling back to two-pass startup\n"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    dash.stage(Stage::LoadExperts, "uploading the hottest experts", -1.0);

    let mut fctx_box: Option<Box<DispatchCtx>> = None;
    let init_res = match model.reader() {
        Some(r) => {
            let rv = make_reader_view(r);
            let cb = model.codebook();
            unsafe {
                placement.init_with_views(
                    &rv,
                    cb.variants,
                    cb.k,
                    cb.pair,
                    &cb.v,
                    args.gpu_budget_mib / 1024.0,
                    c.n_layer,
                    c.n_expert,
                    dense_gpu.batch_cap(),
                    c.n_expert_used,
                )
            }
        }
        None => Err(aff_gpu::GpuError::Api("missing model reader".into())),
    };
    match init_res {
        Ok(()) => {
            let ps = placement.stats();
            let pct = if ps.total_experts != 0 {
                100.0 * (ps.resident_experts as f64) / (ps.total_experts as f64)
            } else {
                0.0
            };
            aff_ui::log::out(&format!(
                "static placement: {}/{} experts resident ({pct:.1}%), {:.1} GiB VRAM in {:.1} s ({:.2} GB/s)\n",
                ps.resident_experts,
                ps.total_experts,
                ps.vram_used_gib,
                ps.load_seconds,
                ps.vram_used_gib * 1.0737 / ps.load_seconds.max(0.001)
            ));
            vram.mark("routed expert slab");
            let mut fctx = Box::new(DispatchCtx {
                placement: &mut *placement as *mut PlacementHandle,
                cfg: model.config() as *const _,
                dense_gpu: &mut *dense_gpu as *mut DenseGpuHandle,
            });
            unsafe {
                model.set_expert_ffn_batch(
                    Some(placement_ffn_batch_cb),
                    (&mut *fctx as *mut DispatchCtx) as *mut c_void,
                );
                model.set_resident_pred(
                    Some(placement_resident_cb),
                    (&mut *placement as *mut PlacementHandle) as *mut c_void,
                );
                model.set_device_dispatch_pred(
                    Some(placement_dev_dispatch_cb),
                    (&mut *placement as *mut PlacementHandle) as *mut c_void,
                );
                model.set_expert_preload_hint(
                    Some(placement_preload_hint_cb),
                    (&mut *fctx as *mut DispatchCtx) as *mut c_void,
                );
            }
            fctx_box = Some(fctx);
            if Model::force_resident_routing() {
                aff_ui::log::out(
                    "AFF_FORCE_RESIDENT: routing restricted to VRAM-resident experts. \
                     THE OUTPUT IS WRONG ON PURPOSE — this measures the all-resident ceiling.\n",
                );
            }
            if !args.imatrix_out_path.is_empty() {
                if let Err(e) = placement.imatrix_init(c.n_embd, c.moe_inter, &args.imatrix_in_path)
                {
                    aff_ui::log::err(&format!("fatal: imatrix_init failed: {e}\n"));
                    dense_gpu.kv_autogrow_stop();
                    return ExitCode::from(1);
                }
                aff_ui::log::out(&format!(
                    "imatrix producer: initialized (hidden={}, inter={}, loaded_chunks={}) -> {}\n",
                    c.n_embd,
                    c.moe_inter,
                    placement.imatrix_loaded_chunks(),
                    args.imatrix_out_path
                ));
            }
        }
        Err(e) => {
            aff_ui::log::out(&format!("static placement: disabled ({e})\n"));
        }
    }

    if args.no_routed {
        aff_ui::log::out(
            "--no-routed-experts: the routed experts are zeroed. THE OUTPUT IS NOT THE \
             MODEL'S — this isolates the dense path.\n",
        );
    }
    if args.max_layers != 0 {
        aff_ui::log::out(&format!(
            "--max-layers {}: the network is truncated. THE OUTPUT IS NOT THE MODEL'S.\n",
            args.max_layers
        ));
    }

    // Release container page cache before host pool hipHostRegister and placement_engine_init.
    if host_pool.is_none() {
        let f0 = meminfo_gib("MemFree:");
        let c0 = meminfo_gib("Cached:");
        let mut asked = model.reader().map_or(0, |r| r.release_cache());
        if let Some(dr) = model.dspark_reader() {
            asked += dr.release_cache();
        }
        let f1 = meminfo_gib("MemFree:");
        let c1 = meminfo_gib("Cached:");
        if asked != 0 {
            aff_ui::log::err(&format!(
                "page cache: released {:.1} GiB of container mapping — free {f0:.1} -> {f1:.1} GiB, \
                 cached {c0:.1} -> {c1:.1} GiB\n",
                (asked as f64) / 1_073_741_824.0
            ));
        }
    }

    // Draft host tier (before target host pool).
    let mut draft_pool: Option<Box<HostExpertPool>> = None;
    if draft_wants_pool {
        if let (Some(dp), Some(dr)) = (draft_placement.as_mut(), model.dspark_reader()) {
            if dp.enabled() {
                let d_n_expert = if c.dspark_n_expert != 0 {
                    c.dspark_n_expert
                } else {
                    c.n_expert
                };
                let d_n_used = if c.dspark_n_expert_used != 0 {
                    c.dspark_n_expert_used
                } else {
                    c.n_expert_used
                };
                let dps = dp.stats();
                let missing = dps.total_experts.saturating_sub(dps.resident_experts);
                let ring = (c.dspark_block as u64) * (d_n_used as u64);
                let stride = dp.pool_out_stride();
                let d_tp = dp.devices().len() as u32;
                let dr_layers: Vec<_> = (0..dr.layer_count() as usize).map(|l| *dr.layer(l)).collect();
                let d_layer_strides = aff_placement::policy::compute_layer_out_strides(&dr_layers, d_tp);
                let mut dpool = Box::new(HostExpertPool::new());
                let dp_tf_addr = dp.as_mut_ptr() as usize;
                let dp_ro_addr = dp.as_ptr() as usize;
                let init_res = dpool.init_with_layer_strides(
                    dr,
                    (missing + ring) * stride,
                    |l, e| !unsafe { (&*(dp_ro_addr as *const PlacementHandle)).resident(l, e) },
                    n_stage,
                    d_n_expert,
                    pool_tf_fn.map(|tf| {
                        move |layer: u32, src: &[u8], dst: &mut [u8]| unsafe {
                            tf(
                                dp_tf_addr as *mut c_void,
                                layer,
                                src.as_ptr(),
                                dst.as_mut_ptr(),
                            );
                        }
                    }),
                    Some(&d_layer_strides),
                    stride,
                    ring,
                    (args.host_pool_reserve_mib * 1_048_576.0) as u64,
                );
                let dpool_view = make_host_pool_view(&mut dpool);
                match init_res {
                    Ok(()) if unsafe { dp.set_host_pool_view(&dpool_view) } => {
                        let st = dpool.stats();
                        aff_ui::log::out(&format!(
                            "dspark: {} draft experts streamed from {:.2} GiB of RAM ({} on the ssd tier)\n",
                            st.pooled,
                            (st.bytes as f64) / 1_073_741_824.0,
                            st.ssd
                        ));
                        if st.ssd != 0 {
                            aff_ui::log::err(&format!(
                                "dspark: {} draft experts reached neither VRAM nor RAM. Free host memory,\n\
                                 \x20       or run --dspark-placement vram.\n",
                                st.ssd
                            ));
                            dense_gpu.kv_autogrow_stop();
                            return ExitCode::from(1);
                        }
                        draft_pool = Some(dpool);
                    }
                    Ok(()) => {
                        aff_ui::log::err(
                            "dspark: draft host tier: hipHostRegister declined the pool\n",
                        );
                        dense_gpu.kv_autogrow_stop();
                        return ExitCode::from(1);
                    }
                    Err(e) => {
                        aff_ui::log::err(&format!("dspark: draft host tier: {e}\n"));
                        dense_gpu.kv_autogrow_stop();
                        return ExitCode::from(1);
                    }
                }
            }
        }
    }

    // Target host expert pool (if not already preloaded via AFF_FAST_STARTUP=1).
    if placement.enabled() && host_pool.is_some() {
        if let Some(ref view) = host_pool_view {
            unsafe {
                placement.set_host_pool_view(view);
            }
        }
    } else if placement.enabled() && args.host_pool_mib != 0.0 {
        if let Some(reader) = model.reader() {
            let mut hp = Box::new(HostExpertPool::new());
            let reserve = (args.host_pool_reserve_mib * 1_048_576.0) as u64;
            let avail = memavailable_bytes();
            let ceiling = avail.saturating_sub(reserve);
            let budget = if args.host_pool_mib > 0.0 {
                (args.host_pool_mib * 1_048_576.0) as u64
            } else {
                ceiling
            };
            let tp_devs = placement.devices().len() as u32;
            let layer_descs: Vec<_> = (0..c.n_layer as usize).map(|l| *reader.layer(l)).collect();
            let layer_out_strides =
                aff_placement::policy::compute_layer_out_strides(&layer_descs, tp_devs);
            let full_need: u64 = layer_out_strides
                .iter()
                .map(|&s| (c.n_expert as u64).saturating_mul(s))
                .sum();
            let eff_budget = if reserve != 0 && ceiling != 0 && budget > ceiling {
                ceiling
            } else {
                budget
            };
            let need_pool_for_elastic = args.vram_elastic && placement.vram_elastic_enabled();
            let ps = placement.stats();
            let want_full = (pool_full_env || need_pool_for_elastic)
                && (need_pool_for_elastic || ps.resident_experts < ps.total_experts)
                && eff_budget >= full_need;
            if pool_full_env && ps.resident_experts < ps.total_experts && !want_full {
                aff_ui::log::err(&format!(
                    "host pool: AFF_POOL_FULL=1 fell back to partial pool (eff_budget {:.1} GiB < full_need {:.1} GiB)\n",
                    (eff_budget as f64) / 1_073_741_824.0,
                    (full_need as f64) / 1_073_741_824.0
                ));
            }
            dash.stage(
                Stage::LoadPool,
                if want_full {
                    "reading all experts into immutable RAM pool"
                } else {
                    "reading the non-resident experts into RAM"
                },
                -1.0,
            );
            let n_stage_pool = if want_full { 0 } else { c.n_expert as u64 };
            let stride = placement.pool_out_stride();
            let plc_tf_addr = placement.as_mut_ptr() as usize;
            let plc_ro_addr = placement.as_ptr() as usize;
            let hp_res = hp.init_with_layer_strides(
                reader,
                budget,
                |l, e| {
                    want_full
                        || !unsafe { (&*(plc_ro_addr as *const PlacementHandle)).resident(l, e) }
                },
                c.n_layer,
                c.n_expert,
                pool_tf_fn.map(|tf| {
                    move |layer: u32, src: &[u8], dst: &mut [u8]| unsafe {
                        tf(
                            plc_tf_addr as *mut c_void,
                            layer,
                            src.as_ptr(),
                            dst.as_mut_ptr(),
                        );
                    }
                }),
                Some(&layer_out_strides),
                stride,
                n_stage_pool,
                reserve,
            );
            match hp_res {
                Ok(()) => {
                    let hst = hp.stats();
                    let thp_pct = if hst.bytes != 0 {
                        100.0 * (hst.thp_bytes as f64) / (hst.bytes as f64)
                    } else {
                        0.0
                    };
                    aff_ui::log::out(&format!(
                        "host pool: {} experts in {:.1} GiB of RAM in {:.1} s ({:.2} GB/s), {} on the ssd tier, {thp_pct:.0}% on 2 MiB pages\n",
                        hst.pooled,
                        (hst.bytes as f64) / 1_073_741_824.0,
                        hst.load_seconds,
                        hst.load_gbps,
                        hst.ssd
                    ));
                    let view = make_host_pool_view(&mut hp);
                    unsafe {
                        placement.set_host_pool_view(&view);
                    }
                    host_pool_view = Some(view);
                    host_pool = Some(hp);
                }
                Err(e) => {
                    aff_ui::log::out(&format!(
                        "host pool: disabled ({e}) — the cpu fallback reads the mapping\n"
                    ));
                }
            }
        }
    }

    // Placement engine init (auto-fallback to static when all resident and no host pool).
    let hp_enabled = host_pool.as_ref().is_some_and(|h| h.enabled());
    if args.pcfg.strategy != AffPlacementStrategy::Static as u8
        && placement.stats().resident_experts >= placement.stats().total_experts
        && !hp_enabled
    {
        aff_ui::log::out(&format!(
            "placement engine: all {} experts resident in VRAM and host pool is disabled; \
             falling back to static placement\n",
            placement.stats().resident_experts
        ));
        args.pcfg.strategy = AffPlacementStrategy::Static as u8;
    }
    {
        if let Err(e) = unsafe { placement.engine_init_view(host_pool_view.as_ref(), &args.pcfg) } {
            aff_ui::log::err(&format!("placement engine: {e}\n"));
            dense_gpu.kv_autogrow_stop();
            return ExitCode::from(1);
        }
        if !learned_profile.is_empty() {
            placement.seed_heat(&learned_profile);
            aff_ui::log::out(&format!(
                "placement engine: seeded from a learned heat plane ({} entries)\n",
                learned_profile.len()
            ));
        }
        if placement.enabled() {
            let mut cstreams = Vec::with_capacity(ranks);
            for d in 0..ranks {
                cstreams.push(dense_gpu.stream(d));
            }
            unsafe {
                placement.set_compute_streams(&cstreams);
            }
            for d in 0..ranks {
                let dg_ranges = dense_gpu.vram_loan_ranges(d);
                placement.set_vram_loan_ranges(d, &dg_ranges);
            }
            unsafe {
                dense_gpu.set_prefill_reclaim_cb(
                    Some(placement_reclaim_pre_cb),
                    Some(placement_reclaim_post_cb),
                    (&mut *placement as *mut PlacementHandle) as *mut c_void,
                );
                dense_gpu.set_prefill_reclaim_range_cb(
                    Some(placement_reclaim_range_cb),
                    (&mut *placement as *mut PlacementHandle) as *mut c_void,
                );
            }
        }
    }
    // Deferred NUMA-1 background Engram warming runs after NUMA-0 host_pool allocation settles.
    model.start_engram_warm_numa1();

    vram.mark("placement engine (shadow slots)");
    vram.report();
    let pool_gib = host_pool
        .as_ref()
        .map_or(0.0, |h| (h.stats().bytes as f64) / 1_073_741_824.0);
    let rss = peak_rss_gib();
    aff_ui::log::out(&format!(
        "host RAM: {pool_gib:.2} GiB expert pool + {:.2} GiB everything else (peak so far {rss:.2} GiB)\n",
        (rss - pool_gib).max(0.0)
    ));

    // Route trace output.
    if !args.route_trace_path.is_empty() {
        let ok = route_trace_open(
            &args.route_trace_path,
            placement.n_layer(),
            placement.n_expert(),
            c.n_expert_used,
        )
        .unwrap_or(false);
        if !ok {
            aff_ui::log::err(&format!(
                "route trace: cannot open {}\n",
                args.route_trace_path
            ));
            dense_gpu.kv_autogrow_stop();
            return ExitCode::from(1);
        }
        let mut res = Vec::new();
        for l in 0..placement.n_layer() {
            res.clear();
            for e in 0..placement.n_expert() {
                if placement.resident(l, e) {
                    res.push(e);
                }
            }
            route_trace_resident(l, &res);
        }
        aff_ui::log::out(&format!(
            "route trace: {} ({} layers, {} experts, top-{})\n",
            args.route_trace_path,
            placement.n_layer(),
            placement.n_expert(),
            c.n_expert_used
        ));
    }

    // GPU keepalive heartbeat.
    let mut keepalive = GpuKeepalive::new();
    let plc_devs = placement.devices();
    if placement.enabled() && args.keepalive_us > 0.0 && !plc_devs.is_empty() {
        if let Err(e) = keepalive.start(&plc_devs, args.keepalive_us) {
            aff_ui::log::err(&format!("warning: keepalive: {e}\n"));
        } else {
            aff_ui::log::out(&format!(
                "keepalive: {} card(s), {:.0} us heartbeat\n",
                plc_devs.len(),
                args.keepalive_us
            ));
        }
    }

    // Wrap everything into `Arc<EngineRuntime>` so drop order is strictly preserved across all modes.
    let rt = Arc::new(EngineRuntime {
        keepalive,
        prefix_cache: Mutex::new(prefix_cache),
        pcache_regions,
        draft_placement,
        placement: UnsafeCell::new(placement),
        draft_pool,
        host_pool,
        _fctx: fctx_box,
        _drctx: drctx_box,
        model,
        dense_gpu: UnsafeCell::new(dense_gpu),
        tok,
        vit,
        args,
        engine_mu: Mutex::new(()),
        ema_buckets: new_spec_ema_buckets(),
        suffix_pool: SuffixSessionPool::new(),
        run_view: Mutex::new(RunView::default()),
        plane_snap_cache: Mutex::new(None),
        serve_addr: Mutex::new(String::new()),
        placement_saved_at: Mutex::new(None),
        profile_deltas: Mutex::new(ProfileDeltas::default()),
        wv_base: Mutex::new(Vec::new()),
        think_marker_ids,
        think_close_ids,
        think_nl_ids,
        dry_exempt_ids,
        dry_exempt_lut,
        kv_autogrow_started: AtomicBool::new(kv_autogrow_started),
    });

    if sam_progression_enabled() {
        if let Some(ref tok) = rt.tok {
            let dv = DigitVocabTable::from_vocab(
                tok.vocab_size(),
                |id| tok.decode_one(id),
                |s| tok.encode(s, false),
            );
            rt.suffix_pool.set_digit_vocab(Arc::new(dv));
        }
    }

    rt.publish_run(0, 0, 0, 0, 0.0, 0.0, 0.0);
    dash.stage(Stage::Ready, "loaded", -1.0);
    env_cache_freeze(true);

    // ---- Offline mode 1: --dump-logits / --tokens ----
    if rt.args.dump_topk > 0 {
        let ids = parse_u32_csv(&rt.args.token_list);
        let mut st = SeqState::default();
        rt.model.init_state(&mut st, (ids.len() as u64) + 8);
        let mut logits = Vec::new();
        rt.kv_reserve_for((ids.len() as u64) + 8);
        let ok = rt.model.forward_prefill_simple(
            &ids,
            &mut st,
            Some(&mut logits),
            !rt.args.no_routed,
            None,
            None,
        );
        if !ok {
            for &id in &ids {
                rt.model
                    .forward_token_simple(id, &mut st, &mut logits, !rt.args.no_routed);
            }
        }
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        let topk = (rt.args.dump_topk as usize).min(order.len());
        if topk > 0 {
            order.select_nth_unstable_by(topk - 1, |&x, &y| {
                logits[y as usize]
                    .partial_cmp(&logits[x as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            order[..topk].sort_by(|&x, &y| {
                logits[y as usize]
                    .partial_cmp(&logits[x as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let mut sum = 0.0f64;
        let mut amax = 0.0f64;
        for &v in &logits {
            sum += v as f64;
            amax = amax.max((v as f64).abs());
        }
        let tl_trunc = if rt.args.token_list.len() > 40 {
            format!("{}...", &rt.args.token_list[..40])
        } else {
            rt.args.token_list.clone()
        };
        aff_ui::log::out(&format!(
            "engine layers={} tokens={} ({tl_trunc}) routed={} topk={}\n",
            c.n_layer,
            ids.len(),
            if rt.args.no_routed { 0 } else { 1 },
            c.index_topk
        ));
        for &idx in order.iter().take(topk) {
            aff_ui::log::out(&format!("{idx:6} {:.6}\n", logits[idx as usize]));
        }
        aff_ui::log::out(&format!("checksum {sum:.6} {amax:.6}\n"));
        if !rt.args.logits_out.is_empty() {
            if let Ok(mut f) = File::create(&rt.args.logits_out) {
                let bytes = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4)
                };
                let _ = f.write_all(bytes);
            }
        }
        return ExitCode::SUCCESS;
    }

    // ---- Offline mode 2: --kl-eval ----
    if rt.args.kl_eval_mode {
        if rt.args.kl_corpus_path.is_empty() || rt.args.kl_out_bin.is_empty() {
            aff_ui::log::err("fatal: --kl-eval requires <corpus_txt> and <out_bin>\n");
            return ExitCode::from(1);
        }
        let text = match std::fs::read_to_string(&rt.args.kl_corpus_path) {
            Ok(t) => t,
            Err(_) => {
                aff_ui::log::err(&format!(
                    "fatal: cannot open corpus file {}\n",
                    rt.args.kl_corpus_path
                ));
                return ExitCode::from(1);
            }
        };
        let ids = rt
            .tok
            .as_ref()
            .map_or_else(Vec::new, |t| t.encode(&text, true));
        aff_ui::log::out(&format!(
            "kl-eval: tokenized {} tokens from {}\n",
            ids.len(),
            rt.args.kl_corpus_path
        ));
        if ids.len() < 8184 {
            aff_ui::log::err(&format!(
                "fatal: corpus produced {} tokens, need >= 8184\n",
                ids.len()
            ));
            return ExitCode::from(1);
        }
        let eval_len = 8184usize;
        rt.kv_reserve_for((eval_len as u64) + 64);
        if !rt
            .model
            .forward_kl_eval(&ids[..eval_len], &rt.args.kl_out_bin, 64)
        {
            aff_ui::log::err("fatal: forward_kl_eval failed\n");
            return ExitCode::from(1);
        }
        return ExitCode::SUCCESS;
    }

    // ---- Offline mode 3: --calibrate-tokens (imatrix producer) ----
    if !rt.args.calibrate_tokens_path.is_empty() {
        let mut cf = match File::open(&rt.args.calibrate_tokens_path) {
            Ok(f) => f,
            Err(_) => {
                aff_ui::log::err(&format!(
                    "fatal: cannot open --calibrate-tokens {}\n",
                    rt.args.calibrate_tokens_path
                ));
                return ExitCode::from(1);
            }
        };
        let fbytes = cf.metadata().map_or(0, |m| m.len());
        let total_toks = fbytes / 4;
        let csz = rt.args.calibrate_chunk_size;
        let mut total_chunks = if csz != 0 {
            total_toks / (csz as u64)
        } else {
            0
        };
        if rt.args.calibrate_max_chunks > 0 && total_chunks > (rt.args.calibrate_max_chunks as u64) {
            total_chunks = rt.args.calibrate_max_chunks as u64;
        }
        let start_chunk = rt.placement_ref().imatrix_loaded_chunks();
        if start_chunk > 0 && (start_chunk as u64) < total_chunks {
            let off = (start_chunk as u64) * (csz as u64) * 4;
            let _ = cf.seek(SeekFrom::Start(off));
            aff_ui::log::out(&format!(
                "calibrate: resuming at chunk {start_chunk}/{total_chunks}\n"
            ));
        }
        let mut raw_buf = vec![0u8; (csz as usize) * 4];
        let mut chunk = vec![0u32; csz as usize];
        let mut logits = Vec::new();
        let t0 = Instant::now();
        let mut toks_done = 0u64;
        rt.kv_reserve_for((csz as u64) + 16);
        for ci in start_chunk..(total_chunks as u32) {
            if cf.read_exact(&mut raw_buf).is_err() {
                break;
            }
            for (dst, src) in chunk.iter_mut().zip(raw_buf.chunks_exact(4)) {
                *dst = u32::from_le_bytes(src.try_into().unwrap());
            }
            let mut st = SeqState::default();
            rt.model.init_state(&mut st, (csz as u64) + 16);
            if !rt
                .model
                .forward_prefill_simple(&chunk, &mut st, Some(&mut logits), true, None, None)
            {
                aff_ui::log::err(&format!(
                    "fatal: forward_prefill failed at calibration chunk {ci}\n"
                ));
                return ExitCode::from(1);
            }
            // SAFETY: single-threaded offline calibration mode.
            unsafe {
                rt.placement_mut().imatrix_flush_chunk();
            }
            toks_done += csz as u64;
            let done_chunks = ci + 1;
            let el = t0.elapsed().as_secs_f64();
            if done_chunks % 5 == 0 || (done_chunks as u64) == total_chunks {
                aff_ui::log::err(&format!(
                    "calibrate: chunk {done_chunks}/{total_chunks} ({} tok, {:.1} tok/s, {el:.1} s elapsed)\n",
                    (done_chunks as u64) * (csz as u64),
                    (toks_done as f64) / el.max(1e-6)
                ));
            }
            if !rt.args.imatrix_out_path.is_empty()
                && rt.args.imatrix_save_chunks > 0
                && (done_chunks % rt.args.imatrix_save_chunks == 0
                    || (done_chunks as u64) == total_chunks)
            {
                if let Err(e) = rt.placement_ref().imatrix_save_gguf(
                    &rt.args.imatrix_out_path,
                    &rt.args.calibrate_tokens_path,
                    done_chunks,
                    csz,
                ) {
                    aff_ui::log::err(&format!("calibrate: save failed: {e}\n"));
                    return ExitCode::from(1);
                }
                aff_ui::log::err(&format!(
                    "calibrate: saved {} ({done_chunks} chunks, {} tokens)\n",
                    rt.args.imatrix_out_path,
                    (done_chunks as u64) * (csz as u64)
                ));
            }
        }
        rt.persist_placement();
        return ExitCode::SUCCESS;
    }

    // ---- One-shot mode (-p / --prompt-file) ----
    if rt.args.one_shot {
        let ids = if let Some(ref t) = rt.tok {
            if t.vocab_size() > 0 {
                t.encode(&rt.args.prompt, true)
            } else {
                vec![1]
            }
        } else {
            vec![1]
        };
        let force_ids = parse_u32_csv(&rt.args.force_list);
        if !force_ids.is_empty() {
            aff_ui::log::out(&format!(
                "forcing {} token ids (decode is teacher-forced; tok/s compares BUILDS)\n",
                force_ids.len()
            ));
        }
        let mut st = SeqState::default();
        rt.model.init_state(
            &mut st,
            (ids.len() as u64) + (rt.args.n_predict.max(0) as u64) + 8,
        );
        let mut hist = ids.clone();

        let b_sz = if rt.args.dspark_on { c.dspark_block } else { 0 };
        let draft_on = rt.args.dspark_on && c.dspark_block > 0;
        let spec = c.dspark_block > 0;
        if draft_on && !force_ids.is_empty() {
            aff_ui::log::err(
                "--force-tokens needs --dspark off: with a draft running, the block's KV \
                 is computed from the ids\n       the draft proposed, and overriding the committed token leaves the cache \
                 holding a continuation\n       the model never produced. At width 1 nothing is proposed and the stream \
                 is simply forced.\n",
            );
            return ExitCode::from(1);
        }

        let mut blk = BlockOut::default();
        blk.per_position_head = false;
        blk.tap_keep = c.sliding;

        let t0 = Instant::now();
        let sc_opt = if rt.args.sampling_set {
            Some(&rt.args.sample_cfg)
        } else {
            None
        };
        let sfx_handle = if spec && force_ids.is_empty() && rt.args.prefill_reps <= 1 {
            launch_suffix_acquire(&rt.suffix_pool, &ids, sc_opt)
        } else {
            None
        };
        rt.kv_reserve_for((st.pos as u64) + (ids.len() as u64) + 2);
        rt.watch_prefill(true);
        if ids.len() > 1 {
            let ok = rt.model.forward_prefill_simple(
                &ids[..ids.len() - 1],
                &mut st,
                None,
                !rt.args.no_routed,
                if spec { Some(&mut blk) } else { None },
                None,
            );
            if !ok {
                rt.watch_prefill(false);
                if spec {
                    aff_ui::log::err("fatal: speculation needs the batched prefill and it refused\n");
                    return ExitCode::from(1);
                }
                let mut dummy_logits = Vec::new();
                for &id in &ids[..ids.len() - 1] {
                    rt.model.forward_token_simple(
                        id,
                        &mut st,
                        &mut dummy_logits,
                        !rt.args.no_routed,
                    );
                }
            }
        }
        rt.watch_prefill(false);
        let t1 = Instant::now();
        let pre_s = t1.duration_since(t0).as_secs_f64();
        let pre_rate = if pre_s > 0.0 && ids.len() > 1 {
            ((ids.len() - 1) as f64) / pre_s
        } else {
            0.0
        };

        if block_timed() {
            rt.dump_profile("prefill");
        }
        rt.model.reset_profile();

        // --prefill-reps benchmark loop.
        if rt.args.prefill_reps > 1 && ids.len() > 1 {
            let mut sets = vec![ids.clone()];
            if !rt.args.prefill_alt.is_empty() {
                let txt = match std::fs::read_to_string(&rt.args.prefill_alt) {
                    Ok(t) => t,
                    Err(_) => {
                        aff_ui::log::err(&format!(
                            "fatal: --prefill-alt {}: cannot open\n",
                            rt.args.prefill_alt
                        ));
                        return ExitCode::from(1);
                    }
                };
                let alt = if let Some(ref t) = rt.tok {
                    if t.vocab_size() > 0 {
                        t.encode(&txt, true)
                    } else {
                        vec![1]
                    }
                } else {
                    vec![1]
                };
                if alt.len() < 2 {
                    aff_ui::log::err(&format!(
                        "fatal: --prefill-alt tokenised to {} ids\n",
                        alt.len()
                    ));
                    return ExitCode::from(1);
                }
                sets.push(alt);
                aff_ui::log::out(&format!(
                    "\nrotating {} prompts ({} and {} ids)\n",
                    sets.len(),
                    sets[0].len(),
                    sets[1].len()
                ));
            }
            aff_ui::log::out(&format!(
                "\nprefill x{} (the run above was the warm-up and is not counted)\n",
                rt.args.prefill_reps
            ));
            aff_ui::log::out(&format!(
                "  {:<4} {:>4} {:>10} {:>10} {:>12}\n",
                "rep", "set", "ms", "tok/s", "logits-sum"
            ));
            let mut rate_all = Vec::with_capacity(rt.args.prefill_reps as usize);
            let mut logits = Vec::new();
            let cap = sets.iter().map(|s| s.len()).max().unwrap_or(0);
            for r in 0..rt.args.prefill_reps {
                let cur = &sets[(r as usize) % sets.len()];
                if r + 1 == rt.args.prefill_reps {
                    rt.model.reset_profile();
                }
                rt.model.init_state(
                    &mut st,
                    (cap as u64) + (rt.args.n_predict.max(0) as u64) + 8,
                );
                let a0 = Instant::now();
                rt.kv_reserve_for((st.pos as u64) + (cur.len() as u64) + 2);
                rt.watch_prefill(true);
                let ok = rt.model.forward_prefill_simple(
                    &cur[..cur.len() - 1],
                    &mut st,
                    Some(&mut logits),
                    !rt.args.no_routed,
                    if spec { Some(&mut blk) } else { None },
                    None,
                );
                rt.watch_prefill(false);
                let a1 = Instant::now();
                if !ok {
                    aff_ui::log::err(&format!("fatal: prefill rep {r} refused\n"));
                    return ExitCode::from(1);
                }
                let ms = a1.duration_since(a0).as_secs_f64() * 1e3;
                let rate = ((cur.len() - 1) as f64) * 1e3 / ms;
                rate_all.push(rate);
                let s: f64 = logits.iter().map(|&v| v as f64).sum();
                aff_ui::log::out(&format!(
                    "  {r:<4} {:>4} {ms:10.1} {rate:10.1} {s:12.4}\n",
                    (r as usize) % sets.len()
                ));
            }
            rate_all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = rate_all[rate_all.len() / 2];
            let lo = *rate_all.first().unwrap_or(&0.0);
            let hi = *rate_all.last().unwrap_or(&0.0);
            aff_ui::log::out(&format!(
                "  median {med:.1} tok/s   spread {:.1}% ({lo:.1} to {hi:.1})\n",
                if med > 0.0 {
                    100.0 * (hi - lo) / med
                } else {
                    0.0
                }
            ));
            if block_timed() {
                rt.dump_profile("prefill (converged, last rep)");
            }
            rt.placement_ref().engine_report();
            rt.persist_placement();
            return ExitCode::SUCCESS;
        }

        let next = ids.last().copied().unwrap_or(1);
        if rt.args.echo_prompt {
            aff_ui::log::tok(&format!("\n{}", rt.args.prompt));
        }
        if !spec {
            aff_ui::log::fatal(
                "error: this container declares dspark_block = 0, and there is no single-token\n\
                 \x20      decode path to fall back to — the dense FP8 shards are preshuffled for\n\
                 \x20      the W8A8 GEMM, which the fused one-token matvec cannot read.\n",
            );
            return ExitCode::from(2);
        }
        dash.stage(Stage::Decode, "", -1.0);
        *rt.run_view.lock() = RunView {
            prompt_tokens: ids.len().saturating_sub(1) as u64,
            target: rt.args.n_predict.max(0) as u64,
            base_hist: hist.len(),
            prefill_rate: pre_rate,
            t0: t1,
        };
        let generated = spec_decode(
            &rt.model,
            rt.as_ref(),
            &rt.ema_buckets,
            &rt.suffix_pool,
            rt.args.dspark_on,
            rt.args.no_routed,
            0,
            &mut st,
            &blk,
            next,
            &mut hist,
            rt.args.n_predict.max(0) as u32,
            rt.args.ignore_eos,
            |id| {
                if let Some(ref t) = rt.tok {
                    if t.vocab_size() > 0 {
                        aff_ui::log::tok(&String::from_utf8_lossy(t.decode_one(id)));
                        return true;
                    }
                }
                aff_ui::log::tok(&format!("{id} "));
                true
            },
            sc_opt,
            if force_ids.is_empty() {
                None
            } else {
                Some(&force_ids)
            },
            None,
            None::<fn() -> bool>,
            None::<fn(u32)>,
            None,
            sfx_handle,
        ) as i32;
        dash.stage(Stage::Done, "", -1.0);
        dash.stop();
        let t2 = Instant::now();
        let gen = t2.duration_since(t1).as_secs_f64();

        let gen_ids: Vec<String> = hist[ids.len()..].iter().map(|id| id.to_string()).collect();
        aff_ui::log::err(&format!("\ngenerated ids: {}\n", gen_ids.join(",")));
        if block_timed() {
            rt.dump_profile("decode per-token");
        }
        if draft_on {
            let p = rt.model.profile();
            aff_ui::log::out(&format!(
                "\n\ndspark: {} blocks, {} drafted, {} accepted ({:.1}%, {:.2} of {b_sz} a block), {:.2} tokens a block\n",
                p.blocks,
                p.drafted,
                p.accepted,
                if p.drafted != 0 {
                    100.0 * (p.accepted as f64) / (p.drafted as f64)
                } else {
                    0.0
                },
                if p.blocks != 0 {
                    (p.accepted as f64) / (p.blocks as f64)
                } else {
                    0.0
                },
                if p.blocks != 0 {
                    ((p.accepted + p.blocks) as f64) / (p.blocks as f64)
                } else {
                    0.0
                }
            ));
            let mut max_pos = (b_sz as usize).min(K_SPEC_TOK as usize);
            for j in max_pos..(K_SPEC_TOK as usize) {
                if p.pos_n[j] != 0 {
                    max_pos = j + 1;
                }
            }
            let mut mline = String::from("        marginal hit by position:");
            for j in 0..max_pos {
                let pct = if p.pos_n[j] != 0 {
                    100.0 * (p.pos_hit[j] as f64) / (p.pos_n[j] as f64)
                } else {
                    0.0
                };
                mline.push_str(&format!(" {j}:{pct:.0}%"));
            }
            mline.push('\n');
            aff_ui::log::out(&mline);
        }
        rt.placement_ref().engine_report();
        if let Some(ref dp) = rt.draft_placement {
            if dp.enabled() {
                dp.engine_report();
            }
        }
        if ranks > 1 {
            let xr = xrank_compared();
            if xr != 0 {
                aff_ui::log::err(&format!(
                    "cross-rank: {xr} replicated-activation samples compared, all equal\n"
                ));
            } else {
                aff_ui::log::err(
                    "cross-rank: NOT CHECKED — this run was shorter than the sampling interval, \
                     so the two cards were never compared.\n",
                );
            }
        }
        let pre_n = ids.len().saturating_sub(1);
        aff_ui::log::out(&format!(
            "\n\nprefill {pre_n} tok in {pre_s:.2}s ({:.1} tok/s), decode {generated} tok in {gen:.2}s ({:.2} tok/s){}\n",
            if pre_s > 0.0 { (pre_n as f64) / pre_s } else { 0.0 },
            if gen > 0.0 { (generated as f64) / gen } else { 0.0 },
            if generated < rt.args.n_predict {
                "  [stopped at EOS]"
            } else {
                ""
            }
        ));
        let hwm = peak_rss_gib();
        if hwm > 0.0 {
            let pg = rt
                .host_pool
                .as_ref()
                .map_or(0.0, |h| (h.stats().bytes as f64) / 1_073_741_824.0);
            aff_ui::log::out(&format!(
                "peak host RSS {hwm:.1} GiB, of which {pg:.1} GiB is the expert pool\n"
            ));
        }
        rt.persist_placement();
        return ExitCode::SUCCESS;
    }

    // ---- HTTP/SSE Server mode ----
    let rc = run_server(rt);
    ExitCode::from(rc as u8)
}
