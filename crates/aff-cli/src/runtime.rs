//! Shared GPU/Model runtime state, C-ABI trampolines, `SpecDecodeHost`, and telemetry helpers.

use crate::cli::{peak_rss_gib, CliArgs};
use aff_core::{ModelConfig, K_SPEC_TOK};
use aff_draft::SuffixSessionPool;
use aff_engine::{phase_rows, Model, SpecDecodeHost, SpecEmaBuckets};
use aff_gpu::{
    block_site_count, block_site_read, block_timed, drain_count, drain_max_at, drain_max_ns,
    drain_reset_peaks, drain_slow, pin_host, unpin_host, AffHostPoolView, AffKvPart,
    AffReaderView, DenseGpuHandle, GpuKeepalive, PlacementHandle, PlaneSnapshot,
};
use aff_format::AffReader;
use aff_pcache::{KvRegion, PrefixCache};
use aff_placement::HostExpertPool;
use aff_tokenizer::Tokenizer;
use aff_ui::{Dashboard, PhaseRow, Stage, K_MAX_SPEC_POS};
use aff_vision::ViT;
use parking_lot::Mutex;
use std::borrow::Cow;
use std::cell::UnsafeCell;
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Context passed into `Model` C-ABI callbacks (`ffn_batch`, `preload_hint`, `dev_plan`).
pub struct DispatchCtx {
    pub placement: *mut PlacementHandle,
    pub cfg: *const ModelConfig,
    pub dense_gpu: *mut DenseGpuHandle,
}

unsafe impl Send for DispatchCtx {}
unsafe impl Sync for DispatchCtx {}

/// Live telemetry view updated by one-shot and server decode loops.
pub struct RunView {
    pub prompt_tokens: u64,
    pub target: u64,
    pub base_hist: usize,
    pub prefill_rate: f64,
    pub t0: Instant,
}

impl Default for RunView {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            target: 0,
            base_hist: 0,
            prefill_rate: 0.0,
            t0: Instant::now(),
        }
    }
}

/// Bridge C++ `aff::ui::{out,err,fatal}` directly into Rust `aff_ui::log` so `libaff_gpu.a`
/// diagnostics render cleanly inside the Rust TUI dashboard pane.
pub unsafe extern "C" fn cpp_ui_sink_cb(level: u8, text: *const c_char, len: usize) {
    if text.is_null() || len == 0 {
        return;
    }
    let slice = std::slice::from_raw_parts(text as *const u8, len);
    let s = String::from_utf8_lossy(slice);
    match level {
        0 => aff_ui::log::out(&s),
        1 => aff_ui::log::err(&s),
        _ => aff_ui::log::fatal(&s),
    }
}

pub unsafe extern "C" fn cpp_ui_teardown_cb() {
    Dashboard::global().stop();
}

// ---- PrefixCache KvIo C-ABI trampolines over `DenseGpuHandle` ----

pub unsafe extern "C" fn pc_save_cb(
    ctx: *mut c_void,
    part: u8,
    layer: u32,
    rank: u32,
    row0: u64,
    nrows: u64,
    dst: *mut c_void,
) -> bool {
    let g = &*(ctx as *const DenseGpuHandle);
    let Some(p) = kv_part_from_u8(part) else {
        return false;
    };
    g.kv_part_save(p, layer, rank, row0, nrows, dst)
}

pub unsafe extern "C" fn pc_load_cb(
    ctx: *mut c_void,
    part: u8,
    layer: u32,
    rank: u32,
    row0: u64,
    nrows: u64,
    src: *const c_void,
) -> bool {
    let g = &mut *(ctx as *mut DenseGpuHandle);
    let Some(p) = kv_part_from_u8(part) else {
        return false;
    };
    g.kv_part_load(p, layer, rank, row0, nrows, src)
}

pub unsafe extern "C" fn pc_save_async_cb(
    ctx: *mut c_void,
    part: u8,
    layer: u32,
    rank: u32,
    row0: u64,
    nrows: u64,
    dst: *mut c_void,
) -> bool {
    let g = &*(ctx as *const DenseGpuHandle);
    let Some(p) = kv_part_from_u8(part) else {
        return false;
    };
    g.kv_part_save_async(p, layer, rank, row0, nrows, dst)
}

pub unsafe extern "C" fn pc_load_async_cb(
    ctx: *mut c_void,
    part: u8,
    layer: u32,
    rank: u32,
    row0: u64,
    nrows: u64,
    src: *const c_void,
) -> bool {
    let g = &mut *(ctx as *mut DenseGpuHandle);
    let Some(p) = kv_part_from_u8(part) else {
        return false;
    };
    g.kv_part_load_async(p, layer, rank, row0, nrows, src)
}

pub unsafe extern "C" fn pc_sync_all_cb(ctx: *mut c_void) -> bool {
    let g = &*(ctx as *const DenseGpuHandle);
    g.kv_sync_all()
}

pub unsafe extern "C" fn pc_pin_host_cb(_ctx: *mut c_void, ptr: *mut c_void, bytes: u64) -> bool {
    pin_host(ptr, bytes as usize).unwrap_or(false)
}

pub unsafe extern "C" fn pc_unpin_host_cb(_ctx: *mut c_void, ptr: *mut c_void) {
    let _ = unpin_host(ptr);
}

#[inline]
pub fn kv_part_from_u8(v: u8) -> Option<AffKvPart> {
    match v {
        0 => Some(AffKvPart::Raw),
        1 => Some(AffKvPart::Comp),
        2 => Some(AffKvPart::Idx8),
        3 => Some(AffKvPart::IdxScale),
        4 => Some(AffKvPart::Hist),
        5 => Some(AffKvPart::IdxHist),
        _ => None,
    }
}

pub unsafe extern "C" fn reader_expert_offset_cb(
    ctx: *const c_void,
    layer: u32,
    expert: u32,
) -> u64 {
    if ctx.is_null() {
        return 0;
    }
    (&*(ctx as *const AffReader)).expert_file_offset(layer, expert)
}

pub unsafe extern "C" fn reader_advise_cb(
    ctx: *const c_void,
    layer: u32,
    expert: u32,
    want: bool,
) {
    if !ctx.is_null() {
        (&*(ctx as *const AffReader)).advise_expert(layer, expert, want);
    }
}

pub fn make_reader_view(r: &AffReader) -> AffReaderView {
    let layers = r.layers();
    let prof = r.profile();
    AffReaderView {
        ctx: (r as *const AffReader) as *const c_void,
        fd: r.raw_fd(),
        n_layer: layers.len() as u32,
        layers: layers.as_ptr() as *const c_void,
        profile: prof.map_or(ptr::null(), |p| p.as_ptr()),
        expert_offset: Some(reader_expert_offset_cb),
        advise_expert: Some(reader_advise_cb),
    }
}

pub unsafe extern "C" fn pool_fetch_cb(
    ctx: *const c_void,
    layer: u32,
    expert: u32,
    dst: *mut u8,
    dst_cap: usize,
) -> bool {
    if ctx.is_null() || dst.is_null() {
        return false;
    }
    let slice = std::slice::from_raw_parts_mut(dst, dst_cap);
    (&*(ctx as *const HostExpertPool)).fetch(layer, expert, slice)
}

pub unsafe extern "C" fn pool_bind_cb(ctx: *mut c_void, layer: u32, expert: u32, slot: i64) {
    if !ctx.is_null() {
        (&mut *(ctx as *mut HostExpertPool)).bind(layer, expert, slot);
    }
}

pub fn make_host_pool_view(p: &mut HostExpertPool) -> AffHostPoolView {
    let ctx = (p as *mut HostExpertPool) as *mut c_void;
    AffHostPoolView {
        ctx,
        base: p.base_mut(),
        bytes: p.bytes(),
        stride: p.stride(),
        out_stride: p.out_stride(),
        slots: p.slots(),
        stage0: p.stage0(),
        n_stage: p.stage_slots(),
        n_layer: p.n_layer(),
        n_expert: p.n_expert(),
        slots_ro: p.slots_ptr(),
        fetch: Some(pool_fetch_cb),
        bind: Some(pool_bind_cb),
        layer_out_stride_ro: p.layer_out_strides_ptr(),
        byte_off_ro: p.byte_off_ptr(),
    }
}

// ---- Placement C-ABI trampolines ----

pub unsafe extern "C" fn placement_ffn_batch_cb(
    v: *mut c_void,
    layer: u32,
    sel: *const u32,
    w: *const f32,
    nb_tok: u32,
    k: u32,
    handled: *mut u8,
) -> u32 {
    let f = &*(v as *const DispatchCtx);
    let g = &mut *f.dense_gpu;
    let c = &mut *f.placement;
    let cfg = &*f.cfg;
    c.run_batch_from_dense(
        g,
        layer,
        sel,
        w,
        nb_tok,
        k,
        cfg.n_embd,
        cfg.moe_inter,
        cfg.swiglu_limit,
        handled,
    )
}

pub unsafe extern "C" fn placement_resident_cb(v: *mut c_void, l: u32, e: u32) -> bool {
    (&*(v as *const PlacementHandle)).resident(l, e)
}

pub unsafe extern "C" fn placement_not_resident_cb(v: *mut c_void, l: u32, e: u32) -> bool {
    !(&*(v as *const PlacementHandle)).resident(l, e)
}

pub unsafe extern "C" fn always_wanted_cb(_v: *mut c_void, _l: u32, _e: u32) -> bool {
    true
}

pub unsafe extern "C" fn placement_dev_dispatch_cb(v: *mut c_void, l: u32) -> bool {
    (&*(v as *const PlacementHandle)).device_dispatch(l)
}

pub unsafe extern "C" fn draft_dev_dispatch_cb(v: *mut c_void, stage: u32) -> bool {
    let f = &*(v as *const DispatchCtx);
    (&*f.placement).device_dispatch(stage)
}

pub unsafe extern "C" fn placement_preload_hint_cb(
    v: *mut c_void,
    layer: u32,
    experts: *const u32,
    n: u32,
) {
    if experts.is_null() || n == 0 {
        return;
    }
    let f = &*(v as *const DispatchCtx);
    let g = &*f.dense_gpu;
    let c = &mut *f.placement;
    let ranks = g.ranks().min(aff_gpu::AFF_GPU_MAX_DEVICES);
    let mut st = [ptr::null_mut::<c_void>(); aff_gpu::AFF_GPU_MAX_DEVICES];
    for (r, slot) in st[..ranks].iter_mut().enumerate() {
        *slot = g.stream(r);
    }
    let sl = std::slice::from_raw_parts(experts, n as usize);
    c.preload_experts(layer, sl, &st[..ranks]);
}

pub unsafe extern "C" fn placement_reclaim_pre_cb(v: *mut c_void) {
    (&mut *(v as *mut PlacementHandle)).reclaim_vram_loan();
}

pub unsafe extern "C" fn placement_reclaim_range_cb(
    v: *mut c_void,
    n_ranks: usize,
    used_per_rank: *const *const aff_gpu::AffVramLoanRange,
    counts: *const usize,
) {
    (&mut *(v as *mut PlacementHandle)).reclaim_vram_loan_used(n_ranks, used_per_rank, counts);
}

pub unsafe extern "C" fn placement_reclaim_post_cb(v: *mut c_void) {
    (&mut *(v as *mut PlacementHandle)).mark_vram_loan_eligible(true);
}

pub unsafe extern "C" fn prefill_progress_cb(ctx: *mut c_void, done: u32, total: u32) {
    let d = &*(ctx as *const Dashboard);
    let frac = if total != 0 {
        (done as f64) / (total as f64)
    } else {
        -1.0
    };
    d.stage(Stage::Prefill, &format!("{done} / {total} tokens"), frac);
}

#[derive(Default)]
pub struct ProfileDeltas {
    pub seen_drains: u64,
    pub seen_site_ct: Vec<u64>,
    pub seen_site_ns: Vec<u64>,
}

/// Complete owning runtime for `affinity`.
/// Field declaration order controls drop order!
pub struct EngineRuntime {
    pub keepalive: GpuKeepalive,
    pub prefix_cache: Mutex<PrefixCache>,
    pub pcache_regions: Vec<KvRegion>,

    pub draft_placement: Option<Box<PlacementHandle>>,
    pub placement: UnsafeCell<Box<PlacementHandle>>,
    pub draft_pool: Option<Box<HostExpertPool>>,
    pub host_pool: Option<Box<HostExpertPool>>,

    pub _fctx: Option<Box<DispatchCtx>>,
    pub _drctx: Option<Box<DispatchCtx>>,
    pub model: Model,
    pub dense_gpu: UnsafeCell<Box<DenseGpuHandle>>,

    pub tok: Option<Tokenizer>,
    pub vit: Option<ViT>,

    pub args: CliArgs,
    pub engine_mu: Mutex<()>,
    pub ema_buckets: SpecEmaBuckets,
    pub suffix_pool: Arc<SuffixSessionPool>,
    pub run_view: Mutex<RunView>,
    pub plane_snap_cache: Mutex<Option<(Instant, PlaneSnapshot)>>,
    pub serve_addr: Mutex<String>,
    pub placement_saved_at: Mutex<Option<Instant>>,
    pub profile_deltas: Mutex<ProfileDeltas>,
    pub wv_base: Mutex<Vec<(String, u64)>>,

    pub think_marker_ids: Vec<i32>,
    pub think_close_ids: Vec<i32>,
    pub think_nl_ids: Vec<i32>,
    pub dry_exempt_ids: Vec<u32>,
    pub dry_exempt_lut: Vec<u8>,

    pub kv_autogrow_started: AtomicBool,
}

// SAFETY: GPU operations are serialized under `engine_mu` (and `PrefixCache` under its own mutex).
unsafe impl Send for EngineRuntime {}
unsafe impl Sync for EngineRuntime {}

impl Drop for EngineRuntime {
    fn drop(&mut self) {
        self.keepalive.stop();
        if self.kv_autogrow_started.swap(false, Ordering::AcqRel) {
            unsafe {
                (*self.dense_gpu.get()).kv_autogrow_stop();
            }
        }
        // Clear callbacks into `placement` before `placement` drops.
        unsafe {
            (*self.dense_gpu.get()).set_prefill_reclaim_cb(None, None, ptr::null_mut());
            (*self.dense_gpu.get()).set_prefill_reclaim_range_cb(None, ptr::null_mut());
        }
    }
}

impl EngineRuntime {
    /// # Safety
    /// Caller must hold `engine_mu` or be in single-threaded setup/teardown.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn dense_mut(&self) -> &mut DenseGpuHandle {
        &mut *self.dense_gpu.get()
    }

    pub fn dense_ref(&self) -> &DenseGpuHandle {
        unsafe { &*self.dense_gpu.get() }
    }

    /// # Safety
    /// Caller must hold `engine_mu` or be in single-threaded setup/teardown.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn placement_mut(&self) -> &mut PlacementHandle {
        &mut *self.placement.get()
    }

    pub fn placement_ref(&self) -> &PlacementHandle {
        unsafe { &*self.placement.get() }
    }

    pub fn kv_reserve_for(&self, upto: u64) {
        unsafe {
            let g = self.dense_mut();
            if let Err(e) = g.kv_commit_positions(upto) {
                aff_ui::log::fatal(&format!("kv cache: cannot back {upto} positions: {e}\n"));
                std::process::abort();
            }
            g.kv_note_position(upto);
        }
    }

    pub fn watch_prefill(&self, on: bool) {
        unsafe {
            if on {
                self.model.set_prefill_progress(
                    Some(prefill_progress_cb),
                    Dashboard::global() as *const Dashboard as *mut c_void,
                );
            } else {
                self.model.set_prefill_progress(None, ptr::null_mut());
            }
        }
    }

    pub fn persist_placement(&self) {
        let plc = self.placement_ref();
        if self.args.placement_save_path.is_empty() || !plc.engine_running() {
            return;
        }
        match plc.save_heat_profile(&self.args.placement_save_path) {
            Ok(()) => aff_ui::log::out(&format!(
                "placement: saved the learned heat plane to {}\n",
                self.args.placement_save_path
            )),
            Err(e) => aff_ui::log::err(&format!(
                "placement: save to {} failed: {e}\n",
                self.args.placement_save_path
            )),
        }
    }

    pub fn maybe_save_placement_now(&self) {
        let plc = self.placement_ref();
        if !plc.engine_running() {
            return;
        }
        let now = Instant::now();
        {
            let mut last = self.placement_saved_at.lock();
            if let Some(prev) = *last {
                if now.duration_since(prev) < Duration::from_secs(self.args.placement_save_secs as u64) {
                    return;
                }
            }
            if !self.args.placement_save_path.is_empty() {
                if plc.save_heat_profile(&self.args.placement_save_path).is_ok() {
                    *last = Some(now);
                }
            } else {
                *last = Some(now);
            }
        }
        let es = plc.engine_stats();
        let per1k = if es.ticks != 0 {
            1000.0 / (es.ticks as f64)
        } else {
            0.0
        };
        let reprom_pct = if es.promotions != 0 {
            100.0 * (es.readmits as f64) / (es.promotions as f64)
        } else {
            0.0
        };
        let h2d_gib = (es.h2d_bytes as f64) / 1_073_741_824.0;
        let d2h_gib = (es.d2h_bytes as f64) / 1_073_741_824.0;
        aff_ui::log::err(&format!(
            "placement: {} ticks, {} promotions / {} demotions ({:.0} per 1000 ticks), \
             {} re-promotions ({:.0}%, saturates at 1 - distinct/promotions), \
             {} distinct, {} refused, starved {} slab / {} pool; \
             {:.2} GiB h2d ({:.2} GiB per 1000 ticks), {:.2} GiB d2h\n",
            es.ticks,
            es.promotions,
            es.demotions,
            (es.promotions as f64) * per1k,
            es.readmits,
            reprom_pct,
            es.distinct_promoted,
            es.refused,
            es.starved_slab,
            es.starved_pool,
            h2d_gib,
            h2d_gib * per1k,
            d2h_gib
        ));
        if es.loan_promotes != 0
            || es.loan_evicts != 0
            || es.loan_reclaims != 0
            || es.loan_bytes != 0
        {
            let loan_gib = (es.loan_bytes as f64) / 1_073_741_824.0;
            aff_ui::log::err(&format!(
                "  vram loan: {} promotes, {} evicts, {} reclaims ({:.2} GiB H2D)\n",
                es.loan_promotes, es.loan_evicts, es.loan_reclaims, loan_gib
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn publish_run(
        &self,
        generated: u64,
        target: u64,
        prompt_tokens: u64,
        pos: u64,
        decode_tok_s: f64,
        prefill_tok_s: f64,
        ms_block: f64,
    ) {
        let dash = Dashboard::global();
        if !dash.running() {
            return;
        }
        let p = self.model.profile();
        let es = self.placement_ref().engine_stats();
        let snap = {
            let now = Instant::now();
            let mut cache = self.plane_snap_cache.lock();
            if let Some((ts, ref prev)) = *cache {
                if now.duration_since(ts) < Duration::from_millis(250) {
                    prev.clone()
                } else {
                    let s = self.placement_ref().snapshot_plane();
                    *cache = Some((now, s.clone()));
                    s
                }
            } else {
                let s = self.placement_ref().snapshot_plane();
                *cache = Some((now, s.clone()));
                s
            }
        };
        let pool_gib = self
            .host_pool
            .as_ref()
            .map_or(0.0, |hp| (hp.stats().bytes as f64) / 1_073_741_824.0);
        let rss_gib = peak_rss_gib();
        let kv_cap = self.args.max_kv_positions;

        dash.bus().publish(|w| {
            w.generated = generated;
            w.target = target;
            w.prompt_tokens = prompt_tokens;
            w.pos = pos;
            w.kv_capacity = kv_cap;
            w.decode_tok_s = decode_tok_s;
            w.prefill_tok_s = prefill_tok_s;
            w.ms_per_block = ms_block;
            w.blocks = p.blocks;
            w.drafted = p.drafted;
            w.accepted = p.accepted;
            w.pos_valid = 0;
            for j in 0..(K_SPEC_TOK as usize).min(K_MAX_SPEC_POS) {
                if p.pos_n[j] == 0 {
                    break;
                }
                w.pos_rate[j] = (p.pos_hit[j] as f64) / (p.pos_n[j] as f64);
                w.pos_valid = (j + 1) as u32;
            }
            w.promotions = es.promotions;
            w.demotions = es.demotions;
            w.readmits = es.readmits;
            w.ssd_staged = es.ssd_staged;
            w.refused = es.refused;
            w.starved_slab = es.starved_slab;
            w.starved_pool = es.starved_pool;
            w.h2d_bytes = es.h2d_bytes;
            w.d2h_bytes = es.d2h_bytes;
            w.heat = snap.heat.clone();
            w.tier = snap.tier.clone();
            w.resident_per_layer = snap.per_layer.clone();
            w.resident = w.resident_per_layer.iter().map(|&r| r as u64).sum();
            w.pool_gib = pool_gib;
            w.rss_gib = rss_gib;

            w.phases.clear();
            if block_timed() && p.tokens != 0 {
                let n = p.tokens as f64;
                for (name, ph) in phase_rows(&p) {
                    if ph.t > 0.0 {
                        w.phases.push(PhaseRow {
                            name: Cow::Borrowed(name),
                            ms: 1000.0 * ph.t / n,
                            wait_frac: ph.wait_frac(),
                        });
                    }
                }
                w.blocked_ms_per_token = 1000.0 * p.total_wait() / n;
            }
            w.drain_count = drain_count();
            w.drain_max_ms = 1e-6 * (drain_max_ns() as f64);
        });
    }

    pub fn dump_profile(&self, label: &str) {
        let p = self.model.profile();
        let n = p.tokens.max(1) as f64;
        let tot = p.total();
        aff_ui::log::out(&format!(
            "\n{label} phase breakdown ({} tokens, {:.2} ms/token measured, {:.0}% of it blocked on the cards)\n",
            p.tokens,
            1000.0 * tot / n,
            if tot > 0.0 {
                100.0 * p.total_wait() / tot
            } else {
                0.0
            }
        ));
        if let Some(hp) = &self.host_pool {
            if hp.enabled() {
                let hs = hp.stats();
                if hs.ssd_reads != 0 {
                    aff_ui::log::out(&format!(
                        "  {:<28} {:8} demand reads from disk ({} experts on the ssd tier)\n",
                        "ssd tier:", hs.ssd_reads, hs.ssd
                    ));
                }
            }
        }
        let mut pd = self.profile_deltas.lock();
        let all_d = drain_count();
        let nd = all_d.saturating_sub(pd.seen_drains);
        pd.seen_drains = all_d;
        if nd != 0 {
            aff_ui::log::out(&format!(
                "  {:<32} {:9} drains, {:.3} ms each on average, worst {:.1} ms at #{}, {} over 10 ms\n",
                "stream drains:",
                nd,
                1000.0 * p.total_wait() / (nd as f64),
                1e-6 * (drain_max_ns() as f64),
                drain_max_at(),
                drain_slow()
            ));
            drain_reset_peaks();
        }

        let scount = block_site_count();
        if pd.seen_site_ct.len() < scount {
            pd.seen_site_ct.resize(scount, 0);
            pd.seen_site_ns.resize(scount, 0);
        }
        let mut any = false;
        let mut cur_ct = vec![0u64; scount];
        let mut cur_ns = vec![0u64; scount];
        for i in 0..scount {
            let (name, ct_tot, ns_tot, max_ns) = block_site_read(i, true);
            cur_ct[i] = ct_tot;
            cur_ns[i] = ns_tot;
            let ct = ct_tot.saturating_sub(pd.seen_site_ct[i]);
            if ct == 0 {
                continue;
            }
            let ns = ns_tot.saturating_sub(pd.seen_site_ns[i]);
            if !any {
                aff_ui::log::out(&format!(
                    "  {:<32} {:>10} {:>9} {:>10} {:>9}\n",
                    "blocked, by site:", "calls", "a token", "ms/token", "worst ms"
                ));
                any = true;
            }
            aff_ui::log::out(&format!(
                "  {:<32} {:10} {:9.1} {:9.3} {:9.1}\n",
                name,
                ct,
                (ct as f64) / n,
                1000.0 * 1e-9 * (ns as f64) / n,
                1e-6 * (max_ns as f64)
            ));
        }
        pd.seen_site_ct = cur_ct;
        pd.seen_site_ns = cur_ns;
        drop(pd);

        aff_ui::log::out(&format!(
            "  {:<32} {:>10} {:>7} {:>10}\n",
            "", "ms/token", "share", "of it wait"
        ));
        for (name, ph) in phase_rows(&p) {
            aff_ui::log::out(&format!(
                "  {:<32} {:9.2} ms {:6.1}% {:9.0}%\n",
                name,
                1000.0 * ph.t / n,
                if tot > 0.0 { 100.0 * ph.t / tot } else { 0.0 },
                100.0 * ph.wait_frac()
            ));
        }
    }

    pub fn weight_verify(&self, tag: &str) {
        if std::env::var_os("AFF_WEIGHT_VERIFY").is_none() {
            return;
        }
        let mut base = self.wv_base.lock();
        let t0 = Instant::now();
        let (b1, items1) = self.dense_ref().digest_weights();
        let (b2, items2) = self.placement_ref().digest_invariants();
        let bytes = b1 + b2;
        let cur: Vec<(String, u64)> = items1
            .into_iter()
            .chain(items2)
            .map(|d| (d.name, d.hash))
            .collect();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if base.is_empty() {
            aff_ui::log::err(&format!(
                "weight-verify [{tag}]: baseline {} regions, {:.2} GiB hashed in {ms:.0} ms\n",
                cur.len(),
                (bytes as f64) / 1_073_741_824.0
            ));
            *base = cur;
            return;
        }
        let mut bad = 0usize;
        for (c_item, b_item) in cur.iter().zip(base.iter()) {
            if c_item.1 != b_item.1 || c_item.0 != b_item.0 {
                bad += 1;
                aff_ui::log::err(&format!(
                    "WEIGHT-MISMATCH [{tag}]: {} hash 0x{:016x} was 0x{:016x}\n",
                    c_item.0, c_item.1, b_item.1
                ));
            }
        }
        if cur.len() != base.len() {
            bad += 1;
        }
        aff_ui::log::err(&format!(
            "weight-verify [{tag}]: {} regions, {bad} changed, {ms:.0} ms\n",
            cur.len()
        ));
    }

    pub fn is_dry_exempt_id(&self, id: u32) -> bool {
        if (id as usize) < self.dry_exempt_lut.len() {
            self.dry_exempt_lut[id as usize] != 0
        } else {
            self.dry_exempt_ids.binary_search(&id).is_ok()
        }
    }
}

impl SpecDecodeHost for EngineRuntime {
    fn engine_mutex(&self) -> &Mutex<()> {
        &self.engine_mu
    }

    fn activate_slot(&self, slot: u32) -> bool {
        unsafe { self.dense_mut().set_slot(slot) }
    }

    fn tap_hash_debug(&self) -> u64 {
        unsafe { self.dense_mut().tap_hash_debug() }
    }

    fn kv_hash_debug(&self, layer: u32) -> u64 {
        unsafe { self.dense_mut().kv_hash_debug(layer) }
    }

    fn kv_layers_debug(&self) -> u32 {
        self.dense_ref().kv_layers_debug()
    }

    fn kv_note_position(&self, pos: u32) {
        unsafe { self.dense_mut().kv_note_position(pos as u64) }
    }

    fn kv_backed_positions(&self) -> u64 {
        self.dense_ref().kv_backed_positions()
    }

    fn is_dry_exempt(&self, tok_id: u32) -> bool {
        self.is_dry_exempt_id(tok_id)
    }

    fn eos_token(&self) -> i32 {
        self.tok.as_ref().map_or(1, |t| t.eos())
    }

    fn think_marker_ids(&self) -> &[i32] {
        &self.think_marker_ids
    }

    fn on_block_done(&self, hist_len: usize, st_pos: u32, model_blocks: u64) {
        let dash = Dashboard::global();
        if !dash.running() {
            return;
        }
        let rv = self.run_view.lock();
        let el = rv.t0.elapsed().as_secs_f64();
        let g = hist_len.saturating_sub(rv.base_hist) as u64;
        let dec_rate = if el > 0.0 { (g as f64) / el } else { 0.0 };
        let ms_blk = if model_blocks != 0 {
            1000.0 * el / (model_blocks as f64)
        } else {
            0.0
        };
        let target = rv.target;
        let pt = rv.prompt_tokens;
        let pr = rv.prefill_rate;
        drop(rv);
        self.publish_run(g, target, pt, st_pos as u64, dec_rate, pr, ms_blk);
    }

    fn maybe_save_placement(&self) {
        self.maybe_save_placement_now();
    }

    fn quit_requested(&self) -> bool {
        Dashboard::global().quit_requested()
    }
}

/// Utility to ensure `aff_rust` (`aff-ffi`) symbols are linked into the `affinity` binary for `libaff_format.a` / `libaff_gpu.a`.
pub fn anchor_ffi_symbols() {
    let _ = aff_rust::aff_rust_block_timed as *const () as usize;
    let _ = aff_rust::aff_rust_log_out as *const () as usize;
    let _ = aff_rust::aff_rust_route_trace_open as *const () as usize;
    let _ = CStr::from_bytes_with_nul(b"\0");
}
