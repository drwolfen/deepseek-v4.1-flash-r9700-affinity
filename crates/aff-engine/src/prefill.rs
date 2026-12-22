//! Batched prefill, block verification, Engram async overlap worker, and KL-eval.

use crate::model::{
    begin_bf16_enabled, dspark_engram_overlap_enabled, engram_async_dec_enabled,
    engram_raw_h2d_enabled, ensure_vec_len, env_bool_default_off, env_bool_default_on,
    is_v41_protected_expert, profiling, sigmoid_f32, sparse_indexer_enabled, BlockOut, LayerState,
    Model, PhaseTimer, PrefillVision, SeqState, K_COMPRESSOR_ROT,
};
use crate::ops_abi::{CompressArgs, IndexArgs, PosDraw};
use aff_core::{numa1_cpu_count, pin_thread_numa1, rope_derive, AffQuant, K_ATTN_BATCH, K_SPEC_TOK};
use aff_cpu_ops::{
    build_indexer_chunk_metadata, expert_gemv_scaled_mt, hc_reduce, indexer_short_seq_skip,
    matvec_bf16, rms_norm, rms_norm_noweight, route_topk, slice_indexer_subchunk, sqrtsoftplus,
    swiglu, ExpertMatrixView,
};
use aff_quant::{bf16_dequant, bf16_to_float};
use parking_lot::{Condvar, Mutex};
use rayon::prelude::*;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

type EngramTask = Box<dyn FnOnce() + Send + 'static>;

fn begin_ids_uva_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_BEGIN_IDS_UVA"))
}

fn uva_embed_min_live() -> u32 {
    static MIN_LIVE: OnceLock<u32> = OnceLock::new();
    *MIN_LIVE.get_or_init(|| {
        std::env::var("AFF_UVA_EMBED_MIN_LIVE")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(64)
    })
}

fn engram_dec_mt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_ENGRAM_DEC_MT"))
}

fn engram_dec_steal_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_ENGRAM_DEC_STEAL"))
}

#[inline]
fn claim_next_row(next: &AtomicUsize, count: usize) -> Option<usize> {
    let idx = next.fetch_add(1, Ordering::Relaxed);
    if idx < count {
        Some(idx)
    } else {
        None
    }
}

fn skip_l39_nonlogit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_SKIP_L39_NONLOGIT"))
}

/// Returns the first row index within `0..live` that must execute layer 39's FFN.
/// Returns `0` when `per_position_head` is set (verify / `--kl-eval`), and `live` when
/// neither a DSpark tap nor the final-token logits head needs any row in this chunk.
#[inline]
fn l39_keep_from(
    per_position_head: bool,
    live: u32,
    base_cur: u32,
    tap_first: u32,
    need_tap_layer: bool,
    need_head: bool,
) -> u32 {
    if per_position_head || live == 0 {
        return 0;
    }
    let need_tap = need_tap_layer && base_cur.saturating_add(live) > tap_first;
    if need_tap {
        let b_lo = tap_first.saturating_sub(base_cur);
        b_lo.min(if need_head { live - 1 } else { live })
    } else if need_head {
        live - 1
    } else {
        live
    }
}

fn prefill_unsliced_flash_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_off("AFF_PREFILL_UNSLICED_FLASH"))
}

/// Returns `true` when un-slicing `attend(0, live)` across `sub_starts` cannot overwrite unread
/// slots in the per-layer raw KV sliding ring (`a_ring = sliding + K_ATTN_BATCH - 1`).
#[inline]
fn can_unsliced_prefill_attend(
    sub_count: usize,
    has_kv_commit: bool,
    live: u32,
    pos0: u32,
    raw_floor: u32,
    sliding: u32,
) -> bool {
    if sub_count <= 1 || live == 0 {
        return false;
    }
    if !has_kv_commit || sliding == 0 {
        return true;
    }
    let nraw0 = if pos0 >= raw_floor {
        (pos0 - raw_floor + 1).min(sliding)
    } else {
        0
    };
    let span = live.saturating_sub(1).saturating_add(nraw0);
    span <= sliding + K_ATTN_BATCH - 1
}

struct EngramBgState {
    task: Option<EngramTask>,
    busy: bool,
    tile0_done: bool,
    layers_done: u32,
    stop: bool,
}

fn fast_startup_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_FAST_STARTUP"))
}

fn engram_async_per_layer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_ENGRAM_ASYNC_PER_LAYER"))
}

/// 0 = off, 1 = all batches, 2 = decode/verify only (live <= 16, default).
fn router_pre_shexp_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("AFF_ROUTER_PRE_SHEXP")
            .ok()
            .map(|v| {
                let s = v.trim();
                if s.is_empty() {
                    2
                } else if s == "0" || s.eq_ignore_ascii_case("false") {
                    0
                } else if s == "1" {
                    1
                } else {
                    2
                }
            })
            .unwrap_or(2)
    })
}

/// Persistent background worker overlapping Engram mmap gathers with GPU layer compute.
pub(crate) struct EngramBgWorker {
    pool: rayon::ThreadPool,
    st: Arc<(Mutex<EngramBgState>, Condvar)>,
    th: Option<JoinHandle<()>>,
}

impl EngramBgWorker {
    pub(crate) fn new() -> Self {
        let hc = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let n1 = numa1_cpu_count();
        let mut nthr = if fast_startup_enabled() && n1 >= 24 {
            24
        } else if n1 >= 16 {
            16
        } else {
            (hc / 2).clamp(2, 8)
        };
        if let Ok(s) = std::env::var("AFF_ENGRAM_THREADS") {
            if let Ok(v) = s.trim().parse::<usize>() {
                if v > 0 {
                    nthr = v.min(64);
                }
            }
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nthr)
            .thread_name(|i| format!("aff-engram-{i}"))
            .start_handler(|_| {
                let _ = pin_thread_numa1();
            })
            .build()
            .unwrap_or_else(|_| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .thread_name(|i| format!("aff-engram-{i}"))
                    .start_handler(|_| {
                        let _ = pin_thread_numa1();
                    })
                    .build()
                    .unwrap()
            });
        let st = Arc::new((
            Mutex::new(EngramBgState {
                task: None,
                busy: false,
                tile0_done: false,
                layers_done: 0,
                stop: false,
            }),
            Condvar::new(),
        ));
        let st_bg = Arc::clone(&st);
        let th = thread::Builder::new()
            .name("aff-engram-bg".into())
            .spawn(move || {
                let _ = pin_thread_numa1();
                loop {
                    let task = {
                        let (mu, cv) = &*st_bg;
                        let mut g = mu.lock();
                        while !g.stop && !g.busy {
                            cv.wait(&mut g);
                        }
                        if g.stop && !g.busy {
                            return;
                        }
                        g.task.take()
                    };
                    if let Some(f) = task {
                        f();
                    }
                    let (mu, cv) = &*st_bg;
                    let mut g = mu.lock();
                    g.tile0_done = true;
                    g.layers_done = u32::MAX;
                    g.busy = false;
                    cv.notify_all();
                }
            })
            .ok();
        Self { pool, st, th }
    }

    pub(crate) fn launch<F: FnOnce(&rayon::ThreadPool) + Send + 'static>(&self, f: F) {
        self.wait();
        let pool_ptr = &self.pool as *const rayon::ThreadPool as usize;
        let boxed: EngramTask = Box::new(move || {
            // SAFETY: `wait()` completes before `EngramBgWorker` drops.
            let pool = unsafe { &*(pool_ptr as *const rayon::ThreadPool) };
            f(pool);
        });
        let (mu, cv) = &*self.st;
        let mut g = mu.lock();
        g.task = Some(boxed);
        g.tile0_done = false;
        g.layers_done = 0;
        g.busy = true;
        cv.notify_one();
    }

    pub(crate) fn wait(&self) {
        let (mu, cv) = &*self.st;
        let mut g = mu.lock();
        while g.busy {
            cv.wait(&mut g);
        }
    }

    pub(crate) fn wait_tile0(&self) {
        let (mu, cv) = &*self.st;
        let mut g = mu.lock();
        while g.busy && !g.tile0_done {
            cv.wait(&mut g);
        }
    }

    pub(crate) fn wait_layer(&self, layer_idx: u32) {
        let (mu, cv) = &*self.st;
        let mut g = mu.lock();
        while g.busy && g.layers_done <= layer_idx {
            cv.wait(&mut g);
        }
    }
}

impl Drop for EngramBgWorker {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.st;
            let mut g = mu.lock();
            g.stop = true;
            cv.notify_one();
        }
        if let Some(h) = self.th.take() {
            let _ = h.join();
        }
    }
}

pub(crate) struct EngramWaitGuard<'a> {
    w: Option<&'a EngramBgWorker>,
}

impl<'a> EngramWaitGuard<'a> {
    pub(crate) fn new() -> Self {
        Self { w: None }
    }
    pub(crate) fn arm(&mut self, worker: &'a EngramBgWorker) {
        self.w = Some(worker);
    }
    pub(crate) fn wait_tile0(&self) {
        if let Some(w) = self.w {
            w.wait_tile0();
        }
    }
    pub(crate) fn wait_layer(&self, layer_idx: u32) {
        if let Some(w) = self.w {
            w.wait_layer(layer_idx);
        }
    }
    pub(crate) fn sync(&mut self) {
        if let Some(w) = self.w.take() {
            w.wait();
        }
    }
}

impl Drop for EngramWaitGuard<'_> {
    fn drop(&mut self) {
        self.sync();
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SendConstPtr<T>(pub(crate) *const T);
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    pub(crate) fn get(self) -> *const T {
        self.0
    }
}

#[inline]
fn advance_raw_window(st: &mut LayerState, count: u32, sliding: u32) {
    if sliding != 0 {
        st.raw_head = ((st.raw_head as u64 + count as u64) % (sliding as u64)) as u32;
        st.n_raw = ((st.n_raw as u64 + count as u64).min(sliding as u64)) as u32;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_engram_layer(
    bg: &EngramBgWorker,
    eng_t_arc: Arc<aff_engram::EngramTables>,
    ids_ptr: SendConstPtr<i64>,
    raw_ptr: SendPtr<u8>,
    rows_ptr: SendPtr<f32>,
    si: usize,
    nl: usize,
    nc: usize,
    lo: usize,
    rstride: usize,
    idim: usize,
    use_raw_eng: bool,
) {
    let st_sig = Arc::clone(&bg.st);
    bg.launch(move |pool| {
        if lo == 0 {
            return;
        }
        let gather_range = |t_base: usize, count: usize, n_workers: usize| {
            let chunk_toks = count.div_ceil(n_workers.max(1)).max(1);
            let run_slice_raw = |t0: usize, cnt: usize, dst_chunk: &mut [u8]| {
                let ids_slice = unsafe {
                    let start = (t0 * nl + si) * nc;
                    let len = (cnt - 1) * nl * nc + nc;
                    std::slice::from_raw_parts(ids_ptr.get().add(start), len)
                };
                eng_t_arc.gather_mxfp8_strided(ids_slice, nl * nc, si, cnt, dst_chunk);
            };
            let run_slice_deq = |t0: usize, cnt: usize, dst_chunk: &mut [f32]| {
                for dt in 0..cnt {
                    let t = t0 + dt;
                    let idp = unsafe {
                        std::slice::from_raw_parts(ids_ptr.get().add((t * nl + si) * nc), nc)
                    };
                    eng_t_arc.gather(si as u32, idp, &mut dst_chunk[dt * idim..(dt + 1) * idim]);
                }
            };
            if n_workers <= 1 {
                if use_raw_eng {
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            raw_ptr.get().add(t_base * rstride),
                            count * rstride,
                        )
                    };
                    run_slice_raw(t_base, count, dst_slice);
                } else {
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            rows_ptr.get().add((si * lo + t_base) * idim),
                            count * idim,
                        )
                    };
                    run_slice_deq(t_base, count, dst_slice);
                }
                return;
            }
            pool.install(|| {
                if use_raw_eng {
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            raw_ptr.get().add(t_base * rstride),
                            count * rstride,
                        )
                    };
                    dst_slice
                        .par_chunks_mut(chunk_toks * rstride)
                        .enumerate()
                        .for_each(|(ci, dst_chunk)| {
                            let t0 = t_base + ci * chunk_toks;
                            let cnt = dst_chunk.len() / rstride;
                            run_slice_raw(t0, cnt, dst_chunk);
                        });
                } else {
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            rows_ptr.get().add((si * lo + t_base) * idim),
                            count * idim,
                        )
                    };
                    dst_slice
                        .par_chunks_mut(chunk_toks * idim)
                        .enumerate()
                        .for_each(|(ci, dst_chunk)| {
                            let t0 = t_base + ci * chunk_toks;
                            let cnt = dst_chunk.len() / idim;
                            run_slice_deq(t0, cnt, dst_chunk);
                        });
                }
            });
        };

        if lo <= 16 {
            let n_workers = if lo >= 6 && engram_dec_mt_enabled() {
                (lo / 4).clamp(2, 4).min(pool.current_num_threads().max(1))
            } else {
                1
            };
            gather_range(0, lo, n_workers);
            return;
        }

        let n_threads = pool.current_num_threads().max(1);
        const K_TILE0: usize = 4096;
        if si == 0 && lo > K_TILE0 {
            gather_range(0, K_TILE0, n_threads);
            {
                let (mu, cv) = &*st_sig;
                let mut g = mu.lock();
                g.tile0_done = true;
                cv.notify_all();
            }
            gather_range(K_TILE0, lo - K_TILE0, n_threads);
        } else {
            gather_range(0, lo, n_threads);
        }
    });
}

/// Gathers all Engram layers `0..nl` continuously in one background worker pass, signaling
/// `tile0_done` after Tile 0 of layer 0 and `layers_done = si + 1` after each layer completes
/// so prefill waits per-Engram-layer instead of blocking the entire chunk on `eng_wait.sync()`.
#[allow(clippy::too_many_arguments)]
fn launch_engram_chunk(
    bg: &EngramBgWorker,
    eng_t_arc: Arc<aff_engram::EngramTables>,
    ids_ptr: SendConstPtr<i64>,
    raw_ptrs: [SendPtr<u8>; 8],
    raw_fallback_base: SendPtr<u8>,
    rows_ptr: SendPtr<f32>,
    nl: usize,
    nc: usize,
    lo: usize,
    t_start: usize,
    rstride: usize,
    idim: usize,
    use_raw_eng: bool,
) {
    let st_sig = Arc::clone(&bg.st);
    bg.launch(move |pool| {
        if t_start >= lo || nl == 0 {
            return;
        }
        const K_TILE0: usize = 4096;
        let n_threads = pool.current_num_threads().max(1);
        for si in 0..nl {
            let layer_raw_ptr = if si < raw_ptrs.len() && !raw_ptrs[si].get().is_null() {
                raw_ptrs[si]
            } else {
                SendPtr(unsafe { raw_fallback_base.get().add(si * lo * rstride) })
            };
            let gather_range = |t_base: usize, count: usize, n_workers: usize| {
                let chunk_toks = count.div_ceil(n_workers.max(1)).max(1);
                let run_slice_raw = |t0: usize, cnt: usize, dst_chunk: &mut [u8]| {
                    let ids_slice = unsafe {
                        let start = (t0 * nl + si) * nc;
                        let len = (cnt - 1) * nl * nc + nc;
                        std::slice::from_raw_parts(ids_ptr.get().add(start), len)
                    };
                    eng_t_arc.gather_mxfp8_strided(ids_slice, nl * nc, si, cnt, dst_chunk);
                };
                let run_slice_deq = |t0: usize, cnt: usize, dst_chunk: &mut [f32]| {
                    for dt in 0..cnt {
                        let t = t0 + dt;
                        let idp = unsafe {
                            std::slice::from_raw_parts(ids_ptr.get().add((t * nl + si) * nc), nc)
                        };
                        eng_t_arc.gather(
                            si as u32,
                            idp,
                            &mut dst_chunk[dt * idim..(dt + 1) * idim],
                        );
                    }
                };
                if n_workers <= 1 {
                    if use_raw_eng {
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                layer_raw_ptr.get().add(t_base * rstride),
                                count * rstride,
                            )
                        };
                        run_slice_raw(t_base, count, dst_slice);
                    } else {
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                rows_ptr.get().add((si * lo + t_base) * idim),
                                count * idim,
                            )
                        };
                        run_slice_deq(t_base, count, dst_slice);
                    }
                    return;
                }
                pool.install(|| {
                    if engram_dec_steal_enabled() && count <= 16 {
                        let next_row = AtomicUsize::new(0);
                        let n_spawn = n_workers.min(count);
                        pool.scope(|s| {
                            for _ in 0..n_spawn {
                                s.spawn(|_| {
                                    while let Some(dt) = claim_next_row(&next_row, count) {
                                        let t = t_base + dt;
                                        if use_raw_eng {
                                            let dst_row = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    layer_raw_ptr.get().add(t * rstride),
                                                    rstride,
                                                )
                                            };
                                            run_slice_raw(t, 1, dst_row);
                                        } else {
                                            let dst_row = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    rows_ptr.get().add((si * lo + t) * idim),
                                                    idim,
                                                )
                                            };
                                            run_slice_deq(t, 1, dst_row);
                                        }
                                    }
                                });
                            }
                        });
                    } else if use_raw_eng {
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                layer_raw_ptr.get().add(t_base * rstride),
                                count * rstride,
                            )
                        };
                        dst_slice
                            .par_chunks_mut(chunk_toks * rstride)
                            .enumerate()
                            .for_each(|(ci, dst_chunk)| {
                                let t0 = t_base + ci * chunk_toks;
                                let cnt = dst_chunk.len() / rstride;
                                run_slice_raw(t0, cnt, dst_chunk);
                            });
                    } else {
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                rows_ptr.get().add((si * lo + t_base) * idim),
                                count * idim,
                            )
                        };
                        dst_slice
                            .par_chunks_mut(chunk_toks * idim)
                            .enumerate()
                            .for_each(|(ci, dst_chunk)| {
                                let t0 = t_base + ci * chunk_toks;
                                let cnt = dst_chunk.len() / idim;
                                run_slice_deq(t0, cnt, dst_chunk);
                            });
                    }
                });
            };
            let rem = lo - t_start;
            let eff_workers = if rem <= 16 {
                if rem >= 4 && engram_dec_mt_enabled() {
                    (rem / 4).clamp(2, 4).min(n_threads)
                } else {
                    1
                }
            } else {
                n_threads
            };
            if si == 0 && t_start == 0 && lo > K_TILE0 {
                gather_range(0, K_TILE0, eff_workers);
                {
                    let (mu, cv) = &*st_sig;
                    let mut g = mu.lock();
                    g.tile0_done = true;
                    cv.notify_all();
                }
                gather_range(K_TILE0, lo - K_TILE0, eff_workers);
            } else {
                gather_range(t_start, rem, eff_workers);
                if si == 0 {
                    let (mu, cv) = &*st_sig;
                    let mut g = mu.lock();
                    g.tile0_done = true;
                    cv.notify_all();
                }
            }
            {
                let (mu, cv) = &*st_sig;
                let mut g = mu.lock();
                g.layers_done = (si + 1) as u32;
                cv.notify_all();
            }
        }
    });
}

fn bounded_replay_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_BOUNDED_REPLAY"))
}

fn equal_ubatch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_EQUAL_UBATCH"))
}

fn skip_dead_replay_cut_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_SKIP_DEAD_REPLAY_CUT"))
}

fn fold_replay_tail_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_FOLD_REPLAY_TAIL"))
}

fn fuse_hc_tap_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_FUSE_HC_TAP"))
}

fn soft_resident_bias_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("AFF_RESIDENT_BIAS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .is_some_and(|x| x > 0.0)
    })
}

fn vision_overlaps_range(vision: &[PrefillVision<'_>], start: u32, len: u32) -> bool {
    let range_start = start as u64;
    let range_end = range_start + (len as u64);
    vision.iter().any(|v| {
        v.count > 0
            && !v.embeddings.is_empty()
            && range_start < (v.start as u64) + (v.count as u64)
            && range_end > (v.start as u64)
    })
}

impl Model {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill<'a, F>(
        &'a self,
        ids: &[u32],
        s: &mut SeqState,
        fetch: Option<&F>,
        logits: Option<&mut Vec<f32>>,
        routed_experts: bool,
        mut blk: Option<&mut BlockOut>,
        vision: &[PrefillVision<'_>],
    ) -> bool
    where
        F: Fn(u32, u32, usize) -> ExpertMatrixView<'a>,
    {
        let n = ids.len() as u32;
        let (Some(cap_fn), Some(begin_fn)) = (self.bops.cap, self.bops.begin) else {
            return false;
        };
        if self.embed.is_null() || n == 0 {
            return false;
        }
        let cap = unsafe { cap_fn(self.bops.ctx) };
        if cap < 2 {
            return false;
        }
        if let Some(ref b) = blk {
            if self.bops.hc_tap.is_none() {
                return false;
            }
            if b.per_position_head && (n > cap || self.bops.head.is_none() || self.head.gpu < 0) {
                return false;
            }
        }
        for l in 0..self.cfg.n_layer {
            let w = &self.layers[l as usize];
            if !w.wq_a.is_present()
                || !w.wq_b.is_present()
                || !w.wkv.is_present()
                || !w.wo_a.is_present()
                || !w.wo_b.is_present()
                || w.attn_sinks.is_null()
            {
                return false;
            }
            if w.wq_a.gpu < 0 || w.wq_b.gpu < 0 || w.wkv.gpu < 0 || w.wo_a.gpu < 0 || w.wo_b.gpu < 0
            {
                return false;
            }
        }

        let prof_on = profiling();
        let mut pt = PhaseTimer::begin(prof_on);
        let e = self.cfg.n_embd;
        let nh = self.cfg.n_head;
        let hc = self.cfg.hc_mult;
        let ac = self.cfg.attn();
        let w_qk = ac.qk_width();
        let rot = self.cfg.rope_dim;
        let qr = self.cfg.q_lora_rank;
        let or = self.cfg.o_lora_rank;
        let ihd = self.cfg.index_head_dim;
        let inh = self.cfg.index_n_heads;
        let ne = self.cfg.n_expert;

        let chunk = cap.min(n);
        if chunk < 2 && n > 1 {
            return false;
        }

        let mut sc_guard = self.scratch.lock();
        let sc = &mut *sc_guard;
        ensure_vec_len(&mut sc.emb, (chunk as usize) * (e as usize));
        ensure_vec_len(&mut sc.sel, self.cfg.n_expert_used as usize);
        ensure_vec_len(&mut sc.sw, self.cfg.n_expert_used as usize);

        let nt = self.cfg.dspark_taps.len() as u32;
        sc.tap_at.clear();
        let mut tap_rows = 0u32;
        if let Some(ref mut b) = blk {
            b.greedy
                .resize(if b.per_position_head { n as usize } else { 0 }, 0);
            b.greedy.fill(0);
            if b.sample {
                b.draws.clear();
                b.draws.resize(n as usize, PosDraw::default());
                if b.query.len() < n as usize {
                    b.query.resize(n as usize, 0xFFFF_FFFF);
                }
                if b.uniforms.len() < 2 * (n as usize) {
                    b.uniforms.resize(2 * (n as usize), 0.5);
                }
            }
            b.tap_rows = 0;
            if nt != 0 && self.dspark.ready() {
                sc.tap_at.resize(self.cfg.n_layer as usize, -1);
                sc.tap_at.fill(-1);
                for i in 0..nt as usize {
                    let t = self.cfg.dspark_taps[i];
                    let at = if self.cfg.v41 { t - 1 } else { t };
                    if at >= 0 && (at as u32) < self.cfg.n_layer {
                        sc.tap_at[at as usize] = i as i32;
                    }
                }
                tap_rows = if b.tap_keep != 0 && b.tap_keep < n {
                    b.tap_keep
                } else {
                    n
                };
                b.tap_pos0 = s.pos + (n - tap_rows);
                b.tap_rows = tap_rows;
            }
        }
        let tap_first = if tap_rows != 0 { n - tap_rows } else { n };

        // V4.1 Decoder SWA Bounded Replay.
        let mut replay_cut = self.cfg.n_layer;
        let mut replay_from = 0u32;
        let mut replay_floor_pos = 0u32;
        let has_vision = vision_overlaps_range(vision, s.pos, n);
        let per_pos_head = blk.as_ref().is_some_and(|b| b.per_position_head);
        if bounded_replay_enabled()
            && self.cfg.v41
            && !per_pos_head
            && !has_vision
            && self.cfg.sliding > 0
            && n > self.cfg.sliding + 128
        {
            let mut cut: i32 = -1;
            for l in 0..self.cfg.n_layer {
                if self.cfg.is_kv_source(l) {
                    cut = l as i32;
                }
            }
            if cut >= 0 {
                for l in (cut as u32 + 1)..self.cfg.n_layer {
                    if self.eng_on
                        && (l as usize) < self.eng_slot.len()
                        && self.eng_slot[l as usize] >= 0
                    {
                        cut = -1;
                        break;
                    }
                }
            }
            if cut >= 0 {
                for &t in &self.cfg.dspark_taps {
                    let at = if self.cfg.v41 { t - 1 } else { t };
                    if at <= cut {
                        cut = -1;
                        break;
                    }
                }
            }
            if cut >= 0 && ((cut as u32) + 1) < self.cfg.n_layer {
                replay_cut = cut as u32;
                replay_from = n - self.cfg.sliding;
                replay_floor_pos = s.pos + replay_from;
            }
        }

        let equal_ubatch = equal_ubatch_enabled();
        let skip_dead_replay_cut = skip_dead_replay_cut_enabled();
        let fold_replay_tail = fold_replay_tail_enabled();
        let can_fold_tail = fold_replay_tail
            && replay_cut < self.cfg.n_layer
            && self.bops.slice_tail.is_some()
            && !has_vision
            && (blk.is_none() || tap_rows <= self.cfg.sliding);

        let sparse_indexer_on = sparse_indexer_enabled();
        let fuse_tap = fuse_hc_tap_enabled();
        let soft_res_bias_cfg = soft_resident_bias_enabled();

        let mut logits_opt = logits;
        let eng_n_layer = self.eng_c.as_ref().map_or(0, |c| c.n_layer);
        let eng_n_cols = self.eng_c.as_ref().map_or(0, |c| c.n_cols);
        let eng_head_dim = self.eng_c.as_ref().map_or(0, |c| c.head_dim);
        let eng_in_dim = eng_n_cols * eng_head_dim;
        let eng_raw_stride = self.eng_t.as_ref().map_or(0, |t| t.raw_mxfp8_stride());
        let mut use_raw_eng = self.eng_on
            && eng_n_layer > 0
            && self.bops.engram_mxfp8.is_some()
            && engram_raw_h2d_enabled()
            && eng_raw_stride > 0
            && eng_in_dim.is_multiple_of(128);
        if use_raw_eng {
            let eng_t = self.eng_t.as_ref().unwrap();
            for i in 0..eng_n_layer as usize {
                let el = self.cfg.engram_layers[i] as u32;
                if !eng_t.has_mxfp8(i as u32)
                    || el >= self.cfg.n_layer
                    || self.layers[el as usize].engram_wkv.quant != AffQuant::Fp8E4M3 as u32
                {
                    use_raw_eng = false;
                    break;
                }
            }
        }
        let async_min_live = if engram_async_dec_enabled() { 1 } else { 64 };

        let init_pos = s.pos;
        let chunk_span = |cur_base: u32| -> (u32, u32, bool) {
            let mut limit = n;
            if replay_cut < self.cfg.n_layer && cur_base < replay_from && !can_fold_tail {
                limit = limit.min(replay_from);
            }
            let g_base = init_pos + cur_base;
            for vis in vision {
                if vis.count > 0 && !vis.embeddings.is_empty() {
                    let v_start = vis.start;
                    let v_end = vis.start + vis.count;
                    if g_base < v_start {
                        limit = limit.min(v_start - init_pos);
                    } else if g_base < v_end {
                        limit = limit.min(v_end - init_pos);
                    }
                }
            }
            let compute_live = |lim: u32| -> u32 {
                if equal_ubatch {
                    let seg = lim - cur_base;
                    let n_chunks = seg.div_ceil(chunk);
                    seg.div_ceil(n_chunks)
                } else {
                    chunk.min(lim - cur_base)
                }
            };
            let mut cur_live = compute_live(limit);
            if replay_cut < self.cfg.n_layer
                && cur_base < replay_from
                && cur_base + cur_live > replay_from
                && cur_base + cur_live < n
            {
                limit = limit.min(replay_from);
                cur_live = compute_live(limit);
            }
            let is_img = vision.iter().any(|vis| {
                vis.count > 0
                    && !vis.embeddings.is_empty()
                    && g_base >= vis.start
                    && g_base < vis.start + vis.count
            });
            (cur_live, limit, is_img)
        };

        // `eng_wait` is dropped before `forward_prefill` returns, syncing any background worker
        // before `sc.next_eng_*` can be reused or dropped by the caller.
        sc.next_eng_ids.clear();
        sc.next_eng_raw.clear();
        sc.next_eng_rows.clear();
        let mut eng_wait = EngramWaitGuard::new();
        let mut prehashed_base: Option<u32> = None;
        let mut prehashed_live: u32 = 0;

        let mut base = 0u32;
        while base < n {
            let (mut live, limit, is_image_chunk) = chunk_span(base);
            let folded_tail =
                can_fold_tail && base < replay_from && base + live == n && limit == n;
            let tail_keep = if folded_tail { n - replay_from } else { 0 };
            let tail_off = if folded_tail { live - tail_keep } else { 0 };
            let live_orig = live;
            let mut base_cur = base;

            {
                let (pp_fn, pp_ctx) = *self.pp.lock();
                if let Some(pp) = pp_fn {
                    unsafe { pp(pp_ctx, base, n) };
                }
            }
            {
                let (pa_fn, pa_ctx) = *self.pa.lock();
                if let Some(pa) = pa_fn {
                    if !unsafe { pa(pa_ctx) } {
                        eng_wait.sync();
                        self.rollback(s, s.pos);
                        if let Some(ref mut b) = blk {
                            b.tap_rows = 0;
                        }
                        return false;
                    }
                }
            }

            let mut pos0 = s.pos;
            let chunk_has_vision = vision.iter().any(|vis| {
                vis.count > 0
                    && !vis.embeddings.is_empty()
                    && pos0 < vis.start + vis.count
                    && pos0 + live > vis.start
            });
            let src_emb = if !self.embed_uva.is_null() {
                self.embed_uva
            } else {
                self.embed
            };
            let eu = e as usize;

            let chunk_ids = &ids[base as usize..(base + live) as usize];
            let mut began = false;
            if !chunk_has_vision
                && live >= uva_embed_min_live()
                && begin_bf16_enabled()
                && begin_ids_uva_enabled()
            {
                if let Some(begin_ids_uva) = self.bops.begin_ids_uva {
                    began = unsafe {
                        begin_ids_uva(self.bops.ctx, live, pos0, chunk_ids.as_ptr(), e, hc)
                    };
                }
            }
            if !began
                && !chunk_has_vision
                && self.bops.begin_bf16.is_some()
                && begin_bf16_enabled()
            {
                ensure_vec_len(&mut sc.emb_bf16, (live as usize) * eu);
                for (b, &tid) in chunk_ids.iter().enumerate() {
                    let row = unsafe {
                        std::slice::from_raw_parts(src_emb.add((tid as usize) * eu), eu)
                    };
                    sc.emb_bf16[b * eu..(b + 1) * eu].copy_from_slice(row);
                }
                if !unsafe {
                    self.bops.begin_bf16.unwrap()(
                        self.bops.ctx,
                        live,
                        pos0,
                        sc.emb_bf16.as_ptr(),
                        e,
                        hc,
                    )
                } {
                    aff_ui::log::fatal(&format!(
                        "fatal: batched prefill refused {live} bf16 tokens at position {pos0}\n"
                    ));
                    std::process::abort();
                }
                began = true;
            }
            if !began {
                let src_p = SendConstPtr(src_emb);
                let gather_row = |b: usize, dst: &mut [f32]| {
                    let g = pos0 + (b as u32);
                    for vis in vision {
                        if vis.count > 0
                            && !vis.embeddings.is_empty()
                            && g >= vis.start
                            && g < vis.start + vis.count
                        {
                            let off = ((g - vis.start) as usize) * eu;
                            dst.copy_from_slice(&vis.embeddings[off..off + eu]);
                            return;
                        }
                    }
                    let row = unsafe {
                        std::slice::from_raw_parts(src_p.get().add((chunk_ids[b] as usize) * eu), eu)
                    };
                    bf16_dequant(row, dst);
                };
                if live >= 64 {
                    sc.emb[..(live as usize) * eu]
                        .par_chunks_exact_mut(eu)
                        .enumerate()
                        .for_each(|(b, dst)| gather_row(b, dst));
                } else {
                    for (b, dst) in sc.emb[..(live as usize) * eu]
                        .chunks_exact_mut(eu)
                        .enumerate()
                    {
                        gather_row(b, dst);
                    }
                }
                if !unsafe { begin_fn(self.bops.ctx, live, pos0, sc.emb.as_ptr(), e, hc) } {
                    aff_ui::log::fatal(&format!(
                        "fatal: batched prefill refused {live} tokens at position {pos0}\n"
                    ));
                    std::process::abort();
                }
            }
            if prof_on {
                pt.record(&mut self.prof.lock().hyper);
            }

            // Engram hashing + async background gather overlap.
            let async_eng = self.eng_on && eng_n_layer > 0 && live_orig >= async_min_live;
            let per_layer_eng = async_eng && engram_async_per_layer_enabled();
            let mut pin_layer_raw: [*mut u8; 8] = [ptr::null_mut(); 8];
            let layer_raw_bytes = (live_orig as usize) * (eng_raw_stride as usize);

            if self.eng_on && eng_n_layer > 0 {
                if prehashed_base == Some(base) && prehashed_live == live_orig && async_eng {
                    prehashed_base = None;
                    std::mem::swap(&mut sc.eng_ids, &mut sc.next_eng_ids);
                    if use_raw_eng {
                        std::mem::swap(&mut sc.eng_raw, &mut sc.next_eng_raw);
                    } else {
                        std::mem::swap(&mut sc.eng_rows, &mut sc.next_eng_rows);
                    }
                } else {
                    eng_wait.sync();
                    prehashed_base = None;
                    let eng_c = self.eng_c.as_ref().unwrap();
                    let eng_t = self.eng_t.as_ref().unwrap();
                    if !s.eng_h.ready() {
                        s.eng_h.init(Arc::clone(eng_c), 0);
                    }
                    let ids_need =
                        (live_orig as usize) * (eng_n_layer as usize) * (eng_n_cols as usize);
                    sc.eng_ids.resize(ids_need, 0);
                    let mut raw0_ptr = ptr::null_mut();
                    let mut need_fallback_raw = false;
                    if use_raw_eng {
                        if per_layer_eng {
                            let claim_lim = (eng_n_layer as usize).min(pin_layer_raw.len());
                            for si in 0..claim_lim {
                                let claimed = self
                                    .bops
                                    .engram_stage_claim
                                    .map(|f| unsafe { f(self.bops.ctx, layer_raw_bytes, si) })
                                    .unwrap_or(ptr::null_mut());
                                let dup = !claimed.is_null()
                                    && pin_layer_raw[..si].contains(&claimed);
                                if !claimed.is_null() && !dup {
                                    pin_layer_raw[si] = claimed;
                                } else {
                                    need_fallback_raw = true;
                                }
                            }
                            if (eng_n_layer as usize) > pin_layer_raw.len() {
                                need_fallback_raw = true;
                            }
                            if need_fallback_raw {
                                sc.eng_raw.resize(
                                    (eng_n_layer as usize) * layer_raw_bytes,
                                    0,
                                );
                            }
                            raw0_ptr = if !pin_layer_raw[0].is_null() {
                                pin_layer_raw[0]
                            } else {
                                sc.eng_raw.as_mut_ptr()
                            };
                        } else {
                            let claimed = if async_eng {
                                self.bops
                                    .engram_stage_claim
                                    .map(|f| unsafe { f(self.bops.ctx, layer_raw_bytes, 0) })
                                    .unwrap_or(ptr::null_mut())
                            } else {
                                ptr::null_mut()
                            };
                            if !claimed.is_null() {
                                pin_layer_raw[0] = claimed;
                                raw0_ptr = claimed;
                            } else {
                                sc.eng_raw.resize(
                                    (eng_n_layer as usize) * layer_raw_bytes,
                                    0,
                                );
                                raw0_ptr = sc.eng_raw.as_mut_ptr();
                            }
                        }
                    } else {
                        sc.eng_rows.resize(
                            (eng_n_layer as usize) * (live_orig as usize) * (eng_in_dim as usize),
                            0.0,
                        );
                    }
                    let alive_opt = if is_image_chunk {
                        ensure_vec_len(&mut sc.eng_alive, live_orig as usize);
                        sc.eng_alive[..live_orig as usize].fill(0);
                        Some(&sc.eng_alive[..live_orig as usize])
                    } else {
                        None
                    };
                    if let Some(bg) = self.eng_bg.get() {
                        if dspark_engram_overlap_enabled() {
                            bg.wait();
                        }
                    }
                    let nl = eng_n_layer as usize;
                    let nc = eng_n_cols as usize;
                    let lo = live_orig as usize;
                    let rstride = eng_raw_stride as usize;
                    let idim = eng_in_dim as usize;
                    let mut t_start = 0usize;
                    if dspark_engram_overlap_enabled() && !is_image_chunk && pos0 > 0 && lo > 0 {
                        let prev_h = s.eng_h.peek_prev_hash(pos0 as u64);
                        let mut slot = self.eng_row0.lock();
                        if slot.valid
                            && slot.token_id == ids[base as usize]
                            && slot.pos0 == pos0
                            && prev_h == Some(slot.prev_hash)
                            && slot.use_raw == use_raw_eng
                            && slot.nl == nl
                            && slot.nc == nc
                            && slot.rstride == rstride
                            && slot.idim == idim
                        {
                            slot.valid = false;
                            if use_raw_eng {
                                for si in 0..nl {
                                    let dst_base = if per_layer_eng
                                        && si < pin_layer_raw.len()
                                        && !pin_layer_raw[si].is_null()
                                    {
                                        pin_layer_raw[si]
                                    } else if !per_layer_eng && si == 0 && !raw0_ptr.is_null() {
                                        raw0_ptr
                                    } else {
                                        unsafe { sc.eng_raw.as_mut_ptr().add(si * lo * rstride) }
                                    };
                                    unsafe {
                                        ptr::copy_nonoverlapping(
                                            slot.raw.as_ptr().add(si * rstride),
                                            dst_base,
                                            rstride,
                                        );
                                    }
                                }
                            } else {
                                for si in 0..nl {
                                    unsafe {
                                        ptr::copy_nonoverlapping(
                                            slot.rows.as_ptr().add(si * idim),
                                            sc.eng_rows.as_mut_ptr().add(si * lo * idim),
                                            idim,
                                        );
                                    }
                                }
                            }
                            t_start = 1;
                        } else {
                            slot.valid = false;
                        }
                    }

                    s.eng_h.push(
                        &ids[base as usize..(base + live_orig) as usize],
                        pos0 as u64,
                        &mut sc.eng_ids,
                        alive_opt,
                    );

                    if t_start >= lo {
                        // Row 0 already staged during DSpark draft; no further tokens to gather.
                    } else if !async_eng {
                        if use_raw_eng {
                            for i in 0..nl {
                                let start = (t_start * nl + i) * nc;
                                let id_len = (lo - 1 - t_start) * nl * nc + nc;
                                let dst_off = (i * lo + t_start) * rstride;
                                eng_t.gather_mxfp8_strided(
                                    &sc.eng_ids[start..start + id_len],
                                    nl * nc,
                                    i,
                                    lo - t_start,
                                    &mut sc.eng_raw[dst_off..dst_off + (lo - t_start) * rstride],
                                );
                            }
                        } else {
                            for i in 0..nl {
                                for t in t_start..lo {
                                    let id_off = (t * nl + i) * nc;
                                    let idp = &sc.eng_ids[id_off..id_off + nc];
                                    let dst_off = (i * lo + t) * idim;
                                    eng_t.gather(
                                        i as u32,
                                        idp,
                                        &mut sc.eng_rows[dst_off..dst_off + idim],
                                    );
                                }
                            }
                        }
                    } else if per_layer_eng {
                        let bg = self.eng_bg.get_or_init(EngramBgWorker::new);
                        let raw_send = [
                            SendPtr(pin_layer_raw[0]),
                            SendPtr(pin_layer_raw[1]),
                            SendPtr(pin_layer_raw[2]),
                            SendPtr(pin_layer_raw[3]),
                            SendPtr(pin_layer_raw[4]),
                            SendPtr(pin_layer_raw[5]),
                            SendPtr(pin_layer_raw[6]),
                            SendPtr(pin_layer_raw[7]),
                        ];
                        launch_engram_chunk(
                            bg,
                            Arc::clone(eng_t),
                            SendConstPtr(sc.eng_ids.as_ptr()),
                            raw_send,
                            SendPtr(if need_fallback_raw {
                                sc.eng_raw.as_mut_ptr()
                            } else {
                                ptr::null_mut()
                            }),
                            SendPtr(sc.eng_rows.as_mut_ptr()),
                            nl,
                            nc,
                            lo,
                            t_start,
                            rstride,
                            idim,
                            use_raw_eng,
                        );
                        eng_wait.arm(bg);
                    } else if t_start == 0 {
                        let bg = self.eng_bg.get_or_init(EngramBgWorker::new);
                        launch_engram_layer(
                            bg,
                            Arc::clone(eng_t),
                            SendConstPtr(sc.eng_ids.as_ptr()),
                            SendPtr(raw0_ptr),
                            SendPtr(sc.eng_rows.as_mut_ptr()),
                            0,
                            nl,
                            nc,
                            lo,
                            rstride,
                            idim,
                            use_raw_eng,
                        );
                        eng_wait.arm(bg);
                    } else {
                        // Single-layer-at-a-time legacy fallback with row 0 hit: gather remaining tail cleanly.
                        if use_raw_eng {
                            let start = (t_start * nl) * nc;
                            let id_len = (lo - 1 - t_start) * nl * nc + nc;
                            let dst_base = if !raw0_ptr.is_null() {
                                raw0_ptr
                            } else {
                                sc.eng_raw.as_mut_ptr()
                            };
                            let dst_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    dst_base.add(t_start * rstride),
                                    (lo - t_start) * rstride,
                                )
                            };
                            eng_t.gather_mxfp8_strided(
                                &sc.eng_ids[start..start + id_len],
                                nl * nc,
                                0,
                                lo - t_start,
                                dst_slice,
                            );
                        } else {
                            for t in t_start..lo {
                                let id_off = (t * nl) * nc;
                                let idp = &sc.eng_ids[id_off..id_off + nc];
                                let dst_off = t * idim;
                                eng_t.gather(
                                    0,
                                    idp,
                                    &mut sc.eng_rows[dst_off..dst_off + idim],
                                );
                            }
                        }
                    }
                }
            }

            let early_replay_chunk =
                !folded_tail && (replay_cut < self.cfg.n_layer && base + live <= replay_from);
            let layer_limit = if early_replay_chunk {
                replay_cut + 1
            } else {
                self.cfg.n_layer
            };

            for l in 0..layer_limit {
                let w = &self.layers[l as usize];

                // Engram before block.
                if self.eng_on && self.eng_slot[l as usize] >= 0 && self.bops.engram.is_some() {
                    let i = self.eng_slot[l as usize] as u32;
                    if per_layer_eng {
                        // Wait per Engram layer (with `tile0_done` readiness check on layer 0)
                        // instead of blocking the entire chunk on `eng_wait.sync()`.
                        if i == 0 {
                            eng_wait.wait_tile0();
                        }
                        eng_wait.wait_layer(i);
                    } else if async_eng {
                        eng_wait.sync();
                    }
                    let eng_tok_off = (i as usize) * (live_orig as usize)
                        + ((live_orig - live) as usize);
                    let eng_ok = if use_raw_eng {
                        let ptr_raw = if (i as usize) < pin_layer_raw.len()
                            && !pin_layer_raw[i as usize].is_null()
                        {
                            unsafe {
                                pin_layer_raw[i as usize].add(
                                    ((live_orig - live) as usize) * (eng_raw_stride as usize),
                                )
                            }
                        } else {
                            unsafe {
                                sc.eng_raw
                                    .as_ptr()
                                    .add(eng_tok_off * (eng_raw_stride as usize))
                            }
                        };
                        unsafe {
                            self.bops.engram_mxfp8.unwrap()(
                                self.bops.ctx,
                                w.engram_wkv.gpu,
                                self.eng_qk[l as usize],
                                ptr_raw,
                                live,
                                eng_in_dim,
                                e,
                                hc,
                                self.cfg.rms_eps,
                            )
                        }
                    } else {
                        let ptr_rows = unsafe {
                            sc.eng_rows
                                .as_ptr()
                                .add(eng_tok_off * (eng_in_dim as usize))
                        };
                        unsafe {
                            self.bops.engram.unwrap()(
                                self.bops.ctx,
                                w.engram_wkv.gpu,
                                self.eng_qk[l as usize],
                                ptr_rows,
                                live,
                                eng_in_dim,
                                e,
                                hc,
                                self.cfg.rms_eps,
                            )
                        }
                    };
                    if !eng_ok {
                        aff_ui::log::fatal(&format!(
                            "fatal: engram refused at layer {l} in batched prefill — this write is part of the model, not an optimisation\n"
                        ));
                        std::process::abort();
                    }
                    if async_eng && !per_layer_eng && i + 1 < eng_n_layer {
                        let next_si = (i + 1) as usize;
                        let next_raw_ptr = if use_raw_eng {
                            let claimed = if next_si < pin_layer_raw.len() {
                                self.bops
                                    .engram_stage_claim
                                    .map(|f| unsafe { f(self.bops.ctx, layer_raw_bytes, next_si) })
                                    .unwrap_or(ptr::null_mut())
                            } else {
                                ptr::null_mut()
                            };
                            if !claimed.is_null() {
                                pin_layer_raw[next_si] = claimed;
                                claimed
                            } else {
                                sc.eng_raw.resize(
                                    (eng_n_layer as usize) * layer_raw_bytes,
                                    0,
                                );
                                unsafe { sc.eng_raw.as_mut_ptr().add(next_si * layer_raw_bytes) }
                            }
                        } else {
                            ptr::null_mut()
                        };
                        let bg = self.eng_bg.get_or_init(EngramBgWorker::new);
                        launch_engram_layer(
                            bg,
                            Arc::clone(self.eng_t.as_ref().unwrap()),
                            SendConstPtr(sc.eng_ids.as_ptr()),
                            SendPtr(next_raw_ptr),
                            SendPtr(sc.eng_rows.as_mut_ptr()),
                            next_si,
                            eng_n_layer as usize,
                            eng_n_cols as usize,
                            live_orig as usize,
                            eng_raw_stride as usize,
                            eng_in_dim as usize,
                            use_raw_eng,
                        );
                        eng_wait.arm(bg);
                    } else if async_eng && i + 1 == eng_n_layer && base + live_orig < n {
                        eng_wait.sync();
                        let next_base = base + live_orig;
                        let (next_live_orig, _, next_is_img) = chunk_span(next_base);
                        if next_live_orig >= async_min_live && next_live_orig > 0 {
                            let eng_t = self.eng_t.as_ref().unwrap();
                            let ids_need = (next_live_orig as usize)
                                * (eng_n_layer as usize)
                                * (eng_n_cols as usize);
                            sc.next_eng_ids.resize(ids_need, 0);
                            if use_raw_eng {
                                sc.next_eng_raw.resize(
                                    (eng_n_layer as usize)
                                        * (next_live_orig as usize)
                                        * (eng_raw_stride as usize),
                                    0,
                                );
                            } else {
                                sc.next_eng_rows.resize(
                                    (eng_n_layer as usize)
                                        * (next_live_orig as usize)
                                        * (eng_in_dim as usize),
                                    0.0,
                                );
                            }
                            let next_alive_opt = if next_is_img {
                                ensure_vec_len(&mut sc.eng_alive, next_live_orig as usize);
                                sc.eng_alive[..next_live_orig as usize].fill(0);
                                Some(&sc.eng_alive[..next_live_orig as usize])
                            } else {
                                None
                            };
                            s.eng_h.push(
                                &ids[next_base as usize..(next_base + next_live_orig) as usize],
                                (pos0 + live_orig) as u64,
                                &mut sc.next_eng_ids,
                                next_alive_opt,
                            );
                            let bg = self.eng_bg.get_or_init(EngramBgWorker::new);
                            if per_layer_eng {
                                launch_engram_chunk(
                                    bg,
                                    Arc::clone(eng_t),
                                    SendConstPtr(sc.next_eng_ids.as_ptr()),
                                    [SendPtr(ptr::null_mut()); 8],
                                    SendPtr(sc.next_eng_raw.as_mut_ptr()),
                                    SendPtr(sc.next_eng_rows.as_mut_ptr()),
                                    eng_n_layer as usize,
                                    eng_n_cols as usize,
                                    next_live_orig as usize,
                                    0,
                                    eng_raw_stride as usize,
                                    eng_in_dim as usize,
                                    use_raw_eng,
                                );
                            } else {
                                launch_engram_layer(
                                    bg,
                                    Arc::clone(eng_t),
                                    SendConstPtr(sc.next_eng_ids.as_ptr()),
                                    SendPtr(sc.next_eng_raw.as_mut_ptr()),
                                    SendPtr(sc.next_eng_rows.as_mut_ptr()),
                                    0,
                                    eng_n_layer as usize,
                                    eng_n_cols as usize,
                                    next_live_orig as usize,
                                    eng_raw_stride as usize,
                                    eng_in_dim as usize,
                                    use_raw_eng,
                                );
                            }
                            eng_wait.arm(bg);
                            prehashed_base = Some(next_base);
                            prehashed_live = next_live_orig;
                        }
                    }
                }

                let st_n_comp_init = s.layer[l as usize].n_comp;
                let st_n_idx_init = s.layer[l as usize].n_idx_comp;
                let st_comp_rows = s.layer[l as usize].comp_rows;

                let skip_short_seq = sparse_indexer_on
                    && indexer_short_seq_skip(pos0 + live, self.cfg.index_topk);
                let idx_may_run = !skip_short_seq
                    && w.ratio != 0
                    && self.cfg.is_index_source(l)
                    && w.idx_wq_b.is_present()
                    && self.cfg.index_topk < st_n_comp_init + live / w.ratio + 1;

                if skip_dead_replay_cut && early_replay_chunk && l == replay_cut {
                    if !unsafe {
                        self.bops.hc_pre.unwrap()(
                            self.bops.ctx,
                            w.hc_attn_fn.gpu,
                            w.hc_attn_scale_gpu,
                            w.hc_attn_base_gpu,
                            w.attn_norm_gpu,
                            e,
                            hc,
                            self.cfg.hc_sinkhorn_iters,
                            self.cfg.hc_eps,
                            self.cfg.rms_eps,
                            ptr::null_mut(),
                        )
                    } {
                        return false;
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().hyper);
                    }

                    let need_raw_kv = (base as u64) + (live as u64) + (self.cfg.sliding as u64)
                        > (replay_from as u64);
                    let mut replay_kv_committed = false;
                    if need_raw_kv {
                        let rd = rope_derive(&w.rope, rot);
                        let tok_start = live.saturating_sub(self.cfg.sliding);
                        let tok_count = live - tok_start;
                        let used_kv_tail = if let Some(attn_kv_tail) = self.bops.attn_kv_tail {
                            if unsafe {
                                attn_kv_tail(
                                    self.bops.ctx,
                                    w.wkv.gpu,
                                    w.kv_norm_gpu,
                                    tok_start,
                                    tok_count,
                                    e as u64,
                                    w_qk,
                                    rot,
                                    rd,
                                    self.cfg.rms_eps,
                                )
                            } {
                                if prof_on {
                                    pt.record(&mut self.prof.lock().attn_proj);
                                }
                                let mut g0 = 0u32;
                                while g0 < tok_count {
                                    let gn = K_ATTN_BATCH.min(tok_count - g0);
                                    if !unsafe {
                                        self.bops.kv_commit.unwrap()(
                                            self.bops.ctx,
                                            l,
                                            g0,
                                            gn,
                                            pos0 + tok_start + g0,
                                            w_qk,
                                            rot,
                                        )
                                    } {
                                        return false;
                                    }
                                    g0 += K_ATTN_BATCH;
                                }
                                if prof_on {
                                    pt.record(&mut self.prof.lock().attention);
                                }
                                replay_kv_committed = true;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !used_kv_tail {
                            if !unsafe {
                                self.bops.attn_qkv.unwrap()(
                                    self.bops.ctx,
                                    w.wq_a.gpu,
                                    w.wq_b.gpu,
                                    w.q_norm_gpu,
                                    w.wkv.gpu,
                                    w.kv_norm_gpu,
                                    e as u64,
                                    qr as u64,
                                    nh,
                                    w_qk,
                                    rot,
                                    rd,
                                    self.cfg.rms_eps,
                                    ptr::null_mut(),
                                    true,
                                )
                            } {
                                return false;
                            }
                            if prof_on {
                                pt.record(&mut self.prof.lock().attn_proj);
                            }
                        }
                    }

                    let has_idx = if self.cfg.v41 {
                        self.cfg.is_kv_source(l) && w.idx_wk.is_present() && !w.idx_k_norm.is_null()
                    } else {
                        w.ratio == 4 && w.idx_comp_wkv.is_present() && w.idx_comp_wgate.is_present()
                    };
                    let dev_comp = self.bops.compress.is_some()
                        && w.ratio != 0
                        && w.comp_wkv.is_present()
                        && (w.comp_wgate.is_present() || self.cfg.v41)
                        && self.cfg.is_kv_source(l);
                    let mut n_out = 0u32;
                    if w.ratio != 0 {
                        for b in 0..live {
                            if (pos0 + b + 1).is_multiple_of(w.ratio)
                                && (st_n_comp_init as u64) + (n_out as u64) + 1 <= st_comp_rows
                            {
                                n_out += 1;
                            }
                        }
                    }
                    if dev_comp {
                        let mut ca = CompressArgs {
                            layer: l,
                            n: live,
                            pos0,
                            ratio: w.ratio,
                            n_out,
                            h_kv: w.comp_wkv.gpu,
                            h_sc: w.comp_wgate.gpu,
                            h_iproj: -1,
                            ape: w.comp_ape,
                            norm: w.comp_norm,
                            iape: w.idx_comp_ape,
                            inorm: w.idx_comp_norm,
                            width: w_qk,
                            idx_dim: ihd,
                            n_embd: e,
                            n_rot: K_COMPRESSOR_ROT,
                            rope: rope_derive(&w.rope, K_COMPRESSOR_ROT),
                            slot0: st_n_comp_init,
                            idx_slot0: st_n_idx_init,
                            idx_heads: 0,
                            iscale: 1.0 / ((ihd * inh) as f32).sqrt(),
                            eps: self.cfg.rms_eps,
                            ..CompressArgs::default()
                        };
                        if has_idx && self.cfg.v41 {
                            ca.h_idx_wk = w.idx_wk.gpu;
                            ca.idx_k_norm = w.idx_k_norm;
                        } else if has_idx {
                            ca.h_ikv = w.idx_comp_wkv.gpu;
                            ca.h_isc = w.idx_comp_wgate.gpu;
                        }
                        if !unsafe { self.bops.compress.unwrap()(self.bops.ctx, &ca) } {
                            return false;
                        }
                    } else if w.ratio != 0 && self.cfg.is_kv_source(l) {
                        aff_ui::log::fatal(&format!(
                            "fatal: layer {l} has a compressor and the device cannot run it\n"
                        ));
                        std::process::abort();
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().compressor);
                    }

                    if need_raw_kv && !replay_kv_committed {
                        let mut g0 = 0u32;
                        while g0 < live {
                            let gn = K_ATTN_BATCH.min(live - g0);
                            if !unsafe {
                                self.bops.kv_commit.unwrap()(
                                    self.bops.ctx,
                                    l,
                                    g0,
                                    gn,
                                    pos0 + g0,
                                    w_qk,
                                    rot,
                                )
                            } {
                                return false;
                            }
                            g0 += K_ATTN_BATCH;
                        }
                        if prof_on {
                            pt.record(&mut self.prof.lock().attention);
                        }
                    }

                    let n_comp_end = st_n_comp_init + n_out;
                    let shares_kv = w.ratio != 0 && w.kv_owner != l;
                    let owner_n_comp = s.layer[w.kv_owner as usize].n_comp;
                    let st = &mut s.layer[l as usize];
                    advance_raw_window(st, live, self.cfg.sliding);
                    for b in 0..live {
                        let pos = pos0 + b;
                        if dev_comp {
                            if (pos + 1).is_multiple_of(w.ratio) && st.n_comp < n_comp_end {
                                st.n_comp += 1;
                                if has_idx {
                                    st.n_idx_comp += 1;
                                }
                            }
                        } else if shares_kv
                            && (pos + 1).is_multiple_of(w.ratio)
                            && st.n_comp < owner_n_comp
                        {
                            if self.cfg.v41 {
                                st.n_idx_comp += 1;
                            }
                            st.n_comp += 1;
                        }
                    }
                    break;
                }

                if !unsafe {
                    self.bops.hc_pre.unwrap()(
                        self.bops.ctx,
                        w.hc_attn_fn.gpu,
                        w.hc_attn_scale_gpu,
                        w.hc_attn_base_gpu,
                        w.attn_norm_gpu,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                        ptr::null_mut(),
                    )
                } {
                    return false;
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().hyper);
                }

                let rd = rope_derive(&w.rope, rot);
                let can_split_tail = folded_tail
                    && l == replay_cut
                    && self.bops.attn_kv_tail.is_some()
                    && self.bops.attn_q_only.is_some()
                    && self.bops.slice_tail_ex.is_some();
                if !can_split_tail {
                    if !unsafe {
                        self.bops.attn_qkv.unwrap()(
                            self.bops.ctx,
                            w.wq_a.gpu,
                            w.wq_b.gpu,
                            w.q_norm_gpu,
                            w.wkv.gpu,
                            w.kv_norm_gpu,
                            e as u64,
                            qr as u64,
                            nh,
                            w_qk,
                            rot,
                            rd,
                            self.cfg.rms_eps,
                            ptr::null_mut(),
                            true,
                        )
                    } {
                        return false;
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().attn_proj);
                    }
                }

                let has_idx = if self.cfg.v41 {
                    self.cfg.is_kv_source(l) && w.idx_wk.is_present() && !w.idx_k_norm.is_null()
                } else {
                    w.ratio == 4 && w.idx_comp_wkv.is_present() && w.idx_comp_wgate.is_present()
                };
                let dev_comp = self.bops.compress.is_some()
                    && w.ratio != 0
                    && w.comp_wkv.is_present()
                    && (w.comp_wgate.is_present() || self.cfg.v41)
                    && self.cfg.is_kv_source(l);
                let mut n_out = 0u32;
                if w.ratio != 0 {
                    for b in 0..live {
                        if (pos0 + b + 1).is_multiple_of(w.ratio)
                            && (st_n_comp_init as u64) + (n_out as u64) + 1 <= st_comp_rows
                        {
                            n_out += 1;
                        }
                    }
                }
                if dev_comp {
                    let h_iproj = if !self.cfg.v41 && has_idx && idx_may_run && w.idx_proj.is_present()
                    {
                        w.idx_proj.gpu
                    } else {
                        -1
                    };
                    let mut ca = CompressArgs {
                        layer: l,
                        n: live,
                        pos0,
                        ratio: w.ratio,
                        n_out,
                        h_kv: w.comp_wkv.gpu,
                        h_sc: w.comp_wgate.gpu,
                        h_iproj,
                        ape: w.comp_ape,
                        norm: w.comp_norm,
                        iape: w.idx_comp_ape,
                        inorm: w.idx_comp_norm,
                        width: w_qk,
                        idx_dim: ihd,
                        n_embd: e,
                        n_rot: K_COMPRESSOR_ROT,
                        rope: rope_derive(&w.rope, K_COMPRESSOR_ROT),
                        slot0: st_n_comp_init,
                        idx_slot0: st_n_idx_init,
                        idx_heads: if h_iproj >= 0 { inh } else { 0 },
                        iscale: 1.0 / ((ihd * inh) as f32).sqrt(),
                        eps: self.cfg.rms_eps,
                        ..CompressArgs::default()
                    };
                    if has_idx && self.cfg.v41 {
                        ca.h_idx_wk = w.idx_wk.gpu;
                        ca.idx_k_norm = w.idx_k_norm;
                    } else if has_idx {
                        ca.h_ikv = w.idx_comp_wkv.gpu;
                        ca.h_isc = w.idx_comp_wgate.gpu;
                    }
                    if !unsafe { self.bops.compress.unwrap()(self.bops.ctx, &ca) } {
                        return false;
                    }
                } else if w.ratio != 0 && self.cfg.is_kv_source(l) {
                    aff_ui::log::fatal(&format!(
                        "fatal: layer {l} has a compressor and the device cannot run it\n"
                    ));
                    std::process::abort();
                }

                let n_comp_end = st_n_comp_init + n_out;
                let shares_kv = w.ratio != 0 && w.kv_owner != l;
                let mut sliced_here = false;
                if folded_tail && l == replay_cut {
                    let mut used_split_tail = false;
                    if can_split_tail {
                        let kv_tok_start = tail_off.saturating_sub(self.cfg.sliding);
                        let kv_tok_count = live_orig - kv_tok_start;
                        if unsafe {
                            self.bops.attn_kv_tail.unwrap()(
                                self.bops.ctx,
                                w.wkv.gpu,
                                w.kv_norm_gpu,
                                kv_tok_start,
                                kv_tok_count,
                                e as u64,
                                w_qk,
                                rot,
                                rd,
                                self.cfg.rms_eps,
                            )
                        } {
                            let mut g0 = 0u32;
                            while g0 < kv_tok_count {
                                let gn = K_ATTN_BATCH.min(kv_tok_count - g0);
                                if !unsafe {
                                    self.bops.kv_commit.unwrap()(
                                        self.bops.ctx,
                                        l,
                                        g0,
                                        gn,
                                        pos0 + kv_tok_start + g0,
                                        w_qk,
                                        rot,
                                    )
                                } {
                                    return false;
                                }
                                g0 += K_ATTN_BATCH;
                            }
                            used_split_tail = true;
                        } else if !unsafe {
                            self.bops.attn_qkv.unwrap()(
                                self.bops.ctx,
                                w.wq_a.gpu,
                                w.wq_b.gpu,
                                w.q_norm_gpu,
                                w.wkv.gpu,
                                w.kv_norm_gpu,
                                e as u64,
                                qr as u64,
                                nh,
                                w_qk,
                                rot,
                                rd,
                                self.cfg.rms_eps,
                                ptr::null_mut(),
                                true,
                            )
                        } {
                            return false;
                        }
                    }
                    if !used_split_tail {
                        let mut g0 = 0u32;
                        while g0 < live_orig {
                            let gn = K_ATTN_BATCH.min(live_orig - g0);
                            if !unsafe {
                                self.bops.kv_commit.unwrap()(
                                    self.bops.ctx,
                                    l,
                                    g0,
                                    gn,
                                    pos0 + g0,
                                    w_qk,
                                    rot,
                                )
                            } {
                                return false;
                            }
                            g0 += K_ATTN_BATCH;
                        }
                    }
                    let owner_nc = s.layer[w.kv_owner as usize].n_comp;
                    {
                        let st = &mut s.layer[l as usize];
                        advance_raw_window(st, tail_off, self.cfg.sliding);
                        for b in 0..tail_off {
                            let pos = pos0 + b;
                            if dev_comp {
                                if (pos + 1).is_multiple_of(w.ratio) && st.n_comp < n_comp_end {
                                    st.n_comp += 1;
                                    if has_idx {
                                        st.n_idx_comp += 1;
                                    }
                                }
                            } else if shares_kv
                                && (pos + 1).is_multiple_of(w.ratio)
                                && st.n_comp < owner_nc
                            {
                                if self.cfg.v41 {
                                    st.n_idx_comp += 1;
                                }
                                st.n_comp += 1;
                            }
                        }
                    }
                    for ls in (replay_cut + 1)..self.cfg.n_layer {
                        let r_skip = self.layers[ls as usize].ratio;
                        let kw_skip = self.layers[ls as usize].kv_owner;
                        let owner_nc_s = s.layer[kw_skip as usize].n_comp;
                        let st_skip = &mut s.layer[ls as usize];
                        advance_raw_window(st_skip, tail_off, self.cfg.sliding);
                        for b in 0..tail_off {
                            let pos = pos0 + b;
                            if r_skip != 0
                                && kw_skip != ls
                                && (pos + 1).is_multiple_of(r_skip)
                                && st_skip.n_comp < owner_nc_s
                            {
                                if self.cfg.v41 {
                                    st_skip.n_idx_comp += 1;
                                }
                                st_skip.n_comp += 1;
                            }
                        }
                    }
                    if used_split_tail {
                        if !unsafe {
                            self.bops.slice_tail_ex.unwrap()(
                                self.bops.ctx,
                                tail_off,
                                tail_keep,
                                e,
                                hc,
                                nh,
                                w_qk,
                                qr,
                                true,
                            )
                        } {
                            return false;
                        }
                        live = tail_keep;
                        pos0 += tail_off;
                        base_cur += tail_off;
                        sliced_here = true;
                        if !unsafe {
                            self.bops.attn_q_only.unwrap()(
                                self.bops.ctx,
                                w.wq_a.gpu,
                                w.wq_b.gpu,
                                w.q_norm_gpu,
                                e as u64,
                                qr as u64,
                                nh,
                                w_qk,
                                rot,
                                rd,
                                self.cfg.rms_eps,
                                true,
                            )
                        } && !unsafe {
                            self.bops.attn_qkv.unwrap()(
                                self.bops.ctx,
                                w.wq_a.gpu,
                                w.wq_b.gpu,
                                w.q_norm_gpu,
                                w.wkv.gpu,
                                w.kv_norm_gpu,
                                e as u64,
                                qr as u64,
                                nh,
                                w_qk,
                                rot,
                                rd,
                                self.cfg.rms_eps,
                                ptr::null_mut(),
                                true,
                            )
                        } {
                            return false;
                        }
                    } else {
                        if !unsafe {
                            self.bops.slice_tail.unwrap()(
                                self.bops.ctx,
                                tail_off,
                                tail_keep,
                                e,
                                hc,
                                nh,
                                w_qk,
                                qr,
                            )
                        } {
                            return false;
                        }
                        live = tail_keep;
                        pos0 += tail_off;
                        base_cur += tail_off;
                        sliced_here = true;
                        if !unsafe {
                            self.bops.attn_qkv.unwrap()(
                                self.bops.ctx,
                                w.wq_a.gpu,
                                w.wq_b.gpu,
                                w.q_norm_gpu,
                                w.wkv.gpu,
                                w.kv_norm_gpu,
                                e as u64,
                                qr as u64,
                                nh,
                                w_qk,
                                rot,
                                rd,
                                self.cfg.rms_eps,
                                ptr::null_mut(),
                                true,
                            )
                        } {
                            return false;
                        }
                    }
                }

                if idx_may_run {
                    let h = w.idx_wq_b.gpu;
                    let r = (inh as u64) * (ihd as u64);
                    if let Some(iq) = self.bops.indexer_q {
                        let hp = if self.cfg.v41 && w.idx_proj.is_present() {
                            w.idx_proj.gpu
                        } else {
                            -1
                        };
                        if !unsafe {
                            iq(
                                self.bops.ctx,
                                h,
                                r,
                                qr as u64,
                                inh,
                                ihd,
                                hp,
                                e as u64,
                                1.0 / ((ihd * inh) as f32).sqrt(),
                            )
                        } {
                            return false;
                        }
                    } else if let Some(mv_host) = self.bops.mv_host {
                        ensure_vec_len(&mut sc.iqb, (live as usize) * (inh as usize) * (ihd as usize));
                        let mut y = sc.iqb.as_mut_ptr();
                        if !unsafe { mv_host(self.bops.ctx, 1, &h, &r, qr as u64, 1, &mut y) } {
                            return false;
                        }
                    }
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().compressor);
                }

                let kq = 1.0 / (w_qk as f32).sqrt();
                let mstride = st_comp_rows as u32;
                ensure_vec_len(&mut sc.ncompb, live as usize);
                sc.ncompb[..live as usize].fill(0);
                let mut idx_run = false;
                let mut idx_keys = 0u32;

                let chunk_meta = build_indexer_chunk_metadata(
                    pos0,
                    live,
                    w.ratio,
                    s.layer[l as usize].n_comp,
                    n_comp_end,
                    w.kv_owner,
                    self.idx_owner[l as usize],
                    K_ATTN_BATCH,
                    sparse_indexer_on,
                    self.cfg.index_topk,
                );
                    let owner_nc_after = s.layer[w.kv_owner as usize].n_comp;
                {
                    let st = &mut s.layer[l as usize];
                    advance_raw_window(st, live, self.cfg.sliding);
                    for b in 0..live {
                        let pos = pos0 + b;
                        if dev_comp {
                            if (pos + 1).is_multiple_of(w.ratio) && st.n_comp < n_comp_end {
                                st.n_comp += 1;
                                if has_idx {
                                    st.n_idx_comp += 1;
                                }
                            }
                        } else if shares_kv
                            && (pos + 1).is_multiple_of(w.ratio)
                            && st.n_comp < owner_nc_after
                        {
                            if self.cfg.v41 {
                                st.n_idx_comp += 1;
                            }
                            st.n_comp += 1;
                        }
                        sc.ncompb[b as usize] = st.n_comp;
                        if idx_may_run && st.n_comp != 0 {
                            if st.n_comp > mstride {
                                return false;
                            }
                            idx_keys = st.n_idx_comp.min(st.n_comp);
                            idx_run = true;
                        }
                    }
                }
                if idx_run {
                    let mut ia = IndexArgs {
                        layer: l,
                        n: live,
                        n_comp: sc.ncompb.as_ptr(),
                        h_wq_b: w.idx_wq_b.gpu,
                        qr: qr as u64,
                        n_head: inh,
                        dim: ihd,
                        n_keys: idx_keys,
                        topk: self.cfg.index_topk,
                        pos0,
                        n_rot: rot,
                        rope: rope_derive(&w.rope, rot),
                        hadamard: !self.cfg.v41,
                        ..IndexArgs::default()
                    };
                    if self.cfg.v41 {
                        ia.cand_source = self.cfg.candidate_source_layer;
                        ia.cand_topk_blocks = self.cfg.candidate_topk_blocks;
                        ia.cand_block = self.cfg.candidate_block;
                    }
                    if !unsafe { self.bops.indexer.unwrap()(self.bops.ctx, &ia) } {
                        return false;
                    }
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().indexer);
                }

                let raw_floor = if replay_cut < self.cfg.n_layer && l > replay_cut {
                    replay_floor_pos
                } else {
                    0
                };
                // Every layer (including shares_kv consumers where w.kv_owner != l) owns a raw KV
                // ring of size sliding + K_ATTN_BATCH - 1, so only un-slice attend() when either
                // kv_commit already ran before slice_tail (!has_kv_commit) or the committed span
                // cannot lap unread raw sliding-window slots.
                let has_kv_commit = !sliced_here;
                let unsliced_attend = prefill_unsliced_flash_enabled()
                    && can_unsliced_prefill_attend(
                        chunk_meta.sub_starts.len(),
                        has_kv_commit,
                        live,
                        pos0,
                        raw_floor,
                        self.cfg.sliding,
                    );
                if unsliced_attend {
                    if has_kv_commit {
                        for sub_idx in 0..chunk_meta.sub_starts.len() {
                            let sub = slice_indexer_subchunk(&chunk_meta, sub_idx as u32);
                            let g0 = sub.token_start;
                            let gn = sub.token_len;
                            if !unsafe {
                                self.bops.kv_commit.unwrap()(
                                    self.bops.ctx,
                                    l,
                                    g0,
                                    gn,
                                    pos0 + g0,
                                    w_qk,
                                    rot,
                                )
                            } {
                                return false;
                            }
                        }
                    }
                    if !unsafe {
                        self.bops.attend.unwrap()(
                            self.bops.ctx,
                            l,
                            0,
                            live,
                            pos0,
                            ptr::null(),
                            mstride,
                            sc.ncompb.as_ptr(),
                            kq,
                            raw_floor,
                        )
                    } {
                        return false;
                    }
                } else {
                    for sub_idx in 0..chunk_meta.sub_starts.len() {
                        let sub = slice_indexer_subchunk(&chunk_meta, sub_idx as u32);
                        let g0 = sub.token_start;
                        let gn = sub.token_len;
                        if has_kv_commit
                            && !unsafe {
                                self.bops.kv_commit.unwrap()(
                                    self.bops.ctx,
                                    l,
                                    g0,
                                    gn,
                                    pos0 + g0,
                                    w_qk,
                                    rot,
                                )
                            }
                        {
                            return false;
                        }
                        if !unsafe {
                            self.bops.attend.unwrap()(
                                self.bops.ctx,
                                l,
                                g0,
                                gn,
                                pos0 + g0,
                                ptr::null(),
                                mstride,
                                sc.ncompb.as_ptr().add(g0 as usize),
                                kq,
                                raw_floor,
                            )
                        } {
                            return false;
                        }
                    }
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().attention);
                }

                if !unsafe {
                    self.bops.attn_out.unwrap()(
                        self.bops.ctx,
                        w.wo_a.gpu,
                        w.wo_b.gpu,
                        nh,
                        w_qk,
                        rot,
                        rd,
                        8,
                        or as u64,
                        e as u64,
                    )
                } {
                    return false;
                }
                if let Some(br) = self.bops.block_reduce {
                    if !unsafe { br(self.bops.ctx, e) } {
                        return false;
                    }
                }
                if let Some(ph) = self.bops.prefetch_hint {
                    unsafe { ph(self.bops.ctx, w.shexp_gate.gpu, w.shexp_up.gpu) };
                }
                if !unsafe { self.bops.hc_post.unwrap()(self.bops.ctx, w.hc_attn_fn.is_present(), e, hc) } {
                    return false;
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().attn_out);
                }

                if skip_l39_nonlogit_enabled() && !per_pos_head && l + 1 == self.cfg.n_layer {
                    let need_head = base + live_orig >= n && logits_opt.is_some();
                    let need_tap_layer = !sc.tap_at.is_empty() && sc.tap_at[l as usize] >= 0;
                    let keep_from = l39_keep_from(
                        per_pos_head,
                        live,
                        base_cur,
                        tap_first,
                        need_tap_layer,
                        need_head,
                    );
                    if keep_from >= live {
                        continue;
                    }
                    if keep_from > 0 {
                        if let Some(slice_tail_ex) = self.bops.slice_tail_ex {
                            let keep_n = live - keep_from;
                            if !unsafe {
                                slice_tail_ex(
                                    self.bops.ctx,
                                    keep_from,
                                    keep_n,
                                    e,
                                    hc,
                                    nh,
                                    w_qk,
                                    qr,
                                    true,
                                )
                            } {
                                return false;
                            }
                            live = keep_n;
                            pos0 += keep_from;
                            base_cur += keep_from;
                        }
                    }
                }

                // FFN sublayer.
                let hashed = self.cfg.uses_hash_routing(l) && !w.hash_table.is_empty();
                let dev_route = !hashed
                    && !w.router_w.is_null()
                    && w.router_gpu >= 0
                    && self.bops.router_topk.is_some()
                    && self.bops.norm_fetch.is_some();
                let dev_hash = hashed
                    && routed_experts
                    && !w.router_w.is_null()
                    && w.router_gpu >= 0
                    && self.bops.router_hash.is_some()
                    && self.bops.norm_fetch.is_some();
                let norm_live = !dev_route && !dev_hash;
                if norm_live {
                    ensure_vec_len(&mut sc.normb, (live as usize) * eu);
                }
                if !unsafe {
                    self.bops.hc_pre.unwrap()(
                        self.bops.ctx,
                        w.hc_ffn_fn.gpu,
                        w.hc_ffn_scale_gpu,
                        w.hc_ffn_base_gpu,
                        w.ffn_norm_gpu,
                        e,
                        hc,
                        self.cfg.hc_sinkhorn_iters,
                        self.cfg.hc_eps,
                        self.cfg.rms_eps,
                        if norm_live {
                            sc.normb.as_mut_ptr()
                        } else {
                            ptr::null_mut()
                        },
                    )
                } {
                    return false;
                }
                if !dev_route && !hashed && !w.router_w.is_null() && w.router_gpu >= 0 {
                    ensure_vec_len(&mut sc.rlogb, (live as usize) * (ne as usize));
                    if !unsafe {
                        self.bops.router.unwrap()(
                            self.bops.ctx,
                            w.router_gpu,
                            ne,
                            e as u64,
                            sc.rlogb.as_mut_ptr(),
                        )
                    } {
                        return false;
                    }
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().router);
                }

                let ks = self.cfg.n_expert_used;
                let lks = (live as usize) * (ks as usize);
                ensure_vec_len(&mut sc.selb, lks);
                ensure_vec_len(&mut sc.swb, lks);
                ensure_vec_len(&mut sc.handled, lks);
                ensure_vec_len(&mut sc.nselb, live as usize);
                sc.nselb[..live as usize].fill(0);

                let rps_mode = router_pre_shexp_mode();
                let router_pre_shexp = rps_mode == 1 || (rps_mode == 2 && live <= 16);
                if !router_pre_shexp && w.shexp_gate.is_present() {
                    if !unsafe {
                        self.bops.shexp.unwrap()(
                            self.bops.ctx,
                            w.shexp_gate.gpu,
                            w.shexp_up.gpu,
                            w.shexp_down.gpu,
                            e as u64,
                            self.cfg.moe_inter as u64,
                            self.cfg.swiglu_limit,
                        )
                    } {
                        return false;
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().ffn_dense);
                    }
                }

                let dev_plan = self.ddp.is_some_and(|f| unsafe { f(self.ddp_ctx, l) }) && !prof_on;
                if dev_route && routed_experts {
                    let soft_res_bias = soft_res_bias_cfg && live > K_SPEC_TOK;
                    let res_ptr = if (Self::force_resident_routing() || soft_res_bias)
                        && self.res.is_some()
                    {
                        let res_fn = self.res.unwrap();
                        if sc.residentb.len() < ne as usize {
                            sc.residentb.resize(ne as usize, 0);
                        }
                        for exp in 0..ne {
                            let mut m = if unsafe { res_fn(self.res_ctx, l, exp) } {
                                1u8
                            } else {
                                0u8
                            };
                            if soft_res_bias
                                && is_v41_protected_expert(self.cfg.n_layer, ne, l, exp)
                            {
                                m |= 2u8;
                            }
                            sc.residentb[exp as usize] = m;
                        }
                        sc.residentb.as_ptr()
                    } else {
                        ptr::null()
                    };
                    let cur_bias = if is_image_chunk && !w.router_b_vl.is_null() {
                        w.router_b_vl
                    } else {
                        w.router_b
                    };
                    if !unsafe {
                        self.bops.router_topk.unwrap()(
                            self.bops.ctx,
                            w.router_gpu,
                            ne,
                            e as u64,
                            ks,
                            cur_bias,
                            res_ptr,
                            if self.cfg.norm_topk_prob { 1 } else { 0 },
                            self.cfg.routed_scaling,
                            if dev_plan {
                                ptr::null_mut()
                            } else {
                                sc.selb.as_mut_ptr()
                            },
                            if dev_plan {
                                ptr::null_mut()
                            } else {
                                sc.swb.as_mut_ptr()
                            },
                            if dev_plan {
                                ptr::null_mut()
                            } else {
                                sc.nselb.as_mut_ptr()
                            },
                        )
                    } {
                        return false;
                    }
                    if dev_plan {
                        sc.nselb[..live as usize].fill(0);
                    }
                }
                if dev_hash {
                    for b in 0..live as usize {
                        let tid = ids[(base_cur as usize) + b] as usize;
                        let row_off = tid * (ks as usize);
                        let mut n_sel = ks;
                        for k in 0..n_sel as usize {
                            sc.sel[k] = w.hash_table[row_off + k] as u32;
                            sc.sw[k] = 1.0;
                        }
                        let mut tmp_sel = std::mem::take(&mut sc.sel);
                        let mut tmp_sw = std::mem::take(&mut sc.sw);
                        self.force_resident(l, None, &mut tmp_sel, &mut tmp_sw, &mut n_sel);
                        sc.nselb[b] = n_sel;
                        for j in 0..n_sel as usize {
                            sc.selb[b * (ks as usize) + j] = tmp_sel[j];
                        }
                        sc.sel = tmp_sel;
                        sc.sw = tmp_sw;
                    }
                    if !unsafe {
                        self.bops.router_hash.unwrap()(
                            self.bops.ctx,
                            w.router_gpu,
                            ne,
                            e as u64,
                            ks,
                            sc.selb.as_ptr(),
                            sc.nselb.as_ptr(),
                            if self.cfg.norm_topk_prob { 1 } else { 0 },
                            self.cfg.routed_scaling,
                            if dev_plan {
                                ptr::null_mut()
                            } else {
                                sc.swb.as_mut_ptr()
                            },
                        )
                    } {
                        return false;
                    }
                }
                if routed_experts && !dev_route && !dev_hash {
                    let mut tmp_sel = std::mem::take(&mut sc.sel);
                    let mut tmp_sw = std::mem::take(&mut sc.sw);
                    for b in 0..live as usize {
                        let xb = &sc.normb[b * eu..(b + 1) * eu];
                        let mut n_sel = 0u32;
                        if hashed {
                            let tid = ids[(base_cur as usize) + b] as usize;
                            let row_off = tid * (ks as usize);
                            for k in 0..ks as usize {
                                tmp_sel[k] = w.hash_table[row_off + k] as u32;
                                tmp_sw[k] = 1.0;
                            }
                            n_sel = ks;
                            self.force_resident(l, None, &mut tmp_sel, &mut tmp_sw, &mut n_sel);
                            if !w.router_w.is_null() {
                                let mut sum = 0.0f32;
                                for k in 0..n_sel as usize {
                                    let rw = unsafe {
                                        std::slice::from_raw_parts(
                                            w.router_w.add((tmp_sel[k] as usize) * eu),
                                            eu,
                                        )
                                    };
                                    let mut acc = 0.0f32;
                                    for d in 0..eu {
                                        acc += bf16_to_float(rw[d]) * xb[d];
                                    }
                                    tmp_sw[k] = sqrtsoftplus(acc);
                                    sum += tmp_sw[k];
                                }
                                if sum < 6.103515625e-5 {
                                    sum = 6.103515625e-5;
                                }
                                if self.cfg.norm_topk_prob {
                                    for k in 0..n_sel as usize {
                                        tmp_sw[k] /= sum;
                                    }
                                }
                                for k in 0..n_sel as usize {
                                    tmp_sw[k] *= self.cfg.routed_scaling;
                                }
                            }
                        } else if !w.router_w.is_null() {
                            let cur_bias = if is_image_chunk && !w.router_b_vl.is_null() {
                                w.router_b_vl
                            } else {
                                w.router_b
                            };
                            let bias_opt = if cur_bias.is_null() {
                                None
                            } else {
                                Some(unsafe { std::slice::from_raw_parts(cur_bias, ne as usize) })
                            };
                            let rlog_slice = &sc.rlogb[b * (ne as usize)..(b + 1) * (ne as usize)];
                            if let Ok(ro) = route_topk(
                                rlog_slice,
                                bias_opt,
                                ne,
                                ks,
                                self.cfg.norm_topk_prob,
                                self.cfg.routed_scaling,
                            ) {
                                n_sel = ro.n;
                                for k in 0..n_sel as usize {
                                    tmp_sel[k] = ro.expert[k];
                                    tmp_sw[k] = ro.weight[k];
                                }
                                self.force_resident(
                                    l,
                                    Some(rlog_slice),
                                    &mut tmp_sel,
                                    &mut tmp_sw,
                                    &mut n_sel,
                                );
                            }
                        }
                        sc.nselb[b] = n_sel;
                        for j in 0..n_sel as usize {
                            sc.selb[b * (ks as usize) + j] = tmp_sel[j];
                            sc.swb[b * (ks as usize) + j] = tmp_sw[j];
                        }
                    }
                    sc.sel = tmp_sel;
                    sc.sw = tmp_sw;
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().route);
                }

                if router_pre_shexp && w.shexp_gate.is_present() {
                    if !unsafe {
                        self.bops.shexp.unwrap()(
                            self.bops.ctx,
                            w.shexp_gate.gpu,
                            w.shexp_up.gpu,
                            w.shexp_down.gpu,
                            e as u64,
                            self.cfg.moe_inter as u64,
                            self.cfg.swiglu_limit,
                        )
                    } {
                        return false;
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().ffn_dense);
                    }
                }

                if !(routed_experts && dev_plan && self.ffnb.is_some()) {
                    sc.handled[..lks].fill(0);
                }
                if routed_experts {
                    if let Some(ffnb) = self.ffnb {
                        let handled_ptr = if dev_plan {
                            ptr::null_mut()
                        } else {
                            sc.handled.as_mut_ptr()
                        };
                        unsafe {
                            ffnb(
                                self.ffnb_ctx,
                                l,
                                sc.selb.as_ptr(),
                                sc.swb.as_ptr(),
                                live,
                                ks,
                                handled_ptr,
                            );
                        }
                    }
                }
                if prof_on && routed_experts && self.ffnb.is_some() && self.res.is_some() {
                    let res_fn = self.res.unwrap();
                    let mut c = self.census.lock();
                    if sc.census_seen.len() != ne as usize {
                        sc.census_seen.resize(ne as usize, 0);
                        sc.census_seenm.resize(ne as usize, 0);
                    }
                    let mut nd = 0u32;
                    let mut ndm = 0u32;
                    c.calls += 1;
                    c.tokens += live as u64;
                    for b in 0..live as usize {
                        let mut h = 0usize;
                        for j in 0..sc.nselb[b] as usize {
                            let idx = b * (ks as usize) + j;
                            let exp = sc.selb[idx];
                            let is_res = exp < ne && unsafe { res_fn(self.res_ctx, l, exp) };
                            c.slots += 1;
                            if is_res {
                                h += 1;
                            } else {
                                c.slots_miss += 1;
                            }
                            if exp < ne && sc.census_seen[exp as usize] == 0 {
                                sc.census_seen[exp as usize] = 1;
                                nd += 1;
                            }
                            if exp < ne && !is_res && sc.census_seenm[exp as usize] == 0 {
                                sc.census_seenm[exp as usize] = 1;
                                ndm += 1;
                            }
                        }
                        c.hits[h.min(15)] += 1;
                    }
                    c.distinct += nd as u64;
                    c.distinct_miss += ndm as u64;
                    if (ndm as u64) > c.worst_miss {
                        c.worst_miss = ndm as u64;
                    }
                    for b in 0..live as usize {
                        for j in 0..sc.nselb[b] as usize {
                            let exp = sc.selb[b * (ks as usize) + j];
                            if exp < ne {
                                sc.census_seen[exp as usize] = 0;
                                sc.census_seenm[exp as usize] = 0;
                            }
                        }
                    }
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().dispatch);
                }

                let mut any_host = false;
                if routed_experts && !(dev_plan && self.ffnb.is_some()) {
                    for i in 0..lks {
                        if (i % (ks as usize)) < (sc.nselb[i / (ks as usize)] as usize)
                            && sc.handled[i] == 0
                        {
                            any_host = true;
                            break;
                        }
                    }
                }
                if any_host && self.ffnb.is_some() {
                    aff_ui::log::fatal(&format!(
                        "fatal: layer {l} left routed (token, expert) pairs unhandled — they are on the ssd tier and the batched dispatch cannot stream from disk yet. Raise --host-pool-mib.\n"
                    ));
                    std::process::abort();
                }
                if any_host {
                    if !norm_live {
                        ensure_vec_len(&mut sc.normb, (live as usize) * eu);
                        if !unsafe {
                            self.bops.norm_fetch.unwrap()(self.bops.ctx, sc.normb.as_mut_ptr())
                        } {
                            return false;
                        }
                    }
                    ensure_vec_len(&mut sc.blockh, (live as usize) * eu);
                    sc.blockh[..(live as usize) * eu].fill(0.0);
                    let mi = self.cfg.moe_inter as usize;
                    ensure_vec_len(&mut sc.hg, mi);
                    ensure_vec_len(&mut sc.hu, mi);
                    ensure_vec_len(&mut sc.ha, mi);
                    let mut hg = std::mem::take(&mut sc.hg);
                    let mut hu = std::mem::take(&mut sc.hu);
                    let mut ha = std::mem::take(&mut sc.ha);
                    for b in 0..live as usize {
                        let xb = &sc.normb[b * eu..(b + 1) * eu];
                        let ob = &mut sc.blockh[b * eu..(b + 1) * eu];
                        for j in 0..sc.nselb[b] as usize {
                            let idx = b * (ks as usize) + j;
                            if sc.handled[idx] != 0 {
                                continue;
                            }
                            let exp = sc.selb[idx];
                            let mg =
                                fetch.map_or_else(|| self.expert_view(l, exp, 0), |f| f(l, exp, 0));
                            let mu =
                                fetch.map_or_else(|| self.expert_view(l, exp, 1), |f| f(l, exp, 1));
                            let md =
                                fetch.map_or_else(|| self.expert_view(l, exp, 2), |f| f(l, exp, 2));
                            hg[..mi].fill(0.0);
                            hu[..mi].fill(0.0);
                            expert_gemv_scaled_mt(&mg, &self.cb, xb, 1.0, &mut hg[..mi]);
                            expert_gemv_scaled_mt(&mu, &self.cb, xb, 1.0, &mut hu[..mi]);
                            swiglu(&hg[..mi], &hu[..mi], self.cfg.swiglu_limit, &mut ha[..mi]);
                            expert_gemv_scaled_mt(&md, &self.cb, &ha[..mi], sc.swb[idx], ob);
                        }
                    }
                    sc.hg = hg;
                    sc.hu = hu;
                    sc.ha = ha;
                    if !unsafe {
                        self.bops.block_add.unwrap()(self.bops.ctx, sc.blockh.as_ptr(), e)
                    } {
                        return false;
                    }
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().ffn_routed);
                }

                if let Some(br) = self.bops.block_reduce {
                    if !unsafe { br(self.bops.ctx, e) } {
                        return false;
                    }
                }

                let do_tap = !sc.tap_at.is_empty()
                    && sc.tap_at[l as usize] >= 0
                    && base_cur + live > tap_first;
                if let Some(ph) = self.bops.prefetch_hint {
                    let (pf0, pf1) = if l + 1 < self.cfg.n_layer {
                        let next_eng = self.eng_on
                            && ((l + 1) as usize) < self.eng_slot.len()
                            && self.eng_slot[(l + 1) as usize] >= 0;
                        if next_eng {
                            (self.layers[(l + 1) as usize].engram_wkv.gpu, -1)
                        } else {
                            (
                                self.layers[(l + 1) as usize].wq_a.gpu,
                                self.layers[(l + 1) as usize].wkv.gpu,
                            )
                        }
                    } else {
                        (self.head.gpu, -1)
                    };
                    unsafe { ph(self.bops.ctx, pf0, pf1) };
                }

                if do_tap && fuse_tap && w.hc_ffn_fn.is_present() && self.bops.hc_post_tap.is_some()
                {
                    let b_lo = if base_cur >= tap_first {
                        0
                    } else {
                        tap_first - base_cur
                    };
                    if !unsafe {
                        self.bops.hc_post_tap.unwrap()(
                            self.bops.ctx,
                            true,
                            sc.tap_at[l as usize] as u32,
                            nt,
                            b_lo,
                            live - b_lo,
                            base_cur + b_lo - tap_first,
                            tap_rows,
                            e,
                            hc,
                        )
                    } {
                        return false;
                    }
                } else {
                    if !unsafe {
                        self.bops.hc_post.unwrap()(self.bops.ctx, w.hc_ffn_fn.is_present(), e, hc)
                    } {
                        return false;
                    }
                    if do_tap {
                        let b_lo = if base_cur >= tap_first {
                            0
                        } else {
                            tap_first - base_cur
                        };
                        if !unsafe {
                            self.bops.hc_tap.unwrap()(
                                self.bops.ctx,
                                sc.tap_at[l as usize] as u32,
                                nt,
                                b_lo,
                                live - b_lo,
                                base_cur + b_lo - tap_first,
                                tap_rows,
                                e,
                                hc,
                            )
                        } {
                            return false;
                        }
                    }
                }
                if prof_on {
                    pt.record(&mut self.prof.lock().hyper);
                }
            }

            if early_replay_chunk {
                for l in layer_limit..self.cfg.n_layer {
                    let r_skip = self.layers[l as usize].ratio;
                    let kw_skip = self.layers[l as usize].kv_owner;
                    let owner_nc = s.layer[kw_skip as usize].n_comp;
                    let st_skip = &mut s.layer[l as usize];
                    advance_raw_window(st_skip, live, self.cfg.sliding);
                    for b in 0..live {
                        let pos = pos0 + b;
                        if r_skip != 0
                            && kw_skip != l
                            && (pos + 1).is_multiple_of(r_skip)
                            && st_skip.n_comp < owner_nc
                        {
                            if self.cfg.v41 {
                                st_skip.n_idx_comp += 1;
                            }
                            st_skip.n_comp += 1;
                        }
                    }
                }
            }

            s.pos += live_orig;
            if prof_on {
                self.prof.lock().tokens += live_orig as u64;
            }

            if let Some(ref mut b) = blk {
                if b.per_position_head {
                    if self.cfg.v41 {
                        if self.bops.collapse_pre.is_none() || self.out_norm_gpu < 0 {
                            aff_ui::log::fatal(&format!(
                                "fatal: the v4.1 head epilogue needs collapse_pre and the output norm on the card (norm handle {})\n",
                                self.out_norm_gpu
                            ));
                            std::process::abort();
                        }
                        if !unsafe {
                            self.bops.collapse_pre.unwrap()(
                                self.bops.ctx,
                                self.out_norm_gpu,
                                e,
                                hc,
                                self.cfg.hc_eps,
                                self.cfg.rms_eps,
                            )
                        } {
                            aff_ui::log::err("block head: the v4.1 lane collapse refused\n");
                            return false;
                        }
                        s.hc_host = false;
                    } else {
                        if self.bops.collapse.is_none()
                            || self.hc_head_fn.gpu < 0
                            || self.hc_head_scale_gpu < 0
                            || self.hc_head_base_gpu < 0
                            || self.out_norm_gpu < 0
                        {
                            aff_ui::log::fatal(&format!(
                                "fatal: the block head's epilogue runs on the card and one of its four handles is missing (fn {}, scale {}, base {}, norm {}). Refusing rather than running the host copy: they round differently and 43 layers of argmax turn that into different text.\n",
                                self.hc_head_fn.gpu,
                                self.hc_head_scale_gpu,
                                self.hc_head_base_gpu,
                                self.out_norm_gpu
                            ));
                            std::process::abort();
                        }
                        if !unsafe {
                            self.bops.collapse.unwrap()(
                                self.bops.ctx,
                                self.hc_head_fn.gpu,
                                self.hc_head_scale_gpu,
                                self.hc_head_base_gpu,
                                self.out_norm_gpu,
                                e,
                                hc,
                                self.cfg.hc_eps,
                                self.cfg.rms_eps,
                            )
                        } {
                            aff_ui::log::err("block head: the lane collapse refused\n");
                            return false;
                        }
                        s.hc_host = false;
                    }

                    if b.sample {
                        let Some(hs) = self.bops.head_sample else {
                            aff_ui::log::err("block head: no sampling hook in this build\n");
                            return false;
                        };
                        if !unsafe {
                            hs(
                                self.bops.ctx,
                                self.head.gpu,
                                self.cfg.vocab as u64,
                                e as u64,
                                live,
                                ptr::null(),
                                b.query.as_ptr().add(base as usize),
                                b.uniforms.as_ptr().add(2 * (base as usize)),
                                b.temperature,
                                b.top_p,
                                b.top_k,
                                b.min_p,
                                if b.penalty_ids.is_empty() {
                                    ptr::null()
                                } else {
                                    b.penalty_ids.as_ptr()
                                },
                                b.penalty_ids.len() as u32,
                                b.repeat_penalty,
                                if b.dry_ids.is_empty() {
                                    ptr::null()
                                } else {
                                    b.dry_ids.as_ptr()
                                },
                                b.dry_ids.len() as u32,
                                b.dry_delta,
                                b.draws.as_mut_ptr().add(base as usize),
                            )
                        } {
                            aff_ui::log::err(&format!(
                                "block head: the sampling head refused {live} positions at {base}\n"
                            ));
                            return false;
                        }
                    } else if !unsafe {
                        self.bops.head.unwrap()(
                            self.bops.ctx,
                            self.head.gpu,
                            self.cfg.vocab as u64,
                            e as u64,
                            live,
                            ptr::null(),
                            b.greedy.as_mut_ptr().add(base as usize),
                        )
                    } {
                        aff_ui::log::err(&format!(
                            "block head: the argmax head refused {live} positions at {base}\n"
                        ));
                        return false;
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().head);
                    }
                } else if base + live_orig >= n {
                    if let Some(ref mut lg) = logits_opt {
                        if !self.run_last_token_head(live, s, sc, lg) {
                            return false;
                        }
                        if prof_on {
                            pt.record(&mut self.prof.lock().head);
                        }
                    }
                }
            } else if base + live_orig >= n {
                if let Some(ref mut lg) = logits_opt {
                    if !self.run_last_token_head(live, s, sc, lg) {
                        return false;
                    }
                    if prof_on {
                        pt.record(&mut self.prof.lock().head);
                    }
                }
            }

            base += live_orig;
        }
        eng_wait.sync();
        true
    }

    fn run_last_token_head(
        &self,
        live: u32,
        s: &mut SeqState,
        sc: &mut crate::model::ModelScratch,
        logits: &mut Vec<f32>,
    ) -> bool {
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let eu = e as usize;
        if let Some(last_tok_head) = self.bops.last_tok_head {
            let hc_head_ok = if self.hc_head_fn.is_present() {
                self.hc_head_fn.gpu >= 0
                    && self.hc_head_scale_gpu >= 0
                    && self.hc_head_base_gpu >= 0
            } else {
                self.cfg.v41
            };
            if self.head.is_present()
                && self.head.gpu >= 0
                && self.out_norm_gpu >= 0
                && hc_head_ok
            {
                logits.clear();
                logits.resize(self.cfg.vocab as usize, 0.0);
                if unsafe {
                    last_tok_head(
                        self.bops.ctx,
                        self.head.gpu,
                        self.out_norm_gpu,
                        self.hc_head_fn.gpu,
                        self.hc_head_scale_gpu,
                        self.hc_head_base_gpu,
                        live - 1,
                        self.cfg.vocab as u64,
                        e as u64,
                        hc,
                        self.cfg.rms_eps,
                        self.cfg.hc_eps,
                        logits.as_mut_ptr(),
                    )
                } {
                    return true;
                }
            }
        }
        let Some(hc_read) = self.bops.hc_read else {
            return false;
        };
        if !unsafe { hc_read(self.bops.ctx, live - 1, s.hc.as_mut_ptr(), e, hc) } {
            return false;
        }
        ensure_vec_len(&mut sc.embd, eu);
        ensure_vec_len(&mut sc.norm, eu);
        if self.hc_head_fn.is_present()
            && !self.hc_head_scale.is_null()
            && !self.hc_head_base.is_null()
        {
            ensure_vec_len(&mut sc.flat, (hc as usize) * eu);
            ensure_vec_len(&mut sc.pre, hc as usize);
            rms_norm_noweight(&s.hc, self.cfg.rms_eps, &mut sc.flat[..(hc as usize) * eu]);
            let fn_sl = unsafe {
                std::slice::from_raw_parts(
                    self.hc_head_fn.data as *const u16,
                    self.hc_head_fn.data_bytes / 2,
                )
            };
            matvec_bf16(
                fn_sl,
                &sc.flat[..(hc as usize) * eu],
                hc as u64,
                (hc as u64) * (e as u64),
                &mut sc.pre[..hc as usize],
            );
            let sc0 = unsafe { *self.hc_head_scale };
            let bs = unsafe { std::slice::from_raw_parts(self.hc_head_base, hc as usize) };
            for i in 0..hc as usize {
                sc.pre[i] = sigmoid_f32(sc.pre[i] * sc0 + bs[i]) + self.cfg.hc_eps;
            }
            hc_reduce(&s.hc, &sc.pre[..hc as usize], e, hc, &mut sc.embd[..eu]);
        } else if self.cfg.v41 {
            if let Some(hc_read_pre) = self.bops.hc_read_pre {
                if !unsafe { hc_read_pre(self.bops.ctx, live - 1, s.last_ffn_pre.as_mut_ptr(), hc) }
                {
                    return false;
                }
                s.last_ffn_pre_valid = true;
            }
            if s.last_ffn_pre_valid {
                hc_reduce(&s.hc, &s.last_ffn_pre, e, hc, &mut sc.embd[..eu]);
            } else {
                sc.embd[..eu].copy_from_slice(&s.hc[..eu]);
            }
        } else {
            sc.embd[..eu].copy_from_slice(&s.hc[..eu]);
        }
        let out_norm_sl = unsafe { std::slice::from_raw_parts(self.out_norm, eu) };
        rms_norm(&sc.embd[..eu], Some(out_norm_sl), self.cfg.rms_eps, &mut sc.norm[..eu]);
        logits.clear();
        logits.resize(self.cfg.vocab as usize, 0.0);
        if self.head.is_present() {
            self.dense_mv(
                &self.head,
                &sc.norm[..eu],
                self.cfg.vocab as u64,
                e as u64,
                logits,
            );
        }
        true
    }

    pub fn forward_prefill_simple<'a>(
        &'a self,
        ids: &[u32],
        s: &mut SeqState,
        logits: Option<&mut Vec<f32>>,
        routed_experts: bool,
        blk: Option<&mut BlockOut>,
        vision: &[PrefillVision<'_>],
    ) -> bool {
        let none: Option<&fn(u32, u32, usize) -> ExpertMatrixView<'a>> = None;
        self.forward_prefill(ids, s, none, logits, routed_experts, blk, vision)
    }

    pub fn forward_kl_eval<P: AsRef<Path>>(&self, ids: &[u32], out_bin: P, top_k: u32) -> bool {
        let n = ids.len() as u32;
        if n < 2 {
            return false;
        }
        let path_str = out_bin.as_ref().to_string_lossy().into_owned();
        let Ok(mut f) = File::create(&out_bin) else {
            aff_ui::log::err(&format!("kl-eval: cannot open output binary {path_str}\n"));
            return false;
        };

        let version: u32 = 1;
        let num_positions: u32 = n - 1;
        let k: u32 = if top_k > 0 && top_k <= 256 { top_k } else { 64 };
        let vocab_size: u32 = self.cfg.vocab;
        let write_hdr = |f: &mut File, count: u32, mean_nll: f32| -> std::io::Result<()> {
            use std::io::Seek;
            f.seek(std::io::SeekFrom::Start(0))?;
            f.write_all(b"KLEV")?;
            f.write_all(&version.to_le_bytes())?;
            f.write_all(&count.to_le_bytes())?;
            f.write_all(&k.to_le_bytes())?;
            f.write_all(&vocab_size.to_le_bytes())?;
            f.write_all(&mean_nll.to_le_bytes())?;
            f.write_all(&0.0f32.to_le_bytes())?;
            f.write_all(&0.0f32.to_le_bytes())?;
            Ok(())
        };
        if write_hdr(&mut f, num_positions, 0.0).is_err() {
            return false;
        }

        let mut st = SeqState::default();
        self.init_state(&mut st, (n as u64) + 64);
        let mut logits = vec![0.0f32; self.cfg.vocab as usize];
        let mut order: Vec<u32> = (0..self.cfg.vocab).collect();
        let mut total_nll = 0.0f64;
        let mut evaluated = 0u32;

        for pos in 0..(n - 1) {
            let tok_in = ids[pos as usize];
            let target_tok = ids[(pos + 1) as usize];
            if !self.forward_prefill_simple(&[tok_in], &mut st, Some(&mut logits), true, None, &[])
            {
                aff_ui::log::err(&format!("fatal: forward_prefill failed at pos {pos}\n"));
                return false;
            }
            let max_logit = logits
                .iter()
                .copied()
                .fold(-1e30f32, f32::max);
            let sum_exp: f64 = logits
                .iter()
                .map(|&v| ((v - max_logit) as f64).exp())
                .sum();
            let lse = max_logit + (sum_exp.ln() as f32);
            let target_logit = if target_tok < self.cfg.vocab {
                logits[target_tok as usize]
            } else {
                -1e30f32
            };
            let target_nll = lse - target_logit;
            total_nll += target_nll as f64;
            evaluated += 1;

            let ku = (k as usize).min(order.len());
            if ku > 0 && ku < order.len() {
                order.select_nth_unstable_by(ku, |&a, &b| {
                    logits[b as usize]
                        .partial_cmp(&logits[a as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            order[..ku].sort_unstable_by(|&a, &b| {
                logits[b as usize]
                    .partial_cmp(&logits[a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut rec = Vec::with_capacity(16 + ku * 8);
            rec.extend_from_slice(&pos.to_le_bytes());
            rec.extend_from_slice(&target_tok.to_le_bytes());
            rec.extend_from_slice(&target_nll.to_le_bytes());
            rec.extend_from_slice(&lse.to_le_bytes());
            for &id in &order[..ku] {
                rec.extend_from_slice(&id.to_le_bytes());
            }
            for &id in &order[..ku] {
                rec.extend_from_slice(&logits[id as usize].to_le_bytes());
            }
            if f.write_all(&rec).is_err() {
                return false;
            }

            if (pos + 1).is_multiple_of(1000) || pos + 2 == n {
                aff_ui::log::err(&format!(
                    "kl-eval: {}/{} tokens (current nll: {:.4}, mean nll: {:.4})\n",
                    pos + 1,
                    n - 1,
                    target_nll,
                    (total_nll / (evaluated as f64)) as f32
                ));
            }
        }

        let mean_nll = if evaluated > 0 {
            (total_nll / (evaluated as f64)) as f32
        } else {
            0.0
        };
        let ppl = (mean_nll as f64).exp();
        if write_hdr(&mut f, evaluated, mean_nll).is_err() {
            return false;
        }
        aff_ui::log::out(&format!(
            "kl-eval: evaluated {evaluated} tokens, mean_nll = {mean_nll:.6}, ppl = {ppl:.4} (saved to {path_str})\n"
        ));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn engram_bg_worker_tile0_signal_deadlock_free() {
        let bg = EngramBgWorker::new();
        let st_sig = Arc::clone(&bg.st);
        let tile1_gate = Arc::new(AtomicBool::new(false));
        let tile1_gate_bg = Arc::clone(&tile1_gate);

        bg.launch(move |_| {
            {
                let (mu, cv) = &*st_sig;
                let mut g = mu.lock();
                g.tile0_done = true;
                cv.notify_all();
            }
            while !tile1_gate_bg.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        });

        // wait_tile0 must unblock before tile1 completes.
        bg.wait_tile0();
        tile1_gate.store(true, Ordering::Release);
        bg.wait();

        // When task completes without explicitly setting tile0_done, wait_tile0 still returns.
        bg.launch(|_| {});
        bg.wait_tile0();
        bg.wait();
    }

    #[test]
    fn engram_bg_worker_per_layer_signal_deadlock_free() {
        let bg = EngramBgWorker::new();
        let st_sig = Arc::clone(&bg.st);
        let layer1_gate = Arc::new(AtomicBool::new(false));
        let layer1_gate_bg = Arc::clone(&layer1_gate);

        bg.launch(move |_| {
            {
                let (mu, cv) = &*st_sig;
                let mut g = mu.lock();
                g.tile0_done = true;
                g.layers_done = 1;
                cv.notify_all();
            }
            while !layer1_gate_bg.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            {
                let (mu, cv) = &*st_sig;
                let mut g = mu.lock();
                g.layers_done = 2;
                cv.notify_all();
            }
        });

        // Layer 0 must unblock while layer 1 is still gated.
        bg.wait_tile0();
        bg.wait_layer(0);
        layer1_gate.store(true, Ordering::Release);
        bg.wait_layer(1);
        bg.wait();
    }

    #[test]
    fn unsliced_prefill_attend_respects_raw_ring_capacity() {
        let sliding = 2048u32;
        // !has_kv_commit (sliced_here on folded tail): always safe to un-slice.
        assert!(can_unsliced_prefill_attend(8, false, 2048, 2048, 0, sliding));
        // Chunk 0 (pos0=0, live=1536): nraw0=1, span=1536 <= 2303 -> safe for all layers.
        assert!(can_unsliced_prefill_attend(6, true, 1536, 0, 0, sliding));
        // Tail replay layers (l > replay_cut, raw_floor == pos0): nraw0=1, span=2048 <= 2303 -> safe.
        assert!(can_unsliced_prefill_attend(8, true, 2048, 4096, 4096, sliding));
        // Mid-prompt chunk (pos0=2048, live=1536, raw_floor=0): nraw0=2048, span=3583 > 2303 -> must keep slices.
        assert!(!can_unsliced_prefill_attend(6, true, 1536, 2048, 0, sliding));
        // Single subchunk (live <= K_ATTN_BATCH): already unsliced.
        assert!(!can_unsliced_prefill_attend(1, true, 256, 2048, 0, sliding));
    }

    #[test]
    fn l39_keep_from_respects_head_and_dspark_taps() {
        // (a) per_position_head (verify / --kl-eval): never skip or slice.
        assert_eq!(l39_keep_from(true, 200, 0, 72, true, true), 0);
        // (b) dspark_taps=[37,38,39], live=200, tap_first=72, need_tap=true, need_head=true -> keep 128.
        assert_eq!(l39_keep_from(false, 200, 0, 72, true, true), 72);
        // (c) dspark_taps=[], live=200, need_tap=false, need_head=true -> keep 1 (row 199).
        assert_eq!(l39_keep_from(false, 200, 0, 200, false, true), 199);
        // (d) non-final chunk, need_tap=false, need_head=false -> skip all.
        assert_eq!(l39_keep_from(false, 200, 0, 200, false, false), 200);
        // Edge: tap_first beyond current chunk still skips or keeps only head row.
        assert_eq!(l39_keep_from(false, 200, 0, 200, true, false), 200);
        assert_eq!(l39_keep_from(false, 200, 0, 200, true, true), 199);
        // Edge: chunk starts past tap_first -> keep all rows from 0.
        assert_eq!(l39_keep_from(false, 100, 100, 72, true, true), 0);
        // Edge: tap starts at row 199 with no head needed -> keep last row.
        assert_eq!(l39_keep_from(false, 200, 0, 199, true, false), 199);
    }

    #[test]
    fn engram_dec_steal_claims_each_row_once_matching_sequential() {
        let count = 16usize;
        let next_row = AtomicUsize::new(0);
        let out = vec![0u32; count];
        let out_ptr = SendPtr(out.as_ptr() as *mut u32);
        let hits: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        pool.install(|| {
            pool.scope(|s| {
                for _ in 0..4 {
                    s.spawn(|_| {
                        while let Some(dt) = claim_next_row(&next_row, count) {
                            hits[dt].fetch_add(1, Ordering::Relaxed);
                            unsafe {
                                *out_ptr.get().add(dt) = (dt as u32) * 17 + 3;
                            }
                        }
                    });
                }
            });
        });
        for dt in 0..count {
            assert_eq!(hits[dt].load(Ordering::Relaxed), 1);
            assert_eq!(out[dt], (dt as u32) * 17 + 3);
        }
    }

    #[test]
    fn vision_overlaps_range_scopes_to_prefill_window() {
        let emb = vec![1.0f32; 4];
        let empty: Vec<f32> = Vec::new();
        let spans = [
            PrefillVision {
                start: 10,
                count: 5,
                embeddings: &emb,
            },
            PrefillVision {
                start: 100,
                count: 0,
                embeddings: &emb,
            },
            PrefillVision {
                start: 120,
                count: 4,
                embeddings: &empty,
            },
        ];
        // Empty span list.
        assert!(!vision_overlaps_range(&[], 0, 50));
        // Strictly before [s.pos, s.pos + n) (already in prefix cache).
        assert!(!vision_overlaps_range(&spans, 15, 300));
        // Strictly after [s.pos, s.pos + n).
        assert!(!vision_overlaps_range(&spans, 0, 10));
        // Zero-count and empty-embeddings spans are ignored.
        assert!(!vision_overlaps_range(&spans, 95, 40));
        // Overlaps start, interior, and end.
        assert!(vision_overlaps_range(&spans, 12, 10));
        assert!(vision_overlaps_range(&spans, 0, 20));
        assert!(vision_overlaps_range(&spans, 5, 6));
    }
}
