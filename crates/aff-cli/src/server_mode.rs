//! OpenAI-compatible HTTP/SSE serving mode for `affinity`.

use crate::cli::{gcd_u64, AFF_BUILD_STAMP, AFF_GIT_SHA, AFF_VERSION};
use crate::runtime::{kv_part_from_u8, EngineRuntime, RunView};
use aff_chat::{
    encode_chat_guarded_with_cache, parse_completion, split_thinking_fallback, ChatMsg, EncodeOpts,
    ReasoningEffort, RenderTokenCache, ThinkingMode, ToolBlockScanState, ToolCall, ToolDef,
    K_EOS_STR, K_THINK_END, RENDER_TOKEN_CACHE_CAP,
};
use aff_core::SamplerConfig;
use aff_draft::{effective_thinking_budget, reply_reserve_within, BudgetHook, ThinkingBudget};
use aff_engine::spec_decode::spec_decode_with_tool_flag;
use aff_engine::{launch_suffix_acquire, BlockOut, PrefillVision, SeqState};
use aff_gpu::{
    free_vram_checked, gfx12_devices, pci_bus_id, AffKvPart, AFF_GPU_MAX_DEVICES,
};
use aff_pcache::sha256_bytes;
use aff_server::{
    utf8_safe_end, CompletionRequest, Delta, GenResult, GenerateFn, Server, ServerContext,
    ToolCallIO,
};
use aff_ui::{Dashboard, Stage};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::io::{self, BufRead};
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static G_STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    G_STOP.store(true, Ordering::Release);
}

fn read_sysfs_u64(path: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn env_int(k: &str, def: i32) -> i32 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(def)
}

fn env_f32(k: &str, def: f32) -> f32 {
    std::env::var(k)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(def)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThinkingBudgetLimits {
    arm: bool,
    hard_limit_remaining: i32,
    max_thinking_tokens: i32,
    soft_close_tokens: i32,
}

fn resolve_thinking_budget_limits(
    total_budget: i32,
    think_reply_reserve: i32,
    think_max_frac: f32,
    explicit_think_budget: i32,
    soft_close_frac_override: Option<f32>,
) -> ThinkingBudgetLimits {
    let hard_limit_remaining = if think_reply_reserve > 0 {
        reply_reserve_within(think_reply_reserve, total_budget)
    } else {
        0
    };
    let max_after_reserve = total_budget.saturating_sub(hard_limit_remaining);
    let max_thinking_tokens = if explicit_think_budget > 0 {
        let bounded =
            effective_thinking_budget(explicit_think_budget, total_budget, think_max_frac);
        if hard_limit_remaining > 0 {
            bounded.min(max_after_reserve)
        } else {
            bounded
        }
    } else if hard_limit_remaining > 0 || (think_max_frac > 0.0 && total_budget >= 128) {
        effective_thinking_budget(max_after_reserve, total_budget, think_max_frac)
    } else {
        0
    };
    let arm = hard_limit_remaining > 0 || max_thinking_tokens > 0;
    let default_soft_close_frac = if explicit_think_budget > 0 { 0.70 } else { 0.0 };
    let soft_close_frac = soft_close_frac_override
        .unwrap_or(default_soft_close_frac)
        .clamp(0.0, 1.0);
    let soft_close_tokens = if arm && soft_close_frac > 0.0 && max_thinking_tokens > 0 {
        ((max_thinking_tokens as f32) * soft_close_frac).round() as i32
    } else {
        0
    };
    ThinkingBudgetLimits {
        arm,
        hard_limit_remaining,
        max_thinking_tokens,
        soft_close_tokens,
    }
}

fn vit_gpu_enabled() -> bool {
    match std::env::var("AFF_VIT_GPU") {
        Ok(v) => {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}

fn to_aff_vit_weights(wv: &aff_vision::ViTWeightsView) -> aff_gpu::AffVitWeights {
    let mut blocks = [aff_gpu::AffVitBlockWeights {
        norm1_w: std::ptr::null(),
        wqkv_w: std::ptr::null(),
        wqkv_b: std::ptr::null(),
        wo_w: std::ptr::null(),
        wo_b: std::ptr::null(),
        norm2_w: std::ptr::null(),
        mlp_w1_w: std::ptr::null(),
        mlp_w2_w: std::ptr::null(),
    }; 32];
    for (dst, src) in blocks.iter_mut().zip(wv.blocks.iter()) {
        *dst = aff_gpu::AffVitBlockWeights {
            norm1_w: src.norm1_w.ptr,
            wqkv_w: src.wqkv_w.ptr,
            wqkv_b: src.wqkv_b.ptr,
            wo_w: src.wo_w.ptr,
            wo_b: src.wo_b.ptr,
            norm2_w: src.norm2_w.ptr,
            mlp_w1_w: src.mlp_w1_w.ptr,
            mlp_w2_w: src.mlp_w2_w.ptr,
        };
    }
    aff_gpu::AffVitWeights {
        patch_w: wv.patch_w.ptr,
        patch_b: wv.patch_b.ptr,
        blocks,
        post_norm_w: wv.post_norm_w.ptr,
        align_w1_w: wv.align_w1_w.ptr,
        align_w1_b: wv.align_w1_b.ptr,
        align_w2_w: wv.align_w2_w.ptr,
        align_w2_b: wv.align_w2_b.ptr,
        image_start: wv.image_start.ptr,
        image_end: wv.image_end.ptr,
        image_nl: wv.image_nl.ptr,
    }
}

fn encode_image_with_vit(
    rt: &Arc<EngineRuntime>,
    vit: &aff_vision::ViT,
    img_url: &str,
) -> Result<(Vec<f32>, u32, &'static str), aff_vision::VisionError> {
    let raw = aff_vision::base64_decode(img_url)?;
    let img = aff_vision::decode_image_bytes(&raw, 576)?;
    if vit_gpu_enabled() {
        if let (Ok(w), Ok(h)) = (u32::try_from(img.width), u32::try_from(img.height)) {
            let aff_w = to_aff_vit_weights(&vit.weights_view());
            let gpu_res = {
                let _step = rt.engine_mu.lock();
                aff_gpu::vit_forward_bf16(
                    Some(unsafe { rt.dense_mut() }),
                    &aff_w,
                    &img.data,
                    w,
                    h,
                )
            };
            match gpu_res {
                Ok((embs, ntok)) => return Ok((embs, ntok, "gpu")),
                Err(e) => {
                    aff_ui::log::err(&format!(
                        "warning: GPU ViT failed ({e}) — falling back to CPU\n"
                    ));
                }
            }
        }
    }
    vit.forward(&img).map(|(embs, ntok)| (embs, ntok, "cpu"))
}

fn env_bool_default_on(k: &str) -> bool {
    match std::env::var(k) {
        Ok(v) if !v.is_empty() && v == "0" => false,
        _ => true,
    }
}

/// Extracts a trailing balanced JSON object (`{...}`) or array (`[...]`) from `text`,
/// returning `(prefix_trimmed, json_slice)` when valid per `aff_chat::json::is_valid_json_non_string`.
fn extract_trailing_json_block(text: &str) -> Option<(&str, &str)> {
    let trimmed = text.trim_end();
    let bytes = trimmed.as_bytes();
    let last = *bytes.last()?;
    if last != b'}' && last != b']' {
        return None;
    }

    let mut stack: Vec<u8> = Vec::new();
    let mut in_str = false;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        let b = bytes[i];
        if in_str {
            if b == b'"' {
                let mut bs = 0usize;
                let mut j = i;
                while j > 0 && bytes[j - 1] == b'\\' {
                    bs += 1;
                    j -= 1;
                }
                if bs % 2 == 0 {
                    in_str = false;
                }
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'}' | b']' => stack.push(b),
            b'{' | b'[' => {
                let want = if b == b'{' { b'}' } else { b']' };
                if stack.pop() != Some(want) {
                    return None;
                }
                if stack.is_empty() {
                    let cand = &trimmed[i..];
                    let next_non_ws = cand[1..].trim_start().as_bytes().first().copied();
                    let starts_like_json = if b == b'{' {
                        matches!(next_non_ws, Some(b'"' | b'}'))
                    } else {
                        matches!(
                            next_non_ws,
                            Some(b']' | b'"' | b'{' | b'[' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9')
                        )
                    };
                    if starts_like_json && aff_chat::json::is_valid_json_non_string(cand) {
                        return Some((trimmed[..i].trim_end(), cand));
                    }
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

fn pcache_stride_defer_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_bool_default_on("AFF_PCACHE_STRIDE_DEFER"))
}

fn encode_chat_tokens(
    cache: Option<&RenderTokenCache>,
    tok: &aff_tokenizer::Tokenizer,
    msgs: &[ChatMsg<'_>],
    eo: &EncodeOpts,
) -> Vec<u32> {
    encode_chat_guarded_with_cache(
        cache,
        msgs,
        eo,
        |seg| tok.encode(seg, false),
        |seg| tok.encode_literal(seg),
    )
}

struct VitCacheEntry {
    last_use: u64,
    val: Arc<(Vec<f32>, u32)>,
}

struct VitCacheInner {
    cap: usize,
    tick: u64,
    map: HashMap<[u8; 32], VitCacheEntry>,
}

/// Bounded LRU cache of CPU-encoded DeepSeek ViT embeddings keyed by image URL/data SHA-256.
pub(crate) struct VitEmbedCache {
    inner: parking_lot::Mutex<VitCacheInner>,
}

impl VitEmbedCache {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            inner: parking_lot::Mutex::new(VitCacheInner {
                cap,
                tick: 0,
                map: HashMap::with_capacity(cap.min(64)),
            }),
        }
    }

    pub(crate) fn get(&self, key: &[u8; 32]) -> Option<Arc<(Vec<f32>, u32)>> {
        let mut g = self.inner.lock();
        if g.cap == 0 {
            return None;
        }
        g.tick = g.tick.wrapping_add(1);
        let tick = g.tick;
        let entry = g.map.get_mut(key)?;
        entry.last_use = tick;
        Some(Arc::clone(&entry.val))
    }

    pub(crate) fn insert(&self, key: [u8; 32], val: Arc<(Vec<f32>, u32)>) {
        let mut g = self.inner.lock();
        if g.cap == 0 {
            return;
        }
        if !g.map.contains_key(&key) && g.map.len() >= g.cap {
            if let Some(evict) = g
                .map
                .iter()
                .min_by_key(|(_, e)| e.last_use)
                .map(|(k, _)| *k)
            {
                g.map.remove(&evict);
            }
        }
        g.tick = g.tick.wrapping_add(1);
        let tick = g.tick;
        g.map.insert(
            key,
            VitCacheEntry {
                last_use: tick,
                val,
            },
        );
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner.lock().map.len()
    }
}

/// Produces vision-keyed virtual token IDs for `aff-pcache` block hashing without mutating real model tokens.
pub(crate) fn build_pcache_ids(ids: &[u32], spans: &[(u32, u32, [u8; 32])]) -> Vec<u32> {
    let mut out = ids.to_vec();
    for &(start, count, ref digest) in spans {
        for j in 0..count {
            let idx = (start as usize).saturating_add(j as usize);
            if idx >= out.len() {
                break;
            }
            let off = ((j as usize) % 8) * 4;
            let w = u32::from_le_bytes([
                digest[off],
                digest[off + 1],
                digest[off + 2],
                digest[off + 3],
            ]);
            out[idx] = 0x8000_0000 | ((w ^ j.wrapping_mul(0x9E37_79B1)) & 0x7FFF_FFFF);
        }
    }
    out
}

struct DeferredPrefillCkpt {
    rt: Arc<EngineRuntime>,
    slot: u32,
    ids: Vec<u32>,
    snap: aff_pcache::DeferredRollSnapshot,
}

fn commit_deferred_ckpt(pc: &mut aff_pcache::PrefixCache, def: DeferredPrefillCkpt) {
    let n_pre = def.ids.len();
    if let Err(e) = pc.commit_deferred(def.snap, &def.ids) {
        aff_ui::log::err(&format!("prefix cache: {e}\n"));
    } else {
        aff_ui::log::err(&format!(
            "prefix cache: prefill checkpoint at {n_pre} tokens\n"
        ));
    }
}

#[derive(Default)]
struct DeferredPrefillCkptGuard {
    inner: Option<DeferredPrefillCkpt>,
}

impl DeferredPrefillCkptGuard {
    fn commit_with_locked(&mut self, pc: &mut aff_pcache::PrefixCache) {
        if let Some(def) = self.inner.take() {
            commit_deferred_ckpt(pc, def);
        }
    }
}

impl Drop for DeferredPrefillCkptGuard {
    fn drop(&mut self) {
        if let Some(def) = self.inner.take() {
            let rt = Arc::clone(&def.rt);
            let _step = rt.engine_mu.lock();
            unsafe {
                rt.dense_mut().set_slot(def.slot);
            }
            let mut pc = rt.prefix_cache.lock();
            commit_deferred_ckpt(&mut pc, def);
        }
    }
}

fn random_seed_u64() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let mut buf = [0u8; 8];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        use std::io::Read;
        if f.read_exact(&mut buf).is_ok() {
            let v = u64::from_le_bytes(buf);
            if v != 0 {
                return v;
            }
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut x = nanos ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn compute_effort_budget(effort: &str, default_effort: i32) -> i32 {
    match effort {
        "none" | "off" | "0" => default_effort,
        "low" => 50,
        "medium" => 60,
        "high" => 75,
        "xhigh" => 90,
        "max" => 100,
        s if !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit()) => {
            s.parse::<i32>().unwrap_or(default_effort).clamp(1, 100)
        }
        _ => default_effort,
    }
}

fn build_encode_opts(req: &CompletionRequest, v41: bool, default_effort: i32) -> EncodeOpts {
    let thinking_mode = if req.thinking_mode == "chat" {
        ThinkingMode::Chat
    } else {
        ThinkingMode::Thinking
    };
    let suppress_final_think = req.suppress_final_think && thinking_mode == ThinkingMode::Thinking;
    let reasoning_effort = match req.reasoning_effort.as_str() {
        "low" => ReasoningEffort::Low,
        "high" => ReasoningEffort::High,
        _ => ReasoningEffort::Max,
    };
    let effort_budget = if v41 {
        compute_effort_budget(&req.reasoning_effort, default_effort)
    } else {
        default_effort
    };
    EncodeOpts {
        thinking_mode,
        suppress_final_think,
        reasoning_effort,
        v41,
        effort_budget,
        ..EncodeOpts::default()
    }
}

struct PrefillAliveGuard<'a> {
    model: &'a aff_engine::Model,
}

impl<'a> PrefillAliveGuard<'a> {
    unsafe fn new(model: &'a aff_engine::Model, cb: *mut c_void) -> Self {
        unsafe extern "C" fn tramp(ctx: *mut c_void) -> bool {
            let f = &mut *(ctx as *mut &mut dyn FnMut() -> bool);
            f()
        }
        model.set_prefill_alive(Some(tramp), cb);
        Self { model }
    }
}

impl Drop for PrefillAliveGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            self.model.set_prefill_alive(None, ptr::null_mut());
        }
    }
}

const K_TOOL_SENTINELS: [&str; 7] = [
    "\n\n<\u{FF5C}DSML\u{FF5C}tool_calls",
    "\n\n<\u{FF5C}DSML\u{FF5C} calls",
    "\n\n<\u{FF5C}DSML\u{FF5C}",
    "<\u{FF5C}DSML\u{FF5C} calls",
    "<\u{FF5C}DSML\u{FF5C}tool_calls",
    "<\u{FF5C}DSML\u{FF5C}",
    "<invoke",
];

fn trailing_overlap_holdback(raw: &str, streamed: usize, end: usize, needle: &str) -> usize {
    if needle.is_empty() || end <= streamed {
        return end;
    }
    let max_back = (needle.len() - 1).min(end - streamed);
    let rb = raw.as_bytes();
    let nb = needle.as_bytes();
    for back in (1..=max_back).rev() {
        if rb[end - back..end] == nb[..back] {
            return end - back;
        }
    }
    end
}

pub fn run_server(rt: Arc<EngineRuntime>) -> i32 {
    let mut srv = Server::new();
    srv.set_model_name(if rt.model.config().v41 {
        "DeepSeek-V4.1-Flash"
    } else {
        "DeepSeek-V4-Flash"
    });
    srv.set_slots(rt.args.slots);

    // Pre-resolve sysfs VRAM paths for /health.
    struct SysfsVramPath {
        dev: i32,
        total_path: String,
        used_path: String,
    }
    let devs = {
        let pd = rt.placement_ref().devices();
        if !pd.is_empty() {
            pd
        } else {
            gfx12_devices().unwrap_or_default()
        }
    };
    let mut vram_paths = Vec::with_capacity(devs.len());
    for d in devs {
        let mut sp = SysfsVramPath {
            dev: d,
            total_path: String::new(),
            used_path: String::new(),
        };
        if let Ok(bus) = pci_bus_id(d) {
            let low = bus.to_ascii_lowercase();
            let base = format!("/sys/bus/pci/devices/{low}");
            let tp = format!("{base}/mem_info_vram_total");
            let up = format!("{base}/mem_info_vram_used");
            if read_sysfs_u64(&tp).is_some() && read_sysfs_u64(&up).is_some() {
                sp.total_path = tp;
                sp.used_path = up;
            }
        }
        vram_paths.push(sp);
    }
    let vram_paths = Arc::new(vram_paths);

    let rt_res = Arc::clone(&rt);
    let rt_vram = Arc::clone(&rt);
    let rt_vram_st = Arc::clone(&rt);
    let rt_pre = Arc::clone(&rt);
    let vp_clone = Arc::clone(&vram_paths);

    let vram_wait_ms = std::env::var("AFF_VRAM_WAIT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let render_cache = Arc::new(RenderTokenCache::new(RENDER_TOKEN_CACHE_CAP));
    let render_cache_pre = Arc::clone(&render_cache);
    let render_cache_gen = Arc::clone(&render_cache);
    let vit_cache_cap = env_int("AFF_VIT_CACHE_CAP", 64).max(0) as usize;
    let vit_cache = Arc::new(VitEmbedCache::new(vit_cache_cap));
    let vit_cache_gen = Arc::clone(&vit_cache);

    let srv_ctx = ServerContext {
        status: "ok".into(),
        version: AFF_VERSION.into(),
        git_sha: AFF_GIT_SHA.into(),
        build_stamp: AFF_BUILD_STAMP.into(),
        get_resident_experts: Some(Arc::new(move || {
            let p = rt_res.placement_ref();
            (p.stats().resident_experts + p.bonus_shards()) as i64
        })),
        get_free_vram_mib: Some(Arc::new(move || {
            let mut out = Vec::with_capacity(vp_clone.len());
            for sp in vp_clone.iter() {
                if !sp.total_path.is_empty() {
                    if let (Some(tot), Some(used)) =
                        (read_sysfs_u64(&sp.total_path), read_sysfs_u64(&sp.used_path))
                    {
                        if used <= tot {
                            out.push((tot - used) / 1_048_576);
                            continue;
                        }
                    }
                    out.push(0);
                } else if let Ok((fb, _)) = free_vram_checked(sp.dev) {
                    out.push(fb / 1_048_576);
                } else {
                    out.push(0);
                }
            }
            out
        })),
        preflight_check: Some(Arc::new(move |req: &mut CompletionRequest| -> String {
            if req.n > 1 {
                return "n > 1 is not supported: this engine decodes one sequence per request"
                    .into();
            }
            let tc = req.tool_choice.as_str();
            if !tc.is_empty() && tc != "auto" && tc != "none" {
                return format!(
                    "tool_choice \"{tc}\" requires constrained decoding, which this engine does not implement. Send \"auto\" or \"none\"."
                );
            }
            let mut msgs: Vec<ChatMsg<'_>> = Vec::new();
            let mut has_image = false;
            if req.messages.is_empty() {
                msgs.push(ChatMsg::new("user", req.prompt.as_str()));
            } else {
                msgs.reserve(req.messages.len());
                for m_in in &req.messages {
                    if !matches!(
                        m_in.role.as_str(),
                        "system" | "user" | "assistant" | "tool" | "latest_reminder"
                    ) {
                        return format!("unsupported message role \"{}\"", m_in.role);
                    }
                    if (m_in.role == "user" || m_in.role == "tool")
                        && m_in.has_image
                        && !m_in.images.is_empty()
                    {
                        has_image = true;
                    }
                    let mut m = ChatMsg {
                        role: Cow::Borrowed(m_in.role.as_str()),
                        content: Cow::Borrowed(m_in.content.as_str()),
                        reasoning_content: Cow::Borrowed(m_in.reasoning_content.as_str()),
                        tool_call_id: Cow::Borrowed(m_in.tool_call_id.as_str()),
                        ..ChatMsg::default()
                    };
                    for t in &m_in.tool_calls {
                        m.tool_calls.push(ToolCall {
                            id: Cow::Borrowed(t.id.as_str()),
                            name: Cow::Borrowed(t.name.as_str()),
                            arguments: Cow::Borrowed(t.arguments.as_str()),
                            ns: Cow::Borrowed(t.ns.as_str()),
                        });
                    }
                    msgs.push(m);
                }
            }
            let want_tools = !req.tools.is_empty() && tc != "none";
            if want_tools || !req.response_format.is_empty() {
                if msgs.is_empty() || msgs[0].role != "system" {
                    msgs.insert(0, ChatMsg::new("system", ""));
                }
                if want_tools {
                    for t in &req.tools {
                        msgs[0].tools.push(ToolDef::borrowed(t.as_str(), "", ""));
                    }
                }
                msgs[0].response_format = Cow::Borrowed(req.response_format.as_str());
            }
            let any_text = msgs
                .iter()
                .any(|m| !m.content.is_empty() || !m.tool_calls.is_empty() || !m.tools.is_empty());
            if !any_text {
                return "every message is empty — if the client sends content as typed blocks, this build reads only the \"text\" type".into();
            }
            if !has_image {
                if let Some(ref tok) = rt_pre.tok {
                    if tok.vocab_size() > 0 {
                        let eo = build_encode_opts(
                            req,
                            rt_pre.model.config().v41,
                            rt_pre.args.default_effort,
                        );
                        let raw_mode = rt_pre.args.raw_completions && req.raw_prompt;
                        let ids = if raw_mode {
                            tok.encode(&req.prompt, false)
                        } else {
                            encode_chat_tokens(Some(&render_cache_pre), tok, &msgs, &eo)
                        };
                        let max_kv = rt_pre.args.max_kv_positions;
                        if (ids.len() as u64) + 32 >= max_kv {
                            return format!(
                                "context_length_exceeded: the prompt is {} tokens and this engine serves at most {} (--kv-size {max_kv})",
                                ids.len(),
                                max_kv.saturating_sub(32)
                            );
                        }
                        req.preencoded_ids = ids;
                        req.has_preencoded_ids = true;
                    }
                }
            }
            String::new()
        })),
        resize_vram: Some(Arc::new(move |reserve_mib: i64, device: i32| {
            let _step = rt_vram.engine_mu.lock();
            unsafe {
                rt_vram.dense_mut().sync_devices();
            }
            {
                let pc = rt_vram.prefix_cache.lock();
                if pc.ready() {
                    pc.drain();
                }
            }
            // SAFETY: serialized under `engine_mu`.
            let plc_mut = unsafe { rt_vram.placement_mut() };
            plc_mut
                .vram_elastic_resize(reserve_mib, device)
                .map_err(|e| e.to_string())
        })),
        get_vram_elastic_status: Some(Arc::new(move || {
            rt_vram_st.placement_ref().vram_elastic_status()
        })),
        vram_wait_ms,
    };
    srv.set_context(srv_ctx);

    let rt_gen = Arc::clone(&rt);
    let gen: GenerateFn = Arc::new(move |req, sink, slot| {
        handle_request(&rt_gen, &render_cache_gen, &vit_cache_gen, req, sink, slot)
    });

    if rt.vit.is_some() && vit_gpu_enabled() {
        let _step = rt.engine_mu.lock();
        if let Err(e) = aff_gpu::vit_warmup(Some(unsafe { rt.dense_mut() })) {
            aff_ui::log::err(&format!("warning: GPU ViT warmup failed ({e})\n"));
        }
    }

    if let Err(e) = srv.start(&rt.args.host, rt.args.port, gen) {
        aff_ui::log::err(&format!("server: {e}\n"));
        return 1;
    }

    let bound_port = srv.port();
    aff_ui::log::out(&format!(
        "listening on http://{}:{bound_port}  (hit rate will be reported on exit)\n",
        rt.args.host
    ));
    let addr = format!("http://{}:{bound_port}", rt.args.host);
    *rt.serve_addr.lock() = addr.clone();
    Dashboard::global().stage(Stage::Serve, &addr, -1.0);

    if Dashboard::global().running() {
        while !Dashboard::global().quit_requested() && !G_STOP.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(100));
        }
    } else if unsafe { libc::isatty(libc::STDIN_FILENO) } != 0 {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) if l.starts_with('q') => break,
                Ok(_) => {}
                Err(_) => break,
            }
        }
    } else {
        unsafe {
            libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
            libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
        }
        while !G_STOP.load(Ordering::Acquire) {
            unsafe {
                libc::pause();
            }
        }
    }

    srv.stop();
    {
        let pc = rt.prefix_cache.lock();
        if pc.ready() {
            let p = pc.stats();
            aff_ui::log::out(&format!(
                "prefix cache: {}/{} requests resumed, {} tokens restored, {} blocks written ({} evicted), {} checkpoints, {:.1} GiB read / {:.1} GiB written\n",
                p.hits,
                p.lookups,
                p.tokens_restored,
                p.blocks_written,
                p.blocks_evicted,
                p.ckpts_written,
                (p.bytes_read as f64) / 1_073_741_824.0,
                (p.bytes_written as f64) / 1_073_741_824.0
            ));
            if p.verify_misses != 0 {
                aff_ui::log::out(&format!(
                    "prefix cache: {} entries failed verification and were not used\n",
                    p.verify_misses
                ));
            }
        }
    }
    0
}

fn handle_request(
    rt: &Arc<EngineRuntime>,
    render_cache: &RenderTokenCache,
    vit_cache: &VitEmbedCache,
    req: &CompletionRequest,
    sink: &mut dyn FnMut(&str, Delta, bool) -> bool,
    slot: u32,
) -> GenResult {
    let mut res = GenResult::new();
    let c = rt.model.config();

    let mut encoded_imgs: Vec<([u8; 32], Arc<(Vec<f32>, u32)>)> = Vec::new();
    let mut msg_img_counts: Vec<usize> = vec![0; req.messages.len()];
    if let Some(ref vit) = rt.vit {
        let t_vit0 = Instant::now();
        let mut vit_hits = 0usize;
        let mut vit_gpu_enc = 0usize;
        let mut vit_cpu_enc = 0usize;
        for (mi, m_in) in req.messages.iter().enumerate() {
            if (m_in.role == "user" || m_in.role == "tool")
                && m_in.has_image
                && !m_in.images.is_empty()
            {
                for img_url in &m_in.images {
                    let digest = sha256_bytes(img_url.as_bytes());
                    if let Some(cached) = vit_cache.get(&digest) {
                        if cached.1 > 0 {
                            encoded_imgs.push((digest, cached));
                            msg_img_counts[mi] += 1;
                            vit_hits += 1;
                            continue;
                        }
                    }
                    match encode_image_with_vit(rt, vit, img_url) {
                        Ok((embs, ntok, backend)) if ntok > 0 => {
                            if backend == "gpu" {
                                vit_gpu_enc += 1;
                            } else {
                                vit_cpu_enc += 1;
                            }
                            let arc = Arc::new((embs, ntok));
                            vit_cache.insert(digest, Arc::clone(&arc));
                            encoded_imgs.push((digest, arc));
                            msg_img_counts[mi] += 1;
                        }
                        Ok((_, ntok, _)) => {
                            aff_ui::log::err(&format!(
                                "warning: vision produced {ntok} tokens — skipping image\n"
                            ));
                        }
                        Err(e) => {
                            aff_ui::log::err(&format!(
                                "warning: vision processing failed ({e}) — skipping image\n"
                            ));
                        }
                    }
                }
            }
        }
        if !encoded_imgs.is_empty() {
            let total_vis: u32 = encoded_imgs.iter().map(|(_, v)| v.1).sum();
            let backend_tag = match (vit_gpu_enc, vit_cpu_enc) {
                (g, 0) if g > 0 => "gpu",
                (0, c) if c > 0 => "cpu",
                (0, 0) => "cache",
                _ => "gpu+cpu",
            };
            aff_ui::log::err(&format!(
                "vision: encoded {} image(s) ({} cached, {} {}, {} visual tokens in {:.1} ms)\n",
                encoded_imgs.len(),
                vit_hits,
                vit_gpu_enc + vit_cpu_enc,
                backend_tag,
                total_vis,
                t_vit0.elapsed().as_secs_f64() * 1000.0
            ));
        }
    }

    let mut msgs: Vec<ChatMsg<'_>> = Vec::new();
    if req.messages.is_empty() {
        msgs.push(ChatMsg::new("user", req.prompt.as_str()));
    } else {
        for (mi, m_in) in req.messages.iter().enumerate() {
            let need_imgs = msg_img_counts[mi];
            let content: Cow<'_, str> = if need_imgs > 0 {
                let existing = m_in.content.matches("<\u{FF5C}deepseek_image\u{FF5C}>").count();
                if existing < need_imgs {
                    let add = need_imgs - existing;
                    let mut prefix = String::with_capacity(add * 24 + m_in.content.len());
                    for _ in 0..add {
                        prefix.push_str("<\u{FF5C}deepseek_image\u{FF5C}>\n");
                    }
                    prefix.push_str(&m_in.content);
                    Cow::Owned(prefix)
                } else {
                    Cow::Borrowed(m_in.content.as_str())
                }
            } else {
                Cow::Borrowed(m_in.content.as_str())
            };
            let mut m = ChatMsg {
                role: Cow::Borrowed(m_in.role.as_str()),
                content,
                reasoning_content: Cow::Borrowed(m_in.reasoning_content.as_str()),
                tool_call_id: Cow::Borrowed(m_in.tool_call_id.as_str()),
                image_count: need_imgs,
                ..ChatMsg::default()
            };
            for t in &m_in.tool_calls {
                m.tool_calls.push(ToolCall {
                    id: Cow::Borrowed(t.id.as_str()),
                    name: Cow::Borrowed(t.name.as_str()),
                    arguments: Cow::Borrowed(t.arguments.as_str()),
                    ns: Cow::Borrowed(t.ns.as_str()),
                });
            }
            msgs.push(m);
        }
    }

    for m in &msgs {
        if !matches!(
            m.role.as_ref(),
            "system" | "user" | "assistant" | "tool" | "latest_reminder"
        ) {
            res.error = format!("unsupported message role \"{}\"", m.role);
            return res;
        }
    }
    if req.n > 1 {
        res.error = "n > 1 is not supported: this engine decodes one sequence per request".into();
        return res;
    }
    let tc = req.tool_choice.as_str();
    if !tc.is_empty() && tc != "auto" && tc != "none" {
        res.error = format!(
            "tool_choice \"{tc}\" requires constrained decoding, which this engine does not implement. Send \"auto\" or \"none\"."
        );
        return res;
    }

    let want_tools = !req.tools.is_empty() && tc != "none";
    if want_tools || !req.response_format.is_empty() {
        if msgs.is_empty() || msgs[0].role != "system" {
            msgs.insert(0, ChatMsg::new("system", ""));
        }
        if want_tools {
            for t in &req.tools {
                msgs[0].tools.push(ToolDef::borrowed(t.as_str(), "", ""));
            }
        }
        msgs[0].response_format = Cow::Borrowed(req.response_format.as_str());
    }

    let eo = build_encode_opts(req, c.v41, rt.args.default_effort);
    let any_text = msgs
        .iter()
        .any(|m| !m.content.is_empty() || !m.tool_calls.is_empty() || !m.tools.is_empty());
    if !any_text {
        res.error = "every message is empty — if the client sends content as typed blocks, this build reads only the \"text\" type".into();
        return res;
    }

    let raw_mode = rt.args.raw_completions && req.raw_prompt;
    let use_preencoded = encoded_imgs.is_empty() && req.has_preencoded_ids;
    let mut owned_ids = if use_preencoded {
        Vec::new()
    } else if let Some(ref tok) = rt.tok {
        if tok.vocab_size() > 0 {
            if raw_mode {
                tok.encode(&req.prompt, false)
            } else {
                encode_chat_tokens(Some(render_cache), tok, &msgs, &eo)
            }
        } else {
            vec![1]
        }
    } else {
        vec![1]
    };

    let mut vision_spans: Vec<PrefillVision<'_>> = Vec::new();
    let mut vis_meta: Vec<(u32, u32, [u8; 32])> = Vec::new();
    if !encoded_imgs.is_empty() && rt.vit.is_some() {
        let extra_tokens: usize = encoded_imgs
            .iter()
            .map(|(_, v)| (v.1 as usize).saturating_sub(1))
            .sum();
        let mut new_ids = Vec::with_capacity(owned_ids.len() + extra_tokens);
        let mut img_i = 0usize;
        for &tid in &owned_ids {
            if tid == 129264 && img_i < encoded_imgs.len() {
                let ntok = encoded_imgs[img_i].1 .1;
                let start = new_ids.len() as u32;
                new_ids.resize(new_ids.len() + (ntok as usize), 129264);
                vision_spans.push(PrefillVision {
                    embeddings: &encoded_imgs[img_i].1 .0,
                    start,
                    count: ntok,
                });
                vis_meta.push((start, ntok, encoded_imgs[img_i].0));
                img_i += 1;
            } else {
                new_ids.push(tid);
            }
        }
        owned_ids = new_ids;
    }
    let ids: &[u32] = if use_preencoded {
        &req.preencoded_ids
    } else {
        &owned_ids
    };
    let vis_pcache_ids: Option<Vec<u32>> = if vis_meta.is_empty() {
        None
    } else {
        Some(build_pcache_ids(ids, &vis_meta))
    };
    let prompt_len = ids.len();

    let max_kv = rt.args.max_kv_positions;
    if (prompt_len as u64) + 32 >= max_kv {
        res.error = format!(
            "context_length_exceeded: the prompt is {} tokens and this engine serves at most {} (--kv-size {max_kv})",
            prompt_len,
            max_kv.saturating_sub(32)
        );
        return res;
    }

    let ctx_room = max_kv.saturating_sub((prompt_len as u64) + 32);
    let no_budget = std::env::var("AFF_NOBUDGET_MAX_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .map_or(ctx_room, |v| ctx_room.min(v));
    let asked = if req.has_max_tokens {
        req.max_tokens as u64
    } else {
        no_budget
    };
    let floored = req.has_max_tokens && asked < (rt.args.max_tokens_floor as u64);
    let total_budget = ctx_room.min(asked.max(rt.args.max_tokens_floor as u64)) as u32;

    let mut st = SeqState::default();
    rt.weight_verify("pre-request");
    rt.model
        .init_state(&mut st, (prompt_len as u64) + (total_budget as u64) + 8);

    let mut blk = BlockOut {
        per_position_head: false,
        tap_keep: c.sliding,
        ..BlockOut::default()
    };

    let n_pre = if ids.is_empty() {
        0u32
    } else {
        (ids.len() - 1) as u32
    };
    let mut from = 0u32;
    let mut matched_blocks = 0u32;
    let mut last_ckpt_pos = 0u32;

    let pcache_ready = rt.prefix_cache.lock().ready();
    let pcache_block_tokens = rt.prefix_cache.lock().block_tokens();
    let pcache_lookup_end = n_pre;
    if pcache_ready && pcache_lookup_end != 0 {
        let mut rerr = String::new();
        let hit;
        {
            let _step = rt.engine_mu.lock();
            unsafe {
                rt.dense_mut().set_slot(slot);
            }
            let cache_slice = vis_pcache_ids.as_deref().unwrap_or(ids);
            let mut pc = rt.prefix_cache.lock();
            hit = pc.lookup(
                &cache_slice[..pcache_lookup_end as usize],
                Some(&mut matched_blocks),
            );
            if hit != 0 {
                rt.kv_reserve_for((hit as u64) + 2);
                match pc.restore(&cache_slice[..pcache_lookup_end as usize], hit) {
                    Ok(()) => {
                        rt.model.restore_state(&mut st, hit, Some(ids));
                        from = hit;
                        last_ckpt_pos = hit;
                    }
                    Err(e) => rerr = e.to_string(),
                }
            }
        }
        let mut idh = 1469598103934665603u64;
        let nlead = n_pre.min(pcache_block_tokens);
        for &tok_id in &ids[..nlead as usize] {
            for b in tok_id.to_le_bytes() {
                idh ^= b as u64;
                idh = idh.wrapping_mul(1099511628211u64);
            }
        }
        aff_ui::log::err(&format!(
            "prefix cache: {from}/{n_pre} prompt tokens restored, {} to prefill ({matched_blocks} blocks of {} matched, lead {nlead} tok {idh:016x})\n",
            n_pre - from,
            if pcache_block_tokens > 0 { n_pre / pcache_block_tokens } else { 0 }
        ));
        if hit != 0 && from == 0 {
            aff_ui::log::err(&format!(
                "prefix cache: {rerr} — prefilling {n_pre} tokens from scratch\n"
            ));
        }
    }
    res.cached_tokens = from;

    let dry_requested = if req.dry_delta < 0.0 {
        false
    } else {
        req.dry_delta > 0.0 || rt.args.sample_cfg.dry_delta > 0.0
    };
    let sfx_handle = if n_pre != 0 || !ids.is_empty() {
        let mut dry_hint = SamplerConfig::default();
        dry_hint.dry_delta = if dry_requested { 1.0 } else { 0.0 };
        dry_hint.dry_ngram = rt.args.sample_cfg.dry_ngram;
        launch_suffix_acquire(&rt.suffix_pool, ids, Some(&dry_hint))
    } else {
        None
    };

    let promote_min_rem: u32 = std::env::var("AFF_PCACHE_PROMOTE_MIN_REM")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(512);
    let mut promote = 0u32;
    if pcache_ready {
        let b = (matched_blocks as u64) * (pcache_block_tokens as u64);
        if b > (from as u64) && b + (c.sliding.max(promote_min_rem) as u64) <= (n_pre as u64) {
            promote = b as u32;
        }
    }

    if promote != 0 {
        if !sink("", Delta::Content, false) {
            res.finish_reason = "stop".into();
            let _ = sink("", Delta::Content, true);
            return res;
        }
        let pre_ok = {
            let _step = rt.engine_mu.lock();
            unsafe {
                rt.dense_mut().set_slot(slot);
            }
            rt.kv_reserve_for((promote as u64) + 2);
            rt.watch_prefill(true);
            let mut hb_closure = || sink("", Delta::Content, false);
            let mut hb_trait: &mut dyn FnMut() -> bool = &mut hb_closure;
            let ok = {
                let _guard = unsafe {
                    PrefillAliveGuard::new(&rt.model, &mut hb_trait as *mut _ as *mut c_void)
                };
                rt.model.forward_prefill_simple(
                    &ids[from as usize..promote as usize],
                    &mut st,
                    None,
                    true,
                    None,
                    &vision_spans,
                )
            };
            unsafe {
                if rt.dense_ref().n_slots() > 1 {
                    rt.dense_mut().sync_devices();
                    rt.dense_mut().tp_reset_seq();
                } else if !ok {
                    // Single-slot: `pc.publish` queues `save_async` on `D.stream` after prefill
                    // kernels and calls `sync_all`, so a pre-publish `sync_devices()` is redundant.
                    rt.dense_mut().sync_devices();
                }
            }
            rt.watch_prefill(false);
            if ok {
                let cache_slice = vis_pcache_ids.as_deref().unwrap_or(ids);
                let mut pc = rt.prefix_cache.lock();
                if let Err(e) = pc.publish(&cache_slice[..promote as usize]) {
                    aff_ui::log::err(&format!("prefix cache: {e}\n"));
                } else {
                    last_ckpt_pos = promote;
                    aff_ui::log::err(&format!(
                        "prefix cache: promoted a resume point at {promote} ({matched_blocks} blocks held)\n"
                    ));
                }
            }
            ok
        };
        if !pre_ok || !sink("", Delta::Content, false) {
            Dashboard::global().stage(Stage::Serve, &rt.serve_addr.lock(), -1.0);
            res.finish_reason = "stop".into();
            let _ = sink("", Delta::Content, true);
            return res;
        }
        from = promote;
    }

    let stride_blocks: u32 = std::env::var("AFF_PCACHE_STRIDE_BLOCKS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(256);
    let stride_defer_on = pcache_stride_defer_enabled();
    let prefill_ckpt_on = env_bool_default_on("AFF_PCACHE_PREFILL_CKPT");
    let prefill_ckpt_pos = if prefill_ckpt_on && pcache_ready {
        n_pre
    } else {
        0
    };
    let mut deferred_pre_ckpt = DeferredPrefillCkptGuard::default();

    while n_pre > from {
        let mut target = n_pre;
        if pcache_ready && stride_blocks > 0 {
            let b_tok = pcache_block_tokens as u64;
            let raw_stride = (stride_blocks as u64) * b_tok;
            let mut step = raw_stride;
            let pc_chunk = rt.args.prefill_chunk as u64;
            if pc_chunk > 0 && b_tok > 0 {
                let g = gcd_u64(pc_chunk, b_tok);
                let unit = (pc_chunk / g) * b_tok;
                if unit > 0 && unit <= raw_stride * 2 {
                    step = raw_stride.div_ceil(unit) * unit;
                } else {
                    step = raw_stride.div_ceil(pc_chunk) * pc_chunk;
                }
            }
            let next_ckpt = (from as u64) + step;
            if next_ckpt > (from as u64)
                && next_ckpt < (n_pre as u64)
                && next_ckpt + (c.sliding as u64) <= (n_pre as u64)
            {
                target = next_ckpt as u32;
            }
        }
        if !sink("", Delta::Content, false) {
            res.finish_reason = "stop".into();
            let _ = sink("", Delta::Content, true);
            return res;
        }
        let pre_ok = {
            let _step = rt.engine_mu.lock();
            unsafe {
                rt.dense_mut().set_slot(slot);
            }
            rt.kv_reserve_for(if target == n_pre {
                (ids.len() as u64) + 2
            } else {
                (target as u64) + 2
            });
            rt.watch_prefill(true);
            let mut hb_closure = || sink("", Delta::Content, false);
            let mut hb_trait: &mut dyn FnMut() -> bool = &mut hb_closure;
            let ok = {
                let _guard = unsafe {
                    PrefillAliveGuard::new(&rt.model, &mut hb_trait as *mut _ as *mut c_void)
                };
                rt.model.forward_prefill_simple(
                    &ids[from as usize..target as usize],
                    &mut st,
                    None,
                    true,
                    if target == n_pre { Some(&mut blk) } else { None },
                    &vision_spans,
                )
            };
            let will_publish = ok && target < n_pre && pcache_ready;
            unsafe {
                if rt.dense_ref().n_slots() > 1 {
                    rt.dense_mut().sync_devices();
                    rt.dense_mut().tp_reset_seq();
                } else if !will_publish {
                    // Single-slot: `pc.publish` queues `save_async` on `D.stream` strictly ordered
                    // after prefill kernels, then `sync_all`, so `sync_devices()` is redundant.
                    rt.dense_mut().sync_devices();
                }
            }
            rt.watch_prefill(false);
            if will_publish {
                let cache_slice = vis_pcache_ids.as_deref().unwrap_or(ids);
                let mut pc = rt.prefix_cache.lock();
                if stride_defer_on {
                    deferred_pre_ckpt.commit_with_locked(&mut pc);
                    let t_snap0 = Instant::now();
                    match pc.snapshot_roll() {
                        Ok(Some(snap)) => {
                            let snap_mib = (snap.bytes() as f64) / 1_048_576.0;
                            let snap_ms = t_snap0.elapsed().as_secs_f64() * 1000.0;
                            last_ckpt_pos = target;
                            deferred_pre_ckpt.inner = Some(DeferredPrefillCkpt {
                                rt: Arc::clone(rt),
                                slot,
                                ids: cache_slice[..target as usize].to_vec(),
                                snap,
                            });
                            aff_ui::log::err(&format!(
                                "prefix cache: deferred stride roll snapshot at {target}/{n_pre} tokens ({snap_mib:.1} MiB in {snap_ms:.1} ms)\n"
                            ));
                        }
                        Ok(None) => {}
                        Err(e) => {
                            aff_ui::log::err(&format!("prefix cache: {e}\n"));
                        }
                    }
                } else if let Err(e) = pc.publish(&cache_slice[..target as usize]) {
                    aff_ui::log::err(&format!("prefix cache: {e}\n"));
                } else {
                    last_ckpt_pos = target;
                    aff_ui::log::err(&format!(
                        "prefix cache: stride checkpoint at {target}/{n_pre} tokens\n"
                    ));
                }
            }
            ok
        };
        if !pre_ok || !sink("", Delta::Content, false) {
            Dashboard::global().stage(Stage::Serve, &rt.serve_addr.lock(), -1.0);
            res.finish_reason = "stop".into();
            let _ = sink("", Delta::Content, true);
            return res;
        }
        from = target;
    }

    let defer_ckpt_on = env_bool_default_on("AFF_PCACHE_DEFER_CKPT");
    if prefill_ckpt_pos == n_pre
        && pcache_ready
        && n_pre != 0
        && (n_pre as u64) >= (last_ckpt_pos as u64) + (pcache_block_tokens as u64)
    {
        let _step = rt.engine_mu.lock();
        unsafe {
            rt.dense_mut().set_slot(slot);
        }
        // Seed DSpark KV from prefill taps before publishing `n_pre` so a Turn-2
        // exact `from == n_pre` pcache restore gets valid draft KV without re-seeding.
        if rt.args.dspark_on && c.dspark_block > 0 && blk.tap_rows != 0 {
            if !rt.model.dspark_seed(blk.tap_rows, blk.tap_pos0) {
                aff_ui::log::fatal(&format!(
                    "fatal: dspark_seed refused {} positions at {}\n",
                    blk.tap_rows, blk.tap_pos0
                ));
                std::process::abort();
            }
            blk.tap_rows = 0;
            if rt.dense_ref().n_slots() > 1 {
                unsafe {
                    rt.dense_mut().sync_devices();
                    rt.dense_mut().tp_reset_seq();
                }
            }
        }
        let cache_slice = vis_pcache_ids.as_deref().unwrap_or(ids);
        let mut pc = rt.prefix_cache.lock();
        if defer_ckpt_on {
            // Release any prior stride snapshot so `snapshot_roll` reuses the pooled `RollBuf`.
            drop(deferred_pre_ckpt.inner.take());
            let t_snap0 = Instant::now();
            match pc.snapshot_roll() {
                Ok(Some(snap)) => {
                    let snap_mib = (snap.bytes() as f64) / 1_048_576.0;
                    let snap_ms = t_snap0.elapsed().as_secs_f64() * 1000.0;
                    last_ckpt_pos = n_pre;
                    deferred_pre_ckpt.inner = Some(DeferredPrefillCkpt {
                        rt: Arc::clone(rt),
                        slot,
                        ids: cache_slice[..n_pre as usize].to_vec(),
                        snap,
                    });
                    aff_ui::log::err(&format!(
                        "prefix cache: deferred roll snapshot at {n_pre} tokens ({snap_mib:.1} MiB in {snap_ms:.1} ms)\n"
                    ));
                }
                Ok(None) => {}
                Err(e) => {
                    aff_ui::log::err(&format!("prefix cache: {e}\n"));
                }
            }
        } else if let Err(e) = pc.publish(&cache_slice[..n_pre as usize]) {
            aff_ui::log::err(&format!("prefix cache: {e}\n"));
        } else {
            deferred_pre_ckpt.inner = None;
            last_ckpt_pos = n_pre;
            aff_ui::log::err(&format!(
                "prefix cache: prefill checkpoint at {n_pre} tokens\n"
            ));
        }
    }

    if rt.args.pcache_verify && n_pre != 0 {
        let _step = rt.engine_mu.lock();
        unsafe {
            rt.dense_mut().set_slot(slot);
        }
        const PART_NAMES: [&str; 6] = ["raw", "comp", "idx8", "idxscale", "hist", "idxhist"];
        let nrank = rt.dense_ref().ranks().min(AFF_GPU_MAX_DEVICES);
        let mut h = [1469598103934665603u64; AFF_GPU_MAX_DEVICES];
        let mut split = 0u32;
        let mut first_split = String::new();
        for r in &rt.pcache_regions {
            let Some(part) = kv_part_from_u8(r.part) else {
                continue;
            };
            let is_raw = part == AffKvPart::Raw;
            let rows = if r.ratio != 0 {
                (n_pre / r.ratio) as u64
            } else if is_raw {
                (n_pre as u64).min(c.sliding as u64)
            } else {
                r.rows
            };
            if rows == 0 {
                continue;
            }
            let lo = if is_raw {
                ((n_pre as u64) - rows) % r.rows
            } else {
                0
            };
            let n0 = rows.min(r.rows - lo);
            let n1 = rows - n0;
            let mut rh = [1469598103934665603u64; AFF_GPU_MAX_DEVICES];
            for rank in 0..nrank {
                if let Some(v) = rt
                    .dense_ref()
                    .kv_part_hash(part, r.layer, lo, n0, rank, rh[rank])
                {
                    rh[rank] = v;
                }
                if n1 != 0 {
                    if let Some(v) = rt
                        .dense_ref()
                        .kv_part_hash(part, r.layer, 0, n1, rank, rh[rank])
                    {
                        rh[rank] = v;
                    }
                }
                if let Some(v) = rt
                    .dense_ref()
                    .kv_part_hash(part, r.layer, lo, n0, rank, h[rank])
                {
                    h[rank] = v;
                }
                if n1 != 0 {
                    if let Some(v) = rt
                        .dense_ref()
                        .kv_part_hash(part, r.layer, 0, n1, rank, h[rank])
                    {
                        h[rank] = v;
                    }
                }
            }
            let region_split = (1..nrank).any(|rk| rh[rk] != rh[0]);
            if region_split {
                if split == 0 {
                    first_split = format!(
                        "{} layer {}",
                        PART_NAMES[(r.part as usize).min(5)],
                        r.layer
                    );
                }
                split += 1;
            }
            let mut cols = String::new();
            for &hv in &rh[..nrank] {
                cols.push_str(&format!(" {hv:016x}"));
            }
            aff_ui::log::err(&format!(
                "kv-region pos {n_pre} {:<8} L{:<2} rows {:<7}{cols}\n",
                PART_NAMES[(r.part as usize).min(5)],
                r.layer,
                rows
            ));
            if r.ratio != 0 {
                for q in 1..=4u64 {
                    let qn = rows * q / 4;
                    if qn == 0 {
                        continue;
                    }
                    let qh = rt
                        .dense_ref()
                        .kv_part_hash(part, r.layer, 0, qn, 0, 1469598103934665603u64)
                        .unwrap_or(0);
                    aff_ui::log::err(&format!(
                        "kv-quart pos {n_pre} {:<8} L{:<2} q{q} rows {:<7} {qh:016x}\n",
                        PART_NAMES[(r.part as usize).min(5)],
                        r.layer,
                        qn
                    ));
                }
            }
        }
        let mut totals = String::new();
        for (rank, &hv) in h[..nrank].iter().enumerate() {
            totals.push_str(&format!(" rank{rank} {hv:016x}"));
        }
        aff_ui::log::err(&format!(
            "kv-hash: pos {n_pre} restored {from} prefilled {} {totals}  cross-rank splits {split}/{}{}{}\n",
            n_pre - from,
            rt.pcache_regions.len(),
            if split != 0 { " first at " } else { "" },
            first_split
        ));
    }

    // Sampling config for this request.
    let mut sc = SamplerConfig {
        temperature: if req.has_temperature {
            req.temperature
        } else {
            1.0
        },
        top_p: if req.has_top_p { req.top_p } else { 0.95 },
        top_k: req.top_k,
        min_p: req.min_p,
        repeat_penalty: if req.has_repeat_penalty && req.repeat_penalty > 0.0 {
            req.repeat_penalty
        } else {
            rt.args.sample_cfg.repeat_penalty
        },
        repeat_last_n: if req.repeat_last_n != 0 {
            req.repeat_last_n
        } else {
            rt.args.sample_cfg.repeat_last_n
        },
        dry_delta: if req.dry_delta < 0.0 {
            0.0
        } else if req.dry_delta > 0.0 {
            req.dry_delta
        } else if !req.has_dry_delta && req.has_dry_multiplier {
            if req.dry_multiplier <= 0.0 {
                0.0
            } else if rt.args.sample_cfg.dry_delta == 0.0 {
                (req.dry_multiplier * 40.0).clamp(0.0, 100.0)
            } else {
                rt.args.sample_cfg.dry_delta
            }
        } else {
            rt.args.sample_cfg.dry_delta
        },
        dry_ngram: rt.args.sample_cfg.dry_ngram,
        dry_window: rt.args.sample_cfg.dry_window,
        dry_min_repeats: rt.args.sample_cfg.dry_min_repeats,
        seed: if req.seed != 0 {
            req.seed
        } else {
            random_seed_u64()
        },
    };
    let _ = &mut sc;

    let total_budget_i32 = total_budget.min(i32::MAX as u32) as i32;
    let env_think_budget = env_int("AFF_THINKING_TOKEN_BUDGET", 0).max(0);
    let raw_think_budget = if req.has_thinking_token_budget {
        req.thinking_token_budget.min(i32::MAX as u32) as i32
    } else {
        env_think_budget
    };
    let soft_close_frac_override = std::env::var("AFF_THINK_SOFT_CLOSE_FRAC")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite());
    let budget_limits = resolve_thinking_budget_limits(
        total_budget_i32,
        rt.args.think_reply_reserve,
        rt.args.think_max_frac,
        raw_think_budget,
        soft_close_frac_override,
    );
    let hesitation_max_4gram_repeat = rt.args.think_hesitation_max_ngram_repeat.max(0);
    let hesitation_min_tokens = env_int("AFF_THINK_HESITATION_MIN_TOK", 384).max(4);

    let arm_budget = !raw_mode
        && eo.thinking_mode == ThinkingMode::Thinking
        && !eo.suppress_final_think
        && !rt.think_close_ids.is_empty()
        && (total_budget as usize) > rt.think_close_ids.len() + 1
        && budget_limits.arm;
    let mut budget_opt = if arm_budget {
        let hook = BudgetHook {
            close_token_ids: rt.think_close_ids.clone(),
            marker_token_ids: rt.think_marker_ids.clone(),
            hard_limit_remaining: budget_limits.hard_limit_remaining,
            loop_span: 64,
            loop_repeats: rt.args.think_loop_repeats,
            freeze_enabled: rt.args.think_freeze_breaker,
            freeze_min_tokens: 512,
            freeze_window: 256,
            freeze_nl_thresh: 64,
            freeze_distinct_max: env_int("AFF_THINK_FREEZE_DISTINCT", 56).max(1),
            freeze_nl_token_ids: rt.think_nl_ids.clone(),
            freeze_nl_is_sorted: true,
            short_loop_span: env_int("AFF_THINK_SHORT_LOOP_SPAN", 16).max(0),
            short_loop_repeats: env_int("AFF_THINK_SHORT_LOOP_REPEATS", 3).max(0),
            short_loop_window: env_int("AFF_THINK_SHORT_LOOP_WINDOW", 1024).max(1),
            novelty_window: env_int("AFF_THINK_NOVELTY_WINDOW", 512).max(0),
            novelty_min_ratio: env_f32("AFF_THINK_NOVELTY_MIN", 0.28).clamp(0.0, 1.0),
            novelty_min_tokens: env_int("AFF_THINK_NOVELTY_MIN_TOKENS", 1024).max(0),
            short_novelty_window: env_int("AFF_THINK_SHORT_NOVELTY_WINDOW", 128).max(0),
            short_novelty_min_tokens: env_int("AFF_THINK_SHORT_NOVELTY_MIN_TOKENS", 160).max(0),
            short_novelty_min_ratio: env_f32("AFF_THINK_SHORT_NOVELTY_MIN", 0.20).clamp(0.0, 1.0),
            max_thinking_tokens: budget_limits.max_thinking_tokens,
            soft_close_tokens: budget_limits.soft_close_tokens,
            hesitation_max_4gram_repeat,
            hesitation_min_tokens,
            hesitation_window: 256,
        };
        Some(ThinkingBudget::new(Some(hook), total_budget_i32))
    } else {
        None
    };

    let gen_tm = if eo.thinking_mode == ThinkingMode::Thinking && !eo.suppress_final_think {
        ThinkingMode::Thinking
    } else {
        ThinkingMode::Chat
    };
    let think_ckpt_on = env_bool_default_on("AFF_PCACHE_THINK_CKPT");
    let mut think_ckpt_armed =
        think_ckpt_on && pcache_ready && !raw_mode && gen_tm == ThinkingMode::Thinking;
    let think_ckpt_was_armed = think_ckpt_armed;
    let think_ckpt_pending = Arc::new(AtomicBool::new(false));
    let think_ckpt_pending_chk = Arc::clone(&think_ckpt_pending);
    let dry_reset_on_think_close = env_bool_default_on("AFF_DRY_RESET_ON_THINK_CLOSE");
    let dry_floor_val = Arc::new(AtomicU64::new(prompt_len as u64));
    let dry_floor_emit = Arc::clone(&dry_floor_val);
    let in_tool_block = Arc::new(AtomicBool::new(false));
    let in_tool_block_emit = Arc::clone(&in_tool_block);
    let hist_len_tracker = Arc::new(AtomicU64::new(prompt_len as u64));
    let hist_len_emit = Arc::clone(&hist_len_tracker);

    let mut raw = String::new();
    let mut streamed = 0usize;
    let mut saw_marker = false;
    let mut marker_at: Option<usize> = None;
    let mut tool_scan = ToolBlockScanState::default();
    let mut open_think = !raw_mode && gen_tm == ThinkingMode::Thinking;
    let mut think_streamed = 0usize;
    let mut counted_think_tokens = 0u32;

    *rt.run_view.lock() = RunView {
        prompt_tokens: prompt_len as u64,
        target: total_budget as u64,
        base_hist: prompt_len,
        prefill_rate: 0.0,
        t0: Instant::now(),
    };
    let p_before = rt.model.profile();
    let t_dec0 = Instant::now();

    let eos_id = rt.tok.as_ref().map_or(-1, |t| t.eos());
    let first_tok = ids.last().copied().unwrap_or(1);

    let last_ckpt_shared = Arc::new(AtomicU64::new(last_ckpt_pos as u64));
    let last_ckpt_cb = Arc::clone(&last_ckpt_shared);
    let hist_for_ckpt: Rc<RefCell<Vec<u32>>> = Rc::new(RefCell::new(if think_ckpt_was_armed {
        Vec::with_capacity(2048)
    } else {
        Vec::new()
    }));
    let hist_for_ckpt_emit = Rc::clone(&hist_for_ckpt);
    let rt_ckpt = Arc::clone(rt);
    let base_ids_for_ckpt: Option<Arc<[u32]>> = if think_ckpt_was_armed {
        Some(Arc::from(vis_pcache_ids.as_deref().unwrap_or(ids)))
    } else {
        None
    };
    let mut hist = if use_preencoded {
        req.preencoded_ids.clone()
    } else {
        owned_ids
    };

    let made = spec_decode_with_tool_flag(
        &rt.model,
        rt.as_ref(),
        &rt.ema_buckets,
        &rt.suffix_pool,
        rt.args.dspark_on,
        rt.args.no_routed,
        slot,
        &mut st,
        &blk,
        first_tok,
        &mut hist,
        total_budget,
        req.ignore_eos,
        |id| {
            let cur_hist_len = hist_len_emit.fetch_add(1, Ordering::Relaxed) + 1;
            if think_ckpt_armed {
                hist_for_ckpt_emit.borrow_mut().push(id);
            }
            if eos_id >= 0 && id == eos_id as u32 && !req.ignore_eos {
                return false;
            }
            if let Some(ref tok) = rt.tok {
                if tok.vocab_size() > 0 {
                    let bytes = tok.decode_one(id);
                    if let Ok(s) = std::str::from_utf8(bytes) {
                        raw.push_str(s);
                    } else {
                        raw.push_str(&String::from_utf8_lossy(bytes));
                    }
                }
            }
            if raw_mode {
                let mut safe = raw.len();
                let mut stopped = false;
                for stop in &req.stop {
                    if stop.is_empty() {
                        continue;
                    }
                    if let Some(rel) = raw[streamed..].find(stop.as_str()) {
                        let at = streamed + rel;
                        if at < safe {
                            safe = at;
                            stopped = true;
                        }
                    }
                }
                if !stopped {
                    let orig_safe = safe;
                    let mut min_safe = orig_safe;
                    for stop in &req.stop {
                        min_safe = min_safe.min(trailing_overlap_holdback(
                            &raw, streamed, orig_safe, stop,
                        ));
                    }
                    safe = streamed.max(utf8_safe_end(raw.as_bytes(), min_safe));
                }
                if safe > streamed {
                    let prev = streamed;
                    streamed = safe;
                    if !sink(&raw[prev..safe], Delta::Content, false) {
                        return false;
                    }
                }
                if stopped {
                    raw.truncate(safe);
                }
                return !stopped;
            }

            if open_think {
                let te = raw[think_streamed..].find(K_THINK_END).map(|r| think_streamed + r);
                let mut safe_r = te.unwrap_or(raw.len());
                if te.is_none() {
                    safe_r = trailing_overlap_holdback(&raw, think_streamed, safe_r, K_THINK_END);
                    safe_r = think_streamed.max(utf8_safe_end(raw.as_bytes(), safe_r));
                }
                if safe_r > think_streamed {
                    let prev = think_streamed;
                    think_streamed = safe_r;
                    if !sink(&raw[prev..safe_r], Delta::Reasoning, false) {
                        return false;
                    }
                }
                let Some(te_pos) = te else {
                    counted_think_tokens += 1;
                    return true;
                };
                open_think = false;
                if dry_reset_on_think_close {
                    dry_floor_emit.store(cur_hist_len, Ordering::Relaxed);
                }
                streamed = te_pos + K_THINK_END.len();
                if think_ckpt_armed {
                    think_ckpt_armed = false;
                    let lcp = last_ckpt_shared.load(Ordering::Relaxed);
                    if cur_hist_len >= lcp + (pcache_block_tokens as u64) {
                        think_ckpt_pending.store(true, Ordering::Release);
                    }
                }
            }

            if saw_marker {
                if let Some(ma) = marker_at {
                    if let Some(ce) = tool_scan.scan(&raw, ma) {
                        raw.truncate(ce);
                        return false;
                    }
                }
                return sink("", Delta::Content, false);
            }

            let mut at: Option<usize> = None;
            for m in K_TOOL_SENTINELS {
                if let Some(rel) = raw[streamed..].find(m) {
                    let pos = streamed + rel;
                    at = Some(at.map_or(pos, |prev| prev.min(pos)));
                }
            }
            if let Some(pos) = at {
                saw_marker = true;
                in_tool_block_emit.store(true, Ordering::Relaxed);
                if marker_at.is_none() {
                    marker_at = Some(pos);
                }
            }
            let mut safe = at.unwrap_or(raw.len());

            let mut stop_at: Option<usize> = None;
            for sp in &req.stop {
                if sp.is_empty() {
                    continue;
                }
                if let Some(rel) = raw[streamed..].find(sp.as_str()) {
                    let s = streamed + rel;
                    stop_at = Some(stop_at.map_or(s, |prev| prev.min(s)));
                }
            }
            let hit_stop = stop_at.is_some_and(|s| s <= safe);
            if hit_stop {
                safe = stop_at.unwrap();
            }

            if !saw_marker && !hit_stop {
                let orig_safe = safe;
                let mut min_safe = orig_safe;
                for sen in K_TOOL_SENTINELS {
                    min_safe = min_safe.min(trailing_overlap_holdback(
                        &raw, streamed, orig_safe, sen,
                    ));
                }
                for sen in &req.stop {
                    min_safe = min_safe.min(trailing_overlap_holdback(
                        &raw, streamed, orig_safe, sen,
                    ));
                }
                safe = streamed.max(utf8_safe_end(raw.as_bytes(), min_safe));
            }
            if safe > streamed {
                let prev = streamed;
                streamed = safe;
                if !sink(&raw[prev..safe], Delta::Content, false) {
                    return false;
                }
            }
            if hit_stop {
                raw.truncate(stop_at.unwrap());
                return false;
            }
            true
        },
        Some(&sc),
        None,
        budget_opt.as_mut(),
        if think_ckpt_was_armed {
            Some(move || think_ckpt_pending_chk.swap(false, Ordering::AcqRel))
        } else {
            None
        },
        if think_ckpt_was_armed {
            Some(move |pub_pos: u32| {
                if pub_pos == 0 {
                    return;
                }
                let Some(ref base) = base_ids_for_ckpt else {
                    return;
                };
                let gen = std::mem::take(&mut *hist_for_ckpt.borrow_mut());
                let len = (pub_pos as usize).min(base.len() + gen.len());
                if len == 0 {
                    return;
                }
                let mut pc = rt_ckpt.prefix_cache.lock();
                let pub_res = if len <= base.len() {
                    pc.publish(&base[..len])
                } else {
                    let mut full = Vec::with_capacity(len);
                    full.extend_from_slice(base);
                    full.extend_from_slice(&gen[..len - base.len()]);
                    pc.publish(&full)
                };
                if let Err(e) = pub_res {
                    aff_ui::log::err(&format!("prefix cache: {e}\n"));
                } else {
                    last_ckpt_cb.store(len as u64, Ordering::Relaxed);
                    aff_ui::log::err(&format!(
                        "prefix cache: think-close checkpoint at {len} tokens\n"
                    ));
                }
            })
        } else {
            None
        },
        Some(dry_floor_val.as_ref()),
        sfx_handle,
        Some(in_tool_block.as_ref()),
    );

    let t_dec_end = Instant::now();
    if let Some(ref b) = budget_opt {
        if b.force_closed() {
            aff_ui::log::err(&format!(
                "server: thinking budget force-closed </think> at {}/{total_budget} tokens (reason={})\n",
                b.thought_tokens(),
                b.close_reason()
            ));
        }
    }
    res.prompt_tokens = prompt_len as u32;
    res.completion_tokens = made;
    res.reasoning_tokens = budget_opt
        .as_ref()
        .map_or(counted_think_tokens, |b| b.thought_tokens() as u32);
    Dashboard::global().stage(Stage::Serve, &rt.serve_addr.lock(), -1.0);

    // Replace vision-token placeholders in `hist[..prompt_len]` with their SHA-keyed virtual IDs
    // before publishing to `aff-pcache`, keeping generated tokens past `prompt_len` verbatim.
    if let Some(ref cids) = vis_pcache_ids {
        if hist.len() >= prompt_len && cids.len() == prompt_len {
            hist[..prompt_len].copy_from_slice(cids);
        }
    }

    // Prefix cache post-turn publish (or deferred post_send after SSE flush).
    if pcache_ready && !hist.is_empty() {
        let post_sse = env_bool_default_on("AFF_PCACHE_POST_SSE");
        let cache_end = if raw_mode && total_budget == 1 {
            prompt_len
        } else {
            hist.len()
        };
        let upto = (st.pos as usize).min(cache_end) as u32;
        {
            let _step = rt.engine_mu.lock();
            unsafe {
                rt.dense_mut().set_slot(slot);
            }
            if st.pos > upto {
                if upto < n_pre && deferred_pre_ckpt.inner.is_some() {
                    let mut pc = rt.prefix_cache.lock();
                    deferred_pre_ckpt.commit_with_locked(&mut pc);
                }
                rt.model.rollback(&mut st, upto);
            }
            if !post_sse && (upto != 0 || deferred_pre_ckpt.inner.is_some()) {
                let t_pub0 = Instant::now();
                let mut pc = rt.prefix_cache.lock();
                let def_matches_upto = deferred_pre_ckpt
                    .inner
                    .as_ref()
                    .is_some_and(|d| d.ids.len() == upto as usize);
                if upto != 0 && !def_matches_upto {
                    if let Err(e) = pc.publish(&hist[..upto as usize]) {
                        aff_ui::log::err(&format!("prefix cache: {e}\n"));
                    }
                }
                deferred_pre_ckpt.commit_with_locked(&mut pc);
                let pub_ms = t_pub0.elapsed().as_secs_f64() * 1000.0;
                if pub_ms > 10.0 {
                    aff_ui::log::err(&format!(
                        "prefix cache: published {upto} tokens in {pub_ms:.1} ms\n"
                    ));
                }
            }
        }
        if post_sse && (upto != 0 || deferred_pre_ckpt.inner.is_some()) {
            let rt_pub = Arc::clone(rt);
            let pub_ids = hist;
            let mut def_guard = deferred_pre_ckpt;
            res.post_send = Some(Box::new(move || {
                let _step = rt_pub.engine_mu.lock();
                unsafe {
                    rt_pub.dense_mut().set_slot(slot);
                }
                let t_pub0 = Instant::now();
                let def_opt = def_guard.inner.take();
                let def_matches_upto = def_opt
                    .as_ref()
                    .is_some_and(|d| d.ids.len() == upto as usize);
                let mut pc = rt_pub.prefix_cache.lock();
                if upto != 0 && !def_matches_upto {
                    if let Err(e) = pc.publish(&pub_ids[..upto as usize]) {
                        aff_ui::log::err(&format!("prefix cache: {e}\n"));
                    }
                }
                if let Some(def) = def_opt {
                    commit_deferred_ckpt(&mut pc, def);
                }
                let pub_ms = t_pub0.elapsed().as_secs_f64() * 1000.0;
                if pub_ms > 10.0 {
                    aff_ui::log::err(&format!(
                        "prefix cache: published {upto} tokens in {pub_ms:.1} ms\n"
                    ));
                }
            }));
        }
    }

    {
        let pa = rt.model.profile();
        let nb = pa.blocks - p_before.blocks;
        let nd = pa.drafted - p_before.drafted;
        let na = pa.accepted - p_before.accepted;
        let el = t_dec_end.duration_since(t_dec0).as_secs_f64();
        aff_ui::log::err(&format!(
            "slot {slot}: {made} tok in {el:.2}s ({:.1} t/s), {nb} blocks, {nd} drafted, {na} accepted ({:.1}%, {:.2} tok/block)\n",
            if el > 0.0 { (made as f64) / el } else { 0.0 },
            if nd != 0 { 100.0 * (na as f64) / (nd as f64) } else { 0.0 },
            if nb != 0 { (made as f64) / (nb as f64) } else { 0.0 }
        ));
    }

    let hit_budget = total_budget != 0 && made >= total_budget;
    if open_think {
        if think_streamed < raw.len() {
            let _ = sink(&raw[think_streamed..], Delta::Reasoning, false);
        }
    } else if !saw_marker && streamed < raw.len() {
        let _ = sink(&raw[streamed..], Delta::Content, false);
    }

    let clean_raw = raw;
    if raw_mode {
        res.content = clean_raw;
        res.finish_reason = if hit_budget { "length" } else { "stop" }.into();
        let _ = sink("", Delta::Content, true);
        return res;
    }

    let with_eos = format!("{clean_raw}{K_EOS_STR}");
    let pm = parse_completion(&with_eos, gen_tm);
    let recover_unclosed_think_json = env_bool_default_on("AFF_RECOVER_UNCLOSED_THINK_JSON");
    if gen_tm == ThinkingMode::Thinking && !clean_raw.contains(K_THINK_END) {
        let recovered = parse_completion(&with_eos, ThinkingMode::Chat);
        if recovered.ok && !recovered.tool_calls.is_empty() {
            res.reasoning_content = recovered.content;
            static TC_SEQ: AtomicU64 = AtomicU64::new(0);
            let tseq = TC_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
            for (i, tc) in recovered.tool_calls.into_iter().enumerate() {
                res.tool_calls.push(ToolCallIO {
                    id: format!("call_{tseq}_{i}"),
                    name: tc.name.into_owned(),
                    arguments: tc.arguments.into_owned(),
                    ns: tc.ns.into_owned(),
                });
            }
            res.finish_reason = "tool_calls".into();
        } else if let Some((prefix, json_blk)) = (recover_unclosed_think_json
            && !req.response_format.is_empty()
            && recovered.tool_calls.is_empty())
        .then(|| extract_trailing_json_block(&clean_raw))
        .flatten()
        {
            res.reasoning_content = prefix.to_string();
            res.content = json_blk.to_string();
            res.finish_reason = if hit_budget { "length" } else { "stop" }.into();
            aff_ui::log::err(&format!(
                "server: recovered trailing JSON block ({} bytes) from unclosed <think> response\n",
                res.content.len()
            ));
        } else if hit_budget {
            res.reasoning_content = clean_raw;
            res.finish_reason = "length".into();
            let why = if floored {
                "--max-tokens-floor"
            } else if req.has_max_tokens {
                "max_tokens"
            } else {
                "the context left after the prompt"
            };
            aff_ui::log::err(&format!(
                "server: the reasoning block did not close within the {total_budget} token budget ({why}), so there is no answer to return. Raise it with --max-tokens-floor, or send thinking_mode \"chat\" to spend the whole budget on the answer.\n"
            ));
        } else {
            res.reasoning_content = clean_raw;
            res.finish_reason = "stop".into();
            aff_ui::log::err(&format!(
                "server: the reasoning block ended early at {made}/{total_budget} tokens before </think>; returning finish_reason \"stop\" with reasoning_content only.\n"
            ));
        }
    } else if !pm.ok {
        let (rc, ct) = split_thinking_fallback(&clean_raw, gen_tm);
        res.reasoning_content = rc.to_string();
        res.content = ct.to_string();
        aff_ui::log::err(&format!(
            "server: unframed completion ({}); preserved {} split\n",
            pm.error,
            if res.reasoning_content.is_empty() {
                "raw"
            } else {
                "thinking"
            }
        ));
        res.finish_reason = "stop".into();
    } else {
        res.content = pm.content;
        res.reasoning_content = pm.reasoning_content;
        static TC_SEQ_OK: AtomicU64 = AtomicU64::new(0);
        let tseq = if pm.tool_calls.is_empty() {
            0
        } else {
            TC_SEQ_OK.fetch_add(1, Ordering::Relaxed) + 1
        };
        for (i, tc) in pm.tool_calls.into_iter().enumerate() {
            res.tool_calls.push(ToolCallIO {
                id: format!("call_{tseq}_{i}"),
                name: tc.name.into_owned(),
                arguments: tc.arguments.into_owned(),
                ns: tc.ns.into_owned(),
            });
        }
        res.finish_reason = if res.tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        }
        .into();
    }
    if hit_budget && res.finish_reason == "stop" {
        res.finish_reason = "length".into();
    }
    let _ = sink("", Delta::Content, true);
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use aff_pcache::{KvIo, KvRegion, PrefixCache, PrefixCacheOptions};
    use std::sync::Mutex;

    static ENV_MU: Mutex<()> = Mutex::new(());

    #[test]
    fn aff_pcache_prefill_ckpt_gating_and_turn2_restore_hit() {
        let _lk = ENV_MU.lock().unwrap();
        let prev = std::env::var("AFF_PCACHE_PREFILL_CKPT").ok();
        let prev_def = std::env::var("AFF_PCACHE_DEFER_CKPT").ok();
        std::env::set_var("AFF_PCACHE_PREFILL_CKPT", "0");
        assert!(!env_bool_default_on("AFF_PCACHE_PREFILL_CKPT"));
        std::env::set_var("AFF_PCACHE_PREFILL_CKPT", "1");
        assert!(env_bool_default_on("AFF_PCACHE_PREFILL_CKPT"));
        std::env::remove_var("AFF_PCACHE_DEFER_CKPT");
        assert!(env_bool_default_on("AFF_PCACHE_DEFER_CKPT"));
        std::env::set_var("AFF_PCACHE_DEFER_CKPT", "0");
        assert!(!env_bool_default_on("AFF_PCACHE_DEFER_CKPT"));
        std::env::set_var("AFF_PCACHE_DEFER_CKPT", "1");
        assert!(env_bool_default_on("AFF_PCACHE_DEFER_CKPT"));

        struct Ctx {
            ring: Vec<u8>,
            app: Vec<u8>,
        }
        unsafe extern "C" fn save(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            dst: *mut c_void,
        ) -> bool {
            let c = &*(ctx as *const Ctx);
            if part == 0 {
                std::ptr::copy_nonoverlapping(c.ring.as_ptr(), dst as *mut u8, 4096);
            } else {
                let off = (row0 * 256) as usize;
                let len = (nrows * 256) as usize;
                std::ptr::copy_nonoverlapping(c.app.as_ptr().add(off), dst as *mut u8, len);
            }
            true
        }
        unsafe extern "C" fn load(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            src: *const c_void,
        ) -> bool {
            let c = &mut *(ctx as *mut Ctx);
            if part == 0 {
                std::ptr::copy_nonoverlapping(src as *const u8, c.ring.as_mut_ptr(), 4096);
            } else {
                let off = (row0 * 256) as usize;
                let len = (nrows * 256) as usize;
                std::ptr::copy_nonoverlapping(src as *const u8, c.app.as_mut_ptr().add(off), len);
            }
            true
        }

        let dir = std::env::temp_dir().join(format!("aff_cli_prefill_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sim = Box::new(Ctx {
            ring: vec![0x7Au8; 4096],
            app: (0..512 * 256).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect(),
        });
        let regions = [
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 256,
                rows: 512,
                ratio: 1,
            },
        ];
        let io = KvIo {
            save: Some(save),
            load: Some(load),
            ctx: &mut *sim as *mut Ctx as *mut c_void,
            ..KvIo::default()
        };
        let block_tokens = 64u32;
        let opt = PrefixCacheOptions {
            dir: dir.to_string_lossy().into_owned(),
            budget_bytes: 64 << 20,
            block_tokens,
            persistent: false,
            queue_depth: 2,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let mut pc = PrefixCache::new();
        pc.open(opt, &regions, io, 0xCAFE_BABE_0000_0001).unwrap();

        let prefill_ckpt_on = env_bool_default_on("AFF_PCACHE_PREFILL_CKPT");
        for &(n_pre, exp_blocks) in &[(128u32, 2u32), (90u32, 1u32)] {
            let last_ckpt_pos = 0u32;
            let prefill_ckpt_pos = if prefill_ckpt_on { n_pre } else { 0 };
            assert_eq!(prefill_ckpt_pos, n_pre);
            assert!((n_pre as u64) >= (last_ckpt_pos as u64) + (block_tokens as u64));

            let base_id = n_pre * 1000;
            let turn1_ids: Vec<u32> = (0..n_pre).map(|i| base_id + i).collect();
            for (i, b) in sim.app.iter_mut().enumerate() {
                *b = ((i * 17 + 3) & 0xFF) as u8;
            }
            pc.publish(&turn1_ids).unwrap();
            pc.drain();

            let mut turn2_ids = turn1_ids;
            turn2_ids.extend((n_pre..n_pre + 32).map(|i| base_id + i));
            let mut matched_blocks = 0u32;
            let hit = pc.lookup(&turn2_ids, Some(&mut matched_blocks));
            assert_eq!(hit, n_pre);
            assert_eq!(matched_blocks, exp_blocks);
            sim.ring.fill(0);
            sim.app.fill(0);
            pc.restore(&turn2_ids, hit).unwrap();
            assert!(sim.ring.iter().all(|&b| b == 0x7A));
            for i in 0..(n_pre as usize) * 256 {
                assert_eq!(sim.app[i], ((i * 17 + 3) & 0xFF) as u8);
            }
        }

        pc.close();
        let _ = std::fs::remove_dir_all(&dir);
        match prev {
            Some(v) => std::env::set_var("AFF_PCACHE_PREFILL_CKPT", v),
            None => std::env::remove_var("AFF_PCACHE_PREFILL_CKPT"),
        }
        match prev_def {
            Some(v) => std::env::set_var("AFF_PCACHE_DEFER_CKPT", v),
            None => std::env::remove_var("AFF_PCACHE_DEFER_CKPT"),
        }
    }

    #[test]
    fn render_token_cache_matches_uncached_bit_for_bit() {
        // Minimal byte-level BPE tokenizer containing DeepSeek special role/thinking/DSML tokens.
        let mut vocab_entries = Vec::new();
        let mut cps = [-1i32; 256];
        let mut n = 0i32;
        for b in 0..256 {
            if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                cps[b] = b as i32;
            }
        }
        for b in 0..256 {
            if cps[b] < 0 {
                cps[b] = 256 + n;
                n += 1;
            }
            let s = char::from_u32(cps[b] as u32).unwrap().to_string();
            vocab_entries.push((s, b));
        }
        let sp = &vocab_entries[b' ' as usize].0.clone();
        let merges = [
            ("h", "e"),
            ("he", "l"),
            ("hel", "l"),
            ("hell", "o"),
            (sp.as_str(), "w"),
            (&format!("{sp}w"), "o"),
            (&format!("{sp}wo"), "r"),
            (&format!("{sp}wor"), "l"),
            (&format!("{sp}worl"), "d"),
            ("t", "h"),
            ("th", "e"),
        ];
        let mut next_id = 256usize;
        for (a, b) in merges {
            vocab_entries.push((format!("{a}{b}"), next_id));
            next_id += 1;
        }
        let vocab_json: String = vocab_entries
            .iter()
            .map(|(k, id)| format!("      \"{}\": {id}", k.replace('\\', "\\\\").replace('"', "\\\"")))
            .collect::<Vec<_>>()
            .join(",\n");
        let merges_json: String = merges
            .iter()
            .map(|(a, b)| {
                let p = format!("{a} {b}");
                format!("      \"{}\"", p.replace('\\', "\\\\").replace('"', "\\\""))
            })
            .collect::<Vec<_>>()
            .join(",\n");
        let added = [
            (1000, "<｜begin▁of▁sentence｜>"),
            (1001, "<｜end▁of▁sentence｜>"),
            (1002, "<｜User｜>"),
            (1003, "<｜Assistant｜>"),
            (1004, "<｜System｜>"),
            (1005, "<think>"),
            (1006, "</think>"),
            (1007, "<｜latest_reminder｜>"),
            (1008, "｜DSML｜"),
        ];
        let added_json: String = added
            .iter()
            .map(|(id, c)| format!("    {{\"id\": {id}, \"content\": \"{c}\", \"special\": true}}"))
            .collect::<Vec<_>>()
            .join(",\n");
        let tok_json = format!(
            "{{\n  \"model\": {{\n    \"vocab\": {{\n{vocab_json}\n    }},\n    \"merges\": [\n{merges_json}\n    ]\n  }},\n  \"added_tokens\": [\n{added_json}\n  ]\n}}\n"
        );
        let tok = aff_tokenizer::Tokenizer::load_str(&tok_json).unwrap();

        let long_sys = "hello world the ".repeat(45);
        let mut sys = ChatMsg::new("system", long_sys.as_str());
        sys.tools.push(ToolDef::borrowed(
            r#"{"name":"lookup","description":"Look up symbols","parameters":{"type":"object"}}"#,
            "",
            "",
        ));
        let mut msgs = vec![
            sys,
            ChatMsg::new("user", "hello world ".repeat(55)),
            ChatMsg {
                role: Cow::Borrowed("assistant"),
                reasoning_content: Cow::Owned("the hello world ".repeat(50)),
                content: Cow::Owned("answer hello world ".repeat(50)),
                tool_calls: vec![ToolCall::borrowed("c1", "lookup", r#"{"q":"hello"}"#, "")],
                ..Default::default()
            },
            ChatMsg::new("tool", "tool result hello world ".repeat(50)),
            ChatMsg::new("user", "follow up question"),
        ];

        let cache = RenderTokenCache::new(RENDER_TOKEN_CACHE_CAP);
        for &v41 in &[false, true] {
            for &drop_thinking in &[false, true] {
                let eo = EncodeOpts {
                    v41,
                    drop_thinking,
                    thinking_mode: ThinkingMode::Thinking,
                    reasoning_effort: ReasoningEffort::High,
                    add_bos: true,
                    effort_budget: 90,
                    suppress_final_think: false,
                };
                let uncached = encode_chat_tokens(None, &tok, &msgs, &eo);
                let cached_1 = encode_chat_tokens(Some(&cache), &tok, &msgs, &eo);
                let cached_2 = encode_chat_tokens(Some(&cache), &tok, &msgs, &eo);
                assert_eq!(cached_1, uncached);
                assert_eq!(cached_2, uncached);
            }
        }
        assert!(!cache.is_empty());

        // Appending a new turn preserves bit-for-bit equality while reusing cached spans.
        msgs.push(ChatMsg::new("assistant", "more output ".repeat(50)));
        msgs.push(ChatMsg::new("user", "next turn"));
        let eo = EncodeOpts::default();
        assert_eq!(
            encode_chat_tokens(Some(&cache), &tok, &msgs, &eo),
            encode_chat_tokens(None, &tok, &msgs, &eo)
        );
    }

    #[test]
    fn vit_cache_lru_hit_and_eviction() {
        let cache = VitEmbedCache::new(2);
        let k1 = sha256_bytes(b"img-1");
        let k2 = sha256_bytes(b"img-2");
        let k3 = sha256_bytes(b"img-3");
        let v1 = Arc::new((vec![1.0f32; 8], 2));
        let v2 = Arc::new((vec![2.0f32; 8], 2));
        let v3 = Arc::new((vec![3.0f32; 8], 2));

        cache.insert(k1, Arc::clone(&v1));
        cache.insert(k2, Arc::clone(&v2));
        assert_eq!(cache.len(), 2);
        // Touch k1 so k2 becomes least-recently-used.
        let hit = cache.get(&k1).unwrap();
        assert_eq!(hit.0[0], 1.0);

        cache.insert(k3, Arc::clone(&v3));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());

        let disabled = VitEmbedCache::new(0);
        disabled.insert(k1, v1);
        assert_eq!(disabled.len(), 0);
        assert!(disabled.get(&k1).is_none());
    }

    #[test]
    fn vision_pcache_ids_distinct_and_deterministic() {
        let base_ids: Vec<u32> = (0..1024).map(|i| 10 + i).collect();
        let d1 = sha256_bytes(b"png-alpha");
        let d2 = sha256_bytes(b"png-beta");

        let c1_a = build_pcache_ids(&base_ids, &[(100, 92, d1)]);
        let c1_b = build_pcache_ids(&base_ids, &[(100, 92, d1)]);
        let c2 = build_pcache_ids(&base_ids, &[(100, 92, d2)]);

        assert_eq!(c1_a, c1_b);
        assert_eq!(c1_a[..100], base_ids[..100]);
        assert_eq!(c1_a[192..], base_ids[192..]);
        assert_ne!(c1_a[100..192], c2[100..192]);
        for &tid in &c1_a[100..192] {
            assert_ne!(tid & 0x8000_0000, 0);
        }
    }

    #[test]
    fn vision_pcache_roundtrip_restore_past_image() {
        struct Sim {
            ring: Vec<u8>,
            app: Vec<u8>,
        }
        unsafe extern "C" fn save(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            dst: *mut c_void,
        ) -> bool {
            let s = &*(ctx as *const Sim);
            if part == 0 {
                std::ptr::copy_nonoverlapping(s.ring.as_ptr(), dst as *mut u8, 4096);
            } else {
                let off = (row0 * 256) as usize;
                let len = (nrows * 256) as usize;
                std::ptr::copy_nonoverlapping(s.app.as_ptr().add(off), dst as *mut u8, len);
            }
            true
        }
        unsafe extern "C" fn load(
            ctx: *mut c_void,
            part: u8,
            _layer: u32,
            _rank: u32,
            row0: u64,
            nrows: u64,
            src: *const c_void,
        ) -> bool {
            let s = &mut *(ctx as *mut Sim);
            if part == 0 {
                std::ptr::copy_nonoverlapping(src as *const u8, s.ring.as_mut_ptr(), 4096);
            } else {
                let off = (row0 * 256) as usize;
                let len = (nrows * 256) as usize;
                std::ptr::copy_nonoverlapping(src as *const u8, s.app.as_mut_ptr().add(off), len);
            }
            true
        }

        let dir = std::env::temp_dir().join(format!("aff_cli_vis_pcache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sim = Box::new(Sim {
            ring: vec![0x5Au8; 4096],
            app: (0..256 * 256).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect(),
        });
        let regions = [
            KvRegion {
                part: 0,
                layer: 0,
                row_bytes: 4096,
                rows: 1,
                ratio: 0,
            },
            KvRegion {
                part: 1,
                layer: 0,
                row_bytes: 256,
                rows: 256,
                ratio: 1,
            },
        ];
        let io = KvIo {
            save: Some(save),
            load: Some(load),
            ctx: &mut *sim as *mut Sim as *mut c_void,
            ..KvIo::default()
        };
        let opt = PrefixCacheOptions {
            dir: dir.to_string_lossy().into_owned(),
            budget_bytes: 32 << 20,
            block_tokens: 64,
            persistent: false,
            queue_depth: 2,
            ckpt_percent: 25,
            ranks: 1,
            delta: true,
        };
        let mut pc = PrefixCache::new();
        pc.open(opt, &regions, io, 0xCAFE_0000_0000_0012).unwrap();

        let mut base = vec![42u32; 192];
        for (i, t) in base.iter_mut().enumerate() {
            *t = 100 + i as u32;
        }
        // Place image span inside block 1 (tokens 80..120) so blocks 0, 1, 2 exist after image.
        pc.publish(&base[..64]).unwrap();
        let vis_a = build_pcache_ids(&base, &[(80, 40, sha256_bytes(b"screenshot-A"))]);
        let vis_b = build_pcache_ids(&base, &[(80, 40, sha256_bytes(b"screenshot-B"))]);
        pc.publish(&vis_a).unwrap();
        pc.drain();

        // Turn 2 with same screenshot restores ALL 192 tokens (including post-image block 2).
        let mut turn2_same = vis_a.clone();
        turn2_same.extend(500..520);
        let mut blks = 0u32;
        let hit_same = pc.lookup(&turn2_same, Some(&mut blks));
        assert_eq!(hit_same, 192);
        assert_eq!(blks, 3);
        sim.app.fill(0);
        pc.restore(&turn2_same, hit_same).unwrap();
        for i in 0..192 * 256 {
            assert_eq!(sim.app[i], ((i * 13 + 7) & 0xFF) as u8);
        }

        // Turn 3 swapping screenshot at same span stops at pre-image block 0 (64 tokens), zero false hit!
        let mut turn3_diff = vis_b;
        turn3_diff.extend(500..520);
        let mut blks_diff = 0u32;
        let hit_diff = pc.lookup(&turn3_diff, Some(&mut blks_diff));
        assert_eq!(hit_diff, 64);
        assert_eq!(blks_diff, 1);

        pc.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_trailing_json_block_handles_nested_and_strings() {
        let obj_text = "Let me think... done.\n{\"answer\": \"brace } inside\", \"nested\": {\"k\": [1, 2]}}\n  ";
        let (p, j) = extract_trailing_json_block(obj_text).expect("should recover object");
        assert_eq!(p, "Let me think... done.");
        assert_eq!(j, "{\"answer\": \"brace } inside\", \"nested\": {\"k\": [1, 2]}}");

        let arr_text = "Plan: [1, \"escaped \\\"quote\\\" ]\", {\"a\": true}]";
        let (pa, ja) = extract_trailing_json_block(arr_text).expect("should recover array");
        assert_eq!(pa, "Plan:");
        assert_eq!(ja, "[1, \"escaped \\\"quote\\\" ]\", {\"a\": true}]");

        assert!(extract_trailing_json_block("just plain text without json").is_none());
        assert!(extract_trailing_json_block("broken {\"a\": 1").is_none());
        assert!(extract_trailing_json_block("mismatched {\"a\": [1, 2}").is_none());
        assert!(extract_trailing_json_block("invalid {not: json}").is_none());
        assert!(extract_trailing_json_block("cite [ref]").is_none());
    }

    #[test]
    fn resolve_thinking_budget_limits_protects_reply_for_explicit_and_default() {
        // Default (no explicit thinking_token_budget): max_tokens - reply_reserve obeys think_max_frac.
        let lim_24k = resolve_thinking_budget_limits(24576, 4096, 0.75, 0, Some(0.70));
        assert!(lim_24k.arm);
        assert_eq!(lim_24k.hard_limit_remaining, 4096);
        assert_eq!(lim_24k.max_thinking_tokens, 18432);
        assert_eq!(lim_24k.soft_close_tokens, 12902);

        // Short max_tokens (256, 512) with default reserve=4096 never starves visible reply.
        let lim_256 = resolve_thinking_budget_limits(256, 4096, 0.75, 0, None);
        assert_eq!(lim_256.hard_limit_remaining, 128);
        assert_eq!(lim_256.max_thinking_tokens, 128);
        assert_eq!(lim_256.soft_close_tokens, 0);

        let lim_512 = resolve_thinking_budget_limits(512, 4096, 0.75, 4096, None);
        assert_eq!(lim_512.hard_limit_remaining, 256);
        assert_eq!(lim_512.max_thinking_tokens, 256);
        assert_eq!(lim_512.soft_close_tokens, 179);

        // Short max_tokens with reserve=0 still enforces proportional cap (75% think, 25% reply).
        let lim_256_nores = resolve_thinking_budget_limits(256, 0, 0.75, 4096, None);
        assert!(lim_256_nores.arm);
        assert_eq!(lim_256_nores.hard_limit_remaining, 0);
        assert_eq!(lim_256_nores.max_thinking_tokens, 192);
        assert_eq!(lim_256_nores.soft_close_tokens, 134);

        let lim_512_nores_def = resolve_thinking_budget_limits(512, 0, 0.75, 0, None);
        assert!(lim_512_nores_def.arm);
        assert_eq!(lim_512_nores_def.max_thinking_tokens, 384);

        // Explicit thinking_token_budget smaller than cap is preserved.
        let lim_small = resolve_thinking_budget_limits(16384, 4096, 0.75, 4096, None);
        assert_eq!(lim_small.max_thinking_tokens, 4096);
        assert_eq!(lim_small.soft_close_tokens, 2867);

        // Disabling both reserve and think_max_frac disables thinking budget arming when no explicit cap.
        let lim_off = resolve_thinking_budget_limits(4096, 0, 0.0, 0, None);
        assert!(!lim_off.arm);

        // Disabling think_max_frac leaves reserve-based default (24576 - 4096 = 20480) intact.
        let lim_nofrac = resolve_thinking_budget_limits(24576, 4096, 0.0, 0, None);
        assert_eq!(lim_nofrac.max_thinking_tokens, 20480);
    }
}
