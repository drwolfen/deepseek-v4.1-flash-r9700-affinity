//! C ABI FFI shims for Wave 3A (`aff-engram`, `aff-pcache`, `aff-server`).

use aff_core::{VramElasticDeviceStatus, VramElasticStatus};
use aff_engram::{
    barrett_mod, make_barrett_mul, EngramConsts, EngramHash, EngramPrimeMul, EngramTables,
};
use aff_pcache::{
    block_key, IndexHeader, KvIo, KvRegion, PrefixCache, PrefixCacheOptions, PrefixCacheStats,
    Slot, SlotHeader,
};
use aff_server::{
    dechunk_http_body, fd_alive, json_escape_bytes, make_sse_keepalive_chunk,
    parse_completion_request, sanitize_utf8, utf8_safe_end, CompletionRequest, Delta, GenResult,
    GenerateFn, Server, ServerContext, ToolCallIO,
};
use std::ffi::{c_char, c_void, CStr};
use std::mem::size_of;
use std::slice;
use std::sync::Arc;

#[inline]
unsafe fn write_err_buf(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if !err_buf.is_null() && err_cap > 0 {
        let bytes = msg.as_bytes();
        let copy_n = bytes.len().min(err_cap - 1);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf as *mut u8, copy_n);
        *err_buf.add(copy_n) = 0;
    }
}

#[inline]
unsafe fn bytes_to_slice<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    }
}

#[inline]
fn alloc_raw_bytes(bytes: Vec<u8>, out_len: *mut usize) -> *mut u8 {
    let boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    if !out_len.is_null() {
        unsafe { *out_len = len };
    }
    if len == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(boxed) as *mut u8
}

// ============================================================================
// 1. Engram (`aff_rust_engram_*`)
// ============================================================================

pub struct AffEngramConstsOpaque {
    inner: Arc<EngramConsts>,
}

#[no_mangle]
pub extern "C" fn aff_rust_engram_barrett_mul(p: u64) -> EngramPrimeMul {
    make_barrett_mul(p)
}

#[no_mangle]
pub extern "C" fn aff_rust_engram_barrett_mod(x: u64, p: u64, m: EngramPrimeMul) -> u64 {
    barrett_mod(x, p, m)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_consts_load(
    path: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut AffEngramConstsOpaque {
    if path.is_null() {
        write_err_buf(err_buf, err_cap, "null engram consts path");
        return std::ptr::null_mut();
    }
    let Ok(path_str) = CStr::from_ptr(path).to_str() else {
        write_err_buf(err_buf, err_cap, "non-utf8 engram consts path");
        return std::ptr::null_mut();
    };
    match EngramConsts::load(path_str) {
        Ok(c) => Box::into_raw(Box::new(AffEngramConstsOpaque {
            inner: Arc::new(c),
        })),
        Err(e) => {
            write_err_buf(err_buf, err_cap, &e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_consts_free(c: *mut AffEngramConstsOpaque) {
    if !c.is_null() {
        drop(Box::from_raw(c));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_consts_n_layer(c: *const AffEngramConstsOpaque) -> u32 {
    if c.is_null() { 0 } else { (&*c).inner.n_layer }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_consts_max_ngram(c: *const AffEngramConstsOpaque) -> u32 {
    if c.is_null() { 0 } else { (&*c).inner.max_ngram }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_consts_n_heads(c: *const AffEngramConstsOpaque) -> u32 {
    if c.is_null() { 0 } else { (&*c).inner.n_heads }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_consts_head_dim(c: *const AffEngramConstsOpaque) -> u32 {
    if c.is_null() { 0 } else { (&*c).inner.head_dim }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_consts_n_cols(c: *const AffEngramConstsOpaque) -> u32 {
    if c.is_null() { 0 } else { (&*c).inner.n_cols }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_hash_new(
    c: *const AffEngramConstsOpaque,
    hint: u64,
) -> *mut EngramHash {
    if c.is_null() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(EngramHash::new((*c).inner.clone(), hint)))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_hash_free(h: *mut EngramHash) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_hash_reset(h: *mut EngramHash) {
    if !h.is_null() {
        (*h).reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_hash_seed(
    h: *mut EngramHash,
    ids: *const u32,
    n: u32,
    pos0: u64,
) {
    if h.is_null() || ids.is_null() || n == 0 {
        return;
    }
    (*h).seed(slice::from_raw_parts(ids, n as usize), pos0);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_hash_push(
    h: *mut EngramHash,
    ids: *const u32,
    n: u32,
    pos0: u64,
    out: *mut i64,
    out_len: usize,
    alive: *const u8,
) {
    if h.is_null() || ids.is_null() || out.is_null() || n == 0 {
        return;
    }
    let id_slice = slice::from_raw_parts(ids, n as usize);
    let out_slice = slice::from_raw_parts_mut(out, out_len);
    let alive_opt = if alive.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(alive, n as usize))
    };
    (*h).push(id_slice, pos0, out_slice, alive_opt);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_open(
    c: *const AffEngramConstsOpaque,
    dir: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut EngramTables {
    if c.is_null() || dir.is_null() {
        write_err_buf(err_buf, err_cap, "null argument");
        return std::ptr::null_mut();
    }
    let Ok(dir_str) = CStr::from_ptr(dir).to_str() else {
        write_err_buf(err_buf, err_cap, "non-utf8 engram dir");
        return std::ptr::null_mut();
    };
    match EngramTables::open((*c).inner.clone(), dir_str) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(e) => {
            write_err_buf(err_buf, err_cap, &e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_free(t: *mut EngramTables) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_bytes(t: *const EngramTables) -> u64 {
    if t.is_null() { 0 } else { (*t).bytes() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_has_mxfp8(
    t: *const EngramTables,
    layer: u32,
) -> bool {
    !t.is_null() && (*t).has_mxfp8(layer)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_raw_mxfp8_stride(t: *const EngramTables) -> u32 {
    if t.is_null() { 0 } else { (*t).raw_mxfp8_stride() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_gather(
    t: *const EngramTables,
    layer: u32,
    ids: *const i64,
    n_ids: usize,
    out: *mut f32,
    out_len: usize,
) {
    if t.is_null() || ids.is_null() || out.is_null() {
        return;
    }
    (*t).gather(
        layer,
        slice::from_raw_parts(ids, n_ids),
        slice::from_raw_parts_mut(out, out_len),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_gather_mxfp8(
    t: *const EngramTables,
    layer: u32,
    ids: *const i64,
    n_ids: usize,
    dst: *mut u8,
    dst_len: usize,
) {
    if t.is_null() || ids.is_null() || dst.is_null() {
        return;
    }
    (*t).gather_mxfp8(
        layer,
        slice::from_raw_parts(ids, n_ids),
        slice::from_raw_parts_mut(dst, dst_len),
    );
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_engram_tables_gather_mxfp8_batch(
    t: *const EngramTables,
    layer: u32,
    ids: *const i64,
    n_ids: usize,
    n_tokens: u32,
    dst: *mut u8,
    dst_len: usize,
) {
    if t.is_null() || ids.is_null() || dst.is_null() {
        return;
    }
    (*t).gather_mxfp8_batch(
        layer,
        slice::from_raw_parts(ids, n_ids),
        n_tokens as usize,
        slice::from_raw_parts_mut(dst, dst_len),
    );
}

// ============================================================================
// 2. Prefix Cache (`aff_rust_pcache_*`)
// ============================================================================

#[repr(C)]
pub struct AffRustPcacheOptions {
    pub dir: *const c_char,
    pub budget_bytes: u64,
    pub block_tokens: u32,
    pub persistent: bool,
    pub queue_depth: u32,
    pub ckpt_percent: u32,
    pub ranks: u32,
    pub delta: bool,
}

#[no_mangle]
pub extern "C" fn aff_rust_pcache_slot_size() -> usize {
    size_of::<Slot>()
}

#[no_mangle]
pub extern "C" fn aff_rust_pcache_slot_header_size() -> usize {
    size_of::<SlotHeader>()
}

#[no_mangle]
pub extern "C" fn aff_rust_pcache_index_header_size() -> usize {
    size_of::<IndexHeader>()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_block_key(
    fp: u64,
    parent: *const u8,
    ids: *const u32,
    n: u32,
    out: *mut u8,
) {
    if out.is_null() {
        return;
    }
    let p_opt = if parent.is_null() {
        None
    } else {
        let arr: &[u8; 32] = &*(parent as *const [u8; 32]);
        Some(arr)
    };
    let id_slice = if ids.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(ids, n as usize)
    };
    let key = block_key(fp, p_opt, id_slice);
    std::ptr::copy_nonoverlapping(key.as_ptr(), out, 32);
}

#[no_mangle]
pub extern "C" fn aff_rust_pcache_new() -> *mut PrefixCache {
    Box::into_raw(Box::new(PrefixCache::new()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_free(p: *mut PrefixCache) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_open(
    p: *mut PrefixCache,
    opt: *const AffRustPcacheOptions,
    regions: *const KvRegion,
    n_regions: usize,
    io: *const KvIo,
    fingerprint: u64,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    if p.is_null() || opt.is_null() || io.is_null() {
        write_err_buf(err_buf, err_cap, "null argument");
        return false;
    }
    let o = &*opt;
    let dir = if o.dir.is_null() {
        String::new()
    } else {
        match CStr::from_ptr(o.dir).to_str() {
            Ok(s) => s.to_owned(),
            Err(_) => {
                write_err_buf(err_buf, err_cap, "non-utf8 cache dir");
                return false;
            }
        }
    };
    let rust_opt = PrefixCacheOptions {
        dir,
        budget_bytes: o.budget_bytes,
        block_tokens: o.block_tokens,
        persistent: o.persistent,
        queue_depth: o.queue_depth,
        ckpt_percent: o.ckpt_percent,
        ranks: o.ranks,
        delta: o.delta,
    };
    let reg_slice = if regions.is_null() || n_regions == 0 {
        &[]
    } else {
        slice::from_raw_parts(regions, n_regions)
    };
    match (*p).open(rust_opt, reg_slice, *io, fingerprint) {
        Ok(()) => true,
        Err(e) => {
            write_err_buf(err_buf, err_cap, &e.to_string());
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_close(p: *mut PrefixCache) {
    if !p.is_null() {
        (*p).close();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_ready(p: *const PrefixCache) -> bool {
    !p.is_null() && (*p).ready()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_delta_enabled(p: *const PrefixCache) -> bool {
    !p.is_null() && (*p).delta_enabled()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_lookup(
    p: *const PrefixCache,
    ids: *const u32,
    n: u32,
    blocks_matched: *mut u32,
) -> u32 {
    if p.is_null() || ids.is_null() || n == 0 {
        if !blocks_matched.is_null() {
            *blocks_matched = 0;
        }
        return 0;
    }
    let bm = if blocks_matched.is_null() {
        None
    } else {
        Some(&mut *blocks_matched)
    };
    (*p).lookup(slice::from_raw_parts(ids, n as usize), bm)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_restore(
    p: *mut PrefixCache,
    ids: *const u32,
    n_restore: u32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    if p.is_null() || ids.is_null() || n_restore == 0 {
        return false;
    }
    let id_slice = slice::from_raw_parts(ids, n_restore as usize);
    match (*p).restore(id_slice, n_restore) {
        Ok(()) => true,
        Err(e) => {
            write_err_buf(err_buf, err_cap, &e.to_string());
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_publish(
    p: *mut PrefixCache,
    ids: *const u32,
    n: u32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    if p.is_null() {
        return true;
    }
    let id_slice = if ids.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(ids, n as usize)
    };
    match (*p).publish(id_slice) {
        Ok(()) => true,
        Err(e) => {
            write_err_buf(err_buf, err_cap, &e.to_string());
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_drain(p: *const PrefixCache) {
    if !p.is_null() {
        (*p).drain();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_stats(
    p: *const PrefixCache,
    out: *mut PrefixCacheStats,
) {
    if !p.is_null() && !out.is_null() {
        *out = (*p).stats();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_block_tokens(p: *const PrefixCache) -> u32 {
    if p.is_null() { 0 } else { (*p).block_tokens() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_block_bytes(p: *const PrefixCache) -> u64 {
    if p.is_null() { 0 } else { (*p).block_bytes() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_ckpt_bytes(p: *const PrefixCache) -> u64 {
    if p.is_null() { 0 } else { (*p).ckpt_bytes() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_block_slots(p: *const PrefixCache) -> u32 {
    if p.is_null() { 0 } else { (*p).block_slots() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_pcache_ckpt_slots(p: *const PrefixCache) -> u32 {
    if p.is_null() { 0 } else { (*p).ckpt_slots() }
}

// ============================================================================
// 3. HTTP / SSE Server (`aff_rust_server_*`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_dechunk_http_body(
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> bool {
    if !out_ptr.is_null() {
        *out_ptr = std::ptr::null_mut();
    }
    if !out_len.is_null() {
        *out_len = 0;
    }
    let inp = bytes_to_slice(in_ptr, in_len);
    let Some(decoded) = dechunk_http_body(inp) else {
        return false;
    };
    let ptr = alloc_raw_bytes(decoded, out_len);
    if !out_ptr.is_null() {
        *out_ptr = ptr;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_utf8_safe_end(
    ptr: *const u8,
    len: usize,
    limit: usize,
) -> usize {
    utf8_safe_end(bytes_to_slice(ptr, len), limit)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_sanitize_utf8(
    ptr: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    let s = sanitize_utf8(bytes_to_slice(ptr, len));
    alloc_raw_bytes(s.into_bytes(), out_len)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_json_escape(
    ptr: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    let s = json_escape_bytes(bytes_to_slice(ptr, len));
    alloc_raw_bytes(s.into_bytes(), out_len)
}

#[no_mangle]
pub extern "C" fn aff_rust_server_fd_alive(fd: libc::c_int) -> bool {
    fd_alive(fd)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_make_sse_keepalive_chunk(
    env_ptr: *const u8,
    env_len: usize,
    obj_ptr: *const u8,
    obj_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    is_chat: bool,
    out_len: *mut usize,
) -> *mut u8 {
    let env = std::str::from_utf8_unchecked(bytes_to_slice(env_ptr, env_len));
    let obj = std::str::from_utf8_unchecked(bytes_to_slice(obj_ptr, obj_len));
    let model = std::str::from_utf8_unchecked(bytes_to_slice(model_ptr, model_len));
    let s = make_sse_keepalive_chunk(env, obj, model, is_chat);
    alloc_raw_bytes(s.into_bytes(), out_len)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_parse_completion_request(
    body_ptr: *const u8,
    body_len: usize,
    chat: bool,
) -> *mut CompletionRequest {
    match parse_completion_request(bytes_to_slice(body_ptr, body_len), chat) {
        Some(r) => Box::into_raw(Box::new(r)),
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_free(r: *mut CompletionRequest) {
    if !r.is_null() {
        drop(Box::from_raw(r));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_stream(r: *const CompletionRequest) -> bool {
    !r.is_null() && (*r).stream
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_ignore_eos(r: *const CompletionRequest) -> bool {
    !r.is_null() && (*r).ignore_eos
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_include_usage(r: *const CompletionRequest) -> bool {
    !r.is_null() && (*r).include_usage
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_n(r: *const CompletionRequest) -> u32 {
    if r.is_null() { 0 } else { (*r).n }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_temperature(r: *const CompletionRequest) -> f32 {
    if r.is_null() { 1.0 } else { (*r).temperature }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_messages_len(r: *const CompletionRequest) -> usize {
    if r.is_null() { 0 } else { (*r).messages.len() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_tools_len(r: *const CompletionRequest) -> usize {
    if r.is_null() { 0 } else { (*r).tools.len() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_message_content(
    r: *const CompletionRequest,
    idx: usize,
    out_len: *mut usize,
) -> *const u8 {
    if r.is_null() || idx >= (&*r).messages.len() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let b = (&*r).messages[idx].content.as_bytes();
    if !out_len.is_null() {
        *out_len = b.len();
    }
    if b.is_empty() { std::ptr::null() } else { b.as_ptr() }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_req_message_role(
    r: *const CompletionRequest,
    idx: usize,
    out_len: *mut usize,
) -> *const u8 {
    if r.is_null() || idx >= (&*r).messages.len() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let b = (&*r).messages[idx].role.as_bytes();
    if !out_len.is_null() {
        *out_len = b.len();
    }
    if b.is_empty() { std::ptr::null() } else { b.as_ptr() }
}

#[repr(C)]
pub struct AffRustVramStatus {
    pub enabled: bool,
    pub reserve_mib: i64,
    pub device: i32,
    pub expert_slots: u64,
    pub expert_slots_full: u64,
    pub expert_cache_mib: u64,
    pub expert_cache_full_mib: u64,
    pub vram_free_mib: u64,
    pub vram_free_on_device_mib: u64,
    pub per_device: *const VramElasticDeviceStatus,
    pub per_device_len: usize,
    pub note_ptr: *const u8,
    pub note_len: usize,
}

#[repr(C)]
pub struct AffRustToolCall {
    pub id_ptr: *const u8,
    pub id_len: usize,
    pub name_ptr: *const u8,
    pub name_len: usize,
    pub args_ptr: *const u8,
    pub args_len: usize,
    pub ns_ptr: *const u8,
    pub ns_len: usize,
}

#[repr(C)]
pub struct AffRustGenResult {
    pub content_ptr: *const u8,
    pub content_len: usize,
    pub reasoning_ptr: *const u8,
    pub reasoning_len: usize,
    pub finish_reason_ptr: *const u8,
    pub finish_reason_len: usize,
    pub error_ptr: *const u8,
    pub error_len: usize,
    pub tool_calls: *const AffRustToolCall,
    pub tool_calls_len: usize,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    pub reasoning_tokens: u32,
    pub post_send_cb: Option<unsafe extern "C" fn(*mut c_void)>,
    pub post_send_ctx: *mut c_void,
    pub cleanup_cb: Option<unsafe extern "C" fn(*mut c_void)>,
    pub cleanup_ctx: *mut c_void,
}

pub type AffRustTokenSinkFn = unsafe extern "C" fn(
    sink_ctx: *mut c_void,
    piece_ptr: *const u8,
    piece_len: usize,
    chan: u8,
    done: bool,
) -> bool;

pub type AffRustServerGenFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    req: *const CompletionRequest,
    sink: AffRustTokenSinkFn,
    sink_ctx: *mut c_void,
    slot: u32,
    out: *mut AffRustGenResult,
);

pub type AffRustPreflightFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    req: *const CompletionRequest,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool;

pub type AffRustResizeVramFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    reserve_mib: i64,
    device: i32,
    out: *mut AffRustVramStatus,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool;

pub type AffRustGetVramStatusFn =
    unsafe extern "C" fn(ctx: *mut c_void, out: *mut AffRustVramStatus);

#[repr(C)]
pub struct AffRustServerCallbacks {
    pub cb_ctx: *mut c_void,
    pub vram_wait_ms: u32,
    pub preflight_cb: Option<AffRustPreflightFn>,
    pub resize_vram_cb: Option<AffRustResizeVramFn>,
    pub get_vram_elastic_status_cb: Option<AffRustGetVramStatusFn>,
}

#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline]
    fn get(self) -> *mut c_void {
        self.0
    }
}

#[no_mangle]
pub extern "C" fn aff_rust_server_new() -> *mut Server {
    Box::into_raw(Box::new(Server::new()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_free(s: *mut Server) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_set_model_name(
    s: *mut Server,
    name_ptr: *const u8,
    name_len: usize,
) {
    if !s.is_null() {
        let name = String::from_utf8_lossy(bytes_to_slice(name_ptr, name_len)).into_owned();
        (*s).set_model_name(name);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_set_slots(s: *mut Server, n_slots: u32) {
    if !s.is_null() {
        (*s).set_slots(n_slots);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_set_callbacks(
    s: *mut Server,
    cbs: *const AffRustServerCallbacks,
) {
    if s.is_null() || cbs.is_null() {
        return;
    }
    let c = &*cbs;
    let ctx_ptr = SendPtr(c.cb_ctx);
    let mut sc = ServerContext {
        vram_wait_ms: c.vram_wait_ms,
        ..ServerContext::default()
    };
    if let Some(pf) = c.preflight_cb {
        sc.preflight_check = Some(Arc::new(move |req| {
            let mut err = [0i8; 512];
            let ok = pf(ctx_ptr.get(), req as *const CompletionRequest, err.as_mut_ptr(), err.len());
            if ok {
                String::new()
            } else {
                CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned()
            }
        }));
    }
    if let Some(rv) = c.resize_vram_cb {
        sc.resize_vram = Some(Arc::new(move |reserve_mib, device| {
            let mut st = AffRustVramStatus {
                enabled: false,
                reserve_mib: 0,
                device: -1,
                expert_slots: 0,
                expert_slots_full: 0,
                expert_cache_mib: 0,
                expert_cache_full_mib: 0,
                vram_free_mib: 0,
                vram_free_on_device_mib: 0,
                per_device: std::ptr::null(),
                per_device_len: 0,
                note_ptr: std::ptr::null(),
                note_len: 0,
            };
            let mut err = [0i8; 512];
            if rv(
                ctx_ptr.get(),
                reserve_mib,
                device,
                &mut st,
                err.as_mut_ptr(),
                err.len(),
            ) {
                let per_device = if st.per_device.is_null() || st.per_device_len == 0 {
                    Vec::new()
                } else {
                    slice::from_raw_parts(st.per_device, st.per_device_len).to_vec()
                };
                let note = String::from_utf8_lossy(bytes_to_slice(st.note_ptr, st.note_len))
                    .into_owned();
                Ok(VramElasticStatus {
                    enabled: st.enabled,
                    reserve_mib: st.reserve_mib,
                    device: st.device,
                    expert_slots: st.expert_slots,
                    expert_slots_full: st.expert_slots_full,
                    expert_cache_mib: st.expert_cache_mib,
                    expert_cache_full_mib: st.expert_cache_full_mib,
                    vram_free_mib: st.vram_free_mib,
                    vram_free_on_device_mib: st.vram_free_on_device_mib,
                    per_device,
                    note,
                })
            } else {
                Err(CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned())
            }
        }));
    }
    if let Some(gv) = c.get_vram_elastic_status_cb {
        sc.get_vram_elastic_status = Some(Arc::new(move || {
            let mut st = AffRustVramStatus {
                enabled: false,
                reserve_mib: 0,
                device: -1,
                expert_slots: 0,
                expert_slots_full: 0,
                expert_cache_mib: 0,
                expert_cache_full_mib: 0,
                vram_free_mib: 0,
                vram_free_on_device_mib: 0,
                per_device: std::ptr::null(),
                per_device_len: 0,
                note_ptr: std::ptr::null(),
                note_len: 0,
            };
            gv(ctx_ptr.get(), &mut st);
            let per_device = if st.per_device.is_null() || st.per_device_len == 0 {
                Vec::new()
            } else {
                slice::from_raw_parts(st.per_device, st.per_device_len).to_vec()
            };
            let note =
                String::from_utf8_lossy(bytes_to_slice(st.note_ptr, st.note_len)).into_owned();
            VramElasticStatus {
                enabled: st.enabled,
                reserve_mib: st.reserve_mib,
                device: st.device,
                expert_slots: st.expert_slots,
                expert_slots_full: st.expert_slots_full,
                expert_cache_mib: st.expert_cache_mib,
                expert_cache_full_mib: st.expert_cache_full_mib,
                vram_free_mib: st.vram_free_mib,
                vram_free_on_device_mib: st.vram_free_on_device_mib,
                per_device,
                note,
            }
        }));
    }
    (*s).set_context(sc);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_start(
    s: *mut Server,
    host: *const c_char,
    port: u16,
    gen_cb: Option<AffRustServerGenFn>,
    gen_ctx: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    if s.is_null() || host.is_null() || gen_cb.is_none() {
        write_err_buf(err_buf, err_cap, "null argument");
        return false;
    }
    let Ok(host_str) = CStr::from_ptr(host).to_str() else {
        write_err_buf(err_buf, err_cap, "non-utf8 host");
        return false;
    };
    let cb = gen_cb.unwrap();
    let ctx_ptr = SendPtr(gen_ctx);

    let gen: GenerateFn = Arc::new(move |req, sink, slot| {
        unsafe extern "C" fn sink_trampoline(
            sink_ctx: *mut c_void,
            piece_ptr: *const u8,
            piece_len: usize,
            chan: u8,
            done: bool,
        ) -> bool {
            let cb_ref = &mut *(sink_ctx as *mut &mut dyn FnMut(&str, Delta, bool) -> bool);
            let piece = std::str::from_utf8_unchecked(bytes_to_slice(piece_ptr, piece_len));
            let d = if chan == 1 { Delta::Reasoning } else { Delta::Content };
            cb_ref(piece, d, done)
        }

        let mut sink_fat: &mut dyn FnMut(&str, Delta, bool) -> bool = sink;
        let sink_ctx_ptr = &mut sink_fat as *mut &mut dyn FnMut(&str, Delta, bool) -> bool as *mut c_void;

        let mut raw = AffRustGenResult {
            content_ptr: std::ptr::null(),
            content_len: 0,
            reasoning_ptr: std::ptr::null(),
            reasoning_len: 0,
            finish_reason_ptr: std::ptr::null(),
            finish_reason_len: 0,
            error_ptr: std::ptr::null(),
            error_len: 0,
            tool_calls: std::ptr::null(),
            tool_calls_len: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            reasoning_tokens: 0,
            post_send_cb: None,
            post_send_ctx: std::ptr::null_mut(),
            cleanup_cb: None,
            cleanup_ctx: std::ptr::null_mut(),
        };
        cb(
            ctx_ptr.get(),
            req as *const CompletionRequest,
            sink_trampoline,
            sink_ctx_ptr,
            slot,
            &mut raw,
        );

        let content = String::from_utf8_lossy(bytes_to_slice(raw.content_ptr, raw.content_len)).into_owned();
        let reasoning_content =
            String::from_utf8_lossy(bytes_to_slice(raw.reasoning_ptr, raw.reasoning_len))
                .into_owned();
        let finish_reason = if raw.finish_reason_len == 0 || raw.finish_reason_ptr.is_null() {
            "stop".to_owned()
        } else {
            String::from_utf8_lossy(bytes_to_slice(raw.finish_reason_ptr, raw.finish_reason_len))
                .into_owned()
        };
        let error = String::from_utf8_lossy(bytes_to_slice(raw.error_ptr, raw.error_len)).into_owned();
        let mut tool_calls = Vec::new();
        if !raw.tool_calls.is_null() && raw.tool_calls_len > 0 {
            for tc in slice::from_raw_parts(raw.tool_calls, raw.tool_calls_len) {
                tool_calls.push(ToolCallIO {
                    id: String::from_utf8_lossy(bytes_to_slice(tc.id_ptr, tc.id_len)).into_owned(),
                    name: String::from_utf8_lossy(bytes_to_slice(tc.name_ptr, tc.name_len))
                        .into_owned(),
                    arguments: String::from_utf8_lossy(bytes_to_slice(tc.args_ptr, tc.args_len))
                        .into_owned(),
                    ns: String::from_utf8_lossy(bytes_to_slice(tc.ns_ptr, tc.ns_len)).into_owned(),
                });
            }
        }
        let post_send: Option<Box<dyn FnOnce() + Send>> = raw.post_send_cb.map(|fcb| {
            let pctx = SendPtr(raw.post_send_ctx);
            Box::new(move || fcb(pctx.get())) as Box<dyn FnOnce() + Send>
        });
        if let Some(cl) = raw.cleanup_cb {
            cl(raw.cleanup_ctx);
        }

        GenResult {
            content,
            reasoning_content,
            tool_calls,
            finish_reason,
            prompt_tokens: raw.prompt_tokens,
            completion_tokens: raw.completion_tokens,
            cached_tokens: raw.cached_tokens,
            reasoning_tokens: raw.reasoning_tokens,
            post_send,
            error,
        }
    });

    match (*s).start(host_str, port, gen) {
        Ok(()) => true,
        Err(e) => {
            write_err_buf(err_buf, err_cap, &e.to_string());
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_stop(s: *mut Server) {
    if !s.is_null() {
        (*s).stop();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_server_port(s: *const Server) -> u16 {
    if s.is_null() { 0 } else { (*s).port() }
}
