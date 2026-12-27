//! C ABI shims for Wave 2B (`aff-tokenizer`, `aff-chat`, `aff-draft`) and `aff_sam_*`.

use aff_chat::{
    encode_messages, parse_completion, repair_bare_dsml, split_thinking_fallback,
    tool_block_close_end, ChatMsg, EncodeOpts, ParsedMessage, ReasoningEffort, ThinkingMode,
    ToolBlockScanState, ToolCall, ToolDef,
};
use aff_draft::{
    cactus_accept_prob, cactus_threshold, dry_scan_window, reply_reserve_within, AffSam,
    BudgetHook, CactusParams, SuffixAcquireHandle, SuffixLease, SuffixPoolStats,
    SuffixSessionPool, ThinkingBudget, ThinkingDecision,
};
use aff_tokenizer::Tokenizer;
use std::borrow::Cow;
use std::ffi::{c_char, CStr};
use std::slice;
use std::sync::Arc;

#[inline]
unsafe fn bytes_to_str<'a>(ptr: *const u8, len: usize) -> &'a str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    let b = slice::from_raw_parts(ptr, len);
    std::str::from_utf8(b).unwrap_or("")
}

#[inline]
fn into_raw_u32_slice(v: Vec<u32>, out_len: *mut usize) -> *mut u32 {
    let boxed = v.into_boxed_slice();
    let len = boxed.len();
    if !out_len.is_null() {
        unsafe { *out_len = len };
    }
    if len == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(boxed) as *mut u32
}

#[inline]
fn into_raw_u8_slice(v: Vec<u8>, out_len: *mut usize) -> *mut u8 {
    let boxed = v.into_boxed_slice();
    let len = boxed.len();
    if !out_len.is_null() {
        unsafe { *out_len = len };
    }
    if len == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(boxed) as *mut u8
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_u32_free(ptr: *mut u32, len: usize) {
    if !ptr.is_null() && len > 0 {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_bytes_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

// ============================================================================
// 1. Suffix Automaton (`aff_sam_*`) + SuffixSessionPool (`aff_rust_suffix_*`)
// ============================================================================

#[no_mangle]
pub extern "C" fn aff_sam_new() -> *mut AffSam {
    Box::into_raw(Box::new(AffSam::new()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_free(sam: *mut AffSam) {
    if !sam.is_null() {
        drop(Box::from_raw(sam));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_clear(sam: *mut AffSam) {
    if !sam.is_null() {
        (*sam).clear();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_len(sam: *const AffSam) -> usize {
    if sam.is_null() {
        0
    } else {
        (*sam).len()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_push(sam: *mut AffSam, tok: u32) {
    if !sam.is_null() {
        (*sam).push(tok);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_push_slice(sam: *mut AffSam, ptr: *const u32, len: usize) {
    if !sam.is_null() && !ptr.is_null() && len > 0 {
        let s = slice::from_raw_parts(ptr, len);
        (*sam).push_slice(s);
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_rollback_to(sam: *mut AffSam, target_len: usize) -> bool {
    if sam.is_null() {
        false
    } else {
        (*sam).rollback_to(target_len)
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_match_len(sam: *const AffSam) -> usize {
    if sam.is_null() {
        0
    } else {
        (*sam).match_len()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_propose_ex(
    sam: *const AffSam,
    ctx_ptr: *const u32,
    ctx_len: usize,
    max_draft: usize,
    min_match: usize,
    min_score: f32,
    out_toks: *mut u32,
    out_len: *mut usize,
    out_score: *mut f32,
    out_expect: *mut f32,
    out_match: *mut usize,
) -> bool {
    if !out_len.is_null() {
        *out_len = 0;
    }
    if !out_score.is_null() {
        *out_score = 0.0;
    }
    if !out_expect.is_null() {
        *out_expect = 0.0;
    }
    if !out_match.is_null() {
        *out_match = 0;
    }
    if sam.is_null() || ctx_ptr.is_null() || ctx_len == 0 || max_draft == 0 || out_toks.is_null() {
        return false;
    }
    let ctx = slice::from_raw_parts(ctx_ptr, ctx_len);
    let out = slice::from_raw_parts_mut(out_toks, max_draft);
    let prop = (*sam).propose_impl(ctx, max_draft, min_match, min_score, out);
    if prop.len == 0 {
        return false;
    }
    if !out_len.is_null() {
        *out_len = prop.len;
    }
    if !out_score.is_null() {
        *out_score = prop.score;
    }
    if !out_expect.is_null() {
        *out_expect = prop.expect;
    }
    if !out_match.is_null() {
        *out_match = prop.match_len;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_propose(
    sam: *const AffSam,
    ctx_ptr: *const u32,
    ctx_len: usize,
    max_draft: usize,
    min_match: usize,
    min_score: f32,
    out_toks: *mut u32,
    out_len: *mut usize,
    out_score: *mut f32,
    out_match: *mut usize,
) -> bool {
    aff_sam_propose_ex(
        sam,
        ctx_ptr,
        ctx_len,
        max_draft,
        min_match,
        min_score,
        out_toks,
        out_len,
        out_score,
        std::ptr::null_mut(),
        out_match,
    )
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_contains_ngram(
    sam: *const AffSam,
    ngram_ptr: *const u32,
    ngram_len: usize,
) -> bool {
    if sam.is_null() || ngram_ptr.is_null() || ngram_len == 0 {
        return false;
    }
    let ng = slice::from_raw_parts(ngram_ptr, ngram_len);
    (*sam).contains_ngram(ng)
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_first_endpos(
    sam: *const AffSam,
    ngram_ptr: *const u32,
    ngram_len: usize,
) -> usize {
    if sam.is_null() || ngram_ptr.is_null() || ngram_len == 0 {
        return 0;
    }
    let ng = slice::from_raw_parts(ngram_ptr, ngram_len);
    (*sam).first_endpos(ng)
}

#[no_mangle]
pub unsafe extern "C" fn aff_sam_matches_prefix(
    sam: *const AffSam,
    ptr: *const u32,
    len: usize,
) -> bool {
    if sam.is_null() {
        return false;
    }
    if len == 0 {
        return true;
    }
    if ptr.is_null() {
        return false;
    }
    let s = slice::from_raw_parts(ptr, len);
    (*sam).matches_prefix(s)
}

pub struct AffSuffixPoolOpaque {
    inner: Arc<SuffixSessionPool>,
}

#[no_mangle]
pub extern "C" fn aff_rust_suffix_pool_new() -> *mut AffSuffixPoolOpaque {
    Box::into_raw(Box::new(AffSuffixPoolOpaque {
        inner: SuffixSessionPool::new(),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_pool_free(pool: *mut AffSuffixPoolOpaque) {
    if !pool.is_null() {
        drop(Box::from_raw(pool));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_pool_size(pool: *const AffSuffixPoolOpaque) -> usize {
    if pool.is_null() {
        0
    } else {
        (*pool).inner.size()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_pool_stats(
    pool: *const AffSuffixPoolOpaque,
    hits: *mut u64,
    exact_hits: *mut u64,
    misses: *mut u64,
    evictions: *mut u64,
) {
    let st = if pool.is_null() {
        SuffixPoolStats::default()
    } else {
        (*pool).inner.stats()
    };
    if !hits.is_null() {
        *hits = st.hits;
    }
    if !exact_hits.is_null() {
        *exact_hits = st.exact_hits;
    }
    if !misses.is_null() {
        *misses = st.misses;
    }
    if !evictions.is_null() {
        *evictions = st.evictions;
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_pool_acquire(
    pool: *mut AffSuffixPoolOpaque,
    seq_ptr: *const u32,
    seq_len: usize,
    owner: u64,
) -> *mut SuffixLease {
    if pool.is_null() {
        return std::ptr::null_mut();
    }
    let seq = if seq_ptr.is_null() || seq_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(seq_ptr, seq_len)
    };
    Box::into_raw(Box::new((*pool).inner.acquire(seq, owner)))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_pool_acquire_async(
    pool: *mut AffSuffixPoolOpaque,
    seq_ptr: *const u32,
    seq_len: usize,
    owner: u64,
) -> *mut SuffixAcquireHandle {
    if pool.is_null() {
        return std::ptr::null_mut();
    }
    let seq: Arc<[u32]> = if seq_ptr.is_null() || seq_len == 0 {
        Arc::from(&[][..])
    } else {
        Arc::from(slice::from_raw_parts(seq_ptr, seq_len))
    };
    Box::into_raw(Box::new((*pool).inner.acquire_async(seq, owner)))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_handle_wait(
    handle: *mut SuffixAcquireHandle,
) -> *mut SuffixLease {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    let h = Box::from_raw(handle);
    Box::into_raw(Box::new(h.wait()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_lease_lcp(lease: *const SuffixLease) -> usize {
    if lease.is_null() {
        0
    } else {
        (*lease).lcp()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_lease_sam(lease: *mut SuffixLease) -> *mut AffSam {
    if lease.is_null() {
        std::ptr::null_mut()
    } else {
        (*lease).sam_mut() as *mut AffSam
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_lease_release(
    lease: *mut SuffixLease,
    final_ptr: *const u32,
    final_len: usize,
) {
    if lease.is_null() {
        return;
    }
    let l = Box::from_raw(lease);
    let seq = if final_ptr.is_null() || final_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(final_ptr, final_len)
    };
    l.release(seq);
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_suffix_lease_free(lease: *mut SuffixLease) {
    if !lease.is_null() {
        drop(Box::from_raw(lease));
    }
}

// ============================================================================
// 2. Tokenizer (`aff_rust_tok_*`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_load(
    path: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut Tokenizer {
    let write_err = |msg: &str| {
        if !err_buf.is_null() && err_cap > 0 {
            let bytes = msg.as_bytes();
            let copy_n = bytes.len().min(err_cap - 1);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf as *mut u8, copy_n);
            *err_buf.add(copy_n) = 0;
        }
    };
    if path.is_null() {
        write_err("null tokenizer path");
        return std::ptr::null_mut();
    }
    let Ok(path_str) = CStr::from_ptr(path).to_str() else {
        write_err("non-utf8 tokenizer path");
        return std::ptr::null_mut();
    };
    match Tokenizer::load(path_str) {
        Ok(tok) => Box::into_raw(Box::new(tok)),
        Err(e) => {
            write_err(&e.to_string());
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_free(tok: *mut Tokenizer) {
    if !tok.is_null() {
        drop(Box::from_raw(tok));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_vocab_size(tok: *const Tokenizer) -> u32 {
    if tok.is_null() {
        0
    } else {
        (*tok).vocab_size()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_bos(tok: *const Tokenizer) -> i32 {
    if tok.is_null() {
        -1
    } else {
        (*tok).bos()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_eos(tok: *const Tokenizer) -> i32 {
    if tok.is_null() {
        -1
    } else {
        (*tok).eos()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_encode(
    tok: *const Tokenizer,
    text_ptr: *const u8,
    text_len: usize,
    add_bos: bool,
    out_len: *mut usize,
) -> *mut u32 {
    if tok.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null_mut();
    }
    let bytes = if text_ptr.is_null() || text_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(text_ptr, text_len)
    };
    let ids = (*tok).encode_bytes(bytes, add_bos);
    into_raw_u32_slice(ids, out_len)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_decode(
    tok: *const Tokenizer,
    ids_ptr: *const u32,
    ids_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    if tok.is_null() || ids_ptr.is_null() || ids_len == 0 {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null_mut();
    }
    let ids = slice::from_raw_parts(ids_ptr, ids_len);
    let bytes = (*tok).decode_bytes(ids);
    into_raw_u8_slice(bytes, out_len)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_tok_decode_one(
    tok: *const Tokenizer,
    id: u32,
    out_len: *mut usize,
) -> *const u8 {
    if tok.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let b = (*tok).decode_one(id);
    if !out_len.is_null() {
        *out_len = b.len();
    }
    if b.is_empty() {
        std::ptr::null()
    } else {
        b.as_ptr()
    }
}

// ============================================================================
// 3. Chat Encoding & Parsing (`aff_rust_chat_*`)
// ============================================================================

#[repr(C)]
pub struct AffChatToolDef {
    pub function_json_ptr: *const u8,
    pub function_json_len: usize,
    pub ns_ptr: *const u8,
    pub ns_len: usize,
    pub ns_desc_ptr: *const u8,
    pub ns_desc_len: usize,
}

#[repr(C)]
pub struct AffChatToolCall {
    pub id_ptr: *const u8,
    pub id_len: usize,
    pub name_ptr: *const u8,
    pub name_len: usize,
    pub arguments_ptr: *const u8,
    pub arguments_len: usize,
    pub ns_ptr: *const u8,
    pub ns_len: usize,
}

#[repr(C)]
pub struct AffChatMsg {
    pub role_ptr: *const u8,
    pub role_len: usize,
    pub content_ptr: *const u8,
    pub content_len: usize,
    pub reasoning_ptr: *const u8,
    pub reasoning_len: usize,
    pub tool_call_id_ptr: *const u8,
    pub tool_call_id_len: usize,
    pub task_ptr: *const u8,
    pub task_len: usize,
    pub tool_calls_ptr: *const AffChatToolCall,
    pub tool_calls_len: usize,
    pub tools_ptr: *const AffChatToolDef,
    pub tools_len: usize,
    pub response_format_ptr: *const u8,
    pub response_format_len: usize,
}

#[repr(C)]
pub struct AffChatEncodeOpts {
    pub thinking_mode: u8,
    pub reasoning_effort: u8,
    pub drop_thinking: bool,
    pub add_bos: bool,
    pub v41: bool,
    pub effort_budget: i32,
    pub suppress_final_think: bool,
}

#[inline]
fn to_thinking_mode(mode: u8) -> ThinkingMode {
    if mode == 0 {
        ThinkingMode::Chat
    } else {
        ThinkingMode::Thinking
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_encode_messages(
    msgs_ptr: *const AffChatMsg,
    n_msgs: usize,
    opts_ptr: *const AffChatEncodeOpts,
    out_len: *mut usize,
) -> *mut u8 {
    let opts = if opts_ptr.is_null() {
        EncodeOpts::default()
    } else {
        let o = &*opts_ptr;
        EncodeOpts {
            thinking_mode: to_thinking_mode(o.thinking_mode),
            reasoning_effort: match o.reasoning_effort {
                1 => ReasoningEffort::High,
                2 => ReasoningEffort::Max,
                _ => ReasoningEffort::Low,
            },
            drop_thinking: o.drop_thinking,
            add_bos: o.add_bos,
            v41: o.v41,
            effort_budget: o.effort_budget,
            suppress_final_think: o.suppress_final_think,
        }
    };

    let raw_msgs = if msgs_ptr.is_null() || n_msgs == 0 {
        &[]
    } else {
        slice::from_raw_parts(msgs_ptr, n_msgs)
    };

    let mut msgs: Vec<ChatMsg<'_>> = Vec::with_capacity(raw_msgs.len());
    for rm in raw_msgs {
        let tools = if rm.tools_ptr.is_null() || rm.tools_len == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(rm.tools_ptr, rm.tools_len)
                .iter()
                .map(|t| {
                    ToolDef::borrowed(
                        bytes_to_str(t.function_json_ptr, t.function_json_len),
                        bytes_to_str(t.ns_ptr, t.ns_len),
                        bytes_to_str(t.ns_desc_ptr, t.ns_desc_len),
                    )
                })
                .collect()
        };
        let tool_calls = if rm.tool_calls_ptr.is_null() || rm.tool_calls_len == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(rm.tool_calls_ptr, rm.tool_calls_len)
                .iter()
                .map(|tc| {
                    ToolCall::borrowed(
                        bytes_to_str(tc.id_ptr, tc.id_len),
                        bytes_to_str(tc.name_ptr, tc.name_len),
                        bytes_to_str(tc.arguments_ptr, tc.arguments_len),
                        bytes_to_str(tc.ns_ptr, tc.ns_len),
                    )
                })
                .collect()
        };
        msgs.push(ChatMsg {
            role: Cow::Borrowed(bytes_to_str(rm.role_ptr, rm.role_len)),
            content: Cow::Borrowed(bytes_to_str(rm.content_ptr, rm.content_len)),
            reasoning_content: Cow::Borrowed(bytes_to_str(rm.reasoning_ptr, rm.reasoning_len)),
            tool_call_id: Cow::Borrowed(bytes_to_str(rm.tool_call_id_ptr, rm.tool_call_id_len)),
            task: Cow::Borrowed(bytes_to_str(rm.task_ptr, rm.task_len)),
            tool_calls,
            tools,
            response_format: Cow::Borrowed(bytes_to_str(
                rm.response_format_ptr,
                rm.response_format_len,
            )),
            ..ChatMsg::default()
        });
    }

    let rendered = encode_messages(&msgs, &opts);
    into_raw_u8_slice(rendered.into_bytes(), out_len)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_repair_bare_dsml(
    ptr: *const u8,
    len: usize,
    mode: u8,
    out_len: *mut usize,
) -> *mut u8 {
    let s = bytes_to_str(ptr, len);
    let repaired = repair_bare_dsml(s, to_thinking_mode(mode));
    into_raw_u8_slice(repaired.into_owned().into_bytes(), out_len)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parse_completion(
    ptr: *const u8,
    len: usize,
    mode: u8,
) -> *mut ParsedMessage {
    let s = bytes_to_str(ptr, len);
    Box::into_raw(Box::new(parse_completion(s, to_thinking_mode(mode))))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parsed_free(pm: *mut ParsedMessage) {
    if !pm.is_null() {
        drop(Box::from_raw(pm));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parsed_ok(pm: *const ParsedMessage) -> bool {
    !pm.is_null() && (*pm).ok
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parsed_error(
    pm: *const ParsedMessage,
    out_len: *mut usize,
) -> *const u8 {
    if pm.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let pm_ref = &*pm;
    let s = pm_ref.error.as_bytes();
    if !out_len.is_null() {
        *out_len = s.len();
    }
    if s.is_empty() {
        std::ptr::null()
    } else {
        s.as_ptr()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parsed_content(
    pm: *const ParsedMessage,
    out_len: *mut usize,
) -> *const u8 {
    if pm.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let pm_ref = &*pm;
    let s = pm_ref.content.as_bytes();
    if !out_len.is_null() {
        *out_len = s.len();
    }
    if s.is_empty() {
        std::ptr::null()
    } else {
        s.as_ptr()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parsed_reasoning(
    pm: *const ParsedMessage,
    out_len: *mut usize,
) -> *const u8 {
    if pm.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null();
    }
    let pm_ref = &*pm;
    let s = pm_ref.reasoning_content.as_bytes();
    if !out_len.is_null() {
        *out_len = s.len();
    }
    if s.is_empty() {
        std::ptr::null()
    } else {
        s.as_ptr()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parsed_tool_calls_len(pm: *const ParsedMessage) -> usize {
    if pm.is_null() {
        0
    } else {
        (*pm).tool_calls.len()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_parsed_tool_call_get(
    pm: *const ParsedMessage,
    idx: usize,
    name_ptr: *mut *const u8,
    name_len: *mut usize,
    args_ptr: *mut *const u8,
    args_len: *mut usize,
    ns_ptr: *mut *const u8,
    ns_len: *mut usize,
) -> bool {
    if pm.is_null() {
        return false;
    }
    let pm_ref = &*pm;
    if idx >= pm_ref.tool_calls.len() {
        return false;
    }
    let tc = &pm_ref.tool_calls[idx];
    if !name_ptr.is_null() {
        *name_ptr = tc.name.as_bytes().as_ptr();
    }
    if !name_len.is_null() {
        *name_len = tc.name.len();
    }
    if !args_ptr.is_null() {
        *args_ptr = tc.arguments.as_bytes().as_ptr();
    }
    if !args_len.is_null() {
        *args_len = tc.arguments.len();
    }
    if !ns_ptr.is_null() {
        *ns_ptr = tc.ns.as_bytes().as_ptr();
    }
    if !ns_len.is_null() {
        *ns_len = tc.ns.len();
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_split_thinking_fallback(
    ptr: *const u8,
    len: usize,
    mode: u8,
    r_off: *mut usize,
    r_len: *mut usize,
    c_off: *mut usize,
    c_len: *mut usize,
) {
    let raw = bytes_to_str(ptr, len);
    let (r, c) = split_thinking_fallback(raw, to_thinking_mode(mode));
    let base = raw.as_ptr() as usize;
    if !r_off.is_null() {
        *r_off = if r.is_empty() { 0 } else { r.as_ptr() as usize - base };
    }
    if !r_len.is_null() {
        *r_len = r.len();
    }
    if !c_off.is_null() {
        *c_off = if c.is_empty() { 0 } else { c.as_ptr() as usize - base };
    }
    if !c_len.is_null() {
        *c_len = c.len();
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_tool_block_close_end(
    ptr: *const u8,
    len: usize,
    at: usize,
) -> usize {
    let s = bytes_to_str(ptr, len);
    tool_block_close_end(s, at).unwrap_or(usize::MAX)
}

#[no_mangle]
pub extern "C" fn aff_rust_chat_tool_scan_new() -> *mut ToolBlockScanState {
    Box::into_raw(Box::new(ToolBlockScanState::default()))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_tool_scan_free(st: *mut ToolBlockScanState) {
    if !st.is_null() {
        drop(Box::from_raw(st));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_chat_tool_scan_step(
    st: *mut ToolBlockScanState,
    ptr: *const u8,
    len: usize,
    at: usize,
) -> usize {
    if st.is_null() {
        return usize::MAX;
    }
    let s = bytes_to_str(ptr, len);
    (*st).scan(s, at).unwrap_or(usize::MAX)
}

// ============================================================================
// 4. Cactus Acceptance (`aff_rust_cactus_*`)
// ============================================================================

#[no_mangle]
pub extern "C" fn aff_rust_cactus_threshold(
    q: f64,
    generated: u32,
    delta: f64,
    cap_r: f64,
    fade_start: u32,
    fade_end: u32,
) -> f64 {
    cactus_threshold(q, generated, delta, cap_r, fade_start, fade_end)
}

#[no_mangle]
pub extern "C" fn aff_rust_cactus_accept_prob(
    q: f64,
    p: f64,
    generated: u32,
    delta: f64,
    cap_r: f64,
    fade_start: u32,
    fade_end: u32,
    escape: f64,
) -> f64 {
    let params = CactusParams {
        delta,
        cap_r,
        fade_start,
        fade_end,
        escape,
    };
    cactus_accept_prob(q, p, generated, &params)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_cactus_params_from_env(
    delta: *mut f64,
    cap_r: *mut f64,
    fade_start: *mut u32,
    fade_end: *mut u32,
    escape: *mut f64,
) {
    let p = CactusParams::from_env();
    if !delta.is_null() {
        *delta = p.delta;
    }
    if !cap_r.is_null() {
        *cap_r = p.cap_r;
    }
    if !fade_start.is_null() {
        *fade_start = p.fade_start;
    }
    if !fade_end.is_null() {
        *fade_end = p.fade_end;
    }
    if !escape.is_null() {
        *escape = p.escape;
    }
}

// ============================================================================
// 5. Thinking Budget (`aff_rust_think_*`)
// ============================================================================

#[repr(C)]
pub struct AffBudgetHookC {
    pub close_ptr: *const i32,
    pub close_len: usize,
    pub marker_ptr: *const i32,
    pub marker_len: usize,
    pub hard_limit_remaining: i32,
    pub loop_span: i32,
    pub loop_repeats: i32,
    pub freeze_enabled: bool,
    pub freeze_min_tokens: i32,
    pub freeze_window: i32,
    pub freeze_nl_thresh: i32,
    pub freeze_distinct_max: i32,
    pub freeze_nl_ptr: *const i32,
    pub freeze_nl_len: usize,
    pub freeze_nl_is_sorted: bool,
    pub short_loop_span: i32,
    pub short_loop_repeats: i32,
    pub short_loop_window: i32,
    pub novelty_window: i32,
    pub novelty_min_tokens: i32,
    pub novelty_min_ratio: f32,
    pub short_novelty_window: i32,
    pub short_novelty_min_tokens: i32,
    pub short_novelty_min_ratio: f32,
}

#[no_mangle]
pub extern "C" fn aff_rust_think_reply_reserve_within(reserve: i32, output_cap: i32) -> i32 {
    reply_reserve_within(reserve, output_cap)
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_new(
    hook: *const AffBudgetHookC,
    n_gen: i32,
) -> *mut ThinkingBudget {
    let rust_hook = if hook.is_null() {
        None
    } else {
        let h = &*hook;
        let close_token_ids = if h.close_ptr.is_null() || h.close_len == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(h.close_ptr, h.close_len).to_vec()
        };
        let marker_token_ids = if h.marker_ptr.is_null() || h.marker_len == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(h.marker_ptr, h.marker_len).to_vec()
        };
        let freeze_nl_token_ids = if h.freeze_nl_ptr.is_null() || h.freeze_nl_len == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(h.freeze_nl_ptr, h.freeze_nl_len).to_vec()
        };
        Some(BudgetHook {
            close_token_ids,
            marker_token_ids,
            hard_limit_remaining: h.hard_limit_remaining,
            loop_span: h.loop_span,
            loop_repeats: h.loop_repeats,
            freeze_enabled: h.freeze_enabled,
            freeze_min_tokens: h.freeze_min_tokens,
            freeze_window: h.freeze_window,
            freeze_nl_thresh: h.freeze_nl_thresh,
            freeze_distinct_max: h.freeze_distinct_max,
            freeze_nl_token_ids,
            freeze_nl_is_sorted: h.freeze_nl_is_sorted,
            short_loop_span: h.short_loop_span,
            short_loop_repeats: h.short_loop_repeats,
            short_loop_window: h.short_loop_window,
            novelty_window: h.novelty_window,
            novelty_min_tokens: h.novelty_min_tokens,
            novelty_min_ratio: h.novelty_min_ratio,
            short_novelty_window: h.short_novelty_window,
            short_novelty_min_tokens: h.short_novelty_min_tokens,
            short_novelty_min_ratio: h.short_novelty_min_ratio,
            ..Default::default()
        })
    };
    Box::into_raw(Box::new(ThinkingBudget::new(rust_hook, n_gen)))
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_free(b: *mut ThinkingBudget) {
    if !b.is_null() {
        drop(Box::from_raw(b));
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_apply(
    b: *mut ThinkingBudget,
    candidate: i32,
) -> ThinkingDecision {
    if b.is_null() {
        ThinkingDecision {
            token: candidate,
            cut: false,
        }
    } else {
        (*b).apply(candidate)
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_apply_block(
    b: *mut ThinkingBudget,
    tokens: *mut i32,
    n: i32,
) -> i32 {
    if b.is_null() || tokens.is_null() || n <= 0 {
        return 0;
    }
    let s = slice::from_raw_parts_mut(tokens, n as usize);
    (*b).apply_block(s) as i32
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_remaining(b: *const ThinkingBudget) -> i32 {
    if b.is_null() {
        0
    } else {
        (*b).remaining()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_thought_tokens(b: *const ThinkingBudget) -> i32 {
    if b.is_null() {
        0
    } else {
        (*b).thought_tokens()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_naturally_closed(b: *const ThinkingBudget) -> bool {
    !b.is_null() && (*b).naturally_closed()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_forced_close(b: *const ThinkingBudget) -> bool {
    !b.is_null() && (*b).forced_close()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_freeze_triggered(b: *const ThinkingBudget) -> bool {
    !b.is_null() && (*b).freeze_triggered()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_short_loop_triggered(b: *const ThinkingBudget) -> bool {
    !b.is_null() && (*b).short_loop_triggered()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_novelty_triggered(b: *const ThinkingBudget) -> bool {
    !b.is_null() && (*b).novelty_triggered()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_short_novelty_triggered(
    b: *const ThinkingBudget,
) -> bool {
    !b.is_null() && (*b).short_novelty_triggered()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_injecting(b: *const ThinkingBudget) -> bool {
    !b.is_null() && (*b).injecting()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_settled(b: *const ThinkingBudget) -> bool {
    b.is_null() || (*b).settled()
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_pending_close_tokens(b: *const ThinkingBudget) -> usize {
    if b.is_null() {
        0
    } else {
        (*b).pending_close_tokens()
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_pending_close_token(
    b: *const ThinkingBudget,
    offset: usize,
) -> i32 {
    if b.is_null() {
        0
    } else {
        (*b).pending_close_token(offset)
    }
}

#[no_mangle]
pub unsafe extern "C" fn aff_rust_think_close_reason(b: *const ThinkingBudget) -> *const c_char {
    if b.is_null() {
        b"\0".as_ptr() as *const c_char
    } else {
        (*b).close_reason_enum().as_c_bytes().as_ptr() as *const c_char
    }
}

// ============================================================================
// 6. DRY Penalty Scanner (`aff_rust_dry_*`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn aff_rust_dry_scan_window(
    sam: *const AffSam,
    hist_ptr: *const u32,
    hist_len: usize,
    dry_ngram: usize,
    dry_window: usize,
    dry_min_repeats: usize,
    out_len: *mut usize,
) -> *mut u32 {
    if hist_ptr.is_null() || hist_len == 0 {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return std::ptr::null_mut();
    }
    let hist = slice::from_raw_parts(hist_ptr, hist_len);
    let sam_ref = if sam.is_null() { None } else { Some(&*sam) };
    let res = dry_scan_window(sam_ref, hist, dry_ngram, dry_window, dry_min_repeats);
    into_raw_u32_slice(res, out_len)
}
