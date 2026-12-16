//! DeepSeek-V4 / V4.1 chat prompt encoder with zero-copy `Cow<str>` inputs and Rayon parallel turn formatting.

use crate::json::{json_compact, json_is_string, json_members, json_quote, json_unquote};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

pub const RENDER_TOKEN_CACHE_CAP: usize = 256;
pub const RENDER_TOKEN_CACHE_MIN_BYTES: usize = 512;

/// Returns whether the multi-turn BPE render token cache is enabled (`AFF_RENDER_TOKEN_CACHE`, default `1`).
#[inline]
pub fn render_token_cache_enabled() -> bool {
    match std::env::var_os("AFF_RENDER_TOKEN_CACHE") {
        Some(v) => v != "0" && !v.is_empty(),
        None => true,
    }
}

/// Returns whether literal-only encoding of untrusted user/tool spans is enabled (`AFF_LITERAL_USER_TOKENS`, default `1`).
#[inline]
pub fn literal_user_tokens_enabled() -> bool {
    match std::env::var_os("AFF_LITERAL_USER_TOKENS") {
        Some(v) => v != "0" && !v.is_empty(),
        None => true,
    }
}

/// Classification of a prompt segment for special-token resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    /// Template delimiter or genuine vision/grounding control token.
    Delim,
    /// User/tool/schema text that must tokenize literally without added-token matching.
    Literal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptSegment {
    pub text: String,
    pub kind: SegmentKind,
    pub cacheable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DigestKey {
    h1: u64,
    h2: u64,
    len: usize,
}

#[inline]
fn content_digest(s: &str) -> DigestKey {
    let bytes = s.as_bytes();
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    for chunk in bytes.chunks(8) {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= (b as u64) << (i * 8);
        }
        h1 ^= word;
        h1 = h1.wrapping_mul(0x1000_0000_01b3);
        h1 ^= h1 >> 33;
        h2 = h2.rotate_left(5) ^ word;
        h2 = h2.wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h1 ^= bytes.len() as u64;
    h2 ^= (bytes.len() as u64).wrapping_mul(0xff51_afd7_ed55_8ccd);
    DigestKey {
        h1,
        h2,
        len: bytes.len(),
    }
}

struct CacheEntry {
    last_use: u64,
    text: Arc<str>,
    tokens: Arc<[u32]>,
}

struct RenderCacheInner {
    cap: usize,
    tick: u64,
    map: HashMap<DigestKey, CacheEntry>,
}

/// Thread-safe bounded LRU cache for tokenized message spans (`>= 512` bytes) bounded by special tokens.
pub struct RenderTokenCache {
    inner: Mutex<RenderCacheInner>,
}

impl Default for RenderTokenCache {
    fn default() -> Self {
        Self::new(RENDER_TOKEN_CACHE_CAP)
    }
}

impl RenderTokenCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(RenderCacheInner {
                cap: capacity,
                tick: 0,
                map: HashMap::with_capacity(capacity.min(256)),
            }),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .map
            .is_empty()
    }

    pub fn get(&self, text: &str) -> Option<Arc<[u32]>> {
        let key = content_digest(text);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.tick = g.tick.wrapping_add(1);
        let tick = g.tick;
        let entry = g.map.get_mut(&key)?;
        if entry.text.as_ref() != text {
            return None;
        }
        entry.last_use = tick;
        Some(Arc::clone(&entry.tokens))
    }

    pub fn insert(&self, text: &str, tokens: Arc<[u32]>) {
        let key = content_digest(text);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.cap == 0 {
            return;
        }
        if !g.map.contains_key(&key) && g.map.len() >= g.cap {
            if let Some(evict_key) = g
                .map
                .iter()
                .min_by_key(|(_, e)| e.last_use)
                .map(|(k, _)| *k)
            {
                g.map.remove(&evict_key);
            }
        }
        g.tick = g.tick.wrapping_add(1);
        let tick = g.tick;
        g.map.insert(
            key,
            CacheEntry {
                last_use: tick,
                text: Arc::from(text),
                tokens,
            },
        );
    }
}

pub const K_BOS: &str = "<｜begin▁of▁sentence｜>";
pub const K_USER: &str = "<｜User｜>";
pub const K_ASSISTANT: &str = "<｜Assistant｜>";
pub const K_REMINDER: &str = "<｜latest_reminder｜>";
pub const K_THINK_START: &str = "<think>";
pub const K_THINK_END: &str = "</think>";
pub const K_EOS_STR: &str = "<｜end▁of▁sentence｜>";
pub const K_DSML: &str = "｜DSML｜";
pub const K_SYSTEM: &str = "<｜System｜>";
pub const K_TOOL_CALLS_OPEN: &str = "\n\n<｜DSML｜tool_calls";
pub const K_TOOL_CALLS_OPEN_V41: &str = "\n\n<｜DSML｜ calls";

const EFFORT_HIGH: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n\
    You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n\
    Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

const EFFORT_MAX: &str = "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n\
    You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n\
    Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolDef<'a> {
    pub function_json: Cow<'a, str>,
    pub ns: Cow<'a, str>,
    pub ns_desc: Cow<'a, str>,
}

impl<'a> ToolDef<'a> {
    pub fn borrowed(function_json: &'a str, ns: &'a str, ns_desc: &'a str) -> Self {
        Self {
            function_json: Cow::Borrowed(function_json),
            ns: Cow::Borrowed(ns),
            ns_desc: Cow::Borrowed(ns_desc),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCall<'a> {
    pub id: Cow<'a, str>,
    pub name: Cow<'a, str>,
    pub arguments: Cow<'a, str>,
    pub ns: Cow<'a, str>,
}

impl<'a> ToolCall<'a> {
    pub fn borrowed(id: &'a str, name: &'a str, arguments: &'a str, ns: &'a str) -> Self {
        Self {
            id: Cow::Borrowed(id),
            name: Cow::Borrowed(name),
            arguments: Cow::Borrowed(arguments),
            ns: Cow::Borrowed(ns),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatMsg<'a> {
    pub role: Cow<'a, str>,
    pub content: Cow<'a, str>,
    pub reasoning_content: Cow<'a, str>,
    pub tool_call_id: Cow<'a, str>,
    pub task: Cow<'a, str>,
    pub tool_calls: Vec<ToolCall<'a>>,
    pub tools: Vec<ToolDef<'a>>,
    pub response_format: Cow<'a, str>,
    /// Number of genuine `<｜deepseek_image｜>` placeholders carried by this message.
    pub image_count: usize,
}

impl<'a> ChatMsg<'a> {
    pub fn new(role: impl Into<Cow<'a, str>>, content: impl Into<Cow<'a, str>>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingMode {
    Chat,
    #[default]
    Thinking,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningEffort {
    #[default]
    Low,
    High,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOpts {
    pub thinking_mode: ThinkingMode,
    pub reasoning_effort: ReasoningEffort,
    pub drop_thinking: bool,
    pub add_bos: bool,
    pub v41: bool,
    pub effort_budget: i32,
    pub suppress_final_think: bool,
}

impl Default for EncodeOpts {
    fn default() -> Self {
        Self {
            thinking_mode: ThinkingMode::Thinking,
            reasoning_effort: ReasoningEffort::Low,
            drop_thinking: true,
            add_bos: true,
            v41: false,
            effort_budget: 100,
            suppress_final_think: false,
        }
    }
}

fn response_format_block(out: &mut String, schema_json: &str) {
    out.push_str("## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
    out.push_str(&json_compact(schema_json));
}

fn apply_tool_namespace<'a>(td: &'a ToolDef<'a>) -> Cow<'a, str> {
    let mut ns: Cow<'a, str> = Cow::Borrowed(td.ns.as_ref());
    let mut ns_desc: Cow<'a, str> = Cow::Borrowed(td.ns_desc.as_ref());
    let members = json_members(td.function_json.as_ref());
    if members.is_empty() {
        return json_compact(td.function_json.as_ref());
    }
    for (k, v) in &members {
        if k.as_ref() == "namespace" {
            if json_is_string(v) {
                if ns.is_empty() {
                    ns = json_unquote(v);
                }
            } else {
                for (nk, nv) in json_members(v) {
                    if nk.as_ref() == "name" && ns.is_empty() {
                        ns = json_unquote(nv);
                    }
                    if nk.as_ref() == "description" && ns_desc.is_empty() {
                        ns_desc = json_unquote(nv);
                    }
                }
            }
        }
    }
    if ns.is_empty() && ns_desc.is_empty() {
        return json_compact(td.function_json.as_ref());
    }

    let mut out = String::with_capacity(td.function_json.len() + ns.len() + ns_desc.len() + 32);
    out.push('{');
    let mut first = true;
    let mut had_desc = false;
    for (k, v) in &members {
        if k.as_ref() == "namespace" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        if k.as_ref() == "name" && !ns.is_empty() && json_is_string(v) {
            let bare = json_unquote(v);
            let qname = if bare.contains("::") {
                bare.into_owned()
            } else {
                format!("{ns}::{bare}")
            };
            out.push_str(&json_quote("name"));
            out.push_str(": ");
            out.push_str(&json_quote(&qname));
        } else if k.as_ref() == "description" && !ns_desc.is_empty() && json_is_string(v) {
            had_desc = true;
            let d = json_unquote(v);
            let combined = format!("{ns_desc}\n{d}");
            out.push_str(&json_quote("description"));
            out.push_str(": ");
            out.push_str(&json_quote(&combined));
        } else {
            out.push_str(&json_quote(k.as_ref()));
            out.push_str(": ");
            out.push_str(&json_compact(v));
        }
    }
    if !ns_desc.is_empty() && !had_desc {
        if !first {
            out.push_str(", ");
        }
        let combined = format!("{ns_desc}\n");
        out.push_str(&json_quote("description"));
        out.push_str(": ");
        out.push_str(&json_quote(&combined));
    }
    out.push('}');
    Cow::Owned(out)
}

const K_IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

const GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

fn append_tools_block_sink<S: TurnSink>(sink: &mut S, tools: &[ToolDef<'_>], v41: bool) {
    let (tag_calls, tag_inv, tag_param) = if v41 {
        (" calls", " invoke", " parameter")
    } else {
        ("tool_calls", "invoke", "parameter")
    };
    let mut hdr = String::with_capacity(768);
    hdr.push_str("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_calls);
    hdr.push_str(">\" block like the following:\n\n<");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_calls);
    hdr.push_str(">\n<");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_inv);
    hdr.push_str(" name=\"$TOOL_NAME\">\n<");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_param);
    hdr.push_str(" name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_param);
    hdr.push_str(">\n...\n</");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_inv);
    hdr.push_str(">\n<");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_inv);
    hdr.push_str(" name=\"$TOOL_NAME2\">\n...\n</");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_inv);
    hdr.push_str(">\n</");
    hdr.push_str(K_DSML);
    hdr.push_str(tag_calls);
    hdr.push_str(">\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
    hdr.push_str(K_THINK_START);
    hdr.push_str("), you MUST output your complete reasoning inside ");
    hdr.push_str(K_THINK_START);
    hdr.push_str("...");
    hdr.push_str(K_THINK_END);
    hdr.push_str(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    hdr.push_str(K_THINK_END);
    hdr.push_str(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    sink.push_delim(&hdr);

    let mut schemas = String::with_capacity(tools.len() * 192);
    for (i, td) in tools.iter().enumerate() {
        if i > 0 {
            schemas.push('\n');
        }
        schemas.push_str(&apply_tool_namespace(td));
    }
    schemas.push_str("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    sink.push_body(true, false, schemas);
}

fn append_render_tool_calls_sink<S: TurnSink>(sink: &mut S, tcs: &[ToolCall<'_>], v41: bool) {
    let (tag_calls, tag_inv, tag_param) = if v41 {
        (" calls", " invoke", " parameter")
    } else {
        ("tool_calls", "invoke", "parameter")
    };
    sink.push_lit_str("\n\n<");
    sink.push_delim(K_DSML);
    sink.push_lit_str(tag_calls);
    sink.push_lit_str(">\n");
    for (i, tc) in tcs.iter().enumerate() {
        if i > 0 {
            sink.push_lit_str("\n");
        }
        sink.push_lit_str("<");
        sink.push_delim(K_DSML);
        sink.push_lit_str(tag_inv);
        sink.push_lit_str(" name=\"");
        if !tc.ns.is_empty() && !tc.name.contains("::") {
            sink.push_lit_str(tc.ns.as_ref());
            sink.push_lit_str("::");
        }
        sink.push_lit_str(tc.name.as_ref());
        sink.push_lit_str("\">\n");

        let arg_str = tc.arguments.as_ref();
        let mut members = json_members(arg_str);
        let fallback_val;
        if members.is_empty() && !arg_str.is_empty() && !arg_str.contains('{') {
            fallback_val = json_quote(arg_str);
            members.push((Cow::Borrowed("arguments"), fallback_val.as_str()));
        }
        for (m, (k, v)) in members.iter().enumerate() {
            if m > 0 {
                sink.push_lit_str("\n");
            }
            let is_str = json_is_string(v);
            sink.push_lit_str("<");
            sink.push_delim(K_DSML);
            sink.push_lit_str(tag_param);
            sink.push_lit_str(" name=\"");
            sink.push_lit_str(k.as_ref());
            sink.push_lit_str("\" string=\"");
            sink.push_lit_str(if is_str { "true" } else { "false" });
            sink.push_lit_str("\">");
            if is_str {
                emit_assistant_grounding_sink(sink, false, false, &json_unquote(v));
            } else {
                emit_assistant_grounding_sink(sink, false, false, &json_compact(v));
            }
            sink.push_lit_str("</");
            sink.push_delim(K_DSML);
            sink.push_lit_str(tag_param);
            sink.push_lit_str(">");
        }
        sink.push_lit_str("\n</");
        sink.push_delim(K_DSML);
        sink.push_lit_str(tag_inv);
        sink.push_lit_str(">");
    }
    sink.push_lit_str("\n</");
    sink.push_delim(K_DSML);
    sink.push_lit_str(tag_calls);
    sink.push_lit_str(">");
}

#[inline]
fn task_token(t: &str) -> Option<&'static str> {
    match t {
        "action" => Some("<｜action｜>"),
        "query" => Some("<｜query｜>"),
        "authority" => Some("<｜authority｜>"),
        "domain" => Some("<｜domain｜>"),
        "title" => Some("<｜title｜>"),
        "read_url" => Some("<｜read_url｜>"),
        _ => None,
    }
}

fn merge_tool_messages<'a>(in_msgs: &'a [ChatMsg<'a>]) -> Cow<'a, [ChatMsg<'a>]> {
    if !in_msgs.iter().any(|m| m.role.as_ref() == "tool") {
        return Cow::Borrowed(in_msgs);
    }
    let mut out: Vec<ChatMsg<'a>> = Vec::with_capacity(in_msgs.len());
    let mut last_was_merged = false;
    for m in in_msgs {
        if m.role.as_ref() == "tool" {
            let block = format!("<tool_result>{}</tool_result>", m.content);
            if last_was_merged {
                if let Some(last) = out.last_mut() {
                    let s = last.content.to_mut();
                    s.push_str("\n\n");
                    s.push_str(&block);
                    last.image_count += m.image_count;
                }
            } else {
                out.push(ChatMsg {
                    role: Cow::Borrowed("user"),
                    content: Cow::Owned(block),
                    image_count: m.image_count,
                    ..Default::default()
                });
                last_was_merged = true;
            }
            continue;
        }
        if m.role.as_ref() == "user"
            && last_was_merged
            && out.last().is_some_and(|b| b.task.is_empty())
        {
            let last = out.last_mut().unwrap();
            let s = last.content.to_mut();
            s.push_str("\n\n");
            s.push_str(m.content.as_ref());
            last.task = m.task.clone();
            last.image_count += m.image_count;
            continue;
        }
        out.push(m.clone());
        last_was_merged = false;
    }
    Cow::Owned(out)
}

trait TurnSink {
    fn push_delim(&mut self, s: &str);
    fn push_lit_str(&mut self, s: &str);
    fn push_body(&mut self, left_special: bool, right_special: bool, s: String);
}

struct StringSink<'a>(&'a mut String);

impl TurnSink for StringSink<'_> {
    #[inline]
    fn push_delim(&mut self, s: &str) {
        self.0.push_str(s);
    }

    #[inline]
    fn push_lit_str(&mut self, s: &str) {
        self.0.push_str(s);
    }

    #[inline]
    fn push_body(&mut self, _left_special: bool, _right_special: bool, s: String) {
        self.0.push_str(&s);
    }
}

struct SegmentSink {
    segs: Vec<PromptSegment>,
}

impl SegmentSink {
    fn with_capacity(cap: usize) -> Self {
        Self {
            segs: Vec::with_capacity(cap),
        }
    }

    fn push_seg(&mut self, kind: SegmentKind, cacheable: bool, text: String) {
        if text.is_empty() {
            return;
        }
        if !cacheable {
            if let Some(last) = self.segs.last_mut() {
                if !last.cacheable && last.kind == kind {
                    last.text.push_str(&text);
                    return;
                }
            }
        }
        self.segs.push(PromptSegment {
            text,
            kind,
            cacheable,
        });
    }
}

impl TurnSink for SegmentSink {
    #[inline]
    fn push_delim(&mut self, s: &str) {
        if !s.is_empty() {
            self.push_seg(SegmentKind::Delim, false, s.to_owned());
        }
    }

    #[inline]
    fn push_lit_str(&mut self, s: &str) {
        if !s.is_empty() {
            self.push_seg(SegmentKind::Literal, false, s.to_owned());
        }
    }

    #[inline]
    fn push_body(&mut self, left_special: bool, right_special: bool, s: String) {
        self.push_seg(SegmentKind::Literal, left_special && right_special, s);
    }
}

fn find_next_grounding(s: &str) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    for tok in GROUNDING_TOKENS {
        if let Some(pos) = s.find(tok) {
            if best.is_none_or(|(bpos, _)| pos < bpos) {
                best = Some((pos, tok));
            }
        }
    }
    best
}

fn emit_assistant_grounding_sink<S: TurnSink>(
    sink: &mut S,
    left_special: bool,
    right_special: bool,
    text: &str,
) {
    if text.is_empty() {
        return;
    }
    if !text.contains("<｜") {
        sink.push_body(left_special, right_special, text.to_owned());
        return;
    }
    let mut rest = text;
    let mut cur_left = left_special;
    while let Some((pos, gtok)) = find_next_grounding(rest) {
        if pos > 0 {
            sink.push_body(cur_left, true, rest[..pos].to_owned());
        }
        sink.push_delim(gtok);
        rest = &rest[pos + gtok.len()..];
        cur_left = true;
    }
    if !rest.is_empty() {
        sink.push_body(cur_left, right_special, rest.to_owned());
    }
}

fn emit_user_with_images_sink<S: TurnSink>(
    sink: &mut S,
    left_special: bool,
    right_special: bool,
    text: &str,
    mut image_count: usize,
) {
    if text.is_empty() {
        return;
    }
    if image_count == 0 || !text.contains(K_IMAGE_PLACEHOLDER) {
        sink.push_body(left_special, right_special, text.to_owned());
        return;
    }
    let mut rest = text;
    let mut cur_left = left_special;
    while image_count > 0 {
        if let Some(pos) = rest.find(K_IMAGE_PLACEHOLDER) {
            if pos > 0 {
                sink.push_body(cur_left, true, rest[..pos].to_owned());
            }
            sink.push_delim(K_IMAGE_PLACEHOLDER);
            rest = &rest[pos + K_IMAGE_PLACEHOLDER.len()..];
            cur_left = true;
            image_count -= 1;
        } else {
            break;
        }
    }
    if !rest.is_empty() {
        sink.push_body(cur_left, right_special, rest.to_owned());
    }
}

#[inline]
fn turn_starts_with_special_token(idx: usize, msgs: &[ChatMsg<'_>], opts: &EncodeOpts) -> bool {
    let m = &msgs[idx];
    if opts.v41 && idx == 0 && opts.thinking_mode == ThinkingMode::Thinking {
        return true;
    }
    match m.role.as_ref() {
        "system" => opts.v41,
        "developer" | "user" | "latest_reminder" => true,
        _ => false,
    }
}

#[inline]
fn turn_ends_with_special_token(idx: usize, msgs: &[ChatMsg<'_>]) -> bool {
    let m = &msgs[idx];
    if m.role.as_ref() == "assistant" {
        return true;
    }
    if idx + 1 < msgs.len()
        && msgs[idx + 1].role.as_ref() != "assistant"
        && msgs[idx + 1].role.as_ref() != "latest_reminder"
    {
        return false;
    }
    if task_token(m.task.as_ref()).is_some() {
        return true;
    }
    m.role.as_ref() == "user" || m.role.as_ref() == "developer"
}

fn format_turn_sink<S: TurnSink>(
    idx: usize,
    msgs: &[ChatMsg<'_>],
    last_user: isize,
    drop: bool,
    opts: &EncodeOpts,
    sink: &mut S,
) {
    let m = &msgs[idx];
    let thinking = opts.thinking_mode == ThinkingMode::Thinking;
    let left_turn_special = idx == 0 || turn_ends_with_special_token(idx - 1, msgs);
    let right_turn_special =
        idx + 1 == msgs.len() || turn_starts_with_special_token(idx + 1, msgs, opts);
    let emits_tail = !(idx + 1 < msgs.len()
        && msgs[idx + 1].role.as_ref() != "assistant"
        && msgs[idx + 1].role.as_ref() != "latest_reminder");
    let tail_is_special = emits_tail
        && (task_token(m.task.as_ref()).is_some()
            || m.role.as_ref() == "user"
            || m.role.as_ref() == "developer");

    let mut prefix_plain = String::new();
    let mut prefix_left_special = left_turn_special;

    if opts.v41 {
        let effort = idx == 0 && thinking;
        if idx == 0 && (effort || m.role.as_ref() == "system") {
            sink.push_delim(K_SYSTEM);
            prefix_left_special = true;
        }
        if effort {
            let _ = write!(
                prefix_plain,
                "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                opts.effort_budget
            );
        }
        if idx > 0 && m.role.as_ref() == "system" {
            sink.push_delim(K_SYSTEM);
            prefix_left_special = true;
        }
    } else if idx == 0 && thinking {
        match opts.reasoning_effort {
            ReasoningEffort::High => prefix_plain.push_str(EFFORT_HIGH),
            ReasoningEffort::Max => prefix_plain.push_str(EFFORT_MAX),
            ReasoningEffort::Low => {}
        }
    }

    match m.role.as_ref() {
        "system" => {
            let mut body = prefix_plain;
            body.push_str(m.content.as_ref());
            if !m.tools.is_empty() {
                body.push_str("\n\n");
                sink.push_body(prefix_left_special, false, body);
                append_tools_block_sink(sink, &m.tools, opts.v41);
                if !m.response_format.is_empty() {
                    let mut rf = String::with_capacity(m.response_format.len() + 96);
                    rf.push_str("\n\n");
                    response_format_block(&mut rf, m.response_format.as_ref());
                    sink.push_body(false, tail_is_special || right_turn_special, rf);
                }
            } else {
                if !m.response_format.is_empty() {
                    body.push_str("\n\n");
                    response_format_block(&mut body, m.response_format.as_ref());
                }
                sink.push_body(prefix_left_special, tail_is_special || right_turn_special, body);
            }
        }
        "developer" => {
            if !prefix_plain.is_empty() {
                sink.push_body(prefix_left_special, true, prefix_plain);
            }
            sink.push_delim(K_USER);
            let mut body = String::with_capacity(m.content.len() + 64);
            body.push_str(m.content.as_ref());
            if !m.tools.is_empty() {
                body.push_str("\n\n");
                sink.push_body(true, false, body);
                append_tools_block_sink(sink, &m.tools, opts.v41);
                if !m.response_format.is_empty() {
                    let mut rf = String::with_capacity(m.response_format.len() + 96);
                    rf.push_str("\n\n");
                    response_format_block(&mut rf, m.response_format.as_ref());
                    sink.push_body(false, tail_is_special || right_turn_special, rf);
                }
            } else {
                if !m.response_format.is_empty() {
                    body.push_str("\n\n");
                    response_format_block(&mut body, m.response_format.as_ref());
                }
                sink.push_body(true, tail_is_special || right_turn_special, body);
            }
        }
        "user" => {
            if !prefix_plain.is_empty() {
                sink.push_body(prefix_left_special, true, prefix_plain);
            }
            sink.push_delim(K_USER);
            emit_user_with_images_sink(
                sink,
                true,
                tail_is_special || right_turn_special,
                m.content.as_ref(),
                m.image_count,
            );
        }
        "latest_reminder" => {
            if !prefix_plain.is_empty() {
                sink.push_body(prefix_left_special, true, prefix_plain);
            }
            sink.push_delim(K_REMINDER);
            sink.push_body(
                true,
                tail_is_special || right_turn_special,
                m.content.as_ref().to_owned(),
            );
        }
        "assistant" => {
            let prev_task = idx > 0 && !msgs[idx - 1].task.is_empty();
            let mut body_left_special = prefix_left_special;
            if thinking && !prev_task && (!drop || (idx as isize) > last_user) {
                let mut think_body = prefix_plain;
                think_body.push_str(m.reasoning_content.as_ref());
                emit_assistant_grounding_sink(sink, prefix_left_special, true, &think_body);
                sink.push_delim(K_THINK_END);
                body_left_special = true;
                emit_assistant_grounding_sink(sink, body_left_special, m.tool_calls.is_empty(), m.content.as_ref());
            } else {
                if !prefix_plain.is_empty() {
                    sink.push_lit_str(&prefix_plain);
                    body_left_special = false;
                }
                emit_assistant_grounding_sink(sink, body_left_special, m.tool_calls.is_empty(), m.content.as_ref());
            }
            if !m.tool_calls.is_empty() {
                append_render_tool_calls_sink(sink, &m.tool_calls, opts.v41);
            }
            sink.push_delim(K_EOS_STR);
        }
        _ => {
            if !prefix_plain.is_empty() {
                sink.push_body(prefix_left_special, tail_is_special, prefix_plain);
            }
        }
    }

    if emits_tail {
        emit_turn_tail(idx, msgs, last_user, drop, opts, sink);
    }
}

#[inline]
fn emit_turn_tail<S: TurnSink>(
    idx: usize,
    msgs: &[ChatMsg<'_>],
    last_user: isize,
    drop: bool,
    opts: &EncodeOpts,
    sink: &mut S,
) {
    let m = &msgs[idx];
    let thinking = opts.thinking_mode == ThinkingMode::Thinking;

    if let Some(tt) = task_token(m.task.as_ref()) {
        if m.task.as_ref() != "action" {
            sink.push_delim(tt);
        } else {
            sink.push_delim(K_ASSISTANT);
            let is_final = idx + 1 == msgs.len();
            if thinking && !(opts.suppress_final_think && is_final) {
                sink.push_delim(K_THINK_START);
            } else {
                sink.push_delim(K_THINK_END);
            }
            sink.push_delim(tt);
        }
    } else if m.role.as_ref() == "user" || m.role.as_ref() == "developer" {
        sink.push_delim(K_ASSISTANT);
        let is_final = idx + 1 == msgs.len();
        if thinking
            && (!drop || (idx as isize) >= last_user)
            && !(opts.suppress_final_think && is_final)
        {
            sink.push_delim(K_THINK_START);
        } else {
            sink.push_delim(K_THINK_END);
        }
    }
}

#[inline]
fn format_turn(
    idx: usize,
    msgs: &[ChatMsg<'_>],
    last_user: isize,
    drop: bool,
    opts: &EncodeOpts,
    out: &mut String,
) {
    let mut sink = StringSink(out);
    format_turn_sink(idx, msgs, last_user, drop, opts, &mut sink);
}

/// Renders chat messages as segments, marking special-token-bounded spans as `cacheable`.
pub fn encode_messages_segments(in_msgs: &[ChatMsg<'_>], opts: &EncodeOpts) -> Vec<PromptSegment> {
    let msgs = merge_tool_messages(in_msgs);
    let msgs_slice = msgs.as_ref();
    let has_tools = msgs_slice.iter().any(|m| !m.tools.is_empty());
    let drop = opts.drop_thinking && !has_tools;
    let last_user = msgs_slice
        .iter()
        .rposition(|m| m.role.as_ref() == "user" || m.role.as_ref() == "developer")
        .map(|i| i as isize)
        .unwrap_or(-1);

    let mut segs = Vec::with_capacity(msgs_slice.len() * 3 + 1);
    if opts.add_bos {
        segs.push(PromptSegment {
            text: K_BOS.to_owned(),
            kind: SegmentKind::Delim,
            cacheable: false,
        });
    }

    if msgs_slice.len() >= 16 {
        let per_turn: Vec<Vec<PromptSegment>> = (0..msgs_slice.len())
            .into_par_iter()
            .map(|idx| {
                let mut sink = SegmentSink::with_capacity(4);
                format_turn_sink(idx, msgs_slice, last_user, drop, opts, &mut sink);
                sink.segs
            })
            .collect();
        for t in per_turn {
            segs.extend(t);
        }
    } else {
        let mut sink = SegmentSink::with_capacity(msgs_slice.len() * 3);
        for idx in 0..msgs_slice.len() {
            format_turn_sink(idx, msgs_slice, last_user, drop, opts, &mut sink);
        }
        segs.extend(sink.segs);
    }
    segs
}

/// Tokenizes rendered chat messages using `cache` for independent `>= 512`-byte message spans.
pub fn encode_chat_with_cache<F>(
    cache: &RenderTokenCache,
    in_msgs: &[ChatMsg<'_>],
    opts: &EncodeOpts,
    mut encode_fn: F,
) -> Vec<u32>
where
    F: FnMut(&str) -> Vec<u32>,
{
    if !render_token_cache_enabled() {
        let prompt = encode_messages(in_msgs, opts);
        return encode_fn(&prompt);
    }

    let segs = encode_messages_segments(in_msgs, opts);
    let mut out = Vec::new();
    let mut plain_run = String::new();

    for seg in segs {
        if seg.cacheable && seg.text.len() >= RENDER_TOKEN_CACHE_MIN_BYTES {
            if !plain_run.is_empty() {
                out.extend_from_slice(&encode_fn(&plain_run));
                plain_run.clear();
            }
            if let Some(cached) = cache.get(&seg.text) {
                out.extend_from_slice(&cached);
            } else {
                let ids: Arc<[u32]> = Arc::from(encode_fn(&seg.text));
                cache.insert(&seg.text, Arc::clone(&ids));
                out.extend_from_slice(&ids);
            }
        } else {
            plain_run.push_str(&seg.text);
        }
    }
    if !plain_run.is_empty() {
        out.extend_from_slice(&encode_fn(&plain_run));
    }
    out
}

/// Tokenizes rendered chat messages with strict separation between template delimiters (`encode_delim`)
/// and user/tool/schema text (`encode_literal`), controlled by `AFF_LITERAL_USER_TOKENS` (default ON).
pub fn encode_chat_guarded_with_cache<FD, FL>(
    cache: Option<&RenderTokenCache>,
    in_msgs: &[ChatMsg<'_>],
    opts: &EncodeOpts,
    mut encode_delim: FD,
    mut encode_literal: FL,
) -> Vec<u32>
where
    FD: FnMut(&str) -> Vec<u32>,
    FL: FnMut(&str) -> Vec<u32>,
{
    if !literal_user_tokens_enabled() {
        return match cache {
            Some(c) => encode_chat_with_cache(c, in_msgs, opts, encode_delim),
            None => encode_delim(&encode_messages(in_msgs, opts)),
        };
    }

    let segs = encode_messages_segments(in_msgs, opts);
    let rc_on = cache.is_some() && render_token_cache_enabled();
    let mut out = Vec::new();
    let mut run = String::new();
    let mut run_kind: Option<SegmentKind> = None;

    let flush = |out: &mut Vec<u32>,
                 run: &mut String,
                 rk: &mut Option<SegmentKind>,
                 ed: &mut FD,
                 el: &mut FL| {
        if !run.is_empty() {
            match rk.take() {
                Some(SegmentKind::Delim) => out.extend_from_slice(&ed(run)),
                Some(SegmentKind::Literal) => out.extend_from_slice(&el(run)),
                None => {}
            }
            run.clear();
        } else {
            *rk = None;
        }
    };

    for seg in segs {
        if rc_on
            && seg.cacheable
            && seg.kind == SegmentKind::Literal
            && seg.text.len() >= RENDER_TOKEN_CACHE_MIN_BYTES
        {
            flush(
                &mut out,
                &mut run,
                &mut run_kind,
                &mut encode_delim,
                &mut encode_literal,
            );
            let c = cache.unwrap();
            if let Some(cached) = c.get(&seg.text) {
                out.extend_from_slice(&cached);
            } else {
                let ids: Arc<[u32]> = Arc::from(encode_literal(&seg.text));
                c.insert(&seg.text, Arc::clone(&ids));
                out.extend_from_slice(&ids);
            }
        } else {
            if run_kind.is_some() && run_kind != Some(seg.kind) {
                flush(
                    &mut out,
                    &mut run,
                    &mut run_kind,
                    &mut encode_delim,
                    &mut encode_literal,
                );
            }
            run_kind = Some(seg.kind);
            run.push_str(&seg.text);
        }
    }
    flush(
        &mut out,
        &mut run,
        &mut run_kind,
        &mut encode_delim,
        &mut encode_literal,
    );
    out
}

pub fn encode_messages(in_msgs: &[ChatMsg<'_>], opts: &EncodeOpts) -> String {
    let msgs = merge_tool_messages(in_msgs);
    let msgs_slice = msgs.as_ref();

    let has_tools = msgs_slice.iter().any(|m| !m.tools.is_empty());
    let drop = opts.drop_thinking && !has_tools;

    let last_user = msgs_slice
        .iter()
        .rposition(|m| m.role.as_ref() == "user" || m.role.as_ref() == "developer")
        .map(|i| i as isize)
        .unwrap_or(-1);

    let mut est = 256usize;
    for m in msgs_slice {
        est += m.content.len() + m.reasoning_content.len() + m.response_format.len() + 32;
        for t in &m.tools {
            est += t.function_json.len() + t.ns.len() + t.ns_desc.len() + 64;
        }
        for tc in &m.tool_calls {
            est += tc.name.len() + tc.arguments.len() + tc.ns.len() + 64;
        }
    }

    if msgs_slice.len() >= 16 || est >= 8192 {
        let chunks: Vec<String> = (0..msgs_slice.len())
            .into_par_iter()
            .map(|idx| {
                let mut s = String::with_capacity(256);
                format_turn(idx, msgs_slice, last_user, drop, opts, &mut s);
                s
            })
            .collect();
        let total_len: usize = chunks.iter().map(String::len).sum::<usize>()
            + if opts.add_bos { K_BOS.len() } else { 0 };
        let mut out = String::with_capacity(total_len);
        if opts.add_bos {
            out.push_str(K_BOS);
        }
        for c in chunks {
            out.push_str(&c);
        }
        return out;
    }

    let mut out = String::with_capacity(est);
    if opts.add_bos {
        out.push_str(K_BOS);
    }
    for idx in 0..msgs_slice.len() {
        format_turn(idx, msgs_slice, last_user, drop, opts, &mut out);
    }
    out
}
