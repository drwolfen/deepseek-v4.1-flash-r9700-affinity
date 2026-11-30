//! DeepSeek-V4 / V4.1 chat prompt encoder with zero-copy `Cow<str>` inputs and Rayon parallel turn formatting.

use crate::json::{json_compact, json_is_string, json_members, json_quote, json_unquote};
use rayon::prelude::*;
use std::borrow::Cow;
use std::fmt::Write as _;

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

fn append_tools_block(out: &mut String, tools: &[ToolDef<'_>], v41: bool) {
    let (tag_calls, tag_inv, tag_param) = if v41 {
        (" calls", " invoke", " parameter")
    } else {
        ("tool_calls", "invoke", "parameter")
    };
    out.push_str("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
    out.push_str(K_DSML);
    out.push_str(tag_calls);
    out.push_str(">\" block like the following:\n\n<");
    out.push_str(K_DSML);
    out.push_str(tag_calls);
    out.push_str(">\n<");
    out.push_str(K_DSML);
    out.push_str(tag_inv);
    out.push_str(" name=\"$TOOL_NAME\">\n<");
    out.push_str(K_DSML);
    out.push_str(tag_param);
    out.push_str(" name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    out.push_str(K_DSML);
    out.push_str(tag_param);
    out.push_str(">\n...\n</");
    out.push_str(K_DSML);
    out.push_str(tag_inv);
    out.push_str(">\n<");
    out.push_str(K_DSML);
    out.push_str(tag_inv);
    out.push_str(" name=\"$TOOL_NAME2\">\n...\n</");
    out.push_str(K_DSML);
    out.push_str(tag_inv);
    out.push_str(">\n</");
    out.push_str(K_DSML);
    out.push_str(tag_calls);
    out.push_str(">\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
    out.push_str(K_THINK_START);
    out.push_str("), you MUST output your complete reasoning inside ");
    out.push_str(K_THINK_START);
    out.push_str("...");
    out.push_str(K_THINK_END);
    out.push_str(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    out.push_str(K_THINK_END);
    out.push_str(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    for (i, td) in tools.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&apply_tool_namespace(td));
    }
    out.push_str("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

fn append_render_tool_calls(out: &mut String, tcs: &[ToolCall<'_>], v41: bool) {
    let (tag_calls, tag_inv, tag_param) = if v41 {
        (" calls", " invoke", " parameter")
    } else {
        ("tool_calls", "invoke", "parameter")
    };
    out.push_str("\n\n<");
    out.push_str(K_DSML);
    out.push_str(tag_calls);
    out.push_str(">\n");
    for (i, tc) in tcs.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push('<');
        out.push_str(K_DSML);
        out.push_str(tag_inv);
        out.push_str(" name=\"");
        if !tc.ns.is_empty() && !tc.name.contains("::") {
            out.push_str(tc.ns.as_ref());
            out.push_str("::");
        }
        out.push_str(tc.name.as_ref());
        out.push_str("\">\n");

        let arg_str = tc.arguments.as_ref();
        let mut members = json_members(arg_str);
        let fallback_val;
        if members.is_empty() && !arg_str.is_empty() && !arg_str.contains('{') {
            fallback_val = json_quote(arg_str);
            members.push((Cow::Borrowed("arguments"), fallback_val.as_str()));
        }
        for (m, (k, v)) in members.iter().enumerate() {
            if m > 0 {
                out.push('\n');
            }
            let is_str = json_is_string(v);
            out.push('<');
            out.push_str(K_DSML);
            out.push_str(tag_param);
            out.push_str(" name=\"");
            out.push_str(k.as_ref());
            out.push_str("\" string=\"");
            out.push_str(if is_str { "true" } else { "false" });
            out.push_str("\">");
            if is_str {
                out.push_str(&json_unquote(v));
            } else {
                out.push_str(&json_compact(v));
            }
            out.push_str("</");
            out.push_str(K_DSML);
            out.push_str(tag_param);
            out.push('>');
        }
        out.push_str("\n</");
        out.push_str(K_DSML);
        out.push_str(tag_inv);
        out.push('>');
    }
    out.push_str("\n</");
    out.push_str(K_DSML);
    out.push_str(tag_calls);
    out.push('>');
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
                }
            } else {
                out.push(ChatMsg {
                    role: Cow::Borrowed("user"),
                    content: Cow::Owned(block),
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
            continue;
        }
        out.push(m.clone());
        last_was_merged = false;
    }
    Cow::Owned(out)
}

fn format_turn(
    idx: usize,
    msgs: &[ChatMsg<'_>],
    last_user: isize,
    drop: bool,
    opts: &EncodeOpts,
    out: &mut String,
) {
    let m = &msgs[idx];
    let thinking = opts.thinking_mode == ThinkingMode::Thinking;

    if opts.v41 {
        let effort = idx == 0 && thinking;
        if idx == 0 && (effort || m.role.as_ref() == "system") {
            out.push_str(K_SYSTEM);
        }
        if effort {
            let _ = write!(
                out,
                "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                opts.effort_budget
            );
        }
        if idx > 0 && m.role.as_ref() == "system" {
            out.push_str(K_SYSTEM);
        }
    } else if idx == 0 && thinking {
        match opts.reasoning_effort {
            ReasoningEffort::High => out.push_str(EFFORT_HIGH),
            ReasoningEffort::Max => out.push_str(EFFORT_MAX),
            ReasoningEffort::Low => {}
        }
    }

    match m.role.as_ref() {
        "system" => {
            out.push_str(m.content.as_ref());
            if !m.tools.is_empty() {
                out.push_str("\n\n");
                append_tools_block(out, &m.tools, opts.v41);
            }
            if !m.response_format.is_empty() {
                out.push_str("\n\n");
                response_format_block(out, m.response_format.as_ref());
            }
        }
        "developer" => {
            out.push_str(K_USER);
            out.push_str(m.content.as_ref());
            if !m.tools.is_empty() {
                out.push_str("\n\n");
                append_tools_block(out, &m.tools, opts.v41);
            }
            if !m.response_format.is_empty() {
                out.push_str("\n\n");
                response_format_block(out, m.response_format.as_ref());
            }
        }
        "user" => {
            out.push_str(K_USER);
            out.push_str(m.content.as_ref());
        }
        "latest_reminder" => {
            out.push_str(K_REMINDER);
            out.push_str(m.content.as_ref());
        }
        "assistant" => {
            let prev_task = idx > 0 && !msgs[idx - 1].task.is_empty();
            if thinking && !prev_task && (!drop || (idx as isize) > last_user) {
                out.push_str(m.reasoning_content.as_ref());
                out.push_str(K_THINK_END);
            }
            out.push_str(m.content.as_ref());
            if !m.tool_calls.is_empty() {
                append_render_tool_calls(out, &m.tool_calls, opts.v41);
            }
            out.push_str(K_EOS_STR);
        }
        _ => {}
    }

    if idx + 1 < msgs.len()
        && msgs[idx + 1].role.as_ref() != "assistant"
        && msgs[idx + 1].role.as_ref() != "latest_reminder"
    {
        return;
    }

    if let Some(tt) = task_token(m.task.as_ref()) {
        if m.task.as_ref() != "action" {
            out.push_str(tt);
        } else {
            out.push_str(K_ASSISTANT);
            let is_final = idx + 1 == msgs.len();
            if thinking && !(opts.suppress_final_think && is_final) {
                out.push_str(K_THINK_START);
            } else {
                out.push_str(K_THINK_END);
            }
            out.push_str(tt);
        }
    } else if m.role.as_ref() == "user" || m.role.as_ref() == "developer" {
        out.push_str(K_ASSISTANT);
        let is_final = idx + 1 == msgs.len();
        if thinking
            && (!drop || (idx as isize) >= last_user)
            && !(opts.suppress_final_think && is_final)
        {
            out.push_str(K_THINK_START);
        } else {
            out.push_str(K_THINK_END);
        }
    }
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
