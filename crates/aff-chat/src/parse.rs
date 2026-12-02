//! DSML repair, completion parser, thinking fallback splitter, and streaming tool-block scanner.

use crate::encode::{ThinkingMode, ToolCall, K_BOS, K_DSML, K_EOS_STR, K_THINK_END, K_THINK_START};
use crate::json::{is_valid_json_non_string, json_quote, skip_ws};
use memchr::memmem;
use std::borrow::Cow;
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedMessage {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall<'static>>,
    pub ok: bool,
    pub error: String,
}

impl Default for ParsedMessage {
    fn default() -> Self {
        Self {
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            ok: true,
            error: String::new(),
        }
    }
}

#[inline]
fn find_sub(haystack: &str, needle: &str, from: usize) -> Option<usize> {
    if from > haystack.len() {
        return None;
    }
    memmem::find(&haystack.as_bytes()[from..], needle.as_bytes()).map(|off| from + off)
}

#[inline]
fn rfind_sub(haystack: &str, needle: &str) -> Option<usize> {
    memmem::rfind(haystack.as_bytes(), needle.as_bytes())
}

fn replace_all_in(s: &mut String, from: &str, to: &str) {
    if !s.contains(from) {
        return;
    }
    let mut out = String::with_capacity(s.len());
    let mut pos = 0usize;
    while let Some(hit) = find_sub(s, from, pos) {
        out.push_str(&s[pos..hit]);
        out.push_str(to);
        pos = hit + from.len();
    }
    out.push_str(&s[pos..]);
    *s = out;
}

pub fn repair_bare_dsml(s: &str, mode: ThinkingMode) -> Cow<'_, str> {
    // Fast-path: clean responses without </think> (in Thinking mode) or without DSML/invoke markers.
    let ds = K_DSML;
    let te_str = K_THINK_END;

    let mut t: Cow<'_, str> = Cow::Borrowed(s);

    // Case 4: abandoned unclosed tool-call draft between two </think> markers.
    // Ignore </think> quoted inside an open tool parameter block or not followed by a top-level
    // `<｜DSML｜ calls` / `<｜DSML｜tool_calls` opener (lucebox #1020).
    if mode == ThinkingMode::Thinking {
        if let Some(te1) = find_sub(s, te_str, 0) {
            let mut best_te2: Option<usize> = None;
            let mut scan = te1 + te_str.len();
            let cl_v41 = format!("</{ds} calls>");
            let cl_v4 = format!("</{ds}tool_calls>");
            let calls_v41 = format!("<{ds} calls");
            let calls_v4 = format!("<{ds}tool_calls");
            let mut q_p1 = QuotedCall::new(
                s,
                scan,
                format!("<{ds} parameter"),
                format!("</{ds} parameter>"),
            );
            let mut q_p2 = QuotedCall::new(
                s,
                scan,
                format!("<{ds}parameter"),
                format!("</{ds}parameter>"),
            );
            let mut q_p3 = QuotedCall::new(
                s,
                scan,
                "<parameter".to_owned(),
                "</parameter>".to_owned(),
            );
            let c1 = find_sub(s, &cl_v41, te1);
            let c2 = find_sub(s, &cl_v4, te1);
            while let Some(te2) = find_sub(s, te_str, scan) {
                let closed_before =
                    c1.is_some_and(|p| p < te2) || c2.is_some_and(|p| p < te2);
                let in_param =
                    q_p1.open_before(te2) || q_p2.open_before(te2) || q_p3.open_before(te2);
                let after = skip_ws(s.as_bytes(), te2 + te_str.len());
                let starts_calls =
                    s[after..].starts_with(&calls_v41) || s[after..].starts_with(&calls_v4);
                if !closed_before && !in_param && starts_calls {
                    best_te2 = Some(te2);
                }
                scan = te2 + te_str.len();
            }
            if let Some(te2) = best_te2 {
                let mut owned = String::with_capacity(s.len() - (te2 - te1));
                owned.push_str(&s[..te1]);
                owned.push_str(&s[te2..]);
                t = Cow::Owned(owned);
            }
        }
    }

    let body_start = if mode == ThinkingMode::Thinking {
        let Some(te) = find_sub(t.as_ref(), te_str, 0) else {
            return t;
        };
        te + te_str.len()
    } else {
        0
    };

    let body_ref = &t.as_ref()[body_start..];
    let has_dup_dsml = find_sub(body_ref, "｜DSML｜｜DSML｜", 0).is_some();
    let has_dsml = find_sub(body_ref, ds, 0).is_some();
    let has_bare_inv = find_sub(body_ref, "<invoke name=", 0).is_some();
    if !has_dup_dsml && !has_dsml && !has_bare_inv {
        return t;
    }

    let mut body = body_ref.to_owned();
    let had_eos = body.ends_with(K_EOS_STR);

    // Case 2: collapse doubled `｜DSML｜｜DSML｜` tokens.
    if has_dup_dsml {
        let dup = format!("{ds}{ds}");
        while let Some(p) = find_sub(&body, &dup, 0) {
            body.replace_range(p..p + dup.len(), ds);
        }
    }

    let open_v4 = format!("<{ds}tool_calls");
    let open_v41 = format!("<{ds} calls");
    let inv_v4 = format!("<{ds}invoke");
    let inv_v41 = format!("<{ds} invoke");

    let has_marked_calls =
        find_sub(&body, &open_v4, 0).is_some() || find_sub(&body, &open_v41, 0).is_some();
    let has_marked_inv =
        find_sub(&body, &inv_v4, 0).is_some() || find_sub(&body, &inv_v41, 0).is_some();

    // Case 3: marker-less `<invoke name="X">` when no marked DSML tags exist in body.
    if !has_marked_calls && !has_marked_inv && find_sub(&body, "<invoke name=", 0).is_some() {
        replace_all_in(&mut body, "<invoke name=", &format!("<{ds}invoke name="));
        replace_all_in(&mut body, "</invoke>", &format!("</{ds}invoke>"));
        replace_all_in(&mut body, "<parameter name=", &format!("<{ds}parameter name="));
        replace_all_in(&mut body, "</parameter>", &format!("</{ds}parameter>"));
        let io = format!("<{ds}invoke");
        let ic = format!("</{ds}invoke>");
        if let (Some(o), Some(c)) = (find_sub(&body, &io, 0), rfind_sub(&body, &ic)) {
            if c >= o {
                body.truncate(c + ic.len());
                body.insert_str(o, &format!("\n\n<{ds}tool_calls>\n"));
                body.push_str(&format!("\n</{ds}tool_calls>"));
                if had_eos {
                    body.push_str(K_EOS_STR);
                }
            }
        }
        let mut res = String::with_capacity(body_start + body.len());
        res.push_str(&t.as_ref()[..body_start]);
        res.push_str(&body);
        return Cow::Owned(res);
    }

    let mut mutated = has_dup_dsml;

    // Case 1: marked invoke present without full opening wrapper.
    if !has_marked_calls && has_marked_inv {
        let p_v41 = find_sub(&body, &inv_v41, 0);
        let p_v4 = find_sub(&body, &inv_v4, 0);
        let is_v41 = match (p_v41, p_v4) {
            (Some(a), Some(b)) => a <= b,
            (Some(_), None) => true,
            _ => false,
        };
        let inv_pos = if is_v41 { p_v41.unwrap() } else { p_v4.unwrap() };
        let mut open_pos = inv_pos;
        let ds_open = format!("<{ds}");
        if inv_pos > 0 {
            if let Some(cand) = memmem::rfind(&body.as_bytes()[..inv_pos], ds_open.as_bytes()) {
                let mid = cand + ds_open.len();
                let between = &body[mid..inv_pos];
                if between
                    .bytes()
                    .all(|ch| matches!(ch, b' ' | b'>' | b'\n' | b'\r' | b'\t' | b'c' | b'a' | b'l' | b's'))
                {
                    open_pos = cand;
                }
            }
        }
        let fixed_open = format!("<{ds}{}", if is_v41 { " calls>\n" } else { "tool_calls>\n" });
        body.replace_range(open_pos..inv_pos, &fixed_open);
        mutated = true;
    }

    // Normalize truncated closing wrappers.
    let has_open_calls =
        find_sub(&body, &open_v41, 0).is_some() || find_sub(&body, &open_v4, 0).is_some();
    if has_open_calls {
        let is_v41 = find_sub(&body, &open_v41, 0).is_some();
        let want_close = format!("</{ds}{}", if is_v41 { " calls>" } else { "tool_calls>" });
        let trunc_c1 = format!("</{ds}>");
        let trunc_c2 = format!("</{ds}calls>");
        if body.contains(&trunc_c1) {
            replace_all_in(&mut body, &trunc_c1, &want_close);
            mutated = true;
        }
        if body.contains(&trunc_c2) {
            replace_all_in(&mut body, &trunc_c2, &want_close);
            mutated = true;
        }
        let cl_v41 = format!("</{ds} calls>");
        let cl_v4 = format!("</{ds}tool_calls>");
        if find_sub(&body, &cl_v41, 0).is_none() && find_sub(&body, &cl_v4, 0).is_none() {
            let ic_v41 = format!("</{ds} invoke>");
            let ic_v4 = format!("</{ds}invoke>");
            let mut end_inv: Option<usize> = None;
            if let Some(c1) = rfind_sub(&body, &ic_v41) {
                end_inv = Some(c1 + ic_v41.len());
            }
            if let Some(c2) = rfind_sub(&body, &ic_v4) {
                let e2 = c2 + ic_v4.len();
                if end_inv.is_none_or(|e1| e2 > e1) {
                    end_inv = Some(e2);
                }
            }
            if let Some(ei) = end_inv {
                body.truncate(ei);
                body.push('\n');
                body.push_str(&want_close);
                if had_eos {
                    body.push_str(K_EOS_STR);
                }
                mutated = true;
            }
        }
    }

    if !mutated {
        return t;
    }
    let mut res = String::with_capacity(body_start + body.len());
    res.push_str(&t.as_ref()[..body_start]);
    res.push_str(&body);
    Cow::Owned(res)
}

struct QuotedCall<'a> {
    text: &'a str,
    open: String,
    close: String,
    next_open: Option<usize>,
    next_close: Option<usize>,
    depth: isize,
}

impl<'a> QuotedCall<'a> {
    fn new(text: &'a str, from: usize, open: String, close: String) -> Self {
        let next_open = find_sub(text, &open, from);
        let next_close = find_sub(text, &close, from);
        Self {
            text,
            open,
            close,
            next_open,
            next_close,
            depth: 0,
        }
    }

    fn open_before(&mut self, to: usize) -> bool {
        while let Some(no) = self.next_open {
            if no + self.open.len() > to {
                break;
            }
            self.depth += 1;
            self.next_open = find_sub(self.text, &self.open, no + self.open.len());
        }
        while let Some(nc) = self.next_close {
            if nc + self.close.len() > to {
                break;
            }
            self.depth -= 1;
            self.next_close = find_sub(self.text, &self.close, nc + self.close.len());
        }
        self.depth > 0
    }
}

pub fn parse_completion(text_in: &str, mode: ThinkingMode) -> ParsedMessage {
    let text_cow = repair_bare_dsml(text_in, mode);
    let text = text_cow.as_ref();
    let dsml = K_DSML;

    let fail = |why: &str| -> ParsedMessage {
        ParsedMessage {
            content: text.to_owned(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            ok: false,
            error: why.to_owned(),
        }
    };

    let mut out = ParsedMessage::default();
    let mut i = 0usize;
    if mode == ThinkingMode::Thinking {
        let Some(te) = find_sub(text, K_THINK_END, 0) else {
            return fail("missing </think>");
        };
        out.reasoning_content = text[..te].to_owned();
        i = te + K_THINK_END.len();
    }

    let tc_open_v41 = format!("<{dsml} calls");
    let tc_open_v4 = format!("<{dsml}tool_calls");
    let tc_open_xml = "<tool_call>".to_owned();
    let inv_bare = "<invoke name=\"";

    let open_markers = [
        format!("\n\n{tc_open_v41}"),
        format!("\n\n{tc_open_v4}"),
        tc_open_v41.clone(),
        tc_open_v4.clone(),
        format!("\n\n{tc_open_xml}"),
        tc_open_xml.clone(),
    ];

    let cl_v41 = format!("</{dsml} calls>");
    let cl_v4 = format!("</{dsml}tool_calls>");
    let cl_xml = "</tool_call>".to_owned();

    let inv_open_v41 = format!("<{dsml} invoke");
    let inv_open_v4 = format!("<{dsml}invoke");
    let inv_open_bare = "<invoke".to_owned();
    let inv_open_func = "<function=".to_owned();

    let pc_v41 = format!("</{dsml} parameter>");
    let pc_v4 = format!("</{dsml}parameter>");
    let pc_bare = "</parameter>".to_owned();

    let po_v41 = format!("<{dsml} parameter");
    let po_v4 = format!("<{dsml}parameter");
    let po_bare = "<parameter".to_owned();

    let ic_v41 = format!("</{dsml} invoke>");
    let ic_v4 = format!("</{dsml}invoke>");
    let ic_bare = "</invoke>".to_owned();
    let ic_func = "</function>".to_owned();

    let mut accumulated_content = String::new();
    let b = text.as_bytes();

    while i < text.len() {
        let mut next_block: Option<usize> = None;
        let mut opener_len = 0usize;
        let mut is_bare_inv = false;

        for marker in &open_markers {
            if let Some(pos) = find_sub(text, marker, i) {
                if next_block.is_none_or(|nb| pos < nb) {
                    next_block = Some(pos);
                    opener_len = marker.len();
                    is_bare_inv = false;
                }
            }
        }

        if next_block.is_none() {
            if let Some(pos) = find_sub(text, inv_bare, i) {
                next_block = Some(pos);
                opener_len = 0;
                is_bare_inv = true;
            }
        }

        let Some(nb) = next_block else {
            let eos_pos = find_sub(text, K_EOS_STR, i);
            let end_pos = eos_pos.unwrap_or(text.len());
            let tail = &text[i..end_pos];
            if !tail.is_empty() {
                if !accumulated_content.is_empty()
                    && !accumulated_content.ends_with('\n')
                    && !tail.starts_with('\n')
                {
                    accumulated_content.push('\n');
                }
                accumulated_content.push_str(tail);
            }
            break;
        };

        let leading = &text[i..nb];
        if !leading.is_empty() {
            if !accumulated_content.is_empty()
                && !accumulated_content.ends_with('\n')
                && !leading.starts_with('\n')
            {
                accumulated_content.push('\n');
            }
            accumulated_content.push_str(leading);
        }

        let mut p = nb + opener_len;
        if !is_bare_inv {
            let Some(gt) = memchr::memchr(b'>', &b[p..]).map(|o| p + o) else {
                return fail("unterminated tool_calls open tag");
            };
            p = gt + 1;
        }

        while p < text.len() {
            p = skip_ws(b, p);
            if p >= text.len() {
                break;
            }
            if text[p..].starts_with(&cl_v41) {
                p += cl_v41.len();
                break;
            }
            if text[p..].starts_with(&cl_v4) {
                p += cl_v4.len();
                break;
            }
            if text[p..].starts_with(&cl_xml) {
                p += cl_xml.len();
                break;
            }

            let mut inv_len = 0usize;
            let mut is_func_syntax = false;
            if text[p..].starts_with(&inv_open_v41) {
                inv_len = inv_open_v41.len();
            } else if text[p..].starts_with(&inv_open_v4) {
                inv_len = inv_open_v4.len();
            } else if text[p..].starts_with(&inv_open_bare) {
                inv_len = inv_open_bare.len();
            } else if text[p..].starts_with(&inv_open_func) {
                inv_len = inv_open_func.len();
                is_func_syntax = true;
            }

            if inv_len == 0 {
                if is_bare_inv {
                    break;
                }
                return fail("tool call format: expected invoke or block close");
            }

            p += inv_len;
            let mut tc_ns = String::new();
            let mut tc_name: String;
            if is_func_syntax {
                let Some(gt) = memchr::memchr(b'>', &b[p..]).map(|o| p + o) else {
                    return fail("tool name format");
                };
                tc_name = text[p..gt].to_owned();
                p = gt + 1;
            } else {
                let Some(gt) = memchr::memchr(b'>', &b[p..]).map(|o| p + o) else {
                    return fail("tool name format");
                };
                let Some(nq) = find_sub(text, "name=\"", p) else {
                    return fail("tool name format");
                };
                if nq >= gt {
                    return fail("tool name format");
                }
                let Some(ne) = memchr::memchr(b'"', &b[nq + 6..]).map(|o| nq + 6 + o) else {
                    return fail("tool name format");
                };
                if ne >= gt {
                    return fail("tool name format");
                }
                tc_name = text[nq + 6..ne].to_owned();
                p = gt + 1;
            }

            if let Some(sep) = tc_name.find("::") {
                tc_ns = tc_name[..sep].to_owned();
                tc_name = tc_name[sep + 2..].to_owned();
            }

            let mut args = String::from("{");
            let mut seen: HashSet<&str> = HashSet::new();
            let mut first_param = true;

            while p < text.len() {
                p = skip_ws(b, p);
                if p >= text.len() {
                    break;
                }
                if text[p..].starts_with(&ic_v41) {
                    p += ic_v41.len();
                    break;
                }
                if text[p..].starts_with(&ic_v4) {
                    p += ic_v4.len();
                    break;
                }
                if text[p..].starts_with(&ic_bare) {
                    p += ic_bare.len();
                    break;
                }
                if text[p..].starts_with(&ic_func) {
                    p += ic_func.len();
                    break;
                }

                let mut p_len = 0usize;
                let mut is_func_param = false;
                if text[p..].starts_with(&po_v41) {
                    p_len = po_v41.len();
                } else if text[p..].starts_with(&po_v4) {
                    p_len = po_v4.len();
                } else if text[p..].starts_with(&po_bare) {
                    if text[p..].starts_with("<parameter=") {
                        p_len = 11;
                        is_func_param = true;
                    } else {
                        p_len = po_bare.len();
                    }
                }

                if p_len == 0 {
                    if text[p..].starts_with(&cl_v41)
                        || text[p..].starts_with(&cl_v4)
                        || text[p..].starts_with(&cl_xml)
                    {
                        break;
                    }
                    return fail("parameter format: expected parameter opener or invoke close");
                }

                p += p_len;
                let key: &str;
                let mut is_str = "true";
                if is_func_param {
                    let Some(gt) = memchr::memchr(b'>', &b[p..]).map(|o| p + o) else {
                        return fail("parameter format");
                    };
                    key = &text[p..gt];
                    p = gt + 1;
                } else {
                    let Some(gt) = memchr::memchr(b'>', &b[p..]).map(|o| p + o) else {
                        return fail("parameter format: missing '>'");
                    };
                    let Some(kq) = find_sub(text, "name=\"", p) else {
                        return fail("parameter format: missing name=\"");
                    };
                    if kq >= gt {
                        return fail("parameter format: missing name=\"");
                    }
                    let Some(ke) = memchr::memchr(b'"', &b[kq + 6..]).map(|o| kq + 6 + o) else {
                        return fail("parameter format");
                    };
                    if ke >= gt {
                        return fail("parameter format");
                    }
                    key = &text[kq + 6..ke];
                    let mut sq = find_sub(text, "string=\"", p);
                    if let Some(s_pos) = sq {
                        if s_pos >= kq && s_pos <= ke {
                            sq = find_sub(text, "string=\"", ke + 1);
                        }
                    }
                    if let Some(s_pos) = sq {
                        if s_pos < gt {
                            let Some(se) = memchr::memchr(b'"', &b[s_pos + 8..]).map(|o| s_pos + 8 + o) else {
                                return fail("parameter format");
                            };
                            if se >= gt {
                                return fail("parameter format");
                            }
                            is_str = &text[s_pos + 8..se];
                        }
                    }
                    if is_str != "true" && is_str != "false" {
                        return fail("parameter string= must be true|false");
                    }
                    p = gt + 1;
                }

                if !seen.insert(key) {
                    return fail("duplicate parameter name");
                }

                let val_start = p;
                let mut q_inv1 = QuotedCall::new(text, val_start, inv_open_v41.clone(), ic_v41.clone());
                let mut q_inv2 = QuotedCall::new(text, val_start, inv_open_v4.clone(), ic_v4.clone());
                let mut q_inv3 = QuotedCall::new(text, val_start, inv_open_bare.clone(), ic_bare.clone());
                let mut q_tc = QuotedCall::new(text, val_start, "<tool_call>".into(), "</tool_call>".into());
                let mut q_fn = QuotedCall::new(text, val_start, "<function=".into(), "</function>".into());

                let mut best_close: Option<usize> = None;
                let mut best_close_len = 0usize;

                for respect_quotes in [true, false] {
                    let mut scan = val_start;
                    while scan < text.len() {
                        let mut next_c: Option<usize> = None;
                        let mut next_clen = 0usize;
                        for tag in [&pc_v41, &pc_v4, &pc_bare] {
                            if let Some(cand) = find_sub(text, tag, scan) {
                                if next_c.is_none_or(|nc| cand < nc) {
                                    next_c = Some(cand);
                                    next_clen = tag.len();
                                }
                            }
                        }
                        let Some(nc) = next_c else {
                            break;
                        };
                        let in_quoted = respect_quotes
                            && (q_inv1.open_before(nc)
                                || q_inv2.open_before(nc)
                                || q_inv3.open_before(nc)
                                || q_tc.open_before(nc)
                                || q_fn.open_before(nc));
                        let ok = if in_quoted {
                            false
                        } else {
                            let after = skip_ws(b, nc + next_clen);
                            let tail_s = &text[after..];
                            let next_ok = after == text.len()
                                || tail_s.starts_with(&po_v41)
                                || tail_s.starts_with(&po_v4)
                                || tail_s.starts_with(&po_bare)
                                || tail_s.starts_with(&ic_v41)
                                || tail_s.starts_with(&ic_v4)
                                || tail_s.starts_with(&ic_bare)
                                || tail_s.starts_with(&ic_func)
                                || tail_s.starts_with(&cl_v41)
                                || tail_s.starts_with(&cl_v4)
                                || tail_s.starts_with(&cl_xml);
                            next_ok
                                && (is_str != "false"
                                    || is_valid_json_non_string(&text[val_start..nc]))
                        };
                        if ok {
                            best_close = Some(nc);
                            best_close_len = next_clen;
                            break;
                        }
                        scan = nc + 1;
                    }
                    if best_close.is_some() {
                        break;
                    }
                }

                let Some(bc) = best_close else {
                    return fail("unclosed parameter");
                };

                let val = &text[val_start..bc];
                p = bc + best_close_len;

                if !first_param {
                    args.push_str(", ");
                }
                first_param = false;
                args.push_str(&json_quote(key));
                args.push_str(": ");
                if is_str == "true" {
                    args.push_str(&json_quote(val));
                } else {
                    args.push_str(val);
                }
            }

            args.push('}');
            out.tool_calls.push(ToolCall {
                id: Cow::Borrowed(""),
                name: Cow::Owned(tc_name),
                arguments: Cow::Owned(args),
                ns: Cow::Owned(tc_ns),
            });
        }

        i = p;
    }

    out.content = accumulated_content;
    if let Some(stripped) = out.content.strip_suffix(K_EOS_STR) {
        let len = stripped.len();
        out.content.truncate(len);
    }

    for sp in [K_BOS, K_EOS_STR, K_THINK_START, K_THINK_END] {
        if out.content.contains(sp) {
            return fail("special token in content");
        }
        if out.tool_calls.is_empty() && out.reasoning_content.contains(sp) {
            return fail("special token in content");
        }
    }

    out
}

pub fn split_thinking_fallback(raw: &str, mode: ThinkingMode) -> (&str, &str) {
    if mode == ThinkingMode::Thinking {
        if let Some(te) = find_sub(raw, K_THINK_END, 0) {
            return (&raw[..te], &raw[te + K_THINK_END.len()..]);
        }
    }
    ("", raw)
}

#[derive(Clone, Debug, Default)]
pub struct ToolBlockScanState {
    pub pos: usize,
    pub initialized: bool,
    pub calls_depth: i32,
    pub inv_depth: i32,
    pub param_depth: i32,
    pub saw_calls: bool,
    pub saw_inv: bool,
}

impl ToolBlockScanState {
    pub fn scan(&mut self, s: &str, at: usize) -> Option<usize> {
        if !self.initialized {
            self.pos = at;
            self.initialized = true;
        }
        const CALLS_O1: &str = "<｜DSML｜ calls";
        const CALLS_O2: &str = "<｜DSML｜tool_calls";
        const CALLS_O3: &str = "<｜DSML｜calls>";
        const CALLS_O4: &str = "<｜DSML｜>";

        const INV_O1: &str = "<｜DSML｜ invoke";
        const INV_O2: &str = "<｜DSML｜invoke";
        const INV_O3: &str = "<invoke";

        const PAR_O1: &str = "<｜DSML｜ parameter";
        const PAR_O2: &str = "<｜DSML｜parameter";
        const PAR_O3: &str = "<parameter";

        const PAR_C1: &str = "</｜DSML｜ parameter>";
        const PAR_C2: &str = "</｜DSML｜parameter>";
        const PAR_C3: &str = "</parameter>";

        const INV_C1: &str = "</｜DSML｜ invoke>";
        const INV_C2: &str = "</｜DSML｜invoke>";
        const INV_C3: &str = "</invoke>";

        const CALLS_C1: &str = "</｜DSML｜ calls>";
        const CALLS_C2: &str = "</｜DSML｜tool_calls>";
        const CALLS_C3: &str = "</｜DSML｜calls>";
        const CALLS_C4: &str = "</｜DSML｜>";

        const ALL_TAGS: [&str; 20] = [
            CALLS_O1, CALLS_O2, CALLS_O3, CALLS_O4,
            INV_O1, INV_O2, INV_O3,
            PAR_O1, PAR_O2, PAR_O3,
            PAR_C1, PAR_C2, PAR_C3,
            INV_C1, INV_C2, INV_C3,
            CALLS_C1, CALLS_C2, CALLS_C3, CALLS_C4,
        ];

        let b = s.as_bytes();
        while self.pos < b.len() {
            let Some(rel_lt) = memchr::memchr(b'<', &b[self.pos..]) else {
                self.pos = b.len();
                return None;
            };
            let lt = self.pos + rel_lt;
            self.pos = lt;
            let tail = &s[lt..];
            let rem = tail.len();

            for tag in ALL_TAGS {
                if rem < tag.len() && tag.as_bytes()[..rem] == tail.as_bytes()[..rem] {
                    return None;
                }
            }

            let is_ws_or_gt = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | b'\r' | b'>');
            let mut need_more = false;
            let match_open_delim = |tag: &str, allow_eq: bool, need_more: &mut bool| -> bool {
                if rem < tag.len() || !tail.starts_with(tag) {
                    return false;
                }
                if rem == tag.len() {
                    *need_more = true;
                    return false;
                }
                let nxt = b[lt + tag.len()];
                is_ws_or_gt(nxt) || (allow_eq && nxt == b'=')
            };

            if match_open_delim(CALLS_O1, false, &mut need_more) {
                self.calls_depth += 1;
                self.saw_calls = true;
                self.pos = lt + CALLS_O1.len();
                continue;
            }
            if need_more {
                return None;
            }
            if match_open_delim(CALLS_O2, false, &mut need_more) {
                self.calls_depth += 1;
                self.saw_calls = true;
                self.pos = lt + CALLS_O2.len();
                continue;
            }
            if need_more {
                return None;
            }
            if tail.starts_with(CALLS_O3) {
                self.calls_depth += 1;
                self.saw_calls = true;
                self.pos = lt + CALLS_O3.len();
                continue;
            }
            if tail.starts_with(CALLS_O4) && self.param_depth == 0 && self.inv_depth == 0 {
                self.calls_depth += 1;
                self.saw_calls = true;
                self.pos = lt + CALLS_O4.len();
                continue;
            }

            if match_open_delim(INV_O1, false, &mut need_more) {
                self.inv_depth += 1;
                self.saw_inv = true;
                self.pos = lt + INV_O1.len();
                continue;
            }
            if need_more {
                return None;
            }
            if match_open_delim(INV_O2, false, &mut need_more) {
                self.inv_depth += 1;
                self.saw_inv = true;
                self.pos = lt + INV_O2.len();
                continue;
            }
            if need_more {
                return None;
            }
            if match_open_delim(INV_O3, false, &mut need_more) {
                self.inv_depth += 1;
                self.saw_inv = true;
                self.pos = lt + INV_O3.len();
                continue;
            }
            if need_more {
                return None;
            }

            if match_open_delim(PAR_O1, false, &mut need_more) {
                self.param_depth += 1;
                self.pos = lt + PAR_O1.len();
                continue;
            }
            if need_more {
                return None;
            }
            if match_open_delim(PAR_O2, false, &mut need_more) {
                self.param_depth += 1;
                self.pos = lt + PAR_O2.len();
                continue;
            }
            if need_more {
                return None;
            }
            if match_open_delim(PAR_O3, true, &mut need_more) {
                self.param_depth += 1;
                self.pos = lt + PAR_O3.len();
                continue;
            }
            if need_more {
                return None;
            }

            let par_clen = if tail.starts_with(PAR_C1) {
                PAR_C1.len()
            } else if tail.starts_with(PAR_C2) {
                PAR_C2.len()
            } else if tail.starts_with(PAR_C3) {
                PAR_C3.len()
            } else {
                0
            };
            if par_clen > 0 {
                if self.param_depth > 0 {
                    let after = skip_ws(b, lt + par_clen);
                    if after == b.len() {
                        return None;
                    }
                    let after_s = &s[after..];
                    let arem = after_s.len();
                    const DS_OPEN: &str = "<｜DSML｜";
                    const DS_CLOSE: &str = "</｜DSML｜";
                    if arem < DS_OPEN.len() && DS_OPEN.as_bytes()[..arem] == after_s.as_bytes()[..arem] {
                        return None;
                    }
                    if arem < DS_CLOSE.len() && DS_CLOSE.as_bytes()[..arem] == after_s.as_bytes()[..arem] {
                        return None;
                    }
                    if after_s.starts_with(DS_OPEN) || after_s.starts_with(DS_CLOSE) {
                        self.param_depth -= 1;
                    } else {
                        const NEXT_TAGS: [&str; 5] = [
                            "<parameter",
                            "</parameter>",
                            "</invoke>",
                            "</tool_call>",
                            "</function>",
                        ];
                        for nt in NEXT_TAGS {
                            if arem < nt.len() && nt.as_bytes()[..arem] == after_s.as_bytes()[..arem] {
                                return None;
                            }
                            if after_s.starts_with(nt) {
                                self.param_depth -= 1;
                                break;
                            }
                        }
                    }
                }
                self.pos = lt + par_clen;
                continue;
            }

            let (inv_clen, bare_inv_close) = if tail.starts_with(INV_C1) {
                (INV_C1.len(), false)
            } else if tail.starts_with(INV_C2) {
                (INV_C2.len(), false)
            } else if tail.starts_with(INV_C3) {
                (INV_C3.len(), true)
            } else {
                (0, false)
            };
            if inv_clen > 0 {
                if self.param_depth > 0 {
                    if self.inv_depth > 1 {
                        self.inv_depth -= 1;
                    }
                    self.pos = lt + inv_clen;
                    continue;
                }
                if self.inv_depth > 0 {
                    self.inv_depth -= 1;
                }
                self.pos = lt + inv_clen;
                if bare_inv_close
                    && !self.saw_calls
                    && self.calls_depth == 0
                    && self.inv_depth == 0
                    && self.param_depth == 0
                {
                    return Some(self.pos);
                }
                continue;
            }

            let calls_clen = if tail.starts_with(CALLS_C1) {
                CALLS_C1.len()
            } else if tail.starts_with(CALLS_C2) {
                CALLS_C2.len()
            } else if tail.starts_with(CALLS_C3) {
                CALLS_C3.len()
            } else if tail.starts_with(CALLS_C4) {
                CALLS_C4.len()
            } else {
                0
            };
            if calls_clen > 0 {
                if self.param_depth > 0 || self.inv_depth > 0 {
                    if self.calls_depth > 1 {
                        self.calls_depth -= 1;
                    }
                    self.pos = lt + calls_clen;
                    continue;
                }
                if self.calls_depth > 1 {
                    self.calls_depth -= 1;
                    self.pos = lt + calls_clen;
                    continue;
                }
                self.calls_depth = 0;
                self.pos = lt + calls_clen;
                return Some(self.pos);
            }

            self.pos = lt + 1;
        }
        None
    }
}

pub fn tool_block_close_end(s: &str, at: usize) -> Option<usize> {
    let mut st = ToolBlockScanState::default();
    st.scan(s, at)
}
