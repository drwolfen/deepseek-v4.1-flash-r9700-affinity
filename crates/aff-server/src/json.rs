//! UTF-8 sanitization, AVX2-accelerated JSON string escaping, and tolerant OpenAI request JSON parsing.

use aff_core::{active_cpu_isa, CpuIsa};
use std::fmt::Write as _;

const K_UTF8_REPLACEMENT: &str = "\u{FFFD}";

/// Validates one UTF-8 codepoint starting at `s[i..]`.
/// Returns `Ok(len)` (`1..=4`) or `Err(skip)` (`1..=3` maximal ill-formed subpart length).
fn utf8_next(s: &[u8], i: usize) -> Result<usize, usize> {
    let n = s.len();
    let b0 = s[i];
    if b0 < 0x80 {
        return Ok(1);
    }
    if (0xC2..=0xDF).contains(&b0) {
        if i + 1 < n && (s[i + 1] & 0xC0) == 0x80 {
            return Ok(2);
        }
        return Err(1);
    }
    if (0xE0..=0xEF).contains(&b0) {
        if i + 1 < n {
            let b1 = s[i + 1];
            let b1_ok = match b0 {
                0xE0 => (0xA0..=0xBF).contains(&b1),
                0xED => (0x80..=0x9F).contains(&b1),
                _ => (0x80..=0xBF).contains(&b1),
            };
            if b1_ok {
                if i + 2 < n && (s[i + 2] & 0xC0) == 0x80 {
                    return Ok(3);
                }
                return Err(2);
            }
        }
        return Err(1);
    }
    if (0xF0..=0xF4).contains(&b0) {
        if i + 1 < n {
            let b1 = s[i + 1];
            let b1_ok = match b0 {
                0xF0 => (0x90..=0xBF).contains(&b1),
                0xF4 => (0x80..=0x8F).contains(&b1),
                _ => (0x80..=0xBF).contains(&b1),
            };
            if b1_ok {
                if i + 2 < n && (s[i + 2] & 0xC0) == 0x80 {
                    if i + 3 < n && (s[i + 3] & 0xC0) == 0x80 {
                        return Ok(4);
                    }
                    return Err(3);
                }
                return Err(2);
            }
        }
        return Err(1);
    }
    Err(1)
}

/// Returns the largest prefix length `<= limit` that does not split a valid UTF-8 codepoint.
pub fn utf8_safe_end(s: &[u8], limit: usize) -> usize {
    let limit = limit.min(s.len());
    if limit == 0 {
        return 0;
    }
    if s[limit - 1] < 0x80 {
        return limit;
    }
    let mut lead = limit - 1;
    let mut cont = 0usize;
    while lead > 0 && cont < 3 && (s[lead] & 0xC0) == 0x80 {
        lead -= 1;
        cont += 1;
    }
    let b0 = s[lead];
    if (b0 & 0xC0) == 0x80 || !(0xC2..=0xF4).contains(&b0) {
        return limit;
    }
    let have = limit - lead;
    let need = if b0 >= 0xF0 {
        4
    } else if b0 >= 0xE0 {
        3
    } else {
        2
    };
    if have >= need {
        return limit;
    }
    if have >= 2 {
        let b1 = s[lead + 1];
        if b0 == 0xE0 && !(0xA0..=0xBF).contains(&b1) {
            return limit;
        }
        if b0 == 0xED && !(0x80..=0x9F).contains(&b1) {
            return limit;
        }
        if b0 == 0xF0 && !(0x90..=0xBF).contains(&b1) {
            return limit;
        }
        if b0 == 0xF4 && !(0x80..=0x8F).contains(&b1) {
            return limit;
        }
    }
    lead
}

/// Replaces ill-formed UTF-8 byte sequences with U+FFFD, matching `sanitize_utf8` in `server.cpp`.
pub fn sanitize_utf8(s: &[u8]) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        match utf8_next(s, i) {
            Ok(len) => {
                // SAFETY: `utf8_next` verified `s[i..i + len]` is valid UTF-8.
                out.push_str(unsafe { std::str::from_utf8_unchecked(&s[i..i + len]) });
                i += len;
            }
            Err(skip) => {
                out.push_str(K_UTF8_REPLACEMENT);
                i += skip;
            }
        }
    }
    out
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn scan_clean_ascii_avx2(p: *const u8, mut i: usize, n: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;

    let v_1f = _mm256_set1_epi8(0x1F);
    let v_quote = _mm256_set1_epi8(b'"' as i8);
    let v_bslash = _mm256_set1_epi8(b'\\' as i8);
    while i + 32 <= n {
        let chunk = _mm256_loadu_si256(p.add(i) as *const __m256i);
        let in_range = _mm256_cmpgt_epi8(chunk, v_1f);
        let bad_ch = _mm256_or_si256(
            _mm256_cmpeq_epi8(chunk, v_quote),
            _mm256_cmpeq_epi8(chunk, v_bslash),
        );
        let clean = _mm256_andnot_si256(bad_ch, in_range);
        let clean_mask = _mm256_movemask_epi8(clean) as u32;
        if clean_mask != 0xFFFF_FFFF {
            i += (!clean_mask).trailing_zeros() as usize;
            break;
        }
        i += 32;
    }
    i
}

/// Escapes `s` into an existing `String` buffer without intermediate allocations.
pub fn json_escape_into(s: &[u8], out: &mut String) {
    let n = s.len();
    let mut i = 0usize;
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    let use_avx2 = active_cpu_isa() >= CpuIsa::Avx2;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    let use_avx2 = false;

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if use_avx2 && n >= 32 {
        i = unsafe { scan_clean_ascii_avx2(s.as_ptr(), 0, n) };
        if i == n {
            // SAFETY: clean ASCII bytes in 0x20..=0x7F are valid UTF-8.
            out.push_str(unsafe { std::str::from_utf8_unchecked(s) });
            return;
        }
    }

    out.reserve(n + 16);
    if i > 0 {
        out.push_str(unsafe { std::str::from_utf8_unchecked(&s[..i]) });
    }
    while i < n {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if use_avx2 && i + 32 <= n {
            let start = i;
            i = unsafe { scan_clean_ascii_avx2(s.as_ptr(), i, n) };
            if i > start {
                out.push_str(unsafe { std::str::from_utf8_unchecked(&s[start..i]) });
                if i >= n {
                    break;
                }
            }
        }
        let c = s[i];
        if c < 0x80 {
            match c {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                0..=0x1F => {
                    let _ = write!(out, "\\u{:04x}", c);
                }
                _ => out.push(c as char),
            }
            i += 1;
            continue;
        }
        match utf8_next(s, i) {
            Ok(len) => {
                out.push_str(unsafe { std::str::from_utf8_unchecked(&s[i..i + len]) });
                i += len;
            }
            Err(skip) => {
                out.push_str(K_UTF8_REPLACEMENT);
                i += skip;
            }
        }
    }
}

pub fn json_escape(s: &str) -> String {
    json_escape_bytes(s.as_bytes())
}

pub fn json_escape_bytes(s: &[u8]) -> String {
    let mut out = String::new();
    json_escape_into(s, &mut out);
    out
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct JsonSpan {
    pub start: usize,
    pub end: usize,
}

#[inline]
fn skip_ws(s: &[u8], mut p: usize) -> usize {
    while p < s.len() && matches!(s[p], b' ' | b'\n' | b'\t' | b'\r') {
        p += 1;
    }
    p
}

fn scan_str_end(s: &[u8], q0: usize) -> Option<usize> {
    let mut k = q0 + 1;
    while k < s.len() {
        if s[k] == b'\\' {
            if k + 1 >= s.len() {
                return None;
            }
            k += 2;
        } else if s[k] == b'"' {
            return Some(k);
        } else {
            k += 1;
        }
    }
    None
}

/// Scans a top-level JSON object in a single pass, preserving raw byte spans per key.
pub(crate) fn scan_top_level_object(s: &[u8]) -> Option<Vec<(String, JsonSpan)>> {
    let mut fields = Vec::new();
    let mut i = skip_ws(s, 0);
    if i >= s.len() || s[i] != b'{' {
        return None;
    }
    i = skip_ws(s, i + 1);
    if i < s.len() && s[i] == b'}' {
        return (skip_ws(s, i + 1) == s.len()).then_some(fields);
    }

    while i < s.len() {
        i = skip_ws(s, i);
        if i >= s.len() || s[i] != b'"' {
            return None;
        }
        let k1 = scan_str_end(s, i)?;
        let raw_key = &s[i + 1..k1];
        let key = if !raw_key.contains(&b'\\') {
            String::from_utf8_lossy(raw_key).into_owned()
        } else {
            let mut kbuf = String::with_capacity(raw_key.len());
            let mut k = 0usize;
            while k < raw_key.len() {
                if raw_key[k] == b'\\' && k + 1 < raw_key.len() {
                    k += 1;
                    match raw_key[k] {
                        b'n' => kbuf.push('\n'),
                        b't' => kbuf.push('\t'),
                        b'r' => kbuf.push('\r'),
                        b'"' => kbuf.push('"'),
                        b'\\' => kbuf.push('\\'),
                        other => kbuf.push(other as char),
                    }
                } else {
                    kbuf.push(raw_key[k] as char);
                }
                k += 1;
            }
            kbuf
        };
        i = skip_ws(s, k1 + 1);
        if i >= s.len() || s[i] != b':' {
            return None;
        }
        i = skip_ws(s, i + 1);
        if i >= s.len() {
            return None;
        }
        let vstart = i;
        let vend: usize;
        if s[i] == b'"' {
            vend = scan_str_end(s, i)? + 1;
        } else if s[i] == b'{' || s[i] == b'[' {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            let mut closed = None;
            for (k, &c) in s.iter().enumerate().skip(i) {
                if in_str {
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        in_str = false;
                    }
                    continue;
                }
                if c == b'"' {
                    in_str = true;
                    continue;
                }
                if c == b'{' || c == b'[' {
                    depth += 1;
                } else if c == b'}' || c == b']' {
                    depth -= 1;
                    if depth == 0 {
                        closed = Some(k + 1);
                        break;
                    }
                }
            }
            vend = closed?;
        } else {
            let mut k = i;
            while k < s.len()
                && !matches!(s[k], b',' | b'}' | b' ' | b'\n' | b'\t' | b'\r')
            {
                k += 1;
            }
            if k == i {
                return None;
            }
            vend = k;
        }
        fields.push((key, JsonSpan { start: vstart, end: vend }));
        i = skip_ws(s, vend);
        if i >= s.len() {
            return None;
        }
        if s[i] == b'}' {
            return (skip_ws(s, i + 1) == s.len()).then_some(fields);
        }
        if s[i] != b',' {
            return None;
        }
        i += 1;
    }
    None
}

pub(crate) fn find_field<'a>(fields: &'a [(String, JsonSpan)], key: &str) -> Option<JsonSpan> {
    fields.iter().find(|(k, _)| k == key).map(|(_, sp)| *sp)
}

fn find_top_key(s: &[u8], key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let pat_b = pat.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0usize;
    while i < s.len() {
        let c = s[i];
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == b'"' {
            if depth == 1 && s[i..].starts_with(pat_b) {
                let q = skip_ws(s, i + pat_b.len());
                if q < s.len() && s[q] == b':' {
                    return Some(q + 1);
                }
            }
            in_str = true;
            i += 1;
            continue;
        }
        if c == b'{' || c == b'[' {
            depth += 1;
        } else if (c == b'}' || c == b']') && depth > 0 {
            depth -= 1;
        }
        i += 1;
    }
    None
}

fn hex4_val(q: &[u8]) -> Option<u32> {
    if q.len() < 4 {
        return None;
    }
    let s = std::str::from_utf8(&q[..4]).ok()?;
    u32::from_str_radix(s, 16).ok()
}

pub(crate) fn read_json_string(s: &[u8], pos: &mut usize) -> String {
    let mut p = skip_ws(s, *pos);
    if p >= s.len() || s[p] != b'"' {
        *pos = p;
        return String::new();
    }
    p += 1;
    let mut scan = p;
    while scan < s.len() && s[scan] != b'"' {
        if s[scan] == b'\\' && scan + 1 < s.len() {
            scan += 2;
        } else {
            scan += 1;
        }
    }
    let mut out = Vec::with_capacity(scan.saturating_sub(p));
    while p < s.len() && s[p] != b'"' {
        let chunk = p;
        while p < s.len() && s[p] != b'"' && s[p] != b'\\' {
            p += 1;
        }
        if p > chunk {
            out.extend_from_slice(&s[chunk..p]);
        }
        if p >= s.len() || s[p] != b'\\' {
            continue;
        }
        if p + 1 >= s.len() {
            out.push(b'\\');
            p += 1;
            break;
        }
        p += 1;
        match s[p] {
            b'n' => out.push(b'\n'),
            b't' => out.push(b'\t'),
            b'r' => out.push(b'\r'),
            b'"' => out.push(b'"'),
            b'\\' => out.push(b'\\'),
            b'u' => {
                if let Some(mut cp) = hex4_val(&s[p + 1..]) {
                    p += 4;
                    if (0xD800..0xDC00).contains(&cp)
                        && p + 2 < s.len()
                        && s[p + 1] == b'\\'
                        && s[p + 2] == b'u'
                    {
                        if let Some(lo) = hex4_val(&s[p + 3..]) {
                            if (0xDC00..0xE000).contains(&lo) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                p += 6;
                            }
                        }
                    }
                    if let Some(ch) = char::from_u32(cp) {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                } else {
                    out.push(b'u');
                }
            }
            other => out.push(other),
        }
        p += 1;
    }
    if p < s.len() && s[p] == b'"' {
        p += 1;
    }
    *pos = p;
    String::from_utf8_lossy(&out).into_owned()
}

fn raw_value(s: &[u8], key: &str) -> Vec<u8> {
    let Some(p) = find_top_key(s, key) else {
        return Vec::new();
    };
    let start = skip_ws(s, p);
    if start >= s.len() || (s[start] != b'{' && s[start] != b'[') {
        return Vec::new();
    }
    let open = s[start];
    let close = if open == b'{' { b'}' } else { b']' };
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, &c) in s.iter().enumerate().skip(start) {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        if c == b'"' {
            in_str = true;
            continue;
        }
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return s[start..=i].to_vec();
            }
        }
    }
    Vec::new()
}

fn raw_elements_range(arr: &[u8], lo: usize, hi: usize) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start: Option<usize> = None;
    let mut in_str = false;
    let mut esc = false;
    for (i, &c) in arr.iter().enumerate().take(hi).skip(lo) {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        if c == b'"' {
            in_str = true;
            continue;
        }
        if c == b'{' || c == b'[' {
            if depth == 1 {
                start = Some(i);
            }
            depth += 1;
        } else if c == b'}' || c == b']' {
            if depth > 0 {
                depth -= 1;
                if depth == 1 {
                    if let Some(st) = start.take() {
                        out.push(&arr[st..=i]);
                    }
                }
            }
        }
    }
    out
}

fn parse_u64_prefix(s: &[u8]) -> u64 {
    let mut i = 0usize;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return 0;
    }
    std::str::from_utf8(&s[..i])
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0)
}

fn parse_u32_prefix(s: &[u8]) -> u32 {
    parse_u64_prefix(s).min(u32::MAX as u64) as u32
}

fn parse_f32_prefix(s: &[u8]) -> f32 {
    let mut i = 0usize;
    if i < s.len() && (s[i] == b'-' || s[i] == b'+') {
        i += 1;
    }
    while i < s.len()
        && (s[i].is_ascii_digit() || matches!(s[i], b'.' | b'e' | b'E' | b'+' | b'-'))
    {
        i += 1;
    }
    if i == 0 {
        return 0.0;
    }
    std::str::from_utf8(&s[..i])
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCallIO {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub ns: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: String,
    pub tool_call_id: String,
    pub tool_calls: Vec<ToolCallIO>,
    pub image_data: String,
    pub images: Vec<String>,
    pub has_image: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub prompt: String,
    pub max_tokens: u32,
    pub has_max_tokens: bool,
    pub n: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub has_repeat_penalty: bool,
    pub repeat_last_n: u32,
    pub dry_delta: f32,
    pub has_dry_delta: bool,
    pub dry_multiplier: f32,
    pub has_dry_multiplier: bool,
    pub raw_prompt: bool,
    pub ignore_eos: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub stop: Vec<String>,
    pub seed: u64,
    pub tools: Vec<String>,
    pub tool_choice: String,
    pub response_format: String,
    pub reasoning_effort: String,
    pub thinking_mode: String,
    pub thinking_token_budget: u32,
    pub has_thinking_token_budget: bool,
    pub suppress_final_think: bool,
    pub has_temperature: bool,
    pub has_top_p: bool,
    pub preencoded_ids: Vec<u32>,
    pub has_preencoded_ids: bool,
}

impl Default for CompletionRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            messages: Vec::new(),
            prompt: String::new(),
            max_tokens: 0,
            has_max_tokens: false,
            n: 1,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            has_repeat_penalty: false,
            repeat_last_n: 0,
            dry_delta: 0.0,
            has_dry_delta: false,
            dry_multiplier: 0.0,
            has_dry_multiplier: false,
            raw_prompt: false,
            ignore_eos: false,
            stream: false,
            include_usage: false,
            stop: Vec::new(),
            seed: 0,
            tools: Vec::new(),
            tool_choice: String::new(),
            response_format: String::new(),
            reasoning_effort: String::new(),
            thinking_mode: String::new(),
            thinking_token_budget: 0,
            has_thinking_token_budget: false,
            suppress_final_think: false,
            has_temperature: false,
            has_top_p: false,
            preencoded_ids: Vec::new(),
            has_preencoded_ids: false,
        }
    }
}

pub fn parse_completion_request(body: &[u8], chat: bool) -> Option<CompletionRequest> {
    let fields = scan_top_level_object(body)?;
    let mut out = CompletionRequest {
        raw_prompt: !chat,
        ..CompletionRequest::default()
    };

    let field_slice = |key: &str| -> Option<&[u8]> {
        find_field(&fields, key).map(|sp| &body[sp.start..])
    };
    let field_obj_str = |key: &str| -> &[u8] {
        let Some(sp) = find_field(&fields, key) else {
            return &[];
        };
        let c = body[sp.start];
        if c != b'{' && c != b'[' {
            return &[];
        }
        &body[sp.start..sp.end]
    };

    if let Some(p) = field_slice("ignore_eos") {
        out.ignore_eos = p.starts_with(b"true");
    }
    if let Some(sp) = find_field(&fields, "model") {
        let mut pos = sp.start;
        out.model = read_json_string(body, &mut pos);
    }
    for k in ["max_tokens", "max_completion_tokens"] {
        if let Some(p) = field_slice(k) {
            out.max_tokens = parse_u32_prefix(p);
            out.has_max_tokens = true;
        }
    }
    if let Some(p) = field_slice("temperature") {
        out.temperature = parse_f32_prefix(p);
        out.has_temperature = true;
    }
    if let Some(p) = field_slice("top_p") {
        out.top_p = parse_f32_prefix(p);
        out.has_top_p = true;
    }
    if let Some(p) = field_slice("top_k") {
        out.top_k = parse_u32_prefix(p);
    }
    if let Some(p) = field_slice("min_p") {
        out.min_p = parse_f32_prefix(p);
    }
    if let Some(p) = field_slice("repeat_penalty") {
        out.repeat_penalty = parse_f32_prefix(p);
        out.has_repeat_penalty = true;
    } else if let Some(p) = field_slice("repetition_penalty") {
        out.repeat_penalty = parse_f32_prefix(p);
        out.has_repeat_penalty = true;
    }
    if let Some(p) = field_slice("repeat_last_n") {
        out.repeat_last_n = parse_u32_prefix(p);
    }
    if let Some(p) = field_slice("dry_delta") {
        out.dry_delta = parse_f32_prefix(p);
        out.has_dry_delta = true;
    }
    if let Some(p) = field_slice("dry_multiplier") {
        out.dry_multiplier = parse_f32_prefix(p);
        out.has_dry_multiplier = true;
    }
    if let Some(p) = field_slice("thinking_token_budget") {
        out.thinking_token_budget = parse_u32_prefix(p);
        out.has_thinking_token_budget = true;
    }
    if let Some(p) = field_slice("seed") {
        out.seed = parse_u64_prefix(p);
    }
    if let Some(p) = field_slice("n") {
        out.n = parse_u32_prefix(p);
    }
    if let Some(p) = field_slice("stream") {
        out.stream = p.starts_with(b"true");
    }

    let stream_options = field_obj_str("stream_options");
    if !stream_options.is_empty() {
        if let Some(p) = find_top_key(stream_options, "include_usage") {
            let q = skip_ws(stream_options, p);
            out.include_usage = stream_options[q..].starts_with(b"true");
        }
    }

    if let Some(sp) = find_field(&fields, "reasoning_effort") {
        let mut pos = sp.start;
        if body[pos] == b'"' {
            out.reasoning_effort = read_json_string(body, &mut pos);
        } else if body[pos].is_ascii_digit() {
            out.reasoning_effort = parse_u32_prefix(&body[pos..]).to_string();
        }
    }
    if let Some(sp) = find_field(&fields, "thinking_mode") {
        let mut pos = sp.start;
        out.thinking_mode = read_json_string(body, &mut pos);
    }

    let ctk = field_obj_str("chat_template_kwargs");
    if !out.has_thinking_token_budget && !ctk.is_empty() {
        if let Some(p) = find_top_key(ctk, "thinking_token_budget") {
            let q = skip_ws(ctk, p);
            if q < ctk.len() && ctk[q].is_ascii_digit() {
                out.thinking_token_budget = parse_u32_prefix(&ctk[q..]);
                out.has_thinking_token_budget = true;
            }
        }
    }
    if out.reasoning_effort.is_empty() && !ctk.is_empty() {
        if let Some(p) = find_top_key(ctk, "reasoning_effort") {
            let mut pos = skip_ws(ctk, p);
            if pos < ctk.len() {
                if ctk[pos] == b'"' {
                    out.reasoning_effort = read_json_string(ctk, &mut pos);
                } else if ctk[pos].is_ascii_digit() {
                    out.reasoning_effort = parse_u32_prefix(&ctk[pos..]).to_string();
                }
            }
        }
    }
    if out.thinking_mode.is_empty() {
        if !ctk.is_empty() {
            for k in ["enable_thinking", "thinking"] {
                if let Some(p) = find_top_key(ctk, k) {
                    let q = skip_ws(ctk, p);
                    if ctk[q..].starts_with(b"false") {
                        out.thinking_mode = "chat".into();
                    } else if ctk[q..].starts_with(b"true") {
                        out.thinking_mode = "thinking".into();
                    }
                }
            }
        }
        if out.thinking_mode.is_empty() {
            for k in ["enable_thinking", "thinking"] {
                if let Some(p) = field_slice(k) {
                    if p.starts_with(b"false") {
                        out.thinking_mode = "chat".into();
                    } else if p.starts_with(b"true") {
                        out.thinking_mode = "thinking".into();
                    }
                }
            }
        }
        if matches!(out.reasoning_effort.as_str(), "none" | "off" | "0") {
            if out.thinking_mode == "thinking" {
                out.suppress_final_think = true;
            } else {
                out.thinking_mode = "chat".into();
            }
        }
    }

    if let Some(sp) = find_field(&fields, "tool_choice") {
        let mut pos = sp.start;
        out.tool_choice = read_json_string(body, &mut pos);
    }
    let rf = field_obj_str("response_format");
    if !rf.is_empty() {
        out.response_format = String::from_utf8_lossy(rf).into_owned();
    }

    if let Some(tsp) = find_field(&fields, "tools") {
        if body[tsp.start] == b'[' {
            for t in raw_elements_range(body, tsp.start, tsp.end) {
                let mut fn_bytes = raw_value(t, "function");
                let outer_ns = raw_value(t, "namespace");
                if fn_bytes.is_empty() {
                    fn_bytes = t.to_vec();
                } else if !outer_ns.is_empty() && raw_value(&fn_bytes, "namespace").is_empty() {
                    if let Some(rbrace) = fn_bytes.iter().rposition(|&b| b == b'}') {
                        let mut merged = Vec::with_capacity(fn_bytes.len() + outer_ns.len() + 16);
                        merged.extend_from_slice(&fn_bytes[..rbrace]);
                        merged.extend_from_slice(b",\"namespace\":");
                        merged.extend_from_slice(&outer_ns);
                        merged.push(b'}');
                        fn_bytes = merged;
                    }
                }
                out.tools
                    .push(String::from_utf8_lossy(&fn_bytes).into_owned());
            }
        }
    }

    if let Some(sp) = find_field(&fields, "stop") {
        let mut q = sp.start;
        if body[q] == b'[' {
            q += 1;
            while q < body.len() && body[q] != b']' {
                q = skip_ws(body, q);
                if q < body.len() && body[q] == b'"' {
                    out.stop.push(read_json_string(body, &mut q));
                } else {
                    q += 1;
                }
                if q < body.len() && body[q] == b',' {
                    q += 1;
                }
            }
        } else if body[q] == b'"' {
            out.stop.push(read_json_string(body, &mut q));
        }
    }

    if chat {
        let mspan = find_field(&fields, "messages")?;
        if body[mspan.start] != b'[' {
            return None;
        }
        for sub in raw_elements_range(body, mspan.start, mspan.end) {
            if sub.is_empty() || sub[0] != b'{' {
                continue;
            }
            let mut m = ChatMessage::default();
            if let Some(mfields) = scan_top_level_object(sub) {
                if let Some(rsp) = find_field(&mfields, "role") {
                    let mut z = rsp.start;
                    m.role = read_json_string(sub, &mut z);
                }
                if m.role == "developer" {
                    m.role = "system".into();
                } else if m.role == "function" {
                    m.role = "tool".into();
                }
                if let Some(csp) = find_field(&mfields, "content") {
                    if sub[csp.start] == b'[' {
                        let mut joined = String::new();
                        for blk in raw_elements_range(sub, csp.start, csp.end) {
                            if let Some(t) = find_top_key(blk, "text") {
                                let mut w = t;
                                let piece = read_json_string(blk, &mut w);
                                if !piece.is_empty() {
                                    if !joined.is_empty() {
                                        joined.push_str("\n\n");
                                    }
                                    joined.push_str(&piece);
                                }
                            }
                            if (m.role == "user" || m.role == "tool")
                                && find_top_key(blk, "image_url").is_some()
                            {
                                let mut img_obj = raw_value(blk, "image_url");
                                if img_obj.is_empty() {
                                    img_obj = blk.to_vec();
                                }
                                if let Some(u) = find_top_key(&img_obj, "url") {
                                    let mut w = u;
                                    let url = read_json_string(&img_obj, &mut w);
                                    if !url.is_empty() {
                                        if m.image_data.is_empty() {
                                            m.image_data = url.clone();
                                        }
                                        m.images.push(url);
                                        m.has_image = true;
                                    }
                                }
                            }
                        }
                        m.content = joined;
                    } else if sub[csp.start] == b'"' {
                        let mut w = csp.start;
                        m.content = read_json_string(sub, &mut w);
                        if m.role == "user" || m.role == "tool" {
                            let mut scan = 0usize;
                            while let Some(rel_sent) = m.content[scan..].find("<｜deepseek_image｜>") {
                                let sent_pos = scan + rel_sent;
                                let Some(rel_b64) = m.content[sent_pos..].find("data:image/") else {
                                    break;
                                };
                                let b64_pos = sent_pos + rel_b64;
                                let rest = &m.content[b64_pos..];
                                let end_rel = rest
                                    .find([' ', '\t', '\r', '\n', ')', ']', '}', '"'])
                                    .unwrap_or(rest.len());
                                let url = rest[..end_rel].to_string();
                                if !url.is_empty() {
                                    if m.image_data.is_empty() {
                                        m.image_data = url.clone();
                                    }
                                    m.images.push(url);
                                    m.has_image = true;
                                }
                                scan = b64_pos + end_rel;
                            }
                        }
                    }
                }
                if let Some(sp) = find_field(&mfields, "reasoning_content") {
                    let mut z = sp.start;
                    m.reasoning_content = read_json_string(sub, &mut z);
                }
                if let Some(sp) = find_field(&mfields, "tool_call_id") {
                    let mut z = sp.start;
                    m.tool_call_id = read_json_string(sub, &mut z);
                }
                if let Some(tcsp) = find_field(&mfields, "tool_calls") {
                    if sub[tcsp.start] == b'[' {
                        for tc in raw_elements_range(sub, tcsp.start, tcsp.end) {
                            let mut c2 = ToolCallIO::default();
                            if let Some(z) = find_top_key(tc, "id") {
                                let mut w = z;
                                c2.id = read_json_string(tc, &mut w);
                            }
                            if let Some(z) = find_top_key(tc, "namespace") {
                                let mut w = z;
                                c2.ns = read_json_string(tc, &mut w);
                            }
                            let fn_val = raw_value(tc, "function");
                            let src = if fn_val.is_empty() { tc } else { &fn_val };
                            if c2.ns.is_empty() {
                                if let Some(z) = find_top_key(src, "namespace") {
                                    let mut w = z;
                                    c2.ns = read_json_string(src, &mut w);
                                }
                            }
                            if let Some(z) = find_top_key(src, "name") {
                                let mut w = z;
                                c2.name = read_json_string(src, &mut w);
                            }
                            if let Some(z) = find_top_key(src, "arguments") {
                                let mut w = z;
                                c2.arguments = read_json_string(src, &mut w);
                            }
                            if let Some(sep) = c2.name.find("::") {
                                if c2.ns.is_empty() {
                                    c2.ns = c2.name[..sep].to_string();
                                }
                                c2.name = c2.name[sep + 2..].to_string();
                            }
                            if !c2.name.is_empty() {
                                m.tool_calls.push(c2);
                            }
                        }
                    }
                }
            }
            if !m.role.is_empty() {
                out.messages.push(m);
            }
        }
        return (!out.messages.is_empty()).then_some(out);
    }

    if let Some(sp) = find_field(&fields, "prompt") {
        let mut q = sp.start;
        out.prompt = read_json_string(body, &mut q);
    }
    (!out.prompt.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_thinking_token_budget_and_dry_fields() {
        let body_top = br#"{
            "model": "m",
            "thinking_token_budget": 1024,
            "dry_multiplier": 0.5,
            "dry_delta": 30.0,
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req = parse_completion_request(body_top, true).unwrap();
        assert!(req.has_thinking_token_budget);
        assert_eq!(req.thinking_token_budget, 1024);
        assert!(req.has_dry_multiplier);
        assert!((req.dry_multiplier - 0.5).abs() < 1e-6);
        assert!(req.has_dry_delta);
        assert!((req.dry_delta - 30.0).abs() < 1e-6);

        let body_ctk = br#"{
            "model": "m",
            "dry_multiplier": 0.0,
            "chat_template_kwargs": {"thinking_token_budget": 512},
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req_ctk = parse_completion_request(body_ctk, true).unwrap();
        assert!(req_ctk.has_thinking_token_budget);
        assert_eq!(req_ctk.thinking_token_budget, 512);
        assert!(req_ctk.has_dry_multiplier);
        assert_eq!(req_ctk.dry_multiplier, 0.0);
        assert!(!req_ctk.has_dry_delta);

        // Top-level thinking_token_budget takes precedence over chat_template_kwargs.
        let body_both = br#"{
            "model": "m",
            "thinking_token_budget": 256,
            "chat_template_kwargs": {"thinking_token_budget": 999},
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req_both = parse_completion_request(body_both, true).unwrap();
        assert!(req_both.has_thinking_token_budget);
        assert_eq!(req_both.thinking_token_budget, 256);

        let body_none = br#"{
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req_none = parse_completion_request(body_none, true).unwrap();
        assert!(!req_none.has_thinking_token_budget);
        assert_eq!(req_none.thinking_token_budget, 0);
        assert!(!req_none.has_dry_multiplier);
        assert_eq!(req_none.dry_multiplier, 0.0);
        assert!(!req_none.has_dry_delta);
    }
}
