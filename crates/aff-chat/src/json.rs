//! Zero-copy-friendly JSON token helpers preserving Python `json.dumps(ensure_ascii=False)` formatting.

use memchr::memchr2;
use std::borrow::Cow;

#[inline]
pub fn skip_ws(s: &[u8], mut pos: usize) -> usize {
    while pos < s.len() && matches!(s[pos], b' ' | b'\t' | b'\n' | b'\r') {
        pos += 1;
    }
    pos
}

/// Reformat caller JSON text with Python's `", "` and `": "` separators while preserving key order,
/// string escapes, and literal number spellings.
pub fn json_compact(s: &str) -> Cow<'_, str> {
    let bytes = s.as_bytes();
    if memchr::memchr(b' ', bytes).is_none()
        && memchr::memchr(b'\t', bytes).is_none()
        && memchr::memchr(b'\n', bytes).is_none()
        && memchr::memchr(b'\r', bytes).is_none()
        && memchr2(b',', b':', bytes).is_none()
    {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut in_str = false;
    let mut esc = false;
    for &b in bytes {
        if in_str {
            out.push(b as char);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b' ' | b'\t' | b'\n' | b'\r' => {}
            b'"' => {
                in_str = true;
                out.push('"');
            }
            b',' => out.push_str(", "),
            b':' => out.push_str(": "),
            _ => out.push(b as char),
        }
    }
    // Safety: input was valid UTF-8 and we only inserted/dropped ASCII bytes outside strings
    // while copying multi-byte UTF-8 sequences verbatim inside strings.
    Cow::Owned(out)
}

#[inline]
pub fn json_is_string(v: &str) -> bool {
    let b = v.as_bytes();
    let i = skip_ws(b, 0);
    i < b.len() && b[i] == b'"'
}

fn push_utf8_cp(out: &mut String, cp: u32) {
    if let Some(ch) = char::from_u32(cp) {
        out.push(ch);
    } else if cp < 0x800 {
        out.push((0xC0 | (cp >> 6)) as u8 as char);
        out.push((0x80 | (cp & 0x3F)) as u8 as char);
    } else if cp < 0x10000 {
        out.push((0xE0 | (cp >> 12)) as u8 as char);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8 as char);
        out.push((0x80 | (cp & 0x3F)) as u8 as char);
    }
}

/// Unquote a JSON string literal, borrowing when there are no escape sequences.
pub fn json_unquote(v: &str) -> Cow<'_, str> {
    let b = v.as_bytes();
    let Some(q0) = memchr::memchr(b'"', b) else {
        return Cow::Borrowed(v);
    };
    let start = q0 + 1;
    if let Some(hit) = memchr2(b'"', b'\\', &b[start..]) {
        if b[start + hit] == b'"' {
            return Cow::Borrowed(&v[start..start + hit]);
        }
    } else {
        return Cow::Borrowed(&v[start..]);
    }

    let mut out = String::with_capacity(v.len() - start);
    let mut i = start;
    while i < b.len() {
        if b[i] == b'"' {
            break;
        }
        if b[i] != b'\\' {
            let next = memchr2(b'"', b'\\', &b[i..])
                .map(|off| i + off)
                .unwrap_or(b.len());
            out.push_str(&v[i..next]);
            i = next;
            continue;
        }
        i += 1;
        if i >= b.len() {
            break;
        }
        match b[i] {
            b'n' => out.push('\n'),
            b't' => out.push('\t'),
            b'r' => out.push('\r'),
            b'b' => out.push('\x08'),
            b'f' => out.push('\x0c'),
            b'u' => {
                if i + 4 >= b.len() {
                    return Cow::Owned(out);
                }
                let mut cp = u32::from_str_radix(&v[i + 1..i + 5], 16).unwrap_or(0);
                i += 4;
                if (0xD800..=0xDBFF).contains(&cp)
                    && i + 6 < b.len()
                    && b[i + 1] == b'\\'
                    && b[i + 2] == b'u'
                {
                    let lo = u32::from_str_radix(&v[i + 3..i + 7], 16).unwrap_or(0);
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    i += 6;
                }
                push_utf8_cp(&mut out, cp);
            }
            other => out.push(other as char),
        }
        i += 1;
    }
    Cow::Owned(out)
}

/// Format `s` as a JSON string literal matching `json.dumps(ensure_ascii=False)`.
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Split a JSON object's top-level members into `(key, raw_value_slice)` in insertion order.
pub fn json_members(obj: &str) -> Vec<(Cow<'_, str>, &str)> {
    let mut out = Vec::new();
    let b = obj.as_bytes();
    let Some(open) = memchr::memchr(b'{', b) else {
        return out;
    };
    let mut i = open + 1;
    while i < b.len() {
        i = skip_ws(b, i);
        if i < b.len() && b[i] == b'}' {
            break;
        }
        if i >= b.len() || b[i] != b'"' {
            break;
        }
        let ks = i;
        let mut esc = false;
        i += 1;
        while i < b.len() {
            if esc {
                esc = false;
            } else if b[i] == b'\\' {
                esc = true;
            } else if b[i] == b'"' {
                break;
            }
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        i += 1;
        let key = json_unquote(&obj[ks..i]);
        i = skip_ws(b, i);
        if i >= b.len() || b[i] != b':' {
            break;
        }
        i += 1;
        i = skip_ws(b, i);

        let vs = i;
        let mut depth = 0i32;
        let mut in_str = false;
        esc = false;
        while i < b.len() {
            let ch = b[i];
            if in_str {
                if esc {
                    esc = false;
                } else if ch == b'\\' {
                    esc = true;
                } else if ch == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            match ch {
                b'"' => in_str = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                b',' if depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        let mut ve = i;
        while ve > vs && matches!(b[ve - 1], b' ' | b'\t' | b'\n' | b'\r') {
            ve -= 1;
        }
        out.push((key, &obj[vs..ve]));
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    out
}

pub fn is_valid_json_non_string(raw: &str) -> bool {
    let b = raw.as_bytes();
    let p = skip_ws(b, 0);
    if p >= b.len() {
        return false;
    }
    if b[p..].starts_with(b"true") {
        return skip_ws(b, p + 4) == b.len();
    }
    if b[p..].starts_with(b"false") {
        return skip_ws(b, p + 5) == b.len();
    }
    if b[p..].starts_with(b"null") {
        return skip_ws(b, p + 4) == b.len();
    }
    if b[p] == b'-' || b[p].is_ascii_digit() {
        let mut q = p;
        if b[q] == b'-' {
            q += 1;
        }
        let d0 = q;
        while q < b.len() && b[q].is_ascii_digit() {
            q += 1;
        }
        let mut has_digits = q > d0;
        if q < b.len() && b[q] == b'.' {
            q += 1;
            let f0 = q;
            while q < b.len() && b[q].is_ascii_digit() {
                q += 1;
            }
            has_digits |= q > f0;
        }
        if !has_digits {
            return false;
        }
        if q < b.len() && matches!(b[q], b'e' | b'E') {
            let save = q;
            q += 1;
            if q < b.len() && matches!(b[q], b'+' | b'-') {
                q += 1;
            }
            let e0 = q;
            while q < b.len() && b[q].is_ascii_digit() {
                q += 1;
            }
            if q == e0 {
                q = save;
            }
        }
        return skip_ws(b, q) == b.len();
    }
    if b[p] == b'[' || b[p] == b'{' {
        let mut stack = Vec::with_capacity(8);
        let mut in_str = false;
        let mut esc = false;
        for (idx, &c) in b.iter().enumerate().skip(p) {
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
            match c {
                b'"' => in_str = true,
                b'[' | b'{' => stack.push(c),
                b']' => {
                    if stack.pop() != Some(b'[') {
                        return false;
                    }
                    if stack.is_empty() {
                        return skip_ws(b, idx + 1) == b.len();
                    }
                }
                b'}' => {
                    if stack.pop() != Some(b'{') {
                        return false;
                    }
                    if stack.is_empty() {
                        return skip_ws(b, idx + 1) == b.len();
                    }
                }
                _ => {}
            }
        }
        return stack.is_empty() && !in_str;
    }
    false
}
