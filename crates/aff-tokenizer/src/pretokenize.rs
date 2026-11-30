//! Three-stage DeepSeek-V4/GPT-4 pre-tokenization over raw byte slices.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub off: u32,
    pub len: u32,
}

const ASCII_PUNCT_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let s = b"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\0";
    let mut i = 0;
    while i < s.len() {
        t[s[i] as usize] = 1;
        i += 1;
    }
    t
};

#[inline]
pub(crate) fn utf8_len(c: u8) -> usize {
    if c >= 0xF0 {
        4
    } else if c >= 0xE0 {
        3
    } else if c >= 0xC0 {
        2
    } else {
        1
    }
}

#[inline]
fn utf8_cp(s: &[u8], i: usize, len: usize) -> u32 {
    let c = s[i];
    if len == 1 {
        return c as u32;
    }
    let mut cp = (c & (0xFFu8 >> (len + 1))) as u32;
    let end = (i + len).min(s.len());
    for &b in &s[i + 1..end] {
        cp = (cp << 6) | ((b & 0x3F) as u32);
    }
    cp
}

#[inline]
fn is_digit_cp(c: u32) -> bool {
    (b'0' as u32..=b'9' as u32).contains(&c)
}

#[inline]
fn is_cjk_cp(c: u32) -> bool {
    (0x4E00..=0x9FA5).contains(&c)
        || (0x3040..=0x309F).contains(&c)
        || (0x30A0..=0x30FF).contains(&c)
}

#[inline]
fn is_space_cp(c: u32) -> bool {
    matches!(c, 0x20 | 0x09 | 0x0D | 0x0A | 0x0B | 0x0C | 0xA0)
}

#[inline]
fn is_nl_cp(c: u32) -> bool {
    c == b'\r' as u32 || c == b'\n' as u32
}

#[inline]
fn is_letter_cp(c: u32) -> bool {
    if c < 0x80 {
        (b'A' as u32..=b'Z' as u32).contains(&c) || (b'a' as u32..=b'z' as u32).contains(&c)
    } else {
        !is_space_cp(c)
    }
}

#[inline]
fn is_punct_cp(c: u32) -> bool {
    c < 0x80 && !is_space_cp(c) && !is_digit_cp(c) && !is_letter_cp(c)
}

#[inline]
fn is_ascii_punct_class(c: u8) -> bool {
    ASCII_PUNCT_LUT[c as usize] != 0
}

#[derive(Default)]
pub struct PretokenizeScratch {
    pub stage1: Vec<Span>,
    pub stage2: Vec<Span>,
    pub spans: Vec<Span>,
}

/// DeepSeek-V4 three-stage pre-tokenizer producing byte spans identical to C++ `Tokenizer::pretokenize_spans`.
pub fn pretokenize_spans(text: &[u8], scratch: &mut PretokenizeScratch) {
    scratch.spans.clear();
    scratch.stage1.clear();
    scratch.stage2.clear();
    if text.is_empty() {
        return;
    }

    // Stage 1: isolate digit runs in groups of <= 3.
    let mut i = 0usize;
    while i < text.len() {
        if text[i].is_ascii_digit() {
            let mut j = i;
            while j < text.len() && text[j].is_ascii_digit() {
                j += 1;
            }
            let mut k = i;
            while k < j {
                scratch.stage1.push(Span {
                    off: k as u32,
                    len: (j - k).min(3) as u32,
                });
                k += 3;
            }
            i = j;
        } else {
            let mut j = i;
            while j < text.len() && !text[j].is_ascii_digit() {
                j += 1;
            }
            scratch.stage1.push(Span {
                off: i as u32,
                len: (j - i) as u32,
            });
            i = j;
        }
    }

    // Stage 2: isolate CJK/Hiragana/Katakana runs.
    for &sp in &scratch.stage1 {
        let seg = &text[sp.off as usize..(sp.off + sp.len) as usize];
        let mut idx = 0usize;
        while idx < seg.len() {
            let len = utf8_len(seg[idx]);
            let cjk = is_cjk_cp(utf8_cp(seg, idx, len));
            let mut j = idx;
            while j < seg.len() {
                let l2 = utf8_len(seg[j]);
                if is_cjk_cp(utf8_cp(seg, j, l2)) != cjk {
                    break;
                }
                j += l2;
            }
            let j_end = j.min(seg.len());
            scratch.stage2.push(Span {
                off: sp.off + idx as u32,
                len: (j_end - idx) as u32,
            });
            idx = j;
        }
    }

    // Stage 3: GPT-4-style Isolated Split pattern.
    for &sp in &scratch.stage2 {
        let seg = &text[sp.off as usize..(sp.off + sp.len) as usize];
        let mut idx = 0usize;
        let mut pending = 0usize;
        let flush_pending = |out: &mut Vec<Span>, pend: usize, upto: usize| {
            if upto > pend {
                out.push(Span {
                    off: sp.off + pend as u32,
                    len: (upto - pend) as u32,
                });
            }
        };

        while idx < seg.len() {
            let start = idx;
            let len = utf8_len(seg[idx]);
            let c = utf8_cp(seg, idx, len);

            // A: explicit ASCII punctuation followed by ASCII letters ("'s", "(x").
            if len == 1
                && is_ascii_punct_class(seg[idx])
                && idx + 1 < seg.len()
                && seg[idx + 1].is_ascii_alphabetic()
            {
                let mut j = idx + 1;
                while j < seg.len() && seg[j].is_ascii_alphabetic() {
                    j += 1;
                }
                flush_pending(&mut scratch.spans, pending, idx);
                scratch.spans.push(Span {
                    off: sp.off + idx as u32,
                    len: (j - idx) as u32,
                });
                idx = j;
                pending = j;
                continue;
            }

            // B: optional single non-letter, non-punct, non-newline lead + letters.
            {
                let mut j = idx;
                if !is_nl_cp(c) && !is_letter_cp(c) && !is_punct_cp(c) {
                    j += len;
                }
                let mut k = j;
                while k < seg.len() {
                    let l2 = utf8_len(seg[k]);
                    if !is_letter_cp(utf8_cp(seg, k, l2)) {
                        break;
                    }
                    k += l2;
                }
                if k > j {
                    let k_end = k.min(seg.len());
                    flush_pending(&mut scratch.spans, pending, idx);
                    scratch.spans.push(Span {
                        off: sp.off + idx as u32,
                        len: (k_end - idx) as u32,
                    });
                    idx = k;
                    pending = k;
                    continue;
                }
            }

            // C: optional leading space + punct run + trailing newlines.
            {
                let mut j = idx;
                if c == b' ' as u32 {
                    j += 1;
                }
                let mut k = j;
                while k < seg.len() && is_punct_cp(seg[k] as u32) {
                    k += 1;
                }
                if k > j {
                    while k < seg.len() && is_nl_cp(seg[k] as u32) {
                        k += 1;
                    }
                    flush_pending(&mut scratch.spans, pending, idx);
                    scratch.spans.push(Span {
                        off: sp.off + idx as u32,
                        len: (k - idx) as u32,
                    });
                    idx = k;
                    pending = k;
                    continue;
                }
            }

            // D: horizontal whitespace ending in newlines.
            {
                let mut j = idx;
                while j < seg.len() && is_space_cp(seg[j] as u32) && !is_nl_cp(seg[j] as u32) {
                    j += 1;
                }
                let mut k = j;
                while k < seg.len() && is_nl_cp(seg[k] as u32) {
                    k += 1;
                }
                if k > j {
                    flush_pending(&mut scratch.spans, pending, idx);
                    scratch.spans.push(Span {
                        off: sp.off + idx as u32,
                        len: (k - idx) as u32,
                    });
                    idx = k;
                    pending = k;
                    continue;
                }
            }

            // E/F: whitespace run leaving trailing space for next word when more text follows.
            {
                let mut j = idx;
                while j < seg.len() && is_space_cp(seg[j] as u32) {
                    j += 1;
                }
                if j > idx {
                    if j < seg.len() && j - idx > 1 {
                        j -= 1;
                    }
                    flush_pending(&mut scratch.spans, pending, idx);
                    scratch.spans.push(Span {
                        off: sp.off + idx as u32,
                        len: (j - idx) as u32,
                    });
                    idx = j;
                    pending = j;
                    continue;
                }
            }

            idx = start + len;
        }

        flush_pending(&mut scratch.spans, pending, seg.len());
    }
}

/// Returns `true` iff splitting `text` at byte `pos` preserves `pretokenize_spans` exactly.
#[inline]
fn is_safe_pretok_split(text: &[u8], pos: usize) -> bool {
    if pos == 0 || pos >= text.len() {
        return false;
    }
    let prev = text[pos - 1];
    let cur = text[pos];
    // After '\n' followed by non-newline: Stage 3 always flushes/ends a span at `pos`.
    if prev == b'\n' && cur != b'\n' && cur != b'\r' {
        return true;
    }
    // Between ASCII letter and `' '` + ASCII letter: word span ends at `pos`, next `" word"` starts at `pos`.
    if prev.is_ascii_alphabetic()
        && cur == b' '
        && pos + 1 < text.len()
        && text[pos + 1].is_ascii_alphabetic()
    {
        return true;
    }
    false
}

/// Partition `text` into sub-slices of roughly `target_chunk` bytes at exact pretokenizer boundaries.
pub fn split_safe_chunks(text: &[u8], target_chunk: usize) -> Vec<&[u8]> {
    if text.len() <= target_chunk {
        return vec![text];
    }
    let mut chunks = Vec::with_capacity(text.len() / target_chunk + 1);
    let mut start = 0usize;
    while start + target_chunk < text.len() {
        let mut cut = None;
        let search_from = start + target_chunk;

        // Scan forward up to 512 bytes using memchr for '\n' or ' ', falling back to backward scan.
        let fwd_end = (search_from + 512).min(text.len());
        let mut scan = search_from;
        while scan < fwd_end {
            let rel = memchr::memchr2(b'\n', b' ', &text[scan..fwd_end]);
            let Some(off) = rel else {
                break;
            };
            let hit = scan + off;
            let cand = if text[hit] == b'\n' { hit + 1 } else { hit };
            if cand > start && is_safe_pretok_split(text, cand) {
                cut = Some(cand);
                break;
            }
            scan = hit + 1;
        }

        if cut.is_none() {
            let bwd_start = (start + target_chunk / 2).max(start + 1);
            for pos in (bwd_start..search_from).rev() {
                if is_safe_pretok_split(text, pos) {
                    cut = Some(pos);
                    break;
                }
            }
        }

        match cut {
            Some(pos) => {
                chunks.push(&text[start..pos]);
                start = pos;
            }
            None => break,
        }
    }
    if start < text.len() {
        chunks.push(&text[start..]);
    }
    chunks
}
