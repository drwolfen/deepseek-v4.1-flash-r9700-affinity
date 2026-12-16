//! Byte-level BPE tokenizer with Aho-Corasick added-token splitting, Rayon-parallel
//! load & chunked encode, and lock-free thread-local BPE piece caching.

pub mod bpe;
pub mod pretokenize;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, AhoCorasickKind, MatchKind};
use parking_lot::Mutex;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

use crate::bpe::{encode_piece_cached, hash_pair, FastBpeTable, MergeSlot, NO_TOK_ID};
use crate::pretokenize::{pretokenize_spans, split_safe_chunks, PretokenizeScratch};

const LCP_CACHE_MAX: usize = 8;
const PARALLEL_ENCODE_THRESHOLD: usize = 4096;
const PARALLEL_CHUNK_TARGET: usize = 2048;

static NEXT_TOK_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Invalid(String),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Str(String),
    Pair([String; 2]),
}

#[derive(Deserialize)]
struct ModelSection {
    vocab: Option<HashMap<String, u32>>,
    merges: Option<Vec<MergeEntry>>,
}

#[derive(Deserialize)]
struct AddedTokenEntry {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct TokenizerJson {
    model: Option<ModelSection>,
    vocab: Option<HashMap<String, u32>>,
    merges: Option<Vec<MergeEntry>>,
    #[serde(default)]
    added_tokens: Vec<AddedTokenEntry>,
}

#[derive(Clone)]
struct LcpEntry {
    add_bos: bool,
    text: Vec<u8>,
    ids: Vec<u32>,
    boundaries: Vec<(usize, usize)>,
    last_use: u64,
}

#[derive(Default)]
struct LcpCache {
    entries: Vec<LcpEntry>,
    tick: u64,
}

pub struct Tokenizer {
    instance_id: u64,
    tok_to_id: HashMap<String, u32>,
    id_to_tok: Vec<String>,
    id_to_decoded: Vec<Vec<u8>>,
    merge_rank: HashMap<String, u32>,
    added: Vec<(Vec<u8>, u32)>,
    added_ac: Option<AhoCorasick>,
    max_added_len: usize,
    bos: i32,
    eos: i32,
    byte_to_unicode: [String; 256],
    fast_bpe: FastBpeTable,
    lcp_cache: Mutex<LcpCache>,
}

fn build_byte_maps() -> ([String; 256], HashMap<String, u8>) {
    let mut cps = [-1i32; 256];
    let mut n = 0i32;
    for b in 0..256 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if printable {
            cps[b] = b as i32;
        }
    }
    for b in 0..256 {
        if cps[b] < 0 {
            cps[b] = 256 + n;
            n += 1;
        }
    }
    let byte_to_unicode: [String; 256] = std::array::from_fn(|b| {
        let ch = char::from_u32(cps[b] as u32).unwrap_or('\u{FFFD}');
        ch.to_string()
    });
    let mut unicode_to_byte = HashMap::with_capacity(256);
    for (b, s) in byte_to_unicode.iter().enumerate() {
        unicode_to_byte.insert(s.clone(), b as u8);
    }
    (byte_to_unicode, unicode_to_byte)
}

fn decode_gpt2_token(t: &str, unicode_to_byte: &HashMap<String, u8>) -> Vec<u8> {
    let bytes = t.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        let mut len = if c >= 0xE0 {
            3
        } else if c >= 0xC0 {
            2
        } else {
            1
        };
        if i + len > bytes.len() {
            len = bytes.len() - i;
        }
        if let Ok(sub) = std::str::from_utf8(&bytes[i..i + len]) {
            if let Some(&b) = unicode_to_byte.get(sub) {
                out.push(b);
                i += len;
                continue;
            }
        }
        out.extend_from_slice(&bytes[i..i + len]);
        i += len;
    }
    out
}

fn split_merge_pair<'a>(
    pair_str: &'a str,
    tok_to_id: &HashMap<String, u32>,
) -> Option<(&'a str, &'a str)> {
    let sp = pair_str.find(' ')?;
    if sp == 0 || sp + 1 >= pair_str.len() {
        return None;
    }
    if pair_str[sp + 1..].find(' ').is_some() {
        let bytes = pair_str.as_bytes();
        for pos in sp..bytes.len() {
            if bytes[pos] != b' ' || pos == 0 || pos + 1 >= bytes.len() {
                continue;
            }
            let l = &pair_str[..pos];
            let r = &pair_str[pos + 1..];
            if tok_to_id.contains_key(l) && tok_to_id.contains_key(r) {
                return Some((l, r));
            }
        }
        return None;
    }
    Some((&pair_str[..sp], &pair_str[sp + 1..]))
}

fn build_fast_bpe_parallel(
    id_to_tok_len: usize,
    tok_to_id: &HashMap<String, u32>,
    byte_to_unicode: &[String; 256],
    merge_pairs: &[String],
) -> FastBpeTable {
    let mut tbl = FastBpeTable {
        synth_base: id_to_tok_len as u32,
        ..FastBpeTable::default()
    };
    if id_to_tok_len >= (NO_TOK_ID as usize).saturating_sub(1_000_000) {
        return tbl;
    }

    for b in 0..256 {
        let Some(&id) = tok_to_id.get(&byte_to_unicode[b]) else {
            return tbl;
        };
        if id >= tbl.synth_base {
            return tbl;
        }
        tbl.byte_to_id[b] = id;
    }

    if merge_pairs.is_empty() {
        tbl.ready = true;
        return tbl;
    }

    enum ResolvedMerge {
        Direct { lid: u32, rid: u32, rank: u32, mid: u32 },
        NeedsSynth { rank: u32, idx: usize },
        Invalid,
    }

    let resolved: Vec<ResolvedMerge> = merge_pairs
        .par_iter()
        .enumerate()
        .map(|(rank, pair_str)| {
            let Some((l, r)) = split_merge_pair(pair_str, tok_to_id) else {
                return ResolvedMerge::Invalid;
            };
            if let (Some(&lid), Some(&rid)) = (tok_to_id.get(l), tok_to_id.get(r)) {
                let mut merged = String::with_capacity(l.len() + r.len());
                merged.push_str(l);
                merged.push_str(r);
                if let Some(&mid) = tok_to_id.get(&merged) {
                    return ResolvedMerge::Direct {
                        lid,
                        rid,
                        rank: rank as u32,
                        mid,
                    };
                }
            }
            ResolvedMerge::NeedsSynth {
                rank: rank as u32,
                idx: rank,
            }
        })
        .collect();

    let mut cap = 16usize;
    while cap < merge_pairs.len() * 2 {
        cap <<= 1;
    }
    let mut merge_table = vec![MergeSlot::default(); cap];
    let merge_mask = (cap - 1) as u32;

    let mut insert_slot = |lid: u32, rid: u32, rank: u32, mid: u32| {
        let key = ((lid as u64) << 32) | (rid as u64);
        let mut idx = hash_pair(key) & merge_mask;
        while merge_table[idx as usize].key != u64::MAX && merge_table[idx as usize].key != key {
            idx = (idx + 1) & merge_mask;
        }
        merge_table[idx as usize] = MergeSlot { key, rank, merged: mid };
    };

    let mut synth_map: HashMap<String, u32> = HashMap::new();
    let mut next_synth = tbl.synth_base;
    let mut resolve_sym = |s: &str| -> u32 {
        if let Some(&id) = tok_to_id.get(s) {
            return id;
        }
        if let Some(&sid) = synth_map.get(s) {
            return sid;
        }
        if next_synth >= NO_TOK_ID - 1 {
            return NO_TOK_ID;
        }
        let sid = next_synth;
        next_synth += 1;
        synth_map.insert(s.to_owned(), sid);
        sid
    };

    for item in resolved {
        match item {
            ResolvedMerge::Invalid => return tbl,
            ResolvedMerge::Direct {
                lid,
                rid,
                rank,
                mid,
            } => insert_slot(lid, rid, rank, mid),
            ResolvedMerge::NeedsSynth { rank, idx } => {
                let pair_str = &merge_pairs[idx];
                let Some((l, r)) = split_merge_pair(pair_str, tok_to_id) else {
                    return tbl;
                };
                let lid = resolve_sym(l);
                let rid = resolve_sym(r);
                let mut merged = String::with_capacity(l.len() + r.len());
                merged.push_str(l);
                merged.push_str(r);
                let mid = resolve_sym(&merged);
                if lid == NO_TOK_ID || rid == NO_TOK_ID || mid == NO_TOK_ID {
                    return tbl;
                }
                insert_slot(lid, rid, rank, mid);
            }
        }
    }

    tbl.merge_table = merge_table;
    tbl.merge_mask = merge_mask;
    tbl.ready = true;
    tbl
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        if a[i..i + 8] != b[i..i + 8] {
            break;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline]
fn use_fast_bpe_env() -> bool {
    match std::env::var_os("AFF_FAST_BPE") {
        Some(v) => v != "0" && !v.is_empty(),
        None => true,
    }
}

enum RawSegment<'a> {
    Plain(&'a [u8]),
    Added { end_in_text: usize, id: u32 },
}

impl Tokenizer {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let json = fs::read_to_string(path)?;
        Self::load_str(&json)
    }

    pub fn load_str(json: &str) -> Result<Self, TokenizerError> {
        let parsed: TokenizerJson = serde_json::from_str(json)?;
        let (vocab_map, merges_raw) = match parsed.model {
            Some(m) => (
                m.vocab.or(parsed.vocab).ok_or_else(|| {
                    TokenizerError::Invalid("no vocab in tokenizer.json".into())
                })?,
                m.merges.or(parsed.merges).unwrap_or_default(),
            ),
            None => (
                parsed.vocab.ok_or_else(|| {
                    TokenizerError::Invalid("no vocab in tokenizer.json".into())
                })?,
                parsed.merges.unwrap_or_default(),
            ),
        };

        let (byte_to_unicode, unicode_to_byte) = build_byte_maps();

        let mut max_id = vocab_map.values().copied().max().unwrap_or(0) as usize;
        for at in &parsed.added_tokens {
            max_id = max_id.max(at.id as usize);
        }
        let mut id_to_tok = vec![String::new(); max_id + 1];
        let mut tok_to_id = HashMap::with_capacity(vocab_map.len());
        for (tok, id) in vocab_map {
            id_to_tok[id as usize] = tok.clone();
            tok_to_id.insert(tok, id);
        }

        let mut special = vec![false; id_to_tok.len()];
        let mut raw_added: Vec<(Vec<u8>, u32)> = Vec::with_capacity(parsed.added_tokens.len());
        for at in parsed.added_tokens {
            let idx = at.id as usize;
            if idx >= id_to_tok.len() {
                id_to_tok.resize(idx + 1, String::new());
                special.resize(idx + 1, false);
            }
            id_to_tok[idx] = at.content.clone();
            special[idx] = true;
            if !at.content.is_empty() {
                raw_added.push((at.content.into_bytes(), at.id));
            }
        }

        // Longest first so `<｜end▁of▁sentence｜>` wins over any prefix.
        raw_added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        // Deduplicate identical byte patterns keeping the first entry.
        let mut added: Vec<(Vec<u8>, u32)> = Vec::with_capacity(raw_added.len());
        let mut seen_patterns = std::collections::HashSet::with_capacity(raw_added.len());
        let mut max_added_len = 0usize;
        for (pat, id) in raw_added {
            max_added_len = max_added_len.max(pat.len());
            if seen_patterns.insert(pat.clone()) {
                added.push((pat, id));
            }
        }

        let added_ac = if added.is_empty() {
            None
        } else {
            let ac = AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .kind(Some(AhoCorasickKind::DFA))
                .prefilter(false)
                .build(added.iter().map(|(p, _)| p.as_slice()))
                .map_err(|e| TokenizerError::Invalid(format!("aho-corasick build: {e}")))?;
            Some(ac)
        };

        let merge_pairs: Vec<String> = merges_raw
            .into_iter()
            .map(|m| match m {
                MergeEntry::Str(s) => s,
                MergeEntry::Pair([a, b]) => format!("{a} {b}"),
            })
            .collect();

        let mut merge_rank = HashMap::with_capacity(merge_pairs.len());
        for (rank, p) in merge_pairs.iter().enumerate() {
            merge_rank.insert(p.clone(), rank as u32);
        }

        // Rayon-parallel O(1) decode table and fast BPE merge-table initialization.
        let (id_to_decoded, fast_bpe) = rayon::join(
            || {
                id_to_tok
                    .par_iter()
                    .enumerate()
                    .map(|(id, t)| {
                        if t.is_empty() {
                            Vec::new()
                        } else if special[id] {
                            t.as_bytes().to_vec()
                        } else {
                            decode_gpt2_token(t, &unicode_to_byte)
                        }
                    })
                    .collect::<Vec<Vec<u8>>>()
            },
            || build_fast_bpe_parallel(id_to_tok.len(), &tok_to_id, &byte_to_unicode, &merge_pairs),
        );

        let find_named = |names: &[&str]| -> i32 {
            for &name in names {
                let nb = name.as_bytes();
                for (pat, id) in &added {
                    if pat.as_slice() == nb {
                        return *id as i32;
                    }
                }
                if let Some(&id) = tok_to_id.get(name) {
                    return id as i32;
                }
            }
            -1
        };

        let bos = find_named(&["<｜begin▁of▁sentence｜>", "<s>", "<|begin_of_text|>"]);
        let eos = find_named(&[
            "<｜end▁of▁sentence｜>",
            "</s>",
            "<|end_of_text|>",
            "<|eot_id|>",
        ]);

        if id_to_tok.is_empty() {
            return Err(TokenizerError::Invalid("empty vocabulary".into()));
        }

        Ok(Self {
            instance_id: NEXT_TOK_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            tok_to_id,
            id_to_tok,
            id_to_decoded,
            merge_rank,
            added,
            added_ac,
            max_added_len,
            bos,
            eos,
            byte_to_unicode,
            fast_bpe,
            lcp_cache: Mutex::new(LcpCache::default()),
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> u32 {
        self.id_to_tok.len() as u32
    }

    #[inline]
    pub fn bos(&self) -> i32 {
        self.bos
    }

    #[inline]
    pub fn eos(&self) -> i32 {
        self.eos
    }

    #[inline]
    pub fn decode_one(&self, id: u32) -> &[u8] {
        self.id_to_decoded
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            out.extend_from_slice(self.decode_one(id));
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    pub fn pretokenize<'a>(&self, text: &'a [u8]) -> Vec<&'a [u8]> {
        let mut scratch = PretokenizeScratch::default();
        pretokenize_spans(text, &mut scratch);
        scratch
            .spans
            .into_iter()
            .map(|sp| &text[sp.off as usize..(sp.off + sp.len) as usize])
            .collect()
    }

    fn encode_plain_sequential(
        &self,
        chunk: &[u8],
        use_fast_bpe: bool,
        scratch: &mut PretokenizeScratch,
        out: &mut Vec<u32>,
    ) {
        if chunk.is_empty() {
            return;
        }
        pretokenize_spans(chunk, scratch);
        for &sp in &scratch.spans {
            let piece = &chunk[sp.off as usize..(sp.off + sp.len) as usize];
            encode_piece_cached(
                self.instance_id,
                use_fast_bpe,
                &self.fast_bpe,
                &self.byte_to_unicode,
                &self.merge_rank,
                &self.tok_to_id,
                piece,
                out,
            );
        }
    }

    fn encode_plain_parallel(&self, chunk: &[u8], use_fast_bpe: bool) -> Vec<u32> {
        if chunk.len() < PARALLEL_CHUNK_TARGET {
            let mut scratch = PretokenizeScratch::default();
            let mut out = Vec::with_capacity(chunk.len() / 3 + 8);
            self.encode_plain_sequential(chunk, use_fast_bpe, &mut scratch, &mut out);
            return out;
        }
        let sub_chunks = split_safe_chunks(chunk, PARALLEL_CHUNK_TARGET);
        if sub_chunks.len() > 1 {
            let parts: Vec<Vec<u32>> = sub_chunks
                .into_par_iter()
                .map(|sub| {
                    let mut scratch = PretokenizeScratch::default();
                    let mut out = Vec::with_capacity(sub.len() / 3 + 8);
                    self.encode_plain_sequential(sub, use_fast_bpe, &mut scratch, &mut out);
                    out
                })
                .collect();
            let total: usize = parts.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total);
            for p in parts {
                merged.extend_from_slice(&p);
            }
            return merged;
        }

        // Single unbreakable chunk (e.g. long digit/punct run without spaces/newlines):
        // pretokenize once, then BPE-encode spans in parallel with Rayon.
        let mut scratch = PretokenizeScratch::default();
        pretokenize_spans(chunk, &mut scratch);
        if scratch.spans.len() < 256 {
            let mut out = Vec::with_capacity(scratch.spans.len() * 2);
            for &sp in &scratch.spans {
                let piece = &chunk[sp.off as usize..(sp.off + sp.len) as usize];
                encode_piece_cached(
                    self.instance_id,
                    use_fast_bpe,
                    &self.fast_bpe,
                    &self.byte_to_unicode,
                    &self.merge_rank,
                    &self.tok_to_id,
                    piece,
                    &mut out,
                );
            }
            return out;
        }

        let parts: Vec<Vec<u32>> = scratch
            .spans
            .par_chunks(64)
            .map(|span_grp| {
                let mut out = Vec::with_capacity(span_grp.len() * 2);
                for &sp in span_grp {
                    let piece = &chunk[sp.off as usize..(sp.off + sp.len) as usize];
                    encode_piece_cached(
                        self.instance_id,
                        use_fast_bpe,
                        &self.fast_bpe,
                        &self.byte_to_unicode,
                        &self.merge_rank,
                        &self.tok_to_id,
                        piece,
                        &mut out,
                    );
                }
                out
            })
            .collect();
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total);
        for p in parts {
            merged.extend_from_slice(&p);
        }
        merged
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.encode_bytes(text.as_bytes(), add_bos)
    }

    /// Encodes `text` literally through BPE without matching added/special tokens or emitting BOS.
    pub fn encode_literal(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        let use_fast_bpe = use_fast_bpe_env() && self.fast_bpe.ready;
        if bytes.len() >= PARALLEL_ENCODE_THRESHOLD {
            self.encode_plain_parallel(bytes, use_fast_bpe)
        } else {
            let mut scratch = PretokenizeScratch::default();
            let mut out = Vec::with_capacity(bytes.len() / 3 + 8);
            self.encode_plain_sequential(bytes, use_fast_bpe, &mut scratch, &mut out);
            out
        }
    }

    pub fn encode_bytes(&self, text: &[u8], add_bos: bool) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        let mut boundaries: Vec<(usize, usize)> = Vec::new();
        let mut resume_byte = 0usize;
        let mut matched_lcp_idx = usize::MAX;

        if text.len() >= 64 {
            let mut cache = self.lcp_cache.lock();
            let mut best_tok = 0usize;
            let mut best_bcount = 0usize;
            let mut best_idx = usize::MAX;
            for idx in 0..cache.entries.len() {
                let e = &cache.entries[idx];
                if e.add_bos != add_bos {
                    continue;
                }
                if e.text == text {
                    let ids = e.ids.clone();
                    cache.tick += 1;
                    let t = cache.tick;
                    cache.entries[idx].last_use = t;
                    return ids;
                }
                if e.text.len() < 64 || e.text[..64] != text[..64] {
                    continue;
                }
                let lcp = common_prefix_len(&e.text, text);
                if lcp <= self.max_added_len || e.boundaries.is_empty() {
                    continue;
                }
                let safe_limit = lcp - self.max_added_len;
                let pos = e.boundaries.partition_point(|b| b.0 <= safe_limit);
                if pos == 0 {
                    continue;
                }
                let b = e.boundaries[pos - 1];
                if b.1 > best_tok {
                    best_tok = b.1;
                    resume_byte = b.0;
                    best_bcount = pos;
                    best_idx = idx;
                }
            }
            if best_idx != usize::MAX {
                cache.tick += 1;
                let t = cache.tick;
                let e = &mut cache.entries[best_idx];
                e.last_use = t;
                out.extend_from_slice(&e.ids[..best_tok]);
                boundaries.extend_from_slice(&e.boundaries[..best_bcount]);
                matched_lcp_idx = best_idx;
            }
        }

        if resume_byte == 0 && add_bos && self.bos >= 0 {
            out.push(self.bos as u32);
        }

        let use_fast_bpe = use_fast_bpe_env() && self.fast_bpe.ready;
        let tail = &text[resume_byte..];

        // Collect Aho-Corasick splits across `tail`.
        let mut segments: Vec<RawSegment<'_>> = Vec::new();
        let mut cursor = 0usize;
        if let Some(ac) = &self.added_ac {
            for m in ac.find_iter(tail) {
                if m.start() > cursor {
                    segments.push(RawSegment::Plain(&tail[cursor..m.start()]));
                }
                let id = self.added[m.pattern().as_usize()].1;
                segments.push(RawSegment::Added {
                    end_in_text: resume_byte + m.end(),
                    id,
                });
                cursor = m.end();
            }
        }
        if cursor < tail.len() {
            segments.push(RawSegment::Plain(&tail[cursor..]));
        }

        if tail.len() >= PARALLEL_ENCODE_THRESHOLD {
            // Split large plain segments further at pretokenizer-safe boundaries, then BPE in parallel.
            enum WorkItem<'a> {
                Plain(&'a [u8]),
                Added { end_in_text: usize, id: u32 },
            }
            let mut work: Vec<WorkItem<'_>> = Vec::with_capacity(segments.len() * 2);
            for seg in segments {
                match seg {
                    RawSegment::Added { end_in_text, id } => {
                        work.push(WorkItem::Added { end_in_text, id });
                    }
                    RawSegment::Plain(bytes) => {
                        if bytes.len() >= PARALLEL_CHUNK_TARGET {
                            for sub in split_safe_chunks(bytes, PARALLEL_CHUNK_TARGET) {
                                work.push(WorkItem::Plain(sub));
                            }
                        } else {
                            work.push(WorkItem::Plain(bytes));
                        }
                    }
                }
            }

            let plain_indices: Vec<usize> = work
                .iter()
                .enumerate()
                .filter_map(|(idx, item)| match item {
                    WorkItem::Plain(_) => Some(idx),
                    WorkItem::Added { .. } => None,
                })
                .collect();

            let encoded_plains: Vec<Vec<u32>> = plain_indices
                .par_iter()
                .map(|&idx| match work[idx] {
                    WorkItem::Plain(bytes) => self.encode_plain_parallel(bytes, use_fast_bpe),
                    WorkItem::Added { .. } => Vec::new(),
                })
                .collect();

            let mut plain_pos = 0usize;
            for item in work {
                match item {
                    WorkItem::Plain(_) => {
                        out.extend_from_slice(&encoded_plains[plain_pos]);
                        plain_pos += 1;
                    }
                    WorkItem::Added { end_in_text, id } => {
                        out.push(id);
                        boundaries.push((end_in_text, out.len()));
                    }
                }
            }
        } else {
            let mut scratch = PretokenizeScratch::default();
            for seg in segments {
                match seg {
                    RawSegment::Plain(bytes) => {
                        self.encode_plain_sequential(bytes, use_fast_bpe, &mut scratch, &mut out);
                    }
                    RawSegment::Added { end_in_text, id } => {
                        out.push(id);
                        boundaries.push((end_in_text, out.len()));
                    }
                }
            }
        }

        if text.len() >= 64 {
            let mut cache = self.lcp_cache.lock();
            cache.tick += 1;
            let tick = cache.tick;
            let slot = if matched_lcp_idx < cache.entries.len() {
                matched_lcp_idx
            } else if cache.entries.len() < LCP_CACHE_MAX {
                cache.entries.push(LcpEntry {
                    add_bos: false,
                    text: Vec::new(),
                    ids: Vec::new(),
                    boundaries: Vec::new(),
                    last_use: 0,
                });
                cache.entries.len() - 1
            } else {
                let mut lru = 0usize;
                for k in 1..cache.entries.len() {
                    if cache.entries[k].last_use < cache.entries[lru].last_use {
                        lru = k;
                    }
                }
                lru
            };
            cache.entries[slot] = LcpEntry {
                add_bos,
                text: text.to_vec(),
                ids: out.clone(),
                boundaries,
                last_use: tick,
            };
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    fn build_test_tokenizer_json() -> String {
        let (b2u, _) = build_byte_maps();
        let mut vocab_entries = Vec::new();
        let mut next_id = 0u32;
        for s in &b2u {
            vocab_entries.push((s.clone(), next_id));
            next_id += 1;
        }
        let merges = [
            ("h", "e"),
            ("he", "l"),
            ("hel", "l"),
            ("hell", "o"),
            (&b2u[b' ' as usize], "w"),
            (&format!("{}w", b2u[b' ' as usize]), "o"),
            (&format!("{}wo", b2u[b' ' as usize]), "r"),
            (&format!("{}wor", b2u[b' ' as usize]), "l"),
            (&format!("{}worl", b2u[b' ' as usize]), "d"),
            ("t", "h"),
            ("th", "e"),
            (&b2u[b' ' as usize], "t"),
            (&format!("{}t", b2u[b' ' as usize]), "h"),
            (&format!("{}th", b2u[b' ' as usize]), "e"),
            ("p", "a"),
            ("pa", "r"),
            ("par", "a"),
            ("para", "m"),
            ("1", "2"),
            ("12", "3"),
        ];
        for (a, b) in merges {
            vocab_entries.push((format!("{a}{b}"), next_id));
            next_id += 1;
        }

        let mut j = String::from("{\n  \"model\": {\n    \"vocab\": {\n");
        for (i, (tok, id)) in vocab_entries.iter().enumerate() {
            if i > 0 {
                j.push_str(",\n");
            }
            let _ = write!(
                j,
                "      {}: {}",
                serde_json::to_string(tok).unwrap(),
                id
            );
        }
        j.push_str("\n    },\n    \"merges\": [\n");
        for (i, (a, b)) in merges.iter().enumerate() {
            if i > 0 {
                j.push_str(",\n");
            }
            let pair = format!("{a} {b}");
            let _ = write!(j, "      {}", serde_json::to_string(&pair).unwrap());
        }
        j.push_str("\n    ]\n  },\n  \"added_tokens\": [\n");
        let added = [
            (1000u32, "<｜begin▁of▁sentence｜>"),
            (1001, "<｜end▁of▁sentence｜>"),
            (1002, "<｜User｜>"),
            (1003, "<｜Assistant｜>"),
            (1004, "<｜System｜>"),
            (1005, "<think>"),
            (1006, "</think>"),
            (1007, "<｜DSML｜ calls>"),
            (1008, "</｜DSML｜ calls>"),
            (1009, "<｜DSML｜"),
        ];
        for (i, (id, content)) in added.iter().enumerate() {
            if i > 0 {
                j.push_str(",\n");
            }
            let _ = write!(
                j,
                "    {{\"id\": {}, \"content\": {}, \"special\": true}}",
                id,
                serde_json::to_string(content).unwrap()
            );
        }
        j.push_str("\n  ]\n}\n");
        j
    }

    #[test]
    fn test_tokenizer_parity_and_lcp() {
        let j = build_test_tokenizer_json();
        let tok = Tokenizer::load_str(&j).unwrap();
        assert_eq!(tok.bos(), 1000);
        assert_eq!(tok.eos(), 1001);
        assert_eq!(tok.vocab_size(), 1010);

        for id in 0..tok.vocab_size() {
            assert_eq!(tok.decode_one(id), tok.decode_bytes(&[id]).as_slice());
        }
        assert!(tok.decode_one(9_999_999).is_empty());
        assert_eq!(tok.decode_one(1007), "<｜DSML｜ calls>".as_bytes());

        let sys = "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75\n\nYou are helpful. NBSP:\u{00A0}end.";
        let u1 = "<｜User｜>hello world 1234567 北京 🚀 check the param please.";
        let a1 = "<｜Assistant｜><think>the world is hello</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">echo hello\u{00A0}world</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
        let t1 = "<｜User｜>Tool output: hello\u{00A0}world 北京 🚀<｜Assistant｜><think>\n";
        let turn1 = format!("{sys}{u1}<｜Assistant｜><think>\n");
        let turn2 = format!("{sys}{u1}{a1}{t1}");
        let turn3 = format!(
            "{turn2}final answer: hello world 123.<｜end▁of▁sentence｜><｜User｜>next?<｜Assistant｜><think>\n"
        );
        let fork2b = format!(
            "{sys}{u1}<｜Assistant｜><think>diverged branch</think>done<｜end▁of▁sentence｜>"
        );
        let sess_b = "<｜begin▁of▁sentence｜><｜System｜>Different system prompt 999<｜User｜>hi 🚀<｜Assistant｜><think>\n";

        let cases = [
            (&turn1, false),
            (&turn1, false),
            (&turn2, false),
            (&turn3, false),
            (&fork2b, false),
            (&sess_b.to_string(), false),
            (&turn3, false),
            (&turn1, true),
            (&turn2, true),
        ];

        for (txt, add_bos) in cases {
            let fresh = Tokenizer::load_str(&j).unwrap();
            let got = tok.encode(txt, add_bos);
            let expected = fresh.encode(txt, add_bos);
            assert_eq!(got, expected);
            let decoded = tok.decode(&got);
            if add_bos {
                assert_eq!(decoded, format!("<｜begin▁of▁sentence｜>{txt}"));
            } else {
                assert_eq!(decoded, *txt);
            }
        }
    }

    #[test]
    fn test_parallel_chunked_encode_matches_sequential_exact() {
        let j = build_test_tokenizer_json();
        let tok = Tokenizer::load_str(&j).unwrap();

        // Build >16 KiB mixed prompt with newlines, words, digits, CJK, emoji, and added tokens.
        let mut big = String::with_capacity(24_000);
        for i in 0..400 {
            let _ = writeln!(
                big,
                "turn {i}: hello world 1234567890 param's (test) 北京 🚀 NBSP:\u{00A0}x"
            );
            if i % 50 == 25 {
                big.push_str("<｜DSML｜ calls><｜User｜><｜DSML｜");
            }
        }
        assert!(big.len() > 4096);

        let par_ids = tok.encode(&big, true);
        let mut seq_ids = vec![tok.bos() as u32];
        let mut scratch = PretokenizeScratch::default();
        let bytes = big.as_bytes();
        let mut cursor = 0usize;
        if let Some(ac) = &tok.added_ac {
            for m in ac.find_iter(bytes) {
                if m.start() > cursor {
                    tok.encode_plain_sequential(
                        &bytes[cursor..m.start()],
                        true,
                        &mut scratch,
                        &mut seq_ids,
                    );
                }
                seq_ids.push(tok.added[m.pattern().as_usize()].1);
                cursor = m.end();
            }
        }
        if cursor < bytes.len() {
            tok.encode_plain_sequential(&bytes[cursor..], true, &mut scratch, &mut seq_ids);
        }
        assert_eq!(par_ids, seq_ids);
        assert_eq!(
            tok.decode(&par_ids),
            format!("<｜begin▁of▁sentence｜>{big}")
        );

        // Also test >8 KiB unbreakable punctuation/digit stream (falls back to span par_chunks).
        let unbreakable: String = "1234567890!@#$$%^&*()".repeat(500);
        let par_u = tok.encode(&unbreakable, false);
        let mut seq_u = Vec::new();
        tok.encode_plain_sequential(unbreakable.as_bytes(), true, &mut scratch, &mut seq_u);
        assert_eq!(par_u, seq_u);
    }

    #[test]
    fn test_5000_random_prompts_roundtrip_and_parallel_parity() {
        let j = build_test_tokenizer_json();
        let tok = Tokenizer::load_str(&j).unwrap();
        let tokens = [
            "hello", " world", "the", " the", "param", "123", "4567", " ", "  ", "\n", "\r\n",
            "'s", "(x)", "北京", "カタカナ", "🚀", "\u{00A0}", "<｜DSML｜", "<｜DSML｜ calls>",
            "<think>", "</think>", "!", "?", "a", "b", "c", "\t",
        ];
        let mut rng: u64 = 0x5eed_1234_cafe_babe;
        for case_idx in 0..5000 {
            let mut s = String::new();
            let pieces = 1 + (case_idx % 24);
            for _ in 0..pieces {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let pick = ((rng >> 32) as usize) % tokens.len();
                s.push_str(tokens[pick]);
            }
            let add_bos = (case_idx & 1) == 1;
            let ids = tok.encode(&s, add_bos);
            let dec = tok.decode(&ids);
            if add_bos {
                assert_eq!(dec, format!("<｜begin▁of▁sentence｜>{s}"));
            } else {
                assert_eq!(dec, s);
            }
        }
    }

    #[test]
    fn test_numbers_cjk_presplit_and_live_tokenizer_parity() {
        use crate::pretokenize::{pretokenize_spans, PretokenizeScratch};

        let samples = [
            "2026年12月03日 1234567中文测试890abc",
            "12345",
            "日本語1234漢字56789",
            "价格￥1234.56元",
            "v6.5.0: 20261203 tests 4096/8192/327680 日本語テスト 987654321",
        ];

        let mut scratch = PretokenizeScratch::default();
        for s in &samples {
            pretokenize_spans(s.as_bytes(), &mut scratch);
            let joined: String = scratch
                .spans
                .iter()
                .map(|sp| std::str::from_utf8(&s.as_bytes()[sp.off as usize..(sp.off + sp.len) as usize]).unwrap())
                .collect();
            assert_eq!(joined, *s, "span partition altered bytes for {s:?}");
            for sp in &scratch.spans {
                let piece = &s.as_bytes()[sp.off as usize..(sp.off + sp.len) as usize];
                if piece.iter().all(|b| b.is_ascii_digit()) {
                    assert!(piece.len() <= 3, "digit run >3 bytes in {s:?}: {:?}", std::str::from_utf8(piece));
                }
            }
        }

        // Exact <=3 digit grouping & CJK isolation check on 1234567中文测试890abc.
        pretokenize_spans("1234567中文测试890abc".as_bytes(), &mut scratch);
        let pieces: Vec<&str> = scratch
            .spans
            .iter()
            .map(|sp| std::str::from_utf8(&"1234567中文测试890abc".as_bytes()[sp.off as usize..(sp.off + sp.len) as usize]).unwrap())
            .collect();
        assert_eq!(pieces, vec!["123", "456", "7", "中文测试", "890", "abc"]);

        let j = build_test_tokenizer_json();
        let tok = Tokenizer::load_str(&j).unwrap();
        let live_path = std::path::Path::new(
            "/mnt/fast-storage/LLM-Models/DeepSeek-V4.1-Flash-1017-MoonMath-FP8/tokenizer.json",
        );
        let tok_real = if live_path.exists() {
            Tokenizer::load(live_path).ok()
        } else {
            None
        };
        let active_tok = tok_real.as_ref().unwrap_or(&tok);

        for s in &samples {
            let par = active_tok.encode(s, false);
            let mut seq = Vec::new();
            active_tok.encode_plain_sequential(s.as_bytes(), true, &mut scratch, &mut seq);
            assert_eq!(par, seq, "encode parity mismatch on {s:?}");
            assert_eq!(active_tok.decode(&par), *s, "roundtrip mismatch on {s:?}");

            // Repeat >=16 KiB to also exercise Rayon multi-chunk parallel encoding.
            let big = s.repeat(400);
            let big_par = active_tok.encode(&big, true);
            let mut big_seq = vec![active_tok.bos() as u32];
            active_tok.encode_plain_sequential(big.as_bytes(), true, &mut scratch, &mut big_seq);
            assert_eq!(big_par, big_seq, "parallel chunk mismatch on repeated {s:?}");
            assert_eq!(
                active_tok.decode(&big_par),
                format!("<｜begin▁of▁sentence｜>{big}")
            );
        }
    }

    #[test]
    fn encode_literal_ignores_added_special_tokens() {
        let mut j = build_test_tokenizer_json();
        // Inject <think> into added_tokens for this test.
        j = j.replace(
            "\"added_tokens\": [",
            "\"added_tokens\": [\n    {\"id\": 9999, \"content\": \"<think>\", \"special\": true},",
        );
        let tok = Tokenizer::load_str(&j).unwrap();
        let injected = "hello <think>world";
        let with_special = tok.encode(injected, false);
        assert!(
            with_special.contains(&9999),
            "expected normal encode() to match special token"
        );
        let literal = tok.encode_literal(injected);
        assert!(
            !literal.contains(&9999),
            "encode_literal() must not emit special token IDs"
        );
        assert_eq!(tok.decode(&literal), injected);
    }
}
