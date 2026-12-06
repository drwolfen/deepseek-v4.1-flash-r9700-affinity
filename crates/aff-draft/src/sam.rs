//! Suffix Automaton (SAM) with O(1) incremental push, non-destructive rollback, and AVX2 slice compare.

use std::sync::Arc;

const EMPTY_TARGET: u32 = u32::MAX;
const MAX_STATS_WALK: usize = 24;
const INLINE_CAP: usize = 4;
pub const DIGIT_VOCAB_MAX: usize = 10_000;

/// Exact bidirectional lookup between canonical non-leading-zero ASCII integer tokens (`"0".."9999"`)
/// and their integer values.
#[derive(Clone, Debug)]
pub struct DigitVocabTable {
    tok_to_val: Vec<i32>,
    val_to_tok: Box<[u32; DIGIT_VOCAB_MAX]>,
}

impl DigitVocabTable {
    /// Builds a `DigitVocabTable` from a model vocabulary's single-token decoder and string encoder.
    ///
    /// A token `id` is admitted as integer `v` (`0 <= v < 10_000`) iff its decoded bytes are 1..=4
    /// ASCII digits with no leading zero (`"0"` or `[1-9][0-9]*`) and `encode_str(&v.to_string()) == [id]`.
    pub fn from_vocab<B, FDec, FEnc>(
        vocab_size: u32,
        mut decode_one: FDec,
        mut encode_str: FEnc,
    ) -> Self
    where
        B: AsRef<[u8]>,
        FDec: FnMut(u32) -> B,
        FEnc: FnMut(&str) -> Vec<u32>,
    {
        let mut tok_to_val = vec![-1i32; vocab_size as usize];
        let mut val_to_tok = Box::new([u32::MAX; DIGIT_VOCAB_MAX]);

        for id in 0..vocab_size {
            let raw = decode_one(id);
            let bytes = raw.as_ref();
            if bytes.is_empty() || bytes.len() > 4 || !bytes.iter().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if bytes.len() > 1 && bytes[0] == b'0' {
                continue;
            }
            let Ok(s) = std::str::from_utf8(bytes) else {
                continue;
            };
            let Ok(v) = s.parse::<usize>() else {
                continue;
            };
            if v >= DIGIT_VOCAB_MAX || val_to_tok[v] != u32::MAX {
                continue;
            }
            let enc = encode_str(s);
            if enc.as_slice() != [id] {
                continue;
            }
            val_to_tok[v] = id;
            tok_to_val[id as usize] = v as i32;
        }

        Self {
            tok_to_val,
            val_to_tok,
        }
    }

    #[inline]
    pub fn val_of(&self, tok_id: u32) -> Option<i32> {
        self.tok_to_val
            .get(tok_id as usize)
            .copied()
            .filter(|&v| v >= 0)
    }

    #[inline]
    pub fn tok_of(&self, val: i32) -> Option<u32> {
        if !(0..DIGIT_VOCAB_MAX as i32).contains(&val) {
            return None;
        }
        let id = self.val_to_tok[val as usize];
        if id != u32::MAX {
            Some(id)
        } else {
            None
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tok_to_val.len()
    }
}

/// Returns whether conservative SAM numeric progression fallback is enabled (`AFF_SAM_PROGRESSION`, default `1`).
#[inline]
pub fn sam_progression_enabled() -> bool {
    match std::env::var_os("AFF_SAM_PROGRESSION") {
        Some(v) => v != "0" && !v.is_empty(),
        None => true,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(crate) unsafe fn slice_eq_u32_avx2(a: &[u32], b: &[u32]) -> bool {
    use std::arch::x86_64::*;
    let n = a.len();
    if n != b.len() {
        return false;
    }
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_si256(pa.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(pb.add(i) as *const __m256i);
        let eq = _mm256_cmpeq_epi32(va, vb);
        if _mm256_movemask_epi8(eq) != -1i32 {
            return false;
        }
        i += 8;
    }
    while i < n {
        if *pa.add(i) != *pb.add(i) {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
pub fn slice_eq_u32(a: &[u32], b: &[u32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { slice_eq_u32_avx2(a, b) };
        }
    }
    a == b
}

#[inline]
pub fn slice_ends_with_u32(haystack: &[u32], needle: &[u32]) -> bool {
    haystack.len() >= needle.len()
        && slice_eq_u32(&haystack[haystack.len() - needle.len()..], needle)
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct NodeStats {
    pub total_cnt: u32,
    pub best_tok: u32,
    pub best_cnt: u32,
    pub second_tok: u32,
    pub second_cnt: u32,
}

impl NodeStats {
    #[inline]
    pub fn record(&mut self, tok: u32) {
        self.total_cnt = self.total_cnt.saturating_add(1);
        if self.best_cnt == 0 {
            self.best_tok = tok;
            self.best_cnt = 1;
            return;
        }
        if tok == self.best_tok {
            self.best_cnt = self.best_cnt.saturating_add(1);
            return;
        }
        if self.second_cnt == 0 {
            self.second_tok = tok;
            self.second_cnt = 1;
            return;
        }
        if tok == self.second_tok {
            self.second_cnt = self.second_cnt.saturating_add(1);
            if self.second_cnt > self.best_cnt {
                std::mem::swap(&mut self.best_tok, &mut self.second_tok);
                std::mem::swap(&mut self.best_cnt, &mut self.second_cnt);
            }
            return;
        }
        // Conservative heavy-hitter replacement: decrement second_cnt down to 0 before
        // evicting so best_cnt/second_cnt never exceed true continuation counts.
        self.second_cnt -= 1;
        if self.second_cnt == 0 {
            self.second_tok = tok;
            self.second_cnt = 1;
        }
    }
}

#[inline]
fn hash_tok(tok: u32) -> usize {
    let mut x = tok.wrapping_mul(0x9e37_79b9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    (x ^ (x >> 13)) as usize
}

#[derive(Clone)]
pub struct SmallEdgeHash {
    slots: Vec<(u32, u32)>,
    len: usize,
}

impl SmallEdgeHash {
    pub fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(16).next_power_of_two();
        Self {
            slots: vec![(0, EMPTY_TARGET); cap],
            len: 0,
        }
    }

    #[inline]
    pub fn get(&self, tok: u32) -> i32 {
        let mask = self.slots.len() - 1;
        let mut idx = hash_tok(tok) & mask;
        loop {
            let (k, v) = self.slots[idx];
            if v == EMPTY_TARGET {
                return -1;
            }
            if k == tok {
                return v as i32;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut next = vec![(0u32, EMPTY_TARGET); new_cap];
        let mask = new_cap - 1;
        for &(k, v) in &self.slots {
            if v == EMPTY_TARGET {
                continue;
            }
            let mut idx = hash_tok(k) & mask;
            while next[idx].1 != EMPTY_TARGET {
                idx = (idx + 1) & mask;
            }
            next[idx] = (k, v);
        }
        self.slots = next;
    }

    #[inline]
    pub fn set(&mut self, tok: u32, target: u32) -> i32 {
        if (self.len + 1) * 10 > self.slots.len() * 7 {
            self.rehash(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut idx = hash_tok(tok) & mask;
        loop {
            let (k, v) = self.slots[idx];
            if v == EMPTY_TARGET {
                self.slots[idx] = (tok, target);
                self.len += 1;
                return -1;
            }
            if k == tok {
                self.slots[idx].1 = target;
                return v as i32;
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn remove(&mut self, tok: u32) {
        let mask = self.slots.len() - 1;
        let mut idx = hash_tok(tok) & mask;
        loop {
            let (k, v) = self.slots[idx];
            if v == EMPTY_TARGET {
                return;
            }
            if k == tok {
                break;
            }
            idx = (idx + 1) & mask;
        }
        // Backward-shift deletion preserves linear-probe invariants without tombstones.
        let mut empty = idx;
        let mut j = (idx + 1) & mask;
        while self.slots[j].1 != EMPTY_TARGET {
            let natural = hash_tok(self.slots[j].0) & mask;
            if (j.wrapping_sub(natural) & mask) >= (j.wrapping_sub(empty) & mask) {
                self.slots[empty] = self.slots[j];
                empty = j;
            }
            j = (j + 1) & mask;
        }
        self.slots[empty] = (0, EMPTY_TARGET);
        self.len -= 1;
    }
}

#[derive(Clone, Copy)]
struct State {
    len: u32,
    link: i32,
    first_endpos: u32,
    stats: NodeStats,
    inline_edges: [(u32, u32); INLINE_CAP],
    n_inline: u8,
    edge_map: i32,
}

impl State {
    fn new(len: u32, link: i32, first_endpos: u32) -> Self {
        Self {
            len,
            link,
            first_endpos,
            stats: NodeStats::default(),
            inline_edges: [(0, 0); INLINE_CAP],
            n_inline: 0,
            edge_map: -1,
        }
    }
}

#[derive(Clone, Copy)]
enum UndoKind {
    SetLink = 0,
    RestoreStats = 1,
    RestoreEdge = 2,
    DemoteEdgeMap = 3,
}

// Compact 12-byte undo entry; stats payloads live in a side vector.
#[derive(Clone, Copy)]
struct UndoOp {
    kind_state: u32,
    arg0: u32,
    arg1: i32,
}

impl UndoOp {
    #[inline]
    fn pack(kind: UndoKind, state: u32, arg0: u32, arg1: i32) -> Self {
        Self {
            kind_state: ((kind as u32) << 30) | (state & 0x3FFF_FFFF),
            arg0,
            arg1,
        }
    }

    #[inline]
    fn kind(self) -> UndoKind {
        match self.kind_state >> 30 {
            0 => UndoKind::SetLink,
            1 => UndoKind::RestoreStats,
            2 => UndoKind::RestoreEdge,
            _ => UndoKind::DemoteEdgeMap,
        }
    }

    #[inline]
    fn state(self) -> usize {
        (self.kind_state & 0x3FFF_FFFF) as usize
    }
}

#[derive(Clone, Copy)]
struct StepMeta {
    prev_num_states: u32,
    prev_num_edge_maps: u32,
    prev_stats_undo: u32,
    prev_last: u32,
    prev_cur_state: u32,
    prev_match_len: u32,
    undo_start: u32,
}

pub struct AffSam {
    tokens: Vec<u32>,
    states: Vec<State>,
    edge_maps: Vec<SmallEdgeHash>,
    last: u32,
    cur_state: u32,
    match_len: u32,
    step_meta: Vec<StepMeta>,
    undo_ops: Vec<UndoOp>,
    stats_undo: Vec<NodeStats>,
    digit_vocab: Option<Arc<DigitVocabTable>>,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct AffSamProposal {
    pub len: usize,
    pub match_len: usize,
    pub score: f32,
    pub expect: f32,
}

impl AffSam {
    pub fn new() -> Self {
        let mut sam = Self {
            tokens: Vec::new(),
            states: Vec::with_capacity(256),
            edge_maps: Vec::new(),
            last: 0,
            cur_state: 0,
            match_len: 0,
            step_meta: Vec::new(),
            undo_ops: Vec::new(),
            stats_undo: Vec::new(),
            digit_vocab: None,
        };
        sam.states.push(State::new(0, -1, 0));
        sam
    }

    pub fn set_digit_vocab(&mut self, table: Option<Arc<DigitVocabTable>>) {
        self.digit_vocab = table;
    }

    #[inline]
    pub fn has_digit_vocab(&self) -> bool {
        self.digit_vocab.is_some()
    }

    #[inline]
    pub fn digit_vocab(&self) -> Option<&Arc<DigitVocabTable>> {
        self.digit_vocab.as_ref()
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.states.push(State::new(0, -1, 0));
        self.edge_maps.clear();
        self.last = 0;
        self.cur_state = 0;
        self.match_len = 0;
        self.step_meta.clear();
        self.undo_ops.clear();
        self.stats_undo.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    #[inline]
    pub fn match_len(&self) -> usize {
        self.match_len as usize
    }

    #[inline]
    pub fn matches_prefix(&self, prefix: &[u32]) -> bool {
        if prefix.len() > self.tokens.len() {
            return false;
        }
        if prefix.is_empty() {
            return true;
        }
        slice_eq_u32(&self.tokens[..prefix.len()], prefix)
    }

    #[inline]
    fn get_trans(&self, state: usize, tok: u32) -> i32 {
        let st = &self.states[state];
        if st.edge_map >= 0 {
            return self.edge_maps[st.edge_map as usize].get(tok);
        }
        let n = st.n_inline as usize;
        for i in 0..n {
            if st.inline_edges[i].0 == tok {
                return st.inline_edges[i].1 as i32;
            }
        }
        -1
    }

    #[inline]
    fn set_trans_logged(&mut self, state: usize, tok: u32, target: u32, prev_num_states: u32) {
        let log_mutation = (state as u32) < prev_num_states;
        let map_idx = self.states[state].edge_map;
        if map_idx >= 0 {
            let old = self.edge_maps[map_idx as usize].set(tok, target);
            if log_mutation {
                self.undo_ops
                    .push(UndoOp::pack(UndoKind::RestoreEdge, state as u32, tok, old));
            }
            return;
        }
        let n = self.states[state].n_inline as usize;
        for i in 0..n {
            if self.states[state].inline_edges[i].0 == tok {
                let old = self.states[state].inline_edges[i].1 as i32;
                self.states[state].inline_edges[i].1 = target;
                if log_mutation {
                    self.undo_ops
                        .push(UndoOp::pack(UndoKind::RestoreEdge, state as u32, tok, old));
                }
                return;
            }
        }
        if n < INLINE_CAP {
            self.states[state].inline_edges[n] = (tok, target);
            self.states[state].n_inline = (n + 1) as u8;
            if log_mutation {
                self.undo_ops
                    .push(UndoOp::pack(UndoKind::RestoreEdge, state as u32, tok, -1));
            }
            return;
        }
        // Promote inline edges to an open-addressed table while keeping inline_edges intact
        // so DemoteEdgeMap restores all 4 inline edges in O(1).
        let mut h = SmallEdgeHash::with_capacity(16);
        for i in 0..INLINE_CAP {
            let (ek, ev) = self.states[state].inline_edges[i];
            h.set(ek, ev);
        }
        h.set(tok, target);
        let new_map_id = self.edge_maps.len() as i32;
        self.edge_maps.push(h);
        self.states[state].edge_map = new_map_id;
        if log_mutation {
            self.undo_ops
                .push(UndoOp::pack(UndoKind::DemoteEdgeMap, state as u32, 0, 0));
        }
    }

    fn undo_remove_edge(&mut self, state: usize, tok: u32) {
        let map_idx = self.states[state].edge_map;
        if map_idx >= 0 {
            self.edge_maps[map_idx as usize].remove(tok);
            return;
        }
        let n = self.states[state].n_inline as usize;
        for i in 0..n {
            if self.states[state].inline_edges[i].0 == tok {
                if i + 1 < n {
                    self.states[state].inline_edges[i] = self.states[state].inline_edges[n - 1];
                }
                self.states[state].n_inline = (n - 1) as u8;
                return;
            }
        }
    }

    fn undo_restore_edge(&mut self, state: usize, tok: u32, old_target: u32) {
        let map_idx = self.states[state].edge_map;
        if map_idx >= 0 {
            self.edge_maps[map_idx as usize].set(tok, old_target);
            return;
        }
        let n = self.states[state].n_inline as usize;
        for i in 0..n {
            if self.states[state].inline_edges[i].0 == tok {
                self.states[state].inline_edges[i].1 = old_target;
                return;
            }
        }
    }

    fn clone_state(&mut self, q: usize, new_len: u32) -> u32 {
        let mut cloned = self.states[q];
        cloned.len = new_len;
        if cloned.edge_map >= 0 {
            let dup = self.edge_maps[cloned.edge_map as usize].clone();
            cloned.edge_map = self.edge_maps.len() as i32;
            self.edge_maps.push(dup);
        }
        let idx = self.states.len() as u32;
        self.states.push(cloned);
        idx
    }

    pub fn push(&mut self, tok: u32) {
        let pos = self.tokens.len();
        let prev_num_states = self.states.len() as u32;
        let prev_num_edge_maps = self.edge_maps.len() as u32;
        let prev_stats_undo = self.stats_undo.len() as u32;
        let undo_start = self.undo_ops.len() as u32;

        self.step_meta.push(StepMeta {
            prev_num_states,
            prev_num_edge_maps,
            prev_stats_undo,
            prev_last: self.last,
            prev_cur_state: self.cur_state,
            prev_match_len: self.match_len,
            undo_start,
        });

        let mut sp = self.last as i32;
        let mut walk_steps = 0usize;
        while sp > 0 && walk_steps < MAX_STATS_WALK {
            let su = sp as usize;
            let s_idx = self.stats_undo.len() as u32;
            self.stats_undo.push(self.states[su].stats);
            self.undo_ops
                .push(UndoOp::pack(UndoKind::RestoreStats, sp as u32, s_idx, 0));
            self.states[su].stats.record(tok);
            sp = self.states[su].link;
            walk_steps += 1;
        }

        let cur = self.states.len() as u32;
        let cur_len = self.states[self.last as usize].len + 1;
        let endpos = (pos + 1) as u32;
        self.states.push(State::new(cur_len, 0, endpos));

        let mut p = self.last as i32;
        while p != -1 && self.get_trans(p as usize, tok) < 0 {
            self.set_trans_logged(p as usize, tok, cur, prev_num_states);
            p = self.states[p as usize].link;
        }

        if p == -1 {
            self.states[cur as usize].link = 0;
            self.cur_state = 0;
            self.match_len = 0;
        } else {
            let q = self.get_trans(p as usize, tok) as u32;
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q as i32;
                self.cur_state = q;
                self.match_len = self.states[q as usize].len;
            } else {
                let clone_len = self.states[p as usize].len + 1;
                let clone = self.clone_state(q as usize, clone_len);
                while p != -1 && self.get_trans(p as usize, tok) == q as i32 {
                    self.set_trans_logged(p as usize, tok, clone, prev_num_states);
                    p = self.states[p as usize].link;
                }
                if q < prev_num_states {
                    self.undo_ops.push(UndoOp::pack(
                        UndoKind::SetLink,
                        q,
                        0,
                        self.states[q as usize].link,
                    ));
                }
                self.states[q as usize].link = clone as i32;
                self.states[cur as usize].link = clone as i32;
                self.cur_state = clone;
                self.match_len = clone_len;
            }
        }

        self.last = cur;
        self.tokens.push(tok);
    }

    pub fn push_slice(&mut self, slice: &[u32]) {
        self.tokens.reserve(slice.len());
        self.step_meta.reserve(slice.len());
        self.states.reserve(slice.len().saturating_mul(2));
        self.undo_ops.reserve(slice.len().saturating_mul(8));
        self.stats_undo.reserve(slice.len().saturating_mul(8));
        for &tok in slice {
            self.push(tok);
        }
    }

    pub fn rollback_to(&mut self, target_len: usize) -> bool {
        if target_len > self.tokens.len() {
            return false;
        }
        if target_len == self.tokens.len() {
            return true;
        }
        if target_len == 0 {
            self.clear();
            return true;
        }
        let target_meta = self.step_meta[target_len];
        let mut op_idx = self.undo_ops.len();
        let stop_idx = target_meta.undo_start as usize;
        while op_idx > stop_idx {
            op_idx -= 1;
            let op = self.undo_ops[op_idx];
            let st = op.state();
            match op.kind() {
                UndoKind::SetLink => {
                    self.states[st].link = op.arg1;
                }
                UndoKind::RestoreStats => {
                    self.states[st].stats = self.stats_undo[op.arg0 as usize];
                }
                UndoKind::RestoreEdge => {
                    if op.arg1 < 0 {
                        self.undo_remove_edge(st, op.arg0);
                    } else {
                        self.undo_restore_edge(st, op.arg0, op.arg1 as u32);
                    }
                }
                UndoKind::DemoteEdgeMap => {
                    self.states[st].edge_map = -1;
                }
            }
        }
        self.undo_ops.truncate(stop_idx);
        self.stats_undo.truncate(target_meta.prev_stats_undo as usize);
        self.edge_maps
            .truncate(target_meta.prev_num_edge_maps as usize);
        self.states.truncate(target_meta.prev_num_states as usize);
        self.step_meta.truncate(target_len);
        self.tokens.truncate(target_len);
        self.last = target_meta.prev_last;
        self.cur_state = target_meta.prev_cur_state;
        self.match_len = target_meta.prev_match_len;
        true
    }

    #[inline]
    fn find_ngram_state(&self, ngram: &[u32]) -> Option<usize> {
        if ngram.is_empty() || ngram.len() > self.tokens.len() {
            return None;
        }
        let mut u: usize = 0;
        for &tok in ngram {
            let nxt = self.get_trans(u, tok);
            if nxt < 0 {
                return None;
            }
            u = nxt as usize;
        }
        Some(u)
    }

    #[inline]
    pub fn contains_ngram(&self, ngram: &[u32]) -> bool {
        self.find_ngram_state(ngram).is_some()
    }

    #[inline]
    pub fn first_endpos(&self, ngram: &[u32]) -> usize {
        match self.find_ngram_state(ngram) {
            Some(u) => self.states[u].first_endpos as usize,
            None => 0,
        }
    }

    /// Conservative arithmetic progression fallback when SAM exact match is shorter than `min_match`.
    ///
    /// Requires an attached `DigitVocabTable`. Scans only the trailing 24 tokens for
    /// `[num0, sep[0..L], num1, sep[0..L], num2, sep[0..L]]` with `1 <= L <= 4`, non-digit
    /// separator tokens, canonical integer values `v0, v1, v2`, and constant `d = v1 - v0 == v2 - v1`
    /// (`d != 0`, `|d| <= 10`), extrapolating up to 4 terms mapped back through `DigitVocabTable`.
    pub fn propose_progression(
        &self,
        ctx: &[u32],
        max_draft: usize,
        min_score: f32,
        out_toks: &mut [u32],
    ) -> AffSamProposal {
        const MAX_TAIL: usize = 24;
        const MAX_SEP: usize = 4;
        const MAX_PROG_TERMS: usize = 4;
        const P_NUM: f32 = 0.88;
        const P_SEP: f32 = 0.98;

        let Some(dv) = self.digit_vocab.as_deref() else {
            return AffSamProposal::default();
        };
        if max_draft == 0 || out_toks.len() < max_draft || !min_score.is_finite() {
            return AffSamProposal::default();
        }
        let ctx_tail = &ctx[ctx.len().saturating_sub(MAX_TAIL)..];
        let n = ctx_tail.len();
        if n < 6 {
            return AffSamProposal::default();
        }
        let min_score = min_score.max(0.0);

        for sep_len in 1..=MAX_SEP {
            let need = 3 + 3 * sep_len;
            if n < need {
                break;
            }
            let s2_start = n - sep_len;
            let num2_idx = s2_start - 1;
            let s1_start = num2_idx - sep_len;
            let num1_idx = s1_start - 1;
            let s0_start = num1_idx - sep_len;
            let num0_idx = s0_start - 1;

            let sep = &ctx_tail[s2_start..n];
            if &ctx_tail[s1_start..num2_idx] != sep || &ctx_tail[s0_start..num1_idx] != sep {
                continue;
            }
            if sep.iter().any(|&st| dv.val_of(st).is_some()) {
                continue;
            }

            let (Some(v0), Some(v1), Some(v2)) = (
                dv.val_of(ctx_tail[num0_idx]),
                dv.val_of(ctx_tail[num1_idx]),
                dv.val_of(ctx_tail[num2_idx]),
            ) else {
                continue;
            };
            let d1 = v1 - v0;
            let d2 = v2 - v1;
            if d1 != d2 || d1 == 0 || d1.abs() > 10 {
                continue;
            }

            let mut kept = 0usize;
            let mut d_cum = 1.0f32;
            let mut last_d = 0.0f32;
            let mut expect = 0.0f32;
            let mut cur_val = v2;

            for _ in 0..MAX_PROG_TERMS {
                cur_val += d1;
                let Some(next_tok) = dv.tok_of(cur_val) else {
                    break;
                };
                d_cum *= P_NUM;
                if d_cum < min_score || kept >= max_draft {
                    break;
                }
                out_toks[kept] = next_tok;
                kept += 1;
                last_d = d_cum;
                expect += d_cum;

                for &st in sep {
                    if kept >= max_draft {
                        break;
                    }
                    d_cum *= P_SEP;
                    if d_cum < min_score {
                        break;
                    }
                    out_toks[kept] = st;
                    kept += 1;
                    last_d = d_cum;
                    expect += d_cum;
                }
                if kept >= max_draft || d_cum < min_score {
                    break;
                }
            }

            if kept > 0 {
                return AffSamProposal {
                    len: kept,
                    match_len: need,
                    score: last_d,
                    expect,
                };
            }
            return AffSamProposal::default();
        }
        AffSamProposal::default()
    }

    #[inline]
    fn fallback_progression(
        &self,
        ctx: &[u32],
        max_draft: usize,
        min_match: usize,
        min_score: f32,
        out_toks: &mut [u32],
    ) -> AffSamProposal {
        if !sam_progression_enabled() {
            return AffSamProposal::default();
        }
        let prop = self.propose_progression(ctx, max_draft, min_score, out_toks);
        if prop.match_len >= min_match {
            prop
        } else {
            AffSamProposal::default()
        }
    }

    pub fn propose_impl(
        &self,
        ctx: &[u32],
        max_draft: usize,
        min_match: usize,
        min_score: f32,
        out_toks: &mut [u32],
    ) -> AffSamProposal {
        if ctx.is_empty() || max_draft == 0 || min_match == 0 || out_toks.len() < max_draft {
            return AffSamProposal::default();
        }
        if !min_score.is_finite() {
            return AffSamProposal::default();
        }
        let min_score = min_score.max(0.0);

        let (start_state, matched_len) = if slice_ends_with_u32(&self.tokens, ctx) {
            if (self.match_len as usize) < min_match
                || self.cur_state == 0
                || ctx.len() < min_match
            {
                return self.fallback_progression(ctx, max_draft, min_match, min_score, out_toks);
            }
            if ctx.len() >= self.match_len as usize {
                (self.cur_state as usize, self.match_len as usize)
            } else {
                let mut u = self.cur_state as usize;
                while u != 0 {
                    let lk = self.states[u].link;
                    if lk <= 0 || (self.states[lk as usize].len as usize) < ctx.len() {
                        break;
                    }
                    u = lk as usize;
                }
                (u, ctx.len().min(self.states[u].len as usize))
            }
        } else {
            let mut u: usize = 0;
            let mut mlen: usize = 0;
            for &tok in ctx {
                while u != 0 && self.get_trans(u, tok) < 0 {
                    u = self.states[u].link as usize;
                    mlen = self.states[u].len as usize;
                }
                let nxt = self.get_trans(u, tok);
                if nxt >= 0 {
                    u = nxt as usize;
                    mlen += 1;
                } else {
                    u = 0;
                    mlen = 0;
                }
            }
            while u != 0 && self.states[u].stats.total_cnt == 0 {
                let lk = self.states[u].link;
                if lk <= 0 {
                    u = 0;
                    mlen = 0;
                    break;
                }
                u = lk as usize;
                mlen = self.states[u].len as usize;
            }
            if u == 0 || mlen < min_match {
                return self.fallback_progression(ctx, max_draft, min_match, min_score, out_toks);
            }
            (u, mlen)
        };

        if self.states[start_state].stats.total_cnt == 0 {
            return self.fallback_progression(ctx, max_draft, min_match, min_score, out_toks);
        }

        let mut cur = start_state;
        let mut d_cum: f32 = 1.0;
        let mut last_d: f32 = 0.0;
        let mut expect: f32 = 0.0;
        let mut kept: usize = 0;

        for slot in out_toks.iter_mut().take(max_draft) {
            let st = &self.states[cur];
            if st.stats.total_cnt == 0 || st.stats.best_cnt == 0 {
                break;
            }
            let tok = st.stats.best_tok;
            let p = (st.stats.best_cnt as f32) / (st.stats.total_cnt as f32);
            d_cum *= p;
            if d_cum < min_score {
                break;
            }
            *slot = tok;
            kept += 1;
            last_d = d_cum;
            expect += d_cum;

            let nxt = self.get_trans(cur, tok);
            if nxt < 0 {
                break;
            }
            cur = nxt as usize;
        }

        if kept == 0 {
            return self.fallback_progression(ctx, max_draft, min_match, min_score, out_toks);
        }

        AffSamProposal {
            len: kept,
            match_len: matched_len,
            score: last_d,
            expect,
        }
    }
}

impl Default for AffSam {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_online_push_and_unbounded_match_len_24() {
        let mut sam = AffSam::new();
        let pat: Vec<u32> = (1000..1024).collect();
        let cont: Vec<u32> = (2000..2012).collect();

        sam.push_slice(&pat);
        sam.push_slice(&cont);
        sam.push_slice(&[9999, 9998]);
        sam.push_slice(&pat);

        assert_eq!(sam.len(), 24 + 12 + 2 + 24);
        assert_eq!(sam.match_len(), 24);

        let mut out = [0u32; 16];
        let prop = sam.propose_impl(sam.tokens(), 12, 4, 0.5, &mut out);
        assert_eq!(prop.match_len, 24);
        assert_eq!(prop.len, 12);
        assert!((prop.score - 1.0).abs() < 1e-6);
        assert!((prop.expect - 12.0).abs() < 1e-5);
        assert_eq!(&out[..12], &cont[..]);
    }

    #[test]
    fn test_non_destructive_rollback_preserves_prefix() {
        let mut sam = AffSam::new();
        let prefix: Vec<u32> = vec![
            10, 11, 12, 13, 14, 15, 16, 17, 50, 51, 52, 53, 90, 91, 92, 10, 11, 12, 13, 14, 15,
            16, 17,
        ];
        sam.push_slice(&prefix);
        assert_eq!(sam.match_len(), 8);
        let base_len = sam.len();

        sam.push_slice(&[60, 61, 62, 63, 10, 11, 12, 13, 14, 15, 16, 17, 70, 71]);
        assert!(sam.len() > base_len);
        assert!(sam.contains_ngram(&[60, 61, 62, 63]));

        assert!(!sam.rollback_to(sam.len() + 1));
        assert!(sam.rollback_to(base_len));
        assert_eq!(sam.len(), base_len);
        assert_eq!(sam.match_len(), 8);
        assert!(!sam.contains_ngram(&[60, 61, 62, 63]));
        assert!(sam.contains_ngram(&[50, 51, 52, 53]));

        let mut fresh = AffSam::new();
        fresh.push_slice(&prefix);
        assert_eq!(sam.match_len(), fresh.match_len());

        let mut out_rb = [0u32; 8];
        let mut out_fr = [0u32; 8];
        let prb = sam.propose_impl(&prefix, 4, 4, 0.5, &mut out_rb);
        let pfr = fresh.propose_impl(&prefix, 4, 4, 0.5, &mut out_fr);
        assert_eq!(prb, pfr);
        assert_eq!(&out_rb[..prb.len], &[50, 51, 52, 53]);

        sam.push_slice(&[50, 51, 52, 53, 888]);
        assert!(sam.contains_ngram(&[50, 51, 52, 53, 888]));
    }

    #[test]
    fn test_proposal_confidence_and_branching() {
        let mut sam = AffSam::new();
        let seq = vec![
            1001, 1002, 1003, 10, 11, 12, 13, 21, 2001, 1004, 1005, 1006, 10, 11, 12, 13, 20, 30,
            2002, 1007, 1008, 1009, 10, 11, 12, 13, 20, 30, 2003, 1010, 1011, 1012, 10, 11, 12, 13,
        ];
        sam.push_slice(&seq);

        let mut out = [0u32; 8];
        let hi = sam.propose_impl(&seq, 4, 4, 0.8, &mut out);
        assert_eq!(hi.len, 0);

        let lo = sam.propose_impl(&seq, 4, 4, 0.5, &mut out);
        assert_eq!(lo.len, 2);
        assert_eq!(lo.match_len, 4);
        assert_eq!(&out[..2], &[20, 30]);
        assert!((lo.score - (2.0 / 3.0)).abs() < 1e-5);
        assert!((lo.expect - (4.0 / 3.0)).abs() < 1e-5);

        let ext = sam.propose_impl(&[10, 11, 12, 13], 4, 4, 0.5, &mut out);
        assert_eq!(ext.len, 2);
        assert_eq!(ext.match_len, 4);
        assert_eq!(&out[..2], &[20, 30]);
    }

    #[test]
    fn test_50k_token_benchmark_and_periodic_stress() {
        let mut sam = AffSam::new();
        let mut seq = Vec::with_capacity(50_000);
        let mut rng: u64 = 0xdead_beef_cafe_babe;
        for i in 0..50_000usize {
            if (i % 512) < 32 {
                seq.push(70_000 + (i % 32) as u32);
            } else {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                seq.push(((rng >> 32) as u32) % 60_000);
            }
        }
        seq.extend(70_000..70_016);
        let t0 = Instant::now();
        sam.push_slice(&seq);
        let dt = t0.elapsed();
        assert_eq!(sam.len(), 50_016);
        assert!(sam.contains_ngram(&[70_000, 70_001, 70_002, 70_003]));
        assert!(!sam.contains_ngram(&[70_000, 70_001, 70_002, 70_031]));

        let mut out = [0u32; 16];
        let prop = sam.propose_impl(&seq, 12, 4, 0.5, &mut out);
        assert_eq!(prop.match_len, 16);
        assert_eq!(prop.len, 12);
        assert_eq!(&out[..12], &(70_016..70_028).collect::<Vec<u32>>()[..]);
        assert!(dt.as_secs_f64() < 1.0);

        let mut periodic = AffSam::new();
        let t1 = Instant::now();
        for _ in 0..50_000 {
            periodic.push(42);
        }
        assert_eq!(periodic.len(), 50_000);
        assert_eq!(periodic.match_len(), 49_999);
        assert!(t1.elapsed().as_secs_f64() < 1.0);
    }

    #[test]
    fn test_rollback_across_edge_map_promotion_and_multi_branch_stats() {
        let mut sam = AffSam::new();
        for c in 100u32..104 {
            sam.push_slice(&[900 + c, 10, 11, 12, 13, c]);
        }
        let pre_promote_len = sam.len();
        for c in 104u32..107 {
            sam.push_slice(&[900 + c, 10, 11, 12, 13, c]);
        }
        assert!(sam.contains_ngram(&[10, 11, 12, 13, 104]));
        assert!(sam.contains_ngram(&[10, 11, 12, 13, 106]));

        assert!(sam.rollback_to(pre_promote_len));
        assert!(sam.contains_ngram(&[10, 11, 12, 13, 103]));
        assert!(!sam.contains_ngram(&[10, 11, 12, 13, 104]));

        for k in 0u32..10 {
            sam.push_slice(&[1100 + k, 10, 11, 12, 13, 200, 201]);
        }
        sam.push_slice(&[1200, 10, 11, 12, 13]);
        let mut out = [0u32; 4];
        let prop = sam.propose_impl(sam.tokens(), 2, 4, 0.5, &mut out);
        assert_eq!(prop.len, 2);
        assert_eq!(&out[..2], &[200, 201]);
    }

    #[test]
    fn test_slice_eq_u32_dispatch() {
        for n in 0..=40usize {
            let a: Vec<u32> = (0..n as u32).map(|x| x.wrapping_mul(17) ^ 3).collect();
            let mut b = a.clone();
            assert!(slice_eq_u32(&a, &b));
            for pos in 0..n {
                b[pos] ^= 1;
                assert!(!slice_eq_u32(&a, &b));
                b[pos] ^= 1;
            }
        }
    }

    fn build_test_digit_vocab() -> Arc<DigitVocabTable> {
        // Synthetic vocab simulating DeepSeek non-contiguous multi-digit BPE IDs:
        // 0..=9 -> 18..=27, "98"->500, "99"->777, "100"->1457, "101"->4460, "102"->5769,
        // "05"->800 (leading zero, rejected), "1000"->801 (multi-token in encode, rejected),
        // prose words at 100..=105 ("the","quick","brown","fox" with adjacent IDs!).
        let mut dec: Vec<&'static [u8]> = vec![b""; 6000];
        for v in 0..=9usize {
            dec[18 + v] = Box::leak(v.to_string().into_bytes().into_boxed_slice());
        }
        dec[14] = b",";
        dec[16] = b".";
        dec[220] = b" ";
        dec[500] = b"98";
        dec[777] = b"99";
        dec[1457] = b"100";
        dec[4460] = b"101";
        dec[5769] = b"102";
        dec[800] = b"05";
        dec[801] = b"1000";
        dec[100] = b"alpha";
        dec[101] = b"beta";
        dec[102] = b"gamma";
        for v in 10usize..=97usize {
            let id = 2000 + v;
            dec[id] = Box::leak(v.to_string().into_bytes().into_boxed_slice());
        }

        let enc = |s: &str| -> Vec<u32> {
            match s {
                "98" => vec![500],
                "99" => vec![777],
                "100" => vec![1457],
                "101" => vec![4460],
                "102" => vec![5769],
                "1000" => vec![1457, 18], // splits into "100" + "0" -> NOT canonical!
                _ if s.len() == 1 => {
                    let d = (s.as_bytes()[0] - b'0') as u32;
                    vec![18 + d]
                }
                _ => {
                    if let Ok(v) = s.parse::<usize>() {
                        if (10..=97).contains(&v) {
                            return vec![2000 + v as u32];
                        }
                    }
                    vec![]
                }
            }
        };

        Arc::new(DigitVocabTable::from_vocab(6000, |id| dec[id as usize], enc))
    }

    #[test]
    fn test_digit_vocab_table_canonical_and_progression_non_adjacent_ids() {
        let dv = build_test_digit_vocab();
        assert_eq!(dv.val_of(18), Some(0));
        assert_eq!(dv.val_of(27), Some(9));
        assert_eq!(dv.val_of(777), Some(99));
        assert_eq!(dv.val_of(1457), Some(100));
        assert_eq!(dv.val_of(4460), Some(101));
        assert_eq!(dv.val_of(800), None); // leading zero "05" rejected
        assert_eq!(dv.val_of(801), None); // multi-token "1000" rejected
        assert_eq!(dv.val_of(100), None); // prose word rejected
        assert_eq!(dv.tok_of(1000), None);
        assert_eq!(dv.tok_of(101), Some(4460));

        // Without DigitVocabTable attached, progression MUST return 0 (never guess raw IDs).
        let sam_no_dv = AffSam::new();
        let mut out = [0u32; 12];
        assert_eq!(
            sam_no_dv
                .propose_progression(&[19, 14, 220, 20, 14, 220, 21, 14, 220], 12, 0.35, &mut out)
                .len,
            0
        );

        let mut sam = AffSam::new();
        sam.set_digit_vocab(Some(Arc::clone(&dv)));

        // "1, 2, 3, " (L=2 sep [14, 220], d=+1) -> proposes 4, 5, 6, 7
        let ctx = vec![100, 101, 19, 14, 220, 20, 14, 220, 21, 14, 220];
        sam.push_slice(&ctx);
        let prop = sam.propose_impl(&ctx, 12, 4, 0.35, &mut out);
        assert_eq!(prop.match_len, 9);
        assert_eq!(prop.len, 12);
        assert_eq!(
            &out[..12],
            &[22, 14, 220, 23, 14, 220, 24, 14, 220, 25, 14, 220]
        );

        // Non-adjacent BPE IDs "98. 99. 100. " (500, 777, 1457) -> proposes "101. 102. " (4460, 5769)!
        let mut out_bpe = [0u32; 12];
        let ctx_bpe = vec![100, 500, 16, 220, 777, 16, 220, 1457, 16, 220];
        let prop_bpe = sam.propose_progression(&ctx_bpe, 6, 0.35, &mut out_bpe);
        assert_eq!(prop_bpe.match_len, 9);
        assert_eq!(prop_bpe.len, 6);
        assert_eq!(&out_bpe[..6], &[4460, 16, 220, 5769, 16, 220]);

        // Step d = +5 (supported up to |d| <= 10) and descending d = -1.
        let mut out_step = [0u32; 8];
        let prop_step = sam.propose_progression(&[2010, 14, 2015, 14, 2020, 14], 4, 0.35, &mut out_step);
        assert_eq!(prop_step.len, 4);
        assert_eq!(&out_step[..4], &[2025, 14, 2030, 14]);

        let mut out_desc = [0u32; 8];
        let prop_desc = sam.propose_progression(&[21, 14, 20, 14, 19, 14], 8, 0.35, &mut out_desc);
        assert_eq!(prop_desc.len, 2);
        assert_eq!(&out_desc[..2], &[18, 14]); // stops at 0 because -1 has no token
    }

    #[test]
    fn test_progression_rejects_prose_digits_in_sep_and_defers_to_exact_sam() {
        let dv = build_test_digit_vocab();
        let mut sam = AffSam::new();
        sam.set_digit_vocab(Some(dv));
        let mut out = [0u32; 12];

        // Prose tokens with adjacent IDs (100, 101, 102) MUST be rejected.
        assert_eq!(
            sam.propose_progression(&[100, 14, 101, 14, 102, 14], 8, 0.35, &mut out)
                .len,
            0
        );
        // Digit tokens inside separator (e.g. "123456" split as digits) MUST be rejected.
        assert_eq!(
            sam.propose_progression(&[19, 18, 20, 18, 21, 18], 8, 0.35, &mut out)
                .len,
            0
        );
        // d = 0 (constant repeat) rejected.
        assert_eq!(
            sam.propose_progression(&[19, 14, 19, 14, 19, 14], 8, 0.35, &mut out)
                .len,
            0
        );
        // |d| = 11 (> 10) rejected.
        assert_eq!(
            sam.propose_progression(&[2010, 14, 2021, 14, 2032, 14], 8, 0.35, &mut out)
                .len,
            0
        );
        // Mismatched separator rejected.
        assert_eq!(
            sam.propose_progression(&[19, 14, 20, 16, 21, 14], 8, 0.35, &mut out)
                .len,
            0
        );
        // Only 2 terms rejected.
        assert_eq!(
            sam.propose_progression(&[100, 19, 14, 20, 14], 8, 0.35, &mut out)
                .len,
            0
        );
        // Separator L = 5 (> 4) rejected.
        assert_eq!(
            sam.propose_progression(
                &[
                    19, 14, 16, 220, 100, 101, 20, 14, 16, 220, 100, 101, 21, 14, 16, 220, 100, 101
                ],
                8,
                0.35,
                &mut out
            )
            .len,
            0
        );

        // Exact SAM match >= min_match must take precedence over progression fallback.
        let mut sam_exact = AffSam::new();
        sam_exact.set_digit_vocab(sam.digit_vocab().cloned());
        sam_exact.push_slice(&[19, 14, 20, 14, 21, 14, 9001, 9002, 9003, 9004]);
        sam_exact.push_slice(&[555, 19, 14, 20, 14, 21, 14]);
        let prop = sam_exact.propose_impl(sam_exact.tokens(), 4, 4, 0.35, &mut out);
        assert_eq!(prop.len, 4);
        assert_eq!(&out[..4], &[9001, 9002, 9003, 9004]);
    }
}
