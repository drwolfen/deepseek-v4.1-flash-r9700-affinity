//! Fast open-addressed BPE merge table, binary-heap merge engine, and lock-free thread-local cache.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub(crate) const NO_TOK_ID: u32 = u32::MAX;
const CACHE_SLOTS: usize = 4096;
const CACHE_MASK: usize = CACHE_SLOTS - 1;
const MAX_CACHED_PIECE_LEN: usize = 128;

#[derive(Clone, Copy)]
pub(crate) struct MergeSlot {
    pub key: u64,
    pub rank: u32,
    pub merged: u32,
}

impl Default for MergeSlot {
    fn default() -> Self {
        Self {
            key: u64::MAX,
            rank: u32::MAX,
            merged: NO_TOK_ID,
        }
    }
}

#[inline]
pub(crate) fn hash_pair(mut k: u64) -> u32 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k as u32
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

#[derive(Clone, Copy)]
pub(crate) struct BpeNode {
    sym: u32,
    ver: u32,
    prev: u32,
    next: u32,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct BpeCand {
    rank: u32,
    left: u32,
    right: u32,
    ver_l: u32,
    ver_r: u32,
    merged: u32,
}

impl Ord for BpeCand {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order on BinaryHeap: smaller rank wins; ties break by smaller left index.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for BpeCand {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone)]
struct CacheSlot {
    hash: u64,
    piece: Vec<u8>,
    ids: Vec<u32>,
}

impl Default for CacheSlot {
    fn default() -> Self {
        Self {
            hash: 0,
            piece: Vec::new(),
            ids: Vec::new(),
        }
    }
}

struct TlState {
    tok_id: u64,
    cache: Vec<CacheSlot>,
    nodes: Vec<BpeNode>,
    heap: BinaryHeap<BpeCand>,
    scratch_ids: Vec<u32>,
}

impl TlState {
    fn new() -> Self {
        Self {
            tok_id: 0,
            cache: vec![CacheSlot::default(); CACHE_SLOTS],
            nodes: Vec::with_capacity(128),
            heap: BinaryHeap::with_capacity(128),
            scratch_ids: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn ensure_tok(&mut self, tok_id: u64) {
        if self.tok_id != tok_id {
            for slot in &mut self.cache {
                slot.hash = 0;
                slot.piece.clear();
                slot.ids.clear();
            }
            self.tok_id = tok_id;
        }
    }
}

thread_local! {
    static TL_BPE: RefCell<TlState> = RefCell::new(TlState::new());
}

pub(crate) struct FastBpeTable {
    pub merge_table: Vec<MergeSlot>,
    pub merge_mask: u32,
    pub byte_to_id: [u32; 256],
    pub synth_base: u32,
    pub ready: bool,
}

impl Default for FastBpeTable {
    fn default() -> Self {
        Self {
            merge_table: Vec::new(),
            merge_mask: 0,
            byte_to_id: [NO_TOK_ID; 256],
            synth_base: 0,
            ready: false,
        }
    }
}

impl FastBpeTable {
    #[inline]
    pub fn find_merge(&self, left: u32, right: u32) -> Option<MergeSlot> {
        if self.merge_table.is_empty() {
            return None;
        }
        let key = ((left as u64) << 32) | (right as u64);
        let mut idx = hash_pair(key) & self.merge_mask;
        loop {
            let s = self.merge_table[idx as usize];
            if s.key == key {
                return Some(s);
            }
            if s.key == u64::MAX {
                return None;
            }
            idx = (idx + 1) & self.merge_mask;
        }
    }

    pub fn bpe_fast_with_ws(
        &self,
        piece: &[u8],
        nodes: &mut Vec<BpeNode>,
        heap: &mut BinaryHeap<BpeCand>,
        out: &mut Vec<u32>,
    ) -> bool {
        if !self.ready {
            return false;
        }
        let n = piece.len();
        if n == 0 {
            return true;
        }
        if n == 1 {
            let id = self.byte_to_id[piece[0] as usize];
            if id == NO_TOK_ID {
                return false;
            }
            out.push(id);
            return true;
        }
        if n == 2 {
            let id0 = self.byte_to_id[piece[0] as usize];
            let id1 = self.byte_to_id[piece[1] as usize];
            if id0 == NO_TOK_ID || id1 == NO_TOK_ID {
                return false;
            }
            if let Some(ms) = self.find_merge(id0, id1) {
                if ms.merged >= self.synth_base {
                    return false;
                }
                out.push(ms.merged);
            } else {
                out.push(id0);
                out.push(id1);
            }
            return true;
        }
        if n >= (u32::MAX - 1) as usize {
            return false;
        }

        let m = n as u32;
        nodes.clear();
        nodes.reserve(n);
        for (i, &b) in piece.iter().enumerate() {
            let id = self.byte_to_id[b as usize];
            if id == NO_TOK_ID {
                return false;
            }
            let iu = i as u32;
            nodes.push(BpeNode {
                sym: id,
                ver: 0,
                prev: if iu == 0 { NO_TOK_ID } else { iu - 1 },
                next: if iu + 1 == m { NO_TOK_ID } else { iu + 1 },
            });
        }

        heap.clear();
        for i in 0..(m - 1) {
            if let Some(ms) = self.find_merge(nodes[i as usize].sym, nodes[(i + 1) as usize].sym) {
                heap.push(BpeCand {
                    rank: ms.rank,
                    left: i,
                    right: i + 1,
                    ver_l: 0,
                    ver_r: 0,
                    merged: ms.merged,
                });
            }
        }

        while let Some(top) = heap.pop() {
            let li = top.left as usize;
            let ri = top.right as usize;
            if nodes[li].ver != top.ver_l || nodes[ri].ver != top.ver_r {
                continue;
            }
            nodes[li].sym = top.merged;
            nodes[li].ver += 1;
            nodes[ri].ver = NO_TOK_ID;
            let next_r = nodes[ri].next;
            nodes[li].next = next_r;
            if next_r != NO_TOK_ID {
                nodes[next_r as usize].prev = top.left;
            }

            let prev_l = nodes[li].prev;
            if prev_l != NO_TOK_ID {
                let p_sym = nodes[prev_l as usize].sym;
                if let Some(ms) = self.find_merge(p_sym, nodes[li].sym) {
                    heap.push(BpeCand {
                        rank: ms.rank,
                        left: prev_l,
                        right: top.left,
                        ver_l: nodes[prev_l as usize].ver,
                        ver_r: nodes[li].ver,
                        merged: ms.merged,
                    });
                }
            }
            let next_l = nodes[li].next;
            if next_l != NO_TOK_ID {
                let n_sym = nodes[next_l as usize].sym;
                if let Some(ms) = self.find_merge(nodes[li].sym, n_sym) {
                    heap.push(BpeCand {
                        rank: ms.rank,
                        left: top.left,
                        right: next_l,
                        ver_l: nodes[li].ver,
                        ver_r: nodes[next_l as usize].ver,
                        merged: ms.merged,
                    });
                }
            }
        }

        let base_out = out.len();
        let mut cur = 0u32;
        while cur != NO_TOK_ID {
            let sym = nodes[cur as usize].sym;
            if sym >= self.synth_base {
                out.truncate(base_out);
                return false;
            }
            out.push(sym);
            cur = nodes[cur as usize].next;
        }
        true
    }
}

/// Slow fallback BPE matching C++ `Tokenizer::bpe()` for partial/truncated vocabularies or `AFF_FAST_BPE=0`.
pub(crate) fn bpe_slow(
    piece: &[u8],
    byte_to_unicode: &[String; 256],
    merge_rank: &HashMap<String, u32>,
    tok_to_id: &HashMap<String, u32>,
    out: &mut Vec<u32>,
) {
    let mut syms: Vec<String> = piece
        .iter()
        .map(|&b| byte_to_unicode[b as usize].clone())
        .collect();
    if syms.len() >= 2 {
        let mut pair_buf = String::with_capacity(32);
        loop {
            let mut best = u32::MAX;
            let mut at = 0usize;
            for i in 0..(syms.len() - 1) {
                pair_buf.clear();
                pair_buf.push_str(&syms[i]);
                pair_buf.push(' ');
                pair_buf.push_str(&syms[i + 1]);
                if let Some(&rank) = merge_rank.get(&pair_buf) {
                    if rank < best {
                        best = rank;
                        at = i;
                    }
                }
            }
            if best == u32::MAX {
                break;
            }
            let rhs = syms.remove(at + 1);
            syms[at].push_str(&rhs);
        }
    }
    for sym in syms {
        if let Some(&id) = tok_to_id.get(&sym) {
            out.push(id);
            continue;
        }
        for &b in sym.as_bytes() {
            if let Some(&id) = tok_to_id.get(&byte_to_unicode[b as usize]) {
                out.push(id);
            }
        }
    }
}

/// Encodes one pre-tokenized piece using the lock-free thread-local BPE cache.
pub(crate) fn encode_piece_cached(
    tok_instance_id: u64,
    use_fast_bpe: bool,
    fast_bpe: &FastBpeTable,
    byte_to_unicode: &[String; 256],
    merge_rank: &HashMap<String, u32>,
    tok_to_id: &HashMap<String, u32>,
    piece: &[u8],
    out: &mut Vec<u32>,
) {
    if piece.is_empty() {
        return;
    }
    if use_fast_bpe && piece.len() == 1 {
        let id = fast_bpe.byte_to_id[piece[0] as usize];
        if id != NO_TOK_ID {
            out.push(id);
            return;
        }
    }

    TL_BPE.with(|cell| {
        let mut st = cell.borrow_mut();
        st.ensure_tok(tok_instance_id);

        if piece.len() <= MAX_CACHED_PIECE_LEN {
            let h = hash_bytes(piece);
            let slot_idx = (h as usize) & CACHE_MASK;
            let slot = &st.cache[slot_idx];
            if slot.hash == h && slot.piece.as_slice() == piece {
                out.extend_from_slice(&slot.ids);
                return;
            }

            let state = &mut *st;
            state.scratch_ids.clear();
            let ok = use_fast_bpe
                && fast_bpe.bpe_fast_with_ws(
                    piece,
                    &mut state.nodes,
                    &mut state.heap,
                    &mut state.scratch_ids,
                );
            if !ok {
                state.scratch_ids.clear();
                bpe_slow(
                    piece,
                    byte_to_unicode,
                    merge_rank,
                    tok_to_id,
                    &mut state.scratch_ids,
                );
            }
            out.extend_from_slice(&state.scratch_ids);

            let slot = &mut state.cache[slot_idx];
            slot.hash = h;
            slot.piece.clear();
            slot.piece.extend_from_slice(piece);
            slot.ids.clear();
            slot.ids.extend_from_slice(&state.scratch_ids);
        } else {
            let state = &mut *st;
            state.scratch_ids.clear();
            let ok = use_fast_bpe
                && fast_bpe.bpe_fast_with_ws(
                    piece,
                    &mut state.nodes,
                    &mut state.heap,
                    &mut state.scratch_ids,
                );
            if !ok {
                state.scratch_ids.clear();
                bpe_slow(
                    piece,
                    byte_to_unicode,
                    merge_rank,
                    tok_to_id,
                    &mut state.scratch_ids,
                );
            }
            out.extend_from_slice(&state.scratch_ids);
        }
    });
}
