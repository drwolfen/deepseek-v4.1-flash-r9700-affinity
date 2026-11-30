//! Wave-3 prefill indexer chunk metadata and short-sequence skip helpers (`attention.cpp:110-160`).

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndexerChunkMeta {
    pub chunk_pos0: u32,
    pub chunk_len: u32,
    pub total_keys: u32,
    pub kv_owner: u32,
    pub idx_owner: u32,
    pub skip_query: bool,
    pub ncomp: Vec<u32>,
    pub sub_starts: Vec<u32>,
    pub sub_lens: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexerSubChunkView<'a> {
    pub sub_idx: u32,
    pub token_start: u32,
    pub token_len: u32,
    pub kv_keys: u32,
    pub skip_query: bool,
    pub ncomp: &'a [u32],
}

#[inline]
pub fn indexer_short_seq_skip(seqused: u32, topk: u32) -> bool {
    seqused <= topk
}

#[allow(clippy::too_many_arguments)]
pub fn build_indexer_chunk_metadata(
    pos0: u32,
    chunk_len: u32,
    ratio: u32,
    n_comp_start: u32,
    n_comp_end: u32,
    kv_owner: u32,
    idx_owner: u32,
    sub_batch_size: u32,
    sparse_indexer_on: bool,
    topk: u32,
) -> IndexerChunkMeta {
    let mut meta = IndexerChunkMeta {
        chunk_pos0: pos0,
        chunk_len,
        total_keys: n_comp_end,
        kv_owner,
        idx_owner,
        skip_query: sparse_indexer_on && indexer_short_seq_skip(pos0 + chunk_len, topk),
        ncomp: Vec::with_capacity(chunk_len as usize),
        sub_starts: Vec::new(),
        sub_lens: Vec::new(),
    };

    let mut cur = n_comp_start;
    for b in 0..chunk_len {
        let pos = pos0 + b;
        if ratio != 0 && (pos + 1) % ratio == 0 && cur < n_comp_end {
            cur += 1;
        }
        meta.ncomp.push(cur);
    }

    let step = if sub_batch_size != 0 {
        sub_batch_size
    } else {
        chunk_len
    };
    if step > 0 {
        let mut g0 = 0u32;
        while g0 < chunk_len {
            let gn = step.min(chunk_len - g0);
            meta.sub_starts.push(g0);
            meta.sub_lens.push(gn);
            g0 += step;
        }
    }
    meta
}

pub fn slice_indexer_subchunk<'a>(
    meta: &'a IndexerChunkMeta,
    sub_idx: u32,
) -> IndexerSubChunkView<'a> {
    let idx = sub_idx as usize;
    if idx < meta.sub_starts.len() {
        let token_start = meta.sub_starts[idx];
        let token_len = meta.sub_lens[idx];
        let ts = token_start as usize;
        let tl = token_len as usize;
        let ncomp = if ts + tl <= meta.ncomp.len() {
            &meta.ncomp[ts..ts + tl]
        } else {
            &[]
        };
        IndexerSubChunkView {
            sub_idx,
            token_start,
            token_len,
            kv_keys: meta.total_keys,
            skip_query: meta.skip_query,
            ncomp,
        }
    } else {
        IndexerSubChunkView {
            sub_idx,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexer_chunk_meta_and_subchunk_slicing() {
        assert!(indexer_short_seq_skip(512, 512));
        assert!(!indexer_short_seq_skip(513, 512));

        let meta = build_indexer_chunk_metadata(0, 10, 4, 0, 2, 0, 1, 4, true, 512);
        assert!(meta.skip_query);
        assert_eq!(meta.ncomp, vec![0, 0, 0, 1, 1, 1, 1, 2, 2, 2]);
        assert_eq!(meta.sub_starts, vec![0, 4, 8]);
        assert_eq!(meta.sub_lens, vec![4, 4, 2]);

        let s1 = slice_indexer_subchunk(&meta, 1);
        assert_eq!(s1.token_start, 4);
        assert_eq!(s1.token_len, 4);
        assert_eq!(s1.ncomp, &[1, 1, 1, 2]);
    }
}
