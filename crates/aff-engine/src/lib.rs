//! DeepSeek-V4 / V4.1 / DSpark / Engram runtime engine (`aff-engine`).

pub mod decode;
pub mod dspark;
pub mod load;
pub mod model;
pub mod ops_abi;
pub mod prefill;
pub mod spec_decode;
pub mod vram_ledger;

pub use model::{
    phase_rows, BlockOut, DenseWeight, DsparkWeights, EngineError, HybridCensus, LayerState,
    LayerWeights, Model, PhasePh, PhaseProfile, PrefillVision, SeqState, K_COMPRESSOR_ROT,
};
pub use ops_abi::{
    verify_gpu_ops_layout, BatchOps, CompressArgs, DenseOps, DeviceDispatchPredFn, DraftOps,
    ExpertFfnBatchFn, ExpertPreloadHintFn, IndexArgs, PosDraw, PrefillAliveFn, PrefillProgressFn,
    ResidentPredFn,
};
pub use spec_decode::{
    launch_suffix_acquire, new_spec_ema_buckets, spec_decode, Mt19937_64, SpecDecodeHost,
    SpecEmaBucket, SpecEmaBuckets, SpecEmaState, K_MAX_Q,
};
pub use vram_ledger::VramLedger;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seq_state_init_rollback_and_restore() {
        let mut m = Model::new();
        m.cfg.n_layer = 4;
        m.cfg.n_embd = 64;
        m.cfg.hc_mult = 4;
        m.cfg.sliding = 8;
        m.cfg.compress_ratios = vec![0, 0, 4, 128];
        m.cfg.v41 = false;

        let mut st = SeqState::default();
        m.init_state(&mut st, 1024);
        assert_eq!(st.layer.len(), 4);
        assert_eq!(st.hc.len(), 256);
        assert_eq!(st.layer[2].comp_rows, 1024 / 4 + 2);
        assert_eq!(st.layer[3].comp_rows, 1024 / 128 + 2);

        m.restore_state(&mut st, 20, None);
        assert_eq!(st.pos, 20);
        assert_eq!(st.layer[2].n_raw, 8);
        assert_eq!(st.layer[2].raw_head, 20 % 8);
        assert_eq!(st.layer[2].n_comp, 5);
        assert_eq!(st.layer[2].n_idx_comp, 5);

        m.rollback(&mut st, 12);
        assert_eq!(st.pos, 12);
        assert_eq!(st.layer[2].n_comp, 3);
        assert_eq!(st.layer[2].n_idx_comp, 3);
        assert_eq!(st.layer[2].raw_head, 4);
    }

    #[test]
    fn phase_profile_totals_and_rows() {
        let mut p = PhaseProfile::default();
        p.attention.t = 1.5;
        p.attention.wait = 0.25;
        p.head.t = 0.5;
        p.head.wait = 0.1;
        assert!((p.total() - 2.0).abs() < 1e-9);
        assert!((p.total_wait() - 0.35).abs() < 1e-9);
        assert_eq!(phase_rows(&p).len(), 19);
    }

    #[test]
    fn vram_ledger_constructs_and_marks_safely() {
        let mut ledger = VramLedger::new();
        ledger.begin();
        ledger.mark("dense");
        ledger.report();
        assert!(ledger.rows.is_empty());
    }

    #[test]
    fn multi_slot_engram_hash_isolation() {
        use aff_engram::{EngramConsts, EngramHash};
        use std::sync::Arc;

        let n_layer = 2u32;
        let max_ngram = 4u32;
        let n_heads = 2u32;
        let n_cols = (max_ngram - 1) * n_heads;
        let vocab = 16u32;
        let cvocab = 12u32;
        let base_primes = [7i64, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];
        let mut primes = Vec::new();
        let mut offsets = Vec::new();
        let mut rows = Vec::new();
        for l in 0..n_layer {
            let mut off = 0i64;
            for c in 0..n_cols {
                let p = base_primes[((l * n_cols + c) as usize) % base_primes.len()];
                primes.push(p);
                offsets.push(off);
                off += p;
            }
            rows.push(off as u64);
        }
        let mut mult = Vec::new();
        for l in 0..n_layer {
            for ng in 0..max_ngram {
                mult.push(10007i64 * (l as i64 + 1) + (ng as i64 + 1) * 131);
            }
        }
        let mut eng_c = EngramConsts {
            n_layer,
            max_ngram,
            n_heads,
            head_dim: 32,
            n_cols,
            vocab,
            cvocab,
            pad: 2,
            rows,
            mult,
            primes,
            prime_muls: Vec::new(),
            offsets,
            token_map: (0..vocab).map(|i| (i % cvocab) as i32).collect(),
            tables: Vec::new(),
        };
        eng_c.build_prime_muls().unwrap();
        let eng_c = Arc::new(eng_c);

        let mut m = Model::new();
        m.cfg.n_layer = 2;
        m.cfg.n_embd = 64;
        m.cfg.hc_mult = 4;
        m.cfg.sliding = 8;
        m.cfg.compress_ratios = vec![0, 0];
        m.eng_c = Some(Arc::clone(&eng_c));
        m.eng_on = true;

        let mut st_a = SeqState::default();
        let mut st_b = SeqState::default();
        m.init_state(&mut st_a, 128);
        m.init_state(&mut st_b, 128);

        let stride = (n_layer * n_cols) as usize;
        let mut out_a1 = vec![0i64; 2 * stride];
        let mut out_b1 = vec![0i64; 2 * stride];
        let mut out_a2 = vec![0i64; stride];
        let mut out_b2 = vec![0i64; stride];

        // Interleave pushes across two sequence slots.
        st_a.eng_h.push(&[3, 5], 0, &mut out_a1, None);
        st_b.eng_h.push(&[7, 9], 0, &mut out_b1, None);
        st_a.eng_h.push(&[11], 2, &mut out_a2, None);
        st_b.eng_h.push(&[13], 2, &mut out_b2, None);
        st_a.pos = 3;
        st_b.pos = 3;

        let mut ref_a = EngramHash::new(Arc::clone(&eng_c), 128);
        let mut ref_b = EngramHash::new(Arc::clone(&eng_c), 128);
        let mut ref_out_a = vec![0i64; 3 * stride];
        let mut ref_out_b = vec![0i64; 3 * stride];
        ref_a.push(&[3, 5, 11], 0, &mut ref_out_a, None);
        ref_b.push(&[7, 9, 13], 0, &mut ref_out_b, None);

        assert_eq!(out_a1, ref_out_a[..2 * stride]);
        assert_eq!(out_a2, ref_out_a[2 * stride..]);
        assert_eq!(out_b1, ref_out_b[..2 * stride]);
        assert_eq!(out_b2, ref_out_b[2 * stride..]);
        assert_ne!(out_a2, out_b2);

        // Rollback slot A without disturbing slot B.
        m.rollback(&mut st_a, 1);
        assert_eq!(st_a.eng_h.filled(), 1);
        assert_eq!(st_b.eng_h.filled(), 3);

        let mut out_a_rb = vec![0i64; stride];
        st_a.eng_h.push(&[4], 1, &mut out_a_rb, None);
        let mut ref_rb = EngramHash::new(Arc::clone(&eng_c), 128);
        let mut ref_rb_out = vec![0i64; 2 * stride];
        ref_rb.push(&[3, 4], 0, &mut ref_rb_out, None);
        assert_eq!(out_a_rb, ref_rb_out[stride..]);

        // Restore slot A and verify subsequent push matches full sequence while slot B remains intact.
        m.restore_state(&mut st_a, 2, Some(&[3, 5, 99]));
        assert_eq!(st_a.eng_h.filled(), 2);
        assert_eq!(st_b.eng_h.filled(), 3);
        let mut out_a_restored = vec![0i64; stride];
        st_a.eng_h.push(&[11], 2, &mut out_a_restored, None);
        assert_eq!(out_a_restored, ref_out_a[2 * stride..]);
    }
}
