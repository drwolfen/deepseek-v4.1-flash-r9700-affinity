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
}
