//! Speculative drafting (Suffix Automaton, LRU LCP session pool, Cactus acceptance,
//! ThinkingBudget state machine, and SAM/SIMD-backed DRY repetition scanner).

pub mod cactus;
pub mod dry;
pub mod pool;
pub mod sam;
pub mod thinking_budget;

pub use cactus::{cactus_accept_prob, cactus_threshold, CactusAccept, CactusParams};
pub use dry::dry_scan_window;
pub use pool::{
    SuffixAcquireHandle, SuffixGate, SuffixLease, SuffixPoolStats, SuffixSessionPool, POOL_CAPACITY,
};
pub use sam::{
    sam_progression_enabled, slice_ends_with_u32, slice_eq_u32, AffSam, AffSamProposal,
    DigitVocabTable, NodeStats, SmallEdgeHash, DIGIT_VOCAB_MAX,
};
pub use thinking_budget::{
    effective_thinking_budget, reply_reserve_within, BudgetHook, BudgetPhase, CloseReason,
    ThinkingBudget, ThinkingDecision,
};
