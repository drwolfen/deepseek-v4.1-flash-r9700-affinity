//! Host expert pool, dynamic expert heat tracker, and hoisted VRAM/placement policies.

pub mod expert_heat;
pub mod host_pool;
pub mod policy;

pub use expert_heat::{
    is_v41_massive_expert, load_heat_profile, save_heat_profile, ExpertHeat, ExpertTier,
    HeatParams, HEAT_PROFILE_MAGIC,
};
pub use host_pool::{
    meminfo_bytes, pretouch_thread_count, thp_bytes_of, HostExpertPool, HostPoolError,
    HostPoolStats,
};
pub use policy::{
    build_elastic_status, compute_loan_tail_ranges, compute_startup_slab_budget,
    decide_host_pool_budget, decide_loan_admission, partition_loan_slots,
    plan_elastic_grow_device, plan_elastic_shrink_device, read_sysfs_vram,
    sort_evicted_coldest_first, wait_vram_freed_settled, ElasticDeviceSnapshot,
    ElasticGrowDecision, ElasticRefillQueue, ElasticShrinkDecision, HostPoolBudgetDecision,
    LoanAdmissionDecision, LoanAdmissionInput, LoanBand, LoanSlotState, LoanTailSpec,
    StartupBudgetInput, StartupDeviceVram, StartupSlabBudget, TtmSettleConfig, TtmSettleOutcome,
    K_DRIVER_HEADROOM_FRAC, K_LOAN_GUARD, K_LOAN_TAIL_PAD, K_TTM_SETTLE_CAP_MS,
    K_TTM_SETTLE_SLACK_BYTES, K_TTM_SETTLE_STEP_MS,
};
