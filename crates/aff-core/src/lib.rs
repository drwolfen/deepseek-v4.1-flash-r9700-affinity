pub mod config;
pub mod cpu_dispatch;
pub mod format;
pub mod instrument;
pub mod numa;
pub mod ops;
pub mod route_trace;
pub mod vram;

pub use config::{ConfigError, ModelConfig, ScoreFunc};
pub use cpu_dispatch::{
    active_cpu_isa, cpu_isa_name, hw_max_cpu_isa, set_cpu_isa_override, CpuIsa,
};
pub use format::{
    align_up, compute_expert_layout, quant_bpw, quant_data_bytes, quant_info, quant_info_u32,
    quant_name, quant_row_scale_bytes, quant_scale_bytes, AffHeader, AffLayerDesc, AffMatrixDesc,
    AffQuant, AffQuantInfo, AffTensorEntry, ExpertGeometry, AFF_FLAG_HAS_PROFILE, AFF_FLAG_NONE,
    K_BLOCK_ALIGN, K_EXPERT_ALIGN, K_MAGIC, K_MAX_TENSOR_NAME, K_POOL_ALIGN, K_QUANT_TABLE,
    K_VERSION,
};
pub use instrument::{
    block_record, block_site_name, block_stats, block_timed, drain_count, drain_max_at,
    drain_max_ns, drain_ns, drain_ns_now, drain_slow, BlockSite, BlockStat,
};
pub use numa::{
    detect_gpu_numa_node, init_process_cpuset, mbind_bind_node, mbind_preferred_node,
    numa1_cpu_count, pin_thread_numa0, pin_thread_numa1,
};
pub use ops::{
    rope_derive, yarn_corr_dim, yarn_ramp, AttnConfig, RopeDerived, RopeParams, SamplerConfig,
    K_ATTN_BATCH, K_MAX_TOP_K, K_SPEC_TOK,
};
pub use route_trace::RouteTrace;
pub use vram::{VramElasticDeviceStatus, VramElasticStatus};
