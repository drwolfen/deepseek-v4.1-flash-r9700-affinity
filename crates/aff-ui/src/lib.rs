pub mod dashboard;
pub mod log;
pub mod sysprobe;
pub mod telemetry;
pub mod term;

pub use dashboard::{parse_ui_mode, Dashboard, UiMode};
pub use log::{
    aff_rust_log_dashboard_active, aff_rust_log_err, aff_rust_log_fatal, aff_rust_log_out,
    aff_rust_log_tok, dashboard_active, err, fatal, out, tok, Level, LogMsg,
};
pub use sysprobe::{DeviceInfo, DeviceSample, HostSample, Probe, SysProbeThread};
pub use telemetry::{
    stage_name, Bus, PhaseRow, Snapshot, Stage, K_MAX_SPEC_POS, K_TIER_POOL, K_TIER_SSD,
    K_TIER_UNKNOWN, K_TIER_VRAM,
};
pub use term::{char_width, mix, ramp, rgb, Canvas, Cell, Rgb, Terminal, ATTR_BOLD, ATTR_DIM, ATTR_UNDERLINE, K_KEEP};
