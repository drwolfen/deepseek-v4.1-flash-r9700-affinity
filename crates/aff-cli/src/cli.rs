//! CLI argument parsing, environment defaults, help text, and host OS helpers for `affinity`.

use aff_core::SamplerConfig;
use aff_gpu::{AffHeatParams, AffPlacementEngineConfig, AffPlacementStrategy};
use aff_pcache::PrefixCacheOptions;
use aff_ui::{parse_ui_mode, UiMode};
use std::ffi::CString;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::Once;

pub const AFF_VERSION: &str = env!("AFF_VERSION");
pub const AFF_GIT_SHA: &str = env!("AFF_GIT_SHA");
pub const AFF_BUILD_STAMP: &str = env!("AFF_BUILD_STAMP");
pub const AFF_BUILD_ID: &str = env!("AFF_BUILD_ID");

pub fn print_build_stamp(who: &str) {
    eprintln!("[build] {who}  {AFF_BUILD_ID}  compiled {AFF_BUILD_STAMP}");
}

pub const KFD_FOREIGN_VRAM_WARN_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeignKfdUser {
    pub pid: u32,
    pub comm: String,
    pub gpu_ids: Vec<u32>,
    pub vram_bytes: u64,
    pub has_queues: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcieLinkWarning {
    pub device: String,
    pub speed: String,
    pub width: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KfdPreflightReport {
    pub gfx12_gpu_ids: Vec<u32>,
    pub foreign_users: Vec<ForeignKfdUser>,
    pub pcie_warnings: Vec<PcieLinkWarning>,
}

fn kfd_preflight_enabled() -> bool {
    match std::env::var("AFF_KFD_PREFLIGHT") {
        Ok(v) => {
            let t = v.trim();
            !(t.is_empty() || t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_owned())
}

pub fn probe_kfd_and_pcie_at(
    kfd_root: &Path,
    drm_root: &Path,
    proc_root: &Path,
    self_pid: u32,
) -> KfdPreflightReport {
    let mut report = KfdPreflightReport::default();
    let mut render_minors: Vec<u32> = Vec::new();

    if let Ok(nodes) = fs::read_dir(kfd_root.join("topology/nodes")) {
        for ent in nodes.flatten() {
            if ent.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let props_path = ent.path().join("properties");
            let Ok(props) = fs::read_to_string(&props_path) else {
                continue;
            };
            let mut is_gfx12 = false;
            let mut drm_minor: Option<u32> = None;
            let mut prop_gpu_id: Option<u32> = None;
            for line in props.lines() {
                if let Some(rest) = line.strip_prefix("gfx_target_version ") {
                    if let Ok(ver) = rest.trim().parse::<u64>() {
                        if (120_000..121_000).contains(&ver) {
                            is_gfx12 = true;
                        }
                    }
                } else if let Some(rest) = line.strip_prefix("drm_render_minor ") {
                    if let Ok(m) = rest.trim().parse::<u32>() {
                        if m > 0 {
                            drm_minor = Some(m);
                        }
                    }
                } else if let Some(rest) = line.strip_prefix("gpu_id ") {
                    if let Ok(g) = rest.trim().parse::<u32>() {
                        if g > 0 {
                            prop_gpu_id = Some(g);
                        }
                    }
                }
            }
            if !is_gfx12 {
                continue;
            }
            let gpu_id = read_trimmed(&ent.path().join("gpu_id"))
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&g| g > 0)
                .or(prop_gpu_id);
            if let Some(gid) = gpu_id {
                if !report.gfx12_gpu_ids.contains(&gid) {
                    report.gfx12_gpu_ids.push(gid);
                }
            }
            if let Some(m) = drm_minor {
                if !render_minors.contains(&m) {
                    render_minors.push(m);
                }
            }
        }
    }

    if !report.gfx12_gpu_ids.is_empty() {
        if let Ok(procs) = fs::read_dir(kfd_root.join("proc")) {
            for ent in procs.flatten() {
                let pid_str = ent.file_name().to_string_lossy().into_owned();
                let Ok(pid) = pid_str.parse::<u32>() else {
                    continue;
                };
                if pid == self_pid {
                    continue;
                }
                let mut queue_gpus: Vec<u32> = Vec::new();
                if let Ok(queues) = fs::read_dir(ent.path().join("queues")) {
                    for q in queues.flatten() {
                        if let Some(gid) = read_trimmed(&q.path().join("gpuid"))
                            .and_then(|s| s.parse::<u32>().ok())
                        {
                            queue_gpus.push(gid);
                        }
                    }
                }
                let mut hit_gpus = Vec::new();
                let mut total_vram = 0u64;
                let mut any_queues = false;
                for &gid in &report.gfx12_gpu_ids {
                    let has_q = queue_gpus.contains(&gid);
                    let vram = read_trimmed(&ent.path().join(format!("vram_{gid}")))
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                    if has_q || vram > KFD_FOREIGN_VRAM_WARN_BYTES {
                        hit_gpus.push(gid);
                        total_vram = total_vram.saturating_add(vram);
                        any_queues |= has_q;
                    }
                }
                if !hit_gpus.is_empty() {
                    let comm = read_trimmed(&proc_root.join(pid_str).join("comm"))
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "unknown".into());
                    report.foreign_users.push(ForeignKfdUser {
                        pid,
                        comm,
                        gpu_ids: hit_gpus,
                        vram_bytes: total_vram,
                        has_queues: any_queues,
                    });
                }
            }
        }
    }

    let mut drm_candidates: Vec<String> = render_minors
        .iter()
        .map(|m| format!("renderD{m}"))
        .collect();
    if drm_candidates.is_empty() {
        if let Ok(entries) = fs::read_dir(drm_root) {
            for ent in entries.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                if name.starts_with("renderD") {
                    drm_candidates.push(name);
                }
            }
        }
    }
    drm_candidates.sort();
    for dev_name in drm_candidates {
        let dev_dir = drm_root.join(&dev_name).join("device");
        let Some(width) =
            read_trimmed(&dev_dir.join("current_link_width")).and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if width > 0 && width < 16 {
            let speed = read_trimmed(&dev_dir.join("current_link_speed"))
                .unwrap_or_else(|| "unknown".into());
            report.pcie_warnings.push(PcieLinkWarning {
                device: dev_name,
                speed,
                width,
            });
        }
    }

    report
}

/// Runs lightweight read-only KFD foreign-process and PCIe link diagnostics once per process.
pub fn run_kfd_preflight_probe() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        if !kfd_preflight_enabled() {
            return;
        }
        let report = probe_kfd_and_pcie_at(
            Path::new("/sys/class/kfd/kfd"),
            Path::new("/sys/class/drm"),
            Path::new("/proc"),
            std::process::id(),
        );
        for u in &report.foreign_users {
            let gpus: Vec<String> = u.gpu_ids.iter().map(u32::to_string).collect();
            let vram_mib = u.vram_bytes / (1024 * 1024);
            eprintln!(
                "[kfd-preflight] warning: foreign pid {} ({}) holds {} MiB VRAM / queues={} on gfx12 gpu_id(s) [{}]",
                u.pid,
                u.comm,
                vram_mib,
                u.has_queues,
                gpus.join(",")
            );
        }
        for w in &report.pcie_warnings {
            eprintln!(
                "[kfd-preflight] note: {} PCIe link width x{} (< x16) at {}",
                w.device, w.width, w.speed
            );
        }
    });
}

/// On RDNA4 (gfx12xx), limits HIP to 1 normal hardware queue per priority unless overridden.
pub fn apply_gfx12_hw_queue_workaround() -> bool {
    run_kfd_preflight_probe();
    if std::env::var_os("GPU_MAX_HW_QUEUES").is_some() {
        return false;
    }
    if let Ok(keep) = std::env::var("AFF_KEEP_HW_QUEUES") {
        if !keep.is_empty() && keep != "0" {
            return false;
        }
    }
    let Ok(entries) = fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else {
        return false;
    };
    let mut is_gfx12 = false;
    for ent in entries.flatten() {
        let name = ent.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let prop_path = ent.path().join("properties");
        if let Ok(text) = fs::read_to_string(&prop_path) {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("gfx_target_version ") {
                    if let Ok(ver) = rest.trim().parse::<u64>() {
                        if (120_000..121_000).contains(&ver) {
                            is_gfx12 = true;
                            break;
                        }
                    }
                }
            }
        }
        if is_gfx12 {
            break;
        }
    }
    if !is_gfx12 {
        return false;
    }
    let key = CString::new("GPU_MAX_HW_QUEUES").unwrap();
    let val = CString::new("1").unwrap();
    unsafe { libc::setenv(key.as_ptr(), val.as_ptr(), 0) == 0 }
}

pub fn peak_rss_gib() -> f64 {
    let Ok(text) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return (kb as f64) / 1_048_576.0;
        }
    }
    0.0
}

pub fn meminfo_gib(key: &str) -> f64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return 0.0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            return kb / 1_048_576.0;
        }
    }
    0.0
}

pub fn memavailable_bytes() -> u64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

pub fn drop_ext(p: &str) -> String {
    let slash = p.rfind('/');
    let dot = p.rfind('.');
    match (dot, slash) {
        (Some(d), Some(s)) if d > s => p[..d].to_string(),
        (Some(d), None) => p[..d].to_string(),
        _ => p.to_string(),
    }
}

pub fn parse_u32_csv(s: &str) -> Vec<u32> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split(',')
        .map(|part| part.trim().parse::<u32>().unwrap_or(0))
        .collect()
}

pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub fn statvfs_free_bytes(dir: &str) -> Option<u64> {
    let cdir = CString::new(dir).ok()?;
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(cdir.as_ptr(), &mut vfs) } == 0 {
        Some((vfs.f_bavail as u64).saturating_mul(vfs.f_frsize as u64))
    } else {
        None
    }
}

pub fn load_expert_profile(path: &str) -> Result<Vec<f32>, String> {
    let mut f = File::open(path).map_err(|_| "cannot open".to_string())?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr)
        .map_err(|_| "truncated header".to_string())?;
    if &hdr[..8] != b"affprof1" {
        return Err("not a aff-profile file (bad magic)".into());
    }
    let n_layer = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let n_expert = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let n = n_layer.saturating_mul(n_expert);
    if n == 0 {
        return Err("zero-sized profile".into());
    }
    let mut raw = vec![0u8; n * 4];
    f.read_exact(&mut raw)
        .map_err(|_| "truncated body".to_string())?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub fn pcache_fingerprint(
    kv_dtype: u64,
    n_layer: u32,
    n_stage: u32,
    head_dim: u32,
    rope_dim: u32,
    sliding: u32,
    n_head: u32,
    index_head_dim: u32,
    max_kv_positions: u64,
    block_tokens: u32,
    model_file_size: u64,
    ratios: &[u32],
) -> u64 {
    let mut fp = 1469598103934665603u64;
    let mut mix = |v: u64| {
        for b in v.to_le_bytes() {
            fp ^= b as u64;
            fp = fp.wrapping_mul(1099511628211u64);
        }
    };
    mix(kv_dtype);
    mix(n_layer as u64);
    mix(n_stage as u64);
    mix(head_dim as u64);
    mix(rope_dim as u64);
    mix(sliding as u64);
    mix(n_head as u64);
    mix(index_head_dim as u64);
    mix(max_kv_positions);
    mix(block_tokens as u64);
    mix(model_file_size);
    for &r in ratios {
        mix(r as u64);
    }
    fp
}

pub const HELP_TEXT: &str = "\
affinity — hybrid CPU+GPU MoE inference

Model and memory
  -m, --model FILE            .aff model container (required)
      --tokenizer FILE        tokenizer.json
      --raw-completions       raw text /v1/completions with ignore_eos and cache usage
      --dspark on|off         speculative decode via the DSpark draft (default on). Off
                              runs the same block verify one token wide and does not load
                              the draft, handing its VRAM back to the routed experts. The
                              arms differ in residency and in head kernel, so the text
                              moves between them.
      --dspark-model FILE     draft container (default <model>.dspark.aff)
      --dspark-placement T    where the draft's experts live: vram (default) or ram. `ram`
                              pools the slab and streams it over PCIe through the same GEMM
                              the target's non-resident experts use, handing the VRAM to
                              the target's slab. It is a trade, not a saving: the draft
                              reads its experts several times a block, so what it streams
                              can cost more than the VRAM it hands back.
      --dspark-vram-experts N keep N draft experts in VRAM (0 = all under vram) and pool the
                              remainder in host RAM.
      --gpu-mib M             cap on VRAM per card for the expert slabs. The default is
                              larger than any card, so free VRAM is what binds; lower it
                              only to leave room for something else on the card.
      --host-pool-mib M       RAM held for the non-VRAM experts; 0 disables the pool and
                              reads the mapping instead (default: from MemAvailable)
      --gpu-headroom-mib M    VRAM a card the expert slab leaves alone; 0 (default)
                              derives it from the card. Too small and the slab's own
                              allocation fails -- free VRAM and one contiguous block of
                              that size are not the same quantity.
      --host-pool-reserve-mib M  RAM left free when auto-sizing (default 1536). Every
                              MiB of it is a MiB the expert pool does not get, and what
                              does not fit the pool falls to the SSD tier. Raise it to
                              share the machine with other work.
                              A layer holding even one expert on the SSD tier reverts to
                              the HOST dispatch and the drain behind it, so a small
                              shortfall can cost a large share of the device-built
                              dispatch. The pool says how short it is at load.
      --gpus N                GPUs to run across (default 0 = every supported card).
                              HIP_VISIBLE_DEVICES chooses WHICH; this takes a prefix.
      --kv-size N             KV cache positions (default 1048576, the model's maximum).
                              Address space, not VRAM — the cache is backed lazily, so
                              lowering this does not buy residency. --kv-commit does.
      --slots N               independent sequences to hold device state for (default 1).
                              --kv-size is PER SLOT, so N slots cost N times the KV and
                              the budget is TOTAL positions: 4 slots of 128K costs what
                              one slot of 512K does. Above 1 requires --kv-commit ==
                              --kv-size (a slot is fully backed; the grower is per-
                              sequence and does not run).
      --kv-commit N           positions BACKED with VRAM at load (default 65536). The
                              rest of --kv-size costs no VRAM until the sequence reaches
                              it, and the difference goes to the expert slab: 621 more
                              resident experts, worth 11.5% of decode cold and 3.7%
                              once placement has converged.
      --kv-margin N           positions the grower keeps backed ahead of the sequence
                              (default 16384). It runs on its own thread, never on the
                              dispatch path.

Prefix cache
      --prefix-cache-dir D    keep the attention state for served prefixes under D, on the
                              SSD. Off unless given. An agent session re-sends its whole
                              transcript every turn, and without this the engine re-prefills
                              every earlier turn every time. D must be on a filesystem that
                              supports O_DIRECT.
      --prefix-cache-gib N    how much of D to use. The default sizes itself from the free
                              space on D and caps at 64. Blocks are shared between
                              conversations; checkpoints are not, and take a quarter.
      --prefix-cache-block N  tokens a block (default 512). Must divide evenly by the
                              largest compress ratio. Larger reads faster and shares less.
      --persistent-prefix-cache
                              keep the store across restarts. Without it the files are
                              unlinked at startup and the space returns when the process
                              exits, however it exits. NOTE that a persistent store holds
                              conversation content on disk, unencrypted, until it is
                              evicted.
      --prefix-cache-verify   print a hash of the attention state once each prompt is in.
                              Two runs of the same conversation must print the same hash
                              whether the state was prefilled or restored. Reads the whole
                              live cache off the cards, so it is a check and not a mode to
                              serve in.

Serving
      --host ADDR             bind address (default 127.0.0.1)
      --port N                bind port (default 8080)
      --max-tokens-floor N    raise a request's max_tokens to at least N (default
                              256000, 0 honours the caller). Reasoning and answer share
                              one budget, so a client that hardcodes a small max_tokens
                              gets a truncated reasoning block and no answer.
      --thinking-reply-reserve N
                              tokens reserved for the final reply before force-closing
                              </think> (default 4096, env AFF_THINK_REPLY_RESERVE; 0 off)
      --think-max-frac F      cap thinking budget to floor(max_tokens * F) when
                              max_tokens >= 128 (default 0.75, clamped <= 0.95, env
                              AFF_THINK_MAX_FRAC; 0 off)
      --thinking-loop-repeats N
                              force-close </think> after N repeats of a 64-tok span
                              (default 3, env AFF_THINK_LOOP_REPEATS; 0 off)
      --thinking-freeze-breaker 0|1
                              close </think> on low-diversity newline churn after 512
                              thinking tokens (default 1, env AFF_THINK_FREEZE_BREAKER)
      --think-hesitation-max-ngram-repeat N
                              force-close </think> after N repeats of a 4-gram in a
                              256-token window after 384 thinking tokens (default 3, env
                              AFF_THINK_HESITATION_MAX_NGRAM_REPEAT; 0 off)

One-shot generation
  -p, --prompt TEXT           generate once to stdout instead of serving
      --prompt-file F         read the prompt from F; needed past ~30K tokens, where
                              -p \"$(cat F)\" dies on ARG_MAX
  -n, --n-predict N           tokens to generate (default 32)
      --ignore-eos            keep generating past EOS, so -n N really is N tokens
      --no-echo               do not echo the prompt
      --ui auto|dash|plain    the live dashboard: devices, throughput, acceptance, the
                              expert plane and where the time goes, redrawn in place.
                              `auto` draws it when stdout is a terminal and prints the
                              ordinary line output when it is not, so a piped or scripted
                              run is unchanged. `dash` fails rather than downgrade.
                              Keys: 1-4 or tab switch the lower pane, q stops after the
                              current block.
      --temp F                sampling temperature (default 0, greedy). Greedy is
                              reproducible but degenerates, and it changes which experts
                              route — take throughput and acceptance figures at real
                              settings with --seed instead.
      --top-k N               keep only the N highest-probability tokens (0 = off)
      --top-p F               nucleus sampling threshold (default 1.0)
      --min-p F               keep tokens scoring at least F times the top (default 0)
      --seed N                RNG seed. Reproducible only under --placement-strategy
                              static: the mover changes residency, and residency sets the
                              summation order.

Performance
      --prefill-chunk-size N  tokens per batched prefill chunk (auto up to 8192, max 8192, 0 = off),
                              rounded up to a multiple of 128. Bigger amortises the
                              routed experts further but leaves fewer of them resident.
      --placement-strategy S  routed-expert placement: heat (default; LFU with decay,
                              promotes the hottest pooled expert), demand (promotes one
                              the dispatch just streamed) or static (nothing moves, the
                              control arm). Demand cuts misses a dispatch but spends more
                              link doing it: a swap costs two shards and a miss costs one.
      --placement-moves N     swaps started per layer dispatch (default 8; above 8 the
                              guard binds before the budget does)
      --placement-decay F     heat decay per dispatch (default 0.98, env AFF_PLC_DECAY)
      --placement-hysteresis F  promote only at this heat ratio (default 1.25)
      --placement-min-gain F  ...and by at least this many activations (default 1.5).
                              Link traffic is U-shaped in this and the default is near the
                              bottom; raising it moves more bytes, not fewer.
      --placement-lead N      hold the host within N layer dispatches of the cards
                              (default 2; 0 = unbounded). A freed slot returns to the free
                              list only when its quarantine event signals, and that event
                              is on the compute stream — so an unbounded lead means the
                              mover runs out of slots to move into and issues a quarter of
                              what it should. Worth 2.6-28.6% of decode. Decode only.
      --placement-shadow N    spare slab slots for in-flight promotions (default 32),
                              taken from free VRAM rather than from residency
      --keepalive-us U        per-card heartbeat interval; 0 = off (default). See
                              src/gpu/keepalive.h
      --pin-numa0 0|1         pin dispatch/HTTP/worker threads to NUMA node 0 when the
                              allowed CPU mask intersects node 0 (default 1, env
                              AFF_PIN_NUMA0)
      --vram-elastic          allocate expert slabs in VirtualSpan segments for POST /v1/vram
                              hot resize (requires full host pool, env AFF_VRAM_ELASTIC=1)
      --vram-segment-mib N    segment size in MiB for --vram-elastic (min 64, default 512)

Diagnostics
      --prefill-reps N        re-run the prefill N times in ONE process and report the
                              median and spread, discarding the first as warm-up. Timing
                              one prefill behind the cold load folds the load's own
                              variance into the result; this takes the load out.
                              THE PLACEMENT ENGINE CONVERGES ACROSS REPS, so a
                              one-prefill-per-process number is a COLD-placement number
                              and understates a long-lived server. Quote the plateau.
                              Prints a logits checksum per rep: constant under
                              --placement-strategy static (the reset is complete), and
                              drifting under heat (the mover is working).
      --prefill-alt FILE      rotate a second prompt through --prefill-reps, so
                              convergence is measured against a union of two expert sets
                              rather than the single set one prompt converges onto.
      --route-trace FILE      record every layer dispatch: the router's selection and the
                              experts placement had to stream. Off the hot path, ~1 MB per
                              512 tokens. The record format is documented at the top of
                              src/engine/route_trace.h.
                              Forces the HOST-built dispatch, since it records host-side
                              facts, so its tok/s is not the shipping rate.
      --expert-profile FILE   use this expert-popularity profile instead of the
                              container's, for both the VRAM slab and the host pool.
                              A magic, two dimensions, then n_layer*n_expert float32,
                              layer-major. The container's own is derived from the
                              imatrix, which ranks weights by importance rather than by
                              how often the router picks them.
      --placement-save FILE   persist the placement engine's learned heat plane to FILE (the
                              same aff-profile format) periodically while serving and at
                              exit. On the next boot, if no --expert-profile is given and
                              FILE exists, it is loaded back as the profile AND seeds the
                              engine, so a restart resumes learned placement instead of
                              re-learning from zero. See --placement-save-secs.
      --placement-save-secs N seconds between periodic saves while serving (default 30)
      --dump-logits K         print the top-K logits after --tokens and exit
      --tokens a,b,c          explicit token ids for --dump-logits
      --logits-out FILE       also write the full float32 logit vector
      --dump-tokens           print the token ids for -p and exit (feeds --tokens)
      --force-tokens a,b,c    decode these ids instead of the sampler's, cycling as
                              needed. Decode speed depends on which experts each token
                              routes to, so two builds that generate different text report
                              different tok/s for reasons unrelated to either.
      --no-routed-experts     zero the routed experts to isolate the dense path. THE
                              OUTPUT IS NOT THE MODEL'S — most of the FFN is gone.
      --candidate-topk-blocks B  override the candidate pre-filter's block budget. Oracle
                              use only, and the same reason as --index-topk: the shipped
                              2048 blocks of 8 keep EVERY block below 16,384 compressed
                              positions, so nothing short enough to iterate on exercises
                              level two at all. Lowering it moves the same code path into
                              range. 0 leaves the container's value alone.
      --engram FILE           the n-gram hash constants, from tools/v41/engram_prep.py.
      --engram-tables DIR     the checkpoint whose shards hold the tables (91.6 GiB a
                              layer, mmapped and demand-paged, never read whole).
                              Both are needed together; without them a V4.1 model runs
                              with layers 1 and 14 contributing nothing, which is not the
                              released model.
      --index-topk K          override the indexer's top-k. Oracle use only: the shipped
                              512 needs ~2048 positions before the indexer engages, which
                              no numpy reference reaches. Pass the same K to
                              ref_forward.py --index-topk or the comparison is meaningless.
      --max-layers N          stop after N layers; pairs with ref_forward.py --layers.
                              THE OUTPUT IS NOT THE MODEL'S — a truncated network is
                              fluent and wrong.

Environment
      AFF_PROFILE=1           print the per-phase breakdown for prefill and decode
      AFF_BLOCK=1             print the host blocking table alone, without AFF_PROFILE's
                              readback (which would force the drain it measures)
      AFF_FORCE_RESIDENT=1    restrict routing to VRAM-resident experts. The output is
                              wrong on purpose; this measures the all-resident ceiling.
      AFF_TRACE=dense[,events][,deep][,sync][,evsync]  per-entry-point device timing
      AFF_MOVER_DUP=K         re-issue each mover shard copy K times (default 1). Same
                              placement decisions and same text, K times the mover's link
                              bytes — which is how what a move costs gets measured
                              without changing what the engine decides.
      AFF_MOVER_DUP_DIR=both|h2d|d2h   which direction AFF_MOVER_DUP duplicates (default
                              both). Promotions read host RAM, demotions write it;
                              duplicating both at once measures their sum and cannot say
                              whether the two directions share one PCIe budget.
      AFF_LOGICAL_RANKS=N     run N tensor-parallel ranks over however many cards are
                              present, dealt round-robin. A CORRECTNESS harness for
                              rank counts the machine cannot supply — the ranks then
                              share a card, so timings from it mean nothing, and each
                              still pays its own VRAM. Needs GPU_MAX_HW_QUEUES above
                              the ranks-per-card, or the collective deadlocks.
      AFF_XRANK_INJECT=N      perturb one rank's cross-rank digest at sample N, so the
                              check that compares the two cards against each other can be
                              shown to fire. A check reporting zero checks is a failed
                              check.
      AFF_PIN_NUMA0=0|1       pin dispatch/HTTP/worker threads to NUMA node 0 (default 1)
      AFF_ENGRAM_ASYNC_DEC=0|1  overlap tail Engram layer gathers on decode blocks
                              (live >= 1) during layers 0..13 GPU execution (default 1)

Serves /v1/chat/completions, /v1/completions and /v1/models.
";

#[inline]
pub fn normalize_think_max_frac(frac: f32) -> f32 {
    if !frac.is_finite() || frac <= 0.0 {
        0.0
    } else {
        frac.min(0.95)
    }
}

#[derive(Clone, Debug)]
pub struct CliArgs {
    pub model_path: String,
    pub tok_path: String,
    pub dspark_path: String,
    pub host: String,
    pub port: u16,
    pub dspark_on: bool,
    pub dspark_ram: bool,
    pub dspark_vram_experts: u32,
    pub gpu_budget_mib: f64,
    pub host_pool_mib: f64,
    pub host_pool_reserve_mib: f64,
    pub gpu_headroom_mib: f64,
    pub keepalive_us: f64,
    pub gpu_count: usize,
    pub slots: u32,
    pub max_kv_positions: u64,
    pub kv_commit_positions: u64,
    pub kv_margin_positions: u64,
    pub max_tokens_floor: u32,
    pub pcache: PrefixCacheOptions,
    pub pcache_verify: bool,
    pub prompt: String,
    pub one_shot: bool,
    pub n_predict: i32,
    pub dump_topk: i32,
    pub token_list: String,
    pub force_list: String,
    pub no_routed: bool,
    pub ignore_eos: bool,
    pub raw_completions: bool,
    pub sample_cfg: SamplerConfig,
    pub sampling_set: bool,
    pub logits_out: String,
    pub kl_eval_mode: bool,
    pub kl_corpus_path: String,
    pub kl_out_bin: String,
    pub index_topk: u32,
    pub max_layers: u32,
    pub cand_topk_blocks: u32,
    pub engram_file: Option<String>,
    pub engram_dir: Option<String>,
    pub dump_tokens: bool,
    pub prefill_chunk: u32,
    pub prefill_chunk_set: bool,
    pub echo_prompt: bool,
    pub ui_mode: UiMode,
    pub pcfg: AffPlacementEngineConfig,
    pub placement_shadow: u32,
    pub placement_shadow_set: bool,
    pub route_trace_path: String,
    pub expert_profile_path: String,
    pub placement_save_path: String,
    pub placement_save_secs: u32,
    pub prefill_reps: u32,
    pub prefill_alt: String,
    pub calibrate_tokens_path: String,
    pub calibrate_chunk_size: u32,
    pub calibrate_max_chunks: u32,
    pub imatrix_out_path: String,
    pub imatrix_in_path: String,
    pub imatrix_save_chunks: u32,
    pub vram_elastic: bool,
    pub vram_segment_mib: usize,
    pub default_effort: i32,
    pub think_reply_reserve: i32,
    pub think_max_frac: f32,
    pub think_loop_repeats: i32,
    pub think_freeze_breaker: bool,
    pub think_hesitation_max_ngram_repeat: i32,
}

impl Default for CliArgs {
    fn default() -> Self {
        let mut sample_cfg = SamplerConfig::default();
        sample_cfg.temperature = 0.0;

        let decay = std::env::var("AFF_PLC_DECAY")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.98);
        let max_block_credit = std::env::var("AFF_PLC_MAX_BLOCK_CREDIT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let cooldown_steps = std::env::var("AFF_PLC_COOLDOWN")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let pcfg = AffPlacementEngineConfig {
            strategy: AffPlacementStrategy::Heat as u8,
            moves_per_tick: 8,
            max_lead_blocks: 2,
            heat: AffHeatParams {
                decay,
                hysteresis: 1.25,
                min_gain: 1.5,
                warmup_ticks: 0,
                max_block_credit,
                cooldown_steps,
            },
        };

        let vram_elastic = std::env::var("AFF_VRAM_ELASTIC")
            .ok()
            .is_some_and(|v| !v.is_empty() && v != "0");
        let vram_segment_mib = std::env::var("AFF_VRAM_SEGMENT_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(512);
        let think_reply_reserve = std::env::var("AFF_THINK_REPLY_RESERVE")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map(|v| v.max(0))
            .unwrap_or(4096);
        let think_max_frac = std::env::var("AFF_THINK_MAX_FRAC")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .map(normalize_think_max_frac)
            .unwrap_or(0.75);
        let think_loop_repeats = std::env::var("AFF_THINK_LOOP_REPEATS")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map(|v| v.max(0))
            .unwrap_or(3);
        let think_freeze_breaker = std::env::var("AFF_THINK_FREEZE_BREAKER")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map(|v| v != 0)
            .unwrap_or(true);
        let think_hesitation_max_ngram_repeat =
            std::env::var("AFF_THINK_HESITATION_MAX_NGRAM_REPEAT")
                .ok()
                .and_then(|v| v.trim().parse::<i32>().ok())
                .map(|v| v.max(0))
                .unwrap_or(3);

        Self {
            model_path: String::new(),
            tok_path: String::new(),
            dspark_path: String::new(),
            host: "127.0.0.1".into(),
            port: 8080,
            dspark_on: true,
            dspark_ram: false,
            dspark_vram_experts: 0,
            gpu_budget_mib: 1_048_576.0,
            host_pool_mib: -1.0,
            host_pool_reserve_mib: 1536.0,
            gpu_headroom_mib: 0.0,
            keepalive_us: 0.0,
            gpu_count: 0,
            slots: 1,
            max_kv_positions: 1_048_576,
            kv_commit_positions: 65_536,
            kv_margin_positions: 16_384,
            max_tokens_floor: 256_000,
            pcache: PrefixCacheOptions::default(),
            pcache_verify: false,
            prompt: String::new(),
            one_shot: false,
            n_predict: 32,
            dump_topk: 0,
            token_list: String::new(),
            force_list: String::new(),
            no_routed: false,
            ignore_eos: false,
            raw_completions: false,
            sample_cfg,
            sampling_set: false,
            logits_out: String::new(),
            kl_eval_mode: false,
            kl_corpus_path: String::new(),
            kl_out_bin: String::new(),
            index_topk: 0,
            max_layers: 0,
            cand_topk_blocks: 0,
            engram_file: None,
            engram_dir: None,
            dump_tokens: false,
            prefill_chunk: 1408,
            prefill_chunk_set: false,
            echo_prompt: true,
            ui_mode: UiMode::Auto,
            pcfg,
            placement_shadow: 32,
            placement_shadow_set: false,
            route_trace_path: String::new(),
            expert_profile_path: String::new(),
            placement_save_path: String::new(),
            placement_save_secs: 30,
            prefill_reps: 1,
            prefill_alt: String::new(),
            calibrate_tokens_path: String::new(),
            calibrate_chunk_size: 4096,
            calibrate_max_chunks: 0,
            imatrix_out_path: String::new(),
            imatrix_in_path: String::new(),
            imatrix_save_chunks: 100,
            vram_elastic,
            vram_segment_mib,
            default_effort: 75,
            think_reply_reserve,
            think_max_frac,
            think_loop_repeats,
            think_freeze_breaker,
            think_hesitation_max_ngram_repeat,
        }
    }
}

pub enum ParseOutcome {
    Ok(CliArgs),
    Help,
    Error(i32, String),
}

pub fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> ParseOutcome {
    let argv: Vec<String> = iter.into_iter().collect();
    let mut cfg = CliArgs::default();
    let mut i = 1usize;

    let parse_u64 = |s: &str| s.trim().parse::<u64>().unwrap_or(0);
    let parse_u32 = |s: &str| s.trim().parse::<u32>().unwrap_or(0);
    let parse_i32 = |s: &str| s.trim().parse::<i32>().unwrap_or(0);
    let parse_f32 = |s: &str| s.trim().parse::<f32>().unwrap_or(0.0);
    let parse_f64 = |s: &str| s.trim().parse::<f64>().unwrap_or(0.0);

    while i < argv.len() {
        let a = argv[i].as_str();
        macro_rules! nxt {
            () => {{
                i += 1;
                argv.get(i).map(String::as_str).unwrap_or("")
            }};
        }
        match a {
            "-m" | "--model" => cfg.model_path = nxt!().to_string(),
            "--tokenizer" => cfg.tok_path = nxt!().to_string(),
            "--host" => cfg.host = nxt!().to_string(),
            "--port" => cfg.port = parse_u32(nxt!()) as u16,
            "--max-tokens-floor" => cfg.max_tokens_floor = parse_u32(nxt!()),
            "--default-effort" => cfg.default_effort = parse_i32(nxt!()).clamp(1, 100),
            "--thinking-reply-reserve" => cfg.think_reply_reserve = parse_i32(nxt!()).max(0),
            "--think-max-frac" => cfg.think_max_frac = normalize_think_max_frac(parse_f32(nxt!())),
            "--thinking-loop-repeats" => cfg.think_loop_repeats = parse_i32(nxt!()).max(0),
            "--thinking-freeze-breaker" => cfg.think_freeze_breaker = parse_i32(nxt!()) != 0,
            "--think-hesitation-max-ngram-repeat" => {
                cfg.think_hesitation_max_ngram_repeat = parse_i32(nxt!()).max(0);
            }
            "-p" | "--prompt" => {
                cfg.prompt = nxt!().to_string();
                cfg.one_shot = true;
            }
            "--temp" => {
                cfg.sample_cfg.temperature = parse_f32(nxt!());
                cfg.sampling_set = true;
            }
            "--top-k" => {
                cfg.sample_cfg.top_k = parse_u32(nxt!());
                cfg.sampling_set = true;
            }
            "--top-p" => {
                cfg.sample_cfg.top_p = parse_f32(nxt!());
                cfg.sampling_set = true;
            }
            "--min-p" => {
                cfg.sample_cfg.min_p = parse_f32(nxt!());
                cfg.sampling_set = true;
            }
            "--repeat-penalty" => {
                cfg.sample_cfg.repeat_penalty = parse_f32(nxt!());
                cfg.sampling_set = true;
            }
            "--repeat-last-n" => {
                cfg.sample_cfg.repeat_last_n = parse_u32(nxt!());
                cfg.sampling_set = true;
            }
            "--dry-delta" => {
                cfg.sample_cfg.dry_delta = parse_f32(nxt!());
                cfg.sampling_set = true;
            }
            "--dry-ngram" => {
                cfg.sample_cfg.dry_ngram = parse_u32(nxt!());
                cfg.sampling_set = true;
            }
            "--dry-window" => {
                cfg.sample_cfg.dry_window = parse_u32(nxt!());
                cfg.sampling_set = true;
            }
            "--dry-min-repeats" => {
                cfg.sample_cfg.dry_min_repeats = parse_u32(nxt!());
                cfg.sampling_set = true;
            }
            "--seed" => {
                cfg.sample_cfg.seed = parse_u64(nxt!());
                cfg.sampling_set = true;
            }
            "--prompt-file" => {
                let pf = nxt!();
                match fs::read_to_string(Path::new(pf)) {
                    Ok(buf) => {
                        cfg.prompt = buf;
                        cfg.one_shot = true;
                    }
                    Err(_) => {
                        return ParseOutcome::Error(1, format!("cannot open prompt file {pf}\n"));
                    }
                }
            }
            "-n" | "--n-predict" => cfg.n_predict = parse_i32(nxt!()),
            "--dump-logits" => cfg.dump_topk = parse_i32(nxt!()),
            "--tokens" => cfg.token_list = nxt!().to_string(),
            "--force-tokens" => cfg.force_list = nxt!().to_string(),
            "--no-routed-experts" => cfg.no_routed = true,
            "--ignore-eos" => cfg.ignore_eos = true,
            "--raw-completions" => cfg.raw_completions = true,
            "--gpu-mib" => cfg.gpu_budget_mib = parse_f64(nxt!()),
            "--host-pool-mib" => cfg.host_pool_mib = parse_f64(nxt!()),
            "--dspark" => {
                let v = nxt!();
                match v {
                    "on" => cfg.dspark_on = true,
                    "off" => cfg.dspark_on = false,
                    _ => {
                        return ParseOutcome::Error(
                            2,
                            format!(
                                "unknown --dspark '{v}' (want on or off; the container path is --dspark-model)\n"
                            ),
                        );
                    }
                }
            }
            "--dspark-model" => cfg.dspark_path = nxt!().to_string(),
            "--dspark-placement" => {
                let v = nxt!();
                match v {
                    "ram" => cfg.dspark_ram = true,
                    "vram" => cfg.dspark_ram = false,
                    _ => {
                        return ParseOutcome::Error(
                            2,
                            format!("unknown --dspark-placement '{v}' (want ram or vram)\n"),
                        );
                    }
                }
            }
            "--dspark-vram-experts" => cfg.dspark_vram_experts = parse_u32(nxt!()),
            "--host-pool-reserve-mib" => cfg.host_pool_reserve_mib = parse_f64(nxt!()),
            "--gpu-headroom-mib" => cfg.gpu_headroom_mib = parse_f64(nxt!()),
            "--keepalive-us" => cfg.keepalive_us = parse_f64(nxt!()),
            "--gpus" => cfg.gpu_count = parse_u64(nxt!()) as usize,
            "--slots" => cfg.slots = parse_u32(nxt!()),
            "--kv-size" => cfg.max_kv_positions = parse_u64(nxt!()),
            "--kv-commit" => cfg.kv_commit_positions = parse_u64(nxt!()),
            "--kv-margin" => cfg.kv_margin_positions = parse_u64(nxt!()),
            "--prefix-cache-dir" => cfg.pcache.dir = nxt!().to_string(),
            "--prefix-cache-gib" => {
                cfg.pcache.budget_bytes = (parse_f64(nxt!()) * 1_073_741_824.0) as u64;
            }
            "--prefix-cache-block" => cfg.pcache.block_tokens = parse_u32(nxt!()),
            "--persistent-prefix-cache" => cfg.pcache.persistent = true,
            "--prefix-cache-verify" => cfg.pcache_verify = true,
            "--logits-out" => cfg.logits_out = nxt!().to_string(),
            "--kl-eval" => {
                cfg.kl_corpus_path = nxt!().to_string();
                cfg.kl_out_bin = nxt!().to_string();
                cfg.kl_eval_mode = true;
                cfg.one_shot = true;
            }
            "--engram" => cfg.engram_file = Some(nxt!().to_string()),
            "--engram-tables" => cfg.engram_dir = Some(nxt!().to_string()),
            "--index-topk" => cfg.index_topk = parse_u32(nxt!()),
            "--candidate-topk-blocks" => cfg.cand_topk_blocks = parse_u32(nxt!()),
            "--max-layers" => cfg.max_layers = parse_u32(nxt!()),
            "--dump-tokens" => cfg.dump_tokens = true,
            "--no-echo" => cfg.echo_prompt = false,
            "--ui" => {
                let v = nxt!();
                match parse_ui_mode(v) {
                    Ok(m) => cfg.ui_mode = m,
                    Err(e) => return ParseOutcome::Error(2, format!("error: {e}\n")),
                }
            }
            "--prefill-chunk-size" => {
                let req = parse_u64(nxt!());
                if req > 8192 {
                    aff_ui::log::err(&format!(
                        "warning: --prefill-chunk-size {req} clamped to 8192 (64 KiB moe_plan LDS limit)\n"
                    ));
                    cfg.prefill_chunk = 8192;
                } else {
                    cfg.prefill_chunk = req as u32;
                }
                cfg.prefill_chunk_set = true;
            }
            "--pin-numa0" => {
                let v = nxt!();
                let val = if !v.is_empty() && v != "0" { "1" } else { "0" };
                let ck = CString::new("AFF_PIN_NUMA0").unwrap();
                let cv = CString::new(val).unwrap();
                unsafe {
                    libc::setenv(ck.as_ptr(), cv.as_ptr(), 1);
                }
            }
            "--placement-strategy" => {
                let v = nxt!();
                cfg.pcfg.strategy = match v {
                    "static" => AffPlacementStrategy::Static as u8,
                    "heat" => AffPlacementStrategy::Heat as u8,
                    "demand" => AffPlacementStrategy::Demand as u8,
                    _ => {
                        return ParseOutcome::Error(
                            2,
                            format!(
                                "unknown --placement-strategy '{v}' (want static, heat or demand)\n"
                            ),
                        );
                    }
                };
            }
            "--placement-moves" => cfg.pcfg.moves_per_tick = parse_u32(nxt!()),
            "--placement-decay" => cfg.pcfg.heat.decay = parse_f64(nxt!()) as f32,
            "--placement-hysteresis" => cfg.pcfg.heat.hysteresis = parse_f64(nxt!()) as f32,
            "--placement-min-gain" => cfg.pcfg.heat.min_gain = parse_f64(nxt!()) as f32,
            "--placement-shadow" => {
                cfg.placement_shadow = parse_u32(nxt!());
                cfg.placement_shadow_set = true;
            }
            "--placement-lead" => cfg.pcfg.max_lead_blocks = parse_u32(nxt!()),
            "--route-trace" => cfg.route_trace_path = nxt!().to_string(),
            "--expert-profile" => cfg.expert_profile_path = nxt!().to_string(),
            "--placement-save" => cfg.placement_save_path = nxt!().to_string(),
            "--placement-save-secs" => cfg.placement_save_secs = parse_u32(nxt!()),
            "--prefill-reps" => cfg.prefill_reps = parse_u32(nxt!()),
            "--prefill-alt" => cfg.prefill_alt = nxt!().to_string(),
            "--calibrate-tokens" => cfg.calibrate_tokens_path = nxt!().to_string(),
            "--calibrate-chunk-size" => cfg.calibrate_chunk_size = parse_u32(nxt!()),
            "--calibrate-max-chunks" => cfg.calibrate_max_chunks = parse_u32(nxt!()),
            "--imatrix-out" => cfg.imatrix_out_path = nxt!().to_string(),
            "--imatrix-in" => cfg.imatrix_in_path = nxt!().to_string(),
            "--imatrix-save-chunks" => cfg.imatrix_save_chunks = parse_u32(nxt!()),
            "--vram-elastic" => cfg.vram_elastic = true,
            "--vram-segment-mib" => cfg.vram_segment_mib = parse_u64(nxt!()) as usize,
            "-h" | "--help" => return ParseOutcome::Help,
            other => {
                return ParseOutcome::Error(
                    2,
                    format!("error: unrecognised argument '{other}'. Try --help.\n"),
                );
            }
        }
        i += 1;
    }

    if cfg.model_path.is_empty() {
        return ParseOutcome::Error(2, "error: -m/--model is required\n".into());
    }
    ParseOutcome::Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_MU: Mutex<()> = Mutex::new(());

    struct EnvGuard(&'static str, Option<String>);
    impl EnvGuard {
        fn set(key: &'static str, val: Option<&str>) -> Self {
            let prev = std::env::var(key).ok();
            match val {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
            Self(key, prev)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.1 {
                Some(v) => std::env::set_var(self.0, v),
                None => std::env::remove_var(self.0),
            }
        }
    }

    #[test]
    fn cli_parses_help_and_flags() {
        let _lk = ENV_MU.lock().unwrap();
        let _g1 = EnvGuard::set("AFF_THINK_MAX_FRAC", None);
        let _g2 = EnvGuard::set("AFF_THINK_HESITATION_MAX_NGRAM_REPEAT", None);
        assert!(matches!(
            parse_args(["affinity".into(), "--help".into()]),
            ParseOutcome::Help
        ));
        assert!(matches!(
            parse_args(["affinity".into()]),
            ParseOutcome::Error(2, _)
        ));
        assert!(matches!(
            parse_args(["affinity".into(), "--bogus-flag".into()]),
            ParseOutcome::Error(2, _)
        ));

        match parse_args([
            "affinity".into(),
            "-m".into(),
            "/tmp/model.aff".into(),
            "--port".into(),
            "8001".into(),
            "--dspark".into(),
            "off".into(),
            "--vram-elastic".into(),
            "--vram-segment-mib".into(),
            "256".into(),
            "--placement-strategy".into(),
            "static".into(),
        ]) {
            ParseOutcome::Ok(c) => {
                assert_eq!(c.model_path, "/tmp/model.aff");
                assert_eq!(c.port, 8001);
                assert!(!c.dspark_on);
                assert!(c.vram_elastic);
                assert_eq!(c.vram_segment_mib, 256);
                assert_eq!(c.pcfg.strategy, AffPlacementStrategy::Static as u8);
                assert!((c.think_max_frac - 0.75).abs() < 1e-6);
                assert_eq!(c.think_hesitation_max_ngram_repeat, 3);
            }
            _ => panic!("expected Ok"),
        }
    }

    #[test]
    fn cli_think_env_and_flag_overrides() {
        let _lk = ENV_MU.lock().unwrap();
        let _g1 = EnvGuard::set("AFF_THINK_MAX_FRAC", Some("0.99"));
        let _g2 = EnvGuard::set("AFF_THINK_HESITATION_MAX_NGRAM_REPEAT", Some("3"));

        let def_env = match parse_args(["affinity".into(), "-m".into(), "/tmp/m.aff".into()]) {
            ParseOutcome::Ok(c) => c,
            _ => panic!("expected Ok"),
        };
        assert!((def_env.think_max_frac - 0.95).abs() < 1e-6);
        assert_eq!(def_env.think_hesitation_max_ngram_repeat, 3);

        // CLI overrides env defaults (including Docker-baked ENV = 3 -> CLI 0).
        let overridden = match parse_args([
            "affinity".into(),
            "-m".into(),
            "/tmp/m.aff".into(),
            "--think-max-frac".into(),
            "0.0".into(),
            "--think-hesitation-max-ngram-repeat".into(),
            "0".into(),
        ]) {
            ParseOutcome::Ok(c) => c,
            _ => panic!("expected Ok"),
        };
        assert_eq!(overridden.think_max_frac, 0.0);
        assert_eq!(overridden.think_hesitation_max_ngram_repeat, 0);

        let clamped = match parse_args([
            "affinity".into(),
            "-m".into(),
            "/tmp/m.aff".into(),
            "--think-max-frac".into(),
            "0.99".into(),
        ]) {
            ParseOutcome::Ok(c) => c,
            _ => panic!("expected Ok"),
        };
        assert!((clamped.think_max_frac - 0.95).abs() < 1e-6);

        let neg = match parse_args([
            "affinity".into(),
            "-m".into(),
            "/tmp/m.aff".into(),
            "--think-max-frac".into(),
            "-0.5".into(),
        ]) {
            ParseOutcome::Ok(c) => c,
            _ => panic!("expected Ok"),
        };
        assert_eq!(neg.think_max_frac, 0.0);
    }

    #[test]
    fn helpers_drop_ext_and_gcd() {
        assert_eq!(drop_ext("/a/b/foo.aff"), "/a/b/foo");
        assert_eq!(drop_ext("/a.b/foo"), "/a.b/foo");
        assert_eq!(gcd_u64(1408, 512), 128);
        assert_eq!(parse_u32_csv("1,2,30"), vec![1, 2, 30]);
    }

    #[test]
    fn kfd_preflight_handles_missing_sysfs_and_detects_foreign_users_and_narrow_pcie() {
        let missing = Path::new("/tmp/aff-nonexistent-sysfs-probe-test");
        let empty_rep = probe_kfd_and_pcie_at(missing, missing, missing, 1000);
        assert!(empty_rep.gfx12_gpu_ids.is_empty());
        assert!(empty_rep.foreign_users.is_empty());
        assert!(empty_rep.pcie_warnings.is_empty());

        let base = std::env::temp_dir().join(format!("aff-kfd-preflight-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let kfd = base.join("kfd");
        let drm = base.join("drm");
        let proc_dir = base.join("proc");

        // Node 2: gfx12 GPU 14328 on renderD128
        let n2 = kfd.join("topology/nodes/2");
        fs::create_dir_all(&n2).unwrap();
        fs::write(n2.join("gpu_id"), "14328\n").unwrap();
        fs::write(
            n2.join("properties"),
            "gfx_target_version 120001\ndrm_render_minor 128\n",
        )
        .unwrap();

        // Self PID (ignored even with large VRAM/queue)
        let self_p = kfd.join("proc/1000/queues/0");
        fs::create_dir_all(&self_p).unwrap();
        fs::write(kfd.join("proc/1000/vram_14328"), "1073741824\n").unwrap();
        fs::write(self_p.join("gpuid"), "14328\n").unwrap();

        // Foreign PID 2001 holding > 256 MiB VRAM (no queues)
        fs::create_dir_all(kfd.join("proc/2001")).unwrap();
        fs::write(
            kfd.join("proc/2001/vram_14328"),
            format!("{}\n", 300u64 * 1024 * 1024),
        )
        .unwrap();
        fs::create_dir_all(proc_dir.join("2001")).unwrap();
        fs::write(proc_dir.join("2001/comm"), "other_llm\n").unwrap();

        // Foreign PID 2002 holding 0 VRAM but active KFD queue
        let q2002 = kfd.join("proc/2002/queues/1");
        fs::create_dir_all(&q2002).unwrap();
        fs::write(kfd.join("proc/2002/vram_14328"), "0\n").unwrap();
        fs::write(q2002.join("gpuid"), "14328\n").unwrap();
        fs::create_dir_all(proc_dir.join("2002")).unwrap();
        fs::write(proc_dir.join("2002/comm"), "kfd_worker\n").unwrap();

        // Foreign PID 2003 holding <= 256 MiB and no queues (ignored)
        fs::create_dir_all(kfd.join("proc/2003")).unwrap();
        fs::write(
            kfd.join("proc/2003/vram_14328"),
            format!("{}\n", 128u64 * 1024 * 1024),
        )
        .unwrap();

        // renderD128 narrow x8 link -> flagged; renderD129 x16 -> clean
        let d128 = drm.join("renderD128/device");
        fs::create_dir_all(&d128).unwrap();
        fs::write(d128.join("current_link_speed"), "16.0 GT/s PCIe\n").unwrap();
        fs::write(d128.join("current_link_width"), "8\n").unwrap();

        let rep = probe_kfd_and_pcie_at(&kfd, &drm, &proc_dir, 1000);
        assert_eq!(rep.gfx12_gpu_ids, vec![14328]);
        assert_eq!(rep.foreign_users.len(), 2);
        assert!(rep.foreign_users.iter().any(|u| u.pid == 2001 && u.comm == "other_llm" && !u.has_queues));
        assert!(rep.foreign_users.iter().any(|u| u.pid == 2002 && u.comm == "kfd_worker" && u.has_queues));
        assert_eq!(rep.pcie_warnings.len(), 1);
        assert_eq!(rep.pcie_warnings[0].device, "renderD128");
        assert_eq!(rep.pcie_warnings[0].width, 8);

        let _ = fs::remove_dir_all(&base);
    }
}
