# Changelog

All notable changes to this fork. Format follows [Keep a Changelog](https://keepachangelog.com/),
versions follow [Semantic Versioning](https://semver.org/).

The engine serves DeepSeek-V4.1-Flash (`Blackfrost-1214-DERISKED`, `1214-UNCENSORED`, and `1017-MoonMath`, `.aff`, 2.875 bpw FP4 / selective 4.25 bpw `AFF_MXFP4` experts, DSpark draft, Engram, DeepSeek ViT)
on 2× Radeon AI PRO R9700 (`gfx1201`). Numbers below are from that box unless stated.

## [v6.19.0] - 2026-12-30

### Added & Changed (Proportional Thinking Safety Cap, Hesitation Breaker Defaults, Patch Catalog & Visual Refresh)
- **Proportional Thinking Cap ([`833f65d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/833f65d), [`57d3d7b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/57d3d7b) — [`crates/aff-draft/src/thinking_budget.rs`](crates/aff-draft/src/thinking_budget.rs), [`crates/aff-draft/src/lib.rs`](crates/aff-draft/src/lib.rs), [`crates/aff-cli/src/cli.rs`](crates/aff-cli/src/cli.rs), [`crates/aff-cli/src/server_mode.rs`](crates/aff-cli/src/server_mode.rs), [`Dockerfile`](Dockerfile), [`deploy/`](deploy/run.sh)):**
  - Adds `effective_thinking_budget(thinking_budget, max_tokens, max_frac)` (exported from `aff-draft`), capping thinking to `floor(max_tokens * min(max_frac, 0.95)).max(1)` whenever `thinking_budget > 0`, `max_tokens >= 128`, and `max_frac > 0.0` so visible replies are never starved on short `max_tokens` requests.
  - Adds `normalize_think_max_frac(frac)` plus CLI flag `--think-max-frac F` (default `0.75`, clamped `<= 0.95`, `0` off, env `AFF_THINK_MAX_FRAC`) and refactors `server_mode.rs` budget computation into `resolve_thinking_budget_limits(...)` returning `ThinkingBudgetLimits { arm, hard_limit_remaining, max_thinking_tokens, soft_close_tokens }`.
- **4-Gram Hesitation Breaker Enabled by Default ([`833f65d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/833f65d) — [`crates/aff-cli/src/cli.rs`](crates/aff-cli/src/cli.rs), [`crates/aff-cli/src/server_mode.rs`](crates/aff-cli/src/server_mode.rs), [`Dockerfile`](Dockerfile)):**
  - Adds CLI flag `--think-hesitation-max-ngram-repeat N` (default `3`, `0` off, env `AFF_THINK_HESITATION_MAX_NGRAM_REPEAT`) wired through `CliArgs::think_hesitation_max_ngram_repeat` (4-gram repeat in a 256-token window after `AFF_THINK_HESITATION_MIN_TOK=384` thinking tokens) and bakes `ENV AFF_THINK_MAX_FRAC=0.75` and `ENV AFF_THINK_HESITATION_MAX_NGRAM_REPEAT=3` into [`Dockerfile`](Dockerfile).
- **Documentation, Patch Catalog & All-9 SVG Refresh ([`README.md`](README.md), [`docs/assets/*.svg`](docs/assets/)):**
  - Refreshes all 9 SVGs in `docs/assets/` (including `performance-progression.svg`) through `v6.18.0` exact canonical metrics and verified `v6.19.0` Track-4 dual-R9700 E2E status, updates `README.md` headings/TOC/compat matrix/hardware ledger (`2× Intel Xeon Platinum 8160`, `750 GiB` DDR4, `2× R9700`, `--security-opt seccomp=unconfined`, `GPU_MAX_HW_QUEUES=1`), and extends the `Rework and Patches` catalog with verified `v6.18.0` (`d02b102`, `da20fcc`, `8e5faa4`, `582a0a9`, `a42a480`) and `v6.19.0` (`833f65d`, `57d3d7b`) commits.

### Verification Status
- **Rust Unit Tests:** **`166/166` passed** (`+3` new tests in `833f65d`: `test_effective_thinking_budget_proportional_safety`, `cli_think_env_and_flag_overrides`, `resolve_thinking_budget_limits_protects_reply_for_explicit_and_default`).
- **Offline Container & Dual-R9700 Track-4 E2E Verification (`57d3d7b`, `KFD=0` pre/post):** Built `deepseek-affinity:v6.19.0` (`ROCm 10.1.0-full` + `Rust 1.99.0`); `1214-q2` cold boot `61.31 s` (`182.4 GiB` NUMA-0 pool `7.66 s`, SDMA `1.77 s`, `3,767` resident experts = `3,738` slab + `29` bonus, free `[194, 187] MiB`), `AFF_THINK_MAX_FRAC=0.75` verified (`256/512` tokens, `1,196` visible chars), 256-tok SSE `c=1` `30.38 tok/s` median (`[30.86, 29.89]`), `c=2` `64.82 tok/s` sum (`28.98` wall), `21,061`-tok cold prefill `2,211.9 tok/s` (`9.522 s`, `needle_ok=true`), warm `0.702 s` (`21,070` cached), `0` errors. HIP/MM/KV/router kernels are unchanged from `v6.18.0` (`582a0a9`), where `22/22` CTests and `100.00%` `--kl-eval` parity passed.

## [6.18.0] - 2026-12-27

### Added, Fixed & Changed (Holistic Ling32 `v3.0–v3.5` & NemoChonk `v1.0–v2.4` Radiance Cross-Port, Two-Pass Tuning)
- **Chunked 16-Core `Barrier` `HostExpertPool` & Engram Startup (`9.2×–9.7×` faster populate — [`crates/aff-placement/src/host_pool.rs`](crates/aff-placement/src/host_pool.rs), [`crates/aff-engram/src/lib.rs`](crates/aff-engram/src/lib.rs)):**
  - Caps NUMA-0 populate to `<=16` physical cores behind a `Barrier` with `64 MiB` `MADV_POPULATE_WRITE` chunk stealing and adds `<=16`-worker `Barrier` in `pretouch_packed_thp_slab`. Cuts cold server boot **`80.38 s → 56.45 s` (`-29.8%`)** on `1214-q2` (`pop 25.35 s → 2.74–2.75 s`) and **`111.18 s → 61.12 s` (`-45.0%`)** on `1214-mxfp4mix` (`pop 29.94 s → 3.06–3.09 s`).
- **Docker NUMA `mbind` & Graceful Stop Hardening ([`deploy/deepseek-v41-affinity.service`](deploy/deepseek-v41-affinity.service), [`deploy/run.sh`](deploy/run.sh)):**
  - Adds `--security-opt seccomp=unconfined --ulimit memlock=-1 --group-add 44 --group-add 992` (fixes `NUMA mbind skipped errno=1` -> `MPOL_PREFERRED -> node 0`), `TimeoutStopSec=120` / `docker stop -t 90`, `-e GPU_MAX_HW_QUEUES=1`, **`-e AFF_OVERLAP_SHEXP=0`** (`100.00%` bit-exact, `4p_agg 24.22` vs `23.60`), `-e AFF_DRY_SKIP_THINK=1`, `-e AFF_THINK_SOFT_CLOSE_FRAC=0.70`, and **`--gpu-headroom-mib 192`** (`+62` resident experts on `1214-q2`: `3,725 → 3,787`, `+57` on `mxfp4mix`: `3,500 → 3,557`).
- **Single-Launch Arrival-Fused Router+Top-K (NemoChonk `v2.4.0` `P2.4-4a` port — [`src/gpu/batch_kernels.h`](src/gpu/batch_kernels.h), [`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip), [`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip)):**
  - Implements `router_bf16_fused_topk_kernel<NB_MAX, MAXOWN>` (zero LDS for `X`, zero K-loop barriers, 4 waves/CTA, agent-scope release + self-resetting atomic counter + acquire on last CTA only, reusing `router_topk_finish_token<MAXOWN>` verbatim; `lds=4 B`, `0` spills/scratch across all 16 instantiations).
  - Default `AFF_ROUTER_FUSED_TOPK=1` gates to **`live in [2..16]`** (100% bit-exact with preload V1 + top-k across all DSpark verify decode blocks; mode `2`/`all` opts in `live==1`).
- **Atomic Prefix Cache `.bak` Durability ([`crates/aff-pcache/src/lib.rs`](crates/aff-pcache/src/lib.rs)):**
  - Adds empty-save guard, atomic `unlink`/`link` `.bak` rotation on save, and corrupt-`index.bin` fallback recovery without clobbering `.bak`.
- **OpenAI Parity, Decisiveness & DRY/DSML/JSON Fixes ([`crates/aff-server/src/json.rs`](crates/aff-server/src/json.rs), [`crates/aff-draft/src/thinking_budget.rs`](crates/aff-draft/src/thinking_budget.rs), [`crates/aff-engine/src/spec_decode.rs`](crates/aff-engine/src/spec_decode.rs), [`crates/aff-cli/src/server_mode.rs`](crates/aff-cli/src/server_mode.rs)):**
  - Parses `thinking_token_budget` (top-level & `chat_template_kwargs`) and `dry_multiplier`; adds `soft_close_tokens` (default `0.70` when `thinking_token_budget > 0`) and opt-in `HesitationTracker` (`AFF_THINK_HESITATION_MAX_NGRAM_REPEAT=0`); fixes `AFF_DRY_PROMPT_PROTECT_THINK=1` (preserves repeated paths/`0x35c` inside `<think>`); adds `AFF_DRY_SKIP_TOOL_CALLS=1`, `AFF_RECOVER_UNCLOSED_THINK_JSON=1`, `AFF_DRY_SKIP_THINK`, `AFF_PEN_SKIP_THINK`.
- **Opt-In / Reverted After Two-Pass A/B & `--kl-eval` Bisect (`default=0` / preserved):**
  - `AFF_MOE_GU_DIRECT_B=0` (modes `1`/`2` regressed `4p_mv +1.66..+2.02 ms/vt`), `AFF_ROUTER_PRELOAD_V2=0` (`+0.82 ms/vt` from K-loop LDS barrier), `AFF_SMALL_M_DOT2=1` preserved (`0` shifted borderline MoE routes to `1.9716` PPL / `95.25%` top-1 on 4-arm bisect).

### Verification & Canonical Benchmarks (`v6.18.0 @ 582a0a9`, `96/96` `performance` gov, `0` `hipError`)
- **Static & Container Gates:** `cargo test --workspace --offline --release` (`163/163`, `0` warnings), `audit_cpu_isa.py --mode avx` (`0/12` violations), `audit_elf.py` (`59,349` `gfx1201` kernels, `0` new spills/scratch, `0` `flash2`), **`6/6` CPU + `22/22` GPU+CPU CTests (`96.50 s`, incl. `test_v618_kernels`)**, `aff-gpucheck --dq` (`988` matrices, worst `rel L2 = 2.183e-07`).
- **Pure-Default `--kl-eval` (`l16k.txt`, `8,183` pos vs `v6.17.0`):** `uc1214_q2` **`1.963595`** (**`100.00%`** top-1, `2.23e-11` KL), `uc1214_mix` **`1.966580`** (**`100.00%`** top-1, **`0.0` KL**). *(Note: `bf1214_q2` skipped on host — `DERISKED-FP8` shards pruned Dec 23 15:04.)*
- **Canonical Intact Arms (`h=192` vs `v6.17.0` `h=384`):**
  - `1214-q2 CKPT=1`: **`70.02` `l16k tg2` (`+14.1%`)**, **`68.05` `l4k tg2` (`+23.3%`)**, **`65.30` `l64k tg2` (`+2.0%`)**, **`50.23` `ce tg2` (`+4.8%`)**, **`448,531` `l64k pp2` (`+19.4%`)**, **`220,136` `l16k pp2` (`+33.7%`)**, **`2,939` `l64k pp1`**, `boot 56.63 s` (`pop 2.74 s`), `res 3,787`.
  - `1214-mxfp4mix CKPT=1`: **`562,662` `l64k pp2` (`+39.5%`)**, **`51,997` `l4k pp2` (`+31.6%`)**, **`179,679` `l16k pp2` (`+14.7%`)**, **`44.21` `l16k tg2` (`+11.2%`)**, **`41.43` `l4k tg2` (`+9.5%`)**, **`20.13` `4p`**, `boot 61.12 s` (`pop 3.06 s`), `res 3,557`.
- **Live `:8000` 11-Gate E2E (`1214-q2`, `h=192`):** `res=3787`, `free=[190,195]`, **`0.14%` idle CPU**, `arith=391`, `dsml_tools=2`, `thinking_budget rc=470c ct=319c`, `dry_and_paths`, `literal_guard`, `vision 6.02 s / 0.44 s cached2=1259`, `elastic_vram 3787->3787`, **`index.bin` + `index.bin.bak` rotated on stop**, `hip_errors=0`, `numa_mbind_ok=True`, `pop=2.76 s`. Full report: [`docs/v6.18.0-radiance-cross-port-and-tuning.md`](docs/v6.18.0-radiance-cross-port-and-tuning.md).

## [6.17.0] - 2026-12-22

### Added & Changed (Loom, Gufo `v0.44.0`, Lemonade & `antirez/ds4` Optimizations)
- **Device Spin Sync (`AFF_HIP_SPIN_SYNC=2`, default ON — [`src/gpu/hip_common.h`](src/gpu/hip_common.h), [`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip)):**
  - Applies `hipSetDeviceFlags(hipDeviceScheduleSpin)` during device init (`0.13%` idle CPU verified live on `:8000`, `-3.7%` `ce2`, `+4.3%` `p4k pp2`, `+0.7%` `4p`). Userspace busy-spin mode `1` stays opt-in.
- **Multi-Token Router Preload & 16-Thread Prefill Top-K (`AFF_ROUTER_PRELOAD_MT=1`, `AFF_ROUTER_PREFILL_16T=1`, default ON — [`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip), [`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip)):**
  - Preloads BF16 router weight rows once for `2 <= b_live_ <= 16` (`n_embd % 256 == 0`) and uses 26,112 B LDS (2 WGs/WGP) for `MAXOWN=12` prefill top-k (`-4.0%` `ce2`, `+13.4%` `p4k tg2`).
- **Unrolled `k=6` MoE Scatter & Non-Logit Layer-39 Skip (`AFF_MOE_SCATTER_K6=1`, `AFF_SKIP_L39_NONLOGIT=1`, default ON — [`src/gpu/expert_kernel.hip`](src/gpu/expert_kernel.hip), [`crates/aff-engine/src/prefill.rs`](crates/aff-engine/src/prefill.rs)):**
  - Unrolls exact `k=6` scatter and skips layer-39 FFN rows not required by `per_position_head` or `dspark_taps=[37,38,39]` (`-5.4%` `ce2`, `pp1` `+0.3%..+2.4%` across all prompts).
- **Work-Stealing Engram Decode Gather (`AFF_ENGRAM_DEC_STEAL=1`, default ON — [`crates/aff-engine/src/prefill.rs`](crates/aff-engine/src/prefill.rs)):**
  - 1-row-per-worker `AtomicUsize` work steal in `launch_engram_chunk` for `count <= 16` (solo `ms/vt=24.17`, `4p=23.82`, `ce2=205.2 ms/b`).
- **Deferred Stride Snapshots (`AFF_PCACHE_STRIDE_DEFER=1`, `AFF_PCACHE_STRIDE_BLOCKS=256`, default ON — [`crates/aff-cli/src/server_mode.rs`](crates/aff-cli/src/server_mode.rs)):**
  - Defers pinned `RollBuf` stride snapshots during prefill and skips the mid-prefill 32K stride sync (`l64k pp1` **`+7.5%..+10.2%`** across all 5 canonical arms, saving `1.67–2.22 s`). Trade-off: under `CKPT=0`, re-prefilling an identical 64K prompt runs cold (`~2,917` vs `~5,552`; override with `-e AFF_PCACHE_STRIDE_BLOCKS=64`).
- **Decode-Only Shared-Expert Overlap (`AFF_OVERLAP_SHEXP=2`, `AFF_ROUTER_PRE_SHEXP=2`, default ON — [`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip), [`src/gpu/static_placement.hip`](src/gpu/static_placement.hip), [`crates/aff-engine/src/prefill.rs`](crates/aff-engine/src/prefill.rs)):**
  - Gates overlap/router-pre-shexp to decode/verify (`b_nb_ <= kNarrowTok` / `live <= 16`), keeping `moe_pref_arena` enabled on prefill and achieving best combo `ms/vt=24.05` (`ce2=201.1 ms/b`, `4p=23.82`).
- **Always-On Correctness & Safety Fixes:**
  - Removed trailing `data: [DONE]` on SSE error streams ([`crates/aff-server/src/http.rs`](crates/aff-server/src/http.rs)).
  - Replaced `isfinite` with bitmask finiteness in `logit_order_ok` ([`src/gpu/sampler_gpu.hip`](src/gpu/sampler_gpu.hip)).
  - Fixed HIP Graph V2 scratch-realloc invalidation via `aff_sp_scratch_epoch()` ([`src/gpu/static_placement.hip`](src/gpu/static_placement.hip), [`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip)).
- **Opt-In Experimental (`default=0`):**
  - `AFF_MXFP4_BF8_SCALE_FOLD=0` (with Pass-2 `mxfp4_bf8_lut` precompute, `100.00%` top-1 agree, `7.64e-18` KL, kept OFF due to `+1.5%` `ms/vt` on `mxfp4mix`). Rejected: `AFF_CP_BRIDGE_KERNEL=0`, `AFF_PLC_SUFFIX_GUARD=0`, `AFF_PREF_MISS_GATE=0`, `AFF_SPEC_PLAIN_COST_CLAMP=0`.

### Verification & Canonical Benchmarks (`v6.17.0`, `96/96` `performance` gov, `0` `hipError`)
- **Static & Container Gates:** `audit_cpu_isa.py --mode avx` (`0/12` violations), `audit_elf.py` (`58,767` `gfx1201` kernels, `0` spills/`flash2`, `b96=86`), host `cargo test --workspace --offline` PASS, **`21/21` Container CTests (`92.43 s`, incl. `test_mxfp4_bf8_fold`)**, `aff-gpucheck --dq` (`988` matrices, `worst rel L2 = 2.183e-07`, `0` bad).
- **`--kl-eval` (`l16k.txt`, `8,183` pos vs `v6.16.0` `bb24369`):** `1214-v2 q2` **`1.963595`** (`99.95%` top-1, `4.07e-06` KL), `Blackfrost bf-q2` **`1.967845`** (`100.00%` top-1, `9.66e-09` KL), `1214-v2 mxfp4mix` **`1.966580`** (`100.00%` top-1, `9.54e-10` KL).
- **Canonical 5-Arm Suite (pure defaults vs `v6.16.0`):** `4p_agg` improved on **5/5** arms (`+0.1%..+2.9%`) and `l64k pp1` improved **`+7.5%..+10.2%`** on **5/5** arms (`2,905–2,935 tok/s`):
  - `Blackfrost bf-q2 CKPT=0` (`:8000` default): **`67.28` `l16k tg2` (`+11.8%`)**, **`46.40` `ce tg2` (`+6.9%`)**, **`2,920` `l64k pp1` (`+7.5%`)**, `59.65` `l64k tg2`, `23.52` `4p`, **`24.32 ms/vt` (`-3.1%`)**, `34.82 s` `suite_c` (`122.2 ms/b`).
  - `1214-v2 q2 CKPT=1` / `CKPT=0`: `2,912` `l64k pp1` (`+7.8%`), `55.18` `l4k`, `64.04` `l64k`, `47.91` `ce` (`+5.5%`), `118.2 ms/b` `suite_c` (`-5.0%`); `CKPT=0` `23.68` `4p` (`+2.9%`), `24.39 ms/vt` (`-5.0%`).
  - `1214-v2 mix CKPT=1` / `CKPT=0`: **`2,934 / 2,935` `l64k pp1` (`+10.2% / +9.9%`)**, **`20.00 / 19.67` `4p` (`+1.6% / +1.7%`)**, `30.55 ms/vt`.
- **Live `:8000` E2E (`deepseek-v41-affinity.service`):** `version=v6.17.0`, `resident=3725`, `engram` warm `39.94 s`, **`0.13%` idle CPU**, `arith=391`, `tool_calls`, `DRY`, `literal_guard`, Vision `1.27 s / 0.50 s cached=1125`, Elastic `3690 -> 1736 -> 3679`, `HIP_ERRORS=0`. Full report: [`docs/v6.17.0-loom-gufo-ds4-optimizations.md`](docs/v6.17.0-loom-gufo-ds4-optimizations.md).

## [6.16.0] - 2026-12-21

### Fixed & Changed (Regression Forensics, Post-Phase-2 `ev_moe_done` & Pinned Roll Snapshot)
- **Post-Phase-2 `ev_moe_done` Event Barrier (`AFF_LOAN_ATTN_POST_P2=1`, default ON — [`src/gpu/static_placement.hip`](src/gpu/static_placement.hip)):**
  - Moved `hipEventRecord(I.ev_moe_done[dv], ...)` from end of `run_phase1` to after `run_phase2` / `run_phase2_sdma_v2`, preventing background `vram_loan` / mover H2D SDMA from colliding with Phase-2 PCIe 3.0 `x_down` streaming.
- **Reusable HIP-Pinned `RollBuf` (`AFF_PCACHE_PINNED_ROLL=1`, default ON — [`crates/aff-pcache/src/lib.rs`](crates/aff-pcache/src/lib.rs)):**
  - Replaced per-checkpoint pageable zero-initialized `vec![0u8; roll_payload]` allocations inside `snapshot_roll()` with a reusable unzeroed HIP-pinned buffer + `WriteTracker::in_flight_fast`.
- **Coalesced WHT6 Peer Scales & Single-Stage LDS (`AFF_TP_WHT6_COAL_SCALES=1`, `AFF_TP_WHT6_STAGES1_LDS=1`, default ON — [`src/gpu/tp_allreduce.hip`](src/gpu/tp_allreduce.hip)):**
  - Coalesces 4×16-bit peer scale writes into 64-bit `uint64_t` stores and drops unused second LDS bank when `stages == 1`. Kept `AFF_TP_WHT6_MIN_BYTES=262144` and `AFF_TP_AR_TLS_SYNC=0` after Pass-1 ablation.
- **Preserved Bit-Identical KV RMS Sum (`AFF_KV_COMMIT_FAST_SUM=0`, opt-in default-OFF — [`src/gpu/attention_gpu.hip`](src/gpu/attention_gpu.hip)):**
  - Pre-release `--kl-eval` bisection (`Probe F`) caught that `wave_reduce_add_dpp(acc0 + acc1)` flipped a 1-ULP FP8R rounding boundary at `pos=55` (`+0.003544` PPL drift, `95.91%` top-1) because `batch_round(1)` pads `T=1` to `nb > 1`. Reverted to opt-in default-OFF in `bb24369`, restoring `99.95% / 100.00% / 100.00%` top-1 agreement vs `v6.15.0`.
- **Host Scratch & NUMA Pretouch Polish:**
  - Moved `next_eng_*` buffers into `ModelScratch` ([`crates/aff-engine/src/model.rs`](crates/aff-engine/src/model.rs), [`crates/aff-engine/src/prefill.rs`](crates/aff-engine/src/prefill.rs)) and routed hugepage pretouch threads to `pretouch_numa_node` ([`crates/aff-placement/src/host_pool.rs`](crates/aff-placement/src/host_pool.rs)). Kept `AFF_SPEC_EMA_CLEAN_COMMIT=0`, `AFF_SPEC_EMA_CROSS_SEED=0`, and `AFF_SUFFIX_COST_PROP=0` opt-in after Pass-1 showed they choked `code_edit` pass 1 and `math_proof`.
- **Benchmark Harness & Host OS Root Causes Identified:**
  - Documented that `v6.15.0` SVG regressions stemmed from: (1) `AFF_PCACHE_THINK_CKPT` typo in `v615-bench/run_docker_arm.sh` (all "`CKPT=0`" runs executed `CKPT=1`), (2) missing `engram: background NUMA-1 warm complete` wait (`l4k pp1` `195–457` vs `1,215–1,247`), and (3) Dec 18 Ubuntu 26.04.1 LTS upgrade resetting host CPU `scaling_governor` to `powersave` (identical `v6.14.0` image slowed `4p` `39.34 s -> 42.73–44.47 s`).

### Verification & Canonical Benchmarks (`v6.16.0` `bb24369`, `0` `hipError`)
- **Static & Container Gates:** `audit_cpu_isa.py --mode avx` (`0` violations / `12` targets), `audit_elf.py` (`58,263` `gfx1201` kernels, `0` spills/`flash2`, `b96=86`), **`20/20` Container CTests (`94.44 s`)**, `aff-gpucheck --dq` (`988` matrices, `worst rel L2 = 2.183e-07`, `0` bad).
- **`--kl-eval` (`l16k.txt`, `8,183` pos vs `v6.15.0`):** `1214-v2 q2` **`1.963601`** (`99.95%` top-1, `3.91e-6` KL), `Blackfrost bf-q2` **`1.967846`** (`100.00%` top-1, `8.15e-8` KL), `1214-v2 mxfp4mix` **`1.966579`** (`100.00%` top-1, `9.64e-10` KL).
- **Canonical Speed (`performance` governor, `96/96` CPUs, `engram`-warmed, explicit `CKPT`):**
  - `1214-v2 q2 CKPT=1` / `CKPT=0`: **`66.97` `l64k tg2`** (all-time record, `+53.1%` vs Radiance `v2.11.0`), **`63.27` `l16k tg2`**, **`53.12` `l4k tg2`**, `524,875.6` `l64k pp2`, `23.53 agg` `4p` (`43.52 s`), `35.71 s` `suite_c` (`287` blk); `CKPT=0`: `54.19` `l16k`, `56.94` `l64k`, `46.95` `code_edit`.
  - `Blackfrost bf-q2 CKPT=0` (Default `:8000`): **`63.63` `l4k tg2`**, `60.18` `l16k tg2`, `58.47` `l64k tg2`, `2,717.3 / 5,596.7` `l64k pp1/pp2`, `23.43 agg` `4p` (`43.70 s`), **`34.59 s` `suite_c` (`283` blk)**.
  - `1214-v2 mxfp4mix CKPT=1` / `CKPT=0`: **`44.39` `l16k tg2`**, **`42.57` `l64k tg2`**, `27,574.2` `p4k pp2` (`+36%` vs `powersave`), `48,106.8` `l4k pp2`, `41,679.5 / 38.28` `code_edit`.
  - *(Prior paired `powersave` arms remain documented in the report: `bf-q2` `67.49 l4k / 63.71 l64k / 34.74 s`, `1214-v2 CKPT=1` `32.07 p4k / 53.47 l4k / 48.01 ce / 550.3k l64k pp2`.)*
- **Live `:8000` E2E (`deepseek-v41-affinity.service`):** `resident=3725`, `engram` warm `40.47 s`, `arith=391`, `tool_calls`, `DRY`, `literal_guard`, Vision `btn_docs` + `red/blue` PNG (`4.69 s / 0.52 s cached=1124`), Elastic `/v1/vram` (`3690 -> 1736 -> 3679`), `0` `hipError`. Full report: [`docs/v6.16.0-regression-recovery-and-holistic-opt.md`](docs/v6.16.0-regression-recovery-and-holistic-opt.md).

## [6.15.0] - 2026-12-20

### Added & Changed (Holistic Pass, Upstream Ports & `Blackfrost-1214` Default Promotion)
- **Radiant `CG=8` TP WHT6 Allreduce Port (`AFF_TP_WHT6_CG8=1`, default ON — [`src/gpu/tp_allreduce.hip`](src/gpu/tp_allreduce.hip)):**
  - Templated `tp_ar_wht6_staged_kernel<CacheStage, CG>` & `TpWht6StagePay<CG>` for `CG=8` (`384 B` payload per chunk, `kWaveCache=4`) from `StillDeadcode/radiance v2.11.0`, cutting TP=2 allreduce overhead and boosting decode/prefill across every depth with zero regressions (`p2_cg8_full`: `70.21` `l16k tg2`, `68.46` `l64k tg2`, `27.90` `p4k tg2`, `43.55 s` `4p`).
- **Wide MXFP4 Prefill Tail-Tile Skip (`AFF_MXFP4_PREFILL_V2=1`, default ON — [`src/gpu/expert_kernel.hip`](src/gpu/expert_kernel.hip)):**
  - Added `PREFILL_V2` path skipping dead tail 16-token sub-tiles (`j >= nt_sub`) in wide `NT >= 2` MXFP4 prefill (saves up to `37.5%` wasted tail work at `nt=65`, `NT=8`; lifts `1214-mxfp4mix` `l16k tg2` `35.91 -> 44.30` and `p4k pp1` `954.8 -> 972.9`).
- **Fine Speculative Buckets, Draft/Markov Overheads, Sampler Bugfix & Lock-Free Emit:**
  - [`crates/aff-engine/src/spec_decode.rs`](crates/aff-engine/src/spec_decode.rs): Expanded `SpecEmaBuckets` to 4 context buckets (`AFF_SPEC_FINE_BUCKETS=1`, default ON: `<8K`, `8K..32K`, `32K..128K`, `>=128K`), plus opt-in `AFF_CALIBRATE_SUFFIX_COST` and `AFF_DRAFT_ADAPTIVE_Q1` (`default_off` after Pass-2 isolation).
  - [`src/gpu/static_placement.hip`](src/gpu/static_placement.hip): Added `AFF_SKIP_DRAFT_MOE_EVT=1` (default ON) skipping redundant `hipEventRecord(ev_moe_done)` on draft (`'S'`) steps.
  - [`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip), [`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip): Added `AFF_MARKOV_ZERO_FUSED=1` (default ON) fusing 1-card non-P2P `*own = 0ull` zeroing into `markov_combine_kernel`.
  - [`src/gpu/sampler_gpu.hip`](src/gpu/sampler_gpu.hip): Fixed non-`compacted` `draw` path (`!(p > 0.0f)` guard) preventing zero-probability high-ID token selection on float drift overshoot.
  - [`crates/aff-cli/src/server_mode.rs`](crates/aff-cli/src/server_mode.rs): Replaced per-token `Arc<parking_lot::Mutex<Vec<u32>>>` with pre-allocated `Rc<RefCell<Vec<u32>>>` and added `std::str::from_utf8` fast-path avoiding redundant UTF-8 validation copies.
  - [`crates/aff-placement/src/host_pool.rs`](crates/aff-placement/src/host_pool.rs): Added one-time `vm.compact_unevictable_allowed == "1"` advisory when `AFF_POOL_MLOCK=1`.
- **Promoted Default Model — `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (`model-bf-1214.aff`, `191.32 GiB`):**
  - Added `MODEL_PROFILE=1214-bf-q2` default in [`deploy/run.sh`](deploy/run.sh) and [`deploy/deepseek-v41-affinity.service`](deploy/deepseek-v41-affinity.service) while preserving `1214-q2`, `1214-mxfp4mix`, and `1017-*` profiles. Verified `0` routed-expert diffs across all 48 safetensors shards vs `OpenUncensored` (`140` non-expert dense diffs), extracted `L000..L039.affx`, and assembled authentic `Blackfrost` dense weights via `aff-quantize --experts-from`.

### Verification & Head-to-Head Benchmarks (`v6.15.0`, `0` `hipError`)
- **Static & Container Gates (post-final-edit):** `148/148` Cargo tests (`48` runners, `0` failed), `0` AVX leaks (`12` targets), `0` new ELF spills/`flash2` violations (`58,036` `gfx1201` kernels), **`20/20` Container CTests (`95.76 s`)**, `aff-gpucheck --dq` (`988` matrices, `worst rel L2 = 2.183e-07`, `0` bad on both `bf-q2` & `1214-v2 q2`), `Blackfrost` `53/53` `SHA256SUMS` & `aff-fp8check` (`330` tensors, `4.16e-6`, `0` bad) + `15,360` unique experts, `--kl-eval` (`l16k.txt`, `8,183` pos): `1214-v2 q2` **`1.9636` PPL**, `1214-v2 mxfp4mix` **`1.9666` PPL** (`94.60%` top-1), `Blackfrost bf-q2` **`1.9678` PPL** (`94.64%` top-1).
- **Canonical Affinity `v6.15.0` Speed (`NGEN=192/256`):**
  - `Blackfrost bf-q2` (`CKPT=0`): `p4k 26.76`, `l4k 64.56`, `l16k 65.36`, **`l64k 2,746.6 pp1` / `59.46 tg1` / `62.52 tg2`**, `code_edit 44.15`, `4p 44.22 s` (`23.16 agg`).
  - `1214-v2 q2` (`CKPT=0` / `CKPT=1`): `p4k 29.83 / 27.36`, `l4k 50.00 / 38.69`, `l16k 51.15 / 52.26`, `l64k 2,705.1 pp1 /` **`528.8k pp2` / `63.98 tg2`**, `4p 45.67 / 44.14 s` (`p2_cg8_full`: `70.21` `l16k` / `68.46` `l64k` / `43.55 s` `4p`).
  - `1214-v2 mxfp4mix` (`CKPT=0` / `CKPT=1`): `l16k 42.01 / 41.57`, `l64k 41.25 / 40.97` (`494.0k pp2`), `4p 51.90 / 50.93 s`.
- **Head-to-Head vs `StillDeadcode/radiance v2.11.0` (`bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance`, `265.38 GiB`, `tp: 2`, `high` Thinking):**
  - `24`-task `bench_high_thinking_compare.py` (`temp=0.0`): **Affinity `v6.15.0` `Blackfrost bf-q2` `22/24 (91.67%)`** (`0` ref, `2.02 s` TTFT, `800.76 s` wall) & **`1214-v2 q2/mix` `21/24 (87.50%)`** vs **Radiance `v2.11.0` `20/24 (83.33%)`** (`3` budget-exhausted failures at `12,288` rtok, `3.40 s` TTFT, `1,449.76 s` wall).
  - Speed (`bench_pp_tg.py`, `NGEN=192`): Affinity leads cold 64K prefill **`2.27×` (`2,746.6 vs 1,212.3 tok/s`)**, warm 64K cache restore **`38×` (`0.12 s vs 4.6 s`)**, and warm decode **`+46%` (`63.98 vs 43.75 tok/s` `l64k tg2`)**. Full report: [`docs/v6.15.0-holistic-and-radiance-comparison.md`](docs/v6.15.0-holistic-and-radiance-comparison.md).

## [6.14.0] - 2026-12-16

### Changed & Fixed (Decode `tg2` Recovery & Cache/Placement Optimization)
- **Rolled Back Regressive `v6.13.0` Kernel Defaults (Opt-In Retained):**
  - `AFF_SHEXP_FUSE_GU_SWIGLU=0` ([`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip)): Restores 128-WG `batch_gemm_fp8_multi_hip` (`cache_mode=2`) + `expert_swiglu_quant_hip` instead of the `8`-WG fused kernel that left 87.5% of CUs idle.
  - `AFF_IDX_TOPK_V3=0` ([`src/gpu/indexer_gpu.hip`](src/gpu/indexer_gpu.hip)): Restores fast multi-pass V2 top-K as default and templates `idx_topk_tie_kernel<bool V3>` / `idx_topk_cand_tie_kernel<FixedBlock, bool V3>` (`std::conditional_t`) so V2 uses only **4 KiB LDS** (eliminating `v6.13.0`'s unconditional `8 KiB` tie-storage LDS tax) while keeping `kTieStride = 2049` parity (`Test 8` PASS).
  - `AFF_HC_EXPAND_LDS=0` ([`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip)): Removes the unnecessary `8`-wave `lds_barrier()` on default path and restores `__restrict__` on `post_ptr` / `comb_ptr`.
- **Coalesced Opt 2 (`AFF_DSPARK_MAPPED_INPUT=1`, `AFF_DSPARK_ENGRAM_OVERLAP=1` Kept ON):**
  - Rewrote `batch_hc_seed_draft_mapped_kernel` ([`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip)) to stage `row0_bf16` via coalesced 16-byte `uint4` loads into `__shared__ alignas(16) uint16_t s_row0[272]`, replacing uncoalesced `8`-byte/wave PCIe reads.
  - Reused `EngramRow0Prestage` vectors via `std::mem::take` ([`crates/aff-engine/src/model.rs`](crates/aff-engine/src/model.rs)) for zero per-block heap allocations, and lowered the Engram decode multi-thread threshold from `rem >= 6` to `rem >= 4` ([`crates/aff-engine/src/prefill.rs`](crates/aff-engine/src/prefill.rs)).
- **`vram_loan`, Placement Hysteresis & Speculative Calibration:**
  - Enabled `AFF_LOAN_COLD_BURST=1` (`stride=2`, `admit=4`, `max=128 MiB/pass`) and decoupled `vram_loan` eviction from primary `--placement-hysteresis` (`AFF_LOAN_EVICT_HYSTERESIS=1.35`, `AFF_LOAN_EVICT_MIN_GAIN=1.5`, `AFF_LOAN_EVICT_STRIDE=16`, `AFF_LOAN_EVICT_BATCH=2` in [`src/gpu/static_placement.hip`](src/gpu/static_placement.hip)).
  - Promoted **`AFF_PERSIST_SPEC_EMA=1`** ([`crates/aff-engine/src/spec_decode.rs`](crates/aff-engine/src/spec_decode.rs)) and **`AFF_LOAN_ATTN_WINDOW=1`** ([`src/gpu/static_placement.hip`](src/gpu/static_placement.hip), scheduling `vram_loan` SDMA inside the next layer's Attention window).
  - Updated deployment placement defaults in [`deploy/run.sh`](deploy/run.sh) and [`deploy/deepseek-v41-affinity.service`](deploy/deepseek-v41-affinity.service) from `2.2 / 4.5` to **`--placement-hysteresis 1.6 --placement-min-gain 3.0`**.
- **Scoped GPU-0 ViT Reclaim & Page-Cache Guard:**
  - Scoped `DenseGpu::vit_scratch_view` reclaim to GPU 0's `b_q` span `[0, align256(req + loan_tail_pad()))` ([`src/gpu/dense_gpu.h`](src/gpu/dense_gpu.h), [`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip), [`src/gpu/aff_gpu_capi.hip`](src/gpu/aff_gpu_capi.hip)) and guarded `ViT::load` `advise_willneed()` with `if shards.len() <= 2` ([`crates/aff-vision/src/vit.rs`](crates/aff-vision/src/vit.rs)).

### Verification & Canonical Dual-Mode Benchmarks (`v6.14.0`, `0` `hipError`)
- **Static & Container Gates (post-final-edit):** `19/19` Cargo workspace crates (`--offline --release`) pass, `0` AVX leaks (`12` targets), `0` new ELF spills/`flash2` violations (`4` targets), **`20/20` Container CTests (`95.62 s`)**, `test_vit_gpu` (`rel_l2 <= 1.60e-4`, `0` nonfinite), `aff-gpucheck --dq` (`988` matrices, `worst rel L2 = 2.183e-07`, `0` bad), `--kl-eval` (`l16k.txt`, `8,183` tok, **`mean_nll = 0.674797, ppl = 1.9636`**).
- **`1214-v2 q2p875q4` (`CKPT=0`, `NGEN=192/256`):** `p4k` `24.32`, `l4k` `47.93`, `l16k` `49.71`, `l64k` **`2,645.1 pp1 / 5,418.0 pp2` (`52.75 tg1 / 50.71 tg2`)**, `code_edit` **`43.54`**, `suite_c` `25.13 agg` (`40.75 s`, `137.7 ms/blk`).
- **`1214-v2 q2p875q4` (`CKPT=1`):**
  - `NGEN=192/256` + Elastic VRAM: `p4k` **`26.31`**, `l4k` **`59.08`**, `l16k` `46.70`, `l64k` **`61.91`** (`+32.9%` vs `v6.10.0`), `code_edit` **`44.99`**; Elastic `/v1/vram` shrink (`2,831` slots, `"OK"`) + regrow (`3,443` slots, `"DONE"`).
  - `NGEN=64` + ViT + Literal Guard: `l64k` **`602,599.4 pp2 / 55.11 tg2`** (`+46.2%` vs `v6.13.0`), `l4k` `44.95`, `l16k` `47.58`, `code_edit` `39.44`, **`suite_c` `26.03 agg` (`39.34 s`, `133.4 ms/blk`)**; GPU ViT `560×518` `1,026.8 ms` / `546×546` `221.4 ms` (`4.4 ms` cached); `literal_guard` `"OK"`.
- **`1017-MoonMath` Dual-Mode Recovery (`NGEN=192/256`):**
  - `1017 q2 CKPT=0`: `l64k` **`52.58` `tg2`** (`+12.9%` vs `v6.10.0 46.59`) / **`5,329.9` `pp2`**, `l4k` `48.94`, `suite_c` **`25.19 agg`** (`40.65 s`, `137.8 ms/blk`).
  - `1017 mxfp4mix CKPT=0 / CKPT=1`: `l64k` **`5,042.4 / 399,473.3` `pp2`**, `l64k` `40.89 / 38.48` `tg2`, `suite_c` **`21.91 agg`** (`+2.2%` vs `v6.10.0 21.43`, `100.0%` json accept).
- **Errata:** Fixed three `v6.12.0` `tg1` transcriptions (`37.02 / 39.60 / 24.41`) in [`docs/v6.13.0-basalt-optimizations-benchmark.md`](docs/v6.13.0-basalt-optimizations-benchmark.md). Full report: [`docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md`](docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md).

## [6.13.0] - 2026-12-16

### Added
- **Opt 1 — Zero-VRAM Pure `gfx1201` Wave32 WMMA GPU ViT (`AFF_VIT_GPU=1`, default ON):**
  - Added [`src/gpu/vit_gpu.h`](src/gpu/vit_gpu.h), [`src/gpu/vit_gpu.hip`](src/gpu/vit_gpu.hip), `DenseGpu::vit_scratch_view`, `aff_gpu_vit_warmup`, and `aff_gpu_vit_forward_bf16` (`src/gpu/aff_gpu_capi.{h,hip}`, `crates/aff-gpu/src/{sys.rs,lib.rs}`). Borrows GPU 0's idle prefill `b_q` buffer (`159.25 MiB` max scratch at `96×96`) plus `2 × 25 MiB` double-buffered pinned host staging — **`0` permanent VRAM impact** (`resident_experts=3,621` unchanged).
  - Added `SafeTensorsFile::advise_willneed()` (`Advice::WillNeed`) across all shards in `ViT::load`, zero-copy `ViTWeightsView` (`crates/aff-safetensors/src/lib.rs`, `crates/aff-vision/src/{vit.rs,lib.rs}`), eager `vit_warmup` at server start, and lock-free image decode + `VitEmbedCache` hit handling (`crates/aff-cli/src/server_mode.rs`) with automatic CPU fallback on error or `AFF_VIT_GPU=0`.
  - Cuts live uncached `560×518` (197 visual tokens) ViT encode from **`5,788.5 ms` CPU (`10.031 s` wall)** to **`1,051.0 ms` GPU (`4.195 s` wall, `5.51×` faster ViT, `-58.2%` E2E Turn-1 wall)**, and `546×546` (184 tokens) to **`217.6–224.1 ms` GPU** (`208.51–223.29 ms` warm kernel in `test_vit_gpu`; `4.4–5.4 ms` on SHA-256 cache hit).
- **Opt 2 — Mapped DSpark Input & Row-0 Engram Prefetch Overlap (`AFF_DSPARK_MAPPED_INPUT=1`, `AFF_DSPARK_ENGRAM_OVERLAP=1`, `AFF_UVA_EMBED_MIN_LIVE=64`):**
  - Eliminated D2H+H2D dynamic-position staging roundtrip across draft blocks via coherent host-mapped `DraftMappedStagePod` (`batch_hc_seed_draft_mapped_hip`, `draft_dyn_pos_staged` skip in `draft_graph_begin`, `src/gpu/{batch_kernels.h,batch_kernels.hip,dense_gpu.h,dense_gpu.hip}`).
  - Added `EngramTables::peek_prev_hash` / `peek_single` (`crates/aff-engram/src/lib.rs`) and `prepare_engram_row0` (`crates/aff-engine/src/{model.rs,dspark.rs,prefill.rs}`) to overlap row-0 `n`-gram Engram host gather with DSpark draft seeding (`launch_engram_chunk(..., t_start)`). Improves TTFT across all 4 `suite_c` prompts live (`-1.7%` to `-13.2%`).
- **Opt 3 — Two-Pass Coarse+Fine In-LDS Indexer Top-K V3 (`AFF_IDX_TOPK_V3=1`, default ON):**
  - Implemented 2-pass coarse 11-bit histogram + in-LDS boundary-bin refinement (`kTieCap=1024`, `kTieStride=2049`, `8196 B/tok`, automatic V2 fallback >1024) in `src/gpu/indexer_gpu.{h,hip}`. Verified bit-exact parity (`memcmp == 0`) against V2 with `-6.4%` single-token kernel latency (`0.656 ms -> 0.614 ms`).
- **Opt 4 — Fused Shared-Expert `gate+up+SwiGLU+FP8 Quant` & LDS `hc_expand` (`AFF_SHEXP_FUSE_GU_SWIGLU=1`, `AFF_HC_EXPAND_LDS=1`, default ON):**
  - Enabled `batch_gemm_fp8_gu_swiglu_quant_hip` across sync and async paths of `DenseGpu::batch_shexp` and promoted `batch_hc_expand_reg_vec4_lds_kernel<NH>` (`hc_expand_lds_enabled`) to default ON (`src/gpu/{batch_kernels.h,batch_kernels.hip,dense_gpu.hip}`). Boosts live `code_edit tg2` by **`+9.9%`** (`34.32 -> 37.71 tok/s`) and restores `l16k pp1` (`1,810.7 -> 2,295.3 tok/s`, **`+26.8%`**).

### Changed & Fixed (Pass-2 Re-Iteration)
- Replaced over-strict `% 3 == 0` ViT grid guard in `crates/aff-gpu/src/lib.rs` with `hp.div_ceil(3)` / `wp.div_ceil(3)` so non-multiple-of-3 grids such as `560×518` (`38×41`) run on GPU instead of falling back to CPU.
- Restored `uva_embed_min_live()` default from `1` back to **`64`** after Pass-1 isolated A/B showed `MIN_LIVE=1` regressed `l64k tg2` (`38.52 -> 33.89`) and `suite_c` (`24.77 -> 24.52`).
- Promoted `AFF_HC_EXPAND_LDS` to default `1`, updated stale `8200`/`1025` tie-stride assertions to `2049` (`tests/test_v41_indexer.hip:631`, `tests/test_v510_kernels.hip:647`), and added `set(CMAKE_POSITION_INDEPENDENT_CODE ON)` in `CMakeLists.txt`.

### Verification & Benchmarks (`v6.13.0`, `1214-v2 q2p875q4`)
- **Host Cargo workspace (`--offline --release`), ISA (`audit_cpu_isa.py --mode avx`), ELF (`audit_elf.py`):** 19/19 crates pass, `0` AVX leaks (`12` targets), `0` new spills/scratch/`flash2` violations (`4` targets).
- **Container CTests (`deepseek-affinity:v6.13.0`, `-E "^cargo_workspace$"`):** **`20/20` PASSED (`98.54 s`)**, including `test_vit_gpu` (`84×84 rel_l2=0.000160252`, `112×98 rel_l2=0.000158386`, `546×546`/`560×518` deterministic `rel_l2=0`).
- **`aff-gpucheck --dq` & `--kl-eval`:** `988` matrices (`worst rel L2 = 2.183e-07`, `0` bad); `--kl-eval` (`l16k.txt`, `8,183` tok) **`mean_nll = 0.674772, ppl = 1.9636`**.
- **Live `:8000` (`live_v613` vs `baseline_v612`):** `560×518` ViT `5,788.5 -> 1,051.0 ms` (`5.51×`, `4.195 s` wall), `546×546` `224.1 ms`, `suite_c` TTFT faster 4/4 (`24.93` agg / `25.30` mean), `l16k pp1` `2,295.3` (`+26.8%`), `l64k pp1/pp2` `2,555.9 / 455,613.8`, `code_edit pp2/tg2` `41,183.3 / 37.71` (`+9.9%`), `0` `hipError`. GHCR digest: `sha256:98e9c102ea03d3c503e1f9ca1b8eeb08f17355ddb6306d7e483f875c8e736d1d`. Benchmark report: [`docs/v6.13.0-basalt-optimizations-benchmark.md`](docs/v6.13.0-basalt-optimizations-benchmark.md).

## [6.12.0] - 2026-12-16 — "ViT SHA-256 LRU Cache, Vision-Aware Prefix Cache, Literal User Control-Token Guard, Placement Hysteresis & Native `1214-v2` (`1.9636` PPL, `49.30` `l16k tg2`, `143/143` Cargo)"

> [!IMPORTANT]
> **Performance & Agentic Serving Release (`v6.12.0`, Backward-Compatible with `1214`, `1017` & `0925`):** Eliminates repeated `7–15 s` ViT vision re-encoding and post-image prefix-cache stalls in multi-turn agentic loops, protects prompt roles and DSML tool boundaries against raw user/tool control tokens, cuts placement re-promotion thrash (`97% -> 59–62%`), and pairs with a **native-imatrix `1214-v2` container** (`191.32 GiB` `q2p875q4`, `1.963556` PPL, beating prior `1214-v1` and `1214 mxfp4mix` by `-0.90%` PPL and lifting `l16k tg2` by `+28.7%`).

### Added & Changed
- **SHA-256 LRU ViT Embedding Cache (`crates/aff-cli/src/server_mode.rs`, `crates/aff-pcache/src/lib.rs`):**
  - Exported `aff_pcache::sha256_bytes` and added `VitEmbedCache` (`AFF_VIT_CACHE_CAP` env var, default `64` entries), keying normalized raw image bytes by SHA-256 to skip redundant ViT encodes (`7,185.6 ms` -> **`0.0 ms`** cached hit on `:8000` E2E; `vit_cache_lru_hit_and_eviction` unit test).
- **Vision-Aware Prefix Cache Restoration & Checkpointing Past Images (`crates/aff-cli/src/server_mode.rs`):**
  - Added `build_pcache_ids()` tagging visual-span token positions with unique bit-31 `0x8000_0000` hashed identifiers, removing `first.start.min(n_pre)` lookup caps and `pv_count == 0` publish blocks across lookup, restore, promote, stride checkpoints, deferred snapshots, think-close checkpoints, and post-send publishes while retaining exact block uniqueness past image turns (live E2E: `1,487/1,499` prompt tokens restored across `2` blocks past image, Turn 2 `15.91 s -> 0.94 s`, **`16.9×` speedup**; unit tests `vision_pcache_ids_distinct_and_deterministic`, `vision_pcache_roundtrip_restore_past_image`).
- **Literal Control-Token Guard (`crates/aff-tokenizer/src/lib.rs`, `crates/aff-chat/src/encode.rs`, `crates/aff-chat/src/lib.rs`, `crates/aff-ffi/src/text_draft.rs`):**
  - Added `Tokenizer::encode_literal` (ignores `added_special_tokens`), `SegmentKind::{Delim, Literal}`, `ChatMsg::image_count`, and `encode_chat_guarded_with_cache` (`AFF_LITERAL_USER_TOKENS=1` default) so untrusted user/tool content cannot forge `<｜User｜>`, `<｜Assistant｜>`, or `<|dsml|>` role/tool delimiters while preserving prompt formatting delimiters and grounding spans (`encode_literal_ignores_added_special_tokens`, `guarded_encoding_neutralizes_user_and_tool_control_tokens_but_keeps_grounding_and_images`, live E2E `finish=stop`).
- **Placement Hysteresis & Native `1214-v2` Re-Quantization (`deploy/run.sh`, `deploy/deepseek-v41-affinity.service`, `VERSION`, `Cargo.toml`, `Dockerfile`, `CMakeLists.txt`):**
  - Updated `--placement-hysteresis 2.2 --placement-min-gain 4.5` (from `1.6 / 3.0`), reducing re-promotion churn from `97%` (`192` moves / `1,000` ticks, `2.28 GiB` H2D) in live monitoring down to `59–62%` (`143–148` moves / `1,000` ticks, `1.69–1.76 GiB` H2D).
  - Calibrated `imatrix-1214-native.gguf` (`512 × 512 = 262,144` tokens at `166.0 tok/s` on `model-uc-1214-mxfp4mix.aff`), re-quantized all `40` layers of `model-uc-1214.aff` (`1214-v2`, `205,428,621,312 B`, `flags profile`), and extracted standalone `vision.safetensors` (`925.6 MiB`, `0.7 ms` `1`-shard load vs `128.7 ms` `34`-shard raw).

### Benchmarks & Verification (`v6.12.0`, Dual R9700, `c8192`)
- **Quality (`--kl-eval`, `8,183` pos, `l16k.txt`, `--dspark off`):** `1214-v2` **`ppl = 1.963556`** (`mean_nll = 0.674757`), improving by **`-0.90%` PPL** (`-0.009002` NLL) over `1214-v1` (`1.981312`) and `-0.90%` (`-0.009083` NLL) over proxy-calibrated `1214 mxfp4mix` (`1.981472`).
- **Paired `bench_pp_tg.py` (`1214-v2` vs `1017-MoonMath` on `v6.12.0`, `hysteresis=2.2/4.5`):**
  - `1214-v2`: `p4k` (`NGEN=16`) `682.8 / 24,592.1 pp` (`3.17 /` **`25.50` `tg2`**), `l4k` `752.0 / 9,926.0` (`18.17 / 31.45`), `l16k` `1,810.7 / 138,929.9` (`37.02 /` **`49.30` `+28.7%` vs `v1`**), `l64k` `2,621.3 / 594,659.6` (`39.60 /` **`44.08` `+7.9%` vs `v1`**), `code_edit` `1,571.1 / 38,685.2` (`24.41 /` **`34.32`**).
  - `1017-MoonMath`: `p4k` `736.9 / 19,446.3` (`3.06 / 18.24`), `l4k` `385.1 / 25,238.5` (`24.15 / 36.33`), `l16k` `1,404.1 / 102,260.9` (`28.63 / 40.95`), `l64k` `2,549.7 / 531,335.0` (`40.28 / 51.14`), `code_edit` `1,533.3 / 38,320.1` (`23.98 / 32.24`).
- **Paired `reasoning_effort="high"` (`75`) Intelligence (`12` Objective Tasks):** `1214-v2` **`12/12`** in **`274.1 s`** (`9,148` tok / `7,887` reasoning) vs `1017-MoonMath` **`12/12`** in `290.5 s` (`10,951` tok / `9,505` reasoning).
- **Verification Gates (`100% PASS`, `0` `hipError`):** **`143/143` Cargo** (`48` suites), **`6/6` CPU CTests (`0.10 s`)**, **`19/19` GPU+CPU CTests (`86.95 s`)**, `audit_elf.py` (`57,419` kernels, `0` spills/scratch, `0` flash2), `audit_cpu_isa.py --mode avx` (`0` violations across `9` targets), `aff-cfgcheck` (`rc=0`), `aff-fp8check` (`330` tensors, worst rel `4.32e-06`, `0` bad), `aff-exphash` (`15,360`), `aff-gpucheck --dq` (`988` matrices, worst rel L2 `2.183e-07`), and live `:8000` ViT/pcache/literal-guard E2E PASS.
- Report: [v6.12.0 ViT Cache, Vision Prefix Cache, Literal Guard & Native 1214-v2 Benchmarks](docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md).

## [6.11.1] - 2026-12-15 — "Multi-Image `role == \"tool\"` Vision, Prefix-Cached `pos0` Alignment & Remove `--repeat-penalty 1.1` (`138/138` Cargo, `0` ISA Violations)"

> [!IMPORTANT]
> **Hotfix Release (`v6.11.1`, Backward-Compatible with All `1214` & `1017` Artifacts):** Fixes two live-serving bugs caught in production Hermes Agent monitoring on `v6.11.0`: (1) `image_url` attachments sent in `role == "tool"` messages (or multiple images per turn, or following a prefix-cached text prefix at `s.pos > 0`) were dropped or misaligned in ViT prefill; (2) `--repeat-penalty 1.1 --repeat-last-n 96` caused numeric/path drift on repeated local paths (`fm1530 -> fm1543/fm1630/fm1830/fm1930`, `36.0.0 -> 36.0.1/36.6.0/36.12.0`). Zero model re-quantization required.

### Fixed & Changed
- **Multi-Image `role == "tool"` & `pos0`-Aligned ViT Prefill (`crates/aff-server/src/json.rs`, `crates/aff-engine/src/prefill.rs`, `crates/aff-cli/src/server_mode.rs`, `crates/aff-cli/src/bin/affinity.rs`, `crates/aff-engine/src/spec_decode.rs`):**
  - Extended `ChatMessage` with `images: Vec<String>` and updated `parse_chat_request` to extract all `image_url` blocks (and `<｜deepseek_image｜>` `data:image/...` strings) from both `role == "user"` and `role == "tool"` messages in exact request order (`image_data` preserved from the first image).
  - Updated `handle_request` to encode all user/tool images via `ViT::process_base64_image()`, log `vision: encoded N image(s) (M visual tokens in ... ms)`, prepend missing `<｜deepseek_image｜>` sentinels, expand all `129264` spans into `vision_spans: Vec<PrefillVision<'_>>`, and restore prefix cache only up to the first vision span (`first.start.min(n_pre)`) while keeping `pv_count == 0` guards on all prefix-cache writes.
  - Changed `forward_prefill` and `forward_prefill_simple` (`crates/aff-engine/src/prefill.rs`) from `Option<&PrefillVision<'_>>` to `&[PrefillVision<'_>]`, comparing global `init_pos + cur_base` / `pos0` (instead of chunk-relative `base`) against `vis.start..vis.start + vis.count` so vision embeddings align identically after prefix-cache restoration (`s.pos > 0`) or across multi-chunk prefill.
- **Remove `--repeat-penalty 1.1` Default & Respect Explicit Request `repeat_penalty: 1.0` (`crates/aff-server/src/json.rs`, `crates/aff-cli/src/server_mode.rs`, `deploy/run.sh`, `deploy/deepseek-v41-affinity.service`):**
  - Added `CompletionRequest::has_repeat_penalty` so an explicit request `"repeat_penalty": 1.0` overrides any non-1.0 CLI default instead of falling back.
  - Removed `--repeat-penalty 1.1 --repeat-last-n 96` from `deploy/run.sh` and `deploy/deepseek-v41-affinity.service` (keeping `--dry-delta 40` and all `--default-effort 75` / CACTUS flags). Paired 5-condition live A/B probes on `model-uc-1214.aff` (`temperature=1.0, top_p=0.95, top_k=0`) proved `--repeat-penalty 1.1` corrupted paths in every trial (`fm1543`/`fm1630`/`fm1930`, `36.0.1`/`36.6.0`/`36.12.0`), whereas `--repeat-penalty` off + `--dry-delta 40` produced `100%` exact literals (`6/6` `fm1530`, `4/4` `36.0.0`, `0` mutations).
- **Release Packaging & Tests (`VERSION`, `Cargo.toml`, `Dockerfile`, `CMakeLists.txt`, `crates/aff-server/src/lib.rs`):**
  - Bumped version to `6.11.1`, added unit test `parse_tool_images_and_repeat_penalty`, and verified **`138/138`** Cargo release tests across `48` suites with `0` AVX ISA violations.

## [6.11.0] - 2026-12-15 — "DeepSeek-V4.1-Flash-1214-UNCENSORED Support & Index-Aware DeepSeek ViT Loader (`34`-Shard SafeTensors Resolution, `1.9813` PPL, `40.84` `l64k tg2`, `19/19` CTests)"

> [!IMPORTANT]
> **New `1214` Model Support + Backward-Compatible `1017` Serving:** Adds native multi-shard DeepSeek ViT loading for **DeepSeek-V4.1-Flash-1214-UNCENSORED** (whose `266` vision/aligner/`image_*` tensors are spread across `34` shards `00001..00034` instead of `00001..00002`), parameterizes [`deploy/run.sh`](deploy/run.sh) (`MODEL_PROFILE=1214-q2|1214-mxfp4mix|1017-q2|1017-mxfp4mix`), and preserves 100% compatibility with existing `1017` `.aff` / `.dspark.aff` / `.engram` / `.affprof` artifacts and `2`-shard ViT checkpoints.

### Added & Changed
- **Index-Aware Multi-Shard DeepSeek ViT Loader (`crates/aff-vision/src/vit.rs`, `crates/aff-cli/src/bin/affinity.rs`):**
  - Replaced hardcoded `model-00001`/`00002-of-00048.safetensors` handles in `ViT` with `shards: Vec<SafeTensorsFile>` and `LocatedTensor { shard_idx, tensor }`.
  - `ViT::load()` now resolves the `266` required BF16 vision/aligner/`image_*` tensors via three tiers: (1) standalone `vision.safetensors` (+ optional `00002`), (2) `model.safetensors.index.json` filtered strictly to the `266` ViT tensors and opened in parallel via Rayon (opening `34` shards on `1214`, never touching `188.8 GiB` Engram shards `00047`/`00048`), and (3) legacy `00001`/`00002` two-shard fallback.
  - Added `ViT::shard_count()`, updated startup log (`vision: DeepSeek ViT loaded from ... (32 layers, BF16, 34 shard(s))`), and added synthetic tests `vit_sharded_index_load_and_forward_synthetic` and `vit_standalone_safetensors_load` (`5/5` `aff-vision` tests pass).
- **Deployment Profiles & `1214` Quantization Validation (`deploy/run.sh`, `deploy/deepseek-v41-affinity.service`, `VERSION`, `Cargo.toml`, `CMakeLists.txt`, `Dockerfile`):**
  - Parameterized `deploy/run.sh` with `MODEL_PROFILE` (`1214-q2` default, plus `1214-mxfp4mix`, `1017-mxfp4mix`, `1017-q2`) and updated `deploy/deepseek-v41-affinity.service` to serve `DeepSeek-V4.1-Flash-1214-UNCENSORED` (`model-uc-1214.aff`, `--host-pool-mib 200000`, `--vram-elastic --vram-segment-mib 512`) on `deepseek-affinity:v6.11.0`.
  - Built and compared both `1214` containers (`model-uc-1214.aff` `191.32 GiB` `q2p875q4` vs `model-uc-1214-mxfp4mix.aff` `213.72 GiB` via `aff-quantize --reuse-aff`), proving `1214 q2p875q4` matches `mxfp4mix` in `--kl-eval` perplexity (`1.981312` vs `1.981472`) while delivering `+6–10%` faster prefill and `+15–36%` faster decode with `22.3 GiB` less host RAM.

### Benchmarks & Verification (`v6.11.0`, Dual R9700, `c8192`)
- **Side-by-Side `1214` Sweep (`bench_pp_tg.py`, `CKPT=1`):**
  - `1214 q2p875q4` (`model-uc-1214.aff`, `71.3 s` boot, `1.72 s` SDMA slabs, `3,477 + 159 = 3,636` resident + `464` loan, `371.2 GiB` `AnonHugePages`): `p4k` (`NGEN=16`) `1,020.0 / 33,881.6 pp` (`19.89 / 25.72 tg`), `l4k` (`NGEN=64`) `1,134.3 / 32,769.5 pp` (`28.36 / 37.21 tg`), `l16k` `2,316.1 / 143,755.7 pp` (`31.80 / 38.32 tg`), `l64k` `2,558.7 / 544,120.7 pp` (`35.79 / 40.84 tg`), `code_edit` `1,557.9 / 43,309.8 pp` (`24.80 / 36.80 tg`), 4-prompt DSpark `44.20 s` (`23.17 tok/s` agg, `569/944 = 60.28%` acc, `0/4` refusals).
  - `1214 mxfp4mix` (`model-uc-1214-mxfp4mix.aff`, `73.2 s` boot, `1.71 s` SDMA slabs, `3,090 + 144 = 3,234` resident + `412` loan, `393.5 GiB` `AnonHugePages`): `p4k` `928.6 / 22,763.8 pp` (`17.58 / 22.43 tg`), `l4k` `1,029.4 / 29,982.9 pp` (`24.19 / 31.11 tg`), `l16k` `2,172.2 / 146,523.4 pp` (`27.29 / 31.83 tg`), `l64k` `2,419.3 / 503,006.2 pp` (`27.97 / 30.13 tg`), `code_edit` `1,422.4 / 38,894.7 pp` (`21.01 / 30.18 tg`), 4-prompt DSpark `51.42 s` (`19.91 tok/s` agg, `553/914 = 60.50%` acc, `0/4` refusals).
- **Quality (`--kl-eval`, `8,183` pos, `l16k.txt`, `--dspark off`):** `1214 q2p875q4` **`ppl = 1.981312`** (`mean_nll = 0.683759`) vs `1214 mxfp4mix` `ppl = 1.981472` (`mean_nll = 0.683840`, `ppl_ratio = 1.000081`, `median_top64_kl = 0.000012`, `92.57%` top-1 agreement).
- **Verification Gates (`100% PASS`, `0` `hipError`):** **`137/137` Cargo** (`48` suites), **`6/6` CPU CTests (`0.12 s`)**, **`19/19` GPU+CPU CTests (`89.47 s`)**, `audit_elf.py` (`57,419` `gfx1201` kernels across `7` ELFs / `14` code objects, `0` spills/scratch, `0` flash2 violations, `buffer_load_b96 count: 86`), `audit_cpu_isa.py --mode avx` (`0` violations across `12` targets), `aff-vitcheck` PASS on both raw `1214` (`145.5 ms`, `92` tokens, `0` NaNs) and `1017` (`71.0 ms`, `0` NaNs), `aff-cfgcheck` (`rc=0`), `aff-fp8check` (`330` tensors, worst rel `4.32e-06`, `0` bad), `aff-exphash` (`15,360`), `aff-engramcheck --gather` (`188.8 GiB`), `aff-gpucheck --dq` on `model-uc-1214.aff` (`988` matrices, worst rel L2 `2.183e-07`), live E2E PNG vision (`btn_docs.png` + red/blue PNG), tool calling, arithmetic (`17*23 -> 391`), elastic `/v1/vram` (`3,477 -> 1,484 -> 3,477` and `3,090 -> 1,504 -> 3,090`), and `100%` 2 MiB THP (`0` `hipError`).
- Report: [v6.11.0 DeepSeek-V4.1-Flash-1214 & Index-Aware ViT Loader](docs/v6.11.0-deepseek-1214-vision-benchmark.md).

## [6.10.0] - 2026-12-06 — "Dual-PCIe3 SDMA Fast Startup (`-23.6%` Boot / `~8.3×` Slabs), Decode-Only Fused GU+SwiGLU, MXFP4 PS V2 & `gfx1201` Track C (`43.58` `+9.6%` Cold `l4k`, `20.88` `+31.5%` / `22.88` `+22.2%` `p4k`, `43.90★` `CKPT=1` `l16k`, `1.9693` PPL, `19/19` CTests)"

> [!IMPORTANT]
> **Upgrading from `v6.6.0`, `v6.7.0`, `v6.8.0`, or `v6.9.0` — No Re-Quantization & No Weight Re-Download Required:** Existing **`mxfp4mix`** (`model-moonmath-1017-mxfp4mix.aff`, `213.72 GiB`, serve with `--host-pool-mib 240000`) and **`q2p875q4`** (`model-moonmath-1017.aff`, `190.4 GiB`) model containers, `.dspark.aff` draft weights, `.engram` tables (`188.83 GiB`), and `.affprof` placement profiles load directly with zero weight changes (`AFF_FAST_STARTUP=1` and `AFF_MXFP4_DEINTERLEAVE=1` operate strictly in RAM/VRAM at load time). Users upgrading directly from `<= v6.5.0` still need `mxfp4mix/` per the `[v6.6.0]` notes below.

Dual-PCIe 3.0 startup acceleration, decode-only MoE fusion, `gfx1201` kernel optimization, and 20 Hz GPU telemetry release (`29c8c6d` on `feat/v6.10.0-pcie-sdma-gfx1201`, Docker `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.10.0`, `sha256:dd954ddad0efb4ca3849c0f46c9224af8e4b0b5823731d2914b547a1f362f082`, build stamp `2026-12-06T21:38:00Z`), built from `AFF_TRACE` root-cause profiling (`74.6%` device time in PCIe-streamed `x_gu + x_down` vs `2.3%` resident) and 3 rounds of paired hardware ablations. Cuts cold startup **`-23.6%`** on `mxfp4mix` (`102.701 s -> 78.513 s`, **`1.77 s` SDMA slab upload `~8.3×` faster**), **`-19.8%`** on `mxfp4mix_ckpt` (`83.658 s`), and **`-16.3%`** on `q2p875q4` (`77.694 s`), sets an **all-time cold-cache `mxfp4mix` `l4k tg2` record (`43.58 tok/s` `+9.64%`, beating `v6.9.0` warm `CKPT=1` `43.48`)**, surges `p4k tg2` (**`20.88` `+31.49%` `mxfp4mix`**, **`22.88` `+22.22%` `q2p875q4` record**), sets a warm `CKPT=1` **`l16k tg2` record (`43.90 tok/s★` `+1.71%` vs `v6.9.0`, `+10.66%` vs `v6.7.0`)**, cuts `q2` decode latency **`-7.4%..-14.2% ms/blk`** across `16K–64K`, lowers `--kl-eval` perplexity to **`1.969280`** (`-0.000443` NLL vs `v6.9.0`), and locks `12` hardware-ablated candidates opt-in OFF (`=0`).

### Added & Changed
- **Dual-PCIe3 Batched SDMA & Parallel NUMA Fast Startup (`AFF_FAST_STARTUP=1`, `crates/aff-placement/src/host_pool.rs`, `crates/aff-cli/src/bin/affinity.rs`, `src/gpu/static_placement.hip`, `crates/aff-engram/src/lib.rs`):**
  - Eliminates double disk reads by loading `HostExpertPool` upfront on up to `44` NUMA-0 THP pre-touch threads (`32.07 s -> 20.94 s`), uploads static + bonus expert slabs across both PCIe 3.0 x16 cards via asynchronous batched dual-PCIe SDMA (**`14.7 s -> 1.76–1.77 s`, `~8.3×` faster**, lifting total static placement to `6.11–6.63 GB/s` in `7.0–7.6 s`), and warms `188.83 GiB` NUMA-1 `PackedThp` Engram tables across `24` threads (`AFF_ENGRAM_WARM_THREADS`, `42.72–43.09 s` vs `45.07 s` at 8T).
- **Decode-Only Fused Gate+Up+SwiGLU+E4M3, MXFP4 PS V2 & Per-Layer Async Engram (`src/gpu/{expert_kernel,static_placement}.hip`, `crates/aff-engine/src/prefill.rs`):**
  - `AFF_MOE_FUSE_GU_SWIGLU=1`: Dispatches single-pass `expert_gemm_gu_swiglu_q8_hip` strictly on narrow decode (`nb_tok <= 16` / active buckets `max_nt <= 16`; `=2` opts prefill in), eliminating `bg_`/`bu_` BF16 VRAM round-trips and `moe_swiglu_quant_split` launches on decode while preserving high-occupancy unfused `MT=2, NT=4` on wide prefill (`+12.2%` `l4k tg2` over `=0` in `ab_rc2`).
  - `AFF_MXFP4_PS_V2=1`: Hoists wave-uniform `16 B` `fields` loads to scalar `s_load_b128` (`__builtin_amdgcn_readfirstlane`), hoists `e8m0_to_f32` conversions outside `j`, and deepens `h32` prefetch to 2 stages.
  - `AFF_ENGRAM_ASYNC_PER_LAYER=1`: Enables per-layer asynchronous Engram host/device overlap in `prefill.rs`.
- **Track C `gfx1201` Dense, Attention, Indexer, Engram & Draft LM-Head Optimizations (`src/gpu/{attn_flash,attention_gpu,batch_kernels,dense_gpu,engram_gpu,indexer_gpu}.hip`, `crates/aff-engine/src/dspark.rs`):**
  - Extends `AFF_FLASH_DECODE_WAVES=1` (`(4,6)` / `(8,16)`) to `NT=2` target decode; enables `AFF_DSPARK_Q_E4M3=1` (when `AFF_DRAFT_FLASH=1`) + `AFF_DRAFT_KV_FP8_WMMA=1` + `AFF_DSPARK_HIP_GRAPH_V2=1`; enables `AFF_DENSE_PINGPONG_NT1=1` (`kPingPong` `-28` VGPRs at `NT=1`), `AFF_SMALL_M_DOT2=1` (`v_dot2_f32_bf16` on `120×/blk` small-M BF16 GEMMs), `AFF_KV_COMMIT_FAST=1` (IEEE-754 bit-ceil + `v_cvt_pk_fp8_f32` + `uint32` stores), `AFF_IDX_NT_SCORE=1` (`TH_STORE_NT` on `512 MiB` indexer scores), `AFF_ENGRAM_64WG=1` (`4 -> 64` WGs on `engram_gate`), `AFF_ENGRAM_WKV_NT=1` (`TH_LOAD_NT` on `75 MiB` `engram_wkv` + `512 KiB` P2P BAR), and `AFF_LMHEAD_PS_V2=1` (FP8×FP8 WMMA on preshuffled **`draft_head`** while locking `AFF_LMHEAD_PS_TARGET=0` & `AFF_LMHEAD_BF16_WMMA_MIN_T=4` so target logits keep exact FP32 precision).
- **12 Hardware-Ablated Opt-In Gates Locked Default OFF (`=0`) After Round 1–3 Diagnostics (`diag_rc1_clean`, `ab_rc2`, `ab_rc3`, `diag_gv2`):**
  - Reverted **`AFF_PREFETCH_BESIDE=0`** (`462da84 -> 29c8c6d` + `!impl_->capture_active` guard in `tp_allreduce.hip`) after `diag_gv2` caught a `+10` to `+41 ms/blk` (`151.1 vs 110.0 ms/blk` `l64k_2`, `-4.9%` `suite_c` acc) collision inside HIP Graph V2 capture — recovering `+7.32%` `mxfp4mix` `l64k tg2` (`40.15 -> 43.09`), `+5.57%` `l4k tg2` (`41.28 -> 43.58`), and `+20.93%` `q2 p4k tg2` (`18.92 -> 22.88`).
  - Also locked `AFF_PREFILL_SDMA_RING=0` (`-25%` `l16k pp1` in `ab_rc2`), `AFF_DECODE_SDMA_PRESTAGE=0` (`36.23 -> 27.06 / 31.89` `l16k tg2` in `ab_rc3`), `AFF_ROUTER_PRE_SHEXP=0` (`D.stream`/`D.sstream` race), `AFF_LEAD_GATE_NONBLOCK=0` (starved placement `2,280 -> 255` ticks), `AFF_LOAN_ATTN_WINDOW=0`, `AFF_BONUS_EP_FULL=0`, `AFF_EXPERT_HALFTR_DEDUP=0` / `AFF_EXPERT_BUF_V2=0` (`-13%/-19%`), `AFF_MOE_LOWM_SPLITK=0`, `AFF_FLASH_PREFILL_2T=0` (`-4.3%`), and `AFF_LMHEAD_PS_TARGET=0`.

### Benchmarks, Telemetry & Verification (`v6.10.0` @ `29c8c6d`, Dual R9700, `c8192`)
- **20 Hz Virtual Hermes Power & `AFF_TRACE` Profile:** `AFF_TRACE` proves `x_gu + x_down` (`30.58 s`) over PCIe 3.0 x16 accounts for `74.6%` of device time (`326,000` hybrid tiles vs `2.3%` resident), capping TDP at `134.7–157.0 W` (`57.3–66.8%` of `235 W`) and `9.5–11.9%` GDDR6 `mem_busy`. On cold `hermes_short_code_dspark` (`cached=0`), `v6.10.0` boosts prefill `gpu_busy` (`94.6%/93.2% -> 96.7%/95.4%`), clocks (`3378/3321 -> 3475/3450 MHz`), and power (`+6.9–10.1 W` prefill / `+1.4–4.0 W` decode); on warm `CKPT=1` multi-turn (`16.3K / 17.5K / 46.1K`), TTFT drops to `0.168 s / 0.110 s / 0.191 s`.
- **Selective `mxfp4mix` (`summary_v610.json`, Cold & `ckpt=1`):**
  - Cold (`3,237 + 84 = 3,321` resident / `412` loan; live `:8000` `3,284 + 88 = 3,372` in `86 s`): **`78.513 s` startup (`-23.6%`)**, **`1.77 s` SDMA slabs (`~8.3×`)**, **`l4k tg2` `43.58` ALL-TIME COLD RECORD (`+9.64%` vs `v6.9.0`, `+9.11%` vs `v6.7.0`)**, **`p4k tg2` `20.88` (`+31.49%`)** / `pp1` `865.3` (`+1.79%`), `l16k` `2,232.5 / 2,309.9` (`tg1` `36.78` `+3.08%`, `tg2` `34.48`), `l64k` `2,492.1 / 5,096.7` (`tg2` `43.09`), `code_edit` `1,438.6` (`+0.84%`) / `1,542.9` (`379.6 vs 388.8 ms/blk`), `suite_c` `47.78 s` (`325` blk, `75.32%` acc, `147.02 ms/blk`, `cpp_bug` `11.89 s` `-2.1%`).
  - Warm `ckpt=1` (`mxfp4mix_ckpt`): `83.658 s` startup (`-19.8%`, `1.76 s` slabs), **`l16k tg2` `43.90★` ALL-TIME RECORD (`+1.71%` vs `v6.9.0`, `+10.66%` vs `v6.7.0`)** at `117,949.9 tok/s` `pp2` (`0.1 s`), `l4k` `996.8` (`+0.78%`) / `33,559.2` (`0.1 s`, `tg` `25.70` `+1.90%` / `42.97`), `p4k` `850.7` / `15,490.7` (`0.2 s`, `tg2` `16.08` `+0.31%`).
- **`q2p875q4` Full Sweep (`model-moonmath-1017.aff`):** `77.694 s` startup (`-16.3%`, `1.77 s` SDMA slabs, `7.0 s` placement `6.63 GB/s`), `3,650 + 95` (`3,745`) resident + `464` loan (`1,410.2 MiB/card`), **`p4k tg2` `22.88` ALL-TIME RECORD (`+22.22%`, `pp1` `950.6` `+1.10%`)**, **`l64k` `2,656.0 pp1 (+0.66%) / 5,437.4 pp2 (+0.02%) / 48.91 tg1 (+0.87%)`** (`tg2` `77.4 vs 83.6 ms/blk` **`-7.4%`**), **`l16k` `2,407.4 pp1 (+0.54%)`** (`102.5/106.0 vs 119.4/117.0 ms/blk` **`-14.2% / -9.4%`**), `l4k` `1,305.3 pp2` (`+0.37%`), `code_edit` `1,695.2 pp2` (`+0.18%`), `suite_c` `40.98 s` (`328` blk, `73.03%` acc, `124.94 ms/blk`, `24.99 agg / 25.40 str`).
- **Quality (`--kl-eval`, `8,183` pos, `29c8c6d`, `--dspark off`):** **`cand_ppl = 1.969280`** (improves over `v6.9.0` `1.970152` by **`-0.000443` mean NLL**, `ppl_ratio 0.999558`, `95.60%` top-1; `-0.000293` vs `v6.8.0` `1.969857`; `-0.000167` vs `v6.6.0` `1.969608`; `-0.001467` vs `q2p875q4` `1.972171`; `-0.010119` vs `mxfp4all` `1.989309`).
- **Verification Gates (`100% PASS`, `exit 0`):** **`135/135` Cargo (`21` non-zero test binaries)**, `6/6` offline CPU CTests (`0.10 s`), **`19/19` GPU+CPU CTests (`104.35 s`)**, `audit_elf.py` (`57,419` `gfx1201` kernels across `14` code objects, `0` spills/scratch across all `7` ELFs, `0` flash2 violations, `buffer_load_b96 count: 86`), `audit_cpu_isa.py --mode avx` (`0` violations across `12` targets), **`N0=100.0%` / `N1=100.0%` (`188.83 GiB` `PackedThp`, `0` `FilePmdMapped`)**, elastic `/v1/vram` (`[1,841, 1,672]` -> `3,237 == 3,237` slots / `3,321` resident, `45,340 == 45,340 MiB`), **`30/30` BOS (`total_bos_hits=0`)**, **`func_verify 3/3`**, **`DRY 3/3`**, **`probe_bug567` (`all_pass: true`, `24.7 t/s`)**, live `:8000` healthy (`v6.10.0 @ 29c8c6d`, `3,372` resident, `[384, 386]` MiB free), **`0` `hipError`**.
- **Split Progression SVGs & Benchmark Report:** Replaced crowded single-SVG progression with 4 dedicated dark-theme SVGs ([`perf-decode-tg.svg`](docs/assets/perf-decode-tg.svg), [`perf-prefill-pp.svg`](docs/assets/perf-prefill-pp.svg), [`perf-dspark-spec.svg`](docs/assets/perf-dspark-spec.svg), [`perf-mxfp4mix-ckpt.svg`](docs/assets/perf-mxfp4mix-ckpt.svg) with dedicated `★` `CKPT=1` isolation), preserving `docs/assets/performance-progression.svg` untouched for legacy links; full methodology in [v6.10.0 Dual-PCIe3 SDMA & gfx1201 Benchmark](docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md).

#### `v6.9.0` vs `v6.10.0` Summary (`q2p875q4` & `mxfp4mix`)

| Metric | `v6.9.0` `q2` | `v6.10.0` `q2` (`Δ`) | `v6.9.0` `mxfp4mix` | `v6.10.0` `mxfp4mix` (`Δ`) |
|---|---:|---:|---:|---:|
| **Weights / NUMA** | `190.4G` · `N0/N1=100%` | Same files · **`N0/N1=100%`** | `213.72G` · `N0/N1=100%` | Same files · **`N0/N1=100%`** |
| **Cold Boot / SDMA Slabs** | `92.824 s` (`14.2 s` total) | **`77.694 s (-16.3%)`** · **`1.77 s` (`7.0 s` `2.03×`)** | `102.701 s` (`14.7 s` total) | **`78.513 s (-23.6%)`** · **`1.77 s` (`7.5 s` `1.96×`)** |
| **Resident + Loan Slots** | `3,672` + `464` loan | **`3,650+95` (`3,745`)** + `464` loan | `3,256+59` (`3,315`) + `412` | **`3,237+84` (`3,321`)** (`3,372` live `:8000`) |
| **`p4k` Cold (`pp1` · `tg2`)** | `940.3` · `18.72` | **`950.6 (+1.10%)` · `22.88 (+22.22%)` REC** | `850.1` · `15.88` | **`865.3 (+1.79%)` · `20.88 (+31.49%)`** |
| **`l4k` Cold (`pp1/pp2` · `tg2`)** | `1,098.4 / 1,300.5` (`51.70`) | `1,095.6 /` **`1,305.3 (+0.37%)`** (`48.80`) | `996.3 / 1,170.5` (`39.75`) | `992.8 / 1,153.1` (**`43.58 +9.64%` REC**) |
| **`l16k` Cold (`pp1/pp2` · `tg1/tg2`)** | `2,394.5 / 2,508.7` (`47.86 / 55.76`) | **`2,407.4 (+0.54%)`** / `2,494.9` (**`-14.2% / -9.4% ms/blk`**) | `2,245.6 / 2,317.9` (`35.68 / 42.29`) | `2,232.5 / 2,309.9` (**`36.78 +3.08%`** / `34.48`) |
| **`l64k` Cold (`pp1/pp2` · `tg1/tg2`)** | `2,638.6 / 5,436.2` (`48.49 / 51.78`) | **`2,656.0 (+0.66%) / 5,437.4`** (**`48.91 +0.87%`** · **`-7.4% ms/blk`**) | `2,499.0 / 5,112.4` (`43.92 / 44.19`) | `2,492.1 / 5,096.7` (`39.77 / 43.09`, `107.9 ms/blk`) |
| **`code_edit` (`pp1/pp2` · `ms/blk`)** | `1,583.4 / 1,692.2` (`215.4 ms/blk`) | `1,575.7 /` **`1,695.2 (+0.18%)`** (**`209.3 ms/blk -2.8%`**) | `1,426.6 / 1,545.6` (`388.8 ms/blk`) | **`1,438.6 (+0.84%)`** / `1,542.9` (**`379.6 ms/blk`**) |
| **Warm `ckpt=1` `l16k tg2` (`pp2`)** | — | — | `43.16★` (`120,103.6`, `0.1 s`) | **`43.90★ (+1.71% / +10.66% vs v6.7)` REC** (`117,949.9`) |
| **DSpark `suite_c` / `--kl-eval`** | `39.28 s` (`75.64%`) | `40.98 s` (`124.94 ms/blk`, `73.03%`) | `46.27 s` / `1.970152` | `47.78 s` (`cpp_bug -2.1%`) / **`1.969280` (`-0.000443` NLL)** |

- **Pros:**
  - Zero weight re-download / re-quantization from `v6.6.0`–`v6.9.0`.
  - Cuts cold startup **`-23.6%`** (`102.7 s -> 78.5 s`) via `44T` NUMA-0 THP population, **`~8.3×`** batched dual-PCIe3 SDMA slab upload (`14.7 s -> 1.77 s`), and `24T` NUMA-1 Engram warming (`42.7 s`).
  - Sets new records on **`mxfp4mix` cold `l4k tg2` (`43.58` `+9.64%`, exceeding `v6.9.0` warm `CKPT=1`)**, **warm `CKPT=1` `l16k tg2` (`43.90★` `+1.71%` / `+10.66%` vs `v6.7`)**, **`q2` `p4k tg2` (`22.88` `+22.22%`)** & **`l64k pp1` (`2,656.0`)**, and **`mxfp4mix` `p4k tg2` (`20.88` `+31.49%`)**, while improving `--kl-eval` PPL (`1.969280`) and keeping `100%` release gate compliance (`135/135` Cargo, `6/6` CPU, `19/19` CTests `104.35 s`, `57,419` ELF `0` spills, `0` AVX leaks, elastic `3,237 == 3,237`, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError`).
- **Cons:**
  - `AFF_PREFILL_SDMA_RING=0` and `AFF_DECODE_SDMA_PRESTAGE=0` stay gated OFF on dual-R9700 PCIe 3.0 x16 where `x_gu + x_down` streaming saturates the link (`-25%` prefill and `-12%..-25%` `16K` decode when forced ON); `v6.9.0` retains the single-run `q2` `suite_c` (`39.28 s`) and `l16k tg2` (`55.76`) raw wall peaks while `v6.10.0` dramatically lowers `p4k`, cold `l4k`, `CKPT=1 l16k`, and startup time.
- **Conclusion:** Upgrade directly from `v6.6.0`–`v6.9.0` with no weight changes to gain `-16%..-24%` faster cold boot (`~8.3×` SDMA slabs), faster cold/warm decode (`43.58` cold `l4k`, `43.90★` `CKPT=1 l16k`, `20.88`/`22.88` `p4k`), lower perplexity (`1.969280`), and 4 clear split progression charts.

## [6.9.0] - 2026-12-06 — "ROCm CLR Bypass, Direct Coherent Signal Drain, DSpark HIP Graph V2 & Staged LM-Head WMMA (`39.28 s` / `26.61` Stream `q2` Record, `46.27 s` / `+15.07%` `l16k tg2` `mxfp4mix`, `+24.33%` Warm-Ckpt `p4k`, `19/19` CTests)"

> [!IMPORTANT]
> **Upgrading from `v6.6.0`, `v6.7.0`, or `v6.8.0` — No Re-Quantization & No Weight Re-Download Required:** Existing **`mxfp4mix`** (`model-moonmath-1017-mxfp4mix.aff`, `213.72 GiB`, serve with `--host-pool-mib 240000`) and **`q2p875q4`** (`model-moonmath-1017.aff`, `190.4 GiB`) model containers, `.dspark.aff` draft weights, `.engram` tables (`188.83 GiB`), and `.affprof` placement profiles load directly with zero weight changes (`AFF_MXFP4_DEINTERLEAVE=1` unpacks nibbles transparently in memory at load time). Users upgrading directly from `<= v6.5.0` still need `mxfp4mix/` per the `[v6.6.0]` notes below.

ROCm CLR bypass, CWSR-safe coherent synchronization, TP=2 DSpark HIP Graph V2, and RDNA 4 kernel release (`e4fd19a` on `feat/v6.9.0-rocm-bypass-r9700`) built from a **71-API / 1,517-callsite ROCm CLR inventory** and **9-mechanism `amdkfd` / peer-repo synthesis**, setting an all-time **`q2p875q4` `suite_c` record (`39.28 s`, `26.61 tok/s` `mean_tg_stream` / `26.07` agg, `75.64%` acc, `316` blk `-6.78%`)** alongside **`55.76` `l16k tg2`** / **`51.78` `l64k tg2`** / **`51.70` `l4k tg2`**, lifting selective **`mxfp4mix` `l16k tg2` `+15.07%` (`42.29 tok/s`)**, **`l64k tg1/tg2` `+12.01% / +4.30%` (`43.92 / 44.19`)**, standalone **`suite_c` `-2.71%` (`46.27 s`, `75.73%` acc `+3.66 pp`)**, and warm **`mxfp4mix_ckpt` `p4k pp2` `+24.33%` (`24,366.2 tok/s`)**, while gating 5 ablated experimental toggles opt-in `=0`.

### Added & Changed
- **ROCm CLR Hot-Path Bypass, CWSR-Safe Signal Drain, P2P BAR Memset & SDMA Kick (`src/gpu/{hip_common.h,vmem.hip,dense_gpu.hip,static_placement.hip}`):**
  - `AFF_FAST_HIP_DISPATCH=1`: Defines single-TU shared TLS `aff_tls_dev_slot()` in `vmem.hip` so `aff_set_device()` / `aff_get_device_cached()` short-circuit redundant `hipSetDevice` (`298`) and `hipGetDevice` (`37`) calls while `HipDeviceGuard` reads true `hipGetDevice(&prev)` and restores via `aff_set_device_force()`; `AFF_HIP_LAUNCH_CHECK()` skips `135` per-launch `hipGetLastError()` checks unless `AFF_DEBUG_HIP_LAUNCH=1` (`=0` default).
  - `AFF_DIRECT_SIGNAL_DRAIN=1`: Emits 1-thread `aff_signal_drain_kernel` (`__threadfence_system()` + monotonic `h_drain_seq`) at `BlockSite::{HeadSample, Head, DraftHead, HcRead}` and spins host CPU via `_mm_pause` for `150 µs` (`150000ll` ns) before `hipStreamSynchronize` fallback (strictly CWSR-safe under `amdgpu.cwsr_enable=0`: host waits, GPU waves never spin on CPU stores).
  - `AFF_FAST_MEMSET_P2P=1` + `AFF_STAGE_KICK=1`: Consolidates finegrained P2P buffers (`b_mk_fg`, `b_mk_flag`, `m_route_fg`, `route_fg_{eager,graph}_flag`, `b_head_argmax`) into 1 KFD BO + 1 coherent host page/rank (`p2p_fg_slab_alloc_dev()`, restoring `-9` lost Round-1 experts back to `3,256 + 59 = 3,315` `mxfp4mix` / `3,672` `q2`); replaces memsets/peer copies with `seed_pre_identity_kernel`, `std::swap(d_pre, d_pre_prev)`, and `p2p_route_done_token()` BAR stores; adds `sp_stage_kick(hipEventQuery)` SDMA doorbell nudge.
- **DSpark HIP Graph V2 Solved (`AFF_DSPARK_HIP_GRAPH_V2=1`, `src/gpu/{dense_gpu,static_placement}.{h,hip}`):**
  - Captures multi-stage TP=2 DSpark verification (`hipStreamCaptureModeRelaxed`) across `D.stream -> D.sstream -> D.stream` (`ev_sd`) with pre-uploaded router biases (`ensure_router_biases_uploaded()`) and fixed-address coherent P2P BAR route flags (replacing `hipMemcpyPeerAsync` inside graphs); measured `46.63 s` vs `47.80 s` (`-2.45%`, `0` `hipError`) in dedicated GPU probe, solving the `v5.12.0`–`v6.8.0` capture regression.
- **Load-Time MXFP4 Nibble Deinterleave, Staged BF16 WMMA LM Head & Split Flash Occupancy (`src/gpu/{expert_kernel,batch_kernels,attn_flash}.hip`):**
  - `AFF_MXFP4_DEINTERLEAVE=1`: Deinterleaves MXFP4 nibble pairs (`mxfp4_deinterleave_u32`) in RAM during `mxfp4_preshuffle_plane_host()` at startup, cutting inner-loop `v_perm_b32` unpacks by `-50%` with zero on-disk changes.
  - `AFF_LMHEAD_STAGED_WMMA=1` (`+ AFF_LMHEAD_BF16_WMMA_MIN_T=4`): Adds `lmhead_fp8_g128_bf16_wmma_kernel` (`64×136 B` + `16×128` XOR-swizzled BF16 = `12,800 B` LDS, `waves_per_eu(8,12)`, `10` waves/EU) using bit-exact `lmhead_e4m3_4_to_bf16x2` (`v_cvt_pk_f32_fp8` + `v_perm_b32`) for `T >= 4`.
  - `AFF_FLASH_DECODE_WAVES=1`: Applies `waves_per_eu(4, 6)` on decode `flash_kernel<2>` (`n <= 16`) + `(8, 16)` on `flash_combine_kernel` while leaving prefill waves (`AFF_FLASH_PREFILL_WAVES=0`) at `(1, 16)`.
- **Paiton Render Cache, Canonical `DigitVocabTable` SAM, Monotonic `surv_ema` & `amdkfd` Preflight (`crates/aff-{chat,draft,engine,cli}`):**
  - `AFF_RENDER_TOKEN_CACHE=1` (`crates/aff-chat/src/encode.rs`): Adds `256`-entry LRU `RenderTokenCache` keyed by dual-64-bit `DigestKey` on `>= 512`-byte special-token-bounded spans (`paiton-vllm-plugin` `5faf40f`).
  - `AFF_SAM_PROGRESSION=1` (`crates/aff-draft/src/sam.rs`): Fixes Round-1 raw BPE ID prose hijacks (`78.4% -> 29.5%` acc crash) with canonical `"0".."9999"` `DigitVocabTable` lookup + `<= 24`-token tail scan.
  - `AFF_SPEC_QUAD_INIT=1` (`crates/aff-engine/src/spec_decode.rs`): Adds gentle quadratic cost prior (`ALPHA=0.08, GAMMA=0.006`) on `!restored` requests plus monotonic `surv_ema[q] = b.surv_ema[q].max(init_surv[q])` restore across requests (`75.73%` `mxfp4mix` / `75.64%` `q2` `suite_c` acc).
  - `AFF_KFD_PREFLIGHT=1` (`crates/aff-cli/src/cli.rs`): Probes `/sys/class/kfd/kfd/topology/nodes`, PCIe BDFs, and `/sys/class/kfd/kfd/proc` contenders upfront and auto-applies `gfx12xx` `GPU_MAX_HW_QUEUES=1` (`AFF_KEEP_HW_QUEUES=1` overrides).
- **5 Hardware-Ablated Opt-In Toggles Defaulted OFF (`=0`):**
  - Gated `AFF_DEBUG_HIP_LAUNCH=0`, `AFF_FLASH_PREFILL_WAVES=0` (overflowed `32 KiB` RDNA 4 L0 vector cache on `l64k` prefill), `AFF_TP_AR_WHT6=0` (`STAGES=1` opt-in; 4-stage WHT64 added `320` PCIe 3.0 spin-syncs/chunk costing `-5.5%..-8.8%` `l16k`/`l64k` prefill), `AFF_HCN_V41_SINGLE_LAUNCH=0` (`hcn_v41_collapse_norm_fused_kernel` 20-block agent barrier spin added `+17.48 ms/blk`: `128.84 -> 146.32`), and `AFF_DRAFT_CONF_STOP=0` (`AFF_DRAFT_CONF_TAU=0.06` opt-in). Also added `target` to `.dockerignore` (`-2.9 GiB` Docker context).

### Benchmarks & Verification (`v6.9.0` @ `e4fd19a`, Dual R9700, `c8192`)
- **Selective `mxfp4mix` (`summary_v690.json`, Cold & `ckpt=1`):**
  - Cold: `l16k` **`2,245.6 / 2,317.9` (`tg2 42.29` `+15.07%`)**, `l64k` `2,499.0 / 5,112.4` (**`tg1 43.92` `+12.01%` / `tg2 44.19` `+4.30%`** vs `v6.8.0`, `+5.67%` vs `v6.7.0`; `rc2_ablate1` peaked at **`2,509.9 / 5,141.5`**), `l4k` `996.3 / 1,170.5`, `code_edit` `1,426.6 / 1,545.6`, `p4k` (`NGEN=16`) `850.1 / 968.1` (`12.57 / 15.88`; `rc3` `15.76 / 19.69` `+20.95%` `tg1`), **`suite_c` `46.27 s` (`-2.71%`, `325` blk `-2.99%`, `75.73%` acc `+3.66 pp`, `22.69 tok/s` `mean_tg_stream` / `22.13` agg, `json_schema` `99.0%` / `26.80 tok/s`)**.
  - Warm `ckpt=1` (`mxfp4mix_ckpt`): `p4k` `866.1` / **`24,366.2` (`0.2 s`, `+24.33%` vs `v6.8.0`, `+40.46%` vs `v6.7.0`)** `tg 12.72 (+10.61%) / 16.03`, `l4k` `989.1` / `43,608.5` (`0.1 s`, `tg2 43.48`), `l16k` `2,222.4` / `120,103.6` (`0.1 s`, `tg2 43.16` `+8.80%` vs `v6.7.0`).
- **Previous `q2p875q4` Full Sweep (`model-moonmath-1017.aff`):** `3,672` base + `464` loan (`1,410.2 MiB/card`), `N0=100.0%` / `N1=100.0%`, **`suite_c` `39.28 s` ALL-TIME RECORD (`-2.22%` vs `v6.8.0`, `316` blk `-6.78%`, `75.64%` acc `+1.67 pp`, `26.61` `mean_tg_stream` / `26.07` agg, `json_schema` `30.79 tok/s` `96.2%` acc)**, `l16k` `2,394.5 / 2,508.7` (**`tg1 47.86` `+12.72%` / `tg2 55.76` `+1.42%` vs `v6.8.0` / `+19.55%` vs `v6.7.0`**), `l64k` `2,638.6 / 5,436.2` (**`tg2 51.78` `+1.07%` vs `v6.8.0` / `+19.72%` vs `v6.7.0`**), `l4k` **`1,098.4 / 1,300.5` (`tg2 51.70` `+4.11%`)**, `code_edit` **`1,583.4 / 1,692.2` (`tg1 31.43` `+2.24%`)**, `p4k` `940.3 / 1,083.1` (`tg2 18.72` `+3.94%`).
- **Quality (`--kl-eval`, `8,183` pos, `e4fd19a`, `--dspark off`):** `cand_ppl = 1.970152` (**`median_top64_kl = 0.000000`**, `mean_top64_kl = 0.000046`, **`99.66%` top-1 agreement vs `v6.8.0`**; `95.56%` vs `v6.7.0`; `95.42%` vs `v6.6.0`; `ppl_ratio 0.990370` vs `mxfp4all`; `ppl_ratio 0.998976` vs `q2p875q4`).
- **Verification Gates (`100% PASS`, `exit 0`):** **`134/134` Cargo (`48` runners)**, `6/6` offline CPU CTests (`0.12 s`), **`19/19` GPU+CPU CTests (`147.29 s`)**, `audit_elf.py` (`50,869` `gfx1201` kernels across `14` code objects, `0` spills/scratch, `0` flash2 violations, `buffer_load_b96 count: 60`), `audit_cpu_isa.py --mode avx` (`0` violations across `12` targets), **`N0=100.0%` / `N1=100.0%` (`188.83 GiB` `PackedThp`, `0` mmap)**, elastic `/v1/vram` (`3,256 == 3,256` slots / `3,315` resident, `45,436 == 45,436 MiB`), **`30/30` BOS (`total_bos_hits=0`)**, **`func_verify 3/3`**, **`DRY 3/3`**, **`probe_bug567` (`all_pass: true`)**, **`0` `hipError`**.
- Report: [v6.9.0 ROCm CLR Bypass & Benchmark](docs/v6.9.0-rocm-bypass-r9700-benchmark.md).

#### `v6.8.0` vs `v6.9.0` Summary (`q2p875q4` & `mxfp4mix`)

| Metric | `v6.8.0` `q2` | `v6.9.0` `q2` (`Δ`) | `v6.8.0` `mxfp4mix` (Rel) | `v6.9.0` `mxfp4mix` (`Δ`) |
|---|---:|---:|---:|---:|
| **Weights / NUMA** | `190.4G` · `N0/N1=100%` | Same files · **`N0/N1=100%`** | `213.72G` · `N0/N1=100%` | Same files · **`N0/N1=100%`** |
| **Resident + Loan Slots** | `3,683` + `464` loan | `3,672` + `464` loan (`1,410.2 M`) | `3,265+56` + `412` loan | `3,256+59` (`3,315`) + `412` loan |
| **DSpark `suite_c` (`4` prompts)** | `40.17 s` (`339`, `73.97%`, `26.10` str) | **`39.28 s` (`-2.22%`, `316`, `75.64%`, `26.61` str)** | `47.56 s` (`335`, `72.07%`) | **`46.27 s` (`-2.71%`, `325`, `75.73%`)** |
| **`l64k` Cold `pp1 / pp2` (`tg2`)** | `2,654.9 / 5,449.2` (`51.23`) | `2,638.6 / 5,436.2` (**`51.78` `+1.07%`**) | `2,501.0 / 5,124.5` (`42.37`) | `2,499.0 / 5,112.4` (**`44.19` `+4.30%`**) |
| **`l16k` Cold `pp1 / pp2` (`tg1/tg2`)** | `2,427.9 / 2,502.6` (`42.46 / 54.98`) | `2,394.5 /` **`2,508.7` (`47.86 +12.7% / 55.76 +1.4%`)** | `2,259.7 / 2,318.3` (`36.33 / 36.75`) | `2,245.6 / 2,317.9` (`35.68 /` **`42.29` `+15.07%`**) |
| **`l4k` / `p4k` Cold (`tg2`)** | `1,307.9` `l4k` (`49.66`) / `18.01` `p4k` | `1,300.5` (**`51.70` `+4.11%`**) / **`18.72` `+3.94%`** | `1,172.9` `l4k` (`39.85`) / `19.59` `p4k` | **`996.3` `pp1`** (`39.75`) / `968.1` `pp2` (`15.88`; `rc3` `19.69`) |
| **`code_edit` Cold `pp1 / pp2` (`tg1`)** | `1,582.4 / 1,706.1` (`30.74`) | **`1,583.4`** / `1,692.2` (**`31.43` `+2.24%`**) | `1,448.7 / 1,541.8` (`26.16`) | `1,426.6 /` **`1,545.6`** (`25.80`) |
| **Warm `ckpt=1` `p4k pp2` (`TTFT`)** | — | — | `19,597.9` (`0.2 s`) | **`24,366.2` (`0.2 s`, `+24.33%`)** |

- **Pros:**
  - Zero weight re-download / re-quantization from `v6.6.0`–`v6.8.0`.
  - Eliminates hot-loop ROCm CLR API overhead (`71` APIs / `1,517` callsites inventoried), enforces CWSR-safe coherent signal draining, and unlocks `AFF_DSPARK_HIP_GRAPH_V2=1` across TP=2 (`0` `hipError`).
  - Sets all-time **`q2p875q4` records** across `suite_c` (`39.28 s` / `26.61` `mean_tg_stream` / `75.64%` acc), `l16k tg2` (`55.76`), `l64k tg2` (`51.78`), and `l4k` (`1,098.4 pp1`, `51.70 tg2`); boosts **`mxfp4mix` `l16k tg2` `+15.07%` (`42.29`)**, **`l64k tg1/tg2` `+12.01% / +4.30%` (`43.92 / 44.19`)**, **`suite_c` `-2.71%` (`46.27 s`, `75.73%` acc)**, and **`ckpt=1` `p4k pp2` `+24.33%` (`24,366.2`)**.
  - Near-zero KL divergence vs `v6.8.0` (`1.970152` PPL, **`median_top64_kl = 0.000000`**, `99.66%` top-1) and 100% gate pass (`134/134` Cargo, `6/6` CPU, `19/19` CTests `147.29 s`, `50,869` ELF `0` spills, `0` AVX leaks, elastic restore `3,256 == 3,256`, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError`).
- **Cons:**
  - Warm `ckpt=1` `l16k pp2` (`120,103.6 tok/s`, `0.1 s` vs `139,857.0` in `v6.8.0`) still hits `0.1 s` TTFT floor but trades slightly lower micro-timed `pp2` bandwidth while prioritizing stability and DSpark throughput; cold uncached prefill remains within `-0.08%..-1.53%` of `v6.8.0`'s record baseline.
- **Conclusion:** Upgrade directly from `v6.6.0`–`v6.8.0` with no weight changes to get fastest-ever `q2p875q4` DSpark (`39.28 s`) and long-context decode (`55.76 / 51.78`), `+15.07%` `l16k` / `+12.01%` `l64k` decode and `+24.33%` `ckpt=1` `p4k` gains on `mxfp4mix`, full KFD/CWSR preflight hygiene, and TP=2 DSpark HIP Graph V2 stability.

## [6.8.0] - 2026-12-05 — "Holistic Prefill/Decode Speedup (`2,501.0 / 5,124.5` `l64k` Prefill Record, `45,611.7 / 139,857.0` Warm-Ckpt `+42.2%`, `46.05 s` / `76.26%` Paired `suite_c`, `19/19` CTests)"

> [!IMPORTANT]
> **Upgrading from `v6.6.0` or `v6.7.0` — No Re-Quantization & No Weight Re-Download Required:** Existing **`mxfp4mix`** (`model-moonmath-1017-mxfp4mix.aff`, `213.72 GiB`, serve with `--host-pool-mib 240000`) and **`q2p875q4`** (`model-moonmath-1017.aff`, `190.4 GiB`) model containers, `.dspark.aff` draft weights, `.engram` tables (`188.83 GiB`), and `.affprof` placement profiles load directly without re-downloading or re-quantizing. Users upgrading directly from `<= v6.5.0` still need the `v6.6.0` selective MXFP4 weights (`mxfp4mix/`) per the `[v6.6.0]` notes below.

Holistic engine, kernel, speculative-width, and TP=2 loan-placement release (`31ec324` on `feat/v6.8.0-holistic-speedup`) setting an all-time selective-MXFP4 **`l64k` prefill record (`2,501.0 tok/s` cold `pp1` `+7.05%`, `5,124.5 tok/s` `pp2` `+5.36%` in release gates; `2,501.1 / 5,109.3` in paired `rc5_ablate2`)**, boosting warm deferred-checkpoint multi-turn TTFT (`45,611.7` `l4k pp2` **`+42.18%`**, `139,857.0` `l16k pp2` **`+14.75%`** + `44.52 tok/s` `tg2` **`+12.23%`**), and setting a paired selective-MXFP4 **`suite_c` record (`46.05 s`, `76.26%` draft acceptance, `-12.29%` verify blocks)** while gating 9 dual-R9700 PCIe 3.0 / cache-bound candidates opt-in OFF (`=0`) after paired hardware ablation (`+34.1%` recovery over experimental `rc5`).

### Added & Changed
- **Wide Slot-Major Prefill MoE Epilogue & Scatter (`AFF_MOE_WIDE_SLOT_MAJOR=1`, `src/gpu/{expert_kernel,moe_plan,static_placement}.{h,hip}`):**
  - Added contiguous `16 B` (`uint4`) slot-major `[taken][dim]` BF16 stores in `expert_wmma_store_epilogue` (`kExpertGemmSlotMajorFlag = 2`, `A.dn_slot_major_dim = hidden` for `nb_tok > 32 && !summed_down`) paired with `expert_scatter_slots_wide_slot_major_kernel<FullDim>` (`13..15` VGPR, `28..34` SGPR, `8,464 B` LDS, `0` spills, `256 B/wave` coalesced reads + `[16][132]` LDS staging + `64 B` burst stores), eliminating `25x` cacheline sector amplification on the `480 MiB` prefill `bydn_` buffer and driving `+4.5%..+7.1%` prefill gains across `code_edit`, `16k`, and `64k`.
- **DSpark Speculative Width Cost-Model Recovery V2 (`AFF_SPEC_COST_RECOVERY_V2=1`, `crates/aff-engine/src/spec_decode.rs`):**
  - Added downward rescaling of stale visited wider `q > q_off` buckets when warm `step_ms < cost[q]` (`ratio < 1.0`) plus a `+35.0 ms` slope ceiling (`cost_ema[qi - 1] + 35.0`), post-`dspark_seed` `step_t0` reset (excluding Block 0's `128`-token prompt-tail draft seeding from `q=1`), cold `my_blocks <= 4` spike dampening (`1.15x` cap, `alpha = 0.10`), and asymmetric fast-downward EMA (`0.30` down / `0.15` up). Eliminates permanent `q=1..3` lockout, lifting paired `suite_c` acceptance (`71.35%` `v6.7.0` / `72.87%` `v670_ctrl` → **`76.26%`**), cutting verify blocks (`358 -> 314`, `-12.29%`), and reaching **`46.05 s`** paired (`math_proof` `+12.1%` to `23.12 tok/s`, `logic_puzzle` `+12.2%` to `20.43 tok/s`, `json_schema` `95.8%` acc at `25.90 tok/s`).
- **`kEMxPitch = 64` `<2,2>` XOR Swizzle & Narrow SwiGLU (`AFF_SWIGLU_NARROW_TOK=1`, `src/gpu/{expert_kernel.hip,expert_kernel_hip.h}`):**
  - Switched `Q2P875_Q4` (`30/40` layers) and fallback `MXFP4` MoE kernels to bank-conflict-free `64 B` XOR-swizzled LDS (`mxfp4_lds_off`, `20,608 B` LDS on `<2,2,kFmtQuad2S>` → `6` waves/SIMD, saving `1–2.5 KiB` LDS/CTA with `0` spills).
  - Added token-major `expert_swiglu_quant_narrow_kernel` (`kSQTokNarrow = 8`, `37` VGPR, `24` SGPR, `4,256 B` LDS) for non-Hadamard narrow decode batches (`total <= 64` active slots), yielding `3–4x` more WGs across 32 WGPs with coalesced `bg`/`bu` reads.
- **Narrow Decode Fusion, Small-M Trimming, Engram P2P & TP=2 Loan Pairing (`src/gpu/{indexer_gpu,batch_kernels,dense_gpu,static_placement}.{h,hip}`, `crates/aff-cli/src/runtime.rs`):**
  - `AFF_IDX_DEC_V2=1`: Enables fused `idx_rope_qat_quant_hip` down to `rank_n >= 1`, bypasses Layer-20 candidate pre-filter below `16,384` positions (`nblk <= cand_topk_blocks`), sets MultiTok `use_mt` threshold to `gx >= 8`, and raises narrow (`nb <= 16`) `idx_topk_mask` spread threshold to `16,385` keys.
  - `AFF_SMALL_M_LIVE=1`: Trims trailing padded columns (`n_act = n_live < nb`) on narrow F32/BF16 small-M GEMMs (`f_norm`/`hc_*_fn`, `router`, `wo_a`) with explicit zero-fill of `[n_live..nb)`.
  - `AFF_ENGRAM_BF16_P2P=1`: Lowers BF16 V-band P2P threshold in `engram_gate_apply_hip` from `nt >= 16` down to `nt >= 2` speculative verify blocks.
  - `AFF_LOAN_PER_CLASS_CAND=1` + `AFF_LOAN_PAIR_SYMMETRIC=1` + same-tick `copying_cur`: Per-class `128`-entry loan candidate caches with independent per-class `evict_tick` across 3 size classes, lockstep TP=2 `bonus_slab`/loan pairing (`loan_paired_count()`), same-tick peer visibility preventing duplicate cross-card transfers, and periodic `vram loan:` runtime telemetry.
- **9 Hardware-Ablated Opt-In Toggles Locked Default OFF (`=0`):**
  - Kept `AFF_Q2_PRESHUFFLE=0` (`320 B` stride misaligned `256 B` RDNA4 cachelines and fragmented `PCIe 3.0 x16` reads), `AFF_Q2_DIRECT_B=0` / `AFF_MXFP4_PS_DIRECT_B=0` / `AFF_FP8_DIRECT_B=0` (direct `x8` reads without `stage_b` LDS caused `32x` cacheline sector amplification, `+51 ms/blk`), `AFF_MOE_GU_Z_OUTER=0` (evicted `x8` from `8 MiB` L2 / `64 MiB` MALL between `gate` and `up`), `AFF_LOAN_COLD_BURST=0` (`42.74 -> 21.51 GiB` H2D contention on `PCIe 3.0 x16`), `AFF_LOAN_EXTRA_RANGES=0` / `AFF_FLASH_TOK_CAP16=0` (stole `34 MiB/card` and `-4` resident experts), and `AFF_PREFILL_UNSLICED_FLASH=0` (spilled `4k` attention working sets outside `64 MiB` MALL).

### Benchmarks & Verification (`v6.8.0` @ `31ec324`, Dual R9700, `c8192`)
- **Paired Control Sweep (`rc5_ablate2` vs `v670_ctrl`, `mxfp4mix`):** `p4k` `869.4 / 969.1` (`+1.08% / +3.04%`), `l4k` `995.7 / 1,166.5` (`+1.83% / +0.86%`, `tg 26.04 / 41.46`), `l16k` `2,244.1 / 2,327.0` (`+4.58% / +4.33%`, `tg2 41.20`), `l64k` **`2,501.1 / 5,109.3` (`+6.85% / +5.05%`)**, `code_edit` `1,436.0 / 1,542.3` (`+4.44% / +4.41%`), **`suite_c` `46.05 s` (`314` blk `-12.29%`, `76.26%` acc `+3.39 pp`, `22.24 tok/s` agg: `math_proof` `23.12` `+12.1%`, `logic_puzzle` `20.43` `+12.2%`, `json_schema` `95.8%`)**.
- **Release-Gate Sweep (`summary_v680.json`, `31ec324`, `mxfp4mix`):** `p4k` **`874.7 / 956.1` (`tg2 19.59` `+22.06%`)**, `l4k` `989.0 /` **`1,172.9` (`+1.73%`)**, `l16k` **`2,259.7 / 2,318.3` (`+5.93% / +4.99%`)**, `l64k` **`2,501.0 / 5,124.5` (`+7.05% / +5.36%`, `tg2 42.37` `+1.32%`)**, `code_edit` **`1,448.7 / 1,541.8` (`+5.30% / +4.54%`)**, `suite_c` `47.56 s` (`335` blk `-4.0%`, `72.07%` acc, `json_schema` `9.78 s` `26.86 tok/s`).
- **Warm Deferred Checkpoint (`mxfp4mix_ckpt`, `AFF_PCACHE_PREFILL_CKPT=1`):** `p4k` `859.5` / **`19,597.9` (`0.2 s`, `+12.97%`)**, `l4k` `996.4` / **`45,611.7` (`0.1 s`, `+42.18%`)** `tg2 = 45.98`, `l16k` `2,247.3` / **`139,857.0` (`0.1 s`, `+14.75%`)** **`tg2 = 44.52` (`+12.23%`)** (`8.3 MiB` roll snapshots in `5.5–7.0 ms`, post-SSE commit `12.6 ms`).
- **`q2p875q4` Full Sweep (`model-moonmath-1017.aff`, `q2_summary_v670_v680.json`):** `3,683` base + `464` loan (`1,410.2 MiB/card`), `N0=100.0%` / `N1=100.0%`, setting new all-time speed-first records across long context, editing, and DSpark: `p4k` `952.6 / 1,083.9` (`tg 17.41 / 18.01`), `l4k` `1,091.6 / 1,307.9` (`tg2 49.66–50.02`), `l16k` **`2,427.9 / 2,502.6` (`+6.11% / +5.04%` vs `v6.7.0`) / `tg2 54.98` (`+17.88%`)**, `l64k` **`2,654.9 / 5,449.2` (`+14.26% / +7.10%` vs `v6.7.0`, `+8.71% / +6.93%` vs `v6.6.0`) / `tg 52.13 / 51.23` (`+18.45%` `tg2`)**, `code_edit` **`1,582.4 / 1,706.1` (`+6.05% / +5.79%`) / `tg2 48.76` (`+3.41%`)**, and **`suite_c` `40.17 s` (`26.10 tok/s` `mean_tg_stream`, `25.49` agg, `339` blk `-8.87%`, `73.97%` acc, `json_schema` `30.91 tok/s` `92.9%` acc)**.
- **Quality (`--kl-eval`, `8,183` pos, `31ec324`, `--dspark off`):** `cand_ppl = 1.969857` (`ppl_ratio 1.000701` / `95.58%` top-1 / `0.001659` mean KL vs `v6.7.0`; `95.47%` vs `v6.6.0`; `ppl_ratio 0.990222` / `88.92%` vs `mxfp4all`; `91.16%` vs `q2p875q4`).
- **Verification Gates (`100% PASS`, `exit 0`):** **`124/124` Rust workspace release tests (`48` runners)**, `6/6` offline CPU CTests (`0.10 s`), **`19/19` GPU+CPU container CTests (`74.53 s`)**, `audit_elf.py` (`44,760` `gfx1201` kernels across `14` code objects, `0` spills/scratch, `0` flash2 violations, `buffer_load_b96 count: 60`), `audit_cpu_isa.py --mode avx` (`0` violations across `12` targets), **`N0=100.0%` / `N1=100.0%` (`188.83 GiB` `PackedThp`, `0` legacy mmap)**, live elastic `/v1/vram` (`[1,841, 1,756]` shrink -> `409 model_busy` -> exact regrow `3,265 == 3,265` / `3,321 == 3,321`, `45,540 == 45,540 MiB`), **`30/30` BOS (`total_bos_hits=0`)**, **`func_verify 3/3`**, **`DRY 3/3`**, **`probe_bug567` (`all_pass: true`)**, **`0` `hipError`**.
- Report: [v6.8.0 Holistic Speedup & Benchmark](docs/v6.8.0-holistic-speedup-benchmark.md).

#### `v6.6.0` vs `v6.7.0` vs `v6.8.0` (`q2p875q4` Speed-First `2.875 bpw`)

| Metric | `v6.6.0 q2` | `v6.7.0 q2` | `v6.8.0 q2` | `v6.8.0` vs `v6.7.0` | `v6.8.0` vs `v6.6.0` |
|---|---:|---:|---:|---:|---:|
| **`l64k` `pp1 / pp2` (`tg2`)** | `2,442.2 / 5,096.0` (`48.64`) | `2,323.5 / 5,087.9` (`43.25`) | **`2,654.9 / 5,449.2` (`51.23`)** | **`+14.26% / +7.10%` (`+18.45%`)** | **`+8.71% / +6.93%` (`+5.32%`)** |
| **`l16k` `pp1 / pp2` (`tg2`)** | `2,282.3 / 2,363.3` (`52.29`) | `2,288.1 / 2,382.5` (`46.64`) | **`2,427.9 / 2,502.6` (`54.98`)** | **`+6.11% / +5.04%` (`+17.88%`)** | **`+6.38% / +5.89%` (`+5.14%`)** |
| **`code_edit` `pp1 / pp2` (`tg2`)** | `1,479.4 / 1,578.2` (`46.67`) | `1,492.1 / 1,612.7` (`47.15`) | **`1,582.4 / 1,706.1` (`48.76`)** | **`+6.05% / +5.79%` (`+3.41%`)** | **`+6.96% / +8.10%` (`+4.48%`)** |
| **`l4k` / `p4k` `pp1/pp2`** | `1,079.6/1,298.7` · `937.2/1,070.1` | `1,084.1/1,281.0` · `942.4/1,058.1` | **`1,091.6/1,307.9` · `952.6/1,083.9`** | `+0.69%/+2.10%` · `+1.08%/+2.44%` | `+1.11%/+0.71%` · `+1.64%/+1.29%` |
| **4p DSpark `suite_c`** | `42.33 s` (`338`, `68.33%`, `24.19` agg) | `41.97 s` (`372`, `68.34%`, `25.02` str) | **`40.17 s` (`339`, `73.97%`, `26.10` str)** | **`-4.29%` (`-8.87%` blk, `+5.63 pp`)** | **`-5.10%` (`+5.64 pp`)** |

#### `v6.7.0` / `v670_ctrl` vs `v6.8.0` (`mxfp4mix` Selective)

| Metric | `v6.7.0` (`a1afeba`) | `v670_ctrl` (Paired) | `v6.8.0` Paired (`rc5_ablate2`) | `v6.8.0` Release (`summary_v680`) | Delta vs `v6.7.0` (Release / Paired) |
|---|---|---|---|---|---|
| **Weight Upgrade Requirement** | Same `v6.6.0` `mxfp4mix` | Same `v6.6.0` `mxfp4mix` | Same `v6.6.0`/`v6.7.0` files | Same `v6.6.0`/`v6.7.0` files | **Zero re-download / zero re-quant** |
| **NUMA Residency (Pool / Engram)** | `100.0%` N0 / `100.0%` N1 | `100.0%` N0 / `100.0%` N1 | `100.0%` N0 / `100.0%` N1 | **`100.0%` N0 / `100.0%` N1** | Preserved (`AnonHugePages = 393.53 GiB`) |
| **Base + Bonus / `vram_loan` Slots** | `3,275 + 52` / `412` | `3,265` base / `412` | `3,265 + 56` / `412` | `3,265 + 56` / **`412` (`1,404.0 MiB`)** | TP=2 paired `cand` + `copying_cur` |
| **Perplexity (`--kl-eval`, 8,183 pos)** | `1.968476` | — | — | `1.969857` (`95.58%` top-1) | `ppl_ratio 1.000701` (`0.001659` mean KL) |
| **DSpark `suite_c` (`4` prompts)** | `47.29 s` (`349`, `71.35%`) | `48.83 s` (`358`, `72.87%`) | **`46.05 s` (`314`, `76.26%`)** | `47.56 s` (`335`, **`72.07%`**) | **`-12.29%` blk** paired / `-4.0%` blk rel |
| **`l64k` Cold `pp1 / pp2`** | `2,336.2 / 4,864.0` | `2,340.7 / 4,863.5` | `2,501.1 / 5,109.3` | **`2,501.0 / 5,124.5`** | **`+7.05% / +5.36%`** (`+1.32%` `tg2` `42.37`) |
| **`l16k` Cold `pp1 / pp2`** | `2,133.2 / 2,208.2` | `2,145.8 / 2,230.4` | `2,244.1 / 2,327.0` | **`2,259.7 / 2,318.3`** | **`+5.93% / +4.99%`** (`+11.9%` `tg2` paired) |
| **`code_edit` Cold `pp1 / pp2`** | `1,375.8 / 1,474.9` | `1,375.0 / 1,477.1` | `1,436.0 / 1,542.3` | **`1,448.7 / 1,541.8`** | **`+5.30% / +4.54%`** (`+8.83%` vs `v6.6`) |
| **`l4k` Cold `pp1 / pp2`** | `987.8 / 1,153.0` | `977.8 / 1,156.6` | `995.7 / 1,166.5` | `989.0 /` **`1,172.9`** | `+0.12% /` **`+1.73%`** |
| **`p4k` Cold `pp1 / pp2` (`tg2`)** | `859.6 / 947.2` (`16.05`) | `860.1 / 940.5` (`20.08`) | `869.4 / 969.1` (`16.14`) | **`874.7 / 956.1` (`19.59`)** | **`+1.76% / +0.94%`** (**`+22.06%`** `tg2`) |
| **Warm `ckpt=1` `pp2` (`TTFT`)** | `17.3k / 32.1k / 121.9k` | — | — | **`19,597.9 / 45,611.7 / 139,857.0`** | **`+12.97%` `p4k`, `+42.18%` `l4k`, `+14.75%` `l16k`** (`+12.2%` `tg2`) |

- **Pros:**
  - Zero re-quantization / zero weight re-download from `v6.6.0` or `v6.7.0`.
  - All-time `mxfp4mix` **`64k` prefill record (`2,501.0 / 5,124.5 tok/s`)**, plus all-time **`q2p875q4` records** across long prefill (`2,654.9 / 5,449.2` `l64k` `+14.26% / +7.10%`, `2,427.9 / 2,502.6` `l16k`), editing (`1,582.4 / 1,706.1` `code_edit`, `48.76` `tg2`), long decode (`51.23` `l64k tg2` `+18.45%`, `54.98` `l16k tg2` `+17.88%`), and `suite_c` (`40.17 s`, `26.10 tok/s` stream, `73.97%` acc).
  - Huge warm deferred-checkpoint multi-turn uplift (**`+42.18%` `l4k pp2` to `45,611.7`**, **`+14.75%` `l16k pp2` to `139,857.0`** & **`+12.23%` `l16k tg2` `44.52`**).
  - All-time paired selective-MXFP4 **`suite_c` record (`46.05 s`, `76.26%` draft acceptance, `-12.29%` verify blocks)** via `AFF_SPEC_COST_RECOVERY_V2=1`, plus `47.56 s` (`335` blk `-4.0%`, `72.07%` acc) in release gates.
  - Complete release verification pass: `124/124` Cargo + `6/6` CPU + `19/19` GPU+CPU CTests (`74.53 s`), `0` spills (`44,760` kernels), `0` AVX leaks, `3,321 == 3,321` elastic restore, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError`.
- **Cons:**
  - Single-prompt cold `tg2` on unseeded `l4k`/`l16k` (`39.85 / 36.75` release) shows expected demand-loan cold-start variance, whereas warm/sustained decode (`l64k` `42.37`, `mxfp4mix_ckpt` `l16k` `44.52` `+12.23%`, `p4k` `19.59` `+22.06%`) and paired `suite_c` (`46.05 s`) gain cleanly.
- **Conclusion:** Upgrade directly from `v6.6.0` or `v6.7.0` with no weight changes to gain selective-MXFP4 `64k` prefill, `+42%` warm `pp2` checkpoint throughput, and DSpark reasoning speedups while retaining backwards-compatible speedups on `q2p875q4`. Keep the default `=0` gates on the 9 hardware-ablated toggles on PCIe Gen3 x16 dual-R9700 hosts.

## [6.7.0] - 2026-12-05 — "Selective MXFP4 Speedup (`135.50 ms/blk` DSpark `-13.11%`, `1.9685` PPL, `412` Loan Slots, `0.1 s` Deferred Warm-Ckpt, `19/19` CTests)"

> [!IMPORTANT]
> **Upgrading from `v6.6.0` — No Re-Quantization & No Weight Re-Download Required:** Existing `v6.6.0` **`mxfp4mix`** (`model-moonmath-1017-mxfp4mix.aff`, `213.72 GiB`, serve with `--host-pool-mib 240000`) and **`q2p875q4`** (`model-moonmath-1017.aff`, `190.4 GiB`) model containers load directly without re-downloading or re-quantizing. `v6.7.0` preshuffles MXFP4 planes in memory at startup (`AFF_MXFP4_PRESHUFFLE=1`). Users upgrading directly from `<= v6.5.0` still need to download `mxfp4mix/` weights per the `[v6.6.0]` instructions below.

Architecture, kernel, placement, PCIe, and prefix-cache speedup release (`a1afeba` on `feat/v6.7.0-mxfp4-speedup`) cutting selective MXFP4 DSpark block latency **`-13.11%`** (`155.94 -> 135.50 ms/blk`), lifting `code_edit` (`+15.72%` `tg1`) and long-context prefill/decode (`+14.17%` `l16k tg1`, `+5.13%` `l64k tg1`), eliminating double-FP8 Engram requantization to beat `v6.6.0` perplexity (`1.969608 -> 1.968476`), expanding `mxfp4mix` `vram_loan` **`294 -> 412` slots (`+40.1%`)**, and hiding prefix-cache checkpoint serialization behind two-stage deferred SSE flush (`0.1 s` / `121,881.8 tok/s` warm 16k TTFT).

### Added & Changed
- **Preshuffled MXFP4 WMMA & Zero-`s_a`/`s_sc` LDS (`AFF_MXFP4_PRESHUFFLE=1`, `src/gpu/{expert_kernel.hip,expert_kernel_hip.h,static_placement.hip}`):**
  - Added load-time host preshuffle `mxfp4_preshuffle_plane_host()` into `[ng][rt_cnt][h32][lane]` Wave32 WMMA-lane order (`m_lane = lane & 15`, `h = lane >> 4`) and zero-`s_a`/zero-`s_sc` `expert_gemm_mxfp4_ps_wmma_kernel<NT, MT, BUF_V2>` with register-direct `PrefPsA`, bank-conflict-free `32 B`-pitch LDS swizzle (`mxfp4_sb_lds_off`), and tuned `waves_per_eu` (`10..12` / `8..12`), plus `kEMxPitch=64` swizzle and hoisted scale loads in fallback kernels (`std::memcmp == 0` bit-exact CTest parity, `0` spills).
- **Direct 32-Scale MXFP8 Engram & Halved P2P (`AFF_ENGRAM_NATIVE_B32=1`, `AFF_ENGRAM_BF16_P2P=1`, `src/gpu/{batch_kernels,dense_gpu,engram_gpu}.{h,hip}`, `crates/aff-engine/src/{prefill,decode}.rs`):**
  - Added E8M0 MXFP8 scale decode (`0xFF -> 0.0f`, `0x00 -> 0x00400000u`, `sx_u8 << 23`) to `gemm_fp8_grouped_b32_body<..., E8M0_MXFP8=true>` / `batch_gemm_fp8_b32_hip()`, eliminating `engram_mxfp8_requant_fp8_hip` double-FP8 requantization (`1.969608 -> 1.968476` PPL) and skipping the `~24 MiB` `D.e_in` tile buffer (`raw_in = 0` when `(in_dim % 512) == 0` and 128-row aligned); expanded `SharedStageRing` `2 -> 8` slots and enabled `engram_stage_claim` on narrow `<= 256 KiB` decode batches.
  - Added `engram_pack_f32_to_bf16_hip` and BF16 V-band peer transfer (`nt >= 16`) in `engram_gate_apply_hip`, halving PCIe 3.0 P2P per 8k chunk (`320 -> 160 MiB`).
- **Multi-Class VRAM Loan, Decode Reclaim & Starvation Fix (`AFF_LOAN_MULTI_CLASS=1`, `AFF_MOVER_SKIP_LOANED=1`, `src/gpu/{static_placement.{h,hip},dense_gpu.hip}`):**
  - Generalized `set_vram_loan_ranges()` to deficit-weighted variable-stride 3-class `LoanSlot` packing with per-class eviction, `ls.bytes` overlap checks, and `shrink_comp_scratch_for_decode()` (`c_cap_tok` `c8192 -> 16`, `D.b_qr` shift out of `D.b_block`, `clear_q8_tail()` reclaiming `~88 MiB/card`), expanding `vram_loan` to **`412` slots (`1,404.0 MiB/card`: `c0=260@6224KiB`, `c1=70@7204KiB`, `c2=82@9180KiB`)** on `mxfp4mix` and **`464` slots (`1,410.2 MiB/card`)** on `q2p875q4`.
  - Added `is_decode_vram_resident_all_cards()` (`AFF_MOVER_SKIP_LOANED=1`) to stop loaned/bonus slots from triggering miss promotions, water-filling `cls_shadow_` `(12, 10, 10)` floor (`min_per_cls = min(max(moves_per_tick + 2, 10), shadow_slots_ / active_cls)`) curing Round 1 Class-1/2 starvation, free-slab prefiltering, and `AFF_PLC_COOLDOWN_STEPS=4` default (`n_cls_ > 1`).
- **Unified Phase-Split `D.b_y`, Two-Stage `pcache` & Dense/MoE/Spec Tuning (`crates/aff-pcache`, `crates/aff-cli`, `crates/aff-engine`, `src/gpu/*.hip`):**
  - Enabled `AFF_BY_SPLIT_UNIFIED=1` with `AFF_BY_SPLIT_MIN_TOK=2048` (`19`/`26`-slot `gate+up` / `down` SDMA staging on unified MoE stream), `AFF_PREF_BY_MIN_HITS` filtering, and MXFP4 `down` Hadamard skip (`dn_allow_had`).
  - Added two-stage `AFF_PCACHE_DEFER_CKPT=1` (`snapshot_roll()` `8.3 MiB` in `5.3–6.6 ms` pre-decode + post-SSE `commit_deferred()` with full/tail dedup), removing warm-checkpoint `ttft1` stalls.
  - Added `AFF_ROUTE_ASYNC_RING=1` (`kRouteSlots = 256`, async `ev_route` / `ev_route_cons` waits), `AFF_SHEXP_PRESERVE_Q8=1` (`pick_sw_scratch()`), `AFF_SMALL_M_BF16_GEMM=1` (`batch_gemm_bf16_small_m_kernel`), `AFF_PREFILL_AR_LIVE_CLAMP=1` (`128`-aligned live-row clamp), `AFF_FLASH_SKIP_MASKED=1`, `AFF_RES_MALL_MULTI=1`, `kv_norm_commit_fp8r_coalesced_kernel` `n >= 1`, `AFF_MARKOV_W1_STAGE=1` (`1`-WG `b_mw1_row` + fused tail), and asymmetric `update_cost_ema` slope preservation (`ratio < 1.0 || qi > q_off`) while disabling falsified toggles (`AFF_SPEC_PROBE_NEIGHBOR=0`, `AFF_PLC_CLASS_GAIN_SCALE=0`, `AFF_PLC_MULTICLASS_TICK_CAP=0`, and reverting `64 B` `s_b` `ps_wmma`).

### Benchmarks & Verification (`v6.7.0 @ a1afeba`, `c8192`)
- **Quality (`--kl-eval`, `8,183` pos, `--dspark off`):** `v6.7.0 mxfp4mix` achieves **`1.968476` PPL** (vs `1.969608` in `v6.6.0`, `ppl_ratio = 0.999425`, `mean_nll_delta = -0.000575`, `median_top64_kl = 0.000005`, `top1_agree = 95.38%`), beating `mxfp4all` (`1.989309`, `p95_top64_kl = 0.048800`, `88.99%` top-1) and `q2p875q4` (`1.972171`, `91.56%` top-1).
- **Warm Deferred Checkpoint (`mxfp4mix_ckpt`, `AFF_PCACHE_PREFILL_CKPT=1`):** `p4k` `pp1 845.0 (4.5s) / pp2 17,347.6 (0.2s) / tg2 19.91 (+0.66%)`, `l4k` `pp1 995.2 (4.1s) / pp2 32,079.4 (0.1s) / tg2 47.04 (+4.74%)`, `l16k` `pp1 2,141.4 (7.5s) / pp2 121,881.8 (0.1s) / tg2 39.67 (+1.59%)` (`8.3 MiB` roll snapshots in `5.3–6.6 ms`, `0` `ttft1` penalty).
- **`q2p875q4` Backwards Compatibility (`model-moonmath-1017.aff`):** `3,694 + 59 = 3,753` resident + `464` loan (`1,410.2 MiB/card`), `N0=100.0%` / `N1=100.0%`, `p4k` `pp1 940.5 / tg1 17.52 (+17.0%) / tg2 21.72 (+21.3%)`, `l4k` `pp1 1,084.1 / tg1 29.50 (+5.3%) / tg2 54.80`, `l16k` `pp1 2,288.1 / pp2 2,382.5 / tg1 56.01 (+4.9%) / tg2 46.64`.
- **Verification Gates:** **`121/121` offline Cargo workspace release tests PASS**, `6/6` offline CPU CTests (`0.11 s`), **`19/19` GPU+CPU container CTests (`60.89 s`)**, `audit_elf.py` (`43,851` `gfx1201` kernels across `14` code objects, `0` spills/scratch, `0` flash2 violations, `buffer_load_b96 count: 60`), `audit_cpu_isa.py --mode avx` (`0` violations across `12` targets), elastic `/v1/vram` (`3,327 == 3,327` exact regrow from `1,756` shrunk slots), `30/30` BOS (`total_bos_hits=0`), `DRY 3/3`, `func_verify 3/3`, `probe_bug567` (`all_pass: true`), `0` `hipError`.
- Report: [v6.7.0 Selective MXFP4 Speedup & Benchmark](docs/v6.7.0-mxfp4-speedup-benchmark.md).

#### `v6.6.0` vs `v6.7.0` (`mxfp4mix` Selective)

| Metric | `v6.6.0` (`mxfp4mix`, `a33f301`) | `v6.7.0` (`mxfp4mix`, `a1afeba`) | Delta (`v6.7.0` vs `v6.6.0`) |
|---|---|---|---|
| **Weight Upgrade Requirement** | Re-download `213.72 GiB` `mxfp4mix` | Same `v6.6.0` `mxfp4mix` files | **Zero re-download / zero re-quant** (in-memory preshuffle) |
| **NUMA Residency (Pool / Engram)** | `100.0%` N0 / `100.0%` N1 | **`100.0%` N0 / `100.0%` N1** | Preserved (`AnonHugePages = 393.53 GiB`) |
| **Base + Bonus Resident Experts** | `3,279 + 46 = 3,325` | `3,275 + 52 = 3,327` | `+2` total |
| **Decode `vram_loan` Slots** | `294` (`1,317.8 MiB/card`) | **`412` (`1,404.0 MiB/card`)** | **`+118` slots (`+40.1%`)** / `+86.2 MiB/card` |
| **Startup / KFD Release** | `95.503 s` / `4.815 s` | **`94.659 s`** / `4.908 s` | `-0.84 s` / `+0.09 s` |
| **Perplexity (`--kl-eval`, 8,183 pos)** | `1.969608` | **`1.968476`** | **`-0.001132`** (`ppl_ratio 0.999425`, better) |
| **DSpark `suite_c` (`4` prompts)** | `48.81 s` (`155.94 ms/blk`, `69.77%` acc) | **`47.29 s` (`135.50 ms/blk`, `71.35%` acc)** | **`-13.11%` `ms/blk`** / `-3.11%` wall / **`+1.58 pp` acc** |
| **`code_edit` Cold `pp1 / pp2`** | `1,331.2 / 1,433.3` | **`1,375.8 / 1,474.9`** | **`+3.35% / +2.90%`** |
| **`code_edit` Cold `tg1 / tg2`** | `22.64 / 38.65` | **`26.20 / 39.15`** | **`+15.72% / +1.29%`** |
| **`l64k` Cold `pp1 / pp2`** | `2,302.1 / 4,812.6` | **`2,336.2 / 4,864.0`** | **`+1.48% / +1.07%`** |
| **`l64k` Cold `tg1 / tg2`** | `40.94 / 44.98` | **`43.04`** / `41.82` | **`+5.13%`** / `-7.03%` |
| **`l16k` Cold `pp1 / pp2` / `tg1 / tg2`** | `2,136.3 / 2,193.2` · `34.80 / 39.05` | `2,133.2` / **`2,208.2`** · **`39.73`** / `36.81` (`39.67` ckpt) | `+0.68%` `pp2` · **`+14.17%` `tg1`** / `-5.74%` (`+1.59%` ckpt) |
| **`l4k` Cold `pp1 / pp2` / `tg1 / tg2`** | `987.8 / 1,159.1` · `26.08 / 44.91` | `987.8 / 1,153.0` · `25.47 / 39.94` (**`47.04`** ckpt) | `+0.00% / -0.53%` · `-2.34% / -11.07%` (**`+4.74%`** ckpt) |
| **`p4k` Cold `pp1 / pp2` / `tg1 / tg2`** | `844.4 / 954.9` · `13.06 / 19.78` | **`859.6`** / `947.2` · `12.86 / 16.05` (`19.91` ckpt) | **`+1.80%`** `pp1` · `-1.53% / -18.86%` (`+0.66%` ckpt) |
| **Warm `ckpt=1` `pp2` (`TTFT`)** | *(unmeasured in `v6.6.0`)* | **`17,347.6 (0.2s)` `p4k` · `32,079.4 (0.1s)` `l4k` · `121,881.8 (0.1s)` `l16k`** | Zero `ttft1` penalty (`8.3 MiB` snapshot in `5.3–6.6 ms`) |

- **Pros:**
  - Zero re-quantization / zero weight re-download from `v6.6.0`; existing `mxfp4mix` and `q2p875q4` `.aff` files gain all kernel, Engram, VRAM loan, and `pcache` upgrades transparently.
  - Substantial interactive and speculative latency wins on `mxfp4mix`: **`-13.11%` DSpark block latency** (`155.94 -> 135.50 ms/blk`), **`+15.72%` `code_edit tg1`**, **`+14.17%` `l16k tg1`**, **`+5.13%` `l64k tg1`**, and **`0.1 s` (`121,881.8 tok/s`) warm `l16k` TTFT** under deferred checkpointing.
  - Measurably higher intelligence (`1.969608 -> 1.968476` PPL) by eliminating double-FP8 Engram requantization.
  - Expands dynamic `vram_loan` capacity across both `mxfp4mix` (`+40.1%`, `294 -> 412` slots) and `q2p875q4` (`436 -> 464` slots, boosting `p4k tg1/tg2` `+17.0% / +21.3%`).
- **Cons:**
  - Single-prompt cold-sweep `tg2` on unseeded 192-token micro-runs (`p4k`/`l4k`/`l64k` with `ckpt=0`) reflects transient cold-to-warm loan eviction variance (`-7.0%..-18.9%`), whereas sustained multi-turn / checkpointed `tg2` (`l4k ckpt=1` `47.04`, `code_edit` `39.15`, `suite_c` `47.29 s`) improves cleanly.
  - Still slower in raw `tok/s` than speed-first `q2p875q4` (`54.80` `l4k tg2`) due to MXFP4's `+12.3%` larger host pool (`204.7 GiB`, `--host-pool-mib 240000`).
- **Conclusion:** Upgrade unconditionally from `v6.6.0` to `v6.7.0` with no weight changes (`mxfp4mix` default for highest accuracy + faster DSpark/prefill/warm-ckpt, or `q2p875q4` for maximum decode `tok/s`). Keep `AFF_PCACHE_PREFILL_CKPT=1` + `AFF_PCACHE_DEFER_CKPT=1` (defaults) for zero-stall `0.1 s` multi-turn TTFT.

## [v6.6.0] - 2026-12-03 — "Native Selective `AFF_MXFP4` (`1.9696` PPL, `-18.7%` Tail KL, `69.77%` DSpark Acc, `19/19` CTests)"

> [!IMPORTANT]
> **Intelligence Upgrade — Model Weights Must Be Re-Downloaded (`mxfp4mix`):** `v6.6.0` introduces an intelligence upgrade via selective native `AFF_MXFP4` (`1.9696` PPL, `-18.7%` `p95` tail KL, `69.77%` DSpark acceptance). To use it, you **must download the new `mxfp4mix` model weights** (`mxfp4mix/model-moonmath-1017-mxfp4mix.aff.part-00..05`, `213.72 GiB`) from [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff), raise `--host-pool-mib` to `240000`, and use a fresh `--prefix-cache-dir` / `--placement-save`. Previous `2.875-bpw` `model-moonmath-1017.aff` weights remain supported for speed-first mode.

Selective native `AFF_MXFP4` (`4.25 bpw`, lossless checkpoint E2M1 + UE8M0) release (`e228081..a33f301`) adding per-layer and per-matrix (`gate`/`up`/`down`) MXFP4 routed-expert support across container format, Rust/C++ loaders, CPU AVX/scalar dispatch, zero-spill RDNA 4 `gfx1201` WMMA kernels (`expert_gemm_mxfp4_wmma_kernel`), TP=2 sharding, heterogeneous 3-size-class `StaticPlacement`, variable-stride `HostExpertPool`, and quantization/inspection tools.

### Added & Changed
- **Native Selective `AFF_MXFP4` Stack (`src/format/aff_format.h`, `crates/aff-core/src/format.rs`, `crates/aff-engine/src/{load,model}.rs`, `crates/aff-cpu-ops/src/expert_kernel.rs`, `crates/aff-placement/src/{host_pool,policy}.rs`, `crates/aff-ffi/src/gpu_placement.rs`, `crates/aff-tools/`):**
  - Added `AFF_MXFP4 = 34` (`4.25 bpw`, `32`-element block with `16B` E2M1 + `1B` UE8M0 scale, `0B` row scale) with per-layer / per-matrix (`gate`/`up`/`down`) selection in `aff-quantize` and inspection/verification across `aff-info`, `aff-fp8check`, `aff-exphash`, and `tools/v41/kld_compare.py`.
  - Extended Rust and C++ `HostExpertPool` (`init_with_layer_strides`) for variable per-layer expert strides, added AVX/scalar `AFF_MXFP4` CPU GEMV dispatch, and generalized `StaticPlacement` (`src/gpu/static_placement.{h,hip}`) to `3` heterogeneous size classes (`12,738,560` / `14,757,888` / `18,800,640` B).
  - Implemented `expert_gemm_mxfp4_wmma_kernel` (`src/gpu/expert_kernel.hip`) with TP=2 sharding and a compacted `NT=8, TR=false` WMMA loop keeping `0` VGPR spills (`new_spills_or_scratch=0`, `2946220`, `7ae4b7e`, `6e50c0a`).
- **Reliability & Correctness Fixes (`11756a1`, `2bac2a9`, `465610f`, `cb24937`, `a33f301`):**
  - Added `ecfg_.heat.hysteresis` + `ecfg_.heat.min_gain` guard and single-pass cold scan in `StaticPlacement::pick_demand_same_class()`, initialized `I.free_slab_cls` in `init_view`, enforced strict paired `promote`/`demote` under `pool_full_`, and enforced elastic grow shadow-slot replenishment (`vram-elastic` shrink/regrow preserves exact initial resident count).
  - Added `dspark_cb` in `crates/aff-engine/src/{model,load}.rs` to load Q2 DSpark `__codebook` cleanly when the main target model is pure MXFP4.

### Benchmarks & Verification (`v6.6.0` 3-Arm Comparison on Dual R9700, `c8192`)
- **Container & NUMA Residency:**
  - `q2p875q4` (`model-moonmath-1017.aff`, speed-first): `190.4 GiB` file / `182.4 GiB` host pool, `3,700/15,360 (24.1%)` + `52` bonus (`3,752`) + `436` loan, startup `87.90 s`, `N0=100.0%`, `AnonHugePages=371.19 GiB`, `KFD=4.439 s`.
  - `mxfp4mix` (`model-moonmath-1017-mxfp4mix.aff`, **`L24-30,32` full + `L15,20,23,31,33,37,39` down MXFP4**, quality-first MXFP4): `213.72 GiB` file / `204.7 GiB` host pool (`+12.3%` avg shard), `3,279/15,360 (21.3%)` + `46` bonus (`3,325`) + `294` loan, startup `95.50 s`, **`N0=100.0%`**, `AnonHugePages=393.53 GiB`, `KFD=4.815 s`.
  - `mxfp4all` (`model-moonmath-1017-mxfp4all.aff`, `L0-39` full MXFP4): `278.0 GiB` file / `268.9 GiB` host pool (`+47.6%` avg shard), `2,498/15,360 (16.3%)` + `36` bonus (`2,534`), startup `138.13 s`, `N0=95.42%` (`5.48–12.3 GiB` spilled to Node 1), `AnonHugePages=457.78 GiB`, `KFD=5.778 s`.
- **Phase 3B Quality (`--kl-eval`, `8,183` positions, `--dspark off`):** `mxfp4mix` achieves best perplexity **`1.9696`** (vs `1.9722` `q2p875q4` and `1.9893` `mxfp4all`), cuts `p95_top64_kl` vs `mxfp4all` to `0.048980` (**`-18.7%`** vs `q2p875q4`'s `0.060257`), and improves `mean_top64_kl` (`0.028533` vs `0.029908`) and `top1_agree` (`88.50%` vs `87.13%`); `mxfp4mix` vs `q2p875q4` records `91.54%` top-1 agreement (`mean_top64_kl=0.003046`).
- **Phase 3C Cold Sweep (`AFF_PCACHE_PREFILL_CKPT=0`, `c8192`):** `q2p875q4` (`l4k` `1,079.6/1,298.7 pp`, `28.02/56.18 tg`; `l16k` `2,282.3/2,363.3 pp`, `53.41/52.29 tg`; `l64k` `2,442.2/5,096.0 pp`, `53.56/48.64 tg`; `code_edit` `1,479.4/1,578.2 pp`, `30.46/46.67 tg`; `p4k` `937.2/1,070.1 pp`, `14.97/17.90 tg`), `mxfp4mix` (`l4k` `987.8/1,159.1 pp`, `26.08/44.91 tg`; `l16k` `2,136.3/2,193.2 pp`, `34.80/39.05 tg`; `l64k` `2,302.1/4,812.6 pp`, `40.94/44.98 tg`; `code_edit` `1,331.2/1,433.3 pp`, `22.64/38.65 tg`; `p4k` `844.4/954.9 pp`, `13.06/19.78 tg`), `mxfp4all` (`l4k` `699.4/793.4 pp`, `16.97/25.39 tg`; `l16k` `1,526.5/1,546.3 pp`, `21.92/23.76 tg`; `l64k` `1,671.8/3,406.7 pp`, `26.16/25.01 tg`; `code_edit` `940.6/1,013.8 pp`, `14.42/24.07 tg`; `p4k` `622.7/667.0 pp`, `9.46/14.68 tg`).
- **Suite C (`step_c`, 4 prompts):** `q2p875q4` (`42.33 s`, `68.33%` acc, `125.24 ms/blk`), `mxfp4mix` (`48.81 s`, **`69.77%` acc**, `155.94 ms/blk`), `mxfp4all` (`75.74 s`, `66.73%` acc, `254.16 ms/blk`).
- **Tests & Audits:** Cargo workspace offline release tests 100% PASS, `6/6` offline CPU CTests PASS, **`19/19` GPU+CPU container CTests PASS** (`test_mxfp4_kernels` + `check_heterogeneous_mxfp4_demand_and_elastic`), `audit_elf.py` (`0` new spills/`0` flash2 violations), `audit_cpu_isa.py --mode avx` (`0` violations across `12` targets), `mxfp4mix` & `mxfp4all` elastic shrink/regrow (`3,325 == 3,325` and `2,534 == 2,534`), `30/30` BOS (`bos_hits=0`), `DRY 3/3`, `func_verify 3/3`, `probe_bug567` (`all_pass: true`), `0` `hipError`.
- Report: [v6.6.0 Selective MXFP4 Architecture & 3-Arm Benchmark](docs/v6.6.0-mxfp4-selective-benchmark.md).

#### `v6.5.0` (`q2p875q4`) vs `v6.6.0` (`mxfp4mix` Selective)

| Metric | `v6.5.0` (`q2p875q4`) | `v6.6.0` (`mxfp4mix`) | Delta (`mxfp4mix` vs `v6.5.0`) |
|---|---|---|---|
| **Routed Expert Quant** | Uniform `2.875 bpw` Q2 (`L0–39`) | `L24–30,32` full `AFF_MXFP4` (`4.25 bpw`) + `L15,20,23,31,33,37,39` `down` MXFP4 + rest Q2 | `3` heterogeneous size classes (`+12.3%` avg shard) |
| **Container / Host Pool** | `190.4 GiB` / `182.4 GiB` (`--host-pool-mib 200000`) | `213.72 GiB` / `204.7 GiB` (`--host-pool-mib 240000`) | `+23.32 GiB` disk / `+22.3 GiB` RAM |
| **NUMA Residency (Pool / Engram)** | `100.0%` N0 / `100.0%` N1 | `100.0%` N0 / `100.0%` N1 | Same (`0` spill) |
| **VRAM Resident Experts** | `3,711` base + `48` bonus (`3,759`) | `3,279` base + `46` bonus (`3,325`) | `-432` base (`-11.6%`) |
| **Decode `vram_loan` Slots** | `436` | `294` | `-142` (`-32.6%`) |
| **Startup / KFD Teardown** | `89.1–91.0 s` / `4.63–4.65 s` | `95.5 s` / `4.82 s` | `+4.5–6.4 s` / `+0.17 s` |
| **Perplexity (`--kl-eval`, 8,183 pos)** | `1.972171` (`q2p875q4` arm) | **`1.969608`** (best of 3 arms) | **`-0.002563`** (better) |
| **`p95_top64_kl` vs `mxfp4all`** | `0.060257` | **`0.048980`** | **`-18.7%`** tail divergence |
| **`mean_top64_kl` / `top1_agree`** | `0.029908` / `87.13%` | **`0.028533`** / **`88.50%`** | **`-4.60%`** KL / **`+1.37 pp`** top-1 |
| **`p4k` Cold `pp1 / pp2` (tok/s)** | `925.8 / 1,071.2` | `844.4 / 954.9` | `-8.8% / -10.9%` |
| **`p4k` Cold `tg1 / tg2` (tok/s)** | `14.38 / 19.13` | `13.06 / 19.78` | `-9.2%` / **`+3.4%`** |
| **`l4k` Cold `pp1 / pp2` (tok/s)** | `1,084.8 / 1,295.4` | `987.8 / 1,159.1` | `-8.9% / -10.5%` |
| **`l4k` Cold `tg1 / tg2` (tok/s)** | `29.57 / 53.32` | `26.08 / 44.91` | `-11.8% / -15.8%` |
| **`l16k` Cold `pp1 / pp2` (tok/s)** | `2,279.3 / 2,364.6` | `2,136.3 / 2,193.2` | `-6.3% / -7.2%` |
| **`l16k` Cold `tg1 / tg2` (tok/s)** | `46.02 / 54.18` | `34.80 / 39.05` | `-24.4% / -27.9%` |
| **`l64k` Cold `pp1 / pp2` (tok/s)** | `2,452.1 / 5,100.7` | `2,302.1 / 4,812.6` | `-6.1% / -5.6%` |
| **`l64k` Cold `tg1 / tg2` (tok/s)** | `49.25 / 54.89` | `40.94 / 44.98` | `-16.9% / -18.1%` |
| **`code_edit` Cold `pp1 / pp2`** | `1,457.5 / 1,569.3` | `1,331.2 / 1,433.3` | `-8.7% / -8.7%` |
| **`code_edit` Cold `tg1 / tg2`** | `31.31 / 45.59` | `22.64 / 38.65` | `-27.7% / -15.2%` |
| **`step_c` / `suite_c` DSpark** | `41.18 s` (`128.69 ms/blk`) | `48.81 s` (`155.94 ms/blk`, `69.77%` acc vs `68.33%` `v6.6.0 q2`) | `+18.5%` wall / `+21.2%` `ms/blk` |

- **Pros (`mxfp4mix`):**
  - Measurable quality improvement: best perplexity (`1.9696`), `-18.7%` tail KL (`p95`), `+1.37 pp` top-1 agreement against `mxfp4all`, and higher DSpark acceptance than `q2p875q4` on `v6.6.0` (`69.77%` vs `68.33%`).
  - Fits dual-R9700 NUMA physics: stays `100.0%` on NUMA Node 0 (`204.7 GiB` pool), avoiding `mxfp4all`'s Node 1 spill (`95.42%`) and `1.6x–1.8x` slowdown.
  - Zero-spill native `gfx1201` WMMA kernel (`0` VGPR spills, `19/19` CTests pass, exact elastic shrink/regrow recovery `3,325 == 3,325`).
  - Full backwards compatibility: `v6.6.0` still runs `model-moonmath-1017.aff` (`q2p875q4`) at full `v6.5.0` speed (`56.18` `l4k tg2`, `125.24 ms/blk` `suite_c`) for instant rollback.
- **Cons (`mxfp4mix`):**
  - Decode speed cost: warm `tg2` drops `15%–28%` (`l4k` `53.3 -> 44.9`, `l16k` `54.2 -> 39.1`, `l64k` `54.9 -> 45.0`, `code_edit` `45.6 -> 38.7` tok/s) because `+12.3%` larger shards reduce VRAM slots (`-432` base, `-142` loan) and increase PCIe miss bytes.
  - Prefill and DSpark latency cost: cold `pp` drops `6%–11%`; `suite_c` wall increases `+18.5%` (`41.18 s -> 48.81 s`).
  - Higher host footprint: requires `+22.3 GiB` Node 0 RAM (`204.7 GiB` pool, `--host-pool-mib 240000`) and `+23.3 GiB` disk (`213.72 GiB`).
- **Conclusion:** Use `v6.6.0` with `mxfp4mix` as the default quality-first deployment (sharpest tail accuracy while remaining `100%` NUMA-0 resident and interactive at `39–45 tok/s` warm decode and `~4.8k tok/s` `l64k` prefill); use `q2p875q4` (`model-moonmath-1017.aff`) on `v6.6.0` when raw decode speed (`52–56 tok/s`) takes priority over tail accuracy.

## [6.5.0] — 2026-12-03 — "Dual-`gfx1201` Architectural Fixes, NUMA-1 2 MiB THP Engram & DSpark/Prefill Recovery (`5,100.7` Cold `l64k pp2`, `588.5k` Warm-Ckpt, `62.40` No-Elastic `l4k tg2`, `128.69 ms/blk` DSpark)"

Architectural and dataflow release (`c855bc5..d6dacc8`, `rc4` verified) that resolves the two remaining dual-`gfx1201` design errors (Ghost Dual-Stream MoE Split and Compute-Queue Prefetch Flood + Uncached `ld_nt` Pooled Reads), recovers both `v6.4.0` cold `pp` and `step_c` DSpark regressions, replaces file-backed `mmap` Engram (`model-00047/00048`) with `100.0%` NUMA-1 `MPOL_BIND` `2 MiB` THP `PackedThp` (`188.83 GiB`, `0` legacy file mmap, `-53%` KFD teardown), and integrates `Luce-Org/lucebox` hardening (`#1068`, `DS41.md` `mlock2` 64 GiB headroom guard, `#1020`, `#1082`).

### Added & Changed
- **Dual-`gfx1201` Architectural Design Fixes & `v6.4.0` Cold `pp` / `step_c` Recoveries (`c855bc5`, `bcd750e`, `src/gpu/{expert_kernel,moe_plan,static_placement,dense_gpu,tp_allreduce,sampler_gpu}.{h,hip}`, `crates/aff-engine/src/{spec_decode,prefill,dspark}.rs`):**
  - **Design Error #1 (Ghost Dual-Stream MoE Split):** Added `AFF_MOE_UNIFIED_STREAM=1` (collapses `8` buckets / `2` streams into `4` unified buckets on `D.stream` when `hybrid_cu_frac() == 1.0`, eliminating `320` cross-stream `BARRIER_AND` packets/pass and doubled MoE launches) and `AFF_MOE_INTERLEAVE_RANKS=1`.
  - **Design Error #2 (Compute-Queue Prefetch Flood & Uncached `ld_nt` Pooled Reads):** Added `AFF_POOLED_MALL_MULTI=1` (`kExpertTileCachePooledBit` `0x80000000u` on multi-tile `NT=8` pooled weights -> `VGPRs: 184`, `Occ=4`, `Spills: 0`) and bounded `O(P)` `moe_prefetch_pack_hip` (`16` blocks) with an `O(P)` histogram ranker.
  - **Cold `pp` Recovery:** Reverted `AFF_EXPERT_HALFTR_DEDUP=0` and `AFF_PREF_BY_SPLIT_PHASE=0` (`pref_cap` grid `128 -> 16`) and lowered `tp_allreduce` `SCOPE_SYS` `s_sleep(1)` threshold to `z > 1`.
  - **`step_c` DSpark Recovery:** Switched `engram_impl` and `draft_proj` to range-selective loan reclaim (`b_q_reclaimed_hi`, `b_qtm_reclaimed_hi`, `b_y_reclaimed_hi`); restored `AFF_LOAN_BURST_ADMIT=1` / `AFF_LOAN_REFILL_STRIDE=8` (`kCandRefreshTicks=256`); restored `AFF_TP_AR_NARROW_BLK` default `32` (`live >= 2`) / `16` (`live == 1`); enabled `AFF_TP_AR_FP8_VEC4=1` (`uint4` 16B P2P BAR stores) and `OutBf16` `batch_head_sample` `peer_bf16` on the FP8 LM head (`hs_bf16` ordering fix `bcd750e`); enabled unconditional `cost_ema[]` calibration + early `dspark_seed` overlap (`seeded_next_pos`), `draft_attend` split (`nt=1, nsp=2`, `AFF_DRAFT_ATTN_SPLIT=1`), Markov scalar `first_id`, `AFF_IDX_FULL_BQ=1`, and `nt_kv` up to `n <= 16`.
- **Engram Format, NUMA-1 `2 MiB` THP Packing & Dataflow (`c855bc5`, `d6dacc8`, `crates/aff-engram/src/lib.rs`, `crates/aff-core/src/numa.rs`, `crates/aff-engine/src/{prefill,decode}.rs`, `src/gpu/dense_gpu.hip`):**
  - Replaced file-backed `mmap` (`model-00047/00048`, `24.71 GiB` SSD swap/eviction, `6,282,994` major faults, split W/S tensors `91.55 GiB` apart) with `RwLock<EngramBacking>` (`Mmap` | `PackedThp`) and `AFF_ENGRAM_THP_PACK=1` (`188.83 GiB` packed `[256B E4M3 | 8B E8M0]` in `42.07 s` across 8 NUMA-1 threads), `K_PREFETCH_AHEAD=3`, `gather_mxfp8_strided` with runtime-guarded AVX2 (`0` bare AVX2 leaks), `BatchOps::engram_stage_claim` (`kEngRingBudget=128u<<20`), `EngramBgWorker` Tile-0 overlap, Layers 15..39 pre-hash/gather, and async `decode.rs` Engram.
  - Added NUMA-1 `MPOL_BIND` (`mbind_bind_node`, `48 GiB` headroom guard) + `2 MiB` THP `MADV_POPULATE_WRITE` pre-touch + post-unmap `POSIX_FADV_DONTNEED` (`d6dacc8`), lifting Node-1 `PackedThp` residency from `75.94%` to **`100.0%` (`49,501,696 / 49,501,696` pages, `N0=0`)**, **`0` legacy file mmap (`RssFile=117,680 kB`)**, **`AnonHugePages = 371.18 GiB` (`389,214,208 kB`, `99.5%` of `RssAnon`)**, and cutting KFD teardown **`-53%`** (`9.87–10.01 s -> 4.625–4.650 s`).
- **External Codebase Distillations (`880bf70`, `1960c8e`, `8791304`, `372df2c`):**
  - Landed `Luce-Org/lucebox` `#1068` zombie/exited KFD PID filtering (`kfd_is_clear.py`), `DS41.md` `mlock2` `64 GiB` `MemAvailable` headroom guard (`AFF_POOL_MLOCK` / `AFF_ENGRAM_MLOCK`), `#1020` `repair_bare_dsml` Case 4 fix for `</think>` quoted inside DSML tool params (+ regression test), and `#1082` `aff-tokenizer` CJK/digit pre-split parity test; cross-checked `vllm-project/vllm` (`49f06099`, `05cf66df`), `Niko1221/Strata` (`v_cvt_f32_fp8`, `#7009`), and `mw00/project-maya` early async Engram + `DraftPolicy` cost calibration.

### Benchmarks & Verification (`v6.5.0-rc4 @ d6dacc8`, `c8192`)
- **Wave 4B (Elastic / NUMA / BOS):** Startup `89.079 s`, RSS `236.8 GiB -> 373.34 GiB` (`391,481,564 kB`), **`HostExpertPool N0 = 100.0%`** (`47,804,160 / 47,804,160`, `182.36 GiB`), **`Engram PackedThp N1 = 100.0%`** (`49,501,696 / 49,501,696`, `188.83 GiB`, `42.07 s` pack), `engram_legacy_file_mapped=0` (`RssFile=117,680 kB`), `AnonHugePages=371.18 GiB` (`389,214,208 kB`, `99.5%` of `RssAnon`); live shrink (`12,168.7 / 12,387.8 MiB` free, `1,736` slots) -> `'391'` (`bos=0`) -> `409 model_busy` -> regrow restores `3,759` primary (`3,711` base) + `436` loan (`4,195` dec; `[316, 315] MiB` free) -> `'899'` (`bos=0`); `30/30` BOS (`total_bos_hits=0`), `KFD=4.650 s`, `hip_error_count=0`.
- **Wave 4C Cold (`AFF_PCACHE_PREFILL_CKPT=0`, `c8192`):** Startup `90.956 s`, `3,711/15,360` experts (`44.0 GiB` in `12.8 s`); `l4k` `1,084.8 / 1,295.4` `pp` (`+7.01% / +9.37%` vs `v6.4.0`; `+0.55% / +3.23%` vs `v6.3.0`), `29.57 / 53.32` `tg` (no-elastic `l4k`: `1,066.3 / 1,288.8 pp`, `28.57 / 62.40 tg`); `l16k` `2,279.3 / 2,364.6` `pp` (`+6.26% / +6.77%`), `46.02 / 54.18` `tg` (`+23.53%` `tg2`); `l64k` **`2,452.1 / 5,100.7` `pp` (`+5.60% / +5.83%` vs `v6.4.0`, new cold record)**, **`49.25 / 54.89` `tg` (`+6.07% / +5.15%`)**; `code_edit` `1,457.5 / 1,569.3` `pp`, `31.31 / 45.59` `tg`; `p4k` `925.8 / 1,071.2` `pp`, `14.38 / 19.13` `tg`.
- **Wave 4C Default Warm-Ckpt (`AFF_PCACHE_PREFILL_CKPT=1`, `c8192`):** `p4k pp2=30,166.1 (0.1 s)`, `l4k pp2=63,438.0 (0.1 s) tg=29.04 / 56.55`, `l16k pp2=156,694.9 (0.1 s) tg=43.88 / 50.44`, **`l64k pp2=588,544.7 (0.1 s) tg=50.53 / 50.84`**.
- **Wave 4C `step_c`:** `41.18 s`, **`24.87 tok/s` agg** (`25.54 tok/s` mean: `math_proof=26.18`, `cpp_bug=23.71`, `json_schema=30.34`, `logic_puzzle=21.91`), `320` blocks, `704/989 = 71.18%` acc, `3.091 drf/blk`, **`128.69 ms/blk` weighted (`-8.92%` vs `v6.4.0`)**, `136.81 ms/blk` unweighted (`-7.21%` vs `v6.4.0`).
- **Tests & Audits:** Rust workspace tests PASS (`aff-chat 4/4`, `aff-tokenizer 10/10`, `aff-engram 16/16 -> 10/10` + `aff-core 12/12`, `aff-placement 4/4`, `aff-engine 10/10 + 9/9`), `6/6` offline CPU CTests (`0.10 s`), **`18/18` GPU+CPU container CTests (`39.62 s`, incl. `test_v650_kernels` `5/5`)**, `audit_elf.py` (`new_spills_or_scratch=0`, `flash2_budget_violations=0`, `buffer_load_b96 count: 60`), `audit_cpu_isa.py --mode avx` (`0` violation(s) across `12` targets), `func_verify 3/3` (`test_a_stride`, `test_b_think_ckpt`, `test_c_dry_reasoning`), `DRY 3/3`, `probe_bug567` (`all_pass=true`), `KFD=4.625 s`, `hip_error_count=0`.
- Report: [v6.5.0 Dual-gfx1201 Fixes, NUMA-1 2 MiB THP Engram & DSpark Benchmark](docs/v6.5.0-design-engram-dspark-benchmark.md).

## [6.4.0] — 2026-12-02 — "Radiance `2.4.1` Backports, Dual-`gfx1201` PCIe Optimization & Warm-Ckpt (`53.88` `l4k tg2`, `556.7k` Warm-Ckpt `l64k pp2`, `3,761` Elastic Restore)"

Radiance `2.4.1` (`fe12b49a61`) backport and dual-`gfx1201` NUMA/PCIe optimization release that verifies clean-room StillDeadcode Affinity provenance (`100%` parity with `upstream/main` `511e25b` and `neuromaniac/{main,v4-fixes,v41}`), lands `#646` prefill placement freeze (`AFF_PREFILL_FREEZE_PLC=1`), `#673` default-ON prefill/history-end pcache checkpointing (`AFF_PCACHE_PREFILL_CKPT=1`), `2.4.1` elastic `/v1/vram` `bonus_span` + residency map + `set_tier_no_cooldown` + `act_tail_` drain + atomic `plc_` publish, `#675` logit-space radix `top_k` + `b24` LDS compaction + bitonic sort, and `a8c8066d` `mlock2(MLOCK_ONFAULT)` opt-in (`AFF_POOL_MLOCK=0`), plus 4 dual-`gfx1201` root-complex fixes (`kHalfTrDedup`, range-selective `vram_loan` reclaim, Engram `e_stage_buf[2]` double-buffering, and `AFF_TP_AR_NARROW_BLK=16` + `s_sleep(1)`), restoring full occupancy in `rc5` after Wave 3 A/B reverts (`NT=8` `af_all` and `flash_kernel` `waves_per_eu`).

### Added & Changed
- **Radiance `2.4.1` (`fe12b49a61`) Backports & `rc5` Occupancy Restorations (`src/gpu/{static_placement,sampler_gpu,attn_flash}.{h,hip}`, `src/engine/expert_heat.{h,cpp}`, `crates/aff-{engine,placement,cli,pcache}`):**
  - Ported `#646` (`AFF_PREFILL_FREEZE_PLC=1`) to freeze placement updates during prefill and `#673` (`AFF_PCACHE_PREFILL_CKPT=1` default-ON) for prefill and history-end pcache checkpoints (`0.1 s` warm `pp2` across `p4k`–`l64k`).
  - Ported `2.4.1` elastic `/v1/vram` `bonus_span` + residency map + cooldown reset (`ExpertHeat::set_tier_no_cooldown()`) + `act_tail_` drain + atomic `plc_` publish (`plc_publish_hip`), restoring all `3,761` primary+bonus experts (`mapped_mib=[23,058, 22,820]`).
  - Ported `#675` (`src/gpu/sampler_gpu.hip`) logit-space radix `top_k` + `b24` LDS compaction + bitonic sort (zero per-vocab `__expf`) and `a8c8066d` (`crates/aff-placement/src/host_pool.rs`) `mlock2(MLOCK_ONFAULT)` opt-in (`AFF_POOL_MLOCK=0` default); documented `#672` N/A (Affinity KV uses contiguous `VirtualSpan`).
  - Reverted `NT=8` `af_all` (`182` VGPR / 4-wave cap) and `flash_kernel` `waves_per_eu` (`135` VGPR regression) in `rc5` after Wave 3 A/B isolation (`rc2`/`rc3`), restoring full occupancy (`flash_kernel` `128..210` VGPRs).
- **Dual-`gfx1201` PCIe Topology & 4 Architectural Fixes (`src/gpu/{expert_kernel,moe_plan,static_placement,dense_gpu,tp_allreduce}.{h,hip}`, `crates/aff-engine/src/prefill.rs`):**
  - **MoE PCIe & `kHalfTrDedup`:** Enabled `AFF_PREF_BY_SPLIT_PHASE=1`, `AFF_RES_TILE128_MIN=512`, and `dpp_xor_lane<1>` + `buffer_load_b64` odd-lane dedup raising `b64 TH_LOAD_NT` `16 -> 46`; kept `AFF_MOE_SINGLE_JOIN=0` opt-in after Wave 3 A/B showed prefill disjointness cost `-121` experts and narrow single-join cost `+4.3% ms/blk`.
  - **`vram_loan` Range-Selective Prefill Reclaim:** Added `reclaim_vram_loan_used` (`grow_w8a8` / `reclaim_vram_loan_for_prefill_n`), `kCacheTop=256`, and PCIe-safe `BURST=2` / `STRIDE=4` / `YIELD_PRIMARY=1`.
  - **Engram Double-Buffering & Threshold Gates:** Added `64 MiB` `e_stage_buf[2]` double-buffering, `q8_tail_src` reuse in `batch_indexer_q`, `lo <= 16` serial `gather_mxfp8`, and `live >= 64` UVA gate.
  - **Cross-Root-Complex `tp_allreduce`:** Set `AFF_TP_AR_NARROW_BLK=16` (`32 -> 16` flags while preserving `use_reg_form` for `live <= 9`) plus `if (z > 16ull) __builtin_amdgcn_s_sleep(1)`.

### Benchmarks & Verification (`v6.4.0 @ 17a5d6c`, `c8192`)
- **Wave 4B (Elastic / NUMA / BOS):** Startup `84.604 s`, RSS `184.8 GiB (24.49%)`, **`HostExpertPool N0 = 100.0%`**, **`Engram N1 = 100.0%`**, **`mincore = 99.84%`** (`model-00047` & `model-00048`); live `/v1/vram` shrink (`12,179.2 / 12,455.9 MiB` free, `1,736` slots) -> `'391'` (`bos=0`) -> `409 model_busy` -> regrow restores all **`3,761` primary+bonus experts (`mapped_mib=[23,058, 22,820]`)** -> `'899'` (`bos=0`); `30/30` BOS (`0` hits), `KFD=9.867 s`, `hip_error_count=0`.
- **Wave 4C Cold (`AFF_PCACHE_PREFILL_CKPT=0`, `c8192`):** Startup `91.047 s`, RSS `185.1 GiB`, `3,722` primary + `39` bonus + `436` loan; `l4k` `1,013.7 / 1,184.4` `pp`, **`28.83 / 53.88` `tg` (`+9.47%` `tg2`)** (no-elastic `1,020.3 / 1,184.3 pp`, `26.86 / 48.26 tg`); `l16k` `2,145.1 / 2,214.6` `pp`, **`50.30 / 43.86` `tg` (`+10.45%` `tg1`)**; `l64k` `2,322.0 / 4,819.6` `pp`, `46.43 / 52.20` `tg`; `code_edit` `1,424.0 / 1,495.7` `pp`, `27.67 / 42.23` `tg`; `p4k` `885.2 / 974.3` `pp`, `14.07 / 17.61` `tg`.
- **Wave 4C Default Warm-Ckpt (`AFF_PCACHE_PREFILL_CKPT=1`, `c8192`):** `p4k pp2=40,128.2 (0.1 s)`, `l4k pp2=52,721.4 (0.1 s) tg=27.29 / 50.63`, `l16k pp2=185,258.0 (0.1 s) tg=48.92 / 57.22`, `l64k pp2=556,747.8 (0.1 s) tg=49.28 / 51.63`.
- **Wave 4C `step_c`:** `43.52 s` (`23.53 tok/s` agg, `23.91` mean: `math_proof=24.94`, `cpp_bug=23.17`, `json_schema=26.36`, `logic_puzzle=21.16`), `308` blocks, `716/979 = 73.14%` acc, `3.32 tok/blk`, `141.30 ms/blk` weighted / `147.44` unweighted (`rc4` recorded `43.99 s` / `132.50 ms/blk`).
- **Audits & Gates:** **`17/17` GPU+CPU CTests (`31.87 s`)**, `37,278` `gfx1201` kernels (`14` code objects, `0` new spills/scratch, `0` flash2 violations), `0` AVX leaks (`12` targets), `func_verify 3/3`, `DRY 3/3`, `probe_bug567` (`all_pass=true`), `KFD=10.008 s`, `hip_error_count=0`.
- Report: [v6.4.0 Radiance 2.4.1 & Dual-gfx1201 Benchmark](docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md).

## [6.3.0] — 2026-12-01 — "PCIe Prefill `D.b_y` Staging, `L20` Split, Wide DSpark, NUMA-1 Engram & `gfx1201` Kernels (`5,031.0` `l64k pp2`, `2,419.1` `l64k pp1`, `126.10 ms/blk` DSpark)"

PCIe prefill and dataflow release that fixes `vram_loan_reclaimed_` tracking to unlock `D.b_y` pooled expert staging (`AFF_PREF_BY_STAGE=1`, `AFF_PREF_BY_MIN_TOK=129`) and wide `step=128` DSpark seeding, splits `L20` `replay_cut` attention to eliminate dead 64-head Q and redundant `kv_commit` overwrites, adds `quant_act_tail` / `begin_ids_uva` / `last_tok_head`, adds cpuset-aware NUMA-1 Engram worker pinning (`--cpuset-cpus=0-95`), upgrades prefill FP8 GEMMs and in-place `tp_allreduce` (`AFF_TP_AR_SPILL_INPLACE=1`), verifies the 4 `/btw` (`b5797e3b`) design errors, and delivers double-digit prefill gains across every depth.

### Added & Changed
- **`vram_loan_reclaimed_` Tracking & `D.b_y` Pooled Expert Staging (`src/gpu/dense_gpu.{h,hip}`, `src/gpu/moe_plan.{h,hip}`, `src/gpu/static_placement.{h,hip}`):**
  - Added explicit `vram_loan_reclaimed_` tracking (`reclaim_vram_loan_for_prefill()`, `release_vram_loan_for_decode()`, `loan_range_clear()`) so `D.b_y` loan bounds clear reliably on prefill entry under `AFF_VRAM_LOAN=1` without silent fallback.
  - Enabled `AFF_PREF_BY_STAGE=1` (`AFF_PREF_BY_MIN_TOK=129`, `MoePlanStatus::n_pref`, `moe_pref_arena()`) to stage hot pooled experts across PCIe into `D.b_y` before wide MoE tile execution.
- **`L20` `replay_cut` Split Tail, `quant_act_tail`, `begin_ids_uva` & `last_tok_head` (`crates/aff-engine/src/{ops_abi.rs,prefill.rs}`, `src/engine/model.h`, `src/gpu/dense_gpu.{h,hip}`):**
  - Added `batch_attn_kv_tail`, `batch_attn_q_only`, and `batch_slice_tail(..., skip_q=true)` (`slice_tail_ex`) so non-attending `replay_cut` layers skip dead 64-head Q projections and `21×` redundant ring overwrites on non-surviving prefix tokens.
  - Added `quant_act_tail` across `batch_attn_q_norm_proj`, `batch_indexer_q`, and `build_v41_keys`, `batch_begin_ids_uva` (`AFF_BEGIN_IDS_UVA=1`) for UVA chunk token streaming, and `batch_last_tok_head` for device-side final-token logit projection across all head quant formats.
- **Wide DSpark Seeding & Cpuset-Aware NUMA-1 Engram (`crates/aff-engine/src/dspark.rs`, `crates/aff-core/src/numa.rs`, `crates/aff-engine/src/prefill.rs`, `deploy/`):**
  - Switched `dspark_seed` to `step = 128` wide `draft_proj`/`draft_kv` launches with automatic `K_SPEC_TOK` fallback.
  - Added `init_process_cpuset()`, `numa1_cpu_count()`, and `pin_thread_numa1()`, intersecting `/sys/devices/system/node/node1/cpulist` with container affinity and widening `deploy/` to `--cpuset-cpus=0-95`. Engram background warming completes **`188.83 GiB` in `111.14–115.80 s`** (`99.84%` / `99.84%` N1 residency) while keeping `HostExpertPool` **`100.0%` Node 0**.
- **`gfx1201` HIP Kernels & `/btw` Verification (`src/gpu/batch_kernels.hip`, `src/gpu/tp_allreduce.hip`):**
  - Added `PingPongPrefill` (`AFF_GEMM_PREFILL_PP=1`, `NT == 8u`) and aligned `float4` split-K reduction (`vec4_ok`) in `gemm_fp8_body`, and gated `tp_ar_fp8_staged_kernel` in-place spill cache behind `AFF_TP_AR_SPILL_INPLACE=1` with `wave_barrier` (closing all 4 `/btw` design errors).
  - Reverted regressing `rc1`/`rc2` edits (`expert_kernel`, `static_placement`, `rms_stripe_sum_sq`) after ELF/ISA and Wave 3 ablation (`0` spills/scratch across `37,207` `gfx1201` kernels).

### Benchmarks & Verification (`v6.2.0` vs `v6.3.0`, `c8192`)
- `l4k` (`4,031` tok): **`pp1=1,078.9` (`+10.13%`)**, **`pp2=1,254.9` (`+3.00%`)**, `tg1=28.51`, `tg2=49.22`; no-elastic `l4k`: `pp1=1,075.3`, `pp2=1,264.4`, `tg1=26.98`, `tg2=51.57`.
- `l16k` (`16,104` tok): **`pp1=2,245.2` (`+9.42%`)**, **`pp2=2,314.6` (`+9.44%`)**, `tg1=45.54`, `tg2=44.46`.
- `l64k` (`63,863` tok): **`pp1=2,419.1` (`+10.90%`)**, **`pp2=5,031.0` (`+11.76%`)**, **`tg1=50.41` (`+3.19%`)**, **`tg2=53.20` (`+3.00%`)**.
- `code_edit` (`6,819` tok): **`pp1=1,440.9` (`+15.50%`)**, **`pp2=1,541.4` (`+11.84%`)**, `tg1=30.59`, **`tg2=46.41` (`+1.38%`, `87.7%/87.4%` acc)**.
- `p4k` (`3,810` tok): **`pp1=932.2`**, **`pp2=1,034.5`**, `tg1=14.53`, `tg2=18.21`.
- `step_c` 4-prompt DSpark: `24.17 tok/s` agg (`24.40 tok/s` mean: `math_proof=24.48`, `cpp_bug=23.47`, `json_schema=28.87`, `logic_puzzle=21.84`), **`126.10 ms/blk` weighted (`-6.94%` vs `v6.2.0`)**, **`134.99 ms/blk` unweighted (`-4.88%`)**, **`72.04%` acc (`688/955`)**, `2.842 drf/blk`.
- Audits & gates: Cargo workspace release tests PASS, `6/6` offline CPU CTests (`0.10 s`), **`16/16` GPU+CPU container CTests (`30.31 s`)**, `37,207` `gfx1201` kernels (`14` code objects, `0` spills/scratch, `buffer_load_b96 count: 30`), `0` AVX leaks (`12` targets), `30/30` BOS (`0` hits), `DRY 3/3`, `func_verify`, `probe_bug567`, `pcache` (`19.1 ms`, `0o644`), live `/v1/vram` shrink/regrow, KFD teardown `9.614–9.635 s`, `hip_error_count=0`.

## [6.2.0] — 2026-12-01 — "Holistic Engine & Engram NUMA-1 Optimization, Single-Owner Rust FFI & `aff-proxy` (`979.7 / 55.48` `l4k`, `135.50 ms/blk` DSpark, `99.84%` N1 Engram)"

Holistic optimization release that eliminates duplicate C++ `AffReader` / `AffCodebook` / `HostExpertPool` host ownership via borrowed Rust views, parallelizes NUMA-1 Engram table warming across 8 scoped workers, overlaps half-depth `aff-pcache::publish()` writes, fixes `<128`-row FP8 scale rounding and format bugs in `gfx1201` HIP kernels while validating `tp_ar*` / `hcn_v41_collapse_sq_kernel`, adds a multithreaded Rust TCP cutover proxy (`aff-proxy`), and completes Stage 4A–4D verification (including A/B rejection of regressing opt-in flags).

### Added & Changed
- **Parallel NUMA-1 Engram Warming & Bounds Hardening (`crates/aff-engram/src/lib.rs`, `crates/aff-cli/src/runtime.rs`):**
  - Fixed `AFF_ENGRAM_WARM` (`!= "0"`), added safetensors header/bounds validation, switched circular index wrap to `rem_euclid`, added trailing prefetch and `truncate_to`, and moved warm start after `host_pool` settle.
  - Parallelized `start_background_warm_numa1()` with an `aff-engram-warm` coordinator binding regions via `mbind_preferred_node(..., 1)` and 8 scoped `aff-engram-warm-w` workers issuing `set_thread_mempolicy_preferred(1)` + `MADV_WILLNEED` + `4 KiB` page touch across `64 MiB` chunks.
  - Warmed **`188.83 GiB` in `158.55 s`** (down from `231.45 s`), reaching **`97.46%`** (`model-00047`) and **`99.84%`** (`model-00048`) Node-1 residency (vs `1.36%` / `1.41%` prior) with `0` Node-0 eviction (`98.6 GiB` Node 0 free; `8/8` `aff-engram` tests PASS).
- **Single-Owner Rust Runtime & Placement FFI (`crates/aff-engine/src/{model,load,prefill,decode,lib}.rs`, `crates/aff-placement/src/host_pool.rs`, `crates/aff-gpu/src/{sys,placement,bridge,lib}.rs`, `crates/aff-cli/src/{runtime,server_mode,bin/affinity}.rs`, `src/gpu/{static_placement,aff_gpu_capi}.{h,hip}`):**
  - Eliminated duplicate C++ `AffReader`, `AffCodebook`, and `HostExpertPool`; switched GPU init to borrowed view APIs (`init_with_views`, `set_host_pool_view`, `engine_init_view`) backed by Rust `model.reader()`, `model.dspark_reader()`, and `Box<HostExpertPool>`.
  - Wired single-FFI `aff_gpu_placement_run_batch_from_dense` + `aff_gpu_env_cache_freeze(true)`, `>= 250 ms` `plane_snap_cache`, single-slot `sync_devices()` skip, `last_ev_dn` + top-64 `loan_cand_cache`, and concurrent `reclaim_vram_loan`.
  - Rust `16`-thread `host_pool` loaded `182.4 GiB` in `33.5 s` (`5.85–6.01 GB/s`), `0` SSD, `100%` `2 MiB` THP, `NUMA N0 = 100.0%` (`47,804,160 / 47,804,160`); static placement `3754/15360` experts (`44.5 GiB` in `12.5–12.7 s`), `+436` `vram_loan` (`1,325.1 MiB/card`).
- **Prefix Cache Staging Overlap & Multithreaded Rust Proxy (`crates/aff-pcache/src/lib.rs`, `crates/aff-tools/src/bin/aff_proxy.rs`):**
  - Added half-depth `publish()` staging overlap (`flush_batch = (queue_depth / 2).max(1)`), cutting `64,054`-token publish latency **`-24.6%`** (`22.4 ms → 16.9 ms`), keeping `index.bin` at mode `0o644` (`nblk=60505`, `nck=1793`, `fp=0x733de762fee543e6`, `0` SSD blocks).
  - Added `crates/aff-tools/src/bin/aff_proxy.rs` (`aff-proxy`, `--listen <host:port>`, `--target <host:port>`, `TCP_NODELAY`, half-close shutdown; `3/3` tests PASS) replacing Python port-cutover proxying.
- **`gfx1201` HIP Kernel Hardening & Bug Fixes (`src/gpu/*.hip`, `tests/test_v513_kernels.hip`):**
  - Kept `hcn_v41_collapse_sq_kernel` within `84–125` VGPRs and verified `tp_ar*` with `flat_load=0`, `ds_bpermute=0`, `scratch=0`, and `legacy_waitcnt=0`.
  - Fixed `src/gpu/static_placement.hip` (`tp_parts_` missing format arg), `src/gpu/dense_gpu.hip` (`((s.nrows + 127) / 128) * sh_sc_cols` & `hipMemcpy2D` height for `<128`-row FP8 tensors such as 32-row `idx_proj`), and `tests/test_v513_kernels.hip` (`ca.norm`, `max_mid = 4096u`, `attn_init`, `w_oa`, `v_kn`).
  - Removed buggy `AFF_ENGRAM_P2P_BF16` from `src/gpu/dense_gpu.hip`, and rejected `AFF_OVERLAP_SHEXP=1` and `AFF_KV_SKIP_DEAD_NCOMP=1` after Stage 4B A/B benchmarks showed decode/prefill/teardown regressions.

### Benchmarks & Verification (`v6.1.0` vs `v6.2.0`, `c8192`)
- `l4k` (`4,031` tok): **`pp1=979.7` (`+10.12%`)**, **`tg1=28.49` (`+2.26%`)**, **`tg2=55.48` (`+16.29%`)**; no-elastic `l4k`: `pp1=995.2`, `pp2=1227.8`, `tg1=27.37`, `tg2=50.42`.
- `l16k` (`16,104` tok): **`pp1=2052.0` (`+2.88%`)**, **`pp2=2114.9` (`+0.25%`)**, `tg1=43.29`, `tg2=47.40`.
- `l64k` (`63,863` tok): **`pp1=2181.3` (`+0.86%`)**, **`pp2=4501.7` (`+0.56%`)**, `tg1=48.85`, `tg2=51.65`.
- `code_edit` (`6,819` tok): **`pp1=1247.5` (`+12.86%`)**, `pp2=1378.2`, `tg1=30.22`, **`tg2=45.78` (`+0.20%`, `87.1%` acc)**.
- `step_c` 4-prompt DSpark: `24.63 tok/s` mean (`math_proof=24.54`, `cpp_bug=24.48`, `json_schema=28.23`, `logic_puzzle=21.28`), **`135.50 ms/blk` weighted (`-1.82%` faster)**, **`141.92 ms/blk` unweighted (`-2.51%` faster)**, `711/999 = 71.17%` acc, `3.192 drf/blk`.
- Audits & gates: `16/16` GPU container CTests PASS (`27.62 s`), `36,800` `gfx1201` kernels (`14` code objects, `0` spills/scratch, `buffer_load_b96 count: 30`), `0` CPU/AVX ISA leaks across 12 targets, `30/30` multi-turn BOS (`0` hits), `DRY 3/3`, `func_verify`, `probe_bug567`, live `/v1/vram` shrink/regrow, KFD teardown `9.237–9.302 s`, `hip_error_count=0`.

## [6.1.0] — 2026-11-30 — "GFX1201 Cache-Aware HIP Coalescing, Rust Hot-Path & I/O Optimizations (`2,162.6` / `4,476.6` `l64k` PP, `54.58` `tg1`, `138.01 ms/blk` DSpark)"

Performance, memory-hierarchy, and documentation release that closes the `v6.0.0` vs `v5.13.0` decode/DSpark forensics, audits Rust GPU toolchains vs RDNA 4 HIP C++ (retaining `100%` of GPU kernels in HIP C++ behind the typed C ABI), consolidates repository forks onto `main`, adds `H1`–`H5` `gfx1201` coalescing/LDS/staging optimizations and `R1`–`R2` Rust hot-path/I/O optimizations, and reorganizes `README.md` with performance progression under the ToC plus a Docker quickstart.

### Added & Changed
- **GFX1201 Cache & Data-Movement HIP Upgrades (`H1`–`H5`, `05141bc`, `2a4f811`, `a74d794`):**
  - **`H1` (`src/gpu/engram_gpu.hip`, `src/gpu/dense_gpu.{h,hip}`, `tests/test_engram_split_gate.hip`):** Coalesced Wave32 decode (`engram_gate_{partial,apply}_dec_kernel`, `nb <= 16`) and prefill (`engram_gate_{partial,apply}_tok_kernel`, `engram_gate_tok_wide_kernel`, `nb > 16`) along contiguous token lane `t`, removed `m0` indirect VGPR indexing in apply kernels, and replaced per-device `D.eng` with a `SharedStageRing` (`impl_->eng` prefill + `impl_->eng_dec` decode, `hipHostMallocPortable`).
  - **`H2` (`src/gpu/batch_kernels.hip`, `tests/test_v513_kernels.hip`):** Added `router_topk_v2_prefill_kernel<MAXOWN>` (`nb > 16`, 1 block / 32 tokens, `[32][33]` LDS transpose) with bitwise-identical prefill parity tests (`nb = 1, 5, 32, 64, 4096, 8192`).
  - **`H3` (`src/gpu/{static_placement,batch_kernels,tp_allreduce,attn_flash,dense_gpu}.hip`):** Cached immutable hot-path `std::getenv()` queries into `static const` locals while leaving test-mutated `setenv` flags dynamic.
  - **`H4` (`src/gpu/moe_plan.hip`):** Removed unread `PlanLds::rank` and union-aliased `L.run` over disjoint Phase C/E/F `L.gm` + `L.tc[2*NE..8*NE)` arrays, dropping `NB=8192` LDS usage from `57.3 KiB` to `43,524 B`.
  - **`H5` (`src/gpu/static_placement.hip`):** Replaced shared per-rank `loader_mu[p]`/`loader_st[p]` H2D serialization in `StaticPlacement::init` with per-worker `hipStreamNonBlocking` streams.
- **Rust Hot-Path, LTO & I/O Upgrades (`R1`–`R2`, `9a070c9`):**
  - **`R1` (`Cargo.toml`, `crates/aff-engine/src/{spec_decode,model,prefill}.rs`, `crates/aff-engram/src/lib.rs`, `src/gpu/aff_gpu_capi.{h,hip}`, `crates/aff-gpu/src/{sys,placement,lib}.rs`, `crates/aff-cli/src/runtime.rs`):** Added `cur_mlen < sfx_min_match` early exit, bounded `hist` tail slicing, zero-clone `dspark_confidence_slice()`, NUMA Node 0 pinned `aff-engram-*` Rayon threads + `lo < 2` / single-threaded `emb_bf16` / `n >= 256` hash thresholds, workspace `lto = "thin"`, and batched `aff_gpu_placement_batch_ptrs` C ABI lookup.
  - **`R2` (`crates/aff-pcache/src/lib.rs`, `src/engine/host_pool.cpp`, `crates/aff-placement/src/host_pool.rs`):** Pipelined `aff-pcache::publish()` across `queue_depth = 4` stage buffers (`index.bin` mode `0644` preserved) and enforced strict `2 MiB` virtual alignment before `MADV_HUGEPAGE` / `hipHostRegister`.
- **Packaging & Docs (`Dockerfile`, `VERSION`, `Cargo.toml`, `README.md`, `docs/`):**
  - Updated `VERSION`, `Cargo.toml`, and `Dockerfile` default `AFF_VERSION` to `6.1.0` / `v6.1.0`; moved `Measured Performance Progression` directly under the ToC in `README.md`; added a step-by-step Docker Hub/GHCR pull & run quickstart; and published the `v6.1.0` root-cause, Rust-vs-HIP GPU evaluation, and paired benchmark report.

### Verification & Performance (`v6.1.0 @ a74d794`)
- **Offline Tooling & Tests:** **`90/90`** Rust workspace release tests PASS; `7/7` dual-ISA host CTests (`avx` & `portable`); `0` CPU ISA violations across all 12 targets (`audit_cpu_isa.py --mode avx`, including `lto = "thin"`); `36,604` `gfx1201` kernels (`new_spills_or_scratch=0`, `flash2_budget_violations=0`, `buffer_load_b96 count: 30`); **`16/16`** container native CTests PASS (`3` CPU + `13` GPU, incl. `test_engram_split_gate` & `v512_kernels` `max_diff=0.000e+00`).
- **Live GPU Verification & Paired Benchmarks (`c8192`, `--vram-elastic`):** Startup **`86.663 s`** (`-1.003 s` vs `v6.0.0`, `183.4 GiB` RSS, `NUMA N0=100.0000%`, `100%` on `2 MiB` THP), **`l64k` `2,162.6 / 4,476.6` `pp1/pp2` (`+4.31% / +0.94%`) & `54.58 / 52.55` `tg1/tg2` (`+5.00% / +0.38%`)**, **`l16k` `1,994.5 / 2,109.7` (`pp2 +1.51%`, `49.47` `tg2`)**, **`l4k` `1,234.6` `pp2` (`+7.24%`) & `47.71` `tg2` (`+5.48%` elastic; `52.98` no-elastic within `0.4%` of `v5.13.0`)**, **`code_edit` `1,379.9` `pp2` (`+1.42%`) & `45.69` `tg2` (`+1.29%`, `87.1%` acc)**, **`step_c` `25.20 tok/s` / `138.01 ms/blk` block-weighted** (`145.58` unwt, `73.22%` acc), KFD teardown **`3.589 s`** (`-5.68%`, `0` `hipError`), `pcache` publish `10.6 ms` @16K / `22.4 ms` @64K (`index.bin` `0644`, `fp=0x733de762fee543e6`), live `/v1/vram` shrink (`12,015.9 / 12,146.9 MiB` free) + `409` + regrow (`3,734/3,734`), `DRY 3/3`, `probe_bug567`, and **`0/30` `BOS`** PASS.
- Report: [v6.1.0 GFX1201 Cache Coalescing & Rust Optimization Benchmark](docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md).

## [6.0.0] — 2026-11-30 — "Rust Engine Rewrite (`19` Workspace Crates, Clean `gfx1201` HIP C ABI, `13.2×` `aff-quantize`, `4,434.8` Strided `pp2` & `25.13` 4p DSpark)"

Major architectural release porting all host runtime, HTTP/SSE server, persistent prefix cache, BPE tokenizer, chat/DSML encoder, speculative drafter, ViT, quantization, NUMA/elastic placement controller, `affinity` executable, and all 7 CLI utilities (`aff-*`) into a **19-crate multithreaded Rust workspace** while preserving all **14 `gfx1201` HIP fatbin code objects (`36,464` kernels, `-ffp-contract=off`)** behind a typed C ABI (`src/gpu/aff_gpu_capi.{h,hip}`).

### Added & Changed
- **19-Crate Rust Host Workspace (`Cargo.toml`, `crates/aff-*`):**
  - **Foundation & UI (`713b619`, `93aa851`):** Added `aff-core` (V4/V4.1/DSpark/Engram config JSON, compile-time POD layout assertions, runtime `CPUID`/`XGETBV` ISA selection, NUMA Node 0 `mbind`), `aff-format` (mmap reader, lock-free `AtomicBool` + `pwritev` writer), `aff-safetensors` (Rayon parallel mmap sharding), `aff-ui` (triple-buffered `Snapshot` telemetry + bounded `crossbeam-channel` logger + 50 Hz sysfs probe), and `aff-ffi` (`libaff_rust.a`).
  - **Quantization, ViT, CPU Ops, Tokenizer & Speculative Draft (`81067b1`, `97cc891`, `b9d98b0`):** Added `aff-quant` (Rayon `fit_codebook`, 390,625-cell 4D codebook search, GGUF `imatrix`, `block32` Hadamard), `aff-vision` (`image` v0.25.10 + K-tiled Rayon 32-layer ViT), `aff-cpu-ops` (`avx1`/`avx2`/`avx512`/`avx512vbmi` kernels), `aff-tokenizer` (`aho-corasick` `default-features=false` + Rayon BPE `>= 4 KiB`), `aff-chat` (`Cow<str>` + `memchr` DSML framing), and `aff-draft` (persistent `crossbeam-channel` `SuffixSessionPool`, non-destructive SAM rollback, `CactusAccept`, `ThinkingBudget`, SIMD DRY scanner).
  - **I/O, HTTP Server, Placement & GPU C ABI (`0dd6baf`, `302372d`, `531d27a`):** Added `aff-engram` (parallel `MADV_WILLNEED` + AVX2-capped Rayon `gather_mxfp8`), `aff-pcache` (byte-exact `RIDX` `Slot=88 B`, `fp=0x733de762fee543e6`, 4-writer `crossbeam-channel` NVMe pool + `writev`/`readv`, `index.bin` mode `0644`), `aff-server` (bounded worker pool + `poll` `fd_alive` + AVX2 `json_escape` + `409 model_busy` + FIFO slots), `aff-placement` (`HostExpertPool`, `ExpertHeat`, Elastic VRAM + TTM sysfs settle poll, `vram_loan`), `aff-gpu` (safe RAII wrappers + Rust `GpuKeepalive`), and `src/gpu/aff_gpu_capi.{h,hip}` (`114` `extern "C"` exports).
  - **Engine Orchestration, Main Binary & CLI Suite (`02db2e4`, `4133022`, `db39c09`, `d63a173`):** Replaced `tools/affinity.cpp` and `src/engine/model.cpp` with `aff-engine` + `aff-cli` (linking `libaff_gpu.a` via `-Wl,--whole-archive`) and replaced all 7 `tools/aff_*.cpp` tools with native Rust binaries in `aff-tools` (`aff-quantize`, `aff-info`, `aff-cfgcheck`, `aff-engramcheck`, `aff-exphash`, `aff-fp8check`, `aff-vitcheck`). Updated `Dockerfile` for offline `rustup 1.99.0` + `CMake Release`, sanitized of `ubuntu` user and `.git`.

### Removed (`713b619`, `2d5349f`, `d63a173`)
- Purged 42 dead HIP/C++ GPU symbols (8 unreachable `__global__` kernels + 34 dead helpers/fields), 19 ghost CMake targets, 3 dead deploy env vars (`AFF_HC_FUSED_V2`, `AFF_HC_CHAINED`, `AFF_HC_CHAINED_MIN_ROWS`), and 43 superseded C++/C host sources (`28,575` lines removed in Wave 6B) including `stb_image.h`, legacy `src/rust_accel/`, `src/engine/{model,config,tokenizer,chat_encode,prefix_cache,engram}*`, `src/server/server.cpp`, and old CPU `tests/`.

### Verification & Performance (`v6.0.0 @ d63a173`)
- **Offline Tooling & Tests:** **`88/88`** Rust workspace release tests PASS; `13.2×` faster deterministic `aff-quantize` (`5.162 s` vs `68.316 s`, byte-identical SHA-256 `cec6a39e...`); `7/7` dual-ISA host CTests (`avx` & `portable`), `0` CPU ISA leaks across all binaries, `36,464` `gfx1201` kernels (`new_spills_or_scratch=0`, `flash2_budget_violations=0`, `buffer_load_b96 count: 30`), `3/3` CPU + **`13/13` GPU container CTests PASS** (`0` KFD PIDs left).
- **Live GPU Verification vs `v5.13.0` (`c8192`, `--vram-elastic`):** Startup `87.666 s` (`183.4 GiB` RSS, `NUMA N0=100.0000%`), **`p4k` `963.3 / 1,103.9` `pp1/pp2` (`+22.1% / +19.6%`) & `37.46` `tg2` (`+88.3%`)**, **`l4k pp1` `989.2` (`+7.7%`)**, **`l16k` `2,011.1 / 2,078.4` (`52.57` `tg2`, `+11.7%`)**, **`l64k` `2,073.2 / 4,434.8` (`51.98 / 52.35` `tg1/tg2`)**, **`code_edit` `1,155.7 / 1,360.6` (`45.11` `tg2`, `87.4%` acc)**, **`step_c` `25.13 tok/s` (`73.95%` acc, `3.738 tok/blk`)**, KFD teardown **`3.805 s`** (`-22.5%`, `0` `hipError`), existing NVMe `pcache` (`60,505` blk, `fp=0x733de762fee543e6`) intact, live `/v1/vram` shrink (`12,496.1` / `12,264.7 MiB` free) + `409` + regrow (`3,729/3,729`) PASS, `DRY 3/3`, `probe_bug567`, and **`0/30` `BOS`** stress PASS.
- Report: [v6.0.0 Rust Host Engine & CLI Rewrite Benchmark](docs/v6.0.0-rust-engine-rewrite-benchmark.md).

## [5.13.0] — 2026-11-29 — "Prefill Chunk 8192 (`4,430.9` Strided / `+22%..+35%` Cold PP), Expanded `vram_loan` (`436` Slots / `4,211` Decode Experts) & Live Elastic VRAM (`POST /v1/vram`)"

Wave 16 unlocks `--prefill-chunk-size 8192` as the hardware-verified auto default (`64 KiB` `moe_plan` LDS ceiling hit at `10240`), expands dynamic `vram_loan` to **`436` slots (`1,325.1 MiB/card`)** for **`4,211` total decode-resident experts**, promotes wide prefill multi-GEMM + FP8 AR hyper-connection expansion + `waves_per_eu(12, 12)` occupancy (`+21.09%..+34.54%` prefill across `16K`/`64K`/`code_edit`), and adds live chunked elastic VRAM resizing (`--vram-elastic`, `POST /v1/vram`, `GET /health` `vram_elastic` telemetry, `~24.2 GiB` live free-VRAM shrink/regrow).

### Added & Changed
- **Prefill Chunk `8192` & Hardware LDS Clamp (`tools/affinity.cpp`, `deploy/*`):**
  - Auto-defaults `prefill_chunk` to **`8192`** when `min_free >= 24 GiB` (else `4096`, preserving the `per_tok + kHeadroom` VRAM scale-down loop) and hard-clamps both `--prefill-chunk-size` CLI and `AFF_PREFILL_CHUNK` to `<= 8192u` with an explicit warning after `ablation_v513` measured `65,548 > 65,536 B` LDS overflow in `moe_plan_kernel` at `10240`.
- **Expanded `vram_loan` & Runtime Isolation Guards (`src/gpu/dense_gpu.{h,hip}`, `src/gpu/static_placement.hip`, `tests/test_v512_kernels.hip`, `tests/test_v513_kernels.hip`):**
  - Narrowed decode guards across `b_hc_alloc`/`b_hc_next_alloc`, `b_norm`, `b_block` (preserving `qr_off` when `qr_in_blk`), and `b_qtm` (`compute_qtm_narrow_guard` + `ext_ba8_narrow` export via 7-arg `moe_ext_arenas`), added **`D.b_y`** (`b_y_loan_lo`/`b_y_loan_hi`) to `DenseGpu::vram_loan_ranges()`, added `overlaps_by_loan()`/`overlaps_qtm_loan()` + `ensure_by()`/`reserve_runtime()`/`check_by_loan_write(b_emb)` guards, and added `Impl::Dev::ensure_tap_slot()`.
  - Expands decode `vram_loan` from `108` (`328.2 MiB/card`) in `v5.12.1` to **`436` slots (`1,325.1 MiB/card`)** at `c8192` (**`4,211`** effective decode experts = `3,775 + 436`) and `200` slots at `c4096` (`4,119` decode experts).
- **Prefill Fusions, Overflow `moe_plan` Priority & Occupancy (`src/gpu/moe_plan.hip`, `src/gpu/batch_kernels.hip`, `src/gpu/dense_gpu.hip`, `src/engine/model.cpp`, `tests/test_v513_prefill_checks.h`):**
  - Ranked missing pooled experts by descending `L.counts[e]` in `moe_plan_kernel` only when overflow exceeds `pref_cap` (preserving first-seen order within capacity); raised `batch_gemm_fp8_grouped_b32_kernel<true, true, 8, 8, 64>` to `amdgpu_waves_per_eu(12, 12)` (`vg <= 118`, `0` spills); defaulted `AFF_PREFILL_FUSE_MULTI=1` (`MTW=2`); wired `try_tp_ar_fp8_hc_expand()` into `batch_hc_post_tap()`; added `AFF_ENGRAM_THREADS` worker override.
- **Live Elastic VRAM (`--vram-elastic`, `POST /v1/vram`, `src/gpu/vmem.{h,hip}`, `src/gpu/static_placement.{h,hip}`, `src/server/server.{h,cpp}`, `tests/test_server.cpp`, `tests/test_v513_kernels.hip`):**
  - Added `--vram-elastic` (`AFF_VRAM_ELASTIC=1`) and `--vram-segment-mib` (`512 MiB` default, `>= 64 MiB`, `AFF_VRAM_SEGMENT_MIB`) backing expert slabs with `VirtualSpan::commit_segments()` / `decommit_to()` plus `wait_vram_freed_settled()` (`amdgpu` TTM delayed-destroy settle poll), Pass-2 `shrunk_dev` bounce-back guard, `fallback_cands` non-resident regrow refill, and `enabled_=true` before `publish_all()`.
  - Added `POST /v1/vram` (`{"reserve_mib": <int>=0|null, "device": <int>}`), `AFF_VRAM_WAIT_MS` idle-drain wait (`409 model_busy` when active, `415`/`400` validation), and `vram_elastic` per-device telemetry in `GET /health`.
- **Version & Packaging (`VERSION`, `CMakeLists.txt`, `Dockerfile`, `src/server/server.h`, `deploy/*`):** Bumped release metadata to `5.13.0` / `v5.13.0` with `--prefill-chunk-size 8192` and `test_v513_kernels` integration.

### Verification & Performance (`final_v513 @ 06f6074`)
- **Prefill & Decode vs `v5.12.1` (`bench_pp_tg.py`, `--default-effort 75`, `c8192`):** **`l64k pp1 / pp2` `2,050.0 / 4,430.9 tok/s`** (**`+22.21% / +31.04%`**, `31.2 s / 14.4 s`), **`l16k pp1 / pp2` `1,971.5 / 2,084.2`** (**`+21.09%`** `pp1`), **`code_edit pp1 / pp2` `1,228.5 / 1,366.5`** (**`+34.54%`** `pp1`, `47.11` `tg2`, `87.4%/87.1%` acc), **`l4k pp1 / pp2` `918.2 / 1,179.1`** (**`+9.14%`** `pp1`, `53.21` `tg2`), **`p4k tg2` `19.89`** (**`+10.13%`**), `l64k tg1 / tg2` `51.47 / 53.41`, and 4-prompt DSpark **`step_c` `25.05 tok/s` / `129.23 ms/blk`** (`71.33%` acc, `3.151 tok/blk`).
- **Live Elastic VRAM Round-Trip (`elastic_live_v513.json`):** `POST /v1/vram {"reserve_mib": 12000}` shrank `3,732 -> 1,736` symmetric slots, freeing **`12,511.7 MiB` (GPU0) + `12,264.7 MiB` (GPU1)** (`~24.2 GiB` total), passed arithmetic turns before/after resize (`0` BOS), returned `409 model_busy` mid-stream and `415`/`400` on invalid payloads, and regrew cleanly to **`3,732/3,732`** slots (`KFD` `5 s`, `hip_error_count=0`).
- **Regression Gates:** **`0/30` `BOS`** stress (`c8192`, `starved 3 slab / 0 pool`, `KFD=4.890 s`), `func_pass=true`, `dry_3_of_3=true`, `probe_all_pass=true`, `req00` `4/4 (100%)`, `pcache fp=0x733de762fee543e6`, `NUMA N0=100.0000%`, `kfd_queues=6`, `12/12` dual-ISA CPU `ctest` (`0.51 s`), `0` CPU ISA violations, `36,692` `gfx1201` ELF kernels (`new_spills_or_scratch=0`, `flash2_budget_violations=0`), and **`10/10` GPU test binaries PASS** (`0` `hipError`, `0` KFD PIDs left; `test_v513_kernels` passed all elastic, mover, DSpark no-pool, `vram_loan`, wide multi-GEMM, `moe_plan`, and `batch_hc_post_tap` FP8 AR parity checks).
- Report: [v5.13.0 Prefill Chunk 8192, Expanded vram_loan & Elastic VRAM Report](docs/v5.13.0-prefill-elastic-vram-benchmark.md).

## [5.12.1] — 2026-11-29 — "VRAM-Loan Decode Isolation, Quarantine Ordering & Mover Priority Hotfix (`0/30` `BOS` Stress Test, `58.72` `l16k tg2`, `56.87` `l64k tg2`, `127.40 ms/blk` DSpark)"

Hotfix eliminating live `v5.12.0` spurious `<｜begin▁of▁sentence｜>` (`token 0`) emissions caused by lazy Engram prefill->decode arena aliasing overlapping active `AFF_VRAM_LOAN=1` slots inside `D.b_q`, while fixing loan quarantine ordering and primary mover starvation.

### Fixed (`417da69`)
- **Engram / Compress / Indexer / LM-Head vs `vram_loan` Isolation (`src/gpu/dense_gpu.hip`, `tests/test_v512_kernels.hip`):**
  - Made `DenseGpu::engram_grow()` mode-aware (`e_narrow` boolean): on decode (`tile <= kNarrowTok`), packs `e_in`, `e_out`, and `e_stage` compactly into `[0 .. 2.31 MiB)` inside `D.b_q` below the `64 MiB` guard (`[b_q_loan_lo, b_q_loan_hi)`), preventing prefill's `tile = 1408` layout (`e_stage` at `+146.01..154.52 MiB`) from overwriting active loaned expert slots at Layers 1 & 15.
  - Added prefill reclaim callback invocation before wide `engram_impl()` (`tile > kNarrowTok`), clamped `ensure_comp_scratch()`, `idx_grow()` (`cand_tail_off`), and `batch_head_sample()` (`d0_bq_avail` / `d_bq_avail`) against `[b_q_loan_lo, b_q_loan_hi)`, and added a runtime overlap abort guard (`overlaps_bq_loan()`).
  - Added `check_vram_loan_engram_and_lazy_grow_isolation()` in `tests/test_v512_kernels.hip` covering `engram_reserve(4096)` -> prefill (`1408`) -> decode (`5` / `1`, `mxfp8` / `f32`) -> direct wide Engram transitions.
- **Quarantine Ordering, Reclaim Sync & Mover Starvation (`src/gpu/static_placement.hip`):**
  - Deferred `loan_free_expert_on_promote()` `ls.ev_use` recording via `pending_use_record` until strictly AFTER `engine_retire()`'s `flush()` (`plc_publish_hip` on compute streams), added `DevRestore` device guard in `engine_retire()`, and kept `ls.copying` intact if promoted mid-DMA so `loan_admit_slot()` cannot reuse an in-flight loan slot prematurely.
  - Synced compute streams on `reclaim_vram_loan()` whenever `any_state && cst` (not only `any_pub`), removed eager per-prefill barriers from `loan_tick_admit()`, capped loan admissions at `kMaxAdmitPerTick = 1`, and yielded whenever primary `Copying` moves or `free_slab < shadow_slots_ / 2` are active.

### Verification & Performance (`final_v5121 @ 417da69`)
- **Targeted `BOS=0` Stress Test (`run_bos_stress_v5121.sh`, `AFF_VRAM_LOAN=1`, `--default-effort 75`):** `11,092`-token prefill warmup + **`30`** requests (`384` tok/turn at `temperature=1.0, top_p=0.95, dry_delta=40`, `11,520` decode tokens): **`0/30` `<｜begin▁of▁sentence｜>` hits**, **`0` `hipError`/`fatal:`**, `kfd_queues=6`, `NUMA N0=100.0000%`, `KFD=3.407 s`, `starved 33 slab / 0 pool` over `205,560` ticks (`55,552` promotions / `659.53 GiB` H2D).
- **Full `final_v5121` Suite (`run_verify_v5121.sh` vs `v5.12.0`):** **`l4k tg2` `54.88`** (`+3.55%`), **`l16k tg2` `58.72`** (`+25.18%`; `49.23` cold `tg1`), **`l64k tg2` `56.87`** (`+6.14%`; `54.58` cold `tg1` `+5.10%`), **`l64k pp2` `3,381.3`** (`+0.09%`, `1,677.5` `pp1`), **`code_edit tg2` `47.15`** (`+1.40%`), **`step_c` `25.56 tok/s` / `127.40 ms/blk`** (`-1.62 ms/blk`); **`0` BOS hits**, **`starved 4 slab / 0 pool`** over `76,000` ticks, `12/12` CPU `ctest` (`avx` `0.50 s`, `portable` `0.49 s`), `0` CPU ISA violations, `36,588` ELF kernels (`new_spills_or_scratch=0`, `flash2_budget_violations=0`), **`9/9` GPU binaries PASS**, `func_pass=true` (`test_b_think_ckpt` `885/1,944` `3/3` blk), `DRY 3/3`, `probe_all_pass=true`, `pcache fp=0x733de762fee543e6`, `kfd=3.589 s`.

## [5.12.0] — 2026-11-28 — "Decode Recovery, Prefill +17.7%..+43.6%, Radiance v2.3.0 Ports & Dynamic VRAM Loan (`3,919 + 108` Loan = `4,027` Effective Decode Experts, `3,378.4` Strided `pp2`, `129.02 ms/blk` DSpark)"

Wave 15 recovers `v5.8.0`-era decode speed (root-causing ROCm `#9297` `8`-queue penalty under `AFF_HYBRID_CU_FRAC=0.25` and restoring unmasked `6`-queue `32/32` WGP execution via `AFF_HYBRID_CU_FRAC=1.0`, recovering `+24%` to `+30%` decode throughput and beating `v5.4.0` across every metric while peaking at `56.95 tok/s` `l64k tg2` in paired `c100_g0_l1`), closes the prefill gap using `StillDeadcode/radiance` `v2.3.0` ports + replay-tail folding (`+17.74%..+43.57%` cold `pp1`, `3,378.4 tok/s` strided `pp2`), adds dynamic prefill-tail **`AFF_VRAM_LOAN=1`** (`+108` hot decode expert slots atop `3,919` base experts = **`4,027` effective decode experts**), isolates decode `ext_bydn_`/`ext_ba8_` arenas from loaned slots (`fa9267b`), and preserves unframed thinking-mode prefix-cache splits (`aadd6b4`).

### Added & Changed
- **Wave 1 (`4d8478c`, `3658e33`, `1c2ceb2`, `82735f1`): Host Bottlenecks, Spec-Decode Fixes & Prefill Tail Folding**:
  - Removed quadratic `O(M×N)` scan and integer division hot loops in `ExpertHeat` (`src/engine/expert_heat.{h,cpp}`, `tests/test_expert_heat.cpp`), fixed speculative/suffix regressions (`tests/test_suffix_draft.cpp`), enabled `AFF_EQUAL_UBATCH=1`, `AFF_SKIP_DEAD_REPLAY_CUT=1`, and `AFF_FOLD_REPLAY_TAIL=1` (rebuilding post-slice `attn_qkv`, offsetting folded Engram rows, and packing tails via `DenseGpu::batch_slice_tail()` / `slice_tail_pack_kernel`), and enabled `AFF_COMP_IDX_W8A8=1`, `AFF_IDX_TP_SPLIT=1`, `AFF_PREFILL_FUSE_AR_HC=1`, `AFF_TP_SCRATCH_FP8=1`, `AFF_ENGRAM_TILE_MAX=1408`, and `AFF_IDX_SCORE_NT_BYTES=64 MiB`. Locked `AFF_KV_SKIP_DEAD_NCOMP`, `AFF_IDX_FULL_BQ`, and `AFF_FLASH_SPLIT_V2` opt-in (`=0` unless set).
- **Wave 2 (`8742eef`, `4d56328`): Stream Consolidation, VRAM Slab Packing & 50/50 Split Router**:
  - Dropped dead `I.stream` (`src/gpu/static_placement.hip`) and `a_kv_zero` zeroing stream, packed dense weight slabs (`69` chunks/card), and switched router ownership default to 50/50 split (`AFF_ROUTER_RANK=split` + `route_mirror()`, `src/gpu/dense_gpu.{h,hip}`).
- **Wave 3 (`eaa740b`, `d8c9277`, `6569b2e`, `737da37`, `a5d7497`): `StillDeadcode/radiance` `v2.3.0` Ports & Multi-Arch CPU**:
  - Ported `AFF_FLASH_EXP2=1`, `AFF_FLASH_KLATE=1` (`src/gpu/attn_flash.hip`), `AFF_MHC_MIX_FAST=1`, `AFF_ROUTER_TOPK_V2=1` (`router_topk_v2_kernel`, with `live < k` underflow guard), `AFF_EXPERT_HAD32_DPP=1` (`expert_swiglu_quant_dpp_kernel`, `src/gpu/{batch_kernels,expert_kernel,moe_plan}.hip`, `src/gpu/wmma.h`), `AFF_TP_AR_PARITY=1` (`seq` parity counters), `AFF_HEAD_GREEDY_LOCAL=1` (`batch_head_local_argmax()`), `AFF_HIP_DISABLE_VOPD` CMake option, and baseline-safe C++/Rust multi-arch CPU paths.
- **Wave 4 (`7d5fb2e`, `b6f2891`, `87923aa`, `2915956`, `f997b84`, `693a0ac`, `f112027`): Nosplit Flash, Draft Flash, Dynamic VRAM Loan & Locked Defaults**:
  - Added `AFF_FLASH_LOWM_NOSPLIT=1`, `AFF_DRAFT_FLASH=1`, `hip_memcpy_{h2d,d2h}_pinchunk_async()` piecewise `1 GiB` pinned copies (`src/gpu/hip_common.h`), opt-in `AFF_DSPARK_HIP_GRAPH` (with per-stage warmup + split-K/scratch graph invalidation) & `AFF_PREFILL_STAGER` (`AFF_PREFILL_STAGE_SLOTS=32`), and active **`AFF_VRAM_LOAN=1`** (`+108` decode slots, `328.2 MiB/card`, `6,224 KiB/slot`).
  - Locked `AFF_HYBRID_CU_FRAC=1.0` (`6` KFD queues, unmasked `32/32` WGPs) after `diag_regime` proved `AFF_HYBRID_CU_FRAC=0.25` allocated `8` KFD queues and triggered ROCm `#9297` (`36.71` vs `48.24 tok/s` `l4k tg2`); set `--prefill-chunk-size 4096` auto-scale un-gated and restored default `placement_shadow=32`.
- **Unframed Thinking-Mode Split & Decode Ext-Arena Isolation (`aadd6b4`, `fa9267b`)**:
  - Added `split_thinking_fallback()` (`src/engine/chat_encode.{h,cpp}`, `tools/affinity.cpp`, `tests/test_thinking_budget.cpp`) so Turn-1 completions closing `</think>` before hitting `max_tokens` preserve `reasoning_content` vs `content` separation for Turn-2 prefix-cache continuity (`test_b_think_ckpt`).
  - Reserved the `[u_res, u_res + 4 MiB)` `b_qtm` decode tail, packed post-prefill decode `ext_bydn_`/`ext_ba8_` into narrow `[0, 8 MiB)`/`[0, 4 MiB)` arenas (`barena_narrow_`) while preserving prefill capacities (`bcap_prefill_slot_`/`bcap_prefill_nb_`), excluded ext arenas from startup `vram_loan` ranges, and unconditionally synced `I.mv[dv]` on `reclaim_vram_loan()` (`fa9267b`, covered by `tests/test_v512_kernels.hip`).

### Performance & Verification
- **`final_v512 @ fa9267b` (`--default-effort 60`, `prefill_chunk=4096`)**: **`3,919`** base experts + **`108` VRAM-loan** (`4,027` effective decode), **`p4k pp1` `799.7`** (`+43.57%` vs `v5.11.0`), **`l4k pp1 / tg2` `922.7 / 53.00`** (`+41.65% pp1`, `+2.89% tg2` vs `v5.11.0`; `+9.87% tg2` vs `v5.4.0`), **`l16k pp1 / tg2` `1,623.3 / 46.91`** (`+21.88% pp1`, `50.43 tg2` in paired `c100_g0_l1`), **`l64k pp1 / pp2 / tg2` `1,677.9 / 3,378.4 / 53.58`** (`+17.74% / +27.13% / +5.51%` vs `v5.11.0`; `+19.08% / +30.28% / +14.66%` vs `v5.4.0`; `56.95 tg2` in paired `c100_g0_l1`), **`code_edit pp1 / tg2` `1,018.3 / 46.50`** (`+29.95% pp1`), and 4-prompt **`step_c` `25.68 tok/s` / `129.02 ms/blk`** (`+2.56%`, `-7.12 ms/blk`, `72.91%` acc). GPU0/GPU1 active power: **`151.3 / 162.1 W` avg (`325 / 321 W` max, `97.8% / 97.4%` busy)**.
- **Verification**: `12/12` offline CPU `ctest` (`avx` & `portable`, `0.50 s` / `0.48 s`), `0` CPU ISA violations (`audit_cpu_isa.py`), `36,588` / `36,606` `gfx1201` ELF kernels (`new_spills_or_scratch=0`, `flash2_budget_violations=0`), **`9/9` GPU binaries PASS**, `func_pass=true` (`test_a_stride` `32,768/35,143` `68/68` blk; `test_b_think_ckpt` `879/1,992` `3/3` blk), `dry_3_of_3=true`, `probe_all_pass=true`, `pcache fp=0x733de762fee543e6`, `N0=100.0000%`, `kfd_queues=6`, `hip_error_count=0`, `kfd=3.516 s`.
- Report: [v5.12.0 Decode Recovery, Prefill, Radiance v2.3.0 & VRAM Loan Report](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md).

## [5.11.0] — 2026-11-25 — "gfx1201 Power/Cache/AI-Accelerator Audit, 2 MiB Weight Slab & Symmetric 3,948 Experts, Portable Multi-ISA AVX (`60.78 tok/s` `l16k tg2`, `25.04 tok/s` 4p DSpark)"

Wave 14 investigates why GPU power stays below 210 W TBP (establishing PCIe Gen3 ×16 hybrid MoE streaming latency at 95–97% GPU occupancy while `AFF_DSPARK_PRELOAD=1` spikes GPU0 to `329 W` and drops `l16k tg2` `-33.9%`), introduces a 2 MiB dense weight slab allocator + auto-rank router rebalance (`-290 MiB` GPU0 dense VRAM -> **`3,948` symmetric experts**: `3,938` shared + `10` bonus), adds runtime multi-ISA CPU SIMD dispatch defaulting builds to portable **`AFF_CPU_ARCH=avx`**, tunes `gfx1201` L0/L1/L2/MALL cache paths (`60.78 tok/s` `l16k tg2`, `+9.06%` vs paired `ctrl_v510`; `25.04 tok/s` 4-prompt `step_c`, `+6.15%`), and fixes forced think-close prefix-cache checkpoints across Turn-2 BPE boundaries.

### Added & Changed
- **Wave 1A (`facc47f`): Dual-GPU 2 MiB Dense Weight Slab, KV/SplitK Trim & Auto-Rank Router Rebalance (`+2` Symmetric Experts -> `3,948`)**:
  - `AFF_DENSE_WEIGHT_SLAB=1` (`src/gpu/dense_gpu.{h,hip}`): packs dense weights into shared `2 MiB` best-fit HIP allocations (`dense_vram` `4,252 -> 3,962 MiB` on GPU0) plus `2 MiB` KV/SplitK arena slack trimming (`kv` `346 -> 338 MiB/card`).
  - `AFF_ROUTER_RANK=auto` (`src/gpu/dense_gpu.{h,hip}`, `tests/test_gpu_ports.hip`): automatically balances replicated router weight ownership onto Rank 1 when `AFF_ROUTER_RANK0_ONLY=1` is active, lifting shared GPU-resident experts `3,888 -> 3,938` (`+50` shared, `3,948` total).
- **Wave 1B (`6f7428c`): Runtime Multi-ISA CPU SIMD Dispatch & Portable AVX1 Default**:
  - `src/engine/cpu_dispatch.{h,cpp}`, `CMakeLists.txt`, `Dockerfile`, `docker/Dockerfile*`, `tools/v41/Dockerfile`, `tests/test_cpu_dispatch.cpp`: runtime CPUID/XGETBV dispatch (`AFF_CPU_ISA=scalar|avx1|avx2|avx512|avx512vbmi`) across `Scalar`, `Avx1`, `Avx2` (+FMA/F16C), `Avx512`, and `Avx512Vbmi` paths in `engram.cpp`, `expert_kernel.cpp`, `matvec_bf16.inc`, `matvec_fp8.inc`, `model.cpp`, `blockquant.cpp`, `ops.cpp`, `server.cpp`, and `vit.cpp` (plus baseline-safe Rust accel).
  - Build flag `AFF_CPU_ARCH` defaults to `avx` (SandyBridge+ compatible; `portable` for SSE2 `qemu64`+, `native` for `-march=native`); audited with `0` ISA violations (`audit_cpu_isa.py`).
- **Wave 2 (`2f20816`): `gfx1201` L0/L1/L2/MALL Cache Optimizations**:
  - `AFF_LMHEAD_NT=1`, `prefetch_load_nt` K-tail bounds guard in FP8 GEMMs, `AFF_GEMM_SWIZZLE=8` CTA M-band swizzle for `MTW={1,2}` (`src/gpu/batch_kernels.hip`), `AFF_IDX_SCORE_NT_STORE=1` (`AFF_IDX_SCORE_NT_BYTES=4194304`, `src/gpu/indexer_gpu.hip`), and `AFF_FLASH_LONGCTX_NT=1` (`AFF_FLASH_NT_MIB=32`, `src/gpu/attn_flash.hip`; keeping `__builtin_amdgcn_global_load_tr_b64_v2i32` for V-loads after disassembly showed LLVM `SIInsertWaitcnts` omits `s_wait_loadcnt` before `v_wmma` on raw `global_load_tr_b64` inline asm). Covered by `tests/test_v511_kernels.hip`.
- **Wave 3 (`09827f3`, `e942b66`) & Version Lock (`0be7640`): Opt-In AI Accelerator WMMA & DSpark Preload**:
  - Added opt-in `AFF_DSPARK_PRELOAD` (`AFF_DSPARK_PRELOAD_MAX`, `src/engine/expert_heat.{h,cpp}`, `src/engine/model.{h,cpp}`, `src/gpu/static_placement.{h,hip}`, `tools/affinity.cpp`), `AFF_LMHEAD_WMMA` (`AFF_LMHEAD_WMMA_MIN_T=2`, `lmhead_fp8_g128_wmma_kernel` in `src/gpu/batch_kernels.{h,hip}`), and `AFF_DRAFT_KV_FP8_WMMA` (`src/gpu/dense_gpu.hip`).
  - Locked all three opt-in (`=0`) after 5-arm paired FAST ablation showed `AFF_DSPARK_PRELOAD=1` (`329 W` GPU0 spike, `36.94 tok/s` `l16k tg2`) and `AFF_LMHEAD_WMMA=1` (`45.10 tok/s`) regress against `rc1_default` (`55.89 tok/s`, `127.80 ms/blk`).
- **Forced Think-Close Prefix-Cache Fix (`457d252`)**:
  - Changed `think_close_ids` in `tools/affinity.cpp` (`src/engine/thinking_budget.h`) from `\n</think>\n\n` to `</think>\n\n` (`{128822, 271}`), eliminating Turn-2 punctuation+newline BPE merges (e.g. `.\n`) and aligning forced-close checkpoints to pre-`</think>` `st.pos`. Verified by new `test_forced_close_prefix_cache_bpe_invariance()` in `tests/test_thinking_budget.cpp` and live `test_b_think_ckpt`.

### Performance & Verification
- **Paired Comparison (`final_v511 @ 457d252` vs paired `ctrl_v510 @ e0ac5c3`, `--default-effort 60`)**: **`3,948`** experts (`+2`, `-290 MiB` GPU0 dense), **`60.78 tok/s`** `l16k tg2` (`+9.06%`), **`51.51 tok/s`** `l4k tg2` (`+0.63%`), **`18.16 tok/s`** `p4k tg2` (`+4.67%`), **`25.04 tok/s`** 4-prompt `step_c` (`+6.15%`, `71.31%` acc), `557.0 / 651.4 / 1,331.9` `p4k / l4k / l16k pp1`, **`1,425.1 / 2,657.4 / 50.78`** `l64k` (`pp1/pp2/tg2`), **`783.6 / 48.13`** `code_edit` (`95.1%` acc, `25` blk), GPU0/GPU1 active power **`141.4 / 152.6 W` avg (`187 / 198 W` max, `96.9% / 96.8%` busy)**.
- **Verification**: `12/12` offline CPU `ctest` (`build-v511` `avx` & `build-v511-portable` `portable`), `0` ISA violations (`audit_cpu_isa.py`), QEMU ISA matrix (`SandyBridge`..`Icelake-Server`, plus `qemu64` on `portable`), `32,476` `gfx1201` ELF kernels (`new_spills_or_scratch=0`, `flash2_budget_violations=0`), **`8/8` container GPU unit binaries**, `func_pass=true`, `dry_3_of_3=true`, `probe_all_pass=true`, `pcache fp=0x733de762fee543e6`, `N0=100%`, `0` `hipError`, `kfd=3.527 s`. Live `:8000` cutover (`457d252`, `--default-effort 75`) healthy at `3,948` experts (`[355, 353] MiB` load / `[326, 333] MiB` post-smoke), `'391'` smoke (`2.58 s`), Tdarr `hVklNeA` `nodePaused=False`.
- Report: [v5.11.0 gfx1201 Slab, Cache & Portable AVX Report](docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md).

## [5.10.0] — 2026-11-25 — "/btw KV Verification, Storage Format & Radiance v2.2 Audit, DSpark Placement & +12 Experts (`3,946`, `57.91 tok/s` `l16k tg2`, `133.72 ms/blk`)"

Verifies the ephemeral `/btw` KV cache audit, evaluates all 5 storage tiers against `StillDeadcode/radiance` `v2.2` (`b6b8751c`) and `IQ8R` / `IQR-V4`, reclaims **`+72 MiB/card`** (`prefill arena` `654 -> 592`, `compressor+indexer` `112 -> 102`), expands GPU-resident MoE coverage by **`+12` experts (`3,934 -> 3,946`)**, and speeds up paired FAST-regime decode (`54.80 -> 57.91 tok/s` `l16k tg2`) and DSpark (`141.97 -> 133.72 ms/blk`).

### Added
- **Wave 1 (`058a7cb`): `/btw` KV & Engram Split-Gate Optimizations (`+12` Experts)**:
  - `AFF_ENGRAM_SPLIT_GATE=1` (`src/gpu/engram_gpu.hip`, `tests/test_engram_split_gate.hip`): `engram_gate_partial_tok_kernel` and `engram_gate_apply_tok_kernel` cut **40–45 MiB/tile** Engram P2P traffic.
  - `AFF_DRAFT_PROJ_FIXED_AR=1` (`src/gpu/tp_allreduce.hip`, `src/gpu/dense_gpu.hip`): fixed-shape DSpark projection all-reduce path.
  - `AFF_LAZY_BKV=1`, `AFF_KV_ALIGN_COMMIT=1`, `AFF_KV_SKIP_DEAD_NCOMP=1`, `AFF_ALIAS_BG=1`, `AFF_ALIAS_BDX=1`, `AFF_SKIP_SINGLE_ARENA=1` (`src/gpu/dense_gpu.hip`): lands lazy KV chunks, aligned commits, dead `n_comp` skip, and disjoint `b_g`/`b_dx` aliasing (`prefill arena` `654 -> 592 MiB/card`, **`+12` experts to `3,946`**).
  - `AFF_POOL_MLOCK` (`src/engine/host_pool.cpp:254`): opt-in host-pool `mlock` toggle (locked default OFF `=0` in `e0ac5c3`).
- **Wave 2 (`84e4a3d`): Radiance `v2.2`-Inspired Indexer, KV & Flash Kernels**:
  - `AFF_FUSE_IDX_Q=1` (`idx_rope_qat_quant_kernel`), `AFF_IDX_TOPK_V2=1` (`idx_block_max_b8_kernel` + 11-bit radix top-k), `AFF_IDX_CAND_MULTITOK=1`, `AFF_IDX_FULL_BQ=1` (`src/gpu/indexer_gpu.hip`, `src/gpu/dense_gpu.hip`), reducing `compressor+indexer` (`112 -> 102 MiB/card`).
  - `AFF_KV_COMMIT_COALESCED=1` (`kv_norm_commit_fp8r_coalesced_kernel`) and `AFF_FLASH_SPLIT_V2=1` (`src/gpu/attention_gpu.hip`, `src/gpu/dense_gpu.hip`, `src/gpu/attn_flash.hip`), verified by `tests/test_v510_kernels.hip`.
- **Wave 3 (`479a9ea`): DSpark Placement Control, Pruning & Noise Cache**:
  - `--dspark-vram-experts N` (`tools/affinity.cpp`): opt-in DSpark routed expert VRAM cap (`384/384` default retained after sweep).
  - `AFF_DRAFT_ADAPTIVE_Q1=1`, `AFF_MARKOV_EXACT_PRUNE=1` (`markov_w2_norm_*` + `markov_step_pruned_*`), and `AFF_DRAFT_NOISE_CACHE=1` (`batch_hc_seed_draft_bf16_kernel`) across `src/engine/model.{h,cpp}`, `src/gpu/dense_gpu.{h,hip}`, and `src/gpu/batch_kernels.{h,hip}`.
- **Wave 4 (`ec6c830`): Prefix-Cache Double-Buffered Pipeline & FastDiv**:
  - `AFF_PCACHE_PIPELINE=1` (`src/engine/prefix_cache.cpp`): double-buffered `gather[0..1]` restore with exact `payload_bytes` delta checkpoint reads.
  - `aff::FastDivU32` (`src/gpu/hip_common.h`) in `swiglu_all_kernel` (`src/gpu/batch_kernels.{h,hip}`) and opt-in `AFF_FUSE_WOA_Q8` (`batch_gemm_fp8_grouped_b32_q8_hip`, locked default OFF `=0` in `e0ac5c3`).

### Changed / Fixed / Ablated
- **Multi-GPU `HipDeviceGuard` & `b_g` Fix (`179aef6`, `edd3428`)**: added RAII `HipDeviceGuard` in `ensure_by`, `ensure_b_kv`, and `ensure_btm` plus `b_g` hoisting (`src/gpu/dense_gpu.hip`) with regression check in `tests/test_gpu_ports.hip`.
- **Locked Default Profile (`e0ac5c3`)**: paired FAST ablation (`fast_w123_pipe` vs `fast_rc2_all_on`, plus single-wave bisect `w1..w4`) showed `AFF_POOL_MLOCK` (`140.93 ms/blk`) and `AFF_FUSE_WOA_Q8` (`141.52 ms/blk`) were flat/negative; both default OFF (`=0`) while `AFF_PCACHE_PIPELINE=1` and Waves 1–3 remain ON (`=1`).
- **Radiance `v2.2` (`IQ8R` / `IQR-V4`) & DSpark Offload Decision**: kept `2.875-bpw` `.aff` routed experts + native FP8 E4M3 linear/KV formats (avoiding ~28% residency loss and `fwht128` WMMA replacement) and kept `384/384` all-VRAM DSpark default (`50.42 / 57.91 tok/s` `l4k/l16k tg2` vs `41.37–44.33 / 41.96–45.24 tok/s` when streamed).

### Performance & Verification
- **Paired FAST Matrix (`--default-effort 60`, `fast_w123_pipe` vs `fast_v590_ctrl`)**: **`3,946`** live experts (`+12`), **`57.91 tok/s`** `l16k tg2` (`+5.68%` vs `54.80`), **`50.42 tok/s`** `l4k tg2` (`+2.15%` vs `49.36`), **`133.72 ms/blk`** 4-prompt DSpark (`-8.25 ms/blk`, **`73.98%`** acc vs `71.61%`), `537.4 / 627.4 / 1,313.5` `p4k/l4k/l16k pp1`, `23.57 tok/s` `step_c` (`kfd=3.33 s`).
- **Verification**: `18/18` offline `ctest` (`12.21 s`), **`7/7` container GPU unit binaries**, `31,392` `gfx1201` ELF kernels (`new_spills_or_scratch=0`, `flash2_budget_violations=0`, `30` `buffer_load_b96`), `func_pass=true`, `dry_3_of_3=true`, `probe_all_pass=true`, `pcache fp=0x733de762fee543e6`, `N0=100%`, `0` `hipError`. Live `:8000` cutover (`--default-effort 75`) healthy at `3,946` experts (`[357, 354] MiB` load / `[341, 330] MiB` post-smoke), `391` smoke (`3.17 s`), Tdarr `GhpNI7D` `nodePaused=False`.
- Report: [v5.10.0 KV Storage, Radiance v2.2 & DSpark Evaluation Report](docs/v5.10.0-kv-radiance22-dspark-benchmark.md).

## [5.9.0] — 2026-11-25 — "gfx1201 Transfer/VRAM Optimization & `code_edit` Recovery (+121 experts to 3,934, 46.43 tok/s `code_edit`, 23.16 tok/s 4p DSpark)"

Wave 12 release (`e41f0c5`). Audits all PCIe Gen3 ×16, peer, GDDR6, and L0/L1/L2/MALL/LDS transfer paths (`model-moonmath-1017.aff` entropy `7.996 bits/byte`, `0.41%` zeros -> zero-copy UVA stays undefeated over wire compression while VRAM reclamation drives PCIe traffic down), reclaims `~518–520 MiB/card` to add **`+121` live GPU-resident MoE experts (`3,813 -> 3,934`: `3,864` shared + `70` Card-1 bonus `425.5 MiB`)** at `[355, 356]` MiB free VRAM (`prefill arena` `908/910 -> 654/654 MiB`, `compressor+indexer` `218 -> 112 MiB`, `dense` `4,398/4,238 -> 4,254/4,094 MiB`, `draft dense` `362/356 -> 324/318 MiB`), reverses the `v5.8.0` `code_edit` regression (**`46.43 tok/s` `tg2`**, `+3.06%` vs `v5.8.0` `45.05`, `+1.95%` vs `v5.7.0` `45.54`, **`95.1%` acc / `10.24 tok/blk` / `25` blk**), lifts **`step_c` to `23.16 tok/s` (`+3.30%`)**, and sets a new strided **`l64k pp2` record at `2,716.2 tok/s` (`+2.11%`)**. Preserves `-ffp-contract=off` (`33/33`), `29,585` audited ELF kernels (`0` new scratch/VGPR spills, `0` flash2 budget violations), and `pcache` fingerprint `0x733de762fee543e6`.

### Added & Changed
- **`code_edit` `SuffixGate` v2 & Async Suffix Pool Acquire (`f0ef744`, `f5c0c8f` in `src/engine/suffix_draft.h`, `src/rust_accel/lib.rs`, `tools/affinity.cpp`, `tests/test_suffix_draft.cpp`)**:
  - Added post-divergence `last_rejected` anchor guard, `proven_verbatim_relock` streak recovery, async `launch_suffix_acquire` overlapping prefill, and `-20 ms` DSpark bypass credit (`AFF_SUFFIX_GATE_V2=1`), while Wave 5b ablation capped default `sfx_burst_max` at `sfx_max` (`12`, opt-in override via `AFF_DRAFT_SUFFIX_BURST_MAX`) to avoid `q=16` PCIe MoE fan-out. `code_edit` jumps from `32 blk / 93.7% / 45.05` (`v5.8.0`) to **`25 blk / 95.1% / 10.24 tok/blk / 46.43 tok/s`**.
- **VRAM Reclamation, `VirtualSpan` Indexer & TP=2 Weight Sharding (`304fd58`, `4219d19`, `f5c0c8f` in `src/gpu/{dense_gpu.{h,hip},static_placement.{h,hip},tp_allreduce.hip,batch_kernels.hip,moe_plan.hip,indexer_gpu.hip}`)**:
  - Shipped `AFF_HC_INPLACE=1` (in-place HC expansion), `AFF_DENSE_ARENA_ALIAS_V2=1`, `AFF_SKIP_SINGLE_ARENA=1`, `AFF_MOE_CROSS_ALIAS=1` (with `4219d19` `b_qr_cap_` fix + `f5c0c8f` `d==0u` `tm_direct` guard), `AFF_MOE_PLAN_FAST=1`, `AFF_IDX_COMPACT_ALLOC=1`, `AFF_IDX_VMEM=1` (`VirtualSpan` lazy indexer E4M3 commits), `AFF_ENGRAM_TP_SHARD=1` (with `f5c0c8f` unconditional final-tile `ev_eng_done` + post-loop peer waits), and `AFF_MTP_PROJ_TP_SHARD=1` (`Col`-sharded `mtp_main_proj`), growing live experts by **`+121` (`3,934`)**.
- **Wave 3 & Wave 4 Kernel Optimizations & Fusions (`f5a133e`, `e3b1c44` in `src/gpu/{attn_flash.hip,batch_kernels.hip,dense_gpu.hip,engram_gpu.hip,expert_kernel.hip,hip_common.h,indexer_gpu.hip,tp_allreduce.hip}`)**:
  - Enabled persistent WGP Markov (`AFF_MARKOV_PERSIST=1`), 4-wave flash Q resolve (`AFF_FLASH_4WAVE_RESOLVE=1`), fused prefill KV norm+commit (`AFF_FUSE_BATCH_KV_NORM_PREFILL=1`), prefill HC+Q8 fusion (`AFF_PREFILL_FUSE_HC_Q8=1`), prefill TP-AR+HC fusion (`AFF_PREFILL_FUSE_AR_HC=1`), 21-VGPR `engram_gate_tok_v2_kernel`, and 4-barrier `hist_scan` + double-buffered `compact_*`.
- **Empirical Opt-In OFF After 4-Arm Ablation (`f5c0c8f` in `src/gpu/{hip_common.h,batch_kernels.hip,expert_kernel.hip,tp_allreduce.hip}`)**:
  - Locked `AFF_GFX12_CACHE_HINTS=0`, `AFF_FP8_GEMM_V2=0`, `AFF_EXPERT_DECODE_V2=0`, and `AFF_TP_AR_FIXED_TOK=0` default OFF (opt-in `=1`) after Wave 5b 4-arm ablation showed those four flags broke warmup `req00` (`0/9`) and slowed `pp`/`tg` by `-6.2%..-10.5%`. Disabling only those four restored `req00` (`2/2 ×4`) and unlocked all Wave 1/2/4 gains.

### Performance & Verification
- **Clean Cold-Start NUMA-Local Suite (`v5.9.0-rc3` `f5c0c8f`, `--default-effort 60`, `N0=100%`)**:
  - **`code_edit`** (`6,819`, `NGEN=256`): **`46.43 tok/s`** warm `tg2` (**`+3.06%`** vs `v5.8.0` `45.05`, **`+1.95%`** vs `v5.7.0` `45.54`), **`31.59`** `tg1` (**`+3.20%`**), `756.3 / 705.5` `pp1/pp2` (`95.1%` acc, `10.24 tok/blk`, `25` blk).
  - **`step_c`** 4-prompt DSpark (`temp=0.0`): **`23.16 tok/s`** mean (**`+3.30%`** vs `v5.8.0` `22.42`, `3.17 tok/blk`, `141.21 ms/blk`).
  - **`l64k`** (`63,863`, `NGEN=192`): **`1,450.2 tok/s`** `pp1` (`+0.69%`), **`2,716.2 tok/s`** strided `pp2` (**`+2.11%`**, new record), `49.13` `tg1`, `54.41` `tg2`.
  - **`l4k` / `l16k` / `p4k`**: `l4k` **`634.0 / 633.4`** `pp1/pp2` (`+1.81% / +4.23%`), `51.56` `tg2` (`110.9 ms/blk`); `l16k` **`1,348.8 / 1,222.5`** `pp1/pp2`, **`46.96`** `tg1` (`+9.18%`), `52.29` `tg2`; `p4k` **`545.2 / 450.1`** `pp1/pp2`, **`18.17 / 17.81`** `tg1/tg2` (`+5.63%` `tg2`).
- **Audits & Live Cutover (`e41f0c5`)**: `ldd` (`0` missing), **`33/33` `-ffp-contract=off`**, **`11/11` CPU `ctest` (`0.48 s`, `test_suffix_draft 17/17`)**, **`29,585` ELF kernels (`0` new scratch/VGPR spill, `0` flash2 budget violations)**, **`5/5` default + `3/3` OFF (`=0`) GPU suites PASS**, `DRY 3/3`, `test_a_stride` (`33,792/35,143`), `test_b_think_ckpt` (`ckpt_pos=1007`), `probe_bug567` `all_pass=true`, `N0=47,804,160 (100.0%)`, **`resident_experts=3,934`**, `pcache fp=0x733de762fee543e6`, `kfd_release_s=3.548 s`, live `:8000` (`free=[355, 356]` load / `[339, 332]` post-smoke, smoke `'391'`, `0` errors), Tdarr `GhpNI7D` `nodePaused=False`.

## [5.8.0] — 2026-11-24 — "gfx1201 Rust/HIP/AVX2 & VRAM Arena Optimization (+95 experts to 3,813, 56.25 tok/s @64K)"

Wave 11 release (`ecfb36d`). Combines GPU VRAM arena and gather-only indexer compaction, AMDGCN pure-LDS/DPP16 primitives, Rust static-library acceleration (`libaff_rust_accel.a`), Skylake-SP AVX2/C++20 host optimizations, and empirical `gfx1201` L2/MALL cache-policy tuning (`b071d49`..`ecfb36d`), growing live GPU-resident MoE slots by **`+95` (`3,718 -> 3,813`: `3,723` shared + `90` Card-1 bonus `547.1 MiB`)** at `[356, 357]` MiB free VRAM (`prefill arena` `1,100 -> 908 MiB`, `compressor+indexer` `442 -> 218 MiB`) while pushing decode to new records across all contexts: **`56.25 tok/s` `l64k tg2` (`+12.12%`)**, **`54.94 tok/s` `l4k tg2` (`+8.64%`)**, **`52.77 tok/s` `l16k tg2` (`+19.09%`)**, and **`22.42 tok/s` / `138.70 ms/blk` `step_c` (`+8.31%`)**. Preserves `-ffp-contract=off` (`33/33`), `0` scratch / `0` VGPR spill across `4,021` audited ELF kernels (`1,009` in `affinity`), and `pcache` fingerprint `0x733de762fee543e6`.

### Added & Changed
- **GPU VRAM Arena & Gather-Only Indexer Compaction (`AFF_BATCH_ARENA_ALIAS=1`, `AFF_DENSE_ARENA_ALIAS=1`, `AFF_ROUTE_WT_ALIAS=1`, `AFF_SKIP_BOUNCE_PIN=1`, `AFF_IDX_CAND_GATHER=1` in `src/gpu/dense_gpu.{h,hip}`, `indexer_gpu.{h,hip}`, `static_placement.hip`)**:
  - Aliased non-overlapping dense/batch workspace tensors and replaced the dense `n_keys`-wide indexer score buffer with wave-compacted top-K candidate gathering (`test_v41_indexer` Test 4: `7/7` bit-exact parity), reclaiming `192 MiB/card` in `prefill arena` (`908 / 910 MiB`) and `224 MiB/card` in `compressor + indexer` (`218 / 218 MiB`) -> **`+95` resident experts (`3,813`)**.
- **AMDGCN Inline ASM & `gfx1201` HIP Kernels (`src/gpu/hip_common.h`, `sampler_gpu.hip`, `tp_allreduce.hip`, `moe_plan.hip`, `batch_kernels.hip`, `attention_gpu.hip`, `dense_gpu.hip`, `indexer_gpu.hip`, `model.cpp`)**:
  - Added pure-LDS barrier (`lds_barrier()` via `s_waitcnt lgkmcnt(0); s_barrier`), Wave32 `dpp_xor_lane` / `wave_reduce_{add,max}_dpp`, fast radix sampler (`AFF_SAMPLER_FAST=1`, `kCandCap=2048`), fast token-major head / quant / inline BF16 split-K / narrow MoE plan / DPP16 TP HC (`AFF_HEAD_TM_FAST=1`, `AFF_QUANT_FAST=1`, `AFF_BF16_SPLIT_INLINE=1`, `AFF_MOE_PLAN_NARROW=1`, `AFF_TP_HC_DPP=1`, `AFF_TP_SCRATCH_FP8=1`), narrow-tok `kv_norm_commit_batch` fusion (`AFF_FUSE_BATCH_KV_NORM=1` gated to `b_nb_ <= kNarrowTok` with bit-exact 64-stripe `1e-4f` normalization), multi-token/narrow decode indexer (`AFF_IDX_DEC_MULTITOK=1`, `AFF_IDX_NARROW=1`), `AFF_MOE_BUCKET_CAPS=1`, `AFF_HYBRID_TILE128=1`, and `AFF_BEGIN_BF16=1`.
- **Rust Staticlib `libaff_rust_accel.a` (`src/rust_accel/lib.rs`, `CMakeLists.txt`, `Dockerfile`, `AFF_RUST_SAM=1`)**:
  - Added compiled Rust 2021 O(n) Suffix Automaton (`aff_sam_*` FFI, `SmallEdgeHash` with inline capacity `4` + open addressing, top-2 heavy-hitter `NodeStats`) backing `SuffixDraftIndex` (`src/engine/suffix_draft.h`) and DRY n-gram scanning (`src/engine/thinking_budget.h`).
- **Host C++20 & AVX2 Optimizations (`src/engine/{tokenizer.cpp,chat_encode.cpp,engram.cpp,prefix_cache.cpp,threadpool.cpp}`, `src/server/server.cpp`)**:
  - Added `AFF_FAST_BPE=1` cached BPE merge + pretokenization spans, 256-bit AVX2 `EngramTables::gather_mxfp8` + async decode overlap (`AFF_ENGRAM_ASYNC_DEC=1`), parallel prefix-cache block restore (`AFF_PCACHE_PAR_RESTORE=1`), worker NUMA0 pinning (`AFF_PIN_NUMA0=1`), and fast SSE `json_escape`.
- **Empirical `gfx1201` Cache & Placement Defaults (`003603a`, `ecfb36d`)**:
  - Locked `AFF_DENSE_NT_LOAD=0` default OFF (preventing `TH_LOAD_NT` from bypassing `gfx1201`'s 64 MiB MALL + 8 MiB L2 on reused dense/GEMV/KV-Q-O/MTP weights while retaining streaming expert `ld_nt`), `AFF_BONUS_D2D=0` default OFF (keeping Card-1's `90` bonus shards statically pinned on TP2 instead of queuing GDDR6 D2D copies on demotion), `AFF_MOE_SCATTER_COAL=0` default OFF, `AFF_MOVER_EV_WAIT=0` default OFF, restored `placement_shadow=32` (`0` starved slab/pool slots), and restored `expert_gemm_wmma_kernel <*,*,5,1>` VGPRs (`[57, 123, 194, 223]`) and `batch_rms_norm_rope_kernel` `__syncthreads()`.

### Performance & Verification
- **Clean Cold-Start NUMA-Local Suite (`v5.8.0` `ecfb36d`, `--default-effort 60`, `N0=100%`)**:
  - `l64k` (`63,863`, `NGEN=192`): **`56.25 tok/s`** warm `tg2` (**`+12.12%`** vs `v5.7.0` `50.17`), **`49.65`** `tg1` (**`+3.03%`**), **`1,440.2`** `pp1` (`44.3 s`, `+1.98%`), **`2,660.0`** `pp2` (`24.0 s`, `+2.53%`).
  - `l4k` (`4,031`, `NGEN=192`): **`54.94 tok/s`** warm `tg2` (**`+8.64%`** vs `v5.7.0` `50.57`), `28.81` `tg1` (`+5.18%`), `622.7 / 607.7` `pp1/pp2` (`+2.07% / +2.69%`).
  - `l16k` (`16,104`, `NGEN=192`): **`52.77 tok/s`** warm `tg2` (**`+19.09%`** vs `v5.7.0` `44.31`), **`1,338.3 / 1,217.6`** `pp1/pp2` (`+2.77% / +3.09%`), `43.01` `tg1`.
  - `p4k` (`3,810`, `NGEN=16`): **`542.7 / 448.1`** `pp1/pp2` (`+2.73% / +1.75%`), **`17.80`** `tg1` (`+37.77%`), `16.86` `tg2`; `code_edit`: `758.0 / 30.61 / 702.1 / 45.05`.
  - `step_c` 4-prompt DSpark (`temp=0.0`): **`22.42 tok/s` / `138.70 ms/blk`** (**`+8.31%`** vs `v5.7.0` `20.70` / `148.78 ms/blk`; `74.46%` acc, `3.021 tok/blk`).
- **Audits & Live Cutover**: `ldd` (`0` missing), **`33/33` `-ffp-contract=off`**, **`11/11` CPU `ctest`** (`0.50 s`), **`4,021` audited ELF kernels** (`1,009` in `affinity`, `0` scratch / `0` VGPR spill, `flash_kernel<2>` `230` VGPRs `occ=6`), **`5/5` default + `3/3` OFF (`=0`) + `2/2` opt-in (`=1`) GPU suites PASS**, `N0=47,804,160 (100.0%)`, **`resident_experts=3,813`**, `DRY 3/3`, `test_a_stride` (`33,792/35,143`), `test_b_think_ckpt` (`ckpt_pos=1130`), `probe_bug567` `all_pass=true`, `pcache fp=0x733de762fee543e6`, `0` `hipError`, `kfd_release_s=3.386 s`, live `:8000` smoke `'391'`, Tdarr `GhpNI7D` `nodePaused=False`.

## [5.7.0] — 2026-11-22 — "Wave 2 DSpark, FP8 & PCIe optimizations (+19 experts to 3,718)"

Wave 10B / Wave 2 release (`b223f20`). Optimizes DSpark Markov sampling/communication, widened batched FP8 LM-head dispatch, sparse PCIe activation telemetry, fused MoE gate+up launches, narrow RMSNorm quantization reuse, and direct E4M3 query staging into Flash Attention (`W2-1..W2-9`), growing live GPU-resident MoE slots by **`+19` (`3,699 -> 3,718`)** at `[355, 352]` MiB free VRAM (`362 / 356 MiB` draft dense weights vs `474 / 468 MiB` in `v5.6.2`) while setting new peaks on **`code_edit` (`45.54 tok/s`, `+6.18%` vs paired `v5.6.2`)** and **`l4k` (`50.57 tok/s` clean / `53.79 tok/s` in Phase 2B)** and improving `l64k` prefill/decode (`1,412.3` `pp1` / `2,594.3` `pp2` / `50.17` `tg2`). Preserves `-ffp-contract=off` (`33/33`), `0` scratch / `0` VGPR spill (`706` `gfx1201` kernels), and `pcache` fingerprint `0x733de762fee543e6`.

### Added & Changed
- **DSpark Markov FP8 Row-Split, UVA `w1` & P2P Spin-Reduce (`W2-1`, `W2-2`, `W2-3` in `src/gpu/batch_kernels.hip`, `src/gpu/dense_gpu.{h,hip}`)**:
  - Added row-split group-128 FP8 E4M3 quantization and `markov_step_fp8_g128_hip` for `mtp_markov_w2` (`AFF_MARKOV_W2_FP8=1` default, `16.0 MiB/shard` vs `31.6 MiB/shard` BF16), UVA host-RAM mapping for replicated `mtp_markov_w1` (`AFF_MARKOV_W1_UVA=1` default, `63.1 MiB` host, `0 MiB VRAM/card`), and fine-grained 2-GPU P2P spin reduction via `markov_combine_p2p_kernel` (`AFF_MARKOV_P2P_SPIN=1` default, `test_gpu_ports` Test 30).
- **Batched FP8 LM Head `T=9..16` & Direct BF16 Sample Input (`W2-4`, `W2-6` in `src/gpu/batch_kernels.{h,hip}`, `src/gpu/dense_gpu.hip`, `src/gpu/expert_kernel.{h,hip}`)**:
  - Expanded `matvec_fp8_g128_multix_hip` instantiations (`AFF_FP8_G128_MX(1..16)`) with `AFF_LMHEAD_FP8_MAX_T=16` default (up from `8`) and added direct BF16 `y_bf16` output (`AFF_HEAD_SAMPLE_BF16=1` default) to eliminate F32->BF16 conversion traffic before `head_sample`.
- **Opt-In BF16 Wire All-Reduce After Empirical Ablation (`W2-5` in `src/gpu/tp_allreduce.hip`)**:
  - Compiled `Bf16Wire` template variants (`uint2` BF16 wire transport) for `tp_ar_batch_hc_expand_kernel` (`test_gpu_ports` Test 29), but locked `AFF_AR_HC_BF16=0` opt-in after Phase 2/2B ablation proved target-layer pre-sum BF16 rounding degraded warmup speculation (`req00 0/3`, `0.46 s`) and `step_c` (`168.52 ms/blk`). Disabling `AFF_AR_HC_BF16=0` restored `req00 2/2` (`0.25–0.27 s`) and accelerated `step_c` to `144.09 ms/blk` (`22.13 tok/s`).
- **Sparse `ActRing` + Device Ring Head (`W2-7` in `src/gpu/moe_plan.{h,hip}`, `src/gpu/static_placement.{h,hip}`)**:
  - Placed `ActRing::head` in device memory (`act_dev_head_`) and switched `moe_plan_kernel` / `StaticPlacement::act_drain()` to wave-ballot sparse `(exp, cnt)` `ActEntry` records (`mode=1`, `AFF_ACT_RING_V2=1` default, `test_gpu_ports` Test 31).
- **Fused MoE Gate+Up Launch & Narrow RMSNorm (`W2-8` in `src/gpu/expert_kernel.{h,hip}`, `src/gpu/static_placement.hip`, `src/gpu/batch_kernels.hip`, `src/gpu/dense_gpu.hip`)**:
  - Added `grid.z` dual-tile dispatch (`tiles2`) to `expert_gemm_wmma_kernel` (`AFF_MOE_FUSE_GU_LAUNCH=1` default) to launch gate+up MoE GEMMs together, and routed narrow non-quantized RMSNorm calls through `batch_rms_norm_q8_kernel` (`AFF_NARROW_RMS_NORM=1` default).
- **Direct E4M3 `Q` Staging into Flash Attention (`W2-9` in `src/gpu/attn_flash.{h,hip}`, `src/gpu/batch_kernels.hip`, `src/gpu/dense_gpu.hip`, `src/engine/model.{h,cpp}`)**:
  - Added `batch_head_rope_q8_tr_hip` and E4M3 `Q` + `q_scales` LDS staging (`uint4` copies) into `flash_kernel` (`AFF_FLASH_Q_E4M3=1` default for target `allow_q_e4m3=true`), trimming `flash_kernel<2>` register usage from `235` to `230` VGPRs at `occ=6`.
- **Tests & Version Metadata (`tests/test_gpu_ports.hip`, `tests/test_wave2_kernels.hip`, `deploy/`)**:
  - Added `test_gpu_ports` Tests 29–31 (`W2-5`, `W2-3`, `W2-7`) and `test_wave2_kernels` Tests 15–18 (`W2-1`, `W2-4`, `W2-9`, `W2-8`), and bumped `VERSION`, `CMakeLists.txt`, `Dockerfile`, and `deploy/` image tag to `5.7.0`.

### Performance & Verification
- **Clean Cold-Start NUMA-Local Suite (`v5.7.0` `b223f20`, `--default-effort 60`, `N0=100%`)**:
  - `code_edit.txt` (`6,819`, `NGEN=256`): **`45.54 tok/s`** warm `tg2` (**`+6.18%`** vs paired `arm2_v562` `42.89`, **`+4.09%`** vs clean `v5.6.2` `43.75`), `30.96` `tg1` (`+4.42%`), `765.4` `pp1` (`+4.66%`), `693.7` `pp2` (`+5.86%`).
  - `l4k.txt` (`4,031`, `NGEN=192`): **`50.57 tok/s`** warm `tg2` (`+3.54%` vs paired `arm2_v562` `48.84`; `53.79 tok/s` / `+10.14%` in Phase 2B `arm3a_ar_bf16_0`), `610.1` `pp1`, `591.8` `pp2` (`+3.61%`).
  - `l64k.txt` (`63,863`, `NGEN=192`): **`1,412.3 tok/s`** cold `pp1` (`+2.42%`), **`2,594.3 tok/s`** strided `pp2` (`+2.57%`), **`50.17 tok/s`** `tg2` (`+2.14%` vs paired `arm2_v562`); `l16k`: **`1,302.2`** `pp1`, **`46.73`** `tg1` (`+5.51%`); `p4k`: **`440.4`** `pp2` (`+5.28%`), `21.82` `tg2`.
  - `step_c` 4-prompt DSpark: `20.70 tok/s` / **`148.78 ms/blk`** clean (`71.61%` acc, `2.985 tok/blk`) and **`22.13 tok/s` / `144.09 ms/blk`** in Phase 2B `arm3a_ar_bf16_0` (`+2.36%` vs `arm2_v562` `21.62` / `149.22 ms/blk`).
- **Audits & Tests**: `ldd` (`0` missing), **`33/33` `-ffp-contract=off`**, **`12/12` offline CPU `ctest`** (`0.44 s`), AMDGPU ELF audit across `affinity` (`706` kernels) / `test_gpu_ports` (`705`) / `test_wave2_kernels` (`701`) with **`0` scratch / `0` VGPR spill / `0` dynamic stack**, **`5/5` GPU suites** (Tests 29–31 & 15–18) + `2/2` RC1 toggle-OFF fallback, `N0=47,804,160 (100.0%)`, `resident_experts=3,718`, `DRY 3/3`, `test_a_stride` (`33,792/35,144`), `test_b_think_ckpt` (`2,500/2,618`), `probe_bug567` `all_pass=true`, `pcache fp=0x733de762fee543e6`, `0` `hipError`, `kfd_release_s=3.565 s`, live `:8000` smoke `'391'`.

## [5.6.2] — 2026-11-22 — "DSpark bug fixes, shared FP8 LM head (+55 experts to 3,699) & Wave 10A quick wins"

Wave 10A maintenance and performance release (`1676e05`). Fixes multi-`n_expert` router bias overwrite (`BUG-1`), draft router `mmap` over-read and per-call banding (`BUG-2`), `~DenseGpu()` interior-pointer / pinned-memory cleanup, dynamic per-block repeat penalty (`BUG-5`), think-scoped DRY prompt protection (`BUG-6`), and short-scale mantra/novelty `ThinkingBudget` breakers (`BUG-7`), while shipping five Wave 10A quick wins (`C4` shared FP8 LM head, `C1` Rank-0 router, `A1` fixed narrow `ar_blk=32`, `B4` `e4m3_decode_pk` + `AFF_DRAFT_ATTN_NHB=2`, `D1` `AFF_ADAPTIVE_COST_RESCALE=1`) that grow live GPU-resident experts by **`+55` (`3,644 -> 3,699`)** and push `l4k`/`l64k` warm decode to **`50.04 / 51.52 tok/s`**. Preserves `-ffp-contract=off` (`33/33`), `0` scratch / `0` VGPR spill (`673` `gfx1201` kernels), and `pcache` fingerprint `0x733de762fee543e6`.

### Added & Changed
- **Router & Teardown Fixes (`BUG-1`, `BUG-2`, `~DenseGpu()` in `src/engine/model.cpp`, `src/gpu/dense_gpu.h`, `src/gpu/dense_gpu.hip`)**:
  - `router_scratch()` now sizes `D.b_rbias` with uniform `r_bias_stride = std::max(r_max_expert_, n_expert)` and `batch_router_topk()` checks `n_expert <= D.r_bias_stride`, stopping draft stages (`n_expert=128`) from overwriting target layers 13/14 biases (`n_expert=384`).
  - `bind_layer_common()` uses `ffn_gate_inp` row count (`ne`) instead of `cfg.n_expert` (fixing `2.50 MiB` draft `mmap` over-read), and `reg_router`/`router`/`batch_router` compute `router_band()` per call with dynamically grown `D.d_rlog` (`d_rlog_cap`).
  - `~DenseGpu()` and `idx_grow()` avoid freeing interior aliases (`b_rwt`/`b_rn` in `b_rsel`, `h_rwt`/`h_rn` in `h_rsel`), add `b_conf`/`b_hcp` frees, and use `hipHostFree` on `hi_w`/`hi_nc`/`hi_ncb`.
- **Repetition, DRY & Mantra Loop Guards (`BUG-5`, `BUG-6`, `BUG-7` in `src/engine/thinking_budget.h`, `tools/affinity.cpp`)**:
  - Added per-block `refresh_penalty_ids()` (`AFF_REPEAT_PENALTY_DYNAMIC=1`) exempting `eos`, `think_marker_ids`, and DSML `dry_exempt_ids`.
  - Restricted DRY's `2x` prompt-verbatim threshold to post-`</think>` (`!in_think`).
  - Added `short_low_novelty` bigram diversity breaking (`AFF_THINK_SHORT_NOVELTY_WINDOW=128`, `MIN_TOKENS=160`, `MIN=0.20`), tuned `AFF_THINK_SHORT_LOOP_SPAN=16`, `REPEATS=3`, `WINDOW=1024`, `AFF_THINK_NOVELTY_WINDOW=512`, `MIN_TOKENS=1024`, `MIN=0.28`, and set `AFF_THINK_FREEZE_DISTINCT=56`.
- **Shared FP8 LM Head (`C4`) & Wave 10A Quick Wins (`C1`, `A1`, `B4`, `D1`)**:
  - Removed `-e AFF_DRAFT_HEAD_INT4=1` from `deploy/{deepseek-v41-affinity.service,run.sh}` so DSpark `draft_head` shares `AFF_LMHEAD_FP8=1` (`320.6 MiB/shard`), and enabled `AFF_ROUTER_RANK0_ONLY=1` (`C1`, removing Rank-1 `D.router` and unused `D.rbias` allocations) -> **`3,699` live resident experts (`+55` vs `v5.6.1`)** at `[354, 354]` MiB free VRAM.
  - Enabled `AFF_AR_FIXED_BLK=32` (`A1` in `src/gpu/tp_allreduce.hip`) for narrow `RegForm` batches (`nb <= 16 && live <= 16`) to avoid `tp_sync_on_grid_change` host stream syncs across DSpark↔Verify width changes.
  - Switched `attend_body<DT==4>` (`src/gpu/attention_gpu.hip`) to `2x e4m3_decode_pk` (`aff_f32x2`) and defaulted `AFF_DRAFT_ATTN_NHB=2` (`B4`) for `flat_n != 0 && n <= 8 && n_head >= 16`.
  - Enabled `AFF_ADAPTIVE_COST_RESCALE=1` (`D1` in `tools/affinity.cpp`) to proportionally rescale adjacent `cost_ema` buckets.
  - Empirically withheld `PCIe #5` (`D.ncomp` skip / `D.inc` ring) and `StageRing::fit` 4x shrink hysteresis after server benchmarking showed `-2%..-4.6%` prefill & decode regressions under `GPU_MAX_HW_QUEUES=1`.
  - Bumped `VERSION`, `CMakeLists.txt`, `Dockerfile`, and `deploy/` image tag to `5.6.2`.

### Performance & Verification
- **Clean Cold-Start NUMA-Local Suite (`v5.6.2` `1676e05`, `--default-effort 60`, `N0=100%`)**:
  - `l64k` (`63,863`): **`51.52 tok/s`** warm `tg2` (**`+10.1%`** vs `v5.6.1` `46.81`), `47.79` cold `tg1`, `1,405.8` `pp1` (`45.4 s`), `2,585.5` `pp2` (`24.7 s`).
  - `l4k` (`4,031`): **`50.04 tok/s`** `tg2` (**`+7.7%`** vs `v5.6.1` `46.48`), `28.52` `tg1`, `634.2` `pp1`; `l16k` (`16,104`): **`49.75 tok/s`** `tg2` (`+7.0%` vs `v5.6.1` `46.48`), `45.16` `tg1`, `1,298.5` `pp1`.
  - `p4k` (`NGEN=16`): **`21.24 tok/s`** `tg2` (**`+16.5%`** vs `v5.6.1` `18.23`); `code_edit` (`NGEN=256`): **`43.75 tok/s`** `tg2` (`8.00 tok/blk`); `step_c` 4-prompt DSpark: `19.90 tok/s` clean (`23.48 tok/s` / `75.13%` acc / `3.200 tok/blk` in `arm5a_nhb2` ablation).
- **Audits & Tests**: **`11/11` CPU `ctest`** (incl. `thinking_budget` Scenario 7), **`5/5` GPU binaries** (incl. `test_gpu_ports` Tests 26–28), **`33/33` `-ffp-contract=off`**, **`673` `affinity` / `672` `test_gpu_ports` kernels (`0` scratch / `0` VGPR spill)**, **`9/9` fast `DT==4` `mqa_attend*` ISA `>=2x v_cvt_pk_f32_fp8`**, `N0=47,804,160 (100.0%)`, `resident_experts=3,699`, `DRY 3/3`, `test_a_stride` (`33,792/35,144`), `test_b_think_ckpt` (`1,480/1,596`), `probe_bug567` `all_pass=true`, cross-version `pcache` (`3,584/4,030`, `0x733de762fee543e6`, `0` warnings), `0` `hipError`, `kfd_release_s=3.387 s`.

## [5.6.1] — 2026-11-22 — "Dynamic DSpark-aware SuffixGate: pure-DSpark reasoning speed + 8 tok/blk code edits"

Wave 9.1 follow-up release (`3f29dbf`, `cfcbb18`). Fixes false-positive 4-token prose preemption in `SuffixDraftIndex` (`R6`) via a live utility-, anchor-length-, and acceptance-aware `SuffixGate` (`AFF_DRAFT_SUFFIX_DYNAMIC=1`, `AFF_DRAFT_SUFFIX_GAIN=1.05`) without touching GPU kernels (`673` kernels, `0` scratch, `0` VGPR spill) or `pcache` fingerprint `0x733de762fee543e6`.

### Added & Changed
- **Dynamic DSpark-Aware `SuffixGate` (`3f29dbf`, `cfcbb18` in `src/engine/suffix_draft.h`, `tools/affinity.cpp`)**:
  - Added `AFF_DRAFT_SUFFIX_DYNAMIC=1` (default ON; `"0"` restores static `R6` gating) and `AFF_DRAFT_SUFFIX_GAIN=1.05` (minimum utility gain over GPU DSpark).
  - Under active GPU DSpark, compares effective suffix utility `(1 + expect * acc_ema) / cost_ema[prop_nd + 1]` against live DSpark utility `(1 + dspark_exp_acc) / cost_ema[B + 1] * sfx_gain`, enforces an anchor-length guard (`>= min_match + 2` cold / `>= min_match + 1` once `steps > 0 && miss_streak == 0 && acc_ema >= 0.80f`) so 4-token and cold 5-token prose collisions never waste verify blocks, tracks empirical suffix `acc_ema` (`0.55 / 0.45` blend), and arms exponential miss cooldown (`2, 4, 8, 16`) with `acc_ema >= 0.65f` breakout protection.
  - Added 3 unit tests in `tests/test_suffix_draft.cpp` (`test_suffix_gate_prose_backoff`, `test_suffix_gate_code_edit_burst`, `test_suffix_gate_no_dspark`; `10/10` subtests PASS).
  - Bumped `VERSION`, `CMakeLists.txt`, `Dockerfile`, and `deploy/{deepseek-v41-affinity.service,run.sh}` image tag to `5.6.1`.

### Performance & Verification
- **4-Arm Cold-Start NUMA-Local Benchmark (`v5.6.1` `cfcbb18` `Arm 4` vs `v5.6.0` / `v5.4.0` FAST, `--default-effort 60`, `N0=100%`)**:
  - `step_c` 4-prompt DSpark (`temp=0.0`): **`23.59 tok/s`** mean (`79.35%` acc, **`3.605 tok/blk`** — matches pure DSpark `23.63`, **`+19.7%`** vs `v5.6.0` `19.70` and **`+3.9%`** vs `v5.4.0` FAST `22.70`; `logic_puzzle` **`22.93 tok/s`** / `77.5%`, `cpp_bug` **`23.36 tok/s`**).
  - `code_edit.txt` (`NGEN=256`): **`43.51 tok/s`** warm `tg2` (`99.6%` acc, **`8.00 tok/blk`** — **`+9.8%`** vs pure DSpark `39.62` and **`+4.8%`** vs `v5.6.0` `41.50`).
  - `p4k` `tg2`: **`18.23 tok/s`** (`+5.9%` vs `v5.6.0`); `l4k`: `pp1 647.8 / tg2 46.48` (`102.4 ms/blk`); `l16k`: `pp1 1,349.5 / tg2 46.48` (`99.8 ms/blk`, `+6.1%` vs `v5.6.0`); `l64k`: `pp1 1,452.5 / tg1 45.85 / tg2 46.81` (`99.8 ms/blk`, beats `v5.4.0` `46.73` and `v5.6.0` `44.47`).
- **Diagnostics & Audits**: Documented `sar -B` / `mincore` Engram page-cache confounder (`1.7%` residency under advisory `MADV_WILLNEED` causing `+15–22 ms/blk` during `kswapd`-evicted cold boots); verified `--kv-size 327680 --kv-commit 262144` remains optimal under `--default-effort 75`; **`11/11` CPU `ctest`**, **`15/15` `aff_gpu` & `18/18` `aff_format+engine` `-ffp-contract=off`**, **`673` `gfx1201` kernels (`0` scratch, `0` VGPR spill)**, `N0=47,804,160 (100.0%)`, `resident_experts=3,644`, `0` `hipError`, `kfd_release_s=3.314 s`, and `pcache` `0x733de762fee543e6`.

## [5.6.0] — 2026-11-22 — "Wave 9 FP8 E4M3 native conversions, +27 resident experts, NUMA SYS_NICE & effort 75"

Wave 9 production release (`6383b19..54692df`). Converts remaining hot dense, Engram, attention-output, all-reduce, and target LM head stages onto native `gfx1201` hardware FP8 E4M3 (`F1–F8`), unlocks NUMA Node 0 `host_pool` page pinning via `--cap-add SYS_NICE`, adopts `--default-effort 75` in deploy manifests, and expands live GPU-resident MoE capacity to **`3,644`** (`+27` vs `v5.5.0`, `+51` vs `v5.4.0`) while preserving `-ffp-contract=off` (`15/15` `aff_gpu` & `27/27` `aff_format`) and prefix-cache fingerprint `0x733de762fee543e6`.

### Added & Changed
- **Sparse Indexer `idx_wq_b` FP8 (`F1`, `baf61cd`)**: Enabled `AFF_IDX_WQB_FP8=1` (default ON) so `DenseGpu::ps_for` preserves preshuffled FP8 weights on `idx_wq_b` (`(cols % 128) == 0`) and dispatches `batch_quant_tm_fp8_hip` + `batch_gemm_fp8_hip` in `indexer_one` and `batch_indexer_q`.
- **Grouped Block-32 `attn_out_a` Direct FP8 Path (`F2`, `b1e65c4`, `baf61cd`)**: Added `batch_attn_out_prep_fp8_hip` (LDS F32->BF16 + inverse RoPE tail + per-32 UE8M0 quantization) and `batch_gemm_fp8_grouped_b32_hip` (`AFF_ATTN_OUT_A_FP8=1` default ON when `AFF_O_FP8_QDQ=1`), keeping `attn_out_a` preshuffled FP8 across `attn_out` and `batch_attn_out`.
- **DSpark `mtp_main_proj` FP8 Quantized Tap (`F3`, `b1e65c4`, `baf61cd`)**: Added `n_live` tail zeroing (`0x00` E4M3, `1.0f` scale) to `batch_quant_tm_fp8_hip(..., n_live)` and enabled `AFF_MTP_PROJ_FP8=1` (default ON) on `mtp_main_proj`, skipping `draft_transpose_pad_kernel` in `draft_mtp_proj`.
- **Packed Hardware E4M3 TP=2 All-Reduce (`F4`, `6383b19`)**: Replaced scalar FP8 loops in `tp_allreduce.hip` (`tp_ar_fp8_kernel`, `tp_ar_fp8_staged_kernel`) with clamped 4-byte `pack4_e4m3` (`v_cvt_pk_fp8_f32`) and packed `e4m3_decode_pk` while preserving ascending rank accumulation order.
- **Raw MXFP8 Engram H2D + On-GPU Requant (`F5`, `b1e65c4`, `baf61cd`)**: Added `EngramTables::gather_mxfp8` and `engram_mxfp8_requant_fp8_hip` (`11` VGPRs, `16` occupancy), wired via `AFF_ENGRAM_RAW_H2D=1` (default ON with `AFF_ENGRAM_FP8=1`) to eliminate CPU F32 dequantization before H2D.
- **Group-128 FP8 E4M3 Target LM Head (`F6`, `b1e65c4`, `baf61cd`, `54692df`)**: Added chunked `quantize_bf16_to_fp8_g128_hip` and `matvec_fp8_g128_multix_hip` (`320.6 MiB/shard` vs `483.6 MiB/shard` `bf16x12`), promoted `AFF_LMHEAD_FP8=1` (`lmhead_fp8_enabled()`) to default ON in `54692df` after passing all F6 gates (`+27` resident experts: `3,617 -> 3,644` live / `3,586 -> 3,613` static), and quieted `supersedes AFF_LMHEAD_BF16X12` log output unless `AFF_LMHEAD_BF16X12` is explicitly set.
- **Hardware `e4m3_enc` & Subnormal Carry Fix (`F7`, `6383b19`)**: Switched `device_math.h` `e4m3_enc` to hardware `v_cvt_pk_fp8_f32` (with clamped `e4m3_enc_sw` fallback) and fixed the `[7.5*2^-9, 8*2^-9)` subnormal carry `0x08` across `device_math.h`, `attention_gpu.hip`, and `attn_flash.hip`.
- **2-Wide Norm-Quant & Uniform `AFF_O_FP8_QDQ=1` (`F8`, `b1e65c4`, `baf61cd`)**: Paired 2-wide `cvt_pk_fp8_f32` emission in `batch_rms_norm_q8_kernel`, `hcn_norm_kernel`, and `hcn_norm_v41_kernel`, and unified `o_fp8_qdq_enabled()` (`AFF_O_FP8_QDQ=1` default ON) across both single-token `attn_out` and batched `batch_attn_out`.
- **NUMA Node 0 `SYS_NICE` & Effort 75 (`2abc33f`, `54692df`)**: Added `--cap-add SYS_NICE` in `deploy/{deepseek-v41-affinity.service,run.sh}` to unlock `SYS_mbind(MPOL_PREFERRED -> node 0)` (`rc=0`, pinning `47,804,160 / 47,804,160` = `100.0%` of `host_pool` on Node 0 while letting `Engram` spill safely to Node 1 at `0.00 pgscank/s`), bumped `VERSION=5.6.0` / `CMakeLists.txt` / `Dockerfile`, and defaulted `--default-effort 75` (DeepSeek V4.1 native default high reasoning).

### Performance & Verification
- **Kernel-Level `AFF_TRACE=dense,events` (`l4k`, 3-Boot Cold-Start FAST)**: `b_attn_out` (`F2`) drops `211.71 -> 158.40–159.55 us/call` (**`-25.2%`**), `b_mv_host` (`F6`) drops `77.29 -> 48.74–48.99 us/call` (**`-36.9%`**, host wait `119.89 -> 17.22 ms`, **`-86%`**), and `dense-gpu` total improves from `6.426 s` to **`6.097–6.135 s`**.
- **Paired Cold-Start NUMA-Local Benchmark (`v5.5.0` NUMA vs `v5.6.0-rc2` NUMA, `--default-effort 60`, ZERO `AFF_LMHEAD_FP8` override)**:
  - `p4k.txt` (`NGEN=16`): `pp2` `441.6 -> 447.1`, `tg2` `16.38 -> 17.21 tok/s` (**`+5.1%`**).
  - `l4k.txt` (`4,031` tok): `pp1` `622.1 -> 647.9` (**`+4.1%`**), `tg1` `24.51 -> 26.18` (**`+6.8%`**), `pp2` `597.1 -> 607.0`, `tg2` `44.17 -> 45.65 tok/s` (**`+3.4%`**).
  - `l16k.txt` (`16,104` tok): `pp1` `1,306.9 -> 1,346.3` (**`+3.0%`**), `tg1` `38.66 -> 41.78` (**`+8.1%`**), `pp2` `1,183.7 -> 1,210.1`, `tg2` `40.40 -> 43.81 tok/s` (**`+8.4%`**).
  - `l64k.txt` (`63,863` tok): `pp1` `1,404.9 -> 1,454.9` (**`+3.6%`**), `pp2` `2,608.1 -> 2,678.7` (**`+2.7%`**), `tg2` `39.67 -> 44.47 tok/s` (**`+12.1%`**).
  - `code_edit.txt` (`6,819` tok, `NGEN=256`): `tg2` `40.02 -> 41.50 tok/s` (**`+3.7%`**).
  - `step_c` 4-prompt DSpark (`tg_stream`): `19.31 -> 19.70 tok/s` mean (**`+2.0%`**).
  - `step_d` multi-turn (`80K -> 123K`): `turn4_100k_cached` `19.48 -> 22.74 tok/s` (**`+16.7%`**, TTFT `1.069 s -> 0.914 s`).
- **`--default-effort 75` Smoke (`eff75_smoke`, `N0=100%`)**: `req00=0.43 s`, math `\boxed{12:50}` PASS (`ttft 2.38 s`, `tg 25.43 tok/s`, `rtok=337`, `ctok=716`), `create_incident` JSON `tool_calls` PASS (`ttft 3.575 s`, `tg 16.40 tok/s`, `rtok=34`), `0` freeze/loop aborts, `0` `hipError`, `kfd_release_s=3.105 s`.
- **ELF, Tests & Gates (`v5.6.0-rc1` & `v5.6.0-rc2` `54692df`)**: **`673`** `gfx1201` kernels with **`0` static scratch** and **`0` VGPR spill** (`hcn_norm_v41_kernel<16u,{1,2,4,8}>` = `{41, 41, 92, 91}` VGPRs, `engram_mxfp8_requant_fp8_kernel` = `11` VGPRs / `16` occ; `8` unused `NH=8` SGPR->VGPR only), **`16/16` full `ctest`** (`11/11` CPU + `5/5` GPU including `test_gpu_ports` Tests 23–25 & `test_wave2_kernels` Tests 11–14), F3 `64/64` exact parity (`4.27 vs 4.27`), F5 `64/64` parity + `--max-layers 15` `129,280/129,280` `rmse=0.0`, F6 logits gate (`top1_match=True`, `top10=9/10`, `top64=61/64`, `cos_sim=0.999905`, `kl_ref_cmp=0.001601 <= 0.005`, `f6_server` `48.73 / 44.53 / 43.94`, `DRY 3/3`), F7 cross-version `pcache` restore (`3,584/4,026`, `7/7` blocks, `0` warnings, `fp=0x733de762fee543e6`), `test_a_stride` (`33,792/35,144`), `test_b_think_ckpt` (`743/743`), and `kfd_release_s=3.400 s`.

## [5.5.0] — 2026-11-22 — "Radiance Wave 8 ports: pure-LDS barriers, bf16x12 LM head, pre-collapsed AR & SuffixDecoding"

Wave 8 production release (`e9279b1..55de363`). Ports seven RDNA 4 (`gfx1201`) and speculative-decoding optimizations (`R1–R7`) from Radiance while keeping target model numerics bit-exact (`-ffp-contract=off`, prefix-cache fingerprint `0x733de762fee543e6` preserved) and expanding GPU-resident MoE slots to **`3,617`** (`+24` vs `v5.4.0`).

### Added & Changed
- **Pure-LDS Barriers & Store-Wait/Agent Fences (`R1`, `e9279b1`)**: Replaced global-draining `__syncthreads()` and heavy `__threadfence()` calls with `aff::lds_barrier()`, `s_wait_storecnt 0x0`, and agent-scoped acquire/release fences across `indexer_gpu.hip`, `batch_kernels.hip`, `digest.hip`, `dense_gpu.hip`, and `tp_allreduce.hip`.
- **Register-Form AR+HC Expand & Early Wake Store (`R3`, `e9279b1`)**: Enabled `AFF_AR_REG_FORM=1` (register buffering up to `12` `block` elements across peer sync) and `AFF_AR_WAKE_STORE=1` (early peer wake store at kernel entry), with `AFF_AR_FAST_REL=0` default.
- **Pre-Collapsed AR + V4.1 RMSNorm Fusion (`R4`, `e9279b1`, `2df7638`)**: Enabled `AFF_FUSE_AR_RMSNORM=1` (`HasPreCollapse` in `tp_ar_batch_hc_expand_kernel` for `nb=16` narrow batches + `batch_hc_norm_v41_only_hip` / `batch_hc_head_norm_only_hip`), skipping redundant `hcn_v41_collapse_sq_kernel` launches.
- **Lossless 12.25-bit `bf16x12` Target LM Head (`R5`, `e9279b1`, `2df7638`)**: Enabled `AFF_LMHEAD_BF16X12=1` (32-col K-block SoA `b12_sm`/`b12_exp4`/`b12_mexp` + host CSR escape table for `±0.0`/subnormals/`±Inf`/wide-span exponents) with bit-identical `matvec_bf16x12_multix_hip` and `batch_gemm_bf16x12_hip` kernels, growing resident MoE slots from `3,593` to **`3,617` (+24)**.
- **Incremental SuffixDecoding Drafter & Depth Stop (`R6`, `27d1402`)**: Added `src/engine/suffix_draft.h` (`AFF_DRAFT_SUFFIX=1`, `MIN_MATCH=4`, `MIN_SCORE=0.35`, `MAX=12`, `MIN_EXPECT=2.0`) ahead of `dspark_draft` for zero-GPU-cost speculative proposals (`<=15` tokens) plus `AFF_DRAFT_DEPTH_STOP=1`.
- **Opt-In Ablated Features Locked Off (`R2`, `R7`, `e9279b1`, `2df7638`)**: Kept `AFF_TP_AR_CODED=0` (`-54.8%` KL vs FP32 at `~2.5%` 64K prefill cost; opt-in via `AFF_TP_AR_CODED=1` or `AFF_TP_AR_MODE=coded`) and `AFF_PREFETCH_BESIDE=0` (`AFF_PREFETCH_MB=8`, `AFF_PREFETCH_BLOCKS=16`; `-15.5%..-33.2%` when enabled).

### Performance & Verification
- **Stage B2 Paired Benchmark (`v5.4.0` vs `v5.5.0-rc1`, `--default-effort 60`)**:
  - `l4k` warm `tg2`: `34.40 -> 43.16 tok/s` (**`+25.5%`**).
  - `l16k` warm `tg2`: `33.77 -> 44.55 tok/s` (**`+31.9%`**).
  - `l64k` warm `tg2`: `32.08 -> 43.70 tok/s` (**`+36.2%`**).
  - `code_edit` warm `tg2`: `28.15 -> 40.27 tok/s` (**`+43.1%`**).
  - **4-Prompt `temp=0.0` DSpark**: **`+0.4%` to `+15.3%`** across prompts.
  - **Multi-Turn `80K -> 123K`**: **`+45.9%`** on `turn3` and **`+43.6%`** on `turn4`.
- **ELF, Tests & Reliability**: **`599`** `gfx1201` kernels with **`0` scratch bytes** and **`0` VGPR spill** (`8` unused `NH=8, HasControl=true, LiveOne=true` `tp_ar_batch_hc_expand_kernel` instances spill SGPR->VGPR keeping `scratch=0`; V4.1 `NH=4` has `0` spill), **`11/11` CPU `ctest`** + **`5/5` GPU binaries** + fallback-OFF matrix + **`64/64` static-placement parity** PASS, **`DRY 3/3`**, **`</think>` checkpoint `653/653` restored**, **`64`-block (`33,792`-tok) stride** verified at `64K`/`80K`, KFD release **`3.298 s`**, prefix-cache fingerprint `0x733de762fee543e6` preserved.

## [5.4.0] — 2026-11-21 — "RDNA 4 gfx1201 queue/SE-mask stabilization, zero-D2H host pool & agentic serving optimizations"

Wave 7 production release (`9f44992..b2ab8d3`). Eliminates RDNA 4 (`gfx1201`) KFD multi-queue / multi-SE decode bimodal slowdown (`GPU_MAX_HW_QUEUES=1` + single-SE `0.25` contiguous CU mask), removes all placement D2H traffic (`AFF_POOL_FULL=1`), expands resident MoE slots to `3,563` clean (`3,593` live production with card-1 bonus slab), adds chunk-aligned stride & `</think>` prefix-cache checkpoints, hardens DRY/ThinkingBudget behavior, and speeds up MoE/dense/indexer/Engram kernels.

### Added & Changed
- **RDNA 4 (`gfx1201`) KFD Single-Queue + Single-SE Hybrid Stabilization (`dcac58a`, `765a5af`)**: Auto-sets `GPU_MAX_HW_QUEUES=1` on `gfx12xx` (`AFF_KEEP_HW_QUEUES=1` to override), fixes WGP-vs-CU bitmask sizing with `hipExtStreamGetCUMask` readback, and defaults the hybrid PCIe stream to single-SE 25% contiguous (`AFF_HYBRID_CU_FRAC=0.25`, `AFF_HYBRID_CU_STRIPE=0`, `0x000000ff` SE0-only, `10` KFD queues vs `16`). Eliminates the `~17–26 us` per-kernel ROCm/TheRock `#9297` wait penalty and multi-SE contention (`6/6` = `100%` FAST mode vs bimodal `v5.3.0`).
- **Zero-D2H Immutable Full Host Pool & +76 Resident Experts (`e202e76`, `521c4b5`)**: `AFF_POOL_FULL=1` pins all `15,360` experts across `182.4 GiB` of 2 MiB THP RAM, eliminating `136+ GiB` D2H writeback (`0.00 GiB` D2H) and freeing VRAM headroom to reach **`3,563` resident experts** cleanly (`+76` vs clean `v5.3.0`, `+46` vs `v5.3.0` prod; **`3,593`** live production).
- **MoE, Dense, Indexer, TP2 & Engram Kernel Upgrades (`9f44992`, `4760b1f`, `97e9f1d`, `da295eb`)**: Branchless `kHalfTR`, explicit `stage_a` prefetch, `s_tok` LDS hoist, wider scatter grid, pre-allocated split-K/compressor buffers, live-only `AR + hc_post` expand fusion (`out_hc` tail zeroing fix), LDS-padded `K_VECS_PADDED` indexer + narrow verify (`nb<=8`), flash DPP reduction, W8A8 Engram `wkv` (`AFF_ENGRAM_FP8=1`), and hardware FP8 QDQ (`AFF_HW_OQDQ=1`).
- **Agentic Prefix Cache, SSE & Single-Pass Tokenizer (`6fce4ab`, `dcac58a`, `521c4b5`, `765a5af`)**: Pinned async batched KV save/load (`AFF_PCACHE_BATCH_IO=1`), post-SSE prefix-cache publish (`AFF_PCACHE_POST_SSE=1`), `</think>` checkpoints (`AFF_PCACHE_THINK_CKPT=1`), chunk-aligned `64`-block (`33,792`-tok) stride checkpoints via `std::gcd(prefill_chunk, B)`, single-pass `preencoded_ids` chat encoding, and `AFF_PCACHE_PREFILL_CKPT=0` default.
- **DRY & ThinkingBudget Hardening (`ff50a23`, `521c4b5`, `b2ab8d3`)**: Gen-only DRY (`AFF_DRY_GEN_ONLY=1`), `eos`/`</think>`/`<｜*` exemptions, `vb.penalty_ids` exclusions, `</think>` DRY floor reset (`AFF_DRY_RESET_ON_THINK_CLOSE=1`), raised `dry_min_repeats=4` + `c.second >= req_c` with `2x` protection for prompt-verbatim `(ng+1)`-grams, `completion_tokens_details.reasoning_tokens` usage reporting, anti-thrash `ExpertHeat`, and multi-scale/novelty/full-vocab freeze breakers.

### Performance & Verification
- **Clean 2-Arm Paired Benchmark (`rc5` vs `rc5_arm1 v5.3.0` / FAST `rc4_arm1 v5.3.0`, `NGEN=192`)**:
  - `4K` (`4,031` tok): `pp1 = 624.0 tok/s` (`+3.28%` / `+2.94%`), `tg2 = 48.24 tok/s` (`+8.16%` / `+6.16%`).
  - `16K` (`16,104` tok): `pp1 = 1,300.5 tok/s` (`+7.37%` / `+7.26%`), `tg2 = 45.81 tok/s` (`+1.15%` / `+3.92%`).
  - `64K` (`63,863` tok): `pp1 = 1,409.0 tok/s` (`45.3 s`, `+4.83%` / `+4.27%`), `tg2 = 46.73 tok/s` (`+17.86%` / `+10.13%`), `pp2 = 2,593.2 tok/s` (`24.6 s`).
  - **4-Prompt `temp=0.0` DSpark**: **`22.70 tok/s`** mean stream (`+15.17%` / `+9.08%`).
  - **Multi-Turn `80K -> 123K`**: Cold `80K` TTFT `77.696 s` (`-4.38%` / `-4.79%`), `123K` extend TTFT `37.031 s` (`-4.59%` / `-2.89%`), cached turns resume in `0.949 s` and `0.901 s`.
- **`rc6` Verification (`b2ab8d3`)**: `l4k` `tg2 = 46.24 tok/s` (`pp1 = 618.9`), `14/14` CPU `ctest`, `5/5` GPU binaries (`0` `hipError`), `539` `gfx1201` ELF kernels with `0` scratch bytes and `0` VGPR spill (`-ffp-contract=off` preserved), **`3/3` functional tests PASS** (`test_a_stride`, `test_b_think_ckpt`, and **`3/3` consecutive `test_c_dry_reasoning`**), prefix-cache fingerprint `0x733de762fee543e6` preserved.

## [5.3.0] — 2026-11-19 — "RDNA 4 Wave32 HIP kernel optimizations"

Wave 6 production release. Optimizes `gfx1201` Wave32 HIP kernels across Wave A (`dfb34cb`), Wave B (`c20ed32`), and multi-GEMM band / WGP fence fixes (`e1f6be3`), retaining ROCm `10.1.0-full` (`+3.55%` composite over ROCm `10.2.0-full`).

### Added
- **Wave A RDNA4 Primitives (`src/gpu/hip_common.h`, `dfb34cb`)**: `lds_barrier()`, `dpp_xor_lane<Lane>()` (`DPP16 row_xmask` + `v_permlanex16_b32`), and `AFF_WAVES(n)` occupancy hints across GPU kernels.
- **Wave B Kernel Tuning (`c20ed32`)**: FP8 4×2 prefill (`AFF_FP8_PREFILL_4X2`), inline split-K (`AFF_FP8_SPLIT_INLINE`), staged TP2 all-reduce (`AFF_TP_AR_STAGED`), `AFF_FLASH_MIN_TILES`, and VGPR/LDS tightening (`flash_kernel<2>` `235` VGPR / `21,392` B LDS / `occ=6`, `idx_quant_kernel` `scratch=0`, `tp_ar_fp8_staged_kernel` `scratch=0`, `0` new spills across `497` `gfx1201` kernels).
- **Multi-GEMM & WGP Fence Fix (`e1f6be3`)**: Contiguous output bands relative to `jobs[0].y` when `jobs[i].y == nullptr` (`batch_gemm_multi_hip`, `batch_gemm_fp8_multi_hip`), and `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent")` in `gemm_fp8_body`.

### Performance & Verification
- **Paired 3-Arm Benchmark (`NGEN=192`)**: `+24.9%` to `+43.8%` `tg` (`41.47–42.23 tok/s` @16K–64K), `+37.05%` slot `blocks/s`, `+34.9%` 4-prompt DSpark (`21.33 tok/s`), `-34.0%` `dense-gpu`, `-85.2%` `x_gu+x_down`, `resident_experts=3,517`, `free_vram_mib=[353, 355]`, `kfd_release_s=2.800 s`.
- **Tests**: 13/13 filtered CPU `ctest` + 5/5 GPU binaries (ROCm 10.1 & 10.2) + 2/2 fallback-toggle GPU runs PASS (`0` `hipError`).

## [5.2.0] — 2026-11-19 — "VRAM reclaim, fused attn_out prep & host/SSE/tokenizer pipeline"

Wave 5 production release (`44e81ee`, `4ada6fa`). Reclaimed dead V4.1 Q-RMS/compressor allocations and tiled Engram H2D (`-616 MiB/card`) while accelerating dense/SSE/tokenizer paths.

### Added & Changed
- **VRAM Reclaim & Resident Capacity (`b13cbf2`)**: Expanded GPU-resident MoE slots by **`+101`** (`3,416 -> 3,517` experts, `[355, 354] MiB` free VRAM).
- **HIP Decode & Prefill Fusions (`3f24d07`, `44e81ee`)**: Added `AFF_FUSED_ATTN_OUT_PREP`, `kFKNarrow=128` (`AFF_FP8_NARROW128`), `AFF_REUSE_NORM_Q8`, single-drain draft confidence, threadpool skip on decode Engram (`live < 64`), and prefill-before-decode synchronization.
- **Host, SSE & Tokenizer Optimizations (`45ea4eb`, `f424cfd`, `54c5d78`, `d24e31d`, `60676eb`)**: Client `fd_alive` disconnect cancellation (`1.12 s`, `0` wasted tokens), 15 s empty-delta SSE keepalives, lock-free `/health`, skipped prefill logits, O(1) `decode_one` + BPE/LCP caching, hardened O(1) delta prefix-cache lookup, and 9/9 CPU `ctest` + 4/4 GPU tests PASS.

### Performance
- Warm Pass-2 decode (`tg2`) **41.00–41.72 tok/s** (`+30.2%` to `+56.1%` over `v5.1.2`); cached multi-turn TTFT `-47.0% @64K` (`2.049 s -> 1.086 s`) and `-55.9% @100K` (`2.386 s -> 1.052 s`).

## [5.1.2] — 2026-11-17 — "ThinkingBudget, Executive-Freeze breaker & cache-preserving effort=none"

Wave 4C production release (`c52e95e`, `8025372`).
- Ported Lucebox `ThinkingBudget` (`AFF_THINK_REPLY_RESERVE=4096`, `AFF_THINK_LOOP_REPEATS=3` over `loop_span=64`), added `AFF_THINK_FREEZE_BREAKER=1`, synchronized DSpark speculative rollback across forced `</think>` injection, and added cache-preserving `reasoning_effort: "none"` (`suppress_final_think`); 7/7 CPU unit tests PASS.

## [5.1.1] — 2026-11-17 — "TP=2 delta prefix-cache restore offset & UTF-8 streaming hotfix"

Wave 4B hotfix (`63cd104`, `be545d6`).
- Fixed `PrefixCache::restore()` multi-region/TP=2 rank offset indexing across `app_` regions (no `pcache` wipe required) and added strict UTF-8 streaming holdback/sanitization and validating `json_escape`; 6/6 CPU unit tests PASS.

## [5.1.0] — 2026-11-16 — "DSpark masked tile skip, state-only delta pcache & DSML parser hardening"

Wave 4A production release (`839665f`, `e559b1b`).
- Added `AFF_DRAFT_SKIP_MASKED=1` (`+22.2%` decode: `16.93 -> 20.69 tok/s`, **`73.33%`** MoonMath-1017 DSpark acceptance vs `67.52%`), `AFF_PCACHE_DELTA=1` (`1.42x` TTFT), `ignore_eos=true`, `gridDim.y > 65535` guard (`#1006`), DSML nested XML / multi-invoke splitting (`#1020`), and MoE RAW barrier validation (`#983`, `#984`); retained `AFF_ATTN_LOOKAHEAD=0`; 6/6 CPU tests PASS.

## [5.0.0] — 2026-11-16 — "RDNA 4 sparse indexer & 3,416 resident experts"

Wave 3 production release. Implements hardware-specialized sparse indexer on RDNA 4 (`gfx1201`),
dramatically accelerating long-context prefill while expanding GPU resident MoE capacity.

### Added
- **RDNA 4 Sparse Indexer (`AFF_SPARSE_INDEXER=1`, `index_topk=512`)**:
  - `K_VECS_PADDED=136` padded key vectors with 8-byte query staging.
  - 4-pass 256-bucket multi-CTA radix sort kernel for top-512 candidate pruning.
  - Wave32 tie compaction, live-`seqused` tracking, and ragged causal prefill handling.
  - Bounded 36 MiB score scratch buffer (`AFF_INDEXER_SCORE_BUDGET_MB=36`, `<= 48 MiB/card`).
- **Resident Capacity Expansion**: Scratch memory reductions free critical VRAM, expanding resident
  MoE expert slots from 3,367 to **3,416 experts (+49 shards)** with `[356, 354] MiB` free VRAM.
- **Long-Context Speedups**:
  - 4K: TTFT 7.7s -> 3.2s (1,186.1 tok/s, 2.39×).
  - 16K: TTFT 12.9s -> 3.6s (4,220.3 tok/s, 3.60×).
  - 64K: TTFT 40.6s -> 2.8s (21,448.9 tok/s, **14.40×**).
  - 128K: TTFT 56.6s -> 4.3s (28,092.6 tok/s, **13.15×**).
  - Cold uncached prefill: 963.66 tok/s @32K, 990.98 tok/s @64K (25.18 tok/s decode post-64K).
- **Verification**:
  - Needle-in-a-Haystack: 4/4 (100%) retrieval across 4K, 16K, 64K, 128K.
  - `refattn.py` cosine match: 99.98% parity against dense attention.
  - KL divergence: 0.000000 nats (PPL 2.6057).
  - `quant_eval`: 92.50% accuracy (111/120 items).
  - Test suite: 9/9 PASS.

## [4.5.0] — 2026-11-16 — "fused and chained hybrid compute"

Wave 2 production release. Sweeps 9 optimization arms and deploys fused narrow hyper-connection and
chained hybrid compute kernels.

### Added
- **Fused & Chained HC (`AFF_HC_FUSED_V2=1`, `AFF_HC_CHAINED=1`, `AFF_HC_CHAINED_MIN_ROWS=1`)**:
  - Decode throughput median **23.73 tok/s** (peak 24.37 tok/s).
  - Batch-8 aggregate throughput **22.4 tok/s**.
  - Zero numerical degradation: 8,184-tok KL divergence is 0.000000 nats (PPL 2.6057).
  - `quant_eval`: 90.83% accuracy (109/120 items).
  - Test suite: 8/8 PASS.

### Investigated and Rejected
- `AFF_EMBED_HOST=1`: Produced 19.94 tok/s decode (-16%). Physical VRAM ledger confirmed `token_embd`
  is already host-mmap'd at 0 MiB VRAM; setting the flag added host synchronization overhead with zero
  memory benefit. Flag remains 0.
- `AFF_MOE_SUMMED_DOWN=1`: Added reduction overhead on PCIe 3.0 x16 without speed gain; kept 0.

## [4.4.0] — 2026-11-15 — "ROCm 10.1 & Cactus repetition escape"

Wave 1 production release. Modernizes compiler toolchain and cures agentic reasoning loops.

### Added
- **ROCm 10.1 Toolchain**:
  - Decode median 20.41 tok/s (+10.4% over ROCm 7.14 18.49 tok/s).
  - Greedy decode 18.96 tok/s, Batch-8 20.9 tok/s (+16.1%).
- **Cactus Escape Mixture (`AFF_CACTUS_ESCAPE=0.25`)**:
  - Resolves repetition traps in reasoning loops: **0/20 repetition lock-in** at `temp=0.6`.
- **Cache & Sharding Fixes**:
  - 64 GiB multi-slot persistent NVMe prefix cache (`--prefix-cache-dir .../pcache`).
  - Automatic `heat -> static` placement allocation fallback (Issue #12).
  - `Jubiloso` cross-shard scale index lookup fix.
  - Bit-identical greedy reproducibility restored.
  - Radiance typed-argument DSML tag parity (`9cf8d3d`).
  - `quant_eval`: 88.33% accuracy (106/120 items); 7/7 tests PASS.

## [4.3.3] — 2026-11-15 — "branch unification & observability"

Wave 0 production release. Unifies 3 divergent branch histories into single clean master tree.

### Added
- Observability: `GET /health` JSON health endpoint returning version, git SHA, and free VRAM.
- Passthrough: `--raw-completions` pass-through flag.
- Accounting: `prompt_tokens_details.cached_tokens` reporting.
- Test suite: 7/7 PASS with explicit test assertions enabled.

## [4.3.2] — 2026-11-03 — "benchmarks in the README"

No engine changes. README gains the v4.3 Arm 1 A/B against the v4.2.0 baseline: decode median
19.27 vs 16.33 tok/s (+18.0%), greedy decode 14.48 vs 12.07 (+20.0%), prefill 2048 680.1 vs
558.4 tok/s (+21.8%), batch-8 21.4 vs 10.9 tok/s (+96.3%), live 74.8k agent workload 21.0 tok/s, plus the
VRAM reclamation numbers (3,279 symmetric experts/card, +88 GPU1 bonus shards). Documents the
decode-gated MoE recon tile cap, Radiance LDS scale prefetch, `AFF_V41_HC_FUSED`,
`AFF_PREFILL_FREEZE_PLC`, `AFF_BONUS_SLAB` and the rejected `AFF_LMHEAD_INT4` arm (acceptance
66.4% → 53.5%).

## [4.3.1] — 2026-11-03 — "docs match the release"

No engine changes. README now points at the v4.3.0/v4.3.1 releases and documents the 4.2.0/4.3.0
work; `deploy/run.sh` and `deploy/deepseek-v41-affinity.service` now match the served container
(`--kv-size 327680`, `--gpu-headroom-mib 384`, placement guards 1.6/3.0,
`AFF_MOE_RECON_TILES=32`, `AFF_PREFETCH_RING=0`, persistent prefix cache). Build and test results
are unchanged from 4.3.0.

## [4.3.0] — 2026-11-02 — "carry the upstream ports"

Merges `main` (v1.1.0 Radiance/KTransformers ports) into the 4.2.0 GPU line. The two branches
diverged on 2026-10-12. Thirteen conflict hunks across five files were resolved in favour of this
line's implementations where both sides solved the same problem:

- **Prefill chunking** keeps `AFF_EQUAL_UBATCH`, bounded replay and the `limit`-based vision cuts;
  upstream's simpler `chunk` loop is not used.
- **LM-head INT4** keeps `launch_w4_head` over the shared `matvec_w4_multix_hip`; upstream's
  `AFF_LMHEAD_INT4` / `AFF_DRAFT_HEAD_INT4` switches remain honoured. The duplicate upstream
  declaration in `dense_gpu.hip` was removed.
- **Sampler history** keeps the device `smp_hist_` / `smp_dry_` buffers used by this line's
  repetition-penalty and DRY paths.
- **Prefetch ring teardown** frees `d_pref_slab_` / `d_pref_src_` per device.
- **CHANGELOG** keeps this file, which already contained the v1.1.0 and v1.0.0 sections.

Upstream changes that did not conflict (protected-expert residency, FP8 grouped RoPE, fused HC,
stage rings, deployment docs, licences) are carried over unchanged.

Build: `cmake --build` clean with ROCm 7.x / `gfx1201`; `ctest` 7/7 passed.

## [4.2.0] — 2026-11-01 — "measure the reserve"

The theme of this release is that the engine's *accounting* of VRAM was wrong in one direction and
its *placement churn* was higher than it needed to be. Both were found by instrumenting a serving
process, which previously published nothing at all.

### Added

- **Driver-counter VRAM sizing** (`hip_free_vram_checked`, `src/gpu/hip_common.h`). Expert-slab
  sizing now reads `mem_info_vram_total` / `mem_info_vram_used` from
  `/sys/bus/pci/devices/<bdf>/` via `hipDeviceGetPCIBusId`, and sizes from
  `min(hipMemGetInfo, sysfs)`. HIP remains the fallback *and* the floor. The sizing banner prints
  both figures so the gap is visible on every start:
  `placement sizing: card 0 free 20245 MiB (HIP 20862 MiB) ... -> 3130 slots`.

  Why: on this box `hipMemGetInfo` reports ~350 MiB a card MORE free VRAM than the driver does, with
  nothing else running. The slab was sized from the optimistic number, so the reserve that the KV
  grower is supposed to spend was partly imaginary. Measured before the change: a 479,603-token
  request left **66 MiB** free on GPU0; after it, **920 MiB**.

- **Placement telemetry on a timer** (`maybe_save_placement`, `tools/affinity.cpp`). A serving
  process now logs, once per `--placement-save-secs`:
  `placement: N ticks, P promotions / D demotions, R readmits (X%), F refused, starved S slab / P pool; GiB h2d, GiB d2h`.
  `engine_report()` only ever fired on CLI exits, so HTTP serving runs left no counters at all and
  a throughput regression had no explanation attached to it.

- **`AFF_EQUAL_UBATCH`** — split each prefill segment into as few equal ubatches as the chunk cap
  allows, instead of cap-sized ones with a remainder. **Default off**; measured negative here (see
  Rejected) and kept only so the experiment is reproducible. The refactor underneath it (segment
  limits computed before the cap, so bounded replay and vision spans cannot be crossed) is
  behaviour-preserving and always active.

- **Repeat / DRY penalties in the sampler** (carried in this release, previously uncommitted):
  `--repeat-penalty`, `--repeat-last-n` (device-side `repeat_penalty_kernel`) and sequence-level DRY
  (`--dry-delta`, `--dry-ngram`, `--dry-window`, `--dry-min-repeats`, `dry_penalty_kernel`), with
  `AFF_DRY_DEBUG=1` gating a diagnostic log. Added after an agent session replayed its own
  `reasoning_content` and compounded 1,162 `"Hmm —"` tics across 190 messages.

- **Cactus acceptance governor** (carried): `AFF_CACTUS_DELTA`, `AFF_CACTUS_CAP_R`,
  `AFF_CACTUS_FADE_START`, `AFF_CACTUS_FADE_END` bound what the draft may accept when the target is
  drifting, instead of letting a confident-but-wrong draft set the block length.

- **INT4 LM head** (carried): `AFF_DRAFT_HEAD_INT4` / `AFF_LMHEAD_INT4` quantise the output plane to
  `int4_g128` at load, in place of a BF16 copy.

- Tests: `tests/test_cactus_accept.cpp`, `tests/test_tool_namespace.cpp`, `tests/test_o_fp8_qdq.cpp`,
  `tests/test_w4_head.cpp`, `tests/test_gpu_ports.hip`, `tests/test_prefetch_ring.hip`.

### Changed

- **Placement guards, 1.25 / 1.5 → 1.6 / 3.0** (`--placement-hysteresis`, `--placement-min-gain`).
  Operator setting, not a code default: it is what the reference service unit runs, and the numbers
  are in this changelog rather than baked into `expert_heat.h`.
  Effect at equal tick counts: promotions 9,533 → 4,422, readmits 71 % → 53 %, H2D churn
  113 → 52 GiB, starved slab/pool 88/105 → 28/44. Throughput unchanged inside noise. The link budget
  this frees is the one the hybrid miss tier streams on.

- **`--kv-size` 524288 → 327680** in the reference unit. KV commit is monotonic (`decommit_to` is
  called only by the destructor), so reaching 512k positions spends 662 MiB permanently. With the
  reserve now honest that is affordable, but the peak *is* the whole reserve: 327,680 caps the
  standing loss at ~0.17 GiB while still covering the 307k-token prompts this box actually sees.
  See `docs/plans/2026-11-01-kv-shrink-scope.md` for the shrink path and why it is deferred.

- `--prefill-chunk-size` stays at 2816 (the 1408 A/B costs 20–30 % prefill to save ~50 MiB).

### Fixed

- Expert slab over-committing VRAM by the amount the KV grower is meant to spend (see Added).
- A serving process having no placement counters (see Added).
- `Model::forward_prefill`'s chunk boundaries are now derived from segment limits, so a vision span
  or the bounded-replay split cannot be crossed by a chunk cap. Previously correct by ordering;
  now correct by construction.

### Investigated and rejected

Each of these has measurements behind it, recorded in `./benchmarks/ab/`.

| change | result | verdict |
|---|---|---|
| `--gpu-headroom-mib` 1024 → 512 | +84 experts (+2.6 % residency), **zero** throughput, 420 MiB of KV growth then lands 96 MiB from the edge | reverted |
| equal-size ubatches | −5 % / −3 % / +0 % prefill. `ceil(seg/chunk)` is unchanged by the split, so the chunk *count* is identical, and this engine streams expert **tiles** (bytes consumed), not whole experts per ubatch — a short tail chunk never paid a full sweep | default off |
| `AFF_PREFETCH_RING` 8 → 12 | −4 % / +0 % / +2.5 % prefill, and it costs 8 expert slots | back to 8 |
| Hosted MoE (CPU expert arm) | built, validated, removed in an earlier cycle: the CPU decodes an expert several times slower than the link reads it, and it reintroduced per-token non-determinism | not rebuilt |
| whole-expert `up\|gate\|down` slab packing | already the layout: `.aff` stores the three roles contiguous per expert, `pool_tf` packs one 6.08 MiB shard per card, and a promotion is already one `hipMemcpyAsync` per card | nothing to do |
| `decommit_to` on new sequence | scoped only; saves 662 MiB of slack but **cannot** buy residency (peak still bounds the reserve) and unmaps GPU memory under a live engine | deferred |

### Measurements (2026-11-01)

Harness: `aff_bench.py` (2 warm + 5 decode passes, median of the last 3; prefill at 3,072 / 12,204 /
49,013 real prompt tokens; batch-8). Noise floor across arms: decode ±13 %, prefill ±4 %.

| arm | decode | prefill 3k / 12k / 49k | residency | churn |
|---|--:|--|--:|--|
| baseline | 14.86 | 659 / 1131 / 1562 | 3231 | readmits 71 % |
| guards 1.6 / 3.0 | 16.3–19.4 | 669 / 1139 / 1546 | 3231 | readmits 53 %, H2D 52 GiB |
| + driver-counter sizing | 18.8–19.1 | 685–692 / 1144–1211 / 1564–1618 | 3130 | — |

KV profile (`vram_watch.py`, 0.5 s sampling):

| positions | free GPU0 / GPU1 after |
|---|--:|
| 49,102 | 606 / 860 (unchanged) |
| 196,611 | 606 / 860 (unchanged) |
| 307,195 | 259 / 782 |
| 479,603 | 66 / 560 |

KV is backed to `--kv-commit` at load (0.66 GiB for 262,144 positions, 350 MiB/card) and grows at
0.66 GiB per 262,144 positions, linear. Short and medium prompts move nothing.

### Inspiration

The VRAM-accounting and admission-guard work was prompted by **[Avalon](https://github.com/freriadoc/Avalon)**
(`freriadoc/Avalon`, a llama.cpp fork), which runs Qwen3.8-Flash-Next on one 20 GB card by caching
whole expert tensors in otherwise-unused VRAM. What transferred, and what did not:

- **Taken — size the cache from the driver, not from the runtime.**
  `ggml/src/ggml-cuda/moe-cache.cu` sizes its expert cache from
  `/sys/bus/pci/devices/<bdf>/mem_info_vram_{total,used}` with the comment that `hipMemGetInfo`
  "underestimates" on a 20 GiB card. Here the error goes the other way and is ~350 MiB/card, but the
  lesson is the same: the runtime's free count is not the card's free count, and the component that
  pays for the difference is the one that grows later. See `hip_free_vram_checked`.

- **Taken — treat admission/eviction guards as the whole policy.** Avalon's `admit_after`,
  `readmit_after`, `lfu_window` and its "is the churn progress or thrash?" framing match this
  engine's `expert_heat.h` note that a swap must repay ~1.4 future hits. Reading `readmits` as a
  first-class metric is why the 71 % was visible at all; the guards were then raised until it halved.

- **Rejected — hosted MoE, whole-expert slabs, equal ubatches, TAIL SKIP, PREGATE.** The first two
  are already solved differently here (per-shard residency, contiguous expert records); equal
  ubatches do not apply because the streaming cost is per tile consumed; TAIL SKIP drops experts
  (quality); PREGATE is a measured negative upstream. Avalon's own R9700 report (issue #10) also
  warns that RDNA3 tuning does not transfer, which matched what we saw with prefetch depth.

Secondary input: the [Unsloth DeepSeek-V4.1-Flash-1017 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
tree confirmed the local DSpark drafter is the same upstream `mtp.0..2` weights (norms bit-identical),
so no draft upgrade was available from it — and it quantified the Engram table cost
(MXFP8 202.8 GB vs IQ4_NL 110.6 GB), which remains the largest single memory item on this box.

### Upgrade notes

- **Prefix cache is invalidated once.** `kMaxKvPositions` is part of the store fingerprint
  (`prefix_cache.cpp`), so changing `--kv-size` drops the index and rebuilds it. It is dropped, not
  misread.
- **Restart is required**; the binary is bind-mounted at
  `/opt/affinity/bin/affinity` and reload takes ~95–170 s for the 191 GiB container.
- Residency on this box moves 3130–3231 experts between boots because the free-VRAM figure at load
  depends on what else touched the cards; the banner now reports both numbers so the variance is
  attributable.
- Recommended service environment (the reference unit):
  `AFF_PREFETCH_RING=8`, `AFF_ADAPTIVE_WIDTH=1`, `AFF_BOUNDED_REPLAY=1`, `AFF_FUSE_HC_TAP=1`,
  `AFF_DRAFT_HEAD_INT4=1`, `AFF_CACTUS_DELTA=0.35`, `AFF_CACTUS_CAP_R=0.5`, `AFF_RESIDENT_BIAS=0.008`,
  `AFF_MOE_RECON_TILES=32`, `AFF_NOBUDGET_MAX_TOKENS=16384`, plus
  `--placement-strategy demand --placement-hysteresis 1.6 --placement-min-gain 3.0`,
  `--gpu-headroom-mib 1024`, `--kv-size 327680 --kv-commit 262144`, `--prefill-chunk-size 2816`.
