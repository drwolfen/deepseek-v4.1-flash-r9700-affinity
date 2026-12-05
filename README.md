# deepseek-v4.1-flash-r9700-affinity

A production setup for serving **DeepSeek-V4.1-Flash** (uncensored / abliterated `MoonMath-1017` build) on **dual AMD Radeon AI PRO R9700 GPUs** (`gfx1201`, RDNA 4, Wave32, TP=2), built on a **19-crate Rust host engine** paired with custom RDNA 4 HIP kernels (`aff_gpu_capi` C ABI) derived from a tuned fork of [affinity](https://codeberg.org/StillDeadcode/affinity) and locally quantized `.aff` model containers (`2.875-bpw` `q2p875q4` speed-first or selective `4.25-bpw` `AFF_MXFP4` `mxfp4mix` quality-first).

This repository captures the full stack: 19-crate Rust host engine & CLI suite, RDNA 4 HIP kernels behind a clean C ABI, `Dockerfile` (`ROCm 10.1.0-full` + Rust `1.99.0`), systemd/Docker deployment manifests, quantization recipes, unit/kernel regressions, and paired benchmarks measured on dual R9700 hardware.

> **Hardware scope:** Every benchmark and profile below was measured on a two-card **Radeon AI PRO R9700** (`2 × 32 GiB`, TP=2) system. Upstream supports single-card execution, which was not benchmarked here.

---

### Model Weights & Artifacts

> [!IMPORTANT]
> **`v6.7.0` Selective MXFP4 Speedup — Zero Weight Re-Download from `v6.6.0` (Re-Download Required Only If Upgrading from `<= v6.5.0`):** `v6.7.0` loads existing `v6.6.0` **`mxfp4mix`** (`213.72 GiB`, serve with `--host-pool-mib 240000`) and **`q2p875q4`** (`model-moonmath-1017.aff`, `190.4 GiB`) model containers directly without re-downloading or re-quantizing (`AFF_MXFP4_PRESHUFFLE=1` preshuffles MXFP4 weight planes in memory at startup). If upgrading directly from `<= v6.5.0` to use selective MXFP4 (`1.9685` PPL, `135.50 ms/blk` DSpark), download the `mxfp4mix/` weights (`213.72 GiB`, 6 parts) from [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff) and use a fresh `--prefix-cache-dir` / `--placement-save`.

- **MoonMath 1017 (`.aff` + `.dspark.aff` + `.engram`):** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff)
- **1017 revision:** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-UNCENSORED-affinity-2.875bpw](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-UNCENSORED-affinity-2.875bpw)
- **Legacy 0925 revision:** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-UNCENSORED-affinity-2.875bpw](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-UNCENSORED-affinity-2.875bpw)

**Documentation & Release Links:** [**`CHANGELOG.md`**](CHANGELOG.md) | **Releases:** [**`v6.7.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.7.0) (Latest) · [**`v6.6.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.6.0) · [**`v6.5.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.5.0) · [**`v6.4.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.4.0) · [**`v6.3.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.3.0) · [**`v6.2.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.2.0) · [**`v6.1.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.1.0) · [**`v6.0.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.0.0) · [**`v5.13.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.13.0) · [**`v5.12.1`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.1) · [**`v5.12.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.0) · [**`v5.11.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.11.0) · [**`v5.10.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.10.0) · [**`v5.9.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.9.0) · [**`v5.8.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.8.0) · [**`v5.7.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.7.0) · [**`v5.6.2`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.2) · [**`v5.6.1`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.1) · [**`v5.6.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.0) · [**`v5.5.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.5.0) · [**`v5.4.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.4.0) · [**`v5.3.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.3.0) | **Benchmark Reports:** [**`v6.7.0 MXFP4 Speedup`**](docs/v6.7.0-mxfp4-speedup-benchmark.md) · [**`v6.6.0 Selective MXFP4`**](docs/v6.6.0-mxfp4-selective-benchmark.md) · [**`v6.5.0 Dual-gfx1201, THP Engram & DSpark`**](docs/v6.5.0-design-engram-dspark-benchmark.md) · [**`v6.4.0 Radiance 2.4.1 & Dual-gfx1201`**](docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md) · [**`v6.3.0 PCIe Prefill & N1 Engram`**](docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md) · [**`v6.2.0 Holistic & Engram N1`**](docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md) · [**`v6.1.0 gfx1201 Cache & Rust Opt`**](docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md) · [**`v6.0.0 Rust Engine Rewrite`**](docs/v6.0.0-rust-engine-rewrite-benchmark.md) · [**`v5.13.0 Prefill & Elastic VRAM`**](docs/v5.13.0-prefill-elastic-vram-benchmark.md) · [**`v5.12.0/v5.12.1 Decode/Prefill/Radiance2.3`**](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md) · [**`v5.11.0 gfx1201 Slab/Cache/AVX`**](docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md) · [**`v5.10.0 KV/Radiance2.2/DSpark`**](docs/v5.10.0-kv-radiance22-dspark-benchmark.md) · [**`v5.9.0 gfx1201 Transfer/VRAM & code_edit`**](docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md) · [**`v5.8.0 gfx1201 Rust/ASM/Cache`**](docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md) · [**`v5.7.0 Wave 2 DSpark, FP8 & PCIe`**](docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md) · [**`v5.6.2 DSpark Bugfix & Quick Wins`**](docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md) · [**`v5.6.1 SuffixGate 4-Arm`**](docs/v5.6.1-suffix-gate-benchmark.md) · [**`v5.6.0 FP8 E4M3 Optimization`**](docs/v5.6.0-fp8-e4m3-benchmark.md) · [**`v5.5.0 Radiance Ports`**](docs/v5.5.0-radiance-port-benchmark.md) · [**`v5.4.0 Optimization & Engine Assessment`**](docs/v5.4.0-optimization-and-engine-assessment.md) · [**`v5.3.0 HIP Optimization`**](docs/v5.3.0-hip-kernel-optimization-benchmark.md) · [**`v5.2.0 Optimization`**](docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md) · [**`v5.1.0 & MoonMath-1017`**](docs/benchmarks/2026-11-16-v5.1-and-moonmath-1017-bakeoff.md) · [**`v5.0.0 & Radiance v2.1`**](docs/benchmarks/2026-11-15-v5.0-and-radiance-v2.1-bakeoff.md)

---

## Table of Contents

1. [Measured Performance Progression (`v4.2` → `v6.7.0`)](#measured-performance-progression-v42--v670)
2. [Step-by-Step Quickstart: Download & Run via Docker](#step-by-step-quickstart-download--run-via-docker)
3. [Release Highlights (`v4.3` → `v6.7.0`)](#release-highlights-v43--v670)
4. [Architecture, Memory Topology & Hardware Platform](#architecture-memory-topology--hardware-platform)
5. [What's New in `v6.7.0`, `v6.6.0`, `v6.5.0`, `v6.4.0`, `v6.3.0`, `v6.2.0`, `v6.1.0`, `v6.0.0`, `v5.13.0`, `v5.12.0`, `v5.11.0`, `v5.10.0` & `v5.9.0`](#whats-new-in-v670-selective-mxfp4-speedup-preshuffled-wmma--native-b32-engram)
   - [`v6.5.0`: Dual-`gfx1201` Architectural Fixes, NUMA-1 `2 MiB` THP Engram & DSpark/Prefill Recovery](#whats-new-in-v650-dual-gfx1201-architectural-fixes-numa-1-2-mib-thp-engram--dsparkprefill-recovery)
   - [`v6.4.0`: Radiance `2.4.1` Backports, Dual-`gfx1201` PCIe & Warm-Ckpt](#whats-new-in-v640-radiance-241-backports-dual-gfx1201-pcie--warm-ckpt)
   - [`v6.3.0`: PCIe Prefill `D.b_y` Staging, `L20` Split, Wide DSpark & NUMA-1 Engram](#whats-new-in-v630-pcie-prefill-db_y-staging-l20-split-wide-dspark--numa-1-engram)
   - [`v5.13.0`: Prefill Chunk `8192`, Expanded `vram_loan` & Elastic VRAM](#whats-new-in-v5130-prefill-chunk-8192-expanded-vram_loan--elastic-vram)
   - [`v5.12.0`: Decode Recovery, Prefill Throughput, Radiance `v2.3.0` & VRAM Loan](#whats-new-in-v5120-decode-recovery-prefill-throughput-radiance-v230--vram-loan)
   - [`v5.11.0`: `gfx1201` Slab, Cache, ISA & Portable AVX](#whats-new-in-v5110-gfx1201-slab-cache-isa--portable-avx)
   - [`v5.10.0`: `/btw` KV Storage, Radiance `v2.2` & DSpark](#whats-new-in-v5100-btw-kv-storage-radiance-v22--dspark)
   - [`v5.9.0`: `gfx1201` Transfer/VRAM Reclamation & `code_edit` Recovery](#whats-new-in-v590-gfx1201-transfervram-reclamation--code_edit-recovery)
6. [What's New in `v5.8.0`: `gfx1201` Rust/HIP/AVX2 & VRAM Arena Optimization](#whats-new-in-v580-gfx1201-rusthipavx2--vram-arena-optimization)
7. [What's New in `v5.7.0`: Wave 2 DSpark, FP8 & PCIe Optimizations (`W2-1..W2-9`)](#whats-new-in-v570-wave-2-dspark-fp8--pcie-optimizations-w2-1w2-9)
8. [What's New in `v5.6.2`: DSpark Bug Fixes, Shared FP8 LM Head & Wave 10A Quick Wins](#whats-new-in-v562-dspark-bug-fixes-shared-fp8-lm-head--wave-10a-quick-wins)
9. [What's New in `v5.6.1`: Dynamic DSpark-Aware `SuffixGate`](#whats-new-in-v561-dynamic-dspark-aware-suffixgate)
10. [What's New in `v5.6.0`: Wave 9 FP8 E4M3 Native Conversions (`F1–F8`), NUMA `SYS_NICE` & Effort 75](#whats-new-in-v560-wave-9-fp8-e4m3-native-conversions-f1f8-numa-sys_nice--effort-75)
11. [What's New in `v5.5.0`: Radiance Wave 8 Ports (`R1–R7`)](#whats-new-in-v550-radiance-wave-8-ports-r1r7)
12. [What's New in `v5.4.0`: `gfx1201` Stabilization, Zero-D2H Pool & Agentic Fixes](#whats-new-in-v540-gfx1201-stabilization-zero-d2h-pool--agentic-fixes)
13. [What's New in `v5.3.0`: RDNA 4 (`gfx1201`) HIP Kernel Deep Dive](#whats-new-in-v530-rdna-4-gfx1201-hip-kernel-deep-dive)
14. [`v5.3.0` 3-Arm Paired Benchmark & ROCm 10.1 vs 10.2 Evaluation](#v530-3-arm-paired-benchmark--rocm-101-vs-102-evaluation)
15. [Wave 4 Bake-Off: `affinity` vs `StillDeadcode/radiance v2.1.0`](#wave-4-bake-off-affinity-vs-stilldeadcoderadiance-v210)
16. [Rework and Patches (`v1.0.0` → `v6.7.0`)](#rework-and-patches-v100--v670)
17. [Production Safety Invariants & Environment Variable Reference](#production-safety-invariants--environment-variable-reference)
18. [Build, Test & Deploy Guide](#build-test--deploy-guide)
19. [Credits](#credits)

---

## Measured Performance Progression (`v4.2` → `v6.7.0`)

![Prefill (pp / tp) and Decode (tg) Progression Across Releases](docs/assets/performance-progression.svg)

> **Reading the chart:** Top panel plots token generation (**`tg`**, tok/s) — warm `l64k`/`l4k` decode and 4-prompt `temp=0.0` DSpark streaming. Bottom panel plots prompt processing / prefill throughput (**`pp` / `tp`**, tok/s) — cold uncached `l64k`/`l16k` `pp1` and stride-resumed `l64k` `pp2`. Releases left of the dashed divider (`v4.2.0–v5.0.0`) used the legacy median harness; `v5.1.2–v6.7.0` use the standardized paired `bench_pp_tg.py` + 4-prompt DSpark suite on dual R9700 (`gfx1201`) (note `v5.10.0` plots paired FAST-regime `l4k`/`l16k`/`4p` with dashed bridges across unmeasured `64k`; `v5.11.0`–`v5.13.0` plot `final_v511`–`final_v513`, `v6.0.0` plots `d63a173`, `v6.1.0` plots `a74d794`, `v6.2.0` plots `58eb5bc`, `v6.3.0` plots `d7520e2`, `v6.4.0` plots `17a5d6c`, `v6.5.0` plots `d6dacc8`, `v6.6.0` adds `q2p875q4` + `mxfp4mix` (`◇`), and **`v6.7.0`** (`a1afeba`, no weight re-download from `v6.6.0`) accelerates **`mxfp4mix`** (`135.50 ms/blk` `-13.11%`, `1.9685` PPL, `code_edit tg1 26.20 / tg2 39.15`, `l64k pp 2,336.2 / 4,864.0`, `tg1 43.04`, warm deferred `ckpt=1` `47.04 tok/s` `l4k tg2` & `0.1 s` TTFT) alongside `q2p875q4` backwards compatibility (`464` loan slots, `+17.0%/+21.3%` `p4k tg`)).

Full historical methodology and charts are in [`docs/v6.7.0-mxfp4-speedup-benchmark.md`](docs/v6.7.0-mxfp4-speedup-benchmark.md), [`docs/v6.6.0-mxfp4-selective-benchmark.md`](docs/v6.6.0-mxfp4-selective-benchmark.md), [`docs/v6.5.0-design-engram-dspark-benchmark.md`](docs/v6.5.0-design-engram-dspark-benchmark.md), [`docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md`](docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md), [`docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md`](docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md), [`docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md`](docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md), [`docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md`](docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md), [`docs/v6.0.0-rust-engine-rewrite-benchmark.md`](docs/v6.0.0-rust-engine-rewrite-benchmark.md), [`docs/v5.13.0-prefill-elastic-vram-benchmark.md`](docs/v5.13.0-prefill-elastic-vram-benchmark.md), [`docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md`](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md), [`docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md`](docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md), [`docs/v5.10.0-kv-radiance22-dspark-benchmark.md`](docs/v5.10.0-kv-radiance22-dspark-benchmark.md), [`docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md`](docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md), [`docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md`](docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md), [`docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md`](docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md), [`docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md`](docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md), [`docs/v5.6.1-suffix-gate-benchmark.md`](docs/v5.6.1-suffix-gate-benchmark.md), [`docs/v5.6.0-fp8-e4m3-benchmark.md`](docs/v5.6.0-fp8-e4m3-benchmark.md), [`docs/v5.5.0-radiance-port-benchmark.md`](docs/v5.5.0-radiance-port-benchmark.md), [`docs/v5.4.0-optimization-and-engine-assessment.md`](docs/v5.4.0-optimization-and-engine-assessment.md), [`docs/benchmarks/2026-11-15-v5.0-and-radiance-v2.1-bakeoff.md`](docs/benchmarks/2026-11-15-v5.0-and-radiance-v2.1-bakeoff.md), and [`docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md`](docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md).

### Progression Summary Table

| Wave / Version | Git SHA | Decode Median / Warm `tg` | Batch-8 / 4-Prompt DSpark | Long Prefill (@64K) | Resident Experts | Repetition Rate (`temp=0.6`) | Test Suite |
|---|:---:|---:|---:|---:|---:|:---:|:---:|
| **v4.2.0 Baseline** | `14e91c4` | 16.33 tok/s | 10.9 tok/s (b8) | ~1,200 tok/s | 3,157 | frequent traps | 6/6 PASS |
| **v4.3.0 / v4.3.2** | `e2a4478` | 19.27 tok/s | 21.4 tok/s (b8) | 1,180 tok/s | 3,279 (+88 GPU1) | loop traps | 7/7 PASS |
| **Wave 0 (v4.3.3)** | `5275c64` | 18.31 tok/s | 16.9 tok/s (b8) | 1,206 tok/s | 3,367 | loop traps | 7/7 PASS |
| **Wave 1 (v4.4.0)** | `718b42e` | 20.41 tok/s | 20.9 tok/s (b8) | 1,208 tok/s | 3,367 | **0/20 (0%)** | 7/7 PASS |
| **Wave 2 (v4.5.0)** | `9ec7c47` | **23.73 tok/s** (24.37 peak) | **22.4 tok/s** (b8) | 1,215 tok/s | 3,367 | 0/20 (0%) | 8/8 PASS |
| **Wave 3 (v5.0.0)** | `264e8d5` | **23.73 tok/s** | **22.4 tok/s** (b8) | **21,448 tok/s (14.4×)** | **3,416 (+49)** | **0/20 (0%)** | **9/9 PASS** |
| **Wave 4A (v5.1.0)** | `839665f` | **20.69 tok/s** (22.63 peak) | — | **21,448 tok/s (14.4×)** | **3,416** | **0/20 (0%)** | **6/6 PASS** |
| **Wave 4B (v5.1.1 Hotfix)** | `63cd104` | **20.69 tok/s** (22.63 peak) | — | **21,448 tok/s (14.4×)** | **3,416** | **0/20 (0%)** | **6/6 PASS** |
| **Wave 4C (v5.1.2 ThinkingBudget)** | `c52e95e` | **20.69 tok/s** (22.63 peak) | — | **21,448 tok/s (14.4×)** | **3,416** | **0/20 (0%)** | **7/7 PASS** |
| **Wave 5 (v5.2.0 DeepSeek Opt)** | `44e81ee` | **41.00–41.72 tok/s** warm (`tg2`) | 15.81 tok/s (4p DSpark) | **1,325.8 tok/s** cold (`+5.2%`) | **3,517 (+101)** | **0/20 (0%)** | **9/9 CPU + 4/4 GPU PASS** |
| **Wave 6 ([v5.3.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.3.0) HIP Opt)** | `e1f6be3` | **41.68–42.23 tok/s** (`+43.8%` `tg1`) | **21.33 tok/s** (4p DSpark, `+34.9%`) | **1,348.7 tok/s** cold (`+5.4%`) | **3,517** | **0/20 (0%)** | **13/13 CPU + 5/5 GPU + 2/2 FB PASS** |
| **Wave 7 ([v5.4.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.4.0) Stabilized + Opt)** | `b2ab8d3` | **45.81–48.24 tok/s** warm (`+10.1%` @64K vs FAST `v5.3.0`) | **22.70 tok/s** (4p DSpark, `+9.1%` / `+15.2%`) | **1,409.0 tok/s** cold (`45.3 s`, `+4.3%`) | **3,563 (+76 clean; 3,593 live)** | **0/20 + 3/3 DRY PASS** | **14/14 CPU + 5/5 GPU + 3/3 Func PASS** |
| **Wave 8 ([v5.5.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.5.0) Radiance Ports)** | `55de363` | **40.27–44.55 tok/s** warm `tg2` (**+25.5%..+43.1%** vs paired `v5.4.0`) | **+0.4%..+15.3%** (4p DSpark) | **`+45.9%` `turn3` / `+43.6%` `turn4`** (80K->123K) | **3,617 (+24 vs `v5.4.0`)** | **0/20 + 3/3 DRY PASS** | **11/11 CPU + 5/5 GPU + 64/64 Parity PASS** |
| **Wave 9 ([v5.6.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.0) FP8 E4M3)** | `1807d6b` | **41.50–45.65 tok/s** warm `tg2` (**+3.4%..+12.1%** vs NUMA `v5.5.0`) | **19.70 tok/s** (4p DSpark, **+2.0%**) | **1,454.9 tok/s** cold (`+3.6%`) / **+16.7%** `turn4` | **3,644 (+27 vs `v5.5.0`)** | **0/20 + 3/3 DRY PASS** | **16/16 ctest + F3/F5/F6/F7 + 673 ELF PASS** |
| **Wave 9.1 ([v5.6.1](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.1) SuffixGate)** | `cfcbb18` | **43.51–46.81 tok/s** warm `tg2` (`102.4/99.8 ms/blk`) | **23.59 tok/s** (4p DSpark, **+19.7%** vs `v5.6.0`, **+3.9%** vs `v5.4.0`) | **1,452.5 tok/s** cold (`2,672.7` `pp2`) | **3,644** | **0/20 + 3/3 DRY PASS** | **11/11 CPU + 10/10 SuffixGate + 673 ELF PASS** |
| **Wave 10A ([v5.6.2](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.2) Bugfix & Quick Wins)** | `1676e05` | **49.75–51.52 tok/s** warm `tg2` (`+7.7%` `l4k`, **`+10.1%`** `l64k`) | **19.90 tok/s** clean (`23.48` ablation) | **1,405.8 tok/s** cold (`2,585.5` `pp2`) | **3,699 (+55)** | **0/20 + 3/3 DRY + BUG-5/6/7 PASS** | **11/11 CPU + 5/5 GPU + 673 ELF PASS** |
| **Wave 10B ([v5.7.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.7.0) Wave 2 DSpark/FP8/PCIe)** | `b223f20` | **50.17–50.57 tok/s** warm `tg2` (`45.54` `code_edit`, `53.79` `l4k` Ph2B) | **20.70 tok/s** (`148.78 ms/blk`; `22.13` / `144.09` Ph2B) | **1,412.3 tok/s** cold (`2,594.3` `pp2`) | **3,718 (+19)** | **0/20 + 3/3 DRY + BUG-5/6/7 PASS** | **12/12 CPU + 5/5 GPU + 706 ELF PASS** |
| **Wave 11 ([v5.8.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.8.0) `gfx1201` Rust/ASM/Arena)** | `ecfb36d` | **52.77–56.25 tok/s** warm `tg2` (`54.94` `l4k`, `56.25` `l64k` **+12.1%**) | **22.42 tok/s** (`138.70 ms/blk`, **+8.3%**, `74.46%` acc) | **1,440.2 tok/s** cold (**`2,660.0`** `pp2`) | **3,813 (+95)** | **0/20 + 3/3 DRY + BUG-5/6/7 PASS** | **11/11 CPU + 10/10 GPU + 4,021 ELF PASS** |
| **Wave 12 ([v5.9.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.9.0) `gfx1201` Xfer/VRAM/`code_edit`)** | `e41f0c5` | **51.56–54.41 tok/s** (`l4k–l64k`), **46.43** `code_edit` (**+3.1%**; `95.1%` acc) | **23.16 tok/s** (`141.21 ms/blk`, **+3.3%**, `3.17 tok/blk`) | **1,450.2 tok/s** cold (**`2,716.2`** `pp2`) | **3,934 (+121)** | **0/20 + 3/3 DRY + BUG-5/6/7 PASS** | **11/11 CPU + 8/8 GPU + 29,585 ELF PASS** |
| **Wave 13 ([v5.10.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.10.0) KV / Radiance v2.2 / DSpark)** | `e0ac5c3` | **50.42–57.91 tok/s** (`l4k–l16k` paired FAST, **+2.15% / +5.68%** vs ctrl) | **23.57 tok/s** (**133.72 ms/blk**, **-8.25 ms/blk**, **73.98%** acc) | **1,313.5 tok/s** (`l16k` FAST) | **3,946 (+12)** | **4/4 req00 + 3/3 DRY + BUG-5/6/7 + pcache PASS** | **18/18 ctest + 7/7 GPU + 31,392 ELF PASS** |
| **Wave 14 ([v5.11.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.11.0) Slab / Cache / ISA / AVX)** | `457d252` | **50.78–60.78 tok/s** (`l64k` / `l4k` `51.51` / `l16k` **`60.78`**, **`+9.06%`**; **`48.13`** `code_edit`) | **25.04 tok/s** (**+6.15%** vs ctrl; `rc1` **`127.80 ms/blk`**, `71.31%` acc) | **1,425.1 tok/s** cold (**`2,657.4`** `pp2`) | **3,948 (+2 symmetric)** | **100% Func (`think_ckpt`) + DRY 3/3 + BUG-5/6/7 + QEMU PASS** | **12/12 CPU (`avx` & `portable`) + 8/8 GPU + 32,476 ELF (`0` ISA leaks)** |
| **Wave 15 ([v5.12.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.0) / [v5.12.1](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.1) Decode Recovery / Prefill / VRAM Loan)** | `fa9267b` · `417da69` | **54.88–58.72 tok/s** (`v5.12.1`: `54.88` `l4k`, `58.72` `l16k`, **`56.87`** `l64k`, `47.15` `code_edit`) | **25.56 tok/s** (**127.40 ms/blk**, `71.53%` acc; `25.68` `v5.12.0`) | **1,677.5 tok/s** cold (**`3,381.3`** `pp2`; **`+17.7% / +27.2%`**) | **3,919 base + 108 loan (`4,027` dec)** | **0/30 `temp=1.0` BOS + Func + DRY 3/3 + BUG-5/6/7 + pcache PASS** | **12/12 CPU (`avx` & `portable`) + 9/9 GPU + 36,588 ELF (`0` ISA leaks, `kfd=6`)** |
| **Wave 16 ([v5.13.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.13.0) Prefill `c8192` / Expanded `vram_loan` / Elastic VRAM)** | `06f6074` | **53.21–53.41 tok/s** (`53.21` `l4k`, `47.06` `l16k`, **`53.41`** `l64k`, `47.11` `code_edit`, **`19.89`** `p4k` `+10.1%`) | **25.05 tok/s** (`129.23 ms/blk`, `71.33%` acc, `3.151 tok/blk`) | **2,050.0 tok/s** cold (`+22.2%`) / **`4,430.9`** `pp2` (**`+31.0%`**); **`1,971.5`** `l16k` (`+21.1%`) / **`1,228.5`** `code_edit` (`+34.5%`) | **3,775 base + 436 loan (`4,211` dec; `~24.2 GiB` elastic shrink)** | **0/30 `temp=1.0` BOS + Func + DRY 3/3 + probe + pcache + Elastic 12 GiB shrink/grow PASS** | **12/12 CPU (`avx` & `portable`) + 10/10 GPU + 36,692 ELF (`0` new spills, `kfd=6`)** |
| **[v6.0.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.0.0) (Rust Engine & CLI Rewrite)** | `d63a173` | **52.35–52.57 tok/s** (`52.57` `l16k` **`+11.7%`**, `52.35` `l64k`, `45.23` `l4k`, `45.11` `code_edit`, **`37.46`** `p4k` **`+88.3%`**) | **`25.13` tok/s** (`73.95%` acc, `3.738 tok/blk`, `+0.3%`) | **`2,073.2` tok/s** cold (`+1.1%`) / **`4,434.8`** `pp2`; **`2,011.1`** `l16k` (`+2.0%`) / **`963.3`** `p4k` (`+22.1%`) | **3,775 base + 436 loan (`4,211` dec; `~24.2 GiB` elastic shrink)** | **0/30 `temp=1.0` BOS + Func + DRY 3/3 + probe + pcache + Elastic 12 GiB shrink/grow PASS** | **88/88 Rust + 16/16 CTest (`13` GPU + `3` CPU) + `13.2×` `aff-quantize` + 36,464 ELF (`0` ISA/spills, `kfd=6`)** |
| **[v6.1.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.1.0) (`gfx1201` Cache / Coalescing & Rust Opt)** | `a74d794` | **54.58 `l64k tg1` (`+5.0%`), 52.55 `l64k tg2`, 49.47 `l16k`, 45.69 `code_edit`, 47.71 `l4k` (`+5.5%` elastic / `52.98` no-elastic)** | **`25.20` tok/s** (**`138.01 ms/blk` w**, `73.22%` acc, `3.692 tok/blk`) | **`2,162.6` tok/s** cold (**`+4.3%`**) / **`4,476.6`** `pp2`; **`2,109.7`** `l16k pp2` / **`1,379.9`** `code_edit pp2` | **3,734–3,756 base + 436 loan (`4,170+` dec; `~24.2 GiB` elastic shrink)** | **0/30 `temp=1.0` BOS + Func + DRY 3/3 + probe + `pcache` `0644` (`10.6/22.4 ms`) + Elastic 12 GiB PASS** | **90/90 Rust + 7/7 dual-ISA CPU + 16/16 container CTest (`13` GPU + `3` CPU) + 36,604 ELF (`0` ISA/spills)** |
| **[v6.2.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.2.0) (Holistic Engine, Engram N1 & `aff-proxy`)** | `v6.2.0` | **`55.48` `l4k tg2` (`+16.29%`, `50.42` no-elastic), `51.65` `l64k tg2`, `47.40` `l16k`, `45.78` `code_edit` (`+0.20%`)** | **`24.63` tok/s** (**`135.50 ms/blk` w `-1.82%`**, `141.92` unwt `-2.51%`, `71.17%` acc) | **`2,181.3` tok/s** cold (**`+0.86%`**) / **`4,501.7`** `pp2` (**`+0.56%`**); **`2,052.0`** `l16k pp1` (`+2.88%`) / **`1,247.5`** `code_edit pp1` (`+12.86%`) | **3,754 base + 436 loan (`4,190` dec) + `97.46% / 99.84%` N1 Engram (`158.55 s`)** | **0/30 `temp=1.0` BOS + Func + DRY 3/3 + probe + `pcache` `0644` (`16.9 ms`, `-24.6%`) + Elastic 12 GiB PASS** | **100/100 Rust + 16/16 container CTest + 36,800 ELF (`0` spills/ISA leaks) + `0` `hipError`** |
| **[v6.3.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.3.0) (PCIe Prefill `D.b_y`, `L20` Split, Wide DSpark & N1 Engram)** | `d7520e2` | **`53.20` `l64k tg2` (`+3.00%`), `50.41` `l64k tg1` (`+3.19%`), `49.22` `l4k` (`51.57` no-elastic), `46.41` `code_edit` (`+1.38%`)** | **`24.17` tok/s** agg / `24.40` mean (**`126.10 ms/blk` w `-6.94%`**, `134.99` unwt `-4.88%`, **`72.04%`** acc) | **`2,419.1` tok/s** cold (**`+10.90%`**) / **`5,031.0`** `pp2` (**`+11.76%`**); **`2,245.2`** `l16k pp1` (`+9.42%`) / **`1,440.9`** `code_edit pp1` (`+15.50%`) | **3,722 base + 436 loan (`4,158` dec) + `99.84% / 99.84%` N1 Engram (`111.14–115.80 s`)** | **0/30 `temp=1.0` BOS + Func + DRY 3/3 + probe + `pcache` `0644` (`19.1 ms`) + Elastic 12 GiB PASS** | **Rust + 6/6 CPU + 16/16 GPU+CPU CTest (`30.31 s`) + 37,207 ELF (`0` spills/ISA leaks) + `0` `hipError`** |
| **[v6.4.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.4.0) (Radiance `2.4.1`, Dual-`gfx1201` PCIe & Warm-Ckpt)** | `17a5d6c` | **`53.88` `l4k tg2` (`+9.47%`), `50.30` `l16k tg1` (`+10.45%`), `52.20` `l64k tg2` (cold); `57.22` `l16k tg2` (warm-ckpt)** | **`23.53` tok/s** agg / `23.91` mean (**`141.30 ms/blk` w**, `147.44` unwt, **`73.14%`** acc, `3.32 tok/blk`) | **`2,322.0 / 4,819.6`** cold `l64k pp1/pp2`; **`556,747.8` `l64k pp2` / `185,258.0` `l16k pp2`** (`0.1 s` warm-ckpt) | **3,722 base + 39 bonus (`3,761` restored) + 436 loan (`4,197` dec) + `99.84%` N1 Engram** | **0/30 BOS + Func 3/3 + DRY 3/3 + probe + Elastic `bonus_span` 12 GiB (`3,761` full restore) PASS** | **17/17 GPU+CPU CTest (`31.87 s`) + 37,278 ELF (`0` spills/ISA leaks) + `0` `hipError`** |
| **[v6.5.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.5.0) (Dual-`gfx1201` Fixes, N1 `2 MiB` THP Engram & DSpark/PP Recovery)** | `d6dacc8` | **`54.89` `l64k tg2` (`+5.15%`), `54.18` `l16k tg2` (`+23.53%`), `53.32` `l4k tg2` (`62.40` no-elastic), `45.59` `code_edit`** | **`24.87` tok/s** agg / `25.54` mean (**`128.69 ms/blk` w `-8.92%`**, `136.81` unwt `-7.21%`, `71.18%` acc, `3.091 drf/blk`) | **`2,452.1 / 5,100.7`** cold `l64k pp1/pp2` (**new cold record**); **`588,544.7` `l64k pp2`** (`0.1 s` warm-ckpt) | **3,711 base + 48 bonus (`3,759`) + 436 loan (`4,195` dec) + `100.0%` N1 `PackedThp` Engram (`188.83 GiB`)** | **0/30 BOS + Func 3/3 + DRY 3/3 + probe + Elastic 12 GiB (`3,759` restore) + DSML `#1020` + Tok `#1082` PASS** | **Rust + 6/6 CPU (`0.10 s`) + 18/18 GPU+CPU CTest (`39.62 s`) + `0` spills/ISA leaks (`b96: 60`) + `KFD=4.625 s` (`0` `hipError`)** |
| **[v6.6.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.6.0) (Native Selective `AFF_MXFP4`)** | `a33f301` | **`q2p875q4`: `56.18` `l4k`, `52.29` `l16k`, `48.64` `l64k`, `46.67` `code_edit` (`52.3–56.2` speed-first); `mxfp4mix`: `44.91` `l4k`, `39.05` `l16k`, `44.98` `l64k`, `38.65` `code_edit` (`39.1–45.0` quality-first, `1.9696` PPL)** | **`q2p875q4`: `42.33 s` (`125.24 ms/blk`, `68.33%` acc); `mxfp4mix`: `48.81 s` (`155.94 ms/blk`, `69.77%` acc)** | **`q2p875q4`: `2,442.2 / 5,096.0` `l64k`; `mxfp4mix`: `2,302.1 / 4,812.6` `l64k`** | **`q2`: `3,700+52` (`436` loan); `mxfp4mix`: `3,279+46` (`294` loan), `N0=100.0%`; `mxfp4all`: `2,498+36` (`N0=95.42%`)** | **0/30 BOS + Func 3/3 + DRY 3/3 + probe + Elastic `3,325`/`2,534` restore + `--kl-eval` (`1.9696` PPL, `-18.7%` tail KL) PASS** | **Rust offline + 6/6 CPU + 19/19 GPU+CPU CTest (`test_mxfp4_kernels` + `check_heterogeneous_mxfp4_demand_and_elastic`) + `0` spills/ISA leaks + `0` `hipError`** |
| **[v6.7.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.7.0) (Selective MXFP4 Speedup)** | `a1afeba` | **`mxfp4mix`: `47.04` warm-ckpt `l4k` (`+4.7%`), `39.67` ckpt `l16k`, `43.04` `l64k tg1` (`+5.1%`), `39.73` `l16k tg1` (`+14.2%`), `26.20/39.15` `code_edit` (`+15.7%/+1.3%`), `1.9685` PPL; `q2`: `54.80` `l4k`, `56.01` `l16k tg1`, `21.72` `p4k` (`+21.3%`)** | **`mxfp4mix`: `47.29 s` (`135.50 ms/blk`, `-13.11%`, `71.35%` acc, `21.65 tok/s`)** | **`mxfp4mix`: `2,336.2 / 4,864.0` `l64k` (`+1.5% / +1.1%`), `121,881.8` (`0.1 s`) warm `l16k pp2`, `32,079.4` (`0.1 s`) `l4k pp2`; `q2`: `2,288.1 / 2,382.5` `l16k`** | **`mxfp4mix`: `3,275+52` (`412` loan, `1,404.0 MiB/card`, `+40.1%`), `N0=100%`; `q2`: `3,694+59` (`464` loan, `1,410.2 MiB/card`), `N0=100%`** | **0/30 BOS + Func 3/3 + DRY 3/3 + probe + Elastic `3,327==3,327` restore + `--kl-eval` (`1.968476` PPL) PASS** | **121/121 Rust offline + 6/6 CPU (`0.11s`) + 19/19 GPU+CPU CTest (`60.89s`) + `43,851` ELF (`0` spills/`0` ISA leaks) + `0` `hipError`** |

### Wave 3 / Wave 4 Long-Context Sparse Indexer (`v5.0.0`)

Measured across deep sequence lengths with the RDNA 4 sparse indexer (`AFF_SPARSE_INDEXER=1`, `index_topk=512`):

| Context Depth | Prompt Tokens | Baseline TTFT (`idx0`) | v5.0.0 TTFT (`idx1`) | Baseline Prefill | v5.0.0 Prefill | Speedup Factor |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **4K** (Pass 1) | 3,810 | 7.7 s | 3.2 s | 496.7 tok/s | 1,186.1 tok/s | **2.39×** |
| **16K** (Pass 1) | 15,163 | 12.9 s | 3.6 s | 1,173.0 tok/s | 4,220.3 tok/s | **3.60×** |
| **64K** (Pass 2) | 60,503 | 40.6 s | 2.8 s | 1,489.8 tok/s | 21,448.9 tok/s | **14.40×** |
| **128K** (Pass 2) | 120,976 | 56.6 s | 4.3 s | 2,137.1 tok/s | 28,092.6 tok/s | **13.15×** |

Cold uncached prefill (`cached_tokens == 0`) sustains **963.66 tok/s @32K** and **990.98 tok/s @64K**.

### Needle-in-a-Haystack & Numerical Parity (`v5.0.0`)

- **Needle-in-a-Haystack (`needle_ab`)**: **4/4 (100%)** retrieval accuracy across 4K, 16K, 64K, and 128K.
- **Reference Attention Parity (`refattn.py`)**: **99.98%** cosine parity against uncompressed dense attention.
- **KL Divergence**: **0.000000 nats** divergence (PPL 2.6057) across 8,184 tokens.
- **Quantization Eval (`quant_eval`)**: **92.50%** accuracy (111/120 items).

---

## Step-by-Step Quickstart: Download & Run via Docker

> **Hardware Prerequisites:** Two AMD Radeon AI PRO R9700 (`gfx1201`, 2 × 32 GiB VRAM) GPUs with ROCm kernel driver (`/dev/kfd`, `/dev/dri`) and **~200 GiB+ system RAM** (see [Minimum RAM Floor](#minimum-ram-floor) and [Minimum CPU Floor](#minimum-cpu-floor)).

### 1. Pull & Tag the Container Image

```sh
docker pull ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:latest
docker tag ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:latest deepseek-affinity:latest
```

### 2. Download Model Weights & Base Tokenizer / Engram Tables

Choose a local directory with sufficient storage (`.aff` container + `.dspark.aff` + `.engram` + base FP8 `tokenizer.json` and Engram n-gram shards), download the artifacts via `hf download` (or `huggingface-cli`), and reassemble the split `.aff` container:

```sh
export AFF_DATA_DIR="${PWD}/deepseek-v41-data"
mkdir -p "${AFF_DATA_DIR}/moonmath-aff" "${AFF_DATA_DIR}/base-fp8" "${AFF_DATA_DIR}/pcache"

# 1) Quantized MoonMath-1017 container parts, DSpark, and Engram index
hf download Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff \
  --local-dir "${AFF_DATA_DIR}/moonmath-aff"

# Verify SHA-256 sums and reassemble model-moonmath-1017.aff (speed-first 2.875 bpw)
(cd "${AFF_DATA_DIR}/moonmath-aff" && sha256sum -c SHA256SUMS.parts && cat model-moonmath-1017.aff.part-* > model-moonmath-1017.aff)

# Or reassemble mxfp4mix (introduced in v6.6.0; works directly in v6.7.0 with no re-download; requires --host-pool-mib 240000 when serving)
# (cd "${AFF_DATA_DIR}/moonmath-aff/mxfp4mix" && sha256sum -c SHA256SUMS.parts && cat model-moonmath-1017-mxfp4mix.aff.part-* > ../model-moonmath-1017-mxfp4mix.aff && (cd .. && sha256sum -c mxfp4mix/SHA256SUM.full))

# 2) Tokenizer and required Engram n-gram tables (+ optional ViT vision shards 00001/00002)
hf download MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored \
  tokenizer.json \
  model-00047-of-00048.safetensors \
  model-00048-of-00048.safetensors \
  model-00001-of-00048.safetensors \
  model-00002-of-00048.safetensors \
  --local-dir "${AFF_DATA_DIR}/base-fp8"
```

> **Notes:**
> - `model-moonmath-1017.engram` is ~507 KiB (`518,148` bytes) by design: it is the Engram index and prime table pointing to the 188.8 GiB MXFP8 tables inside `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`.
> - `model-00001-of-00048.safetensors` and `model-00002-of-00048.safetensors` are optional if you do not need DeepSeek ViT vision.
> - Inside Docker, CLI flags (`-m`, `--engram`, `--engram-tables`, `--tokenizer`) must use container paths (`/data/...`), not host paths (`deploy/run.sh` mounts host directories directly and validates all required files pre-flight).
> - *(If using an older `huggingface_hub` CLI, replace `hf download` with `huggingface-cli download`.)*

### 3. Run the Docker Container

Launch the server on port `8000` with chunked `8192` prefill, NUMA Node 0 pinning (`--cap-add SYS_NICE`), and live Elastic VRAM (`--vram-elastic --vram-segment-mib 512`):

```sh
docker run -d --name deepseek-affinity \
  --security-opt label=disable \
  --cap-add SYS_NICE \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  -e AFF_ENGRAM_WARM=1 -e AFF_SPEC_BACKOFF=2 -e AFF_ADAPTIVE_WIDTH=1 \
  -e AFF_BOUNDED_REPLAY=1 -e AFF_FUSE_HC_TAP=1 \
  -e AFF_CACTUS_DELTA=0.35 -e AFF_CACTUS_CAP_R=0.5 -e AFF_CACTUS_ESCAPE=0.25 \
  -e AFF_RESIDENT_BIAS=0.008 -e AFF_MOE_RECON_TILES=32 -e AFF_PREFETCH_RING=0 \
  -e AFF_NOBUDGET_MAX_TOKENS=24576 -e AFF_THINK_REPLY_RESERVE=4096 \
  -e AFF_THINK_LOOP_REPEATS=3 -e AFF_THINK_FREEZE_BREAKER=1 \
  -e AFF_SPARSE_INDEXER=1 -e AFF_INDEXER_SCORE_BUDGET_MB=36 \
  -e AFF_DRAFT_SKIP_MASKED=1 -e AFF_ATTN_LOOKAHEAD=0 -e AFF_PCACHE_DELTA=1 \
  -p 8000:8000 \
  -v "${AFF_DATA_DIR}:/data" \
  deepseek-affinity:latest \
    -m /data/moonmath-aff/model-moonmath-1017.aff \
    --tokenizer /data/base-fp8/tokenizer.json \
    --host 0.0.0.0 --port 8000 \
    --raw-completions \
    --gpu-headroom-mib 384 \
    --dspark on \
    --dspark-model /data/moonmath-aff/model-moonmath-1017.dspark.aff \
    --engram /data/moonmath-aff/model-moonmath-1017.engram \
    --engram-tables /data/base-fp8 \
    --prefix-cache-dir /data/pcache \
    --prefix-cache-gib 64 \
    --persistent-prefix-cache \
    --kv-size 327680 \
    --kv-commit 262144 \
    --host-pool-mib 200000 --host-pool-reserve-mib 1024 \
    --placement-strategy demand \
    --placement-hysteresis 1.6 --placement-min-gain 3.0 \
    --placement-save /data/moonmath-aff/placement.affprof \
    --prefill-chunk-size 8192 \
    --vram-elastic --vram-segment-mib 512 \
    --default-effort 75 \
    --repeat-penalty 1.1 --repeat-last-n 96 --dry-delta 40 \
    --max-tokens-floor 0
```

### 4. Verify `/health` & Run a Chat Completions Smoke Test

Wait ~88 s for host-pool THP pinning and GPU slab publication (`docker logs -f deepseek-affinity`), then verify health and run a completion request:

```sh
# 1) Check server readiness and VRAM ledger
curl -sS http://127.0.0.1:8000/health

# 2) Run an OpenAI-compatible smoke test
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

---

## Release Highlights (`v4.3` → `v6.7.0`)

- **[`v6.7.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.7.0)** (`a1afeba`, Selective MXFP4 Speedup — **no weight re-download from `v6.6.0`**): Accelerates selective `mxfp4mix` across 12 architectural/kernel upgrades while preserving full backwards compatibility with `v6.6.0` `.aff` files: load-time `[ng][rt_cnt][h32][lane]` WMMA-lane MXFP4 preshuffle (`AFF_MXFP4_PRESHUFFLE=1`, zero-`s_a`/zero-`s_sc` `expert_gemm_mxfp4_ps_wmma_kernel` with `32 B`-pitch LDS swizzle & `waves_per_eu` tuning), native 32-scale MXFP8 Engram GEMM (`AFF_ENGRAM_NATIVE_B32=1`, eliminating double-FP8 requantization & `~24 MiB` `D.e_in` round-trip), halved Engram V-band BF16 P2P (`AFF_ENGRAM_BF16_P2P=1`, `320 -> 160 MiB/8k chunk`), multi-class `vram_loan` + `shrink_comp_scratch_for_decode()` reclaim (`AFF_LOAN_MULTI_CLASS=1`, expanding `mxfp4mix` `294 -> 412` slots / `1,404.0 MiB/card` `+40.1%`, and `q2p875q4` `436 -> 464` slots / `1,410.2 MiB/card`), `AFF_MOVER_SKIP_LOANED=1` + water-filling `(12, 10, 10)` `cls_shadow_` floor + `cooldown=4`, unified phase-split `D.b_y` staging (`AFF_BY_SPLIT_UNIFIED=1`, `AFF_BY_SPLIT_MIN_TOK=2048`), two-stage deferred prefill `pcache` checkpointing (`AFF_PCACHE_DEFER_CKPT=1`, `8.3 MiB` rolling snapshot in `5.3–6.6 ms`, zero `ttft1` stall), `256`-slot async router ring (`AFF_ROUTE_ASYNC_RING=1`), `AFF_SHEXP_PRESERVE_Q8=1`, `AFF_SMALL_M_BF16_GEMM=1`, `AFF_PREFILL_AR_LIVE_CLAMP=1`, `AFF_FLASH_SKIP_MASKED=1` + `AFF_RES_MALL_MULTI=1` + `kv_norm_commit_fp8r_coalesced_kernel` (`n>=1`) + `AFF_MARKOV_W1_STAGE=1` + asymmetric `update_cost_ema` slope preservation. Cuts DSpark `suite_c` block latency **`-13.11%`** (`155.94 -> 135.50 ms/blk`, `47.29 s`, `71.35%` acc), lifts `code_edit` **`tg1 +15.72%`** (`26.20` / `39.15`) and `l16k tg1` **`+14.17%`** (`39.73`), advances `l64k` (`2,336.2 / 4,864.0` `pp`, `43.04` `tg1`), lowers `--kl-eval` perplexity (`1.969608 -> 1.968476` PPL), delivers **`0.1 s` (`121,881.8 tok/s`) warm `l16k` TTFT** and **`47.04 tok/s` warm `l4k tg2`** (`ckpt=1`), lifts `q2p875q4` `p4k tg1/tg2` **`+17.0% / +21.3%`**, and passes **`121/121` Cargo release tests**, `6/6` CPU (`0.11 s`), **`19/19` GPU+CPU CTests (`60.89 s`)**, `43,851` `gfx1201` kernels (`0` spills), `0` AVX leaks (`12` targets), elastic `3,327 == 3,327`, `30/30` BOS (`0` hits), `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, and `0` `hipError`. See [`docs/v6.7.0-mxfp4-speedup-benchmark.md`](docs/v6.7.0-mxfp4-speedup-benchmark.md).

- **[`v6.6.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.6.0)** (`a33f301`, Native Selective `AFF_MXFP4`): Adds native lossless `AFF_MXFP4` (`4.25 bpw` E2M1 + UE8M0) selective per-layer and per-matrix (`gate`/`up`/`down`) routed-expert support across container format, Rust/C++ loaders, AVX/scalar CPU dispatch, zero-spill RDNA 4 `gfx1201` WMMA kernels (`expert_gemm_mxfp4_wmma_kernel`), TP=2 sharding, heterogeneous 3-size-class `StaticPlacement` (`12,738,560` / `14,757,888` / `18,800,640` B), variable-stride `HostExpertPool`, and `aff-quantize`/`aff-info`/`aff-fp8check`/`aff-exphash`; hardens `pick_demand_same_class()` (`hysteresis` + `min_gain` + single-pass scan), strict paired `pool_full_` moves + elastic grow shadow-slot replenishment (`3,325 == 3,325` and `2,534 == 2,534`), and Q2 DSpark `__codebook` loading (`dspark_cb`) for pure-MXFP4 targets. In 3-arm dual-R9700 benchmarks (`q2p875q4` vs `mxfp4mix` vs `mxfp4all`), **`mxfp4mix`** (`L24-30,32` full MXFP4 + `L15,20,23,31,33,37,39` down MXFP4, `+12.3%` avg shard, `N0=100.0%`) delivers the best perplexity (**`1.9696`** vs `1.9722` `q2` / `1.9893` `mxfp4all`), **`-18.7%` lower `p95_top64_kl`** (`0.048980` vs `0.060257`), highest DSpark acceptance (**`69.77%`**, `155.94 ms/blk`), and **`39.1–45.0 tok/s`** decode (`l16k`/`l64k` `tg2`) as the recommended **quality-first MXFP4 artifact**, while **`q2p875q4`** remains the **speed-first artifact** (`52.3–56.2 tok/s` `l16k`/`l4k` `tg2`, `5,096.0` `l64k pp2`, `125.24 ms/blk` DSpark). Passes offline Rust workspace release tests, `6/6` CPU CTests, **`19/19` GPU+CPU CTests (`test_mxfp4_kernels` + `check_heterogeneous_mxfp4_demand_and_elastic`)**, `0` ELF spills / `0` flash2 violations / `0` AVX leaks (`12` targets), `30/30` `BOS` (`0` hits), `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, and `0` `hipError`. See [`docs/v6.6.0-mxfp4-selective-benchmark.md`](docs/v6.6.0-mxfp4-selective-benchmark.md).

- **[`v6.5.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.5.0)** (`d6dacc8`, Dual-`gfx1201` Architectural Fixes, NUMA-1 `2 MiB` THP Engram & DSpark/Prefill Recovery): Resolves the two remaining dual-`gfx1201` architectural design errors—**Ghost Dual-Stream MoE Split** (`AFF_MOE_UNIFIED_STREAM=1`, collapsing `8` buckets / `2` streams into `4` unified buckets on `D.stream` to remove `320` cross-stream `BARRIER_AND` packets/pass + `AFF_MOE_INTERLEAVE_RANKS=1`) and **Compute-Queue Prefetch Flood & Uncached `ld_nt` Pooled Reads** (`AFF_POOLED_MALL_MULTI=1`, `kExpertTileCachePooledBit` `0x80000000u` -> `184` VGPRs / `Occ=4` / `0` spills + bounded `O(P)` `moe_prefetch_pack_hip` `16` blocks); recovers `v6.4.0` cold `pp` (`AFF_EXPERT_HALFTR_DEDUP=0`, `AFF_PREF_BY_SPLIT_PHASE=0`, `tp_allreduce` `s_sleep(1)` `z > 1`) and `step_c` DSpark (range-selective `engram_impl`/`draft_proj` reclaim via `b_q_reclaimed_hi`/`b_qtm_reclaimed_hi`/`b_y_reclaimed_hi`, `AFF_LOAN_BURST_ADMIT=1`/`STRIDE=8` with `kCandRefreshTicks=256`, `AFF_TP_AR_NARROW_BLK=32`/`16`, `AFF_TP_AR_FP8_VEC4=1` `uint4` 16B P2P BAR stores, `OutBf16` `batch_head_sample` `peer_bf16` + `hs_bf16` ordering fix `bcd750e`, unconditional `cost_ema[]` calibration + `seeded_next_pos`, `AFF_DRAFT_ATTN_SPLIT=1`, Markov scalar `first_id`, `AFF_IDX_FULL_BQ=1`, `nt_kv` up to `n<=16`); replaces file-backed `mmap` Engram with `100.0%` NUMA-1 `MPOL_BIND` `2 MiB` THP `PackedThp` (`AFF_ENGRAM_THP_PACK=1`, `188.83 GiB` packed in `42.07 s` across 8 NUMA-1 threads, `0` legacy file mmap, `AnonHugePages=371.18 GiB`, `-53%` KFD teardown `4.625–4.650 s`); and lands `Luce-Org/lucebox` `#1068`, `DS41.md` `mlock2` `64 GiB` headroom guard (`AFF_POOL_MLOCK`/`AFF_ENGRAM_MLOCK`), `#1020`, and `#1082`. Reaches a **new cold `l64k` record (`2,452.1 / 5,100.7` `pp`, `49.25 / 54.89` `tg`)**, **`588,544.7` `l64k pp2` (`0.1 s`)** warm-ckpt, **`62.40` no-elastic `l4k tg2`**, **`54.18` `l16k tg2` (`+23.53%`)**, **`24.87 tok/s` (`128.69 ms/blk`, `-8.92%`) `step_c`**, **`18/18` GPU+CPU CTests (`39.62 s`, incl. `test_v650_kernels` `5/5`)**, `audit_elf.py` (`0` spills/flash2 violations, `buffer_load_b96: 60`), `0` AVX leaks (`12` targets), `0/30` `BOS`, `func_verify 3/3`, `DRY 3/3`, `probe_bug567`, and `0` `hipError`. See [`docs/v6.5.0-design-engram-dspark-benchmark.md`](docs/v6.5.0-design-engram-dspark-benchmark.md).

- **[`v6.4.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.4.0)** (`17a5d6c`, Radiance `2.4.1` Backports, Dual-`gfx1201` PCIe & Warm-Ckpt): Verifies clean-room StillDeadcode Affinity provenance (`100%` parity with `upstream/main` `511e25b` and `neuromaniac/{main,v4-fixes,v41}`); ports Radiance `2.4.1` (`fe12b49a61`) improvements—`#646` (`AFF_PREFILL_FREEZE_PLC=1`), `#673` (`AFF_PCACHE_PREFILL_CKPT=1` default-ON prefill/history-end pcache checkpointing), elastic `/v1/vram` `bonus_span` + residency map + `ExpertHeat::set_tier_no_cooldown()` + `act_tail_` drain + atomic `plc_` publish, `#675` logit-space radix `top_k` + `b24` LDS compaction + bitonic sort (`sampler_gpu.hip`), and `a8c8066d` `mlock2(MLOCK_ONFAULT)` opt-in (`AFF_POOL_MLOCK=0`)—while reverting `NT=8` `af_all` (`182` VGPR) and `flash_kernel` `waves_per_eu` (`135` VGPR) in `rc5` to restore full occupancy (`128..210` VGPRs); and lands 4 dual-`gfx1201` root-complex fixes (`kHalfTrDedup` + `AFF_PREF_BY_SPLIT_PHASE=1` + `AFF_RES_TILE128_MIN=512`, range-selective `reclaim_vram_loan_used` with `kCacheTop=256` / `BURST=2` / `STRIDE=4` / `YIELD_PRIMARY=1`, `64 MiB` `e_stage_buf[2]` double-buffering + `q8_tail_src` + `lo <= 16` / `live >= 64` Engram gates, and `AFF_TP_AR_NARROW_BLK=16` + `s_sleep(1)`). Reaches **`53.88` `l4k tg2` (`+9.47%`)** & **`50.30` `l16k tg1` (`+10.45%`)** cold, **`556,747.8` `l64k pp2` (`0.1 s`)** & **`57.22` `l16k tg2`** default warm-ckpt, **`23.53 tok/s` (`141.30 ms/blk`, `73.14%` acc)** `step_c`, full **`3,761`** primary+bonus elastic restore (`84.604 s` Wave 4B startup, `100.0%` N0 `HostExpertPool`, `99.84%` N1 Engram), **`17/17` GPU+CPU CTests (`31.87 s`)**, `37,278` `gfx1201` ELF kernels (`0` spills/ISA leaks), `0/30` `BOS`, `func_verify 3/3`, `DRY 3/3`, `probe_bug567`, and `0` `hipError`. See [`docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md`](docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md).

- **[`v6.3.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.3.0)** (`d7520e2`, PCIe Prefill `D.b_y` Staging, `L20` Split, Wide DSpark & NUMA-1 Engram): Fixes `vram_loan_reclaimed_` state tracking (`src/gpu/dense_gpu.{h,hip}`) so `D.b_y` loan bounds clear reliably on prefill entry, unlocking `AFF_PREF_BY_STAGE=1` (`AFF_PREF_BY_MIN_TOK=129`, staging hot pooled experts into `D.b_y` via `moe_pref_arena()`) and wide `step=128` DSpark seeding (`draft_proj`/`draft_kv` with `K_SPEC_TOK` fallback); splits `L20` `replay_cut` attention (`batch_attn_kv_tail`, `batch_attn_q_only`, `batch_slice_tail(..., skip_q=true)`) to eliminate dead 64-head Q and `21×` redundant `kv_commit` ring overwrites; adds `quant_act_tail`, `begin_ids_uva` (`AFF_BEGIN_IDS_UVA=1`), and device-side `last_tok_head`; adds cpuset-aware NUMA-1 Engram pinning (`init_process_cpuset`, `numa1_cpu_count`, `pin_thread_numa1`, `--cpuset-cpus=0-95` warming **`188.83 GiB` in `111.14–115.80 s`** at `99.84% / 99.84%` N1 residency while keeping `HostExpertPool` **`100.0%` Node 0**); and lands `PingPongPrefill` (`AFF_GEMM_PREFILL_PP=1`) + `float4` split-K reduction in `batch_kernels.hip` plus `AFF_TP_AR_SPILL_INPLACE=1` in `tp_allreduce.hip` (verifying all 4 `/btw` design errors). Reaches **`2,419.1 / 5,031.0 tok/s` `l64k pp1/pp2` (`+10.90% / +11.76%`)**, **`2,245.2 / 2,314.6` `l16k pp1/pp2` (`+9.42% / +9.44%`)**, **`1,078.9 / 1,254.9` `l4k pp1/pp2`**, **`1,440.9 / 1,541.4` `code_edit pp1/pp2` (`+15.50% / +11.84%`)**, **`50.41 / 53.20` `l64k tg1/tg2` (`+3.19% / +3.00%`)**, and **`126.10 ms/blk` weighted (`-6.94%`) / `134.99 ms/blk` unweighted (`-4.88%`)** `step_c` (`72.04%` acc), passing Rust release tests, `6/6` offline CPU CTests (`0.10 s`), **`16/16` GPU+CPU container CTests (`30.31 s`)**, `37,207` `gfx1201` ELF kernels (`0` spills/ISA leaks), **`0/30`** `BOS`, `DRY 3/3`, `func_verify`, `probe_bug567`, live `/v1/vram` shrink/regrow, and `0` `hipError`. See [`docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md`](docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md).

- **[`v6.2.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.2.0)** (Holistic Engine, Engram NUMA-1 & `aff-proxy`): Eliminates duplicate C++ `AffReader`/`AffCodebook`/`HostExpertPool` ownership via borrowed Rust view APIs (`init_with_views`, `set_host_pool_view`, `engine_init_view`), parallelizes NUMA-1 Engram table warming across 8 scoped workers (`mbind(..., 1)` + `set_thread_mempolicy_preferred(1)` + `MADV_WILLNEED` + 4 KiB touch across `64 MiB` chunks, warming **`188.83 GiB` in `158.55 s`** and lifting Node-1 residency to **`97.46%` (`model-00047`) / `99.84%` (`model-00048`)** with `0` Node-0 eviction), adds half-depth `aff-pcache::publish()` flush overlap (**`-24.6%` publish latency**, `22.4 ms → 16.9 ms`), fixes `<128`-row FP8 scale rounding/`hipMemcpy2D` height in `dense_gpu.hip` and `tp_parts_` formatting in `static_placement.hip` while removing unstable `AFF_ENGRAM_P2P_BF16` and A/B-rejecting regressing opt-in flags, and adds multithreaded Rust TCP cutover proxy `aff-proxy`. Reaches **`979.7 / 55.48 tok/s` `l4k pp1/tg2` (`+10.12% / +16.29%`)**, **`1,247.5 / 45.78` `code_edit pp1/tg2` (`+12.86% / +0.20%`)**, **`2,052.0 / 2,114.9` `l16k pp1/pp2`**, **`2,181.3 / 4,501.7` `l64k pp1/pp2`**, and **`135.50 ms/blk` weighted (`-1.82%`) / `141.92 ms/blk` unweighted (`-2.51%`)** `step_c`, passing **`100/100`** Rust workspace tests, **`16/16`** container CTests (`27.62 s`), `36,800` `gfx1201` kernels (`0` spills/ISA leaks), **`0/30`** `BOS`, `DRY 3/3`, `func_verify`, `probe_bug567`, live `/v1/vram` shrink/regrow, and `0` `hipError`. See [`docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md`](docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md).

- **[`v6.1.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.1.0)** (`a74d794`, `gfx1201` Cache / Coalescing & Rust Opt): Closes the `v6.0.0` vs `v5.13.0` forensics (confirming `--vram-elastic` placement trajectory accounted for `l4k tg2` variance—`52.98` no-elastic vs `53.21` `v5.13.0`, `-0.4%`—while Rust hot-path optimizations cut matched `step_c` to **`138.01 ms/blk` block-weighted**), retains 100% of `gfx1201` kernels in HIP C++ after evaluating `amdgcn`/SPIR-V Rust GPU toolchains, consolidates repository forks onto `main`, and lands `H1`–`H5` (`engram_gate_{partial,apply,tok_wide}` Wave32 coalescing + `D.eng`/`D.eng_dec` split, `router_topk_v2_prefill` `[32][33]` LDS transpose, hot-path `getenv` caching, `moe_plan` `43,524 B` LDS aliasing, per-worker `hipStreamNonBlocking` H2D) and `R1`–`R2` (`spec_decode` early-exit/tail slice/`dspark_confidence_slice`, NUMA0 `aff-engram` threads, `lto = "thin"`, batched `aff_gpu_placement_batch_ptrs`, pipelined `aff-pcache::publish`, strict `2 MiB` THP `mmap`). Reaches **`2,162.6 / 4,476.6 tok/s` `l64k pp1/pp2` (`+4.3% / +0.9%`)**, **`54.58 / 52.55 tok/s` `l64k tg1/tg2` (`+5.0% / +0.4%`)**, **`2,109.7` `l16k pp2`**, **`1,379.9 / 45.69` `code_edit pp2/tg2`**, **`25.20 tok/s` (`138.01 ms/blk`) `step_c`**, **`86.663 s` startup**, and **`3.589 s` KFD release**, passing **`90/90`** Rust tests, `7/7` dual-ISA CPU CTests, `0` ISA/ELF issues (`36,604` kernels), **`16/16`** container CTests (`13` GPU + `3` CPU), `DRY 3/3`, `probe_bug567`, live `/v1/vram` shrink/regrow, `pcache` (`0644`, `fp=0x733de762fee543e6`, `10.6/22.4 ms`), and **`0/30` `BOS`**. See [`docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md`](docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md).

- **[`v6.0.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.0.0)** (`d63a173`, Rust Rewrite): Rewrites the host runtime, OpenAI HTTP/SSE server, `RIDX` prefix cache, BPE tokenizer, chat/DSML encoder, speculative SAM/DRY/Cactus/`ThinkingBudget` stack, ViT, quantization, placement controller, `affinity` binary, and all 7 `aff-*` utilities into a **19-crate multithreaded Rust workspace** linked against **`14` `gfx1201` HIP code objects (`36,464` kernels, `-ffp-contract=off`)** over a typed C ABI (`src/gpu/aff_gpu_capi.{h,hip}`), retiring 43 superseded C++ files (`-28,575` LOC) and 42 dead GPU symbols. Delivers **`13.2×` faster deterministic `aff-quantize`** (`5.162 s` vs `68.316 s`, byte-identical SHA-256), **`4,434.8 tok/s` `l64k pp2`** (`2,073.2` `pp1`), **`52.57 tok/s` `l16k tg2` (`+11.7%`)**, **`25.13 tok/s` `step_c` (`73.95%` acc)**, **`3.805 s` KFD release** (`-22.5%`), **`88/88`** Rust release tests + **`16/16` container CTests (`13` GPU + `3` CPU)**, `0` ISA/ELF issues, live `/v1/vram` elastic resize (`~24.2 GiB`), intact `fp=0x733de762fee543e6` prefix cache, and **`0/30` `BOS` stress**. See [`docs/v6.0.0-rust-engine-rewrite-benchmark.md`](docs/v6.0.0-rust-engine-rewrite-benchmark.md).

- **[`v5.13.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.13.0)** (`06f6074`, Wave 16): Unlocks `--prefill-chunk-size 8192` as the hardware-verified auto default (`min_free >= 24 GiB`, clamping `> 8192` after measuring RDNA 4's `65,548 > 65,536 B` LDS ceiling at `10240`), expands dynamic **`AFF_VRAM_LOAN=1`** from `108` (`328.2 MiB/card`) to **`436` slots (`1,325.1 MiB/card`)** across narrowed `b_hc*`/`b_norm`/`b_block`/`b_qtm`/`ext_ba8_narrow` guards + new `D.b_y` tail reclamation (**`4,211` total effective decode experts** = `3,775 + 436`), enables **`AFF_PREFILL_FUSE_MULTI=1` (`MTW=2`)**, `batch_hc_post_tap()` FP8 AR hyper-connection expansion, `moe_plan` overflow frequency ranking, and `batch_gemm_fp8_grouped_b32` **`waves_per_eu(12, 12)`**, and adds runtime chunked **Elastic VRAM** (`--vram-elastic`, `--vram-segment-mib 512`, `POST /v1/vram`, `GET /health` `vram_elastic`, `amdgpu` TTM settle poll, `409 model_busy`, freeing **`~24.2 GiB` VRAM** live at `reserve_mib=12000` and restoring `3,732/3,732` symmetric slots on regrow). Drives **`l64k pp2` `4,430.9 tok/s` (`+31.04%`)**, **`l64k pp1` `2,050.0` (`+22.21%`)**, **`l16k pp1` `1,971.5` (`+21.09%`)**, **`code_edit pp1` `1,228.5` (`+34.54%`)**, **`l4k pp1` `918.2` (`+9.14%`)**, **`p4k tg2` `19.89` (`+10.13%`)**, **`53.41` `l64k tg2` / `53.21` `l4k tg2`**, and **`25.05 tok/s` (`129.23 ms/blk`)** `step_c`, passing **`0/30` `BOS` stress**, `func_pass=true`, `DRY 3/3`, `probe_all_pass`, `N0=100.0000%`, `kfd_queues=6`, `12/12` CPU `ctest` (`avx` & `portable`), `0` ISA leaks, `36,692` ELF kernels (`0` new spills), and **`10/10` GPU suites PASS** (`test_v513_kernels` elastic/mover/loan/multi-GEMM/`moe_plan`/`batch_hc_post_tap` all green, `0` `hipError`). See [`docs/v5.13.0-prefill-elastic-vram-benchmark.md`](docs/v5.13.0-prefill-elastic-vram-benchmark.md).

- **[`v5.12.1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.1)** (`417da69`, Hotfix): Eliminates live `v5.12.0` spurious `<｜begin▁of▁sentence｜>` (`token 0`) emissions by making `DenseGpu::engram_grow()` mode-aware (`e_narrow` compacts decode Engram into `[0..2.31 MiB)` below the `64 MiB` guard), reclaiming loans before wide Engram, clamping `ensure_comp_scratch()` / `idx_grow()` / `batch_head_sample()` against `[b_q_loan_lo, b_q_loan_hi)` with runtime overlap guards (`overlaps_bq_loan()`), deferring `loan_free_expert_on_promote()` quarantine until after `engine_retire()`'s `flush()`, keeping `ls.copying` intact mid-DMA, syncing `cst` on any active loan state in `reclaim_vram_loan()`, and yielding background loan admissions when primary `Copying` moves or `free_slab < shadow_slots_/2` occur. Passes `0/30` `BOS` stress (`11,092`-tok prefill + `11,520` `temp=1.0` decode tokens), `starved 4 slab` (`76,000` ticks), **`58.72 tok/s` `l16k tg2`**, **`56.87 tok/s` `l64k tg2`**, **`54.88 tok/s` `l4k tg2`**, **`3,381.3 tok/s` `l64k pp2`**, **`127.40 ms/blk`** `step_c`, `12/12` CPU `ctest` (`avx` & `portable`), `0` ISA leaks, `9/9` GPU binaries (`PASS: DenseGpu vram_loan Engram prefill->decode isolation`), `DRY 3/3`, `probe_bug567`, `func_verify`, `kfd_queues=6`, and `hipError=0`. See [`docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md`](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md).

- **[`v5.12.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.0)** (`fa9267b` verified, Wave 15): Recovers decode throughput (`53.58 tok/s` `l64k tg2`, peaking at **`56.95 tok/s`** in paired `c100_g0_l1`; `53.00 tok/s` `l4k tg2`; `25.68 tok/s` / **`129.02 ms/blk`** 4p `step_c` — beating `v5.4.0` across every metric, while clarifying `56.25 / 54.94` belonged to `v5.8.0`) by root-causing ROCm `#9297`'s `8`-queue penalty under `AFF_HYBRID_CU_FRAC=0.25` and locking unmasked `AFF_HYBRID_CU_FRAC=1.0` (`6` KFD queues, `32/32` WGPs), closes the prefill gap via `StillDeadcode/radiance` `v2.3.0` ports + replay-tail folding + `prefill_chunk=4096` (**`+17.74%..+43.57%`** `pp1` across `4k..64k`, **`3,378.4 tok/s`** strided `l64k pp2`), adds dynamic prefill-tail **`AFF_VRAM_LOAN=1`** (`+108` hot decode expert slots atop `3,919` base experts = **`4,027` effective decode experts**), isolates decode `ext_bydn_`/`ext_ba8_` arenas from loaned slots (`fa9267b`), and adds `split_thinking_fallback()` (`aadd6b4`) for unframed thinking-mode Turn-2 prefix-cache continuity (`12/12` CPU `avx` & `portable`, `0` ISA leaks, `9/9` GPU binaries, `36,588`/`36,606` ELF checks `0` new spills, `DRY 3/3`, `probe_bug567`, `test_b_think_ckpt`, `N0=100%`, `kfd_queues=6`, `hipError=0`). See [`docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md`](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md).

- **[`v5.11.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.11.0)** (`457d252`, Wave 14): Investigates GPU board power headroom below 210 W TBP (confirming 95.4%–97.4% GPU active busy time limited by PCIe Gen3 ×16 hybrid MoE streaming rather than under-dispatched accelerators, while `AFF_DSPARK_PRELOAD=1` spikes GPU0 to `329 W` and drops `l16k tg2` `-33.9%`), introduces a 2 MiB dense weight slab allocator (`AFF_DENSE_WEIGHT_SLAB=1`, `-290 MiB` GPU0 dense VRAM), 2 MiB KV/SplitK trim (`346 -> 338 MiB/card`), and auto-rank router rebalance (`AFF_ROUTER_RANK=auto`, expanding symmetric GPU residency to **`3,948` experts (`3,938` shared + `10` bonus)** vs `3,888 + 58`), adds runtime CPUID multi-ISA dispatch (`Scalar`/`Avx1`/`Avx2`/`Avx512`/`Avx512Vbmi`) defaulting builds to portable **`AFF_CPU_ARCH=avx`** (`0` ISA violations; QEMU `SandyBridge`..`Icelake-Server` + `qemu64` portable), lands `gfx1201` cache tuning (`AFF_LMHEAD_NT=1`, FP8 GEMM tail prefetch fix, `AFF_GEMM_SWIZZLE=8`, `AFF_IDX_SCORE_NT_STORE=1`, `AFF_FLASH_LONGCTX_NT=1`), locks `AFF_DSPARK_PRELOAD=0` / `AFF_LMHEAD_WMMA=0` / `AFF_DRAFT_KV_FP8_WMMA=0` opt-in after 5-arm ablation, and fixes forced think-close prefix-cache checkpoints across Turn-2 BPE boundaries (`</think>\n\n`, `test_thinking_budget`). Reaches **`60.78 tok/s` `l16k tg2` (`+9.06%`)**, **`51.51 tok/s` `l4k tg2`**, **`48.13 tok/s` `code_edit` (`95.1%` acc, `25` blk)**, and **`25.04 tok/s` `step_c` (`+6.15%`)**, passing `12/12` CPU `ctest` (`avx` & `portable`), `8/8` GPU suites, `32,476` `gfx1201` ELF checks (`0` new spills), `DRY 3/3`, `probe_bug567`, `test_b_think_ckpt`, `N0=100%`, and live `:8000` cutover (`3,948` experts). See [`docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md`](docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md).

- **[`v5.10.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.10.0)** (`e0ac5c3`, Wave 13): Verifies and lands the ephemeral `/btw` KV storage audit (`AFF_LAZY_BKV=1`, `AFF_KV_ALIGN_COMMIT=1`, `AFF_KV_SKIP_DEAD_NCOMP=1`, `AFF_KV_COMMIT_COALESCED=1`, `AFF_FUSE_IDX_Q=1`, `AFF_ALIAS_BG=1`, `AFF_ALIAS_BDX=1`), cherry-picks compatible `StillDeadcode/radiance` `v2.2` optimizations (`idx_block_max_b8_kernel` + 11-bit radix top-k, multi-tok indexer candidates, split Flash v2, double-buffered prefix-cache restore `AFF_PCACHE_PIPELINE=1`, `AFF_DRAFT_ADAPTIVE_Q1=1`, `AFF_MARKOV_EXACT_PRUNE=1`, `AFF_ENGRAM_SPLIT_GATE=1` cutting 40–45 MiB/tile P2P), rejects negative-EV `IQ8R`/`IQR-V4` conversion (keeping `2.875-bpw` experts + native `gfx1201` FP8 WMMA), and proves `384/384` all-VRAM DSpark optimal over host-pooled streaming (`--dspark-vram-experts N` opt-in). Reclaims `prefill arena` (`654 -> 592 MiB/card`) + `compressor+indexer` (`112 -> 102 MiB/card`), expands GPU residency to **`3,946` live experts (`+12`)**, lifts paired FAST **`l16k tg2` to `57.91 tok/s` (`+5.68%`)**, **`l4k tg2` to `50.42 tok/s` (`+2.15%`)**, cuts **4-prompt DSpark latency to `133.72 ms/blk` (`-8.25 ms/blk`, `73.98%` acc)**, locks `AFF_POOL_MLOCK=0` & `AFF_FUSE_WOA_Q8=0` opt-in, and passes `18/18` offline `ctest`, `7/7` container GPU binaries, and `31,392` `gfx1201` ELF checks.
- **[`v5.9.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.9.0)** (`e41f0c5`): Wave 12 audits all PCIe Gen3 ×16, peer barriers, GDDR6, and L0/L1/L2/MALL/LDS data transfers (confirming `model-moonmath-1017.aff` entropy `7.996 bits/byte` / `0.41%` zeros makes wire compression negative-EV vs zero-copy UVA while VRAM reclamation cuts PCIe transfers directly), shrinks dense/draft/prefill/indexer VRAM by **`~518–520 MiB/card`** (`dense` `-144`, `draft dense` `-38`, `prefill arena` `908 -> 654`, `compressor+indexer` `218 -> 112`) to expand live GPU-resident MoE slots by **`+121` (`3,813 -> 3,934`: `3,864` shared `25.2%` + `70` Card-1 bonus `425.5 MiB`)** at `[355, 356]` MiB free VRAM (`[339, 332]` post-smoke), reverses the `v5.8.0` `code_edit` regression (**`46.43 tok/s` `tg2`**, `+3.06%` vs `v5.8.0` `45.05`, `+1.95%` vs `v5.7.0` `45.54`, **`95.1%` acc / `10.24 tok/blk` / `25` blk**), lifts **`step_c` to `23.16 tok/s` (`+3.30%`)**, **`l16k tg1` (`+9.18%`)**, **`p4k tg2` (`+5.63%`)**, and hits a new **`l64k pp2` record at `2,716.2 tok/s` (`+2.11%`)**. Empirical Wave 5b 4-arm ablation locks `{AFF_GFX12_CACHE_HINTS, AFF_FP8_GEMM_V2, AFF_EXPERT_DECODE_V2, AFF_TP_AR_FIXED_TOK}` opt-in OFF (`=0`) and caps `sfx_burst_max` at `sfx_max` (`12`). Passes `ldd` (`0` missing), **`33/33` `-ffp-contract=off`**, **`11/11` CPU `ctest` (`0.48 s`, `test_suffix_draft 17/17`)**, **`29,585` audited ELF kernels (`0` new scratch/VGPR spill, `0` flash2 violations)**, **`5/5` default + `3/3` OFF GPU suites**, `DRY 3/3`, `probe_bug567`, `N0=100%`, `3.548 s` KFD release, `pcache fp=0x733de762fee543e6`, and live `:8000` smoke `'391'`. See [`docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md`](docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md).

- **[`v5.8.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.8.0)** (`ecfb36d`): Wave 11 combines GPU VRAM arena and gather-only indexer compaction, AMDGCN pure-LDS/DPP16 primitives, Rust static-library acceleration (`libaff_rust_accel.a`), Skylake-SP AVX2/C++20 host paths, and empirical `gfx1201` L2/MALL cache tuning (`b071d49`..`ecfb36d`): shrinks `prefill arena` (`1,100 -> 908 MiB/card`) and `compressor + indexer` (`442 -> 218 MiB/card`) to expand live GPU-resident MoE capacity by **`+95` (`3,718 -> 3,813`: `3,723` shared + `90` Card-1 bonus `547.1 MiB`)** at `[356, 357]` MiB free VRAM (`[347, 340]` post-smoke), and hits new decode records across every depth: **`56.25 tok/s` `l64k tg2` (`+12.12%` vs `v5.7.0`)**, **`54.94 tok/s` `l4k tg2` (`+8.64%`)**, **`52.77 tok/s` `l16k tg2` (`+19.09%`)**, **`1,440.2 / 2,660.0 tok/s` `l64k pp1/pp2` (`+1.98% / +2.53%`)**, and **`22.42 tok/s` / `138.70 ms/blk` `step_c` (`+8.31%`)**. Empirical ablation keeps `AFF_DENSE_NT_LOAD=0` (preserving `gfx1201` 64 MiB MALL + 8 MiB L2 reuse) and `AFF_BONUS_D2D=0` (pinning Card-1 bonus shards statically) opt-in OFF. Passes `ldd` (`0` missing), **`33/33` `-ffp-contract=off`**, **`11/11` CPU `ctest` (`0.50 s`)**, **`4,021` AMDGPU ELF kernels (`1,009` in `affinity`, `0` scratch / `0` VGPR spill)**, **`5/5` default + `3/3` OFF + `2/2` opt-in `=1` GPU suites**, `DRY 3/3`, `probe_bug567` `all_pass=true`, `N0=100%`, `0` `hipError`, `3.386 s` KFD release, and live `:8000` smoke `'391'`. See [`docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md`](docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md).

- **[`v5.7.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.7.0)** (`b223f20`): Wave 10B / Wave 2 optimizes DSpark Markov weights/communication, batched FP8 LM-head dispatch, PCIe activation rings, MoE launches, and Flash `Q` staging (`W2-1..W2-9`): maps `mtp_markov_w1` via UVA host RAM (`63.1 MiB`, `0` VRAM/card), row-splits `mtp_markov_w2` as group-128 FP8 (`16.0 MiB/shard` vs `31.6 MiB`), adds P2P spin-reduce (`W2-3`), raises `AFF_LMHEAD_FP8_MAX_T=16` (`W2-4`), outputs BF16 directly into `head_sample` (`W2-6`), compacts `ActRing` with device `act_dev_head_` (`W2-7`), fuses MoE gate+up `grid.z` launches + narrow RMSNorm (`W2-8`), and stages E4M3 `Q` into `flash_kernel` (`W2-9`, cutting `flash_kernel<2>` to `230` VGPRs @ `occ=6`), while locking `W2-5` (`AFF_AR_HC_BF16=0`) opt-in after Phase 2/2B ablation proved target-layer BF16 wire rounding hurt speculation (`req00 0/3`, `step_c 168.52 -> 144.09 ms/blk`). Grows live GPU-resident MoE capacity by **`+19` (`3,699 -> 3,718`)** at `[355, 352]` MiB free VRAM (`362 / 356 MiB` draft dense weights), sets new peaks on **`code_edit` (`45.54 tok/s` `tg2`, `+6.18%` vs paired `v5.6.2`)** and **`l4k` (`50.57 tok/s` clean / `53.79` Phase 2B)**, and improves `l64k` (`1,412.3` `pp1` / `2,594.3` `pp2` / `50.17` `tg2`) and `step_c` (`148.78 ms/blk` clean, `22.13 tok/s` / `144.09 ms/blk` Phase 2B). Passes `ldd` (`0` missing), **`33/33` `-ffp-contract=off`**, **`12/12` offline CPU `ctest`**, **`706` / `705` / `701` AMDGPU ELF kernels (`0` scratch / `0` VGPR spill)**, **`5/5` GPU suites** (Tests 29–31, 15–18) + `2/2` RC1 fallback-OFF, `DRY 3/3`, `probe_bug567` `all_pass=true`, `N0=100%`, `0` `hipError`, `3.565 s` KFD release, and live `:8000` smoke `'391'`. See [`docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md`](docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md).

- **[`v5.6.2`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.2)** (`1676e05`): Wave 10A fixes multi-`n_expert` router bias stride collision (`BUG-1`: `D.b_rbias` no longer overwritten in target L13/L14 by DSpark `n_expert=128`), draft router `mmap` over-read + per-call banding (`BUG-2`), `~DenseGpu()` interior-pointer / `hipHostFree` teardown bugs, dynamic per-block repeat penalty (`BUG-5`: `AFF_REPEAT_PENALTY_DYNAMIC=1`), think-scoped DRY prompt protection (`BUG-6`), and short-scale mantra/novelty `ThinkingBudget` breakers (`BUG-7`: `short_loop` + `short_low_novelty`), while shipping five quick wins: `C4` shared FP8 group-128 LM head (removes `-e AFF_DRAFT_HEAD_INT4=1` from deploy manifests), `C1` `AFF_ROUTER_RANK0_ONLY=1`, `A1` `AFF_AR_FIXED_BLK=32`, `B4` 2-wide `e4m3_decode_pk` + `AFF_DRAFT_ATTN_NHB=2`, and `D1` `AFF_ADAPTIVE_COST_RESCALE=1` (`PCIe #5` / `StageRing::fit` hysteresis withheld after `-2%..-4.6%` prefill/decode checks). Expands live GPU-resident MoE slots by **`+55` (`3,644 -> 3,699`)** at `[354, 354]` MiB free VRAM and reaches **`50.04 tok/s` `l4k tg2`** (`+7.7%` vs `v5.6.1`), **`49.75 tok/s` `l16k tg2`** (`+7.0%`), **`51.52 tok/s` `l64k tg2`** (**`+10.1%`**, `47.79` cold `tg1`, `1,405.8` `pp1` / `2,585.5` `pp2`), **`21.24 tok/s` `p4k tg2`** (`+16.5%`), **`43.75 tok/s` `code_edit tg2`**, and `19.90` clean / `23.48` ablation `step_c`. Passes **`11/11` CPU `ctest`**, **`5/5` GPU suites** (Tests 26–28), **`33/33` `-ffp-contract=off`**, **`673` ELF kernels (`0` scratch / `0` VGPR spill)**, **`9/9` `mqa_attend*` `v_cvt_pk_f32_fp8`**, `N0=100%`, `DRY 3/3`, `BUG-5/6/7` live probes, cross-version `pcache` (`0x733de762fee543e6`), `0` `hipError`, and `3.387 s` KFD release. See [`docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md`](docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md).

- **[`v5.6.1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.1)** (`3f29dbf`, `cfcbb18`): Wave 9.1 adds dynamic DSpark-aware **`SuffixGate`** (`AFF_DRAFT_SUFFIX_DYNAMIC=1`, `AFF_DRAFT_SUFFIX_GAIN=1.05`) in [`src/engine/suffix_draft.h`](src/engine/suffix_draft.h) and [`tools/affinity.cpp`](tools/affinity.cpp), comparing effective suffix utility `(1 + expect * acc_ema) / cost_ema[prop_nd + 1]` against live GPU DSpark, requiring `>= min_match + 2` exact anchor tokens to enter suffix mode (`>= min_match + 1` inside proven streaks), and applying exponential miss cooldown (`2, 4, 8, 16`) when acceptance drops below `max(2, nd/2)`. In 4-arm cold-start NUMA benchmarks (`--default-effort 60`), `v5.6.1` recovers full pure-DSpark reasoning speed (**`23.59 tok/s`** 4-prompt mean, **`3.605 tok/blk`**, **`+19.7%`** vs `v5.6.0`, **`+3.9%`** vs `v5.4.0` FAST) while keeping **`43.51 tok/s` `code_edit`** (`99.6%` acc, **`8.00 tok/blk`**, `+9.8%` vs pure DSpark) and reaching **`46.81 tok/s` `l64k tg2`** (`99.8 ms/blk`) and **`18.23 tok/s` `p4k tg2`**. Preserves **`3,644` resident experts**, **`673` `gfx1201` kernels (`0` scratch / `0` VGPR spill)**, `-ffp-contract=off`, `10/10` `test_suffix_draft` + `11/11` CPU `ctest`, `N0=100%`, and `pcache` `0x733de762fee543e6`. See [`docs/v5.6.1-suffix-gate-benchmark.md`](docs/v5.6.1-suffix-gate-benchmark.md).

- **[`v5.6.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.0)** (`6383b19..1807d6b`): Wave 9 converts remaining hot dense, Engram, attention-output, all-reduce, and target LM head stages onto native `gfx1201` hardware FP8 E4M3 (`F1–F8`), enables NUMA Node 0 `host_pool` page pinning via `--cap-add SYS_NICE` (`47,804,160 / 47,804,160` = `100.0%` on Node 0; `Engram` spills safely to Node 1 at `0.00 pgscank/s`), and sets `--default-effort 75` in deploy manifests: `idx_wq_b` FP8 (`F1`: `AFF_IDX_WQB_FP8=1`), grouped `attn_out_a` direct FP8 (`F2`: `AFF_ATTN_OUT_A_FP8=1`, `b_attn_out` **`-25.2%`**), `mtp_main_proj` FP8 (`F3`: `AFF_MTP_PROJ_FP8=1`), packed TP=2 E4M3 all-reduce (`F4`), raw MXFP8 Engram H2D + on-GPU requant (`F5`: `AFF_ENGRAM_RAW_H2D=1`, `11` VGPRs / `16` occ), group-128 E4M3 target LM head (`F6`: `AFF_LMHEAD_FP8=1` default ON, `320.6 MiB/shard`, `b_mv_host` **`-36.9%`** / host wait **`-86%`**, **`3,644` resident experts**, `+27` vs `v5.5.0`, `+51` vs `v5.4.0`), hardware `e4m3_enc` + `[7.5*2^-9, 8*2^-9)` subnormal carry fix (`F7`), and 2-wide norm-quant + uniform `AFF_O_FP8_QDQ=1` (`F8`). Paired cold-start NUMA-local benchmarks improve `p4k tg2` **`+5.1%`** (`17.21`), `l4k` **`+4.1% pp1` / `+6.8% tg1` / `+3.4% tg2`** (`45.65`), `l16k` **`+3.0% pp1` / `+8.1% tg1` / `+8.4% tg2`** (`43.81`), `l64k` **`+3.6% pp1` / `+2.7% pp2` / `+12.1% tg2`** (`44.47`), `code_edit tg2` **`+3.7%`** (`41.50`), `step_c` 4-prompt DSpark **`+2.0%`** (`19.70`), and `step_d turn4_100k_cached` **`+16.7%`** (`22.74`, `0.914 s` TTFT). Verified **`673` `gfx1201` kernels (`0` scratch, `0` VGPR spill)**, **`15/15` `aff_gpu` & `27/27` `aff_format` `-ffp-contract=off`**, **`16/16` full `ctest` (`11/11` CPU + `5/5` GPU)**, F3/F5/F6/F7 gates, cross-version `pcache` restore (`0x733de762fee543e6`), `--default-effort 75` smoke (`req00=0.43 s`, `25.43 tok/s` math, `16.40 tok/s` tool call, `0` aborts), and `3.105–3.400 s` KFD release. See [`docs/v5.6.0-fp8-e4m3-benchmark.md`](docs/v5.6.0-fp8-e4m3-benchmark.md).

- **[`v5.5.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.5.0)** (`e9279b1..55de363`): Ports seven Radiance Wave 8 optimizations (`R1–R7`) onto `v5.4.0` while keeping target numerics bit-exact (`-ffp-contract=off`, prefix-cache fingerprint `0x733de762fee543e6` preserved): pure-LDS `lds_barrier()` + `s_wait_storecnt`/agent fences (`R1`), register-buffered `RegForm` + early wake store AR (`R3`: `AFF_AR_REG_FORM=1`, `AFF_AR_WAKE_STORE=1`), pre-collapsed AR+V4.1 RMSNorm fusion (`R4`: `AFF_FUSE_AR_RMSNORM=1`), lossless 12.25-bit `bf16x12` target LM head (`R5`: `AFF_LMHEAD_BF16X12=1`, **`3,617` resident experts**, `+24` vs `v5.4.0`), CPU incremental `SuffixDraftIndex` speculative drafter ahead of DSpark (`R6`: `AFF_DRAFT_SUFFIX=1`, `AFF_DRAFT_DEPTH_STOP=1`), and evidence-locked opt-in flags `AFF_TP_AR_CODED=0` (`R2`: `-54.8%` KL vs FP32 at `~2.5%` 64K PP cost) and `AFF_PREFETCH_BESIDE=0` (`R7`: `-15.5%..-33.2%`). Stage B2 paired benchmarks achieve **43.16 tok/s (`+25.5%`)** @ `l4k`, **44.55 tok/s (`+31.9%`)** @ `l16k`, **43.70 tok/s (`+36.2%`)** @ `l64k`, **40.27 tok/s (`+43.1%`)** @ `code_edit`, **`+0.4%` to `+15.3%`** 4-prompt DSpark, and **`+45.9%` `turn3` / `+43.6%` `turn4`** on `80K -> 123K` multi-turn. Verified **`599` `gfx1201` kernels (`0` scratch, `0` VGPR spill)**, **`11/11` CPU `ctest` + `5/5` GPU + fallback-OFF + `64/64` static-placement parity PASS**, `DRY 3/3`, `</think>` `653/653` restored, `64`-block stride verified at `64K`/`80K`, and `3.298 s` KFD release. See [`docs/v5.5.0-radiance-port-benchmark.md`](docs/v5.5.0-radiance-port-benchmark.md).

- **[`v5.4.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.4.0)** (`9f44992..b2ab8d3`): Stabilizes RDNA 4 (`gfx1201`) decode by eliminating the `~17–26 us` per-kernel ROCm/TheRock `#9297` & multi-SE CWSR stall (`GPU_MAX_HW_QUEUES=1` + single-SE 25% contiguous CU mask `0x000000ff`, `8/32 WGPs`, `10` KFD queues vs `16`; `6/6 = 100%` FAST mode), enables zero-D2H immutable full NUMA-0 host pooling (`AFF_POOL_FULL=1`, `0.00 GiB` D2H, **`3,563` resident experts**), upgrades MoE/dense/indexer/TP2/Engram kernels, adds async batched prefix-cache I/O, chunk-aligned `64`-block stride (`33,792` tok) and `</think>` checkpoints, and hardens DRY (`AFF_DRY_GEN_ONLY=1`, `AFF_DRY_RESET_ON_THINK_CLOSE=1`, `dry_min_repeats=4`, prompt-verbatim protection). Paired benchmarks reach **45.81–48.24 tok/s** warm decode (`+6.16%` to `+10.13%` over FAST `v5.3.0`), **`1,409.0 tok/s` (`45.3 s`)** cold `@64K` prefill (`+4.27%`), **`22.70 tok/s`** 4-prompt DSpark (`+9.08%` vs FAST `v5.3.0`, `+15.17%` vs paired `v5.3.0`), **`14/14` CPU `ctest` + `5/5` GPU + `3/3` functional + `3/3` DRY repeats PASS** (`0` `hipError`, `0` new ELF spills). Engine bake-off confirms Affinity `v5.4.0` remains faster and higher precision (`2.875 bpw`) than `mw00/project-maya v1.1.70` (`34.0 / 444 tok/s` @ `1.63 bpw`). See [`docs/v5.4.0-optimization-and-engine-assessment.md`](docs/v5.4.0-optimization-and-engine-assessment.md).

- **[`v5.3.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.3.0)** (`dfb34cb`, `c20ed32`, `e1f6be3`, `d64eea9`): RDNA 4 (`gfx1201`, Wave32) HIP kernel optimizations across Wave A (`lds_barrier()`, DPP16 `dpp_xor_lane<Lane>()`, `AFF_WAVES(n)`, `safe_grid_blocks()`, vectorized HC all-reduce, async `MoePlanStatus` readback, packed token-major routing/logits) and Wave B (`AFF_FP8_PREFILL_4X2`, `AFF_FP8_SPLIT_INLINE`, `AFF_TP_AR_STAGED`, `AFF_FLASH_MIN_TILES`, `flash_kernel<2>` `occ=6` register/LDS tightening, `idx_quant_kernel` spill elimination, contiguous multi-GEMM output band + WGP `agent` acquire fence fix). Paired 3-arm benchmark on ROCm `10.1.0-full` (winning over ROCm `10.2.0-full` by **`+3.55%`** composite) reaches **41.47–42.23 tok/s** decode at 16K–64K (**`+24.9%` to `+43.8%` `tg`** over `v5.2.0`), **`+37.05%`** slot `blocks/s` (`5.586 -> 7.656`), **`21.33 tok/s`** 4-prompt DSpark mean (`+34.9%`), **`-34.0%`** `dense-gpu` device time, **`-23.0%` / `-23.7%`** `routed-expert` device time, and **`-85.2%`** `x_gu + x_down` at **`3,517`** resident experts (`[353, 355] MiB` idle free VRAM, `2.800 s` KFD release). Verified **13/13 filtered CPU `ctest` + 5/5 GPU binaries (ROCm 10.1 & 10.2) + 2/2 fallback-toggle runs PASS** (`0` `hipError`, `0` new ELF spills). See [`docs/v5.3.0-hip-kernel-optimization-benchmark.md`](docs/v5.3.0-hip-kernel-optimization-benchmark.md).
- **v5.2.0** (`44e81ee`): Reclaimed dead V4.1 Q-RMS/compressor VRAM and tiled Engram H2D/gather (`-616 MiB/card`), expanding GPU-resident MoE capacity by **+101 experts (`3,416 -> 3,517`)** at `[355, 354] MiB` free VRAM (`0` OOM/`0` spill). Fused `attn_out` prep (`AFF_FUSED_ATTN_OUT_PREP`), specialized `kFKNarrow=128` FP8 multi-GEMM (`AFF_FP8_NARROW128`), reused norm Q8 (`AFF_REUSE_NORM_Q8`), skipped decode Engram threadpool overhead (`live < 64`), and synchronized prefill before decode -> **41.00–41.72 tok/s** warm Pass-2 decode (`+30.2%` to `+56.1%` over `v5.1.2`), **`+6.8%` to `+42.0%`** cold Pass-1 decode (`21.33–38.74 tok/s`), **`+5.2%` to `+12.6%`** prefill, **`+14.4%` to `+17.3%`** 4-prompt `temp=0` DSpark decode, and **`-47.0%` / `-55.9%`** cached multi-turn TTFT (`64K -> 100K`). Hardened OpenAI SSE serving with `fd_alive` disconnect probing (`<=1.13 s` FIFO drop, `0` wasted tokens), 15 s empty-delta SSE keepalives, `PrefillAlive` abort hook, O(1) tokenizer decode + BPE/LCP caching, and hardened delta prefix-cache lookup. **4/4 GPU kernel suites + 9/9 CPU `ctest` suites PASS**. See [`docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md`](docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md).
- **v5.1.2** (`c52e95e`): Ported Lucebox `ThinkingBudget` (default `--thinking-reply-reserve 4096` / `AFF_THINK_REPLY_RESERVE`, `--thinking-loop-repeats 3` / `AFF_THINK_LOOP_REPEATS` over `loop_span=64`), added the Executive-Freeze Churn Breaker (`--thinking-freeze-breaker 1` / `AFF_THINK_FREEZE_BREAKER`, triggers `force_close` after 512 thinking tokens when trailing 256 tokens contain >=64 newline-group tokens and <=36 distinct IDs), synchronized `spec_decode` DSpark seeding/rollback across forced `</think>` injection (`\n</think>\n\n`), and added cache-preserving `reasoning_effort: "none"` (`"off"`/`"0"`) override (`suppress_final_think`) that preserves `idx == 0` effort prompts and historical `<think>...</think>` byte-identical across all `n_pre` tokens while closing only the final `<think>` (`128821` -> `128822`). 7/7 CPU unit tests PASS.
- **v5.1.1** (`63cd104`): Hotfix for multi-region/multi-rank (`TP=2`) delta prefix-cache restore offsets (`PrefixCache::restore()` indexes `impl_->rbuf[0]` via the full `B`-token `region_span` layout and per-rank stride across heterogeneous `app_` regions; on-disk `pcache` remains intact without wiping) and strict UTF-8 streaming holdback (`utf8_safe_end`), EOS/final-flush sanitization (`sanitize_utf8`), and validating `json_escape` (`U+FFFD` replacement for truncated/malformed sequences). 6/6 CPU unit tests PASS.
- **v5.1.0** (`839665f`): DSpark ring-attention tile skip (`AFF_DRAFT_SKIP_MASKED=1`, **+22.2%** decode speedup: 16.93 -> 20.69 tok/s), paired `temp=0` DSpark acceptance **`73.33%`** on `MoonMath-1017` (vs 67.52% on v5.0.0, **+5.81 pp**; **80.0%** on code, **+9.0%** paired mean gen), compact state-only delta prefix cache (`AFF_PCACHE_DELTA=1`, 1.42× multi-turn TTFT speedup), `ignore_eos=true` raw streaming, GPU `gridDim.y > 65535` overflow guard (#1006), DSML nested XML tool-argument protection and multi-call invoke splitting (#1020), and MoE stream RAW barrier validation (#983, #984). Retained `AFF_ATTN_LOOKAHEAD=0` default (-11.4% regression when enabled). 6/6 CPU unit tests PASS.
- **v5.0.0** (`264e8d5`): RDNA 4 `gfx1201` sparse indexer (`AFF_SPARSE_INDEXER=1`, `index_topk=512`), `K_VECS_PADDED=136` + 8B Q staging, 4-pass 256-bucket radix top-512, Wave32 tie compaction, live-`seqused` ragged causal prefill, 36 MiB score scratch budget -> **3,416 resident experts (+49)**, **14.40× @64K** & **13.15× @128K** prefix-reused prefill, Needle **4/4 (100%)**, `refattn.py` **99.98%** parity, `quant_eval` **92.5%** (111/120), 9/9 tests PASS.
- **v4.5.0** (`9ec7c47`): Fused & chained hybrid compute (`AFF_HC_FUSED_V2=1`, `AFF_HC_CHAINED=1`, `AFF_HC_CHAINED_MIN_ROWS=1`) -> **`23.73 tok/s` decode median (`24.37` peak)**, **`22.4 tok/s` batch-8 aggregate**, `0.000000 nats` 8,184-tok KL (`PPL 2.6057`), `90.83%` `quant_eval`, 8/8 tests PASS.
- **v4.4.0** (`718b42e`): Upgrade to ROCm 10.1 (`20.41 vs 18.49 tok/s`, **+10.4%**), `AFF_CACTUS_ESCAPE=0.25` (**`0/20` repetition lock-in** @ `temp=0.6`), 64 GiB persistent prefix cache, Issue #12 `heat -> static` fallback, cross-shard `.scale` fix, DSML typed-arg parity.
- **v4.3.3** (`5275c64`): Unified 3-way branch history; `GET /health`, `--raw-completions`, `cached_tokens` reporting; 7/7 tests PASS.
- **Wave 4 Radiance v2.1.0 Bake-Off**: Offline ROCm 10.1 evaluation confirmed upstream open-source Radiance omits the `deepseek41` plugin, MLA/Engram kernels, and `F8_E8M0` scales.

---

## Architecture, Memory Topology & Hardware Platform

### Reference Machine

| Component | Specification |
|---|---|
| GPUs | **2 × AMD Radeon AI PRO R9700**, `gfx1201` (RDNA 4, Wave32, TP=2), 32 GiB VRAM each (`32,624 MiB` total reported/card) |
| CPU | **2 × Intel Xeon Platinum 8160** (Skylake-SP), 48 cores / 96 threads total (`--cpuset-cpus=0-23,48-71` pinned for serving) |
| Host RAM | **754 GiB DDR4** across 2 NUMA nodes |
| PCIe Interconnect | GPUs negotiate **Gen5 ×16**, switched host/peer uplink runs at **Gen3 ×16 (8.0 GT/s)** |
| Host OS | **Ubuntu 24.04.5 LTS** (Noble Numbat), kernel 7.0 |
| Container Base | **ROCm `10.1.0-full`** (`docker.io/rocm/dev-ubuntu-24.04:10.1.0-full`, `gfx1201`) + **Rust `1.99.0`** (`--profile minimal`) |
| Image Tag | `deepseek-affinity:v6.7.0` |
| Serving Topology | OpenAI-compatible HTTP/SSE container on `:8000` (with optional local reverse proxy on `:8080`) |

### DeepSeek-V4.1-Flash Memory & Placement Architecture

DeepSeek-V4.1-Flash uses 40 layers, 384 routed experts (top-6 active per token), `hidden_size = 5120`, and `vocab_size = 129,280`. At 2.875 bpw the routed experts total ~93 GiB and the full quantized container is **191.32 GiB** — exceeding 64 GiB aggregate VRAM, so Affinity splits weights across GPU HBM/GDDR, 2 MiB transparent hugepages in host RAM, mmap'd NVMe tables, and GPU caches:

| Subsystem | Placement / Backing | Measured Footprint (`v5.13.0` Live Ledger) |
|---|---|---|
| **Dense Weights** | TP=2 sharded across both GPUs (`69` dense slab chunks/card; `AFF_ROUTER_RANK=split` 50/50 router split; `AFF_ENGRAM_TP_SHARD=1`; shared `fp8_g128` LM head) | **`4,026 / 3,994 MiB`** GPU0/GPU1 |
| **Routed MoE Experts (GPU)** | 2-way shards (`6.08 MiB/shard`), demand placement with `32` shadow slots (`0.00 GiB` D2H) + expanded **`AFF_VRAM_LOAN=1`** decode tail loan (`+436` slots at `c8192`, `1,325.1 MiB/card`, `6,224 KiB/slot`) + optional `--vram-elastic` `VirtualSpan` `512 MiB` segments (`3,732` symmetric pool + `43` bonus at load) | **`3,775` base (`3,732` shared + `43` bonus) + `436` loan = `4,211` effective decode experts** (`c4096`: `3,919 + 200 = 4,119`) |
| **Routed MoE Experts (Host Pool)** | Immutable zero-D2H 2 MiB THP host pool (`AFF_POOL_FULL=1`, `--cap-add SYS_NICE` -> `MPOL_PREFERRED` Node 0), unmasked `AFF_HYBRID_CU_FRAC=1.0` (`32/32` WGPs, `6` KFD queues) | **`15,360` experts pinned in `182.36 GiB` RAM** (`47,804,160 / 47,804,160` = `100.0000%` Node 0, `0` on SSD tier) |
| **DSpark Speculative Drafter** | 3 blocks, block width 5, taps `[37, 38, 39]`, `384/384` draft experts resident; `mtp_main_proj` col-sharded, `mtp_markov_w1` UVA host (`63.1 MiB`), `mtp_markov_w2` `fp8_g128` | `286 / 318 MiB` dense + `2,338 / 2,338 MiB` draft expert slab |
| **KV Cache & Prefill Arena** | Virtual span `327,680` positions reserved / `262,144` backed (`128` raw/layer); `--prefill-chunk-size 8192` default when `min_free >= 24 GiB` (clamped `<= 8192`); isolated decode `ext_bydn_`/`ext_ba8_narrow` + guarded `D.b_y` + `W8A8` comp/idx | **`340 / 340 MiB`** KV + **`c8192` prefill arena** (reclaims `1,325.1 MiB/card` on decode) + **`110 / 110 MiB`** comp/idx |
| **Engram Tables & ViT** | `32`-layer BF16 DeepSeek ViT on CPU; `188.8 GiB` Engram n-gram tables host-mmapped (`AFF_ENGRAM_WARM=1`, `AFF_ENGRAM_THREADS` worker override, runtime SIMD decode overlap) | Host page cache mmap |
| **Persistent Prefix Cache** | Multi-slot NVMe state-only delta checkpoints (`AFF_PCACHE_DELTA=1`, parallel block restore `AFF_PCACHE_PAR_RESTORE=1`, `AFF_PCACHE_PIPELINE=1`) | `64.0 GiB` configured (`512`-tok blocks, `60,505` block slots, `1,793` checkpoint slots) |
| **Total Card & Host Totals** | **`[383, 387] MiB`** free VRAM at load (`gpu_headroom_mib=384`; live `POST /v1/vram` shrinks up to `~24.2 GiB` free when `--vram-elastic` enabled) | **`32,624 MiB/card`** · **`182.36 GiB`** host pool + RSS |

> **Residency progression (`v5.4.0 -> v5.13.0`):** `v5.4.0` held `3,563` clean (`3,593` live) experts. `v5.5.0` reached `3,617` (`+24`). `v5.6.0` reached `3,644` (`+27`). `v5.6.2` reached `3,699` (`+55`). `v5.7.0` reached `3,718` (`+19`). `v5.8.0` reached `3,813` (`+95`). `v5.9.0` reached `3,934` (`+121`). `v5.10.0` reached `3,946` (`+12`). `v5.11.0` reached `3,948` symmetric (`3,938 + 10`). `v5.12.0/v5.12.1` held `3,919` base (`c4096`) + `108` loan = `4,027` effective decode experts. **`v5.13.0`** doubles prefill chunking to **`8,192`** (`3,775` base: `3,732` shared + `43` bonus) while expanding narrowed `vram_loan` guards across `b_hc*`, `b_norm`, `b_block`, `b_qtm`, and **`D.b_y`** (`+436` slots, `1,325.1 MiB/card`) to reach **`4,211` effective decode-resident experts** (`+184` vs `v5.12.1`, `+618` vs `v5.4.0` live).

### Minimum RAM Floor

- **~200 GiB RAM** (`--host-pool-mib 200000`) is recommended for the default zero-D2H `AFF_POOL_FULL=1` full immutable pool (`182.4 GiB` pinned for all `15,360` experts + OS headroom). Hosts with tighter RAM can set `AFF_POOL_FULL=0` (~`160 GiB` floor, pinning only non-resident experts at `140–143 GiB`).
- Below that threshold, demand-paged experts spill to the SSD staging tier (4 slots / `48.6 MiB`) and generation collapses toward SSD read latency (~8 tok/s instead of ~22–51 tok/s).

### Minimum CPU Floor

- **Release / Docker Minimum ISA (`AVX1`, `-DAFF_CPU_ARCH=avx` default):** Starting in `v5.11.0`, every prebuilt release and container image compiles baseline C++ and Rust (`libaff_rust.a`, `aff-*`, `affinity`) translation units strictly for **`AVX` (`-mavx -mno-avx2 -mno-fma -mno-f16c -mno-avx512f`)**, eliminating host `SIGILL` crashes when deploying across older Xeon/EPYC or non-AVX-512 consumer chips.
- **Runtime Multi-ISA Dispatch (`crates/aff-core/src/cpu_dispatch.rs`, `crates/aff-cpu-ops`):** At startup, Affinity queries `CPUID` + `OSXSAVE`/`XGETBV` (`hw_max_cpu_isa()`) and dynamically routes CPU hot paths (`aff-engram::EngramTables::gather_mxfp8`, `aff-cpu-ops` `expert_gemv` / `matvec_bf16` / `matvec_fp8` / `blockquant`, AVX2 `json_escape`, `aff-vision` 32-layer ViT, and `aff-draft` SAM) to the highest safe SIMD tier supported by the host (`AFF_CPU_ISA=scalar|avx1|avx2|avx512|avx512vbmi` overrides automatic selection for debugging or regression testing).
- **Non-AVX Fallback (`-DAFF_CPU_ARCH=portable`):** CPUs lacking `AVX1` (SSE2-only `x86-64` / `qemu64`) are supported by rebuilding from source with `-DAFF_CPU_ARCH=portable` (`Scalar` fallback). Both `avx` and `portable` builds are statically audited with `audit_cpu_isa.py` (`0` out-of-band instructions across all `v6.0.0` Rust and C++ targets).

| Dispatch Tier (`CpuIsa`) | Build Requirement | Required x86 Features | Compatible Intel Models | Compatible AMD Models |
|---|---|---|---|---|
| **`Avx1` (Release Default Floor)** | `-DAFF_CPU_ARCH=avx` (default) | `AVX1` (`OSXSAVE`) | **Sandy Bridge** (`Core i3/i5/i7-2xxx`, `Xeon E5-2600 v1`), **Ivy Bridge** (`Core 3xxx`, `Xeon E5-2600 v2`), AVX-enabled `Pentium`/`Celeron`/`N-series` (minimum x86 AVX generation) | **Bulldozer / Piledriver / Steamroller / Excavator** (`FX-4xxx/6xxx/8xxx/9xxx`, `Opteron 42xx/43xx/62xx/63xx`, `PRO A-Series`) |
| **`Avx2` (Dispatched Runtime)** | Included in `avx` binary | `AVX2 + FMA + F16C` | **Haswell** (`4xxx`, `Xeon E5 v3`), **Broadwell** (`5xxx`, `Xeon E5 v4`), **Skylake–Comet Lake** (`6xxx–10xxx`), **Alder Lake / Raptor Lake / Meteor Lake / Arrow Lake** (`12xxx–14xxx`, `Core Ultra`) | **Zen 1 / Zen+ / Zen 2 / Zen 3** (`Ryzen 1000–5000`, `Threadripper 1000–3000`, `EPYC 7001 Naples / 7002 Rome / 7003 Milan`) |
| **`Avx512` (Dispatched Runtime)** | Included in `avx` binary | `AVX-512F/BW/DQ/VL + FMA` | **Skylake-SP / Skylake-X**, **Cascade Lake**, **Cooper Lake** (`Xeon Scalable 1st/2nd/3rd Gen 4S/8S`, `Core X 7xxx/9xxx/10xxx`) | Covered below under **`Avx512Vbmi`** (all AMD AVX-512 CPUs also implement `VBMI`) |
| **`Avx512Vbmi` (Full Speedup)** | Included in `avx` binary | `+ AVX-512VBMI` | **Cannon Lake**, **Ice Lake-SP/X** (`Xeon Scalable 3rd Gen`), **Tiger Lake / Rocket Lake** (`11xxx`), **Sapphire Rapids / Emerald Rapids / Granite Rapids** (`Xeon Scalable 4th–6th Gen`, `Xeon W-2400/3400/3500`) | **Zen 4 / Zen 5** (`Ryzen 7000/8000/9000`, `Threadripper 7000`, `EPYC 9004 Genoa/Bergamo/Siena`, `EPYC 9005 Turin`) |
| **`Scalar` (SSE2 Build Floor)** | `-DAFF_CPU_ARCH=portable` (source build) | `x86-64` (`SSE2`) | **Core 2**, **Nehalem**, **Westmere** (`Xeon 5500/5600`), pre-AVX Pentium/Celeron, `qemu64` | **K8 / K10** (`Athlon 64`, `Phenom II`, `Opteron 2xxx/8xxx/61xx`), `qemu64` |

> **Practical Platform Note:** While any `AVX1` CPU executes the binary cleanly without illegal-instruction traps, serving full `DeepSeek-V4.1-Flash` (`191.32 GiB` hybrid MoE + `188.8 GiB` Engram + `32`-layer CPU ViT) alongside the `~200 GiB RAM` pool practically favors multi-channel DDR4/DDR5 ECC server or workstation platforms with **`>= 24–32+` physical cores** and dedicated PCIe x16 slots per R9700 (e.g., dual `Xeon E5 v3/v4`, `Xeon Scalable`, `AMD EPYC 7002/7003/9004/9005`, or `Threadripper`).

---

## What's New in `v6.7.0`: Selective MXFP4 Speedup, Preshuffled WMMA & Native `b32` Engram

Full 12-optimization deep dive, 4-round ablation progression (`r1`–`r4`), falsified/excluded changes, warm deferred checkpoint measurements, `--kl-eval` intelligence comparison, `q2p875q4` backwards-compatibility results, and verification gates are in [`docs/v6.7.0-mxfp4-speedup-benchmark.md`](docs/v6.7.0-mxfp4-speedup-benchmark.md).

- **No Weight Re-Download Required vs `v6.6.0` (`AFF_MXFP4_PRESHUFFLE=1`):** Loads `v6.6.0` `mxfp4mix` (`213.72 GiB`) and `q2p875q4` (`190.4 GiB`) directly, preshuffling MXFP4 planes in memory at startup into `[ng][rt_cnt][h32][lane]` Wave32 WMMA order (`mxfp4_preshuffle_plane_host()`) and dispatching zero-`s_a`/zero-`s_sc` `expert_gemm_mxfp4_ps_wmma_kernel<NT, MT, BUF_V2>` with register-direct `PrefPsA`, bank-conflict-free `32 B`-pitch LDS swizzle (`mxfp4_sb_lds_off()`), and `waves_per_eu` tuning (`10..12` / `8..12`).
- **Native 32-Scale MXFP8 Engram & Halved P2P (`AFF_ENGRAM_NATIVE_B32=1`, `AFF_ENGRAM_BF16_P2P=1`):** Decodes E8M0 MXFP8 scales directly inside `batch_gemm_fp8_b32_hip()`, eliminating double-FP8 requantization (improving `--kl-eval` perplexity **`1.969608 -> 1.968476`**), skipping the `~24 MiB` `D.e_in` round-trip, and halving Engram V-band PCIe P2P (`320 -> 160 MiB/8k chunk`) via BF16 peer transport (`engram_pack_f32_to_bf16_hip` / `engram_gate_apply_hip`).
- **Multi-Class `vram_loan` (`412` Slots) + Starvation Fix (`AFF_LOAN_MULTI_CLASS=1`, `AFF_MOVER_SKIP_LOANED=1`, `(12, 10, 10)` `cls_shadow_`):** Reclaims `~88 MiB/card` via `shrink_comp_scratch_for_decode()` (`c8192 -> 16` + `D.b_qr` alias) and packs variable-stride 3-class loan slots, expanding `vram_loan` **`294 -> 412` slots (`1,404.0 MiB/card`, `+40.1%`)** on `mxfp4mix` and **`436 -> 464` slots (`1,410.2 MiB/card`)** on `q2p875q4`; prevents loaned/bonus misses (`AFF_MOVER_SKIP_LOANED=1`), floors per-class shadows at `(12, 10, 10)` with `cooldown=4`, and unlocks `AFF_BY_SPLIT_UNIFIED=1` (`AFF_BY_SPLIT_MIN_TOK=2048`, `19`/`26`-slot `gu`/`dn` SDMA staging).
- **Zero-Stall Two-Stage `pcache` (`AFF_PCACHE_DEFER_CKPT=1`) & Dense/MoE/Spec Refinements:** Captures `8.3 MiB` rolling KV snapshots in `5.3–6.6 ms` pre-decode and commits blocks post-SSE flush (`0.1 s` / `121,881.8 tok/s` warm `l16k` TTFT, `47.04 tok/s` warm `l4k tg2`, `0` `ttft1` penalty); adds `AFF_ROUTE_ASYNC_RING=1` (`256` slots), `AFF_SHEXP_PRESERVE_Q8=1`, `AFF_SMALL_M_BF16_GEMM=1`, `AFF_PREFILL_AR_LIVE_CLAMP=1`, `AFF_FLASH_SKIP_MASKED=1`, `AFF_RES_MALL_MULTI=1`, `kv_norm_commit_fp8r_coalesced_kernel` (`n>=1`), `AFF_MARKOV_W1_STAGE=1`, and asymmetric `update_cost_ema` (`AFF_SPEC_PROBE_NEIGHBOR=0`, cutting `suite_c` `-13.11%` to **`135.50 ms/blk`**, `code_edit tg1 +15.72%`, `l16k tg1 +14.17%`, `l64k tg1 +5.13%`).

## What's New in `v6.6.0`: Native Selective `AFF_MXFP4`

Full 3-arm architecture details, dual-R9700 NUMA/PCIe physics, `--kl-eval` quality metrics, cold sweep, Suite C DSpark breakdown, and verification gates are in [`docs/v6.6.0-mxfp4-selective-benchmark.md`](docs/v6.6.0-mxfp4-selective-benchmark.md).

- **Selective Per-Layer & Per-Matrix `AFF_MXFP4` (`e228081`):** Adds native `AFF_MXFP4 = 34` (`4.25 bpw`, lossless checkpoint E2M1 + UE8M0) across container format (`src/format/aff_format.h`, `crates/aff-core/src/format.rs`), Rust/C++ loaders, runtime-dispatched AVX/scalar CPU GEMV (`crates/aff-cpu-ops/src/expert_kernel.rs`), RDNA 4 `gfx1201` WMMA kernel (`expert_gemm_mxfp4_wmma_kernel`, TP=2 sharded), heterogeneous `3`-size-class `StaticPlacement` (`12,738,560` / `14,757,888` / `18,800,640` B), variable-stride `HostExpertPool`, and `aff-quantize`/`aff-info`/`aff-fp8check`/`aff-exphash` (`tools/v41/kld_compare.py`).
- **Reliability, Placement & Zero-Spill Kernel Hardening (`2946220`..`a33f301`):** Compacted `NT=8, TR=false` WMMA loop to keep `0` VGPR spills (`new_spills_or_scratch=0`); added `ecfg_.heat.hysteresis` + `ecfg_.heat.min_gain` and single-pass scan to `StaticPlacement::pick_demand_same_class()`; initialized `I.free_slab_cls` in `init_view` and enforced paired `promote`/`demote` under `pool_full_` + elastic grow shadow-slot replenishment (`3,325 == 3,325` and `2,534 == 2,534`); and added `dspark_cb` in `crates/aff-engine/src/{model,load}.rs` so Q2 DSpark loads its `__codebook` cleanly on pure-MXFP4 target containers.
- **Artifact Selection (`q2p875q4` vs `mxfp4mix` vs `mxfp4all`):**
  - **Speed-first (`q2p875q4`, `model-moonmath-1017.aff`, `190.4 GiB`):** `3,700 + 52` resident + `436` loan (`N0=100.0%`), **`52.3–56.2 tok/s`** (`l16k`/`l4k` `tg2`), **`5,096.0 tok/s`** `l64k pp2`, **`125.24 ms/blk`** DSpark (`68.33%` acc).
  - **Quality-first MXFP4 (`mxfp4mix`, `L24-30,32` full MXFP4 + `L15,20,23,31,33,37,39` down MXFP4, `213.72 GiB`, `+12.3%` avg shard):** `3,279 + 46` resident + `294` loan (`N0=100.0%`), best **`1.9696` PPL**, **`-18.7%` lower `p95_top64_kl`** (`0.048980` vs `0.060257`), **`88.50%`** top-1 agree vs `mxfp4all` (`91.54%` vs `q2`), highest **`69.77%` DSpark acc** (`155.94 ms/blk`), and **`39.1–45.0 tok/s`** decode (`l16k`/`l64k` `tg2`).
  - **Reference (`mxfp4all`, `L0-39` full MXFP4, `278.0 GiB`, `+47.6%` avg shard):** `2,498 + 36` resident (`N0=95.42%`, `5.48–12.3 GiB` spilled to Node 1), `23.76–25.39 tok/s` decode, `254.16 ms/blk` DSpark (`66.73%` acc).

## What's New in `v6.5.0`: Dual-`gfx1201` Architectural Fixes, NUMA-1 `2 MiB` THP Engram & DSpark/Prefill Recovery

Full `v6.x` failure post-mortem, the two architectural design fixes, `PackedThp` NUMA-1 Engram dataflow, external codebase distillations (including `v6.6.0` queue), Wave 3 9-arm A/B ablations, and Wave 4B/4C (`rc4`) benchmarks are in [`docs/v6.5.0-design-engram-dspark-benchmark.md`](docs/v6.5.0-design-engram-dspark-benchmark.md).

- **Two Dual-`gfx1201` Architectural Design Errors Fixed (`c855bc5`):**
  1. *Ghost Dual-Stream MoE Split:* Under `GPU_MAX_HW_QUEUES=1`, `I.hyb` and `D.stream` serialized onto a single AQL compute queue per GPU (`320` cross-stream `BARRIER_AND` packets/pass, doubled launches + dummy-CTA padding). Fixed via `AFF_MOE_UNIFIED_STREAM=1` (collapsing `8` buckets / `2` streams into `4` unified buckets on `D.stream` when `hybrid_cu_frac() == 1.0`) and `AFF_MOE_INTERLEAVE_RANKS=1`.
  2. *Compute-Queue Prefetch Flood & Uncached `ld_nt` Pooled Reads:* Synchronous `moe_prefetch_pack_hip` (`dim3(128, pref_cap)`, `O(P^2)`) plus uncached `ld_nt` multi-tile pooled reads bypassed `gfx1201`'s 64 MiB MALL. Fixed via `AFF_POOLED_MALL_MULTI=1` (`kExpertTileCachePooledBit` `0x80000000u` on multi-tile `NT=8` pooled weights -> `VGPRs: 184`, `Occ=4`, `Spills: 0`) and bounded `O(P)` `moe_prefetch_pack_hip` (`16` blocks).
- **`v6.4.0` Cold `pp` & `step_c` Regression Recoveries (`c855bc5`, `bcd750e`):** Reverted `AFF_EXPERT_HALFTR_DEDUP=0` and `AFF_PREF_BY_SPLIT_PHASE=0` (with bounded `pref_cap` `128 -> 16` + `O(P)` histogram ranker), changed `tp_allreduce` `SCOPE_SYS` `s_sleep(1)` threshold to `z > 1`, switched `engram_impl` & `draft_proj` to range-selective loan reclaim (`b_q_reclaimed_hi`, `b_qtm_reclaimed_hi`, `b_y_reclaimed_hi`), restored `AFF_LOAN_BURST_ADMIT=1` / `STRIDE=8` (`kCandRefreshTicks=256`) and `AFF_TP_AR_NARROW_BLK=32` (`live >= 2`) / `16` (`live == 1`), enabled `AFF_TP_AR_FP8_VEC4=1` (`uint4` 16B P2P BAR stores) and `OutBf16` `batch_head_sample` `peer_bf16` (`hs_bf16` ordering fix `bcd750e`), and landed unconditional `cost_ema[]` calibration + early `dspark_seed` (`seeded_next_pos`), `AFF_DRAFT_ATTN_SPLIT=1` (`nt=1, nsp=2`), Markov scalar `first_id`, `AFF_IDX_FULL_BQ=1`, and `nt_kv` up to `n <= 16`.
- **NUMA-1 `2 MiB` THP `PackedThp` Engram & `Luce-Org/lucebox` Hardening (`c855bc5`, `880bf70`, `d6dacc8`):** Replaced file-backed `mmap` (`model-00047/00048`, `24.71 GiB` SSD swap/eviction, `6,282,994` major faults) with `RwLock<EngramBacking>` (`AFF_ENGRAM_THP_PACK=1`, `188.83 GiB` `[256B E4M3 | 8B E8M0]` packed in `42.07 s` across 8 NUMA-1 threads, `K_PREFETCH_AHEAD=3`, `gather_mxfp8_strided` runtime-guarded AVX2, `BatchOps::engram_stage_claim` `kEngRingBudget=128u<<20`, Tile-0 + Layers 15..39 + async `decode.rs` Engram) and NUMA-1 `MPOL_BIND` (`mbind_bind_node`, `48 GiB` guard) + `MADV_POPULATE_WRITE` + `POSIX_FADV_DONTNEED`, achieving **`100.0%` Node-1 residency (`49,501,696 / 49,501,696` pages, `N0=0`)**, **`0` legacy file mmap (`RssFile=117,680 kB`)**, **`AnonHugePages=371.18 GiB` (`99.5%` of `RssAnon`)**, and **`-53%` KFD teardown (`4.625–4.650 s`)**. Landed `lucebox` `#1068` (`kfd_is_clear.py`), `DS41.md` `mlock2` `64 GiB` headroom guard (`AFF_POOL_MLOCK` / `AFF_ENGRAM_MLOCK`), `#1020` (`repair_bare_dsml` Case 4), and `#1082` (`aff-tokenizer` CJK/digit parity); cross-checked `vllm` (`49f06099`, `05cf66df`), `Strata` (`v_cvt_f32_fp8`, `#7009`), and `project-maya`.
- **Verified Wave 3 & Wave 4 (`d6dacc8`, `c8192`) Results:** Cold **`l64k` `2,452.1 / 5,100.7` `pp` & `49.25 / 54.89` `tg`** (new cold record), **`l4k` `1,084.8 / 1,295.4` `pp` & `53.32` `tg2` (`62.40` no-elastic)**, **`l16k` `2,279.3 / 2,364.6` `pp` & `54.18` `tg2` (`+23.53%`)**; warm-ckpt **`588,544.7` `l64k pp2` (`0.1 s`)**; `step_c` **`24.87 tok/s` (`128.69 ms/blk` weighted `-8.92%`, `71.18%` acc)**; Wave 4B startup `89.079 s`, `3,759` primary (`3,711` base) + `436` loan (`4,195` dec) elastic restore; Rust workspace tests + `6/6` CPU CTests (`0.10 s`) + **`18/18` GPU+CPU CTests (`39.62 s`, incl. `test_v650_kernels` `5/5`)**, `audit_elf.py` (`0` spills/flash2 violations, `buffer_load_b96: 60`), `0` AVX leaks (`12` targets), `0/30` `BOS`, `func_verify 3/3`, `DRY 3/3`, `probe_bug567`, and `0` `hipError`.

## What's New in `v6.4.0`: Radiance `2.4.1` Backports, Dual-`gfx1201` PCIe & Warm-Ckpt

Full provenance & upstream parity audit, Wave 3 `rc2`/`rc3` forensic A/B isolation, Wave 4B elastic/NUMA/BOS gates, and Wave 4C (`rc5`) cold vs warm-ckpt benchmarks are in [`docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md`](docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md).

- **Radiance `2.4.1` (`fe12b49a61`) Backports & `rc5` Occupancy Restorations:** Ports `#646` (`AFF_PREFILL_FREEZE_PLC=1`), `#673` (`AFF_PCACHE_PREFILL_CKPT=1` default-ON prefill/history-end pcache checkpointing), elastic `/v1/vram` `bonus_span` + residency map + `ExpertHeat::set_tier_no_cooldown()` + `act_tail_` drain + atomic `plc_` publish, `#675` logit-space radix `top_k` + `b24` LDS compaction + bitonic sort (`src/gpu/sampler_gpu.hip`), and `a8c8066d` `mlock2(MLOCK_ONFAULT)` opt-in (`AFF_POOL_MLOCK=0`; `#672` is N/A because Affinity KV uses contiguous `VirtualSpan`). Reverts `NT=8` `af_all` (`182` VGPR / 4-wave cap) and `flash_kernel` `waves_per_eu` (`135` VGPR regression) in `rc5` to restore full occupancy (`flash_kernel` `128..210` VGPRs).
- **4 Dual-`gfx1201` PCIe Root-Complex Fixes (`2 × Xeon 8160` N0/N1 + dual R9700 on N0 PCIe 3.0 x16, weight `40`):**
  1. *MoE PCIe & `kHalfTrDedup`:* `AFF_PREF_BY_SPLIT_PHASE=1`, `AFF_RES_TILE128_MIN=512`, `dpp_xor_lane<1>` + `buffer_load_b64` odd-lane dedup (`b64 TH_LOAD_NT` `16 -> 46`), keeping `AFF_MOE_SINGLE_JOIN=0` opt-in after Wave 3 A/B showed prefill disjointness cost `-121` experts and narrow single-join cost `+4.3% ms/blk`.
  2. *Range-Selective `vram_loan` Reclaim:* `reclaim_vram_loan_used` in `grow_w8a8`, `kCacheTop=256`, PCIe-safe `BURST=2` / `STRIDE=4` / `YIELD_PRIMARY=1`.
  3. *Engram Staging & Threshold Gates:* `64 MiB` `e_stage_buf[2]` double-buffering, `q8_tail_src` reuse in `batch_indexer_q`, `lo <= 16` serial `gather_mxfp8`, and `live >= 64` UVA gate.
  4. *Cross-Root-Complex `tp_allreduce`:* `AFF_TP_AR_NARROW_BLK=16` (`32 -> 16` flags preserving `use_reg_form` for `live <= 9`) + `if (z > 16ull) __builtin_amdgcn_s_sleep(1)`.
- **Verified Wave 4B & Wave 4C (`17a5d6c`, `c8192`) Results:** Wave 4B startup `84.604 s`, **`100.0%` N0 `HostExpertPool`**, **`99.84%` N1 Engram**, live `/v1/vram` shrink (`12,179.2 / 12,455.9 MiB` free, `1,736` slots) -> `409 model_busy` -> regrow restoring all **`3,761` primary+bonus experts (`mapped_mib=[23,058, 22,820]`)**; cold sweep **`53.88` `l4k tg2` (`+9.47%`)**, **`50.30` `l16k tg1` (`+10.45%`)**, `2,322.0 / 4,819.6` `l64k pp1/pp2`; default warm-ckpt **`40,128.2` (`p4k`) / `52,721.4` (`l4k`) / `185,258.0` (`l16k`) / `556,747.8` (`l64k`) `pp2` (`0.1 s`)** with **`57.22` `l16k tg2`**; `step_c` **`23.53 tok/s` (`141.30 ms/blk`, `73.14%` acc)**; **`17/17` GPU+CPU CTests (`31.87 s`)**, `37,278` `gfx1201` ELF kernels (`0` spills/ISA leaks), `0/30` `BOS`, `func_verify 3/3`, `DRY 3/3`, `probe_bug567`, `KFD=9.867–10.008 s`, `hip_error_count=0`.

## What's New in `v6.3.0`: PCIe Prefill `D.b_y` Staging, `L20` Split, Wide DSpark & NUMA-1 Engram

Full `/btw` 4-error verification, Radiance alignment, ELF/ISA forensics (`rc1/rc2 -> rc3 -> rc4`), and paired `v6.2.0` vs `v6.3.0` Wave 3B/3C benchmarks are in [`docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md`](docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md).

- **`vram_loan_reclaimed_` & `D.b_y` Expert Staging (`src/gpu/{dense_gpu,moe_plan,static_placement}.{h,hip}`):** Fixed `vram_loan_reclaimed_` state tracking (`reclaim_vram_loan_for_prefill()`, `release_vram_loan_for_decode()`, `loan_range_clear()`) so prefill clears `D.b_y` loan checks under `AFF_VRAM_LOAN=1`, enabling `AFF_PREF_BY_STAGE=1` (`AFF_PREF_BY_MIN_TOK=129`, `MoePlanStatus::n_pref`, `moe_pref_arena()`) pooled expert staging across PCIe and wide `step=128` DSpark seeding (`crates/aff-engine/src/dspark.rs`).
- **`L20` `replay_cut` Split, `quant_act_tail`, `begin_ids_uva` & `last_tok_head` (`crates/aff-engine/src/{ops_abi.rs,prefill.rs}`, `src/engine/model.h`, `src/gpu/dense_gpu.{h,hip}`):** Split `replay_cut` attention (`batch_attn_kv_tail`, `batch_attn_q_only`, `batch_slice_tail(..., skip_q=true)`) to eliminate dead 64-head Q projections and redundant ring overwrites; added `quant_act_tail`, `batch_begin_ids_uva` (`AFF_BEGIN_IDS_UVA=1`), and device-side `batch_last_tok_head`.
- **Cpuset-Aware NUMA-1 Engram & `gfx1201` Kernels (`crates/aff-core/src/numa.rs`, `src/gpu/{batch_kernels,tp_allreduce}.hip`, `deploy/`):** Intersected Node-1 cpulists with container cpuset (`init_process_cpuset()`, `numa1_cpu_count()`, `pin_thread_numa1()`, `--cpuset-cpus=0-95`), warming `188.83 GiB` in **`111.14–115.80 s`** (`99.84% / 99.84%` N1 residency, `100.0%` N0 `HostExpertPool`); added `PingPongPrefill` (`AFF_GEMM_PREFILL_PP=1`) + `float4` split-K reduction and gated `tp_ar_fp8_staged_kernel` in-place spill behind `AFF_TP_AR_SPILL_INPLACE=1`.
- **Verified Benchmarks & Gates (`d7520e2`, `c8192`):** **`2,419.1 / 5,031.0` `l64k pp1/pp2` (`+10.90% / +11.76%`)**, **`2,245.2 / 2,314.6` `l16k pp1/pp2` (`+9.42% / +9.44%`)**, **`1,078.9 / 1,254.9` `l4k pp1/pp2`**, **`1,440.9 / 1,541.4` `code_edit pp1/pp2`**, **`50.41 / 53.20` `l64k tg1/tg2`**, **`126.10 ms/blk` weighted `step_c` (`-6.94%`, `72.04%` acc)**, Rust release tests + `6/6` CPU CTests + **`16/16` GPU+CPU CTests (`30.31 s`)**, `37,207` `gfx1201` ELF kernels (`0` spills/ISA leaks), `0/30` `BOS`, `DRY 3/3`, `func_verify`, `probe_bug567`, live `/v1/vram` shrink/regrow, `pcache` (`19.1 ms`, `0o644`), and `0` `hipError`.

## What's New in `v6.2.0`: Holistic Engine, Engram NUMA-1 & `aff-proxy`

Full Stage 4 benchmarks, A/B flag forensics, kernel fixes, and NUMA-1 residency measurements are in [`docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md`](docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md).

- **Parallel NUMA-1 Engram Warming & Bounds Hardening (`crates/aff-engram/src/lib.rs`, `crates/aff-cli/src/runtime.rs`):** Fixes `AFF_ENGRAM_WARM != "0"`, adds safetensors validation, switches ring wrap to `rem_euclid`, adds trailing prefetch and `truncate_to`, and parallelizes `start_background_warm_numa1()` (`aff-engram-warm` coordinator + 8 scoped `aff-engram-warm-w` workers with `mbind_preferred_node(..., 1)` + `set_thread_mempolicy_preferred(1)` + `MADV_WILLNEED` + 4 KiB touch across `64 MiB` chunks). Warms **`188.83 GiB` in `158.55 s`** (down from `231.45 s`), raising Node-1 residency to **`97.46%` (`model-00047`) / `99.84%` (`model-00048`)** with `0` Node-0 eviction.
- **Single-Owner Rust Runtime & Placement FFI (`crates/aff-{engine,placement,gpu,cli}`, `src/gpu/{static_placement,aff_gpu_capi}.{h,hip}`):** Removes duplicate C++ `AffReader`, `AffCodebook`, and `HostExpertPool`; switches GPU initialization to borrowed views (`init_with_views`, `set_host_pool_view`, `engine_init_view`) backed by Rust `model.reader()`, `model.dspark_reader()`, and `Box<HostExpertPool>`; adds single-FFI `aff_gpu_placement_run_batch_from_dense`, `aff_gpu_env_cache_freeze(true)`, `>= 250 ms` `plane_snap_cache`, single-slot `sync_devices()` skip, `last_ev_dn` + top-64 `loan_cand_cache`, and concurrent `reclaim_vram_loan`.
- **Half-Depth Prefix Cache Publish & Multithreaded Rust Proxy (`crates/aff-pcache`, `crates/aff-tools/src/bin/aff_proxy.rs`):** Overlaps half-depth staging flushes (`flush_batch = (queue_depth / 2).max(1)`) in `aff-pcache::publish()`, cutting `64,054`-token publish latency **`-24.6%` (`22.4 ms → 16.9 ms`)** while preserving `index.bin` mode `0o644` (`fp=0x733de762fee543e6`, `0` SSD blocks). Adds `aff-proxy` (`TCP_NODELAY`, half-close shutdown, `--listen`/`--target`) to replace Python cutover proxying.
- **`gfx1201` Kernel Refinements & Bug Fixes (`src/gpu/*.hip`, `tests/test_v513_kernels.hip`):** Constrains `hcn_v41_collapse_sq_kernel` to `84–125` VGPRs, verifies `tp_ar*` (`flat_load=0`, `ds_bpermute=0`, `scratch=0`, `legacy_waitcnt=0`), fixes `static_placement.hip` (`tp_parts_` format arg) and `dense_gpu.hip` (`((s.nrows + 127) / 128) * sh_sc_cols` & `hipMemcpy2D` height for `<128`-row FP8 tensors), repairs `test_v513_kernels.hip`, removes buggy `AFF_ENGRAM_P2P_BF16`, and rejects regressing opt-in flags (`AFF_OVERLAP_SHEXP=1`, `AFF_KV_SKIP_DEAD_NCOMP=1`) via Stage 4B A/B gating.

## What's New in `v6.1.0`: `gfx1201` Cache-Aware HIP Kernels & Rust Optimizations

Full root-cause forensics (`v6.0.0` vs `v5.13.0`), Rust-vs-HIP GPU evaluation, `H1`–`H5` / `R1`–`R2` architecture details, and paired Wave 3 benchmarks are in [`docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md`](docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md).

- **GFX1201 Cache-Aware HIP Kernel & Staging Upgrades (`H1`–`H5`):** Coalesces `engram_gate_{partial,apply,tok_wide}` Wave32 lanes along contiguous tokens `t`, removes `m0` indirect VGPR indexing, splits `D.eng` / `D.eng_dec` into a shared pinned staging ring (`H1`), adds `[32][33]` LDS-transposed `router_topk_v2_prefill_kernel` (`H2`), caches immutable hot-path `getenv` lookups (`H3`), shrinks `NB=8192` `moe_plan` LDS from `57.3 KiB` to `43,524 B` via union-aliased `L.run` (`H4`), and replaces shared `loader_mu` H2D serialization with per-worker `hipStreamNonBlocking` streams (`H5`).
- **Rust Host, LTO & Storage/THP Upgrades (`R1`–`R2`):** Adds `cur_mlen < sfx_min_match` early exit, bounded `hist` tail slicing, zero-clone `dspark_confidence_slice()`, NUMA0-pinned `aff-engram` workers + small-task thresholds, workspace `lto = "thin"`, single-call `aff_gpu_placement_batch_ptrs`, `queue_depth = 4` pipelined `aff-pcache::publish()`, and strict `2 MiB` THP `mmap` alignment (`100%` on `2 MiB` pages).
- **Verified Wave 3 Gains (`v6.1.0 @ a74d794`, `c8192`):** **`2,162.6 / 4,476.6 tok/s` `l64k pp1/pp2`**, **`54.58 / 52.55` `l64k tg1/tg2`**, **`2,109.7` `l16k pp2`**, **`1,379.9 / 45.69` `code_edit pp2/tg2`**, **`47.71` `l4k tg2` (`52.98` no-elastic vs `53.21` `v5.13.0`)**, **`25.20 tok/s` / `138.01 ms/blk` weighted `step_c`**, **`86.663 s` startup**, **`3.589 s` KFD release**, **`90/90`** Rust tests, `7/7` dual-ISA CTests, `0` ISA/ELF violations (`36,604` kernels), **`16/16`** container CTests, `0/30` `BOS`, `DRY 3/3`, `probe_bug567`, live `/v1/vram`, and `0` `hipError`.

## What's New in `v6.0.0`: Rust Host Engine & CLI Rewrite

Full crate architecture, offline CPU tool parity (`13.2×` `aff-quantize`), kernel/ISA audits, elastic `/v1/vram` round-trip, and paired `v5.13.0` vs `v6.0.0` GPU benchmarks are in [`docs/v6.0.0-rust-engine-rewrite-benchmark.md`](docs/v6.0.0-rust-engine-rewrite-benchmark.md).

- **19-Crate Rust Host Runtime + Typed HIP C ABI (`src/gpu/aff_gpu_capi.{h,hip}`, `crates/aff-*`):** Rewrites the entire non-GPU engine—configuration (`aff-core`), `.aff` / safetensors I/O (`aff-format`, `aff-safetensors`), lock-free UI telemetry (`aff-ui`), tokenizer & DSML chat encoder (`aff-tokenizer`, `aff-chat`), persistent `SuffixSessionPool` / SAM / DRY / Cactus / `ThinkingBudget` (`aff-draft`), Rayon codebook quantization & ViT (`aff-quant`, `aff-vision`, `aff-cpu-ops`), Engram & byte-exact `RIDX` prefix cache (`aff-engram`, `aff-pcache`), OpenAI HTTP/SSE server (`aff-server`), NUMA0 / elastic placement (`aff-gpu`, `aff-placement`), engine orchestration & binary (`aff-engine`, `aff-cli`), all 7 `aff-*` utilities (`aff-tools`), and `libaff_rust.a` (`aff-ffi`)—while keeping all **14 `gfx1201` HIP code objects (`36,464` kernels, `-ffp-contract=off`, `buffer_load_b96 count: 30`)** intact over `114` `extern "C"` exports.
- **Dead Code Removal & `13.2×` Faster Quantization (`28,575` LOC Retired):** Removes 43 superseded C++/C host sources (including `stb_image.h`, `tools/*.cpp`, `src/server/server.cpp`), 42 dead HIP symbols, 19 ghost CMake targets, and 3 dead deploy env vars (`AFF_HC_FUSED_V2`, `AFF_HC_CHAINED`, `AFF_HC_CHAINED_MIN_ROWS`). Rayon-parallel `aff-quantize` cuts synthetic 1-layer quantization from **`68.316 s` to `5.162 s` (`13.2×`)** with a **byte-identical `.aff` SHA-256**.
- **Verified Live Parity, Teardown & Throughput:** Startup **`87.666 s`** (`183.4 GiB` RSS, `NUMA N0=100.0000%`), **`4,434.8 tok/s` `l64k pp2`**, **`2,073.2` `l64k pp1`**, **`2,011.1` `l16k pp1` (`52.57` `tg2`, `+11.7%`)**, **`963.3 / 1,103.9` `p4k pp1/pp2` (`37.46` `tg2`, `+88.3%`)**, **`25.13 tok/s` `step_c` (`73.95%` acc, `3.738 tok/blk`)**, KFD teardown **`3.805 s`** (`-22.5%`, `0` `hipError`), **`88/88`** Rust release tests + **`16/16` container CTests (`13` GPU + `3` CPU)**, `0` ISA/ELF issues, existing NVMe `pcache` (`fp=0x733de762fee543e6`) intact, live `/v1/vram` shrink (`~24.2 GiB`) + regrow, `DRY 3/3`, `probe_bug567`, and **`0/30` `BOS`** stress PASS.

## What's New in `v5.13.0`: Prefill Chunk `8192`, Expanded `vram_loan` & Elastic VRAM

Full Stage 0 profiling, 5-arm chunk/fusion ablation, kernel audits, live `POST /v1/vram` round-trip verification, and ecosystem comparison (including the host `UMC RAS / GECC` bandwidth note) are in [`docs/v5.13.0-prefill-elastic-vram-benchmark.md`](docs/v5.13.0-prefill-elastic-vram-benchmark.md).

- **Prefill Chunk `8192` + Wide Fusions & Occupancy (`+21.09%..+34.54%` PP, `4,430.9` Strided `pp2`):** Auto-defaults `--prefill-chunk-size` to **`8192`** when `min_free >= 24 GiB` (clamping `> 8192` with warning after observing RDNA 4's `65,548 > 65,536 B` LDS ceiling at `10240`), defaults `AFF_PREFILL_FUSE_MULTI=1` (`MTW=2`), wires `try_tp_ar_fp8_hc_expand()` into `batch_hc_post_tap()`, ranks overflow `moe_plan_kernel` misses by `L.counts[e]`, and lifts `batch_gemm_fp8_grouped_b32_kernel<true, true, 8, 8, 64>` to **`amdgpu_waves_per_eu(12, 12)`** (`0` spills), delivering **`4,430.9 tok/s` `l64k pp2`** (`+31.04%`), **`2,050.0` `l64k pp1`** (`+22.21%`), **`1,971.5` `l16k pp1`** (`+21.09%`), **`1,228.5` `code_edit pp1`** (`+34.54%`), **`918.2` `l4k pp1`** (`+9.14%`), and **`19.89` `p4k tg2`** (`+10.13%`).
- **Expanded `vram_loan` (`108 -> 436` Slots, `1,325.1 MiB/card`, `4,211` Effective Decode Experts):** Tightens narrow decode guards across `b_hc_alloc`/`b_hc_next_alloc`, `b_norm`, `b_block` (preserving `qr_off`), and `b_qtm` (`ext_ba8_narrow`), and adds **`D.b_y`** tail reclamation (`overlaps_by_loan()` / `check_by_loan_write(b_emb)` + `ensure_tap_slot()`), lifting decode residency to **`4,211`** (`3,775 + 436`) at `c8192` or **`4,119`** (`3,919 + 200`) at `c4096`.
- **Live Elastic VRAM (`--vram-elastic`, `--vram-segment-mib 512`, `POST /v1/vram`):** Backs expert slabs in chunked `VirtualSpan` segments (`decommit_to()` + `amdgpu` TTM sysfs settle poll, `shrunk_dev` bounce guard, `fallback_cands` non-resident regrow refill), returning `409 model_busy` during active generation, reporting `GET /health` `vram_elastic` stats, and freeing **`~24.2 GiB` VRAM** live on shrink (`12,511.7 + 12,264.7 MiB` free) before restoring `3,732/3,732` symmetric slots.

## What's New in `v5.12.0`: Decode Recovery, Prefill Throughput, Radiance `v2.3.0` & VRAM Loan

Full `diag_regime` bisection, 4-arm `batch_b` ablation matrix, ELF/ISA verification, and live ledger are in [`docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md`](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md).

- **ROCm `#9297` Queue-Count Root Cause & Decode Recovery (`AFF_HYBRID_CU_FRAC=1.0`, `6` KFD Queues):** `diag_regime` bisection proved `AFF_HYBRID_CU_FRAC=0.25` forced `hipExtStreamCreateWithCUMask` to allocate `8` live KFD queues (`36.71` vs `48.24 tok/s` `l4k tg2`, `-23.9%`) even with `GPU_MAX_HW_QUEUES=1`. Restoring unmasked `32/32` WGP streams (`6` KFD queues) recovers full decode speed: **`53.58 tok/s`** `l64k tg2` (**`56.95 tok/s`** in `c100_g0_l1`), **`53.00 tok/s`** `l4k tg2`, and **`25.68 tok/s` / `129.02 ms/blk`** `step_c` (**`+14.66%` / `+9.87%` / `+13.13%`** vs `v5.4.0`; `-7.12 ms/blk` vs `v5.11.0`). (Note: `56.25` / `54.94` on the chart came from `v5.8.0`, whereas `v5.4.0` scored `46.73 / 48.24 / 22.70`.)
- **Wave 1 + Wave 3 Radiance `v2.3.0` Prefill & Kernel Suite (`+17.74%..+43.57%` Cold `pp1`, `3,378.4` Strided `pp2`):** Ships `ExpertHeat` O(M×N)/div removal, `AFF_EQUAL_UBATCH=1`, `AFF_FOLD_REPLAY_TAIL=1`, `AFF_COMP_IDX_W8A8=1`, `AFF_IDX_TP_SPLIT=1`, `AFF_PREFILL_FUSE_AR_HC=1`, `prefill_chunk=4096`, `AFF_ROUTER_RANK=split`, plus Radiance `v2.3.0` ports (`AFF_FLASH_EXP2=1`, `AFF_FLASH_KLATE=1`, `AFF_FLASH_LOWM_NOSPLIT=1`, `AFF_DRAFT_FLASH=1`, `AFF_MHC_MIX_FAST=1`, `AFF_ROUTER_TOPK_V2=1`, `AFF_EXPERT_HAD32_DPP=1`, `AFF_TP_AR_PARITY=1`, `AFF_HEAD_GREEDY_LOCAL=1`), driving **`p4k pp1` `+43.57%`** (`799.7`), **`l4k pp1` `+41.65%`** (`922.7`), **`l16k pp1` `+21.88%`** (`1,623.3`), **`l64k pp1` `+17.74%`** (`1,677.9`), **`code_edit pp1` `+29.95%`** (`1,018.3`), and **`l64k pp2` `+27.13%`** (`3,378.4`).
- **Dynamic Prefill-Tail `AFF_VRAM_LOAN=1` (`+108` Slots -> `4,027` Effective Decode Experts) & Ext-Arena Isolation (`fa9267b`):** Borrows idle `b_qtm` prefill tail (`328.2 MiB/card`, `6,224 KiB/slot`) during decode and reclaims + syncs `I.mv[dv]` before prefill; `fa9267b` reserves the decode tail and packs `ext_bydn_`/`ext_ba8_` strictly disjoint from loaned slots while preserving prefill capacities (`bcap_prefill_slot_`/`bcap_prefill_nb_`).
- **Unframed Thinking-Mode Prefix-Cache Continuity (`aadd6b4`) & Piecewise `1 GiB` H2D/D2H (`2915956`):** `split_thinking_fallback()` preserves `reasoning_content` vs `content` separation when Turn 1 closes `</think>` before hitting `max_tokens` (`test_b_think_ckpt` `879/1,992` restored); `hip_memcpy_{h2d,d2h}_pinchunk_async()` chunks transfers across `1 GiB` piecewise-pinned blocks; opt-in `AFF_DSPARK_HIP_GRAPH` & `AFF_PREFILL_STAGER` stay disabled (`=0`) by default after `batch_b` ablation.

## What's New in `v5.11.0`: `gfx1201` Slab, Cache, ISA & Portable AVX

Full power telemetry, 5-arm ablation matrix, QEMU ISA verification, and live ledger are in [`docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md`](docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md).

- **Power & AI-Accelerator Feeding Diagnosis (`141.4 / 152.6 W` avg, `187 / 198 W` max at `96.9% / 96.8%` busy)**: Continuous 1 Hz telemetry proves GPUs already spend ~96–97% active busy time below the 210 W TBP limit due to PCIe Gen3 ×16 hybrid MoE streaming stalls across layers rather than under-dispatched compute. Aggressive preloading (`AFF_DSPARK_PRELOAD=1`) spikes GPU0 instantaneous power to `329 W` on PCIe contention and drops `l16k tg2` from `55.89 -> 36.94 tok/s` (`-33.9%`), so it stays opt-in OFF.
- **2 MiB Dense Weight Slab, KV/SplitK Trim & Auto-Rank Router Rebalance (`+2` Experts -> `3,948` Symmetric)**: `AFF_DENSE_WEIGHT_SLAB=1`, `2 MiB` KV/SplitK slack trim (`346 -> 338 MiB/card`), and `AFF_ROUTER_RANK=auto` reclaim **`-290 MiB` on GPU0** (`dense_vram` `4,252 -> 3,962 MiB`) and raise symmetric shared experts **`3,888 -> 3,938` (`+50` shared, `3,948` total with `10` Card-1 bonus)**.
- **Portable Multi-ISA CPU SIMD Dispatch (`AFF_CPU_ARCH=avx|portable|native`, `AFF_CPU_ISA`)**: Replaces AVX-512 compile-time assumptions with runtime CPUID/XGETBV dispatch across `Scalar`, `Avx1`, `Avx2` (+FMA/F16C), `Avx512`, and `Avx512Vbmi` while defaulting builds to **`AFF_CPU_ARCH=avx`** (SandyBridge+ compatible, `0` ISA leaks in `audit_cpu_isa.py`, verified under QEMU `SandyBridge`..`Icelake-Server` + `qemu64` on `portable`).
- **`gfx1201` Cache Hierarchy & Forced Think-Close BPE Fix**: Lands `AFF_LMHEAD_NT=1`, FP8 GEMM tail prefetch fix, `AFF_GEMM_SWIZZLE=8` across `MTW={1,2}`, `AFF_IDX_SCORE_NT_STORE=1` (`>= 4 MiB`), `AFF_FLASH_LONGCTX_NT=1` (`>= 32 MiB`, retaining safe `__builtin_amdgcn_global_load_tr_b64_v2i32` for V-loads after disassembly caught LLVM `SIInsertWaitcnts` eliding waitcnts on raw `global_load_tr_b64` inline asm), and `</think>\n\n` forced-close BPE alignment (`457d252`). Delivers **`60.78 tok/s` `l16k tg2` (`+9.06%`)**, **`51.51 tok/s` `l4k tg2`**, **`48.13 tok/s` `code_edit` (`95.1%` acc)**, and **`25.04 tok/s` `step_c` (`+6.15%`)**.

## What's New in `v5.10.0`: `/btw` KV Storage, Radiance `v2.2` & DSpark

Full evaluation details, ablations, and live ledger are in [`docs/v5.10.0-kv-radiance22-dspark-benchmark.md`](docs/v5.10.0-kv-radiance22-dspark-benchmark.md).

- **`/btw` KV Storage Verification & `+12` Resident MoE Experts (`3,934 -> 3,946`)**: Confirmed the ephemeral `/btw` (`992b46f2`) KV audit had not been merged into `v5.9.0`; Waves 1–2 landed `AFF_LAZY_BKV=1`, `AFF_KV_ALIGN_COMMIT=1`, `AFF_KV_SKIP_DEAD_NCOMP=1`, `AFF_ALIAS_BG=1`, `AFF_ALIAS_BDX=1`, `AFF_SKIP_SINGLE_ARENA=1`, `AFF_FUSE_IDX_Q=1` (`idx_rope_qat_quant_kernel`), and `AFF_KV_COMMIT_COALESCED=1` (`kv_norm_commit_fp8r_coalesced_kernel`), cutting `prefill arena` (`654 -> 592 MiB/card`) and `compressor+indexer` (`112 -> 102 MiB/card`) to reach **`3,946` live experts** (`3,888` shared `25.3%` + `58` Card-1 bonus / `352.6 MiB`).
- **5-Tier Storage & Radiance `v2.2` (`b6b8751c`) Evaluation (`IQ8R` / `IQR-V4` Rejected)**: Audited `.aff` routed experts (`2.875-bpw` `AFF_Q2P875_Q4` THP N0 pool), dense FP8 linears, FP8 E4M3 `VirtualSpan` KV cache, indexer, and `RIDX` v2 delta prefix cache. Cherry-picked `v2.2`-inspired wins (`AFF_IDX_TOPK_V2=1` `idx_block_max_b8_kernel` + 11-bit radix top-k, `AFF_IDX_CAND_MULTITOK=1`, `AFF_FLASH_SPLIT_V2=1`, `AFF_PCACHE_PIPELINE=1` double-buffered `gather[0..1]` + exact `payload_bytes` delta reads, `AFF_DRAFT_ADAPTIVE_Q1=1`, `AFF_MARKOV_EXACT_PRUNE=1`, `AFF_ENGRAM_SPLIT_GATE=1` cutting 40–45 MiB/tile P2P). Rejected converting weights to `IQR-V4` (~4 bpw trellis -> ~28% fewer resident experts over PCIe Gen3 ×16) or `IQ8R` (`int8 + fwht128` replacing native `gfx1201` hardware FP8 WMMA).
- **DSpark All-VRAM (`384/384`) Sweep Victory**: Sweeping `--dspark-vram-experts` across `{384 (default), 256, 128, ram}` proved host-pooled DSpark hurts both decode (`41.37–44.33` vs `50.42` `l4k tg2`, `41.96–45.24` vs `57.91` `l16k tg2`) and prefill (`-8%..-12%`) due to extra CU-masked `8/32`-WGP hybrid streams under `GPU_MAX_HW_QUEUES=1`; `384/384` remains default with `--dspark-vram-experts N` opt-in.
- **Paired FAST Gains & Opt-In Defaults (`fast_w123_pipe` vs `fast_v590_ctrl`)**: Raises **`l16k tg2` to `57.91 tok/s` (`+5.68%`)**, **`l4k tg2` to `50.42 tok/s` (`+2.15%`)**, cuts **DSpark latency to `133.72 ms/blk` (`-8.25 ms/blk`, `73.98%` acc vs `71.61%`)**, while locking `AFF_POOL_MLOCK=0` (`140.93 ms/blk`) and `AFF_FUSE_WOA_Q8=0` (`141.52 ms/blk`) opt-in OFF in `e0ac5c3`.

## What's New in `v5.9.0`: `gfx1201` Transfer/VRAM Reclamation & `code_edit` Recovery

`v5.9.0` (`e41f0c5`, Wave 12) audits all PCIe, peer-P2P, GDDR6, and `gfx1201` cache/LDS transfer paths (`f0ef744`..`e41f0c5`) while preserving `-ffp-contract=off` (`33/33`), `29,585` audited AMDGPU ELF kernels (`0` new scratch / `0` VGPR spill, `0` flash2 budget violations), and `pcache` fingerprint `0x733de762fee543e6`. See [`docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md`](docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md) for the compression audit, 4-arm ablation matrix, and complete VRAM/benchmark tables.

- **Data Transfer & Compression Audit (Why VRAM Reclamation Beats PCIe Compression)**:
  - `model-moonmath-1017.aff` weights exhibit `7.996 bits/byte` entropy, `0.41%` zeros, `0 B` padding, and `zlib -1` ratio `1.0003`. Lossless compression over PCIe Gen3 ×16 cannot beat zero-copy UVA reads; growing resident GPU MoE capacity (`+121` experts to **`3,934`**) directly removes PCIe transfers.
- **`code_edit` `SuffixGate` v2 & Burst Cap Fix (`45.05 -> 46.43 tok/s`, `+3.06%` vs `v5.8.0`, `+1.95%` vs `v5.7.0`)**:
  - `AFF_SUFFIX_GATE_V2=1` (`src/engine/suffix_draft.h`, `tools/affinity.cpp`) adds `last_rejected` edit-boundary backoff, `proven_verbatim_relock` streak recovery, async `launch_suffix_acquire` overlapping prefill, and `-20 ms` DSpark bypass credit, while Wave 5b ablation caps default `sfx_burst_max` at `sfx_max` (`12`) rather than `15` to lift acceptance from `93.7%` (`32` blk) to **`95.1%` (`25` blk, `10.24 tok/blk`)**.
- **Wave 2 VRAM Reclamation, `VirtualSpan` Indexer & TP=2 Sharding (`~518–520 MiB/card`, `+121` Experts -> `3,934`)**:
  - `AFF_HC_INPLACE=1`, `AFF_DENSE_ARENA_ALIAS_V2=1`, `AFF_SKIP_SINGLE_ARENA=1`, `AFF_MOE_CROSS_ALIAS=1`, `AFF_MOE_PLAN_FAST=1`, `AFF_IDX_COMPACT_ALLOC=1`, `AFF_IDX_VMEM=1`, `AFF_ENGRAM_TP_SHARD=1`, and `AFF_MTP_PROJ_TP_SHARD=1` reclaim `144 MiB/card` dense, `38 MiB/card` draft dense, `254/256 MiB/card` prefill arena, and `106 MiB/card` compressor+indexer at `[355, 356]` MiB free VRAM (`4219d19`, `f5c0c8f` close `b_qr_cap_`, `d==0u` `tm_direct`, and final-tile `ev_eng_done` peer waits).
- **Wave 3/4 Fusions & Opt-In OFF Guardrails (`AFF_MARKOV_PERSIST=1`, `AFF_FLASH_4WAVE_RESOLVE=1`, `AFF_FUSE_BATCH_KV_NORM_PREFILL=1`, `AFF_PREFILL_FUSE_HC_Q8=1`, `AFF_PREFILL_FUSE_AR_HC=1`)**:
  - Boosts **`step_c` to `23.16 tok/s` (`+3.30%`)**, **`l16k tg1` to `46.96 tok/s` (`+9.18%`)**, **`p4k tg2` to `17.81 tok/s` (`+5.63%`)**, and **`l64k pp2` to `2,716.2 tok/s` (`+2.11%`)**, while Wave 5b ablation locks `{AFF_GFX12_CACHE_HINTS, AFF_FP8_GEMM_V2, AFF_EXPERT_DECODE_V2, AFF_TP_AR_FIXED_TOK}` opt-in OFF (`=0`) after isolating `req00` `0/9` and `-7%` decode loss exclusively to those four flags.

---

## What's New in `v5.8.0`: `gfx1201` Rust/HIP/AVX2 & VRAM Arena Optimization

`v5.8.0` (`ecfb36d`, Wave 11) targets `gfx1201` cache locality, Wave32 wave/LDS intrinsics, GPU workspace aliasing, Rust suffix-automaton acceleration, and Skylake-SP AVX2 host gathers (`b071d49`..`ecfb36d`) while preserving `-ffp-contract=off` (`33/33`), `4,021` AMDGPU ELF kernels (`1,009` in `affinity`, `0` scratch / `0` VGPR spill), and `pcache` fingerprint `0x733de762fee543e6`. See [`docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md`](docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md) for hardware analysis, RC2 ablation findings, and full benchmarks.

- **VRAM Arena & Gather-Only Indexer Compaction (`+95` Experts -> `3,813` Live)**:
  - `AFF_BATCH_ARENA_ALIAS=1`, `AFF_DENSE_ARENA_ALIAS=1`, `AFF_ROUTE_WT_ALIAS=1`, `AFF_SKIP_BOUNCE_PIN=1`, and `AFF_IDX_CAND_GATHER=1` shrink `prefill arena` from `1,100 / 1,102 MiB` to **`908 / 910 MiB`** (`-192 MiB/card`) and `compressor + indexer` from `442 / 442 MiB` to **`218 / 218 MiB`** (`-224 MiB/card`), raising live GPU-resident routed MoE capacity from `3,718` to **`3,813`** (`3,723` shared + `90` Card-1 bonus `547.1 MiB`) at `[356, 357] MiB` free VRAM (`test_v41_indexer` Test 4: `7/7` bit-exact parity).
- **AMDGCN Pure-LDS/DPP16 Primitives & `gfx1201` Kernel Fusions**:
  - Introduces pure-LDS `lds_barrier()` (`s_waitcnt lgkmcnt(0); s_barrier`), DPP16 `wave_reduce_{add,max}_dpp`, radix GPU sampler (`AFF_SAMPLER_FAST=1`), token-major head / fast quant / inline BF16 split-K / narrow MoE plan / DPP16 TP HC (`AFF_HEAD_TM_FAST=1`, `AFF_QUANT_FAST=1`, `AFF_BF16_SPLIT_INLINE=1`, `AFF_MOE_PLAN_NARROW=1`, `AFF_TP_HC_DPP=1`, `AFF_TP_SCRATCH_FP8=1`), narrow `kv_norm_commit_batch` fusion (`AFF_FUSE_BATCH_KV_NORM=1` gated to `b_nb_ <= kNarrowTok` with 64-stripe `1e-4f` determinism), multi-token/narrow indexer (`AFF_IDX_DEC_MULTITOK=1`, `AFF_IDX_NARROW=1`), `AFF_MOE_BUCKET_CAPS=1`, `AFF_HYBRID_TILE128=1`, and `AFF_BEGIN_BF16=1`.
- **Rust Staticlib SAM + AVX2 Engram & Host C++20 Speedups**:
  - Compiles `src/rust_accel/lib.rs` into `libaff_rust_accel.a` (`AFF_RUST_SAM=1`: O(n) suffix automaton with inline 4-edge transitions and top-2 heavy-hitter `NodeStats`) for `SuffixDraftIndex` and DRY n-grams, alongside cached BPE (`AFF_FAST_BPE=1`), 256-bit AVX2 `EngramTables::gather_mxfp8` + async decode overlap (`AFF_ENGRAM_ASYNC_DEC=1`), parallel prefix-cache restore (`AFF_PCACHE_PAR_RESTORE=1`), worker NUMA0 pinning (`AFF_PIN_NUMA0=1`), and fast SSE `json_escape`.
- **Empirical `gfx1201` Cache & Placement Tuning (`ecfb36d`)**:
  - Locks `AFF_DENSE_NT_LOAD=0` default OFF (preserving `gfx1201`'s 64 MiB MALL + 8 MiB L2 on reused dense/GEMV/KV-Q-O/MTP weights while leaving streaming routed-expert `ld_nt` intact) and `AFF_BONUS_D2D=0` default OFF (pinning Card-1's `90` bonus shards statically on TP2). Together these recover **`+30%+`** decode (`l4k tg2`: `41.50 -> 54.94 tok/s`).
- **Verified Clean Benchmarks (`ecfb36d`, `--default-effort 60`, `N0=100%`)**: **`56.25 tok/s` `l64k tg2`** (**`+12.12%`** vs `v5.7.0` `50.17`), **`54.94 tok/s` `l4k tg2`** (**`+8.64%`** vs `50.57`), **`52.77 tok/s` `l16k tg2`** (**`+19.09%`** vs `44.31`), **`1,440.2 / 2,660.0 tok/s` `l64k pp1/pp2`** (`+1.98% / +2.53%`), and **`22.42 tok/s` / `138.70 ms/blk` `step_c`** (**`+8.31%`** vs `v5.7.0` `20.70` / `148.78`).

---

## What's New in `v5.7.0`: Wave 2 DSpark, FP8 & PCIe Optimizations (`W2-1..W2-9`)

`v5.7.0` (`b223f20`) implements Wave 2 optimizations across DSpark Markov sampling/communication, widened batched FP8 LM-head dispatch, sparse `ActRing` PCIe telemetry, fused MoE gate+up launches, narrow RMSNorm reuse, and direct E4M3 query staging into Flash Attention while keeping `-ffp-contract=off` (`33/33`), `706` `gfx1201` kernels (`0` scratch / `0` VGPR spill), and `pcache` fingerprint `0x733de762fee543e6` intact. See [`docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md`](docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md) for the ablation matrix, ELF audit, and clean verification suite.

- **DSpark Markov FP8 Row-Split, UVA `w1` & P2P Spin-Reduce (`W2-1`, `W2-2`, `W2-3`)**:
  - `AFF_MARKOV_W2_FP8=1` quantizes `mtp_markov_w2` row-split per card (`16.0 MiB/shard` vs `31.6 MiB/shard` BF16) with `markov_step_fp8_g128_hip`; `AFF_MARKOV_W1_UVA=1` maps replicated `mtp_markov_w1` via pinned UVA host RAM (`63.1 MiB`, `0 MiB VRAM/card`), shrinking DSpark dense weights (`474/468 -> 362/356 MiB`, `5.22 GiB` total) and adding **`+19` resident experts (`3,699 -> 3,718`)**; `AFF_MARKOV_P2P_SPIN=1` reduces cross-card top-k candidates with `markov_combine_p2p_kernel` and fine-grained spin flags (`test_gpu_ports` Test 30).
- **Batched FP8 LM Head `T=9..16` & Direct BF16 `head_sample` (`W2-4`, `W2-6`)**:
  - Extends `matvec_fp8_g128_multix_hip` to `T=1..16` (`AFF_LMHEAD_FP8_MAX_T=16`, up from `8`) and writes direct BF16 `y_bf16` logits (`AFF_HEAD_SAMPLE_BF16=1`) when `head_sample` consumes BF16.
- **Opt-In BF16 Wire TP=2 All-Reduce (`W2-5`: `AFF_AR_HC_BF16=0` default)**:
  - Adds `Bf16Wire` template variants (`uint2` BF16 wire vs `float4` F32, `test_gpu_ports` Test 29), kept opt-in (`0` default) after Phase 2/2B ablation proved target-layer BF16 wire rounding degraded speculative warmup (`req00 0/3`, `0.46 s`) and `step_c` (`168.52 ms/blk`); disabling it restored `req00 2/2` (`0.25–0.27 s`) and accelerated `step_c` to `144.09 ms/blk` (`22.13 tok/s`).
- **Sparse `ActRing`, Fused MoE Gate+Up Launch & Direct E4M3 Flash `Q` (`W2-7`, `W2-8`, `W2-9`)**:
  - `AFF_ACT_RING_V2=1` moves `ActRing::head` to GPU (`act_dev_head_`) and emits compact wave-ballot `(exp, cnt)` `ActEntry` records (`test_gpu_ports` Test 31); `AFF_MOE_FUSE_GU_LAUNCH=1` launches gate+up `expert_gemm_wmma_kernel` tiles via `grid.z` (`tiles2`) alongside `AFF_NARROW_RMS_NORM=1`; `AFF_FLASH_Q_E4M3=1` stages E4M3 `Q` + `q_scales` directly into `flash_kernel` LDS via `batch_head_rope_q8_tr_hip` (tightening `flash_kernel<2>` to `230` VGPRs @ `occ=6`).
- **Verified Clean Benchmarks (`b223f20`, `--default-effort 60`, `N0=100%`)**: **`code_edit tg2 = 45.54 tok/s`** (**`+6.18%`** vs paired `arm2_v562` `42.89`, **`+4.09%`** vs clean `v5.6.2` `43.75`), **`l4k tg2 = 50.57 tok/s`** (`+3.54%` vs `arm2_v562`; `53.79` in Phase 2B), **`l64k pp1 / pp2 / tg2 = 1,412.3 / 2,594.3 / 50.17 tok/s`** (`+2.42% / +2.57% / +2.14%`), `l16k tg1 = 46.73` (`+5.51%`), `p4k pp2 / tg2 = 440.4 / 21.82` (`+5.28%` / `+0.51%`), `step_c = 148.78 ms/blk` (`20.70 tok/s` clean; `144.09 ms/blk` / `22.13 tok/s` in Phase 2B). Verified **`12/12` offline CPU `ctest`**, **`5/5` GPU suites** (Tests 29–31, 15–18) + RC1 `2/2` fallback-OFF, **`706` / `705` / `701` AMDGPU ELF kernels (`0` scratch / `0` VGPR spill)**, `DRY 3/3`, `probe_bug567`, `N0=100%`, `0` `hipError`, `3.565 s` KFD release, and live `:8000` smoke `'391'`.

---

## What's New in `v5.6.2`: DSpark Bug Fixes, Shared FP8 LM Head & Wave 10A Quick Wins

`v5.6.2` (`1676e05`) resolves router/loop/sampling bugs uncovered during a deep DSpark & PCIe audit and adds five low-risk VRAM/kernel optimizations while leaving `-ffp-contract=off` (`33/33`), `673` `gfx1201` kernels (`0` scratch / `0` VGPR spill), and `pcache` fingerprint `0x733de762fee543e6` intact. See [`docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md`](docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md) for the 8-arm ablation matrix and full verification ledger.

- **Router & Teardown Correctness (`BUG-1`, `BUG-2`, `~DenseGpu()`)**:
  - `router_scratch()` and `batch_router_topk()` use a uniform `r_bias_stride = std::max(r_max_expert_, n_expert)` with bounds checking (`n_expert <= D.r_bias_stride`) so draft stages (`n_expert=128`) never overwrite target layers 13/14 biases (`n_expert=384`).
  - `bind_layer_common()` sizes `ffn_gate_inp` from `desc.rows` (`ne`) rather than `cfg.n_expert` (fixing the `2.50 MiB` draft `mmap` over-read), and `reg_router`/`router`/`batch_router` compute `router_band()` per call alongside dynamically grown `d_rlog_cap`.
  - `~DenseGpu()` and `idx_grow()` avoid freeing interior aliases (`b_rwt`/`b_rn`, `h_rwt`/`h_rn`), add missing `b_conf`/`b_hcp` frees, and use `hipHostFree` on `hi_w`/`hi_nc`/`hi_ncb`.
- **Dynamic Repeat Penalty, DRY Scope & Mantra Loop Guards (`BUG-5`, `BUG-6`, `BUG-7`)**:
  - `AFF_REPEAT_PENALTY_DYNAMIC=1` refreshes `vb.penalty_ids` every block and exempts `eos`, `think_marker_ids`, and DSML `dry_exempt_ids`; DRY relaxes the `2x` prompt-verbatim threshold only after `</think>` (`!in_think`); `ThinkingBudget` adds `short_low_novelty` (`AFF_THINK_SHORT_NOVELTY_*`) alongside `short_loop` (`SPAN=16`, `REPEATS=3`) and `AFF_THINK_FREEZE_DISTINCT=56` (verified in `thinking_budget` Scenario 7 and `probe_bug567.py`).
- **Wave 10A Quick Wins (`C4`, `C1`, `A1`, `B4`, `D1`)**:
  - **Shared FP8 LM Head (`C4`) & Rank-0 Router (`C1`)**: Removes `-e AFF_DRAFT_HEAD_INT4=1` from deploy manifests (DSpark shares the `320.6 MiB/shard` FP8 target head) and keeps routers on Rank 0 (`AFF_ROUTER_RANK0_ONLY=1`), growing residency by **`+55` (`3,644 -> 3,699` live experts)** at `[354, 354]` MiB free VRAM.
  - **Kernel & Speculative Tuning (`A1`, `B4`, `D1`)**: Locks `ar_blk=32` (`AFF_AR_FIXED_BLK=32`) for narrow `RegForm` batches (`nb <= 16 && live <= 16`) to stop `tp_sync_on_grid_change` host sync stalls; converts `attend_body<DT==4>` to `2× e4m3_decode_pk` with `AFF_DRAFT_ATTN_NHB=2`; and adds `AFF_ADAPTIVE_COST_RESCALE=1` proportional `cost_ema` scaling.
  - **Verified Clean Benchmarks (`1676e05`, `--default-effort 60`, `N0=100%`)**: `l4k tg2 = 50.04 tok/s` (`+7.7%` vs `v5.6.1`), `l16k tg2 = 49.75 tok/s` (`+7.0%`), **`l64k tg2 = 51.52 tok/s`** (`+10.1%`, `47.79` cold `tg1`, `1,405.8` `pp1` / `2,585.5` `pp2`), `p4k tg2 = 21.24 tok/s` (`+16.5%`), `code_edit tg2 = 43.75 tok/s` (`8.00 tok/blk`), and `19.90` clean / `23.48` ablation `step_c`. (`PCIe #5` / `StageRing::fit` hysteresis was benchmarked and withheld due to `-2%..-4.6%` prefill/decode regressions.)

---

## What's New in `v5.6.1`: Dynamic DSpark-Aware `SuffixGate`

`v5.6.1` (`3f29dbf`, `cfcbb18`) adds [`SuffixGate`](src/engine/suffix_draft.h) in front of `SuffixDraftIndex` (`R6`) in [`tools/affinity.cpp`](tools/affinity.cpp) so bare 4-token and cold 5-token prose collisions stop preempting GPU DSpark while repetitive code edits keep up-to-12-token draft bursts:

- **Utility + Anchor-Length Guard (`AFF_DRAFT_SUFFIX_DYNAMIC=1`, `AFF_DRAFT_SUFFIX_GAIN=1.05`)**: Requires `prop.match_len >= min_match + 2` (`>= 6`) cold (`min_match + 1` once `steps > 0 && miss_streak == 0 && acc_ema >= 0.80f`) and compares `(1 + prop.expect * acc_ema) / cost_ema[prop_nd + 1]` against `(1 + dspark_exp_acc) / cost_ema[B + 1] * sfx_gain`.
- **Empirical `acc_ema` + Cooldown**: Blends `acc_ema = 0.55 * acc_ema + 0.45 * (k / nd)` (`0.90f` init) and arms exponential miss cooldown (`2, 4, 8, 16`) on `< max(2, nd/2)` accepts (cooldown breakout requires `acc_ema >= 0.65f`).
- **4-Arm Benchmark Summary (`--default-effort 60`, NUMA Node 0 `N0=100%`)**: Recovers **`23.59 tok/s`** 4-prompt `step_c` DSpark mean (`79.35%` acc, **`3.605 tok/blk`** — matches `pure_dspark` `23.63`, **`+19.7%`** vs `v5.6.0` `19.70`, **`+3.9%`** vs `v5.4.0` `22.70`), reaches **`43.51 tok/s`** `code_edit` (`99.6%` acc, **`8.00 tok/blk`**), **`46.81 tok/s`** `l64k tg2`, **`46.48 tok/s`** `l4k`/`l16k`, and **`18.23 tok/s`** `p4k tg2`. See [`docs/v5.6.1-suffix-gate-benchmark.md`](docs/v5.6.1-suffix-gate-benchmark.md).

---

## What's New in `v5.6.0`: Wave 9 FP8 E4M3 Native Conversions (`F1–F8`), NUMA `SYS_NICE` & Effort 75

`v5.6.0` converts remaining hot dense, Engram, attention-output, all-reduce, and target LM head stages onto native `gfx1201` hardware FP8 E4M3 (`F1–F8`), adds `--cap-add SYS_NICE` for NUMA Node 0 `host_pool` page pinning, and sets `--default-effort 75` in deploy manifests while preserving `-ffp-contract=off` (`15/15` `aff_gpu` & `27/27` `aff_format`) and cross-version prefix-cache fingerprint `0x733de762fee543e6`. Full gates, kernel traces, paired benchmarks, and bimodal boot notes are in [`docs/v5.6.0-fp8-e4m3-benchmark.md`](docs/v5.6.0-fp8-e4m3-benchmark.md).

- **`F1` Sparse Indexer `idx_wq_b` FP8 (`AFF_IDX_WQB_FP8=1`, `baf61cd`)**: Preserves preshuffled FP8 weights on `idx_wq_b` (`(cols % 128) == 0`) and dispatches `batch_quant_tm_fp8_hip` + `batch_gemm_fp8_hip` across `indexer_one` and `batch_indexer_q`.
- **`F2` Grouped Block-32 `attn_out_a` Direct FP8 Path (`AFF_ATTN_OUT_A_FP8=1`, `b1e65c4`, `baf61cd`)**: `batch_attn_out_prep_fp8_hip` converts `[nb][ng * group_dim]` F32 heads to BF16 in LDS, applies inverse RoPE, quantizes per-32 UE8M0, and feeds `batch_gemm_fp8_grouped_b32_hip` (`ps` preserved on `attn_out_a`); cuts `b_attn_out` from `211.71` to **`158.40–159.55 us/call`** (**`-25.2%`**).
- **`F3` DSpark `mtp_main_proj` FP8 Quantized Tap (`AFF_MTP_PROJ_FP8=1`, `b1e65c4`, `baf61cd`)**: `batch_quant_tm_fp8_hip(..., n_live)` zeroes padded rows `tok >= n_live` (`0x00` E4M3, `1.0f` scale) so `draft_mtp_proj` feeds `batch_gemm_fp8_hip(..., ps=true)` directly without `draft_transpose_pad_kernel` (`64/64` exact parity, `4.27 vs 4.27 tok/blk`).
- **`F4` Packed Hardware E4M3 TP=2 All-Reduce (`6383b19`)**: Uses clamped 4-byte `pack4_e4m3` (`v_cvt_pk_fp8_f32`) and `e4m3_decode_pk` in `tp_ar_fp8_kernel` and `tp_ar_fp8_staged_kernel` while preserving ascending rank accumulation order.
- **`F5` Raw MXFP8 Engram H2D + On-GPU Requant (`AFF_ENGRAM_RAW_H2D=1`, `b1e65c4`, `baf61cd`)**: `EngramTables::gather_mxfp8` streams raw MXFP8 rows over H2D (`raw_mxfp8_stride()`) and `engram_mxfp8_requant_fp8_hip` (`11` VGPRs, `16` occ) requantizes on device (`64/64` parity, `--max-layers 15` `129,280/129,280` `rmse=0.0`).
- **`F6` Group-128 FP8 E4M3 Target LM Head (`AFF_LMHEAD_FP8=1`, `b1e65c4`, `baf61cd`, `54692df`)**: Chunk-quantizes (`quantize_bf16_to_fp8_g128_hip`, `320.6 MiB/shard` vs `483.6 MiB/shard` `bf16x12`) and executes via `matvec_fp8_g128_multix_hip`; cuts `b_mv_host` `77.29 -> 48.74–48.99 us/call` (**`-36.9%`**, host wait `119.89 -> 17.22 ms`, **`-86%`**), passes logits/KL gates (`top1_match=True`, `cos_sim=0.999905`, `kl_ref_cmp=0.001601 <= 0.005`, `DRY 3/3`), expands residency **`+27` (`3,617 -> 3,644` live)**, and is promoted to default ON in `54692df`.
- **`F7` Hardware `e4m3_enc` & Subnormal Carry Fix (`6383b19`)**: Uses `v_cvt_pk_fp8_f32` in `device_math.h` `e4m3_enc` (with clamped `e4m3_enc_sw` fallback) and fixes the `[7.5*2^-9, 8*2^-9)` subnormal carry `0x08` across `device_math.h`, `attention_gpu.hip`, and `attn_flash.hip`; cross-version `pcache` restore from `v5.5.0` passes (`3,584/4,026`, `7/7` blocks, `0` warnings).
- **`F8` 2-Wide Norm-Quant & Uniform `AFF_O_FP8_QDQ=1` (`b1e65c4`, `baf61cd`)**: Uses 2-wide `cvt_pk_fp8_f32` in `batch_rms_norm_q8_kernel`, `hcn_norm_kernel`, and `hcn_norm_v41_kernel`, and defaults `o_fp8_qdq_enabled()` (`AFF_O_FP8_QDQ=1`) ON across both `attn_out` and `batch_attn_out`.
- **NUMA Node 0 `SYS_NICE` & Effort 75 (`2abc33f`, `54692df`)**: `--cap-add SYS_NICE` unlocks `SYS_mbind(MPOL_PREFERRED -> node 0)` (`rc=0`, `47,804,160 / 47,804,160` = `100.0%` of `host_pool` on Node 0 alongside both R9700 GPUs; `Engram` safely spills to Node 1 at `0.00 pgscank/s`); deploy manifests default `--default-effort 75` (`eff75_smoke`: `req00=0.43 s`, math `25.43 tok/s`, JSON `tool_calls` `16.40 tok/s`, `0` aborts, `kfd_release_s=3.105 s`).
- **Paired Cold-Start NUMA-Local Results (`--default-effort 60`, ZERO `AFF_LMHEAD_FP8` override)**: vs NUMA `v5.5.0`, `v5.6.0-rc2` improves `p4k tg2` **`+5.1%`** (`17.21`), `l4k` **`+4.1% pp1` / `+6.8% tg1` / `+3.4% tg2`** (`45.65`), `l16k` **`+3.0% pp1` / `+8.1% tg1` / `+8.4% tg2`** (`43.81`), `l64k` **`+3.6% pp1` / `+2.7% pp2` / `+12.1% tg2`** (`44.47`), `code_edit tg2` **`+3.7%`** (`41.50`), `step_c` 4-prompt DSpark **`+2.0%`** (`19.70`), and `step_d turn4_100k_cached` **`+16.7%`** (`22.74`, `0.914 s` TTFT); **`673` `gfx1201` kernels (`0` scratch, `0` VGPR spill)** and **`16/16` full `ctest` (`11/11` CPU + `5/5` GPU)** PASS.

---

## What's New in `v5.5.0`: Radiance Wave 8 Ports (`R1–R7`)

`v5.5.0` ports seven RDNA 4 (`gfx1201`) and speculative-decoding optimizations (`R1–R7`) from Radiance onto `v5.4.0` while keeping `-ffp-contract=off`, bit-exact BF16 target LM head behavior, and prefix-cache fingerprint `0x733de762fee543e6` intact. Full ablations, ISA audit, and Stage B2 paired benchmarks are in [`docs/v5.5.0-radiance-port-benchmark.md`](docs/v5.5.0-radiance-port-benchmark.md).

- **`R1` Pure-LDS Barriers & Fine-Grained Fences (`e9279b1`, ON)**: Replaced redundant `__syncthreads()` and `__threadfence()` calls with `aff::lds_barrier()`, `s_wait_storecnt 0x0`, and agent-scoped acquire/release fences across `indexer_gpu.hip`, `batch_kernels.hip`, `digest.hip`, `dense_gpu.hip`, and `tp_allreduce.hip`.
- **`R2` Coded BF16 TP=2 All-Reduce (`e9279b1`, `AFF_TP_AR_CODED=0` opt-in)**: Lossless 12.125-bit exponent-delta codec (`TpReduce::Coded`, 64-elem groups + `0xFF` raw fallback); reduces KL divergence by **`-54.8%`** vs FP32 at `~2.5%` 64K prefill throughput cost, locked opt-in (`0` default).
- **`R3` Register-Form AR+HC Expand & Early Wake Store (`e9279b1`, ON)**: `AFF_AR_REG_FORM=1` retains up to `kRegCap=12` `block` elements per thread in VGPRs across peer sync (`RegForm`) and `AFF_AR_WAKE_STORE=1` posts early peer wakes before `seq_ctrs` atomic increments (`AFF_AR_FAST_REL=0` default).
- **`R4` Pre-Collapsed AR + V4.1 RMSNorm Fusion (`e9279b1`, `2df7638`, ON)**: `AFF_FUSE_AR_RMSNORM=1` fuses `collapse+sq` (`HasPreCollapse`) into `tp_ar_batch_hc_expand_kernel` for `nb=16` narrow batches, followed by `batch_hc_norm_v41_only_hip` / `batch_hc_head_norm_only_hip` (eliminating `hcn_v41_collapse_sq_kernel`).
- **`R5` Lossless 12.25-bit `bf16x12` Target LM Head (`e9279b1`, `2df7638`, ON)**: `AFF_LMHEAD_BF16X12=1` packs target `output` weights in 32-col K-block SoA planes + host CSR escape tables (`±0.0`/subnormals/`±Inf`/span `>= 15`), matching BF16 bit-for-bit across `matvec_bf16x12_multix_hip` and `batch_gemm_bf16x12_hip` while adding **`+24` resident experts (`3,593 -> 3,617`)**.
- **`R6` Incremental SuffixDecoding + Depth Stop (`27d1402`, ON)**: `src/engine/suffix_draft.h` (`AFF_DRAFT_SUFFIX=1`, `MIN_MATCH=4`, `MIN_SCORE=0.35`, `MAX=12`, `MIN_EXPECT=2.0`) runs on CPU ahead of `dspark_draft` for zero-GPU-cost proposals up to `15` tokens (`+43.1%` `code_edit`), paired with `AFF_DRAFT_DEPTH_STOP=1`.
- **`R7` Side-Band Infinity Cache Prefetch (`e9279b1`, `2df7638`, `AFF_PREFETCH_BESIDE=0` opt-in)**: Streams upcoming layer/head weights beside `tp_ar_batch_hc_expand_kernel` (`AFF_PREFETCH_MB=8`, `AFF_PREFETCH_BLOCKS=16`); locked OFF (`0`) after ablation measured `-15.5%` to `-33.2%` regression under PCIe 3.0 x16 / CU contention.
- **Stage B2 Paired Results & Verification**: Warm `tg2` reaches **`43.16`** (`l4k`, `+25.5%`), **`44.55`** (`l16k`, `+31.9%`), **`43.70`** (`l64k`, `+36.2%`), and **`40.27 tok/s`** (`code_edit`, `+43.1%`); 4-prompt DSpark **`+0.4%..+15.3%`**; `80K -> 123K` multi-turn **`+45.9%` `turn3` / `+43.6%` `turn4`**; **`599`** `gfx1201` kernels (`0` scratch, `0` VGPR spill; `8` unused `NH=8` SGPR->VGPR only, V4.1 `NH=4` `0` spill); **`11/11` CPU `ctest` + `5/5` GPU + fallback-OFF + `64/64` static-placement parity PASS**; `DRY 3/3`, `</think>` `653/653` restored, `64`-block stride verified at `64K`/`80K`, and KFD release `3.298 s`.

---

## What's New in `v5.4.0`: `gfx1201` Stabilization, Zero-D2H Pool & Agentic Fixes

`v5.4.0` fixes RDNA 4 (`gfx1201`) KFD multi-queue / multi-SE decode variance, removes D2H placement writeback, adds MoE/dense/indexer/Engram HIP optimizations, and hardens agentic prefix caching and DRY sampling. Full tables and ablation logs are in [`docs/v5.4.0-optimization-and-engine-assessment.md`](docs/v5.4.0-optimization-and-engine-assessment.md).

- **Deterministic `gfx1201` FAST Mode (`GPU_MAX_HW_QUEUES=1` + `0x000000ff`)**: Collapsing normal HIP queues to `1` on `gfx12xx` (`10` KFD queues vs `16`) and constraining the hybrid PCIe stream to `0.25` contiguous (`8/32 WGPs` on SE0 only) removes the `+17–26 us` per-kernel ROCm/TheRock `#9297` penalty and 16-WGP multi-SE stalls (`6/6 = 100%` FAST runs at `43.9–48.2 tok/s` vs bimodal `28–45 tok/s`).
- **Zero-D2H Full Host Pool & `+76` Resident Experts**: `AFF_POOL_FULL=1` pins all `15,360` experts (`182.4 GiB` 2 MiB THP), eliminating `136+ GiB` D2H eviction writes and growing VRAM residency from `3,487` (`v5.3.0` clean) to **`3,563` resident experts**.
- **MoE, Dense, Indexer, TP2 & Engram Kernels**: Branchless `kHalfTR`, `stage_a` prefetch, `s_tok` LDS hoist, wider scatter grid, pre-allocated split-K/compressor buffers, live-only `AR + hc_post` expand fusion, `K_VECS_PADDED` indexer + narrow verify, flash DPP reduction, W8A8 Engram `wkv`, and hardware FP8 QDQ.
- **Agentic Prefix Cache & Verbatim DRY Fixes**: Pinned async batched KV I/O, post-SSE publish, chunk-aligned `64`-block stride (`33,792` tok) and `</think>` checkpoints across key-reordered `tool_calls`, `AFF_DRY_GEN_ONLY=1`, `AFF_DRY_RESET_ON_THINK_CLOSE=1`, `dry_min_repeats=4` with `2x` prompt-verbatim `(ng+1)`-gram protection, and `reasoning_tokens` reporting.
- **Engine Assessment (`gfx1201` Dual R9700 + Dual Xeon 8160)**: `affinity v5.4.0` (`45.8–48.2 tok/s` warm decode, `1,300–1,409 tok/s` prefill at `2.875 bpw`) remains substantially faster and higher fidelity than `mw00/project-maya v1.1.70` (`34.0 / 444 tok/s` at `1.63 bpw`).

---

## What's New in `v5.3.0`: RDNA 4 (`gfx1201`) HIP Kernel Deep Dive

`v5.3.0` focuses on `src/gpu/*` kernel efficiency, RDNA 4 Wave32 hardware intrinsics, VGPR/LDS occupancy boundaries, and PCIe TP=2 communication overlap without changing model numerics (`-ffp-contract=off`, BF16 target LM head, and `pcache` fingerprint `0x733de762fee253e6` preserved).

### Wave A: Zero-Functional-Change Primitives & Launch Overhead (`dfb34cb`)

`19 files changed, +3,161 / -878` across `src/gpu/*`, `Dockerfile`, and `tests/test_gpu_ports.hip`:

- **Local-only workgroup barriers (`lds_barrier()` in [`src/gpu/hip_common.h`](src/gpu/hip_common.h))**: Replaced global-draining `__syncthreads()` at pure-LDS producer/consumer boundaries across `attention_gpu.hip`, `batch_kernels.hip`, `dense_gpu.hip`, `expert_kernel.hip`, `indexer_gpu.hip`, and `sampler_gpu.hip` with `__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local")` + `s_barrier` + `ACQUIRE`, eliminating unnecessary VMEM drain stalls.
- **Wave32 DPP16 lane exchanges (`dpp_xor_lane<Lane>()` in [`src/gpu/hip_common.h`](src/gpu/hip_common.h))**: Replaced `ds_bpermute_b32` LDS crossbar shuffles with `__builtin_amdgcn_update_dpp` (`row_xmask` for XOR offsets `{1, 2, 4, 8}`) and `__builtin_amdgcn_permlanex16` (offset `16`), powering `wave32_shuffle_xor`, `wave_reduce_sum_dpp`, `wave_reduce_max_dpp`, `batch_kernels.hip`, `expert_kernel.hip`, and `indexer_gpu.hip`.
- **`gfx1201` 2048-wave cliff guard (`safe_grid_blocks()` in [`src/gpu/hip_common.h`](src/gpu/hip_common.h))**: Guards persistent/grid-stride launches against wave-slot multiples near `mod 2048` (`[2016..2047]`) across the 64 CUs × 2 SIMDs × 16 wave slots = 2,048 hardware wave slots on `gfx1201`.
- **Occupancy hints (`AFF_WAVES(n)`) & vectorized HC all-reduce ([`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip))**: Added `hc_expand_ar_vec_kernel` and `hc_add_ar_vec_kernel` (`float4` vectorized global/peer scratch ops + `__builtin_amdgcn_s_sleep(1)` spin-wait backoff).
- **Zero-padding / packing & transfer cuts ([`src/gpu/dense_gpu.hip`](src/gpu/dense_gpu.hip))**:
  - `route_publish` + `pack_route_wt_kernel`: packs live `(sel, wt)` pairs tightly when `2 * b_live_ <= b_cap_` rather than pushing full-capacity padded route buffers over PCIe.
  - `batch_head_sample` (`pack_tm`, `head_pack_tm_kernel`, `head_unpack_tm_kernel`): packs `[nr, n]` logits token-major into `b_q` scratch on `n < b_nb_` before rank-to-rank `hipMemcpyPeerAsync` (shrinking decode cross-GPU logit copies when `n=1..5` inside `b_nb_=16`).
  - `draft_transpose_pad_kernel`: fuses zero-fill + transpose into `b_dx` for DSpark projections.
  - `quant_act_swiglu`: reuses `b_q` arena scratch when aligned (`dim % 128 == 0`) to cut temporary buffer traffic.
  - `batch_begin`: zeroes only the `[n_live, nb)` padding tail after `hipMemcpyAsync` rather than re-zeroing `[0, nb)` before host-to-device copy.
  - Flash-path indexer (`indexer_one` / `batch_indexer`): skips redundant byte-mask writes when attention consumes compact admission lists directly (`gather && flash_ok`).
- **Async placement check, keepalive & vmem ([`src/gpu/static_placement.hip`](src/gpu/static_placement.hip), [`src/gpu/keepalive.hip`](src/gpu/keepalive.hip), [`src/gpu/vmem.hip`](src/gpu/vmem.hip))**:
  - Replaced blocking per-512-layer `hipMemcpy(&S, plan_st_[dv], ...)` `MoePlanStatus` readback with non-blocking pinned `hipHostMalloc` + `hipEventQuery` (`plan_h_st`), skipped pooled expert kernel launch groups on cards/layers with zero pooled residents (`pooled_layer_cnt`), and added `lead_gate` idle bypass (`AFF_LEAD_GATE_IDLE=0` default).
  - Wired `keepalive_notify_active()` into dense entrypoints so the low-priority GPU keepalive thread skips redundant launches during active compute, and switched aligned `VirtualSpan::commit_to` zeroes to `hipMemsetAsync`.
- **Parameterized `Dockerfile`**: `ARG BASE_IMAGE=docker.io/rocm/dev-ubuntu-24.04:10.1.0-full` enables side-by-side ROCm 10.1 vs 10.2 container builds.

### Wave B: FP8 4×2 Prefill, Inline Split-K, Staged TP2 All-Reduce & VGPR/LDS Tuning (`c20ed32`)

`6 files changed, +801 / -136` across [`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip), [`src/gpu/tp_allreduce.hip`](src/gpu/tp_allreduce.hip), [`src/gpu/attn_flash.hip`](src/gpu/attn_flash.hip), [`src/gpu/indexer_gpu.hip`](src/gpu/indexer_gpu.hip), `tests/test_gpu_ports.hip`, and `tests/test_wave2_kernels.hip`:

- **FP8 `4×2` Prefill Wave Layout (`AFF_FP8_PREFILL_4X2=1`, [`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip))**: Reorganizes prefill FP8 GEMM (`NT=8, MW=8, FK=64, MTW=2`) from `8×1` waves to `4(M) × 2(N)` waves per workgroup (halving LDS `s_b` fragment reads per wave), adds `kGroupM=8` M-band tile swizzle across `gridDim.y` for MALL weight cache reuse, and uses clamped unconditional K-tile prefetches on `Full` shapes.
- **Inline Split-K Finisher (`AFF_FP8_SPLIT_INLINE=1`, [`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip))**: Adds a fixed 4 KiB (`kSplitCtrFloats = 1024`) zeroed arrival-counter header (`splitk_buf_with_ctr`) in split-K workspaces so the final arriving K-slice reduces partial `[z, rows, nb]` planes directly into `FinalY` (removing separate `splitk_reduce_kernel` launch overhead and allowing split-K even when `accum == true`).
- **Staged TP=2 FP8 All-Reduce (`AFF_TP_AR_STAGED=1`, `AFF_TP_AR_STAGES=8`, [`src/gpu/tp_allreduce.hip`](src/gpu/tp_allreduce.hip))**: Introduces `tp_ar_fp8_staged_kernel` with strided flag slots (`kTpFlagStride`) to pipeline `S=8` contiguous 128-element quantize/PCIe BAR push stages with prior-stage peer fold for TP=2 payloads `>= 4 MiB` (`kTpStagedMinBytes`).
- **Flash Attention Occupancy 5 -> 6 & Indexer Zero-Spill (`AFF_FLASH_MIN_TILES`, [`src/gpu/attn_flash.hip`](src/gpu/attn_flash.hip), [`src/gpu/indexer_gpu.hip`](src/gpu/indexer_gpu.hip))**: Aliases `s_af` onto `s_red`, computes softmax in-place inside `acc[NT][8]`, and removes per-element `pw[8]` staging in `flash_kernel<2>` to hold **235 VGPRs** (ROCm 10.1) / **240 VGPRs** (ROCm 10.2) and **21,392 B LDS** (**6 waves/SIMD**); removes `reg_v` array spilling in `idx_quant_kernel` (`144 B -> 0 B` scratch).

### Post-Wave B Multi-GEMM Band & WGP Acquire Fence Fix (`e1f6be3`)

`2 files changed, +177 / -2`:

- **Contiguous multi-GEMM output band fix ([`src/gpu/batch_kernels.hip`](src/gpu/batch_kernels.hip))**: `dense_gpu.hip` (`batch_attn_qkv` and `batch_shared_ffn`) passes `jobs[0].y = D.b_g` and `jobs[1].y = nullptr` expecting contiguous band offsets from `jobs[0].y`. Restored `J.y[i] = (ws ? ws : jobs[0].y) + (size_t)off * nb;` in both `batch_gemm_multi_hip` and `batch_gemm_fp8_multi_hip`, preventing a `0x0` null-pointer fault when `ksplit == 1` (`ws == nullptr`).
- **RDNA 4 WGP L0 acquire fence (`gemm_fp8_body`)**: Replaced `__threadfence()` after the inline split-K atomic counter reset with `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent")` under `__HIP_DEVICE_COMPILE__`, ensuring both CUs sharing a RDNA 4 WGP invalidate L0 vector caches before reading sibling K-slices.
- **Null-band regression suite ([`tests/test_wave2_kernels.hip`](tests/test_wave2_kernels.hip))**: Added `fp8_multi_null_band` (`1536+576` `ksplit==1` matching Layer 0 `attn_qkv` and `256+256` `ksplit>1` at `ps={0,1}`) and `bf16_multi_null_band` (`256+128`) with `jobs[1].y == nullptr` (`max_abs_err = 0.000000e+00`).

### Compiled Fatbin ELF Audit (`gfx1201`, 497 Kernels Across 14 Code Objects)

| Kernel / Metric | `v5.3.0-rc1` (ROCm `10.1.0-full`) | `v5.3.0-rc1` (ROCm `10.2.0-full`) |
|---|---|---|
| Total compiled `gfx1201` kernels | `497` (`14` code objects) | `497` (`14` code objects) |
| `flash_kernel<2u, true, true>` | `vgpr=235`, `sgpr=45`, `lds=21392`, `maxwg=128`, `scratch=0` (`occ=6`) | `vgpr=240`, `sgpr=45`, `lds=21392`, `maxwg=128`, `scratch=0` (`occ=6`) |
| `flash_kernel<2u, false, false>` | `vgpr=235`, `sgpr=40`, `lds=11344`, `maxwg=128`, `scratch=0` | `vgpr=240`, `sgpr=40`, `lds=11344`, `maxwg=128`, `scratch=0` |
| `idx_quant_kernel` | `vgpr=11`, `sgpr=18`, `lds=5280`, `maxwg=1024`, `scratch=0` | `vgpr=11`, `sgpr=18`, `lds=5280`, `maxwg=1024`, `scratch=0` |
| `tp_ar_fp8_staged_kernel` | `vgpr=21`, `sgpr=60`, `lds=4`, `maxwg=1024`, `scratch=0` | `vgpr=21`, `sgpr=60`, `lds=4`, `maxwg=1024`, `scratch=0` |
| `batch_gemm_multi_kernel` (all 8) | `vgpr=64..87`, `lds=18048..18944`, `scratch=0` | `vgpr=64..87`, `lds=18048..18944`, `scratch=0` |
| `batch_gemm_fp8_multi_kernel` (all 32) | `vgpr=68..107`, `lds=2248..38156`, `scratch=0` | `vgpr=68..107`, `lds=2248..38156`, `scratch=0` |
| Kernels with static `scratch > 0` | `1` (`hcn_v41_collapse_sq_kernel<16u, 8u>`, `vgpr=256`, `lds=576`, `scratch=292`) — **0 new spills** | `1` (`hcn_v41_collapse_sq_kernel<16u, 8u>`, `vgpr=256`, `lds=576`, `scratch=292`) — **0 new spills** |

---

## `v5.3.0` 3-Arm Paired Benchmark & ROCm 10.1 vs 10.2 Evaluation

All 3 arms ran back-to-back in an isolated single-tenant GPU window with identical `AFF_*` runtime flags, deterministic prompts, isolated scratch `pcache` / `placement.affprof`, and verified idle thermal cooldown (`NO_FFMPEG`). Full details are in [`docs/v5.3.0-hip-kernel-optimization-benchmark.md`](docs/v5.3.0-hip-kernel-optimization-benchmark.md).

### Startup Health & KFD Release Latency

| Metric | Arm 1 (`v5.2.0`, ROCm 10.1) | Arm 2 (`v5.3.0-rc1`, ROCm 10.1 — Winner) | Arm 3 (`v5.3.0-rc1`, ROCm 10.2) |
|---|---:|---:|---:|
| `/health` `resident_experts` | `3,517` | `3,517` | `3,517` |
| `/health` `free_vram_mib` | `[353, 356]` | `[353, 355]` | `[353, 356]` |
| Server load ready time | `84 s` | `84 s` | `84 s` |
| Clean shutdown KFD release | `2.750 s` | `2.800 s` | `2.812 s` |

### `bench_pp_tg.py` Paired Cold/Warm Prefill & Decode (`NGEN=192`)

| Depth (`prompt_tok`) | Metric | Arm 1 (`v5.2.0` 10.1) | Arm 2 (`v5.3.0-rc1` 10.1) | Arm 3 (`v5.3.0-rc1` 10.2) | Arm 2 vs Arm 1 |
|---|---|---:|---:|---:|---:|
| `l4k.txt` (`4,031`) | `pp1` (`ttft1`) | `565.6` (`7.1 s`) | **`586.0`** (`6.9 s`) | `592.7` (`6.8 s`) | `+3.6%` |
| `l4k.txt` (`4,031`) | `tg1` | `20.20` | **`25.70`** | `26.47` | **`+27.2%`** |
| `l4k.txt` (`4,031`) | `pp2` (`ttft2`) | `528.5` (`7.6 s`) | **`562.5`** (`7.2 s`) | `560.7` (`7.2 s`) | `+6.4%` |
| `l4k.txt` (`4,031`) | `tg2` | `33.79` | **`42.20`** | `46.03` | **`+24.9%`** |
| `l16k.txt` (`16,104`) | `pp1` (`ttft1`) | `1140.8` (`14.1 s`) | **`1210.7`** (`13.3 s`) | `1216.2` (`13.2 s`) | `+6.1%` |
| `l16k.txt` (`16,104`) | `tg1` | `29.13` | **`41.88`** | `39.30` | **`+43.8%`** |
| `l16k.txt` (`16,104`) | `pp2` (`ttft2`) | `1038.5` (`15.5 s`) | **`1104.4`** (`14.6 s`) | `1108.3` (`14.5 s`) | `+6.3%` |
| `l16k.txt` (`16,104`) | `tg2` | `31.47` | **`42.23`** | `42.11` | **`+34.2%`** |
| `l64k.txt` (`63,863`) | `pp1` (`ttft1`) | `1279.0` (`49.9 s`) | **`1348.7`** (`47.4 s`) | `1353.2` (`47.2 s`) | `+5.4%` |
| `l64k.txt` (`63,863`) | `tg1` | `29.38` | **`41.47`** | `39.95` | **`+41.1%`** |
| `l64k.txt` (`63,863`) | `pp2` (`ttft2`) | `1221.6` (`52.3 s`) | **`1291.8`** (`49.4 s`) | `1300.7` (`49.1 s`) | `+5.7%` |
| `l64k.txt` (`63,863`) | `tg2` | `30.33` | **`41.68`** | `39.17` | **`+37.4%`** |

- **Mean slot `blocks/s` (all 19 paired slot completions/arm)**: Arm 1 `5.5864 blocks/s` -> Arm 2 **`7.6562 blocks/s` (`+37.05%`)**, Arm 3 `7.3788 blocks/s`.

### 4-Prompt `temp=0.0` DSpark Streaming (`max_tokens=256`)

| Prompt (`ptok`) | Arm 1 `tg_stream` (`blk/s`) | Arm 2 `tg_stream` (`blk/s`) | Arm 3 `tg_stream` (`blk/s`) | Arm 2 DSpark (`acc%`, `tok/blk`) |
|---|---:|---:|---:|---|
| `math_proof` (`31`) | `15.26` (`4.83`) | **`19.92`** (`6.65`, **`+30.5%`**) | `18.11` (`5.87`) | `67.7%`, `2.98` |
| `cpp_bug` (`176`) | `15.91` (`4.69`) | **`21.86`** (`6.69`, **`+37.4%`**) | `19.34` (`5.85`) | `81.6%`, `3.24` |
| `json_schema` (`101`) | `18.07` (`4.09`) | **`24.95`** (`5.16`, **`+38.1%`**) | `21.63` (`4.81`) | `98.5%`, `4.74` |
| `logic_puzzle` (`119`) | `13.98` (`5.04`) | **`18.59`** (`6.71`, **`+33.0%`**) | `17.60` (`6.35`) | `66.8%`, `2.75` |
| **Mean** | `15.81` (`4.66`) | **`21.33`** (`6.30`, **`+34.9%`**) | `19.17` (`5.72`) | — |

### Multi-Turn `64K -> 100K` Cached TTFT & Decode

| Turn | Arm 1 `ttft` / `tg` | Arm 2 `ttft` / `tg` | Arm 3 `ttft` / `tg` | Arm 2 `tg` vs Arm 1 |
|---|---:|---:|---:|---:|
| `turn1_64k_cold` (`80,138`, `0` cached) | `82.733 s` / `13.68` | **`81.051 s` / `16.72`** | `82.172 s` / `16.84` | **`+22.2%`** |
| `turn2_64k_cached` (`80,412`, `80,393` cached) | `1.259 s` / `16.03` | **`1.056 s` / `23.89`** | `1.020 s` / `24.84` | **`+49.0%`** |
| `turn3_100k_extend` (`123,138`, `80,667` cached) | `40.519 s` / `19.77` | **`39.282 s` / `26.30`** | `38.298 s` / `25.11` | **`+33.0%`** |
| `turn4_100k_cached` (`123,409`, `123,393` cached) | `1.182 s` / `14.12` | **`1.002 s` / `20.08`** | `0.966 s` / `19.63` | **`+42.2%`** |

### ROCm `10.1.0-full` vs `10.2.0-full` Composite Gate

| Metric | Arm 2 (`ROCm 10.1.0-full`) | Arm 3 (`ROCm 10.2.0-full`) | Delta (Arm 3 vs Arm 2) |
|---|---:|---:|---:|
| `mean_pp` (tok/s) | `1017.35` | `1021.97` | `+0.45%` |
| `mean_tg` (tok/s) | **`39.19`** | `38.84` | `-0.91%` |
| `mean_bps` (blocks/s) | **`7.656`** | `7.379` | `-3.62%` |
| `mean_step_c` (4-prompt `tg_stream`) | **`21.33`** | `19.17` | `-10.13%` |
| **Composite Mean Relative Diff** | **Winner (`+3.55%` advantage)** | — | **`-3.551%`** |

### CLI `AFF_TRACE=dense,events,deep` Profile Diff (`l16k.txt`, `-n 128`)

| Trace Component | `v5.2.0` (`4ada6fa`) Device Est | `v5.3.0-rc1` (`e1f6be3`, ROCm 10.1) Device Est | Delta |
|---|---:|---:|---:|
| `dense-gpu` total | `9.943 s` | **`6.560 s`** | **`-34.0%`** |
| `routed-expert` card 0 | `28.257 s` | **`21.768 s`** | **`-23.0%`** |
| `routed-expert` card 1 | `28.461 s` | **`21.713 s`** | **`-23.7%`** |
| `x_gu + x_down` (card 0) | `8,619.40 ms` | **`1,278.99 ms`** | **`-85.2%`** |
| `b_reduce` | `1,190.81 ms` | **`637.08 ms`** | **`-46.5%`** |
| `reduce` | `869.61 ms` | **`592.86 ms`** | **`-31.8%`** |
| `b_attend` | `244.73 ms` | **`177.12 ms`** | **`-27.6%`** |
| `b_gate` | `840.58 ms` | **`741.35 ms`** | **`-11.8%`** |

---

## Wave 4 Bake-Off: `affinity` vs `StillDeadcode/radiance v2.1.0`

Offline evaluation of upstream `StillDeadcode/radiance v2.1.0` (`2a2b756`) on ROCm 10.1 `gfx1201`:

| Feature / Architecture Component | `deepseek-affinity` | `StillDeadcode/radiance v2.1.0` |
|---|:---:|:---:|
| **Target Hardware Support** | AMD RDNA 4 `gfx1201` (Dual R9700) | AMD RDNA 4 `gfx1201` (Dual R9700) |
| **DeepSeek-V4.1 Architecture** | **Full Native Support** | **Blocked** (Plugin not in tree) |
| **Multi-Head Latent Attention (MLA)** | **Native Decoupled KV Kernel** | Missing in `libr4d 0.5.0` |
| **Sparse Indexer (Top-512)** | **Native `gfx1201` Radix Sort** | None |
| **Engram 188.8 GiB Demand Paging** | **Native Zero-Copy UVA** | None |
| **FP8 Scale Format (`F8_E8M0`)** | **Full Native Decoding** | **Unsupported** (`RAD_DT_INVALID`) |
| **Persistent Multi-Slot Prefix Cache** | 64 GiB NVMe multi-slot persistent | In-memory only |
| **Repetition Defense** | `AFF_CACTUS_ESCAPE=0.25` (`0/20` locked) | None |

---

## Rework and Patches (`v1.0.0` → `v6.7.0`)

> **Every commit below is traceable.** Click any short SHA or release tag to inspect its full diff on GitHub.

All historical forks (`StillDeadcode/affinity`, `neuromaniacMD/affinity`) and feature branches are unified on `main`.

### v6.7.0 Patches (Selective MXFP4 Speedup, Preshuffled WMMA, Native `b32` Engram & Multi-Class `vram_loan`)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`a1afeba`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a1afeba) | **Preshuffled MXFP4 WMMA, Native `b32` Engram & Halved P2P (`src/gpu/{expert_kernel,batch_kernels,dense_gpu,engram_gpu}.{h,hip}`, `crates/aff-engine/src/{prefill,decode}.rs`):** Adds load-time `[ng][rt_cnt][h32][lane]` preshuffle (`mxfp4_preshuffle_plane_host`), zero-`s_a`/zero-`s_sc` `expert_gemm_mxfp4_ps_wmma_kernel<NT, MT, BUF_V2>` with `32 B`-pitch LDS swizzle (`mxfp4_sb_lds_off`) + `waves_per_eu` tuning, direct E8M0 MXFP8 `batch_gemm_fp8_b32_hip` (`AFF_ENGRAM_NATIVE_B32=1`), and BF16 V-band P2P (`AFF_ENGRAM_BF16_P2P=1`) | Zero weight re-download from `v6.6.0`, **lowers perplexity (`1.969608 -> 1.968476`)**, eliminates `~24 MiB` `D.e_in` round-trip, halves Engram P2P (`320 -> 160 MiB/8k`), `0` spills (`43,851` kernels) |
| [`a1afeba`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a1afeba) | **Multi-Class `vram_loan` (`412` Slots), Starvation Cure & Unified `D.b_y` Staging (`src/gpu/{static_placement,moe_plan,dense_gpu}.{h,hip}`):** Adds variable-stride 3-class `LoanSlot` packing + `shrink_comp_scratch_for_decode()` (`~88 MiB/card` reclaim), `AFF_MOVER_SKIP_LOANED=1`, `(12, 10, 10)` `cls_shadow_` floor, `cooldown=4`, `AFF_BY_SPLIT_UNIFIED=1` (`AFF_BY_SPLIT_MIN_TOK=2048`), and MXFP4 `down` Hadamard skip | Expands `vram_loan` **`294 -> 412` slots (`+40.1%`, `1,404.0 MiB/card`)** on `mxfp4mix` and **`436 -> 464` slots** on `q2p875q4`; cures Class-1/2 starvation and unlocks `19`/`26`-slot split SDMA staging |
| [`a1afeba`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a1afeba) | **Deferred `pcache`, Async Router Ring, Dense/Spec Tuning & Empirical Ablations (`crates/aff-{pcache,cli,engine}`, `src/gpu/{attn_flash,attention_gpu,batch_kernels,tp_allreduce,dense_gpu}.hip`):** Adds `AFF_PCACHE_DEFER_CKPT=1` (`snapshot_roll`/`commit_deferred`), `AFF_ROUTE_ASYNC_RING=1`, `AFF_SHEXP_PRESERVE_Q8=1`, `AFF_SMALL_M_BF16_GEMM=1`, `AFF_PREFILL_AR_LIVE_CLAMP=1`, `AFF_FLASH_SKIP_MASKED=1`, `AFF_RES_MALL_MULTI=1`, `kv_norm_commit_fp8r_coalesced_kernel` `n>=1`, `AFF_MARKOV_W1_STAGE=1`, asymmetric `update_cost_ema` (`AFF_SPEC_PROBE_NEIGHBOR=0`); disables `GAIN_SCALE=0`, `mc_cap=0`, and `64 B` `s_b` | Cuts **`suite_c` `-13.11%`** (`155.94 -> 135.50 ms/blk`, `71.35%` acc), **`code_edit tg1 +15.72%`**, **`l16k tg1 +14.17%`**, **`0.1 s` (`121,881.8 tok/s`) warm `l16k` TTFT**, **`47.04 tok/s` warm `l4k tg2`**, `121/121` Rust + `6/6` CPU + `19/19` GPU+CPU CTests (`60.89s`), `0/30` BOS, `DRY 3/3`, `3,327 == 3,327` elastic, `0` `hipError` |

### v6.6.0 Patches (Native Selective `AFF_MXFP4`)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`e228081`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e228081) · [`2946220`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2946220) · [`7ae4b7e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/7ae4b7e) · [`6e50c0a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6e50c0a) | **Native Selective `AFF_MXFP4` Stack & Zero-Spill WMMA (`src/format/aff_format.h`, `src/gpu/{expert_kernel,static_placement}.{h,hip}`, `crates/aff-{core,cpu-ops,engine,placement,ffi,tools}`):** Adds `AFF_MXFP4` (`4.25 bpw` E2M1 + UE8M0) per-layer/per-matrix (`gate`/`up`/`down`) support, `expert_gemm_mxfp4_wmma_kernel` (compact `NT=8, TR=false` WMMA loop), heterogeneous 3-size-class `StaticPlacement` (`12,738,560` / `14,757,888` / `18,800,640` B), variable-stride `HostExpertPool`, AVX/scalar CPU dispatch, and `aff-quantize`/`aff-info`/`aff-fp8check`/`aff-exphash` | Enables **`mxfp4mix`** (`1.9696` PPL, **`-18.7%` `p95_top64_kl`**, **`69.77%` DSpark acc**, `39.1–45.0 tok/s`, `N0=100.0%`) with **`0` VGPR spills** (`new_spills_or_scratch=0`) and **`0` AVX leaks** across `12` targets |
| [`2bac2a9`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2bac2a9) · [`cb24937`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/cb24937) · [`11756a1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/11756a1) · [`465610f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/465610f) · [`a33f301`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a33f301) | **Size-Class Placement, Elastic Invariant & DSpark Codebook Fixes (`src/gpu/static_placement.hip`, `crates/aff-engine/src/{load,model}.rs`, `tests/test_{mxfp4,v513}_kernels.hip`):** Adds `hysteresis` + `min_gain` guard & single-pass scan to `pick_demand_same_class()`, initializes `I.free_slab_cls`, pairs `promote`/`demote` under `pool_full_` + replenishes elastic grow shadow slots, and loads Q2 DSpark `__codebook` (`dspark_cb`) on pure-MXFP4 target models | Exact elastic shrink/regrow parity (`3,325 == 3,325` and `2,534 == 2,534`), passes offline Rust workspace tests, `6/6` CPU + **`19/19` GPU+CPU CTests**, `30/30` `BOS` (`0` hits), `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError` |

### v6.5.0 Patches (Dual-`gfx1201` Architectural Fixes, NUMA-1 `2 MiB` THP Engram & DSpark/Prefill Recovery)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`c855bc5`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/c855bc5) · [`bcd750e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/bcd750e) · [`d6dacc8`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/d6dacc8) | **Dual-`gfx1201` Fixes, `v6.4.0` Regression Recoveries & `PackedThp` Engram (`src/gpu/{expert_kernel,moe_plan,static_placement,dense_gpu,tp_allreduce,sampler_gpu}.{h,hip}`, `crates/aff-{engram,core,engine}`):** Lands `AFF_MOE_UNIFIED_STREAM=1`, `AFF_MOE_INTERLEAVE_RANKS=1`, `AFF_POOLED_MALL_MULTI=1` (`0x80000000u`, `184` VGPRs / `Occ=4` / `0` spills), bounded `O(P)` `moe_prefetch_pack_hip` (`16` blocks); reverts `AFF_EXPERT_HALFTR_DEDUP=0` / `AFF_PREF_BY_SPLIT_PHASE=0` + `tp_allreduce` `s_sleep(1)` `z > 1`; adds range-selective `engram_impl`/`draft_proj` reclaim, `AFF_LOAN_BURST_ADMIT=1`/`STRIDE=8`, `AFF_TP_AR_NARROW_BLK=32`/`16`, `AFF_TP_AR_FP8_VEC4=1`, `OutBf16` `peer_bf16` (`hs_bf16` ordering `bcd750e`), unconditional `cost_ema[]` + `seeded_next_pos`, `AFF_DRAFT_ATTN_SPLIT=1`, Markov scalar `first_id`, `AFF_IDX_FULL_BQ=1`, `nt_kv <= 16`; and replaces `mmap` Engram with `AFF_ENGRAM_THP_PACK=1` (`188.83 GiB` in `42.07 s`) + NUMA-1 `MPOL_BIND` + `MADV_POPULATE_WRITE` + `POSIX_FADV_DONTNEED` (`d6dacc8`) | Achieves **`100.0%` N1 `PackedThp` Engram (`0` legacy file mmap, `AnonHugePages=371.18 GiB`, `KFD=4.625–4.650 s` `-53%`)**, new cold **`l64k` `2,452.1 / 5,100.7` `pp` & `49.25 / 54.89` `tg`**, **`588,544.7` `l64k pp2`** warm-ckpt, **`62.40` no-elastic `l4k tg2`**, and **`128.69 ms/blk` (`-8.92%`) `step_c`** |
| [`880bf70`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/880bf70) · [`1960c8e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1960c8e) · [`8791304`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/8791304) · [`372df2c`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/372df2c) | **`Luce-Org/lucebox` Hardening & `test_v650_kernels` (`crates/aff-{placement,engram,chat,tokenizer}`, `tests/test_v650_kernels.hip`):** Ports `lucebox` `#1068` (`kfd_is_clear.py`), `DS41.md` `mlock2` `64 GiB` `MemAvailable` headroom guard (`AFF_POOL_MLOCK` / `AFF_ENGRAM_MLOCK`), `#1020` `repair_bare_dsml` Case 4 `</think>` tool-param fix, and `#1082` `aff-tokenizer` CJK/digit parity test; adds and verifies `test_v650_kernels` (`5/5`) | Passes Rust workspace tests, `6/6` CPU (`0.10 s`), **`18/18` GPU+CPU CTests (`39.62 s`)**, `audit_elf.py` (`0` spills, `buffer_load_b96: 60`), `0` AVX leaks (`12` targets), `0/30` `BOS`, `func_verify 3/3`, `DRY 3/3`, `probe_bug567`, `0` `hipError` |

### v6.4.0 Patches (Radiance `2.4.1` Backports, Dual-`gfx1201` PCIe Optimization & Warm-Ckpt)

| Patch / Tag | Change | Measured Effect / Purpose |
|---|---|---|
| [`v6.4.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.4.0) (`17a5d6c`) | **Radiance `2.4.1` (`fe12b49a61`) Backports & `rc5` Reverts (`src/gpu/{static_placement,sampler_gpu,attn_flash}.{h,hip}`, `src/engine/expert_heat.{h,cpp}`, `crates/aff-{engine,placement,cli,pcache}`)**: Ported `#646` (`AFF_PREFILL_FREEZE_PLC=1`), `#673` (`AFF_PCACHE_PREFILL_CKPT=1` default-ON), elastic `/v1/vram` `bonus_span` + residency map + `set_tier_no_cooldown()` + `act_tail_` drain + atomic `plc_` publish, `#675` logit-space radix `top_k` + `b24` LDS compaction + bitonic sort, and `a8c8066d` `mlock2(MLOCK_ONFAULT)` (`AFF_POOL_MLOCK=0`); reverted `NT=8` `af_all` (`182` VGPR) and `flash_kernel` `waves_per_eu` (`135` VGPR) in `rc5` | Delivers **`40.1k–556.7k tok/s` warm-ckpt `pp2` (`0.1 s`)** & **`57.22` `l16k tg2`**, restores all **`3,761`** primary+bonus experts (`mapped_mib=[23,058, 22,820]`) on `/v1/vram` regrow, and restores full `flash_kernel` occupancy (`128..210` VGPRs) |
| [`v6.4.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.4.0) (`17a5d6c`) | **4 Dual-`gfx1201` PCIe Root-Complex Fixes (`src/gpu/{expert_kernel,moe_plan,static_placement,dense_gpu,tp_allreduce}.{h,hip}`, `crates/aff-engine/src/prefill.rs`)**: `AFF_PREF_BY_SPLIT_PHASE=1`, `AFF_RES_TILE128_MIN=512`, `kHalfTrDedup` (`dpp_xor_lane<1>` + `buffer_load_b64` raising `b64 TH_LOAD_NT` `16 -> 46`, `AFF_MOE_SINGLE_JOIN=0`), `reclaim_vram_loan_used` (`kCacheTop=256`, `BURST=2`, `STRIDE=4`, `YIELD_PRIMARY=1`), `64 MiB` `e_stage_buf[2]` + `q8_tail_src` + `lo <= 16` / `live >= 64` Engram gates, and `AFF_TP_AR_NARROW_BLK=16` (`use_reg_form` for `live <= 9`) + `s_sleep(1)` | Lifts cold **`l4k tg2` `+9.47%` (`53.88`)** & **`l16k tg1` `+10.45%` (`50.30`)**, `step_c` **`23.53 tok/s` (`73.14%` acc)**, **`100.0%` N0 `HostExpertPool`**, **`99.84%` N1 Engram**, **`17/17` GPU+CPU CTests (`31.87 s`)**, `37,278` ELF (`0` spills/ISA leaks), `0/30` `BOS`, `func_verify 3/3`, `DRY 3/3`, `probe_bug567`, `0` `hipError` |

### v6.3.0 Patches (PCIe Prefill `D.b_y` Staging, `L20` Split, Wide DSpark, NUMA-1 Engram & `gfx1201` Kernels)

| Patch / Tag | Change | Measured Effect / Purpose |
|---|---|---|
| [`v6.3.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.3.0) (`d7520e2`) | **`vram_loan_reclaimed_`, `D.b_y` Staging & Wide DSpark (`src/gpu/{dense_gpu,moe_plan,static_placement}.{h,hip}`, `crates/aff-engine/src/dspark.rs`)**: Added explicit `vram_loan_reclaimed_` / `loan_range_clear()` tracking so prefill clears `D.b_y` loan checks under `AFF_VRAM_LOAN=1`, enabling `AFF_PREF_BY_STAGE=1` (`AFF_PREF_BY_MIN_TOK=129`, `MoePlanStatus::n_pref`, `moe_pref_arena()`) pooled expert staging and `step=128` wide `draft_proj`/`draft_kv` seeding | Lifts **`l64k pp1/pp2` `+10.90% / +11.76%`** (`2,419.1 / 5,031.0`), **`l16k pp1/pp2` `+9.42% / +9.44%`** (`2,245.2 / 2,314.6`), **`code_edit pp1/pp2` `+15.50% / +11.84%`**, and weighted `step_c` to **`126.10 ms/blk` (`-6.94%`, `72.04%` acc)** |
| [`v6.3.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.3.0) (`d7520e2`) | **`L20` Split, UVA/Head Fast Paths, NUMA-1 Cpuset & `gfx1201` Kernels (`crates/aff-engine/src/{ops_abi,prefill}.rs`, `crates/aff-core/src/numa.rs`, `src/gpu/{batch_kernels,tp_allreduce}.hip`, `deploy/*`)**: Split `replay_cut` attention (`batch_attn_kv_tail`, `batch_attn_q_only`, `slice_tail_ex`), added `quant_act_tail` / `begin_ids_uva` / `last_tok_head`, added `init_process_cpuset()` / `pin_thread_numa1()` (`--cpuset-cpus=0-95`), added `PingPongPrefill` (`AFF_GEMM_PREFILL_PP=1`) + `float4` split-K reduction & `AFF_TP_AR_SPILL_INPLACE=1` | Speeds NUMA-1 Engram warm to **`111.14–115.80 s`** (`99.84%` N1, `100.0%` N0 `HostExpertPool`), lifts **`l64k tg1/tg2` `+3.19% / +3.00%`**, and passes Rust + `6/6` CPU + **`16/16` GPU+CPU CTests (`30.31 s`)** + `37,207` ELF (`0` spills/ISA leaks) + `0/30` `BOS` + `0` `hipError` |

### v6.2.0 Patches (Holistic Engine, Parallel NUMA-1 Engram, Single-Owner Rust FFI & `aff-proxy`)

| Patch / Tag | Change | Measured Effect / Purpose |
|---|---|---|
| [`v6.2.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.2.0) | **Parallel NUMA-1 Engram & Single-Owner Rust FFI (`crates/aff-{engram,engine,placement,gpu,cli}`, `src/gpu/{static_placement,aff_gpu_capi}.{h,hip}`)**: `8`-worker `mbind(..., 1)` + `set_thread_mempolicy_preferred(1)` Engram warming; borrowed Rust `reader()`/`dspark_reader()`/`Box<HostExpertPool>` views (`init_with_views`, `set_host_pool_view`, `engine_init_view`); `aff_gpu_placement_run_batch_from_dense`; `>= 250 ms` `plane_snap_cache`; `last_ev_dn` + top-64 `loan_cand_cache`; concurrent `reclaim_vram_loan` | Cuts Engram warm to **`158.55 s` (`97.46%` / `99.84%` N1 residency)**, speeds **`l4k pp1/tg2` `+10.12% / +16.29%`**, **`code_edit pp1` `+12.86%`**, **`l16k pp1` `+2.88%`**, **`l64k pp1/pp2` `+0.86% / +0.56%`**, and weighted `step_c` to **`135.50 ms/blk` (`-1.82%`)** |
| [`v6.2.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.2.0) | **Staging Overlap, `aff-proxy` & `gfx1201` Fixes (`crates/aff-{pcache,tools}`, `src/gpu/*.hip`, `tests/test_v513_kernels.hip`)**: Half-depth `aff-pcache::publish()` flush overlap; multithreaded std TCP proxy `aff-proxy`; `tp_parts_` format fix + `<128`-row FP8 scale rounding & `hipMemcpy2D` height fix in `dense_gpu.hip`; `hcn_v41_collapse_sq_kernel` (`84–125` VGPRs) & `tp_ar*` (`0` spills/`ds_bpermute`/`legacy_waitcnt`); removes buggy `AFF_ENGRAM_P2P_BF16` | Cuts `pcache` publish **`-24.6%`** (`22.4 ms → 16.9 ms`, mode `0o644`), passes **`16/16`** container CTests (`27.62 s`), **`36,800`** clean `gfx1201` kernels (`0` spills/ISA leaks), **`0/30`** `BOS`, **`DRY 3/3`**, `func_verify`, `probe_bug567`, and `0` `hipError` |

### v6.1.0 Patches (`gfx1201` Cache-Aware HIP Kernels, Rust Hot-Path & I/O Optimizations)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`05141bc`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/05141bc) · [`2a4f811`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2a4f811) · [`a74d794`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a74d794) | **GFX1201 HIP Kernels & Staging (`H1`–`H5`, `src/gpu/{engram_gpu,dense_gpu,batch_kernels,moe_plan,static_placement,tp_allreduce,attn_flash}.hip`, `tests/`, `Dockerfile`)**: Wave32 coalesced `engram_gate_{partial,apply,tok_wide}` kernels + no-`m0` direct LDS reads + split `D.eng`/`D.eng_dec` `SharedStageRing`; `router_topk_v2_prefill_kernel` `[32][33]` LDS transpose; static `getenv` cache; `moe_plan` `43,524 B` union-aliased LDS; per-worker `hipStreamNonBlocking` H2D | Preserves `36,604` clean `gfx1201` kernels (`0` spills/scratch, `buffer_load_b96 count: 30`), passes **`16/16` container CTests** (`max_diff=0.000e+00` on `v512_kernels`), and speeds up `l64k` (`2,162.6 / 4,476.6` `pp`, `54.58` `tg1`) & startup (`86.663 s`) |
| [`9a070c9`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/9a070c9) · [`96b22fc`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/96b22fc) | **Rust Hot-Path, LTO, I/O & Docs (`R1`–`R2`, `Cargo.toml`, `crates/aff-{engine,engram,pcache,placement,gpu,cli}`, `src/gpu/aff_gpu_capi.{h,hip}`, `README.md`, `docs/`)**: Early-exit & tail-sliced `spec_decode`, zero-clone `dspark_confidence_slice`, NUMA0 `aff-engram` threads, `lto = "thin"`, batched `aff_gpu_placement_batch_ptrs`, pipelined `aff-pcache::publish` (`queue_depth=4`), strict `2 MiB` THP `mmap` alignment, and ToC-first progression + Docker quickstart | Cuts weighted `step_c` to **`138.01 ms/blk`** (`25.20 tok/s`), `code_edit pp2/tg2` (`1,379.9 / 45.69`), `pcache` publish (`10.6 / 22.4 ms`), `KFD` release (`3.589 s`), and passes **`90/90`** Rust tests + `7/7` dual-ISA CTests (`0` ISA leaks) |

### v6.0.0 Patches (Rust Host Engine & CLI Rewrite — 19 Crates + HIP C ABI)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`713b619`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/713b619) · [`93aa851`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/93aa851) · [`2d5349f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2d5349f) | **Workspace Foundation & Dead Code Removal (`Cargo.toml`, `crates/aff-{core,format,safetensors,ui,ffi}`, `src/gpu/*.hip`, `deploy/*`, `scripts/audit_*`)**: Initializes Cargo workspace with POD/CPUID/NUMA0 `aff-core`, `pwritev`/`mmap` `aff-format`, Rayon `aff-safetensors`, lock-free `aff-ui`, adds `audit_cpu_isa.py`/`audit_elf.py`, deletes 42 dead HIP symbols, 19 ghost CMake targets, and 3 dead deploy env vars | Preserves `14` `gfx1201` code objects (`0` spills, `buffer_load_b96 count: 30`), adds dual-ISA + ELF regression gates |
| [`81067b1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/81067b1) · [`97cc891`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/97cc891) · [`b9d98b0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b9d98b0) | **Quantization, ViT, Tokenizer, Chat & Draft (`crates/aff-{quant,vision,cpu-ops,tokenizer,chat,draft}`)**: Rayon `fit_codebook` & 390,625-cell search, `image` v0.25.10 + K-tiled 32-layer ViT, AVX1/AVX2/AVX-512 ops, `aho-corasick` + Rayon BPE, `Cow<str>`/`memchr` DSML framing, persistent `SuffixSessionPool` + `CactusAccept` + `ThinkingBudget` + DRY | **`13.2×` faster** deterministic `aff-quantize` (`5.162 s` vs `68.316 s`, identical SHA-256) and `0.07 s` 50K SAM stress |
| [`0dd6baf`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/0dd6baf) · [`302372d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/302372d) · [`531d27a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/531d27a) | **Engram, NVMe `RIDX`, HTTP/SSE Server, Placement & HIP C ABI (`crates/aff-{engram,pcache,server,placement,gpu}`, `src/gpu/aff_gpu_capi.{h,hip}`)**: Parallel `MADV_WILLNEED` Engram, byte-exact `RIDX` `Slot=88 B` 4-writer NVMe pool (`index.bin` mode `0644`), bounded-pool HTTP/SSE server + `poll` `fd_alive` + `409 model_busy`, NUMA0 `HostExpertPool` + Elastic VRAM, and `114` `extern "C"` HIP exports | Compatible with existing `64 GiB` NVMe cache (`fp=0x733de762fee543e6`) and live `/v1/vram` `~24.2 GiB` shrink/regrow |
| [`02db2e4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/02db2e4) · [`4133022`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/4133022) · [`db39c09`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/db39c09) · [`d63a173`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/d63a173) | **Native Rust Engine, `affinity`, 7 `aff-*` CLIs & C++ Retirement (`crates/aff-{engine,cli,tools}`, `CMakeLists.txt`, `Dockerfile`)**: Links `libaff_gpu.a` (`-Wl,--whole-archive`) into native Rust `affinity`, replaces all 7 `tools/aff_*.cpp` binaries, retires 43 superseded C++ host files (`-28,575` LOC), and updates `Dockerfile` for Rust `1.99.0` | **`88/88`** Rust tests, **`16/16` CTests (`13` GPU + `3` CPU)**, **`4,434.8`** `l64k pp2`, **`25.13`** `step_c`, **`3.805 s`** KFD teardown (`0` `hipError`) |

### v5.13.0 Patches (Wave 16 — Prefill Chunk `8192`, Expanded `vram_loan` & Elastic VRAM)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`eb6e504`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/eb6e504) · [`d7ef51f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/d7ef51f) · [`81ae187`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/81ae187) · [`3615d87`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/3615d87) · [`32702c7`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/32702c7) | **Elastic VRAM (`src/gpu/{vmem,static_placement}.{h,hip}`, `src/server/server.{h,cpp}`, `tests/test_{server,v513_kernels}.*`)**: Adds chunked `VirtualSpan::commit_segments()` / `decommit_to()` (`--vram-elastic`, `--vram-segment-mib 512`), `POST /v1/vram` + `GET /health` `vram_elastic` telemetry + `409 model_busy`, `amdgpu` TTM delayed-destroy settle poll (`wait_vram_freed_settled`), Pass-2 `shrunk_dev` bounce-back guard, `enabled_=true` before `publish_all()`, and `fallback_cands` non-resident regrow refill | Shrinks and regrows live GPU expert slabs cleanly (`3,732 -> 1,736` symmetric slots freeing **`~24.2 GiB` VRAM** under `reserve_mib=12000`, then restores `3,732/3,732` slots cleanly with `0` BOS / `0` `hipError`) |
| [`7f573af`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/7f573af) · [`d2925ba`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/d2925ba) · [`6d1fcba`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6d1fcba) | **Opt P1/P2/P3 Prefill & Expanded `vram_loan` (`src/gpu/{dense_gpu,moe_plan,batch_kernels}.*`, `src/engine/model.cpp`, `tools/affinity.cpp`, `tests/test_v51{2,3}*`)**: Narrows decode guards (`b_hc*`, `b_norm`, `b_block` + `qr_off`, `b_qtm` `ext_ba8_narrow`) + adds `D.b_y` loan range & runtime overlap checks, ranks overflow `moe_plan` misses by `L.counts[e]`, raises `batch_gemm_fp8_grouped_b32_kernel` to `waves_per_eu(12, 12)`, defaults `AFF_PREFILL_FUSE_MULTI=1`, wires `try_tp_ar_fp8_hc_expand()` into `batch_hc_post_tap()`, and adds `AFF_ENGRAM_THREADS` | Expands dynamic decode `vram_loan` **`108 -> 436` slots (`1,325.1 MiB/card`, `4,211` effective decode experts)** and drives `+21%..+35%` prefill gains (`4,430.9` `l64k pp2`, `2,050.0` `l64k pp1`, `1,228.5` `code_edit pp1`) with `0` ELF spills |
| [`bab3c96`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/bab3c96) · [`2efc4f6`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2efc4f6) | **Chunk `8192` Ceiling Lock, `ensure_tap_slot()` & `v5.13.0` Release (`tools/affinity.cpp`, `src/gpu/dense_gpu.hip`, `VERSION`, `CMakeLists.txt`, `Dockerfile`, `src/server/server.h`, `deploy/*`, `tests/test_v513_prefill_checks.h`)**: Hard-clamps `--prefill-chunk-size` & `AFF_PREFILL_CHUNK` to `<= 8192` (avoiding the `65,548 > 65,536 B` LDS ceiling at `10240`), auto-defaults `8192` when `min_free >= 24 GiB`, adds `ensure_tap_slot()` safety, and bumps manifests to `5.13.0` | Locks safe `8192` prefill scaling (`0/30` BOS stress, `N0=100%`, `kfd=6`) and adds full `v5.13.0` prefill/elastic regression tests |

### v5.12.1 Hotfix Patches (VRAM-Loan Decode Isolation, Quarantine Ordering & Mover Priority)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`417da69`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/417da69) | **Engram/Arena Isolation & Quarantine/Mover Priority (`src/gpu/{dense_gpu,static_placement}.hip`, `tests/test_v512_kernels.hip`, `VERSION`, `CMakeLists.txt`, `Dockerfile`, `src/server/server.h`, `deploy/*`)**: Tracks `e_narrow` in `engram_grow()` to compact decode Engram below `[b_q_loan_lo, b_q_loan_hi)`, triggers reclaim before wide Engram, guards `ensure_comp_scratch()` / `idx_grow()` / `batch_head_sample()` + `overlaps_bq_loan()` aborts, defers `loan_free_expert_on_promote()` quarantine post-`flush()`, syncs `cst` on any loan state in `reclaim_vram_loan()`, and throttles loan admits when primary moves or `<50%` `free_slab` are active | Eliminates live `v5.12.0` spurious `<｜begin▁of▁sentence｜>` (`token 0`) corruption (`0/30` `temp=1.0` stress, `0` BOS across `final_v5121`), cuts `starved_slab` to `4` / `76k` ticks, and lifts `v5.12.1` decode to **`58.72` `l16k tg2`**, **`56.87` `l64k tg2`**, **`54.88` `l4k tg2`**, **`127.40 ms/blk`** |

### v5.12.0 Patches (Wave 15 — Decode Recovery, Prefill Throughput, Radiance `v2.3.0` Ports & VRAM Loan)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`4d8478c`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/4d8478c) · [`3658e33`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/3658e33) · [`1c2ceb2`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1c2ceb2) · [`82735f1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/82735f1) | **Wave 1 (`src/engine/{expert_heat,model,suffix_draft}.*`, `src/gpu/{dense_gpu,indexer_gpu,moe_plan,engram_gpu,vmem}.hip`, `tests/`)**: Eliminates `ExpertHeat` O(M×N)/div hot loops, fixes spec-decode regressions, adds `AFF_EQUAL_UBATCH=1`, `AFF_SKIP_DEAD_REPLAY_CUT=1`, `AFF_FOLD_REPLAY_TAIL=1`, `AFF_COMP_IDX_W8A8=1`, `AFF_IDX_TP_SPLIT=1`, `AFF_PREFILL_FUSE_AR_HC=1`, `AFF_ENGRAM_TILE_MAX=1408` | Unlocks huge prefill speedup (`p4k pp1` `+43.6%`, `l4k pp1` `+41.7%`, `l64k pp2` `3,378.4 tok/s`) with full `attn_qkv`/Engram folded-tail safety |
| [`8742eef`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/8742eef) · [`4d56328`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/4d56328) | **Wave 2 (`src/gpu/{static_placement,dense_gpu}.hip`, `tools/affinity.cpp`)**: Drops dead `I.stream` + `a_kv_zero` stream, consolidates dense weight slabs (`69` chunks/card), and splits routers 50/50 (`AFF_ROUTER_RANK=split`) | Reduces HIP stream overhead and balances dense + router ownership symmetrically across TP ranks |
| [`eaa740b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/eaa740b) · [`d8c9277`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/d8c9277) · [`6569b2e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6569b2e) · [`737da37`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/737da37) · [`a5d7497`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a5d7497) | **Wave 3 Radiance `v2.3.0` Ports (`src/gpu/{attn_flash,batch_kernels,expert_kernel,moe_plan,tp_allreduce,engram_gpu}.hip`, `CMakeLists.txt`, `src/rust_accel/lib.rs`)**: `AFF_FLASH_EXP2=1`, `AFF_FLASH_KLATE=1`, `AFF_MHC_MIX_FAST=1`, `AFF_ROUTER_TOPK_V2=1`, `AFF_EXPERT_HAD32_DPP=1`, `AFF_TP_AR_PARITY=1`, `AFF_HEAD_GREEDY_LOCAL=1`, VOPD CMake switch | Ports RDNA 4 `exp2` softmax, wave top-K, DPP32 Hadamard, greedy-local head, and parity-counted TP AR (`tests/test_v512_kernels.hip`) |
| [`7d5fb2e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/7d5fb2e) · [`b6f2891`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b6f2891) · [`87923aa`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/87923aa) · [`2915956`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2915956) · [`f997b84`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/f997b84) · [`693a0ac`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/693a0ac) · [`f112027`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/f112027) | **Wave 4, `#9297` Queue Fix & Defaults Lock**: Adds `AFF_FLASH_LOWM_NOSPLIT=1`, `AFF_DRAFT_FLASH=1`, `AFF_VRAM_LOAN=1` (`+108` decode slots), piecewise `1 GiB` `hipHostRegister` H2D/D2H, opt-in `AFF_DSPARK_HIP_GRAPH`/`AFF_PREFILL_STAGER`, and locks `AFF_HYBRID_CU_FRAC=1.0` + `prefill_chunk=4096` + `placement_shadow=32` | Eliminates `8`-queue `#9297` decode penalty (`36.71 -> 48.24` / `53.00 tok/s` `l4k`; `53.58` `final_v512` / `56.95` `c100_g0_l1` `l64k`), lifting effective decode residency to **`4,027`** experts |
| [`aadd6b4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/aadd6b4) · [`fa9267b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/fa9267b) | **Prefix-Cache Split & VRAM-Loan Arena Isolation (`src/engine/chat_encode.{h,cpp}`, `src/gpu/{dense_gpu,static_placement}.hip`, `tests/`)**: Adds `split_thinking_fallback()` for unframed `</think>` completions and isolates decode `ext_bydn_`/`ext_ba8_` from `vram_loan` ranges + syncs `I.mv[dv]` on reclaim | Fixes Turn-2 `test_b_think_ckpt` prefix-cache continuity (`879/1,992` restored) and eliminates post-prefill decode token corruption under active `vram_loan` (`100%` `final_v512` pass) |

### v5.11.0 Patches (Wave 14 — `gfx1201` Slab, Cache Hierarchy, Multi-ISA AVX & Think-Ckpt Fix)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`facc47f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/facc47f) | **Wave 1A (`src/gpu/dense_gpu.{h,hip}`, `tests/test_gpu_ports.hip`)**: Best-fit 2 MiB dense weight slab (`AFF_DENSE_WEIGHT_SLAB=1`), KV/SplitK slack trim, and `AFF_ROUTER_RANK=auto` router rebalance | Cuts GPU0 `dense_vram` (`4,252 -> 3,962 MiB`), trims KV (`346 -> 338 MiB/card`), and grows symmetric shared experts `3,888 -> 3,938` (**`3,948` total**, `+2`) |
| [`6f7428c`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6f7428c) | **Wave 1B (`src/engine/cpu_dispatch.{h,cpp}`, `src/rust_accel/lib.rs`, `CMakeLists.txt`, `Dockerfile`, 9 CPU files)**: Runtime CPUID/XGETBV multi-ISA dispatcher (`Scalar`/`Avx1`/`Avx2`/`Avx512`/`Avx512Vbmi`) + `AFF_CPU_ARCH=avx` default | Eliminates `-march=native` `SIGILL` (`0` violations in `audit_cpu_isa.py`; QEMU pass `SandyBridge`..`Icelake-Server` + `qemu64` under `portable`) |
| [`2f20816`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2f20816) | **Wave 2 (`src/gpu/{batch_kernels,indexer_gpu,attn_flash}.hip`)**: `AFF_LMHEAD_NT=1`, `prefetch_load_nt` K-tail guard, `AFF_GEMM_SWIZZLE=8` (`MTW={1,2}`), `AFF_IDX_SCORE_NT_STORE=1` (`>= 4 MiB`), `AFF_FLASH_LONGCTX_NT=1` (`>= 32 MiB`) | Improves 64 MiB MALL / L2 reuse (`32,476` `gfx1201` kernels clean; keeps `__builtin_amdgcn_global_load_tr_b64_v2i32` after ISA check caught missing LLVM waitcnt on raw NT asm) |
| [`09827f3`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/09827f3) · [`e942b66`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e942b66) · [`0be7640`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/0be7640) | **Wave 3 & Defaults Lock (`src/gpu/{batch_kernels,dense_gpu,attn_flash}.hip`, `tests/test_v511_kernels.hip`)**: Opt-in `AFF_DSPARK_PRELOAD=0`, `AFF_LMHEAD_WMMA=0`, `AFF_DRAFT_KV_FP8_WMMA=0`, version bump | Locks all 3 Wave 3 toggles OFF after 5-arm FAST ablation showed default `v5.11.0` leads on `tg1` (`58.88`), `tg2` (`60.78`), and `step_c` (`25.04`) |
| [`457d252`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/457d252) · [`de87e6d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/de87e6d) | **Forced Think-Close BPE Fix & Release Docs (`tools/affinity.cpp`, `tests/test_thinking_budget.cpp`, `docs/`)**: Injects `</think>\n\n` (`{128822, 271}`) without leading `\n` | Preserves Turn-2 prefix-cache checkpoints across `hard_limit` closures (`test_b_think_ckpt` `2,500/2,618` restored), reaching **`60.78 tok/s` `l16k tg2`** (`+9.06%`) & **`48.13 tok/s` `code_edit`** |

### v5.10.0 Patches (Wave 13 — `/btw` KV Storage, Radiance `v2.2` & DSpark)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`058a7cb`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/058a7cb) | **Wave 1 (`src/gpu/{tp_allreduce,dense_gpu}.hip`, `src/engine/host_pool.cpp`, `tests/test_engram_split_gate.hip`)**: `AFF_DRAFT_PROJ_FIXED_AR=1`, `AFF_ENGRAM_SPLIT_GATE=1` (40–45 MiB/tile P2P), `AFF_LAZY_BKV=1`, `AFF_KV_ALIGN_COMMIT=1`, `AFF_KV_SKIP_DEAD_NCOMP=1`, `AFF_ALIAS_BG=1`, `AFF_ALIAS_BDX=1`, `AFF_SKIP_SINGLE_ARENA=1`, opt-in `AFF_POOL_MLOCK` | Shrinks `prefill arena` (`654 -> 592 MiB/card`) bit-identically and verifies zero-spill `/btw` KV handling (`+12` experts to **`3,946`** live) |
| [`84e4a3d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/84e4a3d) | **Wave 2 (`src/gpu/{indexer_gpu,dense_gpu,attention_gpu,attn_flash}.hip`, `tests/test_v510_kernels.hip`)**: `AFF_FUSE_IDX_Q=1` (`idx_rope_qat_quant_kernel`), `AFF_IDX_TOPK_V2=1` (`idx_block_max_b8_kernel` + 11-bit radix top-k), `AFF_IDX_CAND_MULTITOK=1`, `AFF_IDX_FULL_BQ=1`, `AFF_KV_COMMIT_COALESCED=1`, `AFF_FLASH_SPLIT_V2=1` | Ports Radiance `v2.2` coalesced KV commit & indexer optimizations, cutting `compressor+indexer` (`112 -> 102 MiB/card`) |
| [`479a9ea`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/479a9ea) | **Wave 3 (`tools/affinity.cpp`, `src/engine/model.{h,cpp}`, `src/gpu/{dense_gpu,batch_kernels}.{h,hip}`)**: `--dspark-vram-experts N`, `AFF_DRAFT_ADAPTIVE_Q1=1`, `AFF_MARKOV_EXACT_PRUNE=1`, `AFF_DRAFT_NOISE_CACHE=1` | Adds DSpark VRAM placement bounds, Cauchy-Schwarz Markov pruning, and cached draft noise seeds (`batch_hc_seed_draft_bf16_kernel`) |
| [`ec6c830`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/ec6c830) · [`edd3428`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/edd3428) · [`179aef6`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/179aef6) · [`e0ac5c3`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e0ac5c3) · [`c0fd9b3`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/c0fd9b3) | **Wave 4, Multi-GPU Fix & Defaults Lock (`src/engine/prefix_cache.cpp`, `src/gpu/{hip_common.h,batch_kernels.{h,hip}}`, `tests/test_gpu_ports.hip`, `docs/`)**: `AFF_PCACHE_PIPELINE=1`, `aff::FastDivU32` SwiGLU, RAII `HipDeviceGuard`, `AFF_POOL_MLOCK=0` & `AFF_FUSE_WOA_Q8=0` | Fixes multi-GPU `ensure_*` device state, accelerates pipelined delta restore, and keeps 384/384 DSpark VRAM residency (`c0fd9b3` release docs) |

### v5.9.0 Patches (Wave 12 — `gfx1201` Transfer/VRAM Reclamation, Fusions & `code_edit` Recovery)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`f0ef744`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/f0ef744) | **Wave 1 (`src/engine/{model.cpp,suffix_draft.h}`, `src/gpu/{dense_gpu.hip,indexer_gpu.hip,moe_plan.hip}`, `src/rust_accel/lib.rs`, `tests/test_suffix_draft.cpp`, `tools/affinity.cpp`)**: `AFF_SUFFIX_GATE_V2=1` (`last_rejected` + `proven_verbatim_relock` + `-20 ms` credit), async `launch_suffix_acquire`, `AFF_MOE_PLAN_FAST=1` (`FastPlan` `L.tmp` alias), `AFF_IDX_COMPACT_ALLOC=1`, `parallel_for(..., 2)` | Fixes `SuffixGate` edit-boundary deadlock and trims MoE planner / suffix acquisition overhead |
| [`304fd58`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/304fd58) | **Wave 2 (`src/gpu/{dense_gpu.{h,hip},static_placement.{h,hip},batch_kernels.{h,hip},tp_allreduce.hip}`, `tools/affinity.cpp`)**: `AFF_HC_INPLACE=1`, `AFF_DENSE_ARENA_ALIAS_V2=1`, `AFF_SKIP_SINGLE_ARENA=1`, `AFF_MOE_CROSS_ALIAS=1`, `AFF_IDX_VMEM=1` (`VirtualSpan`), `AFF_ENGRAM_TP_SHARD=1`, `AFF_MTP_PROJ_TP_SHARD=1` | Reclaims `~518–520 MiB/card` non-expert VRAM (`dense` `-144`, `draft dense` `-38`, `prefill` `-254/-256`, `comp+idx` `-106`), growing live MoE capacity by **`+121` (`3,813 -> 3,934`)** |
| [`f5a133e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/f5a133e) · [`e3b1c44`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e3b1c44) | **Waves 3–4 (`src/gpu/{attn_flash.hip,batch_kernels.{h,hip},dense_gpu.hip,engram_gpu.hip,expert_kernel.hip,hip_common.h,indexer_gpu.hip,tp_allreduce.{h,hip}}`)**: `AFF_MARKOV_PERSIST=1`, `AFF_FLASH_4WAVE_RESOLVE=1`, `AFF_FUSE_BATCH_KV_NORM_PREFILL=1`, `AFF_PREFILL_FUSE_HC_Q8=1`, `AFF_PREFILL_FUSE_AR_HC=1`, `engram_gate_tok_v2_kernel`, 4-barrier `hist_scan` + double-buffered `compact_*` | Accelerates **`step_c` (`+3.30%`)**, **`l16k tg1` (`+9.18%`)**, **`p4k tg2` (`+5.63%`)**, and pushes **`l64k pp2` to `2,716.2 tok/s` (`+2.11%`)** |
| [`4219d19`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/4219d19) · [`f5c0c8f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/f5c0c8f) · [`e41f0c5`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e41f0c5) | **RC1/RC3 Stabilization & Version Bump**: Drops stale `b_qr_cap_` guard (`4219d19`), locks `{AFF_GFX12_CACHE_HINTS, AFF_FP8_GEMM_V2, AFF_EXPERT_DECODE_V2, AFF_TP_AR_FIXED_TOK}` opt-in OFF after Wave 5b ablation, fixes `ev_eng_done` final-tile P2P wait & `d==0u` `tm_direct`, caps default `sfx_burst_max=sfx_max` (`12`), bumps `VERSION` / manifests to `5.9.0` | Restores `req00` (`4/4 100%`) and pushes `code_edit` to **`46.43 tok/s` (`95.1%` acc, `10.24 tok/blk`, `25` blk, `+3.06%` vs `v5.8.0`, `+1.95%` vs `v5.7.0`)** |

### v5.8.0 Patches (Wave 11 — `gfx1201` Rust/HIP/ASM, VRAM Arena Aliasing & Cache Tuning)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`b071d49`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b071d49) | **Wave 1 (`src/gpu/{hip_common.h,dense_gpu.hip,sampler_gpu.hip,static_placement.hip,batch_kernels.hip,expert_kernel.hip,tp_allreduce.hip,moe_plan.hip}`)**: VRAM arena aliasing (`AFF_BATCH_ARENA_ALIAS=1`, `AFF_DENSE_ARENA_ALIAS=1`, `AFF_ROUTE_WT_ALIAS=1`, `AFF_SKIP_BOUNCE_PIN=1`), pure-LDS `lds_barrier()` AMDGCN ASM, radix GPU `sampler_fast` (`AFF_SAMPLER_FAST=1`), `AFF_HEAD_TM_FAST=1`, `AFF_QUANT_FAST=1`, `AFF_TP_SCRATCH_FP8=1`, `AFF_MOE_PLAN_NARROW=1` | Shrinks `prefill arena` (`1100 -> 908 MiB/card`) and removes sampler/launch serialization |
| [`c1bed5c`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/c1bed5c) | **Wave 2 (`src/gpu/{attention_gpu.hip,tp_allreduce.hip,moe_plan.hip,batch_kernels.hip}`, `src/engine/{engram.cpp,threadpool.cpp,model.cpp}`)**: inline BF16 split-K (`AFF_BF16_SPLIT_INLINE=1`), DPP16 TP HC (`AFF_TP_HC_DPP=1`), narrow `kv_norm_commit_batch` fusion (`AFF_FUSE_BATCH_KV_NORM=1`), multi-token/narrow indexer (`AFF_IDX_DEC_MULTITOK=1`, `AFF_IDX_NARROW=1`), `AFF_BEGIN_BF16=1`, AVX2 `EngramTables::gather_mxfp8` + `AFF_ENGRAM_ASYNC_DEC=1`, `AFF_PIN_NUMA0=1` | Overlaps Engram CPU gathers behind layers `0..13`, pins host threads to NUMA 0, accelerates narrow verify |
| [`048812d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/048812d) | **Wave 3 (`src/rust_accel/lib.rs`, `CMakeLists.txt`, `Dockerfile`, `src/gpu/indexer_gpu.hip`, `src/engine/{tokenizer.cpp,chat_encode.cpp,suffix_draft.h,thinking_budget.h,prefix_cache.cpp}`, `src/server/server.cpp`, `tests/test_v41_indexer.hip`)**: Rust 2021 `libaff_rust_accel.a` SAM (`AFF_RUST_SAM=1`), gather-only top-K candidate indexer (`AFF_IDX_CAND_GATHER=1`, Test 4 parity), fast BPE + pretokenize (`AFF_FAST_BPE=1`), parallel prefix-cache restore (`AFF_PCACHE_PAR_RESTORE=1`), fast `json_escape` | Shrinks `compressor + indexer` (`442 -> 218 MiB/card`, **`+95` experts -> `3,813`**) and cuts CPU SAM / BPE / SSE overhead |
| [`003603a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/003603a) · [`ecfb36d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/ecfb36d) | **RC2 Stabilization & `gfx1201` Cache/D2D Tuning (`src/gpu/{hip_common.h,expert_kernel.hip,batch_kernels.hip,attention_gpu.hip,dense_gpu.hip,static_placement.{h,hip}}`)**: Restores W1 expert VGPRs (`[57,123,194,223]`), bit-exact 64-stripe `1e-4f` `kv_norm_commit` & `b_nb_<=kNarrowTok` guard, `__syncthreads()`, `placement_shadow=32`, and locks `AFF_DENSE_NT_LOAD=0` + `AFF_BONUS_D2D=0` + `AFF_MOE_SCATTER_COAL=0` + `AFF_MOVER_EV_WAIT=0` default OFF | Preserves `gfx1201` 64 MiB MALL + 8 MiB L2 reuse & Card-1 static bonus shards, pushing decode to **`54.94 / 52.77 / 56.25 tok/s`** and `step_c` **`22.42 tok/s`** (`+8.31%`) |

### v5.7.0 Patches (Wave 10B — Wave 2 DSpark, FP8 E4M3 & PCIe Optimizations `W2-1..W2-9`)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`b223f20`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b223f20) | **`W2-1` / `W2-2` / `W2-3` (`src/gpu/batch_kernels.hip`, `src/gpu/dense_gpu.{h,hip}`)**: row-split group-128 FP8 `mtp_markov_w2` + `markov_step_fp8_g128_hip` (`AFF_MARKOV_W2_FP8=1`), UVA host-mapped `mtp_markov_w1` (`AFF_MARKOV_W1_UVA=1`), P2P spin-reduce (`AFF_MARKOV_P2P_SPIN=1`) + Test 30 & Test 15 | Frees `~112 MiB/card` draft dense weights (`+19` resident experts to **`3,718`**) and replaces event/peer-copy Markov sync with fine-grained P2P flags |
| [`b223f20`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b223f20) | **`W2-4` / `W2-5` / `W2-6` (`src/gpu/batch_kernels.{h,hip}`, `src/gpu/dense_gpu.hip`, `src/gpu/tp_allreduce.hip`)**: widened `matvec_fp8_g128_multix_hip` to `T=1..16` (`AFF_LMHEAD_FP8_MAX_T=16`), direct BF16 `head_sample` output (`AFF_HEAD_SAMPLE_BF16=1`), and opt-in `Bf16Wire` AR (`AFF_AR_HC_BF16=0`) + Test 29 & Test 16 | Keeps verify batches `T=9..16` on fast group-128 FP8 LM head; eliminates F32->BF16 sample cast; ablation locks `AFF_AR_HC_BF16=0` default |
| [`b223f20`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b223f20) | **`W2-7` / `W2-8` / `W2-9` (`src/gpu/moe_plan.{h,hip}`, `src/gpu/static_placement.{h,hip}`, `src/gpu/expert_kernel.{h,hip}`, `src/gpu/attn_flash.{h,hip}`, `src/engine/model.{h,cpp}`)**: device `act_dev_head_` + sparse `ActEntry` ring (`AFF_ACT_RING_V2=1`, Test 31), `grid.z` fused MoE gate+up launch + narrow RMSNorm (`AFF_MOE_FUSE_GU_LAUNCH=1`, `AFF_NARROW_RMS_NORM=1`, Test 18), and direct E4M3 Flash `Q` staging (`AFF_FLASH_Q_E4M3=1`, Test 17) | Cuts PCIe `ActRing` overhead, halves MoE gate/up launches, tightens `flash_kernel<2>` to `230` VGPRs (`occ=6`), hits **`45.54 tok/s` `code_edit`** (`+6.18%`) & **`50.57` `l4k`** (`53.79` Ph2B) |

### v5.6.2 Patches (Wave 10A — DSpark Bug Fixes, Shared FP8 LM Head & Kernel Quick Wins)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`1676e05`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1676e05) | **`BUG-1` / `BUG-2` / `~DenseGpu()` (`src/engine/model.cpp`, `src/gpu/dense_gpu.{h,hip}`)**: uniform `r_bias_stride` + `n_expert <= D.r_bias_stride` check, `ffn_gate_inp` row-count sizing + per-call `router_band()`, dynamic `d_rlog_cap`, interior-pointer & `hipHostFree` teardown fixes + `test_gpu_ports` Test 26 | Eliminates persistent L13/L14 router bias overwrite, `2.50 MiB` draft `mmap` over-read & teardown invalid frees |
| [`1676e05`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1676e05) | **`BUG-5` / `BUG-6` / `BUG-7` (`src/engine/thinking_budget.h`, `tools/affinity.cpp`, `tests/test_thinking_budget.cpp`)**: `AFF_REPEAT_PENALTY_DYNAMIC=1` per-block refresh (DSML/EOS/marker exempt), `!in_think` prompt-verbatim DRY guard, `short_low_novelty` bigram breaker + `SHORT_LOOP_SPAN=16`, `FREEZE_DISTINCT=56` + Scenario 7 | Prevents DSML repeat-penalty corruption & terminates short `<think>` mantra loops cleanly (`probe_bug567 all_pass=true`) |
| [`1676e05`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1676e05) | **`C4` + `C1` + `A1` + `B4` + `D1`**: Remove `-e AFF_DRAFT_HEAD_INT4=1` (share FP8 LM head), `AFF_ROUTER_RANK0_ONLY=1`, `AFF_AR_FIXED_BLK=32` + Test 28, `e4m3_decode_pk` + `AFF_DRAFT_ATTN_NHB=2` + Test 27, `AFF_ADAPTIVE_COST_RESCALE=1` | **`+55` resident experts (`3,644 -> 3,699`)** at `[354, 354]` MiB free; **`50.04 / 49.75 / 51.52 tok/s`** warm `tg2` (`l4k`/`l16k`/`l64k`), **`+16.5%` `p4k tg2`** |

### v5.6.1 Patches (Wave 9.1 — Dynamic DSpark-Aware `SuffixGate`)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`3f29dbf`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/3f29dbf), [`cfcbb18`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/cfcbb18) | **Dynamic `SuffixGate`**: `AFF_DRAFT_SUFFIX_DYNAMIC=1`, `AFF_DRAFT_SUFFIX_GAIN=1.05`, live `(1 + eff_expect)/sfx_cost` vs DSpark utility gate, `>= min_match + 2` cold / `>= min_match + 1` streak anchor guard, empirical `acc_ema` + exponential miss cooldown (`2,4,8,16`) + `test_suffix_draft` `10/10` | **`23.59 tok/s`** 4p DSpark (`+19.7%` vs `v5.6.0`, `+3.9%` vs `v5.4.0`), **`43.51 tok/s`** `code_edit` (`8.00 tok/blk`, `99.6%` acc), **`46.81 tok/s`** `l64k tg2` |

### v5.6.0 Patches (Wave 9 — FP8 E4M3 Conversions F1–F8, NUMA `SYS_NICE` & Effort 75)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`baf61cd`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/baf61cd) | **F1 — Sparse indexer `idx_wq_b` FP8**: `AFF_IDX_WQB_FP8=1` preserves preshuffled FP8 weights and runs `batch_quant_tm_fp8_hip` + `batch_gemm_fp8_hip` in `indexer_one` / `batch_indexer_q` | Eliminates BF16 fallback in sparse indexer `wq_b` projection |
| [`b1e65c4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b1e65c4), [`baf61cd`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/baf61cd), [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f) | **F2 — Grouped b32 `attn_out_a` FP8**: `AFF_ATTN_OUT_A_FP8=1`, `batch_attn_out_prep_fp8_hip`, `batch_gemm_fp8_grouped_b32_hip`, `test_wave2_kernels` Test 11 | **`-25.2%` `b_attn_out`** (`211.71 -> 158.40–159.55 us/call`) |
| [`b1e65c4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b1e65c4), [`baf61cd`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/baf61cd), [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f) | **F3 — DSpark `mtp_main_proj` FP8**: `AFF_MTP_PROJ_FP8=1`, `batch_quant_tm_fp8_hip(..., n_live)` tail zeroing, Test 12 | Skips `draft_transpose_pad_kernel`; **`64/64` exact parity** (`4.27 vs 4.27`) |
| [`6383b19`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6383b19), [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f) | **F4 — Packed hardware E4M3 TP=2 all-reduce**: `pack4_e4m3` + `e4m3_decode_pk` in `tp_allreduce.hip` + `test_gpu_ports` Test 24 | Hardware packed FP8 conversion with ascending rank accumulation preserved |
| [`b1e65c4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b1e65c4), [`baf61cd`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/baf61cd), [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f) | **F5 — Raw MXFP8 Engram H2D + GPU requant**: `EngramTables::gather_mxfp8`, `engram_mxfp8_requant_fp8_hip` (`11` VGPRs, `16` occ), `AFF_ENGRAM_RAW_H2D=1`, Test 25 | Eliminates CPU F32 Engram dequant; **`64/64` parity** + `129,280/129,280` `rmse=0.0` |
| [`b1e65c4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b1e65c4), [`baf61cd`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/baf61cd), [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f), [`54692df`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/54692df) | **F6 — Group-128 FP8 E4M3 target LM head**: `quantize_bf16_to_fp8_g128_hip`, `matvec_fp8_g128_multix_hip`, `AFF_LMHEAD_FP8=1` promoted default ON, Test 13 | **`320.6` vs `483.6 MiB/shard`**, **`+27` experts (`3,644` live)**, **`-36.9%` `b_mv_host`** (host wait `-86%`), `cos_sim=0.999905`, `kl=0.001601` |
| [`6383b19`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6383b19), [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f) | **F7 — Hardware `e4m3_enc` & subnormal carry fix**: `v_cvt_pk_fp8_f32` / clamped `e4m3_enc_sw` + `[7.5*2^-9, 8*2^-9)` `0x08` carry in `device_math.h`, `attention_gpu.hip`, `attn_flash.hip` + Test 23 | Aligns host/device E4M3 boundary rounding; cross-version `pcache` restore **`3,584/4,026`** |
| [`b1e65c4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b1e65c4), [`baf61cd`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/baf61cd), [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f) | **F8 — 2-wide norm-quant & uniform `AFF_O_FP8_QDQ=1`**: 2-wide `cvt_pk_fp8_f32` in `batch_rms_norm_q8_kernel`, `hcn_norm_kernel`, `hcn_norm_v41_kernel` + `o_fp8_qdq_enabled()` default ON + Test 14 | Halves FP8 quant conversion instructions across norm-quant kernels; unifies `attn_out` QDQ |
| [`2abc33f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2abc33f), [`54692df`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/54692df) | **NUMA `SYS_NICE` & `--default-effort 75`**: `--cap-add SYS_NICE` unlocks `SYS_mbind(MPOL_PREFERRED -> node 0)`; `VERSION=5.6.0`, deploy effort `75` | **`100.0%` (`47,804,160 / 47,804,160`)** `host_pool` on Node 0 (`Engram` spills cleanly to Node 1, `0.00 pgscank/s`) |

### v5.5.0 Patches (Wave 8 — Radiance Ports R1–R7)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`e9279b1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e9279b1) | **R1 — Pure-LDS barriers & fine-grained fences**: `lds_barrier()`, `s_wait_storecnt 0x0`, agent acquire/release fences across `indexer_gpu`, `batch_kernels`, `digest`, `dense_gpu`, `tp_allreduce` | Eliminates unnecessary VMEM drain stalls across pure-LDS workgroup boundaries |
| [`e9279b1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e9279b1), [`55de363`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/55de363) | **R2 — Coded BF16 TP=2 all-reduce**: `TpReduce::Coded` (`tp_ar_coded_kernel`, `tp_ar_coded_staged_kernel`, `r4d_arc_enc`/`dec`, `0xFF` raw fallback) + `test_gpu_ports` `13c` | Opt-in (`AFF_TP_AR_CODED=0`): **`-54.8%` KL vs FP32** at `~2.5%` 64K PP cost |
| [`e9279b1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e9279b1) | **R3 — Register-form AR+HC & early wake**: `RegForm` (`AFF_AR_REG_FORM=1`, `kRegCap=12`) + `AFF_AR_WAKE_STORE=1` early wake store (`AFF_AR_FAST_REL=0`) | Avoids global `block` reloads after peer sync and starts peer wakeup earlier |
| [`e9279b1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e9279b1), [`2df7638`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2df7638), [`55de363`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/55de363) | **R4 — Pre-collapsed AR + V4.1 RMSNorm**: `HasPreCollapse` (`AFF_FUSE_AR_RMSNORM=1`) in `tp_ar_batch_hc_expand_kernel` + `batch_hc_norm_v41_only_hip` / `batch_hc_head_norm_only_hip` + `test_wave2_kernels` Test 7 | Eliminates separate `hcn_v41_collapse_sq_kernel` pass on `nb=16` narrow batches |
| [`e9279b1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e9279b1), [`2df7638`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2df7638), [`55de363`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/55de363) | **R5 — Lossless 12.25-bit `bf16x12` target LM head**: `AFF_LMHEAD_BF16X12=1`, chunk-packed SoA + host CSR escapes, `matvec_bf16x12_multix_hip` & `batch_gemm_bf16x12_hip` + Test 10 | Bit-exact BF16 output head with **`+24` resident experts (`3,593 -> 3,617`)** |
| [`27d1402`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/27d1402), [`55de363`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/55de363) | **R6 — Incremental SuffixDecoding + depth stop**: `src/engine/suffix_draft.h` (`AFF_DRAFT_SUFFIX=1`) + `AFF_DRAFT_DEPTH_STOP=1` + `test_suffix_draft` | Zero-GPU-draft proposals (`<=15` tok); **`+43.1%` `code_edit`**, **`+25.5%..+36.2%`** `l4k..l64k` |
| [`e9279b1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e9279b1), [`2df7638`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2df7638) | **R7 — Side-band Infinity Cache prefetch**: `Model::BatchOps::prefetch_hint`, `AFF_PREFETCH_BESIDE=0` (`AFF_PREFETCH_MB=8`, `AFF_PREFETCH_BLOCKS=16`) | Opt-in locked `0` after ablation showed `-15.5%..-33.2%` bandwidth contention |

### Engine & Optimization History (`v1.0.0` → `v5.4.0`)

| Diff | Change | Measured Effect |
|---|---|---|
| [`91e78ba`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/91e78ba) | **DeepSeek ViT on the CPU**, wired into prefill and chat endpoint (2D-RoPE half rotation, channel-major aligner, aspect-preserving pad) | Embedding cosine vs reference `0.31 -> 0.85`; image grounding works |
| [`cbb3f07`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/cbb3f07) | ViT **weight-stationary GEMM + AVX-512 attention** | `546×546`: `13.2 s -> 3.25 s`; `1024×1024`: `38 s` |
| [`e1a2025`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e1a2025) | ViT **query-blocked attention**; opt-in engram page-cache warm (`AFF_ENGRAM_WARM`) | `74×74`: `38.4 s -> 23.3 s`, numerically identical |
| [`cac0510`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/cac0510) | Size compressed KV cache **per kv source, not per layer** | KV `1016 -> 100 MiB/card`; resident experts `2206 -> 2357` |
| [`997489c`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/997489c) | **Tile the indexer byte mask** over the prefill chunk | Prefill arena `2068 -> 1426 MiB/card`; resident experts `2357 -> 2462` |
| [`78244dc`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/78244dc) | **Persist learned placement heat plane** across restarts (`--placement-save`) | Residency survives restarts |
| [`a4c9f85`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a4c9f85) | Recover **marker-less ("bare") DSML tool calls** and stop at block close | Poisoned 117k replay dropped `4360 -> 195` tokens |
| [`bc42be2`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/bc42be2) | DSpark **confidence head** + opt-in gating (`AFF_SPEC_CONF_T`) | Wash on 2 cards — kept as calibration knob |
| [`27ec8fa`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/27ec8fa) | Opt-in DSpark backoff after zero-accept streak (`AFF_SPEC_BACKOFF=N`) | Kept as tunable knob |
| [`1ae7c09`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1ae7c09) | **SSE keep-alive** while tool call is withheld | Long tool calls avoid client idle timeouts |
| [`2a4478f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2a4478f) | **On-GPU imatrix calibration**, **bounded replay** (`AFF_BOUNDED_REPLAY`), **soft resident bias** (`AFF_RESIDENT_BIAS`), pinned sampler staging, async peer-copy overlap, `AFF_BLOCK_AT` hooks | Host-device copies overlap; in-engine imatrix calibration |
| [`2779348`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2779348) · [`patches/AFF_NOBUDGET_MAX_TOKENS.patch`](patches/AFF_NOBUDGET_MAX_TOKENS.patch) | Bound default `max_tokens` when omitted in request | Prevents runaway 55k-token slots without cap |
| [`154eb2b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/154eb2b) | **`v1.1.0` Radiance & KTransformers ports**: `AFF_FUSE_HC_TAP`, `AFF_DRAFT_HEAD_INT4`, `AFF_O_FP8_QDQ`, Cactus capped rejection, `namespace::name` tool parsing | Decode `17.08 -> 21.96 tok/s` (`+28.6%`) @163k–171k ctx; `-42.8 ms/block` |
| [`23ec996`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/23ec996), [`6c77094`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6c77094), [`308638e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/308638e) | Coalesced TR `MT=1` sub-tile loads, `AFF_MOE_RECON_TILES=32`, opt-in `AFF_HADAMARD_ROT` & `AFF_PREFETCH_RING` | Removes ~480 empty GPU launches/verify step |
| [`7fd7a71`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/7fd7a71), [`9e5db70`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/9e5db70), [`1f0d668`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1f0d668) | **`v4.2.0` VRAM & placement guards**: `hip_free_vram_checked`, `--placement-save-secs`, hysteresis `1.6 / 3.0`, HTTP 400 guard | 479k free VRAM `66 -> 920 MiB`; H2D churn `113 -> 52 GiB` (`-54%`) |
| [`026a9b0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/026a9b0), [`3a06ea1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/3a06ea1) | **`v4.3.0`**: fused `AFF_V41_HC_FUSED=1`, LDS FP8 scale prefetch, zero-copy `b_pre` swap, `AFF_PREFILL_FREEZE_PLC=1`, `AFF_BONUS_SLAB=1` | Decode `16.33 -> 19.27 tok/s`; batch-8 `10.9 -> 21.4 tok/s`; `3,367` experts |
| [`21ba484`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/21ba484), [`fa1588b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/fa1588b), [`5275c64`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/5275c64) | **Wave 0 (`v4.3.3`)**: premature EOS `<think>` fix, `GET /health`, `--raw-completions`, `cached_tokens`, branch unification | Single linear `main`; 7/7 tests PASS |
| [`17682d7`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/17682d7), [`3551e14`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/3551e14), [`34610b4`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/34610b4), [`718b42e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/718b42e) | **Wave 1 (`v4.4.0`) + ROCm 10.1**: multi-slot prefix cache, `heat -> static` fallback, `.scale` fix, `AFF_CACTUS_ESCAPE=0.25`, DSML typed tags | Decode `18.31 -> 20.41 tok/s` (+10.4%); repetition lock-in **`0/20 (0%)`** |
| [`f849997`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/f849997), [`bf2ae04`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/bf2ae04), [`cbf07da`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/cbf07da), [`14f149d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/14f149d), [`9ec7c47`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/9ec7c47) | **Wave 2 (`v4.5.0`)**: `AFF_HC_FUSED_V2=1`, `AFF_HC_CHAINED=1`, `AFF_HC_CHAINED_MIN_ROWS=1`, KL harness, gated `AFF_EMBED_HOST` & `AFF_MOE_SUMMED_DOWN` | Decode **23.73 tok/s** (24.37 peak); batch-8 **22.4 tok/s**; KL `0.000000` |
| [`570e787`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/570e787), [`a02f669`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a02f669), [`264e8d5`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/264e8d5) | **Wave 3 (`v5.0.0`)**: RDNA4 `gfx1201` sparse attention indexer (`AFF_SPARSE_INDEXER=1`), radix top-512, 36 MiB scratch budget | **14.40× @64K** & **13.15× @128K**; **3,416 experts (+49)**; 9/9 tests PASS |
| [`a041faf`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a041faf) | **Wave 4 bake-off**: offline ROCm 10.1 build & evaluation of `StillDeadcode/radiance v2.1.0` | Confirmed open-source Radiance lacks V4.1 plugin, MLA/Engram & `F8_E8M0` |
| [`68011d2`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/68011d2), [`af2d390`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/af2d390), [`5dbad17`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/5dbad17), [`bd3bf03`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/bd3bf03), [`39e48c6`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/39e48c6), [`1276495`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1276495), [`70b3aba`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/70b3aba), [`839665f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/839665f) | **Wave 4A (`v5.1.0`)**: DSML nested XML & multi-invoke split (#1020), `AFF_PCACHE_DELTA=1` & `ignore_eos` (#989), `gridDim.y > 65535` guard (#1006), `AFF_DRAFT_SKIP_MASKED=1` (#958), stream join invariants (#983/#984), CLI tools | DSpark acceptance **73.33%** (+5.81 pp); `1.42×` cached TTFT; 6/6 CPU tests PASS |
| [`63cd104`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/63cd104) | **`v5.1.1` hotfix**: `TP=2` multi-region delta prefix-cache restore offset fix + strict UTF-8 streaming/JSON escaping | Fixes multi-region offset mismatch & early EOS UTF-8 chunks; 6/6 CPU tests PASS |
| [`c52e95e`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/c52e95e) | **`v5.1.2` ThinkingBudget**: `--thinking-reply-reserve 4096`, `--thinking-loop-repeats 3`, Executive-Freeze Churn Breaker, cache-preserving `reasoning_effort: "none"` | Prevents runaway `<think>` exhaustion with 100% prefix-cache preservation; 7/7 CPU tests PASS |
| [`45ea4eb`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/45ea4eb), [`f424cfd`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/f424cfd), [`54c5d78`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/54c5d78), [`d24e31d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/d24e31d), [`60676eb`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/60676eb) | **`v5.2.0` host/server/tokenizer/pcache**: `fd_alive` disconnect polling, FIFO queue, 15 s SSE keepalives, lock-free `/health`, skip prefill logits, O(1) `decode_one` + BPE/LCP cache | Disconnect drops in `1.12 s` (`0` wasted tokens); cached TTFT `-47.0% @64K` / `-55.9% @100K`; 9/9 CPU `ctest` PASS |
| [`79e8ac7`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/79e8ac7), [`edba510`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/edba510), [`b13cbf2`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b13cbf2), [`34deb71`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/34deb71), [`3f24d07`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/3f24d07), [`e626921`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e626921), [`44e81ee`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/44e81ee) | **`v5.2.0` HIP/VRAM/decode**: `-616 MiB/card` dead buffer & Engram tiling reclaim, `AFF_FUSED_ATTN_OUT_PREP`, `AFF_FP8_NARROW128`, `AFF_REUSE_NORM_Q8`, prefill-before-decode sync | **`+101` resident experts (`3,517`)**; warm `tg2` **41.00–41.72 tok/s** (`+30.2%..+56.1%`); 4/4 GPU PASS |
| [`dfb34cb`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/dfb34cb), [`c20ed32`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/c20ed32), [`e1f6be3`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e1f6be3) | **`v5.3.0` RDNA 4 Wave32 HIP optimization**: Wave A primitives (`lds_barrier`, `dpp_xor_lane`, `AFF_WAVES`), Wave B compute/comms (`AFF_FP8_PREFILL_4X2`, `AFF_FP8_SPLIT_INLINE`, `AFF_TP_AR_STAGED`, `flash_kernel<2>` `occ=6`, `idx_quant_kernel` `scratch=0`), multi-GEMM null-band & WGP L0 acquire fence fix | **`+24.9%..+43.8%` `tg`** (`41.47–42.23 tok/s` @16K–64K), **`+37.05%` slot `blocks/s`**, **`-34.0%` `dense-gpu`**, **`-85.2%` `x_gu+x_down`**, ROCm `10.1` `+3.55%` composite vs `10.2`, `0` new ELF spills, **13/13 CPU + 5/5 GPU + 2/2 fallback PASS** |

### v5.4.0 Patches & Stabilization Commits (Wave 7)

Every individual `v5.4.0` optimization patch and stabilization commit (`9f44992..b2ab8d3`), traceable on GitHub:

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`9f44992`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/9f44992) | **Patch 1 — MoE kernel**: branchless `kHalfTR`, explicit `stage_a` prefetch, `s_tok` LDS hoist, device-plan recon skip, wider scatter grid (`test_moe_recon_tiles`) | Cuts routed-expert overhead & recon launch latency |
| [`e202e76`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e202e76) | **Patch 2 — Hybrid mask & zero-D2H full pool**: `AFF_HYBRID_CU_MASK`, hybrid `NT=8` bucket3, zero-D2H full immutable NUMA-0 THP host pool (`AFF_POOL_FULL=1`, `182.4 GiB`) | **`0.00 GiB` D2H**, **`+76` clean VRAM experts (`3,563` clean / `3,593` live)** |
| [`4760b1f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/4760b1f) | **Patch 3 — Pre-alloc, TP2 AR & shexp overlap**: pre-allocated split-K/compressor scratch, staged TP2 AR LDS cache (`AFF_TP_AR_STAGED_CACHE`), live-only `AR + hc_post` expand fusion (`AFF_FUSE_BATCH_AR_HC`), optional async `b_shexp` overlap | Cuts dense scratch churn & TP=2 BAR all-reduce traffic |
| [`97e9f1d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/97e9f1d) | **Patch 4 — Indexer, Flash, Engram & QDQ**: `K_VECS_PADDED` indexer LDS union + narrow verify (`nb<=8`), flash DPP reduction, W8A8 Engram `wkv` (`AFF_ENGRAM_FP8=1`) + ring, hardware FP8 QDQ (`AFF_HW_OQDQ=1`), RoPE/`hc_pre`/`hcn_v41_collapse_sq` spill fix | `-46.5%` MoE/dense trace overhead; `hcn_v41_collapse_sq` scratch `292 -> 0 B` |
| [`da295eb`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/da295eb) | **TP2 expand tail fix**: zero padded `out_hc` tail in `tp_ar_batch_hc_expand_kernel` + NaN-poisoned regression test | Prevents NaN leak across padded rows (`5 -> 16`) |
| [`6fce4ab`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/6fce4ab) | **Patch 5 — Async pcache, SSE & tokenizer**: pinned async batched KV save/load (`AFF_PCACHE_BATCH_IO`), post-SSE publish (`AFF_PCACHE_POST_SSE`), prefill/think/stride ckpts, single-pass `preencoded_ids` encode, persistent 3-bucket spec EMAs | Honest post-SSE `t_dec_end`, eliminates double 200K encode, warmer spec EMAs |
| [`ff50a23`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/ff50a23) | **Patch 6 — DRY, ThinkingBudget & placement**: gen-only DRY (`AFF_DRY_GEN_ONLY=1`), `eos`/`</think>`/`<｜*` & `vb.penalty_ids` exemptions, full-vocab newline `freeze_breaker` (`AFF_THINK_FREEZE_DISTINCT=56`), short-loop & novelty breakers, `reasoning_tokens` usage, anti-thrash `ExpertHeat`, `act_drain()` | Unblocks `</think>` transitions, reports `reasoning_tokens`, cuts hot placement churn |
| [`dcac58a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/dcac58a) | **Stabilization — KFD queue & WGP mask**: auto `GPU_MAX_HW_QUEUES=1` on `gfx12xx` (`KFD #9297` workaround), WGP-vs-CU bitmask readback via `hipExtStreamGetCUMask`, `AFF_PCACHE_PREFILL_CKPT=0` default | Eliminates random `~17–26 us`/kernel KFD multi-queue stall |
| [`521c4b5`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/521c4b5) | **Stabilization — Stride align & DRY reset**: chunk-aligned stride checkpoints (`std::gcd(prefill_chunk, B)`), fast placement/EMA defaults restored, DRY floor reset at `</think>` (`AFF_DRY_RESET_ON_THINK_CLOSE=1`) | Preserves full prefix-cache continuity across chunk boundaries |
| [`765a5af`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/765a5af) | **Stabilization — Single-SE mask & 64-blk stride**: default single-SE 25% contiguous hybrid CU mask on `gfx12` (`0x000000ff`, `8/32 WGPs`, `10` KFD queues) and `64`-block (`33,792`-tok) stride ckpt interval | **`6/6 = 100%` FAST (`45.81–48.24 tok/s` warm `tg`, `22.70` 4p DSpark, `1,409.0` @64K)** |
| [`b2ab8d3`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b2ab8d3) | **Sampler fix — Verbatim path/serial DRY guard**: raise `dry_min_repeats=4` and protect prompt-verbatim `(ng+1)`-grams (`c.second >= req_c` with `2x` threshold) | **3/3 consecutive functional DRY/path/serial PASS** |
| [`984feb8`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/984feb8) | **Release v5.4.0**: bump `VERSION`, `CMakeLists.txt`, `deploy/run.sh`, `CHANGELOG.md`, `README.md`, and paired benchmark/engine assessment report | **14/14 CPU + 5/5 GPU + 539 ELF kernels `0` spill** |

### V4.1 / Multimodal Port (branch `v41`, merged in history)

| Diff | Change | Improvement |
|---|---|---|
| [`e6070f5`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e6070f5) | V4.1 reasoning-effort prefix + `陪同下` token, byte-identical to reference `encoding.py` | Correct V4.1 chat encoding |
| [`e03a05b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e03a05b), [`774aa6a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/774aa6a), [`4165fce`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/4165fce), [`4bc938b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/4bc938b) | Engram gate/stride, engram BF16 weights, V4.1 no per-head RMS on `q` | Fixed silent numerical mismatches |
| [`d91ae9d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/d91ae9d) | Engram n-gram layers 1 and 14 (`91.6 GiB` tables), indexer, compressor | V4.1 architecture support |
| [`2dbb093`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/2dbb093) | Stop retrying KV growth the card cannot hold | Removes 64K decode cliff |

See [`CHANGELOG.md`](CHANGELOG.md) and [`THIRD_PARTY.md`](THIRD_PARTY.md) for full release notes and upstream attributions.

---

## Production Safety Invariants & Environment Variable Reference

### Hard Safety Invariants & Rejected Toggles

| Invariant / Flag | Setting | Reason |
|---|---|---|
| Target LM Head | **Group-128 FP8 E4M3** (`AFF_LMHEAD_FP8=1`, `AFF_LMHEAD_INT4=0`) | Never enable `AFF_LMHEAD_INT4=1` on target model (degrades perplexity and draft acceptance). Default `AFF_LMHEAD_FP8=1` (`cos_sim=0.999905`, `kl_ref_cmp=0.001601 <= 0.005`) supersedes `AFF_LMHEAD_BF16X12=1` (bit-exact BF16 fallback when `AFF_LMHEAD_FP8=0`). DSpark shares this FP8 head by default (`AFF_DRAFT_HEAD_INT4=0`, `+55` experts with `C1`). |
| Micro-Batch Sizing | `AFF_EQUAL_UBATCH=0` | Rejected: adds kernel overhead without reducing chunk count. |
| Device Prefetch Ring | `AFF_PREFETCH_RING=0` | Rejected: consumes 8–12 resident expert slots without PCIe 3.0 throughput gain. |
| Side-Band Prefetch Beside AR | `AFF_PREFETCH_BESIDE=0` | Opt-in disabled by default: regressed `-15.5%` to `-33.2%` on dual R9700 PCIe 3.0 x16. |
| Coded TP=2 All-Reduce | `AFF_TP_AR_CODED=0` | Opt-in disabled by default: reduces KL by `-54.8%` vs FP32 at `~2.5%` 64K prefill cost. |
| BF16 Wire TP=2 All-Reduce (`W2-5`) | `AFF_AR_HC_BF16=0` | Opt-in disabled by default: target-layer pre-sum BF16 rounding caused speculative warmup misses (`req00 0/3`) and `+19.3 ms/blk` slowdown in `step_c` ablation. |
| Dense/GEMV Non-Temporal Loads | `AFF_DENSE_NT_LOAD=0` | Opt-in disabled by default: `TH_LOAD_NT` on dense/GEMV/KV-Q-O/MTP weights bypassed `gfx1201` 64 MiB MALL + 8 MiB L2 (`l4k tg2` `41.50 -> 54.94 tok/s` when disabled; streaming routed-expert `ld_nt` stays ON). |
| Bonus Slab D2D Swap | `AFF_BONUS_D2D=0` | Opt-in disabled by default: TP2 asymmetric bonus D2D moves evicted static Card-1 shards (`90` slots) and queued `6.08 MiB` GDDR6 blits on demotion behind Card-0 PCIe H2D. |
| Coalesced Narrow MoE Scatter / Mover Event Wait | `AFF_MOE_SCATTER_COAL=0`, `AFF_MOVER_EV_WAIT=0` | Opt-in disabled by default after `nb_tok=6` wave-divergent lane masking and PCIe mover wait contention regressions. |
| Attention Lookahead | `AFF_ATTN_LOOKAHEAD=0` | Rejected as default: regressed median decode by `-11.4%` (`20.69 -> 18.33 tok/s`). |
| Host Embedding Offload | `AFF_EMBED_HOST=0` | Rejected: `token_embd` is already host-mmap'd at `0 MiB` VRAM (`-16%` decode overhead when set). |
| Summed MoE Down | `AFF_MOE_SUMMED_DOWN=0` | Rejected: extra PCIe reduction overhead without speedup. |
| MoE Execution Tier | **100% GPU Tensor Cores** | Never offload routed MoE compute to CPU. |
| KV Commit Lifespan | **Monotonic Commit** | Never unmap KV pages live (`kv_shrink_to`) to avoid page-table deadlock during streaming. |

### Production Environment Knobs

| Variable | Value in Production | Purpose |
|---|---|---|
| `AFF_ENGRAM_WARM` | `1` | Pre-warm mmapped Engram page tables |
| `AFF_SPEC_BACKOFF` | `2` | Adaptive DSpark draft backoff after zero-accept streak |
| `AFF_ADAPTIVE_WIDTH` | `1` | Adaptive speculative verify block width |
| `AFF_BOUNDED_REPLAY` | `1` | Bounded context replay recovery |
| `AFF_FUSE_HC_TAP` | `1` | Fuse `hc_post` reduction with DSpark tap capture |
| `AFF_DRAFT_HEAD_INT4` | `0` (opt-in `"1"`) | Dedicated INT4 DSpark draft LM head (default `0` shares `AFF_LMHEAD_FP8=1`) |
| `AFF_CACTUS_DELTA` | `0.35` | Cactus speculative divergence delta threshold |
| `AFF_CACTUS_CAP_R` | `0.5` | Cactus speculative rejection cap |
| `AFF_CACTUS_ESCAPE` | `0.25` | Convex escape mixture (`0/20` repetition lock-in @ `temp=0.6`) |
| `AFF_RESIDENT_BIAS` | `0.008` | Soft routing bias toward resident experts |
| `AFF_MOE_RECON_TILES` | `32` | Prefill MoE tile L2 reconciliation cap |
| `AFF_PREFETCH_RING` | `0` | Disabled expert prefetch ring |
| `AFF_NOBUDGET_MAX_TOKENS` | `24576` | Default token cap when request omits `max_tokens` |
| `AFF_THINK_REPLY_RESERVE` | `4096` | Reserved reply budget before `<think>` closure |
| `AFF_THINK_LOOP_REPEATS` | `3` | Loop detector threshold over `loop_span=64` |
| `AFF_THINK_FREEZE_BREAKER` | `1` | Executive-Freeze Churn Breaker inside `<think>` |
| `AFF_SPARSE_INDEXER` | `1` | Native `gfx1201` radix top-512 sparse attention indexer |
| `AFF_INDEXER_SCORE_BUDGET_MB` | `36` | Bounded score scratch allocation per card (`<= 48 MiB`) |
| `AFF_DRAFT_SKIP_MASKED` | `1` | Skip causally masked tiles in DSpark verification |
| `AFF_ATTN_LOOKAHEAD` | `0` | Disabled decode KV lookahead |
| `AFF_PCACHE_DELTA` | `1` | State-only persistent prefix cache delta checkpoints |

### `v6.7.0` Selective MXFP4 Speedup, Preshuffled WMMA, Native `b32` Engram & Multi-Class Loan Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_MXFP4_PRESHUFFLE` | Enabled (`1`, `"0"` disables) | Preshuffles `AFF_MXFP4` weights at host load time into `[ng][rt_cnt][h32][lane]` Wave32 WMMA layout and dispatches zero-`s_a`/zero-`s_sc` `expert_gemm_mxfp4_ps_wmma_kernel` (`32 B`-pitch LDS swizzle) |
| `AFF_ENGRAM_NATIVE_B32` | Enabled (`1`, `"0"` disables) | Runs `engram_wkv` via direct 32-scale MXFP8 `batch_gemm_fp8_b32_hip()`, eliminating double-FP8 requantization (`1.969608 -> 1.968476` PPL) and skipping `~24 MiB` `D.e_in` tile allocation when `(in_dim % 512) == 0` |
| `AFF_ENGRAM_BF16_P2P` | Enabled (`1`, `"0"` disables) | Packs Engram V-band slices into BF16 (`engram_pack_f32_to_bf16_hip`) for `nt >= 16` P2P transfers, halving PCIe Gen3 ×16 peer bytes (`320 -> 160 MiB/8k chunk`) |
| `AFF_LOAN_MULTI_CLASS` / `AFF_MOVER_SKIP_LOANED` | Enabled (`1`) / Enabled (`1`) | Enables deficit-weighted variable-stride 3-class `vram_loan` packing (`412` slots / `1,404.0 MiB/card` on `mxfp4mix`) and excludes loaned/bonus experts from miss promotions in `act_drain()` / `engine_tick()` |
| `AFF_PLC_CLASS_GAIN_SCALE` / `AFF_PLC_COOLDOWN_STEPS` / `AFF_PLC_MULTICLASS_TICK_CAP` | `0` / `4` / `0` (uncapped) | Multi-class placement tuning defaults (`GAIN_SCALE=0`, `mc_cap=0` empirically verified over Round 3 regressions; `cooldown=4` for multi-class containers) |
| `AFF_BY_SPLIT_UNIFIED` / `AFF_BY_SPLIT_MIN_TOK` / `AFF_PREF_BY_MIN_HITS` | Enabled (`1`) / `2048` / Auto (`4` at `>=512`, `2` at `>=129`) | Enables phase-split `gate+up` / `down` `D.b_y` SDMA staging on the unified MoE stream above `2048` tokens and filters cold-staged experts by router hit count |
| `AFF_PCACHE_DEFER_CKPT` | Enabled (`1`, `"0"` disables) | Two-stage prefill `pcache` checkpointing (`snapshot_roll()` `8.3 MiB` in `5.3–6.6 ms` pre-decode + post-SSE `commit_deferred()` flush) eliminating synchronous checkpoint `ttft1` stalls |
| `AFF_ROUTE_ASYNC_RING` / `AFF_SHEXP_PRESERVE_Q8` | Enabled (`1`) / Enabled (`1`) | Uses 256-slot async GPU event waits in `route_publish()` and isolates `batch_shexp` scratch via `pick_sw_scratch()` to preserve `D.q8`/`D.qs` reuse across MoE layers |
| `AFF_SMALL_M_BF16_GEMM` / `AFF_PREFILL_AR_LIVE_CLAMP` | Enabled (`1`) / Enabled (`1`) | Dispatches Wave32 DPP small-M BF16 GEMM (`rows <= 384`, `nb <= 16`) without `128`-row WMMA waste, and clamps prefill FP8 AR+HC expansion to `128`-aligned `live_nb` |
| `AFF_FLASH_SKIP_MASKED` / `AFF_RES_MALL_MULTI` / `AFF_MARKOV_W1_STAGE` | Enabled (`1`) / Enabled (`1`) / Enabled (`1`) | Skips masked FlashAttention tiles, enables MALL caching for multi-tile resident MoE weights, and stages Markov `w1` rows via 1-WG kernel to avoid 253-WG UVA reads |
| `AFF_SPEC_PROBE_NEIGHBOR` | Disabled (`0`, `"1"` enables) | Speculative draft neighbor probing locked OFF by default after Round 1 widened `suite_c` blocks (`313 -> 346`) and regressed `p4k tg2` |

### `v6.5.0` Dual-`gfx1201`, NUMA-1 THP Engram & DSpark/Prefill Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_MOE_UNIFIED_STREAM` / `AFF_MOE_INTERLEAVE_RANKS` | Enabled (`1`) / Enabled (`1`) | Collapses 8 MoE buckets / 2 streams into 4 unified buckets on `D.stream` when `hybrid_cu_frac() == 1.0` (removing 320 cross-stream `BARRIER_AND` packets/pass) and interleaves TP=2 ranks |
| `AFF_POOLED_MALL_MULTI` | Enabled (`1`, `"0"` disables) | Enables `kExpertTileCachePooledBit` (`0x80000000u`) cached MALL reads on multi-tile `NT=8` pooled expert weights (`VGPRs: 184`, `Occ=4`, `Spills: 0`) |
| `AFF_ENGRAM_THP_PACK` / `AFF_ENGRAM_MLOCK` | Enabled (`1`) / Disabled (`0`) | Packs `188.83 GiB` Engram W/S tensors into `[256B E4M3 \| 8B E8M0]` `2 MiB` THP `PackedThp` bound to NUMA Node 1 (`MPOL_BIND` + `MADV_POPULATE_WRITE` + `POSIX_FADV_DONTNEED`, `48 GiB` headroom guard); `AFF_ENGRAM_MLOCK=1` locks with `64 GiB` `MemAvailable` guard |
| `AFF_TP_AR_FP8_VEC4` | Enabled (`1`, `"0"` disables) | Enables `uint4` 16B vectorized P2P BAR stores in FP8 TP=2 all-reduce |
| `AFF_DRAFT_ATTN_SPLIT` | Enabled (`1`, `"0"` disables) | Enables split `draft_attend` (`nt=1, nsp=2`) during DSpark speculation |
| `AFF_IDX_FULL_BQ` | Enabled (`1`, `"0"` disables) | Uses full `b_q` indexer staging instead of capping at `36 MiB` (`idx_cap36`) |

### `v6.4.0` Radiance `2.4.1`, Dual-`gfx1201` PCIe & Warm-Ckpt Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_PCACHE_PREFILL_CKPT` | Enabled (`1`, `"0"` disables) | Radiance `#673` prefill & history-end `aff-pcache` checkpointing (`30.2k–588.5k tok/s` warm `pp2` in `0.1 s` on `v6.5.0`) |
| `AFF_PREFILL_FREEZE_PLC` | Enabled (`1`) | Radiance `#646` prefill placement freeze preventing mid-chunk GPU slab churn |
| `AFF_POOL_MLOCK` | Disabled (`0`, `"1"` enables) | Radiance `a8c8066d` opt-in `mlock2(MLOCK_ONFAULT)` on host expert pool slabs (with `lucebox` `DS41.md` `64 GiB` `MemAvailable` headroom guard in `v6.5.0`) |
| `AFF_EXPERT_HALFTR_DEDUP` / `AFF_PREF_BY_SPLIT_PHASE` / `AFF_RES_TILE128_MIN` | Reverted to `0` / `0` in `v6.5.0` (`512`) | `kHalfTrDedup` and split-phase `D.b_y` (`dim3(128, pref_cap)`) were reverted in `v6.5.0` in favor of bounded `pref_cap` (`16` blocks) + `O(P)` histogram ranker |
| `AFF_MOE_SINGLE_JOIN` | Disabled (`0`, opt-in) | Single-join MoE kernel path kept OFF after Wave 3 A/B (`+4.3% ms/blk` penalty) |
| `AFF_LOAN_BURST_ADMIT` / `AFF_LOAN_REFILL_STRIDE` / `AFF_LOAN_YIELD_PRIMARY` | **`1` / `8`** in `v6.5.0` (`2` / `4` in `v6.4.0`) / `1` | PCIe-safe `vram_loan` admission throttle (`kCandRefreshTicks=256`) paired with range-selective `reclaim_vram_loan_used` (`kCacheTop=256`, `b_{q,qtm,y}_reclaimed_hi` in `v6.5.0`) |
| `AFF_TP_AR_NARROW_BLK` | **`32`** (`live >= 2`) / **`16`** (`live == 1`) in `v6.5.0` (`16` in `v6.4.0`) | Cross-root-complex narrow TP all-reduce block flags preserving `use_reg_form` + `s_sleep(1)` spin backoff (`z > 1` in `v6.5.0`) |

### `v6.3.0` PCIe Prefill, `L20` Split, Wide DSpark, NUMA-1 Engram & `gfx1201` Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_PREF_BY_STAGE` / `AFF_PREF_BY_MIN_TOK` | Enabled (`1`) / `129` | Stages hot pooled experts across PCIe into `D.b_y` via `moe_pref_arena()` ahead of wide prefill MoE tiles once gated token count `>= 129` (`vram_loan_reclaimed_`) |
| `AFF_BEGIN_IDS_UVA` | Enabled (`1`, `"0"` disables) | Streams text-only chunk token IDs via UVA (`batch_begin_ids_uva`) without redundant host-staging copies |
| `AFF_GEMM_PREFILL_PP` | Enabled (`1`, `"0"` disables) | Enables `PingPongPrefill` (`NT == 8u`) and aligned `float4` split-K reduction in preshuffled prefill FP8 GEMMs (`gemm_fp8_body`) |
| `AFF_TP_AR_SPILL_INPLACE` | Enabled (`1`, `"0"` disables) | Enables `tp_ar_fp8_staged_kernel` in-place spill cache with `wave_barrier` when `in == out` |

### `v5.13.0` Wave 16 Prefill Chunk `8192`, Expanded `vram_loan` & Elastic VRAM Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `--prefill-chunk-size` / `AFF_PREFILL_CHUNK` | Auto **`8192`** when `min_free >= 24 GiB` (else `4096`), clamped `<= 8192` | Sets prefill token chunk size; hard-clamps `> 8192` with warning because `10240` hits `moe_plan`'s `65,548 > 65,536 B` RDNA 4 LDS ceiling (`4096` restores `3,919 + 200 = 4,119` decode experts) |
| `AFF_VRAM_LOAN` (Expanded) | Enabled (`1`, **`436` slots** / `1,325.1 MiB/card` at `c8192`) | Narrows decode guards (`b_hc*`, `b_norm`, `b_block`, `b_qtm`/`ext_ba8_narrow`, plus **`D.b_y`**) for **`4,211`** effective decode experts (`3,775 + 436`) with runtime `overlaps_by_loan`/`overlaps_qtm_loan` isolation |
| `AFF_PREFILL_FUSE_MULTI` | Enabled (`1`, `"0"` disables) | Enables wide `MTW=2` `batch_gemm_fp8_multi_hip` paired prefill projections alongside `try_tp_ar_fp8_hc_expand()` in `batch_hc_post_tap()` |
| `AFF_ENGRAM_THREADS` | Auto (`clamp(cores/2, 2..8)`, max `64`) | Overrides `EngramBgWorker` host gather thread pool size |
| `--vram-elastic` / `AFF_VRAM_ELASTIC` | Disabled (`0`, `"1"` enables; requires full host pool) | Backs GPU expert slabs in segment-granularity `VirtualSpan` chunks for live runtime shrink/regrow via `POST /v1/vram` and reports `vram_elastic` telemetry in `GET /health` |
| `--vram-segment-mib` / `AFF_VRAM_SEGMENT_MIB` | **`512 MiB`** (`>= 64 MiB`) | Sets physical `hipMemGenericAllocationHandle_t` segment size for elastic slab unmap/remap |
| `AFF_VRAM_WAIT_MS` | `0` ms (immediate `409 model_busy` if busy) | Optional drain wait timeout on `POST /v1/vram` before returning `409 Conflict` when requests are in flight |

### `v5.12.0` Wave 15 Decode Recovery, Prefill, Radiance `v2.3.0` & VRAM Loan Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_HYBRID_CU_FRAC` | `1.0` (unmasked `32/32` WGPs, `6` KFD queues) | Replaces `0.25` CU-masked stream default (which allocated `8` KFD queues and triggered ROCm `#9297`, costing `-24%..-30%` decode speed) |
| `AFF_VRAM_LOAN` | Enabled (`1`, `"0"` disables) | Dynamically loans unused `b_qtm` prefill tail (`+108` slots, `328.2 MiB/card`) for hot decode experts (`4,027` effective decode experts); reclaims & syncs `I.mv[dv]` with isolated `ext_bydn_`/`ext_ba8_` decode arenas (`fa9267b`) |
| `AFF_EQUAL_UBATCH` / `AFF_SKIP_DEAD_REPLAY_CUT` / `AFF_FOLD_REPLAY_TAIL` | Enabled (`1`, `"0"` disables) | Balances prefill microbatches, skips dead replay cuts, and folds replay tail with post-slice `attn_qkv`/`Engram`/`batch_slice_tail()` packing |
| `AFF_COMP_IDX_W8A8` / `AFF_IDX_TP_SPLIT` / `AFF_PREFILL_FUSE_AR_HC` / `AFF_TP_SCRATCH_FP8` | Enabled (`1`, `"0"` disables) | Enables W8A8 compressor/indexer, TP-split indexer projections, fused prefill AR+HC, and FP8 TP all-reduce scratch |
| `AFF_ROUTER_RANK` | `split` (`auto`/`0`/`1` override) | Splits BF16 router weight ownership 50/50 across both TP ranks with `route_mirror()` |
| `AFF_FLASH_EXP2` / `AFF_FLASH_KLATE` / `AFF_FLASH_LOWM_NOSPLIT` / `AFF_DRAFT_FLASH` | Enabled (`1`, `"0"` disables) | Enables Radiance `v2.3.0` `exp2` softmax, late K staging, nosplit low-M FlashAttention (skipping split-K reduction), and DSpark draft FlashAttention |
| `AFF_MHC_MIX_FAST` / `AFF_ROUTER_TOPK_V2` / `AFF_EXPERT_HAD32_DPP` / `AFF_TP_AR_PARITY` / `AFF_HEAD_GREEDY_LOCAL` | Enabled (`1`, `"0"` disables) | Enables vectorized mHC mix, wave-level router top-K, DPP32 Hadamard rotation, seq-counted TP AR guards, and greedy-local LM-head argmax |
| `AFF_DSPARK_HIP_GRAPH` / `AFF_PREFILL_STAGER` | Disabled (`0`, `"1"` enables) | Opt-in DSpark HIP-graph capture (`batch_b` `g=0` won `56.95` `l64k tg2`) and `AFF_PREFILL_STAGE_SLOTS=32` async prefill host stager |
| `AFF_HIP_DISABLE_VOPD` (CMake) | `OFF` | Build-time CMake option to disable AMDGPU VOPD dual-issue on HIP kernels for A/B testing |

### `v5.11.0` Wave 14 `gfx1201` Slab, Cache Hierarchy, Multi-ISA CPU & WMMA Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_DENSE_WEIGHT_SLAB` | Enabled (`1`, `"0"` disables) | Packs dense weights into shared `2 MiB` best-fit HIP allocations (`dense_vram` `-290 MiB` GPU0) |
| `AFF_ROUTER_RANK` | `auto` (`0`/`1` overrides) | Balances replicated BF16 router weight ownership across ranks (`3,938` shared + `10` bonus = `3,948` experts) |
| `AFF_CPU_ARCH` (CMake) | `avx` (`portable` \| `avx` \| `native`) | Sets baseline compiler target (`avx` = SandyBridge+; `portable` = SSE2 `qemu64`+; `AFF_NATIVE=ON` aliases `native`) |
| `AFF_CPU_ISA` (Runtime) | Auto (CPUID + OSXSAVE) | Forces runtime dispatch tier (`scalar`, `avx1`, `avx2`, `avx512`, `avx512vbmi`) at startup |
| `AFF_LMHEAD_NT` / `AFF_GEMM_SWIZZLE` | Enabled (`1`) / `8` | Decouples LM-head `TH_LOAD_NT` from `AFF_DENSE_NT_LOAD=0` and generalizes CTA M-band swizzle across `MTW={1,2}` |
| `AFF_IDX_SCORE_NT_STORE` / `AFF_IDX_SCORE_NT_BYTES` | Enabled (`1`) / `4194304` | Enables non-temporal stores on large indexer score buffers (`>= 4 MiB`) |
| `AFF_FLASH_LONGCTX_NT` / `AFF_FLASH_NT_MIB` | Enabled (`1`) / `32` | Enables `NT_KV` streaming hints on Flash K and row scales once KV spans exceed `32 MiB` |
| `AFF_DSPARK_PRELOAD` / `AFF_DSPARK_PRELOAD_MAX` | Disabled (`0`, `"1"` enables) | Opt-in DSpark hash-layer expert preload (`=1` spikes GPU0 to `329 W` on PCIe contention and drops `l16k tg2` `-33.9%`) |
| `AFF_LMHEAD_WMMA` / `AFF_LMHEAD_WMMA_MIN_T` | Disabled (`0`, `min_t=2`) | Opt-in FP8 WMMA target LM head kernel (`lmhead_fp8_g128_wmma_kernel`); slower than scalarized GEMV at `T<=16` |
| `AFF_DRAFT_KV_FP8_WMMA` | Disabled (`0`, `"1"` enables) | Opt-in FP8 WMMA draft KV projection path |

### `v5.10.0` Wave 13 KV Storage, Radiance `v2.2`, DSpark & Pipeline Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_LAZY_BKV` / `AFF_KV_ALIGN_COMMIT` / `AFF_KV_SKIP_DEAD_NCOMP` | Enabled (`1`, `"0"` disables) | Lands `/btw` lazy KV chunk allocation, aligned `VirtualSpan` commits, and conditional dead `n_comp` skip |
| `AFF_ALIAS_BG` / `AFF_ALIAS_BDX` | Enabled (`1`, `"0"` disables) | Aliases disjoint `b_g` and `b_dx` prefill buffers (`prefill arena` `654 -> 592 MiB/card`, **`+12` experts -> `3,946`**) |
| `AFF_ENGRAM_SPLIT_GATE` / `AFF_DRAFT_PROJ_FIXED_AR` | Enabled (`1`, `"0"` disables) | Splits Engram gate across GPUs (**`-40–45 MiB/tile`** P2P traffic) and runs fixed-shape DSpark projection AR |
| `AFF_FUSE_IDX_Q` / `AFF_IDX_TOPK_V2` / `AFF_IDX_CAND_MULTITOK` / `AFF_IDX_FULL_BQ` | Enabled (`1`, `"0"` disables) | Fuses indexer `Q` RoPE/QAT/quant (`idx_rope_qat_quant_kernel`), `idx_block_max_b8_kernel` + 11-bit radix top-k, multi-tok candidate scoring (`comp+idx` `112 -> 102 MiB/card`) |
| `AFF_KV_COMMIT_COALESCED` / `AFF_FLASH_SPLIT_V2` | Enabled (`1`, `"0"` disables) | Coalesced KV norm+FP8 commit (`kv_norm_commit_fp8r_coalesced_kernel`) and split Flash attention v2 |
| `AFF_DRAFT_ADAPTIVE_Q1` / `AFF_MARKOV_EXACT_PRUNE` / `AFF_DRAFT_NOISE_CACHE` | Enabled (`1`, `"0"` disables) | Adaptive `q=1` draft gate, exact Markov pruning (`markov_w2_norm_*` + `markov_step_pruned_*`), and draft noise cache (`batch_hc_seed_draft_bf16_kernel`) |
| `AFF_PCACHE_PIPELINE` | Enabled (`1`, `"0"` disables) | Double-buffered `gather[0..1]` prefix-cache restore paired with exact `payload_bytes` delta checkpoint reads |
| `--dspark-vram-experts N` | Disabled (`384/384` all-VRAM default) | Opt-in CLI cap for DSpark routed experts in VRAM (`384` default retained after sweep over `256`/`128`/`ram` regressed decode & prefill) |
| `AFF_POOL_MLOCK` / `AFF_FUSE_WOA_Q8` | Disabled (`0`, `"1"` enables) | Opt-in Wave 1/4 toggles locked OFF after FAST wave bisect (`140.93` / `141.52 ms/blk`) showed no gain / acceptance regression |

### `v5.9.0` Wave 12 Transfer, VRAM, Fusions & `code_edit` Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_SUFFIX_GATE_V2` / `AFF_DRAFT_SUFFIX_BURST_MAX` | Enabled (`1`) / `sfx_max` (`12`) | Enables `SuffixGate` v2 (`last_rejected` backoff + `proven_verbatim_relock` + `-20 ms` credit); Wave 5b caps burst default at `12` (opt-in up to `15`) |
| `AFF_HC_INPLACE` / `AFF_DENSE_ARENA_ALIAS_V2` / `AFF_SKIP_SINGLE_ARENA` / `AFF_MOE_CROSS_ALIAS` | Enabled (`1`, `"0"` disables) | In-place HC, v2 dense/MoE cross-aliasing, lazy single-tok arena (`-254/-256 MiB` prefill) |
| `AFF_MOE_PLAN_FAST` / `AFF_IDX_COMPACT_ALLOC` / `AFF_IDX_VMEM` | Enabled (`1`, `"0"` disables) | Decode16 planner alias, compact indexer buffers, and `VirtualSpan` lazy E4M3 commits (`-106 MiB/card`) |
| `AFF_ENGRAM_TP_SHARD` / `AFF_MTP_PROJ_TP_SHARD` | Enabled (`1`, `"0"` disables) | Row-shards `engram_wkv` and col-shards `mtp_main_proj` across TP=2 (`+121` experts -> **`3,934`**) |
| `AFF_MARKOV_PERSIST` / `AFF_FLASH_4WAVE_RESOLVE` / `AFF_FUSE_BATCH_KV_NORM_PREFILL` / `AFF_PREFILL_FUSE_HC_Q8` / `AFF_PREFILL_FUSE_AR_HC` | Enabled (`1`, `"0"` disables) | Persistent WGP Markov scan, 4-wave flash resolve, and prefill KV/HC-Q8/TP-AR fusions |
| `AFF_GFX12_CACHE_HINTS` / `AFF_FP8_GEMM_V2` / `AFF_EXPERT_DECODE_V2` / `AFF_TP_AR_FIXED_TOK` | Disabled (`0`, `"1"` enables) | Opt-in W3 toggles locked OFF after Wave 5b 4-arm ablation isolated `req00` `0/9` & `-6.2%..-10.5%` loss to them |

### `v5.8.0` Wave 11 `gfx1201` Rust, HIP/ASM, Arena & Cache Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_BATCH_ARENA_ALIAS` / `AFF_DENSE_ARENA_ALIAS` / `AFF_ROUTE_WT_ALIAS` / `AFF_SKIP_BOUNCE_PIN` | Enabled (`1`, `"0"` disables) | Aliases disjoint prefill/dense/router workspaces and skips redundant bounce pinning (`-192 MiB/card` prefill arena) |
| `AFF_IDX_CAND_GATHER` / `AFF_IDX_DEC_MULTITOK` / `AFF_IDX_NARROW` | Enabled (`1`, `"0"` disables) | Gather-only top-K candidate indexer (`-224 MiB/card` compressor+indexer -> **`+95` experts**) + multi-token/narrow decode scoring |
| `AFF_SAMPLER_FAST` / `AFF_HEAD_TM_FAST` / `AFF_QUANT_FAST` | Enabled (`1`, `"0"` disables) | Wave32 radix GPU sampler (`kCandCap=2048`), token-major head, and vectorized FP8 quantize kernels |
| `AFF_BF16_SPLIT_INLINE` / `AFF_MOE_PLAN_NARROW` / `AFF_TP_HC_DPP` / `AFF_TP_SCRATCH_FP8` | Enabled (`1`, `"0"` disables) | Inline BF16 split-K, narrow `nb<=16` MoE planner, DPP16 HC all-reduce, and shared FP8 TP scratch |
| `AFF_FUSE_BATCH_KV_NORM` / `AFF_BEGIN_BF16` / `AFF_MOE_BUCKET_CAPS` / `AFF_HYBRID_TILE128` | Enabled (`1`, `"0"` disables) | Narrow `b_nb_ <= kNarrowTok` KV norm+commit fusion (`1e-4f` 64-stripe determinism), BF16 begin, MoE bucket caps, tile-128 hybrid copy |
| `AFF_RUST_SAM` / `AFF_FAST_BPE` / `AFF_ENGRAM_ASYNC_DEC` / `AFF_PCACHE_PAR_RESTORE` / `AFF_PIN_NUMA0` | Enabled (`1`, `"0"` disables) | Rust `libaff_rust_accel.a` SAM, cached BPE merge, async AVX2 Engram decode overlap, parallel `pcache` restore, NUMA0 worker affinity |
| `AFF_DENSE_NT_LOAD` / `AFF_BONUS_D2D` / `AFF_MOE_SCATTER_COAL` / `AFF_MOVER_EV_WAIT` | Disabled (`0`, `"1"` enables) | Opt-in controls locked OFF after `gfx1201` L2/MALL, TP2 asymmetric D2D, occupancy, and PCIe ablations |

### `v5.7.0` Wave 10B DSpark, FP8 & PCIe Controls (`W2-1..W2-9`)

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_MARKOV_W2_FP8` | Enabled (`1`, `"0"` disables) | Quantizes `mtp_markov_w2` row-split per card to group-128 FP8 (`16.0 MiB/shard` vs `31.6 MiB/shard`) using `markov_step_fp8_g128_hip` (`W2-1`) |
| `AFF_MARKOV_W1_UVA` | Enabled (`1`, `"0"` disables) | Maps replicated `mtp_markov_w1` via pinned UVA host RAM (`63.1 MiB`, `0 MiB VRAM/card`, `W2-2`; frees `~112 MiB/card` draft dense weights with `W2-1` -> `+19` experts) |
| `AFF_MARKOV_P2P_SPIN` | Enabled (`1`, `"0"` disables) | Enables 2-GPU fine-grained PCIe spin-wait flags (`b_mk_fg`/`b_mk_flag`) and `markov_combine_p2p_kernel` in Markov reduction (`W2-3`) |
| `AFF_LMHEAD_FP8_MAX_T` | `16` (clamped `1..16`, `<=8` limits) | Maximum batched token width routed through `matvec_fp8_g128_multix_hip` (`T=1..16`, covering draft/verify batches `nb=9..16`, `W2-4`) |
| `AFF_AR_HC_BF16` | Disabled (`0`, `"1"` enables) | Opt-in BF16 PCIe wire compression (`uint2`) in `tp_ar_batch_hc_expand_kernel` (`W2-5`); locked OFF by default after target-layer BF16 wire ablation |
| `AFF_HEAD_SAMPLE_BF16` | Enabled (`1`, `"0"` disables) | Emits BF16 `y_bf16` logits directly from `matvec_fp8_g128_multix_hip` when `head_sample` consumes BF16 (`W2-6`) |
| `AFF_ACT_RING_V2` | Enabled (`1`, `"0"` disables) | Enables device-resident `act_dev_head_` and wave-ballot sparse `(exp, cnt)` `ActEntry` ring records in `moe_plan_kernel` / `act_drain()` (`W2-7`) |
| `AFF_MOE_FUSE_GU_LAUNCH` | Enabled (`1`, `"0"` disables) | Fuses MoE gate+up `expert_gemm_wmma_kernel` launches per bucket via `grid.z` (`tiles2`, `W2-8`) |
| `AFF_NARROW_RMS_NORM` | Enabled (`1`, `"0"` disables) | Routes narrow non-quantized RMSNorm calls through `batch_rms_norm_q8_kernel` (`W2-8`) |
| `AFF_FLASH_Q_E4M3` | Enabled (`1`, `"0"` disables) | Stages E4M3 `Q` + `q_scales` via `batch_head_rope_q8_tr_hip` into `flash_kernel` LDS (`allow_q_e4m3=true`, `W2-9`; `flash_kernel<2>` `230` VGPRs @ `occ=6`) |

### `v5.6.2` Wave 10A DSpark, Loop-Breaker & Quick-Win Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_ROUTER_RANK0_ONLY` | Enabled (`1`, `"0"` disables) | Allocates BF16 router weights on Rank 0 only and removes unused `D.rbias[h]` buffers (`C1`; frees ~`161 MiB` on Card 1) |
| `AFF_AR_FIXED_BLK` | `32` (`"0"` disables) | Locks `ar_blk=32` in `tp_ar_batch_hc_expand` for narrow `RegForm` batches (`nb <= 16 && live <= 16`) to stop host sync stalls (`A1`) |
| `AFF_DRAFT_ATTN_NHB` | `2` (`"0"` / default `kHeadsPerBlk`) | Caps heads-per-block on narrow batched MQA (`flat_n != 0 && n <= 8 && n_head >= 16`) for higher `draft_attend` CU occupancy (`B4`) |
| `AFF_ADAPTIVE_COST_RESCALE` | Enabled (`1`, `"0"` disables) | Proportionally rescales adjacent `cost_ema[q]` buckets when live `cost_ema[q_off]` updates (`D1`) |
| `AFF_REPEAT_PENALTY_DYNAMIC` | Enabled (`1`, `"0"` disables) | Refreshes `vb.penalty_ids` per block while exempting `eos`, `think_marker_ids`, and DSML `dry_exempt_ids` (`BUG-5`) |
| `AFF_THINK_SHORT_LOOP_SPAN` / `REPEATS` / `WINDOW` | `16` / `3` / `1024` | Detects short exact cyclic token loops inside `<think>` (`BUG-7`) |
| `AFF_THINK_SHORT_NOVELTY_WINDOW` / `MIN_TOKENS` / `MIN` | `128` / `160` / `0.20` | Closes rapid mantra/low-bigram-diversity `<think>` loops (`short_low_novelty`, `BUG-7`) |
| `AFF_THINK_NOVELTY_WINDOW` / `MIN_TOKENS` / `MIN` | `512` / `1024` / `0.28` | Long-window trailing bigram novelty breaker inside `<think>` |
| `AFF_THINK_FREEZE_DISTINCT` | `56` | Distinct-token ceiling for Executive-Freeze churn detection (`freeze_churn`) |

### `v5.6.0` Wave 9 FP8 E4M3 & NUMA Controls (`F1–F8`)

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_IDX_WQB_FP8` | Enabled (`1`, `"0"` disables) | Preserves preshuffled FP8 weights on `idx_wq_b` (`(cols % 128) == 0`) and dispatches `batch_quant_tm_fp8_hip` + `batch_gemm_fp8_hip` in `indexer_one` and `batch_indexer_q` (`F1`) |
| `AFF_ATTN_OUT_A_FP8` | Enabled (`1`, `"0"` disables) | Enables `batch_attn_out_prep_fp8_hip` + `batch_gemm_fp8_grouped_b32_hip` on preshuffled `attn_out_a` when `AFF_O_FP8_QDQ=1` (`F2`, `-25.2%` `b_attn_out`) |
| `AFF_MTP_PROJ_FP8` | Enabled (`1`, `"0"` disables) | Preserves preshuffled FP8 on `mtp_main_proj` and quantizes live rows via `batch_quant_tm_fp8_hip(..., n_live)` ahead of `batch_gemm_fp8_hip` (`F3`) |
| `AFF_ENGRAM_RAW_H2D` | Enabled (`1`, `"0"` disables) | Streams raw MXFP8 rows via `EngramTables::gather_mxfp8` and requantizes on GPU (`engram_mxfp8_requant_fp8_hip`, `11` VGPRs / `16` occ; requires `AFF_ENGRAM_FP8=1`, `F5`) |
| `AFF_LMHEAD_FP8` | Enabled (`1`, `"0"` disables) | Chunk-quantizes target `output` to group-128 E4M3 (`quantize_bf16_to_fp8_g128_hip` + `matvec_fp8_g128_multix_hip`; `320.6` vs `483.6 MiB/shard`, `+27` experts: `3,617 -> 3,644` live; supersedes `AFF_LMHEAD_BF16X12` when `AFF_LMHEAD_INT4=0`, `F6`) |
| `AFF_O_FP8_QDQ` | Enabled (`1`, `"0"` disables) | Uniformly defaults `o_fp8_qdq_enabled()` ON across both single-token `attn_out` and batched `batch_attn_out` (`F8`) |
| `--cap-add SYS_NICE` | Enabled in `deploy/` | Docker capability permitting `SYS_mbind(MPOL_PREFERRED -> node 0)` (`rc=0`), pinning `100.0%` of `host_pool` pages on Node 0 alongside both R9700 GPUs while `Engram` spills cleanly to Node 1 |
| `--default-effort 75` | Default in `deploy/` | Sets DeepSeek V4.1's native high reasoning effort default in [`deploy/run.sh`](deploy/run.sh) and [`deploy/deepseek-v41-affinity.service`](deploy/deepseek-v41-affinity.service) |

### `v5.5.0` Radiance Port Toggles (`R1–R7`)

| Variable | Default Behavior | Description |
|---|---|---|
| `AFF_AR_WAKE_STORE` | Enabled (`1`, `"0"` disables) | Posts peer wake store at entry of TP=2 all-reduce kernels before sequence counter atomic (`tp_allreduce.hip`) |
| `AFF_AR_REG_FORM` | Enabled (`1`, `"0"` disables) | Caches up to `kRegCap=12` `block` elements per thread in VGPRs across peer sync in `tp_ar_batch_hc_expand_kernel` / `tp_ar_kernel` |
| `AFF_AR_FAST_REL` | Disabled (`0`, `"1"` enables) | Uses relaxed system atomic stores when publishing TP=2 peer flags (`tp_allreduce.hip`) |
| `AFF_TP_AR_CODED` | Disabled (`0`, `"1"` enables) | Opt-in lossless 12.125-bit exponent-delta coded BF16 TP=2 all-reduce above `128 KiB` (`-54.8%` KL vs FP32 at `~2.5%` 64K PP cost; also selectable via `AFF_TP_AR_MODE=coded\|fp8\|exact`) |
| `AFF_FUSE_AR_RMSNORM` | Enabled (`1`, `"0"` disables) | Fuses V4.1 `collapse+sq` pre-RMSNorm reduction (`HasPreCollapse`) into `tp_ar_batch_hc_expand_kernel` for `nb=16` narrow batches |
| `AFF_LMHEAD_BF16X12` | Enabled (`1`, `"0"` disables) | Packs target `output` weight in lossless 12.25-bit 32-col SoA + host CSR escape tables (`+24` resident experts in `v5.5.0`; superseded in `v5.6.0` when `AFF_LMHEAD_FP8=1` and ignored when `AFF_LMHEAD_INT4=1`) |
| `AFF_DRAFT_SUFFIX` | Enabled (`1`, `"0"` disables) | Enables CPU incremental `SuffixDraftIndex` speculative drafter ahead of `dspark_draft` |
| `AFF_DRAFT_SUFFIX_DYNAMIC` | Enabled (`1`, `"0"` disables) | Gates `SuffixDraftIndex` preemption against live GPU DSpark utility (`v5.6.1` `SuffixGate`) |
| `AFF_DRAFT_SUFFIX_GAIN` | `1.05` (min `0.5`) | Required utility multiplier `(1 + eff_expect)/sfx_cost` over GPU DSpark utility before preempting |
| `AFF_DRAFT_SUFFIX_MIN_MATCH` | `4` (clamped `1..12`) | Minimum trailing suffix match length (`L..L+3` checked longest-first) |
| `AFF_DRAFT_SUFFIX_MIN_SCORE` | `0.35` | Minimum cumulative empirical transition probability `D` to extend suffix draft |
| `AFF_DRAFT_SUFFIX_MAX` | `12` (clamped `1..15`) | Maximum tokens proposed per SuffixDecoding step (`<= kSpecTok - 1`) |
| `AFF_DRAFT_SUFFIX_MIN_EXPECT` | `2.0` | Minimum expected accepted token count (`sum(D)`) required to commit a suffix draft |
| `AFF_DRAFT_DEPTH_STOP` | Enabled (`1`, `"0"` disables) | Skips unhelpful DSpark calls (`7/8` cadence) when `surv_ema[1]` utility drops below `q=1` (or `zero_run >= 2` when `AFF_SPEC_BACKOFF=0`) |
| `AFF_PREFETCH_BESIDE` | Disabled (`0`, `"1"` enables) | Opt-in side-band Infinity Cache prefetch CTAs inside `tp_ar_batch_hc_expand_kernel` (locked `0`; measured `-15.5%..-33.2%` when enabled) |
| `AFF_PREFETCH_MB` | `8` (MiB cap) | Per-tensor byte budget for side-band weight prefetch when `AFF_PREFETCH_BESIDE=1` (`0` disables prefetch payload) |
| `AFF_PREFETCH_BLOCKS` | `16` (min `1`) | Number of extra prefetch CTAs launched beside AR when `AFF_PREFETCH_BESIDE=1` |

### `v5.4.0` Queue/SE Stabilization, Prefix-Cache & DRY Control Toggles

| Variable | Default Behavior | Description |
|---|---|---|
| `AFF_KEEP_HW_QUEUES` | Disabled (`0`) | Set `1` to bypass automatic `GPU_MAX_HW_QUEUES=1` on `gfx12xx` (`KFD #9297` workaround) |
| `AFF_HYBRID_CU_FRAC` | `0.25` | Fraction of device WGPs/CUs assigned to the hybrid PCIe stream (`0.25` = single SE0 `0x000000ff` on 32-WGP `gfx1201`) |
| `AFF_HYBRID_CU_STRIPE` | Disabled (`0`) | Set `1` to stripe across Shader Engines instead of contiguous single-SE allocation |
| `AFF_POOL_FULL` | Enabled (`1`) | Pins all `15,360` experts in immutable host THP RAM for `0.00 GiB` D2H placement (`"0"` disables) |
| `AFF_PCACHE_STRIDE_BLOCKS` | `64` | Chunk-aligned mid-prefill prefix-cache checkpoint interval in blocks (`64` -> `33,792` tokens at chunk `2816`) |
| `AFF_PCACHE_THINK_CKPT` | Enabled (`1`) | Publishes a prefix-cache resume checkpoint when `</think>` closes before tool calls or reply text |
| `AFF_PCACHE_PREFILL_CKPT` | Disabled (`0`) | Optional prefill-end checkpoint before decode (`"1"` enables) |
| `AFF_PCACHE_BATCH_IO` / `AFF_PCACHE_POST_SSE` | Enabled (`1`) | Pinned async batched KV save/load and post-SSE client flush prefix-cache publish |
| `AFF_DRY_GEN_ONLY` / `AFF_DRY_RESET_ON_THINK_CLOSE` | Enabled (`1`) | Restricts DRY (`dry_min_repeats=4`, `2x` prompt-verbatim protection) to generated tokens and resets DRY floor at `</think>` |

### `v5.3.0` HIP Kernel Control & Diagnostic Toggles

| Variable | Default Behavior | Description |
|---|---|---|
| `AFF_FP8_PREFILL_4X2` | Enabled (`"0"` disables) | Enables `4×2` wave tiling + `kGroupM=8` MALL swizzle in prefill FP8 GEMMs |
| `AFF_FP8_SPLIT_INLINE` | Enabled (`"0"` disables) | Enables inline atomic split-K accumulation (`kSplitCtrFloats=1024`) in narrow decode FP8 GEMMs |
| `AFF_TP_AR_STAGED` | Enabled (`"0"` disables) | Enables staged `S=8` TP=2 FP8 BAR push/fold overlap for payloads `>= 4 MiB` |
| `AFF_TP_AR_STAGES` | `8` (clamped `1..8`) | Stage count for `tp_ar_fp8_staged_kernel` |
| `AFF_FLASH_MIN_TILES` | `0` (`1` if `n_tok<=16`, else `4`) | Minimum K-tiles per split slice in `mqa_attend_flash_hip` |
| `AFF_LEAD_GATE_IDLE` | Disabled (`"0"` / unset) | Set `"1"` to force `StaticPlacement::lead_gate` barriers even with no active host placement moves |

---

## Build, Test & Deploy Guide

### Pulling the Prebuilt Docker Image (GHCR)

A full sanitized container image containing engine source (`/opt/affinity-src`), ROCm `10.1.0-full` runtime, prebuilt `gfx1201` + portable **`AFF_CPU_ARCH=avx`** binaries, and all unit/GPU test suites (with zero credentials, API keys, host paths, or non-code local docs) is published on GitHub Container Registry:

```sh
docker pull ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.7.0
docker tag ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.7.0 deepseek-affinity:v6.7.0
```

### Building the Docker Image & Portable CPU ISA Selection

Default production toolchain is **`docker.io/rocm/dev-ubuntu-24.04:10.1.0-full`** (`Dockerfile` installs Rust `1.99.0` `--profile minimal` and builds with `-DAFF_CPU_ARCH=avx` for SandyBridge+ compatibility while dispatching AVX2/FMA/AVX512/AVX512VBMI dynamically at runtime via `AFF_CPU_ISA`):

```sh
SHORT_SHA=$(git rev-parse --short HEAD)
docker build -f Dockerfile \
  --build-arg AFF_VERSION=v6.7.0 \
  --build-arg AFF_GIT_SHA="$SHORT_SHA" \
  -t deepseek-affinity:v6.7.0 .
```

Optional non-AVX (`portable` x86-64 SSE2) offline CMake build:

```sh
cmake -S . -B build-portable -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAFF_HIP=OFF -DAFF_CPU_ARCH=portable
cmake --build build-portable -j
ctest --test-dir build-portable --output-on-failure
```

Optional ROCm `10.2.0-full` comparison build:

```sh
docker build -f Dockerfile \
  --build-arg BASE_IMAGE=docker.io/rocm/dev-ubuntu-24.04:10.2.0-full \
  --build-arg AFF_VERSION=v6.7.0 \
  --build-arg AFF_GIT_SHA="$SHORT_SHA" \
  -t deepseek-affinity:v6.7.0-rocm10.2 .
```

### Verification Commands

Rust workspace tests on host and CPU / offline container `ctest` (`6/6` CPU tests + ELF link audit, no GPU required):

```sh
cargo test --workspace --release
docker run --rm --security-opt label=disable --entrypoint bash deepseek-affinity:v6.7.0 -c '
  ldd /usr/local/bin/affinity | grep -i "not found" && exit 1 || true
  ctest --test-dir /opt/affinity-src/build -R "^(expert_heat|server|o_fp8_qdq|w4_head|suffix_draft|cpu_dispatch)$" --output-on-failure
'
```

GPU kernel test suites (`deepseek-affinity:v6.7.0`, requires exclusive GPU access):

```sh
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --security-opt label=disable --entrypoint bash -e HSA_ENABLE_COREDUMP=0 \
  deepseek-affinity:v6.7.0 -c '
    ctest --test-dir /opt/affinity-src/build --output-on-failure
  '
```

### Serving DeepSeek-V4.1-Flash

Run via [`deploy/run.sh`](deploy/run.sh) or systemd unit [`deploy/deepseek-v41-affinity.service`](deploy/deepseek-v41-affinity.service) (add `--vram-elastic --vram-segment-mib 512` to enable live `/v1/vram` resizing):

```sh
docker run --name deepseek-affinity \
  --security-opt label=disable \
  --cap-add SYS_NICE \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --cpuset-cpus=0-95 \
  -e AFF_ENGRAM_WARM=1 -e AFF_SPEC_BACKOFF=2 -e AFF_ADAPTIVE_WIDTH=1 \
  -e AFF_BOUNDED_REPLAY=1 -e AFF_FUSE_HC_TAP=1 \
  -e AFF_CACTUS_DELTA=0.35 -e AFF_CACTUS_CAP_R=0.5 -e AFF_CACTUS_ESCAPE=0.25 \
  -e AFF_RESIDENT_BIAS=0.008 -e AFF_MOE_RECON_TILES=32 -e AFF_PREFETCH_RING=0 \
  -e AFF_NOBUDGET_MAX_TOKENS=24576 -e AFF_THINK_REPLY_RESERVE=4096 \
  -e AFF_THINK_LOOP_REPEATS=3 -e AFF_THINK_FREEZE_BREAKER=1 \
  -e AFF_SPARSE_INDEXER=1 -e AFF_INDEXER_SCORE_BUDGET_MB=36 \
  -e AFF_DRAFT_SKIP_MASKED=1 -e AFF_ATTN_LOOKAHEAD=0 -e AFF_PCACHE_DELTA=1 \
  -p 8000:8000 \
  -v /models:/models \
  deepseek-affinity:v6.7.0 \
    -m /models/DeepSeek-V4.1-Flash-1017-MoonMath-aff/model-moonmath-1017.aff \
    --tokenizer /models/LLM-Models/DeepSeek-V4.1-Flash-1017-MoonMath-FP8/tokenizer.json \
    --host 0.0.0.0 --port 8000 \
    --raw-completions \
    --gpu-headroom-mib 384 \
    --dspark on \
    --dspark-model /models/DeepSeek-V4.1-Flash-1017-MoonMath-aff/model-moonmath-1017.dspark.aff \
    --engram /models/DeepSeek-V4.1-Flash-1017-MoonMath-aff/model-moonmath-1017.engram \
    --engram-tables /models/LLM-Models/DeepSeek-V4.1-Flash-1017-MoonMath-FP8 \
    --prefix-cache-dir /models/DeepSeek-V4.1-Flash-1017-MoonMath-aff/pcache \
    --prefix-cache-gib 64 \
    --persistent-prefix-cache \
    --kv-size 327680 \
    --kv-commit 262144 \
    --host-pool-mib 200000 --host-pool-reserve-mib 1024 \
    --placement-strategy demand \
    --placement-hysteresis 1.6 --placement-min-gain 3.0 \
    --placement-save /models/DeepSeek-V4.1-Flash-1017-MoonMath-aff/placement.affprof \
    --prefill-chunk-size 8192 \
    --vram-elastic --vram-segment-mib 512 \
    --default-effort 75 \
    --repeat-penalty 1.1 --repeat-last-n 96 --dry-delta 40 \
    --max-tokens-floor 0
```

Health check & live elastic VRAM control (`POST /v1/vram`, requires `--vram-elastic`):

```sh
# Health + live elastic VRAM telemetry
curl -sS http://127.0.0.1:8000/health
# {"status":"ok","version":"v6.0.0","git_sha":"...","resident_experts":3775,"free_vram_mib":[386,386],"vram_elastic":{"enabled":true,"reserve_mib":384,"expert_slots":3729,"expert_slots_full":3729,...}}

# Shrink expert cache at runtime to leave >= 12000 MiB free VRAM per GPU (returns 409 model_busy if requests are active)
curl -sS -X POST http://127.0.0.1:8000/v1/vram \
  -H 'Content-Type: application/json' \
  -d '{"reserve_mib":12000}'

# Restore full symmetric expert pool (or target one device via {"reserve_mib":8192,"device":0}; use null for startup headroom)
curl -sS -X POST http://127.0.0.1:8000/v1/vram \
  -H 'Content-Type: application/json' \
  -d '{"reserve_mib":0}'
```

---

## Credits

- DeepSeek for the base model architecture and reference code.
- Yoshi Exeler / StillDeadcode for Affinity and Radiance algorithmic foundations.
- Lucebox AI ([Luce-Org/lucebox](https://github.com/Luce-Org/lucebox)) for bounded replay, adaptive verify width, and evaluation corpus.
- 05yuki ([05yuki/deepseek-v4.1-flash-1017-ktransformers](https://github.com/05yuki/deepseek-v4.1-flash-1017-ktransformers)) for INT4 LM head and tool namespace specs.
- `dealignai` and `pqhaz` for the uncensored and abliterated weights.
- [MoonMath-ai](https://huggingface.co/MoonMath-ai) for the edited DeepSeek-V4.1-Flash-1017 model used by this engine.
- Transformation of Affinity into this R9700-tweaked engine was executed with DeepSeek-V4.1-Flash, Gemini Neon, Gemini 4 Carbon, Gemini 4 Argon, and Gemini 4 Hydrogen.
