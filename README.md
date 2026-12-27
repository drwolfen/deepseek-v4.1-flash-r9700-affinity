# deepseek-v4.1-flash-r9700-affinity

> [!IMPORTANT]
> **Project Milestone Reached (`v6.18.0` Holistic Radiance Cross-Port, `9.2×–9.7×` Startup, Arrival-Fused Router & `70.02 tok/s` Peak):** Starting in `v6.10.0`, the engine hit the physical full-duplex ceiling of dual **PCIe 3.0 x16** slots (**28.7 GT/s**). **`v6.18.0`** (`582a0a9`, `96/96` CPUs at **`performance`** governor, `0` `hipError`) ports verified wins from **Ling32 Radiance `v3.0–v3.5`** and **NemoChonk Radiance `v1.0–v2.4`**: chunked `<=16`-core `Barrier` `HostExpertPool` & `aff-engram` startup (**cold boot `80.38 → 56.45 s` `-29.8%` on `1214-q2`, `111.18 → 61.12 s` `-45.0%` on `mxfp4mix`**, `pop 2.74–3.09 s`), Docker `--security-opt seccomp=unconfined` NUMA `mbind` fix, single-launch arrival-fused `router_bf16_fused_topk_kernel` (`live in [2..16]` default, `lds=4 B`, `0` spills), `AFF_OVERLAP_SHEXP=0`, atomic `aff-pcache` `index.bin.bak` durability, `--gpu-headroom-mib 192` (**`+62` experts `q2` `3,725→3,787`, `+57` `mix` `3,500→3,557`**), and OpenAI `thinking_token_budget` / `dry_multiplier` / DRY prompt+tool protection / unclosed-think JSON recovery. Pure-default `--kl-eval` holds **`100.00%` top-1 agreement (`1.963595` `q2`, `2.23e-11` KL; `1.966580` `mix`, `0.0` KL)** vs `v6.17.0`. New records: **`1214-q2 CKPT=1` `70.02` `l16k tg2` (`+14.1%`), `68.05` `l4k tg2` (`+23.3%`), `65.30` `l64k tg2`, `50.23` `ce tg2`, `448,531` `l64k pp2` (`+19.4%`), `220,136` `l16k pp2` (`+33.7%`), `2,939` `l64k pp1`**; **`1214-mxfp4mix CKPT=1` `562,662` `l64k pp2` (`+39.5%`), `44.21` `l16k tg2` (`+11.2%`), `41.43` `l4k tg2` (`+9.5%`), `20.13` `4p`**.
>
> - **Host CPU Governor Restored (`performance`):** Re-enabled `performance` on all `96/96` CPUs (`powerprofilesctl = performance`, `2500–2800 MHz`). `mxfp4mix CKPT=1` `pp2` jumped `+15–36%` and `1214-v2 CKPT=1` hit `63.27 / 66.97` `l16k/l64k tg2`, while `4p` stayed `43.52–44.51 s` (remaining gap vs Dec 16 `39.34 s` reflects Ubuntu 26.04.1 / Linux `7.0.0-48-generic`).
>
> - **Hardware-bound development** will resume as soon as the server has **PCIe 4.0 x16** or **PCIe 5.0 x16** slots available.
> - **Hardware donations welcome:** Please get in touch via GitHub (`@drwolfen` / open an issue) if you have a machine to donate. **No PCs** — only **workstations or servers** with enough PCIe lanes (for dual PCIe 4.0/5.0 x16 GPUs) and support for **at least 512 GB system RAM (minimum 8 DIMM slots)**.
> - **New model releases:** Development continues as newer **DeepSeek Flash** models become publicly available.

A production setup for serving **DeepSeek-V4.1-Flash** (`Blackfrost-1214-DERISKED`, `1214-UNCENSORED`, and `1017-MoonMath` builds) on **dual AMD Radeon AI PRO R9700 GPUs** (`gfx1201`, RDNA 4, Wave32, TP=2), built on a **19-crate Rust host engine** paired with custom RDNA 4 HIP kernels (`aff_gpu_capi` C ABI) derived from a tuned fork of [affinity](https://codeberg.org/StillDeadcode/affinity) and locally quantized `.aff` model containers (`2.875-bpw` `q2p875q4` speed-first or selective `4.25-bpw` `AFF_MXFP4` `mxfp4mix`).

This repository captures the full stack: 19-crate Rust host engine & CLI suite, RDNA 4 HIP kernels behind a clean C ABI, `Dockerfile` (`ROCm 10.1.0-full` + Rust `1.99.0`), systemd/Docker deployment manifests, quantization recipes, unit/kernel regressions, and paired benchmarks measured on dual R9700 hardware.

> **Hardware scope:** Every benchmark and profile below was measured on a two-card **Radeon AI PRO R9700** (`2 × 32 GiB`, TP=2) system. Upstream supports single-card execution, which was not benchmarked here.

---

### Model Weights & Artifacts

> [!IMPORTANT]
> **`v6.18.0` Radiance Cross-Port (`ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.18.0`):** `9.2×–9.7×` faster `HostExpertPool` populate (`boot 56.45 s` `q2`, `61.12 s` `mix`), arrival-fused `router_bf16_fused_topk_kernel` (`live in [2..16]` bit-exact), `AFF_OVERLAP_SHEXP=0`, atomic `index.bin.bak` durability, `--gpu-headroom-mib 192` (`3,787` `q2` / `3,557` `mix` experts), OpenAI `thinking_token_budget` + `dry_multiplier` + DRY prompt/tool protection + unclosed-think JSON recovery. Holds **`100.00%` top-1 agreement** (`1.963595` `q2`, `1.966580` `mix`) vs `v6.17.0`; **`1214-q2 CKPT=1` reaches `70.02` `l16k tg2`, `68.05` `l4k tg2`, `448.5k` `l64k pp2`**; **`1214-mix CKPT=1` reaches `562.7k` `l64k pp2`**.

- **`Blackfrost-1214-DERISKED` (`model-bf-1214.aff`, Promoted `v6.15.0` Default — `22/24` `high`-thinking, `1.9678` PPL — `.aff` + `.dspark.aff` + `.engram` + standalone `vision.safetensors`):** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff) (base FP8 from [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8): `53/53` `SHA256SUMS`, `26` `wo_b` DWM edits in `L14–39`, `0` routed-expert diffs vs `1214-v2`, `MODEL_PROFILE=1214-bf-q2`)
- **`1214-UNCENSORED` (`1214-v2`, Lowest PPL `1.9636` — `.aff` + `mxfp4mix` + `.dspark.aff` + `.engram` + standalone `vision.safetensors`):** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff)
- **`1017-MoonMath` (`q2p875q4` + `mxfp4mix` + `.dspark.aff` + `.engram`):** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff)
- **`1017-UNCENSORED` (`q2p875q4` + `.dspark.aff` + `.engram`):** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-UNCENSORED-affinity-2.875bpw](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-UNCENSORED-affinity-2.875bpw)
- **Legacy `0925-UNCENSORED` (`q2p875q4` + `.dspark.aff` + `.engram`):** [huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-UNCENSORED-affinity-2.875bpw](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-UNCENSORED-affinity-2.875bpw)
- **External Radiance `v2.11.0` Reference Container (`265.38 GiB` `.rad`):** [`bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance`](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance) *(for `StillDeadcode/radiance v2.11.0`, not `.aff` — see [Head-to-Head vs Radiance `v2.11.0`](#head-to-head-affinity-v6170--v6160--v6150-vs-radiance-v2110-high-thinking))*.

#### Anatomy of a Complete Model Bundle

Every served checkpoint consists of up to four coordinated file groups that must come from the same base revision:

| Component | Filename Pattern & Size | Role |
|---|---|---|
| **Main MoE container** | `model-*.aff` (`191.32 GiB` `q2p875q4` or `213.72 GiB` `mxfp4mix`; shipped as `.part-*` + `SHA256SUMS.parts` / `SHA256SUM.full`) | Holds `15,360` quantized routed experts plus `925` dense, attention, and router tensors. |
| **DSpark draft head** | `model-*.dspark.aff` (`~5.22 GiB`) | Checkpoint-matched speculative draft head for multi-token verification (`--dspark on`). |
| **Engram index & tables** | `model-*.engram` (`518 KiB`) + `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` (`188.83 GiB`) + `tokenizer.json` | The `.engram` file is only the prime/hash lookup index pointing into that checkpoint's own `188.83 GiB` MXFP8 n-gram shards. |
| **Vision weights** *(optional)* | `vision.safetensors` (`925.6 MiB` standalone in both `1214` `-aff` repos, `v6.11.0+`) *or* `model-00001` + `model-00002` (`1017`/`0925`) | Enables the 32-layer GPU/CPU ViT encoder without downloading `221.2 GiB` of `1214` shards `00001..00034`. Omit if serving text only. |

#### Quantization Formats: `q2p875q4` vs `mxfp4mix` (Pros & Cons)

| Format | Bitrate / Disk / Host Pool | Resident Experts (`2×32 GiB`) | Pros | Cons |
|---|---|---|---|---|
| **`q2p875q4`** (`1214-bf-q2`, `1214-q2`, `1017-q2`) | `2.875 bpw` · `191.32 GiB` · `--host-pool-mib 200000` (`~160 GiB` floor with `AFF_POOL_FULL=0`) | `~3,690–3,725` | Fastest warm decode (`59.65–67.28 tok/s` `l16k`/`l64k`, `23.52–23.68` `4p`), lowest RAM and disk footprint, works across all engine versions. With native `512×512` calibration, hits `1.9636` PPL (`1214-v2`) and `22/24` `high`-thinking (`bf-q2`). | Slightly higher quantization noise on sensitive MoE layers compared to selective `4.25-bpw` MXFP4. |
| **`mxfp4mix`** (`1214-mxfp4mix`, `1017-mxfp4mix`) | Selective `4.25 bpw` `AFF_MXFP4` (`L24–30,32` full MXFP4 + `L15,20,23,31,33,37,39` down MXFP4) · `213.72 GiB` · `--host-pool-mib 240000` | `~3,466` (`1214-v2`) / `~3,372` (`1017`) | Highest cold `l64k pp1` (`2,934.9 tok/s` in `v6.17.0`) and warm `l64k pp2` (`403.5k` `CKPT=1`), strong tail precision (`1.9666` PPL on `1214-v2`, `21/24` `high`-thinking, lower `p95_top64_kl` on `1017`). | `~30–35%` slower warm decode (`37.85–42.45 tok/s` `tg2`, `19.67–20.00` `4p`), `+40 GiB` pool RAM, `+22.4 GiB` disk, requires `v6.6.0+`. |

#### Available Model Checkpoints: Differences, Pros & Cons

| Checkpoint (`MODEL_PROFILE`) | Format(s) & Key Difference | Measured Quality & `v6.17.0` Speed | Pros | Cons |
|---|---|---|---|---|
| **`Blackfrost-1214-DERISKED`** (`1214-bf-q2`, **Default**) | `191.32 GiB` `q2p875q4`. Uses `26` `wo_b` DWM dense edits in `L14–39` from Blackfrost FP8 (`53/53` `SHA256SUMS`) paired with `1214-v2`'s routed experts (`--experts-from`, `0` routed diffs). | `22/24 (91.7%)` `high`-thinking (`0` refusals, `800.76 s`), `1.9678` PPL; `67.28` `l16k` / `60.80` `l4k` / `59.65` `l64k` / `2,920.3` `pp1` / `23.52` `4p` | Top task accuracy, `0` refusals, `-26.5%` fewer reasoning tokens & `-24.3%` faster task wall time vs `1214-v2`, fastest `l16k`/`l4k` decode, bundled `925.6 MiB` `vision.safetensors`. | Slightly higher raw text PPL than `1214-v2 q2` (`1.9678` vs `1.9636`); `q2p875q4` only (no `mxfp4mix` build). |
| **`1214-UNCENSORED` (`1214-v2`)** (`1214-q2` / `1214-mxfp4mix`) | `191.32 GiB` `q2p875q4` or `213.72 GiB` `mxfp4mix`, native `512×512` GPU calibration. | `1.9636` PPL (`q2`, lowest) / `1.9666` (`mix`); `21/24 (87.5%)` `high` (`0` refusals, `1,058.4 s` `q2` / `1,362.7 s` `mix`); `q2 C1`: `64.04` `l64k` / `47.91` `ce` / `23.56` `4p`; `mix C0`: `2,934.9` `pp1` | Lowest `--kl-eval` PPL overall, offers both `q2` and `mxfp4mix`, highest `CKPT=1` `l64k`/`ce` decode (`q2`) and cold `l64k pp1` (`mix`), bundled `vision.safetensors`. | `21/24` vs `22/24` (missed `code_6_c_ub_trace`); more verbose reasoning traces (`41,344` vs `30,392` tokens). |
| **`1017-MoonMath`** (`1017-q2` / `1017-mxfp4mix`) | Legacy Oct-17 revision (`191.32` or `213.72 GiB`), 2-shard ViT (`00001` + `00002`). | `1.9693` PPL (`mix`); `v6.14.0` ref `52.58` `l64k` (`q2`) | Compatible with older engines (`v5.0–v6.10`) and 2-shard ViT; both `q2` and `mxfp4mix` builds available. | Retired/superseded by `1214`; higher PPL, older base training, no standalone `vision.safetensors`. |
| **`1017-UNCENSORED`** (`model-uc-1017.aff`) | Legacy `dealignai` Oct-17 `q2p875q4` (`191.32 GiB`). | Historical `v4.x–v6.5` baseline | Drop-in historical baseline for legacy `v4.x–v6.5` comparisons. | Superseded by `1017-MoonMath` and `1214`; `q2p875q4` only, no standalone `vision.safetensors`. |
| **`0925-UNCENSORED`** (`model-uc.aff`) | Initial Sept-25 `q2p875q4` (`191.32 GiB`). | Historical `v1–v4` baseline | Reproduces the original release-era baseline. | Oldest revision; superseded by `1214`, `q2p875q4` only, no standalone `vision.safetensors`. |
| **`1214-Uncensored-Radiance`** (`.rad`, external) | `265.38 GiB` `IQ2_XXS`/`IQ3_XXS` for **`StillDeadcode/radiance v2.11.0+` only** (not `.aff`). | `20/24 (83.3%)` `high` (`3` budget-exhausted, `1,449.8 s`); `1,212.3` `pp1` / `13.8k` `pp2` / `43.75` `tg2` | Single self-contained file with embedded `bf16` ViT; faster decode rate during uninterrupted 8K–12K monologues (`47.10` vs `40.37–40.97 tok/s`). | Incompatible with Affinity, `+74 GiB` larger on disk, lower `high` accuracy (`3` `rtok=12,288` failures), `2.4×` slower cold `l64k pp1` and `27–29×` slower warm `l64k pp2`. |

#### Why `Blackfrost-1214-DERISKED` (`1214-bf-q2`) Is the Default

`deploy/run.sh` defaults to `MODEL_PROFILE=1214-bf-q2` (`model-bf-1214.aff`) because it delivers the best overall accuracy, latency, and footprint trade-off on dual R9700 hardware:

- **Highest verified reasoning accuracy (`22/24 = 91.67%`):** Beats `1214-v2 q2` (`21/24`), `1214-v2 mxfp4mix` (`21/24`), and Radiance `v2.11.0` (`20/24`) on the deterministic `high`-thinking suite with **`0` refusals**.
- **More concise, faster end-to-end answers:** Uses **`-26.5%` fewer completion tokens** (`30,392` vs `41,344`) and finishes the 24-task suite **`-24.3%` faster** (`800.76 s` vs `1,058.42 s`) than `1214-v2 q2`, and `-44.8%` faster than Radiance `v2.11.0` (`1,449.76 s`).
- **Top interactive `v6.17.0` speed inside the smaller footprint:** Reaches **`67.28` `l16k tg2`**, **`60.80` `l4k tg2`**, **`2,920.3` `l64k pp1`**, and **`24.32 ms/vt`** while fitting in the standard `191.32 GiB` / `--host-pool-mib 200000` budget (`3,725` resident experts).
- **Drop-in vision & verified parity:** Ships with standalone **`vision.safetensors` (`925.6 MiB`)** and holds **`100.00%` top-1 agreement** vs `v6.16.0` on `--kl-eval` (`1.9678` PPL, `mean_top64_kl = 9.66e-09`, `0` `hipError`).
- **When to choose another profile:** Pick **`1214-q2`** if you want the lowest raw text PPL (`1.9636`) or slightly higher `CKPT=1` `l64k`/`ce` decode (`64.04` / `47.91`); pick **`1214-mxfp4mix`** if you have `>= 240 GiB` pool RAM and prioritize selective `4.25-bpw` MXFP4 MoE precision or peak cold `l64k pp1` (`2,934.9`); pick **`1017-MoonMath`** only when running legacy engine releases older than `v6.11.0`.

### Engine Version to Model File Compatibility

| Engine Version / Image | Supported Checkpoints & `.aff` Formats | Required Base FP8 Files (`--tokenizer` / `--engram-tables`) | DeepSeek ViT Vision Files | Key Behavioral Notes |
|---|---|---|---|---|
| **[`v6.18.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.18.0)** *(Latest, recommended)* | Same checkpoints (`Blackfrost-1214`, `1214-v2`, `1017`, `0925`) | Matching checkpoint `tokenizer.json`, `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` | Same GPU ViT + SHA-256 LRU cache (`0.0–4.4 ms` hits) + `willneed` `<=2`-shard guard (`1214` `34`-shard or `vision.safetensors`) | **Radiance `v3.0–v3.5` / `v2.4.0` cross-port (`performance` gov):** `pop 2.74–3.09 s` (`9.2–9.7×`), arrival-fused router (`live 2..16`), `SHEXP=0`, `.bak` pcache, `h=192` (`3,787` `q2` / `3,557` `mix`); **`q2 C1` `70.02` `l16k` / `68.05` `l4k` / `448.5k` `l64k pp2`**; **`mix C1` `562.7k` `l64k pp2`**; **`100.00%` top-1** vs `v6.17.0` |
| **[`v6.17.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.17.0)** | **[`Blackfrost-1214` (Default, `1.9678` PPL)](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)**, **[`1214-UNCENSORED` (`v2`, `1.9636` PPL / `mxfp4mix` `1.9666` PPL)](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff)**, **[`1017-MoonMath`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff)**, **[`1017-UNCENSORED`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-UNCENSORED-affinity-2.875bpw)**, **[`0925`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-UNCENSORED-affinity-2.875bpw)** | Matching checkpoint `tokenizer.json`, `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` | Same GPU ViT + SHA-256 LRU cache (`0.0–4.4 ms` hits) + `willneed` `<=2`-shard guard (`1214` `34`-shard or `vision.safetensors`) | **Loom/Gufo/Lemonade/`ds4` pass (`performance` gov):** `l64k pp1` **`2,905–2,935` (`+7.5%..+10.2%`)**, `4p` up **5/5** arms; `bf-q2 CKPT=0` **`67.28` `l16k` / `46.40` `ce` / `24.32 ms/vt`**; `mix CKPT=1` **`20.00` `4p`**; `99.95% / 100.00% / 100.00%` top-1 agree vs `v6.16.0` |
| **[`v6.16.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.16.0)** | Same checkpoints (`Blackfrost-1214`, `1214-v2`, `1017`, `0925`) | Matching checkpoint `tokenizer.json`, `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` | Same GPU ViT + SHA-256 LRU cache (`0.0–4.4 ms` hits) + `willneed` `<=2`-shard guard (`1214` `34`-shard or `vision.safetensors`) | **Post-P2 `ev_moe_done` + Pinned `RollBuf` + Coalesced WHT6 + `FAST_SUM=0` parity (`performance` gov):** `1214-v2 CKPT=1` **`66.97` `l64k` / `63.27` `l16k` / `53.12` `l4k` / `524.9k` `l64k pp2`**, `bf-q2 CKPT=0` **`63.63` `l4k` / `34.59 s` `suite_c`**, `mix CKPT=1` **`44.39` `l16k` / `42.57` `l64k`**; `99.95% / 100.00% / 100.00%` top-1 agree vs `v6.15.0` |
| **[`v6.15.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.15.0)** | Same checkpoints (`Blackfrost-1214` promoted default, `1214-v2`, `1017`, `0925`) | Matching checkpoint `tokenizer.json`, `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` | Same GPU ViT + SHA-256 LRU cache (`0.0–4.4 ms` hits) + `willneed` `<=2`-shard guard (`1214` `34`-shard or `vision.safetensors`) | **Radiance `CG=8` TP WHT6 + MXFP4 V2 + Lock-free emit + `Blackfrost` default:** `1214-v2` `63.98` `l64k tg2` (`CKPT=1`) / `70.21` peak `l16k`, `Blackfrost bf-q2` `2,746.6` `l64k pp1` / `64.56` `l4k` / `65.36` `l16k` / **`22/24` `high`** (`0` ref, `800.8 s`); `1214-v2 mxfp4mix` `1.9666` PPL |
| **[`v6.14.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.14.0)** | Same checkpoints (`Blackfrost-1214` text/ViT, `1214-v2` `1.9636` PPL, `1214-v1`/`mxfp4mix`, `1017`, `0925`) | Same | Same GPU ViT + scoped GPU-0 `b_q` reclaim + `willneed` `<=2`-shard guard | Rolls back Opts 4a/4b/3, coalesces Opt 2 (`uint4` LDS + zero-alloc Engram), promotes `vram_loan` turbo + `1.6/3.0` (`61.91` `l64k tg2`, `59.08` `l4k tg2`, `52.58` `1017 l64k`) |
| **[`v6.13.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.13.0)** | Same checkpoints (`1214-v2`, `1214-v1`, `1017`, `0925`) | Same | **Pure `gfx1201` GPU ViT (`0` permanent VRAM, `5.51×` faster uncached `560×518`)** + standalone **`vision.safetensors`** + SHA-256 LRU cache (`4.4 ms` hits) | Basalt Opts 1–4 default-ON (`AFF_VIT_GPU=1`, mapped DSpark + row-0 Engram overlap, Top-K V3, fused shexp `GU+SwiGLU` + LDS `hc_expand`) |
| **[`v6.12.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.12.0)** | Same checkpoints as `v6.13.0` (`1214-v2`, `1214-v1`, `1017`, `0925`) | Same | Same 3 paths (standalone **`vision.safetensors`** recommended, `0.7 ms` load) + **SHA-256 LRU ViT cache (`0.0 ms` hits)** | Adds vision prefix cache past images, `AFF_LITERAL_USER_TOKENS=1` control-token guard, & `--placement-hysteresis 2.2 --placement-min-gain 4.5` (`97% -> 59–62%` churn) |
| **[`v6.11.1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.1)** | Same checkpoints as `v6.12.0` (`1214` + `1017` + `0925`) | Same | Same 3 paths (no SHA-256 ViT embedding cache) | Multi-image `role == "tool"` vision, `pos0 > 0` alignment, & `--repeat-penalty` removed from defaults |
| **[`v6.11.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.0)** | Same as `v6.11.1` (`1214` + `1017` + `0925`; `q2p875q4` & `mxfp4mix`) | Same as `v6.11.1` | Same 3 paths as `v6.11.1` *(3-tier `ViT::load()` introduced in `v6.11.0`)* | Single-image `role == "user"` ViT only at `pos0 = 0`; upgrade to `v6.11.1` for tool vision & clean numeric output |
| **[`v6.6.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.6.0)** – **[`v6.10.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.10.0)** | `1017-MoonMath` (`q2p875q4` + `mxfp4mix/`), `1017-UNCENSORED`, `0925`; text-only `1214` `.aff` possible without `1214` ViT | Matching checkpoint's `tokenizer.json`, `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` | **`1017`/`0925` `00001` + `00002` only** (`1214` `34`-shard index and standalone `vision.safetensors` **not supported**) | First release series supporting selective `4.25 bpw` **`mxfp4mix`** (`--host-pool-mib 240000`) |
| **[`v5.0.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.3.0)** – **[`v6.5.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.5.0)** | `2.875 bpw` **`q2p875q4` ONLY** (`1017-MoonMath` root, `1017-UNCENSORED`, `0925`) | Matching checkpoint's `tokenizer.json`, `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` | `1017`/`0925` `00001` + `00002` only *(optional)* | **Cannot load `mxfp4mix` (`v6.6.0+`) or `1214` ViT (`v6.11.0+`)** |
| **`v1.0.0` – `v4.5.0`** *(legacy)* | `2.875 bpw` **`q2p875q4` ONLY** (`0925`, `1017-UNCENSORED`) | Matching checkpoint's `tokenizer.json`, `model-00047`, `model-00048` | Legacy `00001` + `00002` | Superseded by Rust engine (`v6.0.0+`) |

#### Checkpoint-to-File Reference & Pairing Rule

| Checkpoint | Quantized HF Repo (`.aff`, `.dspark.aff`, `.engram`) | Reassembled `-m` Container(s) | Base FP8 Source (`tokenizer.json`, `00047`, `00048`) | Vision Source (`--engram-tables` dir, optional) |
|---|---|---|---|---|
| **`Blackfrost-1214-DERISKED`** | [`Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff) | `model-bf-1214.aff` (`191.32 GiB`, `q2p875q4`, `--experts-from` authentic dense) | [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) | **`vision.safetensors`** (`925.6 MiB`, in HF `-aff` repo) *or* `00001..00034` + `index.json` |
| **`1214-UNCENSORED`** | [`Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff) | `model-uc-1214.aff` (`191.32 GiB`, `q2p875q4`) · `mxfp4mix` (`213.72 GiB`) | [`OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored`](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored) | **`vision.safetensors`** (`925.6 MiB`, in HF `-aff` repo) *or* `00001..00034` + `index.json` |
| **`1214-Uncensored-Radiance`** *(Separate engine)* | [`bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance`](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance) | `deepseek-v4.1-flash-1214-uncensored.rad` (`265.38 GiB`, `IQ2_XXS`/`IQ3_XXS`) | Self-contained (`rad-convert`, for **`StillDeadcode/radiance v2.11.0+` only**) | Embedded `bf16` ViT (`925.58 MiB`) |
| **`1017-MoonMath`** | [`Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff) | `model-moonmath-1017.aff` (`191.32 GiB`, `q2p875q4`) · `mxfp4mix` (`213.72 GiB`, `v6.6.0+`) | [`MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored`](https://huggingface.co/MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored) | `model-00001` + `model-00002-of-00048.safetensors` |
| **`1017-UNCENSORED`** | [`Muoniolalusta/DeepSeek-V4.1-Flash-1017-UNCENSORED-affinity-2.875bpw`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-UNCENSORED-affinity-2.875bpw) | `model-uc-1017.aff` (`191.32 GiB`, `q2p875q4`) | `dealignai/DeepSeek-V4.1-Flash-1017` FP8 checkpoint | `model-00001` + `model-00002-of-00048.safetensors` |
| **`0925-UNCENSORED`** | [`Muoniolalusta/DeepSeek-V4.1-Flash-UNCENSORED-affinity-2.875bpw`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-UNCENSORED-affinity-2.875bpw) | `model-uc.aff` (`191.32 GiB`, `q2p875q4`) | [`dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8`](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8) | `model-00001` + `model-00002-of-00048.safetensors` |

> [!WARNING]
> **Checkpoint Pairing Rule:** Never mix `.aff`, `.dspark.aff`, `.engram`, `model-00047`/`model-00048` Engram tables, or ViT shards across different model revisions (`1214` vs `1017-MoonMath` vs `1017-UNCENSORED` vs `0925`). For example, `model-uc-1214.engram` happens to share its `518,148 B` header hash table with `model-moonmath-1017.engram`, **but the actual `188.8 GiB` MXFP8 lookup values live in each checkpoint's own `00047`/`00048` shards**. Always give each model profile its own `--prefix-cache-dir` and `--placement-save`.

**Documentation & Release Links:** [**`CHANGELOG.md`**](CHANGELOG.md) | **Releases:** [**`v6.17.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.17.0) (Latest) · [**`v6.16.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.16.0) · [**`v6.15.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.15.0) · [**`v6.14.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.14.0) · [**`v6.13.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.13.0) · [**`v6.12.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.12.0) · [**`v6.11.1`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.1) · [**`v6.11.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.0) · [**`v6.10.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.10.0) · [**`v6.9.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.9.0) · [**`v6.8.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.8.0) · [**`v6.7.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.7.0) · [**`v6.6.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.6.0) · [**`v6.5.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.5.0) · [**`v6.4.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.4.0) · [**`v6.3.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.3.0) · [**`v6.2.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.2.0) · [**`v6.1.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.1.0) · [**`v6.0.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.0.0) · [**`v5.13.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.13.0) · [**`v5.12.1`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.1) · [**`v5.12.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.12.0) · [**`v5.11.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.11.0) · [**`v5.10.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.10.0) · [**`v5.9.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.9.0) · [**`v5.8.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.8.0) · [**`v5.7.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.7.0) · [**`v5.6.2`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.2) · [**`v5.6.1`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.1) · [**`v5.6.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.6.0) · [**`v5.5.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.5.0) · [**`v5.4.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.4.0) · [**`v5.3.0`**](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v5.3.0) | **Benchmark Reports:** [**`v6.17.0` Loom/Gufo/Lemonade/`ds4` Opt**](docs/v6.17.0-loom-gufo-ds4-optimizations.md) · [**`v6.16.0` Regression Recovery & Holistic Audit**](docs/v6.16.0-regression-recovery-and-holistic-opt.md) · [**`v6.15.0` Holistic Opt & Radiance Comparison**](docs/v6.15.0-holistic-and-radiance-comparison.md) · [**`v6.14.0` Decode Recovery & Cache Opt**](docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md) · [**`v6.13.0` Basalt Opts 1–4**](docs/v6.13.0-basalt-optimizations-benchmark.md) · [**`v6.12.0` ViT/Prefix Cache & `1214-v2` vs `1017`**](docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md) · [**`v6.11.0` DeepSeek-1214 & ViT**](docs/v6.11.0-deepseek-1214-vision-benchmark.md) · [**`v6.10.0 Dual-PCIe3 SDMA & gfx1201`**](docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md) · [**`v6.9.0 ROCm CLR Bypass`**](docs/v6.9.0-rocm-bypass-r9700-benchmark.md) · [**`v6.8.0 Holistic Speedup`**](docs/v6.8.0-holistic-speedup-benchmark.md) · [**`v6.7.0 MXFP4 Speedup`**](docs/v6.7.0-mxfp4-speedup-benchmark.md) · [**`v6.6.0 Selective MXFP4`**](docs/v6.6.0-mxfp4-selective-benchmark.md) · [**`v6.5.0 Dual-gfx1201, THP Engram & DSpark`**](docs/v6.5.0-design-engram-dspark-benchmark.md) · [**`v6.4.0 Radiance 2.4.1 & Dual-gfx1201`**](docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md) · [**`v6.3.0 PCIe Prefill & N1 Engram`**](docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md) · [**`v6.2.0 Holistic & Engram N1`**](docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md) · [**`v6.1.0 gfx1201 Cache & Rust Opt`**](docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md) · [**`v6.0.0 Rust Engine Rewrite`**](docs/v6.0.0-rust-engine-rewrite-benchmark.md) · [**`v5.13.0 Prefill & Elastic VRAM`**](docs/v5.13.0-prefill-elastic-vram-benchmark.md) · [**`v5.12.0/v5.12.1 Decode/Prefill/Radiance2.3`**](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md) · [**`v5.11.0 gfx1201 Slab/Cache/AVX`**](docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md) · [**`v5.10.0 KV/Radiance2.2/DSpark`**](docs/v5.10.0-kv-radiance22-dspark-benchmark.md) · [**`v5.9.0 gfx1201 Transfer/VRAM & code_edit`**](docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md) · [**`v5.8.0 gfx1201 Rust/ASM/Cache`**](docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md) · [**`v5.7.0 Wave 2 DSpark, FP8 & PCIe`**](docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md) · [**`v5.6.2 DSpark Bugfix & Quick Wins`**](docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md) · [**`v5.6.1 SuffixGate 4-Arm`**](docs/v5.6.1-suffix-gate-benchmark.md) · [**`v5.6.0 FP8 E4M3 Optimization`**](docs/v5.6.0-fp8-e4m3-benchmark.md) · [**`v5.5.0 Radiance Ports`**](docs/v5.5.0-radiance-port-benchmark.md) · [**`v5.4.0 Optimization & Engine Assessment`**](docs/v5.4.0-optimization-and-engine-assessment.md) · [**`v5.3.0 HIP Optimization`**](docs/v5.3.0-hip-kernel-optimization-benchmark.md) · [**`v5.2.0 Optimization`**](docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md) · [**`v5.1.0 & MoonMath-1017`**](docs/benchmarks/2026-11-16-v5.1-and-moonmath-1017-bakeoff.md) · [**`v5.0.0 & Radiance v2.1`**](docs/benchmarks/2026-11-15-v5.0-and-radiance-v2.1-bakeoff.md)

---

## Table of Contents

1. [Engine Version to Model File Compatibility](#engine-version-to-model-file-compatibility)
2. [Measured Performance Progression (`v4.2` → `v6.17.0`)](#measured-performance-progression-v42--v6170)
   - [Head-to-Head: Affinity `v6.17.0` / `v6.16.0` / `v6.15.0` vs Radiance `v2.11.0` (`high` Thinking)](#head-to-head-affinity-v6170--v6160--v6150-vs-radiance-v2110-high-thinking)
3. [Step-by-Step Quickstart: Download & Run via Docker](#step-by-step-quickstart-download--run-via-docker)
4. [Recommended Agent & Harness Configuration (Orchestrator + Tiered Subagents)](#recommended-agent--harness-configuration-orchestrator--tiered-subagents)
5. [Release Highlights (`v4.3` → `v6.17.0`)](#release-highlights-v43--v6170)
6. [Architecture, Memory Topology & Hardware Platform](#architecture-memory-topology--hardware-platform)
7. [What's New in `v6.17.0` → `v5.9.0`](#whats-new-in-v6170-loom-gufo-v0440-lemonade--antirezds4-optimizations)
   - [`v6.17.0`: Loom, Gufo `v0.44.0`, Lemonade & `antirez/ds4` Optimizations](#whats-new-in-v6170-loom-gufo-v0440-lemonade--antirezds4-optimizations)
   - [`v6.16.0`: Regression Recovery, Post-P2 `ev_moe_done`, Pinned `RollBuf` & `FAST_SUM=0` Parity](#whats-new-in-v6160-regression-recovery-post-p2-ev_moe_done-pinned-rollbuf--fast_sum0-parity)
   - [`v6.15.0`: Radiance `CG=8` WHT6 Allreduce, `MXFP4_V2`, `Blackfrost-1214` Default & Radiance `v2.11.0` Comparison](#whats-new-in-v6150-radiance-cg8-wht6-allreduce-mxfp4_v2-blackfrost-1214-default--radiance-v2110-comparison)
   - [`v6.14.0`: Decode Recovery, `vram_loan` Turbo, Coalesced Opt 2 & Dual-Mode Restoration](#whats-new-in-v6140-decode-recovery-vram_loan-turbo-coalesced-opt-2--dual-mode-restoration)
   - [`v6.13.0`: Basalt Optimizations 1–4 (Zero-VRAM GPU ViT, Mapped DSpark + Row-0 Engram, Top-K V3 & Fused Shexp)](#whats-new-in-v6130-basalt-optimizations-14-zero-vram-gpu-vit-mapped-dspark--row-0-engram-top-k-v3--fused-shexp)
   - [`v6.12.0`: SHA-256 ViT Cache, Vision Prefix Cache, Literal Control Guard & Native `1214-v2`](#whats-new-in-v6120-sha-256-vit-cache-vision-prefix-cache-literal-control-guard--native-1214-v2)
   - [`v6.11.0` & `v6.11.1`: `DeepSeek-V4.1-Flash-1214`, 34-Shard Index-Aware ViT & Tool-Vision Hotfix](#whats-new-in-v6110--v6111-deepseek-v41-flash-1214-34-shard-index-aware-vit--tool-vision-hotfix)
   - [`v6.10.0`: Dual-PCIe3 SDMA Fast Startup, Decode-Only Fused GU+SwiGLU, MXFP4 PS V2 & `gfx1201` Track C](#whats-new-in-v6100-dual-pcie3-sdma-fast-startup-decode-only-fused-guswiglu-mxfp4-ps-v2--gfx1201-track-c)
   - [`v6.9.0`: ROCm CLR Bypass, Direct Signal Drain, DSpark HIP Graph V2 & Staged LM-Head WMMA](#whats-new-in-v690-rocm-clr-bypass-direct-signal-drain-dspark-hip-graph-v2--staged-lm-head-wmma)
   - [`v6.8.0`: Holistic Prefill/Decode Speedup, Slot-Major MoE & DSpark Cost Recovery V2](#whats-new-in-v680-holistic-prefilldecode-speedup-slot-major-moe--dspark-cost-recovery-v2)
   - [`v6.7.0`: Selective MXFP4 Speedup, Preshuffled WMMA & Native `b32` Engram](#whats-new-in-v670-selective-mxfp4-speedup-preshuffled-wmma--native-b32-engram)
   - [`v6.6.0`: Native Selective `AFF_MXFP4`](#whats-new-in-v660-native-selective-aff_mxfp4)
   - [`v6.5.0`: Dual-`gfx1201` Architectural Fixes, NUMA-1 `2 MiB` THP Engram & DSpark/Prefill Recovery](#whats-new-in-v650-dual-gfx1201-architectural-fixes-numa-1-2-mib-thp-engram--dsparkprefill-recovery)
   - [`v6.4.0`: Radiance `2.4.1` Backports, Dual-`gfx1201` PCIe & Warm-Ckpt](#whats-new-in-v640-radiance-241-backports-dual-gfx1201-pcie--warm-ckpt)
   - [`v6.3.0`: PCIe Prefill `D.b_y` Staging, `L20` Split, Wide DSpark & NUMA-1 Engram](#whats-new-in-v630-pcie-prefill-db_y-staging-l20-split-wide-dspark--numa-1-engram)
   - [`v6.2.0`: Holistic Engine, Engram NUMA-1 & `aff-proxy`](#whats-new-in-v620-holistic-engine-engram-numa-1--aff-proxy)
   - [`v6.1.0`: `gfx1201` Cache-Aware HIP Kernels & Rust Optimizations](#whats-new-in-v610-gfx1201-cache-aware-hip-kernels--rust-optimizations)
   - [`v6.0.0`: Rust Host Engine & CLI Rewrite](#whats-new-in-v600-rust-host-engine--cli-rewrite)
   - [`v5.13.0`: Prefill Chunk `8192`, Expanded `vram_loan` & Elastic VRAM](#whats-new-in-v5130-prefill-chunk-8192-expanded-vram_loan--elastic-vram)
   - [`v5.12.0`: Decode Recovery, Prefill Throughput, Radiance `v2.3.0` & VRAM Loan](#whats-new-in-v5120-decode-recovery-prefill-throughput-radiance-v230--vram-loan)
   - [`v5.11.0`: `gfx1201` Slab, Cache, ISA & Portable AVX](#whats-new-in-v5110-gfx1201-slab-cache-isa--portable-avx)
   - [`v5.10.0`: `/btw` KV Storage, Radiance `v2.2` & DSpark](#whats-new-in-v5100-btw-kv-storage-radiance-v22--dspark)
   - [`v5.9.0`: `gfx1201` Transfer/VRAM Reclamation & `code_edit` Recovery](#whats-new-in-v590-gfx1201-transfervram-reclamation--code_edit-recovery)
8. [What's New in `v5.8.0`: `gfx1201` Rust/HIP/AVX2 & VRAM Arena Optimization](#whats-new-in-v580-gfx1201-rusthipavx2--vram-arena-optimization)
9. [What's New in `v5.7.0`: Wave 2 DSpark, FP8 & PCIe Optimizations (`W2-1..W2-9`)](#whats-new-in-v570-wave-2-dspark-fp8--pcie-optimizations-w2-1w2-9)
10. [What's New in `v5.6.2`: DSpark Bug Fixes, Shared FP8 LM Head & Wave 10A Quick Wins](#whats-new-in-v562-dspark-bug-fixes-shared-fp8-lm-head--wave-10a-quick-wins)
11. [What's New in `v5.6.1`: Dynamic DSpark-Aware `SuffixGate`](#whats-new-in-v561-dynamic-dspark-aware-suffixgate)
12. [What's New in `v5.6.0`: Wave 9 FP8 E4M3 Native Conversions (`F1–F8`), NUMA `SYS_NICE` & Effort 75](#whats-new-in-v560-wave-9-fp8-e4m3-native-conversions-f1f8-numa-sys_nice--effort-75)
13. [What's New in `v5.5.0`: Radiance Wave 8 Ports (`R1–R7`)](#whats-new-in-v550-radiance-wave-8-ports-r1r7)
14. [What's New in `v5.4.0`: `gfx1201` Stabilization, Zero-D2H Pool & Agentic Fixes](#whats-new-in-v540-gfx1201-stabilization-zero-d2h-pool--agentic-fixes)
15. [What's New in `v5.3.0`: RDNA 4 (`gfx1201`) HIP Kernel Deep Dive](#whats-new-in-v530-rdna-4-gfx1201-hip-kernel-deep-dive)
16. [`v5.3.0` 3-Arm Paired Benchmark & ROCm 10.1 vs 10.2 Evaluation](#v530-3-arm-paired-benchmark--rocm-101-vs-102-evaluation)
17. [Wave 4 Bake-Off: `affinity` vs `StillDeadcode/radiance v2.1.0`](#wave-4-bake-off-affinity-vs-stilldeadcoderadiance-v210)
18. [Rework and Patches (`v1.0.0` → `v6.17.0`)](#rework-and-patches-v100--v6170)
19. [Production Safety Invariants & Environment Variable Reference](#production-safety-invariants--environment-variable-reference)
20. [Build, Test & Deploy Guide](#build-test--deploy-guide)
21. [Credits](#credits)

---

## Measured Performance Progression (`v4.2` → `v6.17.0`)

Starting in `v6.17.0`, the progression visualization is split into eight single-concern charts so modern `1214`/`Blackfrost` decode runs, legacy `1017` history, cold `pp1`, prefix-cached `pp2`, DSpark speculative decode, Radiance `v2.11.0` head-to-head comparisons, era-split `mxfp4mix` / `--kl-eval` metrics, and `v6.17.0` net speedup / agentic session wall-time impact are never conflated *(the legacy combined SVG remains preserved untouched at [`docs/assets/performance-progression.svg`](docs/assets/performance-progression.svg) for historical links)*.

> **Reading direction across charts:** Throughput curves and bars (**`tok/s`**) are **higher is better (`↑`)**. Time, storage, latency, and perplexity metrics (**wall seconds `s`**, **`GiB`**, **`TTFT`**, **`suite_c` `ms/b`**, and **`--kl-eval` PPL**) are **lower is better (`↓`)**.

### 1A. Modern Decode Throughput (`v6.11.0–v6.18.0` `1214` / `Blackfrost bf-q2` — Higher Is Better `↑`)

![Warm Decode Throughput — 1214 / Blackfrost Era (v6.11.0 to v6.18.0)](docs/assets/perf-decode-tg.svg)

> **Higher is better `↑`:** Left plots connected `1214 CKPT=1 q2` decode series (`l64k`, `l16k`, `l4k`, `p4k`) across `v6.11.0 → v6.18.0`. **`v6.18.0`** (`96/96` `performance` governor, `h=192`, `0` `hipError`) sets new `1214-v2 q2 CKPT=1` records: **`70.02` `l16k★` (`+14.1%`), `68.05` `l4k★` (`+23.3%`), `65.30` `l64k`, `50.23` `ce`, `27.83` `p4k`**; `1214-v2 mix CKPT=1` hits **`44.21` `l16k` (`+11.2%`), `41.43` `l4k` (`+9.5%`), `39.16` `ce`**.

### 1B. Legacy `1017` Decode History (`v4.2.0–v6.10.0` — Higher Is Better `↑`)

![Warm Decode History — Legacy 1017 Era (v4.2.0 to v6.10.0)](docs/assets/perf-decode-1017-history.svg)

> **Higher is better `↑`:** Preserves the 32-release `1017-MoonMath` `CKPT=0` baseline (`l64k`, `l4k`, `1017 mix l64k`, and bottom-panel `p4k`) separately from the `1214` / `Blackfrost` wave so historical regime jumps (`Legacy → bench_pp_tg.py`, `effort=60 → effort=75`, `1017 MXFP4`) stay legible without crowding modern releases.

### 2A. Cold Prefill Throughput (`pp1` Only, `v4.2.0–v6.18.0` — Higher Is Better `↑`)

![Cold Prefill Throughput — Uncached pp1 (v4.2.0 to v6.18.0)](docs/assets/perf-prefill-pp.svg)

> **Cold uncached `pp1` (`tok/s`, higher is better `↑`):** **`v6.18.0`** lifts intact **`l64k pp1`** further: **`2,948.6` (`mix C1`), `2,946.6` (`mix C0`), `2,939.3` (`q2 C1`), `2,933.5` (`q2 C0`) — `2.43×` faster than Radiance `v2.11.0` (`1,212.3`)**, with `q2 C1` `l16k=2,518.0`, `ce=1,613.4`, `l4k=1,269.1`.

### 2B. Cached Prefill Throughput (`CKPT=0` Stride-64 & `CKPT=1` Instant Restore — Higher Is Better `↑`)

![Cached Prefill Throughput — Stride-64 (CKPT=0) and Instant Restore (CKPT=1)](docs/assets/perf-prefill-cached.svg)

> **Cached `pp2` (`tok/s`, higher is better `↑`):** **`v6.18.0` `CKPT=1` instant-restore `pp2`** sets records across every profile: **`l64k` `562,662` (`mix`, `+39.5%`) / `448,531` (`q2`, `+19.4%`)**, **`l16k` `220,136` (`q2`, `+33.7%`) / `179,679` (`mix`, `+14.7%`)**, **`l4k` `58,359` (`q2`) / `51,997` (`mix`, `+31.6%`)**, **`ce` `44,898` (`q2`) / `44,787` (`mix`)**.

### 3A. DSpark Speculative Decode (`4-Prompt Suite`, `v5.2.0–v6.18.0` — Higher Is Better `↑`)

![DSpark Speculative Decode — 4-Prompt Suite (v5.2.0 to v6.18.0)](docs/assets/perf-dspark-spec.svg)

> **Higher is better `↑`:** **`v6.18.0`** achieves `1214-v2 q2 C0 23.64`, `q2 C1 23.46`, `mix C1 20.13` (`+0.7%`), and `mix C0 19.30` with `0` `hipError` and bit-exact `live in [2..16]` arrival-fused router+top-k (`AFF_ROUTER_FUSED_TOPK=1`) + `AFF_OVERLAP_SHEXP=0`.

### 3B. Head-to-Head: Affinity `v6.18.0` vs Radiance `v2.11.0` (`high` Thinking — `↑` / `↓`)

![Head-to-Head: Affinity v6.18.0 vs Radiance v2.11.0 (bakon3 .rad)](docs/assets/perf-radiance-h2h.svg)

> **Higher `↑` accuracy & throughput / Lower `↓` wall time & disk:** **`Blackfrost bf-q2`** leads `24`-task **`high`-thinking** accuracy (`v6.15.0` eval) at **`22/24 (91.7%, 0 refusals, 800.8 s)`** vs Radiance `v2.11.0` (`20/24 = 83.3%`, `1,449.8 s`). In `v6.18.0`, Affinity leads `l64k pp1` **`2.42–2.43×`** (`2,939.3–2,948.6` vs `1,212.3`), warm `l64k pp2` **`32.5–40.8×`** (`448.5k–562.7k` vs `13.8k`), warm `l64k tg2` **`+49.3%`** (`65.30` vs `43.75`), and storage **`-19.5%..-27.9%`**.

### 4. `mxfp4mix` Decode (Era-Split) & `--kl-eval` Quality (`tok/s` `↑` · `PPL` `↓`)

![mxfp4mix Decode Progression (Era-Split) and --kl-eval Quality](docs/assets/perf-mxfp4mix-ckpt.svg)

> **`tok/s` higher is better `↑` · `PPL` lower is better `↓`:** `1214-v2 mix CKPT=1` rises to **`l16k 44.21` (`+11.2%`), `l4k 41.43` (`+9.5%`), `ce 39.16`**. Pure-default `v6.18.0` `--kl-eval` parity vs `v6.17.0` hits **`100.00%` top-1 agreement** on both intact models (`1214-v2 q2` **`1.963595`, `2.23e-11` KL**; `1214-v2 mix` **`1.966580`, `0.0` KL**; `0` `hipError`).

### 5. `v6.18.0` Net Speedup Breakdown & Startup / Session Impact (`↑` / `↓`)

![v6.18.0 Net Speedup Breakdown and Agentic Session Time Impact](docs/assets/perf-v617-impact.svg)

> **Full report:** [`docs/v6.18.0-radiance-cross-port-and-tuning.md`](docs/v6.18.0-radiance-cross-port-and-tuning.md) | Previous: [`docs/v6.17.0-loom-gufo-ds4-optimizations.md`](docs/v6.17.0-loom-gufo-ds4-optimizations.md), [`docs/v6.16.0-regression-recovery-and-holistic-opt.md`](docs/v6.16.0-regression-recovery-and-holistic-opt.md), [`docs/v6.15.0-holistic-and-radiance-comparison.md`](docs/v6.15.0-holistic-and-radiance-comparison.md), [`docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md`](docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md), [`docs/v6.13.0-basalt-optimizations-benchmark.md`](docs/v6.13.0-basalt-optimizations-benchmark.md), [`docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md`](docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md), [`docs/v6.11.0-deepseek-1214-vision-benchmark.md`](docs/v6.11.0-deepseek-1214-vision-benchmark.md), [`docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md`](docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md), [`docs/v6.9.0-rocm-bypass-r9700-benchmark.md`](docs/v6.9.0-rocm-bypass-r9700-benchmark.md), [`docs/v6.8.0-holistic-speedup-benchmark.md`](docs/v6.8.0-holistic-speedup-benchmark.md), [`docs/v6.7.0-mxfp4-speedup-benchmark.md`](docs/v6.7.0-mxfp4-speedup-benchmark.md), [`docs/v6.6.0-mxfp4-selective-benchmark.md`](docs/v6.6.0-mxfp4-selective-benchmark.md), [`docs/v6.5.0-design-engram-dspark-benchmark.md`](docs/v6.5.0-design-engram-dspark-benchmark.md), [`docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md`](docs/v6.4.0-radiance241-dual-gfx1201-benchmark.md), [`docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md`](docs/v6.3.0-pcie-prefill-dspark-numa1-benchmark.md), [`docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md`](docs/v6.2.0-holistic-gfx1201-engram-dataflow-benchmark.md), [`docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md`](docs/v6.1.0-gfx1201-cache-rust-opt-benchmark.md), [`docs/v6.0.0-rust-engine-rewrite-benchmark.md`](docs/v6.0.0-rust-engine-rewrite-benchmark.md), [`docs/v5.13.0-prefill-elastic-vram-benchmark.md`](docs/v5.13.0-prefill-elastic-vram-benchmark.md), [`docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md`](docs/v5.12.0-decode-recovery-prefill-radiance23-benchmark.md), [`docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md`](docs/v5.11.0-gfx1201-slab-cache-isa-avx-benchmark.md), [`docs/v5.10.0-kv-radiance22-dspark-benchmark.md`](docs/v5.10.0-kv-radiance22-dspark-benchmark.md), [`docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md`](docs/v5.9.0-gfx1201-xfer-codeedit-benchmark.md), [`docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md`](docs/v5.8.0-gfx1201-rust-asm-cache-benchmark.md), [`docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md`](docs/v5.7.0-wave2-dspark-fp8-pcie-benchmark.md), [`docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md`](docs/v5.6.2-dspark-bugfix-and-quickwins-benchmark.md), [`docs/v5.6.1-suffix-gate-benchmark.md`](docs/v5.6.1-suffix-gate-benchmark.md), [`docs/v5.6.0-fp8-e4m3-benchmark.md`](docs/v5.6.0-fp8-e4m3-benchmark.md), [`docs/v5.5.0-radiance-port-benchmark.md`](docs/v5.5.0-radiance-port-benchmark.md), [`docs/v5.4.0-optimization-and-engine-assessment.md`](docs/v5.4.0-optimization-and-engine-assessment.md), [`docs/benchmarks/2026-11-15-v5.0-and-radiance-v2.1-bakeoff.md`](docs/benchmarks/2026-11-15-v5.0-and-radiance-v2.1-bakeoff.md), and [`docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md`](docs/benchmarks/2026-11-18-v5.2-deepseek-optimization.md).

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
| **[v6.8.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.8.0) (Holistic Prefill/Decode Speedup)** | `31ec324` | **`q2`: `51.23` `l64k tg2` (`+18.5%`), `54.98` `l16k` (`+17.9%`), `48.76` `code_edit`, `49.66–50.02` `l4k`; `mxfp4mix`: `42.37` `l64k tg2`, `44.52` ckpt `l16k` (`+12.2%`), `45.98` ckpt `l4k`, `19.59` `p4k` (`+22.1%`), `1.9699` PPL** | **`q2`: `40.17 s` (`26.10` stream, `25.49` agg, `73.97%` acc, `339` blk `-8.9%`); `mxfp4mix`: `46.05 s` paired (`314` blk `-12.3%`, `76.26%` acc) / `47.56 s` rel (`335` blk)** | **`q2`: `2,654.9 / 5,449.2` `l64k` (`+14.3% / +7.1%`), `2,427.9 / 2,502.6` `l16k`, `1,582.4 / 1,706.1` `code_edit`; `mxfp4mix`: `2,501.0 / 5,124.5` `l64k`, `2,259.7 / 2,318.3` `l16k`; ckpt `45,611.7` `l4k` (`+42.2%`), `139,857.0` `l16k` (`+14.8%`)** | **`mxfp4mix`: `3,265+56` (`412` loan, `1,404.0 MiB/card`, TP=2 paired `cand`), `N0=100%`; `q2`: `3,683` (`464` loan, `1,410.2 MiB/card`), `N0/N1=100%`** | **0/30 BOS + Func 3/3 + DRY 3/3 + probe + Elastic `3,265==3,265` (`3,321`) + `--kl-eval` (`1.969857` PPL, `95.58%` top-1) PASS** | **124/124 Rust (`48` runners) + 6/6 CPU (`0.10s`) + 19/19 GPU+CPU CTest (`74.53s`) + `44,760` ELF (`0` spills/`0` ISA leaks) + `0` `hipError`** |
| **[v6.9.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.9.0) (ROCm CLR Bypass & HIP Graph V2)** | `e4fd19a` | **`q2`: `55.76` `l16k tg2` (`47.86` `tg1` `+12.7%`), `51.78` `l64k tg2`, `51.70` `l4k tg2` (`+4.1%`), `18.72` `p4k tg2`; `mxfp4mix`: `42.29` `l16k tg2` (`+15.1%`), `43.92 / 44.19` `l64k` (`+12.0% / +4.3%`), `43.48 / 43.16` ckpt `l4k/l16k`, `1.9702` PPL** | **`q2`: `39.28 s` (`26.61` stream, `26.07` agg, `75.64%` acc, `316` blk `-6.8%`, `json` `30.79`); `mxfp4mix`: `46.27 s` (`22.69` stream, `22.13` agg, `75.73%` acc `+3.7 pp`, `325` blk, `json` `99.0%`)** | **`q2`: `2,638.6 / 5,436.2` `l64k`, `2,394.5 / 2,508.7` `l16k`, `1,583.4 / 1,692.2` `code_edit`; `mxfp4mix`: `2,499.0 / 5,112.4` `l64k` (`2,509.9 / 5,141.5` `ablate1`); ckpt `24,366.2` `p4k pp2` (`+24.3%`), `43,608.5` `l4k`, `120,103.6` `l16k`** | **`mxfp4mix`: `3,256+59` (`3,315`, `412` loan, `1,404.0 MiB/card`, `1`-BO P2P), `N0/N1=100%`; `q2`: `3,672` (`464` loan, `1,410.2 MiB/card`), `N0/N1=100%`** | **0/30 BOS + Func 3/3 + DRY 3/3 + probe (`26.3 t/s`) + Elastic `3,256==3,256` (`3,315`) + `--kl-eval` (`1.970152` PPL, `median KL=0.000000`, `99.66%` top-1 vs `v6.8`) PASS** | **134/134 Rust (`48` runners) + 6/6 CPU (`0.12s`) + 19/19 GPU+CPU CTest (`147.29s`) + `50,869` ELF (`0` spills/`0` ISA leaks) + `0` `hipError`** |
| **[v6.10.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.10.0) (Dual-PCIe3 SDMA Boot, GU+SwiGLU Fusion & `gfx1201` Track C)** | `29c8c6d` | **`mxfp4mix`: `43.58` cold `l4k tg2` (`+9.6%` REC, beats `v6.9` `★43.48`), `20.88` `p4k` (`+31.5%`), `43.90★` ckpt `l16k` (`+1.7%` REC), `43.09` `l64k`, `1.9693` PPL; `q2`: `22.88` `p4k` (`+22.2%` REC), `48.91` `l64k tg1` (`-7.4%..-14.2% ms/blk`)** | **`q2`: `40.98 s` (`25.40` stream, `24.99` agg, `73.03%` acc, `328` blk); `mxfp4mix`: `47.78 s` (`75.32%` acc, `325` blk, `cpp_bug` `-2.1%`)** | **`q2`: `2,656.0 / 5,437.4` `l64k` (`+0.7%`), `2,407.4` `l16k pp1`, `1,305.3` `l4k pp2`, `1,695.2` `code_edit pp2`; `mxfp4mix`: `2,492.1 / 5,096.7` `l64k`; ckpt `117,949.9` `l16k` (`0.1 s`); Boot `78.5 s` (`-23.6%`), `1.77 s` SDMA slabs (`~8.3×`)** | **`mxfp4mix`: `3,237+84` (`3,321` rel / `3,372` live `:8000`, `412` loan), `N0/N1=100%`; `q2`: `3,650+95` (`3,745`, `464` loan), `N0/N1=100%`** | **0/30 BOS + Func 3/3 + DRY 3/3 + probe (`24.7 t/s`) + Elastic `3,237==3,237` (`3,321`) + `--kl-eval` (`1.969280` PPL, `-0.000443` NLL vs `v6.9`) PASS** | **135/135 Rust (`21` runners) + 6/6 CPU (`0.10s`) + 19/19 GPU+CPU CTest (`104.35s`) + `57,419` ELF (`0` spills/`0` ISA leaks) + `0` `hipError`** |
| **[v6.11.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.0) (`1214-UNCENSORED` & `34`-Shard Index-Aware ViT)** | `5d9c09d` | **`1214 q2`: `40.84` `l64k tg2`, `38.32` `l16k tg2`, `37.21` `l4k tg2`, `36.80` `code_edit`, `25.72` `p4k`, `1.9813` PPL; `1214 mxfp4mix`: `30.13` `l64k`, `31.83` `l16k`, `1.9815` PPL** | **`1214 q2`: `44.20 s` (`23.17` agg, `60.28%` acc, `455` blk); `1214 mxfp4mix`: `51.42 s` (`19.91` agg, `60.50%` acc, `471` blk)** | **`1214 q2`: `2,558.7 / 544,120.7` `l64k`, `2,316.1 / 143,755.7` `l16k`, `1,557.9 / 43,309.8` `code_edit`; Boot `71.3 s`, `1.72 s` SDMA slabs** | **`1214 q2`: `3,477+159` (`3,636` + `464` loan); `1214 mxfp4mix`: `3,090+144` (`3,234` + `412` loan), `100%` 2 MiB THP** | **E2E PNG Vision (`btn_docs.png` + synthetic), Tool Calling, `0/4` Refusals, Elastic `3,477==3,477` / `3,090==3,090`, `--kl-eval` (`1.9813` / `1.9815` PPL) PASS** | **137/137 Rust (`48` suites) + 6/6 CPU (`0.12s`) + 19/19 GPU+CPU CTest (`89.47s`) + `57,419` ELF (`0` spills/`0` ISA leaks) + `aff-vitcheck` (`1214` & `1017`) + `0` `hipError`** |
| **[v6.11.1](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.1)** (Multi-Image Tool Vision, `pos0` Align & No `--repeat-penalty`) | `090cef2` | Same `v6.11.0` `1214` / `1017` kernels; eliminates `1.1` repeat-penalty path/number drift (`0/10` mutations in live probes vs `10/10` before) | Same `v6.11.0` DSpark kernels | Fixes `s.pos > 0` prefix-cached multi-image `role == "tool"` ViT alignment | Same (`3,636` `1214 q2`, live `:8000` E2E verified) | **Gate A (`3/3` exact `fm1530`/`36.0.0`) + Gate B (`2`-img `role=tool`, `368` ViT tok) + Gate C (`pos0 > 0` cached `role=tool` ViT) PASS** | **138/138 Rust (`48` suites) + `0` AVX leaks (`8` binaries) + live `2 × R9700` agent verified (`0` `hipError`)** |
| **[v6.12.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.12.0)** (SHA-256 ViT Cache, Vision `pcache`, Literal Control Guard, Hysteresis `2.2/4.5` & Native `1214-v2`) | `a991b93` | **`1214-v2 q2`: `49.30` `l16k tg2` (`+28.7%` vs `v1` / `+20.4%` vs `1017` `40.95`), `44.08` `l64k tg2` (`+7.9%` vs `v1`), `34.32` `code_edit`, `25.50` `p4k` (`+39.8%` vs `1017`), `1.9636` PPL; `1017`: `51.14` `l64k`** | `suite_c`: `40.35 s` (`25.38` agg / `26.00` mean); `12/12` `high` (`274.1 s` vs `1017` `290.5 s`, `-17.0%` reas tok) | **`1214-v2`: `2,621.3 / 594,659.6` `l64k` (`0.1 s`), `1,810.7 / 138,929.9` `l16k`, `1,571.1 / 38,685.2` `code_edit`; Vision `pcache` `16.9×` (`1,487/1,499`); ViT cache `7.2 s -> 0.0 ms`** | **`1214-v2 q2`: `3,477+159` (`3,636` + `464` loan); churn `97% -> 59–62%` (`2.28 -> 1.69 GiB/1k` ticks)** | **`--kl-eval` `1.963556` PPL (`-0.90%` vs `v1`) + `12/12` `high` + Vision `pcache` `16.9×` + Literal Token Guard `stop` PASS** | **143/143 Rust (`48` suites) + 6/6 CPU (`0.10 s`) + 19/19 GPU CTest (`86.95 s`) + 57,419 ELF (`0` spills/`0` leaks) + `aff-gpucheck` `2.183e-07` + `0` `hipError`** |
| **[v6.13.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.13.0)** (Basalt Opts 1–4 Default-ON: Pure `gfx1201` GPU ViT, Mapped DSpark + Row-0 Engram Overlap, Top-K V3 & Fused Shexp/HC LDS) | `fb3342b` | **`1214-v2 q2`: `39.25` `l16k tg2`, `37.69` `l64k tg2`, `37.71` `code_edit tg2` (`+9.9%` vs `v6.12`), `27.20` `l4k tg2`, `24.22` `p4k tg2`, `1.9636` PPL** | `suite_c`: `41.07 s` (`24.93` agg / `25.30` mean; faster TTFT `4/4`: `6.99 -> 6.69 s`) | **`1214-v2`: `2,295.3 / 138,820.2` `l16k` (`+26.8%` `pp1`), `2,555.9 / 455,613.8` `l64k`, `1,577.8 / 41,183.3` `code_edit`; GPU ViT `560×518` `1,051.0 ms` (`5.51×`), `546×546` `224.1 ms`, cache `4.4 ms`** | **`1214-v2 q2`: `3,455+166` (`3,621` + `464` loan; `0` permanent ViT VRAM)** | **`--kl-eval` `1.9636` PPL (`0.674772` NLL) + `test_vit_gpu` (`rel_l2<=1.6e-4`, `0` determ) + `memcmp==0` V3 Top-K + Literal Guard `stop` PASS** | **19/19 Rust crates + 12 CPU `0` AVX leaks + `0` ELF spills/`flash2` + 20/20 Container CTests (`98.54 s`) + `aff-gpucheck` `2.183e-07` + `0` `hipError`** |
| **[v6.14.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.14.0)** (Decode Recovery, `vram_loan` Turbo, Coalesced Opt 2 & Dual-Mode `1214`/`1017` Restoration) | `876176a` | **`1214-v2 CKPT=1` (`NGEN=192`): `61.91` `l64k tg2`, `59.08` `l4k tg2`, `44.99` `code_edit`, `26.31` `p4k` (`NGEN=64`: `55.11` `l64k`, `47.58` `l16k`); `CKPT=0`: `50.71` `l64k`; `1017-q2 CKPT=0`: `52.58` `l64k` (`+12.9%` vs `v6.10`); `1017-mix`: `40.89 / 38.48`, `1.9636` PPL** | **`1214-v2 CKPT=1`: `39.34 s` (`26.03` agg, `133.4 ms/blk`; Pass-1 `130.1 ms/blk`); `1017-q2`: `25.19` agg (`40.65 s`); `1017-mix`: `21.91` agg (`+2.2%` vs `v6.10`)** | **`1214-v2 CKPT=0`: `2,645.1 / 5,418.0` `l64k`, `2,409.4` `l16k`; `CKPT=1`: `602,599.4` `l64k pp2`, `213,911.3` `l16k pp2`; `1017-mix`: `5,042.4 / 399,473.3`; `1017-q2`: `5,329.9`; GPU ViT `1,026.8 ms` / `221.4 ms` (`4.4 ms` cached)** | **`1214-v2 q2`: `3,455+166` (`3,621` + `464` loan `cold_burst=1, evict 1.35/1.5`, `AFF_LOAN_ATTN_WINDOW=1`, `hyst 1.6/3.0`); `1017-mix`: `3,211`** | **`--kl-eval` `1.9636` PPL (`0.674797` NLL) + `test_vit_gpu` (`<=1.60e-4`, `0` determ) + Elastic `2,831->3,443` + Literal Guard `"OK"` PASS** | **19/19 Rust crates + 12 CPU `0` AVX leaks + `0` ELF spills/`flash2` + 20/20 Container CTests (`95.62 s`) + `aff-gpucheck` `2.183e-07` + `0` `hipError`** |
| **[v6.15.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.15.0)** (Radiance `CG=8` WHT6, `MXFP4_V2`, `Blackfrost-1214` Default & Radiance `v2.11.0` Comparison) | `v6.15.0` | **`Blackfrost bf-q2 CKPT=0`: `64.56` `l4k`, `65.36` `l16k`, `62.52` `l64k` (`26.76` `p4k`); `1214-v2 CKPT=1`: `63.98` `l64k`, `52.26` `l16k`, `46.55` `code_edit`; Pass-2 `p2_cg8_full`: `70.21` `l16k` / `68.46` `l64k`; `1214-mix V2`: `42.01` `l16k`, `1.9666` PPL** | **`1214-v2 CKPT=1`: `44.14 s` (`23.20` agg); `bf-q2 CKPT=0`: `44.22 s` (`23.16` agg); Pass-2 `p2_cg8_full`: `43.55 s` (`23.51` agg); `24`-task `high`: `bf-q2` `22/24 (91.67%)` `800.8 s`** | **`bf-q2 CKPT=0`: `2,746.6 / 446,050.4` `l64k` (`0.14 s`); `1214-v2 CKPT=0`: `2,441.6` `l16k`, `2,705.1` `l64k`; `1214-v2 CKPT=1`: `2,703.1 / 528,787.2` (`0.12 s`); `1214-mix V2`: `2,681.3 / 494,048.7`** | **`bf-q2` & `1214-v2`: `3,746` resident live (`:8000`); `--loan` `3,724->1,736->3,713` elastic** | **`22/24 (91.67%)` `high` (`0` ref) + `--kl-eval` `1.9636`/`1.9666`/`1.9678` PPL + `btn_docs` & `red/blue` Tool Vision + Elastic `12` GiB + `sampler_gpu` fix PASS** | **148/148 Rust (`48` suites) + `0` AVX leaks (`12` targets) + `58,036` ELF (`0` spills/`flash2`, `b96=86`) + `20/20` CTests (`95.76 s`) + `aff-gpucheck` `2.183e-07` + `0` `hipError`** |
| **[v6.16.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.16.0)** (Regression Recovery, Post-P2 `ev_moe_done`, Pinned `RollBuf` & `FAST_SUM=0` Parity) | `bb24369` | **`1214-v2 CKPT=1` (`perf`): `66.97` `l64k` (REC), `63.27` `l16k`, `53.12` `l4k`, `28.02` `p4k`, `45.40` `code_edit`; `bf-q2 CKPT=0`: `63.63` `l4k`, `60.18` `l16k`, `58.47` `l64k`, `27.96` `p4k`; `1214-v2 CKPT=0`: `54.19` `l16k`, `56.94` `l64k`, `46.95` `ce`; `mix CKPT=1`: `44.39` `l16k`, `42.57` `l64k`** | **`bf-q2 CKPT=0`: `34.59 s` `suite_c` (`283b`) / `43.70 s` `4p` (`23.43` agg); `1214-v2 CKPT=1`: `35.71 s` `suite_c` (`287b`) / `43.52 s` `4p` (`23.53` agg)** | **`bf-q2 CKPT=0`: `2,717.3 / 5,596.7` `l64k`, `1,234.5` `l4k`, `2,485.2` `l16k`; `1214-v2 CKPT=1`: `2,700.7 / 524,875.6` `l64k`, `40,865.8` `ce`, `47,303.6` `l4k`, `30,392.8` `p4k`; `mix CKPT=1`: `27,574.2` `p4k` / `48,106.8` `l4k` / `461,162.7` `l64k`** | **`bf-q2`: `3,725` resident live (`:8000`, `464` loan); Elastic `3,690->1,736->3,679`** | **`--kl-eval` `1.9636` (`99.95%`), `1.9678` (`100.00%`), `1.9666` (`100.00%`) + `arith=391` + `tool_calls` + `DRY` + `literal_guard` + Vision `4.69/0.52s` + Elastic PASS** | **`0` AVX leaks (`12` targets) + `58,263` ELF (`0` spills/`flash2`, `b96=86`) + `20/20` CTests (`94.44 s`) + `aff-gpucheck` `2.183e-07` + `0` `hipError`** |
| **[v6.17.0](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.17.0)** (Loom, Gufo `v0.44.0`, Lemonade & `antirez/ds4` Opt) | `a1d82c3` | **`bf-q2 CKPT=0` (`:8000`): `67.28` `l16k` (`+11.8%`), `60.80` `l4k`, `59.65` `l64k`, `46.40` `ce` (`+6.9%`); `1214-v2 CKPT=1`: `55.18` `l4k`, `61.35` `l16k`, `64.04` `l64k`, `47.91` `ce`; `CKPT=0`: `55.88` `l4k`, `60.01` `l16k`; `mix CKPT=1`: `42.45` `l64k`** | **`4p` UP 5/5 arms:** `1214-v2 CKPT=0` **`23.68` (`+2.9%`)**, `CKPT=1` `23.56` (**`118.2 ms/b` `suite_c` `-5.0%`**), `bf-q2` **`23.52` (`34.82 s` `sc`)**, `mix CKPT=1` **`20.00` (`+1.6%`)**, `CKPT=0` **`19.67` (`+1.7%`)** | **`l64k pp1` UP `+7.5%..+10.2%` 5/5 arms:** `mix` **`2,934.9`**, `bf-q2` **`2,920.3`**, `1214-v2` **`2,912.0`** (`2.42×` vs Radiance); `CKPT=1 l4k pp2` **`59,198.8` (`+25.1%`)** | **`bf-q2`: `3,725` resident live (`:8000`, `464` loan); Elastic `3,690->1,736->3,679`; `0.13%` idle CPU** | **`--kl-eval` `1.9636` (`99.95%`), `1.9678` (`100.00%`), `1.9666` (`100.00%`) + `arith=391` + `tool_calls` + `DRY` + `literal_guard` + Vision `1.27/0.50s` + Elastic PASS** | **`0` AVX leaks (`12` targets) + `58,767` ELF (`0` spills/`flash2`, `b96=86`) + `21/21` CTests (`92.43 s`) + `aff-gpucheck` `2.183e-07` + `0` `hipError`** |

### Head-to-Head: Affinity `v6.17.0` / `v6.16.0` / `v6.15.0` vs Radiance `v2.11.0` (`high` Thinking)

Evaluated identically on dual R9700 (`tp: 2`, `gfx1201`) with empty KFD, deterministic `temp=0.0`, `max_tokens=12288`, and [`tools/v41/bench_high_thinking_compare.py`](tools/v41/bench_high_thinking_compare.py) + [`tools/v41/bench_pp_tg.py`](tools/v41/bench_pp_tg.py) (`NGEN=192`):

| Engine & Model Profile | Storage | `24`-Task `high` Score | Refused / Budget-Exhausted | Mean TTFT (`↓`) | Total Wall (`↓`) | Cold `l64k pp1` (`↑`) | Warm `l64k pp2` (`TTFT2`) | Warm `l64k tg2` (`↑`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Affinity `v6.17.0` (`Blackfrost bf-q2`, `CKPT=0`, `:8000` Default)** | **191.32 GiB** | *parity*\* | *parity*\* | `—` | `—` | **`2,920.3 tok/s` (`2.41×`)** | `2,917.3 tok/s` (`STRIDE=256`) | **`59.65 tok/s` (`67.28` `l16k`)** |
| **Affinity `v6.17.0` (`1214-v2 q2`, `CKPT=1`, `perf` gov)** | **191.32 GiB** | *parity*\* | *parity*\* | `—` | `—` | **`2,912.0 tok/s` (`2.40×`)** | **`375,768.4 tok/s` (`0.17 s`)** | **`64.04 tok/s` (`+46.4%`)** |
| **Affinity `v6.17.0` (`1214-v2 mxfp4mix`, `CKPT=1`, `perf` gov)** | `213.72 GiB` | *parity*\* | *parity*\* | `—` | `—` | **`2,934.4 tok/s` (`2.42×`)** | **`403,479.6 tok/s` (`0.16 s`)** | `42.45 tok/s` (`20.00` `4p`) |
| **Affinity `v6.16.0` (`1214-v2 q2`, `CKPT=1`, `perf` gov)** | **191.32 GiB** | *parity*\* | *parity*\* | `—` | `—` | `2,700.7 tok/s` | **`524,875.6 tok/s` (`0.12 s`)** | **`66.97 tok/s` (`+53.1%`)** |
| **Affinity `v6.16.0` (`Blackfrost bf-q2`, `CKPT=0`, `:8000` Default)** | **191.32 GiB** | *parity*\* | *parity*\* | `—` | `—` | **`2,717.3 tok/s`** | `5,596.7 tok/s` (`CKPT=0`) | `58.47 tok/s` (`63.63` `l4k`) |
| **Affinity `v6.16.0` (`1214-v2 mxfp4mix`, `CKPT=1`, `perf` gov)** | `213.72 GiB` | *parity*\* | *parity*\* | `—` | `—` | `2,664.0 tok/s` | `461,162.7 tok/s` (`0.14 s`) | `42.57 tok/s` (`44.39` `l16k`) |
| **Affinity `v6.15.0` (`Blackfrost bf-q2`, `high` baseline)** | **191.32 GiB** | **`22/24 (91.67%)`** | **`0`** | **`2.02 s`** | **`800.76 s`** | **`2,746.6 tok/s`** | `446,050.4 tok/s` (`0.14 s`) | **`62.52 tok/s`** |
| **Affinity `v6.15.0` (`1214-v2 q2`, `CKPT=1`)** | **191.32 GiB** | **`21/24 (87.50%)`** | **`0`** | `2.07 s` | `1,058.42 s` | `2,703.1 tok/s` | **`528,787.2 tok/s` (`0.12 s`)** | **`63.98 tok/s`** |
| **Affinity `v6.15.0` (`1214-v2 mxfp4mix`, `CKPT=0/1`)** | `213.72 GiB` | **`21/24 (87.50%)`** | **`0`** | `2.46 s` | `1,362.74 s` | `2,681.3 tok/s` | `494,048.7 tok/s` | `41.25 / 40.97 tok/s` |
| **Radiance `v2.11.0` ([`bakon3` `.rad`](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance), `:8010`)** | `265.38 GiB` | `20/24 (83.33%)` | `3` (`rtok=12,288`) | `3.40 s` | `1,449.76 s` | `1,212.3 tok/s` | `13,849.3 tok/s` (`4.6 s`) | `43.75 tok/s` |

*\*`24`-task `high`-thinking suite was executed on `v6.15.0`; `v6.16.0` (`bb24369`) matches `v6.15.0` logits with `99.95%` / `100.00%` / `100.00%` top-1 agreement (`AFF_KV_COMMIT_FAST_SUM=0`), and `v6.17.0` (`a1d82c3`) matches `v6.16.0` with `99.95%` (`1214-v2 q2`, `1.963595` PPL), `100.00%` (`Blackfrost bf-q2`, `1.967845` PPL), and `100.00%` (`1214-v2 mxfp4mix`, `1.966580` PPL) top-1 agreement across `8,183` `--kl-eval` positions (`0` `hipError`). Full methodology and per-category breakdown in [`docs/v6.15.0-holistic-and-radiance-comparison.md`](docs/v6.15.0-holistic-and-radiance-comparison.md), [`docs/v6.16.0-regression-recovery-and-holistic-opt.md`](docs/v6.16.0-regression-recovery-and-holistic-opt.md), and [`docs/v6.17.0-loom-gufo-ds4-optimizations.md`](docs/v6.17.0-loom-gufo-ds4-optimizations.md).*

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

> **Hardware Prerequisites:** Two AMD Radeon AI PRO R9700 (`gfx1201`, 2 × 32 GiB VRAM) GPUs with ROCm kernel driver (`/dev/kfd`, `/dev/dri`) and **~200 GiB+ system RAM** (`q2p875q4`, or **~240 GiB+ RAM** for `mxfp4mix` / **~400 GiB+** to also keep the `188.8 GiB` NUMA-1 `PackedThp` Engram tables in anonymous 2 MiB THP; see [Minimum RAM Floor](#minimum-ram-floor) and [Minimum CPU Floor](#minimum-cpu-floor)).

### 1. Pull & Tag the Container Image

```sh
docker pull ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:latest
docker tag ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:latest deepseek-affinity:latest
```

### 2. Download Model Weights & Base Tokenizer / Engram Tables

Choose a local directory with sufficient storage (`.aff` container + `.dspark.aff` + `.engram` + base FP8 `tokenizer.json` and Engram n-gram shards), download the artifacts via `hf download` (or `huggingface-cli`), and reassemble the split `.aff` container:

```sh
export AFF_DATA_DIR="${PWD}/deepseek-v41-data"
mkdir -p "${AFF_DATA_DIR}/bf1214-aff" "${AFF_DATA_DIR}/base-fp8-bf1214" "${AFF_DATA_DIR}/pcache-bf-1214-q2"

# Option A (Recommended for v6.15.0+): DeepSeek-V4.1-Flash-1214-DERISKED (Blackfrost bf-q2 + standalone 926 MiB vision.safetensors)
hf download Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff \
  --local-dir "${AFF_DATA_DIR}/bf1214-aff"

# Verify SHA-256 sums and reassemble model-bf-1214.aff
(cd "${AFF_DATA_DIR}/bf1214-aff" && sha256sum -c SHA256SUMS.parts && cat model-bf-1214.aff.part-* > model-bf-1214.aff && sha256sum -c SHA256SUM.full)

# Tokenizer and required Blackfrost Engram n-gram tables (put standalone vision.safetensors alongside them)
hf download Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
  tokenizer.json \
  model-00047-of-00048.safetensors \
  model-00048-of-00048.safetensors \
  --local-dir "${AFF_DATA_DIR}/base-fp8-bf1214"
cp "${AFF_DATA_DIR}/bf1214-aff/vision.safetensors" "${AFF_DATA_DIR}/base-fp8-bf1214/vision.safetensors"
```

<details>
<summary>Alternative Option B: DeepSeek-V4.1-Flash-1214-UNCENSORED (`q2p875q4`, `1.9636` PPL, compatible with `v6.11.0+`)</summary>

```sh
mkdir -p "${AFF_DATA_DIR}/uc1214-aff" "${AFF_DATA_DIR}/base-fp8-1214" "${AFF_DATA_DIR}/pcache-1214-q2"

hf download Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff \
  --local-dir "${AFF_DATA_DIR}/uc1214-aff"

(cd "${AFF_DATA_DIR}/uc1214-aff" && sha256sum -c SHA256SUMS.parts && cat model-uc-1214.aff.part-* > model-uc-1214.aff && sha256sum -c SHA256SUM.full)

hf download OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored \
  tokenizer.json \
  model-00047-of-00048.safetensors \
  model-00048-of-00048.safetensors \
  --local-dir "${AFF_DATA_DIR}/base-fp8-1214"
cp "${AFF_DATA_DIR}/uc1214-aff/vision.safetensors" "${AFF_DATA_DIR}/base-fp8-1214/vision.safetensors"
```

</details>

<details>
<summary>Alternative Option C: MoonMath-1017 (`q2p875q4` or `mxfp4mix`, compatible with `v6.6.0+` / `v6.11.1`)</summary>

```sh
mkdir -p "${AFF_DATA_DIR}/moonmath-aff" "${AFF_DATA_DIR}/base-fp8-1017" "${AFF_DATA_DIR}/pcache"

# 1) Quantized MoonMath-1017 container parts, DSpark, and Engram index
hf download Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff \
  --local-dir "${AFF_DATA_DIR}/moonmath-aff"

# Speed-first 2.875 bpw (q2p875q4):
(cd "${AFF_DATA_DIR}/moonmath-aff" && sha256sum -c SHA256SUMS.parts && cat model-moonmath-1017.aff.part-* > model-moonmath-1017.aff)

# Or quality-first mxfp4mix (v6.6.0+, requires --host-pool-mib 240000):
# (cd "${AFF_DATA_DIR}/moonmath-aff/mxfp4mix" && sha256sum -c SHA256SUMS.parts && cat model-moonmath-1017-mxfp4mix.aff.part-* > ../model-moonmath-1017-mxfp4mix.aff && (cd .. && sha256sum -c mxfp4mix/SHA256SUM.full))

# 2) Tokenizer and required 1017 Engram n-gram tables (+ optional 2-shard ViT 00001/00002)
hf download MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored \
  tokenizer.json \
  model-00047-of-00048.safetensors \
  model-00048-of-00048.safetensors \
  model-00001-of-00048.safetensors \
  model-00002-of-00048.safetensors \
  --local-dir "${AFF_DATA_DIR}/base-fp8-1017"
```

</details>

> **Notes:**
> - `model-*.engram` is ~507 KiB (`518,148` bytes) by design: it is the Engram index and prime table pointing to the `188.8 GiB` MXFP8 tables inside **that checkpoint's own** `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`. Never mix `00047`/`00048` across `1214` and `1017`.
> - **DeepSeek ViT Vision (`v6.11.0+`):** `ViT::load()` supports standalone `vision.safetensors` (`925.6 MiB` included in both [`DeepSeek-V4.1-Flash-1214-DERISKED-aff`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff) and [`DeepSeek-V4.1-Flash-1214-UNCENSORED-aff`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff) so you do **not** have to download `221.2 GiB` of shards `00001..00034`), index-aware `model.safetensors.index.json` (`34` shards on `1214`, `2` shards on `1017`), and legacy `00001`/`00002` (`1017`/`0925`). Vision weights are optional if you only need text.
> - Inside Docker, CLI flags (`-m`, `--engram`, `--engram-tables`, `--tokenizer`) must use container paths (`/data/...`), not host paths (`deploy/run.sh` mounts host directories directly, supports `MODEL_PROFILE=1214-bf-q2|1214-q2|1214-mxfp4mix|1017-mxfp4mix|1017-q2`, defaults to `1214-bf-q2`, and validates all required files pre-flight).
> - *(If using an older `huggingface_hub` CLI, replace `hf download` with `huggingface-cli download`.)*

### 3. Run the Docker Container

Launch `v6.17.0` via [`deploy/run.sh`](deploy/run.sh) (`MODEL_PROFILE=1214-bf-q2` default for `Blackfrost-1214`, or `MODEL_PROFILE=1214-q2` / `1214-mxfp4mix`), or directly with Docker on port `8000` (`--prefill-chunk-size 8192`, NUMA Node 0 pinning, Elastic VRAM `--vram-elastic --vram-segment-mib 512`):

```sh
docker run -d --name deepseek-affinity \
  --security-opt label=disable \
  --cap-add SYS_NICE \
  --cpuset-cpus=0-95 \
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
    -m /data/bf1214-aff/model-bf-1214.aff \
    --tokenizer /data/base-fp8-bf1214/tokenizer.json \
    --host 0.0.0.0 --port 8000 \
    --raw-completions \
    --gpu-headroom-mib 384 \
    --dspark on \
    --dspark-model /data/bf1214-aff/model-bf-1214.dspark.aff \
    --engram /data/bf1214-aff/model-bf-1214.engram \
    --engram-tables /data/base-fp8-bf1214 \
    --prefix-cache-dir /data/pcache-bf-1214-q2 \
    --prefix-cache-gib 64 \
    --persistent-prefix-cache \
    --kv-size 327680 \
    --kv-commit 262144 \
    --host-pool-mib 200000 --host-pool-reserve-mib 1024 \
    --placement-strategy demand \
    --placement-hysteresis 1.6 --placement-min-gain 3.0 \
    --placement-save /data/bf1214-aff/placement-bf-1214-q2.affprof \
    --prefill-chunk-size 8192 \
    --vram-elastic --vram-segment-mib 512 \
    --default-effort 75 \
    --dry-delta 40 \
    --max-tokens-floor 0
```

> **Serving `1214-UNCENSORED` or `1017-MoonMath` (`q2p875q4` / `mxfp4mix`) instead of `Blackfrost-1214`:** Point `-m`, `--dspark-model`, `--engram`, `--tokenizer`, and `--engram-tables` to your chosen checkpoint's files, raise `--host-pool-mib` to `240000` for `mxfp4mix`, and use a separate `--prefix-cache-dir` and `--placement-save` (or run [`deploy/run.sh`](deploy/run.sh) with `MODEL_PROFILE=1214-q2` / `1214-mxfp4mix` / `1017-mxfp4mix` / `1017-q2`). Omit `--cpuset-cpus=0-95` if your host has fewer than 96 logical CPUs.

### 4. Verify `/health` & Run a Chat Completions Smoke Test

Wait ~75–80 s (`q2p875q4`, `1.76 s` dual-PCIe SDMA slab upload; `~111 s` `mxfp4mix`) for host-pool THP pinning and GPU slab publication (`~40 s` background NUMA-1 `PackedThp` Engram warm completes asynchronously after HTTP bind; `docker logs -f deepseek-affinity`), then verify health and run a completion request:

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

## Recommended Agent & Harness Configuration (Orchestrator + Tiered Subagents)

This section provides a **harness-agnostic contract** for running **DeepSeek-V4.1-Flash** on Affinity (`v6.18.0+`) inside agentic coding and research frameworks, plus a copy-paste reference configuration for **Hermes Agent**. Both humans and AI tooling can adapt the tables and JSON contract directly to any OpenAI-compatible agent harness.

### Why These Settings Matter

1. **Numeric effort scale (`1–100`) lives at token index 0:** Affinity maps `"low" → 50`, `"medium" → 60`, `"high" → 75`, `"xhigh" → 90`, `"max" → 100` (or raw integers `1–100`) into `<｜System｜>Reasoning Effort: {budget} ...` at position `0`. Keep effort **constant within a session or subagent route** — changing effort mid-conversation invalidates `aff-pcache` from token `0` and forces a full cold prefill.
2. **Couple `thinking_token_budget` and `max_tokens`:** Always raise `thinking_token_budget` and `max_tokens` together with `reasoning_effort`, leaving at least `4,096` reply tokens (`max_tokens - thinking_token_budget >= 4096` to stay above `AFF_THINK_REPLY_RESERVE=4096`). With `AFF_THINK_SOFT_CLOSE_FRAC=0.70`, Affinity cleanly injects `</think>` at the first newline after `70%` of `thinking_token_budget` and hard-closes at `100%`.
3. **Tool-calling retains `<think>` in KV history:** DeepSeek-V4.1-Flash automatically disables `drop_thinking` whenever `tools` are declared, so every turn's reasoning stays in context until compaction. Running the main orchestrator at **`medium` (`60`)** and delegating deeper work to isolated subagents keeps parent KV compact and interactive turns fast.
4. **Sampling & DRY invariants for `q2p875q4` / `mxfp4mix`:** Use `temperature: 1.0`, `top_p: 0.95`, `top_k: 0`, `min_p: 0.0`, `presence_penalty: 0.0`, and `repeat_penalty: 1.0` (avoid `temperature: 0.6` or `repeat_penalty > 1.0` in thinking mode, as they increase `<think>` repetition loops). Pair client `dry_multiplier: 1.0` with server `--dry-delta 40`, `AFF_DRY_SKIP_THINK=1`, `AFF_DRY_PROMPT_PROTECT_THINK=1`, `AFF_DRY_SKIP_TOOL_CALLS=1`, and `AFF_DRY_RESET_ON_THINK_CLOSE=1`.
5. **Never place `reasoning_effort` inside shared `extra_body`:** OpenAI-compatible SDKs merge `extra_body` last, silently clobbering top-level `reasoning_effort` set by an orchestrator or subagent router.

### Harness-Agnostic Parameter Contract

#### Baseline Server & Client Settings

| Layer | Parameter | Recommended Value | Purpose |
|---|---|---|---|
| **Server CLI** | `--kv-size` / `--kv-commit` | `327680` / `262144` | Reserves 320K KV with 256K committed context window |
| **Server CLI** | `--default-effort` | `75` | Fallback effort (`high`) when client omits `reasoning_effort` |
| **Server CLI** | `--dry-delta` | `40` | Server-side DRY strength paired with client `dry_multiplier: 1.0` |
| **Server CLI** | `--gpu-headroom-mib` | `192` | Maximizes resident experts on dual R9700 (`v6.18.0+`) |
| **Server Env** | `AFF_NOBUDGET_MAX_TOKENS` | `32768` | Matches client `max_tokens` when requests omit a cap |
| **Server Env** | `AFF_THINK_REPLY_RESERVE` | `4096` | Guarantees visible reply room after forced `</think>` |
| **Server Env** | `AFF_THINK_SOFT_CLOSE_FRAC` | `0.70` | Soft-closes `</think>` cleanly at next newline after 70% of budget |
| **Server Env** | `AFF_DRY_SKIP_THINK` | `1` | Prevents DRY from distorting repeated identifiers inside `<think>` |
| **Server Env** | `AFF_THINK_LOOP_REPEATS` | `3` | Cuts exact repeated 64-token `<think>` spans |
| **Server Env** | `AFF_THINK_FREEZE_BREAKER` | `1` | Breaks low-diversity Executive-Freeze churn inside `<think>` |
| **Server Env** *(opt-in)* | `AFF_THINK_HESITATION_MAX_NGRAM_REPEAT` / `MIN_TOK` | `4` / `1024` | Optional 4-gram hesitation breaker for long `xhigh`/`max` runs |
| **Client** | `context_length` / `max_tokens` | `262144` / `32768` | Fits `heavy-xhigh` (`20,480` think + `12,288` reply) without truncation |
| **Client** | `temperature` / `top_p` / `top_k` / `min_p` | `1.0` / `0.95` / `0` / `0.0` | Canonical DeepSeek-V4.1 thinking-mode sampling |
| **Client** | `presence_penalty` / `repeat_penalty` | `0.0` / `1.0` (omit) | Avoids corrupting syntax, numbers, and `<think>` chains |
| **Client** | `dry_multiplier` | `1.0` | Activates server `--dry-delta 40` (`0.0` disables DRY) |
| **Client** | `chat_template_kwargs.enable_thinking` | `true` | Enables native `<think>...</think>` reasoning |
| **Client** | `stream_stale_timeout` / `subagent_timeout` | `>= 900s` / `>= 1200s` | Prevents premature aborts on `high`/`xhigh` monologues (`2–5 min/turn`) |
| **Client** | `compaction_threshold` | `0.85` | Compacts near ~222K of 262K committed context |

#### Orchestrator + 4-Tier Subagent Reasoning Ladder

| Role / Route | Wire `reasoning_effort` | Affinity Effort (`1–100`) | `thinking_token_budget` | Soft-Close (`0.70`) | Reply Headroom (`32,768` cap) | Recommended Use |
|---|---|---|---|---|---|---|
| **Orchestrator (Main)** | `medium` | `60` | `8,192` | `5,734` | `24,576` | Default session planning, tool dispatch, and synthesis; keeps parent KV lean |
| **`heavy-low`** | `low` | `50` | `4,096` | `2,867` | `28,672` | Fast heavy tasks, straightforward edits, large-context (`>60K`) summaries, vision queries |
| **`heavy-medium`** | `medium` | `60` | `8,192` | `5,734` | `24,576` | Multi-file engineering, standard debugging, technical analysis, code review |
| **`heavy-high`** | `high` | `75` | `12,288` | `8,602` | `20,480` | Architecture design, root-cause debugging, security review, cross-file verification |
| **`heavy-xhigh`** | `xhigh` | `90` | `20,480` | `14,336` | `12,288` | Hardest multi-hop root-cause traces, formal algorithms/proofs, critical audits *(slow `2–5 min/turn`; use selectively)* |

#### Minimal Wire Payload Example (`POST /v1/chat/completions`)

```json
{
  "model": "DeepSeek-V4.1-Flash",
  "messages": [{"role": "user", "content": "..."}],
  "reasoning_effort": "high",
  "thinking_token_budget": 12288,
  "max_tokens": 32768,
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 0,
  "min_p": 0.0,
  "presence_penalty": 0.0,
  "dry_multiplier": 1.0,
  "chat_template_kwargs": {
    "enable_thinking": true
  }
}
```

### Adapting This Pattern to Any Agent / Harness

- **Harnesses with native per-role request overrides:** Point every role at one `http://127.0.0.1:8000/v1` provider and attach each tier's `(reasoning_effort, thinking_token_budget)` pair directly to the role or tool call.
- **Harnesses that attach `extra_body` per named provider:** Define one provider alias per tier pointing to the same `http://127.0.0.1:8000/v1` endpoint (for example `local-heavy`, `local-heavy-low`, `local-heavy-high`, `local-heavy-xhigh`). If the harness resolves generic custom providers by **URL order**, list the orchestrator's default provider (`local-heavy`, budget `8192`) **first** so it matches before the other aliases.
- **Concurrency & latency budgeting:** Dual-R9700 Affinity is tuned for 1–2 concurrent heavy streams. Cap parallel heavy subagents at `<= 2`, set subagent timeouts to `>= 1200s`, and reserve `heavy-xhigh` for genuinely hard tasks so one long monologue does not serialize interactive work.
- **Prefix-cache hygiene:** Each named subagent tier keeps a constant index-0 `Reasoning Effort` header and its own system prompt, so `aff-pcache` stays hot independently per tier without invalidating the orchestrator's cached prefix.

### Reference Configuration: Hermes Agent (`model_map` Tiered Delegation)

The excerpt below configures **Hermes Agent** (with the `advanced-delegation` plugin) so the main orchestrator runs at **`medium` (`60`, `8,192` budget)** and dynamically selects **`heavy-low`**, **`heavy-medium`**, **`heavy-high`**, or **`heavy-xhigh`** per subagent task:

```yaml
model:
  base_url: http://127.0.0.1:8000/v1
  context_length: 262144
  default: DeepSeek-V4.1-Flash
  max_tokens: 32768
  provider: custom
  supports_vision: true
  temperature: 1.0
  top_p: 0.95
  top_k: 0
  min_p: 0.0
  presence_penalty: 0.0

providers:
  # IMPORTANT: keep local-heavy FIRST so provider: custom matches budget 8192 first.
  local-heavy:
    api_key: not-needed
    base_url: http://127.0.0.1:8000/v1
    context_length: 262144
    model: DeepSeek-V4.1-Flash
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 0.95
      top_k: 0
      min_p: 0.0
      presence_penalty: 0.0
      dry_multiplier: 1.0
      thinking_token_budget: 8192
  local-heavy-low:
    api_key: not-needed
    base_url: http://127.0.0.1:8000/v1
    context_length: 262144
    model: DeepSeek-V4.1-Flash
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 0.95
      top_k: 0
      min_p: 0.0
      presence_penalty: 0.0
      dry_multiplier: 1.0
      thinking_token_budget: 4096
  local-heavy-high:
    api_key: not-needed
    base_url: http://127.0.0.1:8000/v1
    context_length: 262144
    model: DeepSeek-V4.1-Flash
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 0.95
      top_k: 0
      min_p: 0.0
      presence_penalty: 0.0
      dry_multiplier: 1.0
      thinking_token_budget: 12288
  local-heavy-xhigh:
    api_key: not-needed
    base_url: http://127.0.0.1:8000/v1
    context_length: 262144
    model: DeepSeek-V4.1-Flash
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 0.95
      top_k: 0
      min_p: 0.0
      presence_penalty: 0.0
      dry_multiplier: 1.0
      thinking_token_budget: 20480

agent:
  reasoning_effort: medium
  image_input_mode: native
  local_stream_stale_timeout: 900
  gateway_timeout: 1800

compression:
  enabled: true
  threshold: 0.85

delegation:
  backend: model_map
  model: DeepSeek-V4.1-Flash
  context_length: 262144
  reasoning_effort: medium
  child_timeout_seconds: 1200
  max_concurrent_children: 2
  backends:
    model_map:
      options:
        # Ordered cheapest -> strongest for model_map routing.
        - name: heavy-low
          description: "Fast DS-V4.1-Flash (effort 50, thinking_token_budget 4096 / soft-close 2867): quick heavy tasks, straightforward code edits, large-context (>60k) summaries, or vision queries on 262k ctx."
          provider: local-heavy-low
          model: DeepSeek-V4.1-Flash
          reasoning_effort: low
        - name: heavy-medium
          description: "Standard DS-V4.1-Flash (effort 60, thinking_token_budget 8192 / soft-close 5734): multi-file engineering, debugging, analysis, and code review on 262k ctx."
          provider: local-heavy
          model: DeepSeek-V4.1-Flash
          reasoning_effort: medium
        - name: heavy-high
          description: "Deep DS-V4.1-Flash (effort 75, thinking_token_budget 12288 / soft-close 8602): hard reasoning, architecture, root-cause debugging, security review, and cross-file verification on 262k ctx."
          provider: local-heavy-high
          model: DeepSeek-V4.1-Flash
          reasoning_effort: high
        - name: heavy-xhigh
          description: "Exhaustive DS-V4.1-Flash (effort 90, thinking_token_budget 20480 / soft-close 14336): hardest multi-hop root-cause traces, formal algorithms/proofs, and critical audits (slow 2-5 min/turn; use selectively)."
          provider: local-heavy-xhigh
          model: DeepSeek-V4.1-Flash
          reasoning_effort: xhigh
```

> **Hermes-specific gotchas:**
> 1. **Provider ordering:** Keep `local-heavy` **before** `local-heavy-low`, `local-heavy-high`, and `local-heavy-xhigh` under `providers:`. When `model.provider` is `custom`, Hermes picks the first entry matching `base_url` and `model` to attach `extra_body`.
> 2. **No `reasoning_effort` inside `extra_body`:** Leave `reasoning_effort` out of every `providers.<name>.extra_body` block so top-level `agent.reasoning_effort` (`medium`) and each `model_map` option's `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) are sent verbatim on the wire.

---

## Release Highlights (`v4.3` → `v6.17.0`)

- **[`v6.17.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.17.0)** (`a1d82c3`, feature `1e7af26` — `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.17.0`, `sha256:2dec39508b15e735d20eae15c09e24d17ff22e85ff3cdd7adbdcefd36d3b8c13` — **backward-compatible with all `Blackfrost`, `1214`, `1017` & `0925` artifacts**):
  - **Upstream Audit (`Loom`, `Gufo v0.44.0`, `Lemonade`, `antirez/ds4`):** Implements 10 verified default-ON optimizations across two ablation passes (`AFF_HIP_SPIN_SYNC=2`, `AFF_ROUTER_PRELOAD_MT=1`, `AFF_ROUTER_PREFILL_16T=1`, `AFF_MOE_SCATTER_K6=1`, `AFF_SKIP_L39_NONLOGIT=1`, `AFF_ENGRAM_DEC_STEAL=1`, `AFF_PCACHE_STRIDE_DEFER=1`, `AFF_PCACHE_STRIDE_BLOCKS=256`, decode-only `AFF_OVERLAP_SHEXP=2` + `AFF_ROUTER_PRE_SHEXP=2`) plus 3 always-on fixes (SSE error `[DONE]` removal, bitmask `logit_order_ok`, HIP Graph V2 `aff_sp_scratch_epoch()`). Keeps `AFF_MXFP4_BF8_SCALE_FOLD=0` opt-in (`100.00%` top-1 agree with Pass-2 `mxfp4_bf8_lut`, `+1.5%` `ms/vt`).
  - **Canonical 5-Arm Gains & Gates (`performance` gov, `0` `hipError`):** **`4p_agg` improved on 5/5 arms (`+0.1%..+2.9%`)** and **cold `l64k pp1` jumped `+7.5%..+10.2%` on 5/5 arms (`2,905–2,935 tok/s`)**. Live `:8000` `bf-q2 CKPT=0` hits **`67.28` `l16k tg2` (`+11.8%`)**, **`46.40` `ce tg2` (`+6.9%`)**, **`24.32 ms/vt` (`-3.1%`)**, and **`0.13%` idle CPU**; `mix CKPT=1` hits **`2,934` `l64k pp1` / `20.00` `4p`**. Passes `audit_cpu_isa` (`0/12`), `audit_elf` (`58,767` kernels, `0` spills/`flash2`), **`21/21` CTests (`92.43 s`)**, `aff-gpucheck` (`2.183e-07`), `--kl-eval` (`99.95% / 100.00% / 100.00%` top-1 agree), and live E2E (`vision 1.27/0.50 s`). See [`docs/v6.17.0-loom-gufo-ds4-optimizations.md`](docs/v6.17.0-loom-gufo-ds4-optimizations.md).

- **[`v6.16.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.16.0)** (`e133a08`, runtime `bb24369` — `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.16.0`, `sha256:c714d7fd2f35d315189f5a370b4cd2509a62138a03766e98d9a32aa3b2ebe902` — **backward-compatible with all `Blackfrost`, `1214`, `1017` & `0925` artifacts**):
  - **Regression Forensics & Real Bug Fixes:** Proven `v6.15.0` SVG regressions stemmed from `AFF_PCACHE_THINK_CKPT` typo (`CKPT=0` ran `CKPT=1`), missing `engram` NUMA-1 warm wait (`l4k pp1` `195–457` → `1,214–1,235`), and Dec 18 Ubuntu 26.04.1 / Linux `7.0` upgrade resetting `scaling_governor` to `powersave` (restored to `performance` on `96/96` CPUs). Fixed Phase-1 `ev_moe_done` SDMA collisions (`AFF_LOAN_ATTN_POST_P2=1`) and pageable zero-init `snapshot_roll()` (`AFF_PCACHE_PINNED_ROLL=1`, reusable HIP-pinned `RollBuf`).
  - **Coalesced WHT6 Scales, Single-Stage LDS & `--kl-eval` Parity Catch:** Added `AFF_TP_WHT6_COAL_SCALES=1` and `AFF_TP_WHT6_STAGES1_LDS=1` (`src/gpu/tp_allreduce.hip`), moved `next_eng_*` into `ModelScratch`, and routed hugepage pretouch threads to `pretouch_numa_node`. Pre-release bisection (`Probe F`) caught `AFF_KV_COMMIT_FAST_SUM=1` flipping a 1-ULP FP8R boundary at `pos=55` (`+0.003544` PPL drift); reverted to opt-in default-OFF (`bb24369`), restoring **`99.95% / 100.00% / 100.00%` top-1 agreement** vs `v6.15.0`.
  - **Canonical `performance`-Governor Results & Gates (`0` `hipError`):** **`1214-v2 q2 CKPT=1`** hits **`66.97` `l64k tg2` (all-time record, `+53.1%` vs Radiance `v2.11.0`)**, **`63.27` `l16k tg2`**, **`53.12` `l4k tg2`**, `524,875.6` `l64k pp2`, and **`23.53 agg` `4p` (`43.52 s`)**; **`Blackfrost bf-q2 CKPT=0`** hits **`63.63` `l4k` / `60.18` `l16k` / `58.47` `l64k` / `34.59 s` `suite_c`** (`283` blk); **`1214-v2 mxfp4mix CKPT=1`** hits **`44.39` `l16k` / `42.57` `l64k` / `27,574.2` `p4k pp2` (`+36%`)**. Passes `audit_cpu_isa` (`0`/12), `audit_elf` (`58,263` kernels, `0` spills/`flash2`, `b96=86`), **`20/20` CTests (`94.44 s`)**, `aff-gpucheck` (`2.183e-07`), and live `:8000` E2E (`resident=3725`, Elastic `3690->1736->3679`). See [`docs/v6.16.0-regression-recovery-and-holistic-opt.md`](docs/v6.16.0-regression-recovery-and-holistic-opt.md).

- **[`v6.15.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.15.0)** (`ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.15.0` — **promotes `Blackfrost-1214-DERISKED` (`model-bf-1214.aff`) as `:8000` default; backward-compatible with all `Blackfrost`, `1214`, `1017` & `0925` artifacts**):
  - **Radiance `v2.11.0` `CG=8` WHT6 Allreduce (`AFF_TP_WHT6_CG8=1`):** Templated `tp_ar_wht6_staged_kernel<CacheStage, CG>` for 8-subgroup `CG=8` (`384 B`/chunk, `kWaveCache=4`) in `src/gpu/tp_allreduce.hip`. Pass-2 isolation proved `CG=8` cleanly lifts `1214-v2 q2` (`CKPT=0`, `p2_cg8_full`) to **`70.21` `l16k tg2` (`+35.4%`)**, **`68.46` `l64k tg2` (`+9.0%`)**, and **`43.55 s` (`23.51 agg`) `4p suite_c`** (`v6.15.0 CKPT=1` **`63.98` `l64k tg2`**).
  - **`AFF_MXFP4_PREFILL_V2=1`, 4-Bucket EMA, Skipped Draft MoE Event, Fused Markov Zeroing & `sampler_gpu` Fix:** Skips dead tail 16-token sub-tiles in wide `NT >= 2` MXFP4 prefill (`+23.4%` `l16k`, `+1.9%` `p4k pp1`), adds 4 context buckets in `spec_decode.rs` (`<8K/8-32K/32-128K/>=128K`), skips `ev_moe_done` on draft steps, fuses `*own = 0ull` on 1-card Markov combine, removes Mutex locking in `server_mode.rs` SSE emit (`Rc<RefCell>` + UTF-8 fast-path), and fixes `sampler_gpu.hip` non-compacted `!(p > 0.0f)` filtering.
  - **`Blackfrost-1214-DERISKED` Default (`model-bf-1214.aff`) & Radiance `v2.11.0` Head-to-Head:** Assembled via `aff-quantize --experts-from` (authentic `925` dense tensors, `aff-fp8check 4.16e-6`, `0` routed-expert diffs). Hits **`22/24 (91.67%)` `high`-thinking** (`0` refusals, **`800.76 s`**, **`2,746.6` `l64k pp1`**, **`65.36` `l16k` / `64.56` `l4k` / `62.52` `l64k` `tg2`**), outperforming separate **`StillDeadcode/radiance v2.11.0`** (`bakon3` `265.38 GiB` `.rad`: `20/24 = 83.33%`, `3` budget-exhausted failures, `1,212.3` `l64k pp1`, `43.75` `l64k tg2`, `1,449.76 s`). Verified with **`148/148` Rust tests (`48` suites)**, `0` AVX leaks (`12` targets), **`58,036` ELF kernels (`0` spills/`flash2`)**, **`20/20` Container CTests**, `aff-gpucheck` `2.183e-07`, and `0` `hipError`. See [`docs/v6.15.0-holistic-and-radiance-comparison.md`](docs/v6.15.0-holistic-and-radiance-comparison.md).

- **[`v6.14.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.14.0)** (`ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.14.0` — **backward-compatible with all `1214`, `1017` & `0925` artifacts**):
  - **Rollback of Regressive `v6.13.0` Kernel Defaults (`4a/4b/3` -> `0`):** Restores `AFF_SHEXP_FUSE_GU_SWIGLU=0` (128-WG `batch_gemm_fp8_multi_hip`), `AFF_IDX_TOPK_V3=0` (templates `idx_topk*_tie_kernel<bool V3>` so V2 uses **4 KiB LDS** instead of `8 KiB`), and `AFF_HC_EXPAND_LDS=0` + `__restrict__`.
  - **Coalesced Opt 2 (`AFF_DSPARK_MAPPED_INPUT=1`, `AFF_DSPARK_ENGRAM_OVERLAP=1`):** Rewrote `batch_hc_seed_draft_mapped_kernel` with coalesced 16-byte `uint4` loads into `s_row0[272]`, eliminated per-block `EngramRow0Prestage` heap allocations (`std::mem::take`), and lowered Engram decode MT threshold (`rem >= 4`), dropping `suite_c` latency by `-4.2 ms/blk` (`39.26 -> 38.84 s`).
  - **`vram_loan` Turbo, `AFF_LOAN_ATTN_WINDOW=1`, `AFF_PERSIST_SPEC_EMA=1` & Hysteresis `1.6/3.0`:** Enables `AFF_LOAN_COLD_BURST=1` (`stride=2`, `admit=4`, `max=128`), decouples loan eviction (`1.35 / 1.5`, `stride=16`, `batch=2`), hides loan SDMA in the Attention window, scopes GPU-0 `b_q` ViT reclaim, and guards `ViT::load` `advise_willneed` to `<=2` shards. Cuts 11-prompt mean step latency **`-13.8%` (`148.3 -> 127.9 ms/blk`)** and recovers **`61.91` `l64k tg2` / `59.08` `l4k tg2` / `26.03 agg` (`39.34 s`) `suite_c`** on `1214-v2 CKPT=1`, plus **`52.58` `l64k tg2` (`+12.9%` vs `v6.10.0`)** on `1017-q2` and **`5,042.4 / 399,473.3` `pp2`** on `1017-mxfp4mix` (`0` `hipError`, `1.9636` PPL, `20/20` CTests). See [`docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md`](docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md).

- **[`v6.13.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.13.0)** (`fb3342b`, Basalt Optimizations 1–4 Default-ON — `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.13.0`, `sha256:98e9c102ea03d3c503e1f9ca1b8eeb08f17355ddb6306d7e483f875c8e736d1d` — **backward-compatible with all `1214`, `1017` & `0925` artifacts**):
  - **Opt 1 — Zero-VRAM Pure `gfx1201` Wave32 WMMA GPU ViT (`AFF_VIT_GPU=1`):** Moves 32-layer BF16 ViT + aligner onto GPU 0 (`src/gpu/vit_gpu.{h,hip}`) by borrowing idle prefill `b_q` via `DenseGpu::vit_scratch_view` (`159.25 MiB` max scratch at `96×96`, `2 × 25 MiB` pinned staging, `SafeTensorsFile::advise_willneed`). Leaves `resident_experts` untouched at `3,621`, cuts live uncached `560×518` (197 tokens) ViT encode from `5,788.5 ms` (`10.031 s` wall) to **`1,051.0 ms` (`4.195 s` wall, `5.51×` faster ViT, `-58.2%` E2E)**, and runs `546×546` in **`224.1 ms`** (`208.51–223.29 ms` warm kernel in `test_vit_gpu`; `4.4–5.4 ms` SHA-256 cache hits; `rel_l2 <= 1.60e-4`).
  - **Opt 2 — Mapped DSpark Input & Row-0 Engram Overlap (`AFF_DSPARK_MAPPED_INPUT=1`, `AFF_DSPARK_ENGRAM_OVERLAP=1`, `AFF_UVA_EMBED_MIN_LIVE=64`):** Uses coherent host-mapped `DraftMappedStagePod` (`batch_hc_seed_draft_mapped_hip`) and non-mutating `EngramTables::peek_single` / `prepare_engram_row0` to overlap row-0 Engram gather with DSpark seeding, cutting TTFT on all 4 `suite_c` prompts live (`-1.7%` to `-13.2%`). Restored `AFF_UVA_EMBED_MIN_LIVE=64` in Pass-2 after Pass-1 showed `MIN_LIVE=1` regressed `l64k tg2` (`38.52 -> 33.89`).
  - **Opt 3 — Two-Pass Coarse+Fine In-LDS Indexer Top-K V3 (`AFF_IDX_TOPK_V3=1`):** Coarse 11-bit histogram + in-LDS boundary refinement (`kTieCap=1024`, `kTieStride=2049`, `8196 B/tok`; V2 fallback >1024) in `src/gpu/indexer_gpu.{h,hip}` with bit-exact parity (`memcmp == 0`) and `-6.4%` single-tok kernel latency (`0.656 -> 0.614 ms`).
  - **Opt 4 — Fused Shared-Expert `GU+SwiGLU+FP8` & LDS `hc_expand` (`AFF_SHEXP_FUSE_GU_SWIGLU=1`, `AFF_HC_EXPAND_LDS=1`):** Enables `batch_gemm_fp8_gu_swiglu_quant_hip` across sync/async `DenseGpu::batch_shexp` paths and `batch_hc_expand_reg_vec4_lds_kernel` by default, lifting live `code_edit tg2` **`+9.9%` (`34.32 -> 37.71`)** and restoring `l16k pp1` **`+26.8%` (`1,810.7 -> 2,295.3`)** while holding **`1.9636` `--kl-eval` PPL**. Verified across all 19 Cargo workspace crates, `0` AVX leaks (`12` targets), `0` ELF spills/`flash2` violations (`4` targets), **`20/20` container CTests (`98.54 s`)**, `aff-gpucheck --dq` (`988` matrices, `2.183e-07`), and `0` `hipError`. See [`docs/v6.13.0-basalt-optimizations-benchmark.md`](docs/v6.13.0-basalt-optimizations-benchmark.md).

- **[`v6.12.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.12.0)** (ViT SHA-256 LRU Cache, Vision-Aware Prefix Cache, Literal Control-Token Guard, Placement Hysteresis & Native `1214-v2` — `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.12.0` — **backward-compatible with all `1214`, `1017` & `0925` artifacts**):
  - **ViT SHA-256 LRU Cache (`VitEmbedCache`, `AFF_VIT_CACHE_CAP=64`):** Caches normalized ViT outputs by raw image SHA-256 (`crates/aff-cli/src/server_mode.rs`, `crates/aff-pcache/src/lib.rs::sha256_bytes`), cutting repeated image encodes from `7,185.6 ms` to **`0.0 ms` (`1 cached`)** on `:8000` E2E.
  - **Vision-Aware Prefix Caching (`build_pcache_ids`):** Tags image-span tokens uniquely (`0x8000_0000`) and lifts `first.start.min(n_pre)` / `pv_count == 0` publish guards so prefix restoration and checkpointing span **past images** (`1,487/1,499` tokens restored past image, Turn 2 `15.91 s -> 0.94 s`, **`16.9×` speedup**).
  - **Literal User/Tool Control-Token Guard (`AFF_LITERAL_USER_TOKENS=1`):** Uses `Tokenizer::encode_literal` and `SegmentKind::{Delim, Literal}` (`crates/aff-tokenizer`, `crates/aff-chat`) so untrusted user/tool strings (`<｜User｜>`, `<｜Assistant｜>`, `<|dsml|>`) cannot hijack roles or tool calls (`finish=stop` verified live).
  - **Placement Hysteresis (`2.2 / 4.5`) & Native `1214-v2` (`model-uc-1214.aff`, `191.32 GiB`):** Cuts re-promotion thrash from `97%` to `59–62%`, and re-quantizes `1214` with native GPU calibration (`512×512 = 262,144` tokens at `166.0 tok/s`) to **`1.963556` `--kl-eval` PPL** (`-0.90%` vs `1214-v1` `1.981312` and `-0.90%` vs `1214 mxfp4mix` `1.981472`), **`49.30` `l16k tg2` (`+28.7%` vs `v1`)**, **`44.08` `l64k tg2` (`+7.9%` vs `v1`)**, and **`12/12` `reasoning_effort="high"`** in `274.1 s` (vs `1017-MoonMath` `12/12` in `290.5 s`, `-17.0%` reasoning tokens). Verified `143/143` Cargo tests (`48` suites), `0` AVX leaks (`9` targets), `6/6` CPU (`0.10 s`) + `19/19` GPU+CPU CTests (`86.95 s`), `57,419` ELF (`0` spills/`0` flash2), `aff-gpucheck --dq` (`988` matrices, `2.183e-07`), and `0` `hipError`. See [`docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md`](docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md).

- **[`v6.11.1`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.1)** (Multi-Image `role == "tool"` Vision, `pos0` Alignment & Remove `--repeat-penalty 1.1` — `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.11.1` — **no weight changes from `v6.11.0`**): Fixes `crates/aff-server/src/json.rs`, `crates/aff-cli/src/server_mode.rs`, and `crates/aff-engine/src/prefill.rs` so `image_url` attachments inside `role == "tool"` messages (single or multi-image, including prefix-cached turns where `s.pos > 0`) encode and align properly without polluting prefix cache writes, honors explicit request `"repeat_penalty": 1.0`, and drops `--repeat-penalty 1.1 --repeat-last-n 96` from `deploy/run.sh` and `deploy/deepseek-v41-affinity.service` while keeping `--dry-delta 40` (verified `138/138` Cargo release tests across `48` suites).

- **[`v6.11.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.11.0)** (`DeepSeek-V4.1-Flash-1214-UNCENSORED` & Index-Aware `34`-Shard DeepSeek ViT Loader — `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.11.0` — **backward-compatible with all `1017` artifacts**): Fixes `ViT::load()` (`crates/aff-vision/src/vit.rs`) with 3-tier resolution (`vision.safetensors` → `model.safetensors.index.json` filtered strictly to the `266` ViT tensors → legacy `00001`/`00002` fallback), allowing `1214` (where `vision.blocks.0..31` span shards `00003..00034`) to serve native vision directly without canonical shard copies or mapping Engram shards `00047`/`00048`. Parameterizes [`deploy/run.sh`](deploy/run.sh) (`MODEL_PROFILE=1214-q2|1214-mxfp4mix|1017-mxfp4mix|1017-q2`) and benchmarks `1214` `q2p875q4` (`model-uc-1214.aff`, `191.32 GiB`) vs `mxfp4mix` (`model-uc-1214-mxfp4mix.aff`, `213.72 GiB`), proving `1214 q2p875q4` wins both `--kl-eval` perplexity (`1.981312` vs `1.981472`) and speed (`40.84` `l64k tg2`, `38.32` `l16k tg2`, `37.21` `l4k tg2`, `2,558.7` `l64k pp1`, `44.20 s` DSpark, `71.3 s` boot) while passing `137/137` Cargo, `6/6` CPU (`0.12 s`), `19/19` GPU+CPU CTests (`89.47 s`), `57,419` ELF (`0` spills), `0` AVX leaks (`12` targets), `aff-vitcheck` (`1214` & `1017`), `aff-gpucheck --dq` (`988` matrices, `2.183e-07`), E2E PNG vision, tool calling, elastic `/v1/vram`, and `0` `hipError`. See [`docs/v6.11.0-deepseek-1214-vision-benchmark.md`](docs/v6.11.0-deepseek-1214-vision-benchmark.md).

- **[`v6.10.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.10.0)** (`29c8c6d`, Dual-PCIe3 SDMA Fast Startup, Decode-Only Fused GU+SwiGLU, MXFP4 PS V2 & `gfx1201` Track C — `ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.10.0`, `sha256:dd954ddad0efb4ca3849c0f46c9224af8e4b0b5823731d2914b547a1f362f082` — **no weight re-download from `v6.6.0`–`v6.9.0`**): Pairs 20 Hz GPU power profiling (`134.7–157.0 W`, `9.5–11.9%` GDDR6 `mem_busy`) and `AFF_TRACE` (`74.6%` device time in PCIe3 `x_gu + x_down`) with three rounds of hardware ablations (`15` active defaults, `12` opt-in `=0` gates). Cuts cold boot **`-23.6%`** on `mxfp4mix` (`102.701 s -> 78.513 s`, **`1.77 s` dual-PCIe3 SDMA slab upload `~8.3×` faster**, `44T` NUMA-0 THP `20.94 s`, `24T` NUMA-1 Engram `42.72 s`), `-19.8%` on `ckpt` (`83.658 s`), and `-16.3%` on `q2` (`77.694 s`). Sets an **all-time cold-cache `mxfp4mix` `l4k tg2` record (`43.58 tok/s` `+9.64%`, beating `v6.9.0` warm `★43.48`)**, surges `p4k tg2` (**`20.88` `+31.49%` `mxfp4mix`**, **`22.88` `+22.22%` `q2` record**), sets a **`CKPT=1` `l16k tg2` record (`43.90★` `+1.71%` vs `v6.9.0`, `+10.66%` vs `v6.7.0`)**, cuts `q2` per-block decode `-7.4%..-14.2% ms/blk` (`l64k` `2,656.0 pp1`), lowers `--kl-eval` PPL to **`1.969280`** (`-0.000443` NLL vs `v6.9.0`), and passes **`135/135` Cargo**, `6/6` CPU (`0.10 s`), **`19/19` GPU+CPU CTests (`104.35 s`)**, `57,419` ELF (`0` spills), `0` AVX leaks (`12` targets), **`N0=100% / N1=100%`**, elastic `3,237 == 3,237` (`3,372` live `:8000`), `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, and `0` `hipError`. See [`docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md`](docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md).

- **[`v6.9.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.9.0)** (`e4fd19a`, ROCm CLR Bypass, Direct Coherent Signal Drain, DSpark HIP Graph V2 & Staged LM-Head WMMA — **no weight re-download from `v6.6.0`–`v6.8.0`**): Audits `71` ROCm APIs (`1,517` callsites) and `9` `amdkfd`/CWSR mechanisms across 6 peer engines (`Lucebox`, `Strata`, `SmallTide`, `Project Maya`, `paiton-vllm-plugin`, `Radiance` / `radiance-r9700-qwen4`) to set an all-time **`q2p875q4` `suite_c` record (`39.28 s` `-2.22%`, `26.61` `mean_tg_stream` / `26.07` agg, `75.64%` acc, `316` blk `-6.78%`, `json_schema` `30.79 tok/s`)** and **`q2` decode records (`l16k` `47.86` `tg1` `+12.72%` / `55.76` `tg2`, `l64k` `51.78` `tg2`, `l4k` `51.70` `tg2` `+4.11%`)**, while lifting selective **`mxfp4mix`** (`l16k tg2` **`42.29` `+15.07%`**, `l64k tg1/tg2` **`43.92 / 44.19` `+12.01% / +4.30%`**, standalone **`suite_c` `46.27 s` `-2.71%` / `75.73%` acc `+3.66 pp` / `json_schema` `99.0%`**, warm `ckpt=1` **`p4k pp2` `24,366.2` `+24.33%`**) via 12 default-ON optimizations (`AFF_FAST_HIP_DISPATCH=1`, `AFF_DIRECT_SIGNAL_DRAIN=1` CWSR-safe `150 µs` host pause, `AFF_FAST_MEMSET_P2P=1` 1-BO P2P consolidation + `p2p_route_done_token()` BAR stores, `AFF_STAGE_KICK=1`, `AFF_DSPARK_HIP_GRAPH_V2=1` `-2.45%` probe, `AFF_MXFP4_DEINTERLEAVE=1` `-50%` `v_perm_b32`, `AFF_LMHEAD_STAGED_WMMA=1` `12,800 B` LDS BF16 WMMA, `AFF_FLASH_DECODE_WAVES=1`, `AFF_RENDER_TOKEN_CACHE=1`, `AFF_SAM_PROGRESSION=1` canonical `DigitVocabTable`, `AFF_SPEC_QUAD_INIT=1` + monotonic `surv_ema` restore, `AFF_KFD_PREFLIGHT=1`). Locks 5 ablated candidates opt-in `=0` (`AFF_DEBUG_HIP_LAUNCH=0`, `AFF_FLASH_PREFILL_WAVES=0`, `AFF_TP_AR_WHT6=0`, `AFF_HCN_V41_SINGLE_LAUNCH=0`, `AFF_DRAFT_CONF_STOP=0`), holds **`1.970152` `--kl-eval` PPL (`median_top64_kl = 0.000000`, `99.66%` top-1 vs `v6.8.0`)**, and passes **`134/134` Cargo (`48` runners)**, `6/6` CPU (`0.12 s`), **`19/19` GPU+CPU CTests (`147.29 s`)**, `50,869` ELF (`0` spills), `0` AVX leaks (`12` targets), **`N0=100%` / `N1=100%`**, elastic `3,256 == 3,256` (`3,315`), `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, and `0` `hipError`. See [`docs/v6.9.0-rocm-bypass-r9700-benchmark.md`](docs/v6.9.0-rocm-bypass-r9700-benchmark.md).

- **[`v6.8.0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/releases/tag/v6.8.0)** (`31ec324`, Holistic Prefill/Decode Speedup — **no weight re-download from `v6.6.0`/`v6.7.0`**): Sets all-time records across both **`q2p875q4`** (`l64k` **`2,654.9 / 5,449.2` `+14.26% / +7.10%`**, `tg2` **`51.23` `+18.45%`**, `l16k` **`2,427.9 / 2,502.6` & `54.98` `tg2` `+17.88%`**, `code_edit` **`1,582.4 / 1,706.1` & `48.76` `tg2`**, `suite_c` **`40.17 s` / `26.10 tok/s` stream / `73.97%` acc**) and selective **`mxfp4mix`** (`l64k` **`2,501.0 / 5,124.5` release**, warm `ckpt=1` `pp2` **`45,611.7` `l4k` `+42.18%` / `139,857.0` `l16k` `+14.75%` + `44.52` `tg2` `+12.23%`**, `p4k tg2` `19.59` `+22.06%`, paired **`suite_c` `46.05 s` / `76.26%` acc / `-12.29%` blk**; `47.56 s` release) via 8 default-ON optimizations (`AFF_MOE_WIDE_SLOT_MAJOR=1` slot-major `[taken][dim]` `uint4` epilogue + `expert_scatter_slots_wide_slot_major_kernel` eliminating `25x` sector amplification, `AFF_SPEC_COST_RECOVERY_V2=1` DSpark cost-model recovery v2, `kEMxPitch=64` `<2,2>` XOR LDS swizzle, `AFF_SWIGLU_NARROW_TOK=1`, `AFF_IDX_DEC_V2=1`, `AFF_SMALL_M_LIVE=1`, `AFF_ENGRAM_BF16_P2P=1` `nt >= 2`, and `AFF_LOAN_PER_CLASS_CAND=1` / `AFF_LOAN_PAIR_SYMMETRIC=1` TP=2 pairing). Locks 9 dual-R9700-ablated candidates opt-in `=0` (`+34.1%` paired recovery), holds **`1.969857` `--kl-eval` PPL (`95.58%` top-1 vs `v6.7.0`)**, and passes **`124/124` Cargo (`48` runners)**, `6/6` CPU (`0.10 s`), **`19/19` GPU+CPU CTests (`74.53 s`)**, `44,760` ELF (`0` spills), `0` AVX leaks (`12` targets), **`N0=100%` / `N1=100%`**, elastic `3,265 == 3,265` (`3,321` resident), `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, and `0` `hipError`. See [`docs/v6.8.0-holistic-speedup-benchmark.md`](docs/v6.8.0-holistic-speedup-benchmark.md).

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
| CPU | **2 × Intel Xeon Platinum 8160** (Skylake-SP), 48 cores / 96 threads total (`--cpuset-cpus=0-95`: NUMA Node 0 expert pool + NUMA Node 1 `PackedThp` Engram) |
| Host RAM | **754 GiB DDR4** across 2 NUMA nodes (`376.6 GiB` Node 0 + `377.9 GiB` Node 1) |
| PCIe Interconnect | GPUs negotiate **Gen5 ×16**, host/peer uplinks run at **2 × independent Gen3 ×16 (8.0 GT/s, `~13.8 GB/s/card`)** on NUMA Node 0 |
| Host OS | **Ubuntu 26.04.1 LTS** (Resolute Raccoon), kernel `7.0.0-48-generic`, `96/96` CPUs at `performance` governor |
| Container Base | **ROCm `10.1.0-full`** (`docker.io/rocm/dev-ubuntu-24.04:10.1.0-full`, `gfx1201`) + **Rust `1.99.0`** (`--profile minimal`) |
| Image Tag | `deepseek-affinity:v6.17.0` (`ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.17.0` / `:latest`, `sha256:2dec39508b15e735d20eae15c09e24d17ff22e85ff3cdd7adbdcefd36d3b8c13`) |
| Serving Topology | Direct OpenAI-compatible HTTP/SSE container on `:8000` (`GET /health`, Elastic `POST /v1/vram`, optional `aff-proxy` local reverse proxy) |

### DeepSeek-V4.1-Flash Memory & Placement Architecture

DeepSeek-V4.1-Flash uses 40 layers, 384 routed experts (top-6 active per token), `hidden_size = 5120`, and `vocab_size = 129,280`. Current `v6.17.0` builds default to **`Blackfrost-1214-DERISKED`** (`model-bf-1214.aff`, `191.32 GiB`, `2.875 bpw` `q2p875q4`, `1.9678` `--kl-eval` PPL) and also support **`1214-UNCENSORED`** (`1214-v2` `model-uc-1214.aff`, `191.32 GiB`, `1.9636` PPL; selective `mxfp4mix` `model-uc-1214-mxfp4mix.aff`, `213.72 GiB`, `4.25 bpw` `AFF_MXFP4` on `L24–30,32` + `down` of `L15,20,23,31,33,37,39`, `1.9666` PPL) plus backward-compatible `1017-MoonMath` and `0925` containers without engine changes. Because routed experts exceed 64 GiB aggregate VRAM, Affinity splits weights across dual-GPU GDDR6, NUMA Node 0 `2 MiB` THP host RAM, NUMA Node 1 `2 MiB` THP `PackedThp` Engram slabs, and persistent NVMe prefix caches:

| Subsystem | Placement / Backing | Measured Footprint (`v6.17.0` `a1d82c3` Live Ledger) |
|---|---|---|
| **Dense Weights** | TP=2 sharded across both GPUs (`AFF_DENSE_WEIGHT_SLAB=1`, `69` chunks, `2,553.8 / 2,586.0 MiB` slab/card; `AFF_ROUTER_RANK=split`, `AFF_ENGRAM_TP_SHARD=1`, `AFF_TP_WHT6_CG8=1`, shared `fp8_g128` LM head, single-BO consolidated finegrained P2P flags) | **`4,030 / 3,998 MiB`** GPU0/GPU1 (`506` tensors, `8.34 GiB` in `5.2 s`) |
| **Routed MoE Experts (GPU)** | 2-way shards (`6.08 MiB/shard` on `q2`, `3` size classes on `mxfp4mix`), demand placement (`32` shadow slots, `--placement-hysteresis 1.6 --placement-min-gain 3.0`, `0.00 GiB` D2H), multi-class **`AFF_VRAM_LOAN=1`** + `AFF_LOAN_COLD_BURST=1` + `AFF_LOAN_ATTN_WINDOW=1` + `AFF_LOAN_ATTN_POST_P2=1` (`464` slots / `1,410.2 MiB/card` on `q2`; `406` slots / `1,406.9 MiB/card` on `mxfp4mix`), `--vram-elastic` `512 MiB` `VirtualSpan` segments, and batched dual-PCIe3 SDMA slab upload (`AFF_FAST_STARTUP=1`, **`1.76 s`**) | **`bf-q2` / `1214-v2 q2`: `3,725` at load (`3,690` sym + `35` Card-1 bonus `212.8 MiB`, `22,628 / 22,842 MiB`) + `464` loan = `4,189` decode experts** (`3,679 + 23 = 3,702` post-elastic regrow) · **`mxfp4mix`: `3,500` (`3,466+34`) + `406` loan = `3,906`** |
| **Routed MoE Experts (Host Pool)** | Immutable zero-D2H `2 MiB` THP host pool (`AFF_POOL_FULL=1`, `AFF_FAST_STARTUP=1` `44`-thread NUMA-0 hugepage populate in `27.94 s` / `32.0 s` `6.13 GB/s`, `--cap-add SYS_NICE` -> `MPOL_PREFERRED` Node 0), unmasked `AFF_HYBRID_CU_FRAC=1.0` (`32/32` WGPs, `6` KFD queues) | **`bf-q2` / `1214-v2 q2`: `15,360` experts in `182.36 GiB` RAM (`100.0%` Node 0, `100%` `2 MiB` pages)** · **`mxfp4mix`: `204.7 GiB` (`100.0%` Node 0)**, `0` SSD tier |
| **DSpark Speculative Drafter** | 3 stages, block width 5, taps `[37, 38, 39]`, `384/384` draft experts resident (`1.5 s`, `4.56 GiB`); `mtp_main_proj` col-sharded, `mtp_markov_w1` UVA host (`63.1 MiB`), `mtp_markov_w2` `fp8_g128` (`16.0 MiB/shard`), `AFF_DSPARK_HIP_GRAPH_V2=1` (+ `aff_sp_scratch_epoch()`), `AFF_DSPARK_MAPPED_INPUT=1`, `AFF_DSPARK_ENGRAM_OVERLAP=1`, `AFF_LMHEAD_PS_V2=1`, `AFF_SPEC_FINE_BUCKETS=1`, `AFF_SKIP_DRAFT_MOE_EVT=1` | `286 / 318 MiB` dense + `2,336 / 2,336 MiB` draft expert slab + `2 / 2 MiB` draft arena |
| **KV Cache & Prefill Arena** | Virtual span `327,680` positions reserved / `262,144` backed (`0.66 GiB`, `128` raw/layer); `--prefill-chunk-size 8192` default (`1.54 GiB/card`, `196 KiB/tok`); isolated decode arenas + `AFF_VRAM_LOAN=1` reclaim + `W8A8` comp/idx (`AFF_IDX_NT_SCORE=1`, `AFF_KV_COMMIT_FAST_SUM=0` exact RMS) | **`340 / 340 MiB`** KV + **`1,704 / 1,704 MiB`** `c8192` prefill arena + **`134 / 134 MiB`** comp/idx |
| **Engram Tables & GPU ViT** | **`32`-layer BF16 DeepSeek ViT on GPU 0 (`AFF_VIT_GPU=1`)** borrowing idle prefill `b_q` (`159.25 MiB` max scratch at `96×96`, **`0` permanent VRAM**; `34`-shard index-aware or `925.6 MiB` `vision.safetensors`; SHA-256 LRU `AFF_VIT_CACHE_CAP=64` `0.0 ms` hits; `217.9 ms` `546×546` / `970.6 ms` `560×518` uncached; vision-aware prefix cache) + **`188.83 GiB` `PackedThp` Engram (`AFF_ENGRAM_THP_PACK=1`)** `[256 B E4M3 \| 8 B E8M0]` anonymous `2 MiB` THP bound to NUMA Node 1 (`MPOL_BIND`, `24`-thread background warm in **`39.94 s`**, `AFF_ENGRAM_DEC_STEAL=1`, auto-fallback to page-cache mmap if `< 48 GiB` RAM headroom) | **`0 MiB` permanent ViT VRAM · `188.83 GiB` Engram (`100.0%` Node 1, `0` legacy file mmap)** |
| **Persistent Prefix Cache** | Multi-slot NVMe state-only delta checkpoints (`AFF_PCACHE_DELTA=1`, `AFF_PCACHE_PAR_RESTORE=1`, `AFF_PCACHE_PIPELINE=1`, `AFF_PCACHE_PINNED_ROLL=1` reusable HIP-pinned `RollBuf`, `AFF_PCACHE_STRIDE_DEFER=1`, `AFF_PCACHE_STRIDE_BLOCKS=256`, vision-aware `build_pcache_ids`, optional `AFF_PCACHE_PREFILL_CKPT=1`) | `64.0 GiB` configured (`512`-tok blocks, `0.81 MiB` each, `60,505` block slots, `9.13 MiB` checkpoint / `1,793` slots) |
| **Total Card, Host & Power Profile** | **`31,718 / 31,932 MiB`** in use at boot (`[383, 381] MiB` placement headroom, `hip context + staging 150`, `runtime 108`, `unattributed 0`; live `POST /v1/vram` shrinks up to `~24.2 GiB` free); **`0.13%` idle CPU** (`AFF_HIP_SPIN_SYNC=2`); 20 Hz virtual Hermes decode draws **`135–157 W`** (`57–67%` of `235 W` TDP) at **`99.6–99.8%` `gpu_busy`** and **`9.5–11.9%` GDDR6 `mem_busy`** (PCIe 3.0 x16 streaming ceiling) | **`32,624 MiB/card`** · **`~374.5 GiB` container RSS (`bf-q2` + `PackedThp`) / `~397 GiB` (`mxfp4mix`)** · `~75–80 s` (`q2`) / `~111 s` (`mix`) boot |

> **Residency progression (`v5.4.0 -> v6.17.0`):** `v5.4.0` held `3,563` clean (`3,593` live) experts -> `v5.8.0` `3,813` -> `v5.11.0` `3,948` (`c4096`) -> `v5.13.0` `3,775 + 436 loan = 4,211` (`c8192`) -> `v6.6.0` introduced selective `mxfp4mix` (`3,325 + 294 loan`) -> `v6.7.0` added multi-class `vram_loan` (`412` `mxfp4mix` / `464` `q2`) -> `v6.9.0` consolidated P2P finegrained buffers into 1 BO/card -> `v6.13.0` moved the `32`-layer ViT to GPU 0 at `0` permanent VRAM -> `v6.15.0` promoted `Blackfrost-1214` default with `CG=8` WHT6 -> `v6.16.0` added post-P2 `ev_moe_done` and pinned `RollBuf` -> **`v6.17.0`** serves **`bf-q2` live `:8000` at `3,725` (`3,690 + 35` bonus) + `464` loan = `4,189` decode experts** (`3,679 + 23 = 3,702` post-elastic regrow) and **`mxfp4mix` at `3,500` (`3,466 + 34`) + `406` loan = `3,906` decode experts**, with **`N0=100.0%` / `N1=100.0%`** NUMA isolation.

### Minimum RAM Floor

- **Speed-first `q2p875q4` (`model-bf-1214.aff` / `model-uc-1214.aff`, `191.32 GiB`):** **~200 GiB RAM** (`--host-pool-mib 200000`) is recommended for the zero-D2H `AFF_POOL_FULL=1` immutable host pool (`182.36 GiB` pinned for all `15,360` experts + OS headroom). Hosts with tighter RAM can set `AFF_POOL_FULL=0` (`~160 GiB` floor, pinning only non-resident experts at `140–143 GiB`).
- **Quality-first `mxfp4mix` (`model-uc-1214-mxfp4mix.aff`, `213.72 GiB`):** **~240 GiB RAM** (`--host-pool-mib 240000`) is recommended for the full `204.7 GiB` immutable host pool (`AFF_POOL_FULL=1`).
- **Full RAM-resident `PackedThp` Engram (`AFF_ENGRAM_THP_PACK=1`):** Packing the `188.83 GiB` Engram tables into anonymous `2 MiB` THP on NUMA Node 1 requires **~400–450+ GiB total system RAM** (`182.36–204.7 GiB` pool + `188.83 GiB` Engram + OS headroom). Hosts with `< 48 GiB` free headroom automatically fall back to demand-paged NVMe mmap with zero manual tuning.
- Below the host-pool threshold, demand-paged experts spill to the SSD staging tier (`4` slots / `48.6 MiB`) and generation collapses toward SSD read latency (`~8 tok/s` instead of `~24–67 tok/s`).

### Minimum CPU Floor

- **Release / Docker Minimum ISA (`AVX1`, `-DAFF_CPU_ARCH=avx` default):** Starting in `v5.11.0`, every prebuilt release and container image compiles baseline C++ and Rust (`libaff_rust.a`, `aff-*`, `affinity`) translation units strictly for **`AVX` (`-mavx -mno-avx2 -mno-fma -mno-f16c -mno-avx512f`)**, eliminating host `SIGILL` crashes when deploying across older Xeon/EPYC or non-AVX-512 consumer chips.
- **Runtime Multi-ISA Dispatch (`crates/aff-core/src/cpu_dispatch.rs`, `crates/aff-cpu-ops`):** At startup, Affinity queries `CPUID` + `OSXSAVE`/`XGETBV` (`hw_max_cpu_isa()`) and dynamically routes CPU hot paths (`aff-engram::EngramTables::gather_mxfp8`, `aff-cpu-ops` `expert_gemv` / `matvec_bf16` / `matvec_fp8` / `blockquant`, AVX2 `json_escape`, `aff-vision` 32-layer ViT CPU fallback, and `aff-draft` SAM) to the highest safe SIMD tier supported by the host (`AFF_CPU_ISA=scalar|avx1|avx2|avx512|avx512vbmi` overrides automatic selection for debugging or regression testing).
- **Non-AVX Fallback (`-DAFF_CPU_ARCH=portable`):** CPUs lacking `AVX1` (SSE2-only `x86-64` / `qemu64`) are supported by rebuilding from source with `-DAFF_CPU_ARCH=portable` (`Scalar` fallback). Both `avx` and `portable` builds are statically audited with `audit_cpu_isa.py` (`0` out-of-band instructions across all `12` `v6.17.0` Rust and C++ targets).

| Dispatch Tier (`CpuIsa`) | Build Requirement | Required x86 Features | Compatible Intel Models | Compatible AMD Models |
|---|---|---|---|---|
| **`Avx1` (Release Default Floor)** | `-DAFF_CPU_ARCH=avx` (default) | `AVX1` (`OSXSAVE`) | **Sandy Bridge** (`Core i3/i5/i7-2xxx`, `Xeon E5-2600 v1`), **Ivy Bridge** (`Core 3xxx`, `Xeon E5-2600 v2`), AVX-enabled `Pentium`/`Celeron`/`N-series` (minimum x86 AVX generation) | **Bulldozer / Piledriver / Steamroller / Excavator** (`FX-4xxx/6xxx/8xxx/9xxx`, `Opteron 42xx/43xx/62xx/63xx`, `PRO A-Series`) |
| **`Avx2` (Dispatched Runtime)** | Included in `avx` binary | `AVX2 + FMA + F16C` | **Haswell** (`4xxx`, `Xeon E5 v3`), **Broadwell** (`5xxx`, `Xeon E5 v4`), **Skylake–Comet Lake** (`6xxx–10xxx`), **Alder Lake / Raptor Lake / Meteor Lake / Arrow Lake** (`12xxx–14xxx`, `Core Ultra`) | **Zen 1 / Zen+ / Zen 2 / Zen 3** (`Ryzen 1000–5000`, `Threadripper 1000–3000`, `EPYC 7001 Naples / 7002 Rome / 7003 Milan`) |
| **`Avx512` (Dispatched Runtime)** | Included in `avx` binary | `AVX-512F/BW/DQ/VL + FMA` | **Skylake-SP / Skylake-X**, **Cascade Lake**, **Cooper Lake** (`Xeon Scalable 1st/2nd/3rd Gen 4S/8S`, `Core X 7xxx/9xxx/10xxx`) | Covered below under **`Avx512Vbmi`** (all AMD AVX-512 CPUs also implement `VBMI`) |
| **`Avx512Vbmi` (Full Speedup)** | Included in `avx` binary | `+ AVX-512VBMI` | **Cannon Lake**, **Ice Lake-SP/X** (`Xeon Scalable 3rd Gen`), **Tiger Lake / Rocket Lake** (`11xxx`), **Sapphire Rapids / Emerald Rapids / Granite Rapids** (`Xeon Scalable 4th–6th Gen`, `Xeon W-2400/3400/3500`) | **Zen 4 / Zen 5** (`Ryzen 7000/8000/9000`, `Threadripper 7000`, `EPYC 9004 Genoa/Bergamo/Siena`, `EPYC 9005 Turin`) |
| **`Scalar` (SSE2 Build Floor)** | `-DAFF_CPU_ARCH=portable` (source build) | `x86-64` (`SSE2`) | **Core 2**, **Nehalem**, **Westmere** (`Xeon 5500/5600`), pre-AVX Pentium/Celeron, `qemu64` | **K8 / K10** (`Athlon 64`, `Phenom II`, `Opteron 2xxx/8xxx/61xx`), `qemu64` |

> **Practical Platform Note:** While any `AVX1` CPU executes the binary cleanly without illegal-instruction traps, serving full `DeepSeek-V4.1-Flash` (`191.32 GiB` `Blackfrost bf-q2` / `1214-v2 q2p875q4` or `213.72 GiB` `mxfp4mix` hybrid MoE + `188.83 GiB` Engram + `32`-layer GPU/CPU ViT) practically favors multi-channel DDR4/DDR5 ECC server or workstation platforms with **`>= 24–32+` physical cores**, **`>= 256–512 GiB` RAM**, and dedicated PCIe x16 slots per R9700 (e.g., dual `Xeon E5 v3/v4`, `Xeon Scalable`, `AMD EPYC 7002/7003/9004/9005`, or `Threadripper`).

---

## What's New in `v6.17.0`: Loom, Gufo `v0.44.0`, Lemonade & `antirez/ds4` Optimizations

Full Pass-1/Pass-2 ablations, retrospective of mistakes & wrong assumptions, canonical 5-arm delta table vs `v6.16.0`, and `--kl-eval` / E2E receipts are in [`docs/v6.17.0-loom-gufo-ds4-optimizations.md`](docs/v6.17.0-loom-gufo-ds4-optimizations.md).

- **10 Verified Default-ON Flags (`0` `hipError`, `0.13%` live idle CPU):** `AFF_HIP_SPIN_SYNC=2` (`hipDeviceScheduleSpin`), `AFF_ROUTER_PRELOAD_MT=1` + `AFF_ROUTER_PREFILL_16T=1`, `AFF_MOE_SCATTER_K6=1`, `AFF_SKIP_L39_NONLOGIT=1`, `AFF_ENGRAM_DEC_STEAL=1`, `AFF_PCACHE_STRIDE_DEFER=1` + `AFF_PCACHE_STRIDE_BLOCKS=256`, and decode-only `AFF_OVERLAP_SHEXP=2` + `AFF_ROUTER_PRE_SHEXP=2` (preserving `moe_pref_arena` during prefill).
- **3 Always-On Safety Fixes:** Removed trailing `data: [DONE]` on SSE error streams (`crates/aff-server/src/http.rs`), switched `logit_order_ok` to bitmask finiteness (`src/gpu/sampler_gpu.hip`), and invalidated HIP Graph V2 captures on scratch realloc via `aff_sp_scratch_epoch()` (`src/gpu/{static_placement,dense_gpu}.hip`).
- **Pass-2 `mxfp4_bf8_lut` & Opt-In Guardrails:** Eliminated `+24` dependent VALU ops/16 weights in `BF8_FOLD` (`+8.1 ms/b` recovered on `ce2`, `100.00%` top-1 agree, `7.64e-18` KL), kept `AFF_MXFP4_BF8_SCALE_FOLD=0` opt-in because `mxfp4mix` `ms/vt` remained `+1.5%`. Rejected `AFF_CP_BRIDGE_KERNEL`, `AFF_PLC_SUFFIX_GUARD`, `AFF_PREF_MISS_GATE`, and `AFF_SPEC_PLAIN_COST_CLAMP`.
- **Canonical 5-Arm Trade-off Disclosure:** `AFF_PCACHE_STRIDE_BLOCKS=256` boosts cold `l64k pp1` `+7.5%..+10.2%` (`2,905–2,935 tok/s`) and `CKPT=1` `l4k pp2` `+25.1%` (`59,199`), while `CKPT=0` `l64k pp2` re-prefills cold (`~2,917` vs `~5,552` mid-stride hit; pass `-e AFF_PCACHE_STRIDE_BLOCKS=64` to restore 32K mid-stride caching).

#### `1214` / `Blackfrost` Progression (`v6.11.0` → `v6.17.0`, `0` `hipError`)

| Version / Profile | `p4k pp2 / tg2` | `l4k pp1 / tg2` | `l16k pp1 / tg2` | `l64k pp1 / pp2 / tg2` | `code_edit tg2` | `4p` / `suite_c` | `--kl-eval` PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v6.11.0` (`1214-v1 q2`, `CKPT=1`)** | `— / 25.72` | `— / 37.21` | `2,316.1 / 38.32` | `2,558.7 / 544.1k / 40.84` | `36.80` | `44.20 s` (`23.17`) | `1.9813` |
| **`v6.12.0` (`1214-v2 q2`, `CKPT=1`)** | `— / 25.50` | `— / 31.45` | `1,810.7 / 49.30` | `2,621.3 / 594.7k / 44.08` | `34.32` | `40.35 s` (`25.38`) | `1.9636` |
| **`v6.13.0` (`1214-v2 q2`, `CKPT=1`)** | `— / 24.22` | `— / 27.20` | `2,295.3 / 39.25` | `2,555.9 / 455.6k / 37.69` | `37.71` | `41.07 s` (`24.93`) | `1.9636` |
| **`v6.14.0` (`1214-v2 q2`, `CKPT=1`)** | `— / 26.31` | `— / 59.08` | `— / 46.70` | `2,645.1 / 602.6k / 61.91` | `44.99` | `39.34 s` (`26.03`) | `1.9636` |
| **`v6.15.0` (`bf-q2` `CKPT=0` / `v2` `CKPT=1`)** | `— / 26.76` | `343.4 / 64.56` | `1,760.7 / 65.36` | `2,746.6 / 528.8k / 63.98` | `46.55` | `44.14 s` (`23.20`) | `1.9678 / 1.9636` |
| **`v6.16.0` (`1214-v2 q2`, `CKPT=1`, `perf`)** | `30.4k / 28.02` | `1,228.6 / 53.12` | `2,477.9 /` **`63.27`** | `2,700.7 / 524.9k /` **`66.97`** | `45.40` | `43.52 s` (`23.53`) | **`1.9636`** (`99.95%`) |
| **`v6.16.0` (`bf-q2`, `CKPT=0`, `perf`, `:8000`)** | `1,208.2 / 27.96` | **`1,234.5 / 63.63`** | **`2,485.2`** `/ 60.18` | **`2,717.3 / 5,596.7`** `/ 58.47` | `43.40` | **`34.59 s` `sc`** (`23.43`) | **`1.9678`** (`100.00%`) |
| **`v6.16.0` (`1214-v2 mix`, `CKPT=1`, `perf`)** | **`27.6k`** `/ 23.22` | `1,108.7 / 39.90` | `2,382.2 /` **`44.39`** | `2,664.0 / 461.2k /` **`42.57`** | `38.28` | `52.02 s` (`19.69`) | **`1.9666`** (`100.00%`) |
| **`v6.17.0` (`1214-v2 q2`, `CKPT=1`, `perf`)** | `— / 27.71` | `1,227 /` **`55.18`** | `2,487 / 61.35` | **`2,912.0`** `/ 375.8k / 64.04` | **`47.91`** | **`23.56`** (`118.2 ms/b` `sc`) | **`1.9636`** (`99.95%`) |
| **`v6.17.0` (`bf-q2`, `CKPT=0`, `perf`, `:8000`)** | `— / 27.93` | **`1,248.7`** `/ 60.80` | **`2,524.2 / 67.28`** | **`2,920.3`** `/ 2,917.3 / 59.65` | **`46.40`** | **`23.52`** (`34.82 s` `sc`) | **`1.9678`** (`100.00%`) |
| **`v6.17.0` (`1214-v2 mix`, `CKPT=1`, `perf`)** | `— / 24.13` | `1,133 / 37.85` | `2,408 / 39.76` | **`2,934.4`** `/ 403.5k / 42.45` | `37.76` | **`20.00`** (`43.63 s` `sc`) | **`1.9666`** (`100.00%`) |

## What's New in `v6.16.0`: Regression Recovery, Post-P2 `ev_moe_done`, Pinned `RollBuf` & `FAST_SUM=0` Parity

Full 12-class historical issue taxonomy, upstream engine audit (`radiance`, `affinity`, `basalt`, `lucebox`, `zinc`, `Avalon`, `SmallTide`, `project-maya`, `Strata`), Pass-1/Pass-2 ablations, retrospective, and paired `powersave` vs `performance` canonical tables are in [`docs/v6.16.0-regression-recovery-and-holistic-opt.md`](docs/v6.16.0-regression-recovery-and-holistic-opt.md).

- **Harness & OS Root Causes Resolved:** Fixed `AFF_PCACHE_THINK_CKPT` typo (`v615-bench/run_docker_arm.sh` silently forced `CKPT=1` on all "`CKPT=0`" runs), waited for `engram: background NUMA-1 warm complete` (`l4k pp1` `195.6–456.8` → `1,214.1–1,234.5`), and restored `scaling_governor=performance` on `96/96` CPUs after the Dec 18 Ubuntu 26.04.1 / Linux `7.0.0-48-generic` upgrade.
- **Post-Phase-2 `ev_moe_done` (`AFF_LOAN_ATTN_POST_P2=1`, default ON — `src/gpu/static_placement.hip`):** Moves `hipEventRecord(I.ev_moe_done[dv], ...)` after `run_phase2` / `run_phase2_sdma_v2` so background `vram_loan` / mover H2D SDMA no longer collides with Phase-2 PCIe 3.0 `x_down` streaming.
- **Reusable HIP-Pinned `RollBuf` (`AFF_PCACHE_PINNED_ROLL=1`, default ON — `crates/aff-pcache/src/lib.rs`):** Replaces per-checkpoint pageable zero-initialized `vec![0u8; roll_payload]` allocations in `snapshot_roll()` with a reusable unzeroed HIP-pinned buffer + `WriteTracker::in_flight_fast`.
- **Coalesced WHT6 Scales & Single-Stage LDS (`src/gpu/tp_allreduce.hip`):** Enables `AFF_TP_WHT6_COAL_SCALES=1` (64-bit `uint64_t` peer scale writes) and `AFF_TP_WHT6_STAGES1_LDS=1` (drops unused second LDS bank when `stages == 1`). Retains `AFF_TP_WHT6_MIN_BYTES=262144` and `AFF_TP_AR_TLS_SYNC=0`.
- **Pre-Release `--kl-eval` Catch (`AFF_KV_COMMIT_FAST_SUM=0`, opt-in default-OFF — `bb24369`):** Because `batch_round(1)` pads `T=1` to `nb > 1`, `wave_reduce_add_dpp(acc0 + acc1)` flipped a 1-ULP FP8R rounding boundary at `pos=55` (`+0.003544` PPL drift, `95.91%` top-1). Reverting to opt-in OFF restored **`99.95%` (`1214-v2 q2` `1.963601`), `100.00%` (`bf-q2` `1.967846`), and `100.00%` (`mxfp4mix` `1.966579`)** top-1 agreement vs `v6.15.0`.
- **Host Scratch & NUMA Pretouch:** Moved `next_eng_*` into `ModelScratch` (`crates/aff-engine/src/{model,prefill}.rs`) and routed hugepage pretouch threads to `pretouch_numa_node` (`crates/aff-placement/src/host_pool.rs`). Kept `AFF_SPEC_EMA_CLEAN_COMMIT=0`, `AFF_SPEC_EMA_CROSS_SEED=0`, and `AFF_SUFFIX_COST_PROP=0` opt-in OFF.

## What's New in `v6.15.0`: Radiance `CG=8` WHT6 Allreduce, `MXFP4_V2`, `Blackfrost-1214` Default & Radiance `v2.11.0` Comparison

Full Pass-1/Pass-2 ablations, `Blackfrost-1214` dense-tensor verification (`--experts-from`), and `24`-task `high`-thinking comparison against `StillDeadcode/radiance v2.11.0` are in [`docs/v6.15.0-holistic-and-radiance-comparison.md`](docs/v6.15.0-holistic-and-radiance-comparison.md).

- **Radiance `v2.11.0` `CG=8` WHT6 Allreduce (`AFF_TP_WHT6_CG8=1`, default ON — `src/gpu/tp_allreduce.hip`):** Templated `tp_ar_wht6_staged_kernel<CacheStage, CG>` for 8-subgroup `CG=8` (`384 B`/chunk, `kWaveCache=4`), reaching **`70.21` `l16k tg2` / `68.46` `l64k tg2` / `43.55 s` `4p`** in Pass-2 isolation (`p2_cg8_full`).
- **Tile-Tail-Skipping MXFP4 Prefill V2 (`AFF_MXFP4_PREFILL_V2=1`, default ON — `src/gpu/expert_kernel.hip`):** Skips dead tail 16-token sub-tiles (`j >= nt_sub`) in wide `NT >= 2` MXFP4 prefill (`+23.4%` `l16k tg2` on `mxfp4mix`).
- **4-Bucket Speculative EMAs, Lock-Free Emit & `sampler_gpu` Fix:** Expanded `SpecEmaBuckets` to `[SpecEmaBucket; 4]` (`<8K/8-32K/32-128K/>=128K`), added `AFF_SKIP_DRAFT_MOE_EVT=1` and `AFF_MARKOV_ZERO_FUSED=1`, fixed non-compacted `!(p > 0.0f)` draw filtering in `sampler_gpu.hip`, switched `server_mode.rs` emit to `Rc<RefCell>` + UTF-8 fast-path, and added `host_pool.rs` mlock compaction warning.
- **`Blackfrost-1214-DERISKED` Default (`model-bf-1214.aff`):** Assembled with `aff-quantize --experts-from` (authentic `925` dense tensors, `0` routed-expert diffs vs `1214-v2`). Scored **`22/24 (91.67%)` `high`-thinking** (`0` refusals, `800.76 s`) vs Radiance `v2.11.0` (`20/24 = 83.33%`, `3` budget-exhausted, `1,449.76 s`).

## What's New in `v6.14.0`: Decode Recovery, `vram_loan` Turbo, Coalesced Opt 2 & Dual-Mode Restoration

Full report in [`docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md`](docs/v6.14.0-decode-recovery-and-cache-opt-benchmark.md).

- **Rollback of Regressive `v6.13.0` Kernel Defaults:** Restored `AFF_SHEXP_FUSE_GU_SWIGLU=0`, `AFF_IDX_TOPK_V3=0` (`4 KiB` LDS V2 path), and `AFF_HC_EXPAND_LDS=0` + `__restrict__`.
- **Coalesced Opt 2 & `vram_loan` Turbo:** Rewrote `batch_hc_seed_draft_mapped_kernel` with coalesced `uint4` loads into `s_row0[272]`, eliminated per-block `EngramRow0Prestage` allocs, enabled `AFF_LOAN_COLD_BURST=1` + `AFF_LOAN_ATTN_WINDOW=1` + `AFF_PERSIST_SPEC_EMA=1` + `--placement-hysteresis 1.6 --placement-min-gain 3.0`, scoped GPU-0 `b_q` ViT reclaim, and guarded `advise_willneed` to `<=2` shards. Recovered **`61.91` `l64k tg2` / `59.08` `l4k tg2` / `26.03 agg` `suite_c` (`39.34 s`)**.

## What's New in `v6.13.0`: Basalt Optimizations 1–4 (Zero-VRAM GPU ViT, Mapped DSpark + Row-0 Engram, Top-K V3 & Fused Shexp)

Full report in [`docs/v6.13.0-basalt-optimizations-benchmark.md`](docs/v6.13.0-basalt-optimizations-benchmark.md).

- **Zero-VRAM Pure `gfx1201` GPU ViT (`AFF_VIT_GPU=1`):** Borrows idle GPU 0 `b_q` prefill scratch (`159.25 MiB` max at `96×96`, `0` permanent VRAM), cutting live uncached `560×518` ViT encode **`5.51×` (`5,788.5 -> 1,051.0 ms`, `4.195 s` wall)** and `546×546` to **`224.1 ms`** (`rel_l2 <= 1.60e-4`).
- **Mapped DSpark + Row-0 Engram Overlap, Top-K V3 & Fused Shexp:** Added `DraftMappedStagePod` (`AFF_DSPARK_MAPPED_INPUT=1`), `prepare_engram_row0` (`AFF_DSPARK_ENGRAM_OVERLAP=1`), opt-in `idx_topk_v3`, and `batch_gemm_fp8_gu_swiglu_quant_hip` (`Opt 3/4` later rolled back to opt-in in `v6.14.0`).

## What's New in `v6.12.0`: SHA-256 ViT Cache, Vision Prefix Cache, Literal Control Guard & Native `1214-v2`

Full report in [`docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md`](docs/v6.12.0-vision-pcache-and-1214-vs-1017-benchmark.md).

- **ViT SHA-256 LRU Cache (`AFF_VIT_CACHE_CAP=64`) & Vision Prefix Cache:** Cut repeated image encodes `7,185.6 ms -> 0.0 ms` and extended prefix restoration past image spans (`1,487/1,499` tokens cached, **`16.9×` Turn-2 speedup**).
- **Literal Control-Token Guard (`AFF_LITERAL_USER_TOKENS=1`) & Native `1214-v2`:** Prevents untrusted user/tool strings from forging delimiters; re-quantized `1214-v2` (`512×512` native GPU calibration) cut `--kl-eval` PPL **`-0.90%` (`1.9813 -> 1.9636`)** and lifted `l16k tg2` **`+28.7%` (`38.32 -> 49.30`)**.

## What's New in `v6.11.0` & `v6.11.1`: `DeepSeek-V4.1-Flash-1214`, 34-Shard Index-Aware ViT & Tool-Vision Hotfix

Full report in [`docs/v6.11.0-deepseek-1214-vision-benchmark.md`](docs/v6.11.0-deepseek-1214-vision-benchmark.md).

- **3-Tier `ViT::load()` (`crates/aff-vision/src/vit.rs`):** Resolves standalone `vision.safetensors` (`0.7 ms`), index-aware `model.safetensors.index.json` across `34` shards (`1214`) without touching Engram shards `00047`/`00048`, or legacy `00001`/`00002`.
- **`v6.11.1` Tool-Vision & Repeat-Penalty Hotfix:** Fixed multi-image `role == "tool"` vision and `s.pos > 0` alignment across prefix-cached turns, honored explicit `"repeat_penalty": 1.0`, and removed `--repeat-penalty 1.1` from default manifests (`0/10` identifier/version mutations).

## What's New in `v6.10.0`: Dual-PCIe3 SDMA Fast Startup, Decode-Only Fused GU+SwiGLU, MXFP4 PS V2 & `gfx1201` Track C

Full 20 Hz Virtual Hermes GPU power/clock profiling (`v6.9.0` vs `v6.10.0`), `AFF_TRACE` PCIe 3.0 dataflow breakdown (`74.6%` device time on streamed `x_gu + x_down` vs `2.3%` resident), `15` default-ON optimizations vs `12` opt-in `=0` gates, Round 1 → Round 2 → Round 3 ablations (`462da84 -> 29c8c6d` `diag_gv2`), complete `mxfp4mix` / `mxfp4mix_ckpt` / `q2p875q4` tables, `--kl-eval`, and gate ledger are in [`docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md`](docs/v6.10.0-pcie-sdma-gfx1201-benchmark.md).

- **No Weight Re-Download Required (`v6.6.0`–`v6.9.0` Drop-In on Both Model Weights):** Existing `mxfp4mix` (`213.72 GiB`, serve with `--host-pool-mib 240000`, **`1.969280` `--kl-eval` PPL**, `-0.000443` NLL vs `v6.9.0`, `95.60%` top-1) and `q2p875q4` (`190.4 GiB`, `3,650+95 = 3,745` + `464` loan, `N0/N1=100%`) containers load directly; live `:8000` serves `mxfp4mix` with **`3,284 + 88 = 3,372`** resident experts (`free_vram_mib=[384, 386]`, `86 s` boot, `N0/N1=100%`).
- **`AFF_FAST_STARTUP=1` Dual-PCIe3 Batched SDMA & Parallel NUMA Boot (`-23.6%` Cold Startup, `~8.3×` Slab Upload):** Single-read `HostExpertPool` + `44`-thread NUMA-0 THP pre-touch (`32.07 s -> 20.94 s`), asynchronous batched dual-PCIe3 SDMA slab upload (**`14.7 s -> 1.76–1.77 s`**, static placement `7.0–7.6 s` at `6.11–6.63 GB/s`), and `24`-thread NUMA-1 `PackedThp` Engram warm (`42.72–43.09 s`) cut end-to-end startup **`102.701 s -> 78.513 s` (`mxfp4mix`, `-23.6%`)**, `104.367 s -> 83.658 s` (`ckpt`, `-19.8%`), and `92.824 s -> 77.694 s` (`q2`, `-16.3%`).
- **Decode-Only `AFF_MOE_FUSE_GU_SWIGLU=1`, `AFF_MXFP4_PS_V2=1`, `AFF_ENGRAM_ASYNC_PER_LAYER=1` & `gfx1201` Track C (`15` Defaults ON):** Fuses narrow decode (`max_nt <= 16`) Gate+Up+SwiGLU+E4M3 (`expert_gemm_gu_swiglu_q8_hip`, `+12.2%` `l4k tg2` over `=0` in `ab_rc2`) while keeping unfused `MT=2, NT=4` on wide prefill; scalarizes `fields` via `s_load_b128` + hoists `e8m0_to_f32` (`MXFP4_PS_V2`); enables per-layer async Engram; extends `AFF_FLASH_DECODE_WAVES` `(4,6)`/`(8,16)` to `NT=2`; adds `AFF_DSPARK_Q_E4M3=1`, `AFF_DRAFT_KV_FP8_WMMA=1`, `AFF_DENSE_PINGPONG_NT1=1` (`-28` VGPRs), `AFF_SMALL_M_DOT2=1` (`v_dot2_f32_bf16`), `AFF_KV_COMMIT_FAST=1`, `AFF_IDX_NT_SCORE=1`, `AFF_ENGRAM_64WG=1` (`64` WGs), `AFF_ENGRAM_WKV_NT=1` (`512 KiB` P2P BAR), and `AFF_LMHEAD_PS_V2=1` (FP8×FP8 WMMA on preshuffled **`draft_head`**, while locking `AFF_LMHEAD_PS_TARGET=0` & `AFF_PREFETCH_BESIDE=0` after Round 3 `diag_gv2` isolated `+10–41 ms/blk` inside `HIP_GRAPH_V2=1`).
- **Measured Highlights (`mxfp4mix` & `q2p875q4`, `100%` Gates):** Sets cold **`mxfp4mix` `l4k tg2` record `43.58 tok/s` (`+9.64%`, beating `v6.9` `★43.48`)**, warm **`★ l16k tg2` record `43.90★` (`+1.71%` / `+10.66%` vs `v6.7`)**, **`p4k tg2` `20.88` (`+31.49%` `mxfp4mix`) / `22.88` (`+22.22%` `q2` record)**, **`q2 l64k pp1` `2,656.0` (`+0.66%`)**, and `-7.4%..-14.2% ms/blk` on `q2` `16K–64K` decode, passing **`135/135` Cargo**, `6/6` CPU (`0.10 s`), **`19/19` CTests (`104.35 s`)**, `57,419` ELF (`0` spills), `0` AVX leaks (`12` targets), elastic `3,237 == 3,237`, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, and `0` `hipError`.

#### Full `q2p875q4` (`2.875 bpw`) Progression (`v6.6.0` → `v6.10.0`, `c8192`)

| Workload | `v6.6.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.7.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.8.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.9.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.10.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.10.0` vs `v6.9.0` |
|---|---:|---:|---:|---:|---:|---|
| **`p4k`** (`3,810`) | `937.2 / 1,070.1` (`14.97 / 17.90`) | `942.4 / 1,058.1` (`14.83 / 18.70`) | `952.6 / 1,083.9` (`17.41 / 18.01`) | `940.3 / 1,083.1` (`15.04 / 18.72`) | **`950.6`** / `1,077.4` (`14.57 /` **`22.88`**) | **`+1.10%` `pp1` · `+22.22%` `tg2` REC** |
| **`l4k`** (`4,031`) | `1,079.6 / 1,298.7` (`28.02 / 56.18`) | `1,084.1 / 1,281.0` (`29.50 / 54.80`) | `1,091.6 / 1,307.9` (`30.61 / 49.66`) | **`1,098.4`** / `1,300.5` (`28.79 /` **`51.70`**) | `1,095.6 /` **`1,305.3`** (`27.65 / 48.80`) | **`+0.37%` `pp2`** |
| **`l16k`** (`16,104`) | `2,282.3 / 2,363.3` (`53.41 / 52.29`) | `2,288.1 / 2,382.5` (`56.01 / 46.64`) | `2,427.9 / 2,502.6` (`42.46 / 54.98`) | `2,394.5 /` **`2,508.7`** (**`47.86 / 55.76`**) | **`2,407.4`** / `2,494.9` (`43.19 / 43.76`) | **`+0.54%` `pp1` · `-14.2%/-9.4% ms/blk`** |
| **`l64k`** (`63,863`) | `2,442.2 / 5,096.0` (`53.56 / 48.64`) | `2,323.5 / 5,087.9` (`28.28 / 43.25`) | `2,654.9 /` **`5,449.2`** (`52.13 / 51.23`) | `2,638.6 / 5,436.2` (`48.49 /` **`51.78`**) | **`2,656.0`** / `5,437.4` (**`48.91`** / `46.59`) | **`+0.66%` `pp1` REC · `+0.87%` `tg1` · `-7.4% ms/blk`** |
| **`code_edit`** (`6,819`) | `1,479.4 / 1,578.2` (`30.46 / 46.67`) | `1,492.1 / 1,612.7` (`28.40 / 47.15`) | `1,582.4 /` **`1,706.1`** (`30.74 / 48.76`) | **`1,583.4`** / `1,692.2` (**`31.43`** / `46.66`) | `1,575.7 /` **`1,695.2`** (`30.13 / 46.11`) | **`+0.18%` `pp2` · `-2.8% ms/blk`** |
| **4p `suite_c`** | `42.33 s` (`338`, `68.33%`) | `41.97 s` (`372`, `68.34%`) | `40.17 s` (`339`, `73.97%`) | **`39.28 s` (`316`, `75.64%`, `26.61` str)** | `40.98 s` (`328`, `73.03%`, `25.40` str) | `124.94 ms/blk` (`77.7 s` boot **`-16.3%`**) |

## What's New in `v6.9.0`: ROCm CLR Bypass, Direct Signal Drain, DSpark HIP Graph V2 & Staged LM-Head WMMA

Full 9-mechanism Lucebox / `amdkfd` audit, 71-API / 1,517-callsite ROCm CLR inventory, 6-repo peer synthesis, 12 default-ON optimizations vs 5 opt-in `=0` gates, Round 1 / Round 2 ablation post-mortem (`rc2` → `rc2_ablate1` → `rc2_ablate2` → `rc3` → `e4fd19a`), full `mxfp4mix` / `mxfp4mix_ckpt` / `q2p875q4` tables, `--kl-eval`, and gate ledger are in [`docs/v6.9.0-rocm-bypass-r9700-benchmark.md`](docs/v6.9.0-rocm-bypass-r9700-benchmark.md).

- **No Weight Re-Download Required (`v6.6.0`–`v6.8.0` Drop-In on Both Model Weights):** Existing `mxfp4mix` (`213.72 GiB`, serve with `--host-pool-mib 240000`, **`1.970152` `--kl-eval` PPL**, `median_top64_kl = 0.000000`, **`99.66%` top-1 agreement vs `v6.8.0`**) and `q2p875q4` (`190.4 GiB`, `3,672` + `464` loan, `N0/N1=100%`) containers load directly; `AFF_MXFP4_DEINTERLEAVE=1` unpacks MXFP4 nibble pairs (`-50%` `v_perm_b32`) transparently in RAM/VRAM at load time.
- **ROCm CLR Hot-Path Bypass, CWSR-Safe Signal Drain & Single-BO P2P Consolidation:** `AFF_FAST_HIP_DISPATCH=1` eliminates redundant `hipSetDevice` (`298` sites) & `hipGetDevice` (`37` sites) via shared single-TU `aff_tls_dev_slot()` in `vmem.hip` and gates `135` `hipGetLastError` checks behind `AFF_DEBUG_HIP_LAUNCH=0`; `AFF_DIRECT_SIGNAL_DRAIN=1` replaces hot `/dev/kfd` ioctl drains with 1-thread `aff_signal_drain_kernel` + `150 µs` host `_mm_pause` spin (never spinning GPU waves, safe under `amdgpu.cwsr_enable=0`); `AFF_FAST_MEMSET_P2P=1` + `AFF_STAGE_KICK=1` consolidate all finegrained P2P flags into `1` BO/card (restoring all `3,256 + 59 = 3,315` `mxfp4mix` / `3,672` `q2` experts), replace memsets/peer copies with `seed_pre_identity_kernel`, `std::swap`, and `p2p_route_done_token()` BAR stores, and add `sp_stage_kick(hipEventQuery)` SDMA doorbell nudges.
- **TP=2 DSpark HIP Graph V2 Solved (`AFF_DSPARK_HIP_GRAPH_V2=1`), Staged BF16 WMMA LM Head & Split Flash Occupancy:** Solves the 9-release (`v5.12.0`–`v6.8.0`) DSpark HIP Graph capture bug (`46.63 s` vs `47.80 s`, `-2.45%` in dedicated probe) via `hipStreamCaptureModeRelaxed` across `D.stream -> D.sstream -> D.stream` with pre-uploaded router biases and coherent P2P BAR route flags; ports Radiance R9700 `lmhead_fp8_g128_bf16_wmma_kernel` (`AFF_LMHEAD_STAGED_WMMA=1`, `12,800 B` LDS, `waves_per_eu(8,12)`, bit-exact `lmhead_e4m3_4_to_bf16x2` at `T >= 4`); and enables `AFF_FLASH_DECODE_WAVES=1` `(4,6)` / `(8,16)` decode occupancy while keeping `AFF_FLASH_PREFILL_WAVES=0` (`(1,16)`), `AFF_TP_AR_WHT6=0`, `AFF_HCN_V41_SINGLE_LAUNCH=0` (`+17.48 ms/blk` spin removed), and `AFF_DRAFT_CONF_STOP=0` opt-in.
- **Rust Render Cache, Canonical `DigitVocabTable` SAM, Monotonic `surv_ema` & `amdkfd` Preflight (`AFF_RENDER_TOKEN_CACHE=1`, `AFF_SAM_PROGRESSION=1`, `AFF_SPEC_QUAD_INIT=1`, `AFF_KFD_PREFLIGHT=1`):** Cuts multi-turn BPE re-tokenization via a 256-entry LRU `RenderTokenCache`; prevents Round-1 raw BPE ID prose mis-triggers (`78.4% -> 29.5%`) with exact `"0".."9999"` `DigitVocabTable` (`<= 24` tail tokens); floors warm `surv_ema[q]` across requests to set an **all-time `q2p875q4` `suite_c` record (`39.28 s`, `26.61` `mean_tg_stream` / `26.07` agg, `75.64%` acc, `316` blk `-6.78%`, `json_schema` `30.79 tok/s`)** and **standalone `mxfp4mix` `suite_c` (`46.27 s` `-2.71%`, `75.73%` acc `+3.66 pp`, `json_schema` `99.0%`)**, **`+15.07%` `mxfp4mix` `l16k tg2` (`42.29`)**, **`+12.01% / +4.30%` `l64k` (`43.92 / 44.19`)**, **`+24.33%` `ckpt=1` `p4k pp2` (`24,366.2`)**, and **`100%` release gate pass (`134/134` Cargo, `6/6` CPU, `19/19` CTests `147.29 s`, `50,869` ELF `0` spills, `0` AVX leaks, elastic `3,256 == 3,256`, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError`)**.

#### Full `q2p875q4` (`2.875 bpw`) Progression (`v6.6.0` → `v6.9.0`, `c8192`)

| Workload | `v6.6.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.7.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.8.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.9.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.9.0` vs `v6.8.0` (`v6.7.0`) |
|---|---:|---:|---:|---:|---:|
| **`p4k`** (`3,810`) | `937.2 / 1,070.1` (`14.97 / 17.90`) | `942.4 / 1,058.1` (`14.83 / 18.70`) | `952.6 / 1,083.9` (`17.41 / 18.01`) | `940.3 / 1,083.1` (`15.04 /` **`18.72`**) | **`+3.94%` `tg2`** (`+2.36%` `pp2`) |
| **`l4k`** (`4,031`) | `1,079.6 / 1,298.7` (`28.02 / 56.18`) | `1,084.1 / 1,281.0` (`29.50 / 54.80`) | `1,091.6 / 1,307.9` (`30.61 / 49.66`) | **`1,098.4`** / `1,300.5` (`28.79 /` **`51.70`**) | **`+0.62%` `pp1` · `+4.11%` `tg2`** |
| **`l16k`** (`16,104`) | `2,282.3 / 2,363.3` (`53.41 / 52.29`) | `2,288.1 / 2,382.5` (`56.01 / 46.64`) | `2,427.9 / 2,502.6` (`42.46 / 54.98`) | `2,394.5 /` **`2,508.7`** (**`47.86 / 55.76`**) | **`+12.72%` `tg1` · `+1.42%` `tg2`** (`+19.55%`) |
| **`l64k`** (`63,863`) | `2,442.2 / 5,096.0` (`53.56 / 48.64`) | `2,323.5 / 5,087.9` (`28.28 / 43.25`) | **`2,654.9 / 5,449.2`** (`52.13 / 51.23`) | `2,638.6 / 5,436.2` (`48.49 /` **`51.78`**) | **`+1.07%` `tg2`** (`+13.56%` `pp1` / `+19.72%` `tg2`) |
| **`code_edit`** (`6,819`) | `1,479.4 / 1,578.2` (`30.46 / 46.67`) | `1,492.1 / 1,612.7` (`28.40 / 47.15`) | `1,582.4 /` **`1,706.1`** (`30.74 / 48.76`) | **`1,583.4`** / `1,692.2` (**`31.43`** / `46.66`) | **`+2.24%` `tg1`** (`+6.12%` `pp1` / `+10.67%`) |
| **4p `suite_c`** | `42.33 s` (`338`, `68.33%`, `24.19` agg) | `41.97 s` (`372`, `68.34%`, `25.02` str) | `40.17 s` (`339`, `73.97%`, `26.10` str) | **`39.28 s` (`316`, `75.64%`, `26.61` str)** | **`-2.22%` wall** (`-6.78%` blk, **`-6.41%`** vs `v6.7`) |

## What's New in `v6.8.0`: Holistic Prefill/Decode Speedup, Slot-Major MoE & DSpark Cost Recovery V2

Full 8 default-ON engine/kernel optimizations, paired dual-R9700 hardware ablation (`rc5` → `rc5_ablate1` → `rc5_ablate2`, recovering `+34.1%` on `suite_c`), physical root causes of the 9 gated opt-in `=0` flags, full 3-release `q2p875q4` (`model-moonmath-1017.aff`) sweep, `mxfp4mix`/`mxfp4mix_ckpt` results, `--kl-eval`, and verification gates are in [`docs/v6.8.0-holistic-speedup-benchmark.md`](docs/v6.8.0-holistic-speedup-benchmark.md).

- **No Weight Re-Download Required vs `v6.6.0` / `v6.7.0` (Speedups on Both Model Weights):** Loads existing `mxfp4mix` (`213.72 GiB`, serve with `--host-pool-mib 240000`, **`1.969857` `--kl-eval` PPL**, `95.58%` top-1 vs `v6.7.0`) and `q2p875q4` (`190.4 GiB`, **`3,683` + `464` loan**, `N0/N1=100%`) containers, `.dspark.aff`, `.engram`, and `.affprof` files directly.
- **Wide Slot-Major Prefill MoE Epilogue & Scatter (`AFF_MOE_WIDE_SLOT_MAJOR=1`):** Replaces scattered `[dim][taken]` scalar writes in wide (`nb_tok > 32`) prefill MoE Down GEMMs with contiguous `16 B` (`uint4`) slot-major `[taken][dim]` BF16 stores paired with `expert_scatter_slots_wide_slot_major_kernel` (`13..15` VGPR, `8,464 B` LDS, `0` spills, `256 B/wave` coalesced reads), eliminating `25x` cacheline sector amplification on the `480 MiB` prefill `bydn_` buffer and driving **`64k` records on both models** (`mxfp4mix` **`2,501.0 / 5,124.5` release `+7.05% / +5.36%`**; `q2p875q4` **`2,654.9 / 5,449.2` `+14.26% / +7.10%` & `51.23` `tg2` `+18.45%`**) plus warm `ckpt=1` gains of **`45,611.7` (`l4k pp2`, `+42.18%`)**, **`139,857.0` (`l16k pp2`, `+14.75%`, `44.52` `tg2` `+12.23%`)**, and **`19,597.9` (`p4k pp2`, `+12.97%`)**.
- **DSpark Cost-Model Recovery V2 (`AFF_SPEC_COST_RECOVERY_V2=1`):** Rescales stale visited wider `q > q_off` buckets downward when warm `step_ms < cost[q]` (`ratio < 1.0`, `+35.0` slope cap), moves `step_t0` timing after one-time `dspark_seed` prompt-tail seeding, dampens `my_blocks <= 4` cold spikes, and applies an asymmetric `0.30 / 0.15` EMA. Eliminates permanent `q=1..3` lockout, cutting **`q2p875q4` `suite_c` to `40.17 s` (`26.10 tok/s` `mean_tg_stream`, `25.49` agg, `73.97%` acc, `339` blk `-8.87%`, `json_schema` `30.91 tok/s`)** and setting a paired **`mxfp4mix` `suite_c` record (`46.05 s`, `76.26%` acc, `314` blk `-12.29%`)** (`47.56 s` / `335` blk in release).
- **Bank-Conflict-Free `kEMxPitch = 64` XOR Swizzle, Narrow Fusions & TP=2 Loan Pairing:** Switches `Q2P875_Q4` (`30/40` layers) and fallback `MXFP4` kernels to `64 B` `<2,2>` XOR LDS (`20,608 B` LDS → `6` waves/SIMD); adds token-major narrow SwiGLU+requant (`AFF_SWIGLU_NARROW_TOK=1`, `37` VGPR, `4,256 B` LDS); fuses `idx_rope_qat_quant_hip` (`rank_n >= 1`) + `<16,384`-key Layer-20 bypass + MultiTok `gx >= 8` (`AFF_IDX_DEC_V2=1`); trims dead trailing small-M GEMM columns (`AFF_SMALL_M_LIVE=1`); extends Engram BF16 P2P down to `nt >= 2` (`AFF_ENGRAM_BF16_P2P=1`); and adds per-class `128`-entry loan caches + TP=2 lockstep pairing while locking 9 ablated candidates opt-in `=0` and passing `100%` of gates (`124/124` Rust, `6/6` CPU, `19/19` GPU+CPU CTests `74.53 s`, `44,760` ELF, `0` AVX leaks, elastic `3,265==3,265`, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError`).

#### Full `q2p875q4` (`2.875 bpw`) Progression (`v6.6.0` vs `v6.7.0` vs `v6.8.0`, `c8192`)

| Workload | `v6.6.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.7.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.8.0 q2` `pp1/pp2` (`tg1/tg2`) | `v6.8.0` vs `v6.7.0` (`pp1/pp2` · `tg2`) |
|---|---:|---:|---:|---:|
| **`p4k`** (`3,810`) | `937.2 / 1,070.1` (`14.97 / 17.90`) | `942.4 / 1,058.1` (`14.83 / 18.70`) | **`952.6 / 1,083.9`** (`17.41 / 18.01`) | `+1.08% / +2.44%` (`+17.4%` `tg1`) |
| **`l4k`** (`4,031`) | `1,079.6 / 1,298.7` (`28.02 / 56.18`) | `1,084.1 / 1,281.0` (`29.50 / 54.80`) | **`1,091.6 / 1,307.9`** (`30.61 / 49.66`) | `+0.69% / +2.10%` |
| **`l16k`** (`16,104`) | `2,282.3 / 2,363.3` (`53.41 / 52.29`) | `2,288.1 / 2,382.5` (`56.01 / 46.64`) | **`2,427.9 / 2,502.6`** (`42.46 /` **`54.98`**) | **`+6.11% / +5.04%`** · **`+17.88%`** |
| **`l64k`** (`63,863`) | `2,442.2 / 5,096.0` (`53.56 / 48.64`) | `2,323.5 / 5,087.9` (`28.28 / 43.25`) | **`2,654.9 / 5,449.2`** (**`52.13 / 51.23`**) | **`+14.26% / +7.10%`** · **`+18.45%`** |
| **`code_edit`** (`6,819`) | `1,479.4 / 1,578.2` (`30.46 / 46.67`) | `1,492.1 / 1,612.7` (`28.40 / 47.15`) | **`1,582.4 / 1,706.1`** (`30.74 /` **`48.76`**) | **`+6.05% / +5.79%`** · `+3.41%` |
| **4p `suite_c`** | `42.33 s` (`338`, `68.33%`, `24.19` agg) | `41.97 s` (`372`, `68.34%`, `25.02` str) | **`40.17 s` (`339`, `73.97%`, `26.10` str)** | **`-4.29%` wall** (`-8.87%` blk, **`+5.63 pp`**) |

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

## Rework and Patches (`v1.0.0` → `v6.17.0`)

> **Every commit below is traceable.** Click any short SHA or release tag to inspect its full diff on GitHub.

All historical forks (`StillDeadcode/affinity`, `neuromaniacMD/affinity`) and feature branches are unified on `main`.

### v6.17.0 Patches (Loom, Gufo `v0.44.0`, Lemonade & `antirez/ds4` Optimizations)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`1e7af26`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/1e7af26) · [`a1d82c3`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a1d82c3) | **10 Default-ON Optimizations + 3 Safety Fixes (`src/gpu/{hip_common.h,batch_kernels.{h,hip},expert_kernel.{hip,h},dense_gpu.hip,static_placement.hip,sampler_gpu.hip,wmma.h}`, `crates/aff-engine/src/{prefill,spec_decode}.rs`, `crates/aff-cli/src/server_mode.rs`, `crates/aff-server/src/{http,lib}.rs`, `tests/test_mxfp4_bf8_fold.hip`):** Enables `AFF_HIP_SPIN_SYNC=2`, `AFF_ROUTER_PRELOAD_MT=1`, `AFF_ROUTER_PREFILL_16T=1`, `AFF_MOE_SCATTER_K6=1`, `AFF_SKIP_L39_NONLOGIT=1`, `AFF_ENGRAM_DEC_STEAL=1`, `AFF_PCACHE_STRIDE_DEFER=1`, `AFF_PCACHE_STRIDE_BLOCKS=256`, decode-only `AFF_OVERLAP_SHEXP=2` + `AFF_ROUTER_PRE_SHEXP=2`; adds SSE error `[DONE]` fix, bitmask `logit_order_ok`, `aff_sp_scratch_epoch()` HIP Graph V2 invalidation, and Pass-2 `mxfp4_bf8_lut` (kept opt-in `AFF_MXFP4_BF8_SCALE_FOLD=0`) | **`4p_agg` UP 5/5 arms (`+0.1%..+2.9%`), `l64k pp1` UP `+7.5%..+10.2%` (`2,905–2,935 tok/s`); `bf-q2 CKPT=0` `67.28` `l16k` (`+11.8%`) / `46.40` `ce` (`+6.9%`) / `24.32 ms/vt` (`-3.1%`) / `0.13%` idle CPU**; `mix CKPT=1` `20.00` `4p`; `99.95% / 100.00% / 100.00%` `--kl-eval` top-1 agree; `21/21` CTests (`92.43 s`), `58,767` ELF (`0` spills/`flash2`), `0` `hipError` |

### v6.16.0 Patches (Regression Recovery, Post-P2 `ev_moe_done`, Pinned `RollBuf`, Coalesced WHT6 & `FAST_SUM=0` Parity)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`400a8db`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/400a8db) | **Post-Phase-2 `ev_moe_done`, HIP-Pinned `RollBuf`, Coalesced WHT6 Scales & Host Polish (`src/gpu/{static_placement,tp_allreduce,attention_gpu}.hip`, `crates/aff-pcache/src/lib.rs`, `crates/aff-engine/src/{model,prefill,spec_decode}.rs`, `crates/aff-placement/src/host_pool.rs`):** Adds `AFF_LOAN_ATTN_POST_P2=1` (records `ev_moe_done` after Phase-2 / `run_phase2_sdma_v2`), `AFF_PCACHE_PINNED_ROLL=1` (reusable unzeroed HIP-pinned `RollBuf` + `WriteTracker::in_flight_fast`), `AFF_TP_WHT6_COAL_SCALES=1` (64-bit peer scale stores), `AFF_TP_WHT6_STAGES1_LDS=1` (single-bank LDS when `stages == 1`), moves `next_eng_*` into `ModelScratch`, and routes hugepage pretouch threads to `pretouch_numa_node` | Eliminates Phase-2 PCIe 3.0 `x_down` SDMA collisions and per-checkpoint pageable alloc/zero tax; keeps `AFF_TP_WHT6_MIN_BYTES=262144`, `AFF_TP_AR_TLS_SYNC=0`, `AFF_SPEC_EMA_CLEAN_COMMIT=0`, `AFF_SPEC_EMA_CROSS_SEED=0`, and `AFF_SUFFIX_COST_PROP=0` opt-in |
| [`bb24369`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/bb24369) | **Pre-Release `--kl-eval` Parity Fix (`src/gpu/attention_gpu.hip`):** Flips `AFF_KV_COMMIT_FAST_SUM` to opt-in default-OFF so `kv_norm_commit_fp8r_coalesced_kernel` keeps the bit-identical 64-bucket sequential shuffle RMS sum | Fixes `pos=55` 1-ULP FP8R rounding flip (`+0.003544` PPL drift caused by `batch_round(1)` padding `T=1` to `nb > 1`); restores **`99.95%` (`1214-v2 q2` `1.963601`), `100.00%` (`bf-q2` `1.967846`), and `100.00%` (`mxfp4mix` `1.966579`)** top-1 agreement vs `v6.15.0` |
| [`e133a08`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e133a08) · [`b521128`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/b521128) | **`v6.16.0` Release Merge & `performance`-Governor Refresh (`docs/`, `CHANGELOG.md`, `README.md`, 4 SVGs):** Documents `v6.15.0` harness/OS root causes (`AFF_PCACHE_THINK_CKPT` typo, missing `engram` warm wait, Dec 18 Ubuntu 26.04.1 / Linux `7.0` `powersave` reset) and refreshes all canonical arms & 4 Chromium-audited SVGs under `96/96` `performance` governor | **`1214-v2 CKPT=1` `66.97` `l64k tg2` (REC) / `63.27` `l16k` / `53.12` `l4k` / `524.9k` `l64k pp2`; `bf-q2 CKPT=0` `63.63` `l4k` / `34.59 s` `suite_c`; `mix CKPT=1` `44.39` `l16k` / `42.57` `l64k` / `27.6k` `p4k pp2` (`+36%`)**; `20/20` CTests (`94.44 s`), `58,263` ELF (`0` spills/`flash2`), `0` `hipError` |

### v6.15.0 Patches (Radiance `CG=8` WHT6 Allreduce, `MXFP4_V2`, `Blackfrost-1214` Default & Radiance `v2.11.0` Comparison)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`07c0367`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/07c0367) · [`5299b81`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/5299b81) | **Radiance `CG=8` WHT6, `MXFP4_V2`, 4-Bucket EMAs, Sampler Fix & Lock-Free Emit (`src/gpu/{tp_allreduce,expert_kernel,static_placement,batch_kernels,dense_gpu,sampler_gpu}.hip`, `crates/aff-engine/src/spec_decode.rs`, `crates/aff-cli/src/server_mode.rs`, `crates/aff-placement/src/host_pool.rs`, `deploy/`):** Ports `AFF_TP_WHT6_CG8=1` (`384 B`/chunk, `kWaveCache=4`), adds `AFF_MXFP4_PREFILL_V2=1` tail-tile skip, 4-bucket `SpecEmaBuckets` (`AFF_SPEC_FINE_BUCKETS=1`), `AFF_SKIP_DRAFT_MOE_EVT=1`, `AFF_MARKOV_ZERO_FUSED=1`, `sampler_gpu` `!(p > 0.0f)` draw fix, `Rc<RefCell>` + UTF-8 fast-path SSE emit, `host_pool` mlock advisory, and promotes `Blackfrost-1214` (`--experts-from`) as default | Pass-2 `p2_cg8_full`: `70.21` `l16k` / `68.46` `l64k` / `43.55 s` `4p`; `mxfp4mix` `l16k tg2` `35.91 -> 44.30`; **`Blackfrost bf-q2` `22/24 (91.67%)` `high`-thinking** (`0` refusals, `800.76 s`) vs Radiance `v2.11.0` (`20/24 = 83.33%`, `3` refusals, `1,449.76 s`); `148/148` Rust, `20/20` CTests (`95.76 s`), `58,036` ELF (`0` spills), `0` `hipError` |
| [`003c3b9`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/003c3b9) | **Hugging Face Documentation Update (`README.md`):** Links `Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff` and updates Docker quickstart for `Blackfrost bf-q2` | Simplifies reproducible `model-bf-1214.aff` download & reassembly |

### v6.14.0 Patches (Decode Recovery, `vram_loan` Turbo, Coalesced Opt 2 & Dual-Mode Restoration)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`273c4c0`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/273c4c0) · [`876176a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/876176a) | **Opt 4a/4b/3 Rollback, Coalesced Opt 2, `vram_loan` Turbo & Scoped ViT Reclaim (`src/gpu/{dense_gpu,indexer_gpu,batch_kernels,static_placement,aff_gpu_capi}.hip`, `crates/aff-engine/src/{model,prefill,spec_decode}.rs`, `crates/aff-vision/src/vit.rs`, `deploy/`):** Rolls back `AFF_SHEXP_FUSE_GU_SWIGLU=0`, `AFF_IDX_TOPK_V3=0` (templated `idx_topk*_tie_kernel<bool V3>` so V2 uses `4 KiB` LDS), `AFF_HC_EXPAND_LDS=0`; rewrites `batch_hc_seed_draft_mapped_kernel` with coalesced `uint4` loads into `s_row0[272]` + zero-alloc `EngramRow0Prestage`; enables `AFF_LOAN_COLD_BURST=1`, `AFF_LOAN_ATTN_WINDOW=1`, `AFF_PERSIST_SPEC_EMA=1`, `1.6/3.0` hysteresis; scopes GPU-0 `b_q` ViT reclaim and guards `advise_willneed` to `<=2` shards | Cuts 11-prompt mean step latency **`-13.8%` (`148.3 -> 127.9 ms/blk`)**, recovers **`61.91` `l64k tg2` / `59.08` `l4k tg2` / `26.03 agg` (`39.34 s`) `suite_c`** on `1214-v2 CKPT=1`, **`52.58` `l64k tg2`** on `1017-q2` (`+12.9%` vs `v6.10.0`), `20/20` CTests (`95.62 s`), `0` `hipError` |

### v6.13.0 Patches (Basalt Optimizations 1–4 Default-ON)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`cd5822a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/cd5822a) | **Zero-VRAM `gfx1201` GPU ViT, Mapped DSpark + Row-0 Engram Overlap, Top-K V3 & Fused Shexp (`src/gpu/{vit_gpu,batch_kernels,indexer_gpu,dense_gpu,aff_gpu_capi}.*`, `crates/aff-{gpu,engram,engine,vision,safetensors,cli}`, `CMakeLists.txt`):** Adds `AFF_VIT_GPU=1` borrowing idle GPU-0 `b_q` (`159.25 MiB` max scratch, `0` permanent VRAM), `DraftMappedStagePod` + `prepare_engram_row0` (`AFF_DSPARK_MAPPED_INPUT=1`, `AFF_DSPARK_ENGRAM_OVERLAP=1`, `AFF_UVA_EMBED_MIN_LIVE=64`), 2-pass `idx_topk_v3` (`kTieStride=2049`, `memcmp == 0`), and `AFF_SHEXP_FUSE_GU_SWIGLU=1` / `AFF_HC_EXPAND_LDS=1` (`Opt 3/4` rolled back to opt-in in `v6.14.0`) | Live uncached `560×518` ViT encode **`5.51×` faster (`5,788.5 -> 1,051.0 ms`, `4.195 s` wall)**, `546×546` **`224.1 ms`** (`rel_l2 <= 1.60e-4`), `suite_c` TTFT faster `4/4`, `code_edit tg2` `+9.9%` (`34.32 -> 37.71`), `20/20` CTests (`98.54 s`), `0` `hipError` |

### v6.12.0 Patches (SHA-256 ViT Cache, Vision Prefix Cache, Literal Control Guard & Native `1214-v2`)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`a991b93`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/a991b93) · [`fb3342b`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/fb3342b) | **ViT SHA-256 LRU Cache, Vision `pcache`, Control-Token Guard & Hysteresis (`crates/aff-{cli,pcache,tokenizer,chat}`, `deploy/`):** Adds `VitEmbedCache` (`AFF_VIT_CACHE_CAP=64`), `build_pcache_ids` image-span tagging (`0x8000_0000`) lifting `pv_count == 0` guards, `AFF_LITERAL_USER_TOKENS=1` (`Tokenizer::encode_literal` + `SegmentKind::{Delim, Literal}`), `--placement-hysteresis 2.2 --placement-min-gain 4.5`, and native GPU-calibrated `1214-v2` (`model-uc-1214.aff`) | Repeat ViT encode `7,185.6 ms -> 0.0 ms`, Turn-2 vision `pcache` **`16.9×` (`1,487/1,499` tok cached)**, literal control-token guard `finish=stop`, churn `97% -> 59–62%`, **`1214-v2` PPL `1.963556` (`-0.90%` vs `v1`)**, `143/143` Rust, `19/19` CTests (`86.95 s`), `0` `hipError` |

### v6.11.1 Patches (Multi-Image Tool Vision, `pos0` Alignment & Remove `--repeat-penalty 1.1`)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`090cef2`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/090cef2) · [`84b0fbb`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/84b0fbb) | **Tool-Vision Alignment & Repeat-Penalty Removal (`crates/aff-{server,cli,engine}`, `deploy/`, `README.md`):** Extracts single/multi-image `image_url` attachments from `role == "tool"` messages, uses global `pos0` across `&[PrefillVision<'_>]` after prefix-cache restoration (`s.pos > 0`), honors explicit `"repeat_penalty": 1.0`, drops `--repeat-penalty 1.1` from default manifests, and documents engine-to-files compatibility matrix | Fixes multi-image tool vision and cached-turn ViT alignment; eliminates `1.1` numeric/path mutation (`0/10` mutations vs `10/10` before); `138/138` Rust (`48` suites), `0` AVX leaks (`8` binaries), `0` `hipError` |

### v6.11.0 Patches (`DeepSeek-V4.1-Flash-1214` & 34-Shard Index-Aware ViT)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`190ef1a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/190ef1a) · [`5d9c09d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/5d9c09d) · [`c4af78f`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/c4af78f) | **3-Tier `ViT::load()` & Parameterized `1214` Support (`crates/aff-vision/src/vit.rs`, `deploy/run.sh`, `docs/`):** Resolves standalone `vision.safetensors` (`0.7 ms`), `model.safetensors.index.json` filtered strictly to the `266` ViT tensors across `34` shards (`1214`, never touching Engram shards `00047`/`00048`), or legacy `00001`/`00002`; parameterizes `MODEL_PROFILE` in `deploy/run.sh` | Enables native `DeepSeek-V4.1-Flash-1214-UNCENSORED` serving with vision without canonical shard overlays (`40.84` `l64k tg2`, `2,558.7` `l64k pp1`, `71.3 s` boot, `1.9813` PPL); `137/137` Rust, `19/19` CTests (`89.47 s`), `57,419` ELF (`0` spills), `0` `hipError` |

### v6.10.0 Patches (Dual-PCIe3 SDMA Fast Startup, Decode-Only Fused GU+SwiGLU, MXFP4 PS V2 & `gfx1201` Track C)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`29c8c6d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/29c8c6d) | **`AFF_FAST_STARTUP=1` Dual-PCIe3 Batched SDMA & Parallel NUMA Boot (`crates/aff-{placement,cli,engram}`, `src/gpu/static_placement.hip`):** Single-read `HostExpertPool` + `44`-thread NUMA-0 THP pre-touch, batched dual-PCIe3 async SDMA slab + bonus upload (`1.76–1.77 s`, `6.11–6.63 GB/s`), and `24`-thread (`AFF_ENGRAM_WARM_THREADS`) NUMA-1 `PackedThp` Engram warming | Cuts startup **`-23.6%` (`102.701 s -> 78.513 s` `mxfp4mix`)**, `-19.8%` (`ckpt` `83.658 s`), `-16.3%` (`q2` `77.694 s`), with **`~8.3×` faster SDMA slab upload (`14.7 s -> 1.77 s`)** |
| [`29c8c6d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/29c8c6d) | **Decode-Only `AFF_MOE_FUSE_GU_SWIGLU=1`, `AFF_MXFP4_PS_V2=1` & `gfx1201` Track C (`src/gpu/{expert_kernel,static_placement,batch_kernels,attn_flash,attention_gpu,indexer_gpu,engram_gpu,dense_gpu}.hip`, `crates/aff-engine/src/{prefill,dspark}.rs`):** Narrow decode (`max_nt <= 16`) `expert_gemm_gu_swiglu_q8_hip`, `s_load_b128` scalar `fields` + `e8m0_to_f32` hoist, `AFF_ENGRAM_ASYNC_PER_LAYER=1`, `NT=2` `AFF_FLASH_DECODE_WAVES`, `AFF_DSPARK_Q_E4M3=1`, `AFF_DRAFT_KV_FP8_WMMA=1`, `AFF_DENSE_PINGPONG_NT1=1`, `AFF_SMALL_M_DOT2=1`, `AFF_KV_COMMIT_FAST=1`, `AFF_IDX_NT_SCORE=1`, `AFF_ENGRAM_64WG=1`, `AFF_ENGRAM_WKV_NT=1`, and `draft_head` `AFF_LMHEAD_PS_V2=1` | Sets **`mxfp4mix` cold `l4k tg2` record (`43.58` `+9.64%`, beating `v6.9` `★43.48`)**, **`CKPT=1 l16k tg2` record (`43.90★`)**, **`p4k tg2` `20.88` (`+31.49%`) / `22.88` (`+22.22%` `q2`)**, **`q2 l64k pp1` `2,656.0`**, `-7.4%..-14.2% ms/blk` (`q2`), and lowers **`--kl-eval` PPL to `1.969280`** (`-0.000443` NLL vs `v6.9`) |
| [`29c8c6d`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/29c8c6d) | **Round 1–3 Hardware Ablation Lock-Offs & `tp_allreduce` Capture Guard (`src/gpu/{tp_allreduce,static_placement,expert_kernel,attn_flash,batch_kernels}.hip`, `462da84 -> 29c8c6d`):** Reverts `AFF_PREFETCH_BESIDE=0` (`!impl_->capture_active` guard) after `diag_gv2` caught `+10–41 ms/blk` inside `AFF_DSPARK_HIP_GRAPH_V2=1`; locks `11` other regressive PCIe3/cache candidates (`AFF_PREFILL_SDMA_RING`, `AFF_DECODE_SDMA_PRESTAGE`, `AFF_ROUTER_PRE_SHEXP`, `AFF_LEAD_GATE_NONBLOCK`, `AFF_LOAN_ATTN_WINDOW`, `AFF_BONUS_EP_FULL`, `AFF_EXPERT_HALFTR_DEDUP`, `AFF_EXPERT_BUF_V2`, `AFF_MOE_LOWM_SPLITK`, `AFF_FLASH_PREFILL_2T`, `AFF_LMHEAD_PS_TARGET`) opt-in `=0` | Recovers **`+7.32%` `l64k tg2` (`40.15 -> 43.09`)** and **`+20.93%` `q2 p4k tg2` (`18.92 -> 22.88`)** vs `462da84`; **`135/135` Cargo**, **`6/6` CPU (`0.10 s`)**, **`19/19` CTests (`104.35 s`)**, **`57,419` ELF (`0` spills)**, **`0` AVX leaks**, `3,237==3,237` elastic, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError` |

### v6.9.0 Patches (ROCm CLR Bypass, Direct Coherent Signal Drain, DSpark HIP Graph V2 & Staged LM-Head WMMA)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`e4fd19a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e4fd19a) | **ROCm CLR Hot-Path Bypass, CWSR-Safe Signal Drain, P2P BAR Memset & SDMA Kick (`src/gpu/{hip_common.h,vmem.hip,dense_gpu.hip,static_placement.hip}`):** Defines single-TU TLS `aff_tls_dev_slot()` in `vmem.hip` (`AFF_FAST_HIP_DISPATCH=1`, `AFF_DEBUG_HIP_LAUNCH=0`), emits `aff_signal_drain_kernel` (`__threadfence_system()`) + `150 µs` coherent host `_mm_pause` spin (`AFF_DIRECT_SIGNAL_DRAIN=1`, CWSR-safe), consolidates finegrained P2P buffers into `1` BO + `1` coherent page/rank (`AFF_FAST_MEMSET_P2P=1`, restoring `3,315` `mxfp4mix` / `3,672` `q2` experts) with `seed_pre_identity_kernel`, `std::swap`, and `p2p_route_done_token()`, and adds `sp_stage_kick(hipEventQuery)` (`AFF_STAGE_KICK=1`) | Eliminates redundant `hipSetDevice` (`298`), `hipGetDevice` (`37`), `hipGetLastError` (`135`), sync `/dev/kfd` drains, and P2P event waits (`0` `hipError`, zero expert loss) |
| [`e4fd19a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e4fd19a) | **DSpark HIP Graph V2, MXFP4 Nibble Deinterleave, Staged BF16 WMMA LM Head & Split Flash Occupancy (`src/gpu/{dense_gpu,static_placement,expert_kernel,batch_kernels,attn_flash}.{h,hip}`):** Enables `AFF_DSPARK_HIP_GRAPH_V2=1` (`D.stream -> D.sstream` capture + pre-uploaded router biases + coherent P2P flags), load-time `mxfp4_deinterleave_u32` (`AFF_MXFP4_DEINTERLEAVE=1`), `lmhead_fp8_g128_bf16_wmma_kernel` (`AFF_LMHEAD_STAGED_WMMA=1`, `12,800 B` LDS, `waves_per_eu(8,12)`, bit-exact `lmhead_e4m3_4_to_bf16x2` at `T >= 4`), and `AFF_FLASH_DECODE_WAVES=1` `(4,6)` / `(8,16)` | Solves 9-release DSpark HIP Graph capture (`46.63 s` vs `47.80 s`, `-2.45%` probe), cuts MXFP4 `v_perm_b32` by `-50%`, lifts **`mxfp4mix` `l16k tg2` `+15.07%` (`42.29`)** & **`l64k tg1/tg2` `+12.01% / +4.30%` (`43.92 / 44.19`)** + **`ckpt=1` `p4k pp2` `+24.33%` (`24,366.2`)** |
| [`e4fd19a`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/e4fd19a) | **Paiton Render Cache, Canonical `DigitVocabTable` SAM, Monotonic `surv_ema`, `amdkfd` Preflight & 5 Ablated Gates (`crates/aff-{chat,draft,engine,cli}`, `src/gpu/{tp_allreduce,batch_kernels,attn_flash}.hip`, `.dockerignore`):** Enables `AFF_RENDER_TOKEN_CACHE=1` (`256`-entry LRU), `AFF_SAM_PROGRESSION=1` (`"0".."9999"` `DigitVocabTable`), `AFF_SPEC_QUAD_INIT=1` + monotonic `surv_ema` floor, `AFF_KFD_PREFLIGHT=1` (`gfx12xx` `GPU_MAX_HW_QUEUES=1`); gates `AFF_DEBUG_HIP_LAUNCH=0`, `AFF_FLASH_PREFILL_WAVES=0`, `AFF_TP_AR_WHT6=0` (`STAGES=1`), `AFF_HCN_V41_SINGLE_LAUNCH=0` (`+17.48 ms/blk` spin removed), and `AFF_DRAFT_CONF_STOP=0`; excludes `target` in `.dockerignore` (`-2.9 GiB`) | Sets **all-time `q2` `suite_c` record (`39.28 s`, `26.61` stream, `75.64%` acc, `316` blk `-6.78%`)** & **`q2` decode records (`55.76` `l16k`, `51.78` `l64k`, `51.70` `l4k`)**; standalone **`mxfp4mix` `suite_c` `46.27 s` (`-2.71%`, `75.73%` acc)**; **`1.970152` `--kl-eval` PPL (`99.66%` top-1 vs `v6.8.0`)**; **`134/134` Cargo**, **`6/6` CPU**, **`19/19` CTests (`147.29 s`)**, **`50,869` ELF (`0` spills)**, **`0` AVX leaks (`12` targets)**, `3,256==3,256` elastic, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, `0` `hipError` |

### v6.8.0 Patches (Holistic Prefill/Decode Speedup, Slot-Major MoE, DSpark Cost Recovery V2 & TP=2 Loan Pairing)

| Patch / Commit | Change | Measured Effect / Purpose |
|---|---|---|
| [`31ec324`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/31ec324) | **Wide Slot-Major Prefill MoE, `kEMxPitch=64` Swizzle & Narrow SwiGLU (`src/gpu/{expert_kernel,moe_plan,static_placement}.{h,hip}`):** Adds `AFF_MOE_WIDE_SLOT_MAJOR=1` (`expert_wmma_store_epilogue` `uint4` `[taken][dim]` BF16 stores + `expert_scatter_slots_wide_slot_major_kernel` `13..15` VGPR / `8,464 B` LDS for `nb_tok > 32`), `kEMxPitch = 64` `<2,2>` XOR LDS (`20,608 B` LDS → `6` waves/SIMD), and `AFF_SWIGLU_NARROW_TOK=1` (`expert_swiglu_quant_narrow_kernel` `37` VGPR / `4,256 B` LDS for `total <= 64`) | Eliminates `25x` sector amplification on `480 MiB` prefill `bydn_`; sets **`q2` `l64k` `2,654.9 / 5,449.2` (`+14.26% / +7.10%`) / `51.23` `tg2` (`+18.45%`)** and **`mxfp4mix` `2,501.0 / 5,124.5` (`+7.05% / +5.36%`)**, surges **`ckpt=1` `pp2` to `45,611.7` (`l4k` `+42.18%`) / `139,857.0` (`l16k` `+14.75%`, `44.52` `tg2`)**, lifts `q2` `l16k`/`code_edit` **`+5.0%..+6.1%` / `+17.9%`** |
| [`31ec324`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/31ec324) | **DSpark Cost-Model Recovery V2 & TP=2 Per-Class Loan Pairing (`crates/aff-engine/src/spec_decode.rs`, `crates/aff-cli/src/runtime.rs`, `src/gpu/static_placement.{h,hip}`):** Adds `AFF_SPEC_COST_RECOVERY_V2=1` (downward visited-`q` rescaling + `+35.0` slope cap, post-`dspark_seed` `step_t0`, `my_blocks <= 4` cold clamp, `0.30 / 0.15` EMA) plus `AFF_LOAN_PER_CLASS_CAND=1` / `AFF_LOAN_PAIR_SYMMETRIC=1` + same-tick `copying_cur` peer visibility + periodic `vram loan:` telemetry | Eliminates `q=1..3` lockout, cutting **`q2` `suite_c` to `40.17 s` (`26.10 tok/s` stream, `73.97%` acc, `339` blk `-8.87%`)** and setting paired **`mxfp4mix` `suite_c` record (`46.05 s`, `76.26%` acc, `314` blk `-12.29%`)** (`47.56 s` release) |
| [`31ec324`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/commit/31ec324) | **Decode Fusion, Engram `nt >= 2` P2P & Paired Hardware Ablation Gates (`src/gpu/{indexer_gpu,batch_kernels,dense_gpu,attn_flash,expert_kernel}.{h,hip}`, `crates/aff-engine/src/prefill.rs`):** Enables `AFF_IDX_DEC_V2=1`, `AFF_SMALL_M_LIVE=1`, and `AFF_ENGRAM_BF16_P2P=1` (`nt >= 2`); gates 9 regressive candidates opt-in `=0` (`AFF_Q2_PRESHUFFLE`, `AFF_*_DIRECT_B`, `AFF_MOE_GU_Z_OUTER`, `AFF_LOAN_COLD_BURST`, `AFF_LOAN_EXTRA_RANGES`, `AFF_FLASH_TOK_CAP16`, `AFF_PREFILL_UNSLICED_FLASH`) | Recovers **`+34.1%` on `suite_c`** vs `rc5` (`61.76 s -> 46.05 s`); passes `124/124` Cargo + `6/6` CPU (`0.10 s`) + `19/19` GPU+CPU CTests (`74.53 s`), `44,760` ELF (`0` spills), `0` AVX leaks (`12` targets), **`1.969857` `--kl-eval` PPL**, `3,265==3,265` elastic, `30/30` BOS, `DRY 3/3`, `func_verify 3/3`, `probe_bug567`, **`N0=100%` / `N1=100%`**, `0` `hipError` |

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
| Side-Band Prefetch Beside AR | `AFF_PREFETCH_BESIDE=0` | Opt-in disabled by default (`!impl_->capture_active` guarded in `v6.10.0`): regressed `-15.5%` to `-33.2%` in `v5.5.0` and added `+10–41 ms/blk` (`151.1 vs 110.0 ms/blk` `l64k_2`) inside `AFF_DSPARK_HIP_GRAPH_V2=1` in `v6.10.0` `diag_gv2`. |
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
| KV Commit Fast RMS Sum | `AFF_KV_COMMIT_FAST_SUM=0` | Reverted to opt-in default-OFF in `v6.16.0` (`bb24369`): `batch_round(1)` pads `T=1` to `nb > 1`, causing a 1-ULP FP8R rounding flip at `pos=55` (`+0.003544` PPL drift, `95.91%` top-1 vs `99.95%–100.00%` with sequential 64-bucket shuffle). |
| MXFP4 BF8 Scale Fold | `AFF_MXFP4_BF8_SCALE_FOLD=0` | Opt-in default-OFF in `v6.17.0`: bit-identical (`100.00%` top-1, `7.64e-18` KL) with Pass-2 `mxfp4_bf8_lut`, but remained `+1.5%` slower `ms/vt` (`31.10` vs `30.64`) and `+2.2%` slower `4p_vt` on `mxfp4mix`. |
| Placement Suffix & Miss Gates | `AFF_PLC_SUFFIX_GUARD=0`, `AFF_PREF_MISS_GATE=0` | Rejected in `v6.17.0`: starved `code_edit` of `~457` promotions (`ce2` collapsed `45.40 -> 29.02 tok/s`). |
| Userspace Busy-Spin Sync & CP Bridge | `AFF_HIP_SPIN_SYNC=2` (never `1`), `AFF_CP_BRIDGE_KERNEL=0` | Mode `1` userspace busy-spin lost `-3.3%` `4p` / `-7.4%` `l64k` (superseded by mode `2` `hipDeviceScheduleSpin`, `0.13%` idle CPU); `AFF_CP_BRIDGE_KERNEL=1` added `+2.1%` `4p_vt`. |

### Production Environment Knobs

| Variable | Value in Production | Purpose |
|---|---|---|
| `AFF_ENGRAM_WARM` | `1` | Pre-warm `188.83 GiB` NUMA-1 `PackedThp` Engram tables (`24` threads in `~39.9–44.1 s` via `AFF_FAST_STARTUP=1`) |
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

### `v6.17.0` Loom, Gufo `v0.44.0`, Lemonade & `antirez/ds4` Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_HIP_SPIN_SYNC` | **`2`** (`hipDeviceScheduleSpin`; never `1`) | Applies `hipSetDeviceFlags(hipDeviceScheduleSpin)` at device init (`-3.7%` `ce2`, `+4.3%` `p4k pp2`, `+0.7%` `4p`, `0.13%` idle CPU live on `:8000`; userspace busy-spin mode `1` regressed `-3.3%` `4p` / `-7.4%` `l64k`) |
| `AFF_ROUTER_PRELOAD_MT` / `AFF_ROUTER_PREFILL_16T` | Enabled (`1`) / Enabled (`1`) | Preloads BF16 router weights once for `2 <= b_live_ <= 16` (`n_embd % 256 == 0`) and uses `26,112 B` LDS (2 WGs/WGP) for `MAXOWN=12` prefill top-k (`-4.0%` `ce2`, `+13.4%` `p4k tg2`) |
| `AFF_MOE_SCATTER_K6` / `AFF_SKIP_L39_NONLOGIT` | Enabled (`1`) / Enabled (`1`) | Unrolls exact `k=6` MoE scatter and skips layer-39 FFN rows not needed by `per_position_head` or `dspark_taps=[37,38,39]` (`-5.4%` `ce2`, `pp1` `+0.3%..+2.4%`) |
| `AFF_ENGRAM_DEC_STEAL` | Enabled (`1`, `"0"` disables) | 1-row-per-worker `AtomicUsize` work steal in `launch_engram_chunk` for `count <= 16` (solo `ms/vt=24.17`, `4p=23.82`, `ce2=205.2 ms/b`) |
| `AFF_PCACHE_STRIDE_DEFER` / `AFF_PCACHE_STRIDE_BLOCKS` | Enabled (`1`) / **`256`** | Defers pinned `RollBuf` stride snapshots during prefill and skips the 32K mid-prefill stride sync (`l64k pp1` `+7.5%..+10.2%`, `CKPT=1` `l4k pp2` `+25.1%`; set `-e AFF_PCACHE_STRIDE_BLOCKS=64` to restore 32K mid-stride hits under `CKPT=0`) |
| `AFF_OVERLAP_SHEXP` / `AFF_ROUTER_PRE_SHEXP` | **`2`** / **`2`** (decode/verify only) | Gates shared-expert overlap and router pre-shexp strictly to decode/verify (`b_nb_ <= kNarrowTok` / `live <= 16`), keeping `moe_pref_arena` enabled on prefill (`ms/vt=24.05` combo) |
| `AFF_MXFP4_BF8_SCALE_FOLD` | Disabled (`0`, `"1"` opts in) | Opt-in MXFP4 E8M0-to-BF8 scale folding with Pass-2 `mxfp4_bf8_lut` (`100.00%` top-1 agree, `7.64e-18` KL, kept OFF due to `+1.5%` `ms/vt` on `mxfp4mix`) |
| `AFF_CP_BRIDGE_KERNEL` / `AFF_PLC_SUFFIX_GUARD` / `AFF_PREF_MISS_GATE` / `AFF_SPEC_PLAIN_COST_CLAMP` | Disabled (`0`) | Rejected in `v6.17.0` ablations (`+2.1%` `4p_vt` bridge overhead; `ce2` collapsed `45.40 -> 29.02` under placement guards; draft width dropped `9.70 -> 6.08` under cost clamp) |

### `v6.12.0` – `v6.16.0` Vision, Placement, WHT6 `CG=8`, Pinned Roll & Parity Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_VIT_GPU` / `AFF_VIT_CACHE_CAP` | Enabled (`1`) / **`64`** | Runs 32-layer BF16 DeepSeek ViT on GPU 0 borrowing idle prefill `b_q` (`159.25 MiB` max scratch, `0` permanent VRAM; `5.51×` faster uncached `560×518`, `rel_l2 <= 1.60e-4`) with SHA-256 LRU embedding cache (`0.0–4.4 ms` hits) |
| `AFF_LITERAL_USER_TOKENS` | Enabled (`1`, `"0"` disables) | Encodes untrusted user/tool strings literally (`SegmentKind::Literal`) so embedded delimiters (`<｜Assistant｜>`, `<|dsml|>`) cannot forge roles or tool calls |
| `AFF_DSPARK_MAPPED_INPUT` / `AFF_DSPARK_ENGRAM_OVERLAP` / `AFF_UVA_EMBED_MIN_LIVE` | Enabled (`1`) / Enabled (`1`) / **`64`** | Coalesced `uint4` host-mapped `DraftMappedStagePod` (`s_row0[272]`) + zero-alloc `EngramRow0Prestage` overlap; locks `MIN_LIVE=64` after `=1` regressed `l64k tg2` |
| `AFF_LOAN_COLD_BURST` / `AFF_LOAN_ATTN_WINDOW` / `AFF_LOAN_ATTN_POST_P2` | Enabled (`1`) / Enabled (`1`) / Enabled (`1`) | Promotes re-tuned `vram_loan` burst (`stride=2`, `admit=4`, `max=128`, decoupled `1.35/1.5` eviction), hides loan SDMA in the Attention window, and records `ev_moe_done` post-Phase-2 (`v6.16.0`) |
| `AFF_PERSIST_SPEC_EMA` | Enabled (`1`, `"0"` disables) | Persists speculative draft cost EMAs across turns/restarts (`v6.14.0`) |
| `AFF_TP_WHT6_CG8` / `AFF_TP_WHT6_COAL_SCALES` / `AFF_TP_WHT6_STAGES1_LDS` / `AFF_TP_WHT6_MIN_BYTES` | Enabled (`1`) / (`1`) / (`1`) / **`262144`** | Radiance `v2.11.0` `CG=8` WHT6 TP=2 allreduce (`384 B`/chunk, `kWaveCache=4`), 64-bit coalesced peer scale stores, and single-bank LDS when `stages == 1` (`v6.15.0`–`v6.16.0`) |
| `AFF_MXFP4_PREFILL_V2` / `AFF_SPEC_FINE_BUCKETS` / `AFF_SKIP_DRAFT_MOE_EVT` / `AFF_MARKOV_ZERO_FUSED` | Enabled (`1`) | Skips dead tail sub-tiles in wide `NT >= 2` MXFP4 prefill, expands `SpecEmaBuckets` to 4 context buckets, skips draft `ev_moe_done`, and fuses 1-card Markov `*own = 0ull` zeroing (`v6.15.0`) |
| `AFF_PCACHE_PINNED_ROLL` | Enabled (`1`, `"0"` disables) | Replaces per-checkpoint pageable zeroed allocations in `snapshot_roll()` with a reusable unzeroed HIP-pinned `RollBuf` + `WriteTracker::in_flight_fast` (`v6.16.0`) |
| `AFF_KV_COMMIT_FAST_SUM` / `AFF_SHEXP_FUSE_GU_SWIGLU` / `AFF_IDX_TOPK_V3` / `AFF_HC_EXPAND_LDS` | Disabled (`0`, opt-in) | Parity/regression guardrails: `FAST_SUM=1` caused `pos=55` 1-ULP FP8R drift (`+0.003544` PPL); Basalt Opt 3/4 rolled back in `v6.14.0` to restore `4 KiB` LDS Top-K V2 and 128-WG `batch_gemm_fp8_multi_hip` |
| `AFF_TP_AR_TLS_SYNC` / `AFF_SPEC_EMA_CLEAN_COMMIT` / `AFF_SPEC_EMA_CROSS_SEED` / `AFF_SUFFIX_COST_PROP` | Disabled (`0`, opt-in) | Kept OFF after `v6.16.0` Pass-1 ablations showed no gain or regressions on `code_edit` pass 1 and `math_proof` |

### `v6.10.0` Dual-PCIe3 Fast Startup, Decode MoE Fusion, Track C & Opt-In Ablation Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_FAST_STARTUP` / `AFF_ENGRAM_WARM_THREADS` | Enabled (`1`) / `24` | Loads single-read `HostExpertPool` upfront on up to `44` NUMA-0 THP pre-touch threads, uploads static/bonus slabs via batched dual-PCIe3 async SDMA (`1.76–1.77 s`, `~8.3×` faster), and warms `188.83 GiB` NUMA-1 `PackedThp` Engram tables (`-23.6%` boot on `mxfp4mix`) |
| `AFF_MOE_FUSE_GU_SWIGLU` | Enabled (`1`, narrow decode only) | Fuses Gate+Up+SwiGLU+E4M3 (`expert_gemm_gu_swiglu_q8_hip`) when `nb_tok <= 16` / `max_nt <= 16` (prefill stays unfused `MT=2, NT=4` unless `AFF_MOE_FUSE_GU_SWIGLU=2`) |
| `AFF_MXFP4_PS_V2` / `AFF_ENGRAM_ASYNC_PER_LAYER` | Enabled (`1`) / Enabled (`1`) | Scalarizes `16 B` `fields` via `s_load_b128` + hoists `e8m0_to_f32` outside `j` + 2-stage `h32` prefetch (`expert_kernel.hip`); overlaps per-layer async Engram transfers in prefill |
| `AFF_DSPARK_Q_E4M3` / `AFF_DRAFT_KV_FP8_WMMA` | Enabled (`1`) / Enabled (`1`) | Enables FP8 E4M3 query quantization (`AFF_DRAFT_FLASH=1`) and FP8 KV WMMA acceleration for DSpark draft attention |
| `AFF_DENSE_PINGPONG_NT1` / `AFF_SMALL_M_DOT2` | Enabled (`1`) / Enabled (`1`) | Enables `kPingPong` at `NT=1` (`-28` VGPRs) and `v_dot2_f32_bf16` in `batch_gemm_bf16_small_m_kernel` (`120×/blk`) |
| `AFF_KV_COMMIT_FAST` / `AFF_IDX_NT_SCORE` | Enabled (`1`) / Enabled (`1`) | Uses fast IEEE-754 bit-ceil + `v_cvt_pk_fp8_f32` + `uint32` stores in `kv_commit`, and `TH_STORE_NT` on `512 MiB` indexer scores |
| `AFF_ENGRAM_64WG` / `AFF_ENGRAM_WKV_NT` | Enabled (`1`) / Enabled (`1`) | Scales `engram_gate` from `4 -> 64` WGs (`100%` CUs), marks `75 MiB` `engram_wkv` `TH_LOAD_NT`, and uses coherent `512 KiB` P2P BAR staging |
| `AFF_LMHEAD_PS_V2` / `AFF_LMHEAD_PS_TARGET` | Enabled (`1`, draft) / Disabled (`0`) | Preshuffles FP8 LM head with FP8×FP8 WMMA on **`draft_head`**, while locking target `output.weight` in exact FP32 input precision (`AFF_LMHEAD_PS_TARGET=0`, `AFF_LMHEAD_BF16_WMMA_MIN_T=4`) |
| `AFF_PREFETCH_BESIDE` (`AFF_PREFETCH_{BLOCKS,MB}`) | Disabled (`0`, `16` / `8`) | Reverted from `1` in Round 3 `diag_gv2` and guarded `!impl_->capture_active` in `tp_allreduce.hip` after adding `+10–41 ms/blk` inside `AFF_DSPARK_HIP_GRAPH_V2=1` |
| `AFF_PREFILL_SDMA_RING` (`MIN_TOK`) / `AFF_DECODE_SDMA_PRESTAGE` | Disabled (`0`, `1024`) / Disabled (`0`) | Opt-in SDMA prefill ring (`ab_rc2`: `-25%` `l16k pp1`) and decode SDMA prestage modes 1/2 (`ab_rc3`: `36.23 -> 27.06 / 31.89` `l16k tg2`); locked `=0` on dual PCIe 3.0 x16 |
| `AFF_ROUTER_PRE_SHEXP` / `AFF_LEAD_GATE_NONBLOCK` / `AFF_LOAN_ATTN_WINDOW` / `AFF_BONUS_EP_FULL` | Disabled (`0`) | Opt-in Track A experimental gates locked `=0` after Round 1/2 ablations (`D.stream` race / placement tick starvation `2,280 -> 255` / Pass-2 serial cost) *(later promoted: `AFF_LOAN_ATTN_WINDOW=1` in `v6.14.0`, decode-only `AFF_ROUTER_PRE_SHEXP=2` in `v6.17.0`)* |
| `AFF_EXPERT_HALFTR_DEDUP` / `AFF_EXPERT_BUF_V2` / `AFF_MOE_LOWM_SPLITK` / `AFF_FLASH_PREFILL_2T` | Disabled (`0`) | Opt-in Track B/C candidates locked `=0` after Round 1 regressions (`-13%/-19%` `l4k`, GPU1 scratch/sync overhead fixed + disabled, `-4.3%` prefill occupancy) |

### `v6.9.0` ROCm CLR Bypass, CWSR-Safe Signal Drain, HIP Graph V2 & Ablation Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_FAST_HIP_DISPATCH` / `AFF_DEBUG_HIP_LAUNCH` | Enabled (`1`) / Disabled (`0`) | Short-circuits redundant hot-path `hipSetDevice`/`hipGetDevice` CLR calls via shared single-TU `aff_tls_dev_slot()` in `vmem.hip`, and gates synchronous `hipGetLastError()` launch checks behind opt-in debug mode (`AFF_DEBUG_HIP_LAUNCH=1`) |
| `AFF_DIRECT_SIGNAL_DRAIN` | Enabled (`1`, `"0"` disables) | Launches 1-thread `aff_signal_drain_kernel` (`__threadfence_system()`) at `HeadSample`/`Head`/`DraftHead`/`HcRead` and polls host `_mm_pause` for `150 µs` before falling back to `hipStreamSynchronize` (safe under `amdgpu.cwsr_enable=0`) |
| `AFF_FAST_MEMSET_P2P` / `AFF_STAGE_KICK` | Enabled (`1`) / Enabled (`1`) | Consolidates finegrained P2P buffers into `1` BO + `1` coherent page/card (`p2p_fg_slab_alloc_dev`), replaces memsets/peer copies with `seed_pre_identity_kernel`, `std::swap`, and `p2p_route_done_token()` BAR stores, and issues `hipEventQuery` SDMA doorbell kicks |
| `AFF_DSPARK_HIP_GRAPH_V2` | Enabled (`1`, `"0"` disables) | Captures TP=2 DSpark verification across `D.stream -> D.sstream -> D.stream` with pre-uploaded router biases and fixed-address P2P route flags (supersedes opt-in `AFF_DSPARK_HIP_GRAPH=0`) |
| `AFF_MXFP4_DEINTERLEAVE` | Enabled (`1`, `"0"` disables) | Deinterleaves MXFP4 nibble pairs (`mxfp4_deinterleave_u32`) in memory during load-time preshuffling (`-50%` `v_perm_b32`, zero on-disk changes) |
| `AFF_LMHEAD_STAGED_WMMA` / `AFF_LMHEAD_BF16_WMMA_MIN_T` | Enabled (`1`) / `4` | Enables `lmhead_fp8_g128_bf16_wmma_kernel` (`12,800 B` LDS, `waves_per_eu(8,12)`) with bit-exact `lmhead_e4m3_4_to_bf16x2` (`v_cvt_pk_f32_fp8` + `v_perm_b32`) for `T >= 4` |
| `AFF_FLASH_DECODE_WAVES` / `AFF_FLASH_PREFILL_WAVES` | Enabled (`1`) / Disabled (`0`) | Splits FlashAttention wave hints: decode/combine stay at `(4,6)` / `(8,16)` ON while prefill (`n > 16`) stays at `(1,16)` OFF (`=1` overflowed RDNA 4 `32 KiB` L0 vector cache) |
| `AFF_RENDER_TOKEN_CACHE` | Enabled (`1`, `"0"` disables) | Enables 256-entry LRU `RenderTokenCache` keyed by dual-64-bit `DigestKey` on `>= 512`-byte special-token-delimited spans in `aff-chat` |
| `AFF_SAM_PROGRESSION` | Enabled (`1`, `"0"` disables) | Enables canonical `DigitVocabTable` (`"0".."9999"` ASCII integers only, `<= 24` tail tokens) arithmetic progression drafting in `aff-draft` |
| `AFF_SPEC_QUAD_INIT` / `AFF_DRAFT_CONF_STOP` | Enabled (`1`) / Disabled (`0`, `tau=0.06`) | Enables gentle quadratic cost prior (`ALPHA=0.08, GAMMA=0.006`) + monotonic `surv_ema` floor restore across requests; keeps static confidence cutoff opt-in `=0` |
| `AFF_KFD_PREFLIGHT` | Enabled (`1`, `"0"` disables) | Inspects `/sys/class/kfd/kfd/topology/nodes`, PCIe BDFs, and `/sys/class/kfd/kfd/proc` contenders upfront and applies `gfx12xx` `GPU_MAX_HW_QUEUES=1` |
| `AFF_TP_AR_WHT6` / `AFF_TP_AR_WHT6_STAGES` | Disabled (`0`) / `1` | Opt-in WHT-64 Hadamard FP8 TP=2 AllReduce (`r4d_ar_oneshot_2rank_wht6`); kept `0` (`STAGES=1`) after 4-stage PCIe 3.0 syncs regressed `-5.5%..-8.8%` prefill *(superseded by `AFF_TP_WHT6_CG8=1` in `v6.15.0`)* |
| `AFF_HCN_V41_SINGLE_LAUNCH` | Disabled (`0`, `"1"` opts in) | Opt-in co-resident single-launch `hcn_v41_collapse_norm_fused_kernel`; kept `0` after 20-block agent-scope barrier spin added `+17.48 ms/blk` |

### `v6.8.0` Holistic Speedup, Slot-Major MoE, Cost Recovery V2 & Opt-In Ablation Controls

| Variable / Flag | Default Behavior | Description |
|---|---|---|
| `AFF_MOE_WIDE_SLOT_MAJOR` | Enabled (`1`, `"0"` disables) | Enables `[taken][dim]` BF16 `uint4` epilogue stores + `expert_scatter_slots_wide_slot_major_kernel` (`13..15` VGPR, `8,464 B` LDS) for `nb_tok > 32`, eliminating `25x` sector amplification on `480 MiB` `bydn_` |
| `AFF_SPEC_COST_RECOVERY_V2` | Enabled (`1`, `"0"` disables) | Rescales stale visited wide `q` buckets downward (`step_ms < cost[q]`, `+35.0` slope cap), excludes `dspark_seed` prompt-tail seeding from `step_t0`, clamps cold `my_blocks <= 4` spikes, and uses `0.30 / 0.15` EMA |
| `AFF_SWIGLU_NARROW_TOK` | Enabled (`1`, `"0"` disables) | Dispatches token-major `expert_swiglu_quant_narrow_kernel` (`37` VGPR, `4,256 B` LDS) for non-Hadamard narrow decode batches (`total <= 64` slots) |
| `AFF_IDX_DEC_V2` | Enabled (`1`, `"0"` disables) | Fuses `idx_rope_qat_quant_hip` down to `rank_n >= 1`, bypasses Layer-20 candidate pre-filter below `16,384` positions, and tunes MultiTok (`gx >= 8`) and spread (`16,385` keys) thresholds |
| `AFF_SMALL_M_LIVE` | Enabled (`1`, `"0"` disables) | Trims trailing padded columns (`n_act = n_live < nb`) on narrow F32/BF16 small-M GEMMs (`f_norm`/`hc_*_fn`, `router`, `wo_a`) with explicit zero-fill of `[n_live..nb)` |
| `AFF_ENGRAM_BF16_P2P` | Enabled (`1`, `"0"` disables; `nt >= 2` in `v6.8.0`) | Lowers Engram BF16 V-band P2P threshold from `nt >= 16` (`v6.7.0`) down to **`nt >= 2`** speculative verify blocks |
| `AFF_LOAN_PER_CLASS_CAND` / `AFF_LOAN_PAIR_SYMMETRIC` | Enabled (`1`) / Enabled (`1`) | Enables per-class `128`-entry loan candidate caches + independent per-class `evict_tick` and lockstep TP=2 `bonus_slab`/loan pairing (with same-tick `copying_cur` visibility) |
| `AFF_Q2_PRESHUFFLE` | Disabled (`0`, `"1"` opts in) | Opt-in Q2 load-time preshuffle; kept `0` on dual R9700 because `320 B` block stride misaligns `256 B` cachelines and fragments PCIe 3.0 reads |
| `AFF_Q2_DIRECT_B` / `AFF_MXFP4_PS_DIRECT_B` / `AFF_FP8_DIRECT_B` | Disabled (`0`, `"1"` opts in) | Opt-in register-direct `B` (`x8`) loads bypassing `stage_b` LDS; kept `0` after `32x` cacheline sector amplification added `+51 ms/verify-block` |
| `AFF_MOE_GU_Z_OUTER` / `AFF_LOAN_COLD_BURST` | Disabled (`0`) / Disabled (`0`) | Opt-in Z-outer `gate`→`up` scheduling (`evicts x8` between passes) and `stride=2, burst=2` cold loan refills (`doubled H2D 21.5 -> 42.7 GiB` on PCIe 3.0) *(re-tuned & promoted to `AFF_LOAN_COLD_BURST=1` in `v6.14.0`)* |
| `AFF_LOAN_EXTRA_RANGES` / `AFF_FLASH_TOK_CAP16` / `AFF_PREFILL_UNSLICED_FLASH` | Disabled (`0`) / Disabled (`0`) / Disabled (`0`) | Kept `0` to preserve `34 MiB/card` (`-4` resident experts) and `64 MiB` MALL containment on `4k` prefill |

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
| `AFF_PCACHE_STRIDE_BLOCKS` | `64` | Chunk-aligned mid-prefill prefix-cache checkpoint interval in blocks (`64` -> `33,792` tokens at chunk `2816`) *(raised to `256` with `AFF_PCACHE_STRIDE_DEFER=1` in `v6.17.0`)* |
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

A full sanitized container image containing engine source (`/opt/affinity-src`), ROCm `10.1.0-full` runtime, prebuilt `gfx1201` + portable **`AFF_CPU_ARCH=avx`** binaries, and all unit/GPU test suites (with zero credentials, API keys, host paths, or non-code local docs) is published on GitHub Container Registry (`v6.17.0` / `:latest` `sha256:2dec39508b15e735d20eae15c09e24d17ff22e85ff3cdd7adbdcefd36d3b8c13`):

```sh
docker pull ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.17.0
docker tag ghcr.io/drwolfen/deepseek-v4.1-flash-r9700-affinity:v6.17.0 deepseek-affinity:v6.17.0
```

### Building the Docker Image & Portable CPU ISA Selection

Default production toolchain is **`docker.io/rocm/dev-ubuntu-24.04:10.1.0-full`** (`Dockerfile` installs Rust `1.99.0` `--profile minimal` and builds with `-DAFF_CPU_ARCH=avx` for SandyBridge+ compatibility while dispatching AVX2/FMA/AVX512/AVX512VBMI dynamically at runtime via `AFF_CPU_ISA`):

```sh
SHORT_SHA=$(git rev-parse --short HEAD)
docker build -f Dockerfile \
  --build-arg AFF_VERSION=v6.17.0 \
  --build-arg AFF_GIT_SHA="$SHORT_SHA" \
  -t deepseek-affinity:v6.17.0 .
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
  --build-arg AFF_VERSION=v6.17.0 \
  --build-arg AFF_GIT_SHA="$SHORT_SHA" \
  -t deepseek-affinity:v6.17.0-rocm10.2 .
```

### Verification Commands

Rust workspace tests on host (`--offline --release`, all 19 crates) and CPU / offline container `ctest` (`6/6` CPU tests + ELF link audit, no GPU required):

```sh
cargo test --workspace --offline --release
docker run --rm --security-opt label=disable --entrypoint bash deepseek-affinity:v6.17.0 -c '
  ldd /opt/affinity-src/build/affinity | grep -i "not found" && exit 1 || true
  ctest --test-dir /opt/affinity-src/build -R "^(expert_heat|server|o_fp8_qdq|w4_head|suffix_draft|cpu_dispatch)$" --output-on-failure
'
```

Full GPU+CPU kernel test suite (`21/21` CTests in `deepseek-affinity:v6.17.0`, `92.43 s`, incl. `test_mxfp4_bf8_fold`; requires exclusive GPU access):

```sh
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --security-opt label=disable --entrypoint bash -e HSA_ENABLE_COREDUMP=0 \
  deepseek-affinity:v6.17.0 -c '
    ctest --test-dir /opt/affinity-src/build -E "^cargo_workspace$" --output-on-failure
  '
```

### Serving DeepSeek-V4.1-Flash

Run via [`deploy/run.sh`](deploy/run.sh) (`MODEL_PROFILE=1214-bf-q2` default, or `1214-q2`, `1214-mxfp4mix`, `1017-mxfp4mix`, `1017-q2`) or systemd unit [`deploy/deepseek-v41-affinity.service`](deploy/deepseek-v41-affinity.service) (add `--vram-elastic --vram-segment-mib 512` to enable live `/v1/vram` resizing):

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
  deepseek-affinity:v6.17.0 \
    -m /models/DeepSeek-V4.1-Flash-1214-DERISKED-aff/model-bf-1214.aff \
    --tokenizer /models/LLM-Models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8/tokenizer.json \
    --host 0.0.0.0 --port 8000 \
    --raw-completions \
    --gpu-headroom-mib 384 \
    --dspark on \
    --dspark-model /models/DeepSeek-V4.1-Flash-1214-DERISKED-aff/model-bf-1214.dspark.aff \
    --engram /models/DeepSeek-V4.1-Flash-1214-DERISKED-aff/model-bf-1214.engram \
    --engram-tables /models/LLM-Models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
    --prefix-cache-dir /models/DeepSeek-V4.1-Flash-1214-DERISKED-aff/pcache-bf-1214-q2 \
    --prefix-cache-gib 64 \
    --persistent-prefix-cache \
    --kv-size 327680 \
    --kv-commit 262144 \
    --host-pool-mib 200000 --host-pool-reserve-mib 1024 \
    --placement-strategy demand \
    --placement-hysteresis 1.6 --placement-min-gain 3.0 \
    --placement-save /models/DeepSeek-V4.1-Flash-1214-DERISKED-aff/placement-bf-1214-q2.affprof \
    --prefill-chunk-size 8192 \
    --vram-elastic --vram-segment-mib 512 \
    --default-effort 75 \
    --dry-delta 40 \
    --max-tokens-floor 0
```

Health check & live elastic VRAM control (`POST /v1/vram`, requires `--vram-elastic`):

```sh
# Health + live elastic VRAM telemetry (Blackfrost bf-q2 live :8000 example: 3,725 at boot / 3,702 post-elastic regrow; mxfp4mix holds 3,500)
curl -sS http://127.0.0.1:8000/health
# {"status":"ok","version":"v6.17.0","git_sha":"v6.17.0","resident_experts":3725,"free_vram_mib":[383,380],"vram_elastic":{"enabled":true,"reserve_mib":384,"expert_slots":3690,"expert_slots_full":3690,"expert_cache_mib":45466,"expert_cache_full_mib":45466,...}}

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

### Upstream Engine, Kernels & Copied / Adapted Code
- **Yoshi Exeler / StillDeadcode** — Upstream clean-room [**`StillDeadcode/affinity`**](https://codeberg.org/StillDeadcode/affinity) (MIT; base Rust/HIP engine architecture, `.aff` container, DSpark, Engram, dynamic placement) and [**`StillDeadcode/radiance`**](https://codeberg.org/StillDeadcode/radiance) (`radiance_ar_ext` adapted in `src/gpu/tp_allreduce.hip`, plus `v2.2`–`v2.11.0` RDNA 4 HIP kernel ports including `CG=8` WHT6 TP=2 allreduce, `exp2`/late-K FlashAttention, coalesced KV commit, radix top-K indexer, BF16×12/INT4 LM head, prefill checkpointing, `waves_per_eu` tuning, and Cactus length-faded/capped speculative acceptance).
- **`ik_llama.cpp` (Iwan Kawrakow)** ([`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp), MIT) — `IQ_K` (`IQ2_K` / `IQ3_K` / `IQ4_KS`) block-quantization lineage, grid-shift codebook concept, and bpw geometry (`src/format/aff_format.h`, `src/quant/blockquant.{h,cpp}`).
- **`llama.cpp` / `ggml`** ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), MIT) — GGUF `imatrix` layout (`src/quant/imatrix.h`), OpenAI-compatible sampling, and DRY repetition-penalty mechanics (`src/engine/sampler.h`, `src/gpu/sampler_gpu.hip`).
- **Avalon** ([`freriadoc/Avalon`](https://github.com/freriadoc/Avalon)) — MoE Down-GEMM and `TAIL_SKIP` control (`n_tokens > 16` guard, commits `e09e775`, `3370955`, `4021443`, `9e4f26f` in `src/gpu/expert_kernel.{hip,_hip.h}`).
- **Lucebox AI** ([`Luce-Org/lucebox`](https://github.com/Luce-Org/lucebox)) — Bounded replay, adaptive verify width, evaluation corpus, `amdkfd` sysfs topology/BDF & active-queue preflight (`probe_kfd_and_pcie_at`, `AFF_KFD_PREFLIGHT`), `cwsr_enable=0` host-spin drain invariant (`AFF_DIRECT_SIGNAL_DRAIN`), `64 GiB` `mlock` memory headroom guard, and KFD PID cleanup rules.
- **Strata** ([`Niko1221/Strata`](https://github.com/Niko1221/Strata)) — Runtime elastic VRAM slab shrink/regrow architecture (`VRAM_ELASTIC.md` -> native ROCm `VirtualSpan` + `POST /v1/vram`), HIP graph two-stream fork/join capture discipline (`AFF_DSPARK_HIP_GRAPH_V2`), `cwsr_enable` awareness, and 8-wave small-chunk MoE insights.
- **`radiance-r9700-qwen4`** ([`machddev/radiance-r9700-qwen4`](https://github.com/machddev/radiance-r9700-qwen4)) — Zero-spill LDS-staged BF16 WMMA LM-head kernel (`lmhead_fp8_g128_bf16_wmma_kernel`, `AFF_LMHEAD_STAGED_WMMA`) and WHT-64 Hadamard FP8 TP=2 AllReduce (`r4d_ar_oneshot_2rank_wht6`, `AFF_TP_AR_WHT6`).
- **Paiton vLLM Plugin** ([`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin)) — Content-addressed LRU token-ID render cache (`render_cache.py` -> Rust `RenderTokenCache` / `AFF_RENDER_TOKEN_CACHE` in `crates/aff-chat/src/encode.rs`).
- **SmallTide** ([`raspy135/SmallTide`](https://github.com/raspy135/SmallTide)) — Asynchronous SDMA queue doorbell kick via non-blocking event query (`sp_stage_kick` / `AFF_STAGE_KICK` in `src/gpu/static_placement.hip`) and ROCm hardware detection patterns.
- **Project Maya** ([`mw00/project-maya`](https://github.com/mw00/project-maya)) — Early async Engram prefetch, online `DraftPolicy` cost calibration (`crates/aff-engine/src/{spec_decode,prefill}.rs`), and parity-safe speculative drafting cross-checks.
- **05yuki** ([`05yuki/deepseek-v4.1-flash-1017-ktransformers`](https://github.com/05yuki/deepseek-v4.1-flash-1017-ktransformers)) — INT4 LM head, block-32 `ue8m0` E4M3 `o_fp8_qdq` alignment before `wo_a`, and DeepSeek-V4.1-Flash-1017 tool `namespace::name` encoding specifications.
- **Basalt** ([`jesdga95/basalt`](https://github.com/jesdga95/basalt)) — Inspiration for `v6.13.0` Opts 1–4 (zero-VRAM pure `gfx1201` GPU ViT via borrowed scratch `vit_gpu.hip`, host-mapped DSpark seeding + row-0 Engram overlap, 2-pass coarse+fine in-LDS Indexer Top-K V3, and fused shared-expert `GU+SwiGLU+FP8` + LDS `hc_expand`).
- **Loom / HRX** ([`ROCm/hrx-system`](https://github.com/ROCm/hrx-system)) — Selective HIP host-sync scheduling (`AFF_HIP_SPIN_SYNC=2` `hipDeviceScheduleSpin`, `0.13%` idle CPU) and `gfx1201` occupancy/CP-bridge audits (`v6.17.0`).
- **Gufo `v0.44.0`** ([`gufo-org/gufo`](https://github.com/gufo-org/gufo)) — Multi-token BF16 router weight preload (`AFF_ROUTER_PRELOAD_MT=1`), 16-thread prefill top-k (`AFF_ROUTER_PREFILL_16T=1`), unrolled `k=6` MoE scatter (`AFF_MOE_SCATTER_K6=1`), non-logit layer-39 FFN skip (`AFF_SKIP_L39_NONLOGIT=1`), and opt-in MXFP4 E8M0-to-BF8 scale folding (`v6.17.0`).
- **Lemonade** ([`lemonade-sdk/lemonade`](https://github.com/lemonade-sdk/lemonade)) — OpenAI SSE error-stream compliance (no trailing `data: [DONE]` after error payloads) and deferred prefill stride snapshots (`AFF_PCACHE_STRIDE_DEFER=1`, `AFF_PCACHE_STRIDE_BLOCKS=256`, `v6.17.0`).
- **`antirez/ds4`** ([`antirez/ds4`](https://github.com/antirez/ds4)) — Lock-free work-stealing Engram decode gathers (`AFF_ENGRAM_DEC_STEAL=1`) and bitmask finiteness sampling (`logit_order_ok`, `v6.17.0`).
- **SuffixDecoding** (Oliaro et al., [`arXiv:2411.04975`](https://arxiv.org/abs/2411.04975)) — Suffix Automaton speculative drafting (`src/engine/suffix_draft.h`, `crates/aff-draft/src/sam.rs`) and LRU session-pool LCP architecture.

### RDNA 4 / R9700 Ecosystem Research & References
- **Community RDNA 4 / Serving References:** [`zolotukhin/zinc`](https://github.com/zolotukhin/zinc) (RDNA 4 hardware architecture, grouped MoE ordering, and `UMC RAS / GECC` GDDR6 bandwidth measurements), [`patcarter883/rdna4-vllm`](https://github.com/patcarter883/rdna4-vllm) (RDNA 4 shape/alignment dispatch & register-direct WMMA audits), [`faf-net/strata-xtx`](https://github.com/faf-net/strata-xtx) (wide-chunk prefill batching & dense projection fusion validation), and [`andysalerno/r9700-serving`](https://github.com/andysalerno/r9700-serving) / [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (R9700 serving & adaptive speculative verification cross-checks).

### Models, Weights & Engineering
- **DeepSeek** for the DeepSeek-V4.1-Flash base model architecture (MLA, Engram, DSpark, sparse indexer) and reference code.
- **[Blackfrost-Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)** (`DeepSeek-V4.1-Flash-1214-DERISKED-FP8`), **[OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored)** (`DeepSeek-V4.1-Flash-1214-Uncensored`), and **[MoonMath-ai](https://huggingface.co/MoonMath-ai)** (`DeepSeek-V4.1-Flash-1017-uncensored`) for the edited model weights used by this engine.
- **`dealignai`** and **`pqhaz`** for the uncensored and abliterated base weights.
- **[Muoniolalusta](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff)** for hosting the quantized [`Blackfrost-1214-DERISKED`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-DERISKED-aff), [`1214`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff), and [`1017-MoonMath`](https://huggingface.co/Muoniolalusta/DeepSeek-V4.1-Flash-1017-MoonMath-aff) `.aff`, `mxfp4mix`, `.dspark.aff`, `.engram`, and standalone `vision.safetensors` containers.
- Transformation of Affinity into this dual-R9700-tuned engine was executed with DeepSeek-V4.1-Flash, Gemini Neon, Gemini 4 Carbon, Gemini 4 Argon, Gemini 4 Hydrogen, and Gemini Helium.
