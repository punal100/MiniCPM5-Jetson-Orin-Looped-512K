# MiniCPM5-15B-A2.5B on NVIDIA Jetson Orin Nano Super (8 GB) — Looped Transformer & 512K Context

[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters%20%26%20Overlays-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)
[![Base Model](https://img.shields.io/badge/Base%20Model-openbmb%2FMiniCPM5--15B--A2.5B-blue)](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

A portable local inference stack that upgrades **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active MoE) into a **34-effective-layer Looped Transformer** with **`512K` context** on **`8 GB` unified RAM**—without modifying official base `.gguf` weights on disk. All reasoning, coding, calibration, and precision gains live in reversible load-time sidecar files (`5.46 MiB` LoopV2 OPSD adapter + `16 MiB` F16 shared-expert overlay) verified across **NVIDIA CUDA, Apple Metal, and AMD Vulkan**.

- **Pre-trained Adapters & Overlays (~24 MB total):** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)
- **Official Unmodified Base Weights:** [openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) (`Apache-2.0`)
- **Reproducible Training & Blind-Vault Recipe:** [`docs/PHASE11_TRAINING_RECIPE.md`](docs/PHASE11_TRAINING_RECIPE.md)

---

## 1. Flagship `RC1` (`5.46 MiB`) — One-Shot Sealed Blind Vault Results

We evaluated our frozen **`5.46 MiB` LoopV2 (`r=16`) Gradient OPSD Champion** (`minicpm5_loop_rc1_opsd_r16_s400.loopbin`, `SHA-256: a817a2ea...`) once, strictly post-freeze, across **12 verified zero-overlap external benchmarks** (`0.0%` training overlap against `10,828` protected references; `4,452` total blind evaluations; `0` timeouts; greedy `T=0.0`; public `ZebraLogicBench` excluded because its ground-truth cells are redacted to `"???"`).

### Edge Reasoning Budget (`tb=700`, `max_tokens=1,536`) — `11` Wins, `1` Tie, `0` Losses vs. Base

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_1k5_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_1k5_light.png">
    <img src="assets/blind_vault_rc1_1k5_light.png" alt="One-Shot Sealed Blind Vault Results at 1.5K Edge Budget" width="100%">
  </picture>
</p>

| Zero-Overlap Benchmark (`N`) | Base 28L (`Q4_K_M`) | Pre-OPSD `V4` (`5.46 MiB`) | **Champion `RC1` (`5.46 MiB`)** | `RC1` vs. Base |
| :--- | :---: | :---: | :---: | :---: |
| **4-Olympiad Subtotal** (`AIME 25/26 + HMMT 25/26`, `123`) | `10/123 (8.1%)` | `26/123 (21.1%)` | **`29/123 (23.6%)`** | **`2.90×` (`+15.5 pp`)** |
| — `AIME 2025` / `AIME 2026*` (`30` / `30`) | `20.0%` / `3.3%` | `33.3%` / `23.3%` | **`36.7%`** / **`30.0%`** | **`+16.7 pp` / `9.0×`** |
| **`MATH-500`** (`100`) | `66.0%` | **`75.0%`** | `71.0%` | **`+5.0 pp`** |
| **`HumanEval+`** / **`MBPP+`** (`164` / `100`) | `68.3%` / `72.0%` | **`75.0%`** / **`83.0%`** | `73.8%` (`cyc=2`) / **`83.0%`** | **`+5.5 pp` / `+11.0 pp`** |
| **`Google IFEval`** / **`Multi-IF 3-Turn`** (`150` / `60`) | `78.0%` / `35.0%` | **`82.0%`** / **`41.7%`** | `78.7%` / `36.7%` | **`+0.7 pp` / `+1.7 pp`** |
| **`CoCoNot Orig`** / **`Contrast`** (`100` / `100`) | `16.0%` / `90.0%` | **`21.0%`** / **`94.0%`** | `16.0%` / `93.0%` | `tie` / **`+3.0 pp`** |
| **`SimpleQA-Verified`** Non-Hallucination (`100`) | `45.0%` (`55%` hallu) | `73.0%` (`27%` hallu) | **`74.0%` (`26%` hallu)** | **`-29.0 pp` hallu** |

### Extended `4K` Reasoning Budget (`tb=4096`, `max_tokens=6,144`) & Cross-Silicon `RC1` Parity

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_4k_fleet_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_4k_fleet_light.png">
    <img src="assets/blind_vault_rc1_4k_fleet_light.png" alt="Extended 4K Blind Vault Scaling and Cross-Silicon RC1 Verification" width="100%">
  </picture>
</p>

| Extended `4K` Suite (`N`, `0` Timeouts) | Base 28L (`4K`) | Pre-OPSD `V4` (`4K`) | **Champion `RC1` (`4K`)** | `RC1` vs. `V4` | `RC1` vs. Base `4K` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AIME 2025`** (`30`) | `14/30 (46.7%)` | `13/30 (43.3%)` | **`15/30 (50.0%)`** | **`+6.7 pp`** | **`+3.3 pp` WIN** |
| **`AIME 2026*`** (`30`) | **`17/30 (56.7%)`** | `12/30 (40.0%)` | `11/30 (36.7%)` | `-3.3 pp` | `-20.0 pp` |
| **`HMMT Feb 2025`** (`30`) | `14/30 (46.7%)` | `11/30 (36.7%)` | **`16/30 (53.3%)`** | **`+16.6 pp`** | **`+6.6 pp` WIN** |
| **`HMMT Feb 2026*`** (`33`) | `9/33 (27.3%)` | `8/33 (24.2%)` | **`10/33 (30.3%)`** | **`+6.1 pp`** | **`+3.0 pp` WIN** |
| **`MATH-500`** (`100`) | **`83/100 (83.0%)`** | `76/100 (76.0%)` | `82/100 (82.0%)` | **`+6.0 pp`** | `-1.0 pp` |
| **`HumanEval+`** (`164`) | **`134/164 (81.7%)`** | `132/164 (80.5%)` | `133/164 (81.1%)` | **`+0.6 pp`** (`-6` cyc) | `-0.6 pp` (`-2` cyc) |
| **`MBPP+`** (`100`) | `83/100 (83.0%)` | `82/100 (82.0%)` | **`86/100 (86.0%)`** | **`+4.0 pp`** | **`+3.0 pp` WIN** |
| **Total (`487` Zero-Overlap Tasks)** | **`354/487 (72.7%)`** | `334/487 (68.6%)` | **`353/487 (72.5%)`** | **`+19` tasks (`+3.9 pp`)** | **Wins `4/7` suites** |

*Honest Multi-Budget Note: `RC1` was trained exclusively at `tb=700` to maximize edge efficiency. Even out-of-distribution at `4K`, gradient `OPSD` lifts `V4` by `+19` tasks (`+6.5 pp` across 4 Olympiads) and wins `4/7` suites vs. Base `4K`, while `AIME 2026` (`cyc=8` vs. Base `cyc=2`) identifies the exact long-cap frontier for our next training cycle.*

### Same `5.46 MiB` `RC1` Adapter Verified Across 5 Silicon Architectures (Zero Retraining)

| Device & Backend | Full-42 (`tb=700`) | Unseen `hfval` (`0` to) | TruthRL `dev32` (`0%` fref) | Multi-Effort (`256→4K`) |
| :--- | :---: | :---: | :---: | :---: |
| **NVIDIA Jetson Orin Nano Super (8 GB CUDA)** | `39/42 (92.9%)` | **`37/48 (77.1%)`** | **`22/32 (68.8%)`** | **`32/32 (100%, 0 cyc)`** |
| **Apple iPhone 17 Pro Max (12 GB Metal 4)** | **`41/42 (97.6%, 0% cyc)`** | `35/48 (72.9%, 0% cyc)` | — (`5.55 GiB` peak) | — |
| **Apple MacBook Air M1 (8 GB Metal)** | **`41/42 (97.6%, 0% cyc)`** | `35/48 (72.9%)` | **`23/32 (71.9%)`** | **`32/32 (100%, 0 cyc)`** |
| **AMD Ryzen 3400GE + Vega 11 (16 GB Vulkan)** | `40/42 (95.2%)` | `69/100 (69.0%)` *(Base `hfval48`: `33/48`, `43.8%` cyc)* | `21/32 (65.6%, 4 cyc)` *(Base: `9` cyc)* | **`32/32 (100%, 0 cyc)`** |
| **Desktop RTX 3060 Ti (8 GB CUDA + 64 GB RAM)** | `40/42 (95.2%, 0% cyc)` | **`37/48` · `72/100`** *(Base: `35/48`, `70/100`)* | `21/32 (65.6%)` | **`32/32 (100%, 0 cyc)`** |

---

## 2. NVIDIA Jetson Orin Nano Super (8 GB) — Baseline vs. Final Stack

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/accuracy_comparison_light.png">
    <img src="assets/accuracy_comparison_light.png" alt="42-Task Quality Breakdown on 8 GB NVIDIA Jetson Orin Nano Super" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed_vs_accuracy_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/speed_vs_accuracy_light.png">
    <img src="assets/speed_vs_accuracy_light.png" alt="Decode Speed vs. Reasoning Accuracy Frontier on 8 GB Jetson" width="100%">
  </picture>
</p>

| Profile (`scripts/jetson_serve.sh`) | Configuration | Prefill | Decode (Peak) | Full-42 | Cycle % | Peak RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Bit Flagship (`q4_looped --think-budget 700`)** | `Q4_K_M-LCO` + LoopV2 `RC1` (`5.46 MiB`) + `16 MiB` F16 Overlay | `14.5 t/s` | **`9.78 t/s`** | **`39–42/42`** (`RC1`/`v2`) | **`0.0%`** | `6.70 GiB` |
| **4-Bit Unbudgeted (`q4_looped`, Apache-2.0)** | `Q4_K_M-LCO` + `spsa_v1.loopbin` + Think-Only Early Exit | `14.5 t/s` | **`10.95 t/s`** (`12.5`) | `37/42 (88.1%)` | **`0.0%`** | `6.68 GiB` |
| **3-Bit Balanced (`Q3_gud` Looped)** | `Q3_gud-LCO` + Looped Adapter + F16 Overlay (`tb=700`) | `24.5 t/s` | **`10.78 t/s`** | `39/42 (92.9%)` | **`0.0%`** | **`6.33 GiB`** |
| *2-Bit Speed-Only (`IQ2_M` + DSpark, reduced quality)* | *0%-NVMe `IQ2_M` + `DSpark` draft (optional fast tier)* | *`100.7 t/s`* | *`23.75 t/s` (`36.85`)* | *`36/42 (85.7%)`* | *`0.0%`* | *`7.10 GiB`* |
| **512K Long-Context (`q4_looped_512k`)** | 4-Bit Looped + `--kvq` Two-Tier KV + NVMe `O_DIRECT` | `144.6 t/s` (`10K`) | `0.9–2.4 t/s` | `10K 6/6` · `32K 3/3` | **`0.0%`** | `7.09 GiB` |
| *Non-Looped 4-Bit Baseline (Comparison)* | *Stock 28L `Q4_K_M-LCO` without looping* | *`17.3 t/s`* | *`13.38 t/s`* | *`34/42 (81.0%)`* | *`0.0%`* | *`6.65 GiB`* |

---

## 3. Cross-Architecture Edge Fleet & `512K` Context on `8 GB` RAM

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fleet_cross_device_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/fleet_cross_device_light.png">
    <img src="assets/fleet_cross_device_light.png" alt="Cross-Architecture Fleet Verification Across Edge Devices" width="100%">
  </picture>
</p>

| Device & Backend | 4-Bit (`Q4_K_M`) Peak | 3-Bit (`Q3_gud`) | 2-Bit (`IQ2_M`) | Companion Repo |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Jetson Orin Nano Super (8 GB CUDA)** | **`42/42` (`v2`) · `37/48` (`RC1`)** · `9.78 t/s` | `39/42` · `10.78 t/s` | `36/42` · `23.75 / 36.85 t/s` | *(this repo)* |
| **Apple iPhone 17 Pro Max (12 GB Metal 4)** | **`41/42` (`RC1`, `0%` cyc)** · `7.94 / 10.64 t/s` | `37/42` · `8.54 t/s` | `33/42` · `17.16 / 25.77 t/s` | [MiniCPM5-iPhone17PM-12GB](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB) · [iOS App](https://github.com/punal100/MiniCPM5-iOS-App) |
| **Apple MacBook Air M1 (8 GB Metal)** | **`41/42` (`RC1`) · `23/32` TruthRL** · `4.28–5.77 t/s` | `39/42` · `7.10 t/s` | `36/42` · `7.96 / 12.81 t/s` | [MiniCPM5-Mac-M1-8GB](https://github.com/punal100/MiniCPM5-Mac-M1-8GB) |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (Vulkan)** | **`42/42` (`v3`) · `40/42` (`RC1`)** · `9.63 t/s` | `39/42` · `10.63 t/s` | `34/42` · `10.48 t/s` | [MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) |
| **AMD Ryzen 3400GE + Quadro P600 (2 GB CUDA)** | **`41/42` · `37/48` · `70/100`** · `10.46 t/s` (`727 MiB` VRAM) | — | — | [MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB) |
| **3-Way Hybrid (CPU + Vega 11 + P600)** | **`38/42`** · `9.35 / 11.16 t/s` · `0%` cyc | — | — | [MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600) |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/context_512k_scaling_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/context_512k_scaling_light.png">
    <img src="assets/context_512k_scaling_light.png" alt="512K Context Scaling on 8 GB Jetson Unified RAM" width="100%">
  </picture>
</p>

| Context Length | Prefill Speed | Cold Reload | Peak RAM | NVMe KV File | NIAH Recall |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`10K`** (`10,240`) | `90.2–144.6 tok/s` | **`75.8 ms`** | `6.66 GiB` | `184 MiB` | **`6/6` (100%)** live & cold reload |
| **`32K`** (`32,837`) | **`124.6–126.6 tok/s`** | — | `6.55 GiB` | `577 MiB` | **`3/3` (100%)** |
| **`128K`** (`131,109`) | `81.7 tok/s` | — | `6.71 GiB` | `2.25 GiB` | **`3/3` (100%)** core recall |
| **`256K`** (`262,107`) | `55.6 tok/s` | — | `6.88 GiB` | `4.50 GiB` | `1/3` exact (`90%` depth) |
| **`512K`** (`512,006`) | `34.2 tok/s` | **`2.81 s`** | **`7.09 GiB`** | `8.77 GiB` | **0 OOM** (`310 ms` snapshot save) |

---

## 4. Core Engine Components

- **Unified-Memory CUDA + `io_uring` NVMe Streaming (`engines/patches/minicpm5-jetson-full.patch`):** Zero-copy page-aligned buffers (`91.64 GB/s` GPU read) + `O_DIRECT` `io_uring` (`2,336 MB/s` NVMe) + cold-start expert prewarming (`+55.8%` Turn-1 speed).
- **Looped Transformer Engine (`engines/patches/minicpm5-loop.h`, `minicpm5-moe.cpp`, `llama-context.cpp`):** Loops `L12..L17` twice (`34L` effective) with zero extra KV RAM, per-slot concurrent `seq_states[64]`, `<0.3 ms` live hot-reload, anti-empty-answer guard, and cached CUDA-graph early exit.
- **Load-Time 16-Bit Shared-Expert Overlay (`engines/patches/minicpm5-wsp.h`):** Promotes shared-expert down-projections in `L20..27` (`+16 MiB`) to native `F16` from official BF16 weights without touching the 4-bit GGUF on disk.
- **Two-Tier `--kvq` Compressed KV Cache:** Ports MIT-licensed `JetBrains-Hardware/llama.cpp` `K2V1` whitening + Ampere MMA FlashAttention onto a `0 MiB`-RAM NVMe Tier-2 store with instant binary snapshots.
- **Decontaminated RLVR + Gradient OPSD (`looped/`, `docs/PHASE11_TRAINING_RECIPE.md`):** End-to-end training & evaluation code (`train_loop_v2_opsd.py`, `train_loop_v2_olora.py`, `eval_v3_checks.py`, `eval_v4_dev32.py`).

---

## 5. Quick Start (NVIDIA Jetson Orin Nano Super)

```bash
git clone https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K.git /home/nvidia/llm-workspace
cd /home/nvidia/llm-workspace
./scripts/jetson_env.sh                    # Unlock MAXN / Super clocks
./scripts/jetson_download_models.sh        # Official OpenBMB Q4_K_M-LCO + RC1 (5.46 MiB) + F16 overlay
./scripts/jetson_build_engine.sh           # Build patched CUDA llama-server (LoopV2 seq64)

# Launch OpenAI-compatible server on :8080:
./scripts/jetson_serve.sh q4_looped --think-budget 700  # Recommended flagship (RC1 + F16 overlay)
./scripts/jetson_serve.sh q4_looped_512k                # 512K context on 8 GB unified RAM
./scripts/jetson_serve.sh q4_looped_fast                # Cached CUDA-graph dynamic early exit

# Run the 42-task deterministic benchmark suite:
python3 benchmarks/eval_suite.py --suite full --exp-id my_run --max-tokens 1024
```

---

## Licenses & Attribution

- **Repository, `spsa_v1.loopbin`, `wsp_03_shexp65.wspbin`, `ovl_set1_shexp20_27_bf16.f16ovl`:** [Apache License 2.0](LICENSE).
- **Base Model:** [OpenBMB `MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Inference Engine & Two-Tier KV Cache:** [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni) / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT) and [`JetBrains-Hardware/llama.cpp`](https://github.com/JetBrains-Hardware/llama.cpp) (`--kvq`, MIT, Stanislav Erokhin & Vladimir Sotnikov).
- **Research Adapters (`minicpm5_loop_rc1_opsd_r16_s400.loopbin`, `jetson_stageb_v1.loopbin`, `rlvr_v1.loopbin`):** Trained on decontaminated public datasets; see [`docs/HF_RL_DATASETS_SPEC.md`](docs/HF_RL_DATASETS_SPEC.md) for per-dataset licenses. Use `spsa_v1.loopbin` where strict commercial Apache-2.0 is required.
