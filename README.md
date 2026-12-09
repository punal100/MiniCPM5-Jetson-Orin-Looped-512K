# MiniCPM5-15B-A2.5B on NVIDIA Jetson Orin Nano Super (8 GB CUDA) — Looped 34-Layer Stack & `512K` Context

[![Main Core Repo](https://img.shields.io/badge/Main%20Core%20Repo-MiniCPM5--Looped--512K-1D4ED8?logo=github)](https://github.com/punal100/MiniCPM5-Looped-512K)
[![Main HF Hub (Apache-2.0)](https://img.shields.io/badge/Hugging%20Face-MiniCPM5--Looped--15B--A2.5B%20(Apache--2.0)-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
[![Base Model](https://img.shields.io/badge/Base%20Model-openbmb%2FMiniCPM5--15B--A2.5B-blue)](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

> **Dedicated Hardware Deployment Repository — NVIDIA Jetson Orin Nano Super (8 GB Unified RAM, CUDA `sm_87`)**
> Looking for the hardware-agnostic custom looped model core, cross-silicon engine patches, training stack, or other hardware targets? Go to our **Main Core Repository**: [**`punal100/MiniCPM5-Looped-512K`**](https://github.com/punal100/MiniCPM5-Looped-512K) and our **Main `100% Apache-2.0` Hugging Face Hub**: [**`punalmanalan/MiniCPM5-Looped-15B-A2.5B`**](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B).

Turnkey **`$249` NVIDIA Jetson Orin Nano Super (8 GB)** build scripts, `CUDA0_ZeroCopy` + `O_DIRECT` `io_uring` NVMe streaming launcher, **`512K` tiered KV-cache (`7.09 GiB` peak RAM)** runtime, and verified Jetson benchmarks for **OpenBMB `MiniCPM5-15B-A2.5B`** (`15B` total / `2.5B` active MoE, 34-effective-layer Looped Transformer).

- **Main Core Repository (Architecture, Patches & Training):** [punal100/MiniCPM5-Looped-512K](https://github.com/punal100/MiniCPM5-Looped-512K)
- **Main `100% Apache-2.0` Adapters & Overlays (Recommended):** [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) *(Jetson `Apache-2.0` Step-0 verified: `40/42 = 95.2%`, `10/10` Code, `12/12` Hallu, `8/8` Rep, `0.0%` cyc, `58.0 °C`)*
- **Legacy Research-Only Archive (`v1.1`, `CC-BY-NC-4.0`):** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)
- **Official Unmodified Base Weights (`Apache-2.0`):** [openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF)

---

## 1. Model Landscape: How `MiniCPM5-15B` Compares to Same-Size & 2× Larger Open Models

Why build an `8 GB` edge stack around `MiniCPM5-15B-A2.5B`? In official full-precision (BF16) evaluations, its 15B / 2.5B-active MoE base outperforms similar-size dense models (`9B–12B`) and rivals or surpasses several **2× larger `26B–35B` models** that require `16–32 GB` of memory even when 4-bit quantized.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/model_landscape_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/model_landscape_comparison_light.png">
    <img src="assets/model_landscape_comparison_light.png" alt="Model Landscape: Base Intelligence Density and Weight Footprint Across Open-Weight Tiers" width="100%">
  </picture>
</p>

### Full-Precision (BF16) Published Benchmarks vs. Peer & 2× Larger Models

*All scores below are official published BF16 evaluations with unconstrained thinking budgets, cited directly from each model's Hugging Face model card (for apples-to-apples 4-bit edge-budget results, see Section 3).*

| Model | Total / Active Params | BF16 Size *(4-Bit Est.)* | Fits `8 GB` RAM? | AIME 2025 | AIME 2026 | HMMT Feb '26 | LiveCodeBench v6 | GPQA Diamond | MMLU-Pro | SWE-Bench Verified | 36-Bench Avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MiniCPM5-15B-A2.5B`** *(our base)* | **`15B` / `2.5B`** MoE | `28.0 GiB` (**`8.5 GiB`**) | **Yes** (`6.7 GiB` peak) | **`97.3`** | **`95.8`** | **`90.0`** | `82.1` | `84.4` | `83.5` | `68.4` | **`64.4`** |
| *Same / Similar-Size Models (`4B–12B`)* | | | | | | | | | | | |
| `Qwen3.5-9B` | `9B` / `9B` Dense | `~18 GiB` (`~5.5 GiB`) | Yes | `86.3` | `87.9` | `71.6` | `65.1` | `80.6` | `81.6` | `59.8` | `53.7` |
| `Gemma 4 12B` | `12B` / `12B` Dense | `~24 GiB` (`~7.5 GiB`) | Tight | `81.9` | `82.1` *(77.5†)* | `63.8` | `72.0` | `75.3` *(78.8†)* | `77.2` | `44.2` | `51.9` |
| `Gemma 4 E4B` | Edge Multimodal | `~16 GiB` (`~5 GiB`) | Yes | — | `42.5`† | — | `52.0`† | `58.6`† | `69.4`† | — | — |
| *~2× Larger MoE Models (`26B–35B`)* | | | | | | | | | | | |
| `Gemma 4 26B-A4B` | `26B` / `3.8B` MoE | `48.1 GiB` (`~15 GiB`) | No (`16+ GB`) | `88.3` | `87.5` *(88.3†)* | `76.0` | `76.0` *(77.1†)* | `79.2` *(82.3†)* | `83.9` *(82.6†)* | `58.4` | `55.1` |
| `Qwen3-30B-A3B` *(Thinking-2507)* | `30B` / `3B` MoE | `~60 GiB` (`~18 GiB`) | No (`24+ GB`) | `85.0`§ | — | — | `66.0`§ | `73.4`§ | `80.9`§ | — | — |
| `Qwen3.5-35B-A3B` | `35B` / `3B` MoE | `~70 GiB` (`~20 GiB`) | No (`24+ GB`) | `91.9` | `91.7` | `78.0` | `74.5` | `84.5` | `85.0` | `66.4` | `58.7` |
| `Qwen3.6-35B-A3B` | `35B` / `3B` MoE | `~70 GiB` (`~20 GiB`) | No (`24+ GB`) | `92.3` | `89.2` | `80.9` | `73.0` | `84.1` | `84.7` | `67.8` | `59.9` |
| `Qwen4-35B-A3B` *(Dec 2026)* | `35B` / `3B` MoE *(+20B n-gram)* | `105.8 GiB` *(split `~16–20 GiB`)* | No (`24+ GB`) | — | — | — | — | `86.9`‡ | — | *DeepSWE `61.8`*‡ | *NL2Repo `51.7`*‡ |
| *~2× Larger Dense Models (`27B–31B`)* | | | | | | | | | | | |
| `Gemma 3 27B` *(no think)* | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | — | `20.8`† | — | `29.1`† | `42.4`† | `67.6`† | — | — |
| `Gemma 4 31B` | `31B` / `31B` Dense | `58.3 GiB` (`~18 GiB`) | No (`24+ GB`) | — | `89.2`† | — | `80.0`† | `84.3`† | `85.2`† | — | — |
| `Qwen3.5-27B` | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | `92.3` | `93.1` | `81.4` | `81.9` | `85.8` | **`85.8`** | `70.2` | `63.2` |
| `Qwen3.6-27B` | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | `92.9` | `94.4` | `84.5` | `79.4` | `84.2` | `85.7` | **`70.7`** | `63.0` |
| `Qwen3.8-27B` *(Dec 2026)* | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | — | — | — | **`90.3`**§ | **`89.2`**§ | — | *SWE-Pro `61.7`*§ | *NL2Repo `42.3`*‡ |

*Sources: Primary 36-benchmark columns from OpenBMB's official `MiniCPM5-15B-A2.5B` model card; `†` Google DeepMind `Gemma 4` model cards; `‡` Alibaba `Qwen4-35B-A3B` model card (for context, `MiniCPM5-15B` BF16 scores `27.3` on NL2Repo and `26.2` on AutomationBench vs. `Qwen4-35B-A3B`'s `51.7` and `57.9` at `3.8×` the BF16 footprint); `§` Alibaba `Qwen3-30B-A3B-Thinking-2507` and `Qwen3.8-27B` model cards.*

---

## 2. Precision Formats on `MiniCPM5-15B`: BF16 vs. 8-Bit (`Q8_0`) vs. 4-Bit Looped v1.1

Compressing `MiniCPM5-15B-A2.5B` from `28.0 GiB` BF16 to `4-bit` lets it run on `$249` `8 GB` edge boards, laptops, and phones—but **stock 4-bit suffers sharp reasoning collapse and overthinking loops under practical edge token budgets**. Our reversible `5.46 MiB` Looped 34-Layer `v1.1` adapter + `16 MiB` FP16 shared-expert overlay closes much of that gap without inflating memory or touching base weights.

| Precision & Stack | Disk Size | Min RAM / Hardware | 8 GB Jetson Decode | Quality Summary (Verified Measurements) |
| :--- | :---: | :---: | :---: | :--- |
| **Original BF16** *(unquantized)* | `27.95 GiB` | `32+ GB` GPU | Does not fit | Official unconstrained ceiling (`97.3%` AIME '25, `82.1%` LCB v6, `64.4` 36-bench avg). |
| **8-Bit (`Q8_0` / INT8)** *(stock 28L)* | `14.87 GiB` | `16–24 GB` *(or slow NVMe)* | `3.64 tok/s` (`7.05 GiB`) | `3.7×` slower than 4-bit on `8 GB` Jetson; `12/16 (75.0%, 6.3% loops)` on quick gate. Looped 8-bit eliminates loops (`0%`, `3.1–3.4 tok/s`). |
| **Stock 4-Bit (`Q4_K_M`, 28 layers)** | `8.56 GiB` | **`8 GB`** *(NVMe streaming)* | `13.38 tok/s` (`6.65 GiB`) | `34/42 (81.0%)` local suite; **`8.1%`** 4-Olympiad avg & **`55%` SimpleQA hallucinations** at `700`-token edge cap; **`43.8%` loops** on AMD unseen-48. |
| **Ours: 4-Bit Looped 34-Layer `v1.1`** *(recommended)* | **`8.58 GiB`** *(+`22 MiB` sidecars)* | **`8 GB`** *(CUDA / Metal / Vulkan)* | **`9.78 tok/s`** (`6.70 GiB`) | **Sweeps Stock 4-bit `11` wins, `1` tie, `0` losses** on 12 public zero-overlap benchmarks at `700`-token cap (**`2.90×`** Olympiads, **`-29.0 pp`** hallucinations); **wins `4/7` at `4K` cap**; `39–41/42` across 5 chips. |
| **Ours: 3-Bit Looped (`Q3_gud` + FP16 overlay)** | `6.37 GiB` | **`8 GB`** *(low RAM)* | **`10.78 tok/s`** (`6.33 GiB`) | `39/42 (92.9%)` across Jetson, Mac M1 & AMD; `66/100` unseen coding & math; `0%` loops. |
| **Ours: 2-Bit Speed Tier (`IQ2_M` + DSpark draft)** | `5.65 GiB` | **`8 GB`** *(0% NVMe)* | **`23.75 tok/s`** (`36.85` peak) | Speed-prioritized tier (`36/42 = 85.7%`, `61/100` unseen, `0%` loops). |

---

## 3. Controlled Head-to-Head Results — Zero-Overlap Public Benchmarks

All models below use the **exact same unmodified 4-bit `Q4_K_M` base weights**, identical chat template, greedy decoding (`T=0.0`), and **12 verified external benchmarks with `0.0%` overlap against training data** (`4,452` total evaluations, `0` timeouts; public `ZebraLogicBench` was excluded because its hosted ground-truth grid cells are redacted to `"???"`).

### A. Edge Reasoning Budget (`700`-Token Thinking Cap, `1,536` Max Tokens) — `11` Wins, `1` Tie, `0` Losses vs. Stock 4-Bit

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_1k5_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_1k5_light.png">
    <img src="assets/blind_vault_rc1_1k5_light.png" alt="Zero-Overlap Public Benchmarks at 700-Token Edge Budget" width="100%">
  </picture>
</p>

| Zero-Overlap Benchmark (`N`) | Stock 28L (4-Bit) | Looped 34L (RL-Only, `5.46 MiB`) | **Looped 34L `v1.1` (`5.46 MiB`)** | `v1.1` vs. Stock 4-Bit |
| :--- | :---: | :---: | :---: | :---: |
| **4-Olympiad Subtotal** (`AIME 25/26 + HMMT 25/26`, `123`) | `10/123 (8.1%)` | `26/123 (21.1%)` | **`29/123 (23.6%)`** | **`2.90×` (`+15.5 pp`)** |
| — `AIME 2025` / `AIME 2026*` (`30` / `30`) | `20.0%` / `3.3%` | `33.3%` / `23.3%` | **`36.7%`** / **`30.0%`** | **`+16.7 pp` / `9.0×`** |
| — `HMMT Feb 2025` / `HMMT Feb 2026*` (`30` / `33`) | `3.3%` / `6.1%` | **`13.3%`** / **`15.2%`** | **`13.3%`** / **`15.2%`** | **`+10.0 pp` / `+9.1 pp`** |
| **`MATH-500`** (`100`) | `66.0%` | **`75.0%`** | `71.0%` | **`+5.0 pp`** |
| **`HumanEval+`** / **`MBPP+`** (`164` / `100`) | `68.3%` / `72.0%` | **`75.0%`** / **`83.0%`** | `73.8%` / **`83.0%`** | **`+5.5 pp` / `+11.0 pp`** |
| **`Google IFEval`** / **`Multi-IF 3-Turn`** (`150` / `60`) | `78.0%` / `35.0%` | **`82.0%`** / **`41.7%`** | `78.7%` / `36.7%` | **`+0.7 pp` / `+1.7 pp`** |
| **`CoCoNot Orig`** / **`Contrast`** (`100` / `100`) | `16.0%` / `90.0%` | **`21.0%`** / **`94.0%`** | `16.0%` / `93.0%` | `tie` / **`+3.0 pp`** |
| **`SimpleQA-Verified`** Non-Hallucination (`100`) | `45.0%` (`55%` hallu) | `73.0%` (`27%` hallu) | **`74.0%` (`26%` hallu)** | **`-29.0 pp` hallucinations** |

### B. Extended `4K` Thinking Budget (`4,096`-Token Cap, `6,144` Max Tokens) & Cross-Silicon Portability

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_4k_fleet_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_4k_fleet_light.png">
    <img src="assets/blind_vault_rc1_4k_fleet_light.png" alt="Extended 4K Reasoning Scaling and Cross-Silicon Portability" width="100%">
  </picture>
</p>

| Extended `4K` Suite (`N`, `0` Timeouts) | Stock 28L (4-Bit, `4K`) | Looped 34L (RL-Only, `4K`) | **Looped 34L `v1.1` (`4K`)** | `v1.1` vs. RL-Only | `v1.1` vs. Stock `4K` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AIME 2025`** (`30`) | `14/30 (46.7%)` | `13/30 (43.3%)` | **`15/30 (50.0%)`** | **`+6.7 pp`** | **`+3.3 pp`** |
| **`AIME 2026*`** (`30`) | **`17/30 (56.7%)`** | `12/30 (40.0%)` | `11/30 (36.7%)` | `-3.3 pp` | `-20.0 pp` |
| **`HMMT Feb 2025`** (`30`) | `14/30 (46.7%)` | `11/30 (36.7%)` | **`16/30 (53.3%)`** | **`+16.6 pp`** | **`+6.6 pp`** |
| **`HMMT Feb 2026*`** (`33`) | `9/33 (27.3%)` | `8/33 (24.2%)` | **`10/33 (30.3%)`** | **`+6.1 pp`** | **`+3.0 pp`** |
| **`MATH-500`** (`100`) | **`83/100 (83.0%)`** | `76/100 (76.0%)` | `82/100 (82.0%)` | **`+6.0 pp`** | `-1.0 pp` |
| **`HumanEval+`** (`164`) | **`134/164 (81.7%)`** | `132/164 (80.5%)` | `133/164 (81.1%)` | **`+0.6 pp`** (`-6` loops) | `-0.6 pp` (`-2` loops) |
| **`MBPP+`** (`100`) | `83/100 (83.0%)` | `82/100 (82.0%)` | **`86/100 (86.0%)`** | **`+4.0 pp`** | **`+3.0 pp`** |
| **Total (`487` Zero-Overlap Tasks)** | **`354/487 (72.7%)`** | `334/487 (68.6%)` | **`353/487 (72.5%)`** | **`+19` tasks (`+3.9 pp`)** | **Wins `4/7` suites** |

*Multi-budget analysis: `v1.1` was trained exclusively at a `700`-token thinking cap for edge responsiveness. Even out-of-distribution at `4K`, on-policy self-distillation lifts the RL-only looped adapter by `+19` tasks (`+6.5 pp` across the four Olympiads) and wins `4/7` benchmarks over stock 4-bit. The remaining `AIME 2026` gap (`8` repetition loops vs. `2` for stock) is the primary target of our next multi-budget `4K` training cycle.*

### C. Identical `5.46 MiB` `v1.1` Adapter Verified Across 7 Hardware Targets (Zero Retraining)

| Hardware Target & Backend | 42-Task Local Suite | Unseen Code & Math (`0` Timeouts) | Honesty & Abstention (`32` Tasks) | Thinking-Budget Scaling (`256→4K`) |
| :--- | :---: | :---: | :---: | :---: |
| **NVIDIA Jetson Orin Nano Super (8 GB CUDA)** | `39/42 (92.9%)` | **`37/48 (77.1%)`** | **`22/32 (68.8%, 0% false refusals)`** | **`32/32 (100%, 0 loops)`** |
| **Apple iPhone 17 Pro Max (12 GB Metal 4)** | **`41/42 (97.6%, 0% loops)`** | `35/48 (72.9%, 0% loops)` | — *(`5.55 GiB` peak RSS)* | — |
| **Apple MacBook Air M1 (8 GB Metal)** | **`41/42 (97.6%, 0% loops)`** | `35/48 (72.9%)` | **`23/32 (71.9%, 0% false refusals)`** | **`32/32 (100%, 0 loops)`** |
| **AMD Ryzen 3400GE + Vega 11 (16 GB Vulkan)** | `40/42 (95.2%)` | `69/100 (69.0%)` *(Stock 48-task: `33/48`, `43.8%` loops)* | `21/32 (65.6%, 4 loops vs. Stock 9)` | **`32/32 (100%, 0 loops)`** |
| **NVIDIA RTX 3060 Ti (8 GB CUDA)** | `40/42 (95.2%, 0% loops)` | **`37/48` · `72/100`** *(Stock: `35/48`, `70/100`)* | `21/32 (65.6%, 0% false refusals)` | **`32/32 (100%, 0 loops)`** |
| **NVIDIA Tesla T4 (16 GB VRAM CUDA)** | **`40–42/42`** (`53.6 tok/s`, `119 agg`) | **`39/48 (81.3%)` · `74/100 (74.0%)`** | **`24/32 (75.0%, 0% false refusals)`** | `9.3–9.5 GiB` VRAM (`36K` ctx, 6 slots) |
| **NVIDIA RTX 3090 Ti (24 GB VRAM CUDA)** | **`42/42 (100.0%)`** (`155+ tok/s`) | **`37/48 (77.1%)` · `74/100 (74.0%)`** | **`23/32 (71.9%, 0% false refusals)`** | Full 12-benchmark zero-overlap suite |

---

## 4. NVIDIA Jetson Orin Nano Super (8 GB) — Speed, Quality & `512K` Context

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/accuracy_comparison_light.png">
    <img src="assets/accuracy_comparison_light.png" alt="42-Task Local Suite Breakdown on 8 GB NVIDIA Jetson Orin Nano Super" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed_vs_accuracy_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/speed_vs_accuracy_light.png">
    <img src="assets/speed_vs_accuracy_light.png" alt="Decode Speed vs. Reasoning Accuracy Frontier on 8 GB Jetson" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fleet_cross_device_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/fleet_cross_device_light.png">
    <img src="assets/fleet_cross_device_light.png" alt="Cross-Architecture Edge Fleet Verification" width="100%">
  </picture>
</p>

| Edge Hardware Target | 4-Bit (`Q4_K_M`) Looped | 3-Bit (`Q3_gud`) | 2-Bit (`IQ2_M`) | Companion Repo |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Jetson Orin Nano Super (8 GB CUDA)** | **`39–42/42` · `37/48`** · `9.78 tok/s` | `39/42` · `10.78 tok/s` | `36/42` · `23.75 / 36.85 tok/s` | *(this repo)* |
| **Apple iPhone 17 Pro Max (12 GB Metal 4)** | **`41/42` (`0%` loops)** · `7.94 / 10.64 tok/s` | `37/42` · `8.54 tok/s` | `33/42` · `17.16 / 25.77 tok/s` | [MiniCPM5-iPhone17PM-12GB](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB) · [iOS App](https://github.com/punal100/MiniCPM5-iOS-App) |
| **Apple MacBook Air M1 (8 GB Metal)** | **`41/42` · `23/32` Honesty** · `4.28–5.77 tok/s` | `39/42` · `7.10 tok/s` | `36/42` · `7.96 / 12.81 tok/s` | [MiniCPM5-Mac-M1-8GB](https://github.com/punal100/MiniCPM5-Mac-M1-8GB) |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (Vulkan)** | **`40–42/42`** · `9.63 tok/s` | `39/42` · `10.63 tok/s` | `34/42` · `10.48 tok/s` | [MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) |
| **AMD Ryzen 3400GE + Quadro P600 (2 GB CUDA)** | **`41/42` · `37/48` · `70/100`** · `10.46 tok/s` (`727 MiB` VRAM) | — | — | [MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB) |
| **NVIDIA Tesla T4 (16 GB VRAM CUDA)** | **`40–42/42` · `39/48` · `74/100` · `24/32` Honesty** · `53.6 tok/s` (`~119 agg` @ 6 slots, `9.5 GiB` VRAM) | — | — | *(standard `Q4_K_M`, `-ngl 99`)* |
| **NVIDIA RTX 3060 Ti (8 GB CUDA)** | **`40/42` · `37/48` · `72–74/100` · `23/32` Honesty** · `44.8 tok/s` (`6.5 GiB` VRAM) | — | — | *(hybrid `--n-cpu-moe 12`)* |
| **NVIDIA RTX 3090 Ti (24 GB VRAM CUDA)** | **`42/42` · `37/48` · `74/100` · `23/32` Honesty** · `155+ tok/s` | — | — | *(standard `Q4_K_M`, `-ngl 99`)* |
| **3-Way Hybrid (CPU + Vega 11 + P600)** | **`38/42`** · `9.35 / 11.16 tok/s` (`0%` loops) | — | — | [MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600) |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/context_512k_scaling_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/context_512k_scaling_light.png">
    <img src="assets/context_512k_scaling_light.png" alt="512K Context Scaling on 8 GB Jetson Unified RAM" width="100%">
  </picture>
</p>

| Context Length | Prefill Speed | Cold Snapshot Reload | Peak RAM | NVMe KV File | Needle-in-a-Haystack Recall |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`10K`** (`10,240`) | `90.2–144.6 tok/s` | **`75.8 ms`** | `6.66 GiB` | `184 MiB` | **`6/6` (100%)** live & cold reload |
| **`32K`** (`32,837`) | **`124.6–126.6 tok/s`** | — | `6.55 GiB` | `577 MiB` | **`3/3` (100%)** |
| **`128K`** (`131,109`) | `81.7 tok/s` | — | `6.71 GiB` | `2.25 GiB` | **`3/3` (100%)** core recall |
| **`256K`** (`262,107`) | `55.6 tok/s` | — | `6.88 GiB` | `4.50 GiB` | `1/3` exact (`90%` depth) |
| **`512K`** (`512,006`) | `34.2 tok/s` | **`2.81 s`** | **`7.09 GiB`** | `8.77 GiB` | **0 OOM** (`310 ms` snapshot save) |

---

## 5. Unified Model Stack & Engineering Roadmap

All hardware targets share the **exact same mathematical model stack** (identical quantized weights, precision overlay, looped architecture, and adapter binary). Only weight residency adapts to available RAM: `≤8–12 GB` edge devices stream experts from storage via `Q4_K_M-LCO`, while `≥16 GB` hosts load standard `Q4_K_M` directly into VRAM/RAM.

### Exact Unified Stack

| Layer | Component | Hardware Coverage & Notes |
| :---: | :--- | :--- |
| **1** | **Unmodified 4-Bit Base (`Q4_K_M` / `Q4_K_M-LCO`)** | Bit-exact identical quantized weights (`8.49–8.56 GiB`). `Q4_K_M-LCO` adds 4 KB direct-I/O packing + `LES 1.0` prefetch heads for `≤8–12 GB` edge devices; `≥16 GB` hosts use standard `Q4_K_M`. |
| **2** | **16-Bit Shared-Expert Overlay (`+16 MiB`, `L20..27`)** | Identical `.f16ovl` file across CUDA, Metal, and Vulkan; promotes shared-expert down-projections from official BF16 weights at load time (`engines/patches/minicpm5-wsp.h`). |
| **3** | **34-Layer Looped Core (`L12..L17` × 2)** | Repeats middle MoE layers twice with zero extra KV RAM, per-token entry/exit gates, grouped RMSNorm, unclamped Pass-2 MoE routing deltas, post-`</think>` dual-coda LoRA, think-only early exit, empty-answer guard, and per-sequence `seq_states[64]` (`minicpm5-loop.h`). *Only exception: standalone `2 GB` GPUs run 28L non-looped + FP16 overlay.* |
| **4** | **Adaptive Sidecar Capacity (`r=16` `v1.1` → Conditional `O-LoRA r=64`)** | Both `r=16` (`5.46 MiB`) and `r=64` (`20.85 MiB`) are cross-silicon verified. `r=16` (`v1.1`) currently leads dual-budget benchmarks; higher-rank orthogonal expansion (`O-LoRA r=64`) promotes only when it strictly beats `r=16` on both short-cap and `4K` gates. |
| **5** | **Decontaminated Post-Training (`0.0%` Overlap)** | Verifiable RL + on-policy self-distillation across math, unit-tested coding, instruction following, tool schemas, and selective abstention (`looped/`, `docs/PHASE11_TRAINING_RECIPE.md`). |
| **6** | **Compressed & Tiered `512K` KV (`--kvq`)** | `K2V1` compressed KV + `0 MiB`-RAM NVMe Tier-2 backing store with sub-second snapshots. **Currently CUDA-verified (`512K` in `7.09 GiB` RAM)**; Metal and Vulkan currently use standard `Q8_0` KV. |

### Stage-by-Stage Engineering Roadmap

*Design Principle: **Intelligence, reasoning depth, and calibration come first; speed is secondary.** Core 4-bit + FP16 overlay + 34-layer looped quality is never reduced for throughput—all speedups must be bitwise-lossless or pass strict zero-regression checks.*

| Stage | Milestone & Scope | Status | Details |
| :---: | :--- | :---: | :--- |
| **Stage 1** | **Zero-Copy Edge Runtime & Direct-I/O Expert Streaming** | **Completed** | `CUDA0_ZeroCopy` (`91.6 GB/s`), `O_DIRECT` `io_uring` (`2.34 GB/s`), hot-expert prewarming (`+55.8%` Turn-1), and Metal / Vulkan ports verified across 7 hardware targets. |
| **Stage 2** | **34-Layer Looped Core + FP16 Overlay + `512K` Tiered KV (`--kvq`)** | **Completed** *(CUDA `512K`)* | Per-sequence `seq_states[64]`, cached CUDA-graph dynamic early exit, `+16 MiB` FP16 overlay, and `512K` NVMe KV with `2.81 s` cold reload on `8 GB` Jetson. |
| **Stage 3** | **Rank-16 Looped `v1.1` (`5.46 MiB`) — RL + On-Policy Self-Distillation** | **Completed** *(Released `v1.1`)* | Zero-overlap 12-benchmark sweep: **`11` wins, `1` tie, `0` losses** vs. stock 4-bit at `700`-token cap (`2.90×` Olympiads, `-29.0 pp` SimpleQA hallucinations); wins `4/7` at `4K` cap. |
| **Stage 4** | **100% Commercial-Safe `Apache-2.0` Multi-Budget `4K` Recursive Self-Improvement (`v1.2` / Conditional `O-LoRA r=64`)** | **In Progress** | Anchored cleanly from `Apache-2.0` `spsa_v1` + unmodified base (zero non-commercial dataset lineage) using strictly permissive `Apache-2.0` / `MIT` / `CC-BY-4.0` / `ODC-BY` datasets only. Targets `4K` Olympiad (`AIME 2026`), formal logic, and tool-schema gains; progressive `O-LoRA r=64` promotes strictly on dual-gate wins. |
| **Stage 5** | **Lossless Speculative Decoding & Low-VRAM Speedups (`FlashHead + LoopD`, GPU-Side `DSpark` Markov + Argmax, Per-Expert GPU Cache)** | **Planned** *(Secondary Speed Track)* | Distilled once after Stage 4 freezes: `FlashHead` spherical K-means `130K` LM head + `LoopD` block-diffusion drafter + device-side `DSpark` argmax (bitwise-lossless verification on `≥16 GB` hosts), plus per-expert dynamic VRAM caching for `2–4 GB` GPUs paired with `16+ GB` host RAM. |
| **Stage 6** | **Cross-Backend `512K` KV & Multi-Turn Agentic Extensions** | **Planned** | Port `--kvq` + NVMe Tier-2 beyond CUDA to Metal and Vulkan, add Pass-2 sparse KV page reuse for faster `128K–512K` decode, and extend single-turn RL to multi-turn tool/terminal agents. |

---

## 6. Quick Start (NVIDIA Jetson Orin Nano Super)

```bash
git clone https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K.git /home/nvidia/llm-workspace
cd /home/nvidia/llm-workspace
./scripts/jetson_env.sh                    # Unlock MAXN / Super clocks
./scripts/jetson_download_models.sh        # Official Q4_K_M-LCO + Looped v1.1 adapter + FP16 overlay
./scripts/jetson_build_engine.sh           # Build patched CUDA llama-server

# Launch OpenAI-compatible server on :8080:
./scripts/jetson_serve.sh q4_looped --think-budget 700  # Recommended 4-bit Looped v1.1 + FP16 overlay
./scripts/jetson_serve.sh q4_looped_512k                # 512K context on 8 GB unified RAM
./scripts/jetson_serve.sh q4_looped_fast                # Cached CUDA-graph dynamic early exit

# Run the 42-task deterministic local evaluation suite:
python3 benchmarks/eval_suite.py --suite full --exp-id my_run --max-tokens 1024
```

---

## Licenses & Attribution

- **Repository, `spsa_v1.loopbin`, `wsp_03_shexp65.wspbin`, `ovl_set1_shexp20_27_bf16.f16ovl`:** [Apache License 2.0](LICENSE).
- **Base Model:** [OpenBMB `MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Inference Engine & Two-Tier KV Cache:** [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni) / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT) and [`JetBrains-Hardware/llama.cpp`](https://github.com/JetBrains-Hardware/llama.cpp) (`--kvq`, MIT, Stanislav Erokhin & Vladimir Sotnikov).
- **Research-Only Adapters — `CC-BY-NC-4.0` (Non-Commercial Research Only):** `minicpm5_loop_rc1_opsd_r16_s400.loopbin` (`v1.1`), `jetson_stageb_v1.loopbin`, and `rlvr_v1.loopbin` are **non-commercial research-only** because their earlier training pool included `KodCode/KodCode-Light-RL-10K` (`CC-BY-NC-4.0`), `rajpurkar/squad_v2` (`CC-BY-SA-4.0`), and `allenai/coconot` (see [`docs/HF_RL_DATASETS_SPEC.md`](docs/HF_RL_DATASETS_SPEC.md)). For commercial deployments today, use the `Apache-2.0` `spsa_v1.loopbin` + `ovl_set1_shexp20_27_bf16.f16ovl` stack; a 100% commercial-safe `Apache-2.0` Stage 4 replacement (`v1.2`) is currently training.
