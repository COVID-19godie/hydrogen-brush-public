---
license: apache-2.0
tags:
- painting
- scene-ir
- multimodal
- computer-graphics
- benchmark
---

# Hydrogen Brush: Dimensionality-Reduced Image Generation — Keeping LLMs in Their JSON Comfort Zone and Offloading Rendering to a Physics Engine

> **Repository**: [https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)  
> **License**: [Apache License 2.0](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/LICENSE) (Open for research, community PRs, and next-gen image generation model training; please retain [NOTICE](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/NOTICE) attribution)

---

## 1. Core Thesis: Keep Planning in JSON, Offload Rendering to a Physics Engine

Mainstream pixel-space image generators (diffusion and autoregressive visual tokenizers) operate directly in **high-dimensional pixel or dense patch spaces**. That demands large compute and typically produces a flat raster output with no stroke history or layers.

**Hydrogen Brush** takes a different approach built on three principles:
1. **Dimensionality Reduction of Image Information**: Compress noisy pixel matrices into compact, structural representations (`Scene IR`, `<400`-token `query_scene` summaries, and localized error grids).
2. **Keep LLMs in Their Comfort Zone — Writing JSON**: Language models do not need to hallucinate millions of RGB pixels. They only do what they are already best at: **reading structural summaries, planning, and emitting compact JSON brush/primitive parameters**.
3. **Offload All Rendering to a Deterministic Physics & Geometry Engine**: `libmypaint` brush dynamics, xuan-paper ink physics, sub-pixel SDF curves, anisotropic 2D Gaussian splats, and adaptive Delaunay mesh solvers handle continuous rasterization, anti-aliasing, and lighting.

Because planning and physical rendering are cleanly decoupled, a **4B text-only local model (`Qwen3-4B`) writing pure JSON** can drive the whole loop and reconstruct one outdoor portrait at **`MAE 1.6633 / SSIM 0.9711`** (batch `m381`) and **`1.7610 / 0.9692`** (batch `m381b`) — the same band as the zero-AI DCT baseline at the same byte budget (`1.7520` / `1.7448` MAE). This is a working JSON-native interface; it is **not yet a consistent performance win over the baseline** (see §2.3 for the controlled tables and limitations).

---

## 2. What Is Already Implemented

The core engine, Web Studio, and automated multi-model evaluation pipeline are already built and open-sourced:

### 1. Physical Brush Engine × Bidirectional `.ora` Handoff
- **`libmypaint` C Bridge & Seven Oil Techniques**: Supports wet paint pickup, surface relief normals, and competitive stroke trials (testing thin glazes vs. thick impasto highlights on the same starting canvas before committing or rolling back). On a `724×900` study of Monet's *Woman with a Parasol*, mean RGB MAE dropped from `15.747` to `6.778`, while edge F1 rose from `11.45%` to `83.63%`.
- **Xuan-Paper Ink & Cel Anti-Clipping**: `engine/ink_brush.py` and `engine/xuan_physics.py` simulate ink bleeding and dry-brush splits; cel-shading mode automatically attenuates lineart alpha under highlights (`18%`) and hair/brow overlaps (`42%`).
- **Bidirectional OpenRaster (`.ora`)**: Every session exports a layered `project.ora` that artists can edit in **Krita / MyPaint / GIMP** and pass back to the AI (`--from-ora`), alongside an automatic `timelapse.mp4`.

### 2. Dimensionality Reduction & `Scene IR` Reconstruction ([engine/scene_ir.py](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/engine/scene_ir.py))
- **Compact, Resolution-Independent `scene.json`**: Combines sub-pixel SDF curves (`curve`), gradient meshes (`Scatter / Coons / Adaptive Delaunay`), anisotropic 2D Gaussian splats (`gaussian_splat`), Hessian ridge hair tracing (`fiber_trace`), and micro-grain `texture_field` (`4x` downsampled to `1x` consistency MAE is just `0.1191`).
- **Joint Color Solver & Low-Energy Pruning (M2.5)**: On a `536×674` real portrait under a `5,000`-primitive budget, an `AdaptiveMesh(512)` base + `Gaussian2D(4488)` residuals + `12%` lowest-energy pruning reduced `MAE` from `6.524` to **`3.428`** (-47.5%) and raised `SSIM` from `0.8331` to **`0.8907`** (`40.91s` in pure NumPy/OpenCV).
- **Low-Token Semantic Loop (M2.6)**: `tag_scene` groups primitives by facial/subject regions; agents call `query_scene` (`<400` tokens) and `edit_region` to recolor or prune specific parts and automatically replay affected physical layers.

### 3. Closed-Loop Scene IR Benchmark (`92` logged runs, [benchmarks/leaderboard.json](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/benchmarks/leaderboard.json))

Two real photographs (`OutdoorPortrait`, `CityStreet`) are reconstructed under a **≈165 KiB gzip (≈169 kB) payload budget**. All models are **zero-shot** — none was trained on Scene IR JSON. Every row below cites its run ID in `benchmarks/leaderboard.json`.

#### Glossary
- **MAE (↓ lower is better)**: mean absolute per-pixel RGB error (0–255) against the reference photo.
- **SSIM (↑ higher is better, 0–1)**: structural similarity against the reference photo.
- **A2 (zero-AI baseline)**: pure-math DCT reconstruction under the same payload budget, with no language model.
  - **A2** (batch `m381`): default DCT quant step (`A2_pure_DCT_v1`).
  - **A2-sweep** (batch `m381b`): DCT quant step chosen per image from the reference (`q=2.2` OutdoorPortrait, `q=2.5` CityStreet) — a stronger, per-image-tuned baseline.
- **Input modes**: `V0` = text-only (error statistics in, JSON plan out); `V1` = reference + current render + JSON; `V2` = `V1` + 4×4 error grid.
- **Batches**: `m381` (earlier) and `m381b` (after fixing the `[0, 1]` coordinate protocol and adding closed-loop gzip calibration). **Numbers are comparable only within a batch.** The tables below report the current batch `m381b` first.

#### Visual comparison — batch `m381b` (click any canvas to zoom in to full resolution)

![Multi-Model Capability Radar](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/model_radar_compare.png)

**Outdoor Portrait (`OutdoorPortrait`)**
![OutdoorPortrait 5-way comparison](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Zero-AI baseline A2-sweep](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_a2.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_a2.png)<br>**Zero-AI baseline (A2-sweep)** · MAE `1.7448` · SSIM `0.9709`<br>`m381b_A2sweep_OutdoorPortrait` |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Local 4B text-only V0](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_4b.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_4b.png)<br>**Local 4B text-only (`V0`)** · MAE `1.7610` · SSIM `0.9692`<br>`m381b_V0_4B_L3_OutdoorPortrait_r01` |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Local 9B VLM V2](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_9b.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_9b.png)<br>**Local 9B VLM (`V2`)** · MAE `1.6789` · SSIM `0.9706`<br>`m381b_V2_9B-V_L3_OutdoorPortrait_r01` |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Cloud MiniMax M3.1-Flash V1](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_flash.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/portrait_flash.png)<br>**Cloud MiniMax M3.1-Flash (`V1`)** · MAE `1.7663` · SSIM `0.9704`<br>`m381b_V1_M3.1_L3_OutdoorPortrait_r01` |

**City Street (`CityStreet`)**
![CityStreet 5-way comparison](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg) | [![Zero-AI baseline A2-sweep](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_a2.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_a2.png)<br>**Zero-AI baseline (A2-sweep)** · MAE `9.8947` · SSIM `0.7835`<br>`m381b_A2sweep_CityStreet` |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg) | [![Local 4B text-only V0](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_4b.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_4b.png)<br>**Local 4B text-only (`V0`)** · MAE `10.1956` · SSIM `0.7600`<br>`m381b_V0_4B_L3_CityStreet_r01` |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg) | [![Local 9B VLM V2](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_9b.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_9b.png)<br>**Local 9B VLM (`V2`)** · MAE `10.0080` · SSIM `0.7751`<br>`m381b_V2_9B-V_L3_CityStreet_r01` |
| [![Original](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/02_city_street.jpg) | [![Cloud MiniMax M3.1-Flash V2](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_flash.png)](https://raw.githubusercontent.com/COVID-19godie/hydrogen-brush-public/main/docs/showcase/benchmark/citystreet_flash.png)<br>**Cloud MiniMax M3.1-Flash (`V2`)** · MAE `9.6334` · SSIM `0.7671`<br>`m381b_V2_M3.1_L3_CityStreet_r01` |

#### Controlled results — batch `m381b` (current protocol)

**OutdoorPortrait** — A2-sweep baseline: MAE `1.7448` / SSIM `0.9709` (`m381b_A2sweep_OutdoorPortrait`)

| Run ID | Model & input mode | MAE | SSIM | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---|---:|---:|---:|---:|
| `m381b_V0_4B_L3_OutdoorPortrait_r01` | 4B `V0` — Qwen3-4B, text-only | 1.7610 | 0.9692 | +0.0162 | -0.0017 |
| `m381b_V0_9B-T_L3_OutdoorPortrait_r01` | 9B-T `V0` — Qwen3.5-9B, text-only | 1.7379 | 0.9700 | -0.0069 | -0.0009 |
| `m381b_V0_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V0` — Qwythos-9B-v2 VLM | 1.7505 | 0.9696 | +0.0057 | -0.0013 |
| `m381b_V1_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V1` — Qwythos-9B-v2 VLM | 1.7556 | 0.9691 | +0.0108 | -0.0018 |
| `m381b_V2_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V2` — Qwythos-9B-v2 VLM | 1.6789 | 0.9706 | -0.0659 | -0.0003 |
| `m381b_V0_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V0` — MiniMax M3.1-Flash | 1.8412 | 0.9685 | +0.0964 | -0.0024 |
| `m381b_V1_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V1` — MiniMax M3.1-Flash | 1.7663 | 0.9704 | +0.0215 | -0.0005 |
| `m381b_V2_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V2` — MiniMax M3.1-Flash | 1.8233 | 0.9687 | +0.0785 | -0.0022 |

**CityStreet** — A2-sweep baseline: MAE `9.8947` / SSIM `0.7835` (`m381b_A2sweep_CityStreet`)

| Run ID | Model & input mode | MAE | SSIM | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---|---:|---:|---:|---:|
| `m381b_V0_4B_L3_CityStreet_r01` | 4B `V0` — Qwen3-4B, text-only | 10.1956 | 0.7600 | +0.3009 | -0.0235 |
| `m381b_V0_9B-T_L3_CityStreet_r01` | 9B-T `V0` — Qwen3.5-9B, text-only | 10.1104 | 0.7696 | +0.2157 | -0.0139 |
| `m381b_V0_9B-V_L3_CityStreet_r01` | 9B-V `V0` — Qwythos-9B-v2 VLM | 10.0153 | 0.7717 | +0.1206 | -0.0118 |
| `m381b_V1_9B-V_L3_CityStreet_r01` | 9B-V `V1` — Qwythos-9B-v2 VLM | 10.1420 | 0.7613 | +0.2473 | -0.0222 |
| `m381b_V2_9B-V_L3_CityStreet_r01` | 9B-V `V2` — Qwythos-9B-v2 VLM | 10.0080 | 0.7751 | +0.1133 | -0.0084 |
| `m381b_V0_M3.1_L3_CityStreet_r01` | M3.1 `V0` — MiniMax M3.1-Flash | 9.9620 | 0.7746 | +0.0673 | -0.0089 |
| `m381b_V1_M3.1_L3_CityStreet_r01` | M3.1 `V1` — MiniMax M3.1-Flash | 9.6534 | 0.7641 | -0.2413 | -0.0194 |
| `m381b_V2_M3.1_L3_CityStreet_r01` | M3.1 `V2` — MiniMax M3.1-Flash | 9.6334 | 0.7671 | -0.2613 | -0.0164 |

#### Earlier batch `m381` (different protocol — included for transparency)

**OutdoorPortrait** — A2 baseline: MAE `1.7520` / SSIM `0.9706` (`m381_A2_OutdoorPortrait_r01`)

| Run ID | Model & input mode | MAE | SSIM | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---|---:|---:|---:|---:|
| `m381_V0_4B_L3_OutdoorPortrait_r01` | 4B `V0` — Qwen3-4B, text-only | 1.6633 | 0.9711 | -0.0887 | +0.0005 |
| `m381_V0_9B-T_L3_OutdoorPortrait_r01` | 9B-T `V0` — Qwen3.5-9B, text-only | 1.7815 | 0.9702 | +0.0295 | -0.0004 |
| `m381_V0_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V0` — Qwythos-9B-v2 VLM | 1.7540 | 0.9706 | +0.0020 | +0.0000 |
| `m381_V1_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V1` — Qwythos-9B-v2 VLM | 1.7520 | 0.9706 | +0.0000 | +0.0000 |
| `m381_V2_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V2` — Qwythos-9B-v2 VLM | 1.7825 | 0.9702 | +0.0305 | -0.0004 |
| `m381_V0_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V0` — MiniMax M3.1-Flash | 1.6657 | 0.9708 | -0.0863 | +0.0002 |
| `m381_V1_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V1` — MiniMax M3.1-Flash | 1.7516 | 0.9706 | -0.0004 | +0.0000 |
| `m381_V2_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V2` — MiniMax M3.1-Flash | 1.7306 | 0.9704 | -0.0214 | -0.0002 |

**CityStreet** — A2 baseline: MAE `9.9315` / SSIM `0.7818` (`m381_A2_CityStreet_r01`)

| Run ID | Model & input mode | MAE | SSIM | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---|---:|---:|---:|---:|
| `m381_V0_4B_L3_CityStreet_r01` | 4B `V0` — Qwen3-4B, text-only | 9.8589 | 0.7784 | -0.0726 | -0.0034 |
| `m381_V0_9B-T_L3_CityStreet_r01` | 9B-T `V0` — Qwen3.5-9B, text-only | 10.0926 | 0.7709 | +0.1611 | -0.0109 |
| `m381_V0_9B-V_L3_CityStreet_r01` | 9B-V `V0` — Qwythos-9B-v2 VLM | 10.0714 | 0.7708 | +0.1399 | -0.0110 |
| `m381_V1_9B-V_L3_CityStreet_r01` | 9B-V `V1` — Qwythos-9B-v2 VLM | 9.8947 | 0.7835 | -0.0368 | +0.0017 |
| `m381_V2_9B-V_L3_CityStreet_r01` | 9B-V `V2` — Qwythos-9B-v2 VLM | 9.9648 | 0.7756 | +0.0333 | -0.0062 |
| `m381_V0_M3.1_L3_CityStreet_r01` | M3.1 `V0` — MiniMax M3.1-Flash | 10.0436 | 0.7611 | +0.1121 | -0.0207 |
| `m381_V1_M3.1_L3_CityStreet_r01` | M3.1 `V1` — MiniMax M3.1-Flash | 9.9317 | 0.7818 | +0.0002 | +0.0000 |
| `m381_V2_M3.1_L3_CityStreet_r01` | M3.1 `V2` — MiniMax M3.1-Flash | 10.0375 | 0.7608 | +0.1060 | -0.0210 |

Δ = model − same-batch A2 baseline (negative ΔMAE / positive ΔSSIM = better).

#### What the numbers show (and do not show)

- **Batch `m381b` (current protocol, tuned `A2-sweep` baseline).**
  - `OutdoorPortrait` (A2-sweep `1.7448 / 0.9709`): the best model run is 9B VLM `V2` at `1.6789 / 0.9706` (ΔMAE `-0.0659`, ΔSSIM `-0.0003`); 9B text-only `V0` is `1.7379 / 0.9700` (ΔMAE `-0.0069`); 4B text-only `V0` is `1.7610 / 0.9692` (`+0.0162`).
  - `CityStreet` (A2-sweep `9.8947 / 0.7835`): only MiniMax M3.1-Flash beats A2 on MAE (`V1` `9.6534`, `V2` `9.6334`) but with lower SSIM (`0.7641` / `0.7671`). No local 4B/9B run beats A2 on either metric.
  - Across all 16 model runs: **4 beat A2 on MAE; 0 beat A2 on both MAE and SSIM.**
- **Batch `m381` (earlier protocol, default `A2` baseline).** Rankings flip in places: 4B text-only `V0` reaches `1.6633 / 0.9711` on `OutdoorPortrait` (ΔMAE `-0.0887`, ΔSSIM `+0.0005`), while 9B VLM `V2` is `1.7825` (worse than A2 `1.7520`). On `CityStreet`, 4B `V0` is `9.8589` (MAE better, SSIM `-0.0034`). Across all 16 model runs: 6 beat A2 on MAE; 3 beat A2 on both metrics.
- **Conclusion**: with 2 photos, 1 run per cell and two protocols, **the benchmark does not establish a consistent zero-shot win over the zero-AI A2 baseline**. Single-cell gains are of the same order as the batch-to-batch spread. What the results do support: (a) a 4B text-only model can drive the entire JSON→engine loop and land in the same MAE band as a tuned DCT baseline on the portrait; (b) every step is deterministic and cheap to re-evaluate, so the loop is usable as a benchmark/training environment; (c) whether visual feedback (`V1/V2`) helps is not settled — the sign flips across batches (9B VLM `OutdoorPortrait`: `m381b` V0 `1.7505` → V2 `1.6789`; `m381` V0 `1.7540` → V2 `1.7825`).

#### Limitations
- **Sample size**: two reference photos; one run per (model, mode, photo), `repeat_idx = 1`; no repeats, no error bars, no held-out scenes.
- **Two protocols**: batches `m381` and `m381b` differ in coordinate protocol and calibration, and use different A2 definitions (default vs per-image-tuned sweep). Cross-batch comparisons are not valid.
- **Strong baseline**: `A2-sweep` chooses its DCT quant step per image using the reference; beating it is a deliberately hard bar.
- **Degenerate rows**: the leaderboard is not deduplicated. For example `m381_V1_9B-V_L3_CityStreet_r01` is byte-identical to `m381b_A2sweep_CityStreet` (same image hash and metrics — the model's plan coincided with the swept baseline), and `m381_V1_9B-V_L3_OutdoorPortrait_r01` is byte-identical to `m381_A2_OutdoorPortrait_r01`; several early `m36` L1/L2 rows repeat identical values across models. The tables above cite canonical `L3` runs; treat identical rows as one result.
- **Zero-shot only**: no model was trained or fine-tuned on Scene IR JSON; these numbers are the starting line for the roadmap below, not a trained result.

#### How to make the evidence decisive (contributions welcome)
1. `r02` / `r03` repeats with the same harness → report mean ± std.
2. A held-out set of ≥20 scenes and a fixed protocol; report both default A2 and tuned A2.
3. Fine-tune / RL an open model on the engine (SFT / RLVR) and evaluate on the identical harness.

---

## 3. Future Outlook: Training Next-Generation Image Models by Teaching Them to Write JSON ([LONG_TERM_ROADMAP.md](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/docs/LONG_TERM_ROADMAP.md))

> This section is a **research roadmap**, not an empirical claim: the zero-shot numbers in §2.3 are the starting line, not evidence that the paradigm already wins.

The core `engine/` is now frozen and minimal. Looking ahead, Hydrogen Brush is designed to serve as a **training and evaluation substrate for a new class of controllable, editable image generation models**:

1. **JSON-Native Image Generation (Staying in the LLM Comfort Zone)**:
   - Instead of training massive pixel diffusion or VQ-token decoders, **training a new generative model only requires teaching it to emit structured Scene IR + brush-action JSON**—keeping the model in its natural text/reasoning comfort zone while the physics engine handles rasterization.
2. **Deterministic Physics Engine as a Verifiable RL Reward (RLVR)**:
   - Just as unit tests and compilers unlocked verifiable reinforcement learning for code and math, Hydrogen Brush evaluates every JSON action deterministically (`MAE`, `SSIM`, `Edge F1`, ROI residual gain, and gzip compactness)—making it an ideal environment for GRPO/PPO fine-tuning.
3. **Human `.ora` Handoffs as Causal Preference Data (SFT / DPO)**:
   - Every `undo`, `edit_region`, and human Krita/MyPaint edit (`--from-ora`) records a causal `(intent → JSON action → rendered delta → human fix)` trajectory, building a **Visual Action Trajectory Dataset** for interactive creative alignment.
4. **Two-Tier Dictionaries + "Large-Model Brain, Small-Model Hands"**:
   - Offline-extracted structure/lighting and stroke/texture dictionaries paired with lightweight local stroke generators will bridge the gap from faithful reconstruction to **reference-free, photorealistic original creation**.

---

## 4. Call for Contributors & Model Trainers

- **GitHub**: [https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)
- **License**: **Apache License 2.0** (please retain [NOTICE](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/NOTICE) attribution; see [COMMERCIAL_AND_ATTRIBUTION.md](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/COMMERCIAL_AND_ATTRIBUTION.md) for citation & partnership info)
- **Get Involved**: add `r02`/`r03` repeats or held-out scenes to the benchmark, submit your VLM to `benchmarks/leaderboard.json` (one command, see the repo), train or fine-tune JSON-native image generators on this pipeline, or help port the C bridge to Windows and Linux.
