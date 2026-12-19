# Hydrogen · A painting engine for AI artists

[Try the interactive study](https://covid-19godie.github.io/hydrogen-brush/) · [Watch the 18-second replay](https://covid-19godie.github.io/hydrogen-brush/study.mp4) · [中文说明](README.zh-CN.md) · [Paper (PDF)](paper/main.pdf) · [中文阅读版](paper/paper_zh.md) · [中文对照 PDF](paper/main_zh.pdf) · [DOI: 10.5281/zenodo.25406470](https://doi.org/10.5281/zenodo.25406470) · [Technical Report](docs/reports/RELEASE_REPORT_EN.md) · [Attribution & Commercial](COMMERCIAL_AND_ATTRIBUTION.md)

Give an agent a brush and an undo button. Hydrogen paints stroke by stroke and saves a layered OpenRaster file that an artist can continue in Krita, MyPaint or GIMP.

> **Core Philosophy — Dimensionality Reduction + JSON Comfort Zone + Physics Rendering**
> - **Reduce image dimensionality**: Compress dense pixel canvases into compact `Scene IR` nodes, `<400`-token semantic summaries, and localized error grids.
> - **Keep LLMs in their JSON comfort zone**: Instead of hallucinating raw RGB pixels, the model acts as an Art Director emitting a compact decision JSON (`diagnosis`, `geometry_share`, `dct_quant_step`, and up to 3 `rois` focus boxes). A **4B text-only local model (`Qwen3-4B`)** can drive the whole loop and reconstruct one portrait at `MAE 1.66–1.76 / SSIM ~0.97` — the same band as the zero-AI DCT baseline (`1.74–1.75`), not yet a consistent win over it (see the controlled tables below).
> - **Offload rendering to physics**: `libmypaint`, xuan-paper ink physics, SDF curves, and 2D Gaussian splats handle deterministic rasterization.
> - **Next-gen model training**: Training a new controllable image generator only requires teaching the model to write JSON against physics-engine feedback ([Roadmap](docs/LONG_TERM_ROADMAP.md)).

[![Monet's Woman with a Parasol compared with three saved stages of a Hydrogen oil study](docs/showcase/monet-study.png)](https://covid-19godie.github.io/hydrogen-brush/)

## Try it without installing anything

Open the [study viewer](https://covid-19godie.github.io/hydrogen-brush/). Select stage 1, 4 or 8 and drag the divider across the parasol. The viewer displays eight saved renders. The silent replay adds a starting canvas reconstructed from the original ground color. Neither runs the native engine in your browser.

**Why wait before undoing a stroke?** During the parasol study a thin glaze alone failed our quality checks. Adding thick highlights made the combination beat the best single pass. On the skirt, a single pass still won. Hydrogen tries both approaches on the same starting canvas before committing.

The oil pipeline plans paths for seven techniques, simulates wet paint pickup and surface relief, and compares color, contours, local contrast and orientation. These checks measure resemblance to a reference. An artist can bypass them and direct individual strokes.

## Run the engine locally

The following setup targets Apple Silicon macOS with Xcode Command Line Tools and Homebrew under /opt/homebrew. The native library paths currently assume that layout. Use Python 3.11 or newer.

```sh
git clone https://github.com/COVID-19godie/hydrogen-brush-public.git
cd hydrogen-brush-public
brew install uv libmypaint mypaint-brushes glib json-c
uv sync --group dev
cc -dynamiclib -O3 engine/_mypaint_bridge.c \
  -I/opt/homebrew/opt/libmypaint/include/libmypaint -I/opt/homebrew/include \
  -I/opt/homebrew/opt/glib/include/glib-2.0 \
  -I/opt/homebrew/opt/glib/lib/glib-2.0/include \
  -L/opt/homebrew/opt/libmypaint/lib -lmypaint -o engine/_mypaint_bridge.so
uv run python brush_cli.py techniques
uv run python -m pytest -q tests/test_sequences.py tests/test_oil_planners.py tests/test_oil_quality.py
```

### Make a new painting

```sh
uv run python -m examples.oil_from_blank demo/monet.jpg sessions/my-study --push 0.28 --elasticity 0.75
```

Use a fresh output directory. Inspect the saved passes, open `oil.ora` to edit layers, or compare `oil.png` and `reverse.png` to see relief under different lighting. This basic run needs no model weights or API key. It skips semantic region review.

### Direct an agent

For a **reviewed** run containing `review.ora`, `regions.json` and `labels.png`, supply the matching study input and a new destination.

```sh
uv run python -m examples.oil_techniques input.png sessions/reviewed sessions/next --region parasol --goal texture
```

Choose balanced, contours or texture. Read the last JSON line for keep or stop. Use --single-only for a single-pass comparison. The full report records intermediate decisions and the winning workflow. See [region preparation](docs/OIL_STRUCTURE.md) and [technique controls](docs/OIL_TECHNIQUES.md) for the optional vision workflow. Segmentation needs extra vision dependencies and external model weights.

## Closed-Loop Scene IR Benchmark & Web Studio

Two real photographs (`OutdoorPortrait`, `CityStreet`) are reconstructed under a **≈165 KiB gzip (≈169 kB) payload budget** (`92` logged runs in [benchmarks/leaderboard.json](benchmarks/leaderboard.json); dataset: [Zhang-mg/hydrogen-brush-benchmark](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark)). All models are **zero-shot** — none was trained on Scene IR JSON.

**Glossary**
- **MAE (↓)**: mean absolute per-pixel RGB error (0–255) against the reference photo. **SSIM (↑, 0–1)**: structural similarity to the reference photo.
- **A2 (zero-AI baseline)**: pure-math DCT reconstruction under the same payload budget, with no language model. **A2-sweep** (batch `m381b`) selects the DCT quant step per image from the reference (`q=2.2` OutdoorPortrait, `q=2.5` CityStreet) — a stronger, per-image-tuned baseline than the default `A2` used in batch `m381`.
- **Input modes**: `V0` = text-only (error statistics in, JSON plan out); `V1` = reference + current render + JSON; `V2` = `V1` + 4×4 error grid.
- **Batches**: `m381` (earlier) and `m381b` (after fixing the `[0, 1]` coordinate protocol and adding closed-loop gzip calibration). **Compare numbers only within a batch.**

> **What the evidence currently says (and does not say)**
> - Under the current protocol batch `m381b` with the tuned `A2-sweep` baseline, **4 of 16 zero-shot model runs beat A2 on MAE and 0 of 16 beat it on both MAE and SSIM** (2 photos × 1 run per cell, no repeats).
> - The same configurations flip across batches: 4B text-only `V0` scored `1.6633` vs A2 `1.7520` on `OutdoorPortrait` in batch `m381`, then `1.7610` vs `1.7448` in batch `m381b`; 9B VLM `V2` scored `1.6789` (`m381b`) and `1.7825` (`m381`, vs A2 `1.7520`).
> - So this is **not yet a consistent zero-shot win over the zero-AI codec**. What it does show: a 4B text-only model can drive the full JSON→engine loop and land in the same MAE band as a tuned DCT baseline on the portrait; every step is deterministic and re-evaluable, making the loop usable as a benchmark/training environment for JSON-native agents.
> - To make the comparison decisive: `r02`/`r03` repeats (mean ± std), ≥20 held-out scenes, a fixed protocol reporting both default and tuned A2, and trained (SFT/RLVR) baselines. Contributions welcome.

### Visual Comparison — batch `m381b` (click any canvas to inspect the full-resolution render)

![Multi-Model Capability Radar](docs/showcase/benchmark/model_radar_compare.png)

#### 1. Outdoor Portrait (`OutdoorPortrait`)
![OutdoorPortrait 5-way comparison](docs/showcase/benchmark/portrait_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Zero-AI baseline A2-sweep](docs/showcase/benchmark/portrait_a2.png)](docs/showcase/benchmark/portrait_a2.png)<br>**Zero-AI baseline (A2-sweep)** · MAE `1.7448` · SSIM `0.9709`<br>`m381b_A2sweep_OutdoorPortrait` |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Local 4B text-only V0](docs/showcase/benchmark/portrait_4b.png)](docs/showcase/benchmark/portrait_4b.png)<br>**Local 4B text-only (`V0`)** · MAE `1.7610` · SSIM `0.9692`<br>`m381b_V0_4B_L3_OutdoorPortrait_r01` |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Local 9B VLM V2](docs/showcase/benchmark/portrait_9b.png)](docs/showcase/benchmark/portrait_9b.png)<br>**Local 9B VLM (`V2`)** · MAE `1.6789` · SSIM `0.9706`<br>`m381b_V2_9B-V_L3_OutdoorPortrait_r01` |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Cloud MiniMax M3.1-Flash V1](docs/showcase/benchmark/portrait_flash.png)](docs/showcase/benchmark/portrait_flash.png)<br>**Cloud MiniMax M3.1-Flash (`V1`)** · MAE `1.7663` · SSIM `0.9704`<br>`m381b_V1_M3.1_L3_OutdoorPortrait_r01` |

#### 2. City Street (`CityStreet`)
![CityStreet 5-way comparison](docs/showcase/benchmark/citystreet_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![Zero-AI baseline A2-sweep](docs/showcase/benchmark/citystreet_a2.png)](docs/showcase/benchmark/citystreet_a2.png)<br>**Zero-AI baseline (A2-sweep)** · MAE `9.8947` · SSIM `0.7835`<br>`m381b_A2sweep_CityStreet` |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![Local 4B text-only V0](docs/showcase/benchmark/citystreet_4b.png)](docs/showcase/benchmark/citystreet_4b.png)<br>**Local 4B text-only (`V0`)** · MAE `10.1956` · SSIM `0.7600`<br>`m381b_V0_4B_L3_CityStreet_r01` |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![Local 9B VLM V2](docs/showcase/benchmark/citystreet_9b.png)](docs/showcase/benchmark/citystreet_9b.png)<br>**Local 9B VLM (`V2`)** · MAE `10.0080` · SSIM `0.7751`<br>`m381b_V2_9B-V_L3_CityStreet_r01` |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![Cloud MiniMax M3.1-Flash V2](docs/showcase/benchmark/citystreet_flash.png)](docs/showcase/benchmark/citystreet_flash.png)<br>**Cloud MiniMax M3.1-Flash (`V2`)** · MAE `9.6334` · SSIM `0.7671`<br>`m381b_V2_M3.1_L3_CityStreet_r01` |

### Controlled tables — batch `m381b` (current protocol)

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

Δ = model − same-batch A2-sweep (negative ΔMAE / positive ΔSSIM = better). The earlier batch `m381` (default `A2` baseline: `OutdoorPortrait` 1.7520 / 0.9706, `CityStreet` 9.9315 / 0.7818) is kept in `benchmarks/leaderboard.json` and tabulated in full on the [Hugging Face dataset card](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark). It disagrees with `m381b` in several cells (e.g. 9B VLM `V2` on `OutdoorPortrait`: `1.7825 vs 1.7520` in `m381`, `1.6789 vs 1.7448` in `m381b`) — which is why both are reported.

**Limitations (read before quoting a single number)**: 2 photos, 1 run per (model, mode, photo), no repeats or error bars; batches `m381` and `m381b` use different coordinate protocols/calibration and different A2 definitions, so cross-batch comparisons are invalid; `A2-sweep` picks its quant step per image from the reference; the leaderboard is not deduplicated — e.g. `m381_V1_9B-V_L3_CityStreet_r01` is byte-identical to `m381b_A2sweep_CityStreet` (same image hash and metrics), and several early `m36` L1/L2 rows repeat identical values across models; zero-shot only (no model was trained on Scene IR JSON).

- **Technical Release Report**: Read the full [English Technical Report](docs/reports/RELEASE_REPORT_EN.md) ([中文技术报告](docs/reports/RELEASE_REPORT_ZH.md)) covering physical brushes, Scene IR reconstruction (`MAE 6.524 → 3.428`, `SSIM 0.8907`), the controlled benchmark tables and limitations.
- **Photo Reconstruction & Scene IR**: See [docs/process/PHOTO_RECONSTRUCTION_PLAN.md](docs/process/PHOTO_RECONSTRUCTION_PLAN.md) and [docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md](docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md) for the architecture and benchmark iteration log.
- **Multi-Model Leaderboard**: `92` benchmark runs are recorded in [benchmarks/leaderboard.json](benchmarks/leaderboard.json) and visualized in `studio_web/`.
- **Showcase Sessions**: Sample outputs (`ink_08_full_painting`, `open_oil_158244614_v2`, `portrait1214`) are included under `sessions/`.

## 🔮 Future Outlook: Training Next-Generation Image Generation Models

Hydrogen Brush is not only a painting engine—it is designed as a **training & evaluation environment for a new paradigm of controllable, editable image generation models**.

> This section is a **research roadmap**, not an empirical claim: the zero-shot numbers above are the starting line, not evidence that the paradigm already wins.

1. **JSON-Native Image Generation (No Pixel/VQ Decoder Needed)**:
   - By compressing images into `Scene IR` and physical brush commands, **training a new generative model only requires teaching it to emit structured JSON**—staying completely inside a language model's comfort zone while the deterministic physics engine handles rasterization.
2. **Verifiable Reinforcement Learning (RLVR) with a Physics Engine**:
   - Just as unit tests enabled reasoning RL in code and math, rendering a model's JSON through Hydrogen Brush yields **exact, verifiable rewards** (`MAE`, `SSIM`, `Edge F1`, stroke efficiency, and gzip compactness) for GRPO/PPO training.
3. **Human `.ora` Edits as Causal Preference Data (SFT / DPO)**:
   - Every `undo`, `edit_region`, and human Krita/MyPaint adjustment (`--from-ora`) creates a causal `(intent → JSON action → rendered delta → human correction)` trajectory for training interactive creative agents.
4. **Two-Tier Dictionaries + "Large-Model Brain, Small-Model Hands"**:
   - Combining offline-extracted structure/lighting and stroke/texture dictionaries with lightweight local stroke generators to scale from photo reconstruction to reference-free original artwork ([LONG_TERM_ROADMAP.md](docs/LONG_TERM_ROADMAP.md)).

## Study notes

The original experiment used a 724 × 900 analysis canvas. Across the saved stages shown on the cover, mean absolute RGB error fell from 15.747 to 6.778 and edge F1 rose from 11.45% to 83.63%. These results describe one experiment. The viewer uses a different reproduction for comparison, so a new run with the bundled image will differ.

Reference image from the [National Gallery of Art, Washington](https://www.nga.gov/artworks/61379-woman-parasol-madame-monet-and-her-son), Claude Monet, *Woman with a Parasol – Madame Monet and Her Son*, 1875, accession 1983.1.29. [Open-access image](https://api.nga.gov/iiif/99758d9d-c10b-4d02-a198-7e49afb1f3a6/full/1200,/0/default.jpg).

Created by **zmg (COVID-19godie)** with development assistance from AI coding agents.

## License, Attribution & Commercial Cooperation

- **License**: [Apache License 2.0](LICENSE) — community contributions, research, and next-generation image generation model training are warmly welcome.
- **Attribution**: Any redistribution or derivative work must preserve [NOTICE](NOTICE) and credit `zmg (COVID-19godie)`.
- **Commercial Cooperation**: For enterprise support, custom licensing, or voluntary commercial revenue-sharing, see [COMMERCIAL_AND_ATTRIBUTION.md](COMMERCIAL_AND_ATTRIBUTION.md).
