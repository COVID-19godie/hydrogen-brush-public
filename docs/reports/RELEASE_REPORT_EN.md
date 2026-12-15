# Hydrogen Brush: Dimensionality-Reduced Image Generation — Keeping LLMs in Their JSON Comfort Zone and Offloading Rendering to a Physics Engine

> **Repository**: [https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)  
> **License**: [Apache License 2.0](../../LICENSE) (Open for research, community PRs, and next-gen image generation model training; please retain [NOTICE](../../NOTICE) attribution)

---

## 1. Core Thesis: Why Even a 4B Language Model Can Paint High-Fidelity Images

Mainstream AI image generators (diffusion and autoregressive visual tokenizers) force models to operate directly in **high-dimensional pixel or dense patch spaces**. That demands massive compute and produces flat, uneditable bitmaps with no stroke history or layers.

**Hydrogen Brush** takes a radically different approach built on three principles:
1. **Dimensionality Reduction of Image Information**: Compress noisy pixel matrices into compact, structural representations (`Scene IR`, `<400`-token `query_scene` summaries, and localized error grids).
2. **Keep LLMs in Their Comfort Zone — Writing JSON**: Language models do not need to hallucinate millions of RGB pixels. They only do what they are already best at: **reading structural summaries, planning, and emitting compact JSON brush/primitive parameters**.
3. **Offload All Rendering to a Deterministic Physics & Geometry Engine**: `libmypaint` brush dynamics, xuan-paper ink physics, sub-pixel SDF curves, anisotropic 2D Gaussian splats, and adaptive Delaunay mesh solvers handle continuous rasterization, anti-aliasing, and lighting.

Because planning and physical rendering are cleanly decoupled, **even a 4B text-only local model (`Qwen3-4B`) writing pure JSON** achieved **`MAE 1.6633 / SSIM 0.9711`** (M3.8.1) and **`MAE 1.7610 / SSIM 0.9692`** (M3.8.1b) on real outdoor portraits!

### What Does the Model Actually Do at Each Step? (3-Step Loop)
To be completely transparent: the 4B/9B model does **not** hand-write 5,000 raw coordinates. Instead, it acts as the **Art Director**, while the deterministic engine acts as the **hands and brush**:
1. **Step 1 (Dimensionality Reduction)**: The engine renders an initial base canvas and compresses the canvas-vs-reference gap into a 4×4 error grid (`V0` text-only reads only stats; `V1/V2` also see the reference and current render).
2. **Step 2 (Model Emits a Compact Decision JSON)**: The model outputs just 4 planning fields—`diagnosis`, `geometry_share` (`0.0–0.85`), `dct_quant_step` (`1.5–3.5`), and up to 3 `[x0, y0, x1, y1]` focus boxes (`rois`):
   ```json
   {
     "diagnosis": "Facial features and hair edges show high residual error; background is smooth",
     "geometry_share": 0.25,
     "dct_quant_step": 2.2,
     "rois": [{"bbox": [0.32, 0.18, 0.65, 0.52], "priority": 1.0, "purpose": "eyes_face"}]
   }
   ```
3. **Step 3 (Deterministic Execution & Rendering)**: Under the strict `~169 KB` gzip budget, the local `Scene IR` executor fits geometric primitives inside `rois`, binary-searches the remaining bytes into the global DCT frequency field, and renders the final lossless PNG. (In `brush_cli.py` freehand mode, the model emits `stroke`/`wash` paths, pressure, hex colors, and semantic `tag`s as JSON for `libmypaint` and xuan-paper physics to render.)

---

## 2. What Is Already Implemented

The core engine, Web Studio, and automated multi-model evaluation pipeline are already built and open-sourced:

### 1. Physical Brush Engine × Bidirectional `.ora` Handoff
- **`libmypaint` C Bridge & Seven Oil Techniques**: Supports wet paint pickup, surface relief normals, and competitive stroke trials (testing thin glazes vs. thick impasto highlights on the same starting canvas before committing or rolling back). On a `724×900` study of Monet's *Woman with a Parasol*, mean RGB MAE dropped from `15.747` to `6.778`, while edge F1 rose from `11.45%` to `83.63%`.
- **Xuan-Paper Ink & Cel Anti-Clipping**: `engine/ink_brush.py` and `engine/xuan_physics.py` simulate ink bleeding and dry-brush splits; cel-shading mode automatically attenuates lineart alpha under highlights (`18%`) and hair/brow overlaps (`42%`).
- **Bidirectional OpenRaster (`.ora`)**: Every session exports a layered `project.ora` that artists can edit in **Krita / MyPaint / GIMP** and pass back to the AI (`--from-ora`), alongside an automatic `timelapse.mp4`.

### 2. Dimensionality Reduction & `Scene IR` Reconstruction ([engine/scene_ir.py](../../engine/scene_ir.py))
- **Compact, Resolution-Independent `scene.json`**: Combines sub-pixel SDF curves (`curve`), gradient meshes (`Scatter / Coons / Adaptive Delaunay`), anisotropic 2D Gaussian splats (`gaussian_splat`), Hessian ridge hair tracing (`fiber_trace`), and micro-grain `texture_field` (`4x` downsampled to `1x` consistency MAE is just `0.1191`).
- **Joint Color Solver & Low-Energy Pruning (M2.5)**: On a `536×674` real portrait under a `5,000`-primitive budget, an `AdaptiveMesh(512)` base + `Gaussian2D(4488)` residuals + `12%` lowest-energy pruning reduced `MAE` from `6.524` to **`3.428`** (-47.5%) and raised `SSIM` from `0.8331` to **`0.8907`** (`40.91s` in pure NumPy/OpenCV).
- **Low-Token Semantic Loop (M2.6)**: `tag_scene` groups primitives by facial/subject regions; agents call `query_scene` (`<400` tokens) and `edit_region` to recolor or prune specific parts and automatically replay affected physical layers.

### 3. Local 4B/9B vs. Cloud VLM Benchmarks (`92` logged runs, [benchmarks/leaderboard.json](../../benchmarks/leaderboard.json))

#### Quick Glossary
- **MAE (Mean Absolute Error, ↓ lower is better)**: Average per-pixel RGB difference (0–255 scale) against the original photo. `0` is identical; `1.68` means `<0.7%` average color error.
- **SSIM (Structural Similarity, ↑ higher is better, 0–1)**: Perceptual metric measuring luminance, contrast, and structural contours (`0.97` on portraits = near-exact structure; `0.77+` on dense city streets = crisp architectural layout).
- **Pure Algo (A2)**: Our **zero-AI-inference baseline**—reconstructing the image purely via local math & DCT compression under the exact same `~169 KB` gzip budget. Any AI model must beat `A2` to prove real value-add.
- **V0 / V1 / V2**: `V0` = blind text-only (model reads error stats & writes JSON); `V1` = vision + JSON; `V2` = vision + error grid + JSON.

#### Visual Comparison (Click any canvas to zoom in to full resolution)

![Multi-Model Capability Radar](../showcase/benchmark/model_radar_compare.png)

**Outdoor Portrait (`OutdoorPortrait`)**
![OutdoorPortrait 5-way comparison](../showcase/benchmark/portrait_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![Pure Algo A2](../showcase/benchmark/portrait_a2.png)](../showcase/benchmark/portrait_a2.png)<br>**Pure Algo (A2)** · MAE `1.7448` · SSIM `0.9709` |
| [![Original](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![Local 4B](../showcase/benchmark/portrait_4b.png)](../showcase/benchmark/portrait_4b.png)<br>**Local 4B (JSON-only)** · MAE `1.7610` · SSIM `0.9692` |
| [![Original](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![Local 9B](../showcase/benchmark/portrait_9b.png)](../showcase/benchmark/portrait_9b.png)<br>**Local 9B (`Qwythos V2`)** · **MAE `1.6789` · SSIM `0.9706`** |
| [![Original](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![Cloud Flash](../showcase/benchmark/portrait_flash.png)](../showcase/benchmark/portrait_flash.png)<br>**Cloud Flash (`M3.1`)** · MAE `1.7663` · SSIM `0.9704` |

**City Street (`CityStreet`)**
![CityStreet 5-way comparison](../showcase/benchmark/citystreet_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![Pure Algo A2](../showcase/benchmark/citystreet_a2.png)](../showcase/benchmark/citystreet_a2.png)<br>**Pure Algo (A2)** · MAE `9.8947` · SSIM `0.7835` |
| [![Original](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![Local 4B](../showcase/benchmark/citystreet_4b.png)](../showcase/benchmark/citystreet_4b.png)<br>**Local 4B (JSON-only)** · MAE `10.1956` · SSIM `0.7600` |
| [![Original](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![Local 9B](../showcase/benchmark/citystreet_9b.png)](../showcase/benchmark/citystreet_9b.png)<br>**Local 9B (`Qwythos V2`)** · MAE `9.9648` · SSIM `0.7756` |
| [![Original](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![Cloud Flash](../showcase/benchmark/citystreet_flash.png)](../showcase/benchmark/citystreet_flash.png)<br>**Cloud Flash (`M3.1`)** · **MAE `9.6334` · SSIM `0.7671`** |

Using two real photographs (`OutdoorPortrait` and `CityStreet`) under a strict `[0, 1]` coordinate protocol and calibrated `~169 KB` gzip budget, we ablated **V0 (grid error text only — pure JSON writing)**, **V1 (vision + JSON)**, and **V2 (vision + error grid + JSON)**:

| Scene | Model | Input Mode | MAE (↓) | SSIM (↑) | Gain vs. Pure-Algo Baseline A2 |
|---|---|---|:---:|:---:|:---:|
| **OutdoorPortrait** | Local **Qwythos-9B-v2** (9B VLM) | **V2 (Vision+Grid)** | **1.6789** | **0.9706** | **`+0.0731`** |
| OutdoorPortrait | Local Qwythos-9B-v2 (9B) | V0 (JSON-only) | 1.7379 | 0.9700 | `+0.0141` |
| **OutdoorPortrait** | **Local Qwen3-4B (4B Text)** | **V0 (JSON-only)** | **1.7610** *(1.6633 in M3.8.1)* | **0.9692** *(0.9711)* | `-0.0090` *(+0.0887)* |
| OutdoorPortrait | Cloud MiniMax M3.1-Flash | V1 (Vision+JSON) | 1.7663 | 0.9704 | `-0.0143` |
| **CityStreet** | Cloud **MiniMax M3.1-Flash** | **V2 (Vision+Grid)** | **9.6334** | 0.7671 | **`+0.2981`** |
| CityStreet | Cloud MiniMax M3.1-Flash | V1 (Vision+JSON) | 9.6534 | 0.7641 | `+0.2781` |
| CityStreet | Local Qwythos-9B-v2 (9B) | V0 (JSON-only) | 10.0153 | **0.7717** | `-0.0838` |
| CityStreet | Local Qwen3-4B (4B Text) | V0 (JSON-only) | 10.1956 | 0.7600 | `-0.2641` |

> **Key Insight — Is There a Real Gain Over Pure Math?**
> 1. **Yes, when visual feedback is present**: On `OutdoorPortrait`, local **9B VLM (`V2`)** beats `A2` by **`+0.0731` MAE** (`1.6789`). On complex `CityStreet`, cloud **MiniMax M3.1-Flash (`V1/V2`)** beats `A2` by **`+0.2781` to `+0.2981` MAE** by allocating primitives to high-frequency architectural ROIs.
> 2. **Blind text-only small models (`V0`) still trail `A2`**: Without vision, `4B` trails `A2` on `CityStreet` (`-0.2641`) and slightly on `OutdoorPortrait` (`-0.0090`).
> 3. **Why this validates the roadmap**: Every model tested here is **100% Zero-shot**—none were ever trained to write `Scene IR` JSON. Yet adding vision already beats `A2`, demonstrating massive headroom once models are explicitly trained via **SFT / RLVR** on this engine.

---

## 3. Future Outlook: Training Next-Generation Image Models by Teaching Them to Write JSON ([LONG_TERM_ROADMAP.md](../LONG_TERM_ROADMAP.md))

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
- **License**: **Apache License 2.0** (please retain [NOTICE](../../NOTICE) attribution; see [COMMERCIAL_AND_ATTRIBUTION.md](../../COMMERCIAL_AND_ATTRIBUTION.md) for citation & partnership info)
- **Get Involved**: Train or fine-tune next-gen JSON-native image generators on this pipeline, submit your VLM to `benchmarks/leaderboard.json`, or help port the C bridge to Windows and Linux.

---

## Appendix: Short Forum / Show HN / Hugging Face Post Teaser

> **Title**: Open Source: Dimensionality-Reduced Painting — Keeping LLMs in Their JSON Comfort Zone and Offloading Rendering to a Physics Engine (Apache-2.0)
>
> Instead of forcing generative models to hallucinate millions of raw pixels, **Hydrogen Brush** compresses image state into a compact `Scene IR` + `<400`-token summaries, **lets the language model stay in its comfort zone (writing JSON)**, and **offloads all rendering to a deterministic physics & geometry engine** (`libmypaint`, xuan-paper ink physics, SDF curves, and 2D Gaussian splats).
> - **Already Implemented**: Bidirectional `.ora` handoff (edit in Krita/MyPaint, resume with AI), `536×674` portrait reconstruction at `MAE 3.428 / SSIM 0.8907` under 5,000 primitives, and a `92`-run multi-model benchmark. Because the model only writes JSON, **even a local 4B text-only model (`Qwen3-4B`) achieves `MAE 1.66–1.76 / SSIM 0.97` on portraits**, while a local 9B VLM hits `1.6789`.
> - **Long-Term Vision**: Training next-gen editable image generators becomes as simple as **teaching a model to write structured JSON** against deterministic physics-engine feedback.
>
> Repo (with sanitized iteration logs, Web Studio & leaderboard): https://github.com/COVID-19godie/hydrogen-brush-public
