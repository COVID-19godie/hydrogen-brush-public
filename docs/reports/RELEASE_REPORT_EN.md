# Hydrogen Brush: Combining Physical Brushes, Scene IR Reconstruction, and Multi-Model Painting Benchmarks

> **Repository**: [https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)  
> **License**: [Apache License 2.0](../../LICENSE) (Open for research, community PRs, and next-gen image generation model training; please retain [NOTICE](../../NOTICE) attribution)

---

## 1. Motivation: Why Build a Stroke-by-Stroke + Structural Painting Engine?

Modern diffusion and autoregressive image generators produce photorealistic bitmaps in a single forward pass. However, from the perspective of **computer graphics (NPR)** and **real illustration workflows**, flat pixel generation leaves three major gaps:

1. **No Layer-Level Editability**: Artists cannot open the output in Krita or GIMP to tweak an individual highlight, lineart stroke, or base wash.
2. **No Physical Media Process**: There is no authentic stroke order, wet-on-wet pigment pickup, impasto relief, or xuan-paper ink diffusion.
3. **Hard to Refine Locally with AI Agents**: Asking a generative model to fix a single facial feature often alters the entire image, making per-primitive error attribution impossible.

**Hydrogen Brush** takes a different approach: **give an AI agent physical brushes, a compact editable Scene IR (`scene.json`), and an undo button.**  
The agent paints stroke by stroke, trials competing techniques on the exact same starting canvas before committing, and exports a layered OpenRaster (`.ora`) file that human artists can edit in **Krita / MyPaint / GIMP** and hand back to the AI (`--from-ora`).

---

## 2. Architecture: Physical Brush Engine × Scene IR Hybrid Pipeline

```text
Reference Image / Lineart / Prompt
        │
        ├──► Physical Brush Path (libmypaint C Bridge + Xuan Paper Physics)
        │       ├─ 7 oil techniques, wet paint pickup & surface relief normals
        │       ├─ Ink diffusion & dry-brush physics (ink_brush / xuan_physics)
        │       ├─ Cel-shading region lock + highlight/brow anti-clipping
        │       └─ Frame-by-frame timelapse.mp4 + layered .ora export
        │
        └──► Photo Reconstruction Path (Scene IR: scene.json)
                ├─ Continuous primitives: sub-pixel SDF curves & gradient meshes (Scatter / Coons / Adaptive Delaunay)
                ├─ Anisotropic 2D Gaussian splats + multi-scale residual fitting
                ├─ High-frequency detail: Hessian ridge fiber_trace + micro-grain texture_field
                └─ Unified semantic tags (tag_scene / query_scene / edit_region) for low-token local edits
```

### 1. Physical Brushes & Bidirectional `.ora` Collaboration
- **Oil Pipeline**: On a `724×900` study of Monet's *Woman with a Parasol*, Hydrogen Brush trials competing passes (e.g., thin glaze vs. thick impasto highlights) on the same starting canvas and commits only the winner. Across the study, mean absolute RGB error dropped from `15.747` to `6.778`, while edge F1 rose from `11.45%` to `83.63%`.
- **Xuan-Paper Ink & Cel Anti-Clipping**: `engine/ink_brush.py` and `engine/xuan_physics.py` simulate ink bleeding and dry-brush splits; in cel-shading mode, highlights passing over lineart attenuate lineart alpha to `18%`, and hair/brow overlaps attenuate to `42%`.

### 2. Scene IR Photo Reconstruction (M1–M2.5 Evolution)
To push beyond pure brush limits on photorealistic subjects, [engine/scene_ir.py](../../engine/scene_ir.py) introduces a compact, resolution-independent `scene.json` representation (`4x` downsampled to `1x` consistency MAE is just `0.1191`):
- **Coarse Mesh + Residual Splats**: An `AdaptiveMesh(512)` base paired with `Gaussian2D(4488)` residuals consistently outperformed pure-mesh and pure-Gaussian baselines under a `5,000`-primitive budget.
- **Joint Color Solver & Low-Energy Pruning**: Implementing `refine_gaussian_splats` via transmittance weights $W_i(p)=\alpha_i(p)\prod_{j>i}(1-\alpha_j(p))$ alongside barycentric mesh vertex re-solving eliminates background triangle artifacts.
- **Measured Result** (`536×674` real portrait photo, `5,000`-primitive budget):
  - `MAE`: `6.524` → **`3.428`** (-47.5%)
  - `SSIM`: `0.8331` → **`0.8907`**
  - Compact `253.6 KB` scene file, `40.91s` pure NumPy/OpenCV runtime.
- **Equal-Cost Geometry + DCT Hybrid (M3.5)**: Reaches `SSIM 0.8768 / MAE 3.953` at `64 KB` (gzip) and `SSIM 0.9358 / MAE 2.336` at `167 KB`.

### 3. Semantic Tagging & Low-Token Local Edits (M2.6)
Both physical brush strokes and Scene IR nodes share unified semantic tags. Instead of reading the entire `scene.json`, an agent calls `query_scene` (`<400` tokens summary) to inspect regions like `eyes` or `coat`, then runs `edit_region` to recolor, prune, or replay affected `libmypaint` layers.

---

## 3. Multi-Model Benchmark: Local 9B Multimodal vs. Cloud LLMs (M3.8.1b)

We built an automated evaluation pipeline with `92` logged runs ([benchmarks/leaderboard.json](../../benchmarks/leaderboard.json), visualized in `studio_web/`). Using two real photographs (`OutdoorPortrait` and `CityStreet`) under a strict `[0, 1]` coordinate protocol and calibrated `~169 KB` gzip budget, we ablated **V0 (grid error text only)**, **V1 (vision only)**, and **V2 (vision + error grid)**:

| Scene | Model | Input Mode | MAE (↓) | SSIM (↑) | Gain vs. Pure-Algo Baseline A2 |
|---|---|---|:---:|:---:|:---:|
| **OutdoorPortrait** | Local **Qwythos-9B-v2** (9B VLM) | **V2 (Vision+Grid)** | **1.6789** | **0.9706** | **`+0.0731`** |
| OutdoorPortrait | Local Qwythos-9B-v2 (9B) | V0 (Text-only) | 1.7379 | 0.9700 | `+0.0141` |
| OutdoorPortrait | Local Qwen3-4B (4B) | V0 (Text-only) | 1.7610 | 0.9692 | `-0.0090` |
| OutdoorPortrait | Cloud MiniMax M3.1-Flash | V1 (Vision-only) | 1.7663 | 0.9704 | `-0.0143` |
| **CityStreet** | Cloud **MiniMax M3.1-Flash** | **V2 (Vision+Grid)** | **9.6334** | 0.7671 | **`+0.2981`** |
| CityStreet | Cloud MiniMax M3.1-Flash | V1 (Vision-only) | 9.6534 | 0.7641 | `+0.2781` |
| CityStreet | Local Qwythos-9B-v2 (9B) | V0 (Text-only) | 10.0153 | **0.7717** | `-0.0838` |
| CityStreet | Local Qwen3-4B (4B) | V0 (Text-only) | 10.1956 | 0.7600 | `-0.2641` |

### Key Takeaways
1. **A local 9B VLM is highly competitive on structured portraits**: With `V2` (vision + error grid), local `Qwythos-9B-v2` achieved `1.6789` MAE on `OutdoorPortrait`, beating both 4B text-only and larger cloud baselines.
2. **Complex high-frequency scenes reward stronger visual budget allocation**: On `CityStreet`, text-only small models struggled against the mathematical `A2` baseline, whereas visual feedback (`V1/V2`) enabled `M3.1-Flash` to allocate geometric primitives to high-frequency ROIs, improving MAE by `+0.28` to `+0.30`.

---

## 4. Open-Source Scope, License & Call for Contributors

We extracted the core engine, Studio Web UI, leaderboard data, and sanitized iteration logs ([docs/process/](../../docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md)) into a clean public repository:

- **GitHub**: [https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)
- **License**: **Apache License 2.0** (please retain [NOTICE](../../NOTICE) attribution)
- **How to Get Involved**:
  1. **Next-Gen Image Model Training**: `Scene IR` + physical stroke traces provide structured, editable supervision signals for training sequential or vector-hybrid image generators.
  2. **Benchmark Your Model / Contribute PRs**: Run your local or cloud VLM against `leaderboard.json`, or help port the C bridge (`_mypaint_bridge.c` / `_ink_brush.cpp`) to Windows and Linux.
  3. **Attribution & Commercial Collaboration**: See [COMMERCIAL_AND_ATTRIBUTION.md](../../COMMERCIAL_AND_ATTRIBUTION.md) for citation format and partnership inquiries.

---

## Appendix: Short Forum / Show HN / Hugging Face Post Teaser

> **Title**: Show HN / Open Source: Hydrogen Brush – Physical brushes + Scene IR reconstruction for AI artists (Apache-2.0)
>
> Most AI image generators output a flat bitmap in one shot—artists can't edit layers, and agents can't cleanly undo or refine individual strokes. I'm open-sourcing **Hydrogen Brush** (`Apache-2.0`), a stroke-by-stroke painting engine built around `libmypaint`, xuan-paper ink physics, and an editable `Scene IR`:
> - **Human-AI `.ora` Handoff**: AI paints stroke by stroke and exports layered OpenRaster (`.ora`) files that artists can edit in Krita/MyPaint and hand back to the AI (`--from-ora`).
> - **Scene IR Photo Reconstruction**: Combines gradient meshes, anisotropic 2D Gaussian splats, and Hessian fiber tracing—dropping `536×674` portrait MAE from `6.524` to `3.428` (`SSIM 0.8907`) under 5,000 primitives, with resolution-independent `1x/2x/4x` replay.
> - **Local 9B vs. Cloud VLM Benchmarks**: Includes `92` logged runs (`benchmarks/leaderboard.json`) and a Web UI. A local 9B VLM (`Qwythos-9B-v2`) with visual+grid feedback reached `1.6789` MAE on portraits, while visual feedback on complex street scenes gave cloud models a `+0.30` MAE gain over pure algorithmic baselines.
>
> PRs, new model benchmark entries, and experiments using this pipeline to train next-gen editable image generators are all welcome!  
> Repo: https://github.com/COVID-19godie/hydrogen-brush-public
