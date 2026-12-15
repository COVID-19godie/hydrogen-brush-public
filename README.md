# Hydrogen · A painting engine for AI artists

[Try the interactive study](https://covid-19godie.github.io/hydrogen-brush/) · [Watch the 18-second replay](https://covid-19godie.github.io/hydrogen-brush/study.mp4) · [中文说明](README.zh-CN.md) · [Technical Report](docs/reports/RELEASE_REPORT_EN.md) · [Attribution & Commercial](COMMERCIAL_AND_ATTRIBUTION.md)

Give an agent a brush and an undo button. Hydrogen paints stroke by stroke and saves a layered OpenRaster file that an artist can continue in Krita, MyPaint or GIMP.

> **Core Philosophy — Dimensionality Reduction + JSON Comfort Zone + Physics Rendering**
> - **Reduce image dimensionality**: Compress dense pixel canvases into compact `Scene IR` nodes, `<400`-token semantic summaries, and localized error grids.
> - **Keep LLMs in their JSON comfort zone**: Instead of hallucinating raw RGB pixels, the model acts as an Art Director emitting a compact decision JSON (`diagnosis`, `geometry_share`, `dct_quant_step`, and up to 3 `rois` focus boxes)—allowing even a **4B text-only local model (`Qwen3-4B`)** to reach `MAE 1.66–1.76 / SSIM 0.97` on portraits.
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

## Curated Process, Benchmarks & Web Studio

### Visual Comparison: Original vs. Pure Algo vs. 4B vs. 9B vs. Cloud Flash
Click any individual canvas in the tables below to inspect the full-resolution render on GitHub.

> **Quick Glossary & Key Takeaway**
> - **MAE (↓ lower is better)**: Average per-pixel RGB color error (0–255). **SSIM (↑ higher is better, 0–1)**: Structural similarity to the original photo.
> - **Pure Algo (A2)**: Zero-AI-inference pure-math/DCT baseline at the same `~169 KB` budget.
> - **Real Gain (Zero-shot)**: Even without any fine-tuning on `Scene IR` JSON, **9B VLM (`V2`)** beats `A2` on `OutdoorPortrait` (`+0.0731` MAE), and **Cloud Flash (`V1/V2`)** beats `A2` on `CityStreet` (`+0.28` to `+0.30` MAE)—while blind `V0` 4B still trails `A2`, highlighting huge upside for future SFT/RLVR training.

![Multi-Model Capability Radar](docs/showcase/benchmark/model_radar_compare.png)

#### 1. Outdoor Portrait (`OutdoorPortrait`)
![OutdoorPortrait 5-way comparison](docs/showcase/benchmark/portrait_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Pure Algo A2](docs/showcase/benchmark/portrait_a2.png)](docs/showcase/benchmark/portrait_a2.png)<br>**Pure Algo (A2)** · MAE `1.7448` · SSIM `0.9709` |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![4B JSON-only](docs/showcase/benchmark/portrait_4b.png)](docs/showcase/benchmark/portrait_4b.png)<br>**Local 4B (JSON-only)** · MAE `1.7610` · SSIM `0.9692` |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![9B Qwythos V2](docs/showcase/benchmark/portrait_9b.png)](docs/showcase/benchmark/portrait_9b.png)<br>**Local 9B (`Qwythos V2`)** · **MAE `1.6789` · SSIM `0.9706`** |
| [![Original Portrait](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![Cloud Flash](docs/showcase/benchmark/portrait_flash.png)](docs/showcase/benchmark/portrait_flash.png)<br>**Cloud Flash (`M3.1`)** · MAE `1.7663` · SSIM `0.9704` |

#### 2. City Street (`CityStreet`)
![CityStreet 5-way comparison](docs/showcase/benchmark/citystreet_5way_compare.png)

| Original (Reference) | Model Output (Click any image to zoom) |
| :---: | :---: |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![Pure Algo A2](docs/showcase/benchmark/citystreet_a2.png)](docs/showcase/benchmark/citystreet_a2.png)<br>**Pure Algo (A2)** · MAE `9.8947` · SSIM `0.7835` |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![4B JSON-only](docs/showcase/benchmark/citystreet_4b.png)](docs/showcase/benchmark/citystreet_4b.png)<br>**Local 4B (JSON-only)** · MAE `10.1956` · SSIM `0.7600` |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![9B Qwythos V2](docs/showcase/benchmark/citystreet_9b.png)](docs/showcase/benchmark/citystreet_9b.png)<br>**Local 9B (`Qwythos V2`)** · MAE `9.9648` · SSIM `0.7756` |
| [![Original CityStreet](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![Cloud Flash](docs/showcase/benchmark/citystreet_flash.png)](docs/showcase/benchmark/citystreet_flash.png)<br>**Cloud Flash (`M3.1`)** · **MAE `9.6334` · SSIM `0.7671`** |

- **Technical Release Report**: Read the full [English Technical Report](docs/reports/RELEASE_REPORT_EN.md) ([中文技术报告](docs/reports/RELEASE_REPORT_ZH.md)) covering physical brushes, Scene IR reconstruction (`MAE 6.524 → 3.428`, `SSIM 0.8907`), and M3.8.1 cross-model findings.
- **Photo Reconstruction & Scene IR**: See [docs/process/PHOTO_RECONSTRUCTION_PLAN.md](docs/process/PHOTO_RECONSTRUCTION_PLAN.md) and [docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md](docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md) for the architecture and benchmark iteration log.
- **Multi-Model Leaderboard**: `92` benchmark runs are recorded in [benchmarks/leaderboard.json](benchmarks/leaderboard.json) and visualized in `studio_web/`.
- **Showcase Sessions**: Sample outputs (`ink_08_full_painting`, `open_oil_158244614_v2`, `portrait1214`) are included under `sessions/`.

## 🔮 Future Outlook: Training Next-Generation Image Generation Models

Hydrogen Brush is not only a painting engine—it is designed as a **training & evaluation environment for a new paradigm of controllable, editable image generation models**:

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
