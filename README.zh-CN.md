# Hydrogen — 让 AI 逐笔绘画，让画师接着创作

[English README](README.md) · [论文 PDF](paper/main.pdf) · [中文对照 PDF](paper/main_zh.pdf) · [中文阅读版](paper/paper_zh.md) · [DOI: 10.5281/zenodo.25406470](https://doi.org/10.5281/zenodo.25406470) · [中文技术报告](docs/reports/RELEASE_REPORT_ZH.md) · [画师手册](docs/ARTIST_GUIDE.md) · [署名与商业合作](COMMERCIAL_AND_ATTRIBUTION.md)

Hydrogen 是一个可编程绘画引擎。AI 可以用画笔铺色、塑形、调整光影。画师可以在 Krita、MyPaint 或 GIMP 中打开分层的 `.ora` 工程，修改其中一层，再交给 AI 继续画。

> **核心理念：图像信息降维 × 语言模型写 JSON 舒适区 × 物理引擎渲染**
> - **把图像信息降维**：将高维像素画布压缩为紧凑的 `Scene IR` 图元、`<400 token` 语义摘要与局部误差网格。
> - **让语言模型待在“写 JSON”的舒适区**：模型不需要预测像素，而是扮演“总指挥”只输出紧凑的调度 JSON（诊断 `diagnosis`、几何预算占比 `geometry_share`、DCT 步长及最多 3 个 `rois` 精修框），本地几何与物理引擎负责闭环拟合与渲染——**仅 4B 参数的本地纯文本模型（`Qwen3-4B`）**即可驱动完整闭环，并在单人像上重建到 `MAE 1.66–1.76 / SSIM ≈0.97`，与零 AI 的 DCT 基线（`1.74–1.75`）同一区间，但目前还不能稳定胜过基线（见下方受控对比表）。
> - **渲染交给物理引擎**：`libmypaint`、宣纸水墨物理、SDF 曲线与 2D 高斯图元负责全部确定性光栅化与物理光影。
> - **远期规划**：训练新一代可控生图模型，只需要“教模型学会写 JSON”并用物理引擎渲染作反馈（详见 [远期规划](docs/LONG_TERM_ROADMAP.md)）。

---

## ✨ 精选画风展示（全部由 Hydrogen 驱动绘制）

| 国风墨韵 (`chinese_ink`) | 彩铅叠色 (`colored_pencil`) |
| :---: | :---: |
| ![chinese_ink](docs/showcase/chinese_ink.png) | ![colored_pencil](docs/showcase/colored_pencil.png) |
| **写意柿子 · 叶子洇墨与自然叶脉** | **草莓奶油纸杯蛋糕 · 彩铅排线与立体奶油** |

| 赛璐珞平涂 (`cel_shading`) | 没骨水彩 (`boneless_watercolor`) |
| :---: | :---: |
| ![cel_shading](docs/showcase/cel_shading.png) | ![boneless_watercolor](docs/showcase/boneless_watercolor.png) |
| **赛璐珞少女 · 像素级分区 + 高光断线/眉发防穿模** | **没骨水彩 · 湿画晕染与多层叠加** |

---

## 🧠 核心原理与技术亮点

1. **真实物理笔刷引擎 (`libmypaint` C Bridge & 宣纸水墨物理)**
   - 通过 `engine/_mypaint_bridge.c` 封装 `libmypaint` 物理笔刷动力学，并新增 `engine/ink_brush.py` / `engine/xuan_physics.py` 水墨宣纸物理模拟，配合 `engine/mypaint_canvas.py` 支持水墨洇染、彩铅排线、水彩湿叠、赛璐珞平涂与空气感阴影，并实时记录每一笔的渲染过程生成延时摄影 (`timelapse.mp4`)。

2. **图像结构重建 (`Scene IR`) 与语义分区 (`tag_scene` / `edit_region`)**
   - `engine/scene_ir.py` 支持渐变网格、各向异性 2D 高斯图元、解析曲线与纤维追踪，配合 `analyze-ref` 与 `c.selection("region")` 实现像素级封闭分区与局部无损返修。

3. **赛璐珞防穿模算法 (`apply_cel_anti_clipping`)**
   - 自动处理高光断线（高光经过线稿时线稿透明度衰减至 `18%`）与眉发半透（交叠区柔和衰减至 `42%`）。

4. **AI 画完、人接着修的 `.ora` 双向接力 (`OpenRaster`)**
   - 每次绘制都会导出标准分层的 `project.ora`；人类画师可用 **Krita / MyPaint / GIMP** 修改后通过 `--from-ora` 重新导入继续绘制。

5. **2D 结构梯度光效与分材质渲染（详见 [LIGHTING.md](docs/LIGHTING.md)）**
   - 内置 `skin` / `hair` / `matte` / `metal` / `translucent` 五种材质预设与可微调参数，光影自动分离写入独立 `.ora` 图层。

---

## 📊 闭环 Scene IR 评测：当前证据（原图 / 纯算法 / 4B / 9B / 云端 Flash）

两张真实照片（`OutdoorPortrait` 户外人像、`CityStreet` 城市街景），在 **≈165 KiB gzip（≈169 kB）载荷预算**下重建（[benchmarks/leaderboard.json](benchmarks/leaderboard.json) 共 `92` 组记录；数据集：[Zhang-mg/hydrogen-brush-benchmark](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark)）。所有模型均为 **Zero-shot**，未在 Scene IR JSON 上训练或微调。

**名词解释**
- **MAE（↓）**：与原图逐像素 RGB 平均绝对误差（0–255）。**SSIM（↑，0–1）**：结构相似度。
- **A2（零 AI 基线）**：同等预算下纯数学 DCT 重构，不调用语言模型。**A2-sweep**（批次 `m381b`）用参考图按图选择 DCT 量化步长（人像 `q=2.2`、街景 `q=2.5`），比批次 `m381` 的默认 `A2` 更强。
- **输入模式**：`V0` = 纯文本（只给误差统计，输出 JSON 计划）；`V1` = 参考图 + 当前渲染 + JSON；`V2` = `V1` + 4×4 误差网格。
- **批次**：`m381`（较早）与 `m381b`（修正 `[0, 1]` 坐标协议并加入闭环 gzip 校准后）。**只能在同一批次内比较数字。**

> **当前数据支持什么、不支持什么**
> - 在当前协议批次 `m381b` + 调优后的 `A2-sweep` 基线下：**16 个零样本模型运行中 4 个在 MAE 上胜过 A2，0 个同时在 MAE 与 SSIM 上胜过 A2**（2 张图 × 每格 1 次，无重复实验）。
> - 同一配置在两批次间会翻转：4B 纯文本 `V0` 在 `OutdoorPortrait` 上于批次 `m381` 为 `1.6633`（A2 `1.7520`），到 `m381b` 变为 `1.7610`（A2-sweep `1.7448`）；9B 多模态 `V2` 在 `m381b` 为 `1.6789`，在 `m381` 为 `1.7825`（A2 `1.7520`）。
> - 因此这**还不能证明零样本 VLM 稳定优于纯算法编解码器**。它确实证明：4B 纯文本模型可以驱动完整 JSON→引擎闭环，并在人像上落在与调优后 DCT 基线相同的 MAE 区间；每一步都是确定性、可复算的，可作为 JSON 原生 Agent 的评测/训练环境。
> - 要让对比更有说服力：补 `r02`/`r03` 重复（报告均值 ± 标准差）、≥20 张留出场景、固定协议并同时报告默认与调优 A2、以及经过 SFT/RLVR 训练的基线。欢迎贡献。

### 实测效果对比 — 批次 `m381b`（点击任意单图可放大查看无损原图）

![多模型能力雷达图](docs/showcase/benchmark/model_radar_compare.png)

#### 1. 户外人像（`OutdoorPortrait`）
![OutdoorPortrait 5-way comparison](docs/showcase/benchmark/portrait_5way_compare.png)

| 原图（Reference） | 模型重构结果（点击任意单图可放大） |
| :---: | :---: |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![纯算法 A2-sweep](docs/showcase/benchmark/portrait_a2.png)](docs/showcase/benchmark/portrait_a2.png)<br>**零 AI 基线（A2-sweep）** · MAE `1.7448` · SSIM `0.9709`<br>`m381b_A2sweep_OutdoorPortrait` |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![本地 4B 纯文本 V0](docs/showcase/benchmark/portrait_4b.png)](docs/showcase/benchmark/portrait_4b.png)<br>**本地 4B 纯文本（`V0`）** · MAE `1.7610` · SSIM `0.9692`<br>`m381b_V0_4B_L3_OutdoorPortrait_r01` |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![本地 9B 多模态 V2](docs/showcase/benchmark/portrait_9b.png)](docs/showcase/benchmark/portrait_9b.png)<br>**本地 9B 多模态（`V2`）** · MAE `1.6789` · SSIM `0.9706`<br>`m381b_V2_9B-V_L3_OutdoorPortrait_r01` |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![云端 M3.1-Flash V1](docs/showcase/benchmark/portrait_flash.png)](docs/showcase/benchmark/portrait_flash.png)<br>**云端 MiniMax M3.1-Flash（`V1`）** · MAE `1.7663` · SSIM `0.9704`<br>`m381b_V1_M3.1_L3_OutdoorPortrait_r01` |

#### 2. 城市街景（`CityStreet`）
![CityStreet 5-way comparison](docs/showcase/benchmark/citystreet_5way_compare.png)

| 原图（Reference） | 模型重构结果（点击任意单图可放大） |
| :---: | :---: |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![纯算法 A2-sweep](docs/showcase/benchmark/citystreet_a2.png)](docs/showcase/benchmark/citystreet_a2.png)<br>**零 AI 基线（A2-sweep）** · MAE `9.8947` · SSIM `0.7835`<br>`m381b_A2sweep_CityStreet` |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![本地 4B 纯文本 V0](docs/showcase/benchmark/citystreet_4b.png)](docs/showcase/benchmark/citystreet_4b.png)<br>**本地 4B 纯文本（`V0`）** · MAE `10.1956` · SSIM `0.7600`<br>`m381b_V0_4B_L3_CityStreet_r01` |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![本地 9B 多模态 V2](docs/showcase/benchmark/citystreet_9b.png)](docs/showcase/benchmark/citystreet_9b.png)<br>**本地 9B 多模态（`V2`）** · MAE `10.0080` · SSIM `0.7751`<br>`m381b_V2_9B-V_L3_CityStreet_r01` |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![云端 M3.1-Flash V2](docs/showcase/benchmark/citystreet_flash.png)](docs/showcase/benchmark/citystreet_flash.png)<br>**云端 MiniMax M3.1-Flash（`V2`）** · MAE `9.6334` · SSIM `0.7671`<br>`m381b_V2_M3.1_L3_CityStreet_r01` |

### 受控结果 — 批次 `m381b`（当前协议）

**OutdoorPortrait** — A2-sweep 基线：MAE `1.7448` / SSIM `0.9709`（`m381b_A2sweep_OutdoorPortrait`）

| Run ID | 模型与输入模式 | MAE | SSIM | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---|---:|---:|---:|---:|
| `m381b_V0_4B_L3_OutdoorPortrait_r01` | 4B `V0` — Qwen3-4B，纯文本 | 1.7610 | 0.9692 | +0.0162 | -0.0017 |
| `m381b_V0_9B-T_L3_OutdoorPortrait_r01` | 9B-T `V0` — Qwen3.5-9B，纯文本 | 1.7379 | 0.9700 | -0.0069 | -0.0009 |
| `m381b_V0_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V0` — Qwythos-9B-v2 多模态 | 1.7505 | 0.9696 | +0.0057 | -0.0013 |
| `m381b_V1_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V1` — Qwythos-9B-v2 多模态 | 1.7556 | 0.9691 | +0.0108 | -0.0018 |
| `m381b_V2_9B-V_L3_OutdoorPortrait_r01` | 9B-V `V2` — Qwythos-9B-v2 多模态 | 1.6789 | 0.9706 | -0.0659 | -0.0003 |
| `m381b_V0_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V0` — MiniMax M3.1-Flash | 1.8412 | 0.9685 | +0.0964 | -0.0024 |
| `m381b_V1_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V1` — MiniMax M3.1-Flash | 1.7663 | 0.9704 | +0.0215 | -0.0005 |
| `m381b_V2_M3.1_L3_OutdoorPortrait_r01` | M3.1 `V2` — MiniMax M3.1-Flash | 1.8233 | 0.9687 | +0.0785 | -0.0022 |

**CityStreet** — A2-sweep 基线：MAE `9.8947` / SSIM `0.7835`（`m381b_A2sweep_CityStreet`）

| Run ID | 模型与输入模式 | MAE | SSIM | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---|---:|---:|---:|---:|
| `m381b_V0_4B_L3_CityStreet_r01` | 4B `V0` — Qwen3-4B，纯文本 | 10.1956 | 0.7600 | +0.3009 | -0.0235 |
| `m381b_V0_9B-T_L3_CityStreet_r01` | 9B-T `V0` — Qwen3.5-9B，纯文本 | 10.1104 | 0.7696 | +0.2157 | -0.0139 |
| `m381b_V0_9B-V_L3_CityStreet_r01` | 9B-V `V0` — Qwythos-9B-v2 多模态 | 10.0153 | 0.7717 | +0.1206 | -0.0118 |
| `m381b_V1_9B-V_L3_CityStreet_r01` | 9B-V `V1` — Qwythos-9B-v2 多模态 | 10.1420 | 0.7613 | +0.2473 | -0.0222 |
| `m381b_V2_9B-V_L3_CityStreet_r01` | 9B-V `V2` — Qwythos-9B-v2 多模态 | 10.0080 | 0.7751 | +0.1133 | -0.0084 |
| `m381b_V0_M3.1_L3_CityStreet_r01` | M3.1 `V0` — MiniMax M3.1-Flash | 9.9620 | 0.7746 | +0.0673 | -0.0089 |
| `m381b_V1_M3.1_L3_CityStreet_r01` | M3.1 `V1` — MiniMax M3.1-Flash | 9.6534 | 0.7641 | -0.2413 | -0.0194 |
| `m381b_V2_M3.1_L3_CityStreet_r01` | M3.1 `V2` — MiniMax M3.1-Flash | 9.6334 | 0.7671 | -0.2613 | -0.0164 |

Δ = 模型 − 同批次 A2-sweep（ΔMAE 越负 / ΔSSIM 越正越好）。较早批次 `m381`（默认 `A2` 基线：`OutdoorPortrait` 1.7520 / 0.9706、`CityStreet` 9.9315 / 0.7818）完整保存在 `benchmarks/leaderboard.json`，逐行表见 [Hugging Face 数据卡片](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark)。它在若干格与 `m381b` 结论相反（如 9B 多模态 `V2` 在 `OutdoorPortrait`：`m381` 为 1.7825 vs A2 1.7520，`m381b` 为 1.6789 vs 1.7448），因此两批都列出。

**局限性（引用单个数字前请先读）**：仅 2 张照片、每（模型×模式×照片）1 次运行，无重复实验与误差棒；`m381` 与 `m381b` 的坐标协议/校准及 A2 定义不同，**跨批次比较无效**；`A2-sweep` 用参考图按图选择量化步长；榜单未去重——例如 `m381_V1_9B-V_L3_CityStreet_r01` 与 `m381b_A2sweep_CityStreet` 输出字节级一致（同图哈希、同指标），早期 `m36` L1/L2 多行在不同模型间数值雷同；全部为零样本（未在 Scene IR JSON 上训练）。

- **完整技术报告**：[中文技术报告（含论坛精华短帖）](docs/reports/RELEASE_REPORT_ZH.md) · [English Technical Report](docs/reports/RELEASE_REPORT_EN.md)
- **工程与实验复盘**：[照片重建架构计划](docs/process/PHOTO_RECONSTRUCTION_PLAN.md) · [M3.8.1 迭代日志](docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md)
- **多模型跑分数据**：[benchmarks/leaderboard.json](benchmarks/leaderboard.json)（已收录 `92` 组评测，可在 `studio_web/` 启动可视化榜单查看）
- **精选作品存档**：`sessions/` 下保留了水墨（`ink_08_full_painting`）、油画（`open_oil_158244614_v2`）与人像重建（`portrait1214`）的成品与延时视频。

---

## 🔮 未来展望：用“教模型写 JSON”训练新一代图像生成模型

Hydrogen Brush 不只是一个绘画工具，它更是一套面向**下一代可控、可编辑图像生成模型**的训练与评测基础设施（详见 [LONG_TERM_ROADMAP.md](docs/LONG_TERM_ROADMAP.md)）。

> 本节是**研究路线图**，不是已证实的结论：上面的零样本数字是起点，而非本范式已经胜出的证据。

1. **原生“写 JSON”生图新范式（无需从头训练像素扩散解码器）**：
   - 通过将图像信息降维为 `Scene IR` 与物理笔刷指令，**训练一个会画画的新模型只需要教它学会写结构化 JSON**——让模型待在语言推理的舒适区，把连续光栅化与物理光影全部交给确定性引擎。
2. **物理引擎即天然“可验证强化学习（RLVR）”环境**：
   - 就像代码沙盒和单测推动了推理模型的强化学习突破，Hydrogen Brush 的渲染引擎能对模型输出的每一段 JSON 给出**精确、零幻觉的定量反馈**（`MAE`、`SSIM`、`Edge F1`、字节效率与局部增益），非常适合 GRPO / PPO 强化微调。
3. **人类 `.ora` 接力轨迹 = 高质量因果偏好数据（SFT / DPO）**：
   - 每次 `undo`、`edit_region` 以及画师在 Krita/MyPaint 中修改图层后交回 AI 续画（`--from-ora`），都会沉淀出 `创作意图 → JSON 笔触 → 渲染变化 → 人类纠错` 的完整因果轨迹，是训练交互式创作 Agent 的稀缺数据源。
4. **双层词典 + 「大模型大脑 + 小模型手脚」**：
   - 结合离线提炼的结构/光影词典与纹理/笔触词典，加上轻量级局部条件生成器，逐步从“高保真临摹”走向“无参考照片级可控原创”。

---

## 🚀 快速开始

### 环境准备

```bash
# 核心依赖（绘画 / 分区 / .ora / 线稿诊断）
uv sync
uv sync --group dev      # pytest 测试：uv run python -m pytest -q

# 编译 libmypaint 桥接动态库（macOS / Linux，需先安装 libmypaint, json-c, glib-2.0）
cc -dynamiclib -O3 engine/_mypaint_bridge.c \
  -I/opt/homebrew/opt/libmypaint/include/libmypaint -I/opt/homebrew/include \
  -I/opt/homebrew/opt/glib/include/glib-2.0 \
  -I/opt/homebrew/opt/glib/lib/glib-2.0/include \
  -L/opt/homebrew/opt/libmypaint/lib -lmypaint -o engine/_mypaint_bridge.so
```

### 常用 CLI 命令 (`brush_cli.py`)

```bash
# 1. 启动常驻画室 Daemon
uv run python engine/daemon.py

# 2. 创建指定画风的绘画会话
uv run python brush_cli.py --ai my_agent init --id my_session --width 1280 --height 720 --style cel_shading

# 3. 置入线稿参考并分区分析
uv run python brush_cli.py reference my_session path/to/lineart.png --mode lineart
uv run python brush_cli.py lineart-check my_session
uv run python brush_cli.py analyze-ref my_session

# 4. 导出最终成图、.ora 分层工程与延时摄影
uv run python brush_cli.py render my_session
```

---

## 📜 开源协议、署名要求与商业合作

- **开源协议**：本项目采用 **[Apache License 2.0](LICENSE)** 开源，欢迎社区参与迭代、科研实验以及新架构生图模型的训练。
- **署名与致谢**：根据 Apache-2.0 第 4(c)(d) 条，任何分发、衍生项目、数据集或模型训练产物**必须保留 [NOTICE](NOTICE) 文件**并署名原作者 `zmg (COVID-19godie)`。
- **商业合作与自愿分红**：若本项目助力商业产品产生显著营收，或需要企业级定制授权与技术支持，欢迎通过 [COMMERCIAL_AND_ATTRIBUTION.md](COMMERCIAL_AND_ATTRIBUTION.md) 中的方式联系作者。
