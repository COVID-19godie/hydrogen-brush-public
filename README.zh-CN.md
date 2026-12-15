# Hydrogen — 让 AI 逐笔绘画，让画师接着创作

[English README](README.md) · [中文技术报告](docs/reports/RELEASE_REPORT_ZH.md) · [画师手册](docs/ARTIST_GUIDE.md) · [署名与商业合作](COMMERCIAL_AND_ATTRIBUTION.md)

Hydrogen 是一个可编程绘画引擎。AI 可以用画笔铺色、塑形、调整光影。画师可以在 Krita、MyPaint 或 GIMP 中打开分层的 `.ora` 工程，修改其中一层，再交给 AI 继续画。

> **核心理念：图像信息降维 × 语言模型写 JSON 舒适区 × 物理引擎渲染**
> - **把图像信息降维**：将高维像素画布压缩为紧凑的 `Scene IR` 图元、`<400 token` 语义摘要与局部误差网格。
> - **让语言模型待在“写 JSON”的舒适区**：模型不需要预测像素，而是扮演“总指挥”只输出紧凑的调度 JSON（诊断 `diagnosis`、几何预算占比 `geometry_share`、DCT 步长及最多 3 个 `rois` 精修框），本地几何与物理引擎负责闭环拟合与渲染——这让**仅 4B 参数的本地纯文本模型（`Qwen3-4B`）**都能在人像重建上跑出 `MAE 1.66–1.76 / SSIM 0.97`。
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

## 📊 过程公开与多模型跑分榜单（原图 / 纯算法 / 4B / 9B / 云端 Flash 实测对比）

> 点击下方表格中的任意单张画布，均可直接放大查看无损原图细节。
>
> **名词解释与核心结论**
> - **MAE（平均绝对误差，越低越好）**：生成图与原图逐像素 RGB 色差（0–255）平均值；**SSIM（结构相似性，越高越好，0–1）**：贴近人眼视觉的轮廓与结构还原度。
> - **纯算法基线（A2）**：**零 AI 推理成本**的纯数学/DCT 对照组（同 `~169 KB` 预算），用来检验 AI 是否真的带来了超额增益。
> - **真实增益**：在参测模型**全部未微调（Zero-shot）**的情况下，**9B 多模态（`V2`）**已在人像上跑赢 `A2`（`+0.0731` MAE），**云端 Flash（`V1/V2`）**在复杂街景上跑赢 `A2`（`+0.28–0.30` MAE）；而纯文本盲画 `4B` 仍略逊于 `A2`，这正好印证了后续用本引擎做 **SFT/RLVR 教模型写 JSON** 的巨大提升空间。

![多模型能力雷达图](docs/showcase/benchmark/model_radar_compare.png)

### 1. 户外人像（`OutdoorPortrait`）
![OutdoorPortrait 5-way comparison](docs/showcase/benchmark/portrait_5way_compare.png)

| 原图（Reference） | 模型重构结果（点击任意单图可放大） |
| :---: | :---: |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![纯算法 A2](docs/showcase/benchmark/portrait_a2.png)](docs/showcase/benchmark/portrait_a2.png)<br>**纯算法基线（A2）** · MAE `1.7448` · SSIM `0.9709` |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![本地 4B](docs/showcase/benchmark/portrait_4b.png)](docs/showcase/benchmark/portrait_4b.png)<br>**本地 4B（仅写 JSON）** · MAE `1.7610` · SSIM `0.9692` |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![本地 9B](docs/showcase/benchmark/portrait_9b.png)](docs/showcase/benchmark/portrait_9b.png)<br>**本地 9B（`Qwythos V2`）** · **MAE `1.6789` · SSIM `0.9706`** |
| [![原图](docs/showcase/benchmark/01_outdoor_portrait.jpg)](docs/showcase/benchmark/01_outdoor_portrait.jpg) | [![云端 Flash](docs/showcase/benchmark/portrait_flash.png)](docs/showcase/benchmark/portrait_flash.png)<br>**云端 Flash（`M3.1`）** · MAE `1.7663` · SSIM `0.9704` |

### 2. 城市街景（`CityStreet`）
![CityStreet 5-way comparison](docs/showcase/benchmark/citystreet_5way_compare.png)

| 原图（Reference） | 模型重构结果（点击任意单图可放大） |
| :---: | :---: |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![纯算法 A2](docs/showcase/benchmark/citystreet_a2.png)](docs/showcase/benchmark/citystreet_a2.png)<br>**纯算法基线（A2）** · MAE `9.8947` · SSIM `0.7835` |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![本地 4B](docs/showcase/benchmark/citystreet_4b.png)](docs/showcase/benchmark/citystreet_4b.png)<br>**本地 4B（仅写 JSON）** · MAE `10.1956` · SSIM `0.7600` |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![本地 9B](docs/showcase/benchmark/citystreet_9b.png)](docs/showcase/benchmark/citystreet_9b.png)<br>**本地 9B（`Qwythos V2`）** · MAE `9.9648` · SSIM `0.7756` |
| [![原图](docs/showcase/benchmark/02_city_street.jpg)](docs/showcase/benchmark/02_city_street.jpg) | [![云端 Flash](docs/showcase/benchmark/citystreet_flash.png)](docs/showcase/benchmark/citystreet_flash.png)<br>**云端 Flash（`M3.1`）** · **MAE `9.6334` · SSIM `0.7671`** |

- **完整技术报告**：[中文技术报告（含论坛精华短帖）](docs/reports/RELEASE_REPORT_ZH.md) · [English Technical Report](docs/reports/RELEASE_REPORT_EN.md)
- **工程与实验复盘**：[照片重建架构计划](docs/process/PHOTO_RECONSTRUCTION_PLAN.md) · [M3.8.1 迭代日志](docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md)
- **多模型跑分数据**：[benchmarks/leaderboard.json](benchmarks/leaderboard.json)（已收录 `92` 组评测，可在 `studio_web/` 启动可视化榜单查看）
- **精选作品存档**：`sessions/` 下保留了水墨（`ink_08_full_painting`）、油画（`open_oil_158244614_v2`）与人像重建（`portrait1214`）的成品与延时视频。

---

## 🔮 未来展望：用“教模型写 JSON”训练新一代图像生成模型

Hydrogen Brush 不只是一个绘画工具，它更是一套面向**下一代可控、可编辑图像生成模型**的训练与评测基础设施（详见 [LONG_TERM_ROADMAP.md](docs/LONG_TERM_ROADMAP.md)）：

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
