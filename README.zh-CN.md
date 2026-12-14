# Hydrogen — 让 AI 逐笔绘画，让画师接着创作

[English README](README.md) · [中文技术报告](docs/reports/RELEASE_REPORT_ZH.md) · [画师手册](docs/ARTIST_GUIDE.md) · [署名与商业合作](COMMERCIAL_AND_ATTRIBUTION.md)

Hydrogen 是一个可编程绘画引擎。AI 可以用画笔铺色、塑形、调整光影。画师可以在 Krita、MyPaint 或 GIMP 中打开分层的 `.ora` 工程，修改其中一层，再交给 AI 继续画。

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

## 📊 过程公开与多模型跑分榜单

- **完整技术报告**：[中文技术报告（含论坛精华短帖）](docs/reports/RELEASE_REPORT_ZH.md) · [English Technical Report](docs/reports/RELEASE_REPORT_EN.md)
- **工程与实验复盘**：[照片重建架构计划](docs/process/PHOTO_RECONSTRUCTION_PLAN.md) · [M3.8.1 迭代日志](docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md)
- **多模型跑分数据**：[benchmarks/leaderboard.json](benchmarks/leaderboard.json)（已收录 `92` 组评测，可在 `studio_web/` 启动可视化榜单查看）
- **精选作品存档**：`sessions/` 下保留了水墨（`ink_08_full_painting`）、油画（`open_oil_158244614_v2`）与人像重建（`portrait1214`）的成品与延时视频。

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
