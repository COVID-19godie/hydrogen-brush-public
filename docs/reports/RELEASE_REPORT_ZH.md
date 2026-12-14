# Hydrogen Brush 开源技术报告：从物理笔刷、Scene IR 结构重建到端侧 9B 与云端大模型的绘画能力实测

> **仓库地址**：[https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)  
> **开源协议**：[Apache License 2.0](../../LICENSE)（欢迎科研、社区共建与新架构生图模型训练；分发与衍生作品请保留 [NOTICE](../../NOTICE) 署名）

---

## 一、写在前面：为什么我们要做“逐笔绘制 + 结构化重建”的绘画引擎？

过去两年，扩散模型（Diffusion）和自回归图像生成已经能以极高分辨率“一次性”输出逼真画面。但站在**计算机图形学（NPR）**和**真实绘画工作流**的角度，像素级端到端生图依然存在三个痛点：

1. **不可控与不可编辑**：生成结果是一张扁平位图，人类画师无法打开图层单独修改某一笔高光、线稿或底色。
2. **缺乏笔触与物理介质过程**：没有真实的运笔顺序、湿画叠加、宣纸洇染或油画颜料堆积感。
3. **难以用于 Agent 精细返修与可解释评测**：模型改一个局部往往牵一发而动全身，很难量化“每一笔/每个图元到底带来了多少误差下降”。

**Hydrogen Brush** 试图探索另一条路径：**给 AI 一支物理画笔、一套紧凑的可编辑场景中间表示（Scene IR）和一个“撤销键（Undo）”。**  
AI 可以逐笔作画、在相同底图上对比多种技法后再决定是否保留（Commit / Rollback），最终导出标准分层的 OpenRaster（`.ora`）工程——人类画师可以直接用 **Krita / MyPaint / GIMP** 打开继续精修，甚至再交回给 AI 接力。

---

## 二、核心架构：物理笔刷引擎 × Scene IR 混合管线

```text
参考图 / 线稿 / 文本指令
        │
        ├──► 传统物理画笔路径 (libmypaint C Bridge + 宣纸水墨物理)
        │       ├─ 油画七大技法规划、湿颜料拾取与表面浮雕法线
        │       ├─ 宣纸流体洇染 (ink_brush / xuan_physics)
        │       ├─ 赛璐珞像素级封闭分区 + 高光断线/眉发防穿模
        │       └─ 逐帧延时摄影 (timelapse.mp4) + 分层 .ora 导出
        │
        └──► 照片结构重建路径 (Scene IR: scene.json)
                ├─ 连续图元：亚像素 SDF 曲线 (curve)、渐变网格 (Scatter / Coons / Adaptive Delaunay)
                ├─ 各向异性 2D 高斯图元 (gaussian_splat) + 多尺度残差优化
                ├─ 高频质感原语：Hessian 脊线毛发追踪 (fiber_trace) + 皮肤微颗粒 (texture_field)
                └─ 统一语义标签 (tag_scene / query_scene / edit_region)：按五官/主体低 Token 返修
```

### 1. 真实物理笔刷与双向 `.ora` 接力
- **油画物理管线**：在莫奈《撑阳伞的女人》原画研究（`724×900`）中，系统对同一画布并行试画“薄罩染（Glaze）”与“厚涂高光（Impasto）”，再根据色彩、轮廓、局部对比度与方向场评分择优提交。最终 RGB 平均绝对误差（MAE）从 `15.747` 降至 `6.778`，边缘 F1 从 `11.45%` 提升至 `83.63%`。
- **水墨宣纸物理与赛璐珞防穿模**：新增 `engine/ink_brush.py` 与 `engine/xuan_physics.py` 模拟宣纸水墨扩散与飞白；在赛璐珞模式下，高光经过线稿时自动将线稿透明度衰减至 `18%`，眉发交叠区衰减至 `42%`。

### 2. Scene IR 结构化照片重建（M1–M2.5 演进）
为了突破纯笔刷在高频照片复刻上的极限，我们在 [engine/scene_ir.py](../../engine/scene_ir.py) 构建了可脱离原图无损重放（支持 `1x/2x/4x` 超分一致性渲染，`4x` 缩回 `1x` 一致性 MAE 仅 `0.1191`）的紧凑 `scene.json` 表示：
- **底层铺色 + 残差精修**：验证了 `AdaptiveMesh(512)` 铺底 + `Gaussian2D(4488)` 残差在 `5000` 图元预算下全面超越纯网格或纯高斯。
- **全局联合颜色求解 + 低贡献图元回收重投**：基于可见权重公式 $W_i(p)=\alpha_i(p)\prod_{j>i}(1-\alpha_j(p))$ 实现 `refine_gaussian_splats`，配合三角形重心权重联合求解网格顶点色，消除白色背景灰三角伪影。
- **实测效果**（`536×674` 真实人像照片，`5000` 预算）：
  - `MAE`：`6.524` → **`3.428`**（误差下降 `47.5%`）
  - `SSIM`：`0.8331` → **`0.8907`**
  - 体积 `253.6 KB`，纯 NumPy/OpenCV 耗时 `40.91s`。
- **等成本 Geometry + DCT 混合基准（M3.5）**：在 `64 KB`（gzip）档达到 `SSIM 0.8768 / MAE 3.953`；在 `167 KB` 档达到 `SSIM 0.9358 / MAE 2.336`。

### 3. 语义标签与低 Token 返修闭环（M2.6）
打通了传统物理画笔与 Scene IR 图元的统一语义标签：AI 返修时无需吞吐整本 `scene.json`，只需调用 `query_scene`（`<400 token` 区域摘要）定位如 `eyes`、`hair`、`coat`，再通过 `edit_region` 批量调色、删改并自动重放受影响的 `libmypaint` 图层。

---

## 三、多模型实测：端侧 9B 多模态 vs 云端大模型（M3.8.1b）

我们搭建了包含 `92` 组记录的自动化评测流水线（见 [benchmarks/leaderboard.json](../../benchmarks/leaderboard.json) 与 `studio_web/` 可视化榜单），在两张真实照片（户外人像 `OutdoorPortrait` 与复杂城市街景 `CityStreet`）上，严格对齐了 `[0, 1]` 坐标协议与 gzip 等字节预算（`~169 KB`），对比了 **V0（纯误差网格文本）**、**V1（纯视觉看图）** 和 **V2（视觉 + 网格）** 三种信息输入模式：

| 场景 | 模型 | 输入模式 | MAE (越低越好) | SSIM | 相对纯算法基线 A2 增益 |
|---|---|---|:---:|:---:|:---:|
| **OutdoorPortrait** | 本地 **Qwythos-9B-v2** (9B 多模态) | **V2 (视觉+网格)** | **1.6789** | **0.9706** | **`+0.0731`** |
| OutdoorPortrait | 本地 Qwythos-9B-v2 (9B) | V0 (纯文本) | 1.7379 | 0.9700 | `+0.0141` |
| OutdoorPortrait | 本地 Qwen3-4B (4B) | V0 (纯文本) | 1.7610 | 0.9692 | `-0.0090` |
| OutdoorPortrait | 云端 MiniMax M3.1-Flash | V1 (纯视觉) | 1.7663 | 0.9704 | `-0.0143` |
| **CityStreet** | 云端 **MiniMax M3.1-Flash** | **V2 (视觉+网格)** | **9.6334** | 0.7671 | **`+0.2981`** |
| CityStreet | 云端 MiniMax M3.1-Flash | V1 (纯视觉) | 9.6534 | 0.7641 | `+0.2781` |
| CityStreet | 本地 Qwythos-9B-v2 (9B) | V0 (纯文本) | 10.0153 | **0.7717** | `-0.0838` |
| CityStreet | 本地 Qwen3-4B (4B) | V0 (纯文本) | 10.1956 | 0.7600 | `-0.2641` |

### 关键发现
1. **端侧 9B 多模态在结构规整场景极具竞争力**：在 `OutdoorPortrait` 上，本地 9B 多模态模型结合视觉与误差网格（`V2`）拿下了 `1.6789` 的最佳 MAE，反超了更大参数的云端模型。
2. **高复杂度场景需要更强的全局视觉预算分配**：在高频细节密集的 `CityStreet` 上，仅靠纯文本坐标（`V0`）的小模型难以超越纯数学优化基线 `A2`；而具备强视觉理解能力的模型在引入图像反馈（`V1/V2`）后，能有效识别建筑/街景的高频 ROI 区域，将 MAE 进一步压低 `0.28–0.30`。

---

## 四、部分公开范围、开源协议与社区邀约

为了鼓励更多图形学研究者与 AI 开发者共同迭代，我将核心引擎、Web Studio、评测榜单与脱敏后的研发迭代日志（[docs/process/](../../docs/process/PHOTO_RECONSTRUCTION_ITERATION_LOG.md)）整理为全新公开仓库：

- **仓库**：[https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)
- **协议**：**Apache License 2.0**（强制保留 [NOTICE](../../NOTICE) 署名）
- **欢迎参与的方向**：
  1. **新架构生图模型训练与数据管线**：`Scene IR` 天然提供了“结构化向量 + 物理笔刷轨迹”的双重监督信号，欢迎直接用于训练新一代可编辑/序列化生图模型。
  2. **多模型打榜与 PR 贡献**：欢迎接入你自己的端侧或云端多模态模型跑一轮 `leaderboard.json`，也欢迎贡献新的笔刷物理、跨平台 C Bridge（Windows/Linux）或渲染优化。
  3. **商业合作与致谢**：若项目对你的商业产品或研究有所助益，欢迎按 [COMMERCIAL_AND_ATTRIBUTION.md](../../COMMERCIAL_AND_ATTRIBUTION.md) 署名引用或联系作者交流合作。

---

## 附：魔塔社区 / 国内图形学论坛（知乎 / GAMES）精华导流短帖

> **标题建议**：【开源】Hydrogen Brush：给 AI 一支物理画笔 + Scene IR，支持 Krita/MyPaint 接力与多模型绘画评测（Apache-2.0）
>
> 现在的 AI 生图大多是一次性吐出一张扁平位图，画师没法改图层，模型也很难逐笔返修。我把个人一直在打磨的 **Hydrogen Brush** 开源了出来（Apache-2.0）：
> - **物理笔刷 + 分层接力**：底层封装 `libmypaint` 与宣纸水墨物理，AI 逐笔作画并导出分层 `.ora`，画师可以直接用 Krita/MyPaint 打开改完再交回给 AI 继续画。
> - **Scene IR 结构重建**：结合渐变网格、各向异性 2D 高斯图元与 Hessian 毛发追踪，`536×674` 真实人像在 5000 预算下 `MAE` 从 `6.524` 降到 `3.428`（`SSIM 0.8907`），支持 `1x/2x/4x` 无损重放与低 Token 局部返修。
> - **端侧 9B vs 云端大模型实测**：公开了 M3.8.1 评测数据与 Web 榜单，在人像场景本地 9B 多模态（`V2` 视觉+网格）跑出了 `MAE 1.6789`；在复杂街景上视觉反馈让大模型相对纯算法基线额外降低 `0.30` MAE。
>
> 欢迎大家来提 PR、给自己的模型打榜，或者直接拿这套“物理笔刷 + Scene IR”管线去探索新一代可编辑生图模型训练！  
> GitHub：https://github.com/COVID-19godie/hydrogen-brush-public
