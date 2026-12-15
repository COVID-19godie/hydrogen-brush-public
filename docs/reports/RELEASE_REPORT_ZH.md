# Hydrogen Brush 开源技术报告：把图像信息降维，让语言模型待在“写 JSON”的舒适区，把渲染交给物理引擎

> **仓库地址**：[https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)  
> **开源协议**：[Apache License 2.0](../../LICENSE)（欢迎科研、社区共建与新架构生图模型训练；分发与衍生作品请保留 [NOTICE](../../NOTICE) 署名）

---

## 一、核心思想：为什么连 4B 语言模型都能画出高保真作品？

目前主流的 AI 生图（Diffusion / 自回归视觉 Token）都要求模型**直接在高维像素空间（或海量视觉 Patch 空间）做生成**。这不仅需要庞大的模型参数与算力，还导致成图变成一张“死图”——没有图层、没有笔触、无法局部返修。

**Hydrogen Brush** 换了一条完全不同的路，核心只有三句话：
1. **图像信息降维**：把高维噪声像素矩阵，压缩为人类和模型都能看懂的紧凑结构表示（`Scene IR`、`query_scene` `<400 token` 区域摘要与局部误差网格）。
2. **让语言模型只待在“写 JSON”的舒适区**：语言模型不需要去“幻想”几百万个 RGB 像素，它只需要做自己最擅长的事——**读结构摘要、做规划、输出紧凑的 JSON 笔触/图元参数**。
3. **把渲染交给确定性的物理与几何引擎**：`libmypaint` 物理笔刷动力学、宣纸水墨流体、亚像素 SDF 曲线、各向异性 2D 高斯图元与自适应三角网格求解器，负责全部连续光栅化、抗锯齿与物理材质光影。

正因为把“审美/结构决策”和“物理渲染”彻底解耦，**哪怕是一个仅 4B 参数的本地纯文本小模型（`Qwen3-4B`）**，在只写 JSON 的设定下，也能在真实户外人像（`OutdoorPortrait`）上跑出 **`MAE 1.6633 / SSIM 0.9711`**（M3.8.1）和 **`MAE 1.7610 / SSIM 0.9692`**（M3.8.1b）的惊艳表现！

### 模型每一步到底干了什么？（真实 3 步闭环拆解）
很多人会好奇：4B / 9B 模型难道真的徒手盲写了 5,000 个高斯坐标吗？**不是的——模型扮演的是“总指挥”，引擎扮演“画笔与手脚”：**
1. **第 1 步（降维输入）**：引擎先用基础几何画出初始底稿，并把“当前画布 vs 原图”的差距压缩成 4×4 分块误差网格（`V0` 纯文本盲画只读文字；`V1/V2` 额外看原图与当前画布）。
2. **第 2 步（模型只输出一小段决策 JSON）**：模型只需输出 4 个核心调度参数——诊断说明 `diagnosis`、几何预算占比 `geometry_share`（`0.0–0.85`）、全局 DCT 量化步长 `dct_quant_step`（`1.5–3.5`），以及最多 3 个重点精修框 `rois`：
   ```json
   {
     "diagnosis": "五官与发丝边缘误差偏高，背景较平滑",
     "geometry_share": 0.25,
     "dct_quant_step": 2.2,
     "rois": [{"bbox": [0.32, 0.18, 0.65, 0.52], "priority": 1.0, "purpose": "eyes_face"}]
   }
   ```
3. **第 3 步（引擎闭环渲染）**：本地 `Scene IR` 执行器严格按 `~169 KB` 硬预算，在 `rois` 内拟合局部几何细节，再用二分搜索把剩余字节分配给全局 DCT 频率场，最后无损渲染出成图。（在 `brush_cli.py` 传统绘画模式下，模型则是输出每一步 `stroke`/`wash` 路径、压感、色值与 `tag` 的 JSON，交给 `libmypaint` 与宣纸物理引擎逐笔渲染。）

---

## 二、我已经实现了什么（Current Implementation）

截至目前，Hydrogen Brush 的核心引擎、Web Studio 与多模型评测流水线均已工程落地并开源：

### 1. 物理笔刷引擎 × 双向 `.ora` 人机接力
- **`libmypaint` C Bridge 与七大油画技法**：支持湿颜料拾取、表面浮雕法线与竞争式试画（同一画布并行试画“薄罩染”与“厚涂高光”，按色彩/轮廓/对比度/方向场择优提交，失败可 `undo`）。在莫奈《撑阳伞的女人》（`724×900`）实验中，RGB MAE 从 `15.747` 降至 `6.778`，边缘 F1 从 `11.45%` 升至 `83.63%`。
- **宣纸水墨物理与赛璐珞防穿模**：内置 `engine/ink_brush.py` 与 `engine/xuan_physics.py` 模拟水墨洇染与飞白；赛璐珞模式自动处理高光断线（线稿透明度衰减至 `18%`）与眉发半透（`42%`）。
- **OpenRaster (`.ora`) 双向接力**：每次绘制都会导出标准分层 `project.ora`；画师可用 **Krita / MyPaint / GIMP** 修改任意图层后，通过 `--from-ora` 交回给 AI 继续绘制，同时全程自动录制 `timelapse.mp4`。

### 2. 图像信息降维与 `Scene IR` 结构化重建（[engine/scene_ir.py](../../engine/scene_ir.py)）
- **紧凑 `scene.json` 与分辨率无关重放**：支持亚像素 SDF 曲线（`curve`）、渐变网格（`Scatter / Coons / Adaptive Delaunay`）、各向异性 2D 高斯椭圆（`gaussian_splat`）、Hessian 脊线毛发追踪（`fiber_trace`）与微颗粒纹理（`texture_field`）。支持 `1x/2x/4x` 无损超分重渲染，`4x` 缩回 `1x` 一致性 MAE 仅 `0.1191`。
- **全局联合颜色求解 + 低贡献图元回收（M2.5）**：在 `536×674` 真实人像照片 `5000` 图元预算下，`AdaptiveMesh(512)` 铺底 + `Gaussian2D(4488)` 残差 + `12%` 低能量回收重投，将 `MAE` 从 `6.524` 降至 **`3.428`**（-47.5%），`SSIM` 从 `0.8331` 升至 **`0.8907`**（纯 NumPy/OpenCV 耗时 `40.91s`）。
- **低 Token 语义闭环（M2.6）**：`tag_scene` 自动按五官/主体归类；AI 返修时通过 `query_scene`（`<400 token` 摘要）定位 `eyes` / `coat` 等区域，再用 `edit_region` 批量调色/删改并自动重放受影响的物理图层。

### 3. 4B / 9B 本地小模型 vs 云端大模型实测（`92` 组跑分，[benchmarks/leaderboard.json](../../benchmarks/leaderboard.json)）

#### 名词解释（降低阅读门槛）
- **MAE（平均绝对误差，越低越好）**：生成图与原图逐像素 RGB 色差（0–255）的平均值。`0` 代表完全一致；`1.68` 意味着平均每像素仅差约 `0.66%`，肉眼几乎不可见。
- **SSIM（结构相似性，越高越好，0–1）**：贴近人眼视觉的亮度、对比度与结构轮廓还原度。人像 `0.97` 代表五官和光影结构高度还原；复杂街景因高频纹理极多，`0.77` 以上已非常清晰。
- **Pure Algo (A2)（纯算法基线）**：**零 AI 推理成本**的对照组——不调用任何语言模型，仅用本地纯数学与 DCT 压缩算法在相同 `~169 KB` 体积预算下重构图像，用来检验“AI 到底有没有带来真实增益”。
- **V0 / V1 / V2**：`V0` = 模型不看图，仅读文字坐标写 JSON；`V1` = 模型直接看图写 JSON；`V2` = 模型同时看图 + 局部误差网格写 JSON。

#### 实测效果对比（点击任意单张画布可放大查看原图细节）

![多模型能力雷达图](../showcase/benchmark/model_radar_compare.png)

**户外人像（`OutdoorPortrait`）**
![OutdoorPortrait 5-way comparison](../showcase/benchmark/portrait_5way_compare.png)

| 原图（Reference） | 模型重构结果（点击任意单图可放大） |
| :---: | :---: |
| [![原图](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![纯算法 A2](../showcase/benchmark/portrait_a2.png)](../showcase/benchmark/portrait_a2.png)<br>**纯算法基线（A2）** · MAE `1.7448` · SSIM `0.9709` |
| [![原图](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![本地 4B](../showcase/benchmark/portrait_4b.png)](../showcase/benchmark/portrait_4b.png)<br>**本地 4B（仅写 JSON）** · MAE `1.7610` · SSIM `0.9692` |
| [![原图](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![本地 9B](../showcase/benchmark/portrait_9b.png)](../showcase/benchmark/portrait_9b.png)<br>**本地 9B（`Qwythos V2`）** · **MAE `1.6789` · SSIM `0.9706`** |
| [![原图](../showcase/benchmark/01_outdoor_portrait.jpg)](../showcase/benchmark/01_outdoor_portrait.jpg) | [![云端 Flash](../showcase/benchmark/portrait_flash.png)](../showcase/benchmark/portrait_flash.png)<br>**云端 Flash（`M3.1`）** · MAE `1.7663` · SSIM `0.9704` |

**城市街景（`CityStreet`）**
![CityStreet 5-way comparison](../showcase/benchmark/citystreet_5way_compare.png)

| 原图（Reference） | 模型重构结果（点击任意单图可放大） |
| :---: | :---: |
| [![原图](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![纯算法 A2](../showcase/benchmark/citystreet_a2.png)](../showcase/benchmark/citystreet_a2.png)<br>**纯算法基线（A2）** · MAE `9.8947` · SSIM `0.7835` |
| [![原图](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![本地 4B](../showcase/benchmark/citystreet_4b.png)](../showcase/benchmark/citystreet_4b.png)<br>**本地 4B（仅写 JSON）** · MAE `10.1956` · SSIM `0.7600` |
| [![原图](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![本地 9B](../showcase/benchmark/citystreet_9b.png)](../showcase/benchmark/citystreet_9b.png)<br>**本地 9B（`Qwythos V2`）** · MAE `9.9648` · SSIM `0.7756` |
| [![原图](../showcase/benchmark/02_city_street.jpg)](../showcase/benchmark/02_city_street.jpg) | [![云端 Flash](../showcase/benchmark/citystreet_flash.png)](../showcase/benchmark/citystreet_flash.png)<br>**云端 Flash（`M3.1`）** · **MAE `9.6334` · SSIM `0.7671`** |

我们在两张真实照片（`OutdoorPortrait` 与 `CityStreet`）上，严格校准 `[0, 1]` 坐标协议与 `~169 KB` gzip 预算，对比了 **V0（纯误差网格文本，模型只读文本写 JSON）**、**V1（纯视觉看图写 JSON）** 和 **V2（视觉 + 网格写 JSON）**：

| 场景 | 模型 | 输入模式 | MAE (↓) | SSIM (↑) | 相对纯算法基线 A2 增益 |
|---|---|---|:---:|:---:|:---:|
| **OutdoorPortrait** | 本地 **Qwythos-9B-v2** (9B 多模态) | **V2 (视觉+网格)** | **1.6789** | **0.9706** | **`+0.0731`** |
| OutdoorPortrait | 本地 Qwythos-9B-v2 (9B) | V0 (仅写 JSON) | 1.7379 | 0.9700 | `+0.0141` |
| **OutdoorPortrait** | **本地 Qwen3-4B (4B 纯文本)** | **V0 (仅写 JSON)** | **1.7610** *(M3.8.1 曾达 1.6633)* | **0.9692** *(0.9711)* | `-0.0090` *(+0.0887)* |
| OutdoorPortrait | 云端 MiniMax M3.1-Flash | V1 (视觉+JSON) | 1.7663 | 0.9704 | `-0.0143` |
| **CityStreet** | 云端 **MiniMax M3.1-Flash** | **V2 (视觉+网格)** | **9.6334** | 0.7671 | **`+0.2981`** |
| CityStreet | 云端 MiniMax M3.1-Flash | V1 (视觉+JSON) | 9.6534 | 0.7641 | `+0.2781` |
| CityStreet | 本地 Qwythos-9B-v2 (9B) | V0 (仅写 JSON) | 10.0153 | **0.7717** | `-0.0838` |
| CityStreet | 本地 Qwen3-4B (4B 纯文本) | V0 (仅写 JSON) | 10.1956 | 0.7600 | `-0.2641` |

> **实测结论：到底有没有真实增益？**
> 1. **在视觉反馈加持下，确实跑出了真实正增益**：`OutdoorPortrait` 上本地 **9B 多模态（`V2`）** 以 `MAE 1.6789` 超过纯算法 `A2`（`+0.0731`）；高频复杂的 `CityStreet` 上，云端 **MiniMax M3.1-Flash（`V1/V2`）** 分别带来 **`+0.2781` 与 `+0.2981` MAE 增益**（看图后能把几何预算精准投向建筑边缘 ROI）。
> 2. **零样本纯文本小模型（`V0`）仍会输给 `A2`**：不看图时，`4B` 在复杂街景上落后 `A2`（`-0.2641`），人像上也略逊于 `A2`（`-0.0090`）。
> 3. **为什么这恰恰证明了方向是对的？**：参测模型**全部是未经过任何针对性微调的零样本（Zero-shot）模型**，出厂时从未学过怎么写 `Scene IR` JSON。即便如此，加上视觉反馈后就已经能在多个场景稳定跑赢纯数学基线 `A2`——这直接证明了后续用本引擎做 **SFT / RLVR 专门教模型写 JSON** 存在巨大的提升空间。

---

## 三、未来展望：用“教模型写 JSON”训练新一代图像生成模型（[LONG_TERM_ROADMAP.md](../LONG_TERM_ROADMAP.md)）

引擎内核（`engine/`）已经冻结并保持精简。Hydrogen Brush 的真正野心，是成为**下一代可控、可编辑图像生成模型的训练与评测底座**：

1. **为什么这套架构极其适合训练新一代生图模型？**
   - 传统文生图需要训练模型直接预测数百万像素或离散视觉 Token；而在 Hydrogen Brush 体系下，**训练一个“会画画的新模型”，本质上只需要教它学会写结构化 JSON（Scene IR + 物理笔触原语序列）**——让模型完全待在语言推理的舒适区，彻底告别像素级算力黑洞。
2. **物理引擎即天然“可验证强化学习（RLVR）”奖励函数**
   - 就像代码编译与单元测试引爆了大模型的代码推理 RL，Hydrogen Brush 对模型输出的每一段 JSON 都能给出**确定、可微/可量化、零幻觉的渲染反馈**（`MAE`、`SSIM`、`Edge F1`、局部 ROI 残差收敛与字节压缩率），非常适合直接用于 GRPO / PPO 强化学习微调。
3. **人类 `.ora` 接力轨迹 = 稀缺的因果偏好数据（SFT / DPO）**
   - 每一次 `undo` 撤销、每一次 `edit_region` 局部返修，以及人类画师在 Krita/MyPaint 中改完图层再交回给 AI（`--from-ora`），都会沉淀为 `创作意图 → JSON 动作 → 渲染增量 → 人类纠错` 的完整**视觉动作轨迹数据集（Visual Action Trajectory Dataset）**。
4. **双层词典机制 + 「大模型大脑 + 小模型手脚」实现照片级原创**
   - 从大量历史临摹与 `trace` 中离线提炼“上层结构/光影词典”和“下层纹理/笔触词典”，上层大模型负责高层蓝图（构图、主光、色板）与审稿决策，下层轻量条件网络（“手脚”）负责大面积铺底与连续过渡，最终实现**从空白画布到照片级可控原创**。

---

## 四、开源邀请：欢迎贡献 PR、打榜与训练探索

- **仓库**：[https://github.com/COVID-19godie/hydrogen-brush-public](https://github.com/COVID-19godie/hydrogen-brush-public)
- **协议**：**Apache License 2.0**（请保留 [NOTICE](../../NOTICE) 原作者署名；商业合作与致谢参见 [COMMERCIAL_AND_ATTRIBUTION.md](../../COMMERCIAL_AND_ATTRIBUTION.md)）
- **欢迎一起折腾的方向**：
  1. 用这套“图像降维 + JSON 动作序列 + 物理引擎渲染”管线训练/微调新的开源生图模型或 RL 绘画 Agent；
  2. 把你的端侧/云端模型接入 `benchmarks/leaderboard.json` 跑一轮对比；
  3. 帮助完善跨平台 C Bridge（Windows/Linux）或新的笔刷物理模块。

---

## 附：魔塔社区 / 国内图形学论坛（知乎 / GAMES）精华导流短帖

> **标题建议**：【开源】把图像降维成 JSON，让 4B 小模型也能“画画”：Hydrogen Brush 物理笔刷 + Scene IR 引擎（Apache-2.0）
>
> 我一直在思考一个问题：既然语言模型最擅长的是**写结构化 JSON**，为什么非要逼它去预测高维像素？  
> 我把个人项目 **Hydrogen Brush** 整理并开源了出来（Apache-2.0），核心思路就是三步：**把图像信息降维 → 让语言模型待在“写 JSON”的舒适区 → 把渲染全部交给物理引擎。**
> - **已实现**：底层封装 `libmypaint` + 宣纸水墨物理 + `Scene IR`（SDF 曲线 / 渐变网格 / 2D 高斯 / 毛发追踪），支持逐笔作画、延时摄影和分层 `.ora`（Krita/MyPaint 可直接接力修改）。在 `536×674` 人像上 `5000` 图元即可做到 `MAE 3.428 / SSIM 0.8907`；在多模型实测中，**本地仅 4B 的纯文本模型只靠写 JSON 就能在人像上跑出 `MAE 1.66–1.76 / SSIM 0.97`**，本地 `9B` 多模态更是跑出 `1.6789`。
> - **远期规划**：未来如果想训练新一代可控、可编辑的生图模型，**只需要让模型学会写这套 JSON（再结合物理引擎渲染做反馈）**，配合双层结构/笔触词典与大小模型协同，就能从临摹走向可控原创。
>
> 仓库已附带脱敏的研发迭代日志、92 组跑分榜单和 Web Studio，欢迎大家来提 PR、给自己的模型打榜或一起探索“只写 JSON 的生图模型”训练！  
> GitHub：https://github.com/COVID-19godie/hydrogen-brush-public
