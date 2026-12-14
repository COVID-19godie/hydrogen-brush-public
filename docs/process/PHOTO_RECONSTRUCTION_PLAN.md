# Photo Reconstruction（照片重建与 AI 原生视觉创作引擎）开发计划

> 本文档为跨对话接力计划，记录已对齐的架构决策、接口规范、里程碑拆解与实时进度。新对话只需先阅读本文件即可无缝续接开发。

---

## 一、核心定位与设计原则

1. **原地演进，不重复造轮子**
   - 直接在 Hydrogen Brush 现有 `engine/` 与 `brush_cli.py` 上扩展并列原语，复用现有图层栈、选区、`inspect`、`extract-face`、`photo-lighting`、`.ora` 导出与会话管理。
2. **双轨可覆盖（减负但不限死大模型）**
   - **底层全开放**：大模型随时可以直接传入任意控制点、贝塞尔曲线、材质参数，不受本地规则限制。
   - **上层可选辅助**：提供本地拟合与智能路由工具（`fit_gradient_mesh` 等），帮助大模型自动拟合区域参数、减少 token 与决策开销；大模型可直接采用、微调或完全覆盖。
3. **显式软预算（Soft Budget）防退化**
   - 自动拟合工具接受目标复杂度预算（如 `max_points`、`max_curves` 或 `coarse/medium/fine` 档位），返回参数与残差评估（MAE/SSIM/边缘误差）；大模型可在五官等关键区域按需手动追加细节，不被硬性锁死。
4. **混合场景图（Scene IR + 实时光栅化）**
   - 会话内维护一份紧凑、可直接给大模型读写编辑的 `scene.json`（无多余缩进，不产生过程垃圾文件）。
   - 新原语写入 `scene.json` 的同时实时光栅化到 `MyPaintCanvas` 图层，支持即时 `inspect` 审稿与传统画笔叠加。
   - **一图多用**：同一份 `scene.json` 在 `photo` 模式下精确光栅化；在 `oil` / `watercolor` / `sketch` 模式下，将网格/曲线转化为色域与流场引导，驱动现有物理画笔重绘（同样可直接用于辅助油画人物的铺底光影与五官起稿）。

---

## 二、`scene.json` 紧凑格式约定

- 存放路径：`sessions/<ai>/<session_id>/scene.json`
- 序列化要求：`json.dumps(..., separators=(",", ":"), ensure_ascii=False)`，尽量减少无意义缩进与过程临时文件。
- 顶层结构：
  ```json
  {"v":1,"w":536,"h":674,"mode":"photo","nodes":[...]}
  ```
- 节点类型（按渲染顺序）：
  - `gradient_mesh`：`{"id":"gm_forehead","type":"gradient_mesh","layer":"skin","mesh_mode":"scatter|coons","pts":[[x,y,"#HEX"],...],"feather":0.02,"opacity":1.0}`
  - `curve`：`{"id":"cv_glasses_l","type":"curve","layer":"glasses","path":[...],"w":0.65,"color":"#C8B6A2","opacity":0.72,"feather":0.35}`
  - `fiber_field`（M2）：程序化毛发/肌理参数。

---

## 三、里程碑拆解与进度

### Milestone 1（M1）：P0 可靠性修复 + 核心重建骨架（当前阶段）
- [x] **M1.1 P0 细笔触无效与计数失真修复**
  - 已定位根因：`calligraphy.myb` 的 `elliptical_dab_ratio=5.46` 与 `anti_aliasing=3.53` 在 `size_px <= 3.0` 时短轴低于 `libmypaint` dab 渲染阈值，导致画布零变化但 `drawn` 仍递增。
  - 已在 [engine/mypaint_bridge.py](../../engine/mypaint_bridge.py)、[engine/canvas_brushes.py](../../engine/canvas_brushes.py) 与 [engine/daemon_paint.py](../../engine/daemon_paint.py) 修复：小尺寸时自适应收敛椭圆比与抗锯齿，记录真实 `changed_pixels` 并在 `0` 变化时发出告警；已通过 [tests/test_small_strokes.py](../../tests/test_small_strokes.py)（5 passed）。
- [x] **M1.2 `scene.json` 场景图与重渲染管线**
  - 已新增 [engine/scene_ir.py](../../engine/scene_ir.py)：管理紧凑 `scene.json` 读写、节点增删改查、整图/指定分辨率重渲染（支持 `scale=1.0 / 2.0 / 4.0`）。
  - 已接入 [engine/mypaint_canvas.py](../../engine/mypaint_canvas.py)、[engine/daemon_paint.py](../../engine/daemon_paint.py) 与 `brush_cli.py`。
- [x] **M1.3 亚像素精确曲线 `curve` 原语**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py) 实现解析距离场（SDF）亚像素曲线渲染器，支持 `< 1.0 px` 宽度、可变粗细、沿路径渐变色/透明度、抗锯齿与边缘柔化，并暴露 `curve` CLI/Daemon 接口。
- [x] **M1.4 `gradient_mesh` 渐变网格原语（双模式 + 可选拟合）**
  - 已实现 **Scatter 模式（TPS 平滑插值 + 多边形/选区遮罩 + 羽化）** 与 **Coons Patch 模式（网格双三次插值）**，以及受 `max_points` 软预算约束的 `fit_gradient_mesh` 自动拟合接口；已通过 [tests/test_scene_ir.py](../../tests/test_scene_ir.py)（4 passed）。
- [x] **M1.5 基准对照验证（`portrait1214`）**
  - 使用 `sessions/codex/portrait1214/final/final.png`（536×674）完成端到端基准验证：24 点额头网格拟合耗时 74.4ms（覆盖 33,906 px），0.65px 亚像素曲线稳定出墨，`scene.json` 仅 1,063 bytes，4x（2144×2696）重渲染耗时 421.3ms。
- [x] **M1.6 防退化升级与三项工程修复（响应 GPT M1 实测反馈）**
  - **规则网格防退化**：限制纯颜色规则 `coons` 矩阵上限为 256 点（16×16），超出报错提示改用 `adaptive` 或变形 Coons。
  - **自由形变 Coons Patch**：二维 `[x, y, "#HEX"]` 控制点矩阵支持弯曲曲面几何+颜色双三次插值。
  - **特征感知自适应三角网格 `adaptive`**：`fit_gradient_mesh(..., mode="adaptive")` 结合 Sobel 梯度与残差贪心分配疏密点，Delaunay 三角剖分 + 重心坐标插值渲染。
  - **三项工程修复**：`stroke` 默认返回 `changed_pixels`；`draw_gradient_mesh` 精确返回 `rows`/`cols`/`control_points`；分离几何包围盒与羽化 padding，4x 合成缩回 1x 一致性 MAE 降至 `0.1191`。已通过 [tests/test_scene_ir.py](../../tests/test_scene_ir.py)（11 passed）。

### Milestone 2（M2）：极致临摹（Goal A）— 2D 高斯椭圆 + 多尺度残差自动优化 + 五组技术竞赛
- [x] **M2.1 `gaussian_splat` 2D 高斯椭圆原语与紧凑节点**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py) 实现顺序 Alpha 混合的各向异性 2D 高斯椭圆渲染器（`render_gaussian_splats_rgba`），支持单节点与紧凑批量节点（`splats: [[cx,cy,rx,ry,rot,"#HEX",opacity], ...]`），4x vs 1x 缩放一致性通过 [tests/test_scene_ir.py](../../tests/test_scene_ir.py)（13 passed）。
- [x] **M2.2 多尺度残差自动优化器（`fit_gaussian_splats`）**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py) 实现纯 NumPy/OpenCV 混合贪心残差 + 闭式 L2 最优色 + 局部坐标/半径/角度/透明度精修（`fit_gaussian_splats`），并已接入 `MyPaintCanvas`、`daemon_paint.py` 与 `brush_cli.py`（`gaussian_splat` / `fit_gaussian_splats`）。
- [x] **M2.3 五组技术竞赛基准测试（500 / 1,000 / 3,000 / 5,000 图元预算）**
  - 已在 `sessions/antigravity/benchmark_1214/RESULTS.md` 完成 536×674 人像（`sessions/codex/m1photo14/rerender_1x.png`）实测：
    - `A_AdaptiveMesh` 在全局铺底上效率极高（500 点即达 `MAE=8.656`, `SSIM=0.8209`, `13.1 KB`）。
    - `C_Gaussian2D` 在 5000 预算下 `Glasses MAE=14.818` 与 `Edge MAE=14.41` 反超 `A_AdaptiveMesh`（`15.392` / `15.29`），但从白纸起手会把大量预算消耗在铺黑衣/背景上。
    - `E_Hybrid`（Scatter 铺底 + 高斯残差）将高斯 MAE 从 `49.09` 骤降至 `19.56`（500 预算）及 `9.77`（5000 预算）。
    - **选型结论**：后续最优混合管线锁定为 **Adaptive Mesh 铺底（~400-500 点） + 2D 高斯残差精修 + 误差验收筛选的 Vector Curve**。
- [x] **M2.5 全局联合颜色求解与低贡献图元回收（G 组 + H 组）**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py) 实现 `optimize_adaptive_mesh_colors`（基于 Delaunay 重心权重 $\phi_v(p)$ 与高斯透射率 $T(p)$ 的网格顶点 L2 联合求解）与 `refine_gaussian_splats`（基于 $W_i(p)=\alpha_i(p)\prod_{j>i}(1-\alpha_j(p))$ 的可见权重颜色坐标下降 + 低贡献图元淘汰）。
  - 已接入 `MyPaintCanvas`、`daemon_paint.py` 与 `brush_cli.py`（`refine_gaussian_splats`），并通过 [tests/test_scene_ir.py](../../tests/test_scene_ir.py)（14 passed）。
  - **5000 预算 F / G / H 实测（536×674 原始相机照片，脱离原图重放）**：
    - `F: Baseline`：`MAE=6.524`, `Glasses=8.862`, `Beard=9.256`, `SSIM=0.8331`, `Edge=16.10`, `253.5 KB`, `41.36s`
    - `G: JointColor`：`MAE=3.668`, `Glasses=6.919`, `Beard=8.043`, `SSIM=0.8793`, `Edge=13.40`, `253.6 KB`, `34.36s`
    - `H: Prune+Realloc`：**`MAE=3.428`**, **`Glasses=6.521`**, **`Beard=7.748`**, **`SSIM=0.8907`**, **`Edge=12.99`**, **`253.6 KB`**, **`40.91s`**（全面超越 `MAE<=5.0`、`SSIM>=0.87`、`Time<=50s` 目标）。
- [x] **M2.4 程序化材质 `fiber_trace` / `texture_field` 高频原语（已实现并接入）**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py) 实现 Hessian 脊线毛发追踪 `fiber_trace`（含局部 L2 增益验收）与多尺度微颗粒 `texture_field`（`seed` 可复现），并接入 `MyPaintCanvas`、`daemon_paint.py` 与 `brush_cli.py`；[tests/test_scene_ir.py](../../tests/test_scene_ir.py) **15 passed**。
  - **5000 预算 Group I 实测**：`I: H+Fiber(400)+Tex` 耗时 `36.73s`（`273.9 KB`），`MAE=3.773`, `SSIM=0.8796`（`texture_field` 随机微颗粒属“增强模式 Enhancement”，会略微拉高像素 MAE，而纯粹保真“Fidelity 模式”建议保留 `H` 或 `H + fiber_trace`）。
  - 风格迁移渲染（Oil / Watercolor / Sketch）留待后续按需扩展。

- [x] **M2.6 统一语义标签、传统画笔 `brush_group` 回放与省 Token 编辑闭环**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py)、[engine/canvas_brushes.py](../../engine/canvas_brushes.py)、[engine/daemon_paint.py](../../engine/daemon_paint.py) 与 [brush_cli.py](../../brush_cli.py) 落地：
    - 传统画笔（`stroke`/`wash`/`hatch`/`strands`/`dabs`）支持 `tag`（自动从人脸/区域遮罩推断或手动指定），按 `(layer, tag)` 归组记入 `brush_group`。
    - 新增 `tag_scene`（按语义遮罩拆分组节点）、`query_scene`（默认返回 `<400 token` 区域摘要，支持 `--tag` 下钻）与 `edit_region`（按 `tag` 批量调明暗/色温/饱和度/透明度或删除，并自动重放受影响物理画笔图层）。
    - 已写入 [AGENTS.md](../../AGENTS.md) 规范，并通过 [tests/test_scene_ir.py](../../tests/test_scene_ir.py)（16 passed）。

### Milestone 3（M3）：多频段架构（`frequency_field` 稀疏 DCT + 信息成本统计 + J/K/L/M 对照）
- [x] **M3.1 `frequency_field` 稀疏 DCT 频率原语（重叠余弦窗 + 连续基函数 4x 重算）**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py) 实现 `render_frequency_field_rgba`（50% Hann 重叠窗 + 连续余弦基函数 + `linear_light` 编码）与 `fit_frequency_field`，并接入 `MyPaintCanvas`、`daemon_paint.py` 与 `brush_cli.py`；[tests/test_scene_ir.py](../../tests/test_scene_ir.py) **17 passed**。
- [x] **M3.2 全场景信息成本统计（`compute_cost_stats`）与 J / K / L / M 公平对照竞赛**
  - 536×674 原照片（脱离原图重放）实测：
    - `J (5k+580f)`：`MAE=3.404`, `SSIM=0.8906`, `325.5 KB` (`89.3 KB gz`), 重放 `0.35s`
    - `L (J+1024 DCT)`：`MAE=3.173`, `SSIM=0.8973`, `341.2 KB` (`94.3 KB gz`), 拟合 `+0.35s`
    - `M (J+4096 DCT)`：`MAE=2.966`, `SSIM=0.9075`, `387.7 KB` (`107.3 KB gz`), 拟合 `+0.38s`
    - **`K (12,000 纯几何图元：512 Adaptive + 10,888 Gaussian + 580 Fiber)`**：**`MAE=2.370`**, **`Glasses=4.174`**, **`Beard=5.466`**, **`SSIM=0.9354`**, **`Edge=9.53`**, `661.3 KB` (`167.3 KB gz`), 构建 `63.71s`, 重放 `0.52s`（全面超越 `MAE<=2.5`, `SSIM>=0.93`, `Glasses<=4.5` 目标）。
- [x] **M3.3 AI 指挥官接口（`optimize_region`）与跨题材多图基准验收**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py)、[engine/canvas_brushes.py](../../engine/canvas_brushes.py)、[engine/daemon_paint.py](../../engine/daemon_paint.py) 与 [brush_cli.py](../../brush_cli.py) 落地 `optimize_region(region, budget, mode, tag)`；[tests/test_scene_ir.py](../../tests/test_scene_ir.py) **18 passed**。
  - **5 类跨题材（512px 长边，统一 5,000 预算，`hybrid` 模式）实测**：
    - `01_Portrait`：`MAE=2.991`, `SSIM=0.9121`, `Edge=11.19`, `63.5 KB gz`
    - `03_Water_Fountain`：`MAE=10.901`, `SSIM=0.5899`, `Edge=40.95`, `62.7 KB gz`
    - `05_Harbor_Boats`：`MAE=14.617`, `SSIM=0.5436`, `Edge=57.40`, `65.2 KB gz`
    - `02_Bridge_Arch`：`MAE=18.869`, `SSIM=0.4327`, `Edge=78.21`, `62.9 KB gz`
    - `04_Forest_Scene`：`MAE=16.343`, `SSIM=0.3809`, `Edge=68.75`, `63.5 KB gz`
  - **暴露的关键短板**：非肖像题材（森林树叶、桥梁石块、水面波纹）全图密布重复肌理与硬边，单靠 5,000 独立图元严重吃紧，直接证明下一步必须补齐 **共享纹理字典（`texture_stamp`）/ 实例化（Instancing）** 与 **按图像复杂度自适应分配预算**。
- [x] **M3.4 共享纹理字典与实例化沉淀（`texture_stamp` / `save_texture_atom` / `fit_texture_dict`）**
  - 已在 [engine/scene_ir.py](../../engine/scene_ir.py)、[engine/canvas_brushes.py](../../engine/canvas_brushes.py)、[engine/daemon_paint.py](../../engine/daemon_paint.py) 与 [brush_cli.py](../../brush_cli.py) 落地：
    - 支持双源沉淀：从跨图高频残差自动聚类生成共享字典（`build_texture_dictionary` → `assets/texture_dict/default_dict.json`），以及大模型把画布自创笔触/局部纹理主动沉淀入库（`save_texture_atom`）。
    - 支持 `texture_stamp` 实例化复用（每实例仅 6 个参数 `[atom_id, cx, cy, scale, rot, strength]`）与 `fit_texture_dict` 自动匹配实例化；[tests/test_scene_ir.py](../../tests/test_scene_ir.py) **19 passed**。
    - **跨图交叉验证（P0 修复后重测）**：在 `{Bridge, Water, Forest}` 提取的 64 基元字典（`0.15s`），消除 `linear_light` 中性灰 `127.5→128` 量化偏移与 `rot90` 旋转中心不一致后，在**两张未见测试图**上全部取得正收益：
      - `05_Harbor_Boats`：`0.05s` 放置 800 实例，`MAE 14.626 → 14.234`，`SSIM 0.5430 → 0.5611`（`72.6 KB gz`）
      - `01_Portrait`（跨领域用风景字典）：`0.05s` 放置 800 实例，`MAE 3.031 → 2.963`，`SSIM 0.9123 → 0.9146`（`69.8 KB gz`）
- [ ] **M3.5 语义分层与独立重打光**：支持脱离原照片后独立修改光源方向、肤色、眼镜、胡须。

---

## 四、关联参考资料
- 原型实验报告与脚本：`sessions/codex/portrait1214/README.md`、`sessions/codex/portrait1214/study.py`
- 引擎主入口：`brush_cli.py`、`engine/canvas_brushes.py`、`engine/mypaint_canvas.py`
