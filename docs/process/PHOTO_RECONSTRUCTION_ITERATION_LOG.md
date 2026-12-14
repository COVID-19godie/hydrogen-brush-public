# Hydrogen Brush 照片重建与统一语义编辑迭代纪要

> 本文档汇总 M1–M2 阶段的核心技术迭代、关键踩坑与量化里程碑，方便后续项目总结与跨对话接力。

---

## 一、核心技术演进主线

1. **M1：P0 可靠性修复 + SceneIR 骨架**
   - **修复细笔触失效**：定位并修复 `calligraphy.myb` 在 `size_px <= 3.0` 时短轴低于 `libmypaint` 阈值导致的零像素变化，接入真实 `changed_pixels` 统计与零变化告警（[engine/mypaint_bridge.py](../../engine/mypaint_bridge.py)、[engine/canvas_brushes.py](../../engine/canvas_brushes.py)）。
   - **紧凑 `scene.json` 与脱离原图重放**：新增 `SceneIR`（`curve` 亚像素 SDF 曲线、`gradient_mesh` 支持 `scatter` / 变形 `coons` / `adaptive` Delaunay 三角网格），支持 `1x/2x/4x` 无损重渲染，4x 缩回 1x 一致性 MAE 降至 `0.1191`。
   - **防退化限制**：规则色阵 `coons` 限制上限 `256` 点，避免演变成低分辨率像素采样。

2. **M2.1–M2.3：Goal A「极致临摹」— 2D 高斯椭圆 + 五组技术竞赛**
   - 新增各向异性 **2D 高斯椭圆原语（`gaussian_splat`）** 与 **多尺度残差自动优化器（`fit_gaussian_splats`）**：纯 NumPy/OpenCV 实现，包含由粗到细尺度调度、Sobel 边缘权重、结构张量方向初估、闭式 L2 最优色求解及局部坐标/半径/角度/透明度精修。
   - **关键踩坑与修复**：
     - 修复粗阶段无正增益时白白消耗预算的 Bug，新增**剩余预算顺延（Budget Rollover）**与残差模式专用尺度调度；
     - 统一像素中心 `+0.5` 对齐，消除 `4x` 重渲染偏移；
     - 改用真实原始照片（`536×674`）替代 M1 多边形剪影图进行跑分；
     - 验证了 **AdaptiveMesh(512) 铺底 + Gaussian2D(4488) 残差**（F 组）在 5000 预算下全面超越纯网格（A）和纯高斯（C）。

3. **M2.5：全局联合颜色求解 + 低贡献图元回收重投（G 组 / H 组）**
   - 采纳可见权重公式 $W_i(p)=\alpha_i(p)\prod_{j>i}(1-\alpha_j(p))$ 实现 `refine_gaussian_splats`（零新增参数与图元）。
   - 新增 `optimize_adaptive_mesh_colors`，按三角重心权重 $\phi_v(p)$ 与高斯透射率 $T(p)$ 联合求解底层网格顶点色，消除白色背景灰三角伪影。
   - **H 组（淘汰可见能量最低 12% 高斯并重投细尺度残差）**在 536×674 原始照片 5000 预算下达成：
     - `MAE`：`6.524` → **`3.428`**（-47.5%）
     - `Glasses MAE`：`8.862` → **`6.521`**
     - `Beard MAE`：`9.256` → **`7.748`**
     - `SSIM`：`0.8331` → **`0.8907`**
     - 体积 `253.6 KB`、耗时 `40.91s`。

4. **M2.4：高频质感原语（`fiber_trace` + `texture_field`）**
   - 新增 **Hessian 脊线毛发追踪（`fiber_trace`）**（含局部 L2 增益验收）与 **多尺度皮肤微颗粒（`texture_field`）**，明确区分「保真模式（Fidelity）」与「增强模式（Enhancement）」。

5. **M2.6：统一语义标签 + 传统画笔 `brush_group` 回放 + 省 Token 闭环**
   - 打通**传统物理画笔**（`stroke`/`wash`/`hatch`/`strands`/`dabs`）与 **SceneIR 照片重建图元**的语义标签体系：未传 `tag` 时自动按人脸/区域遮罩归类。
   - 新增 `tag_scene`（按语义遮罩拆分组节点）、`query_scene`（默认返回 `<400 token` 区域摘要，支持 `--tag` 下钻）与 `edit_region`（按 `tag` 批量调色/删改，并自动重放受影响 `libmypaint` 图层）。
   - 已在 [AGENTS.md](../../AGENTS.md) 规范化优先使用 `query_scene` + `edit_region`。

---

## 二、核心文件清单
- 核心引擎：[engine/scene_ir.py](../../engine/scene_ir.py)、[engine/canvas_brushes.py](../../engine/canvas_brushes.py)、[engine/mypaint_bridge.py](../../engine/mypaint_bridge.py)
- 服务端与 CLI：[engine/daemon_schemas.py](../../engine/daemon_schemas.py)、[engine/daemon_paint.py](../../engine/daemon_paint.py)、[engine/cli_parser.py](../../engine/cli_parser.py)、[engine/cli_dispatch.py](../../engine/cli_dispatch.py)
- 单元测试：[tests/test_small_strokes.py](../../tests/test_small_strokes.py)、[tests/test_scene_ir.py](../../tests/test_scene_ir.py)（16 passed）
- 跑分与效果图目录：`sessions/antigravity/benchmark_1214/`

## [M3.5] M3.5 等成本 K/N/O/P 竞赛完成（64 KB & 167 KB gz）（2026-12-14 19:34）
<!-- auto-log-id: m35_equal_cost_64_167 -->
- **关键指标**：167KB最优 M3.5 N 几何+DCT (167KB) SSIM 0.9358 / MAE 2.336；64KB最优 M3.5 N 几何+DCT (64KB) SSIM 0.8768
- **变更与发现**：- 64 KB 档最优：`M3.5 N 几何+DCT (64KB)`（SSIM 0.8768 / MAE 3.953 / 62.6 KB gz）
  - 167 KB 档最优：`M3.5 N 几何+DCT (167KB)`（SSIM 0.9358 / MAE 2.336 / 163.3 KB gz）
- **下一步**：准备户外人像与城市街景两张真实照片，启动 A0/A1 与跨模型 Level 1–3 验收。

## [M3.6] M3.6–M3.8 真实照片 A0 / L3-init / A1 基线完成（2026-12-14 19:55）
<!-- auto-log-id: m36_a0_a1_real_photos -->
- **关键指标**：真实户外人像 + 城市街景已标准化并锁定 L3-A 初始副本
- **变更与发现**：- **OutdoorPortrait**: A0 SSIM `0.9737` (MAE `1.387`, 158773B) | L3-init `0.9599` | A1 `0.9683` (MAE `1.799`, 164836B)
  - **CityStreet**: A0 SSIM `0.7523` (MAE `10.384`, 161989B) | L3-init `0.6726` | A1 `0.7531` (MAE `10.457`, 167568B)
- **下一步**：启动 4B / 9B / Flash 首轮 Level 1–3 验收并对比 A1 返修增益 G_AI。

## [M3.8] M3.6–M3.8 首轮 1x 跨模型验收完成（4B / 9B / Flash）（2026-12-14 20:41）
<!-- auto-log-id: m36_m38_cross_model_1x -->
- **关键指标**：OutdoorPortrait + CityStreet 完成 L1/L2/L3 共 18 组模型跑分
- **变更与发现**：- `m36_Flash_L3_OutdoorPortrait`: MAE `1.8389`, SSIM `0.9675` | G_AI(MAE)=-0.0396, ΔSSIM_vs_A1=-0.0008
  - `m36_4B_L3_CityStreet`: MAE `10.0902`, SSIM `0.7712` | G_AI(MAE)=+0.3668, ΔSSIM_vs_A1=+0.0181
  - `m36_9B_L3_CityStreet`: MAE `10.5039`, SSIM `0.7437` | G_AI(MAE)=-0.0469, ΔSSIM_vs_A1=-0.0094
  - `m36_Flash_L3_CityStreet`: MAE `10.4079`, SSIM `0.7594` | G_AI(MAE)=+0.0491, ΔSSIM_vs_A1=+0.0063
- **下一步**：对比 L3 各自相对于 A1 的 G_AI 增益并决定是否扩至 3x 重复实验。

## [M3.8.1] M3.8.1 协议校准首轮完成（A2 + 统一执行器 + 4B/9B-T/9B-V/M3.1）（2026-12-14 21:30）
<!-- auto-log-id: m381_calibration_batch1 -->
- **关键指标**：统一 97-100% 字节校准 + V0/V1/V2 消融（暂停云端 Gemini，启用 mcode M3.1-Flash）
- **变更与发现**：- `m381_V0_4B_L3_OutdoorPortrait_r01`: MAE `1.6633`, SSIM `0.9711`, vs_A1 `+0.1360`, vs_A2 `+0.0887`
  - `m381_V0_9B-T_L3_OutdoorPortrait_r01`: MAE `1.7815`, SSIM `0.9702`, vs_A1 `+0.0178`, vs_A2 `-0.0295`
  - `m381_V0_9B-V_L3_OutdoorPortrait_r01`: MAE `1.7540`, SSIM `0.9706`, vs_A1 `+0.0453`, vs_A2 `-0.0020`
  - `m381_V1_9B-V_L3_OutdoorPortrait_r01`: MAE `1.7520`, SSIM `0.9706`, vs_A1 `+0.0473`, vs_A2 `+0.0000`
  - `m381_V2_9B-V_L3_OutdoorPortrait_r01`: MAE `1.7825`, SSIM `0.9702`, vs_A1 `+0.0168`, vs_A2 `-0.0305`
  - `m381_V0_M3.1_L3_OutdoorPortrait_r01`: MAE `1.6657`, SSIM `0.9708`, vs_A1 `+0.1336`, vs_A2 `+0.0863`
  - `m381_V1_M3.1_L3_OutdoorPortrait_r01`: MAE `1.7516`, SSIM `0.9706`, vs_A1 `+0.0477`, vs_A2 `+0.0004`
  - `m381_V2_M3.1_L3_OutdoorPortrait_r01`: MAE `1.7306`, SSIM `0.9704`, vs_A1 `+0.0687`, vs_A2 `+0.0214`
  - `m381_V0_4B_L3_CityStreet_r01`: MAE `9.8589`, SSIM `0.7784`, vs_A1 `+0.5981`, vs_A2 `+0.0726`
  - `m381_V0_9B-T_L3_CityStreet_r01`: MAE `10.0926`, SSIM `0.7709`, vs_A1 `+0.3644`, vs_A2 `-0.1611`
  - `m381_V0_9B-V_L3_CityStreet_r01`: MAE `10.0714`, SSIM `0.7708`, vs_A1 `+0.3856`, vs_A2 `-0.1399`
  - `m381_V1_9B-V_L3_CityStreet_r01`: MAE `9.8947`, SSIM `0.7835`, vs_A1 `+0.5623`, vs_A2 `+0.0368`
  - `m381_V2_9B-V_L3_CityStreet_r01`: MAE `9.9648`, SSIM `0.7756`, vs_A1 `+0.4922`, vs_A2 `-0.0333`
  - `m381_V0_M3.1_L3_CityStreet_r01`: MAE `10.0436`, SSIM `0.7611`, vs_A1 `+0.4134`, vs_A2 `-0.1121`
  - `m381_V1_M3.1_L3_CityStreet_r01`: MAE `9.9317`, SSIM `0.7818`, vs_A1 `+0.5253`, vs_A2 `-0.0002`
  - `m381_V2_M3.1_L3_CityStreet_r01`: MAE `10.0375`, SSIM `0.7608`, vs_A1 `+0.4195`, vs_A2 `-0.1060`
- **下一步**：对比各模型相对 A2 纯 DCT 基线的真实增益，决定 M3.8.2 正式 3x 实验范围。

## [M3.8.1b] M3.8.1b 零推理成本诊断（A2-sweep / A3 / M3.1 比例消融）（2026-12-14 21:54）
<!-- auto-log-id: m381b_diagnostics -->
- **关键指标**：A2-sweep + A3(20%自动ROI) + M3.1 CityStreet 比例消融
- **变更与发现**：- **OutdoorPortrait**: A2-sweep(`q=2.2`) MAE `1.7448` / SSIM `0.9709` | A3 MAE `1.7497` / SSIM `0.9703`
  - **CityStreet**: A2-sweep(`q=2.5`) MAE `9.8947` / SSIM `0.7835` | A3 MAE `10.0171` / SSIM `0.7759`
- **下一步**：运行修复坐标协议与闭环几何校准的 M3.8.1b 16组模型校验。

## [M3.8.1b] M3.8.1b 协议修正 16 组校验完成 (r01)（2026-12-14 22:18）
<!-- auto-log-id: m381b_models_r01 -->
- **关键指标**：明确 [0,1] 坐标协议 + 几何闭环 Gzip 校准 + 去除 0.2 示例锚定
- **变更与发现**：- `m381b_V0_4B_L3_OutdoorPortrait_r01`: roi `3/3`, MAE `1.7610`, SSIM `0.9692`, vs_A2 `-0.0090`
  - `m381b_V0_9B-T_L3_OutdoorPortrait_r01`: roi `3/5`, MAE `1.7379`, SSIM `0.9700`, vs_A2 `+0.0141`
  - `m381b_V1_9B-V_L3_OutdoorPortrait_r01`: roi `3/5`, MAE `1.7556`, SSIM `0.9691`, vs_A2 `-0.0036`
  - `m381b_V2_9B-V_L3_OutdoorPortrait_r01`: roi `3/3`, MAE `1.6789`, SSIM `0.9706`, vs_A2 `+0.0731`
  - `m381b_V0_M3.1_L3_OutdoorPortrait_r01`: roi `3/7`, MAE `1.8412`, SSIM `0.9685`, vs_A2 `-0.0892`
  - `m381b_V1_M3.1_L3_OutdoorPortrait_r01`: roi `3/10`, MAE `1.7663`, SSIM `0.9704`, vs_A2 `-0.0143`
  - `m381b_V2_M3.1_L3_OutdoorPortrait_r01`: roi `3/7`, MAE `1.8233`, SSIM `0.9687`, vs_A2 `-0.0713`
  - `m381b_V0_4B_L3_CityStreet_r01`: roi `3/4`, MAE `10.1956`, SSIM `0.7600`, vs_A2 `-0.2641`
  - `m381b_V0_9B-T_L3_CityStreet_r01`: roi `3/16`, MAE `10.1104`, SSIM `0.7696`, vs_A2 `-0.1789`
  - `m381b_V0_9B-V_L3_CityStreet_r01`: roi `3/3`, MAE `10.0153`, SSIM `0.7717`, vs_A2 `-0.0838`
  - `m381b_V0_M3.1_L3_CityStreet_r01`: roi `3/8`, MAE `9.9620`, SSIM `0.7746`, vs_A2 `-0.0305`
  - `m381b_V1_M3.1_L3_CityStreet_r01`: roi `3/9`, MAE `9.6534`, SSIM `0.7641`, vs_A2 `+0.2781`
  - `m381b_V2_M3.1_L3_CityStreet_r01`: roi `3/13`, MAE `9.6334`, SSIM `0.7671`, vs_A2 `+0.2981`
- **下一步**：核对 Qwythos V1 坐标修复与 M3.1 比例校准效果，启动 M3.8.2 r02/r03 正式重复。
