# Style Guide: `chinese_ink` (国风墨韵 · 总纲)

> Paper, five-ink palette & base layers (`far_wash` → `mid_ink` → `focal_ink` → `accents_seal`) are auto-created by `init --style chinese_ink` (`[244, 238, 224]` Xuan paper, default `raw_xuan`, `grain=0.42`, keep 45%–65% 留白). Add extra ink/mist layers via `layer create` for complex scenes.
>
> **按题材只多读 1 份子技法文件**：
> - 写意人物 → [xieyi_figure.md](xieyi_figure.md)
> - 工笔/白描 → [gongbi_baimiao.md](gongbi_baimiao.md)
> - 山水皴法 → [shanshui_cunfa.md](shanshui_cunfa.md)
> - 花鸟没骨 → [huaniao_mogu.md](huaniao_mogu.md)

## 生宣 vs 熟宣选纸规范
- **生宣 (`raw_xuan`, 默认)**：高孔隙毛细渗晕，水快墨慢自动形成水墨分离外晕。适合**写意、泼墨、山水云气、破墨**。
- **熟宣 (`sized_xuan`, 用 `paper --style sized_xuan` 切换)**：矾水阻隔不侧渗，边缘锐利带积水边线，叠色不混。适合**工笔白描、重彩填色、精细人物五官**。

## Allowed Brushes & Primitives (Only Use These)
- `ink_wash(..., paper_type, water_ratio)`: **mandatory** for large ink washes, gradients, and 破墨 (`water_ratio=1.2~1.6` 控水晕范围).
- `xuan_diffuse(layer, paper_type, water_ratio)`: 对已落笔的毛笔层做一次生宣渗化或熟宣积水边线仿真（可配合 `selection_mask` 局部渗化）。
- `langhao` / `sumi_pen_brush` (`1.5–28px`): 狼毫聚锋，起笔顿按、中段劲挺、收笔出锋（写意主线、竹叶、兰草）。
- `yanghao_wash` / `sumi_wet` (`6–64px`): 羊毫饱墨，边缘柔和，适合大面披麻皴与没骨点染。
- `feibai_dry` / `dry_brush`: 枯笔飞白，快速行笔拉出干涩裂纹与焦墨飞白肌理。
- `sumi_slow_line` / `pencil`: 工笔铁线描、发丝、印章。
- `sumi_smudge` / `sumi_water`: 局部破墨、水冲墨散；`eraser` 提亮高光。

## QA Focus
- `sat_mean <= 48.0` (ink-first, max 1–2 poetic accent colors: indigo/ochre/cinnabar).
- `dynamic_range >= 85.0` (ensure charred ink `jiao_mo` `[20,22,23]` anchors), `light_ratio <= 0.92`.
