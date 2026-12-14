"""Pydantic request schemas for Brush MyPaint Daemon."""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel

class InitReq(BaseModel):
    session_id: str | None = None
    out_dir: str | None = None
    ai_name: str = "chatgpt"
    width: int = 1024
    height: int = 1024
    bg_color: list[int] = [244, 240, 232]
    grain: float = 0.25
    paper_style: str | None = None
    style: str | None = None
    from_ora: str | None = None
    workflow_mode: str = "free"
    instruction: str | None = None
    title: str | None = None
    source: str | None = None
    model_name: str | None = None
    stage: str = "sketch"
    version: str = "v1"
    external_image: bool = False
    allow_overwrite: bool = False
    verbose: bool = False


class LayerCreateReq(BaseModel):
    name: str
    below_layer: str | None = None
    above_layer: str | None = None
    mix_mode: str = "normal"
    opacity: float = 1.0
    has_clipping: bool = False


class LayerPropsReq(BaseModel):
    layer: str
    visible: bool | None = None
    opacity: float | None = None
    mix_mode: str | None = None
    has_clipping: bool | None = None
    note: str = ""


class ClearLayerReq(BaseModel):
    layer: str
    note: str = ""


class GuidesReq(BaseModel):
    guides: list[dict[str, Any]]
    note: str = ""


class WashReq(BaseModel):
    layer: str = "background"
    stage: str = "blockin"
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 1.0
    color0: list[int] = [244, 240, 232]
    color1: list[int] = [215, 210, 200]
    alpha0: float = 1.0
    alpha1: float = 1.0
    radial: bool = False
    note: str = ""
    tag: str | None = None


class StrokeReq(BaseModel):
    layer: str = "midground"
    stage: str = "detail"
    brush_type: str = "textured_ink"
    brush: str | None = None
    strokes: list[dict[str, Any]] | None = None
    points: list[list[float]] | None = None
    color: list[int] | list[list[int]] | None = None
    size_px: float | None = None
    opacity: float | None = None
    speed: float | list[float] | None = None
    ink: float | list[float] | None = None
    water: float | list[float] | None = None
    tilt: float | list[float] | list[list[float]] | None = None
    rotation: float | list[float] | None = None
    width: float | list[float] | None = None
    note: str = ""
    capture_every: int = 6
    role: str | None = None
    sketch: bool = False
    verbose: bool = False
    tag: str | None = None


class DryReq(BaseModel):
    seconds: float = 30.0
    layer: str | None = None
    note: str = ""


class HatchReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    brush_type: str = "pencil"
    x: float
    y: float
    w: float
    h: float
    angle_deg: float = -35.0
    spacing_px: float = 9.0
    cross: bool = False
    curve: float = 0.10
    shape: str = "ellipse"
    color: list[int] | None = None
    size_px: float | None = None
    opacity: float | None = None
    jitter: float = 0.25
    seed: int = 42
    note: str = ""
    role: str | None = None
    tag: str | None = None


class StrandsReq(BaseModel):
    layer: str = "foreground"
    stage: str = "detail"
    brush_type: str = "pencil"
    x0: float
    y0: float
    x1: float
    y1: float
    count: int = 18
    spread: float = 0.06
    curl: float = 0.08
    wave: float = 0.03
    color: list[int] | None = None
    color_end: list[int] | None = None
    size_px: float | None = None
    opacity: float | None = None
    seed: int = 7
    note: str = ""
    role: str | None = None
    tag: str | None = None


class DabsReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    brush_type: str = "impressionism"
    x: float
    y: float
    w: float
    h: float
    count: int = 24
    shape: str = "ellipse"
    color: list[int] | None = None
    color_jitter: int = 16
    size_px: float | None = None
    size_jitter: float = 0.35
    opacity: float | None = None
    angle_deg: float | None = None
    angle_jitter_deg: float = 22.0
    opacity_jitter: float = 0.25
    seed: int = 19
    note: str = ""
    role: str | None = None
    tag: str | None = None


class SmudgeReq(BaseModel):
    layer: str = "midground"
    stage: str = "detail"
    paths: list[list[list[float]]]
    size_px: float = 18.0
    opacity: float = 0.55
    brush_type: str = "smudge_paint"
    note: str = ""


class SelectionReq(BaseModel):
    action: str = "set"  # set | invert | clear
    points: list[list[float]] | None = None
    shape: str = "polygon"
    x: float = 0.5
    y: float = 0.5
    w: float = 0.3
    h: float = 0.3
    smooth: bool = True
    feather_px: float = 3.0


class PaletteReq(BaseModel):
    key_color: list[int]
    scheme: str = "warm_cool"
    harmony_lock: bool = False


class FillShapeReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    points: list[list[float]] | None = None
    shape: str = "polygon"
    x: float = 0.5
    y: float = 0.5
    w: float = 0.3
    h: float = 0.3
    smooth: bool = True
    feather_px: float = 2.0
    color: list[int] | None = None
    color0: list[int] | None = None
    color1: list[int] | None = None
    alpha0: float = 1.0
    alpha1: float = 1.0
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 1.0
    radial: bool = False
    note: str = ""
    tag: str | None = None


class LightVolumeReq(BaseModel):
    layer: str
    stage: str = "blockin"
    light_x: float = 0.2
    light_y: float = 0.2
    light_color: list[int] | None = None
    shadow_color: list[int] | None = None
    light_strength: float = 0.45
    shadow_strength: float = 0.40
    rim_strength: float = 0.25
    note: str = ""


class SetLightReq(BaseModel):
    direction: str | list[float] | None = None
    light_pos: list[float] | None = None
    mood: str = "neutral"
    light_color: list[int] | None = None
    shadow_color: list[int] | None = None
    rim_color: list[int] | None = None
    ambient: float | None = None
    intensity: float = 1.0


class ShadeRegionReq(BaseModel):
    region_id: int | None = None
    layer: str | None = None
    material: str = "matte"
    material_overrides: dict[str, Any] | None = None
    highlight_intensity: float | None = None
    rim_intensity: float | None = None
    curves: list[dict[str, Any]] | None = None
    shadow_layer: str | None = None
    highlight_layer: str | None = None
    stage: str = "lighting"
    note: str = ""


class ShadeRegionsReq(BaseModel):
    groups: dict[str, list[int]]
    curves_by_region: dict[str, list[dict[str, Any]]] | None = None
    overrides_by_material: dict[str, dict[str, Any]] | None = None
    highlight_intensity: float | None = None
    rim_intensity: float | None = None
    shadow_layer: str | None = None
    highlight_layer: str | None = None
    stage: str = "lighting"
    note: str = ""


class GlowReq(BaseModel):
    points: list[dict[str, Any]] | None = None
    curves: list[list[list[float]]] | None = None
    region_id: int | None = None
    color: list[int] | None = None
    radius_px: float = 48.0
    intensity: float = 0.85
    glow_layer: str | None = None
    mix_mode: str | None = None
    stage: str = "lighting"
    note: str = ""


class ImpastoReq(BaseModel):
    layer: str
    stage: str = "detail"
    light_angle_deg: float = -45.0
    strength: float = 0.22
    note: str = ""


class WatercolorBleedReq(BaseModel):
    layer: str
    stage: str = "detail"
    edge_darken: float = 0.38
    bleed_px: float = 5.0
    note: str = ""


class InkWashReq(BaseModel):
    layer: str
    color: list[int] | None = None
    points: list[list[float]] | None = None
    opacity: float = 0.42
    end_opacity: float | None = None
    grad_from: list[float] | None = None
    grad_to: list[float] | None = None
    feather_px: float = 3.5
    grain_strength: float = 0.20
    bleed_px: float = 1.6
    edge_dark: float = 0.22
    paper_type: str | None = None  # raw_xuan | sized_xuan
    water_ratio: float = 1.25
    steps: int | None = None
    stage: str = "ink_wash"
    note: str = ""


class XuanDiffuseReq(BaseModel):
    layer: str = "mid_ink"
    paper_type: str | None = None  # raw_xuan | sized_xuan
    water_ratio: float = 1.35
    steps: int | None = None
    stage: str = "xuan_diffuse"
    note: str = ""


class ReferenceReq(BaseModel):
    image_path: str
    mode: str = "sketch"
    opacity: float | None = None
    note: str = ""
    line_color: list[int] | None = None
    workflow_mode: str | None = None
    instruction: str | None = None
    auto_preprocess: bool = True


class ModeReq(BaseModel):
    mode: str = "free"
    instruction: str | None = None


class LineartCheckReq(BaseModel):
    max_gap_px: float | None = None


class AnalyzeRefReq(BaseModel):
    n_colors: int = 8
    n_contours: int = 24
    method: str = "auto"  # auto | trapped_ball | color_regions | sam2 | legacy_cv
    max_regions: int = 240


class SegmentRefReq(BaseModel):
    conf_thresh: float = 0.35
    iou_thresh: float = 0.55
    max_masks: int = 14


class ExtractFaceReq(BaseModel):
    source: str = "reference"  # reference | canvas
    conf_thresh: float = 0.55
    pad_ratio: float = 0.35
    max_faces: int = 3
    run_parsing: bool = True
    register_masks: bool = True


class DirectionMapReq(BaseModel):
    source: str = "reference"  # reference | canvas
    cells: int = 16


class PaintUnderlayReq(BaseModel):
    fg_ids: list[int] | None = None
    mid_ids: list[int] | None = None
    max_layers: int = 4
    max_size: int = 512
    bg_brush: str = "blend_paint"
    mid_brush: str = "impressionism"
    fg_brush: str = "dry_brush"


class PtPaintReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    brush_type: str = "dry_brush"
    max_layers: int = 4
    max_size: int = 512
    bbox: list[float] | None = None
    mask_id: int | None = None
    max_strokes: int = 800
    size_scale: float = 0.85
    opacity: float = 0.85


class SketchUnderdrawingReq(BaseModel):
    layer: str = "pencil_sketch"
    brush_type: str = "pencil"
    opacity: float = 0.72
    max_strokes: int = 800
    detail_level: int = 5
    extractor: str = "auto"
    paper_style: str = "watercolor"


class WatercolorWashReq(BaseModel):
    fg_ids: list[int] | None = None
    mid_ids: list[int] | None = None
    max_layers: int = 5
    max_size: int = 512
    wash_brush: str = "blend_paint"
    highlight_thresh: float = 0.88


class MixReq(BaseModel):
    recipe: dict[str, float]


class BatchScriptReq(BaseModel):
    code: str


class PaperReq(BaseModel):
    paper_style: str = "raw_xuan"  # canvas | watercolor | raw_xuan | sized_xuan
    grain: float | None = None
    bg_color: list[int] | None = None


class CheckpointReq(BaseModel):
    stage: str = "stage"
    note: str = ""


class UndoReq(BaseModel):
    count: int = 1
    note: str = ""


class InspectReq(BaseModel):
    delta: bool = False
    include_guides: bool | None = None
    grayscale: bool = False
    grid: bool = False
    compare_ref: bool = False
    overlay_alpha: float = 0.0
    out_path: str | None = None


class RegionReq(BaseModel):
    delta: bool = False
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    region_id: int | None = None
    include_guides: bool = False
    out_dim: int = 0
    grid: bool = False
    out_path: str | None = None


class QALogReq(BaseModel):
    verdict: str = "pass"  # pass | warn | fail
    issue: str = ""
    repair: str = ""
    score: float | None = None
    region_id: int | None = None
    bbox: list[float] | None = None
    stage: str | None = None


class FinishReq(BaseModel):
    title: str = "artwork"
    fps: int = 10
    hold_final_sec: float = 2.5
    close_session: bool = True
    force: bool = False
    min_detail_score: float | None = None
    confirm_review: str | None = None




class TrialRegionReq(BaseModel):
    action: str = "preview"
    layer: str = "paint"
    paths: list[dict[str, Any]] = []
    techniques: list[str] = ["flat"]
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    region_id: int | None = None
    goal: str = "balanced"
    retry: bool = False
    brush: str | None = None
    points: list[list[float]] | None = None
    strokes: list[dict[str, Any]] | None = None




class PlanStrokesReq(BaseModel):
    layer: str = "paint"
    stage: str = "detail"
    technique: str = "auto"
    goal: str = "balanced"
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    region_id: int | None = None
    budget: int = 32
    size_px: float = 4.0
    seed: int = 0
    apply: bool = False


class CurveReq(BaseModel):
    layer: str = "detail"
    stage: str = "detail"
    path: Any
    width: float | list[float] = 1.0
    color: str | list[Any] = "#1A1A1A"
    opacity: float | list[float] = 1.0
    feather: float = 0.5
    node_id: str | None = None
    note: str = ""


class GradientMeshReq(BaseModel):
    layer: str = "skin"
    stage: str = "underpaint"
    control_points: list[Any]
    mesh_mode: str = "scatter"
    region_poly: list[list[float]] | None = None
    feather: float = 0.02
    opacity: float = 1.0
    node_id: str | None = None
    note: str = ""


class FitGradientMeshReq(BaseModel):
    max_points: int = 24
    min_spacing_px: int = 12
    mesh_mode: str = "scatter"
    region_poly: list[list[float]] | None = None
    region_id: int | None = None
    apply: bool = False
    layer: str = "skin"
    stage: str = "underpaint"
    feather: float = 0.02
    opacity: float = 1.0
    node_id: str | None = None
    note: str = ""


class GaussianSplatReq(BaseModel):
    layer: str = "paint"
    stage: str = "detail"
    splats: list[Any] | None = None
    center: list[float] | None = None
    radius: list[float] | None = None
    rotation: float = 0.0
    color: str | list[int] = "#000000"
    opacity: float = 1.0
    node_id: str | None = None
    note: str = ""


class FitGaussianSplatsReq(BaseModel):
    max_splats: int = 500
    min_radius_px: float = 1.4
    edge_weight: float = 0.35
    refine_steps: int = 2
    from_canvas: bool = True
    apply: bool = False
    layer: str = "paint"
    stage: str = "detail"
    node_id: str | None = None
    note: str = ""


class RefineGaussianSplatsReq(BaseModel):
    node_id: str | None = None
    iterations: int = 4
    prune_ratio: float = 0.0
    joint_mesh: bool = True
    apply: bool = True
    note: str = ""


class FiberTraceReq(BaseModel):
    layer: str = "detail"
    stage: str = "detail"
    fibers: list[Any]
    node_id: str | None = None
    note: str = ""


class FitFiberTraceReq(BaseModel):
    max_fibers: int = 350
    width_min: float = 0.55
    width_max: float = 1.15
    min_len_px: float = 4.0
    max_len_px: float = 16.0
    from_canvas: bool = True
    apply: bool = False
    layer: str = "detail"
    stage: str = "detail"
    node_id: str | None = None
    note: str = ""


class TextureFieldReq(BaseModel):
    layer: str = "detail"
    stage: str = "detail"
    region_poly: list[list[float]] | None = None
    amplitude: float = 4.5
    grain_scale: float = 1.2
    seed: int = 42
    opacity: float = 0.45
    feather: float = 0.02
    node_id: str | None = None
    note: str = ""


class FitTextureFieldReq(BaseModel):
    region_poly: list[list[float]] | None = None
    seed: int = 42
    from_canvas: bool = True
    apply: bool = False
    layer: str = "detail"
    stage: str = "detail"
    node_id: str | None = None
    note: str = ""


class QuerySceneReq(BaseModel):
    tag: str | None = None
    include_nodes: bool = False


class EditRegionReq(BaseModel):
    tag: str | None = None
    node_id: str | None = None
    brightness: float = 0.0
    warmth: float = 0.0
    saturation: float = 0.0
    opacity_scale: float = 1.0
    delete: bool = False


class TagSceneReq(BaseModel):
    node_id: str | None = None


class FrequencyFieldReq(BaseModel):
    layer: str = "detail"
    stage: str = "detail"
    coefficients: list[Any]
    block_size: int = 16
    stride: int = 8
    quant_step: float = 2.0
    strength: float = 1.0
    opacity: float = 1.0
    overlap: bool = True
    blend_mode: str = "linear_light"
    tag: str | None = None
    node_id: str | None = None
    note: str = ""


class FitFrequencyFieldReq(BaseModel):
    max_coeffs: int = 1024
    block_size: int = 16
    overlap: bool = True
    quant_step: float = 2.0
    exclude_dc: bool = True
    from_canvas: bool = True
    apply: bool = False
    layer: str = "detail"
    stage: str = "detail"
    tag: str | None = None
    node_id: str | None = None
    note: str = ""


class SaveTextureAtomReq(BaseModel):
    region: list[float]
    name: str
    tags: list[str] | None = None
    layer: str | None = None


class FitTextureDictReq(BaseModel):
    max_stamps: int = 800
    stamp_size_px: int = 20
    from_canvas: bool = True
    apply: bool = False
    layer: str = "detail"
    stage: str = "detail"
    tag: str | None = None
    node_id: str | None = None
    note: str = ""


class OptimizeRegionReq(BaseModel):
    region: list[float] | None = None
    budget: int = 5000
    mode: str = "hybrid"
    tag: str = "scene"
    from_canvas: bool = False
    apply: bool = True


class RerenderSceneReq(BaseModel):
    scale: float = 1.0
    out_path: str | None = None



