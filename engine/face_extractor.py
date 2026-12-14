"""Lightweight local face detection & semantic part extractor (YuNet + SegFormer-B0 ONNX).

Anti-misguidance design:
- Never locks canvas selection_mask automatically; extracted masks are registered
  as optional named masks only when a session is provided.
- Always outputs an unoccluded lossless crop of each detected face alongside
  confidence and reliability flags so the painting model retains full autonomy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

_ROOT_DIR = Path(__file__).resolve().parent.parent
_YUNET_ONNX = _ROOT_DIR / "weights" / "face_detection_yunet_2023mar.onnx"
_PARSING_ONNX = _ROOT_DIR / "weights" / "face_parsing_segformer_b0.onnx"

_PARSING_SESSION: Any = None
_PARSING_LOAD_ATTEMPTED = False

# CelebAMask-HQ 19-class labels (index 0 is background)
FACE_PART_LABELS: tuple[str, ...] = (
    "background",
    "skin",
    "l_brow",
    "r_brow",
    "l_eye",
    "r_eye",
    "eye_g",
    "l_ear",
    "r_ear",
    "ear_r",
    "nose",
    "mouth",
    "u_lip",
    "l_lip",
    "neck",
    "neck_l",
    "cloth",
    "hair",
    "hat",
)

# Grouped semantic parts for painting convenience
PART_GROUPS: dict[str, tuple[int, ...]] = {
    "skin": (1,),
    "brows": (2, 3),
    "eyes": (4, 5),
    "glasses": (6,),
    "ears": (7, 8, 9),
    "nose": (10,),
    "lips_mouth": (11, 12, 13),
    "neck": (14, 15),
    "hair": (17,),
    "face_core": (1, 2, 3, 4, 5, 10, 11, 12, 13),
}

_PART_PALETTE: dict[str, tuple[int, int, int]] = {
    "skin": (255, 198, 150),
    "brows": (120, 72, 42),
    "eyes": (45, 175, 255),
    "nose": (255, 135, 95),
    "lips_mouth": (235, 75, 105),
    "hair": (95, 70, 190),
    "neck": (210, 165, 120),
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _get_parsing_session() -> Any:
    """Lazy-load weights/face_parsing_segformer_b0.onnx singleton on CPU."""
    global _PARSING_SESSION, _PARSING_LOAD_ATTEMPTED
    if _PARSING_LOAD_ATTEMPTED:
        return _PARSING_SESSION
    _PARSING_LOAD_ATTEMPTED = True
    if not _PARSING_ONNX.is_file():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        _PARSING_SESSION = ort.InferenceSession(
            str(_PARSING_ONNX),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception:
        _PARSING_SESSION = None
    return _PARSING_SESSION


def detect_faces_yunet(
    rgb: np.ndarray,
    conf_thresh: float = 0.55,
    nms_thresh: float = 0.3,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Detect faces and 5 facial landmarks using OpenCV YuNet ONNX."""
    if rgb is None or rgb.size == 0 or not _YUNET_ONNX.is_file():
        return []

    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
    # Limit detection input size for speed while preserving coordinate mapping
    max_side = 1024
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    dw = max(32, int(round(w * scale)))
    dh = max(32, int(round(h * scale)))
    inp = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA) if (dw, dh) != (w, h) else bgr

    detector = cv2.FaceDetectorYN.create(
        str(_YUNET_ONNX),
        "",
        (dw, dh),
        float(conf_thresh),
        float(nms_thresh),
        int(top_k),
    )
    _, raw = detector.detect(inp)
    if raw is None or len(raw) == 0:
        return []

    inv_x = float(w) / float(dw)
    inv_y = float(h) / float(dh)
    faces: list[dict[str, Any]] = []
    for row in raw:
        x, y, bw, bh = float(row[0] * inv_x), float(row[1] * inv_y), float(row[2] * inv_x), float(row[3] * inv_y)
        score = float(row[14])
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(w, int(round(x + bw)))
        y1 = min(h, int(round(y + bh)))
        if x1 <= x0 or y1 <= y0:
            continue
        landmarks = {
            "right_eye": [round(float(row[4] * inv_x) / w, 4), round(float(row[5] * inv_y) / h, 4)],
            "left_eye": [round(float(row[6] * inv_x) / w, 4), round(float(row[7] * inv_y) / h, 4)],
            "nose": [round(float(row[8] * inv_x) / w, 4), round(float(row[9] * inv_y) / h, 4)],
            "right_mouth": [round(float(row[10] * inv_x) / w, 4), round(float(row[11] * inv_y) / h, 4)],
            "left_mouth": [round(float(row[12] * inv_x) / w, 4), round(float(row[13] * inv_y) / h, 4)],
        }
        faces.append(
            {
                "score": round(score, 4),
                "bbox_px": [x0, y0, x1, y1],
                "bbox_norm": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
                "area_ratio": round(float((x1 - x0) * (y1 - y0)) / float(max(1, w * h)), 4),
                "landmarks_norm": landmarks,
            }
        )
    faces.sort(key=lambda item: (item["area_ratio"], item["score"]), reverse=True)
    return faces


def parse_face_segformer(crop_rgb: np.ndarray) -> np.ndarray | None:
    """Run SegFormer-B0 face parsing ONNX on an RGB crop -> uint8 label map (H, W)."""
    sess = _get_parsing_session()
    if sess is None or crop_rgb is None or crop_rgb.size == 0:
        return None
    ch, cw = crop_rgb.shape[:2]
    resized = cv2.resize(crop_rgb[:, :, :3], (512, 512), interpolation=cv2.INTER_LINEAR)
    normed = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
    input_name = sess.get_inputs()[0].name
    out = sess.run(None, {input_name: tensor})[0]
    pred = out.squeeze(0).argmax(axis=0).astype(np.uint8)
    return cv2.resize(pred, (cw, ch), interpolation=cv2.INTER_NEAREST)


def _mask_norm_bbox(mask_bool: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    h, w = mask_bool.shape[:2]
    return [
        round(float(xs.min()) / float(w), 4),
        round(float(ys.min()) / float(h), 4),
        round(float(xs.max() + 1) / float(w), 4),
        round(float(ys.max() + 1) / float(h), 4),
    ]


def _render_parsing_overlay(crop_rgb: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    overlay = crop_rgb[:, :, :3].astype(np.float32).copy()
    for part_name, color in _PART_PALETTE.items():
        ids = PART_GROUPS[part_name]
        mask = np.isin(label_map, ids)
        if np.any(mask):
            col = np.array(color, dtype=np.float32)
            overlay[mask] = overlay[mask] * 0.55 + col * 0.45
    return np.clip(overlay, 0, 255).astype(np.uint8)


def extract_faces(
    rgb: np.ndarray,
    out_dir: str | Path | None = None,
    conf_thresh: float = 0.55,
    pad_ratio: float = 0.35,
    max_faces: int = 3,
    prefix: str = "face",
    run_parsing: bool = True,
) -> dict[str, Any]:
    """Detect faces, crop unoccluded high-res regions, and optionally parse facial parts.

    Returns a dictionary containing `detected`, `faces`, `warnings`, and optional
    `part_masks_full` (full-canvas bool masks keyed by e.g. `face_0_skin`) so callers
    can register them as optional named masks without locking selection_mask.
    """
    if rgb is None or rgb.size == 0:
        return {
            "detected": False,
            "face_count": 0,
            "faces": [],
            "warnings": ["empty_image: 输入图像为空，无法提取面部。"],
            "part_masks_full": {},
        }

    h, w = rgb.shape[:2]
    detections = detect_faces_yunet(rgb, conf_thresh=conf_thresh, top_k=max(5, max_faces * 2))
    detections = detections[:max_faces]

    if not detections:
        return {
            "detected": False,
            "face_count": 0,
            "faces": [],
            "warnings": [
                "no_confident_face: YuNet 未检测到高置信度正面/半侧面人脸（可能是大侧脸、遮挡或写意风格），请模型自主使用 region 放大审稿。"
            ],
            "part_masks_full": {},
        }

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    faces_out: list[dict[str, Any]] = []
    part_masks_full: dict[str, np.ndarray] = {}
    warnings: list[str] = []

    for idx, det in enumerate(detections):
        x0, y0, x1, y1 = det["bbox_px"]
        bw, bh = x1 - x0, y1 - y0
        pad_x = int(round(bw * pad_ratio))
        pad_y_top = int(round(bh * (pad_ratio * 1.15)))
        pad_y_bot = int(round(bh * (pad_ratio * 0.75)))
        cx0 = max(0, x0 - pad_x)
        cy0 = max(0, y0 - pad_y_top)
        cx1 = min(w, x1 + pad_x)
        cy1 = min(h, y1 + pad_y_bot)

        crop_rgb = rgb[cy0:cy1, cx0:cx1, :3].copy()
        face_entry: dict[str, Any] = {
            "index": idx,
            "confidence": det["score"],
            "face_bbox_norm": det["bbox_norm"],
            "crop_bbox_norm": [
                round(cx0 / w, 4),
                round(cy0 / h, 4),
                round(cx1 / w, 4),
                round(cy1 / h, 4),
            ],
            "crop_size_px": [int(cx1 - cx0), int(cy1 - cy0)],
            "landmarks_norm": det["landmarks_norm"],
            "parts": {},
            "mask_names": [],
            "reliable_parsing": False,
        }

        if det["score"] < 0.72:
            warnings.append(
                f"face_{idx}_low_detection_conf: 检测置信度较低 ({det['score']:.2f})，坐标与分割仅供参考。"
            )

        if out_path is not None:
            crop_file = out_path / f"{prefix}_{idx}_crop.png"
            Image.fromarray(crop_rgb, mode="RGB").save(crop_file, format="PNG")
            face_entry["crop_png"] = str(crop_file)

        if run_parsing:
            label_map = parse_face_segformer(crop_rgb)
            if label_map is not None:
                crop_area = float(max(1, crop_rgb.shape[0] * crop_rgb.shape[1]))
                for part_name, ids in PART_GROUPS.items():
                    part_local = np.isin(label_map, ids)
                    area_ratio = float(np.count_nonzero(part_local)) / crop_area
                    if area_ratio < 0.0015:
                        continue
                    full_mask = np.zeros((h, w), dtype=bool)
                    full_mask[cy0:cy1, cx0:cx1] = part_local
                    mask_key = f"{prefix}_{idx}_{part_name}"
                    part_masks_full[mask_key] = full_mask
                    face_entry["mask_names"].append(mask_key)
                    face_entry["parts"][part_name] = {
                        "area_ratio_in_crop": round(area_ratio, 4),
                        "bbox_norm": _mask_norm_bbox(full_mask),
                    }

                skin_ratio = face_entry["parts"].get("skin", {}).get("area_ratio_in_crop", 0.0)
                has_eyes = "eyes" in face_entry["parts"]
                reliable = skin_ratio >= 0.08 and has_eyes
                face_entry["reliable_parsing"] = reliable
                if not reliable:
                    warnings.append(
                        f"face_{idx}_uncertain_parsing: 五官语义分割置信不足（skin={skin_ratio:.2f}, eyes={has_eyes}），请以无遮挡原图 {prefix}_{idx}_crop.png 为准。"
                    )

                if out_path is not None:
                    overlay_rgb = _render_parsing_overlay(crop_rgb, label_map)
                    overlay_file = out_path / f"{prefix}_{idx}_parsing_overlay.png"
                    Image.fromarray(overlay_rgb, mode="RGB").save(overlay_file, format="PNG")
                    face_entry["overlay_png"] = str(overlay_file)

        faces_out.append(face_entry)

    return {
        "detected": True,
        "face_count": len(faces_out),
        "faces": faces_out,
        "warnings": warnings,
        "part_masks_full": part_masks_full,
        "note": "提示：面部区域与可选掩码仅供参考，未自动锁定 selection_mask；请优先对照无遮挡 crop_png 自主判断。",
    }
