from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from engine.daemon import app
from engine.face_extractor import extract_faces, parse_face_segformer


def _make_synthetic_face(w: int = 256, h: int = 256) -> np.ndarray:
    """Create a simple synthetic face image for pipeline smoke testing."""
    img = np.full((h, w, 3), 230, dtype=np.uint8)
    # Face oval
    cv2.ellipse(img, (w // 2, h // 2), (64, 82), 0, 0, 360, (224, 185, 155), -1)
    # Hair cap
    cv2.ellipse(img, (w // 2, h // 2 - 42), (68, 45), 0, 180, 360, (42, 34, 30), -1)
    # Eyes + brows
    cv2.ellipse(img, (w // 2 - 24, h // 2 - 12), (10, 6), 0, 0, 360, (245, 245, 245), -1)
    cv2.ellipse(img, (w // 2 + 24, h // 2 - 12), (10, 6), 0, 0, 360, (245, 245, 245), -1)
    cv2.circle(img, (w // 2 - 24, h // 2 - 12), 4, (35, 28, 25), -1)
    cv2.circle(img, (w // 2 + 24, h // 2 - 12), 4, (35, 28, 25), -1)
    cv2.line(img, (w // 2 - 36, h // 2 - 26), (w // 2 - 12, h // 2 - 28), (45, 35, 30), 3)
    cv2.line(img, (w // 2 + 12, h // 2 - 28), (w // 2 + 36, h // 2 - 26), (45, 35, 30), 3)
    # Nose & mouth
    cv2.line(img, (w // 2, h // 2 - 8), (w // 2 - 4, h // 2 + 16), (185, 140, 115), 2)
    cv2.ellipse(img, (w // 2, h // 2 + 36), (18, 7), 0, 0, 360, (185, 78, 82), -1)
    return img


def test_extract_faces_blank_image_returns_non_misleading_warning():
    blank = np.full((128, 128, 3), 240, dtype=np.uint8)
    res = extract_faces(blank)
    assert res["detected"] is False
    assert res["face_count"] == 0
    assert res["part_masks_full"] == {}
    assert any("no_confident_face" in w for w in res["warnings"])


def test_segformer_face_parsing_onnx_runs_cleanly():
    face_rgb = _make_synthetic_face(256, 256)
    label_map = parse_face_segformer(face_rgb)
    assert label_map is not None
    assert label_map.shape == (256, 256)
    assert label_map.dtype == np.uint8
    assert label_map.max() <= 18


def test_extract_face_route_does_not_lock_selection(tmp_path: Path):
    client = TestClient(app)
    sid = "face_extract_route_test"
    out_dir = tmp_path / "sess"
    r_init = client.post("/sessions/init", json={"session_id": sid, "out_dir": str(out_dir), "width": 256, "height": 256})
    assert r_init.status_code == 200

    # Render synthetic face to a PNG and load as reference
    ref_path = tmp_path / "ref_face.png"
    cv2.imwrite(str(ref_path), cv2.cvtColor(_make_synthetic_face(256, 256), cv2.COLOR_RGB2BGR))
    r_ref = client.post(f"/sessions/{sid}/reference", json={"image_path": str(ref_path)})
    assert r_ref.status_code == 200

    r_ext = client.post(f"/sessions/{sid}/extract_face", json={"source": "reference", "conf_thresh": 0.3})
    assert r_ext.status_code == 200
    data = r_ext.json()
    assert data["session_id"] == sid
    assert data["source"] == "reference"

    # Must NEVER auto-lock selection_mask
    from engine.daemon_state import sessions_map

    assert sessions_map()[sid].canvas.selection_mask is None
