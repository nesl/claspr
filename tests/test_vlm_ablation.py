import numpy as np

from runners.fm import backends as B
from runners.fm import backends_ablation as A


def test_named_rungs_route_to_ablation():
    b1 = B.make_backend("qwen3vl2b_decision_roi")
    b2 = B.make_backend("florence2_base_roi")
    assert isinstance(b1, A.Qwen3VL) and b1.spec.fmt == "sb_decision" and b1.spec.roi == "road2x"
    assert isinstance(b2, A.Florence2) and b2.spec.fmt == "compact" and b2.spec.roi == "road2x"
    assert b1.name == "qwen3vl2b_decision_roi"
    assert isinstance(B.make_backend("qwen7b_decision"), B.QwenVLBackend)   # existing path untouched


def test_roi_mapping_back_to_full_frame():
    fr = np.zeros((600, 800, 3), np.uint8)
    img, ox, oy, sx, sy = A.prep_image(fr, 480000, "road2x", mult=32)
    assert (ox, oy) == (200, 85) and abs(img.size[0] * sx - 400) < 1e-6 and abs(img.size[1] * sy - 200) < 1.0
    be = B.make_backend("florence2_base_roi")
    d, _ = be._finish(fr, [{"cls": "car", "x1": 0, "y1": 0, "x2": img.size[0], "y2": img.size[1]}], (ox, oy, sx, sy), "", {}, 0.0)
    assert abs(d[0]["x1"] - 200) < 1e-6 and abs(d[0]["x2"] - 600) < 1e-6


def test_decision_semantics_synthetic_full_frame_box():
    be = B.make_backend("qwen3vl2b_decision_roi")
    fr = np.zeros((600, 800, 3), np.uint8)
    d, t = be._constrained_result(fr, "yes", {})
    assert d == [{"cls": "car", "conf": 1.0, "x1": 0.0, "y1": 0.0, "x2": 800.0, "y2": 600.0}]
    d, t = be._constrained_result(fr, "no", {})
    assert d == []
