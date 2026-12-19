"""Backend smoke tests on synthetic frames (CPU). Run with the claspr-det env:
   CUDA_VISIBLE_DEVICES= claspr-det/bin/python -m pytest -q tests/test_fm_backends.py
Skipped automatically when the detector libraries are not installed (claspr-core)."""

import numpy as np
import pytest

from runners.fm import backends as B
from runners.fm.backends import parse_boxes, make_backend
from runners.fm.server import is_hit


def test_parse_boxes_variants():
    d, ok = parse_boxes('```json\n[{"bbox_2d": [10, 20, 110, 220], "label": "car"}]\n```')
    assert ok and len(d) == 1 and d[0]["x2"] == 110
    d, ok = parse_boxes('[{"bbox_2d": [1,2,3,4], "label": "pedestrian"}, {"bbox_2d": [5,6,7')
    assert len(d) == 1 and d[0]["cls"] == "person"
    d, ok = parse_boxes("[]")
    assert ok and d == []
    d, ok = parse_boxes("I cannot see anything")
    assert not ok


def test_is_hit():
    d = [{"cls": "car", "conf": 0.5, "x1": 350, "y1": 0, "x2": 450, "y2": 10}]
    assert is_hit(d, {"car"}, [300, 500], 0.3)
    assert not is_hit(d, {"person"}, [300, 500], 0.3)
    assert not is_hit(d, {"car"}, [500, 600], 0.3)


@pytest.mark.parametrize("name", ["yolo11m", "detr", "gdino_tiny", "yoloworld"])
def test_backend_cpu(name):
    pytest.importorskip("transformers"); pytest.importorskip("ultralytics")
    be = make_backend(name)
    if hasattr(be, "device"):
        be.device = "cpu"
    be.load()
    frame = (np.random.RandomState(0).rand(600, 800, 3) * 255).astype(np.uint8)
    dets, tim = be.detect(frame)
    assert isinstance(dets, list)
    for k in ("preprocess_ms", "model_ms", "postprocess_ms"):
        assert k in tim



def test_new_rung_names_route_without_loading():
    from runners.fm import backends as B
    from runners.fm import backends_ablation as A
    assert isinstance(make_backend("yoloe26s"), B.YoloeBackend) and make_backend("yoloe26s").name == "yoloe-26s-seg"
    assert make_backend("yolo26x").name == "yolo26x" and make_backend("rfdetr_small").size == "small"
    assert make_backend("yolov8m-worldv2").name == "yolov8m-worldv2"
    q = make_backend("qwen35_4b_fp8")
    assert isinstance(q, A.QwenVLLM) and q.spec.quant == "fp8" and q.size == "4B"


def test_trt_and_rfdetr_xl_names():
    t = make_backend("yoloe26s_trt")
    assert t.name == "yoloe26s_trt" and t.stem == "yoloe-26s-seg" and t.ext == ".engine"
    r = make_backend("rfdetr_2xl_trt")
    assert r.use_engine and r.size == "2xl" and r.name == "rfdetr_2xl_trt"


def test_gemma4_and_rfdetr_engine_routes():
    from runners.fm import backends_ablation as A
    assert isinstance(make_backend("gemma4_e2b"), A.QwenVLLM) and isinstance(make_backend("gemma3_4b"), A.QwenVLLM)
    assert isinstance(make_backend("gemma4hf_e2b"), A.Gemma4HF) and A.local_vlm("gemma4hf_e2b").endswith("gemma4/E2B")
    assert A.local_vlm("gemma4_e2b").endswith("gemma4/E2B") and A.local_vlm("qwen35_0.8b").endswith("qwen35/0.8B")


def test_vla_and_ovdeim_routes():
    from runners.fm import backends as B
    from runners.fm import backends_vla as V
    assert isinstance(make_backend("ovdeim_m"), B.OvDeimBackend) and make_backend("ovdeim_m").size == "m"
    assert isinstance(make_backend("simlingo"), V.SimLingoBackend) and isinstance(make_backend("epona"), V.EponaBackend)
    assert isinstance(make_backend("alpamayo15"), V.AlpamayoBackend)


def test_r0_and_fp32_names():
    assert make_backend("yolo11n").stem == "yolo11n" and make_backend("yolov8s").stem == "yolov8s"
    b = make_backend("yolo26m_trt32")
    assert b.stem == "fp32/yolo26m" and b.ext == ".engine" and b.name == "yolo26m_trt32"


def _fake_ultralytics(monkeypatch):
    import sys
    import types

    class FakeYolo:
        def __init__(self, path, task=None):
            self.path, self.names = path, {0: "car"}

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYolo))


def test_a_missing_engine_is_an_error_not_a_pytorch_fallback(tmp_path, monkeypatch):
    _fake_ultralytics(monkeypatch)
    monkeypatch.setattr(B, "MODELS_DIR", str(tmp_path))
    (tmp_path / "yoloe-26s-seg.pt").write_bytes(b"checkpoint")          # the checkpoint is there, the engine is not
    with pytest.raises(FileNotFoundError, match="engine"):
        make_backend("yoloe26s_trt").load()
    pt = make_backend("yoloe26s_trt")
    pt.ext = ".pt"
    assert pt.load().model.path == str(tmp_path / "yoloe-26s-seg.pt")


def test_the_loaded_artifact_and_its_sha256_are_recorded(tmp_path, monkeypatch):
    import hashlib
    _fake_ultralytics(monkeypatch)
    monkeypatch.setattr(B, "MODELS_DIR", str(tmp_path))
    (tmp_path / "rect").mkdir()
    (tmp_path / "rect" / "yolo26m.engine").write_bytes(b"engine bytes")
    be = make_backend("yolo26m_trtr").load()
    assert be.artifact == str(tmp_path / "rect" / "yolo26m.engine") and be.model.path == be.artifact
    assert be.artifact_sha256 == hashlib.sha256(b"engine bytes").hexdigest()
    assert B.Backend.artifact == "" and B.sha256_file(be.artifact) == be.artifact_sha256


def test_native_and_fp16_suffixes():
    be = make_backend("yolo26l_pt16n")
    assert (be.name, be.half, be.imgsz) == ("yolo26l", True, (608, 800))
    assert make_backend("yolo26l_pt16").imgsz is None and make_backend("yolo26l").half is False
    r = make_backend("rfdetr_xl_pt16")
    assert (r.size, r.half, r.use_engine) == ("xl", True, False)
    assert make_backend("rfdetr_xl").half is False


def test_imgsz_is_passed_to_predict():
    seen = {}

    class M:
        names = {0: "car"}

        def predict(self, frame, **kw):
            seen.update(kw)
            return [type("R", (), {"boxes": [], "speed": None})()]

    be = make_backend("yolo26l_pt16n")
    be.model = M()
    be.detect(np.zeros((600, 800, 3), np.uint8))
    assert seen["imgsz"] == (608, 800) and seen["half"] is True
    be = make_backend("yolo26l")
    be.model = M()
    seen.clear()
    be.detect(np.zeros((600, 800, 3), np.uint8))
    assert "imgsz" not in seen
