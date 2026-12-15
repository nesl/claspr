"""Backend smoke tests on synthetic frames (CPU). Run with the claspr-det env:
   CUDA_VISIBLE_DEVICES= claspr-det/bin/python -m pytest -q tests/test_fm_backends.py
Skipped automatically when the detector libraries are not installed (claspr-core)."""
import json
import socket
import threading
import time

import numpy as np
import pytest

from runners.fm.backends import parse_boxes, make_backend
from runners.fm.server import is_hit
from runners.framing import pack, recv_msg, send_msg, unpack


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


def test_trigger_window():
    from runners.fm.trigger import Trigger
    t = Trigger("window", 3, 0.3)
    assert [t.update(True, x) for x in (0.0, 0.1, 0.35)] == [False, False, False]  # 0.0 expired
    assert t.update(True, 0.4)  # 0.1,0.35,0.4 within 0.3
    f = Trigger("frames", 3)
    assert [f.update(h, 0) for h in (1, 1, 0, 1, 1, 1)] == [False, False, False, False, False, True]
