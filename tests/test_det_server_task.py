import sys
import types

import pytest

from runners.sc import orin_det_server


class Stop(Exception):
    pass


@pytest.mark.parametrize("weights,task", [("yoloe-26m-seg-baked.engine", "segment"), ("yolo26m_fp16.engine", "detect")])
def test_the_det_server_loads_segmentation_engines_as_segment(monkeypatch, weights, task):
    seen = []

    def fake_yolo(path, task):
        seen.append(task)
        raise Stop

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=fake_yolo))
    monkeypatch.setattr(sys, "argv", ["det", "--weights", "/models/" + weights])
    with pytest.raises(Stop):
        orin_det_server.main()
    assert seen == [task]
