"""Per-call output saving of the VLA harnesses, and the rect engine builder for YOLO-World (fakes only)."""
import sys
import types

import numpy as np
import pytest

from runners.fm import backends as B
from runners.fm import backends_vla as V


class Tensor:
    """Enough of a torch tensor for _array: .float().cpu().numpy()."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def test_the_saver_names_files_by_call_and_saves_nothing_without_a_directory(tmp_path, monkeypatch):
    saver = V.OutputSaver("NOT_SET_ANYWHERE", str(tmp_path / "o"))
    saver.save(traj=np.ones((2, 3)), scores=np.zeros(4))
    saver.save(traj=np.full((2, 3), 2.0))
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["scores_00000.npy", "traj_00000.npy", "traj_00001.npy"]
    assert np.load(tmp_path / "o" / "traj_00001.npy")[0, 0] == 2.0
    off = V.OutputSaver("NOT_SET_ANYWHERE")
    off.save(traj=np.ones(2))
    assert off.dir is None and off.calls == 1
    monkeypatch.setenv("SOME_OUT", str(tmp_path / "env"))
    V.OutputSaver("SOME_OUT").save(traj=np.ones(1))
    assert (tmp_path / "env" / "traj_00000.npy").exists()


def test_simlingo_saves_its_waypoints_and_route(tmp_path):
    be = V.SimLingoBackend(out_dir=str(tmp_path))
    be.pred = types.SimpleNamespace(predict=lambda img, speed, tp: {
        "route": np.arange(40.0).reshape(20, 2), "speed_wps": np.ones((20, 2)), "prep_ms": 1.0, "model_ms": 2.0})
    dets, timing = be.detect(np.zeros((600, 800, 3), np.uint8))
    assert dets == [] and timing == {"preprocess_ms": 1.0, "model_ms": 2.0, "postprocess_ms": 0.0}
    assert np.load(tmp_path / "traj_00000.npy").shape == (20, 2) and np.load(tmp_path / "route_00000.npy")[1, 0] == 2.0


def test_epona_saves_the_plan_and_its_times(tmp_path):
    from runners.wam.epona_plan import PlanResult
    be = V.EponaBackend(out_dir=str(tmp_path))
    be.window = __import__("collections").deque(maxlen=10)
    be.planner = types.SimpleNamespace(plan=lambda frames, rel, yaw: PlanResult(
        np.ones((15, 3)), 0.2 * np.arange(1, 16), {"total": 10.0, "preprocess": 4.0}))
    _, timing = be.detect(np.zeros((8, 8, 3), np.uint8))
    assert timing["model_ms"] == 6.0 and np.load(tmp_path / "traj_00000.npy").shape == (15, 3)
    assert np.load(tmp_path / "times_00000.npy")[-1] == pytest.approx(3.0)


def test_alpamayo_results_become_traj_and_rot():
    xyz, rot = Tensor(np.zeros((1, 1, 64, 3))), Tensor(np.zeros((1, 1, 64, 3, 3)))
    got = V.alpamayo_arrays((xyz, rot, {"cot": "text"}))
    assert set(got) == {"traj", "rot"} and got["traj"].shape == (1, 1, 64, 3) and got["rot"].shape == (1, 1, 64, 3, 3)
    assert set(V.alpamayo_arrays((xyz, None, {}))) == {"traj"} and set(V.alpamayo_arrays(xyz)) == {"traj"}


def test_yolo_world_has_a_stem_and_is_exported_with_its_vocabulary(monkeypatch):
    from runners import trt_build
    assert B.make_backend("yolov8s-worldv2").stem == "yolov8s-worldv2"
    made = []

    class FakeWorld:
        def __init__(self, path, **kw):
            made.append(("world", path))

        def set_classes(self, names):
            made.append(("classes", list(names)))

    class FakeYolo:
        def __init__(self, path, **kw):
            made.append(("yolo", path))

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYolo, YOLOWorld=FakeWorld))
    trt_build.open_for_export(B.make_backend("yolov8s-worldv2"), "/m/rect/yolov8s-worldv2.pt")
    trt_build.open_for_export(B.make_backend("yolo26m"), "/m/rect/yolo26m.pt")
    assert made == [("world", "/m/rect/yolov8s-worldv2.pt"), ("classes", B.SB_CLASSES), ("yolo", "/m/rect/yolo26m.pt")]
