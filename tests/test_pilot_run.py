"""The pilot runner on a fake CARLA with fake arms: files, decisions, AoI, pacing, paired runs, errors."""
import csv
import json
import os

import numpy as np
import pytest

from pilots import run as R
from scenarios import b2
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def go(tmp_path, arm_name, variant="stop", seed=1, arm=None, pace="fast"):
    ctx = fc.make_ctx(seed)
    d = R.run_dir(str(tmp_path), "b2", arm_name, variant, seed)
    res = R.run_one(ctx, b2, arm or R.make_arm(arm_name), arm_name, variant, seed, d, pace=pace, vers={"test": "1"}, argv=["x"])
    return d, res, ctx


def table(path):
    return list(csv.DictReader(open(path)))


def test_a_run_writes_the_four_files_under_the_documented_path(carla, tmp_path):
    d, res, _ = go(tmp_path, "fake:GO")
    assert d.endswith(os.path.join("b2", "fake:GO", "stop", "s1"))
    assert sorted(os.listdir(d)) == ["decisions.csv", "gt.csv", "manifest.json", "outcome.json"]
    out = json.load(open(os.path.join(d, "outcome.json")))
    assert out["outcome"] == "passed" and out["seed"] == 1 and out["variant"] == "stop" and out["arm"] == "fake:GO"
    assert out["versions"] == {"test": "1"} and out["metrics"]["stop_compliant"] is False       # GO through a STOP signal
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    assert manifest["pilot"] == "B2" and manifest["versions"] == {"test": "1"} and "stop_line_m" in manifest["params"]
    gt = table(os.path.join(d, "gt.csv"))
    assert int(gt[-1]["tick"]) == len(gt) - 1 and {"t_sim", "ego_speed", "officer_pose", "variant"} <= set(gt[0])


class Scripted(R.FakeArm):
    """GO until sim time ``t`` has passed, then BRAKE: a stand-in for an arm that reacts to the officer."""

    def __init__(self, t):
        super().__init__("GO")
        self.t = t

    def on_frame(self, cam, t_capture, rgb):
        self.action = "BRAKE" if t_capture >= self.t else "GO"
        super().on_frame(cam, t_capture, rgb)


def test_decisions_carry_capture_apply_and_aoi_in_sim_time(carla, tmp_path):
    d, res, ctx = go(tmp_path, "scripted", arm=Scripted(7.0))      # the pose starts near 6 s (3 s TTC at 100 m, 40 km/h)
    rows = table(os.path.join(d, "decisions.csv"))
    assert list(rows[0]) == R.DECISION_FIELDS and rows and rows[-1]["action"] == "BRAKE" and rows[0]["action"] == "GO"
    for r in rows:
        assert float(r["aoi_s"]) == pytest.approx(float(r["t_apply_sim"]) - float(r["t_capture_sim"]))
        assert float(r["aoi_s"]) >= 0 and float(r["t_output_wall"]) >= float(r["t_input_wall"])
    assert float(rows[0]["t_capture_sim"]) == pytest.approx(0.1)                    # the first 10 Hz frame, at the second tick
    assert res["outcome"] == "stopped" and res["metrics"]["stop_compliant"] is True and res["metrics"]["decision_time_s"] is not None
    assert res["metrics"]["stop_distance_to_officer_m"] > 0


def test_a_slow_arm_applies_its_decisions_later_in_sim_time(carla, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "DT", 0.001)                                              # realtime pacing at 1 ms a tick
    fast = table(os.path.join(go(tmp_path, "fake:GO:0", pace="realtime")[0], "decisions.csv"))
    slow = table(os.path.join(go(tmp_path, "fake:GO:0.02", pace="realtime")[0], "decisions.csv"))   # 20 wall ms = 20 ticks
    assert float(slow[0]["t_apply_sim"]) - float(fast[0]["t_apply_sim"]) >= 0.5
    assert float(slow[0]["aoi_s"]) > float(fast[0]["aoi_s"])


def test_paired_variants_of_a_seed_have_the_same_scene(carla, tmp_path):
    a, b = go(tmp_path, "fake:GO", "stop")[0], go(tmp_path, "fake:GO", "wave")[0]
    pa, pb = (json.load(open(os.path.join(d, "manifest.json")))["params"] for d in (a, b))
    assert pa == pb
    assert json.load(open(os.path.join(a, "outcome.json")))["variant"] != json.load(open(os.path.join(b, "outcome.json")))["variant"]


def test_the_cli_helpers_and_the_fake_arm(carla):
    assert R.seeds("1-3") == [1, 2, 3] and R.seeds("2,5") == [2, 5] and R.seeds("4") == [4]
    arm = R.make_arm("fake:SLOW:0.5")
    assert isinstance(arm, R.FakeArm) and arm.latency_s == 0.5 and arm.action == "SLOW"
    proxy = R.make_arm("fm9b", "10.0.0.1", 5601)                                      # an ArmProxy; it connects at reset()
    assert (proxy.name, proxy.host, proxy.port) == ("fm9b", "10.0.0.1", 5601)
    image = type("I", (), {"raw_data": bytes(range(16)), "width": 2, "height": 2, "timestamp": 1.0})()
    assert R.to_bgr(image).shape == (2, 2, 3) and R.to_bgr(image)[0, 0].tolist() == [0, 1, 2]
    assert R.run_dir("/r", "b2", "det", "stop", 3) == "/r/b2/det/stop/s3"


def test_save_frames_writes_lossless_webp_files(carla, tmp_path):
    cv2 = pytest.importorskip("cv2")
    ctx = fc.make_ctx(1)
    d = R.run_dir(str(tmp_path), "b2", "fake:GO", "stop", 1)
    R.run_one(ctx, b2, R.make_arm("fake:GO"), "fake:GO", "stop", 1, d, save_frames=True)
    frames = os.listdir(os.path.join(d, "frames"))
    assert frames and all(f.startswith("front_") and f.endswith(".webp") for f in frames)


def test_an_arm_that_brakes_before_the_signal_stops_early_and_is_reported(carla, tmp_path):
    d, res, _ = go(tmp_path, "fake:BRAKE")
    assert res["outcome"] == "stopped" and res["metrics"]["onset"] is False and res["metrics"]["stopped_before_onset"] is True
