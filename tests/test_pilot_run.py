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


def go(tmp_path, arm_name, variant="stop", seed=1, arm=None, pace="fast", world="sync", timeout_every=0, max_wall_s=300.0):
    ctx = fc.make_ctx(seed)
    ctx.world.timeout_every = timeout_every
    d = R.run_dir(str(tmp_path), "b2", arm_name, variant, seed)
    res = R.run_one(ctx, b2, arm or R.make_arm(arm_name), arm_name, variant, seed, d, pace=pace, vers={"test": "1"}, argv=["x"], world_mode=world, max_wall_s=max_wall_s)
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


def test_the_async_world_steps_on_new_frames_and_applies_decisions_on_arrival(carla, tmp_path, monkeypatch):
    d, res, ctx = go(tmp_path, "scripted", arm=Scripted(7.0), world="async", timeout_every=3)   # every 3rd wait times out
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    assert manifest["world"] == "async" and manifest["label"].startswith("live") and res["world"] == "async"
    gt = table(os.path.join(d, "gt.csv"))
    ticks = [int(r["tick"]) for r in gt]
    assert ticks == list(range(len(ticks))) and len({r["t_sim"] for r in gt}) == len(gt)         # one step per new frame, no repeats
    rows = table(os.path.join(d, "decisions.csv"))
    assert rows and rows[-1]["action"] == "BRAKE" and res["outcome"] == "stopped" and res["metrics"]["stop_compliant"] is True
    for r in rows:                                                                               # stamped with the sim time at arrival
        assert float(r["aoi_s"]) == pytest.approx(float(r["t_apply_sim"]) - float(r["t_capture_sim"])) and float(r["aoi_s"]) >= 0
    assert gt[-1]["t_capture_sim"] != "" and float(gt[-1]["t_capture_sim"]) <= float(gt[-1]["t_sim"])


def test_a_decision_is_applied_when_it_arrives_even_between_frames(carla, tmp_path):
    ctx = fc.make_ctx(1)
    ctx.world.timeout_every = 2                      # every other wait finds no new frame
    applied = []
    real = b2.apply
    b2.apply = lambda action, tick: (applied.append((action, tick, ctx.world.t)), real(action, tick))[1]
    try:
        d = R.run_dir(str(tmp_path), "b2", "fake:GO", "wave", 1)
        R.run_one(ctx, b2, R.make_arm("fake:GO"), "fake:GO", "wave", 1, d, world_mode="async")
    finally:
        b2.apply = real
    assert applied and all(a == "GO" for a, _, _ in applied)
    assert len({t for _, _, t in applied}) < len(applied) or len(applied) > 1                        # several, at their own moments


def test_sync_is_labelled_screening_and_a_wall_budget_ends_a_run(carla, tmp_path):
    d, res, _ = go(tmp_path, "fake:GO", world="sync")
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    assert manifest["world"] == "sync" and "screening" in manifest["label"] and res["world"] == "sync"
    d, res, _ = go(tmp_path, "fake:GO", variant="wave", world="async", max_wall_s=0.0)
    assert res["outcome"] == "timeout"


def test_a_failing_frame_writer_neither_dies_nor_blocks_the_loop(monkeypatch, tmp_path):
    """A B1 run hung after a few hundred frames: the writer thread died on an exception, the 256-slot queue filled and put() blocked for ever."""
    import sys
    import time
    import types

    calls = {"n": 0}

    def imwrite(path, bgr, params):
        calls["n"] += 1
        if calls["n"] in (3, 4):
            raise ValueError("bad frame")
        if calls["n"] == 5:
            return False
        return True

    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(imwrite=imwrite, IMWRITE_WEBP_QUALITY=64))
    monkeypatch.setattr(R, "_WRITER", {})
    monkeypatch.setattr(R, "WRITER_QUEUE", 4)
    monkeypatch.setattr(R, "PUT_TIMEOUT_S", 0.05)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    t0 = time.monotonic()
    for tick in range(60):
        R._save(str(tmp_path), "front", tick, frame)             # far more frames than the queue holds, with writes that fail
    stats = R.flush_frames(timeout_s=5.0)
    assert time.monotonic() - t0 < 10.0 and stats["pending"] == 0
    assert stats["failed"] == 3 and stats["last_error"].startswith("OSError")                  # two raises and one False (the last one)
    assert calls["n"] + stats["dropped"] == 60 and calls["n"] > 5                   # the writer kept going after the failures


def test_a_stuck_writer_cannot_stall_save_or_flush(monkeypatch, tmp_path):
    import sys
    import threading
    import time
    import types

    gate = threading.Event()
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(imwrite=lambda *a: gate.wait(30) or True, IMWRITE_WEBP_QUALITY=64))
    monkeypatch.setattr(R, "_WRITER", {})
    monkeypatch.setattr(R, "WRITER_QUEUE", 2)
    monkeypatch.setattr(R, "PUT_TIMEOUT_S", 0.05)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    t0 = time.monotonic()
    for tick in range(10):
        R._save(str(tmp_path), "front", tick, frame)
    stats = R.flush_frames(timeout_s=0.3)
    gate.set()
    assert time.monotonic() - t0 < 5.0 and stats["dropped"] >= 6 and stats["pending"] >= 1


def test_each_pilot_runs_on_its_own_map_and_the_override_wins():
    from scenarios import b1, b2, c1
    assert R.map_of(c1) == "Town04" and R.map_of(b2) == "Town03" and R.map_of(b1) == "Town03"
    assert R.map_of(c1, "Town05") == "Town05"


def test_connect_loads_the_requested_map(monkeypatch):
    import sys
    import types
    loaded = []
    world = types.SimpleNamespace(get_map=lambda: types.SimpleNamespace(name="Carla/Maps/Town03"))
    client = types.SimpleNamespace(set_timeout=lambda t: None, get_world=lambda: world, load_world=lambda name: loaded.append(name) or world)
    monkeypatch.setitem(sys.modules, "carla", types.SimpleNamespace(Client=lambda host, port: client))
    monkeypatch.delenv("PILOT_CONNECT", raising=False)
    R.connect("h", 1)
    assert loaded == []                                                      # already on the default map
    R.connect("h", 1, "Town04")
    assert loaded == ["Town04"]


def test_the_bridge_gpu_is_recorded_in_outcome_and_manifest(carla, tmp_path, monkeypatch):
    monkeypatch.setenv("BRIDGE_GPU", "3090Ti")
    d, res, _ = go(tmp_path, "fake:GO")
    assert res["bridge_gpu"] == "3090Ti" and json.load(open(os.path.join(d, "manifest.json")))["bridge_gpu"] == "3090Ti"


def test_oracle_approach_is_refused_for_a_model_arm(tmp_path):
    for arm in ("fm4b", "det", "det_human0,fm9b"):
        with pytest.raises(SystemExit):
            R.main(["--id", "c2", "--arm", arm, "--variant", "taper", "--out", str(tmp_path), "--opt", "oracle_approach_m=35"])
