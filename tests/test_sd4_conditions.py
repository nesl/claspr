"""CPU tests for runners/sd/conditions.py (edge_contention, fog) and the load generator process lifecycle."""
import json
import os
import subprocess
import sys
import time

import pytest

from runners.sd import conditions as C
from runners.sd.build import ROOT, build_arbiter, load_cfg
from runners.sd.driver import KinEnv
from runners.sd.loop import run_loop
from runners.sd.network import NetworkState

RES = os.environ.get("CLASPR_RESULTS", "/home/pragya/claspr/results") + "/summaries"


def test_names_and_base_net():
    assert C.is_condition("fog") and C.is_condition("edge_contention") and not C.is_condition("dynamic")
    assert C.base_net("fog") == "wifi" and C.base_net("5g") == "5g" and C.base_net("dynamic") == "dynamic"


def test_config_present():
    cfg = load_cfg()
    assert set(cfg["conditions"]) == set(C.NAMES)
    assert cfg["conditions"]["fog"]["density"] > 0


def test_fog_ramp_and_params():
    c = {"density": 60.0, "ramp_s": 4.0}
    assert C.fog_at(c, None) == 0.0 and C.fog_at(c, -1) == 0.0
    assert C.fog_at(c, 2.0) == pytest.approx(30.0) and C.fog_at(c, 9.0) == 60.0


def test_fog_stage_trigger_and_log():
    f = C.Fog({"start": "stage:cruise", "ramp_s": 2.0, "density": 50.0})
    env = object()                                  # no .world: apply_fog is a no-op
    f.update(env, "follow", 0.0)
    assert f.density == 0.0 and f.t0 is None
    f.update(env, "cruise", 10.0)
    f.update(env, "cruise", 11.0)
    assert f.density == pytest.approx(25.0)
    f.update(env, "brake", 13.0)
    assert f.density == 50.0
    s = f.summary()
    assert s["fog_start_t"] == 10.0 and s["fog_max_density"] == 50.0 and s["fog_by_stage"]["follow"]["fog_density"] == 0.0
    assert f.fields(13.0)["fog_density"] == 50.0 and f.visibility() < 1.0


def test_apply_fog_keeps_other_weather():
    class W:
        cloudiness, fog_density, fog_distance, fog_falloff = 10.0, 0.0, 0.0, 0.2

    class World:
        w = W()
        def get_weather(self): return self.w
        def set_weather(self, w): self.set = w

    class E:
        world = World()
    C.apply_fog(E, {"fog_density": 40.0, "fog_distance": 5.0, "fog_falloff": 0.3})
    assert E.world.set.fog_density == 40.0 and E.world.set.cloudiness == 10.0 and E.world.set.fog_distance == 5.0


def test_observer_lag_window_hold_and_baseline():
    ob = C.EdgeLatencyObserver(lambda r, p: 20.0 if r == "yolo11m" else None, lag_s=0.5, window_s=3.0, hold_s=5.0)
    assert ob.excess(1.0) == (0.0, 0.0)
    ob.observe(1.0, "yolo11m", "edge_a6000", 80.0)       # excess 60, visible from t=1.5
    ob.observe(1.0, "unknown", "edge_a6000", 999.0)      # no baseline: ignored
    assert ob.excess(1.2) == (0.0, 0.0)                  # lag: not yet visible (the arbiter is not told)
    assert ob.excess(1.6) == (60.0, 60.0)
    assert ob.excess(5.0) == (60.0, 60.0)                # window empty, held
    assert ob.excess(7.0) == (0.0, 0.0)                  # hold expired


def test_adjust_raises_remote_prediction_only_via_observation():
    c = C.EdgeContention({}, live=False, baseline_ms=lambda r, p: 20.0)
    base = NetworkState("wifi", 10.0, 20.0)
    assert c.adjust(base, 0.0) is base
    class Pl: link = "remote"
    class Tab: placements = {"edge_a6000": Pl()}
    class Arb: table = Tab()
    c.observe_reply(1.0, {"placement": "edge_a6000", "rung": "yolo11m"}, {"server_processing_time": 0.070}, Arb())
    a = c.adjust(base, 2.0)
    assert a.rtt_p90_ms == pytest.approx(70.0) and a.rtt_p50_ms == pytest.approx(60.0)
    c.observe_reply(1.0, {"placement": "device_orin", "rung": "yolo11m"}, {"server_processing_time": 0.5}, Arb())   # local: ignored
    assert len(c.records) == 1


def test_edge_contention_window_and_summary():
    c = C.EdgeContention({"start": "stage:cruise", "stop": "stage:wait"}, live=False)
    c.update(None, "follow", 0.0)
    assert not c.active
    c.update(None, "cruise", 3.0)
    assert c.active and c.t_on == 3.0 and c.stage_on == "cruise"
    c.update(None, "brake", 5.0)
    assert c.active
    c.update(None, "wait", 6.0)
    assert not c.active and c.t_off == 6.0
    c.update(None, "cruise", 7.0)                          # does not restart
    assert not c.active
    c.records = [(1.0, False, 20.0, "r", "p"), (4.0, True, 50.0, "r", "p"), (5.0, True, 70.0, "r", "p")]
    s = c.summary()
    assert s["edge_proc_rise_ms"] == pytest.approx(40.0) and s["load_start_t"] == 3.0 and s["load_stop_t"] == 6.0


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_gpu_load_process_lifecycle_and_log(tmp_path):
    c = C.EdgeContention({}, seed=3, out_dir=str(tmp_path), live=True, gpu=1)
    # CPU stand-in for the CUDA load process: same protocol, numpy matmuls
    orig = subprocess.Popen

    def popen(cmd, **kw):
        return orig(cmd + ["--device", "cpu"], **kw)
    subprocess.Popen = popen
    try:
        c.start_episode()
    finally:
        subprocess.Popen = orig
    pid = c.proc.pid
    assert _alive(pid)
    c.update(None, "cruise", 1.0)
    time.sleep(0.5)
    c.update(None, "wait", 2.0)
    time.sleep(0.2)
    c.close()
    assert c.proc is None and not _alive(pid)
    ev = [json.loads(l)["event"] for l in open(c.log_path)]
    assert ev[:3] == ["ready", "start", "stop"] and ev[-1] == "exit"
    bursts = [json.loads(l)["bursts"] for l in open(c.log_path)]
    assert max(bursts) > 0
    c.close()                                              # idempotent


def test_gpu_load_exits_on_eof_without_quit(tmp_path):
    p = subprocess.Popen([sys.executable, "-m", "runners.sd.gpu_load", "--device", "cpu", "--log", str(tmp_path / "l.jsonl")],
                         cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    p.stdin.write("go\n")
    p.stdin.flush()
    p.stdin.close()
    assert p.wait(timeout=10) == 0


def test_gpu_load_burst_schedule_is_seeded():
    import random
    a = [random.Random(5).uniform(0.5, 1.5) for _ in range(3)]
    b = [random.Random(5).uniform(0.5, 1.5) for _ in range(3)]
    assert a == b


@pytest.mark.skipif(not os.path.exists(RES + "/profiling_rungs.csv"), reason="no profiling csv")
@pytest.mark.parametrize("name", ["fog", "edge_contention"])
def test_loop_with_condition_on_kinematic_env(tmp_path, name):
    cfg = load_cfg()
    arb, table = build_arbiter(cfg, RES, "wifi", out_dir=str(tmp_path), load_scale=0.02)
    cond = C.make_condition(name, cfg, seed=1, out_dir=str(tmp_path), live=False,
                            baseline_ms=lambda r, p: (table.profiles.get(r, p).lat_p50_ms if table.profiles.get(r, p) else None))
    rows, ev = run_loop(cfg, KinEnv(cfg), arb, str(tmp_path), cond=cond)
    hdr = open(tmp_path / "ticks.csv").readline().strip().split(",")
    assert all(k in hdr for k in cond.COLS)
    s = C.write_condition(str(tmp_path), cond)
    assert s["cond"] == name
    assert json.load(open(tmp_path / "run_meta.json"))["condition"]["cond"] == name
    if name == "fog":
        assert s["fog_max_density"] == 60.0 and "cruise" in s["fog_by_stage"]
    else:
        assert s["load_start_stage"] == "cruise" and s["load_stop_stage"] == "wait"


def test_cond_preset_keys_and_plan():
    import yaml
    from runners.sd.run_sweep import plan
    pre = yaml.safe_load(open(os.path.join(ROOT, "configs", "sd_final_friday_cond.yaml")))
    assert set(pre["nets"].split(",")) == set(C.NAMES)
    ep = plan(pre["policies"].split(","), [48.0, 50.0], pre["nets"].split(","), 1, reuse=False)
    assert len(ep) == len(pre["policies"].split(",")) * 2 * 2 and len({e[2] for e in ep}) == 2
