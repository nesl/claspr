import json
import os

import numpy as np
import pytest

from runners.sd import scoring
from runners.sd.build import load_cfg
from runners.sd.netsched import NetEmulator, NetObserver, NetSchedule
from runners.sd.network import NetworkState
from runners.sd.screen import select_best, summarise, write_selection
from runners.sd.policies import BestSingleStaticPolicy, make_policy, uses_orin


def tick(t, **k):
    d = {"sim_time": t, "stage": "follow", "gap_m": "", "gap_obstacle_m": "", "det_any": "0", "target_dist_m": "", "tgt_speed": "6", "ego_speed": "0"}
    d.update({a: str(b) for a, b in k.items()})
    return d


# ---- scoring -------------------------------------------------------------------------------------
def test_emergency_time_to_brake_uses_reveal_gap():
    ticks = [tick(i * 0.1, stage="cruise", gap_obstacle_m=70 - 2.4 * i) for i in range(20)]
    s = scoring.emergency_scores(ticks, {"t": 1.2}, reveal_gap_m=50)
    first = next(t for t in ticks if float(t["gap_obstacle_m"]) <= 50)
    assert s["time_to_brake_s"] == pytest.approx(1.2 - float(first["sim_time"]))
    assert scoring.emergency_scores(ticks, None, 50)["time_to_brake_s"] is None


def test_surveil_first_detection_distance():
    ticks = [tick(0, stage="creep", target_dist_m=80, det_any=0), tick(1, stage="station", target_dist_m=40, det_any=1, ego_speed=0),
             tick(2, stage="station", target_dist_m=30, det_any=1)]
    s = scoring.surveil_scores(ticks)
    assert s["surveil_det_dist_m"] == 40 and s["surveil_warn_s"] == pytest.approx(40 / 6.0)
    # target never detected: distance 0 (not None) when the column exists
    assert scoring.surveil_scores([tick(0, stage="station", target_dist_m=50, det_any=0)])["surveil_det_dist_m"] == 0.0


def test_follow_rms_and_jitter():
    g = [15.0 + (1.0 if i % 2 else -1.0) for i in range(100)]
    ticks = [tick(i * 0.1, gap_m=g[i]) for i in range(100)]
    s = scoring.follow_scores(ticks, settle_s=1.0)
    assert s["follow_gap_rms_m"] == pytest.approx(1.0) and s["follow_gap_jitter"] == pytest.approx(2.0, rel=0.05)
    flat = [tick(i * 0.1, gap_m=15.0) for i in range(100)]
    assert scoring.follow_scores(flat, 1.0)["follow_gap_rms_m"] == 0.0


def test_best_per_phase_and_conflict():
    t = {"a": {"follow_gap_rms_m": 1.0, "time_to_brake_s": 0.2, "surveil_det_dist_m": 30},
         "b": {"follow_gap_rms_m": 2.0, "time_to_brake_s": 0.3, "surveil_det_dist_m": 40}}
    b = scoring.best_per_phase(t)
    assert b == {"FOLLOW": "a", "EMERGENCY": "a", "SURVEIL": "b"} and scoring.has_conflict(b)
    t["a"]["surveil_det_dist_m"] = 50
    assert not scoring.has_conflict(scoring.best_per_phase(t))


def test_conflict_on_measured_profiles():
    from runners.sd.conflict_check import main
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        v = main()
    assert all(c for _, _, c in v)       # no single (rung, placement) wins all three phases on wifi and 5g


# ---- network schedule ----------------------------------------------------------------------------
def test_schedule_follows_stages():
    s = NetSchedule()
    assert s.update("follow", 0.0) == "wifi" and s.update("cruise", 12.0) == "5g" and s.update("brake", 13.0) == "5g"
    assert s.update("wait", 15.0) == "wifi" and s.update("creep", 20.0) == "wifi"
    assert [n for _, n in s.history] == ["wifi", "5g", "wifi"]
    st = NetSchedule([{"from": "start", "net": "a"}, {"from": "t:5", "net": "b"}])
    assert st.update("x", 1) == "a" and st.update("x", 5.1) == "b"


def test_emulator_uses_active_profile_trace():
    e = NetEmulator({"wifi": [10.0], "5g": [50.0]}, NetSchedule(), seed=0)
    e.update("follow", 0)
    assert e.sample() == 10.0
    e.update("cruise", 1)
    assert e.sample() == 50.0


def test_observer_lags_and_is_not_an_oracle():
    nominal = NetworkState("wifi", 20.0, 24.0)
    profs = {"wifi": nominal, "5g": NetworkState("5g", 29.0, 54.0)}
    ob = NetObserver(nominal, profs, lag_s=0.5, window_s=3.0)
    assert ob.state(0.0) == nominal                         # nothing seen yet: nominal
    for i in range(10):
        ob.observe_rtt(10.0 + i * 0.1, 40.0)                # the link degrades at t=10
    assert ob.state(10.3).rtt_p50_ms == 20.0                # not visible before t+lag
    st = ob.state(11.5)
    assert st.rtt_p50_ms == pytest.approx(40.0) and st.name == "5g"
    assert ob.state(20.0).rtt_p50_ms == 20.0                # old samples leave the window: back to nominal when nothing is seen


def test_dynamic_loop_fake(tmp_path):
    from runners.sd import run_batch
    from types import SimpleNamespace
    cfg = load_cfg(scene="conflict_v1", extra_infra=True)
    a = SimpleNamespace(live=False, fake=True, framing="jpeg", summaries=None, no_device=False, no_timed=True, lock_per_episode=False,
                        orin_lock=False, orin_service=False, sched_prio=None, trigger="time_window_rate", carla_host="", carla_port=0,
                        orin_host="", net="dynamic")
    sel = {"choice": {"dynamic": {"rung": "yolo11x", "placement": "edge_a6000"}}}
    m, rid = run_batch.run_episode(cfg, a, None, str(tmp_path), 0, "arbiter", 1, net="dynamic")
    import csv
    ticks = list(csv.DictReader(open(os.path.join(str(tmp_path), rid, "ticks.csv"))))
    assert [r["net_profile"] for r in ticks][0] == "wifi" and "5g" in {r["net_profile"] for r in ticks}
    assert float(ticks[0]["rtt_obs_p50"]) > 0
    assert "surveil_det_dist_m" in m and "uplink_bytes_remote" in m


# ---- screen / best_single_static -----------------------------------------------------------------
def row(rung, pl, net, coll, ttc, ttb=0.3, up=1e6):
    return {"rung": rung, "placement": pl, "net": net, "collided": coll, "min_ttc_obstacle_s": ttc, "time_to_brake_s": ttb, "uplink_bytes_remote": up}


def test_selection_collisions_then_ttc_then_ties():
    rows = [row("a", "edge", "wifi", 1, 0.5), row("b", "edge", "wifi", 0, 0.8), row("c", "orin", "wifi", 0, 1.2),
            row("a", "edge", "5g", 0, 1.0), row("b", "edge", "5g", 0, 1.0, ttb=0.2), row("c", "orin", "5g", 0, 1.0, ttb=0.2, up=5e5),
            row("a", "edge", "dynamic", 0, 1.0, up=1e6), row("b", "edge", "dynamic", 0, 1.0, up=1e6)]
    sel = select_best(summarise(rows))
    assert sel["wifi"]["rung"] == "c"                               # no collision, best TTC
    assert (sel["5g"]["rung"], sel["5g"]["placement"]) == ("c", "orin")   # ties on collisions/TTC/ttb: fewer uplink bytes
    assert sel["dynamic"]["rung"] == "a"                            # full tie: name order


def test_policy_from_selection(tmp_path):
    cfg = load_cfg()
    sel = write_selection(str(tmp_path / "s.json"), [row("yolo11m", "device_orin", "wifi", 0, 1.0), row("yolo11x", "edge_a6000", "wifi", 1, 1.0)],
                          {"scene": "x"})
    p = make_policy("best_single_static", cfg, condition="wifi", selection=sel)
    assert isinstance(p, BestSingleStaticPolicy) and (p.rung, p.placement) == ("yolo11m", "device_orin")
    assert uses_orin("best_single_static", cfg, "wifi", selection=sel)
    assert not uses_orin("always_edge", cfg) and uses_orin("fixed:yolo11m@device_orin", cfg)
    assert make_policy("fixed:yolo11x@edge_a6000", cfg).rung == "yolo11x"


# ---- resources / energy --------------------------------------------------------------------------
def test_orin_energy_above_idle(tmp_path):
    from runners.sd import orin_energy
    lines = []
    for sec in range(10, 15):
        for k in range(3):      # three samples per second
            lines.append("12-15-2026 14:00:%02d RAM 1/2MB VDD_GPU_SOC 6000mW/6000mW VDD_CPU_CV 1600mW/1600mW VIN_SYS_5V0 3600mW/3600mW\n" % sec)
    p = tmp_path / "t.tegra"
    p.write_text("".join(lines))
    import datetime as dt
    t0 = dt.datetime(2026, 12, 15, 14, 0, 10).timestamp()
    e = orin_energy.episode_energy(str(p), t0, t0 + 4, idle=9600.0)
    assert e["n_seconds"] == 5 and e["orin_energy_j"] == pytest.approx(5 * (11.2 - 9.6)) and e["orin_mean_w"] == pytest.approx(11.2)
    assert orin_energy.episode_energy(str(p), t0 + 100, t0 + 110, idle=9600.0) is None


def test_backend_counters_and_collect():
    from runners.sd.backends import TcpBackend
    from runners.sd.resources import collect
    from types import SimpleNamespace
    b = TcpBackend("yolo11m@edge_a6000")
    b.res.update({"n_req": 3, "bytes_up": 3000, "bytes_down": 300, "server_ms": 30.0})
    o = TcpBackend("yolo11m@device_orin")
    o.res.update({"n_req": 2, "bytes_up": 2000, "bytes_down": 200, "server_ms": 40.0})
    mgr = SimpleNamespace(slots={"yolo11m@edge_a6000": SimpleNamespace(backend=b), "yolo11m@device_orin": SimpleNamespace(backend=o)})
    table = SimpleNamespace(placements={"edge_a6000": SimpleNamespace(link="remote"), "device_orin": SimpleNamespace(link="local")})
    r = collect(mgr, table)
    assert r["uplink_bytes_remote"] == 3000 and r["edge_gpu_s"] == pytest.approx(0.03) and r["orin_busy_s"] == pytest.approx(0.04) and r["lan_bytes_orin"] == 2000


def test_old_scene_unchanged():
    c = load_cfg()
    assert "scene_flags" not in c and c["phases"][2]["target"]["blueprint"] == "vehicle.audi.a2"
