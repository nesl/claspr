import os

import yaml

from runners.sd.build import ROOT, load_cfg
from runners.sd.emergency_table import live_table
from runners.sd.network import NetworkState
from runners.sd.policies import make_policy

CFG = load_cfg()
NCFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))


def net(n):
    return NetworkState.from_config(n, NCFG, os.path.join(ROOT, "configs"))


def test_terms_add_up():
    t = live_table(CFG)
    e = t.expected_brake_ms("yolo11m", "device_orin", net("wifi"))
    assert abs(e["t_brake_ms"] - (e["service_net_ms"] + e["k_wait_ms"] + e["miss_wait_ms"] + e["phantom_ms"])) < 1e-9
    assert e["i90_ms"] == 100.0 and e["k_wait_ms"] == 100.0       # k=2 -> one extra interval
    e5 = t.expected_brake_ms("yolo11m", "edge_a6000", net("5g"))
    ew = t.expected_brake_ms("yolo11m", "edge_a6000", net("wifi"))
    assert e5["service_net_ms"] > ew["service_net_ms"]            # RTT p90 only on remote placements
    assert t.expected_brake_ms("yolo11m", "device_orin", net("5g"))["service_net_ms"] == t.expected_brake_ms("yolo11m", "device_orin", net("wifi"))["service_net_ms"]


def test_rule_picks_fastest_when_reliability_equal():
    t = live_table(CFG)
    for n in ("wifi", "5g"):
        c = t.compute_emergency(net(n), 250)
        assert (c.rung, c.placement) == ("yolo11m", "device_orin") and c.source == "emergency_rule"


def test_reliability_penalty_changes_choice():
    t = live_table(CFG)
    t.d["emergency_range_m"] = 120.0          # beyond r50 of yolo11m/x (90/100 m): their per-frame rate drops to the whole-range rate
    c = t.compute_emergency(net("wifi"), 250)
    assert c.rung == "yoloworld" and c.placement == "edge_a6000"
    t.d["emergency_range_m"] = 60.0
    t.d["phantom_rate"] = {"yolo11m": 1.0}   # a phantom-prone rung is penalised by phantom_weight_ms
    assert t.compute_emergency(net("wifi"), 250).rung != "yolo11m"


def test_deadline_restricts_then_falls_back():
    t = live_table(CFG)
    t.d["emergency_range_m"] = 120.0
    c = t.compute_emergency(net("wifi"), 40)          # only the Orin rung meets 40 ms
    assert (c.rung, c.placement, c.feasible) == ("yolo11m", "device_orin", True)
    c = t.compute_emergency(net("wifi"), 1)           # nothing meets 1 ms: fall back to min T overall, flagged infeasible
    assert c.feasible is False and c.source == "emergency_rule"


def test_policies():
    t = live_table(CFG)
    assert make_policy("arbiter_v0", CFG).choose(t, "EMERGENCY", net("wifi"), 250).rung == "yoloworld"
    assert make_policy("arbiter", CFG).choose(t, "EMERGENCY", net("wifi"), 250).rung == "yolo11m"
    # other phases unchanged
    a = make_policy("arbiter", CFG).choose(t, "SURVEIL", net("wifi"), 1000)
    b = make_policy("arbiter_v0", CFG).choose(t, "SURVEIL", net("wifi"), 1000)
    assert (a.rung, a.placement) == (b.rung, b.placement)
