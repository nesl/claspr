import os
from types import SimpleNamespace

import pytest

from runners.sd import empirical as E
from runners.sd.build import load_cfg
from runners.sd.network import NetworkState
from runners.sd.policies import ArbiterEmpPolicy, make_policy
from runners.sd.emergency_table import live_table


def runs(rung, pl, net, mph, lags, dists=None, braked=None):
    out = []
    for i, lg in enumerate(lags):
        b = lg is not None
        out.append({"run_id": "%s%s%s%s%d" % (rung, pl, net, mph, i), "rung": rung, "placement": pl, "network": net, "obstacle": "car", "mph": mph,
                    "k": 2, "rule": "k2w05_replay", "braked": int(b), "trigger_dist_m": (dists[i] if dists else 90.0) if b else None,
                    "first_det_m": 100.0, "lag_s": lg})
    return out


def table(rows):
    return E.EmpiricalTable(E.build_table(rows), shrink_n=3.0, min_n=3, decel=6.0, margin_m=3.0)


def test_build_table_counts_nobrake_as_failure():
    t = E.build_table(runs("a", "edge_a6000", "wifi", 40.0, [0.2, 0.2, 0.4, None]))
    r = t[0]
    assert r["n"] == 4 and r["n_braked"] == 3
    assert r["p_lag_le_20"] == pytest.approx(2 / 4) and r["p_lag_le_50"] == pytest.approx(3 / 4)
    assert r["p_before_50"] == pytest.approx(3 / 4)
    assert r["lag_mean_s"] == pytest.approx(0.8 / 3)


def test_only_replayed_rule_rows_enter_the_table():
    rows = runs("a", "edge_a6000", "wifi", 40.0, [0.2] * 3)
    rows.append(dict(rows[0], run_id="x", rule="logged", lag_s=0.9))
    assert E.build_table(rows)[0]["n"] == 3


def test_select_prefers_faster_choice_when_deadline_is_tight():
    rows = runs("fast", "device_orin", "wifi", 40.0, [0.2] * 6) + runs("slow", "edge_a6000", "wifi", 40.0, [0.5] * 6)
    rows += runs("fast", "device_orin", "wifi", 60.0, [0.2] * 6) + runs("slow", "edge_a6000", "wifi", 60.0, [0.5] * 6)
    T = table(rows)
    best, det = T.select([("fast", "device_orin"), ("slow", "edge_a6000")], "wifi", 24.0, 56.0)   # t_crit = (56-48-3)/24 = 0.21 s
    assert best == ("fast", "device_orin")
    # plenty of room: both succeed, tie -> lower mean lag
    best, det = T.select([("fast", "device_orin"), ("slow", "edge_a6000")], "wifi", 24.0, 120.0)
    assert best == ("fast", "device_orin")


def test_shrinkage_and_min_n():
    lucky = runs("lucky", "edge_a6000", "wifi", 40.0, [0.1, 0.1])               # n=2 perfect
    solid = runs("solid", "device_orin", "wifi", 40.0, [0.1] * 9 + [0.9])       # n=10, 0.9 success
    T = table(lucky + solid)
    best, det = T.select([("lucky", "edge_a6000"), ("solid", "device_orin")], "wifi", 17.88, 40.0)
    assert best == ("solid", "device_orin")                                      # min_n rule drops the n=2 cell
    # without enough data anywhere, the best available is still returned
    T2 = table(lucky)
    assert T2.select([("lucky", "edge_a6000")], "wifi", 17.88, 40.0)[0] == ("lucky", "edge_a6000")
    p = [d for d in det if d["rung"] == "lucky"][0]
    assert p["score"] < p["p_raw"] and p["score"] > 0.5                          # shrunk toward the prior, not to the raw 1.0


def test_speed_interpolation_and_extrapolation_flag():
    rows = runs("a", "edge_a6000", "wifi", 40.0, [0.2] * 5) + runs("a", "edge_a6000", "wifi", 60.0, [0.6] * 5)
    T = table(rows)
    assert T.mean_lag("a", "edge_a6000", "wifi", 50.0) == pytest.approx(0.4)
    assert not T.p_lag_le("a", "edge_a6000", "wifi", 50.0, 0.3)[2]
    assert T.p_lag_le("a", "edge_a6000", "wifi", 70.0, 0.3)[2]                  # extrapolated flag outside 40..60


def test_infeasible_stop_picks_lowest_lag():
    rows = runs("fast", "device_orin", "wifi", 60.0, [0.2] * 5) + runs("slow", "edge_a6000", "wifi", 60.0, [0.4] * 5)
    T = table(rows)
    best, det = T.select([("fast", "device_orin"), ("slow", "edge_a6000")], "wifi", 24.0, 30.0)     # t_crit < 0
    assert best == ("fast", "device_orin") and det[0]["t_crit_s"] < 0


def test_unknown_choices_are_skipped():
    T = table(runs("a", "edge_a6000", "wifi", 40.0, [0.2] * 5))
    assert T.select([("zzz", "edge_a6000")], "wifi", 24.0, 60.0)[0] is None
    assert T.select([("zzz", "edge_a6000"), ("a", "edge_a6000")], "5g", 24.0, 60.0)[0] == ("a", "edge_a6000")   # network falls back to any measured


def test_policy_has_no_deadline_gating_and_hysteresis():
    cfg = load_cfg(extra_infra=False)
    tab = live_table(cfg)
    rows = runs("yolo11x", "edge_a6000", "wifi", 40.0, [0.3] * 6) + runs("yolo11x", "edge_a6000", "wifi", 60.0, [0.3] * 6)
    rows += runs("yolo11m", "device_orin", "wifi", 40.0, [0.5] * 6) + runs("yolo11m", "device_orin", "wifi", 60.0, [0.5] * 6)
    pol = ArbiterEmpPolicy(table(rows))
    net = NetworkState("wifi", 20.7, 24.4)
    x = SimpleNamespace(gap_m=70.0, ego_speed=24.0)
    # deadline 40 ms would only allow the Orin choice (predicted 24 ms); the measured table prefers yolo11x@edge and nothing gates it
    c = pol.choose(tab, "EMERGENCY", net, 40.0, x=x)
    assert (c.rung, c.placement) == ("yolo11x", "edge_a6000") and c.source == "emp"
    # other phases unchanged
    assert pol.choose(tab, "SURVEIL", net, 1000.0, x=x).rung == make_policy("arbiter_v0", cfg).choose(tab, "SURVEIL", net, 1000.0).rung


def test_make_policy_arbiter_emp_loads_table(tmp_path):
    cfg = load_cfg()
    if not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "results", "summaries", "sd_empirical_table.csv")):
        pytest.skip("empirical table not built")
    p = make_policy("arbiter_emp", cfg)
    assert p.name == "arbiter_emp" and p.wants_inputs and not p.sticky
