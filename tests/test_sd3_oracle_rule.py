import os

import pytest
import yaml

from runners.sd import oracle as O
from runners.sd import rule_filled as R
from runners.sd.build import ROOT, load_cfg
from runners.sd.network import NetworkState
from runners.sd.policies import make_policy, uses_orin
from runners.sd.table import DecisionTable


@pytest.fixture(scope="module")
def table_nets():
    cfg = load_cfg(extra_infra=False)
    tc = dict(cfg["decision_table"])
    tc.update(cfg["timed"]["table"])
    t = DecisionTable.from_yaml(tc, os.path.join(ROOT, "results", "summaries"))
    ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
    nets = {n: NetworkState.from_config(n, ncfg, os.path.join(ROOT, "configs")) for n in ("wifi", "5g")}
    return cfg, t, nets


def test_phase_nets_dynamic_schedule():
    cfg = load_cfg()
    pn = O.phase_nets(cfg, "dynamic")
    assert [pn[p].name for p in ("FOLLOW", "EMERGENCY", "SURVEIL")] == ["wifi", "5g", "wifi"]
    assert {v.name for v in O.phase_nets(cfg, "5g").values()} == {"5g"}


def test_episode_knowledge_reads_reveal_gap():
    cfg = load_cfg()
    for p in cfg["phases"]:
        if p["name"] == "obstacle":
            p["obstacle"]["reveal_gap_m"] = 52.0
    assert O.episode_knowledge(cfg) == (52.0, 24.0)


def test_oracle_uses_true_network_not_observed(table_nets):
    cfg, t, nets = table_nets
    pol = make_policy("oracle", cfg, condition="dynamic")
    assert pol.name == "oracle" and not pol.sticky and pol.prewarm
    wrong = nets["wifi"]                                    # the arbiter would be told wifi (lagging observer) during EMERGENCY
    c = pol.choose(t, "EMERGENCY", wrong, 250.0)
    assert c.source in ("oracle_emp", "oracle_profile")
    assert pol.nets["EMERGENCY"].name == "5g"
    assert pol.prewarm_choice(t, "EMERGENCY", wrong, None).rung == c.rung


def test_oracle_follow_surveil_match_conflict_check(table_nets):
    from runners.sd.conflict_check import predicted_table
    from runners.sd.scoring import best_per_phase
    cfg, t, nets = table_nets
    pol = make_policy("oracle", cfg, condition="wifi")
    b = best_per_phase({k: v for k, v in predicted_table(t, nets["wifi"]).items()})
    f = pol.choose(t, "FOLLOW", nets["wifi"], 500.0)
    assert "%s@%s" % (f.rung, f.placement) == b["FOLLOW"]
    s = pol.choose(t, "SURVEIL", nets["wifi"], 1000.0)
    assert s.rung == "yoloworld"


def test_oracle_emergency_empirical_with_known_gap(table_nets):
    cfg, t, nets = table_nets
    pol = make_policy("oracle", cfg, condition="wifi")
    c = pol.choose(t, "EMERGENCY", nets["wifi"], 250.0)
    assert c.source == "oracle_emp" and c.detail["t_crit_s"] == pytest.approx(pol.emp.t_crit(pol.gap, pol.v))
    pol.emp = None                                          # no empirical table: profile expected-time-to-brake
    assert pol.choose(t, "EMERGENCY", nets["wifi"], 250.0).source == "oracle_profile"


def test_registered_and_use_orin():
    cfg = load_cfg()
    assert uses_orin("oracle", cfg) and uses_orin("rule_filled", cfg)
    assert make_policy("rule_filled", cfg).name == "rule_filled"


def test_rule_filled_ignores_profiles(table_nets):
    cfg, t, nets = table_nets
    pol = make_policy("rule_filled", cfg)
    before = pol.choose(t, "EMERGENCY", nets["wifi"], 250.0)
    for p in t.profiles.profiles.values():                  # corrupt every measured latency: the rule must not change
        p.lat_p90_ms *= 100.0
    after = pol.choose(t, "EMERGENCY", nets["wifi"], 250.0)
    assert (before.rung, before.placement) == (after.rung, after.placement) and after.source == "rule_filled"


def test_rule_estimates_and_ordering():
    assert R.est_service_ms("yolo11x", "edge_a6000") > R.est_service_ms("yolo11m", "edge_a6000")
    assert R.est_service_ms("yolo11m", "device_orin") > R.est_service_ms("yolo11m", "edge_a6000")
    assert R.est_e2e_ms("yolo11m", "device_orin", "5g", "local") < R.est_e2e_ms("yolo11m", "edge_a6000", "5g", "remote")
    assert R.est_service_ms("nonsense", "edge_a6000") is None
    cands = [("yolo11m", "edge_a6000", "remote"), ("yolo11n", "device_orin", "local"), ("yoloworld", "edge_a6000", "remote")]
    assert R.rule_pick("FOLLOW", cands, "wifi", 500) == ("yolo11m", "edge_a6000")          # nano excluded for gap keeping
    assert R.rule_pick("SURVEIL", cands, "wifi", 1000) == ("yoloworld", "edge_a6000")      # capacity
    assert R.rule_pick("EMERGENCY", [], "wifi", 250) is None


def test_fill_table_and_fit_util():
    links = {("yolo11m", "edge_a6000"): "remote", ("yolo11m", "device_orin"): "local"}
    tab = R.fill_table(links, ["FOLLOW", "EMERGENCY"], ["wifi", "5g"], {})
    assert set(tab) == {("FOLLOW", "wifi"), ("FOLLOW", "5g"), ("EMERGENCY", "wifi"), ("EMERGENCY", "5g")}
    u = R.fit_util({("yolo11m", "edge_a6000"): 2.0 + 68.0 / (38.7 * 0.5)}, {"edge_a6000"})
    assert u == pytest.approx(0.5)
    assert R.fit_util({("yolo11m", "device_orin"): 10.0}, {"edge_a6000"}) == R.UTIL_PRIOR      # nothing to fit on


def test_validate_holdout_reports_cells(table_nets):
    cfg, t, nets = table_nets
    res = R.validate(t, nets, None, "placement:device_orin", fit=True)
    assert res["summary"]["holdout"] == "placement:device_orin" and res["cells"]
    assert all(c["rule"].endswith("device_orin") for c in res["cells"])
    assert "holdout" in R.report_md(res)
    res = R.validate(t, nets, None, "net:5g")
    assert {c["net"] for c in res["cells"]} == {"5g"}
