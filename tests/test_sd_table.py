import json
import os

import pytest
import yaml

from runners.sd.network import NetworkState
from runners.sd.profile import ProfileSource
from runners.sd.table import DecisionTable

RES = os.environ.get("CLASPR_RESULTS", "/home/pragya/claspr/results") + "/summaries"
SD_YAML = os.path.join(os.path.dirname(__file__), "..", "configs", "scenarios", "SD.yaml")

CSV = """rung,total_p50_ms,total_p95_ms,gpu_mem_torch_peak_mb,det_rate_visible,mean_iou_visible
fast,5,6,100,0.2,0.1
mid,20,25,500,0.5,0.3
slow,200,250,5000,0.9,0.6
"""

CFG = {
    "defaults": {"overhead_ms": 10.0, "acc_tie_eps": 0.0},
    "placements": {"dev": {"link": "local", "cost_factor": 1.0, "source": "a6000"},
                   "cld": {"link": "remote", "cost_factor": 2.0, "source": "a6000"}},
    "rows": [{"phase": "EMERGENCY", "network": "*", "deadline_ms": [0, 30], "rung": "fast", "placement": "dev"}],
}


@pytest.fixture
def table(tmp_path):
    (tmp_path / "profiling_rungs.csv").write_text(CSV)
    os.makedirs(tmp_path / "profiling" / "raw")
    (tmp_path / "profiling" / "raw" / "all_slow.json").write_text(json.dumps({"load_s": 7.5}))
    return DecisionTable.from_yaml(CFG, str(tmp_path))


def test_profile_p90_is_p95_and_load_time(table):
    p = table.profiles.get("slow", "dev")
    assert p.lat_p90_ms == 250 and p.load_ms == 7500.0


def test_feasibility_picks_most_accurate_that_fits(table):
    n = NetworkState("none", 0.0, 0.0)
    assert table.compute("FOLLOW", n, 1000).rung == "slow"        # 250+10 fits
    assert table.compute("FOLLOW", n, 100).rung == "mid"          # 25+10 fits, slow no
    assert table.compute("FOLLOW", n, 20).rung == "fast"          # 6+10


def test_rtt_added_only_for_remote(table):
    n = NetworkState("5g", 29.0, 54.0)
    assert table.predict_ms("mid", "dev", n) == pytest.approx(35.0)
    assert table.predict_ms("mid", "cld", n) == pytest.approx(35.0 + 54.0)
    # deadline 60: dev/mid (35) feasible; cld/mid (89) not
    c = table.compute("FOLLOW", n, 60)
    assert (c.rung, c.placement) == ("mid", "dev")


def test_tiebreak_by_cost_and_infeasible_fallback(table):
    n = NetworkState("none", 0.0, 0.0)
    c = table.compute("FOLLOW", n, 100)
    assert c.placement == "dev"          # same rung/accuracy on dev and cld; dev cheaper (factor 1 vs 2)
    c = table.compute("FOLLOW", n, 5)    # nothing fits
    assert not c.feasible and c.rung == "fast" and c.placement == "dev"


def test_rows_and_validation(table):
    n = NetworkState("none", 0.0, 0.0)
    assert table.lookup("EMERGENCY", n, 25).source == "row:0"        # fast on dev: 6+10=16 <= 25
    c = table.lookup("EMERGENCY", n, 12)                              # row matches? 12<30 yes, but 16 > 12 -> fallback
    assert c.source == "computed_fallback" and not c.feasible
    assert table.lookup("EMERGENCY", n, 500).source == "computed"     # outside row range


def test_compile_rows(table):
    rows = table.compile_rows(["FOLLOW"], [NetworkState("none")], [50, 300])
    assert [r["rung"] for r in rows] == ["fast", "mid", "slow"]


@pytest.mark.skipif(not os.path.exists(RES + "/profiling_rungs.csv"), reason="no profiling csv")
def test_real_profiles_and_sd_yaml():
    t = DecisionTable.from_yaml(yaml.safe_load(open(SD_YAML)), RES)
    n = NetworkState("none")
    for ph in ("FOLLOW", "EMERGENCY", "SURVEIL"):
        c = t.lookup(ph, n, 400)
        assert c is not None and c.feasible
    # measured load time came from the raw profiling json
    assert t.profiles.get("qwen3b_grounding", "edge_a6000").load_ms > 30000
    assert t.profiles.get("yolo11m", "edge_a6000").cold_start_ms == 630
    # grounding VLM (3 s) never fits a 250 ms emergency deadline
    c = t.lookup("EMERGENCY", NetworkState("wifi", 40, 60), 250)
    assert "qwen" not in c.rung
