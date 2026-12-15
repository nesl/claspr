import csv
import os

import pytest

from runners.sd.build import build_arbiter, load_cfg
from runners.sd.driver import KinEnv
from runners.sd.loop import run_loop

RES = os.environ.get("CLASPR_RESULTS", "/home/pragya/claspr/results") + "/summaries"


@pytest.mark.skipif(not os.path.exists(RES + "/profiling_rungs.csv"), reason="no profiling csv")
def test_full_scripted_drive_on_kinematic_env(tmp_path):
    cfg = load_cfg()
    arb, table = build_arbiter(cfg, RES, "wifi", out_dir=str(tmp_path), load_scale=0.02)
    env = KinEnv(cfg)
    rows, ev = run_loop(cfg, env, arb, str(tmp_path))
    stages = [s for _, s in ev["stages"]]
    assert stages == ["cruise", "brake", "wait", "creep", "station", "done"]
    seq = []
    for r in rows:
        if not seq or seq[-1] != r["phase"]:
            seq.append(r["phase"])
    assert seq == ["FOLLOW", "EMERGENCY", "SURVEIL"]
    # no collision with the obstacle: obstacle at y=110, ego stopped before it
    stop = [r for r in rows if r["stage"] == "wait"][0]
    assert stop["ego_y"] > 110.0 + 4.8
    with open(tmp_path / "arbiter_ticks.csv") as fh:
        t = list(csv.DictReader(fh))
    assert len(t) == len(rows)
    with open(tmp_path / "arbiter_switches.csv") as fh:
        sw = list(csv.DictReader(fh))
    assert len(sw) >= 2          # initial activation plus at least one phase-driven switch
    placements = {r["placement"] for r in t if r["placement"]}
    assert placements
