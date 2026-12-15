import csv
import math
import os

import pytest

from runners.sd.deadline import DeadlineParams, deadline_ms, slack_s, ttc
from runners.sd.phases import (EMERGENCY, FOLLOW, SURVEIL, PhaseInputs, PhaseParams, ReplayDetector,
                               RuleDetector)

RES = os.environ.get("CLASPR_RESULTS", "/home/pragya/claspr/results")


def test_ttc_and_slack():
    assert ttc(30.0, 10.0, 0.0) == 3.0
    assert math.isinf(ttc(30.0, 5.0, 8.0))          # opening
    assert math.isinf(ttc(None, 10.0))
    p = DeadlineParams(decel=5.0, margin_m=2.0)
    # v=10: d_stop=10, gap 30 -> (30-10-2)/10 = 1.8 s
    assert slack_s(30.0, 10.0, 0.0, p) == pytest.approx(1.8)


def test_deadline_formula_and_clipping():
    p = DeadlineParams(decel=5.0, margin_m=2.0, alpha=0.5, d_min_ms=40, d_max_ms=500)
    assert deadline_ms(30.0, 10.0, 0.0, p) == pytest.approx(900.0 if False else 500.0)  # 0.5*1800 -> capped
    assert deadline_ms(14.0, 10.0, 0.0, p) == pytest.approx(0.5 * (14 - 10 - 2) / 10 * 1000)
    assert deadline_ms(5.0, 10.0, 0.0, p) == 40.0     # past the braking point -> floor
    assert deadline_ms(None, 0.0, None, p) == 500.0   # nothing to avoid


def seq(det, rows):
    out = []
    for r in rows:
        out.append(det.update(PhaseInputs(**r)))
    return out


def test_emergency_enter_and_hysteresis_exit():
    det = RuleDetector(PhaseParams(min_dwell_s=1.0, exit_hold_s=1.0, enter_n=2))
    rows = []
    for i in range(60):   # closing on a static obstacle at 10 m/s from 80 m
        t = i * 0.1
        rows.append(dict(t=t, ego_speed=10.0, gap_m=80.0 - 10 * t, target_speed=0.0))
    ph = seq(det, rows)
    assert ph[0] == FOLLOW
    assert ph[-1] == EMERGENCY
    # debounced: a single noisy low-gap frame does not flip
    det.reset()
    ph = seq(det, [dict(t=0, ego_speed=10, gap_m=80, target_speed=0), dict(t=0.1, ego_speed=10, gap_m=10, target_speed=0),
                   dict(t=0.2, ego_speed=10, gap_m=80, target_speed=0)])
    assert ph == [FOLLOW, FOLLOW, FOLLOW]
    # exit only after stopped for exit_hold_s and dwell
    det.reset()
    seq(det, [dict(t=0.0, ego_speed=10, gap_m=20, target_speed=0), dict(t=0.1, ego_speed=10, gap_m=19, target_speed=0)])
    assert det.phase == EMERGENCY
    out = seq(det, [dict(t=0.2 + 0.1 * i, ego_speed=0.0, gap_m=6.0, target_speed=0.0) for i in range(20)])
    assert out[0] == EMERGENCY and out[-1] == FOLLOW


def test_surveil_by_zone_and_by_slow_speed():
    det = RuleDetector(PhaseParams(min_dwell_s=1.0, surveil_hold_s=1.0))
    ph = seq(det, [dict(t=0.5 * i, ego_speed=1.0, ctx={"zone": "surveil"}) for i in range(6)])
    assert ph[-1] == SURVEIL
    det.reset()   # no zone prior: slow and nothing ahead for surveil_hold_s
    ph = seq(det, [dict(t=0.5 * i, ego_speed=1.0) for i in range(8)])
    assert ph[0] == FOLLOW and ph[-1] == SURVEIL
    # speeding up above fast_speed leaves SURVEIL
    ph = seq(det, [dict(t=5 + 0.5 * i, ego_speed=8.0) for i in range(4)])
    assert ph[-1] == FOLLOW


def _first_run(scn):
    d = os.path.join(RES, scn)
    if not os.path.isdir(d):
        return None
    for r in sorted(os.listdir(d)):
        f = os.path.join(d, r, "ticks.csv")
        if os.path.exists(f):
            yield f


@pytest.mark.skipif(not os.path.isdir(os.path.join(RES, "SB")), reason="no SB logs")
def test_replay_on_real_sb_log():
    f = next(_first_run("SB"))
    rd = ReplayDetector(RuleDetector(PhaseParams(ttc_enter_s=4.0)))
    out = rd.replay(f)
    phases = [p for _, p in out]
    assert phases[0] == FOLLOW
    assert EMERGENCY in phases          # the ego brakes for the obstacle in every SB run
    first_em = next(t for t, p in out if p == EMERGENCY)
    # entered while the obstacle was still ahead
    with open(f) as fh:
        rows = {round(float(r["sim_time"]), 4): r for r in csv.DictReader(fh)}
    gap = float(rows[round(first_em, 4)]["bumper_gap"])
    assert 3.0 < gap < 120.0


@pytest.mark.skipif(not os.path.isdir(os.path.join(RES, "SC")), reason="no SC logs")
def test_replay_on_real_sc_log():
    f = None
    d = os.path.join(RES, "SC")
    for r in sorted(os.listdir(d)):
        if os.path.exists(os.path.join(d, r, "ticks.csv")) and r.startswith("moving"):
            f = os.path.join(d, r, "ticks.csv")
            break
    if f is None:
        pytest.skip("no moving SC run")
    out = ReplayDetector().replay(f)
    assert len(out) > 100
    assert {p for _, p in out} <= {FOLLOW, EMERGENCY, SURVEIL}
