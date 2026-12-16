"""Per-phase scores of one SD episode, computed from the logged ticks.csv / events.json (pure functions, no I/O besides loading).

The three phases are scored on DIFFERENT quantities so that their optima can conflict (see docs/sd_final_sweep.md):

    SURVEIL   surveil_det_dist_m   distance (m, along the road) to the approaching target at the first served positive detection
                                   of it while the ego is in the SURVEIL stages (creep / station); larger is better (early warning).
              surveil_warn_s       early-warning time = that distance / closing speed (target speed + ego speed), larger is better.
    EMERGENCY time_to_brake_s      trigger time - obstacle reveal time; smaller is better. The reveal time is the first tick whose
                                   obstacle bumper gap is <= the reveal gap (run_meta `reveal_gap_m`, else `default_reveal_m`).
                                   None if the brake never fired.
    FOLLOW    follow_gap_rms_m     RMS deviation of the TRUE bumper gap from the follower's 15 m set-point over the follow stage after
                                   `settle_s`; smaller is better.
              follow_gap_jitter    std of the per-tick gap change (m per tick) over the same window; smaller is better.

Needs ticks columns target_dist_m, det_any (written by run_loop when a scene flag or a network schedule is active).
"""
import csv
import json
import math
import os

FOLLOW_SETPOINT_M = 15.0
DEFAULT_REVEAL_M = 60.0


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _std(a):
    if len(a) < 2:
        return None
    m = sum(a) / len(a)
    return math.sqrt(sum((x - m) ** 2 for x in a) / (len(a) - 1))


def surveil_scores(ticks):
    """First positive detection of the target during creep/station."""
    for r in ticks:
        if r.get("stage") in ("creep", "station") and r.get("det_any") in ("1", 1, "1.0") and _f(r.get("target_dist_m")) is not None:
            d = _f(r["target_dist_m"])
            v = (_f(r.get("tgt_speed")) or 0.0) + (_f(r.get("ego_speed")) or 0.0)
            return {"surveil_det_dist_m": d, "surveil_warn_s": d / v if v > 0.5 else None}
    return {"surveil_det_dist_m": 0.0 if any(r.get("target_dist_m") not in (None, "") for r in ticks) else None, "surveil_warn_s": None}


def emergency_scores(ticks, trigger, reveal_gap_m=None):
    r0 = reveal_gap_m if reveal_gap_m is not None else DEFAULT_REVEAL_M
    t_rev = None
    for r in ticks:
        g = _f(r.get("gap_obstacle_m"))
        if g is not None and g <= r0 + 1e-9 and r.get("stage") in ("cruise", "brake"):
            t_rev = _f(r["sim_time"])
            break
    if t_rev is None or not trigger or _f(trigger.get("t")) is None:
        return {"time_to_brake_s": None}
    return {"time_to_brake_s": max(0.0, _f(trigger["t"]) - t_rev)}


def follow_scores(ticks, settle_s=5.0):
    fr = [r for r in ticks if r.get("stage") == "follow" and _f(r.get("gap_m")) is not None]
    if not fr:
        return {"follow_gap_rms_m": None, "follow_gap_jitter": None}
    t0 = _f(fr[0]["sim_time"])
    fr = [r for r in fr if _f(r["sim_time"]) - t0 >= settle_s]
    g = [_f(r["gap_m"]) for r in fr]
    if len(g) < 3:
        return {"follow_gap_rms_m": None, "follow_gap_jitter": None}
    rms = math.sqrt(sum((x - FOLLOW_SETPOINT_M) ** 2 for x in g) / len(g))
    return {"follow_gap_rms_m": rms, "follow_gap_jitter": _std([b - a for a, b in zip(g, g[1:])])}


def phase_scores(out_dir):
    ticks = list(csv.DictReader(open(os.path.join(out_dir, "ticks.csv"))))
    ev = json.load(open(os.path.join(out_dir, "events.json")))
    meta = {}
    p = os.path.join(out_dir, "run_meta.json")
    if os.path.exists(p):
        meta = json.load(open(p))
    s = {}
    s.update(follow_scores(ticks))
    s.update(emergency_scores(ticks, ev.get("trigger"), meta.get("reveal_gap_m")))
    s.update(surveil_scores(ticks))
    return s


# direction of "better" per score, used by the conflict check and the report
BETTER = {"follow_gap_rms_m": "min", "follow_gap_jitter": "min", "time_to_brake_s": "min",
          "surveil_det_dist_m": "max", "surveil_warn_s": "max"}
PHASE_SCORE = {"FOLLOW": "follow_gap_rms_m", "EMERGENCY": "time_to_brake_s", "SURVEIL": "surveil_det_dist_m"}


def best_per_phase(table):
    """table: {choice_name: {score_name: value}} -> {phase: best choice name} (None values lose)."""
    out = {}
    for ph, sc in PHASE_SCORE.items():
        vals = {k: v[sc] for k, v in table.items() if v.get(sc) is not None}
        if not vals:
            out[ph] = None
            continue
        out[ph] = min(sorted(vals), key=lambda k: vals[k]) if BETTER[sc] == "min" else max(sorted(vals), key=lambda k: vals[k])
    return out


def has_conflict(best):
    """True if no single choice is best in all three phases."""
    b = [v for v in best.values() if v is not None]
    return len(b) == 3 and len(set(b)) > 1
