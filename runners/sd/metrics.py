"""Per-episode metrics for SD from the logs written by run_loop / ArbiterLogger."""
import csv
import json
import math
import os
from collections import Counter, defaultdict


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _p(a, q):
    a = sorted(a)
    return a[min(int(q * len(a)), len(a) - 1)] if a else None


def episode_metrics(out_dir):
    ticks = list(csv.DictReader(open(os.path.join(out_dir, "ticks.csv"))))
    arb = list(csv.DictReader(open(os.path.join(out_dir, "arbiter_ticks.csv"))))
    sw = list(csv.DictReader(open(os.path.join(out_dir, "arbiter_switches.csv"))))
    ev = json.load(open(os.path.join(out_dir, "events.json")))
    gaps = [_f(r["gap_obstacle_m"]) for r in ticks if _f(r["gap_obstacle_m"]) is not None]
    spd = {r["sim_time"]: _f(r["ego_speed"]) for r in ticks}
    m = {"steps": len(ticks), "min_gap_obstacle_m": min(gaps) if gaps else None,
         "collided": int(bool(gaps) and min(gaps) <= 0.0)}
    ttc = []
    for r in ticks:
        g, v = _f(r["gap_obstacle_m"]), _f(r["ego_speed"])
        if g is not None and v and v > 0.3:
            ttc.append(g / v)
    m["min_ttc_obstacle_s"] = min(ttc) if ttc else None
    stop = [r for r in ticks if r["stage"] == "wait"]
    m["stop_gap_m"] = _f(stop[0]["gap_obstacle_m"]) if stop else None
    m["impact_speed_mps"] = None
    if m["collided"]:
        for r in ticks:
            g = _f(r["gap_obstacle_m"])
            if g is not None and g <= 0:
                m["impact_speed_mps"] = _f(r["ego_speed"])
                break
    tr = ev.get("trigger")
    m["trigger_gap_m"] = tr["gap_obstacle_m"] if tr else None
    m["trigger_t"] = tr["t"] if tr else None
    by = defaultdict(list)
    for r in arb:
        by[r["phase"]].append(r)
    for ph in ("FOLLOW", "EMERGENCY", "SURVEIL"):
        rs = by.get(ph, [])
        served = [r for r in rs if r["deadline_met"] != ""]
        lat = [_f(r["actual_ms"]) for r in rs if _f(r["actual_ms"]) is not None]
        m["n_%s" % ph] = len(rs)
        m["miss_rate_%s" % ph] = (sum(1 for r in served if r["deadline_met"] == "0") / len(served)) if served else None
        m["lat_p50_%s" % ph] = _p(lat, .5)
        m["lat_p90_%s" % ph] = _p(lat, .9)
        m["rungs_%s" % ph] = ";".join("%s@%s:%d" % (k[0], k[1], n) for k, n in
                                       Counter((r["rung"], r["placement"]) for r in rs).most_common())
    m["n_switches"] = len(sw)
    m["switch_ms_total"] = sum(_f(r["duration_ms"]) or 0.0 for r in sw)
    m["switch_gap_ms_total"] = sum(_f(r["service_gap_ms"]) or 0.0 for r in sw)
    m["frames_held"] = sum(int(r["frames_held"]) for r in sw)
    m["frames_dropped"] = sum(int(r["frames_dropped"]) for r in sw)
    m["cold_switches"] = sum(1 for r in sw if r["was_warm"] == "0")
    m["frames_served"] = sum(1 for r in arb if r["action"] == "infer")
    m["no_model_ticks"] = sum(1 for r in arb if r["action"] in ("hold", "drop"))
    return m
