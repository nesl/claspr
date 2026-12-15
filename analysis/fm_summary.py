"""Summarise FM-rung runs in SB (label fm1): results/summaries/fm_rungs_sb.{md,csv}.

    python -m analysis.fm_summary [--root results/SB] [--label fm1]
Rows: rung x scenario (speed, obstacle) x placement x network. Placement 'edge' = rung on the A6000, no network;
'cloud_shared' = the same A6000 server behind the wifi / 5g delay line (differs from edge by network only).
Device placement is pending real Orin profiles and is not run.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPH = 0.44704


def col(path, name):
    if not os.path.exists(path):
        return []
    out = []
    for r in csv.DictReader(open(path)):
        try:
            out.append(float(r[name]))
        except (KeyError, ValueError, TypeError):
            pass
    return out


def m(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def sd(v):
    v = [x for x in v if x is not None]
    return float(np.std(v, ddof=1)) if len(v) > 1 else (0.0 if v else None)


def fmt(v, d=1):
    return "-" if v is None else "%.*f" % (d, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results", "SB"))
    ap.add_argument("--label", default="fm1")
    ap.add_argument("--out-prefix", default=os.path.join(ROOT, "results", "summaries", "fm_rungs_sb"))
    a = ap.parse_args()
    groups = {}
    for d in sorted(glob.glob(os.path.join(a.root, "*_%s*" % a.label))):
        sp = os.path.join(d, "summary.json")
        if not os.path.exists(sp) or not os.path.exists(os.path.join(d, "run_meta.json")):
            continue
        s, meta = json.load(open(sp)), json.load(open(os.path.join(d, "run_meta.json")))
        sf = os.path.join(d, "server_frames.csv")
        r = dict(s)
        r["braked"] = int(s.get("brake_received_distance_m") is not None)
        r["cap_fired"] = int(s.get("end_reason") == "timeout")
        r["pre_p50"] = float(np.median(col(sf, "preprocess_ms"))) if col(sf, "preprocess_ms") else None
        r["model_p50"] = float(np.median(col(sf, "model_ms"))) if col(sf, "model_ms") else None
        r["total_p50"] = float(np.median(col(sf, "total_ms"))) if col(sf, "total_ms") else None
        try:
            from analysis import phantom
            ph = phantom.run_phantom(d)[2]
            r["phantom_A"] = None if ph is None else float(ph["phantom_nomatch"])
        except Exception:
            r["phantom_A"] = None
        r["n_hit"] = int(sum(col(sf, "hit")))
        k = (meta["model"], int(meta["speed_mph"]), meta["obstacle"], meta["tier"], meta["network"], meta.get("trigger_k", 2))
        groups.setdefault(k, []).append(r)
    keys = ["first_detection_distance_m", "brake_received_distance_m", "stop_distance_m", "collided", "stop_in_unsafe_zone",
            "impact_speed_mps", "e2e_ms_p50", "e2e_ms_p90", "pre_p50", "model_p50", "total_p50", "server_queue_wait_ms_p90",
            "delay_up_ms_mean", "delay_down_ms_mean", "frames_dropped", "frames_sent", "frames_captured", "braked",
            "cap_fired", "n_hit", "phantom_A", "min_bumper_gap_m"]
    rows = []
    order = {"yoloworld": 0, "gdino_tiny": 1, "qwen3b_grounding": 2}
    for k in sorted(groups, key=lambda k: (order.get(k[0], 9), k[2] != "car", k[1], k[3], k[4], k[5])):
        g = groups[k]
        row = dict(zip(["rung", "speed_mph", "obstacle", "tier", "network", "k"], k))
        row["n"] = len(g)
        for key in keys:
            vals = [(float(x[key]) if x.get(key) is not None else None) for x in g]
            row[key + "_mean"], row[key + "_sd"] = m(vals), sd(vals)
        rows.append(row)
    os.makedirs(os.path.dirname(a.out_prefix), exist_ok=True)
    if rows:
        with open(a.out_prefix + ".csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    L = ["# FM rungs live in SB (stage 1)", "",
         "latest_only, 10 fps, warm-up 10, trigger time_window k=2 W=0.5 s (capture time), audi.tt, 3 reps. Placements: edge = rung on the A6000, "
         "no network; cloud_shared = the same A6000 server with the wifi / 5g delay line (edge vs cloud differ by network only; "
         "the cloud tier shares the A6000 here). Device placement: NOT RUN, pending real Orin latency profiles (the runner accepts "
         "`--pad-file` for Orin samples). Distances: m before the obstacle (positive); brake rx / stop are averaged over runs that "
         "braked (braked = fraction of runs where the brake command arrived). Per-run cap 150 s (cap = runs ended by it). "
         "Stages are server medians: preprocess, model (prefill + decode for the VLM), total including the 13 ms parity sleep. "
         "Means over reps. phantom A rate = share of braked runs whose firing frames include one with no IoU>=0.3 GT match (analysis/phantom.py; details in phantom_brake.md).", ""]
    L += ["| rung | mph | obstacle | placement | net | k | n | braked | first det (m) | brake rx (m) | stop (m) | collision | unsafe stop | e2e p50/p90 (ms) | pre / model / total p50 (ms) | queue p90 (ms) | dropped / sent | cap | phantom A rate |",
          "|" + "---|" * 19]
    for r in rows:
        L.append("| %s | %d | %s | %s | %s | %d | %d | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s / %s | %s | %s / %s | %s | %s |" % (
            r["rung"], r["speed_mph"], r["obstacle"], r["tier"], r["network"], r["k"], r["n"], fmt(r["braked_mean"], 2),
            fmt(r["first_detection_distance_m_mean"]), fmt(r["brake_received_distance_m_mean"]), fmt(r["stop_distance_m_mean"]),
            fmt(r["collided_mean"], 2), fmt(r["stop_in_unsafe_zone_mean"], 2), fmt(r["e2e_ms_p50_mean"], 0), fmt(r["e2e_ms_p90_mean"], 0),
            fmt(r["pre_p50_mean"], 0), fmt(r["model_p50_mean"], 0), fmt(r["total_p50_mean"], 0), fmt(r["server_queue_wait_ms_p90_mean"], 0),
            fmt(r["frames_dropped_mean"], 0), fmt(r["frames_sent_mean"], 0), fmt(r["cap_fired_mean"], 2), fmt(r["phantom_A_mean"], 2)))
    open(a.out_prefix + ".md", "w").write("\n".join(L) + "\n")
    print(len(rows), "groups")


if __name__ == "__main__":
    main()
