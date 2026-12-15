"""Aggregate the stage-1 screen: results/SB/*_screen1/summary.json -> screen_stage1.{csv,md}.

    python -m analysis.screen_summary [--root results] [--label screen1]

Also copies the per-run summary.json / events.json / run_meta.json into
results/summaries/screen_stage1_runs/<run_id>/.
"""
import argparse
import csv
import glob
import json
import os
import shutil

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPH = 0.44704

# (column, summary key, scale)
METRICS = [
    ("first_det_m", "first_detection_distance_m", 1), ("brake_rx_m", "brake_received_distance_m", 1),
    ("stop_m", "stop_distance_m", 1), ("t_det_to_brake_s", "time_first_detection_to_brake_wall_s", 1),
    ("ttc_at_brake_s", "ttc_at_brake_s", 1), ("speed_first_det_mph", "ego_speed_mph_at_first_detection", 1),
    ("e2e_p50_ms", "e2e_ms_p50", 1), ("e2e_p90_ms", "e2e_ms_p90", 1),
    ("queue_p90_ms", "server_queue_wait_ms_p90", 1), ("frames_dropped", "frames_dropped", 1),
    ("frames_sent", "frames_sent", 1), ("collided", "collided", 1), ("unsafe_stop", "stop_in_unsafe_zone", 1),
    ("impact_speed_mph", "impact_speed_mps", 1 / MPH), ("min_gap_m", "min_bumper_gap_m", 1),
    ("stop_gap_m", "stop_bumper_gap_m", 1),
    ("delay_up_mean_ms", "delay_up_ms_mean", 1), ("delay_up_p90_ms", "delay_up_ms_p90", 1),
    ("delay_down_mean_ms", "delay_down_ms_mean", 1), ("delay_down_p90_ms", "delay_down_ms_p90", 1),
    ("sim_wall_ratio", "sim_wall_ratio", 1), ("frame_age_at_actuation_ms", "frame_age_at_actuation_ms", 1),
]


def num(x, scale=1):
    if x is None or x == "":
        return None
    return float(x) * scale


def agg(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)


def load(root, label):
    runs, failed = [], []
    for d in sorted(glob.glob(os.path.join(root, "SB", "*_%s" % label))):
        sp = os.path.join(d, "summary.json")
        if not os.path.exists(sp) or not os.path.exists(os.path.join(d, "run_meta.json")):
            continue
        s = json.load(open(sp))
        m = json.load(open(os.path.join(d, "run_meta.json")))
        runs.append((d, s, m))
    for f in glob.glob(os.path.join(root, "SB", "failed_*_%s.json" % label)):
        failed.append(json.load(open(f))["run"])
    return runs, failed


def key_of(m):
    cfg = "device" if m["emulated"] else "cloud"
    return (int(m["speed_mph"]), m["obstacle"], cfg, m["network"])


def fmt(mu, sd, nd=1):
    return "-" if mu is None else ("%.*f (%.*f)" % (nd, mu, nd, sd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--label", default="screen1")
    a = ap.parse_args()
    runs, failed = load(a.root, a.label)
    outdir = os.path.join(a.root, "summaries", "screen_stage1_runs")
    for d, s, m in runs:
        t = os.path.join(outdir, os.path.basename(d))
        os.makedirs(t, exist_ok=True)
        for f in ("summary.json", "events.json", "run_meta.json"):
            if os.path.exists(os.path.join(d, f)):
                shutil.copy(os.path.join(d, f), t)
    groups = {}
    for d, s, m in runs:
        groups.setdefault(key_of(m), []).append(s)
    nfail = {}
    for r in failed:
        k = (int(r["speed"]), r["obstacle"], "device" if r["pad"] else "cloud", r["network"])
        nfail[k] = nfail.get(k, 0) + 1
    rows = []
    for k in sorted(set(groups) | set(nfail), key=lambda k: (k[1] != "car", k[1], k[0], k[2] != "device", k[3])):
        ss = groups.get(k, [])
        row = {"speed_mph": k[0], "obstacle": k[1], "tier": k[2], "network": k[3], "n_runs": len(ss),
               "n_failed": nfail.get(k, 0)}
        for col, key, sc in METRICS:
            mu, sd, n = agg([num(s.get(key), sc) for s in ss])
            row[col + "_mean"], row[col + "_sd"] = mu, sd
        rows.append(row)
    os.makedirs(os.path.join(a.root, "summaries"), exist_ok=True)
    csvp = os.path.join(a.root, "summaries", "screen_stage1.csv")
    if rows:
        with open(csvp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    L = ["# Stage-1 screen (Class B, send_policy latest_only, 10 fps, warm-up 10, audi.tt)", "",
         "Device = YOLO11m with Orin server-time padding (emulated), no network. Cloud = YOLO11x on the A6000, "
         "network none / wifi / 5g (trace replay, RTT/2 per direction). Cells are mean (sd) over reps. "
         "Distances are camera-frame ego y minus obstacle y (m); gaps are bumper-to-bumper. Unsafe stop = collided "
         "or stop bumper gap < 5 m. Collisions are footprint-overlap or sensor events (obstacle physics off).", ""]
    for obst in sorted({r["obstacle"] for r in rows}, key=lambda o: o != "car"):
        L += ["## Obstacle: %s" % obst, ""]
        cols = [("n", None), ("first det (m)", "first_det_m"), ("brake rx (m)", "brake_rx_m"),
                ("stop (m)", "stop_m"), ("det to brake (s)", "t_det_to_brake_s"), ("TTC at brake (s)", "ttc_at_brake_s"),
                ("v at first det (mph)", "speed_first_det_mph"), ("e2e p50 (ms)", "e2e_p50_ms"),
                ("e2e p90 (ms)", "e2e_p90_ms"), ("queue p90 (ms)", "queue_p90_ms"),
                ("dropped", "frames_dropped"), ("sent", "frames_sent"), ("collision rate", "collided"),
                ("unsafe stop rate", "unsafe_stop"), ("min gap (m)", "min_gap_m"),
                ("1-way delay mean/p90 up (ms)", None), ("1-way delay mean/p90 down (ms)", None),
                ("sim/wall", "sim_wall_ratio")]
        L.append("| speed | tier | net | " + " | ".join(c[0] for c in cols) + " | failed |")
        L.append("|" + "---|" * (len(cols) + 4))
        for r in [r for r in rows if r["obstacle"] == obst]:
            cells = []
            for name, key in cols:
                if name == "n":
                    cells.append(str(r["n_runs"]))
                elif name.startswith("1-way"):
                    d = "up" if "up" in name else "down"
                    mu, p = r["delay_%s_mean_ms_mean" % d], r["delay_%s_p90_ms_mean" % d]
                    cells.append("-" if mu is None or (mu == 0 and p == 0) else "%.1f / %.1f" % (mu, p))
                elif key in ("collided", "unsafe_stop"):
                    mu = r[key + "_mean"]
                    cells.append("-" if mu is None else "%.2f" % mu)
                elif key == "sim_wall_ratio":
                    cells.append(fmt(r[key + "_mean"], r[key + "_sd"], 3))
                else:
                    cells.append(fmt(r[key + "_mean"], r[key + "_sd"], 1))
            L.append("| %d | %s | %s | %s | %d |" % (r["speed_mph"], r["tier"], r["network"], " | ".join(cells), r["n_failed"]))
        L.append("")
    L += ["## Device vs cloud and flags", ""]
    by = {(r["speed_mph"], r["obstacle"], r["tier"], r["network"]): r for r in rows}
    flags = []
    for (sp, ob, tier, net), r in by.items():
        if tier != "device":
            continue
        for cnet in ("none", "wifi", "5g"):
            c = by.get((sp, ob, "cloud", cnet))
            if not c or r["n_runs"] == 0 or c["n_runs"] == 0:
                continue
            d_brake = c["brake_rx_m_mean"] - r["brake_rx_m_mean"]
            d_stop = c["stop_m_mean"] - r["stop_m_mean"]
            L.append("- %d mph %s, cloud/%s minus device: brake-received distance %+.1f m, stop distance %+.1f m "
                     "(positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 %+.0f ms." % (
                         sp, ob, cnet, d_brake, d_stop, c["e2e_p50_ms_mean"] - r["e2e_p50_ms_mean"]))
            pooled = np.sqrt((r["brake_rx_m_sd"] ** 2 + c["brake_rx_m_sd"] ** 2) / 2) + 1e-9
            if d_brake < -pooled:
                flags.append("%d mph %s: cloud/%s brakes LATER than the padded device (%.1f m, pooled sd %.1f)" % (
                    sp, ob, cnet, d_brake, pooled))
    for r in rows:
        tag = "%d mph %s %s/%s" % (r["speed_mph"], r["obstacle"], r["tier"], r["network"])
        if r["n_failed"]:
            flags.append("%s: %d failed runs" % (tag, r["n_failed"]))
        if r["collided_mean"]:
            flags.append("%s: collision rate %.2f" % (tag, r["collided_mean"]))
        elif r["unsafe_stop_mean"]:
            flags.append("%s: unsafe-stop rate %.2f without collision" % (tag, r["unsafe_stop_mean"]))
        if r["n_runs"] and r["sim_wall_ratio_mean"] is not None and not 0.95 <= r["sim_wall_ratio_mean"] <= 1.05:
            flags.append("%s: sim/wall ratio %.3f outside 0.95-1.05" % (tag, r["sim_wall_ratio_mean"]))
        if r["n_runs"] and r["n_runs"] + r["n_failed"] < 5:
            flags.append("%s: only %d of 5 runs present" % (tag, r["n_runs"] + r["n_failed"]))
    L += ["", "### Flags", ""] + (["- " + f for f in flags] if flags else ["- none"])
    L += ["", "%d runs aggregated, %d failed after retries." % (len(runs), len(failed)), ""]
    open(os.path.join(a.root, "summaries", "screen_stage1.md"), "w").write("\n".join(L))
    print("wrote", csvp, len(rows), "groups")


if __name__ == "__main__":
    main()
