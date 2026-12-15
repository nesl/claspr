"""Aggregate Class A runs into results/summaries/class_a_results.{md,csv}.

    python -m analysis.sa_summarize [--runs results/SA] [--label run]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MET = ("depth", "ground z0", "ground mesh", "ground gt")
BINS = [(10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 80), (80, 100), (100, 150)]
TBINS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 14)]


def ms(xs, nd=2):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return "n/a"
    sd = np.std(xs, ddof=1) if len(xs) > 1 else 0.0
    return "%.*f +- %.*f (n=%d)" % (nd, np.mean(xs), nd, sd, len(xs))


def g(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k)
    return d


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def binned(rows, key, bins, ek="error"):
    out = []
    for lo, hi in bins:
        e = [abs(float(r[ek])) for r in rows if r.get(ek, "") != "" and r[key] != "" and lo <= float(r[key]) < hi]
        s = [float(r[ek]) for r in rows if r.get(ek, "") != "" and r[key] != "" and lo <= float(r[key]) < hi]
        out.append((lo, hi, len(e), np.mean(e) if e else None, np.mean(s) if s else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "results", "SA"))
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "summaries", "class_a_results"))
    a = ap.parse_args()
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.runs, "SA_*_%s" % a.label))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        s["_dir"] = d
        runs.setdefault(s["tier"], []).append(s)

    L = ["# Class A (surveillance) results", "",
         "Runs: %s. Geometry is provisional (docs/scenarios.md). Distances are 3D from the camera." % ", ".join(
             "%s x%d" % (t, len(v)) for t, v in runs.items()), ""]
    csv_rows = []
    L += ["## Per tier (mean +- sd over reps)", "",
          "| metric | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]

    def row(name, f, nd=2):
        L.append("| %s | " % name + " | ".join(ms([f(s) for s in runs[t]], nd) for t in runs) + " |")
        for t in runs:
            vals = [f(s) for s in runs[t]]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            csv_rows.append({"metric": name, "tier": t, "n": len(vals), "mean": np.mean(vals) if vals else "",
                             "sd": np.std(vals, ddof=1) if len(vals) > 1 else ""})

    row("first detection, distance to centre at capture (m)", lambda s: g(s, "first_detection", "dist_centre"))
    row("first detection, distance to bbox surface at capture (m)", lambda s: g(s, "first_detection", "dist_surface"))
    row("first detection, distance to centre at reply (m)", lambda s: g(s, "first_detection", "dist_centre_at_reply"))
    row("confirmed detection, distance to centre at capture (m)", lambda s: g(s, "confirmed_detection", "dist_centre"))
    row("confirmed detection, distance to bbox surface at capture (m)", lambda s: g(s, "confirmed_detection", "dist_surface"))
    row("confirmed detection, distance to centre at reply (m)", lambda s: g(s, "confirmed_detection", "dist_centre_at_reply"))
    row("speed MAE (m/s)", lambda s: g(s, "speed", "mae"), 3)
    row("speed bias (est - true, m/s)", lambda s: g(s, "speed", "bias"), 3)
    row("speed MAE, bottom-centre ground-plane method (m/s)", lambda s: g(s, "speed_gc", "mae"), 3)
    row("speed bias, bottom-centre ground-plane method (m/s)", lambda s: g(s, "speed_gc", "bias"), 3)
    row("ground-plane MAE, plane = road mesh z 0.22 (m/s)", lambda s: g(s, "speed_gc_mesh", "mae"), 3)
    row("ground-plane bias, plane = road mesh z 0.22 (m/s)", lambda s: g(s, "speed_gc_mesh", "bias"), 3)
    row("ground-plane MAE, plane = GT bbox bottom per frame (m/s)", lambda s: g(s, "speed_gc_gtbottom", "mae"), 3)
    row("ground-plane bias, plane = GT bbox bottom per frame (m/s)", lambda s: g(s, "speed_gc_gtbottom", "bias"), 3)
    row("speed estimates per run", lambda s: g(s, "speed", "n_est"), 1)
    row("processed frames matched to GT", lambda s: s.get("n_matched"), 1)
    row("RGB/depth pairs rejected (frame/timestamp/pose mismatch)", lambda s: g(s, "pairing", "rejected"), 1)
    row("RGB/depth frames left unpaired", lambda s: g(s, "pairing", "unpaired"), 1)
    row("e2e latency mean (ms)", lambda s: g(s, "latency_e2e_ms", "mean"), 1)
    row("e2e latency p90 (ms)", lambda s: g(s, "latency_e2e_ms", "p90"), 1)
    row("e2e latency p99 (ms)", lambda s: g(s, "latency_e2e_ms", "p99"), 1)
    row("server total mean (ms)", lambda s: g(s, "latency_server_ms", "mean"), 1)
    row("server inference mean (ms)", lambda s: g(s, "latency_infer_ms", "mean"), 1)
    row("serialise+compress mean (ms)", lambda s: g(s, "serialise_ms", "mean"), 1)
    row("send fps", lambda s: s.get("send_fps"), 2)
    row("frames sent", lambda s: g(s, "frames", "sent"), 1)
    row("frames dropped", lambda s: g(s, "frames", "dropped"), 1)
    row("sim/wall ratio", lambda s: s.get("sim_wall_ratio"), 3)
    row("target speed mean abs deviation from 10 m/s (m/s)", lambda s: g(s, "speed_enforcement", "mean_abs_dev_mps"), 3)
    row("target speed max abs deviation (m/s)", lambda s: g(s, "speed_enforcement", "max_abs_dev_mps"), 3)
    row("client iteration dt p99 (ms)", lambda s: g(s, "client_iter_dt_ms", "p99"), 1)
    L.append("")

    for key, bins, title, unit in (("dist_centre", BINS, "Speed error vs distance (centre, m)", "m"),
                                   ("t_since_first_s", TBINS, "Speed error vs time since first detection (s)", "s")):
        L += ["## " + title + ": both methods", "",
              "Mean |error| (m/s) [n estimates; mean signed error], pooled over reps. depth = median depth of the "
              "central 20% of the box; ground z0 = bottom-centre pixel back-projected onto plane z = 0; ground mesh = same "
              "with plane z = 0.22 (road mesh); ground gt = plane at the GT bbox bottom of each frame.", "",
              "| bin | " + " | ".join("%s %s" % (t, m) for t in runs for m in MET) + " |",
              "|---|" + "---|" * (len(MET) * len(runs))]
        pooled = {}
        for t in runs:
            rows = []
            for s_ in runs[t]:
                p = os.path.join(s_["_dir"], "speed_est.csv")
                if os.path.exists(p):
                    rows += read_csv(p)
            pooled[(t, "depth")] = binned(rows, key, bins, "error")
            pooled[(t, "ground z0")] = binned(rows, key, bins, "error_gc")
            pooled[(t, "ground mesh")] = binned(rows, key, bins, "error_gm")
            pooled[(t, "ground gt")] = binned(rows, key, bins, "error_gg")
        for i, (lo, hi) in enumerate(bins):
            cells = []
            for t in runs:
                for m in MET:
                    _, _, n, mm, sg = pooled[(t, m)][i]
                    cells.append("n/a" if not n else "%.2f [%d; %+.2f]" % (mm, n, sg))
                    csv_rows.append({"metric": "mae_%s_by_%s_%s-%s" % (m, key, lo, hi), "tier": t, "n": n,
                                     "mean": "" if mm is None else mm, "sd": ""})
            L.append("| %s-%s %s | " % (lo, hi, unit) + " | ".join(cells) + " |")
        L.append("")

    L += ["## Per run", "", "| run | first det (m, centre) | confirmed (m) | speed MAE | n_est | e2e ms | end |",
          "|---|---|---|---|---|---|---|"]
    for t, v in runs.items():
        for s in v:
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                s["run_id"], _fmt(g(s, "first_detection", "dist_centre")), _fmt(g(s, "confirmed_detection", "dist_centre")),
                _fmt(g(s, "speed", "mae"), 3), g(s, "speed", "n_est"), _fmt(g(s, "latency_e2e_ms", "mean"), 1),
                s.get("end_reason")))
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["metric", "tier", "n", "mean", "sd"])
        w.writeheader()
        w.writerows(csv_rows)
    print(a.out + ".md")


def _fmt(x, nd=2):
    return "n/a" if x is None else "%.*f" % (nd, x)


if __name__ == "__main__":
    main()
