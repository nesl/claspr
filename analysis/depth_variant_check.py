"""Pass rule for a depth-encoding variant against the reference setting (fixed before any variant run).

usage: python -m analysis.depth_variant_check --cls A|C --ref RUN_DIR... --var RUN_DIR...

Metrics per run: Class A first_detection.dist_centre (m) and speed.mae (m/s) from summary.json; Class C gap error
= rms of gap_err_true (bumper gap minus desired gap, m) over the ticks of phase "run" in ticks.csv.
Rule (provisional, replaced the sd rule): the variant passes a metric if |mean(variant) - mean(ref)| <= 0.1 * |mean(ref)|, in the metric's own unit.
It passes if it passes every metric. Class C also prints the mean absolute perception error (m) for information.
"""
import argparse
import csv
import json
import math
import os

import numpy as np


def metrics_a(d):
    s = json.load(open(os.path.join(d, "summary.json")))
    return {"first_detection_m": s["first_detection"]["dist_centre"], "speed_mae_mps": s["speed"]["mae"]}


def metrics_c(d):
    rows = [r for r in csv.DictReader(open(os.path.join(d, "ticks.csv"))) if r["phase"] == "run"]
    g = np.array([float(r["gap_err_true"]) for r in rows])
    p = np.array([float(r["perception_err"]) for r in rows])
    return {"gap_err_rms_m": math.sqrt(np.nanmean(g ** 2)), "perception_abs_mean_m (info)": float(np.nanmean(np.abs(p)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=["A", "C"])
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--var", nargs="+", required=True)
    a = ap.parse_args()
    f = metrics_a if a.cls == "A" else metrics_c
    ref, var = [f(d) for d in a.ref], [f(d) for d in a.var]
    ok = True
    for k in ref[0]:
        r, v = np.array([x[k] for x in ref]), np.array([x[k] for x in var])
        sd, margin = r.std(ddof=1), 0.1 * abs(r.mean())
        diff = abs(v.mean() - r.mean())
        verdict = "info" if "(info)" in k else ("PASS" if diff <= margin else "FAIL")
        ok = ok and verdict != "FAIL"
        print("%s: ref %.4f (sd %.4f, n=%d)  variant %.4f (sd %.4f, n=%d)  |diff| %.4f  margin %.2f  %s" % (
            k, r.mean(), sd, len(r), v.mean(), v.std(ddof=1) if len(v) > 1 else float("nan"), len(v), diff, margin, verdict))
    print("overall:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
