"""Write results/summaries/sd_empirical.md (the morning-report section) from sd_empirical_runs.csv / sd_empirical_table.csv.
    python -m runners.sd.emp_report"""
import csv
import os

import yaml

from runners.sd import empirical as E
from runners.sd.build import ROOT, load_cfg
from runners.sd.network import NetworkState

OUT = os.path.join(ROOT, "results", "summaries")
CANDS = [("yolo11m", "device_orin"), ("yolo11x", "edge_a6000"), ("yoloworld", "edge_a6000"), ("gdino_tiny", "edge_a6000"), ("yolo11m", "edge_a6000")]


def f(x, nd=1):
    return "-" if x in (None, "") else ("%.*f" % (nd, float(x)))


def main():
    runs = list(csv.DictReader(open(os.path.join(OUT, "sd_empirical_runs.csv"))))
    tab = E.load_table(os.path.join(OUT, "sd_empirical_table.csv"))
    L = ["# SD empirical EMERGENCY table (policy arbiter_emp)", "",
         "Source: %d SB / SB_long / Orin-real-screen runs (car and person obstacles, all tiers) found under the main checkout and the sb, orin, sbl and h100 worktrees; "
         "%d car-obstacle runs enter the table. NO SD episodes were used, so the Friday sweep is out-of-sample." % (
             len(runs), sum(int(r["n"]) for r in tab)), "",
         "Per run: the logged frames of the screen (server_frames.csv hit flags, frames.csv capture times, delays.csv down-link delays) are replayed through the "
         "common SD trigger rule k=2, W=0.5 s (analysis/trigger_resummary.process_run, exact for rules at least as loose as the logged one: screen2 used k=3, W=0.3 s). "
         "`trigger distance` = bumper distance to the obstacle when the brake command is received; `lag` = first positive frame to brake received. "
         "A run whose frames never satisfy the rule counts as a failure (no brake). Emulated-device runs (`device_emul`, edge placement with Orin latency padding) are excluded "
         "because their latency is not the Orin's; so is yolo11m@edge_a6000 (only measured as emulated device), which therefore has no cell and cannot be chosen by arbiter_emp.", "",
         "## Cells (car obstacle)", "",
         "| rung@placement | net | mph | n | braked | trigger distance m mean (p10/p50/p90) | P(distance >= 50 m) | lag s mean (p10/p50/p90) | P(lag <= 0.3 s) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in tab:
        L.append("| %s@%s | %s | %d | %d | %d | %s (%s/%s/%s) | %s | %s (%s/%s/%s) | %s |" % (
            r["rung"], r["placement"], r["network"], r["mph"], r["n"], r["n_braked"], f(r["mean_m"]), f(r["p10_m"]), f(r["p50_m"]), f(r["p90_m"]),
            f(r["p_before_50"], 2), f(r["lag_mean_s"], 2), f(r["lag_p10_s"], 2), f(r["lag_p50_s"], 2), f(r["lag_p90_s"], 2), f(r["p_lag_le_30"], 2)))
    L += ["", "P(brake received before X m) for X = 20..80 m is in sd_empirical_table.csv (columns p_before_X, plus p_lag_le_T for T = 0.10..1.00 s). "
          "At 40 and 60 mph every YOLO-class cell has P(distance >= 80 m) of about 1: the SB obstacle is detectable from 85 to 100 m, so the distance statistic saturates for the late-reveal "
          "ranges of SD (45 to 60 m) and cannot rank the choices there.", "",
          "## Why the selection statistic is the trigger lag, not the trigger distance", "",
          "The SD obstacle appears at 45 to 60 m. A choice's SB trigger distance (85 to 100 m for yolo11m/x, 135 to 175 m for yoloworld and gdino_tiny) measures how early the obstacle becomes detectable, "
          "which is irrelevant once the obstacle only appears at 50 m. What carries over is the time a choice needs, once the obstacle is visible, to produce the second positive and deliver the brake "
          "(the lag). arbiter_emp therefore maximises the shrunk probability that the brake is received within t_crit = (gap - v^2/(2 a) - margin) / v (a = 6 m/s^2, margin = 3 m, "
          "SD.yaml EMERGENCY deadline parameters), with no deadline-feasibility gating and no 40 ms floor. Shrinkage m = 3 toward the table-wide mean, minimum n = 3, speed interpolated "
          "linearly between the 40 and 60 mph cells (SD cruise 24 m/s = 53.7 mph, flagged when extrapolated), network falls back to any measured network of the same (rung, placement). "
          "If the stop is already infeasible (t_crit <= 0) the lowest mean lag wins. A 0.10 hysteresis on the score avoids flapping.", "",
          "## What the table says at SD speed (24 m/s, wifi)", "",
          "| gap m | t_crit s | choice | P(lag <= t_crit) shrunk | mean lag s | n |", "|---|---|---|---|---|---|"]
    T = E.EmpiricalTable(tab, decel=6.0, margin_m=3.0)
    for g in (45, 50, 55, 60, 70, 90):
        best, det = T.select([c for c in CANDS], "wifi", 24.0, g)
        for d in sorted(det, key=lambda d: -d["score"]):
            L.append("| %d | %.2f | %s@%s%s | %.2f | %s | %.1f%s |" % (g, d["t_crit_s"], d["rung"], d["placement"], " **(chosen)**" if (d["rung"], d["placement"]) == best else "",
                                                                  d["score"], f(d["mean_lag_s"], 2), d["n"], " (extrapolated)" if d["extrapolated"] else ""))
    L += ["", "## Coverage and gaps", "",
          "- Measured at 40 and 60 mph with real placements: yolo11x@edge_a6000 (wifi, 5g, none; also 20 mph), yoloworld@edge_a6000 and gdino_tiny@edge_a6000 (wifi, 5g, none at 40 and 60 mph), "
          "yolo11m@device_orin (40 mph: none, wifi, 5g; 60 mph: none only), yoloworld@device_orin and gdino_tiny@device_orin (40 mph, none, no 60).",
          "- Missing: yolo11m@edge_a6000 (never run with the real server and no padding), anything at 24 m/s itself (interpolated), yolo11m@device_orin at 60 mph for wifi/5g, "
          "all `dynamic` conditions (the arbiter's observed network name is the nearest profile), the cloud placement with the public_cloud trace, car-only (person cells exist but SD's obstacle is a car).",
          "- Orin cells carry the network label of the emulated uplink in the runs; the Orin path itself has no network, so arbiter_emp falls back across networks for it.",
          "- n per cell is 4 to 10: the table is coarse; the shrinkage and the minimum-n rule are there for that reason. The 5-rep SB cells at 60 mph on 5g/wifi have a lag sd of about 0.1 s.",
          "- Leakage: the table uses no SD episode. The hit-rate check (sd_hitrate.md) uses SD sweep frames but only to test a hypothesis, not to build the table.", ""]
    open(os.path.join(OUT, "sd_empirical.md"), "w").write("\n".join(L))
    print("\n".join(L[-40:]))


if __name__ == "__main__":
    main()
