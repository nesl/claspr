"""SC_stress report: python -m analysis.sc_stress_report results/SC -> results/summaries/sc_stress.md / .csv"""
import csv
import glob
import json
import math
import os
import sys

from analysis.sc2_postprocess import fnum, mean, sd, clean

root = sys.argv[1] if len(sys.argv) > 1 else "results/SC"
out = "results/summaries"
runs = []
for f in sorted(glob.glob(os.path.join(root, "st_*", "summary.json"))):
    s = json.load(open(f))
    if s.get("gap_err_rms") is not None:
        runs.append(s)
RUNGS = ["yolo11m_trt_orin", "yoloworld_orin", "yoloworld_edge", "gdino_tiny_edge", "yolov8x_cloud"]
NETS = ["none", "wifi", "5g"]
M = ["gap_err_rms", "bumper_gap_min", "collision", "ttc_min", "jerk_filt_mean_abs", "jerk_filt_max_abs", "gap_err_cruise_mean", "gap_err_stopped_mean",
     "gap_err_cruise2_mean", "gap_err_hold_low_mean", "hb_recall", "recall_all", "hb_longest_miss_frames", "perc_gap_err_abs_mean", "frame_rate_hz"] + \
    ["lat_%s_%s" % (k, q) for k in ("cap2enc", "encode", "net_up", "orin_net", "orin_rpc", "orin_infer", "decode", "server_compute", "control", "net_down", "apply_wait", "age")
     for q in ("p50", "p90")]
cells = {}
for r in runs:
    cells.setdefault((r.get("rung"), r["network"]), []).append(r)
rows = []
for (rung, net), rs in sorted(cells.items(), key=lambda kv: (RUNGS.index(kv[0][0]) if kv[0][0] in RUNGS else 99, NETS.index(kv[0][1]))):
    d = {"rung": rung, "network": net, "reps": len(rs), "collisions": sum(int(r["collision"]) for r in rs)}
    for m in M:
        v = clean([fnum(r.get(m)) for r in rs])
        v = [x for x in v if not math.isinf(x)] if m != "ttc_min" else v
        d[m], d[m + "_sd"] = mean(v), sd(v)
    rows.append(d)
with open(os.path.join(out, "sc_stress.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for d in rows for k in d}))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(out, "sc_stress_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for d in runs for k in d}))
    w.writeheader()
    w.writerows(runs)


def fm(x, d=1):
    return "-" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else "%.*f" % (d, x)


L = ["# SC_stress results (hard-brake scenario, PID + headway law, default coast fallback)\n",
     "Scenario `configs/scenarios/SC_stress.yaml`: leader launch to 10 m/s, cruise 10 s, HARD BRAKE 10 -> 0 m/s at -6 m/s^2 (1.67 s), stopped 6 s, re-accelerate, cruise, decel to 5, hold, accel to 12 (the profile is logged in every run_meta). "
     "Ego cap 15 m/s, d0 15 m, h 1.5 s, stop_for_vehicles on. Perception rungs are remote detection services, tracking/planning/control on the flash CPU; networks apply on the detector link. "
     "`yolo11m_trt_orin` = real Orin YOLO11m TensorRT FP16 (544x960); `yoloworld_orin` = YOLO-World x v2 PyTorch fp32 on the Orin; `yoloworld_edge`, `gdino_tiny_edge` = A6000 services; `yolov8x_cloud` = v3 cloud perception (reference). "
     "Qwen2.5-VL-7B decision mode gives a whole-frame yes/no without boxes, so there is no distance for the gap law: skipped. n = reps (mean +- sd).\n",
     "## Safety and gap tracking\n",
     "| rung | net | n | gap RMS (m) | min gap (m) | collisions (runs) | min TTC (s) | cruise gap err (m) | stopped gap err (m) | hold 5 m/s gap err (m) | filt jerk mean / max |\n|---|---|---|---|---|---|---|---|---|---|---|"]
for d in rows:
    L.append("| %s | %s | %d | %s +- %s | %s | %d | %s | %s | %s | %s | %s / %s |" % (d["rung"], d["network"], d["reps"], fm(d["gap_err_rms"]), fm(d["gap_err_rms_sd"]),
             fm(d["bumper_gap_min"]), d["collisions"], fm(d["ttc_min"]), fm(d["gap_err_cruise_mean"]), fm(d["gap_err_stopped_mean"]), fm(d["gap_err_hold_low_mean"]),
             fm(d["jerk_filt_mean_abs"]), fm(d["jerk_filt_max_abs"], 0)))
L += ["\n## Perception during the hard-brake window (first 4 s after the brake starts)\n",
      "Recall = fraction of frames with a detection whose distance is within 6 m of the true leader distance (perception error). Longest miss = longest run of consecutive frames without one.\n",
      "| rung | net | n | recall hard-brake window | recall whole run | longest miss (frames) | perception abs err (m) | frame rate (Hz) |\n|---|---|---|---|---|---|---|---|"]
for d in rows:
    L.append("| %s | %s | %d | %s | %s | %s | %s | %s |" % (d["rung"], d["network"], d["reps"], fm(d["hb_recall"], 2), fm(d["recall_all"], 2), fm(d["hb_longest_miss_frames"], 1), fm(d["perc_gap_err_abs_mean"], 2), fm(d["frame_rate_hz"])))
L += ["\n## Capture-to-actuation breakdown (ms, p50 / p90)\n",
      "| rung | net | cap->enc | encode | uplink (net up + detector net) | detector RPC (incl infer) | detector infer | server compute + decode | control | downlink | apply wait | total age |\n|---|---|---|---|---|---|---|---|---|---|---|---|"]
for d in rows:
    g = lambda k, q="p50": d["lat_%s_%s" % (k, q)]
    pr = lambda k: "%s / %s" % (fm(g(k), 0), fm(g(k, "p90"), 0))
    up = lambda q: (g("net_up", q) if not math.isnan(g("net_up", q)) else 0) + (g("orin_net", q) if not math.isnan(g("orin_net", q)) else 0)
    L.append("| %s | %s | %s | %s | %s / %s | %s | %s | %s / %s | %s | %s | %s | %s |" % (d["rung"], d["network"], pr("cap2enc"), pr("encode"), fm(up("p50"), 0), fm(up("p90"), 0),
             pr("orin_rpc"), pr("orin_infer"), fm((g("server_compute") or 0) + (g("decode") or 0), 0), fm((g("server_compute", "p90") or 0) + (g("decode", "p90") or 0), 0), pr("control"), pr("net_down"), pr("apply_wait"), pr("age")))
open(os.path.join(out, "sc_stress.md"), "w").write("\n".join(L) + "\n")
print(len(runs), "runs,", len(rows), "cells")
