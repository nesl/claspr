"""SB_long summary: per-run phantom-brake / false-positive metrics (written into each run's summary.json) and the
per-rung table results/summaries/sb_long.{md,csv} (+ sb_long_runs.csv).

    python -m analysis.sb_long_summary [--root results/SB_long]

Phantom-brake rule (same as analysis/phantom.py of the SB track, here along-route distance so it works on Town04):
  frame true hit = at least one qualifying detection (class in car/motorcycle/bicycle/person, box centre x in the ROI,
  conf > threshold: the server's test) with IoU >= 0.3 against the projected ground-truth box of the obstacle
  (ego location at capture, constant route heading, camera mount, obstacle pose + bbox logged in client_events.json).
  phantom_nomatch (rule A) = any frame of the firing set (server trigger_hit_frames) is not a true hit.
  Beyond range: the earliest firing frame is farther than the rung's max true-detection distance (max distance with a
  GT-matched detection) observed in SB_long itself, computed leave-one-run-out (other reps of the rung) so that a run's own
  firing frames cannot define its range; also reported with all runs pooled and as r50 (largest 10 m distance bin with
  >= 50 % true-hit frames, pooled). phantom_B = rule A or beyond-range (leave-one-out).
  Qwen decision mode returns one full-frame box per 'yes': there is no localisation, so frames cannot be matched to the GT
  and the phantom fields are null for it (n/a).
False positives per frame: target-class boxes with conf > 0.3 and IoU < 0.1 against the GT box (any box if the GT is not
visible), mean over all processed frames (from the server's logged detections, so for all reps, not only the saved-frames rep).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = {"car", "motorcycle", "bicycle", "person"}
IOU_T = 0.3
RUNGS = ["yolo11x", "yoloworld", "gdino_tiny", "gdino_base", "qwen7b_decision"]
CAR_BB = {"loc": (0.0292, 0.0, 0.7359), "ext": (2.3959, 1.0817, 0.7438)}   # tesla model3 (configs/obstacle_bbox.json)
CENSOR_M = 213.0       # SB: obstacle starts at 222 m; a first detection above this is on the first frames (censored)


from analysis.phantom import iou, loo_max_true, rung_ranges, run_frames   # noqa: E402  (single implementation)
from runners.paths import RESULTS, WT


def process(root):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "SB_long_*"))):
        if os.path.exists(os.path.join(d, "summary.json")) and os.path.exists(os.path.join(d, "server_frames.csv")):
            runs[d] = run_frames(d)
    ranges = rung_ranges(runs)
    rows = []
    for d, (meta, fr) in runs.items():
        sm = json.load(open(os.path.join(d, "summary.json")))
        ev = json.load(open(os.path.join(d, "events.json")))
        decision = "decision" in meta["model"]
        loo = loo_max_true(runs, d, meta["model"])
        fire = None
        for f in fr:
            if f["fire"]:
                fire = f["fire"]
        byid = {f["frame_id"]: f for f in fr}
        ph = {"phantom_applicable": not decision, "phantom_nomatch": None, "phantom_n_fire_unmatched": None,
              "phantom_beyond_range": None, "phantom_B": None, "firing_frame_dist_m": None,
              "rung_max_true_range_m": ranges[meta["model"]]["max_true"], "rung_max_true_range_loo_m": loo,
              "rung_r50_m": ranges[meta["model"]]["r50"]}
        if fire:
            fd = [byid[i]["dist"] for i in fire if i in byid]
            ph["firing_frame_dist_m"] = max(fd) if fd else None
        if fire and not decision:
            unm = sum(1 for i in fire if not byid.get(i, {}).get("true_hit"))
            ph["phantom_nomatch"] = unm > 0
            ph["phantom_n_fire_unmatched"] = unm
            far = None if (loo is None or ph["firing_frame_dist_m"] is None) else bool(ph["firing_frame_dist_m"] > loo)
            ph["phantom_beyond_range"] = far           # None until another rep of the rung exists
            ph["phantom_B"] = bool(unm > 0 or far)
        fps = [f["fp"] for f in fr if f["fp"] is not None]
        ph["false_pos_per_frame"] = float(np.mean(fps)) if fps else None
        ph["n_frames_scored"] = len(fr)
        td = [f["dist"] for f in fr if f["true_hit"]]
        ph["first_true_hit_dist_m"] = max(td) if td else None
        sm.update(ph)
        sm["first_trigger_distance_m"] = ev.get("trigger_frame", {}).get("capture_dist_m")
        if fire and sm.get("first_trigger_distance_m") is None and fire:
            tf = byid.get(max(fire))
            sm["first_trigger_distance_m"] = tf["dist"] if tf else None
        json.dump(sm, open(os.path.join(d, "summary.json"), "w"), indent=1)
        rows.append({"run": os.path.basename(d), "model": meta["model"], "rep": meta["rep"], **{k: sm.get(k) for k in COLS}})
    return rows, ranges


COLS = ["end_reason", "first_detection_distance_m", "first_true_hit_dist_m", "first_trigger_distance_m",
        "brake_received_distance_m", "stop_distance_m", "collided", "stop_in_unsafe_zone", "phantom_applicable",
        "phantom_nomatch", "phantom_beyond_range", "phantom_B", "firing_frame_dist_m", "rung_max_true_range_m",
        "rung_max_true_range_loo_m", "rung_r50_m", "false_pos_per_frame", "e2e_ms_p50", "e2e_ms_p90", "frames_sent",
        "frames_dropped", "frames_captured", "n_frames_processed", "sim_wall_ratio", "speed_mph_at_trigger"]


def _m(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _fmt(x, nd=1):
    return "-" if x is None else ("%.*f" % (nd, x) if isinstance(x, float) else str(x))


def table(rows, ranges):
    out = []
    for m in RUNGS:
        rr = [r for r in rows if r["model"] == m]
        if not rr:
            continue
        braked = [r for r in rr if r["brake_received_distance_m"] is not None]
        ph = [r for r in braked if r["phantom_applicable"]]
        sent, drop = _m([r["frames_sent"] for r in rr]), _m([r["frames_dropped"] for r in rr])
        out.append({
            "rung": m, "n": len(rr), "braked": len(braked),
            "first_det_m": _m([r["first_detection_distance_m"] for r in braked]),
            "first_det_min_max": [min([r["first_detection_distance_m"] for r in braked] or [None]) if braked else None,
                                  max([r["first_detection_distance_m"] for r in braked] or [None]) if braked else None],
            "first_true_hit_m": _m([r["first_true_hit_dist_m"] for r in rr]),
            "first_trigger_m": _m([r["first_trigger_distance_m"] for r in braked]),
            "brake_rx_m": _m([r["brake_received_distance_m"] for r in braked]),
            "stop_m": _m([r["stop_distance_m"] for r in braked]),
            "collision": _m([1.0 if r["collided"] else 0.0 for r in rr]),
            "phantom_A": (sum(1 for r in ph if r["phantom_nomatch"]), len(ph)) if ph else None,
            "phantom_B": (sum(1 for r in ph if r["phantom_B"]), len(ph)) if ph else None,
            "max_true_m": ranges.get(m, {}).get("max_true"), "r50_m": ranges.get(m, {}).get("r50"),
            "e2e_p50": _m([r["e2e_ms_p50"] for r in rr]), "e2e_p90": _m([r["e2e_ms_p90"] for r in rr]),
            "sent": sent, "dropped": drop, "fp_frame": _m([r["false_pos_per_frame"] for r in rr]),
            "capped": sum(1 for r in rr if r["end_reason"] == "timeout")})
    return out


def censoring_note():
    """First-detection distance of the same rungs in the original SB (obstacle about 222 m) and whether it was censored."""
    bases = [RESULTS + "/SB", WT + "/sb/results/SB"]
    lines = []
    for m in RUNGS:
        ds = []
        for d in [x for b in bases for x in glob.glob(os.path.join(b, "SB_*_%s_40mph_car_none_rep*" % m))]:
            p = os.path.join(d, "summary.json")
            if os.path.exists(p):
                v = json.load(open(p)).get("first_detection_distance_m")
                if v is not None:
                    ds.append(v)
        lines.append((m, ds))
    return lines


def write(root, out_dir):
    rows, ranges = process(root)
    if not rows:
        print("no runs")
        return
    with open(os.path.join(out_dir, "sb_long_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tb = table(rows, ranges)
    flat = []
    for t in tb:
        f = dict(t)
        f["phantom_A"] = "%d/%d" % t["phantom_A"] if t["phantom_A"] else ""
        f["phantom_B"] = "%d/%d" % t["phantom_B"] if t["phantom_B"] else ""
        f["first_det_min_max"] = "%s-%s" % tuple(_fmt(v) for v in t["first_det_min_max"])
        flat.append(f)
    with open(os.path.join(out_dir, "sb_long.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    L = ["# SB_long: Class B with the obstacle at 400 m", "",
         "Town04 road 49 lane 4 (straight highway lane, 450 m, no steering needed), ego audi.tt 40 mph, static tesla model3 400 m ahead "
         "(origin to origin at spawn; SB relative pose: 0.72 m right of the ego line, yaw +90 deg to the ego), camera 800x600 FOV 60, latest_only, 10 fps, "
         "warm-up 10, trigger k=2 W=0.5 s, SB brake parameters, weather as SB, CARLA Epic headless. Edge placement (model on the A6000, no network). "
         "3 reps (seeds 1001-1003). Distances are along the route in m before the obstacle (origin to origin, as SB); brake rx / stop / first "
         "detection are means over runs where the brake arrived (min-max of first detection in the second column group). "
         "e2e = per-frame send-to-reply (ms), mean of the per-run p50/p90. Source: results/SB_long (run dirs), per-run table sb_long_runs.csv.", "",
         "| rung | runs (braked) | first det (m) mean [min-max] | first true-hit (m) | first trigger (m) | brake rx (m) | stop (m) | collision | "
         "phantom A (no GT match) | phantom B (A or beyond range) | max true range (m) / r50 (m) | e2e p50/p90 (ms) | dropped / sent | FP/frame | capped |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tb:
        pa = "%d/%d" % t["phantom_A"] if t["phantom_A"] else "n/a"
        pb = "%d/%d" % t["phantom_B"] if t["phantom_B"] else "n/a"
        L.append("| %s | %d (%d) | %s [%s-%s] | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s / %s | %s | %d |" % (
            t["rung"], t["n"], t["braked"], _fmt(t["first_det_m"]), _fmt(t["first_det_min_max"][0]), _fmt(t["first_det_min_max"][1]),
            _fmt(t["first_true_hit_m"]), _fmt(t["first_trigger_m"]), _fmt(t["brake_rx_m"]), _fmt(t["stop_m"]), _fmt(t["collision"], 2),
            pa, pb, _fmt(t["max_true_m"]), _fmt(t["r50_m"]), _fmt(t["e2e_p50"], 0), _fmt(t["e2e_p90"], 0), _fmt(t["dropped"], 0),
            _fmt(t["sent"], 0), _fmt(t["fp_frame"], 2), t["capped"]))
    L += ["", "first true-hit = farthest frame with a GT-matched detection (IoU >= 0.3) in the run, whether or not it triggered. "
          "Phantom rules, GT box and the beyond-range definition are in the docstring of analysis/sb_long_summary.py "
          "(max true range is the largest distance with a GT-matched detection over the rung's SB_long frames; beyond-range uses leave-one-run-out). "
          "Qwen decision mode has no localisation (one full-frame box per 'yes'), so phantom and FP/frame are n/a. "
          "Pixel size of the obstacle at 400 m: GT box about 8.5 x 2.7 px (side-on car, gt_frames.csv; a rear view would be about 3.3 x 2.5 px).", ""]
    L.append("## Censoring in the original SB (obstacle at about 222 m)")
    L.append("")
    for m, ds in censoring_note():
        got = [r for r in rows if r["model"] == m and r["first_detection_distance_m"] is not None]
        sbl = ", ".join(_fmt(r["first_detection_distance_m"]) for r in got) or "no detection"
        prof = {"gdino_base": "no SB run; offline profiling (profiling_rungs.md) first detection 220.9 m = the first frames",
                "qwen7b_decision": "no SB run; offline profiling first detection 94.7 m"}
        sb = ", ".join(_fmt(x) for x in ds) or prof.get(m, "no SB 40 mph car run on file")
        if m == "gdino_base":
            ds = [221.0]
        cen = any(x >= CENSOR_M for x in ds)
        L.append("- %s: SB first detection (m) %s%s; SB_long first detection (m) %s." % (
            m, sb, " (CENSORED: detected on the first frames, true range unknown)" if cen else "", sbl))
    L.append("")
    open(os.path.join(out_dir, "sb_long.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results/SB_long"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/summaries"))
    a = ap.parse_args()
    write(a.root, a.out)
