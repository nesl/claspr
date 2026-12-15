"""Phantom-brake report over finished SB runs (offline, from the logs).

    python -m analysis.phantom_report --roots /home/pragya/claspr/results/SB results/SB --out-prefix results/summaries/phantom_brake

Definitions (see analysis/phantom.py): rule A = any frame of the firing set has no IoU>=0.3 match with the projected GT box;
rule B = A or the earliest firing frame is farther than the rung's r50, the largest 10 m distance bin (distance = ego y minus
obstacle y at capture) in which at least half of all frames of that model and obstacle (pooled over every run found) are true hits.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from analysis import phantom as P

BIN = 10.0


def r50(frames):
    """frames: list of (dist, true_hit). Largest bin upper edge with >= 50 % true hits and >= 5 frames; None if none."""
    b = defaultdict(list)
    for d, t in frames:
        b[int(d // BIN)].append(t)
    ok = [k for k, v in b.items() if len(v) >= 5 and np.mean(v) >= 0.5]
    return (max(ok) + 1) * BIN if ok else None


def classify(fr, fire):
    """Describe the unmatched firing detections: wrong class / stray box / mislocalised."""
    byid = {f["frame_id"]: f for f in fr}
    kinds = []
    for i in fire:
        f = byid.get(i)
        if not f or f["true_hit"]:
            continue
        q = P.qualifying(f["dets"])
        if not q:
            kinds.append("no qualifying box")
            continue
        for d in q:
            io = P.iou([d["x1"], d["y1"], d["x2"], d["y2"]], f["gt"]) if f["gt"] else 0.0
            kinds.append("%s %s" % (d["cls"], "mislocalised (0<IoU<0.3)" if io > 0 else ("stray box (IoU 0)" if f["gt"] else "obstacle not visible")))
    return sorted(set(kinds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["/home/pragya/claspr/results/SB", "results/SB",
                                                          "/home/pragya/claspr-wt/orin/results/real_screen/SB"])
    ap.add_argument("--labels", nargs="+", default=["screen2", "k2w05", "fm1", "fm1k1"])
    ap.add_argument("--out-prefix", default="results/summaries/phantom_brake")
    a = ap.parse_args()
    runs = []
    for root in a.roots:
        for lab in a.labels:
            for d in sorted(glob.glob(os.path.join(root, "*_%s" % lab))):
                if os.path.exists(os.path.join(d, "summary.json")) and os.path.exists(os.path.join(d, "server_frames.csv")):
                    runs.append((d, lab))
    per = []
    pool = defaultdict(list)
    for d, lab in runs:
        meta, fr, res = P.run_phantom(d)
        meta["model"] = meta["model"] + ("-orin-trt" if "orin" in meta["tier"] else "")   # real Orin TensorRT is its own rung
        key = (meta["model"], meta["obstacle"])
        pool[key] += [(f["dist"], f["true_hit"]) for f in fr]
        per.append({"d": d, "lab": lab, "meta": meta, "fr": fr, "res": res})
    rm = {k: r50(v) for k, v in pool.items()}
    rows = []
    for r in per:
        m, res = r["meta"], r["res"]
        row = {"run_id": m["run_id"], "label": r["lab"], "model": m["model"], "speed_mph": int(m["speed_mph"]),
               "obstacle": m["obstacle"], "tier": "device" if m.get("emulated") else m["tier"], "network": m["network"],
               "k": m.get("trigger_k"), "braked": int(res is not None)}
        lim = rm[(m["model"], m["obstacle"])]
        if res:
            far = lim is not None and res["first_fire_dist_m"] > lim
            row.update({"phantom_A": int(res["phantom_nomatch"]), "far_range": int(far),
                        "phantom_B": int(res["phantom_nomatch"] or far), "n_matched": res["n_fire_matched"],
                        "n_unmatched": res["n_fire_unmatched"], "fire_dist_m": res["first_fire_dist_m"],
                        "r50_m": lim, "kinds": "; ".join(classify(r["fr"], res["fire_frames"]))})
        rows.append(row)
    os.makedirs(os.path.dirname(a.out_prefix), exist_ok=True)
    with open(a.out_prefix + "_runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    g = defaultdict(list)
    for r in rows:
        g[(r["model"], r["obstacle"], r["speed_mph"], r["tier"], r["network"], r["label"])].append(r)
    L = ["# Phantom-brake metric", "",
         "A brake is a **phantom brake** under rule A when any frame of the firing set (the frames the trigger counted) has no qualifying detection "
         "(class car/motorcycle/bicycle/person, box centre x in 300-500 px, conf > 0.3) with IoU >= 0.3 against the projected ground-truth obstacle box. "
         "Rule B adds: the earliest firing frame is farther than the rung's **r50**, the largest 10 m distance bin in which at least half of all frames "
         "of that model and obstacle (pooled over every run in this report) are true hits. GT box: camera pose from the logged ego location, fixed heading "
         "and mount; static obstacle pose + bounding box (configs/obstacle_bbox.json; walker box centre raised by its half height after validation against detector boxes). "
         "Occlusion is not modelled. Runs with no brake are not counted. Source: " + ", ".join(a.roots) + ".", "",
         "r50 per model and obstacle (m): " + ", ".join("%s/%s %s" % (k[0], k[1], rm[k]) for k in sorted(rm)), "",
         "| model | obstacle | mph | tier | net | label | k | runs | braked | phantom A | phantom A rate | phantom B (A or far) | far-range only | unmatched / firing frames |", "|" + "---|" * 14]
    for k in sorted(g, key=lambda k: (k[0], k[1] != "car", k[2], k[3], k[4], k[5])):
        v = g[k]
        b = [r for r in v if r["braked"]]
        if not b:
            continue
        A = sum(r["phantom_A"] for r in b); B = sum(r["phantom_B"] for r in b); far = sum(1 for r in b if r["far_range"] and not r["phantom_A"])
        L.append("| %s | %s | %d | %s | %s | %s | %s | %d | %d | %d | %.2f | %d | %d | %d / %d |" % (
            k[0], k[1], k[2], k[3], k[4], k[5], v[0]["k"], len(v), len(b), A, A / len(b), B, far,
            sum(r["n_unmatched"] for r in b), sum(r["n_matched"] + r["n_unmatched"] for r in b)))
    ph = [r for r in rows if r.get("phantom_A")]
    L += ["", "## What the rule-A phantom brakes are", ""]
    cnt = defaultdict(int)
    for r in ph:
        for kd in (r["kinds"].split("; ") if r["kinds"] else ["(none)"]):
            cnt[(r["model"], r["obstacle"], kd)] += 1
    for k in sorted(cnt):
        L.append("- %s / %s: %s in %d run(s)" % (k[0], k[1], k[2], cnt[k]))
    if not ph:
        L.append("- none")
    open(a.out_prefix + ".md", "w").write("\n".join(L) + "\n")
    print(len(rows), "runs;", len(ph), "rule-A phantom brakes of", sum(r["braked"] for r in rows), "brakes")


if __name__ == "__main__":
    main()
