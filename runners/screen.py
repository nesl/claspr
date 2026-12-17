"""Untimed accuracy screen of detectors and VLM decisions on the saved SB ground-truth frames.

    python -m runners.screen det yolo26n rfdetr_small ... [--stride 20]
    python -m runners.screen vlm qwen35_2b qwen35hf_2b ...  [--stride 20]

Frames: every `stride`-th frame of every results/frames/SB_* run (gt_frames.csv has the GT box of the obstacle).
det: hit = a SB-class detection with IoU >= 0.5 (and >= 0.3) with the GT box, recall by obstacle distance bin.
vlm: hit = answer "yes" to the decision prompt, yes rate by distance bin. Frames with gt_visible=0 are the
negatives; a model's false-positive rate is reported only when there are some (n_neg).
Latency columns are logged for information only; this is NOT a timed run (SOP section 7).
Backends are runners.fm.backends.make_backend names; run in the env that holds the model's libraries.
"""
import argparse
import csv
import glob
import os
import statistics as st

import numpy as np
from PIL import Image

from runners.fm.backends import SB_CLASSES, make_backend
from runners.paths import RESULTS

BINS = ((0, 100), (100, 160), (160, 1e9))


def load_frames(stride):
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "frames", "SB_*", "gt_frames.csv"))):
        d = os.path.dirname(f)
        for i, r in enumerate(csv.DictReader(open(f))):
            if i % stride == 0:
                vis = r["gt_visible"] == "1"
                box = [float(r[k]) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")] if vis else None
                out.append((os.path.join(d, "cap_%05d.png" % int(r["cap_idx"])), box, float(r["dist_cam_surface_m"])))
    return out


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def pct(v, q):
    return float(np.percentile(v, q)) if v else float("nan")


def run(kind, name, frames):
    be = make_backend(name).load()
    be.warmup(3)
    rows = []
    for path, box, dist in frames:
        dets, tim = be.detect(np.array(Image.open(path).convert("RGB")))
        if kind == "det":
            best = max([iou([d["x1"], d["y1"], d["x2"], d["y2"]], box) for d in dets if d["cls"] in SB_CLASSES] or [0.0]) if box else 0.0
            hit = [best >= 0.5, best >= 0.3]
        else:
            hit = [bool(dets)]
        rows.append((box is not None, dist, hit, tim.get("prefill_ms"), tim["preprocess_ms"] + tim["model_ms"]))
    return rows


def summarize(name, rows):
    pos = [r for r in rows if r[0]]
    neg = [r for r in rows if not r[0]]
    res = {"model": name, "n_pos": len(pos), "n_neg": len(neg)}
    for k in range(len(rows[0][2])):
        lab = "hit%d" % k
        res[lab] = sum(r[2][k] for r in pos) / len(pos)
        for lo, hi in BINS:
            b = [r for r in pos if lo <= r[1] < hi]
            res["%s_d%d" % (lab, lo)] = sum(r[2][k] for r in b) / len(b) if b else float("nan")
        res["fp_rate%d" % k] = sum(r[2][k] for r in neg) / len(neg) if neg else float("nan")
    ttft = [r[3] for r in rows if r[3] is not None]
    res.update(ttft_ms_p50=pct(ttft, 50), total_ms_p50=pct([r[4] for r in rows], 50), total_ms_p90=pct([r[4] for r in rows], 90))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["det", "vlm"])
    ap.add_argument("models", nargs="+")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = load_frames(a.stride)
    print("frames", len(frames), "negatives", sum(f[1] is None for f in frames), flush=True)
    for m in a.models:
        res = summarize(m, run(a.kind, m, frames))
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(res))
            if new:
                w.writeheader()
            w.writerow(res)
        print(res, flush=True)
