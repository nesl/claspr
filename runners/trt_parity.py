"""Parity of TensorRT engines with their PyTorch models on the profile frames (criteria: results/summaries/trt_parity.md).

    python -m runners.trt_parity --frames DIR MODEL [MODEL ...] --out CSV     (MODEL = PyTorch name, engine MODEL_trt; or MODEL:ENGINE_NAME)
Untimed. Run one model per lock hold. CSV rows are appended, one per MODEL.
"""
import argparse
import csv
import os

import numpy as np

from runners.fm.backends import SB_CLASSES, make_backend
from runners.profile import load_frames

BOOT = 2000                      # frame-resampling draws for the matched-fraction 95% CI (seed 0); reported, not part of the verdict
PASS = dict(matched=0.95, iou=0.95, count=0.95, score_diff=0.05, corr=0.95)


def iou(a, b):
    w = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    h = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    inter = max(w, 0) * max(h, 0)
    u = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / u if u > 0 else 0.0


def match(ref, new):
    """Greedy one-to-one matches (IoU >= 0.5, same class), highest IoU first: list of (ref, new, iou)."""
    pairs = sorted(((iou(r, n), i, j) for i, r in enumerate(ref) for j, n in enumerate(new) if r["cls"] == n["cls"]), reverse=True)
    used_r, used_n, out = set(), set(), []
    for v, i, j in pairs:
        if v >= 0.5 and i not in used_r and j not in used_n:
            used_r.add(i), used_n.add(j)
            out.append((ref[i], new[j], v))
    return out


def detections(name, frames):
    be = make_backend(name).load()
    be.warmup(3)
    return [[d for d in be.detect(f)[0] if d["cls"] in SB_CLASSES] for f in frames]


def compare(ref, new):
    ms = [m for r, n in zip(ref, new) for m in match(r, n)]
    n_ref = sum(len(r) for r in ref)
    s_ref = np.array([m[0]["conf"] for m in ms])
    s_new = np.array([m[1]["conf"] for m in ms])
    row = {"n_ref": n_ref, "n_trt": sum(len(n) for n in new), "matched": len(ms) / n_ref if n_ref else float("nan"),
           "iou": float(np.mean([m[2] for m in ms])) if ms else float("nan"),
           "count": float(np.mean([len(r) == len(n) for r, n in zip(ref, new)])),
           "score_diff": float(np.mean(np.abs(s_ref - s_new))) if ms else float("nan"),
           "corr": float(np.corrcoef(s_ref, s_new)[0, 1]) if len(ms) > 2 else float("nan")}
    per = np.array([[len(r), len(match(r, n))] for r, n in zip(ref, new)])
    rng = np.random.default_rng(0)
    boots = [per[i].sum(0) for i in rng.integers(0, len(per), (BOOT, len(per)))]
    rate = [m / n for n, m in (b for b in boots) if n]
    row["matched_ci95"] = "%.3f-%.3f" % tuple(np.percentile(rate, [2.5, 97.5])) if rate else ""
    row["verdict"] = "PASS" if all(row[k] >= v if k != "score_diff" else row[k] < v for k, v in PASS.items()) else "MISMATCH"
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = load_frames(a.frames)
    for spec in a.models:
        ref, _, trt = spec.partition(":")
        trt = trt or ref + "_trt"
        row = {"model": trt, "n_frames": len(frames), **compare(detections(ref, frames), detections(trt, frames))}
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)
