"""Does an engine detect the obstacle later than PyTorch? Criteria: results/summaries/trt_sequence_parity.md.

    python -m runners.seq_parity MODEL [MODEL ...] --out CSV      (MODEL = any runners.fm.backends name)
Untimed. Each model runs once over every frame of every results/frames/SB_* run at conf 0.1; one CSV row per
(model, run) with the first hit and the 3-consecutive-hit trigger at the SB app threshold (0.3) and at 0.1.
"""
import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image

from runners.fm.backends import SB_CLASSES, TARGET_CLASSES, make_backend
from runners.fm.server import is_hit
from runners.paths import RESULTS

ROI = (300, 500)


def runs():
    for f in sorted(glob.glob(os.path.join(RESULTS, "frames", "SB_*", "gt_frames.csv"))):
        d = os.path.dirname(f)
        rows = list(csv.DictReader(open(f)))
        yield os.path.basename(d), d, [(int(r["cap_idx"]), float(r["dist_cam_surface_m"]), r["gt_visible"] == "1") for r in rows]


def first_k(hits, k):
    run = 0
    for i, h in enumerate(hits):
        run = run + 1 if h else 0
        if run >= k:
            return i
    return None


def evaluate(be, name):
    out = []
    for run, d, frames in runs():
        dets = [be.detect(np.array(Image.open(os.path.join(d, "cap_%05d.png" % c)).convert("RGB")))[0] for c, _, _ in frames]
        row = {"model": name, "run": run, "n_frames": len(frames),
               "n_dets": sum(1 for fd in dets for x in fd if x["cls"] in SB_CLASSES)}
        for conf in (0.3, 0.1):
            hits = [is_hit(fd, TARGET_CLASSES, ROI, conf) for fd in dets]
            h1, h3 = first_k(hits, 1), first_k(hits, 3)
            vis = [i for i, f in enumerate(frames) if f[2]]
            row.update({"hit_rate_%s" % conf: float(np.mean([hits[i] for i in vis])) if vis else float("nan"),
                        "first_hit_frame_%s" % conf: "" if h1 is None else h1, "first_hit_m_%s" % conf: "" if h1 is None else frames[h1][1],
                        "trig3_frame_%s" % conf: "" if h3 is None else h3, "trig3_m_%s" % conf: "" if h3 is None else frames[h3][1]})
        out.append(row)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for m in a.models:
        be = make_backend(m)
        be.conf = be.thr = 0.1          # ultralytics / RF-DETR confidence floors
        be.load().warmup(3)
        rows = evaluate(be, m)
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(m, len(rows), "runs; mean hit_rate_0.3 %.3f" % np.mean([r["hit_rate_0.3"] for r in rows]), flush=True)
