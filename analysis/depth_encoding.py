"""Depth encoding comparison on saved float32 depth frames (see runners/depth_dump.py).

usage: python -m analysis.depth_encoding --cls A|C --dir DEPTH_DIR [--ego-half-length M]

Encodings: ref = 16-bit PNG over 1000 m (current); a = clip 150 m, 16-bit; b = a with 2x subsampling (ROI scaled);
c = clip 150 m, 8-bit. The distance estimate is the median depth in a region of the target (Class A: central 20% of
the ground-truth box, as the server does for a detection; Class C: a patch on the leader's rear face, placed from the
ground-truth bumper gap). Error is reported against the reference estimate and against the ground-truth axial depth. Frames where the reference estimate is more than 3 m from the ground truth (target
occluded by a nearer object or box misplaced) are dropped from the ground-truth columns and counted.
"""
import argparse
import csv
import math
import os

import cv2
import numpy as np

from runners.sa.geom import central_depth

FAR = 999.0


def quantise(d, far, bits):
    top = 2 ** bits - 1
    return np.rint(np.clip(d, 0, far) / far * top) / top * far


def png_bytes(d, far, bits):
    top = 2 ** bits - 1
    q = np.clip(np.rint(np.clip(d, 0, far) / far * top), 0, top).astype(np.uint16 if bits == 16 else np.uint8)
    return len(cv2.imencode(".png", q, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1])


def variants(d):
    """name -> (decoded depth at its own resolution, scale vs full resolution, PNG bytes)"""
    a = quantise(d, 150.0, 16)
    return {"ref_16bit_1000m": (quantise(d, 1000.0, 16), 1, png_bytes(d, 1000.0, 16)),
            "a_16bit_150m": (a, 1, png_bytes(d, 150.0, 16)),
            "b_16bit_150m_half": (a[::2, ::2], 2, png_bytes(d[::2, ::2], 150.0, 16)),
            "c_8bit_150m": (quantise(d, 150.0, 8), 1, png_bytes(d, 150.0, 8))}


def roi_median(d, box):
    """Median of valid depth (0 < d < far plane) in box (x1, y1, x2, y2) given in this array's pixels."""
    h, w = d.shape
    x1, y1, x2, y2 = int(max(0, box[0])), int(max(0, box[1])), int(min(w, box[2])), int(min(h, box[3]))
    r = d[y1:y2, x1:x2].ravel()
    r = r[np.isfinite(r) & (r < FAR) & (r > 0)]
    return float(np.median(r)) if r.size else float("nan")


def class_a_target(row, w, h, fov):
    f = w / 2 / math.tan(math.radians(fov / 2))
    box = [float(row[k]) for k in ("gt_x1", "gt_y1", "gt_x2", "gt_y2")]
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    cos = 1 / math.sqrt(1 + ((u - w / 2) / f) ** 2 + ((v - h / 2) / f) ** 2)
    return box, float(row["dist_surface"]) * cos


def class_c_target(row, w, h, fov, ego_half, pitch=15.0, cam_x=1.3, cam_z=1.8, leader_z=1.0):
    """Leader rear-face centre in the pitched camera: pixel row and axial depth from the ground-truth bumper gap."""
    f = w / 2 / math.tan(math.radians(fov / 2))
    gh = float(row["bumper_gap"]) + ego_half - cam_x
    p, dz = math.radians(pitch), cam_z - leader_z
    zax = gh * math.cos(p) + dz * math.sin(p)
    v = h / 2 + f * (dz * math.cos(p) - gh * math.sin(p)) / zax
    return [w / 2 - 15, v - 5, w / 2 + 15, v + 5], zax


def stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {"n": len(x), "mean": x.mean(), "sd": x.std(), "rms": math.sqrt(np.mean(x ** 2)), "max_abs": np.abs(x).max()}


def evaluate(cls, d, rows, scn):
    out = {}
    sizes = {}
    for r in rows:
        depth = np.load(os.path.join(d, r["file"]))
        h, w = depth.shape
        if cls == "A":
            box, gt = class_a_target(r, w, h, scn["fov"])
        else:
            box, gt = class_c_target(r, w, h, scn["fov"], scn["ego_half"])
        for name, (dec, s, nb) in variants(depth).items():
            if cls == "A":
                est = central_depth(dec, [b / s for b in box], 0.2)
            else:
                est = roi_median(dec, [b / s for b in box])
            o = out.setdefault(name, {"est": [], "gt": [], "bytes": []})
            o["est"].append(est)
            o["gt"].append(gt)
            o["bytes"].append(nb)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=["A", "C"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--ego-half-length", type=float, default=2.45)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.dir, "gt.csv"))))
    res = evaluate(a.cls, a.dir, rows, {"fov": a.fov, "ego_half": a.ego_half_length})
    ref = np.array(res["ref_16bit_1000m"]["est"])
    gt = np.array(res["ref_16bit_1000m"]["gt"])
    print("class %s, %d frames, GT range %.1f to %.1f m" % (a.cls, len(rows), np.nanmin(gt), np.nanmax(gt)))
    vis = np.abs(ref - gt) < 3.0
    print("target visible in the reference (|ref - GT| < 3 m): %d of %d frames" % (vis.sum(), len(ref)))
    print("| variant | PNG kB mean | est - ref, all frames: mean / rms / max abs (m) | est - ref, visible frames: rms / max abs (m) "
          "| est - GT, visible frames: mean / sd / rms (m) |")
    print("|---|---|---|---|---|")
    for name, o in res.items():
        est = np.array(o["est"])
        da, dv, dg = stats(est - ref), stats((est - ref)[vis]), stats((est - gt)[vis])
        print("| %s | %.1f | %+.4f / %.4f / %.4f | %.4f / %.4f | %+.3f / %.3f / %.3f |" % (
            name, np.mean(o["bytes"]) / 1000, da["mean"], da["rms"], da["max_abs"], dv["rms"], dv["max_abs"],
            dg["mean"], dg["sd"], dg["rms"]))
    for lo, hi in ((0, 70), (70, 1000)):
        m = vis & (gt >= lo) & (gt < hi)
        if m.any():
            print("visible frames with GT in [%d, %d) m: n=%d; est-ref rms: %s" % (lo, hi, m.sum(), ", ".join(
                "%s %.4f" % (k.split("_")[0], stats((np.array(o["est"]) - ref)[m])["rms"]) for k, o in res.items() if k[0] != "r")))


if __name__ == "__main__":
    main()
