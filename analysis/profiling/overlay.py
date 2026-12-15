"""Overlay detector boxes (green) and the projected GT box (red) on zoomed crops of selected frames.
python -m analysis.profiling.overlay --model gdino_base --tag cloud --frames-dir DIR --gt DIR/gt_frames.csv --raw RAW --out PNG --dists 221 150 100 70"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="cloud")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dists", type=float, nargs="+", default=[221, 150, 100, 70])
    a = ap.parse_args()
    g = pd.read_csv(os.path.join(a.frames_dir, "gt_frames.csv")).set_index("cap_idx")
    d = pd.read_csv(os.path.join(a.raw, "all_%s.csv" % a.model), keep_default_na=False)
    d = d[(d.phase == "acc") & (d.tag == a.tag)].set_index("cap_idx")
    panels = []
    for dist in a.dists:
        i = int((g.dist_cam_surface_m - dist).abs().idxmin())
        img = cv2.imread(os.path.join(a.frames_dir, "cap_%05d.png" % i))
        x0, y0, x1, y1 = 300, 140, 500, 240
        crop = cv2.resize(img[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

        def box(b, col):
            p1 = (int((b[0] - x0) * 3), int((b[1] - y0) * 3)); p2 = (int((b[2] - x0) * 3), int((b[3] - y0) * 3))
            cv2.rectangle(crop, p1, p2, col, 1)
        r = g.loc[i]
        box((r.gt_x1, r.gt_y1, r.gt_x2, r.gt_y2), (0, 0, 255))
        for x in json.loads(d.loc[i].detections):
            box((x["x1"], x["y1"], x["x2"], x["y2"]), (0, 255, 0))
        cv2.putText(crop, "%s f%d %.0fm" % (a.model, i, r.dist_cam_surface_m), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        panels.append(crop)
    out = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])]) if len(panels) >= 4 else np.hstack(panels)
    cv2.imwrite(a.out, out, [cv2.IMWRITE_PNG_COMPRESSION, 9])


if __name__ == "__main__":
    main()
