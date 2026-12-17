"""Build the three frame sets + ground truth for the ablation (CPU, env claspr-core).

sb : 248 SB screen2 frames (cloud/device none rep1), GT = projected box + bumper gap (existing dumps, not copied).
sc : frames of the saved SC run videos (video.mp4, 5 fps = every 5th 10 Hz tick; the 30-px HUD strip with the true gap
     is blacked out), GT = bumper_gap and the DNN-pipeline action label from ticks.csv (throttle/brake).
sa : SA cloud rep1 server_detections/*.jpg (800x600), GT = dist_surface from frames.csv (sent_id == file index).
Writes <out>/sc, <out>/sa jpgs plus manifest_<set>.json and gt_<set>.csv next to this file.
"""
import json
import os
import sys

import cv2
import pandas as pd
from runners.paths import RESULTS, SSD

R = RESULTS
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SSD, "vlm_frames")
HERE = os.path.dirname(os.path.abspath(__file__))
BRAKE_THR, THROTTLE_THR = 0.1, 0.4     # action label: brake>0.1 -> brake; throttle>0.4 -> accelerate; else hold


def action(th, br):
    return "brake" if br > BRAKE_THR else "accelerate" if th > THROTTLE_THR else "hold"


def sc():
    man, gt = [], []
    for run in ["moving_cc_sort_pid_yolov8x_r0", "moving_dd_sort_pid_yolov8x_r0", "static_cc_sort_pid_yolov8x_r0",
                "static_dd_sort_pid_yolov8x_r0"]:
        d = "%s/SC/%s/" % (R, run)
        t = pd.read_csv(d + "ticks.csv")
        c = cv2.VideoCapture(d + "video.mp4")
        os.makedirs("%s/sc/%s" % (OUT, run), exist_ok=True)
        k = 0
        while True:
            ok, f = c.read()
            if not ok:
                break
            tick = 5 * k
            row = t[t.tick == tick]
            if len(row) and row.bumper_gap.notna().all():
                r = row.iloc[0]
                f[:32] = 0
                p = "sc/%s/f%03d.jpg" % (run, k)
                cv2.imwrite("%s/%s" % (OUT, p), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
                man.append({"tag": "sc_" + run, "cap_idx": k, "path": "../vlm_frames/" + p})
                gt.append({"tag": "sc_" + run, "cap_idx": k, "gap_m": r.bumper_gap, "ego_speed": r.ego_speed,
                           "tgt_speed": r.tgt_speed, "throttle": r.throttle, "brake": r.brake,
                           "action": action(r.throttle, r.brake)})
            k += 1
    json.dump(man, open(HERE + "/manifest_sc.json", "w"))
    pd.DataFrame(gt).to_csv(HERE + "/gt_sc.csv", index=False)
    print("sc", len(man))


def sa():
    d = R + "/SA/SA_cloud_yolo11x_rep1_run/"
    f = pd.read_csv(d + "frames.csv")
    os.makedirs(OUT + "/sa", exist_ok=True)
    man, gt = [], []
    for fn in sorted(os.listdir(d + "server_detections")):
        if not fn.endswith(".jpg"):
            continue
        i = int(fn[6:11])
        row = f[f.sent_id == i]
        if not len(row):
            continue
        r = row.iloc[0]
        im = cv2.imread(d + "server_detections/" + fn)
        cv2.imwrite("%s/sa/%s" % (OUT, fn), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ov = int(((im[:, :, 1] > 200) & (im[:, :, 2] < 60) & (im[:, :, 0] < 60)).sum() > 150)   # YOLO overlay (green box) present
        man.append({"tag": "sa_rep1", "cap_idx": i, "path": "../vlm_frames/sa/" + fn})
        gt.append({"tag": "sa_rep1", "cap_idx": i, "dist_m": r.dist_surface, "dist_centre_m": r.dist_centre, "overlay": ov,
                   "gt_x1": r.gt_x1, "gt_y1": r.gt_y1, "gt_x2": r.gt_x2, "gt_y2": r.gt_y2})
    json.dump(man, open(HERE + "/manifest_sa.json", "w"))
    pd.DataFrame(gt).to_csv(HERE + "/gt_sa.csv", index=False)
    print("sa", len(man))


if __name__ == "__main__":
    sc(); sa()
