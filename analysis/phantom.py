"""Phantom-brake metric: does a brake trigger rest on detections that match the ground-truth obstacle?

For every processed frame the GT 2D box of the obstacle is projected into the image (runners/geometry.py) from the camera
pose at capture (ego location logged per frame + constant heading + fixed mount; static obstacle pose and bounding box from the
scenario and configs/obstacle_bbox.json). A frame is a TRUE hit if at least one qualifying detection (class in the target
set, box centre x in the ROI, confidence above the threshold: the same test the server uses) has IoU >= 0.3 with the GT box.
Rule A (no-GT-match): phantom_brake = any frame of the firing set is not a true hit. The firing set is the list of frames
the trigger counted (server_frames.csv trigger_hit_frames, or a replayed set).
Rule B (A + far range): also phantom when the earliest firing frame is farther than the rung's max true-detection range r50
(see analysis/phantom_report.py: largest 10 m distance bin, over all frames of that model and obstacle, in which at least 50 % of frames
are true hits).
"""
import csv
import json
import os

import numpy as np
import yaml

from runners import geometry as geo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = {"car", "motorcycle", "bicycle", "person"}
IOU_T = 0.3
MOUNT = None


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def qualifying(dets, roi=(300, 500), conf=0.3, targets=TARGETS):
    """Detections that can make a frame a hit (server rule: class, ROI centre x, confidence)."""
    return [d for d in dets if d["cls"].lower() in targets and roi[0] <= (d["x1"] + d["x2"]) / 2 <= roi[1] and d["conf"] > conf]


def gt_box(ego_xyz, ego_yaw, ob_m, bb_loc, bb_ext, cam_pose, width=800, height=600, fov=60):
    """Projected GT box [x1,y1,x2,y2] (clipped) or None if not visible."""
    mount = geo.tf_matrix(cam_pose["x"], cam_pose["y"], cam_pose["z"], pitch=cam_pose["pitch"])
    cam_m = geo.tf_matrix(ego_xyz[0], ego_xyz[1], ego_xyz[2], yaw=ego_yaw) @ mount
    pj = geo.project_box(geo.bbox_corners_world(ob_m, bb_loc, bb_ext), cam_m, width, height, fov)
    if not pj["visible"]:
        return None
    return [pj["x1"], pj["y1"], pj["x2"], pj["y2"]]


def frame_true_hit(dets, gt, roi=(300, 500), conf=0.3):
    """(is_true_hit, best_iou_of_qualifying, n_qualifying)."""
    q = qualifying(dets, roi, conf)
    if gt is None:
        return False, 0.0, len(q)
    best = max([iou([d["x1"], d["y1"], d["x2"], d["y2"]], gt) for d in q] or [0.0])
    return best >= IOU_T, best, len(q)


def phantom_flags(fire_ids, true_hit):
    """fire_ids: frames of the firing set; true_hit: {frame_id: bool}. Returns counts and rule-A flag."""
    m = sum(1 for f in fire_ids if true_hit.get(f))
    u = len(fire_ids) - m
    return {"phantom_nomatch": bool(fire_ids) and u > 0, "n_fire_matched": m, "n_fire_unmatched": u}


def _rd(p):
    return list(csv.DictReader(open(p)))


def run_frames(d, scn=None):
    """Per processed frame: dict(frame_id, dist, gt, dets, true_hit, iou, n_q). dist = ego y minus obstacle y at capture."""
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    scn = scn or meta["scenario_config"]
    bbs = json.load(open(os.path.join(ROOT, "configs/obstacle_bbox.json")))
    bb = bbs[meta["obstacle"]]
    s = scn["obstacle"]["spawn"]
    ob_m = geo.tf_matrix(s["x"], s["y"], s["z"], yaw=s["yaw"])
    cam = scn["camera"]
    fr = {int(r["frame_id"]): r for r in _rd(os.path.join(d, "frames.csv"))}
    out = []
    for r in _rd(os.path.join(d, "server_frames.csv")):
        i = int(r["frame_id"])
        if i not in fr:
            continue
        f = fr[i]
        ego = (float(f["capture_x"]), float(f["capture_y"]), float(f["capture_z"]))
        gt = gt_box(ego, scn["ego"]["spawn"]["yaw"], ob_m, bb["location"], bb["extent"], cam["pose"], cam["width"], cam["height"], cam["fov"])
        dets = json.loads(r["detections"]) if r["detections"] else []
        th, bi, nq = frame_true_hit(dets, gt, scn["detector"]["roi_center_x_px"], scn["detector"]["conf"])
        out.append({"frame_id": i, "dist": ego[1] - s["y"], "gt": gt, "dets": dets, "true_hit": th, "iou": bi, "n_q": nq,
                    "hit": r["hit"] == "1", "fire": r.get("trigger_hit_frames", "")})
    return meta, out


def run_phantom(d):
    """Rule-A phantom metric for the logged trigger of a run (None if the run had no brake)."""
    meta, fr = run_frames(d)
    fire = None
    for f in fr:
        if f["fire"]:
            fire = json.loads(f["fire"])
    if not fire:
        return meta, fr, None
    th = {f["frame_id"]: f["true_hit"] for f in fr}
    res = phantom_flags(fire, th)
    res["fire_frames"] = fire
    byid = {f["frame_id"]: f for f in fr}
    res["first_fire_dist_m"] = max(byid[i]["dist"] for i in fire if i in byid)
    return meta, fr, res
