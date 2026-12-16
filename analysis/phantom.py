"""Phantom-brake metric: does a brake trigger rest on detections that match the ground-truth obstacle?

For every processed frame the GT 2D box of the obstacle is projected into the image (runners/geometry.py) from the camera
pose at capture (ego location logged per frame + constant heading + fixed mount; static obstacle pose and bounding box from the
scenario and configs/obstacle_bbox.json). A frame is a TRUE hit if at least one qualifying detection (class in the target
set, box centre x in the ROI, confidence above the threshold: the same test the server uses) has IoU >= 0.3 with the GT box.
Rule A (no-GT-match): phantom_brake = any frame of the firing set is not a true hit. The firing set is the list of frames
the trigger counted (server_frames.csv trigger_hit_frames, or a replayed set).
Rule B (A + far range): also phantom when the earliest firing frame is farther than the rung's max true-detection range r50
(see rung_ranges(): largest 10 m distance bin, over all frames of that model and obstacle, in which at least 50 % of frames
are true hits; also the pooled and leave-one-run-out max true-detection distance).

This is the ONE implementation used by SB, SB_long, the Orin runs and the reports (analysis/phantom_report.py,
analysis/sb_long_summary.py, runners/orin/phantom_offline.py all call into it). Distance is runners.route.along_dist (ego_y -
obstacle_y for SB, projection on the route heading for SB_long). Heading for the camera pose is the route yaw if the scenario has one,
else the ego spawn yaw. Obstacle bbox: logged in client_events.json["obstacle"] when present, else configs/obstacle_bbox.json by
obstacle name. Decision-mode VLM rungs (one synthetic full-frame box) cannot be localised: phantom is n/a (None) for them.
"""
import csv
import json
import os

import numpy as np
import yaml

from runners import geometry as geo
from runners.route import along_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = {"car", "truck", "motorcycle", "bicycle", "person", "vehicle"}   # superset used by FM / Orin rungs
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
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def _obstacle_bbox(d, meta, bbox="logged"):
    """bbox="logged" (default): the box logged in client_events.json when present, else configs/obstacle_bbox.json.
    bbox="config": always configs/obstacle_bbox.json (CARLA logs walker location z=0 = actor origin at the feet, which puts the
    projected GT box 0.93 m too low; the config holds the validated box centre z = extent z)."""
    p = os.path.join(d, "client_events.json")
    if bbox == "logged" and os.path.exists(p):
        ob = json.load(open(p)).get("obstacle")
        if ob and ob.get("bb_loc") and ob.get("bb_ext"):
            return tuple(ob["bb_loc"]), tuple(ob["bb_ext"])
    bb = json.load(open(os.path.join(ROOT, "configs/obstacle_bbox.json")))[meta["obstacle"]]
    return tuple(bb["location"]), tuple(bb["extent"])


def run_frames(d, scn=None, bbox="logged"):
    """Per processed frame: dict(frame_id, dist, gt, dets, true_hit, iou, n_q, fp, hit, fire, gt_area, decision).
    dist = along-route distance to the obstacle at capture; fire = firing-set frame ids on the trigger frame else None;
    fp = target-class boxes (conf > thr) with IoU < 0.1 to the GT box (None for decision-mode rungs)."""
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    scn = scn or meta["scenario_config"]
    bb_loc, bb_ext = _obstacle_bbox(d, meta, bbox)
    s = scn["obstacle"]["spawn"]
    ob_m = geo.tf_matrix(s["x"], s["y"], s["z"], yaw=s["yaw"])
    cam = scn["camera"]
    yaw = scn["route"]["yaw"] if scn.get("route") else scn["ego"]["spawn"]["yaw"]
    roi, conf = scn["detector"]["roi_center_x_px"], scn["detector"]["conf"]
    decision = "decision" in meta["model"]
    fr = {int(r["frame_id"]): r for r in _rd(os.path.join(d, "frames.csv"))}
    out = []
    for r in _rd(os.path.join(d, "server_frames.csv")):
        i = int(r["frame_id"])
        if i not in fr:
            continue
        f = fr[i]
        x, y, z = float(f["capture_x"]), float(f["capture_y"]), float(f["capture_z"])
        gt = gt_box((x, y, z), yaw, ob_m, bb_loc, bb_ext, cam["pose"], cam["width"], cam["height"], cam["fov"])
        dets = json.loads(r["detections"]) if r["detections"] else []
        th, bi, nq = frame_true_hit(dets, gt, roi, conf)
        tgt = [dd for dd in dets if dd["cls"].lower() in TARGETS and dd["conf"] > conf]
        fp = sum(1 for dd in tgt if gt is None or iou([dd["x1"], dd["y1"], dd["x2"], dd["y2"]], gt) < 0.1)
        area = (gt[2] - gt[0]) * (gt[3] - gt[1]) if gt else 0.0
        out.append({"frame_id": i, "dist": along_dist(scn, x, y), "gt": gt, "dets": dets, "true_hit": th and not decision,
                    "iou": bi, "n_q": nq, "fp": None if decision else fp, "hit": r["hit"] == "1", "gt_area": area,
                    "decision": decision,
                    "fire": json.loads(r["trigger_hit_frames"]) if r.get("trigger_hit_frames") else None})
    return meta, out


def firing_set(fr):
    fire = None
    for f in fr:
        if f["fire"]:
            fire = f["fire"]
    return fire


def run_phantom(d, bbox="logged"):
    """Rule-A phantom metric for the logged trigger of a run: (meta, frames, result or None if no brake / decision mode)."""
    meta, fr = run_frames(d, bbox=bbox)
    fire = firing_set(fr)
    if not fire or (fr and fr[0]["decision"]):
        return meta, fr, None
    th = {f["frame_id"]: f["true_hit"] for f in fr}
    res = phantom_flags(fire, th)
    res["fire_frames"] = fire
    byid = {f["frame_id"]: f for f in fr}
    res["first_fire_dist_m"] = max(byid[i]["dist"] for i in fire if i in byid)
    res["firing_matches"] = [bool(th.get(i)) for i in fire]
    res["phantom_none_matched"] = not any(res["firing_matches"])      # the stricter legacy (Orin) reading
    return meta, fr, res


BIN = 10.0


def r50(frames):
    """frames: list of (dist, true_hit). Upper edge of the largest 10 m bin with >= 50 % true hits and >= 5 frames."""
    b = {}
    for d, t in frames:
        b.setdefault(int(d // BIN), []).append(t)
    ok = [k for k, v in b.items() if len(v) >= 5 and np.mean(v) >= 0.5]
    return (max(ok) + 1) * BIN if ok else None


def rung_ranges(per_run):
    """per_run {run_dir: (meta, frames)} -> {model: {"max_true": pooled max distance of a true-hit frame, "r50": ...}}."""
    pooled = {}
    for rid, (meta, fr) in per_run.items():
        pooled.setdefault(meta["model"], []).extend(fr)
    res = {}
    for m, fr in pooled.items():
        hits = [f["dist"] for f in fr if f["true_hit"]]
        res[m] = {"max_true": max(hits) if hits else None,
                  "r50": None if ("decision" in m or not fr) else r50([(f["dist"], f["true_hit"]) for f in fr])}
    return res


def loo_max_true(per_run, d, model):
    """Max true-hit distance of `model` over the other runs (leave-one-run-out), None if there is no other run."""
    hits = [f["dist"] for d2, (m2, f2) in per_run.items() if m2["model"] == model and d2 != d for f in f2 if f["true_hit"]]
    return max(hits) if hits else None
