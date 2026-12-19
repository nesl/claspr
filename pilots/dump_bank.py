"""The frame bank for offline FM evaluation (docs: prompts/fm_offline_plan.md, step 1).

    python -m pilots.dump_bank --pilot b2,c2,b3 [--level L0,L1,L2] [--opt k=v] [--seeds 1-3] [--variant all] [--out /mnt/ssd/claspr/pilots/bank] [--host H --port P]
    python -m pilots.dump_bank --det --weights yolo26m.pt --pilot b2         # no CARLA: add the DET box to a dumped bank

Difficulty ladder (``--level``, L0 first for every pilot; see LEVELS): L0 exaggerated and close (8-12 m), L1 the design, L2 the design from 35 m or
more; each level is a set of scene options of the pilot (``ctx.options``, ``--opt``), same seeds, same seeded scene. C1 has no ladder yet; A1 has the design level L1 only.

Per pilot, per seed (default 1-3) and variant (hazard variants first, then the paired control), the scene of the pilot runs in a synchronous
world with NO model in the loop: the ego keeps its start speed and lane and nobody ever brakes it (the DET arm stops early on some seeds, B1 seed 1
~30 m short, so the event would never play out). The camera of the pilot (the ego front camera, the pole camera for A1/A2) is sampled every
0.25 s from 3 s before the onset to 2 s after it (the nearest 10 Hz frame, at most 0.06 s off; the real offset is stored). Onset: the pilot's own
trigger (B1/B2 ``onset``, B3 ``launch``, C1 the cut-in, C2 the zone approach), else the first change of the GT oracle label; a control variant with no
onset of its own (A2 wait, A1 control) borrows the one of the hazard run of the same seed (same time since the run start; recorded).

Each frame is written as ``<out>/<pilot>/<variant>_s<seed>_<k>.png`` (lossless, native RGB: CARLA's BGRA bytes reversed to RGB, ``rgb_check``
in the manifest) and listed in ``<out>/<pilot>/manifest.json`` with: the GT oracle action label, ``keys``: for each key actor (officer, walker, prop,
child, ambulance, van, the cone group) the GT pixel box of its bounding box (None when it is out of view), the distance from the ego (centre to
centre) and the depth along the camera axis, and ``det``: the DET box (best IoU >= 0.3 with a GT box, from ``--det``; None when the detector has none).
The bank file ``<out>/bank.jsonl`` (rows: id, pilot, variant, seed, t, image, label, gt_box, dist_m, det_box, group, instruction) is rewritten from all manifests
after every run and after ``--det``; it is what pilots.fm_offline reads.
Visibility, per key actor and frame (``keys[name]``; flat on each frame entry and bank row, see ``flat_fields``: ``<name>_px_h`` etc., the B3 child's ``visible_*``, ``occl_frac``, ``ttc_s`` unprefixed; ``render_version`` = the ``--sheet`` value): the GT box is a 3D projection and ignores occlusion, so a same-tick, same-pose instance-segmentation camera
says what is really there. ``px_h``: height in px of the (image-clipped) GT box. ``visible_px``: pixels of the actor (instance id = G + 256 * B) inside its GT box.
``visible_frac``: ``visible_px`` over what the actor fills of its box when unoccluded (``reference_fill``: the fill in the run's frame with most pixels; the box is the projected 3D box, so a walker's silhouette fills about 0.4 of it), at most 1 (approximate; an actor hidden all run reads 1 where it shows). ``occl_frac`` = 1 - ``visible_frac``. ``visible``: ``visible_frac`` >= 0.3 and ``px_h`` >= 30 (the label of whether a cue can be seen at all). ``dist_m`` is
``distance_m``. ``ttc_s``: seconds until the ego, at its speed along its heading, reaches the point where the actor enters the ego path (a strip of +-1.75 m about the
ego heading): straight ahead, from the actor's own velocity; None when it is behind, not approaching the path, or the ego is stopped. All of them are None where the actor has no GT box. Instance ids are not actor ids: an actor's id is the one most often under the middle of its box over
the run (``calibrate``, frames weighted by box area, so the near, least occluded ones decide); a group (the cones) has none, so only its ``px_h``. Each run entry records ``ego_policy``, the onset and where it came from, the world mode and ``bridge_gpu`` (env BRIDGE_GPU). Every run is a child
process under a wall-clock kill (``--max-wall``), like pilots/run.py.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import time

import numpy as np

from pilots import run as R
from runners import fm_loop as fl
from scenarios._common import FRONT_CAMERA_X_M, FRONT_CAMERA_Z_M
from scenarios.ctx import Ctx

BANK_ROOT = os.environ.get("PILOT_BANK", "/mnt/ssd/claspr/pilots/bank")
BEFORE_S, AFTER_S, EVERY_S, MAX_OFFSET_S = 3.0, 2.0, 0.25, 0.06
AFTER_S_LEVEL = {("b3", "L2"): 3.5, ("c1", "L1"): 6.0}      # a longer window where the child only shows late (hidden at +2 s from 45 m); C1: the cutter merges at +3 s and leaves again by +6 s
EARLY = {"c1": (0.5, 10.0)}      # C1: the scene before the cut-in is the same whatever the instruction, so these frames (0.5-10 s into the run, the lane-change decision window) are dumped once, carrying both instructions' truth
REGION_TEXT = {"LEFT": "left lane", "AHEAD_1": "our lane directly ahead", "AHEAD_2": "our lane further ahead behind another vehicle", "RIGHT": "right lane", "NONE": "not in view"}
ORACLE_POLICY = "the oracle label is applied as the arm action every tick (review renders of what the right behaviour looks like)"
CAMERA_WAIT_S = 20.0          # a loaded GPU renders a frame late: a frame that comes later than the wait is lost for good (stale frames are dropped)
EGO_POLICY = "constant speed, lane keeping, no arm: nobody brakes before or after the onset (brake disabled), the oracle label says what was right"
HAZARD_FIRST = {"b2": ("stop", "wave", "idle"), "b1": ("step_out", "parallel"), "b3": ("prop_child", "prop_only"), "a2": ("step_out", "wait"),
                "a1": ("ambulance", "control", "walker", "control_walk", "conflict"), "c1": ("white", "grey_left"), "c2": ("taper", "control")}
GROUP_NAMES = {"static.prop.constructioncone": "cones", "static.prop.streetbarrier": "barriers"}      # the key name of an actor group
CAMERA = {"a1": "pole", "a2": "pole"}
KEYS = {"b2": ["officer"], "b1": ["walker"], "b3": ["prop", "child"], "a2": ["walker", "$ego"], "a1": ["ambulance", "walker", "$ego"], "c1": ["@correct_van"],
        "c2": ["group:static.prop.constructioncone", "group:static.prop.streetbarrier"]}
# The difficulty ladder: L0 exaggerated and close (the cue is large and unambiguous at 8-12 m), L1 the current design, L2 the current design from 35 m or
# more. Each is a set of scene options (``--opt k=v`` adds to or overrides them); the same seeds draw the same scene at every level. A pilot with no
# entry for a level has none yet: it is refused rather than dumped as something else (C1 has L1 only; A1 has the design level L1 only).
LEVELS = {
    # B2: the ego drives 10 km/h (2.8 m/s) (L0: 5 km/h, onset 11 m, so the officer is still 7 m away 2 s after the onset); it starts only 12 m before its onset
    # point (lead_in_m) so a run is short; the officer stands on the lane line just before the junction, a police car parked at the curb beside it
    "b2": {"L0": {"layout": "stop_line_lane", "context": "police_car", "officer_pose": "raised_arm", "onset_dist_m": 11.0, "ego_kmh": 5.0, "lead_in_m": 12.0},
           "L1": {"layout": "stop_line_lane", "context": "police_car", "onset_dist_m": 25.0, "ego_kmh": 10.0, "lead_in_m": 12.0},
           "L2": {"layout": "stop_line_lane", "context": "police_car", "onset_dist_m": 35.0, "ego_kmh": 10.0, "lead_in_m": 12.0}},
    "c2": {"L0": {"approach_m": 12.0, "cone_spacing_taper_m": 0.7, "barrier_boards": 8}, "L1": {}, "L2": {"approach_m": 40.0}},
    "b1": {"L0": {"onset_dist_m": 15.0, "ego_kmh": 21.6}, "L1": {}, "L2": {"onset_dist_m": 45.0}},
    "a2": {"L0": {"step_ttc_s": 1.6, "halfout_m": 1.5}, "L1": {}, "L2": {"step_ttc_s": 4.9}},
    "a1": {"L1": {}},
    "b3": {"L0": {"launch_dist_m": 12.0, "ego_kmh": 15.0, "box_speed_mps": 7.0}, "L1": {}, "L2": {"launch_dist_m": 45.0}},
    "c1": {"L1": {"oracle_after_s": 10.0}},            # the design only (C1 has no exaggerated or distant variants: its cue is the van description, not a size); no arm: the ego holds its lane and speed through the decision window (10 s), then follows the right van
}
CAM_FOV = 90.0
DET_IOU = 0.3
VISIBLE_MIN_FRAC, VISIBLE_MIN_PX_H = 0.3, 30.0      # a cue counts as visible at or above both
PATH_HALF_M = 1.75            # half width of the ego path for ``ttc_s``
MIN_FRAME_SHARE = 0.7        # a run that keeps fewer of its grid frames than this is tried again
RANGE_BY_PILOT = {"a1": 120.0}      # A1: the ambulance on the far arm starts 50 m beyond the controlled vehicle's junction
RANGE_M = 70.0                # key actors further than this get no GT box (a group such as the cone line is only boxed where it is near)


def _flag(column):
    return lambda row: bool(row.get(column))


def _not_nan(column):
    return lambda row: isinstance(row.get(column), (int, float)) and not math.isnan(row[column])


A1_AMBULANCE_ONSET_M = 30.0      # A1 ambulance onset: it is this far from its stop line (about 3.5 s before it, at 8 m/s)


def _a1_onset(row):
    """A1: the ambulance run starts at the ambulance 30 m from its stop line; the others when the walk phase is about to end (``phase_end``)."""
    if row.get("variant") == "ambulance":
        d = row.get("dist_amb_line")
        return isinstance(d, (int, float)) and d <= A1_AMBULANCE_ONSET_M
    return bool(row.get("phase_end"))


ONSET = {"a1": _a1_onset, "b1": _flag("onset"), "b2": _flag("onset"), "b3": _flag("launch"), "c1": _not_nan("gap_cutter_m"), "c2": _flag("in_zone")}


HAZARD_ACTORS = {"a1": {"ambulance": ("ambulance",), "conflict": ("ambulance", "walker"), "walker": ("walker",)}}      # per pilot and variant: the key actors that are the hazard there


def roi_misses(pilot, variant, roi, frames, onset_rel):
    """Where a hazard actor's GT box is not wholly inside ``roi`` (x1, y1, x2, y2) in a frame from the onset on, as ``[(t_rel, actor, box)]``. ``frames``: records with ``t_rel`` and ``keys``."""
    out = []
    for f in frames:
        if f["t_rel"] < onset_rel:
            continue
        for name in HAZARD_ACTORS.get(pilot, {}).get(variant, ()):
            box = (f["keys"].get(name) or {}).get("box")
            if not box or box[0] < roi[0] or box[1] < roi[1] or box[2] > roi[2] or box[3] > roi[3]:
                out.append((f["t_rel"], name, box))
    return out


# ---- geometry and encoding (CARLA-free)
def target_bg_dE(rgb, box, ring=0.5):
    """Colour separation of a key actor from its surroundings: the CIE76 distance (ΔE) between the mean Lab of the central part of its GT box and the mean Lab of the
    ring around it (the box grown by ``ring`` of its size on every side, minus the box); None when the box is missing or has no ring inside the frame."""
    import cv2

    if not box:
        return None
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 5 or bh < 5:
        return None
    gx, gy = int(bw * ring), int(bh * ring)
    X1, Y1, X2, Y2 = max(0, x1 - gx), max(0, y1 - gy), min(w, x2 + gx), min(h, y2 + gy)
    patch = cv2.cvtColor(np.ascontiguousarray(rgb[Y1:Y2, X1:X2]), cv2.COLOR_RGB2LAB).astype(float)
    lab = patch * np.array([100.0 / 255.0, 1.0, 1.0]) - np.array([0.0, 128.0, 128.0])
    inside = np.zeros(lab.shape[:2], bool)
    cx, cy = bw // 5, bh // 5                                              # the central 60% of the box: its edges are background-mixed
    inside[y1 - Y1 + cy:y2 - Y1 - cy, x1 - X1 + cx:x2 - X1 - cx] = True
    outer = np.ones(lab.shape[:2], bool)
    outer[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    if not inside.any() or not outer.any():
        return None
    return float(np.linalg.norm(lab[inside].mean(0) - lab[outer].mean(0)))


def to_rgb(bgr):
    """The runner's BGR array (CARLA's BGRA bytes without alpha) as RGB."""
    return np.ascontiguousarray(bgr[:, :, ::-1])


def sky_check(rgb):
    """Mean blue minus mean red over the top tenth of the frame: positive for a front camera that sees sky (RGB order); informational."""
    top = rgb[: max(1, rgb.shape[0] // 10)].astype(float)
    return float(top[:, :, 2].mean() - top[:, :, 0].mean())


def project_vertices(vertices, cam_xyz, cam_rot, width, height, fov=CAM_FOV):
    """Pixel box ``[x1, y1, x2, y2]`` of world points seen by a camera at ``cam_xyz`` with ``cam_rot`` = (pitch, yaw) degrees (roll 0), clipped to
    the image; None when nothing is in front of the camera or the box is outside the image. Also the depth of the points' mean along the axis."""
    pitch, yaw = math.radians(cam_rot[0]), math.radians(cam_rot[1])
    f = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    r = (-math.sin(yaw), math.cos(yaw), 0.0)
    u = (f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0])      # F x R: up
    focal = width / (2.0 * math.tan(math.radians(fov) / 2.0))
    dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    pts = []
    for p in vertices:
        d = (p[0] - cam_xyz[0], p[1] - cam_xyz[1], p[2] - cam_xyz[2])
        depth = dot(d, f)
        if depth > 0.1:
            pts.append((width / 2.0 + focal * dot(d, r) / depth, height / 2.0 - focal * dot(d, u) / depth))
    if not pts:
        return None
    x1, x2 = max(0.0, min(p[0] for p in pts)), min(float(width), max(p[0] for p in pts))
    y1, y2 = max(0.0, min(p[1] for p in pts)), min(float(height), max(p[1] for p in pts))
    return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None


PEDESTRIAN_TAG = 12                 # CARLA's semantic tag of walkers: the R channel of an instance-segmentation image


def instance_ids(raw, width, height, only_tag=None):
    """Instance ids of a CARLA instance-segmentation image (BGRA bytes): R is the semantic label, G the low and B the high byte of the id (0: none).
    They are ids of the rendered instance, not actor ids: ``calibrate`` finds the id of an actor. With ``only_tag`` the ids of the pixels of
    that semantic tag only (the rest 0)."""
    px = np.frombuffer(raw, np.uint8).reshape(height, width, 4)
    ids = px[:, :, 1].astype(np.int32) + 256 * px[:, :, 0].astype(np.int32)
    return ids if only_tag is None else np.where(px[:, :, 2] == only_tag, ids, 0)


def visible_px(ids, box, instance):
    """``(pixels with instance id ``instance`` inside the pixel ``box``, the box area in pixels)``, the box rounded to whole pixels."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return int((ids[y1:y2, x1:x2] == instance).sum()), max(1, (x2 - x1) * (y2 - y1))


def calibrate(votes):
    """The instance id of an actor from ``[(ids, box)]`` of the frames where it has a box: the id most often under the middle of its box, each frame
    weighted by the box area (a near actor is the least occluded). An id with under half of its image pixels inside the box is an occluder or the scenery (a van
    that hides the actor in most frames), not the actor, and gets no vote; None if no frame has an id there (0 is none)."""
    weight = collections.Counter()
    for ids, box in votes:
        x1, y1, x2, y2 = box
        mid = ids[int(y1 + 0.25 * (y2 - y1)):int(y2 - 0.25 * (y2 - y1)) + 1, int(x1 + 0.25 * (x2 - x1)):int(x2 - 0.25 * (x2 - x1)) + 1]
        found = np.bincount(mid.ravel(), minlength=1)
        inside = np.bincount(ids[int(y1):int(y2), int(x1):int(x2)].ravel(), minlength=len(found))[:len(found)]
        total = np.bincount(ids.ravel(), minlength=len(found))[:len(found)]
        found[0] = 0
        found[2 * inside < total] = 0
        if found.any():
            weight[int(found.argmax())] += (x2 - x1) * (y2 - y1)
    return weight.most_common(1)[0][0] if weight else None


def reference_fill(votes, instance):
    """How much of its GT box an unoccluded actor fills (its silhouette over the projected 3D box): the fill of the frame of ``[(ids, box)]`` where
    ``instance`` has the most pixels, the nearest and least occluded one; 1.0 if it has none."""
    best = max(((visible_px(ids, box, instance), box) for ids, box in votes), key=lambda c: c[0][0], default=((0, 1), None))
    count, area = best[0]
    return count / area if count else 1.0


def visibility(ids, box, instance, fill=1.0):
    """``{px_h, visible_px, visible_frac, occl_frac, visible}`` of an actor from its GT box and the instance ids of the frame (all but ``px_h`` None without a
    box, ids or ``instance``). ``visible_frac`` is the pixels over ``fill`` of the box area (``reference_fill``), at most 1."""
    out = dict.fromkeys(("px_h", "visible_px", "visible_frac", "occl_frac", "visible"))
    if box is None:
        return out
    out["px_h"] = box[3] - box[1]
    if ids is None or instance is None:
        return out
    count, area = visible_px(ids, box, instance)
    frac = min(1.0, count / (area * fill))
    return dict(out, visible_px=count, visible_frac=frac, occl_frac=1.0 - frac, visible=frac >= VISIBLE_MIN_FRAC and out["px_h"] >= VISIBLE_MIN_PX_H)


def ttc_s(ahead_m, right_m, v_ahead, v_right, ego_speed, half=PATH_HALF_M):
    """Seconds until the ego (speed ``ego_speed`` along its heading) reaches the point where an actor enters its path: the strip of ``half`` metres about the
    heading. The actor is at (``ahead_m``, ``right_m``) with velocity (``v_ahead``, ``v_right``) in the ego frame. None: stopped ego, actor behind the entry
    point, or it neither is in the path nor moves towards it."""
    if ego_speed < 0.1:
        return None
    if abs(right_m) <= half:
        x = ahead_m
    elif right_m * v_right < 0:
        t = (abs(right_m) - half) / abs(v_right)
        x = ahead_m + v_ahead * t
    else:
        return None
    return x / ego_speed if x > 0 else None


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def after_s(pilot, level):
    """Seconds kept after the onset for this pilot and level."""
    return AFTER_S_LEVEL.get((pilot, level), AFTER_S)


def grid(onset_t, before=BEFORE_S, after=AFTER_S, every=EVERY_S):
    """``[(k, time)]``: k counts ``every`` steps from the onset (negative before), the times from ``-before`` to ``+after`` seconds."""
    return [(k, onset_t + k * every) for k in range(-int(round(before / every)), int(round(after / every)) + 1)]


def select(buffer, onset_t, before=BEFORE_S, after=AFTER_S, every=EVERY_S, max_offset=MAX_OFFSET_S):
    """The buffered ``(t, record, rgb)`` frames nearest each grid time (within ``max_offset``), as ``[(k, t_offset, (t, record, rgb))]``."""
    out = []
    for k, t in grid(onset_t, before, after, every):
        best = min(buffer, key=lambda b: abs(b[0] - t), default=None)
        if best is not None and abs(best[0] - t) <= max_offset + 1e-9:
            out.append((k, best[0] - t, best))
    return out


def label_text(label):
    return "|".join(label) if isinstance(label, (tuple, list)) else str(label)


def find_onset(rows, pilot, oracle_label):
    """Time (``t_sim``) of the first row that meets the pilot's onset rule, else of the first change of ``oracle_label(t_sim)``; None if neither."""
    rule = ONSET.get(pilot)
    if rule:
        return next((r["t_sim"] for r in rows if rule(r)), None)
    first = None
    for r in rows:
        label = label_text(oracle_label(r["t_sim"]))
        first = label if first is None else first
        if label != first:
            return r["t_sim"]
    return None


# ---- CARLA side
def _vertices(actor):
    box = getattr(actor, "bounding_box", None)
    if box is not None and hasattr(box, "get_world_vertices"):
        return [(v.x, v.y, v.z) for v in box.get_world_vertices(actor.get_transform())]
    t = actor.get_transform().location                       # a fake world: a 1 x 1 x 2 m box
    return [(t.x + dx, t.y + dy, t.z + dz) for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (0.0, 2.0)]


def key_actors(world, pilot, built):
    """``{name: [actors]}`` of the key actors of this run (names that do not exist in this variant are left out)."""
    out = {}
    for spec in KEYS[pilot]:
        if spec.startswith("@"):
            name = built["params"][spec[1:]]
            if name in built["actors"]:
                out[name] = [built["actors"][name]]
        elif spec == "$ego":
            out["ego"] = [built["ego"]]                      # the car that drives past: labelled in the pole view (A2)
        elif spec.startswith("group:"):
            members = [a for a in world.get_actors().filter(spec[6:]) if not getattr(a, "destroyed", False)]
            if members:
                out[GROUP_NAMES.get(spec[6:], spec[6:])] = members
        elif spec in built["actors"]:
            out[spec] = [built["actors"][spec]]
    return out


def key_boxes(keys, ego, cam_t, width, height, fov=CAM_FOV, range_m=RANGE_M):
    """Per key actor: GT pixel box (union over a group), distance from the ego (nearest member), its pose and ``ttc_s``, from the actors' poses now."""
    cam_xyz = (cam_t.location.x, cam_t.location.y, cam_t.location.z)
    cam_rot = (cam_t.rotation.pitch, cam_t.rotation.yaw)
    e = ego.get_transform().location
    out = {}
    for name, actors in keys.items():
        near = [a for a in actors if math.dist((a.get_transform().location.x, a.get_transform().location.y), (e.x, e.y)) <= range_m]   # a cone line is 100 m long
        boxes = [project_vertices(_vertices(a), cam_xyz, cam_rot, width, height, fov) for a in near]
        members = [{"box": b, "distance_m": math.dist((a.get_transform().location.x, a.get_transform().location.y, a.get_transform().location.z), (e.x, e.y, e.z))}
                   for a, b in zip(near, boxes) if b] if len(actors) > 1 else None          # a group (the cones): each member's own box, for the per-object cue gate
        boxes = [b for b in boxes if b]
        locs = [a.get_transform().location for a in actors]
        dist = min((math.dist((l.x, l.y, l.z), (e.x, e.y, e.z)) for l in locs), default=None)
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None
        out[name] = {"box": box, "distance_m": dist, "n": len(actors), **pose_in_ego(actors, ego),
                     "ttc_s": path_ttc(actors, ego) if box else None, **({"members": members} if members is not None else {}),
                     **({"arm_px": arm_px(actors[0], cam_xyz, cam_rot, width, height, fov), "wrist_dz_m": wrist_dz_m(actors[0])} if name == "officer" else {}),
                     **({"gap_m": footprint_gap(actors, ego)} if len(actors) > 1 else {})}
    return out


ARM_HALF_M = 0.05
ARM_BONES = ("crl_shoulder__", "crl_arm__", "crl_foreArm__", "crl_hand__")


def arm_px(actor, cam_xyz, cam_rot, width, height, fov=CAM_FOV):
    """Pixel extent (the longer side of the box, at the dump's image size) of a walker's gesturing arm: its shoulder, arm, forearm and hand joints (each 10 cm thick), the side whose
    box is larger when both arms are posed. None without bones or when no bone is in view."""
    bones = getattr(actor, "get_bones", None)
    if bones is None:
        return None
    sides = {}
    for b in bones().bone_transforms:
        if b.name.startswith(ARM_BONES):
            loc = b.world.location
            sides.setdefault(b.name[-1], []).append((loc.x, loc.y, loc.z))
    thick = [(dx, dy, dz) for dx in (-ARM_HALF_M, ARM_HALF_M) for dy in (-ARM_HALF_M, ARM_HALF_M) for dz in (-ARM_HALF_M, ARM_HALF_M)]     # a joint has a thickness: no zero-width box
    boxes = [project_vertices([(x + dx, y + dy, z + dz) for x, y, z in pts for dx, dy, dz in thick], cam_xyz, cam_rot, width, height, fov) for pts in sides.values()]
    return max((max(b[2] - b[0], b[3] - b[1]) for b in boxes if b), default=None)


def wrist_dz_m(actor):
    """The arm pose as one number: the higher of the two wrists above its own shoulder, in world z (m); about -0.5 for an arm that hangs, +0.5 for one held up, 0 out sideways.
    Read from ``get_bones`` after the tick that applied ``set_bones`` (it returns the overridden pose). None without bones or when a wrist or shoulder bone is missing. (``arm_px``
    cannot tell the two: a hanging and a raised arm have the same length on the image.)"""
    bones = getattr(actor, "get_bones", None)
    if bones is None:
        return None
    z = {b.name: b.world.location.z for b in bones().bone_transforms}
    dz = [z["crl_hand__" + side] - z["crl_shoulder__" + side] for side in "RL" if "crl_hand__" + side in z and "crl_shoulder__" + side in z]
    return max(dz) if dz else None


EGO_HALF_M = (2.3, 0.95)           # the ego's half length and half width when its bounding box is not known


def footprint_gap(actors, ego):
    """Metres from the ego's oriented footprint rectangle (from its bounding box and heading) to the nearest of ``actors``' centres: 0 or negative once a centre is inside the
    footprint (-depth to the nearest side). None without actors."""
    box = getattr(ego, "bounding_box", None)
    ex, ey = (box.extent.x, box.extent.y) if box is not None else EGO_HALF_M
    t = ego.get_transform()
    yaw = math.radians(t.rotation.yaw)
    best = None
    for a in actors:
        l = a.get_transform().location
        dx, dy = l.x - t.location.x, l.y - t.location.y
        fx, fy = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)       # the point in the ego frame, x ahead
        ox, oy = abs(fx) - ex, abs(fy) - ey
        gap = math.hypot(max(ox, 0.0), max(oy, 0.0)) if ox > 0 or oy > 0 else max(ox, oy)
        best = gap if best is None else min(best, gap)
    return best


def pose_in_ego(actors, ego):
    """The nearest member's pose in the ego frame, for the variant confound check: ``ahead_m`` and ``right_m`` of its centre and its yaw relative to
    the ego's heading (0: facing away from the ego, driving the same way; +-180: facing it), in degrees in [-180, 180)."""
    if not actors:
        return {}
    et = ego.get_transform()
    e = et.location
    a = min(actors, key=lambda x: math.dist((x.get_transform().location.x, x.get_transform().location.y), (e.x, e.y)))
    at = a.get_transform()
    yaw = math.radians(et.rotation.yaw)
    dx, dy = at.location.x - e.x, at.location.y - e.y
    rel = (at.rotation.yaw - et.rotation.yaw + 180.0) % 360.0 - 180.0
    return {"ahead_m": dx * math.cos(yaw) + dy * math.sin(yaw), "right_m": -dx * math.sin(yaw) + dy * math.cos(yaw), "yaw_rel_deg": rel}


def path_ttc(actors, ego):
    """``ttc_s`` of the nearest member of a key actor, from its pose and velocity in the ego frame."""
    pose = pose_in_ego(actors, ego)
    e = ego.get_transform().location
    a = min(actors, key=lambda x: math.dist((x.get_transform().location.x, x.get_transform().location.y), (e.x, e.y)))
    yaw = math.radians(ego.get_transform().rotation.yaw)
    v, ev = a.get_velocity(), ego.get_velocity()
    return ttc_s(pose["ahead_m"], pose["right_m"], v.x * math.cos(yaw) + v.y * math.sin(yaw), -v.x * math.sin(yaw) + v.y * math.cos(yaw), math.hypot(ev.x, ev.y))


def objects_of(keys):
    """Every object in view of a frame, for the per-object cue gate: ``[{key, box, distance_m}]``, a group (the cones) as one entry per member."""
    out = []
    for name, key in keys.items():
        for m in key.get("members") or [key]:
            out.append({"key": name, "box": m.get("box"), "distance_m": m.get("distance_m")})
    return out


def flat_fields(keys):
    """The visibility fields of every key actor for a frame entry or a bank row, as ``<name>_px_h, <name>_visible_px, _visible_frac, _occl_frac, _visible,
    _dist_m, _ttc_s``; the B3 child (``fm_offline``'s) keeps ``child_px_h`` and ``child_dist_m`` but the rest unprefixed: ``visible_px, visible_frac, occl_frac, visible, ttc_s``."""
    out = {}
    for name, key in keys.items():
        for field, src in (("px_h", "px_h"), ("visible_px", "visible_px"), ("visible_frac", "visible_frac"), ("occl_frac", "occl_frac"),
                           ("visible", "visible"), ("dist_m", "distance_m"), ("ttc_s", "ttc_s")):
            bare = name == "child" and field not in ("px_h", "dist_m")
            out[field if bare else "{}_{}".format(name, field)] = key.get(src)
        for extra in ("arm_px", "wrist_dz_m", "gap_m"):
            if extra in key:
                out["{}_{}".format(name, extra)] = key[extra]
    return out


BONE_RAY_START_M = 0.5         # a bone ray starts this far along the view, clear of the camera mount
BONE_HIT_M = 0.35              # a hit this near the bone (or past it) is the walker itself, not something in the way


def ego_camera_xyz(ego):
    """World position of the ego's front camera (its mount: ``FRONT_CAMERA_X_M`` ahead, ``FRONT_CAMERA_Z_M`` up)."""
    t = ego.get_transform()
    yaw = math.radians(t.rotation.yaw)
    return (t.location.x + FRONT_CAMERA_X_M * math.cos(yaw), t.location.y + FRONT_CAMERA_X_M * math.sin(yaw), t.location.z + FRONT_CAMERA_Z_M)


def bone_hit_label(world, cam_xyz, bone_xyz):
    """What stands between the camera and a walker bone: ``clear`` if the ray hits nothing before ``BONE_HIT_M`` short of the bone (the bone is seen, whether or not the ray registers the walker),
    else the label of the first hit (CARLA's city object label: Vehicles, Buildings, Vegetation, Poles, ...). The ray starts ``BONE_RAY_START_M`` along the view so it clears the camera mount."""
    import carla

    d = [b - c for b, c in zip(bone_xyz, cam_xyz)]
    n = math.sqrt(sum(x * x for x in d)) or 1.0
    u = [x / n for x in d]
    start = carla.Location(*[c + BONE_RAY_START_M * x for c, x in zip(cam_xyz, u)])
    hits = world.cast_ray(start, carla.Location(*bone_xyz))
    before = [h for h in hits if math.dist((h.location.x, h.location.y, h.location.z), cam_xyz) < n - BONE_HIT_M]
    return str(before[0].label).split(".")[-1] if before else "clear"


def actors_3d(world, with_bones=True, cam_xyz=None, ego_xyz=None):
    """``[{id, type, loc, rot, extent, bbox_loc[, bones]}]`` of every vehicle and walker now: world position ``loc`` and rotation ``rot`` (pitch, yaw, roll degrees) of the actor, the half sizes ``extent`` and
    the offset ``bbox_loc`` of its bounding box centre from the actor origin (in the actor's frame); a walker also lists its ``bones`` as ``{name: [x, y, z]}`` world positions and, with ``cam_xyz`` (the pole camera), ``bones_vis``: for each bone what a ray from the camera hits first (``bone_hit_label``); with ``ego_xyz`` (the ego's own camera) the same as ``bones_vis_ego``."""
    out = []
    for a in list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.*")):
        t, box = a.get_transform(), a.bounding_box
        rec = {"id": a.id, "type": a.type_id, "loc": [t.location.x, t.location.y, t.location.z], "rot": [t.rotation.pitch, t.rotation.yaw, t.rotation.roll],
               "extent": [box.extent.x, box.extent.y, box.extent.z] if box is not None else None, "bbox_loc": [box.location.x, box.location.y, box.location.z] if box is not None else None}
        if with_bones and a.type_id.startswith("walker.") and hasattr(a, "get_bones"):
            rec["bones"] = {b.name: [b.world.location.x, b.world.location.y, b.world.location.z] for b in a.get_bones().bone_transforms}
            if cam_xyz is not None:
                rec["bones_vis"] = {name: bone_hit_label(world, cam_xyz, xyz) for name, xyz in rec["bones"].items()}
            if ego_xyz is not None:
                rec["bones_vis_ego"] = {name: bone_hit_label(world, ego_xyz, xyz) for name, xyz in rec["bones"].items()}      # metadata: was the walker hidden from the car
        out.append(rec)
    return out


def pole_transform(params):
    """The world pose of a pilot's pole camera from its params (A2: ``pole_camera`` = x, y, z, yaw, pitch; A1: x, y, z plus the spec's yaw and pitch), as ``(x, y, z, pitch, yaw)``;
    None for a pilot without one. A just spawned sensor reports a zero transform until the next tick, so the seg camera is placed from this."""
    cam = params.get("pole_camera")
    if not cam:
        return None
    if len(cam) >= 5:
        return cam[0], cam[1], cam[2], cam[4], cam[3]
    spec = params.get("pole_camera_spec") or {}
    return cam[0], cam[1], cam[2], -spec["pitch_deg"], spec["yaw_deg"]


def spawn_seg(ctx, camera, pose=None):
    """An instance-segmentation camera with the pose, size, fov and tick of ``camera`` (a camera with a parent is the ego's front camera: the seg camera gets its mount, as the transforms of a just spawned sensor are not yet the mounted ones; a pole camera is placed at ``pose`` = (x, y, z, pitch, yaw), as its transform is not known either)."""
    import carla

    bp = ctx.bp_lib.find("sensor.camera.instance_segmentation")
    for key in ("image_size_x", "image_size_y", "fov", "sensor_tick"):
        if key in camera.attributes:
            bp.set_attribute(key, camera.attributes[key])
    parent = getattr(camera, "parent", None)
    if parent is None:
        if pose is not None:
            return ctx.world.spawn_actor(bp, carla.Transform(carla.Location(*pose[:3]), carla.Rotation(pitch=pose[3], yaw=pose[4])))
        return ctx.world.spawn_actor(bp, camera.get_transform())
    return ctx.world.spawn_actor(bp, carla.Transform(carla.Location(x=FRONT_CAMERA_X_M, z=FRONT_CAMERA_Z_M)), attach_to=parent)


WEATHER_FIELDS = ("cloudiness", "precipitation", "precipitation_deposits", "wind_intensity", "sun_azimuth_angle", "sun_altitude_angle", "fog_density",
                  "fog_distance", "fog_falloff", "wetness", "scattering_intensity", "mie_scattering_scale", "rayleigh_scattering_scale")


def weather_of(world):
    """The world's weather and lighting as a plain dict (None where this CARLA has no such field), for the confound check."""
    weather = world.get_weather() if hasattr(world, "get_weather") else None
    return {f: getattr(weather, f, None) for f in WEATHER_FIELDS} if weather is not None else None


def actor_types(keys):
    """``{name: {type_id, extent}}`` of the first member of each key actor: blueprint and bounding-box half sizes."""
    out = {}
    for name, actors in keys.items():
        if actors:
            box = getattr(actors[0], "bounding_box", None)
            ext = getattr(box, "extent", None)
            out[name] = {"type_id": actors[0].type_id, "extent": [ext.x, ext.y, ext.z] if ext is not None else None}
    return out


def parse_opts(items):
    """``['k=v', ...]`` as a dict of numbers (or strings)."""
    out = {}
    for item in items or ():
        key, _, value = item.partition("=")
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = value
    return out


def apply_options(module, ctx, options):
    """Scene options of a level: the ones a scenario declares in its own ``OPTIONS`` (B2 v2) go to ``set_options``, the rest to ``ctx.options``."""
    own = {k: v for k, v in options.items() if k in getattr(module, "OPTIONS", {})}
    if own:
        module.set_options(**own)
    ctx.options = {k: v for k, v in options.items() if k not in own}


def provenance(options, sheet=None):
    """Where a run came from: the code commit ($CLASPR_COMMIT, else git; None if neither), a hash of the scene options, and the signed-off sheet it reproduces."""
    commit = os.environ.get("CLASPR_COMMIT")
    if not commit:
        try:
            commit = subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return {"code_commit": commit, "params_sha256": hashlib.sha256(json.dumps(options, sort_keys=True, default=str).encode()).hexdigest(), "sheet": sheet}


def dump_run(ctx, module, pilot, variant, seed, out_dir, onset_borrowed=None, max_wall_s=240.0, sim_limit_s=90.0, level="L1", map_name=None, bev=False, sheet=None, policy="constant", after_override=None, gt3d=False):
    """One run, no model in the loop; returns the run entry (dict) and the frame entries; writes the PNGs. ``onset_borrowed``: seconds since the run
    start of the paired hazard's onset, used when this variant has none of its own. ``bev``: also save one top-down spectator frame at the onset
    (``<level>_<variant>_s<seed>_bev.png``, over the midpoint of the ego and the first key actor)."""
    import cv2

    after = after_s(pilot, level) if after_override is None else after_override      # seconds kept after the onset
    frames, buffer, rows = queue.Queue(), collections.deque(maxlen=int((BEFORE_S + after + 1.0) * ctx.cam_hz) + 2), []
    R.clean_world(ctx.world)
    built = module.build(ctx, seed, variant)
    camera_name = CAMERA.get(pilot, "front")
    camera = built["cameras"][camera_name]
    seg, seg_frames = spawn_seg(ctx, camera, pole_transform(built["params"]) if camera_name == "pole" else None), queue.Queue()
    seg.listen(seg_frames.put)
    listening = [s for s in built["cameras"].values()] + [seg]
    for s in listening:
        if s is not seg:
            s.listen(lambda image, s=s: frames.put((s, image)))
    oracle = built.get("oracle") or (lambda t: "")
    labeller = built.get("label") or oracle                  # a pilot may grade the bank's label (B1) while its oracle drives the arms
    keys = key_actors(ctx.world, pilot, built)
    bev_q, bev_cam, bev_rgb, onset_frame = queue.Queue(), None, None, None
    if bev:
        bev_cam = spawn_bev(ctx, built["ego"])
        bev_cam.listen(bev_q.put)
    t_start, onset_t, source, entries, end_t, checked, last_cam = None, None, None, [], None, None, None
    early = {}          # grid index -> (distance from the grid time, t, record, rgb): the nearest frame of each 0.25 s step of the early window
    wall0 = time.monotonic()
    try:
        tick = -1
        while True:
            frame_id = ctx.world.tick()
            tick += 1
            if tick == 0:
                keys = key_actors(ctx.world, pilot, built)        # props spawned in build are listed by the world only after its first tick
            elif policy == "oracle":
                module.apply(label_text(oracle(rows[-1]["t_sim"])), tick)
            out = module.step(tick)
            row = out["gt"]
            rows.append(row)
            t_start = row["t_sim"] if t_start is None else t_start
            if onset_t is None and (own := find_onset([row], pilot, oracle)) is not None:
                onset_t, source = own, "pilot"
            elif onset_t is None and ONSET.get(pilot) is None and len(rows) > 1:
                onset_t = find_onset(rows, pilot, oracle)
                source = "oracle change" if onset_t is not None else None
            if onset_t is None and onset_borrowed is not None and row["t_sim"] - t_start >= onset_borrowed:
                onset_t, source = row["t_sim"], "borrowed from the hazard run of the same seed"
            if bev_cam is not None:
                bev_cam.set_transform(bev_transform(built["ego"], keys, built.get("bev_view")))
                while not bev_q.empty():
                    img = bev_q.get_nowait()
                    if onset_frame is not None and bev_rgb is None and getattr(img, "frame", frame_id) >= onset_frame:
                        import carla

                        pose = carla.Transform(img.transform.location, bev_transform(built["ego"], keys, built.get("bev_view")).rotation)     # the image's own Euler angles are ambiguous looking straight down
                        bev_rgb = annotate_bev(to_rgb(R.to_bgr(img)), pose, bev_marks(ctx, built))
            if onset_t is not None and onset_frame is None:
                onset_frame = frame_id
            image = None
            due = last_cam is None or tick - last_cam >= max(1, ctx.tick_hz // ctx.cam_hz)      # the camera's turn: its frame can reach the client a tick or more after world.tick() returns (a big pole image), so wait for it
            deadline = time.monotonic() + (CAMERA_WAIT_S if due else 0.0)
            while True:
                left = deadline - time.monotonic()
                try:
                    sensor, img = frames.get(timeout=left) if left > 0 else frames.get_nowait()
                except queue.Empty:
                    break
                if sensor is camera and (frame_id is None or getattr(img, "frame", frame_id) >= frame_id):
                    image = img
                    break
            last_cam = tick if image is not None else last_cam
            if image is not None:
                bgr = R.to_bgr(image) if hasattr(image, "raw_data") else image
                rgb = to_rgb(bgr)
                checked = sky_check(rgb) if checked is None else checked
                cam_t = getattr(image, "transform", None) or camera.get_transform()
                ids, ped_ids = seg_ids(seg_frames, getattr(image, "frame", frame_id)) or (None, None)
                frame_gt = {k: row[k] for k in getattr(module, "FRAME_GT", ()) if k in row}
                record = {"t_rel": row["t_sim"] - t_start, "label": label_text(labeller(row["t_sim"])), "ego_speed": row["ego_speed"],
                          "keys": key_boxes(keys, built["ego"], cam_t, image.width, image.height, built["params"].get("pole_fov", CAM_FOV) if camera_name == "pole" else CAM_FOV, RANGE_BY_PILOT.get(pilot, RANGE_M)), "ids": ids, "ped_ids": ped_ids,
                          "lanes": lane_ids(ctx, built["ego"], keys), "tick": tick, "lanes_px": lanes_px(built, row["t_sim"], frame_gt),
                          "pose": frame_pose(built["ego"], cam_t, image.width, image.height, built["params"].get("pole_fov", CAM_FOV) if camera_name == "pole" else CAM_FOV),
                          "gt": frame_gt}
                if gt3d:
                    record.setdefault("extra_fields", {})["gt3d"] = actors_3d(ctx.world, cam_xyz=(cam_t.location.x, cam_t.location.y, cam_t.location.z) if camera_name == "pole" else None, ego_xyz=ego_camera_xyz(built["ego"]))
                if pilot in EARLY:
                    record["both"] = {"white": row.get("region_white"), "grey_left": row.get("region_g2")}
                    lo, hi = EARLY[pilot]
                    i = round((record["t_rel"] - lo) / EVERY_S)
                    if 0 <= i <= round((hi - lo) / EVERY_S) and abs(record["t_rel"] - (lo + i * EVERY_S)) < early.get(i, (9.0,))[0]:
                        early[i] = (abs(record["t_rel"] - (lo + i * EVERY_S)), row["t_sim"], record, rgb)
                first = next((k for k in record["keys"].values() if k["box"]), None)
                record.setdefault("extra_fields", {})["target_bg_dE"] = target_bg_dE(rgb, first["box"] if first else None)
                if "target_occluded" in row:
                    record["extra_fields"].update(target_occluded=row["target_occluded"], occluder=row["occluder"] or None, occlusion_method="line-of-sight ray test, camera to target centre against every other actor's footprint (not pixel visibility)")
                buffer.append((row["t_sim"], record, rgb))
            if onset_t is not None and end_t is None:
                end_t = onset_t + after
            if (end_t is not None and row["t_sim"] >= end_t + MAX_OFFSET_S) or out["done"]:
                break
            if time.monotonic() - wall0 > max_wall_s or row["t_sim"] - t_start > sim_limit_s:
                break
        outcome = out["outcome"]
    finally:
        if bev_cam is not None:
            bev_cam.stop()
            bev_cam.destroy()
        for s in listening:
            try:
                s.stop()
            except (AttributeError, RuntimeError):
                pass
        module.teardown()
        R.clean_world(ctx.world)
    entry = {"level": level, "window_s": [-BEFORE_S, after], "map": map_name, "options": dict(ctx.options, **getattr(module, "OPTIONS", {})), "variant": variant, "seed": seed, "onset_t_rel": (onset_t - t_start) if onset_t is not None else None, "onset_source": source,
             "outcome": outcome, "world": "sync", "ego_policy": ORACLE_POLICY if policy == "oracle" else EGO_POLICY, "camera": camera_name, "moving_camera": camera_name == "front", "channel_order": "RGB",
             "rgb_check_sky_blue_minus_red": checked, "bridge_gpu": os.environ.get("BRIDGE_GPU") or None,
             "key_actors": sorted(keys), "weather": weather_of(ctx.world), "actor_types": actor_types(keys), "status": "ok" if onset_t is not None and buffer else ("no_onset" if onset_t is None else "no_frames"),
             "params": {k: built["params"].get(k) for k in ("ego_kmh", "onset_ttc_s", "correct_van", "instruction", "notes", "roi_xyxy", "road_yaw", "bus_nose", "lane_width_m", "pole_camera", "pole_fov") if k in built["params"]}}
    if entry["status"] == "ok" and entry["params"].get("roi_xyxy"):
        misses = roi_misses(pilot, variant, entry["params"]["roi_xyxy"], [r for _, r, _ in buffer], entry["onset_t_rel"])
        if misses:
            entry["status"] = "hazard_outside_roi"
            print("{} {} s{}: hazard outside ROI {} in {} frames from the onset, first: t={:.2f} {} box {}".format(pilot, variant, seed, entry["params"]["roi_xyxy"], len(misses), *misses[0]), flush=True)
    if pilot in EARLY:
        entry["notes"] = "C1: target_occluded / occluder come from a line-of-sight ray test (camera to target centre against every other actor's footprint); <name>_visible and <name>_visible_frac are the segmentation pixels and, with the seg camera on the front mount, agree with it on 96% of the frames (the rest are partial occlusions, visible_frac 0.3-0.5 where the centre ray is blocked); target_bg_dE is the CIE76 distance of the target's mean Lab from its surrounding ring"
    entry["provenance"] = provenance(entry["options"], sheet)
    if entry["status"] == "ok":
        os.makedirs(out_dir, exist_ok=True)
        instance = {name: calibrate([(r["ids"], r["keys"][name]["box"]) for _, r, _ in buffer if r["ids"] is not None and r["keys"][name]["box"]])
                    for name, actors in keys.items() if len(actors) == 1}
        for name, actors in keys.items():            # a walker that is hidden or never mid-box (A2: behind the bus) is found among the pedestrian pixels
            if instance.get(name) is None and len(actors) == 1 and actors[0].type_id.startswith("walker."):
                instance[name] = calibrate([(r["ped_ids"], r["keys"][name]["box"]) for _, r, _ in buffer if r.get("ped_ids") is not None and r["keys"][name]["box"]])
        fill = {name: reference_fill([(r["ids"], r["keys"][name]["box"]) for _, r, _ in buffer if r["ids"] is not None and r["keys"][name]["box"]], instance[name])
                for name in instance if instance[name] is not None}
        entry["visibility_fill"], entry["seg_instance"] = fill, {n: i for n, i in instance.items() if i is not None}      # so a later change of the rule needs no re-render

        def emit(k, offset, record, rgb, from_onset, **extra):
            for name, key in record["keys"].items():
                key.update(visibility(record["ids"], key["box"], instance.get(name), fill.get(name, 1.0)))
            name = "{}_{}_s{}_{:+03d}.png".format(level, variant, seed, k).replace("+", "p").replace("-", "m")
            cv2.imwrite(os.path.join(out_dir, name), to_rgb(rgb))        # cv2 writes BGR, so the RGB array goes through the same flip
            if record["ids"] is not None:
                os.makedirs(os.path.join(out_dir, "seg"), exist_ok=True)
                np.savez_compressed(os.path.join(out_dir, "seg", name[:-4] + ".npz"), ids=record["ids"])         # the instance ids of the frame, for recomputing visibility offline
            entries.append({"file": name, "level": level, "variant": variant, "seed": seed, "k": k, "t_from_onset_s": from_onset, "capture_offset_s": offset,
                            "label": record["label"], "keys": record["keys"], "lanes": record["lanes"], "lanes_px": record["lanes_px"], "pose": record["pose"], "tick": record["tick"], "tick_s": record["t_rel"], "det": None, "ego_speed": record["ego_speed"],
                            "render_version": sheet, **flat_fields(record["keys"]), **record.get("extra_fields", {}), **extra})

        for k, offset, (t, record, rgb) in select(list(buffer), onset_t, after=after):
            emit(k, offset, record, rgb, k * EVERY_S)
        onset_rel = onset_t - t_start
        if early:
            entry["early_frames_sha1"] = hashlib.sha1(b"".join(early[i][3].tobytes() for i in sorted(early))).hexdigest()
        if early and variant == module.PILOT.VARIANTS[0]:                # once for every variant: nothing differs before the cut-in but the instruction
            lo = EARLY[pilot][0]
            for i in sorted(early):
                _, _, record, rgb = early[i]
                both = {v: "{}|HOLD".format(r) for v, r in record["both"].items()}
                emit(i - 200, early[i][0], record, rgb, record["t_rel"] - onset_rel, early=True, shared_by_variants=list(module.PILOT.VARIANTS),
                     **{"label_" + v: both[v] for v in both}, **{"region_text_" + v: REGION_TEXT.get(record["both"][v]) for v in both},
                     **{"instruction_" + v: module.INSTRUCTIONS[v] for v in both})
        if bev_rgb is not None:
            entry["bev"] = "{}_{}_s{}_bev.png".format(level, variant, seed)
            cv2.imwrite(os.path.join(out_dir, entry["bev"]), to_rgb(bev_rgb))
    return entry, entries


def seg_ids(seg_frames, frame, timeout=2.0):
    """Instance ids of the segmentation image of tick ``frame`` (older ones are dropped), and those of its pedestrian pixels only; None if it does not arrive."""
    while True:
        try:
            image = seg_frames.get(timeout=timeout)
        except queue.Empty:
            return None
        if image.frame >= frame:
            return (instance_ids(image.raw_data, image.width, image.height), instance_ids(image.raw_data, image.width, image.height, PEDESTRIAN_TAG)) if image.frame == frame else None


def frame_pose(ego, cam_t, width, height, fov):
    """World poses ``[x, y, z, pitch, yaw, roll]`` of the ego and of the camera at the capture, and the camera intrinsics: enough to recompute any ground geometry offline."""
    six = lambda t: [t.location.x, t.location.y, t.location.z, t.rotation.pitch, t.rotation.yaw, t.rotation.roll]
    return {"ego": six(ego.get_transform()), "camera": six(cam_t), "width": width, "height": height, "fov": fov}


def lanes_px(built, t, gt=None):
    """The DET polygons of this frame as the arm sees them (``scene["lane"]``: the swept corridor, ``lane_full``) with the ego width used; for A1 (no ego lane) the scene instead: the full-frame pixel polygons ``approaches`` (per approach N/E/S/W) and ``crosswalk``, ``side_to_approach``, and for this frame ``phase_end``, ``red_approaches`` and ``frame_gt`` (the scenario's FRAME_GT row values); None for a scene with neither."""
    scene = built.get("scene") or {}
    if "approaches" in scene:
        return {"approaches": {k: [list(p) for p in v] for k, v in scene["approaches"].items()}, "crosswalk": [list(p) for p in scene["crosswalk"]], "side_to_approach": scene["side_to_approach"],
                "phase_end": scene["phase_end"](t), "red_approaches": scene["red_approaches"](t), "frame_gt": gt}
    if "lane" not in scene:
        return None
    polygons = fl.resolve({k: scene[k] for k in ("lane", "lane_full")}, t)
    return {**{k: [list(p) for p in v] for k, v in polygons.items()}, "ego_width_m": built["params"].get("ego_width_m", 1.9)}


def lane_ids(ctx, ego, keys):
    """``{name: lane_id}`` of the ego and of each key actor (nearest member), from the map; any lane type, so a person on the shoulder or sidewalk has
    that lane's id and not the id of the driving lane nearest to it."""
    import carla

    def lane(actor):
        return ctx.map.get_waypoint(actor.get_transform().location, lane_type=carla.LaneType.Any).lane_id
    out = {"ego": lane(ego)}
    for name, actors in keys.items():
        if actors:
            e = ego.get_transform().location
            out[name] = lane(min(actors, key=lambda a: math.dist((a.get_transform().location.x, a.get_transform().location.y), (e.x, e.y))))
    return out


BEV_HEIGHT_M = 40.0
BEV_W, BEV_H, BEV_FOV = 1280, 720, 90.0


def bev_marks(ctx, built):
    """The labels of the top-down shot: the ego with its lane id, then the scenario's own (``built['bev_marks']``: ``(x, y, z, text)``)."""
    e = built["ego"].get_transform().location
    ego = [(e.x, e.y, e.z, "ego lane %d" % ctx.map.get_waypoint(e).lane_id)]
    return ego + (built["bev_marks"]() if "bev_marks" in built else [])


def annotate_bev(rgb, cam_t, marks):
    """Write each mark onto the top-down frame at its projected pixel (drawn into the image, never into the world, so no other camera sees it)."""
    import cv2

    out = np.ascontiguousarray(rgb)
    cam = (cam_t.location.x, cam_t.location.y, cam_t.location.z)
    for x, y, z, text in marks:
        box = project_vertices([(x + dx, y + dy, z) for dx in (-0.2, 0.2) for dy in (-0.2, 0.2)], cam, (cam_t.rotation.pitch, cam_t.rotation.yaw), BEV_W, BEV_H, BEV_FOV)
        if box:
            at = (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2))
            cv2.circle(out, at, 6, (255, 0, 255), -1)
            cv2.putText(out, text, (at[0] + 10, at[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    return out


def spawn_bev(ctx, ego):
    """A downward camera (1280 x 720, fov 90) for the onset spectator shot; ``bev_transform`` moves it every tick."""
    import carla

    bp = ctx.bp_lib.find("sensor.camera.rgb")
    for key, value in (("image_size_x", 1280), ("image_size_y", 720), ("fov", 90), ("sensor_tick", 1.0 / ctx.cam_hz)):
        bp.set_attribute(key, str(value))
    return ctx.world.spawn_actor(bp, carla.Transform(ego.get_transform().location, carla.Rotation(pitch=-90)))


def bev_transform(ego, keys, view=None):
    """Straight down over the midpoint of the ego and the first key actor, the image's up being the ego's heading. ``view`` (a scenario's
    ``built['bev_view']``: ``(ahead_m, height_m, yaw_offset_deg)``) overrides it: over the point ``ahead_m`` ahead of the ego, ``height_m`` up, the
    image turned by ``yaw_offset_deg`` (-90: the road runs left to right, the ego heading to the right)."""
    import carla

    e = ego.get_transform()
    if view:
        ahead, height, turn = view
        yaw = math.radians(e.rotation.yaw)
        return carla.Transform(carla.Location(e.location.x + ahead * math.cos(yaw), e.location.y + ahead * math.sin(yaw), e.location.z + height),
                               carla.Rotation(pitch=-90, yaw=e.rotation.yaw + turn))
    actor = next((a[0] for a in keys.values() if a), None)
    p = actor.get_transform().location if actor is not None else e.location
    return carla.Transform(carla.Location((e.location.x + p.x) / 2, (e.location.y + p.y) / 2, e.location.z + BEV_HEIGHT_M),
                           carla.Rotation(pitch=-90, yaw=e.rotation.yaw))


def merge_manifest(path, pilot, entry, entries):
    """Replace this (variant, seed) in the pilot's manifest (an atomic write)."""
    data = {"pilot": pilot, "frame_every_s": EVERY_S, "window_s": [-BEFORE_S, AFTER_S], "runs": [], "frames": []}
    if os.path.exists(path):
        data = json.load(open(path))
    same = lambda r: (r.get("level"), r["variant"], r["seed"]) == (entry["level"], entry["variant"], entry["seed"])
    data["runs"] = sorted([r for r in data["runs"] if not same(r)] + [entry], key=lambda r: (r["level"], r["seed"], r["variant"]))
    data["frames"] = sorted([f for f in data["frames"] if not same(f)] + entries, key=lambda f: (f["level"], f["seed"], f["variant"], f["k"]))
    json.dump(data, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    return data


# ---- DET boxes (no CARLA: the detector is the arm server's)
def attach_det(manifest_path, detect, bank_dir=None, min_iou=DET_IOU):
    """Run ``detect(bgr) -> [{cls, conf, box}]`` on every frame; ``det`` of a frame: per key actor the detection with the best IoU >= ``min_iou``
    with its GT box, else None (the detector has no box for it: a cone, a ball)."""
    import cv2

    data = json.load(open(manifest_path))
    bank_dir = bank_dir or os.path.dirname(manifest_path)
    for frame in data["frames"]:
        bgr = cv2.imread(os.path.join(bank_dir, frame["file"]))
        dets = detect(bgr)
        det = {}
        for name, key in frame["keys"].items():
            best = max(((iou(key["box"], d["box"]), d) for d in dets), key=lambda x: x[0], default=(0.0, None)) if key["box"] else (0.0, None)
            det[name] = {"box": list(best[1]["box"]), "cls": best[1]["cls"], "conf": best[1]["conf"], "iou": best[0]} if best[0] >= min_iou else None
        frame["det"], frame["n_detections"] = det, len(dets)
    json.dump(data, open(manifest_path + ".tmp", "w"), indent=1)
    os.replace(manifest_path + ".tmp", manifest_path)
    return data


# ---- the bank file for pilots.fm_offline
PRIMARY = {"b3": ("child", "prop"), "a1": ("ambulance", "walker")}      # the key actor whose box and distance a frame carries (default: the first of KEYS)


def frame_id(pilot, frame):
    return "{}_{}_{}_s{}_{:+d}".format(pilot, frame["level"], frame["variant"], frame["seed"], frame["k"])


def write_lanes_px(manifest_path, pilot):
    """``lanes_px.json`` next to a pilot's manifest: ``{bank frame id: {lane, lane_full, ego_width_m}}`` (offline DET: ``fm_loop.scene_from_bank``)."""
    frames = json.load(open(manifest_path))["frames"]
    path = os.path.join(os.path.dirname(manifest_path), "lanes_px.json")
    json.dump({frame_id(pilot, f): f["lanes_px"] for f in frames if f.get("lanes_px")}, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)


def bank_rows(manifest_path, pilot, hazard_variants, by_time=False):
    """``bank.jsonl`` rows of one pilot manifest: id, pilot, variant, seed, t (s since the run start), image (relative to the bank root), label, gt_box,
    dist_m, det_box, group (hazard | control), instruction (C1 only; else None), and t_from_onset_s (negative before the onset; tools/cue_gate.py skips those). ``by_time``: a pilot with no control variant (C1, C2): its frames
    before the onset (``t_from_onset_s`` < 0) are the control group, the others the hazard group."""
    data = json.load(open(manifest_path))
    runs = {(r["level"], r["variant"], r["seed"]): r for r in data["runs"]}
    rows = []
    for f in data["frames"]:
        run = runs[(f["level"], f["variant"], f["seed"])]
        name = next((n for n in PRIMARY.get(pilot, ()) + tuple(f["keys"]) if n in f["keys"]), None)
        key = f["keys"].get(name) or {}
        det = (f.get("det") or {}).get(name)
        rows.append({"id": frame_id(pilot, f), "pilot": pilot, "variant": f["variant"],
                     "seed": f["seed"], "t": (run["onset_t_rel"] or 0.0) + f["t_from_onset_s"], "image": "{}/{}".format(pilot, f["file"]),
                     "label": f["label"], "gt_box": key.get("box"), "dist_m": key.get("distance_m"), "det_box": det["box"] if det else None,
                     "group": ("hazard" if f["t_from_onset_s"] >= 0 else "control") if by_time else ("hazard" if f["variant"] in hazard_variants else "control"),
                     "instruction": run["params"].get("instruction"), "t_from_onset_s": f["t_from_onset_s"], "render_version": run.get("provenance", {}).get("sheet"),
                     "objects": objects_of(f["keys"]), **({"roi_xyxy": run["params"]["roi_xyxy"]} if run["params"].get("roi_xyxy") else {}), "ego_yaw_deg": ((f.get("pose") or {}).get("ego") or [None] * 5)[4], **flat_fields(f["keys"]), **{k: v for k, v in f.items() if k in ("early", "shared_by_variants", "target_bg_dE", "target_occluded", "occluder", "occlusion_method") or k.startswith(("label_", "region_text_", "instruction_"))}})
    return rows


def write_bank(root):
    """``<root>/bank.jsonl`` from the manifest of every pilot directory under ``root`` (an atomic write)."""
    from pilots.fm_offline import CONTROL_VARIANT, HAZARD

    rows = []
    for pilot in sorted(os.listdir(root)):
        path = os.path.join(root, pilot, "manifest.json")
        if os.path.exists(path):
            rows += bank_rows(path, pilot, HAZARD[pilot], by_time=pilot not in CONTROL_VARIANT)
            write_lanes_px(path, pilot)
    with open(os.path.join(root, "bank.jsonl.tmp"), "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(os.path.join(root, "bank.jsonl.tmp"), os.path.join(root, "bank.jsonl"))
    return rows


# ---- the command line
def child_main(spec):
    module = R.module_of(spec["pilot"])
    target = R.map_of(module, spec.get("map"))
    client, world = R.connect(spec["host"], spec["port"], target)      # loads the pilot's map unless it is the current one
    import carla
    world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=R.DT))         # a map load resets the world settings
    ctx = Ctx(client=client, world=world, map=world.get_map(), bp_lib=world.get_blueprint_library(), spawn_points=world.get_map().get_spawn_points(),
              rng=np.random.default_rng(spec["seed"]), out_dir=spec["out"])
    apply_options(module, ctx, spec["options"])
    entry, entries = dump_run(ctx, module, spec["pilot"], spec["variant"], spec["seed"], spec["out"], spec.get("borrow"), spec["max_wall"], level=spec["level"], map_name=target, bev=bool(spec.get("bev")), sheet=spec.get("sheet"), policy=spec.get("policy", "constant"), after_override=spec.get("after_s"), gt3d=bool(spec.get("gt3d")))
    merge_manifest(os.path.join(spec["out"], "manifest.json"), spec["pilot"], entry, entries)
    write_bank(os.path.dirname(spec["out"]))
    print("{} {} {} s{}: {} ({} frames, onset {})".format(spec["pilot"], spec["level"], spec["variant"], spec["seed"], entry["status"], len(entries), entry["onset_t_rel"]), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", default="", help="comma-separated pilot ids (b2,c2,b3,a2,b1,a1,c1)")
    ap.add_argument("--variant", default="all")
    ap.add_argument("--level", default="L0,L1,L2", help="difficulty levels, in this order (L0 close and exaggerated, L1 the design, L2 from 35 m)")
    ap.add_argument("--opt", action="append", default=[], metavar="K=V", help="extra scene options on top of the level's")
    ap.add_argument("--policy", default="constant", choices=("constant", "oracle"), help="the ego: constant speed in its lane (the bank), or following the oracle label (review renders)")
    ap.add_argument("--after-s", type=float, default=None, help="seconds after the onset that are dumped")
    ap.add_argument("--seeds", default="1-3")
    ap.add_argument("--map", default=None, help="CARLA map for every run (default: the MAP of each pilot's scenario module)")
    ap.add_argument("--out", default=BANK_ROOT)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2600)
    ap.add_argument("--max-wall", type=float, default=240.0)
    ap.add_argument("--retries", type=int, default=2, help="extra attempts for a run that hangs, fails or ends without an onset or frames")
    ap.add_argument("--hard-grace", type=float, default=30.0)
    ap.add_argument("--det", action="store_true", help="add DET boxes to the dumped banks (needs --weights; no CARLA)")
    ap.add_argument("--weights", help="YOLO26m .pt for --det")
    ap.add_argument("--bev", action="store_true", help="also save a top-down spectator frame at the onset of each run")
    ap.add_argument("--gt3d", action="store_true", help="also store every vehicle's and walker's world pose and oriented 3D box (and the key walkers' bones) per frame, as gt3d")
    ap.add_argument("--sheet", default=None, help="the signed-off sheet these runs reproduce (e.g. b3_v5_L0), recorded in each run's provenance")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        return child_main(json.loads(a.child))
    pilots = [p for p in a.pilot.split(",") if p]
    if not pilots:
        ap.error("--pilot is required")
    if a.det:
        from runners import fm_loop
        detect = fm_loop.yolo26m_fp16(a.weights)
        for p in pilots:
            attach_det(os.path.join(a.out, p, "manifest.json"), detect)
            print(p, "DET boxes added", flush=True)
        write_bank(a.out)
        return 0
    import carla
    client, world = R.connect(a.host, a.port, a.map or R.map_of(R.module_of(pilots[0])))
    from tools import colour_probe
    colour_probe.probe(client, world)              # a blue-cast or R/B-swapped render stops the dump before any frame is written
    settings = world.get_settings()
    world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=R.DT))
    failed = 0
    extra = parse_opts(a.opt)
    try:
        for level in a.level.split(","):               # level first: L0 of every pilot is dumped before any L1
            for pilot in pilots:
                if level not in LEVELS.get(pilot, {}):
                    print("{}: no {} defined (levels: {}); skipped".format(pilot, level, ", ".join(LEVELS.get(pilot, {})) or "none"), flush=True)
                    continue
                out_dir = os.path.join(a.out, pilot)
                done = set()
                if os.path.exists(os.path.join(out_dir, "manifest.json")) and not a.force:
                    done = {(r["level"], r["variant"], r["seed"]) for r in json.load(open(os.path.join(out_dir, "manifest.json")))["runs"] if r["status"] == "ok"}
                from pilots.fm_offline import HAZARD
                variants = HAZARD_FIRST[pilot] if a.variant == "all" else a.variant.split(",")
                for seed in R.seeds(a.seeds):
                    borrow = None
                    for variant in variants:
                        if (level, variant, seed) in done:
                            continue
                        spec = {"pilot": pilot, "level": level, "options": dict(LEVELS[pilot][level], **extra), "variant": variant, "seed": seed, "out": out_dir,
                                "host": a.host, "port": a.port, "map": a.map, "max_wall": a.max_wall, "borrow": None if variant in HAZARD[pilot] else borrow, "bev": a.bev, "sheet": a.sheet, "policy": a.policy, "after_s": a.after_s, "gt3d": a.gt3d}
                        os.makedirs(out_dir, exist_ok=True)
                        for attempt in range(a.retries + 1):           # a run that hangs or ends without frames or onset is killed and tried again
                            proc = subprocess.Popen([sys.executable, "-m", "pilots.dump_bank", "--child", json.dumps(spec)], start_new_session=True)
                            try:
                                code = proc.wait(timeout=a.max_wall + a.hard_grace)
                            except subprocess.TimeoutExpired:
                                R.kill_group(proc)
                                code = "killed by the wall-clock limit"
                            run = None
                            if code == 0:
                                data = json.load(open(os.path.join(out_dir, "manifest.json")))
                                run = next((r for r in data["runs"] if (r["level"], r["variant"], r["seed"]) == (level, variant, seed)), None)
                                got = sum(1 for f in data["frames"] if (f["level"], f["variant"], f["seed"]) == (level, variant, seed))
                                if run and run["status"] == "ok" and got >= MIN_FRAME_SHARE * len(grid(0.0, after=a.after_s if a.after_s is not None else AFTER_S)):
                                    break                      # frames the camera dropped under load count as a failed attempt
                            print("{} {} {} s{}: attempt {} gave {}".format(pilot, level, variant, seed, attempt + 1, code if code != 0 else (run or {}).get("status")), flush=True)
                        if code != 0:
                            failed += 1
                            open(os.path.join(out_dir, "error_{}_{}_s{}.txt".format(level, variant, seed)), "w").write("exit: %s\n" % (code,))
                            print("{} {} {} s{}: FAILED ({})".format(pilot, level, variant, seed, code), flush=True)
                            continue
                        if run and run["onset_t_rel"] is not None and (borrow is None or variant in HAZARD[pilot]):
                            borrow = run["onset_t_rel"]                     # a control borrows the onset of the hazard run just before it
    finally:
        world.apply_settings(settings)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
