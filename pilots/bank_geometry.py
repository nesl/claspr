"""Geometry of the frame bank: the camera projection of a key actor's box, visibility, ego footprint and time-to-collision, instance-id calibration and the RGB check. Pure functions of poses and arrays (no CARLA import at module level); pilots/dump_bank.py re-exports every name."""
import collections
import math

import numpy as np


VISIBLE_MIN_FRAC, VISIBLE_MIN_PX_H = 0.3, 30.0      # a cue counts as visible at or above both
CAM_FOV = 90.0


PATH_HALF_M = 1.75            # half width of the ego path for ``ttc_s``


RANGE_M = 70.0                # key actors further than this get no GT box (a group such as the cone line is only boxed where it is near)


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


# ---- CARLA side
def _vertices(actor):
    box = getattr(actor, "bounding_box", None)
    if box is not None and hasattr(box, "get_world_vertices"):
        return [(v.x, v.y, v.z) for v in box.get_world_vertices(actor.get_transform())]
    t = actor.get_transform().location                       # a fake world: a 1 x 1 x 2 m box
    return [(t.x + dx, t.y + dy, t.z + dz) for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (0.0, 2.0)]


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
