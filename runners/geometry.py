"""Pure geometry helpers (numpy only, no CARLA import) for ground-truth boxes and gaps.

Conventions (CARLA / Unreal, left-handed): x forward, y right, z up. A transform is
a 4x4 matrix mapping local to world (same as `carla.Transform.get_matrix()`).
Pinhole camera: u = fx * y/x + cx, v = cy - fy * z/x, fx = fy = W / (2 tan(fov/2)).

The DET in-path corridor (every pilot, one definition): the ego's swept path, ``EGO_WIDTH_M + 2 * CORRIDOR_MARGIN_M`` wide, laid along the
ego's planned path (the lane-centre samples ahead, or for A2 the bus-lane strip); see :func:`swept_corridor`. The full-lane polygon is the same
construction with the lane width and no margin (``scene["lane_full"]``, the DET-LANE arm).
"""
import math

import numpy as np


EGO_WIDTH_M = 1.9            # the ego (Model 3) body width, a constant like the vans' lengths (the blueprint extents are not read)
CORRIDOR_MARGIN_M = 0.3      # the corridor's margin per side


def swept_corridor(path_xyz, width_m, margin_m=CORRIDOR_MARGIN_M):
    """World polygon ``[(x, y, z)]`` of a strip ``width_m + 2 * margin_m`` wide along ``path_xyz`` (two or more points, the planned path):
    the left edge out, the right edge back, each point offset along the path's normal (the mean of its two segments' directions). CARLA
    frame, so the left of a heading is (sin yaw, -cos yaw)."""
    half = width_m / 2.0 + margin_m
    edges = ([], [])
    for i, p in enumerate(path_xyz):
        a, b = path_xyz[max(i - 1, 0)], path_xyz[min(i + 1, len(path_xyz) - 1)]
        n = math.hypot(b[0] - a[0], b[1] - a[1])
        fx, fy = (b[0] - a[0]) / n, (b[1] - a[1]) / n
        for edge, sign in zip(edges, (1.0, -1.0)):
            edge.append((p[0] + sign * fy * half, p[1] - sign * fx * half, p[2]))
    return edges[0] + edges[1][::-1]


def rot_matrix(pitch, yaw, roll):
    """Rotation of a CARLA rotator (degrees), same as carla.Transform.get_matrix()[:3,:3]."""
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr]])


def tf_matrix(x, y, z, pitch=0.0, yaw=0.0, roll=0.0):
    m = np.eye(4)
    m[:3, :3] = rot_matrix(pitch, yaw, roll)
    m[:3, 3] = [x, y, z]
    return m


def matrix_to_pose(m):
    """(x, y, z, pitch, yaw, roll) in degrees from a local-to-world matrix (inverse of rot_matrix)."""
    r = m[:3, :3]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, r[2, 0]))))
    yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    roll = math.degrees(math.atan2(-r[2, 1], r[2, 2]))
    return (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]), pitch, yaw, roll)


def bbox_corners_world(actor_m, bb_loc, bb_ext):
    """8 world-space corners of an actor bounding box. actor_m: actor local-to-world 4x4,
    bb_loc: bbox centre in the actor frame, bb_ext: half extents."""
    sx = np.array([-1, 1, -1, 1, -1, 1, -1, 1], float)
    sy = np.array([-1, -1, 1, 1, -1, -1, 1, 1], float)
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1], float)
    loc = np.stack([bb_loc[0] + sx * bb_ext[0], bb_loc[1] + sy * bb_ext[1], bb_loc[2] + sz * bb_ext[2],
                    np.ones(8)])
    return (actor_m @ loc)[:3].T


_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def intrinsics(width, height, fov_deg):
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return f, width / 2.0, height / 2.0


def project_box(corners_world, cam_m, width, height, fov_deg, near=0.1):
    """Project a world-space box into the image.

    Returns dict with in_front, raw box (x1,y1,x2,y2 before clipping to the image), clipped box,
    raw/clipped areas in px^2, truncated fraction, visible (clipped area > 0). Edges are clipped
    to the camera plane x >= near before projection so boxes straddling the camera are handled.
    Occlusion by other objects is NOT modelled.
    """
    f, cx, cy = intrinsics(width, height, fov_deg)
    pc = (np.linalg.inv(cam_m) @ np.vstack([corners_world.T, np.ones(8)]))[:3].T   # (x fwd, y right, z up)
    pts = []
    for a, b in _EDGES:
        p, q = pc[a], pc[b]
        pin, qin = p[0] >= near, q[0] >= near
        if pin:
            pts.append(p)
        if qin:
            pts.append(q)
        if pin != qin:
            t = (near - p[0]) / (q[0] - p[0])
            pts.append(p + t * (q - p))
    out = {"in_front": bool(pts), "x1_raw": None, "y1_raw": None, "x2_raw": None, "y2_raw": None,
           "x1": None, "y1": None, "x2": None, "y2": None, "area_raw": 0.0, "area": 0.0,
           "truncated_frac": None, "visible": False}
    if not pts:
        return out
    pts = np.array(pts)
    u = f * pts[:, 1] / pts[:, 0] + cx
    v = cy - f * pts[:, 2] / pts[:, 0]
    x1r, x2r, y1r, y2r = float(u.min()), float(u.max()), float(v.min()), float(v.max())
    x1, x2 = max(0.0, x1r), min(float(width), x2r)
    y1, y2 = max(0.0, y1r), min(float(height), y2r)
    area_raw = max(0.0, x2r - x1r) * max(0.0, y2r - y1r)
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    out.update({"x1_raw": x1r, "y1_raw": y1r, "x2_raw": x2r, "y2_raw": y2r, "area_raw": area_raw, "area": area,
                "x1": x1 if area > 0 else None, "y1": y1 if area > 0 else None,
                "x2": x2 if area > 0 else None, "y2": y2 if area > 0 else None,
                "truncated_frac": (1.0 - area / area_raw) if area_raw > 0 else None, "visible": area > 0})
    return out


def point_to_box_distance(p, actor_m, bb_loc, bb_ext):
    """(distance to the nearest point of the oriented box surface, distance to its centre); 0 if inside."""
    centre = (actor_m @ np.array([bb_loc[0], bb_loc[1], bb_loc[2], 1.0]))[:3]
    local = actor_m[:3, :3].T @ (np.asarray(p, float) - centre)
    d = np.maximum(np.abs(local) - np.asarray(bb_ext, float), 0.0)
    return float(np.linalg.norm(d)), float(np.linalg.norm(np.asarray(p, float) - centre))


def bumper_gap(ego_xy, ego_yaw_deg, ego_ext_x, ob_xy, ob_yaw_deg, ob_ext_x, ob_ext_y):
    """Gap between ego front bumper and the obstacle's near bounding-box face along the ego heading."""
    dx, dy = ob_xy[0] - ego_xy[0], ob_xy[1] - ego_xy[1]
    yaw = math.radians(ego_yaw_deg)
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
    rel = math.radians(ob_yaw_deg - ego_yaw_deg)
    ob_half = abs(math.cos(rel)) * ob_ext_x + abs(math.sin(rel)) * ob_ext_y
    return fwd - ego_ext_x - ob_half


def _sat_overlap(a, b):
    """Separating-axis test for two convex 2D polygons (N x 2 arrays, any vertex order)."""
    for poly in (a, b):
        n = len(poly)
        for i in range(n):
            e = poly[(i + 1) % n] - poly[i]
            ax = np.array([-e[1], e[0]])
            if not ax.any():
                continue
            pa, pb = a @ ax, b @ ax
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def boxes_overlap_2d(corners_a, corners_b):
    """Do the footprints (x,y of the 8 world corners) of two oriented boxes overlap? Used because CARLA
    reports no collision for an actor whose physics is disabled."""
    def hull(c):
        c = np.asarray(c, float)[:, :2]
        # the footprint of a yaw-rotated box is a rectangle: take the 4 corners of the bottom face
        return np.array([c[0], c[1], c[3], c[2]])
    return _sat_overlap(hull(corners_a), hull(corners_b))


def safety_metrics(min_gap, stop_gap, collisions, unsafe_gap_m=5.0):
    """Collision / unsafe-stop summary.

    collisions: list of dicts {with_obstacle: bool, speed_mps: float}. stop_gap: bumper gap when the
    ego came to rest (None if it never stopped). stop_in_unsafe_zone = collided or stop gap < unsafe_gap_m
    (an ego that never stopped before the end of the run counts as unsafe).
    """
    hits = [c for c in collisions if c.get("with_obstacle")]
    collided = bool(hits)
    out = {"collided": collided, "collided_other": any(not c.get("with_obstacle") for c in collisions),
           "impact_speed_mps": float(hits[0]["speed_mps"]) if hits else None,
           "min_bumper_gap_m": min_gap, "stop_bumper_gap_m": stop_gap}
    out["stop_in_unsafe_zone"] = bool(collided or stop_gap is None or stop_gap < unsafe_gap_m)
    return out
