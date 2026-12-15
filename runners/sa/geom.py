"""Camera geometry, depth decoding, ground-truth distance and the speed estimator for Class A.

CARLA frames: x forward, y right, z up (left-handed). Camera rotation: yaw about z, pitch about the
right axis (negative pitch looks down).
"""
import math

import numpy as np


def decode_depth(raw, height, width):
    """CARLA depth image bytes (BGRA, uint8) -> float32 metres.

    depth_m = (R + G*256 + B*65536) / (2^24 - 1) * 1000, where R, G, B are the colour channels.
    raw_data is BGRA, so byte 0 is B, byte 1 is G, byte 2 is R.
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4).astype(np.float64)
    b, g, r = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return ((r + g * 256.0 + b * 65536.0) / (256.0 ** 3 - 1.0) * 1000.0).astype(np.float32)


def encode_depth(depth_m, height, width):
    """Inverse of decode_depth (for tests): metres -> BGRA bytes."""
    v = np.round(np.asarray(depth_m, dtype=np.float64) / 1000.0 * (256 ** 3 - 1)).astype(np.int64)
    out = np.zeros((height, width, 4), np.uint8)
    out[:, :, 2] = v % 256            # R
    out[:, :, 1] = (v // 256) % 256   # G
    out[:, :, 0] = (v // 65536) % 256  # B
    out[:, :, 3] = 255
    return out.tobytes()


class Camera:
    def __init__(self, x, y, z, yaw, pitch, width, height, fov):
        self.pos = np.array([x, y, z], float)
        self.w, self.h = int(width), int(height)
        self.fov = float(fov)
        self.f = self.w / (2.0 * math.tan(math.radians(self.fov) / 2.0))
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        cy_, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        self.fwd = np.array([cp * cy_, cp * sy, sp])
        self.right = np.array([-sy, cy_, 0.0])
        self.up = np.cross(self.fwd, self.right)

    @classmethod
    def from_cfg(cls, cam):
        p = cam["pose"]
        return cls(p["x"], p["y"], p["z"], p.get("yaw", 0.0), p["pitch"], cam["width"], cam["height"], cam["fov"])

    def project(self, pts):
        """World points (N,3) -> (u, v, depth_along_axis)."""
        d = np.asarray(pts, float) - self.pos
        zc = d @ self.fwd
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.cx + self.f * (d @ self.right) / zc
            v = self.cy - self.f * (d @ self.up) / zc
        return u, v, zc

    def backproject(self, u, v, depth):
        """Pixel + depth along the optical axis -> world point."""
        return (self.pos + depth * self.fwd + depth * (u - self.cx) / self.f * self.right
                - depth * (v - self.cy) / self.f * self.up)


def ground_point(cam, u, v, ground_z):
    """Intersect the ray through pixel (u, v) with the horizontal plane z = ground_z; None if it does not hit."""
    d = cam.fwd + (u - cam.cx) / cam.f * cam.right - (v - cam.cy) / cam.f * cam.up
    if d[2] >= -1e-9:
        return None
    t = (ground_z - cam.pos[2]) / d[2]
    return cam.pos + t * d


def box_corners_world(cx, cy, cz, yaw_deg, ex, ey, ez, off=(0.0, 0.0, 0.0)):
    """8 world corners of an oriented box. (cx,cy,cz) actor origin, off = bbox.location in actor frame."""
    sy, cyw = math.sin(math.radians(yaw_deg)), math.cos(math.radians(yaw_deg))
    out = []
    for sx in (-1, 1):
        for sy_ in (-1, 1):
            for sz in (-1, 1):
                lx, ly, lz = off[0] + sx * ex, off[1] + sy_ * ey, off[2] + sz * ez
                out.append((cx + cyw * lx - sy * ly, cy + sy * lx + cyw * ly, cz + lz))
    return np.array(out)


def project_box(cam, corners):
    """Return clipped (x1,y1,x2,y2) of the projected box or None if behind the camera / outside the image."""
    u, v, z = cam.project(corners)
    if np.any(z <= 0.1):
        return None
    x1, y1, x2, y2 = u.min(), v.min(), u.max(), v.max()
    x1, x2 = max(0.0, x1), min(cam.w - 1.0, x2)
    y1, y2 = max(0.0, y1), min(cam.h - 1.0, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return float(x1), float(y1), float(x2), float(y2)


def ray_obb_distance(origin, target, centre, yaw_deg, ex, ey, ez):
    """Distance from origin along the ray towards `target` to the entry point of the oriented box.

    Returns 0.0 if the origin is inside the box and NaN if the ray misses it.
    """
    o = np.asarray(origin, float) - np.asarray(centre, float)
    d = np.asarray(target, float) - np.asarray(origin, float)
    n = np.linalg.norm(d)
    d = d / n
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])   # world -> box frame
    o, d = rot @ o, rot @ d
    ext = np.array([ex, ey, ez])
    tmin, tmax = -np.inf, np.inf
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if abs(o[i]) > ext[i]:
                return float("nan")
            continue
        t1, t2 = (-ext[i] - o[i]) / d[i], (ext[i] - o[i]) / d[i]
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    if tmax < max(tmin, 0.0):
        return float("nan")
    return max(tmin, 0.0)


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def central_depth(depth, box, frac=0.2):
    """Median depth (m) in the central `frac` (of width and height) of the box; NaN if unusable.

    Pixels at or beyond the far plane (sky, >= 999 m) are ignored.
    """
    h, w = depth.shape
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    hw, hh = (box[2] - box[0]) * frac / 2.0, (box[3] - box[1]) * frac / 2.0
    x1, x2 = int(max(0, math.floor(cx - hw))), int(min(w, math.ceil(cx + hw) + 1))
    y1, y2 = int(max(0, math.floor(cy - hh))), int(min(h, math.ceil(cy + hh) + 1))
    roi = depth[y1:y2, x1:x2].ravel()
    roi = roi[np.isfinite(roi) & (roi < 999.0) & (roi > 0.0)]
    return float(np.median(roi)) if roi.size else float("nan")


class SpeedWindow:
    """Speed from a sliding window of timestamped positions.

    Each coordinate gets a least-squares line over the window; speed is the norm of the three slopes
    (|slope| of the fitted 3D line). Needs `n` detections before the first estimate.
    """

    def __init__(self, n=10):
        self.n = n
        self.t, self.p = [], []

    def add(self, t, pos):
        self.t.append(float(t))
        self.p.append(np.asarray(pos, float))
        if len(self.t) > self.n:
            self.t.pop(0)
            self.p.pop(0)
        return self.estimate()

    def estimate(self):
        if len(self.t) < self.n:
            return None
        t = np.array(self.t)
        if t.max() - t.min() <= 0:
            return None
        P = np.array(self.p)
        tc = t - t.mean()
        slopes = (tc[:, None] * (P - P.mean(axis=0))).sum(axis=0) / (tc ** 2).sum()
        return float(np.linalg.norm(slopes))
