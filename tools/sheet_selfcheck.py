"""Automatic self-checks a pilot QA agent runs BEFORE posting a contact sheet (stdlib + numpy + OpenCV or Pillow; no CARLA).

Usage: python tools/sheet_selfcheck.py --frames-json FILE [--expect actor_in_ego_lane=1] [--expect actor_lane_differs=1] [--min-px 20]
Exit 0 when every check passes, 1 with a per-frame table of failures.

Schema of FILE: ``{"frames": [record, ...]}`` (or a bare list). One record per captured frame:
  path        image file (required)
  tick        simulator frame number (required)
  sim_time    simulation seconds (required)
  t_req       requested sample offset from onset in s, e.g. -1, 0, 0.5, 1, 2 (required for the frozen-tick check)
  series      "hazard" / "control" / ... ; frames of one series are compared in t_req order (default "")
  view        "front", "pole" or "bev" (default "front"); front gets the sky check, bev the grass check, all the warm/cool pixel check
  ego_lane    ego lane id (check d)
  actor_lanes list of the key actors' lane ids (check d)
  bbox        actor projected box [x1, y1, x2, y2] in pixels, or null when not projected (check c)
  dist        distance ego-actor in m (informational)
  size        [width, height] of the image (default: read from the file)
  cue_visible true when the actor must be visible in this frame (default true; check c only runs then)
  min_px      per-actor override of the minimum bbox height in px (default --min-px)
  grass_bbox  bev only: [x1, y1, x2, y2] of a vegetation patch; green must exceed blue there (else the colour check is skipped)
--expect keys: officer_outside_swept_path=1 (0.2-2.0 m outside the swept-path edge, facing the ego), actor_in_ego_lane=1 (every actor lane equals the ego lane), actor_lane_differs=1 (no actor lane equals the ego lane).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


MAGENTA_MAX = 0.002   # share of pixels near (255, 0, 255) above which a front/pole frame has a missing texture (or a debug marker) in view
MAGENTA_TOL = 60


def check_magenta(rgb):
    near = (rgb[:, :, 0] > 255 - MAGENTA_TOL) & (rgb[:, :, 1] < MAGENTA_TOL) & (rgb[:, :, 2] > 255 - MAGENTA_TOL)
    share = float(near.mean())
    return "texture: %.2f%% of the pixels are magenta (missing texture or a debug marker in view)" % (100 * share) if share > MAGENTA_MAX else None


ORANGE_MIN, ORANGE_SKY_MAX = 60, 0.2      # a pixel is orange when red exceeds blue by this; a frame fails above this fraction of its bright top pixels
DIFF_MIN = 1.0   # mean abs pixel difference (0-255) below which two frames count as the same image


def load_rgb(path):
    try:
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        return None if img is None else img[:, :, ::-1]
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))


def check_colour(rec, rgb):
    if rec.get("view", "front") == "bev":
        gb = rec.get("grass_bbox")
        if not gb:
            return None
        x1, y1, x2, y2 = (int(v) for v in gb)
        patch = rgb[y1:y2, x1:x2].astype(float)
        if patch.size and patch[:, :, 1].mean() <= patch[:, :, 2].mean():
            return "colour order: grass patch not green-dominant (BGR/RGB swap?)"
        return None
    if rec.get("view", "front") == "front" and orange_sky_fraction(rgb) > ORANGE_SKY_MAX:
        return "colour order: the sky region is orange (BGR/RGB swap?)"
    return check_magenta(rgb)


def orange_sky_fraction(rgb):
    """Fraction of the bright pixels in the top third that are strongly orange (red far above blue): a swapped blue sky is, while a white sky, beige
    facades and brick are not; yellow label text is left out. A frame with no bright pixels there (a wall fills the top) counts as 0."""
    top = rgb[: max(1, rgb.shape[0] // 3)].astype(int)
    r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
    bright = (r + g + b > 360) & ~((g > 200) & (b < 100))
    return float((bright & (r - b > ORANGE_MIN)).sum()) / max(1, int(bright.sum()))


def check_tint(rgb):
    """A daylight street scene has warm pixels (brick, roofs, dirt, skin) and few strongly blue ones: a swap or a blue-cast render has the opposite."""
    r, b = rgb[:, :, 0].astype(int), rgb[:, :, 2].astype(int)
    warm, cool = float((r - b > 25).mean()), float((b - r > 25).mean())
    if cool > 0.4 and cool > 5 * warm:
        return "colour: blue-dominant scene (%.0f%% cool vs %.0f%% warm pixels): R/B swap or a broken render" % (100 * cool, 100 * warm)
    return None


def check_actor(rec, size, min_px):
    if not rec.get("cue_visible", True):
        return None
    bb = rec.get("bbox")
    if not bb:
        return "actor: no projected bbox"
    x1, y1, x2, y2 = bb
    w, h = size
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
        return "actor: bbox %s outside the %dx%d image" % (list(bb), w, h)
    need = rec.get("min_px", min_px)
    if y2 - y1 < need:
        return "actor: bbox %.0f px tall, need >= %g" % (y2 - y1, need)
    return None


def check_lanes(rec, expect):
    ego, actors = rec.get("ego_lane"), rec.get("actor_lanes")
    if ego is None:
        return ["lane: ego lane id missing"]
    if not actors or any(a is None for a in actors):
        return ["lane: actor lane id missing"]
    out = []
    if expect.get("actor_in_ego_lane") == "1" and any(a != ego for a in actors):
        out.append("lane: actor lane %s differs from ego lane %s (expected same)" % (actors, ego))
    if expect.get("actor_lane_differs") == "1" and any(a == ego for a in actors):
        out.append("lane: actor lane %s equals ego lane %s (expected different)" % (actors, ego))
    return out


def check_outside_swept(rec, expect, lo=0.2, hi=2.0, facing_deg=150.0):
    """``officer_outside_swept_path=1``: the actor stands ``lo`` to ``hi`` m outside the edge of the ego's swept path and faces the ego."""
    if expect.get("officer_outside_swept_path") != "1":
        return []
    edge, yaw = rec.get("swept_edge_m"), rec.get("yaw_rel_deg")
    if edge is None or yaw is None:
        return ["swept path: edge distance or yaw missing"]
    out = []
    if not lo <= edge <= hi:
        out.append("swept path: %.2f m outside the edge, expected %g to %g m" % (edge, lo, hi))
    if abs(yaw) < facing_deg:
        out.append("swept path: yaw rel ego %.0f, not facing the ego" % yaw)
    return out


def check_frozen(group, images):
    """group: records of one series in t_req order; returns {index: [messages]}."""
    out = {}
    for i in range(1, len(group)):
        a, b = group[i - 1], group[i]
        msgs = []
        if not (b["tick"] > a["tick"] and b["sim_time"] > a["sim_time"]):
            same = [r for r in group if r["tick"] == b["tick"]]
            msgs.append("frozen: tick %s repeated at %s s" % (b["tick"], "/".join("%+g" % r["t_req"] for r in same)))
        ia, ib = images.get(a["path"]), images.get(b["path"])
        if ia is not None and ib is not None and ia.shape == ib.shape:
            d = float(np.abs(ia.astype(np.int16) - ib.astype(np.int16)).mean())
            if d < DIFF_MIN:
                msgs.append("frozen: image identical to %+g s (mean abs diff %.2f)" % (a["t_req"], d))
        if msgs:
            out[i] = msgs
    return out


def run(frames, expect=None, min_px=20):
    """Returns a list of (path, message) failures."""
    expect = expect or {}
    fails, images = [], {}
    for rec in frames:
        rgb = load_rgb(rec["path"]) if os.path.exists(rec["path"]) else None
        if rgb is None:
            fails.append((rec["path"], "image: missing or unreadable"))
            continue
        images[rec["path"]] = rgb
        size = rec.get("size") or [rgb.shape[1], rgb.shape[0]]
        msgs = [check_colour(rec, rgb), check_tint(rgb), check_actor(rec, size, min_px)] + check_lanes(rec, expect) + check_outside_swept(rec, expect)
        fails += [(rec["path"], m) for m in msgs if m]
    series = {}
    for rec in frames:
        if rec.get("t_req") is not None and rec.get("view", "front") != "bev":
            series.setdefault(rec.get("series", ""), []).append(rec)
    for name, group in series.items():
        group.sort(key=lambda r: r["t_req"])
        for i, msgs in check_frozen(group, images).items():
            fails += [(group[i]["path"], m) for m in msgs]
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames-json", required=True)
    ap.add_argument("--expect", action="append", default=[], metavar="K=V")
    ap.add_argument("--min-px", type=float, default=20)
    args = ap.parse_args(argv)
    with open(args.frames_json) as f:
        data = json.load(f)
    frames = data["frames"] if isinstance(data, dict) else data
    fails = run(frames, dict(e.split("=", 1) for e in args.expect), args.min_px)
    if not fails:
        print("self-check OK: %d frames" % len(frames))
        return 0
    w = max(len(p) for p, _ in fails)
    print("%-*s  FAILURE" % (w, "frame"))
    for p, m in fails:
        print("%-*s  %s" % (w, p, m))
    return 1


if __name__ == "__main__":
    sys.exit(main())
