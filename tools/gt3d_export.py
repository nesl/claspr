"""The 3D ground truth of a bank dumped with ``--gt3d`` in the shape the analytic-visibility reader takes.

    python tools/gt3d_export.py --bank DIR --pilot a2 --out gt3d.json [--bones bones.json]

``gt3d.json``: ``{"<level>_<variant>_s<seed>": [actors that never move in the run], "<frame file stem>": [actors that move]}``, each actor ``{"name": type id, "loc": [x, y, z] the
world position of its bounding box centre (the transform plus the box's offset turned by the yaw), "yaw": degrees, "half": [hx, hy, hz]}``. The frame stem is the image file name without
``.png`` (frames join on it, or on level, variant, seed and k). ``--bones`` writes ``{"<frame file stem>": {bone: [x, y, z]}}`` for the walkers' bones. A moving walker also carries ``edge_dist_m``: its ground distance to the ego lane's nearest edge (positive outside the lane, negative inside), computed from the run's road frame (``road_yaw``, ``bus_nose``, ``lane_width_m`` in the manifest params); ``--edges`` writes
``{"<level>_<variant>_s<seed>": {"near_edge": [[x, y, z], [x, y, z]], "far_edge": ..., "lane_width_m"}}`` so a detected box's foot point can be mapped to the same metres.
"""
import argparse
import collections
import json
import math
import os

STILL_M = 0.01
ANALYTIC_SHRINK_M = 0.35                             # a vehicle's box is bigger than its rounded body: the analytic test uses it this much smaller on every side (85% bone agreement with the seg on seeds 1, 3-7)
BONE_PAD_PX = 4                                      # margin round the walker's projected bones when finding its own instance id
LANE_BEFORE_M, LANE_AFTER_M = 20.0, 15.0           # the A2 ego-lane strip around the bus nose line (scenarios/a2.py)


def centre(rec):
    yaw = math.radians(rec["rot"][1])
    bx, by, bz = rec["bbox_loc"]
    return [rec["loc"][0] + bx * math.cos(yaw) - by * math.sin(yaw), rec["loc"][1] + bx * math.sin(yaw) + by * math.cos(yaw), rec["loc"][2] + bz]


def actor(rec):
    return {"name": rec["type"], "loc": centre(rec), "yaw": rec["rot"][1], "half": rec["extent"]}


def lane_frame(params):
    """The A2 road frame of a run from its params: origin (the bus nose), forward and right unit vectors, and the lane width; None if the params lack them."""
    if not all(params.get(k) is not None for k in ("road_yaw", "bus_nose", "lane_width_m")):
        return None
    yaw = math.radians(params["road_yaw"])
    f = (math.cos(yaw), math.sin(yaw))
    return {"origin": params["bus_nose"][:2], "forward": f, "right": (-f[1], f[0]), "width": params["lane_width_m"]}


def edge_dist_m(frame, x, y):
    """Metres from a ground point to the nearest edge of the ego lane (the strip from 0.5 to 1.5 lane widths left of the bus nose line): positive outside, negative inside."""
    lateral = (x - frame["origin"][0]) * frame["right"][0] + (y - frame["origin"][1]) * frame["right"][1]
    lo, hi = -1.5 * frame["width"], -0.5 * frame["width"]
    if lateral > hi:
        return lateral - hi
    return lo - lateral if lateral < lo else -min(lateral - lo, hi - lateral)


def lane_edges(frame, z):
    """The two ego-lane edges as world polylines ``{"near_edge", "far_edge"}`` (near: the edge next to the bus line), at height ``z``."""
    def line(lateral):
        return [[frame["origin"][0] + frame["forward"][0] * a + frame["right"][0] * lateral, frame["origin"][1] + frame["forward"][1] * a + frame["right"][1] * lateral, z]
                for a in (-LANE_BEFORE_M, LANE_AFTER_M)]
    return {"near_edge": line(-0.5 * frame["width"]), "far_edge": line(-1.5 * frame["width"]), "lane_width_m": frame["width"]}


def pixel(pose, point):
    """The (u, v) pixel of a world point for a frame ``pose`` (``camera`` [x, y, z, pitch, yaw, roll], ``width``, ``height``, ``fov``), None when it is behind the camera."""
    x, y, z, pitch, yaw = pose["camera"][:5]
    pitch, yaw = math.radians(pitch), math.radians(yaw)
    f = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    r = (-math.sin(yaw), math.cos(yaw), 0.0)
    up = (f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0])
    d = (point[0] - x, point[1] - y, point[2] - z)
    dot = lambda a, b: sum(p * q for p, q in zip(a, b))
    depth = dot(d, f)
    if depth <= 0.1:
        return None
    focal = pose["width"] / (2.0 * math.tan(math.radians(pose["fov"]) / 2.0))
    return pose["width"] / 2.0 + focal * dot(d, r) / depth, pose["height"] / 2.0 - focal * dot(d, up) / depth


def seg_visibility(frames, seg_dir):
    """``{frame stem: {walker id: {bone: label}}}`` for one run from the instance segmentation of the pole camera: ``walker`` when a pixel within 1 px of the projected bone carries the walker's
    own instance id, ``blocked`` when the bone is in the image but that pixel belongs to something else, ``offscreen`` outside it, ``unknown`` throughout a run whose segmentation never resolves the walker. The walker's instance id is the one found most often at its bone pixels over the run."""
    import numpy as np
    pix, ids = {}, {}
    for f in frames:
        stem = os.path.splitext(f["file"])[0]
        path = os.path.join(seg_dir, stem + ".npz")
        if f.get("pose") and os.path.exists(path):
            ids[stem] = np.load(path)["ids"]
    votes = collections.defaultdict(collections.Counter)
    for f in frames:
        stem = os.path.splitext(f["file"])[0]
        if stem not in ids:
            continue
        h, w = ids[stem].shape
        for rec in f["gt3d"]:
            hit = {}
            for name, xyz in (rec.get("bones") or {}).items():
                uv = pixel(f["pose"], xyz)
                if uv and 0 <= uv[0] < w and 0 <= uv[1] < h:
                    pix[stem, rec["id"], name] = hit[name] = (int(uv[0]), int(uv[1]))
            if hit:
                x1, x2 = min(u for u, _ in hit.values()) - BONE_PAD_PX, max(u for u, _ in hit.values()) + BONE_PAD_PX
                y1, y2 = min(v for _, v in hit.values()) - BONE_PAD_PX, max(v for _, v in hit.values()) + BONE_PAD_PX
                box = ids[stem][max(0, y1):y2 + 1, max(0, x1):x2 + 1]
                for i in {int(ids[stem][v, u]) for u, v in hit.values()} - {0}:
                    if 2 * int((box == i).sum()) >= int((ids[stem] == i).sum()):       # an id mostly outside the walker's own pixels is the scenery or an occluder
                        votes[rec["id"]][i] += int((box == i).sum())
    own = {i: next((k for k, _ in c.most_common() if k), None) for i, c in votes.items()}
    out = {}
    for f in frames:
        stem = os.path.splitext(f["file"])[0]
        if stem not in ids:
            continue
        h, w = ids[stem].shape
        out[stem] = {}
        for rec in f["gt3d"]:
            if not rec.get("bones"):
                continue
            labels = {}
            for name in rec["bones"]:
                at = pix.get((stem, rec["id"], name))
                if own.get(rec["id"]) is None:
                    labels[name] = "unknown"           # no instance id of its own in this run's segmentation: the walker is not resolved
                elif at is None:
                    labels[name] = "offscreen"
                else:
                    near = ids[stem][max(0, at[1] - 1):at[1] + 2, max(0, at[0] - 1):at[0] + 2]
                    labels[name] = "walker" if own[rec["id"]] in near else "blocked"
            out["{}".format(stem)]["{}".format(rec["id"])] = labels
    return out


def segment_hits_box(a, b, rec):
    """True if the segment a-b passes through the (yaw-turned) bounding box of the vehicle ``rec`` (slab test in the box's frame)."""
    cx, cy, cz = centre(rec)
    half = [max(0.05, e - ANALYTIC_SHRINK_M) for e in rec["extent"]]
    yaw = math.radians(rec["rot"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    local = lambda p: ((p[0] - cx) * c + (p[1] - cy) * s, -(p[0] - cx) * s + (p[1] - cy) * c, p[2] - cz)
    p, q = local(a), local(b)
    lo, hi = 0.0, 1.0
    for i in range(3):
        d = q[i] - p[i]
        if abs(d) < 1e-9:
            if abs(p[i]) > half[i]:
                return False
            continue
        t0, t1 = sorted(((-half[i] - p[i]) / d, (half[i] - p[i]) / d))
        lo, hi = max(lo, t0), min(hi, t1)
        if lo > hi:
            return False
    return True


def analytic_visibility(frames):
    """``{frame stem: {walker id: {bone: label}}}`` from the 3D poses alone, for a run whose segmentation does not resolve the walker: ``blocked`` when the segment from the pole camera to the bone
    passes through the box of a vehicle (the bus, a car), else ``walker``; ``offscreen`` outside the image. Trees and buildings are not in the 3D list, so they never block."""
    out = {}
    for f in frames:
        pose = f.get("pose")
        if not pose:
            continue
        cam = pose["camera"][:3]
        cars = [r for r in f["gt3d"] if r.get("extent") and not r.get("bones")]
        out[os.path.splitext(f["file"])[0]] = {"{}".format(r["id"]): {
            name: "offscreen" if not (pixel(pose, xyz) and 0 <= pixel(pose, xyz)[0] < pose["width"] and 0 <= pixel(pose, xyz)[1] < pose["height"]) else
            "blocked" if any(segment_hits_box(cam, xyz, c) for c in cars) else "walker" for name, xyz in r["bones"].items()} for r in f["gt3d"] if r.get("bones")}
    return out


def export(frames, runs=(), seg_dir=None):
    """``(gt3d, bones, edges, vis)`` from the manifest frames and runs: every moving walker carries ``edge_dist_m`` (when the run's params give the road frame), ``edges`` is ``{run key: lane edges}``,
    ``vis`` is ``{frame stem: {walker id: {bone: label}}}`` from the pole's segmentation (``seg_visibility``, with ``seg_dir``) plus, as ``ego``, the dump's rays from the ego camera."""
    params = {(r["level"], r["variant"], r["seed"]): r.get("params") or {} for r in runs}
    runs = collections.defaultdict(list)
    for f in frames:
        if f.get("gt3d"):
            runs[(f["level"], f["variant"], f["seed"])].append(f)
    out, bones, edges, vis = {}, {}, {}, {}
    for (level, variant, seed), fs in runs.items():
        track = collections.defaultdict(list)
        for f in fs:
            for rec in f["gt3d"]:
                if rec.get("extent"):
                    track[rec["id"]].append((f, rec))
        still = {i for i, seen in track.items() if len(seen) == len(fs) and all(math.dist(r["loc"], seen[0][1]["loc"]) < STILL_M and abs(r["rot"][1] - seen[0][1]["rot"][1]) < 0.1 for _, r in seen)}
        key = "{}_{}_s{}".format(level, variant, seed)
        seen_by_seg = seg_visibility(fs, seg_dir) if seg_dir else {}
        analytic = analytic_visibility(fs) if seg_dir else {}
        out[key] = [actor(seen[0][1]) for i, seen in sorted(track.items()) if i in still]
        road = lane_frame(params.get((level, variant, seed), {}))
        if road:
            edges[key] = lane_edges(road, min(seen[0][1]["loc"][2] for seen in track.values()))
        for f in fs:
            stem = os.path.splitext(f["file"])[0]
            out[stem] = [dict(actor(r), **({"edge_dist_m": edge_dist_m(road, r["loc"][0], r["loc"][1])} if road and r["type"].startswith("walker.") else {})) for r in f["gt3d"] if r.get("extent") and r["id"] not in still]
            walkers = {r["id"]: r["bones"] for r in f["gt3d"] if r.get("bones")}
            if walkers:
                bones[stem] = {"{}".format(i): b for i, b in walkers.items()}
            from_ego = {r["id"]: r["bones_vis_ego"] for r in f["gt3d"] if r.get("bones_vis_ego")}
            if seg_dir:
                vis[stem] = seen_by_seg.get(stem, {})
                if any(label == "unknown" for labels in vis[stem].values() for label in labels.values()):
                    vis[stem] = dict(analytic.get(stem, {}), source="analytic")
            if from_ego:
                vis.setdefault(stem, {})["ego"] = {"{}".format(i): b for i, b in from_ego.items()}
    return out, bones, edges, vis


def poses(frames):
    """``{frame stem: {camera: [x, y, z, pitch, yaw, roll], ego, width, height, fov}}``: every frame's camera pose and intrinsics."""
    return {os.path.splitext(f["file"])[0]: f["pose"] for f in frames if f.get("pose")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bones")
    ap.add_argument("--bones-vis", help="per walker bone: seen by the pole camera (walker / blocked / offscreen, from its segmentation) and the ego-camera rays")
    ap.add_argument("--poses", help="the camera pose and intrinsics of every frame")
    ap.add_argument("--edges", help="the ego-lane edge polylines per run, in world coordinates")
    a = ap.parse_args(argv)
    data = json.load(open(os.path.join(a.bank, a.pilot, "manifest.json")))
    frames = data["frames"]
    out, bones, edges, vis = export(frames, data["runs"], os.path.join(a.bank, a.pilot, "seg") if a.bones_vis else None)
    json.dump(out, open(a.out, "w"))
    if a.bones:
        json.dump(bones, open(a.bones, "w"))
    if a.edges:
        json.dump(edges, open(a.edges, "w"))
    if a.bones_vis:
        json.dump(vis, open(a.bones_vis, "w"))
    if a.poses:
        json.dump(poses(frames), open(a.poses, "w"))
    print("{} frames with gt3d".format(sum(1 for f in frames if f.get("gt3d"))))


if __name__ == "__main__":
    main()
