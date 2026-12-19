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


def export(frames, runs=()):
    """``(gt3d, bones, edges)`` from the manifest frames and runs: every moving walker carries ``edge_dist_m`` (when the run's params give the road frame), ``edges`` is ``{run key: lane edges}``."""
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
            seen = {r["id"]: r["bones_vis"] for r in f["gt3d"] if r.get("bones_vis")}
            from_ego = {r["id"]: r["bones_vis_ego"] for r in f["gt3d"] if r.get("bones_vis_ego")}
            if seen:
                vis[stem] = {"{}".format(i): b for i, b in seen.items()}
                if from_ego:
                    vis[stem]["ego"] = {"{}".format(i): b for i, b in from_ego.items()}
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
    ap.add_argument("--bones-vis", help="what a ray from the pole camera to each walker bone hits first, per frame")
    ap.add_argument("--poses", help="the camera pose and intrinsics of every frame")
    ap.add_argument("--edges", help="the ego-lane edge polylines per run, in world coordinates")
    a = ap.parse_args(argv)
    data = json.load(open(os.path.join(a.bank, a.pilot, "manifest.json")))
    frames = data["frames"]
    out, bones, edges, vis = export(frames, data["runs"])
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
