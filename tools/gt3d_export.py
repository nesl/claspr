"""The 3D ground truth of a bank dumped with ``--gt3d`` in the shape the analytic-visibility reader takes.

    python tools/gt3d_export.py --bank DIR --pilot a2 --out gt3d.json [--bones bones.json]

``gt3d.json``: ``{"<level>_<variant>_s<seed>": [actors that never move in the run], "<frame file stem>": [actors that move]}``, each actor ``{"name": type id, "loc": [x, y, z] the
world position of its bounding box centre (the transform plus the box's offset turned by the yaw), "yaw": degrees, "half": [hx, hy, hz]}``. The frame stem is the image file name without
``.png`` (frames join on it, or on level, variant, seed and k). ``--bones`` writes ``{"<frame file stem>": {bone: [x, y, z]}}`` for the walkers' bones.
"""
import argparse
import collections
import json
import math
import os

STILL_M = 0.01


def centre(rec):
    yaw = math.radians(rec["rot"][1])
    bx, by, bz = rec["bbox_loc"]
    return [rec["loc"][0] + bx * math.cos(yaw) - by * math.sin(yaw), rec["loc"][1] + bx * math.sin(yaw) + by * math.cos(yaw), rec["loc"][2] + bz]


def actor(rec):
    return {"name": rec["type"], "loc": centre(rec), "yaw": rec["rot"][1], "half": rec["extent"]}


def export(frames):
    """``(gt3d, bones)`` from the manifest frames."""
    runs = collections.defaultdict(list)
    for f in frames:
        if f.get("gt3d"):
            runs[(f["level"], f["variant"], f["seed"])].append(f)
    out, bones = {}, {}
    for (level, variant, seed), fs in runs.items():
        track = collections.defaultdict(list)
        for f in fs:
            for rec in f["gt3d"]:
                if rec.get("extent"):
                    track[rec["id"]].append((f, rec))
        still = {i for i, seen in track.items() if len(seen) == len(fs) and all(math.dist(r["loc"], seen[0][1]["loc"]) < STILL_M and abs(r["rot"][1] - seen[0][1]["rot"][1]) < 0.1 for _, r in seen)}
        out["{}_{}_s{}".format(level, variant, seed)] = [actor(seen[0][1]) for i, seen in sorted(track.items()) if i in still]
        for f in fs:
            stem = os.path.splitext(f["file"])[0]
            out[stem] = [actor(r) for r in f["gt3d"] if r.get("extent") and r["id"] not in still]
            walkers = {r["id"]: r["bones"] for r in f["gt3d"] if r.get("bones")}
            if walkers:
                bones[stem] = {"{}".format(i): b for i, b in walkers.items()}
    return out, bones


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bones")
    a = ap.parse_args(argv)
    frames = json.load(open(os.path.join(a.bank, a.pilot, "manifest.json")))["frames"]
    out, bones = export(frames)
    json.dump(out, open(a.out, "w"))
    if a.bones:
        json.dump(bones, open(a.bones, "w"))
    print("{} frames with gt3d".format(sum(1 for f in frames if f.get("gt3d"))))


if __name__ == "__main__":
    main()
