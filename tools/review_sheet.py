"""The acceptance sheet of one pilot, seed and level from a dump_bank manifest (docs: render acceptance checklist).

    python tools/review_sheet.py --manifest <bank>/<pilot>/manifest.json --level L1 --seed 1 --out sheet.jpg [--cell 640]

Rows: the hazard variant then the control; columns: the frames at onset -1, 0, +0.5, +1 and +2 s, then the top-down shot at the onset when
the run has one (``dump_bank --bev``). Each frame is labelled with the time from the onset and the tick time, the distance to each key actor
in view data (centre to centre), and the lane id of the ego and of each key actor.
"""
import argparse
import json
import os

import cv2
import numpy as np

COLUMNS = (-4, 0, 2, 4, 8)             # frame index k, in 0.25 s steps from the onset


def label_lines(frame):
    keys = frame["keys"]
    lanes = frame.get("lanes", {})
    lines = ["t={:+.2f}s tick {} sim {:.2f}s".format(frame["t_from_onset_s"], frame.get("tick", "?"), frame.get("tick_s", float("nan"))),
             "ego lane {} speed {:.1f} m/s".format(lanes.get("ego", "?"), frame["ego_speed"])]
    for name, k in keys.items():
        d = k.get("distance_m")
        box = k.get("box")
        lines.append("{}: {} lane {}{}".format(name, "{:.1f} m".format(d) if d is not None else "-", lanes.get(name, "?"),
                                                " box {:.0f}x{:.0f} px".format(box[2] - box[0], box[3] - box[1]) if box else " (not in view)"))
    return lines


def put(img, lines):
    for i, text in enumerate(lines):
        y = 22 + 20 * i
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def extra_row(spec, level, seed, cell):
    """A row from another dump_bank run: ``MANIFEST,VARIANT,K1:K2:...,TITLE`` (frames at those 0.25 s steps from the onset, the top-down shot last)."""
    manifest, variant, ks, title = spec.split(",", 3)
    data = json.load(open(manifest))
    base = os.path.dirname(manifest)
    h = int(cell * 9 / 16)
    cells = []
    for k in (int(x) for x in ks.split(":")):
        frame = next((f for f in data["frames"] if (f["level"], f["variant"], f["seed"], f["k"]) == (level, variant, seed, k)), None)
        if frame is None:
            cells.append(put(np.zeros((h, cell, 3), np.uint8), [title, "no frame k={}".format(k)]))
        else:
            cells.append(put(cv2.resize(cv2.imread(os.path.join(base, frame["file"])), (cell, h)), [title] + label_lines(frame)))
    run = next(r for r in data["runs"] if (r["level"], r["variant"], r["seed"]) == (level, variant, seed))
    bev = os.path.join(base, run["bev"]) if run.get("bev") else None
    cells.append(put(cv2.resize(cv2.imread(bev), (cell, h)), [title + " top-down at onset"]) if bev else np.zeros((h, cell, 3), np.uint8))
    return np.hstack(cells)


def build(manifest, level, seed, cell=640, extras=(), full_bev=False):
    data = json.load(open(manifest))
    base = os.path.dirname(manifest)
    h = int(cell * 9 / 16)
    runs = [r for r in data["runs"] if r["level"] == level and r["seed"] == seed]
    rows = []
    for run in runs:
        cells = []
        for k in COLUMNS:
            frame = next((f for f in data["frames"] if (f["level"], f["variant"], f["seed"], f["k"]) == (level, run["variant"], seed, k)), None)
            if frame is None:
                img = np.zeros((h, cell, 3), np.uint8)
                put(img, ["no frame k={}".format(k)])
            else:
                img = put(cv2.resize(cv2.imread(os.path.join(base, frame["file"])), (cell, h)), [run["variant"]] + label_lines(frame))
            cells.append(img)
        bev = os.path.join(base, run["bev"]) if run.get("bev") else None
        cells.append(put(cv2.resize(cv2.imread(bev), (cell, h)), [run["variant"] + " top-down at onset"]) if bev else np.zeros((h, cell, 3), np.uint8))
        rows.append(np.hstack(cells))
    if not rows:
        raise SystemExit("no runs for {} s{}".format(level, seed))
    sheet = np.vstack(rows + [extra_row(e, level, seed, cell) for e in extras])
    full = [put(cv2.imread(os.path.join(base, r["bev"])), [r["variant"] + " top-down at onset, full size"]) for r in runs if r.get("bev")]
    if full and full_bev:
        strip = np.hstack(full)
        width = max(sheet.shape[1], strip.shape[1])
        pad = lambda a: np.pad(a, ((0, 0), (0, width - a.shape[1]), (0, 0)))
        sheet = np.vstack([pad(sheet), pad(strip)])
    return sheet


def passed(key, min_dist=1.0):
    """True once the actor is level with or behind the ego: no projected box, or distance at or below ``min_dist`` m."""
    d = key.get("distance_m")
    return key.get("box") is None and d is not None and d <= min_dist or d is not None and d <= 0


def swept_edge(key, lanes_px, margin=0.3):
    """Metres from the actor's centre to the edge of the ego's swept path (positive outside); None without a lateral offset."""
    if key.get("right_m") is None:
        return None
    width = (lanes_px or {}).get("ego_width_m", 1.9)
    return abs(key["right_m"]) - (width / 2 + margin)


def frames_json(manifest, level, seed, cue="prop", visible_from=0.5, min_px=10):
    """Records for ``tools/sheet_selfcheck.py``: one per sheet frame, the cue actor ``cue`` as the key actor (must be in view from ``visible_from`` s on)."""
    data = json.load(open(manifest))
    base = os.path.dirname(os.path.abspath(manifest))
    out = []
    for f in data["frames"]:
        if (f["level"], f["seed"]) != (level, seed) or f["k"] not in COLUMNS:
            continue
        key = f["keys"].get(cue, {})
        t = f["t_from_onset_s"]
        out.append({"path": os.path.join(base, f["file"]), "tick": f.get("tick", 0), "sim_time": f["tick_s"], "t_req": t, "series": f["variant"], "view": "front",
                    "ego_lane": f["lanes"].get("ego"), "actor_lanes": [f["lanes"][cue]] if cue in f["lanes"] else [], "bbox": key.get("box"),
                    "dist": key.get("distance_m"), "yaw_rel_deg": key.get("yaw_rel_deg"), "swept_edge_m": swept_edge(key, f.get("lanes_px")), "cue_visible": t >= visible_from and not passed(key), "min_px": min_px})
    return {"frames": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--level", default="L1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cell", type=int, default=640)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-json", help="also write the records for tools/sheet_selfcheck.py here")
    ap.add_argument("--cue", default="prop")
    ap.add_argument("--full-bev", action="store_true", help="add the top-down shots at full size as a last row")
    ap.add_argument("--extra", action="append", default=[], metavar="MANIFEST,VARIANT,K1:K2:..,TITLE", help="more rows from other dump_bank runs")
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(a.out, build(a.manifest, a.level, a.seed, a.cell, a.extra, a.full_bev), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if a.frames_json:
        json.dump(frames_json(a.manifest, a.level, a.seed, a.cue), open(a.frames_json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
