"""Contact sheets of a frame bank, for the person who signs it off (tools/visual_qa.py picks up ``contact_*.jpg``).

    python tools/bank_sheet.py --bank <bank dir> --pilot b2 [--cols 6 --width 320]

Writes ``<bank>/<pilot>/contact_<level>_s<seed>.jpg``, one per (level, seed), from the frames of ``<bank>/<pilot>/manifest.json`` (a frame whose PNG is
missing there is looked up by its id in ``<bank>/bank.jsonl`` when that exists). One tile per frame in time order, the variants one below the other
(a variant with more frames than ``--cols`` wraps onto further lines), each tile labelled with the variant, k (0.25 s steps from the onset) and the
hazard cue's visibility: ``visible``/``hidden`` with the visible fraction and box height in px, or ``not in view``. Frames flagged ``history_only`` are skipped.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilots.bank_rows import PRIMARY, frame_id  # noqa: E402

GAP_PX = 10


def cue_of(pilot, frame):
    """``(name, key dict)`` of the cue the tile reports: the pilot's primary key actor if the frame has it, else the first key."""
    keys = frame.get("keys") or {}
    name = next((n for n in PRIMARY.get(pilot, ()) + tuple(keys) if n in keys), None)
    return name, keys.get(name) if name else None


def cue_text(pilot, frame):
    name, key = cue_of(pilot, frame)
    if key is None:
        return "no cue"
    if not key.get("box"):
        return "%s: not in view" % name
    text = "%s: " % name
    if key.get("visible") is not None:
        text += "visible" if key["visible"] else "hidden"
        if key.get("visible_frac") is not None:
            text += " %.2f" % key["visible_frac"]
    else:
        text += "in view"
    return text + " h=%.0fpx" % (key["box"][3] - key["box"][1])


def put(img, lines):
    for i, text in enumerate(lines):
        y = 16 + 15 * i
        cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def image_path(bank, pilot, frame, rows):
    path = os.path.join(bank, pilot, frame["file"])
    if not os.path.exists(path):
        row = rows.get(frame_id(pilot, frame))
        if row and row.get("image"):
            path = os.path.join(bank, row["image"])
    return path


def bank_rows(bank):
    path = os.path.join(bank, "bank.jsonl")
    if not os.path.exists(path):
        return {}
    return {r["id"]: r for r in (json.loads(line) for line in open(path) if line.strip())}


def tile(pilot, frame, path, width):
    img = cv2.imread(path)
    if img is None:
        img = np.zeros((int(width * 9 / 16), width, 3), np.uint8)
        label = ["MISSING " + os.path.basename(path)]
    else:
        img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))))
        label = []
    return put(img, ["%s k=%+d (%+.2fs)" % (frame["variant"], frame["k"], frame["t_from_onset_s"]), cue_text(pilot, frame)] + label)


def sheet(bank, pilot, level, seed, frames, cols, width, rows):
    lines, height = [], None
    for variant in sorted({f["variant"] for f in frames}):
        mine = sorted((f for f in frames if f["variant"] == variant), key=lambda f: f["k"])
        for i in range(0, len(mine), cols):
            tiles = [tile(pilot, f, image_path(bank, pilot, f, rows), width) for f in mine[i:i + cols]]
            height = height or tiles[0].shape[0]
            tiles = [cv2.resize(t, (width, height)) for t in tiles] + [np.zeros((height, width, 3), np.uint8)] * (cols - len(tiles))
            lines.append(np.hstack(tiles))
        lines.append(np.full((GAP_PX, cols * width, 3), 90, np.uint8))
    return np.vstack(lines[:-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--width", type=int, default=320)
    a = ap.parse_args(argv)
    manifest = os.path.join(a.bank, a.pilot, "manifest.json")
    data = json.load(open(manifest))
    frames = [f for f in data["frames"] if not f.get("history_only")]
    rows = bank_rows(a.bank)
    groups = sorted({(f["level"], f["seed"]) for f in frames})
    for level, seed in groups:
        mine = [f for f in frames if (f["level"], f["seed"]) == (level, seed)]
        out = os.path.join(a.bank, a.pilot, "contact_%s_s%s.jpg" % (level, seed))
        cv2.imwrite(out, sheet(a.bank, a.pilot, level, seed, mine, a.cols, a.width, rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out, len(mine))
    return 0 if groups else 1


if __name__ == "__main__":
    sys.exit(main())
