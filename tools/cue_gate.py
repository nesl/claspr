"""Cue gate: an automatic pre-check on the frame bank before a person looks at the contact sheets.

    python tools/cue_gate.py --bank /mnt/ssd/claspr/pilots/bank/bank.jsonl [--root DIR] [--min-height b2=30 --min-contrast 0.08] [--out table.md]

Reads the bank rows (JSON lines; or a pilots/dump_bank.py ``manifest.json``) and, for every HAZARD frame, takes the hazard cue's GT pixel box,
measures its pixel height and its contrast against the background (the mean luminance difference between the box and a ring around it, 0-1, and
the mean colour distance, 0-1; the larger counts) and flags the frame when the height is under the pilot's minimum, the contrast is under
``--min-contrast``, or there is no box (the cue is out of view). Prints a per-pilot table and exits 1 if any hazard frame fails (2 on a bad input).
CPU only: numpy and OpenCV (or Pillow), no CARLA.

The bank.jsonl row (one per frame): ``id, pilot, variant, seed, t, image`` (relative to ``--root``, default the bank file's folder), ``label, gt_box`` (may be null),
``dist_m, det_box, group`` (hazard | control), and ``instruction`` for C1. Hazard frames are the rows with ``group == "hazard"``; when a row also has ``onset_t``
(sim s of its run's onset) or ``t_from_onset_s``, frames before the onset are not checked (the cue has not started: it is far and small by design). The older
dump_bank manifest rows (``file``, ``keys: {actor: {box, distance_m}}``, hazard variant by name) are read as a fallback. The cue of a fallback row is the pilot's first key
actor present (CUE_KEYS). Single-actor pilots (A2, B1 walker; B2 officer arm; B3) are gated on that actor's own segmentation fields (``<actor>_px_h``, ``<actor>_visible_frac``; the B3 child's are
``child_px_h``, ``visible_frac``): px_h at the pilot's minimum and visible_frac >= 0.3. B3 is gated per state, told by the label: BRAKE (the child is in the scene) is gated on the child
alone at px_h >= 30, any other label (the prop alone) on the prop at the pilot's minimum; a child frame never passes on the prop. A B3 row without the fields (an older bank) falls
back to STOPGAP-VIS: the row's box present and its height >= 30 for a child frame (the table counts these frames as stopgap). The default minimums are for the actor's whole box (an officer
arm alone is smaller: pass ``--min-height`` for a part box); they are floors, not targets.
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np

HAZARD = {"a1": ("ambulance", "walker", "conflict"), "a2": ("step_out",), "b1": ("step_out",), "b2": ("stop",), "b3": ("prop_child",),
          "c1": ("white", "grey_left"), "c2": ("taper",)}
CUE_KEYS = {"a1": ("ambulance", "walker"), "a2": ("walker",), "b1": ("walker",), "b2": ("officer",), "b3": ("child", "prop"), "c1": None, "c2": ("cones",)}
MIN_HEIGHT_PX = {"a1": 12.0, "a2": 25.0, "b1": 30.0, "b2": 30.0, "b3": 12.0, "c1": 40.0, "c2": 12.0}
MIN_CONTRAST = 0.08
CONTRAST_EXEMPT = {"a1"}          # A1 is not failed on contrast (the ambulance and the walker are small in the pole view): its low-contrast frames stay in ``reasons`` so tools/bank_flags.py sets the covariate ``cue_lowcontrast``, but they do not fail the gate; the height gate holds
# Multi-object cues (the rows carry ``objects``, one entry per object: a cone group gives one per cone): the cue is the objects of ``keys`` pooled; it passes when at least
# ``min_pass`` of them pass the contrast against a local ring (twice the object's own box) AND the nearest object is at least the pilot's minimum height.
MULTI = {"c2": {"keys": ("cones",), "min_pass": 3}}
# Single-actor cues: the label depends on one actor, so the gate is that actor's own px_h and visible_frac (instance segmentation, in the bank row) and nothing pooled.
# B3 has two states, told by the label: BRAKE = the child is in the scene and the label depends on it (gated on the child alone, ``CHILD_MIN_PX``); any other label
# (GO, SLOW: the child has not started, or has left) depends on the prop (gated on the prop at the pilot's minimum height). A child frame never passes on the prop.
SINGLE = {"a2": "walker", "b1": "walker", "b2": "officer"}
CHILD_MIN_PX = 30.0
MIN_VISIBLE_FRAC = 0.3
RING_PX = 12                      # the background ring around the box: this many pixels wide


def load_rows(path):
    """The bank rows: JSON lines, or the ``frames`` of a dump_bank manifest (with the folder as the default root)."""
    text = open(path).read()
    if path.endswith(".json"):
        data = json.loads(text)
        rows = data["frames"]
        for r in rows:
            r.setdefault("pilot", data.get("pilot"))
        return rows
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def is_hazard(row):
    if "group" in row:
        if row["group"] != "hazard":
            return False
    elif row.get("variant") not in HAZARD.get(row.get("pilot"), ()):
        return False
    if row.get("onset_t") is not None and row.get("t") is not None:
        return row["t"] >= row["onset_t"]
    t = row.get("t_from_onset_s")
    return t is None or t >= 0


def cue_of(row):
    """``(name, box or None, distance_m or None)`` of the row's hazard cue."""
    if "gt_box" in row or "dist_m" in row:
        return row.get("key") or row.get("pilot"), row.get("gt_box"), row.get("dist_m")
    keys = row.get("keys")
    if keys:
        wanted = CUE_KEYS.get(row["pilot"]) or tuple(keys)
        name = next((k for k in wanted if k in keys), next(iter(keys)))
        return name, keys[name].get("box"), keys[name].get("distance_m")
    return row.get("key", "cue"), row.get("gt_box") or row.get("box"), row.get("distance_m")


def read_image(path):
    try:
        import cv2
        img = cv2.imread(path)
        return None if img is None else img[:, :, ::-1]            # RGB
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))


def contrast(img, box, ring=RING_PX):
    """``(luminance contrast, colour distance)`` of the box against a ring of ``ring`` px around it, both 0-1 (None, None for an empty box)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None, None
    inner = img[y1:y2, x1:x2].reshape(-1, 3).astype(float)
    ox1, oy1, ox2, oy2 = max(0, x1 - ring), max(0, y1 - ring), min(w, x2 + ring), min(h, y2 + ring)
    mask = np.ones((oy2 - oy1, ox2 - ox1), bool)
    mask[y1 - oy1:y2 - oy1, x1 - ox1:x2 - ox1] = False
    outer = img[oy1:oy2, ox1:ox2][mask].astype(float)
    if len(outer) == 0:
        return None, None
    lum = np.array([0.2126, 0.7152, 0.0722])
    lum_c = abs((inner @ lum).mean() - (outer @ lum).mean()) / 255.0
    colour = float(np.linalg.norm(inner.mean(axis=0) - outer.mean(axis=0)) / (255.0 * 3 ** 0.5))
    return lum_c, colour


def local_contrast(img, box):
    """``max(luminance contrast, colour distance)`` of a box against the ring between it and the box scaled 2x about its centre; None if empty."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 1 or h < 1:
        return None
    ring = max(2, int(round(max(w, h) / 2.0)))
    lum_c, colour = contrast(img, box, ring)
    return None if lum_c is None else max(lum_c, colour)


def check_objects(row, objects, img, min_height, min_contrast, out):
    """The per-object verdict of a multi-object cue, written into ``out`` (reasons, n_objects, n_pass, nearest_px)."""
    rule = MULTI[row["pilot"]]
    seen = [o for o in objects if o["key"] in rule["keys"] and o.get("box")]
    out["n_objects"] = len(seen)
    if not seen:
        out["reasons"].append("no object in view")
        return
    nearest = min(seen, key=lambda o: o["distance_m"] if o.get("distance_m") is not None else float("inf"))
    out["nearest_px"] = float(nearest["box"][3] - nearest["box"][1])
    out["height_px"] = max(float(o["box"][3] - o["box"][1]) for o in seen)
    passed = [c for c in (local_contrast(img, o["box"]) for o in seen) if c is not None and c >= min_contrast]
    out["n_pass"] = len(passed)
    out["contrast"] = max(passed) if passed else None
    if out["nearest_px"] < min_height:
        out["reasons"].append("height %.1f px < %.1f (nearest object)" % (out["nearest_px"], min_height))
    if len(passed) < rule["min_pass"]:
        out["reasons"].append("contrast: %d of %d objects pass %.3f, need %d" % (len(passed), len(seen), min_contrast, rule["min_pass"]))


def actor_of(row):
    """The one actor the row's label depends on (None for the pooled pilots): B3 by state, the others fixed."""
    if row["pilot"] == "b3":
        return "child" if row.get("label") == "BRAKE" else "prop"
    return SINGLE.get(row["pilot"])


def visibility(row, actor):
    """``(px_h, visible_frac)`` of ``actor`` from the row's segmentation fields (the B3 child's: ``child_px_h``, ``visible_frac``), or None for an older bank without them."""
    px_h, frac = ("child_px_h", "visible_frac") if actor == "child" else ("%s_px_h" % actor, "%s_visible_frac" % actor)
    return (row[px_h], row[frac]) if row.get(px_h) is not None and row.get(frac) is not None else None


def check_actor(row, actor, min_height, out):
    """The segmentation verdict of the gating actor into ``out`` (True), or False when the row has no fields (older bank: B3 is then gated by the stopgap rule)."""
    vis = visibility(row, actor)
    if vis is None:
        return False
    out["height_px"], out["visible_frac"] = vis
    floor = CHILD_MIN_PX if actor == "child" else min_height
    if vis[0] < floor:
        out["reasons"].append("%s height %.1f px < %.1f" % (actor, vis[0], floor))
    if vis[1] < MIN_VISIBLE_FRAC:
        out["reasons"].append("%s visible %.2f < %.1f" % (actor, vis[1], MIN_VISIBLE_FRAC))
    return True


def check(row, root, min_height, min_contrast):
    """The gate's result for one hazard row: ``{height_px, contrast, distance_m, reasons}`` (``reasons`` empty = pass)."""
    name, box, dist = cue_of(row)
    out = {"file": row.get("image") or row.get("file"), "id": row.get("id"), "pilot": row["pilot"], "variant": row.get("variant"), "cue": name, "distance_m": dist, "height_px": None,
           "contrast": None, "reasons": []}
    if row["pilot"] in MULTI and row.get("objects") is not None:
        img = read_image(os.path.join(root, out["file"])) if out["file"] else None
        if img is None:
            out["reasons"].append("image unreadable")
        else:
            check_objects(row, row["objects"], img, min_height, min_contrast, out)
        return out
    actor = actor_of(row)
    seg = actor is not None and check_actor(row, actor, min_height, out)
    if seg and actor == "prop":
        return out                                           # the row's box is the child's: the prop is judged by its own fields only
    if row["pilot"] == "b3" and not seg:
        out["stopgap"] = "STOPGAP-VIS"                       # no segmentation fields: the child frame needs its box at px_h >= CHILD_MIN_PX
        min_height = CHILD_MIN_PX if actor == "child" else min_height
    if not box:
        out["reasons"].append("no box (out of view)")
        return out
    if not seg:
        out["height_px"] = float(box[3] - box[1])
        if out["height_px"] < min_height:
            out["reasons"].append("height %.1f px < %.1f" % (out["height_px"], min_height))
        if out.get("stopgap") and actor == "child":
            return out
    img = read_image(os.path.join(root, out["file"])) if out["file"] else None
    if img is None:
        out["reasons"].append("image unreadable")
        return out
    lum_c, colour = contrast(img, box)
    out["contrast"] = None if lum_c is None else max(lum_c, colour)
    if out["contrast"] is None:
        out["reasons"].append("empty box")
    elif out["contrast"] < min_contrast:
        out["reasons"].append("contrast %.3f < %.3f" % (out["contrast"], min_contrast))
    return out


def gate_reasons(result):
    """The reasons that fail the gate: all of ``reasons``, except a contrast reason of a pilot in CONTRAST_EXEMPT."""
    return [x for x in result["reasons"] if not (result["pilot"] in CONTRAST_EXEMPT and x.startswith("contrast"))]


def run(rows, root, min_heights=None, min_contrast=MIN_CONTRAST):
    heights = dict(MIN_HEIGHT_PX, **(min_heights or {}))
    return [check(r, root, heights[r["pilot"]], min_contrast) for r in rows if is_hazard(r)]


def table(results):
    lines = ["| pilot | hazard frames | fail | stopgap | min height px | median height px | min contrast | worst frame |", "|---|---|---|---|---|---|---|---|"]
    for pilot in sorted({r["pilot"] for r in results}):
        rs = [r for r in results if r["pilot"] == pilot]
        hs = [r["height_px"] for r in rs if r["height_px"] is not None]
        cs = [r["contrast"] for r in rs if r["contrast"] is not None]
        bad = [r for r in rs if gate_reasons(r)]
        worst = min(bad, key=lambda r: r["height_px"] if r["height_px"] is not None else -1) if bad else None
        lines.append("| %s | %d | %d | %d | %s | %s | %s | %s |" % (
            pilot, len(rs), len(bad), sum(1 for r in rs if r.get("stopgap")), "%.1f" % min(hs) if hs else "-", "%.1f" % statistics.median(hs) if hs else "-", "%.3f" % min(cs) if cs else "-",
            "%s: %s" % (worst["file"], "; ".join(gate_reasons(worst))) if worst else ""))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True, help="bank.jsonl (or a dump_bank manifest.json)")
    ap.add_argument("--root", help="folder the rows' files are relative to (default: the bank file's folder)")
    ap.add_argument("--min-height", action="append", default=[], metavar="PILOT=PX")
    ap.add_argument("--min-contrast", type=float, default=MIN_CONTRAST)
    ap.add_argument("--out", help="also write the table (markdown) and the failing frames (<out>.fail.json) here")
    a = ap.parse_args(argv)
    try:
        rows = load_rows(a.bank)
        results = run(rows, a.root or os.path.dirname(os.path.abspath(a.bank)), {k: float(v) for k, v in (m.split("=") for m in a.min_height)}, a.min_contrast)
    except (OSError, ValueError, KeyError) as exc:
        print("cue_gate: bad input: %r" % (exc,), file=sys.stderr)
        return 2
    md = table(results)
    print(md, end="")
    failing = [r for r in results if gate_reasons(r)]
    if a.out:
        open(a.out, "w").write(md)
        json.dump(failing, open(a.out + ".fail.json", "w"), indent=1)
    if not results:
        print("cue_gate: no hazard frames in the bank", file=sys.stderr)
        return 2
    for r in failing[:20]:
        print("FAIL %s %s %s: %s" % (r["pilot"], r["variant"], r["file"], "; ".join(gate_reasons(r))))
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
