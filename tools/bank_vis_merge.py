"""Visibility sidecar: the visibility fields of a re-rendered bank joined onto an existing bank, whose images stay as they are.

    python tools/bank_vis_merge.py --old DIR --new DIR --pilot b3

DIR holds ``bank.jsonl`` and ``<pilot>/manifest.json``. Rows are matched on (level, variant, seed, k). For each key actor the new ``px_h, visible_px, visible_frac,
occl_frac, visible`` (and the officer's ``arm_px``, ``wrist_dz_m``, a group's ``gap_m``) replace the old ones (in the manifest frame and the flat bank-row fields); a row without a match, or whose new visibility is unknown (None), keeps its old values and gets
``visibility_source = "old"``, a matched row ``"new"``. A matched row whose label differs between the two renders gets ``excluded_render = 1``, and so does its partner (same level, seed and frame index in every other variant). The
visibility-derived flags (cue_lowcontrast; a belowheight flag is left as it is) are recomputed from the merged rows by ``tools/bank_flags.py``; a summary of the changes is written
to ``<old>/<pilot>/vis_merge.json`` and the manifest's ``flags_applied``.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank_flags
from pilots import dump_bank

FIELDS = ("px_h", "visible_px", "visible_frac", "occl_frac", "visible", "arm_px", "wrist_dz_m", "gap_m")
FLAGS = ("cue_lowcontrast",)


def frame_key(f):
    return f["level"], f["variant"], f["seed"], f["k"]


def merge(old_frames, new_frames):
    """Edits ``old_frames`` in place; returns {matched, unmatched, excluded_render, visible_changed} counts."""
    new = {frame_key(f): f for f in new_frames}
    stats = dict(matched=0, unmatched=0, excluded_render=0, visible_changed=0)
    bad = set()
    for f in old_frames:
        n = new.get(frame_key(f))
        if n is None:
            f["visibility_source"] = "old"
            stats["unmatched"] += 1
            continue
        stats["matched"] += 1
        f["visibility_source"] = "new"
        if n["label"] != f["label"]:
            bad.add((f["level"], f["seed"], f["k"]))
        for name, key in f["keys"].items():
            fresh = n["keys"].get(name)
            if fresh is None:
                continue
            if fresh.get("visible") is None and key.get("visible") is not None:
                f["visibility_source"] = "old"           # the new render could not tell: the old values stay
                continue
            if key.get("visible") != fresh.get("visible"):
                stats["visible_changed"] += 1
            key.update({field: fresh[field] for field in FIELDS if field in fresh})
    for f in old_frames:
        if (f["level"], f["seed"], f["k"]) in bad:
            f["excluded_render"] = 1
            stats["excluded_render"] += 1
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--pilot", required=True)
    a = ap.parse_args(argv)
    mpath = os.path.join(a.old, a.pilot, "manifest.json")
    old = json.load(open(mpath))
    new = json.load(open(os.path.join(a.new, a.pilot, "manifest.json")))
    stats = merge(old["frames"], new["frames"])
    flat = {"{}_{}_{}_s{}_{:+d}".format(a.pilot, f["level"], f["variant"], f["seed"], f["k"]): f for f in old["frames"]}
    rows = [json.loads(l) for l in open(os.path.join(a.old, "bank.jsonl")) if l.strip()]
    before = {r["id"]: tuple(bool(r.get(k)) for k in FLAGS) for r in rows if r["pilot"] == a.pilot}
    for r in rows:
        f = flat.get(r["id"]) if r["pilot"] == a.pilot else None
        if f is None:
            continue
        r.update(dump_bank.flat_fields(f["keys"]))
        r["visibility_source"] = f["visibility_source"]
        if f.get("excluded_render"):
            r["excluded_render"] = 1
        for k in FLAGS:
            r.pop(k, None)
    root = a.old
    bank_flags.flag(rows, root, lowcontrast=True, exclude=[])
    after = {r["id"]: tuple(bool(r.get(k)) for k in FLAGS) for r in rows if r["pilot"] == a.pilot}
    stats["flag_changes"] = sum(1 for i in before if before[i] != after[i])
    with open(os.path.join(a.old, "bank.jsonl.tmp"), "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(os.path.join(a.old, "bank.jsonl.tmp"), os.path.join(a.old, "bank.jsonl"))
    for i, f in flat.items():
        row = next((r for r in rows if r["id"] == i), None)
        for k in FLAGS:
            f.pop(k, None)
            if row and row.get(k):
                f[k] = 1
    old["flags_applied"] = dict(old.get("flags_applied") or {}, vis_merge=stats)
    json.dump(old, open(mpath + ".tmp", "w"), indent=1)
    os.replace(mpath + ".tmp", mpath)
    json.dump(stats, open(os.path.join(a.old, a.pilot, "vis_merge.json"), "w"), indent=1)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
