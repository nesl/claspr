"""Flag frames of a dumped bank after review, without re-rendering.

    python tools/bank_flags.py --bank DIR/bank.jsonl --lowcontrast [--exclude LEVEL:SEED:K ...]

``--lowcontrast``: ``cue_lowcontrast = 1`` on every hazard row the cue gate fails on contrast (they stay in the set; report results with and without them).
``--belowheight``: ``cue_belowheight = 1`` on every hazard row the cue gate fails on height (the nearest cue object under the pilot's minimum pixel height), same rules.
Every run also sets ``paired`` (1 when the frame index exists in every variant of that pilot, level and seed; score only paired rows for a variant comparison).
``--exclude L0:2:-2``: ``excluded_confound = 1`` on that level, seed and frame index in BOTH variants. The flags go into ``bank.jsonl`` and into
the pilot manifests next to it (``<pilot>/manifest.json``), and each manifest gets a ``flags_applied`` note.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cue_gate


def row_key(row):
    """``(pilot, level, variant, seed, k)`` of a bank row, from its id ``<pilot>_<level>_<variant>_s<seed>_<k>``."""
    pilot, rest = row["id"].split("_", 1)
    level, rest = rest.split("_", 1)
    head, k = rest.rsplit("_", 1)
    variant, seed = head.rsplit("_s", 1)
    return pilot, level, variant, int(seed), int(k)


def mark_paired(rows):
    """``paired = 1`` on a row whose frame index ``k`` exists in every variant of the same pilot, level and seed, else 0; returns the number of unpaired rows."""
    by = {}
    for r in rows:
        pilot, level, variant, seed, k = row_key(r)
        by.setdefault((pilot, level, seed, k), set()).add(variant)
    variants = {}
    for (pilot, level, seed, _), v in by.items():
        variants.setdefault((pilot, level, seed), set()).update(v)
    n = 0
    for r in rows:
        pilot, level, _, seed, k = row_key(r)
        r["paired"] = int(by[(pilot, level, seed, k)] == variants[(pilot, level, seed)])
        n += 1 - r["paired"]
    return n


def flag(rows, root, lowcontrast, exclude, belowheight=False):
    """Set the flags in ``rows`` (dicts, edited in place); returns (n low-contrast, n excluded)."""
    low = {r["id"] for r in cue_gate.run(rows, root) if any(x.startswith("contrast") for x in r["reasons"])} if lowcontrast else set()
    short = {r["id"] for r in cue_gate.run(rows, root) if any(x.startswith("height") for x in r["reasons"])} if belowheight else set()
    wanted = {(lv, int(s), int(k)) for lv, s, k in (e.split(":") for e in exclude)}
    n_low = n_ex = 0
    mark_paired(rows)
    for r in rows:
        if r["id"] in low:
            r["cue_lowcontrast"] = 1
            n_low += 1
        if r["id"] in short:
            r["cue_belowheight"] = 1
        _, level, _, seed, k = row_key(r)
        if (level, seed, k) in wanted:
            r["excluded_confound"] = 1
            n_ex += 1
    return n_low, n_ex


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--lowcontrast", action="store_true")
    ap.add_argument("--belowheight", action="store_true")
    ap.add_argument("--exclude", action="append", default=[], metavar="LEVEL:SEED:K")
    a = ap.parse_args(argv)
    root = os.path.dirname(a.bank)
    rows = [json.loads(l) for l in open(a.bank) if l.strip()]
    n_low, n_ex = flag(rows, root, a.lowcontrast, a.exclude, a.belowheight)
    with open(a.bank + ".tmp", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(a.bank + ".tmp", a.bank)
    flags = {r["id"]: {k: 1 for k in ("cue_lowcontrast", "cue_belowheight", "excluded_confound", "excluded_render") if r.get(k)} for r in rows}
    paired = {r["id"]: r["paired"] for r in rows}
    for pilot in {r["pilot"] for r in rows}:
        path = os.path.join(root, pilot, "manifest.json")
        data = json.load(open(path))
        for fr in data["frames"]:
            fid = "{}_{}_{}_s{}_{:+d}".format(pilot, fr["level"], fr["variant"], fr["seed"], fr["k"])
            fr.update(flags.get(fid, {}))
            fr["paired"] = paired[fid]
        data["flags_applied"] = {"cue_lowcontrast": sum(1 for r in rows if r.get("cue_lowcontrast")), "cue_belowheight": sum(1 for r in rows if r.get("cue_belowheight")), "excluded_confound": sum(1 for r in rows if r.get("excluded_confound")), "exclude": a.exclude}
        json.dump(data, open(path + ".tmp", "w"), indent=1)
        os.replace(path + ".tmp", path)
    print("cue_lowcontrast: {} rows, excluded_confound: {} rows".format(n_low, n_ex))
    return 0


if __name__ == "__main__":
    sys.exit(main())
