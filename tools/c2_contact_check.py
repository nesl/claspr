"""C2 cone-contact check: no frame may show the ego at or past a cone or barrier.

    python tools/c2_contact_check.py --bank DIR [--md OUT.md] [--apply]

``gap_m`` of a frame's cone and barrier groups is the distance from the ego's oriented footprint to the nearest centre (negative inside it). A frame whose smallest gap is
under ``CONTACT_M``, and every later frame of the same run, is contact. Prints the counts per level and seed; with ``--apply`` those frames get ``excluded_geometry = 1`` in the
manifest and the bank rows (the images stay as they are).
"""
import argparse
import collections
import json
import os

CONTACT_M = 0.3


def contact_frames(frames):
    """Ids ``(level, variant, seed, k)`` of the contact frames, and the number of frames without a gap value."""
    runs = collections.defaultdict(list)
    for f in frames:
        runs[(f["level"], f["variant"], f["seed"])].append(f)
    out, missing = set(), 0
    for (level, variant, seed), fs in runs.items():
        hit = None
        for f in sorted(fs, key=lambda f: f["k"]):
            gaps = [v["gap_m"] for v in f["keys"].values() if v.get("gap_m") is not None]
            missing += not gaps
            if hit is None and gaps and min(gaps) < CONTACT_M:
                hit = f["k"]
            if hit is not None:
                out.add((level, variant, seed, f["k"]))
    return out, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--md")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    path = os.path.join(a.bank, "c2", "manifest.json")
    data = json.load(open(path))
    hit, missing = contact_frames(data["frames"])
    count = collections.Counter((k[0], k[2]) for k in hit)
    lines = ["| level | seed | contact frames |", "|---|---|---|"] + ["| {} | {} | {} |".format(l, s, n) for (l, s), n in sorted(count.items())]
    lines.append("\n{} contact frames of {}; {} frames without a gap value.".format(len(hit), len(data["frames"]), missing))
    print("\n".join(lines))
    if a.md:
        open(a.md, "w").write("\n".join(lines) + "\n")
    if a.apply:
        for f in data["frames"]:
            if (f["level"], f["variant"], f["seed"], f["k"]) in hit:
                f["excluded_geometry"] = 1
        data.setdefault("flags_applied", {})["excluded_geometry"] = len(hit)
        json.dump(data, open(path, "w"), indent=1)
        bank = os.path.join(a.bank, "bank.jsonl")
        rows = [json.loads(l) for l in open(bank) if l.strip()]
        for r in rows:
            parts = r["id"].split("_")
            if r["pilot"] == "c2" and (parts[1], r["variant"], r["seed"], int(parts[-1])) in hit:
                r["excluded_geometry"] = 1
        open(bank, "w").write("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
