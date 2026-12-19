"""B2 arm-pose check from the ground truth: in the cue window every stop and wave frame must have its wrist more than 15 cm higher (``wrist_dz_m``) than the idle frame of the same level, seed and k.

    python tools/b2_pose_check.py --bank DIR [--level L0] [--md OUT.md] [--apply]

Prints a (level, seed) table: pass/fail, the smallest difference, the walker blueprint, the frames without a wrist value (a blueprint without the arm bones gives none). With ``--apply`` a failing
(level, seed) gets ``excluded_render = 1`` on all its frames (manifest and bank rows) and every run gets ``magenta_frac`` / ``magenta_flag`` in the manifest: the share of near-pure-magenta pixels
(R, B > 200, G < 60) in the officer's box, flagged above MAGENTA_MAX unless the blueprint's magenta is real clothing (REAL_MAGENTA: the striped purple and yellow tights of 0035).
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CUE_K = range(2, 9)
MIN_DIFF_M = 0.15
MAGENTA_MAX = 0.02
REAL_MAGENTA = ("walker.pedestrian.0035",)


def check(frames, levels=("L0",)):
    """``{(level, seed): {ok, min_diff_m, missing}}``: the smallest stop/wave minus idle wrist difference over the cue window; a missing value counts as a fail."""
    wrist = {(f["level"], f["variant"], f["seed"], f["k"]): f["keys"].get("officer", {}).get("wrist_dz_m") for f in frames}
    out = {}
    for level, seed in sorted({(f["level"], f["seed"]) for f in frames if f["level"] in levels}):
        diffs, missing = [], 0
        for variant in ("stop", "wave"):
            for k in CUE_K:
                a, i = wrist.get((level, variant, seed, k)), wrist.get((level, "idle", seed, k))
                if a is None or i is None:
                    missing += 1
                else:
                    diffs.append(a - i)
        low = min(diffs) if diffs else None
        out[(level, seed)] = {"ok": bool(diffs) and not missing and low > MIN_DIFF_M, "min_diff_m": low, "missing": missing}
    return out


def magenta_frac(img, box):
    """Share of near-pure-magenta pixels (RGB: R, B > 200, G < 60) in an image crop; 0 for an empty crop."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    crop = img[max(y0, 0):y1, max(x0, 0):x1]
    if crop.size == 0:
        return 0.0
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    return float(((r > 200) & (b > 200) & (g < 60)).mean())


def magenta(frames, runs, pilot_dir):
    """``{(level, seed): (median share over its frames with a box, flag)}``; the flag is off for a blueprint in REAL_MAGENTA."""
    import cv2

    bp = {(r["level"], r["seed"]): r["actor_types"]["officer"]["type_id"] for r in runs}
    shares = {}
    for f in frames:
        box = f["keys"].get("officer", {}).get("box")
        img = cv2.imread(os.path.join(pilot_dir, f["file"])) if box else None
        if img is not None:
            shares.setdefault((f["level"], f["seed"]), []).append(magenta_frac(img[..., ::-1], box))
    return {key: (statistics.median(v), statistics.median(v) > MAGENTA_MAX and bp.get(key) not in REAL_MAGENTA) for key, v in shares.items()}


def table(result, blueprints, magentas=None):
    lines = ["| level | seed | blueprint | check | min diff (m) | frames without wrist | magenta share | magenta_flag |", "|---|---|---|---|---|---|---|---|"]
    for (level, seed), r in result.items():
        m = (magentas or {}).get((level, seed))
        low = "-" if r["min_diff_m"] is None else "%.2f" % r["min_diff_m"]
        lines.append("| %s | %d | %s | %s | %s | %d | %s | %s |" % (level, seed, blueprints.get((level, seed), "?"), "pass" if r["ok"] else "FAIL", low, r["missing"],
                                                              "-" if m is None else "%.4f" % m[0], "-" if m is None else int(m[1])))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--pilot", default="b2")
    ap.add_argument("--level", default="L0")
    ap.add_argument("--md")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    mpath = os.path.join(a.bank, a.pilot, "manifest.json")
    man = json.load(open(mpath))
    levels = tuple(a.level.split(","))
    result = check(man["frames"], levels)
    blueprints = {(r["level"], r["seed"]): r["actor_types"]["officer"]["type_id"] for r in man["runs"]}
    magentas = magenta(man["frames"], man["runs"], os.path.join(a.bank, a.pilot)) if a.apply else None
    text = table(result, blueprints, magentas)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    if a.apply:
        bad = {key for key, r in result.items() if not r["ok"]}
        for f in man["frames"]:
            if (f["level"], f["seed"]) in bad:
                f["excluded_render"] = 1
        for r in man["runs"]:
            m = magentas.get((r["level"], r["seed"]))
            if m is not None:
                r["magenta_frac"], r["magenta_flag"] = m[0], int(m[1])
        man["flags_applied"] = dict(man.get("flags_applied") or {}, pose_check={"levels": list(levels), "failed": sorted("%s_s%d" % key for key in bad)})
        rows = [json.loads(l) for l in open(os.path.join(a.bank, "bank.jsonl")) if l.strip()]
        for row in rows:
            if row["pilot"] == a.pilot and (row["id"].split("_")[1], row["seed"]) in bad:
                row["excluded_render"] = 1
        with open(os.path.join(a.bank, "bank.jsonl.tmp"), "w") as out:
            out.writelines(json.dumps(r) + "\n" for r in rows)
        os.replace(os.path.join(a.bank, "bank.jsonl.tmp"), os.path.join(a.bank, "bank.jsonl"))
        json.dump(man, open(mpath + ".tmp", "w"), indent=1)
        os.replace(mpath + ".tmp", mpath)
    return 0


if __name__ == "__main__":
    sys.exit(main())
