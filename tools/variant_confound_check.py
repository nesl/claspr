"""Variant confound check: do the paired variants of a pilot differ ONLY in the declared cue?

    python tools/variant_confound_check.py --bank-root /mnt/ssd/claspr/pilots/bank [--pilots b2,b1] [--out table.md]
    python tools/variant_confound_check.py --manifest <bank>/b2/manifest.json

QA found B2's STOP officer facing away from the ego while the wave / idle officers faced it: the variants differed in more than the cue, so a model
could win on the facing. This tool reads each pilot's dump_bank ``manifest.json`` (runs and per-frame key-actor logs) and, for every (level, seed), compares
every hazard variant with every control variant (C1: its two instruction variants with each other) on everything except the cue:

  run level   weather and lighting (every field), the blueprint and bounding-box size of each key actor present in both, ego speed, the camera,
              the scene options and the ego policy;
  frame level (frames matched on level, seed and k, the frame index around the onset) the key actor's distance, its position in the ego frame
              (ahead, right), its yaw relative to the ego's heading, its pixel height and width, and the ego speed; whether it is in view.

Before the onset (k < 0) nothing of the cue has started, so ALL of those must match. From the onset on, the features the cue itself moves are exempt
(CUE_EXEMPT: a waving arm changes the officer's box, a stepping-out pedestrian changes its pose and yaw). A key actor that exists in one variant only (the
child, the ambulance) is not compared. A value that was not recorded is reported once per feature as ``not recorded`` and does not fail the check
(old banks have no weather or pose fields).

Exit 0 when nothing is flagged, 1 when a difference exceeds its tolerance, 2 on a bad input. CPU only, stdlib only.
"""
import argparse
import json
import os
import sys

HAZARD = {"a1": ("ambulance", "walker", "conflict"), "a2": ("step_out",), "b1": ("step_out",), "b2": ("stop",), "b3": ("prop_child",),
          "c1": ("white", "grey_left"), "c2": ("taper",)}
TOLERANCE = {"distance_m": 1.0, "ahead_m": 1.0, "right_m": 0.5, "yaw_rel_deg": 10.0, "box_h": 0.15, "box_w": 0.15, "ego_speed": 0.5}   # box_*: relative
BOX_ABS_PX = 4.0                                   # a pixel size difference below this is never flagged
EXTENT_TOL_M = 0.02
WEATHER_TOL = 1e-6
FRAME_FEATURES = ("distance_m", "ahead_m", "right_m", "yaw_rel_deg", "box_h", "box_w", "ego_speed")
MOVES = {"yaw_rel_deg", "ahead_m", "right_m", "distance_m", "box_h", "box_w"}
# features the cue itself moves, exempt from the onset on (nothing is exempt before it)
CUE_EXEMPT = {"b2": {"box_h", "box_w"},                     # the arm pose changes the officer's box; the facing (yaw) and the position must still match
              "b1": MOVES, "b3": MOVES, "a2": MOVES,       # the pedestrian / prop moves from the onset
              "a1": MOVES, "c1": set(), "c2": set()}
STATIC_CAMERA = {"a1"}                             # a fixed pole camera: its world pose must be identical in paired variants at the same k
CAMERA_TOL = (0.05, 0.5)                           # metres, degrees
RUN_PARAMS = ("ego_kmh", "onset_ttc_s")            # run params that must match (correct_van and instruction differ by design in C1)


def load_manifests(root=None, manifest=None, pilots=None):
    """``{pilot: manifest dict}`` from ``<root>/<pilot>/manifest.json`` or one manifest file."""
    found = {}
    if manifest:
        data = json.load(open(manifest))
        found[data.get("pilot") or os.path.basename(os.path.dirname(manifest))] = data
    if root:
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name, "manifest.json")
            if os.path.exists(path) and (not pilots or name in pilots):
                found[name] = json.load(open(path))
    return found


def _box_size(frame):
    keys = frame.get("keys") or {}
    sizes = {}
    for name, k in keys.items():
        box = k.get("box")
        sizes[name] = (box[3] - box[1], box[2] - box[0]) if box else None
    return sizes


def frame_features(frame, name):
    """The comparable numbers of one key actor in one frame (None for what was not recorded; ``in_view`` False when it has no box)."""
    k = (frame.get("keys") or {}).get(name)
    if k is None:
        return None
    size = _box_size(frame).get(name)
    return {"distance_m": k.get("distance_m"), "ahead_m": k.get("ahead_m"), "right_m": k.get("right_m"), "yaw_rel_deg": k.get("yaw_rel_deg"),
            "box_h": size[0] if size else None, "box_w": size[1] if size else None, "ego_speed": frame.get("ego_speed"), "in_view": size is not None}


def differs(feature, a, b):
    """``(flagged, tolerance)`` for two values of a feature."""
    tol = TOLERANCE[feature]
    if feature == "yaw_rel_deg":
        return abs((a - b + 180.0) % 360.0 - 180.0) > tol, tol
    if feature in ("box_h", "box_w"):
        return abs(a - b) > max(BOX_ABS_PX, tol * max(abs(a), abs(b))), tol
    return abs(a - b) > tol, tol


def compare_runs(pilot, run_a, run_b):
    """Run-level findings between two run entries: ``[(feature, value a, value b, tolerance or None)]`` and the features that were not recorded."""
    flags, missing = [], set()
    wa, wb = run_a.get("weather"), run_b.get("weather")
    if wa is None or wb is None:
        missing.add("weather")
    else:
        for f in sorted(set(wa) | set(wb)):
            va, vb = wa.get(f), wb.get(f)
            if va is None or vb is None:
                continue
            if abs(va - vb) > WEATHER_TOL:
                flags.append(("weather." + f, va, vb, WEATHER_TOL))
    ta, tb = run_a.get("actor_types"), run_b.get("actor_types")
    if ta is None or tb is None:
        missing.add("actor_types")
    else:
        for name in sorted(set(ta) & set(tb)):
            if ta[name]["type_id"] != tb[name]["type_id"]:
                flags.append(("blueprint of " + name, ta[name]["type_id"], tb[name]["type_id"], None))
            ea, eb = ta[name].get("extent"), tb[name].get("extent")
            if ea and eb and max(abs(x - y) for x, y in zip(ea, eb)) > EXTENT_TOL_M:
                flags.append(("size of " + name, ea, eb, EXTENT_TOL_M))
    for key in RUN_PARAMS:
        pa, pb = (run_a.get("params") or {}).get(key), (run_b.get("params") or {}).get(key)
        if pa is not None and pb is not None and pa != pb:
            flags.append(("param " + key, pa, pb, None))
    for key in ("camera", "ego_policy", "options"):
        if run_a.get(key) != run_b.get(key) and run_a.get(key) is not None and run_b.get(key) is not None:
            flags.append((key, run_a.get(key), run_b.get(key), None))
    return flags, missing


def compare_frames(pilot, frames_a, frames_b):
    """Frame-level findings between two variants' frames of one (level, seed): ``(flags, missing features, number of frames compared)``."""
    flags, missing, n = [], set(), 0
    exempt = CUE_EXEMPT.get(pilot, set())
    by_k = {f["k"]: f for f in frames_b}
    for fa in frames_a:
        fb = by_k.get(fa["k"])
        if fb is None:
            continue
        present = lambda f: {n for n, k in (f.get("keys") or {}).items() if k.get("n", 1)}          # a group with no member (no cones in the control) is absent
        names = sorted(present(fa) & present(fb))
        ca, cb = ((f.get("pose") or {}).get("camera") for f in (fa, fb))
        if pilot in STATIC_CAMERA and ca and cb:
            n += 1
            for i in range(6):
                d = abs(ca[i] - cb[i]) if i < 3 else abs((ca[i] - cb[i] + 180.0) % 360.0 - 180.0)
                if d > CAMERA_TOL[i >= 3]:
                    flags.append((fa["k"], "camera", "pose[%d]" % i, ca[i], cb[i], CAMERA_TOL[i >= 3]))
        for name in names:
            a, b = frame_features(fa, name), frame_features(fb, name)
            n += 1
            before = fa["k"] < 0
            if a["in_view"] != b["in_view"] and (before or not exempt):
                flags.append((fa["k"], name, "in_view", a["in_view"], b["in_view"], None))
            for feature in FRAME_FEATURES:
                if not before and feature in exempt:
                    continue
                va, vb = a[feature], b[feature]
                if va is None or vb is None:
                    if feature not in ("box_h", "box_w") or (a["in_view"] and b["in_view"]):
                        missing.add(feature)
                    continue
                bad, tol = differs(feature, va, vb)
                if bad:
                    flags.append((fa["k"], name, feature, va, vb, tol))
    return flags, missing, n


def pairs(pilot, data):
    """``[(level, seed, variant a, variant b)]`` to compare: every hazard variant with every other variant (C1: its two variants with each other)."""
    runs = {}
    for r in data.get("runs") or []:
        if r.get("status", "ok") == "ok":
            runs.setdefault((r.get("level"), r["seed"]), {})[r["variant"]] = r
    out = []
    for (level, seed), by_variant in sorted(runs.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        hazards = [v for v in by_variant if v in HAZARD.get(pilot, ())]
        controls = [v for v in by_variant if v not in HAZARD.get(pilot, ())]
        if pilot == "c1":
            out += [(level, seed, "white", "grey_left")] if {"white", "grey_left"} <= set(by_variant) else []
        else:
            out += [(level, seed, h, c) for h in sorted(hazards) for c in sorted(controls)]
    return out


def check(data, pilot):
    """``(findings, notes, compared)`` for one pilot's manifest: findings are dicts, notes the not-recorded features and skips."""
    findings, notes, missing, compared = [], [], set(), 0
    runs = {(r.get("level"), r["seed"], r["variant"]): r for r in data.get("runs") or []}
    todo = pairs(pilot, data)
    if not todo:
        notes.append("%s: no hazard/control pair in the manifest, nothing compared" % pilot)
    for level, seed, va, vb in todo:
        ra, rb = runs[(level, seed, va)], runs[(level, seed, vb)]
        flags, miss = compare_runs(pilot, ra, rb)
        missing |= miss
        for feature, x, y, tol in flags:
            findings.append({"pilot": pilot, "level": level, "seed": seed, "a": va, "b": vb, "k": None, "actor": "", "feature": feature, "value_a": x, "value_b": y, "tol": tol})
        frames = [f for f in data.get("frames") or [] if not f.get("excluded_confound")]
        fa = [f for f in frames if (f.get("level"), f["seed"], f["variant"]) == (level, seed, va)]
        fb = [f for f in frames if (f.get("level"), f["seed"], f["variant"]) == (level, seed, vb)]
        flags, miss, n = compare_frames(pilot, fa, fb)
        missing |= miss
        compared += n
        for k, name, feature, x, y, tol in flags:
            findings.append({"pilot": pilot, "level": level, "seed": seed, "a": va, "b": vb, "k": k, "actor": name, "feature": feature, "value_a": x, "value_b": y, "tol": tol})
    for feature in sorted(missing):
        notes.append("%s: %s not recorded (rerun dump_bank to get it); not compared" % (pilot, feature))
    return findings, notes, compared


def _fmt(v):
    return "%.2f" % v if isinstance(v, float) else str(v)


def report(results, out=print):
    """The markdown report of ``{pilot: (findings, notes, compared)}``; returns the number of findings."""
    total = 0
    lines = ["# Variant confound check", ""]
    for pilot, (findings, notes, compared) in sorted(results.items()):
        total += len(findings)
        lines += ["## %s: %d actor-frames compared, %d flagged" % (pilot.upper(), compared, len(findings)), ""]
        if findings:
            lines += ["| level | seed | a vs b | k | actor | feature | a | b | tolerance |", "|---|---|---|---|---|---|---|---|---|"]
            for f in findings[:60]:
                lines.append("| %s | %s | %s vs %s | %s | %s | %s | %s | %s | %s |" % (f["level"], f["seed"], f["a"], f["b"], "" if f["k"] is None else f["k"],
                                                                                 f["actor"], f["feature"], _fmt(f["value_a"]), _fmt(f["value_b"]),
                                                                                 "" if f["tol"] is None else _fmt(f["tol"])))
            if len(findings) > 60:
                lines.append("| ... %d more |" % (len(findings) - 60))
            lines.append("")
        if notes:
            lines += ["- " + n for n in notes] + [""]
    lines.append("**%s**: %d difference(s) beyond tolerance." % ("FAILED" if total else "ok", total))
    text = "\n".join(lines)
    out(text)
    return total, text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank-root", help="the dump_bank output folder (<root>/<pilot>/manifest.json)")
    ap.add_argument("--manifest", help="one pilot's manifest.json")
    ap.add_argument("--pilots", default="", help="comma-separated pilots (default: all found)")
    ap.add_argument("--out", help="also write the markdown report here")
    a = ap.parse_args(argv)
    if not a.bank_root and not a.manifest:
        ap.error("--bank-root or --manifest is required")
    try:
        manifests = load_manifests(a.bank_root, a.manifest, [p for p in a.pilots.split(",") if p])
    except (OSError, ValueError, KeyError) as exc:
        print("bad input: %s" % exc, file=sys.stderr)
        return 2
    if not manifests:
        print("bad input: no manifest.json found", file=sys.stderr)
        return 2
    try:
        results = {pilot: check(data, pilot) for pilot, data in manifests.items()}
    except (KeyError, TypeError) as exc:
        print("bad input: a manifest is not a dump_bank manifest (%r)" % exc, file=sys.stderr)
        return 2
    total, text = report(results)
    if a.out:
        open(a.out, "w").write(text + "\n")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
