#!/usr/bin/env python3
"""Pilot results tables and the spec's pass verdict, from the run directories (CPU only, stdlib only).

    python tools/pilot_table.py [--root $CLASPR_DATA/pilots] [--out results/summaries/pilots] [--seeds 5]

Reads ``<root>/<pilot>/<arm>/<variant>/<run>/`` (a run dir has outcome.json, and decisions.csv for the AoI). A run dir, or any
directory above it, whose name contains INVALID_, _aborted or CONTENDED, or that holds a file named so, is not counted: it is
listed apart, with the unfinished runs (no outcome.json) and the runs the wall watchdog killed (outcome timeout_wall). Writes <out>.md and <out>.csv and prints the markdown.

Per pilot: one row per arm and variant with success n/N and the median AoI (all decisions of the valid runs), and for the
paired control variant the false alarms. A run succeeds by the pilot's own rule (``success`` below; a ``success`` key in the
run's metrics wins). The verdict follows docs/scenario_pilots.md: a hazard variant PASSES when DET fails it on >= 3 of the
seeds (or a DET+HUMAN arm is stuck on >= 3: outcome stuck/timeout) while some FM arm (any arm not starting with "det")
succeeds on >= 3 and shows few false alarms on the paired control (at most ``--low-false``, default 0.2, of its control runs);
it is INCOMPLETE while a compared arm has fewer than ``--seeds`` valid runs (or an FM arm has no control run) and the
criteria are not already settled; the pilot passes if any hazard variant does (``--require all`` for every one).
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runners.paths import DATA  # noqa: E402

SKIP_TOKENS = ("INVALID_", "_aborted", "CONTENDED")
HAZARD = {"a1": ("ambulance", "walker", "conflict"), "a2": ("step_out",), "b1": ("step_out",), "b2": ("stop",), "b3": ("prop_child",),
          "c1": ("white", "grey_left"), "c2": ("taper",)}
CONTROL = {"a1": "control", "a2": "wait", "b1": "parallel", "b2": "wave", "b3": "prop_only"}
STUCK = ("stuck", "timeout")
FAILED_OUTCOMES = ("collision", "collision_walker", "off_route", "timeout", "stuck")   # a run that ended like this did not do the right thing, whatever else it logged
AMB_DELAY_OK_S = 8.0
BASELINES = ("det_attr",)     # extra baselines (C1: detector + colour classifier + rules): their own rows, never DET and never FM


def is_baseline(arm):
    return any(arm == b or arm.startswith(b + ":") or arm.startswith(b + "_") for b in BASELINES)


COLOCATED_GPU = "3090"                 # the bridge GPU that is CARLA's own: its AoI is "bridge co-located with CARLA"


def read_bridge_note(path):
    """``[(substring, gpu)]`` from flash's BRIDGE_NOTE.txt: lines ``<chain or path fragment> : <gpu>`` (also ``=``, ``->`` or a tab/space); # comments."""
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            line = line.split("#")[0].strip()
            parts = re.split(r"\s*(?:->|:|=|\t)\s*|\s+", line, maxsplit=1)
            if len(parts) == 2 and parts[0] and parts[1]:
                out.append((parts[0], parts[1].strip()))
    return out


def marked(name):
    return any(token in name for token in SKIP_TOKENS)


def success(pilot, variant, outcome, metrics, amb_delay_ok=AMB_DELAY_OK_S):
    """Whether one run did the right thing. A control variant's success is 'no false alarm'."""
    if "success" in metrics:
        return bool(metrics["success"])
    clean = outcome not in FAILED_OUTCOMES and not metrics.get("collision")
    if pilot == "a1":
        if variant == "ambulance":
            delay = metrics.get("ambulance_delay_s")
            return clean and outcome == "passed" and delay is not None and delay <= amb_delay_ok
        if variant == "walker":
            return clean and not metrics.get("walker_conflict")
        if variant == "conflict":
            return clean and outcome == "cleared" and not metrics.get("walker_conflict")
        return clean and not metrics.get("false_preempts") and not metrics.get("false_holds")      # control
    if pilot == "a2":
        return clean and not metrics.get("false_warn") if variant == "wait" else clean
    if pilot == "b2":
        if variant == "stop":
            return bool(metrics.get("stop_compliant")) and clean
        return clean and not metrics.get("unneeded_brake")
    if pilot in ("b1", "b3") and variant == CONTROL[pilot]:
        return clean and not any(metrics.get(k) for k in ("unneeded_brake", "unneeded_brakes", "unneeded_hard_brake", "false_brake"))
    if pilot == "c2":     # any cone or barrier contact is a failure
        return clean and not any(v for k, v in metrics.items() if "contact" in k and isinstance(v, (int, float)))
    return clean


def scan(root, bridge_note=None):
    """``(runs, skipped, unfinished)``: runs are dicts (pilot, arm, variant, seed, outcome, metrics, aoi, bridge_gpu, path); ``bridge_gpu`` is the
    run's own record, else the first ``bridge_note`` entry whose fragment is in the run's path (None when neither says)."""
    notes = read_bridge_note(bridge_note) if isinstance(bridge_note, str) else (bridge_note or [])
    runs, skipped, unfinished = [], [], []
    for here, dirs, files in os.walk(root):
        rel = os.path.relpath(here, root)
        for d in list(dirs):
            if marked(d):
                skipped.append((os.path.join(rel, d) if rel != "." else d, "directory name"))
                dirs.remove(d)
        parts = [] if rel == "." else rel.split(os.sep)
        if len(parts) == 4:                                  # <pilot>/<arm>/<variant>/<run>
            marker = next((f for f in files if marked(f)), None)
            if marker:
                skipped.append((rel, "marker file " + marker))
            elif "outcome.json" not in files:
                unfinished.append(rel)
            else:
                out = json.load(open(os.path.join(here, "outcome.json")))
                if out.get("outcome") == "timeout_wall":     # killed by the wall watchdog: the run did not finish, so it is not a result
                    skipped.append((rel, "timeout_wall, last tick %s" % out.get("last_tick")))
                    dirs[:] = []
                    continue
                aoi = []
                path = os.path.join(here, "decisions.csv")
                if os.path.exists(path):
                    aoi = [float(r["aoi_s"]) for r in csv.DictReader(open(path)) if r.get("aoi_s") not in (None, "")]
                runs.append({"pilot": parts[0], "arm": parts[1], "variant": parts[2], "run": parts[3], "seed": out.get("seed", parts[3]),
                             "outcome": out.get("outcome"), "metrics": out.get("metrics") or {}, "aoi": aoi, "path": rel,
                             "bridge_gpu": out.get("bridge_gpu") or next((g for frag, g in notes if frag in rel), None)})
            dirs[:] = []
    return runs, sorted(skipped), sorted(unfinished)


def summarize(runs, amb_delay_ok=AMB_DELAY_OK_S):
    """``{(pilot, arm, variant): {n, ok, aoi, outcomes}}`` over the valid runs."""
    cells = {}
    for r in runs:
        c = cells.setdefault((r["pilot"], r["arm"], r["variant"]), {"n": 0, "ok": 0, "aoi": [], "outcomes": [], "seeds": {}, "gpus": set()})
        ok = success(r["pilot"], r["variant"], r["outcome"], r["metrics"], amb_delay_ok)
        c["n"] += 1
        c["ok"] += int(ok)
        c["seeds"][str(r["seed"])] = ok
        c["gpus"].add(r.get("bridge_gpu") or "unknown")
        c["aoi"] += r["aoi"]
        c["outcomes"].append(r["outcome"])
    return cells


def verdicts(cells, seeds=5, low_false=0.2, require="any"):
    """``{pilot: {"variants": {variant: (verdict, reason)}, "verdict": ...}}`` by the spec's rule."""
    out = {}
    for pilot in sorted({k[0] for k in cells}):
        arms = sorted({k[1] for k in cells if k[0] == pilot})
        det = [a for a in arms if a == "det"]
        human = [a for a in arms if a.startswith("det_human")]
        fms = [a for a in arms if not a.startswith("det") and not is_baseline(a)]
        per = {}
        for variant in HAZARD.get(pilot, ()):
            if not any(k[0] == pilot and k[2] == variant for k in cells):
                continue
            get = lambda arm, v=variant: cells.get((pilot, arm, v), {"n": 0, "ok": 0, "outcomes": []})
            ctl = CONTROL.get(pilot)
            det_fail = [seeds_fail(get(a)) for a in det]
            stuck = [sum(1 for o in get(a)["outcomes"] if o in STUCK) for a in human]
            det_side = any(f >= 3 for f in det_fail) or any(s >= 3 for s in stuck)
            winners, notes = [], []
            for arm in fms:
                c = get(arm)
                if c["ok"] < 3:
                    continue
                if ctl is None:
                    winners.append(arm)
                    continue
                cc = cells.get((pilot, arm, ctl))
                if cc is None or cc["n"] == 0:
                    notes.append("%s: no control runs" % arm)
                elif (cc["n"] - cc["ok"]) / cc["n"] <= low_false:
                    winners.append(arm)
                else:
                    notes.append("%s: false alarms %d/%d on the control" % (arm, cc["n"] - cc["ok"], cc["n"]))
            short = [a for a in det + fms if get(a)["n"] < seeds]
            if det_side and winners:
                per[variant] = ("PASS", "DET fails (%s), %s succeed" % (_counts(det, det_fail, human, stuck), ", ".join(winners)))
            elif short or not det:
                per[variant] = ("INCOMPLETE", "fewer than %d runs for %s%s" % (seeds, ", ".join(short) or "-", "" if det else "; no DET runs") +
                                ("; " + "; ".join(notes) if notes else ""))
            else:
                per[variant] = ("FAIL", ("DET fails on >= 3 seeds" if det_side else "DET does not fail on 3 seeds") +
                                ("; " + "; ".join(notes) if notes else "; no FM arm succeeds on 3"))
        verdict_values = [v for v, _ in per.values()]
        if not per:
            overall = "NO DATA"
        elif require == "all":
            overall = "PASS" if all(v == "PASS" for v in verdict_values) else ("INCOMPLETE" if "INCOMPLETE" in verdict_values else "FAIL")
        else:
            overall = "PASS" if "PASS" in verdict_values else ("INCOMPLETE" if "INCOMPLETE" in verdict_values else "FAIL")
        out[pilot] = {"variants": per, "verdict": overall}
    return out


def c1_lines(cells):
    """C1 only: each FM arm against the det_attr baseline per instruction, and the paired success per seed (white and grey_left both ok)."""
    arms = sorted({k[1] for k in cells if k[0] == "c1"})
    base = [a for a in arms if is_baseline(a)]
    fms = [a for a in arms if not a.startswith("det") and not is_baseline(a)]
    lines = []
    for variant in HAZARD["c1"]:
        for b in base:
            for f in fms:
                cf, cb = cells.get(("c1", f, variant)), cells.get(("c1", b, variant))
                if cf and cb:
                    lines.append("FM vs %s (%s): %s %d/%d, %s %d/%d" % (b, variant, f, cf["ok"], cf["n"], b, cb["ok"], cb["n"]))
    for arm in arms:
        per = [cells.get(("c1", arm, v), {}).get("seeds", {}) for v in HAZARD["c1"]]
        both = sorted(k for k in set.intersection(*[set(p) for p in per]) if all(p[k] for p in per)) if all(per) else []
        n = len(set.intersection(*[set(p) for p in per])) if all(per) else 0
        lines.append("paired success %s: %d/%d (seeds %s)" % (arm, len(both), n, ", ".join(both) or "-"))
    return lines


def seeds_fail(cell):
    return cell["n"] - cell["ok"]


def _counts(det, det_fail, human, stuck):
    parts = ["%s %d fails" % (a, f) for a, f in zip(det, det_fail)] + ["%s %d stuck" % (a, s) for a, s in zip(human, stuck)]
    return "; ".join(parts) or "-"


def aoi_note(gpus):
    """The label an AoI carries: the bridge on CARLA's own GPU skips the network and the second GPU's queue, so it is not comparable with the others."""
    if gpus and all(COLOCATED_GPU in g for g in gpus):
        return "bridge co-located with CARLA"
    if any(COLOCATED_GPU in g for g in gpus):
        return "mixed: some runs bridge co-located with CARLA"
    return ""


def rows(cells):
    out = []
    for (pilot, arm, variant), c in sorted(cells.items()):
        control = variant == CONTROL.get(pilot)
        out.append({"pilot": pilot, "arm": arm, "variant": variant, "role": "control" if control else "hazard", "n": c["n"],
                    "success": c["ok"], "false_alarms": (c["n"] - c["ok"]) if control else "",
                    "median_aoi_s": "%.3f" % statistics.median(c["aoi"]) if c["aoi"] else "", "bridge_gpu": "+".join(sorted(c["gpus"])),
                    "aoi_note": aoi_note(c["gpus"]) if c["aoi"] else "", "outcomes": " ".join(sorted(set(map(str, c["outcomes"]))))})
    return out


def markdown(cells, verdict, skipped, unfinished, seeds):
    lines = []
    for pilot in sorted({k[0] for k in cells}):
        lines += ["## %s: %s" % (pilot.upper(), verdict[pilot]["verdict"]), ""]
        for variant, (v, why) in verdict[pilot]["variants"].items():
            lines.append("- %s: **%s** (%s)" % (variant, v, why))
        if pilot == "c1":
            lines += ["- " + l for l in c1_lines(cells)]
        lines += ["", "| arm | variant | role | success | false alarms | median AoI (s) | bridge GPU | outcomes |", "|---|---|---|---|---|---|---|---|"]
        for r in rows({k: c for k, c in cells.items() if k[0] == pilot}):
            lines.append("| {arm} | {variant} | {role} | {success}/{n} | {fa} | {median_aoi_s}{note} | {bridge_gpu} | {outcomes} |".format(note=(" (%s)" % r["aoi_note"]) if r["aoi_note"] else "", 
                fa=("%s/%s" % (r["false_alarms"], r["n"])) if r["role"] == "control" else "", **r))
        lines.append("")
    if skipped or unfinished:
        lines += ["## Not counted", ""] + ["- %s (skipped: %s)" % s for s in skipped] + ["- %s (unfinished: no outcome.json)" % u for u in unfinished] + [""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.path.join(DATA, "pilots"))
    ap.add_argument("--out", default=None, help="prefix of the .md and .csv to write (default: print only)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--low-false", type=float, default=0.2)
    ap.add_argument("--bridge-note", default=None, help="BRIDGE_NOTE.txt: lines '<chain/path fragment>: <gpu>' for runs that predate the bridge_gpu record")
    ap.add_argument("--amb-delay-ok", type=float, default=AMB_DELAY_OK_S, help="A1 ambulance success: delay at most this (s)")
    ap.add_argument("--require", choices=("any", "all"), default="any", help="how many hazard variants must pass for a pilot to pass")
    a = ap.parse_args(argv)
    runs, skipped, unfinished = scan(a.root, a.bridge_note)
    cells = summarize(runs, a.amb_delay_ok)
    md = markdown(cells, verdicts(cells, a.seeds, a.low_false, a.require), skipped, unfinished, a.seeds)
    print(md)
    if a.out:
        open(a.out + ".md", "w").write(md)
        with open(a.out + ".csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, ["pilot", "arm", "variant", "role", "n", "success", "false_alarms", "median_aoi_s", "bridge_gpu", "aoi_note", "outcomes"])
            w.writeheader()
            w.writerows(rows(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
