"""Rule-A phantom for SB person cells, logged walker bbox (default) versus the config bbox (centre z = extent z).
    python -m analysis.phantom_rate5 [SB results dir]  -> prints a table, writes results/summaries/phantom_rate5.csv"""
import csv
import glob
import json
import os
import sys

from analysis import phantom
from runners.paths import WT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNGS = ("yoloworld", "gdino_tiny")


def main(src):
    G = {}
    for d in sorted(glob.glob(os.path.join(src, "SB_*person*"))):
        mp = os.path.join(d, "run_meta.json")
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp))
        if m["model"] not in RUNGS or m.get("trigger_k", 2) != 2 or int(m["speed_mph"]) not in (20, 30):
            continue
        n = m.get("trigger_name") or m.get("trigger")
        cond = "rate" if n == "time_window_rate" else ("dnn_era" if n in ("dnn_era", "time_window") else n)
        if not d.endswith(("_rate", "_fm1")) or d.endswith("ph_rate"):
            continue
        pl = "edge" if m["tier"].startswith("edge") else "cloud-" + m["network"]
        try:
            a = phantom.run_phantom(d)[2]
            b = phantom.run_phantom(d, bbox="config")[2]
        except Exception:
            continue
        if a is None:
            continue
        G.setdefault((m["model"], int(m["speed_mph"]), pl, cond), []).append(
            (bool(a["phantom_nomatch"]), bool(b["phantom_nomatch"]), a["n_fire_unmatched"], b["n_fire_unmatched"], len(a["fire_frames"])))
    rows = []
    for k in sorted(G):
        g = G[k]
        rows.append(dict(rung=k[0], mph=k[1], placement=k[2], condition=k[3], braked=len(g),
                         A_logged=sum(x[0] for x in g), A_config=sum(x[1] for x in g),
                         unmatched_logged="%d/%d" % (sum(x[2] for x in g), sum(x[4] for x in g)),
                         unmatched_config="%d/%d" % (sum(x[3] for x in g), sum(x[4] for x in g))))
    out = os.path.join(ROOT, "results", "summaries", "phantom_rate5.csv")
    with open(out, "w") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("| " + " | ".join(str(v) for v in r.values()) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else WT + "/sb/results/SB")
