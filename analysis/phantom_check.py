"""Phantom check table: fixed-W vs rate-aware trigger (labels ph_fixed / ph_rate), per run, from results/SB.
    python -m analysis.phantom_check [--root results/SB] [--out results/summaries/phantom_check_gdino.md]"""
import argparse
import csv
import glob
import json
import os

import numpy as np

from analysis import phantom as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/SB")
    ap.add_argument("--out", default="results/summaries/phantom_check_gdino.md")
    a = ap.parse_args()
    L = ["# Phantom check: Grounding DINO tiny, 30 mph pedestrian, edge (A6000, no network), fixed W=0.5 s vs rate-aware window", "",
         "Rule A phantom = some frame of the firing set has no qualifying detection with IoU >= 0.3 to the projected GT box (analysis/phantom.py). "
         "Rate-aware W = max(0.5 s, 1.2*(k-1)*p90 inter-result interval), k=2. Camera 10 fps, latest_only, warm-up 10, JPEG q90 framing.", "",
         "| trigger | rep | brake rx (m) | first firing frame dist (m) | firing frames matched / total | phantom A | W at firing frame (s) | median W (s) | collided | stop (m) | first-det frame |", "|" + "---|" * 11]
    tot = {}
    for lab in ("ph_fixed", "ph_rate"):
        for d in sorted(glob.glob(os.path.join(a.root, "*_%s" % lab))):
            if not os.path.exists(os.path.join(d, "summary.json")):
                continue
            sm = json.load(open(os.path.join(d, "summary.json")))
            meta, fr, res = P.run_phantom(d)
            ws = [float(r["trigger_W_s"]) for r in csv.DictReader(open(os.path.join(d, "server_frames.csv"))) if r.get("trigger_W_s")]
            wf = ws[-1] if ws else float("nan")
            if res:
                L.append("| %s | %d | %.1f | %.1f | %d / %d | %s | %.2f | %.2f | %s | %.1f | %d |" % (
                    lab, meta["rep"], sm["brake_received_distance_m"], res["first_fire_dist_m"], res["n_fire_matched"],
                    res["n_fire_matched"] + res["n_fire_unmatched"], res["phantom_nomatch"], wf, np.median(ws) if ws else float("nan"),
                    sm.get("collided"), sm.get("stop_distance_m") or float("nan"), min(res["fire_frames"])))
                tot.setdefault(lab, []).append(res["phantom_nomatch"])
            else:
                L.append("| %s | %d | no brake | | | | | | %s | | |" % (lab, meta["rep"], sm.get("collided")))
                tot.setdefault(lab, []).append(None)
    L += ["", "Phantom brakes (rule A): " + "; ".join("%s %d of %d runs" % (k, sum(1 for x in v if x), len(v)) for k, v in tot.items()), ""]
    open(a.out, "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
