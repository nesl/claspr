"""Recompute SC_stress summary.json metrics of VLA runs from ticks.csv using the commanded leader speed (tgt_speed_cmd) for the closing speed.
Runs made before the fix logged tgt_speed = 0 (kinematic leader reports no velocity).  python -m analysis.vla_sc_recompute results/VLA/SC_stress"""
import csv
import glob
import json
import os
import sys

from runners.simlingo import vla_core


def main(root):
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        tp, sp = os.path.join(d, "ticks.csv"), os.path.join(d, "summary.json")
        if not (os.path.exists(tp) and os.path.exists(sp)):
            continue
        rows = list(csv.DictReader(open(tp)))
        for r in rows:
            r["tgt_speed"] = r["tgt_speed_cmd"]
        m = vla_core.sc_metrics(rows, 15.0, 1.5)
        s = json.load(open(sp))
        s.update({k: m[k] for k in ("gap_err_rms", "bumper_gap_min", "ttc_min", "ego_speed_mean", "ego_speed_max")})
        s["collision"] = int(m["collision"] or s.get("collision_sensor", 0))
        s["leader_speed_source"] = "tgt_speed_cmd"
        json.dump(s, open(sp, "w"), indent=1)
        print(os.path.basename(d), round(m["gap_err_rms"], 2), round(m["ttc_min"], 2), s["collision"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/VLA/SC_stress")
