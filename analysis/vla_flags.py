"""Add the take-over flags (vla_core.takeover_flags) to existing SB / SB_long VLA summary.json files.  python -m analysis.vla_flags results/VLA"""
import csv
import glob
import json
import os
import sys

from runners.simlingo import vla_core


def main(root):
    for sp in sorted(glob.glob(os.path.join(root, "SB*", "*", "summary.json"))):
        d = os.path.dirname(sp)
        try:
            ev = json.load(open(os.path.join(d, "client_events.json")))
            rows = list(csv.DictReader(open(os.path.join(d, "ticks_raw.csv"))))
        except Exception:
            continue
        s = json.load(open(sp))
        s.update(vla_core.takeover_flags(ev, rows))
        s.setdefault("first_brake_distance_m", s.get("brake_received_distance_m"))
        json.dump(s, open(sp, "w"), indent=1)
        print(os.path.basename(d), s["takeover_artefact"], s["takeover_yaw_excursion_deg"], s["takeover_collision_other_s"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/VLA")
