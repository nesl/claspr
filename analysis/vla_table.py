"""Per-cell table of the VLA track (n, stop gap, first-brake gap, collisions, plan age p50/p90, flags).
  python -m analysis.vla_table [results/VLA] > results/summaries/vla_table.md"""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict


def f(x, nd=1):
    return "-" if x is None else ("%.*f" % (nd, x))


def med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else None


def main(root="results/VLA"):
    cells = defaultdict(list)
    for sp in sorted(glob.glob(os.path.join(root, "[SB]*", "VLA_*", "summary.json"))):
        d = os.path.dirname(sp)
        try:
            m = json.load(open(os.path.join(d, "run_meta.json")))
            s = json.load(open(sp))
        except Exception:
            continue
        label = os.path.basename(d).rsplit("_rep", 1)[1].split("_", 1)[1]
        if m.get("own_drive"):
            label = "own-drive" + ("" if label == "run" else "-" + label)
        key = (m["scenario"], m.get("speed_mph"), m["placement"], m["network"], label)
        cells[key].append(s)
    print("# VLA track per-cell table (medians over reps; gaps are bumper gaps in m)\n")
    print("SB/SB_long: stop gap = bumper gap at standstill, first-brake gap = bumper gap at the first sustained brake (0.3 s), far = more than 50 m (not an obstacle response), "
          "collided = hit the obstacle, other = hit something else, artefact = take-over transient flag (yaw excursion > 25 deg in 3 s or crash within 8 s of the speed force). "
          "Plan age is measured before compensation.\n")
    print("| scenario | mph | placement | net | variant | n | stop gap | first-brake gap | stops far | brakes far | collided obst. | collided other | takeover artefact | plan age p50 | plan age p90 | server ms p50 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(cells, key=lambda k: (k[0] == "SC_stress", k[0], k[4] != "run", str(k[1]), k[2], k[3])):
        v = cells[k]
        n = len(v)
        if k[0] == "SC_stress":
            continue
        print("| %s | %s | %s | %s | %s | %d | %s | %s | %d | %d | %d | %d | %d | %s | %s | %s |" % (
            k[0], k[1], k[2], k[3], k[4], n, f(med([x.get("stop_bumper_gap_m") for x in v])), f(med([x.get("first_brake_gap_m") for x in v])),
            sum(bool(x.get("stop_far_from_obstacle")) for x in v), sum(bool(x.get("brake_far_from_obstacle")) for x in v),
            sum(bool(x.get("collided")) for x in v), sum(bool(x.get("collided_other")) for x in v), sum(bool(x.get("takeover_artefact")) for x in v),
            f(med([x.get("plan_age_ms_p50") for x in v])), f(med([x.get("plan_age_ms_p90") for x in v])), f(med([x.get("server_total_ms_p50") for x in v]))))
    print("\n## SC_stress\n")
    print("| placement | net | variant | n | gap RMS (m) | min bumper gap (m) | collisions | min TTC (s) | ego speed mean | plan age p50 | plan age p90 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(c for c in cells if c[0] == "SC_stress"):
        v = cells[k]
        print("| %s | %s | %s | %d | %s | %s | %d | %s | %s | %s | %s |" % (
            k[2], k[3], k[4], len(v), f(med([x.get("gap_err_rms") for x in v])), f(med([x.get("bumper_gap_min") for x in v])),
            sum(int(x.get("collision", 0)) for x in v), f(med([x.get("ttc_min") for x in v if x.get("ttc_min") not in (None, float("inf"))]), 2),
            f(med([x.get("ego_speed_mean") for x in v])), f(med([x.get("plan_age_ms_p50") for x in v])), f(med([x.get("plan_age_ms_p90") for x in v]))))


if __name__ == "__main__":
    main(*sys.argv[1:])
