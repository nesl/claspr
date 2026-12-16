"""Offline check that the phase optima conflict on the measured profiles (no CARLA/GPU): python -m runners.sd.conflict_check

Per (rung, placement) and network, predicted per-phase scores from the profile tables and the phantom_brake r50 values:
  FOLLOW     follow_gap_rms_m proxy  = predicted end-to-end latency p90 (ms) / 1000 (a staler perceived gap is worse; the live screen measures the real RMS)
  EMERGENCY  time_to_brake_s         = expected time-to-brake T of the arbiter rule (table.expected_brake_ms, ms/1000), reliability equal inside r50
  SURVEIL    surveil_det_dist_m      = r50 of the rung for the SURVEIL target class (person-like: bicycle, results/summaries/phantom_brake.md:
                                       yolo11m 30 m, yolo11x 30 m, yoloworld 40 m; gdino_tiny has no person r50 and is excluded here)
The per-phase best choice per network is printed as a markdown table with a verdict; the live screen (runners/sd/screen.py) is the measured version.
"""
import os

import yaml

from runners.sd.build import ROOT, load_cfg
from runners.sd.network import NetworkState
from runners.sd.scoring import best_per_phase, has_conflict
from runners.sd.table import DecisionTable

R50_PERSON_M = {"yolo11m": 30.0, "yolo11x": 30.0, "yoloworld": 40.0}


def predicted_table(table, net):
    out = {}
    for (rung, pl) in table.profiles.profiles:
        if rung not in R50_PERSON_M or table.placements.get(pl) is None or not table.placements[pl].enabled:
            continue
        allow = table.placement_rungs.get(pl)
        if allow is not None and rung not in allow:
            continue
        e = table.expected_brake_ms(rung, pl, net)
        if e is None:
            continue
        out["%s@%s" % (rung, pl)] = {"follow_gap_rms_m": e["service_net_ms"] / 1000.0, "time_to_brake_s": e["t_brake_ms"] / 1000.0,
                                     "surveil_det_dist_m": R50_PERSON_M[rung] - 1e-3 * e["service_net_ms"]}   # ties in range: the lower latency wins
    return out


def main():
    cfg = load_cfg(scene="conflict_v1", extra_infra=True)
    tc = dict(cfg["decision_table"])
    tc.update(cfg["timed"]["table"])
    table = DecisionTable.from_yaml(tc, os.path.join(ROOT, "results", "summaries"))
    ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
    print("| net | choice | e2e p90 ms (FOLLOW proxy) | T_brake ms (EMERGENCY) | person r50 m (SURVEIL) |")
    print("|---|---|---|---|---|")
    verdicts = []
    for n in ("wifi", "5g"):
        net = NetworkState.from_config(n, ncfg, os.path.join(ROOT, "configs"))
        t = predicted_table(table, net)
        for k, v in sorted(t.items()):
            print("| %s | %s | %.1f | %.0f | %.0f |" % (n, k, v["follow_gap_rms_m"] * 1000, v["time_to_brake_s"] * 1000, round(v["surveil_det_dist_m"])))
        b = best_per_phase(t)
        verdicts.append((n, b, has_conflict(b)))
    print()
    print("| net | best FOLLOW | best EMERGENCY | best SURVEIL | conflict (no single choice wins all three) |")
    print("|---|---|---|---|---|")
    for n, b, c in verdicts:
        print("| %s | %s | %s | %s | %s |" % (n, b["FOLLOW"], b["EMERGENCY"], b["SURVEIL"], "yes" if c else "NO"))
    return verdicts


if __name__ == "__main__":
    main()
