"""Print the EMERGENCY decision of the expected-time-to-brake rule (policy arbiter) vs arbiter_v0 on a grid of
deadline x network, under the timed (live) table. Usage: python -m runners.sd.emergency_table"""
import os

import yaml

from runners.sd.build import DEFAULT_SUMMARIES, ROOT, load_cfg
from runners.sd.network import NetworkState
from runners.sd.table import DecisionTable


def live_table(cfg=None):
    cfg = cfg or load_cfg()
    tc = dict(cfg["decision_table"])
    tc.update(cfg["timed"]["table"])
    return DecisionTable.from_yaml(tc, DEFAULT_SUMMARIES)


def main():
    cfg = load_cfg()
    table = live_table(cfg)
    ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
    print("| net | deadline ms | arbiter (rule) | T_brake ms | feasible | arbiter_v0 |")
    print("|---|---|---|---|---|---|")
    for n in ("none", "wifi", "5g"):
        net = NetworkState.from_config(n, ncfg, os.path.join(ROOT, "configs"))
        for d in (40, 60, 80, 100, 150, 250):
            c = table.compute_emergency(net, d)
            v = table.lookup("EMERGENCY", net, d)
            print("| %s | %d | %s@%s | %.0f | %s | %s@%s |" % (n, d, c.rung, c.placement, c.detail["t_brake_ms"], c.feasible,
                                                           v.rung, v.placement))
    print()
    net = NetworkState.from_config("wifi", ncfg, os.path.join(ROOT, "configs"))
    print("terms (wifi): rung@placement: latency+net, I90, q, k-wait, miss-wait, phantom, T")
    for c in table.candidates("EMERGENCY", net):
        e = table.expected_brake_ms(c.rung, c.placement, net)
        print("  %s@%s: %.1f %.1f q=%.2f %.0f %.0f %.0f T=%.0f" % (c.rung, c.placement, e["service_net_ms"], e["i90_ms"], e["q"],
                                                           e["k_wait_ms"], e["miss_wait_ms"], e["phantom_ms"], e["t_brake_ms"]))


if __name__ == "__main__":
    main()
