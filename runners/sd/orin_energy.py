"""Orin energy of one episode from the tegrastats file of the service run (server.tegra, fetched read-only after the run).

Per second: mean over that second's samples of VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0 (mW); energy above idle =
sum over the seconds inside [t0, t1] of (mean_mw - idle_mw) / 1000 J (1 s buckets, several samples per second are averaged).
Idle = mean of the `sum` row of results/summaries/orin_idle_power.csv (9612.9 mW). Clock: tegrastats stamps are local time, the episode
window comes from the client wall clock of the same host.
"""
import csv
import datetime as dt
import os
import re
from collections import defaultdict

RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")


def idle_mw(path=None):
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "summaries",
                                "orin_idle_power.csv")
    for r in csv.DictReader(open(path)):
        if r["quantity"] == "sum":
            return float(r["mean"])
    raise ValueError("no sum row in %s" % path)


def parse(path):
    """-> {unix_second: [sum_mw per sample]}"""
    by = defaultdict(list)
    for line in open(path):
        m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d) ", line)
        if not m:
            continue
        tot = 0.0
        for k in RAILS:
            x = re.search(k + r" (\d+)mW/", line)
            if not x:
                tot = None
                break
            tot += float(x.group(1))
        if tot is None:
            continue
        by[int(dt.datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").timestamp())].append(tot)
    return by


def episode_energy(tegra_path, t0, t1, idle=None):
    """Returns {"orin_energy_j", "orin_gross_j", "orin_mean_w", "n_seconds"} or None when no sample falls in the window."""
    idle = idle_mw() if idle is None else idle
    by = parse(tegra_path)
    secs = [s for s in sorted(by) if t0 - 1 <= s <= t1]
    if not secs:
        return None
    mw = [sum(by[s]) / len(by[s]) for s in secs]
    return {"orin_energy_j": sum((m - idle) / 1000.0 for m in mw), "orin_gross_j": sum(m / 1000.0 for m in mw),
            "orin_mean_w": sum(mw) / len(mw) / 1000.0, "n_seconds": len(secs)}
