"""Idle baseline + active power per rung: results/summaries/orin_idle_power.{md,csv}.
  python -m runners.orin.idle_summary results/orin_idle/idle.tegra"""
import csv, re, sys
import numpy as np
RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")
rows = []
for line in open(sys.argv[1]):
    r = {}
    for k in RAILS:
        m = re.search(k + r" (\d+)mW", line)
        if m: r[k] = float(m.group(1))
    for k, rx in (("gpu_c", r"gpu@([\d.]+)C"), ("cpu_c", r"cpu@([\d.]+)C"), ("tj_c", r"tj@([\d.]+)C"), ("gr3d", r"GR3D_FREQ (\d+)%")):
        m = re.search(rx, line)
        if m: r[k] = float(m.group(1))
    if len(r) >= 3 + 3: r["sum"] = sum(r[k] for k in RAILS); rows.append(r)
stats = {}
for k in RAILS + ("sum", "gpu_c", "cpu_c", "tj_c", "gr3d"):
    v = np.array([r[k] for r in rows if k in r])
    stats[k] = {"n": len(v), "mean": v.mean(), "p50": np.percentile(v, 50), "p95": np.percentile(v, 95), "max": v.max()}
with open("results/summaries/orin_idle_power.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["quantity", "n", "mean", "p50", "p95", "max"])
    for k, s in stats.items(): w.writerow([k] + ["%.1f" % s[x] if x != "n" else s[x] for x in ("n", "mean", "p50", "p95", "max")])
print({k: round(s["mean"], 1) for k, s in stats.items()})
import json; json.dump({k: {a: float(b) for a, b in s.items()} for k, s in stats.items()}, open("results/orin_idle/idle_stats.json", "w"))
