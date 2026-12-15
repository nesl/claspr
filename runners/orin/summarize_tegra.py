"""Summarise tegrastats log: mean/max GPU/CPU/tj temp, summed rail power (VDD_GPU_SOC+VDD_CPU_CV+VIN_SYS_5V0, instantaneous mW),
GR3D load, RAM; GPU clock from the devfreq log.  usage: summarize_tegra.py prefix"""
import re, sys, json
import numpy as np
p = sys.argv[1]
v = {k: [] for k in ("gpu_temp_c", "cpu_temp_c", "tj_temp_c", "power_sum_mw", "vdd_gpu_soc_mw", "vdd_cpu_cv_mw", "gr3d_pct", "ram_mb")}
for line in open(p + ".tegra"):
    def f(rx):
        m = re.search(rx, line); return float(m.group(1)) if m else None
    for k, rx in (("gpu_temp_c", r"gpu@([\d.]+)C"), ("cpu_temp_c", r"cpu@([\d.]+)C"), ("tj_temp_c", r"tj@([\d.]+)C"),
                  ("gr3d_pct", r"GR3D_FREQ (\d+)%"), ("ram_mb", r"RAM (\d+)/"), ("vdd_gpu_soc_mw", r"VDD_GPU_SOC (\d+)mW"),
                  ("vdd_cpu_cv_mw", r"VDD_CPU_CV (\d+)mW")):
        x = f(rx)
        if x is not None: v[k].append(x)
    a, b, c = f(r"VDD_GPU_SOC (\d+)mW"), f(r"VDD_CPU_CV (\d+)mW"), f(r"VIN_SYS_5V0 (\d+)mW")
    if None not in (a, b, c): v["power_sum_mw"].append(a + b + c)
out = {k: {"mean": round(float(np.mean(x)), 2), "max": round(float(np.max(x)), 2)} for k, x in v.items() if x}
try:
    fr = [float(x) / 1e6 for x in open(p + ".gpufreq").read().split()]
    out["gpu_mhz"] = {"mean": round(float(np.mean(fr)), 1), "min": round(min(fr), 1), "max": round(max(fr), 1)}
except Exception:
    pass
out["n_samples"] = len(v["gr3d_pct"])
print(json.dumps(out))
