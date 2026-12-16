"""Summarise a tegrastats log (any JetPack: rail names are discovered, not assumed) -> JSON.
  python -m deploy.thor.summarize_tegra PREFIX      reads PREFIX.tegra (+ PREFIX.gpufreq in Hz or kHz, optional)
Keys: <name>_temp_c for every 'name@NN.NC' (gpu, cpu, tj, soc0...), gr3d_pct, ram_mb, ram_total_mb, swap_mb, rails_mw {rail: {mean,max}},
power_total_mw (VDD_IN / VIN if the board exposes a total rail, else null), power_sum_mw (sum of ALL rails: only comparable
between runs on the same board; on Orin this script's sum differs from runners/orin/summarize_tegra.py, which used 3 named rails),
gpu_mhz (devfreq log). Unknown fields are skipped, never fatal (Thor's tegrastats format is UNVERIFIED)."""
import json
import re
import sys

import numpy as np

RAIL = re.compile(r"\b([A-Z][A-Z0-9_]*) (\d+)mW(?:/(\d+)mW)?")
TEMP = re.compile(r"\b([A-Za-z0-9_]+)@(-?[\d.]+)C")
TOTAL_NAMES = ("VDD_IN", "VIN", "VIN_TOTAL", "TOTAL")


def parse_line(line):
    d = {"temps": {k.lower(): float(v) for k, v in TEMP.findall(line)}}
    d["rails"] = {k: float(a) for k, a, _ in RAIL.findall(line)}
    m = re.search(r"GR3D_FREQ (\d+)%", line)
    d["gr3d"] = float(m.group(1)) if m else None
    m = re.search(r"RAM (\d+)/(\d+)MB", line)
    d["ram"] = (float(m.group(1)), float(m.group(2))) if m else None
    m = re.search(r"SWAP (\d+)/", line)
    d["swap"] = float(m.group(1)) if m else None
    return d


def stat(x):
    return {"mean": round(float(np.mean(x)), 2), "max": round(float(np.max(x)), 2)}


def summarize(lines, gpufreq=None):
    temps, rails, gr3d, ram, swap, tot, ssum = {}, {}, [], [], [], [], []
    n = 0
    for line in lines:
        p = parse_line(line)
        if not (p["temps"] or p["rails"] or p["ram"]):
            continue
        n += 1
        for k, v in p["temps"].items():
            temps.setdefault(k, []).append(v)
        for k, v in p["rails"].items():
            rails.setdefault(k, []).append(v)
        if p["rails"]:
            ssum.append(sum(p["rails"].values()))
            for t in TOTAL_NAMES:
                if t in p["rails"]:
                    tot.append(p["rails"][t])
                    break
        if p["gr3d"] is not None:
            gr3d.append(p["gr3d"])
        if p["ram"]:
            ram.append(p["ram"])
        if p["swap"] is not None:
            swap.append(p["swap"])
    out = {"n_samples": n}
    for k, v in temps.items():
        out[k + "_temp_c"] = stat(v)
    if gr3d:
        out["gr3d_pct"] = stat(gr3d)
    if ram:
        out["ram_mb"] = stat([r[0] for r in ram])
        out["ram_total_mb"] = ram[0][1]
    if swap:
        out["swap_mb"] = stat(swap)
    out["rails_mw"] = {k: stat(v) for k, v in rails.items()}
    out["power_sum_mw"] = stat(ssum) if ssum else None
    out["power_total_mw"] = stat(tot) if tot else None
    if gpufreq:
        fr = [float(x) for x in gpufreq]
        scale = 1e6 if fr and max(fr) > 1e7 else 1e3 if fr and max(fr) > 1e4 else 1.0     # Hz, kHz or MHz
        fr = [x / scale for x in fr]
        out["gpu_mhz"] = {"mean": round(float(np.mean(fr)), 1), "min": min(fr), "max": max(fr)}
    return out


def main(argv):
    p = argv[1]
    try:
        gf = open(p + ".gpufreq").read().split()
    except OSError:
        gf = None
    print(json.dumps(summarize(open(p + ".tegra"), gf)))


if __name__ == "__main__":
    main(sys.argv)
