"""Build results/summaries/orin_profiling.{csv,md} + latency sample files from the raw Orin runs.
  python -m runners.orin.make_summary   (claspr-det env, run from the repo root; inputs under results/)"""
import json, os
import numpy as np
import pandas as pd
from runners.paths import RESULTS

R = "results"
orin = pd.read_csv(f"{R}/orin_an/profiling_rungs.csv")
fl_main = pd.read_csv(RESULTS + "/summaries/profiling_rungs.csv")
fl_new = pd.read_csv(f"{R}/flash_an/profiling_rungs.csv")
flash_map = {"yolo11n": (fl_new, "yolo11n_pt32"), "yolo11m": (fl_main, "yolo11m"), "yoloworld": (fl_main, "yoloworld"),
             "gdino": (fl_main, "gdino_tiny"), "qd": (fl_main, "qwen3b_decision"), "qg": (fl_main, "qwen3b_grounding")}
pair = {"yolo11n_trt": "yolo11n", "yolo11n_pt16": "yolo11n", "yolo11m_trt": "yolo11m", "yolo11m_pt16": "yolo11m", "yolo11m_pt32": "yolo11m",
        "yoloworld_x": "yoloworld", "gdino_tiny": "gdino", "qwen3b_decision": "qd", "qwen3b_grounding": "qg"}
rows = []
for _, r in orin.iterrows():
    t = json.load(open(f"{R}/orin_raw/{r.rung}/load_summary.json")); idle = json.load(open(f"{R}/orin_raw/{r.rung}/idle_summary.json"))
    d = r.to_dict()
    tab, name = flash_map[pair[r.rung]]; f = tab[tab.rung == name].iloc[0]
    d["flash_total_p50_ms"] = f.total_p50_ms; d["flash_total_p95_ms"] = f.total_p95_ms
    d["ratio_p50_orin_over_flash"] = r.total_p50_ms / f.total_p50_ms
    d["flash_ref"] = name
    d["gpu_temp_mean_c"], d["gpu_temp_max_c"] = t["gpu_temp_c"]["mean"], t["gpu_temp_c"]["max"]
    d["cpu_temp_mean_c"], d["cpu_temp_max_c"] = t["cpu_temp_c"]["mean"], t["cpu_temp_c"]["max"]
    d["power_sum_mean_w"], d["power_sum_max_w"] = t["power_sum_mw"]["mean"] / 1e3, t["power_sum_mw"]["max"] / 1e3
    d["idle_power_sum_mean_w"] = idle["power_sum_mw"]["mean"] / 1e3
    d["gr3d_mean_pct"] = t["gr3d_pct"]["mean"]; d["gpu_mhz"] = t.get("gpu_mhz", {}).get("mean")
    d["ram_used_mean_mb"], d["ram_used_idle_mb"] = t["ram_mb"]["mean"], idle["ram_mb"]["mean"]
    rows.append(d)
S = pd.DataFrame(rows)
# SimLingo action-only rows (model call only; preprocessing not measured)
sl = []
for v in ("base", "merge_sdpa"):
    o = json.load(open(f"{R}/orin_raw/simlingo_{v}/bench.json")); fp = f"{R}/flash_sl/{v}.json"
    fj = json.load(open(fp)) if os.path.exists(fp) else None
    t = json.load(open(f"{R}/orin_raw/simlingo_{v}/load_summary.json"))
    sl.append({"rung": "simlingo_actiononly_" + v, "n_lat": o["n"], "total_p50_ms": o["total_p50_ms"], "total_p95_ms": o["total_p95_ms"], "total_p99_ms": o["total_p99_ms"],
               "embed_p50_ms": o["embed_p50_ms"], "head_p50_ms": o["head_p50_ms"], "gpu_mem_torch_peak_mb": o["torch_peak_alloc_mb"],
               "flash_total_p50_ms": fj["total_p50_ms"] if fj else np.nan, "flash_total_p95_ms": fj["total_p95_ms"] if fj else np.nan,
               "ratio_p50_orin_over_flash": o["total_p50_ms"] / fj["total_p50_ms"] if fj else np.nan, "flash_ref": "simlingo bench " + v,
               "gpu_temp_mean_c": t["gpu_temp_c"]["mean"], "gpu_temp_max_c": t["gpu_temp_c"]["max"], "cpu_temp_mean_c": t["cpu_temp_c"]["mean"],
               "cpu_temp_max_c": t["cpu_temp_c"]["max"], "power_sum_mean_w": t["power_sum_mw"]["mean"] / 1e3, "power_sum_max_w": t["power_sum_mw"]["max"] / 1e3,
               "gr3d_mean_pct": t["gr3d_pct"]["mean"], "gpu_mhz": t["gpu_mhz"]["mean"]})
S = pd.concat([S, pd.DataFrame(sl)], ignore_index=True)
os.makedirs("results/summaries_out", exist_ok=True)
S.to_csv("results/summaries_out/orin_profiling.csv", index=False, float_format="%.2f")
# markdown
lines = ["# Jetson AGX Orin profiling (batch 1, same saved frames as flash 4c)\n"]
cols1 = ["rung", "n_lat", "total_p50_ms", "total_p95_ms", "total_p99_ms", "pre_p50_ms", "model_p50_ms", "post_p50_ms", "prefill_ttft_p50_ms", "decode_p50_ms", "out_tokens_mean", "gpu_mem_torch_peak_mb"]
cols2 = ["rung", "flash_ref", "flash_total_p50_ms", "total_p50_ms", "ratio_p50_orin_over_flash", "flash_total_p95_ms", "total_p95_ms"]
cols3 = ["rung", "gpu_temp_mean_c", "gpu_temp_max_c", "cpu_temp_mean_c", "cpu_temp_max_c", "power_sum_mean_w", "power_sum_max_w", "idle_power_sum_mean_w", "gr3d_mean_pct", "gpu_mhz", "ram_used_mean_mb", "ram_used_idle_mb"]
for title, cols in (("Latency (ms) from the 200-frame sample after warm-up", cols1), ("Flash (A6000) versus Orin, p50 ratio", cols2), ("Thermals, power, clocks during each timed run (tegrastats 200 ms; idle = 10 s before the run)", cols3)):
    lines.append("\n## %s\n" % title)
    lines.append(S[[c for c in cols if c in S.columns]].to_markdown(index=False, floatfmt=".1f"))
open("results/summaries_out/orin_profiling_tables.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
