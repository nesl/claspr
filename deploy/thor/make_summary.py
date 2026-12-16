"""Build results/summaries/thor_profiling.{csv,md} and configs/latency/thor_<rung>_ms.txt from the raw Thor profiling runs.
  python -m deploy.thor.make_summary --raw $THOR_RESULTS/profile_raw --analysis $THOR_RESULTS/profile_analysis \
        --out results/summaries --latency-dir configs/latency [--flash-raw results/summaries/profiling/raw]
Inputs: <raw>/<rung>/{all_<rung>.csv,json,load_summary.json,idle_summary.json,power_mode.txt,platform.json}; <analysis>/profiling_rungs.csv
(analysis.profiling.analyze). Adds per rung: tegrastats power/temperature/GR3D/RAM (load vs idle), torch peak GPU memory (from
analyze), ratio to the flash A6000 p50, detection parity (IoU>=0.5, same class, conf>0.3) against the flash reference run of the
same frames, TensorRT version of the engine sidecar. thor_<rung>_ms.txt = one wall_ms per line of the 'lat' pass (same as orin_*)."""
import argparse
import json
import os

import pandas as pd

FLASH_REF = {"yolo11m": "yolo11m", "yoloworld_x": "yoloworld", "gdino_tiny": "gdino_tiny", "gdino_base": "gdino_base",
             "qwen3b_decision": "qwen3b_decision", "qwen7b_decision": "qwen7b_decision", "qwen3b_grounding": "qwen3b_grounding"}


def flash_name(rung):
    if rung.startswith("yolo11m_"):
        return "yolo11m"
    return FLASH_REF.get(rung)


def iou(a, b):
    ix = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    i = ix * iy
    u = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - i
    return i / u if u > 0 else 0.0


def load_dets(path):
    d = pd.read_csv(path, keep_default_na=False)
    d = d[d.phase == "acc"]
    return {(r.tag, r.cap_idx): json.loads(r.detections) for r in d.itertuples()}


def parity(flash_csv, thor_csv, thr=0.3):
    """Detection parity of a Thor rung vs the flash run of the same frames (same definition as runners/orin/parity.py)."""
    fl, th = load_dets(flash_csv), load_dets(thor_csv)
    keys = sorted(set(fl) & set(th))
    nd = nm = same = 0
    for k in keys:
        A = [d for d in fl[k] if d["conf"] > thr]
        B = [d for d in th[k] if d["conf"] > thr]
        nd += len(A)
        used, m = set(), 0
        for a in A:
            best = max(((iou(a, b), j) for j, b in enumerate(B) if j not in used and b["cls"] == a["cls"]), default=(0, -1))
            if best[0] >= 0.5:
                used.add(best[1])
                m += 1
        nm += m
        same += int(m == len(A) == len(B))
    return {"parity_frames": len(keys), "parity_flash_dets": nd, "parity_match_rate": round(nm / max(nd, 1), 4) if keys else None,
            "parity_frames_identical": round(same / max(len(keys), 1), 4) if keys else None}


def lat_samples(csv_path):
    d = pd.read_csv(csv_path, keep_default_na=False)
    return [float(x) for x in d[d.phase == "lat"].wall_ms]


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def tele(prefix, s, idle):
    out = {}
    if not s:
        return out
    for k in s:
        if k.endswith("_temp_c") and k in ("gpu_temp_c", "cpu_temp_c", "tj_temp_c"):
            out[k.replace("_c", "_mean_c")] = s[k]["mean"]
            out[k.replace("_c", "_max_c")] = s[k]["max"]
    for name, key in (("power_sum", "power_sum_mw"), ("power_total", "power_total_mw")):
        if s.get(key):
            out[name + "_mean_w"] = s[key]["mean"] / 1e3
            out[name + "_max_w"] = s[key]["max"] / 1e3
        if idle and idle.get(key):
            out["idle_" + name + "_mean_w"] = idle[key]["mean"] / 1e3
    if s.get("gr3d_pct"):
        out["gr3d_mean_pct"] = s["gr3d_pct"]["mean"]
    if s.get("gpu_mhz"):
        out["gpu_mhz"] = s["gpu_mhz"]["mean"]
    if s.get("ram_mb"):
        out["ram_used_mean_mb"] = s["ram_mb"]["mean"]
        out["ram_used_max_mb"] = s["ram_mb"]["max"]
    if idle and idle.get("ram_mb"):
        out["ram_used_idle_mb"] = idle["ram_mb"]["mean"]
        out["ram_delta_mb"] = out.get("ram_used_max_mb", 0) - idle["ram_mb"]["mean"]
    return out


def md_table(df, floatfmt=".1f"):
    """Markdown table without the optional 'tabulate' dependency."""
    def cell(v):
        if isinstance(v, float):
            return "" if v != v else format(v, floatfmt)
        return "" if v is None else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--latency-dir", required=True)
    ap.add_argument("--flash-raw", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                                         "results/summaries/profiling/raw"))
    ap.add_argument("--flash-rungs", default=None, help="flash profiling_rungs.csv (default: <out>/profiling_rungs.csv)")
    a = ap.parse_args(argv)
    A = pd.read_csv(os.path.join(a.analysis, "profiling_rungs.csv"))
    fl_path = a.flash_rungs or os.path.join(a.out, "profiling_rungs.csv")
    FL = pd.read_csv(fl_path) if os.path.exists(fl_path) else None
    rows = []
    for _, r in A.iterrows():
        d = r.to_dict()
        rung = d["rung"]
        rd = os.path.join(a.raw, rung)
        d.update(tele(rd, jload(os.path.join(rd, "load_summary.json")), jload(os.path.join(rd, "idle_summary.json"))))
        fn = flash_name(rung)
        d["flash_ref"] = fn
        if FL is not None and fn and (FL.rung == fn).any():
            f = FL[FL.rung == fn].iloc[0]
            d["flash_total_p50_ms"] = f.total_p50_ms
            d["ratio_p50_thor_over_flash"] = d["total_p50_ms"] / f.total_p50_ms
        fc = os.path.join(a.flash_raw, "all_%s.csv" % fn) if fn else None
        tc = os.path.join(rd, "all_%s.csv" % rung)
        if fc and os.path.exists(fc) and os.path.exists(tc) and not rung.startswith("qwen"):
            d.update(parity(fc, tc))
        meta = jload(os.path.join(rd, "all_%s.json" % rung)) or {}
        em = meta.get("engine_meta") or {}
        d["tensorrt"] = em.get("tensorrt")
        d["torch_peak_mb"] = meta.get("torch_peak_alloc_mb")
        pl = jload(os.path.join(rd, "platform.json")) or {}
        d["power_mode"] = (pl.get("power_mode") or {}).get("name")
        rows.append(d)
        s = lat_samples(tc) if os.path.exists(tc) else []
        if s:
            with open(os.path.join(a.latency_dir, "thor_%s_ms.txt" % rung), "w") as fh:
                fh.write("\n".join("%.3f" % x for x in s) + "\n")
    S = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    S.to_csv(os.path.join(a.out, "thor_profiling.csv"), index=False, float_format="%.3f")
    cols1 = ["rung", "n_lat", "total_p50_ms", "total_p90_ms", "total_p95_ms", "total_p99_ms", "pre_p50_ms", "model_p50_ms", "prefill_ttft_p50_ms",
             "decode_p50_ms", "out_tokens_mean", "torch_peak_mb"]
    cols2 = ["rung", "flash_ref", "flash_total_p50_ms", "total_p50_ms", "ratio_p50_thor_over_flash", "parity_frames", "parity_match_rate", "tensorrt"]
    cols3 = ["rung", "gpu_temp_mean_c", "gpu_temp_max_c", "power_sum_mean_w", "power_sum_max_w", "power_total_mean_w", "idle_power_sum_mean_w", "gr3d_mean_pct",
             "gpu_mhz", "ram_used_mean_mb", "ram_used_idle_mb", "ram_delta_mb", "power_mode"]
    lines = ["# Jetson AGX Thor profiling (batch 1, same saved frames as flash 4c and the Orin)\n",
             "Generated by deploy/thor/profile.sh + deploy/thor/make_summary.py. Latency samples: configs/latency/thor_<rung>_ms.txt.\n"]
    for title, cols in (("Latency (ms), 200-frame sample after warm-up", cols1), ("Thor versus flash (A6000) and detection parity", cols2),
                        ("Power, thermals, memory (tegrastats 200 ms; idle = 10 s before each run)", cols3)):
        lines.append("\n## %s\n" % title)
        lines.append(md_table(S[[c for c in cols if c in S.columns]]))
    open(os.path.join(a.out, "thor_profiling.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(a.out, "thor_profiling.csv"), "rungs:", ", ".join(S.rung))


if __name__ == "__main__":
    main()
