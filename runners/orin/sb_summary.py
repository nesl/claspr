"""Real-Orin device runs vs padded emulation vs cloud (same cells, screen2 label).
  python -m runners.orin.sb_summary --real results/real_screen --ref /home/pragya/claspr/results --out results/summaries
Writes orin_sb_device.csv / orin_sb_device.md. Real runs: SB_device_orin_real_*; padded: emulated device runs; cloud: SB_cloud_a6000_yolo11x_* (network in the cell)."""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from analysis.screen_summary import METRICS, agg, num


def collect(root, kind_fn):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "SB", "*_screen2"))):
        sp, mp = os.path.join(d, "summary.json"), os.path.join(d, "run_meta.json")
        if not (os.path.exists(sp) and os.path.exists(mp)):
            continue
        s, m = json.load(open(sp)), json.load(open(mp))
        k = kind_fn(m)
        if k:
            rows.append((k, int(m["speed_mph"]), m["obstacle"], m["network"], s, m))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    real = collect(a.real, lambda m: "orin_real_trt" if m.get("tier") == "device_orin_real" else None)
    ref = collect(a.ref, lambda m: "device_padded_72ms" if m.get("emulated") else ("cloud_a6000" if m.get("tier") == "cloud_a6000" else None))
    groups = {}
    for k, sp, ob, net, s, m in real + ref:
        groups.setdefault((sp, ob, net, k), []).append((s, m))
    cells = sorted({(sp, ob, net) for sp, ob, net, k in groups if any(kk == "orin_real_trt" for (_, _, _, kk) in [(0, 0, 0, k2) for k2 in ["orin_real_trt"]]) and (sp, ob, net, "orin_real_trt") in groups})
    rows = []
    for sp, ob, net in cells:
        for k in ("orin_real_trt", "device_padded_72ms", "cloud_a6000"):
            for netk in ([net] if k != "device_padded_72ms" else ["none"]):
                g = groups.get((sp, ob, netk, k))
                if not g:
                    continue
                r = {"speed_mph": sp, "obstacle": ob, "network_cell": net, "config": k, "network_applied": netk, "n_runs": len(g)}
                for col, key, sc in METRICS:
                    mu, sd, n = agg([num(s.get(key), sc) for s, m in g]); r[col + "_mean"], r[col + "_sd"] = mu, sd
                if k == "orin_real_trt":
                    r["orin_gpu_temp_mean_c"] = np.mean([m["orin"]["tegrastats_server_run"]["gpu_temp_c"]["mean"] for s, m in g if "orin" in m])
                    r["orin_gpu_temp_max_c"] = np.max([m["orin"]["tegrastats_server_run"]["gpu_temp_c"]["max"] for s, m in g if "orin" in m])
                    r["orin_power_mean_w"] = np.mean([m["orin"]["tegrastats_server_run"]["power_sum_mw"]["mean"] for s, m in g if "orin" in m]) / 1e3
                    r["orin_power_max_w"] = np.max([m["orin"]["tegrastats_server_run"]["power_sum_mw"]["max"] for s, m in g if "orin" in m]) / 1e3
                    r["flash_orin_rtt_ms_mean"] = np.mean([m["orin"]["flash_orin_rtt_ms"]["avg"] for s, m in g if "orin" in m])
                rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "orin_sb_device.csv"), index=False, float_format="%.3f")
    show = ["speed_mph", "obstacle", "network_cell", "config", "n_runs", "first_det_m", "brake_rx_m", "stop_m", "e2e_p50_ms", "e2e_p90_ms", "queue_p90_ms", "frames_sent", "frames_dropped", "collided", "unsafe_stop", "min_gap_m"]
    out = df[[c for c in show if c in df.columns] + [c for c in df.columns if c.endswith("_mean") and c[:-5] in show and c not in show]]
    # compact: mean (sd)
    lines = ["| speed | obstacle | cell net | config | n | first det (m) | brake rx (m) | stop (m) | e2e p50 (ms) | e2e p90 (ms) | queue p90 (ms) | sent | dropped | collision rate | unsafe stop rate | min gap (m) |", "|" + "---|" * 16]
    f = lambda r, c, nd=1: ("-" if pd.isna(r.get(c + "_mean")) else "%.*f (%.*f)" % (nd, r[c + "_mean"], nd, r[c + "_sd"]))
    for _, r in df.iterrows():
        lines.append("| %d | %s | %s | %s | %d | %s |" % (r.speed_mph, r.obstacle, r.network_cell, r.config, r.n_runs,
                     " | ".join([f(r, "first_det_m"), f(r, "brake_rx_m"), f(r, "stop_m"), f(r, "e2e_p50_ms"), f(r, "e2e_p90_ms"), f(r, "queue_p90_ms"),
                                 f(r, "frames_sent"), f(r, "frames_dropped"), f(r, "collided", 2), f(r, "unsafe_stop", 2), f(r, "min_gap_m")])))
    open(os.path.join(a.out, "orin_sb_device.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
