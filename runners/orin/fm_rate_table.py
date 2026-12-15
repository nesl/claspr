"""Fixed W=0.5 s (fm1) vs rate-aware (fm1_rate) on the real Orin: results/summaries/orin_fm_rate.{md,csv}.
  python -m runners.orin.fm_rate_table results/orin_fm1 results/orin_fm1_rate"""
import csv, glob, json, os, sys
import numpy as np
import pandas as pd
from analysis.phantom import run_phantom
from runners.orin.phantom_offline import check

rows = []
for cond, root in (("fixed W=0.5 s", sys.argv[1]), ("rate-aware", sys.argv[2])):
    for d in sorted(glob.glob(os.path.join(root, "SB", "*device_orin_real_*"))):
        sp = os.path.join(d, "summary.json")
        if not os.path.exists(sp):
            continue
        s, m = json.load(open(sp)), json.load(open(os.path.join(d, "run_meta.json")))
        if m["model"] not in ("gdino_tiny", "qwen3b_decision"):
            continue
        try:
            _, _, ph = run_phantom(d)
        except Exception as e:
            ph = None
        phd = None
        if ph is not None and m["model"] == "qwen3b_decision":   # synthetic full-frame box: IoU rule is meaningless, use GT visibility
            phd = int(bool(check(d, os.path.join(root, "frames", os.path.basename(d), "gt_frames.csv"), decision=True)["phantom"]))
        W = [float(r["trigger_W_s"]) for r in csv.DictReader(open(os.path.join(d, "server_frames.csv"))) if r.get("trigger_W_s")]
        sf = [float(r["total_ms"]) for r in csv.DictReader(open(os.path.join(d, "server_frames.csv")))]
        rows.append({"rung": m["model"], "condition": cond, "rep": m["rep"], "framing": m.get("framing", "pickle"), "braked": int(s.get("brake_received_distance_m") is not None),
                     "collided": int(bool(s.get("collided"))), "first_trigger_m": ph["first_fire_dist_m"] if ph else None,
                     "brake_rx_m": s.get("brake_received_distance_m"), "stop_m": s.get("stop_distance_m"),
                     "phantom": (None if ph is None else (phd if phd is not None else int(ph["phantom_nomatch"]))), "phantom_iou_rule": (None if ph is None else int(ph["phantom_nomatch"])), "W_first_s": W[0] if W else None,
                     "W_at_fire_s": W[-1] if W else None, "W_max_s": max(W) if W else None, "server_total_p50_ms": float(np.median(sf)),
                     "end_reason": s.get("end_reason")})
df = pd.DataFrame(rows)
os.makedirs("results/summaries", exist_ok=True)
df.to_csv("results/summaries/orin_fm_rate_runs.csv", index=False, float_format="%.3f")
g = df.groupby(["rung", "condition"]).agg(n=("rep", "count"), braked=("braked", "sum"), collided=("collided", "sum"), first_trigger_m=("first_trigger_m", "mean"),
    brake_rx_m=("brake_rx_m", "mean"), stop_m=("stop_m", "mean"), phantom=("phantom", "sum"), W_at_fire_s=("W_at_fire_s", "mean"), W_max_s=("W_max_s", "max"),
    server_total_p50_ms=("server_total_p50_ms", "mean")).reset_index()
g.to_csv("results/summaries/orin_fm_rate.csv", index=False, float_format="%.2f")
open("results/summaries/orin_fm_rate.md", "w").write(g.to_markdown(index=False, floatfmt=".1f") + "\n")
print(g.to_string()); print(df.to_string())
