"""Qwen2.5-VL-3B decision on the real Orin, paper cells: results/summaries/orin_qwen3b_cells.{md,csv}.
  python -m runners.orin.qwen_cells_table results/orin_qwen"""
import csv, glob, json, os, sys
import numpy as np
import pandas as pd
from analysis.phantom import run_frames, firing_set

root = sys.argv[1]; rows = []
for d in sorted(glob.glob(os.path.join(root, "SB", "*_fm1_*"))):
    sp = os.path.join(d, "summary.json")
    if not os.path.exists(sp):
        continue
    s, m = json.load(open(sp)), json.load(open(os.path.join(d, "run_meta.json")))
    rid = os.path.basename(d)
    sfp = os.path.join(d, "server_frames.csv")
    sf = list(csv.DictReader(open(sfp)))
    W = [float(r["trigger_W_s"]) for r in sf if r.get("trigger_W_s")]
    braked = s.get("brake_received_distance_m") is not None
    ph = ft = None
    if braked:
        _, fr = run_frames(d)
        fire = firing_set(fr)
        if fire:
            byid = {f["frame_id"]: f for f in fr}
            ft = max(byid[i]["dist"] for i in fire if i in byid)
            # decision mode (synthetic full-frame box): phantom = no frame of the firing set has the obstacle in view (GT box projects into the image)
            ph = int(not any(byid[i]["gt"] is not None and byid[i]["gt_area"] > 0 for i in fire if i in byid))
    rows.append({"cell": "%dmph_%s_%s" % (m["speed_mph"], m["obstacle"], m["network"]), "condition": "dnn_era (W=0.5 s)" if rid.endswith("fm1_dnn") else "rate-aware",
                 "rep": m["rep"], "braked": int(braked), "collided": int(bool(s.get("collided"))), "first_trigger_m": ft,
                 "brake_rx_m": s.get("brake_received_distance_m"), "stop_m": s.get("stop_distance_m"), "min_gap_m": s.get("min_bumper_gap_m"),
                 "impact_mps": s.get("impact_speed_mps"), "phantom": ph, "W_at_fire_s": W[-1] if braked and W else None,
                 "e2e_p50_ms": s.get("e2e_ms_p50"), "server_total_p50_ms": float(np.median([float(r["total_ms"]) for r in sf])),
                 "n_processed": len(sf), "end_reason": s.get("end_reason")})
df = pd.DataFrame(rows)
os.makedirs("results/summaries", exist_ok=True)
df.to_csv("results/summaries/orin_qwen3b_cells_runs.csv", index=False, float_format="%.3f")
g = df.groupby(["cell", "condition"]).agg(n=("rep", "count"), braked=("braked", "sum"), collided=("collided", "sum"), first_trigger_m=("first_trigger_m", "mean"),
    brake_rx_m=("brake_rx_m", "mean"), stop_m=("stop_m", "mean"), min_gap_m=("min_gap_m", "mean"), phantom=("phantom", "sum"), W_at_fire_s=("W_at_fire_s", "mean"),
    e2e_p50_ms=("e2e_p50_ms", "mean"), server_total_p50_ms=("server_total_p50_ms", "mean"), n_processed=("n_processed", "mean")).reset_index()
g.to_csv("results/summaries/orin_qwen3b_cells.csv", index=False, float_format="%.2f")
open("results/summaries/orin_qwen3b_cells.md", "w").write(g.to_markdown(index=False, floatfmt=".1f") + "\n")
print(g.to_string()); print(df.groupby(["cell","condition"])["end_reason"].apply(lambda x: dict(x.value_counts())).to_string())
