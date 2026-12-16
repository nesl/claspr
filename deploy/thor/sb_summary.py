"""Summary of the real-Thor SB device cells (analogue of runners/orin/fm_summary.py): per rung over reps, optionally next to the
real-Orin cells of the same protocol (tier device_orin_real) and the edge A6000.
  python -m deploy.thor.sb_summary --real results/thor_sb --out results/summaries [--orin DIR --edge DIR] [--label device_thor]
Writes thor_sb_device_runs.csv, thor_sb_device.csv and thor_sb_device.md."""
import argparse
import csv
import glob
import json
import os

import numpy as np
import pandas as pd

from deploy.thor.make_summary import md_table


def med(path, col):
    v = []
    try:
        for r in csv.DictReader(open(path)):
            try:
                v.append(float(r[col]))
            except (KeyError, ValueError):
                pass
    except OSError:
        return None
    return float(np.median(v)) if v else None


def collect(root, tier, label_glob="*", gt_root=None, device_key="thor"):
    from runners.orin.phantom_offline import check
    rows = []
    for d in sorted(glob.glob(os.path.join(root, label_glob))):
        sp, mp = os.path.join(d, "summary.json"), os.path.join(d, "run_meta.json")
        if not (os.path.exists(sp) and os.path.exists(mp)):
            continue
        s, m = json.load(open(sp)), json.load(open(mp))
        if m.get("tier") != tier or m.get("speed_mph") != 40 or m.get("obstacle") != "car" or m.get("network") != "none":
            continue
        sf = os.path.join(d, "server_frames.csv")
        try:
            ph = check(d, None, decision="decision" in m["model"]) if os.path.exists(sf) else {"braked": None, "phantom": None}
        except Exception:
            ph = {"braked": None, "phantom": None}
        tg = (m.get(device_key) or m.get("orin") or {}).get("tegrastats_server_run") or {}
        pw = tg.get("power_sum_mw") or {}
        rows.append({"rung": m["model"], "tier": tier, "rep": m["rep"], "trigger": m.get("trigger"), "framing": m.get("framing"),
                     "braked": int(s.get("brake_received_distance_m") is not None), "phantom": ph.get("phantom"),
                     "first_det_m": s.get("first_detection_distance_m"), "brake_rx_m": s.get("brake_received_distance_m"),
                     "stop_m": s.get("stop_distance_m"), "collided": s.get("collided"), "e2e_p50_ms": s.get("e2e_ms_p50"),
                     "e2e_p90_ms": s.get("e2e_ms_p90"), "model_p50_ms": med(sf, "infer_ms"), "total_p50_ms": med(sf, "total_ms"),
                     "sent": s.get("frames_sent"), "dropped": s.get("frames_dropped"), "end_reason": s.get("end_reason"),
                     "gpu_temp_mean_c": (tg.get("gpu_temp_c") or {}).get("mean"), "power_mean_w": (pw.get("mean") or 0) / 1e3 or None})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--orin", default=None, help="results root of real-Orin SB cells (tier device_orin_real), optional")
    ap.add_argument("--edge", default=None, help="SB dir of edge_a6000 runs, optional")
    a = ap.parse_args(argv)
    R = collect(os.path.join(a.real, "SB"), "device_thor_real", "*_device_thor")
    if a.orin:
        R += collect(os.path.join(a.orin, "SB"), "device_orin_real", "*", device_key="orin")
    if a.edge:
        R += collect(a.edge, "edge_a6000", "*")
    if not R:
        raise SystemExit("no finished runs found under %s" % a.real)
    df = pd.DataFrame(R)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "thor_sb_device_runs.csv"), index=False, float_format="%.3f")

    def nm(x):
        v = [float(t) for t in x if t is not None and t == t]
        return float(np.mean(v)) if v else np.nan
    agg = df.groupby(["rung", "tier"]).agg(n=("rep", "count"), braked=("braked", "mean"), phantom=("phantom", nm), first_det_m=("first_det_m", nm),
                                          brake_rx_m=("brake_rx_m", nm), stop_m=("stop_m", nm), collided=("collided", nm),
                                          e2e_p50_ms=("e2e_p50_ms", nm), model_p50=("model_p50_ms", nm), total_p50=("total_p50_ms", nm),
                                          sent=("sent", nm), dropped=("dropped", nm), gpu_temp=("gpu_temp_mean_c", nm),
                                          power_w=("power_mean_w", nm)).reset_index()
    agg.to_csv(os.path.join(a.out, "thor_sb_device.csv"), index=False, float_format="%.2f")
    open(os.path.join(a.out, "thor_sb_device.md"), "w").write(
        "# Real-Thor SB device cells (40 mph car, no network emulation, JPEG framing)\n\n" + md_table(agg) + "\n")
    print(agg.to_string())


if __name__ == "__main__":
    main()
