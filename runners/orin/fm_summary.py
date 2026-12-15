"""Real-Orin FM rungs in SB vs edge A6000 (fm1 runs): results/summaries/orin_fm_sb.{md,csv}.
  python -m runners.orin.fm_summary --real results/orin_fm1 --edge /home/pragya/claspr-wt/sb/results/SB --out results/summaries"""
import argparse, csv, glob, json, os
import numpy as np
import pandas as pd
from runners.orin.phantom_offline import check


def med(path, col):
    v = []
    for r in csv.DictReader(open(path)):
        try: v.append(float(r[col]))
        except Exception: pass
    return float(np.median(v)) if v else None


def collect(root, tier, gt_root):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*_fm1"))):
        sp, mp = os.path.join(d, "summary.json"), os.path.join(d, "run_meta.json")
        if not (os.path.exists(sp) and os.path.exists(mp)):
            continue
        s, m = json.load(open(sp)), json.load(open(mp))
        if m["tier"] != tier or m["speed_mph"] != 40 or m["obstacle"] != "car" or m["network"] != "none":
            continue
        sf = os.path.join(d, "server_frames.csv")
        rid = os.path.basename(d)
        gt = os.path.join(gt_root, rid, "gt_frames.csv")
        ph = check(d, gt, decision="decision" in m["model"]) if os.path.exists(gt) and os.path.exists(sf) else {"braked": None, "phantom": None}
        rows.append({"rung": m["model"], "tier": tier, "rep": m["rep"], "braked": int(s.get("brake_received_distance_m") is not None), "phantom": ph.get("phantom"),
                     "first_det_m": s.get("first_detection_distance_m"), "brake_rx_m": s.get("brake_received_distance_m"), "stop_m": s.get("stop_distance_m"),
                     "collided": s.get("collided"), "e2e_p50_ms": s.get("e2e_ms_p50"), "e2e_p90_ms": s.get("e2e_ms_p90"),
                     "pre_p50_ms": med(sf, "preprocess_ms"), "model_p50_ms": med(sf, "model_ms"), "total_p50_ms": med(sf, "total_ms"),
                     "sent": s.get("frames_sent"), "dropped": s.get("frames_dropped"), "captured": s.get("frames_captured"), "end_reason": s.get("end_reason"),
                     "n_processed": s.get("n_frames_processed"), "gpu_temp_mean_c": (m.get("orin", {}).get("tegrastats_server_run", {}).get("gpu_temp_c") or {}).get("mean"),
                     "power_mean_w": ((m.get("orin", {}).get("tegrastats_server_run", {}).get("power_sum_mw") or {}).get("mean") or 0) / 1e3 or None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True); ap.add_argument("--edge", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = collect(os.path.join(a.real, "SB"), "device_orin_real", os.path.join(a.real, "frames"))
    E = collect(a.edge, "edge_a6000", os.path.join(os.path.dirname(a.edge), "frames"))
    df = pd.DataFrame(R + E)
    df.to_csv(os.path.join(a.out, "orin_fm_sb_runs.csv"), index=False, float_format="%.3f")
    g = df.groupby(["rung", "tier"])
    agg = g.agg(n=("rep", "count"), braked=("braked", "mean"), phantom=("phantom", lambda x: np.nanmean([float(v) for v in x if v is not None]) if any(v is not None for v in x) else np.nan),
                first_det_m=("first_det_m", "mean"), brake_rx_m=("brake_rx_m", "mean"), stop_m=("stop_m", "mean"), collided=("collided", "mean"),
                e2e_p50_ms=("e2e_p50_ms", "mean"), pre_p50=("pre_p50_ms", "mean"), model_p50=("model_p50_ms", "mean"), total_p50=("total_p50_ms", "mean"),
                sent=("sent", "mean"), dropped=("dropped", "mean"), gpu_temp=("gpu_temp_mean_c", "mean"), power_w=("power_mean_w", "mean")).reset_index()
    agg.to_csv(os.path.join(a.out, "orin_fm_sb.csv"), index=False, float_format="%.2f")
    open(os.path.join(a.out, "orin_fm_sb.md"), "w").write(agg.to_markdown(index=False, floatfmt=".1f") + "\n")
    print(agg.to_string())


if __name__ == "__main__":
    main()
