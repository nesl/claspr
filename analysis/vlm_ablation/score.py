"""Score ablation raw results (env claspr-core).

  python -m analysis.vlm_ablation.score --raw DIR [DIR2 ...] --tier orin --out results/summaries
Reads <cell>.jsonl/.meta.jsonl/.na from run_cell.py, GT from gt_*.csv / the SB dumps, writes vlm_ablation_rows_<tier>.csv.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from runners.paths import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
SBD = RESULTS + "/frames/"
SB_RUNS = {"cloud": "SB_cloud_a6000_yolo11x_40mph_car_none_rep1_screen2", "device": "SB_device_emul_yolo11m_40mph_car_none_rep1_screen2"}
TARGET = {"car", "truck", "motorcycle", "bicycle", "person", "vehicle"}
DBINS = [(60, 100), (100, 140), (140, 180), (180, 225)]       # SB: camera-to-surface distance (m)
EBINS = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 250)]    # numeric modes: GT distance (m)
LONG = {"full": "grounding_long", "compact": "grounding_compact", "decision": "sb_decision_unconstrained"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def pct(x, q):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    return float(np.percentile(x, q)) if len(x) else float("nan")


def first_run(flags, k):
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= k:
            return i - k + 1
    return None


def load_gt():
    sb = pd.concat([pd.read_csv(SBD + d + "/gt_frames.csv").assign(tag=t) for t, d in SB_RUNS.items()])
    sb = sb.set_index(["tag", "cap_idx"])
    sc = pd.read_csv(HERE + "/gt_sc.csv").set_index(["tag", "cap_idx"])
    sa = pd.read_csv(HERE + "/gt_sa.csv").set_index(["tag", "cap_idx"])
    return {"sb": sb, "sc": sc, "sa": sa}


def score_cell(base, gts, tier):
    model, fmt, px, roi, quant = os.path.basename(base).split("__")
    row = {"tier": tier, "model": model, "mode": LONG.get(fmt, fmt), "pixels": int(px), "roi": roi, "precision": quant}
    if os.path.exists(base + ".na"):
        row.update(status="N/A: " + open(base + ".na").read()[:80]); return row
    if not os.path.exists(base + ".jsonl"):
        return None
    recs = [json.loads(l) for l in open(base + ".jsonl")]
    if not recs:
        return None
    fr = pd.DataFrame(recs)
    t = pd.DataFrame(list(fr.timing))
    fr = pd.concat([fr.drop(columns=["timing"]), t], axis=1)
    done = os.path.exists(base + ".done")
    row["status"] = "complete" if done else "partial"
    row["n"] = len(fr)
    # latency sample: 200 evenly spaced calls (all if fewer)
    idx = np.linspace(0, len(fr) - 1, min(200, len(fr))).astype(int)
    L = fr.iloc[idx]
    row["n_lat"] = len(L)
    for q in (50, 90, 95, 99):
        row["total_p%d_ms" % q] = pct(L.wall_ms, q)
        row["pre_p%d_ms" % q] = pct(L.preprocess_ms, q)
        row["prefill_p%d_ms" % q] = pct(L.prefill_ms, q) if "prefill_ms" in L else np.nan
        row["decode_p%d_ms" % q] = pct(L.decode_ms, q) if "decode_ms" in L else np.nan
        row["post_p%d_ms" % q] = pct(L.postprocess_ms, q)
    row["out_tokens_mean"] = float(L.out_tokens.mean()) if "out_tokens" in L else np.nan
    row["prompt_tokens"] = float(L.prompt_tokens.median()) if "prompt_tokens" in L else np.nan
    row["parse_fail_rate"] = float(fr.parse_fail.fillna(0).mean()) if "parse_fail" in fr else 0.0
    mp = base + ".meta.jsonl"
    if os.path.exists(mp):
        ms = [json.loads(l) for l in open(mp)]
        row["ram_delta_mb"] = max(m["ram_used_mb_loaded"] - m["ram_used_mb_before"] for m in ms)
        row["ram_peak_mb"] = max(m["ram_used_mb_end"] for m in ms)
        row["torch_peak_mb"] = max((m.get("torch_peak_alloc_mb") or 0) for m in ms)
        row["load_s"] = float(np.median([m["load_s"] for m in ms]))
        row["gpu_temp_max_c"] = max([v for m in ms for k, v in (m.get("temps") or {}).items() if k.lower().startswith("gpu")] or [np.nan])
    mode = row["mode"]
    if mode in ("grounding_long", "grounding_compact", "sb_decision", "sb_decision_unconstrained"):
        G = gts["sb"]
        rows = []
        for _, r in fr.iterrows():
            k = (r.tag, r.cap_idx)
            if k not in G.index:
                continue
            g = G.loc[k]; gtb = (g.gt_x1, g.gt_y1, g.gt_x2, g.gt_y2); vis = int(g.gt_visible)
            if mode.startswith("sb_decision"):
                best, det, fp = np.nan, int(len(r.dets) > 0), 0
            else:
                best, fp = 0.0, 0
                for d in r.dets:
                    if d["cls"].lower() in TARGET:
                        v = iou((d["x1"], d["y1"], d["x2"], d["y2"]), gtb) if vis else 0.0
                        best = max(best, v)
                        fp += int(v < 0.1)
                det = int(best >= 0.3)
            rows.append({"tag": r.tag, "cap_idx": r.cap_idx, "dist": g.dist_cam_surface_m, "vis": vis, "det": det, "iou": best, "fp": fp})
        A = pd.DataFrame(rows)
        V = A[A.vis == 1]
        row["n_scored"] = len(A)
        row["det_rate"] = float(V.det.mean()) if len(V) else np.nan
        row["mean_iou"] = float(V.iou.mean()) if len(V) and not V.iou.isna().all() else np.nan
        row["fp_per_frame"] = np.nan if mode.startswith("sb_decision") else float(A.fp.mean())
        fd = []
        for tg, grp in A.groupby("tag"):
            grp = grp.sort_values("cap_idx")
            i1 = first_run(grp.det.values.astype(bool), 1)
            fd.append(float(grp.dist.values[i1]) if i1 is not None else float("nan"))
        row["first_det_dist_m"] = "/".join("%.0f" % x for x in fd)
        row["first_det_dist_mean_m"] = float(np.nanmean(fd)) if not np.all(np.isnan(fd)) else np.nan
        for lo, hi in DBINS:
            s = V[(V.dist >= lo) & (V.dist < hi)]
            row["recall_%d_%dm" % (lo, hi)] = float(s.det.mean()) if len(s) else np.nan
        row["acc_primary"] = row["det_rate"]
    elif mode == "sc_decision":
        G = gts["sc"]
        J = fr.merge(G.reset_index(), on=["tag", "cap_idx"])
        J["ok"] = (J.choice == J.action).astype(float)
        row["n_scored"] = len(J)
        row["action_agreement"] = float(J.ok.mean())
        for a in ("brake", "hold", "accelerate"):
            s = J[J.action == a]
            row["agree_%s" % a] = float(s.ok.mean()) if len(s) else np.nan
            row["pred_frac_%s" % a] = float((J.choice == a).mean())
        row["acc_primary"] = row["action_agreement"]
    elif mode in ("sc_perception", "sa_perception"):
        G = gts["sc" if mode == "sc_perception" else "sa"]
        gcol = "gap_m" if mode == "sc_perception" else "dist_m"
        J = fr.merge(G.reset_index(), on=["tag", "cap_idx"])
        J = J[J.value.notna()]
        e = J.value - J[gcol]
        row["n_scored"] = len(J)
        row["mae_m"] = float(e.abs().mean()); row["bias_m"] = float(e.mean()); row["p90_abs_err_m"] = pct(e.abs(), 90)
        row["within20pct"] = float(((e.abs() / J[gcol]) <= 0.2).mean())
        row["mape"] = float((e.abs() / J[gcol]).mean())
        for lo, hi in EBINS:
            m = (J[gcol] >= lo) & (J[gcol] < hi)
            row["mae_%d_%dm" % (lo, hi)] = float(e[m].abs().mean()) if m.sum() else np.nan
            row["bias_%d_%dm" % (lo, hi)] = float(e[m].mean()) if m.sum() else np.nan
        if mode == "sa_perception" and "overlay" in J:
            row["mae_m_overlay"] = float(e[J.overlay == 1].abs().mean()); row["mae_m_no_overlay"] = float(e[J.overlay == 0].abs().mean())
        row["acc_primary"] = row["within20pct"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gts = load_gt()
    rows = []
    bases = sorted({f.rsplit(".", 1)[0].replace(".meta", "") for d in a.raw for f in glob.glob(d + "/*__*.jsonl") + glob.glob(d + "/*__*.na")})
    for b in bases:
        b = b.replace(".meta", "")
        r = score_cell(b, gts, a.tier)
        if r:
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "vlm_ablation_rows_%s.csv" % a.tier), index=False, float_format="%.3f")
    print(D.drop(columns=[c for c in D if c.startswith(("pre_", "post_", "mae_", "bias_", "recall_", "agree_", "pred_"))], errors="ignore").to_string())


if __name__ == "__main__":
    main()
