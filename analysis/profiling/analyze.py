"""Latency + accuracy analysis of profiling runs (run in claspr-det env, CPU).

  python -m analysis.profiling.analyze --raw results/summaries/profiling/raw --gt-map TAG=path/gt_frames.csv ... \
         --out results/summaries
Inputs: <raw>/<tag>_<model>.csv|json from run_profile.py. Writes profiling_rungs.csv/.md and PNGs.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
import pandas as pd

from runners.trigger import Trigger

TARGET = {"car", "truck", "motorcycle", "bicycle", "person", "vehicle"}
IOU_THR = 0.3
CONF_THR = 0.3          # server default; per-rung override below
CONF_BY_MODEL = {"detr": 0.3, "gdino_tiny": 0.3, "gdino_base": 0.3}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def first_run(flags, k):
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= k:
            return i - k + 1
    return None


def pct(x, q):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    return float(np.percentile(x, q)) if len(x) else float("nan")


def load_frame_table(csvp, tim_keys):
    df = pd.read_csv(csvp, keep_default_na=False)
    t = df["timing"].apply(json.loads)
    for k in tim_keys:
        df[k] = t.apply(lambda d: d.get(k, np.nan))
    df["dets"] = df["detections"].apply(json.loads)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gt-map", nargs="+", required=True, help="TAG=path/to/gt_frames.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gts = {}
    for kv in a.gt_map:
        k, v = kv.split("=", 1)
        g = pd.read_csv(v)
        gts[k] = g.set_index("cap_idx")
    pdir = os.path.join(a.out, "profiling")
    os.makedirs(pdir, exist_ok=True)
    tim_keys = ["preprocess_ms", "model_ms", "postprocess_ms", "prefill_ms", "decode_ms", "engine_total_ms",
                "out_tokens", "prompt_tokens", "parse_fail"]
    summ = []
    per_model_acc = {}
    models = sorted({os.path.basename(p).split("_", 1)[1][:-5] for p in glob.glob(a.raw + "/all_*.json")})
    for m in models:
        metas = {}
        acc_rows = []
        lat = None
        jp = os.path.join(a.raw, "all_%s.json" % m)
        meta = json.load(open(jp))
        metas["all"] = meta
        dfall = load_frame_table(jp[:-5] + ".csv", tim_keys)
        for tag in gts:
            df = dfall[dfall.tag == tag]
            g = gts[tag]
            acc = df[df.phase == "acc"].sort_values("cap_idx")
            thr = CONF_BY_MODEL.get(m, CONF_THR)
            decision = m.endswith("decision")
            for _, r in acc.iterrows():
                if r.cap_idx not in g.index:
                    continue
                gr = g.loc[r.cap_idx]
                gtb = (gr.gt_x1, gr.gt_y1, gr.gt_x2, gr.gt_y2)
                vis = int(gr.gt_visible)
                best = 0.0
                det = 0
                if decision:
                    det = int(len(r.dets) > 0)
                    best = float("nan")
                else:
                    for d in r.dets:
                        if d["cls"].lower() in TARGET and d["conf"] > thr:
                            v = iou((d["x1"], d["y1"], d["x2"], d["y2"]), gtb) if vis else 0.0
                            best = max(best, v)
                    det = int(best >= IOU_THR)
                fp = 0
                if not decision:
                    for d in r.dets:
                        if d["cls"].lower() in TARGET and d["conf"] > thr:
                            if not vis or iou((d["x1"], d["y1"], d["x2"], d["y2"]), gtb) < 0.1:
                                fp += 1
                acc_rows.append({"fp": fp, "tag": tag, "cap_idx": r.cap_idx, "dist": float(gr.dist_cam_surface_m),
                                 "gap": float(gr.bumper_gap_m), "t": float(gr.capture_wall), "visible": vis, "det": det, "iou": best})
        lat = dfall[dfall.phase == "lat"]
        A = pd.DataFrame(acc_rows)
        per_model_acc[m] = A
        first_meta = next(iter(metas.values()))
        row = {"rung": m, "n_lat": 0 if lat is None else len(lat)}
        if lat is not None and len(lat):
            tot = lat["wall_ms"]
            for q in (50, 90, 95, 99):
                row["total_p%d_ms" % q] = pct(tot, q)
                row["pre_p%d_ms" % q] = pct(lat.preprocess_ms, q)
                if lat.prefill_ms.notna().any():
                    row["prefill_ttft_p%d_ms" % q] = pct(lat.prefill_ms, q)
                    row["decode_p%d_ms" % q] = pct(lat.decode_ms, q)
                else:
                    row["model_p%d_ms" % q] = pct(lat.model_ms, q)
                    row["post_p%d_ms" % q] = pct(lat.postprocess_ms, q)
            if lat.out_tokens.notna().any():
                row["out_tokens_mean"] = float(lat.out_tokens.mean())
                row["out_tokens_p95"] = pct(lat.out_tokens, 95)
        row["gpu_mem_torch_peak_mb"] = first_meta.get("torch_peak_alloc_mb")
        row["gpu_used_mb_end"] = first_meta.get("gpu_used_mb_end")
        row["gpu_mem_frac_cfg"] = first_meta.get("gpu_memory_utilization")
        row["parse_failures"] = sum((md.get("parse_failures") or 0) for md in metas.values())
        if len(A):
            vis = A[A.visible == 1]
            row["n_acc_frames"] = len(A)
            row["false_pos_per_frame"] = float("nan") if m.endswith("decision") else float(A.fp.mean())
            row["n_visible"] = len(vis)
            row["det_rate_visible"] = float(vis.det.mean()) if len(vis) else float("nan")
            row["mean_iou_visible"] = float(vis.iou.mean()) if len(vis) and not vis.iou.isna().all() else float("nan")
            fd = []
            fd3 = []
            for tag, grp in A.groupby("tag"):
                grp = grp.sort_values("cap_idx")
                flags = grp.det.values.astype(bool)
                i1 = first_run(flags, 1)
                i3 = first_run(flags, 3)
                fd.append(float(grp.dist.values[i1]) if i1 is not None else float("nan"))
                fd3.append(float(grp.dist.values[i3]) if i3 is not None else float("nan"))
            for lab, (kk, ww) in (("k3_w0.3s", (3, 0.3)), ("k2_w0.5s", (2, 0.5))):
                ft = []
                for tag, grp in A.groupby("tag"):
                    grp = grp.sort_values("cap_idx")
                    tm = Trigger("time_window", kk, ww)
                    d_ = float("nan")
                    for t_, h_, dd in zip(grp.t.values, grp.det.values, grp.dist.values):
                        if tm.update(t_, bool(h_)):
                            d_ = float(dd)
                            break
                    ft.append(d_)
                row["first_trigger_%s_dist_m" % lab] = "/".join("%.1f" % x for x in ft)
            row["first_det_dist_m"] = "/".join("%.1f" % x for x in fd)
            row["first_det3_dist_m"] = "/".join("%.1f" % x for x in fd3)
        summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(a.out, "profiling_rungs.csv"), index=False, float_format="%.2f")

    # plots
    bins = np.arange(0, 125, 10)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m, A in per_model_acc.items():
        if not len(A):
            continue
        V = A[A.visible == 1].copy()
        V["b"] = pd.cut(V.dist, bins)
        r = V.groupby("b", observed=True).det.mean()
        ax.plot([i.mid for i in r.index], r.values, marker="o", ms=3, label=m)
    ax.set_xlabel("camera-to-obstacle distance (m)"); ax.set_ylabel("detection rate (visible GT)")
    ax.legend(fontsize=6, ncol=2); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(os.path.join(pdir, "detrate_vs_dist.png"), dpi=100); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m, A in per_model_acc.items():
        if not len(A) or m.endswith("decision"):
            continue
        V = A[A.visible == 1].copy()
        V["b"] = pd.cut(V.dist, bins)
        r = V.groupby("b", observed=True).iou.mean()
        ax.plot([i.mid for i in r.index], r.values, marker="o", ms=3, label=m)
    ax.set_xlabel("camera-to-obstacle distance (m)"); ax.set_ylabel("mean best IoU (visible GT)")
    ax.legend(fontsize=6, ncol=2); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(os.path.join(pdir, "iou_vs_dist.png"), dpi=100); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    if len(S):
        ax.bar(range(len(S)), S.total_p50_ms, label="p50")
        ax.bar(range(len(S)), S.total_p95_ms - S.total_p50_ms, bottom=S.total_p50_ms, alpha=.5, label="p95")
        ax.set_xticks(range(len(S))); ax.set_xticklabels(S.rung, rotation=45, ha="right", fontsize=7)
        ax.set_yscale("log"); ax.set_ylabel("total latency (ms, log)"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(pdir, "latency_bars.png"), dpi=100); plt.close(fig)

    with open(os.path.join(a.out, "profiling_rungs.md"), "w") as fh:
        fh.write("# Offline rung profiling (A6000, batch 1)\n\n")
        fh.write("Latency: total/preprocess/model(prefill=TTFT,decode for VLMs) from the 200-frame sample after warm-up.\n")
        fh.write("Accuracy: IoU>=%.1f vs projected CARLA GT box on visible frames; first-detection distance per run (cloud/device).\n" % IOU_THR)
        fh.write("false_pos_per_frame: target-class boxes with conf>0.3 and IoU<0.1 vs the GT box (any box if GT not visible), mean over all accuracy frames (nan for decision mode).\n\n")
        fh.write(S.to_markdown(index=False, floatfmt=".1f") + "\n")
    print(S.to_string())


if __name__ == "__main__":
    main()
