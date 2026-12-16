"""Merge tier rows into results/summaries/vlm_ablation.csv/.md and draw one Pareto figure per tier (env claspr-core).

  python -m analysis.vlm_ablation.report --raw-orin DIR [--raw-a6000 DIR] --out results/summaries
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.vlm_ablation import score

MODES = ["sb_decision", "sc_perception", "sc_decision", "sa_perception", "grounding_compact", "grounding_long"]
YLAB = {"sb_decision": "yes-rate on visible GT", "sc_perception": "gap within 20% of GT", "sc_decision": "action agreement vs DNN pipeline",
        "sa_perception": "distance within 20% of GT", "grounding_compact": "detection rate (IoU>=0.3)", "grounding_long": "detection rate (IoU>=0.3)"}
COLS = ["tier", "model", "mode", "pixels", "roi", "precision", "status", "n", "n_lat", "total_p50_ms", "total_p90_ms", "total_p95_ms",
        "total_p99_ms", "pre_p50_ms", "pre_p90_ms", "prefill_p50_ms", "prefill_p90_ms", "decode_p50_ms", "decode_p90_ms",
        "post_p50_ms", "out_tokens_mean", "prompt_tokens", "parse_fail_rate", "ram_delta_mb", "torch_peak_mb", "load_s",
        "n_scored", "det_rate", "mean_iou", "first_det_dist_m", "first_det_dist_mean_m", "fp_per_frame",
        "recall_60_100m", "recall_100_140m", "recall_140_180m", "recall_180_225m", "action_agreement", "agree_brake",
        "agree_hold", "agree_accelerate", "pred_frac_brake", "pred_frac_hold", "pred_frac_accelerate", "mae_m", "bias_m",
        "p90_abs_err_m", "within20pct", "mape", "mae_0_10m", "mae_10_25m", "mae_25_50m", "mae_50_100m", "mae_100_250m",
        "bias_0_10m", "bias_10_25m", "bias_25_50m", "bias_50_100m", "bias_100_250m", "mae_m_overlay", "mae_m_no_overlay"]


def pareto(df, x="total_p90_ms", y="acc_primary"):
    d = df.dropna(subset=[x, y])
    keep = []
    for i, r in d.iterrows():
        dom = ((d[x] <= r[x]) & (d[y] >= r[y]) & ((d[x] < r[x]) | (d[y] > r[y]))).any()
        keep.append(not dom)
    return d[keep]


def fig(D, tier, path):
    modes = [m for m in MODES if (D["mode"] == m).any()]
    if not modes:
        return
    nc = 3
    nr = (len(modes) + nc - 1) // nc
    f, axs = plt.subplots(nr, nc, figsize=(5.6 * nc, 4.4 * nr), squeeze=False)
    for ax in axs.flat[len(modes):]:
        ax.axis("off")
    for ax, m in zip(axs.flat, modes):
        d = D[(D["mode"] == m) & D.acc_primary.notna() & D.total_p90_ms.notna()]
        P = pareto(d)
        for i, r in d.iterrows():
            lab = "%s %s%s%s" % (r.model.replace("qwen25vl_", "q25_").replace("qwen3vl_", "q3_"), "" if r.precision == "bf16" else r.precision + " ",
                                 "" if r.pixels == 480000 else "px%dk " % (r.pixels // 1000), "" if r.roi == "none" else r.roi)
            on = i in P.index
            ax.scatter(r.total_p90_ms, r.acc_primary, s=46 if on else 22, color="#1f6f8b" if on else "#9aa5ad", zorder=3,
                       edgecolor="k" if on else "none")
            ax.annotate(lab.strip(), (r.total_p90_ms, r.acc_primary), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
        if len(P) > 1:
            Ps = P.sort_values("total_p90_ms")
            ax.step(Ps.total_p90_ms, Ps.acc_primary, where="post", color="#1f6f8b", lw=1, alpha=.7)
        ax.set_xscale("log"); ax.set_xlabel("p90 latency (ms, log)"); ax.set_ylabel(YLAB[m]); ax.set_title("%s [%s]" % (m, tier), fontsize=9)
        ax.grid(alpha=.3)
    f.tight_layout(); f.savefig(path, dpi=130); plt.close(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-orin", default=None)
    ap.add_argument("--raw-a6000", default=None)
    ap.add_argument("--out", default="results/summaries")
    a = ap.parse_args()
    gts = score.load_gt()
    rows = []
    for tier, d in (("orin", a.raw_orin), ("a6000_edge", a.raw_a6000)):
        if not d or not os.path.isdir(d):
            continue
        bases = sorted({f.split(".")[0] for f in glob.glob(d + "/*__*.jsonl") + glob.glob(d + "/*__*.na")})
        for b in bases:
            r = score.score_cell(b, gts, tier)
            if r:
                rows.append(r)
    D = pd.DataFrame(rows)
    for c in COLS:
        if c not in D:
            D[c] = np.nan
    D = D[COLS + ["acc_primary"]].sort_values(["tier", "mode", "model", "precision", "pixels", "roi"])
    D.to_csv(os.path.join(a.out, "vlm_ablation.csv"), index=False, float_format="%.3f")
    figs = os.path.join(a.out, "vlm_ablation_figs")
    os.makedirs(figs, exist_ok=True)
    for tier in D.tier.unique():
        fig(D[D.tier == tier], tier, os.path.join(figs, "pareto_%s.png" % tier))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(a.out, "vlm_ablation.md"), "w") as fh:
        fh.write(open(here + "/doc_head.md").read())
        fh.write("\n## Results per mode (key columns; all columns in vlm_ablation.csv)\n\n"
                 "Latencies in ms (Orin, batch 1): total p50/p90/p95/p99, pre = crop/resize/processor, prefill = TTFT, decode = rest; "
                 "pixels = max pixels after the crop; `n` = frames scored (partial cells stopped early are marked in status).\n")
        fh.write(md_tables(D))
        fh.write("\nPareto plots: `vlm_ablation_figs/pareto_<tier>.png` (one panel per mode, x = p90 latency, y = detection rate / "
                 "yes-rate / share within 20 % of GT / action agreement; filled dark points are Pareto-optimal).\n")
        fh.write(open(here + "/doc_tail.md").read())
    print(len(D), "rows")



def to_md(d):
    def f(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else ("%.2f" % v if abs(v) < 100 else "%.0f" % v)
        return str(v).replace("|", "/")
    h = "| " + " | ".join(d.columns) + " |\n|" + "|".join("---" for _ in d.columns) + "|\n"
    return h + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)) + "\n"


def md_tables(D):
    """Compact markdown per mode (key columns only; full columns in vlm_ablation.csv)."""
    out = []
    keys = {"sb_decision": ["det_rate", "recall_60_100m", "recall_100_140m", "recall_140_180m", "recall_180_225m", "first_det_dist_m"],
            "sc_decision": ["action_agreement", "agree_brake", "agree_accelerate", "pred_frac_hold"],
            "sc_perception": ["mae_m", "bias_m", "p90_abs_err_m", "within20pct", "mae_0_10m", "mae_10_25m", "mae_25_50m", "mae_50_100m"],
            "sa_perception": ["mae_m", "bias_m", "p90_abs_err_m", "within20pct", "mae_m_overlay", "mae_m_no_overlay", "mae_10_25m", "mae_50_100m"],
            "grounding_compact": ["det_rate", "mean_iou", "fp_per_frame", "first_det_dist_m", "recall_60_100m", "recall_140_180m", "recall_180_225m"],
            "grounding_long": ["det_rate", "mean_iou", "fp_per_frame", "first_det_dist_m", "recall_60_100m", "recall_140_180m", "recall_180_225m"]}
    base = ["model", "precision", "pixels", "roi", "status", "n", "total_p50_ms", "total_p90_ms", "total_p95_ms", "total_p99_ms",
            "pre_p50_ms", "prefill_p50_ms", "decode_p50_ms", "out_tokens_mean", "parse_fail_rate", "ram_delta_mb"]
    for tier in D.tier.unique():
        for m in MODES:
            d = D[(D.tier == tier) & (D["mode"] == m)]
            if not len(d):
                continue
            cols = base + [c for c in keys[m]]
            out.append("\n### %s, tier %s\n\n" % (m, tier) + to_md(d[cols]) + "\n")
    return "".join(out)


if __name__ == "__main__":
    main()
