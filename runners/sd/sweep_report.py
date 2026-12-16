"""Summarise the reveal-gap sweep: collision probability (Wilson 95%) vs reveal gap per policy and network, min gap/TTC, impact
speed, deadline-miss, switch cost, EMERGENCY rung; figure. Usage: python -m runners.sd.sweep_report <sweep_dir> [--reuse DIR ...] [--fig out.png]"""
import argparse
import collections
import csv
import math
import statistics as st


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(sweep, reuse):
    rows = []
    for r in csv.DictReader(open(sweep + "/summary.csv")):
        r["src"] = "sweep"
        rows.append(r)
    for d in reuse:                      # earlier 50 m batches: old arbiter == arbiter_v0
        for r in csv.DictReader(open(d + "/summary.csv")):
            if r["policy"] == "arbiter":
                r["policy"] = "arbiter_v0"
            r["reveal_gap_m"], r["src"] = "50", "reused_50m"
            rows.append(r)
    return rows


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--reuse", nargs="*", default=[])
    ap.add_argument("--fig", default=None)
    a = ap.parse_args(argv)
    rows = load(a.sweep, a.reuse)
    pols = ["arbiter", "arbiter_v0", "always_edge", "always_device", "static_phase", "best_single_static"]
    EXTRA = [("orin_energy_j", "Orin J above idle"), ("uplink_bytes_remote", "uplink MB"), ("edge_gpu_s", "edge GPU-s"),
             ("time_to_brake_s", "t_brake s"), ("surveil_det_dist_m", "SURVEIL det m"), ("follow_gap_rms_m", "FOLLOW rms m")]
    have = [(c, h) for c, h in EXTRA if any(f(r.get(c)) is not None for r in rows)]       # extra columns only when the data has them
    cell = collections.defaultdict(list)
    for r in rows:
        cell[(r["net"], r["policy"], int(float(r["reveal_gap_m"])))].append(r)
    gaps = sorted({k[2] for k in cell})
    out = ["| net | policy | gap m | n | collisions | P(coll) | Wilson 95% | mean min gap m | mean min TTC s | mean impact m/s (collided) | EMERG miss | switch ms | EMERG rung |"
           + "".join(" %s |" % h for _, h in have),
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(have)]
    prob = {}
    for net in sorted({k[0] for k in cell}):
        for p in pols:
            for g in gaps:
                v = cell.get((net, p, g), [])
                if not v:
                    continue
                k, n = sum(int(float(r["collided"])) for r in v), len(v)
                lo, hi = wilson(k, n)
                prob[(net, p, g)] = (k / n, lo, hi, n)
                m = lambda c: (lambda xs: "%.2f" % st.mean(xs) if xs else "-")([f(r.get(c)) for r in v if f(r.get(c)) is not None])
                rung = collections.Counter(r.get("rungs_EMERGENCY", "") for r in v).most_common(1)[0][0].split(":")[0]
                ex = ""
                for c, _ in have:
                    xs = [f(r.get(c)) for r in v if f(r.get(c)) is not None]
                    mu = st.mean(xs) if xs else None
                    ex += " %s |" % ("-" if mu is None else ("%.2f" % (mu / 1e6) if c == "uplink_bytes_remote" else "%.2f" % mu))
                out.append("| %s | %s | %d | %d | %d | %.2f | %.2f-%.2f | %s | %s | %s | %s | %s | %s |" % (
                    net, p, g, n, k, k / n, lo, hi, m("min_gap_obstacle_m"), m("min_ttc_obstacle_s"), m("impact_speed_mps"),
                    m("miss_rate_EMERGENCY"), m("switch_ms_total"), rung) + ex)
    print("\n".join(out))
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        nets = sorted({k[0] for k in cell})
        fig, axs = plt.subplots(1, len(nets), figsize=(5.5 * len(nets), 3.8), sharey=True, squeeze=False)
        cols = {"arbiter": "#0072B2", "arbiter_v0": "#56B4E9", "best_single_static": "#E69F00", "always_edge": "#D55E00", "always_device": "#009E73", "static_phase": "#CC79A7"}
        for ax, net in zip(axs[0], nets):
            for i, p in enumerate(pols):
                pts = [(g, prob[(net, p, g)]) for g in gaps if (net, p, g) in prob]
                if not pts:
                    continue
                x = [g + (i - 2.5) * 0.3 for g, _ in pts]
                y = [v[0] for _, v in pts]
                ax.errorbar(x, y, yerr=[[v[0] - v[1] for _, v in pts], [v[2] - v[0] for _, v in pts]], marker="o", ms=4, lw=1.2,
                            capsize=2, color=cols[p], label=p)
            ax.set_title(net)
            ax.set_xlabel("reveal gap (m)")
            ax.set_xticks(gaps)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.3)
        axs[0][0].set_ylabel("collision probability (Wilson 95%)")
        axs[0][-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=150)


if __name__ == "__main__":
    main()
