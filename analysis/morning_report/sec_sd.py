"""SD reveal-gap sweep section. build() -> markdown; also writes results/summaries/morning_report_figs/sd_collision.png.
Reuses runners/sd/sweep_report.py (wilson, load); falls back to the sd worktree copy if the module is not on this branch."""
import collections
import csv
import glob
import importlib.util
import os
import statistics as st

from analysis.morning_report.common_a import FIGDIR, NARR, WT, fm, num, table

TOTAL = 176
SD_RES = os.path.join(WT, "sd", "results", "SD")
REUSE = ["nearcrit_wifi_1215_141510", "nearcrit_5g_1215_142232"]     # earlier 50 m batches (old arbiter == arbiter_v0)
POLS = ["arbiter", "arbiter_v0", "always_edge", "always_device", "static_phase"]
GAPS = [45, 50, 55, 60]
NETS = ["wifi", "5g"]


def _sweep_report():
    try:
        from runners.sd import sweep_report as m
        return m
    except Exception:
        p = os.path.join(WT, "sd", "runners", "sd", "sweep_report.py")
        spec = importlib.util.spec_from_file_location("sweep_report", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m


def load_rows(res=SD_RES):
    sr = _sweep_report()
    rows = []
    for sw in sorted(glob.glob(os.path.join(res, "sweep_*"))):
        if os.path.exists(sw + "/summary.csv"):
            rows += sr.load(sw, [])
    reuse = [os.path.join(res, d) for d in REUSE if os.path.exists(os.path.join(res, d, "summary.csv"))]
    if reuse:
        rows += _reused(sr, reuse)
    return rows


def _reused(sr, reuse):
    out = []
    for d in reuse:
        for r in csv.DictReader(open(d + "/summary.csv")):
            if r["policy"] == "arbiter":
                r["policy"] = "arbiter_v0"
            r["reveal_gap_m"], r["src"] = "50", "reused_50m"
            out.append(r)
    return out


def cells(rows):
    c = collections.defaultdict(list)
    for r in rows:
        c[(r["net"], r["policy"], int(float(r["reveal_gap_m"])))].append(r)
    return c


def _m(v, col, d=2):
    xs = [num(r.get(col)) for r in v]
    xs = [x for x in xs if x is not None]
    return fm(st.mean(xs), d) if xs else "-"


def _rung(v, ph):
    """Rungs used in a phase, summed over episodes: name (share of frames)."""
    cnt = collections.Counter()
    for r in v:
        for part in (r.get("rungs_" + ph) or "").split(";"):
            if ":" in part:
                name, n = part.rsplit(":", 1)
                cnt[name] += int(num(n) or 0)
    tot = sum(cnt.values())
    return ", ".join("%s %d%%" % (k, round(100 * n / tot)) for k, n in cnt.most_common(2)) if tot else "-"


def figure(c, path):
    sr = _sweep_report()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"arbiter": "#0072B2", "arbiter_v0": "#56B4E9", "always_edge": "#D55E00", "always_device": "#009E73", "static_phase": "#CC79A7"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, net in zip(axs, NETS):
        for i, p in enumerate(POLS):
            pts = []
            for g in GAPS:
                v = c.get((net, p, g), [])
                if v:
                    k = sum(int(float(r["collided"])) for r in v)
                    lo, hi = sr.wilson(k, len(v))
                    pts.append((g + (i - 2) * 0.4, k / len(v), lo, hi))
            if pts:
                ax.errorbar([a[0] for a in pts], [a[1] for a in pts], yerr=[[a[1] - a[2] for a in pts], [a[3] - a[1] for a in pts]],
                            marker="o", ms=4, lw=1.2, capsize=2, color=cols[p], label=p)
        ax.set_title(net)
        ax.set_xlabel("reveal gap (m)")
        ax.set_xticks(GAPS)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("collision probability (Wilson 95%)")
    axs[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def build(res=SD_RES, figdir=FIGDIR, fig=True):
    rows = load_rows(res)
    if not rows:
        return "## SD reveal-gap sweep\n\nnot run yet (no summary.csv under %s)\n" % res
    sr = _sweep_report()
    c = cells(rows)
    sweep_n = sum(1 for r in rows if r["src"] == "sweep")
    L = ["## SD reveal-gap sweep (arbiter vs fixed placements)\n",
         "Progress: %d/%d sweep episodes done (+%d reused 50 m episodes from the earlier batches, old arbiter shown as arbiter_v0). Cells: policy x gap x network; empty cells = not run yet.\n" % (
             sweep_n, TOTAL, len(rows) - sweep_n)]
    hdr = ["net", "policy"] + ["%d m" % g for g in GAPS]
    t1 = []
    for net in NETS:
        for p in POLS:
            r = [net, p]
            for g in GAPS:
                v = c.get((net, p, g), [])
                if not v:
                    r.append("not run yet")
                    continue
                k = sum(int(float(x["collided"])) for x in v)
                lo, hi = sr.wilson(k, len(v))
                r.append("%d/%d (%.2f-%.2f)" % (k, len(v), lo, hi))
            t1.append(r)
    L += ["### Collisions k/n (Wilson 95% interval) per reveal gap\n", table(hdr, t1), "", NARR + " who wins at which gap; where intervals overlap.\n"]
    t2 = []
    for net in NETS:
        for p in POLS:
            for g in GAPS:
                v = c.get((net, p, g), [])
                if v:
                    t2.append([net, p, g, len(v), _m(v, "min_gap_obstacle_m"), _m(v, "min_ttc_obstacle_s"),
                               _m([x for x in v if x.get("collided") in ("1", "1.0")], "impact_speed_mps"), _m(v, "n_switches", 1), _m(v, "switch_ms_total", 0),
                               _rung(v, "FOLLOW"), _rung(v, "EMERGENCY"), _rung(v, "SURVEIL")])
    L += ["### Margins, switch cost and rung per phase\n",
          table(["net", "policy", "gap m", "n", "mean min gap m", "mean min TTC s", "impact m/s (collided runs)", "switches", "switch ms", "FOLLOW rung", "EMERGENCY rung", "SURVEIL rung"], t2),
          "", NARR + " switch cost versus margin; which rung the arbiter picks in EMERGENCY.\n"]
    if fig and c:
        p = os.path.join(figdir, "sd_collision.png")
        figure(c, p)
        L.append("![SD collision probability vs reveal gap](morning_report_figs/sd_collision.png)\n")
    return "\n".join(L)


if __name__ == "__main__":
    print(build())
