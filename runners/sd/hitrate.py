"""Hit rate vs obstacle distance per (rung, placement) from the per-tick logs of SD episodes (hypothesis check: yolo11m@Orin triggers later than
yolo11x@edge because of a lower per-frame hit rate at range).

Per tick of an SD episode ticks.csv: `hazard_hit` = the served frame had a positive detection (vehicle/person class, conf > 0.3) with its box
centre in the ROI x 300..500 px; `gap_obstacle_m` = true bumper gap to the obstacle; `rung`/`placement`; `action` = infer (a frame was served this
tick). The obstacle is the only vehicle in the ROI after the leader is gone, so a hit counts as a true hit (no IoU vs the projected GT box: SD
episodes do not log a GT box; the SB profiling protocol with IoU>=0.3 is the stricter test, see sd_hitrate.md for the SB comparison).
Only ticks in stage cruise/brake with the obstacle revealed, before the brake fired, are used (the frames the trigger can still count).
    python -m runners.sd.hitrate DIR [DIR ...] --out results/summaries/sd_hitrate
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import statistics as st

BINS = [(0, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 80)]


def episodes(dirs):
    for d in dirs:
        for ep in sorted(glob.glob(os.path.join(d, "SD_*"))):
            if os.path.exists(os.path.join(ep, "ticks.csv")) and os.path.exists(os.path.join(ep, "events.json")):
                yield ep


def load_ep(ep):
    ticks = list(csv.DictReader(open(os.path.join(ep, "ticks.csv"))))
    ev = json.load(open(os.path.join(ep, "events.json")))
    meta = json.load(open(os.path.join(ep, "run_meta.json"))) if os.path.exists(os.path.join(ep, "run_meta.json")) else {}
    return ticks, ev, meta


def frames(ticks):
    """(gap, hit, rung@placement, t, speed) for served frames before the brake, with the obstacle revealed."""
    out = []
    for r in ticks:
        if r["stage"] not in ("cruise",) or r["action"] != "infer" or r["gap_obstacle_m"] in ("", None) or r["triggered"] == "1":
            continue
        out.append((float(r["gap_obstacle_m"]), int(r["hazard_hit"]), "%s@%s" % (r["rung"], r["placement"]), float(r["sim_time"]), float(r["ego_speed"])))
    return out


def fisher_p(a, b, c, d):
    """Two-sided Fisher exact p for the 2x2 table [[a, b], [c, d]] (hits/misses of two choices)."""
    n1, n2, k = a + b, c + d, a + c
    tot = n1 + n2

    def pr(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(tot, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(n1, k) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def analyse(dirs):
    """Per rung@placement: discrete hit hazard by served-frame index after the reveal and by distance bin, second-hit probability, and
    per-episode first-hit / trigger distances. Frame 0 (the first served frame after the obstacle appears) is the frame captured before the
    spawn: it never contains the obstacle (checked: 0 hits in every episode) and is dropped. A frame is `at risk` until the first hit
    (hazard = hits / at-risk frames), the only conditioning that does not depend on the trigger having fired; plain per-frame rates over
    pre-trigger frames would be biased low for the rung that triggers first."""
    idx_h = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))      # choice -> frame index -> [hits, at risk]
    bin_h = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))      # choice -> bin -> [hits, at risk]
    second = collections.defaultdict(lambda: [0, 0])                                      # P(next frame also a hit | a hit)
    per_ep = collections.defaultdict(list)
    zero_first = [0, 0]
    for ep in episodes(dirs):
        ticks, ev, meta = load_ep(ep)
        cr, done = [], False
        for r in ticks:                         # from the first tick with the obstacle through the trigger tick (logged with stage brake)
            if r["stage"] not in ("cruise", "brake") or r["gap_obstacle_m"] in ("", None) or done:
                continue
            if r["action"] == "infer":
                cr.append(r)
            if r["triggered"] == "1":
                done = True
        if len(cr) < 3:
            continue
        zero_first[0] += int(cr[0]["hazard_hit"])
        zero_first[1] += 1
        sv = cr[1:]
        ch = collections.Counter("%s@%s" % (r["rung"], r["placement"]) for r in sv).most_common(1)[0][0]
        first = None
        for j, r in enumerate(sv):
            g, h = float(r["gap_obstacle_m"]), int(r["hazard_hit"])
            if first is None:
                idx_h[ch][min(j + 1, 5)][0] += h
                idx_h[ch][min(j + 1, 5)][1] += 1
                for lo, hi in BINS:
                    if lo <= g < hi:
                        bin_h[ch][(lo, hi)][0] += h
                        bin_h[ch][(lo, hi)][1] += 1
                if h:
                    first = (j, g)
                    if j + 1 < len(sv):
                        second[ch][0] += int(sv[j + 1]["hazard_hit"])
                        second[ch][1] += 1
        tr = ev.get("trigger")
        ts = [float(r["sim_time"]) for r in sv]
        iv = [b - a for a, b in zip(ts, ts[1:]) if 0 < b - a < 1.0]
        per_ep[ch].append({"ep": os.path.basename(ep), "reveal": meta.get("reveal_gap_m"), "first_hit_m": first[1] if first else None,
                           "first_hit_idx": first[0] + 1 if first else None, "trigger_gap_m": tr["gap_obstacle_m"] if tr else None,
                           "n_frames": len(sv), "interval_s": st.median(iv) if iv else None})
    return idx_h, bin_h, second, per_ep, zero_first


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="results/summaries/sd_hitrate")
    a = ap.parse_args(argv)
    idx_h, bin_h, second, per_ep, zero_first = analyse(a.dirs)
    hit = bin_h
    choices = sorted(per_ep)
    cell = lambda k, n: "%.2f (%d/%d, %.2f-%.2f)" % ((k / n, k, n) + wilson(k, n)) if n else "-"
    L = ["Frame 0 after the reveal (captured before the spawn): %d hits in %d episodes." % tuple(zero_first), "",
         "Hit hazard by served-frame index after the reveal (frame 1 = first frame that can show the obstacle; hits / frames still without a hit, Wilson 95%):", "",
         "| choice | frame 1 | frame 2 | frame 3 | frame 4 | frame 5+ | P(next frame hit given a hit) |", "|---|---|---|---|---|---|---|"]
    for ch in choices:
        L.append("| %s | %s | %s |" % (ch, " | ".join(cell(*idx_h[ch][j]) for j in range(1, 6)), cell(*second[ch])))
    L += ["", "Hit hazard by obstacle distance (bumper gap at the frame):", "", "| choice | " + " | ".join("%d-%d m" % b for b in BINS) + " |",
          "|---|" + "---|" * len(BINS)]
    for ch in choices:
        L.append("| %s | %s |" % (ch, " | ".join(cell(*bin_h[ch][b]) for b in BINS)))
    L += ["", "| choice | episodes | mean first-hit distance m | mean frames to first hit | mean trigger distance m | first-hit minus trigger m | median frame interval s |",
          "|---|---|---|---|---|---|---|"]
    for ch in choices:
        v = per_ep[ch]
        fh = [x["first_hit_m"] for x in v if x["first_hit_m"] is not None]
        fi = [x["first_hit_idx"] for x in v if x["first_hit_idx"] is not None]
        tg = [x["trigger_gap_m"] for x in v if x["trigger_gap_m"] is not None]
        iv = [x["interval_s"] for x in v if x["interval_s"]]
        L.append("| %s | %d | %.1f | %.2f | %.1f | %.1f | %.3f |" % (ch, len(v), st.mean(fh) if fh else float("nan"), st.mean(fi) if fi else float("nan"),
                                                                  st.mean(tg) if tg else float("nan"),
                                                                  (st.mean(fh) - st.mean(tg)) if fh and tg else float("nan"), st.mean(iv) if iv else float("nan")))
    # decomposition of the reveal -> trigger time: the trigger needs the first hit (frame f after the blank frame 0) and the next frame also a hit
    # (k=2), so it fires on frame f+1: lag = (f + 1) * interval (+ the blank frame 0 interval, equal for all choices).
    from runners.sd.scoring import emergency_scores
    L += ["", "Decomposition of the reveal-to-trigger time (mean over episodes): lag = (frames to first hit + 1) x frame interval", "",
          "| choice | frames to first hit f | interval I s | (f+1) x I s | measured time to brake s |", "|---|---|---|---|---|"]
    ttb = collections.defaultdict(list)
    for ep in episodes(a.dirs):
        ticks, ev, meta = load_ep(ep)
        cr = [r for r in ticks if r["stage"] in ("cruise", "brake") and r["gap_obstacle_m"] not in ("", None) and r["action"] == "infer"]
        if not cr:
            continue
        ch = collections.Counter("%s@%s" % (r["rung"], r["placement"]) for r in cr).most_common(1)[0][0]
        v = emergency_scores(ticks, ev.get("trigger"), meta.get("reveal_gap_m"))["time_to_brake_s"]
        if v is not None:
            ttb[ch].append(v)
    for ch in choices:
        v = per_ep[ch]
        f_ = st.mean(x["first_hit_idx"] for x in v if x["first_hit_idx"] is not None)
        i_ = st.mean(x["interval_s"] for x in v if x["interval_s"])
        L.append("| %s | %.2f | %.3f | %.3f | %.3f (n=%d) |" % (ch, f_, i_, (f_ + 1) * i_, st.mean(ttb[ch]) if ttb[ch] else float("nan"), len(ttb[ch])))
    a1, b1 = idx_h["yolo11m@device_orin"][1][0], idx_h["yolo11m@device_orin"][1][1] - idx_h["yolo11m@device_orin"][1][0]
    c1, d1 = idx_h["yolo11x@edge_a6000"][1][0], idx_h["yolo11x@edge_a6000"][1][1] - idx_h["yolo11x@edge_a6000"][1][0]
    L += ["", "Frame-1 hit hazard, yolo11m@Orin %d/%d vs yolo11x@edge %d/%d: Fisher exact p = %.2f." % (a1, a1 + b1, c1, c1 + d1, fisher_p(a1, b1, c1, d1))]
    print("\n".join(L))
    open(a.out + "_table.md", "w").write("\n".join(L) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
        for i, ch in enumerate(choices):
            xs, ys, lo, hi = [], [], [], []
            for b in BINS:
                k, n = bin_h[ch][b]
                if n:
                    p = k / n
                    l, h = wilson(k, n)
                    xs.append((b[0] + b[1]) / 2)
                    ys.append(p)
                    lo.append(p - l)
                    hi.append(h - p)
            ax.errorbar([x + (i - len(choices) / 2) * 0.8 for x in xs], ys, yerr=[lo, hi], marker="o", ms=4, capsize=2, label=ch, color=cols[i % 5])
        ax.set_xlabel("bumper gap to the obstacle (m)")
        ax.set_ylabel("hit hazard per frame (frames without a hit yet)")
        ax.set_ylim(-0.05, 1.05)
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=150)
    except Exception as e:
        print("figure failed:", e)
    return hit, per_ep


if __name__ == "__main__":
    main()
