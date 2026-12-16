"""Controller section: v3 (brake-and-stop fallback, no integral) vs v4 (coast fallback + gap integral); dropout-injection sweep old vs new default."""
import collections
import csv
import glob
import json
import os
import sys

from analysis.morning_report.common_a import NARR, WT, fm, mean, num, table

SC_RES = os.path.join(WT, "cc", "results", "SC")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DROP_CSV = os.path.join(REPO, "results", "summaries", "appendix_orin640", "dropout_sweep.csv")
RECOVER_RMS = 10.0     # a run with gap RMS above this counts as "did not recover" (old failures: 38-91 m, ok runs: 3.6-5.0 m)


def load_summary(rd):
    sj = os.path.join(rd, "summary.json")
    if os.path.exists(sj):
        return json.load(open(sj))
    if os.path.exists(os.path.join(rd, "ticks.csv")) and os.path.exists(os.path.join(rd, "events.json")):
        sys.path.insert(0, REPO)
        from analysis.sc2_postprocess import summarize
        try:
            return summarize(rd)
        except Exception:
            return None
    return None


def runs(prefix, sc_res=SC_RES):
    out = []
    for rd in sorted(glob.glob(os.path.join(sc_res, prefix + "_r[0-9]*"))):
        s = load_summary(rd)
        if s and num(s.get("gap_err_rms")) is not None:
            out.append(s)
    return out


def _row(label, rs):
    g = lambda k: mean([num(r.get(k)) for r in rs])
    return [label, len(rs), fm(g("gap_err_rms")), fm(g("gap_err_hold_low_mean")), fm(g("gap_err_cruise_mean")), fm(g("jerk_filt_mean_abs")),
            fm(g("bumper_gap_min")), sum(int(num(r.get("collision")) or 0) for r in rs)]


def build(sc_res=SC_RES, drop_csv=DROP_CSV):
    L = ["## Controller: fallback + gap integral (v3 -> v4)\n",
         "v3 = Ch3 brake-and-stop fallback, no integral term; v4 = coast-with-prediction fallback (hold leader's last speed up to 2 s, then gentle decel) + gap integral with anti-windup. "
         "Same scenario/profile leader, PID, SORT, no network. Offsets are mean gap error (true gap minus desired) in the 5 m/s hold phase and the 10 m/s cruise phase.\n"]
    t = []
    for pl in ("dd", "cc"):
        for ver in ("v3", "v4"):
            rs = runs("%s_pid_%s_none_sort" % (ver, pl), sc_res)
            t.append(_row("%s %s" % (ver, pl), rs) if rs else ["%s %s" % (ver, pl), 0, "not run yet"] + ["-"] * 5)
    L += [table(["cell", "n", "gap RMS m", "5 m/s offset m", "10 m/s offset m", "filt jerk mean", "min gap m", "collisions"], t), "",
          NARR + " did the integral remove the 5 m/s offset; jerk cost; placement dd vs cc.\n"]
    # dropout sweep
    L.append("### Dropout injection (detector output dropped for a burst at t=7 s, placement dd, no network)\n")
    t2 = []
    old = collections.defaultdict(list)
    if os.path.exists(drop_csv):
        for r in csv.DictReader(open(drop_csv)):
            old[r["burst_s"]].append(r)
    for b in sorted(old, key=float):
        rs = old[b]
        rec = sum(1 for r in rs if (num(r["gap_err_rms"]) or 0) < RECOVER_RMS)
        t2.append(["old default (brake-and-stop)", b, len(rs), "%d/%d" % (rec, len(rs)), fm(mean([num(r["gap_err_rms"]) for r in rs])), fm(mean([num(r["min_gap"]) for r in rs]))])
    for lab, pre in (("new default (coast), burst 0 s", "v4chk_pid_dd_none_sort"), ("new default (coast)", "v4chk_pid_dd_none_drop1_sort"), ("new default (coast)", "v4chk_pid_dd_none_drop2_sort")):
        rs = runs(pre, sc_res)
        b = "0" if "drop" not in pre else pre.split("drop")[1].split("_")[0]
        if rs:
            rec = sum(1 for r in rs if (num(r["gap_err_rms"]) or 0) < RECOVER_RMS)
            t2.append([lab, b, len(rs), "%d/%d" % (rec, len(rs)), fm(mean([num(r["gap_err_rms"]) for r in rs])), fm(mean([num(r["bumper_gap_min"]) for r in rs]))])
        elif "drop" in pre:
            t2.append([lab, b, 0, "not run yet", "-", "-"])
    L += [table(["controller", "burst s", "n", "recovered (gap RMS < %g m)" % RECOVER_RMS, "gap RMS m", "min gap m"], t2), "",
          NARR + " do 1 s and 2 s bursts now recover; where does 3 s stand (not re-run under v4).\n"]
    return "\n".join(L)


if __name__ == "__main__":
    print(build())
