"""SC_harsh section: SC_stress with a closer leader (15 m start, ego law 7.5 m + 0.75 s) and a harder brake (-9 m/s^2).
Reads results/SC/sh_* of the sch worktree (per-run summaries via analysis.sc2_postprocess.summarize, read-only), writes nothing unless main() is used:
`python -m analysis.morning_report.sec_harsh` writes results/summaries/sc_harsh.md and sc_harsh_runs.csv / sc_harsh.csv."""
import csv
import glob
import json
import math
import os
import sys

from analysis.morning_report.common_a import NARR, WT, fm, num, table
from analysis.morning_report.sec_stress import RUNGS, NETS, EXPECTED_REPS

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SC_RES = os.path.join(WT, "sch", "results", "SC")
STRESS_RES = os.path.join(WT, "cc", "results", "SC")


def brake_reaction(rd, s=None):
    """(seconds from the leader hard-brake start to the first ego tick with brake > 0.1, ego already braking at that start?)."""
    ev = json.load(open(os.path.join(rd, "events.json")))
    t0 = next((p["sim_time"] for p in ev.get("phases", []) if p["phase"] == "hardbrake"), None)
    if t0 is None:
        return float("nan"), False
    rows = [r for r in csv.DictReader(open(os.path.join(rd, "ticks.csv"))) if r["phase"] == "run" and float(r["sim_time"]) >= t0 - 0.05]
    pre = bool(rows) and float(rows[0]["brake"] or 0) > 0.1
    for r in rows:
        if float(r["brake"] or 0) > 0.1:
            return float(r["sim_time"]) - t0, pre
    return float("nan"), pre


def run_rows(sc_res, pattern):
    sys.path.insert(0, REPO)
    from analysis.sc2_postprocess import summarize
    out = []
    for rd in sorted(glob.glob(os.path.join(sc_res, pattern))):
        if os.path.exists(os.path.join(rd, "suspect_orin_0944")):
            continue
        try:
            if not (os.path.exists(os.path.join(rd, "run_meta.json")) and os.path.exists(os.path.join(rd, "ticks.csv"))):
                continue
            s = summarize(rd)
            if s.get("gap_err_rms") is None:
                continue
            s["brake_reaction_s"], s["braking_at_start"] = brake_reaction(rd)
            out.append(s)
        except Exception:
            pass
    return out


def agg(runs):
    def vals(k, drop_inf=True):
        v = [num(r.get(k)) for r in runs]
        return [x for x in v if x is not None and not math.isnan(x) and not (drop_inf and math.isinf(x))]
    def mn(k):
        v = vals(k)
        return sum(v) / len(v) if v else float("nan")
    def lo(k):
        v = vals(k)
        return min(v) if v else float("nan")
    return {"reps": len(runs), "collisions": sum(int(r["collision"]) for r in runs), "gap_err_rms": mn("gap_err_rms"), "bumper_gap_min_mean": mn("bumper_gap_min"),
            "bumper_gap_min_worst": lo("bumper_gap_min"), "ttc_min": lo("ttc_min"), "hb_recall": mn("hb_recall"), "brake_reaction_s": mn("brake_reaction_s"),
            "frame_rate_hz": mn("frame_rate_hz"), "lat_age_p50": mn("lat_age_p50"), "lat_age_p90": mn("lat_age_p90")}


def cells(runs):
    d = {}
    for r in runs:
        d.setdefault((r.get("rung"), r["network"]), []).append(r)
    return {k: agg(v) for k, v in d.items()}


def build(sc_res=SC_RES, stress_res=STRESS_RES, runs=None, stress_runs=None):
    return build_full(sc_res, stress_res, runs, stress_runs)[0]


def suspects(sc_res):
    return [os.path.basename(os.path.dirname(f)) for f in sorted(glob.glob(os.path.join(sc_res, "sh_*", "suspect_orin_0944")))]


def build_full(sc_res=SC_RES, stress_res=STRESS_RES, runs=None, stress_runs=None):
    runs = run_rows(sc_res, "sh_*") if runs is None else runs
    st = cells(run_rows(stress_res, "st_*") if stress_runs is None else stress_runs)
    by = cells(runs)
    L = ["## SC_harsh (closer leader, harder brake; same rungs and networks as SC_stress)\n",
         "Scenario `configs/scenarios/SC_harsh.yaml`: leader starts 15 m ahead (stress: 30 m), ego headway law d0 7.5 m + 0.75 s * v (stress: 15 m + 1.5 s * v), leader hard brake 10 -> 0 m/s at -9 m/s^2 (stress: -6). "
         "Rest identical (profile, PID + coast, remote detector rungs, networks on the detector link). In SC_stress no cell collided and min gap was about 17 m; harsh halves the margin and shortens the leader stop distance from 8.3 m to 5.6 m.\n",
         "Progress: %d runs done of %d planned; collisions = runs with bumper gap < 0 (the kinematic leader has physics off, so the ego passes through it; later phases of a collided run are not meaningful); "
         "SUSPECT Orin runs (Orin disk/IO contention 09:31-10:15 or started after 09:44 on 12-16; excluded from the table, kept on disk, being redone): %s.\n"
         "min gap shown as mean over reps / worst rep; min TTC = lowest of the reps; brake reaction = time from leader brake start to the first ego tick with brake > 0.1 (mean).\n" % (
             sum(c["reps"] for c in by.values()), len(RUNGS) * len(NETS) * EXPECTED_REPS, ", ".join(suspects(sc_res)) or "none")]
    t = []
    for rg in RUNGS:
        for net in NETS:
            c = by.get((rg, net))
            s = st.get((rg, net))
            if not c:
                t.append([rg, net, 0, "not run yet"] + ["-"] * 8)
                continue
            t.append([rg, net, c["reps"], fm(c["gap_err_rms"]), "%s / %s" % (fm(c["bumper_gap_min_mean"]), fm(c["bumper_gap_min_worst"])), c["collisions"], fm(c["ttc_min"]),
                      fm(c["hb_recall"], 2), fm(c["brake_reaction_s"], 2), "%s / %s" % (fm(c["lat_age_p50"], 0), fm(c["lat_age_p90"], 0)),
                      fm(s["bumper_gap_min_mean"]) if s else "-", s["collisions"] if s else "-"])
    L += [table(["rung", "net", "n", "gap RMS m", "min gap m (mean / worst)", "collisions (runs)", "min TTC s", "hard-brake recall", "brake reaction s", "total age p50 / p90 ms",
                 "stress min gap m", "stress collisions"], t), "", NARR + " does the harsh variant separate the rungs: where do collisions begin, and what does the network add.\n"]
    return "\n".join(L), runs


def main():
    md, runs = build_full()
    out = os.path.join(REPO, "results", "summaries")
    open(os.path.join(out, "sc_harsh.md"), "w").write("# SC_harsh results\n\n" + md + "\n")
    keys = ["run_id", "rung", "network", "seed", "collision", "bumper_gap_min", "ttc_min", "gap_err_rms", "hb_recall", "hb_longest_miss_frames", "brake_reaction_s", "braking_at_start",
            "lat_age_p50", "lat_age_p90", "frame_rate_hz", "jerk_filt_mean_abs"]
    with open(os.path.join(out, "sc_harsh_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)
    rows = [dict(rung=k[0], network=k[1], **v) for k, v in sorted(cells(runs).items(), key=lambda kv: (RUNGS.index(kv[0][0]) if kv[0][0] in RUNGS else 99, NETS.index(kv[0][1])))]
    if rows:
        with open(os.path.join(out, "sc_harsh.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(len(runs), "runs")


if __name__ == "__main__":
    main()
