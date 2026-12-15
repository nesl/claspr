"""Per-run and aggregate statistics for Class C runs.

  python -m analysis.sc_postprocess run results/SC/<run_id>      -> writes summary.json in the run dir
  python -m analysis.sc_postprocess all results/SC               -> summary of every run + groups (CSV + markdown)
"""
import csv
import glob
import json
import math
import os
import statistics as st
import sys

TARGET_GAP = 15.0


def fnum(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return float("nan")


def clean(xs):
    return [x for x in xs if x is not None and not math.isnan(x)]


def pct(xs, q):
    xs = sorted(clean(xs))
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(xs):
    xs = clean(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def summarize(run_dir):
    ticks = [r for r in read_csv(os.path.join(run_dir, "ticks.csv")) if r["phase"] == "run"]
    frames = read_csv(os.path.join(run_dir, "frames.csv"))
    ev = json.load(open(os.path.join(run_dir, "events.json")))
    meta = json.load(open(os.path.join(run_dir, "run_meta.json")))
    n = len(ticks)
    s = {"run_dir": run_dir, "run_id": meta["run_id"], "tier": meta["tier"], "emulated": meta["emulated"], "seed": meta["seed"],
         "tracker": meta["config"]["tracker"], "controller": meta["config"]["controller"],
         "detector": os.path.basename(meta["config"]["detector_weights"]).replace(".pt", ""),
         "perception": meta["config"]["perception"], "control": meta["config"]["control"],
         "leader_speed": meta["config"].get("leader_speed", 15), "stop_for_vehicles": meta["params"].get("stop_for_vehicles"),
         "n_ticks": n, "end_reason": (ev.get("end") or {}).get("reason"), "duration_s": (ev.get("end") or {}).get("t_rel"),
         "error": ev.get("error")}
    if n < 5:
        return s
    t = [fnum(r["t_rel"]) for r in ticks]
    bg = [fnum(r["bumper_gap"]) for r in ticks]
    cc = [fnum(r["actual_distance"]) for r in ticks]
    k = max(1, n // 4)
    s["bumper_gap_mean"] = mean(bg)
    s["bumper_gap_settled_mean"] = mean(bg[-k:])
    s["bumper_gap_min"] = min(clean(bg)) if clean(bg) else float("nan")
    s["gap_c2c_mean"] = mean(cc)
    s["gap_c2c_settled_mean"] = mean(cc[-k:])
    s["gap_c2c_min"] = min(clean(cc)) if clean(cc) else float("nan")
    # deviation from the 15 m reference (Ch3's 'error' was NOT this)
    s["gap_err_bumper_settled_mean"] = s["bumper_gap_settled_mean"] - TARGET_GAP
    s["gap_err_bumper_abs_mean"] = mean([abs(x - TARGET_GAP) for x in bg])
    s["gap_err_c2c_settled_mean"] = s["gap_c2c_settled_mean"] - TARGET_GAP
    j = [abs(fnum(r["ego_jerk"])) for r in ticks]
    jf = [abs(fnum(r["ego_jerk_fd"])) for r in ticks]
    s["jerk_mean_abs"], s["jerk_max_abs"] = mean(j), max(clean(j)) if clean(j) else float("nan")
    s["jerk_fd_mean_abs"], s["jerk_fd_max_abs"] = mean(jf), max(clean(jf)) if clean(jf) else float("nan")
    s["ego_speed_mean"] = mean([fnum(r["ego_speed"]) for r in ticks])
    s["ego_speed_max"] = max(clean([fnum(r["ego_speed"]) for r in ticks]))
    s["ego_speed_settled_mean"] = mean([fnum(r["ego_speed"]) for r in ticks][-k:])
    s["tgt_speed_mean"] = mean([fnum(r["tgt_speed"]) for r in ticks])
    legacy = [fnum(r["ctrl_rate_legacy"]) for r in ticks]
    lma = [fnum(r["ctrl_rate_legacy_ma15"]) for r in ticks]
    s["ctrl_rate_legacy_mean"] = mean(legacy)
    s["ctrl_rate_legacy_ma15_mean"] = mean(lma)
    s["ctrl_rate_legacy_ma15_max"] = max(clean(lma)) if clean(lma) else float("nan")
    # deadlines
    s["deadline_misses"] = sum(int(r["deadline_miss"]) for r in ticks)
    s["deadline_miss_frac"] = s["deadline_misses"] / n
    s["tick_dur_ms_p50"] = pct([fnum(r["tick_dur_ms"]) for r in ticks], 50)
    s["tick_dur_ms_p99"] = pct([fnum(r["tick_dur_ms"]) for r in ticks], 99)
    s["tick_late_ms_p99"] = pct([fnum(r["tick_late_ms"]) for r in ticks], 99)
    ss = ev.get("sim_stats") or {}
    s["sim_over_wall"] = ss.get("ratio_sim_over_wall_run")
    # perception
    pe = [fnum(r["perception_error"]) for r in frames]
    pe = clean(pe)
    s["frames_processed"] = len(frames)
    s["frames_with_perception"] = len(pe)
    s["frame_rate_hz"] = len(frames) / max(1e-6, (fnum(frames[-1]["capture_sim_time"]) - fnum(frames[0]["capture_sim_time"]))) if len(frames) > 1 else float("nan")
    # error against the leader's rear surface along the ego heading (what a depth image actually measures)
    bg_by_frame = {r["frame_id"]: fnum(r["bumper_gap"]) for r in read_csv(os.path.join(run_dir, "ticks.csv"))}
    ex = (meta.get("ego_extent") or [2.4])[0]
    pes = []
    for r in frames:
        pdv = fnum(r["perceived_distance"])
        b = bg_by_frame.get(r["frame_id"], float("nan"))
        if not math.isnan(pdv) and not math.isnan(b):
            pes.append(pdv - (b + ex))
    if pes:
        s["perc_err_surface_mean"] = mean(pes)
        s["perc_err_surface_abs_mean"] = mean([abs(x) for x in pes])
    if pe:
        s["perc_err_mean"] = mean(pe)             # perceived minus true centre-to-centre distance
        s["perc_err_abs_mean"] = mean([abs(x) for x in pe])
        s["perc_err_median"] = pct(pe, 50)
        s["perc_err_p95_abs"] = pct([abs(x) for x in pe], 95)
        s["perc_err_std"] = st.pstdev(pe)
    # latency
    s["infer_ms_p50"] = pct([fnum(r["infer_latency_ms"]) for r in frames], 50)
    s["infer_ms_p90"] = pct([fnum(r["infer_latency_ms"]) for r in frames], 90)
    s["infer_raw_ms_p50"] = pct([fnum(r["infer_raw_ms"]) for r in frames], 50)
    s["rtt_ms_p50"] = pct([fnum(r["rtt_ms"]) for r in frames], 50)
    s["rtt_ms_p90"] = pct([fnum(r["rtt_ms"]) for r in frames], 90)
    s["rtt_ms_max"] = max(clean([fnum(r["rtt_ms"]) for r in frames]))
    age = [fnum(r["pipeline_age_ms"]) for r in frames]
    s["pipeline_age_ms_p50"] = pct(age, 50)
    s["pipeline_age_ms_p90"] = pct(age, 90)
    s["pipeline_age_ms_max"] = max(clean(age)) if clean(age) else float("nan")
    fd = ev.get("first_detection") or {}
    s["first_detection_actual_distance"] = fd.get("actual_distance")
    s["first_detection_t_rel_s"] = None
    json.dump(s, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
    return s


GROUP_KEYS = ["leader_speed", "stop_for_vehicles", "detector", "tracker", "controller", "perception", "control"]
METRICS = ["n_ticks", "duration_s", "bumper_gap_settled_mean", "gap_c2c_settled_mean", "gap_c2c_min", "gap_err_bumper_settled_mean",
           "gap_err_bumper_abs_mean", "jerk_mean_abs", "jerk_max_abs", "perc_err_mean", "perc_err_abs_mean", "perc_err_surface_abs_mean", "ctrl_rate_legacy_ma15_mean",
           "infer_ms_p50", "rtt_ms_p50", "pipeline_age_ms_p50", "pipeline_age_ms_p90", "deadline_miss_frac", "sim_over_wall",
           "frame_rate_hz", "ego_speed_mean"]


def aggregate(runs):
    groups = {}
    for r in runs:
        groups.setdefault(tuple(r.get(k) for k in GROUP_KEYS), []).append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        g = dict(zip(GROUP_KEYS, key))
        g["reps"] = len(rs)
        for m in METRICS:
            vals = clean([fnum(r.get(m)) for r in rs])
            g[m] = mean(vals)
            g[m + "_sd"] = st.pstdev(vals) if len(vals) > 1 else float("nan")
        out.append(g)
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        print(json.dumps(summarize(sys.argv[2]), indent=1))
    else:
        root = sys.argv[2]
        runs = []
        for d in sorted(glob.glob(os.path.join(root, "*", "run_meta.json"))):
            rd = os.path.dirname(d)
            if os.path.basename(rd).startswith("_"):
                continue
            try:
                runs.append(summarize(rd))
            except Exception as e:  # noqa
                print("skip", rd, e, file=sys.stderr)
        with open(os.path.join(root, "all_runs_summary.csv"), "w", newline="") as f:
            keys = sorted({k for r in runs for k in r})
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in runs:
                w.writerow(r)
        agg = aggregate(runs)
        with open(os.path.join(root, "groups_summary.csv"), "w", newline="") as f:
            if agg:
                w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
                w.writeheader()
                for g in agg:
                    w.writerow(g)
        print(len(runs), "runs,", len(agg), "groups")


if __name__ == "__main__":
    main()
