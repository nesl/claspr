"""Class C v2 (headway gap controller, profile leader) per-run and aggregate statistics.

  python -m analysis.sc2_postprocess run results/SC/<run>      -> summary.json
  python -m analysis.sc2_postprocess all results/SC2           -> all_runs.csv, groups.csv
"""
import csv
import glob
import json
import math
import os
import statistics as st
import sys

from analysis.sc_postprocess import fnum, clean, pct, mean, read_csv


def sd(xs):
    xs = clean(xs)
    return st.pstdev(xs) if len(xs) > 1 else float("nan")


def rms(xs):
    xs = clean(xs)
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else float("nan")


def summarize(rd):
    ticks = [r for r in read_csv(os.path.join(rd, "ticks.csv")) if r["phase"] == "run"]
    frames = read_csv(os.path.join(rd, "frames.csv"))
    meta = json.load(open(os.path.join(rd, "run_meta.json")))
    ev = json.load(open(os.path.join(rd, "events.json")))
    c = meta["config"]
    s = {"run_dir": rd, "run_id": os.path.basename(rd), "version": os.path.basename(rd).split("_")[0] + "", "carla_gpu": meta.get("carla_gpu"), "placement": "%s/%s" % (c["perception"], c["control"]),
         "network": c.get("network", "none"), "controller": c["controller"], "tracker": c["tracker"],
         "seed": meta["seed"], "rung": c.get("rung"), "emulated": meta["emulated"], "n_ticks": len(ticks), "error": ev.get("error")}
    if len(ticks) < 20:
        return s
    t = [fnum(r["t_rel"]) for r in ticks]
    ge = [fnum(r["gap_err_true"]) for r in ticks]
    bg = [fnum(r["bumper_gap"]) for r in ticks]
    k = max(1, len(ticks) // 4)
    w = [x for tt, x in zip(t, ge) if tt >= 10.0]          # after the start-up transient
    s["gap_err_rms"] = rms(ge)
    s["gap_err_rms_after10s"] = rms(w)
    s["gap_err_mean_after10s"] = mean(w)
    s["gap_err_settled_mean"] = mean(ge[-k:])
    s["gap_err_settled_sd"] = sd(ge[-k:])
    s["gap_err_abs_max"] = max(abs(x) for x in clean(ge))
    s["bumper_gap_min"] = min(clean(bg))
    s["collision"] = int(s["bumper_gap_min"] < 0.0)
    s["bumper_gap_mean"] = mean(bg)
    import numpy as np
    from scipy.signal import butter, filtfilt
    dt = 0.1
    spd = np.array([fnum(r["ego_speed"]) for r in ticks])
    j_raw = np.array([fnum(r["ego_jerk"]) for r in ticks])          # from CARLA acceleration: noise-dominated
    a_api = np.array([fnum(r["ego_accel"]) for r in ticks])
    bb, aa = butter(2, 1.0 / (0.5 / dt))                             # 1 Hz low-pass
    j_filt = np.gradient(filtfilt(bb, aa, np.nan_to_num(a_api)), dt)
    a_fd = np.gradient(spd, dt)
    j_fd_raw = np.gradient(a_fd, dt)
    j_fd_filt = np.gradient(filtfilt(bb, aa, a_fd), dt)
    for nm, arr in (("raw", j_raw), ("filt", j_filt), ("fd_raw", j_fd_raw), ("fd_filt", j_fd_filt)):
        s["jerk_%s_mean_abs" % nm], s["jerk_%s_max_abs" % nm] = float(np.nanmean(np.abs(arr))), float(np.nanmax(np.abs(arr)))
    s["jerk_mean_abs"], s["jerk_max_abs"] = s["jerk_raw_mean_abs"], s["jerk_raw_max_abs"]
    # settled gap error per leader constant-speed phase (first 3 s of each phase dropped)
    st_ = [fnum(r["sim_time"]) for r in ticks]
    ph = {p_["phase"]: p_["sim_time"] for p_ in ev.get("phases", [])}
    order = [p_["phase"] for p_ in ev.get("phases", [])]
    for name in ("cruise", "hold_low", "stopped", "cruise2"):
        if name in ph:
            nxt = [ph[o] for o in order if ph[o] > ph[name]]
            t1 = min(nxt) if nxt else float("inf")
            w = [x for tt, x in zip(st_, ge) if ph[name] + 3.0 <= tt < t1]
            s["gap_err_%s_mean" % name], s["gap_err_%s_sd" % name], s["gap_err_%s_n" % name] = mean(w), sd(w), len(w)
    sp = [fnum(r["ego_speed"]) for r in ticks]
    s["ego_speed_mean"], s["ego_speed_max"] = mean(sp), max(clean(sp))
    # leader speed tracking vs commanded profile
    ls, lc = [fnum(r["tgt_speed"]) for r in ticks], [fnum(r["tgt_speed_cmd"]) for r in ticks]
    s["leader_speed_track_rmse"] = rms([a - b for a, b in zip(ls[3:], lc[3:]) if not (math.isnan(a) or math.isnan(b))])
    # time-to-collision (closing speed from the logged ego and leader speeds) and detection recall in the hard-brake window
    cl = np.array(spd) - np.array([fnum(r["tgt_speed"]) for r in ticks])
    bgv = np.array([fnum(r["bumper_gap"]) for r in ticks])
    ok_ = (cl > 0.1) & (bgv > 0)
    s["ttc_min"] = float(np.min(bgv[ok_] / cl[ok_])) if ok_.any() else float("inf")
    if "hardbrake" in ph:
        W = c.get("recall_window_s", 4.0)
        fr_ = [r for r in frames if ph["hardbrake"] <= fnum(r["capture_sim_time"]) < ph["hardbrake"] + W]
        def tp(r):
            pe = fnum(r["perception_error"]); return (not math.isnan(pe)) and abs(pe) < 6.0
        s["hb_frames"] = len(fr_)
        s["hb_recall"] = sum(1 for r in fr_ if tp(r)) / len(fr_) if fr_ else float("nan")
        allf = [r for r in frames if fnum(r["capture_sim_time"]) >= ph.get("cruise", 0)]
        s["recall_all"] = sum(1 for r in allf if tp(r)) / len(allf) if allf else float("nan")
        # hold-last gap between first loss and recovery inside the window: longest run of frames without a true detection
        run = best = 0
        for r in fr_:
            run = 0 if tp(r) else run + 1
            best = max(best, run)
        s["hb_longest_miss_frames"] = best
    lg = [fnum(r["ctrl_rate_legacy_ma15"]) for r in ticks]
    s["ctrl_rate_legacy_ma15_mean"] = mean(lg)
    s["deadline_miss_frac"] = sum(int(r["deadline_miss"]) for r in ticks) / len(ticks)
    ss = ev.get("sim_stats") or {}
    s["sim_over_wall"] = ss.get("ratio_sim_over_wall_run")
    # perception error (separate): perceived bumper gap minus true bumper gap at capture
    bgf = {r["frame_id"]: fnum(r["bumper_gap"]) for r in read_csv(os.path.join(rd, "ticks.csv"))}
    pe = []
    for r in frames:
        pg = fnum(r.get("perceived_gap"))
        b = bgf.get(r["frame_id"], float("nan"))
        if not math.isnan(pg) and not math.isnan(b):
            pe.append(pg - b)
    s["frames"] = len(frames)
    s["frames_with_perception"] = len(pe)
    s["perc_gap_err_mean"], s["perc_gap_err_abs_mean"] = mean(pe), mean([abs(x) for x in pe])
    s["perc_gap_err_p95_abs"] = pct([abs(x) for x in pe], 95)
    s["frame_rate_hz"] = len(frames) / max(1e-6, fnum(frames[-1]["capture_sim_time"]) - fnum(frames[0]["capture_sim_time"])) if len(frames) > 1 else float("nan")
    # latency breakdown (ms): per frame
    comp = {k: [] for k in ["cap2enc", "encode", "uplink_local", "net_up", "decode", "server_compute", "control", "net_down",
                            "downlink_local", "apply_wait", "age", "rtt", "infer", "cam_arrival", "cam_conv", "orin_rpc", "orin_net", "orin_infer"]}
    for r in frames:
        send, recv, dr, dp = (fnum(r["send_wall"]), fnum(r["recv_wall"]), fnum(r.get("dev_recv_wall")), fnum(r.get("dev_reply_wall")))
        nu, nd = fnum(r.get("net_up_ms")), fnum(r.get("net_down_ms"))
        nu = 0.0 if math.isnan(nu) else nu
        nd = 0.0 if math.isnan(nd) else nd
        comp["cap2enc"].append(fnum(r["capture_to_encode_ms"]))
        comp["encode"].append(fnum(r["encode_ms"]))
        comp["uplink_local"].append((dr - send) * 1000 - 0.0)
        comp["net_up"].append(nu)
        comp["net_down"].append(nd)
        comp["decode"].append(fnum(r["decode_ms"]))
        comp["control"].append(fnum(r["control_ms"]))
        on = fnum(r.get("orin_net_up_ms")) + fnum(r.get("orin_net_down_ms"))
        on = 0.0 if math.isnan(on) else on
        orr = fnum(r.get("orin_rtt_ms"))
        orr = 0.0 if math.isnan(orr) else orr
        comp["orin_net"].append(on)
        comp["orin_rpc"].append(orr)
        comp["orin_infer"].append(fnum(r.get("orin_infer_ms")))
        comp["cam_arrival"].append(fnum(r.get("cam_arrival_ms")))
        comp["cam_conv"].append(fnum(r.get("cam_conv_ms")))
        srv = (dp - dr) * 1000 - nu - nd - on - orr
        comp["server_compute"].append(srv - (fnum(r["decode_ms"]) if not math.isnan(fnum(r["decode_ms"])) else 0) - (fnum(r["control_ms"]) if not math.isnan(fnum(r["control_ms"])) else 0))
        comp["downlink_local"].append((recv - dp) * 1000)
        comp["apply_wait"].append((fnum(r["apply_wall"]) - recv) * 1000)
        comp["age"].append(fnum(r["pipeline_age_ms"]))
        comp["rtt"].append(fnum(r["rtt_ms"]))
        comp["infer"].append(fnum(r["infer_latency_ms"]))
    for key, v in comp.items():
        s["lat_%s_p50" % key] = pct(v, 50)
        s["lat_%s_p90" % key] = pct(v, 90)
    s["payload_kb_mean"] = mean([fnum(r["payload_kb"]) for r in frames])
    return s


GROUP = ["version", "placement", "network", "controller"]
METRICS = ["n_ticks", "gap_err_rms", "gap_err_rms_after10s", "gap_err_settled_mean", "gap_err_settled_sd", "gap_err_cruise_mean", "gap_err_cruise_sd", "gap_err_stopped_mean", "gap_err_stopped_sd", "gap_err_cruise2_mean", "gap_err_cruise2_sd", "ttc_min", "hb_recall", "recall_all", "hb_longest_miss_frames", "gap_err_hold_low_mean", "gap_err_hold_low_sd",
           "jerk_raw_mean_abs", "jerk_raw_max_abs", "jerk_filt_mean_abs", "jerk_filt_max_abs", "jerk_fd_raw_mean_abs", "jerk_fd_raw_max_abs", "jerk_fd_filt_mean_abs", "jerk_fd_filt_max_abs", "gap_err_abs_max",
           "bumper_gap_min", "collision", "jerk_mean_abs", "jerk_max_abs", "ego_speed_max", "leader_speed_track_rmse",
           "perc_gap_err_mean", "perc_gap_err_abs_mean", "ctrl_rate_legacy_ma15_mean", "frame_rate_hz", "deadline_miss_frac",
           "sim_over_wall", "payload_kb_mean"] + ["lat_%s_%s" % (k, q) for k in
          ["cap2enc", "encode", "uplink_local", "net_up", "decode", "server_compute", "control", "net_down", "downlink_local",
           "apply_wait", "age", "rtt", "infer", "cam_arrival", "cam_conv", "orin_rpc", "orin_net", "orin_infer"] for q in ("p50", "p90")]


def aggregate(runs):
    g = {}
    for r in runs:
        g.setdefault(tuple(r.get(k) for k in GROUP), []).append(r)
    out = []
    for key, rs in sorted(g.items()):
        d = dict(zip(GROUP, key))
        d["reps"] = len(rs)
        for m in METRICS:
            v = clean([fnum(r.get(m)) for r in rs])
            d[m], d[m + "_sd"] = mean(v), sd(v)
        out.append(d)
    return out


def main():
    if sys.argv[1] == "run":
        print(json.dumps(summarize(sys.argv[2]), indent=1))
        return
    root = sys.argv[2]
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*", "run_meta.json"))):
        rd = os.path.dirname(d)
        if os.path.basename(rd).startswith("_"):
            continue
        try:
            s = summarize(rd)
            json.dump(s, open(os.path.join(rd, "summary.json"), "w"), indent=1)
            runs.append(s)
        except Exception as e:  # noqa
            print("skip", rd, e)
    for name, rows in (("all_runs.csv", runs), ("groups.csv", aggregate(runs))):
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(root, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(len(runs), "runs")


if __name__ == "__main__":
    main()
