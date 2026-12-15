"""Class C v2 report: python -m analysis.sc2_report results/SC  -> results/summaries/class_c_v2_results.md (+csv, figs)."""
import csv
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.sc2_postprocess import GROUP, aggregate, fnum, read_csv

root = sys.argv[1] if len(sys.argv) > 1 else "results/SC"
out = "results/summaries"
figd = os.path.join(out, "class_c_v2_figs")
os.makedirs(figd, exist_ok=True)
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, "v[23]*_*", "summary.json")))]
ok = [r for r in runs if r.get("gap_err_rms") is not None and r.get("version") in ("v2", "v3", "v3g1")]   # v3x640 / v3drop are appendix-only
grp = aggregate(ok)
with open(os.path.join(out, "class_c_v2_groups.csv"), "w", newline="") as f:
    keys = sorted({k for g in grp for k in g})
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(grp)
with open(os.path.join(out, "class_c_v2_runs.csv"), "w", newline="") as f:
    keys = sorted({k for g in ok for k in g})
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(ok)


def fm(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else ("%.*f" % (d, x))


def pm(g, k, d=2):
    return "%s +- %s" % (fm(g.get(k), d), fm(g.get(k + "_sd"), d))


NET = ["none", "wifi", "5g"]
PLo = ["dd", "cc", "dc", "cd"]


def pl(g):
    return {"device/device": "dd", "cloud/cloud": "cc", "device/cloud": "dc", "cloud/device": "cd"}[g["placement"]]


HEAD = []
for ver in ("v3", "v3g1"):
    for ctl in ("pid", "mpc", "pid21"):
        gs = sorted([g for g in grp if g["controller"] == ctl and g["version"] == ver], key=lambda g: (PLo.index(pl(g)), NET.index(g["network"])))
        if not gs:
            continue
        HEAD.append("\n### %s, %s\n\n| place | net | n | gap RMS (m) | gap err cruise / hold (m) | filt jerk mean / max | cap->enc | encode | uplink (net up + Orin net) | server (Orin RPC + compute) | control | downlink (net down) | total age p50 / p90 |\n|" % (ver, ctl) + "---|" * 13)
        for g in gs:
            m = lambda k, q="p50": g["lat_%s_%s" % (k, q)]
            up = (fm(m("net_up") + m("orin_net"), 0) if True else "")
            HEAD.append("| %s | %s | %d | %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s |" % (
                pl(g), g["network"], g["reps"], fm(g["gap_err_rms"]), fm(g["gap_err_cruise_mean"]), fm(g["gap_err_hold_low_mean"]),
                fm(g["jerk_filt_mean_abs"]), fm(g["jerk_filt_max_abs"], 0), fm(m("cap2enc"), 0), fm(m("cap2enc", "p90"), 0), fm(m("encode"), 0), fm(m("encode", "p90"), 0),
                fm(m("net_up") + m("orin_net"), 0), fm(m("net_up", "p90") + m("orin_net", "p90"), 0),
                fm(m("orin_rpc") + m("server_compute") + m("decode"), 0), fm(m("orin_rpc", "p90") + m("server_compute", "p90") + m("decode", "p90"), 0),
                fm(m("control"), 0), fm(m("control", "p90"), 0), fm(m("net_down"), 0), fm(m("net_down", "p90"), 0), fm(m("age"), 0), fm(m("age", "p90"), 0)))
L = ["# Class C v2 results (headway gap controller, profile leader, JPEG transport)\n",
     "%d runs finished (%d with data). Mean +- sd over reps (n = reps column). Controller `pid`/`mpc` use the constant-time-headway law "
     "(desired gap = 15 m + 1.5 s * v_ego, perceived bumper gap from depth). `ch3_parity_*` = vendored Ch3 path, zlib frames, parity reference only.\n" % (len(runs), len(ok))]
VER = {"v3g1": "v3 on CARLA GPU1 (A6000; first 12+ runs only, kept separate)", "v3": "v3: real Orin detector tier (YOLO11m TRT), fixed camera path", "v2": "v2_prefix: padded Orin emulation (emulated=true), camera-wait artefact in cap->enc, cc/cd network trace start index not seeded"}
L.append("\n## Headline (p50 / p90 ms per stage; stage p90s do not add up to the total p90)\n" + "\n".join(HEAD) + "\n")
for ver, ctl in [(v, c) for v in ("v3", "v3g1", "v2") for c in ("pid", "pid21", "mpc", "ch3_parity_pid", "ch3_parity_mpc")]:
    gs = sorted([g for g in grp if g["controller"] == ctl and g["version"] == ver], key=lambda g: (PLo.index(pl(g)), NET.index(g["network"])))
    if not gs:
        continue
    L.append("\n## %s - %s\n" % (VER[ver], ctl))
    L.append("### Gap error (true bumper gap - desired gap, m) and safety\n")
    L.append("| place | net | n | RMS | RMS after 10 s | cruise 10 m/s mean | cruise sd | hold 5 m/s mean | hold sd | min gap | collisions (runs) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for g in gs:
        L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (pl(g), g["network"], g["reps"], pm(g, "gap_err_rms"), pm(g, "gap_err_rms_after10s"),
                 pm(g, "gap_err_cruise_mean"), pm(g, "gap_err_cruise_sd"), pm(g, "gap_err_hold_low_mean"), pm(g, "gap_err_hold_low_sd"), pm(g, "bumper_gap_min"), fm(g["collision"] * g["reps"], 0)))
    L.append("\nSettled gap error is taken per leader constant-speed phase (first 3 s of each phase dropped): cruise = 10 m/s, hold = 5 m/s. The last quarter of the run is NOT used because the leader is still accelerating there.\n\n### Jerk (m/s^3, from ego acceleration) and legacy control rate\n")
    L.append("Headline = filtered (1 Hz Butterworth low-pass) jerk. Raw jerk from CARLA acceleration is noise-dominated (shown for reference).\n\n| place | net | filtered mean abs | filtered max abs | fd filtered mean / max | raw mean abs (noisy) | raw max abs (noisy) | fd raw mean | ctrl_rate_legacy (ma15) | ego speed max |\n|---|---|---|---|---|---|---|---|---|---|")
    for g in gs:
        L.append("| %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s |" % (pl(g), g["network"], pm(g, "jerk_filt_mean_abs"), pm(g, "jerk_filt_max_abs", 1),
                 fm(g["jerk_fd_filt_mean_abs"]), fm(g["jerk_fd_filt_max_abs"], 1), pm(g, "jerk_raw_mean_abs"), pm(g, "jerk_raw_max_abs", 1), fm(g["jerk_fd_raw_mean_abs"]),
                 pm(g, "ctrl_rate_legacy_ma15_mean"), pm(g, "ego_speed_max")))
    L.append("\n### Capture-to-actuation breakdown (ms, p50 / p90 of per-frame values; mean over reps)\n")
    L.append("| place | net | cap->enc (total) | of which camera arrival | camera conv | encode | uplink(local) | net up | decode | Orin RPC (incl infer) | Orin net | Orin infer | server compute | control | net down | downlink(local) | apply wait | total age |\n|" + "---|" * 18)
    for g in gs:
        c = ["%s / %s" % (fm(g["lat_%s_p50" % k], 0), fm(g["lat_%s_p90" % k], 0)) for k in
             ("cap2enc", "cam_arrival", "cam_conv", "encode", "uplink_local", "net_up", "decode", "orin_rpc", "orin_net", "orin_infer", "server_compute", "control", "net_down", "downlink_local", "apply_wait", "age")]
        L.append("| %s | %s | %s |" % (pl(g), g["network"], " | ".join(c)))
    L.append("\n### Perception error (perceived bumper gap - true bumper gap at capture, m), frame rate\n")
    L.append("| place | net | mean err | mean abs err | frame rate Hz | payload KB |\n|---|---|---|---|---|---|")
    for g in gs:
        L.append("| %s | %s | %s | %s | %s | %s |" % (pl(g), g["network"], pm(g, "perc_gap_err_mean"), pm(g, "perc_gap_err_abs_mean"), fm(g["frame_rate_hz"], 1), fm(g["payload_kb_mean"], 0)))

# figures
def series(rd, col):
    rows = [r for r in read_csv(os.path.join(rd, "ticks.csv")) if r["phase"] == "run"]
    return [fnum(r["t_rel"]) for r in rows], [fnum(r[col]) for r in rows]


for ctl in ("pid", "pid21", "mpc"):
    fig, axs = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for r in ok:
        if r["controller"] != ctl or r["seed"] != 1000 or r["network"] != "none" or r["version"] != "v3":
            continue
        t, e = series(r["run_dir"], "gap_err_true")
        axs[0].plot(t, e, label=r["placement"])
        t, v = series(r["run_dir"], "ego_speed")
        axs[1].plot(t, v)
        t, j = series(r["run_dir"], "ego_jerk")
        axs[2].plot(t, j, lw=0.6)
        if r["placement"] == "cloud/cloud":
            t, lv = series(r["run_dir"], "tgt_speed")
            axs[1].plot(t, lv, "k--", label="leader")
    axs[0].set_ylabel("gap error (m)"); axs[1].set_ylabel("ego speed (m/s)"); axs[2].set_ylabel("jerk (m/s^3)"); axs[2].set_xlabel("t (s)")
    axs[0].legend(); axs[1].legend(); axs[0].set_title("%s, network none, rep 0" % ctl)
    fig.savefig(os.path.join(figd, "timeseries_%s.png" % ctl), dpi=110, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, g in enumerate([g for g in grp if g["controller"] == ctl and g["version"] == "v3"]):
        ax.bar(k, g["gap_err_rms"], yerr=g["gap_err_rms_sd"])
    ax.set_xticks(range(len([g for g in grp if g["controller"] == ctl and g["version"] == "v3"])))
    ax.set_xticklabels(["%s/%s" % (pl(g), g["network"]) for g in grp if g["controller"] == ctl and g["version"] == "v3"], rotation=60)
    ax.set_ylabel("gap error RMS (m)"); ax.set_title(ctl)
    fig.savefig(os.path.join(figd, "gap_rms_%s.png" % ctl), dpi=110, bbox_inches="tight")
    plt.close(fig)
L.append("\nFigures: `class_c_v2_figs/` (timeseries_pid/mpc.png: gap error, speed, jerk for rep 0 network none; gap_rms_*.png).\n")
notes = os.path.join(out, "class_c_v2_notes.md")
L.append("\n## What looks wrong / notes\n\n" + (open(notes).read() if os.path.exists(notes) else ""))
open(os.path.join(out, "class_c_v2_results.md"), "w").write("\n".join(L))
print("ok", len(ok))
