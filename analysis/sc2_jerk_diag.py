"""Offline jerk / chatter / gap-offset diagnosis on logged ticks.csv (CPU only).
python -m analysis.sc2_jerk_diag results/SC <glob-substring>"""
import glob, os, sys, math
import numpy as np
from scipy.signal import butter, filtfilt
from analysis.sc2_postprocess import read_csv, fnum

def col(rows, k): return np.array([fnum(r[k]) for r in rows])

def diag(rd):
    rows = [r for r in read_csv(os.path.join(rd, "ticks.csv")) if r["phase"] == "run"]
    t = col(rows, "t_rel"); dt = np.median(np.diff(t))
    v = col(rows, "ego_speed"); a_api = col(rows, "ego_accel"); j_api = col(rows, "ego_jerk")
    a_fd = np.gradient(v, dt); j_fd = np.gradient(a_fd, dt)
    b, a = butter(2, 1.0 / (0.5 / dt))
    a_f = filtfilt(b, a, a_api); j_f = np.gradient(a_f, dt)
    a_fdf = filtfilt(b, a, a_fd); j_ff = np.gradient(a_fdf, dt)
    m = lambda x: (np.nanmean(np.abs(x)), np.nanmax(np.abs(x)))
    thr, br, steer = col(rows, "throttle"), col(rows, "brake"), col(rows, "steer")
    u = np.nan_to_num(thr) - np.nan_to_num(br)
    sc = np.sum(np.diff(np.sign(u[np.abs(u) > 0.02])) != 0) / (t[-1] - t[0])
    alt = np.mean((np.nan_to_num(thr) > 0.02) & (np.nan_to_num(br) > 0.02))
    # fraction of ticks where the command changed (fresh) vs held
    fr = col(rows, "ctrl_applied_frame"); fresh = np.mean(np.diff(np.nan_to_num(fr)) != 0)
    age = np.nanmedian(col(rows, "ctrl_age_ms"))
    du = np.abs(np.diff(u))
    # command spectrum: share of power above 1 Hz
    U = np.abs(np.fft.rfft(u - u.mean())) ** 2; f = np.fft.rfftfreq(len(u), dt)
    hf = U[f > 1.0].sum() / U.sum()
    # gap error offset
    ge = col(rows, "gap_err_true"); gp = col(rows, "gap_err_perceived")
    n = len(rows) // 4
    vr, ve, vl = col(rows, "v_ref"), v, col(rows, "tgt_speed")
    return dict(dt=dt, jerk_api_raw=m(j_api), jerk_fd_raw=m(j_fd), jerk_api_lp1Hz=m(j_f), jerk_fd_lp1Hz=m(j_ff),
                accel_api_vs_fd_rms=float(np.sqrt(np.nanmean((a_api - a_fd) ** 2))),
                sign_changes_per_s=float(sc), thr_and_brake_frac=float(alt), cmd_changes_frac=float(fresh),
                mean_abs_du_per_tick=float(np.nanmean(du)), cmd_hf_power_frac=float(hf), ctrl_age_ms_p50=float(age),
                gap_err_settled=float(np.nanmean(ge[-n:])), gap_err_perc_settled=float(np.nanmean(gp[-n:])),
                perc_bias=float(np.nanmean(gp[-n:] - ge[-n:])),
                vref_minus_vlead_settled=float(np.nanmean(vr[-n:] - vl[-n:])), ego_minus_lead_settled=float(np.nanmean(ve[-n:] - vl[-n:])))

if __name__ == "__main__":
    for rd in sorted(glob.glob(os.path.join(sys.argv[1], "v2_*" + (sys.argv[2] if len(sys.argv) > 2 else "") + "*"))):
        if os.path.exists(os.path.join(rd, "ticks.csv")):
            print(os.path.basename(rd))
            for k, v in diag(rd).items(): print("  %-26s %s" % (k, v if not isinstance(v, tuple) else "mean %.2f max %.1f" % v))
