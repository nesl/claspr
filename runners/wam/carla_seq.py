"""Saved CARLA frame sequences -> Epona inputs, and open-loop scoring.

Source data: results/frames/<run>/cap_XXXXX.png (800x600, FOV 60, 10 Hz
captures) with gt_frames.csv (capture_sim, ego_x, ego_y, ego_yaw per frame).
Epona runs at 5 Hz, so every second capture is used (stride 2).
"""
import csv
import os

import numpy as np

from runners.wam.epona_plan import (COND_FRAMES, DT, TRAJ_LEN, carla_to_epona_rel,
                                    plan_to_carla_world, world_to_ego)

STRIDE = 2           # 10 Hz captures -> 5 Hz
CAP_DT = 0.1


class Run:
    def __init__(self, frames_dir):
        self.dir = frames_dir
        self.name = os.path.basename(frames_dir.rstrip("/"))
        rows = list(csv.DictReader(open(os.path.join(frames_dir, "gt_frames.csv"))))
        self.idx = np.array([int(r["cap_idx"]) for r in rows])
        self.t = np.array([float(r["capture_sim"]) for r in rows])
        self.x = np.array([float(r["ego_x"]) for r in rows])
        self.y = np.array([float(r["ego_y"]) for r in rows])
        self.yaw = np.array([float(r["ego_yaw"]) for r in rows])
        self.n = len(rows)

    def image(self, i):
        from PIL import Image
        return np.asarray(Image.open(os.path.join(self.dir, f"cap_{int(self.idx[i]):05d}.png")).convert("RGB"))

    def window(self, last, stride=STRIDE, n=COND_FRAMES):
        """Row indices (oldest first) of n frames ending at row `last`."""
        w = [last - stride * k for k in range(n - 1, -1, -1)]
        return w if w[0] >= 0 else None

    def epona_inputs(self, last):
        w = self.window(last)
        if w is None:
            return None
        rel, ryaw = carla_to_epona_rel(self.x[w], self.y[w], self.yaw[w])
        return w, rel, ryaw

    def pose_at(self, t):
        """Linearly interpolated (x, y, yaw) at sim time t (yaw unwrapped)."""
        yaw = np.unwrap(np.radians(self.yaw))
        return (np.interp(t, self.t, self.x), np.interp(t, self.t, self.y),
                float(np.degrees(np.interp(t, self.t, yaw))))


def score_plan(run, plan, stale_row, act_row, horizons=(1.0, 2.0, 3.0)):
    """Compare a plan made from data up to `stale_row` with the true ego path
    after `act_row` (the actuation time). Errors are in the actuation-time ego
    frame (x fwd, y left). Plan point k is for time t_stale + 0.2 k, so the
    point for t_act + tau needs tau + lag <= 3 s (else NaN).
    """
    t_s, t_a = run.t[stale_row], run.t[act_row]
    lag = t_a - t_s
    x0, y0, yaw0 = run.x[act_row], run.y[act_row], run.yaw[act_row]
    xs, ys, yws = run.x[stale_row], run.y[stale_row], run.yaw[stale_row]
    world = plan_to_carla_world(plan, xs, ys, yws)
    plan_t = t_s + DT * np.arange(1, TRAJ_LEN + 1)
    out = {"lag_s": lag}
    grid = np.arange(DT, 3.0 + 1e-9, DT)       # tau grid after actuation
    res = {}
    for tau in grid:
        tt = t_a + tau
        if tt > plan_t[-1] + 1e-9 or tt < plan_t[0] or tt > run.t[-1]:
            res[tau] = None
            continue
        pw = np.array([[np.interp(tt, plan_t, world[:, 0]), np.interp(tt, plan_t, world[:, 1])]])
        gw = np.array([[np.interp(tt, run.t, run.x), np.interp(tt, run.t, run.y)]])
        pe = world_to_ego(pw, x0, y0, yaw0)[0]
        ge = world_to_ego(gw, x0, y0, yaw0)[0]
        res[tau] = pe - ge                       # (long, lat) error
    for H in horizons:
        errs = [res[t] for t in grid if t <= H + 1e-9 and res[t] is not None]
        n_exp = int(round(H / DT))
        full = len(errs) == n_exp
        e_h = res.get(min(grid, key=lambda g: abs(g - H)))
        out[f"ade{H:g}"] = float(np.mean([np.hypot(*e) for e in errs])) if full else float("nan")
        out[f"fde{H:g}"] = float(np.hypot(*e_h)) if (e_h is not None) else float("nan")
        out[f"lon{H:g}"] = float(e_h[0]) if e_h is not None else float("nan")
        out[f"lat{H:g}"] = float(e_h[1]) if e_h is not None else float("nan")
    return out


def const_velocity_plan(run, stale_row):
    """Baseline (no model): constant-velocity / yaw-rate extrapolation from
    the last two 5 Hz poses, in the Epona ego frame at the stale pose."""
    w = run.window(stale_row)
    rel, ryaw = carla_to_epona_rel(run.x[w], run.y[w], run.yaw[w])
    v = rel[-1]
    wz = np.radians(ryaw[-1, 0])
    pos = np.zeros(2); th = 0.0
    out = []
    for _ in range(TRAJ_LEN):
        pos = pos + np.array([np.cos(th) * v[0] - np.sin(th) * v[1],
                              np.sin(th) * v[0] + np.cos(th) * v[1]])
        th += wz
        out.append([pos[0], pos[1], np.degrees(th)])
    return np.array(out)
