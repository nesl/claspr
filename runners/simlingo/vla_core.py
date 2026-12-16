"""SimLingo as an end-to-end agent in CLASPR: pure numpy/scipy helpers (no torch, no CARLA), unit-testable on CPU.

Ports of the controller and of the route-target logic of the SimLingo leaderboard agent
(third_party/simlingo/team_code/agent_simlingo.py, nav_planner.py) so that the CLASPR client drives the
model-predicted waypoints exactly like the original harness does:

  speed + two ego-frame target points + camera  ->  model  ->  20 route wps + 20 speed wps (0.25 s apart)
  control_pid(route wps, speed, speed wps)       ->  steer, throttle, brake   (brake is a flag: 0 or 1)

The model has NO target-speed input; it chooses the speed itself (speed waypoints).
"""
import math
from collections import deque

import numpy as np

# ---- GlobalConfig values of team_code/config_simlingo.py used by control_pid -------------------------------------
CFG = dict(brake_speed=0.4, brake_ratio=1.1, clip_delta=1.0, clip_throttle=1.0, speed_kp=1.75, speed_ki=1.0, speed_kd=2.0,
           speed_n=20, carla_fps=20, wp_dilation=1, data_save_freq=5, stuck_threshold=800, creep_duration=15,
           creep_throttle=0.4)

# ---- SimLingo's own camera (config_simlingo.py camera_*_0; extrinsics of simlingo_utils.get_camera_extrinsics) ------
CAMERA = dict(width=1024, height=512, fov=110, x=-1.5, y=0.0, z=2.0, roll=0.0, pitch=0.0, yaw=0.0, crop_bottom_16=4.8)


class PIDController:
    def __init__(self, k_p=1.0, k_i=0.0, k_d=0.0, n=20):
        self.k_p, self.k_i, self.k_d = k_p, k_i, k_d
        self._window = deque([0 for _ in range(n)], maxlen=n)

    def step(self, error):
        self._window.append(error)
        integral = sum(self._window) / len(self._window)
        derivative = self._window[-1] - self._window[-2]
        return self.k_p * error + self.k_i * integral + self.k_d * derivative


class LateralPIDController:
    """nav_planner.LateralPIDController with inference_mode=False (as used by agent_simlingo)."""

    def __init__(self, k_p=3.118357247806046, k_d=1.3782508892109167, k_i=0.6406067986034124, speed_scale=0.9755321901954155,
                 speed_offset=1.9152884533402488, n=6):
        self.k_p, self.k_d, self.k_i = k_p, k_d, k_i
        self.speed_scale, self.speed_offset, self.n = speed_scale, speed_offset, n
        self._window = []

    def step(self, route_np, current_speed):
        cs = current_speed * 3.6
        n_look = int(min(np.clip(self.speed_scale * cs + self.speed_offset, 24, 105), route_np.shape[0] - 1))
        n_look = min(n_look, len(route_np) - 1)
        v = route_np[n_look]
        yaw_path = np.arctan2(v[1], v[0])
        he = (yaw_path) % (2 * np.pi)
        he = he if he < np.pi else he - 2 * np.pi
        he = he * 180.0 / np.pi / 90.0
        self._window.append(he)
        self._window = self._window[-self.n:]
        der = 0.0 if len(self._window) == 1 else self._window[-1] - self._window[-2]
        integ = np.mean(self._window)
        return float(np.clip(self.k_p * he + self.k_d * der + self.k_i * integ, -1.0, 1.0))


def interpolate_waypoints(waypoints):
    """agent_simlingo.interpolate_waypoints: Pchip interpolation to points 0.1 m apart (arclength)."""
    from scipy.interpolate import PchipInterpolator
    waypoints = waypoints.copy()
    waypoints = np.concatenate((np.zeros_like(waypoints[:1]), waypoints))
    shift = np.roll(waypoints, 1, axis=0)
    shift[0] = shift[1]
    dists = np.linalg.norm(waypoints - shift, axis=1)
    dists = np.cumsum(dists)
    dists += np.arange(0, len(dists)) * 1e-4
    interp = PchipInterpolator(dists, waypoints, axis=0)
    x = np.arange(0.1, dists[-1], 0.1)
    pts = interp(x)
    if pts.shape[0] == 0:
        pts = waypoints[None, -1]
    return pts


class Controller:
    """agent_simlingo.control_pid + stuck/creep logic. State: speed PID window, lateral window, stuck counter."""

    def __init__(self, cfg=None):
        self.c = dict(CFG, **(cfg or {}))
        self.speed_pid = PIDController(self.c["speed_kp"], self.c["speed_ki"], self.c["speed_kd"], self.c["speed_n"])
        self.turn = LateralPIDController()
        self.stuck = 0
        self.force_move = 0

    def desired_speed(self, speed_wps):
        one_second = int(self.c["carla_fps"] // (self.c["wp_dilation"] * self.c["data_save_freq"]))
        half = one_second // 2
        return float(np.linalg.norm(speed_wps[half - 2] - speed_wps[one_second - 2]) * 2.0)

    def step(self, route_wps, speed, speed_wps):
        """route_wps, speed_wps: (N,2) ego-frame arrays of ONE plan; speed: current m/s. Returns (steer, throttle, brake)."""
        c = self.c
        route_wps, speed_wps = np.asarray(route_wps, dtype=np.float64), np.asarray(speed_wps, dtype=np.float64)
        desired = self.desired_speed(speed_wps)
        brake = bool((desired < c["brake_speed"]) or ((speed / max(desired, 1e-9)) > c["brake_ratio"]))
        delta = float(np.clip(desired - speed, 0.0, c["clip_delta"]))
        throttle = float(np.clip(self.speed_pid.step(delta), 0.0, c["clip_throttle"]))
        throttle = throttle if not brake else 0.0
        steer = float(np.clip(self.turn.step(interpolate_waypoints(route_wps.squeeze()), speed), -1.0, 1.0))
        steer = round(steer, 3)
        if speed < 0.1:
            self.stuck += 1
        else:
            self.stuck = 0
        if self.stuck > c["stuck_threshold"]:
            self.force_move = c["creep_duration"]
        if self.force_move > 0:
            throttle = max(c["creep_throttle"], throttle)
            brake = False
            self.force_move -= 1
        return steer, throttle, float(brake), desired


# ---- route / target points ---------------------------------------------------------------------------------------
def inverse_conversion_2d(point, translation, yaw):
    """team_code/transfuser_utils.inverse_conversion_2d: world point -> ego frame (x forward, y right, CARLA convention)."""
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return rot.T @ (np.asarray(point, dtype=np.float64) - np.asarray(translation, dtype=np.float64))


def densify(points_xy, step=1.0):
    """Resample a polyline to points `step` m apart (arclength)."""
    p = np.asarray(points_xy, dtype=np.float64)
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.arange(0.0, d[-1], step)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], axis=1)


class RouteTargets:
    """Gives the two ego-frame target points of the prompt from a dense world-frame route (N,2), 1 m spacing.

    The leaderboard route planner pops route points closer than 7.5 m and takes the next two points as target and next
    target; real leaderboard routes are sparse (saved dumps: 9 m ... 55 m ahead). On the straight lanes of SB and SC_stress
    we use target = the first route point at least `d1` m ahead of the ego along the route (default 30 m) and
    next target = `d2` m ahead (default 40 m). Both are parameters (logged in run_meta.json).
    """

    def __init__(self, route_xy, d1=30.0, d2=40.0):
        self.route = np.asarray(route_xy, dtype=np.float64)
        self.cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.route, axis=0).T))]
        self.d1, self.d2 = d1, d2
        self.idx = 0

    def nearest(self, xy, window=80):
        lo, hi = max(0, self.idx - 5), min(len(self.route), self.idx + window)
        d = np.hypot(self.route[lo:hi, 0] - xy[0], self.route[lo:hi, 1] - xy[1])
        self.idx = lo + int(np.argmin(d))
        return self.idx

    def world_points(self, xy):
        i = self.nearest(xy)
        out = []
        for d in (self.d1, self.d2):
            j = int(np.searchsorted(self.cum, self.cum[i] + d))
            j = min(j, len(self.route) - 1)
            out.append(self.route[j])
        return np.array(out)

    def ego_points(self, xy, yaw_rad):
        """(2,2) float32 ego-frame target points for ego position xy and yaw (radians, CARLA)."""
        w = self.world_points(xy)
        return np.array([inverse_conversion_2d(p, xy, yaw_rad) for p in w], dtype=np.float32)


def prompt_text(speed_mps, use_cot=False):
    """Prompt of agent_simlingo.tick for eval_route_as='target_point' (speed rounded to 0.1 m/s)."""
    speed = round(float(speed_mps), 1)
    tp = "Target waypoint: <TARGET_POINT><TARGET_POINT>."
    tail = "What should the ego do next?" if use_cot else "Predict the waypoints."
    return "Current speed: %s m/s. %s %s" % (speed, tp, tail)


# ---- crop of the camera image (agent tick) -----------------------------------------------------------------------
def crop_rows(height, bottom_16=4.8):
    """rows kept: rgb[:height - (height * 4.8) // 16] ."""
    return int(height - (height * bottom_16) // 16)


# ---- plan bookkeeping --------------------------------------------------------------------------------------------
class PlanStore:
    """Latest plan with its capture time; the control loop reads it every control tick (held while stale)."""

    def __init__(self):
        self.plan = None

    def put(self, plan):
        self.plan = plan

    def get(self):
        return self.plan


def first_sustained_brake(times, brakes, hold_s=0.3):
    """Time of the start of the first contiguous interval with brake>0.5 that lasts at least hold_s (None if none)."""
    start = None
    for t, b in zip(times, brakes):
        if b > 0.5:
            if start is None:
                start = t
            if t - start >= hold_s:
                return start
        else:
            start = None
    return None


# ---- SC_stress metrics (definitions of analysis/sc2_postprocess.py) --------------------------------------------------
def sc_metrics(rows, d0=15.0, h=1.5):
    """rows: list of dicts with sim_time, ego_speed, tgt_speed, bumper_gap. gap error = gap - (d0 + h*v_ego)."""
    if not rows:
        return {}
    bg = np.array([float(r["bumper_gap"]) for r in rows])
    ve = np.array([float(r["ego_speed"]) for r in rows])
    vl = np.array([float(r["tgt_speed"]) for r in rows])
    ge = bg - (d0 + h * ve)
    cl = ve - vl
    ok = (cl > 0.1) & (bg > 0)
    return {"gap_err_rms": float(np.sqrt(np.mean(ge ** 2))), "bumper_gap_min": float(bg.min()),
            "collision": int(bg.min() < 0.0), "ttc_min": float(np.min(bg[ok] / cl[ok])) if ok.any() else float("inf"),
            "ego_speed_mean": float(ve.mean()), "ego_speed_max": float(ve.max()), "n_ticks": len(rows)}


# ---- camera matrices (team_code/simlingo_utils.get_camera_intrinsics / get_camera_extrinsics) ------------------------
def camera_intrinsics(w, h, fov):
    focal = w / (2.0 * np.tan(fov * np.pi / 360.0))
    K = np.identity(3, dtype=np.float32)
    K[0, 0] = K[1, 1] = focal
    K[0, 2], K[1, 2] = w / 2.0, h / 2.0
    return K


def camera_extrinsics():
    e = np.zeros((4, 4), dtype=np.float32)
    e[3, 3] = 1.0
    e[:3, :3] = np.eye(3)
    e[:3, 3] = [CAMERA["x"], CAMERA["y"], CAMERA["z"]]
    return e


def reproject(wps, xy_cap, yaw_cap, xy_now, yaw_now):
    """Express ego-frame waypoints of a plan computed at the capture pose in the CURRENT ego frame (optional plan compensation)."""
    wps = np.asarray(wps, dtype=np.float64)
    rot = np.array([[np.cos(yaw_cap), -np.sin(yaw_cap)], [np.sin(yaw_cap), np.cos(yaw_cap)]])
    world = wps @ rot.T + np.asarray(xy_cap, dtype=np.float64)
    return np.array([inverse_conversion_2d(p, xy_now, yaw_now) for p in world])


def takeover_flags(ev, rows):
    """SB: flags for the hand-over transient (ego forced to the scenario speed, then SimLingo takes over). ev = client_events.json dict,
    rows = ticks_raw.csv rows. takeover_artefact: a collision with anything but the obstacle within 8 s of the speed force, or a yaw
    excursion above 25 deg in the first 3 s after it. Flagged, never dropped."""
    sf = ev.get("speed_forced") or {}
    others = [c for c in ev.get("collisions", []) if not c.get("with_obstacle")]
    t_oth = min([c["wall_time"] for c in others]) if others else None
    out = {"takeover_collision_other_s": (t_oth - sf["wall_time"]) if (t_oth and sf) else None, "takeover_yaw_excursion_deg": None}
    w0 = sf.get("wall_time")
    if w0 and rows:
        try:
            y0 = float(next(r["ego_yaw"] for r in rows if float(r["wall_time"]) >= w0))
            ys = [float(r["ego_yaw"]) for r in rows if 0 <= float(r["wall_time"]) - w0 <= 3.0]
            out["takeover_yaw_excursion_deg"] = max(abs(((y - y0) + 180) % 360 - 180) for y in ys)
        except Exception:
            pass
    c, y = out["takeover_collision_other_s"], out["takeover_yaw_excursion_deg"]
    out["takeover_artefact"] = bool((c is not None and c < 8.0) or (y is not None and y > 25.0))
    return out
