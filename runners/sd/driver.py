"""SD scripted driver and a CPU kinematic environment (for tests and logging checks).

The driver follows the SD phase script (configs/scenarios/SD.yaml): follow a leader, cruise to the obstacle,
brake when the arbiter's phase detector says EMERGENCY, wait, creep to the station, park and watch the target.
It is deliberately simple (speed PID + SB-style brake ramp): it exists to produce realistic phase transitions
and logs for the arbiter, not to be a driving policy. Gap and target values are ground truth (stand-in for
perception) except `hazard_in_roi`, which a live run fills from the served detections.

Env interface (KinEnv here, CarlaEnv in run_sd.py):
    reset(); step(dt, throttle, brake) -> obs; remove_leader(); remove_obstacle(); spawn_target()
    obs = dict(t, ego_y, ego_speed, leader=(y, v)|None, obstacle=y|None, target=(y, vy)|None, frame=array|None)
All motion is along -y (ego heading yaw -90); target moves toward +y in the oncoming lane.
"""
import math
from dataclasses import dataclass

import numpy as np

HALF = {"ego": 2.4, "leader": 2.6, "obstacle": 2.4, "target": 2.0}


def bumper_gap(ego_y, other_y, other_kind):
    return ego_y - other_y - HALF["ego"] - HALF[other_kind]


class KinEnv:
    """1-D kinematics: ego speed follows throttle/brake with first-order dynamics."""

    def __init__(self, cfg, dt=0.1, frames=True):
        self.cfg, self.dt, self.with_frames = cfg, dt, frames
        self.reset()

    def reset(self):
        c = self.cfg
        self.t = 0.0
        self.ego_y, self.v = c["ego"]["spawn"]["y"], 0.0
        ph = {p["name"]: p for p in c["phases"]}
        ld = ph["follow"]["leader"]
        self.leader = [self.ego_y - ld["ahead_m"], ld["speed_mps"]]
        self._ld = ld
        self._ob = ph["obstacle"]["obstacle"]
        self.revealed = self._ob.get("reveal_gap_m") is None
        self.obstacle = self._ob["y"] if self.revealed else None
        self.target = None
        self._tcfg = ph["surveil"]["target"]

    def _leader_v(self):
        """Leader speed; optional sinusoidal modulation (leader.speed_amp_mps / speed_period_s, scene conflict_v1)."""
        ld = self._ld
        amp = ld.get("speed_amp_mps", 0.0)
        v = ld["speed_mps"] + (amp * math.sin(2 * math.pi * self.t / ld.get("speed_period_s", 6.0)) if amp else 0.0)
        self.leader[1] = v
        return v

    def remove_leader(self):
        self.leader = None

    def remove_obstacle(self):
        self.obstacle = None

    def spawn_target(self):
        self.target = [self._tcfg["spawn"]["y"], self._tcfg["speed_mps"]]

    def step(self, dt, throttle, brake):
        a = 3.5 * throttle - 9.0 * brake - 0.1 * self.v
        self.v = max(self.v + a * dt, 0.0)
        self.ego_y -= self.v * dt
        if self.leader:
            self.leader[0] -= self._leader_v() * dt
        if self.target:
            self.target[0] += self.target[1] * dt
        self.t += dt
        r = self._ob.get("reveal_gap_m")
        if not self.revealed and bumper_gap(self.ego_y, self._ob["y"], "obstacle") <= r:
            self.revealed, self.obstacle = True, self._ob["y"]
        return self.obs()

    def obs(self):
        return {"t": self.t, "ego_y": self.ego_y, "ego_speed": self.v,
                "leader": tuple(self.leader) if self.leader else None, "obstacle": self.obstacle,
                "target": tuple(self.target) if self.target else None,
                "frame": np.zeros((60, 80, 3), np.uint8) if self.with_frames else None}


@dataclass
class DriverState:
    stage: str = "follow"
    t_stage: float = 0.0
    brake: float = 0.0


class SDDriver:
    ZONE = {"follow": "follow", "cruise": "hazard", "brake": "hazard", "wait": "surveil", "creep": "surveil",
            "station": "surveil", "done": "surveil"}

    def __init__(self, cfg, env):
        self.cfg, self.env = cfg, env
        ph = {p["name"]: p for p in cfg["phases"]}
        self.ph = ph
        self.s = DriverState()
        self.events = []     # (t, name)
        self.max_total_s = cfg.get("max_total_s", 90)

    @property
    def zone(self):
        return self.ZONE[self.s.stage]

    def _go(self, stage, t):
        self.s.stage, self.s.t_stage = stage, t
        self.events.append((t, stage))

    def nearest_in_lane(self, o):
        """(gap, target_speed_along_ego_heading, kind) of the nearest in-lane object ahead, or (None, None, None)."""
        c = []
        if o["leader"]:
            c.append((bumper_gap(o["ego_y"], o["leader"][0], "leader"), o["leader"][1], "leader"))
        if o["obstacle"] is not None:
            c.append((bumper_gap(o["ego_y"], o["obstacle"], "obstacle"), 0.0, "obstacle"))
        c = [x for x in c if x[0] > -5]
        return min(c, key=lambda x: x[0]) if c else (None, None, None)

    def watch_distance(self, o):
        """Oncoming target distance (m, along the road) for the surveillance phase; not an in-lane hazard."""
        return None if o["target"] is None else abs(o["ego_y"] - o["target"][0])

    def _pid(self, v, target, kp=0.6):
        return max(0.0, min(kp * (target - v), 1.0))

    def update(self, o, phase, triggered=False, coupled=False):
        """Returns (throttle, brake, done). `coupled`: brake only on the detection trigger (live perception coupling)."""
        t, v, y = o["t"], o["ego_speed"], o["ego_y"]
        s, ph = self.s, self.ph
        gap, tv, kind = self.nearest_in_lane(o)
        thr = brk = 0.0
        if s.stage == "follow":
            tgt = ph["follow"]["ego_target_speed_mps"]
            if gap is not None:
                tgt = min(tgt, max(tv + 0.3 * (gap - 15.0), 0.0))
            thr = self._pid(v, tgt)
            if o["leader"] and o["leader"][0] < ph["follow"]["leader"]["remove_at_y"]:
                self.env.remove_leader()
                self._go("cruise", t)
        elif s.stage == "cruise":
            thr = self._pid(v, ph["obstacle"]["ego_cruise_speed_mps"])
            if triggered or (not coupled and (phase == "EMERGENCY" or (gap is not None and gap < 10.0))):
                self._go("brake", t)
        elif s.stage == "brake":
            b = ph["obstacle"]["brake"]
            s.brake = min(s.brake + 0.5, 1.0)      # full brake within 2 steps
            brk = s.brake
            if v < 0.1:
                self._go("wait", t)
        elif s.stage == "wait":
            brk = 1.0
            if t - s.t_stage >= 2.0:
                self.env.remove_obstacle()
                self._go("creep", t)
        elif s.stage == "creep":
            thr = self._pid(v, ph["surveil"]["ego_creep_speed_mps"])
            if y <= ph["surveil"]["station"]["y"]:
                self._go("station", t)
                self.env.spawn_target()
        elif s.stage == "station":
            brk = 0.5 if v > 0.05 else 0.0
            tg = o["target"]
            if tg is not None and abs(y - tg[0]) <= ph["surveil"]["target"]["end_distance_m"]:
                self._go("done", t)
        done = s.stage == "done" or t > self.max_total_s
        return thr, brk, done
