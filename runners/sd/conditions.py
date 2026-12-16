"""Extra SD condition schedules selected like the dynamic network, as values of `--nets` in run_sweep:

    edge_contention   wifi, plus a controlled background GPU load on the A6000 while the stage window is active (default: from stage
                      `cruise`, the hazard approach, until stage `wait`) so edge inference latency rises mid-episode.
    fog               wifi, plus a CARLA fog ramp from the start stage (fog_density 0 -> density over ramp_s, then held).
Both reuse the wifi profile for everything else (`base_net`), so policies, resource columns and the report work unchanged; the run id
carries the condition name (SD_<policy>_<cond>_g<gap>_rep<n>). Config: SD.yaml `conditions`.

What the arbiter can see (nothing from the schedule):
  edge_contention  EdgeLatencyObserver: per edge/cloud reply, excess = server_processing_time - nominal processing time of that rung
                   (the profile table's lat_p50), visible after lag_s, p50/p90 over window_s (held for hold_s when no edge request is
                   made, e.g. while the policy sits on the Orin), added to the network state's RTT p50/p90 so the table's predicted latency of
                   every remote choice rises. No probe: the arbiter learns about the contention only by using the edge (the A6000 servers
                   accept one client at a time, so a probe connection is not possible).
  fog              nothing: fog only changes what the detector returns (hit rate), as it would in the real world.
Fixed policies and arbiter_emp (reads its empirical table) ignore the estimate; they feel the contention/fog through the replies.
"""
import json
import os
import subprocess
import sys
import time
from collections import deque

import numpy as np

from runners.sd.network import NetworkState

NAMES = ("edge_contention", "fog")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULTS = {
    "edge_contention": {"base_net": "wifi", "start": "stage:cruise", "stop": "stage:wait",
                        "load": {"duty": 0.9, "burst_ms": 40.0, "size": 6144},
                        "observer": {"lag_s": 0.5, "window_s": 3.0, "hold_s": 10.0}},
    "fog": {"base_net": "wifi", "start": "stage:cruise", "ramp_s": 4.0, "density": 60.0, "distance": 0.0, "falloff": 0.2},
}


def is_condition(net):
    return net in NAMES


def base_net(net):
    """Network profile under a condition name (wifi for the conditions, the name itself otherwise)."""
    return DEFAULTS[net]["base_net"] if net in DEFAULTS else net


def _trigger_holds(trig, stage, t):
    if trig is None:
        return False
    if trig == "start":
        return True
    if trig.startswith("stage:"):
        return stage == trig[6:]
    if trig.startswith("t:"):
        return t >= float(trig[2:])
    raise ValueError(trig)


class Condition:
    COLS = []
    name = "none"

    def update(self, env, stage, t):
        pass

    def observe_reply(self, t, row, rep, arbiter):
        pass

    def adjust(self, state, now):
        return state

    def fields(self, now):
        return {}

    def visibility(self):
        return 1.0

    def summary(self):
        return {}

    def start_episode(self):
        pass

    def close(self):
        pass


class EdgeLatencyObserver:
    """The arbiter's (lagged, windowed) view of the edge slowdown. Not told the schedule."""

    def __init__(self, baseline_ms, lag_s=0.5, window_s=3.0, hold_s=10.0):
        self.baseline_ms, self.lag_s, self.window_s, self.hold_s = baseline_ms, lag_s, window_s, hold_s
        self.samples = deque()           # (t_visible, excess_ms)
        self._last = (0.0, 0.0)
        self._last_seen = -1e9

    def observe(self, t, rung, placement, proc_ms):
        b = self.baseline_ms(rung, placement)
        if b is not None:
            self.samples.append((t + self.lag_s, max(0.0, float(proc_ms) - b)))

    def excess(self, now):
        vis = [e for (tv, e) in self.samples if now - self.window_s <= tv <= now]
        while self.samples and self.samples[0][0] < now - 4 * self.window_s:
            self.samples.popleft()
        if vis:
            self._last = (float(np.percentile(vis, 50)), float(np.percentile(vis, 90)))
            self._last_seen = now
            return self._last
        if now - self._last_seen <= self.hold_s:
            return self._last
        return (0.0, 0.0)


class EdgeContention(Condition):
    name = "edge_contention"
    COLS = ["cond_active", "edge_excess_p50_ms", "edge_excess_p90_ms"]

    def __init__(self, cfg=None, seed=0, out_dir=None, live=False, gpu=1, baseline_ms=None, python=None):
        c = dict(DEFAULTS["edge_contention"], **(cfg or {}))
        self.c, self.seed, self.out_dir, self.live, self.gpu = c, seed, out_dir, live, gpu
        self.python = python or sys.executable
        self.obs = EdgeLatencyObserver(baseline_ms or (lambda r, p: None), **c["observer"])
        self.proc = None
        self.active = False
        self.t_on = self.t_off = None            # sim time
        self.wall_on = self.wall_off = None
        self.stage_on = self.stage_off = None
        self.records = []                         # (t, active, proc_ms, rung, placement) of every remote reply
        self.log_path = os.path.join(out_dir, "gpu_load.jsonl") if out_dir else None

    def start_episode(self):
        """Spawn the load process (idle) inside the A6000 lock and wait for its buffers; `go` comes from the schedule."""
        if not self.live:
            return
        ld = self.c["load"]
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(self.gpu), PYTHONPATH=ROOT)
        self.proc = subprocess.Popen([self.python, "-m", "runners.sd.gpu_load", "--gpu", "0", "--seed", str(self.seed), "--duty", str(ld["duty"]),
                                      "--burst-ms", str(ld["burst_ms"]), "--size", str(ld["size"]), "--log", self.log_path],
                                     cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        line = self.proc.stdout.readline()
        if line.strip() != "ready":
            self.close()
            raise RuntimeError("gpu_load did not start")

    def _send(self, cmd):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.write(cmd + "\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def update(self, env, stage, t):
        c = self.c
        on = _trigger_holds(c["start"], stage, t) and self.t_off is None
        if on and not self.active:
            self.active, self.t_on, self.wall_on, self.stage_on = True, t, time.time(), stage
            self._send("go")
        elif self.active and (_trigger_holds(c["stop"], stage, t)):
            self.active, self.t_off, self.wall_off, self.stage_off = False, t, time.time(), stage
            self._send("stop")

    def observe_reply(self, t, row, rep, arbiter):
        pl = arbiter.table.placements.get(row.get("placement"))
        if pl is None or pl.link != "remote" or not rep or "server_processing_time" not in rep:
            return
        ms = 1000.0 * float(rep["server_processing_time"])
        self.records.append((t, self.active, ms, row["rung"], row["placement"]))
        self.obs.observe(t, row["rung"], row["placement"], ms)

    def adjust(self, state, now):
        e50, e90 = self.obs.excess(now)
        if e50 == 0.0 and e90 == 0.0:
            return state
        return NetworkState(state.name, state.rtt_p50_ms + e50, state.rtt_p90_ms + e90)

    def fields(self, now):
        e50, e90 = self.obs.excess(now)
        return {"cond_active": int(self.active), "edge_excess_p50_ms": e50, "edge_excess_p90_ms": e90}

    def summary(self):
        rec = self.records
        pre = [r[2] for r in rec if not r[1] and (self.t_on is None or r[0] < self.t_on)]
        dur = [r[2] for r in rec if r[1]]
        m = {"cond": self.name, "load_start_t": self.t_on, "load_stop_t": self.t_off, "load_start_stage": self.stage_on,
             "load_stop_stage": self.stage_off, "load_wall_start": self.wall_on, "load_wall_stop": self.wall_off,
             "load_live": self.live, "load_seed": self.seed, "load_cfg": self.c["load"],
             "edge_n_pre": len(pre), "edge_n_during": len(dur),
             "edge_proc_ms_pre": float(np.mean(pre)) if pre else None, "edge_proc_ms_during": float(np.mean(dur)) if dur else None}
        m["edge_proc_rise_ms"] = (m["edge_proc_ms_during"] - m["edge_proc_ms_pre"]) if pre and dur else None
        return m

    def close(self):
        """Kill the load process (stop, quit, then terminate/kill). Safe to call twice."""
        p, self.proc = self.proc, None
        if p is None:
            return
        for cmd in ("stop", "quit"):
            try:
                p.stdin.write(cmd + "\n")
                p.stdin.flush()
            except Exception:
                break
        try:
            p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def fog_at(c, t_since_start):
    """Fog density at `t_since_start` seconds after the ramp start (linear ramp, then held)."""
    if t_since_start is None or t_since_start <= 0:
        return 0.0
    return float(c["density"]) * min(1.0, t_since_start / max(1e-6, float(c["ramp_s"])))


class Fog(Condition):
    name = "fog"
    COLS = ["cond_active", "fog_density", "fog_distance"]

    def __init__(self, cfg=None, seed=0, out_dir=None):
        self.c = dict(DEFAULTS["fog"], **(cfg or {}))
        self.t0 = None
        self.density = 0.0
        self._applied = None
        self.by_stage = {}                 # stage -> weather params at the first tick of the stage
        self.max_density = 0.0

    def update(self, env, stage, t):
        if self.t0 is None and _trigger_holds(self.c["start"], stage, t):
            self.t0 = t
        self.density = fog_at(self.c, None if self.t0 is None else t - self.t0)
        self.max_density = max(self.max_density, self.density)
        p = self.params()
        self.by_stage.setdefault(stage, dict(p))
        if self._applied is None or abs(p["fog_density"] - self._applied) >= 0.5 or (p["fog_density"] == 0.0) != (self._applied == 0.0):
            self._applied = p["fog_density"]
            apply_fog(env, p)

    def params(self):
        return {"fog_density": self.density, "fog_distance": float(self.c["distance"]), "fog_falloff": float(self.c["falloff"])}

    def visibility(self):
        """Fake-env stand-in only: detection range factor (the CARLA run measures the real effect)."""
        return max(0.25, 1.0 - 0.6 * self.density / 100.0)

    def fields(self, now):
        return {"cond_active": int(self.density > 0), "fog_density": self.density, "fog_distance": float(self.c["distance"])}

    def summary(self):
        return {"cond": self.name, "fog_start_t": self.t0, "fog_max_density": self.max_density, "fog_cfg": self.c,
                "fog_by_stage": self.by_stage}


def apply_fog(env, p):
    """Set the CARLA fog parameters, keeping everything else of the current weather (no-op on the kinematic env)."""
    world = getattr(env, "world", None)
    if world is None:
        return
    w = world.get_weather()
    w.fog_density, w.fog_distance, w.fog_falloff = p["fog_density"], p["fog_distance"], p["fog_falloff"]
    world.set_weather(w)


def make_condition(net, cfg, seed=0, out_dir=None, live=False, baseline_ms=None):
    """Condition object for the run name `net` (None for the ordinary networks)."""
    if not is_condition(net):
        return None
    c = (cfg.get("conditions") or {}).get(net, {})
    if net == "edge_contention":
        return EdgeContention(c, seed, out_dir, live, gpu=cfg["timed"]["live"].get("gpu", 1), baseline_ms=baseline_ms,
                              python=os.path.expanduser(c.get("python", sys.executable)))
    return Fog(c, seed, out_dir)


def write_condition(out_dir, cond):
    """Merge the condition summary into run_meta.json (and keep a copy as condition.json)."""
    s = cond.summary()
    json.dump(s, open(os.path.join(out_dir, "condition.json"), "w"), indent=1, default=str)
    p = os.path.join(out_dir, "run_meta.json")
    try:
        m = json.load(open(p))
    except Exception:
        m = {}
    m["condition"] = s
    json.dump(m, open(p, "w"), indent=1, default=str)
    return s
