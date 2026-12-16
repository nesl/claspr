"""Arbiter: phase -> deadline -> decision table -> switching manager, with per-tick logging."""
import time
from typing import Dict, Optional

from runners.sd.arbiter_log import ArbiterLogger
from runners.sd.deadline import DeadlineParams, deadline_ms
from runners.sd.network import NetworkState
from runners.sd.phases import PhaseDetector, PhaseInputs
from runners.sd.policies import ArbiterPolicy
from runners.sd.switching import SwitchManager, key_of


class Arbiter:
    def __init__(self, detector: PhaseDetector, table, manager: SwitchManager, net: NetworkState,
                 deadline_params: Dict[str, DeadlineParams] = None, next_phase: Dict[str, str] = None,
                 logger: Optional[ArbiterLogger] = None, sticky=True, prewarm=True, zone_prewarm: Dict[str, str] = None, policy=None):
        self.det, self.table, self.mgr, self.net = detector, table, manager, net
        self.dp = deadline_params or {}
        self.next_phase = next_phase or {}
        self.log = logger
        self.policy = policy or ArbiterPolicy()
        self.sticky, self.prewarm = sticky and self.policy.sticky, prewarm and self.policy.prewarm
        self.zone_prewarm = zone_prewarm or {}     # scenario zone prior -> phase whose model to warm early
        self._zones_done = set()
        self.phase = None
        self.choice = None
        self.n = 0
        self.last_reply = None
        self._dropped = 0
        self._held = 0

    def warm_start(self, now=0.0, phase="FOLLOW"):
        """Load the policy's initial model before the episode (not counted as a switch)."""
        c = self.policy.initial(self.table, self.net, phase, self._params(phase).d_max_ms)
        if c is None:
            return None
        key = key_of(c.rung, c.placement)
        self.mgr.request(key, now)
        self.mgr.tick(now + 3600.0)
        self.mgr.events.clear()
        self.choice = c
        return c

    def set_network(self, net: NetworkState):
        self.net = net

    def _params(self, phase):
        return self.dp.get(phase) or self.dp.get("*") or DeadlineParams()

    def decide(self, x: PhaseInputs, now):
        """Phase + deadline + choice, and request the switch. Returns (phase, deadline_ms, choice)."""
        phase = self.det.update(x)
        changed = phase != self.phase
        dl = deadline_ms(x.gap_m, x.ego_speed, x.target_speed, self._params(phase))
        if getattr(self.policy, "wants_inputs", False):
            c = self.policy.choose(self.table, phase, self.net, dl, x=x)
        else:
            c = self.policy.choose(self.table, phase, self.net, dl)
        if c is not None:
            keep = False
            if self.sticky and not changed and self.choice is not None:
                cur = self.table.predict_ms(self.choice.rung, self.choice.placement, self.net)
                keep = cur is not None and cur <= dl      # current choice still meets the deadline: stay
            if keep:
                c = self.choice
            else:
                self.mgr.request(key_of(c.rung, c.placement), now,
                                 reason="phase:%s" % phase if changed else "deadline")
                self.choice = c
        if changed and self.prewarm and self.next_phase.get(phase):
            nxt = self.next_phase[phase]
            nc = self._prewarm_choice(nxt, x)
            if nc is not None:
                self.mgr.prewarm(key_of(nc.rung, nc.placement), now)
        z = x.ctx.get("zone")
        if self.prewarm and z in self.zone_prewarm and z not in self._zones_done:
            self._zones_done.add(z)
            nc = self._prewarm_choice(self.zone_prewarm[z], x)
            if nc is not None:
                self.mgr.prewarm(key_of(nc.rung, nc.placement), now)
        self.phase = phase
        return phase, dl, c, changed

    def _prewarm_choice(self, phase, x):
        """Model to warm for `phase`: the policy's own choice when it has one (arbiter_emp), else the table lookup at d_max."""
        pc = getattr(self.policy, "prewarm_choice", None)
        if pc is not None:
            c = pc(self.table, phase, self.net, x)
            if c is not None:
                return c
        return self.table.lookup(phase, self.net, self._params(phase).d_max_ms)

    def _e2e(self, actual_ms, key):
        """Measured model latency + client overhead + network RTT p90 (remote placements only)."""
        remote = self.table.placements[key.split("@")[1]].link == "remote"
        if getattr(self.mgr.slots[key].backend, "includes_net", False):
            remote = False                      # measured latency already contains the (emulated) network delay
        return actual_ms + self.table.d["overhead_ms"] + (self.net.rtt_p90_ms if remote else 0.0)

    def step(self, x: PhaseInputs, now, frame=None, frame_id=-1, wall=None):
        """One control tick: decide, route/infer the frame (if given), log. Returns the log row."""
        phase, dl, c, changed = self.decide(x, now)
        action, actual, key = "none", None, None
        if frame is not None:
            res = self.mgr.infer(frame, frame_id, now)
            action, key = res.action, res.key
            self.last_reply = res.reply if res.action == "infer" and res.ok else None
            if res.action == "infer":
                actual = res.latency_ms
                if not res.ok:
                    action = "error" if not res.stale else "stale"
            elif res.action == "drop":
                self._dropped += 1
            elif res.action == "hold":
                self._held += 1
        self.mgr.tick(now)
        pred = None
        if key:
            rung, pl = key.split("@")
            pred = self.table.predict_ms(rung, pl, self.net)
        p = self.mgr.pending
        row = {
            "tick": self.n, "sim_time": x.t, "wall_time": wall if wall is not None else time.time(),
            "frame_id": frame_id, "phase": phase, "phase_changed": changed, "ego_speed": x.ego_speed,
            "gap_m": x.gap_m, "ttc_s": x.ttc_s, "deadline_ms": dl, "net": self.net.name,
            "net_rtt_p90_ms": self.net.rtt_p90_ms,
            "rung": c.rung if c else None, "placement": c.placement if c else None,
            "choice_source": c.source if c else None, "choice_feasible": c.feasible if c else None,
            "action": action, "pred_p90_ms": pred, "actual_ms": actual,
            "deadline_met": None if actual is None else self._e2e(actual, key) <= dl,
            "switch_pending": p is not None, "switch_to": p.to_key if p else None,
            "frames_dropped_cum": self._dropped, "frames_held_cum": self._held,
        }
        self.n += 1
        if self.log:
            self.log.tick(row)
            self.log.switches(self.mgr.events)
        return row
