"""Piecewise network schedule inside ONE episode, the emulator that applies it, and the arbiter's (lagged) observation of it.

Schedule (SD.yaml `network_conditions.dynamic`): list of segments, each {from: "start" | "stage:<name>" | "t:<seconds>", net: <profile>}.
A segment is active from the first moment its trigger holds until the next segment's trigger holds. Default `dynamic`:
wifi until the ego enters the `cruise` stage (leader gone, hazard approach), `5g` p90-like degradation from there until the
`wait` stage (stopped at the obstacle), then wifi. Justification: the degradation starts exactly when the EMERGENCY phase begins, so
the choice made for FOLLOW under wifi (an edge rung) is wrong for the phase that needs the lowest time-to-brake; it recovers before
SURVEIL, so the arbiter's return path is exercised too.

NetEmulator: holds the delay trace of every profile, `update(stage, t)` selects the active profile; `sample()` returns the next RTT (ms)
of the active profile's trace (used by TcpBackend through `delay_source`, one sample per request, half each way).
NetObserver: what the ARBITER knows. It is NOT told the schedule. It sees (a) the measured RTT of each remote request
(reply latency minus the server processing time, i.e. what the client can measure) and (b) a 1 Hz probe of the link (a small ping through the
same emulated link, so the estimate stays alive while the policy is on the local Orin; the emulator's sample for the active profile).
Samples become visible after `lag_s` (default 0.5 s: the measurement is delivered late); the estimate is the p50/p90 of the samples seen in the
last `window_s` (default 3 s); with no samples yet the nominal profile at start is used. The reported profile NAME is the nearest known profile
by p50 (only used by explicit table rows; the EMERGENCY rule reads the percentiles).
"""
import bisect
import os
from collections import deque

import numpy as np

from runners.sd.network import NetworkState

DEFAULT_DYNAMIC = [{"from": "start", "net": "wifi"}, {"from": "stage:cruise", "net": "5g"}, {"from": "stage:wait", "net": "wifi"}]


class NetSchedule:
    def __init__(self, segments=None):
        self.segments = list(segments or DEFAULT_DYNAMIC)
        self.reset()

    def reset(self):
        self.active = 0
        self.history = []          # (t, profile)

    def update(self, stage, t):
        """Advance to the latest segment whose trigger has held; returns the active profile name."""
        for i in range(self.active + 1, len(self.segments)):
            f = self.segments[i]["from"]
            if (f.startswith("stage:") and stage == f[6:]) or (f.startswith("t:") and t >= float(f[2:])):
                self.active = i
        name = self.segments[self.active]["net"]
        if not self.history or self.history[-1][1] != name:
            self.history.append((t, name))
        return name

    @property
    def profile(self):
        return self.segments[self.active]["net"]


class NetEmulator:
    """Per-profile delay traces + the active profile. Not thread-shared: the loop is single threaded."""

    def __init__(self, traces, schedule, seed=0):
        self.traces = {k: list(v) for k, v in traces.items() if v}
        self.schedule = schedule
        rng = np.random.RandomState(seed)
        self.idx = {k: int(rng.randint(len(v))) for k, v in self.traces.items()}
        self.last_rtt = 0.0
        self.profile = schedule.profile

    def update(self, stage, t):
        self.profile = self.schedule.update(stage, t)
        return self.profile

    def sample(self):
        tr = self.traces.get(self.profile)
        if not tr:
            return 0.0
        i = self.idx[self.profile]
        self.idx[self.profile] = i + 1
        self.last_rtt = tr[i % len(tr)]
        return self.last_rtt


class NetObserver:
    def __init__(self, nominal: NetworkState, profiles=None, lag_s=0.5, window_s=3.0, probe_hz=1.0):
        self.nominal, self.lag_s, self.window_s, self.probe_period = nominal, lag_s, window_s, 1.0 / probe_hz
        self.profiles = profiles or {}              # name -> NetworkState (for nearest-profile naming)
        self.samples = deque()                      # (t_visible, rtt_ms)
        self._last_probe = -1e9

    def observe_rtt(self, t, rtt_ms):
        """A measured RTT (ms) taken at time t; visible to the arbiter from t + lag."""
        if rtt_ms is not None and rtt_ms >= 0:
            self.samples.append((t + self.lag_s, float(rtt_ms)))

    def maybe_probe(self, t, emu):
        if t - self._last_probe >= self.probe_period:
            self._last_probe = t
            self.observe_rtt(t, emu.sample())

    def state(self, now):
        vis = [r for (tv, r) in self.samples if tv <= now and tv >= now - self.window_s]
        while self.samples and self.samples[0][0] < now - 4 * self.window_s:
            self.samples.popleft()
        if not vis:
            return self.nominal
        p50, p90 = float(np.percentile(vis, 50)), float(np.percentile(vis, 90))
        name = self.nominal.name
        if self.profiles:
            name = min(self.profiles.values(), key=lambda s: abs(s.rtt_p50_ms - p50)).name
        return NetworkState(name, p50, p90)


def load_traces(network_cfg, base_dir, names):
    out = {}
    for n in names:
        tr = network_cfg["profiles"][n].get("trace")
        out[n] = [float(x) for x in open(os.path.join(base_dir, tr)).read().split()] if tr else []
    return out
