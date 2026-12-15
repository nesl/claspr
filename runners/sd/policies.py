"""Selection policies for the SD episodes: the arbiter and three baselines.

    arbiter          decision table lookup per phase/deadline, sticky, with prewarm (the default Arbiter behaviour)
    always_edge      one fixed edge rung for the whole drive (default yolo11x@edge_a6000)
    always_device    one fixed device rung for the whole drive (default yolo11m@device_orin)
    static_phase     best fixed choice per phase from the profile table at a NOMINAL deadline per phase; changes only when
                     the phase label changes (reactive switch, no prewarm, no deadline adaptation)
A policy returns a table `Choice` for (phase, deadline, net). All baselines load their first model before the episode
starts (warm start) so only the arbiter and static_phase pay switch costs later.
"""
from runners.sd.table import Choice


class Policy:
    name = "policy"
    prewarm = False
    sticky = True

    def choose(self, table, phase, net, deadline_ms):
        raise NotImplementedError

    def initial(self, table, net, phase="FOLLOW", deadline_ms=None):
        return self.choose(table, phase, net, deadline_ms if deadline_ms is not None else 500.0)


class ArbiterV0Policy(Policy):
    """First arbiter: table lookup per phase (EMERGENCY: highest det_rate_visible rung that meets the deadline)."""
    name = "arbiter_v0"
    prewarm = True

    def choose(self, table, phase, net, deadline_ms):
        return table.lookup(phase, net, deadline_ms)


class ArbiterPolicy(ArbiterV0Policy):
    """Arbiter with the EMERGENCY expected-time-to-brake rule; other phases as arbiter_v0."""
    name = "arbiter"

    def choose(self, table, phase, net, deadline_ms):
        if phase == "EMERGENCY":
            c = table.compute_emergency(net, deadline_ms)
            if c is not None:
                return c
        return table.lookup(phase, net, deadline_ms)


class FixedPolicy(Policy):
    def __init__(self, name, rung, placement):
        self.name, self.rung, self.placement = name, rung, placement

    def choose(self, table, phase, net, deadline_ms):
        pred = table.predict_ms(self.rung, self.placement, net)
        return Choice(self.rung, self.placement, pred if pred is not None else float("nan"),
                      pred is not None and pred <= deadline_ms, table.accuracy(self.rung, self.placement, phase),
                      table.cost(self.rung, self.placement), "fixed")


class StaticPhasePolicy(Policy):
    name = "static_phase"

    def __init__(self, nominal_ms):
        self.nominal = nominal_ms
        self._cache = {}

    def choose(self, table, phase, net, deadline_ms):
        if phase not in self._cache:
            c = table.compute(phase, net, self.nominal[phase])
            self._cache[phase] = c
            if c is not None:
                c.source = "static_phase"
        return self._cache[phase]


def make_policy(name, cfg):
    p = cfg["arbiter"].get("policies", {})
    if name == "arbiter":
        return ArbiterPolicy()
    if name == "arbiter_v0":
        return ArbiterV0Policy()
    if name == "always_edge":
        c = p.get("always_edge", {"rung": "yolo11x", "placement": "edge_a6000"})
        return FixedPolicy("always_edge", c["rung"], c["placement"])
    if name == "always_device":
        c = p.get("always_device", {"rung": "yolo11m", "placement": "device_orin"})
        return FixedPolicy("always_device", c["rung"], c["placement"])
    if name == "static_phase":
        return StaticPhasePolicy(p.get("static_phase", {}).get("nominal_deadline_ms",
                                                              {"FOLLOW": 500, "EMERGENCY": 150, "SURVEIL": 1000}))
    raise ValueError(name)
