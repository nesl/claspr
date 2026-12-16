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


class BestSingleStaticPolicy(FixedPolicy):
    """The single fixed (rung, placement) that the screen (runners/sd/screen.py) found best for this network condition.
    One choice for the whole drive, warm-started, like always_edge/always_device but chosen empirically per condition."""

    def __init__(self, selection, condition):
        c = selection["choice"][condition]
        super().__init__("best_single_static", c["rung"], c["placement"])
        self.condition = condition


def load_selection(cfg, root=None, path=None):
    import json
    import os
    root = root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = path or os.path.join(root, cfg.get("screen", {}).get("json", "results/SD/screen_best_single.json"))
    return json.load(open(path))


def uses_orin(name, cfg, condition=None, selection=None):
    """True when the policy can connect to the real Orin (decides whether the Orin lock/service is needed for its episodes)."""
    if name in ("arbiter", "arbiter_v0", "always_device"):
        return True
    if name.startswith("fixed:"):
        return name.endswith("@device_orin")
    if name == "best_single_static":
        sel = selection or load_selection(cfg)
        return sel["choice"][condition]["placement"] == "device_orin"
    return False


def make_policy(name, cfg, condition=None, selection=None):
    p = cfg["arbiter"].get("policies", {})
    if name == "best_single_static":
        return BestSingleStaticPolicy(selection or load_selection(cfg), condition)
    if name.startswith("fixed:"):                      # screen: fixed:<rung>@<placement>
        r, pl = name[6:].split("@")
        return FixedPolicy(name, r, pl)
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
