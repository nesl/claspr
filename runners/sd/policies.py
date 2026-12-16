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


class ArbiterEmpPolicy(ArbiterV0Policy):
    """Arbiter whose EMERGENCY choice comes from the MEASURED trigger behaviour (runners/sd/empirical.py): the (rung, placement) with the highest
    shrunk probability that the brake is received within t_crit = (gap - v^2/2a - margin)/v, from the SB / SB_long / Orin screens replayed under
    k=2 W=0.5 s. No deadline-feasibility gating and no 40 ms floor in EMERGENCY. FOLLOW and SURVEIL: as arbiter_v0."""
    name = "arbiter_emp"
    wants_inputs = True
    sticky = False

    def __init__(self, emp, hysteresis=0.10, default_gap_m=60.0, default_speed_mps=24.0):
        self.emp, self.hyst = emp, hysteresis
        self.default_gap, self.default_speed = default_gap_m, default_speed_mps
        self._last = None

    def _emergency(self, table, net, x):
        gap = x.gap_m if (x is not None and x.gap_m is not None) else self.default_gap
        v = x.ego_speed if (x is not None and x.ego_speed and x.ego_speed > 1.0) else self.default_speed
        cands = [(c.rung, c.placement) for c in table.candidates("EMERGENCY", net)]
        best, det = self.emp.select(cands, net.name, v, gap)
        if best is None:
            return None
        if self._last in [(d["rung"], d["placement"]) for d in det] and self._last != best:
            cur = next(d for d in det if (d["rung"], d["placement"]) == self._last)
            new = next(d for d in det if (d["rung"], d["placement"]) == best)
            if new["score"] - cur["score"] < self.hyst:
                best = self._last                         # hysteresis: do not flap for a marginal gain
        self._last = best
        c = next(c for c in table.candidates("EMERGENCY", net) if (c.rung, c.placement) == best)
        d = next(d for d in det if (d["rung"], d["placement"]) == best)
        c.source, c.feasible, c.detail = "emp", True, {"score": d["score"], "n": d["n"], "mean_lag_s": d["mean_lag_s"], "t_crit_s": d["t_crit_s"]}
        return c

    def choose(self, table, phase, net, deadline_ms, x=None):
        if phase == "EMERGENCY":
            c = self._emergency(table, net, x)
            if c is not None:
                return c
            c = table.compute_emergency(net, float("inf"))      # no table data for any candidate: expected-time-to-brake rule, no deadline gating
            if c is not None:
                return c
        return table.lookup(phase, net, deadline_ms)

    def prewarm_choice(self, table, phase, net, x):
        if phase == "EMERGENCY":
            return self._emergency(table, net, x)
        return None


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
    if name in ("arbiter", "arbiter_v0", "arbiter_emp", "always_device", "oracle", "rule_filled"):
        return True
    if name.startswith("fixed:"):
        return name.endswith("@device_orin")
    if name == "best_single_static":
        sel = selection or load_selection(cfg)
        return sel["choice"][condition]["placement"] == "device_orin"
    return False


def make_policy(name, cfg, condition=None, selection=None):
    import os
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
    if name == "arbiter_emp":
        from runners.sd import empirical
        import os as _os
        root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        ec = cfg.get("empirical", {})
        dp = cfg["arbiter"]["deadline"]["EMERGENCY"]
        tab = empirical.load_table(_os.path.join(root, ec.get("table", "results/summaries/sd_empirical_table.csv")))
        return ArbiterEmpPolicy(empirical.EmpiricalTable(tab, shrink_n=ec.get("shrink_n", 3.0), min_n=ec.get("min_n", 3),
                                                         decel=dp["decel"], margin_m=dp["margin_m"]))
    if name == "oracle":                                # runners/sd/oracle.py: knows reveal gap + true network schedule (T2 upper bound)
        from runners.sd.oracle import make_oracle
        return make_oracle(cfg, condition, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if name == "rule_filled":                           # runners/sd/rule_filled.py: table filled from specs only (T3)
        from runners.sd.rule_filled import make_rule_filled
        return make_rule_filled(cfg)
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
