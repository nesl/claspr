"""Decision table: (phase, network state, deadline) -> (rung, placement), plus the feasibility rule.

Feasibility of a candidate (rung, placement) under deadline D:
    pred_ms = lat_p90(rung, placement) * safety + rtt_p90(network, placement) + overhead_ms(placement)  <=  D
rtt is 0 for placements with link: local. overhead_ms covers client JPEG/encode, (de)serialisation and
frame-age-at-send (client side), default from `defaults.overhead_ms`.
Choice: most accurate feasible candidate (accuracy metric per phase). Candidates within `acc_tie_eps` of the best
accuracy are tie-broken by cost (gpu_mem_mb/1000 * placement.cost_factor, a PLACEHOLDER for energy/GPU cost),
then by lower predicted latency. If nothing is feasible the fastest candidate is returned with feasible=False.

Explicit rows (YAML `rows:`) are matched first-to-last on phase, network, deadline_ms [lo, hi); a matching row
is accepted only if its choice is feasible when `validate_rows` is on, otherwise the computed choice is used
(source = "computed_fallback"). With no matching row the computed choice is used (source = "computed").
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml

from runners.sd.network import NetworkState
from runners.sd.profile import ProfileSource


@dataclass
class Placement:
    name: str
    link: str = "local"            # local | remote
    cost_factor: float = 1.0       # placeholder energy/GPU cost multiplier
    enabled: bool = True
    source: str = "a6000"          # profile source: a6000 | orin
    fallback_scale: Optional[float] = None
    extras_scale: float = 1.0      # latency multiplier for rungs given in YAML extras (Orin emulation)
    port: Optional[int] = None
    rung_map: Optional[dict] = None   # profile-file rung name -> arbiter rung name (None value = ignore)
    rtt_p90_ms: Optional[float] = None   # fixed link RTT p90 for this placement (cloud: public_cloud trace), overrides the episode network


@dataclass
class Choice:
    rung: str
    placement: str
    pred_ms: float
    feasible: bool
    accuracy: float
    cost: float
    source: str                    # row:<i> | computed | computed_fallback | emergency_rule | none
    detail: Optional[dict] = None  # emergency rule: expected time-to-brake terms (ms)


@dataclass
class Row:
    phase: str = "*"
    network: str = "*"
    deadline_ms: tuple = (0.0, float("inf"))
    rung: str = ""
    placement: str = ""

    def matches(self, phase, net_name, deadline):
        return (self.phase in ("*", phase) and self.network in ("*", net_name)
                and self.deadline_ms[0] <= deadline < self.deadline_ms[1])


class DecisionTable:
    def __init__(self, profiles: ProfileSource, placements: Dict[str, Placement], rows: List[Row] = None,
                 defaults: dict = None, phase_accuracy: dict = None, rung_allow: dict = None,
                 placement_rungs: dict = None):
        self.profiles = profiles
        self.placements = placements
        self.rows = rows or []
        d = {"overhead_ms": 12.0, "safety": 1.0, "acc_tie_eps": 0.02, "validate_rows": True,
             "accuracy_metric": "det_rate_visible",
             # EMERGENCY expected-time-to-brake rule (see docs/sd_design.md section 14)
             "trigger_k": 2, "frame_period_ms": 100.0, "q_floor": 0.05, "reliability_weight": 1.0,
             "phantom_weight_ms": 1000.0, "phantom_rate": {},
             "emergency_range_m": 60.0, "q_within_r50": 0.5, "r50_m": {}}
        d.update(defaults or {})
        self.d = d
        self.phase_accuracy = phase_accuracy or {}   # phase -> {rung: acc} overrides (priors)
        self.rung_allow = rung_allow or {}           # phase -> list of rungs allowed in that phase
        self.placement_rungs = placement_rungs or {}  # placement -> rungs actually served there (live runs)

    # ---- construction -------------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path_or_dict, summaries_dir, base_dir=None):
        cfg = path_or_dict
        if isinstance(path_or_dict, str):
            with open(path_or_dict) as fh:
                cfg = yaml.safe_load(fh)
        cfg = cfg.get("decision_table", cfg)
        pl = {k: Placement(name=k, **v) for k, v in cfg["placements"].items()}
        ps = ProfileSource.from_dir(
            summaries_dir, {k: {"source": v.source, "fallback_scale": v.fallback_scale, "extras_scale": v.extras_scale, "rung_map": v.rung_map} for k, v in pl.items()},
            extras=cfg.get("rungs", []))
        rows = []
        for r in cfg.get("rows", []):
            r = dict(r)
            if "deadline_ms" in r:
                r["deadline_ms"] = tuple(float(x) for x in r["deadline_ms"])
            rows.append(Row(**r))
        return cls(ps, pl, rows, cfg.get("defaults"), cfg.get("phase_accuracy"), cfg.get("rung_allow"),
                   cfg.get("placement_rungs"))

    # ---- evaluation ---------------------------------------------------------------------------
    def predict_ms(self, rung, placement, net: NetworkState):
        p = self.profiles.get(rung, placement)
        pl = self.placements[placement]
        if p is None or not pl.enabled:
            return None
        rtt = (pl.rtt_p90_ms if pl.rtt_p90_ms is not None else net.rtt_p90_ms) if pl.link == "remote" else 0.0
        return p.lat_p90_ms * self.d["safety"] + rtt + self.d["overhead_ms"]

    def accuracy(self, rung, placement, phase):
        ov = self.phase_accuracy.get(phase, {}).get(rung)
        if ov is not None:
            return ov
        p = self.profiles.get(rung, placement)
        return p.accuracy.get(self.d["accuracy_metric"], 0.0) if p else 0.0

    def cost(self, rung, placement):
        p = self.profiles.get(rung, placement)
        return (p.gpu_mem_mb / 1000.0 if p else 0.0) * self.placements[placement].cost_factor

    def candidates(self, phase, net):
        out = []
        for (rung, pl) in self.profiles.profiles:
            allow = self.rung_allow.get(phase)
            if allow and rung not in allow:
                continue
            pr = self.placement_rungs.get(pl)
            if pr is not None and rung not in pr:
                continue
            pred = self.predict_ms(rung, pl, net)
            if pred is None:
                continue
            out.append(Choice(rung, pl, pred, True, self.accuracy(rung, pl, phase), self.cost(rung, pl), "computed"))
        return out

    def compute(self, phase, net, deadline_ms) -> Optional[Choice]:
        cands = self.candidates(phase, net)
        if not cands:
            return None
        feas = [c for c in cands if c.pred_ms <= deadline_ms]
        if not feas:
            c = min(cands, key=lambda c: c.pred_ms)
            c.feasible, c.source = False, "computed"
            return c
        best = max(c.accuracy for c in feas)
        top = [c for c in feas if c.accuracy >= best - self.d["acc_tie_eps"]]
        return min(top, key=lambda c: (c.cost, c.pred_ms))

    def expected_brake_ms(self, rung, placement, net: NetworkState):
        """Expected time from the obstacle becoming detectable to the brake trigger firing, for one choice (ms):
            T = L90 + RTT90 + overhead            service p90 (incl. preprocessing) + network p90 (remote only) + client overhead
              + (k-1) * I90                       the trigger needs k positive results; I90 = p90 inter-result interval
              + w_rel * (1/q - 1) * I90           expected wait for a positive frame: q = per-frame detection rate of the rung at the emergency range (r50 rule, see defaults)
              + w_ph * phantom_rate(rung)         reliability penalty for false positives (expressed as ms)
        I90 = max(frame_period, L90 + RTT90 + overhead): one frame in flight, a new frame every frame_period."""
        pred = self.predict_ms(rung, placement, net)
        if pred is None:
            return None
        d = self.d
        i90 = max(d["frame_period_ms"], pred)
        r50 = d["r50_m"].get(rung)
        if r50 is not None and d["emergency_range_m"] <= r50:
            q = d["q_within_r50"]          # inside the rung's r50 range at least half of the frames are true hits
        else:
            q = max(self.accuracy(rung, placement, "EMERGENCY"), d["q_floor"])   # whole-range rate beyond r50 / no r50
        q = min(q, 1.0)
        wait = (d["trigger_k"] - 1) * i90
        rel = d["reliability_weight"] * (1.0 / q - 1.0) * i90
        ph = d["phantom_weight_ms"] * float(d["phantom_rate"].get(rung, 0.0))
        return {"service_net_ms": pred, "i90_ms": i90, "q": q, "k_wait_ms": wait, "miss_wait_ms": rel, "phantom_ms": ph,
                "t_brake_ms": pred + wait + rel + ph}

    def compute_emergency(self, net: NetworkState, deadline_ms) -> Optional[Choice]:
        """Minimise the expected time-to-brake among candidates whose predicted latency meets the deadline; if none does,
        minimise it over all candidates (the deadline cannot be met, take the fastest overall)."""
        best = []
        for c in self.candidates("EMERGENCY", net):
            e = self.expected_brake_ms(c.rung, c.placement, net)
            if e is None:
                continue
            c.detail, c.source = e, "emergency_rule"
            c.feasible = c.pred_ms <= deadline_ms
            best.append(c)
        if not best:
            return None
        feas = [c for c in best if c.feasible] or best
        return min(feas, key=lambda c: (c.detail["t_brake_ms"], c.cost))

    def lookup(self, phase, net: NetworkState, deadline_ms) -> Optional[Choice]:
        for i, r in enumerate(self.rows):
            if r.matches(phase, net.name, deadline_ms):
                pred = self.predict_ms(r.rung, r.placement, net)
                ok = pred is not None and pred <= deadline_ms
                if ok or (pred is not None and not self.d["validate_rows"]):
                    return Choice(r.rung, r.placement, pred, ok, self.accuracy(r.rung, r.placement, phase),
                                  self.cost(r.rung, r.placement), "row:%d" % i)
                c = self.compute(phase, net, deadline_ms)
                if c:
                    c.source = "computed_fallback"
                return c
        return self.compute(phase, net, deadline_ms)

    def compile_rows(self, phases, nets, deadlines):
        """Materialise the computed choice on a grid as explicit rows (for review/inspection)."""
        out = []
        edges = sorted(deadlines)
        for ph in phases:
            for n in nets:
                for lo, hi in zip([0.0] + edges, edges + [float("inf")]):
                    c = self.compute(ph, n, lo if lo > 0 else (edges[0] / 2))
                    if c:
                        out.append({"phase": ph, "network": n.name, "deadline_ms": [lo, hi],
                                    "rung": c.rung, "placement": c.placement, "feasible": c.feasible})
        return out
