"""Policy `oracle`: the arbiter with perfect knowledge of the episode (upper bound for the T2 regret test, docs/sd_final_sweep.md section 7).

WHAT IT KNOWS (the arbiter does not):
  * the reveal: the obstacle appears at the bumper gap `reveal_gap_m` (SD.yaml phases.obstacle.obstacle.reveal_gap_m, set per episode by the
    sweep) and the ego cruises at `ego_cruise_speed_mps` (24 m/s) when it appears;
  * the condition schedule: the TRUE network of every phase. wifi / 5g: that profile throughout. dynamic: the schedule of
    SD.yaml network_conditions.dynamic (FOLLOW = the segment active from the start, EMERGENCY = the segment from `stage:cruise`, SURVEIL = the
    segment from `stage:wait`). The arbiter only sees the lagged NetObserver estimate; the oracle uses the profile's p50/p90 (not the
    per-request RTT samples, which nobody can know).
  * the phase order: its model for the next phase is prewarmed (prewarm_choice) with the choice it will make there, and it never re-decides
    inside a phase (sticky off, choice is a function of (phase, true network) only). It still pays the real switch cost.
WHAT IT DOES NOT KNOW: individual detections, per-request latency jitter, frame drops. It is an upper bound on information about the plan,
not a clairvoyant of the noise; regret to it is therefore a lower bound on the cost of online estimation.

HOW IT PICKS, per phase, among the candidates the table can serve (table.candidates(phase, true_net): rung_allow, placement_rungs, enabled):
  EMERGENCY  the empirical table (results/summaries/sd_empirical_table.csv, EmpiricalTable.select) at the TRUE network, the KNOWN reveal gap and
             cruise speed: highest shrunk P(trigger lag <= t_crit), t_crit = (gap - v^2/2a - margin)/v; if t_crit <= 0 (no stop possible, the
             usual case at 48-55 m and 24 m/s) the lowest measured mean lag. Candidates without empirical cells are not ranked by it; if no
             candidate has any, fall back to the profile table: minimum expected time-to-brake (table.expected_brake_ms, no deadline gating).
  FOLLOW     profile table: minimum predicted end-to-end p90 (lat_p90 + true RTT p90 + overhead; the FOLLOW score proxy of conflict_check).
  SURVEIL    profile table: largest person r50 (conflict_check.R50_PERSON_M) minus 1e-3 x predicted latency (latency breaks range ties).
The FOLLOW and SURVEIL rules are exactly the per-phase predicted-score optima of runners/sd/conflict_check.py (scoring.best_per_phase).
"""
import os

import yaml

from runners.sd.conflict_check import R50_PERSON_M, predicted_table
from runners.sd.network import NetworkState
from runners.sd.policies import ArbiterV0Policy
from runners.sd.scoring import PHASE_SCORE, best_per_phase

PHASE_STAGE = {"FOLLOW": "start", "EMERGENCY": "stage:cruise", "SURVEIL": "stage:wait"}   # schedule trigger that opens each phase


def phase_nets(cfg, condition, ncfg=None, base_dir=None):
    """{phase: true NetworkState} for episode condition `condition` (wifi | 5g | dynamic | any profile name)."""
    root = base_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "configs")
    ncfg = ncfg or yaml.safe_load(open(os.path.join(root, "network.yaml")))
    st = lambda n: NetworkState.from_config(n, ncfg, root)
    if condition != "dynamic":
        return {ph: st(condition) for ph in PHASE_STAGE}
    segs = cfg["network_conditions"]["dynamic"]
    out = {}
    for ph, trig in PHASE_STAGE.items():
        out[ph] = st(next((s["net"] for s in segs if s["from"] == trig), segs[0]["net"]))
    return out


def episode_knowledge(cfg):
    """(reveal_gap_m, cruise_speed_mps) of the obstacle phase of the (already scene/gap-edited) cfg."""
    for p in cfg["phases"]:
        if p["name"] == "obstacle":
            return p["obstacle"].get("reveal_gap_m"), float(p.get("ego_cruise_speed_mps", 24.0))
    return None, 24.0


class OraclePolicy(ArbiterV0Policy):
    name = "oracle"
    prewarm = True
    sticky = False
    wants_inputs = True

    def __init__(self, nets, reveal_gap_m, cruise_speed_mps, emp=None, default_gap_m=60.0):
        self.nets = nets                       # {phase: true NetworkState}
        self.gap = float(reveal_gap_m if reveal_gap_m is not None else default_gap_m)
        self.v = float(cruise_speed_mps)
        self.emp = emp                         # EmpiricalTable or None (then the profile rule is used)

    def _make(self, table, phase, tnet, key, source, detail=None):
        c = next(c for c in table.candidates(phase, tnet) if (c.rung, c.placement) == key)
        c.source, c.detail = source, detail
        return c

    def pick(self, table, phase, tnet):
        cands = table.candidates(phase, tnet)
        if not cands:
            return None
        keys = [(c.rung, c.placement) for c in cands]
        if phase == "EMERGENCY":
            if self.emp is not None:
                best, det = self.emp.select(keys, tnet.name, self.v, self.gap)
                if best is not None:
                    d = next(d for d in det if (d["rung"], d["placement"]) == best)
                    return self._make(table, phase, tnet, best, "oracle_emp", {"score": d["score"], "n": d["n"], "mean_lag_s": d["mean_lag_s"], "t_crit_s": d["t_crit_s"]})
            c = table.compute_emergency(tnet, float("inf"))
            if c is not None:
                c.source = "oracle_profile"
            return c
        pt = {k: v for k, v in predicted_table(table, tnet).items() if tuple(k.split("@")) in keys}
        b = best_per_phase(pt).get(phase)
        if b is None:
            return table.compute(phase, tnet, float("inf"))
        return self._make(table, phase, tnet, tuple(b.split("@")), "oracle_profile", {PHASE_SCORE[phase]: pt[b][PHASE_SCORE[phase]]})

    def choose(self, table, phase, net, deadline_ms, x=None):
        c = self.pick(table, phase, self.nets.get(phase, net))
        if c is not None:
            c.feasible = c.pred_ms <= deadline_ms
        return c

    def prewarm_choice(self, table, phase, net, x):
        return self.pick(table, phase, self.nets.get(phase, net))


def make_oracle(cfg, condition, root):
    from runners.sd import empirical
    ec = cfg.get("empirical", {})
    dp = cfg["arbiter"]["deadline"]["EMERGENCY"]
    path = os.path.join(root, ec.get("table", "results/summaries/sd_empirical_table.csv"))
    emp = None
    if os.path.exists(path):
        emp = empirical.EmpiricalTable(empirical.load_table(path), shrink_n=ec.get("shrink_n", 3.0), min_n=ec.get("min_n", 3),
                                       decel=dp["decel"], margin_m=dp["margin_m"])
    gap, v = episode_knowledge(cfg)
    return OraclePolicy(phase_nets(cfg, condition, base_dir=os.path.join(root, "configs")), gap, v, emp)
