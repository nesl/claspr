"""Policy `rule_filled`: a decision table filled by RULES from device / tier / network specs only, with no per-rung measurement of the target
tier (T3 of the approval tests: arbiter vs a rule-filled table on held-out tiers and conditions).

INPUTS (spec sheets, NOT profiles): per rung model size (params M, GFLOPs at 640 px; Ultralytics / paper numbers, approximate: only the order
matters), per tier nominal compute (TFLOPS class of the GPU) and a fixed per-request cost, per placement the link (local | remote) and per network
a nominal RTT p90 CLASS (NET_RTT_P90_MS: wifi 25, 5g 50, public cloud 150; round numbers, the traces are never read). The decision table's
profile latencies (lat_p90) are NOT used; the table is only asked which (rung, placement) the infrastructure can serve (rung_allow,
placement_rungs, enabled), which is a deployment fact, not a measurement.

ESTIMATE (est_service_ms): fixed_ms[tier] + GFLOPs / (TFLOPS[tier] * util * arch), arch = 0.15 for the transformer detector (gdino_tiny). util is a single prior (0.3) shared by all tiers; `fit_util` can set it
from measured rungs of OTHER tiers only (validation mode, holdout). e2e = service + RTT class (remote placements) + overhead_ms (12 ms, the
table's client overhead default).
RULES (the fill, per phase and network name):
  EMERGENCY  minimise the expected time to brake T = e2e + (k-1) * I + (1/q - 1) * I, I = max(frame period 100 ms, e2e), k = 2, q = hit-rate prior of
             the model SIZE class (>= 50 M params 0.9, >= 15 M 0.6, nano 0.15; priors, not measured); ties: fewer params.
  FOLLOW     minimise e2e among models with >= MIN_PARAMS_FOLLOW_M params (no nano models for gap keeping), ties: lower cost factor.
  SURVEIL    maximise model capacity (params) among choices with e2e <= the deadline passed in (fall back: all), ties: lower e2e.
`fill_table` returns the explicit {(phase, network): (rung, placement)} table; the policy looks it up by the network NAME it observes
(NetObserver reports the nearest known profile), so it is a table, not an online estimator: no RTT percentile, no sticky, no empirical data.

DISCLOSURE: the size-class q and the arch factor were set after a first validation pass showed the naive latency-only rule picked the nano model
for EMERGENCY and gdino_tiny for SURVEIL, so the offline agreement below is optimistic; the live episodes on held-out placements are the real test.

VALIDATION (`python -m runners.sd.rule_filled --validate [--holdout placement:device_orin | net:5g | placement:cloud]`): fills the table with rules
(utilisation fitted on the non-held-out placements when --fit), then on the held-out cells compares with the MEASURED references: the empirical
table pick (EMERGENCY, EmpiricalTable.select at the known gap and speed), the profile-table pick (conflict_check optima), predicted vs observed
service latency per rung, and the regret of the rule pick in observed expected time-to-brake.
"""
import argparse
import math
import os

import yaml

from runners.sd.network import NetworkState
from runners.sd.policies import ArbiterV0Policy

# rung -> (params_M, GFLOPs @640); spec-sheet approximations
MODEL_SPEC = {"yolo11n": (2.6, 6.5), "yolo11m": (20.1, 68.0), "yolo11x": (56.9, 194.9), "yoloworld": (110.0, 260.0), "gdino_tiny": (172.0, 300.0)}
# placement -> (tier name, nominal fp16 non-tensor TFLOPS of the GPU class, fixed per-request ms, cost factor). thor / h100: spec sheet only.
TIER_SPEC = {"edge_a6000": ("a6000", 38.7, 2.0, 1.0), "cloud": ("a6000", 38.7, 2.0, 1.5), "device_orin": ("orin", 10.6, 2.0, 0.6),
             "device_thor": ("thor", 16.0, 2.0, 0.6), "cloud_h100": ("h100", 134.0, 2.0, 1.5)}
NET_RTT_P90_MS = {"none": 0.0, "wifi": 25.0, "5g": 50.0, "public_cloud": 150.0}
CLOUD_PLACEMENTS = ("cloud", "cloud_h100")
UTIL_PRIOR = 0.3
ARCH_UTIL = {"gdino_tiny": 0.15}       # architecture class: transformer detectors reach a fraction of the CNN utilisation (relative factor on util)
# size class -> assumed per-frame hit rate q inside the working range (prior from the model-size class, NOT measured): params >= 50 M, >= 15 M, below
Q_CLASS = ((50.0, 0.9), (15.0, 0.6), (0.0, 0.15))
OVERHEAD_MS = 12.0
FRAME_PERIOD_MS = 100.0
K_TRIGGER = 2
MIN_PARAMS_FOLLOW_M = 15.0


def est_service_ms(rung, placement, util=UTIL_PRIOR):
    tier = TIER_SPEC.get(placement)
    spec = MODEL_SPEC.get(rung)
    if tier is None or spec is None:
        return None
    return tier[2] + spec[1] / (tier[1] * util * ARCH_UTIL.get(rung, 1.0))


def rtt_class_ms(placement, net_name, link):
    if link != "remote":
        return 0.0
    if placement in CLOUD_PLACEMENTS:
        return NET_RTT_P90_MS["public_cloud"]
    return NET_RTT_P90_MS.get(net_name, NET_RTT_P90_MS["wifi"])


def est_e2e_ms(rung, placement, net_name, link, util=UTIL_PRIOR):
    s = est_service_ms(rung, placement, util)
    return None if s is None else s + rtt_class_ms(placement, net_name, link) + OVERHEAD_MS


def q_class(rung):
    p = MODEL_SPEC[rung][0]
    return next(q for (lo, q) in Q_CLASS if p >= lo)


def est_t_brake_ms(e2e, rung=None):
    """k results needed + the expected wait for a positive frame (1/q - 1 further results, q from the model size class)."""
    i = max(FRAME_PERIOD_MS, e2e)
    return e2e + (K_TRIGGER - 1) * i + ((1.0 / q_class(rung) - 1.0) * i if rung else 0.0)


def fit_util(measured, placements):
    """Geometric-mean utilisation from MEASURED service p90 (ms) of the given placements: {(rung, placement): lat_p90_ms}."""
    xs = []
    for (r, p), ms in measured.items():
        if p in placements and r in MODEL_SPEC and p in TIER_SPEC and ms > TIER_SPEC[p][2]:
            xs.append(math.log(MODEL_SPEC[r][1] / (TIER_SPEC[p][1] * (ms - TIER_SPEC[p][2]))))
    return math.exp(sum(xs) / len(xs)) if xs else UTIL_PRIOR


def rule_pick(phase, cands, net_name, deadline_ms, util=UTIL_PRIOR):
    """cands: [(rung, placement, link)] -> (rung, placement) or None. Deterministic; name order breaks remaining ties."""
    sc = []
    for (r, p, link) in cands:
        e = est_e2e_ms(r, p, net_name, link, util)
        if e is not None:
            sc.append((r, p, e, MODEL_SPEC[r][0], TIER_SPEC[p][3]))
    if not sc:
        return None
    if phase == "EMERGENCY":
        k = min(sc, key=lambda s: (est_t_brake_ms(s[2], s[0]), s[3], s[0], s[1]))
    elif phase == "FOLLOW":
        pool = [s for s in sc if s[3] >= MIN_PARAMS_FOLLOW_M] or sc
        k = min(pool, key=lambda s: (s[2], s[4], s[0], s[1]))
    else:
        pool = [s for s in sc if s[2] <= deadline_ms] or sc
        k = min(pool, key=lambda s: (-s[3], s[2], s[0], s[1]))
    return k[0], k[1]


def fill_table(links, phases, nets, deadlines, util=UTIL_PRIOR):
    """The explicit rule-filled table {(phase, net_name): (rung, placement)}; links: {(rung, placement): 'local'|'remote'}."""
    cands = [(r, p, l) for (r, p), l in links.items()]
    return {(ph, n): rule_pick(ph, cands, n, deadlines.get(ph, 1e9), util) for ph in phases for n in nets}


def served_links(table, phase, net):
    return {(c.rung, c.placement): table.placements[c.placement].link for c in table.candidates(phase, net)}


class RuleFilledPolicy(ArbiterV0Policy):
    name = "rule_filled"
    prewarm = True
    sticky = False

    def __init__(self, util=UTIL_PRIOR):
        self.util = util

    def _choice(self, table, phase, net, deadline_ms):
        cands = table.candidates(phase, net)
        pick = rule_pick(phase, [(c.rung, c.placement, table.placements[c.placement].link) for c in cands], net.name, deadline_ms, self.util)
        if pick is None:
            return None
        c = next(c for c in cands if (c.rung, c.placement) == pick)
        e = est_e2e_ms(c.rung, c.placement, net.name, table.placements[c.placement].link, self.util)
        c.pred_ms, c.feasible, c.source = e, e <= deadline_ms, "rule_filled"       # the rule's estimate replaces the profile prediction
        c.accuracy = MODEL_SPEC[c.rung][0] / 100.0
        c.detail = {"est_service_ms": est_service_ms(c.rung, c.placement, self.util), "est_t_brake_ms": est_t_brake_ms(e, c.rung)}
        return c

    def choose(self, table, phase, net, deadline_ms):
        return self._choice(table, phase, net, deadline_ms)


def make_rule_filled(cfg):
    return RuleFilledPolicy(cfg.get("rule_filled", {}).get("util", UTIL_PRIOR))


# ---------------------------------------------------------------------------------------------- validation
def _ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(o):
        r[i] = float(k)
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def validate(table, nets, emp, holdout=None, fit=False, gap_m=50.0, speed_mps=24.0, deadlines=None):
    """Held-out evaluation. holdout: None | 'placement:<name>' | 'net:<name>'. nets: {name: NetworkState} (measured traces: reference only).
    Returns dict(latency=[rows], cells=[rows], summary=dict)."""
    deadlines = deadlines or {"FOLLOW": 500.0, "EMERGENCY": 250.0, "SURVEIL": 1000.0}
    kind, _, val = (holdout or "").partition(":")
    ho_pl = {val} if kind == "placement" else set()
    ho_net = {val} if kind == "net" else set()
    ref_net = next(iter(nets.values()))
    allk = served_links(table, "EMERGENCY", ref_net)
    for ph in ("FOLLOW", "SURVEIL"):
        allk.update(served_links(table, ph, ref_net))
    meas = {k: table.profiles.get(*k).lat_p90_ms for k in allk if table.profiles.get(*k)}
    train = {p for (_, p) in allk if p not in ho_pl}
    util = fit_util(meas, train) if fit else UTIL_PRIOR
    lat = []
    for (r, p), l in sorted(allk.items()):
        if (not ho_pl or p in ho_pl) and (r, p) in meas and r in MODEL_SPEC:
            pr = est_service_ms(r, p, util)
            lat.append({"rung": r, "placement": p, "pred_ms": pr, "obs_p90_ms": meas[(r, p)], "ratio": pr / meas[(r, p)]})
    cells, agree_emp, agree_prof, regrets = [], [], [], []
    from runners.sd.conflict_check import predicted_table
    from runners.sd.scoring import best_per_phase
    for n, ns in nets.items():
        if ho_net and n not in ho_net:
            continue
        for ph in ("FOLLOW", "EMERGENCY", "SURVEIL"):
            links = served_links(table, ph, ns)
            pick = rule_pick(ph, [(r, p, l) for (r, p), l in links.items()], n, deadlines[ph], util)
            if ho_pl and (pick is None or pick[1] not in ho_pl):
                held = {k: v for k, v in links.items() if k[1] in ho_pl}       # evaluate only the held-out tier's own ranking
                pick = rule_pick(ph, [(r, p, l) for (r, p), l in held.items()], n, deadlines[ph], util) if held else None
                links = held
            pt = {k: v for k, v in predicted_table(table, ns).items() if tuple(k.split("@")) in links}
            prof = best_per_phase(pt).get(ph)
            emp_pick = None
            if ph == "EMERGENCY" and emp is not None:
                emp_pick, _ = emp.select(list(links), n, speed_mps, gap_m)
            tb = {k: table.expected_brake_ms(k[0], k[1], ns)["t_brake_ms"] for k in links if table.expected_brake_ms(k[0], k[1], ns)}
            reg = None
            if ph == "EMERGENCY" and pick in tb and tb:
                reg = tb[pick] - min(tb.values())
                regrets.append(reg)
            row = {"phase": ph, "net": n, "rule": "%s@%s" % pick if pick else None, "profile_best": prof, "emp_best": "%s@%s" % emp_pick if emp_pick else None,
                   "agree_profile": (prof == ("%s@%s" % pick)) if pick and prof else None,
                   "agree_emp": (("%s@%s" % emp_pick) == ("%s@%s" % pick)) if (pick and emp_pick) else None, "regret_t_brake_ms": reg}
            cells.append(row)
            if row["agree_profile"] is not None:
                agree_prof.append(row["agree_profile"])
            if row["agree_emp"] is not None:
                agree_emp.append(row["agree_emp"])
    rho = spearman([x["pred_ms"] for x in lat], [x["obs_p90_ms"] for x in lat])
    summ = {"holdout": holdout or "none", "util": util, "fit": fit, "n_cells": len(cells),
            "agree_profile": "%d/%d" % (sum(agree_prof), len(agree_prof)), "agree_emp": "%d/%d" % (sum(agree_emp), len(agree_emp)),
            "mean_regret_t_brake_ms": (sum(regrets) / len(regrets)) if regrets else None, "spearman_latency": rho}
    return {"latency": lat, "cells": cells, "summary": summ}


def report_md(res):
    s = res["summary"]
    o = ["### holdout `%s`, utilisation %.3f (%s)" % (s["holdout"], s["util"], "fitted on the other placements" if s["fit"] else "prior"), "",
         "agreement with profile optimum %s, with empirical-table pick %s, mean EMERGENCY regret in expected T_brake %s ms, Spearman(pred, observed service p90) %s" % (
             s["agree_profile"], s["agree_emp"], "n/a" if s["mean_regret_t_brake_ms"] is None else "%.1f" % s["mean_regret_t_brake_ms"],
             "n/a" if s["spearman_latency"] is None else "%.2f" % s["spearman_latency"]), "",
         "| rung@placement | predicted service ms | observed p90 ms | pred/obs |", "|---|---|---|---|"]
    o += ["| %s@%s | %.1f | %.1f | %.2f |" % (x["rung"], x["placement"], x["pred_ms"], x["obs_p90_ms"], x["ratio"]) for x in res["latency"]]
    o += ["", "| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |", "|---|---|---|---|---|---|---|---|"]
    o += ["| %(phase)s | %(net)s | %(rule)s | %(profile_best)s | %(emp_best)s | %(agree_profile)s | %(agree_emp)s | %(regret_t_brake_ms)s |" % c for c in res["cells"]]
    return "\n".join(o)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--holdout", action="append", default=None, help="placement:<name> or net:<name>; repeatable; default: none + every placement + every net")
    ap.add_argument("--fit", action="store_true", help="fit the utilisation on the non-held-out placements' measured service p90")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from runners.sd import empirical
    from runners.sd.build import ROOT, load_cfg
    from runners.sd.table import DecisionTable
    cfg = load_cfg(extra_infra=True)
    tc = dict(cfg["decision_table"])
    tc.update(cfg["timed"]["table"])
    table = DecisionTable.from_yaml(tc, os.path.join(ROOT, "results", "summaries"))
    ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
    nets = {n: NetworkState.from_config(n, ncfg, os.path.join(ROOT, "configs")) for n in ("wifi", "5g")}
    ec = cfg.get("empirical", {})
    dp = cfg["arbiter"]["deadline"]["EMERGENCY"]
    emp = empirical.EmpiricalTable(empirical.load_table(os.path.join(ROOT, ec["table"])), shrink_n=ec.get("shrink_n", 3.0),
                                   min_n=ec.get("min_n", 3), decel=dp["decel"], margin_m=dp["margin_m"])
    hos = a.holdout or [None, "placement:device_orin", "placement:edge_a6000", "placement:cloud", "net:5g", "net:wifi"]
    out = []
    for h in hos:
        for fit in ((False, True) if (h and h.startswith("placement:") and not a.fit) else (a.fit,)):
            out.append(report_md(validate(table, nets, emp, h, fit)))
    txt = "\n\n".join(out)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
