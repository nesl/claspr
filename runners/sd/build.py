"""Assemble an Arbiter from configs/scenarios/SD.yaml."""
import os

import yaml

from runners.sd.arbiter import Arbiter
from runners.sd.arbiter_log import ArbiterLogger
from runners.sd.backends import FakeBackend
from runners.sd.deadline import DeadlineParams
from runners.sd.network import NetworkState
from runners.sd.phases import PhaseParams, RuleDetector
from runners.sd.switching import SwitchManager, SwitchPolicy
from runners.sd.table import DecisionTable

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SUMMARIES = os.path.join(ROOT, "results", "summaries")


def load_cfg(path=None):
    with open(path or os.path.join(ROOT, "configs", "scenarios", "SD.yaml")) as fh:
        return yaml.safe_load(fh)


def fake_factory(table, load_scale=1.0, jitter=0.1, seed=0, realtime=False):
    """FakeBackend per key from the profile table: base latency = p50, load = measured load time * load_scale."""
    def make(key):
        rung, pl = key.split("@")
        p = table.profiles.get(rung, pl)
        base = p.lat_p50_ms if p else 20.0
        return FakeBackend(key, load_ms=(p.load_ms if p else 1000.0) * load_scale, cold_ms=p.cold_start_ms if p else 0.0,
                           base_ms=base, jitter_ms=base * jitter, seed=seed, realtime=realtime)
    return make


def build_arbiter(cfg, summaries_dir=None, net_name=None, factory=None, out_dir=None, load_scale=1.0,
                  table_overrides=None, extra_meta=None, policy=None):
    summaries_dir = summaries_dir or DEFAULT_SUMMARIES
    tcfg = dict(cfg["decision_table"])
    if table_overrides:
        tcfg.update(table_overrides)
    table = DecisionTable.from_yaml(tcfg, summaries_dir)
    a = cfg["arbiter"]
    net_name = net_name or a.get("net_default", "none")
    ncfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "network.yaml")))
    net = NetworkState.from_config(net_name, ncfg, os.path.join(ROOT, "configs"))
    dp = {k: DeadlineParams(**v) for k, v in a["deadline"].items()}
    det = RuleDetector(PhaseParams(**a["phase_detector"]))
    mgr = SwitchManager(factory or fake_factory(table, load_scale), SwitchPolicy(**a["switching"]))
    log = ArbiterLogger(out_dir) if out_dir else None
    arb = Arbiter(det, table, mgr, net, dp, a.get("next_phase"), log, zone_prewarm=a.get("zone_prewarm"), policy=policy)
    if log:
        log.meta({**(extra_meta or {}), "switching": a["switching"], "deadline": a["deadline"], "phase_detector": a["phase_detector"],
                  "net": net.__dict__, "profiles_loaded": table.profiles.loaded, "placement_profile_source": table.profiles.placement_source, "table_defaults": table.d,
                  "rows": [r.__dict__ for r in table.rows], "placements": {k: v.__dict__ for k, v in table.placements.items()},
                  "emulated_placements": [k for k, v in table.profiles.placement_source.items() if v.startswith("emulated")]})
    return arb, table
