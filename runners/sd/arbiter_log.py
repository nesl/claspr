"""Arbiter logs, written next to ticks.csv in results/SD/<run_id>/ (see docs/log_schema.md, SD section).

arbiter_ticks.csv    one row per arbiter step (join to ticks.csv on sim_time / frame_id)
arbiter_switches.csv one row per completed switch
arbiter_meta.json    resolved arbiter config (policies, table path, profile files, network state)
"""
import csv
import json
import os

TICK_FIELDS = [
    "tick", "sim_time", "wall_time", "frame_id", "phase", "phase_changed", "ego_speed", "gap_m", "ttc_s",
    "deadline_ms", "net", "net_rtt_p90_ms", "rung", "placement", "choice_source", "choice_feasible",
    "action", "pred_p90_ms", "actual_ms", "deadline_met", "switch_pending", "switch_to",
    "frames_dropped_cum", "frames_held_cum"]
SWITCH_FIELDS = [
    "t_request", "from_key", "to_key", "was_warm", "t_ready", "t_active", "duration_ms", "load_ms", "handoff_ms",
    "service_gap_ms", "frames_held", "frames_dropped", "inflight_dropped", "reason"]


class ArbiterLogger:
    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self._tf = open(os.path.join(out_dir, "arbiter_ticks.csv"), "w", newline="")
        self._sf = open(os.path.join(out_dir, "arbiter_switches.csv"), "w", newline="")
        self._tw = csv.DictWriter(self._tf, TICK_FIELDS)
        self._sw = csv.DictWriter(self._sf, SWITCH_FIELDS, extrasaction="ignore")
        self._tw.writeheader()
        self._sw.writeheader()
        self._n_sw = 0

    def tick(self, row):
        self._tw.writerow({k: _fmt(row.get(k)) for k in TICK_FIELDS})
        self._tf.flush()

    def switches(self, events):
        while self._n_sw < len(events):
            self._sw.writerow({k: _fmt(v) for k, v in events[self._n_sw].as_row().items()})
            self._n_sw += 1
        self._sf.flush()

    def meta(self, d):
        with open(os.path.join(self.out_dir, "arbiter_meta.json"), "w") as fh:
            json.dump(d, fh, indent=1, default=str)

    def close(self):
        self._tf.close()
        self._sf.close()


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "inf" if v == float("inf") else "%.4f" % v
    if isinstance(v, bool):
        return int(v)
    return v
