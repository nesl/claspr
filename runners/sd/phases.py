"""Phase detector: maps per-tick observations to a phase label with hysteresis.

Phases: FOLLOW (cruise or follow a leader, SC-like), EMERGENCY (obstacle/hazard closing, SB-like),
SURVEIL (slow-zone inspection / watching a target, SA-like).

Default rule detector (RuleDetector), priority EMERGENCY > SURVEIL > FOLLOW:
  EMERGENCY enter : for `enter_n` consecutive ticks: ttc < ttc_enter_s, or the deceleration needed to stop short
                    of the target exceeds decel_enter (3 m/s^2, a following car at a steady gap needs about 0),
                    or a hazard detection inside the ROI with gap < gap_enter_m while closing, or
                    brake_cmd >= brake_hard while moving.
  EMERGENCY exit  : (ttc > ttc_exit_s or ego stopped) for >= exit_hold_s AND dwell >= min_dwell_s.
  SURVEIL enter   : ctx zone == "surveil", or ego_speed < slow_speed_mps with no leader/hazard for
                    >= surveil_hold_s. Exit when ego_speed > fast_speed_mps (hysteresis band) or zone changes.
  FOLLOW          : otherwise.
A phase change needs at least min_dwell_s in the current phase except entering EMERGENCY (safety:
immediate once the debounce passes). The scenario script may pass ctx["zone"] as a prior.
"""
import csv
import json
import math
from dataclasses import dataclass, field
from typing import Optional

from runners.sd.deadline import closing_speed, ttc

FOLLOW, EMERGENCY, SURVEIL = "FOLLOW", "EMERGENCY", "SURVEIL"
PHASES = (FOLLOW, EMERGENCY, SURVEIL)


@dataclass
class PhaseInputs:
    t: float                              # sim time (s)
    ego_speed: float                      # m/s
    gap_m: Optional[float] = None         # perceived (or GT) bumper gap to the nearest target, None if none
    target_speed: Optional[float] = None  # None = unknown/static
    n_dets: int = 0                       # detections of target classes in this frame
    hazard_in_roi: bool = False           # a target-class detection inside the driving ROI
    brake_cmd: float = 0.0                # brake command in force (0..1); the response itself is evidence of an emergency
    ctx: dict = field(default_factory=dict)  # scenario context, e.g. {"zone": "follow"}

    @property
    def ttc_s(self):
        return ttc(self.gap_m, self.ego_speed, self.target_speed)

    def req_decel(self, margin_m=3.0):
        """Constant deceleration (m/s^2) needed to stop `margin_m` short of the target; 0 if not closing."""
        vc = closing_speed(self.ego_speed, self.target_speed)
        if self.gap_m is None or vc < 0.3:
            return 0.0
        return vc * vc / (2.0 * max(self.gap_m - margin_m, 0.5))


@dataclass
class PhaseParams:
    ttc_enter_s: float = 4.0
    ttc_exit_s: float = 8.0
    gap_enter_m: float = 15.0
    decel_enter: float = 3.0     # required deceleration (m/s^2) that makes a closing target an emergency
    enter_n: int = 2
    exit_hold_s: float = 1.0
    min_dwell_s: float = 2.0
    slow_speed_mps: float = 2.0
    fast_speed_mps: float = 4.0
    surveil_hold_s: float = 2.0
    stopped_mps: float = 0.2
    brake_hard: float = 0.8


class PhaseDetector:
    """Interface: update(PhaseInputs) -> phase label; reset()."""

    def update(self, x):
        raise NotImplementedError

    def reset(self):
        pass


class RuleDetector(PhaseDetector):
    def __init__(self, params=None, initial=FOLLOW):
        self.p = params or PhaseParams()
        self.initial = initial
        self.reset()

    def reset(self):
        self.phase = self.initial
        self.t_enter = None
        self._emerg_n = 0
        self._calm_since = None
        self._slow_since = None
        self.history = []   # (t, from, to)

    def _set(self, t, new):
        if new != self.phase:
            self.history.append((t, self.phase, new))
            self.phase = new
            self.t_enter = t
            self._calm_since = None

    def update(self, x):
        p = self.p
        if self.t_enter is None:
            self.t_enter = x.t
        dwell = x.t - self.t_enter
        closing = closing_speed(x.ego_speed, x.target_speed) > 0.3
        danger = (x.ttc_s < p.ttc_enter_s or x.req_decel() > p.decel_enter
                  or (x.brake_cmd >= p.brake_hard and x.ego_speed > p.stopped_mps)
                  or (x.hazard_in_roi and x.gap_m is not None and x.gap_m < p.gap_enter_m and closing))
        self._emerg_n = self._emerg_n + 1 if danger else 0
        zone = x.ctx.get("zone")

        # slow-zone bookkeeping
        has_target = x.gap_m is not None and x.gap_m < 40.0
        if x.ego_speed < p.slow_speed_mps and not has_target:
            self._slow_since = x.t if self._slow_since is None else self._slow_since
        else:
            self._slow_since = None

        if self.phase == EMERGENCY:
            calm = (x.ttc_s > p.ttc_exit_s) or x.ego_speed < p.stopped_mps
            if calm and not danger:
                self._calm_since = x.t if self._calm_since is None else self._calm_since
            else:
                self._calm_since = None
            if (self._calm_since is not None and x.t - self._calm_since >= p.exit_hold_s
                    and dwell >= p.min_dwell_s):
                self._set(x.t, SURVEIL if zone == "surveil" else FOLLOW)
            return self.phase

        if self._emerg_n >= p.enter_n:           # safety: no dwell requirement
            self._set(x.t, EMERGENCY)
            return self.phase

        if dwell < p.min_dwell_s:
            return self.phase
        want_surveil = zone == "surveil" or (
            self._slow_since is not None and x.t - self._slow_since >= p.surveil_hold_s and zone is None)
        if self.phase == SURVEIL:
            if zone not in (None, "surveil") or (zone is None and x.ego_speed > p.fast_speed_mps):
                self._set(x.t, FOLLOW)
        elif want_surveil:
            self._set(x.t, SURVEIL)
        return self.phase


class ReplayDetector(PhaseDetector):
    """Feeds logged ticks.csv rows (SB/SC schema) through another detector.

    Columns used: sim_time, ego_speed, bumper_gap, tgt_speed, brake, detections (json). Rows without a
    bumper_gap value are skipped; duplicate sim_time rows (SB writes extra raw-loop rows) are kept
    but identical timestamps do not advance dwell timers. `ctx` is attached to every input.
    """

    def __init__(self, inner=None, ctx=None, roi=(300, 500), classes=("car", "motorcycle", "bicycle", "person", "truck")):
        self.inner = inner or RuleDetector()
        self.ctx = dict(ctx or {})
        self.roi = roi
        self.classes = classes

    def update(self, x):
        return self.inner.update(x)

    def reset(self):
        self.inner.reset()

    def inputs_from_row(self, row):
        def f(k):
            try:
                v = float(row.get(k, ""))
                return v if math.isfinite(v) else None
            except (TypeError, ValueError):
                return None
        t = f("sim_time")
        v = f("ego_speed")
        if t is None or v is None:
            return None
        dets = []
        raw = row.get("detections") or ""
        if raw.strip():
            try:
                dets = json.loads(raw)
            except ValueError:
                dets = []
        tgt = [d for d in dets if d.get("cls") in self.classes]
        hazard = any(self.roi[0] <= (d["x1"] + d["x2"]) / 2 <= self.roi[1] for d in tgt)
        return PhaseInputs(t=t, ego_speed=v, gap_m=f("bumper_gap"), target_speed=f("tgt_speed"),
                           n_dets=len(tgt), hazard_in_roi=hazard, brake_cmd=f("brake") or 0.0,
                           ctx=dict(self.ctx))

    def replay(self, path, max_rows=None):
        """Return list of (sim_time, phase) for a ticks.csv."""
        self.reset()
        out = []
        with open(path, newline="") as fh:
            for i, row in enumerate(csv.DictReader(fh)):
                if max_rows and i >= max_rows:
                    break
                x = self.inputs_from_row(row)
                if x is None:
                    continue
                out.append((x.t, self.update(x)))
        return out
