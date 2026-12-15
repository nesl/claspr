"""Control-loop deadline from speed and time-to-collision.

Definitions (all SI):
  v_close   closing speed = max(ego_speed - target_speed, 0)  (target_speed = 0 for a static obstacle)
  d_stop    braking distance at the closing speed = v_close^2 / (2 * decel)
  slack_s   time left before braking must start = (gap - d_stop - margin) / v_close
  ttc_s     gap / v_close (plain time to collision)
  deadline  D = clip(alpha * slack_s, d_min, d_max)

D is the budget for the whole perception-to-actuation latency of one frame: frame age at send
+ client overhead + uplink + model latency + downlink. alpha < 1 reserves part of the slack
for actuation and the brake ramp. With no target (v_close ~ 0 or gap unknown) D = d_max.
Per-phase (alpha, decel, margin, d_min, d_max) live in DeadlineParams.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DeadlineParams:
    decel: float = 6.0        # m/s^2 assumed achievable braking
    margin_m: float = 3.0     # stop short of the target by this much
    alpha: float = 0.5        # fraction of the slack granted to perception latency
    d_min_ms: float = 30.0    # never ask for less (below this nothing is feasible anyway)
    d_max_ms: float = 1000.0  # cap when the situation is not time critical
    v_eps: float = 0.3        # closing speed below this counts as "not closing"


def closing_speed(ego_speed, target_speed=None):
    return max(ego_speed - (target_speed or 0.0), 0.0)


def ttc(gap_m, ego_speed, target_speed=None, v_eps=0.3):
    """Time to collision in s, inf if not closing or gap unknown."""
    vc = closing_speed(ego_speed, target_speed)
    if gap_m is None or not math.isfinite(gap_m) or vc < v_eps:
        return math.inf
    return max(gap_m, 0.0) / vc


def slack_s(gap_m, ego_speed, target_speed, p):
    vc = closing_speed(ego_speed, target_speed)
    if gap_m is None or not math.isfinite(gap_m) or vc < p.v_eps:
        return math.inf
    d_stop = vc * vc / (2.0 * p.decel)
    return max(gap_m - d_stop - p.margin_m, 0.0) / vc


def deadline_ms(gap_m, ego_speed, target_speed, p=DeadlineParams()):
    s = slack_s(gap_m, ego_speed, target_speed, p)
    if math.isinf(s):
        return p.d_max_ms
    return min(max(p.alpha * s * 1000.0, p.d_min_ms), p.d_max_ms)
