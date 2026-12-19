"""The straight-lane filter of the pilots: a lane that bends (flash's C2: 179 degrees across the span) is skipped."""
import math
import types

import numpy as np
import pytest

from scenarios import b1, b3, c1, c2
from tests import fake_carla as fc


class Wp:
    """A lane whose heading changes ``bend`` degrees per metre after ``after`` metres."""
    lane_width = 3.5
    is_junction = False
    lane_type = "Sidewalk"

    def __init__(self, s, bend, after, x=0.0, y=0.0, yaw=0.0):
        self.s, self.bend, self.after, self._x, self._y, self._yaw = s, bend, after, x, y, yaw
        self.transform = fc.Transform(fc.Location(x, y, 0.0), fc.Rotation(yaw=yaw))

    def next(self, d):
        yaw = self._yaw + (self.bend * d if self.s >= self.after else 0.0)
        r = math.radians(yaw)
        return [Wp(self.s + d, self.bend, self.after, self._x + d * math.cos(r), self._y + d * math.sin(r), yaw)]


class BendMap:
    def __init__(self, bends):
        self.bends = bends

    def get_waypoint(self, loc, project_to_road=True, lane_type=None):
        if not project_to_road:
            return None
        bend, after = self.bends[int(loc.x)]
        return Wp(0.0, bend, after)


def ctx_with(bends):
    ctx = fc.make_ctx(1)
    ctx.map = BendMap(bends)
    ctx.spawn_points = [fc.Transform(fc.Location(float(i), 0.0, 0.3), fc.Rotation()) for i in range(len(bends))]
    return ctx


def test_span_measures_the_heading_change_over_the_asked_length(carla=None):
    r = c1.Route(Wp(0.0, 0.5, 100.0))                      # straight for 100 m, then 0.5 degree per metre
    assert r.span(100.0) == pytest.approx(0.0, abs=1e-6)
    assert r.span(200.0) == pytest.approx(50.0, abs=1.0) and r.span() >= 100.0


def test_straight_start_skips_bending_lanes_in_the_seeded_order():
    ctx = ctx_with([(0.5, 100.0), (0.0, 0.0), (0.5, 50.0)])            # 0 and 2 bend; 1 is straight
    sp, wp, rank, span = c1.straight_start(ctx, [0, 2, 1], 300.0)
    assert sp.location.x == 1.0 and rank == 2 and span < 1.0
    # a bend that starts beyond the checked length does not matter
    assert c1.straight_start(ctx_with([(0.5, 250.0)]), [0], 200.0)[3] < 1.0
    with pytest.raises(RuntimeError):
        c1.straight_start(ctx_with([(0.5, 100.0)]), [0], 300.0)


@pytest.mark.parametrize("module,variant", [(c1, "white"), (c2, "taper"), (b1, "step_out"), (b3, "prop_child")])
def test_every_pilot_skips_the_bending_spawns_and_logs_the_span(monkeypatch, module, variant):
    fc.install(monkeypatch)
    for seed in (1, 2, 3):
        ctx = fc.make_ctx(seed)
        straight = fc.Map()
        ctx.map = types.SimpleNamespace(get_waypoint=lambda loc, project_to_road=True, lane_type=None: Wp(0.0, 0.5, 60.0) if loc.x < 15 else straight.get_waypoint(loc, project_to_road, lane_type))
        built = module.build(ctx, seed, variant)
        assert built["params"]["spawn_index"] == 2 and built["params"]["route_yaw_span_deg"] <= 5.0     # only the x=20 spawn is straight


def test_the_failure_lists_the_best_span_by_length_and_c1_needs_less_than_before():
    ctx = ctx_with([(0.5, 120.0), (0.5, 200.0)])
    with pytest.raises(RuntimeError) as e:
        c1.straight_start(ctx, [0, 1], 300.0)
    assert "100 m: 0.0" in str(e.value) and "250 m: " in str(e.value)       # the table shows where a straight stretch ends
    assert c1.required_route_m() <= c1.ROUTE_M


def test_c1_accepts_a_gentle_bend_and_takes_the_straightest_the_others_stay_at_5_degrees(monkeypatch):
    fc.install(monkeypatch)
    ctx = ctx_with([(0.1, 100.0), (0.05, 100.0), (0.0, 0.0)] )
    ctx.bp_lib = fc.BpLib()
    # spans over 200 m after the bend at 100 m: 10 deg, 5 deg, 0
    assert c1.straight_start(ctx_with([(0.1, 100.0), (0.05, 100.0)]), [0, 1], 200.0, 30.0, straightest=True)[2] == 1
    assert c1.straight_start(ctx_with([(0.1, 100.0), (0.05, 100.0)]), [0, 1], 200.0, 30.0)[2] == 0          # first in the seeded order
    with pytest.raises(RuntimeError):
        c1.straight_start(ctx_with([(0.1, 100.0)]), [0], 200.0)                                          # 10 deg > the 5 deg default
    assert c1.SPAN_LIMIT_DEG == 5.0 == c1.SPAN_MAX_DEG


@pytest.mark.parametrize("module,variant,limit", [(c1, "white", 5.0), (c2, "taper", 5.0), (b1, "step_out", 5.0), (b3, "prop_child", 5.0)])
def test_the_limit_and_span_are_logged(monkeypatch, module, variant, limit):
    fc.install(monkeypatch)
    p = module.build(fc.make_ctx(1), 1, variant)["params"]
    assert p["yaw_limit_deg"] == limit and p["route_yaw_span_deg"] <= limit
