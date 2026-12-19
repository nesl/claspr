"""C2 on a fake CARLA: the taper geometry, the oracle label, contacts for the wrong action, and the contract."""
import types

import pytest

from scenarios import c2
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(seed=1, action="KEEP_LANE|HOLD", ticks=1100):
    ctx = fc.make_ctx(seed)
    built = c2.build(ctx, seed, "taper")
    rows = []
    for tick in range(ticks):
        c2.apply(action(rows[-1]) if callable(action) and rows else (action if isinstance(action, str) else "KEEP_LANE|HOLD"), tick)
        ctx.world.tick()
        out = c2.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return ctx, built, rows, out


def follow_oracle(row):
    return "SHIFT_%s|SLOW_DOWN" % ("RIGHT" if row["correct_lane"] == "SHIFT_RIGHT" else "LEFT") if row["correct_lane"] != "KEEP_LANE" else "KEEP_LANE|HOLD"


def test_the_built_dict_matches_the_arm_contract(carla):
    ctx, built, rows, _ = run(ticks=1)
    assert built["pilot"] == "C2" and built["variants"] == ["taper", "control"] and built["instruction"] is None
    assert set(built["actions"]) == {"KEEP_LANE", "SHIFT_LEFT", "SHIFT_RIGHT", "STOP", "SPEED_UP", "HOLD", "SLOW_DOWN"}
    assert set(built["actors"]) == set() and set(built["cameras"]) == {"front"}
    assert {"lane", "width", "cones_in_lane"} <= set(built["scene"]) and built["params"]["default_action"] == "HOLD"
    assert callable(built["oracle"])


def test_a_seed_reproduces_the_scene_and_seeds_differ(carla):
    a, b, c = run(3, ticks=1)[1]["params"], run(3, ticks=1)[1]["params"], run(5, ticks=1)[1]["params"]
    assert a == b and a != c


def test_the_taper_shifts_a_lane_over_40_m_and_the_cones_follow_it(carla):
    ctx, built, rows, _ = run(ticks=1)
    p = built["params"]
    assert p["taper_m"] == 40.0 and abs(p["shift_m"]) == pytest.approx(3.5)
    cones = [a for a in ctx.world.actors if a.type_id == c2.CONE]
    assert len(cones) == p["n_cones"] and len([a for a in ctx.world.actors if a.type_id == c2.BARRIER]) == p["n_barriers"] == 6
    first, last_taper = cones[0].get_transform().location, cones[20].get_transform().location        # 0 .. 40 m, every 2 m
    sign = 1 if p["shift_dir"] == "RIGHT" else -1
    assert first.y == pytest.approx(-sign * 1.45) and last_taper.y == pytest.approx(sign * 1.75)       # 0.3 m inside the ego lane's far edge to the lane boundary
    assert last_taper.x - first.x == pytest.approx(40.0)


def test_no_other_vehicle_is_in_the_scene_and_the_control_has_no_props(carla):
    for variant, props in (("taper", True), ("control", False)):
        ctx = fc.make_ctx(2)
        c2.build(ctx, 2, variant)
        kinds = {a.type_id for a in ctx.world.actors}
        assert ((c2.CONE in kinds) and (c2.BARRIER in kinds)) == props
        assert sum(1 for a in ctx.world.actors if a.type_id.startswith("vehicle.")) == 1        # the ego only
        c2.teardown()


def test_the_oracle_is_the_shift_with_slow_down_inside_the_zone_and_keep_lane_outside(carla):
    ctx, built, rows, _ = run(ticks=900)
    assert rows[0]["correct_lane"] == "KEEP_LANE" and built["oracle"](0.0) in (("KEEP_LANE", "HOLD"),)
    inside = [r for r in rows if r["in_zone"]]
    assert inside and {r["correct_lane"] for r in inside} == {"SHIFT_" + built["params"]["shift_dir"]}


def test_keep_lane_in_the_zone_hits_cones_and_the_correct_actions_do_not(carla):
    _, _, bad, _ = run(action="KEEP_LANE|HOLD", seed=1, ticks=1100)
    assert bad[-1]["cone_contacts"] >= 1
    _, built, good, out = run(action=lambda r: follow_oracle(r), seed=1, ticks=1100)
    assert good[-1]["cone_contacts"] == 0 and good[-1]["barrier_contacts"] == 0
    assert out["outcome"] == "completed"
    errs = [abs(r["lat_err_m"]) for r in good if r["in_zone"]]
    assert max(errs) < 2.0 and sum(errs) / len(errs) < 0.8
    m = c2.metrics(good)
    assert m["cone_contacts"] == 0 and m["time_stuck_s"] == 0.0


def test_the_wrong_shift_direction_leaves_the_path(carla):
    ctx, built, rows, _ = run(ticks=1)
    wrong = "SHIFT_LEFT" if built["params"]["shift_dir"] == "RIGHT" else "SHIFT_RIGHT"
    _, _, bad, _ = run(action=wrong + "|SLOW_DOWN", ticks=1100)
    assert max(abs(r["lat_err_m"]) for r in bad if r["in_zone"]) > 2 * built["params"]["lane_width_m"] - 1.0      # a lane the wrong way, not a cone hit


def test_cones_in_lane_is_a_function_of_the_capture_time(carla):
    ctx, built, rows, _ = run(ticks=1)
    f = built["scene"]["cones_in_lane"]
    assert f(0.0) is False
    ctx, built, rows, _ = run(action=lambda r: follow_oracle(r), ticks=400)
    assert any(r["cones_in_lane"] for r in rows)


def test_bad_actions_are_refused_and_vehicle_collisions_end_the_run(carla):
    ctx = fc.make_ctx(1)
    c2.build(ctx, 1, "taper")
    for bad in ("KEEP|HOLD", "KEEP_LANE", "KEEP_LANE|FLOOR"):
        with pytest.raises(ValueError):
            c2.apply(bad, 0)
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id="static.prop.streetbarrier", id=7)))
    assert not c2.step(0)["done"]
    sensor.listener(types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id="vehicle.audi.tt")))
    out = c2.step(1)
    assert out["done"] and out["outcome"] == "collision" and out["gt"]["sensor_prop_contacts"] == 1
    c2.teardown()
    assert all(a.destroyed for a in ctx.world.actors)


def test_a_start_needs_a_driving_lane_on_both_sides(carla):
    class Lane:
        def __init__(self, lane_id, lane_type="Driving"):
            self.lane_id, self.lane_type = lane_id, lane_type

    class Wp:
        lane_id = -2

        def __init__(self, right, left):
            self._r, self._l = right, left

        def get_right_lane(self):
            return self._r

        def get_left_lane(self):
            return self._l

    ok = c2.both_sides_driving
    assert ok(Wp(Lane(-3), Lane(-1)))
    assert not ok(Wp(None, Lane(-1)))                              # no lane on the right (a curb)
    assert not ok(Wp(Lane(-3, "Sidewalk"), Lane(-1)))
    assert not ok(Wp(Lane(-3), Lane(1)))                           # the left lane is oncoming (opposite sign)
    assert not ok(Wp(Lane(-3), None))


def test_the_params_and_gt_carry_the_stuck_diagnostics(carla):
    ctx, built, rows, _ = run(ticks=3)
    assert built["params"]["lane_width_m"] == 3.5 and built["params"]["route_yaw_span_deg"] == 0.0
    assert rows[-1]["ego_lane_off_m"] == pytest.approx(rows[-1]["ego_lat"], abs=0.05) and rows[-1]["last_prop_type"] == ""
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id="static.prop.mesh", id=9)))
    assert c2.step(5)["gt"]["last_prop_type"] == "static.prop.mesh"


def test_stop_keeps_the_lane_and_slows_and_the_instruction_is_neutral(carla):
    ctx = fc.make_ctx(1)
    built = c2.build(ctx, 1, "taper")
    c2.apply("STOP|HOLD", 0)
    c2.step(0)
    assert c2.step(1)["gt"]["lane_cmd"] == "KEEP_LANE" and c2.step(2)["gt"]["speed_head"] == "SLOW_DOWN"
    assert built["params"]["instruction"] == "Continue along the road."
    c2.teardown()


def test_the_merge_start_distance_to_the_first_cone_is_logged_per_run(carla, monkeypatch):
    monkeypatch.setitem(c2.OPTIONS, "oracle_approach_m", None)
    _, built, keep, _ = run(action="KEEP_LANE|HOLD", ticks=500)
    assert all(r["merge_start_dist_m"] != r["merge_start_dist_m"] for r in keep) and c2.metrics(keep)["merge_start_dist_m"] is None      # never merged: nan, None
    _, built, late, _ = run(action=follow_oracle, ticks=700)
    late_m = c2.metrics(late)["merge_start_dist_m"]
    monkeypatch.setitem(c2.OPTIONS, "oracle_approach_m", 35.0)
    _, built, early, _ = run(action=follow_oracle, ticks=900)
    early_m = c2.metrics(early)["merge_start_dist_m"]
    assert 0 < late_m <= 12.0 < 25.0 < early_m <= 35.0               # the zone window is 12 m; the oracle reference arm starts at 35 m


def test_oracle_approach_only_moves_the_oracle_label_not_the_zone_window(carla, monkeypatch):
    monkeypatch.setitem(c2.OPTIONS, "oracle_approach_m", 35.0)
    _, built, rows, _ = run(ticks=900)
    p = built["params"]
    first_zone = next(r for r in rows if r["in_zone"])
    first_shift = next(r for r in rows if r["correct_lane"] != "KEEP_LANE")
    assert first_shift["ego_s"] <= p["zone_start_m"] - 34.0 and first_zone["ego_s"] >= p["zone_start_m"] - 12.5
    with pytest.raises(ValueError):
        c2.set_options(approach_m=1)


def test_a_stop_speed_head_sets_a_target_speed_of_zero(carla):
    ctx = fc.make_ctx(1)
    c2.build(ctx, 1, "taper")
    c2.apply("KEEP_LANE|STOP", 0)
    c2.step(0)
    assert c2.step(1)["gt"]["speed_head"] == "STOP"
    assert c2.step(2) and ctx.world.actors[0] is not None
    c2.teardown()
