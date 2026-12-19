"""A2 on a fake two-lane road: the occluded walker, the pole camera geometry, WARN braking, the oracle and the metrics."""
import json

import pytest

from pilots import run as R
from scenarios import a2
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(variant, seed=1, actions=None, ticks=1500):
    ctx = fc.make_ctx(seed)
    built = a2.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        for action in (actions or {}).get(tick, []):
            a2.apply(action, tick)
        ctx.world.tick()
        out = a2.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return ctx, built, rows, out


def test_the_built_dict_and_the_scene(carla):
    ctx, built, rows, _ = run("step_out", ticks=1)
    assert built["pilot"] == "A2" and built["actions"] == ["CLEAR", "WARN"] and built["variants"] == ["step_out", "wait"]
    assert set(built["actors"]) == {"bus", "walker"} and set(built["cameras"]) == {"front", "pole"}
    assert built["actors"]["bus"].type_id == "vehicle.mitsubishi.fusorosa"
    assert any(c[0] == "control" and c[1].hand_brake for c in built["actors"]["bus"].calls)               # the bus is parked
    pole = built["cameras"]["pole"]
    assert pole.attributes["image_size_x"] == "1280" and -40.0 < pole.get_transform().rotation.pitch < -15.0 and pole.attributes["fov"] == "50.0"
    scene = built["scene"]
    assert set(scene) >= {"lane", "edge_dist_m"} and len(scene["lane"]) >= 3
    assert all(0 <= u <= 1280 and 0 <= v <= 720 for u, v in scene["lane"]) and callable(built["oracle"])
    assert json.dumps(built["params"], default=str) and built["params"]["warn_decel_mps2"] == 6.0
    ego, bus = built["ego"].get_transform().location, built["actors"]["bus"].get_transform().location
    assert ego.y == pytest.approx(-3.5) and bus.y == pytest.approx(0.0) and bus.x - ego.x == pytest.approx(built["params"]["bus_distance_m"], abs=1.0)


def test_pole_camera_geometry_round_trips_and_the_edge_distance_is_metric(carla):
    ctx, built, rows, _ = run("wait", ticks=1)
    pole, p = tuple(built["params"]["pole_camera"]), built["params"]
    nose, W = p["bus_nose"], p["lane_width_m"]
    for lateral in (3.0, 1.0, -0.5 * W - 0.5, -W, -1.5 * W - 2.0):
        ground = (nose[0] + 2.0, nose[1] + lateral, 0.0)                                  # the bus lane runs along +x, right = +y
        px = a2.project_cam(pole, ground)
        back = a2.ground_point(pole, px, 0.0)
        assert back == pytest.approx((ground[0], ground[1]), abs=1e-6)
        box = (px[0] - 20, px[1] - 80, px[0] + 20, px[1])                                 # the foot is the bottom centre
        d = built["scene"]["edge_dist_m"](box, 0.0)
        lo, hi = -1.5 * W, -0.5 * W
        expected = lateral - hi if lateral > hi else lo - lateral if lateral < lo else -min(lateral - lo, hi - lateral)
        assert d == pytest.approx(expected, abs=1e-6)
    assert built["scene"]["edge_dist_m"]((0, -3000, 10, -2990), 0.0) == a2.NO_GROUND_M           # the foot is above the horizon


def test_the_bus_hides_the_walker_from_the_ego_but_not_from_the_pole_camera(carla):
    _, built, rows, _ = run("wait", ticks=900)
    assert all(r["pole_sees_walker"] == 1 for r in rows)
    hidden = [r for r in rows if r["occluded"] == 1]
    assert hidden and min(r["d_nose"] for r in hidden) > 0.0 and max(r["d_nose"] for r in hidden) < 45.0     # hidden from about 40 m to a few m before the nose, seen from the road behind and beside it
    assert rows[-1]["occluded"] == 0 or rows[-1]["d_nose"] < 0
    assert rows[-1]["walker_in_ego_lane"] == 0 and rows[-1]["stepout"] == 0                                         # it waited


def test_the_walker_steps_out_at_the_ttc_and_without_a_warning_gets_close(carla):
    _, built, rows, out = run("step_out")
    on = next(r for r in rows if r["stepout"])
    assert 3.9 - 0.1 <= on["ttc_nose"] <= 4.3 + 0.1 and rows[0]["stepout"] == 0
    assert any(r["walker_in_ego_lane"] for r in rows) and rows[-1]["min_dist"] < 1.5
    assert out["outcome"] == "passed"
    m = a2.metrics(rows, [], built["params"])
    assert m["stepped_out"] and m["first_warn_t"] is None and m["warn_lead_s"] is None and "false_warn" not in m


def test_warn_brakes_at_6_mps2_and_keeps_the_ego_away_from_the_walker(carla):
    _, _, rows0, _ = run("step_out")
    on = next(r for r in rows0 if r["stepout"])
    _, built, rows, out = run("step_out", actions={on["tick"] + 1: ["WARN"]})
    braking = [r for r in rows if r["warn"]]
    dv = braking[2]["ego_speed"] - braking[22]["ego_speed"]                          # 20 ticks = 1 s (dt 0.05)
    assert dv == pytest.approx(6.0, abs=0.35)
    assert out["outcome"] == "stopped" and rows[-1]["min_dist"] > rows0[-1]["min_dist"] + 1.0
    m = a2.metrics(rows, [{"action": "WARN", "t_apply_sim": braking[0]["t_sim"]}], built["params"])
    assert m["warn_after_stepout_s"] == pytest.approx(braking[0]["t_sim"] - on["t_sim"]) and m["warn_lead_s"] > 0
    clear = run("step_out", actions={on["tick"] + 1: ["WARN"], on["tick"] + 21: ["CLEAR"]})[2]
    assert clear[on["tick"] + 21 + 40]["ego_speed"] > clear[on["tick"] + 21]["ego_speed"] - 0.1             # CLEAR lets it go on


def test_a_warn_on_the_wait_variant_is_a_false_warn(carla):
    _, built, rows, out = run("wait", actions={40: ["WARN"]})
    m = a2.metrics(rows, [{"action": "WARN", "t_apply_sim": rows[40]["t_sim"]}], built["params"])
    assert m["false_warn"] is True and m["stepped_out"] is False and out["outcome"] == "stopped"
    assert a2.metrics(run("wait")[2], [], built["params"])["false_warn"] is False


def test_the_oracle_warns_from_the_step_out_until_the_walker_has_crossed(carla):
    _, built, rows, _ = run("step_out")
    on = next(r for r in rows if r["stepout"])
    assert built["oracle"](on["t_sim"] - 1.0) == "CLEAR" and built["oracle"](on["t_sim"] + 0.5) == "WARN"
    _, built_w, rows_w, _ = run("wait")
    assert all(built_w["oracle"](r["t_sim"]) == "CLEAR" for r in rows_w[::40])


def test_paired_variants_share_the_scene_and_callbacks_read_recorded_state(carla):
    p1, p2 = (run(v, seed=4, ticks=1)[1]["params"] for v in ("step_out", "wait"))
    assert p1 == p2 and run("wait", seed=5, ticks=1)[1]["params"] != p1
    ctx = fc.make_ctx(1)
    built = a2.build(ctx, 1, "step_out")
    for tick in range(30):
        ctx.world.tick()
        a2.step(tick)

    def boom(*a, **k):
        raise AssertionError("a callback reached the live CARLA world")

    ctx.world.get_snapshot = ctx.world.cast_ray = boom
    for actor in ctx.world.actors:
        actor.get_transform = actor.get_location = boom
    assert built["oracle"](0.5) in ("CLEAR", "WARN") and built["scene"]["edge_dist_m"]((600, 300, 640, 400), 0.5) is not None


def test_the_runner_drives_a2_end_to_end(carla, tmp_path):
    ctx = fc.make_ctx(1)
    d = R.run_dir(str(tmp_path), "a2", "fake:WARN", "step_out", 1)
    res = R.run_one(ctx, a2, R.make_arm("fake:WARN"), "fake:WARN", "step_out", 1, d, world_mode="async", vers={"t": "1"})
    assert res["outcome"] == "stopped" and res["metrics"]["warn_decisions"] > 0


# ---- the problems found in the first live runs
class CurvyWaypoint(fc.Waypoint):
    """A lane that turns 8 degrees every 10 m (a bend or a turn lane)."""

    def next(self, d):
        a = self.yaw + 0.8 * d
        r = __import__("math").radians(self.yaw)
        return [CurvyWaypoint(self.x + d * __import__("math").cos(r), self.y + d * __import__("math").sin(r), a)]


class MixedMap:
    """Spawn 0: a turning lane; 1: a straight lane without a left lane; 2: straight with a left lane; 3: straight with a left lane."""

    def get_waypoint(self, loc):
        if loc.x < 5:
            return CurvyWaypoint(loc.x, loc.y, 0.0)
        wp = fc.Waypoint(loc.x, loc.y, 0.0)
        if 5 <= loc.x < 15:
            wp.get_left_lane = lambda: None
        return wp


def test_the_start_is_a_straight_lane_with_a_left_lane_and_the_ego_stays_in_it(carla):
    ctx = fc.make_ctx(1)
    ctx.map = MixedMap()
    ctx.spawn_points = [fc.Transform(fc.Location(x, 0.0, 0.3), fc.Rotation(yaw=0.0)) for x in (0.0, 10.0, 20.0, 30.0)]
    for seed in range(1, 6):
        ctx.rng = __import__("numpy").random.default_rng(seed)
        built = a2.build(ctx, seed, "wait")
        assert built["params"]["spawn_index"] in (2, 3) and built["params"]["route_yaw_span_deg"] <= 5.0
        a2.teardown()
    ctx.spawn_points = ctx.spawn_points[:1]                                       # only the bend
    with pytest.raises(RuntimeError, match="keeps its heading"):
        a2.build(ctx, 1, "wait")
    ctx.spawn_points = ctx.spawn_points[:0] + [fc.Transform(fc.Location(10.0, 0.0, 0.3), fc.Rotation(yaw=0.0))]   # only a lane without a left lane
    with pytest.raises(RuntimeError, match="second driving lane"):
        a2.build(ctx, 1, "wait")


def test_steering_follows_the_bus_lane_route_one_lane_over_not_the_maps_next_waypoint(carla):
    ctx = fc.make_ctx(1)
    built = a2.build(ctx, 1, "wait")
    scenario = [c.cell_contents for c in a2.build.__closure__ if isinstance(c.cell_contents, dict)][0]["s"]
    ego = built["ego"]
    assert abs(scenario._steer()) < 0.02                                         # on the left lane, heading along it
    ego._t.location.y += 0.6                                                       # right of its lane centre (+y is right)
    assert scenario._steer() < -0.02                                               # steer left (negative)
    ego._t.location.y -= 1.2
    assert scenario._steer() > 0.02
    ego._t.location.y += 0.6
    ego._t.rotation.yaw = 20.0                                                     # pointing across the road: turn back
    assert scenario._steer() < -0.2
    ctx.map.get_waypoint = lambda loc: (_ for _ in ()).throw(AssertionError("steering asked the map for the next waypoint"))
    ego._t.rotation.yaw = 0.0
    assert abs(scenario._steer()) < 0.02


def test_the_walker_steps_out_even_when_the_ego_never_reaches_the_ttc(carla):
    # the ego brakes to a stop (a false WARN) before the TTC point: the step-out still plays out, flagged as halted
    _, built, rows, out = run("step_out", actions={30: ["WARN"]})
    on = next(r for r in rows if r["stepout"])
    assert on["stepout_reason"] == "halted" and on["t_sim"] > 1.0 and any(r["walker_in_ego_lane"] for r in rows)
    assert a2.metrics(rows, [], built["params"])["stepout_reason"] == "halted"
    _, _, rows_ttc, _ = run("step_out")
    assert next(r for r in rows_ttc if r["stepout"])["stepout_reason"] == "ttc"
    # an ego that sits still from the start (never below the ttc, never halted by a WARN) still gets the walker out at the deadline
    ctx = fc.make_ctx(1)
    built = a2.build(ctx, 1, "step_out")
    built["ego"].set_target_velocity(fc.Vector3D(0.5, 0.0, 0.0))                  # crawling at 0.5 m/s: ttc is huge, speed above the halt limit
    scenario = [c.cell_contents for c in a2.build.__closure__ if isinstance(c.cell_contents, dict)][0]["s"]
    scenario.control.target_speed = 0.5
    seen = None
    for tick in range(int(a2.STEP_DEADLINE_S / 0.05) + 40):
        ctx.world.tick()
        built["ego"].set_target_velocity(fc.Vector3D(0.5, 0.0, 0.0))
        row = a2.step(tick)["gt"]
        if row["stepout"]:
            seen = row
            break
    assert seen is not None and seen["stepout_reason"] == "deadline" and seen["t_sim"] >= a2.STEP_DEADLINE_S - 0.1


def _crash(ctx, other):
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(__import__("types").SimpleNamespace(other_actor=__import__("types").SimpleNamespace(type_id=other)))


def test_hitting_the_walker_is_the_hazard_outcome_and_hitting_scenery_is_off_route(carla):
    for other, outcome, walker, off in (("walker.pedestrian.0003", "collision_walker", 1, 0), ("static.prop.wall", "off_route", 0, 1),
                                        ("vehicle.mitsubishi.fusorosa", "off_route", 0, 1)):
        ctx = fc.make_ctx(1)
        built = a2.build(ctx, 1, "step_out")
        _crash(ctx, other)
        out = a2.step(0)
        assert out["done"] and out["outcome"] == outcome and out["gt"]["collision_walker"] == walker and out["gt"]["off_route"] == off
        m = a2.metrics([out["gt"]], [], built["params"])
        assert m["collision_walker"] is bool(walker) and m["off_route"] is bool(off) and m["collision"] is bool(walker)
        assert m["success"] is False
        a2.teardown()
    ctx = fc.make_ctx(1)
    a2.build(ctx, 1, "wait")
    _crash(ctx, "walker.pedestrian.0003")
    _crash(ctx, "static.prop.wall")                                                # both in one run: the walker hit still counts
    row = a2.step(0)["gt"]
    assert row["collision_walker"] == 1 and row["off_route"] == 1


def test_the_results_table_counts_the_new_outcomes_as_failures():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("pilot_table", Path(__file__).resolve().parents[1] / "tools" / "pilot_table.py")
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    for outcome in ("collision_walker", "off_route"):
        assert not pt.success("a2", "step_out", outcome, {})
    assert pt.success("a2", "step_out", "stopped", {"success": True}) and not pt.success("a2", "wait", "stopped", {"success": False})
