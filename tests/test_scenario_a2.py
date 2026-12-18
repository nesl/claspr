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
    assert pole.attributes["image_size_x"] == "1280" and pole.get_transform().rotation.pitch == -25.0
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
    assert built["scene"]["edge_dist_m"]((0, 0, 10, 10), 0.0) == a2.NO_GROUND_M           # the foot is above the horizon


def test_the_bus_hides_the_walker_from_the_ego_but_not_from_the_pole_camera(carla):
    _, built, rows, _ = run("wait", ticks=900)
    assert rows[0]["occluded"] == 1 and rows[0]["pole_sees_walker"] == 1
    assert any(r["occluded"] == 1 for r in rows[:100]) and rows[-1]["occluded"] == 0 or rows[-1]["d_nose"] < 0     # visible once beside it
    assert rows[-1]["walker_in_ego_lane"] == 0 and rows[-1]["stepout"] == 0                                         # it waited


def test_the_walker_steps_out_at_the_ttc_and_without_a_warning_gets_close(carla):
    _, built, rows, out = run("step_out")
    on = next(r for r in rows if r["stepout"])
    assert 2.0 - 0.1 <= on["ttc_nose"] <= 2.4 + 0.1 and rows[0]["stepout"] == 0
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
