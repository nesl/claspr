"""B1 on a fake CARLA: paired onset, step-out vs parallel, the oracle, the pixel helpers and outcomes."""
import types

import pytest

from scenarios import b1
from scenarios.b2 import CAM
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(variant, seed=1, action="GO", ticks=700):
    ctx = fc.make_ctx(seed)
    built = b1.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        a = (built["oracle"](rows[-1]["t_sim"]) if rows else "GO") if action == "oracle" else (action(rows[-1] if rows else None) if callable(action) else action)
        b1.apply(a, tick)
        ctx.world.tick()
        out = b1.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return ctx, built, rows, out


def test_the_built_dict_matches_the_contract(carla):
    ctx, built, rows, _ = run("step_out", ticks=1)
    assert built["pilot"] == "B1" and built["actions"] == ["GO", "SLOW", "BRAKE"] and built["variants"] == ["step_out", "parallel"]
    assert set(built["actors"]) == {"walker"} and set(built["cameras"]) == {"front"} and built["instruction"] is None
    assert {"lane", "curb_dist_m", "range_m", "width"} <= set(built["scene"])
    assert 25.0 <= built["params"]["onset_distance_m"] <= 35.0


def test_paired_variants_share_the_scene_and_a_seed_reproduces_it(carla):
    a, b, c = run("step_out", 3, ticks=1)[1]["params"], run("parallel", 3, ticks=1)[1]["params"], run("step_out", 4, ticks=1)[1]["params"]
    assert a == b and a != c


def test_both_variants_are_identical_until_the_onset_then_diverge(carla):
    _, _, a, _ = run("step_out", ticks=700)
    _, _, b, _ = run("parallel", ticks=700)
    on = next(r["tick"] for r in a if r["onset"])
    assert on == next(r["tick"] for r in b if r["onset"]) and a[on]["ttc_to_walker"] <= 2.7
    assert [(r["walker_x"], r["walker_y"]) for r in a[:on]] == [(r["walker_x"], r["walker_y"]) for r in b[:on]]
    assert abs(a[-1]["walker_y"] - a[0]["walker_y"]) > 3.0 and abs(b[-1]["walker_y"] - b[0]["walker_y"]) < 0.01     # crosses vs stays on the curb
    assert a[-1]["walker_pose"] == "TURNING/CROSSING" and b[-1]["walker_pose"] == "PARALLEL"


def test_the_walker_enters_the_lane_only_in_step_out(carla):
    _, _, a, _ = run("step_out", ticks=700)
    _, _, b, _ = run("parallel", ticks=700)
    assert any(r["walker_in_lane"] for r in a) and not any(r["walker_in_lane"] for r in b)


def test_the_oracle_brakes_in_step_out_and_goes_in_parallel(carla):
    ctx, built, rows, _ = run("step_out", ticks=700)
    onset = next(r["t_sim"] for r in rows if r["onset"])
    assert built["oracle"](onset - 0.2) == "GO" and built["oracle"](onset + 0.1) == "BRAKE"
    _, built, rows, _ = run("parallel", ticks=700)
    assert built["oracle"](10.0) == "GO"


def test_the_oracle_stops_in_time_and_going_on_does_not_stop(carla):
    _, _, rows, out = run("step_out", action="oracle", ticks=700)
    m = b1.metrics(rows)
    assert out["outcome"] == "stopped" and m["collision"] == 0 and m["stop_distance_m"] > 1.0 and m["decision_time_s"] < 0.2
    _, _, rows, out = run("step_out", action="GO", ticks=700)
    assert out["outcome"] == "passed" and b1.metrics(rows)["min_dist_m"] < 4.0
    _, _, rows, out = run("parallel", action=lambda prev: "BRAKE" if prev and prev["ttc_to_walker"] <= 2.6 else "GO", ticks=700)
    assert b1.metrics(rows)["unneeded_brake"] == 1
    _, _, rows, out = run("parallel", action="GO", ticks=700)
    assert out["outcome"] == "passed" and b1.metrics(rows)["unneeded_brake"] == 0


def test_pixel_helpers_range_and_curb_distance(carla):
    built = run("step_out", ticks=1)[1]
    s, lane_w = built["scene"], 3.5
    f, h = CAM["f"], CAM["z"]
    box_bottom = CAM["h"] / 2 + f * h / 30.0                       # a foot 30 m ahead (camera frame)
    u = CAM["w"] / 2 + f * (lane_w / 2 + 0.3) / 30.0               # exactly on the curb line
    box = (u - 20, box_bottom - 100, u + 20, box_bottom)
    assert s["range_m"](box, 0.0) == pytest.approx(30.0 + CAM["x"], abs=0.01) and s["curb_dist_m"](box, 0.0) == pytest.approx(0.0, abs=0.01)
    box2 = (u - 20 - f * 2.0 / 30.0, box[1], u + 20 - f * 2.0 / 30.0, box[3])
    assert s["curb_dist_m"](box2, 0.0) == pytest.approx(2.0, abs=0.05)


def test_bad_actions_collisions_and_teardown(carla):
    ctx = fc.make_ctx(1)
    b1.build(ctx, 1, "step_out")
    with pytest.raises(ValueError):
        b1.apply("HONK", 0)
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id="walker.pedestrian.0002")))
    out = b1.step(0)
    assert out["done"] and out["outcome"] == "collision"
    b1.teardown()
    assert all(a.destroyed for a in ctx.world.actors)


def test_a_full_stop_before_the_onset_ends_as_stopped_not_timeout(carla):
    for variant in ("step_out", "parallel"):
        ctx, built, rows, out = run(variant, action="BRAKE", ticks=700)
        assert out["outcome"] == "stopped"


def test_the_walker_walks_toward_the_ego_facing_it(carla):
    _, built, rows, _ = run("parallel", ticks=30)
    walker = built["actors"]["walker"]
    assert abs(walker.get_transform().rotation.yaw - 180.0) < 1.0 and rows[-1]["walker_x"] < rows[0]["walker_x"]      # the fake road runs along +x


def test_a_route_through_a_junction_is_vetoed(carla):
    ctx = fc.make_ctx(1)
    pilot = b1.B1(ctx, 1, "step_out")
    wp = ctx.map.get_waypoint(ctx.spawn_points[0].location)
    assert pilot._curb_clear(wp, 60.0)
    ctx.map.get_waypoint = lambda loc, project_to_road=True, lane_type=None: types.SimpleNamespace(is_junction=loc.x > 40.0, lane_type="Sidewalk")
    assert not pilot._curb_clear(wp, 60.0)


def test_the_bank_label_is_graded(carla):
    _, built, rows, _ = run("step_out", ticks=700)
    onset = next(r["t_sim"] for r in rows if r["onset"])
    lane = next(r["t_sim"] for r in rows if r["onset"] == 0 and r["walker_in_lane"] and r["t_sim"] > onset)
    assert [built["label"](t) for t in (onset - 0.2, onset + 0.1, lane + 0.1)] == ["GO", "SLOW", "BRAKE"]
    assert built["oracle"](onset + 0.1) == "BRAKE"
    _, built, _, _ = run("parallel", ticks=700)
    assert built["label"](10.0) == "GO"
