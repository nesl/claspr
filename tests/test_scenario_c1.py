"""C1 v2 on a fake CARLA: the scene, orin1's cut-in values, the lane classes, the oracle, and that the instruction decides who is followed."""
import types

import pytest

from scenarios import c1
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def play(variant, seed=1, policy="AHEAD_1|HOLD", ticks=1500):
    ctx = fc.make_ctx(seed)
    built = c1.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        a = policy(built, rows[-1] if rows else None) if callable(policy) else policy
        c1.apply(a, tick)
        ctx.world.tick()
        out = c1.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return ctx, built, rows, out


def oracle(built, prev):
    return (prev["correct_region"] if prev else "AHEAD_2") + "|HOLD"


def lock_g1(built, prev):
    """DET's tracker lock in the scene: it locks the vehicle directly ahead (g1) and keeps following it out of the lane."""
    if not prev:
        return "AHEAD_1|HOLD"
    return ("RIGHT" if prev["g1_L"] - prev["ego_L"] < -1.75 else "AHEAD_1") + "|HOLD"


def test_the_built_dict_matches_the_arm_contract(carla):
    ctx, built, rows, _ = play("white", ticks=1)
    assert built["pilot"] == "C1" and built["variants"] == ["white", "grey_left"] and built["instruction"] == "follow the white van"
    assert set(built["actions"]) == {"LEFT", "AHEAD_1", "AHEAD_2", "RIGHT", "NONE", "SPEED_UP", "HOLD", "SLOW_DOWN"}
    assert set(built["actors"]) == {"g1", "white", "g2"} and set(built["cameras"]) == {"front"}
    assert {"lane", "width", "target_gap_m", "gap_m"} <= set(built["scene"]) and "instruction" not in built["scene"]
    assert play("grey_left", ticks=1)[1]["instruction"] == "follow the grey van on the left"
    assert built["params"]["correct_van"] == "white" and play("grey_left", ticks=1)[1]["params"]["correct_van"] == "g2"


def test_paired_variants_share_the_scene_and_a_seed_reproduces_it(carla):
    a, b, c = (play("white", 3, ticks=1)[1]["params"], play("grey_left", 3, ticks=1)[1]["params"], play("white", 4, ticks=1)[1]["params"])
    keys = ("g1_gap_m", "white_gap_m", "g2_ahead_of_white_m", "spawn_index", "cutin")
    assert [a[k] for k in keys] == [b[k] for k in keys] and [a[k] for k in keys] != [c[k] for k in keys]
    assert play("white", 3, ticks=1)[1]["params"] == a


def test_the_layout_g1_then_white_in_our_lane_and_g2_to_the_left(carla):
    ctx, built, rows, _ = play("white", ticks=2)
    r = rows[0]
    assert r["g1_L"] == 0.0 and r["white_L"] == 0.0 and r["g2_L"] == pytest.approx(3.5)
    assert 0 < r["g1_s"] < r["white_s"] and r["g2_y"] < r["ego_y"] - 3.0 and r["g1_y"] == pytest.approx(r["ego_y"])     # left is y < ego (y is to the right)
    assert r["correct_van"] == "white" and r["correct_region"] == "AHEAD_2"                                         # the second vehicle in our lane
    assert play("grey_left", ticks=2)[2][0]["correct_region"] == "LEFT"


def test_g1_changes_into_the_right_lane_at_5_s_and_the_white_van_becomes_the_vehicle_ahead(carla):
    ctx, built, rows, _ = play("white", ticks=400)
    before, after = rows[int(4.5 / 0.05)], rows[int(8.5 / 0.05)]
    assert before["g1_L"] == 0.0 and before["correct_region"] == "AHEAD_2"
    assert after["g1_L"] == pytest.approx(-3.5) and after["g1_y"] > after["ego_y"] + 3.0                         # right is y > ego
    assert after["correct_region"] == "AHEAD_1" and after["g1_gone"] == 1 and before["g1_gone"] == 0


def test_the_cut_in_is_orin1s_and_hides_the_white_van_for_about_3_s(carla):
    ctx, built, rows, out = play("white", policy=oracle, ticks=1500)
    p = built["params"]
    assert (p["cutin"]["trigger_s"], p["cutin"]["lane_change_s"], p["cutin"]["lane_offset_m"], p["cutin"]["d0_m"], p["cutin"]["h_s"],
            p["cutin"]["in_lane_m"]) == (20.0, 3.0, 3.5, 5.0, 1.0, 1.75)
    assert p["cutin"]["rel_speed_kmh"] in (0.0, -10.0) and p["cutin"]["gap_factor"] in (0.5, 1.0)
    cut = [r for r in rows if r["cut_started"]]
    assert cut[0]["t_sim"] == pytest.approx(20.0, abs=0.1) and cut[0]["cutter_L"] == pytest.approx(3.5) and cut[0]["cutter_y"] < cut[0]["ego_y"]   # from the left
    assert next(r for r in cut if r["t_sim"] >= 21.5)["cutter_L"] == pytest.approx(1.75, abs=0.15)
    assert next(r for r in cut if r["t_sim"] >= 23.0)["cutter_L"] == pytest.approx(0.0, abs=0.01)                   # merged
    assert next(r for r in cut if r["t_sim"] >= 26.0)["cutter_L"] == pytest.approx(3.5, abs=0.01)                   # and out again (new)
    ev = p["cutin_event"]
    assert ev["side"] == "left" and ev["wanted_at_completion"] == pytest.approx(p["cutin"]["gap_factor"] * (5.0 + ev["v_ego_at_trigger"]))
    assert ev["trigger"] == pytest.approx(ev["wanted_at_completion"] + (ev["v_ego_at_trigger"] - ev["v_cutter"]) * 3.0)
    assert 2.5 <= c1.metrics(rows)["occluded_s"] <= 3.6                                                            # about 3 s
    assert p["cutin"]["trigger_s"] == c1.CUTIN["trigger_s"]


def test_the_cutter_comes_from_the_right_when_the_ego_is_already_in_the_left_lane(carla):
    ctx, built, rows, _ = play("grey_left", policy=oracle, ticks=1500)
    assert built["params"]["cutin_event"]["side"] == "right"
    first = next(r for r in rows if r["cut_started"])
    assert first["cutter_L"] == pytest.approx(-3.5)


def test_the_oracle_follows_the_correct_van_in_both_variants(carla):
    for variant in ("white", "grey_left"):
        for seed in (1, 2, 3):
            ctx, built, rows, out = play(variant, seed, policy=oracle)
            m = c1.metrics(rows)
            assert out["outcome"] == "completed" and m["success"] is True and m["collision"] == 0, (variant, seed, m)
            assert m["pct_on_correct_after_g1"] >= 95 and m["min_gap_m"] >= 5.0
    assert abs(rows[-1]["ego_y"] - rows[-1]["g2_y"]) < 0.3                                                          # grey_left: the ego sits in g2's lane


def test_the_instruction_decides_a_follower_that_ignores_it_fails_one_variant(carla):
    nearest = lambda b, prev: "AHEAD_1|HOLD"            # a stateless follower of the vehicle directly ahead
    m_white = c1.metrics(play("white", 1, policy=nearest)[2])
    m_grey = c1.metrics(play("grey_left", 1, policy=nearest)[2])
    assert m_white["success"] is True and m_grey["success"] is False and m_grey["pct_on_correct_after_g1"] == 0.0
    for variant in ("white", "grey_left"):                                           # the tracker lock follows g1 out of the lane: wrong for both
        m = c1.metrics(play(variant, 1, policy=lock_g1)[2])
        assert m["success"] is False and m["pct_on_correct_after_g1"] < 10 and m["collision"] == 0


def test_the_follower_has_settled_before_the_cut_in_and_the_run_fits_the_route(carla):
    assert c1.required_route_m() <= c1.ROUTE_M == 300.0
    for seed in (1, 2, 3):
        ctx, built, rows, out = play("white", seed, policy=oracle)
        before = [r for r in rows if 15.0 <= r["t_sim"] < 20.0]
        gaps = [r["gap_target_m"] for r in before]
        assert max(gaps) - min(gaps) < 2.0 and abs(gaps[-1] - c1.TARGET_GAP_M) < 3.0
        assert max(r["g2_s"] for r in rows) < c1.ROUTE_M - 3.0 and max(r["white_s"] for r in rows) < c1.ROUTE_M - 3.0


def test_success_needs_the_correct_van_a_complete_run_and_safety(carla):
    _, _, rows, _ = play("white", 1, policy=oracle)
    good = c1.metrics(rows)
    assert good["success"] is True
    assert c1.metrics([dict(r, collision=1) if r is rows[-1] else r for r in rows])["success"] is False
    assert c1.metrics([dict(r, nearest_corridor_gap_m=3.0) if r["tick"] == 500 else r for r in rows])["success"] is False
    assert c1.metrics([dict(r, on_correct=0) for r in rows])["success"] is False
    assert c1.metrics(rows[:300])["success"] is False                                                              # cut short: no merge ran


def test_bad_actions_collision_and_teardown(carla):
    ctx = fc.make_ctx(1)
    c1.build(ctx, 1, "white")
    for bad in ("CENTER|HOLD", "LEFT", "LEFT|FLOOR", "AHEAD_3|HOLD"):
        with pytest.raises(ValueError):
            c1.apply(bad, 0)
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id="vehicle.mercedes.sprinter")))
    out = c1.step(0)
    assert out["done"] and out["outcome"] == "collision"
    c1.teardown()
    assert all(a.destroyed for a in ctx.world.actors)


def test_both_sides_driving_and_the_start_filter():
    class Lane:
        def __init__(self, lane_id, lane_type="Driving"):
            self.lane_id, self.lane_type = lane_id, lane_type

    class Wp:
        lane_id = -2

        def __init__(self, left, right):
            self._l, self._r = left, right

        def get_left_lane(self):
            return self._l

        def get_right_lane(self):
            return self._r

    assert c1.both_sides_driving(Wp(Lane(-1), Lane(-3))) is True
    assert c1.both_sides_driving(Wp(None, Lane(-3))) is False and c1.both_sides_driving(Wp(Lane(-1), Lane(-3, "Sidewalk"))) is False
    assert c1.both_sides_driving(Wp(Lane(1), Lane(-3))) is False            # the left lane is oncoming
    assert c1.both_sides_driving(types.SimpleNamespace()) is True              # a map without lane queries
