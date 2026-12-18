"""C1 on a fake CARLA: paired seeds, the cut-in's side, timing, lateral path and gaps (orin1's values), the two-head action."""
import math

import pytest

from scenarios import c1
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(variant, seed=1, action="CENTER|HOLD", ticks=900, stop_on_done=True):
    ctx = fc.make_ctx(seed)
    built = c1.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        c1.apply(action(rows[-1]) if callable(action) and rows else ('CENTER|HOLD' if callable(action) else action), tick)
        ctx.world.tick()
        out = c1.step(tick)
        rows.append(out["gt"])
        if out["done"] and stop_on_done:
            break
    return ctx, built, rows, out


def test_built_matches_the_arm_contract(carla):
    ctx, built, rows, _ = run("white", ticks=1)
    assert built["pilot"] == "C1" and built["variants"] == ["white", "grey_left"]
    assert built["instruction"] == "follow the white van"
    assert set(built["actions"]) == {"LEFT", "CENTER", "RIGHT", "NONE", "SPEED_UP", "HOLD", "SLOW_DOWN"}
    assert set(built["actors"]) == {"white", "grey"} and set(built["cameras"]) == {"front"}
    assert {"lane", "width", "target_gap_m", "gap_m"} <= set(built["scene"])
    assert run("grey_left", ticks=1)[1]["instruction"] == "follow the grey van on the left"


def test_paired_variants_share_the_scene_and_a_seed_reproduces_it(carla):
    a, b, c = run("white", 3, ticks=1)[1], run("grey_left", 3, ticks=1)[1], run("white", 4, ticks=1)[1]
    keys = ("lead_gap_m", "left_van_ahead_m", "spawn_index", "cutin")
    assert [a["params"][k] for k in keys] == [b["params"][k] for k in keys]
    assert [a["params"][k] for k in keys] != [c["params"][k] for k in keys]
    assert run("white", 3, ticks=1)[1]["params"] == a["params"]


def test_cutin_values_are_orin1s_and_in_the_params(carla):
    p = run("white", ticks=1)[1]["params"]["cutin"]
    assert (p["trigger_s"], p["lane_change_s"], p["lane_offset_m"], p["d0_m"], p["h_s"], p["in_lane_m"]) == (20.0, 3.0, 3.5, 5.0, 1.0, 1.75)
    assert p["rel_speed_kmh"] in (0.0, -10.0) and p["gap_factor"] in (0.5, 1.0)


def test_the_lateral_path_is_a_smoothstep():
    assert c1.cut_lateral(0, 3.5, 3.0) == 3.5 and c1.cut_lateral(3.0, 3.5, 3.0) == 0.0 and c1.cut_lateral(9, 3.5, 3.0) == 0.0
    assert c1.cut_lateral(1.5, 3.5, 3.0) == pytest.approx(1.75)


def test_the_cutter_comes_from_the_left_on_a_map_with_no_lane_query_and_merges_ahead_of_the_ego(carla):
    """Side +1 is the left: with CARLA's y to the right the cutter starts at negative y and ends at the ego lane's y."""
    ctx, built, rows, out = run("white", ticks=1200)
    assert built["params"]["cutin_side"] == "left" and built["params"]["cutin_side_sign"] == 1
    assert out["outcome"] in ("completed", "collision")
    cut = [r for r in rows if r["cut_started"]]
    first = cut[0]
    assert first["t_sim"] == pytest.approx(20.0, abs=0.1)
    assert first["cutter_y"] == pytest.approx(-3.5, abs=0.01) and first["cutter_y"] < first["ego_y"]       # starts to the left (y < ego)
    mid = next(r for r in cut if r["t_sim"] >= 21.5)
    assert mid["cutter_y"] == pytest.approx(-1.75, abs=0.15)
    done = next(r for r in cut if r["t_sim"] >= 23.0)
    assert done["cutter_y"] == pytest.approx(0.0, abs=0.01) and done["cutter_s"] > done["ego_s"]
    ev = built["params"]["cutin_event"]
    cutin = built["params"]["cutin"]
    assert ev["wanted_at_completion"] == pytest.approx(cutin["gap_factor"] * (5.0 + ev["v_ego_at_trigger"]))
    assert ev["trigger"] == pytest.approx(ev["wanted_at_completion"] + (ev["v_ego_at_trigger"] - ev["v_cutter"]) * 3.0)


def test_the_grey_van_is_in_the_adjacent_left_lane_and_the_white_in_the_ego_lane(carla):
    ctx, built, rows, _ = run("white", ticks=2)
    assert rows[0]["white_y"] == pytest.approx(rows[0]["ego_y"]) and rows[0]["grey_y"] == pytest.approx(-3.5)
    assert rows[0]["white_x"] > rows[0]["ego_x"] and rows[0]["grey_x"] > rows[0]["white_x"]


def test_the_correct_van_and_region_follow_the_variant(carla):
    for variant, van, region in (("white", "white", "CENTER"), ("grey_left", "grey", "LEFT")):
        rows = run(variant, ticks=3)[2]
        assert rows[0]["correct_van"] == van and rows[0]["correct_region"] == region
    built = run("grey_left", ticks=1)[1]
    assert built["oracle"](0.0) == ("LEFT", "HOLD")


def test_the_selected_region_sets_what_is_followed_and_on_correct(carla):
    rows = run("white", action="CENTER|HOLD", ticks=40)[2]
    assert rows[-1]["selected_van"] == "white" and rows[-1]["on_correct"] == 1
    rows = run("white", action="LEFT|HOLD", ticks=40)[2]
    assert rows[-1]["selected_van"] == "grey" and rows[-1]["on_correct"] == 0
    rows = run("white", action="NONE|HOLD", ticks=40)[2]
    assert rows[-1]["selected_van"] == "" and rows[-1]["ego_speed"] < rows[0]["ego_speed"]


def test_the_speed_head_biases_the_target_speed(carla):
    up = run("white", action="CENTER|SPEED_UP", ticks=60)[2][-1]["ego_speed"]
    down = run("white", action="CENTER|SLOW_DOWN", ticks=60)[2][-1]["ego_speed"]
    assert up > down


def test_a_bad_action_is_refused(carla):
    run("white", ticks=1)
    for bad in ("MIDDLE|HOLD", "LEFT", "LEFT|FLOOR"):
        with pytest.raises(ValueError):
            c1.apply(bad, 0)


def test_the_gt_row_and_metrics(carla):
    ctx, built, rows, out = run("white", ticks=1200)
    for k in ("tick", "t_sim", "variant", "seed", "ego_x", "white_x", "grey_x", "cutter_x", "gap_target_m", "gap_cutter_m",
              "on_correct", "selected_region", "collision", "collision_with"):
        assert k in rows[-1]
    m = c1.metrics(rows)
    assert 0 <= m["pct_ticks_on_correct"] <= 100 and m["leader_lost_events"] >= 0 and "gap_rms_m" in m


def test_collision_and_teardown(carla):
    import types
    ctx = fc.make_ctx(1)
    c1.build(ctx, 1, "white")
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id="vehicle.mercedes.sprinter")))
    out = c1.step(0)
    assert out["done"] and out["outcome"] == "collision"
    c1.teardown()
    assert all(a.destroyed for a in ctx.world.actors)


def oracle_action(row):
    return row["correct_region"] + "|HOLD"


def test_following_the_left_van_never_collides_and_keeps_a_gap_to_it(carla):
    """flash's smoke: grey_left lost its gap (NaN) and rear-ended the white van; the ego keeps its lane, so the in-lane van limits it."""
    for variant in ("grey_left", "white"):
        for seed in (1, 2, 3):
            ctx, built, rows, out = run(variant, seed=seed, action=oracle_action, ticks=1500)
            assert out["outcome"] == "completed", (variant, seed, out["outcome"])
            sel = [r for r in rows if r["selected_van"]]
            assert sel and all(r["gap_m"] == r["gap_m"] for r in sel)          # no NaN while a van is selected
            assert min(r["gap_m"] for r in rows if r["selected_van"] in ("white", "grey")) > 0
            assert min(r["gap_target_m"] for r in rows) > 0 and rows[-1]["on_correct"] == 1 or variant == "white"


def test_the_run_fits_the_300_m_route_and_the_follower_has_settled_before_the_trigger(carla):
    assert c1.required_route_m() <= c1.ROUTE_M == 300.0 and c1.required_route_m(30.0) > c1.ROUTE_M      # 30 s would not fit
    for seed in (1, 2, 3, 4, 5):
        ctx, built, rows, out = run("white", seed=seed, action=lambda r: "CENTER|HOLD", ticks=1500)
        assert out["outcome"] == "completed" and built["params"]["cutin"]["trigger_s"] == 20.0
        before = [r for r in rows if 15.0 <= r["t_sim"] < 20.0]
        gaps = [r["gap_target_m"] for r in before]
        speeds = [r["ego_speed"] for r in before]
        assert max(gaps) - min(gaps) < 2.0 and abs(gaps[-1] - c1.TARGET_GAP_M) < 3.0           # the gap is stable at the target
        assert max(speeds) - min(speeds) < 0.5
        assert max(r["white_s"] for r in rows) < c1.ROUTE_M - 5.0                              # no van leaves the route
