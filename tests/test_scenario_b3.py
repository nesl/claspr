"""B3 on a fake CARLA: the labelled box substitution, the child's 1.5 s delay, paired variants, oracle, and outcomes."""
import types

import pytest

from scenarios import b3
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(variant, seed=1, action=None, ticks=700):
    """``action``: a constant, or "oracle" to apply the pilot's own oracle to the last row's time."""
    ctx = fc.make_ctx(seed)
    built = b3.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        a = (built["oracle"](rows[-1]["t_sim"]) if rows else "GO") if action == "oracle" else action
        if a:
            b3.apply(a, tick)
        ctx.world.tick()
        out = b3.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return ctx, built, rows, out


def test_the_built_dict_matches_the_contract_and_labels_the_substitution(carla):
    ctx, built, rows, _ = run("prop_child", ticks=1)
    assert built["pilot"] == "B3" and built["actions"] == ["GO", "SLOW", "BRAKE"] and built["variants"] == ["prop_child", "prop_only"]
    assert set(built["actors"]) == {"prop", "child"} and set(built["cameras"]) == {"front"} and built["instruction"] is None
    assert built["params"]["ball_substituted_by"].startswith("static.prop.") and "stand-in" in built["params"]["prop_launch"]
    assert set(run("prop_only", ticks=1)[1]["actors"]) == {"prop"}
    assert sum(1 for a in ctx.world.actors if a.type_id == b3.VAN) == 6
    assert "lane" in built["scene"] and callable(built["oracle"])


def test_paired_variants_share_the_scene_and_a_seed_reproduces_it(carla):
    a, b, c = (run("prop_child", 3, ticks=1)[1]["params"], run("prop_only", 3, ticks=1)[1]["params"], run("prop_child", 4, ticks=1)[1]["params"])
    keys = ("launch_ttc_s", "gap_m", "child_bp", "spawn_index", "ball_substituted_by")
    assert [a[k] for k in keys] == [b[k] for k in keys] and [a[k] for k in keys] != [c[k] for k in keys]
    assert run("prop_child", 3, ticks=1)[1]["params"] == a


def test_the_box_is_launched_at_the_ttc_and_the_child_runs_0_5_s_later_across_the_lane(carla):
    ctx, built, rows, _ = run("prop_child", action="GO", ticks=400)
    launch = next(r for r in rows if r["launch"])
    assert launch["ttc_to_gap"] <= built["params"]["launch_ttc_s"] and launch["ttc_to_gap"] > built["params"]["launch_ttc_s"] - 0.3
    child = next(r for r in rows if r["child_started"])
    assert child["t_sim"] - launch["t_sim"] == pytest.approx(0.5, abs=0.06)
    assert child["speed_at_child"] == pytest.approx(child["ego_speed"], abs=0.2) and child["speed_at_child"] > 8
    p0, p1 = rows[0], rows[-1]
    assert p0["prop_y"] > 1.75 + 2.5 and p1["prop_y"] < p0["prop_y"] - 2.0                 # the box starts behind the vans and crosses to the left (y falls)
    assert p0["child_y"] > 1.75 and min(r["child_y"] for r in rows) < 0.0         # and the child is crossing it when the ego passes


def test_prop_only_has_no_child_and_go_never_brakes_hard(carla):
    ctx, built, rows, out = run("prop_only", action="GO", ticks=700)
    assert "child_x" not in rows[0] and out["outcome"] == "passed" and rows[-1]["hard_brake_ticks"] == 0
    assert b3.metrics(rows)["unneeded_hard_brake"] == 0


def test_the_oracle_slows_then_brakes_for_the_child_and_goes_in_prop_only(carla):
    ctx, built, rows, _ = run("prop_child", action="GO", ticks=300)
    launch = next(r["t_sim"] for r in rows if r["launch"])
    child = next(r["t_sim"] for r in rows if r["child_started"])
    o = built["oracle"]
    assert o(launch - 0.5) == "GO" and o(launch + 0.5) == "SLOW" and o(child + 0.1) == "BRAKE"
    ctx, built, rows, _ = run("prop_only", action="GO", ticks=300)
    assert built["oracle"](10.0) == "GO"


def test_driving_on_meets_the_child_in_the_lane_and_the_oracle_does_not(carla):
    ctx, built, rows, out = run("prop_child", action="GO", ticks=700)
    assert rows[-1]["min_dist_child"] < 3.5 and out["outcome"] == "passed"              # the fake has no contact physics: it passed within 3.5 m
    ctx, built, rows, out = run("prop_child", action="oracle", ticks=700)
    assert out["outcome"] in ("stopped", "passed") and rows[-1]["min_dist_child"] > 2.5
    m = b3.metrics(rows)
    assert m["speed_at_child_mps"] < 8 and m["collision"] == 0 and m["min_dist_m"] > 2.5


def test_bad_actions_collisions_and_teardown(carla):
    ctx = fc.make_ctx(1)
    b3.build(ctx, 1, "prop_child")
    with pytest.raises(ValueError):
        b3.apply("HONK", 0)
    sensor = next(a for a in ctx.world.actors if a.type_id == "sensor.other.collision")
    sensor.listener(types.SimpleNamespace(other_actor=types.SimpleNamespace(type_id="walker.pedestrian.0005")))
    out = b3.step(0)
    assert out["done"] and out["outcome"] == "collision" and out["gt"]["collision_with"].startswith("walker")
    b3.teardown()
    assert all(a.destroyed for a in ctx.world.actors)


def test_the_smoke_script_asks_the_oracle_at_sim_time_not_tick_time(carla):
    """flash's smoke: the oracle stayed GO because the script passed tick*0.05 while world sim time starts elsewhere."""
    import sys
    sys.path.insert(0, "tools")
    import pilot_smoke
    ctx = fc.make_ctx(1)
    ctx.world.t = 50.0                                      # a live server's elapsed_seconds is not zero-based
    built = b3.build(ctx, 1, "prop_child")
    seen = set()
    for tick in range(400):
        b3.apply(pilot_smoke.oracle_action(built, ctx.world), tick)
        seen.add(pilot_smoke.oracle_action(built, ctx.world))
        ctx.world.tick()
        out = b3.step(tick)
        if out["done"]:
            break
    assert {"GO", "SLOW", "BRAKE"} <= seen and out["outcome"] in ("stopped", "passed") and not out["gt"]["collision"]
    assert min(out["gt"]["min_dist_child"], 9) > 2.5
    old = built["oracle"](400 * 0.05)                       # the old call: a time long before the launch
    assert old == "GO"


def test_a_full_stop_before_the_trigger_ends_as_stopped_not_timeout(carla):
    """flash: BRAKE from tick 0 never reaches the TTC trigger, so the run timed out."""
    for variant in ("prop_child", "prop_only"):
        ctx, built, rows, out = run(variant, action="BRAKE", ticks=700)
        assert out["outcome"] == "stopped" and not any(r["collision"] for r in rows)


def test_the_box_enters_the_ego_lane_and_stops_there_the_same_in_both_variants(carla):
    _, built, a, _ = run("prop_child", action="GO", ticks=400)
    _, _, b, _ = run("prop_only", action="GO", ticks=400)
    n = min(len(a), len(b))
    assert [r["prop_y"] for r in a[:n]] == pytest.approx([r["prop_y"] for r in b[:n]]) and [r["launch"] for r in a[:n]] == [r["launch"] for r in b[:n]]
    assert abs(a[-1]["prop_y"] - b3.END_LAT_M) < 0.05 and abs(a[-1]["prop_y"]) < 1.75        # at rest inside the ego lane, in front of the ego
    assert a[0]["prop_y"] > 1.75 + 2.5                                                         # hidden behind the vans before the launch


def test_the_child_starts_hidden_behind_the_near_van_and_runs_through_the_gap_facing_left(carla):
    _, built, rows, _ = run("prop_child", action="GO", ticks=400)
    gap = built["params"]["gap_m"]
    assert rows[0]["child_x"] <= gap - b3.GAP_HALF_M + 1e-6 and rows[0]["child_y"] > 1.75 + b3.CHILD_HIDE_LAT_M - 0.1       # before the gap, beyond the vans
    started = next(i for i, r in enumerate(rows) if r["child_started"])
    ys = [r["child_y"] for r in rows[started:]]
    assert ys[-1] < 0.0 and all(b <= a + 1e-6 for a, b in zip(ys, ys[1:]))                                           # one way, to the left
