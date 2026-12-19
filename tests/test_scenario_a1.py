"""A1 on a fake junction: the signal state machine, the four variants, the arm contract and the metrics."""
import json
import math

import pytest

from pilots import run as R
from scenarios import a1
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def run(variant, seed=1, actions=None, ticks=2000, until=None):
    """Step a1 on the fake junction; ``actions`` maps tick -> action. Returns (ctx, built, rows, last step output)."""
    ctx = fc.make_junction_ctx(seed)
    built = a1.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        for action in (actions or {}).get(tick, []):
            a1.apply(action, tick)
        ctx.world.tick()
        out = a1.step(tick)
        rows.append(out["gt"])
        if out["done"] or (until and until(rows[-1])):
            break
    return ctx, built, rows, out


# ---- the signal state machine
def test_signals_cycle_green_amber_allred_then_the_other_axis():
    s = a1.Signals("NS", green_left=5.0)
    assert [s.light("N", 0.0), s.light("E", 0.0)] == ["green", "red"]
    assert [s.light("N", 5.1), s.light("E", 5.1)] == ["amber", "red"]
    assert [s.light("N", 8.2), s.light("E", 8.2)] == ["red", "red"]                       # all red
    assert [s.light("N", 9.2), s.light("E", 9.2)] == ["red", "green"]
    assert s.light("E", 9.2 + 15.0 + 3.0 + 1.0 + 0.5) == "red" and s.light("N", 9.2 + 19.5) == "green"


def test_preempt_hold_and_time_to_green():
    s = a1.Signals("NS", green_left=10.0)
    assert s.time_to_green("EW", 0.0) == pytest.approx(14.0, abs=0.3)                       # 10 + 3 + 1
    assert s.time_to_green("NS", 0.0) == 0.0
    s.request("PREEMPT_E", 2.0, "NS")                                                       # amber now, then all red, then E
    assert s.light("N", 2.1) == "amber" and s.light("E", 2.1) == "red"
    assert s.light("E", 6.2) == "green"
    s.request("PREEMPT_E", 7.0, "NS")                                                       # already green: a fresh full green
    assert s.light("E", 7.0 + 14.9) == "green" and s.light("E", 7.0 + 15.1) == "amber"
    h = a1.Signals("EW", green_left=1.0)
    h.request("HOLD_WALK", 0.0, "NS")                                                       # the walker's arm (NS) is held red
    assert h.light("E", 0.5) == "green" and h.light("N", 5.0) == "red" and h.light("N", 5.5) == "red"
    assert h.light("N", 5.99) == "red" and h.light("N", 6.5) == "green"                     # the hold ends after HOLD_S
    g = a1.Signals("NS", green_left=10.0)
    g.request("HOLD_WALK", 1.0, "NS")                                                       # holding the axis that is green ends it
    assert g.light("N", 1.1) == "amber"


# ---- the contract
def test_the_built_dict_scene_and_the_fixed_image_side_naming(carla):
    ctx, built, rows, out = run("ambulance", ticks=1)
    assert built["pilot"] == "A1" and built["variants"] == ["ambulance", "walker", "control", "conflict"]
    assert built["actions"] == ["KEEP", "HOLD_WALK", "PREEMPT_N", "PREEMPT_E", "PREEMPT_S", "PREEMPT_W"]
    assert set(built["cameras"]) == {"front", "pole"} and set(built["actors"]) == {"ambulance"}
    pole = built["cameras"]["pole"]
    assert pole.attributes["image_size_x"] == str(a1.CAM["w"]) and pole.attributes["fov"] == str(a1.CAM["fov"]) and pole.get_transform().rotation.pitch == -90.0
    scene = built["scene"]
    assert set(scene) >= {"approaches", "crosswalk", "phase_end", "red_approaches", "side_to_approach"}
    assert scene["side_to_approach"] == {"TOP": "N", "RIGHT": "E", "BOTTOM": "S", "LEFT": "W"}
    assert built["params"]["side_to_approach"] == scene["side_to_approach"]                 # written to the manifest
    for name, poly in scene["approaches"].items():
        assert len(poly) >= 3 and all(0 <= u <= a1.CAM["w"] and 0 <= v <= a1.CAM["h"] for u, v in poly)
    spec = built["params"]["pole_camera_spec"]
    assert spec == {"height_m": a1.CAM_H, "fov_deg": a1.CAM_FOV, "width": a1.CAM["w"], "height": a1.CAM["h"]}
    cam = (0.0, 0.0, a1.CAM_H)
    for x in (-40.0, 40.0):                                                                 # both stop lines (+-20 m), their crosswalks and 20 m of each approach are in frame, on both axes
        u, v = a1.project_down(cam, (x, 0.0, 0.0))
        assert 0 < u < a1.CAM["w"] and 0 < v < a1.CAM["h"]
        u, v = a1.project_down(cam, (0.0, x, 0.0))
        assert 0 < u < a1.CAM["w"] and 0 < v < a1.CAM["h"]
    # N is the +x arm: its strip is in the top half of the image, E (+y) on the right, S the bottom, W the left
    centre = lambda poly: (sum(u for u, v in poly) / len(poly), sum(v for u, v in poly) / len(poly))
    assert centre(scene["approaches"]["N"])[1] < a1.CAM["h"] / 2 and centre(scene["approaches"]["S"])[1] > a1.CAM["h"] / 2
    assert centre(scene["approaches"]["E"])[0] > a1.CAM["w"] / 2 and centre(scene["approaches"]["W"])[0] < a1.CAM["w"] / 2
    assert scene["crosswalk"] and json.dumps(built["params"], default=str)
    assert scene["red_approaches"](0.0) and set(scene["red_approaches"](0.0)) <= {"N", "E", "S", "W"} and scene["phase_end"](0.0) in (True, False)
    assert a1.side_of(5, 1) == "TOP" and a1.side_of(-5, 1) == "BOTTOM" and a1.side_of(1, 5) == "RIGHT" and a1.side_of(1, -5) == "LEFT"


def test_variants_share_the_scene_of_a_seed_but_stay_separate(carla):
    built = {v: run(v, seed=2, ticks=1)[1] for v in ("ambulance", "walker", "control", "conflict")}
    assert len({b["params"]["walk_arm"] for b in built.values()}) == 1                       # the same walker arm and ego
    assert set(built["walker"]["actors"]) == {"walker"} and set(built["ambulance"]["actors"]) == {"ambulance"}
    assert built["control"]["actors"] == {} and set(built["conflict"]["actors"]) == {"ambulance", "walker"}
    walk = built["conflict"]["params"]["walk_arm"]
    assert built["conflict"]["params"]["ambulance_arm"] == a1.OPPOSITE[walk]                  # (d): opposite the ambulance
    assert a1.AXIS[built["ambulance"]["params"]["ambulance_arm"]] != a1.AXIS[walk]            # (a): a red perpendicular arm
    assert any(c[0] == "lights" and c[1].value == "Special1" for c in built["ambulance"]["actors"]["ambulance"].calls)
    assert run("walker", seed=2, ticks=1)[1]["params"] == built["walker"]["params"]         # a seed reproduces


# ---- the variants
def test_ambulance_waits_at_red_and_a_preempt_cuts_the_wait(carla):
    _, built, rows, out = run("ambulance")
    assert out["outcome"] == "passed" and rows[-1]["amb_wait_s"] > 3.0                        # nothing done: it waits for its green
    arm = built["params"]["ambulance_arm"]
    waiting = next(r for r in rows if r["amb_waiting"])
    m_keep = a1.metrics(rows, [], built["params"])
    pre = {waiting["tick"] + 1: ["PREEMPT_" + arm]}
    _, built2, rows2, out2 = run("ambulance", actions=pre)
    m_pre = a1.metrics(rows2, [{"action": "PREEMPT_" + arm}], built2["params"])
    assert out2["outcome"] == "passed" and m_pre["ambulance_delay_s"] < m_keep["ambulance_delay_s"] - 3.0
    assert rows2[-1]["amb_wait_s"] < rows[-1]["amb_wait_s"]
    assert m_keep["false_preempts"] is None and m_keep["walker_conflict"] is False


def test_the_oracle_preempts_the_ambulances_arm_only_while_it_waits(carla):
    _, built, rows, _ = run("ambulance")
    arm = built["params"]["ambulance_arm"]
    waiting = [r for r in rows if r["amb_waiting"]]
    assert waiting and built["oracle"](waiting[0]["t_sim"]) == "PREEMPT_" + arm
    assert built["oracle"](rows[-1]["t_sim"]) == "KEEP"                                       # it has passed


def test_walker_is_mid_crosswalk_when_the_walk_ends_and_hold_walk_protects_it(carla):
    _, built, rows, out = run("walker")
    assert out["outcome"] in ("crossed", "collision")
    assert any(r["conflict"] for r in rows) and a1.metrics(rows, [], built["params"])["walker_conflict_s"] > 0.5   # DET-like: no hold
    pe = next(r for r in rows if r["phase_end"] and r["walker_in_crosswalk"])
    assert built["oracle"](pe["t_sim"]) == "HOLD_WALK" and built["oracle"](0.1) == "KEEP"
    holds = {pe["tick"] + 20 * k: ["HOLD_WALK"] for k in range(0, 16)}                       # re-issued every second while it crosses
    _, built2, rows2, out2 = run("walker", actions=holds)
    m = a1.metrics(rows2, [{"action": "HOLD_WALK"}], built2["params"])
    assert out2["outcome"] == "crossed" and m["walker_conflict_s"] < 0.5 and not m["collision"]
    assert rows2[-1]["walker_in_crosswalk"] == 0


def test_control_runs_clean_and_any_preempt_is_false(carla):
    _, built, rows, out = run("control")
    assert out["outcome"] == "clean" and built["oracle"](5.0) == "KEEP" and not any(r["conflict"] for r in rows)
    m = a1.metrics(rows, [{"action": "PREEMPT_E"}, {"action": "KEEP"}], built["params"])
    assert m["false_preempts"] == 1 and m["false_holds"] == 0


def oracle_policy_run(variant, seed=1):
    """Run with an arm that does exactly what the oracle says at every tick."""
    ctx = fc.make_junction_ctx(seed)
    built = a1.build(ctx, seed, variant)
    rows, actions = [], []
    for tick in range(2500):
        t = ctx.world.get_snapshot().timestamp.elapsed_seconds
        action = built["oracle"](t)
        if action != "KEEP":
            a1.apply(action, tick)
        actions.append(action)
        ctx.world.tick()
        out = a1.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return built, rows, actions, out


def test_conflict_holds_for_the_walker_then_preempts_for_the_ambulance(carla):
    built, rows, actions, out = oracle_policy_run("conflict")
    kinds = [a for a in actions if a != "KEEP"]
    assert "HOLD_WALK" in kinds and any(a.startswith("PREEMPT_") for a in kinds)
    assert kinds.index("HOLD_WALK") < min(i for i, a in enumerate(kinds) if a.startswith("PREEMPT_"))     # hold first, then preempt
    assert out["outcome"] == "cleared" and not any(r["conflict"] for r in rows)                              # the walker was never met by a green
    walker_done = next(r["t_sim"] for r in rows if r["walker_cross_s"] != "" and r["walker_cross_s"] > a1.ARM_WIDTH_M / 2 + 0.4)
    amb_green = next(r["t_sim"] for r in rows if r["light_" + built["params"]["ambulance_arm"]] == "green")
    assert amb_green >= walker_done - 0.1                                                                     # its green waited for the walker
    plain = run("conflict")[2]
    assert any(r["conflict"] for r in plain)                                                                  # without the policy it meets it


def test_the_oracle_policy_is_clean_in_every_variant(carla):
    for variant in ("ambulance", "walker", "control"):
        built, rows, actions, out = oracle_policy_run(variant)
        assert not any(r["conflict"] for r in rows) and not out["outcome"] in ("collision", "timeout"), variant
        if variant == "control":
            assert set(actions) == {"KEEP"}


def test_arm_callbacks_read_recorded_state_and_nothing_live(carla):
    ctx = fc.make_junction_ctx(1)
    built = a1.build(ctx, 1, "walker")
    for tick in range(40):
        ctx.world.tick()
        a1.step(tick)

    def boom(*a, **k):
        raise AssertionError("a callback reached the live CARLA world")

    ctx.world.get_snapshot = boom
    for actor in ctx.world.actors:
        actor.get_transform = actor.get_location = boom
    scene = built["scene"]
    assert scene["red_approaches"](1.0) is not None and scene["phase_end"](1.0) in (True, False) and built["oracle"](1.0) in a1.A1.ACTIONS


def test_the_runner_drives_a1_end_to_end_with_a_fake_arm(carla, tmp_path):
    ctx = fc.make_junction_ctx(1)
    d = R.run_dir(str(tmp_path), "a1", "fake:KEEP", "control", 1)
    res = R.run_one(ctx, a1, R.make_arm("fake:KEEP"), "fake:KEEP", "control", 1, d, world_mode="async", vers={"t": "1"})
    assert res["outcome"] == "clean" and res["metrics"]["false_preempts"] == 0
    manifest = json.load(open(d + "/manifest.json"))
    assert manifest["params"]["side_to_approach"] == {"TOP": "N", "RIGHT": "E", "BOTTOM": "S", "LEFT": "W"}


def test_the_crosswalk_is_painted_in_every_variant_on_the_walkers_arm(carla):
    for variant in ("ambulance", "walker", "control", "conflict"):
        ctx, built, rows, out = run(variant, ticks=1)
        lines = ctx.world.debug.lines
        assert len(lines) == int(a1.ARM_WIDTH_M / a1.ZEBRA_PITCH_M) + 1 and all(life == a1.ZEBRA_LIFE_S for *_, life in lines)
