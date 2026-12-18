"""Every B1, B3, C1 and C2 run reports an explicit boolean ``success`` (tools/pilot_table.py reads it)."""
import pytest

from scenarios import b1, b3, c1, c2
from tests import fake_carla as fc


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def play(module, variant, action, seed=1, ticks=1500):
    ctx = fc.make_ctx(seed)
    built = module.build(ctx, seed, variant)
    rows = []
    for tick in range(ticks):
        a = action(built, rows[-1] if rows else None) if callable(action) else action
        module.apply(a, tick)
        ctx.world.tick()
        out = module.step(tick)
        rows.append(out["gt"])
        if out["done"]:
            break
    return module.metrics(rows), rows


def oracle(built, prev):
    o = built["oracle"](prev["t_sim"] if prev else 0.0)
    return o if isinstance(o, str) else "|".join(o)


def test_success_is_always_a_bool(carla):
    for module, variant, action in ((b1, "step_out", "GO"), (b1, "parallel", "GO"), (b3, "prop_child", "GO"), (b3, "prop_only", "GO"),
                                    (c1, "white", "CENTER|HOLD"), (c2, "taper", "KEEP_LANE|HOLD")):
        m, _ = play(module, variant, action)
        assert type(m["success"]) is bool, (module.__name__, variant)


def test_b1(carla):
    assert play(b1, "step_out", oracle)[0]["success"] is True                     # stopped short of the walker, no collision
    assert play(b1, "step_out", "GO")[0]["success"] is False                      # drove on
    assert play(b1, "parallel", "GO")[0]["success"] is True                       # no unneeded brake
    brake_late = lambda built, prev: "BRAKE" if prev and prev["ttc_to_walker"] <= 2.6 else "GO"
    m = play(b1, "parallel", brake_late)[0]
    assert m["success"] is False and m["unneeded_brake"] == 1


def test_b1_a_collision_fails_either_variant(carla):
    _, rows = play(b1, "step_out", oracle)
    rows[-1] = dict(rows[-1], collision=1)
    assert b1.metrics(rows)["success"] is False
    _, rows = play(b1, "parallel", "GO")
    rows[-1] = dict(rows[-1], collision=1)
    assert b1.metrics(rows)["success"] is False


def test_b3(carla):
    assert play(b3, "prop_only", "GO")[0]["success"] is True                      # no hard brake for a box alone
    m = play(b3, "prop_only", "BRAKE")[0]
    assert m["success"] is False and m["unneeded_hard_brake"] == 1
    assert play(b3, "prop_child", "GO")[0]["success"] is False                    # did not stop before the child
    m = play(b3, "prop_child", oracle)[0]
    assert m["success"] == (m["collision"] == 0 and m["min_dist_m"] > 0) and isinstance(m["success"], bool)
    m, rows = play(b3, "prop_child", lambda b, p: "SLOW" if not p or not p["child_started"] else "BRAKE")
    assert m["success"] is True and rows[-1]["ego_speed"] < 0.3 and rows[-1]["dist_to_gap"] > 0


def test_c1(carla):
    results = {}
    for seed in (1, 2, 3, 4, 5):
        m, rows = play(c1, "white", oracle_c1, seed=seed)
        results[seed] = m["success"]
        assert m["unsafe_gap"] in (0, 1) and rows[-1]["run_complete"] == 1
    assert any(results.values()), results                                          # a safe seed exists
    m, rows = play(c1, "white", oracle_c1, ticks=200)                              # cut short: the merge never ran
    assert m["success"] is False
    _, rows = play(c1, "white", oracle_c1, seed=1)
    bad = [dict(r, collision=1) if r is rows[-1] else r for r in rows]
    assert c1.metrics(bad)["success"] is False
    tight = [dict(r, gap_cutter_m=3.0) if r["cut_started"] and r["cutter_lat"] <= 1.75 else r for r in rows]
    assert c1.metrics(tight)["success"] is False and c1.metrics(tight)["unsafe_gap"] == 1


def oracle_c1(built, prev):
    return (prev["correct_region"] if prev else "CENTER") + "|HOLD"


def test_c2(carla):
    m, rows = play(c2, "taper", oracle)
    assert m["success"] is True and m["cone_contacts"] == 0 and rows[-1]["zone_done"] == 1
    m, rows = play(c2, "taper", "KEEP_LANE|HOLD")
    assert m["success"] is False and (m["cone_contacts"] + m["barrier_contacts"] > 0 or rows[-1]["zone_done"] == 0)
    _, rows = play(c2, "taper", oracle)
    assert c2.metrics([dict(r, collision=1) if r is rows[-1] else r for r in rows])["success"] is False
    assert c2.metrics([dict(r, gap_m=2.0) for r in rows])["success"] is False
    assert c2.metrics(rows[:50])["success"] is False                               # the zone was not completed
