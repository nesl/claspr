"""CARLA smoke test for a pilot scenario: build it, tick it with a scripted arm, print the outcome and a few GT columns.

    python tools/pilot_smoke.py c1 white --host 127.0.0.1 --port 2600 --seed 1 --ticks 800 [--action "CENTER|HOLD"]
Needs the carla client on PYTHONPATH and a server in synchronous mode is set here (fixed_delta_seconds 0.05).
"""
import argparse
import importlib
import sys

import numpy as np


def oracle_action(built, world):
    """The pilot's oracle at the world's *simulation* time (elapsed_seconds is not zero-based on a live server), as an arm action string."""
    o = built["oracle"](world.get_snapshot().timestamp.elapsed_seconds)
    return o if isinstance(o, str) else "|".join(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id"), ap.add_argument("variant")
    ap.add_argument("--host", default="127.0.0.1"), ap.add_argument("--port", type=int, default=2600)
    ap.add_argument("--seed", type=int, default=1), ap.add_argument("--ticks", type=int, default=800)
    ap.add_argument("--action", default=None, help="constant action applied every tick (default: the oracle)")
    ap.add_argument("--map", default="Town03")
    a = ap.parse_args()
    import carla
    from scenarios.ctx import Ctx

    client = carla.Client(a.host, a.port)
    client.set_timeout(30.0)
    world = client.load_world(a.map) if client.get_world().get_map().name.split("/")[-1] != a.map else client.get_world()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    ctx = Ctx(client=client, world=world, map=world.get_map(), bp_lib=world.get_blueprint_library(),
              spawn_points=world.get_map().get_spawn_points(), rng=np.random.default_rng(a.seed), out_dir="/tmp")
    mod = importlib.import_module("scenarios." + a.id)
    built = mod.build(ctx, a.seed, a.variant)
    out = None
    try:
        for tick in range(a.ticks):
            action = a.action or oracle_action(built, world)
            mod.apply(action, tick)
            world.tick()
            out = mod.step(tick)
            if tick % 40 == 0:
                print(tick, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out["gt"].items() if k in ("t_sim", "ego_speed", "gap_target_m", "gap_m", "min_dist")})
            if out["done"]:
                break
        print("outcome", out and out["outcome"], "params", built["params"])
    finally:
        mod.teardown()
        s.synchronous_mode = False
        world.apply_settings(s)


if __name__ == "__main__":
    sys.path.insert(0, ".")
    main()
