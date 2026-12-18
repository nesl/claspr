"""Run in-loop pilots: arms x variants x seeds on a CARLA server, one run directory each (docs/scenario_interface.md).

    python -m pilots.run --id b2 --arm det,fm4b --variant stop,wave --seeds 1-5 [--host H] [--port 2600] [--pace realtime|fast]

Per run, under ``<out>/<id>/<arm>/<variant>/s<seed>/``: gt.csv (one row per world tick), decisions.csv (one row per decision of
the arm), outcome.json (outcome, the pilot's metrics, seed, variant, arm, versions), manifest.json (versions and the command
line) and, with --save-frames, frames/<cam>_<tick>.webp (lossless). A finished run (outcome.json present) is skipped unless
--force; a failing run writes error.txt and the others carry on (exit status 1 at the end).

The world runs synchronously at 20 Hz and is never held for the model: every 2nd tick the cameras' new frames go to
``arm.on_frame`` (newest wins inside the arm), decisions that ``arm.poll`` returns are applied to the scenario at the tick they
are polled, stamped with that tick's simulation time (t_apply), and AoI = t_apply - t_capture. With ``--pace realtime`` each
tick takes at least dt of wall time, so a model's wall latency is its latency in simulated time; ``fast`` ticks as fast as
the server allows (for tests and fake arms).

An arm (an ``ArmProxy`` to runners/arm_server.py; the callbacks in built["scene"] and built["oracle"] run on its reader thread, so
the scenarios answer them from recorded state) has reset(built, seed, variant), on_frame(cam, t_capture, bgr), poll(t_now) -> list of
{action, t_capture, t_input, t_output, frame_id, skipped} (``t_now`` is wall time.monotonic()) and close(). The built-in arm
``fake:<ACTION>[:<latency_s>]`` answers every frame with one action after a fixed wall latency (for tests and dry runs).
"""
import argparse
import csv
import importlib
import json
import os
import platform
import queue
import subprocess
import sys
import time

import numpy as np

from scenarios.ctx import Ctx

OUT_ROOT = os.environ.get("PILOT_OUT", "/mnt/ssd/claspr/pilots")
MAP = "Town03"
DT = 0.05
SAFETY_TICKS = 90 * 20


class FakeArm:
    """Answers every camera frame with ``action`` after ``latency_s`` of wall time; for tests and dry runs."""

    def __init__(self, action, latency_s=0.0):
        self.name = "fake:{}".format(action)
        self.action, self.latency_s, self.pending, self.frames = action, float(latency_s), [], 0

    def reset(self, built, seed, variant):
        self.pending, self.frames = [], 0

    def on_frame(self, cam, t_capture, rgb):
        self.frames += 1
        self.pending.append({"action": self.action, "t_capture": t_capture, "t_input": time.monotonic(), "frame_id": self.frames,
                             "skipped": 0, "ready": time.monotonic() + self.latency_s})

    def poll(self, t_now):
        done = [d for d in self.pending if d["ready"] <= t_now]
        self.pending = [d for d in self.pending if d["ready"] > t_now]
        return [dict({k: v for k, v in d.items() if k != "ready"}, t_output=d["ready"]) for d in done]

    def close(self):
        pass


def make_arm(name, host="127.0.0.1", port=5600):
    """An arm by name: ``fake:<ACTION>[:<latency_s>]`` here, anything else an ``ArmProxy`` to the arm server (runners/arm_server.py)."""
    if name.startswith("fake:"):
        _, action, *rest = name.split(":")
        return FakeArm(action, rest[0] if rest else 0.0)
    from runners.arm_proxy import ArmProxy
    return ArmProxy(name, host, port)


def to_bgr(image):
    """A carla.Image (BGRA bytes) as a BGR uint8 array."""
    return np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)[:, :, :3].copy()


def versions(client=None):
    out = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import cv2
        out["opencv"] = cv2.__version__
    except ImportError:
        pass
    if client is not None:
        out["carla_client"], out["carla_server"] = client.get_client_version(), client.get_server_version()
    try:
        out["runner_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except OSError:
        pass
    return out


DECISION_FIELDS = ["frame_id", "t_capture_sim", "t_input_wall", "t_output_wall", "t_apply_sim", "aoi_s", "action", "skipped"]


def write_csv(path, rows, cols=None):
    cols = list(cols or [])
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, restval="")
        w.writeheader()
        w.writerows(rows)


def run_dir(root, pilot_id, arm, variant, seed):
    return os.path.join(root, pilot_id, arm, variant, "s%d" % seed)


def clean_world(world):
    """Destroy every vehicle, walker, sensor and prop left in the world (a failed build leaves some), then tick once so the spawn points are free."""
    for pattern in ("vehicle.*", "walker.*", "sensor.*", "static.prop.*"):
        for actor in world.get_actors().filter(pattern):
            try:
                actor.destroy()
            except RuntimeError:
                pass
    world.tick()


def run_one(ctx, module, arm, arm_name, variant, seed, directory, pace="fast", save_frames=False, vers=None, argv=None):
    """One run on a prepared ctx; returns the outcome dict. ``ctx.world`` is already synchronous."""
    os.makedirs(directory, exist_ok=True)
    frames = queue.Queue()
    clean_world(ctx.world)
    try:
        built = module.build(ctx, seed, variant)
    except Exception:
        module.teardown()
        clean_world(ctx.world)
        raise
    listening = []
    try:
        for name, sensor in built["cameras"].items():
            sensor.listen(lambda image, name=name: frames.put((name, image)))
            listening.append(sensor)
        arm.reset(built, seed, variant)
        json.dump({"versions": vers or versions(), "argv": argv or sys.argv, "pilot": built.get("pilot"), "arm": arm_name,
                   "variant": variant, "seed": seed, "params": built["params"], "actions": built["actions"]},
                  open(os.path.join(directory, "manifest.json"), "w"), indent=1, default=str)
        gt, decisions, outcome = [], [], None
        tick = 0
        while tick < SAFETY_TICKS:
            t0 = time.monotonic()
            ctx.world.tick()
            out = module.step(tick)
            gt.append(out["gt"])
            while not frames.empty():
                cam, image = frames.get_nowait()
                arm.on_frame(cam, image.timestamp, to_bgr(image))
                if save_frames:
                    _save(directory, cam, tick, to_bgr(image))
            for d in arm.poll(time.monotonic()):
                module.apply(d["action"], tick)
                t_apply = out["gt"]["t_sim"]
                decisions.append({"frame_id": d.get("frame_id"), "t_capture_sim": d["t_capture"], "t_input_wall": d.get("t_input"),
                                  "t_output_wall": d.get("t_output"), "t_apply_sim": t_apply, "aoi_s": t_apply - d["t_capture"],
                                  "action": d["action"], "skipped": d.get("skipped", 0)})
            if out["done"]:
                outcome = out["outcome"]
                break
            if pace == "realtime":
                time.sleep(max(0.0, DT - (time.monotonic() - t0)))
            tick += 1
        outcome = outcome or "timeout"
        metrics = module.metrics(gt, decisions, built["params"]) if hasattr(module, "metrics") else {}
    finally:
        for sensor in listening:
            try:
                sensor.stop()
            except (AttributeError, RuntimeError):
                pass
        module.teardown()
        clean_world(ctx.world)
        arm.close()
    write_csv(os.path.join(directory, "gt.csv"), gt)
    write_csv(os.path.join(directory, "decisions.csv"), decisions, DECISION_FIELDS)
    result = {"outcome": outcome, "metrics": metrics, "seed": seed, "variant": variant, "arm": arm_name, "versions": vers or versions()}
    json.dump(result, open(os.path.join(directory, "outcome.json"), "w"), indent=1, default=str)
    return result


def _save(directory, cam, tick, bgr):
    import cv2
    os.makedirs(os.path.join(directory, "frames"), exist_ok=True)
    cv2.imwrite(os.path.join(directory, "frames", "{}_{}.webp".format(cam, tick)), bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])


def seeds(text):
    """``1-5`` or ``1,3,5`` or ``2``."""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def connect(host, port):
    import carla
    client = carla.Client(host, port)
    client.set_timeout(60.0)
    world = client.get_world()
    if not world.get_map().name.endswith(MAP):
        world = client.load_world(MAP)
    return client, world


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True, help="pilot id: a1 a2 b1 b2 b3 c1 c2")
    ap.add_argument("--arm", required=True, help="comma-separated arm names")
    ap.add_argument("--variant", required=True, help="comma-separated variants, or 'all'")
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("--out", default=OUT_ROOT)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2600)
    ap.add_argument("--arm-host", default="127.0.0.1", help="the arm server (runners/arm_server.py)")
    ap.add_argument("--arm-port", type=int, default=5600)
    ap.add_argument("--pace", choices=("realtime", "fast"), default="realtime")
    ap.add_argument("--save-frames", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo runs that already have an outcome.json")
    a = ap.parse_args(argv)
    module = importlib.import_module("scenarios." + a.id)
    client, world = connect(a.host, a.port)
    import carla
    settings = world.get_settings()
    world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=DT))
    failed = 0
    try:
        for seed in seeds(a.seeds):
            for variant in (module.PILOT.VARIANTS if a.variant == "all" else a.variant.split(",")):
                for arm_name in a.arm.split(","):
                    directory = run_dir(a.out, a.id, arm_name, variant, seed)
                    if os.path.exists(os.path.join(directory, "outcome.json")) and not a.force:
                        continue
                    ctx = Ctx(client=client, world=world, map=world.get_map(), bp_lib=world.get_blueprint_library(),
                              spawn_points=world.get_map().get_spawn_points(), rng=np.random.default_rng(seed), out_dir=directory)
                    try:
                        res = run_one(ctx, module, make_arm(arm_name, a.arm_host, a.arm_port), arm_name, variant, seed, directory, a.pace, a.save_frames,
                                      versions(client), sys.argv)
                        print("{} {} {} s{}: {}".format(a.id, arm_name, variant, seed, res["outcome"]), flush=True)
                    except Exception as exc:   # one broken run must not stop the rest
                        failed += 1
                        os.makedirs(directory, exist_ok=True)
                        open(os.path.join(directory, "error.txt"), "w").write(repr(exc) + "\n")
                        print("{} {} {} s{}: FAILED {!r}".format(a.id, arm_name, variant, seed, exc), flush=True)
    finally:
        world.apply_settings(settings)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
