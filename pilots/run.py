"""Run in-loop pilots: arms x variants x seeds on a CARLA server, one run directory each (docs/scenario_interface.md).

    python -m pilots.run --id b2 --arm det,fm4b --variant stop,wave --seeds 1-5 [--host H] [--port 2600] [--pace realtime|fast]

Per run, under ``<out>/<id>/<arm>/<variant>/s<seed>/``: gt.csv (one row per world tick), decisions.csv (one row per decision of
the arm), outcome.json (outcome, the pilot's metrics, seed, variant, arm, versions), manifest.json (versions and the command
line) and, with --save-frames, frames/<cam>_<tick>.webp (lossless). A finished run (outcome.json present) is skipped unless
--force; a failing run writes error.txt and the others carry on (exit status 1 at the end).

Every run is a child process of its own (own process group), supervised by the parent: a run that has not finished ``--max-wall``
(+ ``--hard-grace``, 20 s) wall seconds after it started, whatever it is stuck in (an RPC, the arm, a teardown), has its whole group
killed; the parent then writes outcome.json with outcome ``timeout_wall`` and the last tick and simulation time it had reached
(progress.json, written every 20 ticks), clears the world and goes on with the next run. ``--inline`` runs in-process instead (debugging).

The world is asynchronous by default (``--world async``: every live run), the server running freely and the model never waited for:
a step per new server frame, sim time from the snapshots, camera frames from the sensor callbacks (the cameras' new frames go to
``arm.on_frame``, newest wins inside the arm), and a decision that ``arm.poll`` returns is applied to the scenario the moment it
arrives, stamped with the simulation time of that moment (t_apply); AoI = t_apply - t_capture. ``--world sync`` (screening only,
labelled so in the manifest and outcome) steps with world.tick(); there ``--pace realtime`` makes a tick take at least dt of wall
time, so a model's wall latency is its latency in simulated time, and ``fast`` goes as fast as the server allows (tests, fake arms).

An arm (an ``ArmProxy`` to runners/arm_server.py; the callbacks in built["scene"] and built["oracle"] run on its reader thread, so
the scenarios answer them from recorded state) has reset(built, seed, variant), on_frame(cam, t_capture, bgr), poll(t_now) -> list of
{action, t_capture, t_input, t_output, frame_id, skipped} (``t_now`` is wall time.monotonic()) and close(). The built-in arm
``fake:<ACTION>[:<latency_s>]`` answers every frame with one action after a fixed wall latency (for tests and dry runs).
"""
import argparse
import csv
import importlib
import inspect
import json
import os
import platform
import queue
import subprocess
import sys
import time

import numpy as np

from runners.paths import DATA
from scenarios.ctx import Ctx

OUT_ROOT = os.environ.get("PILOT_OUT") or os.path.join(DATA, "pilots")
DEFAULT_MAX_WALL_S = 300.0
PILOT_MAX_WALL_S = {"c2": 900.0}   # C2's zone takes longer to drive through than the other pilots' runs (the oracle hit 540 s on a shared GPU)
HARD_GRACE_S = 20.0           # beyond --max-wall: the run's own check gets this long to end it before the parent kills the group
PROGRESS_EVERY = 20           # ticks between writes of progress.json
MAP = "Town03"
DT = 0.05
POLL_S = 0.005          # async: how long to wait for a server frame before polling the arm again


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


def apply_options(module, items):
    """``--opt key=value`` items to the scenario's ``set_options`` (a scenario without options refuses them); returns the options in force."""
    if not items:
        return {}
    if not hasattr(module, "set_options"):
        raise ValueError("scenario %s has no options (--opt)" % module.__name__.split(".")[-1])
    pairs = [item.split("=", 1) for item in items]
    if any(len(p) != 2 for p in pairs):
        raise ValueError("--opt wants key=value, got %s" % ", ".join(items))
    return module.set_options(**dict(pairs))


def make_arm(name, host="127.0.0.1", port=5600):
    """An arm by name: ``fake:<ACTION>[:<latency_s>]`` here, anything else an ``ArmProxy`` to the arm server (runners/arm_server.py)."""
    if name.startswith("fake:"):
        _, action, *rest = name.split(":")
        return FakeArm(action, rest[0] if rest else 0.0)
    from runners.arm_proxy import ArmProxy
    return ArmProxy(name, host, port)


def roi_view(module, cam, bgr):
    """What the arm is shown: the scenario's fixed model-input crop of the pole frame (A1's ROI-A1, native pixels), else the whole frame."""
    roi = getattr(module, "ROI_XYXY", None)
    if roi is None or cam != "pole":
        return bgr
    x0, y0, x1, y1 = roi
    return bgr[y0:y1, x0:x1].copy()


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


def compute_metrics(module, gt, decisions, params):
    """The module's ``metrics``: ``(gt, decisions, params)`` (B2) or ``(rows)`` (B1, B3, C1, C2), by its arity."""
    if not hasattr(module, "metrics"):
        return {}
    arity = len(inspect.signature(module.metrics).parameters)
    return module.metrics(gt, decisions, params) if arity >= 3 else module.metrics(gt)


def run_one(ctx, module, arm, arm_name, variant, seed, directory, pace="fast", save_frames=False, vers=None, argv=None,
            world_mode="async", max_wall_s=300.0):
    """One run on a prepared ctx; returns the outcome dict. ``ctx.world`` is already in ``world_mode`` (see main).

    async: a step per new server frame (``world.wait_for_tick``), camera frames from the sensor callbacks, and a decision is
    applied the moment it arrives (the arm is polled between frames too), at the simulation time of that moment. sync:
    ``world.tick()`` per step, the model still never waited for. Sync runs are labelled screening in the manifest.
    """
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
        world_info = {"world": world_mode, "label": "screening (synchronous world)" if world_mode == "sync" else "live (asynchronous world)"}
        json.dump({"versions": vers or versions(), "argv": argv or sys.argv, "pilot": built.get("pilot"), "arm": arm_name,
                   "variant": variant, "seed": seed, "params": built["params"], "actions": built["actions"],
                   "map": getattr(ctx.map, "name", None) or getattr(module, "MAP", MAP), "bridge_gpu": BRIDGE_GPU(), **world_info},
                  open(os.path.join(directory, "manifest.json"), "w"), indent=1, default=str)
        gt, decisions, outcome = [], [], None
        tick, last_frame, last_capture, wall0 = -1, None, None, time.monotonic()
        while True:
            t0, fresh = time.monotonic(), True
            if world_mode == "sync":
                ctx.world.tick()
            else:
                try:
                    frame = ctx.world.wait_for_tick(POLL_S).frame
                    fresh, last_frame = frame != last_frame, frame
                except RuntimeError:       # no new server frame within POLL_S: the arm is still polled below
                    fresh = False
            out = None
            if fresh:
                tick += 1
                out = module.step(tick)
                gt.append(out["gt"])
                if tick % PROGRESS_EVERY == 0:
                    _progress(directory, tick, out["gt"].get("t_sim"))
            while not frames.empty():
                cam, image = frames.get_nowait()
                last_capture = image.timestamp
                arm.on_frame(cam, image.timestamp, roi_view(module, cam, to_bgr(image)))
                if save_frames:
                    _save(directory, cam, tick, to_bgr(image))
            if out is not None and last_capture is not None:
                out["gt"]["t_capture_sim"] = last_capture             # the newest camera frame the arm has been offered
            for d in arm.poll(time.monotonic()):
                t_apply = ctx.world.get_snapshot().timestamp.elapsed_seconds
                module.apply(d["action"], max(tick, 0))
                decisions.append({"frame_id": d.get("frame_id"), "t_capture_sim": d["t_capture"], "t_input_wall": d.get("t_input"),
                                  "t_output_wall": d.get("t_output"), "t_apply_sim": t_apply, "aoi_s": t_apply - d["t_capture"],
                                  "action": d["action"], "skipped": d.get("skipped", 0)})
            if out is not None and out["done"]:
                outcome = out["outcome"]
                break
            if time.monotonic() - wall0 > max_wall_s:
                break
            if world_mode == "sync" and pace == "realtime":
                time.sleep(max(0.0, DT - (time.monotonic() - t0)))
        outcome = outcome or "timeout"
        metrics = compute_metrics(module, gt, decisions, built["params"])
    finally:
        for sensor in listening:
            try:
                sensor.stop()
            except (AttributeError, RuntimeError):
                pass
        module.teardown()
        clean_world(ctx.world)
        arm.close()
    writer = flush_frames()
    write_csv(os.path.join(directory, "gt.csv"), gt)
    write_csv(os.path.join(directory, "decisions.csv"), decisions, DECISION_FIELDS)
    result = {"outcome": outcome, "metrics": metrics, "seed": seed, "variant": variant, "arm": arm_name,
              "versions": vers or versions(), "frame_writer": writer, "bridge_gpu": BRIDGE_GPU(), **world_info}
    json.dump(result, open(os.path.join(directory, "outcome.json"), "w"), indent=1, default=str)
    if os.path.exists(os.path.join(directory, "progress.json")):     # only for a run that has to be killed
        os.remove(os.path.join(directory, "progress.json"))
    return result


_WRITER = {}
WRITER_QUEUE, PUT_TIMEOUT_S, FLUSH_TIMEOUT_S = 256, 2.0, 120.0


def _writer():
    """One background thread that writes the saved frames, so the simulation loop never waits for the encoder.

    A frame that cannot be written (cv2 raises) is counted in ``_WRITER['failed']`` and skipped: the thread never dies, because a dead writer
    plus a full queue would block the simulation loop in ``put`` for ever (a B1 step_out run hung that way after a few hundred frames)."""
    if "q" not in _WRITER:
        import threading
        _WRITER.update(q=queue.Queue(maxsize=WRITER_QUEUE), failed=0, dropped=0, last_error="")

        def work():
            import cv2
            while True:
                path, bgr = _WRITER["q"].get()
                try:
                    if not cv2.imwrite(path, bgr, [cv2.IMWRITE_WEBP_QUALITY, 101]):
                        raise IOError("cv2.imwrite returned False for " + path)
                except Exception as exc:                  # noqa: BLE001 - nothing may kill the writer
                    _WRITER["failed"] += 1
                    _WRITER["last_error"] = repr(exc)
                finally:
                    _WRITER["q"].task_done()
        threading.Thread(target=work, daemon=True).start()
    return _WRITER["q"]


def flush_frames(timeout_s=FLUSH_TIMEOUT_S):
    """Wait until every queued frame is on disk, but not for ever; returns the writer's counters (failed, dropped, last_error, pending)."""
    if "q" in _WRITER:
        end = time.monotonic() + timeout_s
        while _WRITER["q"].unfinished_tasks and time.monotonic() < end:
            time.sleep(0.05)
    return frame_writer_stats()


def frame_writer_stats():
    q = _WRITER.get("q")
    return {"failed": _WRITER.get("failed", 0), "dropped": _WRITER.get("dropped", 0), "last_error": _WRITER.get("last_error", ""),
            "pending": q.unfinished_tasks if q is not None else 0}


def _save(directory, cam, tick, bgr):
    os.makedirs(os.path.join(directory, "frames"), exist_ok=True)
    try:
        _writer().put((os.path.join(directory, "frames", "{}_{}.webp".format(cam, tick)), bgr.copy()), timeout=PUT_TIMEOUT_S)
    except queue.Full:                                       # the encoder is far behind: drop the frame, never stall the simulation
        _WRITER["dropped"] += 1



def seeds(text):
    """``1-5`` or ``1,3,5`` or ``2``."""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def BRIDGE_GPU():
    """The GPU the YOLO bridge (arm server) runs on, as the operator says: env BRIDGE_GPU (e.g. "3090Ti", "A6000"); None when unset."""
    return os.environ.get("BRIDGE_GPU") or None


def _progress(directory, tick, t_sim):
    """Where the run has got to, for the parent if it has to kill it (written through a temp file)."""
    path = os.path.join(directory, "progress.json")
    with open(path + ".tmp", "w") as fh:
        json.dump({"tick": tick, "t_sim": t_sim, "wall": time.time()}, fh)
    os.replace(path + ".tmp", path)


def connect(host, port, map_name=None):
    hook = os.environ.get("PILOT_CONNECT")           # "package.module:function" returning (client, world): for tests
    if hook:
        module_name, _, function = hook.partition(":")
        return getattr(importlib.import_module(module_name), function)(host, port)
    import carla
    client = carla.Client(host, port)
    client.set_timeout(60.0)
    world = client.get_world()
    target = map_name or MAP
    if not world.get_map().name.endswith(target):
        world = client.load_world(target)
    return client, world


def map_of(module, override=None):
    """The map a pilot runs on: ``--map``, else the scenario module's ``MAP`` (C1: Town04), else Town03."""
    return override or getattr(module, "MAP", MAP)


def max_wall_for(pilot_id, given=None):
    return given if given is not None else PILOT_MAX_WALL_S.get(pilot_id, DEFAULT_MAX_WALL_S)


def module_of(pilot_id):
    return importlib.import_module(pilot_id if "." in pilot_id else "scenarios." + pilot_id)


def child_main(spec):
    """One run, in this process (the parent starts it with ``--child <json>``)."""
    module = module_of(spec["id"])
    apply_options(module, spec.get("opts", []))                  # the child is a fresh process: the options travel in the spec
    client, world = connect(spec["host"], spec["port"], map_of(module, spec.get("map")))
    directory, seed = spec["directory"], spec["seed"]
    ctx = Ctx(client=client, world=world, map=world.get_map(), bp_lib=world.get_blueprint_library(),
              spawn_points=world.get_map().get_spawn_points(), rng=np.random.default_rng(seed), out_dir=directory)
    res = run_one(ctx, module, make_arm(spec["arm"], spec["arm_host"], spec["arm_port"]), spec["arm"], spec["variant"], seed, directory,
                  spec["pace"], spec["save_frames"], versions(client), spec["argv"], spec["world"], spec["max_wall"])
    print("{} {} {} s{}: {}".format(spec["id"], spec["arm"], spec["variant"], seed, res["outcome"]), flush=True)
    return 0


def kill_group(proc, grace=5.0):
    """Kill the child's whole process group: TERM, then KILL when it does not go in ``grace`` seconds."""
    import signal
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def supervise(spec, hard_limit_s, world=None):
    """Run one child; kill its group at ``hard_limit_s`` and write the timeout_wall outcome. Returns the outcome string."""
    directory = spec["directory"]
    os.makedirs(directory, exist_ok=True)
    t0 = time.monotonic()
    proc = subprocess.Popen([sys.executable, "-m", "pilots.run", "--child", json.dumps(spec)], start_new_session=True)
    try:
        code = proc.wait(timeout=hard_limit_s)
    except subprocess.TimeoutExpired:
        kill_group(proc)
        last = {}
        try:
            last = json.load(open(os.path.join(directory, "progress.json")))
        except (OSError, ValueError):
            pass
        result = {"outcome": "timeout_wall", "metrics": {}, "seed": spec["seed"], "variant": spec["variant"], "arm": spec["arm"],
                  "world": spec["world"], "wall_limit_s": hard_limit_s, "killed_after_s": time.monotonic() - t0,
                  "last_tick": last.get("tick"), "last_t_sim": last.get("t_sim"), "note": "killed by the parent's wall-clock watchdog"}
        json.dump(result, open(os.path.join(directory, "outcome.json"), "w"), indent=1)
        if world is not None:
            try:
                clean_world(world)       # the killed child could not destroy its actors
            except Exception as exc:     # a server that is itself stuck: say so, the next run will fail loudly
                open(os.path.join(directory, "error.txt"), "w").write("world cleanup after the kill failed: %r\n" % (exc,))
        print("{} {} {} s{}: timeout_wall (killed after {:.0f} s, last tick {})".format(
            spec["id"], spec["arm"], spec["variant"], spec["seed"], time.monotonic() - t0, last.get("tick")), flush=True)
        return "timeout_wall"
    if code != 0 and not os.path.exists(os.path.join(directory, "outcome.json")):
        open(os.path.join(directory, "error.txt"), "w").write("the run's process exited with status %s\n" % code)
        print("{} {} {} s{}: FAILED (exit {})".format(spec["id"], spec["arm"], spec["variant"], spec["seed"], code), flush=True)
        return "failed"
    return "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", default="", help="pilot id: a1 a2 b1 b2 b3 c1 c2")
    ap.add_argument("--arm", default="", help="comma-separated arm names")
    ap.add_argument("--variant", default="", help="comma-separated variants, or 'all'")
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("--out", default=OUT_ROOT)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2600)
    ap.add_argument("--arm-host", default="127.0.0.1", help="the arm server (runners/arm_server.py)")
    ap.add_argument("--arm-port", type=int, default=5600)
    ap.add_argument("--world", choices=("async", "sync"), default="async",
                    help="async: the server runs freely (all live runs); sync: world.tick() per step (screening only, labelled so)")
    ap.add_argument("--delta", type=float, default=0.0, help="async only: fixed_delta_seconds (0: variable, sim time follows wall time)")
    ap.add_argument("--max-wall", type=float, default=None, help="a run is cut off (outcome timeout) after this many wall seconds (default: %d, C2: %d)" % (DEFAULT_MAX_WALL_S, PILOT_MAX_WALL_S["c2"]))
    ap.add_argument("--pace", choices=("realtime", "fast"), default="realtime", help="sync only: a tick takes at least dt of wall time")
    ap.add_argument("--hard-grace", type=float, default=HARD_GRACE_S, help="seconds beyond --max-wall before the parent kills the run's process group")
    ap.add_argument("--inline", action="store_true", help="run in this process, with no watchdog (debugging)")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--map", default=None, help="the CARLA map (default: the scenario's MAP: Town04 for C1, else Town03); recorded in the manifest")
    ap.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                    help="a scenario option, e.g. --opt officer_pose=both_arms_up (B2 v2: officer_pose, context, onset_dist_m, officer_scale); logged in params")
    ap.add_argument("--save-frames", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo runs that already have an outcome.json")
    a = ap.parse_args(argv)
    if a.child:
        return child_main(json.loads(a.child))
    if not a.id or not a.arm or not a.variant:
        ap.error("--id, --arm and --variant are required")
    a.max_wall = max_wall_for(a.id, a.max_wall)
    if any(o.startswith("oracle_approach_m=") for o in a.opt) and not all(n == "oracle" or n.startswith("det_human") for n in a.arm.split(",")):
        ap.error("--opt oracle_approach_m is for the oracle reference arm and DET+HUMAN only (a model arm chooses when to merge itself)")
    module = module_of(a.id)
    try:
        apply_options(module, a.opt)
    except ValueError as exc:
        ap.error(str(exc))
    client, world = connect(a.host, a.port, map_of(module, a.map))
    import carla
    settings = world.get_settings()
    if a.world == "sync":
        world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=DT))
    else:
        world.apply_settings(carla.WorldSettings(synchronous_mode=False, fixed_delta_seconds=a.delta))
    failed = 0
    try:
        for seed in seeds(a.seeds):
            for variant in (module.PILOT.VARIANTS if a.variant == "all" else a.variant.split(",")):
                for arm_name in a.arm.split(","):
                    directory = run_dir(a.out, a.id, arm_name, variant, seed)
                    if os.path.exists(os.path.join(directory, "outcome.json")) and not a.force:
                        continue
                    if not a.inline:
                        spec = {"id": a.id, "arm": arm_name, "variant": variant, "seed": seed, "directory": directory, "host": a.host, "port": a.port,
                                "arm_host": a.arm_host, "arm_port": a.arm_port, "pace": a.pace, "save_frames": a.save_frames,
                                "argv": sys.argv, "world": a.world, "max_wall": a.max_wall, "opts": a.opt, "map": a.map}
                        if supervise(spec, a.max_wall + a.hard_grace, world) == "failed":
                            failed += 1
                        continue
                    ctx = Ctx(client=client, world=world, map=world.get_map(), bp_lib=world.get_blueprint_library(),
                              spawn_points=world.get_map().get_spawn_points(), rng=np.random.default_rng(seed), out_dir=directory)
                    try:
                        res = run_one(ctx, module, make_arm(arm_name, a.arm_host, a.arm_port), arm_name, variant, seed, directory, a.pace, a.save_frames,
                                      versions(client), sys.argv, a.world, a.max_wall)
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
