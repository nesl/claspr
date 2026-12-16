"""SD dry run: CARLA Town01 + scripted driver + arbiter. One real backend (runners/model_server.py), others FAKE.

    runners/gpulock.sh python -m runners.sd.run_sd --carla-port 2600 --net wifi --label dry1

The run writes results/SD/<run_id>/{ticks.csv, arbiter_ticks.csv, arbiter_switches.csv, arbiter_meta.json,
events.json, run_meta.json}. Perception stand-in: ground-truth gap; the served detections are not fed back yet.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from runners.sd.backends import FakeBackend, TcpBackend
from runners.sd.build import ROOT, build_arbiter, fake_factory, load_cfg
from runners.sd.loop import run_loop


class CarlaEnv:
    def __init__(self, cfg, host, port, dt=0.1):
        import carla
        self.carla = carla
        self.cfg, self.dt = cfg, dt
        self.client = carla.Client(host, port)
        self.client.set_timeout(60.0)
        self.actors = []
        self.latest = None
        self.new = False
        self.ph = {p["name"]: p for p in cfg["phases"]}
        self.t_wall = None

    def _spawn(self, bp_id, x, y, z, yaw, physics=True, color=None):
        c = self.carla
        bp = self.world.get_blueprint_library().find(bp_id)
        if color and bp.has_attribute("color"):
            bp.set_attribute("color", color)
        a = self.world.spawn_actor(bp, c.Transform(c.Location(x=x, y=y, z=z), c.Rotation(yaw=yaw)))
        a.set_simulate_physics(physics)
        self.actors.append(a)
        return a

    def reset(self):
        c, cfg = self.carla, self.cfg
        self.world = self.client.load_world(cfg["carla"]["map"])
        w = cfg["carla"]["weather"]
        self.world.set_weather(c.WeatherParameters(cloudiness=w["cloudiness"], precipitation=w["precipitation"],
                                                   wind_intensity=w["wind"], sun_altitude_angle=w["sun_altitude"],
                                                   sun_azimuth_angle=w["sun_azimuth"]))
        for a in self.world.get_actors():
            if "vehicle" in a.type_id or "walker" in a.type_id:
                a.destroy()
        e = cfg["ego"]["spawn"]
        self.ego = self._spawn(cfg["ego"]["blueprint"], e["x"], e["y"], e["z"], e["yaw"])
        ld = self.ph["follow"]["leader"]
        self.leader_v = ld["speed_mps"]
        self.leader = self._spawn(ld["blueprint"], e["x"], e["y"] - ld["ahead_m"], 0.5, -90.0, physics=False)
        self.leader_y = e["y"] - ld["ahead_m"]
        ob = self.ph["obstacle"]["obstacle"]
        self._ob, self.revealed = ob, False
        if ob.get("reveal_gap_m") is None:
            self._spawn_obstacle()
        self.target = None
        cam = self.cfg["camera"]
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        for k, v in (("image_size_x", cam["width"]), ("image_size_y", cam["height"]), ("fov", cam["fov"])):
            bp.set_attribute(k, str(v))
        bp.set_attribute("sensor_tick", "%.4f" % (1.0 / cam["fps"]))
        p = cam["pose"]
        self.camera = self.world.spawn_actor(
            bp, c.Transform(c.Location(x=p["x"], y=p["y"], z=p["z"]), c.Rotation(pitch=p["pitch"])), attach_to=self.ego)
        self.actors.append(self.camera)
        self.camera.listen(self._on_image)
        self.has_leader = True
        self._t0 = time.time()
        self.has_obstacle = self.revealed
        self.t_wall = None
        time.sleep(1.0)
        return self.obs()

    def _on_image(self, image):
        a = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        self.latest = np.ascontiguousarray(a[:, :, 2::-1])     # BGRA -> RGB
        self.new = True

    def remove_leader(self):
        if self.has_leader:
            self.leader.destroy()
            self.has_leader = False

    def _spawn_obstacle(self):
        ob = self._ob
        self.obstacle = self._spawn(ob["blueprint"], ob["x"], ob["y"], ob["z"] + 0.3, ob["yaw"], physics=False, color="255,0,0")
        self.has_obstacle, self.revealed = True, True

    def _maybe_reveal(self):
        r = self._ob.get("reveal_gap_m")
        if r is not None and not self.revealed:
            from runners.sd.driver import bumper_gap
            if bumper_gap(self.ego.get_transform().location.y, self._ob["y"], "obstacle") <= r:
                self._spawn_obstacle()

    def remove_obstacle(self):
        if self.has_obstacle:
            self.obstacle.destroy()
            self.has_obstacle = False

    def spawn_target(self):
        t = self.ph["surveil"]["target"]
        s = t["spawn"]
        self.target = self._spawn(t["blueprint"], s["x"], s["y"], s["z"], s["yaw"])
        self.target_v = t["speed_mps"]

    def step(self, dt, throttle, brake):
        c = self.carla
        self.ego.apply_control(c.VehicleControl(throttle=float(throttle), brake=float(brake)))
        if self.has_leader:
            amp = self.ph["follow"]["leader"].get("speed_amp_mps", 0.0)
            if amp:
                import math
                self.leader_v = self.ph["follow"]["leader"]["speed_mps"] + amp * math.sin(
                    2 * math.pi * (time.time() - self._t0) / self.ph["follow"]["leader"].get("speed_period_s", 6.0))
            self.leader_y -= self.leader_v * dt
            tf = self.leader.get_transform()
            self.leader.set_transform(c.Transform(c.Location(x=tf.location.x, y=self.leader_y, z=tf.location.z), tf.rotation))
        if self.target is not None:
            self.target.set_target_velocity(c.Vector3D(0.0, self.target_v, 0.0))
        now = time.time()
        self.t_wall = (self.t_wall or now) + dt           # fixed 10 Hz schedule
        time.sleep(max(0.0, self.t_wall - now))
        self._maybe_reveal()
        return self.obs()

    def obs(self):
        v = self.ego.get_velocity()
        tf = self.ego.get_transform()
        frame = self.latest if self.new else None
        self.new = False
        return {"t": float(self.world.get_snapshot().timestamp.elapsed_seconds), "ego_y": tf.location.y,
                "ego_speed": float(np.linalg.norm([v.x, v.y, v.z])),
                "leader": (self.leader_y, self.leader_v) if self.has_leader else None,
                "obstacle": self.cfg_obstacle_y() if self.has_obstacle else None,
                "target": (self.target.get_transform().location.y, self.target_v) if self.target is not None else None,
                "frame": frame}

    def cfg_obstacle_y(self):
        return self.ph["obstacle"]["obstacle"]["y"]

    def close(self):
        for a in reversed(self.actors):
            try:
                if a.type_id.startswith("sensor"):
                    a.stop()
                a.destroy()
            except Exception:
                pass


def wait_port(host, port, timeout=180):
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = socket.socket()
        s.settimeout(0.5)
        try:
            s.connect((host, port)); s.close(); return True
        except OSError:
            time.sleep(0.5)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--carla-host", default="127.0.0.1")
    ap.add_argument("--carla-port", type=int, default=None)
    ap.add_argument("--net", default="wifi")
    ap.add_argument("--label", default="dry")
    ap.add_argument("--model-gpu", type=int, default=1)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--summaries", default=None)
    ap.add_argument("--orin", action="store_true", help="real backend = YOLO server on the Orin (ssh), see SD.yaml dry_run.orin")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.cfg)
    dr = dict(cfg["dry_run"])
    if a.orin:
        dr.update(dr["orin"])
    port = a.carla_port or dr["carla_port"]
    run_id = "SD_dry_%s_%s_%s" % (a.net, a.label, time.strftime("%H%M%S"))
    out = os.path.join(a.out_root, "SD", run_id)
    os.makedirs(out, exist_ok=True)
    real = dr["real"]
    ready = os.path.join(out, "server.ready")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.model_gpu), PYTHONPATH=ROOT)
    orin_ssh = os.environ.get("ORIN_SSH", "nesl@172.17.13.100")
    orin_host = orin_ssh.split("@")[-1]
    if a.orin:
        rout = "~/claspr/results/server_runs/%s" % run_id
        rdy = rout + "/server.ready"
        rcmd = ("source ~/claspr/env.sh; mkdir -p %s; rm -f %s; cd ~/claspr/repo; $CLASPR_PY -m runners.orin.server_orin "
                "--model %s --weights ~/claspr/models/%s --host 0.0.0.0 --port %d --out-dir %s --trigger frames_3 --k 1000000 "
                "--annotate 0 --warmup 5 --ready-file %s") % (rout, rdy, real["rung"], real["engine"], real["port"], rout, rdy)
        srv = subprocess.Popen(["ssh", orin_ssh, rcmd], stdout=open(os.path.join(out, "server.log"), "w"),
                               stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 300 and srv.poll() is None:
            if subprocess.call(["ssh", orin_ssh, "test -f %s" % rdy]) == 0:
                break
            time.sleep(1.0)
        else:
            srv.kill()
            raise SystemExit("orin server not ready, see %s/server.log" % out)
        ready = os.path.join(out, "server.ready")
        open(ready, "w").write("remote\n")
    cmd = [sys.executable, "-m", "runners.model_server", "--model", real["rung"], "--port", str(real["port"]),
           "--out-dir", os.path.join(out, "server"), "--trigger", "frames_3", "--k", "1000000", "--annotate", "0",
           "--warmup", "5", "--ready-file", ready]
    if not a.orin:
        srv = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=open(os.path.join(out, "server.log"), "w"),
                               stderr=subprocess.STDOUT)
    t0 = time.time()
    while not os.path.exists(ready) and time.time() - t0 < 240 and srv.poll() is None:
        time.sleep(0.5)
    if not os.path.exists(ready):
        srv.kill()
        raise SystemExit("model server not ready, see %s/server.log" % out)

    real_key = "%s@%s" % (real["rung"], real["placement"])
    box = {}

    def factory(key):
        if key == real_key:
            warm = [np.full((cfg["camera"]["height"], cfg["camera"]["width"], 3), 114, np.uint8)] * real["warmup_frames"]
            return TcpBackend(key, host=orin_host if a.orin else "127.0.0.1", port=real["port"], warmup_frames=warm)
        return box["fake"](key)

    arb, table = build_arbiter(cfg, a.summaries, a.net, factory=factory, out_dir=out, load_scale=dr["load_scale"],
                               table_overrides=dr["table"],
                               extra_meta={"timed": False, "note": "functional dry run, no A6000 lock, latency not for reporting"})
    box["fake"] = fake_factory(table, dr["load_scale"], realtime=True)
    envc = CarlaEnv(cfg, a.carla_host, port)
    meta = {"label": a.label, "net": a.net, "real_backend": real_key, "fake_backends": "all others",
            "perception": "ground-truth gap stand-in", "carla_port": port, "emulated": not a.orin, "timed": False, "real_backend_host": orin_host if a.orin else "127.0.0.1"}
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
    try:
        envc.reset()
        run_loop(cfg, envc, arb, out, dt=0.1, realtime=False)
    finally:
        arb.mgr.close()
        envc.close()
        srv.terminate()
    print(out)


if __name__ == "__main__":
    main()
