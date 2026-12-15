"""SB client: scene setup, camera, control loop, logging.

Replicates the Ch3 open_loop_run_braking.py loop: busy loop, camera callback fills
a 10-slot queue (new frames dropped when full), at most one frame sent per
iteration as zlib(pickle(raw RGB array)), brake command arrives on a listener
thread, PID throttle until the speed is forced at y < 90, stop at speed < 0.1.
The CARLA world is NOT ticked from here: it keeps evolving while frames are in
flight (asynchronous with respect to compute).
"""
import csv
import json
import math
import os
import socket
import threading
import time
from queue import Empty, Full, Queue

import carla
import numpy as np

from runners.framing import pack, recv_msg, send_msg, unpack
from runners.netdelay import DelayedPipe, DelayLog, DelayTrace

MPH = 0.44704


class SBClient:
    def __init__(self, scn, args, out_dir, delay_trace=None):
        self.scn, self.args, self.out = scn, args, out_dir
        self.speed_mps = args.speed_mph * MPH
        self.veh_name = args.vehicle
        self.brake_cfg = scn["brake"][self.veh_name]
        self.client = carla.Client(args.carla_host, args.carla_port)
        self.client.set_timeout(30.0)
        self.policy = args.send_policy or scn.get("client", {}).get("send_policy", "latest_only")
        assert self.policy in ("latest_only", "fifo_all"), self.policy
        self.q = Queue(maxsize=scn["frame_queue"] if self.policy == "fifo_all" else 1)
        self.slot_lock = threading.Lock()
        self.in_flight = None          # frame id awaiting ack (latest_only)
        self.frames_dropped = 0
        self.frames_captured = 0
        self.cmd_q = Queue()
        self.frame_counter = 0
        self.frames = {}
        self.t0 = None
        self.events = {}
        self.first_brake_time = self.stopped_time = None
        self.brake_engaged = False
        self.transmit = True
        self.last_speed, self.last_time, self.filtered_decel, self.brake_cmd = 0.0, time.time(), 0.0, 0.0
        self.speed_forced = False
        self.delay_trace = delay_trace or DelayTrace(None)
        self.dlog = DelayLog(os.path.join(out_dir, "delays.csv"))

    # ---- scene -------------------------------------------------------
    def setup_scene(self):
        scn = self.scn
        self.world = self.client.load_world(scn["carla"]["map"])
        w = scn["carla"]["weather"]
        self.world.set_weather(carla.WeatherParameters(
            cloudiness=w["cloudiness"], precipitation=w["precipitation"], wind_intensity=w["wind"],
            sun_altitude_angle=w["sun_altitude"], sun_azimuth_angle=w["sun_azimuth"]))
        for a in self.world.get_actors():
            if "vehicle" in a.type_id or "walker" in a.type_id:
                a.destroy()
        lib = self.world.get_blueprint_library()
        dummy = self.world.spawn_actor(lib.find("vehicle." + self.veh_name),
                                       carla.Transform(carla.Location(0, 0, 2), carla.Rotation()))
        bbox_x = dummy.bounding_box.extent.x
        dummy.destroy()
        e = scn["ego"]["spawn"]
        self.ego = self.world.spawn_actor(
            lib.find("vehicle." + self.veh_name),
            carla.Transform(carla.Location(x=e["x"], y=100.0 + bbox_x, z=e["z"]), carla.Rotation(yaw=e["yaw"])))
        self.ego.set_autopilot(False)
        o = scn["obstacle"]
        obp = lib.filter(o[self.args.obstacle])[0]
        if obp.has_attribute("color"):
            obp.set_attribute("color", "255,0,0")
        s = o["spawn"]
        self.obstacle = self.world.spawn_actor(
            obp, carla.Transform(carla.Location(x=s["x"], y=s["y"], z=s["z"]), carla.Rotation(yaw=s["yaw"])))
        self.obstacle.set_simulate_physics(False)
        self.obstacle_y = s["y"]
        cam = scn["camera"]
        bp = lib.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(cam["width"]))
        bp.set_attribute("image_size_y", str(cam["height"]))
        bp.set_attribute("fov", str(cam["fov"]))
        self.camera_fps = float(self.args.camera_fps or cam.get("fps", 10))
        if self.camera_fps > 0:
            bp.set_attribute("sensor_tick", "%.6f" % (1.0 / self.camera_fps))
        p = cam["pose"]
        self.camera = self.world.spawn_actor(
            bp, carla.Transform(carla.Location(x=p["x"], y=p["y"], z=p["z"]), carla.Rotation(pitch=p["pitch"])),
            attach_to=self.ego)
        self.camera.listen(self._on_image)
        self.world_settings = self.world.get_settings()

    def _on_image(self, image):
        try:
            if len(image.raw_data) != image.height * image.width * 4:
                return
            item = (image, self.ego.get_location(), time.time(), image.timestamp)
            self.frames_captured += 1
            if self.policy == "fifo_all":
                try:
                    self.q.put_nowait(item)          # Ch3: new frame dropped when the queue is full
                except Full:
                    self.frames_dropped += 1
            else:
                with self.slot_lock:                 # latest_only: keep only the newest unsent frame
                    try:
                        self.q.get_nowait()
                        self.frames_dropped += 1
                    except Empty:
                        pass
                    self.q.put_nowait(item)
        except Exception:
            pass

    # ---- network -----------------------------------------------------
    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.args.server_host, self.args.server_port))
        # Without a delay profile, send inline like the Ch3 client: a full socket buffer blocks the
        # loop (TCP backpressure), which shapes queueing. With a profile, messages go through the
        # delay line, which must not block the loop.
        self.direct = self.delay_trace.vals is None
        self.pipe_up = DelayedPipe(self.delay_trace, "up", self.dlog, lambda b: send_msg(self.sock, b))
        self.pipe_down = DelayedPipe(self.delay_trace, "down", self.dlog, self._deliver_cmd)
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.listener.start()

    def _listen(self):
        while True:
            try:
                m = recv_msg(self.sock)
                if m is None:
                    break
                t = time.time()
                cmd = unpack(m)
                if "ack" in cmd:
                    if self.direct:
                        self._on_ack(cmd)
                    else:
                        self.pipe_down.put((cmd, t), msg_id="ack%s" % cmd["ack"])
                if cmd.get("brake"):
                    if self.direct:
                        self._deliver_cmd((cmd, t))
                    else:
                        self.pipe_down.put((cmd, t), msg_id=cmd.get("frame_id"))
            except Exception:
                break

    def _on_ack(self, cmd):
        if self.in_flight == cmd.get("ack"):
            self.in_flight = None

    def _deliver_cmd(self, item):
        cmd, t_arrive_raw = item
        if "ack" in cmd:
            self._on_ack(cmd)
            return
        cmd["_t_server_reply_recv"] = t_arrive_raw
        cmd["_t_deliver"] = time.time()
        self.cmd_q.put(cmd)

    # ---- control -----------------------------------------------------
    def pid_throttle(self, cur, target, kp=0.6, deadband=1):
        err = target - cur
        if abs(err) < deadband:
            return 0.4
        return max(0.0, min(kp * err, 1.0))

    def filtered_decel_step(self, speed, now, alpha=0.3):
        dt = now - self.last_time
        raw = max(0.0, (self.last_speed - speed) / dt) if dt > 0 else 0.0
        self.filtered_decel = alpha * raw + (1 - alpha) * self.filtered_decel
        self.last_speed, self.last_time = speed, now
        return self.filtered_decel

    def brake_controller(self):
        c = self.brake_cfg
        if self.filtered_decel >= c["max_decel"]:
            self.brake_cmd = max(0.0, self.brake_cmd - c["max_ramp"])
            return self.brake_cmd
        desired = max(0.0, min(c["kp"] * (c["target_decel"] - self.filtered_decel), 1.0))
        if desired > self.brake_cmd:
            self.brake_cmd = min(self.brake_cmd + c["max_ramp"], desired)
        else:
            self.brake_cmd = max(self.brake_cmd - c["max_ramp"], desired)
        return self.brake_cmd

    def bumper_gap(self, ego_tf):
        ob_tf = self.obstacle.get_transform()
        dx, dy = ob_tf.location.x - ego_tf.location.x, ob_tf.location.y - ego_tf.location.y
        yaw = math.radians(ego_tf.rotation.yaw)
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
        rel = math.radians(ob_tf.rotation.yaw - ego_tf.rotation.yaw)
        eb, ob = self.ego.bounding_box.extent, self.obstacle.bounding_box.extent
        ob_half = abs(math.cos(rel)) * ob.x + abs(math.sin(rel)) * ob.y
        return fwd - eb.x - ob_half

    # ---- main loop ---------------------------------------------------
    def run(self):
        tk = open(os.path.join(self.out, "ticks.csv"), "w", newline="")
        tw = csv.writer(tk)
        tw.writerow(["sim_time", "wall_time", "frame_id", "ego_x", "ego_y", "ego_z", "ego_yaw", "ego_speed",
                     "ego_accel", "tgt_x", "tgt_y", "tgt_z", "tgt_speed", "bumper_gap", "throttle", "steer",
                     "brake", "frame_sent"])
        throttle = steer = brake = 0.0
        self.t0 = time.time()
        last_log = 0.0
        timeout_s = self.args.timeout_s
        stop_reason = "timeout"
        while time.time() - self.t0 < timeout_s:
            now = time.time()
            rel = now - self.t0
            vel = self.ego.get_velocity()
            speed = float(np.linalg.norm([vel.x, vel.y, vel.z]))
            loc = self.ego.get_location()

            if not self.brake_engaged:
                if loc.y < self.scn["ego"]["speed_force"]["when_y_below"] and not self.speed_forced:
                    yaw = self.ego.get_transform().rotation.yaw
                    f = carla.Rotation(yaw=yaw).get_forward_vector()
                    self.ego.set_target_velocity(carla.Vector3D(f.x * self.speed_mps, f.y * self.speed_mps,
                                                                f.z * self.speed_mps))
                    self.speed_forced = True
                    self.events["speed_forced"] = {"wall_time": now, "y": loc.y, "speed_mps": speed}
                else:
                    throttle, brake = self.pid_throttle(speed, self.speed_mps), 0.0

            if not self.cmd_q.empty():
                cmd = self.cmd_q.get()
                self.transmit = False
                self.brake_engaged = True
                if self.first_brake_time is None:
                    self.first_brake_time = rel
                    bl = self.ego.get_location()
                    self.events["brake_received"] = {
                        "frame_id": cmd.get("frame_id"), "wall_time": now, "rel_time": rel,
                        "sim_time": self.world.get_snapshot().timestamp.elapsed_seconds,
                        "x": bl.x, "y": bl.y, "z": bl.z, "server_processing_time": cmd.get("server_processing_time"),
                        "t_server_reply_recv": cmd["_t_server_reply_recv"]}
                    if self.obstacle is not None:
                        self.obstacle.destroy()
                        self.obstacle = None

            if self.brake_engaged:
                self.filtered_decel_step(speed, now)
                brake, throttle = self.brake_controller(), 0.0
                if self.stopped_time is None and speed < self.scn["stop_speed_mps"]:
                    self.stopped_time = rel
                    sl = self.ego.get_location()
                    self.events["stopped"] = {"wall_time": now, "rel_time": rel, "x": sl.x, "y": sl.y, "z": sl.z,
                                              "sim_time": self.world.get_snapshot().timestamp.elapsed_seconds}
                    stop_reason = "stopped"
                    break
            elif self.obstacle is not None and loc.y < self.obstacle_y - 20.0:
                stop_reason = "passed_obstacle"
                break

            sent = -1
            if self.transmit and not self.q.empty() and (self.policy == "fifo_all" or self.in_flight is None):
                try:
                    with self.slot_lock:
                        image, cap_loc, cap_wall, cap_sim = self.q.get_nowait()
                except Empty:
                    image = None
                if image is not None:
                    arr = np.frombuffer(image.raw_data, dtype=np.uint8).copy()
                    arr = arr.reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1]
                    fid = self.frame_counter
                    ser = pack({"frame_id": fid, "timestamp": cap_wall, "rgb_frame": arr, "frame_type": "I"})
                    send_wall = time.time()
                    sl = self.ego.get_location()
                    self.frames[fid] = {
                        "frame_id": fid, "capture_wall": cap_wall, "capture_sim": float(cap_sim),
                        "capture_x": cap_loc.x, "capture_y": cap_loc.y, "capture_z": cap_loc.z,
                        "send_wall": send_wall, "send_rel": send_wall - self.t0, "send_y": sl.y,
                        "speed_mph": speed / MPH, "bytes": len(ser), "age_at_send_ms": (send_wall - cap_wall) * 1000.0,
                        "policy": self.policy}
                    if self.policy == "latest_only":
                        self.in_flight = fid
                    if self.direct:
                        try:
                            send_msg(self.sock, ser)
                        except OSError:
                            # server already closed after issuing the brake; the reply is in flight
                            self.transmit = False
                        up = 0.0
                    else:
                        up = self.pipe_up.put(ser, msg_id=fid)
                    self.frames[fid]["net_delay_up_ms"] = up
                    self.frame_counter += 1
                    sent = fid

            self.ego.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))

            if now - last_log >= 0.02:
                last_log = now
                tf = self.ego.get_transform()
                tt = self.obstacle.get_location() if self.obstacle is not None else None
                gap = self.bumper_gap(tf) if self.obstacle is not None else ""
                acc = self.ego.get_acceleration()
                fwd = tf.get_forward_vector()
                a_long = acc.x * fwd.x + acc.y * fwd.y + acc.z * fwd.z
                tw.writerow(["%.4f" % self.world.get_snapshot().timestamp.elapsed_seconds, "%.6f" % now,
                             sent, "%.3f" % tf.location.x, "%.3f" % tf.location.y, "%.3f" % tf.location.z,
                             "%.2f" % tf.rotation.yaw, "%.4f" % speed, "%.4f" % a_long,
                             "%.3f" % tt.x if tt else "", "%.3f" % tt.y if tt else "",
                             "%.3f" % tt.z if tt else "", "0.0" if tt else "", gap if gap == "" else "%.3f" % gap,
                             "%.3f" % throttle, "%.3f" % steer, "%.3f" % brake, int(sent >= 0)])
        tk.close()
        self.events["end"] = {"reason": stop_reason, "rel_time": time.time() - self.t0}
        self.events["frames"] = {"policy": self.policy, "camera_fps": self.camera_fps,
                                 "captured": self.frames_captured, "sent": self.frame_counter,
                                 "dropped": self.frames_dropped}
        self.events["run_wall_start"] = self.t0
        return stop_reason

    def finish(self):
        with open(os.path.join(self.out, "frames.csv"), "w", newline="") as fh:
            rows = list(self.frames.values())
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        with open(os.path.join(self.out, "client_events.json"), "w") as fh:
            json.dump(self.events, fh, indent=1, default=str)
        self.dlog.close()
        for a in (getattr(self, "camera", None), getattr(self, "ego", None), getattr(self, "obstacle", None)):
            try:
                if a is not None:
                    a.destroy()
            except Exception:
                pass
        try:
            self.pipe_up.close(); self.pipe_down.close(); self.sock.close()
        except Exception:
            pass
