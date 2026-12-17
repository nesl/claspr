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

from runners import geometry as geo
from runners.route import along_dist, speed_force_due
from runners.framing import pack, recv_msg, send_msg, unpack
from runners.netdelay import DelayedPipe, DelayLog, DelayTrace

MPH = 0.44704


def pace_period(control_hz):
    """Seconds per control step; 0 leaves the loop unpaced."""
    return 1.0 / control_hz if control_hz and control_hz > 0 else 0.0


class SBClient:
    def __init__(self, scn, args, out_dir, delay_trace=None, frames_dir=None):
        self.scn, self.args, self.out = scn, args, out_dir
        self.speed_mps = args.speed_mph * MPH
        self.veh_name = args.vehicle
        self.brake_cfg = scn["brake"][self.veh_name]
        self.client = carla.Client(args.carla_host, args.carla_port)
        self.client.set_timeout(30.0)
        self.framing = getattr(args, "framing", None) or scn.get("client", {}).get("framing", "pickle")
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
        self.frames_dir = frames_dir          # if set: save every captured frame + ground truth here
        self.gt_rows = []
        self.cap_sent = {}                    # cap_idx -> frame_id sent
        self.wq = Queue()
        self.writer = None
        self.collisions = []
        self.cur_speed = 0.0
        self.min_gap = None
        self.stop_gap = None
        self.geo_hit = False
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
        e_y = 100.0 + bbox_x if "y_from" in e else e["y"]      # SB: y from the bbox; route scenarios give y explicitly
        self.ego = self.world.spawn_actor(
            lib.find("vehicle." + self.veh_name),
            carla.Transform(carla.Location(x=e["x"], y=e_y, z=e["z"]), carla.Rotation(yaw=e["yaw"])))
        if scn.get("route"):
            self.ego.set_autopilot(False, self.args.carla_port + 6000)    # own traffic-manager port: 8000 is shared with other runs
        else:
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
        ob_tf = self.obstacle.get_transform()
        self.ob_tf = ob_tf
        self.ob_m = np.array(ob_tf.get_matrix())
        bb = self.obstacle.bounding_box
        self.ob_bb_loc = (bb.location.x, bb.location.y, bb.location.z)
        self.ob_bb_ext = (bb.extent.x, bb.extent.y, bb.extent.z)
        self.ego_bb_loc = (self.ego.bounding_box.location.x, self.ego.bounding_box.location.y,
                           self.ego.bounding_box.location.z)
        self.ego_ext = (self.ego.bounding_box.extent.x, self.ego.bounding_box.extent.y,
                        self.ego.bounding_box.extent.z)
        self.ob_corners = geo.bbox_corners_world(self.ob_m, self.ob_bb_loc, self.ob_bb_ext)
        cs = self.world.spawn_actor(lib.find("sensor.other.collision"), carla.Transform(), attach_to=self.ego)
        cs.listen(self._on_collision)
        self.col_sensor = cs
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
        self.cam_cfg = cam
        self.mount_m = geo.tf_matrix(p["x"], p["y"], p["z"], pitch=p["pitch"])
        if self.frames_dir:
            os.makedirs(self.frames_dir, exist_ok=True)
            self.writer = threading.Thread(target=self._write_frames, daemon=True)
            self.writer.start()
        self.camera.listen(self._on_image)
        self.world_settings = self.world.get_settings()

    def _on_collision(self, ev):
        other = ev.other_actor
        imp = ev.normal_impulse
        self.collisions.append({
            "wall_time": time.time(), "sim_time": ev.timestamp, "other_id": other.id if other else None,
            "other_type": other.type_id if other else None,
            "with_obstacle": bool(other is not None and getattr(self, "obstacle", None) is not None
                                  and other.id == self.obstacle.id),
            "impulse_norm": math.sqrt(imp.x ** 2 + imp.y ** 2 + imp.z ** 2),
            "speed_mps": self.cur_speed})

    def _write_frames(self):
        import cv2
        while True:
            it = self.wq.get()
            if it is None:
                return
            idx, bgr = it
            # bgr is the BGRA frame minus alpha, so the PNG decodes (cv2.imread, BGR) to the same
            # array the detector sees after the RGB flip: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            cv2.imwrite(os.path.join(self.frames_dir, "cap_%05d.png" % idx), bgr,
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])

    def _gt_row(self, idx, image, cap_wall):
        cam = self.cam_cfg
        cam_m = np.array(image.transform.get_matrix())
        cx_, cy_, cz_, cp_, cyaw_, cr_ = geo.matrix_to_pose(cam_m)
        ego_m = cam_m @ np.linalg.inv(self.mount_m)
        ex, ey, ez, ep, eyaw, er = geo.matrix_to_pose(ego_m)
        pj = geo.project_box(self.ob_corners, cam_m, image.width, image.height, cam["fov"])
        d_surf, d_ctr = geo.point_to_box_distance(cam_m[:3, 3], self.ob_m, self.ob_bb_loc, self.ob_bb_ext)
        gap = geo.bumper_gap((ex, ey), eyaw, self.ego_ext[0], (self.ob_tf.location.x, self.ob_tf.location.y),
                             self.ob_tf.rotation.yaw, self.ob_bb_ext[0], self.ob_bb_ext[1])
        r = {"cap_idx": idx, "capture_wall": "%.6f" % cap_wall, "capture_sim": "%.6f" % image.timestamp,
             "image_frame": image.frame,
             "cam_x": cx_, "cam_y": cy_, "cam_z": cz_, "cam_pitch": cp_, "cam_yaw": cyaw_, "cam_roll": cr_,
             "ego_x": ex, "ego_y": ey, "ego_z": ez, "ego_yaw": eyaw,
             "obs_x": self.ob_tf.location.x, "obs_y": self.ob_tf.location.y, "obs_z": self.ob_tf.location.z,
             "obs_yaw": self.ob_tf.rotation.yaw,
             "obs_bb_cx": self.ob_bb_loc[0], "obs_bb_cy": self.ob_bb_loc[1], "obs_bb_cz": self.ob_bb_loc[2],
             "obs_ext_x": self.ob_bb_ext[0], "obs_ext_y": self.ob_bb_ext[1], "obs_ext_z": self.ob_bb_ext[2],
             "gt_in_front": int(pj["in_front"]), "gt_visible": int(pj["visible"]),
             "gt_x1": pj["x1"], "gt_y1": pj["y1"], "gt_x2": pj["x2"], "gt_y2": pj["y2"], "gt_area_px": pj["area"],
             "gt_x1_raw": pj["x1_raw"], "gt_y1_raw": pj["y1_raw"], "gt_x2_raw": pj["x2_raw"],
             "gt_y2_raw": pj["y2_raw"], "gt_area_raw_px": pj["area_raw"], "gt_truncated_frac": pj["truncated_frac"],
             "dist_cam_surface_m": d_surf, "dist_cam_centre_m": d_ctr, "bumper_gap_m": gap}
        return r

    def _on_image(self, image):
        try:
            if len(image.raw_data) != image.height * image.width * 4:
                return
            cap_wall = time.time()
            idx = self.frames_captured
            if self.frames_dir:
                bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
                self.wq.put((idx, bgra[:, :, :3].copy()))
                self.gt_rows.append(self._gt_row(idx, image, cap_wall))
            item = (image, self.ego.get_location(), cap_wall, image.timestamp, idx)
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
        # the obstacle is static (physics off), so its pose and extent are cached at spawn
        o = self.ob_tf
        return geo.bumper_gap((ego_tf.location.x, ego_tf.location.y), ego_tf.rotation.yaw, self.ego_ext[0],
                              (o.location.x, o.location.y), o.rotation.yaw, self.ob_bb_ext[0], self.ob_bb_ext[1])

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
        period = pace_period(self.args.control_hz)
        next_tick = self.t0
        while time.time() - self.t0 < timeout_s:
            now = time.time()
            rel = now - self.t0
            vel = self.ego.get_velocity()
            speed = float(np.linalg.norm([vel.x, vel.y, vel.z]))
            tf0 = self.ego.get_transform()
            loc = tf0.location
            self.cur_speed = speed
            if not self.geo_hit:
                # a physics-disabled actor never raises a collision event: test footprint overlap directly
                ec = geo.bbox_corners_world(np.array(tf0.get_matrix()), self.ego_bb_loc, self.ego_ext)
                if geo.boxes_overlap_2d(ec, self.ob_corners):
                    self.geo_hit = True
                    self.collisions.append({"wall_time": now, "sim_time": float(self.world.get_snapshot().timestamp.elapsed_seconds),
                                            "other_id": self.obstacle.id, "other_type": self.obstacle.type_id,
                                            "with_obstacle": True, "impulse_norm": None, "speed_mps": speed,
                                            "source": "footprint_overlap"})
            gap_now = self.bumper_gap(tf0)
            if self.min_gap is None or gap_now < self.min_gap:
                self.min_gap = gap_now

            if not self.brake_engaged:
                if not self.speed_forced and speed_force_due(self.scn, loc.x, loc.y):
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
                    # Deviation from Ch3: the obstacle is NOT destroyed on brake receipt, so that
                    # collisions and unsafe stops can be counted.

            if self.brake_engaged:
                self.filtered_decel_step(speed, now)
                brake, throttle = self.brake_controller(), 0.0
                if self.stopped_time is None and speed < self.scn["stop_speed_mps"]:
                    self.stopped_time = rel
                    sl = self.ego.get_location()
                    self.stop_gap = gap_now
                    self.events["stopped"] = {"wall_time": now, "rel_time": rel, "x": sl.x, "y": sl.y, "z": sl.z,
                                              "bumper_gap_m": gap_now,
                                              "sim_time": self.world.get_snapshot().timestamp.elapsed_seconds}
                    stop_reason = "stopped"
                    break
            elif along_dist(self.scn, loc.x, loc.y) < -20.0:
                stop_reason = "passed_obstacle"
                break

            sent = -1
            if self.transmit and not self.q.empty() and (self.policy == "fifo_all" or self.in_flight is None):
                try:
                    with self.slot_lock:
                        image, cap_loc, cap_wall, cap_sim, cap_idx = self.q.get_nowait()
                except Empty:
                    image = None
                if image is not None:
                    arr = np.frombuffer(image.raw_data, dtype=np.uint8).copy()
                    arr = arr.reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1]
                    fid = self.frame_counter
                    ser = pack({"frame_id": fid, "timestamp": cap_wall, "rgb_frame": arr, "frame_type": "I"}, framing=self.framing)
                    send_wall = time.time()
                    sl = self.ego.get_location()
                    self.frames[fid] = {
                        "frame_id": fid, "capture_wall": cap_wall, "capture_sim": float(cap_sim),
                        "capture_x": cap_loc.x, "capture_y": cap_loc.y, "capture_z": cap_loc.z,
                        "send_wall": send_wall, "send_rel": send_wall - self.t0, "send_y": sl.y,
                        "speed_mph": speed / MPH, "bytes": len(ser), "age_at_send_ms": (send_wall - cap_wall) * 1000.0,
                        "policy": self.policy, "cap_idx": cap_idx}
                    self.cap_sent[cap_idx] = fid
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
                tt = self.ob_tf.location
                gap = gap_now
                acc = self.ego.get_acceleration()
                fwd = tf.get_forward_vector()
                a_long = acc.x * fwd.x + acc.y * fwd.y + acc.z * fwd.z
                tw.writerow(["%.4f" % self.world.get_snapshot().timestamp.elapsed_seconds, "%.6f" % now,
                             sent, "%.3f" % tf.location.x, "%.3f" % tf.location.y, "%.3f" % tf.location.z,
                             "%.2f" % tf.rotation.yaw, "%.4f" % speed, "%.4f" % a_long,
                             "%.3f" % tt.x if tt else "", "%.3f" % tt.y if tt else "",
                             "%.3f" % tt.z if tt else "", "0.0" if tt else "", "%.3f" % gap,
                             "%.3f" % throttle, "%.3f" % steer, "%.3f" % brake, int(sent >= 0)])
            if period:
                next_tick += period
                time.sleep(max(0.0, next_tick - time.time()))
        tk.close()
        self.events["end"] = {"reason": stop_reason, "rel_time": time.time() - self.t0}
        time.sleep(0.15)                      # let a late collision callback arrive
        self.events["collisions"] = self.collisions
        self.events["safety"] = geo.safety_metrics(self.min_gap, self.stop_gap,
                                                   self.collisions)
        self.events["frames"] = {"policy": self.policy, "camera_fps": self.camera_fps,
                                 "control_hz": self.args.control_hz,
                                 "captured": self.frames_captured, "sent": self.frame_counter,
                                 "dropped": self.frames_dropped}
        self.events["run_wall_start"] = self.t0
        self.events["obstacle"] = {"type": self.obstacle.type_id, "x": self.ob_tf.location.x, "y": self.ob_tf.location.y,
                                   "z": self.ob_tf.location.z, "yaw": self.ob_tf.rotation.yaw,
                                   "bb_loc": self.ob_bb_loc, "bb_ext": self.ob_bb_ext}
        return stop_reason

    def _write_gt(self):
        rows = self.gt_rows
        if not rows:
            return
        for r in rows:
            r["sent_frame_id"] = self.cap_sent.get(r["cap_idx"], -1)
        cam = self.cam_cfg
        f, cx, cy = geo.intrinsics(cam["width"], cam["height"], cam["fov"])
        with open(os.path.join(self.frames_dir, "gt_frames.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        json.dump({"width": cam["width"], "height": cam["height"], "fov_deg": cam["fov"], "fx": f, "fy": f,
                   "cx": cx, "cy": cy, "camera_mount": cam["pose"], "obstacle_type": self.obstacle.type_id,
                   "image_format": "lossless PNG, ordinary colours (PIL.Image.open gives the RGB array the "
                                   "detector received; cv2.imread gives it in BGR order)",
                   "frames_captured": self.frames_captured, "frames_saved": len(rows)},
                  open(os.path.join(self.frames_dir, "frames_meta.json"), "w"), indent=1)

    def finish(self):
        if self.writer is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
            self.wq.put(None)
            self.writer.join(timeout=120)
            self._write_gt()
        with open(os.path.join(self.out, "frames.csv"), "w", newline="") as fh:
            rows = list(self.frames.values())
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        with open(os.path.join(self.out, "client_events.json"), "w") as fh:
            json.dump(self.events, fh, indent=1, default=str)
        self.dlog.close()
        for a in (getattr(self, "camera", None), getattr(self, "col_sensor", None), getattr(self, "ego", None),
                  getattr(self, "obstacle", None)):
            try:
                if a is not None:
                    a.destroy()
            except Exception:
                pass
        try:
            self.pipe_up.close(); self.pipe_down.close(); self.sock.close()
        except Exception:
            pass
