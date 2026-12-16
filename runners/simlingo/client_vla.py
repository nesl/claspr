"""CLASPR-side SimLingo end-to-end agent (client of runners/simlingo/server.py).

  VLALink       persistent sender thread (latest_only: one frame in flight, newest frame wins), listener thread,
                DelayedPipe network emulation (wifi/5g traces), latest plan store; NO thread per plan.
  VLASBClient   SB scenario (static car, 40/60 mph): subclass of runners.client.SBClient (scene, collision, footprint, gap
                code reused unchanged); the control loop is SimLingo's: the model brakes by itself.
  VLASCClient   SC_stress scenario (Town01, kinematic profile leader, synchronous world paced at 20 Hz wall clock).

Control: every 50 ms the newest plan is turned into (steer, throttle, brake) by vla_core.Controller (SimLingo's control_pid), using
the CURRENT speed and the (stale) plan; the control of a plan is therefore held/recomputed until the next plan arrives.
Plan age at actuation = actuation wall time - capture wall time of the frame the plan was computed from (ticks.csv plan_age_ms).
Logs: ticks.csv, frames.csv, client_events.json, delays.csv (+ server_frames.csv from the server), run_meta.json by the runner.
"""
import csv
import json
import math
import os
import socket
import threading
import time
from queue import Empty, Queue

import numpy as np

from runners.framing import pack, recv_msg, send_msg, unpack
from runners.netdelay import DelayedPipe, DelayLog, DelayTrace
from runners.simlingo import vla_core

MPH = 0.44704
FRAME_KEYS = ["frame_id", "capture_wall", "capture_sim", "capture_x", "capture_y", "capture_z", "send_wall", "send_rel", "send_y",
              "speed_mph", "bytes", "age_at_send_ms", "policy", "cap_idx", "net_delay_up_ms", "net_delay_down_ms", "recv_wall",
              "deliver_wall", "server_ms", "prep_ms", "model_ms", "embed_ms", "head_ms", "rtt_ms", "plan_age_first_use_ms",
              "n_ctrl_ticks_used"]


class VLALink:
    """Network + plan handling shared by both scenarios."""

    def link_init(self, host, port, framing, trace, out_dir, target_fn, d_frames=None):
        self.l_host, self.l_port, self.framing = host, port, framing
        self.trace = trace or DelayTrace(None)
        self.dlog = DelayLog(os.path.join(out_dir, "delays.csv"))
        self.l_out = out_dir
        self.target_fn = target_fn              # (xy, yaw_rad) -> (2,2) ego-frame target points
        self.latest = None                      # newest captured frame, not yet sent
        self.latest_lock = threading.Lock()
        self.wake = threading.Event()
        self.in_flight = None
        self.frames = {}
        self.frame_counter = 0
        self.frames_captured = 0
        self.frames_dropped = 0
        self.plan = None
        self.plan_lock = threading.Lock()
        self.plans_received = 0
        self.stop_link = threading.Event()
        self.t0 = time.time()
        self.d_frames = d_frames
        if d_frames:
            os.makedirs(d_frames, exist_ok=True)

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.l_host, self.l_port))
        self.direct = self.trace.vals is None
        self.pipe_up = DelayedPipe(self.trace, "up", self.dlog, lambda b: send_msg(self.sock, b))
        self.pipe_down = DelayedPipe(self.trace, "down", self.dlog, self._deliver)
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.sender = threading.Thread(target=self._send_loop, daemon=True)
        self.listener.start()
        self.sender.start()

    # ---- capture (called from the camera callback / sim loop) ----
    def submit_frame(self, rgb, cap_wall, cap_sim, xy, yaw_rad, speed, z=0.0, cap_idx=0):
        self.frames_captured += 1
        with self.latest_lock:
            if self.latest is not None:
                self.frames_dropped += 1
            self.latest = dict(rgb=rgb, cap_wall=cap_wall, cap_sim=cap_sim, xy=xy, yaw=yaw_rad, speed=speed, z=z, cap_idx=cap_idx)
        self.wake.set()

    def _send_loop(self):
        while not self.stop_link.is_set():
            self.wake.wait(0.2)
            if self.in_flight is not None:
                time.sleep(0.001)
                continue
            with self.latest_lock:
                it, self.latest = self.latest, None
                self.wake.clear() if self.latest is None else None
            if it is None:
                continue
            fid = self.frame_counter
            self.frame_counter += 1
            tp = self.target_fn(it["xy"], it["yaw"])
            msg = {"frame_id": fid, "timestamp": it["cap_wall"], "rgb_frame": it["rgb"], "speed": float(it["speed"]),
                   "target_points": tp, "frame_type": "I"}
            ser = pack(msg, framing=self.framing)
            send_wall = time.time()
            row = dict.fromkeys(FRAME_KEYS)
            row.update(frame_id=fid, capture_wall=it["cap_wall"], capture_sim=it["cap_sim"], capture_x=it["xy"][0], capture_y=it["xy"][1],
                       capture_z=it["z"], send_wall=send_wall, send_rel=send_wall - self.t0, send_y=it["xy"][1],
                       speed_mph=it["speed"] / MPH, bytes=len(ser), age_at_send_ms=(send_wall - it["cap_wall"]) * 1000.0,
                       policy="latest_only", cap_idx=it["cap_idx"], n_ctrl_ticks_used=0)
            self.frames[fid] = row
            self._cap_pose = getattr(self, "_cap_pose", {})
            self._cap_pose[fid] = (it["xy"], it["yaw"])
            if self.d_frames:
                try:
                    import cv2
                    cv2.imwrite(os.path.join(self.d_frames, "f_%05d.jpg" % fid), np.ascontiguousarray(it["rgb"][:, :, ::-1]),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                except Exception:
                    pass
            self.in_flight = fid
            try:
                if self.direct:
                    send_msg(self.sock, ser)
                    row["net_delay_up_ms"] = 0.0
                else:
                    row["net_delay_up_ms"] = self.pipe_up.put(ser, msg_id=fid)
            except OSError:
                return

    def _listen(self):
        while not self.stop_link.is_set():
            try:
                m = recv_msg(self.sock)
                if m is None:
                    break
                t = time.time()
                rep = unpack(m)
                rep["_t_recv"] = t
                if self.direct:
                    self._deliver((rep, t))
                else:
                    self.pipe_down.put((rep, t), msg_id=rep.get("frame_id"))
            except Exception:
                break

    def _deliver(self, item):
        rep, t_recv = item
        now = time.time()
        fid = rep["frame_id"]
        row = self.frames.get(fid)
        plan = {"fid": fid, "route": np.asarray(rep["route"], dtype=np.float64), "speed_wps": np.asarray(rep["speed_wps"], dtype=np.float64),
                "cap_wall": row["capture_wall"] if row else now, "recv_wall": t_recv, "deliver_wall": now, "language": rep.get("language"),
                "server_s": rep.get("server_processing_time"), "first_use": None, "n_used": 0}
        if row:
            tm = rep.get("timings") or {}
            row.update(recv_wall=t_recv, deliver_wall=now, server_ms=(rep.get("server_processing_time") or 0) * 1000.0,
                       prep_ms=tm.get("prep_ms"), model_ms=tm.get("model_ms"), embed_ms=tm.get("embed_ms"), head_ms=tm.get("head_ms"),
                       rtt_ms=(now - row["send_wall"]) * 1000.0)
        with self.plan_lock:
            self.plan = plan
            self.plans_received += 1
        self.in_flight = None
        self.wake.set()

    def current_plan(self):
        with self.plan_lock:
            return self.plan

    def use_plan(self, plan, now):
        """Book-keep a control tick that used `plan`; returns plan age in ms."""
        age = (now - plan["cap_wall"]) * 1000.0
        plan["n_used"] += 1
        row = self.frames.get(plan["fid"])
        if plan["first_use"] is None:
            plan["first_use"] = now
            if row:
                row["plan_age_first_use_ms"] = age
        if row:
            row["n_ctrl_ticks_used"] = plan["n_used"]
        return age

    def write_logs(self):
        with open(os.path.join(self.l_out, "frames.csv"), "w", newline="") as fh:
            rows = list(self.frames.values())
            w = csv.DictWriter(fh, fieldnames=FRAME_KEYS)
            w.writeheader()
            w.writerows(rows)
        self.dlog.close()

    def close_link(self):
        self.stop_link.set()
        for c in (getattr(self, "pipe_up", None), getattr(self, "pipe_down", None)):
            try:
                c.close()
            except Exception:
                pass
        try:
            self.sock.close()
        except Exception:
            pass


def vla_summary(ticks):
    """Plan-age statistics over control ticks that used a plan (rows: dicts with plan_age_ms)."""
    ages = [float(r["plan_age_ms"]) for r in ticks if r.get("plan_age_ms") not in (None, "")]
    if not ages:
        return {}
    a = np.array(ages)
    return {"plan_age_ms_p50": float(np.percentile(a, 50)), "plan_age_ms_p90": float(np.percentile(a, 90)),
            "plan_age_ms_p99": float(np.percentile(a, 99)), "plan_age_ms_max": float(a.max()), "n_ctrl_ticks_with_plan": len(a)}


# =====================================================================================================================
def _lane_route(world_map, loc, carla, length_m=500.0):
    """Dense (1 m) lane-following route from the ego location, straightest option at junctions (as ProfileLeader)."""
    wp = world_map.get_waypoint(loc)
    pts = [(wp.transform.location.x, wp.transform.location.y)]
    cur, tot = wp, 0.0
    while tot < length_m:
        nxt = cur.next(1.0)
        if len(nxt) > 1:
            nxt = sorted(nxt, key=lambda w: abs(((w.transform.rotation.yaw - cur.transform.rotation.yaw) + 180) % 360 - 180))
        cur = nxt[0]
        l = cur.transform.location
        tot += math.hypot(l.x - pts[-1][0], l.y - pts[-1][1])
        pts.append((l.x, l.y))
    return np.array(pts)


def sl_camera_scn(scn):
    """Copy of an SB scenario dict with SimLingo's own camera (1024x512, fov 110, at x=-1.5 z=2.0, no pitch, 20 Hz)."""
    s = dict(scn)
    c = vla_core.CAMERA
    s["camera"] = {"type": "rgb", "width": c["width"], "height": c["height"], "fov": c["fov"], "fps": 20,
                   "pose": {"x": c["x"], "y": c["y"], "z": c["z"], "pitch": c["pitch"]}}
    return s


try:
    from runners.client import SBClient  # noqa: E402
except ImportError:           # no carla in this interpreter (CPU unit tests of VLALink)
    SBClient = object


class VLASBClient(VLALink, SBClient):
    def __init__(self, scn, args, out_dir, delay_trace=None, frames_dir=None, d1=30.0, d2=40.0):
        import carla
        self._carla = carla
        SBClient.__init__(self, sl_camera_scn(scn), args, out_dir, delay_trace=delay_trace, frames_dir=None)
        self.link_init(args.server_host, args.server_port, self.framing, delay_trace, out_dir, self._targets, d_frames=frames_dir)
        self.d12 = (d1, d2)
        self.ctrl = vla_core.Controller()
        self.tick_rows = []
        self.compensate = bool(getattr(args, "plan_compensate", False))
        self.own_drive = bool(getattr(args, "own_drive", False))      # clean hand-over: SimLingo drives from rest, no PID launch, no speed force

    def _targets(self, xy, yaw):
        return self.route_targets.ego_points(xy, yaw)

    def setup_scene(self):
        SBClient.setup_scene(self)
        carla = self._carla
        # SimLingo obeys traffic lights (SB's other agents never see them): hold every light green so that a red light is not
        # mistaken for obstacle behaviour. Logged in client_events.json (vla.traffic_lights).
        n_tl = 0
        for tl in self.world.get_actors().filter("traffic.traffic_light"):
            tl.set_state(carla.TrafficLightState.Green)
            tl.freeze(True)
            n_tl += 1
        self.events["traffic_lights_frozen_green"] = n_tl
        # SB route = the scenario's own straight line: the Ch3 ego drives along its spawn heading (yaw -90, steering 0) THROUGH the junctions
        # to the static car, which is not on a lane-following route (the lane turns at the T-junction at y ~ 0).
        tf = self.ego.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        d = np.arange(0.0, 500.0, 1.0)
        route = np.stack([tf.location.x + d * math.cos(yaw), tf.location.y + d * math.sin(yaw)], 1)
        self.route_targets = vla_core.RouteTargets(route, *self.d12)
        self.route_xy = route

    def _on_image(self, image):                       # camera callback: hand the newest frame to the sender thread
        try:
            cap_wall = time.time()
            tf = self.ego.get_transform()
            v = self.ego.get_velocity()
            arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1].copy()
            self.submit_frame(arr, cap_wall, float(image.timestamp), (tf.location.x, tf.location.y), math.radians(tf.rotation.yaw),
                              math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2), z=tf.location.z, cap_idx=self.frames_captured)
        except Exception:
            pass

    def run(self):
        carla = self._carla
        period = 1.0 / 20.0
        tk = open(os.path.join(self.out, "ticks.csv"), "w", newline="")
        fields = ["sim_time", "wall_time", "frame_id", "ego_x", "ego_y", "ego_z", "ego_yaw", "ego_speed", "ego_accel", "tgt_x", "tgt_y",
                  "tgt_z", "tgt_speed", "bumper_gap", "throttle", "steer", "brake", "frame_sent", "plan_fid", "plan_age_ms", "desired_speed",
                  "ctrl_source"]
        tw = csv.DictWriter(tk, fieldnames=fields)
        tw.writeheader()
        throttle = steer = brake = 0.0
        self.t0 = time.time()
        timeout_s = self.args.timeout_s
        stop_reason = "timeout"
        force_wall = None
        brake_hist = []
        sustained = None
        end_collision_wall = None
        next_t = time.time()
        vmax = 0.0
        if self.own_drive:
            self.speed_forced, force_wall = True, self.t0       # plans are used from the first one; no speed_forced event is logged
            self.events["own_drive"] = True
        while time.time() - self.t0 < timeout_s:
            next_t += period
            now = time.time()
            rel = now - self.t0
            vel = self.ego.get_velocity()
            speed = float(np.linalg.norm([vel.x, vel.y, vel.z]))
            tf0 = self.ego.get_transform()
            loc = tf0.location
            self.cur_speed = speed
            from runners import geometry as geo
            from runners.route import along_dist, speed_force_due
            if not self.geo_hit:
                ec = geo.bbox_corners_world(np.array(tf0.get_matrix()), self.ego_bb_loc, self.ego_ext)
                if geo.boxes_overlap_2d(ec, self.ob_corners):
                    self.geo_hit = True
                    self.collisions.append({"wall_time": now, "sim_time": float(self.world.get_snapshot().timestamp.elapsed_seconds),
                                            "other_id": self.obstacle.id, "other_type": self.obstacle.type_id, "with_obstacle": True,
                                            "impulse_norm": None, "speed_mps": speed, "source": "footprint_overlap"})
            gap_now = self.bumper_gap(tf0)
            if self.min_gap is None or gap_now < self.min_gap:
                self.min_gap = gap_now
            vmax = max(vmax, speed)
            src, plan_fid, age, desired = "pid_launch", "", "", ""
            if not self.speed_forced:
                if speed_force_due(self.scn, loc.x, loc.y):
                    f = carla.Rotation(yaw=tf0.rotation.yaw).get_forward_vector()
                    self.ego.set_target_velocity(carla.Vector3D(f.x * self.speed_mps, f.y * self.speed_mps, f.z * self.speed_mps))
                    self.speed_forced = True
                    force_wall = now
                    self.events["speed_forced"] = {"wall_time": now, "y": loc.y, "speed_mps": speed}
                else:
                    throttle, brake = self.pid_throttle(speed, self.speed_mps), 0.0
            if self.speed_forced:
                plan = self.current_plan()
                if plan is not None and plan["cap_wall"] >= force_wall:
                    route_w = plan["route"]
                    if self.compensate:
                        xc, yc = self._cap_pose[plan["fid"]]
                        route_w = vla_core.reproject(route_w, xc, yc, (loc.x, loc.y), math.radians(tf0.rotation.yaw))
                    steer, throttle, brake, desired = self.ctrl.step(route_w, speed, plan["speed_wps"])
                    age = self.use_plan(plan, now)
                    plan_fid, src = plan["fid"], "simlingo"
                    if not self.own_drive or vmax > 5.0:          # own drive: ignore the standing start, count brakes only once driving
                        brake_hist.append((rel, brake))
                    if sustained is None:
                        t_s = vla_core.first_sustained_brake([t for t, _ in brake_hist], [b for _, b in brake_hist], 0.3)
                        if t_s is not None:
                            sustained = t_s
                            self.first_brake_time = rel
                            bl = self.ego.get_location()
                            self.events["brake_received"] = {
                                "frame_id": plan["fid"], "wall_time": now, "rel_time": rel,
                                "sim_time": self.world.get_snapshot().timestamp.elapsed_seconds,
                                "x": bl.x, "y": bl.y, "z": bl.z, "server_processing_time": plan["server_s"],
                                "t_server_reply_recv": plan["recv_wall"], "onset_rel_time": t_s, "kind": "simlingo_sustained_brake_0.3s"}
                elif self.own_drive:
                    src, throttle, brake, steer = "brake_wait", 0.0, 1.0, 0.0
                else:
                    src = "hold_pid"
                    throttle, brake = self.pid_throttle(speed, self.speed_mps), 0.0
            if self.speed_forced and self.stopped_time is None and speed < self.scn["stop_speed_mps"] and rel - (force_wall - self.t0) > 1.0 \
                    and (sustained is not None or self.geo_hit) and (not self.own_drive or vmax > 5.0):
                self.stopped_time = rel
                sl = self.ego.get_location()
                self.stop_gap = gap_now
                self.events["stopped"] = {"wall_time": now, "rel_time": rel, "x": sl.x, "y": sl.y, "z": sl.z, "bumper_gap_m": gap_now,
                                          "sim_time": self.world.get_snapshot().timestamp.elapsed_seconds}
                stop_reason = "stopped"
                break
            if along_dist(self.scn, loc.x, loc.y) < -20.0:
                stop_reason = "passed_obstacle"
                break
            if self.geo_hit or any(c.get("with_obstacle") for c in self.collisions):
                if end_collision_wall is None:
                    end_collision_wall = now
                if now - end_collision_wall > 3.0:
                    stop_reason = "collision"
                    break
            self.ego.apply_control(carla.VehicleControl(throttle=float(throttle), steer=float(steer), brake=float(brake)))
            acc = self.ego.get_acceleration()
            fwd = tf0.get_forward_vector()
            tt = self.ob_tf.location
            row = {"sim_time": "%.4f" % self.world.get_snapshot().timestamp.elapsed_seconds, "wall_time": "%.6f" % now,
                   "frame_id": self.frame_counter - 1, "ego_x": "%.3f" % loc.x, "ego_y": "%.3f" % loc.y, "ego_z": "%.3f" % loc.z,
                   "ego_yaw": "%.2f" % tf0.rotation.yaw, "ego_speed": "%.4f" % speed,
                   "ego_accel": "%.4f" % (acc.x * fwd.x + acc.y * fwd.y + acc.z * fwd.z), "tgt_x": "%.3f" % tt.x, "tgt_y": "%.3f" % tt.y,
                   "tgt_z": "%.3f" % tt.z, "tgt_speed": "0.0", "bumper_gap": "%.3f" % gap_now, "throttle": "%.3f" % throttle,
                   "steer": "%.3f" % steer, "brake": "%.3f" % brake, "frame_sent": 0, "plan_fid": plan_fid,
                   "plan_age_ms": "" if age == "" else "%.1f" % age, "desired_speed": "" if desired == "" else "%.3f" % desired,
                   "ctrl_source": src}
            tw.writerow(row)
            self.tick_rows.append(row)
            d = next_t - time.time()
            if d > 0:
                time.sleep(d)
            else:
                next_t = time.time()
        tk.close()
        from runners import geometry as geo
        self.events["end"] = {"reason": stop_reason, "rel_time": time.time() - self.t0}
        time.sleep(0.15)
        self.events["collisions"] = self.collisions
        self.events["safety"] = geo.safety_metrics(self.min_gap, self.stop_gap, self.collisions)
        self.events["frames"] = {"policy": "latest_only", "camera_fps": 20.0, "captured": self.frames_captured,
                                 "sent": self.frame_counter, "dropped": self.frames_dropped}
        self.events["run_wall_start"] = self.t0
        self.events["vla"] = vla_summary(self.tick_rows)
        self.events["vla"]["first_sustained_brake_rel_s"] = sustained
        self.events["vla"]["plans_received"] = self.plans_received
        self.events["obstacle"] = {"type": self.obstacle.type_id, "x": self.ob_tf.location.x, "y": self.ob_tf.location.y,
                                   "z": self.ob_tf.location.z, "yaw": self.ob_tf.rotation.yaw, "bb_loc": self.ob_bb_loc,
                                   "bb_ext": self.ob_bb_ext}
        return stop_reason

    def finish(self):
        self.write_logs()
        self.close_link()
        # SBClient.finish writes frames.csv from self.frames too: keep ours (same name, same file), then events + cleanup
        with open(os.path.join(self.out, "client_events.json"), "w") as fh:
            json.dump(self.events, fh, indent=1, default=str)
        for a in (getattr(self, "camera", None), getattr(self, "col_sensor", None), getattr(self, "ego", None), getattr(self, "obstacle", None)):
            try:
                if a is not None:
                    a.destroy()
            except Exception:
                pass


# =====================================================================================================================
class VLASCClient(VLALink):
    """SC_stress: Town01, ego on the leader's lane (kinematic ProfileLeader 30 m ahead), SimLingo drives. Synchronous world, 20 Hz."""

    def __init__(self, scn, args, out_dir, delay_trace=None, frames_dir=None, d1=30.0, d2=40.0):
        import carla
        self.carla, self.scn, self.args, self.out = carla, scn, args, out_dir
        self.framing = getattr(args, "framing", None) or "jpeg"
        self.link_init(args.server_host, args.server_port, self.framing, delay_trace, out_dir, self._targets, d_frames=frames_dir)
        self.d12 = (d1, d2)
        self.ctrl = vla_core.Controller()
        self.events = {"phases": []}
        self.tick_rows = []
        self.cq = Queue()

    def _targets(self, xy, yaw):
        return self.route_targets.ego_points(xy, yaw)

    def setup_scene(self):
        carla = self.carla
        from runners.sc import paths  # noqa: F401
        from runners.sc.leader import ProfileLeader
        st = self.scn["stress"]
        self.client = carla.Client(self.args.carla_host, self.args.carla_port)
        self.client.set_timeout(120.0)
        w = self.client.load_world("Town01")
        w.set_weather(carla.WeatherParameters(cloudiness=0, precipitation=0, precipitation_deposits=0, wind_intensity=0,
                                              sun_azimuth_angle=0, sun_altitude_angle=75))
        s = w.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 0.05
        w.apply_settings(s)
        for _ in range(5):
            w.tick()
        self.world = w
        for tl in w.get_actors().filter("traffic.traffic_light"):      # SimLingo obeys lights: hold green (as in SB)
            tl.set_state(carla.TrafficLightState.Green)
            tl.freeze(True)
        self.prof = ProfileLeader(self.client, w, st["leader_profile"], dt=0.05)
        self.ego, self.leader = self.prof.ego, self.prof.leader
        route = _lane_route(w.get_map(), self.ego.get_location(), carla)
        self.route_targets = vla_core.RouteTargets(route, *self.d12)
        lib = w.get_blueprint_library()
        c = vla_core.CAMERA
        bp = lib.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(c["width"]))
        bp.set_attribute("image_size_y", str(c["height"]))
        bp.set_attribute("fov", str(c["fov"]))
        self.camera = w.spawn_actor(bp, carla.Transform(carla.Location(x=c["x"], y=c["y"], z=c["z"])), attach_to=self.ego)
        self.camera.listen(lambda im: self.cq.put((im.frame, time.time(), im)))
        cs = w.spawn_actor(lib.find("sensor.other.collision"), carla.Transform(), attach_to=self.ego)
        self.collisions = []
        cs.listen(lambda ev: self.collisions.append({"wall_time": time.time(), "other_type": ev.other_actor.type_id if ev.other_actor else None,
                                                     "with_leader": bool(ev.other_actor is not None and ev.other_actor.id == self.leader.id)}))
        self.col_sensor = cs
        self.world_settings = w.get_settings()

    def run(self):
        carla = self.carla
        from runners.sc.run_sc import bumper_gap
        st = self.scn["stress"]
        max_sim = float(st.get("max_sim_s", 42))
        for _ in range(20):                       # settle the spawn (ego stays braked)
            self.world.tick()
            self.ego.apply_control(carla.VehicleControl(brake=1.0))
        period = 0.05
        fields = ["tick", "sim_time", "t_rel", "wall_time", "frame_id", "tick_late_ms", "ego_x", "ego_y", "ego_speed", "ego_accel",
                  "tgt_speed", "tgt_speed_cmd", "bumper_gap", "throttle", "steer", "brake", "plan_fid", "plan_age_ms", "desired_speed",
                  "ctrl_source", "phase"]
        tk = open(os.path.join(self.out, "ticks.csv"), "w", newline="")
        tw = csv.DictWriter(tk, fieldnames=fields)
        tw.writeheader()
        self.t0 = time.time()
        t_ref = None
        next_t = time.time()
        n = 0
        prev_leader = None
        reason = "max_sim_s"
        throttle = steer = 0.0
        brake = 1.0
        while True:
            next_t += period
            t_start = time.time()
            late = (t_start - (next_t - period)) * 1000.0
            self.ego.apply_control(carla.VehicleControl(throttle=float(throttle), steer=float(steer), brake=float(brake)))
            fid_world = self.world.tick()
            snap = self.world.get_snapshot()
            ts = snap.timestamp
            if t_ref is None:
                t_ref = ts.elapsed_seconds
                self.prof.tick(ts, time.time(), 0.0)
            else:
                self.prof.tick(ts, time.time(), ts.elapsed_seconds - t_ref)   # sets the leader pose of the NEXT tick (as run_sc.do_tick)
            # camera image of this world frame
            img = None
            t_dead = time.time() + 2.0
            while time.time() < t_dead:
                try:
                    f, w_arr, im = self.cq.get(timeout=0.5)
                except Empty:
                    continue
                if f >= fid_world:
                    img = (w_arr, im)
                    break
            now = time.time()
            tf = self.ego.get_transform()
            v = self.ego.get_velocity()
            speed = float(np.linalg.norm([v.x, v.y, v.z]))
            if img is not None:
                im = img[1]
                arr = np.frombuffer(im.raw_data, dtype=np.uint8).reshape((im.height, im.width, 4))[:, :, :3][:, :, ::-1].copy()
                self.submit_frame(arr, img[0], ts.elapsed_seconds, (tf.location.x, tf.location.y), math.radians(tf.rotation.yaw), speed,
                                  z=tf.location.z, cap_idx=n)
            plan = self.current_plan()
            src, plan_fid, age, desired = "brake_wait", "", "", ""
            if plan is not None:
                steer, throttle, brake, desired = self.ctrl.step(plan["route"], speed, plan["speed_wps"])
                age = self.use_plan(plan, now)
                plan_fid, src = plan["fid"], "simlingo"
            gap = bumper_gap(self.ego, self.leader)
            lspeed = self.prof.cmd_speed            # the kinematic leader (physics off) reports zero velocity: use the profile speed
            lspeed = 0.0 if lspeed != lspeed else float(lspeed)
            acc = self.ego.get_acceleration()
            fwd = tf.get_forward_vector()
            ph = ([p_["phase"] for p_ in self.prof.phases] or [""])[-1]
            row = {"tick": n, "sim_time": "%.4f" % ts.elapsed_seconds, "t_rel": "%.4f" % (ts.elapsed_seconds - t_ref), "wall_time": "%.6f" % now,
                   "frame_id": self.frame_counter - 1, "tick_late_ms": "%.2f" % late, "ego_x": "%.3f" % tf.location.x,
                   "ego_y": "%.3f" % tf.location.y, "ego_speed": "%.4f" % speed,
                   "ego_accel": "%.4f" % (acc.x * fwd.x + acc.y * fwd.y + acc.z * fwd.z), "tgt_speed": "%.4f" % lspeed,
                   "tgt_speed_cmd": "%.4f" % self.prof.cmd_speed, "bumper_gap": "%.3f" % gap, "throttle": "%.3f" % throttle,
                   "steer": "%.3f" % steer, "brake": "%.3f" % brake, "plan_fid": plan_fid,
                   "plan_age_ms": "" if age == "" else "%.1f" % age, "desired_speed": "" if desired == "" else "%.3f" % desired,
                   "ctrl_source": src, "phase": ph}
            tw.writerow(row)
            self.tick_rows.append(row)
            n += 1
            if ts.elapsed_seconds - t_ref >= max_sim:
                break
            if gap < -1.0 and speed < 0.1:
                reason = "collision_stopped"
                break
            d = next_t - time.time()
            if d > 0:
                time.sleep(d)
            else:
                next_t = time.time()
        tk.close()
        rows = [r for r in self.tick_rows]
        d0, h = st.get("gap_d0", 15.0), st.get("gap_h", 1.5)
        met = vla_core.sc_metrics(rows, d0, h)
        met["collision_sensor"] = int(any(c["with_leader"] for c in self.collisions))
        met["collision"] = int(met.get("collision", 0) or met["collision_sensor"])
        met["n_collision_events"] = len(self.collisions)
        self.events.update({"phases": self.prof.phases, "end": {"reason": reason, "rel_time": time.time() - self.t0}, "metrics": met,
                            "vla": dict(vla_summary(rows), plans_received=self.plans_received),
                            "frames": {"policy": "latest_only", "camera_fps": 20.0, "captured": self.frames_captured,
                                       "sent": self.frame_counter, "dropped": self.frames_dropped}, "run_wall_start": self.t0})
        json.dump(met, open(os.path.join(self.out, "summary.json"), "w"), indent=1)
        return reason

    def finish(self):
        self.write_logs()
        self.close_link()
        with open(os.path.join(self.out, "client_events.json"), "w") as fh:
            json.dump(self.events, fh, indent=1, default=str)
        for a in (getattr(self, "camera", None), getattr(self, "col_sensor", None)):
            try:
                a.stop()
                a.destroy()
            except Exception:
                pass
        try:
            s = self.world.get_settings()
            s.synchronous_mode = False
            s.fixed_delta_seconds = None
            self.world.apply_settings(s)
            self.prof.cleanup()
        except Exception:
            pass
