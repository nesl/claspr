"""Class A client: static roadside RGB+depth cameras, enforced-speed target, ground truth, logging.

The world is not ticked from here (asynchronous). The target is a physics vehicle whose velocity
is re-applied along the lane heading on every client iteration; the ground-truth velocity that
CARLA reports in each world snapshot is logged so the actual speed deviation is measurable.
Frames are serialised and sent from a sender thread so the iteration rate (and with it the speed
enforcement) does not depend on compression and socket time.
"""
import csv
import json
import math
import os
import socket
import threading
import time
import zlib
import pickle
from queue import Empty, Full, Queue

import carla
import numpy as np

from runners.framing import recv_msg, send_msg, unpack
from runners.netdelay import DelayLog
from runners.depth_codec import roundtrip
from runners.depth_dump import DepthDump
from runners.sa.geom import Camera, box_corners_world, decode_depth, project_box, ray_obb_distance


def pack_fast(obj):
    return zlib.compress(pickle.dumps(obj, protocol=4), 1)   # same wire format as framing.pack, level 1


class SAClient:
    def __init__(self, scn, args, out_dir):
        self.scn, self.args, self.out = scn, args, out_dir
        self.client = carla.Client(args.carla_host, args.carla_port)
        self.client.set_timeout(30.0)
        self.policy = args.send_policy or scn["client"]["send_policy"]
        assert self.policy in ("latest_only", "fifo_all")
        self.cam = Camera.from_cfg(scn["camera"])
        self.q = Queue(maxsize=scn["client"]["frame_queue"] if self.policy == "fifo_all" else 1)
        self.slot_lock = threading.Lock()
        self.in_flight = None
        self.captured = {}          # sensor frame -> dict
        self.pending = {}           # image.frame -> {rgb, depth} awaiting their partner
        self.pair_lock = threading.Lock()
        self.pair_stats = {"pairs": 0, "selected": 0, "selected_identical": 0, "unpaired": 0, "errors": 0,
                           "rejected": 0, "reject_frame_mismatch": 0, "reject_timestamp_mismatch": 0,
                           "reject_pose_mismatch": 0}
        self.pair_rejects = []      # (frame, reason, rgb_ts, depth_ts)
        self.sent = {}              # sent counter -> dict
        self.frames_dropped = 0
        self.gt = {}                # snapshot frame -> (sim_time, {actor_id: tuple})
        self.latest_gt = None
        self.run_start_frame = None
        self.stop_threads = False
        self.events = {}
        self.dlog = DelayLog(os.path.join(out_dir, "delays.csv"))   # network none: header only
        self.ack_wall_by_id = {}
        self.depth_dump = (DepthDump(args.depth_dir, args.save_depth, args.depth_stride)
                           if args.save_depth and args.rep == 1 else None)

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
        t = scn["target"]
        bp = lib.find(t["blueprint"])
        if bp.has_attribute("color"):
            bp.set_attribute("color", "255,0,0")
        s = t["spawn"]
        self.target = self.world.spawn_actor(
            bp, carla.Transform(carla.Location(x=s["x"], y=s["y"], z=s["z"]), carla.Rotation(yaw=s["yaw"])))
        self.target.set_autopilot(False)
        be = self.target.bounding_box
        self.bbox = (be.extent.x, be.extent.y, be.extent.z, (be.location.x, be.location.y, be.location.z))
        yaw = math.radians(t["heading_yaw"])
        self.heading = carla.Vector3D(math.cos(yaw) * t["speed_mps"], math.sin(yaw) * t["speed_mps"], 0.0)

        c = scn["camera"]
        p = c["pose"]
        tf = carla.Transform(carla.Location(x=p["x"], y=p["y"], z=p["z"]),
                             carla.Rotation(pitch=p["pitch"], yaw=p["yaw"]))
        self.camera_fps = float(c["fps"])
        # Both sensors are spawned in ONE batch (same server frame) with the same sensor_tick, so their
        # tick timers start together and they fire on the same server tick: same image.frame/timestamp.
        bps = []
        for kind in ("rgb", "depth"):
            sbp = lib.find("sensor.camera." + kind)
            sbp.set_attribute("image_size_x", str(c["width"]))
            sbp.set_attribute("image_size_y", str(c["height"]))
            sbp.set_attribute("fov", str(c["fov"]))
            sbp.set_attribute("sensor_tick", "%.6f" % (1.0 / self.camera_fps))
            bps.append(sbp)
        res = self.client.apply_batch_sync([carla.command.SpawnActor(bp_, tf) for bp_ in bps])   # unattached
        assert not any(r.error for r in res), [r.error for r in res]
        self.rgb_cam, self.depth_cam = [self.world.get_actor(r.actor_id) for r in res]
        self.sensor_ids = {self.rgb_cam.id, self.depth_cam.id}
        self.target_id = self.target.id
        self.world_settings = self.world.get_settings()
        self.world.on_tick(self._on_tick)
        self.rgb_cam.listen(self._on_rgb)
        self.depth_cam.listen(self._on_depth)

    def _on_tick(self, snap):
        try:
            rec = {}
            for a in snap:
                tf, v = a.get_transform(), a.get_velocity()
                rec[a.id] = (tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw, v.x, v.y, v.z)
            item = (snap.frame, snap.timestamp.elapsed_seconds, time.time(), rec)
            self.gt[snap.frame] = item
            self.latest_gt = item
        except Exception:
            pass

    def _tf_tuple(self, image):
        t = image.transform
        return (t.location.x, t.location.y, t.location.z, t.rotation.pitch, t.rotation.yaw, t.rotation.roll)

    def _on_depth(self, image):
        self._on_image("depth", image)

    def _on_rgb(self, image):
        self._on_image("rgb", image)

    def _on_image(self, kind, image):
        """Pair RGB and depth by image.frame; only complete pairs are emitted, others are counted as unpaired."""
        try:
            if len(image.raw_data) != image.height * image.width * 4:
                return
            with self.pair_lock:
                ent = self.pending.setdefault(image.frame, {"wall": time.time()})
                ent[kind] = (bytes(image.raw_data) if kind == "depth" else
                             np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
                                 (image.height, image.width, 4))[:, :, :3].copy(),
                             float(image.timestamp), self._tf_tuple(image), image.frame)
                for k in [k for k in self.pending if k < image.frame - 30]:
                    del self.pending[k]
                    self.pair_stats["unpaired"] += 1
                if "rgb" not in ent or "depth" not in ent:
                    return
                del self.pending[image.frame]
            self._on_pair(image.frame, ent, image.height, image.width)
        except Exception:
            self.pair_stats["errors"] += 1

    def _on_pair(self, frame, ent, h, w):
        bgr, tsr, tfr, fr_r = ent["rgb"]
        draw, tsd, tfd, fr_d = ent["depth"]
        self.pair_stats["pairs"] += 1
        # a pair is used only if image.frame, image.timestamp and the sensor transform are all identical
        reason = ("frame" if fr_r != fr_d else "timestamp" if tsr != tsd else "pose" if tfr != tfd else None)
        if reason is not None:
            self.pair_stats["rejected"] += 1
            self.pair_stats["reject_%s_mismatch" % reason] += 1
            self.pair_rejects.append((frame, reason, tsr, tsd))
            return
        wall = ent["wall"]
        same = 1
        self.pair_stats["selected"] += 1
        self.pair_stats["selected_identical"] += same
        self.captured[frame] = {"frame": frame, "capture_sim": tsr, "capture_wall": wall, "sent_id": -1,
                                "rgb_frame": fr_r, "depth_frame": fr_d, "rgb_ts": tsr, "depth_ts": tsd,
                                "same_pose": int(tfr == tfd), "same": same}
        if self.run_start_frame is None or frame < self.run_start_frame:
            return
        item = (frame, tsr, wall, bgr, draw)
        if self.policy == "fifo_all":
            try:
                self.q.put_nowait(item)
            except Full:
                self.frames_dropped += 1
        else:
            with self.slot_lock:
                try:
                    self.q.get_nowait()
                    self.frames_dropped += 1
                except Empty:
                    pass
                self.q.put_nowait(item)

    # ---- network -----------------------------------------------------
    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.args.server_host, self.args.server_port))
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.listener.start()
        self.sender = threading.Thread(target=self._send_loop, daemon=True)

    def _listen(self):
        while True:
            try:
                m = recv_msg(self.sock)
                if m is None:
                    break
                t = time.time()
                cmd = unpack(m)
                fid = cmd["ack"]
                lg = self.latest_gt
                r = self.sent.get(fid)
                if r is not None:
                    r.update({"ack_wall": t, "server_processing_s": cmd.get("server_processing_time"),
                              "n_car_reply": cmd.get("n_car"), "est_speed_reply": cmd.get("estimated_speed"),
                              "reply_gt_frame": lg[0] if lg else -1})
                if self.in_flight == fid:
                    self.in_flight = None
            except Exception:
                break

    def _next_item(self):
        if self.policy == "latest_only":
            if self.in_flight is not None:
                return None
            with self.slot_lock:
                try:
                    return self.q.get_nowait()
                except Empty:
                    return None
        try:
            return self.q.get_nowait()
        except Empty:
            return None

    def _send_loop(self):
        counter = 0
        while not self.stop_threads:
            item = self._next_item()
            if item is None:
                time.sleep(0.0005)
                continue
            frame, csim, cwall, bgr, draw = item
            ts = time.time()
            depth = decode_depth(draw, bgr.shape[0], bgr.shape[1])
            if self.depth_dump:
                self.depth_dump.add(frame, depth)
            if self.args.depth_encoding:
                depth = roundtrip(depth, self.args.depth_encoding)
            ser = pack_fast({"frame_id": counter, "capture_frame": frame, "capture_sim": csim,
                             "bgr": bgr, "depth": depth})
            send_wall = time.time()
            rec = {"frame_id": counter, "frame": frame, "capture_sim": csim, "capture_wall": cwall,
                   "send_wall": 0.0, "serialise_ms": (send_wall - ts) * 1000.0, "bytes": len(ser),
                   "age_at_send_ms": (send_wall - cwall) * 1000.0, "policy": self.policy}
            self.sent[counter] = rec
            self.captured[frame]["sent_id"] = counter
            if self.policy == "latest_only":
                self.in_flight = counter
            try:
                rec["send_wall"] = time.time()
                send_msg(self.sock, ser)
            except OSError:
                break
            counter += 1

    # ---- main loop ---------------------------------------------------
    def run(self):
        t = self.scn["target"]
        # pre-roll: wait for the first RGB frame (target at rest)
        t0 = time.time()
        while not self.captured and time.time() - t0 < 15:
            time.sleep(0.05)
        time.sleep(t["preroll_s"])
        tk = open(os.path.join(self.out, "ticks.csv"), "w", newline="")
        tw = csv.writer(tk)
        tw.writerow(["sim_time", "wall_time", "snap_frame", "target_speed_gt", "target_x", "dist_centre",
                     "speed_cmd_mps", "applied", "frame_in_flight", "queue_has_frame", "iter_dt_ms"])
        self.run_start_frame = self.latest_gt[0] + 1
        self.events["run_start"] = {"snap_frame": self.run_start_frame, "wall": time.time(),
                                    "sim_time": self.latest_gt[1]}
        self.sender.start()
        self.t0 = time.time()
        stop_reason = "timeout"
        last = self.t0
        ctrl = carla.VehicleControl(throttle=0.4, steer=0.0)
        cpos = self.cam.pos
        while time.time() - self.t0 < t["max_wall_s"]:
            now = time.time()
            self.target.set_target_velocity(self.heading)       # enforced every iteration
            self.target.apply_control(ctrl)
            lg = self.latest_gt
            if lg is not None and self.target_id in lg[3]:
                r = lg[3][self.target_id]
                spd = math.sqrt(r[4] ** 2 + r[5] ** 2 + r[6] ** 2)
                dc = math.sqrt((r[0] - cpos[0]) ** 2 + (r[1] - cpos[1]) ** 2 + (r[2] + self.bbox[3][2] - cpos[2]) ** 2)
                tw.writerow(["%.4f" % lg[1], "%.6f" % now, lg[0], "%.4f" % spd, "%.3f" % r[0], "%.3f" % dc,
                             t["speed_mps"], 1, -1 if self.in_flight is None else self.in_flight,
                             int(not self.q.empty()), "%.3f" % ((now - last) * 1000)])
                if dc <= t["end_distance_m"]:
                    stop_reason = "reached_end_distance"
                    break
            last = now
            time.sleep(0.001)
        tk.close()
        # let the last replies arrive
        t1 = time.time()
        while self.in_flight is not None and time.time() - t1 < 3.0:
            time.sleep(0.01)
        self.events["end"] = {"reason": stop_reason, "wall": time.time(), "rel_wall_s": time.time() - self.t0}
        self.events["pairing"] = dict(self.pair_stats)
        self.events["pair_rejects"] = self.pair_rejects
        self.events["frames"] = {"policy": self.policy, "camera_fps": self.camera_fps,
                                 "captured": len([f for f in self.captured if f >= self.run_start_frame]),
                                 "sent": len(self.sent), "dropped": self.frames_dropped}
        return stop_reason

    # ---- ground truth join -------------------------------------------
    def _gt_row(self, frame):
        item = self.gt.get(frame)
        if item is None or self.target_id not in item[3]:
            return None
        r = item[3][self.target_id]
        ex, ey, ez, off = self.bbox
        cx, cy, cz = r[0], r[1], r[2]
        yaw = r[3]
        # bbox centre in world
        cyw, syw = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        centre = np.array([cx + cyw * off[0] - syw * off[1], cy + syw * off[0] + cyw * off[1], cz + off[2]])
        corners = box_corners_world(cx, cy, cz, yaw, ex, ey, ez, off)
        box = project_box(self.cam, corners)
        d_centre = float(np.linalg.norm(centre - self.cam.pos))
        d_surf = ray_obb_distance(self.cam.pos, centre, centre, yaw, ex, ey, ez)
        spd = math.sqrt(r[4] ** 2 + r[5] ** 2 + r[6] ** 2)
        return {"sim_time": item[1], "tgt_x": cx, "tgt_y": cy, "tgt_z": cz, "tgt_yaw": yaw,
                "tgt_vx": r[4], "tgt_vy": r[5], "tgt_vz": r[6], "tgt_speed": spd,
                "dist_centre": d_centre, "dist_surface": d_surf,
                "gt_x1": box[0] if box else "", "gt_y1": box[1] if box else "",
                "gt_x2": box[2] if box else "", "gt_y2": box[3] if box else ""}

    def finish(self):
        self.stop_threads = True
        if self.depth_dump:
            self.depth_dump.close({f: self._gt_row(f) for f, _ in self.depth_dump.names})
        rows = []
        for frame in sorted(self.captured):
            if self.run_start_frame is None or frame < self.run_start_frame:
                continue
            c = self.captured[frame]
            g = self._gt_row(frame) or {}
            s = self.sent.get(c["sent_id"], {}) if c["sent_id"] >= 0 else {}
            rep_gt = self._gt_row(s["reply_gt_frame"]) if s.get("reply_gt_frame") is not None else None
            row = {"frame": frame, "sent_id": c["sent_id"], "capture_wall": "%.6f" % c["capture_wall"],
                   "capture_sim": "%.4f" % c["capture_sim"]}
            row.update(g)
            row.update({
                "send_wall": s.get("send_wall", ""), "ack_wall": s.get("ack_wall", ""),
                "serialise_ms": s.get("serialise_ms", ""),
                "rgb_frame": c["rgb_frame"], "depth_frame": c["depth_frame"], "rgb_ts": c["rgb_ts"],
                "depth_ts": c["depth_ts"], "same_pose": c["same_pose"], "pair_identical": c["same"], "bytes": s.get("bytes", ""),
                "age_at_send_ms": s.get("age_at_send_ms", ""),
                "e2e_ms": (s["ack_wall"] - s["send_wall"]) * 1000.0 if "ack_wall" in s else "",
                "server_ms": s["server_processing_s"] * 1000.0 if s.get("server_processing_s") is not None else "",
                "est_speed_reply": s.get("est_speed_reply", "") if s.get("est_speed_reply") is not None else "",
                "reply_gt_frame": s.get("reply_gt_frame", ""),
                "dist_centre_at_reply": rep_gt["dist_centre"] if rep_gt else "",
                "dist_surface_at_reply": rep_gt["dist_surface"] if rep_gt else ""})
            rows.append(row)
        if rows:
            keys = list(rows[0].keys())
            for r in rows:
                for k in r:
                    if k not in keys:
                        keys.append(k)
            with open(os.path.join(self.out, "frames.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys, restval="")
                w.writeheader()
                w.writerows(rows)
        with open(os.path.join(self.out, "gt_actors.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["snap_frame", "sim_time", "wall", "actor_id", "type", "x", "y", "z", "yaw", "vx", "vy", "vz"])
            types = {}
            try:
                types = {a.id: a.type_id for a in self.world.get_actors()}
            except Exception:
                pass
            for f in sorted(self.gt):
                if self.run_start_frame is None or f < self.run_start_frame:
                    continue
                sim, wall, rec = self.gt[f][1], self.gt[f][2], self.gt[f][3]
                for aid in sorted(rec):
                    w.writerow([f, "%.4f" % sim, "%.6f" % wall, aid, types.get(aid, ""),
                                *["%.4f" % v for v in rec[aid]]])
        with open(os.path.join(self.out, "client_events.json"), "w") as fh:
            json.dump(self.events, fh, indent=1, default=str)
        self.dlog.close()
        for a in (getattr(self, "rgb_cam", None), getattr(self, "depth_cam", None), getattr(self, "target", None)):
            try:
                if a is not None:
                    a.stop() if hasattr(a, "stop") else None
                    a.destroy()
            except Exception:
                pass
        try:
            self.sock.close()
        except Exception:
            pass
