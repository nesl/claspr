"""One Class C run: CARLA client (simulation thread + pipeline thread) plus device/cloud servers.

Thread structure follows Ch3 async_runner.py: the simulation thread paces the synchronous world at a fixed
wall-clock rate (sim_fps = 10), publishes the newest frame and applies the latest control; the pipeline
thread sends the NEWEST frame whenever the previous reply has arrived (zlib-compressed raw frames, pickle,
length prefix), so frames are skipped while the pipeline is busy.

Usage: python -m runners.sc.run_sc --config run_cfg.json
"""
import argparse
import csv
import json
import math
import os
import pickle
import platform
import random
import socket
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from runners.depth_dump import DepthDump  # noqa: E402
from runners.paths import expand  # noqa: E402

PERC_MAP = {"device": "local", "cloud": "cloud"}

TICK_FIELDS = [
    "tick", "phase", "sim_time", "t_rel", "wall_time", "frame_id", "tick_dur_ms", "cam_wait_ms", "cam_arrival_ms", "cam_conv_ms", "iter_ms", "tick_late_ms", "deadline_miss",
    "ego_x", "ego_y", "ego_z", "ego_yaw", "ego_speed", "ego_accel", "ego_jerk", "ego_accel_fd", "ego_jerk_fd",
    "tgt_x", "tgt_y", "tgt_z", "tgt_speed", "tgt_speed_cmd", "bumper_gap", "actual_distance", "desired_gap", "gap_err_true",
    "perceived_gap", "gap_err_perceived", "v_ref", "v_lead_est",
    "throttle", "steer", "brake", "ctrl_applied_frame", "ctrl_age_ms", "ctrl_lag_ticks",
    "perceived_dist", "perception_err", "infer_latency_ms", "e2e_latency_ms", "ctrl_rate_legacy",
    "ctrl_rate_legacy_ma15", "n_dets", "tier", "model", "detections"]

FRAME_FIELDS = [
    "drop_injected",
    "cam_arrival_ms", "cam_conv_ms", "orin_rtt_ms", "orin_infer_ms", "orin_decode_ms", "orin_server_ms",
    "encode_ms", "capture_to_encode_ms", "pickle_ms", "payload_kb", "decode_ms", "net_up_ms", "net_down_ms", "dev_recv_wall",
    "dev_reply_wall", "v_ref", "v_lead_est", "perceived_gap", "frame_id", "capture_sim_time", "capture_wall", "send_wall", "recv_wall", "apply_wall", "apply_tick", "pipeline_age_ms",
    "rtt_ms", "compress_ms", "infer_latency_ms", "infer_raw_ms", "pad_target_ms", "tracker_ms", "planner_ms",
    "perception_ms", "control_ms", "dev_server_ms", "cloud_server_ms", "n_dets", "n_tracks",
    "actual_distance_at_capture", "perceived_distance", "perception_error", "pid_output",
    "throttle", "steer", "brake", "detections", "tracks"]


def build_params(cfg):
    p = {
        "tracker_type": cfg["tracker"].replace("deepsort", "deep_sort"),
        "controller_type": cfg["controller"].replace("ch3_parity_", "").replace("pid21", "pid"),
        "gap_v21": cfg["controller"] == "pid21",
        "gap_law": not cfg["controller"].startswith("ch3_parity"),
        "gap_d0": cfg.get("gap_d0", 15.0), "gap_h": cfg.get("gap_h", 1.5), "gap_kg": cfg.get("gap_kg", 0.4),
        "gap_vcap": cfg.get("speed_cap", 15.0),
        "gap_fallback": cfg.get("fallback", "coast"), "gap_integral": cfg.get("gap_integral", True),
        "gap_ki": cfg.get("gap_ki", 0.05), "gap_coast_s": cfg.get("coast_s", 2.0), "gap_coast_decel": cfg.get("coast_decel", 1.5),
        "gap_hold_s": cfg.get("gap_hold_s", 1.0),     # perception-dropout hold before braking (controller)
        "frame_encoding": cfg.get("frame_encoding", "zlib" if cfg["controller"].startswith("ch3_parity") else "jpeg"),
        "jpeg_quality": cfg.get("jpeg_quality", 90),
        "depth_encoding": cfg.get("depth_encoding", "16bit1000"),
        "perception_loc": PERC_MAP[cfg["perception"]],
        "control_loc": PERC_MAP[cfg["control"]],
        "distributed": True,
        "local_port": cfg["server_port"],
        "cloud_port": cfg["cloud_port"],
        "simulator_port": cfg["carla_port"],
        "detector_weights": cfg["detector_weights"],
        "stop_for_vehicles": bool(cfg.get("stop_for_vehicles", False)),
        "log_dir": cfg["out_dir"],
    }
    p.update(cfg.get("param_overrides", {}))
    return p


def start_servers(cfg, params_json):
    env = dict(os.environ)
    env.update({"CLASPR_SC_PARAMS": params_json, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": str(cfg.get("gpu", "1")), "PYTHONPATH": REPO, "PYTHONUNBUFFERED": "1"})
    py = sys.executable
    procs = []
    ploc, cloc = PERC_MAP[cfg["perception"]], PERC_MAP[cfg["control"]]
    base = [py, "-m", "runners.sc.servers", "--perception-loc", ploc, "--control-loc", cloc]
    out = cfg["out_dir"]
    if (ploc == "cloud" or cloc == "cloud") and not cfg.get("cloud_host"):   # cloud_host: cloud server runs remotely (deploy/h100)
        lf = open(os.path.join(out, "server_cloud.log"), "w")
        procs.append((subprocess.Popen(base + ["--role", "cloud", "--port", str(cfg["cloud_port"])], cwd=REPO, env=env,
                                       stdout=lf, stderr=subprocess.STDOUT), lf, "cloud"))
    extra = ["--pad-seed", str(cfg["seed"])]      # also seeds the network trace start index (v2_prefix runs without a pad file used 0)
    if cfg.get("pad_file") and ploc == "local":
        extra += ["--pad-file", cfg["pad_file"]]
    if cfg.get("orin_host") and ploc == "local":
        extra += ["--orin-host", cfg["orin_host"], "--orin-port", str(cfg.get("orin_port", 10510))]
        if cfg.get("orin_drop"):
            extra += ["--orin-drop", str(cfg["orin_drop"][0]), str(cfg["orin_drop"][1])]
        if cfg.get("orin_save_frames"):
            extra += ["--orin-save-dir", os.path.join(out, "orin_frames")]
    if cfg.get("network", "none") != "none":
        extra += ["--net-trace", os.path.join(REPO, "configs", "network", "traces", cfg["network"] + ".txt"),
                  "--delay-log", os.path.join(out, "delays.csv")]
    lf = open(os.path.join(out, "server_device.log"), "w")
    procs.append((subprocess.Popen(base + ["--role", "device", "--port", str(cfg["server_port"]),
                                           "--cloud-port", str(cfg["cloud_port"]),
                                           "--cloud-host", cfg.get("cloud_host") or "127.0.0.1"] + extra, cwd=REPO, env=env,
                                   stdout=lf, stderr=subprocess.STDOUT), lf, "device"))
    # wait for READY
    deadline = time.time() + 300
    for proc, lf, name in procs:
        path = os.path.join(out, "server_%s.log" % name)
        while True:
            if proc.poll() is not None:
                raise RuntimeError("server %s exited early, see %s" % (name, path))
            if "READY" in open(path).read():
                break
            if time.time() > deadline:
                raise RuntimeError("server %s not ready" % name)
            time.sleep(0.5)
    return procs


def bumper_gap(ego, leader):
    """Gap between bounding-box surfaces measured along the ego heading (m)."""
    et, lt = ego.get_transform(), leader.get_transform()
    fwd = et.get_forward_vector()
    d = (lt.location.x - et.location.x, lt.location.y - et.location.y)
    long_c = d[0] * fwd.x + d[1] * fwd.y
    # half-extent of ego box along its own heading, and of the (rotated) leader box projected on the ego heading
    ee, le = ego.bounding_box.extent, leader.bounding_box.extent
    dyaw = math.radians(lt.rotation.yaw - et.rotation.yaw)
    half_ego = ee.x
    half_leader = abs(le.x * math.cos(dyaw)) + abs(le.y * math.sin(dyaw))
    return long_c - half_ego - half_leader


class Run:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = cfg["out_dir"]
        os.makedirs(self.out, exist_ok=True)
        self.params = build_params(cfg)
        self.params_json = json.dumps(self.params)
        os.environ["CLASPR_SC_PARAMS"] = self.params_json
        random.seed(cfg["seed"])
        import numpy as np
        np.random.seed(cfg["seed"])
        # state shared between threads
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.depth_dump = DepthDump(cfg["depth_dir"], cfg["save_depth"], cfg.get("depth_stride", 2)) if cfg.get("save_depth") else None
        self.depth_gt = {}            # frame_id -> ground-truth distances of the saved depth frames
        self.latest = None            # dict: tick, frame, depth, pose, sim_time, wall, actual_distance
        self.ctrl_lock = threading.Lock()
        self.ctrl = None              # dict: throttle, steer, brake, frame_id, info, recv_wall, send_wall, ...
        self.stop = threading.Event()
        self.frame_rows = {}          # frame_id -> row dict
        self.latest_overlay = {"dets": [], "tracks": [], "frame": -1}
        self.events = {"phases": [], "first_detection": None, "first_control": None, "end": None}
        self.first_detection_done = False
        self.error = None

    # ---- setup ----------------------------------------------------------------
    def setup_carla(self):
        import carla
        from runners.sc import paths  # noqa: F401
        import params
        self.params_mod = params
        from runners.sc.leader import LeaderScenario
        from camera.carla_camera import CarlaCamera
        from objects.objects import Transform, Location, Rotation, RGBCameraSetup, DepthCameraSetup
        self.carla = carla
        client = carla.Client("127.0.0.1", self.cfg["carla_port"])
        client.set_timeout(120.0)
        self.client = client
        world = client.load_world("Town01")
        # weather of Custom_1
        world.set_weather(carla.WeatherParameters(cloudiness=0, precipitation=0, precipitation_deposits=0,
                                                  wind_intensity=0, sun_azimuth_angle=0, sun_altitude_angle=75))
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / params.simulator_fps
        world.apply_settings(s)
        for _ in range(5):
            world.tick()
        self.world = world
        self.t_ref_prof = None
        if self.cfg.get("leader_mode") == "profile":
            from runners.sc.leader import ProfileLeader
            self.scn = ProfileLeader(client, world, self.cfg["leader_profile"])
        else:
            self.scn = LeaderScenario(client, world, speed=self.cfg.get("leader_speed", 15),
                                      end_conditions=self.cfg.get("scenario_end", "tree") == "tree")
        self.ego, self.leader = self.scn.ego, self.scn.leader
        e, l = self.ego.bounding_box.extent, self.leader.bounding_box.extent
        self.ego_extent, self.leader_extent = [e.x, e.y, e.z], [l.x, l.y, l.z]
        tr = Transform(Location(1.3, 0.0, 1.8), Rotation(pitch=-15))
        rgb = RGBCameraSetup("center_camera", params.camera_image_width, params.camera_image_height, tr, params.camera_fov)
        dep = DepthCameraSetup("depth_center_camera", params.camera_image_width, params.camera_image_height, tr,
                               params.camera_fov)
        self.cam = CarlaCamera(world, self.ego, rgb)
        self.depth_cam = CarlaCamera(world, self.ego, dep)
        # the camera callbacks need a tick to deliver
        self.do_tick(0.0)

    def _carla_gpu(self):
        try:
            out = subprocess.check_output(["docker", "inspect", "-f", "{{json .HostConfig.DeviceRequests}}",
                                           "claspr-carla-%d" % self.cfg["carla_port"]], timeout=10).decode()
            return json.loads(out)[0]["DeviceIDs"][0]
        except Exception:
            return None

    def do_tick(self, wall):
        self.world.tick()
        snap = self.world.get_snapshot()
        ts = snap.timestamp
        if self.cfg.get("leader_mode") == "profile":
            self.scn.tick(ts, time.time(), None if self.t_ref_prof is None else ts.elapsed_seconds - self.t_ref_prof)
        else:
            self.scn.tick(ts, time.time())
        return snap

    def read_pose(self):
        from objects.objects import Transform, Vector3D, Pose
        t = Transform.from_simulator_transform(self.ego.get_transform())
        v = Vector3D.from_simulator_vector(self.ego.get_velocity())
        return Pose(t, v.magnitude(), v)

    # ---- simulation thread ------------------------------------------------------
    def run_simulation(self):
        try:
            self._run_simulation()
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            self.error = repr(e)
        finally:
            self.stop.set()
            with self.cond:
                self.cond.notify_all()

    def _run_simulation(self):
        import numpy as np
        import cv2
        from runners.sc import paths  # noqa: F401
        params = self.params_mod
        dt_s = 1.0 / params.simulator_fps
        # Ch3: tick until 4.0 s of sim time (scenario already running), then 15 kick-off ticks at throttle 0.5
        while int(self.world.get_snapshot().timestamp.elapsed_seconds * 1000) < 4000:
            self.do_tick(0)
        self.tick_rows = []
        f = open(os.path.join(self.out, "ticks.csv"), "w", newline="")
        w = csv.DictWriter(f, fieldnames=TICK_FIELDS)
        w.writeheader()
        vw = None
        t_ref = None
        prev = {"sim": None, "acc": None, "speed": None, "accfd": None}
        last_ctrl_frame = 0
        last_pid = {"out": None, "sim": None, "hist": []}
        applied = (0.5, 0.0, 0.0)
        tick = 0
        n_miss = 0
        wall0 = time.time()
        next_deadline = time.time()
        pacing = self.cfg.get("pacing", "deadline")
        max_sim = self.cfg.get("max_sim_s", 120)
        phase = "kick"
        while not self.stop.is_set():
            # ---- pacing
            if phase == "run":
                if pacing == "deadline":
                    next_deadline += dt_s
                    delay = next_deadline - time.time()
                    if delay > 0:
                        time.sleep(delay)
                else:
                    time.sleep(dt_s)
                    next_deadline = time.time()
            t_start = time.time()
            late_ms = (t_start - next_deadline) * 1000 if phase == "run" else 0.0
            snap = self.do_tick(0)
            ts = snap.timestamp
            frame_id = ts.frame
            t_end = time.time()
            t_cam0 = time.time()
            rgb = self.cam.get_processed_image(0, frame_number=frame_id)
            dep = self.depth_cam.get_processed_image(0, frame_number=frame_id)
            cam_wait_ms = (time.time() - t_cam0) * 1000
            cam_arr_ms = (max(self.cam.cb_arrival, self.depth_cam.cb_arrival) - t_end) * 1000
            cam_conv_ms = self.cam.cb_conv_ms + self.depth_cam.cb_conv_ms
            pose = self.read_pose()
            sim_time = ts.elapsed_seconds
            if t_ref is None:
                t_ref = sim_time
                next_deadline = time.time()
                if self.cfg.get("leader_mode") == "profile":
                    self.t_ref_prof = sim_time
                    self.scn.tick(ts, time.time(), 0.0)
            self.scn.leader_alive() and self.scn.running
            try:
                el, ll = self.ego.get_location(), self.leader.get_location()
                actual = el.distance(ll)
                lv = self.leader.get_velocity()
                lspeed = math.sqrt(lv.x ** 2 + lv.y ** 2 + lv.z ** 2)
                bgap = bumper_gap(self.ego, self.leader)
                lt = self.leader.get_transform()
                lx, ly, lz = lt.location.x, lt.location.y, lt.location.z
            except RuntimeError:
                actual = bgap = lspeed = float("nan")
                lx = ly = lz = float("nan")
            # leader speed from finite differences (physics off: get_velocity may be 0)
            if prev.get("lpos") is not None and prev["sim"] is not None and not math.isnan(lx):
                dts = sim_time - prev["sim"]
                lspeed_fd = math.sqrt((lx - prev["lpos"][0]) ** 2 + (ly - prev["lpos"][1]) ** 2) / dts if dts > 0 else float("nan")
            else:
                lspeed_fd = float("nan")
            prev["lpos"] = (lx, ly)
            # ego acceleration (longitudinal) and jerk
            acc_v = self.ego.get_acceleration()
            fwd = self.ego.get_transform().get_forward_vector()
            acc = acc_v.x * fwd.x + acc_v.y * fwd.y + acc_v.z * fwd.z
            speed = pose.forward_speed
            jerk = (acc - prev["acc"]) / (sim_time - prev["sim"]) if prev["acc"] is not None else float("nan")
            acc_fd = (speed - prev["speed"]) / (sim_time - prev["sim"]) if prev["speed"] is not None else float("nan")
            jerk_fd = (acc_fd - prev["accfd"]) / (sim_time - prev["sim"]) if (prev["accfd"] is not None and not math.isnan(prev["accfd"])) else float("nan")
            prev.update({"sim": sim_time, "acc": acc, "speed": speed, "accfd": acc_fd})

            if phase == "run":
                if self.depth_dump and self.depth_dump.add(frame_id, dep.frame * 1000.0):   # frames hold depth / 1000 m
                    self.depth_gt[frame_id] = {"sim_time": sim_time, "centre_distance": actual, "bumper_gap": bgap}
                # publish newest frame
                with self.cond:
                    self.latest = {"tick": tick, "frame_id": frame_id, "frame": rgb, "depth": dep, "pose": pose,
                                   "sim_time": sim_time, "wall": t_end, "actual": actual, "cam_arr": cam_arr_ms, "cam_conv": cam_conv_ms}
                    self.cond.notify_all()
            # ---- control application (Ch3: applied once per new control, after the tick)
            ctrl_frame = None
            ctrl_age = float("nan")
            ctrl_lag = float("nan")
            perc_d = perr = infer = e2e = legacy = legacy_ma = float("nan")
            pgap_row = vref_row = vlead_row = float("nan")
            n_dets = 0
            if phase == "kick":
                self._apply(0.5, 0.0, 0.0)
                applied = (0.5, 0.0, 0.0)
            else:
                with self.ctrl_lock:
                    c = self.ctrl
                if c is not None and c["frame_id"] != last_ctrl_frame:
                    applied = (c["throttle"], c["steer"], c["brake"])
                    self._apply(*applied)
                    ctrl_frame = c["frame_id"]
                    last_ctrl_frame = ctrl_frame
                    now = time.time()
                    ctrl_age = (now - c["capture_wall"]) * 1000
                    ctrl_lag = tick - c["tick"]
                    row = self.frame_rows.get(ctrl_frame)
                    if row is not None:
                        row["apply_wall"] = now
                        row["apply_tick"] = tick
                        row["pipeline_age_ms"] = ctrl_age
                        perc_d = row["perceived_distance"] if row["perceived_distance"] is not None else float("nan")
                        perr = row["perception_error"] if row["perception_error"] is not None else float("nan")
                        infer = row["infer_latency_ms"]
                        e2e = row["rtt_ms"]
                        n_dets = row["n_dets"]
                        pgap_row = row["perceived_distance"] - self.params_mod.ego_half_length if row["perceived_distance"] is not None else float("nan")
                        vref_row = row["v_ref"] if row.get("v_ref") is not None else float("nan")
                        vlead_row = row["v_lead_est"] if row.get("v_lead_est") is not None else float("nan")
                        po = row["pid_output"]
                        if po is not None:
                            if last_pid["out"] is not None and sim_time > last_pid["sim"]:
                                legacy = abs(po - last_pid["out"]) / (sim_time - last_pid["sim"])
                                last_pid["hist"].append(legacy)
                                legacy_ma = sum(last_pid["hist"][-15:]) / len(last_pid["hist"][-15:])
                            last_pid["out"], last_pid["sim"] = po, sim_time
                        self.frame_rows_done = getattr(self, "frame_rows_done", [])
                        self.frame_rows_done.append(row)
            miss = int(phase == "run" and late_ms > 5.0)
            n_miss += miss
            row_t = {"tick": tick, "phase": phase, "sim_time": "%.3f" % sim_time, "t_rel": "%.3f" % (sim_time - t_ref),
                     "wall_time": "%.4f" % time.time(), "frame_id": frame_id, "tick_dur_ms": "%.1f" % ((t_end - t_start) * 1000), "cam_wait_ms": "%.1f" % cam_wait_ms, "cam_arrival_ms": "%.1f" % cam_arr_ms, "cam_conv_ms": "%.1f" % cam_conv_ms,
                     "iter_ms": "%.1f" % ((time.time() - t_start) * 1000),
                     "tick_late_ms": "%.1f" % late_ms, "deadline_miss": miss,
                     "ego_x": "%.3f" % pose.transform.location.x, "ego_y": "%.3f" % pose.transform.location.y,
                     "ego_z": "%.3f" % pose.transform.location.z, "ego_yaw": "%.2f" % pose.transform.rotation.yaw,
                     "ego_speed": "%.4f" % speed, "ego_accel": "%.4f" % acc, "ego_jerk": "%.4f" % jerk,
                     "ego_accel_fd": "%.4f" % acc_fd, "ego_jerk_fd": "%.4f" % jerk_fd,
                     "tgt_x": "%.3f" % lx, "tgt_y": "%.3f" % ly, "tgt_z": "%.3f" % lz,
                     "tgt_speed": "%.4f" % (lspeed_fd if not math.isnan(lspeed_fd) else lspeed),
                     "bumper_gap": "%.3f" % bgap, "actual_distance": "%.3f" % actual,
                     "tgt_speed_cmd": "%.4f" % getattr(self.scn, "cmd_speed", float("nan")),
                     "desired_gap": "%.3f" % (self.params["gap_d0"] + self.params["gap_h"] * speed),
                     "gap_err_true": "%.3f" % (bgap - (self.params["gap_d0"] + self.params["gap_h"] * speed)),
                     "perceived_gap": "%.3f" % pgap_row, "gap_err_perceived": "%.3f" % (pgap_row - (self.params["gap_d0"] + self.params["gap_h"] * speed)),
                     "v_ref": "%.4f" % vref_row, "v_lead_est": "%.4f" % vlead_row,
                     "throttle": "%.4f" % applied[0], "steer": "%.4f" % applied[1], "brake": "%.4f" % applied[2],
                     "ctrl_applied_frame": "" if ctrl_frame is None else ctrl_frame,
                     "ctrl_age_ms": "%.1f" % ctrl_age, "ctrl_lag_ticks": "%.0f" % ctrl_lag if not math.isnan(ctrl_lag) else "nan",
                     "perceived_dist": "%.3f" % perc_d, "perception_err": "%.3f" % perr, "infer_latency_ms": "%.2f" % infer,
                     "e2e_latency_ms": "%.2f" % e2e, "ctrl_rate_legacy": "%.4f" % legacy,
                     "ctrl_rate_legacy_ma15": "%.4f" % legacy_ma, "n_dets": n_dets,
                     "tier": "%s/%s" % (self.cfg["perception"], self.cfg["control"]), "model": self.cfg["detector_weights"],
                     "detections": ""}
            w.writerow(row_t)
            # ---- video overlay every 5th camera frame
            if rgb is not None and tick % 5 == 0:
                img = np.ascontiguousarray(rgb.frame).copy()
                ov = self.latest_overlay
                for (x1, y1, x2, y2) in [d[2:6] for d in ov["dets"]]:
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                for t in ov["tracks"]:
                    cv2.rectangle(img, (int(t[1]), int(t[2])), (int(t[3]), int(t[4])), (0, 255, 0), 2)
                    cv2.putText(img, "id%s" % t[0], (int(t[1]), int(t[2]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                txt = "t=%.1fs v=%.1f gap=%.1f thr=%.2f brk=%.2f" % (sim_time - t_ref, speed, bgap, applied[0], applied[2])
                cv2.putText(img, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if vw is None:
                    vw = cv2.VideoWriter(os.path.join(self.out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5,
                                         (img.shape[1], img.shape[0]))
                vw.write(img)
            # ---- phase switch / end conditions
            if phase == "kick" and tick >= 14:
                phase = "run"
                self.events["run_start"] = {"tick": tick, "sim_time": sim_time, "wall_time": time.time()}
                next_deadline = time.time()
            if not self.scn.running and self.scn.end_conditions:
                self.events["end"] = {"reason": self.scn.end_reason or "scenario_tree_finished", "tick": tick,
                                      "sim_time": sim_time, "t_rel": sim_time - t_ref}
                break
            if sim_time - t_ref > max_sim:
                self.events["end"] = {"reason": "max_sim_time", "tick": tick, "sim_time": sim_time, "t_rel": sim_time - t_ref}
                break
            tick += 1
        wall1 = time.time()
        f.close()
        if vw is not None:
            vw.release()
        self.events["phases"] = self.scn.phases
        self.sim_stats = {"ticks": tick + 1, "run_ticks": max(0, tick - 14), "deadline_misses": n_miss,
                          "wall_s": wall1 - wall0, "sim_s": sim_time - t_ref,
                          "ratio_sim_over_wall_run": None}
        run_start = self.events.get("run_start")
        if run_start:
            self.sim_stats["ratio_sim_over_wall_run"] = (sim_time - run_start["sim_time"]) / max(1e-6, wall1 - run_start["wall_time"])

    def _apply(self, throttle, steer, brake):
        c = self.carla.VehicleControl(throttle=float(throttle), steer=float(steer), brake=float(brake),
                                      hand_brake=False, reverse=False)
        self.client.apply_batch_sync([self.carla.command.ApplyVehicleControl(self.ego.id, c)])

    # ---- pipeline thread --------------------------------------------------------
    def run_pipeline(self):
        try:
            self._run_pipeline()
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            self.error = repr(e)
            self.stop.set()

    def _run_pipeline(self):
        from runners.sc import paths  # noqa: F401
        import params
        from objects.messages import SensorMessage
        from utils.service import send_msg, recv_msg
        sock = socket.socket()
        for _ in range(100):
            try:
                sock.connect(("127.0.0.1", self.cfg["server_port"]))
                break
            except ConnectionRefusedError:
                time.sleep(0.2)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        last_tick = -1
        while not self.stop.is_set():
            with self.cond:
                while (self.latest is None or self.latest["tick"] == last_tick) and not self.stop.is_set():
                    self.cond.wait(0.05)
                if self.stop.is_set():
                    break
                L = self.latest
            last_tick = L["tick"]
            tc0 = time.time()
            frame, depth = L["frame"], L["depth"]
            import copy
            frame_c = copy.copy(frame)
            depth_c = copy.copy(depth)
            from runners.sc.pipeline import encode_frames
            te0 = time.time()
            frame_c.frame, depth_c.frame = encode_frames(frame.frame, depth.frame, params.frame_encoding, params.jpeg_quality, params.depth_encoding)
            encode_ms = (time.time() - te0) * 1000
            msg = SensorMessage(timestamp=L["frame_id"], frame=frame_c, depth_frame=depth_c, pose=L["pose"])
            msg.encoding = params.frame_encoding
            msg.sim_time = L["sim_time"]
            msg.local_send_time = time.time()
            blob = pickle.dumps(msg)
            send_wall = time.time()
            send_msg(sock, blob)
            raw = recv_msg(sock)
            if raw is None:
                break
            recv_wall = time.time()
            reply = pickle.loads(raw)
            info = getattr(reply, "info", {}) or {}
            actual = L["actual"]
            pd_ = info.get("perceived_distance")
            row = {"frame_id": L["frame_id"], "capture_sim_time": L["sim_time"], "capture_wall": L["wall"],
                   "send_wall": send_wall, "recv_wall": recv_wall, "apply_wall": None, "apply_tick": None,
                   "pipeline_age_ms": None, "rtt_ms": (recv_wall - send_wall) * 1000,
                   "compress_ms": (send_wall - tc0) * 1000, "encode_ms": encode_ms, "capture_to_encode_ms": (tc0 - L["wall"]) * 1000, "cam_arrival_ms": L["cam_arr"], "cam_conv_ms": L["cam_conv"],
                   "pickle_ms": (send_wall - te0) * 1000 - encode_ms, "payload_kb": len(blob) / 1024.0,
                   "decode_ms": info.get("decode_ms"), "net_up_ms": info.get("net_up_ms"), "net_down_ms": info.get("net_down_ms"),
                   "dev_recv_wall": info.get("dev_recv_t"), "dev_reply_wall": info.get("dev_reply_t"),
                   "orin_rtt_ms": info.get("orin_rtt_ms"), "orin_infer_ms": info.get("orin_infer_ms"), "orin_decode_ms": info.get("orin_decode_ms"), "orin_server_ms": info.get("orin_server_ms"), "drop_injected": info.get("drop_injected"),
                   "v_ref": info.get("v_ref"), "v_lead_est": info.get("v_lead_est"), "perceived_gap": info.get("perceived_gap"), "infer_latency_ms": info.get("infer_ms"),
                   "infer_raw_ms": info.get("infer_raw_ms"), "pad_target_ms": info.get("pad_target_ms"),
                   "tracker_ms": info.get("tracker_ms"), "planner_ms": info.get("planner_ms"),
                   "perception_ms": info.get("perception_ms"), "control_ms": info.get("control_ms"),
                   "dev_server_ms": (info["dev_reply_t"] - info["dev_recv_t"]) * 1000 if "dev_reply_t" in info else None,
                   "cloud_server_ms": (info["cloud_reply_t"] - info["cloud_recv_t"]) * 1000 if "cloud_reply_t" in info else None,
                   "n_dets": info.get("n_dets", 0), "n_tracks": info.get("n_tracks", 0),
                   "actual_distance_at_capture": actual, "perceived_distance": pd_,
                   "perception_error": (pd_ - actual) if pd_ is not None else None, "pid_output": info.get("pid_output"),
                   "throttle": reply.throttle, "steer": reply.steer, "brake": reply.brake,
                   "detections": json.dumps(info.get("detections", [])), "tracks": json.dumps(info.get("tracks", []))}
            self.frame_rows[L["frame_id"]] = row
            self.latest_overlay = {"dets": info.get("detections", []), "tracks": info.get("tracks", []), "frame": L["frame_id"]}
            if info.get("n_dets", 0) > 0 and not self.first_detection_done:
                self.first_detection_done = True
                self.events["first_detection"] = {"frame_id": L["frame_id"], "sim_time": L["sim_time"], "wall_time": recv_wall,
                                                  "actual_distance": actual, "perceived_distance": pd_}
            if self.events["first_control"] is None:
                self.events["first_control"] = {"frame_id": L["frame_id"], "sim_time": L["sim_time"], "wall_time": recv_wall}
            with self.ctrl_lock:
                self.ctrl = {"throttle": reply.throttle, "steer": reply.steer, "brake": reply.brake,
                             "frame_id": L["frame_id"], "tick": L["tick"], "capture_wall": L["wall"]}
        sock.close()

    # ---- main ------------------------------------------------------------------
    def execute(self):
        procs = start_servers(self.cfg, self.params_json)
        self.procs = procs
        try:
            self.setup_carla()
            t_sim = threading.Thread(target=self.run_simulation, name="sim")
            t_pipe = threading.Thread(target=self.run_pipeline, name="pipeline", daemon=True)
            t_sim.start()
            t_pipe.start()
            t_sim.join()
            self.stop.set()
            t_pipe.join(timeout=15)
        finally:
            for proc, lf, name in procs:
                if proc.poll() not in (None, 0) and not self.error:
                    self.error = "server %s died (rc=%s)" % (name, proc.returncode)
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                lf.close()
            try:
                self.cam._camera.stop()
                self.depth_cam._camera.stop()
                for a in (self.cam._camera, self.depth_cam._camera, self.ego, self.leader):
                    try:
                        a.destroy()
                    except Exception:
                        pass
                s = self.world.get_settings()
                s.synchronous_mode = False
                s.fixed_delta_seconds = None
                self.world.apply_settings(s)
            except Exception:
                pass
        if not self.error and len(self.frame_rows) < 5:
            self.error = "pipeline produced %d frames" % len(self.frame_rows)
        if self.depth_dump:
            self.depth_dump.close(self.depth_gt)
        self.write_outputs()

    def write_outputs(self):
        rows = sorted(self.frame_rows.values(), key=lambda r: r["frame_id"])
        with open(os.path.join(self.out, "frames.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FRAME_FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in FRAME_FIELDS})
        ev = dict(self.events)
        ev["sim_stats"] = getattr(self, "sim_stats", None)
        ev["error"] = self.error
        json.dump(ev, open(os.path.join(self.out, "events.json"), "w"), indent=1, default=str)
        import torch, ultralytics, numpy
        try:
            git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
            dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO).decode().strip())
        except Exception:
            git, dirty = None, None
        meta = {"run_id": self.cfg.get("run_id"), "config": self.cfg, "params": self.params, "git_hash": git, "git_dirty": dirty,
                "seed": self.cfg["seed"], "tier": "%s/%s" % (self.cfg["perception"], self.cfg["control"]),
                "placement": {"perception": self.cfg["perception"], "control": self.cfg["control"]},
                "emulated": bool(self.cfg.get("pad_file")) and self.cfg["perception"] == "device" and not self.cfg.get("orin_host"),
                "device_tier": ("real Orin: YOLO11m TensorRT FP16 detector service, tracking/planning/control on flash CPU" if self.cfg.get("orin_host") else None),
                "emulation_note": "device perception: YOLO inference time padded to Orin YOLO11m server-time samples (placeholder)"
                if self.cfg.get("pad_file") else None,
                "carla_gpu": self._carla_gpu(),
                "carla_server": self.client.get_server_version(), "carla_client": self.client.get_client_version(),
                "carla_flags": "-RenderOffScreen -quality-level=Epic -ResX=1280 -ResY=720 -benchmark -fps=20 -nosound",
                "versions": {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                             "numpy": numpy.__version__},
                "host": platform.node(), "ego_extent": self.ego_extent, "leader_extent": self.leader_extent, "sim_stats": getattr(self, "sim_stats", None), "network_delay": "none (localhost)"}
        json.dump(meta, open(os.path.join(self.out, "run_meta.json"), "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = expand(json.load(open(a.config)))
    run = Run(cfg)
    run.execute()
    if run.error:
        print("RUN ERROR:", run.error)
        sys.exit(2)


if __name__ == "__main__":
    main()
