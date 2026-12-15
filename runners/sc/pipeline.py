"""Server-side Class C pipeline, split into the perception and control stages.

The stage order and every call mirror Ch3 local_server.py / cloud_server.py:
detector -> tracker -> location history (depth) -> linear prediction -> planner (perception side),
controller (control side).
"""
import os
import pickle
import time
import zlib

import numpy as np

from runners.sc import paths  # noqa: F401  (sys.path)
import params
from perception.object_tracking import ObjectTracker
from perception.location_history import ObstacleLocationHistory
from objects.messages import ObstacleTrajectoriesMessage
from planning.planner import WaypointPlanner
from control.controller import Controller
from prediction.predictor import get_predictions


_POOL = None


def encode_frames(frame, depth, encoding, quality=90):
    """Client side. zlib = Ch3 (raw RGB uint8 + raw float32 depth). jpeg = JPEG(quality) RGB + 16-bit PNG depth
    (normalised depth * 65535, 1.5 cm resolution at the 1000 m far plane, lossless PNG, compression level 1)."""
    if encoding == 'zlib':
        return zlib.compress(frame), zlib.compress(depth)
    import cv2
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=1)

    def _depth():
        d16 = np.clip(np.rint(depth * 65535.0), 0, 65535).astype(np.uint16)
        return cv2.imencode('.png', d16, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
    fut = _POOL.submit(_depth)   # cv2 releases the GIL: RGB JPEG and depth PNG encode in parallel
    jb = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    return jb, fut.result()


def decode_sensor(msg):
    """Server side inverse (cloud_server.py did zlib decoding; local_server.py lacked it)."""
    t0 = time.time()
    if getattr(msg, 'encoding', 'zlib') == 'zlib':
        msg.frame.frame = np.reshape(np.frombuffer(zlib.decompress(msg.frame.frame), dtype=np.uint8),
                                     (params.camera_image_height, params.camera_image_width, 3))
        msg.depth_frame.frame = np.reshape(np.frombuffer(zlib.decompress(msg.depth_frame.frame), dtype='float32'),
                                           (params.camera_image_height, params.camera_image_width))
    else:
        import cv2
        msg.frame_jpeg = msg.frame.frame
        msg.frame.frame = cv2.imdecode(np.frombuffer(msg.frame.frame, dtype=np.uint8), cv2.IMREAD_COLOR)
        d16 = cv2.imdecode(np.frombuffer(msg.depth_frame.frame, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        msg.depth_frame.frame = (d16.astype(np.float32) / 65535.0)
    msg.decode_ms = (time.time() - t0) * 1000
    return msg


class OrinDetector:
    """Remote YOLO11m TensorRT detector on the Orin (runners/sc/orin_det_server.py). Same obstacle logic as the Ch3
    ObjectDetector._run_yolo_model (label of the last box, coordinates of box 0), so only the detector backend differs.
    Optional network delay (traced one-way, up before the send, down after the reply) is applied on this link."""

    def __init__(self, host, port, trace=None, dlog=None, save_dir=None, drop=None):
        self.drop, self.t_first = drop, None   # drop = (start_s, duration_s) relative to the first frame: detections discarded (injection test)
        import socket
        self.save_dir = save_dir
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        self.sock = socket.create_connection((host, port), timeout=30)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.trace, self.dlog, self.n, self._uid = trace, dlog, 0, 0
        self.last = {}

    def get_obstacles(self, timestamp, frame, jpeg, sim_time=None):
        import struct
        from objects.objects import BoundingBox2D, Obstacle, VEHICLE_LABELS
        up = down = 0.0
        if self.trace is not None and self.trace.vals is not None:
            up, i = self.trace.next("up")
            if self.dlog:
                self.dlog.write(self.n, "orin_up", time.time(), up, i)
            time.sleep(up / 1000.0)
        if self.save_dir:
            open(os.path.join(self.save_dir, "%05d.jpg" % self.n), "wb").write(jpeg)
        t0 = time.time()
        body = pickle.dumps({"jpeg": jpeg, "id": self.n}, protocol=2)
        self.sock.sendall(struct.pack(">I", len(body)) + body)
        h = b""
        while len(h) < 4:
            h += self.sock.recv(4 - len(h))
        n = struct.unpack(">I", h)[0]
        buf = b""
        while len(buf) < n:
            buf += self.sock.recv(min(1 << 20, n - len(buf)))
        rep = pickle.loads(buf)
        rtt = (time.time() - t0) * 1000
        if self.trace is not None and self.trace.vals is not None:
            down, i = self.trace.next("down")
            if self.dlog:
                self.dlog.write(self.n, "orin_down", time.time(), down, i)
            time.sleep(down / 1000.0)
        self.n += 1
        self.last = {"orin_rtt_ms": rtt, "orin_infer_ms": rep["infer_ms"], "orin_decode_ms": rep["decode_ms"],
                     "orin_server_ms": rep["orin_ms"], "orin_net_up_ms": up, "orin_net_down_ms": down}
        dets = rep["dets"]
        self.last['drop_injected'] = 0
        if self.drop and sim_time is not None:
            if self.t_first is None:
                self.t_first = sim_time
            if self.drop[0] <= sim_time - self.t_first < self.drop[0] + self.drop[1]:
                dets = []
                self.last['drop_injected'] = 1
        obstacles = []
        if dets:
            label = dets[-1][0]
            if label in VEHICLE_LABELS:
                _, conf, x1, y1, x2, y2 = dets[0]
                obstacles.append(Obstacle(bounding_box=BoundingBox2D(x1, x2, y1, y2), confidence=conf, label=label, id=self._uid))
                self._uid += 1
        return timestamp, obstacles


class PerceptionStage:
    def __init__(self, pad_samples=None, pad_rng=None, orin=None):
        self.orin = orin
        if orin is not None:
            self.detector = None
        else:
            from detection.object_detection import ObjectDetector
            self.detector = ObjectDetector()
        self.tracker = ObjectTracker()
        self.history = ObstacleLocationHistory()
        self.planner = WaypointPlanner(None)
        self.pad_samples = pad_samples
        self.pad_rng = pad_rng

    def run(self, msg):
        """msg: decoded SensorMessage. Returns (waypoints_or_None, info dict)."""
        info = {'decode_ms': getattr(msg, 'decode_ms', 0.0), 'sim_time': getattr(msg, 'sim_time', None)}
        timestamp = msg.timestamp
        t0 = time.time()
        td = time.time()
        if self.orin is not None:
            (timestamp, obstacles) = self.orin.get_obstacles(timestamp, msg.frame, msg.frame_jpeg, getattr(msg, 'sim_time', None))
            info.update(self.orin.last)
        else:
            (timestamp, obstacles, detector_runtime) = self.detector.get_obstacles(timestamp, msg.frame)
        info['infer_raw_ms'] = (time.time() - td) * 1000
        info['pad_target_ms'] = 0.0
        if self.pad_samples:
            target = self.pad_rng.choice(self.pad_samples)
            info['pad_target_ms'] = target
            rest = target - info['infer_raw_ms']
            if rest > 0:
                time.sleep(rest / 1000.0)
        info['infer_ms'] = (time.time() - td) * 1000
        info['detections'] = [(o.label, float(o.confidence), float(o.bounding_box_2D.x_min), float(o.bounding_box_2D.y_min),
                               float(o.bounding_box_2D.x_max), float(o.bounding_box_2D.y_max)) for o in obstacles]
        (timestamp, tracked, tracker_runtime) = self.tracker.get_tracked_obstacles(timestamp, msg.frame, obstacles)
        info['tracker_ms'] = tracker_runtime
        info['tracks'] = [(o.id, float(o.bounding_box_2D.x_min), float(o.bounding_box_2D.y_min),
                           float(o.bounding_box_2D.x_max), float(o.bounding_box_2D.y_max)) for o in tracked]
        trajectories, predictions, waypoints = [], [], None
        info['perceived_distance'] = None
        if len(tracked) > 0:
            (timestamp, trajectories) = self.history.get_location_history(timestamp, msg.pose, msg.depth_frame, tracked)
            if trajectories:
                loc = trajectories[0].obstacle.transform.location
                info['perceived_distance'] = float(msg.pose.transform.location.distance(loc))
                info['perceived_xyz'] = (float(loc.x), float(loc.y), float(loc.z))
                info['perceived_gap'] = info['perceived_distance'] - params.ego_half_length
        if len(trajectories) > 0:
            (predictions, _) = get_predictions(ObstacleTrajectoriesMessage(trajectories))
        if len(predictions) > 0:
            (waypoints, planner_runtime) = self.planner.get_waypoints(timestamp, msg.pose, predictions)
            info['planner_ms'] = planner_runtime
        info['n_dets'] = len(obstacles)
        info['n_tracks'] = len(tracked)
        info['perception_ms'] = (time.time() - t0) * 1000
        return waypoints, info


class ControlStage:
    def __init__(self):
        self.controller = Controller()
        self.pid_output = None
        self.v_ref = None
        self.v_lead_est = None

    def run(self, timestamp, pose, waypoints, gap_info=None):
        t0 = time.time()
        (steer, throttle, brake, runtime) = self.controller.get_control_instructions(timestamp, pose, waypoints, gap_info)
        self.pid_output = self.controller.last_pid_output
        self.v_ref = self.controller.v_ref
        self.v_lead_est = getattr(self.controller, 'v_lead_est', None) if self.v_ref is not None else None
        return steer, throttle, brake, (time.time() - t0) * 1000
