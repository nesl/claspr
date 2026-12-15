"""Server-side Class C pipeline, split into the perception and control stages.

The stage order and every call mirror Ch3 local_server.py / cloud_server.py:
detector -> tracker -> location history (depth) -> linear prediction -> planner (perception side),
controller (control side).
"""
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


def encode_frames(frame, depth, encoding, quality=90):
    """Client side. zlib = Ch3 (raw RGB uint8 + raw float32 depth). jpeg = JPEG(quality) RGB + 16-bit PNG depth
    (normalised depth * 65535, 1.5 cm resolution at the 1000 m far plane, lossless PNG, compression level 1)."""
    if encoding == 'zlib':
        return zlib.compress(frame), zlib.compress(depth)
    import cv2
    ok, jb = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    d16 = np.clip(np.rint(depth * 65535.0), 0, 65535).astype(np.uint16)
    ok2, pb = cv2.imencode('.png', d16, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return jb.tobytes(), pb.tobytes()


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
        msg.frame.frame = cv2.imdecode(np.frombuffer(msg.frame.frame, dtype=np.uint8), cv2.IMREAD_COLOR)
        d16 = cv2.imdecode(np.frombuffer(msg.depth_frame.frame, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        msg.depth_frame.frame = (d16.astype(np.float32) / 65535.0)
    msg.decode_ms = (time.time() - t0) * 1000
    return msg


class PerceptionStage:
    def __init__(self, pad_samples=None, pad_rng=None):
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
