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


def decode_sensor(msg):
    """Inverse of the client-side zlib compression (cloud_server.py did this; local_server.py lacked it)."""
    msg.frame.frame = np.reshape(np.frombuffer(zlib.decompress(msg.frame.frame), dtype=np.uint8),
                                 (params.camera_image_height, params.camera_image_width, 3))
    msg.depth_frame.frame = np.reshape(np.frombuffer(zlib.decompress(msg.depth_frame.frame), dtype='float32'),
                                       (params.camera_image_height, params.camera_image_width))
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
        info = {}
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

    def run(self, timestamp, pose, waypoints):
        t0 = time.time()
        (steer, throttle, brake, runtime) = self.controller.get_control_instructions(timestamp, pose, waypoints)
        self.pid_output = self.controller.last_pid_output
        return steer, throttle, brake, (time.time() - t0) * 1000
