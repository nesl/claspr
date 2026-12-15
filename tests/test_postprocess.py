import csv, json, os, tempfile
from analysis.postprocess import postprocess

SCN = {"obstacle": {"spawn": {"y": -122.393723}}}


def _w(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def test_postprocess_basic():
    d = tempfile.mkdtemp()
    _w(d + "/ticks.csv", ["sim_time", "wall_time", "frame_id", "ego_x", "ego_y", "ego_z", "ego_yaw", "ego_speed",
        "ego_accel", "tgt_x", "tgt_y", "tgt_z", "tgt_speed", "bumper_gap", "throttle", "steer", "brake", "frame_sent"],
       [[0.00 + 0.05 * i, 100 + 0.05 * i, -1, 0, 50 - i, 0, -90, 17, -0.1 * i, 0, -122, 0, 0, 10, 0, 0, 0, 0] for i in range(10)])
    _w(d + "/frames.csv", ["frame_id", "capture_wall", "capture_sim", "capture_x", "capture_y", "capture_z",
        "send_wall", "send_rel", "send_y", "speed_mph", "bytes", "net_delay_up_ms"],
       [[i, 100 + i * 0.09, 0, 0, 20 - i, 0, 100 + i * 0.09, i * 0.09, 20 - i, 38, 1, 0.0] for i in range(5)])
    _w(d + "/server_frames.csv", ["frame_id", "t_recv", "t_start", "t_reply", "extra_ms", "infer_ms", "pad_target_ms",
        "pad_ms", "total_ms", "hit", "consecutive", "detections"],
       [[i, 100 + i * 0.09 + 0.01, 0, 0, 13, 10, 0, 0, 25, int(i >= 2), max(0, i - 1), "[]"] for i in range(5)])
    json.dump({"brake_received": {"frame_id": 4, "rel_time": 0.5, "y": 10.0, "server_processing_time": 0.025,
                                  "t_server_reply_recv": 100.45, "wall_time": 100.5, "sim_time": 0.5},
               "stopped": {"y": -50.0}, "end": {"reason": "stopped"}}, open(d + "/client_events.json", "w"))
    s = postprocess(d, SCN)
    assert abs(s["first_detection_distance_m"] - (18 + 122.393723)) < 1e-6   # frame 2 is first of the streak
    assert s["stop_distance_m"] == -50.0 + 122.393723
    assert os.path.exists(d + "/events.json") and os.path.exists(d + "/ticks.csv")
