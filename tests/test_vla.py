"""CPU unit tests of the SimLingo VLA track: controller, route targets, link plumbing with a fake server, metrics."""
import socket
import threading
import time

import numpy as np

from runners.framing import pack, recv_msg, send_msg, unpack
from runners.simlingo import vla_core as vc


def _plan(speed, n=20, curve=0.0):
    t = np.arange(1, n + 1) * 0.25
    speed_wps = np.stack([speed * t, np.zeros(n)], 1)
    route = np.stack([np.arange(1, n + 1) * 1.0, curve * (np.arange(1, n + 1) ** 2)], 1)
    return route, speed_wps


def test_desired_speed_from_speed_wps():
    c = vc.Controller()
    _, sw = _plan(10.0)
    assert abs(c.desired_speed(sw) - 10.0) < 1e-6      # |wp[0]-wp[2]| * 2 over 0.5 s


def test_brake_when_desired_speed_low_or_overspeed():
    c = vc.Controller()
    r, sw = _plan(0.0)
    assert c.step(r, 5.0, sw)[2] == 1.0
    r, sw = _plan(5.0)
    assert c.step(r, 8.0, sw)[2] == 1.0                 # speed / desired > 1.1
    steer, thr, br, d = vc.Controller().step(r, 3.0, sw)
    assert br == 0.0 and thr > 0.0


def test_steer_sign_and_range():
    r, sw = _plan(8.0, curve=0.02)
    c = vc.Controller()
    s_pos = c.step(r, 8.0, sw)[0]
    r, sw = _plan(8.0, curve=-0.02)
    s_neg = vc.Controller().step(r, 8.0, sw)[0]
    assert s_pos > 0 > s_neg and -1 <= s_neg and s_pos <= 1
    r0, sw0 = _plan(8.0)
    assert vc.Controller().step(r0, 8.0, sw0)[0] == 0.0


def test_stuck_creep():
    c = vc.Controller({"stuck_threshold": 3, "creep_duration": 2})
    r, sw = _plan(0.0)
    outs = [c.step(r, 0.0, sw) for _ in range(6)]
    assert outs[-1][1] >= 0.4 and outs[-1][2] == 0.0


def test_ego_points_straight_road_all_headings():
    route = np.stack([np.full(300, 10.0), -np.arange(300, dtype=float)], 1)       # heading -y (SB)
    rt = vc.RouteTargets(route, 30, 40)
    p = rt.ego_points(np.array([10.0, -5.0]), np.radians(-90.0))
    assert abs(p[0, 0] - 30) < 1.0 and abs(p[0, 1]) < 1e-3 and abs(p[1, 0] - 40) < 1.0
    rt = vc.RouteTargets(np.stack([np.arange(300, dtype=float), np.full(300, 3.0)], 1), 30, 40)
    p = rt.ego_points(np.array([5.0, 3.5]), 0.0)
    assert abs(p[0, 0] - 30) < 1.0 and abs(abs(p[0, 1]) - 0.5) < 1e-3          # lateral offset appears on ego y


def test_route_idx_monotonic():
    rt = vc.RouteTargets(np.stack([np.arange(500, dtype=float), np.zeros(500)], 1))
    last = 0
    for x in range(0, 400, 7):
        i = rt.nearest(np.array([float(x), 0.0]))
        assert i >= last
        last = i


def test_prompt_matches_agent_action_prompt():
    assert vc.prompt_text(8.54) == "Current speed: 8.5 m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. Predict the waypoints."
    assert vc.prompt_text(3.5, True).endswith("What should the ego do next?")


def test_camera_and_crop():
    K = vc.camera_intrinsics(1024, 512, 110)
    assert abs(K[0, 0] - 1024 / (2 * np.tan(np.radians(55)))) < 1e-3 and K[0, 2] == 512
    assert vc.camera_extrinsics()[2, 3] == 2.0 and vc.camera_extrinsics()[0, 3] == -1.5
    assert vc.crop_rows(512) == 359


def test_first_sustained_brake():
    t = [i * 0.05 for i in range(40)]
    b = [0.0] * 10 + [1.0] * 3 + [0.0] * 5 + [1.0] * 20 + [0.0] * 2
    assert abs(vc.first_sustained_brake(t, b, 0.3) - t[18]) < 1e-9
    assert vc.first_sustained_brake(t, [0.0] * 40) is None


def test_sc_metrics():
    rows = [{"bumper_gap": 20 + 0.0 * i, "ego_speed": 3.0, "tgt_speed": 2.0} for i in range(10)]
    m = vc.sc_metrics(rows, 15.0, 1.5)
    assert abs(m["gap_err_rms"] - (20 - 19.5)) < 1e-9 and m["collision"] == 0 and abs(m["ttc_min"] - 20.0) < 1e-9
    rows[3]["bumper_gap"] = -0.5
    assert vc.sc_metrics(rows)["collision"] == 1


def test_link_with_fake_server_persistent_threads(tmp_path):
    from runners.simlingo.client_vla import VLALink
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    seen = []

    def serve():
        conn, _ = srv.accept()
        while True:
            m = recv_msg(conn)
            if m is None:
                return
            msg = unpack(m)
            seen.append(msg)
            time.sleep(0.02)
            r, sw = _plan(6.0)
            send_msg(conn, pack({"ack": msg["frame_id"], "frame_id": msg["frame_id"], "route": r, "speed_wps": sw, "language": None,
                                 "server_processing_time": 0.02, "timings": {"prep_ms": 1.0, "model_ms": 15.0}}))
    threading.Thread(target=serve, daemon=True).start()
    L = VLALink()
    L.link_init("127.0.0.1", port, "jpeg", None, str(tmp_path), lambda xy, yaw: np.zeros((2, 2), np.float32))
    L.connect()
    n_threads = threading.active_count()
    img = np.full((512, 1024, 3), 90, np.uint8)
    for i in range(30):
        L.submit_frame(img, time.time(), i * 0.05, (0.0, 0.0), 0.0, 5.0, cap_idx=i)
        time.sleep(0.01)
        p = L.current_plan()
        if p is not None:
            L.use_plan(p, time.time())
    time.sleep(0.3)
    assert L.plans_received >= 3 and L.frame_counter == L.plans_received or L.frame_counter == L.plans_received + 1
    assert L.frames_dropped > 0                       # latest_only: frames captured while one is in flight are dropped
    assert threading.active_count() <= n_threads + 1  # no thread per plan
    assert unpack(pack({"x": 1}))["x"] == 1 and seen[0]["speed"] == 5.0 and seen[0]["rgb_frame"].shape == (512, 1024, 3)
    L.write_logs()
    L.close_link()
    assert (tmp_path / "frames.csv").exists()


def test_reproject_identity_and_shift():
    w = np.array([[5.0, 0.0], [10.0, 1.0]])
    assert np.allclose(vc.reproject(w, (0, 0), 0.3, (0, 0), 0.3), w)
    # ego moved 2 m forward along its heading: points come 2 m closer
    r = vc.reproject(w, (0.0, 0.0), 0.0, (2.0, 0.0), 0.0)
    assert np.allclose(r, [[3.0, 0.0], [8.0, 1.0]])
