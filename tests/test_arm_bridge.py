"""The arm bridge over loopback: ArmProxy (CARLA side) against arm_server (model side), with real fm_loop arms around fake detectors."""
import ast
import os
import socket
import threading
import time

import numpy as np
import pytest

from runners import arm_proxy, arm_server, fm_loop

LANE = [(300, 600), (500, 600), (450, 300), (350, 300)]


def det(cls, box, conf=0.9):
    return {"cls": cls, "conf": conf, "box": box}


@pytest.fixture
def server():
    state = {"detector": lambda frame: [], "seen": []}

    def factory(name):
        return fm_loop.make_arm(name, detector=lambda frame: state["detector"](frame))
    ready = threading.Event()
    threading.Thread(target=arm_server.serve, args=(factory, "127.0.0.1", 0, ready), daemon=True).start()
    assert ready.wait(5)
    state["port"] = ready.port
    return state


def wait_for(proxy, n, timeout=3.0):
    out, end = [], time.time() + timeout
    while len(out) < n and time.time() < end:
        out += proxy.poll(0.0); time.sleep(0.005)
    return out


FRAME = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)


def test_the_wire_roundtrips_a_header_a_payload_and_sets():
    a, b = socket.socketpair()
    arm_proxy.send_message(a, {"op": "x", "s": {"b", "a"}, "p": [1.5, None]}, b"\x00\x01\x02")
    header, payload = arm_proxy.recv_message(b)
    assert header == {"op": "x", "s": ["a", "b"], "p": [1.5, None]} and payload == b"\x00\x01\x02"
    a.close()
    assert arm_proxy.recv_message(b) is None


def test_the_proxy_module_is_standard_library_only():
    tree = ast.parse(open(os.path.join(os.path.dirname(arm_proxy.__file__), "arm_proxy.py")).read())
    names = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names <= {"json", "queue", "socket", "struct", "threading", "time"}


def test_frames_arrive_intact_and_time_dependent_scene_values_are_evaluated_per_frame(server):
    server["detector"] = lambda frame: server["seen"].append(frame.copy()) or []
    proxy = arm_proxy.ArmProxy("det", port=server["port"])
    scene = {"lane": LANE, "light": lambda t: "red" if t >= 2.0 else "green"}
    proxy.reset({"pilot": "B2", "actions": ["GO", "SLOW", "BRAKE"], "scene": scene}, 1, "stop")
    proxy.on_frame("front", 1.0, FRAME); first = wait_for(proxy, 1)
    proxy.on_frame("front", 2.0, FRAME); second = wait_for(proxy, 1)
    proxy.close()
    assert [first[0]["action"], second[0]["action"]] == ["GO", "BRAKE"] and first[0]["t_capture"] == 1.0
    assert np.array_equal(server["seen"][0], FRAME) and server["seen"][0].shape == (6, 8, 3)
    assert set(first[0]["bridge"]) == {"in_ms", "callback_ms", "n_callbacks", "out_ms"} and first[0]["bridge"]["n_callbacks"] == 0


def test_box_functions_are_called_back_over_the_socket_and_logged_apart_from_the_arm_time(server):
    server["detector"] = lambda frame: [det("person", (50, 300, 80, 400))]
    calls = []
    proxy = arm_proxy.ArmProxy("det", port=server["port"])

    def edge_dist_m(box, t):
        calls.append((box, t, threading.current_thread().name)); time.sleep(0.02)
        return 0.5
    proxy.reset({"pilot": "A2", "actions": ["CLEAR", "WARN"], "scene": {"edge_dist_m": edge_dist_m, "lane": LANE}}, 1, "step_out")
    proxy.on_frame("pole", 4.0, FRAME)
    out = wait_for(proxy, 1); proxy.close()
    assert out[0]["action"] == "WARN" and calls[0][0] == [50, 300, 80, 400] and calls[0][1] == 4.0
    bridge = out[0]["bridge"]
    assert bridge["n_callbacks"] == 1 and 20.0 <= bridge["callback_ms"] <= (out[0]["t_output"] - out[0]["t_input"]) * 1000.0 + 1.0


def test_the_oracle_of_a_human_arm_is_called_back(server):
    server["detector"] = lambda frame: [det("person", (50, 300, 80, 400))]
    proxy = arm_proxy.ArmProxy("det_human0", port=server["port"])
    scene = {"lane": LANE, "light": "green", "stop_line_dist_m": lambda box, t: 3.0}
    proxy.reset({"pilot": "B2", "actions": ["GO", "SLOW", "BRAKE"], "scene": scene, "oracle": lambda t: "SLOW" if t < 9 else "BRAKE"}, 1, "wave")
    proxy.on_frame("front", 3.0, FRAME); first = wait_for(proxy, 1)
    proxy.close()
    assert first[0]["action"] == "SLOW" and first[0]["note"] == "oracle" and first[0]["bridge"]["n_callbacks"] >= 1


def test_a_busy_model_skips_frames_and_the_count_covers_both_sides(server):
    gate = threading.Event()
    server["detector"] = lambda frame: gate.wait(3.0) and []
    proxy = arm_proxy.ArmProxy("det", port=server["port"])
    proxy.reset({"pilot": "B3", "actions": ["GO", "SLOW", "BRAKE"], "scene": {"lane": LANE}}, 1, "x")
    for i in range(30):
        proxy.on_frame("front", float(i), FRAME); time.sleep(0.002)
    time.sleep(0.1); gate.set()
    out = wait_for(proxy, 2); time.sleep(0.2); out += proxy.poll(0.0); proxy.close()
    assert len(out) < 30 and out[-1]["skipped"] + len(out) == 30 and out[-1]["t_capture"] == 29.0


def test_an_unknown_arm_or_a_failing_callback_is_reported_to_the_client(server):
    proxy = arm_proxy.ArmProxy("nope", port=server["port"])
    proxy.reset({"pilot": "B2", "actions": [], "scene": {}}, 1, "x")
    time.sleep(0.3)
    with pytest.raises(RuntimeError, match="unknown arm"):
        proxy.poll(0.0)
    proxy.close()
    server["detector"] = lambda frame: [det("person", (50, 300, 80, 400))]
    proxy = arm_proxy.ArmProxy("det", port=server["port"])

    def broken(box, t):
        raise ValueError("no ego pose at t")
    proxy.reset({"pilot": "A2", "actions": ["CLEAR", "WARN"], "scene": {"edge_dist_m": broken, "lane": LANE}}, 1, "x")
    proxy.on_frame("pole", 1.0, FRAME); time.sleep(0.5)
    with pytest.raises(RuntimeError, match="no ego pose"):
        proxy.poll(0.0)
    proxy.close()
