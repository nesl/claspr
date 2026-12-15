"""Device and cloud server processes (Ch3 local_server.py / cloud_server.py).

Topology as in Ch3: the simulator client connects to the device server; when perception or
control is placed on the cloud, the device server forwards to the cloud server. Wire format is
a 4-byte big-endian length prefix + pickle (frames inside are zlib-compressed by the client).
Both processes run on flash here. 'device' perception pads the YOLO inference time to samples
of the Orin latency file (emulation); the cloud is unpadded; no network delay is injected.
"""
import argparse
import os
import pickle
import random
import socket
import sys
import time

from runners.sc import paths  # noqa: F401
from runners.sc.pipeline import PerceptionStage, ControlStage, decode_sensor
from objects.messages import ControlMessage, PlannerMessage
from utils.service import send_msg, recv_msg
from collections import deque


def load_samples(path):
    with open(path) as f:
        return [float(x) for x in f.read().split()]


def mk_control(steer, throttle, brake, ts, info):
    m = ControlMessage(steer=steer, throttle=throttle, brake=brake, hand_brake=False, reverse=False, timestamp=ts)
    m.info = info
    return m


def listen(port):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen(10)
    return s


def serve_cloud(a):
    ploc, cloc = a.perception_loc, a.control_loc
    perc = PerceptionStage() if ploc == 'cloud' else None
    ctrl = ControlStage()
    srv = listen(a.port)
    print("READY cloud", flush=True)
    conn, _ = srv.accept()
    while True:
        raw = recv_msg(conn)
        if raw is None:
            break
        t_recv = time.time()
        m = pickle.loads(raw)
        if ploc == 'cloud':
            msg = decode_sensor(m)
            waypoints, info = perc.run(msg)
            info['cloud_recv_t'] = t_recv
            if cloc == 'cloud':
                steer, throttle, brake, c_ms = ctrl.run(msg.timestamp, msg.pose, waypoints)
                info['control_ms'] = c_ms
                info['pid_output'] = ctrl.pid_output
                info['cloud_reply_t'] = time.time()
                send_msg(conn, pickle.dumps(mk_control(steer, throttle, brake, msg.timestamp, info)))
            else:
                pm = PlannerMessage(timestamp=msg.timestamp, pose=msg.pose, waypoints=waypoints)
                pm.info = info
                info['cloud_reply_t'] = time.time()
                send_msg(conn, pickle.dumps(pm))
        else:  # perception on device, control on cloud: m is a PlannerMessage
            if m is not None and m.waypoints is not None and len(m.waypoints.waypoints) > 10:
                m.waypoints.waypoints = deque([m.waypoints.waypoints[i] for i in range(0, 10, 1)])
            steer, throttle, brake, c_ms = ctrl.run(m.timestamp, m.pose, m.waypoints)
            info = {'control_ms': c_ms, 'pid_output': ctrl.pid_output, 'cloud_recv_t': t_recv, 'cloud_reply_t': time.time()}
            send_msg(conn, pickle.dumps(mk_control(steer, throttle, brake, m.timestamp, info)))


def serve_device(a):
    ploc, cloc = a.perception_loc, a.control_loc
    samples = load_samples(a.pad_file) if (a.pad_file and ploc == 'local') else None
    perc = PerceptionStage(samples, random.Random(a.pad_seed)) if ploc == 'local' else None
    ctrl = ControlStage() if cloc == 'local' else None
    cloud = None
    if ploc == 'cloud' or cloc == 'cloud':
        cloud = socket.socket()
        for _ in range(600):
            try:
                cloud.connect(("127.0.0.1", a.cloud_port))
                break
            except ConnectionRefusedError:
                time.sleep(0.5)
        else:
            raise RuntimeError("cloud server not reachable")
    srv = listen(a.port)
    print("READY device", flush=True)
    conn, _ = srv.accept()
    while True:
        raw = recv_msg(conn)
        if raw is None:
            break
        t_recv = time.time()
        if ploc == 'cloud':
            send_msg(cloud, raw)
            reply = pickle.loads(recv_msg(cloud))
            if cloc == 'cloud':
                info = reply.info
                out = mk_control(reply.steer, reply.throttle, reply.brake, 0, info)
            else:
                steer, throttle, brake, c_ms = ctrl.run(reply.timestamp, reply.pose, reply.waypoints)
                info = reply.info
                info['control_ms'] = c_ms
                info['pid_output'] = ctrl.pid_output
                out = mk_control(steer, throttle, brake, reply.timestamp, info)
        else:
            msg = decode_sensor(pickle.loads(raw))
            waypoints, info = perc.run(msg)
            if cloc == 'local':
                steer, throttle, brake, c_ms = ctrl.run(msg.timestamp, msg.pose, waypoints)
                info['control_ms'] = c_ms
                info['pid_output'] = ctrl.pid_output
                out = mk_control(steer, throttle, brake, msg.timestamp, info)
            else:
                pm = PlannerMessage(pose=msg.pose, waypoints=waypoints, timestamp=msg.timestamp)
                send_msg(cloud, pickle.dumps(pm))
                reply = pickle.loads(recv_msg(cloud))
                info.update(reply.info)
                out = mk_control(reply.steer, reply.throttle, reply.brake, msg.timestamp, info)
        info['dev_recv_t'] = t_recv
        info['dev_reply_t'] = time.time()
        send_msg(conn, pickle.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["device", "cloud"], required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--cloud-port", type=int, default=0)
    ap.add_argument("--perception-loc", choices=["local", "cloud"], required=True)
    ap.add_argument("--control-loc", choices=["local", "cloud"], required=True)
    ap.add_argument("--pad-file", default=None)
    ap.add_argument("--pad-seed", type=int, default=0)
    a = ap.parse_args()
    (serve_device if a.role == "device" else serve_cloud)(a)


if __name__ == "__main__":
    main()
