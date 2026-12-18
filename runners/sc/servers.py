"""Device and cloud server processes (Ch3 local_server.py / cloud_server.py).

Topology as in Ch3: the simulator client connects to the device server; when perception or
control is placed on the cloud, the device server forwards to the cloud server. Wire format is
a 4-byte big-endian length prefix + pickle (frames inside are zlib-compressed by the client).
Both processes run on flash here. 'device' perception pads the YOLO inference time to samples
of the Orin latency file (emulation); the cloud is unpadded; no network delay is injected.
"""
import argparse
import pickle
import random
import socket
import time

from collections import deque

from runners.sc import paths  # noqa: F401


def load_pipeline():
    """Import the Ch3 pipeline (it needs pandas, cv2, torch ...) when a server starts, so ``--help`` works without them."""
    global PerceptionStage, ControlStage, decode_sensor, ControlMessage, PlannerMessage, send_msg, recv_msg
    from runners.sc.pipeline import PerceptionStage, ControlStage, decode_sensor
    from objects.messages import ControlMessage, PlannerMessage
    from utils.service import send_msg, recv_msg


def load_samples(path):
    with open(path) as f:
        return [float(x) for x in f.read().split()]


def gap_of(info):
    return {'gap': info.get('perceived_gap'), 'sim_time': info.get('sim_time')}


def mk_control(steer, throttle, brake, ts, info):
    m = ControlMessage(steer=steer, throttle=throttle, brake=brake, hand_brake=False, reverse=False, timestamp=ts)
    m.info = info
    return m


def listen(port, host="127.0.0.1"):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    s.listen(10)
    return s


def serve_cloud(a):
    ploc, cloc = a.perception_loc, a.control_loc
    perc = PerceptionStage() if ploc == 'cloud' else None
    ctrl = ControlStage()
    srv = listen(a.port, a.bind)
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
                steer, throttle, brake, c_ms = ctrl.run(msg.timestamp, msg.pose, waypoints, gap_of(info))
                info['control_ms'] = c_ms
                info['pid_output'] = ctrl.pid_output
                info['v_ref'] = ctrl.v_ref
                info['v_lead_est'] = ctrl.v_lead_est
                info['cloud_reply_t'] = time.time()
                send_msg(conn, pickle.dumps(mk_control(steer, throttle, brake, msg.timestamp, info)))
            else:
                pm = PlannerMessage(timestamp=msg.timestamp, pose=msg.pose, waypoints=waypoints)
                pm.info = info
                pm.gap_info = gap_of(info)
                info['cloud_reply_t'] = time.time()
                send_msg(conn, pickle.dumps(pm))
        else:  # perception on device, control on cloud: m is a PlannerMessage
            if m is not None and m.waypoints is not None and len(m.waypoints.waypoints) > 10:
                m.waypoints.waypoints = deque([m.waypoints.waypoints[i] for i in range(0, 10, 1)])
            steer, throttle, brake, c_ms = ctrl.run(m.timestamp, m.pose, m.waypoints, getattr(m, 'gap_info', None))
            info = {'control_ms': c_ms, 'pid_output': ctrl.pid_output, 'v_ref': ctrl.v_ref, 'v_lead_est': ctrl.v_lead_est, 'cloud_recv_t': t_recv, 'cloud_reply_t': time.time()}
            send_msg(conn, pickle.dumps(mk_control(steer, throttle, brake, m.timestamp, info)))


def serve_device(a):
    ploc, cloc = a.perception_loc, a.control_loc
    from runners.netdelay import DelayTrace, DelayLog
    trace = DelayTrace(a.net_trace, seed=a.pad_seed) if a.net_trace else None
    dlog = DelayLog(a.delay_log) if a.delay_log else None
    samples = load_samples(a.pad_file) if (a.pad_file and ploc == 'local') else None
    orin = None
    if ploc == 'local' and a.orin_host:
        from runners.sc.pipeline import OrinDetector
        orin = OrinDetector(a.orin_host, a.orin_port, a.orin_save_dir, tuple(a.orin_drop) if a.orin_drop else None)
    perc = PerceptionStage(samples, random.Random(a.pad_seed), orin=orin) if ploc == 'local' else None
    ctrl = ControlStage() if cloc == 'local' else None
    cloud = None
    if ploc == 'cloud' or cloc == 'cloud':
        cloud = socket.socket()
        for _ in range(600):
            try:
                cloud.connect((a.cloud_host, a.cloud_port))
                break
            except ConnectionRefusedError:
                time.sleep(0.5)
        else:
            raise RuntimeError("cloud server not reachable")
    msg_n = [0]

    def cloud_exchange(blob):
        """Send to the cloud server and wait for its reply; the traced one-way delays are applied here
        (uplink before the send, downlink after the receive). Network = the device<->cloud hop."""
        up = down = 0.0
        if trace is not None and trace.vals is not None:
            up, i = trace.next("up")
            if dlog:
                dlog.write(msg_n[0], "up", time.time(), up, i)
            time.sleep(up / 1000.0)
        send_msg(cloud, blob)
        reply = pickle.loads(recv_msg(cloud))
        if trace is not None and trace.vals is not None:
            down, i = trace.next("down")
            if dlog:
                dlog.write(msg_n[0], "down", time.time(), down, i)
            time.sleep(down / 1000.0)
        msg_n[0] += 1
        cloud_exchange.last = (up, down)
        return reply
    cloud_exchange.last = (0.0, 0.0)
    srv = listen(a.port, a.bind)
    print("READY device", flush=True)
    conn, _ = srv.accept()
    while True:
        raw = recv_msg(conn)
        if raw is None:
            break
        t_recv = time.time()
        if ploc == 'cloud':
            reply = cloud_exchange(raw)
            if cloc == 'cloud':
                info = reply.info
                out = mk_control(reply.steer, reply.throttle, reply.brake, 0, info)
            else:
                steer, throttle, brake, c_ms = ctrl.run(reply.timestamp, reply.pose, reply.waypoints, getattr(reply, 'gap_info', None))
                info = reply.info
                info['control_ms'] = c_ms
                info['pid_output'] = ctrl.pid_output
                info['v_ref'] = ctrl.v_ref
                info['v_lead_est'] = ctrl.v_lead_est
                out = mk_control(steer, throttle, brake, reply.timestamp, info)
        else:
            msg = decode_sensor(pickle.loads(raw))
            waypoints, info = perc.run(msg)
            if cloc == 'local':
                steer, throttle, brake, c_ms = ctrl.run(msg.timestamp, msg.pose, waypoints, gap_of(info))
                info['control_ms'] = c_ms
                info['pid_output'] = ctrl.pid_output
                info['v_ref'] = ctrl.v_ref
                info['v_lead_est'] = ctrl.v_lead_est
                out = mk_control(steer, throttle, brake, msg.timestamp, info)
            else:
                pm = PlannerMessage(pose=msg.pose, waypoints=waypoints, timestamp=msg.timestamp)
                pm.gap_info = gap_of(info)
                reply = cloud_exchange(pickle.dumps(pm))
                info.update(reply.info)
                out = mk_control(reply.steer, reply.throttle, reply.brake, msg.timestamp, info)
        info['net_up_ms'], info['net_down_ms'] = cloud_exchange.last if (ploc == 'cloud' or cloc == 'cloud') else (0.0, 0.0)
        info['dev_recv_t'] = t_recv
        info['dev_reply_t'] = time.time()
        send_msg(conn, pickle.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["device", "cloud"], required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--cloud-port", type=int, default=0)
    ap.add_argument("--cloud-host", default="127.0.0.1")   # remote cloud server (deploy/h100)
    ap.add_argument("--bind", default="127.0.0.1")         # cloud role: listen address (0.0.0.0 on the remote host)
    ap.add_argument("--perception-loc", choices=["local", "cloud"], required=True)
    ap.add_argument("--control-loc", choices=["local", "cloud"], required=True)
    ap.add_argument("--pad-file", default=None)
    ap.add_argument("--pad-seed", type=int, default=0)
    ap.add_argument("--orin-host", default=None)
    ap.add_argument("--orin-port", type=int, default=10510)
    ap.add_argument("--orin-save-dir", default=None)
    ap.add_argument("--orin-drop", type=float, nargs=2, default=None)
    ap.add_argument("--net-trace", default=None)
    ap.add_argument("--delay-log", default=None)
    a = ap.parse_args()
    load_pipeline()
    (serve_device if a.role == "device" else serve_cloud)(a)


if __name__ == "__main__":
    main()
