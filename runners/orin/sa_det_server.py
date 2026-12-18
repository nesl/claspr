"""Class A device-tier detector on the Orin: receives a JPEG frame, returns car detections. One run per connection, then back to accept().
Same predict settings as runners/sa/server.py (car class only, conf 0.001 NMS floor, imgsz from SA.yaml, half for .engine); the 0.3
threshold is applied here. Depth, back-projection and the speed window stay on flash (runners/orin/sa_proxy.py).
  python -m runners.orin.sa_det_server --weights ~/claspr/models/yolo11n_fp16_orin_640.engine --port 10530 --state ~/claspr/state/sa_device"""
import argparse, os, socket, time
import numpy as np
import yaml
from runners.framing import pack, recv_msg, send_msg, unpack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--scenario", default=os.path.expanduser("~/claspr/repo/configs/scenarios/SA.yaml"))
    ap.add_argument("--port", type=int, default=10530); ap.add_argument("--state", required=True); ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--tegra", type=int, default=1)
    a = ap.parse_args()
    import subprocess
    from ultralytics import YOLO
    scn = yaml.safe_load(open(a.scenario)); det = scn["detector"]
    model = YOLO(a.weights, task="segment" if "seg" in os.path.basename(a.weights) else "detect")
    kw = dict(verbose=False, conf=0.001, classes=[det["car_class_id"]], imgsz=det["imgsz"])
    if a.weights.endswith(".engine"):
        kw["half"] = True
    dummy = np.full((scn["camera"]["height"], scn["camera"]["width"], 3), 114, np.uint8)
    for _ in range(a.warmup):
        model.predict(dummy, **kw)
    os.makedirs(a.state, exist_ok=True)
    sock = socket.socket(); sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); sock.bind(("0.0.0.0", a.port)); sock.listen(1)
    open(os.path.join(a.state, "ready"), "w").write("ready\n")
    n = 0
    while True:
        conn, _ = sock.accept(); conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        n += 1; run = os.path.join(a.state, "run_%04d" % n); os.makedirs(run, exist_ok=True)
        open(os.path.join(a.state, "current_run"), "w").write(run + "\n")
        tg = subprocess.Popen(["timeout", "-s", "KILL", "1800", "tegrastats", "--interval", "200", "--logfile", os.path.join(run, "server.tegra")],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True) if a.tegra else None
        log = open(os.path.join(run, "orin_frames.csv"), "w"); log.write("frame_id,t_recv,t_reply,decode_ms,infer_ms,total_ms,n_car\n")
        try:
            while True:
                data = recv_msg(conn)
                if data is None:
                    break
                t_recv = time.time(); msg = unpack(data); t1 = time.time()
                res = model.predict(msg["rgb_frame"], **kw)   # the proxy sends the BGR array; JPEG round trip returns the same channel order
                t2 = time.time()
                dets = []
                for b in res[0].boxes:
                    c = float(b.conf[0])
                    if c < det["conf"]:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
                    dets.append({"conf": c, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
                t3 = time.time()
                log.write("%d,%.6f,%.6f,%.3f,%.3f,%.3f,%d\n" % (msg["frame_id"], t_recv, t3, (t1 - t_recv) * 1e3, (t2 - t1) * 1e3, (t3 - t_recv) * 1e3, len(dets))); log.flush()
                send_msg(conn, pack({"frame_id": msg["frame_id"], "dets": dets, "decode_ms": (t1 - t_recv) * 1e3, "infer_ms": (t2 - t1) * 1e3,
                                     "server_total_ms": (t3 - t_recv) * 1e3}))
        except Exception:
            import traceback; open(os.path.join(run, "error.log"), "w").write(traceback.format_exc())
        finally:
            log.close(); conn.close()
            if tg is not None:
                import signal
                try:
                    os.killpg(os.getpgid(tg.pid), signal.SIGKILL)
                except Exception:
                    pass


if __name__ == "__main__":
    main()
