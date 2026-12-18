"""Detector-only service for the Class C device tier, run NATIVELY on the Jetson AGX Orin.

YOLO11m TensorRT FP16 engine (built by runners/orin/build_engine.py). Receives a JPEG frame, decodes it,
runs the same predict call as the Ch3 detector (classes 1,2,3,5,6,7, conf 0.1), returns the vehicle boxes.
Tracking, planning and control for device placements stay in the flash device-side process.
Wire format: 4-byte big-endian length + pickle (protocol 2; the Orin runs Python 3.10, flash 3.8).
Self-contained on purpose: only numpy, cv2 and ultralytics are needed on the Orin.
"""
import argparse
import os
import pickle
import socket
import struct
import time

import cv2
import numpy as np

VEHICLE = {"car", "bus", "truck", "motorcycle", "bicycle"}   # ch3 VEHICLE_LABELS superset is filtered again on flash


def recv_exact(c, n):
    b = b""
    while len(b) < n:
        d = c.recv(n - len(b))
        if not d:
            return None
        b += d
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=10510)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640])   # H W for a rectangular static engine
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--ready-file", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights, task="segment" if "seg" in os.path.basename(a.weights) else "detect")
    dummy = np.full((512, 960, 3), 114, np.uint8)
    for _ in range(a.warmup):
        model.predict(source=dummy, conf=0.1, imgsz=(a.imgsz if len(a.imgsz) > 1 else a.imgsz[0]), verbose=False)
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((a.host, a.port))
    s.listen(4)
    if a.ready_file:
        open(a.ready_file, "w").write("ready\n")
    print("READY orin det", flush=True)
    while True:
        c, _ = s.accept()
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                h = recv_exact(c, 4)
                if h is None:
                    break
                body = recv_exact(c, struct.unpack(">I", h)[0])
                t_recv = time.time()
                req = pickle.loads(body)
                if req.get("quit"):
                    c.close()
                    s.close()
                    return
                t0 = time.time()
                frame = cv2.imdecode(np.frombuffer(req["jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR)   # BGR
                t1 = time.time()
                res = model.predict(source=frame[:, :, ::-1], conf=0.1, imgsz=(a.imgsz if len(a.imgsz) > 1 else a.imgsz[0]), verbose=False, classes=[1, 2, 3, 5, 6, 7])
                t2 = time.time()
                dets = []
                for r in res:
                    for b in r.boxes:
                        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
                        dets.append((r.names[int(b.cls[0])], float(b.conf[0]), x1, y1, x2, y2))
                t_rep = time.time()
                out = pickle.dumps({"dets": dets, "id": req.get("id"), "decode_ms": (t1 - t0) * 1000,
                                    "infer_ms": (t2 - t1) * 1000, "post_ms": (t_rep - t2) * 1000,
                                    "orin_ms": (t_rep - t_recv) * 1000}, protocol=2)
                c.sendall(struct.pack(">I", len(out)) + out)
        except (ConnectionError, OSError):
            pass
        finally:
            c.close()


if __name__ == "__main__":
    main()
