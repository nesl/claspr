"""Remote detection service for Class C perception rungs, using the runners/fm backends (YOLO-World, GroundingDINO tiny, ...).

Same wire protocol as orin_det_server.py (4-byte length + pickle protocol 2): request {'jpeg': bytes, 'id': n},
reply {'dets': [(label, conf, x1, y1, x2, y2)] (vehicle classes, conf descending), 'infer_ms', 'decode_ms', 'orin_ms', ...}.
Run it where the model lives: on the Orin (PYTHONPATH=repo, env.sh) or on the A6000 ('edge') with the claspr-vlm/claspr-core env.
"""
import argparse
import os
import pickle
import socket
import struct
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
VEHICLE = {"car", "truck", "bus", "motorcycle", "bicycle"}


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
    ap.add_argument("--backend", required=True)          # yoloworld | gdino_tiny | ...
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--flip-bgr", type=int, default=1)    # ultralytics families get the Ch3 channel convention (BGR flipped), HF gets RGB
    a = ap.parse_args()
    if a.models_dir:
        os.environ["CLASPR_MODELS_DIR"] = a.models_dir
    from runners.fm import backends as B
    if a.models_dir:
        B.MODELS_DIR = a.models_dir
    be = B.make_backend(a.backend).load()
    be.warmup(a.warmup)
    hf = a.backend.startswith("gdino") or a.backend.startswith("detr")
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((a.host, a.port))
    s.listen(4)
    print("READY det", a.backend, flush=True)
    while True:
        c, _ = s.accept()
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                h = recv_exact(c, 4)
                if h is None:
                    break
                req = pickle.loads(recv_exact(c, struct.unpack(">I", h)[0]))
                t_recv = time.time()
                t0 = time.time()
                bgr = cv2.imdecode(np.frombuffer(req["jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR)
                t1 = time.time()
                img = bgr[:, :, ::-1] if (hf or a.flip_bgr) else bgr
                img = np.ascontiguousarray(img)
                dets, tim = be.detect(img)
                t2 = time.time()
                out_d = sorted([(d["cls"], float(d["conf"]), float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
                                for d in dets if d["cls"].lower() in VEHICLE], key=lambda x: -x[1])
                t_rep = time.time()
                out = pickle.dumps({"dets": out_d, "id": req.get("id"), "decode_ms": (t1 - t0) * 1000, "infer_ms": (t2 - t1) * 1000,
                                    "model_ms": tim.get("model_ms"), "post_ms": (t_rep - t2) * 1000, "orin_ms": (t_rep - t_recv) * 1000}, protocol=2)
                c.sendall(struct.pack(">I", len(out)) + out)
        except (ConnectionError, OSError):
            pass
        finally:
            c.close()


if __name__ == "__main__":
    main()
