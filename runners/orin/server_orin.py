"""Orin variant of runners/model_server.py: adds --weights (TensorRT engine). Otherwise identical.

Detection server for SB (emergency braking).

Behaviour follows the Ch3 openloop_braking_local_server.py: one connection,
per-frame fixed extra delay, YOLO predict, ROI + class + confidence test,
brake after N consecutive hits, annotated JPEG per frame, exit after the brake.
Additions: per-frame log (server_frames.csv with detections), optional padding of
the per-frame server time to samples from a measured distribution (device
emulation), no change to the compute otherwise.
"""
import argparse
import csv
import json
import os
import random
import socket
import time

import cv2
import numpy as np

from runners.trigger import Trigger
from runners.framing import pack, recv_msg, send_msg, unpack

TARGET_CLASSES = ["car", "motorcycle", "bicycle", "person"]


def load_samples(path):
    with open(path) as fh:
        return [float(x) for x in fh.read().split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)            # e.g. yolo11x
    ap.add_argument("--weights-dir", default=os.path.expanduser("~/claspr_models"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra-delay-ms", type=float, default=13.0)
    ap.add_argument("--roi", type=float, nargs=2, default=[300, 500])
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--trigger", default="time_window_rate", choices=["time_window", "time_window_rate", "frames_3", "dnn_era"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--window-s", type=float, default=0.3)
    ap.add_argument("--pad-file", default=None)           # samples (ms), one per line
    ap.add_argument("--pad-seed", type=int, default=0)
    ap.add_argument("--annotate", type=int, default=1)    # write annotated jpg per frame (Ch3 behaviour)
    ap.add_argument("--warmup", type=int, default=0)      # inference calls before accept; not logged as frames
    ap.add_argument("--ready-file", default=None)
    ap.add_argument("--weights", default=None)           # explicit path, e.g. a TensorRT .engine built on this device
    a = ap.parse_args()

    from ultralytics import YOLO
    os.makedirs(a.out_dir, exist_ok=True)
    det_dir = os.path.join(a.out_dir, "server_detections")
    os.makedirs(det_dir, exist_ok=True)
    w = os.path.join(a.weights_dir, a.model + ".pt")
    model = YOLO(a.weights, task="detect") if a.weights else YOLO(w if os.path.exists(w) else a.model + ".pt")
    names = model.names
    target_ids = [k for k, v in names.items() if any(t in v.lower() for t in TARGET_CLASSES)]
    samples = load_samples(a.pad_file) if a.pad_file else None
    rng = random.Random(a.pad_seed)

    warm_ms = None
    if a.warmup > 0:
        # one predict is the cold start (CUDA/cuDNN init, kernels); the rest settle the clocks
        dummy = np.full((600, 800, 3), 114, np.uint8)
        t0w = time.time()
        for _ in range(a.warmup):
            model.predict(dummy, verbose=False)
        warm_ms = (time.time() - t0w) * 1000.0
    json.dump({"model": a.model, "warmup_calls": a.warmup, "warmup_ms": warm_ms,
               "pad_file": a.pad_file, "pad_seed": a.pad_seed, "extra_delay_ms": a.extra_delay_ms,
               **Trigger(a.trigger, a.k, a.window_s).describe()},
              open(os.path.join(a.out_dir, "server_meta.json"), "w"))

    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.listen(1)
    if a.ready_file:
        open(a.ready_file, "w").write("ready\n")
    conn, _ = sock.accept()

    fields = ["frame_id", "t_recv", "t_start", "t_reply", "extra_ms", "infer_ms", "pad_target_ms",
              "pad_ms", "total_ms", "hit", "consecutive", "detections", "trigger_hit_frames", "trigger_W_s"]
    fh = open(os.path.join(a.out_dir, "server_frames.csv"), "w", newline="")
    log = csv.DictWriter(fh, fieldnames=fields)
    log.writeheader()
    trig = Trigger(a.trigger, a.k, a.window_s)
    try:
        while True:
            data = recv_msg(conn)
            if data is None:
                break
            t_recv = time.time()
            t_start = time.time()
            msg = unpack(data)
            frame_id = msg.get("frame_id", -1)
            frame = msg["rgb_frame"]

            t0 = time.time()
            time.sleep(a.extra_delay_ms / 1000.0)
            t1 = time.time()
            res = model.predict(frame, verbose=False)
            t2 = time.time()

            hit = False
            dets = []
            for b in res[0].boxes:
                cls = int(b.cls[0]); conf = float(b.conf[0])
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
                dets.append({"cls": names[cls], "conf": round(conf, 4),
                             "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)})
                cx = (x1 + x2) / 2
                if cls in target_ids and a.roi[0] <= cx <= a.roi[1] and conf > a.conf:
                    hit = True
            brake = trig.update(msg.get("timestamp", t_recv), hit, frame_id)

            pad_target = pad_ms = 0.0
            if samples:
                pad_target = rng.choice(samples)
                elapsed_ms = (time.time() - t_start) * 1000.0
                pad_ms = max(0.0, pad_target - elapsed_ms)
                if pad_ms > 0:
                    time.sleep(pad_ms / 1000.0)

            t_reply = time.time()
            total_ms = (t_reply - t_start) * 1000.0
            log.writerow({"frame_id": frame_id, "t_recv": "%.6f" % t_recv, "t_start": "%.6f" % t_start,
                          "t_reply": "%.6f" % t_reply, "extra_ms": "%.3f" % ((t1 - t0) * 1000),
                          "infer_ms": "%.3f" % ((t2 - t1) * 1000), "pad_target_ms": "%.3f" % pad_target,
                          "pad_ms": "%.3f" % pad_ms, "total_ms": "%.3f" % total_ms, "hit": int(hit),
                          "consecutive": len(trig.hits), "detections": json.dumps(dets),
                          "trigger_hit_frames": json.dumps(trig.hit_ids()) if brake else "", "trigger_W_s": "" if trig.last_window is None else "%.4f" % trig.last_window})
            fh.flush()
            if brake:
                send_msg(conn, pack({"brake": True, "server_processing_time": total_ms / 1000.0,
                                     "frame_id": frame_id}))
                break
            send_msg(conn, pack({"ack": frame_id, "server_processing_time": total_ms / 1000.0}))
            if a.annotate:
                img = frame.copy()
                for d in dets:
                    p1, p2 = (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"]))
                    cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
                    cv2.putText(img, "%s %.2f" % (d["cls"], d["conf"]), (p1[0], p1[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imwrite(os.path.join(det_dir, "frame_%05d.jpg" % frame_id), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    finally:
        fh.close()
        conn.close()
        sock.close()


if __name__ == "__main__":
    main()
