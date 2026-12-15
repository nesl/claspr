"""CLASPR foundation-model rung server. Same wire protocol / CLI as runners/model_server.py,
but the model is a backend from runners/fm/backends.py (YOLO-World, Grounding DINO, DETR, Qwen2.5-VL ...).

Run: python -m runners.fm.server --model gdino_tiny --port 10300 --out-dir DIR
server_frames.csv has the model_server.py columns plus preprocess_ms, model_ms, postprocess_ms and
(VLMs) prefill_ms, decode_ms, out_tokens.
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

from runners.framing import pack, recv_msg, send_msg, unpack
from runners.fm.backends import make_backend
from runners.trigger import Trigger

EXTRA = ["preprocess_ms", "model_ms", "postprocess_ms", "prefill_ms", "decode_ms", "out_tokens"]


def load_samples(path):
    with open(path) as fh:
        return [float(x) for x in fh.read().split()]


def is_hit(dets, targets, roi, conf):
    for d in dets:
        cx = (d["x1"] + d["x2"]) / 2
        if d["cls"].lower() in targets and roi[0] <= cx <= roi[1] and d["conf"] > conf:
            return True
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights-dir", default=os.path.expanduser("~/claspr_models"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10300)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra-delay-ms", type=float, default=13.0)
    ap.add_argument("--roi", type=float, nargs=2, default=[300, 500])
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--consecutive", type=int, default=None, help="alias of --k (frames mode)")
    ap.add_argument("--trigger", choices=["time_window", "time_window_rate", "frames_3", "dnn_era"], default="time_window_rate")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--window-s", type=float, default=0.5)
    ap.add_argument("--pad-file", default=None)
    ap.add_argument("--pad-seed", type=int, default=0)
    ap.add_argument("--annotate", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--ready-file", default=None)
    a = ap.parse_args(argv)

    os.makedirs(a.out_dir, exist_ok=True)
    det_dir = os.path.join(a.out_dir, "server_detections")
    os.makedirs(det_dir, exist_ok=True)
    be = make_backend(a.model)
    be.load()
    targets = set(be.target_classes)
    trig = Trigger(a.trigger, a.consecutive or a.k, a.window_s)
    samples = load_samples(a.pad_file) if a.pad_file else None
    rng = random.Random(a.pad_seed)

    warm_ms = None
    if a.warmup > 0:
        t0w = time.time()
        be.warmup(a.warmup)
        warm_ms = (time.time() - t0w) * 1000.0
    meta = {"model": a.model, "warmup_calls": a.warmup, "warmup_ms": warm_ms, "pad_file": a.pad_file,
            "pad_seed": a.pad_seed, "extra_delay_ms": a.extra_delay_ms}
    meta.update(be.meta())
    meta.update(trig.describe())
    json.dump(meta, open(os.path.join(a.out_dir, "server_meta.json"), "w"))

    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.listen(1)
    if a.ready_file:
        open(a.ready_file, "w").write("ready\n")
    conn, _ = sock.accept()

    fields = ["frame_id", "t_recv", "t_start", "t_reply", "extra_ms", "infer_ms", "pad_target_ms",
              "pad_ms", "total_ms", "hit", "consecutive", "detections", "trigger_hit_frames", "trigger_W_s"] + EXTRA
    fh = open(os.path.join(a.out_dir, "server_frames.csv"), "w", newline="")
    log = csv.DictWriter(fh, fieldnames=fields)
    log.writeheader()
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
            dets, tim = be.detect(frame)
            t2 = time.time()
            dets = [dict(d, conf=round(d["conf"], 4), x1=round(d["x1"], 1), y1=round(d["y1"], 1),
                         x2=round(d["x2"], 1), y2=round(d["y2"], 1)) for d in dets]
            hit = is_hit(dets, targets, a.roi, a.conf)
            brake = trig.update(msg.get("timestamp", t_recv), hit, frame_id)
            consecutive = len(trig.hits)

            pad_target = pad_ms = 0.0
            if samples:
                pad_target = rng.choice(samples)
                elapsed_ms = (time.time() - t_start) * 1000.0
                pad_ms = max(0.0, pad_target - elapsed_ms)
                if pad_ms > 0:
                    time.sleep(pad_ms / 1000.0)

            t_reply = time.time()
            total_ms = (t_reply - t_start) * 1000.0
            row = {"frame_id": frame_id, "t_recv": "%.6f" % t_recv, "t_start": "%.6f" % t_start,
                   "t_reply": "%.6f" % t_reply, "extra_ms": "%.3f" % ((t1 - t0) * 1000),
                   "infer_ms": "%.3f" % ((t2 - t1) * 1000), "pad_target_ms": "%.3f" % pad_target,
                   "pad_ms": "%.3f" % pad_ms, "total_ms": "%.3f" % total_ms, "hit": int(hit),
                   "consecutive": consecutive, "detections": json.dumps(dets),
                   "trigger_hit_frames": json.dumps(trig.hit_ids()) if brake else "",
                   "trigger_W_s": "" if trig.last_window is None else "%.4f" % trig.last_window}
            for k in EXTRA:
                if k in tim:
                    row[k] = "%.3f" % tim[k] if isinstance(tim[k], float) else tim[k]
            log.writerow(row)
            fh.flush()
            if brake:
                send_msg(conn, pack({"brake": True, "server_processing_time": total_ms / 1000.0,
                                     "frame_id": frame_id}))
                break
            send_msg(conn, pack({"ack": frame_id, "server_processing_time": total_ms / 1000.0}))
            if a.annotate:
                img = np.ascontiguousarray(frame).copy()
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
