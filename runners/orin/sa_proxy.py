"""Class A DEVICE-tier proxy (runs on flash): same protocol and server_frames.csv as runners/sa/server.py, but detection is done by the
Orin (runners/orin/sa_det_server.py, JPEG over the real link); depth, back-projection and the speed window stay here.

Original docstring: Class A model server: detect cars, estimate target position from depth, reply per frame.

Receives {frame_id, capture_frame, capture_sim, bgr (H,W,3 uint8, BGR), depth (H,W float32 metres)}.
Detection: COCO car (class 2), conf >= --conf. For every car detection the median depth of the
central 20% of the box is back-projected with the static camera pose and intrinsics. An online
speed estimate (same estimator as the post-processing) runs over the highest-confidence car
detections and is returned in the ack; the reported metrics use the post-processing version, which
only uses detections that match the ground-truth box.
"""
import argparse
import csv
import json
import os
import socket
import time

import cv2
import numpy as np
import yaml

from runners.framing import pack, recv_msg, send_msg, unpack
from runners.paths import ORIN_HOST
from runners.sa.geom import Camera, SpeedWindow, central_depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="orin")
    ap.add_argument("--orin-host", default=ORIN_HOST); ap.add_argument("--orin-port", type=int, default=10530)
    ap.add_argument("--scenario", required=True)       # SA.yaml
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10100)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--annotate", type=int, default=1)
    ap.add_argument("--ready-file", default=None)
    a = ap.parse_args()

    scn = yaml.safe_load(open(a.scenario))
    det_cfg, sp = scn["detector"], scn["speed"]
    cam = Camera.from_cfg(scn["camera"])
    os.makedirs(a.out_dir, exist_ok=True)
    det_dir = os.path.join(a.out_dir, "server_detections")
    os.makedirs(det_dir, exist_ok=True)
    osock = socket.create_connection((a.orin_host, a.orin_port)); osock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    dummy = np.full((scn["camera"]["height"], scn["camera"]["width"], 3), 114, np.uint8)

    def remote(bgr, fid):
        send_msg(osock, pack({"frame_id": fid, "rgb_frame": bgr}, framing="jpeg"))
        return unpack(recv_msg(osock))

    t0w = time.time()
    for i in range(a.warmup):
        remote(dummy, -1 - i)
    warm_ms = (time.time() - t0w) * 1000.0
    json.dump({"weights": "orin:%s:%d" % (a.orin_host, a.orin_port), "warmup_calls": a.warmup, "warmup_ms": warm_ms, "framing": "jpeg q90"},
              open(os.path.join(a.out_dir, "server_meta.json"), "w"))

    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.listen(1)
    if a.ready_file:
        open(a.ready_file, "w").write("ready\n")
    conn, _ = sock.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    fields = ["frame_id", "capture_frame", "t_recv", "t_start", "t_reply", "decode_ms", "infer_ms", "orin_infer_ms", "orin_total_ms",
              "depth_ms", "total_ms", "n_car", "est_speed_online", "detections"]
    fh = open(os.path.join(a.out_dir, "server_frames.csv"), "w", newline="")
    log = csv.DictWriter(fh, fieldnames=fields)
    log.writeheader()
    win = SpeedWindow(sp["window"])
    try:
        while True:
            data = recv_msg(conn)
            if data is None:
                break
            t_recv = time.time()
            msg = unpack(data)
            t_start = time.time()
            fid = msg["frame_id"]
            bgr, depth = msg["bgr"], msg["depth"]
            t1 = time.time()
            rr = remote(bgr, fid)
            t2 = time.time()
            dets = []
            for b in rr["dets"]:
                conf = b["conf"]
                x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
                d = central_depth(depth, (x1, y1, x2, y2), sp["central_frac"]) if depth is not None else float("nan")
                pos = [float("nan")] * 3
                if np.isfinite(d):
                    uc, vc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    pos = [float(v) for v in cam.backproject(uc, vc, d)]
                dets.append({"cls": "car", "conf": round(conf, 4), "x1": round(x1, 1), "y1": round(y1, 1),
                             "x2": round(x2, 1), "y2": round(y2, 1), "depth_m": None if not np.isfinite(d) else round(d, 4),
                             "wx": pos[0], "wy": pos[1], "wz": pos[2]})
            t3 = time.time()
            est = None
            top = [d for d in dets if d["depth_m"] is not None]
            if top:
                b = max(top, key=lambda d: d["conf"])
                est = win.add(msg["capture_sim"], [b["wx"], b["wy"], b["wz"]])
            t_reply = time.time()
            total_ms = (t_reply - t_start) * 1000.0
            log.writerow({"frame_id": fid, "capture_frame": msg["capture_frame"], "t_recv": "%.6f" % t_recv,
                          "t_start": "%.6f" % t_start, "t_reply": "%.6f" % t_reply,
                          "decode_ms": "%.3f" % ((t1 - t_start) * 1000), "infer_ms": "%.3f" % ((t2 - t1) * 1000), "orin_infer_ms": "%.3f" % rr["infer_ms"], "orin_total_ms": "%.3f" % rr["server_total_ms"],
                          "depth_ms": "%.3f" % ((t3 - t2) * 1000), "total_ms": "%.3f" % total_ms,
                          "n_car": len(dets), "est_speed_online": "" if est is None else "%.4f" % est,
                          "detections": json.dumps(dets)})
            fh.flush()
            send_msg(conn, pack({"ack": fid, "server_processing_time": total_ms / 1000.0,
                                 "n_car": len(dets), "estimated_speed": est}))
            if a.annotate:
                img = bgr.copy()
                for d in dets:
                    p1, p2 = (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"]))
                    cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
                    cv2.putText(img, "car %.2f" % d["conf"], (p1[0], max(12, p1[1] - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imwrite(os.path.join(det_dir, "frame_%05d.jpg" % fid), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    finally:
        fh.close()
        osock.close()
        conn.close()
        sock.close()


if __name__ == "__main__":
    main()
