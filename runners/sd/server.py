"""Persistent detection server for SD (edge / any host). One model stays resident; one client connection at a time, many
consecutive connections (episodes). Wire format of runners/framing.py. No brake trigger: the SD client decides.

    python -m runners.sd.server --model yolo11x --port 10711 --out-dir DIR [--warmup 10]

Reply: {"ack", "frame_id", "server_processing_time" (s), "detections": [{cls, conf, x1, y1, x2, y2}], "infer_ms"}.
Per connection a directory <out-dir>/conn_NNNN/server_frames.csv (frame_id, t_recv, t_reply, infer_ms, total_ms, n_dets).
`<out-dir>/ready` appears once the model is loaded and warm.
"""
import argparse
import csv
import os
import socket
import time
import traceback

from runners.fm.backends import make_backend
from runners.framing import pack, recv_msg, send_msg, unpack


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    be = make_backend(a.model)
    be.load()
    t0 = time.time()
    be.warmup(a.warmup)
    warm_ms = (time.time() - t0) * 1000.0
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.listen(1)
    open(os.path.join(a.out_dir, "ready"), "w").write("warmup_ms=%.1f\n" % warm_ms)
    n = 0
    while True:
        conn, _ = sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        n += 1
        d = os.path.join(a.out_dir, "conn_%04d" % n)
        os.makedirs(d, exist_ok=True)
        fh = open(os.path.join(d, "server_frames.csv"), "w", newline="")
        w = csv.writer(fh)
        w.writerow(["frame_id", "t_recv", "t_reply", "infer_ms", "total_ms", "n_dets"])
        try:
            while True:
                data = recv_msg(conn)
                if data is None:
                    break
                t_recv = time.time()
                msg = unpack(data)
                dets, tim = be.detect(msg["rgb_frame"])
                dets = [dict(x, conf=round(x["conf"], 4), x1=round(x["x1"], 1), y1=round(x["y1"], 1),
                             x2=round(x["x2"], 1), y2=round(x["y2"], 1)) for x in dets]
                t_rep = time.time()
                infer_ms = (t_rep - t_recv) * 1000.0
                send_msg(conn, pack({"ack": msg.get("frame_id", -1), "frame_id": msg.get("frame_id", -1),
                                     "server_processing_time": infer_ms / 1000.0, "detections": dets,
                                     "infer_ms": infer_ms}))
                w.writerow([msg.get("frame_id", -1), "%.6f" % t_recv, "%.6f" % t_rep, "%.3f" % infer_ms,
                            "%.3f" % infer_ms, len(dets)])
                fh.flush()
        except Exception:
            open(os.path.join(d, "error.log"), "w").write(traceback.format_exc())
        finally:
            fh.close()
            conn.close()


if __name__ == "__main__":
    main()
