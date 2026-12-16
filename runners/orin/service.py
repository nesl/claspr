"""Persistent detection/FM service for the Orin (many consecutive runs, one connection at a time, model stays loaded).

Same wire protocol and per-frame logic as runners/fm/server.py / runners/model_server.py (13 ms parity sleep, ROI/class/conf test,
time_window trigger, server_frames.csv with the same columns), but:
  * the model is loaded and warmed up once; after a run (brake sent, client disconnect or error) the service goes back to accept();
  * every connection gets its own log directory <state>/run_NNNN (server_frames.csv, server_meta.json, server.tegra);
    <state>/current_run always holds the directory of the NEXT/running connection (run_experiment --remote-server reads it before the run);
  * replies (ack and brake) additionally carry "detections" (list of {cls,conf,x1,y1,x2,y2}) so a client can use the service as a
    remote detector (extra key, ignored by the SB client);
  * --busy-file: while that file exists the service does not accept (used to keep another Orin job from overlapping a run);
  * tegrastats (200 ms) is logged per connection.
  python -m runners.orin.service --model yolo11m_trt --port 10500 --state ~/claspr/state/yolo11m_trt
"""
import argparse
import csv
import json
import os
import random
import signal
import socket
import subprocess
import time
import traceback

import numpy as np

import runners.orin.profile_orin as po  # patches make_backend with the Orin variants
from runners.fm import backends as B
from runners.fm.server import EXTRA, is_hit, load_samples
from runners.framing import pack, recv_msg, send_msg, unpack
from runners.trigger import Trigger


TEGRA_MAX_S = 1800   # per-connection cap of the tegrastats log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--extra-delay-ms", type=float, default=13.0)
    ap.add_argument("--roi", type=float, nargs=2, default=[300, 500])
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--trigger", choices=["time_window", "time_window_rate", "frames_3", "dnn_era"], default="time_window_rate")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--window-s", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--busy-file", default=None)
    ap.add_argument("--reply-detections", type=int, default=1)
    ap.add_argument("--tegra", type=int, default=1)
    a = ap.parse_args(argv)

    state = os.path.expanduser(a.state)
    os.makedirs(state, exist_ok=True)
    be = B.make_backend(a.model)
    be.load()
    targets = set(be.target_classes)
    t0w = time.time()
    be.warmup(a.warmup)
    warm_ms = (time.time() - t0w) * 1000.0
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.listen(1)
    n = 0
    fields = ["frame_id", "t_recv", "t_start", "t_reply", "extra_ms", "infer_ms", "pad_target_ms", "pad_ms", "total_ms", "hit",
              "consecutive", "detections", "trigger_hit_frames", "trigger_W_s"] + EXTRA
    while True:
        n += 1
        run = os.path.join(state, "run_%04d" % n)
        os.makedirs(run, exist_ok=True)
        open(os.path.join(state, "current_run"), "w").write(run + "\n")
        open(os.path.join(state, "ready"), "w").write("ready\n")
        meta = {"model": a.model, "warmup_calls": a.warmup, "warmup_ms": warm_ms, "extra_delay_ms": a.extra_delay_ms, "service": True,
                "port": a.port}
        meta.update(be.meta())
        meta.update(Trigger(a.trigger, a.k, a.window_s).describe())
        json.dump(meta, open(os.path.join(run, "server_meta.json"), "w"))
        tg = None
        try:
            # wait until the busy file is gone, then block in accept()
            while a.busy_file and os.path.exists(os.path.expanduser(a.busy_file)):
                time.sleep(0.5)
            conn, peer = sock.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if a.tegra:
                # bounded log: `timeout` ends tegrastats after TEGRA_MAX_S (about 340 B per 200 ms sample => <= 3 MB per connection) and the
                # whole process group is SIGKILLed when the connection ends (a plain terminate() leaked tegrastats processes that filled the disk)
                tg = subprocess.Popen(["timeout", "-s", "KILL", str(TEGRA_MAX_S), "tegrastats", "--interval", "200", "--logfile",
                                       os.path.join(run, "server.tegra")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            trig = Trigger(a.trigger, a.k, a.window_s)
            fh = open(os.path.join(run, "server_frames.csv"), "w", newline="")
            log = csv.DictWriter(fh, fieldnames=fields)
            log.writeheader()
            try:
                while True:
                    data = recv_msg(conn)
                    if data is None:
                        break
                    t_recv = time.time(); t_start = time.time()
                    msg = unpack(data)
                    frame_id = msg.get("frame_id", -1)
                    frame = msg["rgb_frame"]
                    t0 = time.time(); time.sleep(a.extra_delay_ms / 1000.0); t1 = time.time()
                    dets, tim = be.detect(frame)
                    t2 = time.time()
                    dets = [dict(d, conf=round(d["conf"], 4), x1=round(d["x1"], 1), y1=round(d["y1"], 1),
                                 x2=round(d["x2"], 1), y2=round(d["y2"], 1)) for d in dets]
                    hit = is_hit(dets, targets, a.roi, a.conf)
                    brake = trig.update(msg.get("timestamp", t_recv), hit, frame_id)
                    t_reply = time.time()
                    total_ms = (t_reply - t_start) * 1000.0
                    row = {"frame_id": frame_id, "t_recv": "%.6f" % t_recv, "t_start": "%.6f" % t_start, "t_reply": "%.6f" % t_reply,
                           "extra_ms": "%.3f" % ((t1 - t0) * 1000), "infer_ms": "%.3f" % ((t2 - t1) * 1000), "pad_target_ms": "0.000",
                           "pad_ms": "0.000", "total_ms": "%.3f" % total_ms, "hit": int(hit), "consecutive": len(trig.hits),
                           "detections": json.dumps(dets), "trigger_hit_frames": json.dumps(trig.hit_ids()) if brake else "",
                           "trigger_W_s": "" if trig.last_window is None else "%.4f" % trig.last_window}
                    for k in EXTRA:
                        if k in tim:
                            row[k] = "%.3f" % tim[k] if isinstance(tim[k], float) else tim[k]
                    log.writerow(row); fh.flush()
                    rep = {"server_processing_time": total_ms / 1000.0, "frame_id": frame_id}
                    if a.reply_detections:
                        rep["detections"] = dets
                    if brake:
                        rep["brake"] = True
                        send_msg(conn, pack(rep))
                        break
                    rep["ack"] = frame_id
                    send_msg(conn, pack(rep))
            finally:
                fh.close()
                try:
                    conn.close()
                except Exception:
                    pass
        except Exception:
            open(os.path.join(run, "service_error.log"), "w").write(traceback.format_exc())
        finally:
            if tg is not None:
                try:
                    os.killpg(os.getpgid(tg.pid), signal.SIGKILL)
                except Exception:
                    pass
                try:
                    tg.wait(timeout=3)
                except Exception:
                    pass


if __name__ == "__main__":
    main()
