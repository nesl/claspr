"""Smoke test of a running SimLingo server (edge, Orin, CPU): sends N synthetic or saved frames, prints reply shapes and round-trip times.
  python -m runners.simlingo.smoke_client --host 127.0.0.1 --port 10655 --n 3 [--image frame.png]"""
import argparse
import socket
import time

import numpy as np

from runners.framing import pack, recv_msg, send_msg, unpack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10650)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--image", default=None)
    ap.add_argument("--speed", type=float, default=8.0)
    a = ap.parse_args()
    if a.image:
        import cv2
        rgb = cv2.cvtColor(cv2.resize(cv2.imread(a.image), (1024, 512)), cv2.COLOR_BGR2RGB)
    else:
        rgb = np.tile(np.linspace(60, 160, 1024, dtype=np.uint8)[None, :, None], (512, 1, 3))
    s = socket.create_connection((a.host, a.port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    ms, srv = [], []
    for i in range(a.n):
        t = time.time()
        send_msg(s, pack({"frame_id": i, "timestamp": t, "rgb_frame": rgb, "speed": a.speed,
                          "target_points": np.array([[30.0, 0.0], [40.0, 0.0]], np.float32)}, framing="jpeg"))
        r = unpack(recv_msg(s))
        r["route"], r["speed_wps"] = np.asarray(r["route"]), np.asarray(r["speed_wps"])
        ms.append((time.time() - t) * 1000)
        srv.append((r["server_processing_time"] * 1000, r["timings"].get("model_ms")))
        print(i, "rtt %.0f ms" % ((time.time() - t) * 1000), "route", r["route"].shape, "speed_wps", r["speed_wps"].shape,
              "server %.0f ms" % (r["server_processing_time"] * 1000), r["timings"], "route[0..2]", np.round(r["route"][:3].ravel(), 2),
              "speed_wps[0..2]", np.round(r["speed_wps"][:3].ravel(), 2))
    if ms:
        print("median rtt %.0f ms, server %.0f ms, model %.0f ms (n=%d)" % (np.median(ms), np.median([x[0] for x in srv]), np.median([x[1] for x in srv]), len(ms)))
    s.close()


if __name__ == "__main__":
    main()
