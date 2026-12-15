"""Client for the JPEG vs pickle+zlib re-measure of the Orin server total (YOLO11m TRT service started with --k 1000 so it never brakes).
  python -m runners.orin.framing_bench FRAMES_DIR HOST PORT jpeg|pickle N  -> prints client-side round trip + server-reported ms"""
import glob, json, socket, sys, time
import cv2, numpy as np
from runners.framing import pack, recv_msg, send_msg, unpack

d, host, port, fr, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
imgs = [cv2.imread(p)[:, :, ::-1].copy() for p in sorted(glob.glob(d + "/*.png"))]
s = socket.create_connection((host, port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
rt, srv, enc, size = [], [], [], []
for i in range(n):
    f = imgs[i % len(imgs)]
    t0 = time.time(); b = pack({"frame_id": i, "timestamp": time.time(), "rgb_frame": f}, framing=fr); enc.append((time.time() - t0) * 1000); size.append(len(b))
    t1 = time.time(); send_msg(s, b); r = unpack(recv_msg(s)); rt.append((time.time() - t1) * 1000); srv.append(r["server_processing_time"] * 1000)
    time.sleep(0.1)
s.close()
w = 5
print(json.dumps({"framing": fr, "n": n - w, "bytes_p50": float(np.median(size)), "client_encode_ms_p50": float(np.median(enc[w:])),
                  "round_trip_ms_p50": float(np.median(rt[w:])), "server_total_ms_p50": float(np.median(srv[w:]))}))
