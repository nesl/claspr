"""Clients for the H100 server protocol (same framing as runners/client.py; length-prefixed zlib(pickle)).

  python h100_client.py bench --host H --port P [--n 20]            # synthetic 800x600 frames, latency table
  python h100_client.py probe --host H --port P --bytes 20480 --n 300 --interval 0.5 --out FILE.txt

bench exits 1 on any failure (connect, timeout, malformed reply). probe writes one RTT (ms) per line
(NetWaggle/`configs/network/traces` format) and prints a JSON summary on the last line.
"""
import argparse
import json
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from runners.framing import pack, recv_msg, send_msg, unpack  # noqa: E402

import numpy as np  # noqa: E402


def pct(v, q):
    return float(np.percentile(np.asarray(v, float), q))


def connect(host, port, timeout):
    s = socket.create_connection((host, port), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.settimeout(timeout)
    return s


def roundtrip(sock, frame, fid):
    payload = pack({"frame_id": fid, "timestamp": time.time(), "rgb_frame": frame, "frame_type": "I"})
    t0 = time.perf_counter()
    send_msg(sock, payload)
    data = recv_msg(sock)
    dt = (time.perf_counter() - t0) * 1000.0
    if data is None:
        raise ConnectionError("server closed the connection")
    rep = unpack(data)
    return dt, rep, len(payload)


def synth_frame(i, h=600, w=800):
    rng = np.random.RandomState(i)
    img = np.full((h, w, 3), 110, np.uint8)
    img += rng.randint(0, 20, img.shape).astype(np.uint8)
    img[300:420, 300:500] = (200, 40, 40)   # a block; detectors may or may not fire, irrelevant here
    return img


def cmd_bench(a):
    sock = connect(a.host, a.port, a.timeout)
    lat, srv = [], []
    for i in range(a.n):
        dt, rep, nbytes = roundtrip(sock, synth_frame(i), i)
        if not isinstance(rep, dict) or ("ack" not in rep and "brake" not in rep):
            print("malformed reply", rep)
            return 1
        lat.append(dt)
        srv.append(1000.0 * rep.get("server_processing_time", 0.0))
        print("frame %2d  rtt %8.1f ms  server %7.1f ms  payload %d B%s" % (i, dt, srv[-1], nbytes, "  BRAKE" if "brake" in rep else ""))
        if "brake" in rep:
            break
    sock.close()
    print("n=%d  rtt p50 %.1f  p90 %.1f  max %.1f ms | server p50 %.1f ms" % (
        len(lat), pct(lat, 50), pct(lat, 90), max(lat), pct(srv, 50)))
    first = lat[0]
    print("first-frame rtt %.1f ms (cold start), steady p50 %.1f ms" % (first, pct(lat[1:] or lat, 50)))
    return 0


def cmd_probe(a):
    side = int((a.bytes / 3.0) ** 0.5)
    sock = connect(a.host, a.port, a.timeout)
    rng = np.random.RandomState(0)
    rtts, procs = [], []
    t_start = time.time()
    for i in range(a.n + a.warm):
        frame = rng.randint(0, 256, (side, side, 3), dtype=np.uint8)   # incompressible: wire size ~ side^2*3
        dt, rep, nbytes = roundtrip(sock, frame, i)
        if i >= a.warm:
            rtts.append(dt)
            procs.append(1000.0 * rep.get("server_processing_time", 0.0))
        if "brake" in rep:
            sock.close()
            sock = connect(a.host, a.port, a.timeout)
        time.sleep(a.interval)
    sock.close()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        for r in rtts:
            fh.write("%.3f\n" % r)
    net = [r - p for r, p in zip(rtts, procs)]
    summ = {"host": a.host, "port": a.port, "target_bytes": a.bytes, "wire_bytes": nbytes, "n": len(rtts),
            "interval_s": a.interval, "duration_s": round(time.time() - t_start, 1),
            "rtt_ms": {q: round(pct(rtts, q), 2) for q in (10, 50, 90, 99)}, "rtt_max_ms": round(max(rtts), 2),
            "net_only_p50_ms": round(pct(net, 50), 2), "server_proc_p50_ms": round(pct(procs, 50), 2),
            "up_mbit_s_p50": round(8.0 * nbytes / 1e6 / (pct(net, 50) / 1000.0), 2) if pct(net, 50) > 0 else None,
            "out": os.path.abspath(a.out)}
    print(json.dumps(summ))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bench", "probe"):
        p = sp.add_parser(name)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, required=True)
        p.add_argument("--timeout", type=float, default=300)
    sp.choices["bench"].add_argument("--n", type=int, default=20)
    pr = sp.choices["probe"]
    pr.add_argument("--bytes", type=int, default=20480)
    pr.add_argument("--n", type=int, default=300)
    pr.add_argument("--warm", type=int, default=3)
    pr.add_argument("--interval", type=float, default=0.5)
    pr.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        sys.exit(cmd_bench(a) if a.cmd == "bench" else cmd_probe(a))
    except Exception as e:  # noqa: BLE001
        print("FAILED: %s: %s" % (type(e).__name__, e))
        sys.exit(1)


if __name__ == "__main__":
    main()
