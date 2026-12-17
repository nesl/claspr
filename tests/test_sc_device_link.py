"""The device tier reaches the Orin over the real link only: no emulated delay on that leg."""
import pickle
import socket
import struct
import threading
import time

import pytest

pytest.importorskip("cvxpy")
from runners.sc.pipeline import OrinDetector


def _serve(srv):
    conn, _ = srv.accept()
    while True:
        h = conn.recv(4)
        if not h:
            return
        n = struct.unpack(">I", h)[0]
        buf = b""
        while len(buf) < n:
            buf += conn.recv(n - len(buf))
        rep = pickle.dumps({"dets": [], "infer_ms": 1.0, "decode_ms": 1.0, "orin_ms": 2.0}, protocol=2)
        conn.sendall(struct.pack(">I", len(rep)) + rep)


def test_orin_leg_has_no_emulated_delay():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    threading.Thread(target=_serve, args=(srv,), daemon=True).start()
    det = OrinDetector("127.0.0.1", srv.getsockname()[1])
    t0 = time.time()
    det.get_obstacles(0.0, None, b"x")
    assert time.time() - t0 < 0.2
    assert not any(k.startswith("orin_net") for k in det.last)
