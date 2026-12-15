"""Pluggable backends for the switching manager.

Backend protocol (all times in seconds on the manager's clock `now`):
    begin_load(now)            start loading/warming (non-blocking for Fake, blocking connect+warmup for Tcp)
    poll(now) -> bool          True once the backend is warm (weights resident, first inference done)
    load_ms                    measured/configured load + cold-start cost (valid after poll() is True)
    infer(frame, frame_id, now, meta) -> InferResult
    unload()
FakeBackend: configurable latency/load for tests and dry runs.
TcpBackend:  wraps an existing CLASPR server (runners/model_server.py, runners/fm/server.py) over the
             length-prefixed zlib(pickle) protocol of runners/framing.py. The server process itself is started
             externally (one port per rung/placement); load = connect + warmup frames. Those servers accept a
             single connection and runners/model_server.py exits after a brake reply, so the arbiter keeps one
             connection per backend for the whole run.
"""
import random
import socket
import time
from dataclasses import dataclass, field
from typing import Optional

from runners.framing import pack, recv_msg, send_msg, unpack


@dataclass
class InferResult:
    ok: bool
    latency_ms: float
    reply: dict = field(default_factory=dict)
    error: str = ""


class Backend:
    name = "backend"
    load_ms = 0.0
    cold_start_ms = 0.0

    def begin_load(self, now):
        raise NotImplementedError

    def poll(self, now):
        raise NotImplementedError

    def infer(self, frame, frame_id, now, meta=None):
        raise NotImplementedError

    def unload(self):
        pass


class FakeBackend(Backend):
    """Deterministic backend: latency = base_ms + jitter, first inference adds cold_ms.

    load_ms is the simulated weights-load time (poll() turns True after load_ms on the manager clock).
    If `realtime` the call really sleeps for the latency (dry runs); tests keep it False.
    """

    def __init__(self, name, load_ms=1000.0, cold_ms=0.0, base_ms=10.0, jitter_ms=0.0, seed=0,
                 realtime=False, fail_after=None):
        self.name = name
        self.load_ms = load_ms
        self.cold_start_ms = cold_ms
        self.base_ms, self.jitter_ms = base_ms, jitter_ms
        self.rng = random.Random(seed)
        self.realtime = realtime
        self.fail_after = fail_after
        self.t_load0 = None
        self.n_infer = 0
        self.loaded = False

    def begin_load(self, now):
        self.t_load0 = now
        self.loaded = False

    def poll(self, now):
        if self.t_load0 is None:
            return False
        if now - self.t_load0 >= self.load_ms / 1000.0:
            self.loaded = True
        return self.loaded

    def infer(self, frame, frame_id, now, meta=None):
        if not self.loaded:
            return InferResult(False, 0.0, error="not loaded")
        if self.fail_after is not None and self.n_infer >= self.fail_after:
            return InferResult(False, 0.0, error="fail_after")
        lat = self.base_ms + (self.rng.uniform(-1, 1) * self.jitter_ms if self.jitter_ms else 0.0)
        if self.n_infer == 0:
            lat += self.cold_start_ms
        self.n_infer += 1
        if self.realtime:
            time.sleep(lat / 1000.0)
        return InferResult(True, lat, {"ack": frame_id, "server_processing_time": lat / 1000.0, "fake": self.name})

    def unload(self):
        self.loaded = False
        self.t_load0 = None
        self.n_infer = 0


class TcpBackend(Backend):
    """Client side of runners/model_server.py / runners/fm/server.py (same wire format)."""

    def __init__(self, name, host="127.0.0.1", port=10000, warmup_frames=None, connect_timeout=30.0,
                 io_timeout=30.0):
        self.name, self.host, self.port = name, host, port
        self.warmup_frames = warmup_frames or []   # list of rgb arrays sent at load time (cold start measured)
        self.connect_timeout, self.io_timeout = connect_timeout, io_timeout
        self.sock = None
        self.ready = False

    def begin_load(self, now):
        t0 = time.time()
        s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        s.settimeout(self.io_timeout)
        self.sock = s
        for i, fr in enumerate(self.warmup_frames):
            self._roundtrip({"frame_id": -1 - i, "rgb_frame": fr, "timestamp": time.time()})
        if self.warmup_frames:
            self.cold_start_ms = (time.time() - t0) * 1000.0
        self.load_ms = (time.time() - t0) * 1000.0
        self.ready = True

    def poll(self, now):
        return self.ready

    def _roundtrip(self, msg):
        send_msg(self.sock, pack(msg))
        data = recv_msg(self.sock)
        if data is None:
            raise ConnectionError("server closed")
        return unpack(data)

    def infer(self, frame, frame_id, now, meta=None):
        msg = {"frame_id": frame_id, "rgb_frame": frame, "timestamp": time.time()}
        if meta:
            msg.update(meta)
        t0 = time.time()
        try:
            rep = self._roundtrip(msg)
        except (OSError, ConnectionError) as e:
            self.ready = False
            return InferResult(False, (time.time() - t0) * 1000.0, error=str(e))
        return InferResult(True, (time.time() - t0) * 1000.0, rep)

    def unload(self):
        if self.sock:
            try:
                self.sock.close()
            finally:
                self.sock = None
        self.ready = False
