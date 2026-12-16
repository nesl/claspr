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
                 realtime=False, fail_after=None, detect_fn=None):
        self.name = name
        self.load_ms = load_ms
        self.cold_start_ms = cold_ms
        self.base_ms, self.jitter_ms = base_ms, jitter_ms
        self.rng = random.Random(seed)
        self.realtime = realtime
        self.fail_after = fail_after
        self.detect_fn = detect_fn      # optional (frame, meta) -> detections list (tests / fake perception)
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
        rep = {"ack": frame_id, "server_processing_time": lat / 1000.0, "fake": self.name}
        if self.detect_fn is not None:
            rep["detections"] = self.detect_fn(frame, meta)
        return InferResult(True, lat, rep)

    def unload(self):
        self.loaded = False
        self.t_load0 = None
        self.n_infer = 0


class TcpBackend(Backend):
    """Client side of runners/model_server.py / runners/fm/server.py / runners/sd/server.py / runners/orin/service.py.

    framing: "pickle" (zlib(pickle(frame)), wire format of runners/framing.py) or "jpeg" (frame as JPEG q90 inside the same
    envelope, runners.framing.pack(msg, framing="jpeg"); the server must be started after that change to decode it).
    min_load_ms: emulated weights-load cost of a cold slot (measured load_s from the profile). The server process is already
    resident, so the connection itself is fast; poll() stays False until t_load0 + min_load_ms on the manager clock.
    delay_trace: optional list of RTT samples (ms); each call sleeps RTT/2 up and RTT/2 down (emulated network). The
    measured latency then includes it (`includes_net`).
    """

    def __init__(self, name, host="127.0.0.1", port=10000, warmup_frames=None, connect_timeout=30.0,
                 io_timeout=60.0, framing="pickle", min_load_ms=0.0, delay_trace=None, seed=0, delay_source=None):
        self.name, self.host, self.port = name, host, port
        self.warmup_frames = warmup_frames or []   # list of rgb arrays sent at load time (cold start measured)
        self.connect_timeout, self.io_timeout = connect_timeout, io_timeout
        self.sock = None
        self.ready = False
        self.framing = framing
        self.framing_used = "pickle"
        self.min_load_ms = min_load_ms
        self.t_load0 = None
        self.trace = list(delay_trace) if delay_trace else None
        self.delay_source = delay_source     # optional object with .sample() -> RTT ms (dynamic network, runners/sd/netsched.py)
        self.includes_net = bool(self.trace) or delay_source is not None
        # resource accounting of infer() calls only (warmup/reconnect excluded): bytes of the framed request, server-side busy time
        self.res = {"n_req": 0, "bytes_up": 0, "bytes_down": 0, "server_ms": 0.0}
        self._i = random.Random(seed).randrange(len(self.trace)) if self.trace else 0
        self._reconnect = False     # servers with a brake trigger (SB model_server, orin service) close after a brake reply
        self.reconnects = 0

    def _pack(self, msg):
        self.framing_used = self.framing
        return pack(msg, framing=self.framing)

    def _unpack(self, data):
        return unpack(data)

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
                 realtime=False, fail_after=None, detect_fn=None):
        self.name = name
        self.load_ms = load_ms
        self.cold_start_ms = cold_ms
        self.base_ms, self.jitter_ms = base_ms, jitter_ms
        self.rng = random.Random(seed)
        self.realtime = realtime
        self.fail_after = fail_after
        self.detect_fn = detect_fn      # optional (frame, meta) -> detections list (tests / fake perception)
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
        rep = {"ack": frame_id, "server_processing_time": lat / 1000.0, "fake": self.name}
        if self.detect_fn is not None:
            rep["detections"] = self.detect_fn(frame, meta)
        return InferResult(True, lat, rep)

    def unload(self):
        self.loaded = False
        self.t_load0 = None
        self.n_infer = 0


class TcpBackend(Backend):
    """Client side of runners/model_server.py / runners/fm/server.py / runners/sd/server.py / runners/orin/service.py.

    framing: "pickle" (zlib(pickle(frame)), wire format of runners/framing.py) or "jpeg" (frame as JPEG q90 inside the same
    envelope, runners.framing.pack(msg, framing="jpeg"); the server must be started after that change to decode it).
    min_load_ms: emulated weights-load cost of a cold slot (measured load_s from the profile). The server process is already
    resident, so the connection itself is fast; poll() stays False until t_load0 + min_load_ms on the manager clock.
    delay_trace: optional list of RTT samples (ms); each call sleeps RTT/2 up and RTT/2 down (emulated network). The
    measured latency then includes it (`includes_net`).
    """

    def __init__(self, name, host="127.0.0.1", port=10000, warmup_frames=None, connect_timeout=30.0,
                 io_timeout=60.0, framing="pickle", min_load_ms=0.0, delay_trace=None, seed=0, delay_source=None):
        self.name, self.host, self.port = name, host, port
        self.warmup_frames = warmup_frames or []   # list of rgb arrays sent at load time (cold start measured)
        self.connect_timeout, self.io_timeout = connect_timeout, io_timeout
        self.sock = None
        self.ready = False
        self.framing = framing
        self.framing_used = "pickle"
        self.min_load_ms = min_load_ms
        self.t_load0 = None
        self.trace = list(delay_trace) if delay_trace else None
        self.delay_source = delay_source     # optional object with .sample() -> RTT ms (dynamic network, runners/sd/netsched.py)
        self.includes_net = bool(self.trace) or delay_source is not None
        # resource accounting of infer() calls only (warmup/reconnect excluded): bytes of the framed request, server-side busy time
        self.res = {"n_req": 0, "bytes_up": 0, "bytes_down": 0, "server_ms": 0.0}
        self._i = random.Random(seed).randrange(len(self.trace)) if self.trace else 0
        self._reconnect = False     # servers with a brake trigger (SB model_server, orin service) close after a brake reply
        self.reconnects = 0

    def _pack(self, msg):
        if self.framing == "jpeg":
            try:
                from runners.framing import pack_frame
                self.framing_used = "jpeg"
                return pack_frame(msg)
            except ImportError:
                self.framing_used = "pickle(jpeg unavailable)"
        return pack(msg)

    def _unpack(self, data):
        if self.framing_used == "jpeg":
            from runners.framing import unpack_reply
            return unpack_reply(data)
        return unpack(data)

    def begin_load(self, now):
        t0 = time.time()
        self.t_load0 = now
        try:
            s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        except OSError as e:
            raise OSError("%s: cannot connect to %s:%s (%s)" % (self.name, self.host, self.port, e))
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.io_timeout)
        self.sock = s
        for i, fr in enumerate(self.warmup_frames):
            self._roundtrip({"frame_id": -1 - i, "rgb_frame": fr, "timestamp": time.time()})
        if self.warmup_frames:
            self.cold_start_ms = (time.time() - t0) * 1000.0
        self.load_ms = max((time.time() - t0) * 1000.0, self.min_load_ms)
        self.ready = True

    def poll(self, now):
        return self.ready and (self.t_load0 is None or now - self.t_load0 >= self.min_load_ms / 1000.0)

    def _roundtrip(self, msg, count=False):
        pk = self._pack(msg)
        send_msg(self.sock, pk)
        data = recv_msg(self.sock)
        if data is None:
            raise ConnectionError("server closed")
        if count:
            self.res["bytes_up"] += len(pk)
            self.res["bytes_down"] += len(data)
        return self._unpack(data)

    def _delay(self):
        if self.delay_source is not None:
            return self.delay_source.sample()
        if not self.trace:
            return 0.0
        v = self.trace[self._i % len(self.trace)]
        self._i += 1
        return v

    def infer(self, frame, frame_id, now, meta=None):
        msg = {"frame_id": frame_id, "rgb_frame": frame, "timestamp": time.time()}
        if meta:
            msg.update(meta)
        t0 = time.time()
        if self._reconnect:
            try:
                self.unload()
                s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(self.io_timeout)
                self.sock, self.ready, self._reconnect = s, True, False
                self.reconnects += 1
            except OSError as e:
                return InferResult(False, (time.time() - t0) * 1000.0, error="reconnect: %s" % e)
        rtt = self._delay()
        if rtt:
            time.sleep(rtt / 2000.0)                # uplink
        try:
            rep = self._roundtrip(msg, count=True)
        except (OSError, ConnectionError) as e:
            self.ready = False
            return InferResult(False, (time.time() - t0) * 1000.0, error=str(e))
        if rtt:
            time.sleep(rtt / 2000.0)                # downlink
        self.res["n_req"] += 1
        self.res["server_ms"] += 1000.0 * float(rep.get("server_processing_time") or 0.0)
        if rep.get("brake"):
            self._reconnect = True                  # server closed after the brake reply; reconnect on the next frame
        return InferResult(True, (time.time() - t0) * 1000.0, rep)

    def unload(self):
        if self.sock:
            try:
                self.sock.close()
            finally:
                self.sock = None
        self.ready = False
