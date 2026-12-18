"""The CARLA-side half of the arm bridge: the wire protocol and ``ArmProxy``, an Arm (runners/fm_loop.py) that lives in another process.

CARLA 0.9.15's client is python 3.7/3.8 and the models (vLLM, YOLO26) need 3.12, so the scenario process cannot import an arm. ``ArmProxy`` has
the same contract (reset, on_frame, poll, close) and talks over TCP to ``runners/arm_server.py``. Standard library only, python 3.8 safe.

Wire: ``!IQ`` (header bytes, payload bytes), a JSON header, then the payload (the frame as raw BGR uint8 bytes). Messages:
    client -> server  reset {arm, seed, variant, built, scene_static, scene_dynamic, scene_box, has_oracle}
                      frame {cam, t_capture, shape, scene, t_sent} + payload      close {}      ret {id, value}
    server -> client  decision {decision, bridge, t_sent}      call {id, name, args}      error {message}
``scene()`` and ``oracle()`` stay on the CARLA side: values that are static are sent once at reset, values that are functions of ``t_capture``
are evaluated here when the frame is offered and sent with it, and the box functions (and the oracle) are called back over the same socket when
the server needs them (on this proxy's reader thread, so they must be thread-safe: read recorded state, not the live CARLA world).

Bridge overhead is logged apart from the arm's own times: each decision gets ``bridge = {in_ms (client send -> server receive), callback_ms and
n_callbacks (round trips the decision waited for, inside t_output - t_input), out_ms (server send -> client receive)}``. Times are
``time.monotonic()`` seconds, shared by both processes on one host. ``skipped`` adds this proxy's own overwritten frames to the server's.
"""
import json
import queue
import socket
import struct
import threading
import time

HEAD = struct.Struct("!IQ")
BOX_FUNCTIONS = ("edge_dist_m", "gap_m", "curb_dist_m", "range_m", "stop_line_dist_m")
BUILT_KEYS = ("pilot", "actions", "instruction")


def _jsonable(value):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError("not JSON serialisable: %r" % (value,))


def send_message(sock, header, payload=b""):
    data = json.dumps(header, default=_jsonable).encode()
    sock.sendall(HEAD.pack(len(data), len(payload)) + data)
    if payload:
        sock.sendall(payload)


def _read(sock, n):
    chunks = []
    while n:
        chunk = sock.recv(min(n, 1 << 20))
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def recv_message(sock):
    """``(header, payload)``, or None when the peer closed."""
    try:
        head_len, payload_len = HEAD.unpack(_read(sock, HEAD.size))
        return json.loads(_read(sock, head_len).decode()), _read(sock, payload_len)
    except (EOFError, ConnectionError, OSError):
        return None


class ArmProxy:
    """An Arm in another process. ``name`` is the arm the server builds (det, det_human0, det_human30, fm4b, fm9b, simlingo)."""

    def __init__(self, name, host="127.0.0.1", port=5600, clock=time.monotonic):
        self.name, self.host, self.port, self.clock = name, host, port, clock
        self._sock, self._send_lock = None, threading.Lock()
        self._done, self._errors, self._scene, self._oracle = queue.Queue(), [], {}, None
        self._cond, self._slot, self.client_skipped = threading.Condition(), None, 0
        self._threads, self._closed = [], threading.Event()

    def reset(self, built, seed, variant):
        self.close()
        self._closed, self._slot, self.client_skipped, self._errors, self._done = threading.Event(), None, 0, [], queue.Queue()
        self._scene, self._oracle = dict(built.get("scene") or {}), built.get("oracle")
        self._sock = socket.create_connection((self.host, self.port), timeout=30)
        self._sock.settimeout(None)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        header = {"op": "reset", "arm": self.name, "seed": seed, "variant": variant, "built": {k: built[k] for k in BUILT_KEYS if k in built},
                  "scene_static": {k: v for k, v in self._scene.items() if not callable(v)},
                  "scene_dynamic": [k for k, v in self._scene.items() if callable(v) and k not in BOX_FUNCTIONS],
                  "scene_box": [k for k, v in self._scene.items() if callable(v) and k in BOX_FUNCTIONS], "has_oracle": callable(self._oracle)}
        send_message(self._sock, header)
        self._threads = [threading.Thread(target=self._sender, daemon=True), threading.Thread(target=self._reader, daemon=True)]
        for thread in self._threads:
            thread.start()

    def on_frame(self, cam, t_capture, rgb):
        """Never blocks on the socket: a one-slot buffer, the newest frame wins (an overwritten one counts in ``client_skipped``)."""
        dynamic = {k: v(t_capture) for k, v in self._scene.items() if callable(v) and k not in BOX_FUNCTIONS}
        with self._cond:
            if self._slot is not None:
                self.client_skipped += 1
            self._slot = (cam, t_capture, rgb, dynamic)
            self._cond.notify()

    def poll(self, t_now):
        if self._errors:
            raise RuntimeError("arm server: %s" % self._errors[0])
        out = []
        while True:
            try:
                out.append(self._done.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self._closed.set()
        with self._cond:
            self._cond.notify_all()
        if self._sock is not None:
            try:
                with self._send_lock:
                    send_message(self._sock, {"op": "close"})
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._sock.close()
            self._sock = None
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads = []

    def _send(self, header, payload=b""):
        with self._send_lock:
            send_message(self._sock, header, payload)

    def _sender(self):
        while not self._closed.is_set():
            with self._cond:
                if self._slot is None:
                    self._cond.wait(0.05)
                slot, self._slot = self._slot, None
            if slot is None:
                continue
            cam, t_capture, rgb, dynamic = slot
            try:
                self._send({"op": "frame", "cam": cam, "t_capture": t_capture, "shape": list(rgb.shape), "scene": dynamic, "t_sent": self.clock()}, rgb.tobytes())
            except OSError:
                return

    def _reader(self):
        sock = self._sock
        while not self._closed.is_set():
            message = recv_message(sock)
            if message is None:
                return
            header, _ = message
            if header["op"] == "decision":
                decision = dict(header["decision"], skipped=header["decision"]["skipped"] + self.client_skipped)
                decision["bridge"] = dict(header["bridge"], out_ms=(self.clock() - header["t_sent"]) * 1000.0)
                self._done.put(decision)
            elif header["op"] == "call":
                try:
                    value = self._oracle(*header["args"]) if header["name"] == "oracle" else self._scene[header["name"]](*header["args"])
                    self._send({"op": "ret", "id": header["id"], "value": value})
                except Exception as exc:    # the callback's failure is the scenario's: report it and let the server fail the decision
                    self._errors.append("%s callback: %r" % (header["name"], exc))
                    self._send({"op": "ret", "id": header["id"], "error": repr(exc)})
            elif header["op"] == "error":
                self._errors.append(header["message"])
