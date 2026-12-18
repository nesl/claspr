"""The model-side half of the arm bridge: serves fm_loop arms over TCP to ``runners/arm_proxy.py`` (run it in the vLLM / YOLO26 environment).

    python -m runners.arm_server --port 5600 --weights yolo26m.pt [--vlm fm4b=<path> --vlm fm9b=<path>]

One connection is one arm: the client's ``reset`` names it (det, det_human0, det_human30, det_attr (C1 only), fm4b, fm9b) and the server builds it with ``factory(name)``.
The scenario's ``scene`` and ``oracle`` stay on the client: static values arrive with the reset, the values that are functions of ``t_capture`` with
each frame (kept by capture time while a decision may still ask for them), and the box functions and the oracle are called back over the socket.
Each decision is sent back with ``bridge = {in_ms, callback_ms, n_callbacks}`` (see arm_proxy.py); the client adds ``out_ms``.
"""
import argparse
import socket
import threading
import time

import numpy as np

from runners.arm_proxy import recv_message, send_message

KEEP_SNAPSHOTS = 256
GPU_SHARE = {"fm4b": 0.35, "fm9b": 0.55}   # both models stay resident on one 48 GB card; vLLM's default 0.9 would leave the second no memory
CALL_TIMEOUT_S = 10.0


class Connection:
    """One client: reads its messages, owns its arm, forwards the arm's decisions."""

    def __init__(self, sock, factory, clock=time.monotonic):
        self.sock, self.factory, self.clock = sock, factory, clock
        self._send_lock, self._calls, self._next_call = threading.Lock(), {}, 0
        self.snapshots, self.frames, self.call_log = {}, {}, []
        self.arm, self._stop = None, threading.Event()

    def send(self, header, payload=b""):
        with self._send_lock:
            send_message(self.sock, header, payload)

    def call(self, name, *args):
        """Ask the client for ``name(*args)`` and wait; the wait is logged so it can be taken out of the decision time."""
        with self._send_lock:
            self._next_call += 1
            ident = self._next_call
        slot = {"event": threading.Event()}
        self._calls[ident] = slot
        t0 = self.clock()
        self.send({"op": "call", "id": ident, "name": name, "args": list(args)})
        if not slot["event"].wait(CALL_TIMEOUT_S):
            raise TimeoutError("client did not answer %s" % name)
        self.call_log.append((t0, self.clock()))
        if "error" in slot:
            raise RuntimeError("client %s failed: %s" % (name, slot["error"]))
        return slot["value"]

    def _built(self, header):
        scene = dict(header["scene_static"])
        for key in header["scene_dynamic"]:
            scene[key] = lambda t, key=key: self.snapshots[t][key]
        for key in header["scene_box"]:
            scene[key] = lambda box, t, key=key: self.call(key, list(box), t)
        built = dict(header["built"], scene=scene)
        if header["has_oracle"]:
            built["oracle"] = lambda t: self.call("oracle", t)
        return built

    def _forward(self):
        while not self._stop.is_set():
            try:
                decisions = self.arm.poll(0.0)
            except RuntimeError as exc:         # the arm's worker failed: tell the client and stop
                self.send({"op": "error", "message": str(exc)})
                return
            for decision in decisions:
                frame = self.frames.get(decision["t_capture"], (decision["t_input"], 0.0))
                calls = [(a, b) for a, b in self.call_log if decision["t_input"] <= a and b <= decision["t_output"]]
                self.send({"op": "decision", "decision": decision, "t_sent": self.clock(),
                           "bridge": {"in_ms": frame[1], "callback_ms": sum(b - a for a, b in calls) * 1000.0, "n_callbacks": len(calls)}})
            time.sleep(0.001)

    def serve(self):
        try:
            while True:
                message = recv_message(self.sock)
                if message is None:
                    break
                header, payload = message
                op = header["op"]
                if op == "reset":
                    self._close_arm()
                    self.arm = self.factory(header["arm"])
                    self.arm.reset(self._built(header), header["seed"], header["variant"])
                    self._stop = threading.Event()
                    threading.Thread(target=self._forward, daemon=True).start()
                elif op == "frame":
                    t = header["t_capture"]
                    self.snapshots[t] = header["scene"]
                    self.frames[t] = (self.clock(), (self.clock() - header["t_sent"]) * 1000.0)
                    for table in (self.snapshots, self.frames):
                        while len(table) > KEEP_SNAPSHOTS:
                            table.pop(next(iter(table)))
                    self.arm.on_frame(header["cam"], t, np.frombuffer(payload, np.uint8).reshape(header["shape"]))
                elif op == "ret":
                    slot = self._calls.pop(header["id"])
                    slot.update({k: header[k] for k in ("value", "error") if k in header})
                    slot["event"].set()
                elif op == "close":
                    break
        except Exception as exc:        # a failed reset or frame is the client's to see
            try:
                self.send({"op": "error", "message": repr(exc)})
            except OSError:
                pass
        finally:
            self._close_arm()
            self.sock.close()

    def _close_arm(self):
        self._stop.set()
        if self.arm is not None:
            self.arm.close()
            self.arm = None


def serve(factory, host="127.0.0.1", port=5600, ready=None):
    """Accept connections until the process is stopped; ``ready`` (an Event) is set with ``ready.port`` once listening."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(4)
    if ready is not None:
        ready.port = listener.getsockname()[1]
        ready.set()
    while True:
        sock, _ = listener.accept()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=Connection(sock, factory).serve, daemon=True).start()


def build_factory(weights, vlm_paths):
    """Arms over one shared YOLO26m and one shared copy of each VLM, loaded when first asked for."""
    from runners import fm_loop
    detector = fm_loop.yolo26m_fp16(weights) if weights else None
    loaded = {}

    def load_vlm(name):
        if name not in loaded:
            from transformers import AutoProcessor
            from vllm import LLM, SamplingParams
            processor = AutoProcessor.from_pretrained(vlm_paths[name])
            llm = LLM(model=vlm_paths[name], max_model_len=4096, limit_mm_per_prompt={"image": 1}, dtype="bfloat16", enable_prefix_caching=True,
                      gpu_memory_utilization=GPU_SHARE[name])

            def build_prompt(text):
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
                return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            loaded[name] = (llm, processor.tokenizer, SamplingParams, build_prompt)
        return loaded[name]

    def factory(name):
        if name in ("fm4b", "fm9b"):
            return fm_loop.make_arm(name, vlm={name: load_vlm(name)})
        return fm_loop.make_arm(name, detector=detector)
    return factory


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--weights", help="YOLO26m .pt for the det arms")
    parser.add_argument("--vlm", action="append", default=[], metavar="ARM=PATH", help="fm4b=<model dir> or fm9b=<model dir>")
    args = parser.parse_args()
    serve(build_factory(args.weights, dict(v.split("=", 1) for v in args.vlm)), args.host, args.port)
