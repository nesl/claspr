"""Trace-driven delay line.

Format-compatible with NetWaggle `kind: trace`: one value in ms per line,
cycled in order. Differences: the start index is chosen from the run seed, one
cursor per direction, and every applied delay is logged to delays.csv.
Delays are applied without blocking the caller (messages are held and released
in order), so the simulation loop keeps running while a message is in flight.
"""
import csv
import heapq
import random
import threading
import time


class DelayTrace:
    def __init__(self, path, seed=0, random_start=True, split=0.5):
        if path is None:
            self.vals = None
            self.start = 0
            return
        with open(path) as fh:
            self.vals = [float(x) for x in fh.read().split()]
        if not self.vals:
            raise ValueError("empty delay trace: %s" % path)
        rng = random.Random(seed)
        self.start = rng.randrange(len(self.vals)) if random_start else 0
        # independent cursors per direction, far apart so up/down are not correlated
        self.cursor = {"up": self.start, "down": (self.start + len(self.vals) // 2) % len(self.vals)}
        self.split = split
        self.lock = threading.Lock()

    def next(self, direction):
        """Return (one_way_delay_ms, trace_index)."""
        if self.vals is None:
            return 0.0, -1
        with self.lock:
            i = self.cursor[direction]
            self.cursor[direction] = (i + 1) % len(self.vals)
        return max(0.0, self.vals[i] * self.split), i


class DelayLog:
    FIELDS = ["msg_id", "direction", "t_wall", "delay_ms", "trace_idx"]

    def __init__(self, path):
        self.fh = open(path, "w", newline="")
        self.w = csv.writer(self.fh)
        self.w.writerow(self.FIELDS)
        self.lock = threading.Lock()

    def write(self, msg_id, direction, t_wall, delay_ms, idx):
        with self.lock:
            self.w.writerow([msg_id, direction, "%.6f" % t_wall, "%.3f" % delay_ms, idx])

    def close(self):
        self.fh.close()


class DelayedPipe:
    """Holds items and delivers them in order after the traced delay.

    put(item) returns immediately; deliver(item) is called from a worker thread
    at release time. Release times are monotone, so ordering is preserved.
    """

    def __init__(self, trace, direction, log, deliver):
        self.trace, self.direction, self.log, self.deliver = trace, direction, log, deliver
        self.heap, self.cv, self.n = [], threading.Condition(), 0
        self.last_release = 0.0
        self.closed = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def put(self, item, msg_id=None):
        now = time.time()
        delay_ms, idx = self.trace.next(self.direction)
        release = max(now + delay_ms / 1000.0, self.last_release)
        self.last_release = release
        if self.log is not None:
            self.log.write(msg_id if msg_id is not None else self.n, self.direction, now, delay_ms, idx)
        with self.cv:
            heapq.heappush(self.heap, (release, self.n, item))
            self.n += 1
            self.cv.notify()
        return delay_ms

    def _run(self):
        while True:
            with self.cv:
                while not self.heap and not self.closed:
                    self.cv.wait()
                if self.closed and not self.heap:
                    return
                release, _, item = self.heap[0]
                wait = release - time.time()
                if wait > 0:
                    self.cv.wait(timeout=wait)
                    continue
                heapq.heappop(self.heap)
            try:
                self.deliver(item)
            except Exception:
                # e.g. the peer already closed after issuing the brake; keep the worker alive
                self.errors = getattr(self, "errors", 0) + 1

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.th.join(timeout=5)
