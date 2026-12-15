"""Brake trigger rules for the detector, as a small pure class (no I/O, no clocks).

time_window (default): fire when at least k positive detections have frame times within a sliding
    window of W seconds (the span between the earliest counted frame and the newest is <= W). Frame time is the
    CAPTURE wall time of the frame (the client stamps every frame with `time.time()` in the camera callback,
    same host as the server, so no clock offset). Capture time is used rather than server receipt time so
    that queueing and network delay do not change which frames count together, and so that the rule is
    the same for every send policy. Default k=2, W=0.5 s (two positives within half a second). With sparse
    sending (e.g. 3 fps) two hits may not fit in W, so the trigger waits for a close pair; with k=3, W=0.3 s
    and 6-7 fps sending three hits (span about 330 ms) never fit.
time_window_rate: same rule with a rate-aware window, W = max(W_floor, 1.2 * (k-1) * p90 of the inter-result interval of the
    active rung), p90 over the last 20 results (W = W_floor until 5 results exist). The inter-result interval is the time
    between consecutive results leaving the server (the update() call times, or `now` if given), a proxy for the interval the
    client sees (network jitter is not included). With k=2 this makes two hits one result apart always fit (as long as the
    p90 interval stays in range), whatever the rung speed. The W used for each frame is `last_window` (logged by the servers).
frames_3: Ch3 parity, k consecutive positive frames (a negative frame resets the count). Frame time unused.

Usage: t = Trigger("time_window", k=2, window_s=0.5); fired = t.update(capture_wall, hit, frame_id);
t.hit_ids() lists the frame ids that make up the firing set (first element = first detection).
"""
import time
from collections import deque

import numpy as np

KINDS = ("time_window", "time_window_rate", "frames_3", "dnn_era")
ALIASES = {"dnn_era": "time_window"}   # dnn_era = the fixed-window condition: time_window, k=2, W=0.5 s
RATE_FACTOR = 1.2        # W = max(W_floor, RATE_FACTOR * (k-1) * p90 inter-result interval)
RATE_TRAIL = 20          # results in the trailing window for the p90
RATE_MIN_RESULTS = 5     # below this many results W falls back to the floor


class Trigger:
    def __init__(self, kind="time_window", k=2, window_s=0.5):
        if kind not in KINDS:
            raise ValueError("unknown trigger %r (expected one of %s)" % (kind, KINDS))
        self.name = kind
        kind = ALIASES.get(kind, kind)
        self.kind, self.k, self.window_s = kind, int(k), float(window_s)
        self.hits = deque()          # (time, frame_id) of counted positive frames
        self.results = deque(maxlen=RATE_TRAIL + 1)   # server result times (rate-aware window)
        self.last_window = self.window_s if kind != "frames_3" else None

    def window(self):
        """Window (s) for the next frame."""
        if self.kind != "time_window_rate" or len(self.results) < RATE_MIN_RESULTS:
            return self.window_s
        iv = np.diff(np.array(self.results))
        return max(self.window_s, RATE_FACTOR * (self.k - 1) * float(np.percentile(iv, 90)))

    def update(self, t, hit, frame_id=None, now=None):
        """Feed one processed frame (capture time t in seconds, hit = positive detection). Returns True when the
        trigger fires on this frame."""
        if self.kind == "frames_3":
            if hit:
                self.hits.append((t, frame_id))
            else:
                self.hits.clear()
            return len(self.hits) >= self.k
        w = self.window()
        self.last_window = w
        if self.kind == "time_window_rate":
            self.results.append(time.time() if now is None else now)   # after computing W: intervals of earlier results only
        if hit:
            self.hits.append((t, frame_id))
        while self.hits and t - self.hits[0][0] > w + 1e-9:
            self.hits.popleft()
        return len(self.hits) >= self.k

    def hit_ids(self):
        return [f for _, f in self.hits]

    def describe(self):
        tw = self.kind != "frames_3"
        d = {"trigger": self.kind, "trigger_name": self.name, "k": self.k, "window_s": self.window_s if tw else None,
             "frame_time": "capture_wall" if tw else None}
        if self.kind == "time_window_rate":
            d["window_rule"] = "max(window_s, %.1f*(k-1)*p90 inter-result interval, last %d results, floor until %d results)" % (
                RATE_FACTOR, RATE_TRAIL, RATE_MIN_RESULTS)
        return d
