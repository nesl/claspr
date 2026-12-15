"""Brake trigger rules for the detector, as a small pure class (no I/O, no clocks).

time_window (default): fire when at least k positive detections have frame times within a sliding
    window of W seconds (the span between the earliest counted frame and the newest is <= W). Frame time is the
    CAPTURE wall time of the frame (the client stamps every frame with `time.time()` in the camera callback,
    same host as the server, so no clock offset). Capture time is used rather than server receipt time so
    that queueing and network delay do not change which frames count together, and so that the rule is
    the same for every send policy. Consequence: with sparse sending (for example 6 fps under latest_only,
    spacing about 167 ms) three hits span about 333 ms and do not fit in 0.3 s, so the trigger waits for a
    pair of closely spaced frames; this is intended behaviour of the rule, not a bug.
frames_3: Ch3 parity, k consecutive positive frames (a negative frame resets the count). Frame time unused.

Usage: t = Trigger("time_window", k=3, window_s=0.3); fired = t.update(capture_wall, hit, frame_id);
t.hit_ids() lists the frame ids that make up the firing set (first element = first detection).
"""
from collections import deque

KINDS = ("time_window", "frames_3")


class Trigger:
    def __init__(self, kind="time_window", k=3, window_s=0.3):
        if kind not in KINDS:
            raise ValueError("unknown trigger %r (expected one of %s)" % (kind, KINDS))
        self.kind, self.k, self.window_s = kind, int(k), float(window_s)
        self.hits = deque()          # (time, frame_id) of counted positive frames

    def update(self, t, hit, frame_id=None):
        """Feed one processed frame (capture time t in seconds, hit = positive detection). Returns True when the
        trigger fires on this frame."""
        if self.kind == "frames_3":
            if hit:
                self.hits.append((t, frame_id))
            else:
                self.hits.clear()
            return len(self.hits) >= self.k
        if hit:
            self.hits.append((t, frame_id))
        while self.hits and t - self.hits[0][0] > self.window_s + 1e-9:
            self.hits.popleft()
        return len(self.hits) >= self.k

    def hit_ids(self):
        return [f for _, f in self.hits]

    def describe(self):
        return {"trigger": self.kind, "k": self.k, "window_s": self.window_s if self.kind == "time_window" else None,
                "frame_time": "capture_wall" if self.kind == "time_window" else None}
