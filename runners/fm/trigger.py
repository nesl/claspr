"""Brake trigger for FM rungs: brake when >= k positive detections fall inside a sliding window of
W seconds (event time = frame capture time). trigger='frames' keeps the Ch3 rule (k consecutive hits).
Local stand-in with the same semantics as the shared runners/trigger.py; switch to that when it lands."""
from collections import deque


class Trigger:
    def __init__(self, mode="window", k=3, window_s=0.3):
        self.mode, self.k, self.window_s = mode, k, window_s
        self.times = deque()
        self.consecutive = 0

    def update(self, hit, t):
        """Feed one frame outcome at event time t (s). Returns True when the brake condition holds."""
        if self.mode == "frames":
            self.consecutive = self.consecutive + 1 if hit else 0
            return self.consecutive >= self.k
        if hit:
            self.times.append(t)
        while self.times and t - self.times[0] > self.window_s + 1e-9:
            self.times.popleft()
        self.consecutive = len(self.times)
        return len(self.times) >= self.k

    def meta(self):
        return {"trigger": self.mode, "k": self.k, "window_s": self.window_s}
