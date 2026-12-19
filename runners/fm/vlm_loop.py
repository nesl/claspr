"""Replay one saved SB sequence through a yes/no VLM backend as a 10 Hz brake loop (no CARLA, no network).

The backend is any runners.fm.backends backend in decision mode: detect(frame) -> (boxes, timings), a box meaning
'yes'. Like the Class B client it keeps one request in flight: the next frame processed is the first one captured
after the previous answer arrived, so a slow model skips frames. Time is virtual (capture_sim plus the measured
call time), nothing sleeps. Brake = the first of N consecutive 'yes' answers.

    python -m runners.fm.vlm_loop SEQ_DIR OUT.csv --backend qwen35_0.8b [--n 3]
    python -m runners.fm.vlm_loop SEQ_DIR OUT.csv --backend mock --latency-ms 80 --yes-from 20
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from PIL import Image

FIELDS = ["cap_idx", "t_capture_s", "yes", "ttft_ms", "total_ms", "t_answer_s", "dist_cam_surface_m"]


class MockBackend:
    """Canned answers (frame call i answers yes when i >= yes_from) after a fixed latency, for tests and dry runs."""
    name = "mock"

    def __init__(self, yes_from=0, latency_ms=0.0):
        self.yes_from, self.latency_ms, self.calls = yes_from, latency_ms, 0

    def detect(self, frame):
        yes = self.calls >= self.yes_from
        self.calls += 1
        time.sleep(self.latency_ms / 1000)
        h, w = frame.shape[:2]
        return ([{"cls": "car", "conf": 1.0, "x1": 0.0, "y1": 0.0, "x2": float(w), "y2": float(h)}] if yes else []), \
            {"preprocess_ms": 0.0, "prefill_ms": self.latency_ms}


def dist_of(row):
    """``dist_cam_surface_m`` of a gt row; a negative sequence has no actor, so the field is blank: NaN."""
    return float(row["dist_cam_surface_m"] or "nan")


def replay(seq_dir, backend, n=3):
    """Per-answer rows and the brake summary for the sequence in ``seq_dir`` (cap_NNNNN.png + gt_frames.csv)."""
    gt = list(csv.DictReader(open(os.path.join(seq_dir, "gt_frames.csv"))))
    t0 = float(gt[0]["capture_sim"])
    rows, free, streak, brake = [], 0.0, 0, None
    for r in gt:
        t = float(r["capture_sim"]) - t0
        if t < free:
            continue
        frame = np.array(Image.open(os.path.join(seq_dir, "cap_%05d.png" % int(r["cap_idx"]))).convert("RGB"))
        s = time.perf_counter()
        boxes, tim = backend.detect(frame)
        total = (time.perf_counter() - s) * 1000
        free = t + total / 1000
        yes = bool(boxes)
        rows.append({"cap_idx": int(r["cap_idx"]), "t_capture_s": round(t, 4), "yes": int(yes),
                     "ttft_ms": round(tim.get("preprocess_ms", 0.0) + tim.get("prefill_ms", total), 3),
                     "total_ms": round(total, 3), "t_answer_s": round(free, 4),
                     "dist_cam_surface_m": dist_of(r)})
        streak = streak + 1 if yes else 0
        if streak >= n and brake is None:
            # the ego keeps moving while the answer is on its way: also give the distance at the next frame after it
            late = next((dist_of(g) for g in gt if float(g["capture_sim"]) - t0 >= free), None)
            brake = {"brake_cap_idx": rows[-1]["cap_idx"], "brake_dist_m": rows[-1]["dist_cam_surface_m"],
                     "brake_dist_at_answer_m": late}
    return rows, dict({"n_answers": len(rows), "n_frames": len(gt), "n": n, "brake": brake is not None},
                      **(brake or {}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seq_dir")
    p.add_argument("out_csv")
    p.add_argument("--backend", required=True, help="a runners.fm.backends name, or mock")
    p.add_argument("--n", type=int, default=3, help="consecutive yes answers that make the brake")
    p.add_argument("--latency-ms", type=float, default=0.0, help="mock only")
    p.add_argument("--yes-from", type=int, default=0, help="mock only: first answer index that is yes")
    a = p.parse_args()
    if a.backend == "mock":
        be = MockBackend(a.yes_from, a.latency_ms)
    else:
        from runners.fm.backends import make_backend
        be = make_backend(a.backend).load()
        be.warmup()
    rows, summary = replay(a.seq_dir, be, a.n)
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(summary, backend=a.backend)))


if __name__ == "__main__":
    main()
