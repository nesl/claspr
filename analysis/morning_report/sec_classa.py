"""Class A (surveillance) tiers: cloud / edge / device YOLO11m / device YOLO11n."""
from . import common as C

TIERS = ["cloud", "edge", "device_yolo11m", "device_yolo11n"]
METRICS = [
    ("first detection, distance to centre at capture (m)", "first detection dist (m)", 1),
    ("confirmed detection, distance to centre at capture (m)", "confirmed detection dist (m)", 1),
    ("speed MAE (m/s)", "speed MAE, depth (m/s)", 3),
    ("speed bias (est - true, m/s)", "speed bias, depth (m/s)", 3),
    ("ground-plane MAE, plane = road mesh z 0.22 (m/s)", "speed MAE, ground plane (m/s)", 3),
    ("ground-plane bias, plane = road mesh z 0.22 (m/s)", "speed bias, ground plane (m/s)", 3),
    ("speed estimates per run", "speed estimates / run", 1),
    ("e2e latency mean (ms)", "e2e mean (ms) [not like-for-like]", 1),
    ("e2e latency p90 (ms)", "e2e p90 (ms) [not like-for-like]", 1),
    ("RGB/depth pairs rejected (frame/timestamp/pose mismatch)", "pairs rejected / run", 2),
]


def build():
    rows = C.load("class_a_results.csv")
    idx = {(r["metric"], r["tier"]): r for r in rows}
    out = ["## Class A tiers (5 reps each, mean +- sd, n per cell)\n"]
    tab = []
    for key, label, d in METRICS:
        cells = []
        for t in TIERS:
            r = idx.get((key, t))
            cells.append("%s (n=%s)" % (C.pm(r["mean"], r["sd"], d), r["n"]) if r else C.NYET)
        tab.append([label] + cells)
    out.append(C.md(["metric"] + TIERS, tab))
    out.append("Caveat: e2e is NOT like-for-like. Cloud/edge send raw BGR+depth over localhost; device e2e covers client -> proxy -> JPEG -> Orin -> proxy "
               "(includes the real-link round trip). Compare detection distance and speed error across tiers, not e2e.\n")
    out.append(C.src("class_a_results.csv") + "\n")
    out.append(C.NARR + " (reading: 1-2 lines on tier ordering of first detection and speed error)\n")
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
