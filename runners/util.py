"""Small helpers that were copied into several scripts: one definition each (standard library; numpy only inside ``pct``)."""
import csv
import hashlib
import os
import subprocess


def git_info(root):
    """``{hash, dirty}`` of the checkout at ``root`` (None values when git cannot say)."""
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", root] + list(a), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {"hash": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def load_samples(path):
    """The whitespace-separated numbers of a text file, as floats."""
    with open(path) as fh:
        return [float(x) for x in fh.read().split()]


def first_run(flags, k):
    """Index where the first run of ``k`` consecutive true flags starts, or None."""
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= k:
            return i - k + 1
    return None


def iou(a, b):
    """Intersection over union of two ``[x0, y0, x1, y1]`` boxes (0.0 for an empty union)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def pct(x, q):
    """The ``q``-th percentile of the numbers in ``x`` that are not None or NaN (NaN when there are none)."""
    import numpy as np
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    return float(np.percentile(x, q)) if len(x) else float("nan")


def read_csv(path):
    """The rows of a CSV file as dicts; [] when the file does not exist."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def as_float(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default
