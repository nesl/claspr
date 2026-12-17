"""Save a few float32 depth frames (metres) with ground-truth fields and a sha256 manifest."""
import csv
import hashlib
import os
import threading

import numpy as np


class DepthDump:
    def __init__(self, out_dir, n, stride=1):
        self.dir, self.n, self.stride = out_dir, n, stride
        self.seen = 0
        self.names = []
        self.lock = threading.Lock()
        os.makedirs(out_dir, exist_ok=True)

    def add(self, key, depth_m):
        """Keep every `stride`-th frame offered, up to n frames. Returns True if this frame was saved."""
        with self.lock:
            take = len(self.names) < self.n and self.seen % self.stride == 0
            self.seen += 1
            if not take:
                return False
            name = "depth_%06d.npy" % key
            np.save(os.path.join(self.dir, name), np.asarray(depth_m, dtype=np.float32))
            self.names.append((key, name))
        return True

    def close(self, gt_rows):
        """gt_rows: key -> dict of ground-truth fields. Writes gt.csv and manifest.sha256 (sha256sum format)."""
        rows = [dict(key=k, file=f, **(gt_rows.get(k) or {})) for k, f in self.names]
        if rows:
            cols = list(rows[0])
            for r in rows:
                cols += [c for c in r if c not in cols]
            with open(os.path.join(self.dir, "gt.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, restval="")
                w.writeheader()
                w.writerows(rows)
        files = sorted(f for f in os.listdir(self.dir) if f != "manifest.sha256")
        with open(os.path.join(self.dir, "manifest.sha256"), "w") as fh:
            for f in files:
                fh.write("%s  %s\n" % (hashlib.sha256(open(os.path.join(self.dir, f), "rb").read()).hexdigest(), f))
