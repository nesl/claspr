import hashlib
import os

import numpy as np

from runners.depth_dump import DepthDump


def test_dump_stride_limit_and_manifest(tmp_path):
    d = DepthDump(str(tmp_path), n=3, stride=2)
    saved = [d.add(k, np.full((4, 5), k, dtype=np.float64)) for k in range(10)]
    assert saved == [True, False, True, False, True, False, False, False, False, False]
    d.close({0: {"dist": 1.5}, 2: {"dist": 2.5}})
    a = np.load(tmp_path / "depth_000002.npy")
    assert a.dtype == np.float32 and a.shape == (4, 5) and a[0, 0] == 2
    lines = open(tmp_path / "manifest.sha256").read().split("\n")[:-1]
    assert len(lines) == 4                      # 3 frames + gt.csv
    for ln in lines:
        h, f = ln.split("  ")
        assert hashlib.sha256(open(os.path.join(tmp_path, f), "rb").read()).hexdigest() == h
    assert "dist" in open(tmp_path / "gt.csv").readline()
