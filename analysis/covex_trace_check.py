"""Reproduce the COVEX 5G percentiles with COVEX's own loader, per column.

Usage: covex_trace_check.py COVEX_REPO_DIR
COVEX load_session reads the DL_bitrate column; the other columns are read by
presenting it a copy of each CSV with that column swapped in.
"""
import csv
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np


def load_covex(repo):
    spec = importlib.util.spec_from_file_location("e31", Path(repo) / "experiments/cost/e31_network.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def swapped(src, column, tmp):
    dst = Path(tmp) / src.name
    with open(src) as fi, open(dst, "w", newline="") as fo:
        rd = csv.DictReader(fi)
        wr = csv.DictWriter(fo, rd.fieldnames)
        wr.writeheader()
        for row in rd:
            row["DL_bitrate"] = row[column]
            wr.writerow(row)
    return dst


def pct(x):
    return [float(np.percentile(x, q)) for q in (5, 10, 50, 90)]


def main(repo):
    e31 = load_covex(repo)
    files = sorted((e31.IRISH5G_DIR / "Download/Driving").glob("*.csv"))
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for col in ("DL_bitrate", "UL_bitrate", "PINGAVG"):
            vals, outage, total = [], 0, 0
            for f in files:
                src = f if col == "DL_bitrate" else swapped(f, col, tmp)
                _, v, state, cell = e31.load_session(src)
                total += len(v)
                outage += int((cell == -1).sum())
                keep = (state == 1) & ~np.isnan(v) & (v > 0)
                vals.append(v[keep])
            v = np.concatenate(vals)
            scale = 1000.0 if col != "PINGAVG" else 1.0
            out[col] = (len(files), total, outage, len(v), [p / scale for p in pct(v)])
    for col, (nf, total, outage, n, p) in out.items():
        unit = "ms" if col == "PINGAVG" else "Mbit/s"
        print("%s files=%d seconds=%d cell_-1=%d n_used=%d p5/p10/p50/p90 (%s)=%s"
              % (col, nf, total, outage, n, unit, " ".join("%.3f" % x for x in p)))


if __name__ == "__main__":
    main(sys.argv[1])
