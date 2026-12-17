"""Recorded-trace links for the Ch3 re-validation: delay of one message = RTT/2 + transfer + outage wait.

Ch3 links (wifi raw, 5G raw, 5G normalized) and the on-prem wired edge (recorded wired-link ping trace): a recorded RTT of a 20480 B probe per sample (`runners.netdelay.DelayTrace`);
a message of n bytes adds (n - 20480) / bandwidth, a message of 20480 B or less is the RTT/2 alone (replies, controls).
"5G" link (published Irish 5G driving sessions): per-second uplink = the dataset DL_bitrate scaled so the pooled median is
`anchor_mbps` (13.6), optional cap; RTT per second drawn from the session's own pings, pooled pings of the other sessions
for a session without pings (flagged `rtt_borrowed`); an empty second (no row) or a zero rate is an outage and a message
waits for the next second with a rate. The dataset is read with the COVEX loader (env COVEX_REPO = its checkout).

    python -m analysis.net_traces build SESSIONS_DIR OUT.csv [--anchor-mbps 13.6] [--seed 0]
"""
import argparse
import csv
import importlib.util
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

from runners.netdelay import DelayTrace

PROBE_BYTES = 20480
BASE = Path(__file__).resolve().parent.parent / "configs/network/traces"
CH3 = {"wifi": ("wifi.txt", 11.478), "5g_raw": ("public_cloud.txt", 0.526), "5g_norm": ("5g.txt", 0.526),
       "edge": ("edge_lan.txt", 1000.0)}   # on-prem wired edge: recorded wired-link RTT, transfer negligible


class Ch3Link:
    def __init__(self, name, seed=0):
        trace, self.mbps = CH3[name]
        self.trace = DelayTrace(str(BASE / trace), seed)

    def delay(self, t, nbytes, direction):
        """One-way delay in s of a message of nbytes sent at time t (t is unused: the trace is a sequence)."""
        d = self.trace.next(direction)[0] / 1000.0
        return d + max(0, nbytes - PROBE_BYTES) * 8 / (self.mbps * 1e6)


class FiveGLink:
    """Time-varying link over the per-second series written by `build`."""

    def __init__(self, csv_path, seed=0, cap_mbps=None):
        by = {}
        for r in csv.DictReader(open(csv_path)):
            by.setdefault(r["session"], []).append(r)
        rng = random.Random(seed)
        self.sess = by[sorted(by)[rng.randrange(len(by))]]   # one session per run (seeded), then wrap in it
        self.start = rng.randrange(len(self.sess))
        self.mbps = [min(float(r["uplink_mbps"]), cap_mbps) if cap_mbps else float(r["uplink_mbps"]) for r in self.sess]
        self.rtt = [float(r["rtt_ms"]) for r in self.sess]
        self.borrowed = [r["rtt_borrowed"] == "1" for r in self.sess]
        self.used_borrowed = False
        self.outage_s = 0.0

    def delay(self, t, nbytes, direction):
        n = len(self.sess)
        pos = self.start + t
        i = int(pos) % n
        wait, k = 0.0, 0
        while self.mbps[i] <= 0 and k < n:       # outage: wait for the next second with a rate
            i, k = (i + 1) % n, k + 1
            wait = k - (pos % 1.0)
        self.outage_s += wait
        self.used_borrowed |= self.borrowed[i]
        tx = nbytes * 8 / (self.mbps[i] * 1e6) if direction == "up" and nbytes > PROBE_BYTES else 0.0
        return wait + self.rtt[i] / 2000.0 + tx


def link(name, seed=0, series=None, cap_mbps=None):
    if name == "5g":
        return FiveGLink(series, seed, cap_mbps)
    return Ch3Link(name, seed)


def load_covex(repo=None):
    repo = repo or os.environ["COVEX_REPO"]
    spec = importlib.util.spec_from_file_location("e31", Path(repo) / "experiments/cost/e31_network.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _column(e31, path, column, tmp):
    """COVEX load_session reads DL_bitrate; present it a copy of the file with `column` in that place."""
    dst = Path(tmp) / Path(path).name
    with open(path) as fi, open(dst, "w", newline="") as fo:
        rd = csv.DictReader(fi)
        wr = csv.DictWriter(fo, rd.fieldnames)
        wr.writeheader()
        for row in rd:
            row["DL_bitrate"] = row[column]
            wr.writerow(row)
    return e31.load_session(dst)


def build(sessions_dir, out, anchor_mbps=13.6, seed=0, e31=None):
    """Write session,t,uplink_mbps,rtt_ms,rtt_borrowed,outage for every second of every session."""
    e31 = e31 or load_covex()
    files = sorted(Path(sessions_dir).glob("*.csv"))
    sess, pooled = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            bins, bw, state, _ = e31.load_session(f)
            ping = _column(e31, f, "PINGAVG", tmp)[1]
            sess.append((f.stem, bins, bw / 1000.0, state, ping))   # kbit/s -> Mbit/s
    allbw = np.concatenate([b[(s == 1) & ~np.isnan(b) & (b > 0)] for _, _, b, s, _ in sess])
    scale = anchor_mbps / float(np.median(allbw))
    own = {n: np.array([]) if ping is None else ping[~np.isnan(ping)] for n, _, _, _, ping in sess}
    rng = random.Random(seed)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "t", "uplink_mbps", "rtt_ms", "rtt_borrowed", "outage"])
        for n, bins, bw, state, _ in sess:
            borrowed = len(own[n]) == 0
            pool = np.concatenate([v for m, v in own.items() if m != n]) if borrowed else own[n]
            for t, b, s in zip(bins, bw, state):
                up = b * scale if (s == 1 and not np.isnan(b) and b > 0) else 0.0
                w.writerow([n, int(t), "%.4f" % up, "%.1f" % float(rng.choice(list(pool))), int(borrowed), int(up == 0.0)])
    return scale


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("sessions_dir")
    ap.add_argument("out")
    ap.add_argument("--anchor-mbps", type=float, default=13.6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("scale %.4f" % build(a.sessions_dir, a.out, a.anchor_mbps, a.seed))
