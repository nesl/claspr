"""Derive delay-trace files (one RTT in ms per line) from the Ch3 RTT probe logs.

usage: python -m analysis.make_traces --wifi rtt_log.csv --fiveg-raw rtt_log_5G.csv \
           --fiveg-norm rtt_log_5G_normalized.csv --out configs/network/traces
Only the 20480-byte probe rows are used, in file order.
"""
import argparse, csv, hashlib, json, os, statistics

PROBE_BYTES = "20480"


def read_rtts(path):
    with open(path, newline="") as fh:
        return [float(r["rtt_ms"]) for r in csv.DictReader(fh) if r["size_bytes"] == PROBE_BYTES]


def pct(xs, q):
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wifi", required=True)
    ap.add_argument("--fiveg-raw", required=True)
    ap.add_argument("--fiveg-norm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for name, src in (("wifi", a.wifi), ("5g", a.fiveg_norm), ("public_cloud", a.fiveg_raw)):
        xs = read_rtts(src)
        with open(os.path.join(a.out, name + ".txt"), "w") as fh:
            fh.write("\n".join("%.3f" % x for x in xs) + "\n")
        summary[name] = {"source_md5": md5(src), "n": len(xs),
                         **{"p%d" % q: round(pct(xs, q), 2) for q in (10, 50, 90, 99)},
                         "max": round(max(xs), 2), "mean": round(statistics.fmean(xs), 2)}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
