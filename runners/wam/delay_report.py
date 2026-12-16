"""Aggregate metrics.csv of delay_test into a markdown table per d."""
import csv
import sys

import numpy as np


def main(d):
    rows = list(csv.DictReader(open(f"{d}/metrics.csv")))
    ds = sorted({int(r["d_ms"]) for r in rows})
    runs = sorted({r["run"] for r in rows})
    keys = ["ade1", "ade2", "ade3", "fde1", "fde2", "fde3"]
    print(f"n runs={len(runs)}, n (run,act) samples per d={len([r for r in rows if int(r['d_ms'])==ds[0]])}\n")
    for who in ("epona", "cv"):
        print(f"### {who}: median [IQR] in m (NaN = horizon not covered by stale plan), n valid\n")
        print("| d ms | " + " | ".join(keys) + " | lon3 | lat3 |")
        print("|---|" + "---|" * (len(keys) + 2))
        for dd in ds:
            sel = [r for r in rows if int(r["d_ms"]) == dd]
            cells = []
            for k in keys + ["lon3", "lat3"]:
                v = np.array([float(r[f"{who}_{k}"]) for r in sel])
                if k in ("lon3", "lat3"):
                    v = np.abs(v)
                v = v[~np.isnan(v)]
                cells.append("nan" if len(v) == 0 else
                             f"{np.median(v):.2f} [{np.percentile(v,25):.2f},{np.percentile(v,75):.2f}] n={len(v)}")
            print(f"| {dd} | " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main(sys.argv[1])


def paired(d):
    """Median paired increase of fde1/ade1 relative to d=0 on the same (run, actuation) sample."""
    rows = list(csv.DictReader(open(f"{d}/metrics.csv")))
    base = {(r["run"], r["act_row"]): r for r in rows if int(r["d_ms"]) == 0}
    print("| d ms | who | median paired delta ADE1 (m) | median paired delta FDE1 (m) | n |\n|---|---|---|---|---|")
    for dd in sorted({int(r["d_ms"]) for r in rows} - {0}):
        for who in ("epona", "cv"):
            a1, f1 = [], []
            for r in rows:
                if int(r["d_ms"]) != dd:
                    continue
                b = base.get((r["run"], r["act_row"]))
                x, y = float(r[f"{who}_ade1"]), float(b[f"{who}_ade1"])
                u, v = float(r[f"{who}_fde1"]), float(b[f"{who}_fde1"])
                if not (np.isnan(x) or np.isnan(u)):
                    a1.append(x - y); f1.append(u - v)
            print(f"| {dd} | {who} | {np.median(a1):.2f} | {np.median(f1):.2f} | {len(a1)} |")


if __name__ == "__main__" and len(sys.argv) > 2:
    paired(sys.argv[1])
