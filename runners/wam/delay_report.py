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
