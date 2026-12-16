"""Build results/summaries/sd_empirical_runs.csv and sd_empirical_table.csv from the SB / SB_long / Orin screens (non-SD data only).
    python -m runners.sd.build_empirical [--roots ROOT ...]"""
import argparse
import csv
import os

from runners.sd import empirical
from runners.paths import RESULTS, WT

DEFAULT_ROOTS = [RESULTS + "/SB", WT + "/sb/results/SB", WT + "/orin/results",
                 WT + "/sbl/results", WT + "/h100/results"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="*", default=DEFAULT_ROOTS)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(empirical.__file__), "..", "..", "results", "summaries"))
    a = ap.parse_args(argv)
    rows = empirical.scan_runs(a.roots)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sd_empirical_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, empirical.FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    table = empirical.build_table(rows)
    empirical.write_table(os.path.join(a.out, "sd_empirical_table.csv"), table)
    print("%d runs, %d cells" % (len(rows), len(table)))
    return rows, table


if __name__ == "__main__":
    main()
