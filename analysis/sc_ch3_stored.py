"""Statistics of the stored Ch3 Class C result files (read from the flash container pylot2, read-only).

Each file has lines '<sim_ms> <name> <value>' with names actual_distance (centre to centre, m),
perceived_distance (m, DeepSORT runs only) and acceleration (PID output, controller units).
Usage: python -m analysis.sc_ch3_stored > results/summaries/class_c_ch3_stored.csv
"""
import csv
import statistics as st
import subprocess
import sys

DIR = "/home/erdos/workspace/pylot/carla_wrapper"
FILES = ["pid_sort", "mpc_sort", "pid_deepsort", "mpc_deepsort2", "mpc_deepsort3", "sort-pid-wl", "sort-mpc-wl",
         "deepsort-pid-wl", "deepsort-mpc-wl", "pid_local_local_15_15_15", "pid_cloud_local_15_15_15",
         "mpc_cloud_cloud_15_15_15", "mpc_local_cloud_15_15_15"]


def load(name):
    txt = subprocess.check_output(["docker", "exec", "pylot2", "cat", "%s/%s.txt" % (DIR, name)]).decode()
    a, p, acc = {}, {}, {}
    for l in txt.splitlines():
        f = l.split()
        if len(f) < 3:
            continue
        try:
            t, k, v = int(f[0]), f[1], float(f[2])
        except ValueError:
            continue
        {"actual_distance": a, "perceived_distance": p, "acceleration": acc}.get(k, {})[t] = v
    return a, p, acc


def main():
    w = csv.writer(sys.stdout)
    w.writerow(["file", "n_actual", "t_span_s", "gap_c2c_mean_last25", "gap_c2c_mean", "gap_c2c_min", "n_perceived",
                "perc_err_mean_actual_minus_perceived", "perc_err_mean_abs"])
    for n in FILES:
        try:
            a, p, acc = load(n)
        except Exception as e:  # noqa
            print("skip", n, e, file=sys.stderr)
            continue
        ts = sorted(a)
        if not ts:
            continue
        k = max(1, len(ts) // 4)
        last = [a[t] for t in ts[-k:]]
        err = [a[t] - p[t] for t in ts if t in p]
        w.writerow([n, len(ts), "%.1f" % ((ts[-1] - ts[0]) / 1000), "%.2f" % st.mean(last), "%.2f" % st.mean(a.values()),
                    "%.2f" % min(a.values()), len(err), "%.2f" % st.mean(err) if err else "",
                    "%.2f" % st.mean(abs(e) for e in err) if err else ""])


if __name__ == "__main__":
    main()
