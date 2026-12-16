"""SC_stress section. Reuses analysis/sc_stress_report.py (run in a temp dir, its CSV is read back)."""
import csv
import os
import subprocess
import sys
import tempfile

from analysis.morning_report.common_a import NARR, WT, fm, num, table

SC_RES = os.path.join(WT, "cc", "results", "SC")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNGS = ["yolo11m_trt_orin", "yoloworld_orin", "yoloworld_edge", "gdino_tiny_edge", "yolov8x_cloud"]
NETS = ["none", "wifi", "5g"]
EXPECTED_REPS = 3


def staged_root(sc_res, pattern="st_*"):
    """Temp root with a summary.json per run: existing ones copied, missing ones computed with sc2_postprocess.summarize (read-only on the source)."""
    import glob
    import json
    import shutil
    sys.path.insert(0, REPO)
    from analysis.sc2_postprocess import summarize
    root = tempfile.mkdtemp(prefix="mr_stress_root_")
    for rd in sorted(glob.glob(os.path.join(sc_res, pattern))):
        dst = os.path.join(root, os.path.basename(rd))
        os.makedirs(dst)
        sj = os.path.join(rd, "summary.json")
        try:
            if os.path.exists(sj):
                shutil.copy(sj, dst)
            elif os.path.exists(os.path.join(rd, "ticks.csv")) and os.path.exists(os.path.join(rd, "events.json")):
                json.dump(summarize(rd), open(os.path.join(dst, "summary.json"), "w"))
        except Exception:
            pass
    return root


def stress_csv(sc_res=SC_RES, csv_path=None):
    """Rows of sc_stress.csv; csv_path overrides (tests); else regenerate with analysis.sc_stress_report in a temp dir."""
    if csv_path is None:
        td = tempfile.mkdtemp(prefix="mr_stress_")
        os.makedirs(os.path.join(td, "results", "summaries"))
        env = dict(os.environ, PYTHONPATH=REPO)
        r = subprocess.run([sys.executable, os.path.join(REPO, "analysis", "sc_stress_report.py"), staged_root(sc_res)], cwd=td, env=env, capture_output=True, text=True)
        csv_path = os.path.join(td, "results", "summaries", "sc_stress.csv")
        if r.returncode or not os.path.exists(csv_path):
            return []
    return list(csv.DictReader(open(csv_path)))


def build(sc_res=SC_RES, csv_path=None):
    rows = stress_csv(sc_res, csv_path)
    by = {(r["rung"], r["network"]): r for r in rows}
    done = sum(int(num(r.get("reps")) or 0) for r in rows)
    L = ["## SC_stress (hard-brake scenario, rungs x networks)\n",
         "Progress: %d runs done of %d planned (%d rungs x %d networks x %d reps); n per cell shown; empty = not run yet.\n" % (
             done, len(RUNGS) * len(NETS) * EXPECTED_REPS, len(RUNGS), len(NETS), EXPECTED_REPS)]
    t = []
    for rg in RUNGS:
        for net in NETS:
            r = by.get((rg, net))
            if not r:
                t.append([rg, net, 0] + ["not run yet"] + ["-"] * 8)
                continue
            t.append([rg, net, int(num(r["reps"])), fm(num(r["gap_err_rms"])), fm(num(r["bumper_gap_min"])), int(num(r["collisions"]) or 0), fm(num(r["ttc_min"])),
                      "%s / %s" % (fm(num(r["lat_age_p50"]), 0), fm(num(r["lat_age_p90"]), 0)), fm(num(r["hb_recall"]), 2), fm(num(r["hb_longest_miss_frames"]), 1),
                      fm(num(r["jerk_filt_mean_abs"])), fm(num(r["frame_rate_hz"]))])
    L += [table(["rung", "net", "n", "gap RMS m", "min gap m", "collisions (runs)", "min TTC s", "total age p50 / p90 ms", "hard-brake recall", "longest miss (frames)", "filt jerk", "fps"], t),
          "", NARR + " ranking of rungs by safety (collisions, min gap) and by tracking (gap RMS); effect of network.\n"]
    return "\n".join(L)


if __name__ == "__main__":
    print(build())
