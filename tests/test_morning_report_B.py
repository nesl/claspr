import csv
import json
import os

from analysis.morning_report import common as C
from analysis.morning_report import sec_classa, sec_fm, sec_orin_power, sec_qwen, sec_trigger


def wcsv(d, name, rows):
    with open(os.path.join(d, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_empty_dirs_all_not_run_yet(tmp_path):
    C.set_dirs([str(tmp_path)])
    sec_qwen.set_roots([str(tmp_path)])
    sec_orin_power.SD_POWER_GLOBS[:] = [str(tmp_path / "none.csv")]
    try:
        for m in (sec_classa, sec_orin_power, sec_qwen, sec_trigger, sec_fm):
            t = m.build()
            assert C.NYET in t and C.NARR in t
    finally:
        C.set_dirs(None)


def test_classa_partial(tmp_path):
    wcsv(tmp_path, "class_a_results.csv", [
        {"metric": "speed MAE (m/s)", "tier": "cloud", "n": 5, "mean": 0.2, "sd": 0.1},
        {"metric": "speed MAE (m/s)", "tier": "edge", "n": 2, "mean": 0.3, "sd": 0.1}])
    C.set_dirs([str(tmp_path)])
    try:
        t = sec_classa.build()
    finally:
        C.set_dirs(None)
    assert "0.200 +- 0.100 (n=5)" in t and "(n=2)" in t and C.NYET in t and "like-for-like" in t


def test_power_subtracts_idle(tmp_path):
    wcsv(tmp_path, "orin_idle_power.csv", [{"quantity": "sum", "n": 10, "mean": 10000.0, "p50": 1, "p95": 1, "max": 1}])
    wcsv(tmp_path, "orin_profiling.csv", [{"rung": "r1", "n_lat": 5, "power_sum_mean_w": 15.0, "power_sum_max_w": 20, "idle_power_sum_mean_w": 10.0}])
    rows = [{"batch": "b", "episode": "SD_arbiter_wifi_rep1", "n_samples": 100, "VIN_SYS_5V0_mW_mean": 3000, "VDD_GPU_SOC_mW_mean": 5000, "VDD_CPU_CV_mW_mean": 2000},
            {"batch": "b", "episode": "SD_arbiter_wifi_rep1", "n_samples": 100, "VIN_SYS_5V0_mW_mean": 3000, "VDD_GPU_SOC_mW_mean": 5000, "VDD_CPU_CV_mW_mean": 2000},
            {"batch": "b", "episode": "SD_always_edge_wifi_rep1", "n_samples": 0}]
    C.set_dirs([str(tmp_path)])
    try:
        t = sec_orin_power.build(sd_path_rows=(rows, "x"))
    finally:
        C.set_dirs(None)
    assert "| r1 | 5 | 15.00 | 20.00 | 10.00 | 5.00 |" in t
    assert "| arbiter | wifi | 1 | 10.00 | 0.00 | 100 | 0 |" in t
    assert "always_edge" not in t


def test_qwen7b_cells(tmp_path):
    for i, braked in enumerate([True, False]):
        d = tmp_path / ("SB_edge_a6000_qwen7b_decision_40mph_car_none_rep%d_qwen7b_dec" % i)
        d.mkdir()
        json.dump({"brake_received_distance_m": 50.0 if braked else None, "collided": not braked, "e2e_ms_p50": 250, "server_total_ms_p50": 240,
                   "stop_distance_m": 30.0 if braked else None}, open(d / "summary.json", "w"))
        json.dump({"tier": "edge_a6000", "network": "none", "obstacle": "car", "speed_mph": 40, "trigger_name": "time_window_rate"}, open(d / "run_meta.json", "w"))
        (d / "server_frames.csv").write_text("trigger_W_s\n0.5\n0.7\n")
    sec_qwen.set_roots([str(tmp_path)])
    C.set_dirs([str(tmp_path / "x")])
    try:
        t = sec_qwen.build()
    finally:
        C.set_dirs(None)
    assert "| car 40 mph | edge | rate-aware | 2 | 1/2 | 1/2 |" in t and "0.70" in t


def test_trigger_headline_and_phantom_md(tmp_path):
    base = dict(obstacle="car", speed_mph=40, tier="cloud", network="wifi", n=5, collided_est_mean=0.0, phantom_A_mean=0.0)
    wcsv(tmp_path, "trigger_k_resummary.csv", [dict(base, k=3, W_s=0.3, brake_rx_m_mean=90.0), dict(base, k=2, W_s=0.5, brake_rx_m_mean=94.0)])
    (tmp_path / "phantom_check_gdino.md").write_text(
        "| trigger | rep | brake rx (m) | first | matched | phantom A | W at firing frame (s) | median W (s) |\n|---|---|---|---|---|---|---|---|\n"
        "| ph_fixed | 1 | 1 | 1 | 0 / 2 | True | 0.50 | 0.50 |\n| ph_rate | 1 | 1 | 1 | 2 / 2 | False | 0.80 | 0.90 |\n\ntext\n")
    C.set_dirs([str(tmp_path)])
    try:
        t = sec_trigger.build()
    finally:
        C.set_dirs(None)
    assert "+4.0 m earlier" in t and "| ph_fixed | 1 | 1/1 |" in t and "| ph_rate | 1 | 0/1 |" in t


def test_fm_phantom_totals(tmp_path):
    wcsv(tmp_path, "phantom_brake_runs.csv", [
        {"braked": 1, "model": "m", "obstacle": "car", "phantom_A": 1, "phantom_B": 1, "r50_m": 90},
        {"braked": 1, "model": "m", "obstacle": "car", "phantom_A": 0, "phantom_B": 1, "r50_m": 90},
        {"braked": 0, "model": "m", "obstacle": "car", "phantom_A": 0, "phantom_B": 0, "r50_m": 90}])
    C.set_dirs([str(tmp_path)])
    try:
        t = sec_fm.build()
    finally:
        C.set_dirs(None)
    assert "| m | car | 1/2 | 2/2 | 90 |" in t
