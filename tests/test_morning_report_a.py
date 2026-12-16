import csv
import json
import os

import pytest

from analysis.morning_report import sec_controller, sec_sd, sec_stress

try:
    sec_sd._sweep_report()
    HAVE_SR = True
except Exception:
    HAVE_SR = False


@pytest.mark.skipif(not HAVE_SR, reason="sweep_report not available")
def test_sd(tmp_path):
    sw = tmp_path / "sweep_1"
    sw.mkdir()
    cols = ["policy", "rep", "net", "reveal_gap_m", "collided", "min_gap_obstacle_m", "min_ttc_obstacle_s", "impact_speed_mps", "n_switches", "switch_ms_total",
            "rungs_FOLLOW", "rungs_EMERGENCY", "rungs_SURVEIL"]
    with open(sw / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, c in enumerate([1, 0, 1]):
            w.writerow(dict(policy="arbiter", rep=i, net="wifi", reveal_gap_m=45, collided=c, min_gap_obstacle_m=1.0, min_ttc_obstacle_s=0.5, impact_speed_mps=2.0 if c else "",
                            n_switches=2, switch_ms_total=4, rungs_FOLLOW="a@x:10", rungs_EMERGENCY="b@y:5;a@x:5", rungs_SURVEIL="c@z:3"))
    out = sec_sd.build(str(tmp_path), figdir=str(tmp_path / "figs"))
    assert "2/3" in out and "not run yet" in out and "3/176" in out
    assert (tmp_path / "figs" / "sd_collision.png").exists()
    assert "no summary.csv" in sec_sd.build(str(tmp_path / "none"))


def test_stress(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("rung,network,reps,collisions,gap_err_rms,bumper_gap_min,ttc_min,lat_age_p50,lat_age_p90,hb_recall,hb_longest_miss_frames,jerk_filt_mean_abs,frame_rate_hz\n"
                 "yolo11m_trt_orin,none,2,0,3.5,17,5.7,156,225,1.0,0,8.3,9.9\n")
    out = sec_stress.build(csv_path=str(p))
    assert "| yolo11m_trt_orin | none | 2 | 3.5 |" in out
    assert "not run yet" in out and "<!-- NARRATIVE -->" in out


def test_controller(tmp_path):
    for n, rms in (("v3_pid_dd_none_sort_r0", 4.0), ("v4_pid_dd_none_sort_r0", 3.0), ("v4chk_pid_dd_none_drop1_sort_r0", 5.0)):
        d = tmp_path / n
        d.mkdir()
        json.dump({"gap_err_rms": rms, "gap_err_hold_low_mean": 2.0, "gap_err_cruise_mean": 1.0, "jerk_filt_mean_abs": 8, "bumper_gap_min": 20, "collision": 0}, open(d / "summary.json", "w"))
    dc = tmp_path / "d.csv"
    dc.write_text("burst_s,rep,gap_err_rms,min_gap\n1,0,39.0,20\n1,1,3.9,25\n")
    out = sec_controller.build(str(tmp_path), str(dc))
    assert "| v4 dd | 1 | 3.0 |" in out and "| v3 cc | 0 | not run yet" in out
    assert "1/2" in out
