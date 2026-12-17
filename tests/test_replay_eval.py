import os

import numpy as np
import pytest

from analysis import replay_eval as R

RUN = os.path.join(os.environ.get("CLASPR_RESULTS", ""), "SB", "SB_device_emul_yolo11m_40mph_car_none_rep1_screen2")


def seq(hit, kind="B", dt=0.1):
    t = np.arange(len(hit)) * dt
    s = {"t": t, "hit": np.array(hit, bool), "true_hit": np.array(hit, bool), "ids": np.arange(len(hit)), "kind": kind}
    if kind == "B":   # 10 m/s approach, gap 100 m at t=0
        tt = np.arange(0, 20, 0.05)
        s["traj"] = (tt, 100 - 10 * tt, np.full(len(tt), 10.0))
    else:
        s["dist"] = 100 - 10 * t
    return s


def const(v):
    while True:
        yield v


def test_latest_only_skips_frames_while_busy():
    # 0.25 s per request (up 0.05 + server 0.2) against a 0.1 s camera
    s = seq([False] * 30)
    r = R.replay(s, const(0.05), const(0.2), const(0.0), trigger=("frames_3", 3, 0.5), send_lag_s=0.0)
    assert not r["fired"] and 10 <= r["n_requests"] <= 13   # one request per 0.25 s over 3 s, not one per frame


def test_fires_on_third_hit_and_uses_reply_time():
    s = seq([False] * 5 + [True] * 25, kind="A")
    r = R.replay(s, const(0.0), const(0.05), const(0.0), trigger=("frames_3", 3, 0.5), send_lag_s=0.0)
    # every frame is sent (0.05 s per request): hits are frames 5, 6, 7; reply to frame 7 arrives 0.05 s after capture
    assert r["fire_cap_idx"] == 7 and r["first_det_cap_idx"] == 5
    assert r["reply_rx_s"] == pytest.approx(0.75, abs=1e-9)
    assert r["dist_at_capture_m"] == pytest.approx(93.0) and r["dist_at_reply_m"] == pytest.approx(92.5)


def test_slower_model_brakes_later_and_stops_closer(tmp_path):
    curve = tmp_path / "c.csv"
    curve.write_text("speed_mps,brake_dist_m\n5,2\n10,8\n")
    cv = R.load_curve(str(curve))
    assert cv(10.0) == pytest.approx(8.0) and cv(2.5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cv(30.0)
    s = seq([False] * 5 + [True] * 40)
    res = [R.replay(s, const(0.0), const(sv), const(0.0), trigger=("time_window", 2, 0.5), curve=cv, send_lag_s=0.0)
           for sv in (0.02, 0.3)]
    assert res[1]["brake_rx_s"] > res[0]["brake_rx_s"]
    assert res[1]["stop_gap_m"] < res[0]["stop_gap_m"]
    assert res[0]["gap_at_brake_m"] == pytest.approx(100 - 10 * res[0]["brake_rx_s"], abs=0.3)


def test_brake_after_recorded_approach_extrapolates():
    s = seq([True] * 10)
    s["traj"] = (np.array([0.0, 0.5]), np.array([100.0, 95.0]), np.array([10.0, 10.0]))
    r = R.replay(s, const(0.0), const(1.0), const(0.0), trigger=("frames_3", 1, 0.5), pickup_s=0.5, send_lag_s=0.0)
    assert r["brake_rx_s"] == pytest.approx(1.5) and r["gap_at_brake_m"] == pytest.approx(85.0)


def test_nearest_flags():
    f = R._nearest_flags(np.array([0.0, 0.1, 0.2, 0.3, 0.4]), [0.0, 0.4], [False, True])
    assert f.tolist() == [False, False, True, True, True]


def test_sampled_sources_use_trace_and_latency(tmp_path):
    (tmp_path / "lat.txt").write_text("100\n")
    (tmp_path / "tr.txt").write_text("20\n20\n")
    up, sv, dn = R.sources(None, "sampled", str(tmp_path / "lat.txt"), str(tmp_path / "tr.txt"), seed=1, overhead_ms=13)
    assert next(up) == pytest.approx(0.01) and next(dn) == pytest.approx(0.01) and next(sv) == pytest.approx(0.113)


@pytest.mark.skipif(not os.path.exists(RUN), reason="recorded run not available")
def test_recorded_run_is_reproduced_within_tolerance():
    seq_, r = R.recorded_check(RUN, None)
    # k=3, W=0.3 s on frames the run never processed: which frames carry the three hits moves by a few frames
    assert r["fired"] and abs(r["fire_cap_idx"] - seq_["logged"]["fire_cap_idx"]) <= 3
    assert abs(r["brake_rx_s"] - seq_["logged"]["brake_rx_s"]) < 0.4
