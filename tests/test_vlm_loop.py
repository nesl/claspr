"""VLM-in-loop replay on a 5-frame fixture sequence with the mock backend (CPU only)."""
import csv

import numpy as np
import pytest
from PIL import Image

from runners.fm.vlm_loop import MockBackend, main, replay


@pytest.fixture
def seq(tmp_path):
    """5 frames, 10 Hz, closing from 20 m to 12 m."""
    for i in range(5):
        Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(tmp_path / ("cap_%05d.png" % i))
    with open(tmp_path / "gt_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cap_idx", "capture_sim", "dist_cam_surface_m"])
        for i in range(5):
            w.writerow([i, 100 + 0.1 * i, 20 - 2 * i])
    return str(tmp_path)


def test_brake_on_the_third_consecutive_yes(seq):
    rows, s = replay(seq, MockBackend(yes_from=1), n=3)
    assert [r["yes"] for r in rows] == [0, 1, 1, 1, 1]
    assert s["brake"] and s["brake_cap_idx"] == 3 and s["brake_dist_m"] == 14.0
    assert s["brake_dist_at_answer_m"] == 12.0   # the ego is one frame further on when the answer lands


def test_never_braking_is_reported(seq):
    rows, s = replay(seq, MockBackend(yes_from=99), n=3)
    assert len(rows) == 5 and not s["brake"] and "brake_cap_idx" not in s


def test_a_slow_backend_skips_frames(seq):
    rows, s = replay(seq, MockBackend(latency_ms=150), n=1)
    assert [r["cap_idx"] for r in rows] == [0, 2, 4]   # one request in flight; 150 ms spans two 100 ms frames
    assert rows[0]["ttft_ms"] == 150 and rows[0]["total_ms"] >= 150
    assert s["n_answers"] == 3 and s["n_frames"] == 5 and s["brake_cap_idx"] == 0


def test_cli_writes_the_log(seq, tmp_path, capsys):
    out = tmp_path / "log.csv"
    import sys
    sys.argv = ["vlm_loop", seq, str(out), "--backend", "mock", "--yes-from", "2", "--n", "2"]
    main()
    assert len(list(csv.DictReader(open(out)))) == 5
    assert '"brake_cap_idx": 3' in capsys.readouterr().out


def test_a_negative_sequence_has_blank_distances(tmp_path):
    for i in range(5):
        Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(tmp_path / ("cap_%05d.png" % i))
    with open(tmp_path / "gt_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cap_idx", "capture_sim", "dist_cam_surface_m"])
        for i in range(5):
            w.writerow([i, 100 + 0.1 * i, ""])
    rows, s = replay(str(tmp_path), MockBackend(yes_from=0), n=3)
    assert len(rows) == 5 and rows[0]["dist_cam_surface_m"] != rows[0]["dist_cam_surface_m"] and s["brake"]
