import math
import subprocess

import pytest

from runners import util as U


def test_git_info_and_md5(tmp_path):
    assert U.git_info(str(tmp_path)) == {"hash": None, "dirty": False}
    subprocess.check_call(["git", "init", "-q", str(tmp_path)])
    (tmp_path / "f").write_text("x")
    info = U.git_info(str(tmp_path))
    assert info["dirty"] is True
    assert U.md5(str(tmp_path / "f")) == "9dd4e461268c8034f5c8564e155c67a6"


def test_numbers_boxes_and_csv(tmp_path):
    (tmp_path / "s.txt").write_text("1 2.5\n3")
    assert U.load_samples(str(tmp_path / "s.txt")) == [1.0, 2.5, 3.0]
    assert U.first_run([0, 1, 1, 0, 1, 1, 1], 3) == 4 and U.first_run([1, 0, 1], 2) is None
    assert U.iou([0, 0, 2, 2], [1, 1, 3, 3]) == pytest.approx(1 / 7) and U.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0
    assert U.pct([1, 2, 3, None, float("nan")], 50) == 2.0 and math.isnan(U.pct([], 50))
    assert U.read_csv(str(tmp_path / "none.csv")) == []
    (tmp_path / "a.csv").write_text("a,b\n1,x\n")
    assert U.read_csv(str(tmp_path / "a.csv")) == [{"a": "1", "b": "x"}]
    assert U.as_float("2") == 2.0 and U.as_float("z", -1) == -1 and U.as_float(None) is None
