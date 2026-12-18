import pytest

pytest.importorskip("carla")   # runners.client imports the CARLA client at module level

from runners.client import pace_period  # noqa: E402


def test_unpaced_by_default():
    assert pace_period(0) == 0.0
    assert pace_period(None) == 0.0


def test_ten_hz_is_one_step_per_frame():
    assert abs(pace_period(10) - 0.1) < 1e-12
