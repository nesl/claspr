import numpy as np
import pytest

pytest.importorskip("cv2")

from analysis.depth_encoding import quantise, roi_median


def test_quantisation_steps():
    d = np.array([[10.0, 100.0, 149.99]])
    assert np.max(np.abs(quantise(d, 150.0, 16) - d)) < 0.5 * 150 / 65535 + 1e-6
    assert np.max(np.abs(quantise(d, 150.0, 8) - d)) <= 0.5 * 150 / 255 + 1e-6
    assert np.max(np.abs(quantise(d, 1000.0, 16) - d)) <= 0.5 * 1000 / 65535 + 1e-6


def test_roi_median_ignores_far_plane():
    d = np.full((10, 10), 999.9)
    d[4:6, 4:6] = 30.0
    assert roi_median(d, [3, 3, 7, 7]) == 30.0
