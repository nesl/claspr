import numpy as np
import pytest

pytest.importorskip("carla")   # runners.capture_clean imports the CARLA client at module level

from runners import geometry as geo  # noqa: E402
from runners.capture_clean import GT_COLUMNS, row  # noqa: E402


def test_obstacle_free_row_has_the_sb_columns_and_nothing_visible():
    cam_m = geo.tf_matrix(1.0, 2.0, 3.0, pitch=-10.0, yaw=-90.0)
    r = row(4, (17, 1.5, 100.0, None, cam_m, cam_m))
    assert list(r) == GT_COLUMNS
    assert (r["gt_visible"], r["gt_in_front"], r["sent_frame_id"], r["cap_idx"]) == (0, 0, -1, 4)
    assert np.isclose(r["cam_pitch"], -10.0) and np.isclose(r["cam_yaw"], -90.0)
