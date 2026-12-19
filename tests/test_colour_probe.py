import numpy as np

from tools import colour_probe as P


def frame(car_rgb, bg=(120, 120, 125)):
    a = np.zeros((360, 640, 3), np.uint8)
    a[:] = bg
    a[150:270, 240:400] = car_rgb
    return a


def test_red_car_passes_and_swapped_or_blue_cast_fails():
    assert P.check_red(frame((200, 20, 30))) is None
    assert "not red" in P.check_red(frame((30, 20, 200)))               # R/B swapped
    assert "not red" in P.check_red(frame((150, 150, 240), bg=(90, 90, 230)))   # a blue-cast render
