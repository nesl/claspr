from tools import c2_contact_check as C


def frame(k, gap, variant="taper"):
    return {"level": "L1", "variant": variant, "seed": 1, "k": k, "keys": {"cones": {"gap_m": gap}, "barriers": {"gap_m": None}}}


def test_the_first_frame_under_the_contact_gap_and_every_later_one_of_the_run_are_contact():
    frames = [frame(0, 5.0), frame(1, 1.0), frame(2, 0.2), frame(3, 4.0), frame(0, 0.1, "control")]
    hit, missing = C.contact_frames(frames)
    assert hit == {("L1", "taper", 1, 2), ("L1", "taper", 1, 3), ("L1", "control", 1, 0)} and missing == 0


def test_a_frame_without_a_gap_value_is_counted():
    hit, missing = C.contact_frames([{"level": "L1", "variant": "t", "seed": 1, "k": 0, "keys": {}}])
    assert hit == set() and missing == 1
