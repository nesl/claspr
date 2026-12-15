from analysis.trigger_resummary import est_stop, replay


def test_replay_looser_rules_fire_no_later():
    fr = [(0, 0.0, False), (1, 0.167, True), (2, 0.334, False), (3, 0.5, True), (4, 0.667, True), (5, 0.834, True)]
    f33, _ = replay(fr, 3, 0.3)
    f35, h35 = replay(fr, 3, 0.5)
    f25, h25 = replay(fr, 2, 0.5)
    f1, h1 = replay(fr, 1, 0.5)
    assert f1 == 1 and h1 == [1]
    assert f25 == 3 and h25 == [1, 3]          # 0.167 and 0.5 are 0.333 apart
    assert f35 == 4 and h35 == [1, 3, 4]       # all three within 0.5 s
    assert f33 is None                         # hits 0.5, 0.667, 0.834 span 0.334 > 0.3: never fires
    assert f1 <= f25 <= f35


def test_est_stop_shift():
    # ego heads -y; an earlier brake point has larger y (shift > 0): it stops that much earlier (larger y)
    y, gap = est_stop(y_brake_new=-30.0, y_brake_logged=-40.0, y_stop_logged=-70.0, obs_y=-122.0, stop_gap_logged=45.0)
    assert y == -60.0 and gap == 55.0
