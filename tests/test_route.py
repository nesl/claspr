import math
import os

import yaml

from runners.route import along_dist, speed_force_due, travelled

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    return yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/%s.yaml" % name)))


def test_sb_is_y_difference():
    scn = load("SB")
    oy = scn["obstacle"]["spawn"]["y"]
    assert along_dist(scn, -123.0, 50.0) == 50.0 - oy
    assert not speed_force_due(scn, -123.0, 95.0)
    assert speed_force_due(scn, -123.0, 89.9)


def test_sb_long_starts_400m_away_in_lane():
    scn = load("SB_long")
    e = scn["ego"]["spawn"]
    assert abs(along_dist(scn, e["x"], e["y"]) - 400.0) < 0.01
    assert abs(scn["route"]["yaw"] - e["yaw"]) < 1e-6
    assert abs(scn["obstacle"]["spawn"]["yaw"] - e["yaw"] - 90) < 1e-3     # SB's relative pose (side-on)
    yaw = math.radians(e["yaw"])
    o = scn["obstacle"]["spawn"]
    lat = (o["x"] - e["x"]) * -math.sin(yaw) + (o["y"] - e["y"]) * math.cos(yaw)
    assert abs(lat - 0.72) < 0.01                                          # SB lateral offset kept
    for k in ("detector", "camera", "brake", "client"):                    # everything else is SB's
        assert scn[k] == load("SB")[k]


def test_sb_long_speed_force_by_distance():
    scn = load("SB_long")
    e = scn["ego"]["spawn"]
    d = math.radians(e["yaw"])
    pos = lambda s: (e["x"] + s * math.cos(d), e["y"] + s * math.sin(d))
    assert abs(travelled(scn, *pos(5.0)) - 5.0) < 1e-6
    assert not speed_force_due(scn, *pos(5.0))
    assert speed_force_due(scn, *pos(12.5))
    assert along_dist(scn, *pos(390.0)) < 10.001
    assert along_dist(scn, *pos(421.0)) < -20.0
