import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location("sheet_selfcheck", Path(__file__).resolve().parents[1] / "tools" / "sheet_selfcheck.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def img(tmp, name, seed=0, sky=(80, 120, 220)):
    a = np.random.RandomState(seed).randint(0, 40, (100, 200, 3)).astype(np.uint8)
    a[:20] = sky
    p = str(tmp / name)
    Image.fromarray(a).save(p)
    return p


def rec(path, tick, t, **kw):
    r = dict(path=path, tick=tick, sim_time=tick * 0.05, t_req=t, ego_lane=3, actor_lanes=[3], bbox=[10, 10, 40, 60], dist=20)
    r.update(kw)
    return r


def test_pass(tmp_path):
    fr = [rec(img(tmp_path, "a%d.png" % i, i), 10 + i, i) for i in range(3)]
    assert S.run(fr, {"actor_in_ego_lane": "1"}) == []


def test_swap_frozen_actor_lane(tmp_path):
    p = img(tmp_path, "a.png", 1)
    q = img(tmp_path, "b.png", 1)
    sw = img(tmp_path, "c.png", 2, sky=(220, 120, 80))
    fr = [rec(p, 13, 0), rec(q, 13, 0.5), rec(sw, 14, 1, bbox=[10, 10, 40, 20], actor_lanes=[4])]
    msgs = [m for _, m in S.run(fr, {"actor_in_ego_lane": "1"})]
    assert any("tick 13 repeated at +0/+0.5" in m for m in msgs)
    assert any("identical" in m for m in msgs)
    assert any("sky region is orange" in m for m in msgs)
    assert any("10 px tall" in m for m in msgs)
    assert any("differs from ego lane" in m for m in msgs)


def test_bbox_outside_and_hidden_cue(tmp_path):
    p = img(tmp_path, "a.png")
    assert any("outside" in m for _, m in S.run([rec(p, 1, 0, bbox=[150, 10, 250, 80])]))
    assert S.run([rec(p, 1, 0, bbox=None, cue_visible=False)]) == []


def test_lane_missing_and_differs(tmp_path):
    p = img(tmp_path, "a.png")
    assert S.run([rec(p, 1, 0, ego_lane=None)])
    assert S.run([rec(p, 1, 0)], {"actor_lane_differs": "1"})


def test_bev_grass_and_cli(tmp_path, capsys):
    a = np.zeros((100, 200, 3), np.uint8)
    a[:, :, 1] = 150
    p = str(tmp_path / "bev.png")
    Image.fromarray(a).save(p)
    ok = rec(p, 1, 0, view="bev", grass_bbox=[0, 0, 50, 50])
    assert S.run([ok]) == []
    f = tmp_path / "f.json"
    f.write_text(json.dumps({"frames": [dict(ok, grass_bbox=None, ego_lane=None)]}))
    assert S.main(["--frames-json", str(f)]) == 1
    assert "ego lane id missing" in capsys.readouterr().out


def test_blue_cast_scene_fails_and_a_warm_scene_passes(tmp_path):
    cool = np.zeros((100, 200, 3), np.uint8)
    cool[:, :] = (150, 180, 250)
    warm = cool[:, :, ::-1].copy()
    for name, a, ok in (("cool.png", cool, False), ("warm.png", warm, True)):
        p = str(tmp_path / name)
        Image.fromarray(a).save(p)
        msgs = [m for _, m in S.run([rec(p, 1, 0)])]
        assert (not any("blue-dominant" in m for m in msgs)) == ok


def test_a_magenta_patch_in_a_front_frame_fails_but_not_in_the_top_down_view(tmp_path):
    a = np.random.RandomState(0).randint(0, 40, (100, 200, 3)).astype(np.uint8)
    a[:20] = (80, 120, 220)
    a[60:90, 50:150] = (255, 0, 255)
    p = str(tmp_path / "m.png")
    Image.fromarray(a).save(p)
    assert any("magenta" in m for _, m in S.run([rec(p, 1, 0)]))
    assert not any("magenta" in m for _, m in S.run([rec(p, 1, 0, view="bev")]))


def test_a_building_dominated_top_is_not_a_swap_but_an_orange_sky_is(tmp_path):
    def front(top):
        a = np.random.RandomState(0).randint(0, 40, (90, 200, 3)).astype(np.uint8)
        a[:30] = top
        p = str(tmp_path / ("%s.png" % abs(hash(top))))
        Image.fromarray(a).save(p)
        return p

    ok = lambda p: not any("sky region" in m for _, m in S.run([rec(p, 1, 0)]))
    assert ok(front((200, 180, 160))) and ok(front((235, 235, 240))) and ok(front((80, 120, 220)))      # beige facade, white sky, blue sky
    assert not ok(front((220, 120, 80)))


def test_outside_swept_path_expectation():
    from tools import sheet_selfcheck as S
    expect = {"officer_outside_swept_path": "1"}
    assert S.check_outside_swept({"swept_edge_m": 0.9, "yaw_rel_deg": -180.0}, expect) == []
    assert len(S.check_outside_swept({"swept_edge_m": -0.2, "yaw_rel_deg": -180.0}, expect)) == 1      # in the path
    assert len(S.check_outside_swept({"swept_edge_m": 0.9, "yaw_rel_deg": 0.0}, expect)) == 1          # facing away
    assert S.check_outside_swept({"swept_edge_m": -5.0, "yaw_rel_deg": 0.0}, {}) == []
