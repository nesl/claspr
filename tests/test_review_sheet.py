"""The acceptance sheet builder on a tiny fake bank."""
import json

import cv2
import numpy as np

from tools import review_sheet as S


def test_the_sheet_has_a_row_per_variant_and_a_cell_per_column_plus_the_top_down(tmp_path):
    frames, runs = [], []
    for v in ("hazard", "control"):
        runs.append({"level": "L1", "seed": 1, "variant": v, "bev": "{}_bev.png".format(v)})
        cv2.imwrite(str(tmp_path / "{}_bev.png".format(v)), np.zeros((72, 128, 3), np.uint8))
        for k in S.COLUMNS:
            name = "{}_{}.png".format(v, k)
            cv2.imwrite(str(tmp_path / name), np.zeros((72, 128, 3), np.uint8))
            frames.append({"level": "L1", "variant": v, "seed": 1, "k": k, "file": name, "t_from_onset_s": k * 0.25, "tick_s": 5.0, "ego_speed": 11.0,
                           "keys": {"prop": {"distance_m": 20.0, "box": [0, 0, 1, 1]}}, "lanes": {"ego": -1, "prop": -1}})
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": runs, "frames": frames}))
    sheet = S.build(str(tmp_path / "manifest.json"), "L1", 1, cell=128)
    assert sheet.shape == (2 * 72, 6 * 128, 3)
    assert "prop: 20.0 m lane -1 box 1x1 px" in S.label_lines(frames[0])


def test_the_full_size_top_down_row_and_the_extra_rows(tmp_path):
    runs, frames = [], []
    for v in ("hazard", "control"):
        runs.append({"level": "L1", "seed": 1, "variant": v, "bev": "{}_bev.png".format(v)})
        cv2.imwrite(str(tmp_path / "{}_bev.png".format(v)), np.zeros((72, 128, 3), np.uint8))
        for k in S.COLUMNS:
            name = "{}_{}.png".format(v, k)
            cv2.imwrite(str(tmp_path / name), np.zeros((72, 128, 3), np.uint8))
            frames.append({"level": "L1", "variant": v, "seed": 1, "k": k, "file": name, "t_from_onset_s": k * 0.25, "tick_s": 5.0, "ego_speed": 11.0,
                           "keys": {"prop": {"distance_m": 20.0, "box": [0, 0, 1, 1]}}, "lanes": {"ego": -1, "prop": -1}})
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": runs, "frames": frames}))
    path = str(tmp_path / "manifest.json")
    sheet = S.build(path, "L1", 1, cell=128, extras=["{},hazard,-4:0:2:4:8,again".format(path)], full_bev=True)
    assert sheet.shape == (2 * 72 + 72 + 72, 6 * 128, 3)


def test_an_actor_that_has_passed_the_ego_is_not_a_visible_cue(tmp_path):
    def frame(k, t, dist, box):
        return {"level": "L1", "variant": "hazard", "seed": 1, "k": k, "file": "f.png", "t_from_onset_s": t, "tick_s": 5.0,
                "keys": {"prop": {"distance_m": dist, "box": box}}, "lanes": {"ego": -1, "prop": -1}}
    k0, k1 = S.COLUMNS[0], S.COLUMNS[-1]
    frames = [frame(k0, 1.0, 12.0, [0, 0, 40, 40]), frame(k1, 2.0, -0.5, None)]
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [], "frames": frames}))
    out = S.frames_json(str(tmp_path / "manifest.json"), "L1", 1)["frames"]
    assert [f["cue_visible"] for f in out] == [True, False]


def test_swept_edge_is_the_distance_beyond_the_swept_path():
    assert abs(S.swept_edge({"right_m": 2.15}, {"ego_width_m": 1.9}) - 0.9) < 1e-9
    assert S.swept_edge({}, None) is None
