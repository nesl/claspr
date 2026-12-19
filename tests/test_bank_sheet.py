import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
spec = importlib.util.spec_from_file_location("bank_sheet", Path(__file__).resolve().parents[1] / "tools" / "bank_sheet.py")
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


def make_bank(root, ks=(-1, 0, 1), history=False):
    pdir = root / "b2"
    pdir.mkdir()
    frames = []
    for level, seed, variant in (("L1", 1, "stop"), ("L1", 1, "wave"), ("L1", 2, "stop")):
        for k in ks:
            name = "%s_%s_s%d_%d.png" % (level, variant, seed, k)
            cv2.imwrite(str(pdir / name), np.full((72, 128, 3), 60 + 40 * (k + 1), np.uint8))
            frames.append({"file": name, "level": level, "variant": variant, "seed": seed, "k": k, "t_from_onset_s": k * 0.25, "label": "GO", "ego_speed": 5.0,
                           "keys": {"officer": {"box": [10, 10, 30, 60], "distance_m": 20.0, "visible": k >= 0, "visible_frac": 0.5}}})
    if history:
        frames.append(dict(frames[0], history_only=1, file="missing.png", k=-9, t_from_onset_s=-2.25))
    (pdir / "manifest.json").write_text(json.dumps({"pilot": "b2", "runs": [], "frames": frames}))
    return pdir


def test_one_sheet_per_level_and_seed_with_a_row_block_per_variant(tmp_path):
    pdir = make_bank(tmp_path)
    assert bs.main(["--bank", str(tmp_path), "--pilot", "b2", "--cols", "2", "--width", "128"]) == 0
    assert sorted(p.name for p in pdir.glob("contact_*.jpg")) == ["contact_L1_s1.jpg", "contact_L1_s2.jpg"]
    one = cv2.imread(str(pdir / "contact_L1_s1.jpg"))
    two = cv2.imread(str(pdir / "contact_L1_s2.jpg"))
    assert one.shape[1] == 256 and one.shape[0] > two.shape[0]               # 2 variants x 2 lines vs 1 variant x 2 lines; width = cols x width


def test_history_rows_are_skipped_and_a_missing_png_is_marked_not_fatal(tmp_path):
    pdir = make_bank(tmp_path, history=True)
    (pdir / "L1_stop_s1_0.png").unlink()
    assert bs.main(["--bank", str(tmp_path), "--pilot", "b2", "--cols", "3", "--width", "128"]) == 0
    assert cv2.imread(str(pdir / "contact_L1_s1.jpg")) is not None


def test_the_cue_text_reports_visibility_and_the_sheets_are_what_visual_qa_lists(tmp_path):
    f = {"keys": {"officer": {"box": [0, 0, 10, 54], "visible": False, "visible_frac": 0.12}}}
    assert bs.cue_text("b2", f) == "officer: hidden 0.12 h=54px"
    assert bs.cue_text("b2", {"keys": {"officer": {"box": None}}}) == "officer: not in view" and bs.cue_text("b2", {"keys": {}}) == "no cue"
    assert bs.cue_text("b3", {"keys": {"prop": {"box": [0, 0, 5, 9]}, "child": {"box": [0, 0, 5, 20], "visible": True}}}) == "child: visible h=20px"
    make_bank(tmp_path)
    bs.main(["--bank", str(tmp_path), "--pilot", "b2"])
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(bs.__file__)))
    import visual_qa as V
    assert V.signoff(str(tmp_path / "b2" / "manifest.json"), "ok", "n", "me") and json.load(open(tmp_path / "b2" / "manifest.json"))["visual_qa"]["sheet"] == ["contact_L1_s1.jpg", "contact_L1_s2.jpg"]
