import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("cue_gate", Path(__file__).resolve().parents[1] / "tools" / "cue_gate.py")
cg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cg)
cv2 = pytest.importorskip("cv2")


def image(tmp_path, name, box=None, colour=(255, 0, 0)):
    img = np.full((720, 1280, 3), 120, np.uint8)
    if box:
        x1, y1, x2, y2 = box
        img[y1:y2, x1:x2] = colour
    cv2.imwrite(str(tmp_path / name), img[:, :, ::-1])            # cv2 writes BGR: the array is RGB
    return name


def row(file, box, pilot="b2", variant="stop", t=0.0, dist=30.0, key="officer"):
    return {"pilot": pilot, "variant": variant, "file": file, "t_from_onset_s": t, "keys": {key: {"box": box, "distance_m": dist}}}


def test_a_large_contrasting_cue_passes_and_the_table_counts_it(tmp_path):
    f = image(tmp_path, "a.png", (600, 300, 640, 380))
    res = cg.run([row(f, [600, 300, 640, 380])], str(tmp_path))
    assert res[0]["reasons"] == [] and res[0]["height_px"] == 80 and res[0]["contrast"] > 0.3
    assert "| b2 | 1 | 0 | 80.0 |" in cg.table(res)


def test_a_small_cue_a_flat_cue_and_a_missing_box_are_flagged(tmp_path):
    small = image(tmp_path, "s.png", (600, 300, 606, 310))
    flat = image(tmp_path, "f.png", (600, 300, 640, 380), colour=(121, 121, 121))
    res = cg.run([row(small, [600, 300, 606, 310]), row(flat, [600, 300, 640, 380]), row(flat, None)], str(tmp_path))
    assert "height 10.0 px < 30.0" in res[0]["reasons"][0]
    assert res[1]["height_px"] == 80 and any("contrast" in r for r in res[1]["reasons"])
    assert res[2]["reasons"] == ["no box (out of view)"]


def test_only_hazard_frames_from_the_onset_are_checked_and_minimums_can_be_overridden(tmp_path):
    f = image(tmp_path, "a.png", (600, 300, 620, 340))
    rows = [row(f, [600, 300, 620, 340], variant="wave"), row(f, [600, 300, 620, 340], t=-1.0), row(f, [600, 300, 620, 340], t=0.5)]
    assert len(cg.run(rows, str(tmp_path))) == 1
    assert cg.run(rows, str(tmp_path))[0]["reasons"] == []
    assert cg.run(rows, str(tmp_path), {"b2": 45.0})[0]["reasons"][0].startswith("height 40.0 px")


def test_exit_status_and_the_cue_key_choice(tmp_path):
    good, bad = image(tmp_path, "g.png", (600, 300, 640, 380)), image(tmp_path, "b.png", (600, 300, 606, 310))
    bank = tmp_path / "bank.jsonl"
    bank.write_text(json.dumps(row(good, [600, 300, 640, 380])) + "\n")
    assert cg.main(["--bank", str(bank)]) == 0
    bank.write_text(json.dumps(row(good, [600, 300, 640, 380])) + "\n" + json.dumps(row(bad, [600, 300, 606, 310])) + "\n")
    assert cg.main(["--bank", str(bank), "--out", str(tmp_path / "t.md")]) == 1
    assert len(json.load(open(str(tmp_path / "t.md") + ".fail.json"))) == 1
    assert cg.main(["--bank", str(tmp_path / "missing.jsonl")]) == 2
    flat = {"pilot": "b3", "variant": "prop_child", "file": good, "gt_box": [600, 300, 640, 380], "distance_m": 20.0}
    assert cg.cue_of(flat)[1] == [600, 300, 640, 380]
    both = {"pilot": "b3", "variant": "prop_child", "keys": {"prop": {"box": [1, 1, 2, 2]}, "child": {"box": [5, 5, 9, 9]}}}
    assert cg.cue_of(both)[0] == "child"


def test_the_real_bank_schema_is_the_primary_path(tmp_path):
    f = image(tmp_path, "a.png", (600, 300, 640, 380))
    def real(group, t, box, onset=None):
        r = {"id": "x%s" % t, "pilot": "b2", "variant": "stop", "seed": 1, "t": t, "image": f, "label": "BRAKE", "gt_box": box, "dist_m": 12.0, "det_box": None, "group": group}
        if onset is not None:
            r["onset_t"] = onset
        return r
    rows = [real("hazard", 5.0, [600, 300, 640, 380]), real("control", 5.0, None), real("hazard", 1.0, None, onset=3.0), real("hazard", 6.0, None, onset=3.0)]
    res = cg.run(rows, str(tmp_path))
    assert len(res) == 2 and res[0]["reasons"] == [] and res[1]["reasons"] == ["no box (out of view)"]      # control skipped, pre-onset skipped
    bank = tmp_path / "bank.jsonl"
    bank.write_text("\n".join(json.dumps(r) for r in rows))
    assert cg.main(["--bank", str(bank)]) == 1


def test_t_from_onset_s_on_a_real_bank_row_skips_the_pre_onset_frames(tmp_path):
    f = image(tmp_path, "a.png", (600, 300, 640, 380))
    base = {"id": "x", "pilot": "b2", "variant": "stop", "seed": 1, "t": 4.0, "image": f, "label": "GO", "gt_box": None, "dist_m": 60.0, "det_box": None, "group": "hazard"}
    rows = [dict(base, t_from_onset_s=-1.0), dict(base, t_from_onset_s=0.0, gt_box=[600, 300, 640, 380])]
    res = cg.run(rows, str(tmp_path))
    assert len(res) == 1 and res[0]["reasons"] == []
