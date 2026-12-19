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
    assert "| b2 | 1 | 0 | 0 | 80.0 |" in cg.table(res)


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


def cones_image(tmp_path, name, boxes, colour=(255, 120, 0)):
    img = np.full((720, 1280, 3), 120, np.uint8)
    for x1, y1, x2, y2 in boxes:
        img[y1:y2, x1:x2] = colour
    cv2.imwrite(str(tmp_path / name), img[:, :, ::-1])
    return name


def cone_row(file, boxes, dists=None, variant="taper", pilot="c2", key="cones"):
    objects = [{"key": key, "box": b, "distance_m": (dists or [10.0 + 5 * i for i in range(len(boxes))])[i]} for i, b in enumerate(boxes)]
    return {"id": "x", "pilot": pilot, "variant": variant, "image": file, "group": "hazard", "t_from_onset_s": 0.0, "gt_box": [0, 0, 1, 1], "dist_m": 1.0, "objects": objects}


def test_a_cone_line_passes_when_three_cones_contrast_and_the_nearest_is_big_enough(tmp_path):
    boxes = [[100 + 150 * i, 400 - 40 * i, 130 + 150 * i, 440 - 40 * i] for i in range(5)]
    f = cones_image(tmp_path, "c.png", boxes)
    r = cg.run([cone_row(f, boxes)], str(tmp_path))[0]
    assert r["reasons"] == [] and r["n_objects"] == 5 and r["n_pass"] == 5 and r["nearest_px"] == 40.0


def test_a_cone_line_fails_with_two_contrasting_cones_or_a_tiny_nearest_cone(tmp_path):
    boxes = [[100 + 150 * i, 400, 130 + 150 * i, 440] for i in range(4)]
    f = cones_image(tmp_path, "c.png", boxes[:2])                       # only two cones are drawn: the other two boxes are flat road
    r = cg.run([cone_row(f, boxes)], str(tmp_path))[0]
    assert r["n_pass"] == 2 and any(x.startswith("contrast: 2 of 4") for x in r["reasons"])
    tiny = [[100 + 150 * i, 400, 106 + 150 * i, 408] for i in range(4)]
    f = cones_image(tmp_path, "t.png", tiny)
    r = cg.run([cone_row(f, tiny)], str(tmp_path))[0]
    assert r["nearest_px"] == 8.0 and r["n_pass"] == 4 and any("nearest object" in x for x in r["reasons"])


def test_the_multi_object_gate_ignores_other_actors_and_a_row_without_objects_keeps_the_single_object_path(tmp_path):
    boxes = [[100 + 150 * i, 400, 130 + 150 * i, 440] for i in range(3)]
    f = cones_image(tmp_path, "c.png", boxes)
    other = cone_row(f, boxes)
    other["objects"].append({"key": "barriers", "box": [900, 300, 1000, 330], "distance_m": 40.0})
    assert cg.run([other], str(tmp_path))[0]["n_objects"] == 3
    old = row(f, [100, 400, 130, 440], pilot="c2", variant="taper", key="cones")
    res = cg.run([old], str(tmp_path))[0]
    assert "n_objects" not in res and res["height_px"] == 40.0


def b3row(file, label, child_h=60.0, child_frac=1.0, prop_h=40.0, prop_frac=1.0, box=(600, 300, 640, 380), fields=True):
    r = {"id": "b3x", "pilot": "b3", "variant": "prop_child", "image": file, "label": label, "gt_box": list(box), "dist_m": 10.0, "group": "hazard", "t_from_onset_s": 1.0}
    if fields:
        r.update(child_px_h=child_h, visible_frac=child_frac, prop_px_h=prop_h, prop_visible_frac=prop_frac)
    return r


def test_b3_prop_only_frame_is_gated_on_the_prop(tmp_path):
    f = image(tmp_path, "a.png")
    assert cg.run([b3row(f, "SLOW", child_h=0.0, child_frac=0.0)], str(tmp_path))[0]["reasons"] == []
    assert "prop height 5.0 px < 12.0" in cg.run([b3row(f, "SLOW", prop_h=5.0)], str(tmp_path))[0]["reasons"][0]


def test_b3_child_frame_fails_when_only_the_prop_passes(tmp_path):
    f = image(tmp_path, "a.png", (600, 300, 640, 380))
    res = cg.run([b3row(f, "BRAKE", child_h=20.0), b3row(f, "BRAKE", child_frac=0.1), b3row(f, "BRAKE")], str(tmp_path))
    assert "child height 20.0 px < 30.0" in res[0]["reasons"][0] and "child visible 0.10 < 0.3" in res[1]["reasons"][0] and res[2]["reasons"] == []


def test_b3_without_segmentation_fields_uses_the_stopgap(tmp_path):
    f = image(tmp_path, "a.png")
    res = cg.run([b3row(f, "BRAKE", fields=False), b3row(f, "BRAKE", fields=False, box=(600, 300, 620, 320))], str(tmp_path))
    assert res[0]["reasons"] == [] and res[0]["stopgap"] == "STOPGAP-VIS" and "height 20.0 px < 30.0" in res[1]["reasons"][0]
    assert "| b3 | 2 | 1 | 2 |" in cg.table(res)


def test_single_actor_pilots_need_their_own_visibility(tmp_path):
    f = image(tmp_path, "a.png", (600, 300, 640, 380))
    def r(pilot, variant, key, **kw):
        return dict(row(f, [600, 300, 640, 380], pilot=pilot, variant=variant, key=key), **{"%s_%s" % (key, k): v for k, v in kw.items()})
    ok, hidden, small = (r("a2", "step_out", "walker", px_h=80.0, visible_frac=f_) for f_ in (1.0, 0.1, 1.0))
    small["walker_px_h"] = 20.0
    res = cg.run([ok, hidden, small, r("b2", "stop", "officer", px_h=29.0, visible_frac=1.0)], str(tmp_path))
    assert res[0]["reasons"] == [] and "walker visible 0.10 < 0.3" in res[1]["reasons"][0]
    assert "walker height 20.0 px < 25.0" in res[2]["reasons"][0] and "officer height 29.0 px < 30.0" in res[3]["reasons"][0]


def test_a1_is_exempt_from_the_contrast_gate_but_keeps_the_covariate_and_the_height_gate(tmp_path):
    flat = image(tmp_path, "f.png", (600, 300, 640, 380), colour=(121, 121, 121))
    small = image(tmp_path, "s.png", (600, 300, 606, 310))
    rows = [row(flat, [600, 300, 640, 380], pilot="a1", variant="walker", key="walker"), row(small, [600, 300, 606, 310], pilot="a1", variant="walker", key="walker")]
    res = cg.run(rows, str(tmp_path))
    assert any(r.startswith("contrast") for r in res[0]["reasons"]) and cg.gate_reasons(res[0]) == []
    assert cg.gate_reasons(res[1]) and cg.gate_reasons(res[1])[0].startswith("height")
    bank = tmp_path / "bank.jsonl"
    bank.write_text(json.dumps(rows[0]) + "\n")
    assert cg.main(["--bank", str(bank)]) == 0
    b2 = row(flat, [600, 300, 640, 380])
    assert cg.gate_reasons(cg.run([b2], str(tmp_path))[0])
