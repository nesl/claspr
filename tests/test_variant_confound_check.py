"""tools/variant_confound_check.py: hazard and control variants must differ only in the declared cue."""
import copy
import importlib.util
import json
import os
import types
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("vcc", Path(__file__).resolve().parents[1] / "tools" / "variant_confound_check.py")
vcc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vcc)


WEATHER = {"cloudiness": 10.0, "precipitation": 0.0, "sun_altitude_angle": 60.0, "fog_density": 0.0}


def frame(variant, k, seed=1, level="L1", actor="officer", **kw):
    key = {"box": [600, 300, 640, 420], "distance_m": 30.0 - 2 * k, "n": 1, "ahead_m": 30.0 - 2 * k, "right_m": 3.0, "yaw_rel_deg": 180.0}
    key.update(kw)
    return {"file": "%s_%d.png" % (variant, k), "level": level, "variant": variant, "seed": seed, "k": k, "t_from_onset_s": 0.25 * k, "label": "GO",
            "keys": {actor: key}, "ego_speed": 11.0}


def run(variant, seed=1, level="L1", actor="officer", **kw):
    r = {"level": level, "variant": variant, "seed": seed, "status": "ok", "weather": dict(WEATHER), "camera": "front", "ego_policy": "p", "options": {"a": 1},
         "params": {"ego_kmh": 40.0}, "actor_types": {actor: {"type_id": "walker.pedestrian.0005", "extent": [0.3, 0.3, 0.9]}}}
    r.update(kw)
    return r


def manifest(pilot="b2", variants=("stop", "wave", "idle"), ks=range(-3, 4), mutate=None, actor="officer"):
    data = {"pilot": pilot, "runs": [run(v, actor=actor) for v in variants], "frames": [frame(v, k, actor=actor) for v in variants for k in ks]}
    if mutate:
        mutate(data)
    return data


def flagged(data, pilot="b2"):
    return vcc.check(data, pilot)[0]


def edit_frames(variant, **kw):
    def go(data):
        for f in data["frames"]:
            if f["variant"] == variant:
                f["keys"]["officer"].update(kw)
    return go


def test_identical_variants_pass():
    findings, notes, compared = vcc.check(manifest(), "b2")
    assert findings == [] and notes == [] and compared == 2 * 7                           # two pairs (stop vs wave, stop vs idle) x 7 frames x 1 actor


def test_the_qa_bug_a_stop_officer_facing_away_is_flagged_before_and_after_the_onset():
    findings = flagged(manifest(mutate=edit_frames("stop", yaw_rel_deg=0.0)))
    assert findings and {f["feature"] for f in findings} == {"yaw_rel_deg"} and {f["k"] for f in findings} == set(range(-3, 4))
    assert {(f["a"], f["b"]) for f in findings} == {("stop", "wave"), ("stop", "idle")} and findings[0]["value_a"] == 0.0 and findings[0]["value_b"] == 180.0
    assert flagged(manifest(mutate=edit_frames("stop", yaw_rel_deg=175.0))) == []        # inside the 10 degree tolerance
    assert flagged(manifest(mutate=edit_frames("stop", yaw_rel_deg=-175.0))) == []        # the wrap: 180 vs -175 is 5 degrees


def test_position_distance_and_speed_have_tolerances():
    assert flagged(manifest(mutate=edit_frames("wave", right_m=3.4))) == []
    assert {f["feature"] for f in flagged(manifest(mutate=edit_frames("wave", right_m=4.0)))} == {"right_m"}
    assert {f["feature"] for f in flagged(manifest(mutate=edit_frames("wave", distance_m=45.0, ahead_m=45.0)))} >= {"distance_m", "ahead_m"}

    def speed(data):
        for f in data["frames"]:
            if f["variant"] == "idle":
                f["ego_speed"] = 14.0
    assert {f["feature"] for f in flagged(manifest(mutate=speed))} == {"ego_speed"}


def test_the_cue_may_change_the_box_after_the_onset_but_not_before_it():
    def taller(data):                                   # the raised arm makes the officer's box taller from the onset
        for f in data["frames"]:
            if f["variant"] == "stop" and f["k"] >= 0:
                f["keys"]["officer"]["box"] = [600, 250, 660, 420]
    assert flagged(manifest(mutate=taller)) == []
    def taller_early(data):
        for f in data["frames"]:
            if f["variant"] == "stop" and f["k"] == -2:
                f["keys"]["officer"]["box"] = [600, 250, 660, 420]
    findings = flagged(manifest(mutate=taller_early))
    assert {f["k"] for f in findings} == {-2} and {f["feature"] for f in findings} == {"box_h", "box_w"}
    def tiny(data):                                     # 3 px is below the absolute floor
        for f in data["frames"]:
            if f["variant"] == "stop":
                f["keys"]["officer"]["box"] = [600, 300, 640, 423]
    assert flagged(manifest(mutate=tiny)) == []


def test_visible_in_one_variant_only_is_flagged_before_the_onset():
    def hidden(data):
        for f in data["frames"]:
            if f["variant"] == "wave" and f["k"] == -1:
                f["keys"]["officer"]["box"] = None
    findings = flagged(manifest(mutate=hidden))
    assert any(f["feature"] == "in_view" and f["k"] == -1 for f in findings)


def test_weather_blueprint_size_and_params_must_match():
    def weather(data):
        next(r for r in data["runs"] if r["variant"] == "idle")["weather"]["sun_altitude_angle"] = 20.0
    assert [f["feature"] for f in flagged(manifest(mutate=weather))] == ["weather.sun_altitude_angle"]

    def blueprint(data):
        next(r for r in data["runs"] if r["variant"] == "wave")["actor_types"]["officer"]["type_id"] = "walker.pedestrian.0001"
    assert [f["feature"] for f in flagged(manifest(mutate=blueprint))] == ["blueprint of officer"]

    def size(data):
        next(r for r in data["runs"] if r["variant"] == "wave")["actor_types"]["officer"]["extent"] = [0.3, 0.3, 1.1]
    assert [f["feature"] for f in flagged(manifest(mutate=size))] == ["size of officer"]

    def params(data):
        next(r for r in data["runs"] if r["variant"] == "wave")["params"]["ego_kmh"] = 30.0
    assert [f["feature"] for f in flagged(manifest(mutate=params))] == ["param ego_kmh"]

    def options(data):
        next(r for r in data["runs"] if r["variant"] == "wave")["options"] = {"a": 2}
    assert [f["feature"] for f in flagged(manifest(mutate=options))] == ["options"]


def test_motion_of_the_cue_is_exempt_after_the_onset_for_a_walking_pedestrian():
    def moves(data):
        for f in data["frames"]:
            if f["variant"] == "step_out" and f["k"] >= 0:
                f["keys"]["walker"].update(yaw_rel_deg=90.0, right_m=-1.0, ahead_m=5.0, distance_m=8.0)
    data = manifest("b1", ("step_out", "parallel"), mutate=moves, actor="walker")
    assert vcc.check(data, "b1")[0] == []
    def early(data):
        for f in data["frames"]:
            if f["variant"] == "step_out" and f["k"] == -1:
                f["keys"]["walker"]["yaw_rel_deg"] = 90.0
    data = manifest("b1", ("step_out", "parallel"), mutate=early, actor="walker")
    assert {f["k"] for f in vcc.check(data, "b1")[0]} == {-1}


def test_an_actor_in_one_variant_only_is_not_compared_and_c1_pairs_its_two_variants():
    data = manifest("b3", ("prop_child", "prop_only"), actor="prop")
    for f in data["frames"]:
        if f["variant"] == "prop_child":
            f["keys"]["child"] = dict(f["keys"]["prop"], yaw_rel_deg=0.0)
    assert vcc.check(data, "b3")[0] == []
    data = manifest("c1", ("white", "grey_left"), actor="g2")
    assert vcc.pairs("c1", data) == [("L1", 1, "white", "grey_left")]
    for f in data["frames"]:
        if f["variant"] == "grey_left":
            f["keys"]["g2"]["right_m"] = 9.0
    assert {f["feature"] for f in vcc.check(data, "c1")[0]} == {"right_m"}


def test_c2_has_no_pair_and_old_manifests_note_what_was_not_recorded():
    findings, notes, compared = vcc.check(manifest("c2", ("taper",), actor="cones"), "c2")
    assert findings == [] and compared == 0 and "nothing compared" in notes[0]
    old = manifest()
    for r in old["runs"]:
        r.pop("weather"), r.pop("actor_types")
    for f in old["frames"]:
        for k in ("ahead_m", "right_m", "yaw_rel_deg"):
            f["keys"]["officer"].pop(k)
    findings, notes, compared = vcc.check(old, "b2")
    assert findings == [] and compared > 0
    assert {n.split(":")[1].split(" not")[0].strip() for n in notes} == {"weather", "actor_types", "ahead_m", "right_m", "yaw_rel_deg"}


def write(tmp_path, data, pilot="b2"):
    os.makedirs(os.path.join(str(tmp_path), pilot), exist_ok=True)
    path = os.path.join(str(tmp_path), pilot, "manifest.json")
    json.dump(data, open(path, "w"))
    return path


def test_cli_exit_codes_and_report(tmp_path, capsys):
    write(tmp_path, manifest())
    assert vcc.main(["--bank-root", str(tmp_path)]) == 0 and "ok" in capsys.readouterr().out
    write(tmp_path, manifest(mutate=edit_frames("stop", yaw_rel_deg=0.0)))
    out_file = os.path.join(str(tmp_path), "t.md")
    assert vcc.main(["--bank-root", str(tmp_path), "--out", out_file]) == 1
    text = capsys.readouterr().out
    assert "FAILED" in text and "yaw_rel_deg" in text and "stop vs wave" in text and open(out_file).read().startswith("# Variant confound check")
    assert vcc.main(["--bank-root", str(tmp_path / "nothing_here")]) == 2
    bad = os.path.join(str(tmp_path), "bad.json")
    open(bad, "w").write("{not json")
    assert vcc.main(["--manifest", bad]) == 2
    assert vcc.main(["--manifest", write(tmp_path, {"pilot": "b2"})]) == 0                  # a manifest with no runs (a visual_qa stub): nothing to compare, noted
    assert "nothing compared" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        vcc.main([])


def test_fm_offline_check_bank_fails_on_a_confounded_bank(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image
    from pilots import fm_offline as fo
    rows = []
    for v, label, group in (("stop", "BRAKE", "hazard"), ("wave", "GO", "control")):
        Image.new("RGB", (64, 48)).save(os.path.join(str(tmp_path), v + ".png"))
        rows.append({"id": v, "pilot": "b2", "variant": v, "seed": 1, "t": 0.0, "image": v + ".png", "label": label, "gt_box": None, "det_box": None,
                     "dist_m": 20.0, "group": group})
    with open(os.path.join(str(tmp_path), "bank.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    signed = lambda data: dict(data, visual_qa={"status": "ok"})                         # flash's gate: every pilot's manifest needs a visual_qa sign-off
    write(tmp_path, signed(manifest(variants=("stop", "wave"))))
    assert fo.check_bank(str(tmp_path))[0] == []
    write(tmp_path, signed(manifest(variants=("stop", "wave"), mutate=edit_frames("stop", yaw_rel_deg=0.0))))
    errors = fo.check_bank(str(tmp_path))[0]
    assert errors and all(e.startswith("confound: b2") for e in errors) and "yaw_rel_deg of officer" in errors[0]


def test_dump_bank_records_pose_weather_and_actor_types():
    from pilots import dump_bank as db
    T = lambda x, y, yaw: types.SimpleNamespace(location=types.SimpleNamespace(x=x, y=y, z=0.0), rotation=types.SimpleNamespace(yaw=yaw, pitch=0.0, roll=0.0))
    ego = types.SimpleNamespace(get_transform=lambda: T(0.0, 0.0, 0.0))
    officer = types.SimpleNamespace(get_transform=lambda: T(10.0, 2.0, 180.0), type_id="walker.pedestrian.0005",
                                    bounding_box=types.SimpleNamespace(extent=types.SimpleNamespace(x=0.3, y=0.3, z=0.9)))
    pose = db.pose_in_ego([officer], ego)
    assert pose["ahead_m"] == pytest.approx(10.0) and pose["right_m"] == pytest.approx(2.0) and abs(pose["yaw_rel_deg"]) == pytest.approx(180.0)     # facing the ego
    assert db.pose_in_ego([], ego) == {}
    rotated = types.SimpleNamespace(get_transform=lambda: T(0.0, 0.0, 90.0))                  # ego faces +y; right of it is -x
    far = types.SimpleNamespace(get_transform=lambda: T(-3.0, 5.0, 90.0))
    assert db.pose_in_ego([far], rotated) == {"ahead_m": pytest.approx(5.0), "right_m": pytest.approx(3.0), "yaw_rel_deg": pytest.approx(0.0)}
    world = types.SimpleNamespace(get_weather=lambda: types.SimpleNamespace(cloudiness=20.0, sun_altitude_angle=45.0))
    w = db.weather_of(world)
    assert w["cloudiness"] == 20.0 and w["sun_altitude_angle"] == 45.0 and w["fog_density"] is None and db.weather_of(types.SimpleNamespace()) is None
    assert db.actor_types({"officer": [officer], "none": []}) == {"officer": {"type_id": "walker.pedestrian.0005", "extent": [0.3, 0.3, 0.9]}}


def test_excluded_confound_frames_are_not_compared():
    def drop(data):
        for f in data["frames"]:
            if f["variant"] == "stop" and f["k"] == 0:
                f["keys"]["officer"]["yaw_rel_deg"] = 0.0
                f["excluded_confound"] = 1
    assert flagged(manifest(mutate=drop)) == []


def test_a_group_with_no_member_in_one_variant_is_not_compared():
    key = lambda n: {"cones": {"box": None, "distance_m": 10.0 if n else None, "n": n}}
    fa = {"k": -1, "keys": key(5), "ego_speed": 8.0}
    fb = {"k": -1, "keys": key(0), "ego_speed": 8.0}
    flags, _, compared = vcc.compare_frames("c2", [fa], [fb])
    assert flags == [] and compared == 0


def test_a1_pairs_compare_the_ego_and_the_camera_pose():
    def cam_frames(data, variant, x):
        for f in data["frames"]:
            f["pose"] = {"camera": [x if f["variant"] == variant else 1.0, 2.0, 6.0, -30.0, 90.0, 0.0]}
    data = manifest("a1", ("ambulance", "control"), actor="ego")
    cam_frames(data, "none", 1.0)
    findings, _, compared = vcc.check(data, "a1")
    assert findings == [] and compared == 2 * 7                                  # the ego key and the camera pose, 7 frames
    cam_frames(data, "control", 1.5)
    findings, _, _ = vcc.check(data, "a1")
    assert {f["actor"] for f in findings} == {"camera"} and len(findings) == 7
