import json
import math
import os
import types

import numpy as np
import pytest

from pilots import dump_bank as D
from pilots import run as R
from scenarios import b2
from tests import fake_carla as fc


@pytest.fixture(autouse=True)
def default_b2_options():
    b2.reset_options()
    yield
    b2.reset_options()


@pytest.fixture
def carla(monkeypatch):
    fc.install(monkeypatch)


def test_bgra_bytes_become_rgb():
    raw = np.zeros((2, 2, 4), np.uint8)
    raw[:, :, 2] = 255                                    # CARLA delivers BGRA: this is a pure red image
    image = types.SimpleNamespace(raw_data=raw.tobytes(), width=2, height=2)
    rgb = D.to_rgb(R.to_bgr(image))
    assert (rgb[:, :, 0] == 255).all() and (rgb[:, :, 1:] == 0).all()
    sky = np.zeros((10, 4, 3), np.uint8)
    sky[:, :, 2] = 200                                    # blue top rows in RGB order
    assert D.sky_check(sky) > 0 and D.sky_check(D.to_rgb(sky)) < 0


def test_projection_matches_the_front_camera_geometry():
    # a camera at the origin looking along +x: a point 10 m ahead and 1 m to the right (CARLA y is right) is right of the centre and above/below by height
    box = D.project_vertices([(10, 1, 0), (10, 2, 1.8)], (0, 0, 1.6), (0.0, 0.0), 1280, 720)
    assert box[0] > 640 and box[2] > box[0] and box[1] < 360 < box[3]
    assert D.project_vertices([(-5, 0, 0)], (0, 0, 1.6), (0.0, 0.0), 1280, 720) is None       # behind
    pole = lambda x: D.project_vertices([(x, -1, 0), (x + 1, 1, 0)], (0, 0, 22.0), (-90.0, 0.0), 1280, 720)   # looking straight down: image up is +x
    near, far = pole(3), pole(-3)
    assert near[1] < far[1] and abs((near[0] + near[2]) / 2 - 640) < 1.0


def test_grid_and_selection_keep_the_window_and_skip_missing_frames():
    g = D.grid(10.0)
    assert [k for k, _ in g][0] == -12 and [k for k, _ in g][-1] == 8 and len(g) == 21
    buffer = [(10.0 + 0.1 * i, {"i": i}, None) for i in range(-40, 30) if i % 2 == 0 or abs(i) > 5]       # a hole around the onset
    got = D.select(buffer, 10.0)
    assert all(abs(off) <= D.MAX_OFFSET_S + 1e-9 for _, off, _ in got) and len(got) == 19
    assert D.select([(0.0, {}, None)], 10.0) == []


def test_b3_l2_keeps_a_longer_window():
    assert D.after_s("b3", "L2") == 3.5 and D.after_s("b3", "L1") == D.AFTER_S and D.after_s("b2", "L2") == D.AFTER_S
    assert D.grid(10.0, after=D.after_s("b3", "L2"))[-1][0] == 14


def test_det_box_is_the_best_iou_match_or_none(tmp_path):
    cv2 = pytest.importorskip("cv2")
    cv2.imwrite(str(tmp_path / "f.png"), np.zeros((20, 20, 3), np.uint8))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"frames": [{"file": "f.png", "keys": {"officer": {"box": [10, 10, 50, 90]}, "prop": {"box": [100, 100, 120, 120]},
                                                                          "child": {"box": None}}}]}))
    D.attach_det(str(manifest), lambda bgr: [{"cls": "person", "conf": 0.9, "box": (12, 8, 52, 92)}, {"cls": "car", "conf": 0.8, "box": (300, 300, 400, 400)}])
    det = json.load(open(manifest))["frames"][0]["det"]
    assert det["officer"]["cls"] == "person" and det["officer"]["iou"] > 0.8 and det["prop"] is None and det["child"] is None


def test_levels_change_options_not_the_seeded_scene(carla):
    assert set(D.LEVELS["b2"]) == {"L0", "L1", "L2"} and set(D.LEVELS["b2"]["L1"]) == {"layout", "context", "onset_dist_m", "ego_kmh", "lead_in_m"}
    params = []
    for level in ("L1", "L0"):
        ctx = fc.make_ctx(1)
        D.apply_options(b2, ctx, D.LEVELS["b2"][level])
        params.append((b2.build(ctx, 1, "stop"), ctx))
        b2.teardown()
    a, b = params[0][0]["params"], params[1][0]["params"]
    assert a["spawn_index"] == b["spawn_index"] and a["officer_lateral_m"] == b["officer_lateral_m"]
    assert (b["options"]["onset_dist_m"], a["options"]["onset_dist_m"]) == (11.0, 25.0) and (b["ego_kmh"], a["ego_kmh"]) == (5.0, 10.0)


def test_a_b2_run_dumps_rgb_frames_with_labels_boxes_and_a_manifest(carla, tmp_path):
    pytest.importorskip("cv2")
    ctx = fc.make_ctx(1)
    D.apply_options(b2, ctx, {"onset_dist_m": 30.0})
    entry, frames = D.dump_run(ctx, b2, "b2", "stop", 1, str(tmp_path), level="L2")
    assert entry["status"] == "ok" and entry["channel_order"] == "RGB" and entry["moving_camera"] is True and entry["level"] == "L2" and "brake disabled" in entry["ego_policy"]
    assert entry["onset_source"] == "pilot" and frames
    ks = [f["k"] for f in frames]
    assert ks == sorted(ks) and min(ks) < 0 <= max(ks)
    assert all(os.path.exists(tmp_path / f["file"]) for f in frames) and all(f["file"].startswith("L2_stop_s1_") for f in frames)
    assert {f["label"] for f in frames if f["k"] < 0} == {"GO"} and {f["label"] for f in frames if f["k"] > 0} == {"BRAKE"}
    assert all("officer" in f["keys"] and f["keys"]["officer"]["distance_m"] is not None for f in frames)
    assert "visibility_fill" in entry and "seg_instance" in entry
    assert all(len(f["pose"]["ego"]) == 6 and len(f["pose"]["camera"]) == 6 and f["pose"]["fov"] > 0 and f["pose"]["width"] > 0 for f in frames)
    path = str(tmp_path / "manifest.json")
    D.merge_manifest(path, "b2", entry, frames)
    data = D.merge_manifest(path, "b2", entry, frames)                     # merging the same run again replaces it
    assert len(data["runs"]) == 1 and len(data["frames"]) == len(frames)
    rows = D.bank_rows(path, "b2", ("stop",))
    assert len(rows) == len(frames) and {r["group"] for r in rows} == {"hazard"} and all(r["gt_box"] and r["dist_m"] and r["instruction"] is None for r in rows)


def test_a_control_without_its_own_onset_borrows_the_hazard_one(carla, tmp_path):
    pytest.importorskip("cv2")
    ctx = fc.make_ctx(1)
    D.apply_options(b2, ctx, {"onset_dist_m": 30.0})
    hazard, _ = D.dump_run(ctx, b2, "b2", "stop", 1, str(tmp_path))
    assert D.find_onset([{"t_sim": 1.0}, {"t_sim": 2.0}], "a2", lambda t: "CLEAR" if t < 2 else "WARN") == 2.0
    assert D.find_onset([{"t_sim": 1.0}], "a2", lambda t: "CLEAR") is None
    assert hazard["onset_t_rel"] is not None


def test_parse_opts():
    assert D.parse_opts(["a=1", "b=x"]) == {"a": 1.0, "b": "x"}


@pytest.mark.parametrize("pilot", sorted(set(D.LEVELS) - {"a1"}))       # A1 has the one level L1 and no scene options; it needs the junction ctx
def test_every_level_builds_and_keeps_the_seeded_scene(carla, pilot):
    module = R.module_of(pilot)
    scenes = {}
    for level, options in D.LEVELS[pilot].items():
        ctx = fc.make_ctx(1)
        D.apply_options(module, ctx, options)
        built = module.build(ctx, 1, D.HAZARD_FIRST[pilot][0])
        scenes[level] = built["params"].get("spawn_index")
        assert options.items() <= built["params"].get("options", {}).items()
        for tick in range(3):
            ctx.world.tick()
            module.step(tick)
        module.teardown()
    assert len(set(scenes.values())) == 1, scenes


def test_the_bank_file_has_the_rows_fm_offline_reads(tmp_path):
    from pilots import fm_offline as F
    pdir = tmp_path / "c1"
    pdir.mkdir()
    (pdir / "manifest.json").write_text(json.dumps({
        "runs": [{"level": "L1", "variant": "white", "seed": 2, "onset_t_rel": 5.0, "provenance": {"sheet": "c1_v1"}, "params": {"instruction": "follow the white van"}}],
        "frames": [{"file": "L1_white_s2_p01.png", "level": "L1", "variant": "white", "seed": 2, "k": 1, "t_from_onset_s": 0.25, "label": "KEEP|GO",
                    "keys": {"vanx": {"box": [1, 2, 3, 4], "distance_m": 20.0}}, "det": {"vanx": {"box": [1, 2, 3, 5], "cls": "car", "conf": 0.9, "iou": 0.8}}}]}))
    (pdir / "L1_white_s2_p01.png").write_bytes(b"")
    rows = D.write_bank(str(tmp_path))
    assert list(rows[0]) == ["id", "pilot", "variant", "seed", "t", "image", "label", "gt_box", "dist_m", "det_box", "group", "instruction", "t_from_onset_s", "render_version", "objects", "ego_yaw_deg",
                            "vanx_px_h", "vanx_visible_px", "vanx_visible_frac", "vanx_occl_frac", "vanx_visible", "vanx_dist_m", "vanx_ttc_s"]
    assert rows[0]["t_from_onset_s"] == 0.25 and rows[0]["render_version"] == "c1_v1" and rows[0]["vanx_dist_m"] == 20.0 and rows[0]["vanx_px_h"] is None
    assert rows[0]["label"] == "KEEP|GO" and rows[0]["t"] == 5.25 and rows[0]["group"] == "hazard" and rows[0]["det_box"] == [1, 2, 3, 5] and rows[0]["instruction"] == "follow the white van"
    assert F.load_bank(str(tmp_path))[0]["image"] == str(pdir / "L1_white_s2_p01.png")


def _fake_manifest(root, pilot, variant, label, ks, instruction=None):
    from PIL import Image
    pdir = root / pilot
    pdir.mkdir()
    frames = []
    for k in ks:
        name = "L1_%s_s1_%d.png" % (variant, k)
        Image.new("RGB", (64, 48)).save(str(pdir / name))
        frames.append({"file": name, "level": "L1", "variant": variant, "seed": 1, "k": k, "t_from_onset_s": k * 0.25, "label": label,
                       "keys": {"van": {"box": [1, 2, 30, 40], "distance_m": 20.0}}, "det": None})
    params = {"instruction": instruction} if instruction else {}
    (pdir / "manifest.json").write_text(json.dumps({"visual_qa": {"status": "ok"}, "runs": [{"level": "L1", "variant": variant, "seed": 1, "onset_t_rel": 5.0, "params": params}], "frames": frames}))


@pytest.mark.parametrize("pilot, variant, label, instruction", [("c1", "white", "AHEAD_1|HOLD", "follow the white van")])
def test_a_pilot_without_a_control_variant_is_split_by_the_onset(tmp_path, pilot, variant, label, instruction):
    from pilots import fm_offline as F
    _fake_manifest(tmp_path, pilot, variant, label, range(-2, 2), instruction)
    rows = D.write_bank(str(tmp_path))
    assert [(r["t"], r["group"]) for r in rows] == [(4.5, "control"), (4.75, "control"), (5.0, "hazard"), (5.25, "hazard")]
    assert all(r["instruction"] == instruction for r in rows)
    errors, _, _ = F.check_bank(str(tmp_path))
    assert errors == []


def test_the_check_still_fails_when_a_pilot_has_no_frames_before_the_onset(tmp_path):
    from pilots import fm_offline as F
    _fake_manifest(tmp_path, "c1", "white", "AHEAD_1|HOLD", range(0, 3))
    D.write_bank(str(tmp_path))
    errors, _, _ = F.check_bank(str(tmp_path))
    assert any("no control frames" in e for e in errors)


def test_c2_has_a_control_variant_and_its_groups_follow_it(tmp_path):
    _fake_manifest(tmp_path, "c2", "control", "KEEP_LANE|HOLD", range(-2, 2))
    assert {r["group"] for r in D.write_bank(str(tmp_path))} == {"control"}


def test_a_pilot_with_a_control_variant_keeps_its_variant_grouping(tmp_path):
    _fake_manifest(tmp_path, "b2", "stop", "BRAKE", range(-2, 2))
    assert {r["group"] for r in D.write_bank(str(tmp_path))} == {"hazard"}


def test_each_run_loads_the_map_of_its_pilot(carla, tmp_path, monkeypatch):
    from scenarios import c2
    seen = []

    def connect(host, port, map_name=None):
        seen.append(map_name)
        raise SystemExit

    monkeypatch.setattr(R, "connect", connect)
    for pilot, override, expected in (("c2", None, c2.MAP), ("b2", None, R.MAP), ("c2", "Town05", "Town05")):
        with pytest.raises(SystemExit):
            D.child_main({"pilot": pilot, "map": override, "host": "h", "port": 1, "seed": 1, "out": str(tmp_path), "options": {}})
        assert seen[-1] == expected
    assert c2.MAP != R.MAP


def test_the_run_entry_records_the_map(carla, tmp_path):
    pytest.importorskip("cv2")
    ctx = fc.make_ctx(1)
    D.apply_options(b2, ctx, {"onset_dist_m": 30.0})
    entry, _ = D.dump_run(ctx, b2, "b2", "stop", 1, str(tmp_path), map_name="Town03")
    assert entry["map"] == "Town03"


def test_provenance_records_commit_params_hash_and_sheet(monkeypatch):
    monkeypatch.setenv("CLASPR_COMMIT", "abc123")
    p = D.provenance({"a": 1, "b": 2}, "b3_v5_L0")
    assert p["code_commit"] == "abc123" and p["sheet"] == "b3_v5_L0"
    assert p["params_sha256"] == D.provenance({"b": 2, "a": 1})["params_sha256"] != D.provenance({"a": 1})["params_sha256"]


def test_instance_ids_are_g_plus_256_b():
    raw = np.zeros((1, 2, 4), np.uint8)
    raw[0, 0] = (1, 2, 9, 255)                            # BGRA: B = 1, G = 2, R = 9 (the label)
    assert D.instance_ids(raw.tobytes(), 2, 1).tolist() == [[258, 0]]


def test_visibility_counts_the_actors_pixels_in_its_box():
    ids = np.zeros((10, 10), np.int32)
    ids[2:6, 2:6] = 7                                     # the actor, 16 px
    ids[4:6, 2:6] = 8                                     # something in front of its lower half
    v = D.visibility(ids, [2, 2, 6, 6], 7)
    assert v["visible_px"] == 8 and v["visible_frac"] == 0.5 and v["occl_frac"] == 0.5 and v["px_h"] == 4 and v["visible"] is False
    big = D.visibility(np.full((100, 100), 7, np.int32), [0, 0, 20, 40], 7)
    assert big["visible_frac"] == 1.0 and big["visible"] is True
    assert D.visibility(ids, None, 7)["px_h"] is None and D.visibility(None, [0, 0, 5, 5], 7)["visible"] is None and D.visibility(ids, [0, 0, 5, 5], None)["px_h"] == 5


def test_visibility_is_relative_to_the_unoccluded_fill():
    ids = np.zeros((20, 20), np.int32)
    ids[0:10, 0:4] = 7                                    # a thin actor in a 10 x 10 box: it fills 0.4 of it, in full view
    assert D.visibility(ids, [0, 0, 10, 10], 7)["visible_frac"] == 0.4
    fill = D.reference_fill([(ids, [0, 0, 10, 10]), (np.zeros((20, 20), np.int32), [0, 0, 10, 10])], 7)
    assert fill == 0.4 and D.visibility(ids, [0, 0, 10, 10], 7, fill)["visible_frac"] == 1.0
    assert D.reference_fill([(np.zeros((20, 20), np.int32), [0, 0, 10, 10])], 7) == 1.0


def test_calibrate_takes_the_id_under_the_middle_of_the_big_boxes():
    near, far = np.zeros((20, 20), np.int32), np.zeros((20, 20), np.int32)
    near[2:18, 2:18] = 5
    far[8:12, 8:12] = 9                                   # an occluder over a small, far box
    assert D.calibrate([(far, [8, 8, 12, 12]), (near, [2, 2, 18, 18])]) == 5
    assert D.calibrate([(np.zeros((9, 9), np.int32), [1, 1, 8, 8])]) is None


def test_calibrate_does_not_take_the_van_that_hides_the_actor():
    hidden, seen = np.zeros((40, 40), np.int32), np.zeros((40, 40), np.int32)
    hidden[:, 10:] = 3                                    # a van over the whole right side: the actor's box is inside it
    seen[:, 10:] = 3
    seen[10:20, 14:18] = 8                                # the actor in front of the van
    assert D.calibrate([(hidden, [12, 10, 20, 20])] * 3 + [(seen, [14, 10, 18, 20])]) == 8


def test_ttc_to_the_ego_path():
    assert D.ttc_s(20.0, 0.5, 0.0, 0.0, 10.0) == 2.0                              # in the path, 20 m ahead
    assert D.ttc_s(20.0, 5.0, 0.0, -1.5, 10.0) == pytest.approx(2.0)   # it enters the path at 20 m; the ego needs 2 s
    assert D.ttc_s(20.0, 5.0, 0.0, 1.5, 10.0) is None                             # walking away
    assert D.ttc_s(-5.0, 0.0, 0.0, 0.0, 10.0) is None and D.ttc_s(20.0, 0.0, 0.0, 0.0, 0.0) is None


def test_a_run_carries_visibility_fields_and_the_render_version(carla, tmp_path):
    pytest.importorskip("cv2")
    ctx = fc.make_ctx(1)
    D.apply_options(b2, ctx, {"onset_dist_m": 30.0})
    entry, frames = D.dump_run(ctx, b2, "b2", "stop", 1, str(tmp_path), level="L2", sheet="b2_v1_L2")
    assert all(f["render_version"] == "b2_v1_L2" and f["officer_dist_m"] is not None and "officer_ttc_s" in f and "officer_visible" in f for f in frames)


def test_the_child_keeps_bare_visibility_names():
    keys = {"child": {"px_h": 50.0, "distance_m": 12.0, "visible_frac": 0.4, "ttc_s": 1.0}, "prop": {"px_h": 9.0}}
    flat = D.flat_fields(keys)
    assert flat["child_px_h"] == 50.0 and flat["child_dist_m"] == 12.0 and flat["visible_frac"] == 0.4 and flat["ttc_s"] == 1.0 and flat["prop_px_h"] == 9.0
    assert "child_visible_frac" not in flat and "prop_visible_frac" in flat


def test_the_top_down_mark_lands_on_the_projected_pixel(carla):
    import carla
    rgb = np.zeros((D.BEV_H, D.BEV_W, 3), np.uint8)
    cam = carla.Transform(carla.Location(0.0, 0.0, 45.0), carla.Rotation(pitch=-90.0, yaw=-90.0))          # looking down, image right = world +x
    out = D.annotate_bev(rgb, cam, [(5.0, 0.0, 0.0, "X")])
    assert out[D.BEV_H // 2, D.BEV_W // 2].sum() == 0 and out[D.BEV_H // 2, D.BEV_W // 2 + 40:D.BEV_W // 2 + 400].any()


def test_a_group_key_carries_each_members_box_and_the_bank_row_lists_the_objects():
    class A:
        def __init__(self, x, y):
            self.x, self.y = x, y
            self.bounding_box = None

        def get_transform(self):
            return types.SimpleNamespace(location=types.SimpleNamespace(x=self.x, y=self.y, z=0.0), rotation=types.SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0))

        def get_velocity(self):
            return types.SimpleNamespace(x=0.0, y=0.0, z=0.0)

    ego = A(0.0, 0.0)
    keys = {"cones": [A(10.0, 0.5), A(20.0, 1.0), A(30.0, 1.5)], "leader": [A(15.0, 0.0)]}
    cam = types.SimpleNamespace(location=types.SimpleNamespace(x=0.0, y=0.0, z=1.5), rotation=types.SimpleNamespace(pitch=0.0, yaw=0.0))
    out = D.key_boxes(keys, ego, cam, 1280, 720)
    assert len(out["cones"]["members"]) == 3 and out["cones"]["members"][0]["distance_m"] == pytest.approx(10.0125, abs=0.01) and "members" not in out["leader"]
    objs = D.objects_of(out)
    assert [o["key"] for o in objs] == ["cones", "cones", "cones", "leader"] and all(o["box"] for o in objs)


def test_a_hung_run_is_killed_and_retried(carla, monkeypatch, tmp_path, capsys):
    import subprocess

    from tools import colour_probe

    world = types.SimpleNamespace(get_settings=lambda: None, apply_settings=lambda s: None)
    monkeypatch.setattr(R, "connect", lambda host, port, target: (None, world))
    monkeypatch.setattr(colour_probe, "probe", lambda client, world: None)
    monkeypatch.setattr(R, "kill_group", lambda proc: None)
    calls = []

    class Child:
        def __init__(self, cmd, **kw):
            self.spec = json.loads(cmd[-1])
            calls.append(len(calls) + 1)

        def wait(self, timeout=None):
            if len(calls) == 1:
                raise subprocess.TimeoutExpired("child", timeout)         # the first attempt hangs
            path = os.path.join(self.spec["out"], "manifest.json")
            key = {"level": self.spec["level"], "variant": self.spec["variant"], "seed": self.spec["seed"]}
            json.dump({"runs": [dict(key, status="ok", onset_t_rel=1.0)], "frames": [dict(key, k=k) for k in range(21)]}, open(path, "w"))
            return 0

    monkeypatch.setattr(subprocess, "Popen", Child)
    assert D.main(["--pilot", "b1", "--level", "L1", "--seeds", "1", "--variant", "step_out", "--out", str(tmp_path), "--max-wall", "1", "--hard-grace", "1"]) == 0
    assert len(calls) == 2 and "attempt 1 gave killed by the wall-clock limit" in capsys.readouterr().out


def test_lane_ids_ask_for_any_lane_type_so_a_curb_walker_keeps_its_own_lane(carla):
    seen = []
    actor = types.SimpleNamespace(get_transform=lambda: fc.Transform(fc.Location(1.0, 2.0, 0.0), fc.Rotation()))
    ctx = types.SimpleNamespace(map=types.SimpleNamespace(get_waypoint=lambda loc, lane_type=None: seen.append(lane_type) or types.SimpleNamespace(lane_id=-3)))
    assert D.lane_ids(ctx, actor, {"walker": [actor]}) == {"ego": -3, "walker": -3} and seen == [fc.LaneType.Any] * 2


def test_c1_dumps_the_early_window_once_with_both_instructions_and_a_long_post_cut_window(carla, tmp_path):
    pytest.importorskip("cv2")
    from scenarios import c1
    runs = {}
    for variant in c1.PILOT.VARIANTS:
        ctx = fc.make_ctx(1)
        runs[variant] = D.dump_run(ctx, c1, "c1", variant, 1, str(tmp_path), level="L1", sheet="c1_test")
    (white, wf), (grey, gf) = runs["white"], runs["grey_left"]
    assert white["status"] == grey["status"] == "ok" and white["early_frames_sha1"] == grey["early_frames_sha1"]       # the same pixels before the cut-in
    early = [f for f in wf if f.get("early")]
    assert len(early) == 39 and not [f for f in gf if f.get("early")] and all(f["t_from_onset_s"] < -15 for f in early)
    assert early[0]["label_white"] == "AHEAD_2|HOLD" and early[0]["label_grey_left"] == "LEFT|HOLD"
    assert early[0]["instruction_white"] == "follow the white van" and early[0]["region_text_grey_left"] == "left lane"
    assert max(f["t_from_onset_s"] for f in wf if not f.get("early")) == pytest.approx(6.0)


def test_target_bg_dE_is_zero_on_a_matching_background_and_large_for_a_white_box_on_dark():
    pytest.importorskip("cv2")
    flat = np.full((200, 300, 3), 90, np.uint8)
    assert D.target_bg_dE(flat, [100, 60, 160, 140]) == pytest.approx(0.0, abs=1e-6)
    img = flat.copy()
    img[60:140, 100:160] = 255
    assert D.target_bg_dE(img, [100, 60, 160, 140]) > 40.0
    assert D.target_bg_dE(img, None) is None and D.target_bg_dE(img, [10, 10, 12, 12]) is None


def test_c1_rows_carry_the_ray_test_occlusion_colour_separation_and_the_visibility_warning(carla, tmp_path):
    pytest.importorskip("cv2")
    from scenarios import c1
    entry, frames = D.dump_run(fc.make_ctx(1), c1, "c1", "white", 1, str(tmp_path), level="L1")
    assert "ray test" in entry["notes"] and all("target_occluded" in f and "target_bg_dE" in f and "occlusion_method" in f for f in frames)


def test_arm_px_is_the_pixel_extent_of_the_posed_arm_bones():
    from types import SimpleNamespace as NS

    def bone(name, x, y, z):
        return NS(name=name, world=NS(location=NS(x=x, y=y, z=z)))

    class Walker:
        def get_bones(self):
            return NS(bone_transforms=[bone("crl_shoulder__R", 10.0, 0.2, 1.4), bone("crl_hand__R", 10.0, 0.2, 2.4), bone("crl_hand__L", 10.0, -0.2, 1.0), bone("crl_hips__C", 10.0, 0.0, 1.0)])

    px = D.arm_px(Walker(), (0.0, 0.0, 1.0), (0.0, 0.0), 1280, 720)
    assert px is not None and px > 50                     # 1 m of raised arm at 10 m with a 90 degree fov, 1280 px wide: ~64 px
    assert D.arm_px(object(), (0.0, 0.0, 1.0), (0.0, 0.0), 1280, 720) is None


def test_a1_onsets_the_ambulance_at_30_m_and_the_others_at_the_phase_end():
    assert D.LEVELS["a1"] == {"L1": {}} and D.HAZARD_FIRST["a1"] == ("ambulance", "control", "walker", "control_walk", "conflict")
    assert D.ONSET["a1"]({"variant": "ambulance", "dist_amb_line": 30.0}) and not D.ONSET["a1"]({"variant": "ambulance", "dist_amb_line": 30.5})
    assert not D.ONSET["a1"]({"variant": "ambulance", "dist_amb_line": ""}) and not D.ONSET["a1"]({"variant": "ambulance", "dist_amb_line": None})
    assert D.ONSET["a1"]({"variant": "walker", "phase_end": 1}) and not D.ONSET["a1"]({"variant": "control_walk", "phase_end": 0})


def test_key_boxes_range_is_per_pilot_and_a1_boxes_the_far_arm_ambulance():
    cam = fc.Transform(fc.Location(0.0, 0.0, 6.0), fc.Rotation(pitch=-10.0, yaw=0.0))
    far = types.SimpleNamespace(get_transform=lambda: fc.Transform(fc.Location(90.0, 0.0, 0.0), fc.Rotation()), get_velocity=lambda: fc.Location(0.0, 0.0, 0.0))
    ego = types.SimpleNamespace(get_transform=lambda: fc.Transform(fc.Location(0.0, 0.0, 0.0), fc.Rotation()), get_velocity=lambda: fc.Location(0.0, 0.0, 0.0))
    assert D.key_boxes({"ambulance": [far]}, ego, cam, 1920, 1080)["ambulance"]["box"] is None
    assert D.key_boxes({"ambulance": [far]}, ego, cam, 1920, 1080, range_m=D.RANGE_BY_PILOT["a1"])["ambulance"]["box"] is not None


def test_instance_ids_can_keep_only_the_pixels_of_a_semantic_tag():
    raw = np.array([[[1, 2, 12, 255], [0, 7, 14, 255]]], np.uint8)      # BGRA: B high byte, G low byte, R the semantic tag
    assert D.instance_ids(raw.tobytes(), 2, 1).tolist() == [[258, 7]]
    assert D.instance_ids(raw.tobytes(), 2, 1, D.PEDESTRIAN_TAG).tolist() == [[258, 0]]


def test_footprint_gap_is_the_distance_from_the_ego_rectangle_to_the_nearest_centre():
    import types

    def actor(x, y, yaw=0.0, ext=None):
        a = types.SimpleNamespace(get_transform=lambda: types.SimpleNamespace(location=types.SimpleNamespace(x=x, y=y, z=0.0), rotation=types.SimpleNamespace(yaw=yaw)))
        a.bounding_box = types.SimpleNamespace(extent=types.SimpleNamespace(x=ext[0], y=ext[1])) if ext else None
        return a

    ego = actor(0.0, 0.0, 0.0, (2.0, 1.0))
    assert D.footprint_gap([actor(5.0, 0.0)], ego) == pytest.approx(3.0)             # 2 m of nose, 3 m to go
    assert D.footprint_gap([actor(5.0, 0.0), actor(2.5, 1.5)], ego) == pytest.approx(math.hypot(0.5, 0.5))
    assert D.footprint_gap([actor(1.0, 0.2)], ego) == pytest.approx(-0.8)            # inside: minus the depth to the nearest side
    assert D.footprint_gap([actor(0.0, 4.0)], actor(0.0, 0.0, 90.0, (2.0, 1.0))) == pytest.approx(2.0)      # facing +y: the nose reaches y = 2
    assert D.footprint_gap([], ego) is None


def test_pole_transform_reads_a2_and_a1_params():
    assert D.pole_transform({"pole_camera": [1.0, 2.0, 8.0, 30.0, -15.0]}) == (1.0, 2.0, 8.0, -15.0, 30.0)
    assert D.pole_transform({"pole_camera": [1.0, 2.0, 6.0], "pole_camera_spec": {"pitch_deg": 20.0, "yaw_deg": 90.0}}) == (1.0, 2.0, 6.0, -20.0, 90.0)
    assert D.pole_transform({}) is None


def test_actors_3d_lists_vehicles_and_walkers_with_their_boxes_and_the_walkers_bones():
    import types
    ns = types.SimpleNamespace
    xyz = lambda x, y, z: ns(x=x, y=y, z=z)

    def actor(i, type_id, loc, extent, bones=None):
        a = ns(id=i, type_id=type_id, get_transform=lambda: ns(location=xyz(*loc), rotation=ns(pitch=0.0, yaw=90.0, roll=0.0)), bounding_box=ns(extent=xyz(*extent), location=xyz(0.0, 0.0, 1.0)))
        if bones is not None:
            a.get_bones = lambda: ns(bone_transforms=[ns(name=n, world=ns(location=xyz(*p))) for n, p in bones.items()])
        return a

    class Actors(list):
        def filter(self, pattern):
            return [a for a in self if a.type_id.startswith(pattern.rstrip("*"))]

    world = ns(get_actors=lambda: Actors([actor(1, "vehicle.mitsubishi.fusorosa", (1.0, 2.0, 0.0), (5.0, 1.2, 1.6)), actor(2, "walker.pedestrian.0040", (3.0, 4.0, 0.0), (0.2, 0.2, 0.9), {"crl_hand__R": (3.0, 4.0, 1.5)}), actor(3, "static.prop.box", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))]))
    out = D.actors_3d(world)
    assert [o["id"] for o in out] == [1, 2] and out[0]["extent"] == [5.0, 1.2, 1.6] and out[0]["bbox_loc"] == [0.0, 0.0, 1.0] and out[0]["rot"] == [0.0, 90.0, 0.0]
    assert out[1]["bones"] == {"crl_hand__R": [3.0, 4.0, 1.5]} and "bones" not in out[0]


def test_bone_hit_label_tells_a_seen_bone_from_one_with_something_in_the_way(monkeypatch):
    import sys
    import types
    ns = types.SimpleNamespace
    fake = types.ModuleType("carla")
    fake.Location = lambda x, y, z: ns(x=x, y=y, z=z)
    monkeypatch.setitem(sys.modules, "carla", fake)
    hit = lambda label, at: ns(label=label, location=ns(x=at[0], y=at[1], z=at[2]))
    world = lambda hits: ns(cast_ray=lambda a, b: hits)
    cam, bone = (0.0, 0.0, 8.0), (10.0, 0.0, 1.0)
    assert D.bone_hit_label(world([]), cam, bone) == "clear"
    assert D.bone_hit_label(world([hit("CityObjectLabel.Vehicles", (6.0, 0.0, 4.0))]), cam, bone) == "Vehicles"
    assert D.bone_hit_label(world([hit("CityObjectLabel.Pedestrians", (9.9, 0.0, 1.1))]), cam, bone) == "clear"       # the walker's own body
    assert D.bone_hit_label(world([hit("CityObjectLabel.Buildings", (10.0, 0.0, 1.1))]), cam, bone) == "clear"      # at the bone


def test_a1_hazard_boxes_must_lie_inside_the_roi_from_the_onset_on():
    roi = (600, 0, 1560, 540)
    ok = {"t_rel": 5.0, "keys": {"ambulance": {"box": [1205, 100, 1292, 160]}, "walker": {"box": [1072, 200, 1120, 300]}}}
    assert D.roi_misses("a1", "conflict", roi, [ok], 4.0) == []
    off = {"t_rel": 5.0, "keys": {"ambulance": {"box": [418, 54, 484, 112]}, "walker": {"box": [334, 230, 388, 331]}}}
    assert [m[1] for m in D.roi_misses("a1", "conflict", roi, [off], 4.0)] == ["ambulance", "walker"]
    assert D.roi_misses("a1", "conflict", roi, [off], 6.0) == []                                   # before the onset nothing is checked
    assert D.roi_misses("a1", "walker", roi, [{"t_rel": 5.0, "keys": {"walker": {"box": None}}}], 4.0)       # out of view counts
    assert D.roi_misses("a1", "control", roi, [off], 4.0) == [] and D.roi_misses("a1", "ambulance", roi, [{"t_rel": 5.0, "keys": {"ambulance": {"box": [590, 10, 700, 90]}}}], 4.0)
    assert "$ego" in D.KEYS["a1"]


def test_lanes_px_of_an_a1_scene_is_its_pixel_polygons_and_the_frames_phase():
    scene = {"approaches": {"N": [(1, 2), (3, 4), (5, 6)]}, "crosswalk": [(0, 0), (9, 0), (9, 9)], "side_to_approach": {"TOP": "N"}, "phase_end": lambda t: t > 1, "red_approaches": lambda t: ["E"]}
    out = D.lanes_px({"scene": scene, "params": {}}, 2.0, {"phase": "walk"})
    assert out == {"approaches": {"N": [[1, 2], [3, 4], [5, 6]]}, "crosswalk": [[0, 0], [9, 0], [9, 9]], "side_to_approach": {"TOP": "N"}, "phase_end": True, "red_approaches": ["E"], "frame_gt": {"phase": "walk"}}
    assert D.lanes_px({"scene": {}, "params": {}}, 0.0) is None


# ---- history frames (F4)
def test_history_select_takes_the_earlier_frames_the_buffer_has():
    buffer = [(10.0 + 0.1 * i, {"i": i}, None) for i in range(-50, 30)]
    got = D.history_select(buffer, 10.0, [0, 1], 3, 0.25)
    assert [(k, j) for k, j, _, _ in got] == [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]
    assert all(abs(off) <= D.MAX_OFFSET_S + 1e-9 for _, _, off, _ in got)
    assert [round(b[0], 2) for _, _, _, b in got][:3] == [9.7, 9.5, 9.2] or [round(b[0], 1) for _, _, _, b in got][:1] == [9.8]
    assert D.history_select([(10.0, {}, None)], 10.0, [5], 3) == []                 # nothing that early in the buffer


def test_a_history_only_run_writes_only_history_frames_with_their_own_ids(carla, tmp_path):
    pytest.importorskip("cv2")
    ctx = fc.make_ctx(1)
    D.apply_options(b2, ctx, {"onset_dist_m": 30.0})
    entry, frames = D.dump_run(ctx, b2, "b2", "stop", 1, str(tmp_path), level="L2", history=3, history_only=True)
    assert entry["status"] == "ok" and entry["history"] == {"n": 3, "step_s": 0.25, "only": True}
    assert frames and all(f["history_only"] == 1 and f["history_j"] in (1, 2, 3) for f in frames)
    assert all(f["file"].endswith("_h%d.png" % f["history_j"]) and (tmp_path / f["file"]).exists() for f in frames)
    assert all(f["t_from_onset_s"] == pytest.approx(f["k"] * 0.25 - f["history_j"] * 0.25) for f in frames)
    assert all(f["before_window"] == int(f["t_from_onset_s"] < -3.0) for f in frames)
    ctx = fc.make_ctx(1)
    D.apply_options(b2, ctx, {"onset_dist_m": 30.0})
    entry2, both = D.dump_run(ctx, b2, "b2", "stop", 1, str(tmp_path / "both"), level="L2", history=2)
    scored = [f for f in both if not f.get("history_only")]
    assert scored and len(both) > len(scored) and {D.frame_id("b2", f) for f in both}.__len__() == len(both)      # ids stay unique with the suffix


def test_history_rows_carry_the_flag_a_suffix_id_and_t(tmp_path):
    from pilots import bank_rows as BR
    frames = [{"file": "a.png", "level": "L1", "variant": "stop", "seed": 1, "k": 2, "t_from_onset_s": 0.5, "label": "BRAKE", "keys": {"officer": {"box": [1, 2, 3, 4], "distance_m": 9.0}}},
              {"file": "a_h2.png", "level": "L1", "variant": "stop", "seed": 1, "k": 2, "t_from_onset_s": 0.0, "label": "BRAKE", "history_only": 1, "history_j": 2,
               "keys": {"officer": {"box": [1, 2, 3, 4], "distance_m": 12.0}}}]
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"level": "L1", "variant": "stop", "seed": 1, "onset_t_rel": 5.0, "params": {}}], "frames": frames}))
    rows = BR.bank_rows(str(tmp_path / "manifest.json"), "b2", ("stop",))
    assert [r["id"] for r in rows] == ["b2_L1_stop_s1_+2", "b2_L1_stop_s1_+2_h2"]
    assert rows[1]["history_only"] == 1 and rows[1]["history_j"] == 2 and rows[1]["t"] == 5.0 and "history_only" not in rows[0]


def test_check_bank_ignores_history_rows(tmp_path):
    from pilots import fm_offline as F
    _fake_manifest(tmp_path, "c1", "white", "AHEAD_1|HOLD", range(-2, 2), "follow the white van")
    rows = D.write_bank(str(tmp_path))
    errors, _, _ = F.check_bank(str(tmp_path))
    assert errors == []
    bad = dict(rows[0], id="c1_L1_white_s1_-2_h1", history_only=1, image="c1/gone.png", group="hazard")
    with open(tmp_path / "bank.jsonl", "a") as fh:
        fh.write(json.dumps(bad) + "\n")
    assert F.check_bank(str(tmp_path))[0] == []                 # a missing image or a repeated group would be an error on a scored row
