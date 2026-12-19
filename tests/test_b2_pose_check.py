import json
import types

import numpy as np

from pilots import dump_bank as D
from scenarios import b2
from tests import fake_carla as fc
from tools import b2_pose_check as P


def frame(variant, seed, k, dz, level="L0"):
    return {"level": level, "variant": variant, "seed": seed, "k": k, "keys": {"officer": {"wrist_dz_m": dz}}}


def bank(seed, stop, wave, idle=-0.5):
    return [frame(v, seed, k, dz) for v, dz in (("stop", stop), ("wave", wave), ("idle", idle)) for k in range(-12, 9)]


def test_check_passes_a_raised_arm_and_fails_an_arm_that_stays_down_or_has_no_value():
    frames = bank(4, 0.5, 0.0) + bank(5, 0.5, -0.45) + bank(6, None, 0.0) + bank(7, 0.5, 0.0) + [frame("stop", 7, 3, -0.5, level="L1")]
    got = P.check(frames)
    assert got[("L0", 4)] == {"ok": True, "min_diff_m": 0.5, "missing": 0}
    assert not got[("L0", 5)]["ok"] and abs(got[("L0", 5)]["min_diff_m"] - 0.05) < 1e-9
    assert not got[("L0", 6)]["ok"] and got[("L0", 6)]["missing"] == 7
    assert ("L1", 7) not in got and P.check(frames, ("L1",))[("L1", 7)]["missing"] == 14


def test_wrist_dz_is_the_higher_wrist_above_its_shoulder_from_the_bones():
    def bone(name, z):
        return types.SimpleNamespace(name=name, world=types.SimpleNamespace(location=types.SimpleNamespace(x=0, y=0, z=z)))

    class Walker:
        def __init__(self, hand_r):
            self.hand_r = hand_r

        def get_bones(self):
            return types.SimpleNamespace(bone_transforms=[bone("crl_shoulder__R", 1.4), bone("crl_hand__R", self.hand_r), bone("crl_shoulder__L", 1.4), bone("crl_hand__L", 0.9)])

    assert abs(D.wrist_dz_m(Walker(1.9)) - 0.5) < 1e-9 and abs(D.wrist_dz_m(Walker(0.8)) + 0.5) < 1e-9
    assert D.wrist_dz_m(object()) is None
    assert D.flat_fields({"officer": {"wrist_dz_m": 0.4, "arm_px": 3}})["officer_wrist_dz_m"] == 0.4


def test_magenta_share_counts_only_near_pure_magenta():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:5, :] = (255, 0, 255)
    img[5:, :] = (255, 255, 0)                     # the yellow of striped tights is not magenta
    assert P.magenta_frac(img, [0, 0, 10, 10]) == 0.5 and P.magenta_frac(img, [0, 5, 10, 10]) == 0.0 and P.magenta_frac(img, [20, 20, 30, 30]) == 0.0


def test_apply_excludes_failed_seeds_in_manifest_and_bank_rows(tmp_path):
    frames = bank(4, 0.5, 0.5) + bank(5, 0.5, -0.45)
    runs = [{"level": "L0", "seed": s, "actor_types": {"officer": {"type_id": "walker.pedestrian.0035"}}} for s in (4, 5)]
    (tmp_path / "b2").mkdir()
    (tmp_path / "b2" / "manifest.json").write_text(json.dumps({"frames": frames, "runs": runs}))
    (tmp_path / "bank.jsonl").write_text("".join(json.dumps({"id": "b2_L0_stop_s%d_3" % s, "pilot": "b2", "seed": s}) + "\n" for s in (4, 5)))
    md = tmp_path / "t.md"
    assert P.main(["--bank", str(tmp_path), "--md", str(md), "--apply"]) == 0
    man = json.load(open(tmp_path / "b2" / "manifest.json"))
    assert {f["seed"] for f in man["frames"] if f.get("excluded_render")} == {5}
    assert [json.loads(l).get("excluded_render") for l in open(tmp_path / "bank.jsonl")] == [None, 1]
    assert "FAIL" in md.read_text() and man["flags_applied"]["pose_check"]["failed"] == ["L0_s5"]


def test_officer_bp_option_forces_the_blueprint_and_keeps_the_scene(monkeypatch):
    fc.install(monkeypatch)
    b2.reset_options()
    ids = sorted(b.id for b in fc.make_ctx(3).bp_lib.filter("walker.pedestrian.*"))
    plain = b2.build(fc.make_ctx(3), 3, "stop")["params"]
    b2.teardown()
    ctx = fc.make_ctx(3)
    forced = next(i for i in ids if i != plain["officer_bp"])
    ctx.options = {"officer_bp": forced}
    got = b2.build(ctx, 3, "stop")["params"]
    b2.teardown()
    assert got["officer_bp"] == forced and got["stop_line_m"] == plain["stop_line_m"] and got["officer_lateral_m"] == plain["officer_lateral_m"]
