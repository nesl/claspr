import importlib.util
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image

spec = importlib.util.spec_from_file_location("bank_merge_history", Path(__file__).resolve().parents[1] / "tools" / "bank_merge_history.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

RUN = {"level": "L1", "variant": "taper", "seed": 1, "onset_t_rel": 5.0, "status": "ok", "params": {}}


def frame(k, j=0, **extra):
    f = {"file": "L1_taper_s1_%+03d%s.png" % (k, "_h%d" % j if j else ""), "level": "L1", "variant": "taper", "seed": 1, "k": k, "t_from_onset_s": k * 0.25 - j * 0.25,
         "label": "KEEP_LANE|HOLD", "keys": {"van": {"box": [1, 2, 30, 40], "distance_m": 20.0}}, "det": None, "ego_speed": 5.0, "lanes_px": {"lane": [[0, 0]]}}
    if j:
        f.update(history_only=1, history_j=j)
    return dict(f, **extra)


def bank(root, frames, byte=0):
    pdir = root / "c2"
    pdir.mkdir(parents=True)
    for f in frames:
        Image.new("RGB", (8, 6), (byte, f["k"] % 255, 0)).save(str(pdir / f["file"]))
    (pdir / "manifest.json").write_text(json.dumps({"pilot": "c2", "runs": [RUN], "frames": frames}))
    return root


def test_merge_copies_v1_untouched_appends_history_and_writes_sums(tmp_path):
    from pilots import bank_rows as BR
    v1 = bank(tmp_path / "v1", [frame(-1), frame(0), frame(1)])
    rows = BR.bank_rows(str(v1 / "c2" / "manifest.json"), "c2", ("taper",), by_time=True)
    (v1 / "bank.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (v1 / "c2" / "lanes_px.json").write_text(json.dumps({"c2_L1_taper_s1_+0": {"lane": 1}}))
    hist = bank(tmp_path / "hist", [frame(0, 1, ), frame(0, 2), frame(1, 1)], byte=9)
    out = tmp_path / "merged"
    assert M.main(["--v1", str(v1), "--history", str(hist), "--out", str(out)]) == 0
    for p in ("c2/L1_taper_s1_-01.png", "c2/L1_taper_s1_+00.png", "c2/L1_taper_s1_+01.png"):
        assert (out / p).read_bytes() == (v1 / p).read_bytes()                      # the scored frames are the v1 files, byte for byte
    sums = json.load(open(out / "SHA256SUMS.json"))
    assert sorted(sums["history_files"]) == ["c2/L1_taper_s1_+00_h1.png", "c2/L1_taper_s1_+00_h2.png", "c2/L1_taper_s1_+01_h1.png"]
    assert sums["files"]["c2/L1_taper_s1_+00_h1.png"] == M.sha256(str(out / "c2" / "L1_taper_s1_+00_h1.png"))
    assert sorted(os.path.basename(p) for p in sums["v1_files_changed_by_append"]) == ["bank.jsonl", "lanes_px.json", "manifest.json"]
    lines = (out / "bank.jsonl").read_text().splitlines()
    assert lines[:3] == (v1 / "bank.jsonl").read_text().splitlines() and len(lines) == 6
    assert [json.loads(l)["history_only"] for l in lines[3:]] == [1, 1, 1] and json.loads(lines[3])["id"].endswith("_h1")
    assert len([f for f in json.load(open(out / "c2" / "manifest.json"))["frames"] if f.get("history_only")]) == 3
    assert "c2_L1_taper_s1_+0_h1" in json.load(open(out / "c2" / "lanes_px.json"))


def test_merge_refuses_a_scored_frame_in_the_history_dump_and_an_existing_out(tmp_path):
    v1 = bank(tmp_path / "v1", [frame(0)])
    (v1 / "bank.jsonl").write_text("")
    with pytest.raises(SystemExit, match="not a --history-only"):
        M.merge(str(v1), str(bank(tmp_path / "h1", [frame(0)])), str(tmp_path / "o1"), hazard={"c2": ("taper",)}, by_time=lambda p: True)
    with pytest.raises(SystemExit, match="exists"):
        M.merge(str(v1), str(bank(tmp_path / "h2", [frame(0, 1)])), str(v1), hazard={"c2": ("taper",)}, by_time=lambda p: True)
