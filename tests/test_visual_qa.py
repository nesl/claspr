import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import visual_qa as V


def test_signoff_writes_into_the_manifest_and_lists_the_sheets(tmp_path):
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps({"pilot": "b3", "frames": []}))
    (tmp_path / "contact_L0.jpg").write_bytes(b"x")
    assert V.main(["--manifest", str(m), "--status", "ok", "--notes", "fine", "--by", "me"]) == 0
    qa = json.load(open(m))["visual_qa"]
    assert qa["status"] == "ok" and qa["notes"] == "fine" and qa["by"] == "me" and qa["sheet"] == ["contact_L0.jpg"] and qa["time"]
    assert json.load(open(m))["pilot"] == "b3"


def test_a_signoff_before_the_manifest_goes_to_the_sidecar_and_merges_later(tmp_path):
    m = tmp_path / "not_yet" / "manifest.json"
    V.signoff(str(m), "notes", "n", "me", sheet=[])
    assert not m.exists() and (tmp_path / "not_yet" / "visual_qa.json").exists()
    assert V.merge_sidecar(str(m)) is False
    m.write_text(json.dumps({"frames": []}))
    assert V.merge_sidecar(str(m)) is True
    assert json.load(open(m))["visual_qa"]["status"] == "notes"
    V.signoff(str(m), "fail", "later", "you", sheet=[])
    assert V.merge_sidecar(str(m)) is False and json.load(open(m))["visual_qa"]["status"] == "fail"


def test_a_bad_status_is_refused(tmp_path):
    try:
        V.signoff(str(tmp_path / "m.json"), "maybe", "", "me")
    except ValueError:
        return
    raise AssertionError("no error")
