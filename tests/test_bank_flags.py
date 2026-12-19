import json

from tools import bank_flags as B


def test_row_key_parses_ids():
    assert B.row_key({"id": "a2_L0_step_out_s2_-2"}) == ("a2", "L0", "step_out", 2, -2)


def test_exclude_marks_both_variants(tmp_path):
    rows = [{"id": "a2_L0_step_out_s2_-2"}, {"id": "a2_L0_wait_s2_-2"}, {"id": "a2_L0_wait_s2_-1"}, {"id": "a2_L1_wait_s2_-2"}]
    assert B.flag(rows, str(tmp_path), False, ["L0:2:-2"]) == (0, 2)
    assert [bool(r.get("excluded_confound")) for r in rows] == [True, True, False, False]
