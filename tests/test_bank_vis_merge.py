from tools import bank_vis_merge as M


def frame(label, visible, frac, k=0):
    return {"level": "L1", "variant": "v", "seed": 1, "k": k, "label": label, "keys": {"child": {"px_h": 50, "visible_px": 10, "visible_frac": frac, "occl_frac": 1 - frac, "visible": visible}}}


def test_merge_takes_the_new_visibility_and_marks_render_mismatches():
    old = [frame("GO", False, 0.1, 0), frame("GO", False, 0.1, 1), frame("GO", False, 0.1, 2)]
    new = [frame("GO", True, 0.9, 0), frame("BRAKE", True, 0.9, 1)]
    stats = M.merge(old, new)
    assert stats == {"matched": 2, "unmatched": 1, "render_mismatch": 1, "visible_changed": 2}
    assert old[0]["keys"]["child"]["visible_frac"] == 0.9 and old[0]["visibility_source"] == "new" and "render_mismatch" not in old[0]
    assert old[1]["render_mismatch"] == 1 and old[1]["label"] == "GO"
    assert old[2]["visibility_source"] == "old" and old[2]["keys"]["child"]["visible_frac"] == 0.1
