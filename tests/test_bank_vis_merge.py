from tools import bank_vis_merge as M


def frame(label, visible, frac, k=0):
    return {"level": "L1", "variant": "v", "seed": 1, "k": k, "label": label, "keys": {"child": {"px_h": 50, "visible_px": 10, "visible_frac": frac, "occl_frac": 1 - frac, "visible": visible}}}


def test_merge_takes_the_new_visibility_and_excludes_render_mismatches_with_their_partners():
    old = [frame("GO", False, 0.1, 0), frame("GO", False, 0.1, 1), frame("GO", False, 0.1, 2)]
    partner = dict(frame("GO", False, 0.1, 1), variant="w")
    old.append(partner)
    new = [frame("GO", True, 0.9, 0), frame("BRAKE", True, 0.9, 1)]
    stats = M.merge(old, new)
    assert stats == {"matched": 2, "unmatched": 2, "excluded_render": 2, "visible_changed": 2}
    assert partner["excluded_render"] == 1
    assert old[0]["keys"]["child"]["visible_frac"] == 0.9 and old[0]["visibility_source"] == "new" and "excluded_render" not in old[0]
    assert old[1]["excluded_render"] == 1 and old[1]["label"] == "GO"
    assert old[2]["visibility_source"] == "old" and old[2]["keys"]["child"]["visible_frac"] == 0.1


def test_an_unknown_new_visibility_leaves_the_old_values():
    old = [frame("GO", True, 0.8, 0)]
    unknown = frame("GO", None, 0.0, 0)
    unknown["keys"]["child"]["visible"] = None
    M.merge(old, [unknown])
    assert old[0]["keys"]["child"]["visible"] is True and old[0]["visibility_source"] == "old"
