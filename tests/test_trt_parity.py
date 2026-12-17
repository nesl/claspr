from runners.trt_parity import compare, match


def det(x, conf=0.9, cls="car"):
    return {"cls": cls, "conf": conf, "x1": x, "y1": 0, "x2": x + 10, "y2": 10}


def test_match_is_one_to_one_and_class_aware():
    ref = [det(0), det(100, cls="person")]
    new = [det(1), det(100, cls="car")]
    m = match(ref, new)
    assert len(m) == 1 and m[0][0]["x1"] == 0


def test_compare_pass_and_mismatch():
    ref = [[det(0, 0.9)], [det(50, 0.8)], [det(20, 0.6)]]
    assert compare(ref, [[det(0, 0.88)], [det(50, 0.79)], [det(20, 0.61)]])["verdict"] == "PASS"
    bad = compare(ref[:2], [[det(0, 0.5)], []])
    assert bad["verdict"] == "MISMATCH" and bad["count"] == 0.5
