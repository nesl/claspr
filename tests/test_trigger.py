from runners.trigger import Trigger


def feed(tr, seq):
    out = []
    for i, (t, h) in enumerate(seq):
        out.append(tr.update(t, h, i))
    return out


def test_frames_3_consecutive():
    tr = Trigger("frames_3", k=3)
    assert feed(tr, [(0, 1), (1, 1), (2, 0), (3, 1), (4, 1), (5, 1)]) == [False, False, False, False, False, True]
    assert tr.hit_ids() == [3, 4, 5]


def test_time_window_dense_fires_on_third():
    tr = Trigger("time_window", 3, 0.3)
    assert feed(tr, [(0.0, 1), (0.1, 1), (0.2, 1)]) == [False, False, True]
    assert tr.hit_ids() == [0, 1, 2]


def test_time_window_sparse_never_fires_and_gaps_allowed():
    tr = Trigger("time_window", 3, 0.3)
    assert not any(feed(tr, [(0.0, 1), (0.167, 1), (0.334, 1), (0.501, 1)]))
    tr = Trigger("time_window", 3, 0.3)
    # a miss in between does not reset a time window
    assert feed(tr, [(0.0, 1), (0.1, 0), (0.15, 1), (0.25, 1)]) == [False, False, False, True]
    assert tr.hit_ids() == [0, 2, 3]


def test_time_window_expiry_and_configurable():
    tr = Trigger("time_window", 2, 0.5)
    assert feed(tr, [(0.0, 1), (0.6, 1), (1.0, 1)]) == [False, False, True]
    assert Trigger("time_window", 2, 0.5).describe()["window_s"] == 0.5
    import pytest
    with pytest.raises(ValueError):
        Trigger("nope")


def test_defaults_k2_w05():
    tr = Trigger()
    assert (tr.kind, tr.k, tr.window_s) == ("time_window", 2, 0.5)
    assert feed(tr, [(0.0, 1), (0.45, 1)]) == [False, True]       # two hits 0.45 s apart fit in 0.5 s
