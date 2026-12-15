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


def test_rate_aware_window_grows_with_slow_results():
    tr = Trigger("time_window_rate", 2, 0.5)
    now = 100.0
    for i in range(6):                       # slow rung: a result every 3 s
        assert not tr.update(i * 3.0, False, i, now=now + i * 3.0)
        assert abs(tr.last_window - (0.5 if i < 5 else 3.6)) < 1e-9     # floor until 5 results exist, then 1.2 * 3 s
    assert abs(tr.window() - 3.6) < 1e-9
    assert not tr.update(18.0, True, 6, now=118.0)
    assert tr.update(21.0, True, 7, now=121.0)         # 3 s apart fits in W=3.6 s
    assert tr.hit_ids() == [6, 7]
    fixed = Trigger("time_window", 2, 0.5)
    fixed.update(18.0, True, 6)
    assert not fixed.update(21.0, True, 7)             # the fixed window does not


def test_rate_window_floor_and_fast_rung():
    tr = Trigger("time_window_rate", 2, 0.5)
    for i in range(30):
        tr.update(i * 0.1, False, i, now=50.0 + i * 0.03)   # fast rung, 30 ms results
    assert tr.window() == 0.5                                  # floor dominates
    assert tr.describe()["trigger"] == "time_window_rate" and "window_rule" in tr.describe()


def test_dnn_era_alias_is_fixed_window():
    t = Trigger("dnn_era", 2, 0.5)
    assert t.kind == "time_window" and t.name == "dnn_era" and t.describe()["trigger_name"] == "dnn_era"
    assert not t.update(0.0, True, 0) and not t.update(0.7, True, 1) and t.update(1.0, True, 2)


def test_scenario_default_trigger_is_rate_aware():
    import yaml
    for n in ("SB", "SB_long"):
        assert yaml.safe_load(open("configs/scenarios/%s.yaml" % n))["detector"]["trigger"] == "time_window_rate"
