import pytest

from runners.sd.backends import FakeBackend
from runners.sd.switching import State, SwitchManager, SwitchPolicy


def mk(policy=None, load_ms=None, lat=10.0):
    load_ms = load_ms or {}
    mgr = SwitchManager(lambda k: FakeBackend(k, load_ms=load_ms.get(k, 1000.0), cold_ms=50.0, base_ms=lat),
                        policy or SwitchPolicy(k_warm=2, handoff_ms=2.0))
    return mgr


def run_frames(mgr, t0, t1, dt=0.1, start=0):
    out = []
    t, i = t0, start
    while t <= t1 + 1e-9:
        out.append(mgr.infer(None, i, t))
        t += dt
        i += 1
    return out


def test_first_activation_and_cold_start_cost():
    m = mk()
    m.request("a", 0.0)
    r = run_frames(m, 0.0, 0.9)
    assert all(x.action == "hold" for x in r)             # nothing serving while loading
    r = m.infer(None, 99, 1.05)
    assert r.action == "infer" and r.latency_ms == pytest.approx(60.0)   # 10 + 50 cold
    ev = m.events[0]
    assert ev.load_ms == pytest.approx(1000.0, abs=1.0) or ev.load_ms >= 1000.0
    assert ev.duration_ms >= 1000.0 and ev.frames_held == 10 and not ev.was_warm
    assert m.state_of("a") == State.ACTIVE


def test_cold_switch_continue_old_has_no_gap():
    m = mk(load_ms={"b": 2000.0})
    m.request("a", 0.0)
    m.tick(1.1)
    assert m.active == "a"
    m.request("b", 2.0)
    res = run_frames(m, 2.0, 3.9, start=100)
    assert all(r.action == "infer" and r.key == "a" for r in res)
    res = run_frames(m, 4.0, 4.3, start=200)
    assert all(r.key == "b" for r in res[1:])
    ev = m.events[-1]
    assert ev.service_gap_ms == 0.0 and ev.frames_dropped == 0 and ev.frames_held == 0
    assert ev.duration_ms == pytest.approx(2002.0, abs=1.0)
    assert m.state_of("a") == State.WARM


def test_warm_switch_is_handoff_only():
    m = mk()
    m.request("a", 0.0); m.tick(1.1)
    m.prewarm("b", 1.0); m.tick(2.5)
    assert m.state_of("b") == State.WARM
    ev = m.request("b", 3.0)
    assert ev.was_warm
    m.tick(3.0)
    assert m.active == "a"
    m.tick(3.003)
    assert m.active == "b"
    assert m.events[-1].duration_ms == pytest.approx(2.0)


@pytest.mark.parametrize("pol,field", [("drop", "frames_dropped"), ("hold", "frames_held")])
def test_hold_and_drop_policies_count_frames(pol, field):
    m = mk(SwitchPolicy(k_warm=1, gap_policy=pol, free_old_on_load=True), load_ms={"b": 500.0})
    m.request("a", 0.0); m.tick(1.1)
    m.request("b", 2.0)
    res = run_frames(m, 2.0, 2.7, start=10)         # load takes 0.5 s -> 5-6 frames lost
    lost = [r for r in res if r.action == pol]
    assert 5 <= len(lost) <= 6
    ev = m.events[-1]
    assert getattr(ev, field) == len(lost)
    assert ev.service_gap_ms >= 500.0
    assert m.state_of("a") == State.COLD                # memory bound: old was unloaded


def test_k_warm_eviction_lru():
    m = mk(SwitchPolicy(k_warm=2))
    m.request("a", 0.0); m.tick(1.1)
    m.prewarm("b", 1.0); m.tick(2.5)
    m.infer(None, 1, 2.6)          # use a -> b is LRU
    assert m.prewarm("c", 3.0)     # evicts b (a is active)
    assert m.state_of("b") == State.COLD and m.state_of("c") == State.LOADING
    assert len(m.resident()) == 2


def test_inflight_drain_vs_drop():
    for pol in ("drain", "drop"):
        m = mk(SwitchPolicy(k_warm=2, inflight_policy=pol))
        m.request("a", 0.0); m.tick(1.1)
        m.prewarm("b", 1.0); m.tick(2.5)
        r = m.begin_frame(7, 3.0)                  # in flight on a
        assert r.key == "a"
        m.request("b", 3.0); m.tick(3.01)
        assert m.active == "b"
        if pol == "drain":
            assert m.state_of("a") == State.DRAINING
            fr = m.end_frame(7, "a", 3.05, 40.0)
            assert fr.ok and m.state_of("a") == State.WARM
        else:
            assert m.events[-1].inflight_dropped == 1
            fr = m.end_frame(7, "a", 3.05, 40.0)
            assert fr.stale and not fr.ok


def test_retarget_during_load_supersedes():
    m = mk(load_ms={"b": 3000.0, "c": 500.0})
    m.request("a", 0.0); m.tick(1.1)
    m.request("b", 2.0)
    m.request("c", 2.5)
    m.tick(3.1)
    assert m.active == "c"
    assert "superseded" in m.events[-2].reason
