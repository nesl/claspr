import os, tempfile, time
from runners.netdelay import DelayTrace, DelayLog, DelayedPipe


def _trace(vals):
    f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    f.write("\n".join(str(v) for v in vals)); f.close()
    return f.name


def test_cycle_and_seeded_start():
    p = _trace([10, 20, 30, 40])
    a, b = DelayTrace(p, seed=3), DelayTrace(p, seed=3)
    assert a.start == b.start
    got = [a.next("up")[0] for _ in range(8)]
    assert got[:4] == got[4:]            # cycles
    assert set(got) == {5.0, 10.0, 15.0, 20.0}   # RTT/2


def test_none_profile_is_zero():
    assert DelayTrace(None).next("up") == (0.0, -1)


def test_pipe_delays_without_blocking_and_keeps_order():
    p = _trace([100, 100, 100])   # 50 ms one way
    out, log = [], DelayLog(tempfile.mktemp(suffix=".csv"))
    pipe = DelayedPipe(DelayTrace(p, random_start=False), "up", log, lambda x: out.append((x, time.time())))
    t0 = time.time()
    for i in range(3):
        pipe.put(i, msg_id=i)
    assert time.time() - t0 < 0.02       # put() does not block
    time.sleep(0.2)
    assert [x for x, _ in out] == [0, 1, 2]
    assert all(t - t0 >= 0.045 for _, t in out)
    pipe.close(); log.close()


def test_delay_profile_run_synthetic():
    """Synthetic profile: up and down delays are RTT/2 each, in order, and a failing deliver does not kill the worker."""
    p = _trace([60] * 5)
    tr = DelayTrace(p, seed=1)
    log = DelayLog(tempfile.mktemp(suffix=".csv"))
    got = []

    def deliver(x):
        if x == 0:
            raise BrokenPipeError()
        got.append((x, time.time()))
    up = DelayedPipe(tr, "up", log, deliver)
    t0 = time.time()
    for i in range(3):
        up.put(i, msg_id=i)
    time.sleep(0.15)
    assert [x for x, _ in got] == [1, 2]
    assert all(t - t0 >= 0.028 for _, t in got)      # 60 ms RTT -> 30 ms one way
    up.close(); log.close()
