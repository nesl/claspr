from analysis import replay_eval as R
from tests.test_replay_eval import const, seq


def test_callable_delay_gets_message_time():
    s = seq([True] * 30, kind="A")
    seen = []

    def up(t):
        seen.append(t)
        return 0.5 if t > 0.15 else 0.0
    r = R.replay(s, up, const(0.05), const(0.0), trigger=("frames_3", 3, 0.5), send_lag_s=0.0)
    assert seen[0] == 0.0 and seen == sorted(seen)
    assert r["reply_rx_s"] > 0.5
