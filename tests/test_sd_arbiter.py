import csv
import os

import pytest
import yaml

from runners.sd.arbiter import Arbiter
from runners.sd.arbiter_log import ArbiterLogger, SWITCH_FIELDS, TICK_FIELDS
from runners.sd.backends import FakeBackend, TcpBackend
from runners.sd.deadline import DeadlineParams
from runners.sd.network import NetworkState
from runners.sd.phases import PhaseInputs, PhaseParams, RuleDetector
from runners.sd.switching import SwitchManager, SwitchPolicy
from runners.sd.table import DecisionTable
from runners.framing import pack, recv_msg, send_msg, unpack

CSV = """rung,total_p50_ms,total_p95_ms,gpu_mem_torch_peak_mb,det_rate_visible
fast,5,6,100,0.2
big,60,80,5000,0.8
"""
CFG = {"defaults": {"overhead_ms": 5.0, "acc_tie_eps": 0.0},
       "placements": {"dev": {"link": "local"}, "edge": {"link": "remote", "cost_factor": 1.5}}}


def make(tmp_path, k_warm=2, policy="continue_old"):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "profiling_rungs.csv").write_text(CSV)
    table = DecisionTable.from_yaml(CFG, str(tmp_path / "s"))
    mgr = SwitchManager(lambda k: FakeBackend(k, load_ms=300.0, base_ms=8.0),
                        SwitchPolicy(k_warm=k_warm, gap_policy=policy))
    det = RuleDetector(PhaseParams(min_dwell_s=0.5, enter_n=2))
    log = ArbiterLogger(str(tmp_path / "out"))
    arb = Arbiter(det, table, mgr, NetworkState("wifi", 20.0, 35.0),
                  {"*": DeadlineParams(alpha=0.5, d_min_ms=20, d_max_ms=1000)},
                  next_phase={"FOLLOW": "EMERGENCY"}, logger=log)
    return arb, log, tmp_path / "out"


def test_end_to_end_phase_switch_and_logs(tmp_path):
    arb, log, out = make(tmp_path)
    rows = []
    dt = 0.1
    for i in range(80):
        t = i * dt
        gap = 90.0 - 10.0 * t if t < 7.0 else 8.0
        v = 10.0 if t < 7.0 else 0.0
        rows.append(arb.step(PhaseInputs(t=t, ego_speed=v, gap_m=gap, target_speed=0.0), now=t, frame=b"x", frame_id=i))
    log.close()
    phases = [r["phase"] for r in rows]
    assert phases[0] == "FOLLOW" and "EMERGENCY" in phases
    # deadline shrinks as the gap closes
    assert rows[10]["deadline_ms"] > rows[65]["deadline_ms"]
    with open(out / "arbiter_ticks.csv") as fh:
        ticks = list(csv.DictReader(fh))
    assert list(ticks[0].keys()) == TICK_FIELDS and len(ticks) == 80
    with open(out / "arbiter_switches.csv") as fh:
        sw = list(csv.DictReader(fh))
    assert list(sw[0].keys()) == SWITCH_FIELDS
    assert len(sw) >= 1 and float(sw[0]["duration_ms"]) >= 300.0     # first activation is a cold load
    # frames held while the first model loads, none dropped afterwards under continue_old
    assert int(ticks[-1]["frames_held_cum"]) >= 3 and int(ticks[-1]["frames_dropped_cum"]) == 0
    served = [r for r in rows if r["action"] == "infer"]
    assert served and all(r["pred_p90_ms"] is not None and r["actual_ms"] is not None for r in served)


def test_sticky_choice_does_not_churn(tmp_path):
    arb, log, out = make(tmp_path)
    for i in range(50):
        arb.step(PhaseInputs(t=i * 0.1, ego_speed=5.0, gap_m=None), now=i * 0.1, frame=b"x", frame_id=i)
    log.close()
    assert len(arb.mgr.events) == 1


def test_tcp_backend_roundtrip_against_stub_server():
    import socket
    import threading
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]

    def serve():
        c, _ = srv.accept()
        while True:
            d = recv_msg(c)
            if d is None:
                break
            m = unpack(d)
            send_msg(c, pack({"ack": m["frame_id"], "server_processing_time": 0.001}))
        c.close()

    th = threading.Thread(target=serve, daemon=True); th.start()
    b = TcpBackend("stub", port=port, warmup_frames=[b"w", b"w"])
    b.begin_load(0.0)
    assert b.poll(0.0) and b.load_ms > 0 and b.cold_start_ms > 0
    r = b.infer(b"frame", 5, 0.0)
    assert r.ok and r.reply["ack"] == 5 and r.latency_ms > 0
    b.unload(); srv.close()
