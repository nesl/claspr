import csv
import os
import socket
import threading

import pytest

from runners.framing import pack, recv_msg, send_msg, unpack
from runners.sd.backends import TcpBackend
from runners.sd.policies import FixedPolicy, StaticPhasePolicy
from runners.sd.run_batch import episode_order, main as batch_main

RES = os.environ.get("CLASPR_RESULTS", "/home/pragya/claspr/results") + "/summaries"


def test_episode_order_rotates_and_counts():
    o = episode_order(["a", "b", "c", "d"], 3)
    assert len(o) == 12 and o[0] == ("a", 1) and o[4] == ("b", 2) and o[8] == ("c", 3)
    assert sorted(set(p for p, _ in o)) == ["a", "b", "c", "d"]


@pytest.mark.skipif(not os.path.exists(RES + "/profiling_rungs.csv"), reason="no profiling csv")
def test_fake_batch_runs_all_policies(tmp_path):
    out = batch_main(["--fake", "--reps", "1", "--out-root", str(tmp_path)])
    rows = list(csv.DictReader(open(os.path.join(out, "summary.csv"))))
    assert [r["policy"] for r in rows] == ["arbiter", "always_edge", "always_device", "static_phase"]
    by = {r["policy"]: r for r in rows}
    assert by["always_edge"]["n_switches"] == "0" and by["always_device"]["n_switches"] == "0"
    assert int(by["static_phase"]["n_switches"]) >= 1          # changes model at phase boundaries
    assert "yolo11m@device_orin" in by["always_device"]["rungs_FOLLOW"]
    assert all(r["collided"] == "0" for r in rows)
    assert all(float(r["trigger_gap_m"]) < 100 for r in rows)      # brake trigger came from the obstacle, not the leader
    meta = open(os.path.join(out, "SD_arbiter_wifi_rep1", "arbiter_meta.json")).read()
    assert '"timed": false' in meta and '"policy": "arbiter"' in meta


def test_tcp_backend_reconnects_after_brake_reply():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(2)
    port = srv.getsockname()[1]

    def serve():
        for k in range(2):
            c, _ = srv.accept()
            m = unpack(recv_msg(c))
            send_msg(c, pack({"ack": m["frame_id"], "brake": k == 0, "detections": []}))
            if k == 0:
                c.close()
            else:
                recv_msg(c); c.close()

    threading.Thread(target=serve, daemon=True).start()
    b = TcpBackend("x", port=port)
    b.begin_load(0.0)
    r1 = b.infer(b"f", 1, 0.0)
    assert r1.ok and r1.reply["brake"]
    r2 = b.infer(b"f", 2, 0.1)
    assert r2.ok and b.reconnects == 1
    b.unload(); srv.close()


def test_min_load_ms_delays_poll():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    b = TcpBackend("x", port=srv.getsockname()[1], min_load_ms=500.0)
    b.begin_load(10.0)
    assert not b.poll(10.2) and b.poll(10.6)
    b.unload(); srv.close()
