import csv
import os

import pytest

from analysis import net_traces as N

HDR = "Timestamp,Longitude,Latitude,Speed,Operatorname,CellID,NetworkMode,RSRP,RSRQ,SNR,CQI,RSSI,DL_bitrate,UL_bitrate,State,PINGAVG,PINGMIN,PINGMAX,PINGSTDEV,PINGLOSS\n"


def test_ch3_small_message_is_half_rtt_and_large_adds_transfer():
    a, b = N.Ch3Link("wifi", 1), N.Ch3Link("wifi", 1)
    small = a.delay(0, 100, "up")
    big = b.delay(0, 20480 + 1_434_750, "up")          # 1,434,750 B at 11.478 Mbit/s = 1.0 s
    assert abs((big - small) - 1.0) < 1e-6
    assert small < 0.2


def _series(tmp_path, rows):
    p = tmp_path / "s.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "t", "uplink_mbps", "rtt_ms", "rtt_borrowed", "outage"])
        for i, (up, rtt, bor) in enumerate(rows):
            w.writerow(["a", i, up, rtt, bor, int(up == 0)])
    return str(p)


def test_fiveg_delay_outage_cap_and_borrow(tmp_path):
    p = _series(tmp_path, [(8.0, 40, 0), (0.0, 40, 0), (0.0, 40, 0), (16.0, 100, 1)] * 4)
    lk = N.FiveGLink(p, 0)
    lk.start = 0
    assert abs(lk.delay(0.0, 1_000_000, "up") - (0.020 + 1.0)) < 1e-9     # 1 MB at 8 Mbit/s
    assert abs(lk.delay(1.5, 100, "down") - (1.5 + 0.050)) < 1e-9          # outage at 1.5 s: wait to second 3
    assert lk.used_borrowed and lk.outage_s > 0
    capped = N.FiveGLink(p, 0, cap_mbps=4.0)
    capped.start = 0
    assert abs(capped.delay(0.0, 1_000_000, "up") - (0.020 + 2.0)) < 1e-9


@pytest.mark.skipif("COVEX_REPO" not in os.environ, reason="needs the COVEX checkout for its loader")
def test_build_scales_to_anchor_and_borrows(tmp_path):
    rows = ["2019.12.16_12.27.0%d,0,0,0,B,12,5G,-100,-11,5,12,-90,%d,8,D,%s,-,-,-,-\n"
            % (i, bw, ping) for i, (bw, ping) in enumerate([(10000, "50"), (20000, "-"), (30000, "60")])]
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.csv").write_text(HDR + "".join(rows))
    (tmp_path / "in" / "b.csv").write_text(HDR + "".join(r.replace(",50,", ",-,").replace(",60,", ",-,") for r in rows))
    out = tmp_path / "o.csv"
    scale = N.build(tmp_path / "in", out, anchor_mbps=13.6)
    assert abs(scale - 13.6 / 20.0) < 1e-9          # pooled median of 10, 20, 30 Mbit/s... of both files
    r = list(csv.DictReader(open(out)))
    assert {x["session"] for x in r if x["rtt_borrowed"] == "1"} == {"b"}
    assert all(float(x["rtt_ms"]) in (50.0, 60.0) for x in r if x["session"] == "b")
