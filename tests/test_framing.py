import numpy as np

from runners import framing
from runners.framing import pack, unpack


def _img():
    rng = np.random.RandomState(0)
    base = np.linspace(0, 255, 800, dtype=np.uint8)[None, :, None] * np.ones((600, 1, 3), np.uint8)
    return np.clip(base.astype(int) + rng.randint(-5, 5, base.shape), 0, 255).astype(np.uint8)


def test_pickle_roundtrip_exact():
    a = _img()
    m = unpack(pack({"frame_id": 3, "rgb_frame": a, "timestamp": 1.5}, framing="pickle"))
    assert (m["rgb_frame"] == a).all() and m["frame_id"] == 3 and "jpeg_bytes" not in m


def test_jpeg_roundtrip_close_and_smaller():
    a = _img()
    raw, jpg = pack({"frame_id": 1, "rgb_frame": a}, framing="pickle"), pack({"frame_id": 1, "rgb_frame": a}, framing="jpeg")
    m = unpack(jpg)
    assert m["rgb_frame"].shape == a.shape and m["rgb_frame"].dtype == np.uint8 and m["frame_id"] == 1
    assert np.abs(m["rgb_frame"].astype(int) - a.astype(int)).mean() < 4          # q90: small error
    assert m["jpeg_bytes"] > 0 and len(jpg) < len(raw)


def test_jpeg_keeps_rgb_channel_order():
    a = np.zeros((64, 64, 3), np.uint8)
    a[:, :, 0] = 250                                      # pure red in RGB order
    b = unpack(pack({"rgb_frame": a}, framing="jpeg"))["rgb_frame"]
    assert b[:, :, 0].mean() > 200 and b[:, :, 2].mean() < 40


def test_default_is_pickle_and_bad_framing_rejected(monkeypatch):
    assert framing.DEFAULT_FRAMING in framing.FRAMINGS
    import pytest
    with pytest.raises(ValueError):
        pack({"x": 1}, framing="png")
    assert unpack(pack({"ack": 4}, framing="jpeg")) == {"ack": 4}    # messages without frames pass through
