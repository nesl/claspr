import numpy as np

from runners.depth_codec import FAR_M, MODES, decode, encode, roundtrip


def test_steps_and_far_plane():
    d = np.array([[5.0, 80.0, 149.0], [200.0, 999.9, 30.0]])
    for mode, step in (("16bit1000", 1000 / 65535), ("8bit150", 150 / 254)):
        r = roundtrip(d, mode)
        near = d < 150
        assert np.max(np.abs(r - d)[near]) <= step / 2 + 1e-4
    assert np.all(roundtrip(d, "8bit150")[d >= 150] == FAR_M)
    assert encode(d, "8bit150").dtype == np.uint8 and encode(d, "16bit150_half").dtype == np.uint16


def test_half_resolution_shape_and_values():
    d = np.arange(35, dtype=float).reshape(5, 7) + 10
    code = encode(d, "16bit150_half")
    assert code.shape == (3, 4)
    r = decode(code, "16bit150_half", d.shape)
    assert r.shape == d.shape and abs(r[0, 0] - d[0, 0]) < 0.01 and r[1, 1] == r[0, 0]
    assert set(MODES) == {"16bit1000", "8bit150", "16bit150_half"}
