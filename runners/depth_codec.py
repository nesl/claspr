"""Depth wire encodings for the pipelines. Depth is in metres; the encoded array is what a PNG carries.

16bit1000      16-bit over 1000 m (current Class C encoding, 15 mm step)
8bit150        8-bit over 150 m; farther pixels take the reserved top code and decode to the far plane
16bit150_half  16-bit over 150 m (same reserved code), every 2nd pixel in each direction, decoded by repetition
"""
import numpy as np

FAR_M = 1000.0
MODES = {"16bit1000": (16, 1000.0, 1), "8bit150": (8, 150.0, 1), "16bit150_half": (16, 150.0, 2)}


def encode(depth_m, mode):
    bits, far, sub = MODES[mode]
    top = 2 ** bits - 1
    d = np.asarray(depth_m, dtype=np.float64)[::sub, ::sub]
    if far == FAR_M:
        code = np.rint(np.clip(d, 0, far) / far * top)
    else:
        code = np.where(d >= far, top, np.rint(np.clip(d, 0, far) / far * (top - 1)))
    return code.astype(np.uint8 if bits == 8 else np.uint16)


def decode(code, mode, shape):
    bits, far, sub = MODES[mode]
    top = 2 ** bits - 1
    c = code.astype(np.float64)
    d = c / top * far if far == FAR_M else np.where(c >= top, FAR_M, c / (top - 1) * far)
    if sub > 1:
        d = np.repeat(np.repeat(d, sub, axis=0), sub, axis=1)[:shape[0], :shape[1]]
    return d.astype(np.float32)


def roundtrip(depth_m, mode):
    return decode(encode(depth_m, mode), mode, depth_m.shape)
