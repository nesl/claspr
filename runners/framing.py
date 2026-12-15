"""Length-prefixed zlib(pickle) messages, same wire format as the Ch3 utils/service.py."""
import os
import pickle
import struct
import zlib

import numpy as np

JPEG_QUALITY = 90
# Wire framing of camera frames. "pickle": the raw RGB array inside zlib(pickle) (Ch3). "jpeg": the frame is sent as a JPEG
# (quality 90) in the same zlib(pickle) envelope under the key "jpeg" and decoded by unpack() back to msg["rgb_frame"], so
# servers need no change. The module default stays "pickle" for processes that do not choose (a server started before this
# change cannot decode JPEG); set CLASPR_FRAMING=jpeg or pass framing="jpeg" to pack() to use JPEG.
DEFAULT_FRAMING = os.environ.get("CLASPR_FRAMING", "pickle")
FRAMINGS = ("pickle", "jpeg")


def jpeg_encode(rgb, quality=JPEG_QUALITY):
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encode failed")
    return buf.tobytes()


def jpeg_decode(data):
    import cv2
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(bgr[:, :, ::-1])


def send_msg(sock, payload: bytes):
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _recvall(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock):
    hdr = _recvall(sock, 4)
    if hdr is None:
        return None
    (n,) = struct.unpack(">I", hdr)
    return _recvall(sock, n)


def pack(obj, framing=None) -> bytes:
    framing = framing or DEFAULT_FRAMING
    if framing not in FRAMINGS:
        raise ValueError("framing %r not in %s" % (framing, FRAMINGS))
    if framing == "jpeg" and "rgb_frame" in obj:
        obj = dict(obj)
        obj["jpeg"] = jpeg_encode(obj.pop("rgb_frame"))
        obj["framing"] = "jpeg"
    return zlib.compress(pickle.dumps(obj))


def unpack(data: bytes):
    obj = pickle.loads(zlib.decompress(data))
    if isinstance(obj, dict) and "jpeg" in obj and "rgb_frame" not in obj:
        obj["jpeg_bytes"] = len(obj["jpeg"])
        obj["rgb_frame"] = jpeg_decode(obj.pop("jpeg"))
    return obj
