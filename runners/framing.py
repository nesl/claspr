"""Length-prefixed zlib(pickle) messages, same wire format as the Ch3 utils/service.py."""
import pickle
import struct
import zlib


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


def pack(obj) -> bytes:
    return zlib.compress(pickle.dumps(obj))


def unpack(data: bytes):
    return pickle.loads(zlib.decompress(data))
