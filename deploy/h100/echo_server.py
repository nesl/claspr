"""Protocol-compatible stand-in for runners/model_server.py that does no inference: acks every frame.
Used by netprobe.sh to measure the network + framing cost without GPU/model time. Serves connections in a
loop (does not exit after a connection). Accepts and ignores the model-server flags so servers.sh can launch it.

  python -m deploy.h100.echo_server --host 0.0.0.0 --port 12090
"""
import argparse
import os
import socket
import time

from runners.framing import pack, recv_msg, send_msg, unpack


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=12090)
    ap.add_argument("--ready-file", default=None)
    a, _ = ap.parse_known_args(argv)
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((a.host, a.port))
    s.listen(4)
    if a.ready_file:
        open(a.ready_file, "w").write("ready\n")
    while True:
        conn, _ = s.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                data = recv_msg(conn)
                if data is None:
                    break
                t0 = time.time()
                msg = unpack(data)
                send_msg(conn, pack({"ack": msg.get("frame_id", -1), "server_processing_time": time.time() - t0}))
        except (ConnectionError, OSError):
            pass
        finally:
            conn.close()


if __name__ == "__main__":
    main()
