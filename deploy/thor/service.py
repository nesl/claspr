"""Persistent Thor service = runners/orin/service.py with the Thor backends (same JPEG-capable wire protocol, one connection at a
time, model stays loaded, per-connection run_NNNN dirs with server_frames.csv + tegrastats).
  python -m deploy.thor.service --model yolo11m_trt960 --port 10601 --state $THOR_HOME/state/yolo11m_trt960
Framing: clients choose it (runners.framing pack(..., framing='jpeg')); unpack() on the server decodes either, so no server flag."""
import deploy.thor.backends  # noqa: F401  (patches make_backend; must come after runners.orin.service imported profile_orin)
from runners.orin.service import main

if __name__ == "__main__":
    main()
