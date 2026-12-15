#!/usr/bin/env bash
# Smoke test: start a YOLO11m server, send 20 synthetic frames, print latency. Exit non-zero on any failure.
#   bash deploy/h100/verify.sh [--gpu N] [--cpu] [--port 12100] [--n 20]
# --cpu hides the GPUs (CUDA_VISIBLE_DEVICES=-1): protocol/test of the scripts only, latencies are not meaningful.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
GPU=0; PORT=12100; N=20; CPU=0
while [ $# -gt 0 ]; do case "$1" in
  --gpu) GPU="$2"; shift;; --port) PORT="$2"; shift;; --n) N="$2"; shift;; --cpu) CPU=1;;
  *) die "unknown $1";; esac; shift; done
[ "$CPU" = 1 ] && GPU=-1
PY="$(envpy claspr-core)"
[ -x "$PY" ] || die "claspr-core env missing (run setup.sh)"
[ -f "$CLASPR_MODELS/yolo11m.pt" ] || die "$CLASPR_MODELS/yolo11m.pt missing (run setup.sh --only models)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/claspr_verify.XXXXXX")"
SRV_PID=""
cleanup() { [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT
say "starting yolo11m server on port $PORT, CUDA_VISIBLE_DEVICES=$GPU, out $OUT"
( cd "$CLASPR_ROOT" && CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$CLASPR_ROOT" PYTHONNOUSERSITE=1 \
  exec "$PY" -m runners.model_server --model yolo11m --weights-dir "$CLASPR_MODELS" --host 127.0.0.1 --port "$PORT" \
  --out-dir "$OUT" --ready-file "$OUT/ready" --warmup 5 --annotate 0 > "$OUT/server.log" 2>&1 ) &
SRV_PID=$!
for _ in $(seq 1 240); do
  [ -e "$OUT/ready" ] && break
  kill -0 "$SRV_PID" 2>/dev/null || { tail -20 "$OUT/server.log"; die "server exited during startup"; }
  sleep 1
done
[ -e "$OUT/ready" ] || { tail -20 "$OUT/server.log"; die "server not ready in 240 s"; }
say "server ready; sending $N synthetic frames"
rc=0
PYTHONNOUSERSITE=1 "$PY" "$H100_DIR/h100_client.py" bench --host 127.0.0.1 --port "$PORT" --n "$N" || rc=$?
[ "$rc" = 0 ] || { tail -20 "$OUT/server.log"; die "client failed (rc=$rc)"; }
rows=$(( $(wc -l < "$OUT/server_frames.csv") - 1 ))
[ "$rows" -ge "$N" ] || die "server logged only $rows frames (expected $N)"
say "VERIFY OK ($rows frames logged by the server; $OUT)"
