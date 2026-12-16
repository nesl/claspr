# Shared settings for deploy/thor scripts (source, do not execute).
# shellcheck shell=bash
THOR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLASPR_ROOT="${CLASPR_ROOT:-$(cd "$THOR_DIR/../.." && pwd)}"
# Everything big lives under THOR_HOME: must be a PERSISTENT disk (never tmpfs / /dev/shm / /run/user).
THOR_HOME="${THOR_HOME:-$HOME/claspr_thor}"
THOR_MODELS="${THOR_MODELS:-$THOR_HOME/models}"          # .pt weights and TensorRT engines (built here)
THOR_STATE="${THOR_STATE:-$THOR_HOME/state}"             # per-service dirs: current_run, ready, run_NNNN/, svc.log
THOR_FRAMES="${THOR_FRAMES:-$THOR_HOME/frames}"          # cloud/ device/ (the 248-frame protocol)
THOR_RESULTS="${THOR_RESULTS:-$THOR_HOME/results}"
THOR_VENV="${THOR_VENV:-$THOR_HOME/venv}"
THOR_LOGDIR="${THOR_LOGDIR:-$THOR_HOME/logs}"
THOR_MIN_FREE_GB="${THOR_MIN_FREE_GB:-80}"
THOR_LOCK="${THOR_LOCK:-/tmp/claspr_thor.lock}"
export HF_HOME="${HF_HOME:-$THOR_HOME/hf}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$THOR_HOME/ultra_cfg}"
export YOLO_AUTOINSTALL=False
export PYTHONNOUSERSITE=1
export CLASPR_MODELS="$THOR_MODELS"
THOR_PY="${THOR_PY:-$THOR_VENV/bin/python}"
THOR_PYPATH="$CLASPR_ROOT${THOR_EXTRA_PYTHONPATH:+:$THOR_EXTRA_PYTHONPATH}"

say()  { printf '%s  %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '%s  WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '%s  ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }
