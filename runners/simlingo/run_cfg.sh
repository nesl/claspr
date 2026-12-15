#!/usr/bin/env bash
# One run on route 146 under the GPU lock with explicit variant env. Usage: run_cfg.sh <out_dir> [VAR=val ...]
# Default is the action-only variant (SL_LANG=0 SL_COT=0); override or add SL_* variables as arguments.
D="$(cd "$(dirname "$0")" && pwd)"; OUT="$1"; shift
ROUTE="${SIMLINGO_DIR:-/home/pragya/claspr/third_party/simlingo}/leaderboard/data/bench2drive_split/bench2drive_146.xml"
mkdir -p "$OUT"
env SL_LANG=0 SL_COT=0 "$@" flock -x /tmp/claspr_a6000.lock timeout 1500 "$D/run_route.sh" "$ROUTE" "$OUT" > "$OUT/log.txt" 2>&1
