#!/usr/bin/env bash
# Run the variant matrix on one route, one flock per run. Usage: run_matrix.sh <out_root> <rep> <variant...>
# Variants: sync_v1 sync_v2 sync_v1kv async_v1 async_v2 async_v1kv  (v1 text on, v2 action-only, kv cached decode)
D="$(cd "$(dirname "$0")" && pwd)"; OUT="$1"; REP="$2"; shift 2
ROUTE=${SIMLINGO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)/third_party/simlingo}/leaderboard/data/bench2drive_split/bench2drive_146.xml
for v in "$@"; do
  unset SL_LANG SL_COT SL_KV SL_ASYNC
  case $v in sync_*) ;; async_*) export SL_ASYNC=1;; esac
  case $v in *_v2*) export SL_LANG=0 SL_COT=0;; esac
  case $v in *kv) export SL_KV=1;; esac
  mkdir -p "$OUT/${v}_r$REP"
  flock -x /tmp/claspr_a6000.lock timeout 1500 "$D/run_route.sh" "$ROUTE" "$OUT/${v}_r$REP" > "$OUT/${v}_r$REP/log.txt" 2>&1
done
