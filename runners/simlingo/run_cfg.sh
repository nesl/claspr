#!/usr/bin/env bash
# One run on route 146 under the GPU lock with explicit variant env. Usage: run_cfg.sh <out_dir> [VAR=val ...]
# Default build: action-only, merged LoRA, sdpa attention, layer-wise torch.compile, persistent worker (async), warm-up 8.
# Override by passing VAR=val (e.g. SL_MERGE=0 SL_SDPA=0 SL_COMPILE= for the eager baseline, SL_LANG=1 SL_COT=1 for the text variant,
# SL_KV=1 for cached decode, SL_ASYNC=1 for the paced asynchronous world).
D="$(cd "$(dirname "$0")" && pwd)"; OUT="$1"; shift
ROUTE="${SIMLINGO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)/third_party/simlingo}/leaderboard/data/bench2drive_split/bench2drive_146.xml"
mkdir -p "$OUT"
env SL_LANG=0 SL_COT=0 SL_SDPA=1 SL_MERGE=1 SL_COMPILE=vit+layers SL_WARMUP=8 SL_WORKER=persistent "$@" flock -x /tmp/claspr_a6000.lock timeout 1500 "$D/run_route.sh" "$ROUTE" "$OUT" > "$OUT/log.txt" 2>&1
