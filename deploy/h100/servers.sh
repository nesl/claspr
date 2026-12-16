#!/usr/bin/env bash
# Start/stop/inspect CLASPR model servers on this (H100) host. No systemd: nohup + pid files + ready files.
#   bash servers.sh list
#   bash servers.sh start [RUNG ...] [--gpu N] [--bind 0.0.0.0] [--warmup 10] [--out-root DIR]
#   bash servers.sh stop  [RUNG ...]
#   bash servers.sh status
# RUNG: yolo11m yolo11x yoloworld gdino_tiny gdino_base detr qwen3b_grounding qwen3b_decision
#       qwen7b_grounding qwen7b_decision sd_yolo11m sd_yolo11x sd_yoloworld (persistent SD servers, ports 10711-10713) echo(no model: network probe stand-in, port 12090)   (default for start: yolo11m)
# The servers accept ONE client connection and exit after the brake decision (runners/model_server.py
# behaviour), so each rung is run under a small supervisor loop that relaunches it (fresh out dir
# run_NNNN, model re-loaded and warmed up) until `stop`. Per-run server logs: $STATE/<rung>/run_NNNN/.
# GPU assignment: CUDA_VISIBLE_DEVICES=<N> with CUDA_DEVICE_ORDER=PCI_BUS_ID (nvidia-smi numbering);
# per-rung override: export H100_GPU_yolo11m=1 etc. Ports: 12000 + index in the table below (sd_* rungs keep the SD.yaml ports 10711-10713).
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# rung  env  module  port
RUNGS="
yolo11m          claspr-core runners.model_server 12000
yolo11x          claspr-core runners.model_server 12001
yoloworld        claspr-det  runners.fm.server    12002
gdino_tiny       claspr-det  runners.fm.server    12003
gdino_base       claspr-det  runners.fm.server    12004
detr             claspr-det  runners.fm.server    12005
qwen3b_grounding claspr-vlm  runners.fm.server    12006
qwen3b_decision  claspr-vlm  runners.fm.server    12007
qwen7b_grounding claspr-vlm  runners.fm.server    12008
qwen7b_decision  claspr-vlm  runners.fm.server    12009
echo             claspr-core deploy.h100.echo_server 12090
sd_yolo11m       claspr-core runners.sd.server 10711 yolo11m
sd_yolo11x       claspr-core runners.sd.server 10712 yolo11x
sd_yoloworld     claspr-det  runners.sd.server 10713 yoloworld
"
GPU="${H100_GPU:-0}"; BIND=0.0.0.0; WARMUP=10; OUT_ROOT="$CLASPR_STATE/servers"; READY_TIMEOUT="${READY_TIMEOUT:-900}"

rung_field() { echo "$RUNGS" | awk -v r="$1" -v f="$2" '$1==r{print $f}'; }
# NEVER connect to probe a port: the servers take the first connection as the client and exit after it.
listening() { ss -ltn 2>/dev/null | awk -v p=":$1" '$4 ~ p"$" {f=1} END{exit !f}'; }

detector_args() { # print SB.yaml detector args for the servers
  "$(envpy claspr-core)" - "$CLASPR_ROOT/configs/scenarios/SB.yaml" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["detector"]
print("--extra-delay-ms %s --roi %s %s --conf %s --trigger %s --k %s --window-s %s" % (
    d["server_extra_delay_ms"], d["roi_center_x_px"][0], d["roi_center_x_px"][1], d["conf"],
    d.get("trigger", "time_window"), d.get("k", 2), d.get("window_s", 0.5)))
PY
}

# module-specific arguments (runners.sd.server writes <out-dir>/ready itself and takes no detector flags)
server_args() {
  case "$1" in
    runners.sd.server) ;;
    *) echo "--weights-dir $CLASPR_MODELS --ready-file $2/ready $(detector_args)";;
  esac
}

supervise() { # rung  (runs in background, never returns until stop file)
  local r=$1 env mod port dir n=0 model
  env=$(rung_field "$r" 2); mod=$(rung_field "$r" 3); port=$(rung_field "$r" 4)
  model=$(rung_field "$r" 5); [ -n "$model" ] || model=$r
  dir="$OUT_ROOT/$r"
  local gvar="H100_GPU_$r"; local gpu="${!gvar:-$GPU}"
  # shellcheck disable=SC2046
  while [ ! -e "$dir/stop" ]; do
    n=$((n+1)); local run; run=$(printf '%s/run_%04d' "$dir" "$n")
    mkdir -p "$run"; rm -f "$dir/ready"
    echo "$(date +%T) launch $r run_$n gpu=$gpu port=$port" >> "$dir/supervisor.log"
    # shellcheck disable=SC2086
    ( cd "$CLASPR_ROOT" && CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$CLASPR_ROOT" PYTHONNOUSERSITE=1 \
      HF_HOME="$HF_HOME" VLLM_ENABLE_V1_MULTIPROCESSING=0 TOKENIZERS_PARALLELISM=false \
      "$(envpy "$env")" -m "$mod" --model "$model" --host "$BIND" --port "$port" --out-dir "$run" --warmup "$WARMUP" \
      $(server_args "$mod" "$run") > "$run/server.log" 2>&1 ) &
    local spid=$!
    # publish the ready file at the stable path once the instance wrote its own
    while kill -0 "$spid" 2>/dev/null; do
      [ -e "$run/ready" ] && { cp "$run/ready" "$dir/ready"; echo "$run" > "$dir/current_run"; break; }
      sleep 0.5
    done
    wait "$spid" || true
    echo "$(date +%T) exit $r run_$n" >> "$dir/supervisor.log"
    rm -f "$dir/ready"
    sleep 1
  done
}

cmd_start() {
  local rungs=() a
  while [ $# -gt 0 ]; do case "$1" in
    --gpu) GPU="$2"; shift;; --bind) BIND="$2"; shift;; --warmup) WARMUP="$2"; shift;; --out-root) OUT_ROOT="$2"; shift;;
    -*) die "unknown option $1";; *) rungs+=("$1");; esac; shift; done
  [ ${#rungs[@]} -gt 0 ] || rungs=(yolo11m)
  for r in "${rungs[@]}"; do
    [ -n "$(rung_field "$r" 1)" ] || die "unknown rung $r (servers.sh list)"
    [ -x "$(envpy "$(rung_field "$r" 2)")" ] || die "env $(rung_field "$r" 2) missing: run setup.sh"
    local dir="$OUT_ROOT/$r" port; port=$(rung_field "$r" 4)
    if [ -f "$dir/pid" ] && kill -0 "$(cat "$dir/pid")" 2>/dev/null; then say "$r already running (pid $(cat "$dir/pid"))"; continue; fi
    listening "$port" && die "port $port already in use by something else"
    mkdir -p "$dir"; rm -f "$dir/stop" "$dir/ready"
    export -f supervise server_args rung_field detector_args listening envpy say
    export RUNGS GPU BIND WARMUP OUT_ROOT CLASPR_ROOT CLASPR_MODELS CONDA_ROOT HF_HOME
    setsid nohup bash -c "supervise $r" >> "$dir/supervisor.out" 2>&1 < /dev/null &
    echo $! > "$dir/pid"
    say "started $r (supervisor pid $!, port $port, gpu ${GPU}); logs $dir"
  done
  # wait for ready
  local t0; t0=$(date +%s)
  for r in "${rungs[@]}"; do
    local dir="$OUT_ROOT/$r" port; port=$(rung_field "$r" 4)
    while [ ! -e "$dir/ready" ]; do
      kill -0 "$(cat "$dir/pid")" 2>/dev/null || die "$r supervisor died; see $dir/supervisor.out"
      [ $(( $(date +%s) - t0 )) -lt "$READY_TIMEOUT" ] || die "$r not ready after ${READY_TIMEOUT}s; see $dir/*/server.log"
      sleep 1
    done
    say "$r READY on ${BIND}:${port} (load+warmup $(( $(date +%s) - t0 ))s)"
  done
  say "from flash: --server-host <H100 address> --server-port <port>, or ssh -N -L <port>:127.0.0.1:<port> user@h100"
}

cmd_stop() {
  local rungs=("$@")
  [ ${#rungs[@]} -gt 0 ] || mapfile -t rungs < <(echo "$RUNGS" | awk 'NF{print $1}')
  for r in "${rungs[@]}"; do
    local dir="$OUT_ROOT/$r"
    [ -f "$dir/pid" ] || continue
    touch "$dir/stop"
    local p; p=$(cat "$dir/pid")
    if kill -0 "$p" 2>/dev/null; then
      kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true   # setsid: pid == process group
      say "stopped $r (pid $p)"
    fi
    rm -f "$dir/pid" "$dir/ready"
  done
}

cmd_status() {
  printf '%-18s %-9s %-6s %-6s %s\n' RUNG SUPERV PORT READY GPU/RUN
  echo "$RUNGS" | awk 'NF{print $1, $4}' | while read -r r port; do
    local dir="$OUT_ROOT/$r" s="-" rd="-"
    if [ -f "$dir/pid" ]; then kill -0 "$(cat "$dir/pid")" 2>/dev/null && s=up || s=dead; else continue; fi
    [ -e "$dir/ready" ] && listening "$port" && rd=yes || rd=no
    printf '%-18s %-9s %-6s %-6s %s\n' "$r" "$s" "$port" "$rd" "$(cat "$dir/current_run" 2>/dev/null || true)"
  done
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/gpu /'
}

case "${1:-}" in
  list) echo "$RUNGS" | awk 'NF{printf "%-18s env=%-12s %s port %s\n",$1,$2,$3,$4}';;
  start) shift; cmd_start "$@";;
  stop) shift; cmd_stop "$@";;
  status) cmd_status;;
  *) sed -n '2,15p' "$0"; exit 2;;
esac
