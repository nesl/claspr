#!/usr/bin/env bash
# Start/stop/status of the persistent Thor services (run ON the Thor). Models stay loaded; one client connection at a time;
# after a run the service returns to accept(). A supervisor loop restarts it after a crash. JPEG framing is chosen by the client.
#   bash svc.sh list
#   bash svc.sh start <rung> [extra service.py args, e.g. --trigger time_window_rate --warmup 10]
#   bash svc.sh stop  <rung|all>
#   bash svc.sh status
#   bash svc.sh wait  <rung> [timeout_s]        block until the service wrote its 'ready' file
# State/logs: $THOR_STATE/<rung>/{current_run,ready,stop,svc.pid,svc.log,run_NNNN/}   (--dry-run as FIRST arg: print only)
# Never start two heavy services at once for a timed run: take deploy/thor/thorlock.sh around the run.
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
DRY=0; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }

# rung            port   what
RUNGS="
yolo11n_trt960    10600  YOLO11n TensorRT FP16 544x960
yolo11m_trt960    10601  YOLO11m TensorRT FP16 544x960 (canonical device rung)
yolo11m_trt       10602  YOLO11m TensorRT FP16 640
yolo11n_trt       10603  YOLO11n TensorRT FP16 640
yoloworld_x       10604  YOLO-World yolov8x-worldv2 (torch)
gdino_tiny        10605  Grounding DINO tiny (HF)
gdino_base        10606  Grounding DINO base (HF)
qwen3b_decision   10607  Qwen2.5-VL-3B decision (vLLM)
qwen7b_decision   10608  Qwen2.5-VL-7B decision (vLLM)
simlingo_action   10609  SimLingo action-only, merged LoRA + sdpa (saved inputs)
yolo11m_pt16      10610  YOLO11m PyTorch fp16 (no engine needed; fallback / smoke tests)
yolo11m_pt32      10611  YOLO11m PyTorch fp32
"
port_of() { echo "$RUNGS" | awk -v r="$1" '$1==r{print $2}'; }
listening() { ss -ltn 2>/dev/null | awk -v p=":$1" '$4 ~ p"$" {f=1} END{exit !f}'; }
run() { if [ "$DRY" = 1 ]; then say "  would run: $*"; else "$@"; fi; }

env_for() { # extra environment per rung family
  case "$1" in
    qwen*) echo "VLLM_ENABLE_V1_MULTIPROCESSING=0 FLASHINFER_DISABLE_VERSION_CHECK=1 QWEN_EAGER=${QWEN_EAGER:-0} TOKENIZERS_PARALLELISM=false";;
    simlingo*) echo "PYTHONPATH=$THOR_PYPATH${THOR_SL_PYLIBS:+:$THOR_SL_PYLIBS} HF_HOME=${THOR_SL_HF:-$HF_HOME}";;
    *) echo "";;
  esac
}

cmd_start() {
  local r="${1:-}"; shift || true
  local port; port=$(port_of "$r"); [ -n "$port" ] || die "unknown rung '$r' (svc.sh list)"
  local S="$THOR_STATE/$r"
  if [ -f "$S/svc.pid" ] && kill -0 "$(cat "$S/svc.pid")" 2>/dev/null; then say "$r already running (pid $(cat "$S/svc.pid"))"; return 0; fi
  listening "$port" && die "port $port already in use"
  local extra; extra=$(env_for "$r")
  say "starting $r on :$port (state $S)"
  if [ "$DRY" = 1 ]; then say "  would run supervisor: env PYTHONPATH=$THOR_PYPATH $extra $THOR_PY -u -m deploy.thor.service --model $r --port $port --state $S $*"; return 0; fi
  mkdir -p "$S"; rm -f "$S/stop" "$S/ready"
  local args="$*"
  setsid nohup bash -c "cd '$CLASPR_ROOT'; while [ ! -e '$S/stop' ]; do
      env PYTHONPATH='$THOR_PYPATH' $extra '$THOR_PY' -u -m deploy.thor.service --model $r --port $port --state '$S' $args >> '$S/svc.log' 2>&1
      echo \"\$(date +%T) exit rc=\$?\" >> '$S/svc.log'; rm -f '$S/ready'; sleep 2; done" > /dev/null 2>&1 < /dev/null &
  echo $! > "$S/svc.pid"
}

cmd_stop() {
  local rs="$*"; [ "${1:-}" = all ] && rs=$(echo "$RUNGS" | awk 'NF{print $1}')
  for r in $rs; do
    local S="$THOR_STATE/$r"; [ -d "$S" ] || continue
    run touch "$S/stop"
    [ "$DRY" = 1 ] || { pkill -f "deploy.thor.service --model $r " 2>/dev/null; [ -f "$S/svc.pid" ] && kill -- "-$(cat "$S/svc.pid")" 2>/dev/null; rm -f "$S/svc.pid" "$S/ready"; }
    say "stopped $r"
  done
}

cmd_status() {
  printf '%-18s %-6s %-6s %-5s %s\n' RUNG PORT READY SUPV CURRENT_RUN
  echo "$RUNGS" | awk 'NF{print $1, $2}' | while read -r r port; do
    local S="$THOR_STATE/$r"; [ -d "$S" ] || continue
    local sv=no; [ -f "$S/svc.pid" ] && kill -0 "$(cat "$S/svc.pid")" 2>/dev/null && sv=yes
    printf '%-18s %-6s %-6s %-5s %s\n' "$r" "$port" "$([ -e "$S/ready" ] && listening "$port" && echo yes || echo no)" "$sv" "$(cat "$S/current_run" 2>/dev/null)"
  done
  ss -ltn 2>/dev/null | grep -E ":106[0-9][0-9]\b" || true
}

cmd_wait() {
  local r="$1" t="${2:-900}" S="$THOR_STATE/$1" t0; t0=$(date +%s)
  while [ ! -e "$S/ready" ]; do
    [ $(( $(date +%s) - t0 )) -lt "$t" ] || { tail -20 "$S/svc.log" 2>/dev/null; die "$r not ready after ${t}s"; }
    sleep 2
  done
  say "$r ready (:$(port_of "$r"), $(( $(date +%s) - t0 )) s)"
}

case "${1:-}" in
  list) echo "$RUNGS" | awk 'NF{print}';;
  start) shift; cmd_start "$@";;
  stop) shift; cmd_stop "$@";;
  status) cmd_status;;
  wait) shift; cmd_wait "$@";;
  *) sed -n '2,13p' "$0"; exit 2;;
esac
