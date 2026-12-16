#!/usr/bin/env bash
# Real-Thor SB device cells, driven from FLASH (CARLA on the 3090 Ti + client on flash, persistent services on the Thor).
# 40 mph car, no network emulation (real LAN), trigger time_window_rate (default), JPEG framing, label device_thor, tier device_thor_real,
# 3 reps per rung. Rungs: yolo11m_trt960 yoloworld_x gdino_tiny qwen3b_decision qwen7b_decision.
#   bash deploy/thor/sb_device.sh --thor USER@HOST [--out-root DIR] [--reps 3] [--rungs a,b] [--thor-repo '~/claspr'] [--dry-run]
# Every timed run (CARLA start + client + server run) holds deploy/thor/thorlock.sh (/tmp/claspr_thor.lock on flash); a service is
# started once per rung under the lock and stopped at the end of its block; >= 60 s yield between runs (lock released).
# Resumable: a run dir with summary.json is skipped. Afterwards: python -m deploy.thor.sb_summary --real OUT --out results/summaries
set -uo pipefail
W=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
THOR=""; OUT="$W/results/thor_sb"; REPS=3; RUNGS="yolo11m_trt960,yoloworld_x,gdino_tiny,qwen3b_decision,qwen7b_decision"; DRY=0
TREPO="~/claspr"; TRIG="${TRIGGER:-time_window_rate}"; LABEL=device_thor; TIER=device_thor_real; YIELD="${YIELD_S:-60}"
CARLA_PORT="${CARLA_PORT:-2500}"; PY="${FLASH_PY:-$HOME/miniconda3/envs/claspr-core/bin/python}"
while [ $# -gt 0 ]; do case "$1" in
  --thor) THOR="$2"; shift;; --out-root) OUT="$2"; shift;; --reps) REPS="$2"; shift;; --rungs) RUNGS="$2"; shift;;
  --thor-repo) TREPO="$2"; shift;; --dry-run) DRY=1;; --yield) YIELD="$2"; shift;; -h|--help) sed -n '2,11p' "$0"; exit 0;;
  *) echo "unknown $1"; exit 2;; esac; shift; done
[ -n "$THOR" ] || { echo "--thor USER@HOST required"; exit 2; }
HOST=${THOR##*@}
port_of() { case "$1" in yolo11n_trt960) echo 10600;; yolo11m_trt960) echo 10601;; yolo11m_trt) echo 10602;; yolo11n_trt) echo 10603;; yoloworld_x) echo 10604;;
  gdino_tiny) echo 10605;; gdino_base) echo 10606;; qwen3b_decision) echo 10607;; qwen7b_decision) echo 10608;; simlingo_action) echo 10609;; *) echo "";; esac; }
SVC="bash $TREPO/deploy/thor/svc.sh"; STATE_BASE='${THOR_STATE:-$HOME/claspr_thor/state}'
run() { if [ "$DRY" = 1 ]; then echo "  would run: $*"; else "$@"; fi; }
LOCK="bash $W/deploy/thor/thorlock.sh"
cd "$W"; export PYTHONPATH=$W PYTHONNOUSERSITE=1 THOR_SSH=$THOR
[ "$DRY" = 1 ] || mkdir -p "$OUT"

# one run = one lock hold: CARLA up, client run against the running service, CARLA removed
one_run() { # rung rep port rid state
  local rung=$1 rep=$2 port=$3 rid=$4 state=$5
  local cmd="cd $W; bash runners/launch_carla.sh $CARLA_PORT 0 >/dev/null; for i in \$(seq 60); do $PY -c \"import carla;c=carla.Client('127.0.0.1',$CARLA_PORT);c.set_timeout(5);c.get_world().get_map()\" 2>/dev/null && break; sleep 3; done; \
timeout 900 $PY -m runners.run_experiment --tier $TIER --model $rung --network none --speed-mph 40 --obstacle car --rep $rep --seed \$((1000+$rep)) \
 --label $LABEL --send-policy latest_only --camera-fps 10 --warmup 10 --vehicle audi.tt --carla-port $CARLA_PORT --timeout-s 150 --framing jpeg --trigger $TRIG \
 --remote-server --server-host $HOST --server-port $port --remote-logs $THOR:$state --out-root $OUT > $OUT/log_$rid.txt 2>&1; docker rm -f claspr-carla-$CARLA_PORT >/dev/null 2>&1"
  if [ "$DRY" = 1 ]; then echo "  would run under $LOCK: bash -c '$cmd'"; return; fi
  $LOCK bash -c "$cmd"
}
svc_up() { # rung port : start the service under the lock, wait for ready
  local r=$1 port=$2
  run $LOCK bash -c "ssh $THOR '$SVC stop $r' >/dev/null 2>&1; sleep 2; ssh $THOR '$SVC start $r --warmup 10 --trigger $TRIG' && ssh $THOR '$SVC wait $r 1200'"
}

for r in ${RUNGS//,/ }; do
  port=$(port_of "$r"); [ -n "$port" ] || { echo "unknown rung $r"; continue; }
  if [ "$DRY" = 1 ]; then state="<THOR_STATE>/$r"
  else state=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$THOR" "echo \${THOR_STATE:-\$HOME/claspr_thor/state}/$r" 2>/dev/null) || { echo "ssh to $THOR failed"; exit 1; }; fi
  echo "=== rung $r (port $port, state $state)"
  svc_up "$r" "$port"
  for rep in $(seq 1 "$REPS"); do
    rid="SB_${TIER}_${r}_40mph_car_none_rep${rep}_${LABEL}"
    if [ -f "$OUT/SB/$rid/summary.json" ]; then echo "$rid exists, skip"; continue; fi
    for att in 1 2 3; do
      one_run "$r" "$rep" "$port" "$rid" "$state"
      if [ "$DRY" = 1 ]; then break; fi
      if [ -f "$OUT/SB/$rid/summary.json" ]; then
        echo "$(date +%H:%M) $rid OK attempt $att"
        find "$OUT/frames/$rid" -name 'cap_*.png' -delete 2>/dev/null
        $PY -m deploy.thor.thor_meta "$OUT/SB/$rid" --ssh "$THOR" 2>&1 | tail -1
        break
      fi
      echo "$(date +%H:%M) $rid FAIL attempt $att"; rm -rf "$OUT/SB/$rid"
      svc_up "$r" "$port"
    done
    [ "$DRY" = 1 ] || sleep "$YIELD"
  done
  run $LOCK bash -c "ssh $THOR '$SVC stop $r' >/dev/null 2>&1"
done
echo "BATCH DONE: python -m deploy.thor.sb_summary --real $OUT --out results/summaries"
