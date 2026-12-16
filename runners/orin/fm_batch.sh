#!/bin/bash
# FM rungs on the REAL Orin as the SB device tier: CARLA (3090 Ti, 2500) + client on flash, rung served on the Orin by runners/orin/service.py.
# usage: fm_batch.sh <out_root> <rung:backend> ...   e.g. yoloworld:yoloworld_x gdino_tiny:gdino_tiny qwen3b_decision:qwen3b_decision
# One model block at a time; waits for the cc YOLO service (port 10500) to be idle (no established connection) and blocks it with a busy file
# while the block runs. 3 reps, 40 mph car, no network, label screen2, seeds 1000+rep, per-run cap 150 s.
set -u
W=$(cd "$(dirname "$0")/../.." && pwd); OUT=$1; shift
. "$W/runners/localenv.sh"; O=$ORIN_SSH; PY=~/miniconda3/envs/claspr-core/bin/python; PORT=10520
TRIGGER=${TRIGGER:-}   # empty = old behaviour; time_window_rate = rate-trigger variant (jpeg framing, label fm1_rate)
TA=""; CA=""; SFX=""; LABEL=fm1
[ -n "$TRIGGER" ] && { TA="--trigger $TRIGGER"; CA="--framing jpeg --trigger $TRIGGER"; SFX=_rate; LABEL=fm1_rate; }
cd $W; export PYTHONPATH=$W PYTHONNOUSERSITE=1
start_carla() { bash runners/launch_carla.sh 2500 0 >/dev/null; for i in $(seq 60); do $PY -c "import carla;c=carla.Client('127.0.0.1',2500);c.set_timeout(5);c.get_world().get_map()" 2>/dev/null && return 0; sleep 3; done; return 1; }
orin_idle() { [ "$(ssh $O "ss -Htn state established | grep -cE ':(10500|10510)\s'")" = 0 ]; }
start_carla
for spec in "$@"; do
  rung=${spec%%:*}; backend=${spec##*:}; S=claspr/state/$backend
  echo "$(date +%H:%M) block $rung: waiting for cc to be idle"
  until orin_idle; do sleep 5; done
  ssh $O "touch ~/claspr/state/FM_BUSY; bash ~/claspr/repo/runners/orin/svc.sh stop $backend x >/dev/null 2>&1; bash ~/claspr/repo/runners/orin/svc.sh start $backend $PORT --warmup 10 $TA"
  for i in $(seq 120); do ssh $O "test -f $S/ready" && break; sleep 5; done
  for rep in 1 2 3; do
    until orin_idle; do sleep 5; done
    rid="SB_device_orin_real_${rung}_40mph_car_none_rep${rep}_fm1$SFX"
    [ -f $OUT/SB/$rid/summary.json ] && continue
    for att in 1 2 3; do
      timeout 900 $PY -m runners.run_experiment --tier device_orin_real --model $rung --network none --speed-mph 40 --obstacle car --rep $rep --seed $((1000+rep)) \
        --label $LABEL --send-policy latest_only --camera-fps 10 --warmup 10 --vehicle audi.tt --carla-port 2500 --timeout-s 150 --save-frames $CA \
        --remote-server --server-host $ORIN_HOST --server-port $PORT --remote-logs $O:$S --out-root $OUT > $OUT/log_$rid.txt 2>&1
      [ -f $OUT/SB/$rid/summary.json ] && { echo "$(date +%H:%M) $rid OK attempt $att"; break; }
      echo "$(date +%H:%M) $rid FAIL attempt $att"; rm -rf $OUT/SB/$rid
      ssh $O "bash ~/claspr/repo/runners/orin/svc.sh stop $backend x >/dev/null 2>&1; sleep 2; bash ~/claspr/repo/runners/orin/svc.sh start $backend $PORT --warmup 10 $TA"
      for i in $(seq 120); do ssh $O "test -f $S/ready" && break; sleep 5; done
      docker restart claspr-carla-2500 >/dev/null 2>&1; sleep 20; start_carla
    done
    PYTHONPATH=$W $PY -c "
import sys; sys.argv=['x']
from runners.orin.run_experiment_orin import add_orin_meta, measure_rtt
add_orin_meta('$OUT/SB/$rid', measure_rtt(10))" 2>&1 | tail -1
  done
  ssh $O "bash ~/claspr/repo/runners/orin/svc.sh stop $backend x >/dev/null 2>&1; rm -f ~/claspr/state/FM_BUSY"
done
docker rm -f claspr-carla-2500 >/dev/null 2>&1
echo BATCH DONE
