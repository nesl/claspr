#!/bin/bash
# Device-tier cells of the Class B stage-1 screen with the REAL Orin (TensorRT YOLO11m on the Orin; CARLA 3090 Ti port 2500 + client on flash).
# usage: run_real_batch.sh <out_root>   (no A6000 lock: inference runs on the Orin)
set -u
W=$(cd "$(dirname "$0")/../.." && pwd); OUT=$1
. "$W/runners/localenv.sh"
PY=~/miniconda3/envs/claspr-core/bin/python
cd $W; export PYTHONPATH=$W PYTHONNOUSERSITE=1
start_carla() { bash runners/launch_carla.sh 2500 0 >/dev/null; for i in $(seq 60); do $PY -c "import carla;c=carla.Client('127.0.0.1',2500);c.set_timeout(5);c.get_world().get_map()" 2>/dev/null && return 0; sleep 3; done; return 1; }
start_carla
n=0
run() {  # speed obstacle network rep
  rid="SB_device_orin_real_yolo11m_$1mph_$2_$3_rep$4_screen2"
  [ -f $OUT/SB/$rid/summary.json ] && return
  for att in 1 2 3; do
    ssh $ORIN_SSH 'pkill -f runners.orin.server_orin' 2>/dev/null
    timeout 600 $PY -m runners.orin.run_experiment_orin --tier device_orin_real --model yolo11m --network $3 --speed-mph $1 --obstacle $2 --rep $4 \
      --seed $((1000+$4)) --label screen2 --send-policy latest_only --camera-fps 10 --warmup 10 --vehicle audi.tt --carla-port 2500 --server-port 10500 --out-root $OUT \
      $( [ "$1" = 40 ] && [ "$2" = car ] && [ "$3" = none ] && echo --save-frames ) > $OUT/log_$rid.txt 2>&1
    [ -f $OUT/SB/$rid/summary.json ] && { echo "$(date +%H:%M) $rid OK attempt $att"; break; }
    echo "$(date +%H:%M) $rid FAIL attempt $att"; rm -rf $OUT/SB/$rid; docker restart claspr-carla-2500 >/dev/null 2>&1; sleep 20; start_carla
  done
  n=$((n+1)); [ $((n % 12)) = 0 ] && { bash runners/launch_carla.sh 2500 0 >/dev/null; sleep 5; start_carla; }
}
for rep in 1 2 3 4 5; do run 40 car none $rep; done
for rep in 1 2 3 4 5; do run 60 car none $rep; done
for rep in 1 2 3 4 5; do run 20 person none $rep; done
for net in wifi 5g; do for rep in 1 2 3 4 5; do run 40 car $net $rep; done; done
docker rm -f claspr-carla-2500 >/dev/null 2>&1
echo BATCH DONE
