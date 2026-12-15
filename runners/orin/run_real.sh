#!/bin/bash
# Real-device SB runs: CARLA (3090 Ti, port 2500) + client on flash, model server native on the Orin (TensorRT FP16).
# usage: run_real.sh <out_root> <reps...>     (holds the shared lock for the whole batch: CARLA runs share the 3090 Ti)
set -u
W=$(cd "$(dirname "$0")/../.." && pwd); OUT=$1; shift
PY=~/miniconda3/envs/claspr-core/bin/python
cd $W
export PYTHONPATH=$W PYTHONNOUSERSITE=1
bash runners/launch_carla.sh 2500 0
for i in $(seq 60); do $PY -c "import carla;c=carla.Client('127.0.0.1',2500);c.set_timeout(5);c.get_world().get_map();print('carla ok')" 2>/dev/null && break; sleep 3; done
for rep in "$@"; do
  $PY -m runners.orin.run_experiment_orin --tier device_orin --model yolo11m --network none --speed-mph 40 --obstacle car --rep $rep \
     --seed $((1000+rep)) --label orin --send-policy latest_only --camera-fps 10 --warmup 10 --vehicle audi.tt --carla-port 2500 \
     --server-port 10500 --out-root $OUT 2>&1 | tail -3
done
docker rm -f claspr-carla-2500 >/dev/null 2>&1
