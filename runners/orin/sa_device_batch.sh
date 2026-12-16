#!/bin/bash
# Class A device tier: yolo11n TRT FP16 on the real Orin (JPEG over the link), CARLA + depth + speed on flash. One run per Orin-lock hold.
#   sa_device_batch.sh OUT_ROOT LABEL ENGINE_BASENAME REPS
set -u
W=$(cd "$(dirname "$0")/../.." && pwd); OUT=$1; LABEL=$2; ENG=$3; REPS=${4:-5}
. "$W/runners/localenv.sh"; O=$ORIN_SSH; PY=~/miniconda3/envs/claspr-core/bin/python; cd $W; export PYTHONPATH=$W PYTHONNOUSERSITE=1
mkdir -p $OUT/SA
carla_ok() { $PY -c "import carla;c=carla.Client('127.0.0.1',2500);c.set_timeout(5);c.get_world().get_map()" 2>/dev/null; }
for rep in $(seq 1 $REPS); do
  ls $OUT/SA/SA_device_*rep${rep}_${LABEL}/summary.json >/dev/null 2>&1 && continue
  for att in 1 2 3; do
    # one Orin-lock hold per run: start the detector there, run, stop it
    bash runners/orinlock.sh bash -c "
      bash runners/launch_carla.sh 2500 0 >/dev/null; for i in \$(seq 60); do $PY -c \"import carla;c=carla.Client('127.0.0.1',2500);c.set_timeout(5);c.get_world().get_map()\" 2>/dev/null && break; sleep 3; done
      ssh $O 'pkill -f [r]unners.orin.sa_det_server; rm -f ~/claspr/state/sa_device/ready' ; ssh $O 'source ~/claspr/env.sh; cd ~/claspr/repo; setsid nohup \$CLASPR_PY -u -m runners.orin.sa_det_server --weights ~/claspr/models/$ENG --port 10530 --state ~/claspr/state/sa_device > ~/claspr/state/sa_device.log 2>&1 < /dev/null &' ;
      for i in \$(seq 60); do ssh $O 'test -f ~/claspr/state/sa_device/ready' && break; sleep 2; done
      $PY -m runners.sa.run --tier device --rep $rep --carla-port 2500 --server-port 10100 --label $LABEL --out-root $OUT ${DEVICE_MODEL:+--device-model $DEVICE_MODEL} > $OUT/log_rep${rep}.txt 2>&1
      ssh $O 'pkill -f [r]unners.orin.sa_det_server; sleep 1'
      mkdir -p $OUT/orin_rep${rep}; rsync -a $O:claspr/state/sa_device/run_0001/ $OUT/orin_rep${rep}/ 2>/dev/null || true
      ssh $O 'rm -rf ~/claspr/state/sa_device'
      docker rm -f claspr-carla-2500 >/dev/null 2>&1
    "
    d=$(ls -d $OUT/SA/SA_device_*rep${rep}_${LABEL} 2>/dev/null | head -1)
    [ -n "$d" ] && [ -f $d/summary.json ] && { echo "$(date +%H:%M) rep$rep OK"; break; }
    echo "$(date +%H:%M) rep$rep FAIL attempt $att"; [ -n "$d" ] && mv $d ${d}_failed$att
  done
  sleep 60   # yield >= 60 s between runs
done
echo BATCH DONE
