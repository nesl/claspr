#!/bin/bash
# Any FM rung on the real Orin (BACKEND env, default qwen3b_decision; VLM ablation rungs use ~/claspr_vlm weights/env, see svc.sh). CARLA (3090 Ti, 2500) + client on flash; every run holds the Orin lock
# (CARLA started inside the window and removed after it), >= 60 s yield between runs. The Qwen service stays loaded (idle, no GPU compute)
# between the runs of a block; it is started under the lock and stopped at the end of the block.
#   qwen_cells.sh OUT_ROOT LABEL TRIGGER REPS cell...    cell = speed:obstacle:network   e.g. 40:car:none 60:car:none 20:person:none
set -u
W=$(cd "$(dirname "$0")/../.." && pwd); OUT=$1; LABEL=$2; TRIG=$3; REPS=$4; shift 4
. "$W/runners/localenv.sh"; O=$ORIN_SSH; PY=~/miniconda3/envs/claspr-core/bin/python; PORT=10520; B=${BACKEND:-qwen3b_decision}; S=claspr/state/$B
cd $W; export PYTHONPATH=$W PYTHONNOUSERSITE=1; mkdir -p $OUT
cat > $OUT/_one.sh <<EOS
#!/bin/bash
# args: rep speed obstacle network rid
cd $W; export PYTHONPATH=$W PYTHONNOUSERSITE=1
bash runners/launch_carla.sh 2500 0 >/dev/null
for i in \$(seq 60); do $PY -c "import carla;c=carla.Client('127.0.0.1',2500);c.set_timeout(5);c.get_world().get_map()" 2>/dev/null && break; sleep 3; done
timeout 900 $PY -m runners.run_experiment --tier device_orin_real --model $B --network \$4 --speed-mph \$2 --obstacle \$3 --rep \$1 --seed \$((1000+\$1)) \\
  --label $LABEL --send-policy latest_only --camera-fps 10 --warmup 10 --vehicle audi.tt --carla-port 2500 --timeout-s 150 --save-frames --framing jpeg --trigger $TRIG \\
  --remote-server --server-host $ORIN_HOST --server-port $PORT --remote-logs $O:$S --out-root $OUT > $OUT/log_\$5.txt 2>&1
docker rm -f claspr-carla-2500 >/dev/null 2>&1
EOS
fetch() { ssh $O "ls /dev/shm/claspr/hf/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/*/config.json >/dev/null 2>&1 || bash ~/claspr/repo/runners/orin/fetch_models.sh >/dev/null 2>&1"; }
ssh $O 'bash ~/claspr/repo/runners/orin/svc.sh stop $B x' >/dev/null 2>&1
[ "$B" = qwen3b_decision ] && fetch
bash runners/orinlock.sh bash -c "ssh $O 'bash ~/claspr/repo/runners/orin/svc.sh start $B $PORT --warmup 10 --trigger $TRIG' >/dev/null; for i in \$(seq 120); do ssh $O 'test -f $S/ready' && break; sleep 5; done"
for cell in "$@"; do
  IFS=: read spd obs net <<< "$cell"
  for rep in $(seq 1 $REPS); do
    rid="SB_device_orin_real_${B}_${spd}mph_${obs}_${net}_rep${rep}_${LABEL}"
    [ -f $OUT/SB/$rid/summary.json ] && continue
    for att in 1 2 3; do
      bash runners/orinlock.sh bash $OUT/_one.sh $rep $spd $obs $net $rid
      if [ -f $OUT/SB/$rid/summary.json ]; then
        echo "$(date +%H:%M) $rid OK attempt $att"
        find $OUT/frames/$rid -name "cap_*.png" -delete 2>/dev/null
        $PY -c "
from runners.orin.run_experiment_orin import add_orin_meta, measure_rtt
add_orin_meta('$OUT/SB/$rid', measure_rtt(10))" 2>&1 | tail -1
        break
      fi
      echo "$(date +%H:%M) $rid FAIL attempt $att"; rm -rf $OUT/SB/$rid
      bash runners/orinlock.sh bash -c "ssh $O 'bash ~/claspr/repo/runners/orin/svc.sh stop $B x' >/dev/null 2>&1; sleep 2; ssh $O 'bash ~/claspr/repo/runners/orin/svc.sh start $B $PORT --warmup 10 --trigger $TRIG' >/dev/null; for i in \$(seq 120); do ssh $O 'test -f $S/ready' && break; sleep 5; done"
    done
    sleep 60
  done
done
ssh $O "bash ~/claspr/repo/runners/orin/svc.sh stop $B x" >/dev/null 2>&1
echo BATCH DONE
