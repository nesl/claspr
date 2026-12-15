#!/bin/bash
# usage (on Orin): run_one.sh <model> [extra profile args]   -> ~/claspr/results/<model>/{all_<model>.csv,json,tegra,...}
source $HOME/claspr/env.sh
M=$1; shift
OUT=$CLASPR_HOME/results/$M; mkdir -p $OUT
F=$CLASPR_HOME/frames
cd $CLASPR_HOME/repo
{ echo "date: $(date -Is)"; nvpmodel -q; echo "--- thermal/clock before"; cat /sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq; } > $OUT/power_mode.txt 2>&1
# idle baseline 10 s
bash runners/orin/sampler.sh $OUT/idle & SP=$!; sleep 10; kill $SP; sleep 0.5
bash runners/orin/sampler.sh $OUT/load & SP=$!
$CLASPR_PY -m runners.orin.profile_orin --model $M --runs cloud=$F/cloud device=$F/device --out $OUT "$@" > $OUT/stdout.log 2>&1
RC=$?
kill $SP; sleep 0.5; pkill -f "tegrastats --interval 200" 
$CLASPR_PY runners/orin/summarize_tegra.py $OUT/idle > $OUT/idle_summary.json
$CLASPR_PY runners/orin/summarize_tegra.py $OUT/load > $OUT/load_summary.json
echo "rc=$RC"; tail -3 $OUT/stdout.log; cat $OUT/load_summary.json
