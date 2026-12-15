#!/bin/bash
# SimLingo action-only bench on the Orin, with tegrastats. usage: sl_run.sh <variant> [n]
source $HOME/claspr/env.sh
export PYTHONPATH=$HOME/claspr/repo:$HOME/claspr/pylibs_sl:$HOME/claspr/pylibs HF_HOME=/run/user/1000/claspr_sl/hf
V=$1; N=${2:-100}; OUT=$HOME/claspr/results/simlingo_$V; mkdir -p $OUT; D=/run/user/1000/claspr_sl
cd $HOME/claspr/repo; nvpmodel -q > $OUT/power_mode.txt
bash runners/orin/sampler.sh $OUT/idle & SP=$!; sleep 10; kill $SP; sleep 0.5; pkill -f "tegrastats --interval 200"
bash runners/orin/sampler.sh $OUT/load & SP=$!
$CLASPR_PY runners/orin/simlingo_bench.py --sl-dir $D --ckpt $D/pytorch_model.pt --hydra-cfg $D/dumps/config.yaml --dumps $D/dumps/step60.pt $D/dumps/step120.pt $D/dumps/step180.pt --variant $V --n $N --warmup 10 --out $OUT/bench.json > $OUT/stdout.log 2>&1
kill $SP; sleep 0.5; pkill -f "tegrastats --interval 200"
$CLASPR_PY runners/orin/summarize_tegra.py $OUT/load > $OUT/load_summary.json; $CLASPR_PY runners/orin/summarize_tegra.py $OUT/idle > $OUT/idle_summary.json
tail -1 $OUT/stdout.log | cut -c1-600; cat $OUT/load_summary.json
