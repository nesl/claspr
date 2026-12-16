#!/bin/bash
# Start/stop/status of persistent Orin services (run ON the Orin).
#   svc.sh start <model> <port> [--busy-file F]    model: yolo11m_trt yoloworld_x gdino_tiny qwen3b_decision ...
#   svc.sh stop <model> ; svc.sh status
# State and logs: ~/claspr/state/<model>/ (current_run, ready, run_NNNN/, svc.log, svc.pid). A supervisor loop restarts the service if it crashes.
source $HOME/claspr/env.sh
# VLM ablation rungs (qwen3vl2b_decision_roi, florence2_base_roi): weights/pylibs of ~/claspr_vlm, code from ~/claspr/repo
case "$2" in qwen3vl2b_*|florence2_*) source $HOME/claspr_vlm/env.sh; export PYTHONPATH=$HOME/claspr/repo:$HOME/claspr_vlm/pylibs:$HOME/claspr/pylibs:/usr/lib/python3.10/dist-packages;; esac
cmd=$1; model=$2; port=$3; shift 3 2>/dev/null
S=$HOME/claspr/state/$model
case $cmd in
  start)
    mkdir -p $S; rm -f $S/stop $S/ready
    nohup bash -c "cd $HOME/claspr/repo; while [ ! -e $S/stop ]; do $CLASPR_PY -u -m runners.orin.service --model $model --port $port --state $S $* >> $S/svc.log 2>&1; sleep 2; done" > /dev/null 2>&1 &
    echo $! > $S/svc.pid; echo "started $model on :$port (state $S)";;
  stop)
    touch $S/stop; pkill -f "runners.orin.service --model $model "; sleep 1; echo stopped $model;;
  status)
    for d in $HOME/claspr/state/*/; do m=$(basename $d); echo "$m ready=$([ -e $d/ready ] && echo yes || echo no) stop=$([ -e $d/stop ] && echo yes || echo no) current=$(cat $d/current_run 2>/dev/null)"; done
    ss -ltn | grep -E ":105[0-9][0-9]" ;;
esac
