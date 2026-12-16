#!/bin/bash
# SimLingo model server on the real Orin (run ON the Orin, torch 2.11 venv, merged LoRA + sdpa, no torch.compile).
#   orin_server.sh start [port]   |   orin_server.sh stop   |   orin_server.sh status
# Inputs expected in tmpfs /run/user/1000/claspr_sl (runners/orin/fetch_models.sh): pytorch_model.pt, dumps/config.yaml, the patched clone files, pretrained/.
# State/logs: ~/claspr/state/simlingo (current_run, run_NNNN/server_frames.csv, svc.log). Ports 10650-10659 only. Hold runners/orinlock.sh while timed.
source $HOME/claspr/env.sh
export PYTHONPATH=$HOME/claspr/repo:$HOME/claspr/pylibs_sl:$HOME/claspr/pylibs HF_HOME=/run/user/1000/claspr_sl/hf
export TORCHINDUCTOR_CACHE_DIR=/run/user/1000/claspr_sl/ti TRITON_CACHE_DIR=/run/user/1000/claspr_sl/tr   # inductor caches in tmpfs (root disk is full)
D=/run/user/1000/claspr_sl; S=$HOME/claspr/state/simlingo; PORT=${2:-10650}
case $1 in
  start)
    mkdir -p $S; rm -f $S/ready $S/current_run
    cd $HOME/claspr/repo
    nohup $CLASPR_PY -u -m runners.simlingo.server --sl-dir $D --ckpt $D/pytorch_model.pt --hydra-cfg $D/dumps/config.yaml \
      --compile ${SL_COMPILE:-none} --persistent --port $PORT --out-dir $S --ready-file $S/ready --warmup 5 > $S/svc.log 2>&1 &
    echo $! > $S/svc.pid; echo "started pid $(cat $S/svc.pid) port $PORT";;
  stop)
    [ -e $S/svc.pid ] && kill $(cat $S/svc.pid) 2>/dev/null; sleep 1; rm -f $S/svc.pid $S/ready; echo stopped;;
  status)
    echo "ready=$([ -e $S/ready ] && echo yes || echo no) pid=$(cat $S/svc.pid 2>/dev/null)"; ss -ltn | grep ":106[0-9][0-9]";;
esac
