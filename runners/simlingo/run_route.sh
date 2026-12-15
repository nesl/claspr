#!/usr/bin/env bash
# Drive one Bench2Drive route with SimLingo against an existing CARLA 0.9.15 server.
# Usage: run_route.sh <route_xml> <out_dir> [port=2400] [tm_port=8400]
# Caller must hold the GPU lock: flock -x /tmp/claspr_a6000.lock run_route.sh ...
set -euo pipefail
ROUTE=$(readlink -f "$1"); OUT=$(readlink -f "${2}"); PORT="${3:-2400}"; TM="${4:-8400}"
SL="${SIMLINGO_DIR:-/home/pragya/claspr/third_party/simlingo}"
PY=~/miniconda3/envs/claspr-simlingo/bin/python
CKPT="${SIMLINGO_CKPT:-/home/pragya/claspr_models/simlingo_hf/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt}"
$PY "$(dirname "$0")/patch_evaluator.py" "$SL"; $PY "$(dirname "$0")/patch_variants.py" "$SL"; $PY "$(dirname "$0")/patch_sl2.py" "$SL"; $PY "$(dirname "$0")/patch_sl3.py" "$SL"; $PY "$(dirname "$0")/patch_sl4.py" "$SL"; $PY "$(dirname "$0")/patch_sl5.py" "$SL"; $PY "$(dirname "$0")/patch_sl6.py" "$SL"; $PY "$(dirname "$0")/patch_sl7.py" "$SL"; $PY "$(dirname "$0")/patch_sl8.py" "$SL"; $PY "$(dirname "$0")/patch_sl9.py" "$SL"
mkdir -p "$OUT"
export HF_HOME=/home/pragya/claspr_hf CLASPR_EXTERNAL_CARLA=1 CARLA_ROOT=/nonexistent
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:-1}"
export PYTHONPATH="$(dirname "$(readlink -f "$0")"):/home/pragya/claspr_models/carla_pyapi:$SL:$SL/team_code:$SL/Bench2Drive/leaderboard:$SL/Bench2Drive/scenario_runner"
export SCENARIO_RUNNER_ROOT="$SL/Bench2Drive/scenario_runner" WORK_DIR="$SL"
export ROUTES="$ROUTE" SAVE_PATH="$OUT/viz/" IS_BENCH2DRIVE=True
cd "$SL"
$PY -u Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py --routes="$ROUTE" --repetitions=1 \
  --track=SENSORS --checkpoint="$OUT/result.json" --timeout=600 \
  --agent="$SL/team_code/agent_simlingo.py" --agent-config="$CKPT" \
  --traffic-manager-seed=0 --port="$PORT" --traffic-manager-port="$TM" --gpu-rank=0
