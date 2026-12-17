#!/usr/bin/env bash
# One-command launchers for the model rungs. Usage: bash runners/rung_runs.sh screen|profile|profile_novllm|build
#   screen         : untimed accuracy screen of everything not yet screened (TRT engines, RF-DETR XL/2XL, OV-DEIM, Grounding DINO,
#                    Qwen3.5 9B and Gemma 4 on vLLM). VLA/WAM rungs have no frame-level ground truth, so no screen.
#   profile        : TIMED profile on the 200-frame set (SOP section 7: needs the A6000 free of other work, default lock priority 7).
#                    Detectors: PyTorch and TensorRT of each model alternate in one process; Grounding DINO and OV-DEIM are
#                    PyTorch-only (no TensorRT engine: Grounding DINO export gave wrong outputs, OV-DEIM not tried).
#                    VLMs: vLLM only (Qwen3.5 0.8B-9B, Gemma 4 E2B).
#   profile_novllm : VLA/WAM rungs that vLLM does not support (SimLingo, Epona, Alpamayo 1.5), model-only, native PyTorch.
#                    Run only if the user accepts that they are not vLLM. AutoMoT and FastWorld have no model-only runner.
#   build          : build the FP16 TensorRT engines of all detector rungs on the machine that runs it. For another device set
#                    DET (its python env), CLASPR_MODELS (dir holding the .pt files; engines are written next to them) and
#                    BUILD_LOCK (e.g. "bash runners/orinlock.sh"), then run `bash runners/rung_runs.sh build` there.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH=$ROOT CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${A6000_INDEX:-1}
export CLASPR_RESULTS=${CLASPR_RESULTS:-$ROOT/results} HF_HOME=${HF_HOME:-${CLASPR_SSD:-$HOME}/claspr_hf}
export PYTHONNOUSERSITE=1   # a stray torch in ~/.local shadows the epona env's torch
ENVS=${CLASPR_SSD:?set CLASPR_SSD (see runners/localenv.sh)}
DET=${DET:-$ENVS/envs/claspr-det2/bin/python}
VLM=$ENVS/../hf_models/venvs/fm-switching-vllm/bin/python
FRAMES=$ENVS/profile/frames200/frames
OUT=$ROOT/results/summaries
LOCK="bash $ROOT/runners/gpulock.sh"
export CLASPR_MODELS=${CLASPR_MODELS:-$ENVS/claspr_models}
cd $CLASPR_MODELS
SIZES26="n s m l x"; WORLD="s m l"; RFD="nano small medium large xl 2xl"; QS="0.8b 2b 4b 9b"

# one failed step (e.g. a model that cannot load) is reported and does not stop the later ones
step() { "$@" || echo "STEP FAILED: $*" >&2; }

# prof PYTHON OUT_CSV NOTE MODELS...: one timed step under the lock; skipped when every model already has an ok row in OUT_CSV
prof() {
  local py=$1 out=$2 note=$3 m miss=0; shift 3
  for m in "$@"; do grep -q "^$m,[0-9]*,[0-9]*,ok," $out 2>/dev/null || miss=1; done
  if [ $miss = 0 ]; then echo "skip $*"; return 0; fi
  step $LOCK $py -m runners.profile --frames $FRAMES --reps 5 "$@" ${note:+--note "$note"} --out $out
}

case ${1:?screen, profile, profile_novllm or build} in
build)
  m=""; for s in $SIZES26; do m+=" yolo26$s yoloe26$s"; done
  m+=" yolo11n yolo11m yolo11l yolo11x yolov8s yolov8x"
  for s in $WORLD; do m+=" yolov8$s-worldv2"; done
  for s in $RFD; do m+=" rfdetr_$s"; done
  ${BUILD_LOCK:-$LOCK} $DET -m runners.trt_build $m ;;
screen)
  m=""; for s in $SIZES26; do m+=" yolo26${s}_trt yoloe26${s}_trt"; done
  for s in $WORLD; do m+=" yolov8${s}-worldv2_trt"; done
  for s in $RFD; do m+=" rfdetr_${s}_trt"; done
  $LOCK $ENVS/envs/ovdeim/bin/python -m runners.screen det ovdeim_s ovdeim_m ovdeim_l --stride 7 --out $OUT/screen_det_ovdeim.csv
  $LOCK $DET -m runners.screen det $m rfdetr_xl rfdetr_2xl --stride 7 --out $OUT/screen_det_trt.csv
  $LOCK $VLM -m runners.screen det gdino_tiny gdino_base --stride 7 --out $OUT/screen_det_trt.csv   # needs transformers 5 (no TensorRT engine)
  for v in qwen35_9b gemma4hf_e2b; do
    CLASPR_QWEN_GPU_MEM=0.6 $LOCK $VLM -m runners.screen vlm $v --stride 7 --out $OUT/screen_vlm_9b_gemma.csv
  done ;;
profile)
  # usage: profile [det|r0|xl|gdino|ovdeim|vlm]  (default: all). Idempotent: a step whose models already have an ok row is skipped.
  g=${2:-all}; want() { [ $g = all ] || [ $g = $1 ]; }
  if want det; then
    for s in $SIZES26; do for f in yolo26 yoloe26; do prof $DET $OUT/profile_det.csv "" $f$s ${f}${s}_trt; done; done
    for s in $WORLD; do prof $DET $OUT/profile_det.csv "" yolov8$s-worldv2 yolov8$s-worldv2_trt; done
    for s in nano small medium large; do prof $DET $OUT/profile_det.csv "" rfdetr_$s rfdetr_${s}_trt; done
  fi
  if want xl; then for s in xl 2xl; do prof $DET $OUT/profile_det.csv "" rfdetr_$s rfdetr_${s}_trt; done; fi
  if want r0; then for r in yolo11n yolo11m yolo11l yolo11x yolov8s yolov8x; do   # R0 anchor: the Ch3 detectors
    prof $DET $OUT/profile_det.csv "R0 anchor, new setup; thesis numbers unchanged" $r ${r}_trt; done; fi
  if want gdino; then for m in gdino_tiny gdino_base; do prof $VLM $OUT/profile_det.csv "PyTorch only" $m; done; fi
  if want ovdeim; then for s in s m l; do prof $ENVS/envs/ovdeim/bin/python $OUT/profile_det.csv "PyTorch only" ovdeim_$s; done; fi
  if want vlm; then for m in $(for q in $QS; do echo qwen35_$q; done); do
    CLASPR_QWEN_GPU_MEM=0.6 prof $VLM $OUT/profile_vlm.csv "" $m; done; fi ;;
profile_novllm)
  N="no vLLM support, HF/native"
  SL_DIR=$ENVS/third_party/simlingo prof $ENVS/envs/claspr-simlingo/bin/python $OUT/profile_vla.csv "$N" simlingo
  prof $ENVS/envs/claspr-epona/bin/python $OUT/profile_vla.csv "$N" epona
  prof $ENVS/../hf_models/venvs/fm-switching-vllm/bin/python $OUT/profile_vlm.csv "vLLM supported upstream; fails on our vLLM 0.19.1 build (per-layer head_dim)" gemma4hf_e2b
  HF_HUB_OFFLINE=1 prof $ENVS/envs/alpamayo/bin/python $OUT/profile_vla.csv "$N" alpamayo15 ;;   # Cosmos-Reason2-8B is already in HF_HOME; offline so the missing optional processor_config.json is not fetched (gated, 401)
*) echo "usage: $0 screen|profile [group]|profile_novllm|build" >&2; exit 2 ;;
esac
