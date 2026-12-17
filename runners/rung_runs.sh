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

case ${1:?screen, profile, profile_novllm or build} in
build)
  m=""; for s in $SIZES26; do m+=" yolo26$s yoloe26$s"; done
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
  for v in qwen35_9b gemma4_e2b; do
    CLASPR_QWEN_GPU_MEM=0.6 $LOCK $VLM -m runners.screen vlm $v --stride 7 --out $OUT/screen_vlm_9b_gemma.csv
  done ;;
profile)
  P="-m runners.profile --frames $FRAMES --reps 5"
  for s in $SIZES26; do for f in yolo26 yoloe26; do step $LOCK $DET $P $f$s ${f}${s}_trt --out $OUT/profile_det.csv; done; done
  for s in $WORLD; do step $LOCK $DET $P yolov8$s-worldv2 yolov8$s-worldv2_trt --out $OUT/profile_det.csv; done
  for s in $RFD; do step $LOCK $DET $P rfdetr_$s rfdetr_${s}_trt --out $OUT/profile_det.csv; done
  for g in gdino_tiny gdino_base; do step $LOCK $VLM $P $g --note "PyTorch only" --out $OUT/profile_det.csv; done
  for s in s m l; do step $LOCK $ENVS/envs/ovdeim/bin/python $P ovdeim_$s --note "PyTorch only" --out $OUT/profile_det.csv; done
  for q in $QS; do CLASPR_QWEN_GPU_MEM=0.6 step $LOCK $VLM $P qwen35_$q --out $OUT/profile_vlm.csv; done
  CLASPR_QWEN_GPU_MEM=0.6 step $LOCK $VLM $P gemma4_e2b --out $OUT/profile_vlm.csv ;;
profile_novllm)
  P="-m runners.profile --frames $FRAMES --reps 5"
  SL_DIR=$ENVS/third_party/simlingo step $LOCK $ENVS/envs/claspr-simlingo/bin/python $P simlingo --note "no vLLM support, HF/native" --out $OUT/profile_vla.csv
  step $LOCK $ENVS/envs/claspr-epona/bin/python $P epona --note "no vLLM support, HF/native" --out $OUT/profile_vla.csv
  step $LOCK $ENVS/envs/alpamayo/bin/python $P alpamayo15 --note "no vLLM support, HF/native" --out $OUT/profile_vla.csv ;;   # needs gated nvidia/Cosmos-Reason2-8B access
*) echo "usage: $0 screen|profile|profile_novllm|build" >&2; exit 2 ;;
esac
