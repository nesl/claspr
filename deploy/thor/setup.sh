#!/usr/bin/env bash
# One-command setup of the CLASPR device tier on a Jetson AGX Thor (JetPack 7 / CUDA 13 / Blackwell). Modelled on
# docs/orin_bringup.md and deploy/h100/setup.sh. Idempotent and resumable: finished stages leave $THOR_HOME/.done/<stage>
# and log to $THOR_HOME/logs/setup.log; every stage also re-checks its own result before doing work.
#
#   bash deploy/thor/setup.sh                     all stages: preflight env models engines services verify
#   bash deploy/thor/setup.sh --stage engines     one stage (repeatable via comma list: --stage env,models)
#   bash deploy/thor/setup.sh --check             read-only: report what is done / missing per stage, change nothing
#   bash deploy/thor/setup.sh --dry-run           print every command that would run, change nothing
#   --force            ignore .done markers (re-run the stage; downloads/engines still skip valid files)
#   --models LIST      models stage: names from deploy/h100/models.yaml (default: yolo11n,yolo11m,yolov8x-worldv2,grounding-dino-tiny,
#                      grounding-dino-base,qwen2.5-vl-3b,qwen2.5-vl-7b; add simlingo with --with-simlingo)
#   --with-simlingo    also fetch SimLingo + install pylibs_sl
#   --start LIST       services stage: rungs to start (default: yolo11m_trt960)
# Environment: THOR_HOME (default ~/claspr_thor; MUST be persistent disk, >= 80 GB free), THOR_PIP_TARGET=1 (pip --target into
# $THOR_HOME/pylibs with the system python: for small root disks), THOR_TORCH_INDEX, THOR_VLLM_SPEC, THOR_ALLOW_NON_THOR=1 (stand-in host).
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CHECK=0; DRY=0; FORCE=0; STAGES_SEL=""; SIMLINGO=0; START="yolo11m_trt960"
MODELS="yolo11n,yolo11m,yolov8x-worldv2,grounding-dino-tiny,grounding-dino-base,qwen2.5-vl-3b,qwen2.5-vl-7b"
while [ $# -gt 0 ]; do case "$1" in
  --check) CHECK=1;; --dry-run) DRY=1;; --force) FORCE=1;;
  --stage|--only) STAGES_SEL="${2:?stage}"; shift;;
  --models) MODELS="${2:?list}"; shift;;
  --with-simlingo) SIMLINGO=1;;
  --start) START="${2:?list}"; shift;;
  -h|--help) sed -n '2,19p' "$0"; exit 0;;
  *) die "unknown argument $1 (see --help)";; esac; shift; done
[ "$SIMLINGO" = 1 ] && MODELS="$MODELS,simlingo"

ALL="preflight env models engines services verify"
[ -n "$STAGES_SEL" ] || STAGES_SEL="${ALL// /,}"
for s in ${STAGES_SEL//,/ }; do case " $ALL " in *" $s "*) ;; *) die "unknown stage $s (one of: $ALL)";; esac; done

RO=$(( CHECK || DRY ))                      # read-only modes
if [ "$RO" = 0 ]; then
  mkdir -p "$THOR_LOGDIR" "$THOR_HOME/.done" 2>/dev/null && exec > >(tee -a "$THOR_LOGDIR/setup.log") 2>&1
  say "=== setup.sh start (log $THOR_LOGDIR/setup.log) args: $*"
else
  say "=== setup.sh $([ $CHECK = 1 ] && echo --check || echo --dry-run): nothing is changed, no log written"
fi
run() { if [ "$RO" = 1 ]; then say "  would run: $*"; else say "  + $*"; "$@"; fi; }
done_marker() { echo "$THOR_HOME/.done/$1"; }
mark() { [ "$RO" = 1 ] || date -Is > "$(done_marker "$1")"; }
skip_done() { [ "$FORCE" = 0 ] && [ -f "$(done_marker "$1")" ] && { say "  [$1] already done ($(cat "$(done_marker "$1")")); --force to redo"; return 0; }; return 1; }
LIB="python3 $THOR_DIR/thor_lib.py"
H100LIB="python3 $CLASPR_ROOT/deploy/h100/h100_lib.py"
command -v python3 >/dev/null || die "python3 missing"

# ------------------------------------------------------------------ preflight
stage_preflight() {
  say "[preflight]"
  local stop=0 info; info=$($LIB platform)
  echo "$info" | sed 's/^/  /'
  local pf; pf() { echo "$info" | python3 -c "import json,sys;d=json.load(sys.stdin);v=d;[v:=(v or {}).get(k) for k in '$1'.split('.')];print('' if v is None else v)"; }
  local board l4t jp trt cuda pm
  board=$(pf board); l4t=$(pf l4t); jp=$(pf jetpack); trt=$(pf tensorrt); cuda=$(pf cuda.release); pm=$(pf power_mode.name)
  say "  board='$board' L4T=$l4t JetPack family=$jp CUDA=$cuda TensorRT=$trt power_mode=$pm"
  if [ "$(pf is_thor)" != "True" ]; then
    if [ "${THOR_ALLOW_NON_THOR:-0}" = 1 ]; then warn "not a Thor (board='$board'): continuing as STAND-IN (THOR_ALLOW_NON_THOR=1); numbers are NOT Thor numbers"
    else warn "this does not look like a Jetson AGX Thor (board='$board'); set THOR_ALLOW_NON_THOR=1 for a dry run on another host"; stop=1; fi
  fi
  [ -n "$l4t" ] && [ "${l4t%%.*}" -ge 38 ] 2>/dev/null || warn "L4T '$l4t' is not R38+ (JetPack 7 expected on Thor)"
  [ -n "$cuda" ] || warn "nvcc not found (CUDA toolkit missing from PATH; /usr/local/cuda/bin?)"
  [ -n "$trt" ] || warn "TensorRT version not found (dpkg tensorrt / python tensorrt)"
  case "$pm" in MAXN*) say "  power mode MAXN: ok";; "") warn "power mode unknown (nvpmodel -q failed): record it by hand";;
    *) warn "power mode is '$pm', not MAXN: latency/power numbers will not be comparable (sudo nvpmodel -m 0 && sudo jetson_clocks; NOT done by this script)";; esac
  command -v tegrastats >/dev/null || warn "tegrastats not found (power/temperature logs will be empty)"
  # persistent disk: never tmpfs, >= THOR_MIN_FREE_GB free
  local msg; if msg=$($LIB disk "$THOR_HOME" "$THOR_MIN_FREE_GB"); then say "  disk ok: $msg"; else warn "$msg"; stop=1; fi
  say "  RAM: $(free -g | awk '/Mem:/{print $2}') GB total, root fs: $(df -h / | awk 'NR==2{print $4" free"}')"
  command -v git >/dev/null || warn "git missing"
  for u in https://huggingface.co https://pypi.org https://download.pytorch.org https://github.com; do
    curl -sSI -m 10 -o /dev/null "$u" 2>/dev/null && say "  net ok   $u" || warn "no network to $u"; done
  if [ "$stop" = 1 ]; then
    if [ "$RO" = 1 ]; then warn "WOULD STOP: preflight problem(s) above"; else die "STOP: preflight failed (see WARN lines above). Nothing was installed."; fi
  else say "  preflight OK"; mark preflight; fi
}

# ------------------------------------------------------------------ env
pipx() { # pip wrapper: venv python, or system python with --target (THOR_PIP_TARGET=1: small root disk)
  if [ "${THOR_PIP_TARGET:-0}" = 1 ]; then run python3 -m pip install --no-cache-dir --target "$THOR_HOME/pylibs" "$@"
  else run "$THOR_PY" -m pip install --no-cache-dir "$@"; fi
}
stage_env() {
  say "[env] venv $THOR_VENV (system site packages: JetPack TensorRT bindings)  pip-target=${THOR_PIP_TARGET:-0}"
  skip_done env && return
  if [ "${THOR_PIP_TARGET:-0}" = 1 ]; then run mkdir -p "$THOR_HOME/pylibs"
  elif [ ! -x "$THOR_PY" ]; then run python3 -m venv --system-site-packages "$THOR_VENV"; fi
  local py=$THOR_PY; [ "${THOR_PIP_TARGET:-0}" = 1 ] && py=python3
  # torch: must be a CUDA 13 aarch64 build with sm_110 kernels. Skip when the interpreter already has a working one.
  if [ "$RO" = 0 ] && PYTHONPATH="$THOR_PYPATH" "$py" -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    say "  torch with CUDA already present: $(PYTHONPATH="$THOR_PYPATH" "$py" -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())')"
  else
    say "  torch: installing from ${THOR_TORCH_INDEX:-https://download.pytorch.org/whl/cu130} (UNVERIFIED index; see docs/thor_setup.md fallbacks: NGC / jetson-containers / build from source)"
    pipx torch torchvision --index-url "${THOR_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}" || warn "torch install failed: use the fallbacks in docs/thor_setup.md section 7"
  fi
  pipx -r "$THOR_DIR/requirements-thor.txt" || warn "requirements-thor.txt install had errors"
  pipx ${THOR_VLLM_SPEC:-vllm} || warn "vllm install failed (no aarch64/CUDA 13 wheel?): Qwen rungs need the container fallback, docs/thor_setup.md section 7"
  [ "$SIMLINGO" = 1 ] && run python3 -m pip install --no-cache-dir --no-deps --target "$THOR_HOME/pylibs_sl" -r "$THOR_DIR/requirements-thor-sl.txt"
  [ "$RO" = 1 ] || { PYTHONPATH="$THOR_PYPATH" "$py" - <<'PY' || warn "sanity check failed"
import torch, tensorrt, ultralytics
print("  torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(), "arch", torch.cuda.get_arch_list())
print("  tensorrt", tensorrt.__version__, "ultralytics", ultralytics.__version__)
PY
  mark env; }
}

# ------------------------------------------------------------------ models
stage_models() {
  say "[models] weights $THOR_MODELS  HF cache $HF_HOME  (persistent disk, never /dev/shm)"
  skip_done models && return
  run mkdir -p "$THOR_MODELS" "$HF_HOME"
  if [ "$RO" = 1 ]; then
    $H100LIB models --names "$MODELS" | awk -F'\t' '{printf "  would fetch %-22s %-4s ~%d MB\n",$1,$2,$4}'
    return
  fi
  local py=$THOR_PY; [ "${THOR_PIP_TARGET:-0}" = 1 ] && py=python3
  PYTHONPATH="$THOR_PYPATH" "$py" "$THOR_DIR/fetch_models.py" --names "$MODELS" --models-dir "$THOR_MODELS" --hf-home "$HF_HOME" && mark models || warn "model fetch incomplete: re-run (resumable)"
}

# ------------------------------------------------------------------ engines
stage_engines() {
  say "[engines] FP16 TensorRT engines are built ON this Thor (never copied): yolo11n, yolo11m at 640 and 544x960"
  local py=$THOR_PY; [ "${THOR_PIP_TARGET:-0}" = 1 ] && py=python3
  for b in yolo11n yolo11m; do
    if [ "$RO" = 1 ]; then
      for f in "$THOR_MODELS/${b}_fp16_thor.engine" "$THOR_MODELS/${b}_fp16_thor_960.engine"; do
        [ -f "$f.meta.json" ] && say "  have $(basename "$f") (tensorrt $(python3 -c "import json;print(json.load(open('$f.meta.json')).get('tensorrt'))"))" || say "  would build $(basename "$f")"; done
    else
      ( cd "$CLASPR_ROOT" && PYTHONPATH="$THOR_PYPATH" "$py" -m deploy.thor.build_engine "$b" --models "$THOR_MODELS" ) || warn "engine build failed for $b (check CUDA 13 / TensorRT ONNX parser; servers can use *_pt16 rungs)"
    fi
  done
  [ "$RO" = 1 ] || mark engines
}

# ------------------------------------------------------------------ services
stage_services() {
  say "[services] start: $START (others on demand: bash deploy/thor/svc.sh list)"
  for r in ${START//,/ }; do
    if [ "$RO" = 1 ]; then bash "$THOR_DIR/svc.sh" --dry-run start "$r"; else bash "$THOR_DIR/svc.sh" start "$r" --warmup 10 && bash "$THOR_DIR/svc.sh" wait "$r" 900; fi
  done
  [ "$RO" = 1 ] || mark services
}

# ------------------------------------------------------------------ verify
stage_verify() {
  say "[verify] 20 synthetic frames, JPEG framing, against the first started service"
  local r=${START%%,*} port; port=$(awk -v r="$r" '$1==r{print $2}' <<<"$(bash "$THOR_DIR/svc.sh" list)")
  if [ "$RO" = 1 ]; then say "  would run: CLASPR_FRAMING=jpeg python3 deploy/h100/h100_client.py bench --port $port --n 20"; return; fi
  [ -e "$THOR_STATE/$r/ready" ] || die "service $r not ready (stage services)"
  local py=$THOR_PY; [ "${THOR_PIP_TARGET:-0}" = 1 ] && py=python3
  bash "$THOR_DIR/thorlock.sh" env CLASPR_FRAMING=jpeg PYTHONPATH="$THOR_PYPATH" "$py" "$CLASPR_ROOT/deploy/h100/h100_client.py" bench --host 127.0.0.1 --port "$port" --n 20 \
    && { say "VERIFY OK"; mark verify; } || die "verify failed; see $THOR_STATE/$r/svc.log"
  bash "$THOR_DIR/svc.sh" status
}

for s in ${STAGES_SEL//,/ }; do
  [ "$CHECK" = 1 ] && say "--check [$s]: $([ -f "$(done_marker "$s")" ] && echo "done $(cat "$(done_marker "$s")")" || echo "not done")"
  "stage_$s"
done
say "=== setup.sh done. Next: bash deploy/thor/profile.sh   and   bash deploy/thor/sb_device.sh (see docs/thor_setup.md)"
