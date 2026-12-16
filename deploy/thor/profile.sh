#!/usr/bin/env bash
# Offline rung profiling on the Thor: the 248-frame protocol of the Orin / flash (analysis/profiling/run_profile.py, batch 1,
# 10 warm-up calls, 200 latency frames sampled evenly over cloud-none-rep1 + device-none-rep1) with tegrastats power/temperature
# and GPU memory, then analysis.profiling.analyze and deploy/thor/make_summary.py.
#   bash deploy/thor/profile.sh [--rungs a,b,c] [--lat-n 200] [--max-frames N] [--frames-tgz ~/claspr_frames_rep1.tgz]
#                               [--dry-run] [--force] [--skip-analysis] [--out-dir DIR] [--tegrastats CMD] [--summary-out DIR] [--latency-dir DIR]
# Frames: made on flash by deploy/h100/pack_frames.sh (same two runs), rsynced here, unpacked into $THOR_FRAMES.
# Each rung runs under deploy/thor/thorlock.sh, one at a time, resumable (a rung with raw/<rung>/all_<rung>.json is skipped; --force redoes).
# Outputs: $THOR_RESULTS/profile_raw/<rung>/{all_<rung>.csv,json,idle*.,load*.,power_mode.txt,*_summary.json};
#          results/summaries/thor_profiling.{md,csv}; configs/latency/thor_<rung>_ms.txt (in the repo checkout, commit them from flash).
# Stop services first (svc.sh stop all): a running model server shares the GPU/unified memory and would contaminate the numbers.
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
RUNGS="yolo11n_trt,yolo11m_trt,yolo11n_trt960,yolo11m_trt960,yolo11m_pt16,yolo11m_pt32,yoloworld_x,gdino_tiny,gdino_base,qwen3b_decision,qwen7b_decision,simlingo_action"
LATN=200; MAXF=0; TGZ="$HOME/claspr_frames_rep1.tgz"; DRY=0; FORCE=0; ANALYSIS=1; WARM=10
OUTD="$THOR_RESULTS/profile_raw"; TEGRA=tegrastats; SUMOUT="$CLASPR_ROOT/results/summaries"; LATDIR="$CLASPR_ROOT/configs/latency"
while [ $# -gt 0 ]; do case "$1" in
  --rungs) RUNGS="$2"; shift;; --lat-n) LATN="$2"; shift;; --max-frames) MAXF="$2"; shift;; --frames-tgz) TGZ="$2"; shift;;
  --dry-run) DRY=1;; --force) FORCE=1;; --skip-analysis) ANALYSIS=0;; --out-dir) OUTD="$2"; shift;; --tegrastats) TEGRA="$2"; shift;;
  --warmup) WARM="$2"; shift;; --summary-out) SUMOUT="$2"; shift;; --latency-dir) LATDIR="$2"; shift;; -h|--help) sed -n '2,15p' "$0"; exit 0;; *) die "unknown $1";; esac; shift; done
export TEGRASTATS="$TEGRA"
run() { if [ "$DRY" = 1 ]; then say "  would run: $*"; else "$@"; fi; }
[ "$DRY" = 1 ] || { mkdir -p "$THOR_LOGDIR"; exec > >(tee -a "$THOR_LOGDIR/profile.log") 2>&1; }

CLOUD="$THOR_FRAMES/SB_cloud_a6000_yolo11x_40mph_car_none_rep1_screen2"
DEVICE="$THOR_FRAMES/SB_device_emul_yolo11m_40mph_car_none_rep1_screen2"
if [ ! -d "$CLOUD" ] || [ ! -d "$DEVICE" ]; then
  [ "$DRY" = 1 ] && say "frames missing: would unpack $TGZ into $THOR_FRAMES" || {
    [ -f "$TGZ" ] || die "frames missing and $TGZ not found: on flash run deploy/h100/pack_frames.sh, rsync it here"
    mkdir -p "$THOR_FRAMES" && tar xzf "$TGZ" -C "$THOR_FRAMES"; }
fi
PM=$(nvpmodel -q 2>/dev/null | tr '\n' ' ')
case "$PM" in *MAXN*) ;; *) warn "power mode is '${PM:-unknown}', not MAXN: results are NOT comparable with the Orin MAXN numbers";; esac
if [ -n "$(bash "$THOR_DIR/svc.sh" status 2>/dev/null | awk 'NR>1 && $4=="yes"')" ]; then warn "persistent services are running: stop them (svc.sh stop all) for clean numbers"; fi

PY="$THOR_PY"; [ "${THOR_PIP_TARGET:-0}" = 1 ] && PY=python3
run mkdir -p "$OUTD"
for r in ${RUNGS//,/ }; do
  O="$OUTD/$r"
  if [ "$FORCE" = 0 ] && [ -f "$O/all_$r.json" ]; then say "$r already profiled ($O); --force to redo"; continue; fi
  ENVV=("PYTHONPATH=$THOR_PYPATH"); case "$r" in
    qwen*) ENVV+=(VLLM_ENABLE_V1_MULTIPROCESSING=0 FLASHINFER_DISABLE_VERSION_CHECK=1 "QWEN_EAGER=${QWEN_EAGER:-0}");;
    simlingo*) ENVV=("PYTHONPATH=$THOR_PYPATH${THOR_SL_PYLIBS:+:$THOR_SL_PYLIBS}" "THOR_SL_DIR=${THOR_SL_DIR:-$CLASPR_ROOT/third_party/simlingo}"
        "THOR_SL_CKPT=${THOR_SL_CKPT:-$THOR_MODELS/simlingo_hf/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt}"
        "THOR_SL_CFG=${THOR_SL_CFG:-$THOR_MODELS/simlingo_hf/simlingo/.hydra/config.yaml}"
        "THOR_SL_DUMPS=${THOR_SL_DUMPS:-$THOR_HOME/sl_dumps/step60.pt $THOR_HOME/sl_dumps/step120.pt $THOR_HOME/sl_dumps/step180.pt}");;
  esac
  say "=== $r  (lat-n $LATN, power mode: ${PM:-?})"
  if [ "$DRY" = 1 ]; then
    say "  would run (under $THOR_DIR/thorlock.sh): idle sampler 10 s; load sampler; env ${ENVV[*]} $PY -m deploy.thor.profile_thor --model $r --runs cloud=$CLOUD device=$DEVICE --out $O --lat-n $LATN --warmup $WARM --max-frames $MAXF; summarize_tegra"
    continue
  fi
  mkdir -p "$O"; cd "$CLASPR_ROOT"
  { echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "power_mode: $PM"; nvpmodel -q 2>&1; jetson_clocks --show 2>&1 | head -20 || true
    cat /etc/nv_tegra_release 2>/dev/null; } > "$O/power_mode.txt"
  python3 "$THOR_DIR/thor_lib.py" platform > "$O/platform.json" 2>/dev/null || true
  bash "$THOR_DIR/thorlock.sh" bash -c '
    O=$1; D=$2; shift 2
    bash "$D/sampler.sh" "$O/idle" & SP=$!; sleep 10; kill $SP; sleep 0.5; pkill -f "[t]egrastats --interval 200 --logfile $O/" 2>/dev/null
    bash "$D/sampler.sh" "$O/load" & SP=$!
    "$@" > "$O/stdout.log" 2>&1; RC=$?
    kill $SP; sleep 0.5; pkill -f "[t]egrastats --interval 200 --logfile $O/" 2>/dev/null; echo $RC > "$O/rc"
  ' _ "$O" "$THOR_DIR" env "${ENVV[@]}" "$PY" -m deploy.thor.profile_thor --model "$r" --runs "cloud=$CLOUD" "device=$DEVICE" --out "$O" --lat-n "$LATN" --warmup "$WARM" --max-frames "$MAXF"
  "$PY" -m deploy.thor.summarize_tegra "$O/idle" > "$O/idle_summary.json" 2>/dev/null
  "$PY" -m deploy.thor.summarize_tegra "$O/load" > "$O/load_summary.json" 2>/dev/null
  say "$r rc=$(cat "$O/rc" 2>/dev/null) (details: $O/stdout.log)"
  sleep 5   # let clocks/temps settle between rungs
done

if [ "$ANALYSIS" = 1 ]; then
  say "analysis (CPU) and summary"
  if [ "$DRY" = 1 ]; then
    say "  would run: analyze --raw (merged raw dir) --gt-map cloud=$CLOUD/gt_frames.csv device=$DEVICE/gt_frames.csv; deploy.thor.make_summary --raw $OUTD"
  else
    AN="$THOR_RESULTS/profile_analysis"; mkdir -p "$AN/raw"
    for r in ${RUNGS//,/ }; do cp "$OUTD/$r"/all_$r.csv "$OUTD/$r"/all_$r.json "$AN/raw/" 2>/dev/null; done
    ( cd "$CLASPR_ROOT" && PYTHONPATH="$THOR_PYPATH" "$PY" -m analysis.profiling.analyze --raw "$AN/raw" --gt-map "cloud=$CLOUD/gt_frames.csv" "device=$DEVICE/gt_frames.csv" --out "$AN" ) 2>&1 | tail -3
    ( cd "$CLASPR_ROOT" && PYTHONPATH="$THOR_PYPATH" "$PY" -m deploy.thor.make_summary --raw "$OUTD" --analysis "$AN" --out "$SUMOUT" --latency-dir "$LATDIR" --flash-rungs "$CLASPR_ROOT/results/summaries/profiling_rungs.csv" )
  fi
fi
say "profile.sh done"
