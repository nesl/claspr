#!/usr/bin/env bash
# A6000 tier of the VLM ablation: one command, resumable, takes the A6000 lock per cell at priority 7.
#   bash analysis/vlm_ablation/run_a6000.sh [queue_file]
# Run from the repo root. Results: results/vlm_ablation_raw/a6000_edge ; then
#   python -m analysis.vlm_ablation.report   (tables + Pareto plots)
set -u
cd "$(dirname "$0")/../.."
Q=${1:-analysis/vlm_ablation/queue_a6000.txt}
PY=${PY:-$HOME/miniconda3/envs/claspr-vlm/bin/python}
OUT=${OUT:-$PWD/results/vlm_ablation_raw/a6000_edge}
FR=/mnt/ssd/claspr/vlm_root/frames            # symlinks: cloud, device (SB screen2 dumps); ../vlm_frames = SC/SA sets
STOP_EPOCH=${STOP_EPOCH:-$(date -d '2026-12-17 07:30' +%s)}   # stop starting cells at 07:30 12-17
mkdir -p "$OUT"
grep -v '^#' "$Q" | while IFS= read -r cell; do
  [ -z "$cell" ] && continue
  [ "$(date +%s)" -ge "$STOP_EPOCH" ] && { echo "past stop time, not starting $cell"; continue; }
  fmt=$(echo "$cell" | cut -d'|' -f2)
  case $fmt in sc_*) man=sc;; sa_*) man=sa;; *) man=sb;; esac
  for try in 1 2 3; do
  PYTHONNOUSERSITE=1 HF_HOME=/mnt/ssd/claspr/claspr_hf HF_HUB_OFFLINE=1 \
  python3 -m runners.a6000_sched --prio 7 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    HF_HOME=/mnt/ssd/claspr/claspr_hf HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 QWEN_EAGER=1 CLASPR_QWEN_GPU_MEM=$([ "${cell%%|*}" = qwen25vl_7b ] && echo 0.70 || echo 0.45) \
    "$PY" -m analysis.vlm_ablation.run_cell --cell "$cell" --manifest analysis/vlm_ablation/manifest_$man.json \
      --frames-root "$FR" --out "$OUT" --budget-s 100000 --warmup 5 --tier a6000_edge && break
  echo "cell failed ($try/3): $cell"; [ $try -eq 3 ] && echo "$(date +%H:%M)  [vlm]  DECISION: skip A6000 cell $cell after 3 failures" >> /home/pragya/claspr/docs/internal/overnight_log.md
  done
  sleep 5
done
