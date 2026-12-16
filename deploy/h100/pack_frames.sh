#!/usr/bin/env bash
# Run on flash: tar the two screen2 40 mph car rep1 frame runs used by the 4c offline profiling protocol
# (cloud none rep1 + device none rep1: cap_*.png + gt_frames.csv, ~135 MB compressed). Read-only on the sources.
#   bash deploy/h100/pack_frames.sh [OUT.tgz]
set -euo pipefail
FR="${FRAMES_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)/results/frames}"
RUNS="${FRAMES_RUNS:-SB_cloud_a6000_yolo11x_40mph_car_none_rep1_screen2 SB_device_emul_yolo11m_40mph_car_none_rep1_screen2}"
OUT="${1:-$HOME/claspr_frames_rep1.tgz}"
for r in $RUNS; do [ -d "$FR/$r" ] || { echo "no frames at $FR/$r"; exit 1; }; done
# shellcheck disable=SC2086
tar czf "$OUT" -C "$FR" $RUNS
ls -l "$OUT"; sha256sum "$OUT"
echo "copy:  rsync -avP $OUT USER@H100_HOST:     (profile.sh --frames-tgz expects this file)"
