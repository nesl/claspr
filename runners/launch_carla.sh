#!/usr/bin/env bash
# Start the CARLA 0.9.15 server headless on one GPU. Usage: launch_carla.sh [rpc_port] [gpu_index]
# Quality level and resolution follow configs/carla/epic_headless.yaml (Ch3 run_simulator.sh flags).
set -euo pipefail
PORT="${1:-2100}"
GPU="${2:-0}"
NAME="claspr-carla-${PORT}"
IMAGE="${CARLA_IMAGE:-carlasim/carla:0.9.15}"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --rm --name "$NAME" --gpus "\"device=${GPU}\"" --net=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all -e SDL_VIDEODRIVER=offscreen \
  "$IMAGE" /bin/bash ./CarlaUE4.sh -RenderOffScreen -carla-rpc-port="${PORT}" \
  -quality-level=Epic -ResX=1280 -ResY=720 -benchmark -fps=20 -nosound >/dev/null
echo "$NAME"
