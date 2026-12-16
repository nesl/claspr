#!/usr/bin/env bash
# OPTIONAL AlpaSim preflight (run ON the H100): checks only, installs nothing. Prints GO / NO-GO with reasons.
# Requirements (results/summaries/t6_feasibility_notes.md, NVlabs/alpasim docs/ONBOARDING.md): NVIDIA driver R580+ (CUDA 12.8+),
# Docker + Compose + NVIDIA Container Toolkit, uv >= 0.9.17, Rust toolchain, a GPU with enough VRAM (renderer docs: 48 GB; 96 GB with
# the larger policy), disk (not stated upstream: this script wants >= 150 GB free as a planning figure, it is not an upstream number),
# access to the gated HF dataset nvidia/PhysicalAI-Autonomous-Vehicles-NuRec.
#   bash deploy/h100/alpasim_preflight.sh [--dir PATH]
set -uo pipefail
DIR="${HOME}"; [ "${1:-}" = "--dir" ] && DIR="${2:-$HOME}"
no=(); warnings=()
chk() { printf '  %-34s %s\n' "$1" "$2"; }
echo "AlpaSim preflight ($(hostname), $(date -Is))"
if command -v nvidia-smi >/dev/null; then
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); major=${drv%%.*}
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
  chk "driver" "$drv (CUDA $cuda)"
  [ "$major" -ge 580 ] 2>/dev/null || no+=("driver $drv < R580")
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
  mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  chk "GPU" "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), compute cap ${cc:-?}, ${mem} MiB"
  [ "${mem%%.*}" -ge 46000 ] 2>/dev/null || no+=("GPU memory ${mem} MiB < 48 GB (renderer)")
  case "${cc:-0}" in 8.*|9.*|1[0-9].*) ;; *) warnings+=("compute capability ${cc:-unknown}: Ampere or newer expected");; esac
else no+=("nvidia-smi not found"); fi
if command -v docker >/dev/null; then
  chk "docker" "$(docker --version 2>&1)"
  docker compose version >/dev/null 2>&1 && chk "docker compose" "$(docker compose version --short 2>&1)" || no+=("docker compose plugin missing")
  if docker info 2>/dev/null | grep -qi "runtimes.*nvidia" || command -v nvidia-ctk >/dev/null; then chk "nvidia-container-toolkit" "present"; else no+=("NVIDIA Container Toolkit not found"); fi
else no+=("docker not installed"); fi
command -v uv >/dev/null && chk "uv" "$(uv --version)" || warnings+=("uv not installed (needs >= 0.9.17)")
command -v cargo >/dev/null && chk "rust" "$(cargo --version)" || warnings+=("Rust toolchain not installed")
free=$(df -Pk "$DIR" | awk 'NR==2{print int($4/1048576)}'); chk "disk free at $DIR" "${free} GB"
[ "$free" -ge 150 ] || no+=("free disk ${free} GB < 150 GB planning figure")
[ -n "${HF_TOKEN:-}" ] && chk "HF_TOKEN" "set (gated NuRec dataset still needs an approved access request)" || warnings+=("HF_TOKEN not set (gated dataset)")
echo
for w in "${warnings[@]}"; do echo "  warn: $w"; done
if [ ${#no[@]} -eq 0 ]; then echo "ALPASIM: GO (prerequisites present; nothing was installed)"; exit 0; fi
for r in "${no[@]}"; do echo "  blocker: $r"; done
echo "ALPASIM: NO-GO"; exit 1
