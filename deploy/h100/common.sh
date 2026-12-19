# Shared settings for deploy/h100 scripts (source, do not execute).
# shellcheck shell=bash
H100_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLASPR_ROOT="${CLASPR_ROOT:-$(cd "$H100_DIR/../.." && pwd)}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CLASPR_MODELS="${CLASPR_MODELS:-$HOME/claspr_models}"
export HF_HOME="${HF_HOME:-$HOME/claspr_hf}"
CLASPR_REPO_URL="${CLASPR_REPO_URL:-}"    # only for the log line: the checkout is cloned by hand (see docs/h100_setup.md)
CLASPR_STATE="${CLASPR_STATE:-$HOME/.claspr_h100}"   # pid files, server logs, run dirs
H100_LOG="${H100_LOG:-$HOME/claspr_setup.log}"
# GPU numbering follows nvidia-smi (PCI bus order) everywhere
export CUDA_DEVICE_ORDER=PCI_BUS_ID

envpy() { echo "$CONDA_ROOT/envs/$1/bin/python"; }
say()  { printf '%s  %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '%s  WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '%s  ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }
