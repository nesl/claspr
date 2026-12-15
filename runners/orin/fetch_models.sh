#!/bin/bash
# Re-create the volatile (tmpfs) files on the Orin: HF weights for Grounding DINO tiny and Qwen2.5-VL-3B. Run on the Orin.
source $HOME/claspr/env.sh
mkdir -p $HF_HOME
$CLASPR_PY - <<'PY'
from huggingface_hub import snapshot_download
for r in ["IDEA-Research/grounding-dino-tiny", "Qwen/Qwen2.5-VL-3B-Instruct"]:
    print(snapshot_download(r))
PY
