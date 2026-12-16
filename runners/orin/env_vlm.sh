# Orin env for the VLM ablation (own dirs under ~/claspr_vlm; other users' venv and pylibs used read-only).
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/claspr_vlm/repo:$HOME/claspr/pylibs:/usr/lib/python3.10/dist-packages
export HF_HOME=/dev/shm/claspr_vlm/hf
export HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 FLASHINFER_DISABLE_VERSION_CHECK=1
export CLASPR_PY=$HOME/orin3_vllm_venv/bin/python
