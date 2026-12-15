# Orin environment (sourced on the Orin). Uses the existing venv python read-only plus our own pylibs.
export CLASPR_HOME=$HOME/claspr
export PYTHONPATH=$CLASPR_HOME/repo:$CLASPR_HOME/pylibs
export PYTHONNOUSERSITE=1
export HF_HOME=/dev/shm/claspr/hf        # RAM disk: root fs has <4 GB free
export YOLO_CONFIG_DIR=$CLASPR_HOME/ultra_cfg
export CLASPR_PY=$HOME/orin3_vllm_venv/bin/python
# system TensorRT python bindings (JetPack)
export PYTHONPATH=$PYTHONPATH:/usr/lib/python3.10/dist-packages
