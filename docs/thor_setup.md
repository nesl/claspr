# Jetson AGX Thor launch kit (deploy/thor)

## QUICKSTART (run once you have access to the Thor; nothing here has been run on a Thor yet)

```
# 1 flash: pack the 248 profiling frames and copy repo + frames to the Thor (USER@THOR, repo at ~/claspr)
bash deploy/h100/pack_frames.sh ~/claspr_frames_rep1.tgz && rsync -a --exclude results --exclude third_party ./ USER@THOR:claspr/ && rsync -aP ~/claspr_frames_rep1.tgz USER@THOR:
# 2 Thor: persistent NVMe path with >= 80 GB free (never /dev/shm), then check, then everything (preflight env models engines services verify)
export THOR_HOME=/mnt/nvme/claspr_thor; cd ~/claspr; bash deploy/thor/setup.sh --check && bash deploy/thor/setup.sh      # log: $THOR_HOME/logs/setup.log, resumable
# 3 Thor: persistent services (start more on demand: svc.sh list)
bash deploy/thor/svc.sh status; bash deploy/thor/svc.sh stop all
# 4 Thor: offline profiling, the 248-frame protocol (idle GPU, MAXN: sudo nvpmodel -m 0; sudo jetson_clocks)
bash deploy/thor/profile.sh --frames-tgz ~/claspr_frames_rep1.tgz
# 5 flash: fetch results (thor_profiling.csv/md appear in the SD decision table by themselves as placement device_thor)
rsync -a USER@THOR:claspr/results/summaries/thor_profiling.* results/summaries/ && rsync -a USER@THOR:claspr/configs/latency/thor_*_ms.txt configs/latency/
# 6 flash: real-Thor SB device cells (40 mph car, 3 reps, JPEG, time_window_rate), then the summary
bash deploy/thor/sb_device.sh --thor USER@THOR --thor-repo '~/claspr' && python -m deploy.thor.sb_summary --real results/thor_sb --out results/summaries
```
Rehearse any command with `--dry-run` (setup.sh, profile.sh, sb_device.sh, svc.sh) first; on a non-Thor host set `THOR_ALLOW_NON_THOR=1`.

## 1. Prerequisites

* Jetson AGX Thor dev kit on JetPack 7.x (Jetson Linux 38.x, Ubuntu 24.04, CUDA 13, TensorRT 10.x), internet from the Thor (PyPI, PyTorch index, Hugging Face, GitHub), ssh from flash (key based).
* A persistent disk path for `THOR_HOME` with at least 80 GB free: models (about 26 GB of HF weights incl. Qwen 7B), venv with torch + vLLM (10 to 15 GB), engines, frames, logs. `setup.sh` STOPS with a message if the path is tmpfs/ramfs (`/dev/shm`, `/run/user`) or has less than `THOR_MIN_FREE_GB` (80). Lesson from the Orin: tmpfs content was wiped by other users.
* Power mode MAXN: `setup.sh`/`profile.sh` only WARN when it is not (they never change it). Record it; numbers from another mode are not comparable with the Orin MAXN numbers.
* Flash side: conda env `claspr-core` (client, CARLA) as in the Orin runs; CARLA on the 3090 Ti; `deploy/thor/thorlock.sh` takes `/tmp/claspr_thor.lock` on flash.

## 2. Stages (`deploy/thor/setup.sh`)

| stage | what | notes |
|---|---|---|
| preflight | board, L4T/JetPack, CUDA (nvcc), TensorRT, nvpmodel, tegrastats, persistent disk >= 80 GB, network | STOP on a bad disk or (without `THOR_ALLOW_NON_THOR=1`) a non-Thor board |
| env | venv `$THOR_HOME/venv` with `--system-site-packages` (JetPack's TensorRT bindings), torch/torchvision from `THOR_TORCH_INDEX` (default `https://download.pytorch.org/whl/cu130`, UNVERIFIED), `requirements-thor.txt`, `vllm` (`THOR_VLLM_SPEC`) | `THOR_PIP_TARGET=1`: `pip --target $THOR_HOME/pylibs` with the system python (small root disk, as on the Orin). Existing working torch is kept. SimLingo extras (`--with-simlingo`) go to `$THOR_HOME/pylibs_sl` |
| models | `deploy/thor/fetch_models.py` using the pinned manifest `deploy/h100/models.yaml` (sha256 for .pt, pinned HF revisions) into `$THOR_MODELS` / `$HF_HOME` | resumable; refuses RAM filesystems |
| engines | `deploy/thor/build_engine.py`: YOLO11n and YOLO11m, FP16, 640x640 and 544x960 static, built ON the Thor, never copied between devices | sidecar `<engine>.meta.json` records TensorRT, torch, CUDA, GPU, L4T; an engine whose TensorRT version differs from the installed one is rebuilt |
| services | starts `yolo11m_trt960` (`--start a,b`) and waits for ready | |
| verify | 20 synthetic frames with JPEG framing through the service (under the Thor lock) | |

Flags: `--stage a,b`, `--check` (read-only status per stage), `--dry-run` (print every command), `--force` (ignore `.done` markers), `--models`, `--with-simlingo`, `--start`. State markers `$THOR_HOME/.done/<stage>`, log `$THOR_HOME/logs/setup.log`. Engine names: `yolo11{n,m}_fp16_thor.engine` (640) and `..._fp16_thor_960.engine` (544x960, canonical like the Orin).

## 3. Services and ports (`deploy/thor/svc.sh`, run ON the Thor)

Persistent, one connection at a time, JPEG-capable wire protocol (the client picks `framing='jpeg'` in `runners.framing.pack`; the server decodes both). Implementation: `deploy/thor/service.py` = `runners/orin/service.py` with the Thor backends of `deploy/thor/backends.py` (patches `make_backend`; nothing copied). A supervisor loop restarts a crashed service; per connection a dir `state/<rung>/run_NNNN/` with `server_frames.csv`, `server_meta.json`, `server.tegra`; `current_run`/`ready` files as on the Orin.

| rung | port | runtime |
|---|---|---|
| yolo11n_trt960, yolo11m_trt960 | 10600, 10601 | TensorRT FP16 544x960 |
| yolo11m_trt, yolo11n_trt | 10602, 10603 | TensorRT FP16 640 |
| yoloworld_x | 10604 | yolov8x-worldv2, torch |
| gdino_tiny, gdino_base | 10605, 10606 | HF transformers, fp32 |
| qwen3b_decision, qwen7b_decision | 10607, 10608 | vLLM, bf16, decision mode (`CLASPR_QWEN_GPU_MEM` 0.25 / 0.35 of the 128 GB unified memory) |
| simlingo_action | 10609 | merged LoRA + sdpa, bf16, persistent worker fed with saved model inputs (`THOR_SL_*`; no image preprocessing, as in the Orin bench). The dumps `step60/120/180.pt` exist on flash at `/home/pragya/claspr-wt/sl/results/sl/dump/`: copy to `$THOR_HOME/sl_dumps/`. Not exercised anywhere yet. |
| yolo11m_pt16/pt32 | 10610, 10611 | PyTorch, no engine needed (smoke tests, fallback) |

Ports 10500/10510/10512 (Orin) are never used. `bash deploy/thor/svc.sh start|stop|status|wait|list`; `--dry-run` as first argument prints only. Every TIMED run holds `deploy/thor/thorlock.sh <cmd>` (flock `/tmp/claspr_thor.lock`; `THOR_LOCK` overrides), held per run, not while idle.

## 4. How flash connects

LAN, no tunnel needed: `runners.run_experiment --remote-server --server-host THOR --server-port <port> --remote-logs USER@THOR:$THOR_STATE/<rung>` (this is what `sb_device.sh` does). If the Thor is only reachable through a jump host: `ssh -N -L 10601:127.0.0.1:10601 USER@THOR` and `--server-host 127.0.0.1` (adds ssh latency: do not use for timing). Flash and Thor clocks are not synchronised: `deploy/thor/thor_meta.py` adds the `thor` block to `run_meta.json` (power mode, tegrastats of the server run, flash-Thor RTT) and applies `runners.orin.clockfix`.

## 5. Profiling (`deploy/thor/profile.sh`)

Same protocol as the Orin and flash 4c: cloud-none-rep1 + device-none-rep1 frames (124 + 124), accuracy pass over all, latency pass over 200 frames sampled evenly after 10 warm-ups, batch 1, VLM prefill (TTFT) / decode split, one rung at a time under the Thor lock, 10 s idle capture + tegrastats (200 ms) per rung, GPU devfreq clock if a node is found. Default rungs: `yolo11{n,m}_trt`, `yolo11{n,m}_trt960`, `yolo11m_pt16/pt32`, `yoloworld_x`, `gdino_tiny/base`, `qwen3b_decision`, `qwen7b_decision`, `simlingo_action` (`--rungs` to change, e.g. add `qwen3b_grounding`, slow). Outputs: raw in `$THOR_RESULTS/profile_raw/<rung>/`, `results/summaries/thor_profiling.md/.csv` (p50/p90/p95/p99, prefill/decode, torch peak GPU memory, tegrastats RAM delta, power, temps, ratio to flash, detection parity against the flash reference run in `results/summaries/profiling/raw`), `configs/latency/thor_<rung>_ms.txt` (same naming as `orin_*`). Memory: `nvidia-smi` may not report memory on Jetson; use torch peak plus the tegrastats RAM delta (unified memory, includes other processes).

## 6. SB device cells (`deploy/thor/sb_device.sh`, run on flash)

Rungs YOLO11m TRT (960), YOLO-World, GDINO tiny, Qwen2.5-VL-3B decision, Qwen2.5-VL-7B decision; 40 mph car, no network emulation (real LAN), trigger `time_window_rate`, JPEG framing, 3 reps, tier `device_thor_real`, label `device_thor`; CARLA started inside each locked window; service started under the lock per rung, up to 3 attempts per run, >= 60 s yield. Summary: `python -m deploy.thor.sb_summary --real results/thor_sb --out results/summaries [--orin DIR --edge DIR]` writes `thor_sb_device{_runs.csv,.csv,.md}`.

## 7. Expected Thor-specific differences, each with a fallback

All facts below come from the sources list; anything not confirmed there is marked UNVERIFIED.

| topic | expectation | fallback |
|---|---|---|
| JetPack / CUDA | JetPack 7.0 = Jetson Linux 38.2, kernel 6.8, Ubuntu 24.04, CUDA 13, cuDNN 9.12, TensorRT 10.13 [1][2]; later 7.1/7.2 exist (versions UNVERIFIED). Orin was R36.5 / CUDA 12.6 / TRT 10.3. Thor uses the SBSA stack, so SBSA/`cu130` container tags apply [1]. | Everything is logged by preflight; if a version is older/newer only `requirements-thor.txt` pins matter. |
| GPU arch | Blackwell, compute capability sm_110 (build flag `TORCH_CUDA_ARCH_LIST=11.0a` in community vLLM builds [4]). A pip torch built for cu128 fails with "no kernel image" on Thor [3]. | Use a cu130 aarch64 wheel (default index), the NVIDIA PyTorch container `nvcr.io/nvidia/pytorch:25.08-py3` [1], or a source build (community builder [5]). `setup.sh` prints `torch.cuda.get_arch_list()`: sm_110 must be in it. |
| TensorRT | 10.13-class vs 10.3 on the Orin; ultralytics 8.3.253 export (ONNX then TRT) should work but is UNVERIFIED on 10.13; engine files are not portable and the TRT version is recorded in the sidecar. Detections may differ slightly from the Orin (parity table reports it). | `*_pt16` rungs (PyTorch fp16) always work; NGC `nvcr.io/nvidia/tensorrt:25.08-py3` [1] with `trtexec`. FP16 engines only (as decided); no INT8 calibration. |
| torch / vLLM wheels | PyPI/PyTorch aarch64 wheels with CUDA 13 exist for recent torch (2.12/2.13 per a forum reply [6]) but vLLM aarch64+cu130 wheel availability is UNVERIFIED; users report install problems [7]. | NVIDIA vLLM container `nvcr.io/nvidia/vllm:25.09-py3` or later [2] (run `bash deploy/thor/svc.sh` inside it with the repo and `$THOR_HOME` mounted, `--runtime nvidia --network host`), `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor` [8], jetson-containers, or build vLLM from source with `TORCH_CUDA_ARCH_LIST=11.0a` [4]. TensorRT-LLM is NOT supported on Thor per NVIDIA staff [8]; use vLLM or SGLang. The runtime-flag hacks of the Orin (`FLASHINFER_DISABLE_VERSION_CHECK=1`, `mm_processor_cache_gb=0`) are kept in `runners/orin/profile_orin.py:QwenOrin` and may need updating for the installed vLLM. |
| precision | bf16 (as on the Orin) is the baseline for Qwen/SimLingo. Blackwell adds FP8 and NVFP4 (FP4) paths, mainly in the NVIDIA containers with pre-quantised checkpoints [2]. Not used for the comparable rungs. | Stay bf16/fp16; FP8/FP4 runs are optional extra rows, never mixed into the Orin comparison. |
| power modes | Thor has nvpmodel modes incl. MAXN; the mode list and wattages are UNVERIFIED here. | Check `nvpmodel -q`; `sudo nvpmodel -m 0` and `sudo jetson_clocks` are the USER's action (the scripts never use sudo). Record the mode: `profile.sh` writes `power_mode.txt`. |
| memory | 128 GB unified (Orin: 61 GB): vLLM `gpu_memory_utilization` is a fraction of all of it, so defaults are lowered (0.25 / 0.35) and 3B + 7B can co-reside, but a timed run still uses one service. | Set `CLASPR_QWEN_GPU_MEM`; if a vLLM process does not free memory after a crash, see troubleshooting. |
| tegrastats rails | Rail names/units on Thor are UNVERIFIED (Orin: VDD_GPU_SOC, VDD_CPU_CV, VIN_SYS_5V0, no total rail). `deploy/thor/summarize_tegra.py` discovers rails and temperatures (`name@NN.NC`), reports every rail, `power_sum` (sum of all rails) and `power_total` (VDD_IN-type rail if present). It parses the real Orin format (tested on the Orin). | If a total/input rail exists use `power_total`; compare Thor vs Orin only on the same definition: the Orin summary used a 3-rail sum. |
| GPU clock node | devfreq path unknown; `sampler.sh` tries a few globs, otherwise only tegrastats is logged (tegrastats GR3D_FREQ shows the clock). | Edit the globs in `sampler.sh`. |
| docker | Not required by the kit (native venv like the Orin), but no image is ever removed or pruned by the scripts. | |

## 8. Troubleshooting

* `STOP: preflight failed`: read the WARN lines (disk path, board). Nothing is installed before this stage passes.
* torch has no CUDA / "no kernel image": wrong wheel (cu12x), see the arch row; install a cu130 build or use the NGC container.
* `vllm` import/ install fails: use the container fallback; `bash deploy/thor/profile.sh --rungs` without the qwen rungs still gives everything else.
* Engine build fails: `bash deploy/thor/setup.sh --stage engines --force`; check `onnx`/`onnxslim` are installed and TensorRT python matches `dpkg -l | grep tensorrt`; use `yolo11m_pt16` meanwhile.
* Service does not become ready: `tail $THOR_STATE/<rung>/svc.log` (the supervisor appends the exit code and restarts after 2 s); a service waiting in `accept()` is normal; a port in use means an old service: `svc.sh stop <rung>`.
* GPU memory not freed after a vLLM crash: stop the service, `sudo sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` (user action) or lower `CLASPR_QWEN_GPU_MEM` [2].
* Timings look contaminated: another process on the Thor (profile.sh warns when services run); check `tegrastats` and thermal throttling (`gpu_mhz`, `tj_temp_c` in the summary).
* Clocks: never copy engines or trust cross-host timestamps; use the clockfix e2e of `thor_meta.py`.

## 9. Decision-table integration

`configs/tiers.yaml` has `device_thor` and `device_thor_real` (disabled until a host is set). `runners/sd/profile.py` reads `results/summaries/thor_profiling.csv` when it exists; the placement `device_thor` in `configs/scenarios/SD.yaml` (`source: thor`, label `measured_thor`) then gets rows with the `rung_map` there (960 engines are the canonical yolo11m/yolo11n rows). Without the file the placement stays `unavailable` and nothing else changes (tested in `tests/test_thor_kit.py`).

## Sources

1. NVIDIA, JetPack 7.0 / Jetson Linux 38.2 announcement (versions, SBSA, containers): https://forums.developer.nvidia.com/t/jetpack-7-0-jetson-linux-38-2-for-nvidia-jetson-thor-is-now-live/343128
2. NVIDIA, vLLM container for Jetson AGX Thor (`nvcr.io/nvidia/vllm:25.09-py3`, FP8/NVFP4, caveats): https://forums.developer.nvidia.com/t/announcing-new-vllm-container-3-5x-increase-in-gen-ai-performance-in-just-5-weeks-of-jetson-agx-thor-launch/346634
3. pip PyTorch cu128 "no kernel image" on Thor vs the NVIDIA container: https://forums.developer.nvidia.com/t/jetson-agx-thor-official-pytorch-25-08-container-works-for-conv2d-and-resnet18-but-pip-installed-pytorch-2-12-0-dev-cu128-fails-with-no-kernel-im/364270
4. Community vLLM build on Thor (`TORCH_CUDA_ARCH_LIST=11.0a`): https://forums.developer.nvidia.com/t/jetson-agx-thor-cuda13-vllm0-11-0/350739 and https://forums.developer.nvidia.com/t/install-vllm-in-thor-failed/344318
5. Community PyTorch builder for Orin/Thor (JetPack 7.0, CUDA 13.0.48, TensorRT 10.13.3.9 tested): https://github.com/wzqvip/jetson-pytorch-builder
6. PyTorch install on Thor (forum replies: cu13 aarch64 wheels, torch 2.12/2.13): https://forums.developer.nvidia.com/t/how-to-install-pytorch-in-thor/344438
7. Missing framework support / install problems on Thor: https://forums.developer.nvidia.com/t/missing-deep-learning-framework-support-for-thor/347127
8. TensorRT-LLM not supported on Thor; Thor vLLM image `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor`: https://forums.developer.nvidia.com/t/tensorrt-llm/348631 and https://forums.developer.nvidia.com/t/can-not-run-qwen3-vl-8b-instruct-fp8-on-jetson-agx-thor-using-vllm/366086
9. TensorRT Edge-LLM support matrix (Thor: JetPack 7.0/7.1/7.2, CUDA 13, SM110): https://nvidia.github.io/TensorRT-Edge-LLM/0.11.0/user_guide/getting_started/support-matrix.html
10. In-repo: docs/orin_bringup.md, results/summaries/orin_report.md, configs/latency/PROVENANCE.md, deploy/h100/.

Unverified at writing time (no Thor access, web facts are forum-level): the cu130 index URL for torch, vLLM aarch64/cu130 wheels, ultralytics TensorRT export on TensorRT 10.13, nvpmodel mode list, tegrastats rail names, GPU devfreq path, behaviour of `vllm` with Qwen2.5-VL on sm_110.
