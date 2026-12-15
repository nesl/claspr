# Jetson AGX Orin bring-up for CLASPR profiling

Host: `nesl@172.17.13.100` (hostname nesl-orin-3), reached with flash's `~/.ssh/id_ed25519` (key authorised by the user; no ssh config entry needed).
The Orin is shared (other studies run there): everything of ours lives under `~/claspr`, nothing outside it was modified, no docker image or container was touched.

## Platform (recorded in every run via `power_mode.txt` and the tegrastats logs)

| item | value |
|---|---|
| board | NVIDIA Jetson AGX Orin Developer Kit, 12 CPU cores, 61 GB unified memory |
| L4T / JetPack | R36 revision 5.0 (nvidia-l4t-core 36.5.0), JetPack 6.2.x; kernel 5.15.185-tegra |
| CUDA | 12.6 (nvcc 12.6.68), driver 540.5.0 |
| TensorRT | 10.3.0.30 (system packages, python bindings in /usr/lib/python3.10/dist-packages) |
| power mode | `nvpmodel -q`: MAXN (id 0), NOT changed. `jetson_clocks --show` needs root: not queried; GPU devfreq min=max=cur=1300.5 MHz and CPU governor schedutil at 2201 MHz were read from sysfs |
| cooling | dev-kit fan (default profile) |

## Storage constraint and layout

The Orin root (`/dev/mmcblk0p1`, 57 GB eMMC) had only 3.6 GB free at the start (2.3 GB at the end); there is no other disk (`lsblk`: only mmcblk0). Policy of this work: stay within about 1 GB on disk.

| what | where | size |
|---|---|---|
| python libs (pip --target, no deps) | `~/claspr/pylibs` (ultralytics 8.3.253, opencv-headless, scipy, matplotlib, pandas, onnx, onnxslim, CLIP fork) and `~/claspr/pylibs_sl` (transformers 4.46.3, peft, timm, hydra, lightning for SimLingo) | 0.55 GB |
| weights `.pt` (copied from flash, small) and TensorRT engines (built on the Orin) | `~/claspr/models` | 0.28 GB |
| profiling frames (248 PNG, cloud-none rep1 + device-none rep1) | `~/claspr/frames/{cloud,device}` | 0.14 GB |
| HF weights (Qwen2.5-VL-3B 7.5 GB, Grounding DINO tiny 0.7 GB) | `/dev/shm/claspr/hf` (RAM tmpfs) | volatile |
| SimLingo checkpoint 2.6 GB + InternVL2-1B 1.8 GB + dumps | `/run/user/1000/claspr_sl` (RAM tmpfs, 6 GB) | volatile |

Caveat found: `/dev/shm/claspr` was cleaned by something else on the Orin several times (the frame copy, then the HF cache, then the SimLingo files disappeared within minutes to an hour). Anything in `/dev/shm` must be re-created before a run: `runners/orin/fetch_models.sh` does that (HF download needs internet, which works from the Orin). Frames moved to disk for this reason.

No jetson-containers image was pulled (a single image is 5 to 10 GB, not possible with 3 GB free). Instead the already installed, unmodified venv of another study on the Orin (`~/orin3_vllm_venv`: python 3.10, torch 2.11.0+cu126 with CUDA working, torchvision 0.26, transformers 5.20.2, vLLM 0.20.0) is used read-only as the interpreter; our packages are put in front of it with `PYTHONPATH` (see `runners/orin/env.sh`). The system `~/.local` torch is broken (missing libcusparseLt) and is not used (`PYTHONNOUSERSITE=1`).

## Reproduce

```
# on flash (repo root of the worktree)
rsync -a runners analysis nesl@172.17.13.100:claspr/repo/
scp runners/orin/env.sh nesl@172.17.13.100:claspr/env.sh
# frames: rsync results/frames/SB_cloud_a6000_yolo11x_40mph_car_none_rep1_screen2/ -> ~/claspr/frames/cloud/ ; ...device_emul..._rep1_screen2 -> ~/claspr/frames/device/
# on the Orin
cd ~/claspr/repo
python -m runners.orin.build_engine yolo11n ; python -m runners.orin.build_engine yolo11m     # ~5 and ~9 min, FP16, 640, workspace 2 GB
bash runners/orin/run_one.sh yolo11m_trt        # also yolo11n_trt, *_pt16, *_pt32, yoloworld_x, gdino_tiny
QWEN_EAGER=0 bash runners/orin/run_one.sh qwen3b_decision --warmup 5
QWEN_EAGER=0 bash runners/orin/run_one.sh qwen3b_grounding --warmup 3 --stride 2 --lat-n 200   # 125 samples, about 45 min
bash runners/orin/sl_run.sh base ; bash runners/orin/sl_run.sh merge_sdpa
# back on flash
rsync -a nesl@172.17.13.100:claspr/results/ results/orin_raw/ ; python -m analysis.profiling.analyze ... ; python -m runners.orin.make_summary
```

`run_one.sh` runs `runners/orin/profile_orin.py` (a wrapper around `analysis/profiling/run_profile.py`; it only adds the TensorRT/fp16 YOLO backends and a vLLM-0.20 constructor for Qwen) with tegrastats (200 ms) and the GPU devfreq clock sampled during the run, plus a 10 s idle capture before it.

## Runtimes per rung

| rung | runtime | precision |
|---|---|---|
| YOLO11n / YOLO11m TRT | ultralytics `.engine` (TensorRT 10.3), engine built by `build_engine.py` on the Orin | FP16, static 640x640 (letterboxed), batch 1 |
| YOLO11n / YOLO11m PyTorch | torch 2.11, ultralytics predict, rect 640 | fp16 (`half=True`) and fp32 |
| YOLO-World | yolov8x-worldv2 (the x model fits and runs), PyTorch, classes set to the 5 SB classes | fp32 |
| Grounding DINO tiny | HF transformers 5.20.2, `IDEA-Research/grounding-dino-tiny` | fp32 |
| Qwen2.5-VL-3B | vLLM 0.20.0 in-process (same prompts/parsing as `runners/fm/backends.py`), max_pixels 800*600, max_model_len 4096, gpu_memory_utilization 0.30 | bf16, no quantisation |
| SimLingo action-only | HF transformers 4.46.3 + torch 2.11, `runners/orin/simlingo_bench.py` (same model, weights, `SL_LANG=0`, `SL_COT=0`), saved real DrivingInputs | bf16; variants eager/LoRA unmerged and merged LoRA + sdpa (no torch.compile) |

## Problems and fixes

1. ssh: key was not authorised at first (`Permission denied (publickey,password)`); fixed by the user.
2. Disk: see above. Everything big is in tmpfs; engines and libs on disk.
3. ultralytics auto-install would `pip install` into the other study's venv: disabled with `YOLO_AUTOINSTALL=False`; extra packages were installed with `pip --target` into our own directory.
4. vLLM 0.20 aborts with `flashinfer-cubin version (0.6.13) does not match flashinfer (0.6.15.post1)`: bypassed with `FLASHINFER_DISABLE_VERSION_CHECK=1` (set in `env.sh`). `disable_mm_preprocessor_cache` no longer exists: replaced by `mm_processor_cache_gb=0`.
5. YOLO-World needs the `clip` package (ultralytics fork) and downloads the CLIP text encoder (338 MB, lands in the cwd/ultralytics weights path); installed with `--no-deps`.
6. torch >= 2.6 `torch.load` defaults to weights_only: the SimLingo dumps need `weights_only=False` (own files).
7. `nvidia-smi` on Jetson does not report memory: GPU memory is reported as torch peak allocation (PyTorch rungs) and tegrastats RAM used (unified memory, whole system, includes other users' processes: use the delta idle vs load). TensorRT engine memory is not in the torch peak (about 20 MB shown is only the torch context).
8. `jetson_clocks --show` and `sudo` need a password: not used.

## Notes on comparability with flash

* Same frames, same prompts, same parse and same measurement points (`run_profile.py`: preprocess / model / postprocess, VLM prefill = TTFT and decode by manual engine stepping, wall_ms for the total).
* ultralytics is 8.3.253 on both; torch is 2.11 (Orin) versus 2.2 (flash); vLLM differs (0.20 on Orin; the flash numbers came from the claspr-vlm env). The Orin YOLO TRT rows use a static 640x640 engine while the flash rows are PyTorch fp32 with rectangular 640x480 inference, so the TRT detections are not bit-identical (parity table in `orin_profiling.md`).
* Power in the tables is the sum of the tegrastats rails VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0 (the dev kit exposes no VDD_IN); it is a module-level estimate, not wall power. Means include the model-load phase of each process (up to 65 s for Qwen), so they understate the steady-state loaded power; the max column and GR3D load are the better steady-state indicators.

## Real Orin as the SB device tier

```
# flash: engine already built on the Orin (build_engine.py yolo11m); copy repo to the Orin (rsync above), then
bash runners/orin/run_real_batch.sh $PWD/results/real_screen      # 35 runs: 40/60 mph car, 20 mph person, none; 40 mph car wifi and 5g; 5 reps each
python -m runners.orin.clockfix results/real_screen/SB/*/          # model-based e2e (clocks of flash and Orin are not synchronised)
python -m runners.orin.sb_summary --real results/real_screen --ref /home/pragya/claspr/results --out results/summaries
```
`runners/orin/run_experiment_orin.py` is `runners/run_experiment.py` with the model server started over ssh on the Orin (`runners/orin/server_orin.py --weights ~/claspr/models/yolo11m_fp16_orin.engine --host 0.0.0.0 --port 10500`, tegrastats logged to `server.tegra` and copied back). It adds to `run_meta.json`: `orin` (L4T/JetPack/CUDA/TensorRT/torch versions, power mode, tegrastats summary of the server process, flash<->Orin ping RTT) and `emulated=false`. Port 10500 is reachable from flash without changes on the Orin. CARLA runs on the 3090 Ti (port 2500). Results and comparison: results/summaries/orin_sb_device.md.

## Persistent Orin services (many consecutive runs; start / stop)

`runners/orin/service.py` keeps one backend loaded and serves one connection at a time, forever: after the brake reply or a client disconnect it goes back to `accept()`. Same wire protocol and per-frame logic as `runners/model_server.py` / `runners/fm/server.py` (13 ms parity sleep, ROI 300-500, conf 0.3, time_window k=2 W=0.5 s), replies additionally carry `detections` (usable as a remote detector). Each connection gets its own dir `~/claspr/state/<backend>/run_NNNN/` (`server_frames.csv`, `server_meta.json`, `server.tegra`); `current_run` always names the dir of the next/running connection (this is what `run_experiment --remote-server --remote-logs USER@HOST:DIR` reads), `ready` exists once the model is warm. A supervisor loop restarts the service after a crash.

On the Orin (`ssh nesl@172.17.13.100`):
```
bash ~/claspr/repo/runners/orin/svc.sh start yolo11m_trt 10500     # TensorRT FP16 YOLO11m (the engine built on the Orin)
bash ~/claspr/repo/runners/orin/svc.sh status
bash ~/claspr/repo/runners/orin/svc.sh stop yolo11m_trt x
```
From flash: `python -m runners.run_experiment ... --remote-server --server-host 172.17.13.100 --server-port 10500 --remote-logs nesl@172.17.13.100:/home/nesl/claspr/state/yolo11m_trt` (then `python -m runners.orin.clockfix RUN_DIR` for the e2e: clocks are not synchronised).
Ports: 10500 YOLO11m TRT service (idle, kept running), 10510 = the cc agent's own `runners/sc/orin_det_server.py` (same engine), 10520 FM rungs of this agent (`runners/orin/fm_batch.sh`, one model block at a time). Rule: never two heavy jobs on the Orin at once; `fm_batch.sh` waits until no connection is established on 10500/10510 before every run (`ss -Htn state established`). Backends available to `service.py`: yolo11m_trt, yolo11n_trt, yolo11m_pt16, yoloworld_x, gdino_tiny, qwen3b_decision, qwen3b_grounding (HF weights must be present in /dev/shm/claspr/hf: `runners/orin/fetch_models.sh`).
