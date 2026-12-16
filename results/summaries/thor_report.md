# Thor launch kit report (prep only, no Thor access)

## What exists (branch w-thor, all committed)
* `deploy/thor/setup.sh` (stages preflight, env, models, engines, services, verify; `--stage`, `--check`, `--dry-run`, `--force`; idempotent, `.done` markers, log `$THOR_HOME/logs/setup.log`). Preflight: L4T/JetPack, CUDA, TensorRT, nvpmodel (warn if not MAXN), tmpfs refusal, STOP if < 80 GB free on `THOR_HOME`.
* `fetch_models.py` (reuses `deploy/h100/models.yaml`, sha256/pinned revisions), `build_engine.py` (FP16 YOLO11n/m at 640 and 544x960, built on the device, TensorRT version sidecar json, rebuild on TensorRT change), `requirements-thor*.txt`.
* Services: `service.py` (= `runners/orin/service.py` + `backends.py`), `svc.sh` (start/stop/status/wait/list, supervisor restart), ports 10600-10611, `thorlock.sh` (flock /tmp/claspr_thor.lock). Rungs: YOLO11 TRT (4 engines), YOLO-World, GDINO tiny/base, Qwen2.5-VL 3B/7B decision (vLLM), SimLingo action-only (merged LoRA, sdpa, saved inputs), YOLO11m torch.
* `profile.sh` + `profile_thor.py`, `summarize_tegra.py` (rail-agnostic), `sampler.sh`, `make_summary.py` (thor_profiling.csv/md, configs/latency/thor_<rung>_ms.txt, parity vs flash, ratio to flash).
* `sb_device.sh`, `thor_meta.py`, `sb_summary.py` (real-Thor SB cells, tier `device_thor_real`, label `device_thor`).
* Tier/SD: `configs/tiers.yaml` (device_thor, device_thor_real), `runners/sd/profile.py` (source `thor`, `measured_thor`), `configs/scenarios/SD.yaml` placement device_thor (unavailable without the csv).
* `docs/thor_setup.md` (quickstart, stages, ports, flash connection, differences + fallbacks, troubleshooting, sources), `tests/test_thor_kit.py` (16 tests; full suite 120 passed, 4 skipped).

## What was exercised where
| item | flash | Orin (nesl@172.17.13.100, under /tmp/claspr_orin.lock, read-only/tiny) |
|---|---|---|
| pytest (16 new tests: parsers, disk/tmpfs refusal, sidecar, engine naming, parity, latency files, SD profile with/without csv, dry runs, thorlock, fake tegrastats) | yes | no |
| setup.sh --dry-run / --check / real preflight STOP on 80 GB | yes | yes (dry-run, and real preflight stage: STOP at 2 GB free, nothing installed; platform detection printed R36.5, CUDA 12.6, TRT 10.3, MAXN, Orin board) |
| svc.sh list / --dry-run start | yes | yes |
| real persistent service + JPEG-framed client (yolo11m_pt32, CPU, fake tegrastats), supervisor, ready/current_run, per-run dir | yes | no |
| profile.sh real run on 5+5 frames (yolo11m_pt32 CPU) incl. sampler, idle/load summaries, analyze, make_summary, latency txt, parity vs flash (match 1.0) | yes | no |
| tegrastats parser on real Orin output (12 samples, 3 rails, temps) | parsed on flash from a 3 s Orin capture | yes (capture) |
| sb_device.sh --dry-run (command construction) | yes | no (no CARLA/real run) |
| TensorRT engine build, vLLM Qwen, GDINO, YOLO-World, SimLingo backends, real Thor power/rails | NOT run anywhere (code paths only; backend name routing unit-tested) | NOT run (Orin is busy, disk 2 GB) |
Orin temp files (`~/claspr/thor_tmp`) were removed; nothing else on the Orin was touched, no server started.

## Open risks
1. Thor torch/vLLM install is unverified (cu130 index URL, vLLM aarch64 wheel for sm_110); container fallbacks documented but `svc.sh` has no built-in docker mode (run it inside the container).
2. TensorRT 10.13 + ultralytics 8.3.253 export untested; engines/parity may differ.
3. SimLingo needs saved DrivingInput dumps (exist on flash at /home/pragya/claspr-wt/sl/results/sl/dump/) and the third_party/simlingo checkout on the Thor; the backend is a port of the Orin bench and has never run in this form.
4. Thor tegrastats rail names / total-power rail, GPU devfreq path, nvpmodel modes unverified; `power_sum` is a sum of all rails and is not the Orin 3-rail definition.
5. sb_device.sh run_experiment model names (yolo11m_trt960) were not run against CARLA; remote-logs path derives from the Thor's `THOR_STATE`.
6. Memory sizing of vLLM on 128 GB unified memory (`CLASPR_QWEN_GPU_MEM` 0.25/0.35) is a guess.
7. The SD yaml placement `device_thor` is enabled; with the csv present the arbiter may start choosing it (intended).
