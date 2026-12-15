# h100 report (2026-12-15)

Built `deploy/h100/` and `docs/h100_setup.md`; the H100 was not available, so nothing ran there. Everything was tested on flash CPU-only (GPUs hidden or not touched, no downloads, no installs, flash envs read-only).

## Files
- deploy/h100/setup.sh (+ common.sh): stages preflight, conda, repo, envs, models, engines; `--check` (read-only, no log), `--only`, `--skip-models`, `--models`, `--with-simlingo`, `--no-engines`, `--gpu`. Logs to ~/claspr_setup.log.
- requirements-{core,det,vlm,simlingo}.txt: `pip freeze` of claspr-core (py3.8.20), claspr-det (py3.10), claspr-vlm (py3.11, vllm 0.8.5), claspr-simlingo (py3.8.18); env-hash markers make re-runs idempotent.
- models.yaml + h100_lib.py: manifest (URL/size/sha256 from flash copies; HF repos pinned to the flash revisions; SimLingo checkpoint sha256).
- build_engines.sh, servers.sh (start/stop/status/list, ports 12000-12009, echo 12090, supervisor relaunch per run), verify.sh, profile.sh, pack.sh, pack_frames.sh, netprobe.sh, echo_server.py, h100_client.py, remote_server.patch.
- tests/test_h100_deploy.py (17 pass; full suite 72 passed, 4 skipped).

## Tested on flash
| item | result |
|---|---|
| `setup.sh --check` | rc 0, preflight OK (disk need 69 GB, free 73), no files created |
| verify.sh --cpu (yolo11m, 20 frames) | OK, server logged 20 rows (CPU latency ~410 ms p50, meaningless) |
| servers.sh start/status/stop, supervisor relaunch after a client session | OK (CPU, GPU hidden) |
| netprobe.sh against local echo server | trace + PROVENANCE.md written, format matches configs/network/traces |
| profile.sh mock (CPU, fake nvidia-smi, 12 frames) | run_profile + analyze produce h100_profiling.md/.csv |
| shellcheck | not installed; `bash -n` only |

## Decisions / anomalies
- Servers accept one connection and exit after brake, so servers.sh runs a relaunching supervisor; a TCP connect used as health check consumed the connection (found and fixed: status uses `ss`).
- runners/run_experiment.py always spawns a local server. I did not edit it (sb-owned): `deploy/h100/remote_server.patch` adds `--remote-server/--remote-logs` (applies cleanly on main). Needed for the first cloud-tier run.
- run_profile.py's `contaminated` flag checks only the A6000 bus id (02:00.0): useless on the H100; profile.sh adds its own foreign-process guard and nvidia-smi/uptime snapshots.
- pack_frames.sh packs two runs (cloud none rep1 + device none rep1, ~135 MB), the exact frames behind profiling_rungs.md, instead of one run (~70 MB).
- SimLingo env pins include numpy 1.23.0 / torch 2.2.0+cu121; core freeze includes tensorrt-cu12 10.3.0. vlm torch 2.6.0 comes from PyPI (cu124), needs driver >= 550 (warned in preflight).
- Untested for real: conda create + pip install on a fresh host, HF snapshot download path, TensorRT build on H100, Qwen server on H100, ssh tunnel path.

## Questions
1. Apply remote_server.patch to runners/run_experiment.py on main (lead/sb)?
2. Is the H100 host's driver >= 550 (needed for the vLLM env)? Is GitHub reachable there, or use pack.sh?
