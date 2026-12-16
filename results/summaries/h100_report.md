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

## Update (night 2): run_all.sh
- `deploy/h100/run_all.sh --h100 USER@HOST [--reps 3|5]`: setup -> verify -> netprobe -> profile -> sb -> sc -> sd -> summary (+ optional alpasim), stage markers in results/h100_run_all/stages, per-run resume (output present = skipped, 2 failures = failed_<id>.json), `--dry-run`, `--check` (read-only), `--from`, `--only`, `--force`, log in results/h100_run_all/run_all.log. Runs on flash, drives the H100 over ssh; no A6000 lock, no A6000 use; one CARLA container on port 2700 (3090 Ti), removed at the end.
- `deploy/h100/cells.py`: plan / run / summary. 173 cells at 3 reps: SB 153 (yolo11x, yoloworld, gdino_tiny, qwen7b_decision x car 40/60, person 20/30 x none/wifi/5g, + yolo11x 40 mph car dnn_era condition, trigger default time_window_rate, JPEG), SC 18 (cd/cc x none/wifi/5g, YOLOv8x + SORT, default PID), SD 2 batches (gap 50 m x wifi/5g x arbiter/always_edge, edge = H100, no Orin).
- Edits outside deploy/ (additive): runners/sc/servers.py (--bind, --cloud-host), runners/sc/run_sc.py (cfg cloud_host skips the local cloud server), runners/sd/run_batch.py (--edge-host: no local edge servers, backends connect there). servers.sh gained sd_yolo11m/11x/yoloworld (ports 10711-10713). models.yaml gained yolov8x (needed by the SC cloud server).
- `deploy/h100/alpasim_preflight.sh` (via `--with-alpasim`): GO/NO-GO, installs nothing. On flash it prints NO-GO (driver 550, 24 GB, 63 GB free), as expected.
- Summary stage: results/summaries/h100_cloud_cells.md/.csv (source h100 vs a6000 rows; reuses fm_summary, sc2_postprocess, SD summary.csv) plus h100_profiling vs profiling_rungs.
- Tests: tests/test_h100_deploy.py now 26 tests with fake ssh/rsync (stage order, --from/--only, --check read-only, done-marker skip and --force, plans, commands, resume markers); full suite 113 passed, 4 skipped. Nothing ran on GPU, CARLA or the Orin.
- DECISIONs: SD "always_cloud" = always_edge with the H100 as the edge placement (no new policy added to runners/sd); SC remote cloud server is started per run over ssh on port 12050 (it accepts one connection); SB servers are switched per model (stop all, start one) to keep GPU memory free for Qwen 7B; dnn_era uses its own tier name so fm_summary does not pool it with the default trigger.
- Untested for real (no H100): the ssh orchestration, the remote SC cloud role (needs claspr-core env on the H100 with the vendored third_party deps and yolov8x.pt, fetched by setup.sh), run_batch against remote SD servers, the summary stage on real H100 rows (only the SD aggregator is unit-tested).
- Open: sd_* ports 10711-10713 and SC port 12050 are outside the 12000-12009 documented range; open them in the H100 firewall or use ssh -L.
